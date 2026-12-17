"""Routing, sparse softmax, initialization parity, PPO and real resume tests."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import xa_bootstrap
import train as runner
from xa_encoder import SparseAttentionNeighborhood, XorAttentionLayer, XorAttentionEncoder
from xa_model import Agent
from xa_rollout import Buffer, collect
from xa_ppo import update
from lo_model import Agent as MeanXorAgent
from node_features_v15 import OPTIMIZED_LAYOUT as L
from observation_v15 import CANDIDATE_EV_INDEX, CANDIDATE_IS_STAY


def inputs():
    nodes = np.random.default_rng(17).normal(size=L.node_feature_dim).astype(np.float32)
    bits, cursor = np.zeros(L.edge_bit_count, np.uint8), 0
    for size in (L.mcs_ev_positive_bits, L.fcs_ev_positive_bits, L.mcs_mcs_negative_bits,
                 L.mcs_fcs_negative_bits, L.fcs_fcs_negative_bits, L.ev_ev_negative_bits):
        bits[cursor:cursor + 3] = 1
        cursor += size
    snapshot = np.r_[nodes, np.packbits(bits, bitorder='little').astype(np.float32)]
    states = torch.tensor(np.stack([np.r_[i, snapshot] for i in (0, 1)]))
    candidates = torch.zeros(2, 10, 10)
    candidates[..., CANDIDATE_EV_INDEX] = -1
    candidates[:, 0, CANDIDATE_IS_STAY] = 1
    candidates[:, 1, CANDIDATE_EV_INDEX] = 0
    candidates[:, 2, CANDIDATE_EV_INDEX] = 1
    candidates[:, 1:3, 8:10] = .25
    mask = torch.zeros(2, 10, dtype=torch.bool); mask[:, :3] = True
    context = torch.zeros(2, 5); context[:, 0] = .75
    return states, candidates, mask, torch.zeros(2, 20), context


def make_buffer(agent, cfg):
    states, candidates, mask, global_state, context = inputs()
    actions = torch.tensor([1, 2])
    with torch.no_grad():
        logits, _ = agent.actor(states, candidates, context)
        logs = agent.distribution(logits, mask).log_prob(actions)
        values = agent.critic(states, candidates, mask, global_state, context)
    buffer = Buffer(); buffer.graphs = [states[0, 1:].numpy().copy()]
    for i in range(2):
        buffer.rows.append(dict(graph_id=0, own=float(i), candidates=candidates[i].numpy(), mask=mask[i].numpy(),
            global_state=global_state[i].numpy(), context=context[i].numpy(), action=int(actions[i]),
            old_log_prob=float(logs[i]), value=float(values[i]), mcs_id=i + 1, step=0, episode=1,
            decision_id=i + 1, serve_id=i + 1))
    buffer.finish(0, [dict(decision_id=1, step=1, reward=1.), dict(decision_id=2, step=1, reward=-.5)],
                  {1: 2, 2: 2}, 2, cfg)
    return buffer


class XorAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.agent = Agent()
        self.cfg = replace(runner.Config(), epochs=2, minibatch=2, microbatch=1)

    def test_uniform_initialization_preserves_all_reference_weights_and_rng(self):
        state = torch.get_rng_state()
        torch.manual_seed(42); reference = MeanXorAgent('xorsgcn')
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for name in ('actor', 'critic'):
            ours, old = getattr(self.agent, name), getattr(reference, name)
            for key, value in old.state_dict().items():
                torch.testing.assert_close(ours.state_dict()[key], value, rtol=0, atol=0)
            self.assertEqual(sum(p.numel() for p in ours.parameters()) - sum(p.numel() for p in old.parameters()), 2048)
            self.assertFalse(any(isinstance(m, nn.Dropout) for m in ours.modules()))
            layers = ours.graph_encoder.layers
            self.assertIsNot(layers[0].key.weight, layers[1].key.weight)
            self.assertFalse(torch.equal(layers[0].key.weight, layers[1].key.weight))
        s, c, m, g, t = inputs()
        torch.testing.assert_close(self.agent.actor(s, c, t)[0], reference.actor(s, c, t)[0], rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(self.agent.critic(s, c, m, g, t), reference.critic(s, c, m, g, t), rtol=2e-6, atol=2e-6)

    def test_softmax_is_segmented_stable_and_empty_safe(self):
        edges = (torch.tensor([0, 0, 1]), torch.tensor([0, 0, 0]), torch.tensor([1, 2, 2]))
        n = SparseAttentionNeighborhood.from_edges(edges, 2, 3)
        q = torch.zeros(2, 3, 2)
        k = torch.randn_like(q)
        v = torch.arange(12.).reshape(2, 3, 2)
        result, weights = n.aggregate(q, k, v, return_weights=True)
        torch.testing.assert_close(result[0, 0], v[0, 1:].mean(0))
        torch.testing.assert_close(result[1, 0], v[1, 2])
        torch.testing.assert_close(weights, torch.tensor([.5, .5, 1.]))
        self.assertEqual(float(result[:, 1:].abs().sum()), 0.)
        result, weights = n.aggregate(torch.ones_like(q) * 1000, torch.ones_like(q) * 1000, v, return_weights=True)
        self.assertTrue(torch.isfinite(result).all() and torch.isfinite(weights).all())
        empty = torch.empty(0, dtype=torch.long)
        n = SparseAttentionNeighborhood.from_edges((empty, empty, empty), 2, 3)
        self.assertEqual(float(n.aggregate(q, k, v).abs().sum()), 0.)

    def test_query_conditioned_neighbor_ranking(self):
        n = SparseAttentionNeighborhood.from_edges((torch.zeros(4, dtype=torch.long),
            torch.tensor([0, 0, 1, 1]), torch.tensor([2, 3, 2, 3])), 1, 4)
        q = torch.tensor([[[1., 0.], [0., 1.], [0., 0.], [0., 0.]]])
        k = torch.tensor([[[0., 0.], [0., 0.], [2., 0.], [0., 2.]]])
        _, weights = n.aggregate(q, k, torch.eye(4)[None], return_weights=True)
        self.assertGreater(float(weights[0]), float(weights[1]))
        self.assertLess(float(weights[2]), float(weights[3]))
        torch.testing.assert_close(weights[:2].sum(), torch.tensor(1.))
        torch.testing.assert_close(weights[2:].sum(), torch.tensor(1.))

    def test_exact_xor_routes_and_separate_self(self):
        class Routed:
            def __init__(self): self.calls = []
            def aggregate(self, query, key, value):
                self.calls.append(value)
                return value.roll(1, 1)
        b, u = torch.randn(1, 4, 32), torch.randn(1, 4, 32)
        pos, neg = Routed(), Routed()
        layer = XorAttentionLayer(first_layer=False)
        nb, nu = layer(b, u, pos, neg)
        self.assertIs(pos.calls[0], u); self.assertIs(pos.calls[1], b)
        self.assertIs(neg.calls[0], b); self.assertIs(neg.calls[1], u)
        torch.testing.assert_close(nb, nn.functional.silu(layer.W_B(torch.cat((u.roll(1, 1), b.roll(1, 1), b), -1))))
        torch.testing.assert_close(nu, nn.functional.silu(layer.W_U(torch.cat((b.roll(1, 1), u.roll(1, 1), u), -1))))
        pos, neg = Routed(), Routed()
        first = XorAttentionLayer(first_layer=True)
        nb, nu = first(b, None, pos, neg)
        self.assertIs(pos.calls[0], b); self.assertIs(neg.calls[0], b)
        torch.testing.assert_close(nb, nn.functional.silu(first.W_B(torch.cat((b.roll(1, 1), b), -1))))
        torch.testing.assert_close(nu, nn.functional.silu(first.W_U(torch.cat((b.roll(1, 1), b), -1))))

    def test_shared_graph_and_batched_graph_isolation(self):
        s, *_ = inputs(); encoder = self.agent.actor.graph_encoder
        with patch.object(encoder.mcs_encoder, 'forward', wraps=encoder.mcs_encoder.forward) as forward:
            encoder(s)
            self.assertEqual(forward.call_count, 1)
            self.assertEqual(forward.call_args.args[0].shape[0], 1)
        s[1, 1:20] += .3
        for layer in encoder.layers:
            nn.init.normal_(layer.query.weight, std=.1)
        batch = encoder(s)
        for i in range(2):
            one = encoder(s[i:i + 1])
            for a, b in zip(batch[1:], one[1:]):
                torch.testing.assert_close(a[i:i + 1], b, rtol=2e-5, atol=2e-6)

    def test_attention_is_not_dead_at_uniform_start(self):
        s, *_ = inputs(); encoder = self.agent.actor.graph_encoder
        optimizer = torch.optim.SGD(encoder.parameters(), lr=.1)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            b, u = encoder.encode_channels(s)
            (b.square().sum() + 1.7 * u.square().sum()).backward()
            for layer in encoder.layers:
                self.assertGreater(float(layer.query.weight.grad.abs().sum()), 0.)
                if step:
                    self.assertGreater(float(layer.key.weight.grad.abs().sum()), 0.)
            optimizer.step()

    def test_ppo_dropout_replay_and_checkpoint_optimizers(self):
        s, c, _, _, t = inputs()
        self.agent.actor.eval(); before = self.agent.actor(s, c, t)[0].detach()
        self.agent.actor.train(); after = self.agent.actor(s, c, t)[0].detach()
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        metrics = update(self.agent, make_buffer(self.agent, self.cfg), self.cfg, 1)
        self.assertLessEqual(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertEqual(metrics['auxiliary_loss'], 0.)
        self.assertAlmostEqual(metrics['actor_total_loss'], metrics['actor_loss'] - self.cfg.entropy_coef * metrics['entropy'], places=6)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'model.pt'
            runner.save(self.agent, p, self.cfg, 1, 1, {}, runner.source_hashes())
            loaded, meta = Agent.load(p, optimizers=True)
            self.assertEqual(meta['episode'], 1)
            for name in ('actor', 'critic'):
                for k, v in getattr(self.agent, name).state_dict().items():
                    torch.testing.assert_close(v, getattr(loaded, name).state_dict()[k], rtol=0, atol=0)
            self.assertTrue(loaded.actor_optimizer.state)
            self.assertTrue(loaded.critic_optimizer.state)
            with self.assertRaises(ValueError): MeanXorAgent.load(p)

    def test_real_rollout_reward_gae_and_shared_storage(self):
        cfg = replace(self.cfg, max_steps=12)
        torch.manual_seed(42); reference = MeanXorAgent('xorsgcn')
        ours, buffer, credits, business = collect(self.agent, cfg, 1)
        old, old_buffer, old_credits, old_business = collect(reference, cfg, 1)
        for key in ours:
            if key != 'rollout_seconds':
                self.assertAlmostEqual(ours[key], old[key], places=9, msg=key)
        self.assertEqual(credits, old_credits); self.assertEqual(business, old_business)
        self.assertLessEqual(len(buffer.graphs), 12)
        self.assertGreater(len(buffer), len(buffer.graphs))
        for a, b in zip(buffer.rows, old_buffer.rows):
            for key in ('action', 'discounted_reward', 'undiscounted_reward', 'advantage', 'return_target'):
                self.assertAlmostEqual(a[key], b[key], places=5, msg=key)

    def test_training_entry_curves_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            args = ['--output-dir', str(output), '--device', 'cpu', '--episodes', '2',
                    '--max-steps', '8', '--episodes-per-update', '1', '--epochs', '1',
                    '--minibatch', '256', '--microbatch', '128', '--eval-count', '1',
                    '--eval-every', '2', '--checkpoint-every', '1']
            runner.main(args)
            checkpoint = output / 'checkpoints/latest_model.pt'
            runner.main(['--output-dir', str(output), '--device', 'cpu', '--episodes', '3', '--resume', str(checkpoint)])
            import pandas as pd
            self.assertEqual(pd.read_csv(output / 'training_log.csv').episode.tolist(), [1, 2, 3])
            self.assertEqual(pd.read_csv(output / 'updates.csv').episode.tolist(), [1, 2, 3])
            self.assertEqual(json.loads((output / 'completed.json').read_text())['episode'], 3)
            self.assertGreater((output / 'convergence_curves.png').stat().st_size, 10000)
            cfg = json.loads((output / 'config.json').read_text())
            self.assertEqual(cfg['auxiliary_objective'], 'none')
            self.assertEqual(cfg['aggregation']['attention_dim'], 16)
            with self.assertRaises(ValueError):
                runner.main(['--output-dir', str(output), '--device', 'cpu', '--resume', str(checkpoint), '--entropy-coef', '.02'])


if __name__ == '__main__':
    unittest.main()

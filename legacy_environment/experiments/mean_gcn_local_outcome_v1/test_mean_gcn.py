"""Operator math, common-head parity, PPO/reward accounting and entry tests."""
from copy import deepcopy
from dataclasses import asdict, replace
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import mg_bootstrap
import numpy as np
import torch
from torch import nn
from lo_model import Agent as ReferenceAgent, Actor as ReferenceActor, Critic as ReferenceCritic
from lo_ppo import update
from lo_rollout import collect
from node_features_v15 import OPTIMIZED_LAYOUT
from mg_encoder import MeanNeighborhood, MeanConcatLayer, MeanGCNEncoder, AGGREGATION_CONFIG
from mg_model import Agent, Actor, Critic
from train import Config, main, save, sha256


def synthetic_inputs():
    layout = OPTIMIZED_LAYOUT
    nodes = np.random.default_rng(42).normal(size=layout.node_feature_dim).astype(np.float32)
    bits = np.zeros(layout.edge_bit_count, np.uint8)
    sizes = [layout.mcs_ev_positive_bits, layout.fcs_ev_positive_bits,
             layout.mcs_mcs_negative_bits, layout.mcs_fcs_negative_bits,
             layout.fcs_fcs_negative_bits, layout.ev_ev_negative_bits]
    cursor = 0
    for size in sizes:
        bits[cursor] = 1
        cursor += size
    bits[1] = bits[300] = 1
    snapshot = np.concatenate((nodes, np.packbits(bits, bitorder='little').astype(np.float32)))
    states = torch.tensor(np.stack([np.r_[index, snapshot] for index in (0, 1)]), dtype=torch.float32)
    candidates = torch.zeros(2, 10, 10)
    candidates[..., 6] = -1
    candidates[:, 0, 7] = 1
    candidates[:, 1, 6], candidates[:, 2, 6] = 0, 1
    candidates[:, 1:3, 8:10] = .25
    masks = torch.zeros(2, 10, dtype=torch.bool)
    masks[:, :3] = True
    return states, candidates, masks


class OperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_direct_mean_dedup_self_empty_and_batch_isolation(self):
        states = torch.tensor([[[1.], [3.], [9.]], [[10.], [30.], [90.]]], requires_grad=True)
        edges = tuple(torch.tensor(x) for x in ([0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 2], [1, 2, 2, 0, 1, 0]))
        neighbors = MeanNeighborhood.from_edges(edges, 2, 3, states)
        means = neighbors.mean(states)
        torch.testing.assert_close(means, torch.tensor([[[6.], [0.], [0.]], [[30.], [0.], [10.]]]))
        means.sum().backward()
        torch.testing.assert_close(states.grad, torch.tensor([[[0.], [.5], [.5]], [[1.], [1.], [0.]]]))
        empty = tuple(torch.empty(0, dtype=torch.long) for _ in range(3))
        torch.testing.assert_close(MeanNeighborhood.from_edges(empty, 2, 3, states).mean(states), torch.zeros_like(states))

    def test_layer_is_mean_then_concat_self_then_linear_silu(self):
        states = torch.tensor([[[2.], [4.], [8.]]])
        edges = tuple(torch.tensor(x) for x in ([0, 0], [0, 0], [1, 2]))
        neighbors = MeanNeighborhood.from_edges(edges, 1, 3, states)
        layer = MeanConcatLayer(1, 1)
        with torch.no_grad():
            layer.linear.weight.copy_(torch.tensor([[3., 5.]]))
        expected = torch.nn.functional.silu(torch.tensor([[[28.], [20.], [40.]]]))
        torch.testing.assert_close(layer(states, neighbors), expected)

    def test_full_encoder_dense_reference_and_shared_graph_gradients(self):
        torch.manual_seed(42)
        encoder = MeanGCNEncoder()
        states, _, _ = synthetic_inputs()
        _, mcs, fcs, ev, packed = encoder.unpack(states[:1])
        initial = torch.cat((encoder.mcs_encoder(mcs), encoder.fcs_encoder(fcs), encoder.ev_encoder(ev)), 1)
        batch, target, source = encoder.unsigned_edges(encoder.decode_edges(packed))
        adjacency = torch.zeros(315, 315)
        adjacency[target, source] = 1.
        adjacency.fill_diagonal_(0)
        adjacency /= adjacency.sum(-1, keepdim=True).clamp_min(1)
        dense = initial
        for layer in encoder.layers:
            dense = torch.nn.functional.silu(layer.linear(torch.cat((adjacency @ dense, dense), -1)))
        result = encoder(states)
        full = torch.cat(result[1:], 1)
        self.assertEqual(tuple(full.shape), (2, 315, 64))
        torch.testing.assert_close(full, dense.expand(2, -1, -1), atol=1e-6, rtol=1e-5)
        # Two different graphs in one batch must not reuse the first graph.
        other = states[1:].clone()
        other[:, 1:5] += .7
        mixed = torch.cat((states[:1], other))
        together = torch.cat(encoder(mixed)[1:], 1)
        separate = torch.cat([torch.cat(encoder(row)[1:], 1) for row in mixed], 0)
        torch.testing.assert_close(together, separate, atol=1e-6, rtol=1e-5)
        full.square().mean().backward()
        self.assertTrue(all(layer.linear.weight.grad.abs().sum() > 0 for layer in encoder.layers))
        count = sum(p.numel() for p in encoder.layers.parameters())
        self.assertEqual(count, AGGREGATION_CONFIG['propagation_parameters'])
        self.assertLess(abs(count / 10240 - 1), .01)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_same_defaults_reward_and_unchanged_dependency_sources(self):
        reference = json.loads((mg_bootstrap.SHARED / 'results/formal/gcn/config.json').read_text())
        for key, value in asdict(Config()).items():
            if key != 'model':
                self.assertEqual(value, reference[key], key)
        files = ['experiments/local_outcome_v1/' + name for name in
                 ('lo_reward.py', 'lo_env.py', 'lo_matching.py', 'lo_rollout.py', 'lo_model.py', 'lo_ppo.py', 'train.py')]
        files += ['demo/node_features_v15.py', 'demo/observation_v15.py', 'demo/matching.py']
        for relative in files:
            self.assertEqual(sha256(mg_bootstrap.ROOT / relative), reference['source_sha256'][relative], relative)

    def test_task_heads_forward_and_parameter_shapes_unchanged(self):
        self.assertIs(Actor.forward, ReferenceActor.forward)
        self.assertIs(Critic.forward, ReferenceCritic.forward)
        own, reference = Agent(), ReferenceAgent('gcn')
        for name in ('actor', 'critic'):
            actual_state = getattr(own, name).state_dict()
            reference_state = getattr(reference, name).state_dict()
            self.assertEqual({k: tuple(v.shape) for k, v in actual_state.items() if not k.startswith('graph_encoder.')},
                             {k: tuple(v.shape) for k, v in reference_state.items() if not k.startswith('graph_encoder.')})
            # Same head weights + same encoder outputs imply exactly same result.
            head = getattr(reference, name)
            head.graph_encoder = deepcopy(getattr(own, name).graph_encoder)
            head.load_state_dict(actual_state)
        states, candidates, masks = synthetic_inputs()
        context = torch.zeros(2, 5)
        for a, b in zip(own.actor(states, candidates, context), reference.actor(states, candidates, context)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(own.critic(states, candidates, masks, torch.zeros(2, 20), context),
                                   reference.critic(states, candidates, masks, torch.zeros(2, 20), context), atol=0, rtol=0)
        self.assertFalse(any(isinstance(m, nn.Dropout) for m in own.actor.modules()))
        self.assertTrue(set(map(id, own.actor.parameters())).isdisjoint(map(id, own.critic.parameters())))

    def test_real_rollout_auxiliary_gradients_ppo_and_checkpoint(self):
        mg_bootstrap.lo_bootstrap.simulator_cwd()
        torch.manual_seed(42)
        agent = Agent()
        cfg = replace(Config(), max_steps=12, epochs=1, minibatch=64, microbatch=16)
        row, buffer, _, _ = collect(agent, cfg, 1)
        self.assertAlmostEqual(row['reward_reconcile_error'], 0.)
        self.assertAlmostEqual(row['margin_reconcile_error'], 0.)
        batch = buffer.batch(range(len(buffer)), 'cpu')
        _, logits = agent.actor(batch['states'], batch['candidates'], batch['context'])
        valid = batch['success_mask']
        self.assertTrue(valid.any())
        prediction = logits.gather(1, batch['action'][:, None]).squeeze(1)
        (prediction[valid].sigmoid() - batch['success_target'][valid]).square().mean().backward()
        for layer in agent.actor.graph_encoder.layers:
            self.assertGreater(layer.linear.weight.grad.abs().sum().item(), 0.)
        agent.actor_optimizer.zero_grad(set_to_none=True)
        metrics = update(agent, buffer, cfg, 1)
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        with tempfile.TemporaryDirectory(prefix='mean_gcn_checkpoint_') as directory:
            path = Path(directory) / 'test.pt'
            save(agent, path, cfg, 1, 1, {}, {})
            restored, metadata = Agent.load(path, optimizers=True)
            self.assertEqual(metadata['episode'], 1)
            self.assertEqual(restored.model, 'mean_gcn')
            self.assertTrue(restored.actor_optimizer.state)
            self.assertTrue(all(torch.equal(value, restored.actor.state_dict()[key]) for key, value in agent.actor.state_dict().items()))
            with self.assertRaises(ValueError):
                ReferenceAgent.load(path)

    def test_actual_training_entry_append_resume_and_six_panel_artifacts(self):
        with tempfile.TemporaryDirectory(prefix='mean_gcn_entry_') as directory:
            root = Path(directory)
            args = ['--device', 'cpu', '--max-steps', '6', '--episodes-per-update', '2',
                    '--epochs', '1', '--minibatch', '64', '--microbatch', '16', '--eval-count', '1',
                    '--eval-every', '4', '--checkpoint-every', '2']
            main(args + ['--episodes', '4', '--output-dir', str(root / 'whole')])
            main(args + ['--episodes', '2', '--output-dir', str(root / 'split')])
            main(args + ['--episodes', '4', '--output-dir', str(root / 'split'), '--resume', str(root / 'split/checkpoints/latest_model.pt')])
            first = torch.load(root / 'whole/checkpoints/latest_model.pt', weights_only=False)
            second = torch.load(root / 'split/checkpoints/latest_model.pt', weights_only=False)
            for name in ('actor', 'critic'):
                self.assertTrue(all(torch.equal(first[name][key], second[name][key]) for key in first[name]))
            with (root / 'split/training_log.csv').open() as stream:
                self.assertEqual([int(row['episode']) for row in csv.DictReader(stream)], [1, 2, 3, 4])
            config = json.loads((root / 'split/config.json').read_text())
            self.assertEqual(config['aggregation'], AGGREGATION_CONFIG)
            self.assertEqual(config['reward_implementation'], 'experiments/local_outcome_v1/lo_reward.py')
            self.assertTrue((root / 'split/convergence_curves.png').is_file())


if __name__ == '__main__':
    unittest.main()

"""Routing identity, set semantics, batching, PPO replay and full-scene parity."""
from dataclasses import asdict, replace
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from . import runtime, train, inference
from .encoder import PROVIDERS
from .model import geometry, masked_weights, distance_ratio
from xa_encoder import XorAttentionLayer, SparseAttentionNeighborhood
from xa_rollout import collect
from xa_ppo import update
from lo_env import Engine
from observation_v15 import MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT, V15_LAYOUT
from experiments.baselines.common.test_baselines import physical_state


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.cfg = replace(train.Config(), max_steps=8, epochs=2, minibatch=128, microbatch=32)
        self.agent = runtime.Agent()

    def tensors(self, seed=42):
        engine = Engine(seed, 200, self.cfg.reward)
        prepared = engine.prepare(self.agent, greedy=True)
        tensor = lambda xs: torch.as_tensor(np.asarray(xs), dtype=torch.float32)
        return (tensor([o['low_self_state'] for o in prepared.observations]),
                tensor([o['low_candidates'] for o in prepared.observations]),
                tensor(np.broadcast_to(prepared.context, (len(prepared.observations), 5)).copy()))

    def test_config_reward_encoder_and_critic_unchanged(self):
        previous = json.loads((runtime.control.OUTPUT / 'config.json').read_text())
        for key, value in asdict(train.Config()).items():
            if key not in ('model', 'readout_version'):
                self.assertEqual(value, previous[key], key)
        torch.manual_seed(42); reference = runtime.control.Agent()
        for target, source in ((self.agent.actor.graph_encoder, reference.actor.graph_encoder),
                               (self.agent.critic, reference.critic)):
            self.assertEqual(target.state_dict().keys(), source.state_dict().keys())
            for key, value in target.state_dict().items():
                torch.testing.assert_close(value, source.state_dict()[key], rtol=0, atol=0)
        self.assertTrue(all(type(layer) is XorAttentionLayer for layer in self.agent.actor.graph_encoder.layers))
        self.assertEqual(sum(p.numel() for p in self.agent.critic.parameters()), 82721)
        self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in self.agent.actor.modules()))
        self.assertEqual(self.agent.actor.scorer[0].in_features, 266)
        for change in (dict(success_coef=.01), dict(edge_coef=.01), dict(readout_version='wrong'),
                       dict(raw_feature_mask='masked'), dict(seed=6000, episodes=1)):
            with self.assertRaises(ValueError): train.validate_config(replace(train.Config(), **change))

    def test_stage_outputs_exactly_match_original_and_two_hop_xor_truth_table(self):
        states, _, _ = self.tensors()
        encoder = self.agent.actor.graph_encoder
        with torch.no_grad():
            staged, original = encoder.stages(states), encoder.encode_channels(states)
        torch.testing.assert_close(staged.second_b, original[0], rtol=0, atol=0)
        torch.testing.assert_close(staged.second_u, original[1], rtol=0, atol=0)
        for a in (1, -1):
            for b in (1, -1):
                positive, negative = [], []
                (positive if a == 1 else negative).append((1, 2))
                (positive if b == 1 else negative).append((0, 1))
                def edges(values):
                    x = torch.tensor(values, dtype=torch.long).reshape(-1, 2)
                    return SparseAttentionNeighborhood.from_edges((torch.zeros(len(x), dtype=torch.long), x[:, 0], x[:, 1]), 1, 3)
                pos, neg = edges(positive), edges(negative)
                layers = [XorAttentionLayer(first_layer=True), XorAttentionLayer(first_layer=False)]
                for layer in layers:
                    layer.activation = torch.nn.Identity()
                    with torch.no_grad():
                        for weight in (layer.W_B.weight, layer.W_U.weight):
                            weight.zero_(); weight[:, :32].copy_(torch.eye(32))
                            if not layer.first_layer: weight[:, 32:64].copy_(torch.eye(32))
                initial = torch.zeros(1, 3, 32); initial[0, 2] = 1
                x, y = layers[0](initial, None, pos, neg)
                x, y = layers[1](x, y, pos, neg)
                expected = float(a != b)
                torch.testing.assert_close(x[0, 0], torch.full((32,), expected), rtol=0, atol=0)
                torch.testing.assert_close(y[0, 0], torch.full((32,), 1 - expected), rtol=0, atol=0)

    def test_masks_share_actual_demand_exclude_self_keep_busy_resources_and_empty_safe(self):
        states, candidates, _ = self.tensors()
        encoded = self.agent.actor.graph_encoder.stages(states)
        # Controlled observed topology: own0 sees demand1/2, provider1 sees1,
        # FCS0 sees2, provider2 is nearby but shares no demand.
        encoded.provider_ev = torch.zeros_like(encoded.provider_ev)
        encoded.provider_ev[0, 0, [1, 2]] = True
        encoded.provider_ev[0, 1, 1] = True
        encoded.provider_ev[0, MCS_NODE_COUNT, 2] = True
        encoded.current = torch.zeros_like(encoded.current)
        encoded.ev_ev = torch.zeros_like(encoded.ev_ev)
        encoded.ev_ev[0, 1, [1, 2]] = True
        test = candidates.clone(); test[:, :, 6:8] = 0
        test[:, 0, 6] = -1; test[:, 0, 7] = 1
        test[:, 1, 6] = 1; test[:, 2, 6] = -1
        geo = geometry(encoded, test)
        self.assertEqual(geo['demand_mask'][0, 0].nonzero().flatten().tolist(), [1, 2])
        self.assertEqual(geo['demand_mask'][0, 1].nonzero().flatten().tolist(), [1, 2])
        self.assertEqual(geo['supply_mask'][0, 1].nonzero().flatten().tolist(), [1, MCS_NODE_COUNT])
        self.assertFalse(geo['supply_mask'][..., 0].any())
        self.assertFalse(geo['demand_mask'][0, 2].any())
        scores = torch.randn(2, 4, requires_grad=True)
        weights = masked_weights(scores, torch.zeros_like(scores, dtype=torch.bool))
        torch.testing.assert_close(weights, torch.zeros_like(weights), rtol=0, atol=0)
        weights.sum().backward(); self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertEqual(scores.grad.abs().sum().item(), 0)

    def test_candidate_permutation_and_mixed_graph_batch_independence(self):
        a, c, o = self.tensors(42)
        b, d, p = self.tensors(43)
        actor = self.agent.actor
        with torch.no_grad():
            first = actor(a[:1], c[:1], o[:1])[0]
            reverse = torch.arange(c.shape[1] - 1, -1, -1)
            changed = actor(a[:1], c[:1, reverse], o[:1])[0]
            torch.testing.assert_close(first[:, reverse], changed, rtol=2e-5, atol=2e-6)
            mixed = actor(torch.cat((a[:1], b[:1])), torch.cat((c[:1], d[:1])), torch.cat((o[:1], p[:1])))[0]
            second = actor(b[:1], d[:1], p[:1])[0]
            torch.testing.assert_close(first, mixed[:1], rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(second, mixed[1:], rtol=2e-5, atol=2e-6)

    def test_shared_key_value_reuse_and_fused_distances_preserve_values(self):
        states, candidates, context = self.tensors()
        encoded = self.agent.actor.graph_encoder.stages(states)
        geo = geometry(encoded, candidates)
        rows = torch.arange(len(states))
        own_pos = encoded.positions[rows, encoded.current]
        targets = encoded.positions[rows[:, None], geo['indexes'] + PROVIDERS]
        anchor = torch.where(geo['stay'][..., None], own_pos[:, None], targets)
        ev_pos = encoded.positions[:, PROVIDERS:]
        expected_own = distance_ratio(own_pos[:, None], ev_pos)
        expected_anchor = distance_ratio(anchor[:, :, None], ev_pos[:, None])
        expected_supply = distance_ratio(anchor[:, :, None], encoded.positions[:, None, :PROVIDERS])
        torch.testing.assert_close(geo['demand_relation'][..., 0], expected_own[:, None].expand_as(expected_anchor))
        torch.testing.assert_close(geo['demand_relation'][..., 1], expected_anchor)
        torch.testing.assert_close(geo['supply_distance'], expected_supply)
        query = torch.randn(len(states), candidates.shape[1], 72)
        for module, first in zip(self.agent.actor.channels, (encoded.first_b, encoded.first_u)):
            shared = module(query, first, geo)
            repeated = module(query, first.clone(), geo)
            for a, b in zip(shared, repeated):
                torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-6)

    def test_ev_node_permutation_invariance(self):
        states, candidates, context = self.tensors()
        states, candidates, context = states[:1], candidates[:1], context[:1]
        encoder = self.agent.actor.graph_encoder
        _, mcs, fcs, ev, packed = encoder.unpack(states)
        bits = encoder._decode_bits(packed); cursor = 0; pieces = []
        permutation = torch.randperm(EV_NODE_COUNT)
        inverse = torch.argsort(permutation)
        for field in ('mcs_ev_positive_bits', 'fcs_ev_positive_bits', 'mcs_mcs_negative_bits',
                      'mcs_fcs_negative_bits', 'fcs_fcs_negative_bits', 'ev_ev_negative_bits'):
            size = getattr(V15_LAYOUT, field)
            part = bits[:, cursor:cursor + size]; cursor += size
            if field in ('mcs_ev_positive_bits', 'fcs_ev_positive_bits'):
                rows = MCS_NODE_COUNT if field.startswith('mcs') else FCS_NODE_COUNT
                part = part.reshape(1, rows, EV_NODE_COUNT)[:, :, permutation].flatten(1)
            elif field == 'ev_ev_negative_bits':
                left, right = encoder._ev_tri
                dense = torch.zeros((1, EV_NODE_COUNT, EV_NODE_COUNT), dtype=torch.bool)
                dense[:, left, right] = part; dense[:, right, left] = part
                dense = dense[:, permutation][:, :, permutation]
                part = dense[:, left, right]
            pieces.append(part)
        raw = torch.cat(pieces, -1)
        packed2 = torch.as_tensor(np.packbits(raw.numpy(), axis=-1, bitorder='little'), dtype=states.dtype)
        changed = torch.cat((states[:, :1], mcs.flatten(1), fcs.flatten(1), ev[:, permutation].flatten(1), packed2), -1)
        candidate2 = candidates.clone(); ids = candidate2[..., 6].long(); valid = ids >= 0
        candidate2[..., 6][valid] = inverse[ids[valid]].float()
        with torch.no_grad():
            actual = self.agent.actor(changed, candidate2, context)[0]
            expected = self.agent.actor(states, candidates, context)[0]
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)

    def test_real_ppo_replay_zero_auxiliary_and_gradients_reach_both_channels(self):
        row, buffer, _, _ = collect(self.agent, self.cfg, 1)
        self.assertLessEqual(len(buffer.graphs), self.cfg.max_steps)
        self.assertFalse(any(key.startswith(('utility_', 'success_')) for key in buffer.rows[0]))
        old = self.agent.actor.graph_encoder.layers[1].W_U.weight.detach().clone()
        with patch('lo_auxiliary.errors', side_effect=AssertionError('Auxiliary invoked')):
            metrics = update(self.agent, buffer, self.cfg, 1)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertEqual(metrics['auxiliary_loss'], 0)
        self.assertEqual(metrics['auxiliary_observed'], 0)
        self.assertAlmostEqual(metrics['actor_total_loss'], metrics['actor_loss'] - .01 * metrics['entropy'], places=6)
        self.assertFalse(torch.equal(old, self.agent.actor.graph_encoder.layers[1].W_U.weight))
        for channel in self.agent.actor.channels:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in channel.parameters()))
        self.assertTrue(all(torch.isfinite(p).all() for p in self.agent.actor.parameters()))
        self.assertLess(abs(row['reward_reconcile_error']), 1e-8)

    def test_full200_training_vs_reward_free_evaluation_actions_context_and_physics(self):
        mine, reference = inference.InferenceEngine(43, 200), Engine(43, 200, self.cfg.reward)
        policy = inference.InferenceAgent(deepcopy(self.agent.actor).requires_grad_(False).eval(), 'cpu')
        class Record:
            def choose_with_context(_, observations, context):
                _.context, _.observations = context, observations
                return policy.choose_with_context(observations, context)
        record = Record()
        class Training:
            def decide(_, observations, global_state, context, uniforms, *, greedy=False):
                np.testing.assert_array_equal(context, record.context)
                for a, b in zip(observations, record.observations):
                    for key in ('low_self_state', 'low_candidates', 'low_candidate_mask', 'candidate_ids'):
                        np.testing.assert_array_equal(a[key], b[key])
                return self.agent.decide(observations, global_state, context, uniforms, greedy=True)
        for _ in range(200):
            a, b = mine.prepare(record), reference.prepare(Training(), greedy=True)
            keys = ('requested_mode', 'target_pos', 'low_candidate_id', 'high_option_id')
            self.assertEqual([tuple(x.get(k) for k in keys) for x in a.actions],
                             [tuple(x.get(k) for k in keys) for x in b.actions])
            self.assertEqual(mine.execute(a), reference.execute(b))
            self.assertEqual(physical_state(mine), physical_state(reference))

    def test_training_entry_save_native_load_resume_and_reject_wrong_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            train.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '1',
                        '--max-steps', '8', '--episodes-per-update', '1', '--epochs', '1',
                        '--minibatch', '128', '--microbatch', '32', '--eval-count', '1'])
            config = json.loads((output / 'config.json').read_text())
            self.assertEqual(config['aggregation']['readout']['scorer'], [266, 64, 32, 1])
            checkpoint = output / 'checkpoints/latest_model.pt'
            loaded, _ = runtime.Agent.load(checkpoint, optimizers=True)
            self.assertTrue(loaded.actor_optimizer.state)
            policy, _ = inference.InferenceAgent.load(checkpoint)
            loaded.actor.eval()
            states, candidates, context = self.tensors()
            for key, value in loaded.actor.state_dict().items():
                torch.testing.assert_close(value, policy.actor.state_dict()[key], rtol=0, atol=0)
            with torch.no_grad():
                torch.testing.assert_close(loaded.actor(states, candidates, context)[0],
                                           policy.actor(states, candidates, context)[0], rtol=2e-6, atol=2e-7)
            with self.assertRaises(ValueError): runtime.control.Agent.load(checkpoint)
            with self.assertRaises(RuntimeError): policy.choose([], 1.)
            train.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '2', '--resume', str(checkpoint)])
            self.assertEqual(json.loads((output / 'completed.json').read_text())['episode'], 2)


if __name__ == '__main__':
    unittest.main()

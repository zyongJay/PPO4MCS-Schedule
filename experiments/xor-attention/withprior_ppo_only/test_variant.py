"""Native count features, frozen attention/PPO parity and inference/restart tests."""
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

runtime = importlib.import_module('experiments.xor-attention.withprior_ppo_only.runtime')
runner = importlib.import_module('experiments.xor-attention.withprior_ppo_only.train')
inference = importlib.import_module('experiments.xor-attention.withprior_ppo_only.inference')
from xa_model import Agent as HistoricalAgent
from xa_rollout import collect
from xa_ppo import update
from lo_env import Engine
from experiments.baselines.common.test_baselines import physical_state


class VariantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.cfg = replace(runner.Config(), max_steps=8, epochs=2, minibatch=128, microbatch=32)
        self.agent = runtime.Agent()

    def test_defaults_and_architecture_match_ppo_only_controls(self):
        cfg = asdict(runner.Config())
        saved = json.loads((runtime.BASE / 'results/noprior_ppo_only/config.json').read_text())
        for key, value in cfg.items():
            if key not in ('raw_feature_mask', 'feature_mask_version'):
                self.assertEqual(value, saved[key], key)
        self.assertEqual(cfg['raw_feature_mask'], 'none')
        self.assertEqual(cfg['success_coef'], 0.)
        self.assertEqual(cfg['edge_coef'], 0.)
        self.assertEqual(cfg['auxiliary_objective'], 'none')
        torch.manual_seed(99); own = runtime.Agent()
        torch.manual_seed(99); reference = HistoricalAgent()
        for name, size in (('actor', 21668), ('critic', 82721)):
            a, b = getattr(own, name), getattr(reference, name)
            self.assertEqual(sum(p.numel() for p in a.parameters()), size)
            for key, value in a.state_dict().items():
                torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
            self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in a.modules()))
        for changes in (dict(edge_coef=.01), dict(success_coef=.1),
                        dict(auxiliary_objective='action_utility_v1'),
                        dict(raw_feature_mask='masked'), dict(seed=4100, episodes=1)):
            with self.assertRaises(ValueError):
                runner.validate_config(replace(runner.Config(), **changes))

    def test_four_count_slots_equal_native_counts_on_every_node_type(self):
        runtime.require_enabled_counts()
        engine = Engine(42, 200, self.cfg.reward)
        builder = runtime.SnapshotBuilder(engine.world)
        expected = builder._neighborhood_counts(builder._relations())
        snapshot, _, _ = builder.build()
        cursor = 0
        for (count, width), target in zip(((10, 18), (5, 10), (300, 13)), expected):
            end = cursor + count * width
            actual = snapshot[cursor:end].reshape(count, width)[:, -4:]
            np.testing.assert_array_equal(actual, target)
            self.assertTrue(np.any(actual > 0))
            self.assertTrue(np.all(np.isfinite(actual)))
            cursor = end
        self.assertEqual(cursor, runtime.features.OPTIMIZED_LAYOUT.node_feature_dim)
        self.assertNotIn('zero_four_neighbor_counts', json.dumps(runtime.SCHEMA))
        with patch.object(runtime.SnapshotBuilder, '_neighborhood_counts', return_value=None):
            with self.assertRaises(RuntimeError): runtime.require_enabled_counts()
        runtime.require_enabled_counts()

    def test_rollout_reward_gae_and_update_exactly_match_unmasked_reference(self):
        torch.manual_seed(42); reference = HistoricalAgent()
        row, buffer, credits, events = collect(self.agent, self.cfg, 1)
        other, ref_buffer, ref_credits, ref_events = collect(reference, self.cfg, 1)
        self.assertEqual(credits, ref_credits); self.assertEqual(events, ref_events)
        for key in row:
            if key != 'rollout_seconds': self.assertEqual(row[key], other[key], key)
        self.assertEqual(len(buffer), len(ref_buffer))
        self.assertLessEqual(len(buffer.graphs), 8)
        for a, b in zip(buffer.rows, ref_buffer.rows):
            self.assertFalse(any(k.startswith(('utility_', 'success_')) for k in a))
            for key, value in a.items():
                if isinstance(value, np.ndarray): np.testing.assert_array_equal(value, b[key])
                else: self.assertEqual(value, b[key], key)
        with patch('lo_auxiliary.errors', side_effect=AssertionError('Auxiliary invoked')):
            metrics = update(self.agent, buffer, self.cfg, 1)
        update(reference, ref_buffer, self.cfg, 1)
        for name in ('actor', 'critic'):
            for key, value in getattr(self.agent, name).state_dict().items():
                torch.testing.assert_close(value, getattr(reference, name).state_dict()[key], rtol=0, atol=0)
        self.assertEqual(metrics['auxiliary_loss'], 0.)
        self.assertEqual(metrics['auxiliary_observed'], 0)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertAlmostEqual(metrics['actor_total_loss'], metrics['actor_loss']
                               - self.cfg.entropy_coef * metrics['entropy'], places=6)

    def test_actual_entry_checkpoint_resume_and_full_scene_inference(self):
        original_config, original_agent = runner.base.Config, runner.base.Agent
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            runner.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '1',
                '--max-steps', '8', '--episodes-per-update', '1', '--epochs', '1',
                '--minibatch', '128', '--microbatch', '32', '--eval-count', '1'])
            saved = json.loads((output / 'config.json').read_text())
            self.assertEqual(saved['experiment_version'], runtime.VERSION)
            self.assertEqual(saved['raw_feature_mask'], 'none')
            self.assertIn('no auxiliary loss', saved['actor_loss_contract'])
            checkpoint = output / 'checkpoints/latest_model.pt'
            payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
            self.assertEqual(payload['raw_features'], runtime.SCHEMA)
            loaded, _ = runtime.Agent.load(checkpoint, optimizers=True)
            self.assertTrue(loaded.actor_optimizer.state)
            with self.assertRaises(ValueError): HistoricalAgent.load(checkpoint)
            policy, _ = inference.InferenceAgent.load(checkpoint)
            mine = inference.InferenceEngine(43, 200)
            reference = Engine(43, 200, self.cfg.reward)
            class ReferencePolicy:
                def decide(self, observations, global_state, context, uniforms, *, greedy=False):
                    self.observations = observations
                    selected = policy.choose(observations, float(context[0]))
                    return selected, [0.] * len(selected), [0.] * len(selected)
            class RecordingPolicy:
                def choose(self, observations, remaining_time):
                    self.observations = observations
                    return policy.choose(observations, remaining_time)
            ref_policy, recorded = ReferencePolicy(), RecordingPolicy()
            for _ in range(200):
                a, b = mine.prepare(recorded), reference.prepare(ref_policy, greedy=True)
                self.assertEqual(len(recorded.observations), len(ref_policy.observations))
                for x, y in zip(recorded.observations, ref_policy.observations):
                    for key in ('low_self_state', 'low_candidates', 'low_candidate_mask', 'candidate_ids'):
                        np.testing.assert_array_equal(x[key], y[key])
                keys = ('mode', 'requested_mode', 'target_pos', 'low_candidate_id', 'high_option_id')
                self.assertEqual([tuple(x.get(k) for k in keys) for x in a.actions],
                                 [tuple(x.get(k) for k in keys) for x in b.actions])
                self.assertEqual(mine.execute(a), reference.execute(b))
                self.assertEqual(physical_state(mine), physical_state(reference))
            runner.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '2',
                         '--resume', str(checkpoint)])
            self.assertEqual(json.loads((output / 'completed.json').read_text())['episode'], 2)
            with self.assertRaises(ValueError):
                runner.main(['--device', 'cpu', '--output-dir', str(output),
                             '--resume', str(checkpoint), '--success-coef', '.1'])
        self.assertIs(runner.base.Config, original_config)
        self.assertIs(runner.base.Agent, original_agent)


if __name__ == '__main__':
    unittest.main()

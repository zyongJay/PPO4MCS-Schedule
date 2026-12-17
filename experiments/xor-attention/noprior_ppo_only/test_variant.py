"""PPO-only identity, mask/reward/GAE parity, checkpoint and entry coverage."""
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

runtime = importlib.import_module('experiments.xor-attention.noprior_ppo_only.runtime')
runner = importlib.import_module('experiments.xor-attention.noprior_ppo_only.train')
inference = importlib.import_module('experiments.xor-attention.noprior_ppo_only.inference')
utility = importlib.import_module('experiments.xor-attention.noprior_utility.train')
from xa_rollout import Buffer, collect
from xa_ppo import update
from lo_rollout import collect as reference_collect
from lo_env import Engine
import node_features_v15 as features
from experiments.baselines.common.test_baselines import physical_state


class VariantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.cfg = replace(runner.Config(), max_steps=8, epochs=2, minibatch=128, microbatch=32)
        self.agent = runtime.Agent()

    def test_defaults_and_parameters_match_masked_attention_except_auxiliary(self):
        own, other = asdict(runner.Config()), asdict(utility.Config())
        for key, value in other.items():
            if key not in ('auxiliary_objective', 'success_coef'):
                self.assertEqual(own[key], value, key)
        self.assertEqual(own['auxiliary_objective'], 'none')
        self.assertEqual(own['success_coef'], 0.)
        self.assertEqual(own['edge_coef'], 0.)
        torch.manual_seed(77); own_agent = runtime.Agent()
        torch.manual_seed(77); other_agent = runtime.masked.Agent()
        for name, expected in (('actor', 21668), ('critic', 82721)):
            a, b = getattr(own_agent, name), getattr(other_agent, name)
            self.assertEqual(sum(p.numel() for p in a.parameters()), expected)
            for key, value in a.state_dict().items():
                torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
            self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in a.modules()))
        for changes in (dict(success_coef=.1), dict(edge_coef=.01),
                        dict(auxiliary_objective='action_utility_v1'),
                        dict(seed=4100, episodes=1)):
            with self.assertRaises(ValueError):
                runner.validate_config(replace(runner.Config(), **changes))

    def test_mask_only_changes_counts_and_reverts(self):
        original = features.OptimizedGraphSnapshotBuilder._neighborhood_counts
        schema = features.OPTIMIZED_SCHEMA
        engine = Engine(42, 200, self.cfg.reward)
        phase = engine.prepare(self.agent, greedy=True)
        raw = phase.observations[0]['low_self_state']
        with runtime.activated():
            builder = runtime.ObservationBuilder(engine.world)
            builder.set_decision_context(engine.phases)
            actual = builder.obs_mcs(engine.world.MCSs[int(raw[0])])['low_self_state']
            np.testing.assert_array_equal(actual, runtime.mask_states(raw))
        self.assertFalse(np.array_equal(raw, actual))
        split = 1 + features.OPTIMIZED_LAYOUT.node_feature_dim
        np.testing.assert_array_equal(raw[split:], actual[split:])
        self.assertIs(features.OptimizedGraphSnapshotBuilder._neighborhood_counts, original)
        self.assertIs(features.OPTIMIZED_SCHEMA, schema)

    def test_full_scene_reward_and_gae_unchanged_without_auxiliary_labels(self):
        cfg = runner.Config()
        with runtime.activated():
            own_row, own, credits, events = collect(self.agent, cfg, 1, greedy=True)
            other_row, other, ref_credits, ref_events = reference_collect(
                self.agent, utility.Config(), 1, greedy=True)
        self.assertEqual(credits, ref_credits); self.assertEqual(events, ref_events)
        for key, value in own_row.items():
            if key != 'rollout_seconds':
                self.assertEqual(value, other_row[key], key)
        self.assertEqual(len(own), len(other))
        for a, b in zip(own.rows, other.rows):
            self.assertFalse(any(k.startswith(('utility_', 'success_')) for k in a))
            for key in ('advantage', 'return_target', 'mc_return', 'discounted_reward', 'old_log_prob'):
                self.assertEqual(a[key], b[key], key)
        self.assertLessEqual(len(own.graphs), 200)
        for graph in own.graphs:
            state = np.r_[0., graph]
            np.testing.assert_array_equal(state, runtime.mask_states(state))

    def test_real_update_is_exact_ppo_and_attention_receives_gradients(self):
        with runtime.activated():
            _, buffer, _, _ = collect(self.agent, self.cfg, 1)
            with patch('lo_auxiliary.errors', side_effect=AssertionError('Auxiliary invoked')):
                metrics = update(self.agent, buffer, self.cfg, 1)
        self.assertLessEqual(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertEqual(metrics['auxiliary_coefficient'], 0.)
        self.assertEqual(metrics['auxiliary_observed'], 0)
        self.assertEqual(metrics['auxiliary_loss'], 0.)
        self.assertAlmostEqual(metrics['actor_total_loss'], metrics['actor_loss']
                               - self.cfg.entropy_coef * metrics['entropy'], places=6)
        for layer in self.agent.actor.graph_encoder.layers:
            self.assertGreater(float(layer.query.weight.detach().abs().sum()), 0.)
            self.assertIsNotNone(layer.key.weight.grad)

    def test_entry_checkpoint_resume_and_inference_parity(self):
        original_cfg, original_agent = runner.base.Config, runner.base.Agent
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            runner.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '1',
                '--max-steps', '8', '--episodes-per-update', '1', '--epochs', '1',
                '--minibatch', '128', '--microbatch', '32', '--eval-count', '1'])
            checkpoint = output / 'checkpoints/latest_model.pt'
            saved = json.loads((output / 'config.json').read_text())
            self.assertEqual(saved['experiment_version'], runtime.VERSION)
            self.assertEqual(saved['raw_feature_mask'], runtime.FEATURE_MASK)
            self.assertIn('no auxiliary loss', saved['actor_loss_contract'])
            self.assertEqual(saved['success_coef'], 0.)
            self.assertEqual(saved['edge_coef'], 0.)
            loaded, _ = runtime.Agent.load(checkpoint, optimizers=True)
            self.assertTrue(loaded.actor_optimizer.state)
            policy, _ = inference.InferenceAgent.load(checkpoint)
            mine = inference.InferenceEngine(43, 200)
            with runtime.activated():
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
                reference_policy, recorded = ReferencePolicy(), RecordingPolicy()
                for _ in range(200):
                    a, b = mine.prepare(recorded), reference.prepare(reference_policy, greedy=True)
                    self.assertEqual(len(recorded.observations), len(reference_policy.observations))
                    for x, y in zip(recorded.observations, reference_policy.observations):
                        for key in ('low_self_state', 'low_candidates', 'low_candidate_mask', 'candidate_ids'):
                            np.testing.assert_array_equal(x[key], y[key])
                    # Training-only logprob/value/credit metadata are intentionally
                    # absent in inference; compare all physical action fields.
                    keys = ('mode', 'requested_mode', 'target_pos', 'low_candidate_id',
                            'high_option_id', 'recharge_matched', 'low_stay_selected',
                            'low_forced_stay', 'has_quasi_candidate')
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
        self.assertIs(runner.base.Config, original_cfg)
        self.assertIs(runner.base.Agent, original_agent)


if __name__ == '__main__':
    unittest.main()

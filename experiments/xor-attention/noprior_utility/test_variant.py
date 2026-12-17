"""Mask isolation, physical parity, Utility gradients and training integration."""
from copy import deepcopy
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

runtime = importlib.import_module('experiments.xor-attention.noprior_utility.runtime')
runner = importlib.import_module('experiments.xor-attention.noprior_utility.train')
inference = importlib.import_module('experiments.xor-attention.noprior_utility.inference')
import node_features_v15 as features
from lo_auxiliary import errors
from lo_env import Engine
from lo_ppo import update
from lo_rollout import Buffer, collect
from xa_model import Agent as HistoricalAgent
from experiments.baselines.common.test_baselines import physical_state


class VariantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.cfg = replace(runner.Config(), max_steps=8, epochs=2, minibatch=128, microbatch=32)
        self.agent = runtime.Agent()

    def test_mask_changes_only_four_columns_not_edges_or_schema_outside_context(self):
        original_schema = features.OPTIMIZED_SCHEMA
        original_method = features.OptimizedGraphSnapshotBuilder._neighborhood_counts
        engine = Engine(42, 200, self.cfg.reward)
        phase = engine.prepare(self.agent, greedy=True)
        unmasked = phase.observations[0]['low_self_state']
        expected = runtime.mask_states(unmasked)
        self.assertFalse(np.array_equal(unmasked, expected))
        with runtime.activated():
            builder = features.OptimizedObservationBuilder(engine.world)
            builder.set_decision_context(engine.phases)
            own = engine.world.MCSs[int(unmasked[0])]
            actual = builder.obs_mcs(own)['low_self_state']
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(features.OPTIMIZED_SCHEMA, runtime.SCHEMA)
        self.assertIs(features.OPTIMIZED_SCHEMA, original_schema)
        self.assertIs(features.OptimizedGraphSnapshotBuilder._neighborhood_counts, original_method)
        split = 1 + features.OPTIMIZED_LAYOUT.node_feature_dim
        np.testing.assert_array_equal(expected[split:], unmasked[split:])

    def test_architecture_and_initial_parameters_match_existing_attention_model(self):
        torch.manual_seed(99); original = HistoricalAgent()
        torch.manual_seed(99); variant = runtime.Agent()
        for name in ('actor', 'critic'):
            a, b = getattr(original, name).state_dict(), getattr(variant, name).state_dict()
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        self.assertEqual(self.cfg.reward, runner.common.Config().reward)
        self.assertEqual(runner.Config().success_coef, .1)
        self.assertEqual(runner.Config().auxiliary_objective, 'action_utility_v1')

    def test_utility_uses_signed_same_serve_return_and_fixed_old_value(self):
        cfg = replace(self.cfg, gamma=.9, utility_scale=2.)
        b = Buffer()
        b.rows = [dict(decision_id=i, step=step, mcs_id=1, serve_id=10, value=value)
                  for i, step, value in [(1, 0, .2), (2, 2, -.1)]]
        credits = [dict(decision_id=1, step=1, reward=.4),
                   dict(decision_id=2, step=3, reward=-.5)]
        b.finish(0, credits, {10: 4}, 4, cfg, episode_complete=True)
        # First return=.4*.9 + .9**2*(-.5*.9); second=-.5*.9.
        self.assertAlmostEqual(b.rows[0]['utility_target'], (.36 - .3645 - .2) / 2)
        self.assertAlmostEqual(b.rows[1]['utility_target'], (-.45 + .1) / 2)
        self.assertTrue(all(r['utility_mask'] for r in b.rows))
        logits = torch.tensor([[.2, -.3, .7], [.6, .1, -.8]], requires_grad=True)
        labels = torch.tensor([-.4, .3], requires_grad=True)
        batch = dict(action=torch.tensor([1, 2]), mask=torch.ones(2, 3, dtype=torch.bool),
                     utility_target=labels, utility_mask=torch.tensor([True, False]))
        legacy = torch.randn_like(logits, requires_grad=True)
        loss = errors(logits, legacy, batch, cfg)
        torch.testing.assert_close(loss, F.huber_loss(logits[:1, 1], labels[:1].detach(), reduction='none'))
        loss.sum().backward()
        self.assertIsNone(labels.grad); self.assertIsNone(legacy.grad)
        self.assertEqual(torch.count_nonzero(logits.grad).item(), 1)
        self.assertNotEqual(float(logits.grad[0, 1]), 0.)

    def test_full_scene_masked_reference_preserves_inputs_actions_physics_and_reward(self):
        mine, reference = Engine(43, 200, self.cfg.reward), Engine(43, 200, self.cfg.reward)
        mine.world.obs_builder = runtime.ObservationBuilder(mine.world)
        parent = self
        class MaskReference:
            def decide(self, observations, *args, **kwargs):
                transformed = [dict(o, low_self_state=runtime.mask_states(o['low_self_state']))
                               for o in observations]
                return parent.agent.decide(transformed, *args, **kwargs)
        decisions = 0
        for _ in range(200):
            a = mine.prepare(self.agent, greedy=True)
            b = reference.prepare(MaskReference(), greedy=True)
            self.assertEqual(a.selected, b.selected)
            for x, y in zip(a.observations, b.observations):
                np.testing.assert_array_equal(x['low_self_state'], runtime.mask_states(y['low_self_state']))
                for key in ('low_candidates', 'low_candidate_mask', 'candidate_ids'):
                    np.testing.assert_array_equal(x[key], y[key])
                decisions += 1
            self.assertEqual(mine.execute(a), reference.execute(b))
            self.assertEqual(physical_state(mine), physical_state(reference))
            self.assertEqual(mine.current, reference.current)
        self.assertGreater(decisions, 500)
        self.assertEqual(mine.ledger.rows, reference.ledger.rows)
        self.assertEqual(mine.business_events, reference.business_events)

    def test_real_rollout_utility_update_replay_and_attention_gradients(self):
        with runtime.activated():
            row, buffer, _, _ = collect(self.agent, self.cfg, 1)
            labels = [r['utility_target'] for r in buffer.rows]
            self.assertEqual(row['utility_observed'], len(buffer))
            for graph in buffer.graphs:
                state = np.r_[0., graph]
                np.testing.assert_array_equal(state, runtime.mask_states(state))
            metrics = update(self.agent, buffer, self.cfg, 1)
        self.assertLessEqual(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertGreater(metrics['utility_huber_loss'], 0.)
        self.assertEqual(metrics['utility_coefficient'], .1)
        self.assertAlmostEqual(metrics['actor_total_loss'], metrics['actor_loss']
                               - self.cfg.entropy_coef * metrics['entropy']
                               + .1 * metrics['utility_huber_loss'], places=5)
        self.assertEqual(labels, [r['utility_target'] for r in buffer.rows])
        for layer in self.agent.actor.graph_encoder.layers:
            self.assertGreater(float(layer.query.weight.detach().abs().sum()), 0.)
            self.assertIsNotNone(layer.key.weight.grad)

    def test_checkpoint_resume_and_actor_only_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'model.pt'
            with runtime.activated():
                _, buffer, _, _ = collect(self.agent, self.cfg, 1)
                update(self.agent, buffer, self.cfg, 1)
            self.agent.save(checkpoint, dict(config=asdict(self.cfg), episode=1))
            loaded, meta = runtime.Agent.load(checkpoint, optimizers=True)
            self.assertEqual(meta['episode'], 1)
            self.assertTrue(loaded.actor_optimizer.state)
            for name in ('actor', 'critic'):
                for key, value in getattr(self.agent, name).state_dict().items():
                    torch.testing.assert_close(value, getattr(loaded, name).state_dict()[key], rtol=0, atol=0)
            with self.assertRaises(ValueError): HistoricalAgent.load(checkpoint)
            policy, _ = inference.InferenceAgent.load(checkpoint)
            mine = inference.InferenceEngine(44, 200)
            reference = Engine(44, 200, self.cfg.reward)
            reference.world.obs_builder = runtime.ObservationBuilder(reference.world)
            class RecordingPolicy:
                def choose(self, observations, remaining_time):
                    self.observations = observations
                    return policy.choose(observations, remaining_time)
            recorded = RecordingPolicy()
            a, b = mine.prepare(recorded), reference.prepare(loaded, greedy=True)
            self.assertEqual([x.get('low_candidate_id') for x in a.actions],
                             [x.get('low_candidate_id') for x in b.actions])
            for x, y in zip(recorded.observations, b.observations):
                np.testing.assert_array_equal(x['low_self_state'], y['low_self_state'])

    def test_entrypoint_saves_correct_contract_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            runner.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '1',
                         '--max-steps', '8', '--episodes-per-update', '1', '--epochs', '1',
                         '--minibatch', '128', '--microbatch', '32', '--eval-count', '1'])
            checkpoint = output / 'checkpoints/latest_model.pt'
            cfg = json.loads((output / 'config.json').read_text())
            self.assertEqual(cfg['experiment_version'], runtime.VERSION)
            self.assertEqual(cfg['raw_features'], runtime.SCHEMA)
            self.assertEqual(cfg['utility_coefficient'], .1)
            self.assertIn('Utility_Huber', cfg['actor_loss_contract'])
            runner.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '2',
                         '--resume', str(checkpoint)])
            self.assertEqual(json.loads((output / 'completed.json').read_text())['episode'], 2)
            with self.assertRaises(ValueError):
                runner.main(['--device', 'cpu', '--output-dir', str(output), '--resume',
                             str(checkpoint), '--utility-coef', '.2'])
        with self.assertRaises(ValueError): runner.validate_config(replace(self.cfg, success_coef=0.))
        with self.assertRaises(ValueError): runner.validate_config(replace(self.cfg, auxiliary_objective='none'))
        with self.assertRaises(ValueError): runner.validate_config(replace(self.cfg, seed=4100, episodes=1))


if __name__ == '__main__':
    unittest.main()

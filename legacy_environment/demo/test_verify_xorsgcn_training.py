"""Prove optimized collection/update equivalence without changing any process."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train as legacy
from agent_v15_xorsgcn import V15XorSGCNAgent
from collect_v15_xorsgcn import collect_episode, XorSGCNEnv
from config import MCS_CRITIC_STATE_DIM, MCS_HIGH_FEAT_DIM
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from observation import ObservationBuilder
from observation_v15 import GlobalSignedGraphSnapshotBuilder, ObservationBuilderV15
from observation_v15_xorsgcn import XorTrainingObservationBuilder
from reward_v14 import V14OutcomeRewardBuilder
from rollout import HighOptionRolloutBuffer
from rollout_v15_xorsgcn import XorSGCNRolloutBuffer, SuccessEvent, build_success_targets
from train_v15_outcome_reward import V15OutcomeRewardEnv
from trainer_v15_xorsgcn import main, CheckpointSelector, TRAINING_ENGINE_VERSION


class HistoricalEnv(V15OutcomeRewardEnv):
    """Test-only reference: original full observations and frozen-High collector."""
    instances = {}

    def __init__(self, seed=42):
        super().__init__(seed)
        self.steps, self.events = {}, []

    def step(self, actions):
        step = self.world.current_step
        for a in actions:
            decision = int(a.get('low_decision_id', -1))
            if decision >= 0:
                self.steps.setdefault(decision, step)
        result = super().step(actions)
        self.events.extend(SuccessEvent(int(r['low_decision_id']), step,
            int(r['ev_id']), float(r['success_credit'])) for r in self.world.last_low_event_records
            if r['kind'] == 'mcs_success' and int(r['low_decision_id']) >= 0)
        return result


def arguments(seed=3000, steps=12):
    with patch.object(sys, 'argv', ['test', '--seed', str(seed), '--max-steps', str(steps),
                                   '--fixed-high-threshold']):
        args = legacy.parse_args()
    args.share_low_graph_snapshots = True
    args.low_self_state_shared_prefix_dim = 1
    return args


def reference_collect(agent, args, episode=1):
    with patch.object(legacy, 'MultiAgentEnv', HistoricalEnv), \
            patch.object(legacy, 'RewardBuilder', V14OutcomeRewardBuilder), \
            patch.object(legacy, 'LowServeRolloutBuffer', XorSGCNRolloutBuffer):
        row, high, low = legacy.collect_episode(agent, args, episode)
    env = HistoricalEnv.instances.pop(args.seed + episode - 1)
    low.success_targets = build_success_targets(low.transitions, env.steps, env.events,
                                               agent.loss_config.success_gamma)
    return row, high, low


class TrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.agent = V15XorSGCNAgent(MCS_CRITIC_STATE_DIM - MCS_HIGH_FEAT_DIM, hidden_dim=32)

    def test_full_and_truncated_rollouts_match_historical_training_exactly(self):
        for seed, steps in ((3000, 200), (42, 30), (3000, 1)):
            with self.subTest(seed=seed, steps=steps):
                args = arguments(seed, steps)
                torch.manual_seed(9901)
                old_row, old_high, old = reference_collect(copy.deepcopy(self.agent), args)
                torch.manual_seed(9901)
                row, high, new = collect_episode(copy.deepcopy(self.agent), args, 1)
                self.assertEqual(len(old_high), len(high))
                self.assertEqual(len(old), len(new))
                for a, b in zip(old.transitions, new.transitions):
                    for key in ('decision_id', 'serve_option_id', 'mcs_id', 'low_action',
                                'selected_candidate_id', 'duration_steps', 'terminal', 'truncated',
                                'termination_reason', 'option_reward', 'next_value',
                                'advantage', 'return_target'):
                        self.assertEqual(getattr(a, key), getattr(b, key), key)
                a, b = old.as_tensors('cpu'), new.as_tensors('cpu')
                for key in a:
                    if key == 'low_candidates':
                        torch.testing.assert_close(a[key][..., 6:], b[key][..., 6:], rtol=0, atol=0)
                    else:
                        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0, msg=key)
                for key in ('avg_low_reward', 'charge_success_rate', 'avg_mcs_profit'):
                    if key == 'charge_success_rate' and not row['resolved_count']:
                        self.assertTrue(np.isnan(row[key]))
                    else:
                        self.assertEqual(row[key], old_row[key])
                self.assertAlmostEqual(row['low_episode_return_per_mcs'], row['avg_low_reward'] * row['steps'])

    def test_no_legacy_features_topology_iev_or_high_training_work(self):
        def forbidden(*args, **kwargs):
            raise AssertionError('unused historical interface executed')
        with patch.object(ObservationBuilder, 'obs_mcs', forbidden), \
                patch.object(ObservationBuilder, 'obs_iev', forbidden), \
                patch.object(GlobalSignedGraphSnapshotBuilder, '_topology_metrics', forbidden), \
                patch.object(HighOptionRolloutBuffer, 'compute_returns_and_advantages', forbidden), \
                patch.object(legacy, 'collect_episode', forbidden):
            row, _high, low = collect_episode(copy.deepcopy(self.agent), arguments(), 1)
        self.assertGreater(len(low), 0)
        self.assertLessEqual(row['graph_snapshot_build_count'], row['steps'] + 1)
        self.assertGreater(row['mcs_observation_build_count'], 0)

    def test_observations_cached_and_policy_fields_match_original(self):
        env = XorSGCNEnv(3000)
        observations = env.reset()
        fast = env.world.obs_builder
        reference = ObservationBuilderV15(env.world)
        for mcs, obs in observations.items():
            self.assertIs(fast.obs_mcs(mcs), obs)
            expected = reference.obs_mcs(mcs, env.world.FCSs)
            for key in ('low_self_state', 'candidate_ids', 'low_candidate_mask', 'high_action_mask'):
                np.testing.assert_array_equal(obs[key], expected[key])
            np.testing.assert_array_equal(obs['low_candidates'][:, 6:], expected['low_candidates'][:, 6:])
        self.assertEqual(fast.observation_build_count, len(observations))
        self.assertEqual(fast.graph_builder.build_count, 1)
        self.assertIs(fast.global_state(), fast.global_state())

    def test_compact_store_and_diagnostics_switch_preserve_update(self):
        torch.manual_seed(81)
        _row, high, low = collect_episode(copy.deepcopy(self.agent), arguments(), 1)
        dense, compact = low.as_tensors('cpu'), low.as_training_tensors('cpu')
        ix = torch.randperm(len(low))
        for key in compact:
            if key == 'low_self_states':
                torch.testing.assert_close(compact[key][ix], dense[key][ix], rtol=0, atol=0)
            else:
                torch.testing.assert_close(compact[key], dense[key], rtol=0, atol=0)
        a, b = copy.deepcopy(self.agent), copy.deepcopy(self.agent)
        params = (high, low, 1, 1, 64, .2, 0., .01, .5)
        torch.manual_seed(77)
        memory_efficient_ppo_update(a, *params, train_high=False, low_microbatch_size=7)
        with patch.object(low, 'as_tensors', side_effect=AssertionError('full expansion')), \
                patch('memory_efficient_ppo_v16._chunked_preupdate_diagnostics',
                      side_effect=AssertionError('extra diagnostic forward')):
            torch.manual_seed(77)
            metrics = memory_efficient_ppo_update(b, *params, train_high=False,
                low_microbatch_size=7, compact_rollout=True, compute_preupdate_diagnostics=False,
                sample_weighted_metrics=True)
        self.assertNotIn('low_explained_variance', metrics)
        self.assertEqual(metrics['low_rank_loss'], 0)
        self.assertAlmostEqual(metrics['low_actor_total_loss'], metrics['low_actor_loss']
                               - .01 * metrics['low_entropy'] + metrics['low_auxiliary_loss'])
        for net in ('low_actor', 'low_critic'):
            for p, q in zip(getattr(a, net).parameters(), getattr(b, net).parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_checkpoint_selector_preserves_rolling40_rule(self):
        selection = CheckpointSelector()
        rows = [{'charge_success_rate': .8, 'avg_mcs_profit': 10.}] * 40
        self.assertFalse(selection.observe(rows[:39])['is_best_checkpoint_update'])
        self.assertTrue(selection.observe(rows)['is_best_checkpoint_update'])
        self.assertFalse(selection.observe(rows)['is_best_checkpoint_update'])
        self.assertTrue(selection.observe([dict(r, avg_mcs_profit=11.) for r in rows])['is_best_checkpoint_update'])

    def test_standalone_fresh_resume_metadata_append_and_no_monkeypatch(self):
        original_collect, original_update = legacy.collect_episode, legacy.ppo_update
        with tempfile.TemporaryDirectory(prefix='xor-dedicated-train-') as tmp:
            options = ['--device', 'cpu', '--seed', '3000', '--max-steps', '8',
                '--episodes-per-update', '2', '--update-epochs', '1', '--hidden-dim', '32',
                '--low-minibatch-size', '64', '--low-microbatch-size', '7', '--output-dir', tmp]
            with patch('trainer_v15_xorsgcn.plot_curves') as plot:
                main([*options, '--episodes', '2'])
                self.assertEqual(plot.call_count, 1)
                main([*options, '--episodes', '1', '--resume', str(Path(tmp) / 'latest_model.pt')])
                self.assertEqual(plot.call_count, 2)
            config = json.loads((Path(tmp) / 'training_config.json').read_text())
            checkpoint = torch.load(Path(tmp) / 'latest_model.pt', weights_only=False)
            self.assertEqual(config, checkpoint['metadata']['config'])
            self.assertEqual(config['low_reward_design_version'], 'v14_outcome_only')
            self.assertEqual(config['low_candidate_priority_weight'], 0)
            self.assertEqual(config['training_engine_version'], TRAINING_ENGINE_VERSION)
            self.assertEqual(checkpoint['metadata']['episode'], 3)
            self.assertFalse((Path(tmp) / 'high_option_rollout.csv').exists())
            self.assertFalse((Path(tmp) / 'low_option_rollout.csv').exists())
            import pandas as pd
            log = pd.read_csv(Path(tmp) / 'training_log.csv')
            self.assertEqual(log.episode.tolist(), [1, 2, 3])
            self.assertNotIn('low_preupdate_logprob_max_abs_error', log.columns)
            for key in ('high_actor_loss', 'high_critic_loss', 'high_entropy', 'high_sample_count',
                        'actor_loss', 'critic_loss', 'low_rank_loss'):
                self.assertNotIn(key, log.columns)
            for key in ('freeze_high', 'fixed_high_threshold', 'actor_lr', 'critic_lr'):
                self.assertNotIn(key, config)
            with self.assertRaises(ValueError):
                main([*options, '--episodes', '1'])
        self.assertIs(legacy.collect_episode, original_collect)
        self.assertIs(legacy.ppo_update, original_update)


if __name__ == '__main__':
    unittest.main()

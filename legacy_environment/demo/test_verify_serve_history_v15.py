"""Counter/feature checks only: never construct/reset/step a simulator World."""
from __future__ import annotations

import itertools
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from core import MCS
from evaluate_node_features_v15 import OptimizedEvaluationPolicy, evaluate_optimized
import evaluate_node_features_v15 as evaluation
from node_features_v15 import (OptimizedObservationBuilder, OptimizedGraphSnapshotBuilder,
    FIELDS, OPTIMIZED_SCHEMA, OPTIMIZED_LAYOUT, displacement, mcs_forecast, encode_time)
from observation import MCS_STAY_CANDIDATE_ID
from serve_history_v15 import FixedHighPhase, advance_phase, phase_end_reason, phases_for_readout
from test_actor import CheckpointLowAblationPolicy
from config import (AREA_LON_MAX, AREA_LAT_MAX, MAX_WAIT_TIME_STEPS,
                    EV_BATTERY_CAPACITY, MAX_CHARGE_PER_SESSION_KWH)
from train import iev_track_action


class FeatureOnlyBuilder(OptimizedObservationBuilder):
    """Real context/cache handling + real raw MCS rows; no graph or simulation."""
    def obs_mcs(self, mcs):
        return {'high_action_mask': np.asarray([True, True]), 'high_recharge_only': False,
                'low_candidates': np.zeros((1, 10), np.float32),
                'low_candidate_mask': np.asarray([True]),
                'candidate_ids': np.asarray([MCS_STAY_CANDIDATE_ID]),
                'quasi_candidate_count': 1,
                'raw_mcs_rows': self.graph_builder._mcs_features()}


class StayAgent:
    device = torch.device('cpu')
    def eval(self):
        pass

    def select_low_actions_batch(self, observations):
        self.read_rows = [o['raw_mcs_rows'].copy() for o in observations]
        return [{'low_action': 0} for _ in observations]


def state(mode='Serve', duration=0, task_started=False, matched=False, no_candidate=0):
    return dict(mode=mode, duration_steps=duration, task_started=task_started,
                matched=matched, no_candidate_replans=no_candidate)


def feature_world():
    mcss = [MCS(0, [104., 30.65]), MCS(1, [104.001, 30.65])]
    world = SimpleNamespace(current_step=0, MCSs=mcss, EVs=[], FCSs=[])
    world.obs_builder = FeatureOnlyBuilder(world)
    return world


class HistoryChecks(unittest.TestCase):
    def setUp(self):
        # A hard guard, not just a convention: any environment construction in
        # these tests fails immediately, before dataset/reset/step code can run.
        self.guard = patch('collect_v15_xorsgcn.World', side_effect=AssertionError('No simulation allowed'))
        self.guard.start()
        self.addCleanup(self.guard.stop)
        self.world = feature_world()
        self.env = SimpleNamespace(world=self.world)
        self.policy = OptimizedEvaluationPolicy(StayAgent(), 42)
        self.policy.recharge_matcher = Mock()
        self.policy.recharge_matcher.match_all.return_value = []

    def test_busy_neighbor_and_idle_actor_match_training_clock_through_timeout(self):
        idle, busy = self.world.MCSs
        busy.is_idle = False
        training = {busy.id: FixedHighPhase(1, 'Serve')}
        self.policy.active_high_options[busy.id] = state()
        for step in range(14):
            self.world.current_step = step
            for key, phase in list(training.items()):
                if phase_end_reason(phase, self.world.MCSs[key], max_serve_steps=12,
                                    max_no_candidate_replans=3) is not None:
                    del training[key]
            if idle.id not in training:
                training[idle.id] = FixedHighPhase(step + 2, 'Serve')
            self.policy.build_actions(self.env, [idle], [self.world.obs_builder.obs_mcs(idle)])
            self.assertEqual(set(self.policy.active_high_options), set(training))
            rows = self.policy.agent.read_rows[0]
            for mcs in (idle, busy):
                duration = training[mcs.id].duration if mcs.id in training else 0
                self.assertAlmostEqual(rows[mcs.id, 12], duration / 12, places=6)
                if mcs.id in training:
                    self.assertEqual(self.policy.active_high_options[mcs.id]['duration_steps'], duration)
            for key, phase in training.items():
                advance_phase(phase, self.world.MCSs[key])
        self.assertNotIn(busy.id, self.policy.active_high_options)

    def test_same_step_reads_and_actions_do_not_double_increment_clock(self):
        mcs = self.world.MCSs[0]
        self.policy._history_step = 3
        self.world.current_step = 4
        saved = state(duration=3)
        self.policy.active_high_options[mcs.id] = saved
        for _ in range(3):
            self.policy._synchronize_high_options(self.env, [], {})
            self.policy._advance_option_on_action(saved)
        self.assertEqual(saved['duration_steps'], 4)

    def test_busy_option_ages_even_with_no_acting_mcs(self):
        mcs = self.world.MCSs[1]
        mcs.is_idle = False
        self.policy.active_high_options[mcs.id] = state()
        self.policy.build_actions(self.env, [], [])
        self.world.current_step = 5
        self.policy.build_actions(self.env, [], [])
        self.assertEqual(self.policy.active_high_options[mcs.id]['duration_steps'], 5)
        self.assertEqual(self.world.obs_builder.graph_builder.decision_context[mcs.id], (5, 0))

    def test_completed_option_starts_new_history_at_zero_and_refreshes_cache(self):
        mcs = self.world.MCSs[0]
        self.policy._history_step = 8
        self.world.current_step = 9
        self.policy.active_high_options[mcs.id] = state(duration=8, task_started=True)
        self.world.obs_builder.graph_builder.decision_context = {mcs.id: (8, 2)}
        self.world.obs_builder.graph_builder._cached_snapshot = np.ones(1)
        self.world.obs_builder._observations = {mcs.id: {'stale': True}}
        self.policy.build_actions(self.env, [mcs], [self.world.obs_builder.obs_mcs(mcs)])
        self.assertEqual(self.policy.active_high_options[mcs.id]['duration_steps'], 0)
        self.assertEqual(self.policy.agent.read_rows[0][mcs.id, 12], 0)
        self.assertIsNone(self.world.obs_builder.graph_builder._cached_snapshot)
        self.assertFalse(self.world.obs_builder._observations)

    def test_matched_busy_mcs_not_closed_by_old_no_candidate_counter(self):
        mcs = self.world.MCSs[1]
        mcs.is_idle = False
        self.policy._history_step = 0
        self.world.current_step = 1
        self.policy.active_high_options[mcs.id] = state(no_candidate=3)
        self.policy._synchronize_high_options(self.env, [], {})
        self.assertTrue(self.policy.active_high_options[mcs.id]['task_started'])
        self.assertEqual(self.policy.active_high_options[mcs.id]['duration_steps'], 1)

    def test_unmatched_no_candidate_recharge_only_and_terminal_close_like_training(self):
        mcs = self.world.MCSs[0]
        cases = ((state(no_candidate=3), {}, False, False),
                 (state(), {'high_recharge_only': True}, False, False),
                 (state(), {}, True, False), (state(), {}, False, True))
        for option, observation, broken, stranded in cases:
            mcs.is_broken, mcs.is_energy_stranded = broken, stranded
            self.policy.active_high_options = {mcs.id: option}
            self.policy._synchronize_high_options(self.env, [mcs], {mcs: observation})
            self.assertFalse(self.policy.active_high_options)

    def test_environment_clock_reset_is_not_silently_reused(self):
        self.policy._history_step = 10
        self.world.current_step = 0
        with self.assertRaisesRegex(ValueError, 'reset'):
            self.policy._synchronize_high_options(self.env, [], {})

    def test_truncated_bootstrap_uses_next_frontier_history_without_changing_labels(self):
        idle, busy = self.world.MCSs
        busy.is_idle = False
        cases = ((12, False, 0, False), (5, True, 0, False),
                 (5, False, 3, False), (5, False, 0, True))
        for duration, completed, replans, recharge_only in cases:
            phases = {idle.id: FixedHighPhase(1, 'Serve', duration, completed,
                                              no_candidate_replans=replans),
                      busy.id: FixedHighPhase(2, 'Serve', 5, True)}
            visible = phases_for_readout(phases, {m.id: m for m in self.world.MCSs},
                max_serve_steps=12, max_no_candidate_replans=3,
                recharge_only_ids={idle.id} if recharge_only else set())
            self.world.obs_builder.set_decision_context(visible)
            rows = self.world.obs_builder.graph_builder._mcs_features()
            self.assertEqual(rows[idle.id, 12], 0.)
            self.assertAlmostEqual(rows[busy.id, 12], 5 / 12, places=6)
            self.assertEqual(phases[idle.id].duration, duration)
            self.assertEqual(phases[idle.id].task_started, completed)
        phases = {idle.id: FixedHighPhase(1, 'Serve', 4)}
        self.assertEqual(phases_for_readout(phases, {idle.id: idle},
            max_serve_steps=12, max_no_candidate_replans=3), phases)

    def test_legacy_evaluator_keeps_original_counter_and_busy_lifecycle(self):
        old = CheckpointLowAblationPolicy(StayAgent(), 'learned', 42, high_mode='threshold')
        mcs = self.world.MCSs[1]
        mcs.is_idle = False
        old.active_high_options[mcs.id] = state(duration=2)
        self.world.current_step = 8
        old._synchronize_high_options(self.env, [], {})
        self.assertEqual(old.active_high_options[mcs.id]['duration_steps'], 2)
        old._advance_option_on_action(old.active_high_options[mcs.id])
        self.assertEqual(old.active_high_options[mcs.id]['duration_steps'], 3)

    def test_checkpoint_custom_limits_reach_new_evaluator_and_bindings_restore(self):
        original_env, original_policy = evaluation.common.V12MultiAgentEnv, evaluation.common.V12CheckpointPolicy
        def without_environment(**kwargs):
            policy = evaluation.common.V12CheckpointPolicy(kwargs['agent'], 42)
            self.assertEqual((policy.max_serve_steps, policy.max_no_candidate_replans), (20, 7))
            return {}
        with patch.object(evaluation.common, 'evaluate_scenario', side_effect=without_environment):
            agent = StayAgent()
            agent.ARCHITECTURE = 'unit-test'
            evaluate_optimized(agent, None, {'config': {'max_serve_option_steps': 20,
                'max_no_candidate_low_replans': 7}}, 42, 200, 'unit-test')
        self.assertIs(evaluation.common.V12MultiAgentEnv, original_env)
        self.assertIs(evaluation.common.V12CheckpointPolicy, original_policy)

    def test_shared_boundary_rules_equal_prior_collector_for_all_flag_combinations(self):
        def prior(p, m):
            if m.is_broken or m.is_energy_stranded:
                return 'terminal'
            elif p.mode == 'Recharge':
                if p.recharge_matched and m.is_idle:
                    return 'recharge_completed'
            elif p.task_started and m.is_idle:
                return 'serve_completed'
            elif p.duration >= 12:
                return 'serve_timeout_after_match' if p.task_started else 'serve_timeout_before_match'
            elif not p.task_started and p.no_candidate_replans >= 3:
                return 'no_candidate_replans'
            elif m.is_idle and m.recharge_only:
                return 'recharge_only'
        for flags in itertools.product((False, True), repeat=7):
            broken, stranded, idle, task, matched, started, recharge_only = flags
            mcs = SimpleNamespace(is_broken=broken, is_energy_stranded=stranded,
                is_idle=idle, is_task=task, recharge_only=recharge_only)
            for mode, duration, replans in itertools.product(('Serve', 'Recharge'), (0, 11, 12), (0, 2, 3)):
                phase = FixedHighPhase(1, mode, duration, started, matched, replans)
                self.assertEqual(phase_end_reason(phase, mcs, max_serve_steps=12,
                    max_no_candidate_replans=3, recharge_only=recharge_only), prior(phase, mcs))


class RawFeatureStaticChecks(unittest.TestCase):
    """Read fabricated state records only, no World, reset or step calls."""
    def test_ev_direction_deadline_coordinates_and_schema_dimensions(self):
        ev = SimpleNamespace(pos=[AREA_LON_MAX + .01, AREA_LAT_MAX + .01],
            track=[[104., 30.6], [104.01, 30.61]], track_index=0,
            remain=20., need_power=100., is_quasi=False, is_iev=True,
            wait_time_steps=MAX_WAIT_TIME_STEPS)
        builder = OptimizedGraphSnapshotBuilder(SimpleNamespace(EVs=[ev]))
        row = builder._ev_features()[0]
        np.testing.assert_allclose(row[2:4], displacement(ev.pos, iev_track_action(ev)['target_pos']))
        self.assertGreater(row[0], .5)
        self.assertAlmostEqual(row[8], 4 / 5)
        self.assertAlmostEqual(row[4], 20 / EV_BATTERY_CAPACITY)
        self.assertAlmostEqual(row[5], 100 / MAX_CHARGE_PER_SESSION_KWH)
        self.assertEqual([len(FIELDS[k]) for k in ('mcs', 'fcs', 'ev')], [18, 10, 13])
        ev.track_index = 1
        np.testing.assert_array_equal(builder._ev_features()[0, 2:4], [0., 0.])
        self.assertEqual(OPTIMIZED_LAYOUT.node_feature_dim, 10 * 18 + 5 * 10 + 300 * 13)

    def test_mcs_state_forecast_and_fcs_release_read_current_state_without_mutation(self):
        world = feature_world()
        mcs, target = world.MCSs
        mcs.is_idle = False
        mcs.current_target = target
        mcs.current_target_pos = [104.001, 30.65]
        mcs.charge_power_kwh, mcs.charge_time_remain_min = 20., 10.
        mcs.remain = 100.
        forecast = mcs_forecast(mcs)
        self.assertGreater(forecast[0], encode_time(10.))
        self.assertLess(forecast[1], 80. / 300)
        row = world.obs_builder.graph_builder._mcs_features()[0]
        np.testing.assert_array_equal(row[5:9], [0., 1., 0., 0.])
        mcs.is_broken = True
        np.testing.assert_array_equal(world.obs_builder.graph_builder._mcs_features()[0, 5:9], [0, 0, 0, 1])
        self.assertEqual(mcs_forecast(mcs), (1., 0.))
        fcs = SimpleNamespace(num_slots=3, capacity=3, available_slots=1,
            pos=[104.02, 30.65], slot_target=[None, target, target],
            slot_charge_remain_min=[0., 30., 5.])
        builder = OptimizedGraphSnapshotBuilder(SimpleNamespace(FCSs=[fcs]))
        rows = builder._fcs_features()[0]
        self.assertEqual(rows[3], 0.)
        self.assertGreater(rows[4], encode_time(5.))
        self.assertGreater(rows[5], rows[4])
        self.assertEqual((mcs.remain, mcs.charge_power_kwh), (100., 20.))
        self.assertEqual(fcs.slot_charge_remain_min, [0., 30., 5.])

    def test_neighbor_counts_are_business_counts_from_existing_edges(self):
        world = feature_world()
        world.MCSs[1].is_idle = False
        world.EVs = [SimpleNamespace(is_quasi=True, is_iev=False),
                     SimpleNamespace(is_quasi=False, is_iev=True)]
        world.FCSs = [SimpleNamespace(available_slots=2)]
        me = np.ones((2, 2), bool)
        fe = np.ones((1, 2), bool)
        mm = np.asarray([[False, True], [True, False]])
        mf = np.ones((2, 1), bool)
        ff = np.zeros((1, 1), bool)
        ee = mm.copy()
        values = world.obs_builder.graph_builder._neighborhood_counts((me, fe, mm, mf, ff, ee))
        expected = np.asarray([[1, 1, 0, 2], [1, 1, 1, 2], [1, 1, 1, 0],
                               [0, 1, 1, 2], [1, 0, 1, 2]], np.float32)
        np.testing.assert_allclose(np.concatenate(values),
            np.log1p(expected) / np.log1p(OPTIMIZED_SCHEMA['neighbor_count_maxima']), atol=1e-7)

    def test_global_success_matches_business_semantics_with_retained_charge_position(self):
        world = feature_world()
        a = SimpleNamespace(is_charged=True, fail_charge=False, charge_pos=[104., 30.65],
                            is_quasi=False, is_iev=False, need_power=10.)
        b = SimpleNamespace(is_charged=False, fail_charge=True, charge_pos=None,
                            is_quasi=False, is_iev=False, need_power=10.)
        world.EVs = [a, b]
        state = world.obs_builder.global_state()
        self.assertEqual(state.shape, (20,))
        np.testing.assert_array_equal(state[17:19], [.5, .5])
        self.assertEqual(a.charge_pos, [104., 30.65])
        self.assertTrue(a.is_charged)

    def test_explicit_width_is_independent_of_raw_feature_layout(self):
        from global_xor_sgcn_v15 import GlobalXorSGCNEncoder
        from agent_v15_gcn_fresh import FreshGCNEncoder
        for cls in (GlobalXorSGCNEncoder, FreshGCNEncoder):
            kwargs = {'hidden_dim': 10} if cls is GlobalXorSGCNEncoder else {'dimension_profile': 'legacy'}
            legacy = cls(node_features='legacy', **kwargs)
            optimized = cls(node_features='optimized', **kwargs)
            self.assertEqual(optimized.raw_node_dims, (18, 10, 13))
            self.assertEqual(optimized.mcs_encoder[0].out_features, 10)
            self.assertEqual(optimized.output_dim, 20)
            self.assertEqual({k: v.shape for k, v in legacy.layers.state_dict().items()},
                             {k: v.shape for k, v in optimized.layers.state_dict().items()})


if __name__ == '__main__':
    unittest.main()

"""Raw feature numerics, simulator parity, version guards and PPO smoke tests."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agent_v15_gcn_fresh import FreshGCNAgent
from agent_v15_xorsgcn import V15XorSGCNAgent
from collect_v15_xorsgcn import (OptimizedXorSGCNEnv, FixedHighPhase,
                                collect_episode)
from config import (AREA_LON_MIN, AREA_LON_MAX, AREA_LAT_MIN, AREA_LAT_MAX,
                    MAX_WAIT_TIME_STEPS, MOVE_SPEED, POWER_UNIT, MCS_BATTERY_CAPACITY)
from core import SlotState, euclidean_distance
from loss_v15_xorsgcn import XorLossConfig
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from node_features_v15 import (FIELDS, OPTIMIZED_LAYOUT, OPTIMIZED_SCHEMA,
    OptimizedGraphSnapshotBuilder, OptimizedObservationBuilder, displacement,
    position, mcs_forecast, travel_min, encode_time, feature_spec)
from observation_v15_xorsgcn import TrainingGraphSnapshotBuilder
from train import iev_track_action
from trainer_v15_xorsgcn import parse_args, main


class FeatureChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.env = OptimizedXorSGCNEnv(3000)
        cls.env.reset()

    def setUp(self):
        env = OptimizedXorSGCNEnv(3000)
        env.reset()
        self.world = env.world
        self.builder = OptimizedGraphSnapshotBuilder(self.world)

    def test_ev_next_waypoint_matches_actual_action_including_end_of_track(self):
        ev = self.world.EVs[0]
        ev.pos = [104., 30.6]
        ev.track = [list(ev.pos), [104.01, 30.61], [104.02, 30.62]]
        for index in (0, 1, 2):
            ev.track_index = index
            expected = iev_track_action(ev)['target_pos']
            self.assertEqual(list(self.builder._next_ev_waypoint(ev)), expected)
            actual = self.builder._ev_features()[0, 2:4]
            np.testing.assert_allclose(actual, displacement(ev.pos, expected))
        ev.track = []
        np.testing.assert_array_equal(self.builder._ev_features()[0, 2:4], [0., 0.])

    def test_positions_preserve_out_of_map_coordinates_for_every_node_type(self):
        center = [(AREA_LON_MIN + AREA_LON_MAX) / 2, (AREA_LAT_MIN + AREA_LAT_MAX) / 2]
        np.testing.assert_array_equal(position(center), [0., 0.])
        p = [AREA_LON_MAX + .02, AREA_LAT_MAX + .02]
        q = [AREA_LON_MAX + .04, AREA_LAT_MAX + .04]
        self.assertGreater(position(q)[0], position(p)[0])
        for node in (self.world.EVs[0], self.world.MCSs[0], self.world.FCSs[0]):
            node.pos = p
        for rows in (self.builder._ev_features(), self.builder._mcs_features(), self.builder._fcs_features()):
            np.testing.assert_allclose(rows[0, :2], position(p))
        self.assertGreater(displacement(center, q)[0], .5)

    def test_ev_wait_real_deadline_and_removed_inactive_state_fields(self):
        ev = self.world.EVs[0]
        ev.need_charge, ev.is_normal, ev.is_charged, ev.fail_charge = True, False, False, False
        ev.wait_time_steps = MAX_WAIT_TIME_STEPS
        ev.need_power = 200.
        row = self.builder._ev_features()[0]
        self.assertAlmostEqual(row[8], MAX_WAIT_TIME_STEPS / (MAX_WAIT_TIME_STEPS + 1))
        self.assertEqual(row[6:8].tolist(), [0., 1.])
        self.assertGreater(row[5], 2.)  # Demand information is not hard-clipped.
        for field in ('charging', 'success', 'failed'):
            self.assertNotIn(field, FIELDS['ev'])

    def test_global_business_success_keeps_charge_pos_and_does_not_mutate_evs(self):
        for ev in self.world.EVs:
            ev.is_charged = ev.fail_charge = False
        a, b = self.world.EVs[:2]
        a.is_charged, a.charge_pos = True, [104., 30.6]
        b.fail_charge = True
        builder = OptimizedObservationBuilder(self.world)
        state = builder.global_state()
        self.assertEqual(state.shape, (20,))
        np.testing.assert_array_equal(state[17:19], [.5, .5])
        self.assertEqual(a.charge_pos, [104., 30.6])
        self.assertTrue(a.is_charged)

    def test_mcs_one_hot_preserves_unavailable_safety_priority(self):
        mcs = self.world.MCSs[0]
        for state in ('idle', 'serving', 'recharging', 'unavailable'):
            mcs.is_idle = state == 'idle'
            mcs.is_recharging = state in ('recharging', 'unavailable')
            mcs.is_broken = state == 'unavailable'
            mcs.is_energy_stranded = False
            row = self.builder._mcs_features()[0]
            expected = [float(state == s) for s in ('idle', 'serving', 'recharging', 'unavailable')]
            np.testing.assert_array_equal(row[5:9], expected)
        mcs.is_broken, mcs.is_energy_stranded = False, True
        np.testing.assert_array_equal(self.builder._mcs_features()[0, 5:9], [0, 0, 0, 1])
        self.assertEqual(mcs_forecast(mcs), (1., 0.))

    def test_mcs_forecast_accounts_for_both_arrivals_and_pending_energy(self):
        mcs, ev = self.world.MCSs[0], self.world.EVs[0]
        target = [104., 30.65]
        mcs.pos, ev.pos = [104.001, 30.65], [104.02, 30.65]
        mcs.is_idle = mcs.is_broken = mcs.is_energy_stranded = mcs.is_recharging = False
        mcs.current_target, mcs.current_target_pos = ev, target
        mcs.is_arrive = ev.is_arrive = False
        mcs.remain, mcs.charge_power_kwh, mcs.charge_time_remain_min = 100., 20., 10.
        eta, energy = mcs_forecast(mcs)
        own = euclidean_distance(*mcs.pos, *target)
        other = euclidean_distance(*ev.pos, *target)
        self.assertAlmostEqual(eta, encode_time(max(own, other) / MOVE_SPEED / 60 + 10))
        self.assertAlmostEqual(energy, (100 - own / 1000 * POWER_UNIT - 20) / MCS_BATTERY_CAPACITY)
        mcs.is_recharging = True
        eta, energy = mcs_forecast(mcs)
        self.assertAlmostEqual(eta, encode_time(own / MOVE_SPEED / 60 + 10))
        self.assertAlmostEqual(energy, (100 - own / 1000 * POWER_UNIT + 20) / MCS_BATTERY_CAPACITY)

    def test_fcs_release_includes_inbound_travel_and_is_slot_permutation_invariant(self):
        fcs, ev = self.world.FCSs[0], self.world.EVs[0]
        fcs.pos, ev.pos, ev.is_arrive = [104., 30.65], [104.02, 30.65], False
        fcs.slot_target = [None, ev, ev]
        fcs.slot_charge_remain_min = [0., 5., 30.]
        fcs.slot_states = [SlotState.AVAILABLE, SlotState.OCCUPIED, SlotState.OCCUPIED]
        row = self.builder._fcs_features()[0]
        expected = [0., encode_time(travel_min(ev, fcs.pos) + 5), encode_time(travel_min(ev, fcs.pos) + 30)]
        np.testing.assert_allclose(row[3:6], expected)
        self.assertAlmostEqual(row[2], 1 / 3)
        for key in ('slot_target', 'slot_charge_remain_min', 'slot_states'):
            setattr(fcs, key, list(reversed(getattr(fcs, key))))
        np.testing.assert_array_equal(self.builder._fcs_features()[0], row)
        self.assertLess(encode_time(1000), encode_time(2000))

    def test_neighbor_counts_match_explicit_edge_enumeration_without_self(self):
        relations = self.builder._relations()
        me, fe, mm, mf, ff, ee = relations[:6]
        adjacency = np.block([[mm, mf, me], [mf.T, ff, fe], [me.T, fe.T, ee]])
        m, f, e = self.world.MCSs, self.world.FCSs, self.world.EVs
        values = np.zeros((len(m) + len(f) + len(e), 4), np.float32)
        values[len(m) + len(f):, :2] = [[v.is_quasi, v.is_iev] for v in e]
        values[:len(m), 2] = [v.is_idle and not v.is_recharging and not v.is_broken and not v.is_energy_stranded for v in m]
        values[len(m):len(m) + len(f), 3] = [v.available_slots for v in f]
        expected = np.asarray([values[np.flatnonzero(row)].sum(0) for row in adjacency])
        maxima = OPTIMIZED_SCHEMA['neighbor_count_maxima']
        actual = np.concatenate(self.builder._neighborhood_counts(relations))
        np.testing.assert_allclose(actual, np.log1p(expected) / np.log1p(maxima), atol=1e-7)
        self.assertFalse(adjacency.diagonal().any())

    def test_topology_candidates_and_snapshot_sharing_are_unchanged(self):
        old = TrainingGraphSnapshotBuilder(self.world)
        old_snapshot, _, _ = old.build()
        snapshot, _, _ = self.builder.build()
        np.testing.assert_array_equal(old_snapshot[-feature_spec()[1].edge_byte_count:],
                                      snapshot[-OPTIMIZED_LAYOUT.edge_byte_count:])
        new_builder = OptimizedObservationBuilder(self.world)
        from observation_v15_xorsgcn import XorTrainingObservationBuilder
        old_builder = XorTrainingObservationBuilder(self.world)
        for mcs in self.world.MCSs:
            a, b = old_builder.obs_mcs(mcs), new_builder.obs_mcs(mcs)
            for field in ('low_candidates', 'candidate_ids', 'low_candidate_mask', 'high_action_mask'):
                np.testing.assert_array_equal(a[field], b[field])
        self.assertEqual(new_builder.graph_builder.build_count, 1)

    def test_phase_history_refreshes_and_resets_without_ids_in_features(self):
        builder = OptimizedObservationBuilder(self.world)
        mcs = self.world.MCSs[0]
        phase = FixedHighPhase(123456, 'Serve', duration=6, no_candidate_replans=2)
        builder.set_decision_context({mcs.id: phase})
        a = builder.obs_mcs(mcs)['low_self_state'].copy()
        rows = a[1:1 + OPTIMIZED_LAYOUT.mcs_features].reshape(len(self.world.MCSs), -1)
        self.assertAlmostEqual(rows[0, 12], .5)
        self.assertAlmostEqual(rows[0, 13], 2 / 3, places=6)
        phase.option_id = 999999
        builder.set_decision_context({mcs.id: phase})
        np.testing.assert_array_equal(builder.obs_mcs(mcs)['low_self_state'], a)
        builder.set_decision_context({})
        b = builder.obs_mcs(mcs)['low_self_state']
        self.assertEqual(b[1 + 12], 0.)
        self.assertEqual(b[1 + 13], 0.)
        builder.invalidate()
        self.assertFalse(builder.graph_builder.decision_context)

    def test_same_scripted_actions_produce_identical_full_episode_rewards_and_outcomes(self):
        class ScriptAgent:
            loss_config = XorLossConfig()
            def select_low_actions_batch(self, observations):
                return [{'low_action': int(o['low_candidate_mask'][1]), 'low_log_prob': 0.}
                        for o in observations]
            def get_low_values_batch(self, global_states, self_states, candidates, masks):
                return np.zeros(len(self_states))
        args, _ = parse_args(['--seed', '3000', '--max-steps', '200'])
        agent = ScriptAgent()
        agent.node_features = 'legacy'
        old_row, _, old = collect_episode(agent, args, 1)
        agent.node_features = 'optimized'
        row, _, new = collect_episode(agent, args, 1)
        for key in row:
            if 'build_count' not in key:
                self.assertEqual(row[key], old_row[key], key)
        self.assertLessEqual(row['graph_snapshot_build_count'], 201)
        self.assertEqual(len(old.transitions), len(new.transitions))
        fields = ('selected_candidate_id', 'low_action', 'duration_steps', 'option_reward',
                  'advantage', 'return_target', 'termination_reason')
        for a, b in zip(old.transitions, new.transitions):
            self.assertEqual([getattr(a, f) for f in fields], [getattr(b, f) for f in fields])
        self.assertEqual(old.success_targets, new.success_targets)

    def test_both_agents_preserve_latent_widths_and_guard_feature_versions(self):
        observations = list(self.env.observations().values())
        states = torch.tensor(np.stack([o['low_self_state'] for o in observations]))
        for cls in (V15XorSGCNAgent, FreshGCNAgent):
            with self.subTest(model=cls.__name__), tempfile.TemporaryDirectory(prefix='raw-feature-check-') as tmp:
                agent = cls(20, node_features='optimized')
                width = 32
                encoder = agent.low_actor.graph_encoder
                self.assertEqual(encoder.raw_node_dims, (18, 10, 13))
                self.assertEqual(encoder.mcs_encoder[0].out_features, width)
                self.assertEqual(agent.low_actor.mcs_projection.out_features, width)
                self.assertEqual(agent.low_critic.value_head[0].out_features, 128)
                embeddings = encoder(states)
                self.assertEqual(embeddings[1].shape[-1], width * 2)
                path = Path(tmp) / 'model.pt'
                agent.save(path)
                loaded, _ = cls.from_checkpoint(path)
                self.assertEqual(loaded.node_features, 'optimized')
                torch.testing.assert_close(encoder(states)[1], loaded.low_actor.graph_encoder(states)[1], rtol=0, atol=0)
                with self.assertRaisesRegex(ValueError, 'raw node feature versions'):
                    cls(20).load(path)
                cls(20).save(path)
                legacy, _ = cls.from_checkpoint(path)
                self.assertEqual(legacy.node_features, 'legacy')
                with self.assertRaisesRegex(ValueError, 'raw node feature versions'):
                    agent.load(path)

    def test_optimized_evaluation_uses_same_common_metrics_for_both_agents(self):
        from test_v15_xorsgcn import evaluate as xor_evaluate
        from test_v15_gcn_fresh import evaluate as gcn_evaluate
        for cls, evaluate in ((V15XorSGCNAgent, xor_evaluate), (FreshGCNAgent, gcn_evaluate)):
            agent = cls(20, node_features='optimized')
            row = evaluate(agent, Path('test.pt'), {'episode': 1}, 3000, 15)
            self.assertEqual(row['scenario_seed'], 3000)
            self.assertTrue(0 <= row['ev_charge_success_ratio'] <= 1)
            self.assertEqual(row['policy_type'], agent.ARCHITECTURE)

    def test_optimized_both_agents_ppo_replay_and_graph_gradients(self):
        args, _ = parse_args(['--seed', '3000', '--max-steps', '20'])
        for cls in (V15XorSGCNAgent, FreshGCNAgent):
            agent = cls(20, node_features='optimized')
            _row, high, low = collect_episode(agent, args, 1)
            before = [p.detach().clone() for p in agent.low_actor.graph_encoder.parameters()]
            stats = memory_efficient_ppo_update(agent, high, low, 1, 1, 64, .2, 0., .01, .5,
                train_high=False, low_microbatch_size=8, compact_rollout=True,
                sample_weighted_metrics=True)
            self.assertLess(stats['low_preupdate_logprob_max_abs_error'], 2e-6)
            self.assertTrue(np.isfinite(stats['low_actor_total_loss']))
            self.assertTrue(np.isfinite(stats['low_critic_loss']))
            self.assertTrue(any(not torch.equal(a, b) for a, b in
                zip(before, agent.low_actor.graph_encoder.parameters())))
            for network in (agent.low_actor, agent.low_critic):
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                                    for p in network.parameters()))

    def test_optimized_short_train_resume_schema_and_cross_version_rejection(self):
        with tempfile.TemporaryDirectory(prefix='node-feature-train-') as tmp:
            options = ['--device', 'cpu', '--seed', '3000', '--max-steps', '12',
                '--episodes-per-update', '1', '--update-epochs', '1',
                '--low-minibatch-size', '64', '--low-microbatch-size', '8', '--output-dir', tmp]
            with patch('trainer_v15_xorsgcn.plot_curves'):
                main([*options, '--episodes', '1'])
                path = Path(tmp) / 'latest_model.pt'
                self.assertEqual(torch.load(path, weights_only=False)['feature_schema'], OPTIMIZED_SCHEMA)
                main([*options, '--episodes', '1', '--resume', str(path)])
                with self.assertRaises(ValueError):
                    main([*options, '--episodes', '1', '--resume', str(path), '--node-features', 'legacy'])


if __name__ == '__main__':
    unittest.main()

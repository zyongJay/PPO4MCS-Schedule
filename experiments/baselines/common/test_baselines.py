"""Physical parity and proof that rule runs do not build observations/rewards."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np

from experiments.baselines.common import environment
from experiments.baselines.common.environment import RuleEngine, initial_world_hash, legal_quasi
from experiments.baselines.static.policy import StaticPolicy
from experiments.baselines.random.policy import RandomPolicy
from lo_env import Engine, high_mode
from lo_reward import RewardConfig, Ledger
from lo_matching import diagnose_component
from core import MCS, SlotState
from node_features_v15 import OptimizedGraphSnapshotBuilder
from observation import MCS_STAY_CANDIDATE_ID, ObservationBuilder
from experiments.baselines.common.evaluation import FIXED_SEEDS, validate_scenes


class SceneProtocolTests(unittest.TestCase):
    def test_formal_uses_exact_user_fixed_100_scenes(self):
        validate_scenes(list(range(4100, 4200)), 200, 'formal')
        self.assertEqual(len(FIXED_SEEDS), 100)
        for seeds, steps in [(list(range(6000, 6200)), 200),
                             (list(range(4100, 4199)), 200),
                             (list(range(4100, 4200)), 199),
                             (list(reversed(FIXED_SEEDS)), 200)]:
            with self.assertRaises(ValueError):
                validate_scenes(seeds, steps, 'formal')

    def test_smoke_uses_subset_and_rejects_duplicate_or_other_scenes(self):
        validate_scenes([4100, 4101], 3, 'smoke')
        for seeds in ([], [4100, 4100], [4099], [4200]):
            with self.assertRaises(ValueError):
                validate_scenes(seeds, 3, 'smoke')


class ReferenceAdapter:
    """Test-only bridge to run an identical rule through the old RL interface."""
    def __init__(self, policy):
        self.policy = policy

    def decide(self, observations, global_state, context, uniforms, *, greedy=False):
        choices = []
        for obs, uniform in zip(observations, uniforms):
            valid = np.flatnonzero(obs['low_candidate_mask'])
            ids = tuple(int(obs['candidate_ids'][i]) for i in valid)
            candidate = (self.policy.select(ids, uniform) if self.policy.uses_randomness
                         else self.policy.select())
            choices.append(int(valid[ids.index(candidate)]))
        return choices, [0.] * len(choices), [0.] * len(choices)


def forbidden_learning_work():
    stack = ExitStack()
    fail = AssertionError('Baseline constructed observations or learning rewards')
    for cls, name in [(ObservationBuilder, 'obs_mcs'), (ObservationBuilder, 'obs_iev'),
                      (ObservationBuilder, 'build_global_state'),
                      (OptimizedGraphSnapshotBuilder, 'build'), (Ledger, '__init__')]:
        stack.enter_context(patch.object(cls, name, side_effect=fail))
    stack.enter_context(patch('lo_matching.diagnose_component', side_effect=fail))
    return stack


class SelectorTests(unittest.TestCase):
    def test_static_and_uniform_random_including_stay(self):
        self.assertEqual(StaticPolicy().select(), MCS_STAY_CANDIDATE_ID)
        ids = (MCS_STAY_CANDIDATE_ID, 12, 14)
        self.assertEqual([RandomPolicy().select(ids, u) for u in (1 / 6, .5, 5 / 6)], list(ids))
        self.assertEqual(RandomPolicy().select(ids, 0.), MCS_STAY_CANDIDATE_ID)
        self.assertEqual(RandomPolicy().select(ids, np.nextafter(1., 0.)), 14)

    def test_no_candidates_and_invalid_uniforms(self):
        ids = (MCS_STAY_CANDIDATE_ID,)
        self.assertEqual(RandomPolicy().select(ids, .9), MCS_STAY_CANDIDATE_ID)
        with self.assertRaises(ValueError):
            RandomPolicy().select((), .5)
        for u in (-.1, 1., float('nan')):
            with self.assertRaises(ValueError):
                RandomPolicy().select(ids, u)

    def test_policy_does_not_touch_global_rng(self):
        before_python, before_numpy = random.getstate(), np.random.get_state()
        RandomPolicy().select((MCS_STAY_CANDIDATE_ID, 12), .5)
        self.assertEqual(before_python, random.getstate())
        after_numpy = np.random.get_state()
        self.assertEqual(before_numpy[0], after_numpy[0])
        np.testing.assert_array_equal(before_numpy[1], after_numpy[1])
        self.assertEqual(before_numpy[2:], after_numpy[2:])

    def test_safety_filter_precedes_urgency_topk(self):
        def ev(eid, remain, lon):
            return SimpleNamespace(id=eid, remain=remain, pos=[lon, 30.], is_quasi=True)
        mcs = SimpleNamespace(remain=.2, pos=[104., 30.], near_quasi=[
            ev(1, 10.1, 104.02), ev(2, 20., 104.0005),
            ev(3, 30., 104.001), ev(4, 40., 104.0001)])
        fcs = SimpleNamespace(pos=[104., 30.])
        with patch.object(environment, 'TOP_K_MCS_CANDIDATES', 3):
            self.assertEqual([e.id for e in legal_quasi(mcs, [fcs])], [2, 3])


def physical_state(engine):
    w = engine.world
    return dict(step=engine.step, current=engine.current,
        ev=[(e.id, list(e.pos), e.remain, e.track_index, e.wait_time_steps,
             e.is_charged, e.fail_charge, e.is_normal, e.charge_provider_type,
             e.charge_power_kwh, e.charge_time_remain_min) for e in w.EVs],
        mcs=[(m.id, list(m.pos), m.remain, m.is_idle, m.is_task, m.is_recharging,
              m.is_broken, m.is_energy_stranded, m.current_target_pos,
              m.charge_power_kwh, m.charge_time_remain_min,
              m.active_serve_option_id, m.active_serve_has_matched) for m in w.MCSs],
        fcs=[(f.id, list(f.slot_states),
              [None if t is None else (type(t).__name__, t.id) for t in f.slot_target],
              list(f.slot_charge_remain_kwh), list(f.slot_charge_remain_min)) for f in w.FCSs],
        phases={k: asdict(v) for k, v in engine.phases.items()})


class ControllerTests(unittest.TestCase):
    def test_high_threshold_and_safety_override(self):
        mcs = SimpleNamespace(remain=40.)
        self.assertEqual(high_mode(mcs, dict(high_action_mask=[True, True])), 'Serve')
        mcs.remain = 39.99
        self.assertEqual(high_mode(mcs, dict(high_action_mask=[True, True])), 'Recharge')
        mcs.remain = 50.
        self.assertEqual(high_mode(mcs, dict(high_action_mask=[False, True])), 'Recharge')

    def test_recharge_without_slots_waits_and_retries_same_phase(self):
        for policy_class in (StaticPolicy, RandomPolicy):
            with self.subTest(policy=policy_class.name), forbidden_learning_work():
                engine = RuleEngine(4101, 200)
                mcs = next(m for m in engine.world.agents if isinstance(m, MCS))
                mcs.remain = 39.
                engine.world.agents = [mcs]
                for fcs in engine.world.FCSs:
                    fcs.slot_states = [SlotState.OCCUPIED] * fcs.num_slots
                prepared = engine.prepare(policy_class())
                phase_id = engine.phases[mcs.id].option_id
                self.assertEqual(prepared.actions[0]['requested_mode'], 'Recharge')
                self.assertEqual(prepared.actions[0]['mode'], 'Wait')
                for fcs in engine.world.FCSs:
                    for i in range(fcs.num_slots):
                        fcs.release_slot(i)
                prepared = engine.prepare(policy_class())
                self.assertEqual(engine.phases[mcs.id].option_id, phase_id)
                self.assertEqual(prepared.actions[0]['mode'], 'Recharge')
                self.assertTrue(prepared.actions[0]['recharge_matched'])

    def check_reference_trajectory(self, policy_class, seed):
        with forbidden_learning_work():
            baseline = RuleEngine(seed, 200)
        reference = Engine(seed, 200, RewardConfig())
        self.assertEqual(initial_world_hash(baseline.world), initial_world_hash(reference.world))
        for name in ('ledger', 'opportunities', 'business_events'):
            self.assertFalse(hasattr(baseline, name))
        policy = policy_class()
        adapter = ReferenceAdapter(policy)
        moves = voluntary_stays = recharge_requests = decisions = 0
        for _ in range(200):
            with forbidden_learning_work():
                mine = baseline.prepare(policy)
            theirs = reference.prepare(adapter)
            # Compare physical commands, excluding obsolete learning routing.
            normalized = [{k: v for k, v in a.items()
                           if k not in ('low_decision_id', 'low_candidate_priority_reward')}
                          for a in theirs.actions]
            self.assertEqual(mine.actions, normalized)
            for actor, action in zip(baseline.world.agents, mine.actions):
                if action.get('requested_mode') == 'Serve':
                    decisions += 1
                    moves += not action['low_stay_selected']
                    voluntary_stays += action['low_stay_selected'] and not action['low_forced_stay']
                    if policy.uses_randomness:
                        valid = (MCS_STAY_CANDIDATE_ID, *(e.id for e in legal_quasi(actor, baseline.world.FCSs)))
                        self.assertIn(action['low_candidate_id'], valid)
                recharge_requests += action.get('requested_mode') == 'Recharge'
            with forbidden_learning_work():
                done = baseline.execute(mine)
            self.assertEqual(done, reference.execute(theirs))
            self.assertEqual(physical_state(baseline), physical_state(reference))
            if done:
                break
        self.assertEqual(baseline.step, 200)
        self.assertGreater(voluntary_stays, 0)
        self.assertGreater(baseline.current['success_count'], baseline.initial['success_count'])
        if policy_class is StaticPolicy:
            self.assertEqual(moves, 0)
            self.assertEqual(baseline.world.mcs_dispatch_movement_kwh, 0.)
        else:
            self.assertGreater(moves, 0)
        print(f'PARITY policy={policy_class.name} seed={seed} steps=200 decisions={decisions} '
              f'voluntary_stay={voluntary_stays} recharge_requests={recharge_requests}', flush=True)

    def test_static_full_horizon_matches_reference_without_observations_rewards(self):
        self.check_reference_trajectory(StaticPolicy, 4100)

    def test_random_full_horizon_matches_reference_without_observations_rewards(self):
        self.check_reference_trajectory(RandomPolicy, 4101)


if __name__ == '__main__':
    unittest.main()

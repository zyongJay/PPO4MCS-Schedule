"""Focused checks for maximum-urgency selection and controller reuse."""
from types import SimpleNamespace
import unittest

import numpy as np

from greedy_emergency import GreedyEmergencyPolicy, select_max_urgency
from low_spatial import quasi_transition_urgency
from test import PolicySpec, build_decision_policy


class GreedyEmergencyTests(unittest.TestCase):
    def observation(self):
        return {
            'candidate_ids': np.array([-2, 10, 11, 12, -1]),
            'low_candidate_mask': np.array([1, 1, 1, 1, 0], dtype=bool),
            'candidate_urgencies': np.array([0, 0.4, 0.9, 0.7, 0]),
            'candidate_need_power_kwh': np.array([-1, 30, 1, 50, -1]),
            'low_candidates': np.zeros((5, 6)),
        }

    def test_max_urgency_independent_of_demand(self):
        self.assertEqual(select_max_urgency(self.observation()), 2)

    def test_mask_padding_and_stay_cannot_win(self):
        obs = self.observation()
        obs['low_candidate_mask'][2] = False
        obs['candidate_urgencies'][[0, 4]] = 100
        obs['low_candidate_mask'][4] = True
        self.assertEqual(select_max_urgency(obs), 3)

    def test_ties_keep_existing_order(self):
        obs = self.observation()
        obs['candidate_urgencies'][1:4] = 0.8
        self.assertEqual(select_max_urgency(obs), 1)

    def test_no_quasi_stays_and_empty_mask_fails(self):
        obs = self.observation()
        obs['low_candidate_mask'][1:] = False
        self.assertEqual(select_max_urgency(obs), 0)
        obs['low_candidate_mask'][:] = False
        with self.assertRaises(RuntimeError):
            select_max_urgency(obs)

    def test_topk10_and_policy_factory(self):
        policy = build_decision_policy(PolicySpec('greedy-emergency', 'greedy-emergency'), 1001, None)
        self.assertIsInstance(policy, GreedyEmergencyPolicy)
        self.assertEqual(policy.high_mode, 'threshold')
        policy.synchronize()
        obs = {
            'candidate_ids': np.array([-2] + list(range(9))),
            'low_candidate_mask': np.ones(10, dtype=bool),
            'candidate_urgencies': np.arange(10) / 10,
            'low_candidates': np.zeros((10, 6)),
        }
        self.assertEqual(policy._select_low_actions([obs]), [9])
        self.assertEqual(policy._select_low_actions([]), [])

    def test_urgency_matches_original_threshold_formula(self):
        for remain in (10, 12, 20, 40):
            self.assertAlmostEqual(quasi_transition_urgency(SimpleNamespace(remain=remain)), 10 / remain)


if __name__ == '__main__':
    unittest.main()

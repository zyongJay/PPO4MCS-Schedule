"""Focused regression checks for the greedy Low action and fixed High rules."""
import unittest
from types import SimpleNamespace

import numpy as np

from greedy_maxneedpower import GreedyMaxNeedPowerPolicy, select_max_need_power
from test import PolicySpec, build_decision_policy
from test_actor import select_threshold_high_action


class GreedyMaxNeedPowerTests(unittest.TestCase):
    def observation(self, demands, mask=None, ids=None):
        return {
            'candidate_ids': np.array(ids if ids is not None else [-2, 10, 11, 12, -1]),
            'candidate_need_power_kwh': np.array(demands),
            'low_candidate_mask': np.array(mask if mask is not None else [1, 1, 1, 1, 0], dtype=bool),
            'low_candidates': np.zeros((5, 6)),
        }

    def test_maximum_demand_not_candidate_rank(self):
        self.assertEqual(select_max_need_power(self.observation([-1, 3, 12, 7, -1])), 2)

    def test_mask_padding_and_stay_cannot_win(self):
        obs = self.observation([100, 3, 999, 7, 1000], [1, 1, 0, 1, 1])
        self.assertEqual(select_max_need_power(obs), 3)

    def test_tie_uses_existing_order_and_zero_demand_still_selects_quasi(self):
        self.assertEqual(select_max_need_power(self.observation([-1, 8, 8, 2, -1])), 1)
        self.assertEqual(select_max_need_power(self.observation([-1, 0, 0, 0, -1])), 1)

    def test_no_quasi_stays_and_empty_mask_fails(self):
        obs = self.observation([-1] * 5, [1, 0, 0, 0, 0])
        self.assertEqual(select_max_need_power(obs), 0)
        obs['low_candidate_mask'][:] = False
        with self.assertRaises(RuntimeError):
            select_max_need_power(obs)

    def test_policy_factory_and_empty_batch_require_no_checkpoint(self):
        policy = build_decision_policy(PolicySpec('greedy-maxneedpower', 'greedy-maxneedpower'), 1001, None)
        self.assertIsInstance(policy, GreedyMaxNeedPowerPolicy)
        policy.synchronize()
        self.assertEqual(policy._select_low_actions([]), [])

    def test_existing_high_threshold_and_safety_override(self):
        policy = GreedyMaxNeedPowerPolicy(1001)
        for remain, mask, expected in [(39, [1, 1], 1), (40, [1, 1], 0), (100, [0, 1], 1), (39, [1, 0], 0)]:
            mcs = SimpleNamespace(remain=remain)
            obs = {'high_action_mask': np.array(mask, dtype=bool)}
            self.assertEqual(select_threshold_high_action(mcs, obs), expected)
            self.assertEqual(policy._select_mcs_actions([mcs], [obs], select_low=False)[0]['mode'], ['Serve', 'Recharge'][expected])


if __name__ == '__main__':
    unittest.main()

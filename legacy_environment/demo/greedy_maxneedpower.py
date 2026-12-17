"""Maximum-demand Low policy with the existing fixed-threshold option controller.

Only the Low selector changes: choose the largest ``candidate_need_power_kwh``
among masked quasi candidates, retaining the observation builder's safety and
Top-K filtering. Equal demands keep the existing candidate order. Stay is used
only when there are no legal quasi candidates. No checkpoint is required.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from observation import MCS_STAY_CANDIDATE_ID
from test_actor import CheckpointLowAblationPolicy


def select_max_need_power(observation: Dict) -> int:
    """Return an index in the unchanged, masked Low action space."""
    mask = np.asarray(observation['low_candidate_mask'], dtype=bool)
    candidate_ids = np.asarray(observation['candidate_ids'])
    quasi_indices = np.flatnonzero(mask & (candidate_ids >= 0))
    if quasi_indices.size:
        demands = np.asarray(observation['candidate_need_power_kwh'])
        return int(quasi_indices[np.argmax(demands[quasi_indices])])
    stay_indices = np.flatnonzero(
        mask & (candidate_ids == MCS_STAY_CANDIDATE_ID)
    )
    if not stay_indices.size:
        raise RuntimeError('greedy-maxneedpower has no legal quasi or stay action')
    return int(stay_indices[0])


class GreedyMaxNeedPowerPolicy(CheckpointLowAblationPolicy):
    """Reuse threshold High, option lifecycle, recharge matching and EV actions."""

    select_candidate = staticmethod(select_max_need_power)

    def __init__(self, seed: int):
        # The inherited threshold branch does not access an actor/checkpoint.
        super().__init__(None, 'random', seed, high_mode='threshold')

    def synchronize(self) -> None:
        pass

    def _select_low_actions(self, observations: Sequence[Dict]) -> List[int]:
        indices = [self.select_candidate(item) for item in observations]
        for observation, index in zip(observations, indices):
            self.low_selected_ranks.append(index + 1)
            self.low_selected_features.append(np.asarray(
                observation['low_candidates'][index], dtype=np.float64
            ).copy())
        return indices

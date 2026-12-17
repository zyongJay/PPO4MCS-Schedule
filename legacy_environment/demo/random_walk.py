"""Random quasi-target movement with the same controller as the greedy baselines."""
from __future__ import annotations

from typing import Dict

import numpy as np

from greedy_maxneedpower import GreedyMaxNeedPowerPolicy
from observation import MCS_STAY_CANDIDATE_ID


class RandomWalkPolicy(GreedyMaxNeedPowerPolicy):
    """Uniformly sample legal Top-K quasi; stay only when none are available."""

    def select_candidate(self, observation: Dict) -> int:
        mask = np.asarray(observation['low_candidate_mask'], dtype=bool)
        candidate_ids = np.asarray(observation['candidate_ids'])
        quasi_indices = np.flatnonzero(mask & (candidate_ids >= 0))
        if quasi_indices.size:
            return int(self.rng.choice(quasi_indices.tolist()))
        stay_indices = np.flatnonzero(
            mask & (candidate_ids == MCS_STAY_CANDIDATE_ID)
        )
        if not stay_indices.size:
            raise RuntimeError('random-walk has no legal quasi or stay action')
        return int(stay_indices[0])

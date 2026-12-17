"""Choose the legal quasi with the highest existing Top-K urgency."""
from __future__ import annotations

from typing import Dict

import numpy as np

from greedy_maxneedpower import GreedyMaxNeedPowerPolicy
from observation import MCS_STAY_CANDIDATE_ID


def select_max_urgency(observation: Dict) -> int:
    """Use Top-K's urgency; equal values retain the existing candidate order."""
    mask = np.asarray(observation['low_candidate_mask'], dtype=bool)
    candidate_ids = np.asarray(observation['candidate_ids'])
    quasi_indices = np.flatnonzero(mask & (candidate_ids >= 0))
    if quasi_indices.size:
        urgencies = np.asarray(observation['candidate_urgencies'])
        return int(quasi_indices[np.argmax(urgencies[quasi_indices])])
    stay_indices = np.flatnonzero(
        mask & (candidate_ids == MCS_STAY_CANDIDATE_ID)
    )
    if not stay_indices.size:
        raise RuntimeError('greedy-emergency has no legal quasi or stay action')
    return int(stay_indices[0])


class GreedyEmergencyPolicy(GreedyMaxNeedPowerPolicy):
    """Change only the target selector; retain the shared threshold controller."""

    select_candidate = staticmethod(select_max_urgency)

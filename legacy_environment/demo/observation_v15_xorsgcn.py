"""Training-only observations: unchanged policy inputs, no legacy spatial audit.

Candidate columns 0:6 are reserved compatibility slots, NOT observations used
by the XOR networks. Legal actions, ordering, columns 6:10 and packed graphs
are identical to ObservationBuilderV15. No IEV observation is constructed.
"""
from __future__ import annotations

import numpy as np

from config import (MCS_BATTERY_CAPACITY, MCS_SERVE_SAFETY_RESERVE_KWH,
                    POWER_UNIT, TOP_K_MCS_CANDIDATES)
from core import euclidean_distance
from low_spatial import quasi_transition_urgency
from observation import ObservationBuilder, MCS_STAY_CANDIDATE_ID
from observation_v14 import _MAP_DIAGONAL_M
from observation_v15 import GlobalSignedGraphSnapshotBuilder, V15_CANDIDATE_DIM


class TrainingGraphSnapshotBuilder(GlobalSignedGraphSnapshotBuilder):
    """Same features/edges/bit packing; skip topology statistics entirely."""

    def __init__(self, world):
        super().__init__(world)
        self.build_count = 0

    def build(self):
        step = int(self.world.current_step)
        if self._cached_step != step or self._cached_snapshot is None:
            nodes = (self._mcs_features(), self._fcs_features(), self._ev_features())
            relations = self._relations()
            bits = self._edge_bits(*relations[:6])
            self._cached_snapshot = np.concatenate((
                *(node.reshape(-1) for node in nodes),
                np.packbits(bits, bitorder='little').astype(np.float32),
            )).astype(np.float32)
            self._cached_step = step
            self._cached_mcs_index = {int(m.id): i for i, m in enumerate(self.world.MCSs)}
            self._cached_ev_index = {int(e.id): i for i, e in enumerate(self.world.EVs)}
            self.build_count += 1
        return self._cached_snapshot, self._cached_mcs_index, self._cached_ev_index


class XorTrainingObservationBuilder(ObservationBuilder):
    def __init__(self, world):
        self.world = world
        self.graph_builder = TrainingGraphSnapshotBuilder(world)
        self._step = None
        self._observations = {}
        self._nearest_fcs = {}
        self._global_state = None
        self.observation_build_count = 0

    def invalidate(self):
        self._step = None
        self.graph_builder._cached_step = None
        self.graph_builder._cached_snapshot = None
        self._refresh()

    def _refresh(self):
        if self._step != self.world.current_step:
            self._step = self.world.current_step
            self._observations.clear()
            self._nearest_fcs.clear()
            self._global_state = None

    def global_state(self):
        self._refresh()
        if self._global_state is None:
            self._global_state = self.build_global_state(
                self.world.EVs, self.world.MCSs, self.world.FCSs)
        return self._global_state

    def high_context(self, mcs, fcss=None):
        """Physical High masks only; do not construct a graph for a boundary."""
        fcss = self.world.FCSs if fcss is None else fcss
        reachable = self.get_physically_reachable_fcss(mcs, fcss)
        recharge_only = bool(reachable and not float(mcs.remain) >
                             MCS_SERVE_SAFETY_RESERVE_KWH + float(reachable[0][2]))
        return {'high_action_mask': np.asarray([not recharge_only, bool(reachable)], bool),
                'high_recharge_only': recharge_only}

    def obs_mcs(self, mcs, all_fcss=None):
        self._refresh()
        if mcs.id in self._observations:
            return self._observations[mcs.id]
        fcss = self.world.FCSs if all_fcss is None else all_fcss
        # Reuse the exact safety/urgency/ID tie-breaking algorithm, not a new
        # nearest-neighbor policy. All other legacy local features are omitted.
        safe = self.get_reachable_serve_candidates(mcs, fcss, apply_topk=False)
        selected = safe[:max(TOP_K_MCS_CANDIDATES - 1, 0)]
        reachable_fcs = self.get_physically_reachable_fcss(mcs, fcss)
        recharge_only = bool(reachable_fcs and not float(mcs.remain) >
                             MCS_SERVE_SAFETY_RESERVE_KWH + float(reachable_fcs[0][2]))
        snapshot, mcs_index, ev_index = self.graph_builder.build()
        current = mcs_index[int(mcs.id)]
        candidates = np.zeros((TOP_K_MCS_CANDIDATES, V15_CANDIDATE_DIM), np.float32)
        ids = np.full(TOP_K_MCS_CANDIDATES, -1, np.int64)
        ids[0] = MCS_STAY_CANDIDATE_ID
        for index, ev in enumerate(selected, 1):
            ids[index] = int(ev.id)
        mask = np.arange(TOP_K_MCS_CANDIDATES) < 1 + len(selected)
        candidates[:, 6] = -1
        candidates[0, 7] = 1
        candidates[:, 9] = float(np.clip(mcs.remain / MCS_BATTERY_CAPACITY, 0, 1))
        for index, ev in enumerate(selected, 1):
            distance_m = euclidean_distance(*mcs.pos, *ev.pos)
            nearest = self._nearest_fcs.get(int(ev.id))
            if nearest is None:
                nearest = min(euclidean_distance(*ev.pos, *fcs.pos) / 1000 for fcs in fcss)
                self._nearest_fcs[int(ev.id)] = nearest
            required = (distance_m / 1000 + nearest) * POWER_UNIT
            candidates[index, 6] = ev_index[int(ev.id)]
            candidates[index, 8] = float(np.clip(distance_m / _MAP_DIAGONAL_M, 0, 1))
            candidates[index, 9] = float(np.clip(
                (float(mcs.remain) - required) / MCS_BATTERY_CAPACITY, -1, 1))
        observation = {
            'low_self_state': np.concatenate((np.asarray([current], np.float32), snapshot)),
            'low_candidates': candidates, 'low_candidate_mask': mask,
            'candidate_ids': ids, 'candidate_is_stay': ids == MCS_STAY_CANDIDATE_ID,
            'high_action_mask': np.asarray([not recharge_only, bool(reachable_fcs)], bool),
            'high_recharge_only': recharge_only, 'quasi_candidate_count': len(selected),
            'raw_quasi_count': sum(ev.is_quasi for ev in mcs.near_quasi),
            'safe_quasi_count': len(safe),
            'topk_truncated_count': max(len(safe) - (TOP_K_MCS_CANDIDATES - 1), 0),
            'candidate_urgencies': np.asarray(
                [0.] + [quasi_transition_urgency(ev) for ev in selected]
                + [0.] * (TOP_K_MCS_CANDIDATES - 1 - len(selected)), np.float32),
            'candidate_remain_kwh': np.asarray(
                [-1.] + [float(ev.remain) for ev in selected]
                + [-1.] * (TOP_K_MCS_CANDIDATES - 1 - len(selected)), np.float32),
            'candidate_need_power_kwh': np.asarray(
                [-1.] + [float(ev.need_power) for ev in selected]
                + [-1.] * (TOP_K_MCS_CANDIDATES - 1 - len(selected)), np.float32),
            # Explicit unavailable audit values. Networks never read these.
            'candidate_desirabilities': np.full(TOP_K_MCS_CANDIDATES, np.nan, np.float32),
        }
        self.observation_build_count += 1
        self._observations[mcs.id] = observation
        return observation

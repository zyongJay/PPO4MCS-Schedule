"""Current physical candidates and global context, without graph snapshots."""
from . import bootstrap
import numpy as np
from config import TOP_K_MCS_CANDIDATES, MCS_BATTERY_CAPACITY, POWER_UNIT
from core import euclidean_distance
from observation import ObservationBuilder, MCS_STAY_CANDIDATE_ID
from observation_v15_xorsgcn import XorTrainingObservationBuilder, _MAP_DIAGONAL_M
from .features import (SELF_DIM, CANDIDATE_DIM, SCHEMA, mcs_features,
                       candidate_features)


class HandcraftedObservationBuilder(ObservationBuilder):
    # These shared methods only read physical state; none constructs a graph.
    high_context = XorTrainingObservationBuilder.high_context
    global_state = XorTrainingObservationBuilder.global_state
    _refresh = XorTrainingObservationBuilder._refresh

    def __init__(self, world):
        self.world = world
        self._step = None
        self._observations, self._nearest_fcs = {}, {}
        self._global_state = None
        self.decision_context = {}
        self.observation_build_count = 0

    def invalidate(self):
        self._step = None
        self.decision_context.clear()
        self._refresh()

    def set_decision_context(self, phases):
        context = {int(mid): (p.duration, p.no_candidate_replans)
                   for mid, p in phases.items() if p.mode == 'Serve'}
        if context != self.decision_context:
            self.decision_context = context
            self._observations.clear()

    def build_global_state(self, EVs, MCSs, FCSs):
        state = super().build_global_state(EVs, MCSs, FCSs)
        success, failed = sum(e.is_charged for e in EVs), sum(e.fail_charge for e in EVs)
        state[17:19] = [success / max(success + failed, 1), failed / max(success + failed, 1)]
        return state

    def obs_mcs(self, mcs, all_fcss=None):
        self._refresh()
        if mcs.id in self._observations:
            return self._observations[mcs.id]
        fcss = self.world.FCSs if all_fcss is None else all_fcss
        safe = self.get_reachable_serve_candidates(mcs, fcss, apply_topk=False)
        selected = safe[:max(TOP_K_MCS_CANDIDATES - 1, 0)]
        candidates = np.zeros((TOP_K_MCS_CANDIDATES, CANDIDATE_DIM), np.float32)
        ids = np.full(TOP_K_MCS_CANDIDATES, -1, np.int64)
        ids[0] = MCS_STAY_CANDIDATE_ID
        candidates[0, :6] = candidate_features(mcs)
        candidates[0, 6] = 1.
        # Match the reference relation columns, including its padding values.
        candidates[:, 8] = float(np.clip(mcs.remain / MCS_BATTERY_CAPACITY, 0, 1))
        for index, ev in enumerate(selected, 1):
            ids[index] = int(ev.id)
            candidates[index, :6] = candidate_features(mcs, ev)
            distance_m = euclidean_distance(*mcs.pos, *ev.pos)
            nearest = self._nearest_fcs.get(int(ev.id))
            if nearest is None:
                nearest = min(euclidean_distance(*ev.pos, *f.pos) / 1000 for f in fcss)
                self._nearest_fcs[int(ev.id)] = nearest
            required = (distance_m / 1000 + nearest) * POWER_UNIT
            candidates[index, 7] = np.clip(distance_m / _MAP_DIAGONAL_M, 0, 1)
            candidates[index, 8] = np.clip((mcs.remain - required) / MCS_BATTERY_CAPACITY, -1, 1)
        high = self.high_context(mcs, fcss)
        result = dict(
            low_self_state=mcs_features(mcs, self.decision_context.get(int(mcs.id), (0, 0))),
            low_candidates=candidates,
            low_candidate_mask=np.arange(TOP_K_MCS_CANDIDATES) < 1 + len(selected),
            candidate_ids=ids, candidate_is_stay=ids == MCS_STAY_CANDIDATE_ID,
            quasi_candidate_count=len(selected), raw_quasi_count=sum(e.is_quasi for e in mcs.near_quasi),
            safe_quasi_count=len(safe), topk_truncated_count=max(len(safe) - len(selected), 0), **high)
        # Counts above are controller/audit metadata, not neural input columns.
        self._observations[mcs.id] = result
        self.observation_build_count += 1
        return result

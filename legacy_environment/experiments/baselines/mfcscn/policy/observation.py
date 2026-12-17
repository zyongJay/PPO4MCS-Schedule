"""Primitive own/candidate attributes plus five frozen regional forecasts."""
import numpy as np
from .. import bootstrap
from config import MCS_BATTERY_CAPACITY, POWER_UNIT, TOP_K_MCS_CANDIDATES
from core import euclidean_distance
from node_features_v15 import FIELDS
from observation import ObservationBuilder, MCS_STAY_CANDIDATE_ID
from observation_v15_xorsgcn import XorTrainingObservationBuilder, _MAP_DIAGONAL_M
from experiments.baselines.nodeonly.observation import NodeSnapshotBuilder
from ..forecasting.adapter import ForecastSession

SELF_DIM, EV_DIM, CANDIDATE_DIM = 19, 9, 12
SCHEMA = dict(version='mfcscn_forecast5_primitive14_9_repr32_local_v2',
    mcs=list(FIELDS['mcs'][:14]) + [f'forecast_fcs_{i}' for i in range(1, 6)],
    candidate=list(FIELDS['ev'][:9]) + ['is_stay', 'distance_ratio', 'energy_margin'],
    forecasts='frozen original LightGBM; FCS ID ascending; nonnegative raw workload',
    history_steps=6, forecast_horizon=2, forecast_progress_denominator=200,
    neighbor_counts='not computed in policy attributes; predictor retains original statistics',
    graph=False, embedding_dim=32, task_dim=32)


class Observation(ObservationBuilder):
    high_context = XorTrainingObservationBuilder.high_context
    global_state = XorTrainingObservationBuilder.global_state
    _refresh = XorTrainingObservationBuilder._refresh

    def __init__(self, world, forecaster):
        self.world = world
        self.forecast = ForecastSession(world, forecaster)
        self.attributes = NodeSnapshotBuilder(world)
        self._step, self._global_state = None, None
        self._observations, self._nearest_fcs = {}, {}
        self.decision_context = {}
        self._attribute_step, self._raw = None, None

    def invalidate(self):
        self._step, self._attribute_step = None, None
        self.decision_context.clear()
        self._refresh()

    def set_decision_context(self, phases):
        context = {int(mid): (p.duration, p.no_candidate_replans)
                   for mid, p in phases.items() if p.mode == 'Serve'}
        if context != self.decision_context:
            self.decision_context = context
            self.attributes.decision_context = context
            self._attribute_step = None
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
        if self._attribute_step != self.world.current_step:
            self._raw = self.attributes._mcs_features(), self.attributes._ev_features()
            self._attribute_step = self.world.current_step
        prediction = self.forecast.advance(self.world)
        fcss = self.world.FCSs if all_fcss is None else all_fcss
        safe = self.get_reachable_serve_candidates(mcs, fcss, apply_topk=False)
        selected = safe[:TOP_K_MCS_CANDIDATES - 1]
        candidates = np.zeros((TOP_K_MCS_CANDIDATES, CANDIDATE_DIM), np.float32)
        ids = np.full(TOP_K_MCS_CANDIDATES, -1, np.int64)
        ids[0], candidates[0, 9] = MCS_STAY_CANDIDATE_ID, 1.
        candidates[:, 11] = np.clip(mcs.remain / MCS_BATTERY_CAPACITY, 0, 1)
        ev_index = {int(e.id): i for i, e in enumerate(self.world.EVs)}
        own_index = next(i for i, m in enumerate(self.world.MCSs) if m.id == mcs.id)
        for i, ev in enumerate(selected, 1):
            ids[i] = ev.id
            candidates[i, :9] = self._raw[1][ev_index[int(ev.id)]]
            distance = euclidean_distance(*mcs.pos, *ev.pos)
            nearest = self._nearest_fcs.get(int(ev.id))
            if nearest is None:
                nearest = min(euclidean_distance(*ev.pos, *f.pos) / 1000 for f in fcss)
                self._nearest_fcs[int(ev.id)] = nearest
            required = (distance / 1000 + nearest) * POWER_UNIT
            candidates[i, 10] = np.clip(distance / _MAP_DIAGONAL_M, 0, 1)
            candidates[i, 11] = np.clip((mcs.remain - required) / MCS_BATTERY_CAPACITY, -1, 1)
        result = dict(low_self_state=np.concatenate((self._raw[0][own_index], prediction)).astype(np.float32),
            low_candidates=candidates, low_candidate_mask=np.arange(TOP_K_MCS_CANDIDATES) < 1 + len(selected),
            candidate_ids=ids, candidate_is_stay=ids == MCS_STAY_CANDIDATE_ID,
            quasi_candidate_count=len(selected), raw_quasi_count=sum(e.is_quasi for e in mcs.near_quasi),
            safe_quasi_count=len(safe), topk_truncated_count=max(len(safe) - len(selected), 0),
            **self.high_context(mcs, fcss))
        if result['low_self_state'].shape != (SELF_DIM,) or not np.isfinite(candidates).all():
            raise RuntimeError('Invalid forecast policy observation')
        self._observations[mcs.id] = result
        return result

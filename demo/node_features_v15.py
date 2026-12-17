"""Versioned raw observations. No simulator/reward or latent-width changes.

Legacy layouts remain available for old checkpoints. Optimized observations
use only currently observable state, not future trajectories or outcomes.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np

from config import (AREA_LON_MIN, AREA_LON_MAX, AREA_LAT_MIN, AREA_LAT_MAX,
    EV_BATTERY_CAPACITY, MCS_BATTERY_CAPACITY, MAX_CHARGE_PER_SESSION_KWH,
    MAX_WAIT_TIME_STEPS, MAX_SERVE_OPTION_STEPS,
    MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS, FCS_SLOTS_PER_STATION,
    MOVE_SPEED, POWER_UNIT, STEP_DURATION_MIN)
from core import euclidean_distance
from observation_v15 import (FEATURE_SCHEMA as LEGACY_SCHEMA, V15_LAYOUT,
    SignedGraphSnapshotLayout, MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT,
    MCS_NODE_DIM, FCS_NODE_DIM, EV_NODE_DIM)
from observation_v15_xorsgcn import TrainingGraphSnapshotBuilder, XorTrainingObservationBuilder


COUNT_FIELDS = ('neighbor_quasi', 'neighbor_iev', 'neighbor_available_mcs',
                'neighbor_available_fcs_slots')
FIELDS = {
    'mcs': ('x', 'y', 'target_dx', 'target_dy', 'remain_ratio',
        'state_idle', 'state_serving', 'state_recharging', 'state_unavailable',
        'availability_time', 'post_task_energy_ratio', 'voluntary_wait_progress',
        'serve_elapsed_progress', 'no_candidate_replan_progress') + COUNT_FIELDS,
    'fcs': ('x', 'y', 'available_slot_ratio') + tuple(
        f'sorted_slot_release_{i}' for i in range(FCS_SLOTS_PER_STATION)) + COUNT_FIELDS,
    'ev': ('x', 'y', 'next_dx', 'next_dy', 'remain_ratio', 'need_ratio',
           'quasi', 'iev', 'wait_progress') + COUNT_FIELDS,
}
TIME_REFERENCE_MIN = float(MAX_WAIT_TIME_STEPS * STEP_DURATION_MIN)
OPTIMIZED_LAYOUT = SignedGraphSnapshotLayout(
    mcs_features=MCS_NODE_COUNT * len(FIELDS['mcs']),
    fcs_features=FCS_NODE_COUNT * len(FIELDS['fcs']),
    ev_features=EV_NODE_COUNT * len(FIELDS['ev']))
OPTIMIZED_SCHEMA = deepcopy(LEGACY_SCHEMA)
OPTIMIZED_SCHEMA.update({
    'version': 2, 'raw_feature_version': 'optimized',
    'node_features_identical_to_v14': False,
    **{kind + '_node': list(fields) for kind, fields in FIELDS.items()},
    'position_encoding': 'unclipped_lon_lat_centered_by_configured_full_span',
    'coordinate_bounds': [AREA_LON_MIN, AREA_LON_MAX, AREA_LAT_MIN, AREA_LAT_MAX],
    'displacement_encoding': 'unclipped_delta_by_configured_full_span',
    'ev_next_waypoint': 'track[index+1]_else_current_position_same_as_track_action',
    'ev_wait_scale_steps': MAX_WAIT_TIME_STEPS + 1,
    'time_encoding': {'formula': 't/(t+reference_min)', 'reference_min': TIME_REFERENCE_MIN},
    'energy_reference_kwh': {'mcs': MCS_BATTERY_CAPACITY, 'ev': EV_BATTERY_CAPACITY,
                             'ev_demand': MAX_CHARGE_PER_SESSION_KWH},
    'forecast_constants': {'speed_m_per_s': MOVE_SPEED, 'energy_kwh_per_km': POWER_UNIT},
    'mcs_state_priority': ['unavailable', 'recharging', 'serving', 'idle'],
    'mcs_unavailable_forecast': {'time': 1.0, 'post_task_energy': 0.0},
    'mcs_service_availability': 'max(own_travel,EV_travel)+remaining_charge',
    'fcs_release': 'inbound_travel+remaining_charge; include_free_slots_as_zero; sorted',
    'neighbor_counts': 'existing_binary_edges_excluding_self; log1p(count)/log1p(max_count)',
    'neighbor_count_maxima': [EV_NODE_COUNT, EV_NODE_COUNT, MCS_NODE_COUNT,
                            FCS_NODE_COUNT * FCS_SLOTS_PER_STATION],
    'voluntary_wait_scale_steps': 10,
    'serve_elapsed_scale_steps': MAX_SERVE_OPTION_STEPS,
    'no_candidate_replan_scale': MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS,
    'critic_global_success': 'is_charged/(is_charged+fail_charge); matching_success_not_charge_pos',
})


def feature_spec(version='legacy'):
    if version == 'legacy':
        return LEGACY_SCHEMA, V15_LAYOUT, (MCS_NODE_DIM, FCS_NODE_DIM, EV_NODE_DIM)
    if version == 'optimized':
        return OPTIMIZED_SCHEMA, OPTIMIZED_LAYOUT, tuple(len(FIELDS[t]) for t in ('mcs', 'fcs', 'ev'))
    raise ValueError(f'Unknown raw node feature version: {version}')


def checkpoint_feature_version(saved):
    schema = saved.get('feature_schema')
    for version in ('legacy', 'optimized'):
        if schema == feature_spec(version)[0]:
            return version
    raise ValueError('Unknown/incompatible raw node feature schema')


def position(pos):
    return ((float(pos[0]) - (AREA_LON_MIN + AREA_LON_MAX) / 2) / (AREA_LON_MAX - AREA_LON_MIN),
            (float(pos[1]) - (AREA_LAT_MIN + AREA_LAT_MAX) / 2) / (AREA_LAT_MAX - AREA_LAT_MIN))


def displacement(origin, target):
    if target is None:
        return 0., 0.
    return ((float(target[0]) - float(origin[0])) / (AREA_LON_MAX - AREA_LON_MIN),
            (float(target[1]) - float(origin[1])) / (AREA_LAT_MAX - AREA_LAT_MIN))


def travel_min(obj, target):
    if target is None or bool(getattr(obj, 'is_arrive', False)):
        return 0.
    return euclidean_distance(*obj.pos, *target) / float(MOVE_SPEED) / 60.


def encode_time(minutes):
    minutes = max(float(minutes), 0.)
    return minutes / (minutes + TIME_REFERENCE_MIN)


def mcs_forecast(mcs):
    """Read-only continuous-time estimate, not a promise of physical success."""
    unavailable = bool(mcs.is_broken or getattr(mcs, 'is_energy_stranded', False))
    if unavailable:
        return 1., 0.
    if mcs.is_idle and not mcs.is_recharging:
        return 0., float(np.clip(mcs.remain / MCS_BATTERY_CAPACITY, 0, 1))
    target_pos = mcs.current_target_pos
    if target_pos is None:
        # Unexpected busy state: explicit unknown/conservative time sentinel.
        return 1., float(np.clip(mcs.remain / MCS_BATTERY_CAPACITY, 0, 1))
    own_travel = travel_min(mcs, target_pos)
    energy = float(mcs.remain) - own_travel * MOVE_SPEED * 60 / 1000 * POWER_UNIT
    pending = max(float(mcs.charge_power_kwh), 0.)
    if mcs.is_recharging:
        energy += pending
        arrival = own_travel
    else:
        energy -= pending
        ev = mcs.current_target
        arrival = max(own_travel, travel_min(ev, target_pos) if ev is not None else 0.)
    return (encode_time(arrival + max(float(mcs.charge_time_remain_min), 0.)),
            float(np.clip(energy / MCS_BATTERY_CAPACITY, 0, 1)))


class OptimizedGraphSnapshotBuilder(TrainingGraphSnapshotBuilder):
    def __init__(self, world):
        super().__init__(world)
        self.decision_context = {}

    @staticmethod
    def _next_ev_waypoint(ev):
        track = getattr(ev, 'track', ())
        index = int(getattr(ev, 'track_index', 0)) + 1
        return track[index] if 0 <= index < len(track) else ev.pos

    def _mcs_features(self):
        rows = []
        for mcs in self.world.MCSs:
            unavailable = bool(mcs.is_broken or mcs.is_energy_stranded)
            state = (3 if unavailable else 2 if mcs.is_recharging else
                     1 if mcs.is_task else 0)
            one_hot = [float(state == i) for i in range(4)]
            elapsed, no_candidate = self.decision_context.get(int(mcs.id), (0, 0))
            rows.append((*position(mcs.pos), *displacement(mcs.pos, mcs.current_target_pos),
                float(np.clip(mcs.remain / MCS_BATTERY_CAPACITY, 0, 1)), *one_hot,
                *mcs_forecast(mcs),
                max(float(getattr(mcs, 'consecutive_voluntary_wait_steps', 0)), 0.) / 10.,
                elapsed / MAX_SERVE_OPTION_STEPS,
                no_candidate / MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS))
        return np.asarray(rows, np.float32)

    def _fcs_features(self):
        rows = []
        for fcs in self.world.FCSs:
            if fcs.num_slots != FCS_SLOTS_PER_STATION:
                raise ValueError('Optimized schema requires configured fixed FCS slot count')
            release = []
            for index, target in enumerate(fcs.slot_target):
                minutes = (travel_min(target, fcs.pos) +
                           max(float(fcs.slot_charge_remain_min[index]), 0.)) if target is not None else 0.
                release.append(encode_time(minutes))
            rows.append((*position(fcs.pos), fcs.available_slots / max(fcs.capacity, 1),
                         *sorted(release)))
        return np.asarray(rows, np.float32)

    def _ev_features(self):
        return np.asarray([(*position(ev.pos),
            *displacement(ev.pos, self._next_ev_waypoint(ev)),
            # Do not clip unusually large legitimate demand into identical values.
            max(float(ev.remain), 0.) / EV_BATTERY_CAPACITY,
            max(float(ev.need_power), 0.) / MAX_CHARGE_PER_SESSION_KWH,
            float(ev.is_quasi), float(ev.is_iev),
            max(float(ev.wait_time_steps), 0.) / (MAX_WAIT_TIME_STEPS + 1))
            for ev in self.world.EVs], np.float32)

    def _neighborhood_counts(self, relations):
        me, fe, mm, mf, ff, ee = relations[:6]
        quasi = np.asarray([e.is_quasi for e in self.world.EVs], np.float32)
        iev = np.asarray([e.is_iev for e in self.world.EVs], np.float32)
        idle = np.asarray([m.is_idle and not m.is_recharging and not m.is_broken
                           and not m.is_energy_stranded for m in self.world.MCSs], np.float32)
        slots = np.asarray([f.available_slots for f in self.world.FCSs], np.float32)
        counts = (np.stack((me @ quasi, me @ iev, mm @ idle, mf @ slots), axis=1),
                  np.stack((fe @ quasi, fe @ iev, mf.T @ idle, ff @ slots), axis=1),
                  np.stack((ee @ quasi, ee @ iev, me.T @ idle, fe.T @ slots), axis=1))
        maxima = np.asarray(OPTIMIZED_SCHEMA['neighbor_count_maxima'], np.float32)
        return tuple(np.log1p(c) / np.log1p(maxima) for c in counts)

    def build(self):
        step = int(self.world.current_step)
        if self._cached_step != step or self._cached_snapshot is None:
            relations = self._relations()  # Same topology, computed exactly once.
            counts = self._neighborhood_counts(relations)
            raw = (self._mcs_features(), self._fcs_features(), self._ev_features())
            nodes = [np.concatenate((r, c), axis=1) for r, c in zip(raw, counts)]
            bits = self._edge_bits(*relations[:6])
            self._cached_snapshot = np.concatenate((*(n.reshape(-1) for n in nodes),
                np.packbits(bits, bitorder='little').astype(np.float32))).astype(np.float32)
            if (self._cached_snapshot.shape != (OPTIMIZED_LAYOUT.graph_dim,)
                    or not np.isfinite(self._cached_snapshot).all()):
                raise ValueError('Invalid optimized node snapshot shape/nonfinite values')
            self._cached_step = step
            self._cached_mcs_index = {int(m.id): i for i, m in enumerate(self.world.MCSs)}
            self._cached_ev_index = {int(e.id): i for i, e in enumerate(self.world.EVs)}
            self.build_count += 1
        return self._cached_snapshot, self._cached_mcs_index, self._cached_ev_index


class OptimizedObservationBuilder(XorTrainingObservationBuilder):
    def __init__(self, world):
        super().__init__(world)
        self.graph_builder = OptimizedGraphSnapshotBuilder(world)

    def invalidate(self):
        self.graph_builder.decision_context.clear()
        super().invalidate()

    def set_decision_context(self, phases):
        context = {int(key): (p.duration, p.no_candidate_replans)
                   for key, p in phases.items() if p.mode == 'Serve'}
        if context != self.graph_builder.decision_context:
            self.graph_builder.decision_context = context
            self.graph_builder._cached_snapshot = None
            self._observations.clear()

    def build_global_state(self, EVs, MCSs, FCSs):
        state = super().build_global_state(EVs, MCSs, FCSs)
        # Preserve 20-D centralized state and all other fields; repair only the
        # known success/charge_pos ambiguity according to business semantics.
        success = sum(bool(e.is_charged) for e in EVs)
        failed = sum(bool(e.fail_charge) for e in EVs)
        state[17] = success / max(success + failed, 1)
        state[18] = failed / max(success + failed, 1)
        return state

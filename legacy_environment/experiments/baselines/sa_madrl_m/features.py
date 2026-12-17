"""Exact masked optimized attributes; candidate-conditioned fixed weighted means."""
from . import bootstrap
import numpy as np
from config import COMM_RANGE, POWER_UNIT, NUM_MCS, NUM_FCS, NUM_EV
from core import euclidean_distance
from node_features_v15 import OptimizedGraphSnapshotBuilder, FIELDS

MCS_DIM, EV_DIM, FCS_DIM = 18, 13, 10
INPUT_DIM = MCS_DIM + EV_DIM + MCS_DIM + EV_DIM + FCS_DIM + 3 + 1
SLICES = dict(own=slice(0, 18), candidate=slice(18, 31), mcs_mean=slice(31, 49),
              ev_mean=slice(49, 62), fcs_mean=slice(62, 72), relation=slice(72, 75), time=slice(75, 76))
SCHEMA = dict(version='sa_madrl_m_raw_meanfield_mcs_ev_fcs_local_outcome_v1',
    mcs=list(FIELDS['mcs']), ev=list(FIELDS['ev']), fcs=list(FIELDS['fcs']),
    zero_four_counts_on=['mcs', 'ev', 'fcs'], input_dim=INPUT_DIM,
    layout={name: [part.start, part.stop] for name, part in SLICES.items()},
    mcs_weight='predicted_energy_at_valid_intention/max(distance(intention,candidate),floor)',
    ev_weight='shortage/max(distance(next_waypoint,candidate),floor); own_energy>=shortage',
    fcs_weight='1/max(distance(station,candidate),floor); include full stations',
    normalization='within each population, nonnegative weights sum to1; empty/zero weights -> zero vector',
    neighborhood='current observer communication range only; MCS excludes self/unavailable; EV quasi only; all local FCS',
    graph=False, learned_attention=False, auxiliary_loss=False,
    intention_lifecycle='valid continuous idle Serve target; clear task/recharge/unavailable; current-position fallback',
    fcs_extension='environment adaptation, absent from original SA-MADRL-M paper')


def distance(left, right):
    return euclidean_distance(*left, *right) / 1000.


def available(mcs):
    return bool(mcs.is_idle and not mcs.is_recharging and not mcs.is_broken
                and not getattr(mcs, 'is_energy_stranded', False))


class Intentions:
    def __init__(self, world):
        self.world, self.targets = world, {}

    def prune(self, phases, interrupted=()):
        interrupted = set(interrupted)
        by_id = {m.id: m for m in self.world.MCSs}
        for key in list(self.targets):
            mcs, phase = by_id.get(key), phases.get(key)
            if (key in interrupted or mcs is None or not available(mcs)
                    or getattr(mcs, 'is_task', False)
                    or (phase is not None and phase.mode == 'Recharge')):
                del self.targets[key]

    def publish(self, observations, selected):
        if len(observations) != len(selected):
            raise ValueError('Wrong intention publication count')
        announcements = {}
        for obs, action in zip(observations, selected):
            if not 0 <= action < len(obs['low_candidate_mask']) or not obs['low_candidate_mask'][action]:
                raise ValueError('Illegal intention action')
            announcements[int(obs['mf_mcs_id'])] = tuple(obs['mf_targets'][action])
        self.targets.update(announcements)


def weighted_mean(raw, weights, width):
    raw = np.asarray(raw, np.float64).reshape(-1, width)
    weights = np.asarray(weights, np.float64)
    if len(raw) != len(weights) or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError('Invalid population weights')
    total = weights.sum()
    if not len(weights) or total <= 0:
        return np.zeros(width, np.float32)
    result = ((weights / total)[:, None] * raw).sum(0).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite mean field')
    return result


class Snapshot:
    # Reuse exact raw formulas without calling any graph/count construction.
    _mcs_features = OptimizedGraphSnapshotBuilder._mcs_features
    _ev_features = OptimizedGraphSnapshotBuilder._ev_features
    _fcs_features = OptimizedGraphSnapshotBuilder._fcs_features
    _next_ev_waypoint = staticmethod(OptimizedGraphSnapshotBuilder._next_ev_waypoint)

    def __init__(self, world):
        self.world, self.decision_context = world, {}
        self._cached_step = self._cached_snapshot = None
        self.build_count = 0

    def build(self):
        if self._cached_step != self.world.current_step or self._cached_snapshot is None:
            if (len(self.world.MCSs), len(self.world.FCSs), len(self.world.EVs)) != (NUM_MCS, NUM_FCS, NUM_EV):
                raise ValueError('Wrong physical population counts')
            self.raw = tuple(np.concatenate((x, np.zeros((len(x), 4), np.float32)), axis=1)
                             for x in (self._mcs_features(), self._fcs_features(), self._ev_features()))
            self._cached_snapshot = np.concatenate([x.ravel() for x in self.raw]).astype(np.float32)
            self._cached_step = self.world.current_step
            self.build_count += 1
        return (self._cached_snapshot, {int(m.id): i for i, m in enumerate(self.world.MCSs)},
                {int(e.id): i for i, e in enumerate(self.world.EVs)})


def candidate_features(world, own, observation, raw, intentions, floor, remaining_time):
    if floor <= 0:
        raise ValueError('Distance floor must be positive')
    mcs_raw, fcs_raw, ev_raw = raw
    mi = {int(m.id): i for i, m in enumerate(world.MCSs)}
    ei = {int(e.id): i for i, e in enumerate(world.EVs)}
    fi = {int(f.id): i for i, f in enumerate(world.FCSs)}
    evs = {int(e.id): e for e in world.EVs}
    neighbors = [m for m in world.MCSs if m.id != own.id and available(m)
                 and distance(own.pos, m.pos) <= COMM_RANGE]
    quasi = [e for e in world.EVs if e.is_quasi and own.remain >= e.need_power
             and distance(own.pos, e.pos) <= COMM_RANGE]
    # Busy stations remain informative: their release times are raw features.
    stations = [f for f in world.FCSs if distance(own.pos, f.pos) <= COMM_RANGE]
    m_points = [intentions.get(m.id, tuple(m.pos)) for m in neighbors]
    m_energy = [max(float(m.remain) - POWER_UNIT * distance(m.pos, p), 0.)
                for m, p in zip(neighbors, m_points)]
    e_points = [Snapshot._next_ev_waypoint(e) for e in quasi]
    mask = observation['low_candidate_mask']
    features = np.zeros((len(mask), INPUT_DIM), np.float32)
    targets = np.zeros((len(mask), 2), np.float64)
    for slot in np.flatnonzero(mask):
        candidate_id = int(observation['candidate_ids'][slot])
        point = own.pos if slot == 0 else evs[candidate_id].pos
        targets[slot] = point
        wm = [energy / max(distance(p, point), floor) for energy, p in zip(m_energy, m_points)]
        we = [float(e.need_power) / max(distance(p, point), floor) for e, p in zip(quasi, e_points)]
        wf = [1. / max(distance(f.pos, point), floor) for f in stations]
        features[slot] = np.concatenate((mcs_raw[mi[own.id]],
            np.zeros(EV_DIM, np.float32) if slot == 0 else ev_raw[ei[candidate_id]],
            weighted_mean([mcs_raw[mi[m.id]] for m in neighbors], wm, MCS_DIM),
            weighted_mean([ev_raw[ei[e.id]] for e in quasi], we, EV_DIM),
            weighted_mean([fcs_raw[fi[f.id]] for f in stations], wf, FCS_DIM),
            observation['low_candidates'][slot, 7:10], [remaining_time]))
    if not np.isfinite(features).all():
        raise FloatingPointError('Nonfinite candidate features')
    return features, targets

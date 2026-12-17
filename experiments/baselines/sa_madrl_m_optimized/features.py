"""No-prior raw nodes with candidate-conditioned mean fields and influence mass."""
from . import bootstrap
import numpy as np
from config import COMM_RANGE, POWER_UNIT, NUM_MCS, NUM_FCS, NUM_EV
from node_features_v15 import FIELDS
from experiments.baselines.sa_madrl_m.features import (
    Snapshot, Intentions, available, distance, weighted_mean)

MCS_DIM, EV_DIM, FCS_DIM = 18, 13, 10
INPUT_DIM = MCS_DIM + EV_DIM + MCS_DIM + EV_DIM + FCS_DIM + 3 + 3 + 1
SLICES = dict(
    own=slice(0, 18), candidate=slice(18, 31), mcs_mean=slice(31, 49),
    ev_mean=slice(49, 62), fcs_mean=slice(62, 72), relation=slice(72, 75),
    influence=slice(75, 78), time=slice(78, 79))
SCHEMA = dict(
    version='sa_madrl_m_optimized_raw_mf3_mass_set_dueling_v1',
    mcs=list(FIELDS['mcs']), ev=list(FIELDS['ev']), fcs=list(FIELDS['fcs']),
    zero_four_counts_on=['mcs', 'ev', 'fcs'], input_dim=INPUT_DIM,
    layout={name: [part.start, part.stop] for name, part in SLICES.items()},
    mcs_weight='predicted_energy_at_valid_intention/max(distance(intention,candidate),floor)',
    ev_weight='shortage/max(distance(next_waypoint,candidate),floor); own_energy>=shortage',
    fcs_weight='1/max(distance(station,candidate),floor); include full stations',
    normalization='weighted raw mean per population; empty/zero weights -> zero vector',
    influence_mass='log1p(sum candidate-conditioned kernel weights)/10 for MCS,EV,FCS',
    neighborhood='current observer communication range only; MCS excludes self/unavailable; EV quasi only; all local FCS',
    graph=False, learned_attention=False, auxiliary_loss=False,
    intention_lifecycle='valid continuous idle Serve target; clear task/recharge/unavailable; current-position fallback',
    fcs_extension='environment adaptation, absent from original SA-MADRL-M paper')


def influence_mass(weights):
    weights = np.asarray(weights, np.float64)
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError('Invalid influence weights')
    return np.float32(np.log1p(weights.sum()) / 10.)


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
    stations = [f for f in world.FCSs if distance(own.pos, f.pos) <= COMM_RANGE]
    m_points = [intentions.get(m.id, tuple(m.pos)) for m in neighbors]
    m_energy = [max(float(m.remain) - POWER_UNIT * distance(m.pos, point), 0.)
                for m, point in zip(neighbors, m_points)]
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
        features[slot] = np.concatenate((
            mcs_raw[mi[own.id]],
            np.zeros(EV_DIM, np.float32) if slot == 0 else ev_raw[ei[candidate_id]],
            weighted_mean([mcs_raw[mi[m.id]] for m in neighbors], wm, MCS_DIM),
            weighted_mean([ev_raw[ei[e.id]] for e in quasi], we, EV_DIM),
            weighted_mean([fcs_raw[fi[f.id]] for f in stations], wf, FCS_DIM),
            observation['low_candidates'][slot, 7:10],
            [influence_mass(wm), influence_mass(we), influence_mass(wf), remaining_time]))
    if features.shape != (len(mask), INPUT_DIM) or not np.isfinite(features).all():
        raise FloatingPointError('Invalid optimized mean-field features')
    return features, targets

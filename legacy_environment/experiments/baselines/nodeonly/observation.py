"""Identical optimized node attributes; compact nodes without signed edges."""
from . import bootstrap
import numpy as np
from config import NUM_MCS, NUM_EV, NUM_FCS
from node_features_v15 import OptimizedGraphSnapshotBuilder, OPTIMIZED_SCHEMA
from observation import ObservationBuilder
from observation_v15 import _pairwise_within_range
from observation_v15_xorsgcn import XorTrainingObservationBuilder

MCS_DIM, EV_DIM = 18, 13
NODE_DIM = NUM_MCS * MCS_DIM + NUM_EV * EV_DIM
SELF_DIM = 1 + NODE_DIM
SCHEMA = dict(version='nodeonly_optimized_preaggregation_v1',
              mcs=OPTIMIZED_SCHEMA['mcs_node'], ev=OPTIMIZED_SCHEMA['ev_node'],
              node_counts=dict(mcs=NUM_MCS, ev=NUM_EV),
              neighbor_counts='same four physical counts as optimized XOR inputs',
              edges=False, aggregation=False, node_embedding_dim=32)


class NodeSnapshotBuilder:
    # Reuse exact raw attribute formulas, not the graph-building methods.
    _mcs_features = OptimizedGraphSnapshotBuilder._mcs_features
    _ev_features = OptimizedGraphSnapshotBuilder._ev_features
    _next_ev_waypoint = staticmethod(OptimizedGraphSnapshotBuilder._next_ev_waypoint)

    def __init__(self, world):
        self.world = world
        self.decision_context = {}
        self._cached_step, self._cached_snapshot = None, None
        self.build_count = 0

    def counts(self):
        w = self.world
        if (len(w.MCSs), len(w.FCSs), len(w.EVs)) != (NUM_MCS, NUM_FCS, NUM_EV):
            raise ValueError('NodeOnly requires the reference physical entity counts')
        entities = w.MCSs + w.FCSs + w.EVs
        positions = np.asarray([e.pos for e in entities], np.float64)
        active = np.asarray([not m.is_broken and not m.is_energy_stranded for m in w.MCSs]
                            + [True] * NUM_FCS + [e.is_quasi or e.is_iev for e in w.EVs], bool)
        weights = np.zeros((len(entities), 4), np.float32)
        ev_start = NUM_MCS + NUM_FCS
        weights[:NUM_MCS, 2] = [m.is_idle and not m.is_recharging and not m.is_broken
                                and not m.is_energy_stranded for m in w.MCSs]
        weights[NUM_MCS:ev_start, 3] = [f.available_slots for f in w.FCSs]
        weights[ev_start:, 0] = [e.is_quasi for e in w.EVs]
        weights[ev_start:, 1] = [e.is_iev for e in w.EVs]
        targets = np.r_[np.arange(NUM_MCS), np.arange(ev_start, len(entities))]
        counts = np.zeros((len(targets), 4), np.float32)
        # Transient distance filters in small blocks; never construct signed
        # relations, packed edge storage, edge lists or a GNN input snapshot.
        for first in range(0, len(targets), 32):
            indices = targets[first:first + 32]
            within = _pairwise_within_range(positions[indices], positions)
            within &= active[indices, None] & active[None, :]
            within[np.arange(len(indices)), indices] = False
            counts[first:first + len(indices)] = within @ weights
        maxima = np.asarray(OPTIMIZED_SCHEMA['neighbor_count_maxima'], np.float32)
        encoded = np.log1p(counts) / np.log1p(maxima)
        return encoded[:NUM_MCS], encoded[NUM_MCS:]

    def build(self):
        step = int(self.world.current_step)
        if self._cached_step != step or self._cached_snapshot is None:
            mc, ec = self.counts()
            mcs = np.concatenate((self._mcs_features(), mc), axis=1)
            ev = np.concatenate((self._ev_features(), ec), axis=1)
            self._cached_snapshot = np.concatenate((mcs.ravel(), ev.ravel())).astype(np.float32)
            if self._cached_snapshot.shape != (NODE_DIM,) or not np.isfinite(self._cached_snapshot).all():
                raise ValueError('Invalid NodeOnly attributes')
            self._cached_step = step
            self.build_count += 1
        return (self._cached_snapshot,
                {int(m.id): i for i, m in enumerate(self.world.MCSs)},
                {int(e.id): i for i, e in enumerate(self.world.EVs)})


class NodeObservationBuilder(XorTrainingObservationBuilder):
    def __init__(self, world):
        self.world = world
        # The inherited candidate interface calls this generic snapshot handle;
        # it contains ONLY primitive node attributes, with no graph topology.
        self.graph_builder = NodeSnapshotBuilder(world)
        self._step = None
        self._observations, self._nearest_fcs = {}, {}
        self._global_state = None
        self.observation_build_count = 0

    def set_decision_context(self, phases):
        context = {int(k): (p.duration, p.no_candidate_replans)
                   for k, p in phases.items() if p.mode == 'Serve'}
        if context != self.graph_builder.decision_context:
            self.graph_builder.decision_context = context
            self.graph_builder._cached_snapshot = None
            self._observations.clear()

    def invalidate(self):
        self.graph_builder.decision_context.clear()
        super().invalidate()

    def build_global_state(self, EVs, MCSs, FCSs):
        state = ObservationBuilder.build_global_state(self, EVs, MCSs, FCSs)
        success, failed = sum(e.is_charged for e in EVs), sum(e.fail_charge for e in EVs)
        state[17:19] = [success / max(success + failed, 1), failed / max(success + failed, 1)]
        return state

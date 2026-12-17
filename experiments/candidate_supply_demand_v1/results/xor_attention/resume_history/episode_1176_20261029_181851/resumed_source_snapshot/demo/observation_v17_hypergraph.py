"""Primitive entities and unsigned local visibility for v17_hypergraph.

There are no signed edges or provider/provider and EV/EV adjacency matrices.
The canonical snapshot is built once per physical step and shared in rollout.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from config import COMM_RANGE
from observation import ObservationBuilder
from observation_v14 import (
    FEATURE_SCHEMA as PRIMITIVE_SCHEMA,
    EV_NODE_COUNT, EV_NODE_DIM, FCS_NODE_COUNT, FCS_NODE_DIM,
    MCS_NODE_COUNT, MCS_NODE_DIM, GlobalGraphSnapshotBuilder,
    ObservationBuilderV14, V14_CANDIDATE_DIM,
)


@dataclass(frozen=True)
class LocalSnapshotLayout:
    mcs_features: int = MCS_NODE_COUNT * MCS_NODE_DIM
    fcs_features: int = FCS_NODE_COUNT * FCS_NODE_DIM
    ev_features: int = EV_NODE_COUNT * EV_NODE_DIM
    mcs_ev_pairs: int = MCS_NODE_COUNT * EV_NODE_COUNT
    mcs_fcs_pairs: int = MCS_NODE_COUNT * FCS_NODE_COUNT

    @property
    def node_feature_dim(self):
        return self.mcs_features + self.fcs_features + self.ev_features

    @property
    def visibility_bit_count(self):
        return self.mcs_ev_pairs + self.mcs_fcs_pairs

    @property
    def visibility_byte_count(self):
        return (self.visibility_bit_count + 7) // 8

    @property
    def graph_dim(self):
        return (self.node_feature_dim + self.visibility_bit_count
                + self.visibility_byte_count)

    @property
    def policy_self_dim(self):
        return 1 + self.graph_dim


V17_HYPERGRAPH_LAYOUT = LocalSnapshotLayout()
V17_HYPERGRAPH_SELF_DIM = V17_HYPERGRAPH_LAYOUT.policy_self_dim
V17_HYPERGRAPH_CANDIDATE_DIM = V14_CANDIDATE_DIM
FEATURE_SCHEMA = {
    'version': 1,
    'model_version': 'v17_hypergraph',
    'mcs_node': deepcopy(PRIMITIVE_SCHEMA['mcs_node']),
    'ev_node': deepcopy(PRIMITIVE_SCHEMA['ev_node']),
    'fcs_node': deepcopy(PRIMITIVE_SCHEMA['fcs_node']),
    'node_counts': deepcopy(PRIMITIVE_SCHEMA['node_counts']),
    'candidate_policy_fields': deepcopy(PRIMITIVE_SCHEMA['candidate_policy_fields']),
    'legacy_candidate_fields_policy_visible': False,
    'signed_graph': False,
    'local_visibility': 'active_quasi_or_iev_and_fcs_within_communication_range',
    'communication_range_km': float(COMM_RANGE),
    'local_relation_features': ['relative_x', 'relative_y', 'distance_over_comm_range'],
    'local_pooling': 'type_specific_masked_mean_max_and_normalized_count',
    'mcs_representation': 'own_state_plus_local_ev_and_fcs_observations',
    'hypergraph': 'three_latent_mcs_hyperedges_top2_candidate_conditioned',
    'reachability': 'in_range_quasi_mask_not_energy_filtered_or_topk_truncated',
    'visibility_encoding': 'lossless_little_endian_bit_packing',
    'reservation': False,
    'soft_occupancy': False,
}


def pairwise_distance_km(left, right):
    """Vectorized haversine, the same physical metric as v15 visibility."""
    left = np.radians(np.asarray(left, dtype=np.float64))
    right = np.radians(np.asarray(right, dtype=np.float64))
    dlon = right[None, :, 0] - left[:, None, 0]
    dlat = right[None, :, 1] - left[:, None, 1]
    value = (np.sin(dlat / 2.0) ** 2
             + np.cos(left[:, None, 1]) * np.cos(right[None, :, 1])
             * np.sin(dlon / 2.0) ** 2)
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(value, 0.0, 1.0)))


class LocalObservationSnapshotBuilder(GlobalGraphSnapshotBuilder):
    """Reuse primitive features; never call the inherited graph relations."""

    def build(self):
        step = int(self.world.current_step)
        if self._cached_step == step and self._cached_snapshot is not None:
            return self._cached_snapshot, self._cached_mcs_index, self._cached_ev_index
        mcs, fcs, ev = self._mcs_features(), self._fcs_features(), self._ev_features()
        if (len(self.world.MCSs) != MCS_NODE_COUNT
                or len(self.world.FCSs) != FCS_NODE_COUNT
                or len(self.world.EVs) != EV_NODE_COUNT):
            raise ValueError('v17_hypergraph requires the configured entity slots')
        ev_distance = pairwise_distance_km(
            [item.pos for item in self.world.MCSs], [item.pos for item in self.world.EVs]
        )
        fcs_distance = pairwise_distance_km(
            [item.pos for item in self.world.MCSs], [item.pos for item in self.world.FCSs]
        )
        active_mcs = (mcs[:, 8] < 0.5) & (mcs[:, 9] < 0.5)
        active_ev = (ev[:, 6] > 0.5) | (ev[:, 7] > 0.5)
        ev_visible = ((ev_distance <= COMM_RANGE)
                      & active_mcs[:, None] & active_ev[None, :])
        fcs_visible = (fcs_distance <= COMM_RANGE) & active_mcs[:, None]
        bits = np.concatenate((ev_visible.ravel(), fcs_visible.ravel()))
        snapshot = np.concatenate((
            mcs.ravel(), fcs.ravel(), ev.ravel(),
            np.clip(ev_distance / COMM_RANGE, 0.0, 1.0).ravel(),
            np.clip(fcs_distance / COMM_RANGE, 0.0, 1.0).ravel(),
            np.packbits(bits, bitorder='little'),
        )).astype(np.float32)
        if snapshot.size != V17_HYPERGRAPH_LAYOUT.graph_dim:
            raise ValueError('local snapshot layout mismatch')
        self._cached_step, self._cached_snapshot = step, snapshot
        self._cached_mcs_index = {int(item.id): i for i, item in enumerate(self.world.MCSs)}
        self._cached_ev_index = {int(item.id): i for i, item in enumerate(self.world.EVs)}
        return snapshot, self._cached_mcs_index, self._cached_ev_index

    def metrics(self):
        return {'v17_hypergraph_snapshot_dim': V17_HYPERGRAPH_LAYOUT.graph_dim}


class ObservationBuilderV17Hypergraph(ObservationBuilderV14):
    """Reuse the exact candidate codec with a local unsigned snapshot."""

    def __init__(self, world):
        ObservationBuilder.__init__(self)
        self.world = world
        self.graph_builder = LocalObservationSnapshotBuilder(world)

    def obs_mcs(self, mcs, all_fcss=None):
        observation = super().obs_mcs(mcs, all_fcss)
        observation['v17_hypergraph_mcs_node_index'] = observation.pop('v14_mcs_node_index')
        observation['v17_hypergraph_step'] = observation.pop('v14_graph_step')
        return observation

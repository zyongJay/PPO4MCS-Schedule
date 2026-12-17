"""V16 observation adapter over the unchanged v15 signed graph snapshot.

V16 learns its MCS-to-latent-hyperedge incidence inside the neural encoder.
Consequently, the simulator-facing observation is deliberately identical to
v15: one canonical per-step MCS/FCS/EV snapshot plus losslessly packed binary
signed edges.  Keeping the tensor layout unchanged makes v15 versus v16 a
clean encoder ablation rather than an environment or information ablation.
"""
from __future__ import annotations

from copy import deepcopy

from observation_v15 import (
    BASE_CANDIDATE_DIM,
    CANDIDATE_DISTANCE_RATIO,
    CANDIDATE_ENERGY_MARGIN,
    CANDIDATE_EV_INDEX,
    CANDIDATE_IS_STAY,
    EDGE_RELATIONS,
    EV_NODE_COUNT,
    EV_NODE_DIM,
    FCS_NODE_COUNT,
    FCS_NODE_DIM,
    FEATURE_SCHEMA as V15_FEATURE_SCHEMA,
    GlobalSignedGraphSnapshotBuilder,
    MCS_NODE_COUNT,
    MCS_NODE_DIM,
    ObservationBuilderV15,
    V15_CANDIDATE_DIM,
    V15_LAYOUT,
    V15_SELF_DIM,
)


# The quasi flag is the seventh primitive EV feature in observation_v14.
EV_QUASI_FEATURE_INDEX = 6
MCS_BROKEN_FEATURE_INDEX = 8
MCS_STRANDED_FEATURE_INDEX = 9

V16_LAYOUT = V15_LAYOUT
V16_SELF_DIM = V15_SELF_DIM
V16_CANDIDATE_DIM = V15_CANDIDATE_DIM

FEATURE_SCHEMA = deepcopy(V15_FEATURE_SCHEMA)
FEATURE_SCHEMA.update({
    'model_version': 'v16',
    'observation_layout': 'bitwise_identical_to_v15',
    'learned_structure': (
        'three_unsigned_latent_mcs_hyperedges_inside_actor_and_critic'
    ),
    'latent_hyperedge_incidence_stored_in_observation': False,
})


class ObservationBuilderV16(ObservationBuilderV15):
    """Name-only adapter preserving the exact v15 observation contents."""

    def obs_mcs(self, mcs, all_fcss=None):
        observation = super().obs_mcs(mcs, all_fcss)
        observation['v16_mcs_node_index'] = observation.pop(
            'v15_mcs_node_index'
        )
        observation['v16_graph_step'] = observation.pop('v15_graph_step')
        return observation


__all__ = [
    'BASE_CANDIDATE_DIM',
    'CANDIDATE_DISTANCE_RATIO',
    'CANDIDATE_ENERGY_MARGIN',
    'CANDIDATE_EV_INDEX',
    'CANDIDATE_IS_STAY',
    'EDGE_RELATIONS',
    'EV_NODE_COUNT',
    'EV_NODE_DIM',
    'EV_QUASI_FEATURE_INDEX',
    'FCS_NODE_COUNT',
    'FCS_NODE_DIM',
    'FEATURE_SCHEMA',
    'GlobalSignedGraphSnapshotBuilder',
    'MCS_NODE_COUNT',
    'MCS_NODE_DIM',
    'MCS_BROKEN_FEATURE_INDEX',
    'MCS_STRANDED_FEATURE_INDEX',
    'ObservationBuilderV16',
    'V16_CANDIDATE_DIM',
    'V16_LAYOUT',
    'V16_SELF_DIM',
]

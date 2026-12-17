"""V17 observation adapter with inputs bitwise identical to v16.

V17 changes only the neural hypergraph readout: the learned MCS incidence
matrix is retained, while messages are conditioned on each candidate quasi.
The simulator, canonical signed graph and policy candidate fields are
unchanged so v16 versus v17 remains a controlled architecture ablation.
"""
from __future__ import annotations

from copy import deepcopy

from observation_v16 import (
    BASE_CANDIDATE_DIM,
    CANDIDATE_DISTANCE_RATIO,
    CANDIDATE_ENERGY_MARGIN,
    CANDIDATE_EV_INDEX,
    CANDIDATE_IS_STAY,
    EDGE_RELATIONS,
    EV_NODE_COUNT,
    EV_NODE_DIM,
    EV_QUASI_FEATURE_INDEX,
    FCS_NODE_COUNT,
    FCS_NODE_DIM,
    MCS_BROKEN_FEATURE_INDEX,
    MCS_NODE_COUNT,
    MCS_NODE_DIM,
    MCS_STRANDED_FEATURE_INDEX,
    ObservationBuilderV16,
    V16_CANDIDATE_DIM,
    V16_LAYOUT,
    V16_SELF_DIM,
    FEATURE_SCHEMA as V16_FEATURE_SCHEMA,
)


V17_LAYOUT = V16_LAYOUT
V17_SELF_DIM = V16_SELF_DIM
V17_CANDIDATE_DIM = V16_CANDIDATE_DIM

FEATURE_SCHEMA = deepcopy(V16_FEATURE_SCHEMA)
FEATURE_SCHEMA.update({
    'model_version': 'v17',
    'observation_layout': 'bitwise_identical_to_v16_v15',
    'learned_structure': (
        'v16_top2_semantic_mcs_hyperedges_with_candidate_conditioned_readout'
    ),
    'hypergraph_readout': (
        'candidate_quasi_conditioned_directly_reachable_other_mcs_messages'
    ),
})


class ObservationBuilderV17(ObservationBuilderV16):
    """Name-only adapter; no simulator-visible feature is changed."""

    def obs_mcs(self, mcs, all_fcss=None):
        observation = super().obs_mcs(mcs, all_fcss)
        observation['v17_mcs_node_index'] = observation.pop(
            'v16_mcs_node_index'
        )
        observation['v17_graph_step'] = observation.pop('v16_graph_step')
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
    'FEATURE_SCHEMA',
    'FCS_NODE_COUNT',
    'FCS_NODE_DIM',
    'MCS_BROKEN_FEATURE_INDEX',
    'MCS_NODE_COUNT',
    'MCS_NODE_DIM',
    'MCS_STRANDED_FEATURE_INDEX',
    'ObservationBuilderV17',
    'V17_CANDIDATE_DIM',
    'V17_LAYOUT',
    'V17_SELF_DIM',
]

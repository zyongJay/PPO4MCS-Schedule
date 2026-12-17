"""v16c agent: candidate-overlap alignment plus top-2 sparse incidence."""
from agent_v16_stage1 import Stage1AdaptiveHypergraphMAPPOAgent


class V16COverlapSparseMAPPOAgent(Stage1AdaptiveHypergraphMAPPOAgent):
    VERSION_NAME = 'v16c'
    OVERLAP_ALIGNMENT = True
    SPARSE_MEMBERSHIP = True
    ARCHITECTURE = (
        'v16c_overlap_aligned_top2_sparse_adaptive_mcs_hypergraph_low_mappo'
    )


__all__ = ['V16COverlapSparseMAPPOAgent']

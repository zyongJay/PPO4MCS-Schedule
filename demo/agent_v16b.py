"""v16b agent: top-2 sparse incidence, no candidate-overlap constraint."""
from agent_v16_stage1 import Stage1AdaptiveHypergraphMAPPOAgent


class V16BSparseMAPPOAgent(Stage1AdaptiveHypergraphMAPPOAgent):
    VERSION_NAME = 'v16b'
    OVERLAP_ALIGNMENT = False
    SPARSE_MEMBERSHIP = True
    ARCHITECTURE = 'v16b_top2_sparse_adaptive_mcs_hypergraph_low_mappo'


__all__ = ['V16BSparseMAPPOAgent']

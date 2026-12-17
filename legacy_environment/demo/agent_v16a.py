"""v16a agent: dynamic candidate-overlap alignment, dense softmax incidence."""
from agent_v16_stage1 import Stage1AdaptiveHypergraphMAPPOAgent


class V16AOverlapMAPPOAgent(Stage1AdaptiveHypergraphMAPPOAgent):
    VERSION_NAME = 'v16a'
    OVERLAP_ALIGNMENT = True
    SPARSE_MEMBERSHIP = False
    ARCHITECTURE = 'v16a_overlap_aligned_adaptive_mcs_hypergraph_low_mappo'


__all__ = ['V16AOverlapMAPPOAgent']

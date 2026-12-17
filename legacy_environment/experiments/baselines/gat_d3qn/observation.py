"""Same raw/no-prior graph and physical candidates; signs ignored by GAT."""
from copy import deepcopy
from . import bootstrap
import numpy as np
from node_features_v15 import OptimizedGraphSnapshotBuilder, OptimizedObservationBuilder, OPTIMIZED_SCHEMA
from observation_v15 import MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT

SCHEMA = deepcopy(OPTIMIZED_SCHEMA)
SCHEMA.update(experiment='gat_d3qn_unsigned_noprior_v1',
    neighbor_counts='disabled: zero four count slots on all node types',
    message_passing='two unsigned single-head paper-style GAT layers, width64',
    edges_used='union of all existing physical relations, both directions, plus self loops',
    sign_information_used=False, graph_reconstruction_loss=False,
    controller='parameter-shared per-MCS Q function, simultaneous physical step',
    task_head='flatten own/candidate embeddings and relation fields; dueling value/advantages')


class SnapshotBuilder(OptimizedGraphSnapshotBuilder):
    def _neighborhood_counts(self, relations):
        return tuple(np.zeros((count, 4), np.float32)
                     for count in (MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT))


class ObservationBuilder(OptimizedObservationBuilder):
    def __init__(self, world):
        super().__init__(world)
        self.graph_builder = SnapshotBuilder(world)

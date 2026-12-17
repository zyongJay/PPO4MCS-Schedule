"""Unsigned neighbor mean followed by concat-self linear/SiLU, two hops.

Only the canonical graph codec is inherited. No signed, attention, or historical
GCN neural modules are initialized. An isolated node has a zero neighbor mean
and retains its own representation via the separate self input.
"""
from dataclasses import dataclass

import mg_bootstrap
import torch
from torch import nn
from torch.nn import functional as F
from global_signed_graph_v15 import DIRECTED_RELATIONS, GlobalSignedGraphEncoder, _mlp
from node_features_v15 import feature_spec
from observation_v15 import MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT

NODE_OFFSETS = {'mcs': 0, 'fcs': MCS_NODE_COUNT, 'ev': MCS_NODE_COUNT + FCS_NODE_COUNT}
NODE_TOTAL = MCS_NODE_COUNT + FCS_NODE_COUNT + EV_NODE_COUNT
AGGREGATION_CONFIG = {
    'operator': 'unsigned_neighbor_mean_concat_self_linear_silu',
    'adjacency': 'deduplicated_binary_union_of_all_canonical_edges',
    'self_loops': False,
    'self_input': 'separate_concat_after_neighbor_mean',
    'empty_neighborhood': 'zero_mean_preserve_self_input',
    'degree_normalization': 'incoming_unsigned_neighbor_count_excluding_self',
    'node_type_specific_input_mapping': True,
    'relation_specific_mapping': False,
    'signed_routing': False,
    'attention': False,
    'linear_bias': False,
    'dropout': False,
    'channels': 1,
    'layer_widths': [32, 53, 64],
    'task_projection_dim': 32,
    'propagation_parameters': 10176,
    'xorsgcn_reference_propagation_parameters': 10240,
    'capacity_note': '53 approximately matches XOR propagation capacity; not classic GCN',
}


@dataclass
class MeanNeighborhood:
    targets: torch.Tensor
    sources: torch.Tensor
    degree: torch.Tensor
    batch_size: int
    node_count: int

    @classmethod
    def from_edges(cls, edges, batch_size, node_count, reference):
        batch, target, source = edges
        # Each edge contributes once. Never aggregate self twice.
        keep = target != source
        keys = torch.unique((batch[keep] * node_count + target[keep]) * node_count + source[keep])
        targets = keys // node_count
        sources = targets // node_count * node_count + keys % node_count
        degree = reference.new_zeros(batch_size * node_count)
        degree.index_add_(0, targets, reference.new_ones(targets.numel()))
        return cls(targets, sources, degree.clamp_min(1).unsqueeze(-1), batch_size, node_count)

    def mean(self, states):
        if states.shape[:2] != (self.batch_size, self.node_count):
            raise ValueError('Mean neighborhood/state shape mismatch')
        flat = states.reshape(self.batch_size * self.node_count, states.shape[-1])
        result = torch.zeros_like(flat)
        result.index_add_(0, self.targets, flat[self.sources])
        return (result / self.degree).reshape_as(states)


class MeanConcatLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(2 * input_dim, output_dim, bias=False)

    def forward(self, states, neighborhood):
        return F.silu(self.linear(torch.cat((neighborhood.mean(states), states), dim=-1)))


class MeanGCNEncoder(GlobalSignedGraphEncoder):
    def __init__(self):
        nn.Module.__init__(self)
        self.input_dim, self.hidden_dim, self.output_dim = 32, 53, 64
        self.layers_count = 2
        _, self.snapshot_layout, self.raw_node_dims = feature_spec('optimized')
        self.mcs_encoder = _mlp(self.raw_node_dims[0], self.input_dim)
        self.fcs_encoder = _mlp(self.raw_node_dims[1], self.input_dim)
        self.ev_encoder = _mlp(self.raw_node_dims[2], self.input_dim)
        self.layers = nn.ModuleList((MeanConcatLayer(32, 53), MeanConcatLayer(53, 64)))
        for kind, count in (('mcs', MCS_NODE_COUNT), ('fcs', FCS_NODE_COUNT), ('ev', EV_NODE_COUNT)):
            self.register_buffer('_' + kind + '_tri', torch.triu_indices(count, count, offset=1), persistent=False)
        self.record_diagnostics = False

    @staticmethod
    def unsigned_edges(edges):
        groups = []
        for relation, (_sign, target_type, source_type) in DIRECTED_RELATIONS.items():
            batch, target, source = edges[relation]
            groups.append((batch, target + NODE_OFFSETS[target_type], source + NODE_OFFSETS[source_type]))
        return tuple(torch.cat([edge[column] for edge in groups]) for column in range(3))

    def forward(self, policy_self_state):
        if policy_self_state.ndim == 1:
            policy_self_state = policy_self_state.unsqueeze(0)
        shared = self._all_graphs_equal(policy_self_state)
        source = policy_self_state[:1] if shared else policy_self_state
        _, mcs, fcs, ev, packed_edges = self.unpack(source)
        states = torch.cat((self.mcs_encoder(mcs), self.fcs_encoder(fcs), self.ev_encoder(ev)), dim=1)
        neighbors = MeanNeighborhood.from_edges(
            self.unsigned_edges(self.decode_edges(packed_edges)), source.shape[0], NODE_TOTAL, states)
        for layer in self.layers:
            states = layer(states, neighbors)
        if shared and policy_self_state.shape[0] > 1:
            states = states.expand(policy_self_state.shape[0], -1, -1)
        return (policy_self_state[:, 0].long(), states[:, :MCS_NODE_COUNT],
                states[:, MCS_NODE_COUNT:MCS_NODE_COUNT + FCS_NODE_COUNT],
                states[:, MCS_NODE_COUNT + FCS_NODE_COUNT:])

"""Persistent dual-channel XOR-SGCN on the unchanged v15 packed topology.

Only the v15 snapshot codec is reused, never its signed attention layers.
First layer: B <- mean_+(H0), self; U <- mean_-(H0), self.
Later layers: B <- mean_+(U), mean_-(B), self_B;
              U <- mean_+(B), mean_-(U), self_U.
Every layer has independent W_B/W_U shared across all node/edge types.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from global_signed_graph_v15 import (
    DIRECTED_RELATIONS, GlobalSignedGraphEncoder, V15SignedGraphCritic, _mlp,
)
from observation_v15 import (
    EV_NODE_COUNT, FCS_NODE_COUNT, MCS_NODE_COUNT,
)


NODE_OFFSETS = {'mcs': 0, 'fcs': MCS_NODE_COUNT,
                'ev': MCS_NODE_COUNT + FCS_NODE_COUNT}
NODE_TOTAL = MCS_NODE_COUNT + FCS_NODE_COUNT + EV_NODE_COUNT
DEFAULT_GRAPH_HIDDEN_DIM = 32
LEGACY_GRAPH_HIDDEN_DIM = 10


def resolve_graph_hidden_dim(value=None, *, node_features='legacy'):
    """New optimized models use 32; historical API calls still default to 10.

    Checkpoint loaders pass the saved width explicitly, never the new default.
    """
    if value is None:
        value = DEFAULT_GRAPH_HIDDEN_DIM if node_features == 'optimized' else LEGACY_GRAPH_HIDDEN_DIM
    width = int(value)
    if width <= 0 or width != value:
        raise ValueError('graph_hidden_dim must be a positive integer')
    return width


AGGREGATION_CONFIG = {
    'version': 2,
    'operator': 'sign_group_neighbor_mean_concat_self_then_linear_silu',
    'routing': 'positive_edge_switches_B_U_negative_edge_preserves_B_U',
    'first_layer': 'B_from_positive_U_from_negative_both_with_initial_self',
    'channel_parameters': 'independent_W_B_W_U_per_layer_shared_across_node_types',
    'relation_specific_mapping': False,
    'attention': False,
    'linear_bias': False,
    'interlayer_channel_fusion': False,
    'output': 'concatenate_B_then_U',
}


@dataclass
class SparseMeanNeighborhood:
    """A sign-group mean, including ALL source types in one denominator.

    Indices use canonical concatenated node slots, with independent batch
    offsets. Degree is computed once and reused by both channels/all layers.
    """

    targets: torch.Tensor
    sources: torch.Tensor
    degree: torch.Tensor
    batch_size: int
    node_count: int

    @classmethod
    def from_edges(cls, edges, batch_size, node_count, reference):
        batch, target, source = edges
        targets = batch * node_count + target
        sources = batch * node_count + source
        degree = reference.new_zeros(batch_size * node_count)
        degree.index_add_(0, targets, reference.new_ones(targets.numel()))
        return cls(targets, sources, degree.clamp_min(1).unsqueeze(-1),
                   batch_size, node_count)

    def mean(self, states):
        if states.shape[:2] != (self.batch_size, self.node_count):
            raise ValueError('XOR mean neighborhood/state shape mismatch')
        flat = states.reshape(self.batch_size * self.node_count, states.shape[-1])
        result = torch.zeros_like(flat)
        result.index_add_(0, self.targets, flat[self.sources])
        return (result / self.degree).reshape_as(states)


class XorSGCNLayer(nn.Module):
    """SGCN-style concatenation/update, using the XOR rather than product route."""

    def __init__(self, hidden_dim, *, first_layer=False):
        super().__init__()
        self.first_layer = bool(first_layer)
        width = (2 if first_layer else 3) * int(hidden_dim)
        self.W_B = nn.Linear(width, hidden_dim, bias=False)
        self.W_U = nn.Linear(width, hidden_dim, bias=False)
        self.activation = nn.SiLU()

    def forward(self, balanced, unbalanced, positive, negative):
        if self.first_layer:
            if unbalanced is not None:
                raise ValueError('first XOR layer takes one initial node representation')
            b_inputs = (positive.mean(balanced), balanced)
            u_inputs = (negative.mean(balanced), balanced)
        else:
            if unbalanced is None or balanced.shape != unbalanced.shape:
                raise ValueError('later XOR layers require persistent B/U representations')
            b_inputs = (positive.mean(unbalanced), negative.mean(balanced), balanced)
            u_inputs = (positive.mean(balanced), negative.mean(unbalanced), unbalanced)
        return (self.activation(self.W_B(torch.cat(b_inputs, dim=-1))),
                self.activation(self.W_U(torch.cat(u_inputs, dim=-1))))


class GlobalXorSGCNEncoder(GlobalSignedGraphEncoder):
    """Reuse only inherited bit decoding/unpacking; own mean layers and forward.

    One canonical graph can be shared across simultaneous MCS decisions, as in
    v15. Return the same public tuple with 2*d embeddings (B followed by U).
    No parameters or modules from GlobalSignedGraphEncoder.__init__ are used.
    """

    def __init__(self, hidden_dim=None, layers=2, *, node_features='legacy'):
        nn.Module.__init__(self)
        hidden_dim = resolve_graph_hidden_dim(hidden_dim, node_features=node_features)
        if hidden_dim <= 0 or layers != 2:
            raise ValueError('v15-xorsgcn requires positive channel width and exactly two layers')
        self.hidden_dim = int(hidden_dim)  # Per-channel width, NOT output width.
        self.output_dim = 2 * self.hidden_dim
        self.layers_count = int(layers)
        from node_features_v15 import feature_spec
        _, self.snapshot_layout, self.raw_node_dims = feature_spec(node_features)
        self.mcs_encoder = _mlp(self.raw_node_dims[0], hidden_dim)
        self.fcs_encoder = _mlp(self.raw_node_dims[1], hidden_dim)
        self.ev_encoder = _mlp(self.raw_node_dims[2], hidden_dim)
        self.layers = nn.ModuleList([
            XorSGCNLayer(hidden_dim, first_layer=index == 0)
            for index in range(layers)
        ])
        for kind, count in (('mcs', MCS_NODE_COUNT), ('fcs', FCS_NODE_COUNT),
                            ('ev', EV_NODE_COUNT)):
            self.register_buffer('_' + kind + '_tri',
                                 torch.triu_indices(count, count, offset=1), persistent=False)
        self.record_diagnostics = False
        self._diagnostic_rows = []

    @staticmethod
    def merge_signed_edges(edges):
        """Keep +/- signs and directions; discard relation parameter labels."""
        groups = {'positive': [], 'negative': []}
        for relation, (sign, target_type, source_type) in DIRECTED_RELATIONS.items():
            batch, target, source = edges[relation]
            groups[sign].append((batch, target + NODE_OFFSETS[target_type],
                                 source + NODE_OFFSETS[source_type]))
        return {sign: tuple(torch.cat([edge[col] for edge in parts]) for col in range(3))
                for sign, parts in groups.items()}

    def encode_channels(self, policy_self_state):
        """Expose persistent B/U separately for tests and optional diagnostics."""
        if policy_self_state.ndim == 1:
            policy_self_state = policy_self_state.unsqueeze(0)
        shared = self._all_graphs_equal(policy_self_state)
        source = policy_self_state[:1] if shared else policy_self_state
        _, mcs, fcs, ev, packed_edges = self.unpack(source)
        initial = torch.cat((self.mcs_encoder(mcs), self.fcs_encoder(fcs),
                             self.ev_encoder(ev)), dim=1)
        edges = self.merge_signed_edges(self.decode_edges(packed_edges))
        positive = SparseMeanNeighborhood.from_edges(
            edges['positive'], source.shape[0], NODE_TOTAL, initial)
        negative = SparseMeanNeighborhood.from_edges(
            edges['negative'], source.shape[0], NODE_TOTAL, initial)
        balanced, unbalanced = initial, None
        for layer in self.layers:
            balanced, unbalanced = layer(balanced, unbalanced, positive, negative)
        if shared and policy_self_state.shape[0] > 1:
            balanced = balanced.expand(policy_self_state.shape[0], -1, -1)
            unbalanced = unbalanced.expand(policy_self_state.shape[0], -1, -1)
        return balanced, unbalanced

    def forward(self, policy_self_state):
        if policy_self_state.ndim == 1:
            policy_self_state = policy_self_state.unsqueeze(0)
        balanced, unbalanced = self.encode_channels(policy_self_state)
        embeddings = torch.cat((balanced, unbalanced), dim=-1)
        if self.record_diagnostics:
            with torch.no_grad():
                self._diagnostic_rows.append({
                    'balanced_norm': float(balanced.norm(dim=-1).mean()),
                    'unbalanced_norm': float(unbalanced.norm(dim=-1).mean()),
                    'channel_distance': float((balanced - unbalanced).norm(dim=-1).mean()),
                })
        return (policy_self_state[:, 0].long(),
                embeddings[:, :MCS_NODE_COUNT],
                embeddings[:, MCS_NODE_COUNT:MCS_NODE_COUNT + FCS_NODE_COUNT],
                embeddings[:, MCS_NODE_COUNT + FCS_NODE_COUNT:])


class XorSGCNCritic(V15SignedGraphCritic):
    """Original centralized readout, resized for final [B || U] embeddings."""

    def __init__(self, original_global_dim, hidden_dim=128,
                 graph_hidden_dim=None, graph_layers=2, *, node_features='legacy'):
        nn.Module.__init__(self)
        self.original_global_dim = int(original_global_dim)
        self.graph_encoder = GlobalXorSGCNEncoder(graph_hidden_dim, graph_layers,
                                                node_features=node_features)
        width = self.graph_encoder.output_dim
        self.relation_encoder = _mlp(3, width)
        self.candidate_encoder = _mlp(width * 3, width)
        self.value_head = nn.Sequential(
            nn.Linear(original_global_dim + width * 3, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

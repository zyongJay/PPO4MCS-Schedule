"""Sparse, single-head dot attention inside each unchanged XOR route."""
from dataclasses import dataclass
import hashlib
import math
import xa_bootstrap
import torch
from torch import nn
from global_xor_sgcn_v15 import GlobalXorSGCNEncoder, NODE_TOTAL

ATTENTION_DIM = 16
AGGREGATION_CONFIG = dict(
    version='xor_attention_v1', operator='sparse_scaled_dot_attention_concat_self_linear_silu',
    channel_width=32, output_width=64, layers=2, heads=1, attention_dim=ATTENTION_DIM,
    routing='positive_switches_B_U_negative_preserves_B_U',
    first_layer='B_from_positive_initial;U_from_negative_initial;both_with_initial_self',
    normalization='per_graph_target_sign_and_route;all_source_types_together',
    queries='destination_output_channel;first_layer_initial',
    keys_and_values='XOR_routed_source_channel;values_are_unprojected_32d_states',
    attention_parameters='one_Q_K_per_layer_shared_across_signs_channels_and_node_types',
    channel_parameters='independent_W_B_W_U_per_layer', relation_specific_mapping=False,
    self_loops=False, empty_neighborhood='zero_message_separate_self_input',
    dropout=False, extra_V=False, extra_gate=False, extra_ffn=False,
    initialization='Q_zero_K_xavier;exact_uniform_attention;shared_weights_match_mean_XOR_seed',
    additional_parameters_per_encoder=2048)


@dataclass
class SparseAttentionNeighborhood:
    targets: torch.Tensor
    sources: torch.Tensor
    batch_size: int
    node_count: int

    @classmethod
    def from_edges(cls, edges, batch_size, node_count):
        batch, target, source = edges
        return cls(batch * node_count + target, batch * node_count + source,
                   int(batch_size), int(node_count))

    def aggregate(self, queries, keys, values, *, return_weights=False):
        expected = (self.batch_size, self.node_count)
        if queries.shape[:2] != expected or keys.shape[:2] != expected or values.shape[:2] != expected:
            raise ValueError('Attention neighborhood/state shape mismatch')
        if queries.shape[-1] != keys.shape[-1]:
            raise ValueError('Query/key widths differ')
        count = self.batch_size * self.node_count
        flat_values = values.reshape(count, values.shape[-1])
        output = torch.zeros_like(flat_values)
        if not self.targets.numel():
            weights = values.new_empty(0)
        else:
            q = queries.reshape(count, queries.shape[-1])[self.targets]
            k = keys.reshape(count, keys.shape[-1])[self.sources]
            scores = (q * k).sum(-1) / math.sqrt(queries.shape[-1])
            maximum = scores.new_full((count,), -torch.inf)
            maximum.scatter_reduce_(0, self.targets, scores.detach(), reduce='amax', include_self=True)
            exponential = (scores - maximum[self.targets]).exp()
            denominator = scores.new_zeros(count)
            denominator.index_add_(0, self.targets, exponential)
            weights = exponential / denominator[self.targets].clamp_min(1e-12)
            output.index_add_(0, self.targets, weights[:, None] * flat_values[self.sources])
        result = output.reshape_as(values)
        return (result, weights) if return_weights else result


class XorAttentionLayer(nn.Module):
    def __init__(self, hidden_dim=32, *, first_layer=False, base=None):
        super().__init__()
        self.first_layer = bool(first_layer)
        if hidden_dim != 32:
            raise ValueError('This experiment fixes channel width at32')
        if base is None:
            width = (2 if self.first_layer else 3) * hidden_dim
            self.W_B = nn.Linear(width, hidden_dim, bias=False)
            self.W_U = nn.Linear(width, hidden_dim, bias=False)
            self.activation = nn.SiLU()
        else:
            if base.first_layer != self.first_layer:
                raise ValueError('Wrong reference XOR layer')
            self.W_B, self.W_U, self.activation = base.W_B, base.W_U, base.activation
        # Extra modules must not shift initialization of any shared head/encoder.
        # Zero Q alone gives exact uniform attention without a dead Q/K pair:
        # Q learns immediately, K can learn once Q is updated.
        with torch.random.fork_rng(devices=[]):
            material = torch.get_rng_state().numpy().tobytes() + bytes([self.first_layer])
            seed = int.from_bytes(hashlib.sha256(material).digest()[:8], 'little')
            generator = torch.Generator(device='cpu').manual_seed(seed)
            self.query = nn.Linear(hidden_dim, ATTENTION_DIM, bias=False)
            self.key = nn.Linear(hidden_dim, ATTENTION_DIM, bias=False)
            nn.init.zeros_(self.query.weight)
            nn.init.xavier_uniform_(self.key.weight, generator=generator)

    def forward(self, balanced, unbalanced, positive, negative):
        qb, kb = self.query(balanced), self.key(balanced)
        if self.first_layer:
            if unbalanced is not None:
                raise ValueError('First XOR layer takes initial features only')
            b = (positive.aggregate(qb, kb, balanced), balanced)
            u = (negative.aggregate(qb, kb, balanced), balanced)
        else:
            if unbalanced is None or balanced.shape != unbalanced.shape:
                raise ValueError('Persistent B/U channels required')
            qu, ku = self.query(unbalanced), self.key(unbalanced)
            b = (positive.aggregate(qb, ku, unbalanced),
                 negative.aggregate(qb, kb, balanced), balanced)
            u = (positive.aggregate(qu, kb, balanced),
                 negative.aggregate(qu, ku, unbalanced), unbalanced)
        return (self.activation(self.W_B(torch.cat(b, -1))),
                self.activation(self.W_U(torch.cat(u, -1))))


class XorAttentionEncoder(GlobalXorSGCNEncoder):
    def __init__(self):
        # Reuse only node encoders, codec, edge merging, output API and the exact
        # original W_B/W_U initialization. No mean layer is used in forward.
        super().__init__(32, layers=2, node_features='optimized')
        self.layers = nn.ModuleList(XorAttentionLayer(32, first_layer=layer.first_layer, base=layer)
                                    for layer in self.layers)

    def encode_channels(self, policy_self_state):
        if policy_self_state.ndim == 1:
            policy_self_state = policy_self_state.unsqueeze(0)
        shared = self._all_graphs_equal(policy_self_state)
        source = policy_self_state[:1] if shared else policy_self_state
        _, mcs, fcs, ev, packed = self.unpack(source)
        balanced = torch.cat((self.mcs_encoder(mcs), self.fcs_encoder(fcs), self.ev_encoder(ev)), 1)
        edges = self.merge_signed_edges(self.decode_edges(packed))
        positive = SparseAttentionNeighborhood.from_edges(edges['positive'], source.shape[0], NODE_TOTAL)
        negative = SparseAttentionNeighborhood.from_edges(edges['negative'], source.shape[0], NODE_TOTAL)
        unbalanced = None
        for layer in self.layers:
            balanced, unbalanced = layer(balanced, unbalanced, positive, negative)
        if shared and policy_self_state.shape[0] > 1:
            balanced = balanced.expand(policy_self_state.shape[0], -1, -1)
            unbalanced = unbalanced.expand(policy_self_state.shape[0], -1, -1)
        return balanced, unbalanced

"""Unsigned sparse dot-product attention ablations for the v15 graph.

Both encoders consume the exact canonical v15 nodes and binary edge set, but
all incoming relations share one attention normalization and one message
channel.  ``RelationUnsignedGraphEncoder`` keeps target-type queries and
relation-specific key/value projections.  ``HomogeneousUnsignedGraphEncoder``
uses one shared query/key/value projection for every node and relation.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from global_signed_graph_v15 import (
    DIRECTED_RELATIONS,
    NODE_COUNTS,
    GlobalSignedGraphEncoder,
    V15SignedGraphActor,
    V15SignedGraphCritic,
    _mlp,
)
from v15_signed_graph import V15SignedGraphMAPPOAgent


class UnsignedSparseDotAttentionLayer(nn.Module):
    """One unsigned attention update over the union of all incoming edges."""

    def __init__(
        self,
        hidden_dim: int,
        heads: int = 2,
        dropout: float = 0.05,
        relation_specific: bool = True,
    ):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError('graph hidden_dim must be divisible by heads')
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.head_dim = self.hidden_dim // self.heads
        self.relation_specific = bool(relation_specific)
        self.dropout = nn.Dropout(float(dropout))

        if self.relation_specific:
            self.queries = nn.ModuleDict({
                node_type: nn.Linear(hidden_dim, hidden_dim, bias=False)
                for node_type in NODE_COUNTS
            })
            self.keys = nn.ModuleDict({
                relation: nn.Linear(hidden_dim, hidden_dim, bias=False)
                for relation in DIRECTED_RELATIONS
            })
            self.values = nn.ModuleDict({
                relation: nn.Linear(hidden_dim, hidden_dim, bias=False)
                for relation in DIRECTED_RELATIONS
            })
        else:
            self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.gates = nn.ModuleDict({
            node_type: nn.Linear(hidden_dim * 2, hidden_dim)
            for node_type in NODE_COUNTS
        })
        self.message_updates = nn.ModuleDict({
            node_type: _mlp(hidden_dim, hidden_dim)
            for node_type in NODE_COUNTS
        })
        self.message_norms = nn.ModuleDict({
            node_type: nn.LayerNorm(hidden_dim)
            for node_type in NODE_COUNTS
        })
        self.ffns = nn.ModuleDict({
            node_type: nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            for node_type in NODE_COUNTS
        })
        self.ffn_norms = nn.ModuleDict({
            node_type: nn.LayerNorm(hidden_dim)
            for node_type in NODE_COUNTS
        })

    def _query(self, node_type: str, value: torch.Tensor) -> torch.Tensor:
        if self.relation_specific:
            return self.queries[node_type](value)
        return self.query(value)

    def _key(self, relation: str, value: torch.Tensor) -> torch.Tensor:
        if self.relation_specific:
            return self.keys[relation](value)
        return self.key(value)

    def _value(self, relation: str, value: torch.Tensor) -> torch.Tensor:
        if self.relation_specific:
            return self.values[relation](value)
        return self.value(value)

    def _aggregate(
        self, node_type, states, edges, record_diagnostics: bool = True
    ):
        target = states[node_type]
        batch_size, target_count = target.shape[:2]
        query = self._query(node_type, target).reshape(
            batch_size, target_count, self.heads, self.head_dim
        )
        score_parts = []
        value_parts = []
        segment_parts = []
        for relation, (_sign, target_type, source_type) in (
            DIRECTED_RELATIONS.items()
        ):
            if target_type != node_type:
                continue
            batch_index, target_index, source_index = edges[relation]
            if batch_index.numel() == 0:
                continue
            source = states[source_type]
            key = self._key(relation, source).reshape(
                batch_size,
                NODE_COUNTS[source_type],
                self.heads,
                self.head_dim,
            )
            value = self._value(relation, source).reshape_as(key)
            edge_query = query[batch_index, target_index]
            edge_key = key[batch_index, source_index]
            edge_value = value[batch_index, source_index]
            score_parts.append(
                (edge_query * edge_key).sum(dim=-1)
                / math.sqrt(float(self.head_dim))
            )
            value_parts.append(edge_value)
            segment_parts.append(batch_index * target_count + target_index)

        if not score_parts:
            return torch.zeros_like(target), {
                'entropy': 0.0,
                'max_weight': 0.0,
                'active_target_fraction': 0.0,
            }

        scores = torch.cat(score_parts, dim=0)
        values = torch.cat(value_parts, dim=0)
        segments = torch.cat(segment_parts, dim=0)
        head_ids = torch.arange(self.heads, device=target.device)
        segment_heads = (
            segments.unsqueeze(1) * self.heads + head_ids.unsqueeze(0)
        ).reshape(-1)
        flat_scores = scores.reshape(-1)
        segment_head_count = batch_size * target_count * self.heads

        maximum = flat_scores.new_full((segment_head_count,), -torch.inf)
        maximum.scatter_reduce_(
            0,
            segment_heads,
            flat_scores.detach(),
            reduce='amax',
            include_self=True,
        )
        exponential = torch.exp(flat_scores - maximum[segment_heads])
        denominator = flat_scores.new_zeros(segment_head_count)
        denominator.scatter_add_(0, segment_heads, exponential)
        weights = exponential / denominator[segment_heads].clamp_min(1e-12)

        weighted_values = (
            weights.reshape(-1, self.heads, 1) * values
        ).reshape(-1, self.head_dim)
        output = target.new_zeros((segment_head_count, self.head_dim))
        output.index_add_(0, segment_heads, weighted_values)
        output = output.reshape(
            batch_size, target_count, self.heads, self.head_dim
        ).reshape(batch_size, target_count, self.hidden_dim)

        if not record_diagnostics:
            return output, {}
        with torch.no_grad():
            active = denominator > 0
            entropy = denominator.new_zeros(segment_head_count)
            entropy.scatter_add_(
                0,
                segment_heads,
                -weights.detach() * torch.log(weights.detach().clamp_min(1e-12)),
            )
            max_weight = denominator.new_zeros(segment_head_count)
            max_weight.scatter_reduce_(
                0,
                segment_heads,
                weights.detach(),
                reduce='amax',
                include_self=True,
            )
            diagnostics = {
                'entropy': float(entropy[active].mean().item())
                if bool(active.any()) else 0.0,
                'max_weight': float(max_weight[active].mean().item())
                if bool(active.any()) else 0.0,
                'active_target_fraction': float(active.float().mean().item()),
            }
        return output, diagnostics

    def forward(self, states, edges, record_diagnostics: bool = True):
        next_states = {}
        diagnostics: dict[str, float] = {}
        for node_type, own in states.items():
            message, attention_diag = self._aggregate(
                node_type, states, edges, record_diagnostics
            )
            gate = torch.sigmoid(self.gates[node_type](torch.cat((
                own, message,
            ), dim=-1)))
            delta = self.message_updates[node_type](gate * message)
            updated = self.message_norms[node_type](
                own + self.dropout(delta)
            )
            updated = self.ffn_norms[node_type](
                updated + self.ffns[node_type](updated)
            )
            next_states[node_type] = updated
            if record_diagnostics:
                diagnostics.update({
                f'{node_type}_unsigned_attention_entropy': (
                    attention_diag['entropy']
                ),
                f'{node_type}_unsigned_attention_max_weight': (
                    attention_diag['max_weight']
                ),
                f'{node_type}_unsigned_neighbor_fraction': (
                    attention_diag['active_target_fraction']
                ),
                f'{node_type}_unsigned_message_norm': float(
                    message.detach().norm(dim=-1).mean().item()
                ),
                f'{node_type}_unsigned_gate_mean': float(
                    gate.detach().mean().item()
                ),
                })
        return next_states, diagnostics


class _UnsignedGraphEncoder(GlobalSignedGraphEncoder):
    relation_specific = True

    def __init__(
        self,
        hidden_dim: int = 10,
        layers: int = 2,
        attention_heads: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__(hidden_dim, layers, attention_heads, dropout)
        self.layers = nn.ModuleList([
            UnsignedSparseDotAttentionLayer(
                hidden_dim,
                attention_heads,
                dropout,
                relation_specific=self.relation_specific,
            )
            for _ in range(layers)
        ])


class RelationUnsignedGraphEncoder(_UnsignedGraphEncoder):
    """Type-query, relation-key/value, single-channel graph encoder."""

    relation_specific = True


class HomogeneousUnsignedGraphEncoder(_UnsignedGraphEncoder):
    """Shared-query/key/value single-channel graph encoder."""

    relation_specific = False


class _UnsignedActor(V15SignedGraphActor):
    encoder_class = RelationUnsignedGraphEncoder

    def __init__(
        self,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
    ):
        super().__init__(
            hidden_dim, graph_hidden_dim, graph_layers, attention_heads
        )
        self.graph_encoder = self.encoder_class(
            graph_hidden_dim, graph_layers, attention_heads
        )


class _UnsignedCritic(V15SignedGraphCritic):
    encoder_class = RelationUnsignedGraphEncoder

    def __init__(
        self,
        original_global_dim: int,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
    ):
        super().__init__(
            original_global_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
        )
        self.graph_encoder = self.encoder_class(
            graph_hidden_dim, graph_layers, attention_heads
        )


class RelationUnsignedActor(_UnsignedActor):
    encoder_class = RelationUnsignedGraphEncoder


class RelationUnsignedCritic(_UnsignedCritic):
    encoder_class = RelationUnsignedGraphEncoder


class HomogeneousUnsignedActor(_UnsignedActor):
    encoder_class = HomogeneousUnsignedGraphEncoder


class HomogeneousUnsignedCritic(_UnsignedCritic):
    encoder_class = HomogeneousUnsignedGraphEncoder


class _UnsignedMAPPOAgent(V15SignedGraphMAPPOAgent):
    actor_class = RelationUnsignedActor
    critic_class = RelationUnsignedCritic

    def __init__(
        self,
        original_global_state_dim: int,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
        low_actor_lr: float = 3e-4,
        low_critic_lr: float = 5e-4,
        recharge_threshold_kwh: float = 40.0,
        battery_capacity_kwh: float = 300.0,
        device: str = 'cpu',
    ):
        super().__init__(
            original_global_state_dim=original_global_state_dim,
            hidden_dim=hidden_dim,
            graph_hidden_dim=graph_hidden_dim,
            graph_layers=graph_layers,
            attention_heads=attention_heads,
            low_actor_lr=low_actor_lr,
            low_critic_lr=low_critic_lr,
            recharge_threshold_kwh=recharge_threshold_kwh,
            battery_capacity_kwh=battery_capacity_kwh,
            device=device,
        )
        self.low_actor = self.actor_class(
            hidden_dim, graph_hidden_dim, graph_layers, attention_heads
        ).to(self.device)
        self.low_critic = self.critic_class(
            original_global_state_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
        ).to(self.device)
        self.low_optimizer = torch.optim.Adam(
            self.low_actor.parameters(), lr=low_actor_lr
        )
        self.low_critic_optimizer = torch.optim.Adam(
            self.low_critic.parameters(), lr=low_critic_lr
        )


class RelationUnsignedMAPPOAgent(_UnsignedMAPPOAgent):
    CHECKPOINT_VERSION = 1
    ARCHITECTURE = 'v15_relation_gat_unsigned_single_channel_low_mappo'
    actor_class = RelationUnsignedActor
    critic_class = RelationUnsignedCritic


class HomogeneousUnsignedMAPPOAgent(_UnsignedMAPPOAgent):
    CHECKPOINT_VERSION = 1
    ARCHITECTURE = 'v15_gat_unsigned_shared_qkv_single_channel_low_mappo'
    actor_class = HomogeneousUnsignedActor
    critic_class = HomogeneousUnsignedCritic


__all__ = [
    'HomogeneousUnsignedGraphEncoder',
    'HomogeneousUnsignedMAPPOAgent',
    'RelationUnsignedGraphEncoder',
    'RelationUnsignedMAPPOAgent',
    'UnsignedSparseDotAttentionLayer',
]

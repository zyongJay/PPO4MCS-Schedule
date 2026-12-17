"""Traditional homogeneous GCN baseline over the canonical v15 graph.

The baseline retains v15's node features, fixed node identities, binary edge
construction, Actor/Critic readout and two message-passing hops.  It removes
all relation/sign semantics and attention: every edge is an untyped edge in a
single graph, and each hop uses the standard self-looped symmetric degree
normalization ``D^-1/2 (A + I) D^-1/2 H W``.  The residual, normalization and
FFN wrapper is deliberately kept identical to the other v15 encoders so the
ablation concerns graph aggregation rather than the surrounding optimizer
scaffolding.
"""
from __future__ import annotations

import torch
from torch import nn

from global_signed_graph_v15 import (
    DIRECTED_RELATIONS,
    NODE_COUNTS,
    GlobalSignedGraphEncoder,
    V15SignedGraphActor,
    V15SignedGraphCritic,
)
from v15_signed_graph import V15SignedGraphMAPPOAgent


class HomogeneousGCNLayer(nn.Module):
    """One relation-agnostic, degree-normalized GCN message-passing hop."""

    def __init__(self, hidden_dim: int, dropout: float = 0.05):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(float(dropout))
        self.message_norms = nn.ModuleDict({
            node_type: nn.LayerNorm(hidden_dim) for node_type in NODE_COUNTS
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
            node_type: nn.LayerNorm(hidden_dim) for node_type in NODE_COUNTS
        })

    @staticmethod
    def _flat_indices(
        batch_index: torch.Tensor,
        node_index: torch.Tensor,
        node_count: int,
    ) -> torch.Tensor:
        return batch_index * int(node_count) + node_index

    def forward(self, states, edges, record_diagnostics: bool = True):
        batch_size = next(iter(states.values())).shape[0]
        degrees = {
            node_type: states[node_type].new_ones((
                batch_size, NODE_COUNTS[node_type],
            ))
            for node_type in NODE_COUNTS
        }
        # Every canonical relation contributes one untyped adjacency edge.
        # Degrees start at one, which is the explicit GCN self-loop.
        for relation, (_sign, target_type, _source_type) in (
            DIRECTED_RELATIONS.items()
        ):
            batch, target, _source = edges[relation]
            if batch.numel() == 0:
                continue
            flat_target = self._flat_indices(
                batch, target, NODE_COUNTS[target_type]
            )
            degrees[target_type].reshape(-1).index_add_(
                0,
                flat_target,
                degrees[target_type].new_ones(flat_target.numel()),
            )

        aggregate = {
            node_type: states[node_type] / degrees[node_type].unsqueeze(-1)
            for node_type in NODE_COUNTS
        }
        for relation, (_sign, target_type, source_type) in (
            DIRECTED_RELATIONS.items()
        ):
            batch, target, source = edges[relation]
            if batch.numel() == 0:
                continue
            target_degree = degrees[target_type][batch, target]
            source_degree = degrees[source_type][batch, source]
            normalized_message = states[source_type][batch, source] / (
                target_degree * source_degree
            ).sqrt().unsqueeze(-1)
            flat_target = self._flat_indices(
                batch, target, NODE_COUNTS[target_type]
            )
            aggregate[target_type].reshape(-1, self.hidden_dim).index_add_(
                0, flat_target, normalized_message
            )

        next_states = {}
        diagnostics: dict[str, float] = {}
        for node_type, own in states.items():
            convolution = torch.nn.functional.silu(
                self.linear(aggregate[node_type])
            )
            updated = self.message_norms[node_type](
                own + self.dropout(convolution)
            )
            updated = self.ffn_norms[node_type](
                updated + self.ffns[node_type](updated)
            )
            next_states[node_type] = updated
            if record_diagnostics:
                diagnostics[f'{node_type}_gcn_mean_degree'] = float(
                    degrees[node_type].detach().mean().item()
                )
                diagnostics[f'{node_type}_gcn_message_norm'] = float(
                    aggregate[node_type].detach().norm(dim=-1).mean().item()
                )
        return next_states, diagnostics


class HomogeneousGCNEncoder(GlobalSignedGraphEncoder):
    """v15 snapshot decoder followed by two homogeneous GCN hops."""

    def __init__(
        self,
        hidden_dim: int = 10,
        layers: int = 2,
        attention_heads: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__(hidden_dim, layers, attention_heads, dropout)
        self.layers = nn.ModuleList([
            HomogeneousGCNLayer(hidden_dim, dropout) for _ in range(layers)
        ])


class GCNActor(V15SignedGraphActor):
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
        self.graph_encoder = HomogeneousGCNEncoder(
            graph_hidden_dim, graph_layers, attention_heads
        )


class GCNCritic(V15SignedGraphCritic):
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
        self.graph_encoder = HomogeneousGCNEncoder(
            graph_hidden_dim, graph_layers, attention_heads
        )


class HomogeneousGCNMAPPOAgent(V15SignedGraphMAPPOAgent):
    """Checkpoint-compatible MAPPO adapter for the homogeneous GCN baseline."""

    CHECKPOINT_VERSION = 1
    ARCHITECTURE = 'v15_homogeneous_gcn_unsigned_low_mappo'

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
        self.low_actor = GCNActor(
            hidden_dim, graph_hidden_dim, graph_layers, attention_heads
        ).to(self.device)
        self.low_critic = GCNCritic(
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


__all__ = [
    'GCNActor',
    'GCNCritic',
    'HomogeneousGCNEncoder',
    'HomogeneousGCNLayer',
    'HomogeneousGCNMAPPOAgent',
]

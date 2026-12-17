"""V16 Top-2 hypergraph with separated PPO and structure gradients.

The graph, node features, signed relations and message equations are identical
to v16c.  Only gradient routing changes:

* PPO sees fixed (detached) memberships/prototypes, while it still trains the
  signed encoder and the hypergraph message/readout parameters;
* the membership generator is trained by the explicit structure objective;
* packed signed edges are decoded with uint8 temporaries instead of int64.
"""
from __future__ import annotations

import torch

from global_adaptive_hypergraph_v16_stage1 import (
    Stage1AdaptiveHypergraphActor,
    Stage1AdaptiveHypergraphCritic,
    Stage1AdaptiveHypergraphEncoder,
    Stage1AdaptiveMCSHypergraphLayer,
)
from global_signed_graph_v15 import GlobalSignedGraphEncoder


class UInt8GlobalSignedGraphEncoder(GlobalSignedGraphEncoder):
    """Losslessly unpack bits without an eight-times-larger int64 tensor."""

    @staticmethod
    def _decode_bits(edge_bytes: torch.Tensor) -> torch.Tensor:
        byte_values = edge_bytes.round().clamp(0, 255).to(torch.uint8)
        shifts = torch.arange(
            8, device=edge_bytes.device, dtype=torch.uint8
        )
        bits = (
            torch.bitwise_right_shift(
                byte_values.unsqueeze(-1), shifts
            )
            & torch.ones((), dtype=torch.uint8, device=edge_bytes.device)
        ).reshape(edge_bytes.shape[0], -1)
        # The parent layout may contain padding bits in the final byte.
        from observation_v16 import V16_LAYOUT
        return bits[:, :V16_LAYOUT.edge_bit_count].bool()


class AlternatingMCSHypergraphLayer(Stage1AdaptiveMCSHypergraphLayer):
    """Top-2 overlap structure whose policy-facing topology is detached."""

    def __init__(self, *args, detach_policy_structure: bool = True, **kwargs):
        kwargs.update(overlap_alignment=True, sparse_membership=True)
        super().__init__(*args, **kwargs)
        self.detach_policy_structure = bool(detach_policy_structure)

    def _policy_structure_views(self, query, membership):
        if not self.detach_policy_structure:
            return query, membership, self.prototype_mean
        return query.detach(), membership.detach(), self.prototype_mean.detach()

    def assignment_parameters(self) -> list[torch.nn.Parameter]:
        """Parameters that define MCS-to-hyperedge memberships only."""
        modules = (
            self.demand_query,
            self.demand_key,
            self.demand_value,
            self.assignment_encoder,
            self.assignment_node,
            self.assignment_edge,
            self.assignment_attention,
        )
        parameters = [
            self.prototype_mean,
            self.prototype_raw_scale,
            self.prototype_prior_logits,
        ]
        for module in modules:
            parameters.extend(module.parameters())
        return list({id(parameter): parameter for parameter in parameters}.values())

    def memberships_from_embeddings(
        self,
        mcs: torch.Tensor,
        ev: torch.Tensor,
        candidate_mask: torch.Tensor,
        active_mcs: torch.Tensor,
    ) -> torch.Tensor:
        demand, _weights = self._demand_pool(mcs, ev, candidate_mask)
        query = self.assignment_encoder(torch.cat((mcs, demand), dim=-1))
        membership, _components = self._memberships(query, active_mcs)
        return membership

    def structure_terms_from_embeddings(
        self,
        mcs: torch.Tensor,
        ev: torch.Tensor,
        candidate_mask: torch.Tensor,
        active_mcs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        membership = self.memberships_from_embeddings(
            mcs, ev, candidate_mask, active_mcs
        )
        return self._regularization_terms(
            membership, active_mcs, candidate_mask
        )


class AlternatingHypergraphEncoder(Stage1AdaptiveHypergraphEncoder):
    def __init__(
        self,
        hidden_dim: int = 10,
        signed_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
        dropout: float = 0.05,
    ):
        super().__init__(
            hidden_dim,
            signed_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            dropout,
            overlap_alignment=True,
            sparse_membership=True,
        )
        optimized_signed = UInt8GlobalSignedGraphEncoder(
            hidden_dim, signed_layers, attention_heads, dropout
        )
        optimized_signed.load_state_dict(self.signed_encoder.state_dict())
        self.signed_encoder = optimized_signed
        self.hypergraph = AlternatingMCSHypergraphLayer(
            hidden_dim=hidden_dim,
            hyperedge_count=hyperedge_count,
            temperature=membership_temperature,
            dropout=dropout,
        )


class AlternatingHypergraphActor(Stage1AdaptiveHypergraphActor):
    def __init__(
        self,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
    ):
        super().__init__(
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            overlap_alignment=True,
            sparse_membership=True,
        )
        self.graph_encoder = AlternatingHypergraphEncoder(
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        )


class AlternatingHypergraphCritic(Stage1AdaptiveHypergraphCritic):
    def __init__(
        self,
        original_global_dim: int,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
    ):
        super().__init__(
            original_global_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            overlap_alignment=True,
            sparse_membership=True,
        )
        self.graph_encoder = AlternatingHypergraphEncoder(
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        )


__all__ = [
    'AlternatingHypergraphActor',
    'AlternatingHypergraphCritic',
    'AlternatingHypergraphEncoder',
    'AlternatingMCSHypergraphLayer',
    'UInt8GlobalSignedGraphEncoder',
]

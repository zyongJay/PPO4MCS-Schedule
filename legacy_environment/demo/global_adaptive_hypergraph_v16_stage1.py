"""Stage-1 structural ablations for the v16 adaptive MCS hypergraph.

The v15 signed graph, one-hop MCS hypergraph message, Actor scorer and Critic
readout remain unchanged.  The only switches are:

* overlap alignment: softly align MCS co-membership with the current-step
  Jaccard overlap of their reachable quasi-EV candidate sets;
* sparse membership: retain only the top-2 latent-hyperedge logits per MCS.
"""
from __future__ import annotations

import torch

from global_adaptive_hypergraph_v16 import (
    AdaptiveMCSHypergraphLayer,
    V16AdaptiveHypergraphActor,
    V16AdaptiveHypergraphCritic,
    V16AdaptiveHypergraphEncoder,
)


class Stage1AdaptiveMCSHypergraphLayer(AdaptiveMCSHypergraphLayer):
    """V16 incidence layer with independently switchable stage-1 ablations."""

    def __init__(
        self,
        *args,
        overlap_alignment: bool = False,
        sparse_membership: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.overlap_alignment = bool(overlap_alignment)
        self.sparse_membership = bool(sparse_membership)

    def _normalize_membership_logits(
        self, logits: torch.Tensor
    ) -> torch.Tensor:
        if not self.sparse_membership or self.hyperedge_count <= 2:
            return torch.softmax(logits, dim=-1)
        top_count = min(2, self.hyperedge_count)
        top_indices = torch.topk(
            logits, k=top_count, dim=-1
        ).indices
        keep = torch.zeros_like(logits, dtype=torch.bool)
        keep.scatter_(-1, top_indices, True)
        masked = logits.masked_fill(
            ~keep, torch.finfo(logits.dtype).min
        )
        return torch.softmax(masked, dim=-1)

    @staticmethod
    def _candidate_overlap_terms(
        membership: torch.Tensor,
        active_mcs: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        dtype = membership.dtype
        candidate = candidate_mask.to(dtype=dtype)
        intersection = torch.einsum(
            'bne,bme->bnm', candidate, candidate
        )
        candidate_count = candidate.sum(dim=-1)
        union = (
            candidate_count.unsqueeze(2)
            + candidate_count.unsqueeze(1)
            - intersection
        )
        raw_target = intersection / union.clamp_min(1.0)

        node_count = membership.shape[1]
        upper = torch.triu(torch.ones(
            node_count, node_count, device=membership.device,
            dtype=torch.bool,
        ), diagonal=1)
        valid = (
            active_mcs.unsqueeze(2)
            & active_mcs.unsqueeze(1)
            & upper.unsqueeze(0)
        )

        # Preserve the Jaccard ordering while normalizing each dynamic scene
        # to a usable [0, 1] supervision range.  A scene with no overlapping
        # candidate sets contributes only negative-pair supervision.
        masked_target = raw_target.masked_fill(~valid, 0.0)
        target_max = masked_target.amax(
            dim=(1, 2), keepdim=True
        ).clamp_min(1e-8)
        target = masked_target / target_max
        prediction = torch.einsum(
            'bnk,bmk->bnm', membership, membership
        )

        positive = valid & (raw_target > 0.0)
        negative = valid & ~positive
        positive_count = positive.sum()
        negative_count = negative.sum()
        positive_loss = (
            ((prediction - target).square() * positive.to(dtype)).sum()
            / positive_count.clamp_min(1).to(dtype)
        )
        negative_loss = (
            (prediction.square() * negative.to(dtype)).sum()
            / negative_count.clamp_min(1).to(dtype)
        )
        if bool(positive_count.item()) and bool(negative_count.item()):
            alignment = 0.5 * (positive_loss + negative_loss)
        elif bool(positive_count.item()):
            alignment = positive_loss
        else:
            alignment = negative_loss

        valid_values = valid.to(dtype)
        pair_count = valid_values.sum()
        target_mean = (
            (raw_target * valid_values).sum()
            / pair_count.clamp_min(1.0)
        )
        target_variance = (
            ((raw_target - target_mean).square() * valid_values).sum()
            / pair_count.clamp_min(1.0)
        )
        prediction_mean = (
            (prediction * valid_values).sum()
            / pair_count.clamp_min(1.0)
        )
        return {
            'overlap_alignment': alignment,
            'overlap_pair_count': pair_count.detach(),
            'overlap_positive_pair_fraction': (
                positive_count.to(dtype) / pair_count.clamp_min(1.0)
            ).detach(),
            'overlap_target_mean': target_mean.detach(),
            'overlap_target_std': target_variance.sqrt().detach(),
            'overlap_prediction_mean': prediction_mean.detach(),
        }

    def _regularization_terms(
        self,
        membership: torch.Tensor,
        active_mcs: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        terms = super()._regularization_terms(
            membership, active_mcs, candidate_mask
        )
        if self.overlap_alignment:
            if candidate_mask is None:
                raise ValueError(
                    'overlap alignment requires the dynamic candidate mask'
                )
            terms.update(self._candidate_overlap_terms(
                membership, active_mcs, candidate_mask
            ))
        else:
            zero = membership.new_zeros(())
            terms.update({
                'overlap_alignment': zero,
                'overlap_pair_count': zero,
                'overlap_positive_pair_fraction': zero,
                'overlap_target_mean': zero,
                'overlap_target_std': zero,
                'overlap_prediction_mean': zero,
            })
        return terms


class Stage1AdaptiveHypergraphEncoder(V16AdaptiveHypergraphEncoder):
    def __init__(
        self,
        hidden_dim: int = 10,
        signed_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
        dropout: float = 0.05,
        overlap_alignment: bool = False,
        sparse_membership: bool = False,
    ):
        super().__init__(
            hidden_dim,
            signed_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            dropout,
        )
        self.hypergraph = Stage1AdaptiveMCSHypergraphLayer(
            hidden_dim=hidden_dim,
            hyperedge_count=hyperedge_count,
            temperature=membership_temperature,
            dropout=dropout,
            overlap_alignment=overlap_alignment,
            sparse_membership=sparse_membership,
        )


class Stage1AdaptiveHypergraphActor(V16AdaptiveHypergraphActor):
    def __init__(
        self,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
        overlap_alignment: bool = False,
        sparse_membership: bool = False,
    ):
        super().__init__(
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        )
        self.graph_encoder = Stage1AdaptiveHypergraphEncoder(
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            overlap_alignment=overlap_alignment,
            sparse_membership=sparse_membership,
        )


class Stage1AdaptiveHypergraphCritic(V16AdaptiveHypergraphCritic):
    def __init__(
        self,
        original_global_dim: int,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
        overlap_alignment: bool = False,
        sparse_membership: bool = False,
    ):
        super().__init__(
            original_global_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        )
        self.graph_encoder = Stage1AdaptiveHypergraphEncoder(
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            overlap_alignment=overlap_alignment,
            sparse_membership=sparse_membership,
        )


__all__ = [
    'Stage1AdaptiveHypergraphActor',
    'Stage1AdaptiveHypergraphCritic',
    'Stage1AdaptiveHypergraphEncoder',
    'Stage1AdaptiveMCSHypergraphLayer',
]

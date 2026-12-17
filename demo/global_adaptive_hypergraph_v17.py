"""V17 candidate-conditioned readout over the learned v16 MCS hypergraph.

The v16 Top-2 memberships keep their candidate-set-overlap semantics and the
same pretraining/alternating optimizer boundary.  V17 changes only policy
message readout: every candidate quasi receives a different message formed
from other MCS nodes that can also reach that exact quasi.
"""
from __future__ import annotations

import torch
from torch import nn

from global_adaptive_hypergraph_v16 import _mlp
from global_adaptive_hypergraph_v16_alternating import (
    AlternatingHypergraphActor,
    AlternatingHypergraphCritic,
    AlternatingHypergraphEncoder,
    AlternatingMCSHypergraphLayer,
    UInt8GlobalSignedGraphEncoder,
)
from global_signed_graph_v15 import gather_policy_nodes
from observation_v17 import (
    CANDIDATE_EV_INDEX,
    CANDIDATE_IS_STAY,
    EV_NODE_COUNT,
)


class CandidateConditionedMCSHypergraphLayer(
    AlternatingMCSHypergraphLayer
):
    """Read a separate other-MCS message for every policy candidate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden_dim = self.hidden_dim
        self.candidate_source = nn.Linear(
            hidden_dim, hidden_dim, bias=False
        )
        self.candidate_target = nn.Linear(
            hidden_dim, hidden_dim, bias=False
        )
        self.candidate_edge = nn.Linear(
            hidden_dim, hidden_dim, bias=False
        )
        self.candidate_attention = nn.Linear(
            hidden_dim, 1, bias=False
        )

    def _candidate_messages(
        self,
        mcs: torch.Tensor,
        ev: torch.Tensor,
        graph_candidate_mask: torch.Tensor,
        active_mcs: torch.Tensor,
        current_mcs: torch.Tensor,
        policy_candidates: torch.Tensor,
        membership: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size, action_count = policy_candidates.shape[:2]
        batch_index = torch.arange(batch_size, device=mcs.device)
        current = current_mcs.clamp(0, mcs.shape[1] - 1)
        own = mcs[batch_index, current]

        ev_index_raw = policy_candidates[..., CANDIDATE_EV_INDEX].long()
        ev_index = ev_index_raw.clamp(0, EV_NODE_COUNT - 1)
        candidate_ev = ev[
            batch_index.unsqueeze(1).expand_as(ev_index), ev_index
        ]
        is_stay = policy_candidates[..., CANDIDATE_IS_STAY] > 0.5
        target_valid = (ev_index_raw >= 0) & ~is_stay

        # [B, A, N]: another MCS is relevant only when the exact candidate
        # quasi is also present in that MCS's current reachable set.
        reachable = torch.gather(
            graph_candidate_mask,
            2,
            ev_index.unsqueeze(1).expand(
                -1, graph_candidate_mask.shape[1], -1
            ),
        ).transpose(1, 2)
        not_self = torch.arange(
            mcs.shape[1], device=mcs.device
        ).view(1, 1, -1) != current.view(-1, 1, 1)
        relevant = (
            reachable
            & active_mcs.unsqueeze(1)
            & not_self
            & target_valid.unsqueeze(-1)
        )

        message_membership = (
            membership.detach()
            if self.detach_policy_structure else membership
        )
        message_prototype = (
            self.prototype_mean.detach()
            if self.detach_policy_structure else self.prototype_mean
        )

        base_score = self.contribution_attention(torch.tanh(
            self.contribution_node(mcs).unsqueeze(2)
            + self.contribution_edge(message_prototype)
            .unsqueeze(0).unsqueeze(0)
        )).squeeze(-1)
        candidate_features = torch.tanh(
            self.candidate_source(mcs)
            .unsqueeze(1).unsqueeze(3)
            + self.candidate_target(candidate_ev)
            .unsqueeze(2).unsqueeze(3)
            + self.candidate_edge(message_prototype)
            .view(1, 1, 1, self.hyperedge_count, self.hidden_dim)
        )
        # Apply the projection as a 2-D GEMM.  Passing the five-dimensional
        # tensor directly to nn.Linear makes PyTorch 2.14 route the weight
        # gradient through its Triton bmm_outer_product kernel.  That optional
        # JIT path requires system Python development headers, while the
        # mathematically identical flattened Linear uses the standard CUDA
        # eager kernels already exercised by v16.
        candidate_score = self.candidate_attention(
            candidate_features.reshape(-1, self.hidden_dim)
        ).reshape(
            batch_size,
            action_count,
            mcs.shape[1],
            self.hyperedge_count,
        )
        score = base_score.unsqueeze(1) + candidate_score

        valid = relevant.unsqueeze(-1)
        stable_score = score.masked_fill(~valid, -1e9)
        shift = stable_score.amax(dim=2, keepdim=True).detach()
        raw_weight = (
            message_membership.unsqueeze(1)
            * torch.exp(stable_score - shift)
            * valid.to(mcs.dtype)
        )
        denominator = raw_weight.sum(dim=2, keepdim=True)
        node_to_edge = raw_weight / denominator.clamp_min(1e-12)
        edge_message = torch.einsum(
            'bank,bnd->bakd', node_to_edge, self.value(mcs)
        )

        own_membership = message_membership[batch_index, current]
        hyper_message = torch.einsum(
            'bk,bakd->bad', own_membership, edge_message
        )
        own_by_candidate = own.unsqueeze(1).expand(
            -1, action_count, -1
        )
        gate = torch.sigmoid(self.gate(torch.cat((
            own_by_candidate, hyper_message,
        ), dim=-1)))
        delta = self.message(gate * hyper_message)
        updated = self.message_norm(
            own_by_candidate + self.dropout(delta)
        )
        updated = self.ffn_norm(updated + self.ffn(updated))

        # A stay/padding action or a target with no competing reachable MCS
        # receives no invented hypergraph context.
        has_related_source = relevant.any(dim=-1)
        updated = torch.where(
            has_related_source.unsqueeze(-1), updated, own_by_candidate
        )
        return updated, {
            'hyper_message': hyper_message,
            'gate': gate,
            'has_related_source': has_related_source,
            'related_source_count': relevant.sum(dim=-1),
            'target_valid': target_valid,
            'own': own_by_candidate,
        }

    def forward_candidate_conditioned(
        self,
        mcs: torch.Tensor,
        ev: torch.Tensor,
        graph_candidate_mask: torch.Tensor,
        active_mcs: torch.Tensor,
        current_mcs: torch.Tensor,
        policy_candidates: torch.Tensor,
        record_diagnostics: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # Reuse the complete v16 structure path and its diagnostics.  The
        # MCS-level update returned by the parent is intentionally discarded;
        # only its learned membership matrix is retained for v17 readout.
        _unused, membership, regularization = super().forward(
            mcs,
            ev,
            graph_candidate_mask,
            active_mcs,
            record_diagnostics=record_diagnostics,
        )
        updated, details = self._candidate_messages(
            mcs,
            ev,
            graph_candidate_mask,
            active_mcs,
            current_mcs,
            policy_candidates,
            membership,
        )
        if record_diagnostics and self._diagnostic_rows:
            with torch.no_grad():
                target = details['target_valid']
                target_count = target.sum().clamp_min(1)
                related = details['has_related_source'] & target
                message_norm = details['hyper_message'].norm(dim=-1)
                update_norm = (
                    updated - details['own']
                ).norm(dim=-1)
                # Candidate variation is zero only when all candidate-specific
                # MCS representations are identical within a decision row.
                centered = updated - updated.mean(dim=1, keepdim=True)
                row = self._diagnostic_rows[-1]
                row.update({
                    'hypergraph_message_norm': float(
                        (message_norm * target).sum().item()
                        / target_count.item()
                    ),
                    'hypergraph_gate_mean': float(
                        details['gate'][target].mean().item()
                        if bool(target.any()) else 0.0
                    ),
                    'hypergraph_update_norm': float(
                        (update_norm * target).sum().item()
                        / target_count.item()
                    ),
                    'candidate_conditioned_target_count': float(
                        target.float().sum(dim=1).mean().item()
                    ),
                    'candidate_conditioned_related_fraction': float(
                        related.sum().item() / target_count.item()
                    ),
                    'candidate_conditioned_related_mcs_count': float(
                        (
                            details['related_source_count']
                            * target.to(details['related_source_count'].dtype)
                        ).sum().item() / target_count.item()
                    ),
                    'candidate_conditioned_embedding_variation': float(
                        centered.norm(dim=-1).mean().item()
                    ),
                    'nan_count': float(torch.isnan(updated).sum().item()),
                    'inf_count': float(torch.isinf(updated).sum().item()),
                })
        return updated, membership, regularization


class CandidateConditionedHypergraphEncoder(AlternatingHypergraphEncoder):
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
        )
        self.hypergraph = CandidateConditionedMCSHypergraphLayer(
            hidden_dim=hidden_dim,
            hyperedge_count=hyperedge_count,
            temperature=membership_temperature,
            dropout=dropout,
        )
        # This controls observability only.  The signed encoder, membership
        # generator and candidate-conditioned message equations are identical
        # in both modes.
        self.record_diagnostics = True

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        """Toggle diagnostic bookkeeping without changing graph values."""
        self.record_diagnostics = bool(enabled)
        self.signed_encoder.set_diagnostics_enabled(enabled)
        if not self.record_diagnostics:
            self.hypergraph._diagnostic_rows.clear()

    def encode_policy_candidates(
        self,
        policy_self_state: torch.Tensor,
        policy_candidates: torch.Tensor,
    ):
        unbatched = policy_self_state.dim() == 1
        if unbatched:
            policy_self_state = policy_self_state.unsqueeze(0)
        if policy_candidates.dim() == 2:
            policy_candidates = policy_candidates.unsqueeze(0)
        current, mcs, fcs, ev = self.signed_encoder(policy_self_state)
        batch_index = torch.arange(mcs.shape[0], device=mcs.device)
        own = mcs[
            batch_index, current.clamp(0, mcs.shape[1] - 1)
        ]
        if self.hypergraph_enabled:
            active, graph_candidate_mask = self._primitive_masks(
                policy_self_state
            )
            candidate_own, _membership, _terms = (
                self.hypergraph.forward_candidate_conditioned(
                    mcs,
                    ev,
                    graph_candidate_mask,
                    active,
                    current,
                    policy_candidates,
                    record_diagnostics=self.record_diagnostics,
                )
            )
        else:
            candidate_own = own.unsqueeze(1).expand(
                -1, policy_candidates.shape[1], -1
            )
        result = current, own, candidate_own, mcs, fcs, ev
        if unbatched:
            return tuple(value.squeeze(0) for value in result)
        return result


class CandidateConditionedHypergraphActor(AlternatingHypergraphActor):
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
        )
        self.graph_encoder = CandidateConditionedHypergraphEncoder(
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        )

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        self.graph_encoder.set_diagnostics_enabled(enabled)
        if not enabled:
            self._logit_rows.clear()

    def logits(self, self_state, candidates):
        unbatched = self_state.dim() == 1
        if unbatched:
            self_state = self_state.unsqueeze(0)
        if candidates.dim() == 2:
            candidates = candidates.unsqueeze(0)
        current, _own, candidate_own, mcs_h, _fcs_h, ev_h = (
            self.graph_encoder.encode_policy_candidates(
                self_state, candidates
            )
        )
        _base_own, candidate_ev, relation = gather_policy_nodes(
            current, mcs_h, ev_h, candidates
        )
        logits = self.scorer(torch.cat((
            candidate_own,
            candidate_ev,
            self.relation_encoder(relation),
        ), dim=-1)).squeeze(-1)
        if self.graph_encoder.record_diagnostics:
            with torch.no_grad():
                finite = logits[torch.isfinite(logits)]
                self._logit_rows.append({
                    'mean': float(finite.mean().item())
                    if finite.numel() else 0.0,
                    'std': float(finite.std(unbiased=False).item())
                    if finite.numel() else 0.0,
                    'nan_count': float(torch.isnan(logits).sum().item()),
                    'inf_count': float(torch.isinf(logits).sum().item()),
                })
        return logits.squeeze(0) if unbatched else logits


class CandidateConditionedHypergraphCritic(AlternatingHypergraphCritic):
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
        )
        self.graph_encoder = CandidateConditionedHypergraphEncoder(
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        )

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        self.graph_encoder.set_diagnostics_enabled(enabled)

    def forward(self, global_state, self_state, candidates, candidate_mask):
        if global_state.dim() == 1:
            global_state = global_state.unsqueeze(0)
        if self_state.dim() == 1:
            self_state = self_state.unsqueeze(0)
        if candidates.dim() == 2:
            candidates = candidates.unsqueeze(0)
        if candidate_mask.dim() == 1:
            candidate_mask = candidate_mask.unsqueeze(0)
        current, own, candidate_own, mcs_h, _fcs_h, ev_h = (
            self.graph_encoder.encode_policy_candidates(
                self_state, candidates
            )
        )
        _base_own, candidate_ev, relation = gather_policy_nodes(
            current, mcs_h, ev_h, candidates
        )
        candidate_h = self.candidate_encoder(torch.cat((
            candidate_own,
            candidate_ev,
            self.relation_encoder(relation),
        ), dim=-1))
        mask = candidate_mask.to(candidate_h.device, dtype=torch.bool)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1).to(
            candidate_h.dtype
        )
        pooled_mean = (
            candidate_h * mask.unsqueeze(-1)
        ).sum(dim=1) / count
        pooled_max = candidate_h.masked_fill(
            ~mask.unsqueeze(-1), torch.finfo(candidate_h.dtype).min
        ).max(dim=1).values
        original = global_state[..., :self.original_global_dim]
        return self.value_head(torch.cat((
            original, own, pooled_mean, pooled_max,
        ), dim=-1)).squeeze(-1)


__all__ = [
    'CandidateConditionedHypergraphActor',
    'CandidateConditionedHypergraphCritic',
    'CandidateConditionedHypergraphEncoder',
    'CandidateConditionedMCSHypergraphLayer',
    'UInt8GlobalSignedGraphEncoder',
]

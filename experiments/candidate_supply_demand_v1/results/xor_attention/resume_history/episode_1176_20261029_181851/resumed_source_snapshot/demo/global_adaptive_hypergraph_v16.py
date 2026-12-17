"""V16 signed-graph encoder with adaptive latent MCS hyperedges.

The v15 binary signed graph and its two synchronous attention hops are kept
unchanged.  After those hops, ten canonical MCS embeddings are assigned to a
fixed number of unsigned latent hyperedges by deterministic Gaussian
responsibilities refined with attention.  A single leave-one-out
node--hyperedge--node update augments only MCS embeddings.

No Gaussian sample is drawn in the policy forward pass.  Deterministic
responsibilities are important for PPO because rollout and update log
probabilities must not differ due to unrecorded topology noise.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from global_signed_graph_v15 import (
    GlobalSignedGraphEncoder,
    gather_policy_nodes,
)
from observation_v16 import (
    CANDIDATE_ENERGY_MARGIN,
    CANDIDATE_IS_STAY,
    EV_NODE_COUNT,
    EV_QUASI_FEATURE_INDEX,
    MCS_BROKEN_FEATURE_INDEX,
    MCS_NODE_COUNT,
    MCS_STRANDED_FEATURE_INDEX,
    V16_LAYOUT,
)


def _mlp(input_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, output_dim),
        nn.LayerNorm(output_dim),
        nn.SiLU(),
        nn.Linear(output_dim, output_dim),
        nn.LayerNorm(output_dim),
        nn.SiLU(),
    )


class AdaptiveMCSHypergraphLayer(nn.Module):
    """One deterministic adaptive soft-hypergraph update over MCS nodes."""

    def __init__(
        self,
        hidden_dim: int,
        hyperedge_count: int = 3,
        temperature: float = 0.7,
        minimum_scale: float = 0.1,
        maximum_scale: float = 3.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        if hyperedge_count <= 0:
            raise ValueError('v16 hyperedge_count must be positive')
        if temperature <= 0.0:
            raise ValueError('v16 membership temperature must be positive')
        self.hidden_dim = int(hidden_dim)
        self.hyperedge_count = int(hyperedge_count)
        self.temperature = float(temperature)
        self.minimum_scale = float(minimum_scale)
        self.maximum_scale = float(maximum_scale)

        self.demand_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.demand_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.demand_value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.assignment_encoder = _mlp(hidden_dim * 2, hidden_dim)

        prototype = torch.randn(hyperedge_count, hidden_dim)
        prototype = F.normalize(prototype, dim=-1)
        self.prototype_mean = nn.Parameter(prototype)
        initial_scale = 1.0 - minimum_scale
        raw_scale = math.log(math.expm1(max(initial_scale, 1e-3)))
        self.prototype_raw_scale = nn.Parameter(torch.full(
            (hyperedge_count, hidden_dim), raw_scale
        ))
        self.prototype_prior_logits = nn.Parameter(torch.zeros(
            hyperedge_count
        ))

        self.assignment_node = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.assignment_edge = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.assignment_attention = nn.Linear(hidden_dim, 1, bias=False)

        self.contribution_node = nn.Linear(
            hidden_dim, hidden_dim, bias=False
        )
        self.contribution_edge = nn.Linear(
            hidden_dim, hidden_dim, bias=False
        )
        self.contribution_attention = nn.Linear(hidden_dim, 1, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.message = _mlp(hidden_dim, hidden_dim)
        self.message_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(float(dropout))
        self._diagnostic_rows: list[dict[str, float]] = []

    def prototype_scale(self) -> torch.Tensor:
        return (
            F.softplus(self.prototype_raw_scale) + self.minimum_scale
        ).clamp(max=self.maximum_scale)

    def _demand_pool(
        self,
        mcs: torch.Tensor,
        ev: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.einsum(
            'bnd,bed->bne',
            self.demand_query(mcs),
            self.demand_key(ev),
        ) / math.sqrt(float(self.hidden_dim))
        mask = candidate_mask.to(dtype=torch.bool)
        masked_scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(masked_scores, dim=-1)
        weights = weights * mask.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pooled = torch.einsum(
            'bne,bed->bnd', weights, self.demand_value(ev)
        )
        return pooled, weights

    def _normalize_membership_logits(
        self, logits: torch.Tensor
    ) -> torch.Tensor:
        """Map assignment logits to incidences; variants override this hook."""
        return torch.softmax(logits, dim=-1)

    def _memberships(
        self,
        query: torch.Tensor,
        active_mcs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        scale = self.prototype_scale()
        difference = (
            query.unsqueeze(2) - self.prototype_mean.unsqueeze(0).unsqueeze(0)
        )
        gaussian = -0.5 * (
            (difference / scale.unsqueeze(0).unsqueeze(0)).square()
            + 2.0 * torch.log(scale).unsqueeze(0).unsqueeze(0)
        ).mean(dim=-1)
        prior = torch.log_softmax(self.prototype_prior_logits, dim=0)
        attention = self.assignment_attention(torch.tanh(
            self.assignment_node(query).unsqueeze(2)
            + self.assignment_edge(self.prototype_mean)
            .unsqueeze(0).unsqueeze(0)
        )).squeeze(-1)
        logits = (gaussian + prior + attention) / self.temperature
        membership = self._normalize_membership_logits(logits)
        membership = (
            membership
            * active_mcs.unsqueeze(-1).to(membership.dtype)
        )
        return membership, {
            'gaussian': gaussian,
            'prior': prior,
            'attention': attention,
            'logits': logits,
        }

    @staticmethod
    def _candidate_overlap_correlation(
        membership: torch.Tensor,
        candidate_mask: torch.Tensor,
        active_mcs: torch.Tensor,
    ) -> float:
        with torch.no_grad():
            candidate = candidate_mask.to(dtype=membership.dtype)
            intersection = torch.einsum('bne,bme->bnm', candidate, candidate)
            count = candidate.sum(dim=-1)
            union = (
                count.unsqueeze(2) + count.unsqueeze(1) - intersection
            )
            jaccard = intersection / union.clamp_min(1.0)
            co_membership = torch.einsum(
                'bnk,bmk->bnm', membership, membership
            )
            pair = torch.triu(torch.ones(
                MCS_NODE_COUNT,
                MCS_NODE_COUNT,
                device=membership.device,
                dtype=torch.bool,
            ), diagonal=1)
            valid = (
                active_mcs.unsqueeze(2) & active_mcs.unsqueeze(1)
                & pair.unsqueeze(0)
            )
            pair_index = pair.nonzero(as_tuple=False)
            left = co_membership[:, pair_index[:, 0], pair_index[:, 1]]
            right = jaccard[:, pair_index[:, 0], pair_index[:, 1]]
            valid_pair = valid[:, pair_index[:, 0], pair_index[:, 1]]
            weight = valid_pair.to(left.dtype)
            count = weight.sum(dim=1).clamp_min(1.0)
            left_mean = (left * weight).sum(dim=1) / count
            right_mean = (right * weight).sum(dim=1) / count
            left_centered = (left - left_mean.unsqueeze(1)) * weight
            right_centered = (right - right_mean.unsqueeze(1)) * weight
            numerator = (left_centered * right_centered).sum(dim=1)
            denominator = (
                left_centered.square().sum(dim=1).sqrt()
                * right_centered.square().sum(dim=1).sqrt()
            )
            valid_batch = (count >= 2.0) & (denominator > 1e-12)
            if not bool(valid_batch.any()):
                return 0.0
            correlation = numerator[valid_batch] / denominator[valid_batch]
            return float(correlation.mean().item())

    def _regularization_terms(
        self,
        membership: torch.Tensor,
        active_mcs: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        del candidate_mask
        active = active_mcs.to(membership.dtype)
        active_count = active.sum(dim=1, keepdim=True).clamp_min(1.0)
        mass = membership.sum(dim=1) / active_count
        balance = (mass - 1.0 / self.hyperedge_count).square().mean()
        row_entropy = -(
            membership.clamp_min(1e-12).log() * membership
        ).sum(dim=-1)
        entropy = (row_entropy * active).sum() / active.sum().clamp_min(1.0)
        normalized_prototypes = F.normalize(self.prototype_mean, dim=-1)
        gram = normalized_prototypes @ normalized_prototypes.transpose(0, 1)
        off_diagonal = gram - torch.eye(
            self.hyperedge_count, device=gram.device, dtype=gram.dtype
        )
        diversity = off_diagonal.square().sum() / max(
            self.hyperedge_count * (self.hyperedge_count - 1), 1
        )
        return {
            'balance': balance,
            'entropy': entropy,
            'diversity': diversity,
        }

    def _policy_structure_views(
        self,
        query: torch.Tensor,
        membership: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return structure tensors consumed by the policy message path.

        The original v16 behavior keeps every tensor differentiable.  The
        pretrain/alternating variant overrides this hook so PPO can train the
        message readout without updating, or back-propagating through, the
        semantic membership generator.
        """
        return query, membership, self.prototype_mean

    def forward(
        self,
        mcs: torch.Tensor,
        ev: torch.Tensor,
        candidate_mask: torch.Tensor,
        active_mcs: torch.Tensor,
        record_diagnostics: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        demand, demand_weights = self._demand_pool(
            mcs, ev, candidate_mask
        )
        query = self.assignment_encoder(torch.cat((mcs, demand), dim=-1))
        membership, assignment_components = self._memberships(
            query, active_mcs
        )

        message_query, message_membership, message_prototype = (
            self._policy_structure_views(query, membership)
        )

        contribution_logits = self.contribution_attention(torch.tanh(
            self.contribution_node(message_query).unsqueeze(2)
            + self.contribution_edge(message_prototype)
            .unsqueeze(0).unsqueeze(0)
        )).squeeze(-1)
        # Normalize each latent hyperedge over its member MCS nodes.  Using
        # unnormalized positive weights avoids NaNs for empty hyperedges.
        shifted = contribution_logits - contribution_logits.amax(
            dim=1, keepdim=True
        ).detach()
        raw_weight = message_membership * torch.exp(shifted)
        node_to_edge = raw_weight / raw_weight.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-12)

        value = self.value(mcs)
        hyperedge = torch.einsum('bnk,bnd->bkd', node_to_edge, value)
        own_contribution = (
            node_to_edge.unsqueeze(-1) * value.unsqueeze(2)
        )
        leave_one_out_denominator = 1.0 - node_to_edge
        leave_one_out = (
            hyperedge.unsqueeze(1) - own_contribution
        ) / leave_one_out_denominator.unsqueeze(-1).clamp_min(1e-6)
        leave_one_out = torch.where(
            (leave_one_out_denominator > 1e-6).unsqueeze(-1),
            leave_one_out,
            torch.zeros_like(leave_one_out),
        )
        hyper_message = (
            message_membership.unsqueeze(-1) * leave_one_out
        ).sum(dim=2)
        gate = torch.sigmoid(self.gate(torch.cat((mcs, hyper_message), dim=-1)))
        delta = self.message(gate * hyper_message)
        updated = self.message_norm(mcs + self.dropout(delta))
        updated = self.ffn_norm(updated + self.ffn(updated))
        updated = torch.where(
            active_mcs.unsqueeze(-1), updated, mcs
        )

        regularization = self._regularization_terms(
            membership, active_mcs, candidate_mask
        )
        if record_diagnostics:
            with torch.no_grad():
                active = active_mcs.to(membership.dtype)
                active_count = active.sum(dim=1, keepdim=True).clamp_min(1.0)
                mass = membership.sum(dim=1) / active_count
                entropy = -(
                    membership.clamp_min(1e-12).log() * membership
                ).sum(dim=-1)
                entropy = (
                    (entropy * active).sum(dim=1)
                    / active.sum(dim=1).clamp_min(1.0)
                )
                maximum = membership.max(dim=-1).values
                maximum = (
                    (maximum * active).sum(dim=1)
                    / active.sum(dim=1).clamp_min(1.0)
                )
                effective_count = torch.exp(-(
                    mass.clamp_min(1e-12).log() * mass
                ).sum(dim=-1))
                hard_assignment = membership.argmax(dim=-1)
                hard_counts = (
                    F.one_hot(
                        hard_assignment, num_classes=self.hyperedge_count
                    ).to(membership.dtype)
                    * active_mcs.unsqueeze(-1).to(membership.dtype)
                ).sum(dim=1)
                hard_nonempty = (hard_counts > 0).float().sum(dim=-1)
                hard_dominant_fraction = (
                    hard_counts.max(dim=-1).values
                    / active.sum(dim=1).clamp_min(1.0)
                )
                sorted_membership = membership.sort(
                    dim=-1, descending=True
                ).values
                membership_margin = (
                    sorted_membership[..., 0]
                    - sorted_membership[..., 1]
                )
                membership_margin = (
                    (membership_margin * active).sum(dim=1)
                    / active.sum(dim=1).clamp_min(1.0)
                )
                uniform_kl = math.log(self.hyperedge_count) - entropy
                membership_node_std = []
                for batch_index in range(membership.shape[0]):
                    valid = active_mcs[batch_index]
                    values = membership[batch_index, valid]
                    membership_node_std.append(
                        values.std(dim=0, unbiased=False).mean()
                        if values.shape[0] > 1
                        else membership.new_zeros(())
                    )
                membership_node_std = torch.stack(membership_node_std)

                pairwise_membership_l1 = []
                query_pair_cosine = []
                for batch_index in range(membership.shape[0]):
                    valid = active_mcs[batch_index]
                    memberships = membership[batch_index, valid]
                    queries = query[batch_index, valid]
                    if memberships.shape[0] <= 1:
                        pairwise_membership_l1.append(
                            membership.new_zeros(())
                        )
                        query_pair_cosine.append(membership.new_zeros(()))
                        continue
                    pair_index = torch.triu_indices(
                        memberships.shape[0], memberships.shape[0],
                        offset=1, device=membership.device,
                    )
                    pairwise_membership_l1.append((
                        memberships[pair_index[0]]
                        - memberships[pair_index[1]]
                    ).abs().sum(dim=-1).mean())
                    normalized_query = F.normalize(queries, dim=-1)
                    query_pair_cosine.append((
                        normalized_query[pair_index[0]]
                        * normalized_query[pair_index[1]]
                    ).sum(dim=-1).mean())
                pairwise_membership_l1 = torch.stack(
                    pairwise_membership_l1
                )
                query_pair_cosine = torch.stack(query_pair_cosine)

                normalized_hyperedge = F.normalize(hyperedge, dim=-1)
                edge_pair = torch.triu_indices(
                    self.hyperedge_count, self.hyperedge_count, offset=1,
                    device=membership.device,
                )
                hyperedge_pair_cosine = (
                    (
                        normalized_hyperedge[:, edge_pair[0]]
                        * normalized_hyperedge[:, edge_pair[1]]
                    ).sum(dim=-1).mean()
                    if edge_pair.shape[1]
                    else membership.new_zeros(())
                )

                assignment_spreads = {}
                for name, component in assignment_components.items():
                    if name == 'prior':
                        spread = component.std(unbiased=False)
                    else:
                        edge_std = component.std(dim=-1, unbiased=False)
                        spread = (
                            (edge_std * active).sum()
                            / active.sum().clamp_min(1.0)
                        )
                    assignment_spreads[name] = spread
                scale = self.prototype_scale()
                prototype = F.normalize(self.prototype_mean, dim=-1)
                gram = prototype @ prototype.transpose(0, 1)
                pair = torch.triu_indices(
                    self.hyperedge_count, self.hyperedge_count, offset=1,
                    device=gram.device,
                )
                prototype_similarity = (
                    gram[pair[0], pair[1]].mean()
                    if pair.shape[1] else gram.new_zeros(())
                )
                candidate_counts = candidate_mask.sum(dim=-1).float()
                self._diagnostic_rows.append({
                    'membership_entropy': float(entropy.mean().item()),
                    'membership_max_probability': float(maximum.mean().item()),
                    'effective_hyperedge_count': float(
                        effective_count.mean().item()
                    ),
                    'hard_nonempty_hyperedge_count': float(
                        hard_nonempty.mean().item()
                    ),
                    'hard_dominant_hyperedge_fraction': float(
                        hard_dominant_fraction.mean().item()
                    ),
                    'membership_top1_top2_margin': float(
                        membership_margin.mean().item()
                    ),
                    'membership_kl_from_uniform': float(
                        uniform_kl.mean().item()
                    ),
                    'membership_std_across_mcs': float(
                        membership_node_std.mean().item()
                    ),
                    'pairwise_membership_l1_distance': float(
                        pairwise_membership_l1.mean().item()
                    ),
                    'assignment_gaussian_edge_std': float(
                        assignment_spreads['gaussian'].item()
                    ),
                    'assignment_prior_edge_std': float(
                        assignment_spreads['prior'].item()
                    ),
                    'assignment_attention_edge_std': float(
                        assignment_spreads['attention'].item()
                    ),
                    'assignment_logit_edge_std': float(
                        assignment_spreads['logits'].item()
                    ),
                    'query_pair_cosine': float(
                        query_pair_cosine.mean().item()
                    ),
                    'hyperedge_embedding_pair_cosine': float(
                        hyperedge_pair_cosine.item()
                    ),
                    'active_mcs_count': float(
                        active.sum(dim=1).mean().item()
                    ),
                    'minimum_hyperedge_mass': float(mass.min(dim=-1).values.mean().item()),
                    'maximum_hyperedge_mass': float(mass.max(dim=-1).values.mean().item()),
                    'prototype_pair_cosine': float(prototype_similarity.item()),
                    'prototype_scale_mean': float(scale.mean().item()),
                    'prototype_scale_min': float(scale.min().item()),
                    'prototype_scale_max': float(scale.max().item()),
                    'candidate_quasi_count_per_mcs': float(
                        (candidate_counts * active).sum().item()
                        / active.sum().clamp_min(1.0).item()
                    ),
                    'demand_attention_max_weight': float(
                        demand_weights.max(dim=-1).values.mean().item()
                    ),
                    'hypergraph_message_norm': float(
                        hyper_message.norm(dim=-1).mean().item()
                    ),
                    'hypergraph_gate_mean': float(gate.mean().item()),
                    'hypergraph_update_norm': float(
                        (updated - mcs).norm(dim=-1).mean().item()
                    ),
                    'membership_candidate_overlap_correlation': (
                        self._candidate_overlap_correlation(
                            membership, candidate_mask, active_mcs
                        )
                    ),
                    'balance_loss': float(regularization['balance'].item()),
                    'entropy_loss': float(regularization['entropy'].item()),
                    'diversity_loss': float(regularization['diversity'].item()),
                    'overlap_alignment_loss': float(
                        regularization.get(
                            'overlap_alignment', membership.new_zeros(())
                        ).item()
                    ),
                    'overlap_pair_count': float(
                        regularization.get(
                            'overlap_pair_count', membership.new_zeros(())
                        ).item()
                    ),
                    'overlap_positive_pair_fraction': float(
                        regularization.get(
                            'overlap_positive_pair_fraction',
                            membership.new_zeros(()),
                        ).item()
                    ),
                    'overlap_target_mean': float(
                        regularization.get(
                            'overlap_target_mean', membership.new_zeros(())
                        ).item()
                    ),
                    'overlap_target_std': float(
                        regularization.get(
                            'overlap_target_std', membership.new_zeros(())
                        ).item()
                    ),
                    'overlap_prediction_mean': float(
                        regularization.get(
                            'overlap_prediction_mean',
                            membership.new_zeros(()),
                        ).item()
                    ),
                    'nan_count': float(torch.isnan(updated).sum().item()),
                    'inf_count': float(torch.isinf(updated).sum().item()),
                    **{
                        f'soft_mass_hyperedge_{edge_index}': float(
                            mass[:, edge_index].mean().item()
                        )
                        for edge_index in range(self.hyperedge_count)
                    },
                    **{
                        f'hard_fraction_hyperedge_{edge_index}': float((
                            hard_counts[:, edge_index]
                            / active.sum(dim=1).clamp_min(1.0)
                        ).mean().item())
                        for edge_index in range(self.hyperedge_count)
                    },
                })
        return updated, membership, regularization

    def pop_diagnostics(self, prefix: str) -> dict[str, float]:
        rows, self._diagnostic_rows = self._diagnostic_rows, []
        if not rows:
            return {}
        return {
            f'{prefix}_{field}': float(np.mean([
                row.get(field, 0.0) for row in rows
            ]))
            for field in rows[0]
        }


class V16AdaptiveHypergraphEncoder(nn.Module):
    """Unchanged v15 signed encoder followed by one adaptive MCS hyper-hop."""

    def __init__(
        self,
        hidden_dim: int = 10,
        signed_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.signed_encoder = GlobalSignedGraphEncoder(
            hidden_dim, signed_layers, attention_heads, dropout
        )
        self.hypergraph = AdaptiveMCSHypergraphLayer(
            hidden_dim=hidden_dim,
            hyperedge_count=hyperedge_count,
            temperature=membership_temperature,
            dropout=dropout,
        )
        self.hypergraph_enabled = True

    def _primitive_masks(
        self, policy_self_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, raw_mcs, _raw_fcs, raw_ev, edge_bytes = (
            self.signed_encoder.unpack(policy_self_state)
        )
        bits = self.signed_encoder._decode_bits(edge_bytes)
        mcs_ev = bits[:, :V16_LAYOUT.mcs_ev_positive_bits].reshape(
            policy_self_state.shape[0], MCS_NODE_COUNT, EV_NODE_COUNT
        )
        quasi = raw_ev[..., EV_QUASI_FEATURE_INDEX] > 0.5
        active_mcs = (
            (raw_mcs[..., MCS_BROKEN_FEATURE_INDEX] < 0.5)
            & (raw_mcs[..., MCS_STRANDED_FEATURE_INDEX] < 0.5)
        )
        candidate_mask = (
            mcs_ev & quasi.unsqueeze(1) & active_mcs.unsqueeze(-1)
        )
        return active_mcs, candidate_mask

    def forward(self, policy_self_state: torch.Tensor):
        unbatched = policy_self_state.dim() == 1
        if unbatched:
            policy_self_state = policy_self_state.unsqueeze(0)
        current, mcs, fcs, ev = self.signed_encoder(policy_self_state)
        if self.hypergraph_enabled:
            active_mcs, candidate_mask = self._primitive_masks(
                policy_self_state
            )
            mcs, _membership, _regularization = self.hypergraph(
                mcs, ev, candidate_mask, active_mcs
            )
        result = current, mcs, fcs, ev
        if unbatched:
            return tuple(value.squeeze(0) for value in result)
        return result

    def auxiliary_terms(
        self, policy_self_state: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        if policy_self_state.dim() == 1:
            policy_self_state = policy_self_state.unsqueeze(0)
        # Auxiliary anti-collapse losses update only the latent-hypergraph
        # module; they must not reshape the signed backbone embeddings.
        with torch.no_grad():
            _current, mcs, _fcs, ev = self.signed_encoder(policy_self_state)
            active_mcs, candidate_mask = self._primitive_masks(
                policy_self_state
            )
        _updated, _membership, terms = self.hypergraph(
            mcs.detach(),
            ev.detach(),
            candidate_mask,
            active_mcs,
            record_diagnostics=False,
        )
        return terms

    def set_hypergraph_enabled(self, enabled: bool) -> None:
        self.hypergraph_enabled = bool(enabled)

    def pop_diagnostics(self, prefix: str) -> dict[str, float]:
        result = self.signed_encoder.pop_diagnostics(prefix)
        result.update(self.hypergraph.pop_diagnostics(
            prefix.replace('_graph', '_hypergraph')
        ))
        return result


class V16AdaptiveHypergraphActor(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
    ):
        super().__init__()
        self.graph_encoder = V16AdaptiveHypergraphEncoder(
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        )
        self.relation_encoder = _mlp(3, graph_hidden_dim)
        self.scorer = nn.Sequential(
            nn.Linear(graph_hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self._logit_rows: list[dict[str, float]] = []

    def logits(self, self_state, candidates):
        unbatched = self_state.dim() == 1
        if unbatched:
            self_state = self_state.unsqueeze(0)
        if candidates.dim() == 2:
            candidates = candidates.unsqueeze(0)
        current, mcs_h, _fcs_h, ev_h = self.graph_encoder(self_state)
        own, candidate_ev, relation = gather_policy_nodes(
            current, mcs_h, ev_h, candidates
        )
        relation_h = self.relation_encoder(relation)
        logits = self.scorer(torch.cat((
            own.unsqueeze(1).expand(-1, candidates.shape[1], -1),
            candidate_ev,
            relation_h,
        ), dim=-1)).squeeze(-1)
        with torch.no_grad():
            finite = logits[torch.isfinite(logits)]
            self._logit_rows.append({
                'mean': float(finite.mean().item()) if finite.numel() else 0.0,
                'std': float(finite.std(unbiased=False).item())
                if finite.numel() else 0.0,
                'nan_count': float(torch.isnan(logits).sum().item()),
                'inf_count': float(torch.isinf(logits).sum().item()),
            })
        return logits.squeeze(0) if unbatched else logits

    def distribution(self, self_state, candidates, mask):
        logits = self.logits(self_state, candidates)
        valid = mask.to(device=logits.device, dtype=torch.bool)
        if not torch.all(valid.any(dim=-1)):
            raise ValueError('every v16 Actor row requires a legal action')
        return torch.distributions.Categorical(
            logits=logits.masked_fill(
                ~valid, torch.finfo(logits.dtype).min
            )
        )

    def pop_diagnostics(self):
        rows, self._logit_rows = self._logit_rows, []
        result = self.graph_encoder.pop_diagnostics('actor_graph')
        for field in ('mean', 'std', 'nan_count', 'inf_count'):
            result[f'actor_logit_{field}'] = float(np.mean([
                row[field] for row in rows
            ])) if rows else 0.0
        return result


class V16AdaptiveHypergraphCritic(nn.Module):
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
        super().__init__()
        self.original_global_dim = int(original_global_dim)
        self.graph_encoder = V16AdaptiveHypergraphEncoder(
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        )
        self.relation_encoder = _mlp(3, graph_hidden_dim)
        self.candidate_encoder = _mlp(
            graph_hidden_dim * 3, graph_hidden_dim
        )
        self.value_head = nn.Sequential(
            nn.Linear(
                original_global_dim + graph_hidden_dim * 3,
                hidden_dim,
            ),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, global_state, self_state, candidates, candidate_mask):
        if global_state.dim() == 1:
            global_state = global_state.unsqueeze(0)
        if self_state.dim() == 1:
            self_state = self_state.unsqueeze(0)
        if candidates.dim() == 2:
            candidates = candidates.unsqueeze(0)
        if candidate_mask.dim() == 1:
            candidate_mask = candidate_mask.unsqueeze(0)
        current, mcs_h, _fcs_h, ev_h = self.graph_encoder(self_state)
        own, candidate_ev, relation = gather_policy_nodes(
            current, mcs_h, ev_h, candidates
        )
        candidate_h = self.candidate_encoder(torch.cat((
            own.unsqueeze(1).expand_as(candidate_ev),
            candidate_ev,
            self.relation_encoder(relation),
        ), dim=-1))
        mask = candidate_mask.to(candidate_h.device, dtype=torch.bool)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1).to(candidate_h.dtype)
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
    'AdaptiveMCSHypergraphLayer',
    'V16AdaptiveHypergraphActor',
    'V16AdaptiveHypergraphCritic',
    'V16AdaptiveHypergraphEncoder',
]

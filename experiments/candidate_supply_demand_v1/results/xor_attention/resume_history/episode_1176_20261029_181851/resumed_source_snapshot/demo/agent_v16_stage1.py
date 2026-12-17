"""Shared MAPPO agent implementation for v16a/v16b/v16c stage-1 ablations."""
from __future__ import annotations

import numpy as np
import torch

from agent_v16 import (
    V16AdaptiveHypergraphMAPPOAgent,
    _HypergraphGradientTelemetryAdam,
)
from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from global_adaptive_hypergraph_v16_stage1 import (
    Stage1AdaptiveHypergraphActor,
    Stage1AdaptiveHypergraphCritic,
)


class Stage1AdaptiveHypergraphMAPPOAgent(
    V16AdaptiveHypergraphMAPPOAgent
):
    """Configurable stage-1 agent; concrete versions only set class flags."""

    OVERLAP_ALIGNMENT = False
    SPARSE_MEMBERSHIP = False
    VERSION_NAME = 'v16-stage1'

    def __init__(
        self,
        original_global_state_dim: int,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
        low_actor_lr: float = 3e-4,
        low_critic_lr: float = 5e-4,
        recharge_threshold_kwh: float = MCS_RECHARGE_THRESHOLD,
        battery_capacity_kwh: float = MCS_BATTERY_CAPACITY,
        device: str = 'cpu',
    ):
        super().__init__(
            original_global_state_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            low_actor_lr,
            low_critic_lr,
            recharge_threshold_kwh,
            battery_capacity_kwh,
            device,
        )
        self.low_actor = Stage1AdaptiveHypergraphActor(
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            overlap_alignment=self.OVERLAP_ALIGNMENT,
            sparse_membership=self.SPARSE_MEMBERSHIP,
        ).to(self.device)
        self.low_critic = Stage1AdaptiveHypergraphCritic(
            original_global_state_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            overlap_alignment=self.OVERLAP_ALIGNMENT,
            sparse_membership=self.SPARSE_MEMBERSHIP,
        ).to(self.device)
        self.low_optimizer = _HypergraphGradientTelemetryAdam(
            self.low_actor.parameters(),
            telemetry_module=self.low_actor.graph_encoder.hypergraph,
            lr=low_actor_lr,
        )
        self.low_critic_optimizer = _HypergraphGradientTelemetryAdam(
            self.low_critic.parameters(),
            telemetry_module=self.low_critic.graph_encoder.hypergraph,
            lr=low_critic_lr,
        )

    def hypergraph_auxiliary_update(
        self,
        low_buffer,
        balance_weight: float = 1e-3,
        entropy_weight: float = 1e-4,
        diversity_weight: float = 1e-4,
        overlap_weight: float = 1e-2,
        max_grad_norm: float = 0.5,
        max_samples: int = 128,
    ) -> dict[str, float]:
        transitions = list(low_buffer.transitions)
        if not transitions:
            return {'hypergraph_auxiliary_sample_count': 0}
        sample_count = min(len(transitions), int(max_samples))
        indices = np.linspace(
            0, len(transitions) - 1, sample_count, dtype=np.int64
        )
        states = self._tensor(np.stack([
            transitions[int(index)].low_self_state for index in indices
        ]))

        effective_overlap_weight = (
            float(overlap_weight) if self.OVERLAP_ALIGNMENT else 0.0
        )
        result: dict[str, float] = {
            'hypergraph_auxiliary_sample_count': int(sample_count),
            'hypergraph_balance_weight': float(balance_weight),
            'hypergraph_entropy_weight': float(entropy_weight),
            'hypergraph_diversity_weight': float(diversity_weight),
            'hypergraph_overlap_alignment_weight': float(
                effective_overlap_weight
            ),
        }
        modules = (
            ('actor', self.low_actor.graph_encoder, self.low_optimizer),
            ('critic', self.low_critic.graph_encoder,
             self.low_critic_optimizer),
        )
        for prefix, encoder, optimizer in modules:
            optimizer.zero_grad(set_to_none=True)
            terms = encoder.auxiliary_terms(states)
            loss = (
                float(balance_weight) * terms['balance']
                + float(entropy_weight) * terms['entropy']
                + float(diversity_weight) * terms['diversity']
                + effective_overlap_weight
                * terms['overlap_alignment']
            )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                encoder.hypergraph.parameters(), float(max_grad_norm)
            )
            optimizer.step()
            result.update({
                f'{prefix}_hypergraph_auxiliary_loss': float(loss.item()),
                f'{prefix}_hypergraph_balance_loss': float(
                    terms['balance'].item()
                ),
                f'{prefix}_hypergraph_entropy_loss': float(
                    terms['entropy'].item()
                ),
                f'{prefix}_hypergraph_diversity_loss': float(
                    terms['diversity'].item()
                ),
                f'{prefix}_hypergraph_overlap_alignment_loss': float(
                    terms['overlap_alignment'].item()
                ),
                f'{prefix}_hypergraph_overlap_pair_count': float(
                    terms['overlap_pair_count'].item()
                ),
                f'{prefix}_hypergraph_overlap_positive_pair_fraction': float(
                    terms['overlap_positive_pair_fraction'].item()
                ),
                f'{prefix}_hypergraph_overlap_target_mean': float(
                    terms['overlap_target_mean'].item()
                ),
                f'{prefix}_hypergraph_overlap_target_std': float(
                    terms['overlap_target_std'].item()
                ),
                f'{prefix}_hypergraph_overlap_prediction_mean': float(
                    terms['overlap_prediction_mean'].item()
                ),
                f'{prefix}_hypergraph_auxiliary_grad_norm': float(
                    grad_norm.item()
                ),
            })
        return result


__all__ = ['Stage1AdaptiveHypergraphMAPPOAgent']

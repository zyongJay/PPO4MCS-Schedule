"""V17 MAPPO agent with candidate-conditioned hypergraph messages."""
from __future__ import annotations

from pathlib import Path

import torch

from agent_v16_alternating import V16PretrainedAlternatingMAPPOAgent
from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from global_adaptive_hypergraph_v17 import (
    CandidateConditionedHypergraphActor,
    CandidateConditionedHypergraphCritic,
)
from observation_v17 import (
    FEATURE_SCHEMA,
    V17_CANDIDATE_DIM,
    V17_LAYOUT,
    V17_SELF_DIM,
)


class V17CandidateConditionedMAPPOAgent(
    V16PretrainedAlternatingMAPPOAgent
):
    """Preserve v16 semantic topology while conditioning readout on actions."""

    CHECKPOINT_VERSION = 1
    ARCHITECTURE = (
        'v17_v16_top2_semantic_hypergraph_candidate_conditioned_messages'
    )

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
        structure_lr: float = 3e-4,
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
            structure_lr,
            recharge_threshold_kwh,
            battery_capacity_kwh,
            device,
        )
        self.low_self_dim = int(V17_SELF_DIM)
        self.low_candidate_dim = int(V17_CANDIDATE_DIM)
        self.low_actor = CandidateConditionedHypergraphActor(
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        ).to(self.device)
        self.low_critic = CandidateConditionedHypergraphCritic(
            original_global_state_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        ).to(self.device)
        self._rebuild_v17_optimizers(
            float(low_actor_lr), float(low_critic_lr)
        )

    def _rebuild_v17_optimizers(
        self, low_actor_lr: float, low_critic_lr: float
    ) -> None:
        self.actor_structure_parameters = (
            self.low_actor.graph_encoder.hypergraph.assignment_parameters()
        )
        self.critic_structure_parameters = (
            self.low_critic.graph_encoder.hypergraph.assignment_parameters()
        )
        actor_structure_ids = {
            id(parameter) for parameter in self.actor_structure_parameters
        }
        critic_structure_ids = {
            id(parameter) for parameter in self.critic_structure_parameters
        }
        self.ppo_actor_parameters = [
            parameter for parameter in self.low_actor.parameters()
            if id(parameter) not in actor_structure_ids
        ]
        self.ppo_critic_parameters = [
            parameter for parameter in self.low_critic.parameters()
            if id(parameter) not in critic_structure_ids
        ]
        self.actor_signed_parameters = list(
            self.low_actor.graph_encoder.signed_encoder.parameters()
        )
        self.critic_signed_parameters = list(
            self.low_critic.graph_encoder.signed_encoder.parameters()
        )
        self.actor_message_parameters = [
            parameter
            for parameter in self.low_actor.graph_encoder.hypergraph.parameters()
            if id(parameter) not in actor_structure_ids
        ]
        self.critic_message_parameters = [
            parameter
            for parameter in self.low_critic.graph_encoder.hypergraph.parameters()
            if id(parameter) not in critic_structure_ids
        ]
        self.low_optimizer = torch.optim.Adam(
            self.ppo_actor_parameters, lr=low_actor_lr
        )
        self.low_critic_optimizer = torch.optim.Adam(
            self.ppo_critic_parameters, lr=low_critic_lr
        )
        self.actor_structure_optimizer = torch.optim.Adam(
            self.actor_structure_parameters, lr=self.structure_lr
        )
        self.critic_structure_optimizer = torch.optim.Adam(
            self.critic_structure_parameters, lr=self.structure_lr
        )
        self.structure_pretraining_metrics = {}
        self.structure_pretrained = False

    def pop_training_diagnostics(self):
        result = super().pop_training_diagnostics()
        result.update({
            'v17_graph_state_dim': int(V17_LAYOUT.graph_dim),
            'v17_policy_self_dim': int(V17_SELF_DIM),
            'v17_policy_candidate_dim': int(V17_CANDIDATE_DIM),
            'v17_candidate_conditioned_readout': 1,
        })
        return result

    def set_graph_diagnostics_enabled(self, enabled: bool) -> None:
        """Disable instrumentation only; learned graph computation remains."""
        self.low_actor.set_diagnostics_enabled(enabled)
        self.low_critic.set_diagnostics_enabled(enabled)

    def save(self, path, metadata=None):
        torch.save({
            'checkpoint_version': self.CHECKPOINT_VERSION,
            'architecture': self.ARCHITECTURE,
            'hidden_dim': self.hidden_dim,
            'graph_hidden_dim': self.graph_hidden_dim,
            'graph_layers': self.graph_layers,
            'attention_heads': self.attention_heads,
            'hyperedge_count': self.hyperedge_count,
            'membership_temperature': self.membership_temperature,
            'structure_lr': self.structure_lr,
            'structure_pretrained': self.structure_pretrained,
            'structure_pretraining_metrics': self.structure_pretraining_metrics,
            'candidate_conditioning': (
                'exact_quasi_reachability_mask_plus_learned_mcs_ev_edge_attention'
            ),
            'original_global_state_dim': self.original_global_state_dim,
            'low_self_dim': self.low_self_dim,
            'low_candidate_dim': self.low_candidate_dim,
            'recharge_threshold_kwh': self.recharge_threshold_kwh,
            'battery_capacity_kwh': self.battery_capacity_kwh,
            'feature_schema': FEATURE_SCHEMA,
            'low_actor': self.low_actor.state_dict(),
            'low_critic': self.low_critic.state_dict(),
            'low_optimizer': self.low_optimizer.state_dict(),
            'low_critic_optimizer': self.low_critic_optimizer.state_dict(),
            'actor_structure_optimizer': (
                self.actor_structure_optimizer.state_dict()
            ),
            'critic_structure_optimizer': (
                self.critic_structure_optimizer.state_dict()
            ),
            'metadata': metadata or {},
        }, Path(path))

    @classmethod
    def _validate_checkpoint(cls, checkpoint):
        if checkpoint.get('architecture') != cls.ARCHITECTURE:
            raise ValueError('checkpoint is not a v17 candidate-conditioned model')
        if checkpoint.get('feature_schema') != FEATURE_SCHEMA:
            raise ValueError('v17 checkpoint feature schema mismatch')
        if int(checkpoint['low_self_dim']) != int(V17_SELF_DIM):
            raise ValueError('v17 checkpoint self-state width mismatch')
        if int(checkpoint['low_candidate_dim']) != int(V17_CANDIDATE_DIM):
            raise ValueError('v17 checkpoint candidate width mismatch')

    @classmethod
    def from_checkpoint(cls, path, device='cpu', load_optimizers=False):
        checkpoint = torch.load(
            Path(path), map_location='cpu', weights_only=False
        )
        cls._validate_checkpoint(checkpoint)
        agent = cls(
            checkpoint['original_global_state_dim'],
            checkpoint['hidden_dim'],
            checkpoint['graph_hidden_dim'],
            checkpoint['graph_layers'],
            checkpoint.get('attention_heads', 2),
            checkpoint.get('hyperedge_count', 3),
            checkpoint.get('membership_temperature', 0.7),
            structure_lr=checkpoint.get('structure_lr', 3e-4),
            recharge_threshold_kwh=checkpoint['recharge_threshold_kwh'],
            battery_capacity_kwh=checkpoint['battery_capacity_kwh'],
            device=device,
        )
        agent.low_actor.load_state_dict(checkpoint['low_actor'])
        agent.low_critic.load_state_dict(checkpoint['low_critic'])
        agent.structure_pretrained = bool(
            checkpoint.get('structure_pretrained', False)
        )
        agent.structure_pretraining_metrics = dict(
            checkpoint.get('structure_pretraining_metrics', {})
        )
        if load_optimizers:
            agent.low_optimizer.load_state_dict(checkpoint['low_optimizer'])
            agent.low_critic_optimizer.load_state_dict(
                checkpoint['low_critic_optimizer']
            )
            agent.actor_structure_optimizer.load_state_dict(
                checkpoint['actor_structure_optimizer']
            )
            agent.critic_structure_optimizer.load_state_dict(
                checkpoint['critic_structure_optimizer']
            )
        return agent, checkpoint.get('metadata', {})


__all__ = ['V17CandidateConditionedMAPPOAgent']

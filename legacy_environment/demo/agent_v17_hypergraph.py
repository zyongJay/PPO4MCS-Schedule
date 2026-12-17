"""MAPPO v17_hypergraph: local observations plus learned MCS hyperedges."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from agent_v16_alternating import V16PretrainedAlternatingMAPPOAgent
from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from global_hypergraph_v17_hypergraph import V17HypergraphActor, V17HypergraphCritic
from observation_v17_hypergraph import (
    FEATURE_SCHEMA, V17_HYPERGRAPH_SELF_DIM, V17_HYPERGRAPH_CANDIDATE_DIM,
)


class V17HypergraphMAPPOAgent(V16PretrainedAlternatingMAPPOAgent):
    """Reuse structure objectives/alternation and fixed-High rollout methods."""

    CHECKPOINT_VERSION = 1
    ARCHITECTURE = 'v17_hypergraph_local_ev_fcs_top2_candidate_conditioned'

    def __init__(self, original_global_state_dim, hidden_dim=128, graph_hidden_dim=10,
                 hyperedge_count=3, membership_temperature=0.7,
                 low_actor_lr=3e-4, low_critic_lr=5e-4, structure_lr=3e-4,
                 recharge_threshold_kwh=MCS_RECHARGE_THRESHOLD,
                 battery_capacity_kwh=MCS_BATTERY_CAPACITY, device='cpu'):
        # Parent constructors allocate signed backbones, so construct only
        # the modules this experiment actually uses.
        self.device = torch.device(device)
        self.original_global_state_dim = int(original_global_state_dim)
        self.hidden_dim = int(hidden_dim)
        self.graph_hidden_dim = int(graph_hidden_dim)
        self.graph_layers = 0
        self.attention_heads = 0
        self.hyperedge_count = int(hyperedge_count)
        self.membership_temperature = float(membership_temperature)
        self.structure_lr = float(structure_lr)
        self.recharge_threshold_kwh = float(recharge_threshold_kwh)
        self.battery_capacity_kwh = float(battery_capacity_kwh)
        self.low_self_dim = V17_HYPERGRAPH_SELF_DIM
        self.low_candidate_dim = V17_HYPERGRAPH_CANDIDATE_DIM
        self.deterministic_low_actions = False
        self.low_actor = V17HypergraphActor(
            hidden_dim, graph_hidden_dim, hyperedge_count, membership_temperature
        ).to(self.device)
        self.low_critic = V17HypergraphCritic(
            original_global_state_dim, hidden_dim, graph_hidden_dim,
            hyperedge_count, membership_temperature,
        ).to(self.device)
        self.actor_structure_parameters = self.low_actor.graph_encoder.hypergraph.assignment_parameters()
        self.critic_structure_parameters = self.low_critic.graph_encoder.hypergraph.assignment_parameters()
        actor_ids = {id(p) for p in self.actor_structure_parameters}
        critic_ids = {id(p) for p in self.critic_structure_parameters}
        self.ppo_actor_parameters = [p for p in self.low_actor.parameters() if id(p) not in actor_ids]
        self.ppo_critic_parameters = [p for p in self.low_critic.parameters() if id(p) not in critic_ids]
        self.low_optimizer = torch.optim.Adam(self.ppo_actor_parameters, lr=low_actor_lr)
        self.low_critic_optimizer = torch.optim.Adam(self.ppo_critic_parameters, lr=low_critic_lr)
        self.actor_structure_optimizer = torch.optim.Adam(self.actor_structure_parameters, lr=structure_lr)
        self.critic_structure_optimizer = torch.optim.Adam(self.critic_structure_parameters, lr=structure_lr)
        self.structure_pretraining_metrics = {}
        self.structure_pretrained = False
        self.set_graph_diagnostics_enabled(False)

    def set_graph_diagnostics_enabled(self, enabled):
        self.low_actor.set_diagnostics_enabled(enabled)
        self.low_critic.set_diagnostics_enabled(enabled)

    @torch.inference_mode()
    def _cache_signed_embeddings(self, encoder, states, chunk_size=16):
        """Parent pretraining hook: cache local embeddings, never signed ones."""
        front = encoder.local_encoder
        was_training = front.training
        front.eval()
        chunks = {name: [] for name in ('mcs', 'ev', 'active', 'candidate')}
        try:
            for start in range(0, len(states), int(chunk_size)):
                decoded = front.unpack(states[start:start + int(chunk_size)])
                _current, mcs, _fcs, ev = front.encode(decoded)
                active, candidate = front.primitive_masks(decoded)
                for name, value in zip(chunks, (mcs, ev, active, candidate)):
                    chunks[name].append(value.detach())
        finally:
            front.train(was_training)
        return {name: torch.cat(values) for name, values in chunks.items()}

    @staticmethod
    def _unique_graph_states(low_buffer, max_samples):
        if not low_buffer.transitions:
            return np.empty((0, V17_HYPERGRAPH_SELF_DIM), dtype=np.float32)
        return V16PretrainedAlternatingMAPPOAgent._unique_graph_states(low_buffer, max_samples)

    def pretrain_structure(self, snapshot_path, **kwargs):
        snapshots = np.load(Path(snapshot_path), mmap_mode='r', allow_pickle=False)
        if snapshots.ndim != 2 or snapshots.shape[1] != self.low_self_dim:
            raise ValueError('pretraining requires v17_hypergraph local snapshots')
        return super().pretrain_structure(snapshot_path, **kwargs)

    def save(self, path, metadata=None):
        payload = {
            'checkpoint_version': self.CHECKPOINT_VERSION,
            'architecture': self.ARCHITECTURE,
            'feature_schema': FEATURE_SCHEMA,
            'graph_layers': 0, 'attention_heads': 0, 'signed_graph': False,
            'structure_pretrained': self.structure_pretrained,
            'structure_pretraining_metrics': self.structure_pretraining_metrics,
            'low_actor': self.low_actor.state_dict(),
            'low_critic': self.low_critic.state_dict(),
            'low_optimizer': self.low_optimizer.state_dict(),
            'low_critic_optimizer': self.low_critic_optimizer.state_dict(),
            'actor_structure_optimizer': self.actor_structure_optimizer.state_dict(),
            'critic_structure_optimizer': self.critic_structure_optimizer.state_dict(),
            'metadata': metadata or {},
        }
        for key in ('original_global_state_dim', 'hidden_dim', 'graph_hidden_dim',
                    'hyperedge_count', 'membership_temperature', 'structure_lr',
                    'recharge_threshold_kwh', 'battery_capacity_kwh',
                    'low_self_dim', 'low_candidate_dim'):
            payload[key] = getattr(self, key)
        torch.save(payload, Path(path))

    @classmethod
    def _validate_checkpoint(cls, checkpoint):
        if (checkpoint.get('architecture') != cls.ARCHITECTURE
                or checkpoint.get('feature_schema') != FEATURE_SCHEMA
                or checkpoint.get('low_self_dim') != V17_HYPERGRAPH_SELF_DIM
                or checkpoint.get('low_candidate_dim') != V17_HYPERGRAPH_CANDIDATE_DIM):
            raise ValueError('checkpoint is not a compatible v17_hypergraph model')

    @classmethod
    def from_checkpoint(cls, path, device='cpu', load_optimizers=False):
        checkpoint = torch.load(Path(path), map_location='cpu', weights_only=False)
        cls._validate_checkpoint(checkpoint)
        agent = cls(**{key: checkpoint[key] for key in (
            'original_global_state_dim', 'hidden_dim', 'graph_hidden_dim',
            'hyperedge_count', 'membership_temperature', 'structure_lr',
            'recharge_threshold_kwh', 'battery_capacity_kwh',
        )}, device=device)
        metadata = agent.load(path, load_optimizers=load_optimizers)
        return agent, metadata

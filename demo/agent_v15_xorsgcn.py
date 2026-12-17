"""Full v15-xorsgcn: persistent XOR routing plus task metric decoder/loss."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from global_signed_graph_v15 import V15SignedGraphActor, gather_policy_nodes
from global_xor_sgcn_v15 import (AGGREGATION_CONFIG, GlobalXorSGCNEncoder, XorSGCNCritic,
                               resolve_graph_hidden_dim)
from loss_v15_xorsgcn import XorLossConfig, XorSGCNLoss
from observation_v15 import V15_CANDIDATE_DIM
from node_features_v15 import feature_spec, checkpoint_feature_version
from v15_signed_graph import V15SignedGraphMAPPOAgent


class XorSGCNActor(V15SignedGraphActor):
    """The same normalized embedding distance drives policy AND success loss."""

    def __init__(self, hidden_dim=128, graph_hidden_dim=None, graph_layers=2,
                 loss_config=None, *, node_features='legacy'):
        nn.Module.__init__(self)
        graph_hidden_dim = resolve_graph_hidden_dim(graph_hidden_dim, node_features=node_features)
        self.loss_config = loss_config or XorLossConfig()
        self.graph_encoder = GlobalXorSGCNEncoder(graph_hidden_dim, graph_layers,
                                                node_features=node_features)
        width = self.graph_encoder.output_dim
        self.mcs_projection = nn.Linear(width, graph_hidden_dim)
        self.ev_projection = nn.Linear(width, graph_hidden_dim)
        self.relation_bias = nn.Sequential(nn.Linear(3, graph_hidden_dim),
                                           nn.SiLU(), nn.Linear(graph_hidden_dim, 1))
        self.stay_cost = nn.Linear(width, 1)
        nn.init.zeros_(self.stay_cost.weight)
        nn.init.zeros_(self.stay_cost.bias)
        # With random normalized embeddings D~2, initial success probability~.5.
        self.success_bias = nn.Parameter(torch.tensor(
            2.0 * self.loss_config.success_distance_scale))
        self._logit_rows = []

    def components(self, self_state, candidates):
        unbatched = self_state.ndim == 1
        if unbatched:
            self_state = self_state.unsqueeze(0)
        if candidates.ndim == 2:
            candidates = candidates.unsqueeze(0)
        current, mcs_h, _fcs_h, ev_h = self.graph_encoder(self_state)
        own, candidate_ev, relation = gather_policy_nodes(current, mcs_h, ev_h, candidates)
        q = F.normalize(self.mcs_projection(own), dim=-1)
        k = F.normalize(self.ev_projection(candidate_ev), dim=-1)
        ev_distances = (q.unsqueeze(1) - k).square().sum(-1)
        # Stay is not an EV. Learn a bounded own-state cost on the same scale.
        stay_distances = 4.0 * torch.sigmoid(self.stay_cost(own))
        distances = torch.where(relation[..., 0] > 0.5, stay_distances, ev_distances)
        logits = (-distances / self.loss_config.temperature
                  + self.relation_bias(relation).squeeze(-1))
        success_logits = (self.success_bias
                          - self.loss_config.success_distance_scale * distances)
        result = {'logits': logits, 'distances': distances, 'success_logits': success_logits}
        return {k: v.squeeze(0) for k, v in result.items()} if unbatched else result

    def logits(self, self_state, candidates):
        return self.components(self_state, candidates)['logits']


class V15XorSGCNAgent(V15SignedGraphMAPPOAgent):
    ARCHITECTURE = 'v15_xorsgcn_persistent_xor_mean_metric_success_low_mappo'
    CHECKPOINT_VERSION = 2
    LOW_AUXILIARY_FIELDS = ('success_targets', 'success_mask')

    def __init__(self, original_global_state_dim, hidden_dim=128,
                 graph_hidden_dim=None, graph_layers=2, attention_heads=0,
                 low_actor_lr=3e-4, low_critic_lr=5e-4,
                 recharge_threshold_kwh=MCS_RECHARGE_THRESHOLD,
                 battery_capacity_kwh=MCS_BATTERY_CAPACITY,
                 device='cpu', *, loss_config=None, node_features='legacy'):
        if attention_heads != 0:
            raise ValueError('XORSGCN uses neighbor means, not attention; attention_heads must be 0')
        self.device = torch.device(device)
        self.hidden_dim = int(hidden_dim)
        self.graph_hidden_dim = resolve_graph_hidden_dim(graph_hidden_dim, node_features=node_features)
        self.graph_input_dim = self.task_dim = self.graph_hidden_dim
        self.graph_output_dim = 2 * self.graph_hidden_dim
        self.graph_layers = int(graph_layers)
        self.attention_heads = 0
        self.original_global_state_dim = int(original_global_state_dim)
        self.node_features = node_features
        self.feature_schema, layout, _ = feature_spec(node_features)
        self.low_self_dim = layout.policy_self_dim
        self.low_candidate_dim = int(V15_CANDIDATE_DIM)
        self.recharge_threshold_kwh = float(recharge_threshold_kwh)
        self.battery_capacity_kwh = float(battery_capacity_kwh)
        self.loss_config = loss_config or XorLossConfig()
        self.low_actor = XorSGCNActor(self.hidden_dim, self.graph_hidden_dim,
                                     self.graph_layers,
                                     self.loss_config, node_features=node_features).to(self.device)
        self.low_critic = XorSGCNCritic(self.original_global_state_dim, self.hidden_dim,
                                      self.graph_hidden_dim, self.graph_layers,
                                      node_features=node_features).to(self.device)
        self.auxiliary_loss = XorSGCNLoss(self.loss_config)
        self.low_optimizer = torch.optim.Adam(self.low_actor.parameters(), lr=low_actor_lr)
        self.low_critic_optimizer = torch.optim.Adam(self.low_critic.parameters(), lr=low_critic_lr)
        self.ppo_actor_parameters = list(self.low_actor.parameters())
        self.ppo_critic_parameters = list(self.low_critic.parameters())
        self.deterministic_low_actions = False
        self.set_graph_diagnostics_enabled(False)

    def prepare_low_auxiliary_batch(self, data, indices):
        # This training stage does not manufacture counterfactual rank labels.
        if self.loss_config.rank_weight:
            raise ValueError('training Lrank is disabled until a reliable rank-label collector is supplied')
        for key in self.LOW_AUXILIARY_FIELDS:
            if key not in data:
                raise ValueError(f'missing auxiliary rollout field: {key}')
        return {'success_normalizer': float(data['success_mask'][indices].sum().item())}

    def evaluate_low_with_auxiliary(self, self_states, candidates, masks, actions,
                                    auxiliary_batch, normalizers):
        parts = self.low_actor.components(self_states, candidates)
        if not masks.bool().any(-1).all() or not masks.gather(1, actions[:, None]).all():
            raise ValueError('PPO actions must be legal')
        distribution = torch.distributions.Categorical(logits=parts['logits'].masked_fill(
            ~masks.bool(), torch.finfo(parts['logits'].dtype).min))
        selected = parts['success_logits'].gather(1, actions[:, None]).squeeze(1)
        auxiliary, metrics = self.auxiliary_loss(
            selected, auxiliary_batch['success_targets'], auxiliary_batch['success_mask'],
            parts['distances'], legal_mask=masks, **normalizers)
        return distribution.log_prob(actions), distribution.entropy(), auxiliary, metrics

    def save(self, path, metadata=None):
        torch.save({
            'checkpoint_version': self.CHECKPOINT_VERSION,
            'architecture': self.ARCHITECTURE,
            'aggregation_stage': 'full_persistent_dual_channel_xor_sgcn',
            'aggregation_config': dict(AGGREGATION_CONFIG),
            'graph_output_dim': self.graph_output_dim,
            'graph_input_dim': self.graph_input_dim,
            'task_dim': self.task_dim,
            'loss_config': asdict(self.loss_config),
            **{key: getattr(self, key) for key in (
                'hidden_dim', 'graph_hidden_dim', 'graph_layers', 'attention_heads',
                'original_global_state_dim', 'low_self_dim', 'low_candidate_dim',
                'recharge_threshold_kwh', 'battery_capacity_kwh')},
            'feature_schema': self.feature_schema,
            'low_actor': self.low_actor.state_dict(),
            'low_critic': self.low_critic.state_dict(),
            'low_optimizer': self.low_optimizer.state_dict(),
            'low_critic_optimizer': self.low_critic_optimizer.state_dict(),
            'metadata': metadata or {},
        }, Path(path))

    @classmethod
    def _validate_checkpoint(cls, checkpoint):
        if checkpoint.get('architecture') != cls.ARCHITECTURE:
            raise ValueError('checkpoint is not full v15-xorsgcn; old v15/loss-only checkpoints cannot resume')
        version = checkpoint_feature_version(checkpoint)
        if checkpoint.get('low_self_dim') != feature_spec(version)[1].policy_self_dim:
            raise ValueError('v15-xorsgcn self-state width/feature schema mismatch')
        if checkpoint.get('low_candidate_dim') != V15_CANDIDATE_DIM:
            raise ValueError('v15-xorsgcn candidate width mismatch')
        if checkpoint.get('checkpoint_version') != cls.CHECKPOINT_VERSION:
            raise ValueError('v15-xorsgcn checkpoint version mismatch')
        if checkpoint.get('aggregation_config') != AGGREGATION_CONFIG:
            raise ValueError('v15-xorsgcn aggregation/routing configuration mismatch')
        if checkpoint.get('graph_output_dim') != 2 * checkpoint['graph_hidden_dim']:
            raise ValueError('XOR output must concatenate two full-width channels')
        for key in ('graph_input_dim', 'task_dim'):
            if checkpoint.get(key, checkpoint['graph_hidden_dim']) != checkpoint['graph_hidden_dim']:
                raise ValueError(f'XOR {key} must equal the per-channel width')
        if checkpoint.get('attention_heads') != 0 or checkpoint.get('graph_layers') != 2:
            raise ValueError('full v15-xorsgcn requires two mean layers and no attention')
        if 'loss_config' not in checkpoint:
            raise ValueError('v15-xorsgcn checkpoint missing loss/decoder configuration')
        XorLossConfig(**checkpoint['loss_config'])

    def _restore(self, checkpoint, load_optimizers):
        self._validate_checkpoint(checkpoint)
        if checkpoint['feature_schema'] != self.feature_schema:
            raise ValueError('Cannot resume across raw node feature versions; start a new experiment')
        if checkpoint['loss_config'] != asdict(self.loss_config):
            raise ValueError('resume loss/decoder configuration differs from checkpoint')
        for field in ('hidden_dim', 'graph_hidden_dim', 'graph_layers',
                      'original_global_state_dim', 'recharge_threshold_kwh', 'battery_capacity_kwh'):
            if checkpoint[field] != getattr(self, field):
                raise ValueError(f'resume architecture/policy configuration differs: {field}')
        self.low_actor.load_state_dict(checkpoint['low_actor'])
        self.low_critic.load_state_dict(checkpoint['low_critic'])
        if load_optimizers:
            self.low_optimizer.load_state_dict(checkpoint['low_optimizer'])
            self.low_critic_optimizer.load_state_dict(checkpoint['low_critic_optimizer'])
        return checkpoint.get('metadata', {})

    def load(self, path, load_optimizers=False):
        return self._restore(torch.load(Path(path), map_location=self.device,
                                        weights_only=False), load_optimizers)

    @classmethod
    def from_checkpoint(cls, path, device='cpu', load_optimizers=False):
        checkpoint = torch.load(Path(path), map_location='cpu', weights_only=False)
        cls._validate_checkpoint(checkpoint)
        agent = cls(checkpoint['original_global_state_dim'],
                    **{key: checkpoint[key] for key in (
                        'hidden_dim', 'graph_hidden_dim', 'graph_layers', 'attention_heads',
                        'recharge_threshold_kwh', 'battery_capacity_kwh')},
                    loss_config=XorLossConfig(**checkpoint['loss_config']), device=device,
                    node_features=checkpoint_feature_version(checkpoint))
        metadata = agent._restore(checkpoint, load_optimizers)
        return agent, metadata

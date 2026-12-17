"""New GCN/metric-success control. No dependency on any historical GCN code.

Only the canonical v15 snapshot codec and node-gather helper are shared with
the signed graph module. All neural modules, propagation, inference and
checkpoint handling below are built independently, without old GCN wrappers.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD, TOP_K_MCS_CANDIDATES
from global_signed_graph_v15 import DIRECTED_RELATIONS, GlobalSignedGraphEncoder, gather_policy_nodes
from loss_v15_xorsgcn import XorLossConfig, XorSGCNLoss
from observation_v15 import (EV_NODE_COUNT, FCS_NODE_COUNT,
    MCS_NODE_COUNT, V15_CANDIDATE_DIM)
from node_features_v15 import feature_spec, checkpoint_feature_version


NODE_OFFSETS = {'mcs': 0, 'fcs': MCS_NODE_COUNT, 'ev': MCS_NODE_COUNT + FCS_NODE_COUNT}
NODE_TOTAL = MCS_NODE_COUNT + FCS_NODE_COUNT + EV_NODE_COUNT
AGGREGATION_CONFIG = {
    'version': 1, 'operator': 'D^-1/2_(A+I)_D^-1/2_H_W_then_silu',
    'adjacency': 'binary_union_of_all_canonical_edges_ignore_sign_and_relation',
    'self_loops': 'exactly_one_per_node', 'edge_deduplication': True,
    'degree_normalization': 'symmetric_on_unsigned_union_including_self_loops',
    'node_type_specific_input_mapping': True, 'relation_specific_mapping': False,
    'attention': False, 'linear_bias': False, 'channels': 1,
    'layer_widths': [10, 32, 20], 'residual': False, 'ffn': False,
    'propagation_layernorm': False, 'dropout': False,
    'task_projection_dim': 10,
}

AGGREGATION_CONFIG_32 = {
    **AGGREGATION_CONFIG, 'version': 2,
    'layer_widths': [32, 104, 64], 'task_projection_dim': 32,
}


@dataclass(frozen=True)
class GCNDimensions:
    profile: str
    input_dim: int
    hidden_dim: int
    output_dim: int
    task_dim: int
    architecture: str
    checkpoint_version: int

    @property
    def aggregation_config(self):
        return dict(AGGREGATION_CONFIG_32 if self.profile == 'width32' else AGGREGATION_CONFIG)


DIMENSION_PROFILES = {
    'legacy': GCNDimensions('legacy', 10, 32, 20, 10,
        'v15_fresh_gcn_10_32_20_metric_success_low_mappo', 1),
    'width32': GCNDimensions('width32', 32, 104, 64, 32,
        'v15_fresh_gcn_32_104_64_metric_success_low_mappo', 2),
}


def resolve_gcn_dimensions(profile=None, *, node_features='legacy'):
    if profile is None:
        profile = 'width32' if node_features == 'optimized' else 'legacy'
    if profile not in DIMENSION_PROFILES:
        raise ValueError(f'Unknown GCN dimension profile: {profile}')
    return DIMENSION_PROFILES[profile]


def input_mlp(input_dim, output_dim):
    """Same input/readout MLP architecture as the XORSGCN control."""
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim),
        nn.SiLU(), nn.Linear(output_dim, output_dim), nn.LayerNorm(output_dim), nn.SiLU())


@dataclass
class NormalizedGCNAdjacency:
    targets: torch.Tensor
    sources: torch.Tensor
    weights: torch.Tensor
    batch_size: int
    node_count: int

    @classmethod
    def from_edges(cls, edges, batch_size, node_count, reference):
        """Unique directed pairs; reciprocal edges already exist in the codec.

        Never add reverse edges a second time. Degree is calculated on the
        unsigned union, not independently by sign or relation, and reused by
        both convolution layers. Self loops are inserted once, even if supplied.
        """
        batch, target, source = edges
        keys = (batch * node_count + target) * node_count + source
        own = torch.arange(batch_size * node_count, device=reference.device)
        keys = torch.unique(torch.cat((keys, own * node_count + own % node_count)))
        targets = keys // node_count
        sources = targets // node_count * node_count + keys % node_count
        degree = reference.new_zeros(batch_size * node_count)
        degree.index_add_(0, targets, reference.new_ones(targets.numel()))
        weights = (degree[targets] * degree[sources]).rsqrt()
        return cls(targets, sources, weights, batch_size, node_count)

    def aggregate(self, states):
        if states.shape[:2] != (self.batch_size, self.node_count):
            raise ValueError('GCN neighborhood/state shape mismatch')
        flat = states.reshape(self.batch_size * self.node_count, states.shape[-1])
        output = torch.zeros_like(flat)
        output.index_add_(0, self.targets, flat[self.sources] * self.weights.unsqueeze(-1))
        return output.reshape_as(states)


class FreshGCNLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, states, adjacency):
        return F.silu(self.linear(adjacency.aggregate(states)))


class FreshGCNEncoder(GlobalSignedGraphEncoder):
    """Only inherit unpack()/decode_edges(); never initialize signed layers."""
    def __init__(self, *, node_features='legacy', dimension_profile=None):
        nn.Module.__init__(self)
        self.dimensions = resolve_gcn_dimensions(dimension_profile, node_features=node_features)
        self.input_dim, self.hidden_dim, self.output_dim = (
            self.dimensions.input_dim, self.dimensions.hidden_dim, self.dimensions.output_dim)
        _, self.snapshot_layout, self.raw_node_dims = feature_spec(node_features)
        self.mcs_encoder = input_mlp(self.raw_node_dims[0], self.input_dim)
        self.fcs_encoder = input_mlp(self.raw_node_dims[1], self.input_dim)
        self.ev_encoder = input_mlp(self.raw_node_dims[2], self.input_dim)
        self.layers = nn.ModuleList((FreshGCNLayer(self.input_dim, self.hidden_dim),
                                     FreshGCNLayer(self.hidden_dim, self.output_dim)))
        for kind, count in (('mcs', MCS_NODE_COUNT), ('fcs', FCS_NODE_COUNT), ('ev', EV_NODE_COUNT)):
            self.register_buffer('_' + kind + '_tri',
                                 torch.triu_indices(count, count, offset=1), persistent=False)
        self.record_diagnostics = False
        self._diagnostic_rows = []

    @staticmethod
    def unsigned_edges(edges):
        groups = []
        for relation, (_ignored_sign, target_type, source_type) in DIRECTED_RELATIONS.items():
            batch, target, source = edges[relation]
            groups.append((batch, target + NODE_OFFSETS[target_type], source + NODE_OFFSETS[source_type]))
        return tuple(torch.cat([edge[col] for edge in groups]) for col in range(3))

    def forward(self, policy_self_state):
        if policy_self_state.ndim == 1:
            policy_self_state = policy_self_state.unsqueeze(0)
        shared = self._all_graphs_equal(policy_self_state)
        source = policy_self_state[:1] if shared else policy_self_state
        _, mcs, fcs, ev, packed_edges = self.unpack(source)
        states = torch.cat((self.mcs_encoder(mcs), self.fcs_encoder(fcs), self.ev_encoder(ev)), dim=1)
        adjacency = NormalizedGCNAdjacency.from_edges(
            self.unsigned_edges(self.decode_edges(packed_edges)), source.shape[0], NODE_TOTAL, states)
        for layer in self.layers:
            states = layer(states, adjacency)
        if shared and policy_self_state.shape[0] > 1:
            states = states.expand(policy_self_state.shape[0], -1, -1)
        return (policy_self_state[:, 0].long(), states[:, :MCS_NODE_COUNT],
            states[:, MCS_NODE_COUNT:MCS_NODE_COUNT + FCS_NODE_COUNT],
            states[:, MCS_NODE_COUNT + FCS_NODE_COUNT:])


class FreshGCNActor(nn.Module):
    def __init__(self, loss_config, *, node_features='legacy', dimension_profile=None):
        super().__init__()
        self.loss_config = loss_config
        self.graph_encoder = FreshGCNEncoder(node_features=node_features, dimension_profile=dimension_profile)
        width, task = self.graph_encoder.output_dim, self.graph_encoder.dimensions.task_dim
        self.mcs_projection = nn.Linear(width, task)
        self.ev_projection = nn.Linear(width, task)
        self.relation_bias = nn.Sequential(nn.Linear(3, task), nn.SiLU(), nn.Linear(task, 1))
        self.stay_cost = nn.Linear(width, 1)
        nn.init.zeros_(self.stay_cost.weight)
        nn.init.zeros_(self.stay_cost.bias)
        self.success_bias = nn.Parameter(torch.tensor(2. * loss_config.success_distance_scale))

    def components(self, self_state, candidates):
        unbatched = self_state.ndim == 1
        if unbatched:
            self_state = self_state.unsqueeze(0)
        if candidates.ndim == 2:
            candidates = candidates.unsqueeze(0)
        current, mcs, _fcs, ev = self.graph_encoder(self_state)
        own, candidate_ev, relation = gather_policy_nodes(current, mcs, ev, candidates)
        query = F.normalize(self.mcs_projection(own), dim=-1)
        keys = F.normalize(self.ev_projection(candidate_ev), dim=-1)
        distance = (query.unsqueeze(1) - keys).square().sum(-1)
        distance = torch.where(relation[..., 0] > .5, 4. * self.stay_cost(own).sigmoid(), distance)
        result = {
            'distances': distance,
            'logits': -distance / self.loss_config.temperature + self.relation_bias(relation).squeeze(-1),
            'success_logits': self.success_bias - self.loss_config.success_distance_scale * distance,
        }
        return {key: value.squeeze(0) for key, value in result.items()} if unbatched else result

    def logits(self, self_state, candidates):
        return self.components(self_state, candidates)['logits']

    @staticmethod
    def distribution_from_logits(logits, mask):
        mask = mask.to(device=logits.device, dtype=torch.bool)
        if not mask.any(-1).all():
            raise ValueError('Each Actor row requires a legal action')
        return torch.distributions.Categorical(logits=logits.masked_fill(~mask, torch.finfo(logits.dtype).min))

    def distribution(self, self_state, candidates, mask):
        return self.distribution_from_logits(self.logits(self_state, candidates), mask)


class FreshGCNCritic(nn.Module):
    def __init__(self, original_global_dim, hidden_dim, *, node_features='legacy', dimension_profile=None):
        super().__init__()
        self.original_global_dim = original_global_dim
        self.graph_encoder = FreshGCNEncoder(node_features=node_features, dimension_profile=dimension_profile)
        width = self.graph_encoder.output_dim
        self.relation_encoder = input_mlp(3, width)
        self.candidate_encoder = input_mlp(width * 3, width)
        self.value_head = nn.Sequential(nn.Linear(original_global_dim + width * 3, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, global_state, self_state, candidates, candidate_mask):
        if global_state.ndim == 1:
            global_state = global_state.unsqueeze(0)
        if self_state.ndim == 1:
            self_state = self_state.unsqueeze(0)
        if candidates.ndim == 2:
            candidates = candidates.unsqueeze(0)
        if candidate_mask.ndim == 1:
            candidate_mask = candidate_mask.unsqueeze(0)
        current, mcs, _fcs, ev = self.graph_encoder(self_state)
        own, candidate_ev, relation = gather_policy_nodes(current, mcs, ev, candidates)
        features = self.candidate_encoder(torch.cat((own.unsqueeze(1).expand_as(candidate_ev),
            candidate_ev, self.relation_encoder(relation)), dim=-1))
        mask = candidate_mask.to(device=features.device, dtype=torch.bool)
        if not mask.any(-1).all():
            raise ValueError('Each Critic row requires a legal candidate')
        count = mask.sum(1, keepdim=True).to(features.dtype)
        mean = (features * mask.unsqueeze(-1)).sum(1) / count
        maximum = features.masked_fill(~mask.unsqueeze(-1), torch.finfo(features.dtype).min).max(1).values
        return self.value_head(torch.cat((global_state[..., :self.original_global_dim], own, mean, maximum), dim=-1)).squeeze(-1)


class FreshGCNAgent:
    ARCHITECTURE = 'v15_fresh_gcn_10_32_20_metric_success_low_mappo'
    CHECKPOINT_VERSION = 1
    LOW_AUXILIARY_FIELDS = ('success_targets', 'success_mask')

    def __init__(self, original_global_state_dim, hidden_dim=128,
                 low_actor_lr=3e-4, low_critic_lr=5e-4,
                 recharge_threshold_kwh=MCS_RECHARGE_THRESHOLD,
                 battery_capacity_kwh=MCS_BATTERY_CAPACITY, device='cpu', *, loss_config=None,
                 node_features='legacy', dimension_profile=None):
        self.device = torch.device(device)
        self.hidden_dim = int(hidden_dim)
        self.original_global_state_dim = int(original_global_state_dim)
        dims = resolve_gcn_dimensions(dimension_profile, node_features=node_features)
        self.dimension_profile = dims.profile
        self.ARCHITECTURE, self.CHECKPOINT_VERSION = dims.architecture, dims.checkpoint_version
        self.aggregation_config = dims.aggregation_config
        self.graph_input_dim, self.graph_hidden_dim, self.graph_output_dim = (
            dims.input_dim, dims.hidden_dim, dims.output_dim)
        self.graph_layers, self.attention_heads, self.task_dim = 2, 0, dims.task_dim
        self.node_features = node_features
        self.feature_schema, layout, _ = feature_spec(node_features)
        self.low_self_dim, self.low_candidate_dim = layout.policy_self_dim, V15_CANDIDATE_DIM
        self.recharge_threshold_kwh, self.battery_capacity_kwh = float(recharge_threshold_kwh), float(battery_capacity_kwh)
        self.loss_config = loss_config or XorLossConfig()
        self.low_actor = FreshGCNActor(self.loss_config, node_features=node_features,
                                      dimension_profile=dims.profile).to(self.device)
        self.low_critic = FreshGCNCritic(self.original_global_state_dim, self.hidden_dim,
                                       node_features=node_features, dimension_profile=dims.profile).to(self.device)
        self.auxiliary_loss = XorSGCNLoss(self.loss_config)
        self.low_optimizer = torch.optim.Adam(self.low_actor.parameters(), lr=low_actor_lr)
        self.low_critic_optimizer = torch.optim.Adam(self.low_critic.parameters(), lr=low_critic_lr)
        self.ppo_actor_parameters = list(self.low_actor.parameters())
        self.ppo_critic_parameters = list(self.low_critic.parameters())
        self.deterministic_low_actions = False

    def train(self):
        self.low_actor.train()
        self.low_critic.train()

    def eval(self):
        self.low_actor.eval()
        self.low_critic.eval()

    def _tensor(self, value, dtype=torch.float32):
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    @torch.no_grad()
    def select_low_actions_batch(self, observations):
        if not observations:
            return []
        states = self._tensor(np.stack([o['low_self_state'] for o in observations]))
        candidates = self._tensor(np.stack([o['low_candidates'] for o in observations]))
        masks = self._tensor(np.stack([o['low_candidate_mask'] for o in observations]), torch.bool)
        distribution = self.low_actor.distribution(states, candidates, masks)
        actions = distribution.probs.argmax(-1) if self.deterministic_low_actions else distribution.sample()
        log_probs = distribution.log_prob(actions)
        return [{'low_action': int(action), 'low_log_prob': float(log_prob)}
                for action, log_prob in zip(actions.cpu().numpy(), log_probs.cpu().numpy())]

    def low_values(self, global_states, self_states, candidates, masks):
        return self.low_critic(global_states.to(self.device), self_states.to(self.device),
                               candidates.to(self.device), masks.to(self.device))

    @torch.no_grad()
    def get_low_values_batch(self, global_states, self_states, candidates, masks):
        return self.low_values(self._tensor(global_states), self._tensor(self_states),
            self._tensor(candidates), self._tensor(masks, torch.bool)).cpu().numpy()

    def evaluate_low(self, self_states, candidates, masks, actions):
        distribution = self.low_actor.distribution(self_states.to(self.device),
            candidates.to(self.device), masks.to(self.device))
        return distribution.log_prob(actions.to(self.device)), distribution.entropy()

    def prepare_low_auxiliary_batch(self, data, indices):
        if self.loss_config.rank_weight:
            raise ValueError('Lrank is disabled until reliable rank labels are provided')
        for key in self.LOW_AUXILIARY_FIELDS:
            if key not in data:
                raise ValueError(f'Missing auxiliary rollout field: {key}')
        return {'success_normalizer': float(data['success_mask'][indices].sum().item())}

    def evaluate_low_with_auxiliary(self, self_states, candidates, masks, actions, auxiliary_batch, normalizers):
        parts = self.low_actor.components(self_states, candidates)
        distribution = self.low_actor.distribution_from_logits(parts['logits'], masks)
        if not masks.gather(1, actions[:, None]).all():
            raise ValueError('PPO actions must be legal')
        selected = parts['success_logits'].gather(1, actions[:, None]).squeeze(1)
        auxiliary, metrics = self.auxiliary_loss(selected, auxiliary_batch['success_targets'],
            auxiliary_batch['success_mask'], parts['distances'], legal_mask=masks, **normalizers)
        return distribution.log_prob(actions), distribution.entropy(), auxiliary, metrics

    def save(self, path, metadata=None):
        torch.save({
            'architecture': self.ARCHITECTURE, 'checkpoint_version': self.CHECKPOINT_VERSION,
            'aggregation_config': self.aggregation_config, 'feature_schema': self.feature_schema,
            'dimension_profile': self.dimension_profile,
            'loss_config': asdict(self.loss_config), 'candidate_slots': TOP_K_MCS_CANDIDATES,
            **{key: getattr(self, key) for key in ('original_global_state_dim', 'hidden_dim',
                'graph_input_dim', 'graph_hidden_dim', 'graph_output_dim', 'graph_layers',
                'task_dim', 'low_self_dim', 'low_candidate_dim', 'recharge_threshold_kwh', 'battery_capacity_kwh')},
            'low_actor': self.low_actor.state_dict(), 'low_critic': self.low_critic.state_dict(),
            'low_optimizer': self.low_optimizer.state_dict(),
            'low_critic_optimizer': self.low_critic_optimizer.state_dict(), 'metadata': metadata or {},
        }, Path(path))

    @classmethod
    def dimensions_from_checkpoint(cls, saved):
        dims = next((d for d in DIMENSION_PROFILES.values()
                     if saved.get('architecture') == d.architecture), None)
        if dims is None or saved.get('checkpoint_version') != dims.checkpoint_version:
            raise ValueError('Expected new GCN metric-success checkpoint, not legacy GCN or XORSGCN')
        if saved.get('dimension_profile', dims.profile) != dims.profile:
            raise ValueError('GCN dimension profile/architecture mismatch')
        return dims

    @classmethod
    def _validate_checkpoint(cls, saved):
        dims = cls.dimensions_from_checkpoint(saved)
        version = checkpoint_feature_version(saved)
        if saved.get('aggregation_config') != dims.aggregation_config:
            raise ValueError('GCN aggregation/feature schema mismatch')
        expected = {'graph_input_dim': dims.input_dim, 'graph_hidden_dim': dims.hidden_dim,
            'graph_output_dim': dims.output_dim, 'graph_layers': 2, 'task_dim': dims.task_dim,
            'low_self_dim': feature_spec(version)[1].policy_self_dim,
            'low_candidate_dim': V15_CANDIDATE_DIM, 'candidate_slots': TOP_K_MCS_CANDIDATES}
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError('GCN dimension/candidate capacity mismatch')
        XorLossConfig(**saved['loss_config'])

    def _restore(self, saved, load_optimizers):
        self._validate_checkpoint(saved)
        if saved['feature_schema'] != self.feature_schema:
            raise ValueError('Cannot resume across raw node feature versions; start a new experiment')
        if self.dimensions_from_checkpoint(saved).profile != self.dimension_profile:
            raise ValueError('Cannot resume across GCN dimension profiles; start a new experiment')
        if saved['loss_config'] != asdict(self.loss_config):
            raise ValueError('Resume auxiliary/decoder configuration mismatch')
        for key in ('original_global_state_dim', 'hidden_dim', 'recharge_threshold_kwh', 'battery_capacity_kwh'):
            if saved[key] != getattr(self, key):
                raise ValueError(f'Resume architecture/policy mismatch: {key}')
        self.low_actor.load_state_dict(saved['low_actor'])
        self.low_critic.load_state_dict(saved['low_critic'])
        if load_optimizers:
            self.low_optimizer.load_state_dict(saved['low_optimizer'])
            self.low_critic_optimizer.load_state_dict(saved['low_critic_optimizer'])
        return saved.get('metadata', {})

    def load(self, path, load_optimizers=False):
        return self._restore(torch.load(Path(path), map_location=self.device, weights_only=False), load_optimizers)

    @classmethod
    def from_checkpoint(cls, path, device='cpu', load_optimizers=False):
        saved = torch.load(Path(path), map_location='cpu', weights_only=False)
        cls._validate_checkpoint(saved)
        agent = cls(saved['original_global_state_dim'], hidden_dim=saved['hidden_dim'],
            recharge_threshold_kwh=saved['recharge_threshold_kwh'], battery_capacity_kwh=saved['battery_capacity_kwh'],
            loss_config=XorLossConfig(**saved['loss_config']), device=device,
            node_features=checkpoint_feature_version(saved),
            dimension_profile=cls.dimensions_from_checkpoint(saved).profile)
        return agent, agent._restore(saved, load_optimizers)

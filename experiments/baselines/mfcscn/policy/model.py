"""Frozen forecast + primitive MLP, with unchanged 32-D distance/value heads."""
from .. import bootstrap
import torch
from torch import nn
from global_signed_graph_v15 import _mlp
from lo_model import Agent as SharedAgent
from experiments.baselines.nodeonly.model import Actor as NodeActor, Critic as NodeCritic
from .observation import SELF_DIM, EV_DIM, CANDIDATE_DIM, SCHEMA


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mcs_encoder = _mlp(SELF_DIM, 32)
        self.ev_encoder = _mlp(EV_DIM, 32)

    def forward(self, states, candidates):
        if states.ndim != 2 or states.shape[-1] != SELF_DIM:
            raise ValueError('Expected fourteen own attributes and five regional forecasts')
        if candidates.ndim != 3 or candidates.shape[-1] != CANDIDATE_DIM:
            raise ValueError('Expected nine candidate attributes and three relations')
        relation = candidates[..., 9:12]
        targets = self.ev_encoder(candidates[..., :9]) * (1 - relation[..., :1])
        return self.mcs_encoder(states), targets, relation


class Actor(NodeActor):
    def __init__(self):
        super().__init__()
        self.node_encoder = Encoder()


class Critic(NodeCritic):
    def __init__(self):
        super().__init__()
        self.node_encoder = Encoder()


class Agent(SharedAgent):
    VERSION = 'mfcscn_forecast_quasi_mappo_local_outcome_v2'

    def __init__(self, model='mfcscn', device='cpu', actor_lr=3e-4, critic_lr=5e-4, forecaster=None):
        if model != 'mfcscn':
            raise ValueError('Wrong forecast baseline model')
        self.model, self.device = model, torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.actor, self.critic = Actor().to(self.device), Critic().to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.forecaster = forecaster

    def save(self, path, metadata):
        torch.save(dict(version=self.VERSION, model=self.model, raw_features=SCHEMA,
            actor=self.actor.state_dict(), critic=self.critic.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(), critic_optimizer=self.critic_optimizer.state_dict(),
            metadata=metadata), path)

    @classmethod
    def load(cls, path, device='cpu', *, optimizers=False, forecaster=None):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['version'] != cls.VERSION or saved['raw_features'] != SCHEMA:
            raise ValueError('Wrong forecast MAPPO checkpoint/schema')
        cfg = saved['metadata']['config']
        result = cls(saved['model'], device, cfg['actor_lr'], cfg['critic_lr'], forecaster)
        result.actor.load_state_dict(saved['actor']); result.critic.load_state_dict(saved['critic'])
        if optimizers:
            result.actor_optimizer.load_state_dict(saved['actor_optimizer'])
            result.critic_optimizer.load_state_dict(saved['critic_optimizer'])
        return result, saved['metadata']

"""Independent 32-D preaggregation node MLPs and current distance task heads."""
from . import bootstrap
import torch
from torch import nn
from torch.nn import functional as F
from config import NUM_MCS, NUM_EV
from global_signed_graph_v15 import _mlp
from lo_model import Agent as SharedAgent
from .observation import MCS_DIM, EV_DIM, SELF_DIM, SCHEMA


class NodeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mcs_encoder = _mlp(MCS_DIM, 32)
        self.ev_encoder = _mlp(EV_DIM, 32)

    def forward(self, states, candidates):
        if states.ndim != 2 or states.shape[1] != SELF_DIM:
            raise ValueError('Wrong NodeOnly state width')
        b = states.shape[0]
        own_index = states[:, 0].long()
        raw_mcs = states[:, 1:1 + NUM_MCS * MCS_DIM].reshape(b, NUM_MCS, MCS_DIM)
        raw_ev = states[:, 1 + NUM_MCS * MCS_DIM:].reshape(b, NUM_EV, EV_DIM)
        ev_index = candidates[..., 6].long()
        rows = torch.arange(b, device=states.device)
        own = self.mcs_encoder(raw_mcs[rows, own_index])
        raw_targets = raw_ev[rows[:, None], ev_index.clamp(0, NUM_EV - 1)]
        targets = self.ev_encoder(raw_targets) * (ev_index >= 0)[..., None]
        return own, targets, candidates[..., 7:10]


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_encoder = NodeEncoder()
        self.mcs_projection = nn.Linear(33, 32)
        self.ev_projection = nn.Linear(32, 32)
        self.relation_bias = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
        self.stay_cost = nn.Linear(33, 1)
        nn.init.zeros_(self.stay_cost.weight); nn.init.zeros_(self.stay_cost.bias)

    def forward(self, states, candidates, context):
        own, targets, relation = self.node_encoder(states, candidates)
        own = torch.cat((own, context[:, :1]), -1)
        q = F.normalize(self.mcs_projection(own), dim=-1)
        k = F.normalize(self.ev_projection(targets), dim=-1)
        distances = (q[:, None] - k).square().sum(-1)
        distances = torch.where(relation[..., 0] > .5, 4 * self.stay_cost(own).sigmoid(), distances)
        return -distances / .5 + self.relation_bias(relation).squeeze(-1), None


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_encoder = NodeEncoder()
        self.relation_encoder = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.candidate_encoder = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.value_head = nn.Sequential(nn.Linear(185, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, states, candidates, masks, global_state, context):
        own, targets, relation = self.node_encoder(states, candidates)
        h = self.candidate_encoder(torch.cat((own[:, None].expand_as(targets), targets,
                                              self.relation_encoder(relation)), -1))
        mean = (h * masks[..., None]).sum(1) / masks.sum(1, keepdim=True)
        maximum = h.masked_fill(~masks[..., None], torch.finfo(h.dtype).min).max(1).values
        return self.value_head(torch.cat((global_state, context, own, mean, maximum), -1)).squeeze(-1)


class Agent(SharedAgent):
    VERSION = 'baseline_nodeonly_ppo_local_outcome_v1'

    def __init__(self, model='nodeonly', device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        if model != 'nodeonly':
            raise ValueError('Wrong baseline model')
        self.model, self.device = model, torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.actor, self.critic = Actor().to(self.device), Critic().to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

    def save(self, path, metadata):
        torch.save(dict(version=self.VERSION, model=self.model, raw_features=SCHEMA,
            actor=self.actor.state_dict(), critic=self.critic.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(), critic_optimizer=self.critic_optimizer.state_dict(),
            metadata=metadata), path)

    @classmethod
    def load(cls, path, device='cpu', *, optimizers=False):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload['version'] != cls.VERSION or payload['raw_features'] != SCHEMA:
            raise ValueError('Wrong checkpoint version/features')
        cfg = payload['metadata']['config']
        result = cls(payload['model'], device, cfg['actor_lr'], cfg['critic_lr'])
        result.actor.load_state_dict(payload['actor']); result.critic.load_state_dict(payload['critic'])
        if optimizers:
            result.actor_optimizer.load_state_dict(payload['actor_optimizer'])
            result.critic_optimizer.load_state_dict(payload['critic_optimizer'])
        return result, payload['metadata']

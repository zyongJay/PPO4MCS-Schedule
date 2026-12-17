"""Unchanged task heads with independent XOR-Attention Actor/Critic encoders."""
import xa_bootstrap
import torch
from torch import nn
from lo_model import Actor as SharedActor, Critic as SharedCritic, Agent as SharedAgent
from xa_encoder import XorAttentionEncoder


class Actor(SharedActor):
    def __init__(self):
        nn.Module.__init__(self)
        self.graph_encoder = XorAttentionEncoder()
        self.mcs_projection = nn.Linear(65, 32)
        self.ev_projection = nn.Linear(64, 32)
        self.relation_bias = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
        self.stay_cost = nn.Linear(65, 1)
        nn.init.zeros_(self.stay_cost.weight); nn.init.zeros_(self.stay_cost.bias)
        self.success_bias = nn.Parameter(torch.tensor(4.))


class Critic(SharedCritic):
    def __init__(self):
        nn.Module.__init__(self)
        self.graph_encoder = XorAttentionEncoder()
        self.relation_encoder = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.candidate_encoder = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.value_head = nn.Sequential(nn.Linear(217, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))


class Agent(SharedAgent):
    VERSION = 'xor_attention_v1'

    def __init__(self, model='xor_attention', device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        if model != 'xor_attention':
            raise ValueError('Expected model=xor_attention')
        self.model, self.device = model, torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.actor, self.critic = Actor().to(self.device), Critic().to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

"""Replace both graph encoders; inherit unchanged MAPPO forward/decision logic."""
from . import bootstrap
import numpy as np
import torch
from torch import nn
from experiments.baselines.gat_d3qn.model import Encoder
from lo_model import Actor as SharedActor, Critic as SharedCritic, Agent as SharedAgent
from .observation import SCHEMA


class Actor(SharedActor):
    # SharedActor.forward is inherited verbatim: distance score, relation bias, Stay.
    def __init__(self, model='gat_mappo'):
        nn.Module.__init__(self)
        self.graph_encoder = Encoder()
        self.mcs_projection = nn.Linear(65,32)
        self.ev_projection = nn.Linear(64,32)
        self.relation_bias = nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,1))
        self.stay_cost = nn.Linear(65,1)
        nn.init.zeros_(self.stay_cost.weight);nn.init.zeros_(self.stay_cost.bias)
        self.success_bias = nn.Parameter(torch.tensor(4.))


class Critic(SharedCritic):
    # SharedCritic.forward is inherited verbatim, including masked mean/max pooling.
    def __init__(self, model='gat_mappo'):
        nn.Module.__init__(self)
        self.graph_encoder = Encoder()
        self.relation_encoder = nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.candidate_encoder = nn.Sequential(nn.Linear(192,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.value_head = nn.Sequential(nn.Linear(217,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1))


class Agent(SharedAgent):
    VERSION = 'gat_mappo_noprior_local_outcome_ppo_only_v1'

    def __init__(self, model='gat_mappo',device='cpu',actor_lr=3e-4,critic_lr=5e-4):
        if model!='gat_mappo':
            raise ValueError('This directory only implements GAT-MAPPO')
        self.model,self.device=model,torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.actor,self.critic=Actor().to(self.device),Critic().to(self.device)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=actor_lr)
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=critic_lr)

    # distribution() and decide() inherited unchanged from local-outcome MAPPO.
    def save(self,path,metadata):
        torch.save(dict(version=self.VERSION,model=self.model,raw_features=SCHEMA,
            actor=self.actor.state_dict(),critic=self.critic.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),critic_optimizer=self.critic_optimizer.state_dict(),
            metadata=metadata),path)

    @classmethod
    def load(cls,path,device='cpu',*,optimizers=False):
        payload=torch.load(path,map_location='cpu',weights_only=False)
        if payload['version']!=cls.VERSION or payload['raw_features']!=SCHEMA or payload['model']!='gat_mappo':
            raise ValueError('Wrong GAT-MAPPO checkpoint/schema')
        cfg=payload['metadata']['config']
        result=cls(device=device,actor_lr=cfg['actor_lr'],critic_lr=cfg['critic_lr'])
        result.actor.load_state_dict(payload['actor']);result.critic.load_state_dict(payload['critic'])
        if optimizers:
            result.actor_optimizer.load_state_dict(payload['actor_optimizer'])
            result.critic_optimizer.load_state_dict(payload['critic_optimizer'])
        return result,payload['metadata']

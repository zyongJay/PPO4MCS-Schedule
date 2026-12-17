"""Independent product-route identity; same observations and Actor/Critic heads."""
import importlib
from pathlib import Path
import sys
from unittest.mock import patch
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
for directory in (ROOT, BASE):
    sys.path.insert(0, str(directory))
control = importlib.import_module('experiments.xor-attention.withprior_ppo_only.runtime')
from .encoder import ProductAttentionEncoder
import xa_model

OUTPUT = BASE / 'results/sgcn_product_ppo_only'
MODEL = 'sgcn_product_attention'
VERSION = 'sgcn_product_attention_withprior_ppo_only_v1'
ROUTING = 'sgcn_sign_product'
SCHEMA, FEATURE_MASK, FEATURE_MODE = control.SCHEMA, control.FEATURE_MASK, control.FEATURE_MODE
ObservationBuilder, SnapshotBuilder = control.ObservationBuilder, control.SnapshotBuilder
require_enabled_counts = control.require_enabled_counts


class Actor(xa_model.Actor):
    def __init__(self):
        with patch.object(xa_model, 'XorAttentionEncoder', ProductAttentionEncoder):
            super().__init__()


class Critic(xa_model.Critic):
    def __init__(self):
        with patch.object(xa_model, 'XorAttentionEncoder', ProductAttentionEncoder):
            super().__init__()


class Agent(xa_model.Agent):
    VERSION = VERSION

    def __init__(self, model=MODEL, device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        if model != MODEL:
            raise ValueError('Require sgcn_product_attention')
        require_enabled_counts()
        self.model, self.device = model, torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.actor, self.critic = Actor().to(self.device), Critic().to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

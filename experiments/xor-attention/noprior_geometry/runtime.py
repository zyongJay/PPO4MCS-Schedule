"""Zero-count XOR-Attention with the existing signed-edge geometry interface."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import torch

masked = importlib.import_module('experiments.xor-attention.noprior_utility.runtime')
import xa_model

HERE = Path(__file__).resolve().parent
BASE, ROOT = masked.BASE, masked.ROOT
GEOMETRY = ROOT / 'experiments/xorsgcn_edge_geometry_v1'
sys.path.insert(0, str(GEOMETRY))
import eg_bootstrap
from eg_model import Actor as GeometryActor

OUTPUT = BASE / 'results/noprior_geometry'
VERSION = 'xor_attention_noprior_signed_edge_geometry_v1'
FEATURE_MASK, SCHEMA = masked.FEATURE_MASK, masked.SCHEMA
activated, mask_states = masked.activated, masked.mask_states
SnapshotBuilder, ObservationBuilder = masked.SnapshotBuilder, masked.ObservationBuilder
REFERENCE = GEOMETRY / 'results/noprior/config.json'
REFERENCE_CONFIG = json.loads(REFERENCE.read_text())
REFERENCE_SHA256 = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()


class Actor(xa_model.Actor):
    # Same score computation, plus optional final embeddings from that same pass.
    forward = GeometryActor.forward


class Agent(masked.Agent):
    VERSION = VERSION

    def __init__(self, model='xor_attention', device='cpu', actor_lr=3e-4, critic_lr=5e-4):
        if model != 'xor_attention':
            raise ValueError('Require model=xor_attention')
        self.model, self.device = model, torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.actor = Actor().to(self.device)
        self.critic = xa_model.Critic().to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

"""Shared epsilon-greedy online Q, frozen target Q, no policy/critic/auxiliary loss."""
from copy import deepcopy
from . import bootstrap
import numpy as np
import torch
from .model import QNetwork
from .observation import SCHEMA
from experiments.baselines.gat_d3qn.agent import Agent as SharedAgent


class Agent(SharedAgent):
    VERSION = 'gat_d3qn_original'

    def __init__(self, device='cpu', learning_rate=1e-3, epsilon_start=1., epsilon_end=.05, epsilon_steps=50000):
        self.device = torch.device(device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.online = QNetwork().to(self.device)
        self.target = deepcopy(self.online).to(self.device).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.epsilon_start, self.epsilon_end, self.epsilon_steps = epsilon_start, epsilon_end, epsilon_steps
        self.environment_steps = 0
        self.gradient_steps = 0

    # epsilon, choose and decide are inherited unchanged from GAT-D3QN.

    def save(self, path, metadata, replay=None):
        torch.save(dict(version=self.VERSION, schema=SCHEMA, online=self.online.state_dict(),
            target=self.target.state_dict(), optimizer=self.optimizer.state_dict(),
            environment_steps=self.environment_steps, gradient_steps=self.gradient_steps,
            metadata=metadata, replay=replay), path)

    @classmethod
    def load(cls, path, device='cpu', *, training=False):
        data = torch.load(path, map_location='cpu', weights_only=False)
        if data['version'] != cls.VERSION or data['schema'] != SCHEMA:
            raise ValueError('Wrong GAT-D3QN checkpoint/schema')
        cfg = data['metadata']['config']
        result = cls(device, cfg['learning_rate'], cfg['epsilon_start'], cfg['epsilon_end'], cfg['epsilon_steps'])
        result.online.load_state_dict(data['online']); result.target.load_state_dict(data['target'])
        result.environment_steps, result.gradient_steps = data['environment_steps'], data['gradient_steps']
        if training:
            if data['replay'] is None:
                raise ValueError('Exact resume requires the latest checkpoint with replay state')
            result.optimizer.load_state_dict(data['optimizer'])
        return result, data['metadata'], data['replay'] if training else None

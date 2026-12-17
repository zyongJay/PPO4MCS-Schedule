"""Online-Q-only fixed-scene inference, through the reward-free physical runner."""
from . import bootstrap
import torch
from .environment import InferenceEngine
from .agent import Agent
from .model import QNetwork
from .observation import ObservationBuilder, SCHEMA


class InferenceAgent:
    def __init__(self, online, device):
        self.online, self.device = online, torch.device(device)

    @classmethod
    def load(cls, path, device):
        data = torch.load(path, map_location='cpu', weights_only=False)
        if data['version'] != Agent.VERSION or data['schema'] != SCHEMA:
            raise ValueError('Wrong GAT-D3QN checkpoint/schema')
        online = QNetwork().to(device)
        online.load_state_dict(data['online']); online.eval()
        return cls(online, device), data['metadata']

    def choose(self, observations, remaining_time):
        return Agent.choose(self, observations, remaining_time, greedy=True)[0]

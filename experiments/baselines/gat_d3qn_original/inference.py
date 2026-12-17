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
        if data['version']=='gat_d3qn_paper_observation_makespan_td_only_v1':
            from .legacy_agent_v1 import Agent as LegacyAgent, SCHEMA as LEGACY_SCHEMA
            from .legacy_model_v1 import QNetwork as LegacyNetwork
            if data['schema']!=LEGACY_SCHEMA:
                raise ValueError('Wrong historical v1 schema')
            online=LegacyNetwork().to(device)
            online.load_state_dict(data['online']);online.eval()
            return LegacyInferenceAgent(online,device),data['metadata']
        if data['version'] != Agent.VERSION or data['schema'] != SCHEMA:
            raise ValueError('Wrong GAT-D3QN checkpoint/schema')
        online = QNetwork().to(device)
        online.load_state_dict(data['online']); online.eval()
        return cls(online, device), data['metadata']

    def choose(self, observations, remaining_time):
        return Agent.choose(self, observations, remaining_time, greedy=True)[0]


class LegacyInferenceAgent(InferenceAgent):
    """Read historical global-Q weights separately from the current local-Q model."""
    def choose(self,observations,remaining_time):
        from .legacy_agent_v1 import Agent as LegacyAgent
        return LegacyAgent.choose(self,observations,remaining_time,greedy=True)[0]

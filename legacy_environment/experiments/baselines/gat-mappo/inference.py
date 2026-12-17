"""Actor-only inference using the same graph and reward-free physical engine."""
from . import bootstrap
import torch
from experiments.baselines.nodeonly.inference import InferenceAgent as SharedInferenceAgent
from experiments.baselines.gat_d3qn.inference import InferenceEngine
from .model import Actor,Agent
from .observation import SCHEMA


class InferenceAgent(SharedInferenceAgent):
    @classmethod
    def load(cls,path,device):
        payload=torch.load(path,map_location='cpu',weights_only=False)
        if payload['version']!=Agent.VERSION or payload['raw_features']!=SCHEMA or payload['model']!='gat_mappo':
            raise ValueError('Wrong GAT-MAPPO checkpoint/schema')
        actor=Actor().to(device)
        actor.load_state_dict(payload['actor']);actor.eval()
        return cls(actor,device),payload['metadata']

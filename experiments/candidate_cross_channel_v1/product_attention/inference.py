"""Product checkpoint boundary; unchanged full-context actor-only inference."""
import torch

from ..inference import InferenceAgent as CrossChannelPolicy, InferenceEngine, current_context
from . import runtime


class InferenceAgent(CrossChannelPolicy):
    @classmethod
    def load(cls, path, device='cpu'):
        runtime.require_enabled_counts()
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if (payload['version'] != runtime.VERSION or payload['model'] != runtime.MODEL
                or payload['raw_features'] != runtime.SCHEMA):
            raise ValueError('Wrong cross-channel product checkpoint/version/features')
        runtime.require_config(payload['metadata']['config'])
        actor = runtime.Actor().to(device)
        actor.load_state_dict(payload['actor'], strict=True)
        actor.requires_grad_(False)
        actor.eval()
        return cls(actor, device), payload['metadata']

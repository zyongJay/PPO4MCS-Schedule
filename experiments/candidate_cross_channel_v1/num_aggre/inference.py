"""Reward-free inference reconstructs depth from the checkpoint config."""
from experiments.candidate_cross_channel_v1.inference import (
    InferenceAgent as NativePolicy, InferenceEngine, current_context,
)
from . import runtime


class InferenceAgent(NativePolicy):
    @classmethod
    def load(cls, path, device='cpu'):
        runtime.require_enabled_counts()
        payload = runtime.read_checkpoint(path)
        actor = runtime.Actor(num_aggre=payload['metadata']['config']['num_aggre']).to(device)
        actor.load_state_dict(payload['actor'], strict=True)
        actor.requires_grad_(False)
        actor.eval()
        return cls(actor, device), payload['metadata']

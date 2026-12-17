"""Reward-free inference with ALL five Actor context fields matching training."""
import numpy as np
import torch
from .runtime import Actor, Agent, MODEL, SCHEMA, require_enabled_counts, ObservationBuilder
from experiments.baselines.nodeonly.inference import InferenceAgent as SharedPolicy
from experiments.baselines.nodeonly.inference import InferenceEngine as SharedEngine
from lo_env import episode_business_metrics


def current_context(world, horizon, step):
    current = episode_business_metrics(world)
    n = len(world.EVs)
    return np.asarray([(horizon - step) / horizon, current['success_count'] / n,
        current['failure_count'] / n, current['total_ev_charging_net_profit'] / 8000,
        sum(e.need_charge and not e.is_charged and not e.fail_charge for e in world.EVs) / n], np.float32)


class InferenceAgent(SharedPolicy):
    @classmethod
    def load(cls, path, device='cpu'):
        require_enabled_counts()
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['version'] != Agent.VERSION or saved['model'] != MODEL or saved['raw_features'] != SCHEMA:
            raise ValueError('Wrong candidate supply-demand checkpoint')
        cfg = saved['metadata']['config']
        if (cfg['readout_version'] != 'candidate_supply_demand_v1' or cfg['raw_feature_mask'] != 'none'
                or cfg['auxiliary_objective'] != 'none' or cfg['success_coef'] != 0 or cfg['edge_coef'] != 0):
            raise ValueError('Wrong candidate supply-demand configuration')
        actor = Actor().to(device)
        actor.load_state_dict(saved['actor'], strict=True)
        actor.requires_grad_(False); actor.eval()
        return cls(actor, device), saved['metadata']

    @torch.no_grad()
    def choose_with_context(self, observations, context):
        if not observations:
            return []
        tensor = lambda xs, dtype=torch.float32: torch.as_tensor(np.asarray(xs), device=self.device, dtype=dtype)
        states = tensor([o['low_self_state'] for o in observations])
        candidates = tensor([o['low_candidates'] for o in observations])
        masks = tensor([o['low_candidate_mask'] for o in observations], torch.bool)
        contexts = tensor(np.broadcast_to(context, (len(observations), 5)).copy())
        logits, _ = self.actor(states, candidates, contexts)
        if not masks.any(-1).all():
            raise ValueError('No legal inference action')
        return logits.masked_fill(~masks, torch.finfo(logits.dtype).min).argmax(-1).cpu().tolist()

    def choose(self, observations, remaining_time):
        raise RuntimeError('Use InferenceEngine or choose_with_context; all five context fields are required')


class InferenceEngine(SharedEngine):
    def __init__(self, seed, horizon=200):
        require_enabled_counts()
        super().__init__(seed, horizon)
        self.world.obs_builder = ObservationBuilder(self.world)

    def prepare(self, agent):
        context = current_context(self.world, self.horizon, self.step)

        class Policy:
            def choose(_, observations, remaining_time):
                if not np.isclose(context[0], remaining_time):
                    raise ValueError('Inference horizon/context mismatch')
                return agent.choose_with_context(observations, context)

        return super().prepare(Policy())

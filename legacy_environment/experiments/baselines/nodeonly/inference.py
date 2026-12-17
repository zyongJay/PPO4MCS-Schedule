"""Actor-only inference through the reward-free physical baseline engine."""
from . import bootstrap
import numpy as np
import torch
from core import EV, MCS
from lo_env import high_mode
from serve_history_v15 import FixedHighPhase
from observation import MCS_STAY_CANDIDATE_ID
from experiments.baselines.common.environment import RuleEngine, Prepared
from .model import Actor
from .observation import NodeObservationBuilder, SCHEMA


class InferenceAgent:
    def __init__(self, actor, device):
        self.actor, self.device = actor, torch.device(device)

    @classmethod
    def load(cls, path, device):
        from .model import Agent
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload['version'] != Agent.VERSION or payload['raw_features'] != SCHEMA:
            raise ValueError('Wrong NodeOnly checkpoint')
        actor = Actor().to(device)
        actor.load_state_dict(payload['actor']); actor.eval()
        return cls(actor, device), payload['metadata']

    @torch.no_grad()
    def choose(self, observations, remaining_time):
        if not observations:
            return []
        tensor = lambda xs, dtype=torch.float32: torch.as_tensor(np.asarray(xs), device=self.device, dtype=dtype)
        states = tensor([o['low_self_state'] for o in observations])
        candidates = tensor([o['low_candidates'] for o in observations])
        masks = tensor([o['low_candidate_mask'] for o in observations], torch.bool)
        context = torch.zeros((len(observations), 5), device=self.device)
        context[:, 0] = remaining_time
        logits, _ = self.actor(states, candidates, context)
        if not masks.any(-1).all():
            raise ValueError('No legal inference action')
        return logits.masked_fill(~masks, torch.finfo(logits.dtype).min).argmax(-1).cpu().tolist()


class InferenceEngine(RuleEngine):
    def __init__(self, seed, horizon):
        super().__init__(seed, horizon)
        self.world.obs_builder = NodeObservationBuilder(self.world)

    def prepare(self, agent):
        world, builder = self.world, self.world.obs_builder
        actors = list(world.agents)
        mcss = [m for m in actors if isinstance(m, MCS)]
        for m in mcss:
            if m.id not in self.phases:
                self.phases[m.id] = FixedHighPhase(self.next_phase, high_mode(m, builder.high_context(m)))
                self.next_phase += 1
        builder.set_decision_context(self.phases)
        serving = [m for m in mcss if self.phases[m.id].mode == 'Serve']
        observations = [builder.obs_mcs(m) for m in serving]
        choices = agent.choose(observations, (self.horizon - self.step) / self.horizon)
        lookup = {m.id: (o, a) for m, o, a in zip(serving, observations, choices)}
        requests = [m for m in mcss if self.phases[m.id].mode == 'Recharge']
        matched = {r['mcs_id'] for r in self.recharge_matcher.match_all(requests, world.FCSs) if r.get('success')}
        for mid in matched:
            self.phases[mid].recharge_matched = True
        evs = {e.id: e for e in world.EVs}
        actions = []
        for actor in actors:
            if isinstance(actor, EV):
                point = actor.track[actor.track_index + 1] if actor.track_index + 1 < len(actor.track) else actor.pos
                actions.append(dict(target_pos=[float(x) for x in point])); continue
            phase = self.phases[actor.id]
            common = dict(high_action_mask=builder.high_context(actor)['high_action_mask'].tolist(), high_option_id=phase.option_id)
            if phase.mode == 'Recharge':
                actions.append(dict(**common, mode='Recharge' if actor.id in matched else 'Wait',
                    requested_mode='Recharge', recharge_matched=actor.id in matched,
                    target_pos=list(actor.current_target_pos if actor.id in matched else actor.pos)))
                continue
            obs, choice = lookup[actor.id]
            candidate = int(obs['candidate_ids'][choice]); stay = candidate == MCS_STAY_CANDIDATE_ID
            has_candidate = bool(obs['quasi_candidate_count'])
            phase.no_candidate_replans = 0 if has_candidate else phase.no_candidate_replans + 1
            actions.append(dict(**common, mode='Serve', requested_mode='Serve', recharge_matched=False,
                target_pos=list(actor.pos if stay else evs[candidate].pos), serve_option_id=phase.option_id,
                low_candidate_id=candidate, low_stay_selected=stay,
                low_forced_stay=stay and not has_candidate, has_quasi_candidate=has_candidate))
        return Prepared(actions)

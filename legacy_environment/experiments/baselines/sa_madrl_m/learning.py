"""Finalize all local credit before ordered, one-update-per-physical-slot TD."""
from collections import defaultdict
from dataclasses import dataclass
import time
from . import bootstrap
import numpy as np
import torch
from .model import masked_max


@dataclass
class Observation:
    features: np.ndarray
    mask: np.ndarray


class Episode:
    def __init__(self):
        self.rows = []
        self.settled = False

    def add(self, prepared, step):
        if self.settled:
            raise RuntimeError('Episode is already settled')
        for obs, action, slot, mcs in zip(prepared.observations, prepared.selected,
                                         prepared.action_indices, prepared.mcs_ids):
            command = prepared.actions[slot]
            if not obs['low_candidate_mask'][action]:
                raise ValueError('Illegal stored action')
            self.rows.append(dict(observation=Observation(obs['mf_features'].copy(), obs['low_candidate_mask'].copy()),
                action=int(action), step=int(step), mcs_id=int(mcs),
                decision_id=int(command['low_decision_id']), serve_id=int(command['serve_option_id'])))

    def finish(self, credits, closed, horizon, gamma):
        if self.settled:
            raise RuntimeError('Duplicate episode settlement')
        by_id = {r['decision_id']: r for r in self.rows}
        if len(by_id) != len(self.rows):
            raise RuntimeError('Duplicate decision')
        for row in self.rows:
            row['reward'] = row['undiscounted_reward'] = 0.
        seen = set()
        for event in credits:
            row = by_id.get(event['decision_id'])
            if row is None or event['step'] < row['step'] or event['event_id'] in seen:
                raise RuntimeError('Unknown owner, negative delay or duplicate credit')
            seen.add(event['event_id'])
            row['reward'] += gamma ** (event['step'] - row['step']) * event['reward']
            row['undiscounted_reward'] += event['reward']
        groups = defaultdict(list)
        for row in self.rows:
            groups[row['mcs_id'], row['serve_id']].append(row)
        for group in groups.values():
            for index, row in enumerate(group):
                following = group[index + 1] if index + 1 < len(group) else None
                end = following['step'] if following else closed.get(row['serve_id'], horizon)
                duration = end - row['step']
                if duration <= 0:
                    raise RuntimeError('Nonpositive transition duration')
                row.update(duration=duration, discount=gamma ** duration,
                    next_observation=following['observation'] if following else None,
                    terminal=following is None)
        self.settled = True


def tensors(observations, device):
    return (torch.as_tensor(np.stack([o.features for o in observations]), device=device),
            torch.as_tensor(np.stack([o.mask for o in observations]), device=device))


def learn_episode(agent, episode, horizon, cfg):
    if not episode.settled:
        raise RuntimeError('Cannot learn incomplete local credit')
    started = time.perf_counter()
    groups = defaultdict(list)
    for row in episode.rows:
        if not 0 <= row['step'] < horizon:
            raise ValueError('Transition outside physical episode')
        groups[row['step']].append(row)
    losses, norms, bootstraps = [], [], 0
    agent.online.train()
    for step in range(horizon):
        rows = groups[step]
        if rows:
            features, masks = tensors([r['observation'] for r in rows], agent.device)
            actions = torch.as_tensor([r['action'] for r in rows], device=agent.device)
            if not masks.gather(1, actions[:, None]).all():
                raise ValueError('Illegal training action')
            prediction = agent.online(features).gather(1, actions[:, None]).squeeze(1)
            target = torch.as_tensor([r['reward'] for r in rows], device=agent.device, dtype=torch.float32)
            live = [i for i, r in enumerate(rows) if not r['terminal']]
            with torch.no_grad():
                if live:
                    nf, nm = tensors([rows[i]['next_observation'] for i in live], agent.device)
                    discount = torch.as_tensor([rows[i]['discount'] for i in live], device=agent.device)
                    target[live] += discount * masked_max(agent.target(nf), nm)
            loss = (prediction - target).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite settled TD loss')
            agent.optimizer.zero_grad(set_to_none=True); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(agent.online.parameters(),
                cfg.max_grad_norm if cfg.max_grad_norm > 0 else float('inf'))
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite TD gradient')
            agent.optimizer.step(); agent.gradient_steps += 1
            losses.append(float(loss.detach())); norms.append(float(norm)); bootstraps += len(live)
        agent.environment_steps += 1
        if agent.environment_steps % cfg.target_interval == 0:
            agent.target.load_state_dict(agent.online.state_dict()); agent.target_copies += 1
    return dict(td_loss=float(np.mean(losses)) if losses else 0.,
        gradient_norm_max=max(norms, default=0.), learner_steps=len(losses), bootstrap_count=bootstraps,
        learning_seconds=time.perf_counter() - started, environment_steps=agent.environment_steps,
        total_gradient_steps=agent.gradient_steps, target_copies=agent.target_copies)

"""Bounded replay of finalized mean-field SMDP transitions."""
from collections import defaultdict
from dataclasses import dataclass
from . import bootstrap
import numpy as np
import torch


@dataclass
class Observation:
    features: np.ndarray
    mask: np.ndarray


def batch(observations, device):
    return (torch.as_tensor(np.stack([o.features for o in observations]), device=device),
            torch.as_tensor(np.stack([o.mask for o in observations]), device=device, dtype=torch.bool))


class Episode:
    def __init__(self):
        self.rows = []
        self.settled = False

    def add(self, prepared, step, episode):
        if self.settled:
            raise RuntimeError('Episode is already settled')
        for obs, action, slot, mcs in zip(prepared.observations, prepared.selected,
                                         prepared.action_indices, prepared.mcs_ids):
            command = prepared.actions[slot]
            if not obs['low_candidate_mask'][action]:
                raise ValueError('Illegal stored action')
            self.rows.append(dict(
                observation=Observation(obs['mf_features'].copy(), obs['low_candidate_mask'].copy()),
                action=int(action), step=int(step), episode=int(episode), mcs_id=int(mcs),
                decision_id=int(command['low_decision_id']), serve_id=int(command['serve_option_id'])))

    def finish(self, credits, closed, horizon, gamma):
        if self.settled:
            raise RuntimeError('Duplicate episode settlement')
        by_id = {row['decision_id']: row for row in self.rows}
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


class Replay:
    def __init__(self, capacity=50000, seed=42):
        self.capacity, self.position = int(capacity), 0
        self.rows = []
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def extend(self, rows):
        for row in rows:
            if len(self.rows) < self.capacity:
                self.rows.append(row)
            else:
                self.rows[self.position] = row
            self.position = (self.position + 1) % self.capacity

    def sample(self, size):
        if size > len(self.rows):
            raise ValueError('Replay sample exceeds stored transitions')
        return [self.rows[int(i)] for i in self.rng.choice(len(self), size=size, replace=False)]

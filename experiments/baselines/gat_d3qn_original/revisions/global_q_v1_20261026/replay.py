"""Bounded raw-graph replay; shared snapshots, no stale learned embeddings."""
from dataclasses import dataclass
from . import bootstrap
import numpy as np
import torch
from .observation import LAYOUT


@dataclass
class Graph:
    nodes: np.ndarray
    edges: np.ndarray

    @classmethod
    def pack(cls, snapshot):
        split = LAYOUT.node_feature_dim
        nodes = np.asarray(snapshot[:split], np.float32).copy()
        edges = np.asarray(snapshot[split:], np.uint8).copy()
        nodes.setflags(write=False); edges.setflags(write=False)
        return cls(nodes, edges)

    def state(self, own):
        return np.concatenate((np.asarray([own], np.float32), self.nodes, self.edges)).astype(np.float32)


@dataclass
class Observation:
    graph: Graph
    own: int
    candidates: np.ndarray
    mask: np.ndarray
    time: float


def batch(observations, device):
    tensor = lambda values, dtype=torch.float32: torch.as_tensor(np.asarray(values), device=device, dtype=dtype)
    return (tensor([o.graph.state(o.own) for o in observations]),
            tensor([o.candidates for o in observations]), tensor([o.mask for o in observations], torch.bool),
            tensor([o.time for o in observations]))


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
        return [self.rows[int(i)] for i in self.rng.choice(len(self), size=size, replace=False)]


class Episode:
    """Each MCS receives the shared global reward until its next decision.

    Transitions bridge busy/recharge intervals; only the scene end is terminal.
    Team rewards are replicated per policy, never claimed as additive local credit.
    """
    def __init__(self):
        self.rows, self.active = [], {}
        self.unowned_team_rewards = {}

    def __len__(self):
        return len(self.rows)

    def add(self, prepared, step, episode, gamma):
        if not prepared.observations:
            return
        graph = Graph.pack(prepared.observations[0]['low_self_state'][1:])
        for i, obs in enumerate(prepared.observations):
            key = prepared.mcs_ids[i]
            observation = Observation(graph, int(obs['low_self_state'][0]),
                obs['low_candidates'].copy(), obs['low_candidate_mask'].copy(), float(prepared.remaining_time))
            previous = self.active.get(key)
            if previous is not None:
                duration = step - previous['step']
                if duration <= 0:
                    raise ValueError('Nonpositive decision interval')
                previous.update(duration=duration, discount=gamma**duration,
                                next_observation=observation, terminal=False)
            row = dict(observation=observation, action=int(prepared.selected[i]), step=step,
                episode=episode, mcs_id=key, decision_id=len(self.rows),
                reward=0., undiscounted_reward=0.)
            self.rows.append(row); self.active[key] = row

    def reward(self, step, value, gamma):
        for key, row in self.active.items():
            row['reward'] += gamma**(step-row['step']) * value
            row['undiscounted_reward'] += value

    def finish(self, horizon, gamma):
        for row in self.active.values():
            duration = horizon-row['step']
            if duration <= 0:
                raise ValueError('Nonpositive final decision interval')
            row.update(duration=duration, discount=gamma**duration,
                       next_observation=None, terminal=True)
        self.active.clear()

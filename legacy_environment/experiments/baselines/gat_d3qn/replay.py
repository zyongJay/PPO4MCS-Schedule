"""Bounded raw-graph replay; shared snapshots, no stale learned embeddings."""
from dataclasses import dataclass
from . import bootstrap
import numpy as np
import torch
from node_features_v15 import OPTIMIZED_LAYOUT


@dataclass
class Graph:
    nodes: np.ndarray
    edges: np.ndarray

    @classmethod
    def pack(cls, snapshot):
        split = OPTIMIZED_LAYOUT.node_feature_dim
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
    def __init__(self):
        self.rows = []

    def __len__(self):
        return len(self.rows)

    def add(self, prepared, step, episode):
        if not prepared.observations:
            return
        graph = Graph.pack(prepared.observations[0]['low_self_state'][1:])
        for i, obs in enumerate(prepared.observations):
            action = prepared.actions[prepared.action_indices[i]]
            observation = Observation(graph, int(obs['low_self_state'][0]),
                obs['low_candidates'].copy(), obs['low_candidate_mask'].copy(), float(prepared.context[0]))
            self.rows.append(dict(observation=observation, action=int(prepared.selected[i]),
                step=step, episode=episode, mcs_id=prepared.mcs_ids[i],
                decision_id=int(action['low_decision_id']), serve_id=int(action['serve_option_id'])))

    def finish(self, first, credits, closed, horizon, cfg):
        from collections import defaultdict
        rows = self.rows[first:]
        by_id = {row['decision_id']: row for row in rows}
        if len(by_id) != len(rows):
            raise RuntimeError('Duplicate decision within episode')
        for row in rows:
            row['reward'] = row['undiscounted_reward'] = 0.
        for event in credits:
            row = by_id.get(event['decision_id'])
            if row is None or event['step'] < row['step']:
                raise RuntimeError('Unknown/future reward owner')
            row['reward'] += cfg.gamma ** (event['step'] - row['step']) * event['reward']
            row['undiscounted_reward'] += event['reward']
        groups = defaultdict(list)
        for row in rows:
            groups[row['mcs_id'], row['serve_id']].append(row)
        for group in groups.values():
            for i, row in enumerate(group):
                following = group[i + 1] if i + 1 < len(group) else None
                end = following['step'] if following else closed.get(row['serve_id'], horizon)
                duration = end - row['step']
                if duration <= 0:
                    raise RuntimeError('Nonpositive SMDP transition duration')
                row.update(duration=duration, discount=cfg.gamma ** duration,
                    next_observation=following['observation'] if following else None,
                    terminal=following is None)

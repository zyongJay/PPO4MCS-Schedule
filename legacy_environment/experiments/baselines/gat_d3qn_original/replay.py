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


from experiments.baselines.gat_d3qn.replay import Replay, Episode as SharedEpisode


class Episode(SharedEpisode):
    """Shared Serve-boundary transitions; reward values come from makespan.

    Global increments are copied to each MCS's last real decision, preserving
    the original reward ownership. Next-state and terminal rules match GAT-D3QN.
    """
    def __init__(self):
        super().__init__()
        self.active,self.credits={},[]

    def add(self,prepared,step,episode):
        if not prepared.observations:
            return
        graph=Graph.pack(prepared.observations[0]['low_self_state'][1:])
        for i,obs in enumerate(prepared.observations):
            action=prepared.actions[prepared.action_indices[i]]
            observation=Observation(graph,int(obs['low_self_state'][0]),
                obs['low_candidates'].copy(),obs['low_candidate_mask'].copy(),float(prepared.remaining_time))
            row=dict(observation=observation,action=int(prepared.selected[i]),step=step,
                episode=episode,mcs_id=prepared.mcs_ids[i],decision_id=int(action['low_decision_id']),
                serve_id=int(action['serve_option_id']))
            self.rows.append(row)
            self.active[row['mcs_id']]=row

    def reward(self,step,value):
        if value:
            for row in self.active.values():
                self.credits.append(dict(step=step,decision_id=row['decision_id'],reward=float(value)))

    def finish(self,closed,horizon,cfg):
        super().finish(0,self.credits,closed,horizon,cfg)
        self.active.clear()

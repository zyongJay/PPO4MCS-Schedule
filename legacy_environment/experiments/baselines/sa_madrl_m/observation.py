"""Shared legal TopK, exact zero-count raw nodes; no graph construction."""
from . import bootstrap
from experiments.baselines.nodeonly.observation import NodeObservationBuilder
from .features import Snapshot, Intentions, candidate_features


class ObservationBuilder(NodeObservationBuilder):
    def __init__(self, world, horizon, distance_floor_km=.001):
        super().__init__(world)
        self.graph_builder = Snapshot(world)  # inherited interface name; no graph
        self.horizon, self.distance_floor_km = horizon, distance_floor_km
        self.intentions = Intentions(world)

    def set_decision_context(self, phases):
        self.intentions.prune(phases)
        super().set_decision_context(phases)

    def obs_mcs(self, mcs, all_fcss=None):
        obs = super().obs_mcs(mcs, all_fcss)
        if 'mf_features' not in obs:
            obs['mf_features'], obs['mf_targets'] = candidate_features(self.world, mcs, obs,
                self.graph_builder.raw, self.intentions.targets, self.distance_floor_km,
                (self.horizon - self.world.current_step) / self.horizon)
            obs['mf_mcs_id'] = int(mcs.id)
        return obs

"""Reward-free physical engine; online Q and same raw three-field observations."""
from . import bootstrap
from experiments.baselines.nodeonly.inference import InferenceEngine as BaseEngine
from .observation import ObservationBuilder
from .environment import interrupted_before


class InferenceEngine(BaseEngine):
    def __init__(self, seed, horizon, distance_floor_km=.001):
        super().__init__(seed, horizon)
        self.world.obs_builder = ObservationBuilder(self.world, horizon, distance_floor_km)

    def prepare(self, agent):
        selected = {}
        class Capture:
            def choose(self, observations, remaining_time):
                actions = agent.choose(observations, remaining_time)
                selected.update(observations=observations, actions=actions)
                return actions
        prepared = super().prepare(Capture())
        intentions = self.world.obs_builder.intentions
        intentions.publish(selected['observations'], selected['actions'])
        intentions.prune(self.phases)
        return prepared

    def execute(self, prepared):
        interrupted = interrupted_before(self, prepared)
        done = super().execute(prepared)
        self.world.obs_builder.intentions.prune(self.phases, interrupted)
        return done

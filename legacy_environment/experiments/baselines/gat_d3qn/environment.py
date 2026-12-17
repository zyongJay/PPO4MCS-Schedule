"""Unchanged physical execution and local reward ownership."""
from . import bootstrap
from experiments.baselines.nodeonly.environment import NodeTrainingEngine
from .observation import ObservationBuilder


class TrainingEngine(NodeTrainingEngine):
    def __init__(self, seed, horizon, reward_config):
        super().__init__(seed, horizon, reward_config)
        self.world.obs_builder = ObservationBuilder(self.world)

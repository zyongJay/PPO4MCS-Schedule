"""Same physical Engine and reward ledger; only the observation builder differs."""
from . import bootstrap
from experiments.baselines.nodeonly.environment import NodeTrainingEngine
from .observation import HandcraftedObservationBuilder


class TrainingEngine(NodeTrainingEngine):
    def __init__(self, seed, horizon, reward_config):
        super().__init__(seed, horizon, reward_config)
        self.world.obs_builder = HandcraftedObservationBuilder(self.world)

"""Reference local-outcome engine; only policy observations are replaced."""
from .. import bootstrap
from experiments.baselines.nodeonly.environment import NodeTrainingEngine
from ..policy.observation import Observation
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics


class TrainingEngine(NodeTrainingEngine):
    def __init__(self, seed, horizon, reward_config, forecaster):
        super().__init__(seed, horizon, reward_config)
        self.world.obs_builder = Observation(self.world, forecaster)
        self.movement = MovementCost()

    def execute(self, prepared):
        done = super().execute(prepared)
        self.movement.observe(self.world)
        self.world.obs_builder.forecast.advance(self.world)
        self.current.update(business_metrics(self.world, self.movement))
        return done

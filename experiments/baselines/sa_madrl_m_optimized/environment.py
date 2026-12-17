"""Exact local-outcome physics with optimized mean-field observations."""
from . import bootstrap
from core import MCS
from experiments.baselines.nodeonly.environment import NodeTrainingEngine
from experiments.baselines.sa_madrl_m.features import available
from .observation import ObservationBuilder


def interrupted_before(engine, prepared):
    interrupted = {m.id for m in engine.world.MCSs if not available(m) or m.is_task}
    interrupted.update(m.id for m, action in zip(engine.world.agents, prepared.actions)
                       if isinstance(m, MCS) and action.get('requested_mode') != 'Serve')
    return interrupted


class TrainingEngine(NodeTrainingEngine):
    def __init__(self, seed, horizon, reward_config, distance_floor_km=.001):
        super().__init__(seed, horizon, reward_config)
        self.world.obs_builder = ObservationBuilder(self.world, horizon, distance_floor_km)

    def prepare(self, agent, *, greedy=False):
        prepared = super().prepare(agent, greedy=greedy)
        intentions = self.world.obs_builder.intentions
        intentions.publish(prepared.observations, prepared.selected)
        intentions.prune(self.phases)
        return prepared

    def execute(self, prepared):
        interrupted = interrupted_before(self, prepared)
        done = super().execute(prepared)
        self.world.obs_builder.intentions.prune(self.phases, interrupted)
        return done

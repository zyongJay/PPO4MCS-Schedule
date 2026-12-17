"""Reward-free physical engine plus an independent scheduled-makespan tracker."""
from . import bootstrap
import numpy as np
from experiments.baselines.nodeonly.inference import InferenceEngine as BaseEngine
from .observation import ObservationBuilder
from .reward import MakespanReward, RewardConfig


class InferenceEngine(BaseEngine):
    def __init__(self, seed, horizon):
        super().__init__(seed, horizon)
        self.world.obs_builder = ObservationBuilder(self.world)


class TrainingEngine(InferenceEngine):
    def __init__(self, seed, horizon, reward_config=None):
        if reward_config is not None and reward_config != RewardConfig():
            raise ValueError('This version uses only the fixed paper-style makespan reward')
        super().__init__(seed, horizon)
        self.makespan = MakespanReward(self.world)

    def prepare(self, agent, *, greedy=False):
        engine = self
        class RecordingPolicy:
            def choose(self, observations, remaining_time):
                ids = [int(engine.world.MCSs[int(o['low_self_state'][0])].id) for o in observations]
                uniforms = [float(np.random.default_rng(np.random.SeedSequence(
                    [engine.seed, engine.step, key, 0])).random()) for key in ids]
                choices = agent.choose(observations, remaining_time, uniforms, greedy=greedy)[0]
                self.observations, self.selected, self.mcs_ids = observations, choices, ids
                return choices
        policy = RecordingPolicy()
        prepared = super().prepare(policy)
        prepared.observations = policy.observations
        prepared.selected = policy.selected
        prepared.mcs_ids = policy.mcs_ids
        prepared.remaining_time = (self.horizon-self.step)/self.horizon
        if not greedy:
            agent.environment_steps += 1
        return prepared

    def execute(self, prepared):
        action_step = self.step
        done = super().execute(prepared)
        self.last_reward = self.makespan.observe(self.world, action_step)
        return done

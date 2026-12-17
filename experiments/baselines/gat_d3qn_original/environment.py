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
        self.closed_phases = {}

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
        indices={int(a['serve_option_id']):i for i,a in enumerate(prepared.actions) if a.get('requested_mode')=='Serve'}
        prepared.action_indices=[]
        for key in prepared.mcs_ids:
            index=indices[self.phases[key].option_id]
            prepared.actions[index]['low_decision_id']=self.step*1000+int(key)
            prepared.actions[index]['low_candidate_priority_reward']=0.
            prepared.action_indices.append(index)
        if not greedy:
            agent.environment_steps += 1
        return prepared

    def execute(self, prepared):
        action_step = self.step
        before={key:phase.option_id for key,phase in self.phases.items()}
        done = super().execute(prepared)
        for key,option in before.items():
            if key not in self.phases or self.phases[key].option_id!=option:
                self.closed_phases[option]=self.step
        self.last_reward = self.makespan.observe(self.world, action_step)
        return done

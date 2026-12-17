"""Feature-v2 adapter for the unchanged fixed-scenario evaluator/metrics.

High masks require no graph. Synchronize the evaluator's option counters just
before its Low inference, then fill the same observation dicts used to decode
actions. This avoids stale history and duplicate per-step graph construction.
"""
from types import SimpleNamespace

from config import MAX_SERVE_OPTION_STEPS, MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS
from core import MCS
from collect_v15_xorsgcn import OptimizedXorSGCNEnv
from serve_history_v15 import FixedHighPhase, advance_phase, phase_end_reason
import test_v12 as common


class OptimizedEvaluationEnv(OptimizedXorSGCNEnv):
    def observations(self):
        return [self.world.obs_builder.high_context(a) if isinstance(a, MCS) else {}
                for a in self.world.agents]

    def step(self, actions):
        observations = super().step(actions)
        return observations, [], [], []

    def metrics(self):
        from node_features_v15 import OPTIMIZED_LAYOUT
        return {'raw_node_feature_version': 'optimized', 'topology_diagnostics_enabled': False,
                'v15_graph_state_dim': OPTIMIZED_LAYOUT.graph_dim,
                'v15_policy_self_dim': OPTIMIZED_LAYOUT.policy_self_dim,
                'graph_snapshot_build_count': self.world.obs_builder.graph_builder.build_count}


class OptimizedEvaluationPolicy(common.V12CheckpointPolicy):
    def __init__(self, agent, seed, *, max_serve_steps=MAX_SERVE_OPTION_STEPS,
                 max_no_candidate_replans=MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS):
        super().__init__(agent, seed)
        self._history_step = None
        self.max_serve_steps = max_serve_steps
        self.max_no_candidate_replans = max_no_candidate_replans

    def _synchronize_high_options(self, env, acting_mcss, observation_by_agent):
        step = int(env.world.current_step)
        elapsed = 0 if self._history_step is None else step - self._history_step
        if elapsed < 0:
            raise ValueError('Evaluation environment reset: create a new policy for each scenario')
        self._history_step = step
        by_id = {m.id: m for m in env.world.MCSs}
        for key, state in list(self.active_high_options.items()):
            mcs = by_id[key]
            phase = FixedHighPhase(0, state['mode'], state['duration_steps'],
                state['task_started'], state['matched'], state['no_candidate_replans'])
            advance_phase(phase, mcs, elapsed)
            observation = observation_by_agent.get(mcs, {})
            reason = phase_end_reason(phase, mcs, max_serve_steps=self.max_serve_steps,
                max_no_candidate_replans=self.max_no_candidate_replans,
                recharge_only=bool(observation.get('high_recharge_only', False)))
            if reason is not None:
                del self.active_high_options[key]
            else:
                state.update(duration_steps=phase.duration, task_started=phase.task_started)

    def _advance_option_on_action(self, state):
        # Already advanced ALL phases once by elapsed environment steps. Do not
        # double-count acting MCSs or increment history merely for an inference.
        pass

    def build_actions(self, env, acting_agents, observations):
        self.feature_env = env
        self.feature_actors = list(acting_agents)
        self.feature_observations = observations
        return super().build_actions(env, acting_agents, observations)

    def _select_low_actions(self, observations):
        phases = {key: SimpleNamespace(mode=value['mode'], duration=value['duration_steps'],
                    no_candidate_replans=value['no_candidate_replans'])
                  for key, value in self.active_high_options.items()}
        builder = self.feature_env.world.obs_builder
        builder.set_decision_context(phases)
        for actor, observation in zip(self.feature_actors, self.feature_observations):
            phase = phases.get(actor.id) if isinstance(actor, MCS) else None
            if phase is not None and phase.mode == 'Serve':
                observation.update(builder.obs_mcs(actor))
        return super()._select_low_actions(observations)


def evaluate_optimized(agent, checkpoint, metadata, seed, max_steps, policy_name):
    original_env, original_policy = common.V12MultiAgentEnv, common.V12CheckpointPolicy
    config = metadata.get('config', {})
    def policy_factory(agent, seed):
        return OptimizedEvaluationPolicy(agent, seed,
            max_serve_steps=int(config.get('max_serve_option_steps', MAX_SERVE_OPTION_STEPS)),
            max_no_candidate_replans=int(config.get('max_no_candidate_low_replans',
                MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS)))
    common.V12MultiAgentEnv, common.V12CheckpointPolicy = OptimizedEvaluationEnv, policy_factory
    agent.eval()
    agent.deterministic_low_actions = True
    try:
        row = common.evaluate_scenario(policy_name=policy_name, policy_type='v12',
            scenario_seed=int(seed), max_steps=int(max_steps), checkpoint_path=checkpoint,
            checkpoint_metadata=metadata, agent=agent)
    finally:
        common.V12MultiAgentEnv, common.V12CheckpointPolicy = original_env, original_policy
    row.update(policy_type=agent.ARCHITECTURE, low_mode='metric_decoder_deterministic_greedy_features_v2')
    return row

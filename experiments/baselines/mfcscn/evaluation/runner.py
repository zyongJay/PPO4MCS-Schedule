"""Reward-free scene runner for the forecast/quasi policy."""
from ..inference import InferenceAgent, InferenceEngine
from .. import bootstrap
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics


def run_scene(agent, forecaster, config, seed):
    policy = agent if isinstance(agent, InferenceAgent) else InferenceAgent(agent.actor, agent.device)
    engine = InferenceEngine(seed, config.max_steps, forecaster)
    scene_hash = initial_world_hash(engine.world)
    movement = MovementCost()
    while True:
        done = engine.execute(engine.prepare(policy))
        movement.observe(engine.world)
        if done:
            break
    return dict(scenario_seed=seed, steps=engine.step, initial_world_sha256=scene_hash,
                **business_metrics(engine.world, movement),
                **engine.world.obs_builder.forecast.errors.metrics())

"""Collect fixed-policy episode, settle all credit, then learn chronologically."""
import time
from .environment import TrainingEngine
from .inference import InferenceEngine
from .learning import Episode, learn_episode
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics


def collect(agent, cfg, episode, *, greedy=False, seed=None, details=False):
    scenario = cfg.seed + episode - 1 if seed is None else seed
    engine = (InferenceEngine(scenario, cfg.max_steps, cfg.distance_floor_km) if greedy else
              TrainingEngine(scenario, cfg.max_steps, cfg.reward, cfg.distance_floor_km))
    scene_hash = initial_world_hash(engine.world)
    movement, trajectory = MovementCost(), Episode()
    decisions = stays = 0
    started = time.perf_counter()
    while True:
        prepared = engine.prepare(agent) if greedy else engine.prepare(agent, greedy=False)
        if not greedy:
            trajectory.add(prepared, engine.step)
            decisions += len(prepared.selected); stays += sum(a == 0 for a in prepared.selected)
        done = engine.execute(prepared); movement.observe(engine.world)
        if done:
            break
    metrics = dict(td_loss=0., gradient_norm_max=0., learner_steps=0, bootstrap_count=0, learning_seconds=0.,
        environment_steps=getattr(agent, 'environment_steps', 0), total_gradient_steps=getattr(agent, 'gradient_steps', 0),
        target_copies=getattr(agent, 'target_copies', 0))
    credits, actual = [], []
    reward = routed_cost = operating_total = booked_margin = 0.
    if not greedy:
        credits, actual = engine.ledger.rows, engine.business_events
        trajectory.finish(credits, engine.closed_phases, engine.step, cfg.gamma)
        reward = sum(e['reward'] for e in credits)
        if abs(reward - sum(r['undiscounted_reward'] for r in trajectory.rows)) > 1e-8:
            raise RuntimeError('Lost or duplicate local credit')
        routed_cost = sum(e['operating_cost'] for e in credits)
        operating_total = sum(engine.ledger.cost_by_kind.values())
        if abs(routed_cost + engine.ledger.unassigned_cost - operating_total) > 1e-8:
            raise RuntimeError('Operating cost did not reconcile')
        successes = [e for e in actual if e['kind'] == 'success']
        failures = [e for e in actual if e['kind'] == 'failure']
        if (len(successes) != engine.current['success_count'] - engine.initial['success_count'] or
                len(failures) != engine.current['failure_count'] - engine.initial['failure_count']):
            raise RuntimeError('Business ledger lost an outcome')
        booked_margin = sum(e['order_margin'] for e in successes)
        if abs(booked_margin - (engine.current['total_ev_charging_profit'] - engine.initial['total_ev_charging_profit'])) > 1e-7:
            raise RuntimeError('Booked business margins do not reconcile')
        metrics = learn_episode(agent, trajectory, engine.step, cfg)
    row = dict(episode=episode, scenario_seed=scenario, steps=engine.step, initial_world_sha256=scene_hash,
        **business_metrics(engine.world, movement), low_decisions=decisions, stay_fraction=stays / max(decisions, 1),
        episode_local_reward=reward, local_return_per_mcs=reward / len(engine.world.MCSs),
        service_reward=sum(e['service_reward'] for e in credits), failure_reward=sum(e['failure_reward'] for e in credits),
        economic_reward=sum(e['economic_reward'] for e in credits), wait_reward=sum(e['wait_reward'] for e in credits),
        safety_reward=sum(e['safety_auxiliary'] for e in credits), actual_operating_cost=operating_total,
        routed_operating_cost=routed_cost, unassigned_operating_cost=engine.ledger.unassigned_cost if not greedy else 0.,
        actual_new_order_margin=booked_margin, reward_reconcile_error=reward - sum(r['undiscounted_reward'] for r in trajectory.rows),
        epsilon=0. if greedy else agent.epsilon, reward_calls=len(credits),
        rollout_seconds=time.perf_counter() - started, **metrics)
    return (row, trajectory, engine) if details else row

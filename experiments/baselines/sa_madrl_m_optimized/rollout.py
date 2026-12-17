"""Collect complete local credit before inserting finalized transitions into replay."""
import time
from .environment import TrainingEngine
from .inference import InferenceEngine
from .replay import Episode
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics


def collect(agent, cfg, episode, *, greedy=False, seed=None, details=False):
    scenario = cfg.seed + episode - 1 if seed is None else int(seed)
    engine = (InferenceEngine(scenario, cfg.max_steps, cfg.distance_floor_km) if greedy else
              TrainingEngine(scenario, cfg.max_steps, cfg.reward, cfg.distance_floor_km))
    scene_hash = initial_world_hash(engine.world)
    movement, trajectory = MovementCost(), Episode()
    decisions = stays = forced_stays = 0
    started = time.perf_counter()
    while True:
        prepared = engine.prepare(agent) if greedy else engine.prepare(agent, greedy=False)
        if not greedy:
            trajectory.add(prepared, engine.step, episode)
            decisions += len(prepared.selected)
            stays += sum(action == 0 for action in prepared.selected)
            forced_stays += sum(bool(prepared.actions[slot].get('low_forced_stay'))
                                for slot in prepared.action_indices)
        else:
            for action in prepared.actions:
                if action.get('requested_mode') == 'Serve':
                    decisions += 1
                    stays += int(action.get('low_stay_selected', False))
                    forced_stays += int(action.get('low_forced_stay', False))
        done = engine.execute(prepared); movement.observe(engine.world)
        if done:
            break
    credits, actual = [], []
    reward = routed_cost = operating_total = booked_margin = 0.
    if not greedy:
        credits, actual = engine.ledger.rows, engine.business_events
        trajectory.finish(credits, engine.closed_phases, engine.step, cfg.gamma)
        reward = sum(event['reward'] for event in credits)
        if abs(reward - sum(row['undiscounted_reward'] for row in trajectory.rows)) > 1e-8:
            raise RuntimeError('Lost or duplicate local credit')
        routed_cost = sum(event['operating_cost'] for event in credits)
        operating_total = sum(engine.ledger.cost_by_kind.values())
        if abs(routed_cost + engine.ledger.unassigned_cost - operating_total) > 1e-8:
            raise RuntimeError('Operating cost did not reconcile')
        successes = [event for event in actual if event['kind'] == 'success']
        failures = [event for event in actual if event['kind'] == 'failure']
        if (len(successes) != engine.current['success_count'] - engine.initial['success_count'] or
                len(failures) != engine.current['failure_count'] - engine.initial['failure_count']):
            raise RuntimeError('Business ledger lost an outcome')
        booked_margin = sum(event['order_margin'] for event in successes)
        if abs(booked_margin - (engine.current['total_ev_charging_profit'] -
                                engine.initial['total_ev_charging_profit'])) > 1e-7:
            raise RuntimeError('Booked margins did not reconcile')
    row = dict(episode=episode, scenario_seed=scenario, steps=engine.step,
        initial_world_sha256=scene_hash, **business_metrics(engine.world, movement),
        low_decisions=decisions, stay_fraction=stays / max(decisions, 1),
        forced_stay_fraction=forced_stays / max(decisions, 1),
        voluntary_stay_fraction=(stays - forced_stays) / max(decisions, 1),
        episode_local_reward=reward, local_return_per_mcs=reward / len(engine.world.MCSs),
        service_reward=sum(event['service_reward'] for event in credits),
        failure_reward=sum(event['failure_reward'] for event in credits),
        economic_reward=sum(event['economic_reward'] for event in credits),
        wait_reward=sum(event['wait_reward'] for event in credits),
        safety_reward=sum(event['safety_auxiliary'] for event in credits),
        actual_operating_cost=operating_total, routed_operating_cost=routed_cost,
        unassigned_operating_cost=engine.ledger.unassigned_cost if not greedy else 0.,
        actual_new_order_margin=booked_margin,
        reward_reconcile_error=reward - sum(r['undiscounted_reward'] for r in trajectory.rows),
        epsilon=0. if greedy else agent.epsilon, reward_calls=len(credits),
        rollout_seconds=time.perf_counter() - started)
    payload = (row, trajectory, credits, actual)
    return payload if details or not greedy else row

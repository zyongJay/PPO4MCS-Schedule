"""Collect paper-style global makespan deltas without any local outcome ledger."""
import time
from collections import defaultdict
from .environment import TrainingEngine
from .replay import Episode


def collect(agent, cfg, episode, buffer=None, *, greedy=False, seed=None):
    if buffer is not None:
        raise ValueError('Use an independent Episode for each scene')
    trajectory = Episode()
    scenario = cfg.seed + episode - 1 if seed is None else int(seed)
    engine = TrainingEngine(scenario, cfg.max_steps, cfg.reward)
    started = time.perf_counter(); decisions = stays = 0
    while True:
        prepared = engine.prepare(agent, greedy=greedy)
        trajectory.add(prepared, engine.step, episode, cfg.gamma)
        decisions += len(prepared.selected); stays += sum(int(a) == 0 for a in prepared.selected)
        action_step = engine.step
        done = engine.execute(prepared)
        trajectory.reward(action_step, engine.last_reward['reward'], cfg.gamma)
        if done:
            break
    trajectory.finish(engine.step, cfg.gamma)
    events = engine.makespan.events
    reward = sum(e['reward'] for e in events)
    error = reward - (engine.makespan.initial-engine.makespan.value)
    if abs(error) > 1e-7:
        raise RuntimeError('Makespan increments do not telescope')
    # For each policy, team rewards after its first action are received once.
    groups = defaultdict(list)
    for row in trajectory.rows:
        groups[row['mcs_id']].append(row)
    team_error = 0.
    for rows in groups.values():
        expected = sum(e['reward'] for e in events if e['step'] >= rows[0]['step'])
        team_error = max(team_error, abs(sum(r['undiscounted_reward'] for r in rows)-expected))
    if team_error > 1e-7:
        raise RuntimeError('Global reward lost or duplicated inside an MCS trajectory')
    row = dict(episode=episode, scenario_seed=scenario, steps=engine.step, **engine.current,
        initial_success_count=engine.initial['success_count'],
        initial_failure_count=engine.initial['failure_count'],
        episode_makespan_reward=reward, initial_makespan_min=engine.makespan.initial,
        final_makespan_min=engine.makespan.value,
        scheduled_ev_count=len(engine.makespan.finishes),
        low_decisions=decisions, stay_fraction=stays/max(decisions, 1),
        reward_reconcile_error=error, per_mcs_team_reward_reconcile_error=team_error,
        replay_undiscounted_team_return=sum(r['undiscounted_reward'] for r in trajectory.rows),
        rollout_seconds=time.perf_counter()-started)
    orders = [dict(step=e['step'], **a) for e in events for a in e['new_assignments']]
    return row, trajectory, events, orders

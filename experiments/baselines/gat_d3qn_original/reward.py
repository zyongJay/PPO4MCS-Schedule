"""Paper eq49: r=T_before-T_after, T=max committed service finish estimates.

Freeze F at the instant of matching. No future trajectory, reward ledger,
physical-clock delta, unmatched penalty or successful-order bonus is used.
"""
from dataclasses import dataclass
import math
from . import bootstrap
from config import STEP_DURATION_MIN, MOVE_SPEED
from core import euclidean_distance


@dataclass(frozen=True)
class RewardConfig:
    kind: str = 'scheduled_makespan_increment_v1'
    unit: str = 'minute'
    unmatched_failure_penalty: float = 0.


def remaining_travel_min(obj, point):
    if point is None or bool(getattr(obj, 'is_arrive', False)):
        return 0.
    return euclidean_distance(*obj.pos, *point) / MOVE_SPEED / 60.


def scheduled_finish(world, ev):
    """Now + rendezvous time + remaining service; called only once per match."""
    point, provider = ev.charge_pos, ev.charge_provider
    if point is None or provider is None or ev.charge_provider_type not in ('MCS', 'FCS'):
        raise ValueError('Matched EV has no valid service assignment')
    arrival = remaining_travel_min(ev, point)
    if ev.charge_provider_type == 'MCS':
        arrival = max(arrival, remaining_travel_min(provider, point))
    result = world.current_step * STEP_DURATION_MIN + arrival + max(float(ev.charge_time_remain_min), 0.)
    if not math.isfinite(result):
        raise ValueError('Nonfinite predicted completion time')
    return float(result)


class MakespanReward:
    def __init__(self, world):
        self.finishes, self.events = {}, []
        self.value = 0.
        # Reset-time matches predate all actions: baseline, not training reward.
        self._new_assignments(world)
        self.initial = self.value

    def _new_assignments(self, world):
        added = []
        for ev in world.EVs:
            if not ev.is_charged or ev.id in self.finishes:
                continue
            finish = scheduled_finish(world, ev)
            self.finishes[ev.id] = finish
            self.value = max(self.value, finish)
            added.append(dict(ev_id=int(ev.id), provider_type=ev.charge_provider_type,
                              finish_min=finish))
        return added

    def observe(self, world, action_step):
        before = self.value
        added = self._new_assignments(world)
        event = dict(step=int(action_step), observed_step=int(world.current_step),
                     makespan_before_min=before, makespan_after_min=self.value,
                     reward=before-self.value, new_assignments=added)
        self.events.append(event)
        return event

"""Independent physical-step environment with Stay/FCS deployment actions."""
import hashlib
import json
import random

import numpy as np

from .matcher import PhysicalMatcher
from .physics import config as p
from .physics.compat import ObservationBuilder
from .physics.core import EV, MCS, euclidean_distance
from .physics.matching import RechargeMatcher
from .physics.world import World
from ..evaluation.metrics import MovementCost, business_metrics
from ..forecasting.statistics import StationStatistics


def distance_km(a, b):
    return euclidean_distance(*a, *b) / 1000.


def deployment_point(origin, target):
    """Bound actual spherical distance, including coordinate interpolation error."""
    metres = distance_km(origin, target) * 1000.
    ratio = min(1., p.MAX_MOVE_PER_STEP / max(metres, 1e-12))
    for _ in range(5):
        point = [origin[k] + ratio * (target[k] - origin[k]) for k in range(2)]
        travelled = distance_km(origin, point) * 1000.
        if travelled <= p.MAX_MOVE_PER_STEP + 1e-8:
            return point
        ratio *= p.MAX_MOVE_PER_STEP / travelled * (1. - 1e-12)
    raise RuntimeError('Failed to bound deployment movement')


def initial_world_hash(world):
    data = dict(mcs=[(m.id, m.pos, m.remain, m.is_task, m.is_recharging) for m in world.MCSs],
        fcs=[(f.id, f.pos, f.num_slots,
              [None if t is None else (type(t).__name__, t.id) for t in f.slot_target],
              list(f.slot_charge_remain_min)) for f in world.FCSs],
        ev=[(e.id, e.pos, e.remain, e.need_power, e.track, e.track_index, e.is_charged,
             e.fail_charge, e.is_normal, e.charge_provider_type) for e in world.EVs])
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def create_world(seed):
    # World retains the reference reset behavior, but cannot reset policy/data RNGs.
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        world = World(int(seed), verbose=False)
        world.immediate_matcher = PhysicalMatcher()
        world.reset_world()
        world.match_and_get_neibor()
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    return world


class Environment:
    def __init__(self, seed, config):
        self.config = config
        self.seed = int(seed)
        self.world = create_world(seed)
        self.mcss = sorted(self.world.MCSs, key=lambda m: m.id)
        self.fcss = sorted(self.world.FCSs, key=lambda f: f.id)
        self.initial_hash = initial_world_hash(self.world)
        self.statistics = StationStatistics(config.history_steps, config.grid_size)
        self.snapshot = self.statistics.observe(self.world)
        self.recharge_matcher = RechargeMatcher()
        self.recharge_waiting = set()
        self.movement = MovementCost()
        self.last_deployments = np.zeros(len(self.mcss), np.int64)
        self.reward_sum, self.sigma_sum = 0., 0.
        self.deployment_count = np.zeros(len(self.fcss), np.int64)
        self.deployment_distance_km = 0.

    @property
    def step_index(self):
        return int(self.world.current_step)

    @property
    def done(self):
        return self.step_index >= self.config.max_steps or self.world.get_done()

    def high_mask(self, m):
        reachable = ObservationBuilder.get_physically_reachable_fcss(m, self.fcss)
        serving = bool(reachable and m.remain > p.MCS_SERVE_SAFETY_RESERVE_KWH + reachable[0][2])
        return [serving, bool(reachable)]

    def controllable(self, m):
        return bool(m.is_idle and not (m.is_recharging or m.is_broken or m.is_energy_stranded)
                    and m.id not in self.recharge_waiting and self.high_mask(m)[0]
                    and m.remain >= p.MCS_RECHARGE_THRESHOLD)

    def action_mask(self):
        mask = np.zeros((len(self.mcss), len(self.fcss) + 1), dtype=bool)
        mask[:, 0] = True
        for i, m in enumerate(self.mcss):
            if self.controllable(m):
                for j, f in enumerate(self.fcss):
                    # Keep the same absolute post-deployment service safety reserve.
                    mask[i, j + 1] = m.remain > (
                        distance_km(m.pos, f.pos) * p.POWER_UNIT + p.MCS_SERVE_SAFETY_RESERVE_KWH)
        return mask

    def _prepare(self, choices):
        choices = np.asarray(choices)
        mask = self.action_mask()
        if choices.shape != (len(self.mcss),) or not np.issubdtype(choices.dtype, np.integer):
            raise ValueError('One integer deployment action per MCS is required')
        if ((choices < 0) | (choices > len(self.fcss))).any() or not mask[np.arange(len(choices)), choices].all():
            raise ValueError('Illegal deployment action')
        world = self.world
        actors = list(world.agents)
        requests = []
        for m in self.mcss:
            if m.is_idle and not (m.is_recharging or m.is_broken or m.is_energy_stranded):
                if m.id in self.recharge_waiting or not self.high_mask(m)[0] or m.remain < p.MCS_RECHARGE_THRESHOLD:
                    self.recharge_waiting.add(m.id)
                    requests.append(m)
        matched = {r['mcs_id'] for r in self.recharge_matcher.match_all(requests, self.fcss) if r.get('success')}
        self.recharge_waiting.difference_update(matched)
        indices = {m.id: i for i, m in enumerate(self.mcss)}
        actions = []
        for actor in actors:
            if isinstance(actor, EV):
                point = actor.track[actor.track_index + 1] if actor.track_index + 1 < len(actor.track) else actor.pos
                actions.append(dict(target_pos=list(point)))
                continue
            i = indices[actor.id]
            common = dict(high_action_mask=self.high_mask(actor), high_option_id=self.step_index * 1000 + actor.id)
            if actor.id in matched or actor.id in self.recharge_waiting:
                actions.append(dict(**common, mode='Recharge' if actor.id in matched else 'Wait',
                    requested_mode='Recharge', recharge_matched=actor.id in matched,
                    target_pos=list(actor.current_target_pos if actor.id in matched else actor.pos)))
                self.last_deployments[i] = 0
                continue
            choice = int(choices[i])
            target = actor.pos if choice == 0 else self.fcss[choice - 1].pos
            point = deployment_point(actor.pos, target)
            if choice:
                self.deployment_count[choice - 1] += 1
                self.deployment_distance_km += distance_km(actor.pos, point)
            self.last_deployments[i] = choice
            actions.append(dict(**common, mode='Serve', requested_mode='Serve',
                target_pos=point, serve_option_id=common['high_option_id'],
                low_stay_selected=choice == 0, low_forced_stay=False,
                low_candidate_id=-1, has_quasi_candidate=False))
        return actions

    def step(self, choices):
        if self.done:
            raise RuntimeError('Cannot step a terminal scene')
        actions = self._prepare(choices)
        self.world.update(actions)
        self.movement.observe(self.world)
        self.world.step_finish()
        self.world.match_and_get_neibor()
        self.snapshot = self.statistics.observe(self.world)
        sigma = float(np.std(self.snapshot.workload, ddof=0))
        self.reward_sum -= sigma
        self.sigma_sum += sigma
        return -sigma, self.done

    def metrics(self):
        return dict(business_metrics(self.world, self.movement),
            cumulative_reward=self.reward_sum,
            mean_workload_std=self.sigma_sum / max(1, self.step_index),
            deployment_distance_km=self.deployment_distance_km,
            **{f'deployments_fcs_{f.id}': int(self.deployment_count[i]) for i, f in enumerate(self.fcss)})

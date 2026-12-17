"""Rule-only physical runner: no observations, neural calls or learning rewards."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from . import bootstrap
from config import (TOP_K_MCS_CANDIDATES, MCS_SERVE_SAFETY_RESERVE_KWH,
                    MAX_SERVE_OPTION_STEPS, MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS,
                    POWER_UNIT, CHARGE_SPEED_PER_MIN)
from core import EV, MCS
from lo_env import NoLegacyReward, high_mode
from matching import ImmediateMatcher, RechargeMatcher, global_match
from metrics_v15_xorsgcn import episode_business_metrics
from observation import ObservationBuilder, MCS_STAY_CANDIDATE_ID
from serve_history_v15 import FixedHighPhase, advance_phase, phase_end_reason
from world import World


class NoLearningMetadata(NoLegacyReward):
    """Zero-valued compatibility hooks required by shared World bookkeeping."""
    @staticmethod
    def compute_success_credit(weight):
        return 0.


class PhysicalMatcher(ImmediateMatcher):
    """LocalMatcher physical assignments without counterfactual/reward diagnostics.

    Reuse the original cost matrix and Hungarian solver. Entity set_target()
    still books exactly the original service energy, charging time and profit.
    """
    def match_all(self, iev_list, all_mcss, all_fcss):
        evs = [e for e in iev_list if e.is_iev]
        if not evs:
            return []
        resources = [('MCS', m) for m in all_mcss if m.is_idle and not m.is_recharging
                     and not m.is_broken and not m.is_energy_stranded and not m.active_serve_has_matched]
        resources += [('FCS', f) for f in all_fcss for _ in range(f.available_slots)]
        if not resources:
            return [dict(ev_id=e.id, success=False) for e in evs]
        cost, valid, detour = self.build_cost_matrix(evs, resources, all_fcss)
        pairs = [(int(i), int(j)) for i, j in global_match(cost) if valid[i, j]]
        results, matched = [], set()
        for i, j in pairs:
            ev = evs[i]; kind, provider = resources[j]
            point = ([(ev.pos[k] + provider.pos[k]) / 2 for k in range(2)]
                     if kind == 'MCS' else list(provider.pos))
            q = float(ev.need_power + POWER_UNIT * detour[i, j])
            minutes = q / CHARGE_SPEED_PER_MIN
            ev.set_target(provider, provider.id, kind, point, q, minutes, float(detour[i, j]))
            slot = (provider.set_target(ev, 'IEV', ev.id, point, q, minutes) if kind == 'MCS'
                    else provider.set_target(ev, 'IEV', ev.id, q, minutes))
            results.append(dict(ev_id=ev.id, success=True, provider_type=kind,
                                provider_id=provider.id, slot_idx=slot,
                                charge_power=q, charge_time=minutes))
            matched.add(i)
        results += [dict(ev_id=e.id, success=False) for i, e in enumerate(evs) if i not in matched]
        return results


def high_context(mcs, fcss):
    reachable = ObservationBuilder.get_physically_reachable_fcss(mcs, fcss)
    recharge_only = bool(reachable and not float(mcs.remain) >
                         MCS_SERVE_SAFETY_RESERVE_KWH + float(reachable[0][2]))
    return dict(high_action_mask=[not recharge_only, bool(reachable)], high_recharge_only=recharge_only)


def legal_quasi(mcs, fcss):
    """Physical candidates only: filter before urgency ranking, then Top-K."""
    safe = ObservationBuilder.get_reachable_serve_candidates(mcs, fcss, apply_topk=False)
    return safe[:max(TOP_K_MCS_CANDIDATES - 1, 0)]


@dataclass
class Prepared:
    actions: list


class RuleEngine:
    def __init__(self, seed, horizon):
        bootstrap.lo_bootstrap.simulator_cwd()
        self.seed, self.horizon = int(seed), int(horizon)
        self.world = World(seed, verbose=False)
        self.world.reward_builder = NoLearningMetadata()
        self.world.immediate_matcher = PhysicalMatcher()
        # The default builder is used only for physical safety helpers;
        # obs_mcs/obs_iev/build_global_state are never called.
        self.world.reset_world()
        self.world.match_and_get_neibor()
        self.initial = episode_business_metrics(self.world)
        self.phases, self.next_phase = {}, 1
        self.recharge_matcher = RechargeMatcher()

    @property
    def step(self):
        return int(self.world.current_step)

    @property
    def current(self):
        return episode_business_metrics(self.world)

    def prepare(self, policy):
        world = self.world
        actors = list(world.agents)
        mcss = [m for m in actors if isinstance(m, MCS)]
        for m in mcss:
            if m.id not in self.phases:
                self.phases[m.id] = FixedHighPhase(self.next_phase, high_mode(m, high_context(m, world.FCSs)))
                self.next_phase += 1
        requests = [m for m in mcss if self.phases[m.id].mode == 'Recharge']
        matched = {r['mcs_id'] for r in self.recharge_matcher.match_all(requests, world.FCSs) if r.get('success')}
        for key in matched:
            self.phases[key].recharge_matched = True
        actions = []
        for actor in actors:
            if isinstance(actor, EV):
                point = actor.track[actor.track_index + 1] if actor.track_index + 1 < len(actor.track) else actor.pos
                actions.append(dict(target_pos=[float(x) for x in point])); continue
            phase = self.phases[actor.id]
            common = dict(high_action_mask=high_context(actor, world.FCSs)['high_action_mask'],
                          high_option_id=phase.option_id)
            if phase.mode == 'Recharge':
                actions.append(dict(**common, mode='Recharge' if actor.id in matched else 'Wait',
                    requested_mode='Recharge', recharge_matched=actor.id in matched,
                    target_pos=list(actor.current_target_pos if actor.id in matched else actor.pos)))
                continue
            # Static needs only candidate existence for the shared High
            # no-candidate timeout; no feature/input tensor is constructed.
            quasi = legal_quasi(actor, world.FCSs)
            phase.no_candidate_replans = 0 if quasi else phase.no_candidate_replans + 1
            if policy.uses_randomness:
                candidates = (MCS_STAY_CANDIDATE_ID, *(e.id for e in quasi))
                uniform = float(np.random.default_rng(np.random.SeedSequence(
                    [self.seed, self.step, int(actor.id), 0])).random())
                candidate = policy.select(candidates, uniform)
            else:
                candidate = policy.select()
            target = actor.pos if candidate == MCS_STAY_CANDIDATE_ID else next(e.pos for e in quasi if e.id == candidate)
            actions.append(dict(**common, mode='Serve', requested_mode='Serve', recharge_matched=False,
                target_pos=list(target), serve_option_id=phase.option_id,
                low_candidate_id=candidate, low_stay_selected=candidate == MCS_STAY_CANDIDATE_ID,
                low_forced_stay=candidate == MCS_STAY_CANDIDATE_ID and not quasi,
                has_quasi_candidate=bool(quasi)))
        return Prepared(actions)

    def execute(self, prepared):
        world = self.world
        world.update(prepared.actions)
        world.step_finish()
        world.match_and_get_neibor()
        by_id = {m.id: m for m in world.MCSs}
        ended = []
        for key, phase in self.phases.items():
            mcs = by_id[key]
            advance_phase(phase, mcs)
            reason = phase_end_reason(phase, mcs, max_serve_steps=MAX_SERVE_OPTION_STEPS,
                max_no_candidate_replans=MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS)
            if reason is None and phase.mode == 'Serve' and mcs.is_idle:
                reason = phase_end_reason(phase, mcs, max_serve_steps=MAX_SERVE_OPTION_STEPS,
                    max_no_candidate_replans=MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS,
                    recharge_only=high_context(mcs, world.FCSs)['high_recharge_only'])
            if reason is not None:
                ended.append(key)
        for key in ended:
            del self.phases[key]
        return self.step >= self.horizon or world.get_done()


def initial_world_hash(world):
    """Policy-neutral scene identity; includes full EV tracks, never a graph."""
    data = dict(
        mcs=[(m.id, m.pos, m.remain, m.is_task, m.is_recharging) for m in world.MCSs],
        fcs=[(f.id, f.pos, f.num_slots,
              [None if target is None else (type(target).__name__, target.id)
               for target in f.slot_target], list(f.slot_charge_remain_min)) for f in world.FCSs],
        ev=[(e.id, e.pos, e.remain, e.need_power, e.track, e.track_index,
             e.is_charged, e.fail_charge, e.is_normal, e.charge_provider_type)
            for e in world.EVs])
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

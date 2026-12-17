"""Unchanged physical assignments, read-only component contribution estimates."""
from copy import copy
import math
import lo_bootstrap
import numpy as np
from config import (POWER_UNIT, CHARGE_SPEED_PER_MIN, CHARGE_PRICE, RC_PRICE,
                    PG_PRICE, COMM_RANGE, MAX_WAIT_TIME_STEPS, STEP_DURATION_MIN,
                    EV_LOWEST_POWER, MOVE_SPEED)
from core import euclidean_distance
from matching import ImmediateMatcher, global_match, check_hard_constraints


def distance_km(a, b):
    return float(euclidean_distance(*a, *b) / 1000.)


def travel_min(a, b):
    return distance_km(a, b) * 1000 / MOVE_SPEED / 60


def valid_matching(cost, valid):
    return [(int(i), int(j)) for i, j in global_match(cost) if valid[i, j]]


def component(valid, resource):
    """Connected feasible demand/resource component; no distance-only edges."""
    rows, columns = set(), {int(resource)}
    while True:
        new_rows = set(np.flatnonzero(valid[:, sorted(columns)].any(1))) if columns else set()
        new_cols = set(np.flatnonzero(valid[sorted(new_rows)].any(0))) if new_rows else set(columns)
        if new_rows == rows and new_cols == columns:
            return sorted(rows), sorted(columns)
        rows, columns = new_rows, new_cols


def order_margin(ev, kind, provider, detour):
    """Exact current booking convention, NOT a new consolidated accounting rule."""
    q = float(ev.need_power + POWER_UNIT * detour)
    if kind == 'FCS':
        return q * (CHARGE_PRICE - PG_PRICE)
    meeting = [(ev.pos[k] + provider.pos[k]) / 2 for k in range(2)]
    energy = distance_km(provider.pos, meeting) * POWER_UNIT
    return q * CHARGE_PRICE - (q + energy) * RC_PRICE


def project_allocations(evs, resources, pairs, detours, mcss, fcss, removed_id=None):
    """Reserve hypothetical assignments on shallow shells, never real entities."""
    ms = {int(m.id): copy(m) for m in mcss if m.id != removed_id}
    fs = {int(f.id): copy(f) for f in fcss}
    for f in fs.values():
        f.slot_target = list(f.slot_target)
        f.slot_charge_remain_min = list(f.slot_charge_remain_min)
    for i, j in pairs:
        ev = evs[i]
        kind, resource = resources[j]
        q = float(ev.need_power + POWER_UNIT * detours[i, j])
        minutes = q / CHARGE_SPEED_PER_MIN
        target = copy(ev); target.is_arrive = False
        if kind == 'MCS':
            m = ms[int(resource.id)]
            m.is_idle = False; m.is_recharging = False; m.is_arrive = False
            m.current_target_type = 'IEV'; m.current_target = target
            m.current_target_pos = [(ev.pos[k] + resource.pos[k]) / 2 for k in range(2)]
            m.charge_power_kwh = q; m.charge_time_remain_min = minutes
        else:
            f = fs[int(resource.id)]
            free = next((k for k, occupant in enumerate(f.slot_target) if occupant is None), None)
            if free is None:
                raise RuntimeError('Hypothetical matching exceeds FCS capacity')
            f.slot_target[free] = target; f.slot_charge_remain_min[free] = minutes
    return list(ms.values()), list(fs.values())


def future_mcs(mcs):
    if mcs.is_broken or mcs.is_energy_stranded:
        return math.inf, None
    proxy = copy(mcs)
    if mcs.is_idle and not mcs.is_recharging:
        return 0., proxy
    point = mcs.current_target_pos
    if point is None:
        return math.inf, None
    arrival = travel_min(mcs.pos, point)
    if mcs.current_target_type == 'IEV' and mcs.current_target is not None:
        arrival = max(arrival, travel_min(mcs.current_target.pos, point))
    remaining = mcs.remain - distance_km(mcs.pos, point) * POWER_UNIT
    pending = max(float(mcs.charge_power_kwh), 0.)
    remaining += pending if mcs.is_recharging else -pending
    proxy.pos = list(point); proxy.remain = max(float(remaining), 0.)
    proxy.is_idle = True; proxy.is_recharging = False
    return arrival + max(float(mcs.charge_time_remain_min), 0.), proxy


def failure_risk(ev, projected, local_demand):
    """Heuristic future risk; no future track/outcome access or calibrated claim."""
    mcss, fcss = projected
    wait = max(MAX_WAIT_TIME_STEPS + 1 - int(ev.wait_time_steps), 1) * STEP_DURATION_MIN
    energy_time = max(ev.remain - EV_LOWEST_POWER, 0.) / POWER_UNIT * 1000 / MOVE_SPEED / 60
    horizon = max(min(wait, max(energy_time, STEP_DURATION_MIN)), STEP_DURATION_MIN)
    scale = max(.25 * horizon, .5 * STEP_DURATION_MIN)
    timely = lambda time: 1 / (1 + math.exp(float(np.clip((time - horizon) / scale, -12, 12))))
    supply = 0.
    for f in fcss:
        d = distance_km(ev.pos, f.pos)
        if d > COMM_RANGE or ev.remain < d * POWER_UNIT:
            continue
        for k, target in enumerate(f.slot_target):
            release = 0. if target is None else (
                (0. if target.is_arrive else travel_min(target.pos, f.pos))
                + max(float(f.slot_charge_remain_min[k]), 0.))
            supply += timely(max(travel_min(ev.pos, f.pos), release))
    for m in mcss:
        available, proxy = future_mcs(m)
        if proxy is None or not math.isfinite(available):
            continue
        legal, _ = check_hard_constraints(ev, 'MCS', proxy, fcss)
        if not legal:
            continue
        access = available + travel_min(ev.pos, proxy.pos) / 2
        supply += timely(access) * math.exp(-.35 * available / horizon)
    return math.exp(-.45 * supply / max(int(local_demand), 1))


def diagnose_component(evs, resources, cost, valid, detour, actual, selected_column, mcss, fcss):
    rows, columns = component(valid, selected_column)
    if not rows:
        raise RuntimeError('Matched resource has empty feasible component')
    actual_local = [(i, j) for i, j in actual if i in rows]
    keep = [j for j in columns if j != selected_column]
    sub_cost = cost[np.ix_(rows, keep)]
    sub_valid = valid[np.ix_(rows, keep)]
    alternative = [(rows[i], keep[j]) for i, j in valid_matching(sub_cost, sub_valid)]
    removed = resources[selected_column][1].id
    actual_all = actual
    # Other components retain their actual assignments (including occupied
    # resources when forecasting supply). Never let them become free again.
    alternative_all = [(i, j) for i, j in actual if i not in rows] + alternative
    actual_state = project_allocations(evs, resources, actual_all, detour, mcss, fcss)
    alternative_state = project_allocations(evs, resources, alternative_all, detour, mcss, fcss, removed)
    served_a, served_b = {i for i, _ in actual_local}, {i for i, _ in alternative}
    added, displaced = sorted(served_a - served_b), sorted(served_b - served_a)
    gained = [(i, failure_risk(evs[i], alternative_state, len(rows))) for i in added]
    lost = [(i, failure_risk(evs[i], actual_state, len(rows))) for i in displaced]
    net = sum(p for _, p in gained) - sum(p for _, p in lost)
    margin_a = sum(order_margin(evs[i], *resources[j], detour[i, j]) for i, j in actual_local)
    margin_b = sum(order_margin(evs[i], *resources[j], detour[i, j]) for i, j in alternative)
    provider_by_ev = {i: resources[j][0] for i, j in actual_local}
    return dict(component_ev_ids=[int(evs[i].id) for i in rows],
        actual_count=len(actual_local), alternative_count=len(alternative),
        added_ev_ids=[int(evs[i].id) for i in added],
        added_providers=[provider_by_ev[i] for i in added],
        displaced_ev_ids=[int(evs[i].id) for i in displaced],
        gain_risks=[p for _, p in gained], displacement_risks=[p for _, p in lost],
        raw_marginal_credit=float(net), marginal_credit=float(np.clip(net, 0, 1)),
        actual_order_margin=float(margin_a), alternative_order_margin=float(margin_b),
        order_margin_delta=float(margin_a - margin_b))


class LocalMatcher(ImmediateMatcher):
    """Shared physical costs/Hungarian; new independent reward diagnostics."""
    def __init__(self):
        super().__init__()
        self.business_events, self.contributions = [], []

    def match_all(self, iev_list, all_mcss, all_fcss):
        self.business_events, self.contributions = [], []
        evs = [e for e in iev_list if e.is_iev]
        if not evs:
            return []
        resources = [('MCS', m) for m in all_mcss if m.is_idle and not m.is_recharging
            and not m.is_broken and not m.is_energy_stranded and not m.active_serve_has_matched]
        resources += [('FCS', f) for f in all_fcss for _ in range(f.available_slots)]
        if not resources:
            return [dict(ev_id=e.id, success=False) for e in evs]
        cost, valid, detour = self.build_cost_matrix(evs, resources, all_fcss)
        pairs = valid_matching(cost, valid)
        # Diagnose BEFORE binding mutates occupancy/energy/task states.
        for i, j in pairs:
            kind, provider = resources[j]
            if kind == 'MCS' and provider.active_low_decision_id >= 0:
                record = diagnose_component(evs, resources, cost, valid, detour, pairs, j, all_mcss, all_fcss)
                record.update(mcs_id=int(provider.id), decision_id=int(provider.active_low_decision_id),
                    serve_id=int(provider.active_serve_option_id), direct_ev_id=int(evs[i].id),
                    participation=1.)
                self.contributions.append(record)
        results, matched = [], set()
        for i, j in pairs:
            ev = evs[i]; kind, provider = resources[j]
            point = [(ev.pos[k] + provider.pos[k]) / 2 for k in range(2)] if kind == 'MCS' else list(provider.pos)
            q = float(ev.need_power + POWER_UNIT * detour[i, j]); minutes = q / CHARGE_SPEED_PER_MIN
            ev.set_target(provider, provider.id, kind, point, q, minutes, float(detour[i, j]))
            slot = (provider.set_target(ev, 'IEV', ev.id, point, q, minutes) if kind == 'MCS'
                    else provider.set_target(ev, 'IEV', ev.id, q, minutes))
            event = dict(ev_id=int(ev.id), provider_type=kind, provider_id=int(provider.id),
                         charge_power=q, order_margin=order_margin_from_booking(q, kind, point, provider))
            self.business_events.append(event)
            results.append(dict(ev_id=ev.id, success=True, provider_type=kind, provider_id=provider.id,
                slot_idx=slot, charge_power=q, charge_time=minutes, cost_score=float(cost[i, j]),
                feasible_mcs_count=sum(bool(valid[i, k]) and t == 'MCS' for k, (t, _) in enumerate(resources)),
                feasible_fcs_slot_count=sum(bool(valid[i, k]) and t == 'FCS' for k, (t, _) in enumerate(resources)),
                counterfactual_failure_probability=0., rescue_diagnostics={}))
            matched.add(i)
        results += [dict(ev_id=e.id, success=False) for i, e in enumerate(evs) if i not in matched]
        return results


def order_margin_from_booking(q, kind, point, provider):
    if kind == 'FCS':
        return q * (CHARGE_PRICE - PG_PRICE)
    return q * CHARGE_PRICE - (q + distance_km(provider.pos, point) * POWER_UNIT) * RC_PRICE

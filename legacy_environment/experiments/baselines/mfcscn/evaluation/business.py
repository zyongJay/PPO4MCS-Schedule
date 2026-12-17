"""Read-only training KPIs; never enter reward, matching, or PPO targets."""
from __future__ import annotations

import math

from ..environment.physics.config import CHARGE_PRICE, PG_PRICE, RC_PRICE, STEP_DURATION_MIN


def episode_business_metrics(world):
    """Use resolved EVs only for rates/delays and exclude FCS->MCS sales.

    is_charged means matched, NOT physically finished. Delay uses the exact
    timeout counter wait_time_steps * STEP_DURATION_MIN, excluding travel,
    detour and charging estimates booked into total_wait_time_min at matching.
    Order margin is booked at matching time throughout core.py. Operating net
    profit additionally deducts realized reposition/recharge travel, NOT the
    service rendezvous energy already charged to the order margin. Never
    subtract total_cost: it also contains already-accounted service energy
    and battery purchases.
    """
    success = [ev for ev in world.EVs if ev.is_charged]
    failed = [ev for ev in world.EVs if ev.fail_charge]
    resolved = success + failed
    mean_delay = lambda evs: (sum(float(ev.wait_time_steps) * STEP_DURATION_MIN for ev in evs) / len(evs)
                             if evs else math.nan)
    # EV.expense survives finish_charging(), unlike charge_power_kwh. Rebuild
    # exactly the FCS IEV branch's booked margin; total_profit includes MCS
    # recharge sales and cannot be summed directly for this KPI.
    fcs_revenue = sum(float(ev.expense) for ev in success if ev.charge_provider_type == 'FCS')
    mcs_revenue = sum(float(ev.expense) for ev in success if ev.charge_provider_type == 'MCS')
    fcs_profit = fcs_revenue * (CHARGE_PRICE - PG_PRICE) / CHARGE_PRICE
    mcs_profit = sum(float(mcs.total_profit) for mcs in world.MCSs)
    dispatch_kwh = float(getattr(world, 'mcs_dispatch_movement_kwh', 0.0))
    recharge_kwh = float(getattr(world, 'mcs_recharge_travel_kwh', 0.0))
    mobility_cost = (dispatch_kwh + recharge_kwh) * float(RC_PRICE)
    mcs_net_profit = mcs_profit - mobility_cost
    return {
        'charge_success_rate': len(success) / len(resolved) if resolved else math.nan,
        'success_count': len(success), 'failure_count': len(failed),
        'resolved_count': len(resolved), 'no_outcome_count': len(world.EVs) - len(resolved),
        'avg_ev_charging_delay_min': mean_delay(resolved),
        'avg_success_ev_charging_delay_min': mean_delay(success),
        'avg_failed_ev_charging_delay_min': mean_delay(failed),
        'total_ev_charging_delay_min': sum(float(ev.wait_time_steps) * STEP_DURATION_MIN for ev in resolved),
        'mcs_ev_charging_profit': mcs_profit, 'fcs_ev_charging_profit': fcs_profit,
        'total_ev_charging_profit': mcs_profit + fcs_profit,
        # Keep the historical order-margin fields above unchanged. Only these
        # explicitly named fields implement the new operating-net contract.
        'mcs_dispatch_movement_kwh': dispatch_kwh,
        'mcs_recharge_travel_kwh': recharge_kwh,
        'mcs_nonservice_movement_cost': mobility_cost,
        'mcs_ev_charging_net_profit': mcs_net_profit,
        'total_ev_charging_net_profit': mcs_net_profit + fcs_profit,
        'mcs_ev_charging_revenue': mcs_revenue, 'fcs_ev_charging_revenue': fcs_revenue,
        'total_ev_charging_revenue': mcs_revenue + fcs_revenue,
    }

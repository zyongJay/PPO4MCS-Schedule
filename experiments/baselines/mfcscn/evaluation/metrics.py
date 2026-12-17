"""Read-only business metrics: five primary KPIs, profit parts, total MCS cost."""
import math
from ..environment.physics.config import RC_PRICE
from .business import episode_business_metrics

PRIMARY = ('charge_success_rate', 'total_ev_charging_net_profit',
           'avg_ev_charging_delay_min', 'avg_mcs_idle_time_min', 'avg_fcs_idle_time_min')
PROFIT_PARTS = ('mcs_ev_charging_profit', 'fcs_ev_charging_profit', 'mcs_nonservice_movement_cost')
METRICS = (*PRIMARY, 'mcs_cost', *PROFIT_PARTS,
           'success_count', 'failure_count', 'no_outcome_count',
           'mcs_success_count', 'fcs_success_count', 'active_unresolved_count', 'normal_ev_count')
DEFINITIONS = dict(
    charge_success_rate='matched EVs/(matched+failed EVs), including reset matches; physical completion not required',
    total_ev_charging_net_profit='mcs_ev_charging_profit + fcs_ev_charging_profit - mcs_nonservice_movement_cost',
    mcs_ev_charging_profit='MCS booked EV service revenue minus supplied energy and booked service rendezvous energy, valued at RC_PRICE',
    fcs_ev_charging_profit='FCS EV-only booked margin; exclude FCS-to-MCS recharge sales',
    mcs_nonservice_movement_cost='actual MCS repositioning and recharge-travel energy * RC_PRICE',
    avg_ev_charging_delay_min='mean wait_time_steps*5 over matched+failed EVs; exclude travel, detour and charging estimates',
    avg_mcs_idle_time_min='mean accumulated World idle counter per MCS, includes quasi repositioning; excludes service/recharge/broken time',
    avg_fcs_idle_time_min='mean accumulated completely-empty-station time per FCS; all3 slots must be free, EV/MCS reservations occupy slots',
    mcs_cost='sum of actual movement_energy_kwh across all MCS and executed steps * RC_PRICE: service rendezvous + repositioning + recharge travel; no individual cost parts saved',
    mcs_cost_accounting='additional diagnostic, NOT subtracted from net profit again; excludes energy supplied to EVs and battery purchases',
    aggregation='compute each scene first, then equally average100 scenes; population standard deviation across scenes (ddof=0)',
    units='success fraction; money yuan/scene; EV wait min/resolved EV; idle min/MCS or min/FCS')


class MovementCost:
    """Sum actual movement events, including service; never use booked total_cost."""
    def __init__(self):
        self.last_step = 0
        self.value = 0.

    def observe(self, world):
        if world.current_step != self.last_step + 1:
            raise RuntimeError('Missing or duplicate movement accounting step')
        if set(world.mcs_step_events) != {m.id for m in world.MCSs}:
            raise RuntimeError('Incomplete MCS movement events')
        energy = [float(e['movement_energy_kwh']) for e in world.mcs_step_events.values()]
        if any(not math.isfinite(x) or x < 0 for x in energy):
            raise ValueError('Invalid movement energy')
        self.value += sum(energy) * RC_PRICE
        self.last_step = int(world.current_step)


def business_metrics(world, movement):
    final = episode_business_metrics(world)
    if movement.last_step != world.current_step:
        raise RuntimeError('Movement cost horizon mismatch')
    if movement.value + 1e-7 < final['mcs_nonservice_movement_cost']:
        raise RuntimeError('All MCS travel cost is below nonservice travel cost')
    reconstructed = (final['mcs_ev_charging_profit'] + final['fcs_ev_charging_profit']
                     - final['mcs_nonservice_movement_cost'])
    if abs(reconstructed - final['total_ev_charging_net_profit']) > 1e-7:
        raise RuntimeError('Net-profit components do not reconcile')
    final.update(
        avg_mcs_idle_time_min=sum(m.total_idle_time_min for m in world.MCSs) / len(world.MCSs),
        avg_fcs_idle_time_min=sum(f.total_idle_time_min for f in world.FCSs) / len(world.FCSs),
        mcs_cost=movement.value,
        mcs_success_count=sum(e.is_charged and e.charge_provider_type=='MCS' for e in world.EVs),
        fcs_success_count=sum(e.is_charged and e.charge_provider_type=='FCS' for e in world.EVs),
        active_unresolved_count=sum(e.is_active for e in world.EVs),
        normal_ev_count=sum(e.is_normal for e in world.EVs))
    if final['mcs_success_count'] + final['fcs_success_count'] != final['success_count']:
        raise RuntimeError('Provider counts do not reconcile')
    return {k: final[k] for k in METRICS}

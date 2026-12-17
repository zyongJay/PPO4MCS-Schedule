"""Independent reward/credit ledger. No global reward or old reward routing."""
from collections import defaultdict
from dataclasses import dataclass
import math
import lo_bootstrap
import numpy as np
from config import RC_PRICE


@dataclass(frozen=True)
class RewardConfig:
    event_weight: float = .75
    wait_weight: float = .25
    base_credit: float = .2
    marginal_weight: float = .8
    failure_penalty: float = 1.5
    profit_weight: float = .15
    profit_reference: float = 40.
    wait_base: float = .03
    wait_streak: float = .05
    wait_normalizer: float = 10.
    safety_penalty: float = 2.
    responsibility_decay: float = .92
    responsibility_age: int = 12

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in self.__dict__.values()):
            raise ValueError('Invalid reward coefficient')
        if min(self.profit_reference, self.wait_normalizer) <= 0 or not 0 <= self.responsibility_decay <= 1:
            raise ValueError('Invalid reward denominator/decay')


class Ledger:
    """All credited amounts have one source/event and one original Low owner."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.rows = []
        self.known_decisions = set()
        self.last_low = {}
        self._keys = set()
        self.unassigned_cost = 0.
        self.cost_by_kind = defaultdict(float)

    def register(self, decision, mcs):
        if decision in self.known_decisions:
            raise RuntimeError('Duplicate decision ID')
        self.known_decisions.add(decision); self.last_low[mcs] = decision

    def add(self, key, decision, step, kind, *, service=0., failure=0., order_delta=0.,
            operating_cost=0., wait=0., safety=0., detail=None):
        if key in self._keys:
            raise RuntimeError('Duplicate economic/business credit event: ' + str(key))
        if decision not in self.known_decisions:
            raise RuntimeError('Credit without original Low owner')
        self._keys.add(key)
        cfg = self.cfg
        economic = cfg.profit_weight * (order_delta - operating_cost) / cfg.profit_reference
        reward = cfg.event_weight * (service - cfg.failure_penalty * failure + economic) + cfg.wait_weight * wait + safety
        if not math.isfinite(reward):
            raise FloatingPointError('Nonfinite reward')
        row = dict(event_id=str(key), decision_id=int(decision), step=int(step), kind=kind,
            service_credit=float(service), failure_credit=float(failure), order_margin_delta=float(order_delta),
            operating_cost=float(operating_cost), wait_auxiliary=float(wait), safety_auxiliary=float(safety),
            service_reward=cfg.event_weight * service, failure_reward=-cfg.event_weight * cfg.failure_penalty * failure,
            economic_reward=cfg.event_weight * economic, wait_reward=cfg.wait_weight * wait,
            reward=float(reward), detail=detail or {})
        self.rows.append(row)
        return row

    def service(self, record, step):
        # No hidden "marginal>0" gate: participation and marginality are explicit.
        cfg = self.cfg
        credit = cfg.base_credit * record['participation'] + cfg.marginal_weight * record['marginal_credit']
        return self.add(('allocation', step, record['mcs_id']), record['decision_id'], step, 'service',
            service=credit, order_delta=record['order_margin_delta'], detail=record)

    def movement(self, mcs_id, energy, step, kind, decision=None):
        cost = max(float(energy), 0.) * RC_PRICE
        self.cost_by_kind[kind] += cost
        owner = self.last_low.get(mcs_id) if decision is None else decision
        if cost <= 0:
            return
        if owner not in self.known_decisions:
            self.unassigned_cost += cost
            return
        self.add(('movement', step, mcs_id), owner, step, kind, operating_cost=cost)

    def wait(self, mcs_id, decision, step, voluntary, forced, streak):
        if forced or not voluntary:
            return
        cfg = self.cfg
        penalty = -cfg.wait_base - cfg.wait_streak * min(max(streak, 0) / cfg.wait_normalizer, 1.)
        self.add(('wait', step, mcs_id), decision, step, 'wait', wait=penalty)

    def safety(self, mcs_id, decision, step, broken, stranded):
        if not (broken or stranded):
            return
        # Direct Low causes only; do not fabricate ownership for fixed High.
        if decision in self.known_decisions:
            self.add(('safety', step, mcs_id), decision, step, 'safety', safety=-self.cfg.safety_penalty,
                     detail=dict(broken=bool(broken), energy_stranded=bool(stranded)))

    def failed(self, ev_id, history, step):
        cfg = self.cfg
        if not history or step - history['step'] > cfg.responsibility_age:
            return 0.
        age = max(step - history['step'], 0)
        total = 0.
        for decision, weight in history['weights'].items():
            if decision not in self.known_decisions:
                raise RuntimeError('Failure refers to unknown history')
            credit = float(weight) * cfg.responsibility_decay ** age
            total += credit
            self.add(('failure', ev_id, decision), decision, step, 'failure', failure=credit,
                     detail=dict(ev_id=int(ev_id), opportunity_step=int(history['step']), age=age))
        if total > 1 + 1e-9:
            raise RuntimeError('Failure responsibility budget exceeded')
        return total

"""Independent fixed-High collector engine; original physical step order."""
from dataclasses import dataclass
import lo_bootstrap
import numpy as np
from config import (MAX_SERVE_OPTION_STEPS, MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS,
                    POWER_UNIT)
from core import EV, MCS
from matching import RechargeMatcher, check_hard_constraints
from node_features_v15 import OptimizedObservationBuilder
from observation import MCS_STAY_CANDIDATE_ID
from serve_history_v15 import FixedHighPhase, advance_phase, phase_end_reason
from metrics_v15_xorsgcn import episode_business_metrics
from world import World
from lo_matching import LocalMatcher, distance_km
from lo_reward import Ledger


class NoLegacyReward:
    """World's compatibility queries only; no old reward/teacher computation."""
    @staticmethod
    def compute_mcs_spatial_features(*args):
        return dict(attraction=0., immediate_iev_demand=0., mcs_competition=0.,
                    fcs_competition=0., competition=0., potential=0.)

    @staticmethod
    def compute_low_spatial_features(*args):
        return dict(attraction=0., immediate_iev_attraction=0., mcs_competition=0.,
                    fcs_competition=0., desirability=0.)

    @staticmethod
    def compute_best_available_serve_potential(*args):
        return 0.

    @staticmethod
    def compute_failure_responsibility_weights(*args):
        return {}  # Own formally feasible opportunity history below.

    @staticmethod
    def compute_success_credit(weight):
        return .2 + .8 * float(np.clip(weight, 0., 1.))  # Compatibility metadata only.


@dataclass
class Prepared:
    actions: list
    observations: list
    mcs_ids: list
    action_indices: list
    selected: list
    log_probs: list
    values: list
    global_state: np.ndarray
    context: np.ndarray


def high_mode(mcs, context):
    serve, recharge = np.asarray(context['high_action_mask'], bool)[:2]
    if not (serve or recharge):
        raise RuntimeError('No feasible fixed-High mode')
    return 'Recharge' if recharge and (not serve or mcs.remain < 40.) else 'Serve'


class Engine:
    def __init__(self, seed, horizon, reward_config):
        lo_bootstrap.simulator_cwd()
        self.seed, self.horizon = int(seed), int(horizon)
        self.world = World(seed, verbose=False)
        self.world.reward_builder = NoLegacyReward()
        self.matcher = LocalMatcher(); self.world.immediate_matcher = self.matcher
        self.world.obs_builder = OptimizedObservationBuilder(self.world)
        # Each scene constructs a fresh World; retain its initial positions/energy.
        # self.world.reset_world()
        self.world.obs_builder.invalidate()
        self.world.match_and_get_neibor()
        self.initial = episode_business_metrics(self.world)
        self.current = self.initial
        self.ledger = Ledger(reward_config)
        self.phases, self.closed_phases = {}, {}
        self.next_phase = 1
        self.recharge_matcher = RechargeMatcher()
        self.opportunities = {}
        self.business_events = []
        self.business_keys = set()

    @property
    def step(self):
        return int(self.world.current_step)

    def context(self):
        n = len(self.world.EVs)
        return np.asarray([(self.horizon - self.step) / self.horizon,
            self.current['success_count'] / n, self.current['failure_count'] / n,
            self.current['total_ev_charging_net_profit'] / 8000,
            sum(e.need_charge and not e.is_charged and not e.fail_charge for e in self.world.EVs) / n], np.float32)

    def prepare(self, agent, *, greedy=False):
        world, builder = self.world, self.world.obs_builder
        actors = list(world.agents)
        mcss = [m for m in actors if isinstance(m, MCS)]
        for m in mcss:
            if m.id not in self.phases:
                self.phases[m.id] = FixedHighPhase(self.next_phase, high_mode(m, builder.high_context(m)))
                self.next_phase += 1
        builder.set_decision_context(self.phases)
        serving = [m for m in mcss if self.phases[m.id].mode == 'Serve']
        observations = [builder.obs_mcs(m) for m in serving]
        state, context = builder.global_state().copy(), self.context()
        uniforms = [float(np.random.default_rng(np.random.SeedSequence([self.seed, self.step, int(m.id), 0])).random()) for m in serving]
        choices, logs, values = agent.decide(observations, state, context, uniforms, greedy=greedy)
        lookup = {m.id: (o, a) for m, o, a in zip(serving, observations, choices)}
        requests = [m for m in mcss if self.phases[m.id].mode == 'Recharge']
        matches = self.recharge_matcher.match_all(requests, world.FCSs)
        matched = {r['mcs_id'] for r in matches if r.get('success')}
        for key in matched:
            self.phases[key].recharge_matched = True
        evs = {e.id: e for e in world.EVs}
        actions, action_indices = [], []
        for actor in actors:
            if isinstance(actor, EV):
                point = actor.track[actor.track_index + 1] if actor.track_index + 1 < len(actor.track) else actor.pos
                actions.append(dict(target_pos=[float(x) for x in point])); continue
            phase = self.phases[actor.id]
            if phase.mode == 'Recharge':
                actions.append(dict(mode='Recharge' if actor.id in matched else 'Wait', requested_mode='Recharge',
                    recharge_matched=actor.id in matched, high_action_mask=builder.high_context(actor)['high_action_mask'].tolist(),
                    high_option_id=phase.option_id,
                    target_pos=list(actor.current_target_pos if actor.id in matched else actor.pos)))
                continue
            obs, choice = lookup[actor.id]
            candidate = int(obs['candidate_ids'][choice]); stay = candidate == MCS_STAY_CANDIDATE_ID
            has_candidate = bool(obs['quasi_candidate_count'])
            phase.no_candidate_replans = 0 if has_candidate else phase.no_candidate_replans + 1
            decision = self.step * 1000 + int(actor.id)
            self.ledger.register(decision, int(actor.id))
            action_indices.append(len(actions))
            actions.append(dict(mode='Serve', requested_mode='Serve', recharge_matched=False,
                high_action_mask=obs['high_action_mask'].tolist(),
                target_pos=list(actor.pos if stay else evs[candidate].pos),
                low_decision_id=decision, serve_option_id=phase.option_id,
                high_option_id=phase.option_id, low_candidate_id=candidate, low_stay_selected=stay,
                low_forced_stay=stay and not has_candidate, has_quasi_candidate=has_candidate,
                low_candidate_priority_reward=0.))
        return Prepared(actions, observations, [m.id for m in serving], action_indices,
                        choices, logs, values, state, context)

    def capture_opportunities(self, actions):
        # Quasi opportunities are retained as in outcome, but only an actual
        # later EV failure can trigger penalties. Formal feasibility is reused.
        acting = {a['low_decision_id']: (m, a) for m, a in zip(self.world.agents, actions)
                  if isinstance(m, MCS) and a.get('requested_mode') == 'Serve'}
        for ev in self.world.EVs:
            if not ev.is_active:
                continue
            weights = {}
            for decision, (m, action) in acting.items():
                legal, _ = check_hard_constraints(ev, 'MCS', m, self.world.FCSs)
                if not legal:
                    continue
                # A real legal pre-action opportunity, not a guarantee that
                # this action caused failure. Keep that proxy explicit.
                weights[decision] = float(np.exp(-distance_km(ev.pos, m.pos) / 1.5))
            total = sum(weights.values())
            if total:
                self.opportunities[int(ev.id)] = dict(step=self.step,
                    weights={int(d): w / total for d, w in weights.items()})

    def execute(self, prepared):
        world = self.world; step = self.step
        previous = {m.id: (list(m.pos), m.is_task, m.is_recharging) for m in world.MCSs}
        previous_failed = {e.id: bool(e.fail_charge) for e in world.EVs}
        costs_before = (world.mcs_dispatch_movement_kwh, world.mcs_recharge_travel_kwh)
        previous_phases = {key: phase.option_id for key, phase in self.phases.items()}
        self.capture_opportunities(prepared.actions)
        world.update(prepared.actions)
        movement = []
        for m in world.MCSs:
            point, was_task, was_recharge = previous[m.id]
            if was_task or m.is_task:
                continue  # Service meeting energy is already in order margins.
            energy = distance_km(point, m.pos) * POWER_UNIT
            kind = 'recharge_movement' if was_recharge or m.is_recharging else 'dispatch_movement'
            movement.append((m.id, energy, kind))
        # Independent physical-account check: actual movement, not prebooked
        # total_cost/battery purchase/service energy (which would double-count).
        measured = sum(e for _, e, _ in movement)
        delta = world.mcs_dispatch_movement_kwh + world.mcs_recharge_travel_kwh - sum(costs_before)
        if abs(measured - delta) > 1e-9:
            raise RuntimeError('Operating movement ledger differs from physical KPI')
        for mcs, energy, kind in movement:
            self.ledger.movement(mcs, energy, step, kind)
        for m in world.MCSs:
            event = world.mcs_step_events[m.id]
            decision = int(event['low_decision_id'])
            if event['requested_mode'] == 'Serve' and decision in self.ledger.known_decisions:
                self.ledger.wait(m.id, decision, step, event['voluntary_wait'], event['forced_wait'],
                                 event['consecutive_voluntary_wait_steps'])
                self.ledger.safety(m.id, decision, step, event['newly_broken'], event['newly_energy_stranded'])
        world.step_finish(); world.match_and_get_neibor()
        for row in self.matcher.business_events:
            self._business('success', row['ev_id'], step, row)
        for record in self.matcher.contributions:
            self.ledger.service(record, step)
        for ev in world.EVs:
            if ev.fail_charge and not previous_failed[ev.id]:
                credit = self.ledger.failed(int(ev.id), self.opportunities.get(int(ev.id)), step)
                self._business('failure', ev.id, step, dict(responsibility_budget=credit))
        by_id = {m.id: m for m in world.MCSs}
        for key, phase in self.phases.items():
            advance_phase(phase, by_id[key])
        ended = []
        for key, phase in self.phases.items():
            mcs = by_id[key]
            reason = phase_end_reason(phase, mcs, max_serve_steps=MAX_SERVE_OPTION_STEPS,
                max_no_candidate_replans=MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS)
            if reason is None and phase.mode == 'Serve' and mcs.is_idle:
                reason = phase_end_reason(phase, mcs, max_serve_steps=MAX_SERVE_OPTION_STEPS,
                    max_no_candidate_replans=MAX_CONSECUTIVE_NO_CANDIDATE_LOW_REPLANS,
                    recharge_only=world.obs_builder.high_context(mcs)['high_recharge_only'])
            if reason is not None:
                ended.append(key)
        for key in ended:
            self.closed_phases[previous_phases[key]] = self.step
            del self.phases[key]
        self.current = episode_business_metrics(world)
        return self.step >= self.horizon or world.get_done()

    def _business(self, kind, ev_id, step, details):
        key = (kind, int(ev_id))
        if key in self.business_keys:
            raise RuntimeError('Duplicate EV outcome')
        self.business_keys.add(key)
        record = dict(details)
        record.update(kind=kind, ev_id=int(ev_id), step=step)
        self.business_events.append(record)

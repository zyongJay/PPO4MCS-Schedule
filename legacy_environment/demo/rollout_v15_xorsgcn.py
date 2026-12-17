"""Observed success labels for Low decisions, isolated from baseline buffers."""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import defaultdict
import math

import numpy as np
import torch

from rollout import LowServeRolloutBuffer
from reward import MCS_SUCCESS_BASE_CREDIT, MCS_SUCCESS_RESCUE_CREDIT


@dataclass(frozen=True)
class SuccessEvent:
    decision_id: int
    step: int
    ev_id: int
    credit: float


@dataclass(frozen=True)
class SuccessTarget:
    value: float
    observed: bool


def build_success_targets(transitions, decision_steps, events, gamma=0.99):
    """Propagate realized service credit backward only within one High Serve.

    Simulator success means the existing MCS charging-start event, not a new
    definition of charging completion. A High Serve can match at most one EV.
    Unfinished/censored Serve groups without success are unknown, not failures.
    """
    if not 0 < gamma <= 1:
        raise ValueError('success discount must be in (0, 1]')
    by_id = {t.decision_id: t for t in transitions}
    if len(by_id) != len(transitions):
        raise ValueError('duplicate Low decision ID')
    groups = defaultdict(list)
    for t in transitions:
        if t.decision_id not in decision_steps:
            raise ValueError(f'missing decision start step: {t.decision_id}')
        groups[(t.mcs_id, t.serve_option_id)].append(t)
    group_events = {}
    seen_ev = set()
    credit_scale = MCS_SUCCESS_BASE_CREDIT + MCS_SUCCESS_RESCUE_CREDIT
    for event in events:
        if event.decision_id < 0:
            continue  # FCS / initial automatic service has no learned action.
        if event.decision_id not in by_id:
            raise ValueError(f'success refers to absent Low decision {event.decision_id}')
        t = by_id[event.decision_id]
        key = (t.mcs_id, t.serve_option_id)
        if event.ev_id in seen_ev or key in group_events:
            raise ValueError('duplicate success EV or multiple successes in one Serve')
        if not math.isfinite(event.credit) or not 0 <= event.credit <= credit_scale:
            raise ValueError('success credit outside normalized target range')
        if event.step < decision_steps[event.decision_id]:
            raise ValueError('success precedes its attributed decision')
        seen_ev.add(event.ev_id)
        group_events[key] = event
    result = {}
    for key, items in groups.items():
        event = group_events.get(key)
        closed = any(t.terminal for t in items) and not any(t.truncated for t in items)
        for t in items:
            born = decision_steps[t.decision_id]
            # No future success can be assigned to an action born after success.
            if event is not None and born > event.step:
                raise ValueError('Low decision born after its Serve already succeeded')
            value = (event.credit / credit_scale * gamma ** (event.step - born)
                     if event is not None else 0.0)
            result[t.decision_id] = SuccessTarget(value, event is not None or closed)
    return result


class XorSGCNRolloutBuffer(LowServeRolloutBuffer):
    """Adds tiny outcome metadata; retains shared graph snapshot storage."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.success_targets = {}

    def extend_completed(self, other):
        ids = {t.decision_id for t in other.transitions}
        if ids != set(other.success_targets):
            raise ValueError('all collected Low decisions require success annotations')
        if set(self.success_targets).intersection(ids):
            raise ValueError('duplicate auxiliary decision IDs')
        if self.share_low_graph_snapshots and other.share_low_graph_snapshots:
            if other.open_options or other.pending_transition_by_mcs:
                raise RuntimeError('cannot merge unfinished Low rollout')
            if self.low_self_state_shared_prefix_dim != other.low_self_state_shared_prefix_dim:
                raise ValueError('shared graph local prefix sizes differ')
            if not other._returns_ready:
                other.compute_returns_and_advantages()
            # Import each unique graph once, not materialize/hash one full
            # snapshot for each decision. No episode buffer must stay alive.
            graph_ids = {}
            for item in other.transitions:
                if item.shared_state_id not in graph_ids:
                    suffix = other._shared_state_suffixes[item.shared_state_id]
                    _, graph_id = self._store_low_self_state(np.concatenate((
                        np.zeros(self.low_self_state_shared_prefix_dim, np.float32), suffix)))
                    graph_ids[item.shared_state_id] = graph_id
                stored = replace(item, low_self_state=item.low_self_state.copy(),
                                 shared_state_id=graph_ids[item.shared_state_id])
                self.transitions.append(stored)
                self._transition_by_decision[stored.decision_id] = stored
            self.delayed_event_count += other.delayed_event_count
            self._returns_ready = True
        else:
            super().extend_completed(other)
        self.success_targets.update(other.success_targets)

    def as_tensors(self, device):
        result = super().as_tensors(device)
        if {t.decision_id for t in self.transitions} != set(self.success_targets):
            raise ValueError('missing or stale Low success annotations')
        targets = [self.success_targets[t.decision_id] for t in self.transitions]
        result['success_targets'] = torch.tensor([t.value for t in targets],
                                                 device=device, dtype=torch.float32)
        result['success_mask'] = torch.tensor([t.observed for t in targets],
                                              device=device, dtype=torch.bool)
        return result

    def as_training_tensors(self, device):
        """Keep one CPU tensor per graph; reconstruct only requested chunks."""
        if torch.device(device).type != 'cpu':
            raise ValueError('compact XOR rollout is intentionally CPU-resident')
        if not self.share_low_graph_snapshots:
            return self.as_tensors(device)
        if not self.transitions:
            raise RuntimeError('Low rollout is empty')
        if not self._returns_ready:
            self.compute_returns_and_advantages()
        if set(self.success_targets) != {t.decision_id for t in self.transitions}:
            raise ValueError('missing Low success annotations')
        # Do not call super().as_tensors(): it expands every graph in RAM.
        result = {
            'low_self_states': SharedGraphRows(self),
            'low_candidates': torch.from_numpy(np.stack([t.low_candidates for t in self.transitions])),
            'low_masks': torch.from_numpy(np.stack([t.low_mask for t in self.transitions])),
            'global_states': torch.from_numpy(np.stack([t.global_state for t in self.transitions])),
        }
        for key, field, dtype in (
            ('low_actions', 'low_action', torch.long),
            ('old_low_log_probs', 'low_log_prob', torch.float32),
            ('advantages', 'advantage', torch.float32),
            ('returns', 'return_target', torch.float32)):
            result[key] = torch.tensor([getattr(t, field) for t in self.transitions], dtype=dtype)
        labels = [self.success_targets[t.decision_id] for t in self.transitions]
        result['success_targets'] = torch.tensor([t.value for t in labels], dtype=torch.float32)
        result['success_mask'] = torch.tensor([t.observed for t in labels], dtype=torch.bool)
        return result


class SharedGraphRows:
    """CPU-only indexable table compatible with the microbatch PPO reader."""

    def __init__(self, buffer):
        self.prefixes = torch.from_numpy(np.stack([t.low_self_state for t in buffer.transitions]))
        self.graphs = torch.from_numpy(np.stack(buffer._shared_state_suffixes))
        self.ids = torch.tensor([t.shared_state_id for t in buffer.transitions], dtype=torch.long)

    def __getitem__(self, indices):
        return torch.cat((self.prefixes[indices], self.graphs[self.ids[indices]]), dim=-1)

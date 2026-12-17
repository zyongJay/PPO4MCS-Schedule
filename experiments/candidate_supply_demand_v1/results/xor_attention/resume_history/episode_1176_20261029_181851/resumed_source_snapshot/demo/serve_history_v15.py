"""Pure fixed-High clock/boundary rules shared by training and feature-v2 eval.

Duration counts elapsed environment steps, including time spent travelling or
charging without a policy decision. This module never constructs an environment.
"""
from dataclasses import dataclass


@dataclass
class FixedHighPhase:
    option_id: int
    mode: str
    duration: int = 0
    task_started: bool = False
    recharge_matched: bool = False
    no_candidate_replans: int = 0


def advance_phase(phase, mcs, steps=1):
    if steps < 0:
        raise ValueError('High phase clock cannot move backwards')
    phase.duration += steps
    phase.task_started |= bool(mcs.is_task) and phase.mode == 'Serve'


def phase_end_reason(phase, mcs, *, max_serve_steps, max_no_candidate_replans,
                     recharge_only=False):
    """Return the collector's existing rule, in the same priority order."""
    if mcs.is_broken or mcs.is_energy_stranded:
        return 'terminal'
    if phase.mode == 'Recharge':
        return 'recharge_completed' if phase.recharge_matched and mcs.is_idle else None
    if phase.task_started and mcs.is_idle:
        return 'serve_completed'
    if phase.duration >= max_serve_steps:
        return 'serve_timeout_after_match' if phase.task_started else 'serve_timeout_before_match'
    if not phase.task_started and phase.no_candidate_replans >= max_no_candidate_replans:
        return 'no_candidate_replans'
    if mcs.is_idle and recharge_only:
        return 'recharge_only'
    return None


def phases_for_readout(phases, mcs_by_id, *, max_serve_steps, max_no_candidate_replans,
                       recharge_only_ids=()):
    """History visible at the next policy frontier, including a time-limit bootstrap.

Ended phases are absent, so the raw builder reads zero history just as for a
new phase. Do not mutate rollout phases/termination labels at a truncation.
"""
    return {key: phase for key, phase in phases.items() if phase_end_reason(
        phase, mcs_by_id[key], max_serve_steps=max_serve_steps,
        max_no_candidate_replans=max_no_candidate_replans,
        recharge_only=key in recharge_only_ids) is None}

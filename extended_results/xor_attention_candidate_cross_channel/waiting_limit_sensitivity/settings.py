"""Isolated evaluation settings; do not change shared simulation/training files."""
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parent
MODEL = CODE.parent
sys.path.insert(0, str(MODEL))
from protocol import (ROOT, CHECKPOINT, SEEDS, HORIZON, now, sha, verify_sources,
                      read_csv, write_csv, write_json, summarize, directory)

MCS_COUNTS = (10, 20, 30, 40, 50)
DELAYS = (10, 15, 20, 25, 30)
EVS = 300


def result_directory(mcs, delay):
    return CODE / f'result_5_{mcs}_{EVS}_delay_{delay}'


def source_paths():
    return sorted([*CODE.glob('*.py'), MODEL / 'protocol.py', MODEL / 'plot_results.py',
                   MODEL / 'mcs_extension/evaluate_scale.py',
                   MODEL / 'mcs_extension/paired_world.py'])


def set_deadline(minutes):
    """The original predicate is wait_steps > threshold, not >= threshold.

    Freeze config and all policy feature scales. Change only the runtime EV
    timeout and matching diagnostic horizons in this isolated interpreter.
    """
    import config
    import core
    import matching
    import node_features_v15 as features
    from copy import deepcopy
    from experiments.local_outcome_v1 import lo_matching
    if minutes not in DELAYS or config.STEP_DURATION_MIN != 5:
        raise ValueError('Unsupported exact discrete-time deadline')
    before = deepcopy(features.OPTIMIZED_SCHEMA)
    frozen = (config.MAX_WAIT_TIME_STEPS, config.MAX_CHARGE_PER_SESSION_KWH,
              core.MAX_CHARGE_PER_SESSION_KWH, matching.MAX_CHARGE_PER_SESSION_KWH,
              features.MAX_WAIT_TIME_STEPS, features.TIME_REFERENCE_MIN)
    if frozen != (4, 40, 40, 40, 4, 20):
        raise ValueError('Historical charge cap or feature scales changed: ' + str(frozen))
    threshold = minutes // config.STEP_DURATION_MIN - 1
    core.MAX_WAIT_TIME_STEPS = threshold
    matching.MAX_WAIT_TIME_STEPS = threshold
    lo_matching.MAX_WAIT_TIME_STEPS = threshold
    if features.OPTIMIZED_SCHEMA != before:
        raise ValueError('Deadline sweep changed the policy schema')
    return dict(maximum_charging_delay_min=minutes, step_duration_min=5,
                runtime_timeout_threshold=threshold, timeout_condition='wait_time_steps > threshold',
                original_actual_timeout_min=25, original_config_wait_steps=4,
                max_charge_per_session_kwh=40, policy_wait_scale_steps=5,
                policy_time_reference_min=20, feature_schema_unchanged=True,
                scope='unmatched IEV waiting only; not travel or physical charging duration',
                low_battery_failure_unchanged=True, process_local_only=True)


def check_timeout(minutes):
    """Exercise the unmodified EV method on both sides of every boundary."""
    import core
    ev = core.EV(999, [0., 0.], 5., 100.)
    ev.need_power = 20.
    ev.need_charge = True
    ev.wait_time_steps = 0
    ev.fail_charge = False
    ev.total_wait_time_min = 0.
    for step in range(1, minutes // 5 + 1):
        ev.set_charge()
        if bool(ev.fail_charge) != (step * 5 == minutes):
            raise AssertionError('Timeout boundary mismatch')
        if ev.wait_time_steps != step or ev.total_wait_time_min != step * 5:
            raise AssertionError('Waiting accounting mismatch')
    low = core.EV(998, [0., 0.], 5., 100.)
    low.remain = .5
    low.need_charge = True
    low.wait_time_steps = 0
    low.set_charge()
    if not low.fail_charge:
        raise AssertionError('Low-battery failure was altered')
    return dict(passed=True, timeout_at_min=minutes, no_timeout_before_boundary=True,
                early_low_battery_failure_preserved=True)

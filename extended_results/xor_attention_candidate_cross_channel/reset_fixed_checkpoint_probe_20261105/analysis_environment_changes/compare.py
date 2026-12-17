"""Compare paired seeds, adding a corrected-reset/retained-energy-draw control.

A: historical mismatched reset. B: corrected reset, second energy draw kept.
C: current constructor-initialized scene, no second reset. Frozen Best880 in all.
Only this new analysis directory is written.
"""
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
ROOT = PROBE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/reset-fixed-comparison-mpl')
SEEDS = (4100, 4101, 4102, 4103, 4104)
METRICS = ('charge_success_rate', 'total_ev_charging_net_profit',
    'avg_ev_charging_delay_min', 'avg_mcs_idle_time_min', 'avg_fcs_idle_time_min',
    'avg_mcs_movement_cost', 'mcs_cost', 'avg_mcs_ev_charging_revenue',
    'mcs_ev_charging_profit', 'mcs_ev_charging_net_profit', 'fcs_ev_charging_profit',
    'mcs_nonservice_movement_cost', 'success_count', 'failure_count', 'resolved_count',
    'no_outcome_count', 'normal_ev_count', 'mcs_success_count', 'fcs_success_count',
    'initial_energy_mean_kwh', 'initial_energy_std_kwh', 'avg_ev_detour_distance_km')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    historical_path = PROBE.parent / 'metrics_v2/cells/ev300_mcs10_mean40_std16_wait20_low10/scenarios.csv'
    current_path = PROBE / 'results/scenarios.csv'
    events_path = PROBE / 'results/matching_events.csv'
    output = HERE / 'results'
    output.mkdir(exist_ok=False)
    historical = {int(r['scenario_seed']): r for r in read_csv(historical_path)}
    current = {int(r['seed']): r for r in read_csv(current_path) if r['deterministic_repeat'] == 'False'}
    current_events = read_csv(events_path)
    assert set(current) == set(SEEDS)
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in (historical_path, current_path, events_path)}

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    from experiments.candidate_cross_channel_v1 import inference, train
    import lo_env
    from core import EV, euclidean_distance
    from world import World
    from config import CHARGE_PRICE, PG_PRICE
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics
    assert train.base.collect.__globals__['Engine'] is lo_env.Engine
    registry = json.loads((ROOT / 'extended_results/compared_models_checkpoints/manifest.json').read_text())
    entry = next(e for e in registry['checkpoints'] if e['display_name'] == 'XORSGAT')
    assert sha(entry['checkpoint']) == entry['checkpoint_sha256']
    policy, metadata = inference.InferenceAgent.load(entry['checkpoint'], 'cpu')
    assert metadata['episode'] == 880
    state_before = {k: v.detach().clone() for k, v in policy.actor.state_dict().items()}
    os.chdir(ROOT / 'demo')
    geometry_path = ROOT / 'extended_results/evaluation_v2/detour.py'
    spec = importlib.util.spec_from_file_location('comparison_geometry', geometry_path)
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)

    class Adapter:
        def decide(self, observations, state, context, uniforms, *, greedy=False):
            assert greedy
            choices = policy.choose_with_context(observations, context)
            return choices, [0.] * len(choices), [0.] * len(choices)

    class CorrectedResetWorld(World):
        def __init__(self, seed=42, verbose=True):
            super().__init__(seed, verbose)
            # Controlled alternative protocol: repair routes but keep the same
            # second energy draw as historical reset, before initial matching.
            self.reset_world()

    active, all_events, control = {}, [], {}
    original_target = EV.set_target

    def capture(ev, obj, provider_id, provider_type, point, power, minutes, legacy):
        onward = ev.track[min(ev.track_index + 1, len(ev.track) - 1)]
        actual = geometry.geometric_detour_km(ev.pos, point, onward, euclidean_distance)
        gap = euclidean_distance(*ev.pos, *ev.track[ev.track_index]) / 1000.
        result = original_target(ev, obj, provider_id, provider_type, point, power, minutes, legacy)
        active['events'].append(dict(seed=active['seed'], step=active['step'], ev_id=ev.id,
            provider_type=provider_type, booked_charge_kwh=float(power),
            legacy_detour_km=float(legacy), actual_detour_km=actual,
            position_track_gap_km=gap))
        return result

    def enrich(row, events):
        result = {k: float(v) for k, v in row.items() if k in METRICS}
        result['avg_mcs_movement_cost'] = float(row['mcs_cost']) / 10
        result['mcs_ev_charging_net_profit'] = float(row['mcs_ev_charging_profit']) - float(row['mcs_nonservice_movement_cost'])
        result['resolved_count'] = float(row['success_count']) + float(row['failure_count'])
        if events is not None:
            result['avg_mcs_ev_charging_revenue'] = sum(float(e['booked_charge_kwh']) * CHARGE_PRICE
                                                      for e in events if e['provider_type'] == 'MCS') / 10
            reconstructed_fcs = sum(float(e['booked_charge_kwh']) * (CHARGE_PRICE - PG_PRICE)
                                    for e in events if e['provider_type'] == 'FCS')
            assert math.isclose(reconstructed_fcs, result['fcs_ev_charging_profit'], abs_tol=1e-7, rel_tol=0)
        return result

    with patch.object(lo_env, 'World', CorrectedResetWorld), patch.object(EV, 'set_target', capture):
        for seed in SEEDS:
            active.clear()
            active.update(seed=seed, step=0, events=[])
            started = time.perf_counter()
            engine = lo_env.Engine(seed, 200, train.Config().reward)
            energy = [float(e.remain) for e in engine.world.EVs]
            mean, std = statistics.fmean(energy), statistics.pstdev(energy)
            assert math.isclose(mean, float(historical[seed]['initial_energy_mean_kwh']), abs_tol=1e-10)
            assert math.isclose(std, float(historical[seed]['initial_energy_std_kwh']), abs_tol=1e-10)
            movement = MovementCost()
            for _ in range(200):
                prepared = engine.prepare(Adapter(), greedy=True)
                active['step'] = engine.step + 1
                done = engine.execute(prepared)
                movement.observe(engine.world)
                if done:
                    break
            assert engine.step == 200
            events = active['events']
            values = dict(business_metrics(engine.world, movement),
                          initial_energy_mean_kwh=mean, initial_energy_std_kwh=std,
                          avg_ev_detour_distance_km=statistics.fmean(e['actual_detour_km'] for e in events))
            values = enrich(values, events)
            assert len(events) == int(values['success_count'])
            assert all(e['position_track_gap_km'] == 0 and abs(e['legacy_detour_km'] - e['actual_detour_km']) < 1e-8 for e in events)
            control[seed] = values
            all_events.extend(events)
            write_csv(output / 'reset_only_scenarios.csv', [dict(seed=s, **control[s]) for s in control])
            write_csv(output / 'reset_only_matching_events.csv', all_events)
            print(json.dumps(dict(seed=seed, steps=200, seconds=time.perf_counter() - started,
                  success_rate=values['charge_success_rate'], profit=values['total_ev_charging_net_profit'],
                  normal_EV=values['normal_ev_count'])), flush=True)

    groups = {'A_historical': {}, 'B_corrected_reset': control, 'C_current_no_reset': {}}
    for seed in SEEDS:
        groups['A_historical'][seed] = enrich(historical[seed], None)
        row = dict(current[seed], avg_ev_detour_distance_km=current[seed]['actual_position_avg_ev_detour_km'])
        events = [e for e in current_events if e['run_id'] == row['run_id']]
        groups['C_current_no_reset'][seed] = enrich(row, events)
    pairs, summaries = [], []
    for metric in METRICS:
        av = [groups['A_historical'][s][metric] for s in SEEDS]
        bv = [groups['B_corrected_reset'][s][metric] for s in SEEDS]
        cv = [groups['C_current_no_reset'][s][metric] for s in SEEDS]
        a, b, c = map(statistics.fmean, (av, bv, cv))
        deltas = [z - x for x, z in zip(av, cv)]
        summaries.append(dict(metric=metric, historical_mean=a, corrected_reset_mean=b, current_mean=c,
            total_delta_C_minus_A=c-a, total_change_percent=(c-a)/a*100 if a else None,
            route_fix_delta_B_minus_A=b-a, skip_resampling_delta_C_minus_B=c-b,
            increased_scenes=sum(d > 1e-8 for d in deltas), decreased_scenes=sum(d < -1e-8 for d in deltas),
            min_per_scene_total_delta=min(deltas), max_per_scene_total_delta=max(deltas)))
        for seed, x, y, z in zip(SEEDS, av, bv, cv):
            pairs.append(dict(seed=seed, metric=metric, historical=x, corrected_reset=y, current=z,
                              total_delta=z-x, route_fix_delta=y-x, skip_resampling_delta=z-y))
    write_csv(output / 'metric_summary.csv', summaries)
    write_csv(output / 'paired_metric_changes.csv', pairs)
    write_json(output / 'metric_summary.json', summaries)
    assert all(torch.equal(value, policy.actor.state_dict()[key]) for key, value in state_before.items())
    assert sha(entry['checkpoint']) == entry['checkpoint_sha256']
    assert all(sha(ROOT / rel) == digest for rel, digest in inputs.items())
    write_json(output / 'completed.json', dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        protocol_groups=list(groups), seeds=list(SEEDS), scenes_per_group=5, control_steps_per_scene=200,
        total_new_control_runs=5, actor_and_checkpoint_unchanged=True, input_data_unchanged=True,
        checkpoint_sha256=entry['checkpoint_sha256'], input_sha256=inputs,
        historical_initial_energy_statistics_reproduced=True, mcs_revenue_derivation='sum MCS booked_charge_kwh * CHARGE_PRICE / 10',
        charge_price=CHARGE_PRICE, evaluator_sha256=sha(__file__),
        interpretation='Sequential paired comparisons: B-A retains reset energy sampling; C-B skips it after route correction. Small-sample environment-protocol effects, not retrained-model gains.',
        files_sha256={p.name: sha(p) for p in output.iterdir() if p.is_file()}))
    print('COMPLETE', flush=True)
    for s in summaries:
        print(json.dumps(s), flush=True)


if __name__ == '__main__':
    main()

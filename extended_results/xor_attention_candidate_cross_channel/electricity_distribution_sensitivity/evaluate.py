"""One fresh-process mean/deviation cell, recording all business metrics."""
import argparse
import json
import math
import sys
import time

sys.dont_write_bytecode = True
from settings import (CODE, ROOT, MODEL, EPISODE, CHECKPOINT, CHECKPOINT_SHA256,
                      REFERENCE, SEEDS, HORIZON, MEANS, DEVIATIONS, COUNTS,
                      directory, now, sha, verify_sources, read_csv, write_csv,
                      write_json, source_paths, load_policy)


def aggregate(rows, metrics):
    import numpy as np
    summary = {k: rows[0][k] for k in ('policy', 'checkpoint_kind', 'checkpoint_episode',
               'num_ev', 'num_mcs', 'num_fcs', 'ev_energy_mean_kwh', 'ev_energy_std_kwh')}
    summary['scenarios'] = len(rows)
    for name in metrics:
        values = [float(row[name]) for row in rows if row[name] is not None]
        summary[name] = float(np.mean(values)) if values else None
        summary[name + '_std_across_scenarios'] = float(np.std(values)) if values else None
        summary[name + '_valid_scenarios'] = len(values)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mean', type=int, choices=MEANS, required=True)
    parser.add_argument('--std', type=int, choices=DEVIATIONS, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    scale, (policy, inference, features, saved, generation) = load_policy()
    from world_adapter import install, validate_snapshot
    intervention = install(args.mean, args.std)
    references = {r['scenario_seed']: r for r in json.loads((CODE / 'paired_scenes.json').read_text())}
    native = {int(r['scenario_seed']): r for r in read_csv(REFERENCE / 'scenarios.csv')}
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import (
        METRICS, DEFINITIONS, MovementCost, business_metrics)
    from metrics_v15_xorsgcn import episode_business_metrics
    from experiments.baselines.common.environment import initial_world_hash
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_paths()}
    out = directory(args.mean, args.std)
    if not args.check:
        out.mkdir(exist_ok=False)
        write_json(out / 'manifest.json', dict(started_at=now(), model=MODEL,
            checkpoint=str(CHECKPOINT), checkpoint_sha256=CHECKPOINT_SHA256,
            checkpoint_episode=EPISODE, checkpoint_kind='best', counts=COUNTS,
            ev_energy_mean_kwh=args.mean, ev_energy_std_kwh=args.std,
            intervention=intervention, generation=generation, seeds=SEEDS,
            max_steps=HORIZON, device='cpu', greedy=True, torch_threads=1,
            timeout_detection_min=25, maximum_allowable_matching_wait_min=20,
            raw_count_denominators=[300, 300, 10, 15], readout_count_denominators=[300, 14],
            normalization='unchanged_training_references', clipping=False,
            paired_scenes_sha256=sha(CODE / 'paired_scenes.json'),
            source_sha256=sources, shared_source_sha256=saved['source_sha256'],
            dataset=saved['dataset'], metrics=DEFINITIONS,
            extra_metrics='all episode_business_metrics plus per-MCS revenue/margin/net-profit and initial-energy diagnostics',
            undefined_metrics='null in JSON, empty CSV field; valid-scenario counts retained',
            no_training=True, critic_forward=False, formal_reward_computation=False,
            auxiliary_loss_computation=False))
    rows, identities = [], []
    for index, seed in enumerate(SEEDS[:1] if args.check else SEEDS):
        engine = inference.InferenceEngine(seed, HORIZON)
        snapshot = engine.world.electricity_initial_snapshot
        validate_snapshot(snapshot, references[seed], args.mean, args.std)
        initial = initial_world_hash(engine.world)
        if index == 0:
            graph = scale.audit(engine, policy, features, 10, 300)
            if not args.check:
                write_json(out / 'graph_audit.json', graph)
        movement, started = MovementCost(), time.perf_counter()
        steps = 8 if args.check else HORIZON
        for _ in range(steps):
            done = engine.execute(engine.prepare(policy))
            movement.observe(engine.world)
            if done:
                break
        if engine.step != steps:
            raise ValueError('Unexpected early termination')
        metrics = {**episode_business_metrics(engine.world), **business_metrics(engine.world, movement)}
        metrics.update(
            avg_mcs_ev_charging_revenue=metrics['mcs_ev_charging_revenue'] / 10,
            avg_mcs_ev_charging_profit=metrics['mcs_ev_charging_profit'] / 10,
            avg_mcs_ev_charging_net_profit=metrics['mcs_ev_charging_net_profit'] / 10)
        metrics.update({k: v for k, v in snapshot.items() if k.startswith('initial_energy_')})
        if not args.check and (args.mean, args.std) == (40, 16):
            if initial != native[seed]['initial_world_sha256']:
                raise ValueError('Native baseline world differs')
            for name in METRICS:
                if not math.isclose(float(metrics[name]), float(native[seed][name]), rel_tol=0, abs_tol=1e-8):
                    raise ValueError('Native Best880 baseline metric differs: ' + name)
        metrics = {k: (float(v) if math.isfinite(float(v)) else None) for k, v in metrics.items()}
        row = dict(policy=MODEL, checkpoint_kind='best', checkpoint_episode=EPISODE,
            num_fcs=5, num_mcs=10, num_ev=300, ev_energy_mean_kwh=args.mean,
            ev_energy_std_kwh=args.std, scenario_seed=seed, steps=engine.step,
            initial_world_sha256=initial, exogenous_sha256=snapshot['exogenous_sha256'],
            **metrics, rollout_seconds=time.perf_counter()-started)
        rows.append(row)
        identities.append(dict(scenario_seed=seed, exogenous_sha256=snapshot['exogenous_sha256'],
                               paired_standard_normal_samples=True))
        if not args.check:
            write_csv(out / 'scenarios.csv', [row], append=True)
        if index == 0 or (index + 1) % 10 == 0:
            print(json.dumps(dict(mean=args.mean, std=args.std, complete=index + 1,
                                  total=1 if args.check else 100)), flush=True)
    verify_sources()
    if any(sha(ROOT / path) != digest for path, digest in sources.items()):
        raise ValueError('Evaluation sources changed during the cell')
    if args.check:
        print('CHECK_PASSED ' + json.dumps(rows, allow_nan=False), flush=True)
        return
    summary = aggregate(rows, list(metrics))
    write_json(out / 'summary.json', summary)
    write_csv(out / 'summary.csv', [summary])
    write_json(out / 'scene_identities.json', identities)
    write_json(out / 'completed.json', dict(completed_at=now(), scenarios=100,
        checkpoint_episode=EPISODE, checkpoint_sha256=CHECKPOINT_SHA256,
        ev_energy_mean_kwh=args.mean, ev_energy_std_kwh=args.std,
        paired_exogenous_scenarios=True, paired_normal_draws=True,
        baseline_native_metrics_checked=(args.mean, args.std) == (40, 16)))
    print('COMPLETE ' + str(out), flush=True)


if __name__ == '__main__':
    main()

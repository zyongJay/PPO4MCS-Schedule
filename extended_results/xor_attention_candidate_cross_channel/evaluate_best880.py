"""One fresh-process Best880 scale or waiting-limit cell; no learning calls."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from protocol import (ROOT, HERE, MODEL, EPISODE, CHECKPOINT, CHECKPOINT_SHA256,
                      REFERENCE, SEEDS, TRAIN_COUNTS, HORIZON, EV_COUNTS,
                      now, sha, verify_sources, read_csv, write_csv, write_json, summarize)


def source_paths():
    return sorted({*HERE.glob('*.py'),
                   HERE / 'mcs_extension/evaluate_scale.py',
                   HERE / 'mcs_extension/paired_world.py',
                   HERE / 'waiting_limit_sensitivity/settings.py',
                   HERE / 'waiting_limit_sensitivity/plot_results.py',
                   ROOT / 'extended_results/comparison_among_models/plot_results.py'})


def result_directory(mcs, evs, timeout=None):
    if timeout is None:
        return HERE / f'result_5_{mcs}_{evs}'
    return HERE / 'waiting_limit_sensitivity' / f'result_5_{mcs}_{evs}_delay_{timeout}'


def check_reference(row, reference, metrics):
    if row['initial_world_sha256'] != reference['initial_world_sha256']:
        raise ValueError('Reference physical state changed')
    for name in metrics:
        if not math.isclose(float(row[name]), float(reference[name]), rel_tol=0, abs_tol=1e-8):
            raise ValueError('Best880 reference mismatch: ' + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mcs', type=int, choices=(10, 20, 30, 40, 50), default=10)
    parser.add_argument('--evs', type=int, choices=EV_COUNTS, required=True)
    parser.add_argument('--timeout', type=int, choices=(10, 15, 20, 25, 30))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.timeout is not None and args.evs != 300:
        parser.error('The waiting-limit grid uses EV=300 only')
    sys.path.insert(0, str(HERE / 'mcs_extension'))
    import evaluate_scale as scale
    policy, inference, features, saved, generation = scale.load_policy(args.mcs, args.evs)
    sys.path.insert(0, str(HERE / 'waiting_limit_sensitivity'))
    from settings import set_deadline, check_timeout
    timeout_min = 25 if args.timeout is None else args.timeout
    timeout = set_deadline(timeout_min)
    boundary = check_timeout(timeout_min)
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import METRICS, DEFINITIONS
    reference = {int(r['scenario_seed']): r for r in read_csv(REFERENCE / 'scenarios.csv')}
    baseline = None
    if args.timeout is not None:
        baseline = {int(r['scenario_seed']): r for r in
                    read_csv(result_directory(args.mcs, args.evs) / 'scenarios.csv')}
        baseline_ids = {r['scenario_seed']: r for r in json.loads(
            (result_directory(args.mcs, args.evs) / 'scene_identities.json').read_text())}
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_paths()}
    out = result_directory(args.mcs, args.evs, args.timeout)
    manifest = dict(started_at=now(), model=MODEL, checkpoint=str(CHECKPOINT),
        checkpoint_sha256=CHECKPOINT_SHA256, checkpoint_kind='best', checkpoint_episode=EPISODE,
        train_counts=TRAIN_COUNTS, test_counts=dict(fcs=5, mcs=args.mcs, ev=args.evs),
        seeds=SEEDS if not args.check else SEEDS[:1], max_steps=HORIZON,
        greedy=True, device='cpu', torch_threads=1, timeout=timeout,
        maximum_allowable_matching_wait_min=timeout_min - 5,
        timeout_boundary_test=boundary, generation=generation,
        raw_feature_mask='none', top_k=10, business_context_fields=5,
        actor_parameters=65221, readout='candidate_cross_channel_v1',
        auxiliary_loss_computation=False, formal_reward_computation=False,
        critic_forward=False, training_or_finetuning=False,
        raw_count_denominators=[300, 300, 10, 15], readout_count_denominators=[300, 14],
        profit_context_denominator=8000, ratios_use_actual_EV_total=True,
        normalization='frozen_training_references;no_clipping', metrics=DEFINITIONS,
        shared_source_sha256=saved['source_sha256'], dataset=saved['dataset'],
        evaluation_source_sha256=sources, replaces_best800=True)
    if not args.check:
        out.mkdir(exist_ok=False)
        write_json(out / 'manifest.json', manifest)
    seeds = SEEDS[:1] if args.check else SEEDS
    steps = HORIZON if not args.check or (args.mcs, args.evs, timeout_min) == (10, 300, 25) else 8
    rows, identities, rule_references = [], [], {}
    for index, seed in enumerate(seeds):
        row, identity, graph = scale.rollout(policy, inference, features, args.mcs, args.evs,
            seed, steps=steps, check_graph=index == 0)
        if steps == HORIZON and (args.mcs, args.evs, timeout_min) == (10, 300, 25):
            check_reference(row, reference[seed], METRICS)
        if baseline is not None:
            if dict(scenario_seed=seed, **identity) != baseline_ids[seed]:
                raise ValueError('Waiting sweep changed the exogenous scenario')
            if timeout_min == 25 and steps == HORIZON:
                check_reference(row, baseline[seed], METRICS)
        # Static/Random are retained unchanged and provide independent exact
        # physical-scene identities for every scale and seed.
        if args.timeout is None:
            for label in ('Static', 'Random'):
                path = ROOT / 'extended_results' / label / out.name / 'scenarios.csv'
                rule_rows = read_csv(path) if index == 0 else rule_references[label]
                if index == 0:
                    rule_references[label] = rule_rows
                if int(rule_rows[index]['scenario_seed']) != seed or row['initial_world_sha256'] != rule_rows[index]['initial_world_sha256']:
                    raise ValueError('Static/Random physical-scene pairing changed')
        if args.timeout is not None:
            row.update(maximum_charging_delay_min=timeout_min,
                       maximum_allowable_matching_wait_min=timeout_min - 5,
                       runtime_timeout_threshold=timeout['runtime_timeout_threshold'])
        rows.append(row)
        identities.append(dict(scenario_seed=seed, **identity))
        if not args.check:
            write_csv(out / 'scenarios.csv', [row], append=True)
            if graph is not None:
                write_json(out / 'graph_audit.json', graph)
        if index == 0 or (index + 1) % 10 == 0:
            print(json.dumps(dict(mcs=args.mcs, evs=args.evs, timeout_min=timeout_min,
                                  complete=index + 1, total=len(seeds))), flush=True)
    verify_sources()
    if any(sha(ROOT / p) != digest for p, digest in sources.items()):
        raise ValueError('Evaluation sources changed during cell execution')
    if args.check:
        print('CHECK_PASSED ' + json.dumps(dict(mcs=args.mcs, evs=args.evs,
            timeout=timeout, graph_audit=graph, metrics=rows)), flush=True)
        return
    summary = summarize(rows, METRICS)
    summary['policy'] = MODEL
    if args.timeout is not None:
        summary.update(maximum_charging_delay_min=timeout_min,
                       maximum_allowable_matching_wait_min=timeout_min - 5)
    write_json(out / 'summary.json', summary)
    write_csv(out / 'summary.csv', [summary])
    write_json(out / 'scene_identities.json', identities)
    write_json(out / 'completed.json', dict(completed_at=now(), model=MODEL,
        checkpoint_episode=EPISODE, checkpoint_sha256=CHECKPOINT_SHA256,
        scenarios=len(rows), num_mcs=args.mcs, num_ev=args.evs,
        original_timeout_min=timeout_min, exogenous_scenarios_paired=True,
        source_data_checkpoint_unchanged=True, historical_best880_checked=args.mcs == 10
        and args.evs == 300 and timeout_min == 25))
    print('COMPLETE ' + str(out), flush=True)


if __name__ == '__main__':
    main()

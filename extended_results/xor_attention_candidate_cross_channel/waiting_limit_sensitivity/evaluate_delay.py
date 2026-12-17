"""One MCS/deadline cell in a fresh interpreter; same frozen Best800 policy."""
import argparse
import json
import math
import sys

sys.dont_write_bytecode = True
from settings import (CODE, MODEL, ROOT, CHECKPOINT, SEEDS, HORIZON, MCS_COUNTS,
                      DELAYS, EVS, now, sha, verify_sources, read_csv, write_csv,
                      write_json, summarize, directory, result_directory,
                      source_paths, set_deadline, check_timeout)


def compare_identity(exogenous, reference):
    for key, value in exogenous.items():
        ref_key = ('mcs_positions_sha256' if key == 'mcs_prefix_10_sha256'
                   and key not in reference else key)
        if value != reference[ref_key]:
            raise ValueError('Exogenous scenario mismatch: ' + key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mcs', type=int, choices=MCS_COUNTS, required=True)
    parser.add_argument('--delay', type=int, choices=DELAYS, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(MODEL / 'mcs_extension'))
    import evaluate_scale as scale
    policy, inference, features, saved, generation = scale.load_policy(args.mcs, EVS)
    timeout = set_deadline(args.delay)
    boundary = check_timeout(args.delay)
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import METRICS, DEFINITIONS
    previous = {int(r['scenario_seed']): r for r in read_csv(directory(EVS, args.mcs) / 'scenarios.csv')}
    identity_dir = directory(EVS, args.mcs if args.mcs != 10 else 20)
    previous_ids = {int(r['scenario_seed']): r for r in
                    json.loads((identity_dir / 'scene_identities.json').read_text())}
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_paths()}
    out = CODE / 'validation' if args.check else result_directory(args.mcs, args.delay)
    out.mkdir(parents=True, exist_ok=args.check)
    seeds = SEEDS[:1] if args.check else SEEDS
    steps = HORIZON if not args.check or args.delay == 25 else 8
    manifest = dict(started_at=now(), checkpoint=str(CHECKPOINT),
                    checkpoint_sha256=sha(CHECKPOINT), checkpoint_kind='best', checkpoint_episode=800,
                    test_counts=dict(fcs=5, mcs=args.mcs, ev=EVS), seeds=seeds, max_steps=steps,
                    greedy=True, device='cpu', torch_threads=1, timeout=timeout,
                    timeout_boundary_test=boundary, generation=generation,
                    shared_source_sha256=saved['source_sha256'], dataset=saved['dataset'],
                    evaluation_source_sha256=sources, metrics=DEFINITIONS,
                    training_or_finetuning=False, critic_forward=False,
                    formal_reward_computation=False, auxiliary_loss_computation=False,
                    raw_count_denominators=[300,300,10,15], readout_count_denominators=[300,14])
    if not args.check:
        write_json(out / 'manifest.json', manifest)
    rows, identities = [], []
    for index, seed in enumerate(seeds):
        row, identity, graph = scale.rollout(policy, inference, features, args.mcs, EVS,
                                              seed, steps=steps, check_graph=index == 0)
        compare_identity(identity, previous_ids[seed])
        if args.delay == 25:
            old = previous[seed]
            if row['initial_world_sha256'] != old['initial_world_sha256']:
                raise ValueError('Original25-minute initial state changed')
            for metric in METRICS:
                if not math.isclose(row[metric], float(old[metric]), rel_tol=0, abs_tol=1e-8):
                    raise ValueError('Original25-minute metric changed: ' + metric)
        row['maximum_charging_delay_min'] = args.delay
        row['runtime_timeout_threshold'] = timeout['runtime_timeout_threshold']
        rows.append(row)
        identities.append(dict(scenario_seed=seed, **identity))
        if not args.check:
            write_csv(out / 'scenarios.csv', [row], append=True)
            if graph is not None:
                write_json(out / 'graph_audit.json', graph)
        if index == 0 or (index + 1) % 10 == 0:
            print(json.dumps(dict(mcs=args.mcs, delay=args.delay, complete=index+1,
                                  total=len(seeds), success=row['charge_success_rate'])), flush=True)
    verify_sources()
    if any(sha(ROOT / p) != digest for p, digest in sources.items()):
        raise ValueError('Evaluation sources changed while running')
    if args.check:
        write_json(out / f'm{args.mcs}_delay{args.delay}.json', dict(
            passed=True, checked_at=now(), timeout=timeout, boundary_test=boundary,
            graph_audit=graph, metrics=rows, exogenous_scenario_paired=True,
            historical_full_rollout_equal=args.delay == 25))
        print('CHECK_PASSED', flush=True)
        return
    summary = summarize(rows, METRICS)
    summary['maximum_charging_delay_min'] = args.delay
    write_json(out / 'summary.json', summary)
    write_csv(out / 'summary.csv', [summary])
    write_json(out / 'scene_identities.json', identities)
    write_json(out / 'completed.json', dict(completed_at=now(), scenarios=len(rows),
        num_mcs=args.mcs, num_ev=EVS, maximum_charging_delay_min=args.delay,
        original_25_minute_metrics_equal=args.delay == 25,
        exogenous_scenarios_paired=True, source_data_checkpoint_unchanged=True))
    print('COMPLETE ' + str(out), flush=True)


if __name__ == '__main__':
    from evaluate_best880 import main as best880_main
    sys.argv = ['--timeout' if arg == '--delay' else arg for arg in sys.argv]
    sys.argv.extend(['--evs', '300'])
    best880_main()

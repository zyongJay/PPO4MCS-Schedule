"""Remove only validated Best800 extension artifacts, never training/rule data."""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
from protocol import ROOT, HERE, CHECKPOINT, REFERENCE, now, sha, verify_sources, write_json

OLD_SHA = 'cb52a830e5a2a02f59bce7bfa43f63cc499e17eed03d85e1ef3ccce7153d01e4'
MCS = (10, 20, 30, 40, 50)
EVS = (100, 200, 300, 400, 500, 600, 700)
DELAYS = (10, 15, 20, 25, 30)


def collect():
    directories, files = [], []
    for folder in [HERE / f'result_5_{m}_{n}' for m in MCS for n in EVS] + [
            HERE / 'waiting_limit_sensitivity' / f'result_5_{m}_300_delay_{d}' for m in MCS for d in DELAYS]:
        manifest = json.loads((folder / 'manifest.json').read_text())
        summary = json.loads((folder / 'summary.json').read_text())
        if manifest['checkpoint_sha256'] != OLD_SHA or summary['checkpoint_episode'] != 800:
            raise ValueError('Refuse to remove a non-Best800 cell: ' + str(folder))
        if not (folder / 'completed.json').is_file():
            raise ValueError('Refuse to remove potentially active cell: ' + str(folder))
        directories.append(folder)
    for group in ('mcs_extension', 'ev_extension', 'waiting_limit_sensitivity'):
        if not (HERE / group / 'completed.json').is_file():
            raise ValueError('Old suite is not completed: ' + group)
    for relative in ('logs', 'validation', 'waiting_limit_sensitivity/logs',
                     'waiting_limit_sensitivity/validation',
                     'ev_extension/previous_outputs/xor_attention_candidate_supply_demand'):
        folder = HERE / relative
        if folder.exists():
            directories.append(folder)
    # Only XOR logs are removed from the mixed supplement's log directory.
    folder = HERE / 'ev_extension/logs'
    if folder.exists():
        files.extend(p for p in folder.iterdir() if p.is_file() and
                     (p.name.startswith('xor_') or p.name.startswith('check_xor_')))
    names = ('combined_summary.csv', 'combined_summary.json', 'all_scenarios.csv',
             'REPORT.md', 'completed.json', 'run_manifest.json', 'launch.json',
             'rl_completed.json', 'pairing_audit.json', 'relocation_manifest.json',
             'business_plots_manifest.json', 'success_rate_plots_manifest.json',
             'plots_manifest.json', 'suite.log')
    for relative in ('', 'mcs_extension', 'ev_extension', 'waiting_limit_sensitivity'):
        folder = HERE / relative
        files.extend(folder / name for name in names if (folder / name).is_file())
        files.extend(p for p in folder.iterdir() if p.is_file() and p.suffix in ('.png', '.svg', '.pdf'))
    comparison = ROOT / 'extended_results/comparison_among_models'
    files.extend(p for p in comparison.iterdir() if p.is_file() and
                 (p.suffix in ('.png', '.svg') or p.name in ('comparison_data.csv', 'plots_manifest.json')))
    for path in directories + files:
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT / 'extended_results'):
            raise ValueError('Unsafe removal target: ' + str(path))
    return sorted(set(directories)), sorted(set(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    verify_sources()
    if (HERE / 'replacement_manifest.json').exists():
        raise FileExistsError('The old results have already been removed')
    directories, files = collect()
    inventory = {str(p.relative_to(ROOT)): sha(p) for folder in directories
                 for p in folder.rglob('*') if p.is_file()}
    inventory.update({str(p.relative_to(ROOT)): sha(p) for p in files})
    protected = {}
    for folder in (ROOT / 'extended_results/Static', ROOT / 'extended_results/Random',
                   HERE / 'ev_extension/previous_outputs/Static',
                   HERE / 'ev_extension/previous_outputs/Random', REFERENCE,
                   ROOT / 'experiments/candidate_supply_demand_v1/results/xor_attention/evaluations/best_latest_seeds4100_4199_20261029/best'):
        protected.update({str(p.relative_to(ROOT)): sha(p) for p in folder.rglob('*') if p.is_file()})
    for p in (CHECKPOINT, ROOT / 'experiments/candidate_supply_demand_v1/results/xor_attention/checkpoints/best_model.pt'):
        protected[str(p.relative_to(ROOT))] = sha(p)
    result = dict(removed_at=now() if args.apply else None,
        removed_checkpoint_sha256=OLD_SHA, removed_checkpoint_episode=800,
        replacement_checkpoint=str(CHECKPOINT), replacement_episode=880,
        scale_cells=35, waiting_cells=25, raw_scenarios_removed=6000,
        removed_directories=[str(p.relative_to(ROOT)) for p in directories],
        removed_sha256=inventory, protected_sha256=protected,
        artifacts_removed=len(inventory), recoverable_backup_created=False,
        original_training_checkpoints_and_historical_tests_retained=True)
    print(json.dumps({k: v for k, v in result.items() if k not in ('removed_sha256', 'protected_sha256')}, ensure_ascii=False), flush=True)
    if not args.apply:
        return
    # Targets were explicitly resolved and checked above. No workspace/root,
    # training tree, rule result directory, or unrelated process is touched.
    for folder in directories:
        shutil.rmtree(folder)
    for p in files:
        p.unlink()
    shared = ROOT / 'extended_results/plots_refresh_manifest.json'
    record = json.loads(shared.read_text())
    record['policies'] = [p for p in record['policies'] if p != HERE.name]
    record['outputs'].pop(HERE.name, None)
    record['protected_sha256'] = {k: v for k, v in record['protected_sha256'].items()
                                 if not k.startswith('extended_results/' + HERE.name + '/')}
    record.update(figures=12, image_files=24, best800_results_removed_at=now(),
                  xor_replacement='Best880 rerun pending; see model run_manifest.json')
    write_json(shared, record)
    if any(sha(ROOT / p) != digest for p, digest in protected.items()):
        raise ValueError('Protected files changed during cleanup')
    write_json(HERE / 'replacement_manifest.json', result)
    print('BEST800_EXTENSION_RESULTS_REMOVED; PROTECTED_FILES_UNCHANGED', flush=True)


if __name__ == '__main__':
    main()

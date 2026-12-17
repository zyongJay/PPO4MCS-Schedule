"""Reuse the trained predictor and launch only fresh quasi/MAPPO training."""
import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from . import bootstrap
from .forecasting.adapter import load_forecaster
from .artifacts import now, write_json
from .train import Config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--output-dir', type=Path, default=bootstrap.OUTPUT.parent)
    parser.add_argument('--forecaster', type=Path, default=bootstrap.FORECASTER)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    root = args.output_dir.resolve()
    if root == (bootstrap.HERE / 'results').resolve() or not root.is_relative_to((bootstrap.HERE / 'results').resolve()):
        parser.error('Keep each run inside mfcscn/results')
    command = [sys.executable, '-u', '-m', 'experiments.baselines.mfcscn.train',
               '--device', args.device, '--output-dir', str(root / 'ppo'),
               '--forecaster', str(args.forecaster.resolve())]
    if args.smoke:
        command += ['--episodes', '2', '--max-steps', '24', '--episodes-per-update', '1',
                    '--epochs', '1', '--minibatch', '64', '--microbatch', '16',
                    '--eval-count', '1', '--eval-every', '1', '--checkpoint-every', '1']
    if args.resume:
        command += ['--resume', str(root / 'ppo/checkpoints/latest_model.pt')]
    if args.dry_run:
        print(json.dumps(dict(command=command, predictor_training=False, config=asdict(Config())), indent=2))
        return
    forecaster = load_forecaster(args.forecaster.resolve())
    if not args.resume and (root / 'ppo').exists() and any((root / 'ppo').iterdir()):
        raise ValueError('RL output already exists; use --resume or clear the previous RL run explicitly')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(version='mfcscn_forecast_quasi_mappo_local_outcome_v2', status='running',
            current_stage='ppo', started_at=now(), command=command, predictor_training=False,
            forecaster_model_sha256=forecaster.metadata['model_sha256'],
            forecaster_metadata_sha256=forecaster.digest)
        write_json(root / 'pipeline.json', state)
        result = subprocess.run(command, cwd=bootstrap.ROOT)
        state.update(status='completed' if result.returncode == 0 else 'failed',
                     current_stage=None, finished_at=now(), returncode=result.returncode)
        write_json(root / 'pipeline.json', state)
        if result.returncode:
            raise SystemExit(result.returncode)
        write_json(root / 'completed.json', state)


if __name__ == '__main__':
    main()

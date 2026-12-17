"""Launch exactly one detached training worker, without continuous monitoring."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import mg_bootstrap
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=3500)
    parser.add_argument('--output-dir', type=Path, default=mg_bootstrap.HERE / 'results/formal')
    args = parser.parse_args()
    if args.episodes <= 0:
        raise ValueError('Episode target must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback or unrelated process changes')
    output = args.output_dir.resolve()
    identity = output.with_name(output.name + '.launch.json')
    logfile = output.with_name(output.name + '.stdout.log')
    if identity.exists() or logfile.exists() or (output.exists() and any(output.iterdir())):
        raise ValueError('Preserve existing launch/results; choose a fresh output path')
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', str(mg_bootstrap.HERE / 'train.py'),
               '--device', 'cuda', '--episodes', str(args.episodes), '--output-dir', str(output)]
    environment = dict(os.environ, MEAN_GCN_DETACHED='1', PYTHONUNBUFFERED='1')
    # Exclusive identity reservation prevents concurrent duplicate launches.
    with identity.open('x') as metadata:
        with logfile.open('xb', buffering=0) as log:
            process = subprocess.Popen(command, cwd=mg_bootstrap.ROOT, env=environment,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
        record = dict(pid=process.pid, session_id=process.pid, command=command,
            output_dir=str(output), stdout=str(logfile), model='mean_gcn',
            reward='local_outcome_v1', episodes=args.episodes,
            gpu=torch.cuda.get_device_name(0), started_at=datetime.now().astimezone().isoformat(),
            monitoring=False, note='Independent session, closed stdin, SIGHUP ignored by worker')
        json.dump(record, metadata, indent=2)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

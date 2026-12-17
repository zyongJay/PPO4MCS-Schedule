"""Own detached supervisor: touches only children it creates, never kills jobs."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import lo_bootstrap
from audit import audit
from train import source_hashes


def now():
    return datetime.now().astimezone().isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('gpu_review', 'formal'), required=True)
    parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    output = lo_bootstrap.HERE / 'results' / args.stage
    if not args.supervise:
        if output.exists():
            raise ValueError('Preserve existing stage; refuse duplicate launch')
        if args.stage == 'formal':
            review = json.loads((lo_bootstrap.HERE / 'results/gpu_review/review.json').read_text())
            assert review['passed'] and review['source_sha256'] == source_hashes(), 'Review missing/outdated'
        output.mkdir(parents=True)
        with (output / 'supervisor.log').open('ab', buffering=0) as log:
            worker = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--stage', args.stage, '--supervise'],
                cwd=lo_bootstrap.ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
        (output / 'supervisor.json').write_text(json.dumps(dict(pid=worker.pid, session_id=worker.pid,
            stage=args.stage, started_at=now()), indent=2))
        print(json.dumps(dict(stage=args.stage, supervisor_pid=worker.pid, output=str(output))))
        return
    episodes = 8 if args.stage == 'gpu_review' else 3500
    children = []
    for model in ('xorsgcn', 'gcn'):
        command = [sys.executable, str(lo_bootstrap.HERE / 'train.py'), '--model', model,
            '--episodes', str(episodes), '--device', 'cuda', '--output-dir', str(output / model)]
        if args.stage == 'gpu_review':
            command += ['--eval-count', '2']
        with (output / (model + '.stdout.log')).open('ab', buffering=0) as log:
            process = subprocess.Popen(command, cwd=lo_bootstrap.ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        children.append((model, process, command))
    (output / 'workers.json').write_text(json.dumps([dict(model=m, pid=p.pid, session_id=p.pid,
        command=c, started_at=now()) for m, p, c in children], indent=2))
    while any(p.poll() is None for _, p, _ in children):
        (output / 'status.json').write_text(json.dumps(dict(updated_at=now(), workers=[
            dict(model=m, pid=p.pid, exit_code=p.poll()) for m, p, _ in children]), indent=2))
        time.sleep(30)
    exit_codes = {m: p.returncode for m, p, _ in children}
    if any(code != 0 for code in exit_codes.values()):
        (output / 'failed.json').write_text(json.dumps(dict(exit_codes=exit_codes, completed_at=now()), indent=2))
        raise RuntimeError('Own training child failed: ' + str(exit_codes))
    reports = [audit(output / m, episodes) for m, _, _ in children]
    report = dict(passed=True, source_sha256=source_hashes(), reports=reports, completed_at=now())
    (output / ('review.json' if args.stage == 'gpu_review' else 'completion_audit.json')).write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

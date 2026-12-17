"""Detach this requested evaluation; never signal or stop another process."""
import argparse
import json
import subprocess
import sys

sys.dont_write_bytecode = True
from protocol import CODE, ROOT, METRIC_VERSION, now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    previous = None
    if (CODE / 'launch.json').exists():
        if not args.resume:
            raise FileExistsError('Use --resume for this previously launched evaluation')
        previous = json.loads((CODE / 'launch.json').read_text())
        state = subprocess.check_output(['systemctl', '--user', 'show', previous['unit'],
            '--property=ActiveState', '--value'], text=True).strip()
        if state in ('active', 'activating', 'reloading'):
            raise RuntimeError('This evaluation is still running; no duplicate service started')
        (CODE / 'history').mkdir(exist_ok=True)
        history = CODE / 'history' / (previous['unit'] + '_launch.json')
        if not history.exists():
            write_json(history, previous)
    timestamp = now()
    unit = 'ppo-comparison-metrics-v2-' + timestamp[:19].replace('-', '').replace(':', '').replace('T', '-')
    log = CODE / 'suite.log'
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT), '--property=StandardOutput=append:' + str(log),
        '--property=StandardError=inherit', '--property=Nice=10',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONDONTWRITEBYTECODE=1', '--setenv=PYTHONUNBUFFERED=1',
        str(ROOT / '.venv/bin/python'), '-B', '-u', str(CODE / 'run.py'), '--workers', '4']
    subprocess.run(command, cwd=ROOT, check=True)
    status = subprocess.check_output(['systemctl', '--user', 'show', unit + '.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'], text=True)
    result = dict(started_at=timestamp, unit=unit+'.service', command=command,
        status=status, workers=4, stdout=str(log), device='cpu', automatic_followup=False,
        metric_version=METRIC_VERSION, resumed_from=previous['unit'] if previous else None)
    write_json(CODE / 'launch.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

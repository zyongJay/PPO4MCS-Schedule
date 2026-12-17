"""Detached CPU supplement with contract checks and automatic per-cell recovery."""
import json
import subprocess
import sys

from experiment import RUN, PROJECT, VIEW, now, write_json


def main():
    previous_path = RUN / 'launch.json'
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())
        state = subprocess.check_output(['systemctl', '--user', 'show', previous['unit'],
            '--property=ActiveState', '--value'], text=True).strip()
        if state in ('active', 'activating', 'reloading'):
            raise RuntimeError('Supplement already active')
    timestamp = now()
    unit = 'ppo-threshold-energy-supplement-' + timestamp[:19].replace('-', '').replace(':', '').replace('T', '-')
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(PROJECT),
        '--property=StandardOutput=append:' + str(RUN / 'suite.log'),
        '--property=StandardError=inherit', '--property=Nice=10',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONDONTWRITEBYTECODE=1', '--setenv=PYTHONUNBUFFERED=1',
        sys.executable, '-B', '-u', str(RUN / 'code/experiment.py')]
    subprocess.run(command, cwd=PROJECT, check=True)
    write_json(previous_path, dict(started_at=timestamp, unit=unit + '.service', command=command,
        new_cells=17, new_scenarios=1700, reused_cells=15, device='cpu', workers=4,
        environment='legacy_before_reset_fix', checkpoint='XORSGAT Best880', automatic_monitor=False))
    print(json.dumps(dict(unit=unit + '.service', result_directory=str(VIEW)), ensure_ascii=False))


if __name__ == '__main__':
    main()

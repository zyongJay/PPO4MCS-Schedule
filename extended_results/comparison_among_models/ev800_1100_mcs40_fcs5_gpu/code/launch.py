"""Launch the authorized supplement, including automatic preflights, detached."""
import json
import subprocess
import sys

from experiment import HERE, PROJECT, RUN, now, write_json


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no implicit CPU substitute')
    if (RUN / 'launch.json').exists():
        previous = json.loads((RUN / 'launch.json').read_text())
        state = subprocess.check_output(['systemctl', '--user', 'show', previous['unit'],
            '--property=ActiveState', '--value'], text=True).strip()
        if state in ('active', 'activating', 'reloading'):
            raise RuntimeError('Supplement already active')
    timestamp = now()
    unit = 'ppo-compare-ev800-1100-mcs40-' + timestamp[:19].replace('-', '').replace(':', '').replace('T', '-')
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(PROJECT),
        '--property=StandardOutput=append:' + str(RUN / 'suite.log'),
        '--property=StandardError=inherit', '--property=Nice=10',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONDONTWRITEBYTECODE=1', '--setenv=PYTHONUNBUFFERED=1', '--setenv=CUDA_VISIBLE_DEVICES=0',
        sys.executable, '-B', '-u', str(HERE / 'code/experiment.py')]
    subprocess.run(command, cwd=PROJECT, check=True)
    write_json(RUN / 'launch.json', dict(started_at=timestamp, unit=unit + '.service',
        command=command, models=8, new_cells=32, new_scenarios=3200,
        environment='legacy_before_reset_fix', automatic_monitor=False,
        startup='old CPU contract, all32 preflights, then formal tests automatically'))
    print(json.dumps(dict(unit=unit + '.service', output=str(HERE)), ensure_ascii=False))


if __name__ == '__main__':
    main()

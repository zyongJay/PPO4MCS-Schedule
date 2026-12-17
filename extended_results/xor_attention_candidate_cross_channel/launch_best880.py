"""Detach only the authorized Best880 replacement job; never control other jobs."""
import json
import subprocess
import sys

sys.dont_write_bytecode = True
from protocol import ROOT, HERE, EPISODE, CHECKPOINT_SHA256, now, verify_sources, write_json


def main():
    verify_sources()
    if (HERE / 'launch_best880.json').exists():
        raise FileExistsError('Best880 replacement has already been launched')
    timestamp = now()
    unit = 'ppo-extended-best880-' + timestamp[:19].replace('-', '').replace(':', '').replace('T', '-')
    log = HERE / 'suite_best880.log'
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT), '--property=StandardOutput=append:' + str(log),
        '--property=StandardError=inherit', '--property=Nice=10',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONDONTWRITEBYTECODE=1', '--setenv=PYTHONUNBUFFERED=1',
        str(ROOT / '.venv/bin/python'), '-B', '-u', str(HERE / 'run_best880.py'), '--workers', '2']
    subprocess.run(command, cwd=ROOT, check=True)
    status = subprocess.check_output(['systemctl', '--user', 'show', unit + '.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'], text=True)
    result = dict(started_at=timestamp, unit=unit + '.service', command=command,
        status=status, stdout=str(log), checkpoint_episode=EPISODE,
        checkpoint_sha256=CHECKPOINT_SHA256, workers=2, cells=60, scenarios=6000,
        device='cpu', automatic_followup=False)
    write_json(HERE / 'launch_best880.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

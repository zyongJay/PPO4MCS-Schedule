"""Launch only this additional sensitivity suite, without controlling other jobs."""
import json
import subprocess
import sys

sys.dont_write_bytecode = True
from settings import CODE, ROOT, EPISODE, COUNTS, now, verify_sources, write_json


def main():
    verify_sources()
    if (CODE / 'launch.json').exists():
        raise FileExistsError('This sensitivity suite has already been launched')
    timestamp = now()
    unit = 'ppo-xor-best880-energy-' + timestamp[:19].replace('-', '').replace(':', '').replace('T', '-')
    log = CODE / 'suite.log'
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT), '--property=StandardOutput=append:' + str(log),
        '--property=StandardError=inherit', '--property=Nice=15',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONDONTWRITEBYTECODE=1', '--setenv=PYTHONUNBUFFERED=1',
        str(ROOT / '.venv/bin/python'), '-B', '-u', str(CODE / 'run.py'), '--workers', '2']
    subprocess.run(command, cwd=ROOT, check=True)
    state = subprocess.check_output(['systemctl', '--user', 'show', unit + '.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'], text=True)
    result = dict(started_at=timestamp, unit=unit + '.service', command=command,
        status=state, stdout=str(log), checkpoint_episode=EPISODE, counts=COUNTS,
        cells=25, scenarios=2500, workers=2, device='cpu', automatic_followup=False)
    write_json(CODE / 'launch.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

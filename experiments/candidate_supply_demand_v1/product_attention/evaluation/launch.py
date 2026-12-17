"""Launch one detached CPU worker; never modify other processes."""
from datetime import datetime
import json
import subprocess
from zoneinfo import ZoneInfo

from .evaluate import OUTPUT, ROOT, runtime, validate, references


def main():
    contexts = [validate(kind) for kind in ('best', 'latest')]
    references()
    if OUTPUT.exists():
        raise FileExistsError('Do not overwrite an existing evaluation')
    log = runtime.OUTPUT.parent / 'product_attention_best_latest_fixed100_20261102.stdout.log'
    record_path = log.with_suffix('.launch.json')
    if log.exists() or record_path.exists():
        raise FileExistsError('Inspect existing launch before retrying')
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai'))
    unit = 'ppo-candidate-sd-product-fixed100-' + timestamp.strftime('%Y%m%d-%H%M%S')
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT), '--property=StandardOutput=append:' + str(log),
        '--property=StandardError=inherit', '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1',
        '--setenv=PYTHONUNBUFFERED=1', str(ROOT / '.venv/bin/python'), '-u', '-m',
        'experiments.candidate_supply_demand_v1.product_attention.evaluation.evaluate', '--device', 'cpu']
    subprocess.run(command, check=True, cwd=ROOT)
    status = subprocess.check_output(['systemctl', '--user', 'show', unit + '.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus,InvocationID'], text=True)
    record = dict(unit=unit + '.service', started_at=timestamp.isoformat(), status=status, command=command,
        output=str(OUTPUT), stdout=str(log), models={c['kind']: c['episode'] for c in contexts},
        scenarios_per_model=100, seed_start=4100, seed_end=4199, max_steps=200,
        device='cpu', greedy=True, automatic_followup=False)
    record_path.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()

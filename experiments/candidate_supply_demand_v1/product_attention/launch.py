"""Start only this fresh GPU1500 control as a detached user systemd service."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.candidate_supply_demand_v1.product_attention import runtime, train


def main():
    train.validate_config(train.Config())
    if runtime.OUTPUT.exists() and any(runtime.OUTPUT.iterdir()):
        raise RuntimeError('Refuse to overwrite an existing experiment')
    parent = runtime.OUTPUT.parent; parent.mkdir(parents=True, exist_ok=True)
    log, record = parent / 'product_attention.stdout.log', parent / 'product_attention.launch.json'
    if log.exists() or record.exists():
        raise RuntimeError('Inspect existing launch artifacts before retrying')
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai'))
    unit = 'ppo-candidate-sd-product-1500-' + timestamp.strftime('%Y%m%d-%H%M%S')
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu',
                                   '--format=csv,noheader'], text=True).strip()
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT), '--property=StandardOutput=append:' + str(log),
        '--property=StandardError=inherit', '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1',
        '--setenv=PYTHONUNBUFFERED=1', str(ROOT / '.venv/bin/python'), '-u',
        str(runtime.HERE / 'train.py'), '--device', 'cuda', '--episodes', '1500']
    subprocess.run(command, check=True, cwd=ROOT)
    status = subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus,InvocationID'],text=True)
    state = dict(line.split('=',1) for line in status.splitlines() if '=' in line)
    pid = int(state.get('MainPID',0))
    if state.get('ActiveState') != 'active' or pid <= 0:
        raise RuntimeError('New product training service did not start: '+status)
    cmdline = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    if str(runtime.HERE/'train.py') not in cmdline:
        raise RuntimeError('Unexpected process in the new product service')
    saved = dict(unit=unit+'.service',pid=pid,started_at=timestamp.isoformat(),status=state,command=command,
        output=str(runtime.OUTPUT),stdout=str(log),model=runtime.MODEL,episodes=1500,seed=42,
        reward='local_outcome_v1',auxiliary_objective='none',routing_rule=runtime.ROUTING,
        fresh_initialization=True,temporary_benchmark_weights_reused=False,
        gpu_before_launch=gpu,automatic_followup=False,automatic_fixed_scene_test=False)
    record.write_text(json.dumps(saved,indent=2))
    print(json.dumps(saved,indent=2),flush=True)


if __name__ == '__main__':
    main()

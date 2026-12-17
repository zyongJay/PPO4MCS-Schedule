"""Start ONLY the new1500-episode GPU job as a detached user systemd service."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.candidate_supply_demand_v1 import runtime


def main():
    if runtime.OUTPUT.exists() and any(runtime.OUTPUT.iterdir()):
        raise RuntimeError('Refuse to overwrite or restart an existing experiment')
    parent = runtime.OUTPUT.parent
    parent.mkdir(parents=True, exist_ok=True)
    log = parent / 'xor_attention.stdout.log'
    record = parent / 'xor_attention.launch.json'
    if record.exists() or log.exists():
        raise RuntimeError('Launch artifacts already exist; inspect them before retrying')
    python = ROOT / '.venv/bin/python'
    entry = runtime.HERE / 'train.py'
    timestamp = datetime.now().astimezone()
    unit = 'ppo-candidate-supply-demand-xor-1500-' + timestamp.strftime('%Y%m%d-%H%M%S')
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu',
                                   '--format=csv,noheader'], text=True).strip()
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT),
        '--property=StandardOutput=append:' + str(log), '--property=StandardError=inherit',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=PYTHONUNBUFFERED=1',
        str(python), '-u', str(entry), '--device', 'cuda', '--episodes', '1500']
    subprocess.run(command, cwd=ROOT, check=True)
    state = {}
    for _ in range(20):
        raw = subprocess.check_output(['systemctl', '--user', 'show', unit + '.service',
            '--property=ActiveState,SubState,MainPID,InvocationID,ExecMainStatus'], text=True)
        state = dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)
        if state.get('ActiveState') == 'active' and int(state.get('MainPID', 0)) > 0:
            break
        if state.get('ActiveState') == 'failed':
            raise RuntimeError('New service failed: ' + json.dumps(state))
        time.sleep(.25)
    if state.get('ActiveState') != 'active' or int(state.get('MainPID', 0)) <= 0:
        raise RuntimeError('Could not confirm newly launched service: ' + json.dumps(state))
    pid = int(state['MainPID'])
    cmdline = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    if str(entry) not in cmdline:
        raise RuntimeError('Unexpected command in the new service')
    saved = dict(unit=unit + '.service', pid=pid, invocation_id=state.get('InvocationID'),
        started_at=timestamp.isoformat(), output=str(runtime.OUTPUT), stdout=str(log),
        entry=str(entry), model=runtime.MODEL, episodes=1500, seed=42, device='cuda',
        reward='local_outcome_v1', auxiliary_objective='none', success_coef=0., edge_coef=0.,
        raw_feature_mask='none', readout_version='candidate_supply_demand_v1',
        fresh_initialization=True, temporary_benchmark_weights_reused=False,
        detached='systemd user service; no parent-terminal dependency',
        automatic_followup=False, automatic_fixed_scene_test=False,
        startup_state=state, gpu_before_launch=gpu, launcher_pid=os.getpid())
    record.write_text(json.dumps(saved, indent=2))
    print(json.dumps(saved, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Launch only this fresh XOR GPU experiment as a detached user service."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.candidate_cross_channel_v1 import runtime, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=1500)
    args = parser.parse_args()
    cfg = replace(train.Config(), episodes=args.episodes)
    train.validate_config(cfg)
    if runtime.OUTPUT.exists() and any(runtime.OUTPUT.iterdir()):
        raise FileExistsError('Refuse to overwrite an existing formal run')
    parent = runtime.OUTPUT.parent
    log, record = parent / 'xor_attention.stdout.log', parent / 'xor_attention.launch.json'
    if log.exists() or record.exists():
        raise FileExistsError('Inspect previous launch artifacts before retrying')
    # Read-only auditing; never signal, stop, reprioritize or modify other jobs.
    for directory, hashes in ((runtime.control.OUTPUT, train.parent.source_hashes()),):
        saved = json.loads((directory / 'config.json').read_text())
        if hashes != saved['source_sha256']:
            raise ValueError('Historical control sources changed')
    gpu = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu',
        '--format=csv,noheader'], text=True).strip()
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai'))
    unit = f'ppo-candidate-cross-channel-xor-{args.episodes}-' + timestamp.strftime('%Y%m%d-%H%M%S')
    parent.mkdir(parents=True, exist_ok=True)
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT),
        '--property=StandardOutput=append:' + str(log), '--property=StandardError=inherit',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=PYTHONUNBUFFERED=1',
        str(ROOT / '.venv/bin/python'), '-u', '-m',
        'experiments.candidate_cross_channel_v1.train', '--device', 'cuda',
        '--episodes', str(args.episodes)]
    subprocess.run(command, cwd=ROOT, check=True)
    raw = subprocess.check_output(['systemctl', '--user', 'show', unit + '.service',
        '--property=ActiveState,SubState,MainPID,InvocationID,ExecMainStatus'], text=True)
    state = dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)
    launch = dict(unit=unit + '.service', started_at=timestamp.isoformat(), command=command,
        startup_state=state, output=str(runtime.OUTPUT), stdout=str(log),
        model=runtime.MODEL, version=runtime.VERSION, episodes=args.episodes, seed=cfg.seed,
        device='cuda', reward='local_outcome_v1', auxiliary_objective='none',
        routing=train.AGGREGATION_CONFIG['routing'], scorer=[330, 64, 32, 1],
        fresh_initialization=True, smoke_weights_reused=False,
        source_sha256=train.source_hashes(), gpu_before_launch=gpu,
        detached='systemd user service; independent of Codex and terminal lifetime',
        automatic_followup=False, automatic_fixed_scene_test=False)
    record.write_text(json.dumps(launch, indent=2))
    print(json.dumps({key: value for key, value in launch.items() if key != 'source_sha256'}, indent=2), flush=True)
    if state.get('ActiveState') != 'active' or int(state.get('MainPID', 0)) <= 0:
        raise RuntimeError('Inspect this service/log; no automatic retry: ' + raw)


if __name__ == '__main__':
    main()

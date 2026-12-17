"""One detached fresh product GPU training service; no other process operations."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.candidate_cross_channel_v1.product_attention import runtime, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=1500)
    args = parser.parse_args()
    cfg = replace(train.Config(), episodes=args.episodes)
    train.validate_config(cfg)
    saved = json.loads((runtime.control.OUTPUT / 'config.json').read_text())
    if saved['source_sha256'] != train.parent.source_hashes():
        raise ValueError('Completed cross-channel XOR sources changed')
    if runtime.OUTPUT.exists() and any(runtime.OUTPUT.iterdir()):
        raise FileExistsError('Refuse to overwrite a formal product experiment')
    parent = runtime.OUTPUT.parent
    log, record = parent / 'product_attention.stdout.log', parent / 'product_attention.launch.json'
    if log.exists() or record.exists():
        raise FileExistsError('Inspect existing launch artifacts before retrying')
    gpu = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu',
        '--format=csv,noheader'], text=True).strip()
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai'))
    unit = f'ppo-cross-channel-product-{args.episodes}-' + timestamp.strftime('%Y%m%d-%H%M%S')
    parent.mkdir(parents=True, exist_ok=True)
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT),
        '--property=StandardOutput=append:' + str(log), '--property=StandardError=inherit',
        '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=PYTHONUNBUFFERED=1',
        str(ROOT / '.venv/bin/python'), '-u', '-m',
        'experiments.candidate_cross_channel_v1.product_attention.train',
        '--device', 'cuda', '--episodes', str(args.episodes)]
    subprocess.run(command, cwd=ROOT, check=True)
    raw = subprocess.check_output(['systemctl', '--user', 'show', unit + '.service',
        '--property=ActiveState,SubState,MainPID,InvocationID,ExecMainStatus'], text=True)
    state = dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)
    result = dict(unit=unit + '.service', started_at=timestamp.isoformat(), startup_state=state,
        command=command, output=str(runtime.OUTPUT), stdout=str(log), model=runtime.MODEL,
        version=runtime.VERSION, episodes=args.episodes, seed=cfg.seed, device='cuda',
        routing=train.AGGREGATION_CONFIG['routing'], readout=train.AGGREGATION_CONFIG['readout'],
        reward='local_outcome_v1', auxiliary_objective='none', fresh_initialization=True,
        source_sha256=train.source_hashes(), gpu_before_launch=gpu, smoke_weights_reused=False,
        detached='systemd user service; independent of Codex/terminal lifetime',
        automatic_followup=False, automatic_fixed_scene_test=False)
    record.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ('source_sha256', 'readout')}, indent=2), flush=True)
    if state.get('ActiveState') != 'active' or int(state.get('MainPID', 0)) <= 0:
        raise RuntimeError('Inspect this new service/log; no automatic retry')


if __name__ == '__main__':
    main()

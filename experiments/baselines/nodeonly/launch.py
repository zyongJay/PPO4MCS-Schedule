"""Start the user-authorized1500-episode training after a complete GPU check."""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.baselines.nodeonly import bootstrap
from experiments.baselines.nodeonly.train import source_hashes
from experiments.baselines.common.evaluation import reference_contract, REFERENCE
import torch

UNIT = 'ppo-nodeonly-1500-20261022'


def main():
    review = bootstrap.HERE / 'results/gpu_review'
    config = json.loads((review / 'config.json').read_text())
    completed = json.loads((review / 'completed.json').read_text())
    hashes = source_hashes()
    if completed['episode'] != 8 or completed['updates'] != 1:
        raise ValueError('GPU review must finish8 full episodes and1 PPO update')
    if config['source_sha256'] != hashes or config['max_steps'] != 200 or config['device'] != 'cuda':
        raise ValueError('GPU review source/device/horizon mismatch')
    reference_contract(REFERENCE)
    payload = torch.load(review / 'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
    if payload['metadata']['source_sha256'] != hashes or payload['metadata']['episode'] != 8:
        raise ValueError('GPU review checkpoint mismatch')
    import csv
    rows = list(csv.DictReader((review / 'training_log.csv').open()))
    if len(rows) != 8 or any(float(r['preupdate_logprob_max_abs_error']) > 2e-5 for r in rows):
        raise ValueError('GPU review rollout/PPO replay mismatch')
    output = bootstrap.HERE / 'results/formal'
    if output.exists() and any(output.iterdir()):
        raise ValueError('Formal run already has output; refuse duplicate launch')
    state = subprocess.run(['systemctl','--user','is-active',UNIT+'.service'], capture_output=True, text=True)
    if state.stdout.strip() in ('active','activating','reloading'):
        raise ValueError('Training service is already running')
    log = bootstrap.HERE / 'results/formal.stdout.log'
    command = ['systemd-run','--user','--unit='+UNIT,
        '--description=NodeOnly PPO local_outcome_v1 seed42 1500 episodes',
        '--property=WorkingDirectory='+str(bootstrap.ROOT),
        '--property=Restart=no','--property=KillMode=mixed',
        '--property=StandardOutput=append:'+str(log), '--property=StandardError=append:'+str(log),
        '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=NODEONLY_DETACHED=1',
        '--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        str(bootstrap.ROOT/'.venv/bin/python'),'-u',str(bootstrap.HERE/'train.py'),
        '--device','cuda','--episodes','1500','--seed','42','--output-dir',str(output)]
    subprocess.run(command,check=True)
    record = dict(unit=UNIT+'.service', target_episodes=1500, seed=42, fresh_training=True,
        output=str(output), stdout=str(log), command=command, source_sha256=hashes,
        started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    (bootstrap.HERE/'results/launch.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__':
    main()

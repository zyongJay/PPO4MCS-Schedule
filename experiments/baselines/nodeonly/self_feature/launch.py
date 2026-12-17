"""Launch the authorized fresh1500-episode zero-count experiment."""
from datetime import datetime
from pathlib import Path
import csv
import json
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from experiments.baselines.nodeonly.self_feature.runtime import HERE, OUTPUT, VERSION, SCHEMA, source_hashes
from experiments.baselines.nodeonly import bootstrap
import torch

UNIT = 'ppo-nodeonly-self-feature-1500-20261022'


def main():
    review = OUTPUT.parent / 'self-feature-gpu-review'
    config = json.loads((review / 'config.json').read_text())
    completed = json.loads((review / 'completed.json').read_text())
    hashes = source_hashes()
    if completed['episode'] != 8 or completed['updates'] != 1:
        raise ValueError('GPU review must finish8 full episodes and1 PPO update')
    if (config['source_sha256'] != hashes or config['max_steps'] != 200 or
        config['device'] != 'cuda' or config['node_features'] != SCHEMA or
        config['experiment_version'] != VERSION):
        raise ValueError('GPU review does not match this masked experiment')
    payload = torch.load(review / 'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
    if payload['version'] != VERSION or payload['metadata']['source_sha256'] != hashes:
        raise ValueError('Wrong review checkpoint')
    rows = list(csv.DictReader((review / 'training_log.csv').open()))
    if len(rows) != 8 or any(float(r['preupdate_logprob_max_abs_error']) > 2e-5 for r in rows):
        raise ValueError('GPU review replay error')
    original = json.loads((bootstrap.HERE / 'results/formal/config.json').read_text())
    for relative, digest in original['source_sha256'].items():
        if hashes[relative] != digest:
            raise ValueError('Paused experiment source changed: ' + relative)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise ValueError('Refuse to overwrite an existing experiment')
    status = subprocess.run(['systemctl','--user','is-active',UNIT+'.service'],capture_output=True,text=True)
    if status.stdout.strip() in ('active','activating','reloading'):
        raise ValueError('Experiment already running')
    bootstrap_log = OUTPUT.parent / 'self-feature.stdout.log'
    command = ['systemd-run','--user','--unit='+UNIT,
        '--description=NodeOnly zero neighbor counts PPO seed42 1500 episodes',
        '--property=WorkingDirectory='+str(bootstrap.ROOT),
        '--property=Restart=no','--property=KillMode=mixed',
        '--property=StandardOutput=append:'+str(bootstrap_log),
        '--property=StandardError=append:'+str(bootstrap_log),
        '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=NODEONLY_DETACHED=1',
        '--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        str(bootstrap.ROOT/'.venv/bin/python'),'-u',str(HERE/'train.py'),
        '--device','cuda','--episodes','1500','--seed','42','--output-dir',str(OUTPUT)]
    subprocess.run(command,check=True)
    # Wait for the trainer's overwrite guard/config write before moving its
    # already-open stdout inode inside the requested result directory.
    deadline = time.monotonic() + 30
    while not (OUTPUT/'config.json').is_file():
        if time.monotonic() >= deadline:
            raise RuntimeError('Trainer did not initialize; inspect ' + str(bootstrap_log))
        time.sleep(.2)
    bootstrap_log.rename(OUTPUT/'stdout.log')
    record = dict(unit=UNIT+'.service', output=str(OUTPUT), target_episodes=1500, seed=42,
        fresh_training=True, version=VERSION, mask=SCHEMA['masked_fields'], source_sha256=hashes,
        stdout=str(OUTPUT/'stdout.log'), command=command,
        started_at=datetime.now().astimezone().isoformat())
    (OUTPUT/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='source_sha256'},indent=2),flush=True)


if __name__ == '__main__':
    main()

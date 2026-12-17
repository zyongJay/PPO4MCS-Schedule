"""Audited metadata-only source migration; detached resume of the same1500 run.

The original checkpoint, source snapshot, config and all existing logs remain
recoverable. Model weights, optimizer, RNG, episode, selection and training
configuration are not changed by migration. Only the source identity advances
to the isolated verified-numeric-replay implementation.
"""
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.candidate_supply_demand_v1 import runtime, train


def prepare_resume():
    output = runtime.OUTPUT
    checkpoint = output / 'checkpoints/latest_model.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload['version'] != runtime.VERSION or payload['model'] != runtime.MODEL or payload['raw_features'] != runtime.SCHEMA:
        raise ValueError('Wrong resume checkpoint')
    meta = payload['metadata']; current = train.source_hashes(); previous = meta['source_sha256']
    if meta['episode'] >= 1500 or meta['config']['episodes'] != 1500:
        raise ValueError('Expected unfinished target1500 run')
    changed = sorted(path for path in previous if current.get(path) != previous[path])
    added = sorted(set(current) - set(previous))
    allowed_change = {'experiments/candidate_supply_demand_v1/train.py'}
    allowed_add = {'experiments/candidate_supply_demand_v1/' + name
                   for name in ('ppo.py', 'resume.py', 'test_replay_guard.py')}
    if not set(changed).issubset(allowed_change) or not set(added).issubset(allowed_add):
        raise ValueError('Unexpected source changes: ' + repr((changed, added)))
    if changed or added:
        for path, digest in previous.items():
            archived = output / 'source_snapshot' / path
            if not archived.is_file() or train.base.sha256(archived) != digest:
                raise ValueError('Original source snapshot does not verify: ' + path)
    timestamp = datetime.now().astimezone()
    archive = output / 'resume_history' / ('episode_' + str(meta['episode']) + '_' + timestamp.strftime('%Y%m%d_%H%M%S'))
    archive.mkdir(parents=True, exist_ok=False)
    shutil.copy2(checkpoint, archive / 'original_latest_model.pt')
    shutil.copy2(output / 'config.json', archive / 'original_config.json')
    record = dict(created_at=timestamp.isoformat(), original_episode=meta['episode'],
        update_index=meta['update_index'], target=1500, original_checkpoint_sha256=train.base.sha256(checkpoint),
        changed_sources=changed, added_sources=added, original_sources=previous, resumed_sources=current,
        unchanged=['Actor', 'Critic', 'model_weights', 'optimizers', 'RNG', 'reward', 'PPO_objective', 'training_config'],
        change='strict2e-5 gate plus original-rollout-group/full-policy numeric verification',
        original_snapshot=str(output / 'source_snapshot'))
    for path in current:
        target = archive / 'resumed_source_snapshot' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, target)
    migrated = output / 'checkpoints' / ('resume_episode_' + str(meta['episode']) + '_numeric_guard_v1.pt')
    if migrated.exists():
        raise FileExistsError('Inspect existing migration checkpoint before retrying')
    # No model/optimizer tensor is edited or converted. Old RNG/config remain.
    payload['metadata'] = dict(meta, source_sha256=current, resume_provenance=dict(
        archive=str(archive), original_checkpoint_sha256=record['original_checkpoint_sha256']))
    torch.save(payload, migrated)
    record['resume_checkpoint'] = str(migrated)
    record['resume_checkpoint_sha256'] = train.base.sha256(migrated)
    (archive / 'migration.json').write_text(json.dumps(record, indent=2))
    return migrated, archive


def main():
    # Only inspect processes whose command line is this experiment's train.py.
    matches = subprocess.check_output(['pgrep', '-af', str(runtime.HERE / 'train.py')], text=True) if subprocess.run(
        ['pgrep', '-f', str(runtime.HERE / 'train.py')], stdout=subprocess.DEVNULL).returncode == 0 else ''
    if matches:
        raise RuntimeError('This experiment already has a training process: ' + matches)
    checkpoint, archive = prepare_resume()
    unit = 'ppo-candidate-supply-demand-resume1500-' + datetime.now().strftime('%Y%m%d-%H%M%S')
    log = runtime.OUTPUT.parent / 'xor_attention.stdout.log'
    command = ['systemd-run', '--user', '--unit=' + unit,
        '--property=WorkingDirectory=' + str(ROOT), '--property=StandardOutput=append:' + str(log),
        '--property=StandardError=inherit', '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1',
        '--setenv=PYTHONUNBUFFERED=1', str(ROOT / '.venv/bin/python'), '-u', str(runtime.HERE / 'train.py'),
        '--device', 'cuda', '--episodes', '1500', '--resume', str(checkpoint)]
    subprocess.run(command, check=True, cwd=ROOT)
    status = subprocess.check_output(['systemctl', '--user', 'show', unit + '.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus,InvocationID'], text=True)
    saved = dict(unit=unit + '.service', output=str(runtime.OUTPUT), checkpoint=str(checkpoint),
        archive=str(archive), stdout=str(log), status=status, command=command,
        automatic_followup=False)
    (archive / 'launch.json').write_text(json.dumps(saved, indent=2))
    print(json.dumps(saved, indent=2), flush=True)


if __name__ == '__main__':
    main()

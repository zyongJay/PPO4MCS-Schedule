"""K1 -> K3 -> K4, independent of the concurrently running learning-rate queue."""
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import time
import traceback
from common import HERE, ROOT, RESULTS, PLAN, ENV, command, verify_sources, write, now, sha

STATE = dict(status='starting', created_at=now(), concurrency=1, episodes_per_run=1500,
             concurrent_with_lr_queue=True, wait_for_external_gpu_processes=False,
             current_num_aggre=None, current_stage=None,
             jobs=[dict(key=j['key'], num_aggre=j['num_aggre'], output=j['output'], status='pending') for j in PLAN['jobs']])


def publish():
    STATE['updated_at'] = now(); write(HERE/'status.json', STATE); write(RESULTS/'status.json', STATE)


def stage(job, slot, name, cmd):
    verify_sources()
    folder = HERE/'runs'/job['key']; folder.mkdir(parents=True, exist_ok=True)
    record = folder/(name+'.json'); assert not record.exists()
    logfile = folder/(name+'.log'); started = time.perf_counter()
    STATE.update(status='running', current_num_aggre=job['num_aggre'], current_stage=name)
    with logfile.open('w') as stream:
        child = subprocess.Popen(cmd, cwd=ROOT, env=ENV, stdout=stream, stderr=subprocess.STDOUT)
        info = dict(stage=name, num_aggre=job['num_aggre'], pid=child.pid, command=cmd, log=str(logfile), started_at=now())
        slot.update(status='running', stage=name, pid=child.pid, log=str(logfile)); write(record, info); publish()
        code = child.wait()
    info.update(returncode=code, finished_at=now(), elapsed_seconds=time.perf_counter()-started)
    write(record, info); slot.pop('pid', None); publish()
    return code


def resume_candidate(job):
    output = Path(job['output']); checkpoint = output/'checkpoints/latest_model.pt'
    if not checkpoint.exists() or (output/'completed.json').exists():
        return None
    import torch
    torch.set_num_threads(1)
    meta = torch.load(checkpoint, map_location='cpu', weights_only=False)['metadata']
    if not (0 < meta['episode'] < 1500 and meta['config'] == job['config'] and meta['source_sha256'] == PLAN['source_sha256']):
        return None
    try:
        with (output/'training_log.csv').open() as f:
            rows = list(csv.DictReader(f))
        with (output/'updates.csv').open() as f:
            updates = list(csv.DictReader(f))
    except FileNotFoundError:
        return None
    if [int(float(r['episode'])) for r in rows] != list(range(1, meta['episode']+1)):
        return None
    if len(updates) != meta['update_index'] or int(float(updates[-1]['episode'])) != meta['episode']:
        return None
    return dict(checkpoint=str(checkpoint), sha256=sha(checkpoint), episode=meta['episode'],
                unchanged_config=True, unchanged_numeric_thresholds=True, csv_checkpoint_boundary_verified=True)


def verify_complete(job):
    verify_sources(); output = Path(job['output'])
    cfg = json.loads((output/'config.json').read_text()); done = json.loads((output/'completed.json').read_text())
    assert done['episode'] == 1500 and done['updates'] == 188
    assert all(cfg[k] == v for k, v in job['config'].items())
    assert cfg['num_aggre'] == job['num_aggre'] and cfg['device'] == 'cuda'
    assert cfg['source_sha256'] == PLAN['source_sha256'] and cfg['aggregation'] == job['aggregation']
    with (output/'training_log.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert [int(float(r['episode'])) for r in rows] == list(range(1, 1501))
    with (output/'updates.csv').open() as f:
        updates = list(csv.DictReader(f))
    assert len(updates) == 188
    assert all((output/'checkpoints'/n).is_file() for n in ('initial_model.pt', 'best_model.pt', 'latest_model.pt'))
    assert json.loads((output/'num_aggre_experiment.json').read_text())['fresh_initialization_verified']
    result = dict(passed=True, verified_at=now(), episodes=1500, updates=188, num_aggre=job['num_aggre'],
                  selection=done['selection'], actor_parameters=cfg['actor_parameters'], critic_parameters=cfg['critic_parameters'],
                  max_cuda_reserved_mib=max(float(r['cuda_peak_reserved_mib']) for r in updates),
                  total_ppo_seconds=sum(float(r['ppo_seconds']) for r in updates))
    write(HERE/'runs'/job['key']/'formal_verification.json', result)
    return result


def summarize():
    rows = []
    for job, slot in zip(PLAN['jobs'], STATE['jobs']):
        row = dict(num_aggre=job['num_aggre'], actor_lr=3e-4, critic_lr=5e-4, status=slot['status'],
                   episode=slot.get('verification', {}).get('episodes'), best_episode=None,
                   best_validation_success_rate=None, best_validation_net_profit=None, output=job['output'])
        if slot['status'] == 'completed':
            s = slot['verification']['selection']
            row.update(best_episode=s['selected_episode'], best_validation_success_rate=s['selected_success'], best_validation_net_profit=s['selected_profit'])
        rows.append(row)
    write(RESULTS/'training_summary.json', rows)
    with (RESULTS/'training_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    preflight = json.loads((HERE/'preflight_completed.json').read_text()); assert preflight['passed']
    assert preflight['wrapper_sha256'] == sha(HERE/'run_training.py') and preflight['common_sha256'] == sha(HERE/'common.py')
    assert not (HERE/'status.json').exists(), 'Refuse duplicate queue'
    # Deliberately separate lock: lr_comp owns .env_fixed_gpu_training_queue.lock.
    with (ROOT/'.num_aggre_gpu_training_queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(HERE/'queue_source.json', {n:sha(HERE/n) for n in ('run_queue.py', 'run_training.py', 'common.py', 'plan.json')})
        publish(); summarize()
        for job, slot in zip(PLAN['jobs'], STATE['jobs']):
            try:
                for suffix in ('cpu', 'cpu_resume', 'cuda'):
                    report = json.loads((HERE/'preflight'/f"{job['key']}_{suffix}.json").read_text())
                    assert report['passed'] and report['source_sha256'] == PLAN['source_sha256']
                    assert report['wrapper_sha256'] == sha(HERE/'run_training.py')
                assert not Path(job['output']).exists()
                code = stage(job, slot, 'formal_training', command(job))
                if code:
                    candidate = resume_candidate(job)
                    if candidate:
                        slot['resume'] = candidate; publish()
                        code = stage(job, slot, 'resume_once_unchanged', command(job, resume=True))
                assert code == 0, 'Training failed; see '+slot['log']
                slot.update(status='completed', completed_at=now(), verification=verify_complete(job)); slot.pop('stage', None); publish()
            except Exception:
                slot.update(status='failed', failed_at=now(), error=traceback.format_exc()); slot.pop('pid', None)
                write(HERE/'runs'/job['key']/'failed.json', dict(failed_at=now(), error=slot['error'])); publish()
                print(slot['error'], flush=True)
            summarize()
        STATE.update(status='completed' if all(s['status'] == 'completed' for s in STATE['jobs']) else 'completed_with_failures',
                     current_num_aggre=None, current_stage=None, finished_at=now())
        publish(); summarize(); write(HERE/'completed.json', STATE); write(RESULTS/'completed.json', STATE)
        print('DEPTH_QUEUE_FINISHED '+STATE['status'], flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        write(HERE/'queue_failed.json', dict(failed_at=now(), error=traceback.format_exc()))
        raise

"""Launch one detached serial depth queue concurrently with the existing lr queue."""
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from common import HERE, ROOT, RESULTS, PLAN, PYTHON, verify_sources, sha, write, now


def main():
    p = json.loads((HERE/'preflight_completed.json').read_text()); assert p['passed']
    assert p['wrapper_sha256'] == sha(HERE/'run_training.py') and p['common_sha256'] == sha(HERE/'common.py')
    assert not (HERE/'launch.json').exists(), 'Refuse duplicate launch'
    verify_sources()
    for job in PLAN['jobs']:
        assert not Path(job['output']).exists()
        for suffix in ('cpu', 'cpu_resume', 'cuda'):
            assert json.loads((HERE/'preflight'/f"{job['key']}_{suffix}.json").read_text())['passed']
    unit = 'ppo-xorsgat-num-aggre-serial-'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu', '--format=csv'], text=True)
    cmd = ['systemd-run', '--user', '--unit='+unit, '--property=Type=exec', '--property=WorkingDirectory='+str(ROOT),
           '--property=StandardOutput=append:'+str(HERE/'queue.stdout.log'), '--property=StandardError=inherit',
           '--setenv=CUDA_VISIBLE_DEVICES=0', '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=OPENBLAS_NUM_THREADS=1',
           '--setenv=PYTHONUNBUFFERED=1', '--setenv=PYTHONDONTWRITEBYTECODE=1', PYTHON, '-B', '-u', str(HERE/'run_queue.py')]
    subprocess.run(cmd, cwd=ROOT, check=True)
    raw = subprocess.check_output(['systemctl', '--user', 'show', unit+'.service', '--property=ActiveState,SubState,MainPID,ExecMainStatus'], text=True)
    state = dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)
    info = dict(started_at=now(), unit=unit+'.service', command=cmd, state=state, concurrency=1, device='cuda',
                num_aggre_order=[j['num_aggre'] for j in PLAN['jobs']], actor_lr=3e-4, critic_lr=5e-4,
                episodes_per_run=1500, fresh_initialization=True, results_root=str(RESULTS), control=str(HERE),
                concurrent_with_lr_queue=True, wait_for_external_gpu_processes=False, live_metric_monitoring=False,
                automatic_fixed100_evaluation=False, gpu_before_launch=gpu)
    write(HERE/'launch.json', info); write(RESULTS/'launch.json', info)
    assert state['ActiveState'] == 'active' and int(state['MainPID']) > 0
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

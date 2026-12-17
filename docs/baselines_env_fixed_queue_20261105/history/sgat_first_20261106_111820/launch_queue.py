"""Launch exactly one audited, detached serial training queue."""
import json
from pathlib import Path
import subprocess
from common import HERE,ROOT,PLAN,PYTHON,now,sha,write


def main():
    assert json.loads((HERE/'cpu_preflight_completed.json').read_text())['passed']
    assert not (HERE/'launch.json').exists(), 'Refuse duplicate queue launch'
    for j in PLAN['jobs']:
        a=json.loads((HERE/'audits'/f"{j['key']}.json").read_text())
        assert a['passed'] and json.loads((HERE/'preflight'/f"{j['key']}_cpu.json").read_text())['passed']
        assert all(sha(ROOT/p)==h for p,h in a['source_sha256'].items())
        assert not Path(j['output']).exists()
    from datetime import datetime
    from zoneinfo import ZoneInfo
    unit=PLAN['unit']+'-recovery-'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    cmd=['systemd-run','--user','--unit='+unit,'--property=Type=exec',
        '--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(HERE/'queue.stdout.log'),'--property=StandardError=inherit',
        '--setenv=CUDA_VISIBLE_DEVICES=0','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=PYTHONUNBUFFERED=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
        PYTHON,'-B','-u',str(HERE/'run_queue.py')]
    subprocess.run(cmd,cwd=ROOT,check=True)
    raw=subprocess.check_output(['systemctl','--user','show',unit+'.service','--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    state=dict(line.split('=',1) for line in raw.splitlines() if '=' in line)
    info=dict(started_at=now(),unit=unit+'.service',command=cmd,startup_state=state,
        concurrency=1,after_unit=PLAN['after_unit'],model_order=[j['display_name'] for j in PLAN['jobs']],
        live_monitoring=False,fresh_training=True,full_episodes=1500,
        wait_for_external_gpu_processes=PLAN.get('wait_for_external_gpu_processes',True),
        resume_sgat_before_baselines=PLAN.get('resume_sgat_before_baselines',True),
        per_model_cpu_startup_checks_passed=True,gpu_startup_check_before_each_full_training=True,
        gpu_lock=str(ROOT/'.env_fixed_gpu_training_queue.lock'),automatic_fixed100_evaluation=False)
    write(HERE/'launch.json',info)
    assert state['ActiveState']=='active' and int(state['MainPID'])>0
    print(json.dumps({k:v for k,v in info.items() if k!='command'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

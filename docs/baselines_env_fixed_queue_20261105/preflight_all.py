"""Serial CPU native startup checks for all five models, including forecasting."""
import os
from pathlib import Path
import subprocess
from common import HERE,ROOT,PLAN,PYTHON,write,now


def main():
    folder=HERE/'preflight';folder.mkdir(exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(HERE/'matplotlib_cpu'))
    def run(cmd,name):
        write(HERE/'cpu_preflight_status.json',dict(status='running',stage=name,updated_at=now(),command=cmd))
        with (folder/(name+'.log')).open('w') as log:subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for j in PLAN['jobs']:
        run([PYTHON,'-B',str(HERE/'audit_model.py'),'--key',j['key']],j['key']+'_audit')
        cmd=[PYTHON,'-B',str(HERE/'startup_check.py'),'--key',j['key'],'--device','cpu']
        if j['key']=='mfcscn':
            base=Path(j['cpu_root'])
            run([PYTHON,'-B','-m','experiments.baselines.mfcscn.forecasting.collect','--output-dir',str(base/'forecast_data'),'--seed-start','42','--scenario-count','3','--max-steps','200'],'mfcscn_forecast_cpu_collect')
            run([PYTHON,'-B','-m','experiments.baselines.mfcscn.forecasting.fit','--data-dir',str(base/'forecast_data'),'--output-dir',str(base/'forecaster'),'--threads','1'],'mfcscn_forecast_cpu_fit')
            cmd+=['--forecaster',str(base/'forecaster')]
        run(cmd,j['key']+'_cpu')
        print('CPU_STARTUP_PASSED '+j['display_name'],flush=True)
    write(HERE/'cpu_preflight_completed.json',dict(passed=True,completed_at=now(),models=[j['key'] for j in PLAN['jobs']],native_entrypoints=True,optimizer_steps=True,checkpoint_save_load=True,forecast_rebuilt_in_cpu_smoke=True))
    write(HERE/'cpu_preflight_status.json',dict(status='completed',updated_at=now()))


if __name__=='__main__':main()

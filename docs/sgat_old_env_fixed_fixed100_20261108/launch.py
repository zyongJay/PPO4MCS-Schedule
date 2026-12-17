"""Launch the SGAT fixed100 evaluation once, independently of this terminal."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
ROOT,OUT=Path(PLAN['root']),Path(PLAN['output'])


def main():
    assert json.loads((OUT/'preflight.json').read_text())['passed']
    assert not (OUT/'failed.json').exists()
    assert not (OUT/'launch.json').exists(),'Refuse duplicate evaluation launch'
    manifest=json.loads((OUT/'manifest.json').read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha(HERE/'evaluate.py')==manifest['evaluator_sha256']
    assert all(sha(ROOT/p)==h for p,h in manifest['current_source_sha256'].items())
    assert all(sha(p['checkpoint'])==p['checkpoint_sha256'] for p in manifest['policies'].values())
    unit='ppo-sgat-old-best240-envfixed-fixed100-'+datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
    command=['systemd-run','--user','--unit='+unit,'--property=Type=exec',
        '--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(OUT/'evaluation.stdout.log'),
        '--property=StandardError=inherit','--setenv=OMP_NUM_THREADS=1',
        '--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONUNBUFFERED=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
        str(ROOT/'.venv/bin/python'),'-B','-u',str(HERE/'evaluate.py')]
    subprocess.run(command,cwd=ROOT,check=True)
    raw=subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    state=dict(line.split('=',1) for line in raw.splitlines() if '=' in line)
    record=dict(started_at=datetime.now().astimezone().isoformat(),unit=unit+'.service',
        command=command,output=str(OUT),startup_state=state,workers=PLAN['workers'],device='cpu',
        scenes=100,steps_per_scene=200,models=['sgat_old_best240'],live_monitoring=False,
        primary_metrics=['charge_success_rate','total_ev_charging_net_profit','avg_fcs_idle_time_min',
            'avg_mcs_idle_time_min','avg_mcs_movement_cost','avg_mcs_ev_charging_revenue',
            'avg_ev_detour_distance_km','avg_ev_charging_delay_min'],
        completion_outputs=['summary.csv','summary.json','scenarios.csv','matching_events.csv','REPORT.md','completed.json'])
    for path in (OUT/'launch.json',HERE/'launch.json'):
        path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    assert state['ActiveState']=='active' and int(state['MainPID'])>0
    print(json.dumps({k:v for k,v in record.items() if k!='command'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

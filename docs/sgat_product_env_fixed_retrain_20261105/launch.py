"""Launch the audited fresh run as an independent systemd user service."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.candidate_cross_channel_v1.product_attention import train


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    audit=json.loads((HERE/'audit.json').read_text())
    assert audit['passed'] and all(s['trajectory_mismatch']==0 and s['energy_mismatch']==0 for s in audit['scenes'])
    assert '\nOK\n' in (HERE/'model_preflight.log').read_text()
    assert train.source_hashes()==audit['source_sha256'], 'Sources changed after audit'
    output=Path(plan['output'])
    assert not output.exists(), 'Refusing to reuse output directory'
    record=HERE/'launch.json'
    assert not record.exists(), 'Refusing duplicate launch'
    import torch
    assert torch.cuda.is_available(), 'CUDA unavailable'
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv'],text=True)
    cmd=['systemd-run','--user','--unit='+plan['unit'],
         '--property=Type=exec','--property=WorkingDirectory='+str(ROOT),
         '--property=StandardOutput=append:'+plan['stdout'],'--property=StandardError=inherit',
         '--setenv=CUDA_VISIBLE_DEVICES=0','--setenv=OMP_NUM_THREADS=1',
         '--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
         '--setenv=PYTHONUNBUFFERED=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
         '--setenv=MPLCONFIGDIR='+str(HERE/'matplotlib'),*plan['command']]
    subprocess.run(cmd,cwd=ROOT,check=True)
    unit=plan['unit']+'.service'
    state=subprocess.check_output(['systemctl','--user','show',unit,
             '--property=ActiveState,SubState,MainPID,InvocationID,ExecMainStatus'],text=True)
    info=dict(plan,unit=unit,started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              systemd_command=cmd,state=dict(line.split('=',1) for line in state.splitlines() if '=' in line),
              gpu_before_launch=gpu,source_sha256=audit['source_sha256'],
              fresh_weights_verified_against_historical_initial=True,
              sgat_model='product_attention_candidate_cross_channel',routing_rule='sgcn_sign_product',
              automatic_fixed100_evaluation=False,
              detach='systemd user service, independent of this chat or terminal')
    record.write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k not in ('source_sha256','systemd_command')},ensure_ascii=False,indent=2))
    assert info['state']['ActiveState']=='active' and int(info['state']['MainPID'])>0


if __name__=='__main__':
    main()

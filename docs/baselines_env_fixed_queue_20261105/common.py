"""Queue paths, atomic records and native training arguments."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
ROOT=Path(PLAN['root'])
PYTHON=PLAN['python']


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp.json');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temporary.replace(path)
def job_by_key(key):return next(j for j in PLAN['jobs'] if j['key']==key)
def startup_output(job,device):
    if device not in ('cpu','cuda'):raise ValueError('Unsupported startup device: '+device)
    return job['gpu_output' if device=='cuda' else 'cpu_output']
def arguments(config):
    args=[]
    for key,value in config.items():
        if key=='reward':continue
        if isinstance(value,(str,int,float)) and not isinstance(value,bool):args+=['--'+key.replace('_','-'),str(value)]
        else:raise ValueError('Unsupported CLI configuration '+key)
    return args

def startup_config(job,config):
    c=dict(config)
    c.update(episodes=2,max_steps=16,episodes_per_update=1,eval_count=1,eval_every=1,checkpoint_every=1,torch_threads=1)
    if job['kind'].startswith('ppo'):c.update(epochs=1,minibatch=32,microbatch=16)
    else:c.update(batch_size=8,microbatch=4,gradient_steps=2,warmup=8,replay_capacity=128)
    return c

def command(job,mode='formal',device='cuda',forecaster=None):
    audit=json.loads((HERE/'audits'/f"{job['key']}.json").read_text())
    cfg=audit['config'] if mode=='formal' else startup_config(job,audit['config'])
    output=job['output'] if mode=='formal' else startup_output(job,device)
    cmd=[PYTHON,'-B','-u','-m',job['module'],'--device',device,'--output-dir',output,*arguments(cfg)]
    if job['key']=='mfcscn':
        if not forecaster:raise ValueError('Explicit repaired predictor required')
        cmd+=['--forecaster',str(forecaster)]
    return cmd

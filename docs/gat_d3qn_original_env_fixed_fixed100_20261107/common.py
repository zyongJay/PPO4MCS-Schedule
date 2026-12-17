"""Read-only plan and atomic queue records."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
ROOT=Path(PLAN['root'])
PYTHON=str(ROOT/'.venv/bin/python')
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',MPLCONFIGDIR=str(HERE/'matplotlib'))
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(p)
def tasks():return [(job,kind) for job in PLAN['jobs'] for kind in PLAN['kinds']]
def command(job,kind):return [PYTHON,'-B','-u',str(HERE/'evaluate.py'),'--key',job['key'],'--kind',kind]
def verify_preflight(job,kind):
    out=Path(job['outputs'][kind]);report=json.loads((out/'preflight.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
    assert report['passed'] and (report['key'],report['kind'])==(job['key'],kind)
    assert sha(HERE/'evaluate.py')==manifest['evaluator_sha256']
    assert all(sha(ROOT/p)==h for p,h in manifest['current_source_sha256'].items())
    assert sha(manifest['dataset']['path'])==manifest['dataset']['sha256']
    assert sha(PLAN['reference'])==PLAN['reference_sha256']
    for info in manifest['policies'].values():assert sha(info['checkpoint'])==info['checkpoint_sha256']
    assert not (out/'failed.json').exists()
    return out

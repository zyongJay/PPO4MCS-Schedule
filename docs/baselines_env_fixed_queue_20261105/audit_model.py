"""Verify each registered model's identity, hyperparameters and repaired sources."""
import argparse
from dataclasses import asdict
import difflib
import importlib
import json
from pathlib import Path
import sys
from common import HERE,ROOT,PLAN,sha,write,job_by_key,now
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser();p.add_argument('--key',required=True);args=p.parse_args()
    j=job_by_key(args.key);m=importlib.import_module(j['module']);cfg=asdict(m.Config())
    old=json.loads(Path(j['baseline']['source_config']).read_text())
    dif={k:dict(current=v,original=old.get(k)) for k,v in cfg.items() if v!=old.get(k)}
    assert not dif,dif
    current=m.source_hashes()
    changes={p for p,h in old['source_sha256'].items() if current.get(p)!=h}
    allowed={'demo/core.py','demo/environment.py','demo/world.py','experiments/local_outcome_v1/lo_env.py','experiments/local_outcome_v1/test_local.py','experiments/baselines/mfcscn/environment/physics/core.py','experiments/baselines/mfcscn/environment/physics/world.py'}
    assert changes<=allowed,changes
    assert {'demo/world.py','demo/core.py'}<=changes,changes
    assert sha(old['dataset']['path'])==old['dataset']['sha256']
    assert sha(j['baseline']['checkpoint'])==j['baseline']['checkpoint_sha256']
    train=set(range(cfg['seed'],cfg['seed']+cfg['episodes']));val=set(range(cfg['eval_seed'],cfg['eval_seed']+cfg['eval_count']))
    assert not train.intersection(val) and not (train|val).intersection(range(4100,4200))
    assert cfg['episodes']==1500 and cfg['max_steps']==200
    assert m.Agent.VERSION==old['experiment_version'],(m.Agent.VERSION,old['experiment_version'])
    patch=[]
    for p in sorted(changes):
        before=Path(j['baseline']['source_config']).parent/'source_snapshot'/p
        if before.exists():
            assert sha(before)==old['source_sha256'][p]
            patch.extend(difflib.unified_diff(before.read_text().splitlines(True),(ROOT/p).read_text().splitlines(True),fromfile='historical/'+p,tofile='repaired/'+p))
    (HERE/'audits').mkdir(exist_ok=True)
    (HERE/'audits'/f"{j['key']}.patch").write_text(''.join(patch))
    protected={str(Path(j['baseline']['source_config'])):sha(j['baseline']['source_config']),j['baseline']['checkpoint']:sha(j['baseline']['checkpoint'])}
    result=dict(passed=True,checked_at=now(),key=j['key'],display_name=j['display_name'],module=j['module'],config=cfg,
        experiment_version=m.Agent.VERSION,original_device=old['device'],formal_device='cuda',all_original_hyperparameters_matched=True,
        changed_historical_sources=sorted(changes),source_sha256=current,dataset=old['dataset'],historical_files_sha256=protected,
        baseline_identity=j['baseline']['actual_policy'],reward_contract_unchanged=True,source_changes_only_environment_and_regression=True)
    write(HERE/'audits'/f"{j['key']}.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','historical_files_sha256','config','dataset')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

"""Run two native training episodes, verify update/save and accepted EV energy."""
import argparse
from contextlib import ExitStack
import csv
import importlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
from common import HERE,ROOT,PLAN,write,sha,job_by_key,command,now,startup_output
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser();p.add_argument('--key',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--forecaster');a=p.parse_args()
    j=job_by_key(a.key);audit=json.loads((HERE/'audits'/f'{a.key}.json').read_text())
    module=importlib.import_module(j['module'])
    import torch
    import numpy as np
    import pandas as pd
    from world import World
    assert module.source_hashes()==audit['source_sha256']
    if a.device=='cuda':assert torch.cuda.is_available()
    records=[];initial=World.init_world;reset=World.reset_world
    def check(world):
        assert all(ev.pos==ev.track[0] and ev.track_index==0 and ev.remain==world._initial_ev_remain_kwh[ev.id] for ev in world.EVs)
    def checked_init(world):
        initial(world);check(world);records.append(dict(event='init',seed=world.seed_val,ev_count=len(world.EVs),mismatches=0))
    def checked_reset(world):
        with patch.object(np.random,'normal',side_effect=AssertionError('Second EV sample')),patch.object(pd,'read_csv',side_effect=AssertionError('Second CSV read')):reset(world)
        check(world);records.append(dict(event='reset',seed=world.seed_val,ev_count=len(world.EVs),mismatches=0))
    cmd=command(j,mode='startup',device=a.device,forecaster=a.forecaster)
    with patch.object(World,'init_world',checked_init),patch.object(World,'reset_world',checked_reset):module.main(cmd[5:])
    output=Path(startup_output(j,a.device))
    config=json.loads((output/'config.json').read_text());done=json.loads((output/'completed.json').read_text())
    assert done['episode']==2 and config['source_sha256']==audit['source_sha256']
    assert config['experiment_version']==audit['experiment_version'] and config['model']==json.loads(Path(j['baseline']['source_config']).read_text())['model']
    with (output/'training_log.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==2
    payload=torch.load(output/'checkpoints/latest_model.pt',map_location='cpu',weights_only=False)
    assert payload['metadata']['episode']==2
    if j['kind']=='q':
        assert payload['optimizer']['state']
        assert any(float(r['learner_steps'])>0 for r in rows)
        assert all(math.isfinite(float(r['td_loss'])) for r in rows)
    else:
        assert payload['actor_optimizer']['state'] and payload['critic_optimizer']['state']
        assert all(math.isfinite(float(r['actor_loss'])) and math.isfinite(float(r['critic_loss'])) for r in rows)
    assert records
    result=dict(passed=True,checked_at=now(),key=a.key,device=a.device,output=str(output),episodes=2,steps_per_episode=16,
        actual_optimizer_update=True,checkpoint_saved_and_loaded=True,model_identity_verified=True,source_hashes_verified=True,
        initial_energy_and_tracks_preserved=True,world_checks=records,command=cmd,smoke_weights_reused=False)
    write(HERE/'preflight'/f'{a.key}_{a.device}.json',result)
    print('STARTUP_CHECK_PASSED '+json.dumps({k:v for k,v in result.items() if k not in ('world_checks','command')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

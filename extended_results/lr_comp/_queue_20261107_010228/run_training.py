"""Use native XORSGAT training; bind only its output root to user-requested lr_comp."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict,replace
import gc
import json
import math
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from common import HERE,PLAN,ROOT,RESULTS,now,sha,write,job_for,config_for,arguments,verify_sources
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--lr',type=float,choices=(.0001,.001,.005),required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda');parser.add_argument('--smoke',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();assert not (args.smoke and args.resume)
    job=job_for(args.lr);cfg=config_for(job,args.smoke)
    output=Path(job['cpu_smoke' if args.device=='cpu' else 'gpu_smoke'] if args.smoke else job['output']).resolve()
    assert output.is_relative_to(RESULTS.resolve())
    if not args.resume:assert not output.exists(),'Refuse existing fresh-run output'
    verify_sources()
    import torch
    import numpy as np
    import pandas as pd
    from experiments.candidate_cross_channel_v1 import train,runtime
    from world import World
    assert train.source_hashes()==PLAN['source_sha256']
    expected=replace(train.Config(),actor_lr=args.lr,critic_lr=args.lr)
    assert asdict(expected)==job['config'];train.validate_config(expected)
    torch.set_num_threads(1)
    if args.device=='cuda':assert torch.cuda.is_available()
    reference=torch.load(PLAN['reference_initial_checkpoint'],map_location='cpu',weights_only=False)
    records=[];proofs=[]
    original_init,original_reset=World.init_world,World.reset_world
    def check(world):
        assert len(world.EVs)==300
        assert all(e.pos==e.track[0] and e.track_index==0 and e.remain==world._initial_ev_remain_kwh[e.id] for e in world.EVs)
    def init(world):
        original_init(world);check(world);records.append(dict(event='init',seed=world.seed_val,mismatches=0))
    def reset(world):
        with patch.object(np.random,'normal',side_effect=AssertionError('Second EV energy sample')),patch.object(pd,'read_csv',side_effect=AssertionError('Second CSV read')):
            original_reset(world)
        check(world);records.append(dict(event='reset',seed=world.seed_val,mismatches=0))
    original_save=train.base.save
    def save(agent,path,native_cfg,episode,index,selection,hashes):
        assert native_cfg.actor_lr==native_cfg.critic_lr==args.lr
        assert all(group['lr']==args.lr for optimizer in (agent.actor_optimizer,agent.critic_optimizer) for group in optimizer.param_groups)
        if Path(path).name=='initial_model.pt':
            for name,module in (('actor',agent.actor),('critic',agent.critic)):
                state=module.state_dict();assert state.keys()==reference[name].keys()
                assert all(torch.equal(value.detach().cpu(),reference[name][key]) for key,value in state.items()),name
            assert not agent.actor_optimizer.state and not agent.critic_optimizer.state
            proofs.append(dict(episode=episode,actor_critic_bit_identical_to_seed42_reference=True,empty_optimizer_state=True))
        original_save(agent,path,native_cfg,episode,index,selection,hashes)
        if Path(path).name=='initial_model.pt':
            provenance=dict(created_at=now(),lr=args.lr,actor_lr=args.lr,critic_lr=args.lr,smoke=args.smoke,
                fresh_initialization_verified=True,initial_weights_proof=proofs[-1],reference_initial_sha256=PLAN['reference_initial_sha256'],
                native_entry='experiments.candidate_cross_channel_v1.train.main',
                output_root_binding='process-local runtime.OUTPUT=extended_results/lr_comp; native model, PPO, reward, environment and parameter validators unchanged',
                wrapper_sha256=sha(__file__),common_sha256=sha(HERE/'common.py'),plan_sha256=sha(HERE/'plan.json'))
            write(output/'lr_experiment.json',provenance)
            for name in ('run_training.py','common.py','plan.json'):
                dest=output/'source_snapshot/lr_comp_control'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(HERE/name,dest)
            write(HERE/'runs'/job['key']/('initial_'+('smoke_'+args.device if args.smoke else 'formal')+'.json'),provenance)
    native_args=['--device',args.device,'--output-dir',str(output),*arguments(cfg)]
    if args.resume:native_args+=['--resume',str(output/'checkpoints/latest_model.pt')]
    print('LR_TRAINING '+json.dumps(dict(lr=args.lr,device=args.device,smoke=args.smoke,resume=args.resume,output=str(output),episodes=cfg['episodes'])),flush=True)
    with ExitStack() as stack:
        # The native entry accepts arbitrary positive learning rates but restricts
        # output paths. Scope that path binding to this dedicated process only.
        stack.enter_context(patch.object(runtime,'OUTPUT',RESULTS))
        stack.enter_context(patch.object(train.base,'save',save))
        if args.smoke:
            stack.enter_context(patch.object(World,'init_world',init));stack.enter_context(patch.object(World,'reset_world',reset))
        train.main(native_args)
    verify_sources()
    saved=json.loads((output/'config.json').read_text())
    assert all(saved[k]==v for k,v in cfg.items()) and saved['aggregation']==PLAN['aggregation']
    assert saved['source_sha256']==PLAN['source_sha256'] and saved['dataset']==PLAN['dataset']
    if args.smoke:
        assert proofs and records
        with (output/'training_log.csv').open() as stream:rows=list(csv.DictReader(stream))
        assert len(rows)==2 and all(math.isfinite(float(row[k])) for row in rows for k in ('actor_loss','critic_loss'))
        payload=torch.load(output/'checkpoints/latest_model.pt',map_location='cpu',weights_only=False)
        assert payload['metadata']['episode']==2
        assert payload['actor_optimizer']['state'] and payload['critic_optimizer']['state']
        assert any(not torch.equal(value,reference['actor'][key]) for key,value in payload['actor'].items())
        assert any(not torch.equal(value,reference['critic'][key]) for key,value in payload['critic'].items())
        loaded,meta=runtime.Agent.load(output/'checkpoints/latest_model.pt','cpu',optimizers=True)
        assert meta['episode']==2
        assert all(g['lr']==args.lr for optimizer in (loaded.actor_optimizer,loaded.critic_optimizer) for g in optimizer.param_groups)
        report=dict(passed=True,checked_at=now(),lr=args.lr,device=args.device,output=str(output),episodes=2,steps=16,
            actual_actor_and_critic_updates=True,checkpoint_saved_and_loaded=True,shared_optimizer_lr_verified=True,
            fresh_seed42_weights_equal_reference=True,initial_energy_and_tracks_preserved=True,world_checks=records,
            source_sha256=PLAN['source_sha256'],wrapper_sha256=sha(__file__),common_sha256=sha(HERE/'common.py'),smoke_weights_reused=False)
        write(HERE/'preflight'/f"{job['key']}_{args.device}.json",report)
        print('PREFLIGHT_PASSED '+str(args.lr)+' '+args.device,flush=True)


if __name__=='__main__':main()

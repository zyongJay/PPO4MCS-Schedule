"""EV600/700 add-on; reuse original rule functions without editing live code."""
import argparse
import importlib.util
from pathlib import Path
import sys
import json

sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parent
BASE=CODE.parent
sys.path.insert(0,str(BASE))
from protocol import (ROOT,SEEDS,HORIZON,POLICIES,MCS_COUNTS,output,cell,references,
                      verify_physics,now,sha,write_json,write_csv,summarize)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',choices=POLICIES,required=True)
    parser.add_argument('--mcs',type=int,choices=MCS_COUNTS,required=True)
    parser.add_argument('--evs',type=int,choices=(600,700),required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    spec=importlib.util.spec_from_file_location('original_rule_worker',BASE/'evaluate_scale.py')
    shared=importlib.util.module_from_spec(spec); spec.loader.exec_module(shared)
    context=shared.bootstrap(args.policy,args.mcs,args.evs)
    _,_,_,_,_,metrics,definitions,saved,generation=context
    ref,ref_hashes=references(args.mcs,args.evs)
    if args.check:
        row=shared.rollout(context,args.policy,args.mcs,args.evs,4100,ref[0],steps=8)
        out=output(args.policy)/'validation/ev_extension'; out.mkdir(parents=True,exist_ok=True)
        write_json(out/f'm{args.mcs}_ev{args.evs}.json',dict(passed=True,checked_at=now(),
            full_initial_state_equal_to_RL=True,metrics=row,generation=generation))
        print(f'CHECK_PASSED {args.policy} M{args.mcs} EV{args.evs}',flush=True); return
    out=cell(args.policy,args.mcs,args.evs); out.mkdir(exist_ok=False)
    sources={str(p.relative_to(ROOT)):sha(p) for p in (*BASE.glob('*.py'),*CODE.glob('*.py'))}
    for relative in (f'experiments/baselines/{args.policy}/policy.py',
                     'experiments/baselines/common/environment.py',
                     'experiments/baselines/nodeonly/self_feature/evaluation/metrics.py'):
        sources[relative]=sha(ROOT/relative)
    write_json(out/'manifest.json',dict(started_at=now(),policy=POLICIES[args.policy],
        test_counts=dict(fcs=5,mcs=args.mcs,ev=args.evs),seeds=SEEDS,max_steps=HORIZON,
        checkpoint=None,training=False,device='cpu',source_sha256=sources,
        shared_source_sha256=saved['source_sha256'],dataset=saved['dataset'],generation=generation,
        reference_result_sha256=ref_hashes,initial_state_parity_required_every_scene=True,
        top_k=10,quasi_capacity=9,neural_forward=False,model_observations=False,
        neural_graph_construction=False,reward_computation=False,auxiliary_loss_computation=False,
        selection='always Stay during Serve' if args.policy=='static' else 'uniform over legal IDs including Stay',
        random_uniform='default_rng(SeedSequence([scenario_seed,step,mcs_id,0])).random()',metrics=definitions))
    rows=[]
    for index,(seed,reference) in enumerate(zip(SEEDS,ref)):
        row=shared.rollout(context,args.policy,args.mcs,args.evs,seed,reference)
        write_csv(out/'scenarios.csv',[row],append=True); rows.append(row)
        if index==0 or (index+1)%10==0:
            print(json.dumps(dict(policy=args.policy,mcs=args.mcs,evs=args.evs,
                                  complete=index+1,total=100,success=row['charge_success_rate'])),flush=True)
    verify_physics()
    for relative,digest in {**sources,**ref_hashes}.items():
        if sha(ROOT/relative)!=digest: raise ValueError('Source/reference changed: '+relative)
    summary=summarize(args.policy,args.mcs,args.evs,rows,metrics)
    write_json(out/'summary.json',summary); write_csv(out/'summary.csv',[summary])
    write_json(out/'completed.json',dict(completed_at=now(),policy=POLICIES[args.policy],
        scenarios=100,num_mcs=args.mcs,num_ev=args.evs,initial_states_equal_to_RL=True,
        source_reference_dataset_unchanged=True))
    print('COMPLETE '+str(out),flush=True)


if __name__=='__main__': main()

"""Add EV600/700 for RL, then append both rule baselines after their base run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parent
MODEL=CODE.parent
sys.path.insert(0,str(MODEL))
from protocol import ROOT,HERE,SEEDS,CHECKPOINT,directory,verify_sources,now,sha,read_csv,write_json

RULE=ROOT/'extended_results/rule_baselines'
MCS=(10,20,30,40,50)
NEW_EV=(600,700)
RL_CASES=[(m,n) for n in reversed(NEW_EV) for m in reversed(MCS)]
RULE_CASES=[(p,m,n) for m,n in RL_CASES for p in ('static','random')]


def original_inventory():
    result={}
    for m in MCS:
        for n in (100,200,300,400,500):
            for path in directory(n,m).iterdir():
                if path.is_file(): result[str(path.relative_to(ROOT))]=sha(path)
    return result


def execute(case,rule=False,check=False):
    if rule:
        p,m,n=case
        worker=RULE/'ev_extension/evaluate_scale.py'
        command=[sys.executable,'-B','-u',str(worker),'--policy',p,'--mcs',str(m),'--evs',str(n)]
        label=f'{p}_m{m}_ev{n}'
    else:
        m,n=case
        command=[sys.executable,'-B','-u',str(MODEL/'mcs_extension/evaluate_scale.py'),
                 '--mcs',str(m),'--evs',str(n)]
        label=f'xor_m{m}_ev{n}'
    if check: command.append('--check')
    logs=CODE/'logs'; logs.mkdir(exist_ok=True)
    path=logs/f'{"check_" if check else ""}{label}.log'
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    with path.open('x') as stream:
        subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    print(('VALIDATED ' if check else 'FINISHED ')+label,flush=True)


def archive_outputs(folder,label):
    target=CODE/'previous_outputs'/label; target.mkdir(parents=True,exist_ok=False)
    names=['combined_summary.csv','combined_summary.json','REPORT.md','completed.json',
           'business_plots_manifest.json','plots_manifest.json']
    for path in folder.glob('*_vs_evs.*'):
        if path.suffix in ('.png','.svg'): names.append(path.name)
    records={}
    for name in names:
        path=folder/name
        if path.is_file(): shutil.copy2(path,target/name); records[name]=sha(path)
    write_json(target/'archive_manifest.json',dict(archived_at=now(),original=str(folder),sha256=records))


def audit_rl():
    original=json.loads((directory(500)/'scene_identities.json').read_text())
    largest=json.loads((directory(700,50)/'scene_identities.json').read_text())
    for m,n in RL_CASES:
        old=json.loads((directory(500,m)/'scene_identities.json').read_text())
        current=json.loads((directory(n,m)/'scene_identities.json').read_text())
        rows=read_csv(directory(n,m)/'scenarios.csv')
        if [r['scenario_seed'] for r in current]!=SEEDS or [int(r['scenario_seed']) for r in rows]!=SEEDS:
            raise ValueError('Wrong supplement scenario seeds')
        for base,provider,extra,scene,row in zip(original,old,largest,current,rows):
            if scene['fcs_positions_sha256']!=base['fcs_positions_sha256']:
                raise ValueError('FCS placement changed')
            key=f'mcs_prefix_{m}_sha256'
            expected=provider['mcs_positions_sha256'] if m==10 else provider[key]
            if scene[key]!=expected: raise ValueError('MCS placements changed')
            for count in (100,200,300,400,500):
                if scene[f'ev_prefix_{count}_sha256']!=base[f'ev_prefix_{count}_sha256']:
                    raise ValueError('Original EV prefix changed')
            for count in NEW_EV:
                if count<=n and scene[f'ev_prefix_{count}_sha256']!=extra[f'ev_prefix_{count}_sha256']:
                    raise ValueError('Supplementary EV prefixes are not shared')
            if int(row['steps'])!=200: raise ValueError('Wrong horizon')
    write_json(CODE/'pairing_audit.json',dict(passed=True,new_cells=10,seeds=SEEDS,
        original_provider_positions_preserved=True,original_EV_prefixes_preserved=True,
        new_EV_prefixes_shared=True))


def wait_for_base_rules():
    marker=RULE/'completed.json'
    if not marker.exists():
        print('WAITING_FOR_ORIGINAL_STATIC_RANDOM_SUITE '+str(marker),flush=True)
    while not marker.exists():
        launch=RULE/'launch.json'
        if not launch.is_file(): raise FileNotFoundError('No original rule suite launch record')
        unit=json.loads(launch.read_text())['unit']
        state=subprocess.run(['systemctl','--user','show',unit,'--property=ActiveState','--value'],
                             text=True,capture_output=True)
        if state.returncode==0 and state.stdout.strip() in ('failed','inactive'):
            raise RuntimeError('Original rule suite stopped before completing; inspect its log')
        time.sleep(30)
    record=json.loads(marker.read_text())
    if record['cells']!=50 or record['scenarios']!=5000:
        raise ValueError('Wrong original rule-suite completion')
    print('ORIGINAL_STATIC_RANDOM_SUITE_COMPLETE',flush=True)


def audit_rules(policy):
    folder=ROOT/'extended_results'/policy.capitalize()
    for m,n in RL_CASES:
        rows=read_csv(folder/f'result_5_{m}_{n}/scenarios.csv')
        ref=read_csv(directory(n,m)/'scenarios.csv')
        if [int(r['scenario_seed']) for r in rows]!=SEEDS: raise ValueError('Wrong rule seeds')
        for a,b in zip(rows,ref):
            if a['initial_world_sha256']!=b['initial_world_sha256']:
                raise ValueError('Rule/RL initial state mismatch')
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rl-workers',type=int,choices=(1,2,4),default=2)
    parser.add_argument('--rule-workers',type=int,choices=(1,2,4),default=4)
    args=parser.parse_args()
    lock=(CODE/'.run.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify_sources(); originals=original_inventory()
    if any(directory(n,m).exists() for m,n in RL_CASES):
        raise FileExistsError('Supplementary RL results already exist')
    for p,m,n in RULE_CASES:
        if (ROOT/f'extended_results/{p.capitalize()}/result_5_{m}_{n}').exists():
            raise FileExistsError('Supplementary rule results already exist')
    snapshot=CODE/'source_snapshot'; snapshot.mkdir(exist_ok=False)
    sources=[*CODE.glob('*.py'),MODEL/'protocol.py',MODEL/'mcs_extension/evaluate_scale.py',
             MODEL/'mcs_extension/paired_world.py',*list((RULE/'ev_extension').glob('*.py'))]
    hashes={}
    for path in sources:
        relative=path.relative_to(ROOT); target=snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(path,target)
        hashes[str(relative)]=sha(path)
    write_json(CODE/'run_manifest.json',dict(started_at=now(),checkpoint=str(CHECKPOINT),
        checkpoint_sha256=sha(CHECKPOINT),checkpoint_episode=800,seeds=SEEDS,max_steps=200,
        fcs=5,mcs_counts=MCS,new_ev_counts=NEW_EV,rl_cells=10,rule_cells=20,scenarios=3000,
        rl_workers=args.rl_workers,rule_workers=args.rule_workers,source_sha256=hashes,
        original_RL_cell_sha256=originals,neural_policy='xor_attention_candidate_supply_demand',
        normalization='unchanged frozen training references',automatic_followup=False))
    for check in (True,False):
        with ThreadPoolExecutor(max_workers=args.rl_workers) as pool:
            list(pool.map(lambda case:execute(case,check=check),RL_CASES))
    audit_rl()
    if original_inventory()!=originals: raise ValueError('Original25 RL cell files changed')
    archive_outputs(MODEL,'xor_attention_candidate_supply_demand')
    subprocess.run([sys.executable,'-B',str(MODEL/'plot_results.py'),
                    '--mcs-counts','10','20','30','40','50'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-B',str(MODEL/'plot_business_metrics.py')],cwd=ROOT,check=True)
    write_json(CODE/'rl_completed.json',dict(completed_at=now(),new_cells=10,scenarios=1000,
        total_RL_cells=35,checkpoint_episode=800,pairing_passed=True))
    wait_for_base_rules()
    for check in (True,False):
        with ThreadPoolExecutor(max_workers=args.rule_workers) as pool:
            list(pool.map(lambda case:execute(case,rule=True,check=check),RULE_CASES))
    for policy in ('static','random'):
        folder=audit_rules(policy); archive_outputs(folder,policy.capitalize())
        subprocess.run([sys.executable,'-B',str(RULE/'ev_extension/plot_results.py'),
                        '--policy',policy],cwd=ROOT,check=True)
        write_json(folder/'completed.json',dict(completed_at=now(),policy=policy.capitalize(),
            cells=35,scenarios=3500,scenarios_per_cell=100,seeds=SEEDS,
            ev_counts=[100,200,300,400,500,600,700],pairing_passed=True,image_formats=['png','svg']))
    if original_inventory()!=originals: raise ValueError('Original25 RL cell files changed')
    verify_sources()
    for path,digest in hashes.items():
        if sha(ROOT/path)!=digest: raise ValueError('Supplement source changed: '+path)
    result=dict(completed_at=now(),new_cells=30,new_scenarios=3000,
        policies=['xor_attention_candidate_supply_demand','Static','Random'],
        total_cells_per_policy=35,ev_counts=[100,200,300,400,500,600,700],
        all_initial_states_paired=True,original_RL_cells_unchanged=True,image_formats=['png','svg'])
    write_json(CODE/'completed.json',result)
    write_json(RULE/'ev_extension/completed.json',result)
    print('ALL_EV600_700_SUPPLEMENTS_COMPLETE',flush=True)


if __name__=='__main__':
    from run_best880 import main as best880_main
    best880_main()

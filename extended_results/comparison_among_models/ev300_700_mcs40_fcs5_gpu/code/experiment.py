"""EV300/400/500/600, MCS40/FCS5: GPU policies and CPU rule baselines."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent.parent
EXT = HERE.parent.parent
ROOT = EXT.parent
SHARED = EXT/'evaluation_v2'
sys.path.insert(0,str(SHARED))
from protocol import (MODELS as ORIGINAL_MODELS, ENTRIES, SEEDS, METRIC_VERSION,
                      OURS, case, key, now, sha, read_csv, write_json, source_hashes)

MODELS = (*('Static' if m=='Greedy-gap' else m for m in ORIGINAL_MODELS),'Greedy-gap')
RULES = ('Static','Greedy-gap')
EVS = (300,400,500,600)
RUN = HERE/'_run'
REFERENCE = HERE.parent/'ev700_mcs40_fcs5'


def cases(): return [case(model=m,ev=n,mcs=40) for n in EVS for m in MODELS]


def output(c):
    return (REFERENCE/'models'/c['model'] if c['ev']==700 else
            HERE/'models'/c['model']/('ev'+str(c['ev'])))


def device(c): return 'cpu' if c['model'] in RULES else 'cuda:0'


def load(c):
    from loaders import load as original
    agent,Engine,episode,generation = original({**c,'model':'Greedy-gap'} if c['model']=='Static' else c)
    if c['model']=='Static':
        from experiments.baselines.static.policy import StaticPolicy
        from experiments.baselines.common.environment import RuleEngine
        return StaticPolicy(),RuleEngine,None,generation
    if c['model'] not in RULES:
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required for learned policies; CPU fallback forbidden')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_device(0)
        name = 'actor' if hasattr(agent,'actor') else 'online'
        network = getattr(agent,name).to('cuda:0')
        network.requires_grad_(False); network.eval()
        agent.device = torch.device('cuda:0')
        if any(p.device != agent.device for p in network.parameters()): raise ValueError('Network not fully on CUDA')
        if any(b.device != agent.device for b in network.buffers()): raise ValueError('Network buffer not on CUDA')
        torch.cuda.reset_peak_memory_stats()
    return agent,Engine,episode,generation


def worker_main(model,ev,check):
    import worker
    c = case(model=model,ev=ev,mcs=40)
    worker.MODELS = MODELS; worker.load = load; worker.folder = output
    # CPU/GPU arithmetic may perturb near-tied argmaxes. Preserve physical
    # pairing, but do not incorrectly demand bit-identical CPU outcome metrics.
    worker.legacy_references = lambda c: []
    worker.NON_METRICS = {*worker.NON_METRICS,'inference_device'}
    original_prepare,original_collect = worker.prepare_output,worker.collect
    collector_count = 0

    def prepare(c,episode,generation,runtime,hashes):
        p = output(c)/'manifest.json'
        if p.exists():
            previous = json.loads(p.read_text())
            if previous.get('gpu_frontend_sha256') != sha(__file__) or previous.get('device') != device(c):
                raise ValueError('Cannot resume a different frontend/device')
        out,archived = original_prepare(c,episode,generation,runtime,hashes)
        manifest = json.loads(p.read_text())
        manifest.update(device=device(c),gpu_frontend_sha256=sha(__file__),
            greedy_argmax=True,tf32=False,simulation_device='cpu',
            model_device='cpu_rule' if c['model'] in RULES else 'cuda:0')
        if c['model'] not in RULES:
            import torch
            manifest['gpu_name'] = torch.cuda.get_device_name(0)
        write_json(p,manifest)
        return out,archived

    def collect(*args,**kwargs):
        nonlocal collector_count
        row = original_collect(*args,**kwargs); row['inference_device'] = device(c)
        collector_count += 1
        if c['model'] not in RULES and collector_count%10==0:
            import torch
            torch.cuda.empty_cache()
        return row

    worker.prepare_output = prepare; worker.collect = collect
    if check:
        from detour import install
        agent,Engine,episode,generation = load(c)
        runtime = worker.install_environment(c); install()
        physical = OURS/f'result_5_40_{ev}/scenarios.csv'
        physical_rows = {int(r['scenario_seed']):r for r in read_csv(physical)}
        steps = 200 if ev==600 else 8
        row = collect(c,agent,Engine,episode,SEEDS[0],steps,[],physical_rows)
        report = dict(passed=True,tested_at=now(),case=c,rows=[row],runtime=runtime,
                      generation=generation,device=device(c),steps=steps)
        if c['model'] not in RULES:
            import torch
            torch.cuda.synchronize()
            report.update(gpu_name=torch.cuda.get_device_name(0),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        (RUN/'preflights').mkdir(parents=True,exist_ok=True)
        write_json(RUN/'preflights'/(model+'_'+key(c)+'.json'),report)
        print('PREFLIGHT_PASSED '+model+' ev'+str(ev)+' '+device(c),flush=True)
    else:
        sys.argv = [str(SHARED/'worker.py'),'--case-json',json.dumps(c)]
        worker.main()
        if c['model'] not in RULES:
            import torch
            p = output(c)/'manifest.json'; manifest = json.loads(p.read_text())
            manifest.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            write_json(p,manifest)


def completed(c):
    d = output(c)
    if not (d/'completed.json').is_file(): return False
    done = json.loads((d/'completed.json').read_text())
    manifest = json.loads((d/'manifest.json').read_text())
    return (done['case']==c and done['scenarios']==100 and done.get('metric_version')==METRIC_VERSION
        and manifest['checkpoint_sha256']==ENTRIES.get(c['model'],{}).get('checkpoint_sha256')
        and (c['ev']==700 or manifest.get('device')==device(c))
        and [int(r['scenario_seed']) for r in read_csv(d/'scenarios.csv')]==SEEDS)


def execute(c,check):
    if not check and completed(c): return
    log = RUN/'logs'/(c['model']+'_'+key(c)+('.preflight' if check else '')+'.log')
    env = dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0')
    command = [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',c['model'],'--ev',str(c['ev'])]
    if check: command.append('--check')
    with log.open('a') as stream:
        stream.write('\nATTEMPT_STARTED '+now()+'\n'); stream.flush()
        subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if not check and not completed(c): raise RuntimeError('Incomplete policy/EV cell')


def coordinator(workers,preflight):
    RUN.mkdir(parents=True,exist_ok=True); (RUN/'logs').mkdir(exist_ok=True)
    lock = (RUN/'.run.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources = source_hashes()
    for p in (HERE/'code').glob('*.py'): sources[str(p.relative_to(ROOT))] = sha(p)
    references = {str((output(case(model=m,ev=700,mcs=40))/name).relative_to(ROOT)):
                    sha(output(case(model=m,ev=700,mcs=40))/name)
                  for m in MODELS for name in ('manifest.json','scenarios.csv','summary.json','completed.json')}
    if not all(completed(case(model=m,ev=700,mcs=40)) for m in MODELS): raise ValueError('Incomplete EV700 reference')
    for entry in ENTRIES.values():
        if sha(entry['checkpoint']) != entry['checkpoint_sha256']: raise ValueError('Checkpoint changed')
    all_cases = cases(); errors = {}
    if not preflight:
        checked = json.loads((RUN/'preflight_summary.json').read_text())
        if not checked['passed'] or checked['source_sha256'] != sources: raise ValueError('Matching CUDA preflight required')
        if checked['suggested_workers'] < workers: raise ValueError('GPU memory preflight requires fewer workers')
        for rel,digest in sources.items():
            p = RUN/'source_snapshot'/rel
            if p.exists():
                if sha(p) != digest: raise ValueError('Source snapshot differs')
            else:
                p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes((ROOT/rel).read_bytes())
        write_json(RUN/'plan.json',dict(started_at=now(),cases=all_cases,models=MODELS,
            seeds=SEEDS,max_steps=200,num_mcs=40,num_fcs=5,total_new_scenarios=3200,
            reused_EV700_scenarios=800,workers=workers,source_sha256=sources,
            reference_inputs_sha256=references,checkpoint_registry=str(EXT/'compared_models_checkpoints/manifest.json'),
            learned_policy_device='cuda:0',rule_and_simulator_device='cpu',
            EV700_reference_device='cpu; reused and separately identified, not claimed as GPU rerun',
            maximum_matching_wait_min=20,energy_mean_kwh=40,energy_std_kwh=16,
            low_threshold_kwh=10,no_training=True,automatic_monitor=False))

    def progress():
        counts = {c['model']+'_ev'+str(c['ev']):len(read_csv(output(c)/'scenarios.csv'))
            if (output(c)/'scenarios.csv').exists() else 0 for c in all_cases}
        write_json(RUN/('preflight_progress.json' if preflight else 'progress.json'),dict(
            updated_at=now(),completed_cells=sum(completed(c) for c in all_cases),total_cells=32,
            saved_scenarios=sum(counts.values()),total_new_scenarios=3200,scenes_by_cell=counts,errors=errors))

    progress(); pending = all_cases
    for attempt in (1,2):
        failed = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(execute,c,preflight):c for c in pending}
            for future in as_completed(futures):
                c = futures[future]; label = c['model']+'_ev'+str(c['ev'])
                try:
                    future.result(); errors.pop(label,None); print('CELL_COMPLETE '+label,flush=True)
                except Exception as exc:
                    errors[label] = dict(error=repr(exc),traceback=traceback.format_exc(),attempt=attempt)
                    failed.append(c); print('CELL_FAILED_OTHERS_CONTINUE '+label,flush=True)
                progress()
        pending = failed
        if not pending: break
    intact = all(sha(ROOT/p)==v for p,v in {**sources,**references}.items())
    if preflight:
        reports = [json.loads((RUN/'preflights'/(c['model']+'_'+key(c)+'.json')).read_text())
                   for c in all_cases if c['model']+'_ev'+str(c['ev']) not in errors]
        paired = all(len({(r['rows'][0]['initial_world_sha256'],r['rows'][0]['exogenous_sha256'])
            for r in reports if r['case']['ev']==n})==1 for n in EVS)
        import torch
        free,total = torch.cuda.mem_get_info()
        largest_reserved = max((r.get('peak_reserved_mib',0) for r in reports),default=0)
        # Allow1GiB context/workspace per worker and a2GiB device reserve.
        suggested = min(4,max(0,int((free/2**20-2048)/(largest_reserved+1024))))
        passed = intact and paired and not errors and len(reports)==32 and suggested>=1
        write_json(RUN/'preflight_summary.json',dict(finished_at=now(),passed=passed,
            source_sha256=sources,paired_worlds=paired,device=torch.cuda.get_device_name(0),
            largest_peak_reserved_mib=largest_reserved,free_mib=free/2**20,total_mib=total/2**20,
            suggested_workers=suggested,reports=32,errors=errors))
        if not passed: raise RuntimeError('GPU preflight failed; see per-cell logs')
        return
    done = all(completed(c) for c in all_cases); plots = False
    if done and intact:
        try:
            subprocess.run([sys.executable,'-B',str(HERE/'code/plot_results.py')],cwd=ROOT,check=True); plots=True
        except Exception as exc: errors['plot'] = dict(error=repr(exc),traceback=traceback.format_exc())
    if not intact: errors['integrity'] = dict(error='Source or EV700 reference changed')
    write_json(RUN/('completed.json' if done and intact and plots else 'incomplete.json'),dict(
        finished_at=now(),completed_new_cells=sum(completed(c) for c in all_cases),total_new_cells=32,
        new_scenarios=3200,including_reference_scenarios=4000,original_data_unchanged=intact,
        tables_and_figures_updated=plots,errors=errors))
    progress()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',choices=MODELS); parser.add_argument('--ev',type=int,choices=EVS)
    parser.add_argument('--check',action='store_true'); parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--workers',type=int,choices=(1,2,4),default=4)
    args = parser.parse_args()
    if args.worker:
        if args.ev is None: parser.error('--worker requires --ev')
        worker_main(args.worker,args.ev,args.check)
    else:
        try: coordinator(args.workers,args.preflight)
        except Exception as exc:
            RUN.mkdir(parents=True,exist_ok=True)
            write_json(RUN/('preflight_failed.json' if args.preflight else 'incomplete.json'),
                dict(failed_at=now(),error=repr(exc),traceback=traceback.format_exc()))
            raise

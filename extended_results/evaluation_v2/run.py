"""Fault-isolated batch: run other scenes/cells/views even when one fails."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
from protocol import (CODE, ROOT, MODELS, ENTRIES, SEEDS, METRIC_VERSION, case,
                      key, folder, unique_cases, views, source_hashes,
                      now, sha, read_csv, write_json)


def label(c): return c['model'].replace('/', '_')+'_'+key(c)


def completed(c):
    d = folder(c)
    if not (d/'completed.json').is_file(): return False
    done = json.loads((d/'completed.json').read_text())
    manifest = json.loads((d/'manifest.json').read_text())
    if done.get('metric_version') != METRIC_VERSION: return False
    if done['case'] != c or manifest['case'] != c or done['scenarios'] != 100:
        raise ValueError('Wrong completed cell')
    if [int(r['scenario_seed']) for r in read_csv(d/'scenarios.csv')] != SEEDS:
        raise ValueError('Incomplete fixed scenes')
    if manifest['checkpoint_sha256'] != ENTRIES.get(c['model'],{}).get('checkpoint_sha256'):
        raise ValueError('Different checkpoint')
    return True


def execute(c, check=False):
    if not check and completed(c): return
    if check:
        p = CODE/'preflights'/(label(c)+'.json')
        if p.exists():
            record = json.loads(p.read_text())
            if (record.get('passed') and record.get('case') == c and record.get('metric_version') == METRIC_VERSION
                    and record.get('source_sha256') and all(sha(ROOT/p)==v for p,v in record['source_sha256'].items())):
                print('REUSED_CURRENT_PREFLIGHT '+label(c),flush=True); return
    log = CODE/'logs'/(('check_' if check else '')+label(c)+'.log')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    command = [sys.executable,'-B','-u',str(CODE/'worker.py'),'--case-json',json.dumps(c)]
    if check: command.append('--check')
    # Append across attempts: preserve the exact original failure evidence.
    with log.open('a') as stream:
        stream.write('\nATTEMPT_STARTED '+now()+'\n'); stream.flush()
        subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if not check and not completed(c): raise RuntimeError('Cell remains incomplete')
    print(('VALIDATED ' if check else 'FINISHED ')+label(c),flush=True)


def parallel(cases, workers, check=False, on_done=None):
    outcomes = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(execute,c,check):c for c in cases}
        for future in as_completed(jobs):
            c = jobs[future]
            try:
                future.result(); status = dict(ok=True,case=c)
            except Exception as exc:
                status = dict(ok=False,case=c,error=repr(exc),traceback=traceback.format_exc(),failed_at=now())
                print('CELL_FAILED_OTHER_CELLS_CONTINUE '+label(c)+' '+repr(exc),flush=True)
            outcomes[label(c)] = status
            if on_done is not None: on_done(c,status)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=(1,2,4),default=4)
    args = parser.parse_args()
    lock = (CODE/'.run.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('logs','preflights','history'): (CODE/name).mkdir(exist_ok=True)
    # Preserve failed-run metadata and old snapshots, never erase their evidence.
    tag = now().replace(':','').replace('+','_')
    for name in ('failed.json','incomplete.json','plan.json','progress.json','issues.json'):
        p = CODE/name
        if p.exists(): p.rename(CODE/'history'/(tag+'_'+name))
    cases,groups = unique_cases(),views()
    issues = dict(started_at=now(),active={},history=[],plots={})
    native_blocked,exact_blocked = set(),set()
    counts,finished = {},set()
    stage = 'initializing'

    def issue(name,details):
        issues['active'][name]=details; issues['history'].append(dict(name=name,**details))
        write_json(CODE/'issues.json',issues)

    def update(c,status):
        name=label(c)
        if status['ok']:
            if stage!='preflight':
                finished.add(name); counts[name]=100
            issues['active'].pop(name,None)
        else:
            issue(name,status)
            p=folder(c)/'scenarios.csv'
            try: counts[name]=len(read_csv(p)) if p.exists() else 0
            except Exception: counts[name]=0
        write_json(CODE/'progress.json',dict(updated_at=now(),stage=stage,
            completed_cells=len(finished),total_cells=len(cases),
            completed_scenarios=100*len(finished),saved_scenarios=sum(counts.values()),
            failed_or_blocked_cells=len(issues['active']),total_scenarios=100*len(cases)))
        write_json(CODE/'issues.json',issues)

    def try_plot(group):
        missing=[]
        for c in groups[group]:
            try:
                if not completed(c): missing.append(label(c))
            except Exception as exc:
                missing.append(label(c)); issue(label(c),dict(case=c,error=repr(exc)))
        if missing:
            issues['plots'][group]=dict(status='waiting_for_complete_inputs',missing_cells=missing)
            write_json(CODE/'issues.json',issues); return False
        try:
            subprocess.run([sys.executable,'-B',str(CODE/'plot.py'),'--group',group],cwd=ROOT,check=True)
            issues['plots'][group]=dict(status='complete',completed_at=now())
            issues['active'].pop('plot:'+group,None)
            write_json(CODE/'issues.json',issues); return True
        except Exception as exc:
            issue('plot:'+group,dict(error=repr(exc),failed_at=now()))
            print('PLOT_FAILED_OTHER_VIEWS_CONTINUE '+group,flush=True); return False

    try:
        sources=source_hashes()
        revision=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()[:16]
        snapshot=CODE/'source_revisions'/revision
        for rel,digest in sources.items():
            p=snapshot/rel
            if p.exists():
                if sha(p)!=digest: raise ValueError('Revision snapshot differs')
            else:
                p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/rel).read_bytes())
        write_json(CODE/'plan.json',dict(started_at=now(),source_revision=revision,
            metric_version=METRIC_VERSION,workers=args.workers,unique_cells=len(cases),
            total_scenarios=100*len(cases),seeds=SEEDS,steps=200,models=MODELS,
            views={name:[dict(case=c,directory=str(folder(c))) for c in values] for name,values in groups.items()},
            source_sha256=sources,comparisons_fixed=dict(mcs=10,fcs=5),no_training=True,
            error_policy='continue_other_scenes_and_cells; retry_after_independent_work; never mark partial as complete',
            automatic_followup=False))
        stage='preflight'
        checks=[case(model=m) for m in MODELS]+[case(model=m,ev=700) for m in MODELS]
        checks += [case(mean=30,low=5),case(mean=50,low=15),case(mcs=50,wait=5)]
        outcomes=parallel(checks,args.workers,check=True,on_done=update)
        for c in checks:
            if not outcomes[label(c)]['ok']:
                if c['ev']==300 and (c['mean'],c['std'],c['mcs'],c['wait'],c['low'])==(40,16,10,20,10):
                    native_blocked.add(c['model'])
                else: exact_blocked.add(label(c))
        seen=set(); failed=[]
        for stage in ('models','scale','electricity','waiting','energy_threshold'):
            selected=[]
            for c in groups[stage]:
                name=label(c)
                if name in seen: continue
                seen.add(name)
                if c['model'] in native_blocked or name in exact_blocked:
                    issue(name,dict(case=c,error='Blocked by failed applicable preflight'));continue
                selected.append(c)
            outcomes=parallel(selected,args.workers,on_done=update)
            failed.extend(c for c in selected if not outcomes[label(c)]['ok'])
            try_plot(stage)
            print('PHASE_FINISHED '+stage+'; failures do not block next phase',flush=True)
        if failed:
            stage='retry_failed_cells'
            parallel(failed,args.workers,on_done=update)
        for group in groups:
            if issues['plots'].get(group,{}).get('status')!='complete': try_plot(group)
        if any(sha(ROOT/p)!=v for p,v in sources.items()):
            issue('source_integrity',dict(error='Evaluation or trained source changed during execution'))
        missing=[c for c in cases if label(c) not in finished]
        all_plots=all(issues['plots'].get(g,{}).get('status')=='complete' for g in groups)
        if missing or not all_plots or 'source_integrity' in issues['active']:
            write_json(CODE/'incomplete.json',dict(finished_at=now(),metric_version=METRIC_VERSION,
                completed_cells=len(finished),total_cells=len(cases),missing_cases=missing,
                issues=issues,other_executable_cells_processed=True))
            print('EXECUTABLE_WORK_FINISHED; INCOMPLETE_ITEMS_RECORDED',flush=True)
        else:
            write_json(CODE/'completed.json',dict(completed_at=now(),cells=len(cases),
                scenarios=len(cases)*100,models=MODELS,views=list(groups),metric_version=METRIC_VERSION,
                all_eight_KPIs_saved=True,all_required_plots_generated=True,no_training=True))
            print('ALL_EXTENDED_METRICS_COMPLETE',flush=True)
    except Exception as exc:
        # A global invariant failure makes all remaining work unsafe, unlike a
        # scene/cell/plot error. Persist an explicit incomplete report, not success.
        write_json(CODE/'incomplete.json',dict(finished_at=now(),stage=stage,error=repr(exc),
            traceback=traceback.format_exc(),completed_cells=len(finished),issues=issues))
        print('GLOBAL_INVARIANT_FAILED; INSPECTION_REQUIRED '+repr(exc),flush=True)


if __name__=='__main__':main()

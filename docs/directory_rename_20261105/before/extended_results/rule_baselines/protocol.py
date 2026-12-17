"""Reusable Static/Random cross-size protocol; never import a neural policy."""
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

CODE = Path(__file__).resolve().parent
EXTENDED = CODE.parent
ROOT = EXTENDED.parent
REFERENCE = EXTENDED / 'xor_attention_candidate_supply_demand'
SOURCE_CONFIG = ROOT / 'experiments/candidate_supply_demand_v1/results/xor_attention/config.json'
SEEDS = list(range(4100,4200))
MCS_COUNTS = (10,20,30,40,50)
EV_COUNTS = (100,200,300,400,500)
POLICIES = {'static':'Static','random':'Random'}
HORIZON = 200
STYLES = {
    10:dict(color='black',linestyle='-',marker='s'),
    20:dict(color='red',linestyle='--',marker='o'),
    30:dict(color='blue',linestyle='--',marker='^'),
    40:dict(color='#e377c2',linestyle='--',marker='v'),
    50:dict(color='green',linestyle='--',marker='D'),
}
PLOTS = {
    'charge_success_rate':('success_rate_vs_evs','Proportion of successfully charged EVs'),
    'total_ev_charging_net_profit':('fcs_mcs_net_profit_vs_evs','Total net profit of FCSs and MCSs (CNY)'),
    'avg_ev_charging_delay_min':('ev_waiting_time_vs_evs','Average EV waiting time (min)'),
    'avg_mcs_idle_time_min':('mcs_idle_time_vs_evs','Average MCS idle time (min)'),
    'avg_fcs_idle_time_min':('fcs_idle_time_vs_evs','Average FCS idle time (min)'),
    'mcs_cost':('mcs_cost_vs_evs','Total MCS movement cost (CNY)'),
}


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def read_csv(path):
    with Path(path).open(newline='') as stream: return list(csv.DictReader(stream))


def write_csv(path,rows,append=False):
    path=Path(path); existing=append and path.exists()
    if existing:
        with path.open(newline='') as stream:
            if next(csv.reader(stream))!=list(rows[0]): raise ValueError('CSV schema mismatch')
    with path.open('a' if append else 'w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        if not existing: writer.writeheader()
        writer.writerows(rows)


def output(policy):
    return EXTENDED / POLICIES[policy]


def cell(policy,mcss,evs):
    return output(policy) / f'result_5_{mcss}_{evs}'


def references(mcss,evs):
    folder=REFERENCE/f'result_5_{mcss}_{evs}'
    summary=json.loads((folder/'summary.json').read_text())
    done=json.loads((folder/'completed.json').read_text())
    rows=read_csv(folder/'scenarios.csv')
    if (summary['num_fcs'],summary['num_mcs'],summary['num_ev'],done['scenarios'])!=(5,mcss,evs,100):
        raise ValueError('Wrong reference scale')
    if [int(r['scenario_seed']) for r in rows]!=SEEDS:
        raise ValueError('Wrong reference scene seeds')
    return rows,{str((folder/name).relative_to(ROOT)):sha(folder/name)
                 for name in ('scenarios.csv','summary.json','completed.json')}


def verify_physics():
    config=json.loads(SOURCE_CONFIG.read_text())
    for relative,digest in config['source_sha256'].items():
        if sha(ROOT/relative)!=digest: raise ValueError('Shared source changed: '+relative)
    if sha(config['dataset']['path'])!=config['dataset']['sha256']:
        raise ValueError('Dataset changed')
    return config


def summarize(policy,mcss,evs,rows,metrics):
    result=dict(policy=POLICIES[policy],num_fcs=5,num_mcs=mcss,num_ev=evs,
                checkpoint_kind='not_applicable',checkpoint_episode=None,scenarios=len(rows))
    for key in metrics:
        values=[float(row[key]) for row in rows]
        if not all(math.isfinite(v) for v in values): raise ValueError('Nonfinite metric: '+key)
        result[key]=statistics.fmean(values)
        result[key+'_std_across_scenarios']=statistics.pstdev(values)
    return result

"""Frozen-checkpoint, paired-scene evaluations with all eight requested KPIs."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

CODE = Path(__file__).resolve().parent
METRIC_VERSION = 'business8_actual_position_service_detour_v3'
EXT = CODE.parent
ROOT = EXT.parent
OURS = EXT / 'xor_attention_candidate_supply_demand'
REGISTRY = EXT / 'compared_models_checkpoints/manifest.json'
ENTRIES = {r['display_name']: r for r in json.loads(REGISTRY.read_text())['checkpoints']}
MODELS = ('XORSGAT', 'gat-mappo', 'handcrafted(4prior)', 'Greedy-gap', 'MFCSCN',
          'sa-madrl-m', 'gat-d3qn-original')
SEEDS = list(range(4100, 4200))
EVS = (100, 200, 300, 400, 500, 600, 700)
MCSS = (10, 20, 30, 40, 50)
MEANS = (30, 35, 40, 45, 50)
STDS = (8, 10, 12, 14, 16)
WAITS = (5, 10, 15, 20, 25, 30)
THRESHOLDS = (5, 10, 15)
PLOTS = {
    'charge_success_rate': ('success_rate', 'Proportion of successfully charged EVs'),
    'total_ev_charging_net_profit': ('fcs_mcs_net_profit', 'Total net profit of FCSs and MCSs (CNY)'),
    'avg_ev_charging_delay_min': ('ev_waiting_time', 'Average EV matching wait (min)'),
    'avg_ev_detour_distance_km': ('ev_detour_distance', 'Average EV charging detour (km/matched EV)'),
    'avg_mcs_idle_time_min': ('mcs_idle_time', 'Average MCS idle time (min)'),
    'avg_fcs_idle_time_min': ('fcs_idle_time', 'Average FCS idle time (min)'),
    'mcs_cost': ('mcs_cost', 'Total MCS movement cost (CNY)'),
    'avg_mcs_ev_charging_revenue': ('avg_mcs_charging_revenue', 'Average MCS charging sales revenue (CNY/MCS)'),
}


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, append=False):
    path = Path(path)
    exists = path.exists() and append
    with path.open('a' if append else 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def case(model='XORSGAT', ev=300, mcs=10, mean=40, std=16, wait=20, low=10):
    return dict(model=model, ev=ev, mcs=mcs, mean=mean, std=std, wait=wait, low=low)


def key(c):
    return f'ev{c["ev"]}_mcs{c["mcs"]}_mean{c["mean"]}_std{c["std"]}_wait{c["wait"]}_low{c["low"]}'


def folder(c):
    parent = Path(ENTRIES[c['model']]['result_directory']) if c['model'] != 'Greedy-gap' else EXT / 'Greedy-gap'
    return parent / 'metrics_v2' / 'cells' / key(c)


def views():
    return {
        'scale': [case(ev=n, mcs=m) for n in EVS for m in MCSS],
        'electricity': [case(mean=m, std=s) for m in MEANS for s in STDS],
        'waiting': [case(mcs=m, wait=w) for w in WAITS for m in MCSS],
        'energy_threshold': [case(mean=m, low=t) for m in MEANS for t in THRESHOLDS],
        'models': [case(model=model, ev=n) for n in EVS for model in MODELS],
    }


def unique_cases():
    result = {}
    for values in views().values():
        for c in values:
            result[c['model'], key(c)] = c
    # Run all native300 baseline contracts first, followed by cross-size points.
    return sorted(result.values(), key=lambda c: (not (c['ev'] == 300 and c['mcs'] == 10
        and (c['mean'], c['std'], c['wait'], c['low']) == (40, 16, 20, 10)),
        MODELS.index(c['model']), c['ev'], c['mcs'], c['mean'], c['std'], c['wait'], c['low']))


def legacy_references(c):
    result = []
    if c['model'] == 'XORSGAT':
        if (c['mean'], c['std'], c['wait'], c['low']) == (40, 16, 20, 10):
            result.append(OURS / f'result_5_{c["mcs"]}_{c["ev"]}/scenarios.csv')
        if c['ev'] == 300 and c['mean'] == 40 and c['std'] == 16 and c['low'] == 10:
            result.append(OURS / f'waiting_limit_sensitivity/result_5_{c["mcs"]}_300_delay_{c["wait"]+5}/scenarios.csv')
        if (c['ev'], c['mcs'], c['wait'], c['low']) == (300, 10, 20, 10):
            result.append(OURS / f'electricity_distribution_sensitivity/result_mean_{c["mean"]}_std_{c["std"]}/scenarios.csv')
    elif (c['ev'], c['mcs'], c['mean'], c['std'], c['wait'], c['low']) == (300, 10, 40, 16, 20, 10):
        if c['model'] == 'Greedy-gap':
            result.append(ROOT / 'experiments/baselines/greedy_gap/results/formal_business_v2_seeds4100_4199_20261022/scenarios.csv')
        else:
            result.append(Path(ENTRIES[c['model']]['historical_evaluation']) / 'scenarios.csv')
    return [p for p in result if p.is_file()]


def source_hashes():
    paths = set(CODE.glob('*.py'))
    paths.update((OURS / 'protocol.py', OURS / 'mcs_extension/evaluate_scale.py',
                  OURS / 'mcs_extension/paired_world.py', REGISTRY))
    for entry in ENTRIES.values():
        cfg = json.loads(Path(entry['source_config']).read_text())
        for rel, expected in cfg['source_sha256'].items():
            p = ROOT / rel
            if sha(p) != expected:
                raise ValueError('Trained source changed: ' + rel)
            paths.add(p)
    paths.update((ROOT / 'experiments/baselines/greedy_gap').glob('*.py'))
    paths.update((ROOT / 'experiments/baselines/greedy_common').glob('*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}

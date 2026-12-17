"""Four best checkpoints, evaluated on the same repaired fixed100 physical scenes."""
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import csv
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
XOR = ROOT/'experiments/candidate_cross_channel_v1/results/xor_attention/env_fixed_retrain_20261105_150431/evaluations/fixed100_oldbest880_newbest1500_envfixed_20261105_192909'
SGAT = ROOT/'experiments/candidate_cross_channel_v1/results/product_attention'
METRICS = [
    ('charge_success_rate', '成功率', '%', 100., 4),
    ('total_ev_charging_net_profit', 'FCS+MCS总净收益', '元/场景', 1., 2),
    ('avg_fcs_idle_time_min', 'FCS平均空闲时间', '分钟/FCS', 1., 2),
    ('avg_mcs_idle_time_min', 'MCS平均空闲时间', '分钟/MCS', 1., 2),
    ('avg_mcs_movement_cost', 'MCS平均移动损耗', '元/MCS', 1., 2),
    ('avg_mcs_ev_charging_revenue', 'MCS平均充电销售收入', '元/MCS', 1., 2),
    ('avg_ev_detour_distance_km', 'EV平均绕行距离', 'km/已匹配EV', 1., 4),
    ('avg_ev_charging_delay_min', 'EV平均等待时间', '分钟/已终止EV', 1., 4),
]
SOURCES = [
    ('XORSGAT旧Best880', XOR, 'old_best880', 880),
    ('XORSGAT新Best1500', XOR, 'new_best1500', 1500),
    ('SGAT旧Best240', SGAT/'evaluations/fixed100_oldbest240_envfixed_20261108', 'sgat_old_best240', 240),
    ('SGAT新Best240', SGAT/'env_fixed_retrain_20261105_213505/evaluations/fixed100_best240_envfixed_20261106_112954', 'sgat_best240', 240),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    summaries = []; all_scenes = []; provenance = []; reference = None
    for label, folder, policy, episode in SOURCES:
        done = json.loads((folder/'completed.json').read_text())
        for name in ('manifest.json', 'scenarios.csv', 'summary.csv'):
            assert sha(folder/name) == done['files_sha256'][name]
        with (folder/'scenarios.csv').open() as stream:
            rows = [r for r in csv.DictReader(stream) if r['policy'] == policy]
        with (folder/'summary.csv').open() as stream:
            saved = next(r for r in csv.DictReader(stream) if r['policy'] == policy)
        assert [int(r['seed']) for r in rows] == list(range(4100, 4200))
        assert all(int(r['steps']) == 200 and int(r['checkpoint_episode']) == episode for r in rows)
        identities = {int(r['seed']):r['initial_world_sha256'] for r in rows}
        if reference is None:
            reference = identities
        assert identities == reference, label
        summary = dict(policy=label, checkpoint_episode=episode, scenarios=100)
        for metric, *_ in METRICS:
            values = np.asarray([float(r[metric]) for r in rows])
            assert np.isfinite(values).all()
            mean = float(values.mean()); assert abs(mean-float(saved[metric])) < 1e-8
            summary[metric] = float(saved[metric])
        summaries.append(summary)
        for r in rows:
            all_scenes.append(dict(policy=label, seed=int(r['seed']), checkpoint_episode=episode,
                                  initial_world_sha256=r['initial_world_sha256'],
                                  **{m[0]:float(r[m[0]]) for m in METRICS}))
        provenance.append(dict(policy=label, path=str(folder), source_policy=policy,
                               sha256={name:sha(folder/name) for name in ('manifest.json', 'scenarios.csv', 'summary.csv', 'completed.json')}))
    write_csv(HERE/'summary.csv', summaries); write_csv(HERE/'scenarios.csv', all_scenes)
    table = []; lines = ['# XORSGAT与乘法SGAT新旧模型：修复环境固定100场对比', '',
        '所有结果均为300EV、10MCS、5FCS，seed4100–4199，每场200步，CPU greedy。四组的100个初始世界哈希逐场一致。', '',
        '| 指标 | XORSGAT旧Best880 | XORSGAT新Best1500 | SGAT旧Best240 | SGAT新Best240 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for metric, title, unit, scale, precision in METRICS:
        row = dict(metric=metric, label=title, unit=unit)
        for s in summaries:
            row[s['policy']] = s[metric]*scale
        table.append(row)
        values = [format((Decimal(str(s[metric]))*Decimal(str(scale))).quantize(
                     Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP), f'.{precision}f') for s in summaries]
        lines.append('| '+title+'（'+unit+'） | '+' | '.join(values)+' |')
    write_csv(HERE/'comparison_table.csv', table)
    differences = []
    for model, a, b in [('XORSGAT', 0, 1), ('SGAT', 2, 3)]:
        for metric, title, unit, scale, _ in METRICS:
            old, new = summaries[a][metric], summaries[b][metric]
            differences.append(dict(model=model, metric=metric, old_mean=old, new_mean=new,
                                    difference=new-old, relative_percent=(new-old)/old*100))
    write_csv(HERE/'new_minus_old.csv', differences)
    lines += ['', '新旧指环境修复前训练与修复后重新训练；两组SGAT的best轮次均为240，但checkpoint不同。',
              'MCS平均充电收益使用充电销售收入口径；平均移动损耗为全部实际移动能耗×购电单价/MCS数量，不从净收益重复扣除。',
              '绕行距离采用匹配时实际位置口径，等待时间不含行驶和物理充电时间。旧SGAT为本次补测，其余三组复用已核验的修复环境测试结果。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    manifest = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                    policies=provenance, scenarios_per_policy=100, total_scenarios=400,
                    all_initial_states_paired=True, evaluation_environment='repaired',
                    comparison_script_sha256=sha(Path(__file__)), metrics=[m[0] for m in METRICS])
    (HERE/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (HERE/'completed.json').write_text(json.dumps(dict(completed_at=manifest['created_at'],
          policies=4, scenarios=400, all_initial_states_paired=True,
          files_sha256={n:sha(HERE/n) for n in ('manifest.json','summary.csv','scenarios.csv','comparison_table.csv','new_minus_old.csv','REPORT.md')}),indent=2)+'\n')
    print((HERE/'REPORT.md').read_text())


if __name__ == '__main__':
    main()

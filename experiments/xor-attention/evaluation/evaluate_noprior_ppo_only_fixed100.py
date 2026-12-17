"""Evaluate masked PPO-only Attention on the same100 held-out physical scenes."""
import argparse
import csv
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

shared = importlib.import_module('experiments.xor-attention.evaluation.evaluate_noprior_fixed100')
DEFAULT = shared.BASE / 'results/noprior_ppo_only/evaluations/latest_seeds4100_4199_20261028'


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def validate():
    context = shared.resolve('ppo_only', 'latest')
    best_path = context['runtime'].OUTPUT / 'checkpoints/best_model.pt'
    latest = torch.load(context['path'], map_location='cpu', weights_only=False)
    best = torch.load(best_path, map_location='cpu', weights_only=False)
    assert best['version'] == latest['version']
    assert best['raw_features'] == latest['raw_features']
    assert best['metadata']['episode'] == latest['metadata']['episode'] == 1500
    for network in ('actor', 'critic'):
        assert best[network].keys() == latest[network].keys()
        assert all(torch.equal(v, best[network][key]) for key, v in latest[network].items())
    contexts = {}
    for name in ('geometry', 'utility'):
        path = shared.BASE / f'results/evaluation_noprior_latest_seeds4100_4199_20261028/{name}/scenarios.csv'
        contexts[name] = dict(path=path, sha256=shared.sha(path), rows=read_rows(path))
        cfg = json.loads((shared.BASE / f'results/noprior_{name}/config.json').read_text())
        assert cfg['reward'] == asdict(context['cfg'].reward)
        assert cfg['dataset'] == context['saved']['dataset']
    gat = ROOT / 'experiments/baselines/gat-mappo/results/formal'
    path = gat / 'evaluations/latest_seeds4100_4199_20261027/scenarios.csv'
    contexts['gat_mappo'] = dict(path=path, sha256=shared.sha(path), rows=read_rows(path))
    cfg = json.loads((gat / 'config.json').read_text())
    assert cfg['reward'] == asdict(context['cfg'].reward)
    for value in contexts.values():
        assert [int(row['scenario_seed']) for row in value['rows']] == shared.SEEDS
    return context, best_path, contexts


def summarize(output, references):
    from experiments.baselines.common.evaluation import append_csv, now
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import METRICS
    directory = output / 'ppo_only'
    assert json.loads((directory / 'completed.json').read_text())['scenarios'] == 100
    rows = read_rows(directory / 'scenarios.csv')
    assert [int(r['scenario_seed']) for r in rows] == shared.SEEDS
    summary = json.loads((directory / 'summary.json').read_text())
    comparisons = [summary]
    differences = []
    for name, reference in references.items():
        assert shared.sha(reference['path']) == reference['sha256']
        other = reference['rows']
        for a, b in zip(rows, other):
            assert a['initial_world_sha256'] == b['initial_world_sha256']
            if name != 'gat_mappo':
                assert a['initial_graph_sha256'] == b['initial_graph_sha256']
        item = dict(policy=name, checkpoint_kind='latest',
                    checkpoint_episode=int(other[0]['checkpoint_episode']), scenarios=100)
        for metric in METRICS:
            values = np.array([float(r[metric]) for r in other])
            item[metric] = float(values.mean())
            item[metric + '_std_across_scenarios'] = float(values.std())
            d = np.array([float(a[metric]) - float(b[metric]) for a, b in zip(rows, other)])
            indices = np.random.default_rng(12403).integers(100, size=(10000, 100))
            low, high = np.quantile(d[indices].mean(1), [.025, .975])
            differences.append(dict(contrast='ppo_only-' + name, metric=metric,
                                    mean=float(d.mean()), low=float(low), high=float(high)))
        comparisons.append(item)
    shared.write(output / 'summary.json', summary)
    append_csv(output / 'summary.csv', [summary])
    append_csv(output / 'comparison_latest.csv', comparisons)
    append_csv(output / 'paired_differences.csv', differences)
    lines = ['# XOR-Attention noprior λ=0：100固定场景', '',
        '第1500轮latest；best第1500轮的Actor/Critic权重逐张量相同，故只执行一次测试。',
        '种子4100–4199，与训练/验证不重叠；每场景200步，GPU Actor-only argmax。',
        '三类节点四项邻域统计保持屏蔽；正式测试不计算reward、Critic、辅助标签或辅助loss。',
        '首场景完整200步与训练引擎逐步核对输入、动作和物理状态；其他模型复用既有逐场景记录，未重跑。',
        '', '| 模型（均latest1500） | 成功率/% | 总净收益/元 | EV等待/分钟 |',
        '| --- | ---: | ---: | ---: |']
    for label, item in zip(('XOR-Attention λ=0', 'XOR-Attention Geometry λ=.01',
                            'XOR-Attention Utility λ=.1', 'GAT-MAPPO PPO-only'), comparisons):
        lines.append(f"| {label} | {item['charge_success_rate']*100:.4f} | "
                     f"{item['total_ev_charging_net_profit']:.2f} | {item['avg_ev_charging_delay_min']:.4f} |")
    lines += ['', '成功率=匹配成功数/(匹配成功数+失败数)，逐场景等权均值；未决EV不计失败。',
        '净收益=MCS服务订单收益+FCS对EV订单收益−MCS实际预调度及补电行驶成本；不重复扣除赴约成本。',
        'EV等待仅含匹配前等待，不含赴约、绕行和充电。',
        '场景间标准差及其他业务指标见summary.csv，逐场景数据见ppo_only/scenarios.csv。',
        'paired_differences.csv为λ=0减各对照的配对95%bootstrap区间；只反映场景、不反映训练种子变异。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    shared.write(output / 'completed.json', dict(scenarios=100, checkpoint_episode=1500,
        checkpoint_kinds=['latest', 'best'], identical_best_latest_weights=True,
        initial_worlds_paired=True, initial_graphs_paired_with_noprior_attention=True,
        completed_at=now()))
    print('COMPLETE ' + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    context, best, references = validate()
    print(json.dumps(dict(checkpoint=str(context['path']), episode=context['episode'],
        best_latest_identical=True, fixed_seeds=[4100,4199], scenarios=100), indent=2), flush=True)
    if args.check_only:
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    from experiments.baselines.common.evaluation import now
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import DEFINITIONS
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / 'evaluator.py')
    shutil.copy2(Path(shared.__file__), output / 'shared_evaluator.py')
    best_hash = shared.sha(best)
    shared.write(output / 'manifest.json', dict(checkpoint=str(context['path']),
        checkpoint_sha256=context['sha256'], checkpoint_episode=1500,
        alias_best=dict(path=str(best), sha256=best_hash, same_actor_critic_weights=True),
        seeds=shared.SEEDS, max_steps=200, greedy=True, device=args.device, metrics=DEFINITIONS,
        references={n:dict(path=str(v['path']),sha256=v['sha256']) for n,v in references.items()},
        formal_reward_computation=False, critic_forward=False, auxiliary_loss_computation=False,
        evaluator_sha256=shared.sha(__file__), shared_evaluator_sha256=shared.sha(shared.__file__),
        started_at=now()))
    shared.run_one('ppo_only', output, args.device, 'latest')
    assert shared.sha(best) == best_hash
    summarize(output, references)


if __name__ == '__main__':
    main()

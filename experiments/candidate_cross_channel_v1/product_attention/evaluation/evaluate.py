"""Product Best240/Latest1500 versus cross-channel XOR on100 fixed scenes."""
import argparse
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from experiments.candidate_cross_channel_v1.product_attention import runtime, train, inference
from experiments.candidate_cross_channel_v1.evaluation import evaluate as cross_evaluation

protocol, runner = cross_evaluation.protocol, cross_evaluation.runner
ROOT, SEEDS, shared = runtime.ROOT, protocol.SEEDS, protocol.shared
METRICS = protocol.METRICS
OUTPUT = runtime.OUTPUT / 'evaluations/best_latest_seeds4100_4199_20261103'
REFERENCE = runtime.control.OUTPUT / 'evaluations/best_latest_seeds4100_4199_20261102'
_inference_sources = shared.inference_sources


def inference_sources():
    hashes = _inference_sources()
    for path in Path(__file__).parent.glob('*.py'):
        hashes[str(path.relative_to(ROOT))] = shared.sha(path)
    return hashes


def validate(kind):
    # The previous route-only validator checks completed1500, version, raw
    # features, full config, dataset/source/checkpoint hashes, seed exclusion,
    # identical readout and all common sources against the matching XOR run.
    with patch.multiple(runner, runtime=runtime, train=train, inference=inference):
        context = runner.validate(kind)
    if context['saved']['aggregation']['readout'] != train.parent.AGGREGATION_CONFIG['readout']:
        raise ValueError('Cross-channel readout changed')
    return context


def references():
    result = {}
    for kind, episode in (('best', 880), ('latest', 1500)):
        directory = REFERENCE / kind
        done = json.loads((directory / 'completed.json').read_text())
        manifest = json.loads((directory / 'manifest.json').read_text())
        if (done['scenarios'] != 100 or done['checkpoint_episode'] != episode
                or manifest['seeds'] != SEEDS or manifest['max_steps'] != 200
                or not manifest['greedy'] or manifest['raw_feature_mask'] != 'none'
                or manifest['business_context_fields'] != 5 or manifest['device'] != 'cpu'):
            raise ValueError('Cross-channel XOR reference protocol mismatch')
        path = directory / 'scenarios.csv'
        rows = protocol.read_rows(path)
        if ([int(row['scenario_seed']) for row in rows] != SEEDS
                or any(int(row['checkpoint_episode']) != episode for row in rows)
                or any(row['policy'] != runtime.control.MODEL for row in rows)):
            raise ValueError('Wrong reference seeds/checkpoint/model')
        result['xor_' + kind] = dict(path=path, rows=rows, sha256=shared.sha(path))
    return result


def parity(policy, context):
    with patch.multiple(protocol, runtime=runtime, train=train, inference=inference):
        return protocol.parity(policy, context)


def run_one(context, output, refs):
    # Reuse the exact tested simulator/metrics implementation, not an alternate
    # decoder. Bindings are scoped in this worker only; no historical edits.
    with patch.multiple(runner, runtime=runtime, train=train, inference=inference,
                        LABEL=runtime.MODEL, parity=parity), \
            patch.object(shared, 'inference_sources', inference_sources):
        return runner.run_one(context, output, 'cpu', refs)


def combine(output, results, refs):
    groups = {kind: rows for kind, (rows, _) in results.items()}
    summaries = [summary for _, summary in results.values()]
    for label, ref in refs.items():
        groups[label] = ref['rows']
        summaries.append(protocol.summary(ref['rows'], runtime.control.MODEL,
            label.removeprefix('xor_'), int(ref['rows'][0]['checkpoint_episode'])))
    for rows in groups.values():
        if [int(row['scenario_seed']) for row in rows] != SEEDS:
            raise ValueError('Combined seeds mismatch')
        if any(a['initial_world_sha256'] != b['initial_world_sha256']
               for a, b in zip(groups['best'], rows)):
            raise ValueError('Physical worlds do not pair')
    boot = np.random.default_rng(12403).integers(100, size=(10000, 100))
    differences = []
    for a, b in (('latest', 'best'), ('best', 'xor_best'), ('latest', 'xor_latest')):
        for metric in METRICS:
            delta = np.array([float(x[metric]) - float(y[metric])
                              for x, y in zip(groups[a], groups[b])])
            low, high = np.quantile(delta[boot].mean(1), [.025, .975])
            differences.append(dict(contrast=a + '-' + b, metric=metric,
                mean=float(delta.mean()), low=float(low), high=float(high)))
    shared.write(output / 'summary.json', summaries)
    protocol.append_csv(output / 'summary.csv', summaries)
    protocol.append_csv(output / 'paired_differences.csv', differences)
    names = {runtime.MODEL: '乘法路由交互版', runtime.control.MODEL: 'XOR路由交互版'}
    lines = ['# 相同交互读出：乘法 / XOR，100固定场景', '',
        'seed4100–4199，各200step，CPU argmax，原生4统计全开，完整5维当前上下文。',
        '乘法Best240/Latest1500本次新测试；XOR Best880/Latest1500复用已完成的历史同场景结果。',
        '两版Actor65221/Critic82721参数、交互配对及读出、local_outcome_v1和PPO-only相同。',
        '模型功能差异仅为Actor和Critic第二层的XOR/乘法路由；各自从seed42初始化训练1500轮。',
        '正式测试仅Actor，无reward、Critic、辅助loss；每款先核对原生训练入口200步一致性。', '',
        '| 模型 | Checkpoint | 成功率/% | 净收益/元 | EV延迟/分钟 | MCS成功数 | FCS成功数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summaries:
        lines.append(f'| {names[row["policy"]]} | {row["checkpoint_kind"]}{row["checkpoint_episode"]} | '
            f'{row["charge_success_rate"] * 100:.4f} | {row["total_ev_charging_net_profit"]:.2f} | '
            f'{row["avg_ev_charging_delay_min"]:.4f} | {row["mcs_success_count"]:.2f} | {row["fcs_success_count"]:.2f} |')
    lines += ['', '成功率逐场景按success/(success+failure)计算后等权平均，未决EV不计失败。',
        '净收益=MCS对EV订单收益+FCS对EV订单收益−MCS非服务移动成本，不重复扣减服务移动成本。',
        '其他指标及场景标准差见summary.csv；配对bootstrap95%区间见paired_differences.csv。',
        '差值方向为乘法−XOR；latest-best为乘法Latest−Best。',
        '区间只反映场景差异，不含多训练种子不确定性。这是重复使用的比较集，并非新盲测集。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    shared.write(output / 'completed.json', dict(models=['best', 'latest'], scenarios_per_model=100,
        references=['xor_best', 'xor_latest'], initial_worlds_paired=True, completed_at=protocol.now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('cpu',), default='cpu')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--parity-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    contexts, refs = [validate(kind) for kind in ('best', 'latest')], references()
    print('VALIDATED ' + json.dumps([dict(kind=c['kind'], episode=c['episode']) for c in contexts]), flush=True)
    if args.check_only:
        return
    if args.parity_only:
        for context in contexts:
            policy, _ = inference.InferenceAgent.load(context['path'], 'cpu')
            print('PARITY ' + json.dumps(dict(kind=context['kind'], **parity(policy, context))), flush=True)
        return
    output = args.output.resolve()
    if not output.is_relative_to(runtime.OUTPUT / 'evaluations'):
        raise ValueError('Keep tests inside the product experiment')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / 'evaluator.py')
    results = {context['kind']: run_one(context, output, refs) for context in contexts}
    combine(output, results, refs)
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

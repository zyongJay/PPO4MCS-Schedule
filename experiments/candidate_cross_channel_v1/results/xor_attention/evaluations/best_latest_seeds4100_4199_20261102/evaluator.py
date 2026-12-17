"""Cross-channel Best880/Latest1500,100 paired scenes against the old readout."""
import argparse
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from experiments.candidate_cross_channel_v1 import runtime, train, inference
from experiments.candidate_supply_demand_v1.evaluation import evaluate as protocol
from experiments.candidate_supply_demand_v1.product_attention.evaluation import evaluate as runner

ROOT, SEEDS, shared = runtime.ROOT, protocol.SEEDS, protocol.shared
METRICS = protocol.METRICS
OUTPUT = runtime.OUTPUT / 'evaluations/best_latest_seeds4100_4199_20261102'
REFERENCE = runtime.control.OUTPUT / 'evaluations/best_latest_seeds4100_4199_20261029'
LABEL = runtime.MODEL
_inference_sources = shared.inference_sources


def inference_sources():
    hashes = _inference_sources()
    for path in Path(__file__).parent.glob('*.py'):
        hashes[str(path.relative_to(ROOT))] = shared.sha(path)
    return hashes


def validate(kind):
    with patch.multiple(protocol, runtime=runtime, train=train, inference=inference):
        context = protocol.validate(kind)
    old = json.loads((runtime.control.OUTPUT / 'config.json').read_text())
    new = context['saved']
    differences = {key for key in new if new[key] != old.get(key)}
    if differences != {'model', 'readout_version', 'experiment_version', 'source_sha256',
                       'aggregation', 'actor_parameters'}:
        raise ValueError('Unexpected control configuration differences: ' + str(differences))
    if any(value != old['aggregation'].get(key)
           for key, value in new['aggregation'].items() if key != 'readout'):
        raise ValueError('Graph aggregation/routing changed')
    if new['aggregation']['readout'] != train.AGGREGATION_CONFIG['readout']:
        raise ValueError('Wrong interaction readout')
    if any(new['source_sha256'].get(path) != digest for path, digest in old['source_sha256'].items()):
        raise ValueError('Shared training/reward/physics code differs')
    if (new['actor_parameters'], new['critic_parameters']) != (65221, 82721):
        raise ValueError('Wrong parameter count')
    return context


def references():
    # Reuse the unchanged complete-context fixed100 reference contract.
    with patch.object(runner, 'REFERENCE', REFERENCE):
        refs = runner.references()
    for ref in refs.values():
        manifest = json.loads((ref['path'].parent / 'manifest.json').read_text())
        if manifest.get('business_context_fields') != 5 or manifest.get('device') != 'cpu':
            raise ValueError('Reference context/device mismatch')
    return refs


def parity(policy, context):
    with patch.multiple(protocol, runtime=runtime, train=train, inference=inference):
        return protocol.parity(policy, context)


def run_one(context, output, refs):
    # Scoped process-local bindings only: no edits to any historical evaluator,
    # training sources, modules/classes on disk, references or checkpoints.
    with patch.multiple(runner, runtime=runtime, train=train, inference=inference,
                        LABEL=LABEL, parity=parity), patch.object(shared, 'inference_sources', inference_sources):
        return runner.run_one(context, output, 'cpu', refs)


def combine(output, results, refs):
    groups = {kind: rows for kind, (rows, _) in results.items()}
    summaries = [result for _, result in results.values()]
    for label, ref in refs.items():
        groups[label] = ref['rows']
        summaries.append(protocol.summary(ref['rows'], runtime.control.MODEL,
            label.removeprefix('xor_'), int(ref['rows'][0]['checkpoint_episode'])))
    for rows in groups.values():
        if [int(row['scenario_seed']) for row in rows] != SEEDS:
            raise ValueError('Combined seed order mismatch')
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
    names = {runtime.MODEL: '新跨通道交互版', runtime.control.MODEL: '原候选供需读出版'}
    lines = ['# 跨通道交互版：Best / Latest100固定场景', '',
        'seed4100–4199，各200step，CPU argmax，原生4统计全开，完整5维当前上下文。',
        '新交互版Best880和Latest1500为本次新测试；原读出版Best800和Latest1500复用历史同场景结果。',
        '两版均为XOR-Attention/local_outcome_v1/PPO-only。本表不是XOR与乘法路由对照。',
        '正式场景仅Actor，不计算reward、Critic或辅助loss；每款另做原生训练入口200步一致性核对。', '',
        '| 模型 | Checkpoint | 成功率/% | 净收益/元 | EV延迟/分钟 | MCS成功数 | FCS成功数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summaries:
        lines.append(f'| {names[row["policy"]]} | {row["checkpoint_kind"]}{row["checkpoint_episode"]} | '
            f'{row["charge_success_rate"] * 100:.4f} | {row["total_ev_charging_net_profit"]:.2f} | '
            f'{row["avg_ev_charging_delay_min"]:.4f} | {row["mcs_success_count"]:.2f} | {row["fcs_success_count"]:.2f} |')
    lines += ['', '成功率逐场景按success/(success+failure)计算后等权平均，未决EV不计失败。',
        '净收益=MCS对EV订单收益+FCS对EV订单收益−MCS非服务移动成本，不重复扣减服务移动成本。',
        '其他业务指标及标准差见summary.csv；配对bootstrap95%区间见paired_differences.csv。',
        '区间仅反映场景差异，不包含多训练种子变异。该固定集反复用于比较，并非新盲测集。',
        '新交互版增加16576个Actor参数，性能变化不能单独归因于XOR规则。']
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
        raise ValueError('Keep evaluations inside this experiment')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / 'evaluator.py')
    results = {context['kind']: run_one(context, output, refs) for context in contexts}
    combine(output, results, refs)
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

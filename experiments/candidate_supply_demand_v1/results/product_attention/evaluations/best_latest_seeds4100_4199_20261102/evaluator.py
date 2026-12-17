"""Product Best640/Latest1500 versus matching XOR on seeds4100..4199."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch

from experiments.candidate_supply_demand_v1.evaluation import evaluate as protocol
from experiments.candidate_supply_demand_v1.product_attention import runtime, train, inference

ROOT, SEEDS, shared = runtime.ROOT, protocol.SEEDS, protocol.shared
METRICS, DEFINITIONS = protocol.METRICS, protocol.DEFINITIONS
OUTPUT = runtime.OUTPUT / 'evaluations/best_latest_seeds4100_4199_20261102'
REFERENCE = runtime.control.OUTPUT / 'evaluations/best_latest_seeds4100_4199_20261029'
LABEL = 'product_attention_candidate_supply_demand'


def validate(kind):
    with patch.multiple(protocol, runtime=runtime, train=train, inference=inference):
        context = protocol.validate(kind)
    control = json.loads((runtime.control.OUTPUT / 'config.json').read_text())
    saved = context['saved']
    differences = {key for key in saved if saved[key] != control.get(key)}
    if differences != {'model', 'routing_rule', 'experiment_version', 'aggregation', 'source_sha256'}:
        raise ValueError('Unexpected Product/XOR configuration differences: ' + str(differences))
    allowed = {'version', 'routing', 'keys_and_values'}
    if any(value != control['aggregation'].get(key)
           for key, value in saved['aggregation'].items() if key not in allowed):
        raise ValueError('Aggregation differs beyond routing metadata')
    if any(saved['source_sha256'].get(p) != digest for p, digest in control['source_sha256'].items()):
        raise ValueError('Common Product/XOR training sources differ')
    return context


def references():
    result = {}
    for kind, episode in (('best', 800), ('latest', 1500)):
        directory = REFERENCE / kind
        done = json.loads((directory / 'completed.json').read_text())
        manifest = json.loads((directory / 'manifest.json').read_text())
        if (done['scenarios'] != 100 or done['checkpoint_episode'] != episode
                or manifest['seeds'] != SEEDS or not manifest['greedy']
                or manifest['max_steps'] != 200 or manifest['raw_feature_mask'] != 'none'):
            raise ValueError('Reference protocol mismatch')
        path = directory / 'scenarios.csv'
        rows = protocol.read_rows(path)
        if ([int(r['scenario_seed']) for r in rows] != SEEDS
                or any(int(r['checkpoint_episode']) != episode for r in rows)):
            raise ValueError('Reference seed/checkpoint mismatch')
        result['xor_' + kind] = dict(path=path, rows=rows, sha256=shared.sha(path))
    return result


def parity(policy, context):
    with patch.multiple(protocol, runtime=runtime, train=train, inference=inference):
        return protocol.parity(policy, context)


def run_one(context, output, device, refs):
    policy, _ = inference.InferenceAgent.load(context['path'], device)
    checked = parity(policy, context)
    print('PARITY ' + json.dumps(dict(kind=context['kind'], **checked)), flush=True)
    directory = output / context['kind']
    directory.mkdir(exist_ok=False)
    hashes = shared.inference_sources()
    for folder in (Path(__file__).parent, Path(protocol.__file__).parent):
        for path in folder.glob('*.py'):
            hashes[str(path.relative_to(ROOT))] = shared.sha(path)
    shared.write(directory / 'manifest.json', dict(
        policy=LABEL, checkpoint=str(context['path']), checkpoint_sha256=context['sha256'],
        checkpoint_kind=context['kind'], checkpoint_episode=context['episode'],
        seeds=SEEDS, max_steps=200, device=device, greedy=True, raw_feature_mask='none',
        training_inference_parity=checked, formal_reward_computation=False,
        critic_forward=False, auxiliary_loss_computation=False, business_context_fields=5,
        parity_reference_reward_computation=True, parity_reference_critic_forward=True,
        training_source_sha256=context['saved']['source_sha256'],
        checkpoint_source_sha256=context['checkpoint_sources'], source_bridge=context['source_bridge'],
        inference_source_sha256=hashes, dataset=context['saved']['dataset'], metrics=DEFINITIONS,
        references={k: dict(path=str(v['path']), sha256=v['sha256']) for k, v in refs.items()},
        started_at=protocol.now()))
    world_refs = shared.references()
    if set(world_refs) != {'static', 'random'}:
        raise ValueError('Missing physical scene references')
    rows, started = [], time.perf_counter()
    for index, seed in enumerate(SEEDS):
        engine = inference.InferenceEngine(seed, 200)
        identity = protocol.initial_world_hash(engine.world)
        if (any(ref[seed] != identity for ref in world_refs.values())
                or any(v['rows'][index]['initial_world_sha256'] != identity for v in refs.values())):
            raise ValueError('Initial physical scenario differs from reference')
        movement, recorded = protocol.MovementCost(), protocol.RecordingPolicy(policy)
        while True:
            done = engine.execute(engine.prepare(recorded))
            movement.observe(engine.world)
            if done:
                break
        if engine.step != 200 or not recorded.counts_seen:
            raise ValueError('Incomplete scene or missing enabled count inputs')
        row = dict(policy=LABEL, checkpoint_kind=context['kind'], checkpoint_episode=context['episode'],
                   scenario_seed=seed, steps=200, initial_world_sha256=identity,
                   **protocol.business_metrics(engine.world, movement))
        protocol.append_csv(directory / 'scenarios.csv', [row])
        rows.append(row)
        if index == 0 or (index + 1) % 10 == 0:
            print('SCENE ' + json.dumps(dict(kind=context['kind'], complete=index + 1, total=100,
                seed=seed, success=row['charge_success_rate'], net_profit=row['total_ev_charging_net_profit'],
                elapsed_seconds=time.perf_counter() - started)), flush=True)
    shared.verify(context['saved']['source_sha256'])
    shared.verify(hashes)
    if (shared.sha(context['path']) != context['sha256']
            or shared.sha(context['saved']['dataset']['path']) != context['saved']['dataset']['sha256']):
        raise ValueError('Checkpoint/dataset changed')
    for ref in refs.values():
        if shared.sha(ref['path']) != ref['sha256']:
            raise ValueError('Reference CSV changed')
    result = protocol.summary(rows, LABEL, context['kind'], context['episode'])
    shared.write(directory / 'summary.json', result)
    protocol.append_csv(directory / 'summary.csv', [result])
    shared.write(directory / 'completed.json', dict(scenarios=100, checkpoint_episode=context['episode'],
        kind=context['kind'], source_data_checkpoint_unchanged=True, parity=checked, completed_at=protocol.now()))
    print('MODEL_COMPLETE ' + context['kind'], flush=True)
    return rows, result


def combine(output, results, refs, device):
    groups = {kind: rows for kind, (rows, _) in results.items()}
    summaries = [result for _, result in results.values()]
    for label, ref in refs.items():
        groups[label] = ref['rows']
        summaries.append(protocol.summary(ref['rows'], 'xor_attention_candidate_supply_demand',
            label.removeprefix('xor_'), int(ref['rows'][0]['checkpoint_episode'])))
    anchor = groups['best']
    for rows in groups.values():
        if [int(r['scenario_seed']) for r in rows] != SEEDS:
            raise ValueError('Combined scene order mismatch')
        if any(a['initial_world_sha256'] != b['initial_world_sha256'] for a, b in zip(anchor, rows)):
            raise ValueError('Unpaired physical scenes')
    boot = np.random.default_rng(12403).integers(100, size=(10000, 100))
    differences = []
    for a, b in (('latest', 'best'), ('best', 'xor_best'), ('latest', 'xor_latest')):
        for metric in METRICS:
            d = np.array([float(x[metric]) - float(y[metric]) for x, y in zip(groups[a], groups[b])])
            low, high = np.quantile(d[boot].mean(1), [.025, .975])
            differences.append(dict(contrast=a + '-' + b, metric=metric,
                                    mean=float(d.mean()), low=float(low), high=float(high)))
    shared.write(output / 'summary.json', summaries)
    protocol.append_csv(output / 'summary.csv', summaries)
    protocol.append_csv(output / 'paired_differences.csv', differences)
    lines = ['# Product / XOR: 100固定场景', '',
        f'seed4100–4199，各200step，{device} argmax；原生4项统计全开，完整5维当前上下文。',
        'Product Best640/Latest1500为本次新测试；XOR Best800/Latest1500复用相同读出版本的历史同场景结果。',
        '正式测试仅Actor，无reward、Critic、辅助loss；每款先核对原生训练入口200步动作/状态一致性。', '',
        '| 模型 | Episode | 成功率/% | 总净收益/元 | EV等待/分钟 | MCS成功数 | FCS成功数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for s in summaries:
        lines.append(f'| {s["policy"]} {s["checkpoint_kind"]} | {s["checkpoint_episode"]} | '
            f'{s["charge_success_rate"] * 100:.4f} | {s["total_ev_charging_net_profit"]:.2f} | '
            f'{s["avg_ev_charging_delay_min"]:.4f} | {s["mcs_success_count"]:.2f} | {s["fcs_success_count"]:.2f} |')
    lines += ['', '成功率逐场景按success/(success+failure)等权平均，未决EV不计失败。',
        '净收益=MCS对EV订单收益+FCS对EV订单收益−MCS非服务移动成本，不重复扣减服务成本。',
        '配对bootstrap95%区间见paired_differences.csv；仅反映场景差异，不包含多训练种子变异。',
        '这些固定场景是重复使用的比较集，并非新的盲测集。']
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
            policy, _ = inference.InferenceAgent.load(context['path'], args.device)
            print('PARITY ' + json.dumps(dict(kind=context['kind'], **parity(policy, context))), flush=True)
        return
    output = args.output.resolve()
    if not output.is_relative_to(runtime.OUTPUT / 'evaluations'):
        raise ValueError('Keep tests inside product_attention/evaluations')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / 'evaluator.py')
    results = {c['kind']: run_one(c, output, args.device, refs) for c in contexts}
    combine(output, results, refs, args.device)
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

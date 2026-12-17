"""Evaluate the original-feature NodeOnly latest checkpoint with business-v2 KPIs."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.baselines.nodeonly import bootstrap
import numpy as np
import torch
from experiments.baselines.nodeonly.inference import InferenceAgent, InferenceEngine
from experiments.baselines.nodeonly.train import source_hashes
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.evaluation import (
    FIXED_SEEDS, append_csv, now, sha256, validate_scenes, write_json)
from experiments.baselines.nodeonly.self_feature.evaluation import metrics

RUN = bootstrap.HERE / 'results/formal'
DISPLAY = (
    ('charge_success_rate', 'EV充电成功率', '%'),
    ('total_ev_charging_net_profit', 'MCS+FCS充电总净收益', '元/场景'),
    ('avg_ev_charging_delay_min', 'EV平均匹配等待时长', '分钟/EV'),
    ('avg_mcs_idle_time_min', 'MCS平均累计空闲时长', '分钟/辆'),
    ('avg_fcs_idle_time_min', 'FCS平均累计完全空闲时长', '分钟/站'),
    ('mcs_cost', 'MCS实际移动总成本', '元/场景'),
    ('mcs_ev_charging_profit', 'MCS服务订单收益', '元/场景'),
    ('fcs_ev_charging_profit', 'FCS对EV服务订单收益', '元/场景'),
    ('mcs_nonservice_movement_cost', 'MCS预调度及补电行驶成本', '元/场景'),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    seeds = list(FIXED_SEEDS)
    validate_scenes(seeds, 200, 'formal')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    cfg = json.loads((RUN / 'config.json').read_text())
    completed = json.loads((RUN / 'completed.json').read_text())
    training_hashes = source_hashes()
    if completed['episode'] != 1500 or training_hashes != cfg['source_sha256']:
        raise ValueError('Expected unchanged, completed original-feature training')
    dataset = cfg['dataset']
    if sha256(dataset['path']) != dataset['sha256']:
        raise ValueError('Dataset changed')
    checkpoint = RUN / 'checkpoints/latest_model.pt'
    checkpoint_hash = sha256(checkpoint)
    agent, meta = InferenceAgent.load(checkpoint, args.device)
    if meta['episode'] != 1500 or meta['source_sha256'] != training_hashes:
        raise ValueError('Latest checkpoint mismatch')
    evaluator_files = (Path(__file__).resolve(), Path(metrics.__file__).resolve())
    evaluator_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in evaluator_files}
    references = {}
    reference_hashes = {}
    for family in ('static', 'random'):
        path = ROOT / f'experiments/baselines/{family}/results/formal_seeds4100_4199_20261022/scenarios.csv'
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        if [int(r['scenario_seed']) for r in rows] != seeds:
            raise ValueError('Reference scenes mismatch')
        references[family] = {int(r['scenario_seed']): r['initial_world_sha256'] for r in rows}
        reference_hashes[str(path.relative_to(ROOT))] = sha256(path)
    tag = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output = (args.output_dir or RUN / f'evaluations/formal_business_v2_latest_seeds4100_4199_{tag}').resolve()
    if not output.is_relative_to((RUN / 'evaluations').resolve()):
        raise ValueError('Keep evaluation results under the original-feature run')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'manifest.json', dict(
        started_at=now(), purpose='formal', seeds=seeds, max_steps=200, device=args.device,
        model='Nodeonly', feature_variant='original_unmasked', greedy=True,
        graph_construction=False, critic_forward=False, reward_computation=False,
        checkpoint_selection='latest at training episode1500; no test-based selection',
        checkpoints=dict(latest=dict(path=str(checkpoint), sha256=checkpoint_hash, episode=1500)),
        dataset=dataset, training_source_sha256=training_hashes,
        evaluator_source_sha256=evaluator_hashes, scene_reference_sha256=reference_hashes,
        definitions=metrics.DEFINITIONS, primary_metrics=list(metrics.PRIMARY),
        profit_parts=list(metrics.PROFIT_PARTS), mcs_cost_components_saved=False,
        node_features=cfg['node_features']))
    rows = []
    for index, seed in enumerate(seeds, 1):
        engine = InferenceEngine(seed, 200)
        scene_hash = initial_world_hash(engine.world)
        if any(reference[seed] != scene_hash for reference in references.values()):
            raise RuntimeError('Initial world differs from fixed-scene baselines')
        movement = metrics.MovementCost()
        while True:
            done = engine.execute(engine.prepare(agent))
            movement.observe(engine.world)
            if done:
                break
        if engine.step != 200:
            raise RuntimeError('Expected 200 executed simulation steps')
        row = dict(policy='nodeonly_original_features', checkpoint_kind='latest',
                   checkpoint_episode=1500, scenario_seed=seed, steps=engine.step,
                   initial_world_sha256=scene_hash, **metrics.business_metrics(engine.world, movement))
        append_csv(output / 'latest_scenarios.csv', [row])
        rows.append(row)
        print(json.dumps(dict(completed=index, total=100, seed=seed,
                              success=row['charge_success_rate'],
                              net_profit=row['total_ev_charging_net_profit'])), flush=True)
    if source_hashes() != training_hashes or sha256(checkpoint) != checkpoint_hash:
        raise RuntimeError('Training sources or checkpoint changed')
    if sha256(dataset['path']) != dataset['sha256']:
        raise RuntimeError('Dataset changed')
    if any(sha256(ROOT / path) != digest for path, digest in {**evaluator_hashes, **reference_hashes}.items()):
        raise RuntimeError('Evaluator or reference files changed')
    summary = dict(policy='nodeonly_original_features', checkpoint_kind='latest',
                   checkpoint_episode=1500, scenarios=100)
    for key in metrics.METRICS:
        values = [r[key] for r in rows]
        summary[key] = float(np.mean(values))
        summary[key + '_std_across_scenarios'] = float(np.std(values, ddof=0))
    append_csv(output / 'summary.csv', [summary])
    write_json(output / 'summary.json', [summary])
    lines = ['# Nodeonly original features: latest fixed100 evaluation', '',
             '保留四项统计特征，第1500轮latest；种子4100–4199，每场景200步。',
             '仅Actor贪心推理，无图传播、Critic前向或reward计算。',
             '以下为100场景等权平均±场景间标准差（ddof=0）。', '',
             '| 指标 | 单位 | Latest（1500轮） |', '|---|---|---:|']
    for key, label, unit in DISPLAY:
        scale = 100 if key == 'charge_success_rate' else 1
        lines.append(f"| {label} | {unit} | {summary[key] * scale:.4f} ± {summary[key + '_std_across_scenarios'] * scale:.4f} |")
    lines += ['', '净收益=MCS服务订单收益+FCS对EV订单收益−MCS预调度及补电行驶成本。',
              'MCS cost仅保存实际赴约、预调度、补电三类移动能耗成本合计，不重复从净收益扣除。',
              '成功按匹配记账；等待仅含匹配前等待。MCS空闲包含quasi预调度，FCS空闲要求所有槽位空闲。',
              '逐场景记录见latest_scenarios.csv；指标定义、权重和源码哈希见manifest.json。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    write_json(output / 'completed.json', dict(
        completed_at=now(), scenarios=100, evaluations=100, checkpoint_kinds=['latest'],
        initial_worlds_paired=True, profit_components_reconciled=True,
        checkpoint_source_dataset_unchanged=True,
        files_sha256={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}))
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

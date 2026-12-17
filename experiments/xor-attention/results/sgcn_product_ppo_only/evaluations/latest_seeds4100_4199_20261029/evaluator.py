"""Latest1500 product-routing versus frozen XOR latest on100 paired scenes."""
import argparse
import csv
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
PREFIX = 'experiments.xor-attention.sgcn_product_ppo_only'
runtime, trainer, inference = (importlib.import_module(PREFIX + '.' + name)
                               for name in ('runtime', 'train', 'inference'))
protocol = importlib.import_module('experiments.xor-attention.evaluation.evaluate_withprior_episode880_fixed100')
shared = protocol.shared
from lo_reward import RewardConfig
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.evaluation import append_csv, now
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import (
    MovementCost, business_metrics, METRICS, DEFINITIONS)

SEEDS = list(range(4100, 4200))
REFERENCE_RUN = runtime.BASE / 'results/withprior_ppo_only'
REFERENCE = REFERENCE_RUN / 'evaluations/latest_seeds4100_4199_20261028'
OUTPUT = runtime.OUTPUT / 'evaluations/latest_seeds4100_4199_20261029'


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def validate():
    saved = json.loads((runtime.OUTPUT / 'config.json').read_text())
    completed = json.loads((runtime.OUTPUT / 'completed.json').read_text())
    assert completed['episode'] == saved['episodes'] == 1500
    assert saved['source_sha256'] == trainer.source_hashes()
    assert saved['aggregation'] == trainer.AGGREGATION_CONFIG
    shared.verify(saved['source_sha256'])
    assert shared.sha(saved['dataset']['path']) == saved['dataset']['sha256']
    checkpoint = runtime.OUTPUT / 'checkpoints/latest_model.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = payload['metadata']
    assert payload['version'] == runtime.VERSION and payload['model'] == runtime.MODEL
    assert payload['raw_features'] == runtime.SCHEMA and meta['episode'] == 1500
    assert meta['source_sha256'] == saved['source_sha256']
    data = dict(meta['config']); data['reward'] = RewardConfig(**data['reward'])
    cfg = trainer.Config(**data); trainer.validate_config(cfg)
    assert all(saved[key] == value for key, value in asdict(cfg).items())
    assert cfg.max_steps == 200
    reference_cfg = json.loads((REFERENCE_RUN / 'config.json').read_text())
    # The only algorithmic change is routing; model/version labels differ too.
    for key, value in asdict(cfg).items():
        if key not in ('model', 'routing_rule'):
            assert reference_cfg[key] == value, key
    assert reference_cfg['dataset'] == saved['dataset']
    for key in set(saved['source_sha256']) & set(reference_cfg['source_sha256']):
        assert saved['source_sha256'][key] == reference_cfg['source_sha256'][key], key
    assert json.loads((REFERENCE / 'completed.json').read_text())['scenarios'] == 100
    baseline = read_rows(REFERENCE / 'scenarios.csv')
    assert [int(row['scenario_seed']) for row in baseline] == SEEDS
    assert all(int(row['checkpoint_episode']) == 1500 for row in baseline)
    return cfg, saved, checkpoint, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    cfg, saved, checkpoint, baseline = validate()
    print(json.dumps(dict(checkpoint=str(checkpoint), episode=1500, scenarios=100)), flush=True)
    if args.check_only:
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    policy, _ = inference.InferenceAgent.load(checkpoint, args.device)
    with patch.object(protocol, 'inference', inference):
        checked = protocol.parity(policy, cfg)
    print('PARITY ' + json.dumps(checked), flush=True)
    output = args.output.resolve()
    if not output.is_relative_to(runtime.OUTPUT / 'evaluations'):
        raise ValueError('Keep evaluations inside this experiment')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / 'evaluator.py')
    checkpoint_hash, reference_hash = shared.sha(checkpoint), shared.sha(REFERENCE / 'scenarios.csv')
    source_hashes = shared.inference_sources()
    shared.write(output / 'manifest.json', dict(checkpoint=str(checkpoint),
        checkpoint_sha256=checkpoint_hash, checkpoint_episode=1500, seeds=SEEDS,
        max_steps=200, device=args.device, greedy=True, raw_feature_mask='none',
        routing=runtime.ROUTING, training_inference_parity=checked,
        formal_reward_computation=False, critic_forward=False, auxiliary_loss_computation=False,
        training_source_sha256=saved['source_sha256'], inference_source_sha256=source_hashes,
        metrics=DEFINITIONS, dataset=saved['dataset'],
        reference_csv=str(REFERENCE / 'scenarios.csv'), reference_sha256=reference_hash, started_at=now()))
    physical_refs = shared.references()
    rows = []
    for index, (seed, old) in enumerate(zip(SEEDS, baseline), 1):
        engine = inference.InferenceEngine(seed, 200)
        identity = initial_world_hash(engine.world)
        assert identity == old['initial_world_sha256']
        assert all(value[seed] == identity for value in physical_refs.values())
        movement, recorded = MovementCost(), protocol.RecordingPolicy(policy)
        while True:
            done = engine.execute(engine.prepare(recorded)); movement.observe(engine.world)
            if done:
                break
        assert engine.step == 200 and recorded.counts_seen
        row = dict(policy='SGCN-Product-Attention-withprior-PPO-only', checkpoint_kind='latest',
            checkpoint_episode=1500, scenario_seed=seed, steps=200,
            initial_world_sha256=identity, **business_metrics(engine.world, movement))
        append_csv(output / 'scenarios.csv', [row]); rows.append(row)
        if index == 1 or index % 10 == 0:
            print(f'SCENE {index}/100 seed={seed} success={row["charge_success_rate"]:.6f}', flush=True)
    summary = dict(policy='SGCN-Product-Attention-withprior-PPO-only', checkpoint_kind='latest',
                   checkpoint_episode=1500, scenarios=100)
    control_summary = dict(policy='XOR-Attention-withprior-PPO-only', checkpoint_kind='latest',
                           checkpoint_episode=1500, scenarios=100)
    differences = []
    indices = np.random.default_rng(12403).integers(100, size=(10000, 100))
    for metric in METRICS:
        a = np.array([float(row[metric]) for row in rows])
        b = np.array([float(row[metric]) for row in baseline])
        for item, values in ((summary, a), (control_summary, b)):
            item[metric] = float(values.mean())
            item[metric + '_std_across_scenarios'] = float(values.std())
        d = a - b; low, high = np.quantile(d[indices].mean(1), [.025, .975])
        differences.append(dict(contrast='product-XOR', metric=metric, mean=float(d.mean()),
                                low=float(low), high=float(high)))
    shared.verify(saved['source_sha256']); shared.verify(source_hashes)
    assert shared.sha(checkpoint) == checkpoint_hash
    assert shared.sha(REFERENCE / 'scenarios.csv') == reference_hash
    assert shared.sha(saved['dataset']['path']) == saved['dataset']['sha256']
    shared.write(output / 'summary.json', summary); append_csv(output / 'summary.csv', [summary])
    append_csv(output / 'comparison_latest.csv', [summary, control_summary])
    append_csv(output / 'paired_differences.csv', differences)
    labels = [('charge_success_rate', 'EV充电成功率/%', 100),
        ('total_ev_charging_net_profit', 'MCS+FCS总净收益/元', 1),
        ('avg_ev_charging_delay_min', 'EV平均匹配等待/分钟', 1),
        ('avg_mcs_idle_time_min', 'MCS平均累计空闲/分钟每辆', 1),
        ('avg_fcs_idle_time_min', 'FCS平均累计完全空闲/分钟每站', 1),
        ('mcs_cost', 'MCS cost/元', 1), ('mcs_ev_charging_profit', 'MCS订单收益/元', 1),
        ('fcs_ev_charging_profit', 'FCS对EV订单收益/元', 1),
        ('mcs_nonservice_movement_cost', 'MCS预调度及补电行驶成本/元', 1),
        ('mcs_success_count', 'MCS成功数', 1), ('fcs_success_count', 'FCS成功数', 1)]
    lines = ['# SGCN乘法路由 Attention vs XOR路由 Attention', '',
        '均latest1500、四项统计开启、local_outcome_v1、λ=0。',
        '种子4100–4199、200步、Actor-only argmax；与XOR基准相同CPU推理口径（默认）。',
        'XOR行复用既有测试，未重跑；逐场景初始世界状态配对校验。',
        '仅移植SGCN论文式3–6的路由，不是复现其均值算子或监督损失。', '',
        '| 指标 | 乘法路由 | XOR路由 |', '| --- | ---: | ---: |']
    for key, label, scale in labels:
        lines.append(f'| {label} | {summary[key]*scale:.4f} | {control_summary[key]*scale:.4f} |')
    lines += ['', '成功率=success/(success+failure)，逐场景等权平均；未决EV不计失败。',
        '净收益=MCS订单收益+FCS对EV订单收益−MCS非服务移动成本；MCS cost不再次扣除。',
        '配对95%bootstrap区间见paired_differences.csv；仅场景不确定性，不含多训练种子变异。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    shared.write(output / 'completed.json', dict(scenarios=100, checkpoint_episode=1500,
        initial_worlds_paired=True, source_data_checkpoint_unchanged=True, completed_at=now()))
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

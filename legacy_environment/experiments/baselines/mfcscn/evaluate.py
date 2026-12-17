"""Latest-by-default fixed100 business evaluation; Actor only, no reward/Critic."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.baselines.mfcscn import bootstrap
import numpy as np
import torch
from experiments.baselines.mfcscn.inference import InferenceAgent, InferenceEngine
from experiments.baselines.mfcscn.train import source_hashes, Config
from experiments.baselines.mfcscn.policy.observation import SCHEMA
from experiments.baselines.mfcscn.forecasting.adapter import load_forecaster
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.evaluation import (
    FIXED_SEEDS, validate_scenes, append_csv, write_json, sha256, now)
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import (
    MovementCost, business_metrics, METRICS, PRIMARY, PROFIT_PARTS, DEFINITIONS)


def reference_scenes():
    references = {}
    for name in ('static', 'random'):
        path = bootstrap.HERE.parent / name / 'results/formal_seeds4100_4199_20261022/scenarios.csv'
        if not path.exists():
            raise FileNotFoundError('Missing paired reference scenes: ' + str(path))
        rows = list(csv.DictReader(path.open()))
        if [int(r['scenario_seed']) for r in rows] != list(FIXED_SEEDS):
            raise ValueError('Invalid paired reference seeds: ' + name)
        references[name] = {int(r['scenario_seed']): r['initial_world_sha256'] for r in rows}
    return references


def report(output, summary):
    labels = (
        ('charge_success_rate', 'EV充电成功率', '%', 100),
        ('total_ev_charging_net_profit', 'MCS+FCS充电总净收益', '元/场景', 1),
        ('avg_ev_charging_delay_min', 'EV匹配前等待时长', '分钟/EV', 1),
        ('avg_mcs_idle_time_min', 'MCS平均累计空闲时长', '分钟/辆', 1),
        ('avg_fcs_idle_time_min', 'FCS平均累计完全空闲时长', '分钟/站', 1),
        ('mcs_cost', 'MCS实际移动总成本', '元/场景', 1),
        ('mcs_ev_charging_profit', 'MCS服务订单收益', '元/场景', 1),
        ('fcs_ev_charging_profit', 'FCS对EV订单收益', '元/场景', 1),
        ('mcs_nonservice_movement_cost', 'MCS预调度及补电行驶成本', '元/场景', 1))
    lines = ['# MFCSCN固定100场景测试', '',
        f"检查点：{summary['checkpoint_kind']}，第{summary['checkpoint_episode']}轮。",
        '固定种子4100–4199，每场景200步。仅Actor贪心推理，不计算reward或Critic。',
        '逐场景计算后等权平均；标准差为场景间总体标准差（ddof=0）。', '',
        '| 指标 | 单位 | 均值 ± 标准差 |', '|---|---|---:|']
    for key, label, unit, factor in labels:
        mean, std = summary[key] * factor, summary[key + '_std_across_scenarios'] * factor
        lines.append(f'| {label} | {unit} | {mean:.4f} ± {std:.4f} |')
    lines += ['', '净收益=MCS服务订单收益+FCS对EV订单收益−MCS实际预调度及补电行驶成本。',
        'MCS cost仅保存实际赴约、预调度、补电行驶能耗成本合计，不再次从净收益扣除。',
        '成功按匹配统计；等待不含行驶、绕行、充电。MCS空闲含quasi预调度；FCS完全空闲要求全部槽位为空。',
        '完整定义、场景配对及源码/数据/权重哈希见manifest.json。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=bootstrap.OUTPUT)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--kind', choices=('latest', 'best'), default='latest')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    results = (bootstrap.HERE / 'results').resolve()
    if not run.is_relative_to(results):
        parser.error('Keep MFCSCN runs inside mfcscn/results')
    cfg = json.loads((run / 'config.json').read_text())
    completed = json.loads((run / 'completed.json').read_text())
    defaults = Config()
    # Formal evaluation follows a complete run with the agreed scenario budget.
    if (cfg['episodes'], completed['episode'], cfg['max_steps'], cfg['seed'],
        cfg['eval_seed'], cfg['eval_count']) != (1500, 1500, 200, 42, 4000, 16):
        raise ValueError('Formal evaluation requires the completed1500-episode agreed run')
    if cfg['reward'] != vars(defaults.reward) or cfg['forecast_features'] != SCHEMA:
        raise ValueError('Wrong reward or handcrafted schema')
    seeds = list(FIXED_SEEDS)
    validate_scenes(seeds, 200, 'formal')
    if set(seeds) & (set(range(cfg['seed'], cfg['seed'] + cfg['episodes'])) |
                     set(range(cfg['eval_seed'], cfg['eval_seed'] + cfg['eval_count']))):
        raise ValueError('Test scenes used during training/validation')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    hashes = source_hashes()
    if hashes != cfg['source_sha256']:
        raise ValueError('Source differs from the trained run')
    dataset = cfg['dataset']
    if sha256(dataset['path']) != dataset['sha256']:
        raise ValueError('Trajectory data changed')
    checkpoint = run / 'checkpoints' / f'{args.kind}_model.pt'
    checkpoint_hash = sha256(checkpoint)
    forecaster = load_forecaster(run / 'forecaster')
    if (cfg['forecaster_metadata_sha256'] != forecaster.digest or
        cfg['forecaster_model_sha256'] != forecaster.metadata['model_sha256']):
        raise ValueError('Frozen predictor differs from trained artifact')
    agent, meta = InferenceAgent.load(checkpoint, args.device)
    expected = 1500 if args.kind == 'latest' else completed['selection']['selected_episode']
    if meta['episode'] != expected or meta['source_sha256'] != hashes:
        raise ValueError('Checkpoint metadata differs from the run')
    tag = now().replace('-', '').replace(':', '').replace('+', '_')
    output = (args.output_dir or run / f'evaluations/{args.kind}_seeds4100_4199_{tag}').resolve()
    if not output.is_relative_to(results):
        parser.error('Keep evaluation output inside mfcscn/results')
    references = reference_scenes()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'manifest.json', dict(
        started_at=now(), policy='MFCSCN', checkpoint_kind=args.kind,
        checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash, episode=meta['episode'],
        purpose='formal', seeds=seeds, max_steps=200, device=args.device, greedy=True,
        definitions=DEFINITIONS, primary_metrics=list(PRIMARY), profit_parts=list(PROFIT_PARTS),
        source_sha256=hashes, dataset=dataset, features=SCHEMA,
        forecaster_model_sha256=forecaster.metadata['model_sha256'], forecaster_metadata_sha256=forecaster.digest,
        graph_construction=False, critic_forward=False, reward_computation=False,
        mcs_cost_components_saved=False, paired_references=list(references)))
    rows = []
    for index, seed in enumerate(seeds, 1):
        engine = InferenceEngine(seed, 200, forecaster)
        scene_hash = initial_world_hash(engine.world)
        if any(reference[seed] != scene_hash for reference in references.values()):
            raise RuntimeError('Initial world differs from fixed baseline scenes')
        movement = MovementCost()
        while True:
            done = engine.execute(engine.prepare(agent))
            movement.observe(engine.world)
            if done:
                break
        row = dict(policy='MFCSCN', checkpoint_kind=args.kind, checkpoint_episode=meta['episode'],
            scenario_seed=seed, steps=engine.step, initial_world_sha256=scene_hash,
            **business_metrics(engine.world, movement), **engine.world.obs_builder.forecast.errors.metrics())
        append_csv(output / 'scenarios.csv', [row]); rows.append(row)
        print(f'SCENE {index}/100 seed={seed} success={row["charge_success_rate"]:.6f}', flush=True)
    summary = dict(policy='MFCSCN', checkpoint_kind=args.kind, checkpoint_episode=meta['episode'], scenarios=100)
    for key in (*METRICS, 'forecast_mae', 'forecast_rmse', 'persistence_mae', 'persistence_rmse'):
        values = [r[key] for r in rows]
        summary[key] = float(np.mean(values))
        summary[key + '_std_across_scenarios'] = float(np.std(values, ddof=0))
    if source_hashes() != hashes or sha256(dataset['path']) != dataset['sha256'] or sha256(checkpoint) != checkpoint_hash or load_forecaster(run / 'forecaster').digest != forecaster.digest:
        raise RuntimeError('Source/data/checkpoint changed during evaluation')
    append_csv(output / 'summary.csv', [summary]); write_json(output / 'summary.json', summary)
    report(output, summary)
    write_json(output / 'completed.json', dict(completed_at=now(), scenarios=100,
        initial_worlds_paired=True, profit_components_reconciled=True,
        files_sha256={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}))
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

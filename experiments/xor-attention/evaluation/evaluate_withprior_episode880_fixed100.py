"""Evaluate a with-prior XOR-Attention checkpoint on the same held-out scenes."""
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

runtime = importlib.import_module('experiments.xor-attention.withprior_ppo_only.runtime')
trainer = importlib.import_module('experiments.xor-attention.withprior_ppo_only.train')
inference = importlib.import_module('experiments.xor-attention.withprior_ppo_only.inference')
shared = importlib.import_module('experiments.xor-attention.evaluation.evaluate_noprior_fixed100')
from lo_reward import RewardConfig
from lo_env import Engine as ReferenceEngine
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.evaluation import append_csv, now
from experiments.baselines.common.test_baselines import physical_state
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics, METRICS

SEEDS = list(range(4100, 4200))
CHECKPOINT = runtime.OUTPUT / 'checkpoints/model_episode_880.pt'
OUTPUT = runtime.OUTPUT / 'evaluations/episode880_seeds4100_4199_20261028'


def validate(checkpoint=CHECKPOINT, episode=880):
    saved = json.loads((runtime.OUTPUT / 'config.json').read_text())
    assert saved['source_sha256'] == trainer.source_hashes()
    shared.verify(saved['source_sha256'])
    assert shared.sha(saved['dataset']['path']) == saved['dataset']['sha256']
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = payload['metadata']
    assert payload['version'] == runtime.VERSION and payload['model'] == 'xor_attention'
    assert payload['raw_features'] == runtime.SCHEMA and meta['episode'] == episode
    assert meta['source_sha256'] == saved['source_sha256']
    data = dict(meta['config']); data['reward'] = RewardConfig(**data['reward'])
    cfg = trainer.Config(**data); trainer.validate_config(cfg)
    assert all(saved[k] == v for k, v in asdict(cfg).items())
    assert cfg.max_steps == 200 and cfg.raw_feature_mask == 'none'
    assert cfg.success_coef == cfg.edge_coef == 0 and cfg.auxiliary_objective == 'none'
    assert not set(SEEDS) & (set(range(cfg.seed, cfg.seed + cfg.episodes)) |
                             set(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)))
    refs = shared.references()
    assert set(refs) == {'static', 'random'}
    return cfg, saved, refs, shared.sha(checkpoint)


class RecordingPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.counts_seen = False
        self.observations = []

    def choose(self, observations, remaining_time):
        self.observations = observations
        for observation in observations:
            state = observation['low_self_state']; cursor = 1
            for count, width in ((10, 18), (5, 10), (300, 13)):
                end = cursor + count * width
                self.counts_seen |= bool(np.any(state[cursor:end].reshape(count, width)[:, -4:]))
                cursor = end
        return self.policy.choose(observations, remaining_time)


def parity(policy, cfg):
    class RefPolicy:
        def decide(self, observations, global_state, context, uniforms, *, greedy=False):
            self.observations = observations
            choices = policy.choose(observations, float(context[0]))
            return choices, [0.] * len(choices), [0.] * len(choices)
    mine = inference.InferenceEngine(4100, 200)
    ref = ReferenceEngine(4100, 200, cfg.reward)
    recorded, reference = RecordingPolicy(policy), RefPolicy()
    decisions = 0
    for _ in range(200):
        a = mine.prepare(recorded); b = ref.prepare(reference, greedy=True)
        assert len(recorded.observations) == len(reference.observations)
        for x, y in zip(recorded.observations, reference.observations):
            for key in ('low_self_state', 'low_candidates', 'low_candidate_mask', 'candidate_ids'):
                np.testing.assert_array_equal(x[key], y[key])
            decisions += 1
        keys = ('requested_mode', 'target_pos', 'low_candidate_id', 'high_option_id')
        assert [tuple(x.get(k) for k in keys) for x in a.actions] == [tuple(x.get(k) for k in keys) for x in b.actions]
        done = mine.execute(a); assert done == ref.execute(b)
        assert physical_state(mine) == physical_state(ref)
        if done: break
    assert mine.step == 200 and recorded.counts_seen
    return dict(seed=4100, steps=200, decisions=decisions, inputs_actions_physics_equal=True,
                nonzero_neighbor_counts_observed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--checkpoint-kind', choices=('episode', 'latest', 'best'), default='episode')
    parser.add_argument('--episode', type=int, default=880)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    filename = (f'model_episode_{args.episode}.pt' if args.checkpoint_kind == 'episode'
                else f'{args.checkpoint_kind}_model.pt')
    checkpoint = runtime.OUTPUT / 'checkpoints' / filename
    episode = int(torch.load(checkpoint, map_location='cpu', weights_only=False)['metadata']['episode'])
    if args.checkpoint_kind == 'episode':
        assert episode == args.episode
    else:
        completed = json.loads((runtime.OUTPUT / 'completed.json').read_text())
        assert completed['episode'] == 1500
        assert episode == (1500 if args.checkpoint_kind == 'latest' else completed['selection']['selected_episode'])
    cfg, saved, refs, checkpoint_hash = validate(checkpoint, episode)
    print(json.dumps(dict(checkpoint=str(checkpoint), episode=episode, scenarios=100)), flush=True)
    if args.check_only: return
    if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    policy, meta = inference.InferenceAgent.load(checkpoint, args.device)
    assert meta['episode'] == episode
    checked = parity(policy, cfg)
    print('PARITY ' + json.dumps(checked), flush=True)
    label = f'episode{episode}' if args.checkpoint_kind == 'episode' else args.checkpoint_kind
    output = (args.output or runtime.OUTPUT / f'evaluations/{label}_seeds4100_4199_20261028').resolve()
    if not output.is_relative_to(runtime.OUTPUT / 'evaluations'):
        raise ValueError('Output must be under withprior_ppo_only/evaluations')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / 'evaluator.py')
    shared.write(output / 'manifest.json', dict(checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
        checkpoint_kind=args.checkpoint_kind, checkpoint_episode=episode, seeds=SEEDS, max_steps=200, device=args.device, greedy=True,
        training_inference_parity=checked, raw_feature_mask='none', reward_computation=False,
        critic_forward=False, auxiliary_loss_computation=False, training_source_sha256=saved['source_sha256'],
        dataset=saved['dataset'], evaluator_sha256=shared.sha(__file__), started_at=now()))
    rows = []
    for i, seed in enumerate(SEEDS, 1):
        engine = inference.InferenceEngine(seed, 200)
        identity = initial_world_hash(engine.world)
        assert all(reference[seed] == identity for reference in refs.values())
        movement = MovementCost(); recorded = RecordingPolicy(policy)
        while True:
            done = engine.execute(engine.prepare(recorded)); movement.observe(engine.world)
            if done: break
        assert engine.step == 200 and recorded.counts_seen
        row = dict(policy='XOR-Attention-withprior-PPO-only', checkpoint_kind=args.checkpoint_kind, checkpoint_episode=episode,
                   scenario_seed=seed, steps=200, initial_world_sha256=identity, **business_metrics(engine.world, movement))
        append_csv(output / 'scenarios.csv', [row]); rows.append(row)
        print(f'SCENE {i}/100 seed={seed} success={row["charge_success_rate"]:.6f}', flush=True)
    shared.verify(saved['source_sha256'])
    assert shared.sha(saved['dataset']['path']) == saved['dataset']['sha256']
    assert shared.sha(checkpoint) == checkpoint_hash
    summary = dict(policy='XOR-Attention-withprior-PPO-only', checkpoint_kind=args.checkpoint_kind, checkpoint_episode=episode, scenarios=100)
    for metric in METRICS:
        values = np.array([r[metric] for r in rows])
        summary[metric] = float(values.mean()); summary[metric + '_std_across_scenarios'] = float(values.std())
    shared.write(output / 'summary.json', summary); append_csv(output / 'summary.csv', [summary])
    labels = [('charge_success_rate', 'EV成功率', '%', 100),
        ('total_ev_charging_net_profit', 'FCS+MCS净收益', '元/场景', 1),
        ('avg_ev_charging_delay_min', 'EV匹配前等待', '分钟/EV', 1),
        ('success_count', 'EV成功数', '个/场景', 1), ('failure_count', 'EV失败数', '个/场景', 1),
        ('mcs_success_count', 'MCS服务成功数', '个/场景', 1),
        ('fcs_success_count', 'FCS服务成功数', '个/场景', 1),
        ('mcs_ev_charging_profit', 'MCS订单收益', '元/场景', 1),
        ('fcs_ev_charging_profit', 'FCS对EV订单收益', '元/场景', 1),
        ('mcs_nonservice_movement_cost', 'MCS非服务移动成本', '元/场景', 1),
        ('mcs_cost', 'MCS实际移动总成本', '元/场景', 1),
        ('avg_mcs_idle_time_min', 'MCS平均累计空闲', '分钟/辆', 1),
        ('avg_fcs_idle_time_min', 'FCS平均完全空闲', '分钟/站', 1)]
    lines = [f'# XOR-Attention withprior PPO-only {args.checkpoint_kind} 第{episode}轮：100固定场景', '',
        '种子4100–4199、200步、argmax；训练及验证不使用这100个种子。',
        '保留4项邻域统计特征；正式测试不计算reward、Critic或辅助loss。',
        '首场景对训练引擎完整200步校验输入、动作和物理状态；场景均值±总体标准差。', '',
        '| 指标 | 单位 | 均值 ± 标准差 |', '| --- | --- | ---: |']
    for metric, label, unit, scale in labels:
        lines.append(f'| {label} | {unit} | {summary[metric]*scale:.4f} ± {summary[metric+"_std_across_scenarios"]*scale:.4f} |')
    lines += ['', '成功指匹配成功；成功率以成功/(成功+失败)逐场景计算。',
        '净收益=MCS订单收益+FCS对EV订单收益−MCS非服务移动成本。等待仅包含匹配前等待。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    shared.write(output / 'completed.json', dict(scenarios=100, checkpoint_kind=args.checkpoint_kind, checkpoint_episode=episode,
        training_inference_parity=checked, source_data_checkpoint_unchanged=True, completed_at=now()))
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

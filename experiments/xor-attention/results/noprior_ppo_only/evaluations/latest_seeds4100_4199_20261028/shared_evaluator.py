"""Actor-only latest/best evaluation of noprior Utility/Geometry on reserved seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

SEEDS = list(range(4100, 4200))
MODELS = ('geometry', 'utility')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def verify(hashes):
    bad = [name for name, digest in hashes.items() if sha(ROOT / name) != digest]
    if bad:
        raise RuntimeError('Sources changed: ' + str(bad))


def resolve(name, checkpoint_kind='latest'):
    prefix = 'experiments.xor-attention.noprior_' + name
    runtime = importlib.import_module(prefix + '.runtime')
    trainer = importlib.import_module(prefix + '.train')
    inference = importlib.import_module(prefix + '.inference')
    from lo_reward import RewardConfig
    run = runtime.OUTPUT
    saved = json.loads((run / 'config.json').read_text())
    completed = json.loads((run / 'completed.json').read_text())
    assert saved['episodes'] == completed['episode'] == 1500
    assert saved['source_sha256'] == trainer.source_hashes()
    verify(saved['source_sha256'])
    assert sha(saved['dataset']['path']) == saved['dataset']['sha256']
    path = run / f'checkpoints/{checkpoint_kind}_model.pt'
    payload = torch.load(path, map_location='cpu', weights_only=False)
    meta = payload['metadata']
    assert payload['version'] == runtime.VERSION and payload['model'] == 'xor_attention'
    assert payload['raw_features'] == runtime.SCHEMA
    episode = int(meta['episode'])
    assert 0 <= episode <= completed['episode']
    if checkpoint_kind == 'latest':
        assert episode == completed['episode']
    assert meta['source_sha256'] == saved['source_sha256']
    data = dict(meta['config']); data['reward'] = RewardConfig(**data['reward'])
    cfg = trainer.Config(**data); trainer.validate_config(cfg)
    assert all(saved[k] == v for k, v in asdict(cfg).items())
    assert cfg.max_steps == 200
    assert set(SEEDS).isdisjoint(range(cfg.seed, cfg.seed + cfg.episodes))
    assert set(SEEDS).isdisjoint(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count))
    if name == 'geometry':
        assert cfg.edge_coef == .01 and cfg.success_coef == 0
        assert sha(run / 'edge_calibration.json') == cfg.edge_calibration_sha256
    elif name == 'utility':
        assert cfg.success_coef == .1 and cfg.auxiliary_objective == 'action_utility_v1'
    elif name == 'ppo_only':
        assert cfg.success_coef == cfg.edge_coef == 0 and cfg.auxiliary_objective == 'none'
    else:
        raise ValueError('Unsupported noprior variant: ' + name)
    return dict(name=name, runtime=runtime, trainer=trainer, inference=inference,
                cfg=cfg, saved=saved, path=path, sha256=sha(path), episode=episode,
                checkpoint_kind=checkpoint_kind)


def inference_sources():
    files = {}
    for module in list(sys.modules.values()):
        value = getattr(module, '__file__', None)
        if value and str(value).endswith('.py'):
            path = Path(value).resolve()
            if path.is_file() and path.is_relative_to(ROOT):
                files[str(path.relative_to(ROOT))] = sha(path)
    return files


def references():
    result = {}
    for family in ('static', 'random'):
        path = ROOT / f'experiments/baselines/{family}/results/formal_seeds4100_4199_20261022/scenarios.csv'
        if path.exists():
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            assert [int(r['scenario_seed']) for r in rows] == SEEDS
            result[family] = {int(r['scenario_seed']): r['initial_world_sha256'] for r in rows}
    return result


class GuardPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.last_observations = []
        self.initial_graph_sha256 = None

    def choose(self, observations, remaining_time):
        self.last_observations = observations
        if observations:
            states = observations[0]['low_self_state']
            cursor = 1
            for count, width in ((10, 18), (5, 10), (300, 13)):
                end = cursor + count * width
                assert not np.any(states[cursor:end].reshape(count, width)[:, -4:]), 'Unmasked counts'
                cursor = end
            if self.initial_graph_sha256 is None:
                self.initial_graph_sha256 = hashlib.sha256(np.ascontiguousarray(states[1:]).tobytes()).hexdigest()
        return self.policy.choose(observations, remaining_time)


def parity(context, policy):
    from lo_env import Engine as ReferenceEngine
    from experiments.baselines.common.test_baselines import physical_state
    class ReferencePolicy:
        def decide(self, observations, global_state, context, uniforms, *, greedy=False):
            self.last_observations = observations
            choices = policy.choose(observations, float(context[0]))
            return choices, [0.] * len(choices), [0.] * len(choices)
    mine = context['inference'].InferenceEngine(4100, 200)
    with context['runtime'].activated():
        reference = ReferenceEngine(4100, 200, context['cfg'].reward)
        guarded, reference_policy = GuardPolicy(policy), ReferencePolicy()
        decisions = 0
        for _ in range(200):
            a = mine.prepare(guarded); b = reference.prepare(reference_policy, greedy=True)
            assert len(guarded.last_observations) == len(reference_policy.last_observations)
            for x, y in zip(guarded.last_observations, reference_policy.last_observations):
                for key in ('low_self_state', 'low_candidates', 'low_candidate_mask', 'candidate_ids'):
                    np.testing.assert_array_equal(x[key], y[key])
                decisions += 1
            keys = ('requested_mode', 'target_pos', 'low_candidate_id', 'high_option_id')
            assert [tuple(x.get(k) for k in keys) for x in a.actions] == [tuple(x.get(k) for k in keys) for x in b.actions]
            done = mine.execute(a)
            assert done == reference.execute(b)
            assert physical_state(mine) == physical_state(reference)
            if done:
                break
        assert mine.step == 200
    return dict(seed=4100, steps=200, decisions=decisions, inputs_actions_physics_equal=True)


def run_one(name, output, device, checkpoint_kind):
    context = resolve(name, checkpoint_kind)
    from experiments.baselines.common.environment import initial_world_hash
    from experiments.baselines.common.evaluation import append_csv, now
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics, METRICS
    policy, meta = context['inference'].InferenceAgent.load(context['path'], device)
    assert meta['episode'] == context['episode']
    checked = parity(context, policy)
    print('PARITY ' + json.dumps(dict(model=name, **checked)), flush=True)
    directory = output / name; directory.mkdir(exist_ok=False)
    ref = references(); hashes = inference_sources()
    write(directory / 'manifest.json', dict(policy='xor_attention_noprior_' + name, checkpoint=str(context['path']),
        checkpoint_sha256=context['sha256'], checkpoint_kind=checkpoint_kind,
        checkpoint_episode=context['episode'], seeds=SEEDS, device=device,
        max_steps=200, greedy=True, feature_mask=context['cfg'].raw_feature_mask,
        training_source_sha256=context['saved']['source_sha256'], inference_source_sha256=hashes,
        formal_reward_computation=False, critic_forward=False, auxiliary_loss_computation=False,
        parity_reference_reward_computation=True, parity=checked, scene_references=list(ref), started_at=now()))
    rows = []
    for index, seed in enumerate(SEEDS, 1):
        engine = context['inference'].InferenceEngine(seed, 200)
        world_hash = initial_world_hash(engine.world)
        assert all(r[seed] == world_hash for r in ref.values())
        movement, guarded = MovementCost(), GuardPolicy(policy)
        while True:
            done = engine.execute(engine.prepare(guarded)); movement.observe(engine.world)
            if done:
                break
        assert engine.step == 200 and guarded.initial_graph_sha256 is not None
        row = dict(policy='xor_attention_noprior_' + name, checkpoint_kind=checkpoint_kind, checkpoint_episode=context['episode'],
            scenario_seed=seed, steps=engine.step, initial_world_sha256=world_hash,
            initial_graph_sha256=guarded.initial_graph_sha256, **business_metrics(engine.world, movement))
        append_csv(directory / 'scenarios.csv', [row]); rows.append(row)
        if index % 10 == 0 or index == 1:
            print(json.dumps(dict(policy=name, complete=index, total=100, seed=seed,
                success=row['charge_success_rate'], net_profit=row['total_ev_charging_net_profit'])), flush=True)
    summary = dict(policy='xor_attention_noprior_' + name, checkpoint_kind=checkpoint_kind, checkpoint_episode=context['episode'], scenarios=100)
    for key in METRICS:
        values = [r[key] for r in rows]
        summary[key] = float(np.mean(values))
        summary[key + '_std_across_scenarios'] = float(np.std(values, ddof=0))
    verify(context['saved']['source_sha256']); verify(hashes)
    assert sha(context['saved']['dataset']['path']) == context['saved']['dataset']['sha256']
    assert sha(context['path']) == context['sha256']
    write(directory / 'summary.json', summary); append_csv(directory / 'summary.csv', [summary])
    write(directory / 'completed.json', dict(scenarios=100, checkpoint_kind=checkpoint_kind, checkpoint_episode=context['episode'],
        checkpoint_source_dataset_unchanged=True, parity=checked, completed_at=now()))


def summarize(output, checkpoint_kind):
    from experiments.baselines.common.evaluation import append_csv, now
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import METRICS
    rows, summaries = {}, []
    for name in MODELS:
        directory = output / name
        assert json.loads((directory / 'completed.json').read_text())['scenarios'] == 100
        with (directory / 'scenarios.csv').open() as stream:
            rows[name] = list(csv.DictReader(stream))
        assert [int(r['scenario_seed']) for r in rows[name]] == SEEDS
        summaries.append(json.loads((directory / 'summary.json').read_text()))
    for a, b in zip(rows['geometry'], rows['utility']):
        assert a['initial_world_sha256'] == b['initial_world_sha256']
        assert a['initial_graph_sha256'] == b['initial_graph_sha256']
    differences = []
    for key in METRICS:
        values = np.array([float(a[key]) - float(b[key]) for a, b in zip(rows['geometry'], rows['utility'])])
        rng = np.random.default_rng(12403)
        means = values[rng.integers(100, size=(10000, 100))].mean(1)
        differences.append(dict(contrast='geometry-utility', metric=key, mean=float(values.mean()),
            low=float(np.quantile(means, .025)), high=float(np.quantile(means, .975))))
    append_csv(output / 'summary.csv', summaries); write(output / 'summary.json', summaries)
    append_csv(output / 'paired_differences.csv', differences)
    labels = [('charge_success_rate', 'EV充电成功率', 100),
        ('total_ev_charging_net_profit', 'MCS+FCS净收益/元', 1),
        ('avg_ev_charging_delay_min', 'EV匹配前等待/分钟', 1),
        ('avg_mcs_idle_time_min', 'MCS累计空闲/分钟每辆', 1),
        ('avg_fcs_idle_time_min', 'FCS累计完全空闲/分钟每站', 1),
        ('mcs_cost', 'MCS实际移动总成本/元', 1),
        ('mcs_ev_charging_profit', 'MCS服务订单收益/元', 1),
        ('fcs_ev_charging_profit', 'FCS对EV订单收益/元', 1),
        ('mcs_nonservice_movement_cost', 'MCS非服务移动成本/元', 1)]
    assert all(s['checkpoint_kind'] == checkpoint_kind for s in summaries)
    lines = [f'# XOR-Attention noprior两款{checkpoint_kind}：100固定场景', '',
        f"Geometry系数0.01、第{summaries[0]['checkpoint_episode']}轮；Utility系数0.1、第{summaries[1]['checkpoint_episode']}轮。",
        '种子4100—4199，与训练/验证不重叠；200步、GPU Actor-only argmax。',
        '三类节点末四个邻域计数字段保持屏蔽；首次完整200步与训练引擎逐步核对输入、动作和物理状态。',
        '正式测试不计算reward、Critic或辅助loss，不更新参数。几何及Utility模型场景初始world/graph哈希配对一致。',
        '下表为场景等权均值；成功率为success/(success+failure)，未决EV不计失败。', '',
        '| 指标 | Geometry λ=0.01 | Utility λ=0.1 |', '| --- | ---: | ---: |']
    for key, label, scale in labels:
        lines.append('| ' + label + ' | ' + ' | '.join(f'{s[key]*scale:.4f}' for s in summaries) + ' |')
    lines += ['', '净收益=MCS服务订单收益+FCS对EV订单收益−MCS非服务移动成本。',
        'MCS实际移动总成本为实际赴约、预调度、补电行驶能耗成本；不重复从净收益扣除。',
        'EV等待不含赴约/绕行/充电时间；MCS空闲包含quasi预调度，FCS空闲要求全部槽位空闲。',
        '逐场景和标准差见模型子目录及summary.csv；配对95%bootstrap区间见paired_differences.csv。',
        '区间反映场景变异，不包括训练种子的变异。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    write(output / 'completed.json', dict(scenarios=100, evaluations=200, checkpoint_kind=checkpoint_kind,
        initial_worlds_and_graphs_paired=True, completed_at=now()))
    print('COMPLETE ' + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--worker', choices=MODELS)
    parser.add_argument('--checkpoint-kind', choices=('latest', 'best'), default='latest')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    selected = (args.worker,) if args.worker else MODELS
    contexts = {name: resolve(name, args.checkpoint_kind) for name in selected}
    if len(contexts) == 2:
        assert asdict(contexts['geometry']['cfg'].reward) == asdict(contexts['utility']['cfg'].reward)
        assert contexts['geometry']['saved']['dataset'] == contexts['utility']['saved']['dataset']
    if args.check_only:
        print(json.dumps({n: dict(checkpoint=str(c['path']), episode=c['episode'],
            coefficient=c['cfg'].edge_coef if n == 'geometry' else c['cfg'].success_coef) for n, c in contexts.items()}, indent=2))
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    output = args.output.resolve()
    if args.worker:
        assert (output / 'manifest.json').exists()
        run_one(args.worker, output, args.device, args.checkpoint_kind)
        return
    from experiments.baselines.common.evaluation import now
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import DEFINITIONS
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output / 'evaluator.py')
    write(output / 'manifest.json', dict(seeds=SEEDS, max_steps=200, device=args.device, greedy=True,
        checkpoint_kind=args.checkpoint_kind, workers=2, metrics=DEFINITIONS,
        checkpoints={n: dict(path=str(c['path']), sha256=c['sha256'], episode=c['episode'],
            version=c['runtime'].VERSION, feature_mask=c['cfg'].raw_feature_mask) for n, c in contexts.items()},
        training_reward=asdict(contexts['geometry']['cfg'].reward), evaluator_sha256=sha(__file__), started_at=now()))
    def run(name):
        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--output', str(output),
                        '--device', args.device, '--worker', name,
                        '--checkpoint-kind', args.checkpoint_kind], check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, MODELS))
    summarize(output, args.checkpoint_kind)


if __name__ == '__main__':
    main()

"""Best800/latest1500, CPU argmax, the same100 fixed seeds4100..4199."""
import argparse
import csv
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.candidate_supply_demand_v1 import runtime, train, inference
from lo_reward import RewardConfig
from lo_env import Engine
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.evaluation import append_csv, now
from experiments.baselines.common.test_baselines import physical_state
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import (
    MovementCost, business_metrics, METRICS, DEFINITIONS)

shared = importlib.import_module('experiments.xor-attention.evaluation.evaluate_noprior_fixed100')
SEEDS = list(range(4100, 4200))
OUTPUT = runtime.OUTPUT / 'evaluations/best_latest_seeds4100_4199_20261029'
REFERENCE = ROOT / 'experiments/xor-attention/results/withprior_ppo_only/evaluations'


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify_bridge(previous, current):
    """Best predates numerical PPO guard; inference sources must be identical."""
    if previous == current:
        return None
    changed = {p for p in previous if previous[p] != current.get(p)}
    added = set(current) - set(previous)
    if changed != {'experiments/candidate_supply_demand_v1/train.py'} or added != {
            'experiments/candidate_supply_demand_v1/' + name
            for name in ('ppo.py', 'resume.py', 'test_replay_guard.py')}:
        raise ValueError('Unexpected pre-resume source differences')
    for path, digest in previous.items():
        if shared.sha(runtime.OUTPUT / 'source_snapshot' / path) != digest:
            raise ValueError('Original Best source snapshot changed: ' + path)
    for record in sorted((runtime.OUTPUT / 'resume_history').glob('*/migration.json')):
        data = json.loads(record.read_text())
        if data['original_sources'] == previous and data['resumed_sources'] == current:
            snapshot = record.parent / 'resumed_source_snapshot'
            if any(shared.sha(snapshot / path) != digest for path, digest in current.items()):
                raise ValueError('Resumed source snapshot changed')
            return dict(migration_record=str(record), sha256=shared.sha(record),
                        inference_sources_unchanged=True,
                        training_only_change='verified numeric PPO replay guard')
    raise ValueError('No audited source bridge for pre-resume Best')


def validate(kind):
    saved = json.loads((runtime.OUTPUT / 'config.json').read_text())
    done = json.loads((runtime.OUTPUT / 'completed.json').read_text())
    if saved['episodes'] != 1500 or done['episode'] != 1500:
        raise ValueError('Require completed1500 run')
    current = train.source_hashes()
    if current != saved['source_sha256']:
        raise ValueError('Training sources changed')
    shared.verify(current)
    if shared.sha(saved['dataset']['path']) != saved['dataset']['sha256']:
        raise ValueError('Dataset changed')
    checkpoint = runtime.OUTPUT / f'checkpoints/{kind}_model.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if (payload['version'] != runtime.VERSION or payload['model'] != runtime.MODEL
            or payload['raw_features'] != runtime.SCHEMA):
        raise ValueError('Wrong model/version/raw features')
    meta = payload['metadata']
    expected = 1500 if kind == 'latest' else done['selection']['selected_episode']
    if meta['episode'] != expected:
        raise ValueError('Wrong checkpoint episode')
    data = dict(meta['config']); data['reward'] = RewardConfig(**data['reward'])
    cfg = train.Config(**data); train.validate_config(cfg)
    if not all(saved[key] == value for key, value in asdict(cfg).items()):
        raise ValueError('Checkpoint/run configuration differs')
    if cfg.max_steps != 200 or set(SEEDS) & (set(range(cfg.seed, cfg.seed + cfg.episodes)) |
                                              set(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count))):
        raise ValueError('Test seed leakage/horizon mismatch')
    bridge = verify_bridge(meta['source_sha256'], current)
    return dict(kind=kind, path=checkpoint, sha256=shared.sha(checkpoint), episode=meta['episode'],
                cfg=cfg, saved=saved, checkpoint_sources=meta['source_sha256'], source_bridge=bridge)


class RecordingPolicy:
    def __init__(self, policy):
        self.policy, self.counts_seen = policy, False
        self.observations, self.context = [], None

    def choose_with_context(self, observations, context):
        self.observations, self.context = observations, context.copy()
        for observation in observations:
            state, cursor = observation['low_self_state'], 1
            for count, width in ((10, 18), (5, 10), (300, 13)):
                end = cursor + count * width
                self.counts_seen |= bool(np.any(state[cursor:end].reshape(count, width)[:, -4:]))
                cursor = end
        return self.policy.choose_with_context(observations, context)


def parity(policy, context):
    """Native Agent greedy decisions, not an inference-only surrogate decoder."""
    native, _ = runtime.Agent.load(context['path'], 'cpu', optimizers=False)
    if policy.device.type != 'cpu':
        native, _ = runtime.Agent.load(context['path'], policy.device, optimizers=False)
    recorded = RecordingPolicy(policy)
    mine, reference = inference.InferenceEngine(4100, 200), Engine(4100, 200, context['cfg'].reward)
    decisions = 0

    class NativePolicy:
        def decide(self, observations, global_state, ctx, uniforms, *, greedy=False):
            nonlocal decisions
            np.testing.assert_array_equal(ctx, recorded.context)
            if len(observations) != len(recorded.observations):
                raise ValueError('Different observation counts')
            for a, b in zip(observations, recorded.observations):
                for key in ('low_self_state', 'low_candidates', 'low_candidate_mask', 'candidate_ids'):
                    np.testing.assert_array_equal(a[key], b[key])
                decisions += 1
            return native.decide(observations, global_state, ctx, uniforms, greedy=True)

    for _ in range(200):
        a, b = mine.prepare(recorded), reference.prepare(NativePolicy(), greedy=True)
        keys = ('requested_mode', 'target_pos', 'low_candidate_id', 'high_option_id')
        if [tuple(x.get(k) for k in keys) for x in a.actions] != [tuple(x.get(k) for k in keys) for x in b.actions]:
            raise ValueError('Native training/inference action mismatch at step' + str(mine.step))
        if mine.execute(a) != reference.execute(b) or physical_state(mine) != physical_state(reference):
            raise ValueError('Physical state mismatch')
    if mine.step != 200 or not recorded.counts_seen:
        raise ValueError('Incomplete parity or counts missing')
    return dict(seed=4100, steps=200, decisions=decisions, all_five_context_fields_equal=True,
                native_Agent_actions_equal=True, observations_and_physics_equal=True,
                nonzero_neighbor_counts_observed=True)


def references():
    result = {}
    for label, folder in (('old_xor_best', 'episode880_seeds4100_4199_20261028'),
                          ('old_xor_latest', 'latest_seeds4100_4199_20261028')):
        path = REFERENCE / folder / 'scenarios.csv'
        if path.is_file():
            rows = read_rows(path)
            if [int(r['scenario_seed']) for r in rows] != SEEDS:
                raise ValueError('Historical scene seeds mismatch')
            result[label] = dict(path=path, rows=rows, sha256=shared.sha(path))
    return result


def summary(rows, label, kind, episode):
    result = dict(policy=label, checkpoint_kind=kind, checkpoint_episode=episode, scenarios=100)
    for metric in METRICS:
        a = np.asarray([float(r[metric]) for r in rows])
        result[metric] = float(a.mean())
        result[metric + '_std_across_scenarios'] = float(a.std())
    return result


def run_one(context, output, device, refs):
    policy, meta = inference.InferenceAgent.load(context['path'], device)
    checked = parity(policy, context)
    print('PARITY ' + json.dumps(dict(kind=context['kind'], **checked)), flush=True)
    directory = output / context['kind']; directory.mkdir(exist_ok=False)
    hashes = shared.inference_sources()
    for path in Path(__file__).parent.glob('*.py'):
        hashes[str(path.relative_to(ROOT))] = shared.sha(path)
    shared.write(directory / 'manifest.json', dict(checkpoint=str(context['path']),
        checkpoint_sha256=context['sha256'], checkpoint_kind=context['kind'], checkpoint_episode=context['episode'],
        seeds=SEEDS, max_steps=200, device=device, greedy=True, raw_feature_mask='none',
        training_inference_parity=checked, formal_reward_computation=False,
        critic_forward=False, auxiliary_loss_computation=False, business_context_fields=5,
        parity_reference_reward_computation=True, parity_reference_critic_forward=True,
        training_source_sha256=context['saved']['source_sha256'],
        checkpoint_source_sha256=context['checkpoint_sources'], source_bridge=context['source_bridge'],
        inference_source_sha256=hashes, dataset=context['saved']['dataset'], metrics=DEFINITIONS,
        references={k:dict(path=str(v['path']),sha256=v['sha256']) for k,v in refs.items()}, started_at=now()))
    world_refs = shared.references()
    if set(world_refs) != {'static', 'random'}:
        raise ValueError('Missing baseline physical scene references')
    rows = []; started = time.perf_counter()
    for index, seed in enumerate(SEEDS):
        engine = inference.InferenceEngine(seed, 200)
        identity = initial_world_hash(engine.world)
        if any(ref[seed] != identity for ref in world_refs.values()) or any(
                v['rows'][index]['initial_world_sha256'] != identity for v in refs.values()):
            raise ValueError('Initial physical scenario does not match prior tests')
        movement, recorded = MovementCost(), RecordingPolicy(policy)
        while True:
            done = engine.execute(engine.prepare(recorded)); movement.observe(engine.world)
            if done: break
        if engine.step != 200 or not recorded.counts_seen:
            raise ValueError('Incomplete scene or missing native count inputs')
        row = dict(policy='candidate_supply_demand_v1', checkpoint_kind=context['kind'],
            checkpoint_episode=context['episode'], scenario_seed=seed, steps=200,
            initial_world_sha256=identity, **business_metrics(engine.world, movement))
        append_csv(directory / 'scenarios.csv', [row]); rows.append(row)
        if index == 0 or (index + 1) % 10 == 0:
            print('SCENE ' + json.dumps(dict(kind=context['kind'], complete=index+1, total=100,
                seed=seed, success=row['charge_success_rate'], net_profit=row['total_ev_charging_net_profit'],
                elapsed_seconds=time.perf_counter()-started)), flush=True)
    shared.verify(context['saved']['source_sha256']); shared.verify(hashes)
    if shared.sha(context['path']) != context['sha256'] or shared.sha(context['saved']['dataset']['path']) != context['saved']['dataset']['sha256']:
        raise ValueError('Checkpoint/dataset changed during evaluation')
    for ref in refs.values():
        if shared.sha(ref['path']) != ref['sha256']: raise ValueError('Reference CSV changed')
    result = summary(rows, 'candidate_supply_demand_v1', context['kind'], context['episode'])
    shared.write(directory / 'summary.json', result); append_csv(directory / 'summary.csv', [result])
    shared.write(directory / 'completed.json', dict(scenarios=100, checkpoint_episode=context['episode'],
        kind=context['kind'], source_data_checkpoint_unchanged=True, parity=checked, completed_at=now()))
    print('MODEL_COMPLETE ' + context['kind'], flush=True)
    return rows, result


def combine(output, results, refs, device):
    groups = {kind: rows for kind, (rows, _) in results.items()}
    summaries = [result for _, result in results.values()]
    for label, ref in refs.items():
        groups[label] = ref['rows']
        first = ref['rows'][0]
        summaries.append(summary(ref['rows'], 'old_xor_attention_withprior', label.removeprefix('old_xor_'), int(first['checkpoint_episode'])))
    for values in groups.values():
        if [int(r['scenario_seed']) for r in values] != SEEDS:
            raise ValueError('Combined scenario order mismatch')
    for values in groups.values():
        for a, b in zip(next(iter(groups.values())), values):
            if a['initial_world_sha256'] != b['initial_world_sha256']:
                raise ValueError('Combined physical scenarios do not pair')
    pairs = [('latest', 'best')]
    pairs += [(kind, 'old_xor_' + kind) for kind in ('best', 'latest') if 'old_xor_' + kind in groups]
    boot = np.random.default_rng(12403).integers(100, size=(10000, 100))
    differences = []
    for a, b in pairs:
        for metric in METRICS:
            d = np.array([float(x[metric])-float(y[metric]) for x,y in zip(groups[a],groups[b])])
            low, high = np.quantile(d[boot].mean(1), [.025, .975])
            differences.append(dict(contrast=a+'-'+b,metric=metric,mean=float(d.mean()),low=float(low),high=float(high)))
    shared.write(output / 'summary.json', summaries); append_csv(output / 'summary.csv', summaries)
    append_csv(output / 'paired_differences.csv', differences)
    lines = ['# Candidate supply-demand v1: Best / Latest100固定场景', '',
        f'seed4100–4199，各200step，{device} argmax，原生4项统计全开；新模型完整5维当前上下文。',
        '新模型重新测试；old_xor行仅复用历史同场景结果，不重新测试或修改旧模型。',
        '正式测试不计算reward、Critic、辅助项；每款首场景单独进行原训练入口200步一致性检查。', '',
        '| 模型 | Checkpoint | 成功率/% | 总净收益/元 | EV等待/分钟 | MCS成功数 | FCS成功数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for s in summaries:
        lines.append(f'| {s["policy"]} {s["checkpoint_kind"]} | {s["checkpoint_episode"]} | '
            f'{s["charge_success_rate"]*100:.4f} | {s["total_ev_charging_net_profit"]:.2f} | '
            f'{s["avg_ev_charging_delay_min"]:.4f} | {s["mcs_success_count"]:.2f} | {s["fcs_success_count"]:.2f} |')
    lines += ['', '成功率逐场景按success/(success+failure)计算后等权平均，未决EV不当作失败。',
        '净收益=MCS订单收益+FCS对EV订单收益−MCS非服务移动成本；不再次扣减MCS cost。',
        '其余指标与逐场景标准差见summary.csv；配对bootstrap95%区间见paired_differences.csv。',
        '区间仅反映场景变异，不包含多训练种子变异；4100–4199是历史复用比较集，并非新盲测集。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    shared.write(output / 'completed.json', dict(models=['best','latest'],scenarios_per_model=100,
        initial_worlds_paired=True,completed_at=now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--parity-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    contexts = [validate(kind) for kind in ('best','latest')]
    refs = references()
    print('VALIDATED ' + json.dumps([dict(kind=c['kind'],episode=c['episode'],source_bridge=c['source_bridge']) for c in contexts]), flush=True)
    if args.check_only: return
    if args.parity_only:
        for context in contexts:
            policy, _ = inference.InferenceAgent.load(context['path'], args.device)
            print('PARITY ' + json.dumps(dict(kind=context['kind'],**parity(policy,context))),flush=True)
        return
    output = args.output.resolve()
    if not output.is_relative_to(runtime.OUTPUT / 'evaluations'):
        raise ValueError('Keep tests inside this experiment/evaluations')
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__, output / 'evaluator.py')
    results = {}
    for context in contexts:
        results[context['kind']] = run_one(context,output,args.device,refs)
    combine(output,results,refs,args.device)
    print('COMPLETE ' + str(output),flush=True)


if __name__ == '__main__':
    main()

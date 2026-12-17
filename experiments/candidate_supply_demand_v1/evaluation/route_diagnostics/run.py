"""Best/latest, frozen Actor interventions, matched observations +20 closed-loop scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.candidate_supply_demand_v1 import runtime, inference
from experiments.candidate_supply_demand_v1.evaluation import evaluate as protocol
from .layers import VARIANTS, intervened_actor, assert_same_weights

SEEDS = list(range(4100, 4120))
REFERENCE = runtime.OUTPUT / 'evaluations/best_latest_seeds4100_4199_20261029'
METRICS = protocol.METRICS
DIAGNOSTICS = ('top1_changed', 'kl_original_to_intervention', 'total_variation',
               'centered_logit_rmse', 'original_top1_probability', 'intervention_original_top1_probability')


def weight_hash(actor):
    digest = hashlib.sha256()
    for name, tensor in actor.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ProbePolicy:
    """Always execute ORIGINAL actions; compare interventions on identical observations."""
    def __init__(self, actors, seed, engine):
        self.actors, self.seed, self.engine, self.rows = actors, seed, engine, []
        self.first_layer_verified = False

    @torch.no_grad()
    def choose_with_context(self, observations, context):
        if not observations:
            return []
        tensor = lambda xs, dtype=torch.float32: torch.as_tensor(np.asarray(xs), dtype=dtype)
        states = tensor([o['low_self_state'] for o in observations])
        candidates = tensor([o['low_candidates'] for o in observations])
        masks = tensor([o['low_candidate_mask'] for o in observations], torch.bool)
        ctx = tensor(np.broadcast_to(context, (len(observations), 5)).copy())
        if not masks.any(-1).all():
            raise ValueError('No legal actions')
        if not self.first_layer_verified:
            stages = [actor.graph_encoder.stages(states) for actor in self.actors.values()]
            for stage in stages[1:]:
                for field in ('first_b', 'first_u', 'provider_ev', 'ev_ev', 'positions', 'current'):
                    if not torch.equal(getattr(stages[0], field), getattr(stage, field)):
                        raise ValueError('Intervention changed first layer/topology/raw features')
            self.first_layer_verified = True
        logits = {name: actor(states, candidates, ctx)[0] for name, actor in self.actors.items()}
        if any(not torch.isfinite(value[masks]).all() for value in logits.values()):
            raise ValueError('Nonfinite legal logits')
        choices = {name: value.masked_fill(~masks, torch.finfo(value.dtype).min).argmax(-1)
                   for name, value in logits.items()}
        logs = {name: value.double().masked_fill(~masks, -1e30).log_softmax(-1)
                for name, value in logits.items()}
        probs = {name: value.exp() for name, value in logs.items()}
        legal = masks.sum(-1)
        selected = choices['original'][:, None]
        for name in VARIANTS[1:]:
            kl = (probs['original'] * (logs['original'] - logs[name])).sum(-1).clamp_min(0)
            tv = .5 * (probs['original'] - probs[name]).abs().sum(-1)
            delta = logits[name].double() - logits['original'].double()
            mean = (delta * masks).sum(-1) / legal
            rmse = (((delta - mean[:, None]).square() * masks).sum(-1) / legal).sqrt()
            p = probs['original'].gather(-1, selected).squeeze(-1)
            q = probs[name].gather(-1, selected).squeeze(-1)
            for index, observation in enumerate(observations):
                original_choice, changed_choice = int(selected[index, 0]), int(choices[name][index])
                self.rows.append(dict(variant=name, scenario_seed=self.seed, step=self.engine.step,
                    mcs_node_index=int(observation['low_self_state'][0]), legal_actions=int(legal[index]),
                    original_candidate_id=int(observation['candidate_ids'][original_choice]),
                    intervention_candidate_id=int(observation['candidate_ids'][changed_choice]),
                    top1_changed=int(original_choice != changed_choice),
                    kl_original_to_intervention=float(kl[index]), total_variation=float(tv[index]),
                    centered_logit_rmse=float(rmse[index]), original_top1_probability=float(p[index]),
                    intervention_original_top1_probability=float(q[index])))
        return choices['original'].tolist()


def fixed_reference(kind):
    directory = REFERENCE / kind
    done = json.loads((directory / 'completed.json').read_text())
    if done['scenarios'] != 100:
        raise ValueError('Incomplete original reference')
    path = directory / 'scenarios.csv'
    rows = protocol.read_rows(path)
    if [int(row['scenario_seed']) for row in rows] != protocol.SEEDS:
        raise ValueError('Reference seed order mismatch')
    return dict(path=path, sha256=protocol.shared.sha(path),
                rows={int(row['scenario_seed']): row for row in rows})


def scene_summary(rows, kind, episode, variant):
    result = dict(checkpoint_kind=kind, checkpoint_episode=episode, variant=variant, scenarios=len(rows))
    for metric in METRICS:
        values = np.array([float(row[metric]) for row in rows])
        result[metric], result[metric + '_std'] = float(values.mean()), float(values.std())
    return result


def probe_summary(rows, kind, episode, variant, subset):
    selected = [r for r in rows if r['variant'] == variant
                and (subset == 'all' or r['legal_actions'] > 1)]
    if not selected:
        raise ValueError('Empty diagnostic decision subset')
    result = dict(checkpoint_kind=kind, checkpoint_episode=episode, variant=variant,
                  subset=subset, decisions=len(selected))
    for metric in DIAGNOSTICS:
        a = np.array([r[metric] for r in selected])
        result[metric + '_mean'], result[metric + '_p95'] = float(a.mean()), float(np.quantile(a, .95))
    return result


def run_checkpoint(context, output):
    kind, episode = context['kind'], context['episode']
    directory = output / kind
    directory.mkdir()
    policy, _ = inference.InferenceAgent.load(context['path'], 'cpu')
    actors = {variant: intervened_actor(policy.actor, variant) for variant in VARIANTS}
    original_hash = weight_hash(policy.actor)
    parity = protocol.parity(policy, context)
    print('PARITY ' + json.dumps(dict(kind=kind, **parity)), flush=True)
    reference = fixed_reference(kind)
    hashes = protocol.shared.inference_sources()
    for path in Path(__file__).parent.glob('*.py'):
        hashes[str(path.relative_to(runtime.ROOT))] = protocol.shared.sha(path)
    protocol.shared.write(directory / 'manifest.json', dict(
        started_at=protocol.now(), checkpoint=str(context['path']), checkpoint_sha256=context['sha256'],
        checkpoint_episode=episode, kind=kind, seeds=SEEDS, max_steps=200, device='cpu', greedy=True,
        frozen_weights_sha256=original_hash, all_interventions_same_parameters=True,
        training_source_sha256=context['saved']['source_sha256'], checkpoint_source_bridge=context['source_bridge'],
        diagnostic_source_sha256=hashes, dataset=context['saved']['dataset'],
        reference_csv=str(reference['path']), reference_csv_sha256=reference['sha256'],
        formal_reward_computation=False, critic_forward=False, auxiliary_loss=False,
        native_training_parity=parity, native_parity_only_reward_and_critic=True,
        interventions=dict(original='unchanged XOR',
            self_only='zero both layer2 neighbor-message tensors before W_B/W_U; preserve previous self channels',
            product_route='same weights; positive preserves B/U, negative switches B/U in Actor layer2 only'),
        same_observation_probe='on ORIGINAL-policy trajectories; no counterfactual simulator labels',
        closed_loop='each intervention has its own trajectory from identical initial physical world',
        decision_subsets='all + choice_only(legal_actions>1)', metrics=protocol.DEFINITIONS,
        caveat='Frozen-weight OOD intervention, not retraining ablation or proof XOR is superior'))
    all_rows, all_probe_rows = {name: [] for name in VARIANTS}, []
    started = time.perf_counter()
    for index, seed in enumerate(SEEDS):
        for variant in VARIANTS:
            engine = inference.InferenceEngine(seed, 200)
            identity = protocol.initial_world_hash(engine.world)
            if identity != reference['rows'][seed]['initial_world_sha256']:
                raise ValueError('Different physical scenario')
            if variant == 'original':
                acting = ProbePolicy(actors, seed, engine)
            else:
                acting = inference.InferenceAgent(actors[variant], 'cpu')
            movement = protocol.MovementCost()
            while True:
                done = engine.execute(engine.prepare(acting))
                movement.observe(engine.world)
                if done:
                    break
            if engine.step != 200:
                raise ValueError('Wrong horizon')
            row = dict(checkpoint_kind=kind, checkpoint_episode=episode, variant=variant,
                scenario_seed=seed, steps=200, initial_world_sha256=identity,
                **protocol.business_metrics(engine.world, movement))
            if variant == 'original':
                if not acting.first_layer_verified:
                    raise ValueError('First-layer equality never checked')
                for metric in METRICS:
                    if not np.isclose(float(reference['rows'][seed][metric]), row[metric], rtol=0, atol=1e-8):
                        raise ValueError('Original/reference mismatch: ' + metric)
                probe_rows = [dict(checkpoint_kind=kind, checkpoint_episode=episode, **r) for r in acting.rows]
                protocol.append_csv(directory / 'same_observation_decisions.csv', probe_rows)
                all_probe_rows.extend(acting.rows)
            all_rows[variant].append(row)
            protocol.append_csv(directory / 'scenarios.csv', [row])
        print('SCENE ' + json.dumps(dict(kind=kind, complete=index + 1, total=len(SEEDS), seed=seed,
            success={v: all_rows[v][-1]['charge_success_rate'] for v in VARIANTS},
            elapsed_seconds=time.perf_counter() - started)), flush=True)
    for actor in actors.values():
        assert_same_weights(policy.actor, actor)
        if weight_hash(actor) != original_hash:
            raise ValueError('Frozen weights changed')
    protocol.shared.verify(context['saved']['source_sha256'])
    protocol.shared.verify(hashes)
    for path, digest in ((context['path'], context['sha256']),
                         (reference['path'], reference['sha256']),
                         (Path(context['saved']['dataset']['path']), context['saved']['dataset']['sha256'])):
        if protocol.shared.sha(path) != digest:
            raise ValueError('Checkpoint/reference/dataset changed')
    summaries = [scene_summary(all_rows[v], kind, episode, v) for v in VARIANTS]
    probes = [probe_summary(all_probe_rows, kind, episode, v, subset)
              for v in VARIANTS[1:] for subset in ('all', 'choice_only')]
    protocol.append_csv(directory / 'business_summary.csv', summaries)
    protocol.append_csv(directory / 'decision_summary.csv', probes)
    boot = np.random.default_rng(12403).integers(len(SEEDS), size=(20000, len(SEEDS)))
    differences = []
    for variant in VARIANTS[1:]:
        for metric in METRICS:
            delta = np.array([a[metric] - b[metric]
                for a, b in zip(all_rows[variant], all_rows['original'])])
            low, high = np.quantile(delta[boot].mean(1), [.025, .975])
            differences.append(dict(checkpoint_kind=kind, checkpoint_episode=episode,
                contrast=variant + '-original', metric=metric, mean=float(delta.mean()),
                low=float(low), high=float(high)))
    protocol.append_csv(directory / 'paired_differences.csv', differences)
    protocol.shared.write(directory / 'completed.json', dict(completed_at=protocol.now(),
        scenarios_per_variant=len(SEEDS), first_layer_equal=True, original_matches_historical_metrics=True,
        weights_sources_checkpoints_dataset_references_unchanged=True))
    return summaries, probes, differences


def report(output, results):
    business, decisions, differences = (sum((r[i] for r in results), []) for i in range(3))
    protocol.append_csv(output / 'business_summary.csv', business)
    protocol.append_csv(output / 'decision_summary.csv', decisions)
    protocol.append_csv(output / 'paired_differences.csv', differences)
    lines = ['# Actor第二层冻结权重诊断', '',
        'Best800 / Latest1500；seed4100–4119，各200step，CPU argmax，原生4统计与完整5维上下文。',
        '每款比较原始XOR、第二层仅自身分支、临时乘法路由；所有权重完全相同，不训练、不写checkpoint。',
        '原始模型逐场景全部业务指标与已有100场景结果一致；第一层特征/拓扑完全一致。', '',
        '## 闭环业务表现', '',
        '| Checkpoint | 设置 | 成功率/% | 净收益/元 | 延迟/分钟 | MCS成功数 | FCS成功数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in business:
        lines.append(f'| {row["checkpoint_kind"]} {row["checkpoint_episode"]} | {row["variant"]} | '
            f'{row["charge_success_rate"] * 100:.4f} | {row["total_ev_charging_net_profit"]:.2f} | '
            f'{row["avg_ev_charging_delay_min"]:.4f} | {row["mcs_success_count"]:.2f} | {row["fcs_success_count"]:.2f} |')
    lines += ['', '## 相同观测上的决策变化', '',
        '只展示多于1个合法动作的决策；原始轨迹上同时比较，避免闭环轨迹分叉污染敏感度统计。', '',
        '| Checkpoint | 干预 | 决策数 | argmax改变/% | KL(P原始‖P干预)均值 | TV均值 | 中心化logit RMSE |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in decisions:
        if row['subset'] == 'choice_only':
            lines.append(f'| {row["checkpoint_kind"]} | {row["variant"]} | {row["decisions"]} | '
                f'{row["top1_changed_mean"] * 100:.4f} | {row["kl_original_to_intervention_mean"]:.6f} | '
                f'{row["total_variation_mean"]:.6f} | {row["centered_logit_rmse_mean"]:.6f} |')
    lines += ['', '## 解释边界', '',
        '- self_only保留上一层自身通道，其内部仍包含一跳信息；仅移除第二层新增邻居消息。',
        '- 第二层表示也是第一层供需读出的Query输入，干预会同步影响这些注意力权重，不是只影响最终MLP。',
        '- 改路由后下降只说明冻结策略依赖既有路由安排，不证明XOR优于重新训练的乘法模型。',
        '- 属于分布外干预；20场景仅作诊断，bootstrap区间只反映场景差异，不包含训练种子不确定性。',
        '- 不计算正式reward、Critic、辅助loss；原生入口一致性检查单独计算参考reward/Critic。',
        '- 不修改原训练代码/checkpoint，不操作其他进程。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    protocol.shared.write(output / 'completed.json', dict(completed_at=protocol.now(),
        checkpoints=['best', 'latest'], variants=list(VARIANTS), seeds=SEEDS, max_steps=200))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    contexts = [protocol.validate(kind) for kind in ('best', 'latest')]
    for context in contexts:
        fixed_reference(context['kind'])
    print('VALIDATED ' + json.dumps([dict(kind=c['kind'], episode=c['episode']) for c in contexts]), flush=True)
    if args.check_only:
        return
    tag = protocol.now().replace('-', '').replace(':', '').replace('+0800', '').replace('T', '_')
    output = (args.output or runtime.OUTPUT / ('evaluations/layer2_diagnostics_' + tag)).resolve()
    if not output.is_relative_to(runtime.OUTPUT / 'evaluations'):
        raise ValueError('Keep diagnostics inside original XOR evaluation results')
    output.mkdir(parents=True, exist_ok=False)
    protocol.shared.write(output / 'started.json', dict(started_at=protocol.now(), seeds=SEEDS,
        checkpoints={c['kind']: c['episode'] for c in contexts}, variants=list(VARIANTS),
        output=str(output), training=False, device='cpu', process_id=__import__('os').getpid()))
    print('OUTPUT ' + str(output), flush=True)
    report(output, [run_checkpoint(context, output) for context in contexts])
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

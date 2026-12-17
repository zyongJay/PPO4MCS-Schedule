"""Paper-style observation and makespan reward with masked TopK D3QN."""
import argparse
import csv
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
import gc
import json
import os
import random
import shutil
import sys
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.baselines.gat_d3qn_original import bootstrap
import numpy as np
import torch
from experiments.baselines.gat_d3qn_original.reward import RewardConfig
from experiments.local_outcome_v1.train import sha256, append_csv, append_jsonl
from experiments.baselines.gat_d3qn_original.agent import Agent
from experiments.baselines.gat_d3qn_original.replay import Replay
from experiments.baselines.gat_d3qn_original.rollout import collect
from experiments.baselines.gat_d3qn_original.learning import update
from experiments.baselines.gat_d3qn_original.observation import SCHEMA


@dataclass
class Config:
    episodes: int = 1500
    seed: int = 42
    max_steps: int = 200
    episodes_per_update: int = 8
    learning_rate: float = .001
    gamma: float = .99
    replay_capacity: int = 50000
    warmup: int = 1024
    batch_size: int = 128
    microbatch: int = 4
    gradient_steps: int = 64
    target_tau: float = .005
    target_interval: int = 1
    epsilon_start: float = 1.
    epsilon_end: float = .05
    epsilon_steps: int = 50000
    max_grad_norm: float = .5
    eval_every: int = 80
    eval_seed: int = 4000
    eval_count: int = 16
    checkpoint_every: int = 40
    torch_threads: int = 1
    reward: RewardConfig = field(default_factory=RewardConfig)


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def source_hashes():
    files = []
    for directory in (bootstrap.HERE, bootstrap.HERE.parent / 'gat_d3qn', bootstrap.DEMO, bootstrap.SHARED,
        bootstrap.HERE.parent / 'common', bootstrap.HERE.parent / 'nodeonly',
        bootstrap.ROOT / 'experiments/mean_gcn_ppo_only_local_outcome_v1'):
        files.extend(directory.glob('*.py'))
    files.append(bootstrap.HERE.parent / 'nodeonly/self_feature/evaluation/metrics.py')
    return {str(p.relative_to(bootstrap.ROOT)): sha256(p) for p in sorted(set(files))}


def validate(cfg):
    positive = ('episodes', 'max_steps', 'episodes_per_update', 'replay_capacity', 'warmup',
        'batch_size', 'microbatch', 'gradient_steps', 'target_interval', 'epsilon_steps',
        'eval_every', 'eval_count', 'checkpoint_every', 'torch_threads')
    if any(getattr(cfg, key) <= 0 for key in positive):
        raise ValueError('Nonpositive configuration')
    if cfg.max_steps > 200 or cfg.microbatch > cfg.batch_size or max(cfg.warmup, cfg.batch_size) > cfg.replay_capacity:
        raise ValueError('Invalid horizon, microbatch or replay capacity')
    if not (0 < cfg.gamma <= 1 and 0 < cfg.target_tau <= 1 and 0 <= cfg.epsilon_end <= cfg.epsilon_start <= 1):
        raise ValueError('Invalid discount, target update or exploration')
    if cfg.learning_rate <= 0 or cfg.max_grad_norm <= 0:
        raise ValueError('Invalid optimizer configuration')
    training = set(range(cfg.seed, cfg.seed + cfg.episodes))
    validation = set(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count))
    if training & validation or (training | validation) & set(range(4100, 4200)):
        raise ValueError('Training/validation/test scene leakage')


def save(agent, path, cfg, episode, index, selection, hashes, replay, *, resumable=False):
    metadata = dict(episode=episode, update_index=index, config=asdict(cfg), selection=dict(selection),
        source_sha256=hashes, saved_at=now(), torch_rng=torch.get_rng_state(),
        numpy_rng=np.random.get_state(), python_rng=random.getstate(),
        torch_cuda_rng=torch.cuda.get_rng_state_all() if agent.device.type == 'cuda' else None)
    temporary = path.with_suffix('.tmp.pt')
    agent.save(temporary, metadata, replay if resumable else None)
    os.replace(temporary, path)


def plot(history, output):
    import matplotlib.pyplot as plt
    import pandas as pd
    frame = pd.DataFrame(history)
    panels = [('td_loss', 'Double-DQN TD MSE'), ('epsilon', 'Exploration epsilon'),
        ('episode_makespan_reward', 'Scheduled makespan return / min'), ('charge_success_rate', 'EV success / resolved'),
        ('avg_ev_charging_delay_min', 'EV match wait / min'), ('total_ev_charging_net_profit', 'MCS + FCS net profit')]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    for ax, (key, label) in zip(axes.flat, panels):
        data = frame.drop_duplicates('update_index') if key in ('td_loss', 'epsilon') else frame
        ax.plot(data.episode, data[key], alpha=.25, linewidth=.7)
        ax.plot(data.episode, data[key].rolling(5 if key in ('td_loss', 'epsilon') else 40, min_periods=1).mean())
        ax.set(title=label, xlabel='Episode'); ax.grid(alpha=.2)
    fig.savefig(output, dpi=130); plt.close(fig)


def evaluate(agent, cfg, episode, output):
    rows = [collect(agent, cfg, episode, greedy=True, seed=seed)[0]
            for seed in range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)]
    append_csv(output / 'validation_scenarios.csv', rows)
    keys = ('charge_success_rate', 'total_ev_charging_net_profit', 'avg_ev_charging_delay_min', 'episode_makespan_reward', 'initial_makespan_min', 'final_makespan_min')
    result = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    result.update(episode=episode, scenarios=len(rows))
    append_csv(output / 'validation.csv', [result])
    print('VALIDATION ' + json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=bootstrap.HERE / 'results/formal')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--resume', type=Path)
    for key, value in asdict(Config()).items():
        if key != 'reward':
            parser.add_argument('--' + key.replace('_', '-'), type=type(value), default=value)
    args = parser.parse_args(argv)
    cfg = Config(**{key: getattr(args, key) for key in asdict(Config()) if key != 'reward'})
    validate(cfg)
    output = args.output_dir.resolve()
    if not output.is_relative_to((bootstrap.HERE / 'results').resolve()):
        raise ValueError('Keep GAT-D3QN results inside gat_d3qn_original/results')
    if args.resume and args.resume.resolve().parent != output / 'checkpoints':
        raise ValueError('Resume checkpoint must belong to this output directory')
    if not args.resume and output.exists() and any(output.iterdir()):
        raise ValueError('Refuse to overwrite an existing run')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(cfg.torch_threads)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    bootstrap.lo_bootstrap.simulator_cwd()
    hashes = source_hashes()
    if args.resume:
        agent, meta, replay = Agent.load(args.resume, args.device, training=True)
        if meta['source_sha256'] != hashes or any(meta['config'][key] != value
            for key, value in asdict(cfg).items() if key != 'episodes'):
            raise ValueError('Resume source/config changed')
        if cfg.episodes < meta['episode']:
            raise ValueError('Resume target is before checkpoint')
        first, index, selection = meta['episode'] + 1, meta['update_index'], meta['selection']
        torch.set_rng_state(meta['torch_rng']); np.random.set_state(meta['numpy_rng']); random.setstate(meta['python_rng'])
        if agent.device.type == 'cuda' and meta['torch_cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(meta['torch_cuda_rng'])
        with (output / 'training_log.csv').open() as stream:
            history = list(csv.DictReader(stream))
        if len(history) != first - 1:
            raise ValueError('Resume log/checkpoint mismatch')
        history = [{key: float(value) for key, value in row.items()} for row in history]
    else:
        agent = Agent(args.device, cfg.learning_rate, cfg.epsilon_start, cfg.epsilon_end, cfg.epsilon_steps)
        replay = Replay(cfg.replay_capacity, cfg.seed + 1901)
        first, index, selection, history = 1, 0, {}, []
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / 'checkpoints'; checkpoints.mkdir(exist_ok=True)
    if not args.resume:
        for relative in hashes:
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bootstrap.ROOT / relative, target)
    from config import TRACK_DATA_PATH
    dataset = Path(TRACK_DATA_PATH).resolve()
    configuration = dict(**asdict(cfg), device=args.device, model='gat_d3qn_original', experiment_version=Agent.VERSION,
        graph_features=SCHEMA, source_sha256=hashes, dataset=dict(path=str(dataset), sha256=sha256(dataset)),
        paper_doi='10.1109/TMC.2025.3628608', original_code=False,
        adaptation='paper-style four attributes + status; scheduled completion makespan delta; shared MCS Q with TopK10',
        paper_gat_hidden=[64, 64], paper_d3qn_hidden=[512, 256, 128, 128],
        auxiliary_objective='none', reconstruction_pretraining=False, td_loss='mean squared Double-DQN error',
        temporal_credit='makespan team reward owners; same Serve-boundary transitions and gamma^actual_delay as GAT-D3QN',
        terminal='Serve boundary or episode horizon: no bootstrap', replay_storage='raw features + packed physical edges, re-encode with online/target parameters',
        signed_routing=False, sign_labels_visible=False, four_neighbor_counts=False, graph_in_out_degrees=True,
        global_state_q_input=False, q_input_dim=735, context_q_input='remaining_time_only',
        q_parameters=sum(p.numel() for p in agent.online.parameters()),
        test_seeds=list(range(4100, 4200)),
        runtime=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(agent.device) if agent.device.type == 'cuda' else None))
    (output / 'config.json').write_text(json.dumps(configuration, indent=2) + '\n')
    if not args.resume:
        result = evaluate(agent, cfg, 0, output)
        selection = dict(max_success=result['charge_success_rate'], selected_success=result['charge_success_rate'],
            selected_profit=result['total_ev_charging_net_profit'], selected_episode=0)
        save(agent, checkpoints / 'initial_model.pt', cfg, 0, 0, selection, hashes, replay)
        save(agent, checkpoints / 'best_model.pt', cfg, 0, 0, selection, hashes, replay)
    print('START ' + json.dumps(dict(device=args.device, first_episode=first, target=cfg.episodes, auxiliary='none')), flush=True)
    pending, credits_pending, business_pending = [], [], []
    for episode in range(first, cfg.episodes + 1):
        row, trajectory, credits, business = collect(agent, cfg, episode)
        replay.extend(trajectory.rows)
        pending.append(row)
        credits_pending.extend(dict(episode=episode, **event) for event in credits)
        business_pending.extend(dict(episode=episode, **event) for event in business)
        if len(pending) < cfg.episodes_per_update and episode < cfg.episodes:
            continue
        index += 1
        metrics = update(agent, replay, cfg)
        metrics.update(update_index=index, total_gradient_steps=agent.gradient_steps)
        for record in pending:
            record.update(metrics)
        append_csv(output / 'training_log.csv', pending); history.extend(pending)
        append_jsonl(output / 'makespan_reward_events.jsonl', credits_pending)
        append_jsonl(output / 'scheduled_orders.jsonl', business_pending)
        append_csv(output / 'updates.csv', [dict(episode=episode, **metrics)])
        plot(history, output / 'convergence_curves.png')
        if episode % cfg.eval_every == 0 or episode == cfg.episodes:
            result = evaluate(agent, cfg, episode, output)
            maximum = max(selection['max_success'], result['charge_success_rate'])
            if result['charge_success_rate'] >= maximum - .001 and (
                selection['selected_success'] < maximum - .001 or result['total_ev_charging_net_profit'] > selection['selected_profit']):
                selection.update(max_success=maximum, selected_success=result['charge_success_rate'],
                    selected_profit=result['total_ev_charging_net_profit'], selected_episode=episode)
                save(agent, checkpoints / 'best_model.pt', cfg, episode, index, selection, hashes, replay)
            selection['max_success'] = maximum
        save(agent, checkpoints / 'latest_model.pt', cfg, episode, index, selection, hashes, replay, resumable=True)
        if episode % cfg.checkpoint_every == 0 or episode == cfg.episodes:
            save(agent, checkpoints / f'model_episode_{episode}.pt', cfg, episode, index, selection, hashes, replay)
        print('UPDATE ' + json.dumps(dict(episode=episode, **metrics)), flush=True)
        pending, credits_pending, business_pending = [], [], []
        gc.collect()
    (output / 'completed.json').write_text(json.dumps(dict(episode=cfg.episodes, updates=index,
        gradient_steps=agent.gradient_steps, selection=selection, completed_at=now()), indent=2) + '\n')
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

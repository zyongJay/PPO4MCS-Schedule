"""Raw-node MCS/EV/FCS mean-field Q learning with the exact local-outcome ledger."""
import argparse
import csv
from dataclasses import dataclass, asdict, field
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
import sys
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.baselines.sa_madrl_m import bootstrap
import numpy as np
import torch
from experiments.baselines.common.evaluation import sha256, append_csv, write_json
from experiments.baselines.sa_madrl_m.agent import Agent
from experiments.baselines.sa_madrl_m.features import SCHEMA, INPUT_DIM
from lo_reward import RewardConfig
from experiments.baselines.sa_madrl_m.rollout import collect


@dataclass
class Config:
    episodes: int = 1500
    seed: int = 42
    max_steps: int = 200
    learning_rate: float = .005
    gamma: float = .99
    epsilon: float = .1
    target_interval: int = 10
    distance_floor_km: float = .001
    max_grad_norm: float = 0.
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
    for directory in (bootstrap.HERE, bootstrap.DEMO, bootstrap.SHARED, bootstrap.HERE.parent / 'common',
                      bootstrap.HERE.parent / 'nodeonly', bootstrap.ROOT / 'experiments/mean_gcn_ppo_only_local_outcome_v1'):
        files.extend(directory.glob('*.py'))
    files.append(bootstrap.HERE.parent / 'nodeonly/self_feature/evaluation/metrics.py')
    return {str(p.relative_to(bootstrap.ROOT)): sha256(p) for p in sorted(set(files))}


def validate(cfg):
    positive = ('episodes', 'max_steps', 'target_interval', 'eval_every', 'eval_count',
                'checkpoint_every', 'torch_threads')
    if any(getattr(cfg, key) <= 0 for key in positive) or cfg.max_steps > 200:
        raise ValueError('Invalid episode/horizon/interval configuration')
    if not (0 < cfg.gamma <= 1 and 0 <= cfg.epsilon <= 1 and cfg.learning_rate > 0
            and cfg.distance_floor_km > 0 and cfg.max_grad_norm >= 0):
        raise ValueError('Invalid paper/optimizer parameters')
    if not all(np.isfinite(value) for key, value in asdict(cfg).items() if key != 'reward'):
        raise ValueError('Nonfinite configuration')
    training = set(range(cfg.seed, cfg.seed + cfg.episodes))
    validation = set(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count))
    if training & validation or (training | validation) & set(range(4100, 4200)):
        raise ValueError('Training/validation/test scene leakage')


def save(agent, path, cfg, episode, selection, hashes):
    metadata = dict(episode=episode, config=asdict(cfg), selection=dict(selection),
        source_sha256=hashes, saved_at=now(), torch_rng=torch.get_rng_state(),
        numpy_rng=np.random.get_state(), python_rng=random.getstate(),
        torch_cuda_rng=torch.cuda.get_rng_state_all() if agent.device.type == 'cuda' else None)
    temporary = path.with_suffix('.tmp.pt')
    agent.save(temporary, metadata)
    os.replace(temporary, path)


def plot(history, output):
    import matplotlib.pyplot as plt
    import pandas as pd
    frame = pd.DataFrame(history)
    panels = [('td_loss', 'Settled Q TD MSE'), ('episode_local_reward', 'Local outcome reward'),
              ('charge_success_rate', 'EV success / resolved'),
              ('total_ev_charging_net_profit', 'MCS + FCS net profit'),
              ('avg_ev_charging_delay_min', 'EV matching wait / min'), ('mcs_cost', 'MCS travel cost')]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot(frame.episode, frame[key], alpha=.3, linewidth=.7)
        ax.plot(frame.episode, frame[key].rolling(40, min_periods=1).mean())
        ax.set(title=title, xlabel='Episode'); ax.grid(alpha=.2)
    fig.savefig(output, dpi=130); plt.close(fig)


def evaluate(agent, cfg, episode, output):
    clocks = (agent.environment_steps, agent.gradient_steps, agent.target_copies)
    rows = [collect(agent, cfg, episode, greedy=True, seed=seed)
            for seed in range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)]
    if clocks != (agent.environment_steps, agent.gradient_steps, agent.target_copies) or any(r['reward_calls'] for r in rows):
        raise RuntimeError('Validation advanced training or computed reward')
    append_csv(output / 'validation_scenarios.csv', rows)
    keys = ('charge_success_rate', 'total_ev_charging_net_profit', 'avg_ev_charging_delay_min')
    result = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    result.update(episode=episode, scenarios=len(rows))
    append_csv(output / 'validation.csv', [result])
    print('VALIDATION ' + json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=bootstrap.HERE / 'results/formal')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--resume', type=Path)
    for key, value in asdict(Config()).items():
        if key == 'reward':
            continue
        parser.add_argument('--' + key.replace('_', '-'), type=type(value), default=value)
    args = parser.parse_args(argv)
    cfg = Config(**{key: getattr(args, key) for key in asdict(Config()) if key != 'reward'})
    validate(cfg)
    output = args.output_dir.resolve()
    if not output.is_relative_to((bootstrap.HERE / 'results').resolve()):
        parser.error('Keep SA-MADRL-M results inside sa_madrl_m/results')
    if args.resume and args.resume.resolve().parent != output / 'checkpoints':
        parser.error('Resume checkpoint must belong to this run')
    if not args.resume and output.exists() and any(output.iterdir()):
        parser.error('Refuse to overwrite an existing run')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(cfg.torch_threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    bootstrap.lo_bootstrap.simulator_cwd()
    hashes = source_hashes()
    if args.resume:
        agent, meta = Agent.restore(args.resume, args.device)
        if meta['source_sha256'] != hashes or any(meta['config'][key] != value
            for key, value in asdict(cfg).items() if key != 'episodes'):
            raise ValueError('Resume source/config changed')
        first, selection = meta['episode'] + 1, meta['selection']
        if cfg.episodes < meta['episode']:
            raise ValueError('Resume target precedes checkpoint')
        with (output / 'training_log.csv').open() as stream:
            history = list(csv.DictReader(stream))
        if len(history) != first - 1:
            raise ValueError('Resume log/checkpoint mismatch')
        history = [{key: value if key == 'initial_world_sha256' else float(value)
                    for key, value in row.items()} for row in history]
        torch.set_rng_state(meta['torch_rng']); np.random.set_state(meta['numpy_rng']); random.setstate(meta['python_rng'])
        if agent.device.type == 'cuda' and meta['torch_cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(meta['torch_cuda_rng'])
    else:
        agent = Agent(args.device, cfg.learning_rate, cfg.epsilon)
        first, history, selection = 1, [], {}
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / 'checkpoints'; checkpoints.mkdir(exist_ok=True)
    if not args.resume:
        for relative in hashes:
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bootstrap.ROOT / relative, target)
    from config import TRACK_DATA_PATH
    dataset = Path(TRACK_DATA_PATH).resolve()
    configuration = dict(**asdict(cfg), device=args.device, model='SA-MADRL-M',
        experiment_version=Agent.VERSION, features=SCHEMA, source_sha256=hashes,
        dataset=dict(path=str(dataset), sha256=sha256(dataset)),
        paper_doi='10.1109/TMC.2024.3373410', original_code=False,
        reward_name='local_outcome_v1', local_outcome_reward=True, auxiliary_objective='none',
        q_layers=[INPUT_DIM, 20, 20, 1], activation='ReLU', optimizer='Adam',
        td='settle full episode first; chronological physical slots, shared MCS MSE, no cross-episode replay, target-network max',
        gamma_note='gamma=.99 matches current local-outcome time preference; original paper uses .9',
        intentions='last valid idle Serve coordinate; invalidated on service/recharge; current-position fallback; simultaneous publication',
        intention_lifecycle_version=2,
        reward_timing='shared full Ledger, original decision owners, gamma**event_delay after episode settlement',
        terminal='next decision of same MCS within same Serve option, gamma**actual_interval; terminal at Serve boundary/horizon',
        physical_adaptation='shared global matcher/FCS/FixedHigh; original bilateral handshakes/grid-offline recharge omitted',
        fcs_mean_field=True, graph_construction=False, original_reward=False,
        learning_clock='only settled training slots advance hard-target clock, including empty slots',
        q_parameters=sum(p.numel() for p in agent.online.parameters()),
        test_seeds=list(range(4100, 4200)),
        runtime=dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(agent.device) if agent.device.type == 'cuda' else None))
    write_json(output / 'config.json', configuration)
    if not args.resume:
        result = evaluate(agent, cfg, 0, output)
        selection = dict(max_success=result['charge_success_rate'], selected_success=result['charge_success_rate'],
            selected_profit=result['total_ev_charging_net_profit'], selected_episode=0)
        save(agent, checkpoints / 'initial_model.pt', cfg, 0, selection, hashes)
        save(agent, checkpoints / 'best_model.pt', cfg, 0, selection, hashes)
    print('START ' + json.dumps(dict(device=args.device, first_episode=first, target=cfg.episodes,
        reward='local_outcome_v1', q_parameters=configuration['q_parameters'])), flush=True)
    for episode in range(first, cfg.episodes + 1):
        row, trajectory, engine = collect(agent, cfg, episode, details=True)
        with (output / 'credit_events.jsonl').open('a') as stream:
            for event in engine.ledger.rows:
                stream.write(json.dumps(dict(episode=episode, **event)) + '\n')
        with (output / 'business_events.jsonl').open('a') as stream:
            for event in engine.business_events:
                stream.write(json.dumps(dict(episode=episode, **event)) + '\n')
        append_csv(output / 'training_log.csv', [row]); history.append(row)
        if episode % 8 == 0 or episode == cfg.episodes:
            plot(history, output / 'convergence_curves.png')
        if episode % cfg.eval_every == 0 or episode == cfg.episodes:
            result = evaluate(agent, cfg, episode, output)
            maximum = max(selection['max_success'], result['charge_success_rate'])
            if result['charge_success_rate'] >= maximum - .001 and (
                selection['selected_success'] < maximum - .001 or result['total_ev_charging_net_profit'] > selection['selected_profit']):
                selection.update(selected_success=result['charge_success_rate'],
                    selected_profit=result['total_ev_charging_net_profit'], selected_episode=episode)
                selection['max_success'] = maximum
                save(agent, checkpoints / 'best_model.pt', cfg, episode, selection, hashes)
            selection['max_success'] = maximum
        save(agent, checkpoints / 'latest_model.pt', cfg, episode, selection, hashes)
        if episode % cfg.checkpoint_every == 0 or episode == cfg.episodes:
            save(agent, checkpoints / f'model_episode_{episode}.pt', cfg, episode, selection, hashes)
        print('EPISODE ' + json.dumps(row), flush=True)
    if source_hashes() != hashes or sha256(dataset) != configuration['dataset']['sha256']:
        raise RuntimeError('Source/dataset changed during training')
    write_json(output / 'completed.json', dict(episode=cfg.episodes,
        gradient_steps=agent.gradient_steps, environment_steps=agent.environment_steps,
        target_copies=agent.target_copies, selection=selection, completed_at=now()))
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

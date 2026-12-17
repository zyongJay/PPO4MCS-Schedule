"""Fresh independent local-outcome training entry for XORSGCN and GCN."""
import argparse
from dataclasses import dataclass, asdict, field
from datetime import datetime
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import numpy as np
import torch
import lo_bootstrap
from lo_model import Agent
from lo_reward import RewardConfig
from lo_rollout import Buffer, collect
from lo_ppo import update
from lo_auxiliary import OBJECTIVES, UTILITY_OBJECTIVE, UTILITY_CONTRACT, validate


@dataclass
class Config:
    model: str = 'xorsgcn'
    episodes: int = 3500
    seed: int = 42
    max_steps: int = 200
    episodes_per_update: int = 8
    epochs: int = 5
    minibatch: int = 512
    microbatch: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 5e-4
    gamma: float = .99
    gae_lambda: float = .95
    success_gamma: float = .99
    success_coef: float = .1
    auxiliary_objective: str = UTILITY_OBJECTIVE
    utility_scale: float = 1.
    utility_huber_delta: float = 1.
    clip: float = .2
    entropy_coef: float = .01
    max_grad_norm: float = .5
    eval_every: int = 80
    eval_seed: int = 4000
    eval_count: int = 16
    checkpoint_every: int = 40
    torch_threads: int = 1
    reward: RewardConfig = field(default_factory=RewardConfig)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes():
    files = list(lo_bootstrap.HERE.glob('*.py')) + list(lo_bootstrap.DEMO.glob('*.py'))
    return {str(p.relative_to(lo_bootstrap.ROOT)): sha256(p) for p in sorted(files)}


def append_csv(path, rows):
    if not rows:
        return
    fields = list(rows[0]); exists = path.exists()
    if exists:
        with path.open(newline='') as f:
            if next(csv.reader(f)) != fields:
                raise ValueError('CSV schema changed')
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def append_jsonl(path, rows):
    if rows:
        with path.open('a') as f:
            for row in rows:
                f.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')


def plot(history, path):
    import matplotlib.pyplot as plt
    import pandas as pd
    data = pd.DataFrame(history)
    panels = [('actor_total_loss', 'Actor loss'), ('critic_loss', 'Local Critic loss (half MSE)'),
        ('local_return_per_mcs', 'Local Outcome return / MCS'), ('charge_success_rate', 'EV success / resolved'),
        ('avg_ev_charging_delay_min', 'EV wait delay (min)'), ('total_ev_charging_net_profit', 'MCS + FCS operating net profit')]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, panels):
        frame = data.drop_duplicates('update_index') if key.endswith('loss') else data
        ax.plot(frame.episode, frame[key], alpha=.25, lw=.7)
        ax.plot(frame.episode, frame[key].rolling(5 if key.endswith('loss') else 40, min_periods=1).mean(), lw=1.5)
        ax.set(title=title, xlabel='Episode'); ax.grid(alpha=.2)
    fig.savefig(path, dpi=130); plt.close(fig)


def save(agent, path, cfg, episode, index, selection, hashes):
    metadata = dict(episode=episode, update_index=index, config=asdict(cfg), selection=dict(selection),
        source_sha256=hashes, saved_at=datetime.now().astimezone().isoformat(),
        torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate())
    temporary = path.with_suffix('.tmp.pt')
    agent.save(temporary, metadata); os.replace(temporary, path)


def evaluate(agent, cfg, episode, output):
    rows = [collect(agent, cfg, episode, greedy=True, seed=seed)[0]
            for seed in range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)]
    append_csv(output / 'validation_scenarios.csv', rows)
    fields = ('local_return_per_mcs', 'charge_success_rate', 'total_ev_charging_net_profit',
              'avg_ev_charging_delay_min', 'mcs_success_events', 'fcs_success_events', 'indirect_fcs_credit_events')
    result = {key: float(np.mean([r[key] for r in rows])) for key in fields}
    result.update(episode=episode, scenario_count=len(rows))
    append_csv(output / 'validation.csv', [result])
    print('VALIDATION ' + json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--resume', type=Path)
    defaults = Config()
    for key, value in asdict(defaults).items():
        if key != 'reward':
            choices = ('xorsgcn', 'gcn') if key == 'model' else OBJECTIVES if key == 'auxiliary_objective' else None
            parser.add_argument('--' + key.replace('_', '-'), default=value, type=type(value), choices=choices)
    args = parser.parse_args(argv)
    cfg = Config(**{k: getattr(args, k) for k in asdict(defaults) if k != 'reward'})
    if any(getattr(cfg, k) <= 0 for k in ('episodes', 'max_steps', 'episodes_per_update', 'epochs',
        'minibatch', 'microbatch', 'eval_every', 'eval_count', 'checkpoint_every', 'torch_threads')):
        raise ValueError('Nonpositive config')
    if cfg.max_steps > 200 or cfg.microbatch > cfg.minibatch:
        raise ValueError('Invalid horizon/microbatch')
    if not 0 < cfg.gamma <= 1 or not 0 < cfg.success_gamma <= 1 or not 0 <= cfg.gae_lambda <= 1 or cfg.success_coef < 0:
        raise ValueError('Invalid discount/auxiliary config')
    validate(cfg)
    if set(range(cfg.seed, cfg.seed + cfg.episodes)).intersection(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count)):
        raise ValueError('Train/validation overlap')
    output = args.output_dir.resolve(); resume = args.resume.resolve() if args.resume else None
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError('Refuse to overwrite an existing experiment')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
    lo_bootstrap.simulator_cwd()
    hashes = source_hashes()
    if resume:
        agent, meta = Agent.load(resume, args.device, optimizers=True)
        if meta['source_sha256'] != hashes:
            raise ValueError('Source changed; preserve run and start a new revision')
        if any(meta['config'][k] != v for k, v in asdict(cfg).items() if k != 'episodes'):
            raise ValueError('Resume config changed')
        first, index, selection = meta['episode'] + 1, meta['update_index'], meta['selection']
        torch.set_rng_state(meta['torch_rng']); np.random.set_state(meta['numpy_rng']); random.setstate(meta['python_rng'])
    else:
        agent = Agent(cfg.model, args.device, cfg.actor_lr, cfg.critic_lr)
        first, index, selection = 1, 0, {}
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / 'checkpoints'; checkpoints.mkdir(exist_ok=True)
    if not resume:
        for relative in hashes:
            target = output / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lo_bootstrap.ROOT / relative, target)
    config = dict(**asdict(cfg), device=args.device, experiment_version=Agent.VERSION, source_sha256=hashes,
        graph_input=32, graph_output=64, graph_task=32, actor_context='remaining_time_only',
        critic_heads=1, global_reward=False, auxiliary_schedule='constant', allow_tf32=False,
        auxiliary_contract=UTILITY_CONTRACT if cfg.auxiliary_objective == UTILITY_OBJECTIVE else
            dict(version=cfg.auxiliary_objective, target='legacy discounted positive service credit', loss='Brier'),
        reward_contract='.75*(service-1.5*failure+.15*(signed_order_margin_delta-operating_cost)/40)+.25*wait+safety',
        profit_contract='unchanged operating KPI, FCS EV only; no internal recharge sales',
        actor_parameters=sum(p.numel() for p in agent.actor.parameters()),
        critic_parameters=sum(p.numel() for p in agent.critic.parameters()),
        runtime=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                     cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(agent.device) if agent.device.type == 'cuda' else None))
    from config import TRACK_DATA_PATH
    dataset = Path(TRACK_DATA_PATH).resolve()
    config['dataset'] = dict(path=str(dataset), sha256=sha256(dataset))
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    history = []
    if resume:
        import pandas as pd
        history = pd.read_csv(output / 'training_log.csv').to_dict('records')
        if len(history) != first - 1:
            raise ValueError('Resume CSV/checkpoint mismatch')
    print('START ' + json.dumps(dict(model=cfg.model, device=args.device, first_episode=first, target=cfg.episodes)), flush=True)
    if not resume:
        result = evaluate(agent, cfg, 0, output)
        selection = dict(max_success=result['charge_success_rate'], selected_success=result['charge_success_rate'],
            selected_profit=result['total_ev_charging_net_profit'], selected_episode=0)
        save(agent, checkpoints / 'initial_model.pt', cfg, 0, 0, selection, hashes)
        save(agent, checkpoints / 'best_model.pt', cfg, 0, 0, selection, hashes)
    buffer, pending, credits_pending, business_pending = Buffer(), [], [], []
    for episode in range(first, cfg.episodes + 1):
        row, buffer, credits, business = collect(agent, cfg, episode, buffer)
        pending.append(row)
        credits_pending.extend(dict(episode=episode, **event) for event in credits)
        business_pending.extend(dict(episode=episode, **event) for event in business)
        if len(pending) < cfg.episodes_per_update and episode < cfg.episodes:
            continue
        index += 1
        metrics = update(agent, buffer, cfg, index); metrics.update(update_index=index)
        for record in pending:
            record.update(metrics)
        append_csv(output / 'training_log.csv', pending); history.extend(pending)
        append_jsonl(output / 'credit_events.jsonl', credits_pending)
        append_jsonl(output / 'business_events.jsonl', business_pending)
        summary = {key: float(np.mean([r[key] for r in pending])) for key in row}
        summary.update(metrics, episode=episode)
        append_csv(output / 'updates.csv', [summary]); plot(history, output / 'convergence_curves.png')
        if episode % cfg.eval_every == 0 or episode == cfg.episodes:
            result = evaluate(agent, cfg, episode, output)
            maximum = max(selection['max_success'], result['charge_success_rate'])
            if result['charge_success_rate'] >= maximum - .001 and (
                selection['selected_success'] < maximum - .001 or result['total_ev_charging_net_profit'] > selection['selected_profit']):
                selection.update(max_success=maximum, selected_success=result['charge_success_rate'],
                    selected_profit=result['total_ev_charging_net_profit'], selected_episode=episode)
                save(agent, checkpoints / 'best_model.pt', cfg, episode, index, selection, hashes)
            selection['max_success'] = maximum
        save(agent, checkpoints / 'latest_model.pt', cfg, episode, index, selection, hashes)
        if episode % cfg.checkpoint_every == 0 or episode == cfg.episodes:
            save(agent, checkpoints / f'model_episode_{episode}.pt', cfg, episode, index, selection, hashes)
        print('UPDATE ' + json.dumps(dict(episode=episode, update=index, reward=summary['local_return_per_mcs'],
            success=summary['charge_success_rate'], profit=summary['total_ev_charging_net_profit'],
            fcs_credit_events=summary['indirect_fcs_credit_events'], critic_mse=metrics['critic_postupdate_mse'],
            replay_error=metrics['preupdate_logprob_max_abs_error'], gpu_reserved_mib=metrics['cuda_peak_reserved_mib'])), flush=True)
        buffer, pending, credits_pending, business_pending = Buffer(), [], [], []
        gc.collect()
    (output / 'completed.json').write_text(json.dumps(dict(episode=cfg.episodes, updates=index,
        selection=selection, completed_at=datetime.now().astimezone().isoformat()), indent=2))
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()

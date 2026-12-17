"""Replay-based masked Double-DQN with soft targets and clipped gradients."""
import time
from . import bootstrap
import numpy as np
import torch
from .replay import batch


def double_bootstrap(online_q, target_q, masks):
    if not masks.any(-1).all():
        raise ValueError('Nonterminal state has no legal action')
    choices = online_q.masked_fill(~masks, -torch.inf).argmax(-1)
    return target_q.gather(1, choices[:, None]).squeeze(1)


def update(agent, replay, cfg):
    if len(replay) < max(cfg.warmup, cfg.batch_size):
        return dict(td_loss=0., gradient_norm=0., learner_steps=0, replay_size=len(replay),
                    epsilon=agent.epsilon, q_mean=0., target_mean=0., learning_seconds=0.)
    started = time.perf_counter()
    agent.online.train(); agent.target.eval()
    losses, norms, q_means, target_means = [], [], [], []
    for _ in range(cfg.gradient_steps):
        sample = replay.sample(cfg.batch_size)
        agent.optimizer.zero_grad(set_to_none=True)
        total_loss = total_q = total_target = 0.
        for start in range(0, len(sample), cfg.microbatch):
            rows = sample[start:start + cfg.microbatch]
            features, masks = batch([row['observation'] for row in rows], agent.device)
            actions = torch.as_tensor([row['action'] for row in rows], device=agent.device)
            if not masks.gather(1, actions[:, None]).all():
                raise ValueError('Replay contains an illegal action')
            predictions = agent.online(features, masks).gather(1, actions[:, None]).squeeze(1)
            targets = torch.as_tensor([row['reward'] for row in rows],
                                      device=agent.device, dtype=torch.float32)
            live = [i for i, row in enumerate(rows) if not row['terminal']]
            with torch.no_grad():
                if live:
                    nf, nm = batch([rows[i]['next_observation'] for i in live], agent.device)
                    value = double_bootstrap(agent.online(nf, nm), agent.target(nf, nm), nm)
                    discount = torch.as_tensor([rows[i]['discount'] for i in live], device=agent.device)
                    targets[live] += discount * value
            loss = (predictions - targets).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite TD loss')
            scale = len(rows) / len(sample)
            (loss * scale).backward()
            total_loss += float(loss.detach()) * scale
            total_q += float(predictions.detach().mean()) * scale
            total_target += float(targets.detach().mean()) * scale
        norm = torch.nn.utils.clip_grad_norm_(agent.online.parameters(), cfg.max_grad_norm)
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite TD gradient')
        agent.optimizer.step(); agent.gradient_steps += 1
        with torch.no_grad():
            for target, online in zip(agent.target.parameters(), agent.online.parameters()):
                target.lerp_(online, cfg.target_tau)
        agent.target_updates += 1
        losses.append(total_loss); norms.append(float(norm))
        q_means.append(total_q); target_means.append(total_target)
    return dict(td_loss=float(np.mean(losses)), gradient_norm=float(np.mean(norms)),
        learner_steps=len(losses), replay_size=len(replay), epsilon=agent.epsilon,
        q_mean=float(np.mean(q_means)), target_mean=float(np.mean(target_means)),
        learning_seconds=time.perf_counter() - started)

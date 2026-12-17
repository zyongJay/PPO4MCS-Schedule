"""Only masked Double-DQN TD MSE; gradient reaches GAT, never target network."""
import time
import numpy as np
import torch
from .replay import batch


def double_bootstrap(online_q, target_q, masks):
    if not masks.any(-1).all():
        raise ValueError('Nonterminal next state has no legal action')
    choices = online_q.masked_fill(~masks, -torch.inf).argmax(-1)
    return target_q.gather(1, choices[:, None]).squeeze(1)


def update(agent, replay, cfg):
    if len(replay) < max(cfg.warmup, cfg.batch_size):
        return dict(td_loss=0., gradient_norm=0., learner_steps=0, replay_size=len(replay),
                    epsilon=agent.epsilon, auxiliary_loss=0., learning_seconds=0.)
    started = time.perf_counter()
    agent.online.train(); agent.target.eval()
    losses, norms = [], []
    for _ in range(cfg.gradient_steps):
        sample = replay.sample(cfg.batch_size)
        agent.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        for start in range(0, len(sample), cfg.microbatch):
            rows = sample[start:start + cfg.microbatch]
            observation = batch([r['observation'] for r in rows], agent.device)
            action = torch.as_tensor([r['action'] for r in rows], device=agent.device)
            if not observation[2].gather(1, action[:, None]).all():
                raise ValueError('Replay contains an illegal executed action')
            predictions = agent.online(*observation).gather(1, action[:, None]).squeeze(1)
            targets = torch.as_tensor([r['reward'] for r in rows], device=agent.device, dtype=torch.float32)
            nonterminal = [i for i, row in enumerate(rows) if not row['terminal']]
            with torch.no_grad():
                if nonterminal:
                    following = batch([rows[i]['next_observation'] for i in nonterminal], agent.device)
                    value = double_bootstrap(agent.online(*following), agent.target(*following), following[2])
                    discount = torch.as_tensor([rows[i]['discount'] for i in nonterminal], device=agent.device)
                    targets[nonterminal] += discount * value
            loss = (predictions - targets).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite TD loss')
            (loss * len(rows) / len(sample)).backward()
            total_loss += loss.item() * len(rows) / len(sample)
        norm = torch.nn.utils.clip_grad_norm_(agent.online.parameters(), cfg.max_grad_norm)
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite D3QN gradient')
        agent.optimizer.step(); agent.gradient_steps += 1
        if agent.gradient_steps % cfg.target_interval == 0:
            with torch.no_grad():
                for target, online in zip(agent.target.parameters(), agent.online.parameters()):
                    target.lerp_(online, cfg.target_tau)
        losses.append(total_loss); norms.append(float(norm))
    return dict(td_loss=float(np.mean(losses)), gradient_norm=float(np.mean(norms)),
                learner_steps=len(losses), replay_size=len(replay), epsilon=agent.epsilon,
                auxiliary_loss=0., learning_seconds=time.perf_counter() - started)

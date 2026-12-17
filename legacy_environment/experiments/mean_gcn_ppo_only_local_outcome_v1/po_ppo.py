"""PPO-clip + entropy and an independent value loss; no auxiliary path."""
import time
import numpy as np
import torch


def require_ppo_only(cfg):
    if cfg.auxiliary_objective != 'none' or cfg.success_coef != 0:
        raise ValueError('This experiment requires auxiliary_objective=none and success_coef=0')


def explained_variance(target, prediction):
    variance = np.var(target)
    return float(1 - np.var(target - prediction) / variance) if variance > 1e-12 else 0.


@torch.no_grad()
def diagnose(agent, buffer, chunk):
    predictions, targets, mc = [], [], []
    replay = 0.
    for start in range(0, len(buffer), chunk):
        b = buffer.batch(range(start, min(start + chunk, len(buffer))), agent.device)
        logits, _ = agent.actor(b['states'], b['candidates'], b['context'])
        logs = agent.distribution(logits, b['mask']).log_prob(b['action'])
        replay = max(replay, (logs - b['old_log_prob']).abs().max().item())
        values = agent.critic(b['states'], b['candidates'], b['mask'], b['global_state'], b['context'])
        predictions.extend(values.cpu().tolist()); targets.extend(b['return_target'].cpu().tolist())
        mc.extend(b['mc_return'].cpu().tolist())
    p, t, m = np.asarray(predictions), np.asarray(targets), np.asarray(mc)
    return dict(replay_error=replay, mse=float(np.mean((p - t) ** 2)),
        explained_variance=explained_variance(t, p), mc_explained_variance=explained_variance(m, p),
        target_std=float(t.std()))


def update(agent, buffer, cfg, update_index):
    require_ppo_only(cfg)
    if not len(buffer):
        raise RuntimeError('Empty rollout')
    agent.actor.train(); agent.critic.train()
    before = diagnose(agent, buffer, cfg.microbatch)
    if before['replay_error'] > 2e-5:
        raise RuntimeError('Rollout/PPO inconsistency: ' + str(before))
    advantages = np.asarray([r['advantage'] for r in buffer.rows], np.float32)
    advantages = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8)
    for row, advantage in zip(buffer.rows, advantages):
        row['advantage'] = float(advantage)
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, update_index, 1801]))
    totals = {k: 0. for k in ('actor_loss', 'actor_total_loss', 'critic_loss', 'entropy', 'approx_kl', 'clip_fraction')}
    actor_norms, critic_norms = [], []
    seen = 0
    started = time.perf_counter()
    if agent.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(agent.device)
    for _ in range(cfg.epochs):
        permutation = rng.permutation(len(buffer))
        for start in range(0, len(buffer), cfg.minibatch):
            indices = permutation[start:start + cfg.minibatch]
            agent.actor_optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(indices), cfg.microbatch):
                b = buffer.batch(indices[offset:offset + cfg.microbatch], agent.device)
                logits, _ = agent.actor(b['states'], b['candidates'], b['context'])
                distribution = agent.distribution(logits, b['mask'])
                delta = distribution.log_prob(b['action']) - b['old_log_prob']
                ratio = delta.exp()
                policy = -torch.minimum(ratio * b['advantage'], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b['advantage']).mean()
                entropy = distribution.entropy().mean()
                n = len(b['action'])
                loss = n / len(indices) * (policy - cfg.entropy_coef * entropy)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite actor loss')
                loss.backward()
                seen += n
                totals['actor_loss'] += policy.item() * n
                totals['actor_total_loss'] += loss.item() * len(indices)
                totals['entropy'] += entropy.item() * n
                totals['approx_kl'] += ((ratio - 1) - delta).mean().item() * n
                totals['clip_fraction'] += ((ratio - 1).abs() > cfg.clip).float().mean().item() * n
            norm = torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg.max_grad_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite actor gradient')
            actor_norms.append(norm.item()); agent.actor_optimizer.step()
            agent.critic_optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(indices), cfg.microbatch):
                b = buffer.batch(indices[offset:offset + cfg.microbatch], agent.device)
                values = agent.critic(b['states'], b['candidates'], b['mask'], b['global_state'], b['context'])
                loss = .5 * (values - b['return_target']).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite critic loss')
                (loss * len(b['action']) / len(indices)).backward()
                totals['critic_loss'] += loss.item() * len(b['action'])
            norm = torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.max_grad_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite critic gradient')
            critic_norms.append(norm.item()); agent.critic_optimizer.step()
    after = diagnose(agent, buffer, cfg.microbatch)
    result = {k: v / seen for k, v in totals.items()}
    result.update(auxiliary_loss=0., auxiliary_coefficient=0., auxiliary_observed=0,
        actor_grad_norm=float(np.mean(actor_norms)), critic_grad_norm=float(np.mean(critic_norms)),
        critic_preupdate_mse=before['mse'], critic_postupdate_mse=after['mse'],
        critic_explained_variance=after['explained_variance'],
        critic_mc_explained_variance=after['mc_explained_variance'], return_target_std=after['target_std'],
        preupdate_logprob_max_abs_error=before['replay_error'], low_samples=len(buffer),
        ppo_seconds=time.perf_counter() - started,
        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(agent.device) / 2**20 if agent.device.type == 'cuda' else 0.,
        cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(agent.device) / 2**20 if agent.device.type == 'cuda' else 0.)
    if agent.device.type == 'cuda' and update_index % 10 == 0:
        torch.cuda.empty_cache()
    return result

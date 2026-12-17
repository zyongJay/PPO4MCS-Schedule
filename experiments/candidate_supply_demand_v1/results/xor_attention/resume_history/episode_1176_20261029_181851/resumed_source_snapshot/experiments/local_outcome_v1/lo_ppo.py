"""Unchanged local PPO/critic with a selectable loss-only auxiliary objective."""
import time
import numpy as np
import torch
from types import SimpleNamespace
from lo_auxiliary import LEGACY_OBJECTIVE, errors, fields, objective, validate


def explained_variance(target, prediction):
    variance = np.var(target)
    return float(1 - np.var(target - prediction) / variance) if variance > 1e-12 else 0.


@torch.no_grad()
def diagnose(agent, buffer, chunk, cfg=None):
    cfg = cfg if cfg is not None else SimpleNamespace(auxiliary_objective=LEGACY_OBJECTIVE)
    predictions, targets, mc = [], [], []
    replay = 0.
    auxiliary_sum = observed = 0
    for start in range(0, len(buffer), chunk):
        b = buffer.batch(range(start, min(start + chunk, len(buffer))), agent.device)
        logits, success = agent.actor(b['states'], b['candidates'], b['context'])
        logs = agent.distribution(logits, b['mask']).log_prob(b['action'])
        replay = max(replay, (logs - b['old_log_prob']).abs().max().item())
        values = agent.critic(b['states'], b['candidates'], b['mask'], b['global_state'], b['context'])
        predictions.extend(values.cpu().tolist()); targets.extend(b['return_target'].cpu().tolist())
        mc.extend(b['mc_return'].cpu().tolist())
        error = errors(logits, success, b, cfg)
        auxiliary_sum += error.sum().item()
        observed += error.numel()
    p, t, m = np.asarray(predictions), np.asarray(targets), np.asarray(mc)
    return dict(replay_error=replay, mse=float(np.mean((p - t) ** 2)),
        explained_variance=explained_variance(t, p), mc_explained_variance=explained_variance(m, p),
        target_std=float(t.std()), auxiliary_loss=auxiliary_sum / max(observed, 1))


def update(agent, buffer, cfg, update_index):
    if not len(buffer):
        raise RuntimeError('Empty rollout')
    validate(cfg)
    _, auxiliary_mask = fields(cfg)
    agent.actor.train(); agent.critic.train()
    before = diagnose(agent, buffer, cfg.microbatch, cfg)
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
    auxiliary_error = auxiliary_count = 0
    started = time.perf_counter()
    if agent.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(agent.device)
    for _ in range(cfg.epochs):
        permutation = rng.permutation(len(buffer))
        for start in range(0, len(buffer), cfg.minibatch):
            indices = permutation[start:start + cfg.minibatch]
            label_count = sum(buffer.rows[int(i)][auxiliary_mask] for i in indices)
            agent.actor_optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(indices), cfg.microbatch):
                b = buffer.batch(indices[offset:offset + cfg.microbatch], agent.device)
                logits, success = agent.actor(b['states'], b['candidates'], b['context'])
                distribution = agent.distribution(logits, b['mask'])
                delta = distribution.log_prob(b['action']) - b['old_log_prob']
                ratio = delta.exp()
                policy = -torch.minimum(ratio * b['advantage'], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b['advantage']).mean()
                entropy = distribution.entropy().mean()
                # Reuse the existing raw policy scores in utility mode. The
                # legacy success head remains untouched for checkpoint parity.
                auxiliary = (success if objective(cfg) == LEGACY_OBJECTIVE else logits).sum() * 0.
                error = errors(logits, success, b, cfg)
                if label_count and error.numel():
                    auxiliary = error.sum() / label_count
                    auxiliary_error += error.sum().item(); auxiliary_count += error.numel()
                n = len(b['action'])
                loss = n / len(indices) * (policy - cfg.entropy_coef * entropy) + cfg.success_coef * auxiliary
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
    after = diagnose(agent, buffer, cfg.microbatch, cfg)
    result = {k: v / seen for k, v in totals.items()}
    result.update(auxiliary_loss=auxiliary_error / max(auxiliary_count, 1), auxiliary_coefficient=cfg.success_coef,
        auxiliary_loss_before=before['auxiliary_loss'], auxiliary_loss_after=after['auxiliary_loss'],
        actor_grad_norm=float(np.mean(actor_norms)),
        critic_grad_norm=float(np.mean(critic_norms)), critic_preupdate_mse=before['mse'],
        critic_postupdate_mse=after['mse'], critic_explained_variance=after['explained_variance'],
        critic_mc_explained_variance=after['mc_explained_variance'], return_target_std=after['target_std'],
        preupdate_logprob_max_abs_error=before['replay_error'], low_samples=len(buffer),
        ppo_seconds=time.perf_counter() - started,
        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(agent.device) / 2**20 if agent.device.type == 'cuda' else 0.,
        cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(agent.device) / 2**20 if agent.device.type == 'cuda' else 0.)
    if objective(cfg) == LEGACY_OBJECTIVE:
        result.update(success_loss=result['auxiliary_loss'], success_coefficient=cfg.success_coef,
                      success_brier_after=after['auxiliary_loss'])
    else:
        result.update(utility_huber_loss=result['auxiliary_loss'], utility_coefficient=cfg.success_coef,
                      utility_huber_after=after['auxiliary_loss'])
    if agent.device.type == 'cuda' and update_index % 10 == 0:
        torch.cuda.empty_cache()
    return result

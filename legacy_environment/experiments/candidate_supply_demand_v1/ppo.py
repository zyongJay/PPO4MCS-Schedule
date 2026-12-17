"""Original PPO arithmetic, with a verified numeric-only replay fallback.

Strict2e-5 remains the normal gate. A small batch-shaped float32 drift is
accepted ONLY when the original rollout grouping still passes that gate,
and full policy distributions agree within tight probability/KL bounds.
"""
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from po_ppo import require_ppo_only, diagnose

AUDIT_PATH = None
STRICT_TOLERANCE = 2e-5
NUMERIC_CEILING = 1e-4
PROBABILITY_TOLERANCE = 1e-5
KL_TOLERANCE = 1e-8


def configure_audit(path):
    global AUDIT_PATH
    AUDIT_PATH = Path(path)


@torch.no_grad()
def verify_numeric_replay(agent, buffer, chunk, raw_error, update_index):
    if not np.isfinite(raw_error) or raw_error > NUMERIC_CEILING:
        raise RuntimeError('Replay exceeds numeric ceiling: ' + str(raw_error))
    if any(isinstance(m, (torch.nn.Dropout, torch.nn.modules.batchnorm._BatchNorm))
           for m in agent.actor.modules()):
        raise RuntimeError('Numeric replay fallback forbids stochastic/batch-stateful Actor modules')
    groups = defaultdict(list)
    for index, row in enumerate(buffer.rows):
        groups[row['graph_id']].append(index)
    affected = {}; verification_error = 0.
    for start in range(0, len(buffer), chunk):
        ids = list(range(start, min(start + chunk, len(buffer))))
        batch = buffer.batch(ids, agent.device)
        logits, _ = agent.actor(batch['states'], batch['candidates'], batch['context'])
        logs = agent.distribution(logits, batch['mask']).log_prob(batch['action'])
        errors = (logs - batch['old_log_prob']).abs()
        if not torch.isfinite(errors).all() or errors.max().item() > NUMERIC_CEILING:
            raise RuntimeError('Numeric verification pass is nonfinite or exceeds ceiling')
        verification_error = max(verification_error, errors.max().item())
        bad = (errors > STRICT_TOLERANCE).nonzero().flatten().cpu().tolist()
        for offset in bad:
            index = ids[offset]
            affected[index] = logits[offset].detach().clone()
    max_original, max_probability, max_kl = 0., 0., 0.
    by_graph = defaultdict(list)
    for index in affected:
        by_graph[buffer.rows[index]['graph_id']].append(index)
    for graph_id, indexes in by_graph.items():
        ids = groups[graph_id]
        original = buffer.batch(ids, agent.device)
        logits, _ = agent.actor(original['states'], original['candidates'], original['context'])
        logs = agent.distribution(logits, original['mask']).log_prob(original['action'])
        group_error = (logs - original['old_log_prob']).abs().max().item()
        max_original = max(max_original, group_error)
        if not np.isfinite(group_error) or group_error > STRICT_TOLERANCE:
            raise RuntimeError('Original rollout grouping also fails strict replay: ' + str(group_error))
        locations = {index: offset for offset, index in enumerate(ids)}
        for index in indexes:
            offset = locations[index]
            mask = original['mask'][offset]
            reference = logits[offset][mask].double().log_softmax(-1)
            batched = affected[index][mask].double().log_softmax(-1)
            probability = (reference.exp() - batched.exp()).abs().max().item()
            kl = max(0., (reference.exp() * (reference - batched)).sum().item())
            max_probability = max(max_probability, probability); max_kl = max(max_kl, kl)
            if (not np.isfinite(probability + kl) or probability > PROBABILITY_TOLERANCE
                    or kl > KL_TOLERANCE):
                raise RuntimeError('Batched policy differs materially from rollout grouping: ' +
                                   str(dict(probability=probability, kl=kl)))
    result = dict(update_index=update_index, raw_replay_error=raw_error,
        strict_tolerance=STRICT_TOLERANCE, numeric_ceiling=NUMERIC_CEILING,
        verification_replay_error=verification_error,
        affected_samples=len(affected), checked_rollout_groups=len(by_graph),
        original_group_replay_error=max_original, max_probability_difference=max_probability,
        max_kl=max_kl, first_episode=min(r['episode'] for r in buffer.rows),
        last_episode=max(r['episode'] for r in buffer.rows), accepted=True)
    if AUDIT_PATH is not None:
        AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_PATH.open('a') as stream:
            stream.write(json.dumps(result) + '\n')
    print('NUMERIC_REPLAY_VERIFIED ' + json.dumps(result), flush=True)
    return result


def update(agent, buffer, cfg, update_index):
    require_ppo_only(cfg)
    if not len(buffer):
        raise RuntimeError('Empty rollout')
    agent.actor.train(); agent.critic.train()
    before = diagnose(agent, buffer, cfg.microbatch)
    if before['replay_error'] > STRICT_TOLERANCE:
        verify_numeric_replay(agent, buffer, cfg.microbatch, before['replay_error'], update_index)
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

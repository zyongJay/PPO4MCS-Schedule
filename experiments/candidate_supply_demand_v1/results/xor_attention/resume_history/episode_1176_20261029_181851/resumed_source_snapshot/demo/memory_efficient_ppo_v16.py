"""Memory-bounded PPO update with the same logical v16 optimization batch.

The rollout stays on CPU.  Full-dataset diagnostics are evaluated in chunks,
and each original 512-sample logical PPO minibatch is split into microbatches
whose gradients are accumulated before one optimizer step.
"""
from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from train import disable_ppo_dropout, explained_variance, normalize_advantages


def _cuda_mb(value: int) -> float:
    return float(value) / (1024.0 ** 2)


def _move(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor.to(device=device, non_blocking=False)


def _chunked_preupdate_diagnostics(
    agent,
    low_data,
    low_advantages,
    chunk_size: int,
) -> dict[str, float]:
    values = []
    ratios = []
    log_ratios = []
    normalized_entropies = []
    top1 = []
    top_gaps = []
    greedy = []
    valid_counts = []
    with torch.inference_mode():
        for start in range(0, low_advantages.shape[0], int(chunk_size)):
            stop = min(start + int(chunk_size), low_advantages.shape[0])
            self_states = _move(
                low_data['low_self_states'][start:stop], agent.device
            )
            candidates = _move(
                low_data['low_candidates'][start:stop], agent.device
            )
            masks = _move(low_data['low_masks'][start:stop], agent.device)
            global_states = _move(
                low_data['global_states'][start:stop], agent.device
            )
            actions = _move(low_data['low_actions'][start:stop], agent.device)
            old_log_probs = _move(
                low_data['old_low_log_probs'][start:stop], agent.device
            )
            predicted = agent.low_values(
                global_states, self_states, candidates, masks
            )
            distribution = agent.low_actor.distribution(
                self_states, candidates, masks
            )
            probabilities = distribution.probs
            replay_log_ratio = distribution.log_prob(actions) - old_log_probs
            replay_ratio = torch.exp(replay_log_ratio)
            action_counts = masks.sum(dim=-1)
            denominator = torch.log(action_counts.float().clamp_min(2.0))
            normalized_entropy = torch.where(
                action_counts > 1,
                distribution.entropy() / denominator,
                torch.zeros_like(denominator),
            )
            top = torch.topk(
                probabilities,
                k=min(2, probabilities.shape[-1]),
                dim=-1,
            ).values
            values.append(predicted.cpu())
            ratios.append(replay_ratio.cpu())
            log_ratios.append(replay_log_ratio.cpu())
            normalized_entropies.append(normalized_entropy.cpu())
            top1.append(top[:, 0].cpu())
            top_gaps.append(
                (top[:, 0] - top[:, 1]).cpu()
                if top.shape[-1] > 1 else torch.zeros_like(top[:, 0]).cpu()
            )
            greedy.append(
                (probabilities.argmax(dim=-1) == actions).float().cpu()
            )
            valid_counts.append(action_counts.float().cpu())
            del self_states, candidates, masks, global_states

    predicted = torch.cat(values)
    replay_ratio = torch.cat(ratios)
    replay_log_ratio = torch.cat(log_ratios)
    returns = low_data['returns'].float().cpu()
    raw_advantages = low_data['advantages'].float().cpu()
    return {
        'low_explained_variance': explained_variance(returns, predicted),
        'low_value_mean': float(predicted.mean().item()),
        'low_value_std': float(predicted.std(unbiased=False).item()),
        'low_preupdate_ratio_mean': float(replay_ratio.mean().item()),
        'low_preupdate_ratio_std': float(
            replay_ratio.std(unbiased=False).item()
        ),
        'low_preupdate_ratio_min': float(replay_ratio.min().item()),
        'low_preupdate_ratio_max': float(replay_ratio.max().item()),
        'low_preupdate_logprob_max_abs_error': float(
            replay_log_ratio.abs().max().item()
        ),
        'low_advantage_mean': float(raw_advantages.mean().item()),
        'low_advantage_std': float(
            raw_advantages.std(unbiased=False).item()
        ),
        'low_advantage_positive_fraction': float(
            (raw_advantages > 0.0).float().mean().item()
        ),
        'low_normalized_entropy': float(
            torch.cat(normalized_entropies).mean().item()
        ),
        'low_top1_probability': float(torch.cat(top1).mean().item()),
        'low_top1_top2_probability_gap': float(
            torch.cat(top_gaps).mean().item()
        ),
        'low_sample_greedy_consistency': float(
            torch.cat(greedy).mean().item()
        ),
        'low_valid_action_count': float(
            torch.cat(valid_counts).mean().item()
        ),
    }


def memory_efficient_ppo_update(
    agent,
    high_buffer,
    low_buffer,
    update_epochs: int,
    high_minibatch_size: int,
    low_minibatch_size: int,
    clip_ratio: float,
    high_entropy_coef: float,
    low_entropy_coef: float,
    max_grad_norm: float,
    train_high: bool = True,
    *,
    low_microbatch_size: int = 128,
    diagnostic_chunk_size: int = 64,
    compute_preupdate_diagnostics: bool = True,
    compact_rollout: bool = False,
    sample_weighted_metrics: bool = False,
) -> Dict[str, float]:
    del high_minibatch_size, high_entropy_coef
    if train_high:
        raise ValueError(
            'memory-efficient v16 path requires the fixed/frozen High branch'
        )
    if low_microbatch_size <= 0 or diagnostic_chunk_size <= 0:
        raise ValueError('microbatch and diagnostic chunk sizes must be positive')
    if low_microbatch_size > low_minibatch_size:
        raise ValueError('microbatch cannot exceed logical Low minibatch')

    disable_ppo_dropout(agent)
    low_sample_count = len(low_buffer)
    if not low_sample_count:
        return {
            'actor_loss': 0.0,
            'high_actor_loss': 0.0,
            'low_actor_loss': 0.0,
            'critic_loss': 0.0,
            'high_critic_loss': 0.0,
            'low_critic_loss': 0.0,
            'high_sample_count': int(len(high_buffer)),
            'low_sample_count': 0,
            'high_frozen': 1,
        }

    # CPU residency is intentional: only a microbatch enters CUDA.
    low_data = (low_buffer.as_training_tensors(torch.device('cpu')) if compact_rollout
                else low_buffer.as_tensors(torch.device('cpu')))
    low_advantages = normalize_advantages(low_data['advantages'])
    diagnostic_started = time.perf_counter()
    diagnostics = _chunked_preupdate_diagnostics(
        agent, low_data, low_advantages, diagnostic_chunk_size
    ) if compute_preupdate_diagnostics else {}
    diagnostic_seconds = (time.perf_counter() - diagnostic_started
                          if compute_preupdate_diagnostics else 0.0)
    cuda_peak_after_diagnostics = (
        _cuda_mb(torch.cuda.max_memory_allocated(agent.device))
        if agent.device.type == 'cuda' else 0.0
    )
    cuda_reserved_peak_after_diagnostics = (
        _cuda_mb(torch.cuda.max_memory_reserved(agent.device))
        if agent.device.type == 'cuda' else 0.0
    )

    low_losses: List[float] = []
    low_critic_losses: List[float] = []
    low_entropies: List[float] = []
    low_approx_kls: List[float] = []
    low_clip_fractions: List[float] = []
    low_actor_grad_norms: List[float] = []
    low_critic_grad_norms: List[float] = []
    low_ratio_means: List[float] = []
    low_ratio_stds: List[float] = []
    low_ratio_mins: List[float] = []
    low_ratio_maxs: List[float] = []
    # Optional task losses share the Actor forward and optimizer step. Agents
    # without this hook retain exactly the original PPO path.
    auxiliary_hook = getattr(agent, 'evaluate_low_with_auxiliary', None)
    auxiliary_metrics = {}
    metric_weights = []

    ppo_started = time.perf_counter()
    for _epoch in range(int(update_epochs)):
        permutation = torch.randperm(low_sample_count, device='cpu')
        for logical_start in range(0, low_sample_count, low_minibatch_size):
            logical_indices = permutation[
                logical_start:logical_start + low_minibatch_size
            ]
            logical_count = int(logical_indices.numel())
            metric_weights.append(logical_count)
            auxiliary_normalizers = (
                agent.prepare_low_auxiliary_batch(low_data, logical_indices)
                if auxiliary_hook is not None else None
            )
            logical_auxiliary = {}

            agent.low_optimizer.zero_grad(set_to_none=True)
            actor_loss_sum = 0.0
            entropy_sum = 0.0
            ratio_parts = []
            log_ratio_parts = []
            for micro_start in range(0, logical_count, low_microbatch_size):
                indices = logical_indices[
                    micro_start:micro_start + low_microbatch_size
                ]
                micro_count = int(indices.numel())
                scale = micro_count / float(logical_count)
                self_states = _move(low_data['low_self_states'][indices], agent.device)
                candidates = _move(low_data['low_candidates'][indices], agent.device)
                masks = _move(low_data['low_masks'][indices], agent.device)
                actions = _move(low_data['low_actions'][indices], agent.device)
                old_log_probs = _move(
                    low_data['old_low_log_probs'][indices], agent.device
                )
                advantages = _move(low_advantages[indices], agent.device)
                auxiliary_objective = 0.0
                if auxiliary_hook is None:
                    new_log_probs, entropy = agent.evaluate_low(
                        self_states, candidates, masks, actions
                    )
                else:
                    auxiliary_batch = {
                        key: _move(low_data[key][indices], agent.device)
                        for key in agent.LOW_AUXILIARY_FIELDS
                    }
                    new_log_probs, entropy, auxiliary_objective, stats = auxiliary_hook(
                        self_states, candidates, masks, actions,
                        auxiliary_batch, auxiliary_normalizers,
                    )
                    for key, value in stats.items():
                        logical_auxiliary[key] = logical_auxiliary.get(key, 0.0) + float(value)
                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)
                surrogate = ratio * advantages
                clipped = torch.clamp(
                    ratio, 1.0 - clip_ratio, 1.0 + clip_ratio
                ) * advantages
                policy_loss = -torch.minimum(surrogate, clipped).mean()
                objective = (
                    policy_loss - low_entropy_coef * entropy.mean()
                ) * scale + auxiliary_objective
                # Auxiliary numerators already use the full logical batch's
                # valid-label denominator, so do not multiply them by scale.
                objective.backward()
                actor_loss_sum += float(policy_loss.item()) * scale
                entropy_sum += float(entropy.mean().item()) * scale
                ratio_parts.append(ratio.detach().cpu())
                log_ratio_parts.append(log_ratio.detach().cpu())
                del self_states, candidates, masks, actions, advantages
            actor_grad = torch.nn.utils.clip_grad_norm_(
                agent.ppo_actor_parameters, max_grad_norm
            )
            agent.low_optimizer.step()
            for key, value in logical_auxiliary.items():
                auxiliary_metrics.setdefault(key, []).append(value)
            all_ratios = torch.cat(ratio_parts)
            all_log_ratios = torch.cat(log_ratio_parts)
            low_losses.append(actor_loss_sum)
            low_entropies.append(entropy_sum)
            low_actor_grad_norms.append(float(actor_grad.item()))
            low_approx_kls.append(float(
                ((all_ratios - 1.0) - all_log_ratios).mean().item()
            ))
            low_clip_fractions.append(float(
                ((all_ratios - 1.0).abs() > clip_ratio).float().mean().item()
            ))
            low_ratio_means.append(float(all_ratios.mean().item()))
            low_ratio_stds.append(float(all_ratios.std(unbiased=False).item()))
            low_ratio_mins.append(float(all_ratios.min().item()))
            low_ratio_maxs.append(float(all_ratios.max().item()))

            agent.low_critic_optimizer.zero_grad(set_to_none=True)
            critic_loss_sum = 0.0
            for micro_start in range(0, logical_count, low_microbatch_size):
                indices = logical_indices[
                    micro_start:micro_start + low_microbatch_size
                ]
                micro_count = int(indices.numel())
                scale = micro_count / float(logical_count)
                global_states = _move(
                    low_data['global_states'][indices], agent.device
                )
                self_states = _move(low_data['low_self_states'][indices], agent.device)
                candidates = _move(low_data['low_candidates'][indices], agent.device)
                masks = _move(low_data['low_masks'][indices], agent.device)
                returns = _move(low_data['returns'][indices], agent.device)
                predictions = agent.low_values(
                    global_states, self_states, candidates, masks
                )
                critic_loss = 0.5 * F.mse_loss(predictions, returns)
                (critic_loss * scale).backward()
                critic_loss_sum += float(critic_loss.item()) * scale
                del global_states, self_states, candidates, masks, returns
            critic_grad = torch.nn.utils.clip_grad_norm_(
                agent.ppo_critic_parameters, max_grad_norm
            )
            agent.low_critic_optimizer.step()
            low_critic_losses.append(critic_loss_sum)
            low_critic_grad_norms.append(float(critic_grad.item()))

    ppo_optimization_seconds = time.perf_counter() - ppo_started
    cuda_peak_after_ppo = (
        _cuda_mb(torch.cuda.max_memory_allocated(agent.device))
        if agent.device.type == 'cuda' else 0.0
    )
    cuda_reserved_peak_after_ppo = (
        _cuda_mb(torch.cuda.max_memory_reserved(agent.device))
        if agent.device.type == 'cuda' else 0.0
    )
    cuda_allocated = (
        _cuda_mb(torch.cuda.memory_allocated(agent.device))
        if agent.device.type == 'cuda' else 0.0
    )
    cuda_reserved = (
        _cuda_mb(torch.cuda.memory_reserved(agent.device))
        if agent.device.type == 'cuda' else 0.0
    )
    def metric_mean(values, default=0.0):
        # Reporting only: do not alter backward(), batch order, or optimizer.
        if not values:
            return default
        return float(np.average(values, weights=metric_weights)
                     if sample_weighted_metrics else np.mean(values))

    low_mean = metric_mean(low_losses)
    critic_mean = metric_mean(low_critic_losses)
    result = {
        'actor_loss': low_mean,
        'high_actor_loss': 0.0,
        'low_actor_loss': low_mean,
        'critic_loss': critic_mean,
        'high_critic_loss': 0.0,
        'low_critic_loss': critic_mean,
        'high_explained_variance': 0.0,
        'high_sample_count': int(len(high_buffer)),
        'low_sample_count': int(low_sample_count),
        'high_frozen': 1,
        'high_entropy': 0.0,
        'low_entropy': metric_mean(low_entropies),
        'low_entropy_coef': float(low_entropy_coef),
        'low_approx_kl': metric_mean(low_approx_kls),
        'low_clip_fraction': float(
            metric_mean(low_clip_fractions)
        ),
        'low_actor_grad_norm': float(
            metric_mean(low_actor_grad_norms)
        ),
        'low_critic_grad_norm': float(
            metric_mean(low_critic_grad_norms)
        ),
        'low_ppo_ratio_mean': float(
            metric_mean(low_ratio_means, 1.0)
        ),
        'low_ppo_ratio_std': float(
            metric_mean(low_ratio_stds)
        ),
        'low_ppo_ratio_min': float(
            np.min(low_ratio_mins) if low_ratio_mins else 1.0
        ),
        'low_ppo_ratio_max': float(
            np.max(low_ratio_maxs) if low_ratio_maxs else 1.0
        ),
        'memory_low_rollout_residency': 'cpu',
        'memory_low_logical_minibatch_size': int(low_minibatch_size),
        'memory_low_microbatch_size': int(low_microbatch_size),
        'memory_gradient_accumulation_steps': int(
            int(np.ceil(low_minibatch_size / low_microbatch_size))
        ),
        'memory_diagnostic_chunk_size': int(diagnostic_chunk_size),
        'timing_full_diagnostic_seconds': float(diagnostic_seconds),
        'timing_ppo_optimization_seconds': float(ppo_optimization_seconds),
        'cuda_peak_after_diagnostics_mb': cuda_peak_after_diagnostics,
        'cuda_reserved_peak_after_diagnostics_mb': (
            cuda_reserved_peak_after_diagnostics
        ),
        'cuda_peak_after_ppo_mb': cuda_peak_after_ppo,
        'cuda_reserved_peak_after_ppo_mb': cuda_reserved_peak_after_ppo,
        'cuda_allocated_after_ppo_mb': cuda_allocated,
        'cuda_reserved_after_ppo_mb': cuda_reserved,
    }
    result.update(diagnostics)
    result.update({key: metric_mean(values) for key, values in auxiliary_metrics.items()})
    result['low_actor_total_loss'] = (low_mean - low_entropy_coef * result['low_entropy']
                                     + result.get('low_auxiliary_loss', 0.0))
    return result


__all__ = ['memory_efficient_ppo_update']

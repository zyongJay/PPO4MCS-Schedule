"""Diagnose whether the v16 latent hyperedge structure is independently learnable.

This is deliberately not an RL training entry point.  It collects a fixed set
of dynamic v16 graph snapshots with the trained v16c policy, freezes the signed
graph backbone and every Actor/Critic component, and repeatedly updates only
the parameters that generate MCS-to-hyperedge memberships.

Four controlled trials are run from the existing episode-40 checkpoints:

* dense/current: v16a dense softmax with the exact stage-1 auxiliary objective;
* dense/overlap-only: the same module optimized only for overlap alignment;
* top2/current: v16c top-2 incidence with the exact auxiliary objective;
* top2/overlap-only: the same module optimized only for overlap alignment.

The overlap-only controls distinguish an incompatible structure target from
interference by the anti-collapse regularizers.  A held-out fixed split is
reported in addition to the intentionally over-fitted training split.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import torch

import train as base_train
from agent_v16a import V16AOverlapMAPPOAgent
from agent_v16c import V16COverlapSparseMAPPOAgent
from observation_v16 import ObservationBuilderV16
from train_v15 import V15MultiAgentEnv


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'training_results_v16_structure_overfit'


class V16CollectionEnv(V15MultiAgentEnv):
    """Use the exact v16 observation adapter without changing simulation."""

    instances = {}

    def __init__(self, seed=42):
        super().__init__(seed)
        self.world.obs_builder = ObservationBuilderV16(self.world)


@dataclass(frozen=True)
class TrialSpec:
    name: str
    incidence: str
    objective: str
    checkpoint: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fixed-snapshot v16 hyperedge structure overfit test'
    )
    parser.add_argument('--seed', type=int, default=16016)
    parser.add_argument('--collection-seed', type=int, default=6100)
    parser.add_argument('--train-snapshots', type=int, default=256)
    parser.add_argument('--validation-snapshots', type=int, default=128)
    parser.add_argument('--collection-max-steps', type=int, default=80)
    parser.add_argument('--collection-max-episodes', type=int, default=12)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--eval-every', type=int, default=25)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--max-grad-norm', type=float, default=0.5)
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument(
        '--v16a-checkpoint', type=Path,
        default=PROJECT_DIR / 'training_results_v16a' / 'latest_model.pt',
    )
    parser.add_argument(
        '--v16c-checkpoint', type=Path,
        default=PROJECT_DIR / 'training_results_v16c' / 'latest_model.pt',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA was requested but torch.cuda.is_available() is False'
        )
    if requested == 'cuda' or (
        requested == 'auto' and torch.cuda.is_available()
    ):
        return 'cuda'
    return 'cpu'


def _collection_args(seed: int, max_steps: int) -> SimpleNamespace:
    return SimpleNamespace(
        seed=int(seed),
        gamma=0.99,
        gae_lambda=0.95,
        low_gamma=0.99,
        low_gae_lambda=0.95,
        max_steps=int(max_steps),
        fixed_high_threshold=True,
        fixed_high_recharge_threshold_kwh=40.0,
        max_serve_option_steps=8,
        max_no_candidate_low_replans=3,
    )


def collect_unique_snapshots(
    policy_agent,
    *,
    seed: int,
    required: int,
    max_steps: int,
    max_episodes: int,
) -> tuple[np.ndarray, list[dict[str, int]]]:
    """Collect unique dynamic graph snapshots, ignoring current-MCS identity."""
    original_env = base_train.MultiAgentEnv
    base_train.MultiAgentEnv = V16CollectionEnv
    seen: set[bytes] = set()
    snapshots: list[np.ndarray] = []
    episode_rows: list[dict[str, int]] = []
    try:
        for episode_offset in range(max_episodes):
            if len(snapshots) >= required:
                break
            episode_seed = int(seed + episode_offset)
            args = _collection_args(episode_seed, max_steps)
            _row, _high_buffer, low_buffer = base_train.collect_episode(
                policy_agent, args, 1
            )
            before = len(snapshots)
            for transition in low_buffer.transitions:
                state = np.asarray(
                    transition.low_self_state, dtype=np.float32
                )
                # Element zero is only the querying MCS index.  The remainder
                # is the canonical global graph and uniquely identifies a
                # dynamic snapshot for structure learning.
                key = state[1:].tobytes()
                if key in seen:
                    continue
                seen.add(key)
                canonical = state.copy()
                canonical[0] = 0.0
                snapshots.append(canonical)
                if len(snapshots) >= required:
                    break
            episode_rows.append({
                'episode_seed': episode_seed,
                'low_transition_count': len(low_buffer.transitions),
                'new_unique_snapshot_count': len(snapshots) - before,
                'cumulative_unique_snapshot_count': len(snapshots),
            })
    finally:
        base_train.MultiAgentEnv = original_env
    if len(snapshots) < required:
        raise RuntimeError(
            f'collected only {len(snapshots)} unique snapshots; '
            f'{required} required'
        )
    return np.stack(snapshots[:required]), episode_rows


def _cache_backbone_embeddings(
    encoder,
    states: torch.Tensor,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    encoder.signed_encoder.eval()
    chunks = {'mcs': [], 'ev': [], 'active': [], 'candidate': []}
    with torch.no_grad():
        for start in range(0, states.shape[0], batch_size):
            batch = states[start:start + batch_size]
            _current, mcs, _fcs, ev = encoder.signed_encoder(batch)
            active, candidate = encoder._primitive_masks(batch)
            chunks['mcs'].append(mcs.detach())
            chunks['ev'].append(ev.detach())
            chunks['active'].append(active.detach())
            chunks['candidate'].append(candidate.detach())
    return {name: torch.cat(values, dim=0) for name, values in chunks.items()}


def _membership(layer, cache, indices=None):
    if indices is None:
        mcs = cache['mcs']
        ev = cache['ev']
        active = cache['active']
        candidate = cache['candidate']
    else:
        mcs = cache['mcs'][indices]
        ev = cache['ev'][indices]
        active = cache['active'][indices]
        candidate = cache['candidate'][indices]
    demand, _weights = layer._demand_pool(mcs, ev, candidate)
    query = layer.assignment_encoder(torch.cat((mcs, demand), dim=-1))
    membership, _components = layer._memberships(query, active)
    return membership, active, candidate


def _pearson(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() < 2:
        return 0.0
    left = left.float()
    right = right.float()
    left = left - left.mean()
    right = right - right.mean()
    denominator = left.square().sum().sqrt() * right.square().sum().sqrt()
    if float(denominator.item()) <= 1e-12:
        return 0.0
    return float((left * right).sum().div(denominator).item())


@torch.no_grad()
def evaluate(layer, cache) -> dict[str, float]:
    layer.eval()
    membership, active, candidate = _membership(layer, cache)
    terms = layer._regularization_terms(membership, active, candidate)
    dtype = membership.dtype
    candidate_float = candidate.to(dtype)
    intersection = torch.einsum(
        'bne,bme->bnm', candidate_float, candidate_float
    )
    candidate_count = candidate_float.sum(dim=-1)
    union = (
        candidate_count.unsqueeze(2)
        + candidate_count.unsqueeze(1)
        - intersection
    )
    target = intersection / union.clamp_min(1.0)
    prediction = torch.einsum('bnk,bmk->bnm', membership, membership)
    node_count = membership.shape[1]
    upper = torch.triu(torch.ones(
        node_count, node_count, device=membership.device, dtype=torch.bool
    ), diagonal=1)
    valid = active.unsqueeze(2) & active.unsqueeze(1) & upper.unsqueeze(0)
    target_values = target[valid]
    prediction_values = prediction[valid]
    positive = target_values > 0.0
    negative = ~positive

    active_float = active.to(dtype)
    active_count = active_float.sum(dim=1, keepdim=True).clamp_min(1.0)
    mass_by_scene = membership.sum(dim=1) / active_count
    soft_mass = mass_by_scene.mean(dim=0)
    hard = torch.nn.functional.one_hot(
        membership.argmax(dim=-1), num_classes=layer.hyperedge_count
    ).to(dtype) * active.unsqueeze(-1).to(dtype)
    hard_fraction = (hard.sum(dim=1) / active_count).mean(dim=0)
    row_entropy = -(
        membership.clamp_min(1e-12).log() * membership
    ).sum(dim=-1)
    entropy = (
        row_entropy * active_float
    ).sum() / active_float.sum().clamp_min(1.0)
    hard_nonempty = (hard.sum(dim=1) > 0).float().sum(dim=-1).mean()

    result = {
        'overlap_alignment_loss': float(terms['overlap_alignment'].item()),
        'overlap_pair_pearson': _pearson(
            prediction_values, target_values
        ),
        'positive_pair_fraction': float(positive.float().mean().item()),
        'positive_prediction_mean': float(
            prediction_values[positive].mean().item()
            if bool(positive.any()) else 0.0
        ),
        'negative_prediction_mean': float(
            prediction_values[negative].mean().item()
            if bool(negative.any()) else 0.0
        ),
        'positive_negative_prediction_gap': float(
            (
                prediction_values[positive].mean()
                - prediction_values[negative].mean()
            ).item() if bool(positive.any()) and bool(negative.any()) else 0.0
        ),
        'membership_entropy': float(entropy.item()),
        'hard_nonempty_hyperedge_count': float(hard_nonempty.item()),
        'hard_dominant_fraction': float(hard_fraction.max().item()),
        'minimum_soft_mass': float(soft_mass.min().item()),
        'maximum_soft_mass': float(soft_mass.max().item()),
        'balance_loss': float(terms['balance'].item()),
        'diversity_loss': float(terms['diversity'].item()),
    }
    result.update({
        f'soft_mass_hyperedge_{index}': float(value.item())
        for index, value in enumerate(soft_mass)
    })
    result.update({
        f'hard_fraction_hyperedge_{index}': float(value.item())
        for index, value in enumerate(hard_fraction)
    })
    return result


def _assignment_parameters(layer) -> list[torch.nn.Parameter]:
    modules: Iterable[torch.nn.Module | torch.nn.Parameter] = (
        layer.demand_query,
        layer.demand_key,
        layer.demand_value,
        layer.assignment_encoder,
        layer.prototype_mean,
        layer.prototype_raw_scale,
        layer.prototype_prior_logits,
        layer.assignment_node,
        layer.assignment_edge,
        layer.assignment_attention,
    )
    parameters: list[torch.nn.Parameter] = []
    for item in modules:
        if isinstance(item, torch.nn.Parameter):
            parameters.append(item)
        else:
            parameters.extend(item.parameters())
    unique = {id(parameter): parameter for parameter in parameters}
    return list(unique.values())


def _objective(terms, name: str) -> torch.Tensor:
    if name == 'overlap_only':
        return terms['overlap_alignment']
    if name != 'current':
        raise ValueError(f'unknown objective: {name}')
    return (
        1e-3 * terms['balance']
        + 1e-4 * terms['entropy']
        + 1e-4 * terms['diversity']
        + 1e-2 * terms['overlap_alignment']
    )


def train_trial(
    spec: TrialSpec,
    agent_class,
    states: torch.Tensor,
    train_count: int,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict:
    source_agent, metadata = agent_class.from_checkpoint(
        spec.checkpoint, device=states.device.type, load_optimizers=False
    )
    encoder = copy.deepcopy(source_agent.low_actor.graph_encoder).to(
        states.device
    )
    del source_agent
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    layer = encoder.hypergraph
    assignment_parameters = _assignment_parameters(layer)
    for parameter in assignment_parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(
        assignment_parameters, lr=float(args.learning_rate)
    )

    cache = _cache_backbone_embeddings(encoder, states)
    train_cache = {
        name: value[:train_count] for name, value in cache.items()
    }
    validation_cache = {
        name: value[train_count:] for name, value in cache.items()
    }
    initial_parameters = torch.cat([
        parameter.detach().flatten().cpu()
        for parameter in assignment_parameters
    ])
    generator = torch.Generator(device=states.device)
    generator.manual_seed(int(args.seed))
    rows: list[dict[str, float | int | str]] = []

    def append_evaluation(step: int, grad_norm: float = 0.0):
        train_metrics = evaluate(layer, train_cache)
        validation_metrics = evaluate(layer, validation_cache)
        row: dict[str, float | int | str] = {
            'trial': spec.name,
            'incidence': spec.incidence,
            'objective': spec.objective,
            'step': int(step),
            'last_gradient_norm': float(grad_norm),
        }
        row.update({f'train_{key}': value for key, value in train_metrics.items()})
        row.update({
            f'validation_{key}': value
            for key, value in validation_metrics.items()
        })
        rows.append(row)
        print(
            f"{spec.name} step={step:4d} "
            f"train_loss={train_metrics['overlap_alignment_loss']:.6f} "
            f"train_corr={train_metrics['overlap_pair_pearson']:.4f} "
            f"val_loss={validation_metrics['overlap_alignment_loss']:.6f} "
            f"val_corr={validation_metrics['overlap_pair_pearson']:.4f} "
            f"entropy={train_metrics['membership_entropy']:.4f}"
        )

    append_evaluation(0)
    last_grad_norm = 0.0
    for step in range(1, int(args.steps) + 1):
        layer.train()
        indices = torch.randint(
            0,
            train_count,
            (min(int(args.batch_size), train_count),),
            generator=generator,
            device=states.device,
        )
        membership, active, candidate = _membership(
            layer, train_cache, indices
        )
        terms = layer._regularization_terms(
            membership, active, candidate
        )
        loss = _objective(terms, spec.objective)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            assignment_parameters, float(args.max_grad_norm)
        )
        optimizer.step()
        last_grad_norm = float(grad_norm.item())
        if step % int(args.eval_every) == 0 or step == int(args.steps):
            append_evaluation(step, last_grad_norm)

    final_parameters = torch.cat([
        parameter.detach().flatten().cpu()
        for parameter in assignment_parameters
    ])
    parameter_delta = float(
        torch.linalg.vector_norm(final_parameters - initial_parameters).item()
    )
    csv_path = output_dir / f'{spec.name}_curve.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checkpoint_path = output_dir / f'{spec.name}_membership_generator.pt'
    torch.save({
        'trial': asdict(spec),
        'source_checkpoint_metadata': metadata,
        'assignment_state_dict': {
            name: value
            for name, value in layer.state_dict().items()
            if any(token in name for token in (
                'demand_', 'assignment_', 'prototype_'
            ))
        },
        'steps': int(args.steps),
        'learning_rate': float(args.learning_rate),
    }, checkpoint_path)
    return {
        'trial': spec.name,
        'incidence': spec.incidence,
        'objective': spec.objective,
        'source_checkpoint': spec.checkpoint,
        'parameter_delta_l2': parameter_delta,
        'initial': rows[0],
        'final': rows[-1],
        'curve_csv': str(csv_path),
        'membership_checkpoint': str(checkpoint_path),
    }


def main() -> None:
    args = parse_args()
    if args.train_snapshots <= 0 or args.validation_snapshots <= 0:
        raise ValueError('train and validation snapshot counts must be positive')
    if args.steps <= 0 or args.eval_every <= 0:
        raise ValueError('steps and eval-every must be positive')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    if device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision('high')

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    v16a_checkpoint = args.v16a_checkpoint.resolve()
    v16c_checkpoint = args.v16c_checkpoint.resolve()
    if not v16a_checkpoint.is_file() or not v16c_checkpoint.is_file():
        raise FileNotFoundError('v16a/v16c source checkpoints are required')

    collection_agent, _metadata = V16COverlapSparseMAPPOAgent.from_checkpoint(
        v16c_checkpoint, device=device, load_optimizers=False
    )
    required = int(args.train_snapshots + args.validation_snapshots)
    snapshots, episode_rows = collect_unique_snapshots(
        collection_agent,
        seed=args.collection_seed,
        required=required,
        max_steps=args.collection_max_steps,
        max_episodes=args.collection_max_episodes,
    )
    del collection_agent
    rng = np.random.default_rng(args.seed)
    rng.shuffle(snapshots, axis=0)
    states = torch.as_tensor(snapshots, device=device, dtype=torch.float32)
    np.save(output_dir / 'fixed_graph_snapshots.npy', snapshots)
    with (output_dir / 'collection_log.csv').open(
        'w', newline='', encoding='utf-8'
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(episode_rows[0]))
        writer.writeheader()
        writer.writerows(episode_rows)

    trials = (
        (
            TrialSpec(
                'dense_current', 'dense_softmax', 'current',
                str(v16a_checkpoint),
            ),
            V16AOverlapMAPPOAgent,
        ),
        (
            TrialSpec(
                'dense_overlap_only', 'dense_softmax', 'overlap_only',
                str(v16a_checkpoint),
            ),
            V16AOverlapMAPPOAgent,
        ),
        (
            TrialSpec(
                'top2_current', 'top2_softmax', 'current',
                str(v16c_checkpoint),
            ),
            V16COverlapSparseMAPPOAgent,
        ),
        (
            TrialSpec(
                'top2_overlap_only', 'top2_softmax', 'overlap_only',
                str(v16c_checkpoint),
            ),
            V16COverlapSparseMAPPOAgent,
        ),
    )
    summaries = []
    for trial_index, (spec, agent_class) in enumerate(trials):
        # Give every control the same minibatch sequence while preserving its
        # checkpoint initialization.
        torch.manual_seed(args.seed)
        if device == 'cuda':
            torch.cuda.manual_seed_all(args.seed)
        print(f'\n=== trial {trial_index + 1}/{len(trials)}: {spec.name} ===')
        summaries.append(train_trial(
            spec,
            agent_class,
            states,
            int(args.train_snapshots),
            args,
            output_dir,
        ))

    run_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    run_config.update({
        'resolved_device': device,
        'torch_version': torch.__version__,
        'cuda_device_name': (
            torch.cuda.get_device_name(0) if device == 'cuda' else ''
        ),
        'fixed_dataset_path': str(output_dir / 'fixed_graph_snapshots.npy'),
        'unique_snapshot_count': int(states.shape[0]),
        'test_scope': (
            'freeze signed backbone and all policy/value heads; optimize only '
            'MCS-to-hyperedge membership generator'
        ),
    })
    with (output_dir / 'run_config.json').open('w', encoding='utf-8') as handle:
        json.dump(run_config, handle, ensure_ascii=False, indent=2)
    with (output_dir / 'summary.json').open('w', encoding='utf-8') as handle:
        json.dump(summaries, handle, ensure_ascii=False, indent=2)
    print(f'\ncompleted: {output_dir}')


if __name__ == '__main__':
    main()

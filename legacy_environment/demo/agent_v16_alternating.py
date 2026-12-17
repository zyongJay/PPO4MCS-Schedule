"""V16 agent with pretrained semantic topology and alternating optimizers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from agent_v16 import V16AdaptiveHypergraphMAPPOAgent
from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from global_adaptive_hypergraph_v16_alternating import (
    AlternatingHypergraphActor,
    AlternatingHypergraphCritic,
)
from observation_v16 import FEATURE_SCHEMA, V16_CANDIDATE_DIM, V16_SELF_DIM


class V16PretrainedAlternatingMAPPOAgent(V16AdaptiveHypergraphMAPPOAgent):
    """Keep semantic memberships outside PPO while PPO learns to use them."""

    CHECKPOINT_VERSION = 2
    ARCHITECTURE = (
        'v16_top2_pretrained_membership_alternating_aux_ppo_gradient_split'
    )

    def __init__(
        self,
        original_global_state_dim: int,
        hidden_dim: int = 128,
        graph_hidden_dim: int = 10,
        graph_layers: int = 2,
        attention_heads: int = 2,
        hyperedge_count: int = 3,
        membership_temperature: float = 0.7,
        low_actor_lr: float = 3e-4,
        low_critic_lr: float = 5e-4,
        structure_lr: float = 3e-4,
        recharge_threshold_kwh: float = MCS_RECHARGE_THRESHOLD,
        battery_capacity_kwh: float = MCS_BATTERY_CAPACITY,
        device: str = 'cpu',
    ):
        super().__init__(
            original_global_state_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
            low_actor_lr,
            low_critic_lr,
            recharge_threshold_kwh,
            battery_capacity_kwh,
            device,
        )
        self.structure_lr = float(structure_lr)
        self.low_actor = AlternatingHypergraphActor(
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        ).to(self.device)
        self.low_critic = AlternatingHypergraphCritic(
            original_global_state_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        ).to(self.device)

        self.actor_structure_parameters = (
            self.low_actor.graph_encoder.hypergraph.assignment_parameters()
        )
        self.critic_structure_parameters = (
            self.low_critic.graph_encoder.hypergraph.assignment_parameters()
        )
        actor_structure_ids = {
            id(parameter) for parameter in self.actor_structure_parameters
        }
        critic_structure_ids = {
            id(parameter) for parameter in self.critic_structure_parameters
        }
        self.ppo_actor_parameters = [
            parameter for parameter in self.low_actor.parameters()
            if id(parameter) not in actor_structure_ids
        ]
        self.ppo_critic_parameters = [
            parameter for parameter in self.low_critic.parameters()
            if id(parameter) not in critic_structure_ids
        ]
        self.actor_signed_parameters = list(
            self.low_actor.graph_encoder.signed_encoder.parameters()
        )
        self.critic_signed_parameters = list(
            self.low_critic.graph_encoder.signed_encoder.parameters()
        )
        self.actor_message_parameters = [
            parameter
            for parameter in self.low_actor.graph_encoder.hypergraph.parameters()
            if id(parameter) not in actor_structure_ids
        ]
        self.critic_message_parameters = [
            parameter
            for parameter in self.low_critic.graph_encoder.hypergraph.parameters()
            if id(parameter) not in critic_structure_ids
        ]
        self.low_optimizer = torch.optim.Adam(
            self.ppo_actor_parameters, lr=float(low_actor_lr)
        )
        self.low_critic_optimizer = torch.optim.Adam(
            self.ppo_critic_parameters, lr=float(low_critic_lr)
        )
        self.actor_structure_optimizer = torch.optim.Adam(
            self.actor_structure_parameters, lr=self.structure_lr
        )
        self.critic_structure_optimizer = torch.optim.Adam(
            self.critic_structure_parameters, lr=self.structure_lr
        )
        self.structure_pretraining_metrics: dict[str, float] = {}
        self.structure_pretrained = False

    @staticmethod
    def _structure_loss(
        terms,
        *,
        balance_weight: float,
        entropy_weight: float,
        diversity_weight: float,
        overlap_weight: float,
    ):
        return (
            float(balance_weight) * terms['balance']
            + float(entropy_weight) * terms['entropy']
            + float(diversity_weight) * terms['diversity']
            + float(overlap_weight) * terms['overlap_alignment']
        )

    @torch.inference_mode()
    def _cache_signed_embeddings(
        self,
        encoder,
        states: torch.Tensor,
        chunk_size: int = 16,
    ) -> dict[str, torch.Tensor]:
        chunks = {'mcs': [], 'ev': [], 'active': [], 'candidate': []}
        was_training = encoder.signed_encoder.training
        encoder.signed_encoder.eval()
        try:
            for start in range(0, states.shape[0], int(chunk_size)):
                batch = states[start:start + int(chunk_size)]
                _current, mcs, _fcs, ev = encoder.signed_encoder(batch)
                active, candidate = encoder._primitive_masks(batch)
                chunks['mcs'].append(mcs.detach())
                chunks['ev'].append(ev.detach())
                chunks['active'].append(active.detach())
                chunks['candidate'].append(candidate.detach())
        finally:
            encoder.signed_encoder.train(was_training)
        return {
            name: torch.cat(values, dim=0)
            for name, values in chunks.items()
        }

    @staticmethod
    def _slice_cache(cache, indices):
        return {name: value[indices] for name, value in cache.items()}

    @torch.inference_mode()
    def _structure_metrics(self, layer, cache, prefix: str):
        membership = layer.memberships_from_embeddings(
            cache['mcs'], cache['ev'], cache['candidate'], cache['active']
        )
        terms = layer._regularization_terms(
            membership, cache['active'], cache['candidate']
        )
        active = cache['active'].to(membership.dtype)
        count = active.sum(dim=1, keepdim=True).clamp_min(1.0)
        mass = (membership.sum(dim=1) / count).mean(dim=0)
        hard = (
            torch.nn.functional.one_hot(
                membership.argmax(dim=-1),
                num_classes=layer.hyperedge_count,
            ).to(membership.dtype)
            * cache['active'].unsqueeze(-1).to(membership.dtype)
        )
        hard_fraction = (hard.sum(dim=1) / count).mean(dim=0)
        entropy = -(
            membership.clamp_min(1e-12).log() * membership
        ).sum(dim=-1)
        entropy = (
            (entropy * active).sum() / active.sum().clamp_min(1.0)
        )
        result = {
            f'{prefix}_overlap_alignment_loss': float(
                terms['overlap_alignment'].item()
            ),
            f'{prefix}_overlap_correlation': float(
                layer._candidate_overlap_correlation(
                    membership, cache['candidate'], cache['active']
                )
            ),
            f'{prefix}_membership_entropy': float(entropy.item()),
            f'{prefix}_hard_nonempty_hyperedge_count': float(
                (hard.sum(dim=1) > 0).float().sum(dim=-1).mean().item()
            ),
            f'{prefix}_hard_dominant_fraction': float(
                hard_fraction.max().item()
            ),
        }
        for index in range(layer.hyperedge_count):
            result[f'{prefix}_soft_mass_hyperedge_{index}'] = float(
                mass[index].item()
            )
            result[f'{prefix}_hard_fraction_hyperedge_{index}'] = float(
                hard_fraction[index].item()
            )
        return result

    def _train_structure_on_cache(
        self,
        *,
        prefix: str,
        layer,
        optimizer,
        parameters,
        cache,
        steps: int,
        batch_size: int,
        max_grad_norm: float,
        seed: int,
        balance_weight: float,
        entropy_weight: float,
        diversity_weight: float,
        overlap_weight: float,
    ) -> dict[str, float]:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        gradient_norms = []
        losses = []
        for _step in range(int(steps)):
            indices = torch.randint(
                0,
                cache['mcs'].shape[0],
                (min(int(batch_size), cache['mcs'].shape[0]),),
                generator=generator,
                device=self.device,
            )
            batch = self._slice_cache(cache, indices)
            terms = layer.structure_terms_from_embeddings(
                batch['mcs'], batch['ev'], batch['candidate'], batch['active']
            )
            loss = self._structure_loss(
                terms,
                balance_weight=balance_weight,
                entropy_weight=entropy_weight,
                diversity_weight=diversity_weight,
                overlap_weight=overlap_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                parameters, float(max_grad_norm)
            )
            optimizer.step()
            losses.append(float(loss.item()))
            gradient_norms.append(float(gradient_norm.item()))
        return {
            f'{prefix}_step_count': int(steps),
            f'{prefix}_loss_mean': float(np.mean(losses) if losses else 0.0),
            f'{prefix}_grad_norm_mean': float(
                np.mean(gradient_norms) if gradient_norms else 0.0
            ),
        }

    def pretrain_structure(
        self,
        snapshot_path: str | Path,
        *,
        train_count: int = 256,
        validation_count: int = 128,
        steps: int = 1000,
        batch_size: int = 128,
        max_grad_norm: float = 0.5,
        seed: int = 16016,
        balance_weight: float = 1e-3,
        entropy_weight: float = 1e-4,
        diversity_weight: float = 1e-4,
        overlap_weight: float = 1e-2,
    ) -> dict[str, float]:
        snapshots = np.load(Path(snapshot_path), allow_pickle=False)
        required = int(train_count + validation_count)
        if snapshots.shape[0] < required:
            raise ValueError(
                f'pretraining snapshot count {snapshots.shape[0]} < {required}'
            )
        rng = np.random.default_rng(int(seed))
        indices = rng.permutation(snapshots.shape[0])[:required]
        states = torch.as_tensor(
            snapshots[indices], dtype=torch.float32, device=self.device
        )
        modules = (
            (
                'actor', self.low_actor.graph_encoder,
                self.actor_structure_optimizer,
                self.actor_structure_parameters,
            ),
            (
                'critic', self.low_critic.graph_encoder,
                self.critic_structure_optimizer,
                self.critic_structure_parameters,
            ),
        )
        result: dict[str, float] = {
            'structure_pretraining_completed': 1,
            'structure_pretraining_train_snapshot_count': int(train_count),
            'structure_pretraining_validation_snapshot_count': int(
                validation_count
            ),
            'structure_pretraining_steps': int(steps),
        }
        for module_index, (prefix, encoder, optimizer, parameters) in enumerate(
            modules
        ):
            cache = self._cache_signed_embeddings(encoder, states)
            train_cache = {
                name: value[:train_count] for name, value in cache.items()
            }
            validation_cache = {
                name: value[train_count:] for name, value in cache.items()
            }
            result.update(self._structure_metrics(
                encoder.hypergraph, train_cache, f'{prefix}_pretrain_initial'
            ))
            result.update(self._train_structure_on_cache(
                prefix=f'{prefix}_pretrain',
                layer=encoder.hypergraph,
                optimizer=optimizer,
                parameters=parameters,
                cache=train_cache,
                steps=steps,
                batch_size=batch_size,
                max_grad_norm=max_grad_norm,
                seed=seed + module_index,
                balance_weight=balance_weight,
                entropy_weight=entropy_weight,
                diversity_weight=diversity_weight,
                overlap_weight=overlap_weight,
            ))
            result.update(self._structure_metrics(
                encoder.hypergraph, train_cache, f'{prefix}_pretrain_final'
            ))
            result.update(self._structure_metrics(
                encoder.hypergraph,
                validation_cache,
                f'{prefix}_pretrain_validation',
            ))
            del cache, train_cache, validation_cache
        self.structure_pretraining_metrics = result
        self.structure_pretrained = True
        return result

    @staticmethod
    def _unique_graph_states(low_buffer, max_samples: int) -> np.ndarray:
        transitions = list(low_buffer.transitions)
        if not transitions:
            return np.empty((0, V16_SELF_DIM), dtype=np.float32)
        candidate_indices = np.linspace(
            0, len(transitions) - 1,
            min(len(transitions), max(int(max_samples) * 4, int(max_samples))),
            dtype=np.int64,
        )
        seen: set[bytes] = set()
        states = []
        for index in candidate_indices:
            transition = transitions[int(index)]
            # A memory-optimized rollout stores the querying-MCS prefix on
            # each decision and interns the global graph suffix once.  The
            # structure auxiliary objective still requires the exact complete
            # policy state, so materialize it here before deduplication.  With
            # legacy unshared buffers this is a no-op.
            state = np.asarray(
                low_buffer._materialize_low_self_state(
                    transition.low_self_state, transition.shared_state_id
                ),
                dtype=np.float32,
            )
            key = state[1:].tobytes()
            if key in seen:
                continue
            seen.add(key)
            canonical = state.copy()
            canonical[0] = 0.0
            states.append(canonical)
            if len(states) >= int(max_samples):
                break
        return np.stack(states) if states else np.empty(
            (0, V16_SELF_DIM), dtype=np.float32
        )

    def alternating_structure_update(
        self,
        low_buffer,
        *,
        steps: int = 20,
        max_samples: int = 256,
        batch_size: int = 128,
        max_grad_norm: float = 0.5,
        seed: int = 16016,
        balance_weight: float = 1e-3,
        entropy_weight: float = 1e-4,
        diversity_weight: float = 1e-4,
        overlap_weight: float = 1e-2,
    ) -> dict[str, float]:
        states_np = self._unique_graph_states(low_buffer, max_samples)
        if not len(states_np):
            return {'structure_alternating_sample_count': 0}
        states = torch.as_tensor(
            states_np, dtype=torch.float32, device=self.device
        )
        result: dict[str, float] = {
            'structure_alternating_sample_count': int(states.shape[0]),
            'structure_alternating_steps': int(steps),
        }
        modules = (
            (
                'actor', self.low_actor.graph_encoder,
                self.actor_structure_optimizer,
                self.actor_structure_parameters,
            ),
            (
                'critic', self.low_critic.graph_encoder,
                self.critic_structure_optimizer,
                self.critic_structure_parameters,
            ),
        )
        for module_index, (prefix, encoder, optimizer, parameters) in enumerate(
            modules
        ):
            cache = self._cache_signed_embeddings(encoder, states)
            result.update(self._structure_metrics(
                encoder.hypergraph, cache, f'{prefix}_structure_pre_aux'
            ))
            result.update(self._train_structure_on_cache(
                prefix=f'{prefix}_structure_aux',
                layer=encoder.hypergraph,
                optimizer=optimizer,
                parameters=parameters,
                cache=cache,
                steps=steps,
                batch_size=batch_size,
                max_grad_norm=max_grad_norm,
                seed=seed + module_index,
                balance_weight=balance_weight,
                entropy_weight=entropy_weight,
                diversity_weight=diversity_weight,
                overlap_weight=overlap_weight,
            ))
            result.update(self._structure_metrics(
                encoder.hypergraph, cache, f'{prefix}_structure_post_aux'
            ))
            del cache
        return result

    def snapshot_structure_parameters(self):
        return {
            'actor': [p.detach().cpu().clone() for p in self.actor_structure_parameters],
            'critic': [p.detach().cpu().clone() for p in self.critic_structure_parameters],
        }

    def snapshot_ppo_component_parameters(self):
        return {
            'actor_signed': [
                p.detach().cpu().clone() for p in self.actor_signed_parameters
            ],
            'critic_signed': [
                p.detach().cpu().clone() for p in self.critic_signed_parameters
            ],
            'actor_message': [
                p.detach().cpu().clone() for p in self.actor_message_parameters
            ],
            'critic_message': [
                p.detach().cpu().clone() for p in self.critic_message_parameters
            ],
        }

    @staticmethod
    def _parameter_delta(parameters, before):
        squared = 0.0
        maximum = 0.0
        for parameter, reference in zip(parameters, before):
            difference = parameter.detach().cpu() - reference
            squared += float(difference.square().sum().item())
            maximum = max(maximum, float(difference.abs().max().item()))
        return squared ** 0.5, maximum

    def structure_parameter_deltas(self, snapshot, phase: str):
        actor_l2, actor_max = self._parameter_delta(
            self.actor_structure_parameters, snapshot['actor']
        )
        critic_l2, critic_max = self._parameter_delta(
            self.critic_structure_parameters, snapshot['critic']
        )
        return {
            f'actor_structure_{phase}_parameter_delta_l2': actor_l2,
            f'actor_structure_{phase}_parameter_delta_max_abs': actor_max,
            f'critic_structure_{phase}_parameter_delta_l2': critic_l2,
            f'critic_structure_{phase}_parameter_delta_max_abs': critic_max,
        }

    def ppo_component_parameter_deltas(self, snapshot):
        result = {}
        groups = {
            'actor_signed': self.actor_signed_parameters,
            'critic_signed': self.critic_signed_parameters,
            'actor_hypermessage': self.actor_message_parameters,
            'critic_hypermessage': self.critic_message_parameters,
        }
        for name, parameters in groups.items():
            reference_name = name.replace('hypermessage', 'message')
            l2, maximum = self._parameter_delta(
                parameters, snapshot[reference_name]
            )
            result[f'{name}_ppo_parameter_delta_l2'] = l2
            result[f'{name}_ppo_parameter_delta_max_abs'] = maximum
        return result

    def save(self, path, metadata=None):
        torch.save({
            'checkpoint_version': self.CHECKPOINT_VERSION,
            'architecture': self.ARCHITECTURE,
            'hidden_dim': self.hidden_dim,
            'graph_hidden_dim': self.graph_hidden_dim,
            'graph_layers': self.graph_layers,
            'attention_heads': self.attention_heads,
            'hyperedge_count': self.hyperedge_count,
            'membership_temperature': self.membership_temperature,
            'structure_lr': self.structure_lr,
            'structure_pretrained': self.structure_pretrained,
            'structure_pretraining_metrics': self.structure_pretraining_metrics,
            'original_global_state_dim': self.original_global_state_dim,
            'low_self_dim': self.low_self_dim,
            'low_candidate_dim': self.low_candidate_dim,
            'recharge_threshold_kwh': self.recharge_threshold_kwh,
            'battery_capacity_kwh': self.battery_capacity_kwh,
            'feature_schema': FEATURE_SCHEMA,
            'low_actor': self.low_actor.state_dict(),
            'low_critic': self.low_critic.state_dict(),
            'low_optimizer': self.low_optimizer.state_dict(),
            'low_critic_optimizer': self.low_critic_optimizer.state_dict(),
            'actor_structure_optimizer': self.actor_structure_optimizer.state_dict(),
            'critic_structure_optimizer': self.critic_structure_optimizer.state_dict(),
            'metadata': metadata or {},
        }, Path(path))

    def load(self, path, load_optimizers=False):
        checkpoint = torch.load(
            Path(path), map_location=self.device, weights_only=False
        )
        self._validate_checkpoint(checkpoint)
        self.low_actor.load_state_dict(checkpoint['low_actor'])
        self.low_critic.load_state_dict(checkpoint['low_critic'])
        self.structure_pretrained = bool(
            checkpoint.get('structure_pretrained', False)
        )
        self.structure_pretraining_metrics = dict(
            checkpoint.get('structure_pretraining_metrics', {})
        )
        if load_optimizers:
            self.low_optimizer.load_state_dict(checkpoint['low_optimizer'])
            self.low_critic_optimizer.load_state_dict(
                checkpoint['low_critic_optimizer']
            )
            self.actor_structure_optimizer.load_state_dict(
                checkpoint['actor_structure_optimizer']
            )
            self.critic_structure_optimizer.load_state_dict(
                checkpoint['critic_structure_optimizer']
            )
        return checkpoint.get('metadata', {})

    @classmethod
    def _validate_checkpoint(cls, checkpoint):
        if checkpoint.get('architecture') != cls.ARCHITECTURE:
            raise ValueError('checkpoint is not the alternating v16 model')
        if checkpoint.get('feature_schema') != FEATURE_SCHEMA:
            raise ValueError('v16 checkpoint feature schema mismatch')
        if int(checkpoint['low_self_dim']) != int(V16_SELF_DIM):
            raise ValueError('v16 checkpoint self-state width mismatch')
        if int(checkpoint['low_candidate_dim']) != int(V16_CANDIDATE_DIM):
            raise ValueError('v16 checkpoint candidate width mismatch')

    @classmethod
    def from_checkpoint(cls, path, device='cpu', load_optimizers=False):
        checkpoint = torch.load(
            Path(path), map_location='cpu', weights_only=False
        )
        cls._validate_checkpoint(checkpoint)
        agent = cls(
            checkpoint['original_global_state_dim'],
            checkpoint['hidden_dim'],
            checkpoint['graph_hidden_dim'],
            checkpoint['graph_layers'],
            checkpoint.get('attention_heads', 2),
            checkpoint.get('hyperedge_count', 3),
            checkpoint.get('membership_temperature', 0.7),
            structure_lr=checkpoint.get('structure_lr', 3e-4),
            recharge_threshold_kwh=checkpoint['recharge_threshold_kwh'],
            battery_capacity_kwh=checkpoint['battery_capacity_kwh'],
            device=device,
        )
        agent.low_actor.load_state_dict(checkpoint['low_actor'])
        agent.low_critic.load_state_dict(checkpoint['low_critic'])
        agent.structure_pretrained = bool(
            checkpoint.get('structure_pretrained', False)
        )
        agent.structure_pretraining_metrics = dict(
            checkpoint.get('structure_pretraining_metrics', {})
        )
        if load_optimizers:
            agent.low_optimizer.load_state_dict(checkpoint['low_optimizer'])
            agent.low_critic_optimizer.load_state_dict(
                checkpoint['low_critic_optimizer']
            )
            agent.actor_structure_optimizer.load_state_dict(
                checkpoint['actor_structure_optimizer']
            )
            agent.critic_structure_optimizer.load_state_dict(
                checkpoint['critic_structure_optimizer']
            )
        return agent, checkpoint.get('metadata', {})


__all__ = ['V16PretrainedAlternatingMAPPOAgent']

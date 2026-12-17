"""Fixed-threshold Low MAPPO agent for the v16 adaptive MCS hypergraph."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from config import MCS_BATTERY_CAPACITY, MCS_RECHARGE_THRESHOLD
from global_adaptive_hypergraph_v16 import (
    V16AdaptiveHypergraphActor,
    V16AdaptiveHypergraphCritic,
)
from observation_v16 import (
    FEATURE_SCHEMA,
    V16_CANDIDATE_DIM,
    V16_LAYOUT,
    V16_SELF_DIM,
)
from v15_signed_graph import V15SignedGraphMAPPOAgent


class _HypergraphGradientTelemetryAdam(torch.optim.Adam):
    """Adam with read-only gradient telemetry for one submodule.

    Gradients are sampled immediately before ``Adam.step``.  In the normal
    PPO path this is after global gradient clipping, so the recorded values
    are the gradients that the optimizer actually receives.  The telemetry
    has no effect on the optimizer state or parameter updates.
    """

    def __init__(self, params, *, telemetry_module, **kwargs):
        super().__init__(params, **kwargs)
        self._telemetry_module = telemetry_module
        self._telemetry_phase = 'unlabelled'
        self._telemetry: dict[str, dict[str, object]] = {}

    def reset_telemetry(self) -> None:
        self._telemetry = {}

    def set_telemetry_phase(self, phase: str) -> None:
        self._telemetry_phase = str(phase)

    def _gradient_vector(self) -> tuple[torch.Tensor, bool]:
        pieces = []
        finite = True
        for parameter in self._telemetry_module.parameters():
            if parameter.grad is None:
                pieces.append(torch.zeros(
                    parameter.numel(), dtype=torch.float32
                ))
                continue
            gradient = parameter.grad.detach().float().cpu().reshape(-1)
            finite = finite and bool(torch.isfinite(gradient).all().item())
            pieces.append(gradient)
        return torch.cat(pieces), finite

    def step(self, closure=None):
        vector, finite = self._gradient_vector()
        phase = self._telemetry_phase
        row = self._telemetry.setdefault(phase, {
            'norms': [],
            'finite_count': 0,
            'vector_sum': torch.zeros_like(vector),
        })
        row['norms'].append(float(torch.linalg.vector_norm(vector).item()))
        row['finite_count'] = int(row['finite_count']) + int(finite)
        row['vector_sum'].add_(vector)
        return super().step(closure=closure)

    def telemetry_metrics(self, prefix: str) -> dict[str, float]:
        result: dict[str, float] = {}
        mean_vectors: dict[str, torch.Tensor] = {}
        for phase in ('ppo', 'auxiliary'):
            row = self._telemetry.get(phase)
            norms = [] if row is None else list(row['norms'])
            count = len(norms)
            key = f'{prefix}_{phase}'
            result[f'{key}_gradient_step_count'] = int(count)
            result[f'{key}_grad_norm_mean'] = float(
                np.mean(norms) if norms else 0.0
            )
            result[f'{key}_grad_norm_min'] = float(
                np.min(norms) if norms else 0.0
            )
            result[f'{key}_grad_norm_max'] = float(
                np.max(norms) if norms else 0.0
            )
            result[f'{key}_zero_grad_step_fraction'] = float(
                np.mean(np.asarray(norms) <= 1e-12) if norms else 0.0
            )
            result[f'{key}_grad_finite_fraction'] = float(
                int(row['finite_count']) / count if count else 1.0
            )
            if count:
                mean_vectors[phase] = row['vector_sum'] / count

        cosine = 0.0
        ppo = mean_vectors.get('ppo')
        auxiliary = mean_vectors.get('auxiliary')
        if ppo is not None and auxiliary is not None:
            denominator = (
                torch.linalg.vector_norm(ppo)
                * torch.linalg.vector_norm(auxiliary)
            )
            if float(denominator.item()) > 1e-12:
                cosine = float(torch.dot(ppo, auxiliary).item()
                               / denominator.item())
        result[f'{prefix}_ppo_auxiliary_mean_grad_cosine'] = cosine
        return result


class V16AdaptiveHypergraphMAPPOAgent(V15SignedGraphMAPPOAgent):
    """V15 signed MAPPO plus independently learned Actor/Critic MCS hypergraphs."""

    CHECKPOINT_VERSION = 1
    ARCHITECTURE = (
        'v16_v15_signed_graph_plus_adaptive_latent_mcs_hypergraph_low_mappo'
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
        recharge_threshold_kwh: float = MCS_RECHARGE_THRESHOLD,
        battery_capacity_kwh: float = MCS_BATTERY_CAPACITY,
        device: str = 'cpu',
    ):
        self.device = torch.device(device)
        self.hidden_dim = int(hidden_dim)
        self.graph_hidden_dim = int(graph_hidden_dim)
        self.graph_layers = int(graph_layers)
        self.attention_heads = int(attention_heads)
        self.hyperedge_count = int(hyperedge_count)
        self.membership_temperature = float(membership_temperature)
        self.original_global_state_dim = int(original_global_state_dim)
        self.low_self_dim = int(V16_SELF_DIM)
        self.low_candidate_dim = int(V16_CANDIDATE_DIM)
        self.recharge_threshold_kwh = float(recharge_threshold_kwh)
        self.battery_capacity_kwh = float(battery_capacity_kwh)
        self.low_actor = V16AdaptiveHypergraphActor(
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        ).to(self.device)
        self.low_critic = V16AdaptiveHypergraphCritic(
            original_global_state_dim,
            hidden_dim,
            graph_hidden_dim,
            graph_layers,
            attention_heads,
            hyperedge_count,
            membership_temperature,
        ).to(self.device)
        self.low_optimizer = _HypergraphGradientTelemetryAdam(
            self.low_actor.parameters(),
            telemetry_module=self.low_actor.graph_encoder.hypergraph,
            lr=low_actor_lr,
        )
        self.low_critic_optimizer = _HypergraphGradientTelemetryAdam(
            self.low_critic.parameters(),
            telemetry_module=self.low_critic.graph_encoder.hypergraph,
            lr=low_critic_lr,
        )
        self.deterministic_low_actions = False

    def reset_hypergraph_gradient_telemetry(self) -> None:
        self.low_optimizer.reset_telemetry()
        self.low_critic_optimizer.reset_telemetry()

    def set_hypergraph_gradient_phase(self, phase: str) -> None:
        self.low_optimizer.set_telemetry_phase(phase)
        self.low_critic_optimizer.set_telemetry_phase(phase)

    def hypergraph_gradient_telemetry(self) -> dict[str, float]:
        result = self.low_optimizer.telemetry_metrics(
            'actor_hypergraph'
        )
        result.update(self.low_critic_optimizer.telemetry_metrics(
            'critic_hypergraph'
        ))
        return result

    def snapshot_hypergraph_parameters(self):
        return {
            'actor': [
                parameter.detach().cpu().clone()
                for parameter in
                self.low_actor.graph_encoder.hypergraph.parameters()
            ],
            'critic': [
                parameter.detach().cpu().clone()
                for parameter in
                self.low_critic.graph_encoder.hypergraph.parameters()
            ],
        }

    def hypergraph_parameter_update_diagnostics(
        self, snapshot, phase: str
    ) -> dict[str, float]:
        result = self._parameter_update_metrics(
            self.low_actor.graph_encoder.hypergraph,
            snapshot['actor'],
            f'actor_hypergraph_{phase}',
        )
        result.update(self._parameter_update_metrics(
            self.low_critic.graph_encoder.hypergraph,
            snapshot['critic'],
            f'critic_hypergraph_{phase}',
        ))
        return result

    def hypergraph_auxiliary_update(
        self,
        low_buffer,
        balance_weight: float = 1e-3,
        entropy_weight: float = 1e-4,
        diversity_weight: float = 1e-4,
        max_grad_norm: float = 0.5,
        max_samples: int = 128,
    ) -> dict[str, float]:
        """Apply a small anti-collapse step only to latent-hypergraph modules."""
        transitions = list(low_buffer.transitions)
        if not transitions:
            return {'hypergraph_auxiliary_sample_count': 0}
        sample_count = min(len(transitions), int(max_samples))
        indices = np.linspace(
            0, len(transitions) - 1, sample_count, dtype=np.int64
        )
        states = self._tensor(np.stack([
            transitions[int(index)].low_self_state for index in indices
        ]))

        result: dict[str, float] = {
            'hypergraph_auxiliary_sample_count': int(sample_count),
            'hypergraph_balance_weight': float(balance_weight),
            'hypergraph_entropy_weight': float(entropy_weight),
            'hypergraph_diversity_weight': float(diversity_weight),
        }
        modules = (
            ('actor', self.low_actor.graph_encoder, self.low_optimizer),
            ('critic', self.low_critic.graph_encoder, self.low_critic_optimizer),
        )
        for prefix, encoder, optimizer in modules:
            optimizer.zero_grad(set_to_none=True)
            terms = encoder.auxiliary_terms(states)
            loss = (
                float(balance_weight) * terms['balance']
                + float(entropy_weight) * terms['entropy']
                + float(diversity_weight) * terms['diversity']
            )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                encoder.hypergraph.parameters(), float(max_grad_norm)
            )
            optimizer.step()
            result.update({
                f'{prefix}_hypergraph_auxiliary_loss': float(loss.item()),
                f'{prefix}_hypergraph_balance_loss': float(
                    terms['balance'].item()
                ),
                f'{prefix}_hypergraph_entropy_loss': float(
                    terms['entropy'].item()
                ),
                f'{prefix}_hypergraph_diversity_loss': float(
                    terms['diversity'].item()
                ),
                f'{prefix}_hypergraph_auxiliary_grad_norm': float(
                    grad_norm.item()
                ),
            })
        return result

    @torch.no_grad()
    def hypergraph_counterfactual_diagnostics(
        self, low_buffer, max_samples: int = 256
    ) -> dict[str, float]:
        """Compare v16 with the same signed graph but no hypergraph update."""
        transitions = list(low_buffer.transitions)
        if not transitions:
            return {'hypergraph_counterfactual_sample_count': 0}
        sample_count = min(len(transitions), int(max_samples))
        indices = np.linspace(
            0, len(transitions) - 1, sample_count, dtype=np.int64
        )
        selected = [transitions[int(index)] for index in indices]
        self_states = self._tensor(np.stack([
            item.low_self_state for item in selected
        ]))
        candidates = self._tensor(np.stack([
            item.low_candidates for item in selected
        ]))
        masks = self._tensor(np.stack([
            item.low_mask for item in selected
        ]), dtype=torch.bool)
        actions = self._tensor(np.asarray([
            item.low_action for item in selected
        ]), dtype=torch.long)
        advantages = self._tensor(np.asarray([
            item.advantage for item in selected
        ]))
        returns = self._tensor(np.asarray([
            item.return_target for item in selected
        ]))
        global_states = self._tensor(np.stack([
            item.global_state for item in selected
        ]))

        full_distribution = self.low_actor.distribution(
            self_states, candidates, masks
        )
        full_values = self.low_values(
            global_states, self_states, candidates, masks
        )
        actor_encoder = self.low_actor.graph_encoder
        critic_encoder = self.low_critic.graph_encoder
        actor_encoder.set_hypergraph_enabled(False)
        critic_encoder.set_hypergraph_enabled(False)
        try:
            ablated_distribution = self.low_actor.distribution(
                self_states, candidates, masks
            )
            ablated_values = self.low_values(
                global_states, self_states, candidates, masks
            )
        finally:
            actor_encoder.set_hypergraph_enabled(True)
            critic_encoder.set_hypergraph_enabled(True)

        full_prob = full_distribution.probs
        ablated_prob = ablated_distribution.probs
        midpoint = 0.5 * (full_prob + ablated_prob)
        epsilon = torch.finfo(full_prob.dtype).eps
        js_divergence = 0.5 * (
            (full_prob * (
                full_prob.clamp_min(epsilon).log()
                - midpoint.clamp_min(epsilon).log()
            )).sum(dim=-1)
            + (ablated_prob * (
                ablated_prob.clamp_min(epsilon).log()
                - midpoint.clamp_min(epsilon).log()
            )).sum(dim=-1)
        )
        full_selected = full_prob.gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)
        ablated_selected = ablated_prob.gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)
        normalized_advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)
        full_mse = torch.mean((full_values - returns) ** 2)
        ablated_mse = torch.mean((ablated_values - returns) ** 2)
        return {
            'hypergraph_counterfactual_sample_count': int(sample_count),
            'actor_hypergraph_ablation_js_divergence': float(
                js_divergence.mean().item()
            ),
            'actor_hypergraph_ablation_top1_flip_rate': float((
                full_prob.argmax(dim=-1) != ablated_prob.argmax(dim=-1)
            ).float().mean().item()),
            'actor_hypergraph_selected_probability_gain': float((
                full_selected - ablated_selected
            ).mean().item()),
            'actor_hypergraph_advantage_alignment': float((
                normalized_advantages * (
                    full_selected.clamp_min(epsilon).log()
                    - ablated_selected.clamp_min(epsilon).log()
                )
            ).mean().item()),
            'critic_hypergraph_value_mae': float(
                torch.mean(torch.abs(full_values - ablated_values)).item()
            ),
            'critic_hypergraph_mse_gain': float(
                (ablated_mse - full_mse).item()
            ),
        }

    def pop_training_diagnostics(self):
        actor_graph_grad, actor_graph_finite = self._gradient_norm(
            self.low_actor.graph_encoder
        )
        critic_graph_grad, critic_graph_finite = self._gradient_norm(
            self.low_critic.graph_encoder
        )
        actor_hyper_grad, actor_hyper_finite = self._gradient_norm(
            self.low_actor.graph_encoder.hypergraph
        )
        critic_hyper_grad, critic_hyper_finite = self._gradient_norm(
            self.low_critic.graph_encoder.hypergraph
        )
        result = self.low_actor.pop_diagnostics()
        result.update(self.low_critic.graph_encoder.pop_diagnostics(
            'critic_graph'
        ))
        result.update({
            # These residual gradients are inspected after the separate
            # auxiliary optimizer step.  Explicit names prevent them from
            # being mistaken for PPO gradients; the phase-wise telemetry
            # above is the authoritative gradient record.
            'actor_graph_post_aux_residual_grad_norm': float(actor_graph_grad),
            'critic_graph_post_aux_residual_grad_norm': float(critic_graph_grad),
            'actor_graph_post_aux_residual_grad_finite': int(actor_graph_finite),
            'critic_graph_post_aux_residual_grad_finite': int(critic_graph_finite),
            'actor_hypergraph_post_aux_residual_grad_norm': float(actor_hyper_grad),
            'critic_hypergraph_post_aux_residual_grad_norm': float(critic_hyper_grad),
            'actor_hypergraph_post_aux_residual_grad_finite': int(actor_hyper_finite),
            'critic_hypergraph_post_aux_residual_grad_finite': int(critic_hyper_finite),
            'actor_graph_parameter_count': int(sum(
                parameter.numel()
                for parameter in self.low_actor.graph_encoder.parameters()
            )),
            'critic_graph_parameter_count': int(sum(
                parameter.numel()
                for parameter in self.low_critic.graph_encoder.parameters()
            )),
            'actor_hypergraph_parameter_count': int(sum(
                parameter.numel()
                for parameter in self.low_actor.graph_encoder.hypergraph.parameters()
            )),
            'critic_hypergraph_parameter_count': int(sum(
                parameter.numel()
                for parameter in self.low_critic.graph_encoder.hypergraph.parameters()
            )),
            'v16_graph_state_dim': int(V16_LAYOUT.graph_dim),
            'v16_policy_self_dim': int(V16_SELF_DIM),
            'v16_policy_candidate_dim': int(V16_CANDIDATE_DIM),
            'v16_latent_hyperedge_count': int(self.hyperedge_count),
            'v16_membership_temperature': float(
                self.membership_temperature
            ),
        })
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
            'metadata': metadata or {},
        }, Path(path))

    @classmethod
    def _validate_checkpoint(cls, checkpoint):
        if checkpoint.get('architecture') != cls.ARCHITECTURE:
            raise ValueError('checkpoint is not a v16 adaptive MCS hypergraph')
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
            recharge_threshold_kwh=checkpoint[
                'recharge_threshold_kwh'
            ],
            battery_capacity_kwh=checkpoint['battery_capacity_kwh'],
            device=device,
        )
        agent.low_actor.load_state_dict(checkpoint['low_actor'])
        agent.low_critic.load_state_dict(checkpoint['low_critic'])
        if load_optimizers:
            agent.low_optimizer.load_state_dict(checkpoint['low_optimizer'])
            agent.low_critic_optimizer.load_state_dict(
                checkpoint['low_critic_optimizer']
            )
        return agent, checkpoint.get('metadata', {})


__all__ = ['V16AdaptiveHypergraphMAPPOAgent']

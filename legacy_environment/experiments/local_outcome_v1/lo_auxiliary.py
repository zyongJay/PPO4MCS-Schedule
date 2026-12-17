"""Loss-only auxiliary objectives; no Actor, reward, or graph changes."""
import math
import torch
from torch.nn import functional as F


LEGACY_OBJECTIVE = 'service_credit_brier_v1'
UTILITY_OBJECTIVE = 'action_utility_v1'
OBJECTIVES = (LEGACY_OBJECTIVE, UTILITY_OBJECTIVE)
UTILITY_CONTRACT = {
    'version': UTILITY_OBJECTIVE,
    'target': '(same_Serve_discounted_actual_mc_return - rollout_old_value) / utility_scale',
    'prediction': 'existing_Actor_selected_action_raw_logit',
    'loss': 'Huber; detached fixed targets; selected legal actions only',
    'endpoint': 'closed_Serve_or_completed_finite_episode; incomplete_open_Serve_masked',
    'rank_loss': False,
}


def objective(cfg):
    # Historical/other experiment configs without this field retain their loss.
    name = getattr(cfg, 'auxiliary_objective', LEGACY_OBJECTIVE)
    if name not in OBJECTIVES:
        raise ValueError('Unknown auxiliary objective: ' + str(name))
    return name


def validate(cfg):
    objective(cfg)
    coefficient = float(cfg.success_coef)  # Keep the existing .1 coefficient/CLI.
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError('Invalid auxiliary coefficient')
    for key in ('utility_scale', 'utility_huber_delta'):
        value = float(getattr(cfg, key, 1.))
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid auxiliary setting: ' + key)


def fields(cfg):
    return ('utility_target', 'utility_mask') if objective(cfg) == UTILITY_OBJECTIVE else (
        'success_target', 'success_mask')


def errors(logits, legacy_success_logits, batch, cfg):
    """Per-observed-action errors, leaving minibatch normalization to PPO.

    Targets are frozen rollout scalars, not current Critic predictions or the
    subsequently normalized PPO advantages. No labels on unchosen candidates.
    """
    target_key, mask_key = fields(cfg)
    observed = batch[mask_key]
    if not batch['mask'].gather(1, batch['action'][:, None]).all():
        raise ValueError('Auxiliary label on an illegal selected action')
    predictions = logits if objective(cfg) == UTILITY_OBJECTIVE else legacy_success_logits
    chosen = predictions.gather(1, batch['action'][:, None]).squeeze(1)[observed]
    target = batch[target_key][observed].detach()
    if not torch.isfinite(target).all():
        raise ValueError('Nonfinite auxiliary target')
    if objective(cfg) == UTILITY_OBJECTIVE:
        return F.huber_loss(chosen, target, reduction='none', delta=cfg.utility_huber_delta)
    return (chosen.sigmoid() - target).square()

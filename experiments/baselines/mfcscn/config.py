"""Paper settings and explicit adaptation choices; no dependency on old PPO."""
from dataclasses import asdict, dataclass

TEST_SEEDS = tuple(range(4100, 4200))
VALIDATION_SEEDS = tuple(range(4000, 4016))
VERSION = 'mfcscn-lppo-v1'


@dataclass(frozen=True)
class Config:
    episodes: int = 1500
    seed: int = 42
    max_steps: int = 200
    history_steps: int = 6
    forecast_horizon: int = 2
    grid_size: int = 5
    hidden: int = 64
    learning_rate: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    rollout_steps: int = 2048
    minibatch: int = 64
    epochs: int = 10
    entropy_coef: float = 0.
    value_coef: float = .5
    max_grad_norm: float = .5
    eval_every: int = 50
    checkpoint_every: int = 100
    torch_threads: int = 1

    def validate(self):
        for key in ('episodes', 'max_steps', 'history_steps', 'forecast_horizon',
                    'grid_size', 'hidden', 'rollout_steps', 'minibatch', 'epochs',
                    'eval_every', 'checkpoint_every', 'torch_threads'):
            if getattr(self, key) <= 0:
                raise ValueError('Nonpositive config: ' + key)
        if self.max_steps > 200 or self.forecast_horizon >= self.max_steps:
            raise ValueError('Invalid scene/forecast horizon')
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError('Invalid discounts')
        if not 0 < self.clip < 1 or self.learning_rate <= 0 or self.max_grad_norm <= 0:
            raise ValueError('Invalid PPO optimizer settings')
        if self.entropy_coef < 0 or self.value_coef < 0:
            raise ValueError('Negative loss coefficient')
        seeds = set(range(self.seed, self.seed + self.episodes))
        if self.seed < 0 or seeds.intersection((*TEST_SEEDS, *VALIDATION_SEEDS)):
            raise ValueError('Training may not use validation/test scenes')
        return self

    def asdict(self):
        return asdict(self)

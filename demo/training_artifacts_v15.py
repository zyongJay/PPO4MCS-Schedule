"""Output layout only: isolate checkpoints and suffix per-run reports."""
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class TrainingArtifacts:
    output_dir: Path
    checkpoint_dir: Path
    log_path: Path
    config_path: Path
    curve_path: Path
    rollout_path: Path


def resolve_training_artifacts(output_dir, checkpoint_dir=None, suffix=''):
    if suffix and re.fullmatch(r'_[A-Za-z0-9][A-Za-z0-9_-]*', suffix) is None:
        raise ValueError('artifact suffix must start with _ and contain only letters, digits, _ or -')
    output = Path(output_dir).expanduser().resolve()
    checkpoints = Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir else output
    return TrainingArtifacts(output, checkpoints,
        output / f'training_log{suffix}.csv', output / f'training_config{suffix}.json',
        output / f'convergence_curves{suffix}.png', output / f'low_option_rollout{suffix}.csv')


def ensure_fresh_artifacts(paths):
    """Old, differently named reports in the same parent are not this run."""
    reports = (paths.log_path, paths.config_path, paths.curve_path, paths.rollout_path)
    if any(path.exists() for path in reports) or any(paths.checkpoint_dir.glob('*.pt')):
        raise ValueError('selected output artifacts/checkpoints already exist; use --resume or a new layout')

"""Fresh unmasked lambda=0 run using the frozen XOR-Attention PPO-only trainer."""
import argparse
from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
variant = importlib.import_module('experiments.xor-attention.withprior_ppo_only.runtime')
base = importlib.import_module('experiments.xor-attention.train')
_base_validate = base.validate_config
_base_source_hashes = base.source_hashes


@dataclass
class Config(base.Config):
    edge_coef: float = 0.
    raw_feature_mask: str = variant.FEATURE_MASK
    feature_mask_version: str = variant.FEATURE_MODE


def validate_config(cfg):
    _base_validate(cfg)
    variant.require_enabled_counts()
    if (cfg.edge_coef != 0 or cfg.raw_feature_mask != variant.FEATURE_MASK
            or cfg.feature_mask_version != variant.FEATURE_MODE):
        raise ValueError('Require lambda=0 and all four neighborhood counts enabled')
    used = set(range(cfg.seed, cfg.seed + cfg.episodes))
    used.update(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count))
    if used.intersection(range(4100, 4200)):
        raise ValueError('Reserve fixed test seeds4100..4199')


def source_hashes():
    hashes = _base_source_hashes()
    for path in sorted(variant.HERE.glob('*.py')):
        hashes[str(path.relative_to(variant.ROOT))] = base.sha256(path)
    return dict(sorted(hashes.items()))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output-dir', type=Path, default=variant.OUTPUT)
    options, _ = parser.parse_known_args(argv)
    output = options.output_dir.resolve()
    if output.is_relative_to(variant.ROOT) and not output.is_relative_to(variant.OUTPUT):
        raise ValueError('Keep repository outputs inside results/withprior_ppo_only')
    if not any(arg == '--output-dir' or arg.startswith('--output-dir=') for arg in argv):
        argv = ['--output-dir', str(variant.OUTPUT), *argv]
    # No observation/count patch: only bind the isolated config and run identity.
    with patch.multiple(base, Config=Config, Agent=variant.Agent,
                        validate_config=validate_config, source_hashes=source_hashes):
        return base.main(argv)


if __name__ == '__main__':
    main()

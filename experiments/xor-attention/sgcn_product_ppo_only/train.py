"""Product-route-only control around the frozen PPO training loop."""
import argparse
from dataclasses import dataclass, replace
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
runtime = importlib.import_module('experiments.xor-attention.sgcn_product_ppo_only.runtime')
base = importlib.import_module('experiments.xor-attention.train')
AGGREGATION_CONFIG = importlib.import_module(
    'experiments.xor-attention.sgcn_product_ppo_only.encoder').AGGREGATION_CONFIG
_validate = base.validate_config
_source_hashes = base.source_hashes


@dataclass
class Config(base.Config):
    model: str = runtime.MODEL
    edge_coef: float = 0.
    raw_feature_mask: str = runtime.FEATURE_MASK
    feature_mask_version: str = runtime.FEATURE_MODE
    routing_rule: str = runtime.ROUTING


def validate_config(cfg):
    _validate(replace(cfg, model='xor_attention'))
    runtime.require_enabled_counts()
    if (cfg.model != runtime.MODEL or cfg.routing_rule != runtime.ROUTING
            or cfg.edge_coef != 0 or cfg.raw_feature_mask != runtime.FEATURE_MASK
            or cfg.feature_mask_version != runtime.FEATURE_MODE):
        raise ValueError('Require sign-product routing, all counts enabled and no auxiliary')
    used = set(range(cfg.seed, cfg.seed + cfg.episodes))
    used.update(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count))
    if used.intersection(range(4100, 4200)):
        raise ValueError('Reserve fixed test seeds4100..4199')


def source_hashes():
    hashes = _source_hashes()
    files = set(runtime.HERE.glob('*.py'))
    files.add(Path(runtime.control.__file__).resolve())
    for path in sorted(files):
        hashes[str(path.relative_to(runtime.ROOT))] = base.sha256(path)
    return dict(sorted(hashes.items()))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output-dir', type=Path, default=runtime.OUTPUT)
    options, _ = parser.parse_known_args(argv)
    output = options.output_dir.resolve()
    if output.is_relative_to(runtime.ROOT) and not output.is_relative_to(runtime.OUTPUT):
        raise ValueError('Keep repository outputs inside results/sgcn_product_ppo_only')
    if not any(arg == '--output-dir' or arg.startswith('--output-dir=') for arg in argv):
        argv = ['--output-dir', str(runtime.OUTPUT), *argv]
    with patch.multiple(base, Config=Config, Agent=runtime.Agent, validate_config=validate_config,
                        source_hashes=source_hashes, AGGREGATION_CONFIG=AGGREGATION_CONFIG):
        return base.main(argv)


if __name__ == '__main__':
    main()

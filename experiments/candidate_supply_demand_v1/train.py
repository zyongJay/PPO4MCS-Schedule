"""Train1500 from scratch: new Actor readout, unchanged XOR/reward/PPO/Critic."""
import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
runtime = importlib.import_module('experiments.candidate_supply_demand_v1.runtime')
base = importlib.import_module('experiments.xor-attention.train')
from experiments.candidate_supply_demand_v1.model import READOUT_CONFIG
from experiments.candidate_supply_demand_v1.ppo import update, configure_audit

AGGREGATION_CONFIG = deepcopy(base.AGGREGATION_CONFIG)
AGGREGATION_CONFIG['readout'] = READOUT_CONFIG
_validate, _hashes = base.validate_config, base.source_hashes


@dataclass
class Config(base.Config):
    model: str = runtime.MODEL
    edge_coef: float = 0.
    raw_feature_mask: str = runtime.FEATURE_MASK
    feature_mask_version: str = runtime.FEATURE_MODE
    readout_version: str = 'candidate_supply_demand_v1'


def validate_config(cfg):
    _validate(replace(cfg, model='xor_attention'))
    runtime.require_enabled_counts()
    if (cfg.model != runtime.MODEL or cfg.readout_version != READOUT_CONFIG['version']
            or cfg.edge_coef != 0 or cfg.raw_feature_mask != runtime.FEATURE_MASK
            or cfg.feature_mask_version != runtime.FEATURE_MODE):
        raise ValueError('Require candidate readout, native counts and PPO-only')
    used = set(range(cfg.seed, cfg.seed + cfg.episodes))
    used.update(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_count))
    if used.intersection(range(4100, 4200)) or used.intersection(range(6000, 6200)):
        raise ValueError('Reserve test seeds4100..4199 and6000..6199')


def source_hashes():
    hashes = _hashes()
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
        raise ValueError('Keep results inside candidate_supply_demand_v1/results/xor_attention')
    if not any(arg == '--output-dir' or arg.startswith('--output-dir=') for arg in argv):
        argv = ['--output-dir', str(runtime.OUTPUT), *argv]
    configure_audit(output / 'numerical_replay_checks.jsonl')
    with patch.multiple(base, Config=Config, Agent=runtime.Agent, validate_config=validate_config,
                        source_hashes=source_hashes, AGGREGATION_CONFIG=AGGREGATION_CONFIG, update=update):
        return base.main(argv)


if __name__ == '__main__':
    main()

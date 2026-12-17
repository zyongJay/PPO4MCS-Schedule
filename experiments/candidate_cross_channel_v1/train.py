"""Fresh cross-channel Actor; reuse accelerated local_outcome_v1 PPO entry."""
import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.candidate_supply_demand_v1 import train as parent
from experiments.candidate_cross_channel_v1 import runtime
from experiments.candidate_cross_channel_v1.model import READOUT_CONFIG

base = parent.base
AGGREGATION_CONFIG = deepcopy(parent.AGGREGATION_CONFIG)
AGGREGATION_CONFIG['readout'] = READOUT_CONFIG


@dataclass
class Config(parent.Config):
    model: str = runtime.MODEL
    readout_version: str = READOUT_CONFIG['version']


def validate_config(cfg):
    parent.validate_config(replace(cfg, model=runtime.control.MODEL,
                                   readout_version=parent.READOUT_CONFIG['version']))
    runtime.require_config(asdict(cfg))


def source_hashes():
    hashes = parent.source_hashes()
    for path in sorted(runtime.HERE.glob('*.py')):
        hashes[str(path.relative_to(runtime.ROOT))] = base.sha256(path)
    return dict(sorted(hashes.items()))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output-dir', type=Path, default=runtime.OUTPUT)
    options, _ = parser.parse_known_args(argv)
    output = options.output_dir.resolve()
    if output.is_relative_to(runtime.ROOT) and not output.is_relative_to(runtime.OUTPUT):
        raise ValueError('Keep results inside candidate_cross_channel_v1/results/xor_attention')
    if not any(arg == '--output-dir' or arg.startswith('--output-dir=') for arg in argv):
        argv = ['--output-dir', str(runtime.OUTPUT), *argv]
    parent.configure_audit(output / 'numerical_replay_checks.jsonl')
    with patch.multiple(base, Config=Config, Agent=runtime.Agent, validate_config=validate_config,
                        source_hashes=source_hashes, AGGREGATION_CONFIG=AGGREGATION_CONFIG,
                        update=parent.update):
        return base.main(argv)


if __name__ == '__main__':
    main()

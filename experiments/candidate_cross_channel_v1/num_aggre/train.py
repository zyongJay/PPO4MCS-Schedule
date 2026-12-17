"""Scoped configurable-depth binding into the unchanged native PPO loop."""
import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sys
from unittest.mock import patch

from experiments.candidate_cross_channel_v1 import train as native
from . import runtime
from .model import READOUT_VERSION, readout_config

base = native.base


@dataclass
class Config(native.Config):
    num_aggre: int = 2
    readout_version: str = READOUT_VERSION


def validate_config(cfg):
    runtime.require_config(asdict(cfg))
    native.validate_config(replace(cfg, readout_version='candidate_cross_channel_v1'))


def aggregation_config(num_aggre):
    result = deepcopy(native.AGGREGATION_CONFIG)
    result.update(layers=num_aggre, additional_parameters_per_encoder=1024*num_aggre)
    result['readout'] = readout_config(num_aggre)
    return result


def source_hashes():
    hashes = native.source_hashes()
    for path in sorted(runtime.HERE.glob('*.py')):
        hashes[str(path.relative_to(runtime.ROOT))] = base.sha256(path)
    return dict(sorted(hashes.items()))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-aggre', type=int)
    parser.add_argument('--resume', type=Path)
    options, _ = parser.parse_known_args(argv)
    if not options.output_dir.resolve().is_relative_to(runtime.OUTPUT):
        raise ValueError('Keep depth results inside extended_results/num_aggre_comp')
    checkpoint_depth = None
    if options.resume:
        checkpoint_depth = runtime.read_checkpoint(options.resume)['metadata']['config']['num_aggre']
    num_aggre = options.num_aggre if options.num_aggre is not None else checkpoint_depth or 2
    if checkpoint_depth is not None and checkpoint_depth != num_aggre:
        raise ValueError('Resume cannot change graph depth')
    runtime.require_depth(num_aggre)

    class RunAgent(runtime.Agent):
        def __init__(self, model=runtime.MODEL, device='cpu', actor_lr=3e-4,
                     critic_lr=5e-4, num_aggre=num_aggre):
            super().__init__(model, device, actor_lr, critic_lr, num_aggre=num_aggre)

    native.parent.configure_audit(options.output_dir.resolve() / 'numerical_replay_checks.jsonl')
    with patch.multiple(base, Config=Config, Agent=RunAgent, validate_config=validate_config,
                        source_hashes=source_hashes, AGGREGATION_CONFIG=aggregation_config(num_aggre),
                        update=native.parent.update):
        return base.main(argv)


if __name__ == '__main__':
    main()

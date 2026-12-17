"""Fresh1500 product routing; same cross-channel decoder/reward/accelerated PPO."""
import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.candidate_cross_channel_v1 import train as parent
from experiments.candidate_cross_channel_v1.product_attention import runtime

base = parent.base
AGGREGATION_CONFIG = deepcopy(parent.AGGREGATION_CONFIG)
AGGREGATION_CONFIG.update(
    version='candidate_cross_channel_product_attention_v1',
    routing='positive_preserves_B_U_negative_switches_B_U',
    keys_and_values='sign_product_routed_source_channel;values_are_unprojected_32d_states')


@dataclass
class Config(parent.Config):
    model: str = runtime.MODEL
    routing_rule: str = runtime.ROUTING


def validate_config(cfg):
    parent.validate_config(replace(cfg, model=runtime.control.MODEL))
    runtime.require_config(asdict(cfg))


def source_hashes():
    hashes = parent.source_hashes()
    files = set(runtime.HERE.glob('*.py'))
    # The reused, tested product-route kernel is nested outside parent globs.
    files.add(Path(runtime.routing.__file__).resolve())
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
        raise ValueError('Keep outputs inside candidate_cross_channel_v1/results/product_attention')
    if not any(arg == '--output-dir' or arg.startswith('--output-dir=') for arg in argv):
        argv = ['--output-dir', str(runtime.OUTPUT), *argv]
    parent.parent.configure_audit(output / 'numerical_replay_checks.jsonl')
    with patch.multiple(base, Config=Config, Agent=runtime.Agent, validate_config=validate_config,
                        source_hashes=source_hashes, AGGREGATION_CONFIG=AGGREGATION_CONFIG,
                        update=parent.parent.update):
        return base.main(argv)


if __name__ == '__main__':
    main()

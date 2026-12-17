"""Report/checkpoint routing with a mocked collector: no simulation/training."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from trainer_v15_xorsgcn import main, parse_args, resolve_model_args, FixedHighSummary
from rollout_v15_xorsgcn import XorSGCNRolloutBuffer
from training_artifacts_v15 import resolve_training_artifacts, ensure_fresh_artifacts
from test_v15_gcn_fresh import seed_audit
from world import World


def empty_collection(agent, args, episode):
    row = dict(episode=episode, scenario_seed=args.seed + episode - 1,
        avg_low_reward=0., low_episode_return_per_mcs=0., charge_success_rate=.8,
        avg_ev_charging_delay_min=5., total_ev_charging_profit=100.,
        total_ev_charging_net_profit=90., avg_mcs_profit=10.)
    return row, FixedHighSummary(), XorSGCNRolloutBuffer(
        share_low_graph_snapshots=True, low_self_state_shared_prefix_dim=1)


class ArtifactChecks(unittest.TestCase):
    def test_default_layout_and_suffix_validation(self):
        paths = resolve_training_artifacts('/tmp/example-output')
        self.assertEqual(paths.log_path.name, 'training_log.csv')
        self.assertEqual(paths.checkpoint_dir, paths.output_dir)
        for suffix in ('../bad', '/bad', '_../../bad', '32dim', '_'):
            with self.assertRaises(ValueError):
                resolve_training_artifacts('/tmp/example-output', suffix=suffix)
        paths = resolve_training_artifacts('/tmp/example-output', '/tmp/example-output/32dim', '_32dim')
        self.assertEqual(paths.config_path.name, 'training_config_32dim.json')
        self.assertEqual(paths.curve_path.name, 'convergence_curves_32dim.png')
        self.assertEqual(paths.rollout_path.name, 'low_option_rollout_32dim.csv')

    def test_explicit_original_directory_is_not_redirected(self):
        args, _ = parse_args(['--output-dir', '/srv/AI_projects/zyongjay/PPO_v10/training_results_v15_xorsgcn',
            '--checkpoint-dir', '/srv/AI_projects/zyongjay/PPO_v10/training_results_v15_xorsgcn/32dim',
            '--artifact-suffix', '_32dim'])
        resolve_model_args(args)
        self.assertTrue(args.output_dir_explicit)
        self.assertEqual(args.output_dir.name, 'training_results_v15_xorsgcn')
        self.assertEqual(args.graph_hidden_dim, 32)

    def test_actual_main_routes_best_latest_periodic_reports_and_resume_without_touching_old_files(self):
        with tempfile.TemporaryDirectory(prefix='xor-artifact-layout-') as tmp:
            root = Path(tmp)
            old = {root / name: b'historical-content' for name in (
                'best_model.pt', 'latest_model.pt', 'training_log.csv',
                'training_config.json', 'convergence_curves.png')}
            for path, data in old.items():
                path.write_bytes(data)
            options = ['--output-dir', tmp, '--checkpoint-dir', str(root / '32dim'),
                '--artifact-suffix', '_32dim', '--node-features', 'optimized', '--graph-hidden-dim', '32',
                '--device', 'cpu', '--episodes', '40', '--episodes-per-update', '40',
                '--checkpoint-every', '40']
            with patch.object(World, '__init__', side_effect=AssertionError('No simulation allowed')), \
                    patch('trainer_v15_xorsgcn.collect_episode', side_effect=empty_collection), \
                    patch('trainer_v15_xorsgcn.memory_efficient_ppo_update', return_value={}):
                main(options)
                for name in ('best_model.pt', 'latest_model.pt', 'model_episode_40.pt'):
                    self.assertTrue((root / '32dim' / name).is_file())
                self.assertGreater((root / 'convergence_curves_32dim.png').stat().st_size, 1000)
                config = json.loads((root / 'training_config_32dim.json').read_text())
                self.assertEqual(config['checkpoint_dir'], str(root / '32dim'))
                self.assertEqual(config['training_log_path'], str(root / 'training_log_32dim.csv'))
                saved = torch.load(root / '32dim/latest_model.pt', weights_only=False)
                self.assertEqual(saved['metadata']['config'], config)
                self.assertEqual(saved['graph_hidden_dim'], 32)
                audit = seed_audit(root / '32dim/latest_model.pt', [3000])
                self.assertEqual(audit['training_episode_count'], 40)
                with self.assertRaises(ValueError):
                    seed_audit(root / '32dim/latest_model.pt', [42])
                with self.assertRaises(ValueError):
                    main(options)
                main([*options, '--episodes', '1', '--episodes-per-update', '1',
                      '--resume', str(root / '32dim/latest_model.pt')])
            with (root / 'training_log_32dim.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(r['episode']) for r in rows], list(range(1, 42)))
            self.assertTrue((root / '32dim/model_episode_41.pt').exists())
            for path, data in old.items():
                self.assertEqual(path.read_bytes(), data)


if __name__ == '__main__':
    unittest.main()

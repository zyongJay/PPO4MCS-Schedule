"""Launcher must reuse the predictor and train only the new RL module."""
from contextlib import redirect_stdout
import io
import json
import unittest
from ..launch import main


class PipelineTests(unittest.TestCase):
    def test_formal_dry_run_has_no_collection_or_predictor_fit(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            main(['--dry-run'])
        plan = json.loads(stream.getvalue())
        self.assertFalse(plan['predictor_training'])
        self.assertIn('experiments.baselines.mfcscn.train', plan['command'])
        self.assertEqual(plan['config']['episodes'], 1500)
        self.assertEqual(plan['config']['auxiliary_objective'], 'none')


if __name__ == '__main__':
    unittest.main()

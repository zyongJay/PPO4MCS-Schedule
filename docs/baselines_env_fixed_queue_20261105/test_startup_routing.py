"""Regression: CUDA device names must resolve to each model's gpu_output."""
import unittest
from common import PLAN,command,startup_output


class StartupRoutingTests(unittest.TestCase):
    def test_all_five_cuda_commands_use_gpu_directories(self):
        for job in PLAN['jobs']:
            with self.subTest(model=job['key']):
                args=command(job,mode='startup',device='cuda',forecaster='/tmp/forecast')
                self.assertEqual(args[args.index('--output-dir')+1],job['gpu_output'])
                self.assertEqual(args[args.index('--device')+1],'cuda')
                self.assertEqual(startup_output(job,'cuda'),job['gpu_output'])

    def test_cpu_paths_and_formal_paths_remain_separate(self):
        for job in PLAN['jobs']:
            with self.subTest(model=job['key']):
                args=command(job,mode='startup',device='cpu',forecaster='/tmp/forecast')
                self.assertEqual(args[args.index('--output-dir')+1],job['cpu_output'])
                full=command(job,forecaster='/tmp/forecast')
                self.assertEqual(full[full.index('--output-dir')+1],job['output'])
                self.assertEqual(full[full.index('--episodes')+1],'1500')
                self.assertNotEqual(job['cpu_output'],job['gpu_output'])
                self.assertNotEqual(job['gpu_output'],job['output'])

    def test_unknown_device_is_rejected(self):
        with self.assertRaises(ValueError):startup_output(PLAN['jobs'][0],'gpu')


if __name__=='__main__':unittest.main(verbosity=2)

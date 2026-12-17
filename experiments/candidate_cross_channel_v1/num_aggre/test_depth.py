"""Depth semantics, native equivalence, RNG isolation and checkpoint inference."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from experiments.candidate_cross_channel_v1 import runtime as native, train as native_train
from experiments.candidate_supply_demand_v1.evaluation import evaluate as protocol
from . import runtime, train, inference
from lo_env import Engine
from xa_encoder import XorAttentionLayer


class DepthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.original = native.Agent()
        self.native_rng = torch.get_rng_state().clone()

    def agent(self, depth):
        torch.manual_seed(42)
        return runtime.Agent(num_aggre=depth)

    def tensors(self, seed=42):
        prepared = Engine(seed, 200, train.Config().reward).prepare(self.original, greedy=True)
        tensor = lambda xs: torch.as_tensor(np.asarray(xs), dtype=torch.float32)
        n = len(prepared.observations)
        return (tensor([o['low_self_state'] for o in prepared.observations]),
                tensor([o['low_candidates'] for o in prepared.observations]),
                torch.as_tensor(np.asarray([o['low_candidate_mask'] for o in prepared.observations]), dtype=torch.bool),
                tensor(np.broadcast_to(prepared.global_state, (n, 20)).copy()),
                tensor(np.broadcast_to(prepared.context, (n, 5)).copy()))

    def test_common_initial_weights_rng_parameter_counts_and_optimizer_coverage(self):
        for depth in (1, 2, 3, 4):
            with self.subTest(depth=depth):
                agent = self.agent(depth)
                self.assertTrue(torch.equal(torch.get_rng_state(), self.native_rng))
                for role, count in (('actor', 65221), ('critic', 82721)):
                    module, reference = getattr(agent, role), getattr(self.original, role).state_dict()
                    self.assertEqual(sum(p.numel() for p in module.parameters()), count+(depth-2)*7168)
                    for key, value in module.state_dict().items():
                        if key in reference:
                            self.assertTrue(torch.equal(value, reference[key]), key)
                    layers = module.graph_encoder.layers
                    self.assertEqual(module.graph_encoder.layers_count, depth)
                    self.assertEqual(len(layers), depth)
                    self.assertTrue(all(type(layer) is XorAttentionLayer for layer in layers))
                    self.assertEqual([layer.first_layer for layer in layers], [True]+[False]*(depth-1))
                    self.assertEqual(len({id(p) for p in layers.parameters()}), len(list(layers.parameters())))
                    params = [id(p) for group in getattr(agent, role+'_optimizer').param_groups for p in group['params']]
                    self.assertEqual(len(params), len(set(params)))
                    self.assertEqual(set(params), {id(p) for p in module.parameters()})
                    if depth == 4:
                        self.assertFalse(torch.equal(layers[2].W_B.weight, layers[3].W_B.weight))
                if depth == 4:
                    self.assertFalse(torch.equal(agent.actor.graph_encoder.layers[2].W_B.weight,
                                                 agent.critic.graph_encoder.layers[2].W_B.weight))

    def test_two_layers_exact_native_outputs_and_gradients_shared_and_mixed_graphs(self):
        one, two = self.tensors(), self.tensors(43)
        for inputs in (one, tuple(torch.cat((a[:1], b[:1])) for a, b in zip(one, two))):
            agent = self.agent(2)
            states, candidates, masks, global_state, context = inputs
            for role in ('actor', 'critic'):
                before, after = getattr(self.original, role), getattr(agent, role)
                before.zero_grad(set_to_none=True)
                args = (states, candidates, context) if role == 'actor' else inputs
                left, right = before(*args), after(*args)
                if role == 'actor':
                    left, right = left[0], right[0]
                torch.testing.assert_close(left, right, rtol=0, atol=0)
                left.sum().backward(); right.sum().backward()
                for (name, a), (_, b) in zip(before.named_parameters(), after.named_parameters()):
                    if a.grad is None:
                        self.assertIsNone(b.grad, name)
                    else:
                        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0, msg=name)

    def test_readout_uses_final_and_first_stages_all_layers_receive_gradients(self):
        states, candidates, masks, global_state, context = self.tensors()
        for depth in (1, 3, 4):
            agent = self.agent(depth)
            actor, encoder = agent.actor, agent.actor.graph_encoder
            encoded = encoder.stages(states)
            final_b, final_u = encoder.encode_channels(states)
            torch.testing.assert_close(encoded.final_b, final_b, rtol=0, atol=0)
            torch.testing.assert_close(encoded.final_u, final_u, rtol=0, atol=0)
            if depth == 1:
                self.assertTrue(torch.equal(encoded.first_b, encoded.final_b))
            seen = []
            hooks = [channel.register_forward_pre_hook(lambda module, args: seen.append(args[1]))
                     for channel in actor.channels]
            try:
                features = actor.readout_features(states, candidates, context)
            finally:
                for hook in hooks:
                    hook.remove()
            torch.testing.assert_close(seen[0], encoded.first_b, rtol=0, atol=0)
            torch.testing.assert_close(seen[1], encoded.first_u, rtol=0, atol=0)
            own = encoded.final_b[torch.arange(len(states)), encoded.current]
            torch.testing.assert_close(features[..., :32], own[:, None].expand(-1, candidates.shape[1], -1), rtol=0, atol=0)
            actor(states, candidates, context)[0].square().sum().backward()
            agent.critic(states, candidates, masks, global_state, context).square().sum().backward()
            for module in (actor, agent.critic):
                for layer in module.graph_encoder.layers:
                    for p in layer.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(layer.W_B.weight.grad.abs().sum().item(), 0)
                    self.assertGreater(layer.W_U.weight.grad.abs().sum().item(), 0)

    def test_checkpoint_depth_reconstruction_and_full200_training_inference_parity(self):
        for depth in (1, 2, 3, 4):
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as directory:
                agent = self.agent(depth)
                checkpoint = Path(directory)/'model.pt'
                cfg = train.Config(num_aggre=depth)
                agent.save(checkpoint, dict(config=asdict(cfg)))
                loaded, _ = runtime.Agent.load(checkpoint, optimizers=True)
                self.assertEqual(loaded.num_aggre, depth)
                policy, _ = inference.InferenceAgent.load(checkpoint)
                self.assertEqual(len(policy.actor.graph_encoder.layers), depth)
                with patch.multiple(protocol, runtime=runtime, inference=inference):
                    report = protocol.parity(policy, dict(path=checkpoint, cfg=cfg))
                self.assertEqual(report['steps'], 200)
                self.assertTrue(report['native_Agent_actions_equal'])
                with self.assertRaises(ValueError):
                    native.Agent.load(checkpoint)
                with self.assertRaises(ValueError):
                    agent.save(checkpoint, dict(config=asdict(train.Config(num_aggre=5))))
                payload = torch.load(checkpoint, weights_only=False)
                payload['metadata']['config']['num_aggre'] = 3 if depth != 3 else 1
                torch.save(payload, checkpoint)
                with self.assertRaises(RuntimeError):
                    runtime.Agent.load(checkpoint)

    def test_original_sources_and_baseline_defaults_unchanged(self):
        reference = runtime.ROOT/'experiments/candidate_cross_channel_v1/results/xor_attention/env_fixed_retrain_20261105_150431/config.json'
        import json
        self.assertEqual(native_train.source_hashes(), json.loads(reference.read_text())['source_sha256'])
        expected = asdict(native_train.Config())
        actual = asdict(train.Config())
        actual.pop('num_aggre'); actual['readout_version'] = expected['readout_version']
        self.assertEqual(actual, expected)
        for invalid in (0, 5, 2.5, True):
            with self.assertRaises(ValueError):
                runtime.Agent(num_aggre=invalid)


if __name__ == '__main__':
    unittest.main()

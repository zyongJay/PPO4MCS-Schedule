"""All four product paths, routed Q/K/V, initialization, PPO and restart tests."""
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn

PREFIX = 'experiments.xor-attention.sgcn_product_ppo_only'
runtime, runner, inference, encoding = (importlib.import_module(PREFIX + '.' + name)
                                       for name in ('runtime', 'train', 'inference', 'encoder'))
from xa_encoder import XorAttentionLayer, SparseAttentionNeighborhood
from xa_rollout import collect
from xa_ppo import update
from lo_env import Engine
from experiments.baselines.common.test_baselines import physical_state


class ProductTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.cfg = replace(runner.Config(), max_steps=8, epochs=2, minibatch=128, microbatch=32)
        self.agent = runtime.Agent()

    def test_only_routing_identity_changes_config_parameters_and_rng_match(self):
        previous = json.loads((runtime.BASE / 'results/withprior_ppo_only/config.json').read_text())
        for key, value in asdict(runner.Config()).items():
            if key not in ('model', 'routing_rule'):
                self.assertEqual(value, previous[key], key)
        torch.manual_seed(99); own = runtime.Agent(); own_rng = torch.get_rng_state()
        torch.manual_seed(99); control = runtime.control.Agent(); control_rng = torch.get_rng_state()
        self.assertTrue(torch.equal(own_rng, control_rng))
        for name, count in (('actor', 21668), ('critic', 82721)):
            a, b = getattr(own, name), getattr(control, name)
            self.assertEqual(sum(p.numel() for p in a.parameters()), count)
            self.assertEqual(a.state_dict().keys(), b.state_dict().keys())
            for key, value in a.state_dict().items():
                torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
            self.assertIsInstance(a.graph_encoder, encoding.ProductAttentionEncoder)
            self.assertTrue(all(isinstance(layer, encoding.ProductAttentionLayer) for layer in a.graph_encoder.layers))
            self.assertFalse(any(isinstance(module, nn.Dropout) for module in a.modules()))
        for changes in (dict(model='xor_attention'), dict(routing_rule='xor'), dict(edge_coef=.01),
                        dict(success_coef=.1), dict(raw_feature_mask='masked'), dict(seed=4100, episodes=1)):
            with self.assertRaises(ValueError): runner.validate_config(replace(runner.Config(), **changes))

    def test_first_layer_identical_and_second_layer_routes_queries_keys_and_values(self):
        class Routed:
            def __init__(self): self.calls = []
            def aggregate(self, query, key, value):
                self.calls.append((query, key, value))
                return value.roll(1, 1)
        b, u = torch.randn(1, 4, 32), torch.randn(1, 4, 32)
        original = XorAttentionLayer(first_layer=True)
        product = encoding.ProductAttentionLayer(original)
        a, c = original(b, None, Routed(), Routed()), product(b, None, Routed(), Routed())
        for x, y in zip(a, c): torch.testing.assert_close(x, y, rtol=0, atol=0)
        layer = encoding.ProductAttentionLayer(XorAttentionLayer(first_layer=False))
        with torch.no_grad():
            layer.query.weight.normal_(std=.2); layer.key.weight.normal_(std=.2)
        pos, neg = Routed(), Routed(); nb, nu = layer(b, u, pos, neg)
        self.assertIs(pos.calls[0][2], b); self.assertIs(pos.calls[1][2], u)
        self.assertIs(neg.calls[0][2], u); self.assertIs(neg.calls[1][2], b)
        for call, q, k in ((pos.calls[0], b, b), (pos.calls[1], u, u),
                           (neg.calls[0], b, u), (neg.calls[1], u, b)):
            torch.testing.assert_close(call[0], layer.query(q))
            torch.testing.assert_close(call[1], layer.key(k))
        torch.testing.assert_close(nb, nn.functional.silu(layer.W_B(torch.cat((b.roll(1,1),u.roll(1,1),b),-1))))
        torch.testing.assert_close(nu, nn.functional.silu(layer.W_U(torch.cat((u.roll(1,1),b.roll(1,1),u),-1))))

    def test_two_hop_sign_truth_table_all_four_paths(self):
        def neighborhood(edges):
            batch = torch.zeros(len(edges), dtype=torch.long)
            target = torch.tensor([edge[0] for edge in edges], dtype=torch.long)
            source = torch.tensor([edge[1] for edge in edges], dtype=torch.long)
            return SparseAttentionNeighborhood.from_edges((batch,target,source),1,3)
        for first_sign in (1,-1):
            for second_sign in (1,-1):
                with self.subTest(first=first_sign,second=second_sign):
                    pos, neg = [], []
                    (pos if first_sign==1 else neg).append((1,2))
                    (pos if second_sign==1 else neg).append((0,1))
                    positive, negative = neighborhood(pos), neighborhood(neg)
                    first = encoding.ProductAttentionLayer(XorAttentionLayer(first_layer=True))
                    second = encoding.ProductAttentionLayer(XorAttentionLayer(first_layer=False))
                    for layer in (first,second):
                        layer.activation = nn.Identity()
                        with torch.no_grad():
                            for weight in (layer.W_B.weight,layer.W_U.weight):
                                weight.zero_(); weight[:,:32].copy_(torch.eye(32))
                                if not layer.first_layer: weight[:,32:64].copy_(torch.eye(32))
                    initial=torch.zeros(1,3,32);initial[0,2]=1
                    b,u=first(initial,None,positive,negative)
                    b,u=second(b,u,positive,negative)
                    expected_b=1. if first_sign*second_sign==1 else 0.
                    torch.testing.assert_close(b[0,0],torch.full((32,),expected_b),rtol=0,atol=0)
                    torch.testing.assert_close(u[0,0],torch.full((32,),1-expected_b),rtol=0,atol=0)

    def test_real_ppo_has_no_auxiliary_replays_and_updates_product_encoders(self):
        _, buffer, _, _ = collect(self.agent, self.cfg, 1)
        self.assertFalse(any(key.startswith(('utility_','success_')) for key in buffer.rows[0]))
        self.assertLessEqual(len(buffer.graphs),8)
        states=buffer.batch([0,len(buffer)-1],'cpu')['states']
        encoder=self.agent.actor.graph_encoder
        batch=encoder(states)
        for i in range(2):
            one=encoder(states[i:i+1])
            for a,b in zip(batch[1:],one[1:]):
                torch.testing.assert_close(a[i:i+1],b,rtol=2e-5,atol=2e-6)
        old=self.agent.actor.graph_encoder.layers[1].W_B.weight.detach().clone()
        with patch('lo_auxiliary.errors',side_effect=AssertionError('Auxiliary invoked')):
            metrics=update(self.agent,buffer,self.cfg,1)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'],2e-5)
        self.assertEqual(metrics['auxiliary_loss'],0)
        self.assertEqual(metrics['auxiliary_observed'],0)
        self.assertAlmostEqual(metrics['actor_total_loss'],metrics['actor_loss']-.01*metrics['entropy'],places=6)
        self.assertFalse(torch.equal(old,self.agent.actor.graph_encoder.layers[1].W_B.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in self.agent.actor.parameters()))

    def test_training_entry_checkpoint_resume_and_native_inference(self):
        original_agent,original_cfg=runner.base.Agent,runner.base.Config
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            runner.main(['--device','cpu','--output-dir',str(output),'--episodes','1','--max-steps','8',
                         '--episodes-per-update','1','--epochs','1','--minibatch','128',
                         '--microbatch','32','--eval-count','1'])
            config=json.loads((output/'config.json').read_text())
            self.assertEqual(config['model'],runtime.MODEL)
            self.assertEqual(config['aggregation']['routing'],'positive_preserves_B_U_negative_switches_B_U')
            self.assertEqual(config['raw_feature_mask'],'none')
            checkpoint=output/'checkpoints/latest_model.pt'
            loaded,_=runtime.Agent.load(checkpoint,optimizers=True)
            self.assertTrue(loaded.actor_optimizer.state)
            with self.assertRaises(ValueError): runtime.control.Agent.load(checkpoint)
            policy,_=inference.InferenceAgent.load(checkpoint)
            self.assertIsInstance(policy.actor.graph_encoder,encoding.ProductAttentionEncoder)
            mine=inference.InferenceEngine(43,200);reference=Engine(43,200,self.cfg.reward)
            class RefPolicy:
                def decide(self,observations,global_state,context,uniforms,*,greedy=False):
                    self.observations=observations
                    choices=policy.choose(observations,float(context[0]))
                    return choices,[0.]*len(choices),[0.]*len(choices)
            class Record:
                def choose(self,observations,remaining_time):
                    self.observations=observations
                    return policy.choose(observations,remaining_time)
            ref,record=RefPolicy(),Record();counts_seen=False
            for _ in range(200):
                a,b=mine.prepare(record),reference.prepare(ref,greedy=True)
                self.assertEqual(len(record.observations),len(ref.observations))
                for x,y in zip(record.observations,ref.observations):
                    for key in ('low_self_state','low_candidates','low_candidate_mask','candidate_ids'):
                        np.testing.assert_array_equal(x[key],y[key])
                    counts_seen |= bool(np.any(x['low_self_state'][1:181].reshape(10,18)[:,-4:]))
                keys=('requested_mode','target_pos','low_candidate_id','high_option_id')
                self.assertEqual([tuple(x.get(k) for k in keys) for x in a.actions],
                                 [tuple(x.get(k) for k in keys) for x in b.actions])
                self.assertEqual(mine.execute(a),reference.execute(b))
                self.assertEqual(physical_state(mine),physical_state(reference))
            self.assertTrue(counts_seen)
            runner.main(['--device','cpu','--output-dir',str(output),'--episodes','2','--resume',str(checkpoint)])
            self.assertEqual(json.loads((output/'completed.json').read_text())['episode'],2)
            with self.assertRaises(ValueError):
                runner.main(['--device','cpu','--output-dir',str(output),'--resume',str(checkpoint),'--routing-rule','xor'])
        self.assertIs(runner.base.Agent,original_agent);self.assertIs(runner.base.Config,original_cfg)


if __name__=='__main__':
    unittest.main()

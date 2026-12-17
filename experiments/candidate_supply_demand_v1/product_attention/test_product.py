"""Route-only, initialization/parameter identity, actual PPO, restart and parity."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import runtime, train, inference
from .routing import ProductAttentionLayer
from .. import ppo
from ..model import Actor as OriginalActor
from xa_encoder import XorAttentionLayer, SparseAttentionNeighborhood
from xa_rollout import collect
from lo_env import Engine
from experiments.baselines.common.test_baselines import physical_state


class ProductTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.cfg = replace(train.Config(), max_steps=8, epochs=2, minibatch=128, microbatch=32)
        self.agent = runtime.Agent()

    def tensors(self, seed=42):
        engine = Engine(seed, 200, self.cfg.reward)
        prepared = engine.prepare(self.agent, greedy=True)
        tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
        return (tensor([o['low_self_state'] for o in prepared.observations]),
                tensor([o['low_candidates'] for o in prepared.observations]),
                tensor(np.broadcast_to(prepared.context, (len(prepared.observations),5)).copy()))

    def test_configuration_parameters_rng_and_optimizer_references_match_xor(self):
        saved = json.loads((runtime.control.OUTPUT / 'config.json').read_text())
        for key, value in asdict(train.Config()).items():
            if key not in ('model','routing_rule'):
                self.assertEqual(value,saved[key],key)
        torch.manual_seed(99); own = runtime.Agent(); own_rng = torch.get_rng_state()
        torch.manual_seed(99); xor = runtime.control.Agent(); xor_rng = torch.get_rng_state()
        self.assertTrue(torch.equal(own_rng,xor_rng))
        self.assertIs(runtime.control.Actor,OriginalActor)
        for name,count in (('actor',48645),('critic',82721)):
            a,b = getattr(own,name),getattr(xor,name)
            self.assertEqual(sum(p.numel() for p in a.parameters()),count)
            self.assertEqual(list(a.state_dict()),list(b.state_dict()))
            for key,value in a.state_dict().items():
                torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
            self.assertIs(type(a.graph_encoder.layers[0]),XorAttentionLayer)
            self.assertIs(type(a.graph_encoder.layers[1]),ProductAttentionLayer)
            self.assertFalse(any(isinstance(m,torch.nn.Dropout) for m in a.modules()))
            optimizer = getattr(own,name+'_optimizer')
            self.assertEqual([id(p) for group in optimizer.param_groups for p in group['params']],
                             [id(p) for p in a.parameters()])
        self.assertIsInstance(own.actor,runtime.Actor)
        self.assertIs(train.parent.update,ppo.update)
        for change in (dict(model=runtime.control.MODEL),dict(routing_rule='xor'),dict(edge_coef=.01),
                       dict(success_coef=.01),dict(raw_feature_mask='masked'),dict(seed=4100,episodes=1)):
            with self.assertRaises(ValueError): train.validate_config(replace(train.Config(),**change))

    def test_four_sign_paths_follow_product(self):
        def neighborhood(values):
            x=torch.tensor(values,dtype=torch.long).reshape(-1,2)
            return SparseAttentionNeighborhood.from_edges((torch.zeros(len(x),dtype=torch.long),x[:,0],x[:,1]),1,3)
        for a in (1,-1):
            for b in (1,-1):
                pos,neg=[],[]
                (pos if a==1 else neg).append((1,2)); (pos if b==1 else neg).append((0,1))
                first=XorAttentionLayer(first_layer=True)
                second=ProductAttentionLayer(XorAttentionLayer(first_layer=False))
                for layer in (first,second):
                    layer.activation=torch.nn.Identity()
                    with torch.no_grad():
                        for weight in (layer.W_B.weight,layer.W_U.weight):
                            weight.zero_();weight[:,:32].copy_(torch.eye(32))
                            if not layer.first_layer: weight[:,32:64].copy_(torch.eye(32))
                initial=torch.zeros(1,3,32);initial[0,2]=1
                positive,negative=neighborhood(pos),neighborhood(neg)
                x,y=first(initial,None,positive,negative)
                x,y=second(x,y,positive,negative)
                expected=float(a*b==1)
                torch.testing.assert_close(x[0,0],torch.full((32,),expected),rtol=0,atol=0)
                torch.testing.assert_close(y[0,0],torch.full((32,),1-expected),rtol=0,atol=0)

    def test_second_layer_rebinds_parameters_and_routes_q_k_v_correctly(self):
        class Record:
            def __init__(self): self.calls=[]
            def aggregate(self,q,k,v): self.calls.append((q,k,v));return v.roll(1,1)
        original=XorAttentionLayer(first_layer=False)
        rng=torch.get_rng_state();layer=ProductAttentionLayer(original)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for name in ('W_B','W_U','activation','query','key'):
            self.assertIs(getattr(layer,name),getattr(original,name))
        with torch.no_grad(): layer.query.weight.normal_(std=.2);layer.key.weight.normal_(std=.2)
        b,u=torch.randn(1,4,32),torch.randn(1,4,32)
        pos,neg=Record(),Record();nb,nu=layer(b,u,pos,neg)
        for call,q,k in ((pos.calls[0],b,b),(pos.calls[1],u,u),(neg.calls[0],b,u),(neg.calls[1],u,b)):
            torch.testing.assert_close(call[0],layer.query(q));torch.testing.assert_close(call[1],layer.key(k))
            self.assertIs(call[2],k)
        torch.testing.assert_close(nb,layer.activation(layer.W_B(torch.cat((b.roll(1,1),u.roll(1,1),b),-1))))
        torch.testing.assert_close(nu,layer.activation(layer.W_U(torch.cat((u.roll(1,1),b.roll(1,1),u),-1))))

    def test_actual_graph_first_layer_unchanged_second_differs_and_batch_isolates(self):
        torch.manual_seed(42);xor=runtime.control.Agent()
        a,c,o=self.tensors(42);b,d,p=self.tensors(43)
        with torch.no_grad():
            own=self.agent.actor.graph_encoder.stages(a)
            ref=xor.actor.graph_encoder.stages(a)
            torch.testing.assert_close(own.first_b,ref.first_b,rtol=0,atol=0)
            torch.testing.assert_close(own.first_u,ref.first_u,rtol=0,atol=0)
            self.assertFalse(torch.allclose(own.second_b,ref.second_b))
            self.assertFalse(torch.allclose(own.second_u,ref.second_u))
            first=self.agent.actor(a[:1],c[:1],o[:1])[0]
            mixed=self.agent.actor(torch.cat((a[:1],b[:1])),torch.cat((c[:1],d[:1])),torch.cat((o[:1],p[:1])))[0]
            second=self.agent.actor(b[:1],d[:1],p[:1])[0]
            torch.testing.assert_close(first,mixed[:1],rtol=2e-5,atol=2e-6)
            torch.testing.assert_close(second,mixed[1:],rtol=2e-5,atol=2e-6)

    def test_real_ppo_has_no_auxiliary_and_updates_both_encoders(self):
        row,buffer,_,_=collect(self.agent,self.cfg,1)
        self.assertFalse(any(k.startswith(('success_','utility_')) for k in buffer.rows[0]))
        self.assertLessEqual(len(buffer.graphs),8)
        old={name:getattr(self.agent,name).graph_encoder.layers[1].W_B.weight.detach().clone()
             for name in ('actor','critic')}
        with patch('lo_auxiliary.errors',side_effect=AssertionError('Auxiliary invoked')):
            metrics=ppo.update(self.agent,buffer,self.cfg,1)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'],2e-5)
        self.assertEqual(metrics['auxiliary_loss'],0)
        self.assertEqual(metrics['auxiliary_observed'],0)
        self.assertAlmostEqual(metrics['actor_total_loss'],metrics['actor_loss']-.01*metrics['entropy'],places=6)
        for name in old:
            model=getattr(self.agent,name)
            self.assertFalse(torch.equal(old[name],model.graph_encoder.layers[1].W_B.weight))
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        self.assertLess(abs(row['reward_reconcile_error']),1e-8)

    def test_full200_training_and_reward_free_inference_parity(self):
        mine,reference=inference.InferenceEngine(43,200),Engine(43,200,self.cfg.reward)
        policy=inference.InferenceAgent(self.agent.actor,'cpu')
        class Record:
            def choose_with_context(_,observations,context):
                _.observations,_.context=observations,context
                return policy.choose_with_context(observations,context)
        recorded=Record()
        class Native:
            def decide(_,observations,global_state,context,uniforms,*,greedy=False):
                np.testing.assert_array_equal(context,recorded.context)
                for a,b in zip(observations,recorded.observations):
                    for key in ('low_self_state','low_candidates','low_candidate_mask','candidate_ids'):
                        np.testing.assert_array_equal(a[key],b[key])
                return self.agent.decide(observations,global_state,context,uniforms,greedy=True)
        for _ in range(200):
            a,b=mine.prepare(recorded),reference.prepare(Native(),greedy=True)
            keys=('requested_mode','target_pos','low_candidate_id','high_option_id')
            self.assertEqual([tuple(x.get(k) for k in keys) for x in a.actions],
                             [tuple(x.get(k) for k in keys) for x in b.actions])
            self.assertEqual(mine.execute(a),reference.execute(b))
            self.assertEqual(physical_state(mine),physical_state(reference))

    def test_entry_checkpoint_inference_version_isolation_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            train.main(['--device','cpu','--output-dir',str(output),'--episodes','1','--max-steps','8',
                        '--episodes-per-update','1','--epochs','1','--minibatch','128','--microbatch','32','--eval-count','1'])
            config=json.loads((output/'config.json').read_text())
            self.assertEqual(config['aggregation']['routing'],'positive_preserves_B_U_negative_switches_B_U')
            self.assertEqual(config['aggregation']['readout'],train.parent.AGGREGATION_CONFIG['readout'])
            checkpoint=output/'checkpoints/latest_model.pt'
            loaded,_=runtime.Agent.load(checkpoint,optimizers=True)
            self.assertTrue(loaded.actor_optimizer.state)
            self.assertTrue(loaded.critic_optimizer.state)
            policy,_=inference.InferenceAgent.load(checkpoint)
            self.assertIs(type(policy.actor.graph_encoder.layers[1]),ProductAttentionLayer)
            with self.assertRaises(ValueError): runtime.control.Agent.load(checkpoint)
            with self.assertRaises(ValueError): runtime.Agent.load(runtime.control.OUTPUT/'checkpoints/latest_model.pt')
            a,c,o=self.tensors()
            with torch.no_grad():
                torch.testing.assert_close(loaded.actor(a,c,o)[0],policy.actor(a,c,o)[0],rtol=2e-6,atol=2e-7)
            train.main(['--device','cpu','--output-dir',str(output),'--episodes','2','--resume',str(checkpoint)])
            self.assertEqual(json.loads((output/'completed.json').read_text())['episode'],2)


if __name__=='__main__':
    unittest.main()

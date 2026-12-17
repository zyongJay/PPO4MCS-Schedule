"""Encoder identity, unchanged MAPPO heads/GAE, physical parity and restart checks."""
from contextlib import redirect_stdout
from dataclasses import replace,asdict
import importlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from . import bootstrap
from .model import Agent,Actor,Critic
from .observation import SCHEMA
from .rollout import Buffer,collect,update,TrainingEngine
from .train import Config,main,validate,source_hashes
from .inference import InferenceAgent,InferenceEngine
from experiments.baselines.gat_d3qn.model import Encoder
from experiments.baselines.common.test_baselines import physical_state
from lo_model import Actor as ReferenceActor,Critic as ReferenceCritic,Agent as ReferenceAgent
from lo_env import Engine
from lo_reward import RewardConfig
from po_rollout import Buffer as ReferenceBuffer
from po_ppo import update as reference_update


def mask_stats(state):
    result=state.copy();cursor=1
    for count,width in ((10,18),(5,10),(300,13)):
        end=cursor+count*width
        result[cursor:end].reshape(count,width)[:,-4:]=0
        cursor=end
    return result


class ReferenceAdapter:
    def __init__(self,agent):self.agent=agent
    def decide(self,observations,*args,**kwargs):
        self.observations=[dict(o,low_self_state=mask_stats(o['low_self_state'])) for o in observations]
        return self.agent.decide(self.observations,*args,**kwargs)


class FixedEncoder(nn.Module):
    def __init__(self,output):super().__init__();self.output=output
    def forward(self,states):return self.output


class GATMAPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        (bootstrap.HERE/'results').mkdir(exist_ok=True)

    def test_encoder_is_exact_gat_d3qn_and_mappo_functions_are_inherited(self):
        # Constructing the new agent must never construct an XOR encoder.
        with patch('lo_model.GlobalXorSGCNEncoder.__init__',side_effect=AssertionError('XOR used')):
            agent=Agent()
        self.assertIs(type(agent.actor.graph_encoder),Encoder)
        self.assertIs(type(agent.critic.graph_encoder),Encoder)
        self.assertIsNot(agent.actor.graph_encoder,agent.critic.graph_encoder)
        self.assertIs(Actor.forward,ReferenceActor.forward)
        self.assertIs(Critic.forward,ReferenceCritic.forward)
        self.assertIs(Agent.decide,ReferenceAgent.decide)
        self.assertIs(Agent.distribution,ReferenceAgent.distribution)
        self.assertIs(Buffer,ReferenceBuffer)
        self.assertIs(update,reference_update)
        self.assertFalse(any('xor' in type(m).__name__.lower() for m in agent.actor.modules()))
        engine=TrainingEngine(42,10,RewardConfig())
        obs=engine.prepare(agent,greedy=True).observations
        states=torch.from_numpy(np.stack([o['low_self_state'] for o in obs[:1]]))
        reference=Encoder();reference.load_state_dict(agent.actor.graph_encoder.state_dict())
        with torch.no_grad():
            for x,y in zip(agent.actor.graph_encoder(states),reference(states)):
                torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_task_head_shapes_and_outputs_equal_reference_with_same_embeddings(self):
        torch.manual_seed(4)
        actor,critic=Actor(),Critic()
        a,b=ReferenceActor('xorsgcn'),ReferenceCritic('xorsgcn')
        for target,source in ((actor,a),(critic,b)):
            mine={k:tuple(v.shape) for k,v in target.state_dict().items() if not k.startswith('graph_encoder.')}
            theirs={k:tuple(v.shape) for k,v in source.state_dict().items() if not k.startswith('graph_encoder.')}
            self.assertEqual(mine,theirs)
            target.load_state_dict({k:v for k,v in source.state_dict().items() if not k.startswith('graph_encoder.')},strict=False)
        batch=3
        encoded=(torch.tensor([0,3,9]),torch.randn(batch,10,64),torch.randn(batch,5,64),torch.randn(batch,300,64))
        actor.graph_encoder=a.graph_encoder=FixedEncoder(encoded)
        critic.graph_encoder=b.graph_encoder=FixedEncoder(encoded)
        candidates=torch.randn(batch,10,10);candidates[:,:,6]=torch.arange(10)
        candidates[:,0,6]=-1;candidates[:,:,7]=0;candidates[:,0,7]=1
        masks=torch.ones(batch,10,dtype=torch.bool);masks[:,-3:]=False
        context=torch.randn(batch,5);global_state=torch.randn(batch,20);states=torch.zeros(batch,1)
        for x,y in zip(actor(states,candidates,context),a(states,candidates,context)):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
        torch.testing.assert_close(critic(states,candidates,masks,global_state,context),
            b(states,candidates,masks,global_state,context),rtol=0,atol=0)
        # Actor sees only remaining time; centralized critic retains all context inputs.
        altered=context.clone();altered[:,1:]+=20
        torch.testing.assert_close(actor(states,candidates,context)[0],actor(states,candidates,altered)[0])
        self.assertFalse(torch.equal(critic(states,candidates,masks,global_state,context),
                                     critic(states,candidates,masks,global_state+10,altered)))

    def test_full_200step_observations_physics_and_local_ledger_match_noprior(self):
        torch.manual_seed(42);agent=Agent()
        mine,reference=TrainingEngine(42,200,RewardConfig()),Engine(42,200,RewardConfig())
        adapter=ReferenceAdapter(agent);decisions=0
        for _ in range(200):
            a,b=mine.prepare(agent,greedy=True),reference.prepare(adapter,greedy=True)
            self.assertEqual(a.actions,b.actions)
            for obs,ref in zip(a.observations,adapter.observations):
                for key in ('low_self_state','low_candidates','low_candidate_mask','candidate_ids'):
                    np.testing.assert_array_equal(obs[key],ref[key])
                decisions+=1
            np.testing.assert_array_equal(a.global_state,b.global_state)
            np.testing.assert_array_equal(a.context,b.context)
            np.testing.assert_array_equal(a.values,b.values)
            done=mine.execute(a)
            self.assertEqual(done,reference.execute(b))
            self.assertEqual(physical_state(mine),physical_state(reference))
            self.assertEqual(mine.ledger.rows,reference.ledger.rows)
            self.assertEqual(mine.business_events,reference.business_events)
            if done:break
        self.assertEqual(mine.step,200)
        print(f'GAT_MAPPO_PARITY seed42 steps200 decisions={decisions}',flush=True)

    def test_serve_gae_delayed_credits_and_terminal_boundaries(self):
        cfg=Config();buf=Buffer()
        buf.rows=[dict(decision_id=d,mcs_id=0,serve_id=serve,step=step,value=value)
            for d,serve,step,value in [(10,1,0,.1),(11,1,2,.2),(12,2,5,.3)]]
        events=[dict(decision_id=10,step=3,reward=2.),dict(decision_id=11,step=4,reward=-1.),
                dict(decision_id=12,step=6,reward=.5)]
        buf.finish(0,events,{1:5,2:7},7,cfg)
        a,b,c=buf.rows
        self.assertAlmostEqual(a['discounted_reward'],2*.99**3)
        self.assertAlmostEqual(b['discounted_reward'],-.99**2)
        self.assertAlmostEqual(b['return_target'],-.99**2)
        self.assertAlmostEqual(c['return_target'],.5*.99)
        self.assertEqual([r['duration'] for r in buf.rows],[2,3,2])
        self.assertAlmostEqual(sum(r['undiscounted_reward'] for r in buf.rows),1.5)

    def test_ppo_gradients_update_both_gat_encoders_and_existing_heads(self):
        torch.manual_seed(8);agent=Agent()
        cfg=replace(Config(),max_steps=10,epochs=1,minibatch=32,microbatch=4)
        row,buf,credits,_=collect(agent,cfg,1)
        self.assertLess(abs(row['reward_reconcile_error']),1e-8)
        before={group:{n:p.detach().clone() for n,p in module.named_parameters()}
                for group,module in [('actor',agent.actor),('critic',agent.critic)]}
        metrics=update(agent,buf,cfg,1)
        self.assertEqual(metrics['auxiliary_loss'],0.)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'],2e-5)
        for group,module,prefixes in [('actor',agent.actor,['graph_encoder.layers.0','graph_encoder.layers.1','mcs_projection','relation_bias']),
                                     ('critic',agent.critic,['graph_encoder.layers.0','graph_encoder.layers.1','value_head'])]:
            for prefix in prefixes:
                self.assertTrue(any(not torch.equal(before[group][n],p) for n,p in module.named_parameters() if n.startswith(prefix)),(group,prefix))
        self.assertIsNot(agent.actor_optimizer,agent.critic_optimizer)

    def test_actor_only_inference_matches_training_and_saves_correct_schema(self):
        torch.manual_seed(9);agent=Agent()
        with tempfile.TemporaryDirectory(dir=bootstrap.HERE/'results') as folder:
            path=Path(folder)/'latest.pt'
            agent.save(path,dict(config=asdict(Config())))
            infer,metadata=InferenceAgent.load(path,'cpu')
            self.assertFalse(hasattr(infer,'critic'))
            self.assertFalse(hasattr(infer,'optimizer'))
            train=TrainingEngine(43,12,RewardConfig())
            with patch('lo_reward.Ledger.__init__',side_effect=AssertionError('Inference reward')):
                engine=InferenceEngine(43,12)
            for _ in range(12):
                prepared=train.prepare(agent,greedy=True)
                done=train.execute(prepared)
                with patch.object(Critic,'forward',side_effect=AssertionError('Inference critic')):
                    other_done=engine.execute(engine.prepare(infer))
                self.assertEqual(done,other_done)
                self.assertEqual(physical_state(train),physical_state(engine))
                if done:break
            from experiments.baselines.gat_d3qn.inference import InferenceAgent as Wrong
            with self.assertRaises(ValueError):Wrong.load(path,'cpu')

    def test_cpu_entrypoint_exact_resume_and_formal_evaluation_guard(self):
        kwargs=['--device','cpu','--max-steps','5','--episodes-per-update','1',
                '--epochs','1','--minibatch','16','--microbatch','4','--eval-count','1']
        with tempfile.TemporaryDirectory(dir=bootstrap.HERE/'results') as folder:
            base=Path(folder);full,split=base/'full',base/'split'
            with redirect_stdout(io.StringIO()):
                main(kwargs+['--episodes','2','--output-dir',str(full)])
                main(kwargs+['--episodes','1','--output-dir',str(split)])
                main(kwargs+['--episodes','2','--output-dir',str(split),
                             '--resume',str(split/'checkpoints/latest_model.pt')])
            a,ma=Agent.load(full/'checkpoints/latest_model.pt',optimizers=True)
            b,mb=Agent.load(split/'checkpoints/latest_model.pt',optimizers=True)
            for group in ('actor','critic'):
                for x,y in zip(getattr(a,group).parameters(),getattr(b,group).parameters()):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
            self.assertEqual(ma['episode'],2);self.assertEqual(mb['episode'],2)
            evaluate=importlib.import_module(__package__+'.evaluate')
            with self.assertRaisesRegex(ValueError,'1500'):
                evaluate.main(['--device','cpu','--run-dir',str(full)])

    def test_config_protocol_and_hyperparameters_match_xorsgcn_reference(self):
        import json
        validate(Config())
        cfg=asdict(Config());reference=json.loads((bootstrap.ROOT/'experiments/xorsgcn_edge_geometry_v1/results/noprior/config.json').read_text())
        keys=('episodes','seed','max_steps','episodes_per_update','epochs','minibatch','microbatch',
              'actor_lr','critic_lr','gamma','gae_lambda','clip','entropy_coef','max_grad_norm',
              'eval_every','eval_seed','eval_count','checkpoint_every','torch_threads','reward')
        for key in keys:self.assertEqual(cfg[key],reference[key],key)
        for bad in (replace(Config(),seed=4100),replace(Config(),eval_seed=4100),
                    replace(Config(),microbatch=513),replace(Config(),success_coef=.1)):
            with self.assertRaises(ValueError):validate(bad)
        self.assertIn('experiments/baselines/gat_d3qn/model.py',source_hashes())


if __name__=='__main__':unittest.main()

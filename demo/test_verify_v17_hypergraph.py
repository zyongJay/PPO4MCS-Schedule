"""CPU checks for local visibility, topology, gradient routing and checkpoints."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from agent_v17_hypergraph import V17HypergraphMAPPOAgent
from config import MCS_CRITIC_STATE_DIM, MCS_HIGH_FEAT_DIM
from global_signed_graph_v15 import GlobalSignedGraphEncoder
from observation_v15 import ObservationBuilderV15, _pairwise_within_range
from observation_v17_hypergraph import V17_HYPERGRAPH_LAYOUT
from rollout import LowServeRolloutBuffer
from train_v17_hypergraph import V17HypergraphEnv


class HypergraphImplementationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.env = V17HypergraphEnv(42)
        cls.env.world.verbose = False
        cls.env.reset()
        cls.agent = V17HypergraphMAPPOAgent(MCS_CRITIC_STATE_DIM - MCS_HIGH_FEAT_DIM)
        cls.agent.eval()
        mcs = cls.env.world.MCSs[0]
        cls.observation = cls.env.world.obs_builder.obs_mcs(mcs, cls.env.world.FCSs)
        cls.state = torch.from_numpy(cls.observation['low_self_state']).unsqueeze(0)
        cls.candidates = torch.from_numpy(cls.observation['low_candidates']).unsqueeze(0)
        cls.mask = torch.from_numpy(cls.observation['low_candidate_mask']).unsqueeze(0).bool()

    @classmethod
    def tearDownClass(cls):
        V17HypergraphEnv.instances.pop(42, None)

    def test_primitive_features_candidate_codec_and_visibility(self):
        legacy = ObservationBuilderV15(self.env.world).obs_mcs(
            self.env.world.MCSs[0], self.env.world.FCSs
        )
        count = V17_HYPERGRAPH_LAYOUT.node_feature_dim
        np.testing.assert_array_equal(self.observation['low_self_state'][1:1 + count],
                                      legacy['low_self_state'][1:1 + count])
        np.testing.assert_array_equal(self.observation['candidate_ids'], legacy['candidate_ids'])
        np.testing.assert_array_equal(self.observation['low_candidates'], legacy['low_candidates'])
        np.testing.assert_array_equal(self.observation['low_candidate_mask'], legacy['low_candidate_mask'])
        front = self.agent.low_actor.graph_encoder.local_encoder
        decoded = front.unpack(self.state)
        _current, mcs, _fcs, ev, _ed, _fd, em, fm = decoded
        active = ((mcs[0, :, 8] < .5) & (mcs[0, :, 9] < .5)).numpy()
        active_ev = ((ev[0, :, 6] > .5) | (ev[0, :, 7] > .5)).numpy()
        mcs_pos = [x.pos for x in self.env.world.MCSs]
        expected_ev = (_pairwise_within_range(mcs_pos, [x.pos for x in self.env.world.EVs])
                       & active[:, None] & active_ev[None, :])
        expected_fcs = (_pairwise_within_range(mcs_pos, [x.pos for x in self.env.world.FCSs])
                        & active[:, None])
        np.testing.assert_array_equal(em[0].numpy(), expected_ev)
        np.testing.assert_array_equal(fm[0].numpy(), expected_fcs)

    def test_no_signed_backbone_and_ppo_structure_isolation(self):
        self.assertFalse(any(isinstance(x, GlobalSignedGraphEncoder)
                             for x in self.agent.low_actor.modules()))
        self.agent.low_actor.zero_grad(set_to_none=True)
        logits = self.agent.low_actor.logits(self.state, self.candidates)
        logits.square().sum().backward()
        self.assertTrue(all(p.grad is None for p in self.agent.actor_structure_parameters))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in self.agent.low_actor.graph_encoder.local_encoder.parameters()))
        self.agent.low_actor.zero_grad(set_to_none=True)
        cache = self.agent._cache_signed_embeddings(self.agent.low_actor.graph_encoder, self.state)
        self.agent._train_structure_on_cache(
            prefix='verify', layer=self.agent.low_actor.graph_encoder.hypergraph,
            optimizer=self.agent.actor_structure_optimizer,
            parameters=self.agent.actor_structure_parameters,
            cache=cache, steps=1, batch_size=1, max_grad_norm=.5, seed=17,
            balance_weight=1e-3, entropy_weight=1e-4,
            diversity_weight=1e-4, overlap_weight=1e-2,
        )
        self.assertTrue(all(p.grad is None for p in self.agent.low_actor.graph_encoder.local_encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in self.agent.actor_structure_parameters))

    def test_empty_neighborhood_and_stay_have_no_invented_messages(self):
        state = self.state.clone()
        state[:, -V17_HYPERGRAPH_LAYOUT.visibility_byte_count:] = 0
        encoder = self.agent.low_actor.graph_encoder
        _current, own, conditioned, _mcs, _fcs, _ev = encoder.encode_policy_candidates(state, self.candidates)
        torch.testing.assert_close(conditioned, own.unsqueeze(1).expand_as(conditioned), rtol=0, atol=0)
        self.assertTrue(torch.isfinite(conditioned).all())
        _current, own, conditioned, _mcs, _fcs, _ev = encoder.encode_policy_candidates(self.state, self.candidates)
        stay = self.candidates[0, :, 7] > .5
        torch.testing.assert_close(conditioned[0, stay], own.expand(int(stay.sum()), -1), rtol=0, atol=0)

    def test_local_observations_obey_masks_and_ev_order_invariance(self):
        front = self.agent.low_actor.graph_encoder.local_encoder
        # Force an unambiguous visible/out-of-range pair for querying MCS 0.
        decoded = [x.clone() for x in front.unpack(self.state)]
        decoded[-2].zero_()
        decoded[-2][:, 0, 0] = True
        with torch.no_grad():
            baseline = front.encode(decoded)[1][:, 0]
            outside = [x.clone() for x in decoded]
            outside[3][:, 1, 4] += 0.5
            outside_h = front.encode(outside)[1][:, 0]
            torch.testing.assert_close(baseline, outside_h, rtol=0, atol=0)
            inside = [x.clone() for x in decoded]
            inside[3][:, 0, 4] += 0.5
            inside_h = front.encode(inside)[1][:, 0]
            self.assertFalse(torch.equal(baseline, inside_h))
            permutation = torch.arange(decoded[3].shape[1] - 1, -1, -1)
            reordered = [x.clone() for x in decoded]
            reordered[3] = reordered[3][:, permutation]
            reordered[4] = reordered[4][:, :, permutation]
            reordered[6] = reordered[6][:, :, permutation]
            torch.testing.assert_close(baseline, front.encode(reordered)[1][:, 0])

    def test_shared_snapshots_restore_exact_structure_inputs(self):
        buffers = [LowServeRolloutBuffer(), LowServeRolloutBuffer(
            share_low_graph_snapshots=True, low_self_state_shared_prefix_dim=1
        )]
        for buffer in buffers:
            for current in (0, 1):
                state = self.observation['low_self_state'].copy()
                state[0] = current
                stored, shared_id = buffer._store_low_self_state(state)
                buffer.transitions.append(SimpleNamespace(low_self_state=stored, shared_state_id=shared_id))
        self.assertEqual(len(buffers[1]._shared_state_suffixes), 1)
        np.testing.assert_array_equal(self.agent._unique_graph_states(buffers[0], 2),
                                      self.agent._unique_graph_states(buffers[1], 2))

    def test_checkpoint_round_trip_and_version_guard(self):
        with tempfile.TemporaryDirectory(prefix='v17hg-checkpoint-') as directory:
            path = Path(directory) / 'checkpoint.pt'
            self.agent.save(path, {'episode': 2})
            loaded, metadata = V17HypergraphMAPPOAgent.from_checkpoint(path, load_optimizers=True)
            loaded.eval()
            self.assertEqual(metadata['episode'], 2)
            torch.testing.assert_close(self.agent.low_actor.logits(self.state, self.candidates),
                                       loaded.low_actor.logits(self.state, self.candidates), rtol=0, atol=0)
            invalid = torch.load(path, weights_only=False)
            invalid['architecture'] = 'v17_v16_top2_semantic_hypergraph_candidate_conditioned_messages'
            with self.assertRaises(ValueError):
                V17HypergraphMAPPOAgent._validate_checkpoint(invalid)


if __name__ == '__main__':
    unittest.main()

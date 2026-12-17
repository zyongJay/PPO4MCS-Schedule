"""Static/mathematical safety checks before frozen-weight scene diagnostics."""
import unittest
from copy import deepcopy
import torch
from experiments.candidate_supply_demand_v1 import runtime
from xa_encoder import XorAttentionLayer, SparseAttentionNeighborhood
from .layers import SelfOnlySecondLayer, intervened_actor, VARIANTS, assert_same_weights


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def neighborhoods(self, edges):
        pairs = torch.tensor(edges, dtype=torch.long).reshape(-1, 2)
        return SparseAttentionNeighborhood.from_edges(
            (torch.zeros(len(pairs), dtype=torch.long), pairs[:, 0], pairs[:, 1]), 1, 3)

    def test_self_only_exactly_preserves_self_projection(self):
        original = XorAttentionLayer(first_layer=False)
        self_only = SelfOnlySecondLayer(deepcopy(original))
        b, u = torch.randn(1, 3, 32), torch.randn(1, 3, 32)
        empty, dense = self.neighborhoods([]), self.neighborhoods([(0, 1), (1, 2), (2, 0)])
        expected, actual = original(b, u, empty, empty), self_only(b, u, dense, dense)
        for a, c in zip(actual, expected):
            torch.testing.assert_close(a, c, rtol=0, atol=0)
        self.assertGreater(sum(x.abs().sum().item() for x in actual), 0)

    def test_all_actors_identical_frozen_weights_and_no_original_mutation(self):
        original = runtime.Actor()
        saved = deepcopy(original.state_dict())
        for name in VARIANTS:
            actor = intervened_actor(original, name)
            assert_same_weights(original, actor)
            for key, value in original.graph_encoder.layers[0].state_dict().items():
                torch.testing.assert_close(actor.graph_encoder.layers[0].state_dict()[key], value, rtol=0, atol=0)
        for key, value in saved.items():
            torch.testing.assert_close(original.state_dict()[key], value, rtol=0, atol=0)
        self.assertIs(type(original.graph_encoder.layers[1]), XorAttentionLayer)

    def test_product_reassignment_changes_only_second_layer_truth_table(self):
        actor = runtime.Actor()
        product = intervened_actor(actor, 'product_route')
        for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            edges = [(0, 1), (1, 2)]
            positive = self.neighborhoods([edge for edge, sign in zip(edges, signs) if sign > 0])
            negative = self.neighborhoods([edge for edge, sign in zip(edges, signs) if sign < 0])
            for model, xor in ((intervened_actor(actor, 'original'), True), (deepcopy(product), False)):
                for layer in model.graph_encoder.layers:
                    layer.activation = torch.nn.Identity()
                    with torch.no_grad():
                        for w in (layer.W_B.weight, layer.W_U.weight):
                            w.zero_()
                            w[:, :32].copy_(torch.eye(32))
                            if not layer.first_layer:
                                w[:, 32:64].copy_(torch.eye(32))
                start = torch.zeros(1, 3, 32)
                start[0, 2] = 1
                b, u = model.graph_encoder.layers[0](start, None, positive, negative)
                b, u = model.graph_encoder.layers[1](b, u, positive, negative)
                expected = float(signs[0] != signs[1]) if xor else float(signs[0] == signs[1])
                torch.testing.assert_close(b[0, 0], torch.full((32,), expected), rtol=0, atol=0)
                torch.testing.assert_close(u[0, 0], torch.full((32,), 1 - expected), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()

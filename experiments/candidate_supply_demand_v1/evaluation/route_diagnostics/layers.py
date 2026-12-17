"""Interventions affect only Actor layer2, keeping every Parameter unchanged."""
from copy import deepcopy
import torch
from torch import nn
from experiments.candidate_supply_demand_v1.product_attention.routing import replace_second_layer
from xa_encoder import XorAttentionLayer

VARIANTS = ('original', 'self_only', 'product_route')


class SelfOnlySecondLayer(XorAttentionLayer):
    def __init__(self, original):
        if original.first_layer:
            raise ValueError('Never intervene in layer1')
        nn.Module.__init__(self)
        self.first_layer = False
        for name in ('W_B', 'W_U', 'activation', 'query', 'key'):
            setattr(self, name, getattr(original, name))

    def forward(self, balanced, unbalanced, positive, negative):
        if unbalanced is None or balanced.shape != unbalanced.shape:
            raise ValueError('Require persistent B/U states')
        # Do not zero the output or remove the previous-layer self branch.
        zero = torch.zeros_like(balanced)
        b = self.activation(self.W_B(torch.cat((zero, zero, balanced), -1)))
        u = self.activation(self.W_U(torch.cat((zero, zero, unbalanced), -1)))
        return b, u


def intervened_actor(original, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    actor = deepcopy(original)
    if variant == 'self_only':
        actor.graph_encoder.layers[1] = SelfOnlySecondLayer(actor.graph_encoder.layers[1])
    elif variant == 'product_route':
        replace_second_layer(actor.graph_encoder)
    actor.requires_grad_(False)
    actor.eval()
    assert_same_weights(original, actor)
    return actor


def assert_same_weights(original, actor):
    before, after = original.state_dict(), actor.state_dict()
    if before.keys() != after.keys() or any(not torch.equal(v, after[k]) for k, v in before.items()):
        raise ValueError('Intervention changed parameters/buffers')
    if any(p.requires_grad for p in actor.parameters()) or actor.training:
        raise ValueError('Diagnostic actors must be frozen/eval')

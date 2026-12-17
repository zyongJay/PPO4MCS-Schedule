"""Sign-product second layer, rebinding existing modules without RNG or weights."""
import torch
from torch import nn
from .. import bootstrap
from xa_encoder import XorAttentionLayer


class ProductAttentionLayer(XorAttentionLayer):
    def __init__(self, original):
        if original.first_layer:
            raise ValueError('Only second-layer routing changes in this control')
        nn.Module.__init__(self)
        self.first_layer = False
        for name in ('W_B', 'W_U', 'activation', 'query', 'key'):
            setattr(self, name, getattr(original, name))

    def forward(self, balanced, unbalanced, positive, negative):
        if unbalanced is None or balanced.shape != unbalanced.shape:
            raise ValueError('Require persistent B/U states')
        qb, kb = self.query(balanced), self.key(balanced)
        qu, ku = self.query(unbalanced), self.key(unbalanced)
        # B <- positive B, negative U, self B; U <- positive U, negative B, self U.
        b = (positive.aggregate(qb, kb, balanced),
             negative.aggregate(qb, ku, unbalanced), balanced)
        u = (positive.aggregate(qu, ku, unbalanced),
             negative.aggregate(qu, kb, balanced), unbalanced)
        return (self.activation(self.W_B(torch.cat(b, -1))),
                self.activation(self.W_U(torch.cat(u, -1))))


def replace_second_layer(encoder):
    if len(encoder.layers) != 2 or not encoder.layers[0].first_layer:
        raise ValueError('Require original two-layer attention encoder')
    if type(encoder.layers[1]) is not XorAttentionLayer:
        raise ValueError('Require an unmodified XOR second layer')
    encoder.layers[1] = ProductAttentionLayer(encoder.layers[1])
    return encoder

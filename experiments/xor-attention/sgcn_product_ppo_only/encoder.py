"""SGCN sign-product routing, otherwise exactly the existing dot attention."""
from copy import deepcopy
import torch
from torch import nn
from xa_encoder import XorAttentionLayer, XorAttentionEncoder, AGGREGATION_CONFIG as XOR_CONFIG

AGGREGATION_CONFIG = deepcopy(XOR_CONFIG)
AGGREGATION_CONFIG.update(
    version='sgcn_product_attention_v1',
    routing='positive_preserves_B_U_negative_switches_B_U',
    keys_and_values='sign_product_routed_source_channel;values_are_unprojected_32d_states',
    reference='https://arxiv.org/pdf/1808.06354 equations3-6; routing only, not original loss/mean operator')


class ProductAttentionLayer(XorAttentionLayer):
    def __init__(self, original):
        # Rebind existing modules: no new weights, RNG consumption or reinitialization.
        nn.Module.__init__(self)
        self.first_layer = original.first_layer
        for name in ('W_B', 'W_U', 'activation', 'query', 'key'):
            setattr(self, name, getattr(original, name))

    def forward(self, balanced, unbalanced, positive, negative):
        if self.first_layer:
            return super().forward(balanced, unbalanced, positive, negative)
        if unbalanced is None or balanced.shape != unbalanced.shape:
            raise ValueError('Persistent B/U channels required')
        qb, kb = self.query(balanced), self.key(balanced)
        qu, ku = self.query(unbalanced), self.key(unbalanced)
        # SGCN Eq5: B <- positive B + negative U + self B.
        b = (positive.aggregate(qb, kb, balanced),
             negative.aggregate(qb, ku, unbalanced), balanced)
        # SGCN Eq6: U <- positive U + negative B + self U.
        u = (positive.aggregate(qu, ku, unbalanced),
             negative.aggregate(qu, kb, balanced), unbalanced)
        return (self.activation(self.W_B(torch.cat(b, -1))),
                self.activation(self.W_U(torch.cat(u, -1))))


class ProductAttentionEncoder(XorAttentionEncoder):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(ProductAttentionLayer(layer) for layer in self.layers)

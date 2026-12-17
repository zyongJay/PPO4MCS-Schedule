"""Same local Q input/head as GAT-D3QN; only raw node widths differ."""
from . import bootstrap
import torch
from torch import nn
from config import TOP_K_MCS_CANDIDATES
from experiments.baselines.gat_d3qn.model import (
    Attention, Encoder as SharedEncoder, QNetwork as SharedQNetwork,
    COUNTS, NODE_COUNT, OFFSETS, DIRECTED_RELATIONS)
from .observation import LAYOUT


class Encoder(SharedEncoder):
    def __init__(self):
        nn.Module.__init__(self)
        self.snapshot_layout,self.raw_node_dims=LAYOUT,(5,5,5)
        self.input_encoders=nn.ModuleList([nn.Linear(width,64) for width in self.raw_node_dims])
        self.layers=nn.ModuleList([Attention(),Attention()])
        for kind,count in zip(('mcs','fcs','ev'),COUNTS):
            self.register_buffer('_'+kind+'_tri',torch.triu_indices(count,count,offset=1),persistent=False)
    # unsigned_edges() and forward() are inherited unchanged.


class QNetwork(SharedQNetwork):
    def __init__(self):
        nn.Module.__init__(self)
        self.encoder=Encoder()
        self.trunk=nn.Sequential(nn.Linear(64+TOP_K_MCS_CANDIDATES*67+1,512),nn.ReLU(),
            nn.Linear(512,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU())
        self.value=nn.Linear(128,1)
        self.advantage=nn.Linear(128,TOP_K_MCS_CANDIDATES)
    # Exact same forward(): own64 + TopK10*(candidate64 + relation3) + time1 = 735.

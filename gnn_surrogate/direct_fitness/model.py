"""Graph-level readout on the *unchanged* link GNN backbone."""
from torch import nn
from gnn_surrogate.models.gnn_transformer import GNNTransformer

class MeanReadout(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.regression = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, h):
        # Base GNN supplies [B,N,H]; pool each scenario independently.
        return self.regression(h.mean(dim=1))

class DirectFitnessGNN(GNNTransformer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.output_dim != 1: raise ValueError('Expected scalar output')
        self.output_projection = MeanReadout(kwargs.get('hidden_dim',192))

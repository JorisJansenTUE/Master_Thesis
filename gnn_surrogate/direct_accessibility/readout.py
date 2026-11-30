"""One query per fixed origin, shared cross-attention and MLP."""
import torch
from torch import nn

class HexagonReadout(nn.Module):
    def __init__(self, hidden, heads, dropout, n_hexagons):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(n_hexagons, hidden))
        nn.init.normal_(self.queries, std=hidden**-0.5)
        self.attention = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.regression = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, h):
        q = self.queries.unsqueeze(0).expand(h.shape[0], -1, -1)
        z, _ = self.attention(q, h, h, need_weights=False)
        return self.regression(z)


"""Unchanged GNNTransformer encoder, independent nonlinear period readouts."""
import torch
from torch import nn
from gnn_surrogate.models.gnn_transformer import GNNTransformer


class DualPeakGNN(GNNTransformer):
    def __init__(self, *, head_dim=128, **kwargs):
        super().__init__(**kwargs)
        if self.baseline_dim!=9 or self.output_dim!=2:
            raise ValueError('Expected 4 AM + 5 PM baseline inputs and 2 targets')
        self.output_projection=nn.Identity()
        hidden=kwargs.get('hidden_dim',192); dropout=kwargs.get('dropout',.1)
        def head():
            return nn.Sequential(nn.Linear(hidden+5,head_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(head_dim,1))
        self.am_head=head(); self.pm_head=head()

    def forward(self,x_static,x_dynamic,x_baseline,edge_index):
        # The inherited forward handles batched disconnected graphs and global attention.
        h=super().forward(x_static,x_dynamic,x_baseline,edge_index)
        am=torch.cat((x_baseline[:,:4],x_static[:,-1:]),dim=-1)
        pm=x_baseline[:,4:]
        if h.ndim==3:
            am=am.unsqueeze(0).expand(h.shape[0],-1,-1)
            pm=pm.unsqueeze(0).expand(h.shape[0],-1,-1)
        return torch.cat((self.am_head(torch.cat((h,am),dim=-1)),
                          self.pm_head(torch.cat((h,pm),dim=-1))),dim=-1)

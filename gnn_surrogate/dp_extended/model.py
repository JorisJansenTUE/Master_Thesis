"""Original GNN backbone; two direct delay heads with compact feature inputs."""
import torch
from torch import nn
from gnn_surrogate.models.gnn_transformer import GNNTransformer
from .features import BASELINE_DIM, PERIOD_NAMES, AM_EXTRA, PM_EXTRA, EXTRA_DYNAMIC_NAMES, scenario_features

class CompactGNN(GNNTransformer):
    def __init__(self, *, head_dim=128, **kwargs):
        if (kwargs['static_dim']!=10 or kwargs['baseline_dim']!=BASELINE_DIM
                or kwargs['dynamic_dim']!=9 or kwargs['output_dim']!=2):
            raise ValueError('Expected 43 compact encoder inputs and two outputs')
        super().__init__(**dict(kwargs,dynamic_dim=9+len(EXTRA_DYNAMIC_NAMES)))
        self.output_projection=nn.Identity()
        hidden=kwargs.get('hidden_dim',192); dropout=kwargs.get('dropout',.1)
        # Original 5 period-specific inputs + 6 new fixed + 2 derived dynamic.
        def head():
            return nn.Sequential(nn.Linear(hidden+5+len(PERIOD_NAMES)+2,head_dim),
                                 nn.GELU(),nn.Dropout(dropout),nn.Linear(head_dim,1))
        self.am_head=head();self.pm_head=head()

    def forward(self,x_static,x_dynamic,x_baseline,edge_index,road_edges,capacity_context):
        single=x_dynamic.ndim==2
        x=x_dynamic.unsqueeze(0) if single else x_dynamic
        b=x.shape[0]
        extra=scenario_features(x,road_edges,capacity_context)
        h=super().forward(x_static,torch.cat((x,extra),dim=-1),x_baseline,edge_index)
        def expand(f):return f.unsqueeze(0).expand(b,-1,-1)
        am=expand(torch.cat((x_baseline[:,:4],x_static[:,-1:],x_baseline[:,AM_EXTRA]),-1))
        pm=expand(torch.cat((x_baseline[:,4:9],x_baseline[:,PM_EXTRA]),-1))
        z=torch.cat((self.am_head(torch.cat((h,am,extra[..., [0,2]]),-1)),
                     self.pm_head(torch.cat((h,pm,extra[..., [1,2]]),-1))),-1)
        return z.squeeze(0) if single else z

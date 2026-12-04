"""Extend the existing read-only ScenarioDataset; combine the two periods in RAM."""
from pathlib import Path
import numpy as np
import torch
from gnn_surrogate.dataset.dataset import ScenarioDataset
from .common import sidecar


class DualPeakDataset(ScenarioDataset):
    def __init__(self, root, folder, ids):
        root,folder=Path(root),Path(folder)
        super().__init__(root/'gnn_static',root/'gnn_inputs',root/'dynamic',root/'targets',ids)
        self.meta,self.index,self.pm,self.pm_mask=sidecar(root,folder)
        if self.hour!=self.meta['hours'][0] or self.n_nodes!=self.meta['nodes'] or not set(ids)<=set(self.index):
            raise ValueError('Sidecar does not cover original scenarios/graph')
        if self.static_feature_names[-1]!='baseline_road_tt_s' or self.fixed['x_baseline'].shape[-1]!=4:
            raise ValueError('Unexpected AM feature schema')
        with np.load(folder/'baseline_pm.npz',allow_pickle=False) as z:
            x=z['x_baseline_pm']; tt=z['baseline_tt_s']; hour=int(z['hour'])
        if x.shape!=(self.n_nodes,5) or tt.shape!=(self.n_nodes,1) or not np.isfinite(x).all() or hour!=self.meta['hours'][1]:
            raise ValueError('Invalid PM fixed inputs')
        self.fixed['x_baseline']=torch.cat((self.fixed['x_baseline'],torch.from_numpy(x)),dim=-1)
        self.fixed['baseline_tt_pm_s']=torch.from_numpy(tt)
        # ScenarioDataset validates the original target channel internally.
        self.target_channels=['road']

    def __getitem__(self,i):
        d=super().__getitem__(i); ix=self.index[d['scenario_id']]
        pm=torch.from_numpy(self.pm[ix].copy()); mask=torch.from_numpy(self.pm_mask[ix].copy())
        if not torch.equal(mask,d['valid_mask']) or not torch.isfinite(pm).all():
            raise ValueError(f'PM eligibility/target mismatch: {d["scenario_id"]}')
        d['y_delta']=torch.cat((d['y_delta'],pm),dim=-1)
        d['valid_mask']=torch.cat((d['valid_mask'],mask),dim=-1)
        return d

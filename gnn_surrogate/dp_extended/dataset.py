"""Read existing AM/PM arrays unchanged and construct compact fixed features in RAM."""
from gnn_surrogate.dual_peak.dataset import DualPeakDataset
from gnn_surrogate.preprocessing.dynamic.scenario_features import DEFAULT_DYNAMIC_COLUMNS
from .features import fixed_features

class CompactDataset(DualPeakDataset):
    def __init__(self,root,folder,ids):
        super().__init__(root,folder,ids)
        if tuple(self.dynamic_feature_names)!=DEFAULT_DYNAMIC_COLUMNS or self.fixed['x_static'].shape[-1]!=10:
            raise ValueError('Unexpected original feature schema')
        x,edges,context,self.feature_info=fixed_features(root,folder,self.meta,self.fixed['x_baseline'],self.fixed['edge_index'])
        self.fixed['x_baseline']=x
        self.fixed['road_edges']=edges
        self.fixed['capacity_context']=context

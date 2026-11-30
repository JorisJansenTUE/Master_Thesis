"""Inherit the original unmodified delay-model encoder."""
from gnn_surrogate.models.gnn_transformer import GNNTransformer
from gnn_surrogate.direct_accessibility.readout import HexagonReadout

class DirectAccessibilityGNN(GNNTransformer):
    def __init__(self, *, n_hexagons, **kwargs):
        super().__init__(**kwargs)
        self.output_projection = HexagonReadout(kwargs.get('hidden_dim',192), kwargs.get('heads',4),
                                                kwargs.get('dropout',0.1), n_hexagons)

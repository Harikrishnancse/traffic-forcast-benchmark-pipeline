"""MTGNN built from the PyTorch Geometric Temporal layer, in BasicTS's model format."""
from dataclasses import dataclass, field

import torch
from torch import nn

from . import pygt_compat as compat  # noqa: F401  (must come before torch_geometric_temporal)
from basicts.configs import BasicTSModelConfig
from torch_geometric_temporal.nn.attention import MTGNN as PyGTMTGNN


@dataclass
class MTGNNConfig(BasicTSModelConfig):
    """Config class for MTGNN (PyG-T implementation; learns its own graph, the road graph is not used)."""

    input_len: int = field(default=None, metadata={"help": "Input sequence length."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_features: int = field(default=None, metadata={"help": "Number of sensors (nodes)."})
    dataset_name: str = field(default=None, metadata={"help": "Kept for a uniform interface; the graph is learned."})
    hidden_size: int = field(default=32, metadata={"help": "Conv / residual channels."})
    layers: int = field(default=3, metadata={"help": "Number of MTGNN layers."})
    gcn_depth: int = field(default=2, metadata={"help": "Mix-hop propagation depth."})
    subgraph_size: int = field(default=20, metadata={"help": "Neighbours kept per node in the learned graph."})
    node_dim: int = field(default=40, metadata={"help": "Node-embedding size for graph learning."})
    dropout: float = field(default=0.3, metadata={"help": "Dropout rate."})
    use_time_features: bool = field(default=True, metadata={"help": "Add time-of-day / day-of-week channels."})


class MTGNN(nn.Module):
    """Multivariate Time-series forecasting with Graph Neural Networks (Wu et al., KDD 2020). The library model emits
    all forecast steps as output channels. Output: [B, output_len, N]."""

    def __init__(self, config: MTGNNConfig):
        super().__init__()
        self.use_time_features = config.use_time_features
        h = config.hidden_size
        self.net = PyGTMTGNN(
            gcn_true=True, build_adj=True, gcn_depth=config.gcn_depth, num_nodes=config.num_features,
            kernel_set=[2, 3, 6, 7], kernel_size=7, dropout=config.dropout, subgraph_size=config.subgraph_size,
            node_dim=config.node_dim, dilation_exponential=1, conv_channels=h, residual_channels=h,
            skip_channels=2 * h, end_channels=4 * h, seq_length=config.input_len,
            in_dim=compat.n_channels(config.use_time_features), out_dim=config.output_len, layers=config.layers,
            propalpha=0.05, tanhalpha=3, layer_norm_affline=True)

    def forward(self, inputs: torch.Tensor, inputs_timestamps: torch.Tensor = None) -> torch.Tensor:
        x = compat.make_features(inputs, inputs_timestamps, self.use_time_features)   # [B, L, N, C]
        return self.net(x.permute(0, 3, 2, 1)).squeeze(-1)                            # [B, output_len, N]

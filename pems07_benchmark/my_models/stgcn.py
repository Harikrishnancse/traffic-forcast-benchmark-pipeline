"""STGCN built from the PyTorch Geometric Temporal STConv block, in BasicTS's model format."""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from . import pygt_compat as compat  # noqa: F401  (must come before torch_geometric_temporal)
from basicts.configs import BasicTSModelConfig
from torch_geometric_temporal.nn.attention import STConv


@dataclass
class STGCNConfig(BasicTSModelConfig):
    """Config class for STGCN (two PyG-T STConv blocks + linear multi-step head)."""

    input_len: int = field(default=None, metadata={"help": "Input sequence length (>= 4*(kernel_size-1)+1)."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_features: int = field(default=None, metadata={"help": "Number of sensors (nodes)."})
    dataset_name: str = field(default=None, metadata={"help": "Used to read datasets/<name>/adj_mx.pkl."})
    hidden_size: int = field(default=64, metadata={"help": "Channels of the spatio-temporal blocks."})
    kernel_size: int = field(default=3, metadata={"help": "Temporal kernel size."})
    cheb_k: int = field(default=3, metadata={"help": "Chebyshev polynomial order K of the graph convolution."})
    use_time_features: bool = field(default=True, metadata={"help": "Add time-of-day / day-of-week channels."})


class STGCN(nn.Module):
    """Spatio-Temporal Graph Convolutional Network (Yu et al., IJCAI 2018). Output: [B, output_len, N]."""

    def __init__(self, config: STGCNConfig):
        super().__init__()
        t_left = config.input_len - 4 * (config.kernel_size - 1)
        if t_left < 1:
            raise ValueError("STGCN needs input_len >= 4 * (kernel_size - 1) + 1.")
        edge_index, edge_weight = compat.load_edges(config.dataset_name)
        self.register_buffer("edge_index", edge_index, persistent=False)
        self.register_buffer("edge_weight", edge_weight, persistent=False)
        self.use_time_features = config.use_time_features
        h = config.hidden_size
        self.block1 = STConv(config.num_features, compat.n_channels(config.use_time_features), h // 2, h,
                             config.kernel_size, config.cheb_k)
        self.block2 = STConv(config.num_features, h, h // 2, h, config.kernel_size, config.cheb_k)
        self.head = nn.Linear(t_left * h, config.output_len)

    def forward(self, inputs: torch.Tensor, inputs_timestamps: torch.Tensor = None) -> torch.Tensor:
        x = compat.make_features(inputs, inputs_timestamps, self.use_time_features)   # [B, L, N, C]
        h = self.block2(self.block1(x, self.edge_index, self.edge_weight), self.edge_index, self.edge_weight)
        b, t, n, c = h.shape
        h = F.relu(h.permute(0, 2, 1, 3).reshape(b, n, t * c))
        return self.head(h).permute(0, 2, 1)               # [B, output_len, N]

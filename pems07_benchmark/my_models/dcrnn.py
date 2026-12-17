"""DCRNN built from the PyTorch Geometric Temporal layer, in BasicTS's model format."""
from dataclasses import dataclass, field

import torch
from torch import nn

from . import pygt_compat as compat  # noqa: F401  (must come before torch_geometric_temporal)
from basicts.configs import BasicTSModelConfig
from torch_geometric_temporal.nn.recurrent import DCRNN as PyGTDCRNNCell


@dataclass
class DCRNNConfig(BasicTSModelConfig):
    """Config class for DCRNN (PyG-T diffusion-convolution GRU cell + linear multi-step head)."""

    input_len: int = field(default=None, metadata={"help": "Input sequence length."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_features: int = field(default=None, metadata={"help": "Number of sensors (nodes)."})
    dataset_name: str = field(default=None, metadata={"help": "Used to read datasets/<name>/adj_mx.pkl."})
    hidden_size: int = field(default=64, metadata={"help": "Hidden size of the recurrent cell."})
    max_diffusion_step: int = field(default=2, metadata={"help": "Diffusion steps K (hops)."})
    use_time_features: bool = field(default=True, metadata={"help": "Add time-of-day / day-of-week channels."})


class DCRNN(nn.Module):
    """Diffusion Convolutional Recurrent Neural Network (Li et al., ICLR 2018), single-cell encoder.

    The library cell handles one sample on one graph, so the batch is looped. Output: [B, output_len, N]."""

    def __init__(self, config: DCRNNConfig):
        super().__init__()
        edge_index, edge_weight = compat.load_edges(config.dataset_name)
        self.register_buffer("edge_index", edge_index, persistent=False)
        self.register_buffer("edge_weight", edge_weight, persistent=False)
        self.use_time_features = config.use_time_features
        self.cell = PyGTDCRNNCell(compat.n_channels(config.use_time_features), config.hidden_size,
                                  config.max_diffusion_step)
        self.head = nn.Linear(config.hidden_size, config.output_len)

    def forward(self, inputs: torch.Tensor, inputs_timestamps: torch.Tensor = None) -> torch.Tensor:
        x = compat.make_features(inputs, inputs_timestamps, self.use_time_features)   # [B, L, N, C]
        outs = []
        for b in range(x.shape[0]):
            h = None
            for t in range(x.shape[1]):
                h = self.cell(x[b, t], self.edge_index, self.edge_weight, h)
            outs.append(self.head(h))                      # [N, output_len]
        return torch.stack(outs).permute(0, 2, 1)          # [B, output_len, N]

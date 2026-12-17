"""AGCRN built from the PyTorch Geometric Temporal layer, in BasicTS's model format."""
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import pygt_compat as compat  # noqa: F401  (must come before torch_geometric_temporal)
from basicts.configs import BasicTSModelConfig
from torch_geometric_temporal.nn.recurrent import AGCRN as PyGTAGCRNCell


@dataclass
class AGCRNConfig(BasicTSModelConfig):
    """Config class for AGCRN (PyG-T adaptive graph conv GRU cell + linear multi-step head)."""

    input_len: int = field(default=None, metadata={"help": "Input sequence length."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length."})
    num_features: int = field(default=None, metadata={"help": "Number of sensors (nodes)."})
    dataset_name: str = field(default=None, metadata={"help": "Unused (AGCRN learns its own graph); kept for a uniform config."})
    hidden_size: int = field(default=64, metadata={"help": "Hidden size of the recurrent cell."})
    embed_dim: int = field(default=10, metadata={"help": "Node-embedding size used to learn the adaptive graph."})
    cheb_k: int = field(default=2, metadata={"help": "Graph-convolution order K."})
    use_time_features: bool = field(default=True, metadata={"help": "Add time-of-day / day-of-week channels."})
    checkpoint_every: int = field(default=0, metadata={
        "help": "Recompute activations in chunks of this many time steps during backward (0 = off). "
                "Cuts GPU memory roughly input_len/checkpoint_every-fold at ~30% extra compute."})


class AGCRN(nn.Module):
    """Adaptive Graph Convolutional Recurrent Network (Bai et al., NeurIPS 2020), single-cell encoder.

    The graph is learned from node embeddings (the road graph is not used). Output: [B, output_len, N]."""

    def __init__(self, config: AGCRNConfig):
        super().__init__()
        self.use_time_features = config.use_time_features
        self.checkpoint_every = config.checkpoint_every
        self.node_embeddings = nn.Parameter(torch.randn(config.num_features, config.embed_dim))
        self.cell = PyGTAGCRNCell(config.num_features, compat.n_channels(config.use_time_features),
                                  config.hidden_size, config.cheb_k, config.embed_dim)
        self.head = nn.Linear(config.hidden_size, config.output_len)

    def _run(self, h, x_chunk):                            # x_chunk [B, T, N, C]
        for t in range(x_chunk.shape[1]):
            h = self.cell(x_chunk[:, t], self.node_embeddings, h)
        return h

    def forward(self, inputs: torch.Tensor, inputs_timestamps: torch.Tensor = None) -> torch.Tensor:
        x = compat.make_features(inputs, inputs_timestamps, self.use_time_features)   # [B, L, N, C]
        h = torch.zeros(x.shape[0], x.shape[2], self.cell.out_channels, device=x.device, dtype=x.dtype)
        step = self.checkpoint_every if (self.checkpoint_every and self.training) else x.shape[1]
        for lo in range(0, x.shape[1], step):
            chunk = x[:, lo: lo + step]
            h = checkpoint(self._run, h, chunk, use_reentrant=False) if step < x.shape[1] else self._run(h, chunk)
        return self.head(h).permute(0, 2, 1)               # [B, output_len, N]

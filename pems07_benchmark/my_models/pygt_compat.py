"""Shared helpers for the PyTorch-Geometric-Temporal model wrappers (lives outside BasicTS).

1. torch-geometric-temporal imports `torch_sparse` when it loads, but only its EvolveGCN-O layer uses it. When the
   compiled wheel is not available (e.g. recent Python / PyTorch versions) a tiny stand-in module is registered so the
   library still imports. Must run before the first `import torch_geometric_temporal`.
2. `load_edges` turns BasicTS's `datasets/<name>/adj_mx.pkl` into the (edge_index, edge_weight) tensors the library layers use.
3. `make_features` builds the [B, L, N, C] input tensor from BasicTS's `inputs` / `inputs_timestamps`.
"""
import sys
import types

import numpy as np
import torch

try:
    import torch_sparse  # noqa: F401
except ImportError:
    _stub = types.ModuleType("torch_sparse")
    _stub.SparseTensor = type("SparseTensor", (), {})
    sys.modules["torch_sparse"] = _stub


def load_edges(dataset_name: str):
    """Adjacency from BasicTS's standard location (`datasets/<dataset_name>/adj_mx.pkl`, relative to the working
    directory) -> symmetric (edge_index [2, E] long, edge_weight [E] float). Sensors with no neighbour get a self loop
    so the diffusion layers never divide by a zero degree."""
    from basicts.utils import load_adj  # BasicTS's own loader

    _, adj = load_adj(dataset_name, "original")
    adj = np.maximum(np.asarray(adj, dtype=np.float32), np.asarray(adj, dtype=np.float32).T)
    np.fill_diagonal(adj, 0.0)
    isolated = np.where(adj.sum(1) == 0)[0]
    adj[isolated, isolated] = 1.0
    src, dst = np.nonzero(adj)
    return torch.tensor(np.stack([src, dst]), dtype=torch.long), torch.tensor(adj[src, dst], dtype=torch.float32)


def make_features(inputs: torch.Tensor, inputs_timestamps, use_time_features: bool) -> torch.Tensor:
    """inputs [B, L, N] (+ inputs_timestamps [B, L, T] with time-of-day and day-of-week in [0, 1]) -> [B, L, N, C]."""
    x = inputs.unsqueeze(-1)
    if use_time_features and inputs_timestamps is not None:
        t = inputs_timestamps[..., :2]                                  # [B, L, 2]
        x = torch.cat([x, t.unsqueeze(2).expand(-1, -1, inputs.shape[2], -1)], dim=-1)
    return x


def n_channels(use_time_features: bool) -> int:
    return 1 + (2 if use_time_features else 0)

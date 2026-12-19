"""Graph helpers for the benchmark's own models (CustomGCN, CustomGNN).

NumPy-2 safe (no np.mat), and one place to add a new dataset's graph:
  * PEMS03/04/07/08: data/<DS>/<DS>.csv edge list (from, to, cost)
  * everything else : data/<DS>/<DS>_rn_adj.npy  (dense [N, N] road-network adjacency)
"""
import os

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_adjacency(dataset, num_nodes):
    """Dense [N, N] float32 adjacency for `dataset` (weights > 0 mean an edge)."""
    folder = os.path.join(REPO, 'data', dataset)
    npy = os.path.join(folder, f'{dataset}_rn_adj.npy')
    csv = os.path.join(folder, f'{dataset}.csv')
    if os.path.exists(npy):
        A = np.load(npy).astype(np.float32)
    elif os.path.exists(csv):
        from lib.predifineGraph import get_adjacency_matrix
        A, _ = get_adjacency_matrix(distance_df_filename=csv, num_of_vertices=num_nodes)
        A = np.asarray(A, dtype=np.float32)
    else:
        raise FileNotFoundError(f'No graph for {dataset}: expected {npy} or {csv}')
    if A.shape != (num_nodes, num_nodes):
        raise ValueError(f'{dataset} adjacency is {A.shape}, expected ({num_nodes}, {num_nodes})')
    A = np.nan_to_num(A)
    A = np.maximum(A, A.T)          # treat the road graph as undirected
    np.fill_diagonal(A, 0.0)
    return A


def sym_norm_adj(A):
    """Kipf & Welling normalisation  D^-1/2 (A + I) D^-1/2  as a torch tensor."""
    A = (A > 0).astype(np.float32) + np.eye(A.shape[0], dtype=np.float32)
    d = A.sum(1)
    d_inv_sqrt = np.power(d, -0.5)
    return torch.from_numpy(d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]).float()


def neighbour_mask(A, hops=1):
    """Bool [N, N] mask: True where j is within `hops` road-graph hops of i (self included)."""
    reach = (A > 0).astype(np.float32) + np.eye(A.shape[0], dtype=np.float32)
    out = reach.copy()
    for _ in range(hops - 1):
        out = ((out @ reach) > 0).astype(np.float32)
    return torch.from_numpy(out > 0)

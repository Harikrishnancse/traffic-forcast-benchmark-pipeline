"""CustomGNN: message-passing spatio-temporal GNN (graph attention + adaptive graph + temporal Transformer).

Input  x: [B, T_in, N, 3]  (value normalised, time-of-day in minutes, day-of-week index), T_in a multiple of patch_len
Output  : [B, T_out, N, 1]

  patch embed (12 steps -> 1 token) + node embedding + patch position
  L x [ temporal Transformer over each node's patches
        -> spatial message passing per patch:
             multi-head attention restricted to road-graph neighbours (`hops` hops)
           + diffusion over a learned adaptive adjacency softmax(relu(E1 E2^T))
        -> residual + LayerNorm + FFN ]
  + time-of-day / day-of-week embedding of the last input step
  flatten patches per node -> MLP -> T_out steps
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialMessagePassing(nn.Module):
    def __init__(self, dim, heads, num_nodes, adp_dim, mask, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_out = nn.Linear(dim, dim)
        self.register_buffer('mask', mask)                           # [N, N] bool, True = may attend
        self.E1 = nn.Parameter(torch.randn(num_nodes, adp_dim) * 0.1)
        self.E2 = nn.Parameter(torch.randn(num_nodes, adp_dim) * 0.1)
        self.adp_lin = nn.Linear(dim, dim)
        self.gate = nn.Linear(2 * dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):                                            # h: [B, P, N, D]
        B, P, N, D = h.shape
        x = h.reshape(B * P, N, D)
        q, k, v = self.qkv(x).reshape(B * P, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask[None, None])   # road-graph attention
        a = self.attn_out(a.transpose(1, 2).reshape(B, P, N, D))
        adp = torch.softmax(F.relu(self.E1 @ self.E2.T), dim=-1)                  # learned graph
        g = self.adp_lin(torch.einsum('nm,bpmd->bpnd', adp, h))
        z = torch.sigmoid(self.gate(torch.cat([a, g], -1)))                      # fuse the two graphs
        return self.drop(z * a + (1 - z) * g)


class STLayer(nn.Module):
    def __init__(self, dim, heads, num_nodes, adp_dim, mask, dropout):
        super().__init__()
        self.temporal = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.spatial = SpatialMessagePassing(dim, heads, num_nodes, adp_dim, mask, dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, h):                                            # [B, P, N, D]
        B, P, N, D = h.shape
        h = self.temporal(h.permute(0, 2, 1, 3).reshape(B * N, P, D)).reshape(B, N, P, D).permute(0, 2, 1, 3)
        h = self.norm1(h + self.spatial(h))
        return self.norm2(h + self.ffn(h))


class CustomGNN(nn.Module):
    def __init__(self, args_predictor, device, dim_in, dim_out):
        super().__init__()
        a = args_predictor
        self.patch_len = a.patch_len
        self.num_patches = a.input_window // a.patch_len
        self.output_window = a.output_window
        self.dim_out = dim_out
        self.dim_in = dim_in
        self.interval = getattr(a, 'interval', 5)
        self.steps_per_day = 1440 // self.interval
        D = a.hidden_dim

        self.value_embed = nn.Linear(a.patch_len * dim_in, D)
        self.node_embed = nn.Parameter(torch.randn(a.num_nodes, D) * 0.02)
        self.patch_pos = nn.Parameter(torch.randn(self.num_patches, D) * 0.02)
        self.tod_embed = nn.Embedding(self.steps_per_day, D)
        self.dow_embed = nn.Embedding(8, D)
        self.layers = nn.ModuleList(
            STLayer(D, a.num_heads, a.num_nodes, a.adp_dim, a.neighbour_mask, a.dropout) for _ in range(a.num_layers))
        self.head = nn.Sequential(
            nn.Linear((self.num_patches + 1) * D, a.head_dim), nn.GELU(), nn.Dropout(a.dropout),
            nn.Linear(a.head_dim, a.output_window * dim_out))

    def forward(self, x, select_dataset=None):
        B, T, N, C = x.shape
        x = x[:, -self.num_patches * self.patch_len:]
        vals = x[..., :self.dim_in]
        vals = vals.reshape(B, self.num_patches, self.patch_len, N, self.dim_in).permute(0, 1, 3, 2, 4)
        h = self.value_embed(vals.reshape(B, self.num_patches, N, -1))
        h = h + self.node_embed[None, None] + self.patch_pos[None, :, None]
        for layer in self.layers:
            h = layer(h)

        # calendar context of the forecast origin (raw features: minutes of day, day-of-week index)
        if C > self.dim_in + 1:
            tod = ((x[:, -1, :, self.dim_in] / self.interval).round().long() - 1) % self.steps_per_day   # [B, N]
            dow = x[:, -1, :, self.dim_in + 1].round().long().clamp(0, 7)
            cal = self.tod_embed(tod) + self.dow_embed(dow)                                            # [B, N, D]
        else:
            cal = torch.zeros(B, N, h.shape[-1], device=h.device, dtype=h.dtype)

        z = torch.cat([h.permute(0, 2, 1, 3).reshape(B, N, -1), cal], dim=-1)
        y = self.head(z).reshape(B, N, self.output_window, self.dim_out)
        return y.permute(0, 2, 1, 3)

"""CustomGCN: K-hop spectral GCN on the road graph + gated dilated temporal convolutions.

Input  x: [B, T_in, N, 1]  (normalised values; T_in a multiple of patch_len, e.g. 288)
Output  : [B, T_out, N, 1]

  patch embed (12 steps -> 1 token)  +  node embedding  +  patch position
  L x [ gated dilated temporal conv over patches -> K-hop GCN (sum_k A^k H W_k) -> residual + LayerNorm ]
  flatten patches per node -> MLP -> T_out steps
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class KHopGCN(nn.Module):
    """H' = sum_{k=0..K} A_hat^k H W_k  with A_hat = D^-1/2 (A+I) D^-1/2 (fixed, from the road graph)."""

    def __init__(self, dim, K, A_hat):
        super().__init__()
        self.K = K
        self.register_buffer('A_hat', A_hat)
        self.lins = nn.ModuleList(nn.Linear(dim, dim, bias=(k == 0)) for k in range(K + 1))

    def forward(self, h):                      # h: [B, P, N, D]
        out = self.lins[0](h)
        hk = h
        for k in range(1, self.K + 1):
            hk = torch.einsum('nm,bpmd->bpnd', self.A_hat, hk)
            out = out + self.lins[k](hk)
        return out


class GatedTemporalConv(nn.Module):
    """GLU conv along the patch axis with 'same' padding and a dilation."""

    def __init__(self, dim, kernel, dilation):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.conv = nn.Conv2d(dim, 2 * dim, kernel_size=(1, kernel), dilation=(1, dilation), padding=(0, pad))

    def forward(self, h):                      # h: [B, P, N, D]
        z = self.conv(h.permute(0, 3, 2, 1))   # [B, 2D, N, P]
        a, b = z.chunk(2, dim=1)
        return (torch.tanh(a) * torch.sigmoid(b)).permute(0, 3, 2, 1)


class STBlock(nn.Module):
    def __init__(self, dim, K, A_hat, kernel, dilation, dropout):
        super().__init__()
        self.tconv = GatedTemporalConv(dim, kernel, dilation)
        self.gcn = KHopGCN(dim, K, A_hat)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        z = self.tconv(h)
        z = F.gelu(self.gcn(z))
        return self.norm(h + self.drop(z))


class CustomGCN(nn.Module):
    def __init__(self, args_predictor, device, dim_in, dim_out):
        super().__init__()
        a = args_predictor
        self.patch_len = a.patch_len
        self.num_patches = a.input_window // a.patch_len
        self.output_window = a.output_window
        self.dim_out = dim_out
        D = a.hidden_dim

        self.value_embed = nn.Linear(a.patch_len * dim_in, D)
        self.node_embed = nn.Parameter(torch.randn(a.num_nodes, D) * 0.02)
        self.patch_pos = nn.Parameter(torch.randn(self.num_patches, D) * 0.02)
        self.blocks = nn.ModuleList(
            STBlock(D, a.cheb_k, a.A_hat, a.kernel_size, 2 ** (i % 3), a.dropout) for i in range(a.num_layers))
        self.head = nn.Sequential(
            nn.Linear(self.num_patches * D, a.head_dim), nn.GELU(), nn.Dropout(a.dropout),
            nn.Linear(a.head_dim, a.output_window * dim_out))

    def forward(self, x, select_dataset=None):
        B, T, N, C = x.shape
        x = x[:, -self.num_patches * self.patch_len:]
        x = x.reshape(B, self.num_patches, self.patch_len, N, C).permute(0, 1, 3, 2, 4)   # [B, P, N, L, C]
        h = self.value_embed(x.reshape(B, self.num_patches, N, -1))
        h = h + self.node_embed[None, None] + self.patch_pos[None, :, None]
        for blk in self.blocks:
            h = blk(h)
        h = h.permute(0, 2, 1, 3).reshape(B, N, -1)                  # [B, N, P*D]
        y = self.head(h).reshape(B, N, self.output_window, self.dim_out)
        return y.permute(0, 2, 1, 3)                                 # [B, T_out, N, C]

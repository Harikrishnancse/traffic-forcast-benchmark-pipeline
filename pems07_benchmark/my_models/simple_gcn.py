"""A simple GCN for day-ahead forecasting (24 h of 5-minute history in -> the next 24 h out), in BasicTS's model format.

Per sensor: the whole input day is embedded by one linear layer, a few graph-convolution layers (PyG `GCNConv` over the
road graph, with residual connections) let each sensor mix information from its neighbours, and one linear layer
predicts the whole next day at once. It is deliberately small and cheap, so a 288 -> 288 run takes seconds per epoch.

    inputs [B, L, N]  ->  [B, N, L]  ->  Linear(L -> H)  ->  (GCNConv + residual) x num_layers  ->  Linear(H -> output_len)
    -> prediction [B, output_len, N]
"""
from dataclasses import dataclass, field

import torch
from torch import nn

from . import pygt_compat as compat
from basicts.configs import BasicTSModelConfig
from torch_geometric.nn import GCNConv


@dataclass
class SimpleGCNConfig(BasicTSModelConfig):
    """Config class for the simple GCN."""

    input_len: int = field(default=None, metadata={"help": "Input sequence length (288 = one day of 5-minute data)."})
    output_len: int = field(default=None, metadata={"help": "Output sequence length (288 = the next day)."})
    num_features: int = field(default=None, metadata={"help": "Number of sensors (nodes)."})
    dataset_name: str = field(default=None, metadata={"help": "Used to read datasets/<name>/adj_mx.pkl."})
    hidden_size: int = field(default=64, metadata={"help": "Hidden size of the node embeddings."})
    num_layers: int = field(default=2, metadata={"help": "Number of graph-convolution layers (hops)."})
    dropout: float = field(default=0.1, metadata={"help": "Dropout rate."})
    use_time_features: bool = field(default=True, metadata={"help": "Add embeddings of the time of day and the day of "
                                                                    "the week of the last input step."})
    num_time_in_day: int = field(default=288, metadata={"help": "Steps per day (288 for 5-minute data)."})
    num_day_in_week: int = field(default=7, metadata={"help": "Days per week."})


class SimpleGCN(nn.Module):
    """Linear temporal embedding + stacked GCN layers + linear multi-step head. Output: [B, output_len, N]."""

    def __init__(self, config: SimpleGCNConfig):
        super().__init__()
        edge_index, edge_weight = compat.load_edges(config.dataset_name)
        self.register_buffer("edge_index", edge_index, persistent=False)
        self.register_buffer("edge_weight", edge_weight, persistent=False)
        h = config.hidden_size
        self.use_time_features = config.use_time_features
        self.num_time_in_day = config.num_time_in_day
        self.num_day_in_week = config.num_day_in_week

        self.embed = nn.Linear(config.input_len, h)
        if self.use_time_features:
            self.time_in_day_emb = nn.Embedding(config.num_time_in_day, h)
            self.day_in_week_emb = nn.Embedding(config.num_day_in_week, h)
        self.convs = nn.ModuleList([GCNConv(h, h) for _ in range(config.num_layers)])
        self.dropout = nn.Dropout(config.dropout)
        self.head = nn.Linear(h, config.output_len)

    def forward(self, inputs: torch.Tensor, inputs_timestamps: torch.Tensor = None) -> torch.Tensor:
        h = torch.relu(self.embed(inputs.transpose(1, 2)))                     # [B, N, H]
        if self.use_time_features and inputs_timestamps is not None:
            last = inputs_timestamps[:, -1, :2]                               # time-of-day, day-of-week in [0, 1)
            tod = (last[:, 0] * self.num_time_in_day).round().long() % self.num_time_in_day
            dow = (last[:, 1] * self.num_day_in_week).round().long() % self.num_day_in_week
            h = h + (self.time_in_day_emb(tod) + self.day_in_week_emb(dow)).unsqueeze(1)
        for conv in self.convs:
            h = h + self.dropout(torch.relu(conv(h, self.edge_index, self.edge_weight)))   # residual GCN layer
        return self.head(h).transpose(1, 2)                                   # [B, output_len, N]

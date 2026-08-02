"""
gnn/models.py
-------------
GCN and GAT node classifiers for binary (clean / laundering) node classification.

Both share the forward signature `forward(x, edge_index) -> logits[N, 2]` so the
single trainer in gnn/train.py works for either. Each model declares whether it
wants the graph symmetrized (reverse edges added) at model time; the stored PyG
`Data` object is never modified.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class GCN(nn.Module):
    """Graph Convolutional Network. GCN assumes an undirected, symmetric graph,
    so the trainer adds reverse edges for it (symmetrize_edges=True)."""
    symmetrize_edges = True

    def __init__(self, in_channels: int, hidden: int, out_channels: int = 2,
                 num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GCNConv(in_channels, out_channels))
        else:
            self.convs.append(GCNConv(in_channels, hidden))
            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden, hidden))
            self.convs.append(GCNConv(hidden, out_channels))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GAT(nn.Module):
    """Graph Attention Network. Attention handles directed edges, so the graph
    is kept directed (symmetrize_edges=False)."""
    symmetrize_edges = False

    def __init__(self, in_channels: int, hidden: int, out_channels: int = 2,
                 num_layers: int = 2, dropout: float = 0.5, heads: int = 8):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GATConv(in_channels, out_channels, heads=1,
                                      concat=False, dropout=dropout))
        else:
            self.convs.append(GATConv(in_channels, hidden, heads=heads,
                                      dropout=dropout))
            for _ in range(num_layers - 2):
                self.convs.append(GATConv(hidden * heads, hidden, heads=heads,
                                          dropout=dropout))
            self.convs.append(GATConv(hidden * heads, out_channels, heads=1,
                                      concat=False, dropout=dropout))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


def build_model(name: str, in_channels: int) -> nn.Module:
    """Instantiate a model by name using GNN_CONFIG hyperparameters."""
    from gnn.config import GNN_CONFIG
    name = name.lower()
    if name == "gcn":
        return GCN(in_channels, GNN_CONFIG.hidden_channels, out_channels=2,
                   num_layers=GNN_CONFIG.num_layers, dropout=GNN_CONFIG.dropout)
    if name == "gat":
        return GAT(in_channels, GNN_CONFIG.hidden_channels, out_channels=2,
                   num_layers=GNN_CONFIG.num_layers, dropout=GNN_CONFIG.dropout,
                   heads=GNN_CONFIG.gat_heads)
    raise ValueError(f"unknown model '{name}' (expected 'gcn' or 'gat')")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for nm in ("gcn", "gat"):
        m = build_model(nm, in_channels=13)
        print(f"{nm.upper()}  params={count_parameters(m):,}")
        print(m)
"""A small directed GNN classifier for SEAL enclosing subgraphs."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import SimpleConv, global_mean_pool


class DirectedMessageLayer(nn.Module):
    """Mean incoming/outgoing message aggregation that preserves edge direction."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.in_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mean_neighbours = SimpleConv(aggr="mean")  # parameter-free PyG mean over in-neighbours

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        incoming = self.mean_neighbours(features, edge_index)  # mean over each node's sources
        outgoing = self.mean_neighbours(features, edge_index.flip(0))  # mean over each node's targets
        return torch.relu(
            self.self_linear(features)
            + self.in_linear(incoming)
            + self.out_linear(outgoing)
        )


class SEALSubgraphClassifier(nn.Module):
    """SEAL-style graph classifier using DRNL labels and endpoint roles."""

    def __init__(self, hidden_dim: int = 32, num_layers: int = 2, max_drnl_label: int = 64) -> None:
        super().__init__()
        self.max_drnl_label = max_drnl_label
        self.label_embedding = nn.Embedding(max_drnl_label + 1, hidden_dim)
        self.role_projection = nn.Linear(2, hidden_dim)
        self.layers = nn.ModuleList(DirectedMessageLayer(hidden_dim) for _ in range(num_layers))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        graph_index: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """Return one logit per enclosing subgraph.

        ``node_features`` contains two endpoint-role columns followed by one
        integer DRNL-label column. ``graph_index`` maps every node to its graph.
        """
        roles = node_features[:, :2].float()
        labels = node_features[:, 2].long().clamp(0, self.max_drnl_label)
        hidden = self.label_embedding(labels) + self.role_projection(roles)
        for layer in self.layers:
            hidden = layer(hidden, edge_index)

        return self.classifier(global_mean_pool(hidden, graph_index, size=num_graphs)).squeeze(1)

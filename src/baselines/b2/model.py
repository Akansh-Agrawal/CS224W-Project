"""A small directed GNN classifier for SEAL enclosing subgraphs."""

from __future__ import annotations

import torch
from torch import nn


class DirectedMessageLayer(nn.Module):
    """Mean incoming/outgoing message aggregation that preserves edge direction."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.in_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        incoming = torch.zeros_like(features)
        outgoing = torch.zeros_like(features)
        if edge_index.numel() > 0:
            source, target = edge_index
            incoming.index_add_(0, target, features[source])
            outgoing.index_add_(0, source, features[target])

            in_degree = torch.bincount(target, minlength=len(features)).clamp_min(1).unsqueeze(1)
            out_degree = torch.bincount(source, minlength=len(features)).clamp_min(1).unsqueeze(1)
            incoming = incoming / in_degree
            outgoing = outgoing / out_degree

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

        pooled = torch.zeros(num_graphs, hidden.shape[1], device=hidden.device)
        pooled.index_add_(0, graph_index, hidden)
        sizes = torch.bincount(graph_index, minlength=num_graphs).clamp_min(1).unsqueeze(1)
        return self.classifier(pooled / sizes).squeeze(1)

"""Query-conditioned directed message-passing model for M0."""

from __future__ import annotations

import torch
from torch import nn

from .data import LOG_MASS_INDEX


class DirectedQueryLayer(nn.Module):
    """Aggregate visible incoming and outgoing neighbors separately."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.in_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        incoming = torch.zeros_like(features)
        outgoing = torch.zeros_like(features)
        if edge_index.numel():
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


class M0LinkPredictor(nn.Module):
    """Score directed prey-to-consumer queries on a visible graph."""

    def __init__(
        self,
        node_feature_dim: int,
        pair_feature_dim: int = 4,
        hidden_dim: int = 32,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if node_feature_dim < 1 or pair_feature_dim < 1:
            raise ValueError("feature dimensions must be positive")
        if hidden_dim < 1 or num_layers < 1:
            raise ValueError("hidden_dim and num_layers must be positive")

        self.node_init = nn.Sequential(
            nn.Linear(node_feature_dim + 1, hidden_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList(
            DirectedQueryLayer(hidden_dim) for _ in range(num_layers)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2 + node_feature_dim * 2 + 1 + pair_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        queries: torch.Tensor,
        pair_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return one logit per ``(prey, consumer)`` query.

        ``queries`` has shape ``(num_queries, 2)`` and stores source/prey first,
        target/consumer second. Each query gets its own target indicator bit.
        """
        if queries.ndim != 2 or queries.shape[1] != 2:
            raise ValueError("queries must have shape (num_queries, 2)")
        if pair_features.shape[0] != queries.shape[0]:
            raise ValueError("pair_features and queries must have equal row counts")

        outputs = []
        for query, pair in zip(queries, pair_features):
            source, target = query
            indicator = torch.zeros(
                (node_features.shape[0], 1),
                dtype=node_features.dtype,
                device=node_features.device,
            )
            indicator[target, 0] = 1.0
            hidden = self.node_init(torch.cat([node_features, indicator], dim=1))
            for layer in self.layers:
                hidden = layer(hidden, edge_index)

            source_features = node_features[source]
            target_features = node_features[target]
            log_mass_difference = (
                source_features[LOG_MASS_INDEX] - target_features[LOG_MASS_INDEX]
            ).reshape(1)
            decoder_input = torch.cat(
                [
                    hidden[source],
                    hidden[target],
                    source_features,
                    target_features,
                    log_mass_difference,
                    pair,
                ]
            )
            outputs.append(self.decoder(decoder_input))

        if not outputs:
            return torch.empty(0, device=node_features.device)
        return torch.cat(outputs)

"""Query-conditioned directed message-passing model for M0.

Eq. 1 encoder (labelling trick: the consumer is flagged, separate in and out
mean aggregators) and Eq. 2 pair decoder. The forward pass is batched over
consumers: one pass flags ``B`` consumers and scores every resource for each,
which is the same computation as running the network once per pair.
"""

from __future__ import annotations

import numpy as np
import torch

from src.models.common.graph import WebGraph
from src.models.common.layers import (
    PairDecoder,
    QueryGATEncoder,
    QueryLinkPredictor,
    QueryMessagePassingEncoder,
)


class _PairScoringMixin:
    """Score selected prey-consumer pairs from any M0 encoder variant."""

    @torch.no_grad()
    def score_pairs(self, graph: WebGraph, queries: np.ndarray, chunk: int = 64) -> np.ndarray:
        """Return logits for ``(prey, consumer)`` queries in their input order.

        Consumers are deduplicated so each query-conditioned graph is encoded
        once per chunk, then the requested prey scores are gathered.
        """
        if chunk < 1:
            raise ValueError("chunk must be positive")
        queries = np.asarray(queries, dtype=int).reshape(-1, 2)
        if not len(queries):
            return np.empty(0, dtype=np.float64)
        consumers, inverse = np.unique(queries[:, 1], return_inverse=True)
        logits = np.zeros((len(consumers), graph.num_nodes), dtype=np.float64)
        self.eval()
        for start in range(0, len(consumers), chunk):
            batch = torch.as_tensor(consumers[start : start + chunk], dtype=torch.long)
            logits[start : start + chunk] = self(graph, batch).double().cpu().numpy()
        return logits[inverse, queries[:, 0]]


class M0LinkPredictor(_PairScoringMixin, QueryLinkPredictor):
    """``forward(graph, consumers)`` returns ``(B, n)`` logits for prey ``v -> consumers[b]``."""

    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int = 48,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        if node_feature_dim < 1:
            raise ValueError("node_feature_dim must be positive")
        if hidden_dim < 1 or num_layers < 1:
            raise ValueError("hidden_dim and num_layers must be positive")
        super().__init__(
            QueryMessagePassingEncoder(node_feature_dim, hidden_dim, num_layers, dropout),
            PairDecoder(hidden_dim, node_feature_dim),
        )


class M0GATLinkPredictor(_PairScoringMixin, QueryLinkPredictor):
    """M0 with a directed GAT encoder and the same pair decoder."""

    def __init__(
        self,
        node_feature_dim: int,
        hidden_dim: int = 48,
        num_layers: int = 3,
        dropout: float = 0.1,
        heads: int = 4,
    ) -> None:
        if node_feature_dim < 1:
            raise ValueError("node_feature_dim must be positive")
        if hidden_dim < 1 or num_layers < 1 or heads < 1:
            raise ValueError("hidden_dim, num_layers, and heads must be positive")
        super().__init__(
            QueryGATEncoder(node_feature_dim, hidden_dim, num_layers, dropout, heads),
            PairDecoder(hidden_dim, node_feature_dim),
        )

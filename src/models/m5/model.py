"""M5: a directed graph residual on the published B1 random-forest stack.

For a prey ``v`` and consumer ``u``, M5 implements the proposal's equation::

    s(v, u) = logit(p_B1(v, u)) + Delta_theta(v, u)

``Delta_theta`` is the same query-conditioned directed message-passing
backbone used by M1.  B1's score is supplied by the graph builder as an
``(prey, consumer)`` logit matrix, so the residual model cannot accidentally
refit or inspect evaluator labels.
"""

from __future__ import annotations

import torch

from src.models.common.graph import WebGraph
from src.models.common.layers import QueryLinkPredictor


class B1ResidualPredictor(QueryLinkPredictor):
    """Add a learned graph correction to the fixed B1 logit for every pair."""

    def forward(self, graph: WebGraph, consumers: torch.Tensor) -> torch.Tensor:
        residual = super().forward(graph, consumers)
        try:
            b1_logits = graph.extra["b1_logits"]
        except KeyError as error:
            raise ValueError("M5 graphs require graph.extra['b1_logits']") from error
        if b1_logits.shape != (graph.num_nodes, graph.num_nodes):
            raise ValueError("B1 logits must have shape (num_nodes, num_nodes)")
        return b1_logits[:, consumers].T + residual

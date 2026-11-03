"""Leakage-safe graph and pair features used by M0."""

from __future__ import annotations

import numpy as np


def pair_features(
    num_nodes: int,
    visible_edges: np.ndarray,
    queries: np.ndarray,
) -> np.ndarray:
    """Build structural pair features from visible edges only.

    Features are shared predecessors, shared successors, reverse-link flag,
    and the visible edge density. The query edge is never added.
    """
    edges = np.asarray(visible_edges, dtype=int)
    queries = np.asarray(queries, dtype=int)
    adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
    adjacency[edges[:, 0], edges[:, 1]] = True
    predecessors = adjacency.T @ adjacency
    successors = adjacency @ adjacency.T
    density = len(edges) / max(num_nodes * (num_nodes - 1), 1)

    return np.asarray(
        [
            [
                predecessors[source, target],
                successors[source, target],
                adjacency[target, source],
                density,
            ]
            for source, target in queries
        ],
        dtype=np.float32,
    )

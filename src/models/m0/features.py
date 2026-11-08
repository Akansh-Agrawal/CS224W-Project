"""Leakage-safe structural pair features ``z(u, v)`` used by M0 (Eq. 2)."""

from __future__ import annotations

import numpy as np
import torch

from src.models.common.graph import dense_adjacency, structural_pair_features


def pair_features(
    num_nodes: int,
    visible_edges: np.ndarray,
    queries: np.ndarray,
) -> np.ndarray:
    """Structural features of ``(prey, consumer)`` queries from visible edges only.

    Returns the eight signals of ``src.models.common.graph.structural_pair_features``
    (diet and consumer similarity, reverse link, degrees, two-step paths) for
    each query. The query edge itself is never added to the graph.
    """
    queries = np.asarray(queries, dtype=int).reshape(-1, 2)
    adjacency = torch.from_numpy(dense_adjacency(num_nodes, visible_edges))
    consumers, inverse = np.unique(queries[:, 1], return_inverse=True)
    features = structural_pair_features(adjacency, torch.as_tensor(consumers, dtype=torch.long))
    return features[torch.as_tensor(inverse), torch.as_tensor(queries[:, 0])].numpy()

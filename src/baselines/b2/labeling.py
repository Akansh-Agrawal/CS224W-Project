"""SEAL-style structural labels for enclosing subgraphs."""

from __future__ import annotations

import networkx as nx
import numpy as np

from .subgraph import EnclosingSubgraph


def drnl_labels(subgraph: EnclosingSubgraph) -> np.ndarray:
    """Return Double-Radius Node Labels used by the original SEAL method.

    DRNL uses undirected distances for a structural label while the enclosing
    subgraph itself remains directed. Endpoint-role features below distinguish
    source from target for directed food-web link prediction.
    """
    graph = nx.Graph()
    graph.add_nodes_from(range(subgraph.num_nodes))
    graph.add_edges_from(map(tuple, subgraph.edge_index.T))

    source = subgraph.source_index
    target = subgraph.target_index
    distance_to_source = nx.single_source_shortest_path_length(graph, source)
    distance_to_target = nx.single_source_shortest_path_length(graph, target)

    labels = np.zeros(subgraph.num_nodes, dtype=np.int64)
    for node in range(subgraph.num_nodes):
        if node not in distance_to_source or node not in distance_to_target:
            labels[node] = 0
            continue

        d_source = distance_to_source[node]
        d_target = distance_to_target[node]
        distance_sum = d_source + d_target
        quotient, remainder = divmod(distance_sum, 2)
        labels[node] = 1 + min(d_source, d_target) + quotient * (quotient + remainder - 1)

    labels[source] = 1
    labels[target] = 1
    return labels


def endpoint_role_features(subgraph: EnclosingSubgraph) -> np.ndarray:
    """Return two columns identifying source and target endpoint roles."""
    roles = np.zeros((subgraph.num_nodes, 2), dtype=np.float32)
    roles[subgraph.source_index, 0] = 1.0
    roles[subgraph.target_index, 1] = 1.0
    return roles


def structural_features(subgraph: EnclosingSubgraph) -> np.ndarray:
    """Return endpoint roles plus the integer DRNL label for each local node."""
    return np.column_stack([endpoint_role_features(subgraph), drnl_labels(subgraph)])

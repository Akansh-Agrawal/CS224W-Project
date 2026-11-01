"""Directed enclosing-subgraph extraction for the project-native SEAL baseline."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class EnclosingSubgraph:
    """A local directed graph representing one candidate link ``source -> target``."""

    node_ids: np.ndarray
    edge_index: np.ndarray
    source_index: int
    target_index: int

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)


def _visible_graph(num_nodes: int, visible_edges: np.ndarray) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(map(tuple, np.asarray(visible_edges, dtype=int)))
    return graph


def extract_enclosing_subgraph(
    *,
    num_nodes: int,
    visible_edges: np.ndarray,
    candidate: tuple[int, int],
    hops: int = 1,
    max_nodes_per_hop: int | None = None,
    seed: int = 0,
) -> EnclosingSubgraph:
    """Extract a directed h-hop enclosing subgraph around an absent candidate.

    Neighborhood expansion treats incoming and outgoing adjacent nodes as local
    context, while the returned ``edge_index`` preserves each edge direction.
    The candidate edge must be absent from the visible graph: this prevents a
    target label from entering the model input graph.
    """
    if hops < 0:
        raise ValueError("hops must be non-negative.")
    if max_nodes_per_hop is not None and max_nodes_per_hop < 1:
        raise ValueError("max_nodes_per_hop must be positive when provided.")

    source, target = candidate
    if source == target:
        raise ValueError("self-links are not valid candidate links.")
    if not (0 <= source < num_nodes and 0 <= target < num_nodes):
        raise ValueError("candidate endpoints must be valid node IDs.")

    graph = _visible_graph(num_nodes, visible_edges)
    if graph.has_edge(source, target):
        raise ValueError("candidate is already a visible edge and must not be scored.")

    rng = np.random.default_rng(seed)
    nodes = {source, target}
    fringe = {source, target}

    for _ in range(hops):
        expanded = set()
        for node in fringe:
            expanded.update(graph.predecessors(node))
            expanded.update(graph.successors(node))
        expanded.difference_update(nodes)

        ordered = sorted(expanded)
        if max_nodes_per_hop is not None and len(ordered) > max_nodes_per_hop:
            ordered = sorted(rng.choice(ordered, size=max_nodes_per_hop, replace=False).tolist())

        fringe = set(ordered)
        nodes.update(fringe)
        if not fringe:
            break

    # Endpoints always occupy indices 0 and 1; remaining IDs are deterministic.
    node_ids = np.asarray([source, target] + sorted(nodes - {source, target}), dtype=int)
    local_id = {node: index for index, node in enumerate(node_ids)}
    local_edges = [
        (local_id[left], local_id[right])
        for left, right in graph.edges()
        if left in local_id and right in local_id
    ]
    edge_index = (
        np.asarray(local_edges, dtype=int).T
        if local_edges
        else np.empty((2, 0), dtype=int)
    )

    return EnclosingSubgraph(
        node_ids=node_ids,
        edge_index=edge_index,
        source_index=0,
        target_index=1,
    )

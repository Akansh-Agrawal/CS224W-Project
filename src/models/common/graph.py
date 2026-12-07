"""Leakage-safe graph inputs for the batched models.

Everything here is computed from a web's node traits and the links a model is
allowed to see. Callers pass visible links only; hidden test links never enter.
Edges are ``(prey, consumer)``, so ``adjacency[prey, consumer] = 1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from torch_geometric.data import Data

from src.models.m0.data import LOG_MASS_INDEX


# Mean and standard deviation of observed log10 body mass over all 290 webs.
# Computed from node traits only (no links), so they are a fixed transform.
LOG_MASS_MEAN = -3.27
LOG_MASS_STD = 2.92
NUM_PAIR_FEATURES = 8
PATH_CAP = 4
_DEVICE = torch.device("cpu")


def set_device(name: str) -> torch.device:
    """Device every web graph is moved to (``cpu`` or ``mps``/``cuda`` for large models)."""
    global _DEVICE
    _DEVICE = torch.device(name)
    return _DEVICE


def get_device() -> torch.device:
    return _DEVICE


@dataclass(init=False)
class WebGraph:
    """Compatibility wrapper around a PyG graph for one visible web.

    PyG ``Data`` is the canonical store for node, edge, and graph-derived
    tensors. Legacy fields reference that store, preserving the model-facing
    API without changing existing message-passing calculations.
    """

    node_features: torch.Tensor
    adjacency: torch.Tensor
    in_mean: torch.Tensor
    out_mean: torch.Tensor
    trophic_level: torch.Tensor | None
    path_lengths: tuple[torch.Tensor, torch.Tensor] | None
    extra: dict[str, Any]
    pyg_data: Data = field(init=False, repr=False, compare=False)

    def __init__(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
        in_mean: torch.Tensor,
        out_mean: torch.Tensor,
        trophic_level: torch.Tensor | None = None,
        path_lengths: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra: dict[str, Any] | None = None,
        *,
        pyg_data: Data | None = None,
    ) -> None:
        extra = dict(extra or {})
        edge_index = extra.get("edge_index")
        if pyg_data is None:
            if edge_index is None:
                edge_index = (adjacency > 0).nonzero(as_tuple=False).T.contiguous()
            edge_index = torch.as_tensor(edge_index, dtype=torch.long, device=node_features.device)
            extra["edge_index"] = edge_index
            pyg_data = Data(
                x=node_features,
                edge_index=edge_index,
                adjacency=adjacency,
                in_mean=in_mean,
                out_mean=out_mean,
                trophic_level=trophic_level,
                path_lengths=path_lengths,
                extra=extra,
            )
        self._bind_data(pyg_data)
        if not self.pyg_data.validate(raise_on_error=False):
            raise ValueError("invalid PyG graph: edge_index must reference existing nodes")

    def _bind_data(self, data: Data) -> None:
        """Bind legacy fields as references to the canonical PyG attributes."""
        self.pyg_data = data
        self.node_features = data.x
        self.adjacency = data.adjacency
        self.in_mean = data.in_mean
        self.out_mean = data.out_mean
        self.trophic_level = getattr(data, "trophic_level", None)
        self.path_lengths = getattr(data, "path_lengths", None)
        self.extra = data.extra
        # Keep the legacy lookup pointing at the canonical PyG edge tensor.
        self.extra["edge_index"] = data.edge_index

    @classmethod
    def from_pyg_data(cls, data: Data) -> "WebGraph":
        """Wrap a previously constructed PyG graph without copying its tensors."""
        instance = cls.__new__(cls)
        instance._bind_data(data)
        return instance

    @property
    def edge_index(self) -> torch.Tensor:
        return self.pyg_data.edge_index

    @property
    def num_nodes(self) -> int:
        return int(self.pyg_data.num_nodes)

    @property
    def device(self) -> torch.device:
        return self.node_features.device

    def to(self, device: torch.device) -> "WebGraph":
        # Clone first because PyG's Data.to() moves its attributes in place.
        return self.from_pyg_data(self.pyg_data.clone().to(device))


def standardize_features(node_features: np.ndarray) -> np.ndarray:
    """Standardize log body mass with fixed corpus constants."""
    features = np.array(node_features, dtype=np.float32, copy=True)
    features[:, LOG_MASS_INDEX] = (features[:, LOG_MASS_INDEX] - LOG_MASS_MEAN) / LOG_MASS_STD
    return features


def dense_adjacency(num_nodes: int, edges: np.ndarray) -> np.ndarray:
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    if len(edges):
        adjacency[edges[:, 0], edges[:, 1]] = 1.0
    return adjacency


def trophic_levels(adjacency: np.ndarray) -> np.ndarray:
    """MacKay et al. (2020) trophic levels from visible links.

    Minimizes the squared deviation of ``h[consumer] - h[prey]`` from one.
    Each connected component is shifted so that its basal species average one.
    """
    adjacency = np.asarray(adjacency, dtype=np.float64)
    num_nodes = len(adjacency)
    in_degree = adjacency.sum(0)
    out_degree = adjacency.sum(1)
    laplacian = (
        np.diag(in_degree + out_degree) - adjacency - adjacency.T + 1e-3 * np.eye(num_nodes)
    )
    levels = np.linalg.solve(laplacian, in_degree - out_degree)
    num_components, labels = connected_components(adjacency + adjacency.T > 0, directed=False)
    shifted = np.zeros(num_nodes)
    for component in range(num_components):
        members = np.flatnonzero(labels == component)
        if len(members) == 1:
            continue
        basal = members[in_degree[members] == 0]
        reference = levels[basal].mean() if len(basal) else levels[members].min()
        shifted[members] = levels[members] - reference
    return 1.0 + shifted


def omnivory(adjacency: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Per consumer: standard deviation of its prey's trophic levels (0 with fewer than two prey)."""
    adjacency = np.asarray(adjacency) > 0
    spread = np.zeros(len(adjacency))
    for consumer in range(len(adjacency)):
        prey = np.flatnonzero(adjacency[:, consumer])
        if len(prey) > 1:
            spread[consumer] = levels[prey].std()
    return spread


def shortest_paths(adjacency: torch.Tensor, cap: int = PATH_CAP) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward and backward directed path lengths, capped; ``cap + 1`` means unreachable."""
    outputs = []
    for matrix in (adjacency, adjacency.T):
        num_nodes = matrix.shape[0]
        step = (matrix > 0).float()
        lengths = torch.full((num_nodes, num_nodes), cap + 1, dtype=torch.long)
        lengths.fill_diagonal_(0)
        reached = torch.eye(num_nodes)
        frontier = torch.eye(num_nodes)
        for distance in range(1, cap + 1):
            frontier = ((frontier @ step) > 0).float() * (1 - reached)
            lengths[frontier > 0] = distance
            reached = reached + frontier
        outputs.append(lengths)
    return outputs[0], outputs[1]


def _mean_operators(adjacency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-normalized operators: ``in_mean @ h`` averages prey, ``out_mean @ h`` consumers."""
    prey_of = adjacency.T
    consumers_of = adjacency
    in_mean = prey_of / prey_of.sum(1, keepdim=True).clamp_min(1.0)
    out_mean = consumers_of / consumers_of.sum(1, keepdim=True).clamp_min(1.0)
    return in_mean, out_mean


def build_web_graph(
    node_features: np.ndarray,
    visible_edges: np.ndarray,
    *,
    with_trophic: bool = False,
    with_paths: bool = False,
) -> WebGraph:
    """Build the tensors one model needs from traits and visible links only."""
    num_nodes = len(node_features)
    adjacency_np = dense_adjacency(num_nodes, visible_edges)
    adjacency = torch.from_numpy(adjacency_np)
    in_mean, out_mean = _mean_operators(adjacency)
    trophic = None
    if with_trophic:
        trophic = torch.tensor(trophic_levels(adjacency_np), dtype=torch.float32)
    paths = shortest_paths(adjacency) if with_paths else None
    return WebGraph(
        node_features=torch.from_numpy(standardize_features(node_features)),
        adjacency=adjacency,
        in_mean=in_mean,
        out_mean=out_mean,
        trophic_level=trophic,
        path_lengths=paths,
        extra={
            "edge_index": torch.as_tensor(
                np.asarray(visible_edges, dtype=np.int64).reshape(-1, 2).T.copy(), dtype=torch.long
            )
        },
    ).to(_DEVICE)


def pair_inputs(node_features: torch.Tensor, consumers: torch.Tensor) -> torch.Tensor:
    """``[x_u, x_v, log m_v - log m_u]`` for each consumer ``u`` and every resource ``v``."""
    batch, num_nodes = len(consumers), node_features.shape[0]
    consumer_features = node_features[consumers][:, None, :].expand(batch, num_nodes, -1)
    resource_features = node_features[None, :, :].expand(batch, num_nodes, -1)
    mass_difference = (
        resource_features[..., LOG_MASS_INDEX] - consumer_features[..., LOG_MASS_INDEX]
    )[..., None]
    return torch.cat([consumer_features, resource_features, mass_difference], dim=-1)


def structural_pair_features(adjacency: torch.Tensor, consumers: torch.Tensor) -> torch.Tensor:
    """Structural signals ``z(u, v)`` from the visible adjacency, shape ``(B, n, 8)``.

    0 share of diet-similar consumers of u that eat v
    1 share of v's look-alike resources that u eats
    2 reverse link (v eats u)
    3 log in-degree of u      4 log out-degree of v
    5 log in-degree of v      6 log out-degree of u
    7 normalized two-step count (consumers sharing prey with u that eat v)
    """
    num_nodes = adjacency.shape[0]
    eps = 1e-6
    diets = adjacency
    consumer_norm = diets.norm(dim=0).clamp_min(eps)
    consumer_similarity = (diets.T @ diets) / (consumer_norm[:, None] * consumer_norm[None, :])
    consumer_similarity.fill_diagonal_(0)
    resource_norm = diets.norm(dim=1).clamp_min(eps)
    resource_similarity = (diets @ diets.T) / (resource_norm[:, None] * resource_norm[None, :])
    resource_similarity.fill_diagonal_(0)

    similar = consumer_similarity[consumers]
    f0 = (similar @ diets.T) / similar.sum(1, keepdim=True).clamp_min(eps)
    f1 = (
        (resource_similarity @ diets[:, consumers])
        / resource_similarity.sum(1, keepdim=True).clamp_min(eps)
    ).T
    f2 = diets[consumers, :]
    in_degree = diets.sum(0)
    out_degree = diets.sum(1)
    batch = len(consumers)
    f3 = torch.log1p(in_degree[consumers])[:, None].expand(-1, num_nodes)
    f4 = torch.log1p(out_degree)[None, :].expand(batch, -1)
    f5 = torch.log1p(in_degree)[None, :].expand(batch, -1)
    f6 = torch.log1p(out_degree[consumers])[:, None].expand(-1, num_nodes)
    shared_prey = diets.T @ diets
    f7 = (shared_prey[consumers] @ diets.T) / (
        in_degree[consumers][:, None].clamp_min(1) * out_degree[None, :].clamp_min(1)
    )
    return torch.stack([f0, f1, f2, f3, f4, f5, f6, f7], dim=-1)

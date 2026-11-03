"""Training helpers for M0's internal visible-link split."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch import nn

from .features import pair_features
from .model import M0LinkPredictor


def _unknown_pairs(num_nodes: int, visible_edges: np.ndarray) -> np.ndarray:
    visible = set(map(tuple, np.asarray(visible_edges, dtype=int)))
    return np.asarray(
        [
            (source, target)
            for source in range(num_nodes)
            for target in range(num_nodes)
            if source != target and (source, target) not in visible
        ],
        dtype=int,
    )


def _edge_index(edges: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(np.asarray(edges, dtype=int).T, dtype=torch.long, device=device)


def fit_m0(
    node_features: np.ndarray,
    visible_edges: np.ndarray,
    *,
    seed: int = 0,
    epochs: int = 30,
    hidden_dim: int = 32,
    num_layers: int = 2,
    negative_ratio: int = 1,
) -> M0LinkPredictor:
    """Fit M0 using internally withheld visible links and noisy negatives."""
    if epochs < 1 or negative_ratio < 1:
        raise ValueError("epochs and negative_ratio must be positive")

    visible = np.asarray(visible_edges, dtype=int)
    if len(visible) < 2:
        raise ValueError("M0 requires at least two visible links")
    rng = random.Random(seed)
    ordered = sorted(map(tuple, visible))
    inner_count = max(1, int(0.8 * len(ordered)))
    inner_edges = np.asarray(rng.sample(ordered, inner_count), dtype=int)
    positive = np.asarray(sorted(set(ordered) - set(map(tuple, inner_edges))), dtype=int)
    if len(positive) == 0:
        raise ValueError("M0 could not create an internal positive set")

    unknown = _unknown_pairs(len(node_features), visible)
    negative_count = min(len(unknown), negative_ratio * len(positive))
    negative = unknown[rng.sample(range(len(unknown)), negative_count)]
    queries = np.concatenate([positive, negative])
    labels = torch.tensor([1.0] * len(positive) + [0.0] * len(negative))

    torch.manual_seed(seed)
    model = M0LinkPredictor(
        node_features.shape[1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    features = torch.tensor(node_features, dtype=torch.float32)
    edges = _edge_index(inner_edges, features.device)
    pairs = torch.tensor(pair_features(len(node_features), inner_edges, queries))

    model.train()
    loss_function = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(features, edges, torch.tensor(queries), pairs)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()
    return model


def score_m0(
    model: M0LinkPredictor,
    node_features: np.ndarray,
    visible_edges: np.ndarray,
    candidate_pairs: np.ndarray,
) -> np.ndarray:
    """Score candidates using the complete visible graph."""
    features = torch.tensor(node_features, dtype=torch.float32)
    queries = np.asarray(candidate_pairs, dtype=int)
    edges = _edge_index(np.asarray(visible_edges, dtype=int), features.device)
    pairs = torch.tensor(pair_features(len(node_features), visible_edges, queries))
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(features, edges, torch.tensor(queries), pairs)).numpy()

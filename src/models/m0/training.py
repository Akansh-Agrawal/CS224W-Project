"""Per-web M0 training: the team's original reading of M0 (an extra row).

The model is trained only on the test web's visible links. A fresh 20% of the
training links is hidden at every step and used as targets (masked links,
weighted BCE over all non-visible pairs), and 10% of the visible links are held
out once for early stopping. The final hidden test links never enter.

The zero-shot M0 used by the hypotheses is M1 before adaptation; see
``src.models.m1``.
"""

from __future__ import annotations

import numpy as np
import torch

from src.models.common.graph import WebGraph, build_web_graph
from src.models.common.training import TrainingConfig, WebRecord, hide_links, pretrain, score_probabilities
from .model import M0GATLinkPredictor, M0LinkPredictor

PER_WEB_CONFIG = TrainingConfig(steps=1000, eval_every=50, patience=4)
MIN_VISIBLE_LINKS = 10


def _build_graph(web: WebRecord, visible: np.ndarray, training: bool, rng: np.random.Generator | None) -> WebGraph:
    return build_web_graph(web.node_features, visible)


def fit_m0(
    node_features: np.ndarray,
    visible_edges: np.ndarray,
    *,
    seed: int = 0,
    config: TrainingConfig = PER_WEB_CONFIG,
    hidden_dim: int = 48,
    num_layers: int = 3,
    validation_fraction: float = 0.1,
    architecture: str = "mean",
) -> M0LinkPredictor | M0GATLinkPredictor:
    """Fit M0 on one web's visible links, early-stopped on an inner held-out set."""
    visible = np.asarray(visible_edges, dtype=int).reshape(-1, 2)
    if len(visible) < MIN_VISIBLE_LINKS:
        raise ValueError(f"per-web M0 requires at least {MIN_VISIBLE_LINKS} visible links")
    inner, held_out = hide_links(visible, validation_fraction, np.random.default_rng([seed, 7]))
    web = WebRecord(web_id=0, web_name="", node_features=node_features, edges=inner)
    torch.manual_seed(seed)
    if architecture == "gat":
        model = M0GATLinkPredictor(node_features.shape[1], hidden_dim=hidden_dim, num_layers=num_layers)
    elif architecture == "mean":
        model = M0LinkPredictor(node_features.shape[1], hidden_dim=hidden_dim, num_layers=num_layers)
    else:
        raise ValueError(f"unknown M0 architecture: {architecture}")
    model, _ = pretrain(model, [web], [(web, inner, held_out)], _build_graph, config, seed=seed)
    return model


def score_m0(
    model: M0LinkPredictor,
    node_features: np.ndarray,
    visible_edges: np.ndarray,
    candidate_pairs: np.ndarray,
) -> np.ndarray:
    """Probabilities of candidate ``(prey, consumer)`` pairs on the full visible graph."""
    graph = build_web_graph(node_features, visible_edges)
    probabilities = score_probabilities(model, graph)
    candidates = np.asarray(candidate_pairs, dtype=int).reshape(-1, 2)
    return probabilities[candidates[:, 0], candidates[:, 1]]

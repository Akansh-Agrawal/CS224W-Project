"""Pretraining and target-web adaptation for M1."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from src.models.m0.features import pair_features
from src.models.m0.model import M0LinkPredictor


@dataclass(frozen=True)
class WebTrainingExamples:
    node_features: np.ndarray
    graph_edges: np.ndarray
    queries: np.ndarray
    labels: np.ndarray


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


def build_web_examples(
    node_features: np.ndarray,
    visible_edges: np.ndarray,
    *,
    seed: int,
    negative_ratio: int = 1,
) -> WebTrainingExamples:
    """Create leakage-safe internal examples from one visible web."""
    if negative_ratio < 1:
        raise ValueError("negative_ratio must be positive")
    visible = np.asarray(visible_edges, dtype=int)
    if len(visible) < 2:
        raise ValueError("M1 requires at least two visible links per web")

    rng = random.Random(seed)
    ordered = sorted(map(tuple, visible))
    inner_count = max(1, int(0.8 * len(ordered)))
    inner_edges = np.asarray(rng.sample(ordered, inner_count), dtype=int)
    positive = np.asarray(sorted(set(ordered) - set(map(tuple, inner_edges))), dtype=int)
    unknown = _unknown_pairs(len(node_features), visible)
    negative_count = min(len(unknown), negative_ratio * len(positive))
    if negative_count == 0:
        raise ValueError("M1 could not create negative examples")
    negative = unknown[rng.sample(range(len(unknown)), negative_count)]
    return WebTrainingExamples(
        node_features=np.asarray(node_features, dtype=np.float32),
        graph_edges=inner_edges,
        queries=np.concatenate([positive, negative]),
        labels=np.asarray([1.0] * len(positive) + [0.0] * len(negative), dtype=np.float32),
    )


def _score_logits(model: M0LinkPredictor, examples: WebTrainingExamples) -> torch.Tensor:
    features = torch.tensor(examples.node_features, dtype=torch.float32)
    edges = torch.tensor(examples.graph_edges.T, dtype=torch.long)
    queries = torch.tensor(examples.queries, dtype=torch.long)
    pairs = torch.tensor(
        pair_features(len(examples.node_features), examples.graph_edges, examples.queries)
    )
    return model(features, edges, queries, pairs)


def pretrain_m1(
    training_examples: list[WebTrainingExamples],
    *,
    seed: int = 0,
    epochs: int = 1,
    hidden_dim: int = 32,
    num_layers: int = 2,
) -> M0LinkPredictor:
    """Pretrain M0 weights on fold-training webs only."""
    if not training_examples:
        raise ValueError("M1 pretraining requires at least one training web")
    if epochs < 1:
        raise ValueError("epochs must be positive")

    torch.manual_seed(seed)
    model = M0LinkPredictor(
        training_examples[0].node_features.shape[1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        order = list(range(len(training_examples)))
        random.Random(seed).shuffle(order)
        for index in order:
            optimizer.zero_grad()
            logits = _score_logits(model, training_examples[index])
            labels = torch.tensor(training_examples[index].labels)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
    return model


def adapt_m1(
    pretrained_model: M0LinkPredictor,
    target_examples: WebTrainingExamples,
    *,
    seed: int,
    steps: int = 5,
) -> M0LinkPredictor:
    """Copy pretrained weights and adapt only on the target web."""
    if steps < 1:
        raise ValueError("adaptation steps must be positive")
    model = copy.deepcopy(pretrained_model)
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.BCEWithLogitsLoss()
    labels = torch.tensor(target_examples.labels)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_function(_score_logits(model, target_examples), labels)
        loss.backward()
        optimizer.step()
    return model


def score_m1(
    model: M0LinkPredictor,
    node_features: np.ndarray,
    visible_edges: np.ndarray,
    candidate_pairs: np.ndarray,
) -> np.ndarray:
    """Score candidates using the target web's complete visible graph."""
    features = torch.tensor(node_features, dtype=torch.float32)
    edges = torch.tensor(np.asarray(visible_edges, dtype=int).T, dtype=torch.long)
    queries = np.asarray(candidate_pairs, dtype=int)
    pairs = torch.tensor(pair_features(len(features), visible_edges, queries))
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(
            model(features, edges, torch.tensor(queries), pairs)
        ).numpy()

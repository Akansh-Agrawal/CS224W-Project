"""Leakage-safe local training data and training loop for B2."""

from __future__ import annotations

from dataclasses import dataclass

import random
from typing import Any

import numpy as np
import torch
from torch import nn

from .labeling import structural_features
from .model import SEALSubgraphClassifier
from .subgraph import EnclosingSubgraph, extract_enclosing_subgraph


@dataclass(frozen=True)
class SubgraphExample:
    subgraph: EnclosingSubgraph
    node_features: np.ndarray
    label: int


def _all_unknown_pairs(num_nodes: int, visible_edges: np.ndarray) -> np.ndarray:
    visible = set(map(tuple, visible_edges))
    return np.asarray(
        [
            (source, target)
            for source in range(num_nodes)
            for target in range(num_nodes)
            if source != target and (source, target) not in visible
        ],
        dtype=int,
    )


def _make_example(
    num_nodes: int,
    graph_edges: np.ndarray,
    candidate: tuple[int, int],
    label: int,
    hops: int,
    seed: int,
) -> SubgraphExample:
    subgraph = extract_enclosing_subgraph(
        num_nodes=num_nodes,
        visible_edges=graph_edges,
        candidate=candidate,
        hops=hops,
        seed=seed,
    )
    return SubgraphExample(subgraph, structural_features(subgraph), label)


def build_local_training_examples(
    model_input: dict[str, Any],
    *,
    hops: int = 1,
    negative_ratio: int = 1,
    seed: int = 0,
) -> list[SubgraphExample]:
    """Create B2 examples by withholding links from the visible graph only.

    Final hidden test labels are not available in ``model_input`` and therefore
    cannot enter this function. Unknown pairs are noisy negatives, matching the
    missing-link setting used by B1.
    """
    if negative_ratio < 1:
        raise ValueError("negative_ratio must be at least one.")

    num_nodes = int(model_input["metadata"]["num_nodes"])
    visible = np.asarray(model_input["visible_edges"], dtype=int)
    if len(visible) < 6:
        raise ValueError("too few visible links for local B2 training")

    rng = random.Random(seed)
    visible_list = sorted(map(tuple, visible))
    train_count = max(1, int(0.8 * len(visible_list)))
    inner_graph_edges = rng.sample(visible_list, train_count)
    positive_pairs = sorted(set(visible_list) - set(inner_graph_edges))
    if not positive_pairs:
        raise ValueError("no internally withheld visible links for B2 training")

    inner_graph = np.asarray(inner_graph_edges, dtype=int)
    unknown_pairs = _all_unknown_pairs(num_nodes, visible)
    negative_count = min(len(unknown_pairs), negative_ratio * len(positive_pairs))
    negative_indices = rng.sample(range(len(unknown_pairs)), negative_count)
    negative_pairs = [tuple(unknown_pairs[index]) for index in negative_indices]

    examples = []
    for index, pair in enumerate(positive_pairs):
        examples.append(_make_example(num_nodes, inner_graph, pair, 1, hops, seed + index))
    for index, pair in enumerate(negative_pairs, start=len(examples)):
        examples.append(_make_example(num_nodes, inner_graph, pair, 0, hops, seed + index))
    return examples


def batch_examples(examples: list[SubgraphExample]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate variable-size subgraphs into one directed-GNN batch."""
    if not examples:
        raise ValueError("cannot batch zero subgraph examples")

    feature_blocks = []
    edge_blocks = []
    graph_blocks = []
    labels = []
    offset = 0
    for graph_id, example in enumerate(examples):
        feature_blocks.append(torch.tensor(example.node_features, dtype=torch.float32))
        edge_blocks.append(torch.tensor(example.subgraph.edge_index + offset, dtype=torch.long))
        graph_blocks.append(torch.full((example.subgraph.num_nodes,), graph_id, dtype=torch.long))
        labels.append(example.label)
        offset += example.subgraph.num_nodes

    return (
        torch.cat(feature_blocks),
        torch.cat(edge_blocks, dim=1),
        torch.cat(graph_blocks),
        torch.tensor(labels, dtype=torch.float32),
    )


def fit_local_b2(
    examples: list[SubgraphExample],
    *,
    seed: int = 0,
    epochs: int = 30,
    learning_rate: float = 1e-3,
    hidden_dim: int = 32,
    num_layers: int = 2,
) -> SEALSubgraphClassifier:
    """Fit B2 on internal visible-link examples; returns a local classifier."""
    if epochs < 1:
        raise ValueError("epochs must be positive")

    torch.manual_seed(seed)
    model = SEALSubgraphClassifier(hidden_dim=hidden_dim, num_layers=num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.BCEWithLogitsLoss()
    features, edge_index, graph_index, labels = batch_examples(examples)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(features, edge_index, graph_index, len(examples))
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()
    return model


def split_examples_stratified(
    examples: list[SubgraphExample],
    *,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[list[SubgraphExample], list[SubgraphExample]]:
    """Split internal visible-link examples into B2 train and validation sets."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")

    positives = [example for example in examples if example.label == 1]
    negatives = [example for example in examples if example.label == 0]
    if len(positives) < 2 or len(negatives) < 2:
        raise ValueError("B2 validation needs at least two examples of each class")

    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    positive_val = max(1, round(validation_fraction * len(positives)))
    negative_val = max(1, round(validation_fraction * len(negatives)))

    validation = positives[:positive_val] + negatives[:negative_val]
    training = positives[positive_val:] + negatives[negative_val:]
    rng.shuffle(training)
    rng.shuffle(validation)
    return training, validation


def build_scoring_examples(
    model_input: dict[str, Any],
    *,
    hops: int = 1,
    seed: int = 0,
) -> list[SubgraphExample]:
    """Build unlabeled candidate subgraphs from the final visible graph only."""
    num_nodes = int(model_input["metadata"]["num_nodes"])
    visible = np.asarray(model_input["visible_edges"], dtype=int)
    candidates = np.asarray(model_input["candidate_pairs"], dtype=int)
    return [
        _make_example(num_nodes, visible, tuple(pair), 0, hops, seed + index)
        for index, pair in enumerate(candidates)
    ]


def score_local_b2(
    model: SEALSubgraphClassifier,
    examples: list[SubgraphExample],
    *,
    batch_size: int = 128,
) -> np.ndarray:
    """Return link-existence probabilities aligned with ``examples`` order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    probabilities = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            features, edge_index, graph_index, _ = batch_examples(batch)
            logits = model(features, edge_index, graph_index, len(batch))
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities)

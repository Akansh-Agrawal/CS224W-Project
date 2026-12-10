"""Framework-compatible, leakage-safe adapter for the published B1 baseline.

Unlike the upstream all-in-one runner, this adapter receives only the visible
graph and unlabeled candidate pairs from ``EvaluationCase.scorer_input()``.
It cannot access the final hidden-link labels.
"""

from __future__ import annotations

import pickle
import random
import tempfile
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import numpy as np
import pandas as pd

from .upstream import OLP


REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = (
    REPO_ROOT
    / "data/raw_zenodo/lucyvk-food_web_link_prediction-cc2c5e7"
    / "Real_Networks/Input_Data_Disaggregated_Lifestage"
)


def _node_mapping(node_path: Path) -> dict[str, int]:
    """Match upstream B1's raw-node-ID to contiguous internal-ID mapping."""
    mapping: dict[str, int] = {}
    with node_path.open() as node_file:
        next(node_file)
        for internal_id, line in enumerate(node_file):
            mapping[line.split()[0]] = internal_id
    return mapping


def _internal_pairs(pairs: np.ndarray, mapping: dict[str, int]) -> np.ndarray:
    return np.asarray(
        [(mapping[str(int(source))], mapping[str(int(target))]) for source, target in pairs],
        dtype=int,
    )


def _unobserved_pairs(graph: nx.DiGraph) -> np.ndarray:
    """Return all non-self pairs absent from the visible graph."""
    return np.asarray(
        [
            (source, target)
            for source in graph.nodes()
            for target in graph.nodes()
            if source != target and not graph.has_edge(source, target)
        ],
        dtype=int,
    )


def make_b1_scorer(model_seed: int = 10_000) -> Callable[[dict[str, Any]], np.ndarray]:
    """Return a scorer compatible with ``src.evaluation.evaluate_cases``.

    The scorer fits B1 separately for each web. It uses an 80% internal graph
    subset of the visible edges; the other visible edges are positive training
    examples. Unobserved pairs are the published B1's noisy-negative pool.
    """
    if model_seed == 0:
        raise ValueError("model_seed must be non-zero, so model randomness never reuses the split seed")

    def score(model_input: dict[str, Any]) -> np.ndarray:
        metadata = model_input["metadata"]
        web_id = int(model_input["web_id"])
        folder = metadata["folder"]
        web_dir = DATA_ROOT / folder
        node_path = web_dir / f"{web_id}_node_attr_list.txt"

        mapping = _node_mapping(node_path)
        visible = _internal_pairs(model_input["visible_edges"], mapping)
        candidates = _internal_pairs(model_input["candidate_pairs"], mapping)
        if len(visible) < 7:
            raise ValueError(f"web {web_id} has too few visible links for B1's 5-fold tuning.")

        # Separate project link-split seeds from model randomness while keeping
        # every (web, split seed) run reproducible.
        effective_seed = model_seed + int(model_input["seed"])
        random.seed(effective_seed)
        np.random.seed(effective_seed)

        visible_graph = nx.DiGraph()
        visible_graph.add_nodes_from(range(len(mapping)))
        visible_graph.add_edges_from(map(tuple, visible))

        internal_graph, positive_train, negative_train = _dropout_examples(visible_graph)

        with (DATA_ROOT / "fw_attr_types.pickle").open("rb") as metadata_file:
            attribute_types = pickle.load(metadata_file)
        attributes = OLP.create_attr_dict(
            str(node_path), mapping, details=False, attr_types=attribute_types[metadata["web_name"]]
        )

        # Training features use only the inner graph. Candidate features use
        # the visible graph, which is exactly the information available at test time.
        positive_features = OLP.gen_topol_feats_attr_food_web(
            internal_graph, positive_train, attributes, include_topo=True, K=3, details=False
        )
        negative_features = OLP.gen_topol_feats_attr_food_web(
            internal_graph, negative_train, attributes, include_topo=True, K=3, details=False
        )
        train_frame = OLP.creat_full_set(positive_features, negative_features)

        candidate_features = OLP.gen_topol_feats_attr_food_web(
            visible_graph, candidates, attributes, include_topo=True, K=3, details=False
        )
        score_frame = candidate_features.copy()
        score_frame.insert(2, "TP", 0)

        return _fit_and_score(train_frame, score_frame, attributes, web_id, effective_seed)

    return score


def _dropout_examples(visible_graph: nx.DiGraph) -> tuple[nx.DiGraph, np.ndarray, np.ndarray]:
    """B1's training examples: a random 80% of the visible links form the inner graph, the other 20% are positives.

    Negatives are unobserved pairs, at most 10,000. Draws from the ``random`` state the scorer seeded.
    """
    ordered_visible = sorted(visible_graph.edges())
    internal_graph_edges = random.sample(
        ordered_visible,
        int(len(ordered_visible) * 0.8),
    )
    internal_graph = nx.DiGraph()
    internal_graph.add_nodes_from(visible_graph.nodes())
    internal_graph.add_edges_from(internal_graph_edges)

    positive_train = np.asarray(
        sorted(set(ordered_visible) - set(internal_graph_edges)), dtype=int
    )
    negative_train = _unobserved_pairs(visible_graph)
    if len(negative_train) > 10_000:
        indices = random.sample(range(len(negative_train)), 10_000)
        negative_train = negative_train[indices]
    return internal_graph, positive_train, negative_train


def _fit_and_score(
    train_frame: pd.DataFrame, score_frame: pd.DataFrame, attributes: dict, web_id: int, seed: int
) -> np.ndarray:
    """Tune and fit B1's random forest on the training examples, then score the candidate pairs."""
    # Reuse the published feature list, internal CV, random oversampling,
    # and random-forest hyperparameter grid. The dummy score labels are
    # never used by model selection or fitting.
    with tempfile.TemporaryDirectory(prefix=f"b1_web_{web_id}_") as temporary_directory:
        feature_dir = Path(temporary_directory) / "features"
        OLP.creat_numpy_files_food_web(
            str(feature_dir), score_frame, train_frame, attributes,
            include_topo=True, details=False, seed=seed,
        )
        depth, estimators = OLP.model_selection(
            str(feature_dir), [3, 5, 7, 10, 12], [25, 50, 90, 120],
            details=False, seed=seed, metric="PR-AUC",
        )

        x_train = np.load(feature_dir / "X_Eseen.npy")
        y_train = np.load(feature_dir / "y_Eseen.npy")
        x_candidates = np.load(feature_dir / "X_Eunseen.npy")

        model = OLP.RandomForestClassifier(
            n_estimators=estimators, max_depth=depth, random_state=seed
        ).fit(x_train, y_train)
        positive_index = list(model.classes_).index(1)
        return model.predict_proba(x_candidates)[:, positive_index]

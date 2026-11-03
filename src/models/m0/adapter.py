"""Shared-evaluator adapter for the query-conditioned M0 baseline."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .data import load_node_features
from .training import fit_m0, score_m0


def make_m0_scorer(
    *,
    model_seed: int = 30_000,
    epochs: int = 30,
    hidden_dim: int = 32,
    num_layers: int = 2,
    negative_ratio: int = 1,
) -> Callable[[dict[str, Any]], np.ndarray]:
    """Return a scorer that trains M0 independently for each test web."""
    if model_seed == 0:
        raise ValueError("model_seed must be non-zero for reproducibility")

    def score(model_input: dict[str, Any]) -> np.ndarray:
        metadata = model_input["metadata"]
        features = load_node_features(metadata["folder"], int(model_input["web_id"]))
        if len(features) != int(metadata["num_nodes"]):
            raise ValueError("node feature count does not match web metadata")
        seed = model_seed + int(model_input["seed"])
        model = fit_m0(
            features,
            np.asarray(model_input["visible_edges"], dtype=int),
            seed=seed,
            epochs=epochs,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            negative_ratio=negative_ratio,
        )
        return score_m0(
            model,
            features,
            np.asarray(model_input["visible_edges"], dtype=int),
            np.asarray(model_input["candidate_pairs"], dtype=int),
        )

    return score

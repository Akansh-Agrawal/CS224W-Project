"""Shared-evaluator adapter for the per-web M0 (trained on each test web only)."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import numpy as np

from src.models.common.data import load_node_features
from .training import PER_WEB_CONFIG, fit_m0, score_m0


def make_m0_scorer(
    *,
    model_seed: int = 30_000,
    steps: int = PER_WEB_CONFIG.steps,
    hidden_dim: int = 48,
    num_layers: int = 3,
    architecture: str = "mean",
) -> Callable[[dict[str, Any]], np.ndarray]:
    """Return a scorer that trains M0 independently for each test web."""
    if model_seed == 0:
        raise ValueError("model_seed must be non-zero, so model randomness never reuses the split seed")
    config = dataclasses.replace(PER_WEB_CONFIG, steps=steps)

    def score(model_input: dict[str, Any]) -> np.ndarray:
        metadata = model_input["metadata"]
        features = load_node_features(metadata["folder"], int(model_input["web_id"]))
        if len(features) != int(metadata["num_nodes"]):
            raise ValueError("node feature count does not match web metadata")
        visible = np.asarray(model_input["visible_edges"], dtype=int)
        model = fit_m0(
            features,
            visible,
            seed=model_seed + int(model_input["seed"]),
            config=config,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            architecture=architecture,
        )
        return score_m0(model, features, visible, np.asarray(model_input["candidate_pairs"], dtype=int))

    return score

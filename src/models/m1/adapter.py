"""Shared-evaluator adapter for zero-shot and adapted M1."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from src.models.m0.data import load_node_features
from src.models.m0.model import M0LinkPredictor
from .training import adapt_m1, build_web_examples, score_m1


def make_m1_scorer(
    pretrained_model: M0LinkPredictor,
    *,
    adapt: bool,
    adaptation_steps: int = 5,
    negative_ratio: int = 1,
    model_seed: int = 40_000,
) -> Callable[[dict[str, Any]], np.ndarray]:
    """Create an M1 scorer from a fold-specific pretrained model."""
    if model_seed == 0:
        raise ValueError("model_seed must be non-zero for reproducibility")

    def score(model_input: dict[str, Any]) -> np.ndarray:
        metadata = model_input["metadata"]
        web_id = int(model_input["web_id"])
        features = load_node_features(metadata["folder"], web_id)
        visible = np.asarray(model_input["visible_edges"], dtype=int)
        if len(features) != int(metadata["num_nodes"]):
            raise ValueError("node feature count does not match web metadata")

        model = pretrained_model
        if adapt:
            examples = build_web_examples(
                features,
                visible,
                seed=model_seed + int(model_input["seed"]),
                negative_ratio=negative_ratio,
            )
            model = adapt_m1(
                pretrained_model,
                examples,
                seed=model_seed + int(model_input["seed"]),
                steps=adaptation_steps,
            )
        return score_m1(
            model,
            features,
            visible,
            np.asarray(model_input["candidate_pairs"], dtype=int),
        )

    return score

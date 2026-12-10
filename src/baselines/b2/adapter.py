"""Shared-evaluator adapter for local SEAL-style B2 link prediction."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.metrics import average_precision_score

from .training import (
    build_local_training_examples,
    build_scoring_examples,
    fit_local_b2,
    score_local_b2,
    split_examples_stratified,
)


def make_b2_scorer(
    model_seed: int = 20_000,
    *,
    hops: tuple[int, ...] = (1, 2),
    epochs: int = 30,
    negative_ratio: int = 1,
    batch_size: int = 128,
    hidden_dims: tuple[int, ...] = (16, 32),
    validation_fraction: float = 0.2,
) -> Callable[[dict[str, Any]], np.ndarray]:
    """Return a leakage-safe B2 scorer for ``src.evaluation.evaluate_cases``.

    The scorer input contains visible links and candidate pairs but no hidden
    labels. It trains a local B2 model from internally withheld visible links,
    then returns one probability per candidate pair in supplied order.
    """
    if model_seed == 0:
        raise ValueError("model_seed must be non-zero, so model randomness never reuses the split seed")

    def score(model_input: dict[str, Any]) -> np.ndarray:
        effective_seed = model_seed + int(model_input["seed"])
        if not hops or not hidden_dims:
            raise ValueError("B2 tuning requires at least one hop and hidden-dimension value")

        best_ap = -np.inf
        selected_hops = None
        selected_hidden_dim = None
        selected_examples = None

        # Tuning uses labels created only by removing links from the visible
        # pool. Final hidden test links are absent from model_input.
        for hop_count in hops:
            examples = build_local_training_examples(
                model_input,
                hops=hop_count,
                negative_ratio=negative_ratio,
                seed=effective_seed,
            )
            train_examples, validation_examples = split_examples_stratified(
                examples, validation_fraction=validation_fraction, seed=effective_seed
            )
            validation_labels = np.asarray([example.label for example in validation_examples])

            for hidden_dim in hidden_dims:
                trial = fit_local_b2(
                    train_examples,
                    seed=effective_seed,
                    epochs=epochs,
                    hidden_dim=hidden_dim,
                )
                validation_scores = score_local_b2(trial, validation_examples, batch_size=batch_size)
                validation_ap = average_precision_score(validation_labels, validation_scores)
                if validation_ap > best_ap:
                    best_ap = validation_ap
                    selected_hops = hop_count
                    selected_hidden_dim = hidden_dim
                    selected_examples = examples

        assert selected_hops is not None and selected_hidden_dim is not None and selected_examples is not None
        model = fit_local_b2(
            selected_examples,
            seed=effective_seed,
            epochs=epochs,
            hidden_dim=selected_hidden_dim,
        )
        scoring_examples = build_scoring_examples(
            model_input,
            hops=selected_hops,
            seed=effective_seed,
        )
        return score_local_b2(model, scoring_examples, batch_size=batch_size)

    return score

"""Shared-evaluator adapter for zero-shot and adapted batched transfer models."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from torch import nn

from .spec import ModelSpec, record_from_input
from .training import adapt as adapt_model
from .training import score_probabilities


def make_transfer_scorer(
    spec: ModelSpec,
    pretrained_model: nn.Module,
    context: Any,
    *,
    adapt: bool,
    model_seed: int,
) -> Callable[[dict[str, Any]], np.ndarray]:
    """Return a scorer that optionally adapts a fold-pretrained model per web.

    The scorer sees only ``scorer_input()``: traits, visible links, and the
    candidate list. It returns an ``n x n`` probability matrix.
    """
    if model_seed == 0:
        raise ValueError("model_seed must be non-zero, so model randomness never reuses the split seed")
    build_graph = spec.make_graph_builder(context)

    def score(model_input: dict[str, Any]) -> np.ndarray:
        web = record_from_input(model_input)
        model = pretrained_model
        if adapt:
            model = adapt_model(
                pretrained_model,
                web,
                build_graph,
                spec.config,
                seed=model_seed + int(model_input["seed"]),
            )
        graph = build_graph(web, web.edges)
        return score_probabilities(model, graph, spec.config.score_chunk)

    return score

"""M2 training specification: pretrain on fold webs, adapt like M1."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models.common.graph import WebGraph, build_web_graph
from src.models.common.layers import PairDecoder, QueryMessagePassingEncoder
from src.models.common.spec import ModelSpec
from src.models.common.training import GraphBuilder, TrainingConfig, WebRecord
from .model import HEIGHT_FEATURES, TRAIT_DIM, TrophicLinkPredictor, TrophicPositionLayer

HYPERPARAMETERS = {
    "hidden_dim": 48,
    "num_layers": 3,
    "dropout": 0.1,
    "trophic_hidden_dim": 32,
    "trophic_iterations": 5,
    "auxiliary_weight": 0.3,
}
CONFIG = TrainingConfig()


def build_m2(context: Any = None) -> TrophicLinkPredictor:
    """M1's encoder and decoder, with a trophic layer that adds each species' learned height and omnivory."""
    node_dim = TRAIT_DIM + HEIGHT_FEATURES
    hidden = HYPERPARAMETERS["hidden_dim"]
    return TrophicLinkPredictor(
        QueryMessagePassingEncoder(node_dim, hidden, HYPERPARAMETERS["num_layers"], HYPERPARAMETERS["dropout"]),
        PairDecoder(hidden, node_dim),
        TrophicPositionLayer(HYPERPARAMETERS["trophic_hidden_dim"], HYPERPARAMETERS["trophic_iterations"]),
        HYPERPARAMETERS["auxiliary_weight"],
    )


def graph_builder(context: Any = None) -> GraphBuilder:
    """Model input of M2: the same plain graph as M1 (the heights are learned inside the model)."""

    def build(web: WebRecord, visible: np.ndarray) -> WebGraph:
        return build_web_graph(web.node_features, visible)

    return build


SPEC = ModelSpec(
    name="M2",
    description="M1 with a trophic position layer: heights learned inside the network from visible and predicted links",
    config=CONFIG,
    make_model=build_m2,
    make_graph_builder=graph_builder,
    hyperparameters=HYPERPARAMETERS,
    model_seed=90_000,
)

"""M2 GAT ablation, including attention in both trophic and query encoders."""

from __future__ import annotations

import dataclasses

from src.models.common.layers import PairDecoder, QueryGATEncoder
from src.models.m2 import training as mean_m2
from src.models.m2.model import HEIGHT_FEATURES, TRAIT_DIM, TrophicLinkPredictor, TrophicPositionLayer

HYPERPARAMETERS = {**mean_m2.HYPERPARAMETERS, "attention_heads": 4}


def build_model(context=None):
    hidden = HYPERPARAMETERS["hidden_dim"]
    node_dim = TRAIT_DIM + HEIGHT_FEATURES
    return TrophicLinkPredictor(
        QueryGATEncoder(node_dim, hidden, HYPERPARAMETERS["num_layers"], HYPERPARAMETERS["dropout"], 4),
        PairDecoder(hidden, node_dim),
        TrophicPositionLayer(
            HYPERPARAMETERS["trophic_hidden_dim"], HYPERPARAMETERS["trophic_iterations"], attention=True
        ),
        HYPERPARAMETERS["auxiliary_weight"],
    )


SPEC = dataclasses.replace(
    mean_m2.SPEC,
    name="M2_GAT",
    description="M2 trophic predictor and link predictor using directed multi-head attention",
    make_model=build_model,
    hyperparameters=HYPERPARAMETERS,
    model_seed=151_000,
)

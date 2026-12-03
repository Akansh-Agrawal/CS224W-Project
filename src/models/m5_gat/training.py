"""M5 GAT ablation: fixed B1 logits plus an attention-based graph residual."""

from __future__ import annotations

import dataclasses

from src.models.common.layers import PairDecoder, QueryGATEncoder
from src.models.m0.data import FEATURE_COLUMNS
from src.models.m5 import training as mean_training
from src.models.m5.model import B1ResidualPredictor

HYPERPARAMETERS = {**mean_training.HYPERPARAMETERS, "attention_heads": 4}


def build_model(context=None):
    hidden = HYPERPARAMETERS["hidden_dim"]
    return B1ResidualPredictor(
        QueryGATEncoder(
            len(FEATURE_COLUMNS), hidden, HYPERPARAMETERS["num_layers"],
            HYPERPARAMETERS["dropout"], HYPERPARAMETERS["attention_heads"],
        ),
        PairDecoder(hidden, len(FEATURE_COLUMNS)),
    )


SPEC = dataclasses.replace(
    mean_training.SPEC,
    name="M5_GAT",
    description="fixed B1 random-forest logits plus a directed-attention graph residual",
    make_model=build_model,
    hyperparameters=HYPERPARAMETERS,
    model_seed=152_000,
)

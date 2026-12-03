"""M1 GAT ablation: same folds, training recipe, decoder, and adaptation as M1."""

from __future__ import annotations

import dataclasses
from typing import Any

from src.models.common.graph import WebGraph
from src.models.common.layers import PairDecoder, QueryGATEncoder
from src.models.common.spec import ModelSpec
from src.models.common.training import GraphBuilder, WebRecord
from src.models.m0.data import FEATURE_COLUMNS
from src.models.m0.model import M0GATLinkPredictor
from src.models.m1 import training as mean_training

HYPERPARAMETERS = {**mean_training.HYPERPARAMETERS, "attention_heads": 4}


def build_model(context: Any = None) -> M0GATLinkPredictor:
    return M0GATLinkPredictor(len(FEATURE_COLUMNS), **{
        "hidden_dim": HYPERPARAMETERS["hidden_dim"],
        "num_layers": HYPERPARAMETERS["num_layers"],
        "dropout": HYPERPARAMETERS["dropout"],
        "heads": HYPERPARAMETERS["attention_heads"],
    })


SPEC = dataclasses.replace(
    mean_training.SPEC,
    name="M1_GAT",
    description="M1 transfer protocol with separate incoming/outgoing multi-head attention",
    make_model=build_model,
    hyperparameters=HYPERPARAMETERS,
    model_seed=150_000,
)

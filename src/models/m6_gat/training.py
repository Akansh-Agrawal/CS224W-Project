"""M6 GAT ablation: attention for prey/consumer edges, same taxon hubs."""

from __future__ import annotations

import dataclasses

from src.models.m6 import training as mean_training
from src.models.m6.data import TaxonContext
from src.models.m6.model import TaxonHubEncoder, TaxonHubLinkPredictor
from src.models.common.layers import PairDecoder
from src.models.m0.data import FEATURE_COLUMNS

HYPERPARAMETERS = {**mean_training.HYPERPARAMETERS, "attention_heads": 4}


def build_model(context: TaxonContext) -> TaxonHubLinkPredictor:
    hidden = HYPERPARAMETERS["hidden_dim"]
    return TaxonHubLinkPredictor(
        TaxonHubEncoder(
            len(FEATURE_COLUMNS), len(context.genus_vocabulary), len(context.family_vocabulary),
            hidden, HYPERPARAMETERS["num_layers"], HYPERPARAMETERS["dropout"],
            attention=True, heads=HYPERPARAMETERS["attention_heads"],
        ),
        PairDecoder(hidden, len(FEATURE_COLUMNS)),
    )


SPEC = dataclasses.replace(
    mean_training.SPEC,
    name="M6_GAT",
    description="M6 genus/family taxon hubs with directed attention over food-web links",
    make_model=build_model,
    hyperparameters=HYPERPARAMETERS,
    model_seed=153_000,
)

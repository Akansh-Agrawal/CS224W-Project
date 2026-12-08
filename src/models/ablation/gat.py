"""GAT ablations: M1, M2, M5 and M6 with attention (PyG ``GATConv``) instead of mean aggregation.

Each spec is the base model's spec with mean aggregation replaced by GATConv
everywhere (for M2 also inside the trophic layer) and its own model seed; the same
folds, training recipe, pair decoder and adaptation. The runner loads them by model key
(``m1_gat``, ``m2_gat``, ``m5_gat``, ``m6_gat``; see scripts/run_gat_ablation.py).
"""

from __future__ import annotations

import dataclasses

from src.models.common.data import FEATURE_COLUMNS
from src.models.common.layers import PairDecoder, QueryGATEncoder
from src.models.m0.model import M0GATLinkPredictor
from src.models.m1 import training as m1
from src.models.m2 import training as m2
from src.models.m2.model import HEIGHT_FEATURES, TRAIT_DIM, TrophicLinkPredictor, TrophicPositionLayer
from src.models.m5 import training as m5
from src.models.m5.model import B1ResidualPredictor
from src.models.m6 import training as m6
from src.models.m6.data import TaxonContext
from src.models.m6.model import TaxonHubEncoder, TaxonHubLinkPredictor

M1_HYPERPARAMETERS = {**m1.HYPERPARAMETERS, "attention_heads": 4}
M2_HYPERPARAMETERS = {**m2.HYPERPARAMETERS, "attention_heads": 4}
M5_HYPERPARAMETERS = {**m5.HYPERPARAMETERS, "attention_heads": 4}
M6_HYPERPARAMETERS = {**m6.HYPERPARAMETERS, "attention_heads": 4}


def build_m1_gat(context=None) -> M0GATLinkPredictor:
    """M1 with 4-head GATConv attention in place of mean messages."""
    params = M1_HYPERPARAMETERS
    return M0GATLinkPredictor(
        len(FEATURE_COLUMNS), hidden_dim=params["hidden_dim"], num_layers=params["num_layers"],
        dropout=params["dropout"], heads=params["attention_heads"],
    )


def build_m2_gat(context=None) -> TrophicLinkPredictor:
    """M2 with attention in the encoder and inside the trophic layer."""
    params = M2_HYPERPARAMETERS
    node_dim = TRAIT_DIM + HEIGHT_FEATURES
    return TrophicLinkPredictor(
        QueryGATEncoder(
            node_dim, params["hidden_dim"], params["num_layers"], params["dropout"], params["attention_heads"]
        ),
        PairDecoder(params["hidden_dim"], node_dim),
        TrophicPositionLayer(
            params["trophic_hidden_dim"], params["trophic_iterations"], attention=True, heads=params["attention_heads"]
        ),
        params["auxiliary_weight"],
    )


def build_m5_gat(context=None) -> B1ResidualPredictor:
    """M5 (B1 logit plus a learned residual) with an attention encoder."""
    params = M5_HYPERPARAMETERS
    return B1ResidualPredictor(
        QueryGATEncoder(
            len(FEATURE_COLUMNS), params["hidden_dim"], params["num_layers"], params["dropout"],
            params["attention_heads"],
        ),
        PairDecoder(params["hidden_dim"], len(FEATURE_COLUMNS)),
    )


def build_m6_gat(context: TaxonContext) -> TaxonHubLinkPredictor:
    """M6 with attention on the feeding links; the messages to and from the taxon hubs stay mean-based."""
    params = M6_HYPERPARAMETERS
    return TaxonHubLinkPredictor(
        TaxonHubEncoder(
            len(FEATURE_COLUMNS), len(context.genus_vocabulary), len(context.family_vocabulary),
            params["hidden_dim"], params["num_layers"], params["dropout"],
            attention=True, heads=params["attention_heads"],
        ),
        PairDecoder(params["hidden_dim"], len(FEATURE_COLUMNS)),
    )


SPECS = {
    "m1_gat": dataclasses.replace(
        m1.SPEC, name="M1_GAT", description="M1 transfer protocol with separate incoming/outgoing multi-head attention",
        make_model=build_m1_gat, hyperparameters=M1_HYPERPARAMETERS, model_seed=150_000,
    ),
    "m2_gat": dataclasses.replace(
        m2.SPEC, name="M2_GAT",
        description="M2 trophic predictor and link predictor using directed multi-head attention",
        make_model=build_m2_gat, hyperparameters=M2_HYPERPARAMETERS, model_seed=151_000,
    ),
    "m5_gat": dataclasses.replace(
        m5.SPEC, name="M5_GAT", description="fixed B1 random-forest logits plus a directed-attention graph residual",
        make_model=build_m5_gat, hyperparameters=M5_HYPERPARAMETERS, model_seed=152_000,
    ),
    "m6_gat": dataclasses.replace(
        m6.SPEC, name="M6_GAT", description="M6 genus/family taxon hubs with directed attention over food-web links",
        make_model=build_m6_gat, hyperparameters=M6_HYPERPARAMETERS, model_seed=153_000,
    ),
}

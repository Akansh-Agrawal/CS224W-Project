"""M6 specification: fold-shared genus/family hubs plus relational message passing."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models.common.graph import WebGraph, build_web_graph
from src.models.common.layers import PairDecoder
from src.models.common.spec import ModelSpec
from src.models.common.training import GraphBuilder, TrainingConfig, WebRecord
from src.models.common.data import FEATURE_COLUMNS

from .data import TaxonContext, make_taxon_context, taxon_ids
from .model import TaxonHubEncoder, TaxonHubLinkPredictor

HYPERPARAMETERS = {"hidden_dim": 48, "num_layers": 3, "dropout": 0.1}
CONFIG = TrainingConfig()


def build_m6(context: TaxonContext) -> TaxonHubLinkPredictor:
    """Create one model whose taxon embeddings are shared across all fold webs."""
    hidden = HYPERPARAMETERS["hidden_dim"]
    node_dim = len(FEATURE_COLUMNS)
    return TaxonHubLinkPredictor(
        TaxonHubEncoder(
            node_dim,
            len(context.genus_vocabulary),
            len(context.family_vocabulary),
            hidden,
            HYPERPARAMETERS["num_layers"],
            HYPERPARAMETERS["dropout"],
        ),
        PairDecoder(hidden, node_dim),
    )


def graph_builder(context: TaxonContext) -> GraphBuilder:
    def build(web: WebRecord, visible: np.ndarray, training: bool, rng: np.random.Generator | None) -> WebGraph:
        graph = build_web_graph(web.node_features, visible)
        genus, family = taxon_ids(web.web_id, web.web_name, context)
        graph.extra["genus_ids"] = genus.to(graph.device)
        graph.extra["family_ids"] = family.to(graph.device)
        return graph

    return build


SPEC = ModelSpec(
    name="M6",
    description="M1 with fold-shared genus/family taxon hubs and relation-specific food/taxon message passing",
    config=CONFIG,
    make_model=build_m6,
    make_graph_builder=graph_builder,
    make_context=make_taxon_context,
    hyperparameters=HYPERPARAMETERS,
    model_seed=130_000,
)

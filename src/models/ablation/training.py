"""Model ablations that isolate the information sources used by M1 and M2.

The full M1 and M2 runs are the controls.  Each variant below changes one
interpretable block while retaining the same split protocol, optimizer, hidden
size, and target-web adaptation procedure.

The shared runner only receives a model key, so the variant is chosen with the
environment variable CS224W_ABLATION_VARIANT (set by
scripts/run_model_ablation_evaluation.py and its Modal wrapper).
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import torch
from torch import nn

from src.models.common.graph import DEGREE_AND_REVERSE_FEATURES, DIET_OVERLAP_FEATURES, WebGraph, build_web_graph
from src.models.common.layers import PairDecoder, QueryLinkPredictor, QueryMessagePassingEncoder
from src.models.common.spec import ModelSpec
from src.models.common.training import GraphBuilder, TrainingConfig, WebRecord
from src.models.m2.model import HEIGHT_FEATURES
from src.models.common.data import FEATURE_COLUMNS


VARIANTS = {
    "m1_no_traits": {
        "name": "M1_no_traits",
        "description": "M1 with all biological node traits removed; only visible graph structure and query role remain",
        "seed": 151_000,
    },
    "m1_mass_only": {
        "name": "M1_mass_only",
        "description": "M1 retaining only log body mass and its missingness indicator among node traits",
        "seed": 154_000,
    },
    "m1_functional_traits_only": {
        "name": "M1_functional_traits_only",
        "description": "M1 retaining metabolic and movement traits but removing body mass and its "
        "missingness indicator",
        "seed": 155_000,
    },
    "m1_no_pair_features": {
        "name": "M1_no_pair_features",
        "description": "M1 without the eight handcrafted visible-link pair features",
        "seed": 152_000,
    },
    "m1_no_similarity_features": {
        "name": "M1_no_similarity_features",
        "description": "M1 without diet/resource similarity and two-step pair features",
        "seed": 156_000,
    },
    "m1_no_degree_reverse_features": {
        "name": "M1_no_degree_reverse_features",
        "description": "M1 without degree and reverse-link pair features",
        "seed": 157_000,
    },
    "m2_visible_trophic": {
        "name": "M2_visible_trophic",
        "description": "M1 with fixed trophic height and omnivory computed from visible links only",
        "seed": 153_000,
    },
}

HYPERPARAMETERS = {"hidden_dim": 48, "num_layers": 3, "dropout": 0.1}
NUM_MASS_COLUMNS = 2  # FEATURE_COLUMNS[:2] = log_mass, mass_missing; the rest are metabolic and movement types
CONFIG = TrainingConfig()


class VisibleTrophicPredictor(QueryLinkPredictor):
    """Append fixed visible-graph trophic height and diet spread to M1 traits."""

    def forward(self, graph: WebGraph, consumers: torch.Tensor) -> torch.Tensor:
        if graph.trophic_level is None:
            raise ValueError("M2_visible_trophic requires graph.trophic_level")
        heights = graph.trophic_level
        diet = graph.adjacency / graph.adjacency.sum(0, keepdim=True).clamp_min(1.0)
        mean_prey = (diet * heights[:, None]).sum(0, keepdim=True)
        spread = torch.sqrt(((diet * (heights[:, None] - mean_prey) ** 2).sum(0)).clamp_min(1e-8))
        features = torch.cat([graph.node_features, ((heights - 1.0) / 2.0)[:, None], spread[:, None]], dim=1)
        return super().forward(dataclasses.replace(graph, node_features=features), consumers)


def variant_from_env() -> str:
    """The variant named by CS224W_ABLATION_VARIANT (default m1_no_traits)."""
    variant = os.environ.get("CS224W_ABLATION_VARIANT", "m1_no_traits")
    if variant not in VARIANTS:
        raise ValueError(f"unknown ablation variant {variant!r}; choose one of {sorted(VARIANTS)}")
    return variant


def build_model(variant: str) -> nn.Module:
    """The network of one variant: M1's, minus some pair features, or plus fixed visible-link heights."""
    node_dim = len(FEATURE_COLUMNS)
    hidden = HYPERPARAMETERS["hidden_dim"]
    dropout = HYPERPARAMETERS["dropout"]
    if variant == "m2_visible_trophic":
        trophic_dim = node_dim + HEIGHT_FEATURES
        return VisibleTrophicPredictor(
            QueryMessagePassingEncoder(trophic_dim, hidden, HYPERPARAMETERS["num_layers"], dropout),
            PairDecoder(hidden, trophic_dim),
        )
    structural_indices = None
    if variant == "m1_no_similarity_features":
        structural_indices = DEGREE_AND_REVERSE_FEATURES
    elif variant == "m1_no_degree_reverse_features":
        structural_indices = DIET_OVERLAP_FEATURES
    return QueryLinkPredictor(
        QueryMessagePassingEncoder(node_dim, hidden, HYPERPARAMETERS["num_layers"], dropout),
        PairDecoder(
            hidden,
            node_dim,
            include_structural_features=variant != "m1_no_pair_features",
            structural_feature_indices=structural_indices,
        ),
    )


def graph_builder(variant: str) -> GraphBuilder:
    """Model input of one variant: removed trait columns are set to zero; m2_visible_trophic adds trophic levels."""

    def build(web: WebRecord, visible: np.ndarray) -> WebGraph:
        graph = build_web_graph(web.node_features, visible, with_trophic=variant == "m2_visible_trophic")
        if variant in {"m1_no_traits", "m1_mass_only", "m1_functional_traits_only"}:
            features = torch.zeros_like(graph.node_features)
            if variant == "m1_mass_only":
                features[:, :NUM_MASS_COLUMNS] = graph.node_features[:, :NUM_MASS_COLUMNS]
            elif variant == "m1_functional_traits_only":
                features[:, NUM_MASS_COLUMNS:] = graph.node_features[:, NUM_MASS_COLUMNS:]
            graph = dataclasses.replace(graph, node_features=features)
        return graph

    return build


def make_spec(variant: str) -> ModelSpec:
    """The ModelSpec of one variant: M1's training recipe with the variant's own name, network and seed."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown ablation variant {variant!r}")
    metadata = VARIANTS[variant]
    return ModelSpec(
        name=metadata["name"],
        description=metadata["description"],
        config=CONFIG,
        make_model=lambda context=None: build_model(variant),
        make_graph_builder=lambda context=None: graph_builder(variant),
        hyperparameters={**HYPERPARAMETERS, "ablation": variant},
        model_seed=metadata["seed"],
    )


SPEC = make_spec(variant_from_env())

"""Pretraining across webs and target-web adaptation for M1.

M1 pretrains M0 on the fold's training webs (masked-link steps, one web per
step drawn by size, early stopping on the validation webs) and adapts a copy to
each test web with a few gradient steps on its visible links. One run reports
both. On unseen test webs (Settings 1.5, 2 and 3) the rows are ``M1_zero_shot``
and ``M1_adapted``. In Setting 1 the test webs' pools are part of pretraining,
so the rows are ``M1_pretrained`` and ``M1_pretrained_adapted``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from src.models.common.graph import WebGraph, build_web_graph
from src.models.common.spec import ModelSpec
from src.models.common.training import (
    GraphBuilder,
    TrainingConfig,
    WebRecord,
    adapt,
    pretrain,
    score_probabilities,
)
from src.models.common.data import FEATURE_COLUMNS
from src.models.m0.model import M0LinkPredictor

HYPERPARAMETERS = {"hidden_dim": 48, "num_layers": 3, "dropout": 0.1}
CONFIG = TrainingConfig()


def build_m1(context: Any = None) -> M0LinkPredictor:
    """The M0 network (query message-passing encoder and pair decoder) with the hyperparameters above."""
    return M0LinkPredictor(len(FEATURE_COLUMNS), **HYPERPARAMETERS)


def graph_builder(context: Any = None) -> GraphBuilder:
    """Model input of M1: the species traits and the visible links, nothing else."""

    def build(web: WebRecord, visible: np.ndarray) -> WebGraph:
        return build_web_graph(web.node_features, visible)

    return build


SPEC = ModelSpec(
    name="M1",
    description=(
        "M0 (directed message passing with the consumer flag) pretrained on the fold's training webs; "
        "zero_shot = M0 (pretrained in Setting 1), adapted = M1"
    ),
    config=CONFIG,
    make_model=build_m1,
    make_graph_builder=graph_builder,
    hyperparameters=HYPERPARAMETERS,
    model_seed=50_000,
)

# Share of a whole web's links visible at each Setting 4 level; a training web's pool is 80% of it.
LEVEL_SHARES = {"f05": 0.05, "f20": 0.20, "f50": 0.50}
POOL_SHARE = 0.8


@dataclasses.dataclass(frozen=True)
class LevelConfig(TrainingConfig):
    """M1's recipe pretrained and validated at one Setting 4 level (adaptation unchanged)."""

    visible_level: str = "f05"
    pretrain_hide_fraction: float = 1 - LEVEL_SHARES["f05"] / POOL_SHARE


def level_spec(level: str) -> ModelSpec:
    """M1 whose pretraining steps show each training web the share of links a test web has at ``level``.

    Pretraining hides ``1 - share / 0.8`` of a training web's pool per step (94%, 75%,
    38%), and early stopping scores the validation webs at the same level. Everything
    else, including the seeds and the adaptation, is M1's.
    """
    config = LevelConfig(visible_level=level, pretrain_hide_fraction=1 - LEVEL_SHARES[level] / POOL_SHARE)
    return dataclasses.replace(
        SPEC,
        name=f"M1_train_{level}",
        description=(
            f"M1 pretrained with {LEVEL_SHARES[level]:.0%} of each training web's links visible ({level}); "
            f"scored at {level} only"
        ),
        config=config,
    )


def pretrain_m1(
    training_webs: list[WebRecord],
    validation: list[tuple[WebRecord, np.ndarray, np.ndarray]],
    *,
    seed: int,
    config: TrainingConfig = CONFIG,
) -> M0LinkPredictor:
    """Pretrain M0 weights on fold-training webs only."""
    model, _ = pretrain(build_m1(), training_webs, validation, graph_builder(), config, seed=seed)
    return model


def adapt_m1(
    pretrained_model: M0LinkPredictor, target_web: WebRecord, *, seed: int, config: TrainingConfig = CONFIG
) -> M0LinkPredictor:
    """Copy pretrained weights and adapt only on the target web's visible links."""
    return adapt(pretrained_model, target_web, graph_builder(), config, seed=seed)


def score_m1(
    model: M0LinkPredictor,
    node_features: np.ndarray,
    visible_edges: np.ndarray,
    candidate_pairs: np.ndarray,
) -> np.ndarray:
    """Probabilities of candidate pairs using the target web's complete visible graph."""
    probabilities = score_probabilities(model, build_web_graph(node_features, visible_edges))
    candidates = np.asarray(candidate_pairs, dtype=int).reshape(-1, 2)
    return probabilities[candidates[:, 0], candidates[:, 1]]

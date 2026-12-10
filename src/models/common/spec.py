"""Model specification consumed by the shared transfer runner and scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from torch import nn

from src.evaluation import EvaluationCase
from src.models.common.data import load_node_features
from .training import GraphBuilder, TrainingConfig, WebRecord


@dataclass(frozen=True)
class ModelSpec:
    """Everything the runner needs to pretrain, adapt, and score one model.

    ``make_context`` receives only the fold's training cases and returns
    fold-level tables, such as M6's learned-taxon vocabulary. Keeping
    validation/test metadata out of the context prevents feature-level leaks.
    """

    name: str
    description: str
    config: TrainingConfig
    make_model: Callable[[Any], nn.Module]
    make_graph_builder: Callable[[Any], GraphBuilder]
    make_context: Callable[[list[EvaluationCase]], Any] = lambda cases: None
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    model_seed: int = 50_000
    adapts: bool = True  # False: only the zero-shot variant is scored (M5: its B1 input would need a refit per step)
    fixed_split: bool = False  # True: training webs keep their canonical pool/hidden split as targets


def record_from_case(case: EvaluationCase, edges: np.ndarray | None = None, fixed_split: bool = False) -> WebRecord:
    """Training view of an evaluation case: traits plus its visible links.

    With ``fixed_split`` the case's hidden links become fixed training targets
    (only for training-side webs, never for test webs).
    """
    return WebRecord(
        web_id=case.web_id,
        web_name=case.metadata["web_name"],
        node_features=load_node_features(case.metadata["folder"], case.web_id),
        edges=np.asarray(case.visible if edges is None else edges, dtype=int).reshape(-1, 2),
        seed=case.seed,
        visible_level=None if case.visible_level == "pool" else case.visible_level,
        targets=np.asarray(case.hidden, dtype=int).reshape(-1, 2) if fixed_split else None,
    )


def record_from_input(model_input: dict[str, Any]) -> WebRecord:
    """Scoring view of a ``scorer_input()`` dict (visible links only)."""
    metadata = model_input["metadata"]
    features = load_node_features(metadata["folder"], int(model_input["web_id"]))
    if len(features) != int(metadata["num_nodes"]):
        raise ValueError("node feature count does not match web metadata")
    return WebRecord(
        web_id=int(model_input["web_id"]),
        web_name=metadata["web_name"],
        node_features=features,
        edges=np.asarray(model_input["visible_edges"], dtype=int).reshape(-1, 2),
        seed=int(model_input["seed"]),
        visible_level=None if model_input["visible_level"] == "pool" else model_input["visible_level"],
    )

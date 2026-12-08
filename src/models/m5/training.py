"""M5 specification: B1's logit plus a learned graph residual.

B1 (a random forest) is fit once on a web's visible links, and its logits are
cached. M5 therefore trains on each training web's fixed split
(``fixed_split=True``): B1 is fit on the 80% pool, so its scores for the hidden
20% are out of sample, and the GNN learns to correct their real errors. Drawing
a fresh 20% at every step, as M1 does, would need a new B1 fit at every step.
For the same reason M5 is not adapted (``adapt_steps=0``), and it does not run
Setting 1, where the training webs' hidden links are the test positives.

B1 logits are cached in memory and on disk under ``results/scores/b1/m5_inputs``,
one file per (web, split seed, visible links).
"""

from __future__ import annotations

import functools
import fcntl
import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.baselines.b1.adapter import make_b1_scorer
from src.evaluation.protocol import REPO_ROOT, load_web_index
from src.models.common.graph import WebGraph, build_web_graph
from src.models.common.layers import PairDecoder, QueryMessagePassingEncoder
from src.models.common.spec import ModelSpec
from src.models.common.training import GraphBuilder, TrainingConfig, WebRecord
from src.models.common.data import FEATURE_COLUMNS

from .model import B1ResidualPredictor

HYPERPARAMETERS = {"hidden_dim": 48, "num_layers": 3, "dropout": 0.1}
CONFIG = TrainingConfig(adapt_steps=0)
# Shared across all M5 folds and preserved across restarts. Unlike the
# in-memory LRU below, this makes a B1 fit a once-per-(web, seed, graph) cost.
B1_CACHE_ROOT = REPO_ROOT / "results" / "scores" / "b1" / "m5_inputs"


def build_m5(context: Any = None) -> B1ResidualPredictor:
    """Build the residual network; B1 itself remains fixed outside this model."""
    node_dim = len(FEATURE_COLUMNS)
    hidden = HYPERPARAMETERS["hidden_dim"]
    return B1ResidualPredictor(
        QueryMessagePassingEncoder(node_dim, hidden, HYPERPARAMETERS["num_layers"], HYPERPARAMETERS["dropout"]),
        PairDecoder(hidden, node_dim),
    )


@functools.lru_cache(maxsize=1)
def _metadata_by_web_id() -> dict[int, dict[str, Any]]:
    return {int(web_id): row for web_id, row in load_web_index().set_index("web_id").to_dict("index").items()}


def _edge_key(edges: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Canonical cache key; edge order must not affect a B1 fit."""
    return tuple(sorted(map(tuple, np.asarray(edges, dtype=int).reshape(-1, 2))))


def _cache_path(key: tuple[int, int, str | None, tuple[tuple[int, int], ...]]) -> Path:
    """Stable disk location for B1 logits of one exact visible graph."""
    web_id, seed, visible_level, edges = key
    digest = hashlib.sha256(repr(edges).encode("ascii")).hexdigest()[:16]
    level = visible_level or "pool"
    return B1_CACHE_ROOT / f"web{web_id}_seed{seed}_{level}_{digest}.npy"


def _fit_b1_logits(
    key: tuple[int, int, str | None, tuple[tuple[int, int], ...]],
    metadata_items: tuple[tuple[str, Any], ...],
) -> np.ndarray:
    """Fit B1 once and convert its candidate probabilities to a dense logit matrix."""
    web_id, seed, visible_level, edges = key
    metadata = dict(metadata_items)
    num_nodes = int(metadata["num_nodes"])
    visible = np.asarray(edges, dtype=int).reshape(-1, 2)
    candidates = np.ones((num_nodes, num_nodes), dtype=bool)
    np.fill_diagonal(candidates, False)
    if len(visible):
        candidates[visible[:, 0], visible[:, 1]] = False
    pairs = np.argwhere(candidates)
    probabilities = make_b1_scorer(model_seed=10_000)(
        {
            "web_id": web_id,
            "seed": seed,
            "visible_level": visible_level or "pool",
            "metadata": metadata,
            "visible_edges": visible,
            "candidate_pairs": pairs,
        }
    )
    matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    matrix[pairs[:, 0], pairs[:, 1]] = np.log(clipped / (1.0 - clipped))
    return matrix


def _load_or_fit_b1_logits(
    key: tuple[int, int, str | None, tuple[tuple[int, int], ...]],
    metadata_items: tuple[tuple[str, Any], ...],
) -> np.ndarray:
    """Read cached logits or fit B1 once while other workers wait on a file lock."""
    path = _cache_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            matrix = np.load(path, allow_pickle=False)
        else:
            matrix = _fit_b1_logits(key, metadata_items)
            temporary = path.with_suffix(f".{os.getpid()}.tmp.npy")
            try:
                np.save(temporary, matrix)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        fcntl.flock(lock, fcntl.LOCK_UN)
    expected_shape = (int(dict(metadata_items)["num_nodes"]),) * 2
    if matrix.shape != expected_shape:
        raise ValueError(f"cached B1 logits at {path} have shape {matrix.shape}, expected {expected_shape}")
    return np.asarray(matrix, dtype=np.float32)


def _make_cached_b1() -> Any:
    @functools.lru_cache(maxsize=512)
    def cached(
        key: tuple[int, int, str | None, tuple[tuple[int, int], ...]],
        metadata_items: tuple[tuple[str, Any], ...],
    ) -> np.ndarray:
        return _load_or_fit_b1_logits(key, metadata_items)

    return cached


_B1_CACHE = _make_cached_b1()


def _b1_logit_matrix(web: WebRecord, visible: np.ndarray) -> np.ndarray:
    metadata = _metadata_by_web_id()[web.web_id]
    key = (web.web_id, web.seed, web.visible_level, _edge_key(visible))
    # Values in the index are simple scalars; sorting makes a stable cache key.
    metadata_items = tuple(sorted(metadata.items()))
    return _B1_CACHE(key, metadata_items)


def graph_builder(context: Any = None) -> GraphBuilder:
    def build(web: WebRecord, visible: np.ndarray) -> WebGraph:
        graph = build_web_graph(web.node_features, visible)
        graph.extra["b1_logits"] = torch.as_tensor(_b1_logit_matrix(web, visible), device=graph.device)
        return graph

    return build


SPEC = ModelSpec(
    name="M5",
    description="proposal M5: fixed B1 random-forest logit plus a learned query-conditioned graph residual",
    config=CONFIG,
    make_model=build_m5,
    make_graph_builder=graph_builder,
    hyperparameters=HYPERPARAMETERS,
    model_seed=120_000,
    adapts=False,
    fixed_split=True,
)

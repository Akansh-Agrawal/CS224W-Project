"""Pooled B1 transfer using the upstream feature pipeline and globally shared traits."""

from __future__ import annotations

import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from . import adapter
from .transfer import TOPOLOGY_FEATURES
from .upstream import OLP


SHARED_TRAITS = ("log_mass", "met_invertebrate")
SHARED_TYPES = (1, 0)  # upstream: 1 = numeric, 0 = binary
VANILLA_FEATURES = [
    *TOPOLOGY_FEATURES,
    "log_mass_i", "log_mass_j", "met_invertebrate_i", "met_invertebrate_j",
    "log_mass_ratio",
    "euclidean", "manhattan", "cosine", "dot_product",
    "euclidean_num", "manhattan_num", "cosine_num", "dot_product_num",
    "hamming", "jaccard_attr",
    "KNN-in-D1", "KNN-out-D1", "KNN-in-D2", "KNN-out-D2",
    "KNN-in-D3", "KNN-out-D3", "KNN-in-D4", "KNN-out-D4",
]
FEATURE_VERSION = 1


@dataclass
class TrainingGraph:
    web_id: int
    metadata: dict[str, Any]
    visible: np.ndarray


def _shared_attributes(web_id: int, metadata: dict[str, Any], mapping: dict[str, int]) -> dict[str, Any]:
    """Load B1 traits and align the two globally shared columns by name."""
    node_path = adapter.DATA_ROOT / metadata["folder"] / f"{web_id}_node_attr_list.txt"
    with (adapter.DATA_ROOT / "fw_attr_types.pickle").open("rb") as handle:
        all_types = pickle.load(handle)
    full = OLP.create_attr_dict(
        str(node_path), mapping, details=False, attr_types=all_types[metadata["web_name"]]
    )
    indices = []
    for trait, expected_type in zip(SHARED_TRAITS, SHARED_TYPES):
        if trait not in full["attr_names"]:
            raise ValueError(f"web {web_id} is missing globally shared B1 trait {trait!r}")
        index = full["attr_names"].index(trait)
        actual_type = int(full["attr_types"][index])
        if actual_type != expected_type:
            raise ValueError(
                f"web {web_id} trait {trait!r} has type {actual_type}; expected {expected_type}"
            )
        indices.append(index)
    aligned: dict[str, Any] = {
        "attr_names": list(SHARED_TRAITS),
        "attr_types": list(SHARED_TYPES),
    }
    for node, values in full.items():
        if node not in ("attr_names", "attr_types"):
            aligned[node] = np.asarray(values)[indices]
    return aligned


def _features(graph: nx.DiGraph, pairs: np.ndarray, attributes: dict[str, Any]) -> pd.DataFrame:
    if len(pairs) == 0:
        return pd.DataFrame(columns=VANILLA_FEATURES)
    frame = OLP.gen_topol_feats_attr_food_web(
        graph, pairs, attributes, include_topo=True, K=3, details=False
    )
    missing = set(VANILLA_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"upstream B1 omitted shared-trait features: {sorted(missing)}")
    return frame.loc[:, VANILLA_FEATURES].replace([np.inf, -np.inf], 100000)


def _training_rows(
    case: Any, dropout_seed: int, cache_dir: Path | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    web_id = int(case.web_id)
    cache_path = (
        cache_dir / f"v{FEATURE_VERSION}_seed{dropout_seed}_web{web_id}.npz"
        if cache_dir else None
    )
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path) as cached:
            x = pd.DataFrame(cached["x"], columns=VANILLA_FEATURES)
            return x, pd.Series(cached["y"].astype(int))

    mapping = adapter._node_mapping(
        adapter.DATA_ROOT / case.metadata["folder"] / f"{web_id}_node_attr_list.txt"
    )
    attributes = _shared_attributes(web_id, case.metadata, mapping)
    pool = adapter._internal_pairs(case.visible, mapping)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(mapping)))
    graph.add_edges_from(map(tuple, pool))

    rng = random.Random(int(dropout_seed) * 1_000_003 + web_id)
    ordered_edges = sorted(graph.edges())
    retained = rng.sample(ordered_edges, int(len(ordered_edges) * 0.8))
    positives = np.asarray(sorted(set(ordered_edges) - set(retained)), dtype=int).reshape(-1, 2)
    negatives = adapter._unobserved_pairs(graph)
    if len(negatives) > 10_000:
        negatives = negatives[rng.sample(range(len(negatives)), 10_000)]

    inner = nx.DiGraph()
    inner.add_nodes_from(graph.nodes())
    inner.add_edges_from(retained)
    x = pd.concat(
        [_features(inner, positives, attributes), _features(inner, negatives, attributes)],
        ignore_index=True,
    )
    y = pd.Series(np.r_[np.ones(len(positives), dtype=np.int8), np.zeros(len(negatives), dtype=np.int8)])
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, x=x.to_numpy(dtype=np.float32), y=y.to_numpy(dtype=np.int8))
    return x, y


def _worker(payload: tuple[TrainingGraph, int, str]):
    case, dropout_seed, cache = payload
    _training_rows(case, dropout_seed, Path(cache))


def fit_pooled_vanilla_forest(
    train_cases: list[Any],
    *,
    model_seed: int,
    dropout_seed: int,
    cache_dir: Path,
    workers: int = 4,
):
    cases = [
        TrainingGraph(int(c.web_id), c.metadata, np.asarray(c.visible, dtype=int))
        for c in train_cases
    ]
    payloads = [(case, dropout_seed, str(cache_dir)) for case in cases]
    missing = [
        p for p in payloads
        if not (cache_dir / f"v{FEATURE_VERSION}_seed{dropout_seed}_web{p[0].web_id}.npz").exists()
    ]
    if missing and workers > 1:
        print(f"Building full B1 features for {len(missing)} uncached webs ({workers} workers)", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            list(executor.map(_worker, missing, chunksize=1))
    elif missing:
        for index, payload in enumerate(missing, 1):
            print(f"B1 feature generation {index}/{len(missing)} web={payload[0].web_id}", flush=True)
            _training_rows(payload[0], dropout_seed, cache_dir)

    frames, labels = [], []
    for case in cases:
        path = cache_dir / f"v{FEATURE_VERSION}_seed{dropout_seed}_web{case.web_id}.npz"
        with np.load(path) as cached:
            frames.append(pd.DataFrame(cached["x"], columns=VANILLA_FEATURES))
            labels.append(pd.Series(cached["y"].astype(int)))
    x_df = pd.concat(frames, ignore_index=True).loc[:, VANILLA_FEATURES]
    y = pd.concat(labels, ignore_index=True).to_numpy(dtype=int)
    x = x_df.fillna(x_df.mean()).fillna(0).to_numpy(dtype=np.float32)

    tune_rows = min(25_000, len(y))
    sampler_split = StratifiedShuffleSplit(n_splits=1, train_size=tune_rows, random_state=model_seed)
    tune_idx, _ = next(sampler_split.split(x, y))
    x_tune, y_tune = x[tune_idx], y[tune_idx]
    print(f"Tuning full B1 features on {len(y_tune):,}/{len(y):,} pooled examples", flush=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=model_seed)
    depths, estimators = [3, 5, 7, 10, 12], [25, 50, 90, 120]
    best, best_score = (depths[0], estimators[0]), -np.inf
    for depth in depths:
        for n_estimators in estimators:
            fold_scores = []
            for train_idx, valid_idx in cv.split(x_tune, y_tune):
                sampler = RandomOverSampler(random_state=model_seed)
                x_train, y_train = sampler.fit_resample(x_tune[train_idx], y_tune[train_idx])
                forest = OLP.RandomForestClassifier(
                    max_depth=depth,
                    n_estimators=n_estimators,
                    random_state=model_seed,
                    n_jobs=-1,
                ).fit(x_train, y_train)
                # RandomForest's prediction parallelism emits one sklearn
                # configuration warning per worker in this environment. It
                # does not change predictions, so keep validation serial.
                forest.n_jobs = 1
                positive_class = list(forest.classes_).index(1)
                fold_scores.append(
                    average_precision_score(
                        y_tune[valid_idx], forest.predict_proba(x_tune[valid_idx])[:, positive_class]
                    )
                )
            score = float(np.mean(fold_scores))
            if score > best_score:
                best, best_score = (depth, n_estimators), score

    sampler = RandomOverSampler(random_state=model_seed)
    x_train, y_train = sampler.fit_resample(x, y)
    print(f"Fitting full-feature B1 forest on {len(y_train):,} oversampled rows; params={best}", flush=True)
    forest = OLP.RandomForestClassifier(
        max_depth=best[0], n_estimators=best[1], random_state=model_seed, n_jobs=-1
    ).fit(x_train, y_train)
    forest.n_jobs = 1
    return forest, best


def score_vanilla_candidates(model, case: Any) -> np.ndarray:
    web_id = int(case.web_id)
    mapping = adapter._node_mapping(
        adapter.DATA_ROOT / case.metadata["folder"] / f"{web_id}_node_attr_list.txt"
    )
    attributes = _shared_attributes(web_id, case.metadata, mapping)
    visible = adapter._internal_pairs(case.visible, mapping)
    candidates = adapter._internal_pairs(case.candidate_pairs, mapping)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(mapping)))
    graph.add_edges_from(map(tuple, visible))
    candidate_frame = _features(graph, candidates, attributes)
    candidate_frame = candidate_frame.fillna(candidate_frame.mean()).fillna(0)
    positive_class = list(model.classes_).index(1)
    return model.predict_proba(candidate_frame.to_numpy(dtype=np.float32))[:, positive_class]

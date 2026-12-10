"""Pooled B1 transfer forest using the paper implementation's topology predictors."""

from __future__ import annotations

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
from .upstream import OLP


TOPOLOGY_FEATURES = [
    "LNTDi", "LNTDj", "trophic-i", "trophic-j", "PPRD", "PRDi", "PRDj",
    "DSPBCi", "DSPBCj", "LCi", "LCj", "LRA", "dLRA", "mLRA",
    "LRA-approx", "dLRA-approx", "mLRA-approx", "DSP", "ANDIi", "ANDIj",
    "ANDOi", "ANDOj", "ECIi", "ECIj", "ECOi", "ECOj", "DCIi", "DCIj",
    "DCOi", "DCOj", "CCIi", "CCIj", "CCOi", "CCOj", "KCIi", "KCIj",
    "KCOi", "KCOj", "EPA", "LCCDi", "LCCDj", "ECN", "ECN-score", "ELHN",
    "EJC", "ERA", "EAA", "KNN-in-D5", "KNN-out-D5", "KNN-in-D6", "KNN-out-D6",
]


@dataclass
class TrainingGraph:
    web_id: int
    metadata: dict[str, Any]
    visible: np.ndarray


def _features(graph: nx.DiGraph, pairs: np.ndarray) -> pd.DataFrame:
    if len(pairs) == 0:
        return pd.DataFrame(columns=TOPOLOGY_FEATURES)
    frame = OLP.gen_topol_feats_attr_food_web(
        graph, pairs, {}, include_topo=True, K=3, details=False
    )
    missing = set(TOPOLOGY_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"B1 topology feature generator omitted columns: {sorted(missing)}")
    return frame.loc[:, TOPOLOGY_FEATURES].replace([np.inf, -np.inf], 100000)


def _case_training_rows(case: Any, seed: int, cache_dir: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Create one web's B1-style dropout examples from its visible pool."""
    web_id = int(case.web_id)
    cache_path = cache_dir / f"seed{seed}_web{web_id}.npz" if cache_dir else None
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path) as cached:
            return pd.DataFrame(cached["x"], columns=TOPOLOGY_FEATURES), pd.Series(cached["y"].astype(int))
    metadata = case.metadata
    mapping = adapter._node_mapping(
        adapter.DATA_ROOT / metadata["folder"] / f"{web_id}_node_attr_list.txt"
    )
    pool = adapter._internal_pairs(case.visible, mapping)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(mapping)))
    graph.add_edges_from(map(tuple, pool))

    web_seed = int(seed) * 1_000_003 + web_id
    rng = random.Random(web_seed)
    ordered = sorted(graph.edges())
    inner_edges = rng.sample(ordered, int(len(ordered) * 0.8))
    inner_set = set(inner_edges)
    positives = np.asarray(sorted(set(ordered) - inner_set), dtype=int).reshape(-1, 2)
    negatives = adapter._unobserved_pairs(graph)
    if len(negatives) > 10_000:
        negatives = negatives[rng.sample(range(len(negatives)), 10_000)]

    inner = nx.DiGraph()
    inner.add_nodes_from(graph.nodes())
    inner.add_edges_from(inner_edges)
    x_pos = _features(inner, positives)
    x_neg = _features(inner, negatives)
    x = pd.concat([x_pos, x_neg], ignore_index=True)
    y = pd.Series(np.r_[np.ones(len(x_pos), dtype=int), np.zeros(len(x_neg), dtype=int)])
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, x=x.to_numpy(dtype=np.float32), y=y.to_numpy(dtype=np.int8))
    return x, y


def _training_worker(payload: tuple[TrainingGraph, int, str | None]):
    case, seed, cache_dir = payload
    _case_training_rows(case, seed, Path(cache_dir) if cache_dir else None)
    return None


def fit_pooled_forest(
    train_cases: list[Any],
    seed: int = 0,
    dropout_seed: int | None = None,
    cache_dir: Path | None = None,
    workers: int = 1,
):
    """Fit a fold-local pooled forest, tuning with B1's five-fold PR-AUC grid."""
    feature_frames, labels = [], []
    cases = [
        TrainingGraph(int(c.web_id), c.metadata, np.asarray(c.visible, dtype=int))
        for c in train_cases
    ]
    actual_dropout_seed = seed if dropout_seed is None else dropout_seed
    outputs = _training_examples(cases, actual_dropout_seed, cache_dir, workers)
    for x, y in outputs:
        if y.sum() == 0 or (y == 0).sum() == 0:
            continue
        feature_frames.append(x)
        labels.append(y)
    if not feature_frames:
        raise ValueError("No usable training-web examples for pooled B1.")

    x = pd.concat(feature_frames, ignore_index=True).loc[:, TOPOLOGY_FEATURES]
    y = pd.concat(labels, ignore_index=True).to_numpy(dtype=int)
    # Match the upstream feature-matrix preprocessing, oversampling, CV folds,
    # parameter grid, PR-AUC objective, and random-forest implementation.
    # sklearn trees use float32 internally; keeping the pooled matrix in that
    # dtype avoids a second, much larger copy during the fold-local fit.
    x = x.fillna(x.mean()).to_numpy(dtype=np.float32)
    best = select_forest_params(x, y, seed)
    return fit_forest(x, y, best, seed), best


def _training_examples(cases: list[TrainingGraph], dropout_seed: int, cache_dir: Path | None, workers: int):
    """Dropout examples of every training web; with several workers they are built in parallel through the cache."""
    payloads = [(case, dropout_seed, str(cache_dir) if cache_dir else None) for case in cases]
    if workers > 1:
        if cache_dir is None:
            raise ValueError("parallel feature extraction requires cache_dir")
        missing = [
            payload for payload in payloads
            if not (cache_dir / f"seed{dropout_seed}_web{payload[0].web_id}.npz").exists()
        ]
        if missing:
            print(f"Building B1 features for {len(missing)} uncached webs with {workers} workers", flush=True)
            with ProcessPoolExecutor(max_workers=workers) as executor:
                list(executor.map(_training_worker, missing, chunksize=1))
        else:
            print(f"Loaded cached B1 features for all {len(cases)} training webs", flush=True)
        outputs = []
        for case in cases:
            cache_path = cache_dir / f"seed{dropout_seed}_web{case.web_id}.npz"
            with np.load(cache_path) as cached:
                outputs.append(
                    (pd.DataFrame(cached["x"], columns=TOPOLOGY_FEATURES), pd.Series(cached["y"].astype(int)))
                )
    else:
        outputs = []
        for index, payload in enumerate(payloads, start=1):
            print(f"B1 pooled feature generation {index}/{len(cases)} web={payload[0].web_id}", flush=True)
            outputs.append(
                _case_training_rows(
                    payload[0],
                    payload[1],
                    Path(payload[2]) if payload[2] else None,
                )
            )
    return outputs


def select_forest_params(x: np.ndarray, y: np.ndarray, seed: int, serial_predict: bool = False) -> tuple[int, int]:
    """B1's random-forest grid with five-fold PR-AUC selection; returns ``(max_depth, n_estimators)``.

    It keeps the complete upstream grid and selection, but tunes on a stratified
    sample of at most 25,000 pooled examples to limit the cost. ``serial_predict``
    scores the validation folds with one thread.
    """
    tune_rows = min(25_000, len(y))
    tune_split = StratifiedShuffleSplit(n_splits=1, train_size=tune_rows, random_state=seed)
    tune_idx, _ = next(tune_split.split(x, y))
    x_tune, y_tune = x[tune_idx], y[tune_idx]
    print(f"Tuning B1 grid on stratified subset ({len(y_tune):,}/{len(y):,} pooled examples)", flush=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    depths, estimators = [3, 5, 7, 10, 12], [25, 50, 90, 120]
    best, best_score = (depths[0], estimators[0]), -np.inf
    for depth in depths:
        for n_est in estimators:
            fold_scores = []
            for train_idx, val_idx in cv.split(x_tune, y_tune):
                sampler = RandomOverSampler(random_state=seed)
                x_train, y_train = sampler.fit_resample(x_tune[train_idx], y_tune[train_idx])
                model = OLP.RandomForestClassifier(
                    max_depth=depth, n_estimators=n_est, random_state=seed, n_jobs=-1
                ).fit(x_train, y_train)
                if serial_predict:
                    model.n_jobs = 1
                pidx = list(model.classes_).index(1)
                val_scores = model.predict_proba(x_tune[val_idx])[:, pidx]
                fold_scores.append(average_precision_score(y_tune[val_idx], val_scores))
            score = float(np.mean(fold_scores))
            if score > best_score:
                best, best_score = (depth, n_est), score
    return best


def fit_forest(x: np.ndarray, y: np.ndarray, best: tuple[int, int], seed: int):
    """Oversample the positives and fit the final forest on every pooled example."""
    sampler = RandomOverSampler(random_state=seed)
    x_train, y_train = sampler.fit_resample(x, y)
    print(f"Fitting pooled B1 forest on {len(y_train):,} oversampled rows; params={best}", flush=True)
    model = OLP.RandomForestClassifier(
        max_depth=best[0], n_estimators=best[1], random_state=seed, n_jobs=-1
    ).fit(x_train, y_train)
    return model


def score_candidates(model, case: Any) -> np.ndarray:
    web_id = int(case.web_id)
    mapping = adapter._node_mapping(
        adapter.DATA_ROOT / case.metadata["folder"] / f"{web_id}_node_attr_list.txt"
    )
    visible = adapter._internal_pairs(case.visible, mapping)
    candidates = adapter._internal_pairs(case.candidate_pairs, mapping)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(mapping)))
    graph.add_edges_from(map(tuple, visible))
    candidate_features = _features(graph, candidates)
    candidate_features = candidate_features.fillna(candidate_features.mean()).fillna(0)
    x = candidate_features.to_numpy(dtype=np.float32)
    pidx = list(model.classes_).index(1)
    return model.predict_proba(x)[:, pidx]

"""The evaluation every model and baseline goes through.

- ``build_cases`` turns the saved splits into one ``EvaluationCase`` per test web.
- A model only gets ``case.scorer_input()``: the species, the visible links (the
  80% pool, or fewer links in Setting 4) and the candidate pairs. The hidden
  test links stay inside the case.
- Candidates are all ordered pairs that are not a self pair and not in the pool.
  The hidden links are the positives; every other candidate is a negative.
- ``evaluate_case`` computes AP, relative AP (AP divided by the share of
  positives, so a random ranking scores about 1) and ROC-AUC for one web.
- ``save_results`` averages runs per web, webs per study, then studies.

This module alone decides which pairs are candidates, which are positives, and
how metrics are aggregated.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_NETWORKS = (
    REPO_ROOT
    / "data/raw_zenodo/lucyvk-food_web_link_prediction-cc2c5e7/Real_Networks"
)
INPUT_ROOT = RAW_NETWORKS / "Input_Data_Disaggregated_Lifestage"
SPLITS_PATH = REPO_ROOT / "data/processed/splits.pkl"


def load_splits(path: Path = SPLITS_PATH) -> dict[str, Any]:
    """Load the fixed project link and web-level splits."""
    with path.open("rb") as split_file:
        return pickle.load(split_file)


def load_web_index() -> pd.DataFrame:
    """Return web ID, study, ecosystem, folder, node count, and edge count."""
    metadata_path = RAW_NETWORKS / "Data_PreProcessing_Code_Disaggregated_Lifestage/fw_metadata.pickle"
    source_path = RAW_NETWORKS / "Original_Data/283_2_FoodWebDataBase_2018_12_10.csv"

    with metadata_path.open("rb") as metadata_file:
        metadata = pickle.load(metadata_file)

    citations = (
        pd.read_csv(source_path, usecols=["foodweb.name", "link.citation"])
        .groupby("foodweb.name")["link.citation"]
        .first()
        .to_dict()
    )

    folders = {
        int(path.name.rsplit("_", 1)[1]): path
        for path in INPUT_ROOT.iterdir()
        if path.is_dir() and path.name.rsplit("_", 1)[-1].isdigit()
    }

    records = []
    for web_name, metadata_row in metadata.items():
        web_id = int(metadata_row["fw_id"])
        folder = folders[web_id]
        node_path = folder / f"{web_id}_node_attr_list.txt"
        edge_path = folder / f"{web_id}_edge_list.txt"
        records.append(
            {
                "web_id": web_id,
                "web_name": web_name,
                "folder": folder.name,
                "study": citations.get(web_name, "unknown"),
                "ecosystem": metadata_row["ecosystem.type"],
                "num_nodes": _line_count(node_path) - 1,
                "num_edges": _line_count(edge_path),
            }
        )

    return pd.DataFrame(records).sort_values("web_id").reset_index(drop=True)


def read_full_edges(web_id: int, folder: str) -> set[tuple[int, int]]:
    """Read one raw food-web edge set using project node IDs."""
    edge_path = INPUT_ROOT / folder / f"{web_id}_edge_list.txt"
    with edge_path.open() as edge_file:
        return {tuple(map(int, line.split())) for line in edge_file if line.strip()}


def _line_count(path: Path) -> int:
    """Count text-file lines without leaving an open file handle."""
    with path.open() as text_file:
        return sum(1 for _ in text_file)


def candidate_labels(
    num_nodes: int,
    pool: np.ndarray,
    hidden: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Create the common candidate mask and hidden-link label matrix.

    Visible links and self-loops are not candidates. Hidden links are the only
    positives; every other candidate pair is a negative.
    """
    pool = np.asarray(pool, dtype=int)
    hidden = np.asarray(hidden, dtype=int)

    if pool.ndim != 2 or pool.shape[1] != 2:
        raise ValueError("pool must have shape (num_edges, 2).")
    if hidden.ndim != 2 or hidden.shape[1] != 2:
        raise ValueError("hidden must have shape (num_edges, 2).")
    if np.any(pool < 0) or np.any(hidden < 0):
        raise ValueError("edge IDs must be non-negative.")
    if np.any(pool >= num_nodes) or np.any(hidden >= num_nodes):
        raise ValueError("edge IDs exceed num_nodes.")

    pool_set = set(map(tuple, pool))
    hidden_set = set(map(tuple, hidden))
    if pool_set & hidden_set:
        raise ValueError("visible pool and hidden links overlap.")
    if any(source == target for source, target in pool_set | hidden_set):
        raise ValueError("self-loops are not valid food-web links.")

    candidates = np.ones((num_nodes, num_nodes), dtype=bool)
    np.fill_diagonal(candidates, False)
    candidates[pool[:, 0], pool[:, 1]] = False

    labels = np.zeros((num_nodes, num_nodes), dtype=bool)
    labels[hidden[:, 0], hidden[:, 1]] = True

    if not np.all(candidates[hidden[:, 0], hidden[:, 1]]):
        raise AssertionError("a hidden link is absent from the candidate set.")
    return candidates, labels


def web_metrics(
    scores: np.ndarray,
    candidates: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float | int]:
    """Evaluate an n-by-n score matrix using the shared candidate contract."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != candidates.shape:
        raise ValueError("scores must have the same shape as candidates.")
    if not np.isfinite(scores[candidates]).all():
        raise ValueError("candidate scores contain NaN or infinity.")

    return rank_metrics(labels[candidates], scores[candidates])


def rank_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float | int]:
    """Compute shared ranking metrics from aligned candidate labels and scores."""
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.ndim != 1 or y_score.ndim != 1 or len(y_true) != len(y_score):
        raise ValueError("labels and scores must be equally sized one-dimensional arrays.")
    if not np.isfinite(y_score).all():
        raise ValueError("candidate scores contain NaN or infinity.")

    positives = int(y_true.sum())
    if positives == 0 or positives == len(y_true):
        raise ValueError("metrics require both positive and negative candidates.")

    ap = float(average_precision_score(y_true, y_score))
    base_ap = float(y_true.mean())
    return {
        "ap": ap,
        "base_ap": base_ap,
        "relative_ap": ap / base_ap,
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "num_hidden_links": positives,
        "num_candidates": int(len(y_true)),
    }


class EvaluationCase:
    """All information a model may use to score exactly one test web.

    ``visible`` is the graph supplied to the model. ``hidden`` is deliberately
    available only to this evaluation object, never to the scorer contract.
    ``pool`` defines the fixed candidate set, including in few-link settings.
    So in Setting 4 a scorer must use ``candidate_pairs`` only as the list of
    pairs to score: the pairs left out of it are pool links it is not shown.
    """

    def __init__(
        self,
        *,
        web_id: int,
        seed: int,
        setting: str,
        fold: int,
        metadata: dict[str, Any],
        pool: np.ndarray,
        visible: np.ndarray,
        hidden: np.ndarray,
        visible_level: str | None = None,
    ) -> None:
        self.web_id = web_id
        self.seed = seed
        self.setting = setting
        self.fold = fold
        self.metadata = metadata
        self.pool = np.asarray(pool, dtype=int)
        self.visible = np.asarray(visible, dtype=int)
        self.hidden = np.asarray(hidden, dtype=int)
        self.visible_level = visible_level or "pool"

        pool_set = set(map(tuple, self.pool))
        visible_set = set(map(tuple, self.visible))
        if not visible_set.issubset(pool_set):
            raise ValueError("model-visible links must be a subset of the canonical pool.")

        self.candidates, self.labels = candidate_labels(
            int(metadata["num_nodes"]), self.pool, self.hidden
        )
        self.candidate_pairs = np.argwhere(self.candidates)

    @property
    def num_nodes(self) -> int:
        return int(self.metadata["num_nodes"])

    def scorer_input(self) -> dict[str, Any]:
        """Return only data a model is permitted to inspect while scoring."""
        return {
            "web_id": self.web_id,
            "seed": self.seed,
            "setting": self.setting,
            "fold": self.fold,
            "visible_level": self.visible_level,
            "metadata": self.metadata.copy(),
            "visible_edges": self.visible.copy(),
            "candidate_pairs": self.candidate_pairs.copy(),
        }


Scorer = Callable[[dict[str, Any]], np.ndarray]


def build_cases(
    setting: Literal["same", "web", "study", "eco"],
    *,
    seed: int,
    fold: int = 0,
    split: Literal["train", "val", "test"] = "test",
    visible_level: str | None = None,
    web_ids: list[int] | None = None,
) -> list[EvaluationCase]:
    """Build leakage-safe cases for Settings 1-4 from the saved project splits.

    ``setting='same'`` is Setting 1. ``web`` is Setting 1.5 (held-out web: random
    web folds, studies may be on both sides). ``study`` and ``eco`` provide
    Settings 2 and 3. Supplying ``visible_level`` (`f00`, `f05`, `f20`, or `f50`) creates
    Setting-4 cases while retaining the same candidate labels.
    """
    splits = load_splits()
    if seed not in splits["seeds"]:
        raise ValueError(f"unknown split seed: {seed}")
    if setting not in splits["folds"]:
        raise ValueError(f"unknown setting: {setting}")

    folds = splits["folds"][setting][seed]
    if fold < 0 or fold >= len(folds):
        raise ValueError(f"invalid fold {fold} for setting {setting}")
    if visible_level is not None and visible_level not in splits["visible_levels"]:
        raise ValueError(f"unknown visible level: {visible_level}")

    selected = folds[fold][split]
    if web_ids is not None:
        allowed = set(web_ids)
        selected = [web_id for web_id in selected if web_id in allowed]

    index = load_web_index().set_index("web_id").to_dict("index")
    cases = []
    for web_id in selected:
        pool, hidden = splits["links"][seed][web_id]
        visible = pool if visible_level is None else splits["few_links"][seed][visible_level][web_id]
        cases.append(
            EvaluationCase(
                web_id=int(web_id),
                seed=seed,
                setting=setting,
                fold=fold,
                metadata=index[int(web_id)],
                pool=pool,
                visible=visible,
                hidden=hidden,
                visible_level=visible_level,
            )
        )
    return cases


def evaluate_case(model: str, case: EvaluationCase, scorer: Scorer) -> dict[str, Any]:
    """Score one case and return a standardized, report-ready result row.

    A scorer may return either an ``n x n`` matrix or one score per supplied
    ``candidate_pairs`` row.  The scorer never receives hidden test links.
    """
    raw_scores = np.asarray(scorer(case.scorer_input()), dtype=float)
    if raw_scores.shape == case.candidates.shape:
        metrics = web_metrics(raw_scores, case.candidates, case.labels)
    elif raw_scores.shape == (len(case.candidate_pairs),):
        metrics = rank_metrics(case.labels[case.candidates], raw_scores)
    else:
        raise ValueError(
            "scorer must return an n-by-n matrix or a vector aligned with candidate_pairs"
        )

    return {
        "model": model,
        "setting": case.setting,
        "fold": case.fold,
        "split_seed": case.seed,
        "visible_level": case.visible_level,
        "web_id": case.web_id,
        "web_name": case.metadata["web_name"],
        "study": case.metadata["study"],
        "ecosystem": case.metadata["ecosystem"],
        "num_nodes": case.num_nodes,
        "num_visible_links": len(case.visible),
        **metrics,
    }


def evaluate_cases(model: str, cases: list[EvaluationCase], scorer: Scorer) -> pd.DataFrame:
    """Evaluate a scorer over cases using the one shared project protocol."""
    return pd.DataFrame([evaluate_case(model, case, scorer) for case in cases])


def save_results(results: pd.DataFrame, output_dir: str | Path) -> tuple[Path, Path, Path, Path, Path]:
    """Write per-run, per-web, per-study, overall, and consolidated tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_web, per_study, overall = aggregate_study_level(results)

    paths = (
        output_dir / "metrics_per_run.csv",
        output_dir / "metrics_per_web.csv",
        output_dir / "metrics_per_study.csv",
        output_dir / "overall_metrics.csv",
        output_dir / "consolidated_metrics.csv",
    )
    results.to_csv(paths[0], index=False)
    per_web.to_csv(paths[1], index=False)
    per_study.to_csv(paths[2], index=False)
    overall.to_csv(paths[3], index=False)
    consolidated = pd.concat(
        [
            results.assign(result_level="run"),
            per_web.assign(result_level="web"),
            per_study.assign(result_level="study"),
            overall.assign(result_level="overall"),
        ],
        ignore_index=True,
        sort=False,
    )
    consolidated.to_csv(paths[4], index=False)
    return paths


def aggregate_study_level(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Average runs per web (over split seeds), then webs per study, then studies overall.

    Studies differ a lot in size (one has 124 webs, ten have only one), so the
    overall score gives every study the same weight.
    """
    required = {"model", "setting", "web_id", "study", "ap", "base_ap", "relative_ap", "roc_auc"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"results are missing required columns: {sorted(missing)}")

    metrics = ["ap", "base_ap", "relative_ap", "roc_auc"]

    def summarize(frame: pd.DataFrame, keys: list[str], count_name: str) -> pd.DataFrame:
        grouped = frame.groupby(keys, dropna=False)[metrics]
        means = grouped.mean()
        stds = grouped.std(ddof=1).fillna(0.0).add_suffix("_std")
        counts = grouped.size().rename(count_name)
        return pd.concat([means, stds, counts], axis=1).reset_index()

    web_keys = ["model", "setting", "web_id", "study"]
    per_web = summarize(results, web_keys, "n_runs")
    per_study = summarize(per_web, ["model", "setting", "study"], "n_webs")
    overall = summarize(per_study, ["model", "setting"], "n_studies")
    return per_web, per_study, overall


def audit_splits() -> dict[str, int]:
    """Assert all saved link and cross-web split invariants; return a summary."""
    splits = load_splits()
    web_index = load_web_index()
    by_id = web_index.set_index("web_id").to_dict("index")

    link_checks = 0
    for seed, links_by_web in splits["links"].items():
        for web_id, (pool, hidden) in links_by_web.items():
            metadata = by_id[int(web_id)]
            full = read_full_edges(int(web_id), metadata["folder"])
            pool_set = set(map(tuple, np.asarray(pool, dtype=int)))
            hidden_set = set(map(tuple, np.asarray(hidden, dtype=int)))

            assert not (pool_set & hidden_set), f"seed={seed}, web={web_id}: overlap"
            assert pool_set | hidden_set == full, f"seed={seed}, web={web_id}: not a full partition"
            candidates, labels = candidate_labels(metadata["num_nodes"], pool, hidden)
            assert int(labels[candidates].sum()) == len(hidden_set)
            link_checks += 1

    fold_checks = 0
    for setting in ("study", "eco"):
        for seed, folds in splits["folds"][setting].items():
            for fold_id, fold in enumerate(folds):
                train, validation, test = (set(fold[name]) for name in ("train", "val", "test"))
                assert not (train & validation or train & test or validation & test), (
                    f"{setting}, seed={seed}, fold={fold_id}: web overlap"
                )

                train_studies = {by_id[web_id]["study"] for web_id in train}
                val_studies = {by_id[web_id]["study"] for web_id in validation}
                test_studies = {by_id[web_id]["study"] for web_id in test}
                assert not (train_studies & val_studies), f"{setting}: train/val study overlap"
                assert not ((train_studies | val_studies) & test_studies), (
                    f"{setting}: train-or-val/test study overlap"
                )

                if setting == "eco":
                    test_ecosystems = {by_id[web_id]["ecosystem"] for web_id in test}
                    assert len(test_ecosystems) == 1, f"eco, seed={seed}, fold={fold_id}: multiple test ecosystems"
                fold_checks += 1

    # Setting 1.5 (held-out web): webs never on two sides, and every web is a test web exactly once per seed.
    all_webs = set(by_id)
    for seed, folds in splits["folds"].get("web", {}).items():
        tested = []
        for fold_id, fold in enumerate(folds):
            train, validation, test = (set(fold[name]) for name in ("train", "val", "test"))
            assert not (train & validation or train & test or validation & test), (
                f"web, seed={seed}, fold={fold_id}: web overlap"
            )
            assert train | validation | test == all_webs, f"web, seed={seed}, fold={fold_id}: webs missing"
            tested.extend(fold["test"])
            fold_checks += 1
        assert sorted(tested) == sorted(all_webs), f"web, seed={seed}: every web must be tested exactly once"

    return {
        "webs": len(web_index),
        "seeds": len(splits["seeds"]),
        "link_partitions_checked": link_checks,
        "cross_web_folds_checked": fold_checks,
    }

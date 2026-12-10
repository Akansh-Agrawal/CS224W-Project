#!/usr/bin/env python3
"""Evaluate pooled, topology-only B1 transfer on unseen food webs."""

from __future__ import annotations

import argparse
import json
import joblib
import os
import sys
from pathlib import Path
from typing import Any, Callable

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baselines.b1.transfer import fit_pooled_forest, score_candidates  # noqa: E402
from src.evaluation import build_cases, evaluate_case, save_results  # noqa: E402
from src.evaluation.protocol import load_splits  # noqa: E402


MODEL = "B1_pooled_topology_RF"
CHECKPOINT_VERSION = 2


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """The command line; the parser is returned too, so later checks can report errors through it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", nargs="+", choices=("web", "study", "eco"), default=["web", "study", "eco"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=4, help="parallel B1 per-web feature extraction jobs")
    parser.add_argument("--out", type=Path, default=Path("results/b1/transfer_v1"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return parser, args


def _prepare_output(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[Path, dict]:
    """Check ``--out`` and the requested seeds; returns the output folder and the saved splits."""
    out = (REPO_ROOT / args.out).resolve()
    if REPO_ROOT not in out.parents:
        parser.error("--out must be inside the repository")
    out.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    for setting in args.settings:
        for seed in args.seeds:
            if seed not in splits["seeds"]:
                parser.error(f"unknown split seed {seed}; available: {splits['seeds']}")
    return out, splits


def _run_config(args: argparse.Namespace) -> dict:
    """What the run writes to config.json."""
    config = {
        "model": MODEL,
        "description": "Pooled B1 transfer variant; shared topology-only feature set",
        "training_webs": "fold train webs only; visible pool links only",
        "dropout": "within each training web, retain 80% of visible pool links; remaining 20% are positives",
        "negative_sampling": "B1 unobserved-pair pool, capped at 10000 examples per training web",
        "features": "B1 upstream topology predictors, K=3; no web-specific trait predictors",
        "tuning": "B1 upstream RF grid and five-fold stratified PR-AUC selection on a seeded 25000-row sample; "
        "final forest uses all pooled examples",
        "settings": args.settings,
        "seeds": args.seeds,
        "folds": args.folds or "all",
    }
    return config


def main() -> None:
    """Fit (or load) one pooled forest per (setting, split seed, fold) and score its test webs.

    Rows are rewritten after each web, so a stopped run resumes where it stopped.
    """
    parser, args = parse_args()
    out, splits = _prepare_output(args, parser)
    (out / "config.json").write_text(json.dumps(_run_config(args), indent=2))
    metrics_path = out / "metrics_per_run.csv"
    rows = pd.read_csv(metrics_path).to_dict("records") if metrics_path.exists() else []
    completed = {
        (str(row["model"]), str(row["setting"]), int(row["split_seed"]), int(row["fold"]), int(row["web_id"]))
        for row in rows
        if str(row["model"]) == MODEL
    }
    expected = set()
    cache_dir = out / "feature_cache"
    model_dir = out / "fold_models"
    for setting in args.settings:
        for seed in args.seeds:
            n_folds = len(splits["folds"][setting][seed])
            folds = args.folds if args.folds is not None else range(n_folds)
            for fold in folds:
                if fold < 0 or fold >= n_folds:
                    parser.error(
                        f"invalid fold {fold} for setting={setting}, seed={seed}; valid range is 0..{n_folds - 1}"
                    )
                train_cases = build_cases(setting, seed=seed, fold=fold, split="train")
                test_cases = build_cases(setting, seed=seed, fold=fold, split="test")
                expected.update((MODEL, setting, seed, fold, case.web_id) for case in test_cases)
                pending = [
                    case for case in test_cases
                    if (MODEL, setting, seed, fold, case.web_id) not in completed
                ]
                if not pending:
                    print(f"skip completed setting={setting} seed={seed} fold={fold}", flush=True)
                    continue
                model_path = model_dir / f"{setting}_seed{seed}_fold{fold}.joblib"
                model, params = _load_or_fit(
                    model_path,
                    lambda: fit_pooled_forest(
                        train_cases, seed=10_000 + seed + fold, dropout_seed=seed,
                        cache_dir=cache_dir, workers=args.workers,
                    ),
                )
                print(
                    f"fit setting={setting} seed={seed} fold={fold} train_webs={len(train_cases)} params={params}",
                    flush=True,
                )
                for case in pending:
                    result = evaluate_case(
                        MODEL,
                        case,
                        lambda _model_input, m=model, c=case: score_candidates(m, c),
                    )
                    rows.append(result)
                    completed.add((MODEL, setting, seed, fold, case.web_id))
                    relative_ap = result["relative_ap"]
                    print(f"scored web={case.web_id} seed={seed} fold={fold} RelativeAP={relative_ap:.2f}", flush=True)
                    _write_rows(rows, metrics_path)
    _check_and_save(rows, expected, out)


def _check_and_save(rows: list[dict], expected: set[tuple], out: Path) -> None:
    """Fail if an expected result row is missing; otherwise rebuild the summary tables."""
    if rows:
        result_frame = pd.DataFrame(rows).drop_duplicates(
            subset=["model", "setting", "web_id", "split_seed", "fold"], keep="last"
        )
        actual = {
            (str(row.model), str(row.setting), int(row.split_seed), int(row.fold), int(row.web_id))
            for row in result_frame.itertuples()
        }
        missing = expected - actual
        if missing:
            raise RuntimeError(f"incomplete B1 transfer run: {len(missing)} expected result rows are missing")
        save_results(result_frame, out)


def _load_or_fit(model_path: Path, fit: Callable[[], tuple[Any, Any]]) -> tuple[Any, Any]:
    """Load the fold's saved forest if it is this model and version; otherwise fit it and save it."""
    saved_model = None
    if model_path.exists():
        try:
            saved_model = joblib.load(model_path)
        except Exception:
            model_path.unlink(missing_ok=True)
    if (
        isinstance(saved_model, dict)
        and saved_model.get("version") == CHECKPOINT_VERSION
        and saved_model.get("model_name") == MODEL
    ):
        return saved_model["model"], saved_model["params"]
    model, params = fit()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path = model_path.with_suffix(".tmp.joblib")
    joblib.dump(
        {
            "version": CHECKPOINT_VERSION,
            "model_name": MODEL,
            "model": model,
            "params": params,
        },
        temporary_model_path,
    )
    os.replace(temporary_model_path, model_path)
    return model, params


def _write_rows(rows: list[dict], metrics_path: Path) -> None:
    """Rewrite every result row through a temporary file, so a stopped run never leaves half a CSV."""
    temporary_path = metrics_path.with_suffix(".tmp.csv")
    pd.DataFrame(rows).drop_duplicates(
        subset=["model", "setting", "web_id", "split_seed", "fold"], keep="last"
    ).to_csv(temporary_path, index=False)
    os.replace(temporary_path, metrics_path)


if __name__ == "__main__":
    main()

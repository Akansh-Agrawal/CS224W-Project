#!/usr/bin/env python3
"""Evaluate pooled vanilla-feature B1 transfer on S1.5, S2, and S3."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import joblib
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baselines.b1.vanilla_transfer import (  # noqa: E402
    SHARED_TRAITS,
    fit_pooled_vanilla_forest,
    score_vanilla_candidates,
)
from src.evaluation import build_cases, evaluate_case, save_results  # noqa: E402
from src.evaluation.protocol import load_splits  # noqa: E402


MODEL = "B1_vanilla_shared_traits_RF"
CHECKPOINT_VERSION = 1


def parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """The command line; the parser is returned too, so later checks can report errors through it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", nargs="+", choices=("web", "study", "eco"), default=["web", "study", "eco"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/b1/vanilla_transfer_v1"))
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
        "description": "Pooled upstream B1 feature pipeline and RF; only globally shared traits",
        "shared_traits": list(SHARED_TRAITS),
        "features": "all upstream B1 topology, trait-value, trait-distance, and trait-KNN predictors for shared traits",
        "training_webs": "fold train webs only; visible pool links only",
        "dropout": "within each training web retain 80% of its visible pool edges; remaining 20% are positive examples",
        "negative_sampling": "B1 unobserved-pair pool, capped at 10000 per training web",
        "tuning": "upstream B1 RF grid and five-fold stratified PR-AUC on a seeded 25000-row sample; "
        "final fit uses all pooled examples",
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
        for row in rows if str(row["model"]) == MODEL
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
                    parser.error(f"invalid fold {fold} for {setting}, seed {seed}")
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
                    lambda: fit_pooled_vanilla_forest(
                        train_cases, model_seed=20_000 + seed + fold, dropout_seed=seed,
                        cache_dir=cache_dir, workers=args.workers,
                    ),
                )

                model.n_jobs = 1
                print(
                    f"fit setting={setting} seed={seed} fold={fold} train_webs={len(train_cases)} params={params}",
                    flush=True,
                )
                for case in pending:
                    result = evaluate_case(
                        MODEL,
                        case,
                        lambda _model_input, m=model, c=case: score_vanilla_candidates(m, c),
                    )
                    rows.append(result)
                    completed.add((MODEL, setting, seed, fold, case.web_id))
                    print(
                        f"scored web={case.web_id} seed={seed} fold={fold} RelativeAP={result['relative_ap']:.2f}",
                        flush=True,
                    )
                    _write_rows(rows, metrics_path)

    _check_and_save(rows, expected, out)


def _check_and_save(rows: list[dict], expected: set[tuple], out: Path) -> None:
    """Fail if an expected result row is missing; otherwise rebuild the summary tables."""
    result_frame = pd.DataFrame(rows).drop_duplicates(
        subset=["model", "setting", "web_id", "split_seed", "fold"], keep="last"
    )
    actual = {
        (str(row.model), str(row.setting), int(row.split_seed), int(row.fold), int(row.web_id))
        for row in result_frame.itertuples()
    }
    missing = expected - actual
    if missing:
        raise RuntimeError(f"incomplete vanilla B1 transfer run: {len(missing)} expected rows missing")
    if rows:
        save_results(result_frame, out)


def _load_or_fit(model_path: Path, fit: Callable[[], tuple[Any, Any]]) -> tuple[Any, Any]:
    """Load the fold's saved forest if it is this model and version; otherwise fit it and save it."""
    checkpoint = None
    if model_path.exists():
        try:
            checkpoint = joblib.load(model_path)
        except Exception:
            model_path.unlink(missing_ok=True)
    if (
        isinstance(checkpoint, dict)
        and checkpoint.get("version") == CHECKPOINT_VERSION
        and checkpoint.get("model_name") == MODEL
    ):
        return checkpoint["model"], checkpoint["params"]
    model, params = fit()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = model_path.with_suffix(".tmp.joblib")
    joblib.dump(
        {"version": CHECKPOINT_VERSION, "model_name": MODEL, "model": model, "params": params},
        temp_path,
    )
    os.replace(temp_path, model_path)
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

#!/usr/bin/env python3
"""Run the M0 query-conditioned GNN benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from src.evaluation import build_cases, evaluate_case, save_results  # noqa: E402
from src.models.m0.adapter import make_m0_scorer  # noqa: E402


MODEL_NAME = "M0_query_gnn"


def run_case(case, epochs: int, hidden_dim: int, num_layers: int, negative_ratio: int):
    scorer = make_m0_scorer(
        model_seed=30_000,
        epochs=epochs,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        negative_ratio=negative_ratio,
    )
    return evaluate_case(MODEL_NAME, case, scorer)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", nargs="+", choices=("same", "study", "eco"), default=["same"])
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--web-ids", type=int, nargs="+")
    selection.add_argument("--all-webs", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--negative-ratio", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.epochs < 1 or args.hidden_dim < 1 or args.num_layers < 1:
        raise ValueError("workers, epochs, hidden-dim, and num-layers must be positive")

    output_dir = (REPO_ROOT / args.out).resolve()
    if REPO_ROOT not in output_dir.parents:
        raise ValueError("--out must be inside the repository")
    output_dir.mkdir(parents=True, exist_ok=True)

    requested_ids = None if args.all_webs else args.web_ids
    cases = []
    for setting in args.settings:
        for seed in args.seeds:
            cases.extend(build_cases(setting, seed=seed, web_ids=requested_ids))

    metrics_path = output_dir / "metrics_per_run.csv"
    previous = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    completed = set()
    if not previous.empty:
        completed = {
            (row.setting, int(row.web_id), int(row.split_seed))
            for row in previous.itertuples()
            if row.model == MODEL_NAME and row.setting in args.settings
        }
    pending = [
        case for case in cases
        if (case.setting, case.web_id, case.seed) not in completed
    ]

    config = {
        "model": MODEL_NAME,
        "settings": args.settings,
        "split_source": "data/processed/splits.pkl",
        "visible_graph": "pool (80% of each web's real links)",
        "final_positives": "hidden (remaining 20%; evaluator-only)",
        "seeds": args.seeds,
        "requested_web_ids": requested_ids or "all",
        "workers": args.workers,
        "epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "negative_ratio": args.negative_ratio,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(
        f"M0 cases: {len(cases)} total, {len(pending)} pending, "
        f"{len(completed)} already complete"
    )

    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_case,
                case,
                args.epochs,
                args.hidden_dim,
                args.num_layers,
                args.negative_ratio,
            ): case
            for case in pending
        }
        for future in as_completed(futures):
            case = futures[future]
            try:
                row = future.result()
                pd.DataFrame([row]).to_csv(
                    metrics_path,
                    mode="a",
                    header=not metrics_path.exists(),
                    index=False,
                )
                print(
                    f"OK web={case.web_id} seed={case.seed} "
                    f"AP={row['ap']:.4f} relative_AP={row['relative_ap']:.2f}"
                )
            except Exception as error:
                failures.append(
                    {"web_id": case.web_id, "split_seed": case.seed, "error": repr(error)}
                )
                print(f"FAILED web={case.web_id} seed={case.seed}: {error}", file=sys.stderr)

    if failures:
        pd.DataFrame(failures).to_csv(output_dir / "failures.csv", index=False)

    if metrics_path.exists():
        results = pd.read_csv(metrics_path).drop_duplicates(
            subset=["model", "setting", "web_id", "split_seed"], keep="last"
        )
        save_results(results, output_dir)

    if failures:
        raise SystemExit(f"{len(failures)} M0 case(s) failed; see {output_dir / 'failures.csv'}")


if __name__ == "__main__":
    main()

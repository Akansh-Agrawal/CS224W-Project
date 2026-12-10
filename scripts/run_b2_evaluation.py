#!/usr/bin/env python3
"""Run the SEAL-style B2 baseline for project Setting 1."""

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

from src.baselines.b2.adapter import make_b2_scorer  # noqa: E402
from src.evaluation import build_cases, evaluate_case, save_results  # noqa: E402


MODEL_NAME = "B2_SEAL_directed"


def run_case(
    case, epochs: int, hops: tuple[int, ...], hidden_dims: tuple[int, ...], negative_ratio: int, batch_size: int
):
    scorer = make_b2_scorer(
        epochs=epochs,
        hops=hops,
        hidden_dims=hidden_dims,
        negative_ratio=negative_ratio,
        batch_size=batch_size,
    )
    return evaluate_case(MODEL_NAME, case, scorer)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--web-ids", type=int, nargs="+", help="Example: --web-ids 98")
    selection.add_argument("--all-webs", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hops", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--negative-ratio", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.epochs < 1:
        raise ValueError("workers and epochs must be positive")

    output_dir = (REPO_ROOT / args.out).resolve()
    if REPO_ROOT not in output_dir.parents:
        raise ValueError("--out must be inside the repository")
    output_dir.mkdir(parents=True, exist_ok=True)

    requested_ids = None if args.all_webs else args.web_ids
    cases = []
    for seed in args.seeds:
        cases.extend(build_cases("same", seed=seed, web_ids=requested_ids))

    metrics_path = output_dir / "metrics_per_run.csv"
    previous = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    complete = set()
    if not previous.empty:
        complete = {
            (int(row.web_id), int(row.split_seed))
            for row in previous.itertuples()
            if row.model == MODEL_NAME and row.setting == "same"
        }
    pending = [case for case in cases if (case.web_id, case.seed) not in complete]

    config = {
        "model": MODEL_NAME,
        "setting": "same",
        "split_source": "data/processed/splits.pkl",
        "visible_graph": "pool (80% of each web's real links)",
        "final_positives": "hidden (remaining 20%; evaluator-only)",
        "epochs": args.epochs,
        "hops": args.hops,
        "hidden_dims": args.hidden_dims,
        "negative_ratio": args.negative_ratio,
        "batch_size": args.batch_size,
        "seeds": args.seeds,
        "requested_web_ids": requested_ids or "all",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"B2 cases: {len(cases)} total, {len(pending)} pending, {len(complete)} already complete")

    failures = _run_pending(args, pending, metrics_path)
    _finish(failures, metrics_path, output_dir)


def _run_pending(args: argparse.Namespace, pending: list, metrics_path: Path) -> list[dict]:
    """Run the pending cases in worker processes and append each finished row at once; returns the failures."""
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_case,
                case,
                args.epochs,
                tuple(args.hops),
                tuple(args.hidden_dims),
                args.negative_ratio,
                args.batch_size,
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
                print(f"OK web={case.web_id} seed={case.seed} AP={row['ap']:.4f}")
            except Exception as error:
                failures.append({"web_id": case.web_id, "split_seed": case.seed, "error": repr(error)})
                print(f"FAILED web={case.web_id} seed={case.seed}: {error}", file=sys.stderr)
    return failures


def _finish(failures: list[dict], metrics_path: Path, output_dir: Path) -> None:
    """Write failures.csv, rebuild the summary tables, and stop with an error if any case failed."""
    if failures:
        pd.DataFrame(failures).to_csv(output_dir / "failures.csv", index=False)

    if metrics_path.exists():
        results = pd.read_csv(metrics_path).drop_duplicates(
            subset=["model", "setting", "web_id", "split_seed"], keep="last"
        )
        save_results(results, output_dir)

    if failures:
        raise SystemExit(f"{len(failures)} B2 case(s) failed; see {output_dir / 'failures.csv'}")


if __name__ == "__main__":
    main()

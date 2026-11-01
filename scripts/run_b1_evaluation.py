#!/usr/bin/env python3
"""Run the aligned B1 baseline for project Setting 1 (same-web completion)."""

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

from src.baselines.b1.adapter import make_b1_scorer  # noqa: E402
from src.evaluation import build_cases, evaluate_case, save_results  # noqa: E402


MODEL_NAME = "B1_full_RF"


def run_case(case):
    """Worker-safe single-web evaluation."""
    return evaluate_case(MODEL_NAME, case, make_b1_scorer())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--web-ids", type=int, nargs="+", help="Example: --web-ids 98")
    selection.add_argument("--all-webs", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    output_dir = (REPO_ROOT / args.out).resolve()
    if REPO_ROOT not in output_dir.parents:
        raise ValueError("--out must be inside the repository")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_cases = []
    requested_ids = None if args.all_webs else args.web_ids
    for split_seed in args.seeds:
        all_cases.extend(build_cases("same", seed=split_seed, web_ids=requested_ids))

    metrics_path = output_dir / "metrics_per_run.csv"
    previous = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    completed = set()
    if not previous.empty:
        completed = {
            (int(row.web_id), int(row.split_seed))
            for row in previous.itertuples()
            if row.model == MODEL_NAME and row.setting == "same"
        }

    pending = [
        case for case in all_cases
        if (case.web_id, case.seed) not in completed
    ]

    config = {
        "model": MODEL_NAME,
        "setting": "same",
        "split_source": "data/processed/splits.pkl",
        "visible_graph": "pool (80% of each web's real links)",
        "final_positives": "hidden (remaining 20%; evaluator-only)",
        "seeds": args.seeds,
        "requested_web_ids": requested_ids or "all",
        "workers": args.workers,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))

    print(f"B1 cases: {len(all_cases)} total, {len(pending)} pending, {len(completed)} already complete")
    failures = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_case, case): case for case in pending}
        for future in as_completed(futures):
            case = futures[future]
            try:
                row = future.result()
                # The parent process is the only writer. Persist each completed
                # web/seed row so an interrupted long benchmark can resume.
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

    combined = pd.read_csv(metrics_path) if metrics_path.exists() else previous
    if not combined.empty:
        combined = combined.drop_duplicates(
            subset=["model", "setting", "web_id", "split_seed"], keep="last"
        )
        save_results(combined, output_dir)

    if failures:
        raise SystemExit(f"{len(failures)} B1 case(s) failed; see {output_dir / 'failures.csv'}")


if __name__ == "__main__":
    main()

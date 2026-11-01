#!/usr/bin/env python3
"""Run the B1 baseline on one fold or all five folds of one food web."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baselines.b1.run import run_b1_fold  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", required=True, help="For example: 'Safford Lake_98'.")
    fold_group = parser.add_mutually_exclusive_group(required=True)
    fold_group.add_argument("--fold", type=int, choices=range(5))
    fold_group.add_argument("--all-folds", action="store_true")
    parser.add_argument("--seed", type=int, default=55)
    parser.add_argument("--output", type=Path, default=Path("results/b1/smoke"))
    parser.add_argument("--details", action="store_true", help="Print the upstream diagnostic output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    folds = range(5) if args.all_folds else [args.fold]
    results = [
        run_b1_fold(
            args.web,
            fold,
            seed=args.seed,
            output_dir=args.output,
            details=args.details,
        )
        for fold in folds
    ]

    output_dir = REPO_ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "b1_summary.csv"
    with summary_path.open("w", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(json.dumps(results, indent=2))
    print(f"Saved summary: {summary_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

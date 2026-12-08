#!/usr/bin/env python3
"""Run the per-web M0 benchmark (M0 trained only on each test web's visible links).

This is the team's original reading of M0 and is reported as an extra row. The
zero-shot M0 of the hypotheses is ``M1_zero_shot`` from ``run_m1_evaluation.py``.
Per-web training uses no other web, so Settings 2 and 3 equal Setting 1; only
Setting 1 and the Setting 4 visible levels are run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from src.evaluation import build_cases, evaluate_case, save_results  # noqa: E402
from src.models.m0.adapter import make_m0_scorer  # noqa: E402

MODEL_NAME = "M0_per_web"


def model_name_for(architecture: str) -> str:
    """Return the stable result-table name for an M0 encoder variant."""
    return "M0_GAT_per_web" if architecture == "gat" else MODEL_NAME


def run_case(case, steps: int, hidden_dim: int, num_layers: int, architecture: str):
    torch.set_num_threads(1)
    scorer = make_m0_scorer(
        model_seed=30_000,
        steps=steps,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        architecture=architecture,
    )
    row = evaluate_case(model_name_for(architecture), case, scorer)
    if case.visible_level != "pool":
        row["setting"] = f"few_{case.visible_level}"
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visible-levels", nargs="*", choices=("f05", "f20", "f50"), default=[])
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--web-ids", type=int, nargs="+")
    selection.add_argument("--all-webs", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--architecture", choices=("mean", "gat"), default="mean")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.steps < 1 or args.hidden_dim < 1 or args.num_layers < 1:
        raise ValueError("workers, steps, hidden-dim, and num-layers must be positive")

    output_dir = (REPO_ROOT / args.out).resolve()
    if REPO_ROOT not in output_dir.parents:
        raise ValueError("--out must be inside the repository")
    output_dir.mkdir(parents=True, exist_ok=True)

    requested_ids = None if args.all_webs else args.web_ids
    model_name = model_name_for(args.architecture)
    cases = []
    for level in [None, *args.visible_levels]:
        for seed in args.seeds:
            cases.extend(build_cases("same", seed=seed, web_ids=requested_ids, visible_level=level))

    metrics_path = output_dir / "metrics_per_run.csv"
    previous = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    completed = set()
    if not previous.empty:
        completed = {
            (row.setting, int(row.web_id), int(row.split_seed))
            for row in previous.itertuples()
            if row.model == model_name
        }

    def row_setting(case) -> str:
        return case.setting if case.visible_level == "pool" else f"few_{case.visible_level}"

    pending = [
        case for case in cases
        if (row_setting(case), case.web_id, case.seed) not in completed
    ]

    config = {
        "model": model_name,
        "architecture": args.architecture,
        "settings": ["same"] + [f"few_{level}" for level in args.visible_levels],
        "split_source": "data/processed/splits.pkl",
        "visible_graph": "pool (80% of each web's real links)",
        "final_positives": "hidden (remaining 20%; evaluator-only)",
        "seeds": args.seeds,
        "requested_web_ids": requested_ids or "all",
        "workers": args.workers,
        "training": "per web: masked-link steps on 90% of visible links, early stopping on the other 10%",
        "steps": args.steps,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(
        f"M0 cases: {len(cases)} total, {len(pending)} pending, "
        f"{len(completed)} already complete"
    )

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
                args.steps,
                args.hidden_dim,
                args.num_layers,
                args.architecture,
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
        raise SystemExit(f"{len(failures)} M0 case(s) failed; see {output_dir / 'failures.csv'}")


if __name__ == "__main__":
    main()

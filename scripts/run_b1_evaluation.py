#!/usr/bin/env python3
"""Run the aligned B1 baseline for project Setting 1 (same-web completion).

``--visible-level f05`` (or f20, f50) refits B1 on the Setting 4 view of each web
instead (that share of all its links visible; the hidden 20% and the candidates
are the same) and writes rows with setting ``few_f05``. Runs with fewer than 7
visible links (too few for B1's 5-fold tuning) are skipped.
"""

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


def run_case(case, setting: str = "same"):
    """Worker-safe single-web evaluation (None when B1 cannot be fitted)."""
    if len(case.visible) < 7:
        return None
    row = evaluate_case(MODEL_NAME, case, make_b1_scorer())
    if setting != "same":
        row.update(setting=setting, visible_level=case.visible_level)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--web-ids", type=int, nargs="+", help="Example: --web-ids 98")
    selection.add_argument("--all-webs", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--visible-level", choices=("f05", "f20", "f50"), help="Setting 4 view (default: the 80%% pool)"
    )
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

    setting = f"few_{args.visible_level}" if args.visible_level else "same"
    all_cases = []
    requested_ids = None if args.all_webs else args.web_ids
    for split_seed in args.seeds:
        all_cases.extend(build_cases("same", seed=split_seed, web_ids=requested_ids, visible_level=args.visible_level))

    metrics_path = output_dir / "metrics_per_run.csv"
    previous = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    completed = set()
    if not previous.empty:
        completed = {
            (int(row.web_id), int(row.split_seed))
            for row in previous.itertuples()
            if row.model == MODEL_NAME and row.setting == setting
        }

    pending = [
        case for case in all_cases
        if (case.web_id, case.seed) not in completed
    ]
    pending.sort(key=lambda case: -case.num_nodes)  # largest webs first, so the workers finish together

    config_path = output_dir / "config.json"
    previous_settings = json.loads(config_path.read_text()).get("settings", []) if config_path.exists() else []
    config = {
        "model": MODEL_NAME,
        "settings": sorted(set(previous_settings) | {setting}),  # one folder may hold several visible levels
        "split_source": "data/processed/splits.pkl",
        "visible_graph": (
            "the given share of all links (few_*)" if args.visible_level else "pool (80% of each web's real links)"
        ),
        "final_positives": "hidden (remaining 20%; evaluator-only)",
        "seeds": args.seeds,
        "requested_web_ids": requested_ids or "all",
        "workers": args.workers,
    }
    config_path.write_text(json.dumps(config, indent=2))

    print(f"B1 cases: {len(all_cases)} total, {len(pending)} pending, {len(completed)} already complete")
    failures = _run_pending(args, pending, setting, metrics_path)
    _finish(failures, metrics_path, output_dir, previous)


def _run_pending(args: argparse.Namespace, pending: list, setting: str, metrics_path: Path) -> list[dict]:
    """Run the pending cases in worker processes and append each finished row at once; returns the failures."""
    failures = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_case, case, setting): case for case in pending}
        for future in as_completed(futures):
            case = futures[future]
            try:
                row = future.result()
                if row is None:
                    print(f"SKIP web={case.web_id} seed={case.seed}: fewer than 7 visible links")
                    continue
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
    return failures


def _finish(failures: list[dict], metrics_path: Path, output_dir: Path, previous: pd.DataFrame) -> None:
    """Write failures.csv, rebuild the summary tables, and stop with an error if any case failed."""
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

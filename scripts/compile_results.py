#!/usr/bin/env python3
"""Build compact and run-level CSVs from saved experiment results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

INTEGER_COLUMNS = (
    "fold",
    "split_seed",
    "web_id",
    "num_nodes",
    "num_visible_links",
    "num_hidden_links",
    "num_candidates",
    "n_runs",
    "n_webs",
    "n_studies",
    "k",
    "train_steps",
    "n_seeds",
    "eval_set_size",
    "rows",
    "matched",
)
DECIMAL_COLUMNS = {
    "ap": 4,
    "base_ap": 4,
    "relative_ap": 2,
    "roc_auc": 4,
    "ap_std": 4,
    "base_ap_std": 4,
    "relative_ap_std": 2,
    "roc_auc_std": 4,
    "web_ap": 4,
    "study_ap": 4,
    "web_ap_vs_pt": 4,
    "study_ap_vs_pt": 4,
    "max_abs_ap_diff": 4,
    "max_abs_auc_diff": 4,
}


def format_for_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Format metric precision and integer identifiers for readable CSVs."""
    formatted = frame.copy()
    for column in INTEGER_COLUMNS:
        if column in formatted:
            values = pd.to_numeric(formatted[column], errors="coerce")
            formatted[column] = values.map(lambda value: "" if pd.isna(value) else str(int(value)))
    for column, decimals in DECIMAL_COLUMNS.items():
        if column in formatted:
            values = pd.to_numeric(formatted[column], errors="coerce")
            formatted[column] = values.map(
                lambda value: "" if pd.isna(value) else f"{value:.{decimals}f}"
            )
    return formatted


def classify_scope(experiment: str, table_name: str) -> str:
    normalized = experiment.lower()
    if "pilot" in normalized:
        return "pilot"
    if "smoke" in normalized:
        return "smoke"
    if normalized == "m0/transfer_v1":
        return "partial"
    if normalized.startswith("setting4/m0"):
        return "partial"
    if normalized.startswith("gat_ablation/m0"):
        return "partial"
    if normalized.startswith("gat_ablation/") and "/same_v1" in normalized:
        return "partial"
    if table_name == "metrics.csv":
        return "pilot"
    return "unclassified"


def gather_sources(results_dir: Path) -> list[Path]:
    consolidated = sorted(results_dir.rglob("consolidated_metrics.csv"))
    consolidated_dirs = {path.parent for path in consolidated}

    # Consolidated tables contain all four levels. Use standalone run tables
    # only where a consolidated table was never produced.
    standalone = [
        path
        for path in results_dir.rglob("metrics_per_run.csv")
        if path.parent not in consolidated_dirs
    ]
    extra = [
        path
        for path in results_dir.rglob("metrics.csv")
        if path.parent not in consolidated_dirs
    ]
    return sorted(consolidated + standalone + extra)


def compile_auxiliary(
    results_dir: Path,
    pattern: str,
    output_path: Path,
    result_level: str,
) -> int:
    """Compile a same-schema side table while retaining source provenance."""
    sources = sorted(results_dir.rglob(pattern))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)
    total_rows = 0
    for index, path in enumerate(sources):
        frame = pd.read_csv(path, low_memory=False)
        experiment = path.parent.relative_to(results_dir).as_posix()
        frame.insert(0, "source_experiment", experiment)
        frame.insert(1, "run_scope", classify_scope(experiment, path.name))
        frame.insert(2, "source_file", path.relative_to(results_dir.parent).as_posix())
        frame.insert(3, "source_table", path.name)
        if "result_level" not in frame.columns:
            frame.insert(4, "result_level", result_level)
        frame = format_for_csv(frame)
        frame.to_csv(
            output_path,
            index=False,
            mode="a" if index else "w",
            header=not index,
        )
        total_rows += len(frame)
    return total_rows


def compile_results(
    results_dir: Path,
    summary_path: Path,
    detail_path: Path,
    aggregate_path: Path,
) -> tuple[int, int, int, int]:
    sources = gather_sources(results_dir)
    if not sources:
        raise FileNotFoundError(f"No experiment CSVs found under {results_dir}")

    # Discover the union of columns first, then stream one source at a time.
    columns = {"source_experiment", "source_file", "source_table", "run_scope"}
    for path in sources:
        columns.update(pd.read_csv(path, nrows=0).columns)
    columns.add("result_level")

    preferred = [
        "source_experiment",
        "run_scope",
        "source_file",
        "source_table",
        "result_level",
        "model",
        "setting",
        "fold",
        "split_seed",
        "visible_level",
        "web_id",
        "web_name",
        "study",
        "ecosystem",
        "num_nodes",
        "num_visible_links",
        "num_hidden_links",
        "num_candidates",
        "ap",
        "base_ap",
        "relative_ap",
        "roc_auc",
        "ap_std",
        "base_ap_std",
        "relative_ap_std",
        "roc_auc_std",
        "n_runs",
        "n_webs",
        "n_studies",
    ]
    ordered = [column for column in preferred if column in columns]
    ordered.extend(sorted(columns - set(ordered)))

    for path in (summary_path, detail_path, aggregate_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)

    summary_rows = detail_rows = aggregate_rows = 0
    summary_started = detail_started = aggregate_started = False
    for path in sources:
        frame = pd.read_csv(path, low_memory=False)
        relative_experiment = path.parent.relative_to(results_dir).as_posix()
        frame.insert(0, "source_experiment", relative_experiment)
        frame.insert(1, "run_scope", classify_scope(relative_experiment, path.name))
        frame.insert(2, "source_file", path.relative_to(results_dir.parent).as_posix())
        frame.insert(3, "source_table", path.name)
        if "result_level" not in frame.columns:
            frame["result_level"] = "run"

        for column in ordered:
            if column not in frame.columns:
                frame[column] = pd.NA

        # Keep identifiers as integer values while leaving summary-level blanks empty.
        for column in (
            "fold",
            "split_seed",
            "web_id",
            "num_nodes",
            "num_visible_links",
            "num_hidden_links",
            "num_candidates",
            "n_runs",
            "n_webs",
            "n_studies",
        ):
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")

        # Metrics computed as exact proportions can exceed 1 by a few ULPs.
        for column in ("ap", "base_ap", "roc_auc"):
            if column in frame.columns:
                values = pd.to_numeric(frame[column], errors="coerce")
                frame.loc[values.between(1.0, 1.0 + 1e-12), column] = 1.0
                frame.loc[values.between(-1e-12, 0.0), column] = 0.0

        frame = frame[ordered]
        frame = format_for_csv(frame)
        if path.name == "consolidated_metrics.csv":
            summary = frame[frame.result_level.eq("overall")]
            detail = frame[frame.result_level.eq("run")]
            aggregates = frame[frame.result_level.isin({"web", "study"})]
        else:
            # Standalone tables are run-level data; preserve them in detail.
            summary = aggregates = frame.iloc[0:0]
            detail = frame

        if not summary.empty:
            summary.to_csv(
                summary_path,
                index=False,
                mode="a" if summary_started else "w",
                header=not summary_started,
            )
            summary_started = True
            summary_rows += len(summary)
        if not aggregates.empty:
            aggregates.to_csv(
                aggregate_path,
                index=False,
                mode="a" if aggregate_started else "w",
                header=not aggregate_started,
            )
            aggregate_started = True
            aggregate_rows += len(aggregates)
        if not detail.empty:
            detail.to_csv(
                detail_path,
                index=False,
                mode="a" if detail_started else "w",
                header=not detail_started,
            )
            detail_started = True
            detail_rows += len(detail)
    return summary_rows, detail_rows, aggregate_rows, len(sources)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/compiled_results.csv"))
    parser.add_argument(
        "--detail-out",
        type=Path,
        default=Path("results/compiled_run_results.csv"),
        help="optional run-level table; excludes derived web/study/overall rows",
    )
    parser.add_argument(
        "--aggregate-out",
        type=Path,
        default=Path("results/compiled_aggregate_results.csv"),
        help="per-web and per-study summary rows",
    )
    parser.add_argument(
        "--group-fewshot-out",
        type=Path,
        default=Path("results/compiled_group_fewshot.csv"),
    )
    parser.add_argument(
        "--reproduction-out",
        type=Path,
        default=Path("results/compiled_reproduction_checks.csv"),
    )
    parser.add_argument(
        "--failure-out",
        type=Path,
        default=Path("results/compiled_failures.csv"),
    )
    args = parser.parse_args()

    summary_rows, detail_rows, aggregate_rows, source_count = compile_results(
        args.results_dir, args.out, args.detail_out, args.aggregate_out
    )
    print(
        f"Wrote {summary_rows:,} summary rows to {args.out}; "
        f"{aggregate_rows:,} web/study rows to {args.aggregate_out}; "
        f"{detail_rows:,} run-level rows to {args.detail_out}; "
        f"read {source_count} source tables"
    )
    group_rows = compile_auxiliary(
        args.results_dir, "summary_v1.csv", args.group_fewshot_out, "group_fewshot_summary"
    )
    reproduction_rows = compile_auxiliary(
        args.results_dir,
        "reproduction_check_v1.csv",
        args.reproduction_out,
        "reproduction_check",
    )
    failure_rows = compile_auxiliary(
        args.results_dir, "failures.csv", args.failure_out, "failure"
    )
    print(
        f"Wrote {group_rows:,} group few-shot rows, {reproduction_rows:,} "
        f"reproduction checks, and {failure_rows:,} failure records"
    )


if __name__ == "__main__":
    main()

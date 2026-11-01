"""Small, reproducible wrapper around the vendored B1 baseline.

The upstream code expects a process-relative results directory and uses the
original Zenodo edge-list format.  This module centralizes those assumptions
without modifying the baseline algorithm.
"""

from __future__ import annotations

import os
import pickle
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .upstream import OLP


REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = (
    REPO_ROOT
    / "data/raw_zenodo/lucyvk-food_web_link_prediction-cc2c5e7"
    / "Real_Networks/Input_Data_Disaggregated_Lifestage"
)


@contextmanager
def _repository_working_directory() -> Iterator[None]:
    """Run upstream code from the repository root, then restore the caller's CWD."""
    original_directory = Path.cwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(original_directory)


def _relative_results_directory(output_dir: str | Path) -> tuple[Path, str]:
    """Return an existing output directory and its repo-relative POSIX path."""
    output_path = Path(output_dir)
    if output_path.is_absolute():
        try:
            output_path = output_path.relative_to(REPO_ROOT)
        except ValueError as error:
            raise ValueError("B1 output_dir must be inside this repository.") from error

    if ".." in output_path.parts:
        raise ValueError("B1 output_dir must not leave this repository.")

    absolute_output_path = REPO_ROOT / output_path
    absolute_output_path.mkdir(parents=True, exist_ok=True)
    return absolute_output_path, output_path.as_posix()


def _web_paths(web: str) -> tuple[str, Path, Path]:
    """Resolve a Zenodo web folder such as ``Safford Lake_98``."""
    web_name, separator, web_id = web.rpartition("_")
    if not separator or not web_name or not web_id.isdigit():
        raise ValueError("web must have the form '<web name>_<numeric id>'.")

    web_directory = DATA_ROOT / web
    edge_path = web_directory / f"{web_id}_edge_list.txt"
    node_path = web_directory / f"{web_id}_node_attr_list.txt"
    if not edge_path.is_file() or not node_path.is_file():
        raise FileNotFoundError(f"Could not find B1 input files for {web!r}.")
    return web_name, edge_path, node_path


def _attribute_types(web_name: str) -> list[int]:
    """Load the upstream binary/numeric trait schema for one food web."""
    metadata_path = DATA_ROOT / "fw_attr_types.pickle"
    with metadata_path.open("rb") as metadata_file:
        attribute_types = pickle.load(metadata_file)
    try:
        return attribute_types[web_name]
    except KeyError as error:
        raise KeyError(f"No B1 attribute schema found for {web_name!r}.") from error


def run_b1_fold(
    web: str,
    fold: int,
    *,
    seed: int = 55,
    output_dir: str | Path = "results/b1/smoke",
    details: bool = False,
) -> dict[str, float | int | str]:
    """Run the full B1 model on one of the five evaluation folds.

    B1 is the upstream full model: structural predictors plus species-trait
    predictors.  It returns AP (called ``pr_auc`` upstream), ROC-AUC, and the
    prevalence AP baseline for the held-out candidate pairs.
    """
    if fold not in range(5):
        raise ValueError("fold must be an integer from 0 through 4.")

    web_name, edge_path, node_path = _web_paths(web)
    _, relative_output_dir = _relative_results_directory(output_dir)
    web_id = web.rsplit("_", maxsplit=1)[1]

    with _repository_working_directory():
        roc_auc, pr_auc, baseline_ap = OLP.topol_stacking_attr_food_web(
            str(edge_path),
            str(node_path),
            out_name=f"{web_id}_full_{fold}",
            include_topo=True,
            include_attr=True,
            details=details,
            attr_types=_attribute_types(web_name),
            extra_links=False,
            res_folder=relative_output_dir,
            seed=seed,
            lp_fold=fold,
            feature_importance=0,
            K=3,
            metric="PR-AUC",
        )

    return {
        "web": web,
        "fold": fold,
        "seed": seed,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "baseline_ap": float(baseline_ap),
    }

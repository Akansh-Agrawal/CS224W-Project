#!/usr/bin/env python3
"""Run one controlled M1/M2 ablation through the standard transfer protocol.

Examples:

    python scripts/run_model_ablation_evaluation.py --variant m1_no_traits \
        --settings study eco --workers 4
    python scripts/run_model_ablation_evaluation.py --variant m2_visible_trophic \
        --settings study eco --workers 4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.common.runner import configure_threads, main  # noqa: E402

VARIANTS = (
    "m1_no_traits",
    "m1_mass_only",
    "m1_functional_traits_only",
    "m1_no_pair_features",
    "m1_no_similarity_features",
    "m1_no_degree_reverse_features",
    "m2_visible_trophic",
)


def _parse_variant() -> tuple[str, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    selected, remaining = parser.parse_known_args()
    if "--out" not in remaining:
        remaining.extend(["--out", f"results/ablations/{selected.variant}"])
    # The shared runner uses its tag in checkpoint and lock paths.  A distinct
    # default prevents one ablation's completed locks from hiding another.
    if "--tag" not in remaining:
        remaining.extend(["--tag", selected.variant])
    return selected.variant, remaining


if __name__ == "__main__":
    variant, remaining = _parse_variant()
    os.environ["CS224W_ABLATION_VARIANT"] = variant
    sys.argv = [sys.argv[0], *remaining]
    configure_threads()
    main("ablation", __doc__)

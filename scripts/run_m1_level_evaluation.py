#!/usr/bin/env python3
"""Run M1 pretrained at one Setting 4 level and score it at that level only.

Each pretraining step shows a training web 5, 20, or 50% of its links, the share a
test web has at that level; adaptation is M1's. Rows are ``M1_train_f05_zero_shot``
and ``M1_train_f05_adapted`` (settings ``web_few_f05``, ``few_f05``, ``eco_few_f05``).

Example::

    python scripts/run_m1_level_evaluation.py --level f05 --settings web study eco \\
        --out results/setting4/m1_train_f05
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.common.runner import configure_threads, main  # noqa: E402
from src.models.m1.training import LEVEL_SHARES  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--level", choices=sorted(LEVEL_SHARES), required=True)
    known, sys.argv[1:] = parser.parse_known_args()
    configure_threads()
    main(f"m1_train_{known.level}", __doc__)

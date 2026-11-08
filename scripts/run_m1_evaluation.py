#!/usr/bin/env python3
"""Run fold-safe zero-shot (M0) and adapted (M1) M1 transfer evaluations.

Example (Settings 1-3, plus Setting 4 from the Setting 2 checkpoints)::

    python scripts/run_m1_evaluation.py --settings study eco same \\
        --visible-levels f00 f05 f20 f50 --save-scores --out results/m1
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.common.runner import configure_threads, main  # noqa: E402

MODEL_KEY = "m1"


if __name__ == "__main__":
    configure_threads()
    main(MODEL_KEY, __doc__)

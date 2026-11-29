#!/usr/bin/env python3
"""Run M6 taxon-hub R-GCN transfer evaluations across food-web settings."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.common.runner import configure_threads, main  # noqa: E402

MODEL_KEY = "m6"


if __name__ == "__main__":
    configure_threads()
    main(MODEL_KEY, __doc__)

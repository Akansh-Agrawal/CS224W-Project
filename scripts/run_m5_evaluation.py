#!/usr/bin/env python3
"""Run M5: cached B1 logits plus a fold-pretrained graph residual.

M5 deliberately excludes ``same``: in that setting its fixed training targets
would be the same hidden links that are being evaluated.  Use held-out-web,
study, or ecosystem settings instead.

The first run stores one B1 score matrix per (web, split seed, visible graph)
under ``results/scores/b1/m5_inputs``. Later folds and interrupted runs reuse
those matrices rather than refitting B1.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.common.runner import configure_threads, main  # noqa: E402

MODEL_KEY = "m5"


if __name__ == "__main__":
    configure_threads()
    main(MODEL_KEY, __doc__)

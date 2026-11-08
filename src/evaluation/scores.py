"""Saved candidate scores: one ``.npy`` of logits per (model, setting, web, split seed).

Scores are aligned with ``EvaluationCase.candidate_pairs`` so that later steps
(the M5 stack residual, the fusions, the per-link analyses) can reuse them
without refitting. They live under ``results/scores`` and are not tracked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .protocol import REPO_ROOT

SCORES_ROOT = REPO_ROOT / "results" / "scores"


def score_path(model_key: str, tag: str, setting: str, model: str, web_id: int, seed: int) -> Path:
    """Saved candidate logits of one run, aligned with ``case.candidate_pairs``."""
    return SCORES_ROOT / model_key / tag / setting / model / f"web{web_id}_seed{seed}.npy"


def save_scores(path: Path, probabilities: np.ndarray) -> None:
    """Store probabilities as float32 logits (clipped away from 0 and 1)."""
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.log(clipped / (1 - clipped)).astype(np.float32))

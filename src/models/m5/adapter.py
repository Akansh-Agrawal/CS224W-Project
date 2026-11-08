"""Shared-evaluator adapter for the non-adapting M5 residual model."""

from __future__ import annotations

from typing import Callable

import numpy as np
from torch import nn

from src.models.common.adapter import make_transfer_scorer
from .training import SPEC


def make_m5_scorer(pretrained_model: nn.Module, *, model_seed: int = SPEC.model_seed + 1) -> Callable[[dict], np.ndarray]:
    """Score a web with B1 refit on its visible links plus the frozen residual."""
    return make_transfer_scorer(SPEC, pretrained_model, None, adapt=False, model_seed=model_seed)

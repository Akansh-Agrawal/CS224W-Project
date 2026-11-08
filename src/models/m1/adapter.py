"""Shared-evaluator adapter for zero-shot (M0) and adapted (M1) M1."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from torch import nn

from src.models.common.adapter import make_transfer_scorer
from .training import SPEC


def make_m1_scorer(
    pretrained_model: nn.Module, *, adapt: bool, model_seed: int = SPEC.model_seed + 1
) -> Callable[[dict[str, Any]], np.ndarray]:
    """Create an M1 scorer from a fold-specific pretrained model."""
    return make_transfer_scorer(SPEC, pretrained_model, None, adapt=adapt, model_seed=model_seed)

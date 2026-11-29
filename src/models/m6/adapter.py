"""Shared-evaluator adapter for M6 zero-shot and adapted scorers."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from torch import nn

from src.models.common.adapter import make_transfer_scorer
from .data import TaxonContext
from .training import SPEC


def make_m6_scorer(
    pretrained_model: nn.Module, context: TaxonContext, *, adapt: bool, model_seed: int = SPEC.model_seed + 1
) -> Callable[[dict[str, Any]], np.ndarray]:
    return make_transfer_scorer(SPEC, pretrained_model, context, adapt=adapt, model_seed=model_seed)

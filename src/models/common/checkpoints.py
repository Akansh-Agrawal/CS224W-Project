"""Load fold checkpoints that were saved before the switch to PyG layers.

The first runs used hand-written dense layers. The PyG layers compute the same
functions, but their weights have new names (``in_linear`` is now the ``lin_l``
of a ``SAGEConv``, for example). ``upgrade_legacy_state_dict`` renames the old
weights, so those checkpoints still load. Zero-shot scores then match the old
ones to about 1e-6; adapted rows can differ by up to about 1e-3 AP, because the
adaptation steps amplify float32 rounding.
"""

from __future__ import annotations

import re

import torch
from torch import nn

# Old weight name -> new weight name. Only the names change; the values are the same.
_RENAMES = [
    # directed mean layers of M0/M1/M5 and the ablations
    (r"(.*)\.in_linear\.weight$", r"\1.messages.prey_to_consumer.lin_l.weight"),
    (r"(.*)\.out_linear\.weight$", r"\1.messages.consumer_to_prey.lin_l.weight"),
    # the two mean layers inside M2's trophic layer
    (r"(.*)\.in_linear\.(\d+)\.weight$", r"\1.message_layers.\2.prey_to_consumer.lin_l.weight"),
    (r"(.*)\.out_linear\.(\d+)\.weight$", r"\1.message_layers.\2.consumer_to_prey.lin_l.weight"),
    # M6 food-link messages (mean version)
    (r"(.*)\.prey_to_species\.weight$", r"\1.food_messages.prey_to_consumer.lin_l.weight"),
    (r"(.*)\.consumer_to_species\.weight$", r"\1.food_messages.consumer_to_prey.lin_l.weight"),
    # attention layers, now a PyG GATConv
    (r"(.*)\.projection\.weight$", r"\1.convolution.lin.weight"),
    (r"(.*)\.att_source$", r"\1.convolution.att_src"),
    (r"(.*)\.att_target$", r"\1.convolution.att_dst"),
]


def upgrade_legacy_state_dict(state_dict: dict[str, torch.Tensor], model: nn.Module) -> dict[str, torch.Tensor]:
    """Rename pre-PyG weights to the names ``model`` uses now; current checkpoints pass through unchanged."""
    expected = model.state_dict()
    upgraded = {}
    for key, value in state_dict.items():
        if key not in expected:
            for pattern, replacement in _RENAMES:
                new_key = re.sub(pattern, replacement, key)
                if new_key != key and new_key in expected:
                    # GATConv keeps its attention vectors as (1, heads, channels) instead of (heads, channels).
                    key, value = new_key, value.reshape(expected[new_key].shape)
                    break
        upgraded[key] = value
    return upgraded

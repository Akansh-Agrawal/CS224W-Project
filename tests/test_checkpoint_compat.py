"""Checkpoints saved with the pre-PyG weight names still load (src/models/common/checkpoints.py)."""

from __future__ import annotations

import re
import unittest

import torch

from src.models.common.checkpoints import upgrade_legacy_state_dict
from src.models.common.runner import load_spec
from src.models.m6.model import TaxonHubLayer

# Current name -> the name the dense layers used before PyG (the reverse of checkpoints._RENAMES).
LEGACY_NAMES = [
    (r"\.message_layers\.(\d+)\.prey_to_consumer\.lin_l\.weight$", r".in_linear.\1.weight"),
    (r"\.message_layers\.(\d+)\.consumer_to_prey\.lin_l\.weight$", r".out_linear.\1.weight"),
    (r"\.food_messages\.prey_to_consumer\.lin_l\.weight$", ".prey_to_species.weight"),
    (r"\.food_messages\.consumer_to_prey\.lin_l\.weight$", ".consumer_to_species.weight"),
    (r"\.messages\.prey_to_consumer\.lin_l\.weight$", ".in_linear.weight"),
    (r"\.messages\.consumer_to_prey\.lin_l\.weight$", ".out_linear.weight"),
    (r"\.convolution\.lin\.weight$", ".projection.weight"),
    (r"\.convolution\.att_src$", ".att_source"),
    (r"\.convolution\.att_dst$", ".att_target"),
]


def legacy_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The same weights under the old names, as an old checkpoint stores them."""
    old = {}
    for key, value in state.items():
        for pattern, replacement in LEGACY_NAMES:
            old_key = re.sub(pattern, replacement, key)
            if old_key != key:
                key, value = old_key, value.squeeze(0) if "att_" in old_key else value
                break
        old[key] = value
    return old


class LegacyCheckpointTests(unittest.TestCase):
    def assert_loads_old_names(self, make_model) -> None:
        torch.manual_seed(0)
        trained = make_model()
        torch.manual_seed(1)
        fresh = make_model()
        old = legacy_state_dict(trained.state_dict())
        self.assertNotEqual(set(old), set(trained.state_dict()))  # the test really uses the old names
        fresh.load_state_dict(upgrade_legacy_state_dict(old, fresh))  # strict: every name must match
        for key, value in trained.state_dict().items():
            self.assertTrue(torch.equal(value, fresh.state_dict()[key]), key)

    def test_mean_and_attention_models(self) -> None:
        for model_key in ("m1", "m2", "m1_gat", "m2_gat"):
            with self.subTest(model=model_key):
                spec = load_spec(model_key)
                self.assert_loads_old_names(lambda: spec.make_model(None))

    def test_m6_layers(self) -> None:
        for attention in (False, True):
            with self.subTest(attention=attention):
                self.assert_loads_old_names(
                    lambda: torch.nn.ModuleList([TaxonHubLayer(8, 0.1, attention=attention, heads=2)])
                )

    def test_current_names_pass_through(self) -> None:
        model = load_spec("m1").make_model(None)
        state = model.state_dict()
        self.assertEqual(list(upgrade_legacy_state_dict(state, model)), list(state))


if __name__ == "__main__":
    unittest.main()

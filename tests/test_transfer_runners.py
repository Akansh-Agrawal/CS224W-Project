"""Fast checks for the transfer-model runners and specs."""

from __future__ import annotations

import importlib
import unittest

from src.models.common.runner import load_spec, result_group, variant_name

KEYS = (
    ("m1", "M1"),
    ("m2", "M2"),
)


class TransferRunnerTests(unittest.TestCase):
    def test_runner_scripts_point_at_their_specs(self) -> None:
        for key, name in KEYS:
            script = importlib.import_module(f"scripts.run_{key}_evaluation")
            self.assertEqual(script.MODEL_KEY, key)
            self.assertEqual(load_spec(key).name, name)

    def test_setting_1_rows_are_named_pretrained(self) -> None:
        self.assertEqual(variant_name("M1", "same", "zero_shot"), "M1_pretrained")
        self.assertEqual(variant_name("M1", "same", "adapted"), "M1_pretrained_adapted")
        self.assertEqual(variant_name("M1", "study", "zero_shot"), "M1_zero_shot")

    def test_model_seeds_are_distinct_and_non_zero(self) -> None:
        seeds = [load_spec(key).model_seed for key, _ in KEYS]
        self.assertEqual(len(set(seeds)), len(KEYS))
        self.assertNotIn(0, seeds)

    def test_few_link_rows_share_one_result_folder(self) -> None:
        self.assertEqual(result_group("few_f05"), "few")
        self.assertEqual(result_group("study"), "study")


if __name__ == "__main__":
    unittest.main()

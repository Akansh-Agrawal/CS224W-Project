"""Fast checks for the transfer-model runners and specs."""

from __future__ import annotations

import importlib
import unittest
import unittest.mock

from src.models.common.results_io import result_group
from src.models.common.runner import _missing_result_keys, load_spec, variant_name

KEYS = (
    ("m1", "M1"),
    ("m2", "M2"),
    ("m5", "M5"),
    ("m6", "M6"),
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

    def test_missing_result_keys_only_returns_absent_rows(self) -> None:
        spec = load_spec("m5")
        expected = ("M5_zero_shot", "web", 12, 0, 3)
        with unittest.mock.patch("src.models.common.runner.build_cases") as build_cases:
            build_cases.return_value = [unittest.mock.Mock(web_id=12)]
            self.assertEqual(
                _missing_result_keys(spec, "web", 0, 3, [], None, set()), {expected}
            )
            self.assertEqual(
                _missing_result_keys(spec, "web", 0, 3, [], None, {expected}), set()
            )

    def test_level_models_expect_only_their_level_rows(self) -> None:
        spec = load_spec("m1_train_f05")
        with unittest.mock.patch("src.models.common.runner.build_cases") as build_cases:
            build_cases.return_value = [unittest.mock.Mock(web_id=12)]
            missing = _missing_result_keys(spec, "study", 0, 3, ["f20"], None, set())
        self.assertEqual({key[1] for key in missing}, {"few_f05"})


if __name__ == "__main__":
    unittest.main()

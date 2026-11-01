"""Fast checks for the B1 benchmark runner's public behavior."""

from __future__ import annotations

import unittest

from scripts.run_b1_evaluation import MODEL_NAME, run_case
from src.evaluation import build_cases


class B1RunnerTests(unittest.TestCase):
    def test_runner_exposes_the_standard_model_name(self) -> None:
        self.assertEqual(MODEL_NAME, "B1_full_RF")

    def test_one_case_can_be_constructed_for_b1(self) -> None:
        case = build_cases("same", seed=0, web_ids=[98])[0]
        self.assertEqual(case.web_id, 98)


if __name__ == "__main__":
    unittest.main()

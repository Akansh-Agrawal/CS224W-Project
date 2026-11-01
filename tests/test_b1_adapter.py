"""Opt-in integration test for the framework-compatible B1 adapter."""

from __future__ import annotations

import os
import unittest

from src.baselines.b1.adapter import make_b1_scorer
from src.evaluation import build_cases, evaluate_case


@unittest.skipUnless(
    os.environ.get("RUN_B1_ADAPTER_SMOKE") == "1",
    "Set RUN_B1_ADAPTER_SMOKE=1 to run the B1 adapter integration test.",
)
class B1AdapterSmokeTest(unittest.TestCase):
    def test_b1_scores_a_framework_case(self) -> None:
        case = build_cases("same", seed=0, web_ids=[98])[0]
        result = evaluate_case("B1_full_RF", case, make_b1_scorer(model_seed=10_000))

        self.assertGreaterEqual(result["ap"], 0.0)
        self.assertLessEqual(result["ap"], 1.0)
        self.assertGreater(result["relative_ap"], 0.0)


if __name__ == "__main__":
    unittest.main()

"""Opt-in integration test for M0 on one real food web."""

from __future__ import annotations

import os
import unittest

from src.models.m0.adapter import make_m0_scorer
from src.evaluation import build_cases, evaluate_case


@unittest.skipUnless(
    os.environ.get("RUN_M0_ADAPTER_SMOKE") == "1",
    "Set RUN_M0_ADAPTER_SMOKE=1 to run the M0 adapter integration test.",
)
class M0AdapterSmokeTest(unittest.TestCase):
    def test_m0_scores_framework_candidates(self) -> None:
        case = build_cases("same", seed=0, web_ids=[98])[0]
        result = evaluate_case(
            "M0_per_web",
            case,
            make_m0_scorer(steps=2, hidden_dim=8, num_layers=1),
        )
        self.assertGreaterEqual(result["ap"], 0.0)
        self.assertLessEqual(result["ap"], 1.0)
        self.assertEqual(result["num_candidates"], len(case.candidate_pairs))


if __name__ == "__main__":
    unittest.main()

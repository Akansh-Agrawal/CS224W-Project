"""Opt-in framework smoke test for the complete B2 scorer."""

from __future__ import annotations

import os
import unittest

from src.baselines.b2.adapter import make_b2_scorer
from src.evaluation import build_cases, evaluate_case


@unittest.skipUnless(
    os.environ.get("RUN_B2_ADAPTER_SMOKE") == "1",
    "Set RUN_B2_ADAPTER_SMOKE=1 to run the B2 adapter integration test.",
)
class B2AdapterSmokeTest(unittest.TestCase):
    def test_b2_scores_framework_candidates(self) -> None:
        case = build_cases("same", seed=0, web_ids=[98])[0]
        result = evaluate_case(
            "B2_SEAL",
            case,
            make_b2_scorer(epochs=1, batch_size=64, hops=(1,), hidden_dims=(8,)),
        )
        self.assertGreaterEqual(result["ap"], 0.0)
        self.assertLessEqual(result["ap"], 1.0)
        self.assertEqual(result["num_candidates"], len(case.candidate_pairs))


if __name__ == "__main__":
    unittest.main()

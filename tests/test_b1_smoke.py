"""Opt-in integration test for the actual B1 baseline."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from src.baselines.b1.run import REPO_ROOT, run_b1_fold


@unittest.skipUnless(
    os.environ.get("RUN_B1_SMOKE") == "1",
    "Set RUN_B1_SMOKE=1 to run the B1 integration test.",
)
class B1SmokeTest(unittest.TestCase):
    def test_safford_lake_fold_zero_returns_valid_scores(self) -> None:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT / "results") as temporary_directory:
            result = run_b1_fold(
                "Safford Lake_98",
                fold=0,
                seed=55,
                output_dir=Path(temporary_directory),
            )

        for key in ("roc_auc", "pr_auc", "baseline_ap"):
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLessEqual(result[key], 1.0)


if __name__ == "__main__":
    unittest.main()

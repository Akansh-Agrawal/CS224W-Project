"""Fast checks for M1 runner configuration."""

from __future__ import annotations

import unittest

from scripts.run_m1_evaluation import MODEL_KEY
from src.models.common.runner import load_spec


class M1RunnerTests(unittest.TestCase):
    def test_runner_uses_the_m1_spec(self) -> None:
        self.assertEqual(MODEL_KEY, "m1")
        self.assertEqual(load_spec(MODEL_KEY).name, "M1")


if __name__ == "__main__":
    unittest.main()

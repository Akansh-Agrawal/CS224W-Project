"""Fast checks for the M0 benchmark runner."""

from __future__ import annotations

import unittest

from scripts.run_m0_evaluation import MODEL_NAME, parse_args


class M0RunnerTests(unittest.TestCase):
    def test_runner_model_name(self) -> None:
        self.assertEqual(MODEL_NAME, "M0_query_gnn")

    def test_runner_parser_exists(self) -> None:
        self.assertTrue(callable(parse_args))


if __name__ == "__main__":
    unittest.main()

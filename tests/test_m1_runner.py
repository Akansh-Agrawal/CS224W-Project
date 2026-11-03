"""Fast checks for M1 runner configuration."""

from __future__ import annotations

import unittest

from scripts.run_m1_evaluation import parse_args


class M1RunnerTests(unittest.TestCase):
    def test_runner_module_imports(self) -> None:
        self.assertTrue(callable(parse_args))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for M1 pretraining and adaptation."""

from __future__ import annotations

import unittest

import numpy as np

from src.models.m1.training import (
    adapt_m1,
    build_web_examples,
    pretrain_m1,
    score_m1,
)


class M1ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.features = np.asarray(
            [[0.0, 1.0], [1.0, 2.0], [0.0, 3.0], [1.0, 4.0]],
            dtype=np.float32,
        )
        self.edges = np.asarray([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=int)
        self.candidates = np.asarray([[0, 2], [3, 0]], dtype=int)

    def test_pretrain_adapt_and_score(self) -> None:
        examples = build_web_examples(self.features, self.edges, seed=3)
        pretrained = pretrain_m1([examples], seed=3, epochs=1, hidden_dim=8)
        adapted = adapt_m1(pretrained, examples, seed=3, steps=1)
        scores = score_m1(adapted, self.features, self.edges, self.candidates)
        self.assertEqual(scores.shape, (2,))
        self.assertTrue(np.isfinite(scores).all())


if __name__ == "__main__":
    unittest.main()

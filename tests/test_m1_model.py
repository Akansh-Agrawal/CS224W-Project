"""Unit tests for M1 pretraining and adaptation."""

from __future__ import annotations

import unittest

import numpy as np

from src.models.common.training import TrainingConfig
from src.models.m1.training import SPEC, adapt_m1, pretrain_m1, score_m1
from tests.test_common_backbone import toy_web


class M1ModelTests(unittest.TestCase):
    def test_pretrain_adapt_and_score(self) -> None:
        webs = [toy_web(seed=seed) for seed in range(3)]
        config = TrainingConfig(steps=3, eval_every=3, adapt_steps=1, batch_consumers=4, adapt_batch_consumers=4)
        validation = [(webs[2], webs[2].edges[:6], webs[2].edges[6:])]
        pretrained = pretrain_m1(webs[:2], validation, seed=3, config=config)
        adapted = adapt_m1(pretrained, webs[2], seed=3, config=config)
        candidates = np.asarray([[0, 4], [5, 1]], dtype=int)
        scores = score_m1(adapted, webs[2].node_features, webs[2].edges, candidates)
        self.assertEqual(scores.shape, (2,))
        self.assertTrue(np.isfinite(scores).all())

    def test_spec_reports_zero_shot_and_adapted(self) -> None:
        self.assertEqual(SPEC.name, "M1")
        self.assertNotEqual(SPEC.model_seed, 0)


if __name__ == "__main__":
    unittest.main()

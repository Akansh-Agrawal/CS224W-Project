"""Unit tests for M0 batched scoring and per-web training."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.models.common.data import FEATURE_COLUMNS, LOG_MASS_INDEX
from src.models.common.graph import build_web_graph
from src.models.common.training import TrainingConfig
from src.models.m0.model import M0LinkPredictor
from src.models.m0.training import fit_m0, score_m0
from tests.test_common_backbone import toy_web


class M0ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        web = toy_web(num_nodes=6)
        self.features = web.node_features
        self.edges = np.concatenate([web.edges, [[2, 4], [3, 4], [0, 5], [2, 5]]])
        self.candidates = np.asarray([[0, 4], [5, 1], [1, 3]], dtype=int)

    def test_score_pairs_matches_dense_scores(self) -> None:
        torch.manual_seed(0)
        model = M0LinkPredictor(len(FEATURE_COLUMNS), hidden_dim=8, num_layers=2).eval()
        graph = build_web_graph(self.features, self.edges)
        with torch.no_grad():
            dense = model(graph, torch.arange(6)).double().numpy()  # [consumer, prey]
        pairs = model.score_pairs(graph, self.candidates)
        np.testing.assert_allclose(pairs, dense[self.candidates[:, 1], self.candidates[:, 0]], rtol=1e-6)

    def test_fit_and_score_preserve_candidate_order(self) -> None:
        config = TrainingConfig(steps=4, eval_every=2, batch_consumers=4)
        model = fit_m0(self.features, self.edges, seed=4, config=config, hidden_dim=8, num_layers=1)
        scores = score_m0(model, self.features, self.edges, self.candidates)
        self.assertEqual(scores.shape, (len(self.candidates),))
        self.assertTrue(np.isfinite(scores).all())

    def test_log_mass_is_the_canonical_first_column(self) -> None:
        self.assertEqual(LOG_MASS_INDEX, 0)


if __name__ == "__main__":
    unittest.main()

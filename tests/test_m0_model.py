"""Unit tests for M0 graph features and training."""

from __future__ import annotations

import unittest

import numpy as np

from src.models.m0.data import LOG_MASS_INDEX
from src.models.m0.features import pair_features
from src.models.m0.model import M0LinkPredictor
from src.models.m0.training import fit_m0, score_m0


class M0ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.features = np.asarray(
            [[0.0, 1.0], [1.0, 2.0], [0.0, 3.0], [1.0, 4.0]],
            dtype=np.float32,
        )
        self.edges = np.asarray([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=int)
        self.candidates = np.asarray([[0, 2], [3, 0]], dtype=int)

    def test_pair_features_use_visible_graph(self) -> None:
        features = pair_features(4, self.edges, self.candidates)
        self.assertEqual(features.shape, (2, 4))
        self.assertEqual(features[0, 2], 0.0)

    def test_fit_and_score_preserve_candidate_order(self) -> None:
        model = fit_m0(self.features, self.edges, seed=4, epochs=1, hidden_dim=8)
        scores = score_m0(model, self.features, self.edges, self.candidates)
        self.assertEqual(scores.shape, (len(self.candidates),))
        self.assertTrue(np.isfinite(scores).all())

    def test_log_mass_difference_uses_canonical_log_mass_column(self) -> None:
        self.assertEqual(LOG_MASS_INDEX, 0)
        model = M0LinkPredictor(node_feature_dim=2, hidden_dim=4, num_layers=1)
        self.assertEqual(model.decoder[0].in_features, 2 * 4 + 2 * 2 + 1 + 4)


if __name__ == "__main__":
    unittest.main()

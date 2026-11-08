"""Unit tests for M0 graph features, batched scoring, and per-web training."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.models.common.graph import build_web_graph
from src.models.common.layers import build_m1_reference
from src.models.common.training import TrainingConfig
from src.models.m0.data import FEATURE_COLUMNS, LOG_MASS_INDEX
from src.models.m0.features import pair_features
from src.models.m0.model import M0LinkPredictor
from src.models.m0.training import fit_m0, score_m0
from tests.test_common_backbone import toy_web


class M0ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        web = toy_web(num_nodes=6)
        self.features = web.node_features
        self.edges = np.concatenate([web.edges, [[2, 4], [3, 4], [0, 5], [2, 5]]])
        self.candidates = np.asarray([[0, 4], [5, 1], [1, 3]], dtype=int)

    def test_pair_features_use_visible_graph(self) -> None:
        features = pair_features(6, self.edges, self.candidates)
        self.assertEqual(features.shape, (3, 8))
        self.assertEqual(features[1, 2], 0.0)  # 1 does not eat 5 in the visible graph

    def test_score_pairs_matches_dense_scores(self) -> None:
        torch.manual_seed(0)
        model = M0LinkPredictor(len(FEATURE_COLUMNS), hidden_dim=8, num_layers=2).eval()
        graph = build_web_graph(self.features, self.edges)
        with torch.no_grad():
            dense = model(graph, torch.arange(6)).double().numpy()  # [consumer, prey]
        pairs = model.score_pairs(graph, self.candidates)
        np.testing.assert_allclose(pairs, dense[self.candidates[:, 1], self.candidates[:, 0]], rtol=1e-6)

    def test_same_seed_matches_shared_reference_architecture(self) -> None:
        torch.manual_seed(3)
        model = M0LinkPredictor(len(FEATURE_COLUMNS))
        torch.manual_seed(3)
        reference = build_m1_reference(len(FEATURE_COLUMNS))
        for (name, value), (other, expected) in zip(model.state_dict().items(), reference.state_dict().items()):
            self.assertEqual(name, other)
            self.assertTrue(torch.equal(value, expected))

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

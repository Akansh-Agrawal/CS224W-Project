"""Forward, gradient, and score-order checks for model variants."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.models.common.graph import build_web_graph
from src.models.m0.data import FEATURE_COLUMNS
from src.models.m0.model import M0GATLinkPredictor, M0LinkPredictor
from src.models.m1_gat.training import build_model as build_m1_gat
from src.models.m2_gat.training import build_model as build_m2_gat
from src.models.m5_gat.training import build_model as build_m5_gat
from src.models.m6.data import TaxonContext
from src.models.m6_gat.training import build_model as build_m6_gat
from tests.test_common_backbone import toy_web


class ModelArchitectureConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.web = toy_web()
        self.graph = build_web_graph(self.web.node_features, self.web.edges)

    def test_m0_variants_score_requested_pairs_in_order(self) -> None:
        candidates = np.asarray([[0, 4], [5, 1], [1, 3]], dtype=int)
        consumers = torch.arange(self.web.num_nodes)

        models = (
            M0LinkPredictor(len(FEATURE_COLUMNS), hidden_dim=8, num_layers=1),
            M0GATLinkPredictor(len(FEATURE_COLUMNS), hidden_dim=8, num_layers=1, heads=2),
        )
        for model in models:
            with self.subTest(model=type(model).__name__):
                model.eval()
                dense = model(self.graph, consumers).detach().cpu().numpy()
                scores = model.score_pairs(self.graph, candidates, chunk=2)
                expected = dense[candidates[:, 1], candidates[:, 0]]
                np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=1e-7)

    def test_attention_variants_forward_and_backpropagate(self) -> None:
        context = TaxonContext(
            {"<UNK>": 0, "genus:a": 1, "genus:b": 2},
            {"<UNK>": 0, "family:x": 1},
        )
        self.graph.extra["genus_ids"] = torch.tensor([1, 1, 2, 2, 0, 0])
        self.graph.extra["family_ids"] = torch.tensor([1, 1, 0, 0, 0, 0])
        self.graph.extra["b1_logits"] = torch.zeros(self.web.num_nodes, self.web.num_nodes)
        consumers = torch.tensor([1, 3])

        models = (
            ("M1", build_m1_gat()),
            ("M2", build_m2_gat()),
            ("M5", build_m5_gat()),
            ("M6", build_m6_gat(context)),
        )
        for name, model in models:
            with self.subTest(model=name):
                scores = model(self.graph, consumers)
                self.assertEqual(scores.shape, (len(consumers), self.web.num_nodes))
                self.assertTrue(torch.isfinite(scores).all())
                scores.square().mean().backward()
                self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()

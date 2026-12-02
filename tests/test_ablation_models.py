"""Fast checks for the controlled M1/M2 ablation variants."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.models.ablation.training import VARIANTS, make_spec
from tests.test_common_backbone import toy_web


class AblationModelTests(unittest.TestCase):
    def test_every_variant_scores_and_backpropagates(self) -> None:
        web = toy_web()
        consumers = torch.tensor([0, 2], dtype=torch.long)
        targets = torch.zeros((2, web.num_nodes))
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                spec = make_spec(variant)
                graph = spec.make_graph_builder(None)(web, web.edges[:6], True, np.random.default_rng(3))
                model = spec.make_model(None)
                logits = model(graph, consumers)
                self.assertEqual(logits.shape, (2, web.num_nodes))
                self.assertTrue(torch.isfinite(logits).all())
                torch.nn.functional.binary_cross_entropy_with_logits(logits, targets).backward()

    def test_specs_have_distinct_model_names_and_seeds(self) -> None:
        specs = [make_spec(variant) for variant in VARIANTS]
        self.assertEqual(len({spec.name for spec in specs}), len(specs))
        self.assertEqual(len({spec.model_seed for spec in specs}), len(specs))


if __name__ == "__main__":
    unittest.main()

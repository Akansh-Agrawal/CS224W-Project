"""Checks for M6's taxon-hub relational GNN."""

from __future__ import annotations

import unittest

import torch

from src.models.common.graph import build_web_graph
from src.models.m6.data import TaxonContext, labels_for_web, taxon_ids
from src.models.m6.training import SPEC, build_m6
from tests.test_common_backbone import toy_web


class M6ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = TaxonContext(
            {"<UNK>": 0, "genus:a": 1, "genus:b": 2},
            {"<UNK>": 0, "family:x": 1},
        )

    def test_taxon_hubs_change_batched_species_states(self) -> None:
        web = toy_web()
        graph = build_web_graph(web.node_features, web.edges)
        graph.extra["genus_ids"] = torch.tensor([1, 1, 2, 2, 0, 0])
        graph.extra["family_ids"] = torch.tensor([1, 1, 0, 0, 0, 0])
        torch.manual_seed(0)
        model = build_m6(self.context)
        scores = model(graph, torch.tensor([1, 3]))
        self.assertEqual(scores.shape, (2, web.num_nodes))
        self.assertTrue(torch.isfinite(scores).all())
        scores.sum().backward()
        self.assertIsNotNone(model.encoder.genus_embedding.weight.grad)
        self.assertIsNotNone(model.encoder.family_embedding.weight.grad)

    def test_unseen_taxa_map_to_the_unknown_hub(self) -> None:
        genus, family = taxon_ids(0, "Grand Caricaie  marsh dominated by Cladietum marisci, mown  Clmown1", self.context)
        self.assertEqual(len(genus), len(family))
        self.assertTrue((genus == 0).any())
        self.assertTrue((family == 0).any())

    def test_spec_has_distinct_transfer_seed(self) -> None:
        self.assertEqual(SPEC.name, "M6")
        self.assertTrue(SPEC.adapts)
        self.assertGreater(SPEC.model_seed, 0)


if __name__ == "__main__":
    unittest.main()

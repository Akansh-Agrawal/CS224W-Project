"""Unit checks for the proposal's B1-plus-graph-residual M5 model."""

from __future__ import annotations

import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.models.common.graph import build_web_graph
from src.models.m5 import training as m5_training
from src.models.m5.training import SPEC, build_m5, graph_builder
from src.models.common.training import WebRecord
from tests.test_common_backbone import toy_web


class M5ModelTests(unittest.TestCase):
    def test_zero_residual_returns_the_b1_logits(self) -> None:
        web = toy_web()
        model = build_m5()
        for parameter in model.parameters():
            parameter.data.zero_()
        graph = build_web_graph(web.node_features, web.edges)
        b1_logits = torch.arange(web.num_nodes**2, dtype=torch.float32).reshape(web.num_nodes, web.num_nodes)
        graph.extra["b1_logits"] = b1_logits
        consumers = torch.tensor([1, 3])
        self.assertTrue(torch.equal(model(graph, consumers), b1_logits[:, consumers].T))

    def test_spec_is_fixed_split_and_does_not_adapt(self) -> None:
        self.assertEqual(SPEC.name, "M5")
        self.assertTrue(SPEC.fixed_split)
        self.assertFalse(SPEC.adapts)
        self.assertGreater(SPEC.model_seed, 0)

    def test_graph_builder_places_cached_b1_logits_in_graph_inputs(self) -> None:
        web = toy_web()
        record = WebRecord(999, "toy", web.node_features, web.edges, seed=7)
        expected = np.arange(web.num_nodes**2, dtype=np.float32).reshape(web.num_nodes, web.num_nodes)
        with (
            patch("src.models.m5.training._metadata_by_web_id", return_value={999: {"num_nodes": web.num_nodes}}),
            patch("src.models.m5.training._B1_CACHE", side_effect=lambda key, metadata: expected),
        ):
            graph = graph_builder()(record, web.edges, training=False, rng=None)
        self.assertTrue(torch.equal(graph.extra["b1_logits"], torch.as_tensor(expected)))

    def test_b1_logits_are_reused_from_disk_after_memory_cache_is_cleared(self) -> None:
        key = (999, 7, None, ((0, 1), (1, 2)))
        metadata = (("num_nodes", 3), ("web_name", "toy"))
        calls = []

        def fake_scorer(**kwargs):
            def score(model_input):
                calls.append(model_input)
                return np.full(len(model_input["candidate_pairs"]), 0.25)
            return score

        with TemporaryDirectory() as temporary_directory:
            with (
                patch("src.models.m5.training.B1_CACHE_ROOT", m5_training.Path(temporary_directory)),
                patch("src.models.m5.training.make_b1_scorer", fake_scorer),
            ):
                m5_training._B1_CACHE.cache_clear()
                first = m5_training._B1_CACHE(key, metadata)
                m5_training._B1_CACHE.cache_clear()
                second = m5_training._B1_CACHE(key, metadata)
        self.assertEqual(len(calls), 1)
        self.assertTrue(np.array_equal(first, second))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for M2 (M1 plus the trophic position layer)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.models.common.graph import build_web_graph
from src.models.common.training import TrainingConfig, adapt, pretrain, score_probabilities
from src.models.m2.model import HEIGHT_FEATURES, TRAIT_DIM
from src.models.m2.training import SPEC, build_m2, graph_builder
from tests.test_common_backbone import toy_web


class M2ModelTests(unittest.TestCase):
    def test_heights_and_omnivory_are_appended_to_the_traits(self) -> None:
        web = toy_web()
        torch.manual_seed(0)
        model = build_m2()
        graph = model.with_heights(build_web_graph(web.node_features, web.edges))
        self.assertEqual(graph.node_features.shape, (web.num_nodes, TRAIT_DIM + HEIGHT_FEATURES))
        self.assertTrue(torch.isfinite(graph.trophic_level).all())
        self.assertTrue((graph.trophic_level >= 1.0).all())  # tau = 1 + a non-negative diet average

    def test_training_loss_adds_the_auxiliary_term(self) -> None:
        web = toy_web()
        torch.manual_seed(0)
        model = build_m2()
        graph = build_web_graph(web.node_features, web.edges[:6])
        consumers = np.arange(web.num_nodes)
        logits = model(graph, torch.as_tensor(consumers))
        config = TrainingConfig()
        loss = model.training_loss(logits, consumers, web.num_nodes, web.edges[:6], web.edges[6:], config)
        self.assertTrue(torch.isfinite(loss))
        model.auxiliary_weight = 0.0
        logits = model(graph, torch.as_tensor(consumers))
        main_only = model.training_loss(logits, consumers, web.num_nodes, web.edges[:6], web.edges[6:], config)
        self.assertGreater(loss.item(), main_only.item())

    def test_pretrain_adapt_and_score(self) -> None:
        webs = [toy_web(seed=seed) for seed in range(3)]
        config = TrainingConfig(steps=3, eval_every=3, adapt_steps=1, batch_consumers=4, adapt_batch_consumers=4)
        validation = [(webs[2], webs[2].edges[:6], webs[2].edges[6:])]
        build = graph_builder()
        pretrained, _ = pretrain(build_m2(), webs[:2], validation, build, config, seed=3)
        adapted = adapt(pretrained, webs[2], build, config, seed=3)
        scores = score_probabilities(adapted, build(webs[2], webs[2].edges, False, None))
        self.assertEqual(scores.shape, (webs[2].num_nodes, webs[2].num_nodes))
        self.assertTrue(np.isfinite(scores).all())

    def test_spec_has_its_own_seed(self) -> None:
        self.assertEqual(SPEC.name, "M2")
        self.assertNotEqual(SPEC.model_seed, 0)


if __name__ == "__main__":
    unittest.main()

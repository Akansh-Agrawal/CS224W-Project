"""Unit tests for the batched backbone shared by M1, M3, M4, and M5."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from torch_geometric.data import Data

from src.models.common.graph import build_web_graph, shortest_paths, structural_pair_features, trophic_levels
from src.models.common.layers import DirectedGATLayer, build_m1_reference
from src.models.common.training import TrainingConfig, WebRecord, adapt, hide_links, masked_link_loss, pretrain, score_probabilities
from src.models.m0.data import FEATURE_COLUMNS


def toy_web(num_nodes: int = 6, seed: int = 0) -> WebRecord:
    rng = np.random.default_rng(seed)
    features = np.zeros((num_nodes, len(FEATURE_COLUMNS)), dtype=np.float32)
    features[:, 0] = rng.normal(-3, 2, num_nodes)
    features[np.arange(num_nodes), 2 + np.arange(num_nodes) % 8] = 1.0
    edges = np.asarray([[0, 1], [1, 2], [2, 3], [0, 3], [1, 4], [4, 5], [3, 5], [0, 2]], dtype=int)
    return WebRecord(web_id=seed, web_name=f"toy{seed}", node_features=features, edges=edges)


def toy_builder(web, visible, training, rng):
    return build_web_graph(web.node_features, visible, with_trophic=True, with_paths=True)


class GraphFeatureTests(unittest.TestCase):
    def test_web_graph_uses_pyg_data_without_changing_graph_tensors(self) -> None:
        web = toy_web()
        graph = build_web_graph(web.node_features, web.edges, with_trophic=True, with_paths=True)

        self.assertIsInstance(graph.pyg_data, Data)
        self.assertIs(graph.node_features, graph.pyg_data.x)
        self.assertIs(graph.adjacency, graph.pyg_data.adjacency)
        self.assertIs(graph.in_mean, graph.pyg_data.in_mean)
        self.assertIs(graph.out_mean, graph.pyg_data.out_mean)
        torch.testing.assert_close(graph.edge_index, torch.as_tensor(web.edges.T.copy(), dtype=torch.long))
        torch.testing.assert_close(graph.adjacency[0, 1], torch.tensor(1.0))

        moved = graph.to(torch.device("cpu"))
        self.assertIsNot(moved.pyg_data, graph.pyg_data)
        torch.testing.assert_close(moved.pyg_data.x, graph.pyg_data.x)
        torch.testing.assert_close(moved.pyg_data.edge_index, graph.pyg_data.edge_index)

    def test_directed_gat_consumes_pyg_edge_index(self) -> None:
        web = toy_web()
        graph = build_web_graph(web.node_features, web.edges)
        hidden = torch.randn(2, graph.num_nodes, 8, requires_grad=True)
        layer = DirectedGATLayer(hidden_dim=8, dropout=0.0, heads=2)

        output = layer(graph, hidden)
        self.assertEqual(output.shape, hidden.shape)
        self.assertTrue(torch.isfinite(output).all())
        output.square().sum().backward()
        self.assertIsNotNone(hidden.grad)

    def test_trophic_levels_of_a_chain(self) -> None:
        adjacency = np.zeros((3, 3))
        adjacency[0, 1] = adjacency[1, 2] = 1
        np.testing.assert_allclose(trophic_levels(adjacency), [1.0, 2.0, 3.0], atol=1e-2)

    def test_shortest_paths_follow_direction(self) -> None:
        adjacency = torch.zeros(3, 3)
        adjacency[0, 1] = adjacency[1, 2] = 1
        forward, backward = shortest_paths(adjacency, cap=4)
        self.assertEqual(int(forward[0, 2]), 2)
        self.assertEqual(int(forward[2, 0]), 5)
        self.assertEqual(int(backward[2, 0]), 2)

    def test_structural_features_flag_reverse_link(self) -> None:
        adjacency = torch.zeros(3, 3)
        adjacency[0, 1] = 1  # 0 eaten by 1
        features = structural_pair_features(adjacency, torch.tensor([0]))
        self.assertEqual(features.shape, (1, 3, 8))
        self.assertEqual(float(features[0, 1, 2]), 1.0)  # candidate 1 -> 0: 1 eats 0

    def test_hide_links_partitions_edges(self) -> None:
        edges = toy_web().edges
        visible, targets = hide_links(edges, 0.25, np.random.default_rng(0))
        self.assertEqual(len(visible) + len(targets), len(edges))
        self.assertFalse(set(map(tuple, visible)) & set(map(tuple, targets)))

    def test_loss_ignores_visible_pairs(self) -> None:
        visible = np.asarray([[0, 1]])
        targets = np.asarray([[2, 1]])
        logits = torch.zeros(1, 3)
        base = masked_link_loss(logits, np.asarray([1]), 3, visible, targets, 3.0)
        logits[0, 0] = 50.0  # visible pair: must not change the loss
        self.assertAlmostEqual(float(base), float(masked_link_loss(logits, np.asarray([1]), 3, visible, targets, 3.0)), places=6)


class BatchedModelTests(unittest.TestCase):
    def test_batched_scores_match_single_consumer_scores(self) -> None:
        web = toy_web()
        graph = toy_builder(web, web.edges, False, None)
        torch.manual_seed(0)
        model = build_m1_reference(len(FEATURE_COLUMNS), hidden_dim=8, num_layers=2).eval()
        with torch.no_grad():
            batched = model(graph, torch.tensor([1, 3]))
            single = torch.cat([model(graph, torch.tensor([1])), model(graph, torch.tensor([3]))])
        torch.testing.assert_close(batched, single)

    def test_pretrain_adapt_and_score(self) -> None:
        webs = [toy_web(seed=seed) for seed in range(3)]
        config = TrainingConfig(steps=4, eval_every=2, adapt_steps=2, batch_consumers=4, adapt_batch_consumers=4)
        model = build_m1_reference(len(FEATURE_COLUMNS), hidden_dim=8, num_layers=1)
        validation = [(webs[2], webs[2].edges[:6], webs[2].edges[6:])]
        model, history = pretrain(model, webs[:2], validation, toy_builder, config, seed=1)
        self.assertIsNotNone(history["best_val_ap"])
        adapted = adapt(model, webs[2], toy_builder, config, seed=2)
        scores = score_probabilities(adapted, toy_builder(webs[2], webs[2].edges, False, None))
        self.assertEqual(scores.shape, (6, 6))
        self.assertTrue(np.isfinite(scores).all())

    def test_adaptation_skipped_without_enough_links(self) -> None:
        web = toy_web()
        web.edges = web.edges[:2]
        model = build_m1_reference(len(FEATURE_COLUMNS), hidden_dim=8, num_layers=1)
        adapted = adapt(model, web, toy_builder, TrainingConfig(adapt_steps=3), seed=0)
        for before, after in zip(model.parameters(), adapted.parameters()):
            self.assertTrue(torch.equal(before, after))


if __name__ == "__main__":
    unittest.main()

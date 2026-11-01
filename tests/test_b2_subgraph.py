"""Leakage and shape checks for project-native B2 subgraph construction."""

from __future__ import annotations

import unittest

import numpy as np

from src.baselines.b2.labeling import drnl_labels, endpoint_role_features, structural_features
from src.baselines.b2.subgraph import extract_enclosing_subgraph


class B2SubgraphTests(unittest.TestCase):
    def setUp(self) -> None:
        # Hidden candidate is 0 -> 2. It is deliberately absent from visible edges.
        self.visible = np.asarray([[0, 1], [1, 2], [3, 0], [2, 4]])
        self.subgraph = extract_enclosing_subgraph(
            num_nodes=5, visible_edges=self.visible, candidate=(0, 2), hops=1
        )

    def test_candidate_hidden_edge_is_not_in_subgraph_input(self) -> None:
        local_edges = set(map(tuple, self.subgraph.edge_index.T))
        self.assertNotIn((self.subgraph.source_index, self.subgraph.target_index), local_edges)

    def test_visible_direction_is_preserved(self) -> None:
        local_edges = set(map(tuple, self.subgraph.edge_index.T))
        self.assertIn((0, 2), local_edges)  # Original visible edge 0 -> 1.
        self.assertNotIn((2, 0), local_edges)

    def test_endpoints_have_distinct_role_features(self) -> None:
        roles = endpoint_role_features(self.subgraph)
        self.assertTrue(np.array_equal(roles[0], [1.0, 0.0]))
        self.assertTrue(np.array_equal(roles[1], [0.0, 1.0]))

    def test_labels_and_features_match_subgraph_size(self) -> None:
        labels = drnl_labels(self.subgraph)
        features = structural_features(self.subgraph)
        self.assertEqual(labels.shape, (self.subgraph.num_nodes,))
        self.assertEqual(features.shape, (self.subgraph.num_nodes, 3))
        self.assertEqual(labels[0], 1)
        self.assertEqual(labels[1], 1)

    def test_visible_candidate_cannot_be_scored(self) -> None:
        with self.assertRaises(ValueError):
            extract_enclosing_subgraph(
                num_nodes=5, visible_edges=self.visible, candidate=(0, 1), hops=1
            )


if __name__ == "__main__":
    unittest.main()

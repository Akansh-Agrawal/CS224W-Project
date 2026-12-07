"""Regression tests for the PyTorch Geometric message-passing adapters.

The project scores multiple consumer queries in one forward pass.  These
tests ensure flattening that batch into disconnected PyG components preserves
both directed relation semantics and independent query computations.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch
from torch_geometric.nn import GATConv, SAGEConv

from src.models.common.graph import build_web_graph
from src.models.common.layers import DirectedEdgeAttention, DirectedMeanMessages
from src.models.m0.data import FEATURE_COLUMNS
from tests.test_common_backbone import toy_web


class PyGDirectedLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        features = np.zeros((3, len(FEATURE_COLUMNS)), dtype=np.float32)
        self.graph = build_web_graph(features, np.asarray([[0, 1]], dtype=int))

    def test_mean_messages_follow_each_directed_relation(self) -> None:
        """Prey messages travel 0 -> 1; reverse messages travel 1 -> 0."""
        layer = DirectedMeanMessages(hidden_dim=2)
        self.assertIsInstance(layer.prey_to_consumer, SAGEConv)
        self.assertIsInstance(layer.consumer_to_prey, SAGEConv)
        with torch.no_grad():
            layer.prey_to_consumer.lin_l.weight.copy_(torch.eye(2))
            layer.consumer_to_prey.lin_l.weight.copy_(torch.eye(2))

        states = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]]])
        prey_messages, consumer_messages = layer(self.graph, states)

        expected_prey = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]])
        expected_consumer = torch.tensor([[[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]]])
        torch.testing.assert_close(prey_messages, expected_prey)
        torch.testing.assert_close(consumer_messages, expected_consumer)

    def test_mean_messages_are_independent_across_query_batch(self) -> None:
        """A stacked query batch must equal evaluating each query graph alone."""
        torch.manual_seed(4)
        layer = DirectedMeanMessages(hidden_dim=3).eval()
        states = torch.randn(2, 3, 3)
        batched = layer(self.graph, states)
        separate = tuple(
            torch.cat([layer(self.graph, states[index : index + 1])[part] for index in range(2)])
            for part in range(2)
        )
        torch.testing.assert_close(batched[0], separate[0])
        torch.testing.assert_close(batched[1], separate[1])

    def test_mean_messages_match_the_previous_dense_reference(self) -> None:
        """PyG GraphSAGE mean aggregation matches the retired matrix formula."""
        torch.manual_seed(9)
        layer = DirectedMeanMessages(hidden_dim=2).eval()
        states = torch.randn(2, 3, 2)
        prey_messages, consumer_messages = layer(self.graph, states)

        expected_prey = self.graph.in_mean @ states
        expected_consumer = self.graph.out_mean @ states
        expected_prey = expected_prey @ layer.prey_to_consumer.lin_l.weight.T
        expected_consumer = expected_consumer @ layer.consumer_to_prey.lin_l.weight.T
        torch.testing.assert_close(prey_messages, expected_prey)
        torch.testing.assert_close(consumer_messages, expected_consumer)

    def test_gat_messages_are_independent_across_query_batch(self) -> None:
        """The PyG GAT adapter retains the same disconnected-batch guarantee."""
        web = toy_web()
        graph = build_web_graph(web.node_features, web.edges)
        torch.manual_seed(5)
        layer = DirectedEdgeAttention(hidden_dim=4, heads=2, dropout=0.0).eval()
        self.assertIsInstance(layer.convolution, GATConv)
        states = torch.randn(2, web.num_nodes, 4)
        batched = layer(states, graph.extra["edge_index"])
        separate = torch.cat([layer(states[index : index + 1], graph.extra["edge_index"]) for index in range(2)])
        torch.testing.assert_close(batched, separate)


if __name__ == "__main__":
    unittest.main()

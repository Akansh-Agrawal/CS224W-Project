"""Consistency checks for directed message passing and batched queries."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from src.models.common.graph import build_web_graph
from src.models.common.layers import DirectedEdgeAttention, DirectedMeanMessages
from src.models.common.data import FEATURE_COLUMNS


class DirectedMessagePassingConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        features = np.zeros((3, len(FEATURE_COLUMNS)), dtype=np.float32)
        edges = np.asarray([[0, 1], [1, 2]], dtype=int)
        self.graph = build_web_graph(features, edges)

    def test_mean_messages_follow_each_edge_direction(self) -> None:
        """Messages travel 0 -> 1, and reverse-relation messages travel 1 -> 0."""
        layer = DirectedMeanMessages(hidden_dim=2)
        with torch.no_grad():
            layer.prey_to_consumer.lin_l.weight.copy_(torch.eye(2))
            layer.consumer_to_prey.lin_l.weight.copy_(torch.eye(2))

        states = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]]])
        prey_messages, consumer_messages = layer(self.graph, states)

        expected_prey = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]]])
        expected_consumer = torch.tensor([[[0.0, 2.0], [3.0, 4.0], [0.0, 0.0]]])
        torch.testing.assert_close(prey_messages, expected_prey)
        torch.testing.assert_close(consumer_messages, expected_consumer)

    def test_mean_messages_are_independent_across_query_batch(self) -> None:
        """A stacked query batch matches evaluating each query separately."""
        torch.manual_seed(4)
        layer = DirectedMeanMessages(hidden_dim=3).eval()
        states = torch.randn(2, 3, 3)

        batched = layer(self.graph, states)
        separate = tuple(
            torch.cat(
                [layer(self.graph, states[index : index + 1])[part] for index in range(2)]
            )
            for part in range(2)
        )

        torch.testing.assert_close(batched[0], separate[0])
        torch.testing.assert_close(batched[1], separate[1])

    def test_mean_messages_match_dense_reference(self) -> None:
        """Directed mean messages match the dense matrix calculation."""
        torch.manual_seed(9)
        layer = DirectedMeanMessages(hidden_dim=2).eval()
        states = torch.randn(2, 3, 2)

        prey_messages, consumer_messages = layer(self.graph, states)
        adjacency = self.graph.adjacency  # adjacency[prey, consumer]
        expected_prey = (adjacency.T / adjacency.T.sum(1, keepdim=True).clamp_min(1)) @ states
        expected_consumer = (adjacency / adjacency.sum(1, keepdim=True).clamp_min(1)) @ states
        expected_prey = expected_prey @ layer.prey_to_consumer.lin_l.weight.T
        expected_consumer = expected_consumer @ layer.consumer_to_prey.lin_l.weight.T

        torch.testing.assert_close(prey_messages, expected_prey)
        torch.testing.assert_close(consumer_messages, expected_consumer)

    def test_attention_messages_are_independent_across_query_batch(self) -> None:
        """A stacked attention batch matches evaluating each query separately."""
        torch.manual_seed(5)
        layer = DirectedEdgeAttention(hidden_dim=4, heads=2, dropout=0.0).eval()
        states = torch.randn(2, self.graph.num_nodes, 4)
        edge_index = self.graph.edge_index

        batched = layer(states, edge_index)
        separate = torch.cat(
            [layer(states[index : index + 1], edge_index) for index in range(2)]
        )

        torch.testing.assert_close(batched, separate)

    def test_attention_messages_match_reference_calculation(self) -> None:
        torch.manual_seed(8)
        layer = DirectedEdgeAttention(hidden_dim=4, heads=2, dropout=0.0).eval()
        states = torch.randn(2, self.graph.num_nodes, 4)
        edge_index = self.graph.edge_index

        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                actual = layer(states, edge_index, reverse=reverse)
                expected = self._reference_attention(layer, states, edge_index, reverse)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    @staticmethod
    def _reference_attention(
        layer: DirectedEdgeAttention,
        states: torch.Tensor,
        edge_index: torch.Tensor,
        reverse: bool,
    ) -> torch.Tensor:
        """Calculate additive attention over each query's directed graph."""
        convolution = layer.convolution
        batch_size, num_nodes, hidden_dim = states.shape
        heads = convolution.heads
        head_dim = convolution.out_channels
        source, target = edge_index
        if reverse:
            source, target = target, source

        projected = F.linear(states, convolution.lin.weight).reshape(
            batch_size, num_nodes, heads, head_dim
        )
        source_state = projected[:, source]
        target_state = projected[:, target]
        score = F.leaky_relu(
            (source_state * convolution.att_src[0]).sum(-1)
            + (target_state * convolution.att_dst[0]).sum(-1),
            negative_slope=convolution.negative_slope,
        )

        index = target[None, :, None].expand(batch_size, -1, heads)
        maxima = score.new_full((batch_size, num_nodes, heads), -torch.inf)
        maxima.scatter_reduce_(1, index, score, reduce="amax", include_self=True)
        weights = torch.exp(score - maxima[:, target])
        normalizer = score.new_zeros((batch_size, num_nodes, heads))
        normalizer.scatter_add_(1, index, weights)
        weights = weights / normalizer[:, target].clamp_min(1e-12)

        target_index = target[None, :, None, None].expand(
            batch_size, -1, heads, head_dim
        )
        messages = source_state * weights[..., None]
        output = states.new_zeros((batch_size, num_nodes, heads, head_dim))
        output.scatter_add_(1, target_index, messages)
        return output.reshape(batch_size, num_nodes, hidden_dim)


if __name__ == "__main__":
    unittest.main()

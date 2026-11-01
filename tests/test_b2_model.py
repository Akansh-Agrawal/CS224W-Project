"""Tests for B2's local examples, batching, and directed GNN output."""

from __future__ import annotations

import unittest

import numpy as np

from src.baselines.b2.model import SEALSubgraphClassifier
from src.baselines.b2.training import batch_examples, build_local_training_examples, fit_local_b2, split_examples_stratified


class B2ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model_input = {
            "metadata": {"num_nodes": 6},
            "visible_edges": np.asarray([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5], [5, 1]]),
            "candidate_pairs": np.asarray([[0, 2], [1, 3]]),
        }
        self.examples = build_local_training_examples(self.model_input, seed=4)

    def test_examples_have_both_classes(self) -> None:
        labels = {example.label for example in self.examples}
        self.assertEqual(labels, {0, 1})

    def test_batch_and_model_output_match_example_count(self) -> None:
        features, edges, graph_index, labels = batch_examples(self.examples)
        model = SEALSubgraphClassifier()
        logits = model(features, edges, graph_index, len(self.examples))
        self.assertEqual(logits.shape, labels.shape)

    def test_local_fit_returns_a_classifier(self) -> None:
        model = fit_local_b2(self.examples, seed=4, epochs=1)
        self.assertIsInstance(model, SEALSubgraphClassifier)

    def test_validation_split_has_both_classes(self) -> None:
        training, validation = split_examples_stratified(self.examples, seed=4)
        self.assertTrue(training)
        self.assertEqual({example.label for example in validation}, {0, 1})


if __name__ == "__main__":
    unittest.main()

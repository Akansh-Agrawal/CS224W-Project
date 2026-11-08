"""Tests for the shared evaluation contract."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.evaluation.protocol import (
    aggregate_study_level,
    audit_splits,
    build_cases,
    candidate_labels,
    evaluate_case,
    web_metrics,
)


class ProtocolTests(unittest.TestCase):
    def test_visible_links_are_not_candidates(self) -> None:
        pool = np.array([[0, 1], [1, 2]])
        hidden = np.array([[0, 2]])
        candidates, labels = candidate_labels(3, pool, hidden)

        self.assertFalse(candidates[0, 0])
        self.assertFalse(candidates[0, 1])
        self.assertTrue(candidates[0, 2])
        self.assertTrue(labels[0, 2])

    def test_metrics_use_only_candidates(self) -> None:
        pool = np.array([[0, 1]])
        hidden = np.array([[0, 2]])
        candidates, labels = candidate_labels(3, pool, hidden)
        scores = np.zeros((3, 3))
        scores[0, 2] = 1.0

        metrics = web_metrics(scores, candidates, labels)
        self.assertEqual(metrics["num_hidden_links"], 1)
        self.assertEqual(metrics["num_candidates"], int(candidates.sum()))
        self.assertEqual(metrics["ap"], 1.0)

    def test_study_aggregation_gives_each_study_equal_weight(self) -> None:
        results = pd.DataFrame(
            [
                {"model": "x", "setting": "same", "web_id": 1, "study": "A", "ap": 1.0, "base_ap": 0.1, "relative_ap": 10.0, "roc_auc": 1.0},
                {"model": "x", "setting": "same", "web_id": 2, "study": "A", "ap": 1.0, "base_ap": 0.1, "relative_ap": 10.0, "roc_auc": 1.0},
                {"model": "x", "setting": "same", "web_id": 3, "study": "B", "ap": 0.0, "base_ap": 0.1, "relative_ap": 0.0, "roc_auc": 0.0},
            ]
        )
        _, _, overall = aggregate_study_level(results)
        self.assertEqual(overall.loc[0, "ap"], 0.5)
        self.assertEqual(overall.loc[0, "n_studies"], 2)
        self.assertGreater(overall.loc[0, "ap_std"], 0.0)

    def test_framework_passes_only_visible_edges_to_scorer(self) -> None:
        case = build_cases("same", seed=0, web_ids=[98])[0]
        hidden = set(map(tuple, case.hidden))

        def scorer(model_input):
            visible = set(map(tuple, model_input["visible_edges"]))
            self.assertFalse(hidden & visible)
            self.assertEqual(model_input["candidate_pairs"].shape[1], 2)
            return np.arange(len(model_input["candidate_pairs"]), dtype=float)

        result = evaluate_case("toy", case, scorer)
        self.assertEqual(result["num_hidden_links"], len(case.hidden))

    def test_few_link_case_keeps_the_same_candidates(self) -> None:
        pool_case = build_cases("same", seed=0, web_ids=[98])[0]
        few_case = build_cases("same", seed=0, visible_level="f05", web_ids=[98])[0]
        self.assertLess(len(few_case.visible), len(pool_case.visible))
        self.assertTrue(np.array_equal(few_case.candidates, pool_case.candidates))

    def test_held_out_web_folds_test_every_web_once(self) -> None:
        for seed in range(3):
            tested = [case.web_id for fold in range(8) for case in build_cases("web", seed=seed, fold=fold)]
            self.assertEqual(sorted(tested), list(range(290)))
        fold = build_cases("web", seed=0, fold=0, split="train")
        test = {case.web_id for case in build_cases("web", seed=0, fold=0)}
        self.assertFalse({case.web_id for case in fold} & test)

    def test_saved_splits_are_leakage_free(self) -> None:
        summary = audit_splits()
        self.assertEqual(summary["webs"], 290)
        self.assertEqual(summary["link_partitions_checked"], 870)


if __name__ == "__main__":
    unittest.main()

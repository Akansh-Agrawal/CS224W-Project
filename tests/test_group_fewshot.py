"""Tests for the group few-shot study in scripts/ablations/group_fewshot.py.

The set draws and the training loop use synthetic webs; the real-fold tests use
eco fold 3 (terrestrial aboveground: 8 candidates, 13 evaluation webs), split seed 0.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from scripts.ablations import group_fewshot as gfs
from src.evaluation import build_cases
from src.models.common.runner import load_spec
from src.models.common.training import WebRecord
from src.models.common.data import FEATURE_COLUMNS

# Studies of 8, 7, 5 and 1 webs, as in the terrestrial aboveground fold.
STUDIES = {**dict.fromkeys(range(8), "A"), **dict.fromkeys(range(10, 17), "B"), **dict.fromkeys(range(20, 25), "C")}
STUDIES[30] = "D"
ECO_FOLD3_CHECKPOINT = gfs.REPO_ROOT / "results/checkpoints/m1/v1/eco_seed0_fold3.pt"


def synthetic_web(web_id: int, num_nodes: int, rng: np.random.Generator) -> WebRecord:
    features = rng.normal(size=(num_nodes, len(FEATURE_COLUMNS))).astype(np.float32)
    pairs = [(prey, consumer) for prey in range(num_nodes) for consumer in range(num_nodes) if prey != consumer]
    chosen = rng.choice(len(pairs), size=3 * num_nodes, replace=False)
    return WebRecord(web_id=web_id, web_name=f"w{web_id}", node_features=features, edges=np.asarray([pairs[i] for i in chosen]))


def states_equal(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[key], second[key]) for key in first)


class SetTests(unittest.TestCase):
    def test_sets_partition_the_group_and_are_reproducible(self) -> None:
        candidates, eval_ids = gfs.fewshot_sets(STUDIES, seed=0, fold=3)
        self.assertEqual(len(set(candidates)), 8)
        self.assertEqual(sorted(candidates + eval_ids), sorted(STUDIES))
        self.assertEqual(gfs.fewshot_sets(STUDIES, seed=0, fold=3), (candidates, eval_ids))
        self.assertNotEqual(gfs.fewshot_sets(STUDIES, seed=1, fold=3)[0], candidates)

    def test_candidates_are_stratified_over_studies(self) -> None:
        sizes = Counter(STUDIES.values())
        for seed in range(5):
            candidates, eval_ids = gfs.fewshot_sets(STUDIES, seed=seed, fold=3)
            studies = [STUDIES[web_id] for web_id in candidates]
            self.assertEqual(len(set(studies[:3])), 3)  # round-robin: the first three come from three studies
            for study, count in Counter(studies).items():
                self.assertLessEqual(count, sizes[study] // 2)
            self.assertNotIn("D", studies)  # a single-web study stays in E
            self.assertEqual({STUDIES[web_id] for web_id in eval_ids}, set(sizes))

    def test_single_study_group_is_a_plain_random_draw(self) -> None:
        studies = dict.fromkeys(range(100, 150), "only")
        rng = np.random.default_rng([2, 1, 41])
        expected = [int(web_id) for web_id in rng.permutation(sorted(studies))[:8]]
        self.assertEqual(gfs.fewshot_sets(studies, seed=2, fold=1)[0], expected)

    def test_committed_sets_are_reproduced(self) -> None:
        committed = json.loads((gfs.REPO_ROOT / "results/ablations/group_fewshot/fewshot_sets_v1.json").read_text())
        self.assertEqual(len(committed), len(gfs.GROUPS) * 3)
        for entry in committed:
            self.assertEqual(gfs.sets_record(entry["group"], entry["split_seed"]), entry)

    def test_model_names_and_rows(self) -> None:
        self.assertEqual(gfs.model_stem("PT", 0, 0), "GFS_PT")
        self.assertEqual([gfs.model_stem("PTFT", 4, steps) for steps in gfs.STEPS], ["GFS_PTFT_k4", "GFS_PTFT1500_k4"])
        self.assertEqual([gfs.model_stem("SC", 2, steps) for steps in gfs.STEPS], ["GFS_SC300_k2", "GFS_SC1500_k2"])
        self.assertEqual(len(gfs.row_keys(gfs.Job("eco_fold3", 0, "PT", 0))), 2 * 13)  # zs and ad on E
        self.assertEqual(len(gfs.row_keys(gfs.Job("eco_fold3", 0, "SC", 1))), 2 * 2 * 13)  # two snapshots


class TrainingTests(unittest.TestCase):
    def test_same_seed_gives_the_same_run(self) -> None:
        rng = np.random.default_rng(0)
        webs = [synthetic_web(web_id, num_nodes, rng) for web_id, num_nodes in ((1, 9), (2, 14), (3, 11))]
        spec = load_spec("m1")
        runs = []
        for _ in range(2):
            torch.manual_seed(0)
            with mock.patch.object(gfs, "STEPS", (3, 7)):
                runs.append(gfs.train(spec, spec.make_model(None), webs, learning_rate=2e-3, seed=123))
        self.assertEqual(sorted(runs[0]), [3, 7])
        for steps in (3, 7):
            self.assertTrue(states_equal(runs[0][steps], runs[1][steps]), steps)
        self.assertFalse(states_equal(runs[0][3], runs[0][7]))


class RealFoldTests(unittest.TestCase):
    @unittest.skipUnless(
        ECO_FOLD3_CHECKPOINT.exists(),
        "requires the optional precomputed M1 eco fold-3 checkpoint",
    )
    def test_checkpoint_rows_reproduce_m1_and_resume(self) -> None:
        job = gfs.Job("eco_fold3", 0, "PT", 0)
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(gfs.run_job(job, Path(folder), "test")["rows"], 2 * 13)
            self.assertEqual(gfs.run_job(job, Path(folder), "test")["rows"], 0)  # every row is on disk
            results = pd.read_csv(Path(folder) / "eco_test/metrics_per_run.csv")
        check = gfs.reproduction_check(results).set_index("model")
        # The checkpoint and the committed M1 rows come from the dense layers used before PyG. The PyG
        # layers compute the same function up to float32 rounding, which 100 adaptation steps amplify.
        for name, tolerance in (("GFS_PT_zs", 1e-5), ("GFS_PT_ad", 5e-3)):
            self.assertEqual(check.loc[name, "matched"], 13)
            self.assertLess(check.loc[name, "max_abs_ap_diff"], tolerance)
            self.assertTrue(check.loc[name, "counts_equal"])

    def test_trained_job_sees_only_the_candidate_pools(self) -> None:
        candidates, eval_ids = gfs.fewshot_sets(gfs.web_studies("eco_fold3", 0), seed=0, fold=3)
        spec = load_spec("m1")
        short = dataclasses.replace(spec, config=dataclasses.replace(spec.config, adapt_steps=1))
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(gfs, "STEPS", (1, 3)),
            mock.patch.object(gfs, "load_spec", return_value=short),
            mock.patch.object(gfs, "train", wraps=gfs.train) as train,
        ):
            record = gfs.run_job(gfs.Job("eco_fold3", 0, "SC", 1), Path(folder), "test")
            results = pd.read_csv(Path(folder) / "eco_test/metrics_per_run.csv")
        webs = train.call_args.args[2]
        self.assertEqual([web.web_id for web in webs], candidates[:1])
        cases = {case.web_id: case for case in build_cases("eco", seed=0, fold=3, split="test")}
        for web in webs:  # the pool only: no fixed targets, no hidden test link
            self.assertIsNone(web.targets)
            self.assertEqual(set(map(tuple, web.edges)), set(map(tuple, cases[web.web_id].pool)))
        self.assertEqual(record["rows"], 2 * 2 * 13)
        self.assertEqual(set(results.model), {"GFS_SC1_k1_zs", "GFS_SC1_k1_ad", "GFS_SC3_k1_zs", "GFS_SC3_k1_ad"})
        self.assertEqual(set(results.web_id), set(eval_ids))
        self.assertTrue(np.isfinite(results.ap).all())


class SummaryTests(unittest.TestCase):
    def test_study_and_web_level_means(self) -> None:
        rows = [
            {
                "model": model, "setting": "eco", "fold": 3, "split_seed": 0, "web_id": web_id, "study": study,
                "ap": ap + shift, "group": "eco_fold3", "group_label": "x", "arm": arm, "variant": "zs",
                "k": k, "train_steps": 300 * k, "eval_set_size": 3,
            }
            for model, arm, k, shift in (("GFS_PT_zs", "GFS_PT", 0, 0.0), ("GFS_PTFT_k1_zs", "GFS_PTFT", 1, 0.1))
            for web_id, study, ap in ((1, "A", 0.2), (2, "A", 0.4), (3, "B", 0.9))
        ]
        summary = gfs.summarize(pd.DataFrame(rows)).set_index("model")
        self.assertAlmostEqual(summary.loc["GFS_PT_zs", "web_ap"], 0.5)
        self.assertAlmostEqual(summary.loc["GFS_PT_zs", "study_ap"], (0.3 + 0.9) / 2)
        self.assertAlmostEqual(summary.loc["GFS_PTFT_k1_zs", "study_ap_vs_pt"], 0.1)
        self.assertEqual(summary.loc["GFS_PT_zs", "n_studies"], 2)


if __name__ == "__main__":
    unittest.main()

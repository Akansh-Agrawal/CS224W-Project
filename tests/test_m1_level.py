"""Tests for M1 pretrained at one Setting 4 level (m1_train_f05/f20/f50)."""

from __future__ import annotations

import unittest

import numpy as np

from src.evaluation import build_cases
from src.models.common.runner import _fingerprint, _unseen_pool, load_spec, scored_levels
from src.models.common.training import TrainingConfig


class LevelSpecTests(unittest.TestCase):
    def test_pretraining_shows_the_level_share_of_each_web(self) -> None:
        for level, hide in (("f05", 0.9375), ("f20", 0.75), ("f50", 0.375)):
            spec = load_spec(f"m1_train_{level}")
            self.assertEqual(spec.name, f"M1_train_{level}")
            self.assertAlmostEqual(spec.config.pretrain_hide_fraction, hide)
            self.assertAlmostEqual(0.8 * (1 - spec.config.pretrain_hide_fraction), int(level[1:]) / 100)
            self.assertEqual(spec.config.hide_fraction, 0.2)  # adaptation unchanged
            self.assertEqual(scored_levels(spec, ["f00", "f50"]), [level])

    def test_m1_is_unchanged(self) -> None:
        m1 = load_spec("m1")
        self.assertIs(type(m1.config), TrainingConfig)  # same fingerprint, so the saved checkpoints still load
        self.assertNotIn("visible_level", _fingerprint(m1)["config"])
        self.assertEqual(scored_levels(m1, ["f05"]), [None, "f05"])
        level = load_spec("m1_train_f05")
        self.assertEqual(level.model_seed, m1.model_seed)
        self.assertNotEqual(_fingerprint(level), _fingerprint(m1))

    def test_validation_targets_are_every_link_not_visible(self) -> None:
        case = build_cases("study", seed=0, fold=0, split="val", visible_level="f05")[0]
        unseen = _unseen_pool(case)
        visible = set(map(tuple, case.visible.tolist()))
        self.assertFalse(visible & set(map(tuple, unseen.tolist())))
        self.assertEqual(visible | set(map(tuple, unseen.tolist())), set(map(tuple, case.pool.tolist())))
        self.assertEqual(len(unseen) + len(case.visible), len(case.pool))
        self.assertEqual(np.asarray(unseen).shape[1], 2)


if __name__ == "__main__":
    unittest.main()

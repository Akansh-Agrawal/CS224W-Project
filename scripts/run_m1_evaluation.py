#!/usr/bin/env python3
"""Run fold-safe zero-shot and adapted M1 transfer evaluations."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from src.evaluation import build_cases, evaluate_case, save_results  # noqa: E402
from src.models.m0.data import load_node_features  # noqa: E402
from src.models.m1.adapter import make_m1_scorer  # noqa: E402
from src.models.m1.training import build_web_examples, pretrain_m1  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", nargs="+", choices=("study", "eco"), default=["study", "eco"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--web-ids", type=int, nargs="+")
    parser.add_argument("--pretrain-epochs", type=int, default=1)
    parser.add_argument("--adaptation-steps", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--negative-ratio", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _training_examples(cases, seed: int, negative_ratio: int):
    examples = []
    for index, case in enumerate(cases):
        features = load_node_features(case.metadata["folder"], case.web_id)
        examples.append(
            build_web_examples(
                features,
                case.visible,
                seed=seed + index,
                negative_ratio=negative_ratio,
            )
        )
    return examples


def main() -> None:
    args = parse_args()
    if args.pretrain_epochs < 1 or args.adaptation_steps < 1:
        raise ValueError("pretrain epochs and adaptation steps must be positive")

    output_dir = (REPO_ROOT / args.out).resolve()
    if REPO_ROOT not in output_dir.parents:
        raise ValueError("--out must be inside the repository")
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics_per_run.csv"
    previous = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    rows = previous.to_dict("records") if not previous.empty else []
    completed = {
        (row["model"], row["setting"], int(row["web_id"]), int(row["split_seed"]), int(row["fold"]))
        for row in rows
    }
    for setting in args.settings:
        for seed in args.seeds:
            for fold in args.folds:
                train_cases = build_cases(setting, seed=seed, fold=fold, split="train")
                test_cases = build_cases(
                    setting,
                    seed=seed,
                    fold=fold,
                    split="test",
                    web_ids=args.web_ids,
                )
                examples = _training_examples(train_cases, seed, args.negative_ratio)
                pretrained = pretrain_m1(
                    examples,
                    seed=seed,
                    epochs=args.pretrain_epochs,
                    hidden_dim=args.hidden_dim,
                    num_layers=args.num_layers,
                )
                for case in test_cases:
                    for adapted, suffix in ((False, "zero_shot"), (True, "adapted")):
                        model_name = f"M1_{suffix}"
                        key = (
                            model_name,
                            case.setting,
                            int(case.web_id),
                            int(case.seed),
                            int(case.fold),
                        )
                        if key in completed:
                            continue
                        result = evaluate_case(
                            model_name,
                            case,
                            make_m1_scorer(
                                pretrained,
                                adapt=adapted,
                                adaptation_steps=args.adaptation_steps,
                                negative_ratio=args.negative_ratio,
                                model_seed=40_000,
                            ),
                        )
                        rows.append(result)
                        completed.add(key)
                        pd.DataFrame([result]).to_csv(
                            metrics_path,
                            mode="a",
                            header=not metrics_path.exists(),
                            index=False,
                        )
                        print(
                            f"OK setting={setting} seed={seed} fold={fold} "
                            f"web={case.web_id} model={suffix} AP={result['ap']:.4f}"
                        )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("no evaluation cases were selected")
    save_results(results, output_dir)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "models": ["M1_zero_shot", "M1_adapted"],
                "settings": args.settings,
                "seeds": args.seeds,
                "folds": args.folds,
                "pretraining": "fold training webs only",
                "adaptation_steps": args.adaptation_steps,
                "pretrain_epochs": args.pretrain_epochs,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "negative_ratio": args.negative_ratio,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

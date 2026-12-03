#!/usr/bin/env python3
"""Run one directed-GAT ablation using the matched shared evaluation pipeline.

Examples::
    python scripts/run_gat_ablation.py --model m1 --settings web study eco --out results/m1_gat
    python scripts/run_gat_ablation.py --model m5 --settings web study eco --out results/m5_gat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.common.runner import configure_threads, main


def run() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", required=True, choices=("m1", "m2", "m5", "m6"))
    model_args, runner_args = parser.parse_known_args()
    configure_threads()
    sys.argv = [sys.argv[0], *runner_args]
    main(f"{model_args.model}_gat", f"Run the {model_args.model.upper()} directed-GAT ablation.")


if __name__ == "__main__":
    run()

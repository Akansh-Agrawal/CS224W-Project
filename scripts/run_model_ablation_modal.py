"""Run one controlled M1/M2 ablation on a Modal L40S GPU.

Examples:

    modal run --detach scripts/run_model_ablation_modal.py \
        --variant m1_no_traits --settings study,eco

    modal run --detach scripts/run_model_ablation_modal.py \
        --variant m2_visible_trophic --settings study,eco

Download all ablation results:

    modal volume get --force cs224w-ablation-results /ablations results
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = (
    "m1_no_traits",
    "m1_mass_only",
    "m1_functional_traits_only",
    "m1_no_pair_features",
    "m1_no_similarity_features",
    "m1_no_degree_reverse_features",
    "m2_visible_trophic",
)
app = modal.App("cs224w-model-ablations")
results_volume = modal.Volume.from_name("cs224w-ablation-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(PROJECT_ROOT / "requirements.txt"))
    .add_local_dir(PROJECT_ROOT / "src", remote_path="/root/project/src", copy=True)
    .add_local_dir(PROJECT_ROOT / "scripts", remote_path="/root/project/scripts", copy=True)
    .add_local_dir(PROJECT_ROOT / "data", remote_path="/root/project/data", copy=True)
    .workdir("/root/project")
)


def _csv_words(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@app.function(
    image=image,
    gpu="L40S",
    cpu=8,
    memory=32_768,
    timeout=86_400,
    volumes={"/root/project/results": results_volume},
)
def run_ablation(
    variant: str,
    settings: list[str],
    seeds: list[int],
    tag: str,
    retry_incomplete: bool,
) -> str:
    """Evaluate one ablation with a single process owning the GPU."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose one of {VARIANTS}")
    unique_tag = f"{tag}_{variant}"
    command = [
        sys.executable,
        "scripts/run_model_ablation_evaluation.py",
        "--variant",
        variant,
        "--settings",
        *settings,
        "--seeds",
        *map(str, seeds),
        "--workers",
        "1",
        "--threads",
        "8",
        "--device",
        "cuda",
        "--out",
        f"results/ablations/{variant}",
        "--tag",
        unique_tag,
    ]
    if retry_incomplete:
        command.append("--retry-incomplete")
    try:
        subprocess.run(
            command,
            check=True,
            env={**os.environ, "CS224W_ALLOW_MOUNTED_RESULTS": "1"},
        )
    finally:
        results_volume.commit()
    return f"{variant} completed: {' '.join(command)}"


@app.local_entrypoint()
def main(
    variant: str,
    settings: str = "study,eco",
    seeds: str = "0,1,2",
    tag: str = "v1",
    retry_incomplete: bool = False,
) -> None:
    """Submit one ablation; invoke once per variant to control GPU spend."""
    result = run_ablation.remote(
        variant,
        _csv_words(settings),
        [int(seed) for seed in _csv_words(seeds)],
        tag,
        retry_incomplete,
    )
    print(result)

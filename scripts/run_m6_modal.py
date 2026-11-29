"""Run M6 on a Modal L40S GPU and persist outputs in a Modal Volume.

Examples:

    # Low-cost GPU smoke test
    modal run --detach scripts/run_m6_modal.py --settings web --seeds 0 --folds 0 \
        --web-ids 17 --steps 2 --adaptation-steps 1 --tag smoke

    # Full M6 benchmark
    modal run --detach scripts/run_m6_modal.py --settings same,web,study,eco --tag v1

Download outputs after a run:

    # ``results`` exists locally; Modal recreates ``results/m6`` beneath it.
    modal volume get cs224w-m6-results /m6 results
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("cs224w-m6-rgcn")
results_volume = modal.Volume.from_name("cs224w-m6-results", create_if_missing=True)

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
def run_m6(
    settings: list[str],
    seeds: list[int],
    folds: list[int],
    web_ids: list[int],
    steps: int | None,
    adaptation_steps: int | None,
    retry_incomplete: bool,
    tag: str,
) -> str:
    """Execute one full runner invocation on one L40S; results survive shutdown."""
    command = [
        sys.executable,
        "scripts/run_m6_evaluation.py",
        "--settings",
        *settings,
        "--seeds",
        *map(str, seeds),
        "--workers",
        "1",  # one process owns the GPU; use separate Modal runs for more GPUs
        "--threads",
        "8",
        "--device",
        "cuda",
        "--out",
        "results/m6",
        "--tag",
        tag,
    ]
    if folds:
        command.extend(["--folds", *map(str, folds)])
    if web_ids:
        command.extend(["--web-ids", *map(str, web_ids)])
    if steps is not None:
        command.extend(["--steps", str(steps)])
    if adaptation_steps is not None:
        command.extend(["--adaptation-steps", str(adaptation_steps)])
    if retry_incomplete:
        command.append("--retry-incomplete")
    try:
        environment = {**os.environ, "CS224W_ALLOW_MOUNTED_RESULTS": "1"}
        subprocess.run(command, check=True, env=environment)
    finally:
        results_volume.commit()
    return f"M6 completed: {' '.join(command)}"


@app.local_entrypoint()
def main(
    settings: str = "same,web,study,eco",
    seeds: str = "0,1,2",
    folds: str = "",
    web_ids: str = "",
    steps: int = 0,
    adaptation_steps: int = 0,
    retry_incomplete: bool = False,
    tag: str = "v1",
) -> None:
    """Submit the run; comma-separated selectors mirror the local runner."""
    result = run_m6.remote(
        _csv_words(settings),
        [int(value) for value in _csv_words(seeds)],
        [int(value) for value in _csv_words(folds)],
        [int(value) for value in _csv_words(web_ids)],
        None if steps == 0 else steps,
        None if adaptation_steps == 0 else adaptation_steps,
        retry_incomplete,
        tag,
    )
    print(result)

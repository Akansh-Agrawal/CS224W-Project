"""Files a runner reads and writes: job locks, result rows, summary tables and the training log.

Several runner processes may work on one model at once. Each fold job is claimed
through a lock file, and every result row is appended to ``metrics_per_run.csv``
under a file lock as soon as its web is scored, so a stopped run resumes where it
stopped.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation import save_results

KEY_COLUMNS = ["model", "setting", "web_id", "split_seed", "fold"]  # one result row per key


# ---------------------------------------------------------------------------- job claims
def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim_job(lock_path: Path) -> bool:
    """Atomically claim a job; a lock left by a dead process is taken over."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            handle = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            content = lock_path.read_text().strip()
            if content == "done" or (content.isdigit() and _pid_alive(int(content))):
                return False
            lock_path.unlink(missing_ok=True)
            continue
        with os.fdopen(handle, "w") as lock_file:
            lock_file.write(str(os.getpid()))
        return True
    return False


def release_lock_for_retry(lock_path: Path) -> None:
    """Release a finished or stale lock for an explicitly requested retry."""
    if not lock_path.exists():
        return
    state = lock_path.read_text().strip()
    if state == "done":
        lock_path.unlink()
        return
    # A cancelled Modal container can leave a numeric PID lock on the shared
    # Volume.  PID values have no meaning in a later container, so an explicit
    # --retry-incomplete run reclaims it.  This helper is called only for jobs
    # already shown to have missing output rows; do not run concurrent retries.
    if state.isdigit():
        lock_path.unlink()
        return
    raise RuntimeError(f"cannot retry {lock_path.name}: it is claimed by process {state}")


# ---------------------------------------------------------------------------- result files
def result_group(setting: str) -> str:
    """Output folder stem: few-link rows of every level share one folder per held-out setting."""
    for prefix in ("web_few", "eco_few", "few"):
        if setting.startswith(f"{prefix}_"):
            return prefix
    return setting


def append_row(out_root: Path, tag: str, row: dict[str, Any]) -> None:
    """Append one result row to ``<out_root>/<setting group>_<tag>/metrics_per_run.csv``."""
    directory = out_root / f"{result_group(row['setting'])}_{tag}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "metrics_per_run.csv"
    with (directory / ".append.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
        fcntl.flock(lock, fcntl.LOCK_UN)


def completed_keys(out_root: Path, tag: str) -> set[tuple]:
    """Keys ``(model, setting, web_id, split_seed, fold)`` of every result row already on disk."""
    keys = set()
    for path in out_root.glob(f"*_{tag}/metrics_per_run.csv"):
        frame = pd.read_csv(path, on_bad_lines="skip")
        keys |= {
            (row.model, row.setting, int(row.web_id), int(row.split_seed), int(row.fold))
            for row in frame.itertuples()
        }
    return keys


def write_training_log(out_root: Path, tag: str, histories: list[dict[str, Any]]) -> None:
    """Merge this run's pretraining histories into ``training_log_<tag>.json`` (one entry per fold job)."""
    log_path = out_root / f"training_log_{tag}.json"
    with (out_root / ".training_log.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(log_path.read_text()) if log_path.exists() else []
        keyed = {(h["setting"], h["seed"], h["fold"]): h for h in previous + histories}
        ordered = sorted(keyed.values(), key=lambda h: (h["setting"], h["seed"], h["fold"]))
        log_path.write_text(json.dumps(ordered, indent=2))
        fcntl.flock(lock, fcntl.LOCK_UN)


def aggregate(out_root: Path, tag: str, config: dict[str, Any]) -> None:
    """Rebuild per-web, per-study, overall, and consolidated tables for every folder."""
    for directory in sorted(out_root.glob(f"*_{tag}")):
        path = directory / "metrics_per_run.csv"
        if not path.exists():
            continue
        results = pd.read_csv(path, on_bad_lines="skip").drop_duplicates(subset=KEY_COLUMNS, keep="last")
        save_results(results, directory)
        (directory / "config.json").write_text(
            json.dumps({**config, "result_settings": sorted(results.setting.unique())}, indent=2)
        )

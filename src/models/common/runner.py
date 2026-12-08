"""Fold-safe transfer evaluation shared by the M1, M3, M4, M5, and M6 runners.

One job is one ``(setting, split seed, fold)``. It pretrains on the fold's
training webs (early stopping on its validation studies), then scores every
test web zero-shot and after adaptation on that web's visible links. For
Setting 2 the same pretrained model is also scored with 0, 5, 20, or 50% of the
test web's links visible (Setting 4); the candidate set and positives stay the
canonical ones, as defined by ``src.evaluation``.

Several runner processes (for example one on the GPU and one on CPU cores) may
work on the same model at once: each job is claimed through a lock file, so the
processes share one queue, and every result row is appended under a file lock
as soon as its web is scored. Re-running a command resumes where it stopped.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.evaluation import build_cases, evaluate_case, save_results
from src.evaluation.protocol import REPO_ROOT, load_splits
from src.evaluation.scores import save_scores, score_path
from .adapter import make_transfer_scorer
from .checkpoints import upgrade_legacy_state_dict
from .graph import set_device
from .spec import ModelSpec, record_from_case
from .training import pretrain

VARIANTS = (("zero_shot", False), ("adapted", True))
# Setting 1 pretrains on the test webs' own pools, so its variants are not zero-shot.
SAME_WEB_NAMES = {"zero_shot": "pretrained", "adapted": "pretrained_adapted"}
KEY_COLUMNS = ["model", "setting", "web_id", "split_seed", "fold"]
SETTING_ORDER = {"same": 0, "web": 1, "study": 2, "eco": 3}  # largest jobs first
def variant_name(model_name: str, setting: str, suffix: str) -> str:
    """Result row name, e.g. ``M1_zero_shot`` (unseen test webs) or ``M1_pretrained`` (Setting 1)."""
    return f"{model_name}_{SAME_WEB_NAMES[suffix] if setting == 'same' else suffix}"


def load_spec(model_key: str) -> ModelSpec:
    if model_key.startswith("m1_train_"):  # M1 pretrained at one Setting 4 level, e.g. m1_train_f05
        return importlib.import_module("src.models.m1.training").level_spec(model_key.removeprefix("m1_train_"))
    if model_key.endswith("_gat"):  # m1_gat, m2_gat, m5_gat, m6_gat
        return importlib.import_module("src.models.ablation.gat").SPECS[model_key]
    if model_key == "ablation":  # variant from CS224W_ABLATION_VARIANT, read now rather than at first import
        ablation = importlib.import_module("src.models.ablation.training")
        return ablation.make_spec(ablation.variant_from_env())
    return importlib.import_module(f"src.models.{model_key}.training").SPEC


def scored_levels(spec: ModelSpec, levels: list[str]) -> list[str | None]:
    """Levels a job scores: the pool and the requested Setting 4 levels, or only the level a model was pretrained at."""
    trained_level = getattr(spec.config, "visible_level", None)
    return [trained_level] if trained_level else [None, *levels]


LEVEL_PREFIXES = {"study": "few", "web": "web_few", "eco": "eco_few"}  # Setting 4 rows of each held-out setting


def level_setting(setting: str, level: str | None) -> str:
    """Row setting of a Setting 4 level: ``few_f05`` (study, as before), ``web_few_f05`` or ``eco_few_f05``."""
    return setting if level is None else f"{LEVEL_PREFIXES[setting]}_{level}"


def result_group(setting: str) -> str:
    """Output folder stem: few-link rows of every level share one folder per held-out setting."""
    for prefix in ("web_few", "eco_few", "few"):
        if setting.startswith(f"{prefix}_"):
            return prefix
    return setting


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--settings", nargs="+", choices=("same", "web", "study", "eco"), default=["study", "eco"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--folds", type=int, nargs="+", help="default: every fold of each setting")
    parser.add_argument(
        "--visible-levels",
        nargs="*",
        choices=("f00", "f05", "f20", "f50"),
        default=[],
        help="Setting 4 levels, scored with the checkpoints of each held-out setting (web, study, eco)",
    )
    parser.add_argument("--web-ids", type=int, nargs="+")
    parser.add_argument("--steps", type=int, help="override the pretraining step budget")
    parser.add_argument("--adaptation-steps", type=int, help="override the adaptation steps")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    parser.add_argument("--device", default="cpu", help="cpu, mps, or cuda")
    parser.add_argument("--out", type=Path, required=True, help="e.g. results/m3")
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--aggregate-only", action="store_true", help="only rebuild the summary tables")
    parser.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="run only folds missing result rows, even if an earlier partial run marked their checkpoint done",
    )
    parser.add_argument(
        "--save-scores",
        action="store_true",
        help="save candidate logits under results/scores (backfills finished rows without adding new rows)",
    )
    return parser.parse_args()


def _with_overrides(spec: ModelSpec, steps: int | None, adaptation_steps: int | None) -> ModelSpec:
    changes = {}
    if steps is not None:
        changes["steps"] = steps
    if adaptation_steps is not None:
        changes["adapt_steps"] = adaptation_steps
    if not changes:
        return spec
    return dataclasses.replace(spec, config=dataclasses.replace(spec.config, **changes))


def _fingerprint(spec: ModelSpec) -> dict[str, Any]:
    return {"config": dataclasses.asdict(spec.config), "hyperparameters": spec.hyperparameters}


def _context_fingerprint(context: Any) -> Any:
    """Checkpoint-relevant fold context, e.g. M6's exact taxon vocabularies."""
    if context is None:
        return None
    return dataclasses.asdict(context) if dataclasses.is_dataclass(context) else context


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


# ---------------------------------------------------------------------------- results files
def _append_row(out_root: Path, tag: str, row: dict[str, Any]) -> None:
    directory = out_root / f"{result_group(row['setting'])}_{tag}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "metrics_per_run.csv"
    with (directory / ".append.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
        fcntl.flock(lock, fcntl.LOCK_UN)


def _completed_keys(out_root: Path, tag: str) -> set[tuple]:
    keys = set()
    for path in out_root.glob(f"*_{tag}/metrics_per_run.csv"):
        frame = pd.read_csv(path, on_bad_lines="skip")
        keys |= {
            (row.model, row.setting, int(row.web_id), int(row.split_seed), int(row.fold))
            for row in frame.itertuples()
        }
    return keys


def _missing_result_keys(
    spec: ModelSpec,
    setting: str,
    seed: int,
    fold: int,
    levels: list[str],
    web_ids: list[int] | None,
    completed: set[tuple],
) -> set[tuple]:
    """Expected evaluator rows absent from disk for one fold job."""
    missing: set[tuple] = set()
    variants = [(suffix, adapted) for suffix, adapted in VARIANTS if spec.adapts or not adapted]
    for level in [None, *levels]:
        row_setting = level_setting(setting, level)
        cases = build_cases(setting, seed=seed, fold=fold, split="test", visible_level=level, web_ids=web_ids)
        for case in cases:
            for suffix, _ in variants:
                key = (variant_name(spec.name, row_setting, suffix), row_setting, case.web_id, seed, fold)
                if key not in completed:
                    missing.add(key)
    return missing


def _release_completed_lock_for_retry(lock_path: Path) -> None:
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


def _unseen_pool(case: Any) -> np.ndarray:
    """Pool links of a Setting 4 case that are not visible at its level."""
    visible = set(map(tuple, case.visible.tolist()))
    unseen = [pair for pair in map(tuple, case.pool.tolist()) if pair not in visible]
    return np.asarray(unseen, dtype=int).reshape(-1, 2)


def _release_device_cache(device: str) -> None:
    """Return cached GPU blocks to the system (MPS allocations count as wired memory)."""
    if device == "mps":
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()


def run_job(
    model_key: str,
    setting: str,
    seed: int,
    fold: int,
    levels: list[str],
    web_ids: list[int] | None,
    steps: int | None,
    adaptation_steps: int | None,
    out_root: str,
    tag: str,
    threads: int,
    device: str,
    save: bool = False,
) -> dict[str, Any] | None:
    """Claim, pretrain (or reload), and evaluate one fold job; ``None`` if taken."""
    out_path = Path(out_root)
    checkpoint_dir = REPO_ROOT / "results" / "checkpoints" / model_key / tag
    lock_path = checkpoint_dir / ("locks_scores" if save else "locks") / f"{setting}_seed{seed}_fold{fold}.lock"
    if not claim_job(lock_path):
        return None
    try:
        torch.set_num_threads(threads)
        set_device(device)
        spec = _with_overrides(load_spec(model_key), steps, adaptation_steps)
        if spec.fixed_split and setting == "same":
            # Setting 1 trains on the test webs themselves: their hidden links are the test positives.
            raise ValueError(f"{spec.name} trains on fixed hidden links and cannot run Setting 1 without leakage")
        trained_level = getattr(spec.config, "visible_level", None)
        train_cases = build_cases(setting, seed=seed, fold=fold, split="train")
        val_cases = build_cases(setting, seed=seed, fold=fold, split="val", visible_level=trained_level)
        # Context can contain learned lookup tables (M6 taxonomy embeddings),
        # so it is derived from training webs only rather than validation data.
        context = spec.make_context(train_cases)
        build_graph = spec.make_graph_builder(context)

        # Seeded initial weights, so a retrained fold is reproducible (offset keeps it apart from the training seed).
        torch.manual_seed(spec.model_seed + 100 * fold + seed + 7_919)
        model = spec.make_model(context).to(device)
        path = checkpoint_dir / f"{setting}_seed{seed}_fold{fold}.pt"
        fingerprint = _fingerprint(spec)
        if context is not None:  # only models with a fold context (M6); keeps the saved M1/M2/M5 fingerprints valid
            fingerprint["context"] = _context_fingerprint(context)
        saved = torch.load(path, weights_only=False, map_location="cpu") if path.exists() else None
        if saved is not None and saved["fingerprint"] == fingerprint:
            model.load_state_dict(upgrade_legacy_state_dict(saved["state_dict"], model))
            history = saved["history"]
        else:
            training_webs = [record_from_case(case, fixed_split=spec.fixed_split) for case in train_cases]
            validation = [(record_from_case(case), case.visible, case.hidden) for case in val_cases]
            pretrain_config = spec.config
            if trained_level:
                # Validation webs at the trained level: every link that is not visible is a target.
                validation = [
                    (record_from_case(case), case.visible, np.concatenate([_unseen_pool(case), case.hidden]))
                    for case in val_cases
                ]
                pretrain_config = dataclasses.replace(spec.config, hide_fraction=spec.config.pretrain_hide_fraction)
            model, history = pretrain(
                model,
                training_webs,
                validation,
                build_graph,
                pretrain_config,
                seed=spec.model_seed + 100 * fold + seed,
            )
            state = {key: value.cpu() for key, value in model.state_dict().items()}
            torch.save({"state_dict": state, "history": history, "fingerprint": fingerprint}, path)
        _release_device_cache(device)
        history = {**history, "setting": setting, "seed": seed, "fold": fold, "device": device}

        variants = [(suffix, adapted) for suffix, adapted in VARIANTS if spec.adapts or not adapted]
        scorers = {
            suffix: make_transfer_scorer(spec, model, context, adapt=adapted, model_seed=spec.model_seed + 1)
            for suffix, adapted in variants
        }
        completed = _completed_keys(out_path, tag)
        relative_ap: dict[str, list[float]] = {}
        started = time.time()
        for level in scored_levels(spec, levels):
            cases = build_cases(setting, seed=seed, fold=fold, split="test", visible_level=level, web_ids=web_ids)
            row_setting = level_setting(setting, level)
            for case in cases:
                for suffix, _ in variants:
                    name = variant_name(spec.name, row_setting, suffix)
                    done = (name, row_setting, case.web_id, seed, fold) in completed
                    scores_file = score_path(model_key, tag, row_setting, name, case.web_id, seed)
                    if done and (not save or scores_file.exists()):
                        continue
                    if done:  # backfill scores of a finished row
                        save_scores(scores_file, scorers[suffix](case.scorer_input())[case.candidates])
                        continue
                    captured: dict[str, np.ndarray] = {}

                    def capture(model_input: dict[str, Any], scorer=scorers[suffix]) -> np.ndarray:
                        captured["scores"] = scorer(model_input)
                        return captured["scores"]

                    row = evaluate_case(name, case, capture)
                    row["setting"] = row_setting
                    if save:
                        save_scores(scores_file, captured["scores"][case.candidates])
                    _append_row(out_path, tag, row)
                    _release_device_cache(device)
                    if level is None:
                        relative_ap.setdefault(name, []).append(row["relative_ap"])
        history["evaluation_seconds"] = round(time.time() - started, 1)
        history["mean_relative_ap"] = {name: round(sum(v) / len(v), 2) for name, v in relative_ap.items()}
        lock_path.write_text("done")
        return history
    except BaseException:
        lock_path.unlink(missing_ok=True)
        raise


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


def main(model_key: str, description: str) -> None:
    args = parse_args(description)
    if args.workers < 1 or args.threads < 1:
        raise ValueError("workers and threads must be positive")
    spec = _with_overrides(load_spec(model_key), args.steps, args.adaptation_steps)

    out_root = (REPO_ROOT / args.out).resolve()
    # A mounted Modal Volume resolves outside the container's checkout even
    # when it is mounted at ``<repo>/results``.  Keep the local guard by
    # default, and allow only the Modal wrapper to opt in explicitly.
    mounted_results = os.environ.get("CS224W_ALLOW_MOUNTED_RESULTS") == "1"
    if REPO_ROOT not in out_root.parents and not mounted_results:
        raise ValueError("--out must be inside the repository")
    out_root.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = REPO_ROOT / "results" / "checkpoints" / model_key / args.tag

    config = {
        "model": spec.name,
        "description": spec.description,
        "models": sorted({variant_name(spec.name, setting, suffix) for setting in args.settings for suffix, adapted in VARIANTS if spec.adapts or not adapted}),
        "split_source": "data/processed/splits.pkl",
        "pretraining": "fold training webs only (their 80% pool); early stopping on the fold's validation studies",
        "adaptation": "a copy fine-tuned on the test web's visible links only; skipped below min_adapt_links",
        "settings_requested": args.settings,
        "visible_levels_requested": args.visible_levels,
        "seeds": args.seeds,
        "folds": args.folds or "all",
        "requested_web_ids": args.web_ids or "all",
        "training": dataclasses.asdict(spec.config),
        "hyperparameters": spec.hyperparameters,
        "checkpoints": str(checkpoint_dir.relative_to(REPO_ROOT)),
    }
    if args.aggregate_only:
        aggregate(out_root, args.tag, config)
        return

    splits = load_splits()
    jobs = []
    for setting in sorted(args.settings, key=SETTING_ORDER.get):
        for seed in args.seeds:
            fold_count = len(splits["folds"][setting][seed])
            for fold in args.folds if args.folds is not None else range(fold_count):
                if fold < fold_count:
                    jobs.append((setting, seed, fold, args.visible_levels if setting != "same" else []))
    if args.retry_incomplete:
        completed = _completed_keys(out_root, args.tag)
        incomplete_jobs = []
        for setting, seed, fold, levels in jobs:
            missing = _missing_result_keys(spec, setting, seed, fold, levels, args.web_ids, completed)
            if not missing:
                continue
            lock_path = checkpoint_dir / "locks" / f"{setting}_seed{seed}_fold{fold}.lock"
            _release_completed_lock_for_retry(lock_path)
            incomplete_jobs.append((setting, seed, fold, levels))
        jobs = incomplete_jobs
    print(f"{spec.name} on {args.device}: {len(jobs)} fold jobs in the queue", flush=True)

    histories, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_job, model_key, setting, seed, fold, levels, args.web_ids, args.steps,
                args.adaptation_steps, str(out_root), args.tag, args.threads, args.device, args.save_scores,
            ): (setting, seed, fold)
            for setting, seed, fold, levels in jobs
        }
        for future in as_completed(futures):
            setting, seed, fold = futures[future]
            try:
                history = future.result()
            except Exception as error:
                failures.append({"setting": setting, "split_seed": seed, "fold": fold, "error": repr(error)})
                print(f"FAILED setting={setting} seed={seed} fold={fold}: {error!r}", file=sys.stderr, flush=True)
                continue
            if history is None:
                continue
            histories.append(history)
            print(
                f"OK setting={setting} seed={seed} fold={fold} device={args.device} "
                f"best_step={history.get('best_step')} val_AP={history.get('best_val_ap')} "
                f"pretrain_s={history.get('seconds')} eval_s={history.get('evaluation_seconds')} "
                f"mean_relative_AP={history.get('mean_relative_ap')}",
                flush=True,
            )

    log_path = out_root / f"training_log_{args.tag}.json"
    with (out_root / ".training_log.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(log_path.read_text()) if log_path.exists() else []
        keyed = {(h["setting"], h["seed"], h["fold"]): h for h in previous + histories}
        log_path.write_text(json.dumps(sorted(keyed.values(), key=lambda h: (h["setting"], h["seed"], h["fold"])), indent=2))
        fcntl.flock(lock, fcntl.LOCK_UN)
    aggregate(out_root, args.tag, config)
    if failures:
        pd.DataFrame(failures).to_csv(out_root / f"failures_{args.tag}_{os.getpid()}.csv", index=False)
        raise SystemExit(f"{len(failures)} fold job(s) failed")


def configure_threads() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

#!/usr/bin/env python3
"""Group few-shot: does training on a few webs of a new study or ecosystem help, and does pretraining?

A group is the test webs of one held-out fold: Setting 1.5 folds 0-7 (random webs),
Setting 2 folds 0-2 (one study each) and Setting 3 folds 0-4 (one ecosystem each).
For each (group, split seed) we draw an ordered list C of 8 webs (``fewshot_sets``).
The training set of size k is C[:k] (k = 1, 2, 4, 8). Every other web of the group is
the evaluation set E, the same for every k.

Arms, each scored on E zero-shot (``_zs``) and after M1's per-web adaptation (``_ad``):

    PT    k = 0: the fold's M1 checkpoint as it is (reproduces M1's rows)
    S1    k = 0: the Setting 1 M1 checkpoint of the split seed (it saw the pools of all webs, E included)
    PTFT  the fold checkpoint trained further on C[:k], lr 5e-4
    S1FT  the Setting 1 checkpoint trained further on C[:k], lr 5e-4
    SC    a fresh M1 trained on C[:k] only, lr 2e-3

A trained arm is one run of M1's masked-link steps on the pools (visible 80%) of
C[:k], one web per step drawn uniformly, scored after 300 and 1500 steps. PTFT,
S1FT and SC use the same training seed, so they see the same steps. Hidden test
links and E webs never enter training.

Rows go to ``<out>/{web,study,eco}_<tag>/metrics_per_run.csv``. Next to them go the
sets (``fewshot_sets_<tag>.json``), the mean AP over E per arm and k
(``summary_<tag>.csv``), and a check that PT and S1 reproduce M1's rows
(``reproduction_check_<tag>.csv``). Re-running skips rows already on disk.

Example::

    python scripts/ablations/group_fewshot.py --workers 8
    python scripts/ablations/group_fewshot.py --groups eco_fold3 --seeds 0 --arms PT SC
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import repeat, zip_longest
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.evaluation import build_cases, evaluate_case  # noqa: E402
from src.evaluation.protocol import load_splits, load_web_index  # noqa: E402
from src.models.common.adapter import make_transfer_scorer  # noqa: E402
from src.models.common.graph import set_device  # noqa: E402
from src.models.common.checkpoints import upgrade_legacy_state_dict  # noqa: E402
from src.models.common.results_io import aggregate, append_row, completed_keys  # noqa: E402
from src.models.common.runner import _fingerprint, load_spec  # noqa: E402
from src.models.common.spec import ModelSpec, record_from_case  # noqa: E402
from src.models.common.training import training_step  # noqa: E402

GROUPS = {  # group -> the (setting, fold) whose test webs it is
    **{f"web_fold{fold}": ("web", fold) for fold in range(8)},
    **{f"study_fold{fold}": ("study", fold) for fold in range(3)},
    **{f"eco_fold{fold}": ("eco", fold) for fold in range(5)},
}
ARMS = ("PT", "PTFT", "SC", "S1", "S1FT")
KS = (1, 2, 4, 8)  # training-set sizes of the trained arms; PT and S1 are k = 0
STEPS = (300, 1500)  # one training run, scored after each
LEARNING_RATES = {"PTFT": 5e-4, "S1FT": 5e-4, "SC": 2e-3}
CANDIDATES = 8
CHECKPOINTS = {"same": "v1", "web": "retrain", "study": "v1", "eco": "v1"}  # the v1 S1.5 ones were lost
M1_ROWS = {  # M1's rows of those checkpoints, which PT and S1 reproduce
    "same": "results/m1/same_v1",
    "web": "results/setting4/m1/web_retrain",
    "study": "results/m1/study_v1",
    "eco": "results/m1/eco_v1",
}
ARM_ORDER = ["GFS_PT", "GFS_PTFT", "GFS_PTFT1500", "GFS_SC300", "GFS_SC1500", "GFS_S1", "GFS_S1FT", "GFS_S1FT1500"]
CONFIG = {
    "description": "group few-shot: fold or Setting 1 M1 checkpoint trained on C[:k] vs M1 from scratch, scored on E",
    "steps": STEPS,
    "learning_rates": LEARNING_RATES,
    "per_web_adaptation": "M1's (100 steps at lr 5e-4 on the web's pool), model_seed 50_001 + split seed",
    "sets": "fewshot_sets, rng default_rng([seed, fold, 41]); see fewshot_sets_<tag>.json",
    "scratch_init_seed": "80000 + 1000 * seed + 10 * fold + k",
    "train_seed": "90000 + 1000 * seed + 10 * fold + k (PTFT, S1FT and SC alike)",
    "checkpoints": {setting: f"results/checkpoints/m1/{tag} (read only)" for setting, tag in CHECKPOINTS.items()},
}


class Job(NamedTuple):
    group: str
    seed: int
    arm: str
    k: int  # 0 for PT and S1

    def __str__(self) -> str:
        return f"{self.group}_seed{self.seed}_{self.arm}_k{self.k}"


# ---------------------------------------------------------------------------- sets
@cache
def web_index() -> pd.DataFrame:
    return load_web_index().set_index("web_id")


@cache
def web_studies(group: str, seed: int) -> dict[int, str]:
    """Test webs of the group's fold at this split seed (Setting 1.5 draws them per seed) -> study."""
    setting, fold = GROUPS[group]
    test = sorted(int(web_id) for web_id in load_splits()["folds"][setting][seed][fold]["test"])
    return {web_id: web_index().study[web_id] for web_id in test}


@cache
def group_label(group: str) -> str:
    """The group's study (Setting 2) or ecosystem (Setting 3); Setting 1.5 groups are random webs."""
    setting, _ = GROUPS[group]
    if setting == "web":
        return "random webs"
    column = "study" if setting == "study" else "ecosystem"
    return " / ".join(sorted(web_index().loc[list(web_studies(group, 0)), column].unique()))


def fewshot_sets(studies: dict[int, str], seed: int, fold: int) -> tuple[list[int], list[int]]:
    """Ordered training candidates C and evaluation webs E of one group.

    The webs of each study are shuffled and the studies put in a random order. C
    takes one web per study per round, so every C[:k] spans as many studies as it
    can. A study gives at most half of its webs to C, so every study stays in E.
    """
    rng = np.random.default_rng([seed, fold, 41])
    names = sorted(set(studies.values()))
    shuffled = [rng.permutation(sorted(web for web, study in studies.items() if study == name)) for name in names]
    halves = [shuffled[index][: len(shuffled[index]) // 2] for index in rng.permutation(len(names))]
    candidates = [int(web_id) for round_ in zip_longest(*halves) for web_id in round_ if web_id is not None]
    if len(candidates) < CANDIDATES:
        raise ValueError(f"too few webs for {CANDIDATES} candidates")
    candidates = candidates[:CANDIDATES]
    return candidates, sorted(set(studies) - set(candidates))


def sets_record(group: str, seed: int) -> dict:
    setting, fold = GROUPS[group]
    studies = web_studies(group, seed)
    candidates, eval_ids = fewshot_sets(studies, seed, fold)
    return {
        "group": group,
        "group_label": group_label(group),
        "setting": setting,
        "fold": fold,
        "split_seed": seed,
        "rng": [seed, fold, 41],
        "candidates": candidates,
        "candidate_studies": [studies[web_id] for web_id in candidates],
        "train_sets": {str(k): candidates[:k] for k in (0, *KS)},
        "eval_web_ids": eval_ids,
        "eval_set_size": len(eval_ids),
        "eval_studies": len({studies[web_id] for web_id in eval_ids}),
    }


def model_stem(arm: str, k: int, steps: int) -> str:
    """GFS_PT, GFS_S1; GFS_PTFT_k4 (300 steps), GFS_PTFT1500_k4, GFS_SC300_k4, GFS_SC1500_k4, ..."""
    if k == 0:
        return f"GFS_{arm}"
    return f"GFS_{arm}{'' if arm != 'SC' and steps == STEPS[0] else steps}_k{k}"


def row_keys(job: Job) -> set[tuple]:
    """Keys (model, setting, web_id, split_seed, fold) of every row one job writes."""
    setting, fold = GROUPS[job.group]
    _, eval_ids = fewshot_sets(web_studies(job.group, job.seed), job.seed, fold)
    stems = {model_stem(job.arm, job.k, steps) for steps in STEPS}
    names = [f"{stem}_{variant}" for stem in stems for variant in ("zs", "ad")]
    return {(name, setting, web_id, job.seed, fold) for name in names for web_id in eval_ids}


# ---------------------------------------------------------------------------- models
def load_checkpoint(spec: ModelSpec, setting: str, fold: int, seed: int) -> torch.nn.Module:
    """A saved M1 checkpoint, only read; one trained with another spec raises."""
    path = REPO_ROOT / "results/checkpoints/m1" / CHECKPOINTS[setting] / f"{setting}_seed{seed}_fold{fold}.pt"
    saved = torch.load(path, weights_only=False, map_location="cpu")
    if saved.get("fingerprint") != _fingerprint(spec):
        raise RuntimeError(f"{path} was trained with a different spec than M1")
    model = spec.make_model(None)
    model.load_state_dict(upgrade_legacy_state_dict(saved["state_dict"], model))
    return model


def train(spec: ModelSpec, model: torch.nn.Module, webs: list, learning_rate: float, seed: int) -> dict[int, dict]:
    """M1's masked-link steps, one web per step drawn uniformly, no validation; weights after each of STEPS."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 11])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=spec.config.weight_decay)
    build_graph = spec.make_graph_builder(None)
    snapshots = {}
    for step in range(1, max(STEPS) + 1):
        web = webs[int(rng.choice(len(webs)))]
        training_step(model, optimizer, web, build_graph, spec.config, rng, spec.config.batch_consumers)
        if step in STEPS:
            snapshots[step] = copy.deepcopy(model.state_dict())
    return snapshots


def run_job(job: Job, out_root: Path, tag: str) -> dict:
    """Load or train one job's model and score it on E, zero-shot and adapted."""
    missing = row_keys(job) - completed_keys(out_root, tag)
    if not missing:
        return {"job": str(job), "rows": 0}
    torch.set_num_threads(1)
    set_device("cpu")
    setting, fold = GROUPS[job.group]
    candidates, eval_ids = fewshot_sets(web_studies(job.group, job.seed), job.seed, fold)
    cases = {case.web_id: case for case in build_cases(setting, seed=job.seed, fold=fold, split="test")}
    spec = load_spec("m1")
    started = time.time()
    if job.arm == "SC":
        torch.manual_seed(80_000 + 1000 * job.seed + 10 * fold + job.k)
        model = spec.make_model(None)
    else:  # PT and PTFT start from the group's fold checkpoint, S1 and S1FT from Setting 1's
        model = load_checkpoint(spec, *(("same", 0) if job.arm.startswith("S1") else (setting, fold)), job.seed)
    if job.k == 0:
        states = {0: model.state_dict()}
    else:  # only the pools of C[:k], never an E web or a hidden link
        webs = [record_from_case(cases[web_id]) for web_id in candidates[: job.k]]
        states = train(spec, model, webs, LEARNING_RATES[job.arm], seed=90_000 + 1000 * job.seed + 10 * fold + job.k)
    train_seconds = time.time() - started

    rows = 0
    for steps, state in states.items():
        model.load_state_dict(state)
        stem = model_stem(job.arm, job.k, steps)
        for variant, adapted in (("zs", False), ("ad", True)):
            scorer = make_transfer_scorer(spec, model, None, adapt=adapted, model_seed=spec.model_seed + 1)
            for web_id in eval_ids:
                if (f"{stem}_{variant}", setting, web_id, job.seed, fold) not in missing:
                    continue
                row = evaluate_case(f"{stem}_{variant}", cases[web_id], scorer)
                row.update(group=job.group, group_label=group_label(job.group), k=job.k, eval_set_size=len(eval_ids))
                row.update(arm=stem.rsplit("_k", 1)[0], variant=variant, train_steps=steps)
                append_row(out_root, tag, row)
                rows += 1
    seconds = round(time.time() - started, 1)
    return {"job": str(job), "rows": rows, "train_seconds": round(train_seconds, 1), "seconds": seconds}


# ---------------------------------------------------------------------------- tables
def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean AP over E per (group, model): web-level and study-level within the group, then over seeds."""
    keys = ["setting", "group", "group_label", "arm", "variant", "k", "train_steps", "model"]
    per_seed = results.groupby([*keys, "split_seed"], dropna=False).agg(
        web_ap=("ap", "mean"), n_webs=("web_id", "nunique"), eval_set_size=("eval_set_size", "first")
    )
    per_study = results.groupby([*keys, "split_seed", "study"], dropna=False).ap.mean()
    per_study = per_study.groupby(level=[*keys, "split_seed"])
    per_seed = per_seed.assign(study_ap=per_study.mean(), n_studies=per_study.size()).reset_index()
    summary = per_seed.groupby(keys, dropna=False).agg(
        web_ap=("web_ap", "mean"),
        study_ap=("study_ap", "mean"),
        n_seeds=("split_seed", "nunique"),
        n_webs=("n_webs", "mean"),
        eval_set_size=("eval_set_size", "mean"),
        n_studies=("n_studies", "mean"),
    ).reset_index()
    pretrained_rows = summary[summary.arm == "GFS_PT"].set_index(["group", "variant"])
    base = pretrained_rows.reindex(pd.MultiIndex.from_frame(summary[["group", "variant"]]))
    for column in ("web_ap", "study_ap"):
        summary[f"{column}_vs_pt"] = summary[column] - base[column].to_numpy()
    summary["_order"] = summary.arm.map({arm: index for index, arm in enumerate(ARM_ORDER)}).fillna(len(ARM_ORDER))
    return summary.sort_values(["setting", "group", "variant", "_order", "k"]).drop(columns="_order")


def reproduction_check(results: pd.DataFrame) -> pd.DataFrame:
    """PT rows against M1's rows of the same fold checkpoint, S1 rows against Setting 1's of the same (seed, web)."""
    checks = []
    for stem, names in (
        ("GFS_PT", {"zs": "M1_zero_shot", "ad": "M1_adapted"}),
        ("GFS_S1", {"zs": "M1_pretrained", "ad": "M1_pretrained_adapted"}),
    ):
        for setting in sorted(results.setting.unique()):
            source = "same" if stem == "GFS_S1" else setting
            keys = ["split_seed", "web_id"] if stem == "GFS_S1" else ["setting", "fold", "split_seed", "web_id"]
            m1_rows = pd.read_csv(REPO_ROOT / M1_ROWS[source] / "metrics_per_run.csv")
            for variant, m1_name in names.items():
                ours = results[(results.setting == setting) & (results.model == f"{stem}_{variant}")]
                if ours.empty:
                    continue
                matched = ours.merge(m1_rows[m1_rows.model == m1_name], on=keys, suffixes=("", "_m1"))
                counts = ["num_candidates", "num_hidden_links", "num_visible_links"]
                checks.append(
                    {
                        "setting": setting,
                        "model": f"{stem}_{variant}",
                        "committed_model": m1_name,
                        "reference": M1_ROWS[source],
                        "rows": len(ours),
                        "matched": len(matched),
                        "max_abs_ap_diff": float((matched.ap - matched.ap_m1).abs().max()),
                        "max_abs_auc_diff": float((matched.roc_auc - matched.roc_auc_m1).abs().max()),
                        "counts_equal": bool(all((matched[count] == matched[f"{count}_m1"]).all() for count in counts)),
                    }
                )
    return pd.DataFrame(checks)


def write_tables(out_root: Path, tag: str) -> None:
    """Rebuild the per-folder tables, the summary, the reproduction check, and the sets file."""
    aggregate(out_root, tag, CONFIG)  # also drops duplicate rows
    paths = sorted(out_root.glob(f"*_{tag}/metrics_per_run.csv"))
    if not paths:
        return
    results = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    summary = summarize(results)
    summary.to_csv(out_root / f"summary_{tag}.csv", index=False)
    check = reproduction_check(results)
    check.to_csv(out_root / f"reproduction_check_{tag}.csv", index=False)
    pairs = sorted({(group, int(seed)) for group, seed in zip(results.group, results.split_seed)})
    (out_root / f"fewshot_sets_{tag}.json").write_text(json.dumps([sets_record(*pair) for pair in pairs], indent=2))
    table = summary.pivot_table(index=["group", "arm", "variant"], columns="k", values="study_ap")
    print("study-level mean AP over E:\n" + table.to_string(float_format="{:.4f}".format, na_rep="-"))
    print("\nGFS_PT and GFS_S1 against M1's rows:\n" + check.to_string(index=False), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", nargs="+", choices=list(GROUPS), default=list(GROUPS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--workers", type=int, default=4, help="parallel jobs, one torch thread each")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/ablations/group_fewshot")
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--aggregate-only", action="store_true", help="only rebuild the tables")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        done = completed_keys(args.out, args.tag)
        jobs = [
            Job(group, seed, arm, k)
            for group in args.groups
            for seed in args.seeds
            for arm in args.arms
            for k in ((0,) if arm in ("PT", "S1") else KS)
        ]
        pending = [job for job in jobs if row_keys(job) - done]
        print(f"{len(jobs)} jobs, {len(pending)} pending, {args.workers} workers", flush=True)
        with ProcessPoolExecutor(args.workers) as pool, (args.out / f"jobs_{args.tag}.jsonl").open("a") as log:
            for count, record in enumerate(pool.map(run_job, pending, repeat(args.out), repeat(args.tag)), start=1):
                log.write(json.dumps({**record, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
                log.flush()
                print(f"[{count}/{len(pending)}] {record}", flush=True)
    write_tables(args.out, args.tag)


if __name__ == "__main__":
    main()

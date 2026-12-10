# Can One Graph Model Complete a Food Web It Has Never Seen?

Stanford CS224W course project by Karthikeya Battepati, Harsh Vora and Akansh Agrawal.

A food web is a directed graph in which species are nodes and an edge from prey to consumer means the consumer eats
the prey. Field surveys always miss some of these links, so link prediction is a natural way to fill the gaps. We hide
20% of the known links of each web and ask a model to rank them above every other species pair. The question we study
is whether a graph neural network trained on other food webs can do this for a web it has never seen, and how much a
short round of training on the new web's own known links helps. The models are written in PyTorch and PyTorch
Geometric.

We use 290 food webs from 23 studies and 5 ecosystems, released by Van Kleunen et al. (2026) on Zenodo (record
18026669). Both the release and our processed files are in `data/`, so nothing needs to be downloaded.

## Getting started

```bash
pip install -r requirements.txt   # Python 3.10+, with torch and torch-geometric
python scripts/audit_splits.py    # checks every saved split (a few seconds)
python -m pytest tests -q         # about 30 s
# a small demo: M1 on one fold of the ecosystem-held-out setting with 50 pretraining steps
python scripts/run_m1_evaluation.py --settings eco --seeds 0 --folds 3 --steps 50 --workers 1 --tag demo --out results/m1_demo
```

## What is in the repository

```
data/          the Zenodo release (raw_zenodo/) and our processed webs and splits (processed/)
notebooks/     data_loader.ipynb builds every split; metrics.ipynb walks through the metrics
src/
  evaluation/  the shared evaluation: test cases, candidate pairs and metrics
  models/      common/ holds the shared GNN code (inputs, PyG layers, training loop, runner);
               m0, m1, m2, m5 and m6 each hold one model; ablation/ holds the ablations and attention variants
  baselines/   b1 is the published random forest for food webs and our pooled version of it; b2 is a subgraph GNN
scripts/       one command-line entry point per experiment
tests/         unit tests
results/       the result tables behind the report, summarised in results/RESULTS_OVERVIEW.md
```

## How the code works

The notebook `notebooks/data_loader.ipynb` splits each web's links into a visible pool (80%) and hidden test links
(20%) for three split seeds, and builds the folds for every setting. The settings differ only in which webs a model may
train on. In Setting 1 it trains on every web, including the test web's own visible links. In Settings 1.5, 2 and 3 it
never sees the test web, and in Settings 2 and 3 it also never sees the test web's study or ecosystem. Setting 4 reuses
these trained models but shows them only 0, 5, 20 or 50% of the test web's links.

`src/evaluation/protocol.py` turns each test web into an evaluation case. A model only sees the species, their traits
and the visible links, and must score every candidate pair; the hidden links stay inside the case. The evaluator then
computes average precision, relative AP (AP divided by the share of hidden links, so a random ranking scores about 1)
and ROC-AUC. Scores are averaged over seeds, then over the webs of a study, then over the 23 studies, so every study
counts the same.

`src/models/common/runner.py` drives the transfer models. For each setting, seed and fold it pretrains a model on the
training webs (or loads a saved checkpoint), scores every test web as is ("zero-shot"), then fine-tunes a copy for 100
steps on the test web's visible links and scores it again ("adapted"). Each model folder only describes what is
specific to that model in its `training.py`; the training loop and the PyG layers are shared.

## Running the experiments

Each script writes per-run rows and summary tables to its `--out` folder and resumes where it stopped. Fold
checkpoints go to `results/checkpoints/`, which is not committed. The main commands are:

```bash
# models trained on each web alone (Setting 1)
python scripts/run_m0_evaluation.py --all-webs --workers 8 --out results/m0/same_v1
python scripts/run_b1_evaluation.py --all-webs --workers 6 --out results/b1/same_v1
python scripts/run_b2_evaluation.py --all-webs --workers 6 --out results/b2/same_v1

# transfer models (Settings 1, 1.5, 2 and 3)
python scripts/run_m1_evaluation.py --settings same web study eco --workers 4 --out results/m1
python scripts/run_m2_evaluation.py --settings same web study eco --workers 4 --out results/m2
python scripts/run_m5_evaluation.py --settings web study eco --workers 1 --out results/m5
python scripts/run_m6_evaluation.py --settings same web study eco --workers 4 --out results/m6
python scripts/run_b1_vanilla_transfer_evaluation.py --settings web study eco --seeds 0 1 2 --workers 4 --out results/b1/vanilla_transfer_v1

# few visible links (Setting 4), ablations, attention variants and the group few-shot study
python scripts/run_m1_evaluation.py --settings study eco --visible-levels f00 f05 f20 f50 --retry-incomplete --out results/setting4/m1
python scripts/run_model_ablation_evaluation.py --variant m1_no_traits --settings study eco --tag v1_m1_no_traits --workers 4
python scripts/run_gat_ablation.py --model m1 --settings web --seeds 0 --out results/gat_ablation/m1
python scripts/ablations/group_fewshot.py --workers 8

# collect every result table into results/compiled_*.csv
python scripts/compile_results.py
```

M6 and the ablations can also run on a Modal GPU through `scripts/run_m6_modal.py` and
`scripts/run_model_ablation_modal.py`. If a run stopped after a checkpoint was saved, `--retry-incomplete` finishes
only the missing folds.

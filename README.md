# Can One Graph Model Complete a Food Web It Has Never Seen?

Stanford CS224W course project by Karthikeya Battepati, Harsh Vora and Akansh Agrawal.

A food web is a directed graph: species are nodes, and an edge `prey -> consumer` means "the consumer eats the prey".
Field data always misses some links. For every web we hide 20% of the known links and ask a model to rank them above
all other species pairs. Our question: can a graph neural network (GNN) that was trained on *other* food webs do this
for a web, a study or a whole ecosystem it has never seen (**zero-shot**)? And how much does a short training on the
new web's own known links help (**adaptation**)? The models are written in PyTorch and PyTorch Geometric (PyG).

Data: 290 food webs from 23 studies and 5 ecosystems, released by Van Kleunen et al. (2026) on Zenodo
(record 18026669). The release and our processed files are in `data/`, so nothing has to be downloaded.

## Quick start

```bash
pip install -r requirements.txt   # Python 3.10+, with torch and torch-geometric
python scripts/audit_splits.py    # checks every saved split (a few seconds)
python -m pytest tests -q         # about 30 s; slow integration tests run only with RUN_*_SMOKE=1
# a small demo: M1 on one fold of Setting 3 (land webs above ground held out), 50 pretraining steps; a separate tag keeps
# its checkpoint apart from the real ones
python scripts/run_m1_evaluation.py --settings eco --seeds 0 --folds 3 --steps 50 --workers 1 --tag demo --out results/m1_demo
```

## Repository layout

```
data/
  raw_zenodo/            the Zenodo release: one folder per web with its links and species traits
  processed/             foodwebs.pkl and splits.pkl, made by notebooks/data_loader.ipynb
notebooks/
  data_loader.ipynb      download, preprocessing and every split
  metrics.ipynb          first prototype of the evaluation (now src/evaluation/protocol.py)
src/
  evaluation/            the evaluation every model goes through: test cases, candidate pairs, metrics, tables
  models/
    common/              shared GNN code: inputs, PyG layers, training loop, runner (see its __init__.py)
    m0/ m1/ m2/ m5/ m6/  one folder per model: model.py (the network, where the model has its own) and
                         training.py (its ModelSpec: hyperparameters, how to build the model and its inputs;
                         for m0, the per-web fit)
    ablation/            M1/M2 input ablations (training.py) and the GAT variants (gat.py)
  baselines/
    b1/                  the published stacked random forest (upstream/) and our pooled versions for new webs
    b2/                  a SEAL-style subgraph GNN
scripts/                 one command-line entry point per experiment (see "Reproduce the results")
tests/                   unit tests
results/                 committed result tables; GNN fold checkpoints and saved scores are git-ignored (the pooled
                         B1 run keeps its fold forests and feature cache, about 670 MB, in results/b1/vanilla_transfer_v1/)
```

## How the pieces fit together

1. `notebooks/data_loader.ipynb` turns the raw webs into `data/processed/splits.pkl`: for every web and split seed,
   80% of its links are the **pool** (what a model may see) and 20% are **hidden** (the test positives), plus the
   folds of every setting.
2. `src/evaluation/protocol.py` (`build_cases`) makes one `EvaluationCase` per test web. A model only gets
   `case.scorer_input()`: the species, the visible links and the candidate pairs. The hidden links stay inside the case.
3. A model's scorer (`src/models/common/adapter.py`) returns a score for every candidate pair, and `evaluate_case`
   computes AP, relative AP and ROC-AUC for that web.
4. `src/models/common/runner.py` runs one job per (setting, split seed, fold): pretrain on the fold's training webs
   (or load the saved checkpoint), then score every test web. `results_io.py` appends each row to
   `<--out>/<setting>_<tag>/metrics_per_run.csv` (all Setting 4 levels of one held-out setting share `few_<tag>`,
   `web_few_<tag>` or `eco_few_<tag>`) and rebuilds the per-web, per-study and overall tables.

## Evaluation

- **Candidates** are all ordered pairs `(prey, consumer)` that are not a self pair and not in the web's 80% pool. The
  hidden links are the positives; every other candidate is a negative. Candidates and positives are the same in every
  setting, so all settings are scored on the same pairs.
- **Metrics** are computed per web: average precision (AP), **relative AP** = AP divided by the share of positives
  among the candidates (a random ranking scores about 1), and ROC-AUC.
- **Averaging**: over the 3 split seeds of a web, then over the webs of a study, then over the 23 studies. Studies
  differ a lot in size (one has 124 webs, ten have only one), so every study counts the same.

The settings differ in which webs a model may train on:

| Setting | `--settings` | Folds | Training webs for a test web | Test web seen in training? |
|---|---|---:|---|---|
| 1 | `same` | 1 | every web's pool, including the test web's | yes (its pool) |
| 1.5 | `web` | 8 | random other webs (about 228), validation 25 random webs; studies may be on both sides | no |
| 2 | `study` | 8 | webs of other studies; validation = whole other studies | no, nor its study |
| 3 | `eco` | 5 | webs of other ecosystems; validation = whole other studies | no, nor its ecosystem |
| 4 | `--visible-levels f00 f05 f20 f50` | as 1.5, 2, 3 | the checkpoints of Settings 2 and 3; for 1.5 a seeded retrain (tag `retrain`) | no; only 0, 5, 20 or 50% of all its links are visible |

In Settings 1.5, 2 and 3 every web is a test web exactly once per seed, so all settings are scored on the same 290 webs
and hidden links. In Setting 4 the visible links are a subset of the pool; the hidden links and the candidates stay the
same, so scores are comparable across levels. Setting 4 rows are named `web_few_f05` (Setting 1.5), `few_f05`
(Setting 2) and `eco_few_f05` (Setting 3). Per-web M0 and B1 also write `few_f05`/`f20`/`f50` rows; for them it is
the same web with fewer visible links (no transfer). Setting 1.5 folds are built by `web_folds` in
`notebooks/data_loader.ipynb`.

## How the GNN works (M0 and M1)

**Inputs** (`src/models/common/graph.py`). Every species `v` has 18 traits `x_v` (`src/models/common/data.py`):
log10 body mass (standardized), a "mass is missing" flag, 9 one-hot metabolic types and 7 one-hot movement types. A
trait that a web does not record is 0. The visible links are stored twice: as a PyG `edge_index` (row 0 = prey,
row 1 = consumer) and as a dense adjacency matrix for the pair features.

**The labelling trick.** M0 answers one question at a time: *which species does consumer `u` eat?* We add one input
column that is 1 for `u` and 0 for every other species: `h0(v|u) = ReLU(W [x_v, 1{v = u}])`. Without it, the state of
`v` would be the same whatever consumer we ask about. With it, three layers of message passing let `v` learn, for
example, that it is eaten by species that share prey with `u`. A batch of B consumers therefore needs B copies of the
node states, shape `(B, n, d)`. PyG layers take a 2-D node matrix, so `layers._flatten_queries` turns the B copies into
B disconnected graphs (the same layout as `torch_geometric.data.Batch`); no message crosses between consumers.

**Eq. 1, directed mean message passing** (`DirectedMeanLayer`, 3 layers):

```
h(v|u) <- Dropout(LayerNorm(h(v|u) + ReLU(W_self h(v|u) + W_prey · mean of h over the prey of v
                                                       + W_cons · mean of h over the consumers of v)))
```

Each `W · mean` is a PyG `SAGEConv(aggr="mean", root_weight=False, bias=False)`, one per direction (the second one runs
on the flipped `edge_index`). Prey and consumers get separate weights, because "what v eats" and "what eats v" mean
different things. This is what PyG's `DirGNNConv(SAGEConv)` computes (separate in/out weights plus a root weight),
without its alpha = 0.5 mixing; we write it out so that the residual, LayerNorm and dropout wrap it.

**Eq. 2, the pair decoder** (`PairDecoder`): `s(u, v) = MLP([h(v|u), x_u, x_v, log m_v - log m_u, z(u, v)])` scores
the link `v -> u`. `z(u, v)` are 8 pair features from the visible links (`graph.structural_pair_features`):

| Feature | Meaning |
|---|---|
| f0 | of the consumers whose diets look like u's, the share that eat v (diet overlap) |
| f1 | of the species that look like v (same consumers), the share that u eats |
| f7 | two-step paths: consumers that share prey with u and also eat v |
| f2 | reverse link: does v eat u? |
| f3 to f6 | log in- and out-degrees of u and v |

**Training** (`src/models/common/training.py`). Pretraining picks one training web per step, hides 20% of its visible
links and learns to find them again: binary cross-entropy over all non-visible pairs of the sampled consumers, with
the hidden links as positives (weighted 3x) and no negative sampling. Every 150 steps it scores the validation webs and
keeps the best weights (early stopping). **Adaptation** trains a copy of the model for 100 steps on the test web's
own visible links in the same way (skipped below 5 visible links). Each model reports two rows per test web:
`<Model>_zero_shot` (before adaptation) and `<Model>_adapted` (after). In Setting 1 the test webs' pools were part of
pretraining, so these rows are called `<Model>_pretrained` and `<Model>_pretrained_adapted`.

**PyG building blocks.** `SAGEConv` (mean messages of M0, M1, M2, M5, M6 and the ablations), `GATConv` (the attention
variants), `torch_geometric.utils.scatter` (M6's taxon-hub means), and `SimpleConv` plus `global_mean_pool` (B2). The
pair features and M2's trophic heights stay dense on purpose: they use every pair of species, not only visible links.

**Checkpoints from before the PyG layers.** The committed result tables were produced with equivalent dense layers
written by hand. `src/models/common/checkpoints.py` renames their saved weights, so those checkpoints load into the PyG
layers. Zero-shot scores match the old ones to about 1e-6; adapted rows can differ by up to about 1e-3 AP, because the
100 adaptation steps amplify float32 rounding. The v1 runs drew their initial weights without a per-job seed, so no
retrain reproduces them exactly (PyG's `SAGEConv` also draws its initial weights in a different order).
`results/pyg_matched/` compares the committed v1 rows with a seeded PyG retrain.

## Models

Each transfer model's folder holds `training.py` with the model's `ModelSpec` (hyperparameters, how to build the
network and its inputs, its seed). `runner.load_spec("<key>")` finds it; the shared training loop is in
`src/models/common/training.py`. M0 has no `ModelSpec`: `scripts/run_m0_evaluation.py` fits it per web
(`m0/training.py`, `m0/adapter.py`), and M1 reuses M0's network.

| ID | Key / folder | What it is |
|---|---|---|
| M0 | `src/models/m0/` | Eq. 1 encoder (directed message passing with the consumer flagged) + Eq. 2 pair decoder. `M0_per_web` trains it on each test web's visible links only |
| M1 | `src/models/m1/` | M0 pretrained on a fold's training webs, early stopping on its validation webs, then adapted with 100 steps on the test web's visible links |
| M2 | `src/models/m2/` | M1 plus a trophic position layer: species heights learned inside the network from visible and predicted links, added as two node features (height, omnivory) |
| M5 | `src/models/m5/` | Starts from the B1 random-forest logit, fitted on the test web's visible links, and learns only a cross-web, directed-GNN residual correction; B1 pair logits are cached across folds and restarts. It is not adapted and does not run Setting 1 |
| M6 | `src/models/m6/` | Taxon-hub R-GCN: shared, fold-local genus/family embeddings exchange relation-specific messages with species; unseen taxa use learned `<UNK>` hubs |
| M1 at a Setting 4 level | `m1_train_f05` (also `_f20`, `_f50`) in `src/models/m1/training.py` | M1 pretrained with only 5, 20 or 50% of each training web's links visible, scored at that level only |
| GAT variants | `m1_gat`, `m2_gat`, `m5_gat`, `m6_gat` in `src/models/ablation/gat.py` | the same models with 4-head PyG `GATConv` attention instead of mean aggregation ("M3/4" in `results/RESULTS_OVERVIEW.md`) |
| Ablations | `src/models/ablation/training.py` | M1 without one input group (traits, pair features, diet-overlap or degree features) and M2 with fixed visible-link heights |

## Baselines

| ID | Folder | What it is |
|---|---|---|
| B1 | `src/baselines/b1/` | The published stacked random forest for food webs (Van Kleunen et al.). `upstream/` is the authors' code; `adapter.py` runs it per web inside our evaluator (Setting 1 and Setting 4) |
| Pooled B1 | `src/baselines/b1/transfer.py`, `vanilla_transfer.py` | B1's forest trained on examples pooled from a fold's training webs, so it can score a new web: topology features only, or topology plus the two traits every web records |
| B2 | `src/baselines/b2/` | SEAL-style: one enclosing subgraph per candidate pair, DRNL node labels and a small directed GNN; Setting 1 only |

## Reproduce the results

Every command writes per-run rows and summary tables into its `--out` folder. Runs resume where they stopped; fold
checkpoints go to `results/checkpoints/` (git-ignored).

```bash
# per-web models (Setting 1) and their few-link versions (Setting 4)
python scripts/run_m0_evaluation.py --all-webs --workers 8 --out results/m0/same_v1
# exits with an error by design: about 507 cases have fewer than 10 visible links and are listed in failures.csv
python scripts/run_m0_evaluation.py --all-webs --visible-levels f05 f20 f50 --workers 8 --out results/setting4/m0
python scripts/run_b1_evaluation.py --all-webs --workers 6 --out results/b1/same_v1
python scripts/run_b1_evaluation.py --all-webs --visible-level f05 --workers 6 --out results/setting4/b1  # also f20, f50
python scripts/run_b2_evaluation.py --all-webs --workers 6 --out results/b2/same_v1

# transfer models (Settings 1, 1.5, 2, 3)
python scripts/run_m1_evaluation.py --settings same web study eco --workers 4 --out results/m1
python scripts/run_m2_evaluation.py --settings same web study eco --workers 4 --out results/m2
python scripts/run_m5_evaluation.py --settings web study eco --workers 1 --out results/m5
python scripts/run_m6_evaluation.py --settings same web study eco --workers 4 --out results/m6
python scripts/run_b1_transfer_evaluation.py --settings web study eco --out results/b1/transfer_v1
python scripts/run_b1_vanilla_transfer_evaluation.py --settings web study eco --seeds 0 1 2 --workers 4 --out results/b1/vanilla_transfer_v1

# Setting 4: the same checkpoints with fewer visible links. Job locks are per model and tag, so scoring existing
# checkpoints into a new --out needs --retry-incomplete. Setting 1.5 uses a seeded retrain (tag "retrain"), because the
# v1 Setting 1.5 checkpoints were lost; at the full pool the retrain scores M1 38.75 / 42.80.
python scripts/run_m1_evaluation.py --settings study eco --visible-levels f00 f05 f20 f50 --retry-incomplete --out results/setting4/m1
python scripts/run_m1_evaluation.py --settings web --visible-levels f00 f05 f20 f50 --tag retrain --retry-incomplete --out results/setting4/m1
python scripts/run_m1_level_evaluation.py --level f05 --settings web study eco --out results/setting4/m1_train_f05  # also f20, f50

# ablations, GAT variants and the group few-shot study
python scripts/run_model_ablation_evaluation.py --variant m1_no_traits --settings study eco --tag v1_m1_no_traits --workers 4
python scripts/run_gat_ablation.py --model m1 --settings web --seeds 0 --out results/gat_ablation/m1  # also m2, m5, m6
python scripts/ablations/group_fewshot.py --workers 8

# collect every result table into results/compiled_*.csv
python scripts/compile_results.py
```

M6 and the ablations can also run on a Modal GPU (`pip install modal`): `scripts/run_m6_modal.py` and
`scripts/run_model_ablation_modal.py`, for example

```bash
modal run --detach scripts/run_m6_modal.py --settings same,web,study,eco --tag v1
modal volume get cs224w-m6-results /m6 results
```

If a run stopped after a fold checkpoint was written, `--retry-incomplete` runs only the folds with missing result
rows; existing checkpoints and cached B1 scores are reused.

## Results

Relative AP (AP / share of hidden links; random = 1), mean over the 23 studies, 3 seeds. Every setting scores the same
290 test webs and hidden links. Setting 1 rows are "pretrained" (the test webs' pools were in pretraining); in Settings
1.5, 2 and 3 the test web is unseen, so they are zero-shot.

| Model | Setting 1 | Setting 1.5 | Setting 2 | Setting 3 |
|---|---:|---:|---:|---:|
| B1 full RF (per-web, includes species traits) | 39.97 | – | – | – |
| B1 pooled topology RF (transfer variant) | – | 41.38 | 40.64 | 40.10 |
| B1 pooled shared-trait RF (transfer variant) | – | 36.70 | 34.88 | 34.67 |
| B2 SEAL-style subgraph GNN (per web) | 6.70 | – | – | – |
| M0 per web (trained on the test web's pool only) | 41.21 | – | – | – |
| M1 before adaptation (pretrained / zero-shot) | 39.88 | 38.84 | 36.00 | 35.66 |
| M1 after adaptation | 43.35 | 42.97 | 41.64 | 41.66 |
| M2 before adaptation (pretrained / zero-shot) | 40.44 | 39.40 | 36.28 | 36.59 |
| M2 after adaptation | 43.54 | 43.12 | 41.95 | 42.02 |
| M5 B1 + graph residual (zero-shot) | – | 42.68 | 41.88 | 41.86 |
| M6 taxon hubs before adaptation (pretrained / zero-shot) | 39.49 | 35.22 | 34.44 | 35.11 |
| M6 taxon hubs after adaptation | 43.23 | 42.64 | 40.47 | 40.55 |

Both pooled B1 variants train one random forest on dropout examples from the fold's training webs. They keep B1's
80/20 within-web dropout, sampled unobserved-pair negatives, random oversampling, its random-forest grid and PR-AUC
tuning (on a seeded, stratified 25,000-row sample, then refit on every pooled example). The topology variant uses only
B1's structural predictors; the shared-trait variant also keeps the two traits that every web records (`log_mass`,
`met_invertebrate`), because the other trait columns differ between webs. Neither is the unchanged per-web B1
(`results/b1/same_v1`). Adding the two shared traits did not help transfer: the shared-trait variant is below the
topology variant in all three settings.

M5 does not run Setting 1 because its fixed B1-residual targets would overlap with that setting's evaluated hidden links.

More results (Setting 4 curves, the GAT variants and the group few-shot study) are summarized in
`results/RESULTS_OVERVIEW.md`.

### M1/M2 mechanism ablations

All ablations use the same study- and ecosystem-held-out splits, three seeds, and 290 test webs as the full models.
Relative AP is reported before and after target-web adaptation.

| GNN variant | Setting 2 zero-shot | Setting 2 adapted | Setting 3 zero-shot | Setting 3 adapted |
|---|---:|---:|---:|---:|
| Full M1 | 36.00 | 41.64 | 35.66 | 41.66 |
| M1 without node traits | 39.24 | 41.60 | 38.55 | 41.61 |
| M1 with mass and missingness only | 37.70 | 41.94 | 37.29 | 40.93 |
| M1 with functional traits only | 36.87 | 42.12 | 35.40 | 41.52 |
| M1 without handcrafted pair features | 20.36 | 37.55 | 17.28 | 36.74 |
| M1 without similarity/two-hop pair features | 17.40 | 32.01 | 17.71 | 38.95 |
| M1 without degree/reverse-link pair features | 33.06 | 38.46 | 32.08 | 38.83 |
| M2 with fixed visible-link trophic features | 36.62 | 42.72 | 35.27 | 42.17 |
| Full M2 | 36.28 | 41.95 | 36.59 | 42.02 |

The trait ablations show that the present trait encoding does not improve zero-shot transfer. Removing all traits gives
the highest M1 zero-shot results (39.24 in Setting 2 and 38.55 in Setting 3). Keeping mass and missingness only recovers
some signal (37.70 and 37.29), whereas functional traits alone are weaker (36.87 and 35.40). Adapted results differ by
less than one Relative-AP point from full M1, so visible target-web links largely compensate for the trait choice.

The handcrafted pair features are the dominant source of M1's zero-shot transfer. Removing all eight lowers Relative AP
by 15.64 points in Setting 2 and 18.38 points in Setting 3. More specifically, removing diet/resource similarity and the
two-step feature lowers zero-shot Relative AP by 18.60 and 17.95 points, while removing degree and reverse-link features
lowers it by only 2.94 and 3.58 points. Thus, transferable local-neighborhood similarity, rather than degree alone, is
the main structural signal. Fixed trophic height and omnivory from visible links improve adapted performance over M1 in
both settings (+1.08 in Setting 2 and +0.51 in Setting 3). The full M2 predicted-link feedback loop provides no
consistent additional gain over these fixed trophic features.

M6 was evaluated on all 290 webs for every setting, with three split seeds (870 rows per model variant and setting).
Its learned genus/family hubs provide transferable taxonomic information, but in this configuration they do not improve on
the M1/M2 baselines for unseen webs: M6's zero-shot Relative AP is 35.22, 34.44, and 35.11 in Settings 1.5, 2, and 3.
Test-web adaptation remains valuable, increasing M6 by 7.41, 6.03, and 5.44 Relative-AP points in those settings, respectively.
After adaptation, M6 is close to M1 in Setting 1.5 (42.64 versus 42.97), but remains below M1/M2 in the study- and
ecosystem-held-out settings. Thus, these results test the taxonomic-sharing idea but do not yet show a transfer improvement.

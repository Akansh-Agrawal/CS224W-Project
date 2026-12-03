# Experiment Results Overview

**Metric:** Relative AP = average precision divided by the hidden-link prevalence; random ranking is about 1, and higher is better. Unless marked otherwise, headline scores are averaged over 23 studies and 3 split seeds. S1 is the within-web setting; S1.5, S2, and S3 test unseen webs, studies, and ecosystems. Transfer comparisons below use the same held-out settings for every method; S1 is included only as a within-web reference.

## Main model results

| Model | S1 | S1.5 / web | S2 / study | S3 / eco |
|---|---:|---:|---:|---:|
| B1 full random forest, per web | 39.97 | — | — | — |
| B1 pooled topology random forest | — | 41.38 | 40.64 | 40.10 |
| B1 vanilla shared-trait random forest | — | 36.70 | 34.88 | 34.67 |
| M0 per-web GNN | 41.21 | — | — | — |
| M1 zero shot / adapted | 39.88 / 43.35 | 38.84 / 42.97 | 36.00 / 41.64 | 35.66 / 41.66 |
| M2 zero shot / adapted | 40.44 / 43.54 | 39.40 / 43.12 | 36.28 / 41.95 | 36.59 / 42.02 |
| M5 B1 + graph residual, zero shot | — | 42.68 | 41.88 | 41.86 |
| M6 zero shot / adapted | 39.49 / 43.23 | 35.22 / 42.64 | 34.44 / 40.47 | 35.11 / 40.55 |

The B1 S1 score is not used as the transfer baseline: the two pooled B1 variants were trained on each fold's training webs and evaluated on held-out graphs. They preserve B1's dropout, negative sampling, tuning, and random-forest procedure. The topology variant uses features shared across webs; the vanilla shared-trait variant also retains only globally available traits (`log_mass` and `met_invertebrate`). The topology version is stronger on S1.5–S3.

Across transfer settings, adaptation raises M1, M2, and M6 scores. M2 adapted is strongest among these GNNs across S1.5–S3. M6 is a useful benchmark, but its taxon hubs and relational architecture change several factors together; the more interpretable mechanism comparisons are the controlled M1/M2 feature ablations below.

## GAT ablation: web setting

GAT runs cover all 8 web folds but only **seed 0**. Scores use the same study-level aggregation as the main table; compare with the seed-0 baseline for a like-seed reference.

| Method | Zero shot | Adapted |
|---|---:|---:|
| M1 GAT | 40.13 | 44.32 |
| M2 GAT | 38.94 | 44.02 |
| M5 GAT | 42.97 | — |
| M6 GAT | 37.25 | **44.74** |

The GAT web scores are generally close to or above the corresponding seed-0 non-GAT results. One seed is not enough to establish a reliable improvement. Study and eco GAT runs were not run.

## What appears to drive transfer performance

| S2 feature variant | Zero shot | Adapted |
|---|---:|---:|
| M1 full | 36.00 | 41.64 |
| M1 without traits | 39.24 | 41.60 |
| M1 mass only | 37.70 | 41.94 |
| M1 functional traits only | 36.87 | 42.12 |
| M1 without degree/reverse features | 33.06 | 38.46 |
| M1 without pair features | 20.36 | 37.55 |
| M1 without similarity features | 17.40 | 32.01 |
| M2 visible-trophic ablation | 36.62 | 42.72 |

Pair and similarity features have the clearest association with zero-shot performance; removing them causes the largest drops. Trait-only variants are closer to full M1, and removing traits slightly improves zero shot. The visible-trophic M2 variant raises adapted S2 performance. These results motivate targeted feature and embedding comparisons rather than attributing gains to a larger architecture alone.

In the main unseen-web runs, visible links are about 80% of each web's links (observed range 78.3–81.8%). That proportion is nearly fixed, so these runs cannot establish how changing visible-link availability affects the zero-shot/adapted gap. A small pilot includes lower visible-link fractions, but it is too limited for a conclusion.

The current zero-shot-versus-adapted comparison measures the effect of using target-web visible links for adaptation; it does not isolate the benefit of pretraining from S1. A controlled, matched comparison of S1-pretrained fine-tuning against training from scratch on the same target-graph batches remains open. The saved M0 query-GNN transfer output is partial (one study and five ecosystems), so it cannot answer that question yet. B2 SEAL is weak in the saved S1 run (relative AP 6.70).

## Complete tables


[compiled_results.csv](compiled_results.csv) is the compact index with **88 overall model/setting summaries**. [compiled_aggregate_results.csv](compiled_aggregate_results.csv) contains the **22,681 per-web and per-study summaries**. [compiled_run_results.csv](compiled_run_results.csv) contains the **58,521 individual evaluation rows**, including the exploratory folders that only have run-level outputs. These files separate result grains instead of repeating them in one oversized table. They cover 51 source folders and retain source file, experiment, and scope labels. `partial`, `pilot`, and `smoke` rows are explicitly marked; `unclassified` means the source did not declare a scope.

For readability, compiled AP/AUC metrics are rounded to four decimals and relative AP to two; counts and IDs are integers. Original experiment CSVs retain their full precision.

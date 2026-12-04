# Experiment Results Overview

**Metric:** Relative AP = average precision divided by the hidden-link prevalence; random ranking is about 1, and higher is better. Unless marked otherwise, headline scores are averaged over 23 studies and 3 split seeds. S1 is the within-web setting; S1.5, S2, and S3 test unseen webs, studies, and ecosystems. Transfer comparisons below use the same held-out settings for every method; S1 is included only as a within-web reference.

## Main model results

| Model | S1 | S1.5 / web | S2 / study | S3 / eco |
|---|---:|---:|---:|---:|
| B1 full random forest, per web | 39.97 | — | — | — |
| B1 vanilla shared-trait random forest | — | 36.70 | 34.88 | 34.67 |
| B1 pooled topology random forest | — | 41.38 | 40.64 | 40.10 |
| M0 per-web GNN | 41.21 | — | — | — |
| M1 zero shot / adapted | 39.88 / 43.35 | 38.84 / 42.97 | 36.00 / 41.64 | 35.66 / 41.66 |
| M2 zero shot / adapted | 40.44 / 43.54 | 39.40 / 43.12 | 36.28 / 41.95 | 36.59 / 42.02 |
| M5 B1 + graph residual, zero shot | — | 42.68 | 41.88 | 41.86 |
| M6 zero shot / adapted | 39.49 / 43.23 | 35.22 / 42.64 | 34.44 / 40.47 | 35.11 / 40.55 |

The B1 S1 score is not used as the transfer baseline: the two pooled B1 variants were trained on each fold's training webs and evaluated on held-out graphs. They preserve B1's dropout, negative sampling, tuning, and random-forest procedure. The topology variant uses features shared across webs; the vanilla shared-trait variant also retains only globally available traits (`log_mass` and `met_invertebrate`). The topology version is stronger on S1.5–S3.

Across transfer settings, adaptation raises M1, M2, and M6 scores. M2 adapted is strongest among these GNNs across S1.5–S3. M6 is a useful benchmark, but its taxon hubs and relational architecture change several factors together; the more interpretable mechanism comparisons are the controlled M1/M2 feature ablations below.

## GAT ablation (M3/4): web setting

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

### How much target-graph visibility helps (S1.5 / web transfer)

These Setting 4 results are for **S1.5 (held-out webs)**, evaluated across 23 studies and 3 seeds; they are not S2/study or S3/eco results. The runs vary the fraction of each held-out web's links made visible at test time. Relative AP rises sharply with visibility for both M1 and M2; target adaptation adds further gains once links are available.

| Visible test-web links | M1 zero shot / adapted | M2 zero shot / adapted |
|---|---:|---:|
| 0% | 4.17 / 4.17 | 3.96 / 3.96 |
| 5% | 4.21 / 8.34 | 4.36 / 8.75 |
| 20% | 7.20 / 18.29 | 7.54 / 18.71 |
| 50% | 27.38 / 34.16 | 27.52 / 34.37 |

These are relative AP averaged over 23 studies and 3 seeds. At 0% the zero-shot and adapted scores match because no target links are available for adaptation. The results support visible target-graph information as a major driver of the zero-shot/adapted gap.

At the standard 80% visibility level, the Setting 4 retrains score M1 at 38.75 / 42.80 and M2 at 38.97 / 43.26 (zero shot / adapted), close to the original benchmark results above.

### Does S1 pretraining help with a small batch of target graphs?

The group few-shot experiment starts from the S1 M1 checkpoint and fine-tunes it on *k* target training graphs, then compares it with M1 trained from scratch on those same *k* graphs. The table reports mean raw AP over matched groups; “zero shot” is before per-web adaptation and “adapted” adds the usual 100 per-web fine-tuning steps. Both arms use 300 group-training steps and 3 seeds.

| Transfer setting | k target graphs | S1 pretraining: zero shot / adapted | Scratch: zero shot / adapted |
|---|---:|---:|---:|
| Web | 1 | 0.745 / 0.787 | 0.451 / 0.715 |
| Web | 8 | 0.770 / 0.791 | 0.687 / 0.749 |
| Study | 1 | 0.795 / 0.839 | 0.666 / 0.795 |
| Study | 8 | 0.832 / 0.847 | 0.769 / 0.812 |
| Eco | 1 | 0.699 / 0.754 | 0.552 / 0.704 |
| Eco | 8 | 0.742 / 0.766 | 0.693 / 0.734 |

S1 pretraining is ahead of scratch in every matched mean shown, with the largest zero-shot benefit at k=1. The direction persists after per-web adaptation, although the gap narrows. These results provide evidence that S1 pretraining helps when only a few target graphs are available; the study comparison has just 3 groups, so its estimate is less stable than web (8 groups) or eco (5 groups).

## Interpretation and checks

The controlled evidence points to two mechanisms: more visible links on a target web improve prediction, and source-graph pretraining improves transfer when target training data is scarce. Feature ablations further show that pair and similarity features matter for zero-shot performance. M6 remains a useful performance reference, but its bundled architecture changes do not isolate a single cause.

The 12 group-few-shot reproduction checks match their reference results exactly (all rows matched; maximum AP and AUC differences are zero). The Setting 4 M0 per-web run records 507 skipped web-seed cases because those graphs had fewer than 10 visible links, the model's minimum training requirement. B2 SEAL remains weak in the saved S1 run (relative AP 6.70). The M0 query-GNN transfer output is partial (one study and five ecosystems) and is not used for a complete benchmark claim.

## Complete tables


[compiled_results.csv](compiled_results.csv) is the compact index with **329 overall model/setting summaries**. [compiled_aggregate_results.csv](compiled_aggregate_results.csv) contains **92,773 per-web and per-study summaries**. [compiled_run_results.csv](compiled_run_results.csv) contains **236,733 individual evaluation rows**. The custom [group few-shot table](compiled_group_fewshot.csv) has 832 group/arm rows; [reproduction checks](compiled_reproduction_checks.csv) and [failure records](compiled_failures.csv) retain the 12 exact-match checks and 507 minimum-link skips. These files separate result grains and preserve source paths. Partial, pilot, and smoke runs are labeled; `unclassified` means the source did not declare a scope.

For readability, compiled AP/AUC metrics are rounded to four decimals and relative AP to two; counts and IDs are integers. Original experiment CSVs retain their full precision.

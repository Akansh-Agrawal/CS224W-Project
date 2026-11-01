# B2 Setting 1 Results

This folder contains the completed B2 baseline benchmark for **Setting 1: same-web completion**. B2 is the project-native directed, SEAL-style subgraph predictor: it represents each candidate feeding link by its local enclosing subgraph and scores that subgraph with a directed GNN.

## Evaluation protocol

For each of 290 food webs and each split seed (`0`, `1`, `2`):

1. Hide 20% of the web's real feeding links.
2. Give B2 only the remaining 80% visible links.
3. Build B2's internal training examples by withholding a separate subset of the *visible* links; the final 20% hidden test links are never available to B2 during training or tuning.
4. Select the local B2 architecture from 1- or 2-hop enclosing subgraphs and 16- or 32-dimensional hidden layers using internal visible-link validation only.
5. Retrain on the selected visible-link examples and rank every directed, non-self species pair that is not already visible.
6. Treat final hidden real links as positives and all true non-links as negatives.

This produces 870 runs in total: `290 webs x 3 seeds`.

## B2 configuration

- Model: `B2_SEAL_directed`, a directed local-subgraph GNN.
- Test protocol: 80% visible real links and 20% evaluator-only hidden real links.
- Internal tuning: hops `{1, 2}` and hidden dimensions `{16, 32}`.
- Training: 30 epochs; one sampled unknown-pair negative for each internal positive example.
- Scoring: all candidate directed pairs, in batches of 128.

The model sees the visible graph and candidate endpoints. It does not see the final hidden-link labels or edges while training, tuning, or scoring.

## Metrics

- `ap`: Average precision / PR-AUC. This is the primary ranking metric.
- `base_ap`: Fraction of candidate pairs that are hidden true links. It is the expected AP of a random ranking.
- `relative_ap`: `ap / base_ap`. This compares webs with different sizes and densities.
- `roc_auc`: Secondary ranking metric: probability that a random hidden link ranks above a random non-link.
- `*_std`: Standard deviation at the relevant aggregation level.

## Files

| File | Contents | What it tells you |
|---|---|---|
| `config.json` | Reproducibility configuration: model, setting, split source, architecture candidates, epochs, seeds, and visible-link protocol. | Confirms exactly what was tested: B2, Setting 1, 80% visible links, 20% hidden links, and three seeds. |
| `metrics_per_run.csv` | One row per `(web, seed)` run. | Shows raw seed-level results. Use it to check whether a particular web's score changes substantially when different links are hidden. |
| `metrics_per_web.csv` | Each web averaged across its three seeds, with seed standard deviations. | Shows which individual food webs are easy or difficult for B2, and whether a web's result is stable across seeds. |
| `metrics_per_study.csv` | Each study averaged across its food webs, with web-level standard deviations. | Shows whether B2 is consistently effective across studies and identifies studies where it struggles. |
| `overall_metrics.csv` | Macro-average across studies, with study-level standard deviations. | The main Setting 1 headline for the report. Each study receives equal weight, regardless of its number of webs. |
| `consolidated_metrics.csv` | All of the above tables joined into one CSV, with a `result_level` column. | Lets you create plots or filter all result levels from one file. |
| `run.log` | Console output from the evaluation run, when present. | Useful for execution debugging; it is not a results table. |

## Aggregation

Results are intentionally not averaged directly across all individual runs:

```text
run (web + seed)
  -> web mean across seeds
  -> study mean across webs
  -> overall macro mean across studies
```

The final macro-average gives each study equal weight, so a study with many food webs does not dominate the result.

## Using `consolidated_metrics.csv`

Filter the `result_level` column:

- `run`: raw individual results.
- `web`: seed-averaged result for one web.
- `study`: web-averaged result for one study.
- `overall`: final report-level B2 Setting 1 result.

For the report, use the row where `result_level = overall`, especially `relative_ap`, `relative_ap_std`, `ap`, and `roc_auc`.

## Interpretation of the completed Setting 1 result

The completed overall result is:

| Metric | Value | Interpretation |
|---|---:|---|
| AP | 0.125 | B2 places hidden real links above many non-links, but its ranking strength is modest for this task. This is not classification accuracy or recall. |
| Base AP | 0.024 | Only about 2.4% of candidate pairs are hidden true links; a random ranking would obtain this AP on average. |
| Relative AP | 6.70 | At the study-weighted level, B2 ranks hidden links about 6.7 times better than random. |
| ROC-AUC | 0.836 | A random hidden true link is usually ranked above a random true non-link. |

Performance varies across studies (`AP` standard deviation: 0.063; `relative AP` standard deviation: 4.61). Study-level AP ranges from about 0.024 to 0.227, so B2 works better on some food-web studies than others.

For the same completed Setting 1 protocol, B1 achieved higher AP (0.633) and relative AP (39.97). This is a useful baseline comparison, not evidence that subgraph GNNs are generally ineffective: B1 uses ecological predictor features, while this B2 implementation is a structural local-subgraph baseline. Both baselines still need the later transfer, few-visible-links, calibration, density, and verification-loop settings before making broader claims.

The current results support this claim:

> When 80% of a food web's links are visible, the directed SEAL-style B2 baseline ranks hidden links better than random, although it is substantially weaker than B1 in this same-web experiment.

## Scope

These are B2 results for Setting 1 only. They do not include M0, M1, cross-study transfer, cross-ecosystem transfer, few-link tests, probability calibration, density reconstruction, or the verification loop.

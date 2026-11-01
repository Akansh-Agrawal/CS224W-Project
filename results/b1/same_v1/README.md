# B1 Setting 1 Results

This folder contains the completed B1 baseline benchmark for **Setting 1: same-web completion**.

## Evaluation protocol

For each of 290 food webs and each split seed (`0`, `1`, `2`):

1. Hide 20% of the web's real feeding links.
2. Give B1 the remaining 80% visible links and species traits.
3. Train B1 locally on that web using only visible links.
4. Rank every directed, non-self species pair that is not already visible.
5. Treat hidden real links as positives and all true non-links as negatives.

This produces 870 runs in total: `290 webs x 3 seeds`.

## Metrics

- `ap`: Average precision / PR-AUC. This is the primary ranking metric.
- `base_ap`: The fraction of candidate pairs that are hidden true links. It is the expected AP of a random ranking.
- `relative_ap`: `ap / base_ap`. Use this to compare webs with different sizes and densities.
- `roc_auc`: Secondary ranking metric: probability that a random hidden link ranks above a random non-link.
- `*_std`: Standard deviation at the relevant aggregation level.

## Files

| File | Contents | Main use |
|---|---|---|
| `config.json` | Reproducibility configuration: model, setting, split source, seeds, and visible-link protocol. | Verify the experiment definition. |
| `metrics_per_run.csv` | One row per `(web, seed)` run. | Debugging and seed-level variability. |
| `metrics_per_web.csv` | Each web averaged across its three seeds, with seed standard deviations. | Identify easy/difficult food webs. |
| `metrics_per_study.csv` | Each study averaged across its food webs, with web-level standard deviations. | Compare performance across studies. |
| `overall_metrics.csv` | Macro-average across studies, with study-level standard deviations. | Main Setting 1 result for the report. |
| `consolidated_metrics.csv` | All of the above tables joined into one CSV. | Convenient filtering/export. |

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
- `overall`: final report-level B1 Setting 1 result.

For the report, use the row where `result_level = overall`, especially `relative_ap`, `relative_ap_std`, `ap`, and `roc_auc`.

## Scope

These are B1 results for Setting 1 only. They do not include B2, M0, M1, cross-study transfer, cross-ecosystem transfer, few-link tests, or the verification loop.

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

| File | Contents | What it tells you |
|---|---|---|
| `config.json` | Reproducibility configuration: model, setting, split source, seeds, and visible-link protocol. | Confirms exactly what was tested: B1, Setting 1, 80% visible links, 20% hidden links, and three seeds. |
| `metrics_per_run.csv` | One row per `(web, seed)` run. | Shows raw seed-level results. Use it to check whether a particular web's score changes substantially when different links are hidden. |
| `metrics_per_web.csv` | Each web averaged across its three seeds, with seed standard deviations. | Shows which individual food webs are easy or difficult for B1, and whether a web's result is stable across seeds. |
| `metrics_per_study.csv` | Each study averaged across its food webs, with web-level standard deviations. | Shows whether B1 is consistently effective across studies and identifies studies where B1 struggles. |
| `overall_metrics.csv` | Macro-average across studies, with study-level standard deviations. | The main Setting 1 headline for the report. Each study receives equal weight, regardless of its number of webs. |
| `consolidated_metrics.csv` | All of the above tables joined into one CSV, with a `result_level` column. | Lets you create plots or filter all result levels from one file. |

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

## Interpretation of the completed Setting 1 result

The completed overall result is:

| Metric | Value | Interpretation |
|---|---:|---|
| AP | 0.633 | B1 ranks hidden real links strongly near the top of each candidate list. This is not classification accuracy or recall. |
| Base AP | 0.024 | Only about 2.4% of candidate pairs are hidden true links; a random ranking would obtain this AP on average. |
| Relative AP | 39.97 | At the study-weighted level, B1 ranks hidden links about 40 times better than random. |
| ROC-AUC | 0.966 | A random hidden true link is usually ranked above a random true non-link. |

Performance varies substantially across studies (`AP` standard deviation: 0.257; `relative AP` standard deviation: 31.43). B1 is therefore a strong same-web baseline, but it is not equally effective for every food web or study.

Use `metrics_per_web.csv` to identify difficult individual webs and `metrics_per_study.csv` to identify difficult studies. Studies with one web have a within-study standard deviation of zero because there are no additional webs from which to estimate variation; this should not be interpreted as certainty.

The current results support this claim:

> When 80% of a food web's links are visible, B1 strongly ranks the remaining hidden links, while performance differs materially across studies.

They do not establish cross-study transfer, cross-ecosystem transfer, zero-shot performance, probability calibration, density reconstruction, or comparison with B2/M0/M1.

## Scope

These are B1 results for Setting 1 only. They do not include B2, M0, M1, cross-study transfer, cross-ecosystem transfer, few-link tests, or the verification loop.

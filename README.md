# Ranker Comparison

Python analysis scripts for comparing `ARAGORN_RANKER` and `ARAX_RANKER` on the TSV exported from the experiment spreadsheet.

## Setup

```bash
uv sync --extra dev
```

## Run

If there is a single TSV file in the repo root, the CLI will auto-detect it:

```bash
uv run ranker-compare
```

Or point it at a specific file:

```bash
uv run ranker-compare \
  --input "ranker_comparison_test_queries.xlsx - ARA_Ranker_Results.tsv" \
  --output-dir outputs
```

Override the `k` cutoffs if needed:

```bash
uv run ranker-compare --ks 1,3,5,10,25,50,100
```

Generate the 12x7 question-level rank scatter grids:

```bash
uv run ranker-question-scatter-grid \
  --input "ranker_comparison_test_queries.xlsx - ARA_Ranker_Results.tsv" \
  --output-dir outputs
```

## Outputs

The CLI writes CSV tables and PNG plots to the output directory, including:

- Global, per-question, per-ARA, and per-`qid+ARA` correlation tables
- Overall and per-ARA ranking-quality tables for `TopAnswer` and `NeverShow`
- Head-to-head label comparisons between the two rankers
- Global and per-ARA hexbin agreement plots for scores and ranks
- A zoomed global rank hexbin limited to the top-100-by-top-100 region
- Overall and per-ARA-broken-out rank-correlation histograms
- Overall and per-ARA-broken-out `hits@k` / `NeverShow@k` plots
- One 12x7 question grid of rank-vs-rank scatter plots for all data
- Three 12x7 question grids of rank-vs-rank scatter plots broken out by ARA
- Correlation and `hits@k` plots

## Notes

- `hits@k` is implemented as the count of `TopAnswer` rows whose rank is at most `k`.
- `NeverShow@k` is the count of `NeverShow` rows whose rank is at most `k`; lower is better.
- Sensitivity is computed over `TopAnswer` rows and specificity over `NeverShow` rows at each cutoff.

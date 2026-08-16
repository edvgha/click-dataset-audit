# click-dataset-audit

Audit a **binary-classification training dataset** (product clicks, conversions,
churn, any 0/1 target) before you spend time training models on it.

You give it a pandas `DataFrame`. It answers three practical questions:

1. **Is there signal?** Which features carry it, which are redundant copies of
   each other, which only work in combination, which are pure noise.
2. **Is the dataset big enough?** Seven sufficiency checks with explicit math:
   precision of the base rate, events-per-variable, rare categorical levels,
   coverage of the prediction range, statistical power, missingness, and a
   learning curve ("would more rows even help?").
3. **What should I do about it?** A verdict (`PASS` / `PASS WITH WARNINGS` /
   `FAIL`), a per-feature role table, and concrete suggestions
   ("drop `f_price_dup`", "add a `(f_novelty - 5)^2` feature",
   "collect ~85,000 rows or reduce model size").

It combines three lenses on purpose, because each one is blind somewhere:

| Lens | Sees | Misses |
|---|---|---|
| Univariate tests (t, Mann-Whitney, chi-square, Brown-Forsythe) | raw per-feature signal, U-shapes via the spread test | confounding, interactions |
| Logistic regression (Wald, LRT) | unique *adjusted* contribution, kills proxies | nonlinearity |
| Gradient boosting + SHAP + permutation importance | nonlinear effects, interactions | inflates redundant twins unless clustered -- so we shuffle whole clusters jointly |

## Install

Uses [uv](https://docs.astral.sh/uv/) as the package manager.

```bash
git clone https://github.com/<you>/click-dataset-audit
cd click-dataset-audit
uv sync                   # creates .venv from the committed uv.lock
```

Requires Python 3.10+. Dependencies: numpy, pandas, scipy, statsmodels,
scikit-learn, lightgbm, shap (pinned in `uv.lock` for reproducible installs).

To use the package from another uv project:

```bash
uv add "click-dataset-audit @ git+https://github.com/<you>/click-dataset-audit"
```

## Quickstart

```python
import pandas as pd
from click_audit import DatasetAudit, AuditConfig

df = pd.read_parquet("my_training_data.parquet")

report = DatasetAudit(
    df,
    target="click",                      # binary 0/1 column
    numeric_cols=["price", "rating"],    # optional: inferred from dtypes if omitted
    categorical_cols=["brand", "device"],
    pred_ranges={"price": (10, 200)},    # optional: range you will PREDICT on
    cfg=AuditConfig(),                   # optional: all thresholds have defaults
).run()

print(report.summary())                  # human-readable verdict in the console
report.to_markdown("audit_report.md")    # full report as a markdown file
```

Or run the built-in demo end to end:

```bash
uv run examples/quickstart.py         # writes examples/sample_report.md
```

Each stage also runs standalone on synthetic scenarios:

```bash
uv run -m click_audit.univariate      # stage 1 demo
uv run -m click_audit.multivariate    # stage 2 demo
uv run -m click_audit.sufficiency     # stage 3 demo, 7 scenarios A-F
```

## Real-world demo: UCI Bank Marketing

A full audit of a real dataset -- 41,188 phone-marketing calls of a Portuguese
bank, target = "did the client subscribe a term deposit" (a conversion,
structurally the same problem as a click; base rate 11.3%):

```bash
uv run examples/bank_marketing.py     # downloads the data (a GitHub mirror
                                      # of the UCI file), takes a few minutes,
                                      # writes examples/bank_marketing_report.md
```

Worth running because the report independently rediscovers everything this
dataset is famous for:

- **`duration` dominates absurdly** (SHAP share 37.5%, permutation AUC drop
  +0.25 -- 10x any other feature). This is the dataset's known *leakage*
  feature: call length is only known after the call, and duration=0 implies
  no sale. The tool doesn't know the word "leakage", but one feature dwarfing
  everything in the role table is exactly the pattern that should stop you.
- **Macro-indicator cluster** `{emp_var_rate, euribor3m, nr_employed}` is
  found as one redundancy team; `nr_employed` dies after adjustment ->
  `redundant/proxy`.
- **Cross-type cluster** `{pdays, previous, poutcome}` -- three encodings of
  the same fact ("was the client contacted in a previous campaign").
- **Sentinel value caught by the range check**: `pdays` uses 999 = "never
  contacted", so 8/10 bins of its range are empty. The right fix is a domain
  decision (recode into a `contacted_before` flag + real days), which is why
  the report surfaces the anomaly instead of silently patching it.
- **`housing` and `loan` -> noise**, thin levels (`default='yes'`: 3 rows)
  -> bucket into OTHER, and a **flat learning curve at AUC 0.947**: this
  dataset's problems are feature hygiene, not size.

## Input contract

- One pandas `DataFrame`, one row per example.
- `target`: name of a binary column (0/1 or bool).
- `numeric_cols` / `categorical_cols`: lists of feature names. If omitted,
  numeric dtypes become numeric features and everything else categorical --
  check the inference, integer-coded categories will be misread as numeric.
- Missing values are handled (numeric -> median impute, categorical ->
  `"__MISSING__"` level) and reported by the missingness check.
- Column names with spaces/symbols/keywords (`"price ($)"`, `"class"`) are fine.
- `pred_ranges` (optional): `{feature: (lo, hi)}` -- the range you intend to
  predict on. Without it, only *internal* gaps in coverage can be detected,
  not extrapolation beyond the training data.

## What the report contains

**1. Sufficiency table** -- seven checks, each with measured value, required
value, PASS/WARN/FAIL and a plain-English reason. If a check fails and more
rows would fix it, the verdict includes the required row count.

**2. Feature-role table** -- every feature gets one of:

| Role | Meaning | Typical action |
|---|---|---|
| `driver` | significant *adjusted* effect: unique, real signal | keep |
| `redundant/proxy` | clustered with another feature and dead after adjustment | keep one per cluster, or aggregate |
| `nonlinear/shape` | invisible to location tests and linear models, loud in the spread test / SHAP (U-shape etc.) | add `(f - center)^2` or splines |
| `interaction-only` | no main effect; works only combined with a partner (LRT-confirmed) | add explicit `f1*f2` feature or use tree models |
| `noise` | nothing in any lens | drop |
| `weak/unclear` | contradictory or borderline evidence | investigate or ignore |

**3. Suggestions** -- an ordered action list assembled from the findings:
failed-check fixes, per-cluster keep-one advice, shape/interaction feature
engineering, drop candidates, and the standing reminder that all of this is
*association*; causal claims need an A/B test.

## Configuration

All thresholds live in one `AuditConfig` dataclass. They are **conventions,
not laws** -- tune to your business needs:

| Knob | Default | Meaning |
|---|---|---|
| `target_rel_margin` | 0.10 | want base CTR known within ±10% relative |
| `min_epv` | 20 | clicks per model parameter |
| `min_clicks_per_level` | 20 | clicks per categorical level |
| `unseen_mass_max` | 0.001 | tolerated Good-Turing unseen-level mass |
| `min_rows_per_range_bin` | 50 | rows per decile of the prediction range |
| `max_missing_frac` | 0.20 | tolerated NaN share per feature |
| `target_delta_rel` | 0.10 | smallest relative CTR difference worth detecting |
| `target_auc` | 0.65 | AUC you need; learning curve is judged against it |
| `cluster_threshold` | 0.7 | association above this = redundant team |
| `run_learning_curve` etc. | True | switch expensive stages off for speed |

(Full list with comments: `click_audit/sufficiency.py::AuditConfig`.)

## Tests

```bash
uv run pytest     # ~45 s (pytest comes from the dev dependency group)
```

- `tests/test_stats.py` -- formulas verified against hand-computed values
  (Benjamini-Hochberg worked example, sample-size math, scenario verdicts).
- `tests/test_multivariate.py` -- the pipeline recovers *planted* structure in
  a synthetic "pathology" dataset: a near-duplicate feature pair, a proxy, a
  U-shaped effect, a pure interaction, a noise column. Plus messy-input tests
  (NaN, keyword column names).
- `tests/test_report_real.py` -- end-to-end on the demo, on
  `sklearn.datasets.load_breast_cancer` (offline), and on the Titanic dataset
  (downloads a CSV; auto-skipped without network).

## Project layout

```
click_audit/
  univariate.py     # stage 1: per-feature location + spread tests, BH correction
  multivariate.py   # stage 2: association matrix, clustering, VIF, logit,
                    #          GBM + SHAP, cluster permutation importance, LRT
  sufficiency.py    # stage 3: AuditConfig + seven data-sufficiency checks
  report.py         # DatasetAudit / AuditReport: roles, verdict, suggestions
  synthetic.py      # data generators for the demo and the test scenarios
examples/quickstart.py       # synthetic pathology demo
examples/bank_marketing.py   # real-world demo (UCI Bank Marketing)
tests/
pyproject.toml + uv.lock   # uv-managed project; `uv sync` reproduces the env
```

## Limitations (read this)

- Everything here is **association, not causation**. "Feature X drives clicks"
  means "X predicts clicks in this data". To act on it (change prices, promote
  brands), confirm with an A/B test.
- Roles are assigned by a threshold-based decision tree; borderline features
  land in `weak/unclear` by design rather than being force-classified.
- The range-coverage check is per-feature; it cannot see missing feature
  *combinations*.
- Logistic inference assumes rows are independent; grouped/temporal data needs
  clustered errors, which are out of scope here.

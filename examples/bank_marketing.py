"""Real-world demo: UCI Bank Marketing (bank-additional-full, 41,188 rows).

Target: y = 1 if the client subscribed a term deposit after the call
(a conversion -- structurally the same problem as a click).

Dataset notes worth knowing before reading the report:
- `duration` (call length in seconds) is a known LEAKAGE feature: it is only
  known AFTER the call, and duration=0 implies y=0. UCI's own docs say to
  drop it for realistic models. We keep it in ON PURPOSE to see whether the
  audit flags it as suspiciously dominant.
- `pdays` = days since previous contact, with 999 = "never contacted":
  a sentinel value that makes the distribution extremely bimodal.
- emp_var_rate / euribor3m / nr_employed are quarterly macro indicators --
  they move together and should land in one redundancy cluster.

Run:  uv run examples/bank_marketing.py
Data: UCI's own server is not always reachable; we use a GitHub mirror.
"""
import io
import urllib.request

import pandas as pd

from click_audit import AuditConfig, DatasetAudit

URL = ("https://raw.githubusercontent.com/madmashup/"
       "targeted-marketing-predictive-engine/master/banking.csv")

print("downloading Bank Marketing data ...")
with urllib.request.urlopen(URL, timeout=60) as r:
    df = pd.read_csv(io.BytesIO(r.read()))
print(f"loaded: {df.shape[0]:,} rows x {df.shape[1]} cols, "
      f"conversion rate = {df['y'].mean():.4f}")

numeric_cols = ["age", "duration", "campaign", "pdays", "previous",
                "emp_var_rate", "cons_price_idx", "cons_conf_idx",
                "euribor3m", "nr_employed"]
categorical_cols = ["job", "marital", "education", "default", "housing",
                    "loan", "contact", "month", "day_of_week", "poutcome"]

report = DatasetAudit(
    df, target="y",
    numeric_cols=numeric_cols,
    categorical_cols=categorical_cols,
    cfg=AuditConfig(),
).run()

print(report.summary())
report.to_markdown("examples/bank_marketing_report.md")
print("\nwritten: examples/bank_marketing_report.md")

"""Minimal end-to-end example: audit the built-in pathology dataset.

Run from the repository root:
    python examples/quickstart.py
"""
from click_audit import DatasetAudit, AuditConfig
from click_audit.synthetic import make_pathology_demo

df, num, cat = make_pathology_demo(n=20_000)
cfg = AuditConfig()                       # all defaults; see README for knobs
report = DatasetAudit(df, target="click", numeric_cols=num,
                      categorical_cols=cat, cfg=cfg).run()
print(report.summary())
report.to_markdown("examples/sample_report.md")
print("\nwritten: examples/sample_report.md")

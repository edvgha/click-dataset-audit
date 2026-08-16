"""click_audit -- audit a click/no-click training dataset before modeling.

Three stages, one report:
  1. univariate   : does each feature carry signal (location AND shape)?
  2. multivariate : adjusted effects, redundancy clusters, interactions,
                    model-based importance (GBM + SHAP + permutation).
  3. sufficiency  : are rows / clicks / coverage enough for the task?

Main entry point:
    from click_audit import DatasetAudit, AuditConfig
    report = DatasetAudit(df, target="click").run()
    print(report.summary())
"""
from .sufficiency import AuditConfig, audit, print_audit
from .univariate import univariate_click_analysis
from .multivariate import run_multivariate
from .report import DatasetAudit, AuditReport
from . import synthetic

__version__ = "0.1.0"
__all__ = ["AuditConfig", "audit", "print_audit", "univariate_click_analysis",
           "run_multivariate", "DatasetAudit", "AuditReport", "synthetic"]

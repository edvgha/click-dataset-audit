"""End-to-end tests: DatasetAudit role recovery on the pathology dataset,
plus two REAL well-known datasets -- breast cancer (offline, ships with
scikit-learn) and Titanic (downloaded; skipped without network)."""

import numpy as np
import pandas as pd
import pytest

from click_audit import DatasetAudit, AuditConfig
from click_audit.synthetic import make_pathology_demo

FAST = dict(run_learning_curve=False, run_drop_cluster=False,
            perm_repeats=2, lgbm_estimators=250,
            shap_interaction_rows=800, top_interaction_pairs=4)


@pytest.fixture(scope="module")
def demo_report():
    df, num, cat = make_pathology_demo(n=10_000)
    return DatasetAudit(df, "click", num, cat,
                        cfg=AuditConfig(**FAST)).run()


# ------------------------------------------------ role recovery (demo)
def test_roles_match_ground_truth(demo_report):
    roles = demo_report.roles["role"]
    assert roles["f_price"] == "driver"
    assert roles["f_rating"] == "driver"
    assert roles["brand"].startswith("driver")
    assert roles["f_price_dup"].startswith("redundant/proxy")
    assert roles["f_popularity"].startswith("redundant/proxy")
    assert roles["f_novelty"].startswith("nonlinear")
    assert roles["f_noise"].startswith("noise")
    assert roles["device"].startswith("interaction-only")
    assert "f_delivery_days" in roles["device"]


def test_suggestions_cover_the_findings(demo_report):
    text = " ".join(demo_report.suggestions)
    assert "f_price_dup" in text            # redundancy cluster named
    assert "f_novelty" in text              # shape fix suggested
    assert "f_noise" in text                # drop candidate
    assert "A/B" in text                    # causality caveat
    assert "interaction" in text.lower()


def test_markdown_report_written(tmp_path, demo_report):
    path = tmp_path / "report.md"
    text = demo_report.to_markdown(str(path))
    assert path.exists()
    on_disk = path.read_text()
    assert on_disk == text
    for section in ["Data sufficiency", "Feature roles", "Suggestions",
                    "Final verdict"]:
        assert section in on_disk


def test_column_inference_and_target_validation():
    df, num, cat = make_pathology_demo(n=2_000)
    a = DatasetAudit(df, "click")            # no column lists given
    assert set(a.numeric_cols) == set(num)
    assert set(a.categorical_cols) == set(cat)
    with pytest.raises(ValueError):
        DatasetAudit(df.rename(columns={"click": "y"}), "click")
    bad = df.copy()
    bad.loc[0, "click"] = 3
    with pytest.raises(ValueError):
        DatasetAudit(bad, "click")


# ------------------------------------------- real data 1: breast cancer
def test_real_breast_cancer_end_to_end():
    """569 rows, 30 heavily correlated numeric features, binary target.
    The audit must run, find the correlation clusters, and the GBM must
    confirm the well-known high separability of this dataset."""
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer(as_frame=True)
    df = data.frame.rename(columns={"target": "click"})

    cfg = AuditConfig(**{**FAST, "run_shap_interactions": False})
    rep = DatasetAudit(df, "click", cfg=cfg).run()

    assert rep.mv["auc_test"] > 0.95            # famously separable
    assert len(rep.roles) == 30
    # the radius/perimeter/area family is near-duplicated -> clusters exist
    labels = rep.mv["clusters"]
    assert labels["mean radius"] == labels["mean perimeter"]
    assert (labels.value_counts() > 1).any()
    assert any(s.startswith("[redundancy]") for s in rep.suggestions)
    assert rep.verdict


# ------------------------------------------------ real data 2: Titanic
def test_real_titanic_end_to_end():
    """Well-known mixed-type dataset with real missing values.
    Downloaded from the seaborn-data repository; skipped without network."""
    url = ("https://raw.githubusercontent.com/mwaskom/seaborn-data/"
           "master/titanic.csv")
    try:
        df = pd.read_csv(url)
    except Exception:
        pytest.skip("no network access to fetch the Titanic dataset")

    df = df.rename(columns={"survived": "click"})[
        ["click", "age", "fare", "sex", "class", "embark_town"]]

    rep = DatasetAudit(df, "click", numeric_cols=["age", "fare"],
                       categorical_cols=["sex", "class", "embark_town"],
                       cfg=AuditConfig(**FAST)).run()

    # sex is the famous dominant driver
    assert rep.roles.loc["sex", "role"].startswith("driver")
    assert float(rep.roles.loc["sex", "p_adj_logit"]) < 0.001
    # ~20% missing age must not crash anything and must be visible
    assert rep.sufficiency.set_index("check").loc["missing", "status"] in (
        "PASS", "WARN")
    assert rep.mv["auc_test"] > 0.75
    assert rep.verdict

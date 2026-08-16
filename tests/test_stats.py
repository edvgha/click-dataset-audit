"""Unit tests for stage 1 (univariate) and stage 3 (sufficiency) --
formula-level checks plus ground-truth recovery on synthetic scenarios."""

import numpy as np
import pandas as pd
import pytest

from click_audit.univariate import (_benjamini_hochberg,
                                    univariate_click_analysis)
from click_audit.sufficiency import (AuditConfig, audit, check_precision,
                                     check_epv, check_ranges, check_levels,
                                     check_missing)
from click_audit import synthetic


# ---------------------------------------------------------------- BH
def test_benjamini_hochberg_worked_example():
    """The exact hand-computed example from the docs."""
    p = np.array([0.014, 0.60, 0.001, 0.040, 0.012])
    adj = _benjamini_hochberg(p)
    expected = np.array([0.023333, 0.60, 0.005, 0.05, 0.023333])
    assert np.allclose(adj, expected, atol=1e-4)


def test_benjamini_hochberg_bounds_and_monotonicity():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=50)
    adj = _benjamini_hochberg(p)
    assert np.all(adj >= p - 1e-12)          # adjusted never below raw
    assert np.all(adj <= 1.0)
    order = np.argsort(p)                    # same ranking preserved
    assert np.all(np.diff(adj[order]) >= -1e-12)


# ------------------------------------------------------ univariate demo
@pytest.fixture(scope="module")
def demo_uni():
    df, num, cat = synthetic.make_pathology_demo(n=20_000)
    return univariate_click_analysis(df, click_col="click")


def test_univariate_recovers_real_effects(demo_uni):
    num_res, cat_res = demo_uni
    num = num_res.set_index("feature")
    # real linear drivers: strong effect, tiny adjusted p
    assert num.loc["f_price", "cohens_d"] < -0.3
    assert num.loc["f_price", "p_adj_BH"] < 1e-6
    assert num.loc["f_rating", "cohens_d"] > 0.3
    # single-feature AUC consistent with direction
    assert num.loc["f_price", "auc_single_feature"] < 0.45
    assert num.loc["f_rating", "auc_single_feature"] > 0.55
    # noise: no location signal
    assert num.loc["f_noise", "p_adj_BH"] > 0.2
    # brand carries more categorical signal than device
    cat = cat_res.set_index("feature")
    assert cat.loc["brand", "cramers_v"] > cat.loc["device", "cramers_v"]
    assert cat.loc["brand", "p_adj_BH"] < 1e-6


def test_univariate_spread_test_catches_u_shape(demo_uni):
    """f_novelty: inverted-U -> invisible to location tests,
    loud in the Brown-Forsythe spread test."""
    num = demo_uni[0].set_index("feature")
    assert num.loc["f_novelty", "p_adj_BH"] > 0.05          # location: null
    assert abs(num.loc["f_novelty", "auc_single_feature"] - 0.5) < 0.02
    assert num.loc["f_novelty", "p_spread_adj_BH"] < 0.001  # spread: loud


def test_univariate_handles_nan_and_validates_target():
    df = pd.DataFrame({"x": [1.0, 2, np.nan, 4, 5, 6, 7, 8],
                       "click": [0, 1, 0, 1, 0, 1, 0, 1]})
    num_res, _ = univariate_click_analysis(df)
    assert num_res.loc[0, "n_used"] == 7      # NaN row dropped
    with pytest.raises(ValueError):
        univariate_click_analysis(
            pd.DataFrame({"x": [1, 2], "click": [0, 2]}))


# -------------------------------------------------- sufficiency formulas
def test_precision_formula():
    """n=4000, p=0.10 -> rel margin = 1.96*sqrt(0.9/400) ~ 9.3%."""
    y = pd.Series([1] * 400 + [0] * 3600)
    r = check_precision(y, AuditConfig(target_rel_margin=0.10))
    assert r["status"] == "PASS"
    assert abs(float(r["measured"].strip("+-%")) - 9.3) < 0.15
    r2 = check_precision(y, AuditConfig(target_rel_margin=0.05))
    assert r2["status"] == "FAIL"
    # n_req = 1.96^2 * 0.9 / (0.1 * 0.05^2) ~ 13,830
    assert abs(r2["n_req"] - 13_830) < 50


def test_epv_formula():
    df = pd.DataFrame({"a": np.arange(1000, dtype=float),
                       "c": ["x", "y"] * 500})
    y = pd.Series([1] * 100 + [0] * 900)
    r = check_epv(df, y, ["a"], ["c"], AuditConfig(min_epv=20))
    # 100 events / 2 params = 50 EPV -> PASS
    assert r["status"] == "PASS" and "50.0" in r["measured"]
    y2 = pd.Series([1] * 30 + [0] * 970)
    r2 = check_epv(df, y2, ["a"], ["c"], AuditConfig(min_epv=20))
    assert r2["status"] == "WARN"            # 15 EPV: between 10 and 20
    # required rows = 20 * 2 / 0.03
    assert abs(r2["n_req"] - int(np.ceil(40 / 0.03))) <= 1


def test_ranges_detects_edge_and_internal_gaps():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "edge": rng.uniform(10, 60, 5000),                 # covers 10..60
        "hole": np.r_[rng.uniform(0, 3, 2500), rng.uniform(7, 10, 2500)],
    })
    cfg = AuditConfig()
    r = check_ranges(df, ["edge", "hole"],
                     {"edge": (10, 200), "hole": (0, 10)}, cfg)
    assert r["status"] == "FAIL"
    assert "'edge'" in r["reason"] and "'hole'" in r["reason"]
    # declared range fully covered -> PASS
    r2 = check_ranges(df, ["edge"], {"edge": (10, 60)}, cfg)
    assert r2["status"] == "PASS"


def test_levels_flags_long_tail_and_missing_check_warns():
    df, num, cat = synthetic.make_long_tail(n=3_000, n_brands=40)
    r = check_levels(df, df["click"], cat, AuditConfig())
    assert r["status"] == "FAIL" and "bucket" in r["reason"].lower()

    df2 = pd.DataFrame({"a": [np.nan] * 30 + [1.0] * 70,
                        "b": np.arange(100, dtype=float)})
    r2 = check_missing(df2, ["a", "b"], AuditConfig())
    assert r2["status"] == "WARN" and "a=30%" in r2["reason"]


# ------------------------------------------------- scenario verdicts
def test_scenario_healthy_passes():
    df, num, cat = synthetic.make_healthy()
    rep, n_req, verdict = audit(df, "click", num, cat,
                                run_learning_curve=False)
    assert verdict.startswith("PASS")
    assert (rep["status"] != "FAIL").all()


def test_scenario_rare_clicks_fails_with_row_estimate():
    df, num, cat = synthetic.make_rare_clicks()
    rep, n_req, verdict = audit(df, "click", num, cat,
                                run_learning_curve=False)
    assert verdict.startswith("FAIL")
    failed = set(rep[rep.status == "FAIL"]["check"])
    assert {"precision", "EPV", "power"} <= failed
    assert n_req is not None and n_req > len(df)


def test_scenario_range_gap_fails_ranges():
    df, num, cat = synthetic.make_range_gap()
    rep, _, verdict = audit(df, "click", num, cat,
                            pred_ranges={"f_price": (10, 200),
                                         "f_novelty": (0, 10)},
                            run_learning_curve=False)
    assert rep.set_index("check").loc["ranges", "status"] == "FAIL"


def test_scenario_weak_features_learning_curve_flat():
    """The rows-vs-features separation: flat curve below target => FAIL
    with 'missing FEATURES' message."""
    df, num, cat = synthetic.make_weak_features()   # default 40k
    rep, _, verdict = audit(df, "click", num, cat, run_learning_curve=True)
    lc = rep.set_index("check").loc["learning_curve"]
    assert lc["status"] == "FAIL"
    assert "FEATURES" in lc["reason"]
    assert "INFORMATION" in verdict

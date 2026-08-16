"""Tests for stage 2: does the multivariate machinery recover the planted
structure of the pathology dataset -- clusters, dead proxies, the pure
interaction -- and survive messy real-world input?"""

import numpy as np
import pandas as pd
import pytest

from click_audit.multivariate import (association_matrix, cluster_features,
                                      compute_vif, encode_features,
                                      fit_logistic_inference, interaction_lrt,
                                      run_multivariate)
from click_audit.sufficiency import AuditConfig
from click_audit import synthetic

N = 10_000  # enough rows for stable structure, small enough to be fast


@pytest.fixture(scope="module")
def demo():
    df, num, cat = synthetic.make_pathology_demo(n=N)
    return df, num, cat


@pytest.fixture(scope="module")
def mv(demo):
    """One shared full stage-2 run with fast settings."""
    df, num, cat = demo
    cfg = AuditConfig(perm_repeats=2, lgbm_estimators=250,
                      shap_interaction_rows=800, top_interaction_pairs=4)
    return run_multivariate(df, "click", num, cat, cfg)


# ------------------------------------------------------------- clusters
def test_clusters_group_the_planted_twins(demo, mv):
    labels = mv["clusters"]
    assert labels["f_price"] == labels["f_price_dup"]        # r ~ 0.97
    assert labels["f_rating"] == labels["f_popularity"]      # r ~ 0.75
    assert labels["f_price"] != labels["f_rating"]
    # independent features stay alone
    for f in ["f_noise", "f_novelty", "brand", "device"]:
        assert (labels == labels[f]).sum() == 1


def test_vif_flags_the_duplicated_pair(demo, mv):
    vif = mv["vif"]
    assert vif["f_price"] > 5 and vif["f_price_dup"] > 5     # severe
    assert vif["f_noise"] < 2                                # clean


# ------------------------------------------------- adjusted linear model
def test_logit_kills_proxies_keeps_drivers(mv):
    tab = mv["logit"]
    assert tab.loc["f_price", "p"] < 0.01          # real driver survives
    assert tab.loc["f_rating", "p"] < 1e-4
    assert tab.loc["f_price_dup", "p"] > 0.05      # duplicate dies
    assert tab.loc["f_popularity", "p"] > 0.05     # proxy dies
    # U-shape: the *linear* term is (near) blind. At finite n a slightly
    # asymmetric U can leak a small linear component, so test effect size,
    # not an exact p cutoff: novelty's slope is tiny next to price's.
    assert abs(tab.loc["f_novelty", "coef"]) < 0.2 * abs(tab.loc["f_price", "coef"])
    # odds ratio direction: price hurts, rating helps
    assert tab.loc["f_price", "odds_ratio"] < 1
    assert tab.loc["f_rating", "odds_ratio"] > 1


# ------------------------------------------------------------ GBM layer
def test_gbm_sees_what_logit_cannot(mv):
    """SHAP puts real weight on the U-shaped feature the logit called null."""
    shap_by_col = mv["shap_mean"]
    assert mv["auc_test"] > 0.66                   # near the known ceiling
    assert shap_by_col["f_novelty"] > shap_by_col["f_noise"] * 2


def test_permutation_cluster_vs_single(mv):
    """Twins hide behind each other one-by-one; the joint shuffle does not."""
    ps, pc = mv["perm_single"], mv["perm_cluster"]
    labels = mv["clusters"]
    rating_cluster = f"cluster_{labels['f_rating']}"
    # backup rerouting: popularity alone looks tiny, the team does not
    assert ps["f_popularity"] < pc[rating_cluster]
    assert pc[rating_cluster] > 0.01
    # noise buys nothing
    assert ps["f_noise"] < 0.005


# ----------------------------------------------------------- interaction
def test_lrt_confirms_planted_interaction_and_rejects_absent_one(demo):
    df, num, cat = demo
    hit = interaction_lrt(df, "click", "f_delivery_days", "device", cat)
    miss = interaction_lrt(df, "click", "f_price", "f_rating", cat)
    assert hit["p_interaction"] < 1e-4
    assert miss["p_interaction"] > 0.01


def test_run_multivariate_surfaces_the_interaction(mv):
    inter = mv["interactions"]
    assert inter is not None and len(inter) > 0
    pairs = {frozenset((r["feat_a"], r["feat_b"])): r["p_interaction"]
             for _, r in inter.iterrows()}
    key = frozenset(("f_delivery_days", "device"))
    assert key in pairs and pairs[key] < 0.01


# ------------------------------------------------------- messy input
def test_encode_features_handles_nan_and_bad_names():
    df = pd.DataFrame({
        "price ($)": [1.0, 2.0, np.nan, 4.0],          # space + symbol + NaN
        "class": ["a", None, "b", "a"],                # keyword + NaN level
    })
    X, mapping = encode_features(df, ["price ($)"], ["class"])
    assert not X.isna().any().any()                    # imputed
    assert all(c.replace("_", "").isalnum() for c in X.columns)
    # NaN became a "__MISSING__" level: 3 levels -> 2 dummies (drop_first
    # may pick __MISSING__ itself as the reference category)
    assert len(mapping["class"]) == 2
    # mapping points at real columns of X
    for cols in mapping.values():
        for c in cols:
            assert c in X.columns


def test_interaction_lrt_survives_keyword_column_names():
    rng = np.random.default_rng(0)
    n = 2_000
    df = pd.DataFrame({
        "class": rng.choice(["a", "b"], n),
        "import": rng.normal(size=n),
    })
    logit = -1.0 + 0.5 * df["import"] * (df["class"] == "a")
    df["click"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    res = interaction_lrt(df, "click", "import", "class", ["class"])
    assert res["p_interaction"] < 0.05                 # planted, recovered


def test_association_matrix_and_vif_shapes(demo):
    df, num, cat = demo
    A = association_matrix(df.sample(3000, random_state=0), num, cat)
    assert A.shape == (len(num) + len(cat),) * 2
    assert np.allclose(np.diag(A.values), 1.0)
    assert ((A.values >= -1e-9) & (A.values <= 1 + 1e-9)).all()

"""Stage 2 -- bivariate & multivariate analysis: click ~ ALL features jointly.

Stage 1 measured MARGINAL association (one feature at a time). This stage:

  BIVARIATE   : feature <-> feature structure -- association matrix, VIF,
                hierarchical clustering into redundancy ("tug-of-war") teams.
  MULTIVARIATE: adjusted linear effects (logistic regression with inference),
                flexible effects (LightGBM + SHAP), importance measured at the
                honest unit (per feature AND per cluster: joint permutation,
                drop-cluster retrain), and interaction detection
                (SHAP screen -> likelihood-ratio confirmation).

Key ideas encoded here (see README for the full story):
  * marginal != adjusted: proxies of true drivers die after adjustment;
  * correlated features split credit arbitrarily -- measure clusters, not twins;
  * a linear model cannot see U-shapes or interactions; the GBM+SHAP layer can,
    but has no p-values; the LRT confirms what SHAP suggests.

Demo: python -m click_audit.multivariate
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


# ======================================================================
# 1. BIVARIATE: mixed-type association matrix
# ======================================================================
def correlation_ratio(cat, y) -> float:
    """eta = sqrt(between-group SS / total SS): association categorical->numeric.
    For a binary y this equals |point-biserial r|; it is the ANOVA R."""
    y = np.asarray(y, float)
    cat = np.asarray(cat)
    ybar = y.mean()
    sst = ((y - ybar) ** 2).sum()
    if sst == 0:
        return 0.0
    ssb = 0.0
    for g in np.unique(cat):
        yg = y[cat == g]
        ssb += len(yg) * (yg.mean() - ybar) ** 2
    return float(np.sqrt(ssb / sst))


def cramers_v_pair(a, b) -> float:
    """Cramer's V between two categorical series (no Yates correction:
    we want an unbiased *measure*, not a conservative test)."""
    ct = pd.crosstab(pd.Series(a).astype(str), pd.Series(b).astype(str))
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    denom = n * (min(ct.shape) - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0


def association_matrix(df: pd.DataFrame, numeric_cols,
                       categorical_cols) -> pd.DataFrame:
    """Symmetric matrix in [0,1]. num-num: |Pearson|; num-cat: eta; cat-cat: V.
    All three are 'shared variance' measures, so mixing them on one scale is
    meaningful for *screening* redundancy (not exact equivalence)."""
    cols = list(numeric_cols) + list(categorical_cols)
    A = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, ci in enumerate(cols):
        for cj in cols[i + 1:]:
            ci_num, cj_num = ci in numeric_cols, cj in numeric_cols
            sub = df[[ci, cj]].dropna()
            if ci_num and cj_num:
                v = abs(stats.pearsonr(sub[ci], sub[cj])[0])
            elif ci_num != cj_num:                       # mixed pair
                num, cat = (ci, cj) if ci_num else (cj, ci)
                v = correlation_ratio(sub[cat], sub[num])
            else:
                v = cramers_v_pair(sub[ci], sub[cj])
            A.loc[ci, cj] = A.loc[cj, ci] = v
    return A


# ======================================================================
# 2. VIF (computed on the encoded design matrix)
# ======================================================================
def compute_vif(X: pd.DataFrame) -> pd.Series:
    """VIF_j = 1 / (1 - R2_j), R2_j from regressing column j on all others.
    sqrt(VIF_j) = factor by which collinearity inflates SE(beta_j)."""
    out = {}
    for col in X.columns:
        others = X.drop(columns=col)
        r2 = LinearRegression().fit(others, X[col]).score(others, X[col])
        out[col] = np.inf if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return pd.Series(out, name="VIF").sort_values(ascending=False)


# ======================================================================
# 3. Feature clustering on distance = 1 - association
# ======================================================================
def cluster_features(assoc: pd.DataFrame, threshold: float = 0.7):
    """Average-linkage hierarchical clustering; features with association
    > threshold end up in one cluster. Returns (labels Series, linkage Z).

    The clusters become the unit of importance analysis: correlated twins
    split credit arbitrarily, so importance is only trustworthy per team."""
    D = 1.0 - assoc.values
    D = (D + D.T) / 2.0                      # defensive symmetrization
    np.fill_diagonal(D, 0.0)
    Z = hierarchy.linkage(squareform(D, checks=False), method="average")
    labels = hierarchy.fcluster(Z, t=1.0 - threshold, criterion="distance")
    return pd.Series(labels, index=assoc.index, name="cluster"), Z


# ======================================================================
# helpers: encoding (shared by logistic, GBM, importances)
# ======================================================================
def encode_features(df, numeric_cols, categorical_cols, standardize=True):
    """z-score numerics (comparable coefficients), one-hot categoricals
    (drop_first -> reference category, avoids the exact-collinearity trap).

    Robustness for real-world data:
      * numeric NaN  -> median-imputed (the audit must not crash on holes;
        the 'missing' sufficiency check reports them separately);
      * categorical NaN -> its own "__MISSING__" level;
      * column names sanitized (LightGBM rejects some characters).

    Returns (X, mapping original feature -> list of its encoded columns).
    """
    parts, mapping = [], {}
    for c in numeric_cols:
        x = df[c].astype(float)
        x = x.fillna(x.median())                      # median-impute holes
        sd = x.std(ddof=0)
        z = (x - x.mean()) / sd if (standardize and sd > 0) else x
        parts.append(z.rename(c))
        mapping[c] = [c]
    for c in categorical_cols:
        s = df[c].where(df[c].notna(), "__MISSING__").astype(str)
        d = pd.get_dummies(s, prefix=c, drop_first=True).astype(float)
        parts.append(d)
        mapping[c] = list(d.columns)
    X = pd.concat(parts, axis=1)

    # sanitize names: keep LightGBM and downstream reporting happy
    clean, seen = {}, set()
    for col in X.columns:
        new = re.sub(r"[^0-9a-zA-Z_]+", "_", str(col))
        while new in seen:
            new += "_"
        seen.add(new)
        clean[col] = new
    X = X.rename(columns=clean)
    mapping = {f: [clean[c] for c in cols] for f, cols in mapping.items()}
    return X, mapping


# ======================================================================
# 4. Multivariate additive: logistic regression with inference
# ======================================================================
def fit_logistic_inference(X: pd.DataFrame, y: pd.Series):
    """statsmodels Logit -> tidy table with coef, SE, z, p, odds ratio, CI.
    Numerics are z-scored, so exp(coef) = odds multiplier per +1 SD,
    holding every other column fixed (that clause IS the adjustment)."""
    import statsmodels.api as sm
    res = sm.Logit(y.astype(float), sm.add_constant(X)).fit(disp=0)
    tab = pd.DataFrame({
        "coef": res.params, "SE": res.bse, "z": res.tvalues, "p": res.pvalues,
        "odds_ratio": np.exp(res.params),
        "OR_lo95": np.exp(res.params - 1.96 * res.bse),
        "OR_hi95": np.exp(res.params + 1.96 * res.bse),
    })
    return res, tab.drop(index="const")


# ======================================================================
# 5. Flexible model: LightGBM + SHAP
# ======================================================================
def fit_gbm(X_tr, y_tr, X_te, y_te, seed=0, n_estimators=400):
    """Gradient boosting = the shape-and-interaction-capable layer."""
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
        class_weight="balanced", random_state=seed, verbose=-1)
    model.fit(X_tr, y_tr)
    return model, roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])


def shap_values_of(model, X):
    """Return (n, p) SHAP matrix in log-odds units, robust to SHAP versions
    that return a list [class0, class1] instead of one array."""
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:                      # (n, p, 2) layout in some versions
        sv = sv[:, :, 1]
    return sv


def shap_interaction_ranking(model, X, top=6):
    """Mean |SHAP interaction value| per pair (i<j) -> top interacting pairs.
    Exact for trees; O(n * p^2), so pass a subsample. This is a SCREEN with
    no p-values -- confirm candidates with interaction_lrt()."""
    import shap
    iv = shap.TreeExplainer(model).shap_interaction_values(X)
    if isinstance(iv, list):
        iv = iv[1]
    M = np.abs(iv).mean(axis=0)           # (p, p)
    rows = []
    cols = list(X.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rows.append((cols[i], cols[j], M[i, j]))
    return (pd.DataFrame(rows, columns=["feat_a", "feat_b",
                                        "mean_abs_interaction"])
            .sort_values("mean_abs_interaction", ascending=False).head(top)
            .reset_index(drop=True))


# ======================================================================
# 6. Permutation importance: single columns and whole clusters
# ======================================================================
def permutation_importance_auc(model, X, y, col_groups: dict,
                               n_repeats=5, seed=0):
    """AUC drop when the columns of a group are shuffled JOINTLY with one
    shared row permutation. Joint shuffle preserves the group's internal
    correlation while severing group<->target and group<->rest links --
    this is the fix for correlated features hiding behind each other."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for name, cols in col_groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp.loc[:, cols] = X[cols].to_numpy()[perm]
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        out[name] = float(np.mean(drops))
    return base, pd.Series(out, name="auc_drop").sort_values(ascending=False)


# ======================================================================
# 7. Drop-cluster retrain: unique information of a feature block
# ======================================================================
def drop_cluster_importance(X_tr, y_tr, X_te, y_te, col_groups: dict, seed=0):
    """Retrain WITHOUT the block -> AUC loss = signal no other feature can
    replace. Near zero for a block with a correlated twin outside it
    (redundant), large for irreplaceable blocks."""
    _, base = fit_gbm(X_tr, y_tr, X_te, y_te, seed)
    out = {}
    for name, cols in col_groups.items():
        keep = [c for c in X_tr.columns if c not in cols]
        _, auc = fit_gbm(X_tr[keep], y_tr, X_te[keep], y_te, seed)
        out[name] = base - auc
    return base, pd.Series(out, name="auc_loss_when_dropped").sort_values(
        ascending=False)


# ======================================================================
# 8. Likelihood-ratio test for one interaction
# ======================================================================
def interaction_lrt(df, click_col, f_a, f_b, categorical_cols):
    """H0: click ~ A + B (additive)  vs  H1: click ~ A * B (with interaction).
    LRT = 2*(ll_full - ll_reduced) ~ chi2 with df = #interaction terms.

    Note: this is the PAIR-ONLY (unadjusted) version. On real data, consider
    adding your other covariates to both formulas."""
    import statsmodels.formula.api as smf

    def term(f):
        q = f'Q("{f}")'          # Q() protects names with spaces / keywords
        return f"C({q})" if f in categorical_cols else q

    a, b = term(f_a), term(f_b)
    lhs = f'Q("{click_col}")'
    sub = df[[click_col, f_a, f_b]].dropna()
    red = smf.logit(f"{lhs} ~ {a} + {b}", data=sub).fit(disp=0)
    full = smf.logit(f"{lhs} ~ {a} * {b}", data=sub).fit(disp=0)
    lam = 2 * (full.llf - red.llf)
    dof = int(full.df_model - red.df_model)
    return {"feat_a": f_a, "feat_b": f_b, "LRT": lam, "dof": dof,
            "p_interaction": float(stats.chi2.sf(lam, dof))}


# ======================================================================
# One-call stage-2 runner (used by click_audit.report.DatasetAudit)
# ======================================================================
def run_multivariate(df, target, numeric_cols, categorical_cols, cfg=None):
    """Run the full stage-2 pipeline; return a dict of results.

    cfg is any object with OPTIONAL attributes (missing ones get defaults):
        cluster_threshold, perm_repeats, run_drop_cluster,
        run_shap_interactions, shap_interaction_rows, top_interaction_pairs,
        vif_max_cols, lgbm_estimators, test_size, random_state
    """
    g = lambda name, d: getattr(cfg, name, d)
    y = df[target]
    out: dict = {}

    # -- bivariate structure ------------------------------------------
    out["association"] = association_matrix(df, numeric_cols, categorical_cols)
    out["clusters"], out["linkage"] = cluster_features(
        out["association"], g("cluster_threshold", 0.7))

    # -- shared encoding ----------------------------------------------
    X, mapping = encode_features(df, numeric_cols, categorical_cols)
    out["mapping"] = mapping
    col2feat = {c: f for f, cols in mapping.items() for c in cols}

    # VIF is p regressions of size n x p -- skip for very wide matrices
    out["vif"] = compute_vif(X) if X.shape[1] <= g("vif_max_cols", 80) else None

    # -- adjusted linear effects (can fail under perfect separation) ---
    try:
        _, out["logit"] = fit_logistic_inference(X, y)
        out["logit_error"] = None
    except Exception as e:                    # keep the audit alive
        out["logit"], out["logit_error"] = None, str(e)

    # -- flexible model + SHAP -----------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=g("test_size", 0.25), stratify=y,
        random_state=g("random_state", 0))
    model, out["auc_test"] = fit_gbm(
        X_tr, y_tr, X_te, y_te, seed=g("random_state", 0),
        n_estimators=g("lgbm_estimators", 400))
    sv = shap_values_of(model, X_te)
    out["shap_mean"] = pd.Series(np.abs(sv).mean(axis=0), index=X_te.columns)

    # -- importance at both units: feature and cluster ------------------
    single = {f: cols for f, cols in mapping.items()}
    labels = out["clusters"]
    clust = {f"cluster_{cid}": sum((mapping[f] for f in
             labels.index[labels == cid]), [])
             for cid in sorted(labels.unique())}
    _, out["perm_single"] = permutation_importance_auc(
        model, X_te, y_te, single, n_repeats=g("perm_repeats", 3),
        seed=g("random_state", 0))
    _, out["perm_cluster"] = permutation_importance_auc(
        model, X_te, y_te, clust, n_repeats=g("perm_repeats", 3),
        seed=g("random_state", 0))

    out["drop_cluster"] = None
    if g("run_drop_cluster", True):
        _, out["drop_cluster"] = drop_cluster_importance(
            X_tr, y_tr, X_te, y_te, clust, seed=g("random_state", 0))

    # -- interactions: SHAP screen -> LRT confirmation ------------------
    # Pairs inside one cluster are collinearity artifacts and are skipped.
    out["interactions"] = None
    if g("run_shap_interactions", True):
        rows = min(g("shap_interaction_rows", 1200), len(X_te))
        raw = shap_interaction_ranking(model, X_te.iloc[:rows], top=50)
        agg: dict = {}
        for _, r in raw.iterrows():
            fa, fb = col2feat[r["feat_a"]], col2feat[r["feat_b"]]
            if fa == fb or labels[fa] == labels[fb]:
                continue                       # same feature / same team
            key = tuple(sorted((fa, fb)))
            agg[key] = agg.get(key, 0.0) + r["mean_abs_interaction"]
        pairs = sorted(agg.items(), key=lambda kv: -kv[1])
        pairs = pairs[:g("top_interaction_pairs", 3)]
        recs = []
        for (fa, fb), strength in pairs:
            try:
                t = interaction_lrt(df, target, fa, fb, categorical_cols)
                p_int = t["p_interaction"]
            except Exception:
                p_int = np.nan
            recs.append({"feat_a": fa, "feat_b": fb,
                         "shap_strength": strength, "p_interaction": p_int})
        out["interactions"] = pd.DataFrame(recs)
    return out


# ------------------------------------------------------------------ demo
if __name__ == "__main__":
    # Run with: python -m click_audit.multivariate
    from .synthetic import make_pathology_demo

    df, num, cat = make_pathology_demo(20_000)
    res = run_multivariate(df, "click", num, cat)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    fmt = "{:.4f}".format
    print("=== clusters (tug-of-war teams) ===")
    for cid in sorted(res["clusters"].unique()):
        print(f"  cluster {cid}:",
              list(res["clusters"].index[res["clusters"] == cid]))
    print("\n=== VIF (collinearity severity) ===")
    print(res["vif"].round(2).to_string())
    print("\n=== logistic regression (adjusted effects) ===")
    with pd.option_context("display.float_format", fmt):
        print(res["logit"])
    print(f"\n=== LightGBM test AUC = {res['auc_test']:.4f} ===")
    print("\nmean |SHAP| per encoded column:")
    print(res["shap_mean"].sort_values(ascending=False).round(4).to_string())
    print("\npermutation AUC drop -- clusters shuffled jointly:")
    print(res["perm_cluster"].round(4).to_string())
    if res["drop_cluster"] is not None:
        print("\nAUC loss when a cluster is removed and model retrained:")
        print(res["drop_cluster"].round(4).to_string())
    print("\ntop cross-cluster interactions (SHAP screen + LRT p-value):")
    with pd.option_context("display.float_format", fmt):
        print(res["interactions"])

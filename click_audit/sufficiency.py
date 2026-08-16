"""Stage 3 -- data sufficiency: do you have ENOUGH data, and if not, what kind?

Seven checks, each with a PASS / WARN / FAIL verdict, a plain-English reason,
and (when data is the problem) an estimate of the rows you actually need:

1. PRECISION : is overall CTR known within the margin you want?
               n_required = 1.96^2 * (1-p) / (p * rel_margin^2)
2. EPV       : events (clicks) per model parameter >= 20 (10 = warning).
               n_required = min_epv * k / p
3. LEVELS    : does every categorical level have enough clicks (n*s*p)?
               + Good-Turing unseen-level mass = (#levels seen once) / n
4. RANGES    : is every part of the numeric prediction range supported by
               training rows (no extrapolation, no internal gaps)?
5. MISSING   : share of NaN per feature (silent row loss / imputation risk).
6. POWER     : can you detect the CTR differences you care about?
               n_per_group = 16 * p(1-p) / delta^2
7. LEARNING CURVE : train on growing fractions; rising = more rows help,
               flat above target AUC = enough, flat below = missing FEATURES.

The distinction the last check makes is the most valuable one: it separates
"spend money on data collection" from "spend money on new signals".

Demo (six engineered failure scenarios): python -m click_audit.sufficiency
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
@dataclass
class AuditConfig:
    """One config object for the whole package (stages 1-3 + report).

    Sufficiency thresholds (conventions -- tune to your business needs):
    """
    target_rel_margin: float = 0.10   # want CTR known within +-10% (relative)
    min_epv: int = 20                 # clicks per parameter (10 = warn floor)
    min_clicks_per_level: int = 20    # per categorical level
    unseen_mass_max: float = 0.001    # Good-Turing: tolerated unseen-level share
    min_rows_per_range_bin: int = 50  # per decile of the prediction range
    max_missing_frac: float = 0.20    # tolerated NaN share per feature
    target_delta_rel: float = 0.10    # want to detect a 10% relative CTR diff
    power_group_share: float = 0.5    # size of the smaller group compared
    target_auc: float = 0.65          # AUC you need from the model
    lc_fractions: tuple = (0.05, 0.10, 0.20, 0.40, 0.70, 1.00)
    lc_rise_eps: float = 0.004        # AUC gain that still counts as "rising"

    # Pipeline knobs (stage 2 + report orchestration):
    run_univariate: bool = True       # stage 1 in DatasetAudit.run()
    run_multivariate: bool = True     # stage 2 in DatasetAudit.run()
    run_learning_curve: bool = True   # check 7 (costs several model fits)
    run_drop_cluster: bool = True     # retrain-without-cluster importance
    run_shap_interactions: bool = True
    shap_interaction_rows: int = 1200  # subsample for O(n*p^2) interactions
    top_interaction_pairs: int = 3    # pairs confirmed with the LRT
    cluster_threshold: float = 0.7    # association above this = one team
    vif_max_cols: int = 80            # skip VIF for wider design matrices
    perm_repeats: int = 3             # permutation-importance repeats
    lgbm_estimators: int = 400        # trees in the GBM
    test_size: float = 0.25
    random_state: int = 0


def _res(check, status, measured, required, reason, n_req=None):
    """Uniform result record for one check."""
    return {"check": check, "status": status, "measured": measured,
            "required": required, "reason": reason, "n_req": n_req}


# ---------------------------------------------------------------- checks
def check_precision(y, cfg):
    """Check 1: relative 95% margin of the overall CTR estimate."""
    n, p = len(y), y.mean()
    if p == 0:
        return _res("precision", "FAIL", "0 clicks", "-",
                    "No clicks at all: nothing can be estimated.", None)
    rel_m = 1.96 * np.sqrt((1 - p) / (n * p))          # relative 95% margin
    n_req = int(np.ceil(1.96**2 * (1 - p) / (p * cfg.target_rel_margin**2)))
    status = "PASS" if rel_m <= cfg.target_rel_margin else "FAIL"
    reason = (f"CTR={p:.4f} known to +-{rel_m*100:.1f}% (relative). "
              + ("Good enough." if status == "PASS" else
                 f"Target +-{cfg.target_rel_margin*100:.0f}% needs "
                 f"~{n_req:,} rows."))
    return _res("precision", status, f"+-{rel_m*100:.1f}%",
                f"+-{cfg.target_rel_margin*100:.0f}%", reason,
                None if status == "PASS" else n_req)


def count_parameters(df, numeric_cols, categorical_cols):
    """k = numerics + (levels-1) per categorical (drop-first dummy coding)."""
    return len(numeric_cols) + sum(df[c].nunique() - 1
                                   for c in categorical_cols)


def check_epv(df, y, numeric_cols, categorical_cols, cfg):
    """Check 2: events (minority class) per model parameter."""
    k = count_parameters(df, numeric_cols, categorical_cols)
    events = int(min(y.sum(), (1 - y).sum()))
    epv = events / k if k else np.inf
    p = y.mean()
    n_req = int(np.ceil(cfg.min_epv * k / p)) if p > 0 else None
    status = "PASS" if epv >= cfg.min_epv else ("WARN" if epv >= 10 else "FAIL")
    reason = (f"{events:,} clicks / {k} parameters = {epv:.1f} events per "
              f"variable. "
              + ("Stable fit." if status == "PASS" else
                 f"Need >= {cfg.min_epv}: ~{n_req:,} rows at this CTR, "
                 f"or reduce parameters (bucket rare category levels)."))
    return _res("EPV", status, f"{epv:.1f}", f">={cfg.min_epv}", reason,
                None if status == "PASS" else n_req)


def check_levels(df, y, categorical_cols, cfg):
    """Check 3: clicks per categorical level (n*s*p) + unseen-level risk."""
    n, p = len(df), y.mean()
    worst, msgs, n_req = "PASS", [], None
    for c in categorical_cols:
        clicks = df.groupby(c, observed=True)[y.name].sum()
        counts = df[c].value_counts()
        thin = clicks[clicks < cfg.min_clicks_per_level]
        singletons = int((counts == 1).sum())
        unseen = singletons / n                       # Good-Turing estimate
        if len(thin) or unseen > cfg.unseen_mass_max:
            worst = "FAIL"
            s_min = cfg.min_clicks_per_level / (n * p) if p > 0 else np.nan
            if not np.isfinite(s_min) or s_min >= 0.5:
                fix = (f"At this CTR even a 100%-share level cannot reach "
                       f"{cfg.min_clicks_per_level} clicks -- the binding "
                       f"problem is total clicks (see precision/EPV), not "
                       f"bucketing.")
            else:
                smallest_share = counts.min() / n
                n_req_c = int(np.ceil(
                    cfg.min_clicks_per_level / (smallest_share * p)))
                fix = (f"Fix: bucket levels with share <{s_min*100:.2f}% into "
                       f"OTHER (cheap), or collect ~{n_req_c:,} rows to keep "
                       f"the rarest level separate (usually not worth it).")
            msgs.append(
                f"'{c}': {len(thin)}/{len(clicks)} levels have <"
                f"{cfg.min_clicks_per_level} clicks; unseen-level risk "
                f"(Good-Turing) = {unseen:.4f}. {fix}")
        else:
            msgs.append(f"'{c}': all {len(clicks)} levels have >="
                        f"{cfg.min_clicks_per_level} clicks; unseen risk "
                        f"{unseen:.4f}.")
    if not msgs:
        msgs.append("no categorical features to check.")
    return _res("levels", worst,
                "; ".join(f"{c}:{df[c].nunique()} lvls"
                          for c in categorical_cols) or "-",
                f">={cfg.min_clicks_per_level} clicks/level",
                " | ".join(msgs), n_req)


def check_ranges(df, numeric_cols, pred_ranges, cfg):
    """Check 4: training support across each numeric PREDICTION range."""
    pred_ranges = pred_ranges or {}
    worst, msgs = "PASS", []
    for c in numeric_cols:
        x = df[c].dropna()
        lo, hi = pred_ranges.get(c, (x.quantile(0.005), x.quantile(0.995)))
        uniq = np.sort(x.unique())
        uniq = uniq[(uniq >= lo) & (uniq <= hi)]
        if len(uniq) <= 12:
            # Discrete feature (e.g. integer days 1..9): equal-width bins
            # between the values are empty by construction, not a data gap.
            # Check support at each observed VALUE instead.
            vc = x.value_counts()
            thin = [v for v in uniq if vc.get(v, 0) < cfg.min_rows_per_range_bin]
            if thin:
                worst = "FAIL"
                msgs.append(
                    f"'{c}' (discrete, {len(uniq)} values): "
                    f"{len(thin)} value(s) in the prediction range "
                    f"[{lo:.1f},{hi:.1f}] have <{cfg.min_rows_per_range_bin} "
                    f"training rows: {', '.join(f'{v:g}' for v in thin[:6])}"
                    f"{'...' if len(thin) > 6 else ''}. The model would "
                    f"extrapolate there. Fix: collect data for those values "
                    f"or restrict predictions to the covered ones.")
            continue
        edges = np.linspace(lo, hi, 11)     # 10 bins of the PREDICTION range
        counts, _ = np.histogram(x, bins=edges)
        bad = counts < cfg.min_rows_per_range_bin
        if bad.any():
            worst = "FAIL"
            gaps = [f"[{edges[i]:.1f},{edges[i+1]:.1f})"
                    for i in range(10) if bad[i]]
            msgs.append(
                f"'{c}': {bad.sum()}/10 bins of the prediction range "
                f"[{lo:.1f},{hi:.1f}] have <{cfg.min_rows_per_range_bin} "
                f"training rows: {', '.join(gaps[:4])}"
                f"{'...' if len(gaps) > 4 else ''}. The model would "
                f"extrapolate there. Fix: collect data in the gaps or "
                f"restrict predictions to the covered range.")
    if not msgs:
        msgs.append("all numeric prediction ranges supported by training rows.")
    return _res("ranges", worst, f"{len(numeric_cols)} features checked",
                f">={cfg.min_rows_per_range_bin} rows/bin",
                " | ".join(msgs), None)


def check_missing(df, feature_cols, cfg):
    """Check 5: NaN share per feature (silent row loss / imputation risk)."""
    if not feature_cols:
        return _res("missing", "PASS", "-", f"<={cfg.max_missing_frac:.0%}",
                    "no features to check.", None)
    frac = df[feature_cols].isna().mean().sort_values(ascending=False)
    bad = frac[frac > cfg.max_missing_frac]
    if len(bad) == 0:
        return _res("missing", "PASS", f"max {frac.iloc[0]:.1%} NaN",
                    f"<={cfg.max_missing_frac:.0%}",
                    "No feature exceeds the missing-value threshold.", None)
    top = ", ".join(f"{c}={v:.0%}" for c, v in bad.head(3).items())
    return _res("missing", "WARN", f"{len(bad)} features over limit",
                f"<={cfg.max_missing_frac:.0%}",
                f"High missingness: {top}. Rows with NaN are silently lost "
                f"or imputed downstream. Fix: repair the logging pipeline, "
                f"or impute + add a 'was_missing' indicator feature.", None)


def check_power(y, cfg):
    """Check 6: minimum detectable CTR difference vs the one you care about."""
    n, p = len(y), y.mean()
    delta = cfg.target_delta_rel * p              # absolute CTR diff of interest
    n_group_req = int(np.ceil(16 * p * (1 - p) / delta**2)) if delta > 0 else None
    n_small = int(n * min(cfg.power_group_share, 1 - cfg.power_group_share))
    mde = np.sqrt(16 * p * (1 - p) / n_small) if n_small else np.inf
    status = "PASS" if n_small >= (n_group_req or np.inf) else "FAIL"
    n_req = None if status == "PASS" else int(np.ceil(
        n_group_req / min(cfg.power_group_share, 1 - cfg.power_group_share)))
    reason = (f"Smallest detectable CTR difference with current groups: "
              f"{mde:.4f} (abs). You asked to detect {delta:.4f}. "
              + ("OK." if status == "PASS" else
                 f"Need ~{n_group_req:,} rows per group => ~{n_req:,} rows "
                 f"total."))
    return _res("power", status, f"MDE={mde:.4f}", f"delta={delta:.4f}",
                reason, n_req)


def check_learning_curve(df, y, numeric_cols, categorical_cols, cfg, seed=0):
    """Check 7: test AUC vs training size -- the empirical sufficiency test."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    import lightgbm as lgb

    X = pd.get_dummies(df[list(numeric_cols) + list(categorical_cols)],
                       columns=list(categorical_cols),
                       drop_first=True).astype(float)
    X = X.fillna(X.median(numeric_only=True))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed)
    pts = []
    for f in cfg.lc_fractions:
        m = max(int(len(X_tr) * f), 50)
        mdl = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.07,
                                 class_weight="balanced",
                                 random_state=seed, verbose=-1)
        mdl.fit(X_tr.iloc[:m], y_tr.iloc[:m])
        pts.append((m, roc_auc_score(y_te, mdl.predict_proba(X_te)[:, 1])))
    ns = np.array([a for a, _ in pts]); aucs = np.array([b for _, b in pts])
    rising = (aucs[-1] - aucs[-2] > cfg.lc_rise_eps) or \
             (aucs[-1] - aucs[-3] > 2 * cfg.lc_rise_eps)
    curve = ", ".join(f"{a}:{b:.3f}" for a, b in pts)
    note = (" Curve is noisy (few clicks per point); treat numbers as rough."
            if np.any(np.diff(aucs) < -0.02) else "")

    if aucs[-1] >= cfg.target_auc:                    # target already met
        extra = "still rising -- more rows are optional bonus" if rising else "flat"
        return _res("learning_curve", "PASS", f"AUC {aucs[-1]:.3f}",
                    f">={cfg.target_auc}",
                    f"Target reached: AUC {aucs[-1]:.3f} ({extra}) "
                    f"({curve}).{note}", None)

    if rising:                                        # below target, climbing
        n_req, tail = None, ""
        try:                                          # AUC(n) = A - B*n^(-b)
            from scipy.optimize import curve_fit
            fun = lambda n, A, B, b: A - B * n**(-b)
            (A, B, b), _ = curve_fit(
                fun, ns, aucs, p0=[aucs[-1] + 0.03, 1.0, 0.5],
                bounds=([aucs[-1], 1e-6, 0.05], [1.0, 1e3, 2.0]), maxfev=20000)
            if A > cfg.target_auc:
                n_fit = int((B / (A - cfg.target_auc))**(1 / b))
                if n_fit > 20 * ns[-1]:               # too far to trust
                    tail = (f" Power-law fit says ~{n_fit:,} rows -- far "
                            f"beyond reliable extrapolation; read as 'a lot "
                            f"more', collect in steps and re-check.")
                else:
                    n_req = n_fit
                    tail = (f" Power-law fit: plateau ~{A:.3f}; reaching AUC "
                            f"{cfg.target_auc} needs ~{n_req:,} training rows.")
            else:
                tail = (f" Power-law fit: plateau ~{A:.3f} < target "
                        f"{cfg.target_auc} => rows alone will not reach it; "
                        f"new features needed too.")
        except Exception:
            tail = " (extrapolation fit failed; collect more and re-check)"
        return _res("learning_curve", "WARN", f"AUC {aucs[-1]:.3f}, rising",
                    f">={cfg.target_auc}",
                    f"Below target and still rising ({curve}). More rows "
                    f"WILL help.{tail}{note}", n_req)

    return _res("learning_curve", "FAIL", f"AUC {aucs[-1]:.3f}, flat",
                f">={cfg.target_auc}",
                f"Curve is FLAT at {aucs[-1]:.3f} < target {cfg.target_auc} "
                f"({curve}). More rows will NOT help: the missing thing is "
                f"FEATURES (new signals), not rows.{note}", None)


# ----------------------------------------------------------------- audit
def audit(df, click_col, numeric_cols, categorical_cols,
          pred_ranges=None, cfg=None, run_learning_curve=True):
    """Run all sufficiency checks; return (report DataFrame, n_required, verdict)."""
    cfg = cfg or AuditConfig()
    y = df[click_col]
    checks = [
        check_precision(y, cfg),
        check_epv(df, y, numeric_cols, categorical_cols, cfg),
        check_levels(df, y, categorical_cols, cfg),
        check_ranges(df, numeric_cols, pred_ranges, cfg),
        check_missing(df, list(numeric_cols) + list(categorical_cols), cfg),
        check_power(y, cfg),
    ]
    if run_learning_curve:
        checks.append(check_learning_curve(df, y, numeric_cols,
                                           categorical_cols, cfg,
                                           seed=cfg.random_state))
    rep = pd.DataFrame(checks)

    n_reqs = [c["n_req"] for c in checks if c["n_req"]]
    fails = rep[rep.status == "FAIL"]["check"].tolist()
    warns = rep[rep.status == "WARN"]["check"].tolist()
    lc = next((c for c in checks if c["check"] == "learning_curve"), None)
    feature_gap = lc and lc["status"] == "FAIL"

    if fails:
        verdict = f"FAIL -- failed: {', '.join(fails)}"
        if warns:
            verdict += f"; warnings: {', '.join(warns)}"
        verdict += "."
        if feature_gap:
            verdict += (" Main gap is INFORMATION, not size: add features; "
                        "more rows will not reach the target AUC.")
        elif n_reqs and max(n_reqs) > len(df):
            verdict += (f" Estimated required size: ~{max(n_reqs):,} rows "
                        f"(have {len(df):,}).")
    elif warns:
        verdict = (f"PASS WITH WARNINGS ({', '.join(warns)}) -- core "
                   f"requirements met with {len(df):,} rows / "
                   f"{int(y.sum()):,} clicks; see reasons above.")
    else:
        verdict = (f"PASS -- data is sufficient: {len(df):,} rows / "
                   f"{int(y.sum()):,} clicks cover precision, parameters, "
                   f"levels, ranges, missingness and power.")
    return rep, (max(n_reqs) if n_reqs else None), verdict


def print_audit(title, df, click_col, num, cat, pred_ranges=None,
                cfg=None, run_lc=True):
    """Pretty console printout of one audit."""
    print("\n" + "=" * 78 + f"\nSCENARIO: {title}\n" + "=" * 78)
    p = df[click_col].mean()
    print(f"rows={len(df):,}  clicks={int(df[click_col].sum()):,}  CTR={p:.4f}")
    rep, n_req, verdict = audit(df, click_col, num, cat, pred_ranges,
                                cfg, run_lc)
    for _, r in rep.iterrows():
        print(f"[{r['status']:4}] {r['check']:<15} measured={r['measured']}  "
              f"required={r['required']}")
        print(f"       {r['reason']}")
    print(f"\nVERDICT: {verdict}")
    return rep, n_req, verdict


# ------------------------------------------------------------------ demo
if __name__ == "__main__":
    # Six engineered scenarios, one per failure mode. Run with:
    #     python -m click_audit.sufficiency
    from .synthetic import SCENARIOS

    for title, (df, num, cat, ranges) in SCENARIOS().items():
        print_audit(title, df, "click", num, cat, pred_ranges=ranges)

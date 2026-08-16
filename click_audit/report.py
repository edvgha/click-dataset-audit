"""The glue: run all three stages on one DataFrame and produce a verdict
report with explanations and concrete suggestions.

Usage
-----
    from click_audit import DatasetAudit, AuditConfig
    report = DatasetAudit(df, target="click").run()
    print(report.summary())          # console report
    report.to_markdown("report.md")  # same content as markdown

Each feature is classified into a ROLE by cross-referencing the three stages:

    driver           significant adjusted effect -- a real, unique signal
    redundant/proxy  strong alone but dead after adjustment, sits in a
                     correlation cluster with its twin(s): the data cannot
                     split credit inside the team
    interaction-only no main effect, but a confirmed interaction partner
    nonlinear/shape  invisible to location tests / linear logit, loud in
                     spread test or SHAP: U-shaped or similar effect
    noise            no signal in any lens
    weak/unclear     none of the above patterns is clean
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .sufficiency import AuditConfig, audit as sufficiency_audit
from .univariate import univariate_click_analysis
from .multivariate import run_multivariate

ALPHA = 0.05          # significance level used for role decisions
NOISE_PERM_EPS = 0.005  # permutation AUC drop below this = "buys nothing"
# 0.005 ~ the empirical repeat-to-repeat noise of permutation importance on
# datasets of this size; a pure-noise feature typically lands at +-0.004.
SHAP_SHARE_BIG = 0.08   # SHAP share that counts as "loud" for shape effects


# ----------------------------------------------------------------------
def _md_table(df: pd.DataFrame) -> str:
    """Minimal pipe-table renderer (avoids the tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------
@dataclass
class AuditReport:
    """Everything the audit found, plus rendering helpers."""
    n_rows: int
    n_clicks: int
    ctr: float
    sufficiency: pd.DataFrame
    n_required: int | None
    sufficiency_verdict: str
    uni_num: pd.DataFrame | None
    uni_cat: pd.DataFrame | None
    mv: dict | None
    roles: pd.DataFrame | None
    suggestions: list = field(default_factory=list)
    verdict: str = ""

    # ------------------------------------------------------------ console
    def summary(self) -> str:
        out = []
        out.append("=" * 78)
        out.append("CLICK DATASET AUDIT REPORT")
        out.append("=" * 78)
        out.append(f"rows={self.n_rows:,}  clicks={self.n_clicks:,}  "
                   f"CTR={self.ctr:.4f}")

        out.append("\n--- 1. DATA SUFFICIENCY " + "-" * 50)
        for _, r in self.sufficiency.iterrows():
            out.append(f"[{r['status']:4}] {r['check']:<15} "
                       f"measured={r['measured']}  required={r['required']}")
            out.append(f"       {r['reason']}")
        out.append(f"     => {self.sufficiency_verdict}")

        if self.roles is not None:
            out.append("\n--- 2. FEATURE ROLES (three lenses cross-referenced) "
                       + "-" * 20)
            out.append(self.roles.to_string())
            if self.mv is not None:
                out.append(f"\nmodel check: LightGBM test AUC = "
                           f"{self.mv['auc_test']:.4f} "
                           f"(ceiling of what these features explain)")
                inter = self.mv.get("interactions")
                if inter is not None and len(inter):
                    out.append("top cross-cluster interactions "
                               "(SHAP screen -> LRT confirmation):")
                    out.append(inter.round(4).to_string(index=False))

        out.append("\n--- 3. SUGGESTIONS " + "-" * 55)
        if self.suggestions:
            for i, s in enumerate(self.suggestions, 1):
                out.append(f"{i}. {s}")
        else:
            out.append("No changes needed.")

        out.append("\n--- FINAL VERDICT " + "-" * 56)
        out.append(self.verdict)
        return "\n".join(out)

    # ----------------------------------------------------------- markdown
    def to_markdown(self, path: str) -> str:
        md = ["# Click dataset audit report", "",
              f"- rows: **{self.n_rows:,}**",
              f"- clicks: **{self.n_clicks:,}**",
              f"- CTR: **{self.ctr:.4f}**", "",
              "## 1. Data sufficiency", "",
              _md_table(self.sufficiency[["check", "status", "measured",
                                          "required", "reason"]]), "",
              f"**Sufficiency verdict:** {self.sufficiency_verdict}", ""]
        if self.roles is not None:
            md += ["## 2. Feature roles", "",
                   _md_table(self.roles.reset_index()
                             .rename(columns={"index": "feature"})), ""]
            if self.mv is not None:
                md += [f"LightGBM test AUC: **{self.mv['auc_test']:.4f}** "
                       f"(ceiling of what these features explain)", ""]
                inter = self.mv.get("interactions")
                if inter is not None and len(inter):
                    md += ["Top cross-cluster interactions "
                           "(SHAP screen, LRT p-value):", "",
                           _md_table(inter.round(4)), ""]
        md += ["## 3. Suggestions", ""]
        md += [f"{i}. {s}" for i, s in enumerate(self.suggestions, 1)] or \
              ["No changes needed."]
        md += ["", "## Final verdict", "", self.verdict, ""]
        text = "\n".join(md)
        with open(path, "w") as f:
            f.write(text)
        return text


# ----------------------------------------------------------------------
class DatasetAudit:
    """Audit a classifier training dataset (pandas DataFrame + binary target).

    Parameters
    ----------
    df : DataFrame with features and the binary target column.
    target : name of the 0/1 target column ("click").
    numeric_cols, categorical_cols : optional; inferred from dtypes when None
        (non-numeric and bool dtypes are treated as categorical).
    pred_ranges : optional {feature: (lo, hi)} -- where you intend to PREDICT;
        used by the range-coverage check.
    cfg : AuditConfig with all thresholds and pipeline switches.
    """

    def __init__(self, df: pd.DataFrame, target: str = "click",
                 numeric_cols=None, categorical_cols=None,
                 pred_ranges=None, cfg: AuditConfig | None = None):
        if target not in df.columns:
            raise ValueError(f"target column '{target}' not in DataFrame")
        y = pd.to_numeric(df[target])
        if not set(y.dropna().unique()) <= {0, 1}:
            raise ValueError(f"target '{target}' must contain only 0/1")
        if y.isna().any():
            raise ValueError(f"target '{target}' contains NaN")

        self.df = df.copy()
        self.df[target] = y.astype(int)
        self.target = target
        feats = [c for c in df.columns if c != target]
        if categorical_cols is None:
            categorical_cols = [c for c in feats
                                if not pd.api.types.is_numeric_dtype(df[c])
                                or pd.api.types.is_bool_dtype(df[c])]
        if numeric_cols is None:
            numeric_cols = [c for c in feats if c not in categorical_cols]
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.pred_ranges = pred_ranges
        self.cfg = cfg or AuditConfig()

    # ------------------------------------------------------------------
    def run(self) -> AuditReport:
        """Run stages 1-3 (per config) and assemble the report."""
        cfg, df = self.cfg, self.df
        y = df[self.target]

        # -- stage 3: sufficiency (cheap checks first) -------------------
        suff, n_req, suff_verdict = sufficiency_audit(
            df, self.target, self.numeric_cols, self.categorical_cols,
            pred_ranges=self.pred_ranges, cfg=cfg,
            run_learning_curve=cfg.run_learning_curve)

        # -- stage 1: univariate -----------------------------------------
        uni_num = uni_cat = None
        if cfg.run_univariate:
            uni_num, uni_cat = univariate_click_analysis(
                df, click_col=self.target,
                feature_cols=self.numeric_cols + self.categorical_cols,
                categorical_cols=self.categorical_cols)

        # -- stage 2: multivariate ---------------------------------------
        mv = None
        if cfg.run_multivariate:
            mv = run_multivariate(df, self.target, self.numeric_cols,
                                  self.categorical_cols, cfg)

        roles = (self._feature_roles(uni_num, uni_cat, mv)
                 if (mv is not None and uni_num is not None) else None)
        suggestions = self._suggestions(suff, suff_verdict, roles, mv, n_req)
        verdict = self._final_verdict(suff_verdict, roles, mv)

        return AuditReport(
            n_rows=len(df), n_clicks=int(y.sum()), ctr=float(y.mean()),
            sufficiency=suff, n_required=n_req,
            sufficiency_verdict=suff_verdict,
            uni_num=uni_num, uni_cat=uni_cat, mv=mv, roles=roles,
            suggestions=suggestions, verdict=verdict)

    # ------------------------------------------------------------------
    def _feature_roles(self, uni_num, uni_cat, mv) -> pd.DataFrame:
        """Cross-reference the three stages into one role per feature."""
        mapping, clusters = mv["mapping"], mv["clusters"]
        shap_by = {f: float(mv["shap_mean"][cols].sum())
                   for f, cols in mapping.items()}
        total_shap = sum(shap_by.values()) or 1.0
        logit = mv["logit"]
        members_of = {cid: list(clusters.index[clusters == cid])
                      for cid in clusters.unique()}

        # confirmed interaction partners per feature
        partners: dict = {}
        inter = mv.get("interactions")
        if inter is not None:
            for _, r in inter.iterrows():
                p = r["p_interaction"]
                if p == p and p < 0.01:                    # confirmed
                    partners.setdefault(r["feat_a"], []).append(r["feat_b"])
                    partners.setdefault(r["feat_b"], []).append(r["feat_a"])

        nset = set(uni_num["feature"]) if uni_num is not None and \
            not uni_num.empty else set()
        cset = set(uni_cat["feature"]) if uni_cat is not None and \
            not uni_cat.empty else set()
        rows = {}
        for f in list(self.numeric_cols) + list(self.categorical_cols):
            # ---- univariate evidence (location + shape) ----------------
            if f in nset:
                r = uni_num.set_index("feature").loc[f]
                uni_loc = bool(r["p_adj_BH"] < ALPHA)
                uni_spread = bool(r.get("p_spread_adj_BH", 1.0) < ALPHA)
                loc_size = abs(float(r["cohens_d"]))
                uni_eff = f"d={r['cohens_d']:+.2f}"
            elif f in cset:
                r = uni_cat.set_index("feature").loc[f]
                uni_loc = bool(r["p_adj_BH"] < ALPHA)
                uni_spread = False
                loc_size = np.inf          # d undefined for categoricals
                uni_eff = f"V={r['cramers_v']:.3f}"
            else:                                  # skipped (constant etc.)
                uni_loc = uni_spread = False
                loc_size = np.inf
                uni_eff = "-"

            # ---- adjusted (logistic) evidence ---------------------------
            adj_p = (float(logit.loc[mapping[f], "p"].min())
                     if logit is not None else np.nan)
            adj_sig = bool(adj_p == adj_p and adj_p < ALPHA)

            share = shap_by[f] / total_shap
            perm = float(mv["perm_single"].get(f, 0.0))
            team = members_of[clusters[f]]
            in_team = len(team) > 1
            prt = sorted(set(partners.get(f, [])))

            # ---- role decision tree (order matters) ---------------------
            # The U-shape fingerprint (spread significant, location null OR
            # negligible, model uses it) is checked FIRST: at large n a tiny
            # linear leak of an asymmetric U reaches p<0.05 while completely
            # mischaracterizing the effect, so we gate on effect SIZE too.
            loc_null = (not uni_loc) or (loc_size < 0.10)  # |d|<0.1 ~ nothing
            if uni_spread and loc_null and perm > NOISE_PERM_EPS:
                role = "nonlinear/shape (invisible to linear tests)"
            elif adj_sig:
                role = "driver"
            elif in_team and (uni_loc or share > 0.03):
                others = ", ".join(m for m in team if m != f)
                role = f"redundant/proxy (cluster with {others})"
            elif prt:
                role = f"interaction-only (with {', '.join(prt)})"
            elif (uni_spread or share >= SHAP_SHARE_BIG) and loc_null \
                    and perm > NOISE_PERM_EPS:
                role = "nonlinear/shape (invisible to linear tests)"
            elif perm <= NOISE_PERM_EPS and not uni_loc and not uni_spread:
                role = "noise (no signal in any lens)"
            else:
                role = "weak/unclear"
            if prt and not role.startswith("interaction"):
                role += f" + interacts with {', '.join(prt)}"

            rows[f] = {"role": role, "univariate": uni_eff,
                       "p_adj_logit": (f"{adj_p:.4f}"
                                       if adj_p == adj_p else "-"),
                       "shap_share": f"{share:.1%}",
                       "perm_auc_drop": f"{perm:+.4f}",
                       "cluster": int(clusters[f])}
        return pd.DataFrame(rows).T

    # ------------------------------------------------------------------
    def _suggestions(self, suff, suff_verdict, roles, mv, n_req) -> list:
        """Turn every finding into a concrete next step."""
        sug = []
        # from failed/warned sufficiency checks (their reasons carry fixes)
        for _, r in suff.iterrows():
            if r["status"] in ("FAIL", "WARN"):
                sug.append(f"[{r['check']}] {r['reason']}")

        if roles is not None and mv is not None:
            clusters = mv["clusters"]
            for cid in sorted(clusters.unique()):
                team = list(clusters.index[clusters == cid])
                if len(team) > 1:
                    sug.append(
                        f"[redundancy] Cluster {{{', '.join(team)}}} carries "
                        f"one signal: keep one representative (the most "
                        f"actionable / cheapest to log) or aggregate them; "
                        f"interpret importance at cluster level, never split "
                        f"credit between twins.")
            for f, r in roles.iterrows():
                if r["role"].startswith("nonlinear"):
                    sug.append(
                        f"[shape] '{f}' has a nonlinear (likely U-shaped) "
                        f"effect: add a squared/spline term for linear "
                        f"models, or engineer 'distance from optimum'.")
                if r["role"].startswith("noise"):
                    sug.append(
                        f"[cleanup] '{f}' shows no signal in any lens: "
                        f"candidate to drop (confirm with a drop-retrain "
                        f"before deleting).")
            inter = mv.get("interactions")
            if inter is not None:
                for _, r in inter.iterrows():
                    if r["p_interaction"] == r["p_interaction"] and \
                            r["p_interaction"] < 0.01:
                        sug.append(
                            f"[interaction] Effect of '{r['feat_a']}' depends "
                            f"on '{r['feat_b']}' (LRT p={r['p_interaction']:.1e}): "
                            f"add an explicit interaction feature for linear "
                            f"models and consider segment-specific analysis.")
        sug.append("[method] All findings are associations on observational "
                   "data; before acting on any of them as a cause, run an "
                   "A/B test.")
        return sug

    # ------------------------------------------------------------------
    def _final_verdict(self, suff_verdict, roles, mv) -> str:
        parts = [f"Sufficiency: {suff_verdict}"]
        if roles is not None:
            counts = roles["role"].str.split(" ").str[0].str.rstrip(
                "/").value_counts()
            gist = ", ".join(f"{v} {k}" for k, v in counts.items())
            parts.append(f"Feature space: {gist}.")
        if mv is not None:
            parts.append(f"Feature-set ceiling: test AUC "
                         f"{mv['auc_test']:.3f} with a flexible model.")
        return " | ".join(parts)

"""
Analysis of MCPAR 2024 appeal timeliness (proxy for processing speed).
  Part 1: Kruskal-Wallis across payer groups (+ Holm-adjusted pairwise Mann-Whitney post-hoc)
  Part 2: Multiple regression: fractional logit (primary) + OLS (sensitivity), SEs clustered by state
Input : data/processed/mcpar_plan_level_clean.csv   (from clean_mcpar.py)
Output: results/*.csv, data/processed/analysis_sample_433_plans.csv, figures/figure_quick_overview.png
"""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"
RES = BASE / "results"
FIG = BASE / "figures"
D = pd.read_csv(DATA / "mcpar_plan_level_clean.csv")
S = D[D.analysis_ready_appeals_vol30].copy()          # >=30 resolved appeals, usable timely rate
print(f"Analysis sample: {len(S)} plans, {S.state.nunique()} states\n")

# regroup tiny program types so every group has n>=5
S["program_type_grp"] = S.program_type_std.replace({"PCCM": "PCCM/Hybrid", "Hybrid/Mixed": "PCCM/Hybrid"})
S["log_appeals_per_1000"] = np.log1p(S.appeals_per_1000_enrollees)

# ---------------------------------------------------------------- Part 1: Kruskal-Wallis
MIN_N = 5


def kw(df, outcome, group):
    d = df[[outcome, group]].dropna()
    counts = d[group].value_counts()
    d = d[d[group].isin(counts[counts >= MIN_N].index)]
    groups = [g[outcome].values for _, g in d.groupby(group)]
    k, n = len(groups), len(d)
    if k < 2:
        return None, d
    H, p = stats.kruskal(*groups)
    eps2 = (H - k + 1) / (n - k)                      # epsilon-squared effect size
    return dict(outcome=outcome, group_var=group, n=n, k_groups=k, H=round(H, 3), df=k - 1,
                p_value=p, epsilon_sq=round(eps2, 3)), d


def describe(d, outcome, group):
    t = d.groupby(group)[outcome].agg(n="count", median="median",
                                      q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75),
                                      mean="mean").round(4).reset_index()
    t.insert(0, "outcome", outcome)
    t = t.rename(columns={group: "group"})
    t.insert(1, "group_var", group)
    return t


outcomes = ["appeal_timely_rate", "appeal_denial_rate", "expedited_share_of_timely", "log_appeals_per_1000"]
groupings = ["program_type_grp", "benefit_category", "payer_family_heuristic", "census_region"]
kw_rows, desc_rows, posthoc_rows = [], [], []
for o in outcomes:
    for g in groupings:
        res, d = kw(S, o, g)
        if res is None:
            continue
        kw_rows.append(res)
        desc_rows.append(describe(d, o, g))
        if res["p_value"] < 0.05 and o == "appeal_timely_rate":      # post-hoc only for the primary outcome
            pairs = list(itertools.combinations(sorted(d[g].unique()), 2))
            pv = []
            for a, b in pairs:
                u, p = stats.mannwhitneyu(d.loc[d[g] == a, o], d.loc[d[g] == b, o], alternative="two-sided")
                pv.append(p)
            order = np.argsort(pv)                      # Holm step-down
            m = len(pv)
            adj = np.empty(m)
            run = 0
            for rank, i in enumerate(order):
                run = max(run, (m - rank) * pv[i])
                adj[i] = min(1, run)
            for (a, b), p, pa in zip(pairs, pv, adj):
                posthoc_rows.append(dict(group_var=g, group_a=a, group_b=b, p_raw=p, p_holm=pa))

KW = pd.DataFrame(kw_rows)
def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


KW["p_holm_within_outcome"] = KW.groupby("outcome").p_value.transform(lambda x: pd.Series(holm(x.values), index=x.index))
KW["p_value"] = KW.p_value.map(lambda x: float(f"{x:.4g}"))
KW.to_csv(f"{RES}/results_kruskal_wallis.csv", index=False)
pd.concat(desc_rows).to_csv(f"{RES}/results_group_descriptives.csv", index=False)
pd.DataFrame(posthoc_rows).to_csv(f"{RES}/results_posthoc_pairwise.csv", index=False)
print("=== KRUSKAL-WALLIS ===")
print(KW.to_string(index=False))
print("\n=== POST-HOC (Holm) ===")
print(pd.DataFrame(posthoc_rows).to_string(index=False) if posthoc_rows else "none significant")

# ---------------------------------------------------------------- Part 2: regression
# fractional logit via IRLS with state-clustered sandwich SEs
def frac_logit(y, X, groups):
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(100):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-9, None)
        z = eta + (y - mu) / w
        XtW = X.T * w
        new = np.linalg.solve(XtW @ X, XtW @ z)
        if np.max(np.abs(new - beta)) < 1e-10:
            beta = new
            break
        beta = new
    eta = np.clip(X @ beta, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    w = np.clip(mu * (1 - mu), 1e-9, None)
    A_inv = np.linalg.inv((X.T * w) @ X)
    scores = X * (y - mu)[:, None]
    return beta, mu, A_inv, scores


def cluster_se(A_inv, scores, groups, n, k):
    ids = pd.factorize(groups)[0]
    G = ids.max() + 1
    B = np.zeros((k, k))
    for g in range(G):
        s = scores[ids == g].sum(axis=0)
        B += np.outer(s, s)
    c = G / (G - 1) * (n - 1) / (n - k)
    V = c * A_inv @ B @ A_inv
    return np.sqrt(np.diag(V)), G


def ols_cluster(y, X, groups):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    se, G = cluster_se(XtX_inv, X * resid[:, None], groups, n, k)
    return beta, se, G


def build(df, cont, cat_ref):
    d = df.copy()
    X = pd.DataFrame(index=d.index)
    for c in cont:
        X[c] = (d[c] - d[c].mean()) / d[c].std()          # z-score -> effect per 1 SD
    for c, ref in cat_ref.items():
        dm = pd.get_dummies(d[c]).drop(columns=ref).astype(float)
        dm.columns = [f"{c}={x} (vs {ref})" for x in dm.columns]
        X = pd.concat([X, dm], axis=1)
    X.insert(0, "Intercept", 1.0)
    return X


def run_models(df, cont, cat_ref, label):
    use = ["appeal_untimely_rate", "state"] + cont + list(cat_ref)
    d = df[use].dropna().copy()
    X = build(d, cont, cat_ref)
    y = d.appeal_untimely_rate.values
    beta, mu, A_inv, scores = frac_logit(y, X.values, d.state.values)
    se, G = cluster_se(A_inv, scores, d.state.values, len(d), X.shape[1])
    tcrit = stats.t.ppf(.975, G - 1)
    out = pd.DataFrame({"model": label, "estimator": "Fractional logit (outcome = untimely rate)",
                        "term": X.columns, "coef": beta, "se_cluster": se})
    out["odds_ratio"] = np.exp(out.coef)
    out["or_ci_low"] = np.exp(out.coef - tcrit * se)
    out["or_ci_high"] = np.exp(out.coef + tcrit * se)
    out["p_value"] = 2 * stats.t.sf(np.abs(out.coef / se), G - 1)
    out["n"] = len(d)
    out["n_states"] = G
    # OLS sensitivity
    b2, se2, G2 = ols_cluster(y, X.values, d.state.values)
    ols = pd.DataFrame({"model": label, "estimator": "OLS (outcome = untimely rate)", "term": X.columns,
                        "coef": b2, "se_cluster": se2})
    ols["p_value"] = 2 * stats.t.sf(np.abs(b2 / se2), G2 - 1)
    ols["n"] = len(d)
    ols["n_states"] = G2
    r2 = 1 - ((y - X.values @ b2) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # pseudo R2 for frac logit: squared correlation of fitted vs observed
    pr2 = np.corrcoef(mu, y)[0, 1] ** 2
    # VIF on continuous + dummies (excluding intercept)
    Z = X.drop(columns="Intercept")
    vif = {}
    for c in Z.columns:
        others = Z.drop(columns=c).values
        others = np.column_stack([np.ones(len(Z)), others])
        r = Z[c].values - others @ np.linalg.lstsq(others, Z[c].values, rcond=None)[0]
        vif[c] = 1 / (1 - (1 - (r ** 2).sum() / ((Z[c] - Z[c].mean()) ** 2).sum()))
    print(f"\n=== {label}: n={len(d)} plans, {G} states | pseudo-R2(frac logit)={pr2:.3f}, OLS R2={r2:.3f} | max VIF={max(vif.values()):.2f}")
    print(out[["term", "coef", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].round(4).to_string(index=False))
    out["fit_pseudoR2"] = pr2
    ols["fit_R2"] = r2
    out["max_VIF"] = max(vif.values())
    return out, ols


# period_months dropped: 365/385 plans are 12-month periods (no usable variation).
# PCCM/Hybrid excluded from regression: only 8 plans (3 in Model 2) -> unstable estimates.
R = S[S.program_type_grp.isin(["MCO", "PIHP", "PAHP"])].copy()
cont_base = ["log_enrollment", "log_appeals_per_1000", "expedited_share_of_timely", "mlr_pct_clean",
             "state_mmc_penetration"]
cat1 = {"program_type_grp": "MCO"}
cat3 = {"program_type_grp": "MCO", "census_region": "South"}
m1, o1 = run_models(R, cont_base, cat1, "Model 1 (core predictors)")
m2, o2 = run_models(R, cont_base + ["appeal_denial_rate"], cat1, "Model 2 (+ appeal denial rate)")
m3, o3 = run_models(R, cont_base, cat3, "Model 3 (core + census region)")
pd.concat([m1, m2, m3]).to_csv(f"{RES}/results_regression_fractional_logit.csv", index=False)
pd.concat([o1, o2, o3]).to_csv(f"{RES}/results_regression_ols_sensitivity.csv", index=False)


# ---------------------------------------------------------------- Export the analysis sample (433 plans) with model membership
use1 = ["appeal_untimely_rate", "state"] + cont_base + ["program_type_grp"]
use2 = use1 + ["appeal_denial_rate"]
S["in_regression_model1_and3"] = S.index.isin(R[use1].dropna().index)
S["in_regression_model2"] = S.index.isin(R[use2].dropna().index)
keep = ["plan_id", "state", "state_abbr", "census_region", "program", "plan_name", "program_type_std", "program_type_grp",
        "benefit_category", "payer_family_heuristic", "enrollment", "appeals_resolved", "appeals_denied",
        "appeals_partial_favor", "appeals_favor", "appeals_timely_standard", "appeals_timely_expedited",
        "appeals_timely_total", "appeal_timely_rate", "appeal_untimely_rate", "appeal_denial_rate",
        "appeal_overturn_rate", "expedited_share_of_timely", "appeals_per_1000_enrollees", "log_appeals_per_1000",
        "log_enrollment", "mlr_pct_clean", "state_mmc_penetration", "period_months",
        "state_std_appeal_days", "state_exp_appeal_hours", "in_regression_model1_and3", "in_regression_model2"]
S[keep].to_csv(DATA / "analysis_sample_433_plans.csv", index=False)
print(f"Wrote analysis_sample_433_plans.csv: {len(S)} plans; Model 1/3 n={int(S.in_regression_model1_and3.sum())}, Model 2 n={int(S.in_regression_model2.sum())}")

# ---------------------------------------------------------------- Figures
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
order = [g for g in ["MCO", "PIHP", "PAHP", "PCCM/Hybrid"] if (S.program_type_grp == g).sum() >= MIN_N]
data = [S.loc[S.program_type_grp == g, "appeal_timely_rate"] for g in order]
axes[0].boxplot(data, tick_labels=[f"{g}\n(n={len(d)})" for g, d in zip(order, data)], showfliers=True)
axes[0].set_ylabel("Share of appeals resolved on time")
axes[0].set_title("Appeal timeliness by program type")
cf = m1[m1.term != "Intercept"].copy()
y = np.arange(len(cf))[::-1]
axes[1].errorbar(cf.odds_ratio, y, xerr=[cf.odds_ratio - cf.or_ci_low, cf.or_ci_high - cf.odds_ratio], fmt="o", capsize=3)
axes[1].axvline(1, color="gray", ls="--")
axes[1].set_yticks(y)
axes[1].set_yticklabels([t.replace(" (vs MCO)", "") for t in cf.term], fontsize=8)
axes[1].set_xscale("log")
axes[1].set_xlabel("Odds ratio of being untimely (95% CI, log scale)")
axes[1].set_title("Model 1: fractional logit")
plt.tight_layout()
plt.savefig(f"{FIG}/figure_quick_overview.png", dpi=150)
print("\nSaved results_*.csv and figures/figure_quick_overview.png")

# ---------------------------------------------------------------- Sensitivity: exclude Pennsylvania (and PA + Kentucky)
print("\n=== SENSITIVITY: leave-out states ===")
sens_rows = []
for label, drop in [("All states", []), ("Excl. Pennsylvania", ["Pennsylvania"]),
                    ("Excl. Pennsylvania & Kentucky", ["Pennsylvania", "Kentucky"])]:
    Sx = S[~S.state.isin(drop)]
    Rx = R[~R.state.isin(drop)]
    for g in ["program_type_grp", "census_region"]:
        res, _ = kw(Sx, "appeal_timely_rate", g)
        sens_rows.append(dict(sample=label, analysis=f"KW by {g}", n=res["n"], stat=f"H={res['H']}",
                              p_value=float(f"{res['p_value']:.3g}"), effect=f"eps2={res['epsilon_sq']}"))
    for mlabel, cont in [("Model 1", cont_base), ("Model 2", cont_base + ["appeal_denial_rate"])]:
        use = ["appeal_untimely_rate", "state"] + cont + ["program_type_grp"]
        d = Rx[use].dropna().copy()
        X = build(d, cont, {"program_type_grp": "MCO"})
        beta, mu, A_inv, scores = frac_logit(d.appeal_untimely_rate.values, X.values, d.state.values)
        se, G = cluster_se(A_inv, scores, d.state.values, len(d), X.shape[1])
        p = 2 * stats.t.sf(np.abs(beta / se), G - 1)
        for term in ["log_appeals_per_1000", "appeal_denial_rate"]:
            if term in X.columns:
                i = list(X.columns).index(term)
                sens_rows.append(dict(sample=label, analysis=f"Frac. logit {mlabel}: {term}", n=len(d),
                                      stat=f"OR={np.exp(beta[i]):.2f} ({np.exp(beta[i]-stats.t.ppf(.975,G-1)*se[i]):.2f}-{np.exp(beta[i]+stats.t.ppf(.975,G-1)*se[i]):.2f})",
                                      p_value=float(f"{p[i]:.3g}"), effect=f"{G} states"))
SENS = pd.DataFrame(sens_rows)
SENS.to_csv(f"{RES}/results_sensitivity_leave_out_states.csv", index=False)
print(SENS.to_string(index=False))

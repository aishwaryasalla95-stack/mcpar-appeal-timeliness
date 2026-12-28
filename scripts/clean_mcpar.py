"""
Clean + standardize the 2024 Medicaid MCPAR Public Use File (long format)
into analysis-ready plan-level and program-level tables.

Research question
  Compare approval/denial rates, appeals, standard vs expedited processing and
  decision times to see what characteristics relate to faster/slower processing.
Planned analyses
  1) Kruskal-Wallis across payer groups   2) Multiple regression, decision time as outcome

Usage:  python clean_mcpar.py [input.csv] [output_dir]
"""
import re
import sys
import numpy as np
import pandas as pd

IN = sys.argv[1] if len(sys.argv) > 1 else "data/raw/mmcc-mcpar-puf-2024.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/processed"
LOG = []  # cleaning log lines


def log(msg):
    LOG.append(msg)
    print(msg)


# --------------------------------------------------------------------------
# 0. Load + text standardization
# --------------------------------------------------------------------------
raw = pd.read_csv(IN, low_memory=False, dtype=str)
log(f"Loaded {len(raw):,} rows x {raw.shape[1]} cols; {raw.State.nunique()} states/territories, "
    f"{raw.groupby(['State','Program']).ngroups} programs")

INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u00a0\ufeff]")


def clean_text(s):
    if pd.isna(s):
        return np.nan
    s = INVISIBLE.sub(" ", str(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s if s else np.nan


n_inv = raw.Plan_or_BSS.dropna().str.contains(INVISIBLE).sum()
for c in ["State", "Program", "Plan_or_BSS", "Response"]:
    raw[c] = raw[c].map(clean_text)
log(f"Removed zero-width / non-breaking space characters from {n_inv:,} plan-name cells; trimmed whitespace everywhere")

raw["Question"] = raw["Current_Question_Number"].str.strip()

MISSING_TOKENS = {"nr", "n/a", "na", "none", "null", "-", "--", "not reported", "unknown", "nan", ""}


def to_num(s):
    """'1,234' -> 1234 ; '12.5%' -> 12.5 ; NR / n/a -> NaN."""
    if pd.isna(s):
        return np.nan
    t = str(s).strip().lower()
    if t in MISSING_TOKENS:
        return np.nan
    t = t.replace(",", "").replace("%", "").replace("$", "").strip()
    try:
        return float(t)
    except ValueError:
        return np.nan


KEY = ["State", "Program"]
PKEY = ["State", "Program", "Plan_or_BSS"]

# --------------------------------------------------------------------------
# 1. Plan-level wide table (D1 section; BSS entities excluded)
# --------------------------------------------------------------------------
plan_rows = raw[raw.Plan_or_BSS.notna()]
plan_rows = plan_rows[plan_rows.Question.str.match(r"^(A\.7|D1\.I\.|D1\.II\.1|D1\.IV\.|D1\.XIII\.)")]
dups = plan_rows.duplicated(PKEY + ["Question"]).sum()
log(f"Duplicate plan x question keys in D1/A.7 sections: {dups} (repeating D2 measure blocks are not used)")
plan_rows = plan_rows.drop_duplicates(PKEY + ["Question"])
W = plan_rows.pivot(index=PKEY, columns="Question", values="Response").reset_index()
log(f"Plan-level table: {len(W)} plans (State x Program x Plan)")

NUMERIC_Q = [c for c in W.columns if re.match(r"^D1\.(I|II|IV|XIII)\.\d", c) and c not in
             ("D1.I.4", "D1.II.1b", "D1.II.1b.other", "D1.II.2", "D1.II.3a", "D1.II.3b",
              "D1.XIII.1", "D1.XIII.2")]
nonnum = {}
for c in NUMERIC_Q:
    before = W[c].notna().sum()
    parsed = W[c].map(to_num)
    lost = W.loc[parsed.isna() & W[c].notna(), c].str.lower().value_counts()
    for tok, k in lost.items():
        nonnum[tok] = nonnum.get(tok, 0) + k
    W[c] = parsed
log(f"Non-numeric tokens set to NaN in numeric fields (token: count): {nonnum}")

ren = {
    "D1.I.1": "enrollment", "D1.I.2": "medicaid_share_pct", "D1.I.3": "mmc_share_pct",
    "D1.II.1a": "mlr_pct",
    "D1.IV.1": "appeals_resolved", "D1.IV.1a": "appeals_denied", "D1.IV.1b": "appeals_partial_favor",
    "D1.IV.1c": "appeals_favor", "D1.IV.2": "appeals_active",
    "D1.IV.3": "appeals_ltss_user_filed",
    "D1.IV.5a": "appeals_timely_standard", "D1.IV.5b": "appeals_timely_expedited",
    "D1.IV.6a": "appeal_type_preservice_denial", "D1.IV.6b": "appeal_type_reduction_termination",
    "D1.IV.6c": "appeal_type_postservice_denial", "D1.IV.6d": "appeal_type_service_timeliness",
    "D1.IV.6e": "appeal_type_untimely_response", "D1.IV.6f": "appeal_type_oon_care_denial",
    "D1.IV.6g": "appeal_type_financial_liability",
    "D1.IV.8a": "sfh_requests", "D1.IV.8b": "sfh_favorable", "D1.IV.8c": "sfh_adverse",
    "D1.IV.8d": "sfh_retracted",
    "D1.IV.10": "grievances_resolved", "D1.IV.11": "grievances_active", "D1.IV.14": "grievances_timely",
    "D1.IV.16j": "grievances_denial_expedited_appeal",
    "D1.XIII.3": "pa_std_requests", "D1.XIII.4": "pa_exp_requests", "D1.XIII.5": "pa_total_requests",
    "D1.XIII.6": "pa_std_pct_approved", "D1.XIII.7": "pa_std_pct_denied",
    "D1.XIII.8": "pa_std_pct_approved_after_appeal",
    "D1.XIII.9": "pa_std_avg_days_to_decision", "D1.XIII.10": "pa_std_median_days_to_decision",
    "D1.XIII.11": "pa_exp_pct_approved", "D1.XIII.12": "pa_exp_pct_denied",
    "D1.XIII.13": "pa_exp_avg_hours_to_decision", "D1.XIII.14": "pa_exp_median_hours_to_decision",
    "D1.XIII.15": "pa_pct_approved_extended_timeframe",
    "D1.I.4": "parent_org_raw", "D1.II.1b": "mlr_aggregation_level",
}
# service-type appeal counts (7a-o)  -> appeal_svc_*
svc = {"a": "inpatient", "b": "outpatient", "c": "ip_behavioral", "d": "op_behavioral", "e": "rx", "f": "snf",
       "g": "ltss", "h": "dental", "i": "nemt", "k": "dme", "l": "home_health", "m": "emergency",
       "n": "therapy", "o": "other"}
for k, v in svc.items():
    ren[f"D1.IV.7{k}"] = f"appeal_svc_{v}"
W = W.rename(columns=ren)
keep = PKEY + [c for c in ren.values() if c in W.columns]
W = W[keep].rename(columns={"Plan_or_BSS": "plan_name", "State": "state", "Program": "program"})

# plans with no appeals section at all (all D1.IV fields missing)
W["has_appeals_data"] = W["appeals_resolved"].notna()
log(f"Plans with no usable appeals_resolved value: {(~W.has_appeals_data).sum()} "
    f"(NR/blank) -> kept, flagged has_appeals_data=False")

# --- Appeal outcome counts: blank breakdowns -> 0 only when plan reported at least one breakdown
outc = ["appeals_denied", "appeals_partial_favor", "appeals_favor"]
any_rep = W[outc].notna().any(axis=1)
n_fill = W.loc[any_rep, outc].isna().sum().sum()
W.loc[any_rep, outc] = W.loc[any_rep, outc].fillna(0)
log(f"Appeal outcome breakdowns: {n_fill} blank cells set to 0 where the plan reported >=1 of the 3 "
    f"breakdowns; plans reporting none of the 3 stay NaN ({(~any_rep).sum()} plans)")
W["appeals_outcome_sum"] = W[outc].sum(axis=1, min_count=3)
W["flag_outcome_sum_gt_resolved"] = W.appeals_outcome_sum > W.appeals_resolved
W["flag_outcome_sum_lt_resolved"] = W.appeals_outcome_sum < W.appeals_resolved

# --- Derived rates ---------------------------------------------------------
res = W.appeals_resolved.where(W.appeals_resolved > 0)  # zero-denominator -> NaN
W["flag_zero_appeals"] = W.appeals_resolved == 0
ok_out = ~W.flag_outcome_sum_gt_resolved.fillna(False)
W["appeal_denial_rate"] = (W.appeals_denied / res).where(ok_out)
W["appeal_partial_rate"] = (W.appeals_partial_favor / res).where(ok_out)
W["appeal_favor_rate"] = (W.appeals_favor / res).where(ok_out)
W["appeal_overturn_rate"] = ((W.appeals_partial_favor + W.appeals_favor) / res).where(ok_out)

W["appeals_timely_total"] = W[["appeals_timely_standard", "appeals_timely_expedited"]].sum(axis=1, min_count=1)
W["flag_timely_gt_resolved"] = W.appeals_timely_total > W.appeals_resolved
tr = W.appeals_timely_total / res
W["appeal_timely_rate"] = tr.where(~W.flag_timely_gt_resolved.fillna(False))   # rates >1 are impossible -> NaN
W["appeal_timely_rate_raw"] = tr
W["appeal_untimely_rate"] = 1 - W.appeal_timely_rate
W["expedited_share_of_timely"] = (W.appeals_timely_expedited / W.appeals_timely_total.where(W.appeals_timely_total > 0))
log(f"appeal_timely_rate: {W.appeal_timely_rate.notna().sum()} plans usable; "
    f"{int(W.flag_timely_gt_resolved.sum())} plans report more timely appeals than resolved appeals -> rate set NaN (raw kept)")

W["appeals_per_1000_enrollees"] = 1000 * W.appeals_resolved / W.enrollment.where(W.enrollment > 0)
W["low_appeal_volume"] = W.appeals_resolved < 30   # rates unstable below this; consider weights/exclusion

gres = W.grievances_resolved.where(W.grievances_resolved > 0)
W["grievance_timely_rate"] = (W.grievances_timely / gres).where(W.grievances_timely <= W.grievances_resolved)
W["grievances_per_1000_enrollees"] = 1000 * W.grievances_resolved / W.enrollment.where(W.enrollment > 0)

W["sfh_per_100_appeals"] = 100 * W.sfh_requests / res
W["log_enrollment"] = np.log(W.enrollment.where(W.enrollment > 0))

# appeal-type mix (share of typed appeals)
tcols = [c for c in W.columns if c.startswith("appeal_type_")]
tsum = W[tcols].sum(axis=1, min_count=1)
W["appeal_type_total"] = tsum
W["share_appeals_preservice_denial"] = W.appeal_type_preservice_denial / tsum.where(tsum > 0)
W["share_appeals_reduction_termination"] = W.appeal_type_reduction_termination / tsum.where(tsum > 0)
W["share_appeals_postservice_denial"] = W.appeal_type_postservice_denial / tsum.where(tsum > 0)

# --- Prior-auth derived (only populated for a handful of plans) -------------
W["pa_std_denial_rate"] = W.pa_std_pct_denied / 100
W["pa_exp_share_of_requests"] = W.pa_exp_requests / W.pa_total_requests.where(W.pa_total_requests > 0)

# --- Plausibility flags (flagged, not dropped) --------------------------------
W["flag_enrollment_nonpositive"] = W.enrollment <= 0
W["flag_share_gt_100"] = (W.medicaid_share_pct > 100) | (W.mmc_share_pct > 100)
W["flag_mlr_zero"] = W.mlr_pct == 0                       # 0% MLR = not applicable/not computed (mostly PIHPs)
W["flag_mlr_extreme"] = W.mlr_pct > 120
W["flag_mlr_low"] = (W.mlr_pct > 0) & (W.mlr_pct < 50)    # kept, but check (partial-year / state-specific)
W["mlr_pct_clean"] = W.mlr_pct.where((W.mlr_pct > 0) & (W.mlr_pct <= 120))
log(f"Plausibility flags: enrollment<=0 {int(W.flag_enrollment_nonpositive.sum())}; share>100 "
    f"{int(W.flag_share_gt_100.sum())}; MLR==0 {int(W.flag_mlr_zero.sum())} (treated as missing); "
    f"MLR>120 {int(W.flag_mlr_extreme.sum())} (set NaN); MLR 0-50 {int(W.flag_mlr_low.sum())} (kept, flagged)")

# --- Parent org standardization ---------------------------------------------


def std_parent(s):
    if pd.isna(s):
        return np.nan
    t = clean_text(s)
    t = re.sub(r"[.,]", "", t)
    t = re.sub(r"\b(inc|llc|corp|corporation|co|company|ltd|lp|llp)\b", "", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip().title()


W["parent_org"] = W.parent_org_raw.map(std_parent)

# --- Heuristic payer family from plan name (REVIEW: keyword-based) ----------
FAMILY = [  # (family, regex) -- only brand tokens that are unambiguous
    ("UnitedHealthcare", r"united ?health|unitedhealthcare|optum|americhoice|\bumr\b"),
    ("Elevance/Anthem", r"anthem|amerigroup|wellpoint|elevance|simply healthcare|healthy blue|healthsun"),
    ("Centene", r"centene|ambetter|sunshine|superior health|peach state|buckeye|health net|wellcare|"
                r"coordinated care of washington|magnolia|louisiana healthcare connections|home state health|"
                r"absolute total care|bridgeway|new hampshire healthy families|celtic|arizona complete health|"
                r"az complete|meridian|managed health services|mhs health|trillium|california health & wellness|"
                r"cal ?health"),
    ("Molina", r"molina"),
    ("CVS/Aetna", r"aetna|\bcvs\b"),
    ("Humana", r"humana"),
    ("CareSource", r"caresource"),
    ("Blue Cross/Blue Shield", r"blue cross|bluecross|\bbcbs\b|blue shield|highmark|excellus|premera|regence|"
                               r"wellmark|independence blue|capital blue|florida blue|horizon|empire"),
    ("Kaiser", r"kaiser"),
    ("Dental carrier", r"dental|dentaquest|mcna|managed care of north america|delta|liberty|avesis|"
                       r"premier access|safeguard|smile"),
]


def family(name):
    if pd.isna(name):
        return "Other/Unclassified"
    n = name.lower()
    for fam, rx in FAMILY:
        if re.search(rx, n):
            return fam
    return "Other/Unclassified"


W["payer_family_heuristic"] = W.plan_name.map(family)
# "Humana|caresource" regex above catches CareSource inside Humana; fix ordering explicitly
W.loc[W.plan_name.str.contains("caresource", case=False, na=False), "payer_family_heuristic"] = "CareSource"
log("payer_family_heuristic is keyword-derived from plan names -> REVIEW before using as a payer group:\n"
    + W.payer_family_heuristic.value_counts().to_string())

# --------------------------------------------------------------------------
# 2. Program-level table (C1, B, A.4-A.5)
# --------------------------------------------------------------------------
prog_rows = raw[raw.Plan_or_BSS.isna()]
prog_rows = prog_rows[prog_rows.Question.isin([
    "A.5a", "A.5b", "B.I.1", "B.I.2", "C1.I.3", "C1.I.3.other", "C1.I.5",
    "C1.IV.2", "C1.IV.3", "C1.IV.4", "B.XIII.1", "B.XIII.2", "B.XIII.1.other", "B.XIII.2.other"])]
P = prog_rows.drop_duplicates(KEY + ["Question"]).pivot(index=KEY, columns="Question", values="Response").reset_index()
P = P.rename(columns={
    "State": "state", "Program": "program",
    "A.5a": "period_start_raw", "A.5b": "period_end_raw",
    "B.I.1": "state_medicaid_enrollment", "B.I.2": "state_mmc_enrollment",
    "C1.I.3": "program_type_raw", "C1.I.3.other": "program_type_other_text", "C1.I.5": "program_enrollment",
    "C1.IV.2": "std_appeal_def_text", "C1.IV.3": "exp_appeal_def_text", "C1.IV.4": "grievance_def_text",
    "B.XIII.1": "state_sets_std_pa_timeframe", "B.XIII.2": "state_sets_exp_pa_timeframe",
    "B.XIII.1.other": "pa_std_state_timeframe_raw", "B.XIII.2.other": "pa_exp_state_timeframe_raw",
})
for c in ["state_medicaid_enrollment", "state_mmc_enrollment", "program_enrollment"]:
    P[c] = P[c].map(to_num)

# reporting period
P["period_start"] = pd.to_datetime(P.period_start_raw, format="%m/%d/%Y", errors="coerce")
P["period_end"] = pd.to_datetime(P.period_end_raw, format="%m/%d/%Y", errors="coerce")
P["period_months"] = ((P.period_end - P.period_start).dt.days + 1) / 30.4375
P["period_months"] = P.period_months.round(1)
P["period_is_cy2024"] = (P.period_start == "2024-01-01") & (P.period_end == "2024-12-31")
P["period_end_year"] = P.period_end.dt.year
log(f"Reporting periods: {int(P.period_is_cy2024.sum())}/{len(P)} programs are calendar-2024; "
    f"others vary (fiscal years etc.) -> period_is_cy2024 / period_months added as covariates")

# program type standardization
TYPE_MAP = {
    "Managed Care Organization (MCO)": "MCO",
    "Prepaid Inpatient Health Plan (PIHP)": "PIHP",
    "Prepaid Ambulatory Health Plan (PAHP)": "PAHP",
    "Primary Care Case Management (PCCM) Entity": "PCCM",
}
P["program_type_std"] = P.program_type_raw.map(TYPE_MAP)


def resolve_other(r):
    if pd.notna(r.program_type_std):
        return r.program_type_std
    t = str(r.program_type_other_text).lower()
    if "dental" in t and "pahp" in t:
        return "PAHP"
    if "plhso" in t or "limited health" in t:
        return "PAHP"          # limited-benefit dental plan; PAHP-like
    if "hybrid" in t:
        return "Hybrid/Mixed"  # Colorado RAE (PIHP + PCCM entity)
    if ("managed care organizations" in t or "mcos" in t) and "pihp" in t:
        return "Hybrid/Mixed"  # Tennessee: 3 MCOs + 1 PIHP
    if "managed care organizations" in t:
        return "MCO"           # Illinois HealthChoice
    return "Other"


P["program_type_std"] = P.apply(resolve_other, axis=1)
log("program_type_std (after recoding 'Other, specify'): " + str(P.program_type_std.value_counts().to_dict()))

# benefit category (keyword-derived from program name; REVIEW)


BENEFIT_OVERRIDE = {  # explicit corrections after review of keyword rules
    "Child and Adolescent Supplemental Security Income Program": "Comprehensive/Medical",
    "Accountable Care Partnership Plan (ACPP)": "Comprehensive/Medical",
    "Patient Centered Medical Home (PCMH)": "Comprehensive/Medical",
    "Foster Care Medical Home": "Comprehensive/Medical",
    "Iowa Health Link": "Comprehensive/Medical",
    "RAE Accountable Care Collaborative": "Comprehensive/Medical",
    "Pre-Paid Inpatient Health Plans": "Behavioral health",
    "Fully Integrated Duals Advantage for Individuals with Intellectual & Developmental Disabilities (FIDA-IDD)":
        "Dual/Integrated/Special pop.",
}


def benefit_cat(name):
    if name in BENEFIT_OVERRIDE:
        return BENEFIT_OVERRIDE[name]
    n = name.lower()
    if re.search(r"dental|smiles|\bdba\b", n):
        return "Dental"
    if re.search(r"pharmacy", n):
        return "Pharmacy"
    if re.search(r"behavioral|\bmental\b|substance|\bpihp\b|\bharp\b|\brbha\b|ohiorise|smhs|dmc-ods|"
                 r"coordinated system of care|autism|\bpmhp\b", n):
        return "Behavioral health"
    if re.search(r"long term|\bltc\b|mltss|mltc|community healthchoices|family care|mi choice|"
                 r"\bmap\b|utah medicaid home", n):
        return "LTSS"
    if re.search(r"medicare|platino|one care|senior|\bsco\b|\bdual|mycare|mi health link|integrated|snbc", n):
        return "Dual/Integrated/Special pop."
    return "Comprehensive/Medical"


P["benefit_category"] = P.program.map(benefit_cat)
log("benefit_category (derived from program name, REVIEW): " + str(P.benefit_category.value_counts().to_dict()))

# ---- parse free-text timeframes ---------------------------------------------
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "twelve": 12, "fourteen": 14, "fifteen": 15, "twenty": 20, "twenty-four": 24, "thirty": 30,
         "forty-five": 45, "forty-eight": 48, "sixty": 60, "seventy-two": 72, "ninety": 90}
WORD_RX = "|".join(sorted(WORDS, key=len, reverse=True))
NUM_RX = re.compile(r"(?:\(|\b)(\d+)\)?[\s-]*(calendar |business |working |consecutive |hour |)?(days?|hours?|hrs?)\b", re.I)
WRD_RX = re.compile(rf"\b({WORD_RX})\b[\s-]*(?:\(\d+\)\s*)?(calendar |business |working |consecutive )?(days?|hours?)\b", re.I)


def extract_times(text):
    """Return list of (value, unit['d'|'h'], kind) in order of appearance.
    Digit forms ("thirty (30) days", "72 hours") are used when present; spelled-out
    numbers are only a fallback (avoids parsing 'thirty-five (35)' as 5)."""
    if pd.isna(text):
        return []
    out = []
    for m in NUM_RX.finditer(text):
        out.append((m.start(), float(m.group(1)), "h" if m.group(3).lower().startswith("h") else "d",
                    (m.group(2) or "").strip().lower()))
    if not out:
        for m in WRD_RX.finditer(text):
            out.append((m.start(), float(WORDS[m.group(1).lower()]), "h" if m.group(3).lower().startswith("h") else "d",
                        (m.group(2) or "").strip().lower()))
    return [(v, u, k) for _, v, u, k in sorted(out)]


def parse_standard(text):
    t = extract_times(text)
    days = [x for x in t if x[1] == "d"]
    if not days:
        if pd.notna(text) and re.search(r"\bone business day\b|\bnext business day\b", str(text), re.I):
            return 1.0, "ok"
        return np.nan, "no_match" if pd.notna(text) else "missing"
    vals = {v for v, _, _ in days}
    return days[0][0], ("ok" if len(vals) == 1 else "multiple_values_check")


def parse_expedited_hours(text):
    t = extract_times(text)
    hrs = [x for x in t if x[1] == "h"]
    if hrs:
        vals = {v for v, _, _ in hrs}
        return hrs[0][0], ("ok" if len(vals) == 1 else "multiple_values_check")
    days = [x for x in t if x[1] == "d"]
    if days:
        return min(v for v, _, _ in days) * 24, "converted_from_days_check"
    if pd.notna(text) and re.search(r"\bone business day\b|\bnext business day\b", str(text), re.I):
        return 24.0, "converted_from_days_check"
    return np.nan, "no_match" if pd.notna(text) else "missing"


P[["state_std_appeal_days", "std_appeal_parse_flag"]] = P.std_appeal_def_text.apply(lambda s: pd.Series(parse_standard(s)))
P[["state_exp_appeal_hours", "exp_appeal_parse_flag"]] = P.exp_appeal_def_text.apply(lambda s: pd.Series(parse_expedited_hours(s)))
P[["state_grievance_days", "grievance_parse_flag"]] = P.grievance_def_text.apply(lambda s: pd.Series(parse_standard(s)))
for c in ["std_appeal", "exp_appeal", "grievance"]:
    log(f"Parsed {c} timeframe flags: " + str(P[f"{c}_parse_flag"].value_counts().to_dict()))

# prior-auth state timeframes (already numeric-ish strings; units assumed days / hours)
P["state_pa_std_days"] = P.pa_std_state_timeframe_raw.map(to_num)
P["state_pa_exp_hours"] = P.pa_exp_state_timeframe_raw.map(to_num)
P["state_sets_std_pa_timeframe"] = P.state_sets_std_pa_timeframe.str.title()
P["state_sets_exp_pa_timeframe"] = P.state_sets_exp_pa_timeframe.str.title()
log(f"State PA timeframes available: standard {P.state_pa_std_days.notna().sum()} programs, "
    f"expedited {P.state_pa_exp_hours.notna().sum()} programs (units assumed days/hours - verify against MCPAR instructions)")

P["state_mmc_penetration"] = P.state_mmc_enrollment / P.state_medicaid_enrollment.where(P.state_medicaid_enrollment > 0)

# census region
REGION = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA", "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX PR",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA"}
ABBR = {"Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
        "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
        "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
        "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
        "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
        "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
        "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
        "Oregon": "OR", "Pennsylvania": "PA", "Puerto Rico": "PR", "Rhode Island": "RI", "South Carolina": "SC",
        "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
        "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY"}
ab2reg = {a: r for r, s in REGION.items() for a in s.split()}
P["state_abbr"] = P.state.map(ABBR)
P["census_region"] = P.state_abbr.map(ab2reg)
log(f"Unmapped states: {P.loc[P.state_abbr.isna(), 'state'].unique().tolist()}")

# program-name standardization: strip dates/year tags used by some states
P["program_clean"] = (P.program.str.replace(r"[_\s-]*\(?\b(19|20)\d{2}\b\)?$", "", regex=True)
                      .str.replace(r"\s*\d{1,2}/\d{1,2}/\d{4}$", "", regex=True)
                      .str.replace(r"^\d{4}_", "", regex=True).str.strip())

# --------------------------------------------------------------------------
# 3. Merge program -> plan, order columns, write
# --------------------------------------------------------------------------
PROG_COLS = ["state", "program", "program_clean", "state_abbr", "census_region", "program_type_raw", "program_type_std",
             "benefit_category", "program_enrollment", "state_medicaid_enrollment", "state_mmc_enrollment",
             "state_mmc_penetration", "period_start", "period_end", "period_months", "period_is_cy2024",
             "state_std_appeal_days", "std_appeal_parse_flag", "state_exp_appeal_hours", "exp_appeal_parse_flag",
             "state_grievance_days", "grievance_parse_flag", "state_sets_std_pa_timeframe",
             "state_sets_exp_pa_timeframe", "state_pa_std_days", "state_pa_exp_hours",
             "std_appeal_def_text", "exp_appeal_def_text"]
Pout = P[PROG_COLS].sort_values(["state", "program"])
D = W.merge(Pout.drop(columns=["std_appeal_def_text", "exp_appeal_def_text"]), on=["state", "program"], how="left", validate="m:1")
assert len(D) == len(W), "merge changed row count"
log(f"Merged table: {len(D)} plans; programs unmatched: {int(D.program_type_std.isna().sum())}")

# analysis-sample flags
D["plan_id"] = D.state_abbr + " | " + D.program_clean + " | " + D.plan_name
D["analysis_ready_appeals"] = (D.has_appeals_data & ~D.flag_zero_appeals.fillna(False)
                               & D.appeal_timely_rate.notna() & D.enrollment.notna() & (D.enrollment > 0))
D["analysis_ready_appeals_vol30"] = D.analysis_ready_appeals & ~D.low_appeal_volume
log(f"analysis_ready_appeals = {int(D.analysis_ready_appeals.sum())} plans; "
    f"with >=30 resolved appeals = {int(D.analysis_ready_appeals_vol30.sum())}")

first = ["plan_id", "state", "state_abbr", "census_region", "program", "program_clean", "plan_name",
         "program_type_std", "benefit_category", "payer_family_heuristic", "parent_org"]
rest = [c for c in D.columns if c not in first]
D = D[first + rest]

D.to_csv(f"{OUT}/mcpar_plan_level_clean.csv", index=False)
Pout.to_csv(f"{OUT}/mcpar_program_level_clean.csv", index=False)
D[D.pa_total_requests.notna()].dropna(axis=1, how="all").to_csv(f"{OUT}/mcpar_prior_auth_plans_only.csv", index=False)
with open(f"{OUT}/cleaning_log.txt", "w") as f:
    f.write("\n".join(LOG))
print("\nWrote:", f"{OUT}/mcpar_plan_level_clean.csv", f"{OUT}/mcpar_program_level_clean.csv",
      f"{OUT}/mcpar_prior_auth_plans_only.csv", f"{OUT}/cleaning_log.txt")

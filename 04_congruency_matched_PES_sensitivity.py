from pathlib import Path
import numpy as np
import pandas as pd
from scipy import integrate, special, stats
import statsmodels.formula.api as smf

# ==============================================================================
# 04_congruency_matched_PES_sensitivity.py
# Standalone, fully reproducible sensitivity pipeline for congruency-matched PES.
# ==============================================================================

DATA_ROOT = Path("data")
OUT_DIR = Path("congruency_matched_pes_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

REF_CANDIDATES = [
    Path("public_analysis_dataset_minimized.csv"),
    Path("final_ern_ses_dataset_v3.csv"),
]
ref_path = next((p for p in REF_CANDIDATES if p.exists()), None)
if ref_path is None:
    raise FileNotFoundError("Reference dataset (public_analysis_dataset_minimized.csv or final_ern_ses_dataset_v3.csv) not found.")
if not DATA_ROOT.exists():
    raise FileNotFoundError(f"Event directory not found: {DATA_ROOT}. Run 01_extract_erp_and_behavior.py first.")

# ------------------------------------------------------------------------------
# 1. Load Reference Dataset & Document Sample Flow (N=59 -> N=58 -> N=52)
# ------------------------------------------------------------------------------
df_ref = pd.read_csv(ref_path)
df_ref["participant_id"] = df_ref["participant_id"].astype(str)
assert len(df_ref) == 59, f"Expected 59 valid ERP records, got {len(df_ref)}"

edu_map = {
    "High School or Less": 1,
    "Some College or Associate Degree": 2,
    "Bachelor's Degree or Higher": 3,
}
df_ref["Parental_Edu"] = df_ref["Parental_Edu_Grouped"].map(edu_map)
df_ref["Childhood_Subj_SES"] = pd.to_numeric(df_ref["Subjective_SES"], errors="coerce")
df_ref["Food_Insecurity"] = pd.to_numeric(df_ref["Food_Insecurity_Composite"], errors="coerce")
df_ref["HNC_Adversity"] = pd.to_numeric(df_ref["HNC_Adversity_Composite"], errors="coerce")

# ------------------------------------------------------------------------------
# 2. Official Stimulus-Response & Flanker Congruency Functions
# ------------------------------------------------------------------------------
def classify_flanker_official(stim_code: str, resp_code: str):
    """Official ds006018 BIDS stimulus-response accuracy mapping."""
    s = "".join(str(stim_code).split())
    r = "".join(str(resp_code).split())
    if len(s) == 3 and len(r) == 4 and s.startswith("S") and r.startswith("S") and r[2:4] == s[1:3]:
        return r[1] == s[2]
    return np.nan

def get_congruency(stim_code: str):
    """S11/S22 = congruent (flanker == target); S12/S21 = incongruent."""
    s = "".join(str(stim_code).split())
    if len(s) != 3 or not s.startswith("S") or s[1:3] not in {"11", "12", "21", "22"}:
        return np.nan
    return "congruent" if s[1] == s[2] else "incongruent"

STIM_CODES = {"S 11", "S 12", "S 21", "S 22"}
RESP_CODES = {"S111", "S112", "S121", "S122", "S211", "S212", "S221", "S222"}

# ------------------------------------------------------------------------------
# 3. Extract Valid Trials, Non-Overlapping C-E-C Triplets & Matched Triplets
# ------------------------------------------------------------------------------
participant_rows = []
triplet_rows = []

for sub in df_ref["participant_id"]:
    ev_path = DATA_ROOT / sub / "eeg" / f"{sub}_task-flanker_events.tsv"
    if not ev_path.exists():
        raise FileNotFoundError(f"Missing events file: {ev_path}")

    ev = pd.read_csv(ev_path, sep="\t")
    ev["code"] = ev["value"].astype(str).str.strip()

    trials = []
    last_stim, last_time, stim_idx = None, None, -1

    for _, row in ev.iterrows():
        code = row["code"]
        if code in STIM_CODES:
            stim_idx += 1
            last_stim, last_time = code, row["onset"]
        elif code in RESP_CODES and last_stim is not None:
            if stim_idx >= 10:
                cor = classify_flanker_official(last_stim, code)
                if pd.notna(cor):
                    rt = (row["onset"] - (last_time + 0.020)) * 1000.0
                    if 150.0 <= rt <= 1500.0:
                        trials.append({
                            "orig_idx": int(stim_idx),
                            "stim_code": last_stim,
                            "congruency": get_congruency(last_stim),
                            "correct": bool(cor),
                            "rt": float(rt),
                        })
            last_stim, last_time = None, None

    df_t = pd.DataFrame(trials).sort_values("orig_idx").reset_index(drop=True)

    # A. Original unconstrained non-overlapping C-E-C triplets
    orig_diffs = []
    last_used = -2
    for i in range(1, len(df_t) - 1):
        pre, err, post = df_t.iloc[i - 1], df_t.iloc[i], df_t.iloc[i + 1]
        if pre["orig_idx"] <= last_used:
            continue
        if (pre["orig_idx"] == err["orig_idx"] - 1) and (post["orig_idx"] == err["orig_idx"] + 1):
            if bool(pre["correct"]) and (not bool(err["correct"])) and bool(post["correct"]):
                orig_diffs.append(float(post["rt"] - pre["rt"]))
                last_used = int(post["orig_idx"])

    # B. Congruency-matched non-overlapping C-E-C triplets
    matched_diffs = []
    n_cong_matched = 0
    n_incong_matched = 0
    last_used_m = -2
    for i in range(1, len(df_t) - 1):
        pre, err, post = df_t.iloc[i - 1], df_t.iloc[i], df_t.iloc[i + 1]
        if pre["orig_idx"] <= last_used_m:
            continue
        if (pre["orig_idx"] == err["orig_idx"] - 1) and (post["orig_idx"] == err["orig_idx"] + 1):
            if bool(pre["correct"]) and (not bool(err["correct"])) and bool(post["correct"]):
                if pre["congruency"] == post["congruency"]:
                    diff_ms = float(post["rt"] - pre["rt"])
                    matched_diffs.append(diff_ms)
                    if pre["congruency"] == "congruent":
                        n_cong_matched += 1
                    else:
                        n_incong_matched += 1
                    triplet_rows.append({
                        "participant_id": sub,
                        "matched_triplet_order": len(matched_diffs),
                        "pre_orig_idx": int(pre["orig_idx"]),
                        "error_orig_idx": int(err["orig_idx"]),
                        "post_orig_idx": int(post["orig_idx"]),
                        "flanker_congruency": pre["congruency"],
                        "error_congruency": err["congruency"],
                        "pre_rt_ms": float(pre["rt"]),
                        "post_rt_ms": float(post["rt"]),
                        "triplet_pes_ms": diff_ms,
                    })
                    last_used_m = int(post["orig_idx"])

    participant_rows.append({
        "participant_id": sub,
        "Valid_RT_Trials_Reconstructed": len(df_t),
        "Reconstructed_Original_Triplets": len(orig_diffs),
        "Reconstructed_Original_PES_ms": float(np.mean(orig_diffs)) if orig_diffs else np.nan,
        "Matched_Triplets": len(matched_diffs),
        "Congruent_Flanked_Triplets": n_cong_matched,
        "Incongruent_Flanked_Triplets": n_incong_matched,
        "Matched_PES_ms": float(np.mean(matched_diffs)) if matched_diffs else np.nan,
        "Matched_PES_Odd_ms": float(np.mean(matched_diffs[0::2])) if len(matched_diffs) >= 2 else np.nan,
        "Matched_PES_Even_ms": float(np.mean(matched_diffs[1::2])) if len(matched_diffs) >= 2 else np.nan,
    })

df_part_pes = pd.DataFrame(participant_rows)
df_triplets = pd.DataFrame(triplet_rows)
df_merged = df_ref.merge(df_part_pes, on="participant_id", how="left")

# ------------------------------------------------------------------------------
# 4. Original PES Parity Validation
# ------------------------------------------------------------------------------
df_merged["PES_Diff_From_Stored_ms"] = df_merged["Reconstructed_Original_PES_ms"] - df_merged["PES_ms"]
df_merged["Triplet_Count_Diff"] = df_merged["Reconstructed_Original_Triplets"] - df_merged["NonOverlap_PES_Triplets"]
max_abs_diff = df_merged["PES_Diff_From_Stored_ms"].dropna().abs().max()
assert max_abs_diff <= 0.0051, f"PES parity check failed: max abs diff = {max_abs_diff}"

# ------------------------------------------------------------------------------
# 5. Strict Complete-Case Regression & JZS Bayes Factors (N = 52; Table 2d)
# ------------------------------------------------------------------------------
preds = ["Parental_Edu", "Childhood_Subj_SES", "Food_Insecurity", "HNC_Adversity"]
req_cols = preds + ["Delta_ERN_Frontocentral_uV", "PES_ms", "Matched_PES_ms"]
df_n52 = df_merged.dropna(subset=req_cols).copy().reset_index(drop=True)
assert len(df_n52) == 52, f"Expected N=52 strict complete cases, got {len(df_n52)}"

formula = "Matched_PES_ms ~ Parental_Edu + Childhood_Subj_SES + Food_Insecurity + HNC_Adversity"
ols_fit = smf.ols(formula, data=df_n52).fit()
hc3_fit = smf.ols(formula, data=df_n52).fit(cov_type="HC3")
wald_res = hc3_fit.wald_test(
    "Parental_Edu = 0, Childhood_Subj_SES = 0, Food_Insecurity = 0, HNC_Adversity = 0",
    scalar=True,
)

def jzs_bf01_regression(n: int, p: int, r2: float, r_scale: float) -> float:
    scale = n * (r_scale ** 2) / 2.0
    def integrand(g):
        if g <= 0.0:
            return 0.0
        log_bf = ((n - p - 1) / 2.0) * np.log1p(g) - ((n - 1) / 2.0) * np.log1p(g * (1.0 - r2))
        log_pg = 0.5 * np.log(scale) - special.gammaln(0.5) - 1.5 * np.log(g) - (scale / g)
        return np.exp(log_bf + log_pg)
    bf10, _ = integrate.quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=150)
    return float(1.0 / bf10)

bf01_narrow = jzs_bf01_regression(len(df_n52), 4, float(ols_fit.rsquared), 0.25)
bf01_ultrawide = jzs_bf01_regression(len(df_n52), 4, float(ols_fit.rsquared), np.sqrt(2.0))

reg_rows = []
for term in hc3_fit.params.index:
    reg_rows.append({
        "Specification": "Congruency-Matched (N=52)",
        "Outcome": "PES (ms)",
        "N": len(df_n52),
"df_resid": int(hc3_fit.df_resid),
"Term": term,
"b": round(float(hc3_fit.params[term]), 4),
"SE_HC3": round(float(hc3_fit.bse[term]), 4),
"t_HC3": round(float(hc3_fit.tvalues[term]), 4),
"p_HC3": round(float(hc3_fit.pvalues[term]), 4),
"R2": round(float(ols_fit.rsquared), 4),
"HC3_Wald_F": f"{float(wald_res.statistic):.2f} (p={float(wald_res.pvalue):.3f})",
"OLS_F": f"{float(ols_fit.fvalue):.2f} (p={float(ols_fit.f_pvalue):.3f})",
"JZS_BF01_Span": f"{bf01_narrow:.2f}–{bf01_ultrawide:.2f}",
})
df_reg_out = pd.DataFrame(reg_rows)

------------------------------------------------------------------------------


6. Split-Half Reliability (Odd-Even Triplets, >= 4 Matched Triplets)


------------------------------------------------------------------------------

df_rel = df_n52[df_n52["Matched_Triplets"] >= 4].dropna(subset=["Matched_PES_Odd_ms", "Matched_PES_Even_ms"])
r_half, _ = stats.pearsonr(df_rel["Matched_PES_Odd_ms"], df_rel["Matched_PES_Even_ms"])
r_sb = (2.0 * r_half) / (1.0 + r_half)
df_merged.to_csv(OUT_DIR / "congruency_matched_pes_participant_summary.csv", index=False)
df_triplets.to_csv(OUT_DIR / "congruency_matched_pes_triplets.csv", index=False)
df_reg_out.to_csv(OUT_DIR / "Table2d_Congruency_Matched_PES_Regression_N52.csv", index=False)
print("=== Congruency-Matched PES Sensitivity Results (N = 52) ===")
print(df_reg_out[["Term", "b", "SE_HC3", "t_HC3", "p_HC3", "HC3_Wald_F", "JZS_BF01_Span"]].to_string(index=False))
print(f"\nOdd-Even Split-Half Reliability (n = {len(df_rel)} with >= 4 matched triplets): r_SB = {r_sb:.4f}")

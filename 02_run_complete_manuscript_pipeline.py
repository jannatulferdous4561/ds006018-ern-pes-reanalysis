import os, shutil, warnings
import numpy as np
import pandas as pd
import mne
from scipy import stats, special, integrate
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT_DIR = "reproduced_manuscript_outputs"
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load extracted dataset & verify exact sample attrition
df_raw = pd.read_csv("final_ern_ses_dataset_v3.csv")
assert len(df_raw) == 59, f"Expected 59 valid ERP records, got {len(df_raw)}"

df_elig = df_raw.loc[df_raw["participant_id"] != "sub-073"].copy()
assert len(df_elig) == 58, f"Expected 58 eligible participants, got {len(df_elig)}"

edu_map = {
    "High School or Less": 1,
    "Some College or Associate Degree": 2,
    "Bachelor's Degree or Higher": 3,
}
df_elig["Parental_Edu"] = df_elig["Highest_Adult_Edu_Grouped"].map(edu_map)
df_elig["Childhood_Subj_SES"] = pd.to_numeric(df_elig["Subjective_SES"], errors="coerce")

fs_base = ["fs1", "fs2", "fs3", "fs5", "fs6"]
hnc_bin = ["hnc1a", "hnc1b", "hnc1c", "hnc1d", "hnc2a", "hnc2b", "hnc3"]
safety_map = {"very safe": 0, "somewhat safe": 1, "somewhat unsafe": 2, "very unsafe": 3}

def score_fs(r):
    if any(pd.isna(r[c]) for c in fs_base) or (r["fs3"] == "yes" and pd.isna(r["fs4"])):
        return np.nan
    return float(
        int(r["fs1"] in ["often true", "sometimes true"])
        + int(r["fs2"] in ["often true", "sometimes true"])
        + int(r["fs3"] == "yes")
        + int(r["fs3"] == "yes" and r["fs4"] in ["almost every month", "some months but not every month"])
        + int(r["fs5"] == "yes")
        + int(r["fs6"] == "yes")
    )

def score_hnc_strict(r):
    if any(pd.isna(r[c]) for c in hnc_bin + ["hnc4"]):
        return np.nan
    return float(sum(int(r[c] == "yes") for c in hnc_bin) + safety_map[r["hnc4"]])

def score_hnc_prorated(r):
    if pd.isna(r["hnc4"]):
        return np.nan
    obs = [r[c] for c in hnc_bin if pd.notna(r[c])]
    return np.nan if len(obs) < 5 else float((sum(int(v == "yes") for v in obs) / len(obs)) * 7.0 + safety_map[r["hnc4"]])

df_elig["Food_Insecurity"] = df_elig.apply(score_fs, axis=1)
df_elig["HNC_Adversity"] = df_elig.apply(score_hnc_strict, axis=1)
df_elig["HNC_Prorated"] = df_elig.apply(score_hnc_prorated, axis=1)

preds = ["Parental_Edu", "Childhood_Subj_SES", "Food_Insecurity", "HNC_Adversity"]
outs = ["Delta_ERN_Frontocentral_uV", "PES_ms"]

df_strict = df_elig.dropna(subset=outs + preds).copy()
df_no048 = df_strict.loc[df_strict["participant_id"] != "sub-048"].copy()
df_prorated = df_elig.dropna(subset=outs + ["Parental_Edu", "Childhood_Subj_SES", "Food_Insecurity", "HNC_Prorated"]).copy()

N_STRICT = len(df_strict)
N_NO048 = len(df_no048)
N_PRORATED = len(df_prorated)
N_ELIG = len(df_elig)
assert N_STRICT == 52 and N_NO048 == 51 and N_PRORATED == 55

# 2. Statistical helper functions
def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    adj_ranked = np.maximum.accumulate(np.minimum(1.0, (len(pvals) - np.arange(len(pvals))) * pvals[order]))
    adj = np.zeros_like(pvals)
    adj[order] = adj_ranked
    return adj

def fast_simpson(func, a, b, n_grid=1501):
    x = np.linspace(a, b, n_grid)
    return integrate.simpson(func(x), x=x)

def exact_corr_cdf(r_obs, rho, n_eff):
    nu = n_eff - 1.0
    log_c = np.log(nu - 1.0) - 0.5 * np.log(2.0 * np.pi) + special.gammaln(nu) - special.gammaln(nu + 0.5)
    def pdf_vec(r):
        log_num = (nu / 2.0) * np.log(1.0 - rho**2) + ((nu - 3.0) / 2.0) * np.log(1.0 - r**2)
        log_den = (nu - 0.5) * np.log(1.0 - rho * r)
        return np.exp(log_c + log_num - log_den) * special.hyp2f1(0.5, 0.5, nu + 0.5, (1.0 + rho * r) / 2.0)
    return fast_simpson(pdf_vec, -0.99999, r_obs)

def tost_correlation(r_obs, n_eff, delta=0.375):
    z_r, z_d, se_z = np.arctanh(r_obs), np.arctanh(delta), 1.0 / np.sqrt(n_eff - 3.0)
    p_z = max(1.0 - stats.norm.cdf((z_r + z_d) / se_z), stats.norm.cdf((z_r - z_d) / se_z))
    p_ex = max(1.0 - exact_corr_cdf(r_obs, -delta, n_eff), exact_corr_cdf(r_obs, +delta, n_eff))
    return p_z, p_ex, np.tanh(z_r - stats.norm.ppf(0.95) * se_z), np.tanh(z_r + stats.norm.ppf(0.95) * se_z)

def bf01_stretched_beta(r, n, kappa=1.0):
    ab, a = 1.0 / kappa, (n - 1.0) / 2.0
    g_sq = np.exp(2.0 * (special.gammaln(n / 2.0) - special.gammaln(a)))
    def int_vec(rho):
        lp = (ab - 1.0) * np.log(1.0 - rho**2) - (2.0 * ab - 1.0) * np.log(2.0) - special.betaln(ab, ab)
        z = rho * r
        hyp = special.hyp2f1(a, a, 0.5, z**2) + 2.0 * z * g_sq * special.hyp2f1(n / 2.0, n / 2.0, 1.5, z**2)
        return np.exp(lp) * ((1.0 - rho**2)**a) * hyp
    return 1.0 / fast_simpson(int_vec, -0.99999, 0.99999)

def bf10_zellner_siow_gprior(r2, n, p, r_scale):
    def integrand_u(u):
        if u <= 1e-15 or u >= 1.0 - 1e-15:
            return 0.0
        g = (1.0 - u) / u
        lp = 0.5 * np.log(n * r_scale**2 / 2.0) - special.gammaln(0.5) - 1.5 * np.log(g) - (n * r_scale**2) / (2.0 * g)
        lbf = ((n - p - 1.0) / 2.0) * np.log(1.0 + g) - ((n - 1.0) / 2.0) * np.log(1.0 + g * (1.0 - r2))
        return np.exp(lp + lbf - 2.0 * np.log(u))
    return integrate.quad(integrand_u, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=150)[0]

# 3. Table 1 & Table 1B (Descriptives & Spearman)
desc_cols = [
    "Clean_Error_Epochs", "Clean_Correct_Epochs", "Valid_RT_Accuracy_Pct", "Mean_RT_ms",
    "ERN_Frontocentral_uV", "CRN_Frontocentral_uV", "Delta_ERN_Frontocentral_uV",
    "Delta_Pe_Pz_uV", "PES_ms",
] + preds
pd.DataFrame([
    {
        "Variable": c, "N": len(df_strict[c]), "Mean": df_strict[c].mean(),
        "SD": df_strict[c].std(ddof=1), "Median": df_strict[c].median(),
        "IQR": np.subtract(*np.percentile(df_strict[c], [75, 25])),
        "Min": df_strict[c].min(), "Max": df_strict[c].max(),
    }
    for c in desc_cols
]).to_csv(os.path.join(OUT_DIR, f"Table1_Descriptives_N{N_STRICT}.csv"), index=False)

pd.DataFrame([
    {
        "Outcome": o, "Predictor": "Parental_Edu", "N": N_STRICT,
        "Spearman_rho": stats.spearmanr(df_strict["Parental_Edu"], df_strict[o])[0],
        "p_value": stats.spearmanr(df_strict["Parental_Edu"], df_strict[o])[1],
    }
    for o in outs
]).to_csv(os.path.join(OUT_DIR, f"Table1b_Spearman_N{N_STRICT}.csv"), index=False)

# 4. Table 2, Table 2B & Table 2C (Primary OLS with HC3 & finite-sample t(df_resid))
reg_rows, jbf_rows, diag_rows = [], [], []
X_vif = sm.add_constant(df_strict[preds])
vifs = {col: variance_inflation_factor(X_vif.values, i) for i, col in enumerate(X_vif.columns) if col != "const"}

for out in outs:
    y = df_strict[out].values
    m_ols = smf.ols(f"{out} ~ {' + '.join(preds)}", data=df_strict).fit()
    fit = smf.ols(f"{out} ~ {' + '.join(preds)}", data=df_strict).fit(cov_type="HC3", use_t=True)
    mh = smf.rlm(f"{out} ~ {' + '.join(preds)}", data=df_strict, M=sm.robust.norms.HuberT()).fit()
    mp = smf.ols(f"{out} ~ Parental_Edu + Childhood_Subj_SES + Food_Insecurity + HNC_Prorated", data=df_prorated).fit(cov_type="HC3", use_t=True)
    ci = fit.conf_int()
    y_z = (y - y.mean()) / y.std(ddof=1)
    X_z = sm.add_constant((df_strict[preds] - df_strict[preds].mean()) / df_strict[preds].std(ddof=1))
    fit_z = sm.OLS(y_z, X_z).fit(cov_type="HC3", use_t=True)
    wf = fit.wald_test("Parental_Edu = 0, Childhood_Subj_SES = 0, Food_Insecurity = 0, HNC_Adversity = 0", scalar=True, use_f=True)
    wfp = mp.wald_test("Parental_Edu = 0, Childhood_Subj_SES = 0, Food_Insecurity = 0, HNC_Prorated = 0", scalar=True, use_f=True)
    cooks = m_ols.get_influence().cooks_distance[0]
    high_cooks = df_strict.loc[cooks > (4.0 / N_STRICT), "participant_id"].tolist()
    df_nocook = df_strict.loc[~df_strict["participant_id"].isin(high_cooks)]
    m_nc = smf.ols(f"{out} ~ {' + '.join(preds)}", data=df_nocook).fit(cov_type="HC3", use_t=True)
    wf_nc = m_nc.wald_test("Parental_Edu = 0, Childhood_Subj_SES = 0, Food_Insecurity = 0, HNC_Adversity = 0", scalar=True, use_f=True)
    diag_rows.append({
        "Outcome": out, "N_Strict": N_STRICT, "df_resid": int(fit.df_resid),
        "Prorated_N": N_PRORATED, "Prorated_F": float(wfp.fvalue), "Prorated_p": float(wfp.pvalue),
        "High_Cooks_IDs": ",".join(high_cooks), "Excl_Cooks_N": len(df_nocook),
        "Excl_Cooks_F": float(wf_nc.fvalue), "Excl_Cooks_p": float(wf_nc.pvalue),
    })
    for idx, term in enumerate(["Intercept"] + preds):
        reg_rows.append({
            "Outcome": out, "N": N_STRICT, "df_resid": int(fit.df_resid), "Term": term,
            "b": fit.params[term], "SE_HC3": fit.bse[term], "t_HC3": fit.tvalues[term],
            "p_HC3": fit.pvalues[term], "CI95_Low": ci.loc[term, 0], "CI95_High": ci.loc[term, 1],
            "Beta_Std": np.nan if term == "Intercept" else fit_z.params.iloc[idx],
            "Huber_b": mh.params[term], "Huber_p": mh.pvalues[term],
            "VIF": vifs.get(term, np.nan), "R2": fit.rsquared,
            "Joint_Wald_F": float(wf.fvalue), "Joint_Wald_p": float(wf.pvalue),
        })
    for label, r_sc in [("Medium_0.3536", np.sqrt(2) / 4), ("Wide_0.5000", 0.5), ("Unit_1.0000", 1.0), ("JASP_Medium_0.7071", np.sqrt(2) / 2), ("Ultrawide_1.4142", np.sqrt(2))]:
        bf10 = bf10_zellner_siow_gprior(m_ols.rsquared, N_STRICT, len(preds), r_sc)
        jbf_rows.append({"Outcome": out, "N": N_STRICT, "Prior_Scale": label, "R2_Full": m_ols.rsquared, "BF10_Full_vs_Int": bf10, "BF01_Int_vs_Full": 1.0 / bf10})

pd.DataFrame(reg_rows).to_csv(os.path.join(OUT_DIR, f"Table2_Primary_Regression_HC3_N{N_STRICT}.csv"), index=False)
pd.DataFrame(jbf_rows).to_csv(os.path.join(OUT_DIR, f"Table2b_Joint_Model_BF_N{N_STRICT}.csv"), index=False)
pd.DataFrame(diag_rows).to_csv(os.path.join(OUT_DIR, f"Table2e_Diagnostics_Sensitivity_N{N_STRICT}.csv"), index=False)

# 5. Table 3 & Table 3B (Bivariate TOST & Stretched-Beta Bayes Factors)
biv_rows, bf_sens_rows = [], []
for out in outs:
    for pred in preds:
        r, p = stats.pearsonr(df_strict[pred], df_strict[out])
        pz_375, pex_375, ci_l, ci_u = tost_correlation(r, N_STRICT, 0.375)
        _, pex_300, _, _ = tost_correlation(r, N_STRICT, 0.30)
        bf01_1 = bf01_stretched_beta(r, N_STRICT, 1.0)
        biv_rows.append({
            "Outcome": out, "Predictor": pred, "N": N_STRICT, "r": r, "p_unadj": p,
            "CI90_Low": ci_l, "CI90_High": ci_u,
            "TOST_p_FisherZ_0375": pz_375, "TOST_p_Exact_0375": pex_375, "TOST_p_Exact_030": pex_300,
            "BF01_kappa1": bf01_1, "BF10_kappa1": 1.0 / bf01_1,
        })
        for k_lbl, k_val in [("Narrow_0.5", 0.5), ("Default_1.0", 1.0), ("Wide_2.0", 2.0)]:
            bf01_k = bf01_stretched_beta(r, N_STRICT, k_val)
            bf_sens_rows.append({"Outcome": out, "Predictor": pred, "N": N_STRICT, "r": r, "Prior_Kappa": k_lbl, "BF01": bf01_k, "BF10": 1.0 / bf01_k})
df_t3 = pd.DataFrame(biv_rows)
df_t3["p_Holm_8"] = holm_bonferroni(df_t3["p_unadj"].values)
df_t3.to_csv(os.path.join(OUT_DIR, f"Table3_Bivariate_TOST_BF_N{N_STRICT}.csv"), index=False)
pd.DataFrame(bf_sens_rows).to_csv(os.path.join(OUT_DIR, f"Table3b_BF_Prior_Sensitivity_N{N_STRICT}.csv"), index=False)

# 6. Table 4 (Sensitivity Samples)
sens_rows = []
for sample_lbl, dsub, hnc_col in [
    (f"Excl_sub048_N{N_NO048}", df_no048, "HNC_Adversity"),
    (f"Prorated_HNC_N{N_PRORATED}", df_prorated, "HNC_Prorated"),
    (f"Pairwise_Max_N{N_ELIG}", df_elig, "HNC_Adversity"),
]:
    for out in outs:
        for pred_orig in preds:
            pred = hnc_col if pred_orig == "HNC_Adversity" else pred_orig
            sub = dsub.dropna(subset=[out, pred])
            r, p = stats.pearsonr(sub[pred], sub[out])
            _, pex, _, _ = tost_correlation(r, len(sub), 0.375)
            bf01 = bf01_stretched_beta(r, len(sub), 1.0)
            sens_rows.append({"Sample": sample_lbl, "Outcome": out, "Predictor": pred_orig, "N": len(sub), "r": r, "p": p, "TOST_p_Exact_0375": pex, "BF01": bf01})
pd.DataFrame(sens_rows).to_csv(os.path.join(OUT_DIR, "Table4_Sensitivity_Samples.csv"), index=False)

# 7. Table 5A & Table 5B (Categorical Parental Education Sensitivity)
sec_rows = []
for out in ["Delta_Pe_Pz_uV", "ERN_Frontocentral_uV", "CRN_Frontocentral_uV", "Valid_RT_Accuracy_Pct", "Mean_RT_ms"]:
    for pred in preds:
        r, p = stats.pearsonr(df_strict[pred], df_strict[out])
        _, pex, _, _ = tost_correlation(r, N_STRICT, 0.375)
        bf01 = bf01_stretched_beta(r, N_STRICT, 1.0)
        sec_rows.append({"Outcome": out, "Predictor": pred, "N": N_STRICT, "r": r, "p_unadj": p, "TOST_p_Exact_0375": pex, "BF01": bf01})
df_t5 = pd.DataFrame(sec_rows)
df_t5["p_Holm_20"] = holm_bonferroni(df_t5["p_unadj"].values)
df_t5.to_csv(os.path.join(OUT_DIR, f"Table5a_Secondary_Outcomes_N{N_STRICT}.csv"), index=False)

cat_rows = []
for out in outs:
    m_cat = smf.ols(f"{out} ~ C(Parental_Edu) + Childhood_Subj_SES + Food_Insecurity + HNC_Adversity", data=df_strict).fit(cov_type="HC3", use_t=True)
    wf_cat = m_cat.wald_test("C(Parental_Edu)[T.2] = 0, C(Parental_Edu)[T.3] = 0, Childhood_Subj_SES = 0, Food_Insecurity = 0, HNC_Adversity = 0", scalar=True, use_f=True)
    for term in m_cat.params.index:
        cat_rows.append({
            "Outcome": out, "N": N_STRICT, "df_resid": int(m_cat.df_resid), "Term": term,
            "b": m_cat.params[term], "SE_HC3": m_cat.bse[term], "t_HC3": m_cat.tvalues[term],
            "p_HC3": m_cat.pvalues[term], "Joint_Wald_F": float(wf_cat.fvalue), "Joint_Wald_p": float(wf_cat.pvalue),
        })
pd.DataFrame(cat_rows).to_csv(os.path.join(OUT_DIR, f"Table5b_Categorical_Edu_Sensitivity_N{N_STRICT}.csv"), index=False)

# 8. Table 6 (True Single-Trial EEG Epoch & Sequence-Preserving PES Split-Half Reliability)
def classify_flanker_official(stim_code, resp_code):
    s, r = "".join(str(stim_code).split()), "".join(str(resp_code).split())
    return (r[1] == s[2]) if (len(s) == 3 and len(r) == 4 and s.startswith("S") and r.startswith("S") and r[2:4] == s[1:3]) else np.nan

locked_ids = df_strict["participant_id"].tolist()
tern, tcrn, ptrip = {}, {}, {}

for sub in locked_ids:
    raw = mne.io.read_raw_brainvision(f"data/{sub}/eeg/{sub}_task-flanker_eeg.vhdr", preload=True)
    eog = [ch for ch in ["HEL", "HER", "VER"] if ch in raw.ch_names]
    if eog:
        raw.set_channel_types({ch: "eog" for ch in eog})
    raw.set_eeg_reference(["LM", "RM"]).filter(0.1, 30.0, method="iir")
    ev = pd.read_csv(f"data/{sub}/eeg/{sub}_task-flanker_events.tsv", sep="\t")
    ev["c"] = ev["value"].astype(str).str.strip()
    tr, ls, lt, oidx = [], None, None, -1
    for _, r in ev.iterrows():
        if r["c"] in ["S 11", "S 12", "S 21", "S 22"]:
            oidx += 1
            ls, lt = r["c"], r["onset"]
        elif r["c"] in ["S111", "S112", "S121", "S122", "S211", "S212", "S221", "S222"] and ls is not None:
            if oidx >= 10:
                cor = classify_flanker_official(ls, r["c"])
                rt = (r["onset"] - (lt + 0.020)) * 1000.0
                if pd.notna(cor) and 150.0 <= rt <= 1500.0:
                    tr.append({"oidx": oidx, "ro": r["onset"], "cor": bool(cor), "rt": rt})
            ls = None
    dfv = pd.DataFrame(tr)
    trips, lu = [], -2
    for i in range(1, len(dfv) - 1):
        if dfv.loc[i - 1, "oidx"] <= lu:
            continue
        if (dfv.loc[i - 1, "oidx"] == dfv.loc[i, "oidx"] - 1) and (dfv.loc[i + 1, "oidx"] == dfv.loc[i, "oidx"] + 1):
            if (not dfv.loc[i, "cor"]) and dfv.loc[i - 1, "cor"] and dfv.loc[i + 1, "cor"]:
                trips.append(dfv.loc[i + 1, "rt"] - dfv.loc[i - 1, "rt"])
                lu = dfv.loc[i + 1, "oidx"]
    ptrip[sub] = np.array(trips)
    mev = np.array([[int(round(r["ro"] * raw.info["sfreq"])), 0, 1 if r["cor"] else 2] for _, r in dfv.iterrows() if int(round(r["ro"] * raw.info["sfreq"])) < raw.n_times])
    ep = mne.Epochs(raw, mev, {"Correct": 1, "Error": 2}, -0.4, 0.6, (-0.4, -0.2), reject=dict(eeg=100e-6), preload=True)
    tern[sub] = ep["Error"].copy().pick(["Fz", "FC1", "FC2"]).crop(0.0, 0.1).get_data().mean(axis=(1, 2)) * 1e6
    tcrn[sub] = ep["Correct"].copy().pick(["Fz", "FC1", "FC2"]).crop(0.0, 0.1).get_data().mean(axis=(1, 2)) * 1e6

sb = lambda r: (2.0 * r) / (1.0 + r)
rng = np.random.default_rng(42)
rel_rows = []

for lbl, min_e in [(f"Delta_ERN_Full_N{N_STRICT}", 6), ("Delta_ERN_HighTrial_ge14", 14)]:
    ss = [s for s in locked_ids if len(tern[s]) >= min_e]
    sbs = []
    for _ in range(2000):
        h1, h2 = [], []
        for s in ss:
            e_idx, c_idx = rng.permutation(len(tern[s])), rng.permutation(len(tcrn[s]))
            em, cm = len(e_idx) // 2, len(c_idx) // 2
            h1.append(tern[s][e_idx[:em]].mean() - tcrn[s][c_idx[:cm]].mean())
            h2.append(tern[s][e_idx[em:2 * em]].mean() - tcrn[s][c_idx[cm:2 * cm]].mean())
        sbs.append(sb(stats.pearsonr(h1, h2)[0]))
    rel_rows.append({
        "Metric": lbl, "k": len(ss), "Mean_r_SB": np.mean(sbs),
        "Interval_Low": np.percentile(sbs, 2.5), "Interval_High": np.percentile(sbs, 97.5),
        "Interval_Type": "2000_Random_Trial_Splits_Pct95",
    })

pes_elig = [s for s in locked_ids if len(ptrip[s]) >= 4]
fh = np.array([ptrip[s][:len(ptrip[s]) // 2].mean() for s in pes_elig])
sh = np.array([ptrip[s][len(ptrip[s]) // 2:2 * (len(ptrip[s]) // 2)].mean() for s in pes_elig])
odd = np.array([ptrip[s][0::2].mean() for s in pes_elig])
even = np.array([ptrip[s][1::2].mean() for s in pes_elig])

for lbl, a, b in [("PES_Chronological_Split", fh, sh), ("PES_OddEven_Split", odd, even)]:
    r_obs = sb(stats.pearsonr(a, b)[0])
    boot_sbs = []
    for _ in range(2000):
        idx = rng.choice(len(pes_elig), size=len(pes_elig), replace=True)
        if np.std(a[idx]) > 0 and np.std(b[idx]) > 0:
            boot_sbs.append(sb(stats.pearsonr(a[idx], b[idx])[0]))
    rel_rows.append({
        "Metric": lbl, "k": len(pes_elig), "Mean_r_SB": r_obs,
        "Interval_Low": np.percentile(boot_sbs, 2.5), "Interval_High": np.percentile(boot_sbs, 97.5),
        "Interval_Type": "2000_Participant_Bootstrap_CI95",
    })

pd.DataFrame(rel_rows).to_csv(os.path.join(OUT_DIR, f"Table6_True_TrialLevel_Reliability_N{N_STRICT}.csv"), index=False)

# 9. Figure 1
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), dpi=200)
pred_labels = ["Parental Education (1–3)", "Childhood Subjective SES (1–10)", "Food Insecurity (0–6)", "HNC Adversity (0–10)"]
out_labels = ["ΔERN Frontocentral (μV)", "Post-Error Slowing (ms)"]
for row_i, (out, ylab) in enumerate(zip(outs, out_labels)):
    for col_i, (pred, xlab) in enumerate(zip(preds, pred_labels)):
        ax = axes[row_i, col_i]
        x, y = df_strict[pred].values, df_strict[out].values
        ax.scatter(x, y, alpha=0.75, color="#2b5c8f", edgecolor="white", s=45)
        slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, intercept + slope * x_line, color="#b22222", lw=1.8)
        ax.set_title(f"r = {r_val:.2f}, p = {p_val:.2f}", fontsize=10, fontweight="bold")
        if col_i == 0:
            ax.set_ylabel(ylab, fontsize=10, fontweight="bold")
        if row_i == 1:
            ax.set_xlabel(xlab, fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"Figure1_Primary_Bivariate_Panels_N{N_STRICT}.png"))
plt.close()
print(f"CLEAN RUN COMPLETE: Generated all 12 tables and Figure 1 for Strict N={N_STRICT}.")

# 9. Table 2c (Zellner-Siow 0.25-0.50 Prior Grid)
grid_rows = []
for out in outs:
    m_ols_2c = smf.ols(f"{out} ~ Parental_Edu + Childhood_Subj_SES + Food_Insecurity + HNC_Adversity", data=df_strict).fit()
    for r_scale in np.linspace(0.25, 0.50, 26):
        bf10 = bf10_zellner_siow_gprior(m_ols_2c.rsquared, N_STRICT, len(preds), float(r_scale))
        grid_rows.append({"Outcome": out, "Prior_Scale_r": round(float(r_scale), 4), "BF01": 1.0 / bf10, "BF10": bf10})
pd.DataFrame(grid_rows).to_csv(os.path.join(OUT_DIR, f"Table2c_ZS_Prior_Grid_025_050_N{N_STRICT}.csv"), index=False)
print("Complete manuscript pipeline finished (all 12 tables generated from raw data).")

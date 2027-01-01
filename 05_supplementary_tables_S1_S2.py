"""Reproduce Supplementary Tables S1 and S2.

S1: HC3 regression for conventional global post-error slowing (needs the event files
downloaded by script 01). S2: stratified paired bootstrap of slope differences between the
strict (N = 52) and HNC-prorated (N = 55) samples (needs only the public dataset).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import integrate, special

DATA_ROOT = Path("data")
OUT_DIR = Path("supplementary_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STIM_CODES = {"S 11", "S 12", "S 21", "S 22"}
RESP_CODES = {"S111", "S112", "S121", "S122", "S211", "S212", "S221", "S222"}
PREDS = ["Parental_Edu", "Childhood_Subj_SES", "Food_Insecurity", "HNC_Adversity"]
LABELS = ["Parental Education", "Childhood Subjective SES", "Food Insecurity", "HNC Adversity"]

df = pd.read_csv("public_analysis_dataset_minimized.csv")
df["Parental_Edu"] = df["Parental_Edu_Grouped"].map({
    "High School or Less": 1,
    "Some College or Associate Degree": 2,
    "Bachelor's Degree or Higher": 3,
})
df["Childhood_Subj_SES"] = df["Subjective_SES"]
df["Food_Insecurity"] = df["Food_Insecurity_Composite"]
df["HNC_Adversity"] = df["HNC_Adversity_Composite"]
outcomes = ["Delta_ERN_Frontocentral_uV", "PES_ms"]
strict = df.dropna(subset=PREDS + outcomes).reset_index(drop=True)


def global_pes(sub):
    """Mean post-error correct RT minus mean post-correct correct RT (adjacent trials only)."""
    events = pd.read_csv(DATA_ROOT / sub / "eeg" / f"{sub}_task-flanker_events.tsv", sep="\t")
    trials, stim, onset, index = {}, None, None, -1
    for value, time in zip(events["value"].astype(str).str.strip(), events["onset"]):
        if value in STIM_CODES:
            index, stim, onset = index + 1, value, time
        elif value in RESP_CODES and stim is not None:
            rt = (time - (onset + 0.020)) * 1000.0
            s, r = "".join(stim.split()), value
            if index >= 10 and r[2:4] == s[1:3] and 150.0 <= rt <= 1500.0:
                trials[index] = (r[1] == s[2], rt)
            stim = None
    post_error, post_correct = [], []
    for i, (correct, rt) in trials.items():
        if correct and i - 1 in trials:
            (post_correct if trials[i - 1][0] else post_error).append(rt)
    return np.mean(post_error) - np.mean(post_correct)


def jzs_bf01(n, p, r2, r_scale):
    scale = n * r_scale ** 2 / 2.0

    def integrand(g):
        if g <= 0.0:
            return 0.0
        log_bf = (n - p - 1) / 2.0 * np.log1p(g) - (n - 1) / 2.0 * np.log1p(g * (1.0 - r2))
        log_prior = 0.5 * np.log(scale) - special.gammaln(0.5) - 1.5 * np.log(g) - scale / g
        return np.exp(log_bf + log_prior)

    return 1.0 / integrate.quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=150)[0]


def table_s1():
    data = strict.copy()
    data["Global_PES_ms"] = [global_pes(sub) for sub in data["participant_id"]]
    formula = "Global_PES_ms ~ " + " + ".join(PREDS)
    ols = smf.ols(formula, data=data).fit()
    hc3 = smf.ols(formula, data=data).fit(cov_type="HC3", use_t=True)
    wald = hc3.wald_test(", ".join(f"{p} = 0" for p in PREDS), scalar=True, use_f=True)
    ci = hc3.conf_int()
    rows = []
    for term, label in zip(hc3.params.index, ["Intercept"] + LABELS):
        rows.append({
            "Term": label, "b": hc3.params[term], "SE_HC3": hc3.bse[term],
            "t_HC3": hc3.tvalues[term], "p_HC3": hc3.pvalues[term],
            "CI95_Low": ci.loc[term, 0], "CI95_High": ci.loc[term, 1], "R2": ols.rsquared,
            "HC3_Wald_F": f"{float(wald.statistic):.2f} (p={float(wald.pvalue):.3f})",
            "OLS_F": f"{ols.fvalue:.2f} (p={ols.f_pvalue:.3f})",
            "JZS_BF01_Span": f"{jzs_bf01(len(data), 4, ols.rsquared, 0.25):.2f}-"
                             f"{jzs_bf01(len(data), 4, ols.rsquared, np.sqrt(2.0)):.2f}",
        })
    return pd.DataFrame(rows).round(4)


def table_s2():
    columns = ["Parental_Edu", "Childhood_Subj_SES", "Food_Insecurity"]
    full = df.dropna(subset=columns + outcomes + ["HNC_Adversity_Prorated"])
    common = full.dropna(subset=["HNC_Adversity_Composite"])
    extra = full[full["HNC_Adversity_Composite"].isna()]
    n_common, n_extra = len(common), len(extra)

    def matrices(frame, hnc):
        x = np.column_stack([np.ones(len(frame)), frame[columns + [hnc]]]).astype(float)
        return x, frame[outcomes].to_numpy(float)

    xs, ys = matrices(common, "HNC_Adversity_Composite")
    xp, yp = matrices(pd.concat([common, extra]), "HNC_Adversity_Prorated")

    def fit(x, y):
        return np.linalg.lstsq(x, y, rcond=None)[0]

    strict_b, prorated_b = fit(xs, ys), fit(xp, yp)
    rng = np.random.Generator(np.random.PCG64(42))
    draws = []
    for _ in range(10000):
        i = rng.integers(0, n_common, n_common)
        j = rng.integers(0, n_extra, n_extra) + n_common
        k = np.concatenate([i, j])
        draws.append(fit(xp[k], yp[k]) - fit(xs[i], ys[i]))
    draws = np.array(draws)
    rows = []
    for c, outcome in enumerate(["Delta_ERN (uV)", "Local C-E-C PES (ms)"]):
        for t, label in enumerate(LABELS, start=1):
            low, high = np.percentile(draws[:, t, c], [2.5, 97.5])
            rows.append({
                "Outcome": outcome, "Predictor": label, "b_Strict_N52": strict_b[t, c],
                "b_Prorated_N55": prorated_b[t, c], "Delta_b": prorated_b[t, c] - strict_b[t, c],
                "Bootstrap_Mean_Delta_b": draws[:, t, c].mean(),
                "Boot_CI95_Low": low, "Boot_CI95_High": high,
            })
    return pd.DataFrame(rows).round(4)


s2 = table_s2()
s2.to_csv(OUT_DIR / "Supplementary_Table_S2.csv", index=False)
print(s2.to_string(index=False))

if DATA_ROOT.exists():
    s1 = table_s1()
    s1.to_csv(OUT_DIR / "Supplementary_Table_S1.csv", index=False)
    print(s1.to_string(index=False))
else:
    print("Table S1 skipped: event files not found. Run 01_extract_erp_and_behavior.py first.")

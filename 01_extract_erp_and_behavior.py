import os
import openneuro
import pandas as pd
import numpy as np
import mne

mne.set_log_level("ERROR")

# 1. Download Flanker EEG and metadata from OpenNeuro ds006018
os.makedirs("data", exist_ok=True)
openneuro.download(
    dataset="ds006018",
    tag="1.2.2",  # dataset version cited in the README
    target_dir="data",
    include=["participants.tsv", "sub-*/eeg/*_task-flanker_events.tsv", "sub-*/eeg/*_task-flanker_eeg.*"],
)

def classify_flanker_official(stim_code, resp_code):
    """Official ds006018 BIDS stimulus-response accuracy mapping."""
    s = "".join(str(stim_code).split())
    r = "".join(str(resp_code).split())
    if len(s) == 3 and len(r) == 4 and s.startswith("S") and r.startswith("S") and r[2:4] == s[1:3]:
        return r[1] == s[2]
    return np.nan

df_part = pd.read_csv("data/participants.tsv", sep="\t")
flanker_subs = df_part[df_part["FlankerEEG"] == 1]["participant_id"].tolist()

records = []
exclusion_log = []

for sub in flanker_subs:
    ev_file = f"data/{sub}/eeg/{sub}_task-flanker_events.tsv"
    vhdr_file = f"data/{sub}/eeg/{sub}_task-flanker_eeg.vhdr"
    if not (os.path.exists(ev_file) and os.path.exists(vhdr_file)):
        exclusion_log.append({"participant_id": sub, "stage": "Missing_EEG_Files"})
        continue

    ev = pd.read_csv(ev_file, sep="\t")
    ev["code"] = ev["value"].astype(str).str.strip()

    trials = []
    last_stim, last_time, stim_idx = None, None, -1

    for _, row in ev.iterrows():
        c = row["code"]
        if c in ["S 11", "S 12", "S 21", "S 22"]:
            stim_idx += 1
            last_stim, last_time = c, row["onset"]
        elif c in ["S111", "S112", "S121", "S122", "S211", "S212", "S221", "S222"] and last_stim is not None:
            if stim_idx >= 10:  # Exclude first 10 practice trials
                cor = classify_flanker_official(last_stim, c)
                if pd.notna(cor):
                    rt = (row["onset"] - (last_time + 0.020)) * 1000.0  # 20 ms display trigger delay correction
                    if 150.0 <= rt <= 1500.0:
                        trials.append({
                            "orig_idx": stim_idx,
                            "resp_onset": row["onset"],
                            "correct": bool(cor),
                            "rt": rt,
                        })
            last_stim = None

    df_t = pd.DataFrame(trials)
    if len(df_t) == 0:
        exclusion_log.append({"participant_id": sub, "stage": "Zero_Valid_RT_Trials"})
        continue

    # Valid-RT-trial accuracy (denominator = matched post-practice trials within 150-1500 ms)
    valid_rt_acc_pct = float(df_t["correct"].mean() * 100.0)
    if valid_rt_acc_pct < 60.0:
        exclusion_log.append({
            "participant_id": sub,
            "stage": f"Valid_RT_Accuracy_Below_60pct ({valid_rt_acc_pct:.2f}%)",
        })
        continue

    # Strictly consecutive, non-overlapping C-E-C triplets (Dutilh et al., 2012)
    pes_diffs = []
    last_used_orig = -2
    for i in range(1, len(df_t) - 1):
        if df_t.loc[i - 1, "orig_idx"] <= last_used_orig:
            continue
        if (df_t.loc[i - 1, "orig_idx"] == df_t.loc[i, "orig_idx"] - 1) and (df_t.loc[i + 1, "orig_idx"] == df_t.loc[i, "orig_idx"] + 1):
            if (not df_t.loc[i, "correct"]) and df_t.loc[i - 1, "correct"] and df_t.loc[i + 1, "correct"]:
                pes_diffs.append(df_t.loc[i + 1, "rt"] - df_t.loc[i - 1, "rt"])
                last_used_orig = df_t.loc[i + 1, "orig_idx"]
    pes_ms = float(np.mean(pes_diffs)) if len(pes_diffs) > 0 else np.nan

    # EEG Preprocessing
    raw = mne.io.read_raw_brainvision(vhdr_file, preload=True)
    sfreq = raw.info["sfreq"]
    eog_chs = [ch for ch in ["HEL", "HER", "VER"] if ch in raw.ch_names]
    if eog_chs:
        raw.set_channel_types({ch: "eog" for ch in eog_chs})
    mastoids = [ch for ch in ["LM", "RM"] if ch in raw.ch_names]
    raw.set_eeg_reference(ref_channels=mastoids if len(mastoids) == 2 else "average")
    raw.filter(l_freq=0.1, h_freq=30.0, method="iir")

    mne_events = np.array([
        [int(round(r["resp_onset"] * sfreq)), 0, 1 if r["correct"] else 2]
        for _, r in df_t.iterrows()
        if int(round(r["resp_onset"] * sfreq)) < raw.n_times
    ])

    epochs = mne.Epochs(
        raw,
        mne_events,
        event_id={"Correct": 1, "Error": 2},
        tmin=-0.4,
        tmax=0.6,
        baseline=(-0.4, -0.2),
        reject=dict(eeg=100e-6),
        preload=True,
    )

    n_err, n_cor = len(epochs["Error"]), len(epochs["Correct"])
    if n_err >= 6 and n_cor >= 6:
        roi = [ch for ch in ["Fz", "FC1", "FC2"] if ch in epochs.ch_names]
        ern_fc = epochs["Error"].average().copy().pick(roi).crop(0.0, 0.100).data.mean() * 1e6
        crn_fc = epochs["Correct"].average().copy().pick(roi).crop(0.0, 0.100).data.mean() * 1e6
        pe_pz = epochs["Error"].average().copy().pick(["Pz"]).crop(0.200, 0.400).data.mean() * 1e6
        pc_pz = epochs["Correct"].average().copy().pick(["Pz"]).crop(0.200, 0.400).data.mean() * 1e6

        records.append({
            "participant_id": sub,
            "Valid_RT_Trials": len(df_t),
            "Valid_RT_Accuracy_Pct": round(valid_rt_acc_pct, 2),
            "Mean_RT_ms": round(df_t["rt"].mean(), 2),
            "Clean_Error_Epochs": n_err,
            "Clean_Correct_Epochs": n_cor,
            "NonOverlap_PES_Triplets": len(pes_diffs),
            "PES_ms": round(pes_ms, 2),
            "ERN_Frontocentral_uV": round(ern_fc, 3),
            "CRN_Frontocentral_uV": round(crn_fc, 3),
            "Delta_ERN_Frontocentral_uV": round(ern_fc - crn_fc, 3),
            "Delta_Pe_Pz_uV": round(pe_pz - pc_pz, 3),
        })
    else:
        exclusion_log.append({
            "participant_id": sub,
            "stage": f"Low_Clean_Epochs (Err={n_err}, Cor={n_cor})",
        })

df_out = pd.merge(df_part, pd.DataFrame(records), on="participant_id")
df_out.to_csv("final_ern_ses_dataset_v3.csv", index=False)
pd.DataFrame(exclusion_log).to_csv("participant_exclusion_log.csv", index=False)
print(f"Extraction complete: saved {len(df_out)} valid ERP records to final_ern_ses_dataset_v3.csv")
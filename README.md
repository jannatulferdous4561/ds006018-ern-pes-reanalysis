# Reproducible Analysis of Neural and Behavioral Error Monitoring (OpenNeuro ds006018)

**Author:** Jannatul Ferdous (Department of Economics, Jahangirnagar University)  
**Manuscript Status:** Under review at International Journal of Psychophysiology  
**Archived Release (Zenodo):** https://doi.org/10.5281/zenodo.25062077 (Concept DOI: https://doi.org/10.5281/zenodo.24866875)

## 1. Research Question & Overview

This repository provides preprocessing, statistical modeling, equivalence testing, Bayesian comparison, and psychometric reliability code for examining whether retrospective childhood socioeconomic background (`Parental_Edu`, `Childhood_Subj_SES`) and proximal adulthood material adversity (`Food_Insecurity`, `HNC_Adversity`) relate to response-locked error-related negativity (ΔERN), error positivity (ΔPe), and local post-error slowing (PES) in young adults (N = 52 strict complete-case; N = 51–58 sensitivity samples).

## 2. Dataset Source

Raw BIDS-formatted EEG and survey data are publicly available via OpenNeuro:

Isbell, E., Peters, A. N., Richardson, D. M., & Rodas De León, N. E. (2025). Cognitive electrophysiology in socioeconomic context in adulthood: An EEG dataset (ds006018, version 1.2.2). OpenNeuro. https://doi.org/10.18112/openneuro.ds006018.v1.2.2

## 3. Repository Structure & File Manifest

- `01_extract_erp_and_behavior.py`: Downloads ds006018 version 1.2.2 via `openneuro-py`, extracts participant-level ΔERN (Fz, FC1, FC2; 0–100 ms), ΔPe (Pz; 200–400 ms), valid-RT accuracy, and non-overlapping C–E–C PES triplets, and generates `final_ern_ses_dataset_v3.csv` and `participant_exclusion_log.csv`.
- `02_run_complete_manuscript_pipeline.py`: Reads `final_ern_ses_dataset_v3.csv` and runs the statistical pipeline (HC3 regressions, Huber RLM, sensitivity samples, influence diagnostics, numerical quadrature TOST, JZS and stretched-beta Bayes factors, and Spearman–Brown split-half reliability).
- `03_run_public_minimized_pipeline.py`: Reproduces the tabular results from `public_analysis_dataset_minimized.csv` without raw EEG (all tables except trial-level reliability).
- `04_congruency_matched_PES_sensitivity.py`: Congruency-matched C–E–C PES sensitivity regressions. Needs the event files downloaded by script 01.
- `public_analysis_dataset_minimized.csv`: De-identified participant-level analysis dataset (N = 58 survey-eligible; N = 52 strict complete-case).
- `participant_exclusion_log.csv`: Participant exclusions with reasons.
- `Supplementary_Table_S1_Conventional_Global_PES_N52.csv`: Conventional global post-error slowing sensitivity regression. The script that generated this table is not yet in this repository.
- `Supplementary_Table_S2_Stratified_Bootstrap_N52_N55.csv`: Stratified paired bootstrap slope comparisons. The script that generated this table is not yet in this repository.
- `PROVENANCE_SHA256_MANIFEST_V92.csv`: SHA-256 checksums for the V92 manuscript file and Supplementary Tables S1–S2.
- `Figure_1_HighRes.png`: Unadjusted bivariate associations (N = 52).

## 4. Installation & Execution

```bash
pip install -r requirements.txt
```

Fast reproduction, without raw EEG:

```bash
python 03_run_public_minimized_pipeline.py
```

Full run from raw EEG:

```bash
python 01_extract_erp_and_behavior.py
python 02_run_complete_manuscript_pipeline.py
python 04_congruency_matched_PES_sensitivity.py
```

## 5. Primary Bivariate Associations

![Figure 1: Primary bivariate associations](Figure_1_HighRes.png)

## Changes after release v1.1.0 (31 December 2026)

- Scripts 02 and 03 now save the sensitivity diagnostics that were computed but not written to file (`Table2e_Diagnostics_Sensitivity_N52.csv`).
- Script 04 now reads the public dataset, which holds the composite score columns it needs.
- Script 01 now requests dataset version 1.2.2 explicitly.
- A closing message in script 03 was corrected.

The ten tables that script 03 produced before these changes are byte-identical after them. Scripts 01, 02 and 04 were checked for syntax only and have not been re-run on raw EEG after these changes. The Zenodo archive holds the earlier version.

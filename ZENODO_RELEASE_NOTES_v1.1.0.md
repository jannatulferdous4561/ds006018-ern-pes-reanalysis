### Release v1.1.0 — Revision & Audit Freeze

This release updates the initial archive (v1.0.2, DOI: 10.5281/zenodo.24866876) to include the sensitivity analyses, updated categorical education Wald statistics, and cryptographic provenance manifest generated during manuscript revision:

1. **Congruency-Matched PES Sensitivity Pipeline (`04_congruency_matched_PES_sensitivity.py` & `congruency_matched_pes_audit_FINAL/`):**
   - Evaluates non-overlapping C-E-C triplets matched on pre- and post-error flanker congruency (`S 11`/`S 22` = congruent; `S 12`/`S 21` = incongruent).
   - Note on sample counts: Applying the minimum threshold of >= 4 matched triplets per participant (excluding `sub-053` with 3 matched triplets) retains N = 57 survey-eligible participants and N = 51 strict complete-case participants.
2. **Updated Categorical Parental Education Table (`reproduced_manuscript_outputs/Table5b_Categorical_Edu_Sensitivity_N52_UPDATED.csv`):**
   - Supersedes the earlier 10-column `Table5b_Categorical_Edu_Sensitivity_N52.csv` by reporting education-specific joint Wald tests (df = 2, 46) separately from overall five-predictor model Wald tests (df = 5, 46).
3. **Cryptographic Provenance Manifest (`PROVENANCE_SHA256_MANIFEST.csv`):**
   - Records full 64-character SHA-256 checksums and file sizes across all 48 archived scripts, datasets, and output tables for byte-level integrity verification.

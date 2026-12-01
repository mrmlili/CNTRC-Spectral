JAMDA R1 — Independent Computational Supplement (v0.2)
Date: 2026-11-14

PURPOSE AND EVIDENCE BOUNDARY
This archive accompanies a bounded, independent reconstruction of selected parts of the mathematical model described in the published JAMDA article. It is not the original authors' undocumented ANM/HBM implementation and does not reproduce the unavailable FEM/COMSOL, original Sobol, or original Monte Carlo workflows. The archived code and results must not be described as the recovery or correction of the original author-side code.

The archive contains two classes of records:
(A) manuscript-supporting calculations used in the revised main text; and
(B) auxiliary solver diagnostics included for reproducibility and branch verification but not presented as additional main-text parametric findings.

A. MANUSCRIPT-SUPPORTING CALCULATIONS
- Section-property and linear-frequency records for the printed material law and nominal configuration.
- Independent C-C HBM comparison of UD, FG-O, and FG-X at V*=0.10, eta_E=0.80, a=0.30, N_Ritz=15, Q=220, with harmonic continuation through H=19 for the reported target point.
- C-C amplitude-continuation records at H=9 for a=0.05...0.30 (12 points per profile), plus selected Ritz-order and harmonic-truncation records.
- Test code and a reference-environment test log for the independent mathematical/numerical components.

B. AUXILIARY PRIMARY-BRANCH AND TIME-DOMAIN DIAGNOSTICS
The archive additionally includes v0.6 branch-aware diagnostics for FG-O at V*=0.10 and a=w0/h=1.00 under both C-C and S-S transverse conditions. These are independent solver checks for the explicitly stated reconstructed model; they are not original-author numerical results and are not used to broaden the main-text result claims.

The N_Ritz=15 primary-branch harmonic continuation is recorded for odd cutoffs from H=9 through H=33. For C-C, the H=9 base point does not pass the strict full-residual gate (3.313e-8); the first accepted cutoff is H=11, and the H=33 result is 432.057502385393 Hz with full residual 1.978e-12. For S-S, the H=9 point passes, and the H=33 result is 306.182056713709 Hz with full residual 1.310e-16. The first-harmonic fractions at the H=33 target are approximately 0.9891 (C-C) and 0.9642 (S-S). These are finite-cutoff diagnostics, not a proof of global or asymptotic convergence.

Independent DOP853 time-integration checks use lower Ritz orders and compare each time-domain frequency against the HBM solution at the same Ritz order and branch:
- C-C / FG-O / V*=0.10 / a=1.00 / N_Ritz=9 / H=13: HBM 432.057439885780 Hz; time-domain 432.057439932198 Hz; relative difference 1.0743e-10; first-harmonic fraction 0.9891; full HBM residual 3.7961e-9; relative energy drift 1.7197e-14; four periods detected.
- S-S / FG-O / V*=0.10 / a=1.00 / N_Ritz=7 / H=33: HBM 306.182094030999 Hz; time-domain 306.182094031007 Hz; relative difference 2.4692e-14; first-harmonic fraction 0.9642; full HBM residual 3.8183e-18; relative energy drift 4.7888e-14; five periods detected.

Both time-domain checks use six HBM periods, DOP853 with rtol=2e-10 and atol=2e-12. The lower-order HBM frequencies differ from the corresponding N_Ritz=15, H=33 branch frequencies by 1.4466e-7 (C-C) and 1.2188e-7 (S-S), respectively. This is configuration-specific cross-check evidence, not a universal accuracy guarantee.

A previous direct S-S solution at H=27 passed a residual gate but had a first-harmonic fraction below 1e-8. It is retained in the audit code as a period-tripled alias and is explicitly not classified as the minimal-period primary fundamental branch. The v0.6 branch-aware workflow uses the first-harmonic branch gate (minimum fraction 0.5) in addition to the equation residual.

REFERENCE ENVIRONMENT AND TESTS
Reference execution environment: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, Linux x86_64. The included test log records 30/30 tests passing in that environment. The test log and runner outputs do not certify the unavailable author-side implementation.

REPRODUCIBILITY NOTES
1. The CSV files preserve selected output records, including the v0.6 primary-branch continuation and DOP853 cross-checks. The matching run drivers and implementation modules are included.
2. The script run_primary_branch_validation_v0.6.py writes into code/results/. Existing result files are evidence and should not be overwritten; rerun only in a fresh archive copy or with a different output directory.
3. The plotting script reads the 128-row manuscript-results CSV and filters the 36 strict-pass H=9 amplitude-continuation records. It does not solve the beam equations or alter numerical data.
4. The reference test log records the test suite in its stated environment. It does not certify original author code or reproduce unavailable original FEM/COMSOL, Sobol, or Monte Carlo results.
5. The computational archive does not include original author-side source files, original submission files, reviewer correspondence, or private author contact information. Repository-level citation metadata identify the published article and its authors.

DEPENDENCIES
Reference environment: Python 3.13.5; NumPy 2.3.5; SciPy 1.17.0. Plot generation: Matplotlib (see requirements-plot.txt). requirements.txt gives core package requirements.

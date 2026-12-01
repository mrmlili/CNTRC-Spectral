# Auxiliary high-amplitude solver diagnostics — scope note

These records are independent tests of the reconstructed printed beam model, not reproduction of the original authors' S-S or C-C nonlinear workflow.

## Configurations and cross-checks

| Boundary | Profile | V* | a | N_Ritz for DOP853 | H | HBM frequency (Hz) | DOP853 frequency (Hz) | Relative difference | HBM full residual | First-harmonic fraction | Relative energy drift | Periods |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C-C | FG-O | 0.10 | 1.00 | 9 | 13 | 432.057439885780 | 432.057439932198 | 1.0743e-10 | 3.7961e-9 | 0.989116 | 1.7197e-14 | 4 |
| S-S | FG-O | 0.10 | 1.00 | 7 | 33 | 306.182094030999 | 306.182094031007 | 2.4692e-14 | 3.8183e-18 | 0.964163 | 4.7888e-14 | 5 |

DOP853 settings: six HBM periods, relative tolerance `2e-10`, absolute tolerance `2e-12`.

## N_Ritz=15 branch references

The v0.6 branch-aware continuation records N_Ritz=15 results through H=33: C-C/FG-O `432.057502385393 Hz` (full residual `1.9780e-12`) and S-S/FG-O `306.182056713709 Hz` (full residual `1.3100e-16`). The lower-order DOP853 checks differ from these N=15 frequencies by `1.4466e-7` and `1.2188e-7`, respectively.

For C-C, the initial H=9 base point does not pass the strict full-residual gate; the H=11...33 harmonic continuation does. For S-S, H=9...33 passes the recorded branch/residual criteria. These checks are limited to the stated configurations.

## Alias guard

The archive retains a direct S-S H=27 residual-passing solution whose midspan first-harmonic fraction is below `1e-8`. The v0.6 diagnostic identifies it as a period-tripled alias, not the minimal-period fundamental branch. The primary-branch gate requires a first-harmonic fraction at least `0.5` as well as the full-equation residual gate.

## Interpretation limit

These tests corroborate the independent HBM implementation for two specific high-amplitude FG-O cases. They do not establish general stability, global branch uniqueness, universal harmonic convergence, or fidelity to the unavailable author-side ANM/HBM code.

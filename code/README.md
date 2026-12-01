# Code and results

This directory contains the independent implementation and selected computational records associated with the JAMDA article.

## Main modules

- `jamda_reference.py`: beam model, section properties, Ritz basis/matrices, and nonlinear generalized force.
- `hbm.py`: cosine harmonic-balance solver and amplitude continuation.
- `fundamental_branch.py`: branch-aware continuation and first-harmonic branch diagnostic.
- `time_domain.py`: independent time-integration cross-checks.
- `run_JAMDA_CC_profile_comparison_UD_FGO_a030_N15_v0.1.py`: controlled C–C profile comparison.
- `run_JAMDA_FGO_Ritz_convergence_CC_a030_v0.1.py` and `run_JAMDA_FGX_Ritz_convergence_CC_a030_v0.1.py`: selected Ritz-order comparisons.
- `run_JAMDA_UD_harmonic_convergence_a100_N15_v0.1.py`: selected UD harmonic-truncation comparison.
- `run_primary_branch_validation_v0.6.py`: auxiliary primary-branch and time-domain diagnostics.

`results/` stores archived outputs. Existing result files are evidence and should not be overwritten by a rerun; use a fresh copy or choose a separate output directory. The scope note at repository root distinguishes manuscript-supporting results from auxiliary diagnostics.

## Dependencies and tests

Core dependencies are listed in `requirements.txt`; plotting dependencies are listed in `requirements-plot.txt`. Run tests from repository root with `PYTHONPATH=code` (and, on some systems, BLAS thread limits); see the root README for platform-specific commands.

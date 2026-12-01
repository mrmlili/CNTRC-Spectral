# An Independent Reduced-Order Chebyshev–Ritz Analysis of Nonlinear Vibration in Functionally Graded CNT-Reinforced Composite Beams

**Authors:** Maryam Jalili and Samad Noeiaghdam
**Journal article:** *Journal of Applied Mathematics & Data Analytics*, 2(4) (2026), 58–72.

- Official article page: <https://jamda.abru.ac.ir/article_746846.html>
- Published article PDF: <https://jamda.abru.ac.ir/article_746846_3e22945adcf9ba1c5a6947ffa81dd41c.pdf>

## Repository contents

This repository contains an independently implemented computational reconstruction of selected consequences of the beam model specified in the published article:

- `code/`: implementation modules, selected run drivers, environment requirements, and machine-readable result files.
- `code/results/`: selected section-property, linear-frequency, harmonic-balance, Ritz-order, harmonic-truncation, and time-domain diagnostic outputs, together with the manuscript figure and test log.
- `tests/`: unit and numerical cross-check tests for the included independent implementation.
- `SUPPLEMENT_SCOPE.md`: the scope and evidence boundary of the archived calculations, including the distinction between manuscript-supporting calculations and auxiliary diagnostics.

## Scientific scope and limitations

The code is an **independent reconstruction** from the printed governing equation, material law, CNT-profile definitions, and stated assumptions. It is not the original authors' undocumented ANM/HBM implementation and does not reproduce unavailable FEM/COMSOL workflows, original Sobol sample matrices, or original Monte Carlo calculations. No experimental validation is claimed. The repository must not be described as a recovery of the original author-side code or as a complete reproduction of every workflow discussed in earlier versions of the study.

The archived numerical records cover the explicitly identified configurations only. Auxiliary high-amplitude branch and time-domain checks are documented separately and should not be generalized into claims of global branch uniqueness, universal stability, or asymptotic convergence.

## Reproducibility

Reference environment recorded in the archive:

- Python 3.13.5
- NumPy 2.3.5
- SciPy 1.17.0
- Matplotlib is required only for figure regeneration (see `code/requirements-plot.txt`).

Install core dependencies from the repository root:

```bash
python -m pip install -r code/requirements.txt
```

Run the test suite from the repository root. The `code` directory must be on `PYTHONPATH`. Limiting BLAS threads avoids excessive overhead on some systems.

**Linux/macOS:**

```bash
PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

**Windows PowerShell:**

```powershell
$env:PYTHONPATH = (Resolve-Path .\code).Path
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m unittest discover -s tests -v
```

The archived reference-environment test log records 30/30 tests passing. On 1 December 2026, the full 30-test suite was rerun during the release review using Python 3.13.5, NumPy 2.3.5, and SciPy 1.17.0 with the single-thread BLAS settings above; all 30 tests passed. The release-review console log is archived at `code/results/test_suite_release_review_20261201.log`.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). Please cite the published journal article when using the implementation or archived results.

## License

The repository's MIT License applies to the software and repository files covered by that license. It does not change the license or copyright terms of the published journal article; consult the publisher's article page for the article terms.

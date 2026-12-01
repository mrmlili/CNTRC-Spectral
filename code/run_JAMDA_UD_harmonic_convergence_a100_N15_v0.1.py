"""Targeted harmonic-truncation convergence audit for the UD C-C backbone.

Configuration: UD, C-C, V*=0.10, eta_E=0.80, a=w0/h=1.00,
N_Ritz=15, Q=220.  The solver follows the same primary-branch strategy as
v0.6: amplitude continuation at H=9, then coefficient-padded harmonic
continuation.  Every harmonic level is written to a NEW CSV immediately.

This script does not modify any v0.1-v0.6 source, input, or result file.
Run from the extracted JAMDA_reference_implementation_v0.6 directory.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from fundamental_branch import midspan_harmonic_fraction
from hbm import hbm_amplitude_continuation, solve_hbm_amplitude
from jamda_reference import Beam, assemble_ritz_matrices, linear_eigenpairs, section_properties_analytic

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "backbone_harmonic_convergence_CC_UD_V010_a100_N15_v0.1.csv"

BC = "CC"
PROFILE = "UD"
VAVG = 0.10
ETA = 0.80
AMPLITUDE = 1.00
N_RITZ = 15
Q = 220
START_AMPLITUDE = 0.05
AMPLITUDE_STEPS = 12
BASE_HARMONICS = 9
HARMONIC_CUTOFFS = tuple(range(11, 40, 2))  # 11, 13, ..., 39
TOL = 2.0e-8
MIN_A1 = 0.50
MAX_EVALUATIONS = 20000

FIELDS = [
    "boundary", "profile", "Vavg", "eta_E", "w0_over_h", "N_Ritz",
    "quadrature_order", "H_max_odd", "frequency_Hz", "linear_frequency_Hz",
    "frequency_over_linear", "relative_change_vs_previous_H",
    "relative_change_vs_H9", "projected_residual_rel",
    "omitted_harmonics_residual_rel", "sine_symmetry_residual_rel",
    "amplitude_constraint_residual_rel", "full_hbm_residual_rel",
    "first_harmonic_fraction", "solver_reported_success",
    "full_hbm_residual_pass", "strict_solution_pass", "elapsed_seconds",
]


def write_rows(rows: list[dict[str, object]]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUTPUT)


def make_row(result, a1_fraction: float, elapsed: float,
             previous_frequency: float | None, h9_frequency: float) -> dict[str, object]:
    rel_prev = "" if previous_frequency is None else abs(
        result.frequency_Hz - previous_frequency
    ) / previous_frequency
    rel_h9 = abs(result.frequency_Hz - h9_frequency) / h9_frequency
    return {
        "boundary": BC,
        "profile": PROFILE,
        "Vavg": f"{VAVG:.2f}",
        "eta_E": f"{ETA:.2f}",
        "w0_over_h": f"{AMPLITUDE:.2f}",
        "N_Ritz": N_RITZ,
        "quadrature_order": Q,
        "H_max_odd": result.harmonics,
        "frequency_Hz": f"{result.frequency_Hz:.12f}",
        "linear_frequency_Hz": f"{result.linear_frequency_Hz:.12f}",
        "frequency_over_linear": f"{result.frequency_ratio_to_linear:.12f}",
        "relative_change_vs_previous_H": "" if rel_prev == "" else f"{rel_prev:.12e}",
        "relative_change_vs_H9": f"{rel_h9:.12e}",
        "projected_residual_rel": f"{result.nonlinear_residual_rel:.12e}",
        "omitted_harmonics_residual_rel": f"{result.omitted_harmonics_residual_rel:.12e}",
        "sine_symmetry_residual_rel": f"{result.sine_residual_rel:.12e}",
        "amplitude_constraint_residual_rel": f"{result.amplitude_constraint_residual_rel:.12e}",
        "full_hbm_residual_rel": f"{result.full_hbm_residual_rel:.12e}",
        "first_harmonic_fraction": f"{a1_fraction:.12f}",
        "solver_reported_success": str(bool(result.solver_reported_success)),
        "full_hbm_residual_pass": str(bool(result.full_hbm_residual_pass)),
        "strict_solution_pass": str(bool(result.strict_solution_pass)),
        "elapsed_seconds": f"{elapsed:.6f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="overwrite only this script's own output CSV")
    args = parser.parse_args()
    if OUTPUT.exists() and not args.force:
        raise FileExistsError(
            f"Output already exists: {OUTPUT}. Preserve/archive it before using --force."
        )

    beam = Beam()
    section = section_properties_analytic(beam, VAVG, PROFILE)
    mats = assemble_ritz_matrices(
        beam, section, N=N_RITZ, boundary=BC,
        quadrature_order=Q, ss_index_start=0,
    )
    omega, _ = linear_eigenpairs(mats, n_modes=1)
    f_linear = float(omega[0] / (2.0 * math.pi))

    print("Independent HBM harmonic-truncation audit", flush=True)
    print(f"Config: {BC}/{PROFILE}, V*={VAVG:.2f}, eta_E={ETA:.2f}, "
          f"a={AMPLITUDE:.2f}, N_Ritz={N_RITZ}, Q={Q}", flush=True)
    print(f"Amplitude continuation: {START_AMPLITUDE:.2f} -> {AMPLITUDE:.2f}, "
          f"steps={AMPLITUDE_STEPS}, base H={BASE_HARMONICS}", flush=True)
    print(f"Harmonic continuation cutoffs: {HARMONIC_CUTOFFS[0]}..{HARMONIC_CUTOFFS[-1]}, "
          f"tol={TOL:.1e}", flush=True)
    print(f"Output (new file): {OUTPUT}", flush=True)

    rows: list[dict[str, object]] = []
    t0 = time.perf_counter()
    amplitude_track = hbm_amplitude_continuation(
        beam, section, mats,
        np.linspace(START_AMPLITUDE, AMPLITUDE, AMPLITUDE_STEPS),
        harmonics=BASE_HARMONICS,
        residual_tolerance=TOL,
        full_residual_tolerance=TOL,
        amplitude_tolerance=TOL,
        symmetry_tolerance=TOL,
        max_evaluations=MAX_EVALUATIONS,
    )
    previous_result = amplitude_track[-1]
    h9_frequency = float(previous_result.frequency_Hz)
    _, a1_fraction = midspan_harmonic_fraction(previous_result, mats)
    row = make_row(previous_result, a1_fraction,
                   time.perf_counter() - t0, None, h9_frequency)
    rows.append(row)
    write_rows(rows)
    print(f"H=9: f={previous_result.frequency_Hz:.12f} Hz; "
          f"full_res={previous_result.full_hbm_residual_rel:.3e}; "
          f"A1={a1_fraction:.9f}; strict={previous_result.strict_solution_pass}",
          flush=True)

    previous_coefficients = previous_result.coefficients_m.copy()
    n_dof = mats.M.shape[0]

    for H in HARMONIC_CUTOFFS:
        started = time.perf_counter()
        n_retained = (H + 1) // 2
        initial = np.zeros((n_retained, n_dof), dtype=float)
        initial[:previous_coefficients.shape[0], :] = previous_coefficients
        result = solve_hbm_amplitude(
            beam, section, mats, AMPLITUDE,
            harmonics=H,
            initial_coefficients_m=initial,
            residual_tolerance=TOL,
            full_residual_tolerance=TOL,
            amplitude_tolerance=TOL,
            symmetry_tolerance=TOL,
            max_evaluations=MAX_EVALUATIONS,
        )
        elapsed = time.perf_counter() - started
        _, a1_fraction = midspan_harmonic_fraction(result, mats)
        row = make_row(result, a1_fraction, elapsed,
                       float(previous_result.frequency_Hz), h9_frequency)
        rows.append(row)
        write_rows(rows)  # preserve each completed H level immediately

        rel = abs(result.frequency_Hz - previous_result.frequency_Hz) / previous_result.frequency_Hz
        print(f"H={H:2d}: f={result.frequency_Hz:.12f} Hz; "
              f"delta_prev={rel:.3e}; omitted={result.omitted_harmonics_residual_rel:.3e}; "
              f"full_res={result.full_hbm_residual_rel:.3e}; A1={a1_fraction:.9f}; "
              f"strict={result.strict_solution_pass}; {elapsed:.2f}s", flush=True)

        previous_result = result
        previous_coefficients = result.coefficients_m.copy()

    print(f"Completed {len(rows)} harmonic levels; CSV: {OUTPUT}", flush=True)
    print("This is a single UD/C-C/material/amplitude audit; it does not establish "
          "harmonic convergence for FG profiles, other BCs, or other amplitudes.", flush=True)


if __name__ == "__main__":
    main()

"""Ritz-order convergence audit for the JAMDA FG-O C-C backbone.

Independent reconstruction only; NOT the authors' undocumented ANM/HBM.

Fixed configuration:
  profile=FG-O, BC=CC, V*=0.10, eta_E=0.80, a=w0/h=0.30,
  quadrature_order=220, amplitude continuation 0.05 -> 0.30 (12 steps),
  HBM harmonic continuation H=9,11,...,19, all solver tolerances 2e-8.

The only changed discretization dimension is N_Ritz in {12,15}.
Section properties, branch gates, amplitude schedule, H schedule and solver
settings are held fixed. A fresh CSV is written incrementally; old evidence is
never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from fundamental_branch import midspan_harmonic_fraction
from hbm import solve_hbm_amplitude
from jamda_reference import (
    Beam,
    Material,
    assemble_ritz_matrices,
    linear_eigenpairs,
    section_properties_analytic,
    section_properties_quadrature,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "ritz_convergence_FGO_CC_V010_a030_N12_N15_v0.1.csv"

BC = "CC"
PROFILE = "FG-O"
VAVG = 0.10
ETA_E = 0.80
AMPLITUDE = 0.30
START_AMPLITUDE = 0.05
AMPLITUDE_STEPS = 12
RITZ_ORDERS = (12, 15)
Q = 220
SECTION_QUADRATURE_HALF_ORDER = 100
BASE_HARMONICS = 9
HARMONIC_CUTOFFS = tuple(range(11, 20, 2))  # 11, 13, ..., 19
TOL = 2.0e-8
MIN_A1_FRACTION = 0.50
MAX_EVALUATIONS = 20000
SECTION_REL_TOL = 5.0e-12

FIELDS = [
    "record_type", "boundary", "profile", "Vavg", "eta_E", "w0_over_h",
    "N_Ritz", "quadrature_order_xi", "section_quadrature_order_per_half",
    "continuation_step", "continuation_amplitude", "H_max_odd",
    "frequency_Hz", "linear_frequency_Hz", "frequency_over_linear",
    "relative_change_vs_previous_H", "relative_change_vs_H9",
    "EA_N", "EI_Nm2", "rhoA_kg_m",
    "section_quad_rel_EA", "section_quad_rel_EI", "section_quad_rel_rhoA",
    "projected_residual_rel", "omitted_harmonics_residual_rel",
    "sine_symmetry_residual_rel", "amplitude_constraint_residual_rel",
    "full_hbm_residual_rel", "first_harmonic_fraction",
    "solver_reported_success", "full_hbm_residual_pass", "strict_solution_pass",
    "solver_method", "optimizer_nfev", "elapsed_seconds",
]


def write_rows(rows: list[dict[str, object]]) -> None:
    """Atomically rewrite this new audit CSV after every completed solve."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUTPUT)


def relative_error(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), np.finfo(float).tiny)


def make_row(
    record_type: str,
    N: int,
    section,
    section_errors: tuple[float, float, float],
    result,
    a1_fraction: float,
    elapsed: float,
    *,
    continuation_step: int | str = "",
    continuation_amplitude: float | str = "",
    previous_frequency: float | None = None,
    h9_frequency: float | None = None,
) -> dict[str, object]:
    rel_prev = "" if previous_frequency is None else (
        f"{abs(result.frequency_Hz - previous_frequency) / previous_frequency:.12e}"
    )
    rel_h9 = "" if h9_frequency is None else (
        f"{abs(result.frequency_Hz - h9_frequency) / h9_frequency:.12e}"
    )
    return {
        "record_type": record_type,
        "boundary": BC,
        "profile": PROFILE,
        "Vavg": f"{VAVG:.2f}",
        "eta_E": f"{ETA_E:.2f}",
        "w0_over_h": f"{AMPLITUDE:.2f}",
        "N_Ritz": N,
        "quadrature_order_xi": Q,
        "section_quadrature_order_per_half": SECTION_QUADRATURE_HALF_ORDER,
        "continuation_step": continuation_step,
        "continuation_amplitude": (
            "" if continuation_amplitude == "" else f"{float(continuation_amplitude):.8f}"
        ),
        "H_max_odd": result.harmonics,
        "frequency_Hz": f"{result.frequency_Hz:.12f}",
        "linear_frequency_Hz": f"{result.linear_frequency_Hz:.12f}",
        "frequency_over_linear": f"{result.frequency_ratio_to_linear:.12f}",
        "relative_change_vs_previous_H": rel_prev,
        "relative_change_vs_H9": rel_h9,
        "EA_N": f"{section.EA_N:.12e}",
        "EI_Nm2": f"{section.EI_Nm2:.12e}",
        "rhoA_kg_m": f"{section.rhoA_kg_m:.12e}",
        "section_quad_rel_EA": f"{section_errors[0]:.12e}",
        "section_quad_rel_EI": f"{section_errors[1]:.12e}",
        "section_quad_rel_rhoA": f"{section_errors[2]:.12e}",
        "projected_residual_rel": f"{result.nonlinear_residual_rel:.12e}",
        "omitted_harmonics_residual_rel": f"{result.omitted_harmonics_residual_rel:.12e}",
        "sine_symmetry_residual_rel": f"{result.sine_residual_rel:.12e}",
        "amplitude_constraint_residual_rel": f"{result.amplitude_constraint_residual_rel:.12e}",
        "full_hbm_residual_rel": f"{result.full_hbm_residual_rel:.12e}",
        "first_harmonic_fraction": f"{a1_fraction:.12f}",
        "solver_reported_success": str(bool(result.solver_reported_success)),
        "full_hbm_residual_pass": str(bool(result.full_hbm_residual_pass)),
        "strict_solution_pass": str(bool(result.strict_solution_pass)),
        "solver_method": result.solver_method,
        "optimizer_nfev": result.optimizer_nfev,
        "elapsed_seconds": f"{elapsed:.6f}",
    }


def validate_section(beam: Beam):
    analytic = section_properties_analytic(beam, VAVG, PROFILE)
    quadrature = section_properties_quadrature(
        beam, VAVG, PROFILE, order_per_half=SECTION_QUADRATURE_HALF_ORDER
    )
    errs = (
        relative_error(analytic.EA_N, quadrature.EA_N),
        relative_error(analytic.EI_Nm2, quadrature.EI_Nm2),
        relative_error(analytic.rhoA_kg_m, quadrature.rhoA_kg_m),
    )
    if max(errs) > SECTION_REL_TOL:
        raise RuntimeError(
            f"{PROFILE}: analytic/quadrature section mismatch {errs}; "
            f"limit={SECTION_REL_TOL:.1e}"
        )
    return analytic, errs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()  # No overwrite/force option is intentionally provided.
    if OUTPUT.exists() or OUTPUT.with_suffix(OUTPUT.suffix + ".tmp").exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}. Archive it before creating a new run; "
            "this script will not overwrite prior evidence."
        )

    beam = Beam(material=Material(eta_E=ETA_E))
    section, section_errors = validate_section(beam)
    rows: list[dict[str, object]] = []
    summaries: dict[int, dict[str, float | bool]] = {}

    print("Independent FG-O Ritz-order convergence audit", flush=True)
    print(f"Config: {BC}/{PROFILE}, V*={VAVG:.2f}, eta_E={ETA_E:.2f}, a={AMPLITUDE:.2f}", flush=True)
    print(f"Ritz orders: {RITZ_ORDERS}; Q={Q}; section quadrature half-order={SECTION_QUADRATURE_HALF_ORDER}", flush=True)
    print(f"Amplitude continuation: {START_AMPLITUDE:.2f}->{AMPLITUDE:.2f}, steps={AMPLITUDE_STEPS}, base H={BASE_HARMONICS}", flush=True)
    print(f"Harmonic cutoffs: {BASE_HARMONICS}, {HARMONIC_CUTOFFS[0]}..{HARMONIC_CUTOFFS[-1]}, tol={TOL:.1e}", flush=True)
    print(f"Shared section: EA={section.EA_N:.12e} N; EI={section.EI_Nm2:.12e} N m^2; rhoA={section.rhoA_kg_m:.12e} kg/m", flush=True)
    print(f"Section quadrature rel.err={max(section_errors):.3e}", flush=True)
    print(f"New output: {OUTPUT}", flush=True)

    for N in RITZ_ORDERS:
        mats = assemble_ritz_matrices(
            beam, section, N=N, boundary=BC,
            quadrature_order=Q, ss_index_start=0,
        )
        omega, _ = linear_eigenpairs(mats, n_modes=1)
        f_linear = float(omega[0] / (2.0 * math.pi))
        print(f"\n[N_Ritz={N}] f_linear={f_linear:.12f} Hz", flush=True)

        amplitudes = np.linspace(START_AMPLITUDE, AMPLITUDE, AMPLITUDE_STEPS)
        seed = None
        last_result = None
        for step, amp in enumerate(amplitudes, start=1):
            started = time.perf_counter()
            result = solve_hbm_amplitude(
                beam, section, mats, float(amp),
                harmonics=BASE_HARMONICS,
                initial_coefficients_m=seed,
                residual_tolerance=TOL,
                full_residual_tolerance=TOL,
                amplitude_tolerance=TOL,
                symmetry_tolerance=TOL,
                max_evaluations=MAX_EVALUATIONS,
            )
            elapsed = time.perf_counter() - started
            _, a1_fraction = midspan_harmonic_fraction(result, mats)
            rows.append(make_row(
                "amplitude_continuation", N, section, section_errors,
                result, a1_fraction, elapsed,
                continuation_step=step,
                continuation_amplitude=float(amp),
            ))
            write_rows(rows)
            print(
                f"[N={N}] amp {step:02d}/{AMPLITUDE_STEPS}: a={amp:.5f}; "
                f"f={result.frequency_Hz:.12f} Hz; full_res={result.full_hbm_residual_rel:.3e}; "
                f"A1={a1_fraction:.9f}; strict={result.strict_solution_pass}; {elapsed:.2f}s",
                flush=True,
            )
            if not result.strict_solution_pass or a1_fraction < MIN_A1_FRACTION:
                raise RuntimeError(
                    f"N={N}: amplitude continuation failed strict/primary-branch gate "
                    f"at step {step}; partial CSV preserved."
                )
            seed = result.coefficients_m.copy()
            last_result = result

        assert last_result is not None
        previous_result = last_result
        previous_coefficients = last_result.coefficients_m.copy()
        h9_frequency = float(last_result.frequency_Hz)
        _, a1_fraction = midspan_harmonic_fraction(last_result, mats)
        rows.append(make_row(
            "harmonic_level", N, section, section_errors,
            last_result, a1_fraction, 0.0,
            continuation_step=AMPLITUDE_STEPS,
            continuation_amplitude=AMPLITUDE,
            h9_frequency=h9_frequency,
        ))
        write_rows(rows)
        print(
            f"[N={N}] H={BASE_HARMONICS}: f={last_result.frequency_Hz:.12f} Hz; "
            f"full_res={last_result.full_hbm_residual_rel:.3e}; "
            f"A1={a1_fraction:.9f}; strict={last_result.strict_solution_pass}",
            flush=True,
        )

        for H in HARMONIC_CUTOFFS:
            started = time.perf_counter()
            n_retained = (H + 1) // 2
            initial = np.zeros((n_retained, mats.M.shape[0]), dtype=float)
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
            rows.append(make_row(
                "harmonic_level", N, section, section_errors,
                result, a1_fraction, elapsed,
                continuation_step=AMPLITUDE_STEPS,
                continuation_amplitude=AMPLITUDE,
                previous_frequency=float(previous_result.frequency_Hz),
                h9_frequency=h9_frequency,
            ))
            write_rows(rows)
            rel = abs(result.frequency_Hz - previous_result.frequency_Hz) / max(
                abs(previous_result.frequency_Hz), np.finfo(float).tiny
            )
            print(
                f"[N={N}] H={H:2d}: f={result.frequency_Hz:.12f} Hz; "
                f"delta_prev={rel:.3e}; omitted={result.omitted_harmonics_residual_rel:.3e}; "
                f"full_res={result.full_hbm_residual_rel:.3e}; A1={a1_fraction:.9f}; "
                f"strict={result.strict_solution_pass}; {elapsed:.2f}s",
                flush=True,
            )
            if not result.strict_solution_pass or a1_fraction < MIN_A1_FRACTION:
                raise RuntimeError(
                    f"N={N}: harmonic continuation failed strict/primary-branch gate "
                    f"at H={H}; partial CSV preserved."
                )
            previous_result = result
            previous_coefficients = result.coefficients_m.copy()

        summaries[N] = {
            "frequency_Hz": float(previous_result.frequency_Hz),
            "linear_frequency_Hz": float(previous_result.linear_frequency_Hz),
            "frequency_over_linear": float(previous_result.frequency_ratio_to_linear),
            "full_hbm_residual_rel": float(previous_result.full_hbm_residual_rel),
            "omitted_harmonics_residual_rel": float(previous_result.omitted_harmonics_residual_rel),
            "first_harmonic_fraction": float(a1_fraction),
            "strict": bool(previous_result.strict_solution_pass),
        }

    f12 = float(summaries[12]["frequency_Hz"])
    f15 = float(summaries[15]["frequency_Hz"])
    relative_difference = abs(f15 - f12) / abs(f15)
    ratio12 = float(summaries[12]["frequency_over_linear"])
    ratio15 = float(summaries[15]["frequency_over_linear"])
    print("\nRitz-order comparison at H=19:", flush=True)
    print(f"N=12: f={f12:.12f} Hz; f/f_linear={ratio12:.12f}; strict={summaries[12]['strict']}", flush=True)
    print(f"N=15: f={f15:.12f} Hz; f/f_linear={ratio15:.12f}; strict={summaries[15]['strict']}", flush=True)
    print(f"Relative frequency difference |f15-f12|/f15 = {relative_difference:.12e}", flush=True)
    print(f"Linear frequencies: N12={summaries[12]['linear_frequency_Hz']:.12f} Hz; N15={summaries[15]['linear_frequency_Hz']:.12f} Hz", flush=True)
    print(f"Completed {len(rows)} rows; CSV: {OUTPUT}", flush=True)
    print("This Ritz-order comparison applies only to FG-O, CC, V*=0.10, eta_E=0.80, a=0.30, Q=220.", flush=True)


if __name__ == "__main__":
    main()

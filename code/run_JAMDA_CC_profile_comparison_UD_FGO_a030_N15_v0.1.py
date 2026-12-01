"""Controlled UD-versus-FG-O backbone comparison for JAMDA-2610-1052.

Independent reconstruction only; this is NOT the authors' undocumented ANM/HBM.

Both profiles are solved in one run with identical numerical settings:
  BC=CC, V*=0.10, eta_E=0.80, a=w0/h=0.30,
  N_Ritz=15, Q=220, amplitude continuation 0.05 -> 0.30 (12 steps),
  HBM harmonic continuation H=9,11,...,19, all tolerances 2e-8.

The script verifies analytic section properties against split Gauss-Legendre
thickness integration and writes a new CSV incrementally. Existing outputs are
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
OUTPUT = RESULTS / "backbone_profile_comparison_CC_UD_FGO_V010_a030_N15_v0.1.csv"

BC = "CC"
PROFILES = ("UD", "FG-O")
VAVG = 0.10
ETA_E = 0.80
AMPLITUDE = 0.30
START_AMPLITUDE = 0.05
AMPLITUDE_STEPS = 12
N_RITZ = 15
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
    """Atomically rewrite only this new audit CSV after each completed solve."""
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
    profile: str,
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
        "profile": profile,
        "Vavg": f"{VAVG:.2f}",
        "eta_E": f"{ETA_E:.2f}",
        "w0_over_h": f"{AMPLITUDE:.2f}",
        "N_Ritz": N_RITZ,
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


def validate_section(beam: Beam, profile: str):
    analytic = section_properties_analytic(beam, VAVG, profile)
    quadrature = section_properties_quadrature(
        beam, VAVG, profile, order_per_half=SECTION_QUADRATURE_HALF_ORDER
    )
    errs = (
        relative_error(analytic.EA_N, quadrature.EA_N),
        relative_error(analytic.EI_Nm2, quadrature.EI_Nm2),
        relative_error(analytic.rhoA_kg_m, quadrature.rhoA_kg_m),
    )
    if max(errs) > SECTION_REL_TOL:
        raise RuntimeError(
            f"{profile}: analytic/quadrature section mismatch {errs}; "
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
    rows: list[dict[str, object]] = []
    summaries: dict[str, dict[str, float | bool]] = {}

    print("Independent controlled backbone profile comparison", flush=True)
    print(f"Profiles: {', '.join(PROFILES)}; BC={BC}; V*={VAVG:.2f}; eta_E={ETA_E:.2f}", flush=True)
    print(f"Target amplitude: a={AMPLITUDE:.2f}; N_Ritz={N_RITZ}; Q={Q}", flush=True)
    print(f"Amplitude continuation: {START_AMPLITUDE:.2f}->{AMPLITUDE:.2f}, steps={AMPLITUDE_STEPS}, H={BASE_HARMONICS}", flush=True)
    print(f"Harmonic cutoffs: {BASE_HARMONICS}, {HARMONIC_CUTOFFS[0]}..{HARMONIC_CUTOFFS[-1]}, tol={TOL:.1e}", flush=True)
    print(f"New output: {OUTPUT}", flush=True)

    for profile in PROFILES:
        section, section_errors = validate_section(beam, profile)
        mats = assemble_ritz_matrices(
            beam, section, N=N_RITZ, boundary=BC,
            quadrature_order=Q, ss_index_start=0,
        )
        omega, _ = linear_eigenpairs(mats, n_modes=1)
        f_linear = float(omega[0] / (2.0 * math.pi))

        print(
            f"\n[{profile}] EA={section.EA_N:.9e} N; EI={section.EI_Nm2:.9e} N m^2; "
            f"rhoA={section.rhoA_kg_m:.9e} kg/m; f_linear={f_linear:.12f} Hz; "
            f"section quad rel.err={max(section_errors):.3e}",
            flush=True,
        )

        # Explicit amplitude continuation, equivalent to hbm_amplitude_continuation,
        # but each completed step is persisted immediately in the audit CSV.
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
            row = make_row(
                "amplitude_continuation", profile, section, section_errors,
                result, a1_fraction, elapsed,
                continuation_step=step,
                continuation_amplitude=float(amp),
            )
            rows.append(row)
            write_rows(rows)
            print(
                f"[{profile}] amp step {step:02d}/{AMPLITUDE_STEPS}: a={amp:.5f}; "
                f"f={result.frequency_Hz:.12f} Hz; full_res={result.full_hbm_residual_rel:.3e}; "
                f"A1={a1_fraction:.9f}; strict={result.strict_solution_pass}; {elapsed:.2f}s",
                flush=True,
            )
            if not result.strict_solution_pass or a1_fraction < MIN_A1_FRACTION:
                raise RuntimeError(
                    f"{profile}: amplitude continuation failed strict/primary-branch gate "
                    f"at step {step}; partial CSV has been preserved."
                )
            seed = result.coefficients_m.copy()
            last_result = result

        assert last_result is not None
        h9_result = last_result
        h9_frequency = float(h9_result.frequency_Hz)
        _, a1_h9 = midspan_harmonic_fraction(h9_result, mats)
        row = make_row(
            "harmonic_level", profile, section, section_errors,
            h9_result, a1_h9, 0.0,
            continuation_step=AMPLITUDE_STEPS,
            continuation_amplitude=AMPLITUDE,
            h9_frequency=h9_frequency,
        )
        rows.append(row)
        write_rows(rows)
        print(
            f"[{profile}] H={BASE_HARMONICS}: f={h9_result.frequency_Hz:.12f} Hz; "
            f"full_res={h9_result.full_hbm_residual_rel:.3e}; A1={a1_h9:.9f}; strict=True",
            flush=True,
        )

        previous_result = h9_result
        previous_coefficients = h9_result.coefficients_m.copy()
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
            row = make_row(
                "harmonic_level", profile, section, section_errors,
                result, a1_fraction, elapsed,
                continuation_step=AMPLITUDE_STEPS,
                continuation_amplitude=AMPLITUDE,
                previous_frequency=float(previous_result.frequency_Hz),
                h9_frequency=h9_frequency,
            )
            rows.append(row)
            write_rows(rows)
            rel = abs(result.frequency_Hz - previous_result.frequency_Hz) / previous_result.frequency_Hz
            print(
                f"[{profile}] H={H:2d}: f={result.frequency_Hz:.12f} Hz; "
                f"delta_prev={rel:.3e}; omitted={result.omitted_harmonics_residual_rel:.3e}; "
                f"full_res={result.full_hbm_residual_rel:.3e}; A1={a1_fraction:.9f}; "
                f"strict={result.strict_solution_pass}; {elapsed:.2f}s",
                flush=True,
            )
            if not result.strict_solution_pass or a1_fraction < MIN_A1_FRACTION:
                raise RuntimeError(
                    f"{profile}: harmonic continuation failed strict/primary-branch gate "
                    f"at H={H}; partial CSV has been preserved."
                )
            previous_result = result
            previous_coefficients = result.coefficients_m.copy()

        summaries[profile] = {
            "frequency_Hz": float(previous_result.frequency_Hz),
            "linear_frequency_Hz": float(previous_result.linear_frequency_Hz),
            "frequency_over_linear": float(previous_result.frequency_ratio_to_linear),
            "EA_N": float(section.EA_N),
            "EI_Nm2": float(section.EI_Nm2),
            "rhoA_kg_m": float(section.rhoA_kg_m),
            "strict": bool(previous_result.strict_solution_pass),
        }

    ud = summaries["UD"]
    fgo = summaries["FG-O"]
    print(f"\nPaired profile comparison at H={HARMONIC_CUTOFFS[-1]}:", flush=True)
    print(f"UD   : f={ud['frequency_Hz']:.12f} Hz; f/f_linear={ud['frequency_over_linear']:.12f}", flush=True)
    print(f"FG-O : f={fgo['frequency_Hz']:.12f} Hz; f/f_linear={fgo['frequency_over_linear']:.12f}", flush=True)
    print(f"FG-O vs UD absolute-frequency shift = {(fgo['frequency_Hz']/ud['frequency_Hz']-1.0)*100.0:.8f}%", flush=True)
    print(f"FG-O vs UD normalized-ratio shift = {(fgo['frequency_over_linear']/ud['frequency_over_linear']-1.0)*100.0:.8f}%", flush=True)
    print(f"EI(FG-O)/EI(UD)={fgo['EI_Nm2']/ud['EI_Nm2']:.12f}; EA ratio={fgo['EA_N']/ud['EA_N']:.12f}; rhoA ratio={fgo['rhoA_kg_m']/ud['rhoA_kg_m']:.12f}", flush=True)
    print(f"Completed {len(rows)} rows; CSV: {OUTPUT}", flush=True)
    print("This controlled comparison applies only to CC, V*=0.10, eta_E=0.80, a=0.30, N_Ritz=15, Q=220.", flush=True)


if __name__ == "__main__":
    main()

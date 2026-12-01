from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from fundamental_branch import midspan_harmonic_fraction, solve_primary_fundamental_branch
from hbm import solve_hbm_amplitude
from jamda_reference import Beam, assemble_ritz_matrices, section_properties_analytic
from time_domain import validate_hbm_by_time_integration

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
BEAM = Beam()
SECTION = section_properties_analytic(BEAM, 0.10, "FG-O")
TOL = 2.0e-8


def write_csv(name: str, rows: list[dict]) -> Path:
    path = OUT / name
    if not rows:
        raise ValueError(f"No rows to write for {name}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# Explicitly record the v0.5 S-S full-residual solution as a period-tripled alias.
mats_ss15 = assemble_ritz_matrices(
    BEAM, SECTION, N=15, boundary="SS", quadrature_order=220, ss_index_start=0,
)
alias = solve_hbm_amplitude(
    BEAM, SECTION, mats_ss15, amplitude_ratio=1.0, harmonics=27,
    residual_tolerance=TOL, full_residual_tolerance=TOL,
    amplitude_tolerance=TOL, symmetry_tolerance=TOL,
    max_evaluations=20000,
)
_, alias_fraction = midspan_harmonic_fraction(alias, mats_ss15)
if not alias.strict_solution_pass or alias_fraction >= 1.0e-8:
    raise RuntimeError("The expected v0.5 S-S alias diagnostic did not reproduce.")
alias_rows = [{
    "boundary": "SS",
    "N_Ritz": 15,
    "H_max_odd": 27,
    "reported_base_frequency_Hz": alias.frequency_Hz,
    "linear_frequency_Hz": alias.linear_frequency_Hz,
    "first_harmonic_fraction": alias_fraction,
    "third_harmonic_midspan_m": float(midspan_harmonic_fraction(alias, mats_ss15)[0][1]),
    "strict_residual_pass": alias.strict_solution_pass,
    "primary_branch_pass": False,
    "interpretation": "period-tripled alias; not the minimal-period fundamental frequency",
}]
write_csv("v05_ss_period_tripling_alias_audit_v0.6.csv", alias_rows)

harmonic_rows: list[dict] = []
amplitude_rows: list[dict] = []
full_order_solutions = {}

# Full N=15 harmonic-continuation audit for both boundary conditions.
for boundary in ("CC", "SS"):
    mats = assemble_ritz_matrices(
        BEAM, SECTION, N=15, boundary=boundary,
        quadrature_order=220, ss_index_start=0,
    )
    started = time.perf_counter()
    branch = solve_primary_fundamental_branch(
        BEAM, SECTION, mats, amplitude_ratio=1.0,
        start_amplitude_ratio=0.05, amplitude_steps=20,
        base_harmonics=9,
        harmonic_cutoffs=tuple(range(11, 34, 2)),
        residual_tolerance=TOL, full_residual_tolerance=TOL,
        amplitude_tolerance=TOL, symmetry_tolerance=TOL,
        minimum_first_harmonic_fraction=0.5,
        max_evaluations=20000,
    )
    elapsed = time.perf_counter() - started
    if not branch.primary_branch_pass:
        raise RuntimeError(f"Primary-branch gate failed for {boundary} at N=15.")

    for i, result in enumerate(branch.amplitude_track):
        mid, frac = midspan_harmonic_fraction(result, mats)
        amplitude_rows.append({
            "boundary": boundary,
            "profile": "FG-O",
            "Vavg": 0.10,
            "N_Ritz": 15,
            "amplitude_ratio": result.amplitude_ratio,
            "base_harmonics": 9,
            "frequency_Hz": result.frequency_Hz,
            "linear_frequency_Hz": result.linear_frequency_Hz,
            "first_harmonic_fraction": frac,
            "full_residual_rel": result.full_hbm_residual_rel,
            "strict_solution_pass": result.strict_solution_pass,
        })

    for result in branch.harmonic_track:
        _, frac = midspan_harmonic_fraction(result, mats)
        harmonic_rows.append({
            "boundary": boundary,
            "profile": "FG-O",
            "Vavg": 0.10,
            "w0_over_h": 1.0,
            "N_Ritz": 15,
            "quadrature_order": 220,
            "H_max_odd": result.harmonics,
            "frequency_Hz": result.frequency_Hz,
            "linear_frequency_Hz": result.linear_frequency_Hz,
            "first_harmonic_fraction": frac,
            "omitted_residual_rel": result.omitted_harmonics_residual_rel,
            "full_residual_rel": result.full_hbm_residual_rel,
            "strict_solution_pass": result.strict_solution_pass,
            "primary_branch_pass": bool(result.strict_solution_pass and frac >= 0.5),
        })
    full_order_solutions[boundary] = branch
    print(
        f"N=15 {boundary}: f={branch.result.frequency_Hz:.12f} Hz, "
        f"first_harmonic_fraction={branch.first_harmonic_fraction:.8f}, "
        f"full_residual={branch.result.full_hbm_residual_rel:.3e}, "
        f"elapsed={elapsed:.2f}s",
        flush=True,
    )

write_csv("primary_branch_amplitude_continuation_v0.6.csv", amplitude_rows)
write_csv("primary_branch_harmonic_convergence_v0.6.csv", harmonic_rows)

# Independent DOP853 checks on lower Ritz orders. The frequencies are compared
# against the same-N, same-branch HBM result, not against the N=15 result.
time_rows: list[dict] = []
ritz_rows: list[dict] = []
configs = (("CC", 9, 13), ("SS", 7, 33))
for boundary, n_ritz, target_h in configs:
    mats = assemble_ritz_matrices(
        BEAM, SECTION, N=n_ritz, boundary=boundary,
        quadrature_order=220, ss_index_start=0,
    )
    harmonic_cutoffs = tuple(range(11, target_h + 1, 2))
    branch = solve_primary_fundamental_branch(
        BEAM, SECTION, mats, amplitude_ratio=1.0,
        start_amplitude_ratio=0.05, amplitude_steps=20,
        base_harmonics=9, harmonic_cutoffs=harmonic_cutoffs,
        residual_tolerance=TOL, full_residual_tolerance=TOL,
        amplitude_tolerance=TOL, symmetry_tolerance=TOL,
        minimum_first_harmonic_fraction=0.5,
        max_evaluations=20000,
    )
    if not branch.primary_branch_pass:
        raise RuntimeError(f"Primary-branch gate failed for {boundary}, N={n_ritz}.")
    started = time.perf_counter()
    td = validate_hbm_by_time_integration(
        BEAM, SECTION, mats, branch.result,
        n_periods=6, rtol=2.0e-10, atol=2.0e-12,
    )
    elapsed = time.perf_counter() - started
    if td.relative_frequency_difference > 2.0e-6:
        raise RuntimeError(f"Time-domain frequency mismatch for {boundary}, N={n_ritz}.")
    if td.relative_energy_drift > 2.0e-10:
        raise RuntimeError(f"Energy drift too large for {boundary}, N={n_ritz}.")

    time_rows.append({
        "boundary": boundary,
        "profile": "FG-O",
        "Vavg": 0.10,
        "w0_over_h": 1.0,
        "N_Ritz": n_ritz,
        "H_max_odd": target_h,
        "HBM_frequency_Hz": branch.result.frequency_Hz,
        "time_domain_frequency_Hz": td.frequency_Hz,
        "relative_frequency_difference": td.relative_frequency_difference,
        "first_harmonic_fraction": branch.first_harmonic_fraction,
        "full_HBM_residual_rel": branch.result.full_hbm_residual_rel,
        "periods_detected": td.periods_detected,
        "period_mean_s": td.period_mean_s,
        "period_std_s": td.period_std_s,
        "relative_energy_drift": td.relative_energy_drift,
        "solver_nfev": td.solver_nfev,
        "elapsed_seconds": elapsed,
    })
    n15_reference = full_order_solutions[boundary].result
    rel_to_n15 = abs(branch.result.frequency_Hz - n15_reference.frequency_Hz) / n15_reference.frequency_Hz
    ritz_rows.append({
        "boundary": boundary,
        "N_Ritz": n_ritz,
        "H_max_odd": target_h,
        "frequency_Hz": branch.result.frequency_Hz,
        "N15_reference_frequency_Hz": n15_reference.frequency_Hz,
        "relative_difference_vs_N15": rel_to_n15,
        "linear_frequency_Hz": branch.result.linear_frequency_Hz,
        "full_residual_rel": branch.result.full_hbm_residual_rel,
        "first_harmonic_fraction": branch.first_harmonic_fraction,
        "strict_solution_pass": branch.result.strict_solution_pass,
    })
    print(
        f"TD {boundary} N={n_ritz} H={target_h}: "
        f"HBM={branch.result.frequency_Hz:.12f} Hz, "
        f"TD={td.frequency_Hz:.12f} Hz, "
        f"rel.diff={td.relative_frequency_difference:.3e}, "
        f"energy_drift={td.relative_energy_drift:.3e}, "
        f"nfev={td.solver_nfev}, elapsed={elapsed:.2f}s",
        flush=True,
    )

write_csv("primary_branch_time_domain_crosscheck_v0.6.csv", time_rows)
write_csv("primary_branch_low_order_frequency_v0.6.csv", ritz_rows)



print("Wrote v0.6 primary-branch validation outputs to:", OUT, flush=True)

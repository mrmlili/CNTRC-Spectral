from __future__ import annotations

import csv
from pathlib import Path

from hbm import solve_hbm_amplitude
from jamda_reference import Beam, assemble_ritz_matrices, section_properties_analytic

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

beam = Beam()
rows = []
for boundary in ("CC", "SS"):
    for profile in ("UD", "FG-O", "FG-X"):
        section = section_properties_analytic(beam, 0.10, profile)
        for N in (5, 7, 9, 12, 15):
            mats = assemble_ritz_matrices(
                beam, section, N=N, boundary=boundary,
                quadrature_order=max(120, 10 * N), ss_index_start=0,
            )
            for amplitude in (0.30, 1.00):
                result = solve_hbm_amplitude(
                    beam, section, mats, amplitude_ratio=amplitude,
                    harmonics=9, residual_tolerance=2.0e-8,
                    full_residual_tolerance=2.0e-8,
                    amplitude_tolerance=2.0e-8,
                    symmetry_tolerance=2.0e-8,
                )
                rows.append({
                    "boundary": boundary,
                    "profile": profile,
                    "Vavg": 0.10,
                    "N_Ritz": N,
                    "quadrature_order": mats.quadrature_order,
                    "H_max_odd": 9,
                    "w0_over_h": amplitude,
                    "f_Hz": result.frequency_Hz,
                    "f_linear_Hz": result.linear_frequency_Hz,
                    "projected_residual_rel": result.nonlinear_residual_rel,
                    "omitted_harmonics_residual_rel": result.omitted_harmonics_residual_rel,
                    "symmetry_residual_rel": result.sine_residual_rel,
                    "amplitude_constraint_residual_rel": result.amplitude_constraint_residual_rel,
                    "full_hbm_residual_rel": result.full_hbm_residual_rel,
                    "full_hbm_residual_pass": result.full_hbm_residual_pass,
                    "solver_reported_success": result.solver_reported_success,
                    "strict_solution_pass": result.strict_solution_pass,
                    "solver_method": result.solver_method,
                    "optimizer_message": result.optimizer_message,
                })

path = OUT / "hbm_ritz_order_full_residual_sweep_v0.4.csv"
with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} rows to: {path}")
print("Sweep: CC/SS x UD/FG-O/FG-X x N=5,7,9,12,15 x w0/h=0.3,1.0; H=9.")

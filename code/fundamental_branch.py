"""Branch-aware HBM continuation for the independent JAMDA reference model.

A small-amplitude continuation is used to stay on the primary branch connected
 to the first linear mode. Harmonic continuation is then applied at the target
amplitude. This is deliberately distinct from the manuscript's unspecified
ANM implementation; it is a transparent independent branch-tracking method.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from hbm import HBMResult, hbm_amplitude_continuation, solve_hbm_amplitude
from jamda_reference import Beam, RitzMatrices, SectionProperties


@dataclass(frozen=True)
class PrimaryBranchSolution:
    amplitude_track: tuple[HBMResult, ...]
    harmonic_track: tuple[HBMResult, ...]
    result: HBMResult
    midspan_harmonic_coefficients_m: np.ndarray
    first_harmonic_fraction: float
    primary_branch_pass: bool


def midspan_harmonic_fraction(result: HBMResult, mats: RitzMatrices) -> tuple[np.ndarray, float]:
    """Return midspan Fourier amplitudes and |A1|/sum_k |Ak|.

    The fraction is a practical branch diagnostic, not a universal theorem:
    for the primary fundamental branch in the present hardening-beam tests,
    the first harmonic should dominate. A solution with A1 approximately zero
    and A3 dominant is a period-multiplied representation and must not be
    labelled by the solver's base frequency as its minimal-period frequency.
    """
    coeff = np.asarray(result.coefficients_m, dtype=float)
    if coeff.ndim != 2 or coeff.shape[1] != len(mats.basis):
        raise ValueError("HBM coefficients do not match the Ritz basis.")
    phi_mid = np.asarray([basis_fn(0.0) for basis_fn in mats.basis], dtype=float)
    mid_coeff = coeff @ phi_mid
    denom = float(np.sum(np.abs(mid_coeff)))
    fraction = float(abs(mid_coeff[0]) / denom) if denom > 0.0 else 0.0
    return mid_coeff, fraction


def solve_primary_fundamental_branch(
    beam: Beam,
    section: SectionProperties,
    mats: RitzMatrices,
    amplitude_ratio: float,
    *,
    start_amplitude_ratio: float = 0.05,
    amplitude_steps: int = 20,
    base_harmonics: int = 9,
    harmonic_cutoffs: Sequence[int] = (11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33),
    residual_tolerance: float = 2.0e-8,
    full_residual_tolerance: float = 2.0e-8,
    amplitude_tolerance: float = 2.0e-8,
    symmetry_tolerance: float = 2.0e-8,
    minimum_first_harmonic_fraction: float = 0.5,
    max_evaluations: int = 20000,
) -> PrimaryBranchSolution:
    """Track the primary branch from low to target amplitude, then in H.

    The amplitude continuation is the branch-selection stage. The subsequent
    harmonic continuation pads the previous Fourier coefficients when a new
    odd harmonic is introduced. All solver termination and full-residual flags
    from :class:`HBMResult` remain intact.
    """
    if not (np.isfinite(start_amplitude_ratio) and start_amplitude_ratio > 0.0):
        raise ValueError("start_amplitude_ratio must be finite and positive.")
    if amplitude_ratio < start_amplitude_ratio:
        raise ValueError("amplitude_ratio must be >= start_amplitude_ratio.")
    if amplitude_steps < 2:
        raise ValueError("amplitude_steps must be >= 2.")
    if base_harmonics < 1 or base_harmonics % 2 == 0:
        raise ValueError("base_harmonics must be a positive odd integer.")
    if not (0.0 < minimum_first_harmonic_fraction <= 1.0):
        raise ValueError("minimum_first_harmonic_fraction must belong to (0,1].")

    cutoffs = tuple(int(h) for h in harmonic_cutoffs)
    if any(h <= base_harmonics or h % 2 == 0 for h in cutoffs):
        raise ValueError("Every harmonic cutoff must be odd and exceed base_harmonics.")
    if any(cutoffs[i + 1] <= cutoffs[i] for i in range(len(cutoffs) - 1)):
        raise ValueError("harmonic_cutoffs must be strictly increasing.")

    amplitudes = np.linspace(start_amplitude_ratio, amplitude_ratio, amplitude_steps)
    amplitude_track = hbm_amplitude_continuation(
        beam, section, mats, amplitudes,
        harmonics=base_harmonics,
        residual_tolerance=residual_tolerance,
        full_residual_tolerance=full_residual_tolerance,
        amplitude_tolerance=amplitude_tolerance,
        symmetry_tolerance=symmetry_tolerance,
        max_evaluations=max_evaluations,
    )

    harmonic_track: list[HBMResult] = [amplitude_track[-1]]
    previous = amplitude_track[-1].coefficients_m.copy()
    n_dof = mats.M.shape[0]
    for harmonics in cutoffs:
        n_retained = (harmonics + 1) // 2
        initial = np.zeros((n_retained, n_dof), dtype=float)
        initial[:previous.shape[0], :] = previous
        result = solve_hbm_amplitude(
            beam, section, mats, amplitude_ratio,
            harmonics=harmonics,
            initial_coefficients_m=initial,
            residual_tolerance=residual_tolerance,
            full_residual_tolerance=full_residual_tolerance,
            amplitude_tolerance=amplitude_tolerance,
            symmetry_tolerance=symmetry_tolerance,
            max_evaluations=max_evaluations,
        )
        harmonic_track.append(result)
        previous = result.coefficients_m.copy()

    final = harmonic_track[-1]
    mid_coeff, first_fraction = midspan_harmonic_fraction(final, mats)
    primary_pass = bool(
        final.strict_solution_pass
        and first_fraction >= minimum_first_harmonic_fraction
    )
    return PrimaryBranchSolution(
        amplitude_track=tuple(amplitude_track),
        harmonic_track=tuple(harmonic_track),
        result=final,
        midspan_harmonic_coefficients_m=mid_coeff,
        first_harmonic_fraction=first_fraction,
        primary_branch_pass=primary_pass,
    )

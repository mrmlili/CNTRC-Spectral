"""Independent cosine-HBM solver for the conservative JAMDA beam ROM.

This is an independently developed HBM implementation for the ODE system
    M q_ddot + K q + f_nl(q) = 0,
where f_nl is reconstructed from the manuscript PDE / weak form and verified
in v0.2. It is NOT claimed to reproduce the authors' undocumented HBM/ANM
implementation.

The phase origin is fixed at a transverse-displacement turning point. A cosine
Fourier ansatz is therefore used. The prescribed amplitude is the displacement
at xi=0 and phase theta=0 (midspan for a symmetric beam), divided by h.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import least_squares, root

from jamda_reference import Beam, RitzMatrices, SectionProperties, linear_eigenpairs


@dataclass(frozen=True)
class HBMResult:
    amplitude_ratio: float
    amplitude_midspan_m: float
    peak_midspan_abs_m: float
    omega_rad_s: float
    frequency_Hz: float
    linear_frequency_Hz: float
    frequency_ratio_to_linear: float
    harmonics: int
    n_dof: int
    n_time_nodes: int
    nonlinear_residual_rel: float
    omitted_harmonics_residual_rel: float
    sine_residual_rel: float
    amplitude_constraint_residual_rel: float
    full_hbm_residual_rel: float
    projected_system_pass: bool
    omitted_harmonics_pass: bool
    symmetry_pass: bool
    amplitude_constraint_pass: bool
    full_hbm_residual_pass: bool
    solver_reported_success: bool
    optimizer_converged: bool
    strict_solution_pass: bool
    root_success: bool
    root_status: int
    root_message: str
    root_nfev: int
    least_squares_attempted: bool
    least_squares_success: bool | None
    solver_method: str
    optimizer_status: int
    optimizer_message: str
    optimizer_nfev: int
    optimizer_optimality: float
    # Backward-compatible alias: this records only the projected equations
    # and amplitude constraint, not the omitted/symmetry residuals.
    residual_accepted: bool
    coefficients_m: np.ndarray


def _cosine_design(theta: np.ndarray, H: int) -> np.ndarray:
    k = np.arange(H + 1, dtype=float)
    return np.cos(np.outer(theta, k))


def _modal_force(Q: np.ndarray, EA_N: float, beam: Beam, C: np.ndarray) -> np.ndarray:
    """Evaluate f_nl for row-wise coordinate histories Q (n_time, n_dof)."""
    CQ = Q @ C.T
    quadratic = np.einsum("ti,ti->t", Q, CQ)
    factor = 8.0 * EA_N / beam.L_m**5
    return factor * quadratic[:, None] * CQ


def _cosine_fourier_coefficients(values: np.ndarray, theta: np.ndarray,
                                 max_harmonic: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cosine coefficients (a0, a1,...) and sine coefficients (b1,...).

    Uses uniform periodic sampling and the trapezoidal/DFT projection. The
    selected sample count must exceed twice the highest represented frequency.
    """
    nt = theta.size
    k_cos = np.arange(max_harmonic + 1, dtype=float)
    cos = np.cos(np.outer(theta, k_cos))
    a = cos.T @ values / nt
    a[1:] *= 2.0
    if max_harmonic:
        k_sin = np.arange(1, max_harmonic + 1, dtype=float)
        sin = np.sin(np.outer(theta, k_sin))
        b = 2.0 * (sin.T @ values) / nt
    else:
        b = np.empty((0, values.shape[1]), dtype=float)
    return a, b


def solve_hbm_amplitude(
    beam: Beam,
    section: SectionProperties,
    mats: RitzMatrices,
    amplitude_ratio: float,
    harmonics: int = 3,
    initial_coefficients_m: np.ndarray | None = None,
    n_time_nodes: int | None = None,
    residual_tolerance: float = 2.0e-8,
    full_residual_tolerance: float | None = None,
    amplitude_tolerance: float | None = None,
    symmetry_tolerance: float | None = None,
    max_evaluations: int = 12000,
) -> HBMResult:
    """Solve a conservative periodic orbit at prescribed midspan amplitude.

    Ansatz for the symmetric fundamental branch:
        q(theta) = sum_{k in {1,3,...,H_odd}} A_k cos(k theta), theta=omega*t.

    The cubic restoring force preserves the anti-periodic symmetry
    q(theta+pi)=-q(theta). Thus a zero mean and odd cosine harmonics are used
    to exclude nonphysical even-harmonic/mean branches from the initial branch
    tracking. Unknowns are the retained odd-harmonic coefficients plus omega.
    The projected odd-cosine residual equations are supplemented by
        phi(xi=0)^T q(theta=0) = amplitude_ratio * h.

    A first-linear-mode seed is used unless continuation coefficients are
    supplied. Harmonics above H and all sine residuals are retained as
    diagnostics, not silently discarded from the report.
    """
    beam.validate()
    if amplitude_ratio <= 0.0 or not np.isfinite(amplitude_ratio):
        raise ValueError("amplitude_ratio must be finite and positive.")
    full_tol = residual_tolerance if full_residual_tolerance is None else float(full_residual_tolerance)
    amp_tol = residual_tolerance if amplitude_tolerance is None else float(amplitude_tolerance)
    sym_tol = full_tol if symmetry_tolerance is None else float(symmetry_tolerance)
    for name, value in (("residual_tolerance", residual_tolerance),
                        ("full_residual_tolerance", full_tol),
                        ("amplitude_tolerance", amp_tol),
                        ("symmetry_tolerance", sym_tol)):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if harmonics < 1 or harmonics % 2 == 0:
        raise ValueError("harmonics must be a positive odd integer (1, 3, 5, ...).")
    if mats.M.shape != mats.K.shape or mats.M.shape[0] != mats.C.shape[0]:
        raise ValueError("Inconsistent Ritz matrix dimensions.")
    if mats.boundary not in ("CC", "SS"):
        raise ValueError("Unsupported boundary condition in Ritz matrices.")

    N = mats.M.shape[0]
    h = beam.h_m
    target_amp = amplitude_ratio * h
    omega_linear_arr, modes = linear_eigenpairs(mats, 1)
    omega_linear = float(omega_linear_arr[0])
    f_linear = omega_linear / (2.0 * np.pi)

    # Midspan evaluation of the Ritz basis.
    phi_mid = np.asarray([p(0.0) for p in mats.basis], dtype=float)
    mode = modes[:, 0].copy()
    modal_mid = float(phi_mid @ mode)
    if abs(modal_mid) < 1.0e-12:
        raise RuntimeError("First linear mode has negligible midspan displacement.")
    if modal_mid < 0.0:
        mode *= -1.0
        modal_mid *= -1.0

    if n_time_nodes is None:
        # Cubic force has frequencies up to 3H. Oversample to avoid aliasing.
        n_time_nodes = max(128, 12 * harmonics + 1)
    if n_time_nodes <= 6 * harmonics:
        raise ValueError("n_time_nodes must be > 6*harmonics to avoid cubic aliasing.")
    theta = 2.0 * np.pi * np.arange(n_time_nodes) / n_time_nodes
    harmonic_numbers = np.arange(1, harmonics + 1, 2, dtype=int)
    design = np.cos(np.outer(theta, harmonic_numbers.astype(float)))
    harmonic_numbers_float = harmonic_numbers.astype(float)
    k2 = harmonic_numbers_float * harmonic_numbers_float

    force_scale = max(float(np.linalg.norm(mats.K, 2)) * h, 1.0e-12)
    # Unknown vector is dimensionless: A_k/h and omega/omega_linear.
    n_retained = harmonic_numbers.size
    if initial_coefficients_m is None:
        A0 = np.zeros((n_retained, N), dtype=float)
        A0[0] = mode * (target_amp / modal_mid)
    else:
        A0 = np.asarray(initial_coefficients_m, dtype=float).copy()
        if A0.shape != (n_retained, N):
            raise ValueError("initial_coefficients_m must have shape (number_of_odd_harmonics,N).")
        current_amp = float(phi_mid @ np.sum(A0, axis=0))
        if abs(current_amp) < 1.0e-14:
            A0[0] = mode * (target_amp / modal_mid)
        else:
            A0 *= target_amp / current_amp
    z0 = np.concatenate((A0.ravel() / h, np.asarray([1.0])))

    M = mats.M
    K = mats.K
    C = mats.C
    EA = section.EA_N

    def unpack(z: np.ndarray) -> tuple[np.ndarray, float]:
        coeff = z[:-1].reshape(n_retained, N) * h
        omega = float(z[-1] * omega_linear)
        return coeff, omega

    def equations(z: np.ndarray) -> np.ndarray:
        coeff, omega = unpack(z)
        Q = design @ coeff
        Qdd_theta = -(design * k2[None, :]) @ coeff
        # q-row convention: q_ddot = omega^2 q_{theta theta}.
        R = (omega * omega) * (Qdd_theta @ M.T) + Q @ K.T
        R += _modal_force(Q, EA, beam, C)
        Rc, _ = _cosine_fourier_coefficients(R, theta, 3 * harmonics)
        retained_residual = Rc[harmonic_numbers].ravel()
        amp_res = (float(phi_mid @ np.sum(coeff, axis=0)) - target_amp) / h
        return np.concatenate((retained_residual / force_scale, np.asarray([amp_res])))

    root_sol = root(equations, z0, method="hybr",
                    options={"xtol": 1.0e-10, "maxfev": max_evaluations})
    root_eq = equations(root_sol.x)
    root_projected = float(np.linalg.norm(root_eq[:-1], ord=np.inf))
    root_amp = float(abs(root_eq[-1]))

    # A solver-reported failure is not silently ignored merely because the
    # residual happens to be small. Attempt a trust-region polish and retain
    # both termination records in the returned diagnostics.
    need_polish = (not bool(root_sol.success) or
                   max(root_projected, root_amp) > residual_tolerance)
    least_squares_attempted = False
    least_squares_success: bool | None = None
    solver_method = "scipy.optimize.root:hybr"
    optimizer_success = bool(root_sol.success)
    optimizer_status = int(root_sol.status)
    optimizer_message = str(root_sol.message)
    optimizer_nfev = int(getattr(root_sol, "nfev", 0))
    optimizer_optimality = float("nan")
    selected_x = np.asarray(root_sol.x, dtype=float).copy()
    selected_norm = float(np.linalg.norm(root_eq, ord=np.inf))

    if need_polish:
        least_squares_attempted = True
        polish = least_squares(
            equations, root_sol.x, method="trf", x_scale="jac",
            xtol=1.0e-13, ftol=1.0e-13, gtol=1.0e-13,
            max_nfev=max_evaluations,
        )
        least_squares_success = bool(polish.success)
        polish_eq = equations(polish.x)
        polish_norm = float(np.linalg.norm(polish_eq, ord=np.inf))
        if np.isfinite(polish_norm) and polish_norm < selected_norm:
            selected_x = np.asarray(polish.x, dtype=float).copy()
            selected_norm = polish_norm
            solver_method = "scipy.optimize.least_squares:trf"
            optimizer_success = bool(polish.success)
            optimizer_status = int(polish.status)
            optimizer_message = str(polish.message)
            optimizer_nfev = int(polish.nfev)
            optimizer_optimality = float(polish.optimality)

    coeff, omega = unpack(selected_x)
    final_eq = equations(selected_x)
    projected_rel = float(np.linalg.norm(final_eq[:-1], ord=np.inf))
    amp_rel = float(abs(final_eq[-1]))
    if (not np.isfinite(omega) or omega <= 0.0 or
            not np.all(np.isfinite(coeff)) or
            not np.isfinite(projected_rel) or not np.isfinite(amp_rel)):
        raise RuntimeError(
            "HBM produced non-finite or non-positive solution values: "
            f"projected_rel={projected_rel}, amplitude_rel={amp_rel}, "
            f"message={optimizer_message}"
        )

    # Independent post-solve residual diagnostics, including omitted harmonics.
    Q = design @ coeff
    Qdd_theta = -(design * k2[None, :]) @ coeff
    R = (omega * omega) * (Qdd_theta @ M.T) + Q @ K.T
    R += _modal_force(Q, EA, beam, C)
    max_check_harmonic = 3 * harmonics
    Rc_all, Rs_all = _cosine_fourier_coefficients(R, theta, max_check_harmonic)
    retained_mask = np.zeros(max_check_harmonic + 1, dtype=bool)
    retained_mask[harmonic_numbers] = True
    omitted_mask = np.asarray([
        (k >= 1 and k % 2 == 1 and not retained_mask[k])
        for k in range(max_check_harmonic + 1)
    ], dtype=bool)
    omitted = Rc_all[omitted_mask]
    omitted_rel = (float(np.linalg.norm(omitted, ord=np.inf) / force_scale)
                   if omitted.size else 0.0)
    # Even cosine coefficients, the DC component and sine coefficients should
    # vanish for the imposed even-in-time, anti-periodic symmetric branch.
    symmetry_mask = np.asarray([
        (k == 0 or k % 2 == 0) for k in range(max_check_harmonic + 1)
    ], dtype=bool)
    symmetry_cos = Rc_all[symmetry_mask]
    symmetry_rel = (float(max(
        np.linalg.norm(symmetry_cos, ord=np.inf) if symmetry_cos.size else 0.0,
        np.linalg.norm(Rs_all, ord=np.inf) if Rs_all.size else 0.0,
    ) / force_scale))

    mid_history = Q @ phi_mid
    peak_abs = float(np.max(np.abs(mid_history)))
    phase0_mid = float(mid_history[0])
    if abs(phase0_mid - target_amp) / h > residual_tolerance:
        raise RuntimeError("HBM phase-zero amplitude constraint failed post-solve.")

    projected_pass = bool(projected_rel <= residual_tolerance)
    omitted_pass = bool(omitted_rel <= full_tol)
    symmetry_pass = bool(symmetry_rel <= sym_tol)
    amplitude_pass = bool(amp_rel <= amp_tol)
    full_residual = float(max(projected_rel, omitted_rel, symmetry_rel, amp_rel))
    full_pass = bool(projected_pass and omitted_pass and symmetry_pass and amplitude_pass)
    legacy_projected_acceptance = bool(
        projected_rel <= residual_tolerance and amp_rel <= residual_tolerance
    )
    strict_pass = bool(full_pass and optimizer_success)

    return HBMResult(
        amplitude_ratio=float(amplitude_ratio),
        amplitude_midspan_m=phase0_mid,
        peak_midspan_abs_m=peak_abs,
        omega_rad_s=float(omega),
        frequency_Hz=float(omega / (2.0 * np.pi)),
        linear_frequency_Hz=f_linear,
        frequency_ratio_to_linear=float(omega / omega_linear),
        harmonics=int(harmonics),
        n_dof=N,
        n_time_nodes=int(n_time_nodes),
        nonlinear_residual_rel=projected_rel,
        omitted_harmonics_residual_rel=omitted_rel,
        sine_residual_rel=symmetry_rel,
        amplitude_constraint_residual_rel=amp_rel,
        full_hbm_residual_rel=full_residual,
        projected_system_pass=projected_pass,
        omitted_harmonics_pass=omitted_pass,
        symmetry_pass=symmetry_pass,
        amplitude_constraint_pass=amplitude_pass,
        full_hbm_residual_pass=full_pass,
        solver_reported_success=bool(optimizer_success),
        optimizer_converged=bool(optimizer_success),
        strict_solution_pass=strict_pass,
        root_success=bool(root_sol.success),
        root_status=int(root_sol.status),
        root_message=str(root_sol.message),
        root_nfev=int(getattr(root_sol, "nfev", 0)),
        least_squares_attempted=bool(least_squares_attempted),
        least_squares_success=least_squares_success,
        solver_method=solver_method,
        optimizer_status=optimizer_status,
        optimizer_message=optimizer_message,
        optimizer_nfev=optimizer_nfev,
        optimizer_optimality=optimizer_optimality,
        residual_accepted=legacy_projected_acceptance,
        coefficients_m=coeff,
    )


def hbm_amplitude_continuation(
    beam: Beam,
    section: SectionProperties,
    mats: RitzMatrices,
    amplitude_ratios: Iterable[float],
    harmonics: int = 3,
    **kwargs,
) -> list[HBMResult]:
    """Track the symmetric fundamental branch in increasing midspan amplitude.

    This is simple amplitude continuation, NOT the manuscript's unspecified
    Asymptotic Numerical Method (ANM) or pseudo-arclength continuation.
    """
    amps = [float(a) for a in amplitude_ratios]
    if not amps:
        return []
    if any(a <= 0.0 or not np.isfinite(a) for a in amps):
        raise ValueError("All amplitude ratios must be finite and positive.")
    if any(amps[i + 1] <= amps[i] for i in range(len(amps) - 1)):
        raise ValueError("amplitude_ratios must be strictly increasing.")
    results: list[HBMResult] = []
    seed = None
    for a in amps:
        result = solve_hbm_amplitude(
            beam, section, mats, a, harmonics=harmonics,
            initial_coefficients_m=seed, **kwargs,
        )
        results.append(result)
        seed = result.coefficients_m.copy()
    return results

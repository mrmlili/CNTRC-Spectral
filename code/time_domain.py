"""Independent time-integration check for HBM periodic-orbit frequencies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from hbm import HBMResult
from jamda_reference import Beam, RitzMatrices, SectionProperties


@dataclass(frozen=True)
class TimeDomainCheck:
    frequency_Hz: float
    hbm_frequency_Hz: float
    relative_frequency_difference: float
    periods_detected: int
    period_mean_s: float
    period_std_s: float
    relative_energy_drift: float
    solver_nfev: int


def precompute_acceleration_operators(mats: RitzMatrices) -> tuple[np.ndarray, np.ndarray]:
    """Precompute M^{-1}K and M^{-1}B once for fixed Ritz matrices."""
    M_inv_K = np.linalg.solve(mats.M, mats.K)
    M_inv_B = np.linalg.solve(mats.M, mats.B)
    return M_inv_K, M_inv_B


def acceleration_from_precomputed_operators(
    q: np.ndarray,
    beam: Beam,
    EA_N: float,
    C: np.ndarray,
    M_inv_K: np.ndarray,
    M_inv_B: np.ndarray,
) -> np.ndarray:
    """Evaluate the exact semidiscrete acceleration without refactorizing M."""
    q = np.asarray(q, dtype=float)
    quadratic = float(q @ C @ q)
    nonlinear_scale = -(4.0 * EA_N / beam.L_m**4) * quadratic
    return -(M_inv_K @ q + nonlinear_scale * (M_inv_B @ q))


def validate_hbm_by_time_integration(
    beam: Beam,
    section: SectionProperties,
    mats: RitzMatrices,
    hbm_result: HBMResult,
    n_periods: int = 8,
    rtol: float = 2.0e-10,
    atol: float = 2.0e-12,
    max_step_fraction_high_mode_period: float = 1.0 / 50.0,
) -> TimeDomainCheck:
    """Integrate the ROM from the HBM turning point and measure midspan period.

    This independent check integrates the first-order ODE with DOP853 and
    detects successive positive midspan maxima. The HBM truncated Fourier
    coefficients provide only the initial displacement; initial velocity is
    zero because the cosine ansatz is at a turning point.
    """
    beam.validate()
    if n_periods < 3:
        raise ValueError("n_periods must be >= 3.")
    if rtol <= 0.0 or atol <= 0.0:
        raise ValueError("rtol and atol must be positive.")
    N = mats.M.shape[0]
    coeff = np.asarray(hbm_result.coefficients_m, dtype=float)
    if coeff.ndim != 2 or coeff.shape[1] != N:
        raise ValueError("HBM coefficient dimensions do not match Ritz matrices.")

    q0 = np.sum(coeff, axis=0)
    v0 = np.zeros(N, dtype=float)
    y0 = np.concatenate((q0, v0))
    phi_mid = np.asarray([p(0.0) for p in mats.basis], dtype=float)
    M = mats.M
    K = mats.K
    B = mats.B
    C = mats.C
    EA = section.EA_N

    # M is constant. Factorizing/solving M at every RHS call is unnecessary
    # and dominated the high-order time-domain runs. Precompute the two linear
    # operators once; the algebra below is exactly M^{-1}[-Kq-f_nl(q)] with
    # f_nl(q)=-(4 EA/L^4)(q^T C q)Bq.
    M_inv_K, M_inv_B = precompute_acceleration_operators(mats)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        q = y[:N]
        v = y[N:]
        acc = acceleration_from_precomputed_operators(
            q, beam, EA, C, M_inv_K, M_inv_B
        )
        return np.concatenate((v, acc))

    def midspan_velocity(_t: float, y: np.ndarray) -> float:
        return float(phi_mid @ y[N:])
    midspan_velocity.direction = -1.0
    midspan_velocity.terminal = False

    # Limit the step relative to the highest retained linear modal frequency.
    from scipy.linalg import eigh
    vals = eigh(K, M, eigvals_only=True)
    omega_max = float(np.sqrt(np.max(vals)))
    max_step = max_step_fraction_high_mode_period * (2.0 * np.pi / omega_max)
    T_hbm = 1.0 / hbm_result.frequency_Hz
    t_end = n_periods * T_hbm

    sol = solve_ivp(
        rhs, (0.0, t_end), y0, method="DOP853", rtol=rtol, atol=atol,
        max_step=max_step, events=midspan_velocity,
    )
    if not sol.success:
        raise RuntimeError(f"Time integration failed: {sol.message}")
    peak_times = np.asarray(sol.t_events[0], dtype=float)
    peak_times = peak_times[peak_times > 1.0e-6 * T_hbm]
    if peak_times.size < 3:
        raise RuntimeError(f"Too few positive midspan maxima detected: {peak_times.size}")
    periods = np.diff(peak_times)
    period_mean = float(np.mean(periods))
    f_td = 1.0 / period_mean
    rel_diff = abs(f_td - hbm_result.frequency_Hz) / hbm_result.frequency_Hz

    # Energy is monitored as a numerical integration diagnostic.
    def total_energy(y: np.ndarray) -> float:
        q = y[:N]
        v = y[N:]
        linear = 0.5 * float(v @ M @ v) + 0.5 * float(q @ K @ q)
        s = float(q @ C @ q)
        nonlinear = 2.0 * EA / beam.L_m**5 * s**2
        return linear + nonlinear
    energies = np.asarray([total_energy(sol.y[:, i]) for i in range(sol.y.shape[1])])
    energy0 = max(abs(float(energies[0])), 1.0e-300)
    drift = float((np.max(energies) - np.min(energies)) / energy0)

    return TimeDomainCheck(
        frequency_Hz=f_td,
        hbm_frequency_Hz=float(hbm_result.frequency_Hz),
        relative_frequency_difference=float(rel_diff),
        periods_detected=int(periods.size),
        period_mean_s=period_mean,
        period_std_s=float(np.std(periods, ddof=1)) if periods.size > 1 else 0.0,
        relative_energy_drift=drift,
        solver_nfev=int(sol.nfev),
    )

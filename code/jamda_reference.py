"""Reference implementation for the recoverable mathematical core of JAMDA-2610-1052.

This module reconstructs only the model ingredients explicitly defined in the
provided manuscript source.  It does NOT implement the undocumented HBM/ANM,
FEM, Sobol or Monte-Carlo workflows claimed in the manuscript.

Coordinate convention:
    xi = 2*x/L - 1,  x in [0,L], xi in [-1,1].
Generalized coordinates q have units of metres.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial, legendre
from scipy.linalg import eigh

Profile = Literal["UD", "FG-O", "FG-X"]
Boundary = Literal["CC", "SS"]


@dataclass(frozen=True)
class Material:
    E_matrix_Pa: float = 3.0e9
    rho_matrix_kg_m3: float = 1200.0
    E_CNT_Pa: float = 1.0e12
    rho_CNT_kg_m3: float = 1400.0
    eta_E: float = 0.8

    def validate(self) -> None:
        vals = (self.E_matrix_Pa, self.rho_matrix_kg_m3,
                self.E_CNT_Pa, self.rho_CNT_kg_m3, self.eta_E)
        if not all(np.isfinite(v) for v in vals):
            raise ValueError("Material parameters must be finite.")
        if min(vals[:4]) <= 0.0:
            raise ValueError("Elastic moduli and densities must be positive.")
        if not (0.0 < self.eta_E <= 1.0):
            raise ValueError("eta_E must belong to (0,1].")


@dataclass(frozen=True)
class Beam:
    L_m: float = 0.200
    b_m: float = 0.0100
    h_m: float = 0.0020
    material: Material = Material()

    def validate(self) -> None:
        if not all(np.isfinite(v) and v > 0.0 for v in (self.L_m, self.b_m, self.h_m)):
            raise ValueError("Beam dimensions must be finite and positive.")
        self.material.validate()


@dataclass(frozen=True)
class SectionProperties:
    EA_N: float
    EI_Nm2: float
    rhoA_kg_m: float
    Vavg: float
    profile: str


@dataclass(frozen=True)
class RitzMatrices:
    M: np.ndarray
    K: np.ndarray
    B: np.ndarray
    C: np.ndarray
    basis: tuple[Polynomial, ...]
    quadrature_order: int
    boundary: str
    ss_index_start: int | None


def _validate_vavg(Vavg: float, profile: Profile) -> None:
    if not np.isfinite(Vavg) or Vavg < 0.0:
        raise ValueError("Vavg must be finite and non-negative.")
    # The stated FG-O and FG-X laws have maximum local fraction 2*Vavg.
    if profile in ("FG-O", "FG-X") and Vavg > 0.5:
        raise ValueError("The stated FG profile exceeds a local CNT fraction of 1 for Vavg > 0.5.")
    if profile == "UD" and Vavg > 1.0:
        raise ValueError("UD volume fraction cannot exceed 1.")


def cnt_volume_fraction(z_m: np.ndarray | float, Vavg: float, profile: Profile,
                        h_m: float) -> np.ndarray:
    """CNT volume-fraction profile exactly as printed in the manuscript."""
    if h_m <= 0.0:
        raise ValueError("h_m must be positive.")
    _validate_vavg(Vavg, profile)
    z = np.asarray(z_m, dtype=float)
    if np.any(np.abs(z) > h_m / 2.0 + 1e-12 * h_m):
        raise ValueError("z lies outside the beam thickness.")
    if profile == "UD":
        out = np.full_like(z, Vavg, dtype=float)
    elif profile == "FG-O":
        out = 2.0 * Vavg * (1.0 - 2.0 * np.abs(z) / h_m)
    elif profile == "FG-X":
        out = 4.0 * Vavg * np.abs(z) / h_m
    else:
        raise ValueError(f"Unknown CNT profile: {profile}")
    return out


def section_properties_analytic(beam: Beam, Vavg: float, profile: Profile) -> SectionProperties:
    """Closed-form EA, EI and rho*A for the three printed CNT profiles.

    For the profiles in the manuscript:
      integral V_CNT dz = Vavg*h,
      integral V_CNT*z^2 dz = Vavg*h^3 times {1/12, 1/24, 1/8}.
    """
    beam.validate()
    _validate_vavg(Vavg, profile)
    m = beam.material
    L, b, h = beam.L_m, beam.b_m, beam.h_m
    del L  # L is not needed for cross-sectional properties.
    dE = m.eta_E * m.E_CNT_Pa - m.E_matrix_Pa
    drho = m.rho_CNT_kg_m3 - m.rho_matrix_kg_m3

    if profile == "UD":
        weighted_second_moment = 1.0 / 12.0
    elif profile == "FG-O":
        weighted_second_moment = 1.0 / 24.0
    elif profile == "FG-X":
        weighted_second_moment = 1.0 / 8.0
    else:
        raise ValueError(f"Unknown CNT profile: {profile}")

    EA = b * h * (m.E_matrix_Pa + dE * Vavg)
    EI = b * h**3 * (m.E_matrix_Pa / 12.0 + dE * Vavg * weighted_second_moment)
    rhoA = b * h * (m.rho_matrix_kg_m3 + drho * Vavg)
    return SectionProperties(EA, EI, rhoA, Vavg, profile)


def section_properties_quadrature(beam: Beam, Vavg: float, profile: Profile,
                                  order_per_half: int = 64) -> SectionProperties:
    """Independent Gauss-Legendre thickness integration (split at z=0)."""
    beam.validate()
    _validate_vavg(Vavg, profile)
    if order_per_half < 2:
        raise ValueError("order_per_half must be >= 2.")
    xi, wi = legendre.leggauss(order_per_half)
    h, b = beam.h_m, beam.b_m
    z_half = (h / 4.0) * (xi + 1.0)  # [0,h/2]
    w_half = (h / 4.0) * wi
    z = np.concatenate((-z_half[::-1], z_half))
    wz = np.concatenate((w_half[::-1], w_half))
    Vz = cnt_volume_fraction(z, Vavg, profile, h)
    m = beam.material
    Eeff = m.E_matrix_Pa + (m.eta_E * m.E_CNT_Pa - m.E_matrix_Pa) * Vz
    rhoeff = m.rho_matrix_kg_m3 + (m.rho_CNT_kg_m3 - m.rho_matrix_kg_m3) * Vz
    EA = b * np.sum(wz * Eeff)
    EI = b * np.sum(wz * Eeff * z**2)
    rhoA = b * np.sum(wz * rhoeff)
    return SectionProperties(float(EA), float(EI), float(rhoA), Vavg, profile)


def admissible_basis(N: int, boundary: Boundary,
                     ss_index_start: int = 0) -> tuple[Polynomial, ...]:
    """Return boundary-adapted polynomial basis on xi in [-1,1].

    CC: (1-xi^2)^2 T_k, k=0,...,N-1 (this is the manuscript's j-1 indexing).
    SS: (1-xi^2) T_k.  ss_index_start=0 is the complete low-degree sequence;
        ss_index_start=1 reproduces the manuscript's printed T_j, j=1,...,N.
    """
    if N < 1:
        raise ValueError("N must be >= 1.")
    if boundary == "CC":
        kernel = Polynomial([1.0, 0.0, -2.0, 0.0, 1.0])
        indices = range(N)
        ss_start = None
    elif boundary == "SS":
        if ss_index_start not in (0, 1):
            raise ValueError("ss_index_start must be 0 or 1.")
        kernel = Polynomial([1.0, 0.0, -1.0])
        indices = range(ss_index_start, ss_index_start + N)
        ss_start = ss_index_start
    else:
        raise ValueError(f"Unknown boundary condition: {boundary}")
    return tuple(kernel * Chebyshev.basis(k).convert(kind=Polynomial) for k in indices)


def assemble_ritz_matrices(beam: Beam, section: SectionProperties, N: int,
                            boundary: Boundary, quadrature_order: int | None = None,
                            ss_index_start: int = 0) -> RitzMatrices:
    """Assemble mass, linear stiffness, B and C using unweighted Gauss-Legendre.

    Definitions follow the manuscript, with xi-derivatives in B and C:
      M = (L/2) rhoA int phi_i phi_j dxi
      K = (8 EI/L^3) int phi_i'' phi_j'' dxi
      B_ij = int phi_i'' phi_j dxi
      C_ij = (L/2) int phi_i' phi_j' dxi
    """
    beam.validate()
    if N < 1:
        raise ValueError("N must be >= 1.")
    nq = quadrature_order if quadrature_order is not None else max(60, N + 10)
    if nq < 2:
        raise ValueError("quadrature_order must be >= 2.")
    xi, wi = legendre.leggauss(nq)
    basis = admissible_basis(N, boundary, ss_index_start)
    phi = np.asarray([p(xi) for p in basis])
    dphi = np.asarray([p.deriv(1)(xi) for p in basis])
    ddphi = np.asarray([p.deriv(2)(xi) for p in basis])

    M = (beam.L_m / 2.0) * section.rhoA_kg_m * np.einsum("k,ik,jk->ij", wi, phi, phi)
    K = (8.0 * section.EI_Nm2 / beam.L_m**3) * np.einsum("k,ik,jk->ij", wi, ddphi, ddphi)
    B = np.einsum("k,ik,jk->ij", wi, ddphi, phi)
    C = (beam.L_m / 2.0) * np.einsum("k,ik,jk->ij", wi, dphi, dphi)
    return RitzMatrices(M, K, B, C, basis, nq, boundary,
                        ss_index_start if boundary == "SS" else None)


def linear_eigenpairs(mats: RitzMatrices, n_modes: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Solve K v = omega^2 M v; return angular frequencies (rad/s) and modes."""
    if not (1 <= n_modes <= mats.M.shape[0]):
        raise ValueError("n_modes must be between 1 and the matrix dimension.")
    vals, vecs = eigh(mats.K, mats.M, subset_by_index=[0, n_modes - 1])
    if np.any(vals <= 0.0):
        raise np.linalg.LinAlgError("Non-positive Ritz eigenvalue encountered.")
    return np.sqrt(vals), vecs


def nonlinear_force(q_m: np.ndarray, beam: Beam, EA_N: float,
                    B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Nonlinear generalized force derived from the manuscript PDE and C/B.

    With q in metres and C=(L/2) int(phi_i' phi_j') dxi:
      f_nl(q) = -(4 EA/L^4) (q^T C q) B q.
    For admissible functions vanishing at xi=+-1, B = -(2/L) C, hence
      f_nl(q) = (8 EA/L^5) (q^T C q) C q,
    which is restoring and dimensionally has units of force.
    """
    q = np.asarray(q_m, dtype=float)
    if q.ndim != 1 or B.shape != (q.size, q.size) or C.shape != B.shape:
        raise ValueError("q must be a vector and B,C must be matching square matrices.")
    scalar = float(q @ C @ q)
    return -(4.0 * EA_N / beam.L_m**4) * scalar * (B @ q)


def nonlinear_potential_energy(q_m: np.ndarray, EA_N: float,
                               beam: Beam, C: np.ndarray) -> float:
    """Potential associated with the nonlinear force, assuming symmetric C."""
    q = np.asarray(q_m, dtype=float)
    s = float(q @ C @ q)
    return float(2.0 * EA_N / beam.L_m**5 * s**2)


def nonlinear_force_direct_weak_form(
    q_m: np.ndarray,
    beam: Beam,
    EA_N: float,
    basis: tuple[Polynomial, ...],
    quadrature_order: int = 120,
) -> np.ndarray:
    """Compute the nonlinear generalized force directly from the weak form.

    This path deliberately does not use the assembled B or C matrices.
    With g(xi) = sum_j q_j phi'_j(xi),

        integral_0^L (w_x)^2 dx = (2/L) integral_-1^1 g(xi)^2 dxi,
        N[w] = (EA/L^2) integral_-1^1 g(xi)^2 dxi,

    and

        f_i = N[w] integral_0^L phi_{i,x} w_x dx
            = (2 N[w]/L) integral_-1^1 phi'_i(xi) g(xi) dxi.

    All quadrature is unweighted Gauss-Legendre on [-1,1].
    q is in metres and the returned generalized force is in newtons.
    """
    beam.validate()
    q = np.asarray(q_m, dtype=float)
    if q.ndim != 1 or q.size != len(basis):
        raise ValueError("q must be a vector with one entry per basis function.")
    if not np.all(np.isfinite(q)):
        raise ValueError("q must contain only finite values.")
    if not np.isfinite(EA_N) or EA_N <= 0.0:
        raise ValueError("EA_N must be finite and positive.")
    if quadrature_order < 2:
        raise ValueError("quadrature_order must be >= 2.")

    xi, wi = legendre.leggauss(quadrature_order)
    dphi = np.asarray([p.deriv(1)(xi) for p in basis], dtype=float)
    g = np.einsum("i,ik->k", q, dphi)
    integral_g2 = float(np.dot(wi, g * g))
    integral_test_times_g = np.einsum("k,ik,k->i", wi, dphi, g)
    N_axial = (EA_N / beam.L_m**2) * integral_g2
    return (2.0 * N_axial / beam.L_m) * integral_test_times_g


def nonlinear_force_matrix_C(
    q_m: np.ndarray, beam: Beam, EA_N: float, C: np.ndarray
) -> np.ndarray:
    """Equivalent matrix force using C only: (8 EA/L^5)(q^T C q) C q."""
    q = np.asarray(q_m, dtype=float)
    if q.ndim != 1 or C.shape != (q.size, q.size):
        raise ValueError("q must be a vector and C must be a matching square matrix.")
    return (8.0 * EA_N / beam.L_m**5) * float(q @ C @ q) * (C @ q)


def nonlinear_force_manuscript_printed(
    q_m: np.ndarray, beam: Beam, EA_N: float, B: np.ndarray, C: np.ndarray
) -> np.ndarray:
    """Evaluate the coefficient as printed in manuscript Eq. (18), for audit only.

    This is not endorsed as dimensionally consistent. It is retained only to
    quantify the discrepancy against the force independently derived from the
    stated PDE and matrix definitions.
    """
    q = np.asarray(q_m, dtype=float)
    if q.ndim != 1 or B.shape != (q.size, q.size) or C.shape != B.shape:
        raise ValueError("q must be a vector and B,C must be matching square matrices.")
    return -(EA_N / (2.0 * beam.L_m)) * float(q @ C @ q) * (B @ q)


def nonlinear_potential_energy_direct(
    q_m: np.ndarray,
    beam: Beam,
    EA_N: float,
    basis: tuple[Polynomial, ...],
    quadrature_order: int = 120,
) -> float:
    """Compute stretching potential energy directly from physical-coordinate form.

        U_nl = EA/(8L) * (integral_0^L w_x^2 dx)^2.

    This independently evaluates the slope integral, without using C.
    The energy is in joules when q is in metres and EA is in newtons.
    """
    beam.validate()
    q = np.asarray(q_m, dtype=float)
    if q.ndim != 1 or q.size != len(basis):
        raise ValueError("q must be a vector with one entry per basis function.")
    if not np.all(np.isfinite(q)):
        raise ValueError("q must contain only finite values.")
    if not np.isfinite(EA_N) or EA_N <= 0.0:
        raise ValueError("EA_N must be finite and positive.")
    if quadrature_order < 2:
        raise ValueError("quadrature_order must be >= 2.")

    xi, wi = legendre.leggauss(quadrature_order)
    dphi = np.asarray([p.deriv(1)(xi) for p in basis], dtype=float)
    g = np.einsum("i,ik->k", q, dphi)
    integral_wx2 = (2.0 / beam.L_m) * float(np.dot(wi, g * g))
    return float(EA_N / (8.0 * beam.L_m) * integral_wx2**2)


def finite_difference_gradient(
    scalar_function, q_m: np.ndarray, relative_step: float = 2.0e-5
) -> np.ndarray:
    """Central finite-difference gradient for independent energy/force checks."""
    q = np.asarray(q_m, dtype=float)
    if q.ndim != 1 or not np.all(np.isfinite(q)):
        raise ValueError("q must be a finite one-dimensional vector.")
    if relative_step <= 0.0:
        raise ValueError("relative_step must be positive.")
    scale = max(float(np.linalg.norm(q)), 1.0e-8)
    grad = np.empty_like(q)
    for i in range(q.size):
        step = relative_step * max(abs(q[i]), 0.1 * scale)
        q_plus = q.copy()
        q_minus = q.copy()
        q_plus[i] += step
        q_minus[i] -= step
        grad[i] = (scalar_function(q_plus) - scalar_function(q_minus)) / (2.0 * step)
    return grad


def relative_vector_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Symmetric-scale relative 2-norm difference; returns zero for equal zeros."""
    a = np.asarray(reference, dtype=float)
    b = np.asarray(candidate, dtype=float)
    denom = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1.0e-300)
    return float(np.linalg.norm(a - b) / denom)


def euler_bernoulli_first_frequency(beam: Beam, section: SectionProperties,
                                    boundary: Boundary) -> float:
    """Analytical first frequency (Hz) for a uniform Euler-Bernoulli beam.

    The section properties are constant along x.  First roots:
      CC: lambda_1 = 4.730040744862704
      SS: lambda_1 = pi
    """
    roots = {"CC": 4.730040744862704, "SS": np.pi}
    if boundary not in roots:
        raise ValueError(f"Unknown boundary condition: {boundary}")
    lam = roots[boundary]
    omega = lam**2 * np.sqrt(section.EI_Nm2 / (section.rhoA_kg_m * beam.L_m**4))
    return float(omega / (2.0 * np.pi))


def manuscript_reference_case() -> tuple[Beam, dict[str, float]]:
    """Return baseline beam/material and CNT fractions stated in Table 1."""
    return Beam(), {"V0": 0.0, "V10": 0.10, "V20": 0.20}


def core_identity_errors(beam: Beam, mats: RitzMatrices) -> dict[str, float]:
    """Relative checks for symmetry and the integration-by-parts identity."""
    def rel_sym(A: np.ndarray) -> float:
        return float(np.linalg.norm(A - A.T) / max(np.linalg.norm(A), 1e-30))
    B_from_C = -(2.0 / beam.L_m) * mats.C
    return {
        "mass_symmetry_rel": rel_sym(mats.M),
        "stiffness_symmetry_rel": rel_sym(mats.K),
        "B_symmetry_rel": rel_sym(mats.B),
        "C_symmetry_rel": rel_sym(mats.C),
        "B_plus_2C_over_L_rel": float(np.linalg.norm(mats.B - B_from_C) /
                                        max(np.linalg.norm(mats.B), 1e-30)),
    }

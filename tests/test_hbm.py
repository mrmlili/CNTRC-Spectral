import unittest

import numpy as np

from hbm import solve_hbm_amplitude, hbm_amplitude_continuation
from time_domain import validate_hbm_by_time_integration
from jamda_reference import Beam, assemble_ritz_matrices, section_properties_analytic


class TestHBM(unittest.TestCase):
    def test_one_dof_single_harmonic_duffing_identity(self):
        # M qdd + K q + alpha q^3 = 0. For H=1, q=A cos(theta),
        # the first-harmonic balance is omega^2 = (K + 3/4 alpha A^2)/M.
        from hbm import _cosine_fourier_coefficients
        from scipy.optimize import root

        M, K, alpha, A = 2.0, 9.0, 5.0e5, 2.0e-3
        theta = 2 * np.pi * np.arange(128) / 128
        cos = np.cos(theta)
        # Unknowns A0, A1, omega. Constraint A0+A1=A.
        def fun(z):
            a0, a1, omega = z
            q = a0 + a1 * cos
            qdd = -a1 * cos
            r = M * omega**2 * qdd + K * q + alpha * q**3
            rc, _ = _cosine_fourier_coefficients(r[:, None], theta, 1)
            return np.array([rc[0, 0], rc[1, 0], a0 + a1 - A])
        guess = np.array([0.0, A, np.sqrt((K + 0.75*alpha*A*A)/M)])
        s = root(fun, guess, method="hybr", options={"xtol": 1e-12})
        self.assertTrue(s.success, s.message)
        omega_exact_hbm = np.sqrt((K + 0.75 * alpha * A * A) / M)
        self.assertLess(abs(s.x[2] - omega_exact_hbm) / omega_exact_hbm, 1e-10)

    def test_small_amplitude_limit_matches_linear_frequency(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(beam, section, 5, "SS", quadrature_order=100)
        result = solve_hbm_amplitude(beam, section, mats, 1.0e-4, harmonics=3)
        self.assertLess(abs(result.frequency_ratio_to_linear - 1.0), 2e-7)
        self.assertLess(result.nonlinear_residual_rel, 2e-8)
        self.assertLess(result.sine_residual_rel, 1e-10)

    def test_continuation_hardens_for_reference_beam(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(beam, section, 5, "SS", quadrature_order=100)
        results = hbm_amplitude_continuation(
            beam, section, mats, [0.01, 0.02, 0.04, 0.06], harmonics=3
        )
        ratios = [r.frequency_ratio_to_linear for r in results]
        self.assertTrue(all(ratios[i + 1] > ratios[i] for i in range(len(ratios) - 1)))
        self.assertTrue(all(r.omitted_harmonics_residual_rel < 0.1 for r in results))

    def test_harmonic_truncation_converges(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(beam, section, 7, "CC", quadrature_order=140)
        r3 = solve_hbm_amplitude(beam, section, mats, 0.20, harmonics=3)
        r5 = solve_hbm_amplitude(beam, section, mats, 0.20, harmonics=5)
        r7 = solve_hbm_amplitude(beam, section, mats, 0.20, harmonics=7)
        self.assertLess(r5.omitted_harmonics_residual_rel, r3.omitted_harmonics_residual_rel)
        self.assertLess(r7.omitted_harmonics_residual_rel, r5.omitted_harmonics_residual_rel)
        self.assertLess(abs(r7.frequency_Hz-r5.frequency_Hz)/r7.frequency_Hz, 2e-5)
        self.assertLess(r7.sine_residual_rel, 1e-10)
        self.assertTrue(r7.residual_accepted)

    def test_ritz_order_convergence_at_fixed_harmonics(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        vals = []
        for N in (5, 9):
            mats = assemble_ritz_matrices(beam, section, N, "SS", quadrature_order=160)
            r = solve_hbm_amplitude(beam, section, mats, 0.30, harmonics=7)
            vals.append(r.frequency_Hz)
            self.assertTrue(r.residual_accepted)
        self.assertLess(abs(vals[1]-vals[0])/vals[1], 2e-5)

    def test_hbm_frequency_matches_independent_time_integration(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(beam, section, 5, "SS", quadrature_order=120)
        hbm = solve_hbm_amplitude(beam, section, mats, 0.20, harmonics=7)
        td = validate_hbm_by_time_integration(
            beam, section, mats, hbm, n_periods=7,
            rtol=2e-10, atol=2e-12,
        )
        self.assertLess(td.relative_frequency_difference, 2e-5)
        self.assertLess(td.relative_energy_drift, 2e-7)


if __name__ == "__main__":
    unittest.main()

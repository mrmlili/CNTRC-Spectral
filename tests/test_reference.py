import unittest
import numpy as np

from jamda_reference import (
    Beam, Material, section_properties_analytic, section_properties_quadrature,
    cnt_volume_fraction, assemble_ritz_matrices, linear_eigenpairs,
    euler_bernoulli_first_frequency, nonlinear_force, core_identity_errors,
)


class TestManuscriptCore(unittest.TestCase):
    def setUp(self):
        self.beam = Beam(material=Material())

    def test_profiles_preserve_average_volume_fraction(self):
        h = self.beam.h_m
        z = np.linspace(-h/2, h/2, 20001)
        for profile in ("UD", "FG-O", "FG-X"):
            v = cnt_volume_fraction(z, 0.1, profile, h)
            self.assertAlmostEqual(np.trapezoid(v, z)/h, 0.1, places=7)

    def test_analytic_section_properties_match_split_gauss_legendre(self):
        for V in (0.0, 0.1, 0.2):
            for profile in ("UD", "FG-O", "FG-X"):
                a = section_properties_analytic(self.beam, V, profile)
                q = section_properties_quadrature(self.beam, V, profile, 64)
                self.assertAlmostEqual(a.EA_N, q.EA_N, delta=1e-7*max(a.EA_N, 1.0))
                self.assertAlmostEqual(a.EI_Nm2, q.EI_Nm2, delta=1e-10*max(a.EI_Nm2, 1.0))
                self.assertAlmostEqual(a.rhoA_kg_m, q.rhoA_kg_m, delta=1e-10*max(a.rhoA_kg_m, 1.0))

    def test_expected_EI_at_V01(self):
        expected = {"UD": 0.5513333333333333,
                    "FG-O": 0.2856666666666667,
                    "FG-X": 0.817}
        for profile, target in expected.items():
            got = section_properties_analytic(self.beam, 0.1, profile).EI_Nm2
            self.assertAlmostEqual(got, target, places=11)

    def test_ritz_matrices_symmetry_and_BC_identity(self):
        for bc in ("CC", "SS"):
            s = section_properties_analytic(self.beam, 0.1, "UD")
            m = assemble_ritz_matrices(self.beam, s, 8, bc, quadrature_order=80)
            self.assertTrue(np.allclose(m.M, m.M.T, atol=1e-9))
            self.assertTrue(np.allclose(m.K, m.K.T, atol=1e-7))
            self.assertTrue(np.allclose(m.B, m.B.T, atol=1e-9))
            self.assertTrue(np.allclose(m.B, -2/self.beam.L_m*m.C, rtol=1e-10, atol=1e-10))
            self.assertGreater(np.linalg.eigvalsh(m.M).min(), 0.0)
            self.assertGreater(np.linalg.eigvalsh(m.K).min(), 0.0)

    def test_linear_ritz_matches_analytical_beam_frequency(self):
        s = section_properties_analytic(self.beam, 0.1, "UD")
        for bc in ("CC", "SS"):
            m = assemble_ritz_matrices(self.beam, s, 8, bc, quadrature_order=80)
            omega, _ = linear_eigenpairs(m)
            f_ritz = omega[0]/(2*np.pi)
            f_exact = euler_bernoulli_first_frequency(self.beam, s, bc)
            self.assertLess(abs(f_ritz-f_exact)/f_exact, 1e-8)

    def test_simply_supported_T0_omission_excludes_fundamental_mode(self):
        s = section_properties_analytic(self.beam, 0.1, "UD")
        exact = euler_bernoulli_first_frequency(self.beam, s, "SS")
        corrected = assemble_ritz_matrices(self.beam, s, 8, "SS", quadrature_order=80,
                                           ss_index_start=0)
        printed = assemble_ritz_matrices(self.beam, s, 8, "SS", quadrature_order=80,
                                         ss_index_start=1)
        omega_corr, _ = linear_eigenpairs(corrected)
        omega_print, _ = linear_eigenpairs(printed)
        f_corr = omega_corr[0]/(2*np.pi)
        f_print = omega_print[0]/(2*np.pi)
        self.assertLess(abs(f_corr-exact)/exact, 1e-8)
        # The T1,...,TN space misses the first simply-supported eigenmode;
        # its first Ritz eigenvalue converges to the second beam mode (4*f1).
        self.assertLess(abs(f_print/exact-4.0), 1e-5)

    def test_nonlinear_force_restoring_and_identity(self):
        s = section_properties_analytic(self.beam, 0.1, "UD")
        m = assemble_ritz_matrices(self.beam, s, 6, "CC", quadrature_order=80)
        q = np.linspace(1e-5, 6e-5, 6)
        f = nonlinear_force(q, self.beam, s.EA_N, m.B, m.C)
        self.assertGreater(float(q @ f), 0.0)
        f_C = (8*s.EA_N/self.beam.L_m**5) * float(q@m.C@q) * (m.C@q)
        self.assertTrue(np.allclose(f, f_C, rtol=1e-10, atol=1e-8))
        from jamda_reference import nonlinear_potential_energy
        eps = 1e-8
        grad_fd = np.empty_like(q)
        for k in range(q.size):
            dq = np.zeros_like(q); dq[k] = eps
            up = nonlinear_potential_energy(q+dq, s.EA_N, self.beam, m.C)
            um = nonlinear_potential_energy(q-dq, s.EA_N, self.beam, m.C)
            grad_fd[k] = (up-um)/(2*eps)
        self.assertTrue(np.allclose(grad_fd, f, rtol=2e-5, atol=1e-7))


if __name__ == "__main__":
    unittest.main()

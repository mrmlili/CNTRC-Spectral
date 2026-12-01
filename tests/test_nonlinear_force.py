import unittest

import numpy as np

from jamda_reference import (
    Beam,
    assemble_ritz_matrices,
    finite_difference_gradient,
    nonlinear_force,
    nonlinear_force_direct_weak_form,
    nonlinear_force_matrix_C,
    nonlinear_potential_energy,
    nonlinear_potential_energy_direct,
    relative_vector_error,
    section_properties_analytic,
)


class TestIndependentNonlinearForce(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261113)

    def _case(self, L, boundary, N, ss_start=0):
        beam = Beam(L_m=L)
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(
            beam, section, N, boundary, quadrature_order=180,
            ss_index_start=ss_start,
        )
        q = self.rng.normal(size=N)
        q = q / np.linalg.norm(q) * 1.0e-4
        return beam, section, mats, q

    def test_direct_weak_form_matches_two_matrix_forms(self):
        for L in (0.20, 0.37, 1.00):
            for boundary, start in (("CC", 0), ("SS", 0), ("SS", 1)):
                for N in (2, 4, 8, 12):
                    with self.subTest(L=L, boundary=boundary, start=start, N=N):
                        beam, section, mats, q = self._case(L, boundary, N, start)
                        direct = nonlinear_force_direct_weak_form(
                            q, beam, section.EA_N, mats.basis, 240
                        )
                        via_BC = nonlinear_force(q, beam, section.EA_N, mats.B, mats.C)
                        via_C = nonlinear_force_matrix_C(q, beam, section.EA_N, mats.C)
                        self.assertLess(relative_vector_error(direct, via_BC), 2e-11)
                        self.assertLess(relative_vector_error(direct, via_C), 2e-11)

    def test_direct_energy_matches_matrix_energy(self):
        for boundary, start in (("CC", 0), ("SS", 0), ("SS", 1)):
            beam, section, mats, q = self._case(0.20, boundary, 8, start)
            direct = nonlinear_potential_energy_direct(
                q, beam, section.EA_N, mats.basis, 240
            )
            matrix = nonlinear_potential_energy(q, section.EA_N, beam, mats.C)
            self.assertLess(abs(direct-matrix)/max(abs(direct), abs(matrix)), 2e-12)

    def test_force_is_gradient_of_direct_energy(self):
        beam, section, mats, q = self._case(0.20, "CC", 8)
        direct_force = nonlinear_force_direct_weak_form(
            q, beam, section.EA_N, mats.basis, 240
        )
        grad_fd = finite_difference_gradient(
            lambda x: nonlinear_potential_energy_direct(
                x, beam, section.EA_N, mats.basis, 240
            ),
            q,
            relative_step=2e-5,
        )
        self.assertLess(relative_vector_error(direct_force, grad_fd), 2e-7)

    def test_force_is_restoring(self):
        beam, section, mats, q = self._case(0.20, "SS", 8, 0)
        force = nonlinear_force_direct_weak_form(q, beam, section.EA_N, mats.basis, 240)
        self.assertGreater(float(q @ force), 0.0)

    def test_force_cubic_amplitude_scaling(self):
        beam, section, mats, q = self._case(0.20, "CC", 8)
        f1 = nonlinear_force_direct_weak_form(q, beam, section.EA_N, mats.basis, 240)
        f2 = nonlinear_force_direct_weak_form(2.0*q, beam, section.EA_N, mats.basis, 240)
        self.assertLess(relative_vector_error(f2, 8.0*f1), 2e-12)


if __name__ == "__main__":
    unittest.main()

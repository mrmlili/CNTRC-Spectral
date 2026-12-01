import unittest

from hbm import solve_hbm_amplitude
from time_domain import validate_hbm_by_time_integration
from jamda_reference import Beam, assemble_ritz_matrices, section_properties_analytic


class TestHBMFullResidualAcceptanceV04(unittest.TestCase):
    def test_projected_acceptance_does_not_imply_full_hbm_acceptance(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(beam, section, 5, "CC", quadrature_order=120)
        result = solve_hbm_amplitude(
            beam, section, mats, amplitude_ratio=0.20, harmonics=1,
            residual_tolerance=2e-8, full_residual_tolerance=2e-8,
        )
        self.assertTrue(result.projected_system_pass)
        self.assertTrue(result.amplitude_constraint_pass)
        self.assertFalse(result.omitted_harmonics_pass)
        self.assertFalse(result.full_hbm_residual_pass)
        self.assertFalse(result.strict_solution_pass)
        # Backward-compatible alias is explicitly only the projected-system gate.
        self.assertEqual(
            result.residual_accepted,
            result.projected_system_pass and
            result.amplitude_constraint_residual_rel <= 2e-8,
        )

    def test_converged_harmonic_truncation_passes_full_residual_gate(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(beam, section, 5, "CC", quadrature_order=120)
        result = solve_hbm_amplitude(
            beam, section, mats, amplitude_ratio=0.20, harmonics=9,
            residual_tolerance=2e-8, full_residual_tolerance=2e-8,
        )
        self.assertTrue(result.projected_system_pass)
        self.assertTrue(result.omitted_harmonics_pass)
        self.assertTrue(result.symmetry_pass)
        self.assertTrue(result.amplitude_constraint_pass)
        self.assertTrue(result.full_hbm_residual_pass)
        self.assertTrue(result.strict_solution_pass)

    def test_solver_termination_is_recorded_separately_from_residuals(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(beam, section, 5, "CC", quadrature_order=100)
        result = solve_hbm_amplitude(beam, section, mats, 0.10, harmonics=5)
        self.assertIsInstance(result.root_success, bool)
        self.assertIsInstance(result.solver_reported_success, bool)
        self.assertTrue(result.solver_method)
        self.assertTrue(result.optimizer_message)
        self.assertGreater(result.optimizer_nfev, 0)
        self.assertEqual(result.optimizer_converged, result.solver_reported_success)
        self.assertEqual(
            result.strict_solution_pass,
            result.full_hbm_residual_pass and result.optimizer_converged,
        )

    def test_failed_root_is_polished_and_both_statuses_are_preserved(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "UD")
        mats = assemble_ritz_matrices(beam, section, 5, "CC", quadrature_order=100)
        result = solve_hbm_amplitude(
            beam, section, mats, amplitude_ratio=0.30, harmonics=3,
            residual_tolerance=1e-12, max_evaluations=5,
        )
        self.assertFalse(result.root_success)
        self.assertTrue(result.least_squares_attempted)
        self.assertTrue(result.least_squares_success)
        self.assertEqual(result.solver_method, "scipy.optimize.least_squares:trf")
        self.assertTrue(result.solver_reported_success)
        # Optimizer convergence is recorded separately from harmonic adequacy.
        self.assertFalse(result.full_hbm_residual_pass)
        self.assertFalse(result.strict_solution_pass)

    def test_matrix_only_baseline_exists_at_same_amplitude(self):
        beam = Beam()
        section = section_properties_analytic(beam, 0.0, "UD")
        mats = assemble_ritz_matrices(beam, section, 5, "CC", quadrature_order=120)
        result = solve_hbm_amplitude(
            beam, section, mats, amplitude_ratio=0.30, harmonics=9,
            full_residual_tolerance=2e-7,
        )
        self.assertGreater(result.frequency_Hz, result.linear_frequency_Hz)
        self.assertTrue(result.full_hbm_residual_pass)
        self.assertTrue(result.strict_solution_pass)

    def test_fg_profiles_crosscheck_against_time_domain(self):
        beam = Beam()
        for profile in ("FG-O", "FG-X"):
            with self.subTest(profile=profile):
                section = section_properties_analytic(beam, 0.10, profile)
                mats = assemble_ritz_matrices(
                    beam, section, 5, "CC", quadrature_order=120
                )
                hbm = solve_hbm_amplitude(
                    beam, section, mats, amplitude_ratio=0.30, harmonics=9,
                    full_residual_tolerance=2e-7,
                )
                td = validate_hbm_by_time_integration(
                    beam, section, mats, hbm, n_periods=4,
                    rtol=2e-9, atol=2e-11,
                )
                self.assertTrue(hbm.strict_solution_pass)
                self.assertLess(td.relative_frequency_difference, 2e-6)
                self.assertLess(td.relative_energy_drift, 2e-7)


if __name__ == "__main__":
    unittest.main()

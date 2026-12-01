import unittest
import numpy as np

from hbm import solve_hbm_amplitude
from jamda_reference import Beam, assemble_ritz_matrices, section_properties_analytic


class TestTargetedHighAmplitudeFGOV05(unittest.TestCase):
    def _run_continuation(self, boundary, cutoff_sequence):
        beam = Beam()
        section = section_properties_analytic(beam, 0.10, "FG-O")
        mats = assemble_ritz_matrices(
            beam, section, N=15, boundary=boundary,
            quadrature_order=220, ss_index_start=0,
        )
        previous = None
        result = None
        for H in cutoff_sequence:
            n_retained = (H + 1) // 2
            initial = None
            if previous is not None:
                initial = np.zeros((n_retained, 15), dtype=float)
                initial[:previous.shape[0], :] = previous
            result = solve_hbm_amplitude(
                beam, section, mats, amplitude_ratio=1.0,
                harmonics=H, initial_coefficients_m=initial,
                residual_tolerance=2.0e-8,
                full_residual_tolerance=2.0e-8,
                amplitude_tolerance=2.0e-8,
                symmetry_tolerance=2.0e-8,
                max_evaluations=20000,
            )
            previous = result.coefficients_m.copy()
        return result

    def test_cc_fgo_passes_after_harmonic_increase(self):
        result = self._run_continuation("CC", (9, 11))
        self.assertTrue(result.solver_reported_success)
        self.assertTrue(result.full_hbm_residual_pass)
        self.assertTrue(result.strict_solution_pass)
        self.assertLessEqual(result.full_hbm_residual_rel, 2.0e-8)
        self.assertAlmostEqual(result.frequency_Hz, 432.0575013902, delta=2.0e-7)

    def test_ss_fgo_passes_at_h27(self):
        result = self._run_continuation("SS", (9, 11, 13, 15, 17, 19, 21, 23, 25, 27))
        self.assertTrue(result.solver_reported_success)
        self.assertTrue(result.full_hbm_residual_pass)
        self.assertTrue(result.strict_solution_pass)
        self.assertLessEqual(result.full_hbm_residual_rel, 2.0e-8)
        self.assertAlmostEqual(result.frequency_Hz, 102.0606898628, delta=2.0e-7)


if __name__ == "__main__":
    unittest.main()

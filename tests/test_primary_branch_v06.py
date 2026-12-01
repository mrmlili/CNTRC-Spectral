import unittest

import numpy as np

from fundamental_branch import (
    midspan_harmonic_fraction,
    solve_primary_fundamental_branch,
)
from hbm import solve_hbm_amplitude
from jamda_reference import Beam, assemble_ritz_matrices, section_properties_analytic
from time_domain import (
    acceleration_from_precomputed_operators,
    precompute_acceleration_operators,
    validate_hbm_by_time_integration,
)
from jamda_reference import nonlinear_force


class TestPrimaryFundamentalBranchV06(unittest.TestCase):
    def setUp(self):
        self.beam = Beam()
        self.section = section_properties_analytic(self.beam, 0.10, "FG-O")

    def _mats(self, boundary, n_ritz):
        return assemble_ritz_matrices(
            self.beam, self.section, N=n_ritz, boundary=boundary,
            quadrature_order=220, ss_index_start=0,
        )

    def _solve_primary(self, boundary, n_ritz, H):
        mats = self._mats(boundary, n_ritz)
        solution = solve_primary_fundamental_branch(
            self.beam, self.section, mats, amplitude_ratio=1.0,
            start_amplitude_ratio=0.05, amplitude_steps=20,
            base_harmonics=9,
            harmonic_cutoffs=tuple(range(11, H + 1, 2)),
            residual_tolerance=2.0e-8,
            full_residual_tolerance=2.0e-8,
            amplitude_tolerance=2.0e-8,
            symmetry_tolerance=2.0e-8,
            minimum_first_harmonic_fraction=0.5,
            max_evaluations=20000,
        )
        return mats, solution

    def test_precomputed_time_domain_acceleration_matches_direct_rhs(self):
        mats = self._mats("CC", 9)
        inv_k, inv_b = precompute_acceleration_operators(mats)
        q = np.random.default_rng(20261114).normal(size=9) * 2.0e-4
        optimized = acceleration_from_precomputed_operators(
            q, self.beam, self.section.EA_N, mats.C, inv_k, inv_b
        )
        fnl = nonlinear_force(q, self.beam, self.section.EA_N, mats.B, mats.C)
        direct = np.linalg.solve(mats.M, -(mats.K @ q + fnl))
        rel = np.linalg.norm(optimized - direct) / max(np.linalg.norm(direct), 1.0e-300)
        self.assertLess(rel, 2.0e-13)

    def test_v05_ss_residual_pass_can_be_period_tripled_alias(self):
        mats = self._mats("SS", 15)
        direct = solve_hbm_amplitude(
            self.beam, self.section, mats,
            amplitude_ratio=1.0, harmonics=27,
            residual_tolerance=2.0e-8,
            full_residual_tolerance=2.0e-8,
            amplitude_tolerance=2.0e-8,
            symmetry_tolerance=2.0e-8,
            max_evaluations=20000,
        )
        _, first_fraction = midspan_harmonic_fraction(direct, mats)
        self.assertTrue(direct.strict_solution_pass)
        self.assertLess(first_fraction, 1.0e-8)
        self.assertLess(direct.frequency_Hz, direct.linear_frequency_Hz)
        self.assertAlmostEqual(direct.frequency_Hz, 102.0606898628, delta=2.0e-7)

    def test_cc_primary_branch_matches_independent_time_integration(self):
        mats, branch = self._solve_primary("CC", 9, 13)
        self.assertTrue(branch.primary_branch_pass)
        self.assertGreater(branch.first_harmonic_fraction, 0.95)
        self.assertGreater(branch.result.frequency_Hz, branch.result.linear_frequency_Hz)
        self.assertLessEqual(branch.result.full_hbm_residual_rel, 2.0e-8)
        td = validate_hbm_by_time_integration(
            self.beam, self.section, mats, branch.result,
            n_periods=6, rtol=2.0e-10, atol=2.0e-12,
        )
        self.assertGreaterEqual(td.periods_detected, 4)
        self.assertLess(td.relative_frequency_difference, 2.0e-6)
        self.assertLess(td.relative_energy_drift, 2.0e-10)
        self.assertAlmostEqual(branch.result.frequency_Hz, 432.0574398858, delta=2.0e-6)

    def test_ss_primary_branch_matches_independent_time_integration(self):
        mats, branch = self._solve_primary("SS", 7, 33)
        self.assertTrue(branch.primary_branch_pass)
        self.assertGreater(branch.first_harmonic_fraction, 0.95)
        self.assertGreater(branch.result.frequency_Hz, branch.result.linear_frequency_Hz)
        self.assertLessEqual(branch.result.full_hbm_residual_rel, 2.0e-8)
        td = validate_hbm_by_time_integration(
            self.beam, self.section, mats, branch.result,
            n_periods=6, rtol=2.0e-10, atol=2.0e-12,
        )
        self.assertGreaterEqual(td.periods_detected, 4)
        self.assertLess(td.relative_frequency_difference, 2.0e-6)
        self.assertLess(td.relative_energy_drift, 2.0e-10)
        self.assertAlmostEqual(branch.result.frequency_Hz, 306.1820940310, delta=2.0e-6)




if __name__ == "__main__":
    unittest.main()

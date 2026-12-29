"""Independent anniversary policy and analytic boundary checks."""

import unittest

import numpy as np
import torch

from pinnsurance.analysis.free_boundary import (
    analyze_stochastic_boundary_shift,
    extract_surrender_boundary,
    extract_withdrawal_regime_map,
)
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.specs import GMWBContract, surrender_payoff, withdrawal_cashflow


class Linear4D:
    contract = GMWBContract()

    def eval_value(self, t, w, a, v, r, *, side="minus"):
        if side != "plus" or t != 2.0:
            raise AssertionError("expected the second post-anniversary surface")
        return 0.7 * w + 0.5 * a + 0.2 * (2 * v - 3 * r)


class FreeBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        contract = GMWBContract(maturity=4, n_periods=4, fee_rate=0.05)
        cls.fd = FD2DSolver(contract, n_w=81, n_a=31, n_tau=10).solve()
        cls.a = np.arange(2, 11) / 10

    def test_fd_roots(self):
        result = extract_surrender_boundary(self.fd, 1, self.a)
        w = result["w_surr"]
        self.assertTrue(np.all(np.diff(w) > 0))
        self.assertLess(np.max(abs(result["residual"])), 1e-4)
        # Independently maximize on a finer grid, including the cashflow kink.
        g = np.column_stack((self.a[:, None] * np.linspace(0, 1, 1001), np.full(9, .1)))
        value = self.fd.eval_value(1., np.maximum(w[:, None] - g, 0),
                                   self.a[:, None] - g, side="plus")
        best = (value + withdrawal_cashflow(g, .1, .1)).max(axis=1)
        np.testing.assert_allclose(surrender_payoff(w, self.a, .1, .1), best, atol=1e-4, rtol=0)
        self.assertFalse(self.fd.policy_fn(1, w - .001, self.a)[1].any())
        self.assertTrue(self.fd.policy_fn(1, w + .001, self.a)[1].all())

    def test_fd_policy(self):
        w = np.linspace(.05, 2, 13)
        gamma, surrender = self.fd.policy_fn(1, w[:, None], self.a)
        grid = extract_withdrawal_regime_map(self.fd, 1, w, self.a, refine_steps=0)
        np.testing.assert_allclose(grid["gamma_star"], gamma, atol=1e-12)
        codes = np.select([surrender, gamma > .1, gamma > 0], [3, 2, 1], 0)
        np.testing.assert_array_equal(grid["regime_code"], codes)
        refined = extract_withdrawal_regime_map(self.fd, 1, w, self.a)
        np.testing.assert_array_equal(refined["regime_code"] == 3, surrender)
        np.testing.assert_allclose(refined["gamma_star"], gamma, atol=.011)
        for j, column in enumerate(refined["regime_code"].T):
            for code, key in [(0, "hold_boundary"), (2, "excess_boundary")]:
                points = w[column == code]
                np.testing.assert_equal(refined[key][j], points.min() if points.size else np.nan)

    def test_exact_shifts(self):
        v, r = np.array([.02, .04, .09]), np.array([.01, .025, .05])
        result = analyze_stochastic_boundary_shift(Linear4D(), 2, .6, v, r)
        # At w > a, each withdrawal loses at least .2 per unit, so gamma*=0.
        # Solve .9w + .01 = .7w + .3 + .2(2v - 3r).
        expected = 1.45 + 2 * v[:, None] - 3 * r
        np.testing.assert_allclose(result["w_surr"], expected, atol=4e-8, rtol=0)
        np.testing.assert_allclose(result["dw_dv"], 2, atol=1e-5)
        np.testing.assert_allclose(result["dw_dr"], -3, atol=1e-5)

    def test_wrapped_tensor_boundary(self):
        class Wrapped(Linear4D):
            _value_fn = Linear4D.eval_value

            def eval_value(self, t, w, a, v, r, *, side="minus", mu=None):
                post = self._value_fn(t, w, a, v, r, side=side) + mu
                return torch.tensor(post, requires_grad=True)

        opts = dict(w_min=1., n_scan=5, tol=1e-8, mu=.02)
        result = analyze_stochastic_boundary_shift(Wrapped(), 2, .6, [.04], [.02], w_max=2., **opts)
        self.assertAlmostEqual(result["w_surr"][0, 0], 1.57, places=7)
        missing = analyze_stochastic_boundary_shift(Wrapped(), 2, .6, [.04], [.02], w_max=1.5, **opts)
        self.assertTrue(np.isnan(missing["w_surr"][0, 0]))

    def test_missing_and_hold(self):
        result = extract_surrender_boundary(Linear4D(), 2, [.6], v=.04, r=.02, w_max=1.)
        self.assertFalse(result["found"][0])
        self.assertTrue(np.isnan(result["w_surr"][0]))
        policy = extract_withdrawal_regime_map(Linear4D(), 2, [1., 2.], [.6], v=.04, r=.02)
        np.testing.assert_array_equal(policy["regime_code"], [[0], [3]])
        np.testing.assert_equal(policy["hold_boundary"], [1.])
        with self.assertRaises(ValueError):
            extract_surrender_boundary(self.fd, 0, self.a)


if __name__ == "__main__":
    unittest.main()

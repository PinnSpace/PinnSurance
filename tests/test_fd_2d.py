"""Unit tests for the 2D Black-Scholes GMWB Finite Difference solver."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from pinnsurance.solvers.fd_2d import (
    FD2DSolver,
    REGIME_EXCESS,
    REGIME_GUARANTEED,
    REGIME_HOLD,
    REGIME_SURRENDER,
    exact_w0_value,
)
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    asymptotic_slopes,
    gompertz_mortality,
    price_error_bps,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)


class TestFD2DSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = GMWBContract()
        cls.bs_params = BlackScholesParams()
        cls.solver = FD2DSolver(
            contract=cls.contract,
            bs_params=cls.bs_params,
            n_w=161,
            n_a=51,
            n_tau=40,
        ).solve()

    def test_grid_refinement_convergence(self) -> None:
        """Grid refinement 81x26 (n_tau=20) -> 161x51 (40) -> 241x76 (60) differs by < 2 bps."""
        coarse = FD2DSolver(
            contract=self.contract, bs_params=self.bs_params, n_w=81, n_a=26, n_tau=20
        ).solve()
        fine = FD2DSolver(
            contract=self.contract, bs_params=self.bs_params, n_w=241, n_a=76, n_tau=60
        ).solve()

        p_coarse = coarse.price_at_inception()
        p_med = self.solver.price_at_inception()
        p_fine = fine.price_at_inception()

        self.assertLess(price_error_bps(p_coarse, p_med), 2.0)
        self.assertLess(price_error_bps(p_med, p_fine), 2.0)
        self.assertLess(price_error_bps(p_coarse, p_fine), 2.0)

    def test_exact_w0_match(self) -> None:
        """At w = 0, FD solver matches exact_w0_value to < 0.5 bps (zero & positive mortality)."""
        v_exact = exact_w0_value(self.contract, self.bs_params)
        v_fd = float(self.solver.eval_value(0.0, 0.0, self.contract.a0_norm))
        self.assertLess(price_error_bps(v_fd, v_exact), 0.5)

        # Also verify exact_w0_value against an independent 1D backward DP at w = 0
        c = self.contract
        a_grid = np.linspace(0.0, 1.0, 101)
        disc = math.exp(-self.bs_params.r * c.dt)
        v_dp = terminal_payoff(0.0, a_grid, c.g_step, c.surrender_penalty)
        for k in range(c.n_periods, 0, -1):
            v_dp = v_dp * disc
            if k > 1:
                v_next = np.empty_like(v_dp)
                for j, aj in enumerate(a_grid):
                    gam = aj - a_grid[: j + 1]
                    cf = withdrawal_cashflow(gam, c.g_step, c.surrender_penalty)
                    v_next[j] = np.max(cf + v_dp[: j + 1])
                v_dp = v_next
        self.assertAlmostEqual(v_exact, float(v_dp[-1]), places=12)

        # Check intermediate a values at w = 0
        for a_val in (0.10, 0.30, 0.50, 0.80, 1.00):
            v_ex_a = exact_w0_value(self.contract, self.bs_params, a0=a_val)
            v_fd_a = float(self.solver.eval_value(0.0, 0.0, a_val))
            self.assertLess(price_error_bps(v_fd_a, v_ex_a), 0.5)

    def test_exact_a0_asymptotic_match(self) -> None:
        """At a = 0 with lambda = 0, V(t, w, 0) matches s_k * exp(-alpha * tau) * w to < 0.5 bps."""
        slopes = asymptotic_slopes(self.contract)
        alpha = self.contract.fee_rate
        dt = self.contract.dt
        w_pts = np.array([0.0, 0.25, 0.75, 1.0, 2.0, 3.5])
        a_pts = np.zeros_like(w_pts)

        # Test across multiple periods and continuous interior times
        test_times = [
            (0.0, 1, dt, "minus"),
            (0.35, 1, dt - 0.35, "minus"),
            (1.0, 1, 0.0, "minus"),
            (1.0, 2, dt, "plus"),
            (5.4, 6, 0.6, "minus"),
            (9.25, 10, 0.75, "minus"),
            (10.0, 10, 0.0, "minus"),
        ]
        for t_val, k, tau, side in test_times:
            v_fd = self.solver.eval_value(t_val, w_pts, a_pts, side=side)
            v_exact = slopes[k] * math.exp(-alpha * tau) * w_pts
            max_err_bps = 1e4 * float(np.max(np.abs(v_fd - v_exact)))
            self.assertLess(max_err_bps, 0.5, msg=f"Failed at t={t_val}, k={k}, side={side}")

    def test_monotonicity_bounds_and_smooth_greeks(self) -> None:
        """Verify monotonicity in w and a, V >= max(S_surr, V_static), and smooth Greeks."""
        # 1) Monotonicity in w and a across periods
        for k in (1, 5, 10):
            V_start = self.solver.V_start[k]
            self.assertGreaterEqual(float(np.min(np.diff(V_start, axis=0))), -1e-6)
            self.assertGreaterEqual(float(np.min(np.diff(V_start, axis=1))), -1e-5)

        # 2) Bounds: V >= S_surr at every anniversary t_k^- and V(0, w0, a0) >= V_static
        for k in range(1, self.contract.n_periods):
            S_surr = surrender_payoff(
                self.solver.w_grid[:, None],
                self.solver.a_grid[None, :],
                self.contract.g_step,
                self.contract.surrender_penalty,
            )
            self.assertGreaterEqual(float(np.min(self.solver.V_minus[k] - S_surr)), -1e-10)

        p_opt = self.solver.price_at_inception()
        p_static = self.solver.static_guaranteed_price()
        self.assertGreaterEqual(p_opt, p_static)
        # Ensure static_guaranteed_price did not mutate optimal solution
        self.assertAlmostEqual(self.solver.price_at_inception(), p_opt, places=14)

        # 3) Smooth Greeks at t = 0 and continuous hedging time t = 3.375
        for t_eval in (0.0, 3.375, 7.625):
            w_eval = np.linspace(0.05, 3.5, 80)
            a_eval = np.full_like(w_eval, 1.0)
            val, delta, gamma = self.solver.eval_value_and_greeks(t_eval, w_eval, a_eval)

            self.assertEqual(val.shape, w_eval.shape)
            self.assertEqual(delta.shape, w_eval.shape)
            self.assertEqual(gamma.shape, w_eval.shape)
            self.assertTrue(np.all(np.isfinite(val)))
            self.assertTrue(np.all(np.isfinite(delta)))
            self.assertTrue(np.all(np.isfinite(gamma)))

            # Delta in [0, 1]
            self.assertGreaterEqual(float(np.min(delta)), -1e-3)
            self.assertLessEqual(float(np.max(delta)), 1.0 + 1e-3)

            # Gamma >= -1e-2 near w ~ a and reasonable across grid
            near_mask = (w_eval >= 0.4) & (w_eval <= 1.8)
            self.assertGreaterEqual(float(np.min(gamma[near_mask])), -1e-2)
            self.assertGreater(float(np.max(gamma[near_mask])), 0.1)
            self.assertLess(float(np.max(gamma)), 20.0)

            # Verify Delta and Gamma agree with central finite differences of eval_value
            w_probe = 1.0
            a_probe = 1.0
            eps = 1e-3
            v_p, d_p, g_p = self.solver.eval_value_and_greeks(t_eval, w_probe, a_probe)
            v_plus = float(self.solver.eval_value(t_eval, w_probe + eps, a_probe))
            v_minus = float(self.solver.eval_value(t_eval, w_probe - eps, a_probe))
            fd_delta = (v_plus - v_minus) / (2.0 * eps)
            fd_gamma = (v_plus - 2.0 * float(v_p) + v_minus) / (eps ** 2)
            self.assertAlmostEqual(float(d_p), fd_delta, delta=1e-3)
            self.assertAlmostEqual(float(g_p), fd_gamma, delta=2e-2)

        # 4) Linear extrapolation above w_max
        v_hi, d_hi, g_hi = self.solver.eval_value_and_greeks(0.0, np.array([4.0, 5.0]), np.array([1.0, 1.0]))
        self.assertAlmostEqual(float(d_hi[0]), float(d_hi[1]), places=10)
        self.assertAlmostEqual(float(v_hi[1] - v_hi[0]), float(d_hi[0]) * 1.0, places=10)
        self.assertAlmostEqual(float(g_hi[1]), 0.0, places=12)

    def test_mortality_constant_and_gompertz(self) -> None:
        """Constant and Gompertz mortality sanity checks against analytical benchmarks."""
        # Constant positive mortality lambda = 0.02
        bs_mort = BlackScholesParams(r=0.03, sigma=0.20, mortality_rate=0.02)
        solver_const = FD2DSolver(
            contract=self.contract, bs_params=bs_mort, n_w=121, n_a=51, n_tau=30
        ).solve()

        # Match exact_w0_value at w = 0
        v0_exact = exact_w0_value(self.contract, bs_mort)
        v0_fd = float(solver_const.eval_value(0.0, 0.0, 1.0))
        self.assertLess(price_error_bps(v0_fd, v0_exact), 0.5)
        # Positive mortality strictly lowers w = 0 guarantee value
        self.assertLess(v0_fd, float(self.solver.eval_value(0.0, 0.0, 1.0)))

        # Analytical check on period M at a = 0: c(tau) = (lam/(a+lam)) + (a/(a+lam))*exp(-(a+lam)*tau)
        lam = bs_mort.mortality_rate
        alpha = self.contract.fee_rate
        tau = 0.6
        t_eval = self.contract.maturity - tau
        c_exact = (lam / (alpha + lam)) + (alpha / (alpha + lam)) * math.exp(-(alpha + lam) * tau)
        w_test = np.array([0.5, 1.5, 3.0])
        v_a0 = solver_const.eval_value(t_eval, w_test, np.zeros_like(w_test))
        self.assertLess(1e4 * float(np.max(np.abs(v_a0 - c_exact * w_test))), 0.5)

        # Gompertz mortality: older age x0=75 lowers w=0 value more than younger age x0=55
        solver_g55 = FD2DSolver(
            contract=self.contract,
            bs_params=self.bs_params,
            n_w=101,
            n_a=51,
            n_tau=25,
            mortality_age_x0=55.0,
        ).solve()
        solver_g75 = FD2DSolver(
            contract=self.contract,
            bs_params=self.bs_params,
            n_w=101,
            n_a=51,
            n_tau=25,
            mortality_age_x0=75.0,
        ).solve()

        for age, slv in ((55.0, solver_g55), (75.0, solver_g75)):
            self.assertGreater(float(gompertz_mortality(0.0, age)), 0.0)
            v_ex = exact_w0_value(self.contract, self.bs_params, mortality_age_x0=age)
            v_fd = float(slv.eval_value(0.0, 0.0, 1.0))
            self.assertLess(price_error_bps(v_fd, v_ex), 0.5)

        self.assertLess(
            float(solver_g75.eval_value(0.0, 0.0, 1.0)),
            float(solver_g55.eval_value(0.0, 0.0, 1.0)),
        )
        self.assertLess(
            solver_g75.price_at_inception(),
            solver_g55.price_at_inception(),
        )

    def test_policy_fn_numpy_and_torch(self) -> None:
        """policy_fn supports NumPy arrays and PyTorch tensors with matching types and regimes."""
        w_np = np.array([0.0, 0.4, 1.0, 3.5], dtype=np.float64)
        a_np = np.array([1.0, 0.8, 1.0, 0.0], dtype=np.float64)

        # Extra higher-dimensional args (v, r, mu) must be accepted
        gamma_np, surr_np = self.solver.policy_fn(
            1, w_np, a_np, v=np.full(4, 0.04), r=np.full(4, 0.03), mu=np.full(4, 0.008)
        )
        self.assertIsInstance(gamma_np, np.ndarray)
        self.assertIsInstance(surr_np, np.ndarray)
        self.assertEqual(gamma_np.shape, (4,))
        self.assertEqual(surr_np.shape, (4,))
        self.assertEqual(surr_np.dtype, np.bool_)
        self.assertTrue(np.all(gamma_np >= 0.0))
        self.assertTrue(np.all(gamma_np <= a_np + 1e-12))

        # At t_1 with (w=0, a=1.0), optimal policy takes excess withdrawal (> G=0.10) and does not surrender
        self.assertFalse(bool(surr_np[0]))
        self.assertGreater(float(gamma_np[0]), self.contract.g_step + 0.05)

        # At t_1 with (w=3.5, a=0.0), surrender is optimal (since exp(-9*0.015) < 0.90)
        self.assertTrue(bool(surr_np[3]))
        self.assertAlmostEqual(float(gamma_np[3]), 0.0, places=12)

        # PyTorch parity (float32 and float64, 2D shape)
        for dtype in (torch.float32, torch.float64):
            w_t = torch.tensor(w_np.reshape(2, 2), dtype=dtype)
            a_t = torch.tensor(a_np.reshape(2, 2), dtype=dtype)
            gamma_t, surr_t = self.solver.policy_fn(1, w_t, a_t)
            self.assertIsInstance(gamma_t, torch.Tensor)
            self.assertIsInstance(surr_t, torch.Tensor)
            self.assertEqual(gamma_t.dtype, dtype)
            self.assertEqual(surr_t.dtype, torch.bool)
            self.assertEqual(tuple(gamma_t.shape), (2, 2))
            self.assertEqual(tuple(surr_t.shape), (2, 2))
            np.testing.assert_allclose(gamma_t.numpy().ravel(), gamma_np, atol=1e-6)
            np.testing.assert_array_equal(surr_t.numpy().ravel(), surr_np)

        # Verify action_regime stores valid int8 codes and includes expected regimes
        reg1 = self.solver.action_regime[1]
        self.assertEqual(reg1.dtype, np.int8)
        self.assertEqual(reg1.shape, (self.solver.n_w, self.solver.n_a))
        unique_codes = set(np.unique(reg1).tolist())
        self.assertTrue(unique_codes.issubset({REGIME_HOLD, REGIME_GUARANTEED, REGIME_EXCESS, REGIME_SURRENDER}))
        # At k=1: w=0,a=1 should be Excess; large w, a=0 should be Surrender
        self.assertEqual(int(reg1[0, -1]), REGIME_EXCESS)
        self.assertEqual(int(reg1[-1, 0]), REGIME_SURRENDER)


if __name__ == "__main__":
    unittest.main()

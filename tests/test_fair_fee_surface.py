"""Lightweight inverse-pricing checks on analytic and neural prices."""

import math
import unittest

import torch

from pinnsurance.analysis.fair_fee_surface import (
    compute_fair_fee_frontier,
    eval_param_sensitivities,
    format_fair_fee_markdown,
    solve_fair_fee_newton,
)
from pinnsurance.models.pino import GMWBPINO
from pinnsurance.specs import GMWBContract


THETA = (.10, .10, 65., -.7)


class SmoothPrice:
    @staticmethod
    def eval_value(t, w, a, v, r, psi):
        alpha, g, kappa, age, rho = psi
        return (1 + g ** 2 + .2 * kappa + .001 * age + .02 * rho) * torch.exp(-4 * alpha)


class TestFairFee(unittest.TestCase):
    def test_closed_form_and_ift(self):
        def solve(theta):
            return solve_fair_fee_newton(SmoothPrice(), *theta, tol=1e-14)

        root = solve(THETA)
        self.assertTrue(root["converged"])
        self.assertLessEqual(root["iterations"], 6)
        self.assertLess(abs(root["alpha_star"] - math.log(1.081) / 4), 1e-11)
        self.assertAlmostEqual(root["dV_dalpha"], -4.)
        for i, name in enumerate(("g", "kappa", "x0", "rho_sv")):
            h = 1e-5
            plus, minus = list(THETA), list(THETA)
            plus[i] += h
            minus[i] -= h
            fd = (solve(plus)["alpha_star"] - solve(minus)["alpha_star"]) / (2 * h)
            self.assertLess(abs(root["ift_sensitivities"][name] - fd), 1e-8)

    def test_bisection_fallback_and_unattainable_price(self):
        class Cubic:
            @staticmethod
            def eval_value(t, w, a, v, r, psi):
                return 1 + (psi[0] - .05) ** 3 - .025 ** 3

        root = solve_fair_fee_newton(Cubic(), *THETA)
        self.assertTrue(root["converged"])
        self.assertAlmostEqual(root["alpha_star"], .075)
        # A small nonzero slope also overshoots the bracket on the first step.
        overshoot = solve_fair_fee_newton(Cubic(), *THETA, alpha_bounds=(.002, .1))
        self.assertTrue(overshoot["converged"])
        self.assertAlmostEqual(overshoot["alpha_star"], .075, places=6)
        failed = solve_fair_fee_newton(SmoothPrice(), *THETA, target_value=2.)
        self.assertFalse(failed["converged"])
        self.assertEqual(failed["alpha_star"], 0.)
        self.assertEqual(failed["ift_sensitivities"], {})

    def test_gmwb_against_bisection(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12)
            model = GMWBPINO(contract=GMWBContract(n_periods=2, maturity=2.),
                             hidden_dim=16, branch_hidden=16, num_layers=2, device="cpu")
        model.period_nets.double()
        target = model.eval_value(0., 1., 1., .04, .03, [.013, *THETA])
        fair_fee_bisection = model.solve_fair_fee(
            1., 1., .04, .03, *THETA, target_price=target, n_iter=40)
        root = solve_fair_fee_newton(model, *THETA, target_value=target)
        self.assertTrue(root["converged"])
        self.assertLess(abs(root["alpha_star"] - fair_fee_bisection), 1e-6)
        self.assertAlmostEqual(root["alpha_star"], .013, places=7)

    def test_forward_mode_matches_full_autograd(self):
        from pinnsurance.models.pino_v4 import FLParametricPINO

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            model = FLParametricPINO(contract=GMWBContract(n_periods=2, maturity=2.),
                                     hidden_dim=8, num_layers=2, device="cpu")
        p = torch.tensor([[.017, *THETA]], dtype=torch.float64, requires_grad=True)
        for k in (1, 2):
            actual = eval_param_sensitivities(model, p, period_k=k)
            state = [p.new_tensor([z]) for z in (1., 1., 1., .04, .03)]
            value = model.period_nets[str(k)](*state, p)
            expected, = torch.autograd.grad(value, p)
            self.assertAlmostEqual(actual["V"], value.item(), places=11)
            for name, derivative in zip(("alpha", "g", "kappa", "x0", "rho_sv"), expected[0]):
                self.assertLess(abs(actual["dV_d" + name] - derivative.item()), 1e-10)

    def test_frontier_state_and_target(self):
        class StatePrice:
            contract = GMWBContract(n_periods=2, maturity=2.)

            @staticmethod
            def eval_value(t, w, a, v, r, psi):
                return t + w + a + v + r - psi[0]

        report = compute_fair_fee_frontier(
            StatePrice(), [.1], [65.], period_k=2, w0=.85, a0=.6, v0=.05, r0=.01,
            alpha_bounds=(.01, .05), target_value=2.49, tol=1e-12, max_iter=2,
        )
        row = report["rows"][0]
        self.assertTrue(row["converged"])
        self.assertAlmostEqual(row["alpha_star"], .02)

    def test_frontier(self):
        report = compute_fair_fee_frontier(SmoothPrice(), [.08, .1], iter([60, 65]))
        self.assertEqual(len(report["rows"]), 4)
        self.assertTrue(all(row["converged"] for row in report["rows"]))
        self.assertIn("10.00% | 65", format_fair_fee_markdown(report))

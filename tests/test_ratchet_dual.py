"""Small CPU checks for the ratchet information-relaxation estimator."""

import math
import unittest
from unittest.mock import patch

import torch

from pinnsurance.models.fl_ratchet_pinn import FLRatchetQVIPINN, evaluate_ratchet_policy_oos
from pinnsurance.sim.paths import simulate_paths
from pinnsurance.solvers.dual_bounds import _impulse_reference, _outer_increments
from pinnsurance.solvers.fd_2d_ratchet import FD2DRatchetSolver
from pinnsurance.solvers.ratchet_dual import (
    _impulse,
    _ratchet_ito_penalty,
    compute_ratchet_dual_upper_bound,
    evaluate_ratchet_policy_oos_cv,
)
from pinnsurance.specs import BlackScholesParams, GMWBContract, HestonHWParams


class RatchetDualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = GMWBContract(maturity=0.5, n_periods=2)
        cls.bs = BlackScholesParams(sigma=0.10)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            cls.net = FLRatchetQVIPINN(
                dim=4, contract=cls.contract, device="cpu", hidden_dim=8, num_layers=2
            )

    def fd(self, glwb):
        return FD2DRatchetSolver(
            self.contract, self.bs, n_w=121, n_a=61, n_tau=12,
            mortality_age_x0=65.0, glwb_mode=glwb,
        ).solve()

    def test_residual_nodes_cap_and_tail(self):
        w = torch.tensor([0., .25, .9, 1.5, 3.], dtype=torch.float64)
        a = torch.tensor([0., .4, 1., 2.], dtype=w.dtype)
        ref = _impulse_reference(w[:, None], a, self.contract)
        values = ref + .1*w[:, None] + .3*a
        self.assertTrue(torch.equal(ref[:, 0], w))
        slope = .87

        def probe(fn, *args, **kwargs):
            x, y = torch.meshgrid(torch.cat((w, w.new_tensor([.6, 3.5, 4.]))),
                                  torch.cat((a, a.new_tensor([.75]))), indexing="ij")
            got = fn(x, y, 0)
            end = x.clamp_max(w[-1])
            expected = (_impulse_reference(end, y, self.contract) + .1*end + .3*y
                        + slope*(x - end))
            torch.testing.assert_close(got, expected, atol=1e-11, rtol=0.)
            torch.testing.assert_close(got[:len(w), :len(a)], values, atol=1e-11, rtol=0.)
            torch.testing.assert_close(2*(got[-1] - got[-2]), torch.full_like(y[0], slope),
                                       atol=1e-9, rtol=0.)
            return (got,)

        with patch("pinnsurance.solvers.ratchet_dual.apply_ratchet_impulse_operator", probe):
            _impulse(values[None], w, a, w, a, self.contract, slope, reference=ref)

    def test_hedge_switches(self):
        args = dict(device="cpu", n_outer=8, n_w=9, n_a=7, n_gamma=6, substeps_per_year=4)
        default = compute_ratchet_dual_upper_bound(self.net, 4, **args)
        off = compute_ratchet_dual_upper_bound(
            self.net, 4, **args, use_mixed_innovations=False, use_exact_terminal_hedge=False,
            use_residual_interp=False, strict_finite=False,
        )
        torch.testing.assert_close(default["pathwise_bounds"], off["pathwise_bounds"],
                                   atol=1e-12, rtol=0.)
        full = compute_ratchet_dual_upper_bound(
            self.net, 4, **args, use_mixed_innovations=True, use_exact_terminal_hedge=True,
            use_residual_interp=True, strict_finite=True, ratchet_cap=1.1,
        )
        self.assertEqual(full["nonfinite_greek_count"], 0)
        for flag in ("use_residual_interp", "use_exact_terminal_hedge"):
            with self.assertRaisesRegex(ValueError, "GLWB"):
                compute_ratchet_dual_upper_bound(self.net, 4, glwb_mode=True, **{flag: True})
        for v in (.04, 0.):
            result = compute_ratchet_dual_upper_bound(
                self.net, 4, contract=GMWBContract(maturity=1., n_periods=1),
                params=HestonHWParams(v0=v), mortality_age_x0=None, device="cpu",
                n_outer=128, substeps_per_year=1, use_exact_terminal_hedge=True,
            )
            bounds = result["pathwise_bounds"]
            self.assertLess(bounds.max() - bounds.min(), 1e-10)

    def test_antithetic_accounting(self):
        def policy(k, w, a):
            return .1*a, w > 1.6

        args = (policy, 2, self.contract, self.bs)
        with self.assertRaisesRegex(ValueError, "even"):
            evaluate_ratchet_policy_oos_cv(*args, n_paths=5, batch_size=4, device="cpu")
        for size in (1, 2):
            result = evaluate_ratchet_policy_oos_cv(
                *args, n_paths=2, batch_size=size, device="cpu", rich_controls=True)
            self.assertTrue(math.isnan(result["std_err"]))
            self.assertEqual(len(result["cv_mean"]), 7)
        for size in (4, 5):
            result = evaluate_ratchet_policy_oos_cv(*args, n_paths=10, batch_size=size, device="cpu")
            if size == 4:
                baseline = result["price"]
            else:
                self.assertEqual(result["price"], baseline)

    def test_martingale(self):
        for dim, model, params in [(2, self.fd(False), self.bs), (4, self.net, self.net.market_params)]:
            with self.subTest(dim=dim):
                outer = simulate_paths(
                    dim, 128, self.contract, params, substeps_per_year=24,
                    seed=2026, device="cpu", dtype=torch.float64, antithetic=False,
                    mortality_age_x0=65.0, return_full_paths=True,
                )
                increments = _outer_increments(
                    dim, params, 6, 128, 2, 2026, False, torch.device("cpu"), outer["dt_sub"]
                )
                grid = torch.tensor([0.95, 1.1], dtype=torch.float64)
                penalty = _ratchet_ito_penalty(
                    model, self.contract, params, None, 65.0, outer, increments,
                    2, slice(None), grid, grid, 512,
                )
                z = penalty.mean(0).abs() * math.sqrt(128) / penalty.std(0)
                self.assertLess(z.max().item(), 3.0)

    def test_fd_bounds(self):
        for glwb in (False, True):
            with self.subTest(glwb=glwb):
                model = self.fd(glwb)
                result = compute_ratchet_dual_upper_bound(
                    model, 2, glwb_mode=glwb, device="cpu", n_outer=64,
                    n_w=71, n_a=41, n_gamma=13, substeps_per_year=24, outer_chunk=32,
                )
                fd = model.price_at_inception()
                ub, se = result["upper_bound"], result["std_err"]
                self.assertGreaterEqual(ub, fd - 3 * se)
                self.assertLess(se * 10000, 15)
                self.assertLess(abs(ub - fd) * 10000, 15)
                self.assertEqual(result["method_used"], "ito")
                self.assertEqual(result["n_inner"], 0)
                pairs = result["pathwise_bounds"].reshape(2, -1).mean(0)
                self.assertAlmostEqual(se, pairs.std(ddof=1) / math.sqrt(len(pairs)))
                self.assertAlmostEqual(result["ci95_high"], ub + 1.96 * se)

    def test_three_period_chunking(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(905)
            model = FLRatchetQVIPINN(
                dim=2, contract=GMWBContract(maturity=1.5, n_periods=3),
                hidden_dim=8, num_layers=2, glwb_mode=True, ratchet_cap=1.1, device="cpu",
            )
        options = dict(
            n_outer=5, n_w=9, n_a=7, n_gamma=6, substeps_per_year=4,
            glwb_mode=True, ratchet_cap=1.1, device="cpu", refine_steps=1,
        )
        full = compute_ratchet_dual_upper_bound(model, 2, **options, outer_chunk=5)
        split = compute_ratchet_dual_upper_bound(
            model, 2, **options, outer_chunk=3, val_batch_size=97
        )
        torch.testing.assert_close(full["pathwise_bounds"], split["pathwise_bounds"])

    def test_cross_fitted_controls(self):
        def policy(k, w, a, *factors):
            return .15 * a, w > 1.6

        contract = GMWBContract(maturity=2., n_periods=2)
        for dim, p in ((2, BlackScholesParams()), (4, HestonHWParams())):
            for glwb in (False, True):
                args = (policy, dim, contract, p)
                opts = dict(glwb_mode=glwb, ratchet_cap=1.08, n_paths=2048,
                            substeps_per_year=4, device="cpu")
                raw = evaluate_ratchet_policy_oos(*args, **opts)
                cv = evaluate_ratchet_policy_oos_cv(*args, **opts)
                self.assertAlmostEqual(raw["price"], cv["raw_price"], places=14)
                self.assertAlmostEqual(raw["std_err"], cv["raw_std_err"], places=14)
                self.assertEqual(raw["regime_fractions"], cv["regime_fractions"])
                self.assertLess(abs(cv["price"] - raw["price"]), 3 * raw["std_err"])
                self.assertGreater(cv["variance_reduction_factor"], 2.)
                self.assertEqual(len(cv["cv_mean"]), 3)
                for mean, se in zip(cv["cv_mean"], cv["cv_std_err"]):
                    self.assertLess(abs(mean), 3 * se)
        plain = evaluate_ratchet_policy_oos_cv(
            policy, 2, contract, self.bs, enable_ratchet=False, n_paths=63, batch_size=21,
            substeps_per_year=2, antithetic=False, control_variate=False, device="cpu",
        )
        self.assertEqual(plain["price"], plain["raw_price"])
        self.assertEqual(len(plain["cv_mean"]), 2)

    def test_heston_hw_oos(self):
        result = compute_ratchet_dual_upper_bound(
            self.net, 4, device="cpu", n_outer=32, n_w=35, n_a=21,
            n_gamma=9, substeps_per_year=12, outer_chunk=16,
        )
        oos = evaluate_ratchet_policy_oos(
            self.net.policy_fn, 4, self.contract, self.net.market_params,
            n_paths=128, device="cpu", substeps_per_year=12,
        )
        combined = math.hypot(result["std_err"], oos["std_err"])
        self.assertGreaterEqual(result["upper_bound"], oos["price"] - 3 * combined)


if __name__ == "__main__":
    unittest.main()

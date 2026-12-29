import math
import unittest

import numpy as np
import torch

from pinnsurance.models.pino import GMWBPINO
from pinnsurance.models.pino_v4 import FLParametricPINO
from pinnsurance.solvers.dual_bounds import _is_gmwb_pino, compute_dual_upper_bound
from pinnsurance.solvers.pino_certificate import (
    FixedParamPINOAdapter, certify_pino_contract, certify_pino_lhs_suite,
    format_pino_certificate_markdown,
)
from pinnsurance.specs import GMWBContract, HestonHWParams


CONTRACT = GMWBContract(maturity=2., n_periods=2)
PSI = [.015, .1, .1, 65., -.7]
SMALL = dict(n_oos=128, n_outer=32, n_w=13, n_a=7, substeps_per_year=3,
             lsm_n_reg=128, device="cpu")


class AnalyticOperator:
    contract = CONTRACT

    def eval_value(self, t, w, a, v, r, psi, *, side):
        return w * torch.exp(-psi[0] * (2 - t)) + .1 * v - .2 * r + (side == "minus") * psi[1]

    def eval_value_and_greeks(self, t, w, a, v, r, psi, *, side):
        value = self.eval_value(t, w, a, v, r, psi, side=side)
        z = torch.zeros_like(w)
        return dict(V=value, delta=z + torch.exp(-psi[0] * (2 - t)),
                    gamma=z, vega_v=z + .1, rho=z - .2)

    def policy_fn(self, k, w, a, v, r, psi):
        return a.clamp_max(psi[1]), torch.zeros_like(w, dtype=torch.bool)


class TestCertificate(unittest.TestCase):
    def check_certificate(self, row):
        self.assertEqual(row["dual_method_used"], "ito")
        self.assertEqual(row["n_inner"], 0)
        self.assertAlmostEqual(row["gap_se"], math.hypot(row["lb_se"], row["ub_se"]))
        self.assertLessEqual(row["lb_mean"], row["ub_mean"] + 3 * row["gap_se"])
        self.assertGreater(row["variance_reduction_factor"], 1)
        self.assertAlmostEqual(row["lb_95"], row["lb_mean"] - 1.96 * row["lb_se"])
        self.assertAlmostEqual(row["ub_95"], row["ub_mean"] + 1.96 * row["ub_se"])
        self.assertEqual(row["point_in_interval"], row["lb_95"] <= row["pino_point"] <= row["ub_95"])
        for key in ("psi", "lb_mean", "lb_se", "lb_95", "ub_mean", "ub_se", "ub_95",
                    "mean_gap_bps", "ci95_gap_bps", "gap_bps", "pinn_price", "price_inside_ci95"):
            self.assertIsNotNone(row[key], key)
        self.assertAlmostEqual(row["mean_gap_bps"], 1e4 * (row["ub_mean"] - row["lb_mean"]), places=8)
        self.assertAlmostEqual(row["ci95_gap_bps"], 1e4 * (row["ub_95"] - row["lb_95"]), places=8)
        self.assertEqual(row["gap_bps"], row["mean_gap_bps"])  # legacy meaning in this module
        self.assertEqual((row["pinn_price"], row["price_inside_ci95"]),
                         (row["pino_point"], row["point_in_interval"]))
        self.assertTrue(row["use_mixed_innovations"] and row["use_exact_terminal_hedge"])
        self.assertEqual((row["n_outer"], row["n_w"], row["n_a"]), (32, 13, 7))
        self.assertEqual((row["substeps_per_year"], row["nonfinite_greek_count"]), (3, 0))

    def test_native(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            model = GMWBPINO(contract=CONTRACT, hidden_dim=8, branch_hidden=8,
                             num_layers=2, device="cpu")
        adapter = FixedParamPINOAdapter(model, PSI, CONTRACT, HestonHWParams())
        self.assertFalse(_is_gmwb_pino(adapter))
        args = (1., .8, 1., .04, .03)
        for side, t in (("minus", .999996), ("plus", 1.)):
            self.assertAlmostEqual(float(adapter.eval_value(*args, side=side)),
                                   model.eval_value(t, *args[1:], PSI), places=5)
        row = certify_pino_contract(model, PSI, **SMALL)
        self.check_certificate(row)
        self.assertAlmostEqual(row["pino_minus_lsm_policy_bps"],
                               1e4 * (row["lb_mean"] - row["lsm_oos"]["price"]))
        self.assertIn("95% interval", format_pino_certificate_markdown(row))

    def test_forward_laplacian(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            model = FLParametricPINO(contract=CONTRACT, hidden_dim=8, num_layers=2, device="cpu")
        row = certify_pino_contract(model, PSI, run_lsm=False, refine_steps=1,
                                    outer_chunk=4, val_batch_size=512, **SMALL)
        self.check_certificate(row)
        self.assertAlmostEqual(row["pino_point"], model.price_at_inception(PSI))

    def test_fixed_params_exact_anniversary_and_nested(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            model = FLParametricPINO(contract=CONTRACT, hidden_dim=8, num_layers=2, device="cpu")
        adapter = FixedParamPINOAdapter(model, PSI, CONTRACT, HestonHWParams(), refine_steps=1)
        w = np.array([.912345678901, .83, .65])
        dates = np.array([1., .6, 2.])
        actual = adapter.eval_value(dates, w, .9, .04, .03, side="minus")
        self.assertIsInstance(actual, np.ndarray)
        state, psi, _ = model._ingest(None, w[:1], .9, .04, .03, PSI)
        state["tau"] = torch.zeros_like(state["w"])
        expected = model._value_period(1, state, psi)
        self.assertAlmostEqual(actual[0], expected.item(), places=13)
        np.testing.assert_allclose(actual[1:], model.eval_value(dates[1:], w[1:], .9, .04, .03, PSI))
        self.assertIsInstance(adapter.eval_value_and_greeks(1., w, .9, .04, .03)["V"], np.ndarray)
        self.assertIsInstance(adapter.eval_value(1., .9, .9, .04, .03, side="minus"), float)
        result = compute_dual_upper_bound(
            model, 4, method="nested_mc", n_outer=4, n_inner=4, n_w=9, n_a=5,
            n_gamma=9, substeps_per_year=2, device="cpu",
        )
        self.assertTrue(math.isfinite(result["upper_bound"]))

    def test_analytic_suite(self):
        model = AnalyticOperator()
        adapter = FixedParamPINOAdapter(model, PSI, CONTRACT, HestonHWParams())
        args = (1., torch.ones(2, dtype=torch.float64), 1., .04, .03)
        minus = adapter.eval_value(*args, side="minus")
        plus = adapter.eval_value_and_greeks(*args, side="plus")
        torch.testing.assert_close(minus, plus["V"] + PSI[1])
        self.assertEqual(set(plus), {"V", "delta", "gamma", "vega_v", "rho"})
        report = certify_pino_lhs_suite(model, [PSI, [.02, .08, .12, 70., -.5]],
                                        run_lsm=False, checkpoint_sha256="ab" * 32, **SMALL)
        self.assertEqual(report["n_contracts"], 2)
        self.assertEqual({row["checkpoint_sha256"] for row in report["rows"]}, {"ab" * 32})
        for key in ("mean_gap_bps", "ci95_gap_bps"):
            self.assertAlmostEqual(report[key], sum(row[key] for row in report["rows"]) / 2)
        for row in report["rows"]:
            self.check_certificate(row)
            self.assertAlmostEqual(row["pino_point"], math.exp(-2 * row["psi"][0]) - .002)
            self.assertIsNone(row["pino_minus_lsm_policy_bps"])
        md = format_pino_certificate_markdown(report)
        self.assertEqual(md.count("| ito |"), 2)
        self.assertNotIn("None", md)
        self.assertEqual({line.count("|") for line in md.splitlines() if line.startswith("|")}, {12})
        for text in ("Mean gap (bps)", "95% gap (bps)", "sampling-only numerical primal–dual"):
            self.assertIn(text, md)
        for row in report["rows"]:
            self.assertIn(f"| {row['mean_gap_bps']:.2f} | {row['ci95_gap_bps']:.2f} |", md)


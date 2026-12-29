"""CPU end-to-end checks of the v4 pipeline through the package namespaces."""

import importlib
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pinnsurance.analysis import extract_surrender_boundary, solve_fair_fee_newton
from pinnsurance.benchmarks import (
    format_ifrs17_markdown,
    generate_solvency2_scenarios_qmc,
    run_ifrs17_vfa_valuation,
    run_solvency2_importance_sampling_scr,
)
from pinnsurance.calibration import TimeDependentHW1F, ZeroCurve, hw1f_zcb_price
from pinnsurance.hedging import run_second_order_hedging_backtest
from pinnsurance.models import (
    FLParametricPINO,
    FLRatchetQVIPINN,
    HWGompertzPutBaseline,
    polish_pino_on_policy_trajectories,
)
from pinnsurance.solvers import (
    FixedParamPINOAdapter,
    certify_pino_contract,
    compute_ratchet_dual_upper_bound,
    evaluate_ratchet_policy_oos_cv,
)
from pinnsurance.specs import GMWBContract, PINOParamRanges

PACKAGES = ("models", "solvers", "hedging", "calibration", "analysis", "benchmarks")
CONTRACT = GMWBContract(maturity=2., n_periods=2)
PSI = [.0175, .10, .10, 65., -.70]


class NamespaceTests(unittest.TestCase):
    def test_exports_and_import_order(self):
        """Import each package first in turn, so any cycle fails in some order."""
        for package in PACKAGES:
            others = {name: mod for name, mod in sys.modules.items()
                      if name.split(".")[0] != "pinnsurance"}
            with self.subTest(package=package), patch.dict(sys.modules, others, clear=True):
                module = importlib.import_module(f"pinnsurance.{package}")
                self.assertEqual(module.__all__, sorted(set(module.__all__)))
                for name in module.__all__:
                    self.assertTrue(callable(getattr(module, name)), name)


class ParametricPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        curve = ZeroCurve.from_zero_rates([0, 1, 2, 5], [.035, .033, .031, .03])
        cls.rates = TimeDependentHW1F(curve, .4, .012)
        cls.params = cls.rates.to_hhw_params(horizon=CONTRACT.maturity)
        with torch.random.fork_rng(devices=[]):
            trained = FLParametricPINO(
                contract=CONTRACT, hhw_params=cls.params, hidden_dim=8, num_layers=2,
                device="cpu", baseline_mode="hw_gompertz",
                param_ranges=PINOParamRanges(kappa=(0., .20)),
            )
            cls.history = trained.fit(
                first_period_steps=4, n_pde=64, n_term=64, n_bc=16, n_gamma=9,
                w_no_arb=1., n_no_arb=8, refine_steps=3, log_every=0,
            )
            cls.polish = polish_pino_on_policy_trajectories(
                trained, n_paths=64, polish_steps=2, n_pde=64, n_term=64, n_bc=16,
                n_gamma=9, w_no_arb=1., n_no_arb=8, refine_steps=3,
            )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pino.pt"
            trained.save(path)
            cls.model = FLParametricPINO.load(path, device="cpu")
        cls.trained = trained

    def test_curve_projection(self):
        p, T = self.params, CONTRACT.maturity
        self.assertAlmostEqual(p.r0, .035)
        self.assertAlmostEqual(hw1f_zcb_price(p.r0, p.kappa_r, p.theta_r, p.sigma_r, 0., T),
                               self.rates.curve.discount(T), places=12)

    def test_training_and_polish(self):
        for k in (1, 2):
            fit, polish = self.history["periods"][k], self.polish["periods"][k]
            self.assertLess(fit["val_loss_final"], fit["val_loss_initial"])
            self.assertLessEqual(polish["after_loss"], polish["before_loss"])
            self.assertEqual({fit["jacobian"], polish["jacobian"]}, {"layerwise"})
        self.assertTrue(any(row["accepted"] for row in self.polish["periods"].values()))

    def test_checkpoint_restores_baseline(self):
        self.assertEqual(self.model.baseline_mode, "hw_gompertz")
        self.assertIsInstance(self.model.baseline_fn, HWGompertzPutBaseline)
        self.assertEqual(self.model.hhw_params, self.params)
        state = (np.array([0., .5, 1.5]), np.array([.8, 1., 1.2]), .9, .05, .02, PSI)
        expected = self.trained.eval_value_and_greeks(*state)
        for name, value in self.model.eval_value_and_greeks(*state).items():
            np.testing.assert_array_equal(value, expected[name])

    def test_certificate(self):
        row = certify_pino_contract(
            self.model, PSI, n_oos=512, n_outer=16, n_w=13, n_a=7, substeps_per_year=4,
            run_lsm=False, refine_steps=1,
        )
        self.assertEqual((row["dual_method_used"], row["n_inner"]), ("ito", 0))
        self.assertGreater(row["variance_reduction_factor"], 1.)
        self.assertLessEqual(row["lb_mean"], row["ub_mean"] + 3 * row["gap_se"])
        self.assertAlmostEqual(row["pino_point"], self.model.price_at_inception(PSI), places=12)

    def test_fair_fee_and_implicit_derivative(self):
        alpha, g, *rest = PSI
        target = self.model.price_at_inception(PSI)

        def solve(guarantee):
            result = solve_fair_fee_newton(self.model, guarantee, *rest, target_value=target,
                                           tol=1e-12)
            self.assertTrue(result["converged"])
            return result

        fair = solve(g)
        self.assertAlmostEqual(fair["alpha_star"], alpha, places=9)
        self.assertLess(fair["dV_dalpha"], 0.)
        h = 1e-4
        slope = (solve(g + h)["alpha_star"] - solve(g - h)["alpha_star"]) / (2 * h)
        self.assertAlmostEqual(fair["ift_sensitivities"]["g"], slope, delta=1e-5)

    def test_surrender_boundary(self):
        # Surrender pays only when its penalty is below the last year's fee.
        psi = [.03, .10, 0., 65., -.70]
        alpha, g, penalty, age, rho = psi
        contract = replace(CONTRACT, fee_rate=alpha, guaranteed_rate=g, surrender_penalty=penalty)
        params = replace(self.params, mortality_age_x0=age, rho_sv=rho)
        adapter = FixedParamPINOAdapter(self.model, psi, contract, params)
        result = extract_surrender_boundary(adapter, 1, [.5, .8, 1.], v=.04, r=.03, n_scan=33)
        self.assertTrue(result["found"].all())
        self.assertLess(abs(result["residual"]).max(), 1e-6)
        self.assertTrue((np.diff(result["w_surr"]) > 0).all())
        for scale, expected in ((.98, False), (1.02, True)):
            _, surrender = adapter.policy_fn(1, scale * result["w_surr"], result["a_grid"], .04, .03)
            np.testing.assert_array_equal(surrender, expected)

    def test_second_order_hedge(self):
        result = run_second_order_hedging_backtest(
            self.model, psi=PSI, n_paths=32, substeps_per_year=4, tc_bps=5., band_scale=.1,
            compute_fl_cross_greeks=True,
        )
        self.assertLess(result["max_conservation_err_bps"], 1e-8)
        base, hedge = (s["summary"] for s in result["strategies"].values())
        self.assertLess(hedge["mean_abs_residual_gamma"], base["mean_abs_residual_gamma"])
        for summary in (base, hedge):
            for greek in ("vanna", "volga"):
                self.assertGreater(summary[f"mean_abs_residual_{greek}"], 0.)

    def test_solvency_and_ifrs(self):
        options = dict(contract=CONTRACT, hhw_params=self.params, n_policies=12,
                       n_scenarios=256, n_replicates=2, device="cpu")
        fast, full = (run_solvency2_importance_sampling_scr(self.model, **options, fast_fp32=f)
                      for f in (True, False))
        for key in ("var_995", "es_995"):
            np.testing.assert_allclose(fast["scr_metrics"][key], full["scr_metrics"][key], rtol=1e-4)
        self.assertGreaterEqual(fast["scr_metrics"]["es_995"], fast["scr_metrics"]["var_995"])
        self.assertGreater(fast["scr_metrics"]["var_995"], 0.)

        psi = self.model.param_ranges.sample_uniform(12, seed=3)
        policies = dict(w0=np.ones(12), a0=np.ones(12), psi=psi)
        scenarios = generate_solvency2_scenarios_qmc(64, self.params)
        report = run_ifrs17_vfa_valuation(self.model, policies, scenarios, horizon_years=2)
        premium = 12 * CONTRACT.a0
        self.assertAlmostEqual(report["premium"], premium)
        self.assertAlmostEqual(report["bel"] + report["ra"] + report["csm"],
                               premium + report["loss_component"], places=8)
        self.assertGreater(report["ra"], 0.)
        self.assertEqual(sum(row["n_policies"] for row in report["cohorts"]), 12)
        self.assertAlmostEqual(report["csm_amortization_summary"]["final_closing_csm"], 0.)
        self.assertIn("Contractual Service Margin", format_ifrs17_markdown(report))


class RatchetPipelineTests(unittest.TestCase):
    def test_train_price_and_bound(self):
        with torch.random.fork_rng(devices=[]):
            model = FLRatchetQVIPINN(
                dim=4, contract=CONTRACT, hidden_dim=8, num_layers=2, arch="rwf_mlp",
                enable_ratchet=True, device="cpu",
            )
            history = model.fit(first_period_steps=4, n_pde=64, n_term=64, n_bc=16, n_gamma=9,
                                w_no_arb=1., refine_steps=3, log_every=0)
        for row in history["periods"].values():
            self.assertLess(row["val_loss_final"], row["val_loss_initial"])
            self.assertEqual(row["jacobian"], "layerwise")
        lower = evaluate_ratchet_policy_oos_cv(
            model.policy_fn, 4, CONTRACT, model.market_params, n_paths=512,
            substeps_per_year=4, device="cpu", control_variate=True,
        )
        upper = compute_ratchet_dual_upper_bound(
            model, 4, n_outer=16, n_w=15, n_a=9, n_gamma=9, substeps_per_year=4,
            device="cpu", refine_steps=1,
        )
        self.assertGreater(lower["variance_reduction_factor"], 1.)
        self.assertEqual((upper["method_used"], upper["n_inner"]), ("ito", 0))
        self.assertLessEqual(lower["price"], upper["upper_bound"]
                             + 3 * math.hypot(lower["std_err"], upper["std_err"]))


if __name__ == "__main__":
    unittest.main()

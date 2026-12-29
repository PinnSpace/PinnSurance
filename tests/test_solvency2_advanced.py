"""CPU unit tests for streaming, 1-year forward BOF, and risk-attribution Solvency II engines."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from scipy.integrate import quad
from scipy.stats import t

from pinnsurance.benchmarks.solvency2 import (
    _sobol_shocks,
    _weighted_scr,
    generate_solvency2_scenarios,
    generate_solvency2_scenarios_qmc,
    run_solvency2_importance_sampling_scr,
    run_solvency2_1yr_forward,
    run_solvency2_benchmark,
    run_solvency2_risk_attribution,
    run_solvency2_streaming,
)
from pinnsurance.models.pino import GMWBPINO
from pinnsurance.models.pino_v4 import FLParametricPINO
from pinnsurance.specs import (
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    PINOParamRanges,
)


class _DummyPINO:
    """Analytical duck-typed PINO stub matching the solvency2 portfolio-scenario contract."""

    def price_portfolio_scenarios(
        self,
        policies: dict[str, np.ndarray],
        scenarios: dict[str, np.ndarray],
        batch_size: int = 100_000,
        compute_greeks: bool = False,
        use_amp: bool = False,
    ) -> dict[str, np.ndarray]:
        del batch_size, compute_greeks, use_amp
        w0 = np.asarray(policies["w0"], dtype=np.float64)[None, :]
        a0 = np.asarray(policies["a0"], dtype=np.float64)[None, :]
        g = np.asarray(policies["g"], dtype=np.float64)[None, :]
        alpha = np.asarray(policies["alpha"], dtype=np.float64)[None, :]
        x0 = np.asarray(policies["x0"], dtype=np.float64)[None, :]

        s_mult = np.asarray(scenarios["s_mult"], dtype=np.float64)[:, None]
        v = np.asarray(scenarios["v"], dtype=np.float64)[:, None]
        r = np.asarray(scenarios["r"], dtype=np.float64)[:, None]

        w_shock = w0 * s_mult
        put_floor = 0.45 * np.maximum(a0 - w_shock, 0.0) + 0.15 * np.exp(-2.0 * w_shock) * a0
        # Younger x0 implies longer life expectancy and higher guarantee value.
        longevity_term = 0.002 * (75.0 - x0) * a0
        prices = (
            0.85 * w_shock
            + put_floor
            + longevity_term
            + 1.2 * v * a0
            - 2.5 * r * a0
            + 0.5 * g
            - 0.8 * alpha
        )
        return {"prices": prices}


class _LinearWPinoWithPeriodK:
    """Linear V = w dummy PINO recording period_k calls for zero-leak verification."""

    def __init__(self) -> None:
        self.called_period_ks: list[int] = []

    def price_portfolio_scenarios(
        self,
        policies: dict[str, np.ndarray],
        scenarios: dict[str, np.ndarray],
        batch_size: int = 100_000,
        compute_greeks: bool = False,
        use_amp: bool = False,
        period_k: int = 1,
    ) -> dict[str, np.ndarray]:
        del batch_size, compute_greeks, use_amp
        self.called_period_ks.append(int(period_k))
        w0 = np.asarray(policies["w0"], dtype=np.float64)[None, :]
        s_mult = np.asarray(scenarios["s_mult"], dtype=np.float64)[:, None]
        return {"prices": w0 * s_mult}


class _LinearWPinoLegacyStub:
    """Linear V = w legacy stub without period_k or eval_value."""

    def price_portfolio_scenarios(
        self,
        policies: dict[str, np.ndarray],
        scenarios: dict[str, np.ndarray],
        batch_size: int = 100_000,
        compute_greeks: bool = False,
        use_amp: bool = False,
    ) -> dict[str, np.ndarray]:
        del batch_size, compute_greeks, use_amp
        w0 = np.asarray(policies["w0"], dtype=np.float64)[None, :]
        s_mult = np.asarray(scenarios["s_mult"], dtype=np.float64)[:, None]
        return {"prices": w0 * s_mult}


class _GuaranteeEvalPINO:
    """Duck-typed PINO stub implementing both price_portfolio_scenarios and eval_value."""

    def _formula(
        self,
        w: np.ndarray,
        a: np.ndarray,
        v: np.ndarray,
        r: np.ndarray,
        psi: np.ndarray,
    ) -> np.ndarray:
        alpha = psi[..., 0]
        g = psi[..., 1]
        put_floor = 0.55 * np.maximum(a - w, 0.0) + 0.12 * np.exp(-1.5 * w) * a
        return 0.88 * w + put_floor + 0.8 * v * a - 1.5 * r * a + 0.4 * g * a - 0.5 * alpha * w

    def price_portfolio_scenarios(
        self,
        policies: dict[str, np.ndarray],
        scenarios: dict[str, np.ndarray],
        batch_size: int = 100_000,
        compute_greeks: bool = False,
        use_amp: bool = False,
        period_k: int = 1,
    ) -> dict[str, np.ndarray]:
        del batch_size, compute_greeks, use_amp, period_k
        w = np.asarray(policies["w0"], dtype=np.float64)[None, :] * np.asarray(
            scenarios["s_mult"], dtype=np.float64
        )[:, None]
        a = np.broadcast_to(np.asarray(policies["a0"], dtype=np.float64)[None, :], w.shape)
        v = np.broadcast_to(np.asarray(scenarios["v"], dtype=np.float64)[:, None], w.shape)
        r = np.broadcast_to(np.asarray(scenarios["r"], dtype=np.float64)[:, None], w.shape)
        psi = np.broadcast_to(np.asarray(policies["psi"], dtype=np.float64)[None, :, :], (*w.shape, 5))
        return {"prices": self._formula(w, a, v, r, psi)}

    def eval_value(self, t, w, a, v, r, psi):
        del t
        w_np = w.detach().cpu().numpy() if hasattr(w, "detach") else np.asarray(w, dtype=np.float64)
        a_np = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a, dtype=np.float64)
        v_np = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float64)
        r_np = r.detach().cpu().numpy() if hasattr(r, "detach") else np.asarray(r, dtype=np.float64)
        psi_np = psi.detach().cpu().numpy() if hasattr(psi, "detach") else np.asarray(psi, dtype=np.float64)
        return self._formula(w_np, a_np, v_np, r_np, psi_np)


class TestSolvency2Advanced(unittest.TestCase):
    def test_fl_precision_modes(self):
        c = GMWBContract(maturity=2., n_periods=2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = FLParametricPINO(contract=c, hidden_dim=8, num_layers=2, device="cpu")
        weights = {key: val.clone() for key, val in model.period_nets.state_dict().items()}
        opts = dict(contract=c, n_policies=12, n_scenarios=64, batch_size=127, device="cpu")
        for engine, args in (
            (run_solvency2_streaming, dict(n_bootstrap=4, scenario_chunk_size=17)),
            (run_solvency2_importance_sampling_scr, dict(n_replicates=2)),
            (run_solvency2_1yr_forward, dict(n_bootstrap=4, substeps_per_year=3)),
            (run_solvency2_risk_attribution, dict(n_bootstrap=4)),
            (run_solvency2_benchmark, {}),
        ):
            with self.subTest(engine=engine.__name__):
                ref, fast = (engine(model, **opts, **args, fast_fp32=f) for f in (False, True))
                key = "combined" if engine is run_solvency2_risk_attribution else "scr_metrics"
                np.testing.assert_allclose(fast[key]["var_995"], ref[key]["var_995"],
                                           rtol=1e-4, atol=0.)
                if engine is run_solvency2_importance_sampling_scr:
                    self.assertGreater(fast["elapsed_sec"], 0.)
                    self.assertAlmostEqual(fast["throughput_val_per_sec"],
                                           fast["total_valuations"] / fast["elapsed_sec"])
                    for pct, metric in (("scr_pct_of_aum", "var_995"), ("es_995_pct_of_aum", "es_995")):
                        self.assertAlmostEqual(fast[key][pct], 100 * fast[key][metric] / fast["base_fund_aum"])
                torch.testing.assert_close(model.period_nets.state_dict(), weights, rtol=0, atol=0)

    def test_streaming_parity_and_convergence_curve(self) -> None:
        pino = _DummyPINO()
        contract = GMWBContract(maturity=4.0, n_periods=4)
        hhw = HestonHWParams()

        ref = run_solvency2_benchmark(
            pino_model=pino,
            contract=contract,
            hhw_params=hhw,
            n_policies=80,
            n_scenarios=150,
            batch_size=1_000,
            compute_greeks_timing=False,
            seed=2026,
            device="cpu",
        )
        stream = run_solvency2_streaming(
            pino_model=pino,
            contract=contract,
            hhw_params=hhw,
            n_policies=80,
            n_scenarios=150,
            scenario_chunk_size=37,
            batch_size=1_000,
            seed=2026,
            device="cpu",
            convergence_checkpoints=(25, 50, 100, 500),
        )

        self.assertEqual(stream["n_policies"], 80)
        self.assertEqual(stream["n_scenarios"], 150)
        self.assertEqual(stream["total_valuations"], 80 * 150)
        np.testing.assert_allclose(
            stream["scenario_losses"], ref["scenario_losses"], rtol=0.0, atol=1e-10
        )
        for key, ref_val in ref["scr_metrics"].items():
            self.assertAlmostEqual(float(stream["scr_metrics"][key]), float(ref_val), places=10)

        curve = stream["convergence_curve"]
        self.assertEqual([pt["n_scenarios"] for pt in curve], [25, 50, 100, 150])
        for pt in curve:
            for field in ("var_995", "cvar_995", "cvar_99", "bootstrap_var_995_se", "scr_pct_of_aum"):
                self.assertTrue(np.isfinite(float(pt[field])), msg=f"Non-finite {field} in {pt}")
        self.assertAlmostEqual(curve[-1]["var_995"], stream["scr_metrics"]["var_995"], places=12)

    def test_1yr_forward_zero_leak_identity(self) -> None:
        contract = GMWBContract(maturity=4.0, n_periods=4, fee_rate=0.0)
        hhw = HestonHWParams()
        zero_guar_ranges = PINOParamRanges(
            alpha=(0.0, 0.0),
            g=(0.0, 0.0),
            kappa=(1.0, 1.0),
            x0=(65.0, 65.0),
            rho_sv=(-0.7, -0.7),
        )

        stub_pk = _LinearWPinoWithPeriodK()
        res_kinks = run_solvency2_1yr_forward(
            pino_model=stub_pk,
            contract=contract,
            hhw_params=hhw,
            n_policies=40,
            n_scenarios=30,
            substeps_per_year=12,
            batch_size=500,
            action_mode="kinks",
            seed=2026,
            device="cpu",
            ranges=zero_guar_ranges,
        )
        self.assertIn(1, stub_pk.called_period_ks)
        self.assertIn(2, stub_pk.called_period_ks)
        self.assertLess(float(np.max(np.abs(res_kinks["scenario_losses"]))), 1e-10)
        self.assertAlmostEqual(res_kinks["base_net_guarantee_liability"], 0.0, places=12)
        self.assertAlmostEqual(res_kinks["surrender_fraction"], 0.0, places=12)

        stub_legacy = _LinearWPinoLegacyStub()
        res_grid = run_solvency2_1yr_forward(
            pino_model=stub_legacy,
            contract=contract,
            hhw_params=hhw,
            n_policies=30,
            n_scenarios=20,
            substeps_per_year=12,
            batch_size=500,
            n_gamma=11,
            action_mode="grid",
            seed=77,
            device="cpu",
            ranges=zero_guar_ranges,
        )
        self.assertLess(float(np.max(np.abs(res_grid["scenario_losses"]))), 1e-10)

    def test_1yr_forward_positive_guarantee_sanity(self) -> None:
        pino = _GuaranteeEvalPINO()
        contract = GMWBContract(maturity=4.0, n_periods=4)
        hhw = HestonHWParams()

        res = run_solvency2_1yr_forward(
            pino_model=pino,
            contract=contract,
            hhw_params=hhw,
            n_policies=60,
            n_scenarios=100,
            substeps_per_year=12,
            batch_size=2_000,
            action_mode="kinks",
            seed=2026,
            device="cpu",
        )
        self.assertEqual(res["n_policies"], 60)
        self.assertEqual(res["n_scenarios"], 100)
        self.assertEqual(res["total_valuations"], 60 * 100 * 4)
        self.assertEqual(res["action_mode"], "kinks")
        self.assertEqual(
            res["stress_horizon_label"],
            "Full 1-year forward-evolved BOF (t=0 -> t=1 with Period-2 optimal control & mortality)",
        )
        self.assertLess(res["loss_s_mult_corr"], -0.5)
        self.assertGreater(res["scr_metrics"]["var_995"], 0.0)
        self.assertGreaterEqual(res["scr_metrics"]["cvar_995"], res["scr_metrics"]["var_995"] - 1e-9)
        self.assertGreaterEqual(res["mean_withdrawal_rate"], 0.0)
        self.assertLessEqual(res["mean_withdrawal_rate"], 1.0)
        reg = res["regime_fractions"]
        self.assertAlmostEqual(
            reg["hold"] + reg["guaranteed"] + reg["excess"] + reg["surrender"], 1.0, places=12
        )

    def test_risk_attribution_diversification_and_cohort_heatmap(self) -> None:
        pino = _DummyPINO()
        contract = GMWBContract(maturity=4.0, n_periods=4)
        hhw = HestonHWParams()
        ranges = PINOParamRanges()
        bounds = DomainBounds()

        res = run_solvency2_risk_attribution(
            pino_model=pino,
            contract=contract,
            hhw_params=hhw,
            n_policies=120,
            n_scenarios=200,
            batch_size=5_000,
            seed=2026,
            device="cpu",
            ranges=ranges,
            bounds=bounds,
        )

        self.assertEqual(
            set(res["standalone"].keys()),
            {"equity_only", "vol_only", "rate_only", "mortality_longevity"},
        )
        scr_eq = res["standalone"]["equity_only"]["var_995"]
        scr_vol = res["standalone"]["vol_only"]["var_995"]
        scr_rate = res["standalone"]["rate_only"]["var_995"]
        scr_long = res["standalone"]["mortality_longevity"]["var_995"]
        self.assertGreater(scr_long, 0.0)

        expected_mkt = scr_eq + scr_vol + scr_rate
        expected_all = expected_mkt + scr_long
        self.assertAlmostEqual(res["sum_market_standalone_scr"], expected_mkt, places=10)
        self.assertAlmostEqual(res["sum_standalone_scr"], expected_all, places=10)
        self.assertAlmostEqual(
            res["diversification_benefit_dollars"], expected_mkt - res["combined_scr"], places=10
        )
        expected_pct = 100.0 * res["diversification_benefit_dollars"] / max(expected_mkt, 1e-12)
        self.assertAlmostEqual(res["diversification_benefit_pct"], expected_pct, places=10)

        hm = res["cohort_heatmap"]
        self.assertEqual(hm["age_edges"].shape, (5,))
        self.assertEqual(hm["g_edges"].shape, (5,))
        self.assertEqual(hm["mean_tail_loss_per_dollar"].shape, (4, 4))
        self.assertEqual(hm["policy_counts"].shape, (4, 4))
        self.assertEqual(int(hm["policy_counts"].sum()), 120)
        self.assertTrue(np.all(np.isfinite(hm["mean_tail_loss_per_dollar"])))

    def test_real_gmwb_pino_cpu_integration(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2)
        hhw = HestonHWParams()
        pino = GMWBPINO(
            contract=contract,
            hhw_params=hhw,
            hidden_dim=16,
            num_layers=2,
            branch_hidden=16,
            device="cpu",
        )
        res_s = run_solvency2_streaming(
            pino_model=pino,
            contract=contract,
            hhw_params=hhw,
            n_policies=12,
            n_scenarios=25,
            scenario_chunk_size=10,
            batch_size=128,
            seed=2026,
            device="cpu",
        )
        res_f = run_solvency2_1yr_forward(
            pino_model=pino,
            contract=contract,
            hhw_params=hhw,
            n_policies=12,
            n_scenarios=10,
            substeps_per_year=6,
            batch_size=128,
            action_mode="kinks",
            seed=2026,
            device="cpu",
        )
        res_a = run_solvency2_risk_attribution(
            pino_model=pino,
            contract=contract,
            hhw_params=hhw,
            n_policies=12,
            n_scenarios=25,
            batch_size=128,
            seed=2026,
            device="cpu",
        )
        self.assertTrue(np.all(np.isfinite(res_s["scenario_losses"])))
        self.assertTrue(np.all(np.isfinite(res_f["scenario_losses"])))
        self.assertTrue(np.isfinite(res_a["combined_scr"]))


class _FixedPayout:
    def price_portfolio_scenarios(self, policies, scenarios, **kwargs):
        return {"prices": np.ones((len(scenarios["s_mult"]), len(policies["w0"])))}


class TestRareEventSCR(unittest.TestCase):
    def test_weighted_boundary_mass(self):
        losses = np.array([0., 1., 1., 3.])
        weights = np.array([1.95, 0.02, 0.025, 0.005])
        metrics = _weighted_scr(losses, weights)
        # Tail mass is .020 (raw) or .010 (Hajek), including .005 at loss 3.
        self.assertEqual(metrics["var_995"], 1.)
        self.assertEqual(metrics["var_995_hajek"], 1.)
        self.assertAlmostEqual(metrics["es_995"], 1.5)
        self.assertAlmostEqual(metrics["es_995_hajek"], 2.)
        self.assertTrue(np.isnan(metrics["var_995_raw_cdf"]))
        self.assertEqual(_weighted_scr(losses, 2 * weights)["var_995_raw_cdf"], 1.)

    def test_scrambled_copula(self):
        qmc = generate_solvency2_scenarios_qmc(32768, n_replicates=4)
        mc = generate_solvency2_scenarios(65536)
        self.assertEqual(qmc.keys(), mc.keys())
        first = generate_solvency2_scenarios_qmc(8192)
        for key, values in qmc.items():
            np.testing.assert_array_equal(values[:8192], first[key])
            self.assertFalse(np.array_equal(values[:8192], values[8192:16384]))
            scale = mc[key].std()
            self.assertLess(abs(values.mean() - mc[key].mean()), 0.02 * scale)
            self.assertLess(abs(values.std() - scale), 0.025 * scale)
            # Compare probabilities, since the log-variance tail has low density.
            for p in (0.01, 0.5, 0.99):
                threshold = np.quantile(values, p)
                se = np.sqrt(p * (1 - p) * (1 / values.size + 1 / mc[key].size))
                self.assertLess(abs(np.mean(mc[key] <= threshold) - p), 4 * se)

        def corr(sample):
            return np.corrcoef([sample[k] for k in ("dw_shock", "dv_shock", "dr_shock")])

        np.testing.assert_allclose(corr(qmc), corr(mc), atol=0.015)

    def test_likelihood_ratio(self):
        cutoff = t.ppf(0.005, 10) * np.sqrt(0.8)
        estimates = []
        for i in range(24):
            z, w = _sobol_shocks(4096, HestonHWParams(), 200 + i, 10, np.array([-2., 0., 0.]))
            estimates.append([w.mean(), np.mean(w * (z[:, 0] < cutoff))])
        se = np.std(estimates, axis=0, ddof=1) / np.sqrt(len(estimates))
        error = np.mean(estimates, axis=0) - [1.0, 0.005]
        self.assertTrue(np.all(abs(error) < 3 * se))

    def test_fixed_payout_tail(self):
        # Normalized net loss is 1 - S. Integrate up to the equity clipping point.
        sigma = 0.22
        scale = sigma * np.sqrt(0.8)
        cutoff = t.ppf(0.005, 10)
        floor = (np.log(0.35) + sigma**2 / 2) / scale

        def loss(z):
            return 1 - np.exp(scale * z - sigma**2 / 2)

        integral = quad(lambda z: loss(z) * t.pdf(z, 10), floor, cutoff)[0]
        truth = [loss(cutoff), (0.65 * t.cdf(floor, 10) + integral) / 0.005]
        r, size = 24, 4096
        result = run_solvency2_importance_sampling_scr(
            _FixedPayout(), n_policies=2, n_scenarios=r * size, n_replicates=r,
            scenario_chunk_size=1024, device="cpu",
        )
        m = result["scr_metrics"]
        aum = result["base_fund_aum"]
        mc = 1 - generate_solvency2_scenarios(r * size, seed=91)["s_mult"].reshape(r, size)
        q = np.quantile(mc, 0.995, axis=1)
        es = q + np.maximum(mc - q[:, None], 0).mean(axis=1) / 0.005
        self.assertTrue(0 < m["ess_ratio"] <= 1)
        x, w = result["scenario_losses"], result["weights"]
        below = x <= m["var_995"]
        self.assertAlmostEqual(m["cdf_at_var"], np.mean(w * below))
        self.assertAlmostEqual(m["cdf_at_var_hajek"], np.average(below, weights=w))
        for name, exact, naive in zip(("var", "es"), truth, (q, es)):
            key = name + "_995"
            se = m[key + "_se"] / aum
            error = m[key] / aum - exact
            gain = naive.std(ddof=1) / np.sqrt(r) / se
            self.assertLess(abs(error), 3 * se)
            self.assertGreater(gain, 5)
            self.assertGreater(m["se_reduction_" + name], 5)


if __name__ == "__main__":
    unittest.main()

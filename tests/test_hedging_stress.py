"""CPU unit tests for the institutional dynamic hedging stress lab."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pinnsurance.hedging.backtest import (
    run_2d_hedging_backtest,
    run_4d_hedging_backtest,
    varswap_innovation,
)
from pinnsurance.hedging.stress_lab import (
    decompose_hedging_pnl,
    run_5d_hedging_backtest,
    run_hedging_efficiency_frontier,
    run_misspecification_stress,
    run_pino_portfolio_hedging,
)
from pinnsurance.models.pino import GMWBPINO
from pinnsurance.models.qvi_pinn import BackwardQVIPINN
from pinnsurance.sim.paths import simulate_one_period
from pinnsurance.specs import (
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    PINOParamRanges,
)


class _Dummy4DStressPINN:
    """Smooth analytical 4D PINN stub with non-zero Delta, Gamma, Vega, and Rho."""

    def __init__(self, contract: GMWBContract, market_params: HestonHWParams) -> None:
        self.contract = contract
        self.market_params = market_params

    def eval_value_and_greeks(
        self,
        t: float,
        w: np.ndarray,
        a: np.ndarray,
        v: np.ndarray | None = None,
        r: np.ndarray | None = None,
        mu: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | None]:
        del mu
        w_arr = np.asarray(w, dtype=np.float64)
        a_arr = np.asarray(a, dtype=np.float64)
        v_arr = (
            np.full_like(w_arr, self.market_params.v0)
            if v is None
            else np.asarray(v, dtype=np.float64)
        )
        r_arr = (
            np.full_like(w_arr, self.market_params.r0)
            if r is None
            else np.asarray(r, dtype=np.float64)
        )
        tau_rem = max(self.contract.maturity - float(t), 0.0)
        disc = np.exp(-r_arr * 0.5 * tau_rem)
        exp_w = np.exp(-1.5 * w_arr)

        # Smooth convex proxy: V(t, w, a, v, r)
        val = (
            0.80 * w_arr
            + 0.25 * a_arr * exp_w
            + 0.30 * a_arr * disc
            + 0.40 * v_arr * (0.2 * tau_rem)
        )
        delta = 0.80 - 0.375 * a_arr * exp_w
        gamma = 0.5625 * a_arr * exp_w
        vega_v = np.full_like(w_arr, 0.08 * tau_rem)
        rho = -0.30 * a_arr * (0.5 * tau_rem) * disc
        return {
            "V": val,
            "delta": delta,
            "gamma": gamma,
            "vega_v": vega_v,
            "rho": rho,
            "mort_sens": None,
        }

    def policy_fn(
        self,
        k: int,
        w: np.ndarray,
        a: np.ndarray,
        v: np.ndarray | None = None,
        r: np.ndarray | None = None,
        mu: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del k, v, r, mu
        w_arr = np.asarray(w, dtype=np.float64)
        a_arr = np.asarray(a, dtype=np.float64)
        gamma = np.minimum(self.contract.g_step, a_arr)
        is_surr = w_arr > 2.5 * np.maximum(a_arr, 0.1)
        gamma = np.where(is_surr, 0.0, gamma)
        return gamma, is_surr


class _FrozenMarketProxy(_Dummy4DStressPINN):
    """One-year max(W, A) claim priced at current variance and rate."""

    def eval_value_and_greeks(self, t, w, a, v, r):
        from scipy.special import ndtr

        tau = self.contract.maturity - t
        vol = np.sqrt(np.maximum(v, 1e-8) * tau)
        spot = w * np.exp(-self.contract.fee_rate * tau)
        strike = a * np.exp(-r * tau)
        d1 = np.log(spot / strike) / vol + 0.5 * vol
        density = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)
        floor = strike * ndtr(vol - d1)
        return {
            "V": spot * ndtr(d1) + floor,
            "delta": spot * ndtr(d1) / w,
            "gamma": spot * density / (w**2 * vol),
            "vega_v": spot * density * tau / (2 * vol),
            "rho": -tau * floor,
        }


class _Linear5DZeroLeakStub:
    """Exact linear V = w stub for verifying pathwise 5D cohort zero-leak identity."""

    def __init__(
        self,
        contract: GMWBContract,
        market_params: HestonHWParams,
        mortality_params: MortalityParams,
    ) -> None:
        self.contract = contract
        self.market_params = market_params
        self.mortality_params = mortality_params

    def eval_value_and_greeks(
        self,
        t: float,
        w: np.ndarray,
        a: np.ndarray,
        v: np.ndarray | None = None,
        r: np.ndarray | None = None,
        mu: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        del t, a, v, r, mu
        w_arr = np.asarray(w, dtype=np.float64)
        zeros = np.zeros_like(w_arr)
        return {
            "V": w_arr.copy(),
            "delta": np.ones_like(w_arr),
            "gamma": zeros,
            "vega_v": zeros,
            "rho": zeros,
            "mort_sens": zeros,
        }

    def policy_fn(
        self,
        k: int,
        w: np.ndarray,
        a: np.ndarray,
        v: np.ndarray | None = None,
        r: np.ndarray | None = None,
        mu: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del k, v, r, mu
        w_arr = np.asarray(w, dtype=np.float64)
        return np.zeros_like(w_arr), np.zeros(w_arr.shape, dtype=bool)


class _Dummy5DMortalityPINN(_Dummy4DStressPINN):
    """5D PINN stub exposing non-zero mortality sensitivity ``mort_sens``."""

    def __init__(
        self,
        contract: GMWBContract,
        market_params: HestonHWParams,
        mortality_params: MortalityParams,
    ) -> None:
        super().__init__(contract, market_params)
        self.mortality_params = mortality_params

    def eval_value_and_greeks(
        self,
        t: float,
        w: np.ndarray,
        a: np.ndarray,
        v: np.ndarray | None = None,
        r: np.ndarray | None = None,
        mu: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        out = super().eval_value_and_greeks(t, w, a, v=v, r=r)
        w_arr = np.asarray(w, dtype=np.float64)
        a_arr = np.asarray(a, dtype=np.float64)
        mu_arr = (
            np.full_like(w_arr, self.mortality_params.mu0)
            if mu is None
            else np.asarray(mu, dtype=np.float64)
        )
        tau_rem = max(self.contract.maturity - float(t), 0.0)
        # Higher mortality reduces guarantee value when a > w
        mort_sens = -0.20 * tau_rem * np.maximum(a_arr - w_arr, 0.0)
        out["V"] = out["V"] + mort_sens * mu_arr
        out["mort_sens"] = mort_sens
        return out


class _DummyPortfolioPINO:
    """Analytical FiLM-PINO stub implementing eval_value_and_greeks and policy_fn."""

    def __init__(self, contract: GMWBContract, hhw_params: HestonHWParams) -> None:
        self.contract = contract
        self.hhw_params = hhw_params
        self.param_ranges = PINOParamRanges()
        self.bounds = DomainBounds()

    def eval_value_and_greeks(
        self,
        t: float,
        w: np.ndarray,
        a: np.ndarray,
        v: np.ndarray,
        r: np.ndarray,
        psi: np.ndarray,
    ) -> dict[str, np.ndarray]:
        w_arr = np.asarray(w, dtype=np.float64)
        a_arr = np.asarray(a, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        r_arr = np.asarray(r, dtype=np.float64)
        psi_arr = np.asarray(psi, dtype=np.float64)
        alpha = psi_arr[:, 0]
        g = psi_arr[:, 1]
        tau_rem = max(self.contract.maturity - float(t), 0.0)

        exp_w = np.exp(-1.2 * w_arr)
        disc = np.exp(-r_arr * 0.5 * tau_rem)
        val = (
            0.85 * np.exp(-alpha * 0.25 * tau_rem) * w_arr
            + 0.20 * a_arr * exp_w
            + (0.20 + 0.5 * g) * a_arr * disc
            + 0.30 * v_arr * (0.15 * tau_rem)
        )
        delta = 0.85 * np.exp(-alpha * 0.25 * tau_rem) - 0.24 * a_arr * exp_w
        gamma = 0.288 * a_arr * exp_w
        vega_v = np.full_like(w_arr, 0.045 * tau_rem)
        rho = -(0.20 + 0.5 * g) * a_arr * (0.5 * tau_rem) * disc
        return {
            "V": val,
            "delta": delta,
            "gamma": gamma,
            "vega_v": vega_v,
            "rho": rho,
        }

    def policy_fn(
        self,
        k: int,
        w: np.ndarray,
        a: np.ndarray,
        v: np.ndarray | None = None,
        r: np.ndarray | None = None,
        psi: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del k, v, r
        w_arr = np.asarray(w, dtype=np.float64)
        a_arr = np.asarray(a, dtype=np.float64)
        if psi is not None:
            g_step = np.asarray(psi, dtype=np.float64)[:, 1] * self.contract.dt
        else:
            g_step = np.full_like(a_arr, self.contract.g_step)
        gamma = np.minimum(g_step, a_arr)
        is_surr = w_arr > 2.6 * np.maximum(a_arr, 0.1)
        gamma = np.where(is_surr, 0.0, gamma)
        return gamma, is_surr


class TestHedgingStressLab(unittest.TestCase):
    def test_daily_dvr_band_reduces_cost_and_rmse(self) -> None:
        contract = GMWBContract(maturity=1.0, n_periods=1, surrender_penalty=0.0)
        model = _FrozenMarketProxy(contract, HestonHWParams())
        grid = run_hedging_efficiency_frontier(
            model, substeps_list=(252,), tc_bps_list=(10,), band_scales=(0.0, 0.1),
            n_paths=512, seed=5100, device="cpu",
        )["grid"]
        fixed, = grid["pinn_dvr"]
        zero, band = grid["pinn_dvr_band"]
        self.assertEqual(zero, {**fixed, "band_scale": 0.0})
        self.assertLess(band["mean_tc_bps"], fixed["mean_tc_bps"])
        self.assertLessEqual(band["rmse_bps"], fixed["rmse_bps"])

    def test_band_frontier_matches_self_financing_attribution(self) -> None:
        model = _Dummy4DStressPINN(GMWBContract(maturity=4.0, n_periods=4), HestonHWParams())
        opts = dict(n_paths=200, seed=5500, device="cpu")
        grid = run_hedging_efficiency_frontier(
            model, substeps_list=(12,), tc_bps_list=(0, 5), band_scales=(0.1,), **opts
        )["grid"]
        zero, band = grid["pinn_dvr_band"]
        self.assertEqual(zero, {**grid["pinn_dvr"][0], "band_scale": 0.1})
        result = decompose_hedging_pnl(
            model, substeps_per_year=12, tc_bps=5, band_scale=0.1, **opts
        )
        self.assertLess(result["max_conservation_err_bps"], 1e-6)
        self.assertAlmostEqual(result["transaction_cost"]["mean_bps"], -band["mean_tc_bps"], places=9)
        for key in ("mean_bps", "std_bps"):
            self.assertAlmostEqual(result["total_pnl"][key], band[key], places=9)

    def test_efficiency_frontier_tc_monotonicity(self) -> None:
        contract = GMWBContract(maturity=3.0, n_periods=3)
        hhw = HestonHWParams()
        pinn = _Dummy4DStressPINN(contract=contract, market_params=hhw)

        res = run_hedging_efficiency_frontier(
            pinn_model=pinn,
            contract=contract,
            hhw_params=hhw,
            substeps_list=(4, 12),
            tc_bps_list=(0.0, 5.0, 15.0),
            n_paths=120,
            seed=5100,
            device="cpu",
        )

        self.assertEqual(res["substeps_list"], [4, 12])
        self.assertEqual(res["tc_bps_list"], [0.0, 5.0, 15.0])
        self.assertEqual(res["n_paths"], 120)
        self.assertIn("pinn_delta", res["grid"])
        self.assertIn("pinn_dvr", res["grid"])

        for strat in ("pinn_delta", "pinn_dvr"):
            entries = res["grid"][strat]
            self.assertEqual(len(entries), 6)
            for sub in (4, 12):
                by_tc = {e["tc_bps"]: e for e in entries if e["substeps"] == sub}
                self.assertEqual(set(by_tc.keys()), {0.0, 5.0, 15.0})
                self.assertEqual(by_tc[0.0]["mean_tc_bps"], 0.0)
                self.assertGreater(by_tc[5.0]["mean_tc_bps"], by_tc[0.0]["mean_tc_bps"])
                self.assertGreater(by_tc[15.0]["mean_tc_bps"], by_tc[5.0]["mean_tc_bps"])
                # Higher TC strictly lowers mean hedging P&L under exact CRN
                self.assertLess(by_tc[15.0]["mean_bps"], by_tc[5.0]["mean_bps"])
                self.assertLess(by_tc[5.0]["mean_bps"], by_tc[0.0]["mean_bps"])
                # Turnover is identical across TC tiers for a given frequency
                self.assertAlmostEqual(
                    by_tc[0.0]["mean_turnover"], by_tc[15.0]["mean_turnover"], places=12
                )
                self.assertGreater(by_tc[0.0]["mean_turnover"], 0.0)

    def test_decompose_hedging_pnl_exact_conservation(self) -> None:
        contract = GMWBContract(maturity=4.0, n_periods=4)
        hhw = HestonHWParams()
        pinn = _Dummy4DStressPINN(contract=contract, market_params=hhw)

        res = decompose_hedging_pnl(
            pinn_model=pinn,
            contract=contract,
            hhw_params=hhw,
            n_paths=200,
            substeps_per_year=12,
            tc_bps=5.0,
            seed=5500,
            device="cpu",
        )

        self.assertLess(
            res["max_conservation_err_bps"],
            1e-6,
            msg=f"Accounting conservation error too large: {res['max_conservation_err_bps']:.3e} bps",
        )
        self.assertEqual(res["initial_basis_bps"], 0.0)
        self.assertLess(res["transaction_cost"]["mean_bps"], 0.0)

        sum_means = (
            res["discrete_gamma_theta"]["mean_bps"]
            + res["vanna_volga_higher_order"]["mean_bps"]
            + res["anniversary_jump"]["mean_bps"]
            + res["transaction_cost"]["mean_bps"]
        )
        self.assertAlmostEqual(sum_means, res["total_pnl"]["mean_bps"], places=8)

        for key in (
            "discrete_gamma_theta",
            "vanna_volga_higher_order",
            "anniversary_jump",
            "transaction_cost",
            "total_pnl",
        ):
            self.assertIn(key, res["components"])
            self.assertTrue(np.isfinite(res[key]["mean_bps"]))
            self.assertTrue(np.isfinite(res[key]["std_bps"]))

    def test_5d_hedging_zero_leak_on_linear_stub(self) -> None:
        # Pure linear claim V = w with alpha = 0 and a0_norm = 0 => terminal payoff = w identically
        contract = GMWBContract(
            maturity=3.0,
            n_periods=3,
            fee_rate=0.0,
            a0_norm=0.0,
            w0=1.0,
        )
        hhw = HestonHWParams()
        mort = MortalityParams()
        stub = _Linear5DZeroLeakStub(contract=contract, market_params=hhw, mortality_params=mort)

        res = run_5d_hedging_backtest(
            pinn_5d_model=stub,
            contract=contract,
            hhw_params=hhw,
            mortality_params=mort,
            n_paths=150,
            substeps_per_year=12,
            seed=5300,
            device="cpu",
        )

        for strat in ("separate_account", "pinn_delta", "pinn_dvr"):
            max_err = float(np.max(np.abs(res["strategies"][strat]["pnl"])))
            self.assertLess(
                max_err,
                1e-10,
                msg=f"5D zero-leak violated for {strat}: max(|pnl|) = {max_err:.3e}",
            )

        me = res["mortality_exposure"]
        self.assertGreater(me["mean_terminal_survival"], 0.5)
        self.assertLess(me["mean_terminal_survival"], 1.0)

    def test_5d_hedging_mortality_exposure_smoke(self) -> None:
        contract = GMWBContract(maturity=3.0, n_periods=3)
        hhw = HestonHWParams()
        mort = MortalityParams()
        pinn_5d = _Dummy5DMortalityPINN(
            contract=contract, market_params=hhw, mortality_params=mort
        )

        res = run_5d_hedging_backtest(
            pinn_5d_model=pinn_5d,
            contract=contract,
            hhw_params=hhw,
            mortality_params=mort,
            n_paths=100,
            substeps_per_year=8,
            seed=5301,
            device="cpu",
        )

        self.assertEqual(
            set(res["strategies"].keys()),
            {"unhedged", "separate_account", "pinn_delta", "pinn_dvr"},
        )
        me = res["mortality_exposure"]
        self.assertGreater(me["mean_abs_mort_sens"], 0.0)
        self.assertGreaterEqual(me["max_abs_mort_sens"], me["mean_abs_mort_sens"])
        for strat, payload in res["strategies"].items():
            self.assertTrue(np.all(np.isfinite(payload["pnl"])), msg=f"Non-finite PnL in {strat}")

    def test_misspecification_stress_smoke(self) -> None:
        contract = GMWBContract(maturity=3.0, n_periods=3)
        base_hhw = HestonHWParams()
        pinn = _Dummy4DStressPINN(contract=contract, market_params=base_hhw)

        res = run_misspecification_stress(
            pinn_model=pinn,
            contract=contract,
            base_hhw=base_hhw,
            n_paths=100,
            substeps_per_year=8,
            seed=5200,
            device="cpu",
        )

        expected_regimes = {
            "base",
            "high_vol_of_vol",
            "crash_correlation",
            "rate_volatility_shock",
        }
        self.assertEqual(set(res["regimes"].keys()), expected_regimes)
        self.assertEqual(res["n_paths"], 100)
        self.assertEqual(res["substeps_per_year"], 8)

        for rname, payload in res["regimes"].items():
            self.assertTrue(np.isfinite(payload["initial_price"]))
            self.assertEqual(
                set(payload["strategies"].keys()),
                {"unhedged", "separate_account", "pinn_delta", "pinn_dvr"},
            )
            for sname, sdict in payload["strategies"].items():
                for k, v in sdict.items():
                    self.assertTrue(
                        np.isfinite(float(v)),
                        msg=f"Non-finite {k} in regime={rname}, strat={sname}",
                    )

    def test_pino_portfolio_hedging_smoke_stub_and_real_gmwbpino(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2)
        hhw = HestonHWParams()

        # 1) Fast analytical stub
        stub_pino = _DummyPortfolioPINO(contract=contract, hhw_params=hhw)
        res_stub = run_pino_portfolio_hedging(
            pino_model=stub_pino,
            n_policies=8,
            n_paths=60,
            substeps_per_year=6,
            seed=5400,
            device="cpu",
            hhw_params=hhw,
        )
        self.assertEqual(res_stub["n_policies"], 8)
        self.assertEqual(res_stub["n_paths"], 60)
        self.assertEqual(
            set(res_stub["strategies"].keys()),
            {"unhedged", "separate_account", "pino_delta", "pino_dvr"},
        )
        for strat, payload in res_stub["strategies"].items():
            self.assertEqual(payload["pnl"].shape, (60,))
            self.assertTrue(np.all(np.isfinite(payload["pnl"])), msg=f"Non-finite PnL in {strat}")
            for k, v in payload["summary"].items():
                self.assertTrue(np.isfinite(float(v)), msg=f"Non-finite {k} in {strat}")

        # 2) Tiny real GMWBPINO instance on CPU to verify exact signature integration
        real_pino = GMWBPINO(
            contract=contract,
            hhw_params=hhw,
            hidden_dim=16,
            num_layers=2,
            branch_hidden=16,
            device="cpu",
        )
        res_real = run_pino_portfolio_hedging(
            pino_model=real_pino,
            n_policies=4,
            n_paths=20,
            substeps_per_year=4,
            seed=5401,
            device="cpu",
            hhw_params=hhw,
        )
        self.assertEqual(res_real["n_policies"], 4)
        self.assertEqual(res_real["n_paths"], 20)
        for strat, payload in res_real["strategies"].items():
            self.assertTrue(
                np.all(np.isfinite(payload["pnl"])),
                msg=f"Non-finite PnL with real GMWBPINO in {strat}",
            )

    def test_real_4d_and_5d_qvi_pinn_cpu_integration(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2)
        hhw = HestonHWParams()
        mort = MortalityParams()

        # 4D real BackwardQVIPINN: verify tc=0 frontier matches backtest.py and decomposition conserves
        pinn_4d = BackwardQVIPINN(
            dim=4,
            contract=contract,
            market_params=hhw,
            hidden_dim=16,
            num_layers=2,
            device="cpu",
        )
        bt = run_4d_hedging_backtest(
            pinn_model=pinn_4d,
            contract=contract,
            hhw_params=hhw,
            n_paths=30,
            substeps_per_year=6,
            seed=5151,
            device="cpu",
        )
        ef = run_hedging_efficiency_frontier(
            pinn_model=pinn_4d,
            contract=contract,
            hhw_params=hhw,
            substeps_list=(6,),
            tc_bps_list=(0.0, 5.0),
            n_paths=30,
            seed=5151,
            device="cpu",
        )
        dvr_tc0 = [e for e in ef["grid"]["pinn_dvr"] if e["tc_bps"] == 0.0][0]
        self.assertAlmostEqual(
            dvr_tc0["mean_bps"], bt["strategies"]["pinn_dvr"]["summary"]["mean_bps"], places=9
        )
        self.assertAlmostEqual(
            dvr_tc0["std_bps"], bt["strategies"]["pinn_dvr"]["summary"]["std_bps"], places=9
        )

        dec = decompose_hedging_pnl(
            pinn_model=pinn_4d,
            contract=contract,
            hhw_params=hhw,
            n_paths=30,
            substeps_per_year=6,
            tc_bps=5.0,
            seed=5151,
            device="cpu",
        )
        self.assertLess(dec["max_conservation_err_bps"], 1e-6)
        dvr_tc5 = [e for e in ef["grid"]["pinn_dvr"] if e["tc_bps"] == 5.0][0]
        # Allow float32 autograd batch-order rounding (~2e-7 relative) between cached
        # greeks_cur in decompose_hedging_pnl and per-step eval in the frontier loop.
        self.assertAlmostEqual(dec["total_pnl"]["mean_bps"], dvr_tc5["mean_bps"], places=2)
        self.assertAlmostEqual(dec["transaction_cost"]["mean_bps"], -dvr_tc5["mean_tc_bps"], places=2)

        # 5D real BackwardQVIPINN smoke test
        pinn_5d = BackwardQVIPINN(
            dim=5,
            contract=contract,
            market_params=hhw,
            mortality_params=mort,
            hidden_dim=16,
            num_layers=2,
            device="cpu",
        )
        res_5d = run_5d_hedging_backtest(
            pinn_5d_model=pinn_5d,
            contract=contract,
            hhw_params=hhw,
            mortality_params=mort,
            n_paths=20,
            substeps_per_year=4,
            seed=5353,
            device="cpu",
        )
        for strat, payload in res_5d["strategies"].items():
            self.assertTrue(
                np.all(np.isfinite(payload["pnl"])),
                msg=f"Non-finite PnL with real 5D BackwardQVIPINN in {strat}",
            )


class TestVarianceSwapCentering(unittest.TestCase):
    """The exposed variance is max(Y, 0) for Gaussian Y, so the swap must be centered on E[Y^+]."""

    def test_conditional_mean_by_quadrature(self) -> None:
        nodes, weights = np.polynomial.legendre.leggauss(64)
        for xi, h, v0 in ((0.3, 1 / 24, 0.005), (0.6, 1 / 12, 0.005), (0.3, 1 / 24, 0.04), (0.3, 1 / 24, 1e-8)):
            with self.subTest(xi=xi, h=h, v0=v0):
                p = HestonHWParams(xi=xi)
                m = v0 + p.kappa_v * (p.theta_v - v0) * h
                sd = xi * np.sqrt(v0 * h)
                split = float(np.clip(-m / sd, -12, 12))
                mean = legacy = 0.0
                for lo, hi in ((-12.0, split), (split, 12.0)):
                    z = 0.5 * (lo + hi + nodes * (hi - lo))
                    prob = 0.5 * weights * (hi - lo) * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
                    v_next = np.maximum(m + sd * z, 0.0)
                    mean += prob @ varswap_innovation(np.full(64, v0), v_next, h, p)
                    legacy += prob @ (v_next - m)
                self.assertLess(abs(mean), 1e-10)
                if v0 == 0.005:
                    self.assertGreater(legacy, 1e-5)  # drift of the previous centering

    def test_conditional_mean_on_simulated_paths(self) -> None:
        n, h, p = 200_000, 1 / 24, HestonHWParams()
        ones = torch.ones(n, dtype=torch.float64)
        for v0 in (0.005, 0.04):
            v_next = simulate_one_period(
                dim=4, w=ones, a=ones, t_start=0.0, dt=h, params=p, v=v0 * ones, n_substeps=1,
                antithetic=False, seed=11, device="cpu", dtype=torch.float64,
            )["v"].numpy()
            innov = varswap_innovation(np.full(n, v0), v_next, h, p)
            se = innov.std(ddof=1) / np.sqrt(n)
            self.assertLess(abs(innov.mean()), 3 * se)
            if v0 == 0.005:
                legacy = v_next.mean() - (v0 + p.kappa_v * (p.theta_v - v0) * h)
                self.assertGreater(legacy, 3 * se)  # the previous centering fails the same gate

    def test_degenerate_variance(self) -> None:
        h, p = 1 / 24, HestonHWParams()
        # v = 0 hides a possibly negative raw variance: no innovation can be inferred.
        np.testing.assert_array_equal(
            varswap_innovation(np.zeros(3), np.array([0.0, 0.001, 0.003]), h, p), 0.0
        )
        with np.errstate(all="raise", under="ignore"):
            tiny = np.array([1e-300, 1e-30, 1e-12])
            drift = tiny + p.kappa_v * (p.theta_v - tiny) * h
            np.testing.assert_allclose(varswap_innovation(tiny, drift, h, p), 0.0, atol=1e-15)
            flat = HestonHWParams(xi=0.0)
            np.testing.assert_array_equal(varswap_innovation(np.array([0.05]), np.array([0.049]), h, flat), 0.0)


def _with_nans(model, bad):
    """Set the first ``bad[key]`` entries of each named output to NaN at t = 0."""
    evaluate = model.eval_value_and_greeks

    def patched(t, *args, **kwargs):
        out = {key: None if x is None else np.array(x) for key, x in evaluate(t, *args, **kwargs).items()}
        if t == 0.0 and len(out["delta"]) > 1:  # skip the single-point initial valuation
            for key, count in bad.items():
                out[key][:count] = np.nan
        return out

    model.eval_value_and_greeks = patched
    return model


class TestNonfiniteGreeks(unittest.TestCase):
    def test_counts_and_strict_mode(self) -> None:
        c, p, mort = GMWBContract(maturity=2.0, n_periods=2), HestonHWParams(), MortalityParams()
        opts = dict(n_paths=12, substeps_per_year=3, device="cpu")
        frontier = dict(n_paths=12, substeps_list=(3, 4), device="cpu")
        bad = {"delta": 2, "vega_v": 1}
        cases = (
            (run_4d_hedging_backtest, lambda: _Dummy4DStressPINN(c, p), opts, 3),
            (decompose_hedging_pnl, lambda: _Dummy4DStressPINN(c, p), opts, 3),
            (run_hedging_efficiency_frontier, lambda: _Dummy4DStressPINN(c, p), frontier, 2 * 3),
            (run_misspecification_stress, lambda: _Dummy4DStressPINN(c, p), opts, 4 * 3),
            (run_5d_hedging_backtest, lambda: _Dummy5DMortalityPINN(c, p, mort), opts, 3),
            # The PINO engine also evaluates the whole book once for its initial value.
            (run_pino_portfolio_hedging, lambda: _DummyPortfolioPINO(c, p), dict(opts, n_policies=3), 2 * 3),
        )
        for engine, build, kwargs, expected in cases:
            with self.subTest(engine=engine.__name__):
                self.assertEqual(engine(build(), **kwargs, strict_finite=True)["nonfinite_greek_count"], 0)
                res = engine(_with_nans(build(), bad), **kwargs)
                self.assertEqual(res["nonfinite_greek_count"], expected)
                with self.assertRaisesRegex(FloatingPointError, "delta"):
                    engine(_with_nans(build(), bad), **kwargs, strict_finite=True)

    def test_2d_backtest(self) -> None:
        class Solver:
            contract = GMWBContract(maturity=1.0, n_periods=1)

            def eval_value_and_greeks(self, t, w, a, side="plus"):
                gamma = np.zeros_like(w)
                gamma[-1] = np.inf if t > 0 else 0.0
                return w, np.ones_like(w), gamma

        opts = dict(n_paths=6, substeps_per_year=4, device="cpu")
        self.assertEqual(run_2d_hedging_backtest(Solver(), **opts)["nonfinite_greek_count"], 3)
        with self.assertRaisesRegex(FloatingPointError, "gamma"):
            run_2d_hedging_backtest(Solver(), strict_finite=True, **opts)


if __name__ == "__main__":
    unittest.main()

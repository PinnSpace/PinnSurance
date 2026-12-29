"""Unit tests for leak-free dynamic hedging and Solvency II portfolio stress tests."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pinnsurance.benchmarks.solvency2 import (
    compute_scr_metrics,
    generate_portfolio,
    generate_solvency2_scenarios,
    run_solvency2_benchmark,
)
from pinnsurance.hedging.backtest import (
    hw_bond_return_ratio,
    no_trade_band_equity,
    run_no_trade_band_hedging,
    run_2d_hedging_backtest,
    run_4d_hedging_backtest,
    strip_pnl_arrays,
    summarize_pnl,
    varswap_innovation,
)
from pinnsurance.sim.paths import simulate_paths
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    PINOParamRanges,
)


class _Dummy4DPINN:
    """Tiny analytical duck-typed 4D QVI-PINN stub for verifying 4D hedging wiring."""

    def __init__(self, contract: GMWBContract, market_params: HestonHWParams) -> None:
        self.contract = contract
        self.market_params = market_params

    def price_at_inception(self) -> float:
        return 1.02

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
        v_arr = np.full_like(w_arr, self.market_params.v0) if v is None else np.asarray(v, dtype=np.float64)
        r_arr = np.full_like(w_arr, self.market_params.r0) if r is None else np.asarray(r, dtype=np.float64)
        tau_rem = max(self.contract.maturity - float(t), 0.0)
        # Smooth analytic proxy: V ~ 0.75 * w + 0.35 * a * exp(-r * tau) + 0.5 * v * tau
        disc = np.exp(-r_arr * 0.5 * tau_rem)
        val = 0.75 * w_arr + 0.35 * a_arr * disc + 0.5 * v_arr * (0.1 * tau_rem)
        delta = np.full_like(w_arr, 0.75)
        gamma = np.zeros_like(w_arr)
        vega_v = np.full_like(w_arr, 0.05 * tau_rem)
        rho = -0.35 * a_arr * (0.5 * tau_rem) * disc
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
        is_surr = w_arr > 2.8 * np.maximum(a_arr, 0.1)
        gamma = np.where(is_surr, 0.0, gamma)
        return gamma, is_surr


class _DummyPINO:
    """Tiny analytical duck-typed PINO stub matching the solvency2 portfolio-scenario contract."""

    def price_portfolio_scenarios(
        self,
        policies: dict[str, np.ndarray],
        scenarios: dict[str, np.ndarray],
        batch_size: int = 100_000,
        compute_greeks: bool = False,
        use_amp: bool = False,
    ) -> dict[str, np.ndarray]:
        del batch_size, use_amp
        w0 = np.asarray(policies["w0"], dtype=np.float64)[None, :]  # (1, N_p)
        a0 = np.asarray(policies["a0"], dtype=np.float64)[None, :]  # (1, N_p)
        g = np.asarray(policies["g"], dtype=np.float64)[None, :]
        alpha = np.asarray(policies["alpha"], dtype=np.float64)[None, :]

        s_mult = np.asarray(scenarios["s_mult"], dtype=np.float64)[:, None]  # (N_s, 1)
        v = np.asarray(scenarios["v"], dtype=np.float64)[:, None]
        r = np.asarray(scenarios["r"], dtype=np.float64)[:, None]

        w_shock = w0 * s_mult
        # Realistic GMWB-like sensitivity: value rises with lower r, higher v, higher guarantee
        # and has convex put-like floor when w_shock drops below a0
        put_floor = 0.45 * np.maximum(a0 - w_shock, 0.0) + 0.15 * np.exp(-2.0 * w_shock) * a0
        prices = 0.85 * w_shock + put_floor + 1.2 * v * a0 - 2.5 * r * a0 + 0.5 * g - 0.8 * alpha

        if not compute_greeks:
            return {"prices": prices}

        delta = 0.85 - 0.45 * (w_shock < a0).astype(np.float64) - 0.30 * np.exp(-2.0 * w_shock) * a0
        vega_v = np.broadcast_to(1.2 * a0, prices.shape).copy()
        rho = np.broadcast_to(-2.5 * a0, prices.shape).copy()
        return {
            "prices": prices,
            "delta": delta,
            "vega_v": vega_v,
            "rho": rho,
        }


def _static_guaranteed_policy(
    k: int,
    w: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor | None = None,
    r: torch.Tensor | None = None,
    mu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del k, w, v, r, mu
    gamma = torch.clamp(a, max=0.10)
    is_surr = torch.zeros_like(a, dtype=torch.bool)
    return gamma, is_surr


class TestDynamicHedging(unittest.TestCase):
    def test_equity_band_projects_to_nearest_edge(self) -> None:
        # c * W * discount * Gamma^2 = .001, so half-width is .1.
        w = np.full(5, 2.0)
        prev = np.array([0.1, 0.8, 0.94, 1.2, 1.7])
        new = no_trade_band_equity(prev, w, w / 4, -w / 2, 10, 1, 0.5)
        np.testing.assert_allclose(new, [0.8, 0.8, 0.94, 1.2, 1.2], atol=1e-15, rtol=0)
        np.testing.assert_array_equal(0.001 * np.abs(new - prev)[1:4], np.zeros(3))
        np.testing.assert_array_equal(
            no_trade_band_equity(prev, w, w / 4, w, 0, 1), np.ones(5)
        )

    def test_daily_fd_band_reduces_cost_and_rmse(self) -> None:
        contract = GMWBContract(maturity=1.0, n_periods=1)
        fd = FD2DSolver(
            contract=contract, bs_params=BlackScholesParams(), n_w=161, n_a=21, n_tau=60
        ).solve()
        strategies = run_no_trade_band_hedging(
            fd, tc_bps=10, band_scale=0.1, n_paths=512, substeps_per_year=252,
            seed=31415, device="cpu",
        )["strategies"]
        fixed = strategies["fd_delta"]["summary"]
        band = strategies["fd_delta_band"]["summary"]
        self.assertLess(band["mean_tc_bps"], fixed["mean_tc_bps"])
        self.assertLessEqual(band["rmse_bps"], fixed["rmse_bps"])

    def test_2d_fd_delta_hedge_zero_leak_and_variance_reduction(self) -> None:
        contract = GMWBContract()
        bs_params = BlackScholesParams()
        fd_solver = FD2DSolver(
            contract=contract,
            bs_params=bs_params,
            n_w=121,
            n_a=41,
            n_tau=30,
        ).solve()

        res = run_2d_hedging_backtest(
            fd_solver=fd_solver,
            contract=contract,
            bs_params=bs_params,
            n_paths=1000,
            substeps_per_year=24,
            seed=1234,
            device="cpu",
        )

        unhedged = res["strategies"]["unhedged"]["summary"]
        fd_delta = res["strategies"]["fd_delta"]["summary"]

        self.assertGreater(
            fd_delta["std_reduction_pct"],
            70.0,
            msg=(
                f"Expected >70% std reduction from 2D FD Delta hedge, got "
                f"{fd_delta['std_reduction_pct']:.2f}% (unhedged std={unhedged['std_bps']:.1f} bps, "
                f"fd_delta std={fd_delta['std_bps']:.1f} bps)."
            ),
        )
        self.assertLess(
            abs(fd_delta["mean_bps"]),
            30.0,
            msg=(
                f"Expected |mean_bps| < 30 (zero accounting leak), got "
                f"{fd_delta['mean_bps']:.2f} bps."
            ),
        )
        self.assertGreater(fd_delta["cvar_95"], 0.0)
        self.assertEqual(fd_delta["n_paths"], 1000)

        stripped = strip_pnl_arrays(res)
        self.assertNotIn("pnl", stripped["strategies"]["fd_delta"])
        self.assertIn("summary", stripped["strategies"]["fd_delta"])

    def test_2d_hedging_with_pinn_stub_and_nonfinite_guard(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2)
        bs_params = BlackScholesParams()
        fd_solver = FD2DSolver(
            contract=contract, bs_params=bs_params, n_w=61, n_a=21, n_tau=15
        ).solve()

        class _Stub2DPINN:
            def eval_value_and_greeks(self, t, w, a, v=None, r=None, mu=None):
                del v, r, mu
                val, delta, gamma = fd_solver.eval_value_and_greeks(t, w, a, side="plus")
                delta = np.array(delta, dtype=np.float64, copy=True)
                if delta.size > 0 and t == 0.0:
                    delta[0] = np.nan  # ensure non-finite is sanitized without hiding finite errors
                return {"V": val, "delta": delta, "gamma": gamma, "vega_v": None, "rho": None, "mort_sens": None}

        res = run_2d_hedging_backtest(
            fd_solver=fd_solver,
            pinn_model=_Stub2DPINN(),
            contract=contract,
            bs_params=bs_params,
            n_paths=100,
            substeps_per_year=12,
            seed=777,
            device="cpu",
        )
        self.assertEqual(set(res["strategies"].keys()), {"unhedged", "separate_account", "fd_delta", "pinn_delta"})
        self.assertTrue(np.all(np.isfinite(res["strategies"]["pinn_delta"]["pnl"])))
        self.assertGreater(res["strategies"]["pinn_delta"]["summary"]["std_reduction_pct"], 70.0)
        self.assertGreater(res["strategies"]["pinn_delta"]["summary"]["std_reduction_vs_fund_pct"], 70.0)

    def test_4d_self_financing_martingale_increments(self) -> None:
        contract = GMWBContract(maturity=1.0, n_periods=1)
        hhw = HestonHWParams()
        n_paths = 20_000
        substeps = 24

        sim = simulate_paths(
            dim=4,
            n_paths=n_paths,
            contract=contract,
            params=hhw,
            substeps_per_year=substeps,
            antithetic=True,
            seed=4242,
            device="cpu",
            dtype=torch.float64,
            return_full_paths=True,
        )

        v_path = sim["v"].numpy()
        r_path = sim["r"].numpy()
        dt_sub = float(sim["dt_sub"])

        # Check discounted bond martingale error and variance-swap innovation across first step
        # and averaged over all substeps in the year.
        bond_drifts = []
        vs_drifts = []
        for j in range(substeps):
            r_j = r_path[j]
            r_next = r_path[j + 1]
            v_j = v_path[j]
            v_next = v_path[j + 1]

            p_ratio, _ = hw_bond_return_ratio(r_j, r_next, dt_sub=dt_sub, hhw_params=hhw, bond_maturity=5.0)
            cash_acc = np.exp(r_j * dt_sub)
            # Excess discounted bond return over money-market account
            bond_excess = (p_ratio - cash_acc) * np.exp(-r_j * dt_sub)
            bond_drifts.append(float(np.mean(bond_excess)))

            dv_innov = varswap_innovation(v_j, v_next, dt_sub=dt_sub, hhw_params=hhw)
            vs_drifts.append(float(np.mean(dv_innov)))

        total_bond_drift_bps = 1e4 * abs(sum(bond_drifts))
        total_vs_drift_bps = 1e4 * abs(sum(vs_drifts))

        self.assertLess(
            total_bond_drift_bps,
            10.0,
            msg=f"Hull-White bond martingale drift too large: {total_bond_drift_bps:.3f} bps",
        )
        self.assertLess(
            total_vs_drift_bps,
            10.0,
            msg=f"Variance-swap innovation drift too large: {total_vs_drift_bps:.3f} bps",
        )

    def test_4d_hedging_backtest_with_dummy_pinn(self) -> None:
        contract = GMWBContract(maturity=4.0, n_periods=4)
        hhw = HestonHWParams()
        dummy_pinn = _Dummy4DPINN(contract=contract, market_params=hhw)

        res = run_4d_hedging_backtest(
            pinn_model=dummy_pinn,
            contract=contract,
            hhw_params=hhw,
            n_paths=200,
            substeps_per_year=12,
            seed=27182,
            device="cpu",
        )

        self.assertEqual(set(res["strategies"].keys()), {"unhedged", "separate_account", "pinn_delta", "pinn_dvr"})
        for name, payload in res["strategies"].items():
            pnl = payload["pnl"]
            summary = payload["summary"]
            self.assertEqual(pnl.shape, (200,))
            self.assertTrue(np.all(np.isfinite(pnl)), msg=f"Non-finite PnL in {name}")
            for k, val in summary.items():
                self.assertTrue(np.isfinite(float(val)), msg=f"Non-finite summary[{k}] in {name}")

    def test_summarize_pnl_hand_checked(self) -> None:
        pnl = np.linspace(-1.0, 1.0, 101, dtype=np.float64)
        s = summarize_pnl(pnl, initial_price=1.0, unhedged_std=2.0)
        self.assertAlmostEqual(s["mean"], 0.0, places=12)
        self.assertAlmostEqual(s["q05"], -0.9, places=12)
        self.assertGreater(s["cvar_95"], 0.9)
        self.assertGreater(s["cvar_99"], s["cvar_95"])
        self.assertGreater(s["std_reduction_pct"], 50.0)


class TestSolvency2Benchmark(unittest.TestCase):
    def test_portfolio_and_scenario_generation(self) -> None:
        ranges = PINOParamRanges()
        bounds = DomainBounds()
        hhw = HestonHWParams()

        p1 = generate_portfolio(n_policies=500, seed=101, ranges=ranges, bounds=bounds)
        p2 = generate_portfolio(n_policies=500, seed=101, ranges=ranges, bounds=bounds)
        np.testing.assert_array_equal(p1["psi"], p2["psi"])
        np.testing.assert_array_equal(p1["w0"], p2["w0"])

        low, high = ranges.as_bounds()
        self.assertEqual(p1["psi"].shape, (500, 5))
        self.assertTrue(np.all(p1["psi"] >= low[None, :]))
        self.assertTrue(np.all(p1["psi"] <= high[None, :]))
        self.assertTrue(np.all((p1["w0"] >= 0.6) & (p1["w0"] <= 1.8)))
        self.assertTrue(np.all((p1["a0"] >= 0.6) & (p1["a0"] <= 1.0)))

        s1 = generate_solvency2_scenarios(n_scenarios=2000, hhw_params=hhw, seed=202, bounds=bounds)
        s2 = generate_solvency2_scenarios(n_scenarios=2000, hhw_params=hhw, seed=202, bounds=bounds)
        np.testing.assert_array_equal(s1["s_mult"], s2["s_mult"])

        self.assertTrue(np.all((s1["v"] >= bounds.v_min) & (s1["v"] <= bounds.v_max)))
        self.assertTrue(np.all((s1["r"] >= bounds.r_min) & (s1["r"] <= bounds.r_max)))

        # Verify expected correlation signs: equity vs variance < 0, equity vs rate > 0
        corr_sv = float(np.corrcoef(s1["dw_shock"], s1["v"])[0, 1])
        corr_sr = float(np.corrcoef(s1["dw_shock"], s1["r"])[0, 1])
        self.assertLess(corr_sv, -0.45, msg=f"Expected negative equity-variance correlation, got {corr_sv:.3f}")
        self.assertGreater(corr_sr, 0.05, msg=f"Expected positive equity-rate correlation, got {corr_sr:.3f}")

    def test_compute_scr_metrics_hand_computed(self) -> None:
        # base_nav = 100, scenario_nav = 101..300 => losses = 1..200
        losses = np.arange(1.0, 201.0, dtype=np.float64)
        nav = 100.0 + losses
        m = compute_scr_metrics(nav, base_nav=100.0)

        expected_var995 = float(np.quantile(losses, 0.995))
        q99 = float(np.quantile(losses, 0.99))
        expected_cvar99 = float(np.mean(losses[losses >= q99]))

        self.assertAlmostEqual(m["var_995"], expected_var995, places=10)
        self.assertAlmostEqual(m["cvar_99"], expected_cvar99, places=10)
        self.assertAlmostEqual(m["mean_loss"], 100.5, places=10)
        self.assertAlmostEqual(m["scr_pct_of_base"], expected_var995, places=10)
        self.assertEqual(m["n_scenarios"], 200)

    def test_run_solvency2_benchmark_with_mock_pino_and_nmc(self) -> None:
        mock_pino = _DummyPINO()
        contract = GMWBContract(maturity=2.0, n_periods=2)
        hhw = HestonHWParams()

        res = run_solvency2_benchmark(
            pino_model=mock_pino,
            nmc_policy_fn=_static_guaranteed_policy,
            contract=contract,
            hhw_params=hhw,
            n_policies=100,
            n_scenarios=50,
            batch_size=2_500,
            nmc_n_policies=2,
            nmc_n_outer=4,
            nmc_inner_paths=64,
            compute_greeks_timing=True,
            seed=2026,
            device="cpu",
        )

        self.assertEqual(res["n_policies"], 100)
        self.assertEqual(res["n_scenarios"], 50)
        self.assertEqual(res["total_valuations"], 5_000)
        self.assertEqual(res["scenario_nav"].shape, (50,))
        self.assertGreater(res["base_nav"], 0.0)

        scr = res["scr_metrics"]
        self.assertGreater(scr["var_995"], 0.0)
        self.assertGreaterEqual(scr["cvar_995"], scr["var_995"] - 1e-9)
        self.assertGreater(res["base_fund_aum"], 0.0)
        self.assertLess(res["loss_s_mult_corr"], -0.5)

        # Base portfolio Greeks populated with sensible signs (negative rho, positive vega_v)
        self.assertIsNotNone(res["base_greeks"]["total_delta_notional"])
        self.assertGreater(res["base_greeks"]["total_vega_v"], 0.0)
        self.assertLess(res["base_greeks"]["total_rho"], 0.0)

        # PINO timing not extrapolated for 5,000 valuations; NMC explicitly extrapolated
        self.assertFalse(res["pino_price_only"]["is_extrapolated"])
        self.assertFalse(res["pino_with_greeks"]["is_extrapolated"])
        self.assertIsNotNone(res["nmc_benchmark"])
        self.assertTrue(res["nmc_benchmark"]["is_extrapolated"])
        self.assertGreater(res["speedup_price_only"], 0.0)
        self.assertGreater(res["speedup_with_greeks"], 0.0)

    def test_solvency2_accepts_raw_transposed_and_torch_outputs(self) -> None:
        base_pino = _DummyPINO()

        class _TransposedRawPINO:
            def price_portfolio_scenarios(
                self, policies, scenarios, batch_size=100_000, compute_greeks=False, use_amp=False
            ):
                out = base_pino.price_portfolio_scenarios(
                    policies, scenarios, batch_size=batch_size, compute_greeks=False, use_amp=use_amp
                )
                return out["prices"].T  # (N_p, N_s)

        class _TorchRawPINO:
            def price_portfolio_scenarios(
                self, policies, scenarios, batch_size=100_000, compute_greeks=False, use_amp=False
            ):
                out = base_pino.price_portfolio_scenarios(
                    policies, scenarios, batch_size=batch_size, compute_greeks=False, use_amp=use_amp
                )
                return torch.from_numpy(out["prices"])

        r_dict = run_solvency2_benchmark(
            pino_model=base_pino,
            n_policies=40,
            n_scenarios=25,
            compute_greeks_timing=False,
            seed=99,
            device="cpu",
        )
        r_trans = run_solvency2_benchmark(
            pino_model=_TransposedRawPINO(),
            n_policies=40,
            n_scenarios=25,
            compute_greeks_timing=False,
            seed=99,
            device="cpu",
        )
        r_torch = run_solvency2_benchmark(
            pino_model=_TorchRawPINO(),
            n_policies=40,
            n_scenarios=25,
            compute_greeks_timing=False,
            seed=99,
            device="cpu",
        )
        np.testing.assert_allclose(r_dict["scenario_nav"], r_trans["scenario_nav"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r_dict["scenario_nav"], r_torch["scenario_nav"], rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

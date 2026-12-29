"""Small CPU-only regression tests for the second-order rolling hedge."""
import unittest

import numpy as np
import torch
from scipy.special import ndtr

from pinnsurance.hedging.second_order_hedge import (
    _option_gain, _straddle, _variance_terms, eval_fl_hessian_greeks,
    run_second_order_hedging_backtest,
)
from pinnsurance.hedging.backtest import hw_bond_return_ratio, hw_conditional_moments
from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN
from pinnsurance.models.pino_v4 import FLParametricPINO
from pinnsurance.sim.paths import simulate_paths
from pinnsurance.specs import GMWBContract, HestonHWParams


class ConvexProxy:
    """Frozen-state BS value of max(net account, guarantee) at maturity."""

    contract = GMWBContract(maturity=1, n_periods=1, surrender_penalty=0)
    market_params = HestonHWParams(xi=0.04, sigma_r=0.002)

    def eval_value_and_greeks(self, t, w, a, v, r):
        tau = self.contract.maturity - t
        fund = np.exp(-self.contract.fee_rate * tau)
        floor = a * np.exp(-r * tau)
        z = np.sqrt(np.maximum(v, 1e-8) * tau)
        d = np.log(w * fund / floor) / z + z / 2
        density = np.exp(-0.5 * d**2) / np.sqrt(2 * np.pi)
        return dict(
            V=w * fund * ndtr(d) + floor * ndtr(z - d),
            delta=fund * ndtr(d), gamma=fund * density / (w * z),
            vega_v=w * fund * density * tau / (2 * z), rho=-tau * floor * ndtr(z - d),
        )


def _run(**kwargs):
    return run_second_order_hedging_backtest(
        ConvexProxy(), n_paths=128, substeps_per_year=252, device="cpu", **kwargs,
    )


class SecondOrderTests(unittest.TestCase):
    def test_fl_cross_greeks_and_survival(self):
        c = GMWBContract(maturity=2., n_periods=2)
        p = HestonHWParams(v0=.06, r0=.025)
        opts = dict(contract=c, hidden_dim=8, num_layers=2, device="cpu")
        psi = [.02, .08, .12, 65., -.65]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(41)
            pinn = FLBackwardQVIPINN(dim=4, market_params=p, **opts)
            pino = FLParametricPINO(hhw_params=p, **opts)
        for model, kw in ((pinn, {}), (pino, dict(psi=psi))):
            t = np.array([.4, 1.4])
            def greeks(v):
                return model.eval_value_and_greeks(t, .9, .92, v, .03, **kw)
            g = eval_fl_hessian_greeks(model, t, .9, .92, .06, .03, **kw)
            h = 1e-6
            plus, minus = greeks(.06 + h), greeks(.06 - h)
            for key, first in (("vanna", "delta"), ("volga", "vega_v")):
                fd = (plus[first] - minus[first]) / (2 * h)
                np.testing.assert_allclose(g[key], fd, rtol=0, atol=1e-6)
            tail = eval_fl_hessian_greeks(model, 1.4, [5., 0.], [.9, 0.], .06, .03, **kw)
            for key in ("vanna", "volga"):
                np.testing.assert_array_equal(tail[key], [0., 0.])

        for fixed in (None, psi):
            settings = dict(n_paths=24, substeps_per_year=3, device="cpu",
                            tc_bps=5., band_scale=.1, psi=fixed)
            result = run_second_order_hedging_backtest(pino, compute_fl_cross_greeks=True, **settings)
            self.assertLess(result["max_conservation_err_bps"], 1e-9)
            reference = run_second_order_hedging_backtest(pino, **settings)
            for name, row in result["strategies"].items():
                np.testing.assert_array_equal(row["pnl"], reference["strategies"][name]["pnl"])
                self.assertGreater(row["summary"]["mean_abs_residual_vanna"], 0.)
                self.assertGreater(row["summary"]["mean_abs_residual_volga"], 0.)

    def test_unhedged_death_outflows_match_simulator(self):
        class Zero:
            def eval_value_and_greeks(self, t, w, a, v, r):
                return dict.fromkeys(("delta", "gamma", "rho", "vega_v"), np.zeros_like(w))

        c = GMWBContract(maturity=1., n_periods=1, a0_norm=0.)
        p = HestonHWParams(mortality_age_x0=65.)
        opts = dict(n_paths=16, substeps_per_year=4, seed=93, device="cpu", contract=c)
        result = run_second_order_hedging_backtest(Zero(), hhw_params=p, initial_price=1., **opts)
        sim = simulate_paths(dim=4, params=p, antithetic=True, dtype=torch.float64,
                             return_full_paths=True, **opts)
        expected = 1. - sim["death_pv"][0] - sim["discount_survival"][0] * sim["w_end"][0]
        np.testing.assert_allclose(result["strategies"]["pinn_dvr"]["pnl"], expected, atol=1e-14)

    def test_zero_cost(self):
        result = _run()
        self.assertLess(result["max_conservation_err_bps"], 1e-9)
        base, hedge = (s["summary"] for s in result["strategies"].values())
        for key in ("rmse", "cvar_99", "mean_abs_residual_gamma"):
            self.assertLess(hedge[key], base[key])

    def test_costs_and_band(self):
        fixed = _run(tc_bps=10)
        band = _run(tc_bps=10, band_scale=0.1)
        self.assertLess(band["max_conservation_err_bps"], 1e-9)
        base, hedge = (s["summary"] for s in band["strategies"].values())
        unbanded = fixed["strategies"]["pinn_dvr_gamma"]["summary"]
        self.assertLess(hedge["rmse"], base["rmse"])
        self.assertLess(hedge["mean_tc_bps"], unbanded["mean_tc_bps"])
        self.assertLess(hedge["rmse"], unbanded["rmse"])

    def test_conditional_option_mean(self):
        # Tensor Gauss-Hermite rule on independent Gaussian drivers.
        p = HestonHWParams(xi=0.08, rho_vr=0.1)
        h = 1 / 24
        nodes, weights = np.polynomial.hermite_e.hermegauss(5)
        z = np.array(np.meshgrid(nodes, nodes, nodes)).reshape(3, -1)
        weights = np.prod(np.meshgrid(weights, weights, weights), axis=0).ravel()
        weights /= weights.sum()
        zs, zv, zr = np.linalg.cholesky(p.correlation_matrix()) @ z
        w, v, r = np.array([1.2]), np.array([0.035]), np.array([-0.01])
        cash = np.exp(r * h)
        stock = cash * np.exp(-v * h / 2 + np.sqrt(v * h) * zs)
        vn = v + p.kappa_v * (p.theta_v - v) * h + p.xi * np.sqrt(v * h) * zv
        mu, var = hw_conditional_moments(r, h, p.kappa_r, p.theta_r, p.sigma_r)
        bond, duration = hw_bond_return_ratio(r, mu + np.sqrt(var) * zr, h, p)
        gain = _option_gain(
            _straddle(w, v, r, 0.25, p), w, v, h, stock, cash,
            (cash - bond) / duration, _variance_terms(v, vn, h, p),
        )
        self.assertGreater(gain.std(), 1e-3)
        self.assertLess(abs(weights @ gain), 1e-13)

    def test_censored_variance_moments(self):
        # Integrate over the variance driver, splitting at the censoring kink.
        # Conditional discounted equity given Z_v is itself a Gaussian tilt.
        p = HestonHWParams(xi=0.6)
        h = 1 / 12
        v = np.array([0.01])
        mu = v + p.kappa_v * (p.theta_v - v) * h
        sd = p.xi * np.sqrt(v * h)
        split = float((-mu / sd)[0])
        nodes, weights = np.polynomial.legendre.leggauss(48)
        moments = np.zeros(3)
        for lo, hi in ((-12, split), (split, 12)):
            z = (lo + hi + nodes * (hi - lo)) / 2
            prob = weights * (hi - lo) / 2 * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
            dv, var, cov = _variance_terms(v, np.maximum(mu + sd * z, 0), h, p)
            tilt = p.rho_sv * np.sqrt(v * h)
            excess = np.expm1(tilt * z - tilt**2 / 2)
            moments += np.array([dv, dv**2 - var, dv * excess - cov]) @ prob
        np.testing.assert_allclose(moments, 0, atol=1e-14)

    def test_hessian_and_anniversary(self):
        def value(t, state):
            w, a, v, r = state.unbind(1)
            return w**2 + 3 * w * v + 2 * v**2 + a + r

        def policy(k, w, a, v, r):
            return np.full_like(a, 0.1), np.arange(len(a)) % 2 == 0

        result = run_second_order_hedging_backtest(
            ConvexProxy(), contract=GMWBContract(maturity=0.5, n_periods=2),
            n_paths=8, substeps_per_year=4, full_value_fn=value, policy_fn=policy,
            tc_bps=10, device="cpu",
        )
        self.assertAlmostEqual(result["initial_price"], 2.1532)
        self.assertLess(result["max_conservation_err_bps"], 1e-9)
        base, hedge = (s["summary"] for s in result["strategies"].values())
        self.assertAlmostEqual(base["mean_abs_residual_vanna"], 3)
        self.assertAlmostEqual(base["mean_abs_residual_volga"], 4)
        self.assertAlmostEqual(hedge["mean_abs_residual_gamma"], 0)
        self.assertNotEqual(hedge["mean_abs_residual_volga"], 4)

    def test_four_leg_costs(self):
        opts = dict(n_paths=64, substeps_per_year=52, device="cpu")
        legs = ("equity", "bond", "varswap", "option")
        free = run_second_order_hedging_backtest(ConvexProxy(), **opts)
        single = run_second_order_hedging_backtest(ConvexProxy(), tc_bps=10, **opts)
        full = run_second_order_hedging_backtest(ConvexProxy(), tc_bps=10, multi_leg_tc=True, **opts)
        self.assertEqual((single["tc_scope"], full["tc_scope"]), ("equity_only", "four_leg"))
        self.assertEqual(full["option_pricing_mode"], "synthetic_centered_quadratic")
        self.assertEqual(full["tc_rates_bps"], dict(equity=10, bond=2, varswap=5, option=20))
        self.assertEqual(single["tc_rates_bps"], dict(equity=10, bond=0, varswap=0, option=0))
        for name, row in full["strategies"].items():
            s, eq = row["summary"], single["strategies"][name]["summary"]
            self.assertLess(s["max_conservation_err_bps"], 1e-8)
            self.assertEqual(sum(s[f"tc_{leg}_bps"] for leg in legs), s["tc_total_bps"])
            self.assertEqual(s["mean_tc_bps"], s["tc_total_bps"])
            self.assertAlmostEqual(1e4 * row["discounted_tc"].mean(), s["tc_total_bps"], places=9)
            self.assertAlmostEqual(s["tc_equity_bps"], eq["mean_tc_bps"], places=9)
            self.assertEqual(eq["tc_total_bps"], eq["tc_equity_bps"])
            self.assertGreater(min(s["tc_bond_bps"], s["tc_varswap_bps"]), 0)
            # Without a band the positions do not depend on costs, which are a pure cash drain.
            drain = free["strategies"][name]["pnl"] - row["pnl"]
            np.testing.assert_allclose(drain, row["discounted_tc"], atol=1e-12)
        dvr, hedge = (row["summary"] for row in full["strategies"].values())
        self.assertEqual(dvr["tc_option_bps"], 0)
        self.assertGreater(hedge["tc_option_bps"], 0)

        banded = run_second_order_hedging_backtest(
            ConvexProxy(), tc_bps=10, band_scale=0.1, multi_leg_tc=True, tc_bond_bps=0, tc_varswap_bps=0,
            tc_option_bps=0, **opts)
        reference = run_second_order_hedging_backtest(ConvexProxy(), tc_bps=10, band_scale=0.1, **opts)
        for name, row in banded["strategies"].items():
            np.testing.assert_array_equal(row["pnl"], reference["strategies"][name]["pnl"])
        with self.assertRaisesRegex(ValueError, "multi_leg_tc"):
            run_second_order_hedging_backtest(ConvexProxy(), tc_option_bps=1, **opts)
        for rate in (-1, float("nan")):
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                run_second_order_hedging_backtest(ConvexProxy(), multi_leg_tc=True, tc_bond_bps=rate, **opts)

    def test_leg_costs_from_first_principles(self):
        # Rebuild two steps of trades: straddles are closed and reopened gross, other legs net.
        model, n, seed = ConvexProxy(), 16, 3
        c, p, h = model.contract, model.market_params, 0.5
        rates = dict(tc_bps=1, tc_bond_bps=10, tc_varswap_bps=100, tc_option_bps=1000)
        res = run_second_order_hedging_backtest(
            model, n_paths=n, substeps_per_year=2, seed=seed, device="cpu", multi_leg_tc=True, **rates)
        sim = simulate_paths(dim=4, n_paths=n, contract=c, params=p, substeps_per_year=2, antithetic=True,
                             seed=seed, device="cpu", dtype=torch.float64, return_full_paths=True)
        s, vs, rs = (sim[key].numpy() for key in ("s_index", "v", "r"))
        kv = -np.expm1(-p.kappa_v) / p.kappa_v
        w, disc = np.full(n, c.w0), np.ones(n)
        held = np.zeros((4, n))  # equity, bond, swap exposure and straddle value before trading
        cost = np.zeros((4, n))
        for j in range(2):
            v, r = vs[j], rs[j]
            g = model.eval_value_and_greeks(j * h, w, np.full(n, c.a0_norm), v, r)
            o = _straddle(w, v, r, 0.25, p)
            pos = np.clip(g["gamma"] / o["gamma"], -10, 10)
            stock, cash = s[j + 1] / s[j], np.exp(r * h)
            bond, dur = hw_bond_return_ratio(r, rs[j + 1], h, p)
            target = np.array([
                w * (g["delta"] - pos * o["delta"]), -(g["rho"] - pos * o["rho"]) / dur,
                (g["vega_v"] - pos * o["vega_v"]) / kv * kv, pos * o["price"],
            ])
            trades = np.abs(target - held)
            trades[3] = np.abs(held[3]) + np.abs(target[3])
            cost += disc * trades
            gain = _option_gain(o, w, v, h, stock, cash, (cash - bond) / dur,
                                _variance_terms(v, vs[j + 1], h, p))
            held = np.array([target[0] * stock, target[1] * bond, target[2], pos * (o["price"] * cash + gain)])
            w, disc = w * stock * np.exp(-c.fee_rate * h), disc / cash
        summary = res["strategies"]["pinn_dvr_gamma"]["summary"]
        for leg, rate, dollars in zip(("equity", "bond", "varswap", "option"), rates.values(), cost):
            self.assertAlmostEqual(summary[f"tc_{leg}_bps"], rate * dollars.mean(), places=9)

    def test_nonfinite_greeks(self):
        class Broken(ConvexProxy):
            def eval_value_and_greeks(self, t, w, a, v, r):
                out = super().eval_value_and_greeks(t, w, a, v, r)
                if t > 0:
                    out["vega_v"][:2] = np.nan
                return out

        opts = dict(n_paths=8, substeps_per_year=4, device="cpu")
        self.assertEqual(run_second_order_hedging_backtest(ConvexProxy(), **opts)["nonfinite_greek_count"], 0)
        result = run_second_order_hedging_backtest(Broken(), **opts)
        self.assertEqual(result["nonfinite_greek_count"], 6)
        with self.assertRaisesRegex(FloatingPointError, "vega_v"):
            run_second_order_hedging_backtest(Broken(), strict_finite=True, **opts)

    def test_zero_limit_recovers_dvr(self):
        result = run_second_order_hedging_backtest(
            ConvexProxy(), n_paths=16, substeps_per_year=8, h_max=0, device="cpu",
            tc_bps=10, band_scale=0.1,
        )
        base, hedge = result["strategies"].values()
        np.testing.assert_array_equal(base["pnl"], hedge["pnl"])


if __name__ == "__main__":
    unittest.main()

"""CPU unit tests for Heston + Hull-White 1F market calibration."""

from __future__ import annotations

import dataclasses
import json
import math
import unittest

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import gammaln, hyp1f1

from pinnsurance.calibration import (
    bs_call_price,
    bs_implied_vol,
    calibrate_heston_hw_market,
    generate_synthetic_market_data,
    heston_call_price,
    heston_call_surface,
    heston_char_fn,
    heston_hw_call_price,
    heston_hw_call_surface,
    heston_hw_char_fn,
    heston_hw_iv_surface,
    heston_iv_surface,
    hw1f_b,
    hw1f_caplet_price,
    hw1f_integrated_rate_variance,
    hw1f_zcb_option_price,
    hw1f_zcb_price,
)
from pinnsurance.calibration.market_calibrator import _cir_expected_sqrt
from pinnsurance.sim.paths import simulate_one_period
from pinnsurance.specs import HestonHWParams


class TestBlackScholes(unittest.TestCase):
    def test_bs_call_and_iv_round_trip(self) -> None:
        spot = 100.0
        r = 0.035
        q = 0.012
        for mat in (0.25, 0.5, 1.0, 3.0, 10.0):
            for strike in (85.0, 95.0, 100.0, 110.0, 120.0):
                for sigma in (0.10, 0.20, 0.45, 0.80):
                    price = bs_call_price(spot, strike, mat, r, sigma, q=q)
                    self.assertIsInstance(price, float)
                    iv = bs_implied_vol(price, spot, strike, mat, r, q=q, tol=1e-11)
                    self.assertLess(abs(iv - sigma), 1e-8)

    def test_bs_vectorized_matches_scalar(self) -> None:
        strikes = np.array([80.0, 100.0, 120.0])
        vec = bs_call_price(100.0, strikes, 1.5, 0.03, 0.25, q=0.01)
        self.assertIsInstance(vec, np.ndarray)
        self.assertEqual(vec.shape, (3,))
        for k, v in zip(strikes, vec):
            self.assertAlmostEqual(float(v), bs_call_price(100.0, float(k), 1.5, 0.03, 0.25, q=0.01), places=14)


class TestHestonPricer(unittest.TestCase):
    def test_heston_degenerates_to_bs(self) -> None:
        spot = 100.0
        r = 0.03
        q = 0.01
        sigma = 0.22
        v0 = sigma * sigma
        for mat in (0.25, 1.0, 5.0):
            for strike in (85.0, 100.0, 115.0):
                bs_p = bs_call_price(spot, strike, mat, r, sigma, q=q)
                # At sigma_v = 1e-4, true Heston-BS skew difference is O(rho_sv * sigma_v) ~ 1e-4
                h_p_1e4 = heston_call_price(
                    spot=spot,
                    strike=strike,
                    maturity=mat,
                    r=r,
                    q=q,
                    v0=v0,
                    kappa_v=2.0,
                    theta_v=v0,
                    sigma_v=1e-4,
                    rho_sv=-0.65,
                )
                self.assertLess(abs(h_p_1e4 - bs_p) / max(bs_p, 1e-6), 2e-4)

                # At sigma_v = 1e-6, difference shrinks linearly by 100x
                h_p_1e6 = heston_call_price(
                    spot=spot,
                    strike=strike,
                    maturity=mat,
                    r=r,
                    q=q,
                    v0=v0,
                    kappa_v=2.0,
                    theta_v=v0,
                    sigma_v=1e-6,
                    rho_sv=-0.65,
                )
                self.assertLess(abs(h_p_1e6 - bs_p) / max(bs_p, 1e-6), 2e-6)

                # At sigma_v = 0.0, exact BS parity
                h_p_0 = heston_call_price(
                    spot=spot,
                    strike=strike,
                    maturity=mat,
                    r=r,
                    q=q,
                    v0=v0,
                    kappa_v=2.0,
                    theta_v=v0,
                    sigma_v=0.0,
                    rho_sv=-0.65,
                )
                self.assertLess(abs(h_p_0 - bs_p) / max(bs_p, 1e-6), 1e-12)

    def test_heston_char_fn_long_maturity_stability(self) -> None:
        # Verify no branch-cut discontinuity or NaN at long maturities (T=20)
        u_grid = np.linspace(0.0, 50.0, 200)
        phi = heston_char_fn(u_grid, 20.0, 0.03, 0.01, 0.04, 1.5, 0.05, 0.45, -0.75)
        self.assertTrue(np.all(np.isfinite(phi)))
        self.assertAlmostEqual(abs(phi[0] - 1.0), 0.0, places=12)
        # Smoothness check: no sudden phase/magnitude jumps
        diffs = np.abs(np.diff(phi))
        self.assertLess(float(np.max(diffs)), 0.5)

    def test_heston_surface_matches_scalar_and_monotonicity(self) -> None:
        spot = 100.0
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        maturities = np.array([0.5, 1.0, 3.0, 5.0])
        r = 0.03
        q = 0.0
        surf = heston_call_surface(spot, strikes, maturities, r, q, 0.04, 2.0, 0.04, 0.35, -0.70)
        self.assertEqual(surf.shape, (4, 5))

        # Vectorized quadrature matches adaptive quad to < 1e-8 relative error
        for i, mat in enumerate(maturities):
            for j, strike in enumerate(strikes):
                scalar = heston_call_price(spot, float(strike), float(mat), r, q, 0.04, 2.0, 0.04, 0.35, -0.70)
                rel_err = abs(float(surf[i, j]) - scalar) / max(scalar, 1e-6)
                self.assertLess(rel_err, 1e-8)

        # Monotonically decreasing in strike
        for i in range(maturities.size):
            self.assertTrue(np.all(np.diff(surf[i]) < 0.0))

        # Monotonically increasing in maturity (for q = 0, r >= 0)
        for j in range(strikes.size):
            self.assertTrue(np.all(np.diff(surf[:, j]) > 0.0))

        # Put-call parity check via lower/upper arbitrage bounds
        for i, mat in enumerate(maturities):
            for j, strike in enumerate(strikes):
                lower = max(spot * math.exp(-q * mat) - strike * math.exp(-r * mat), 0.0)
                upper = spot * math.exp(-q * mat)
                self.assertGreaterEqual(float(surf[i, j]), lower - 1e-12)
                self.assertLessEqual(float(surf[i, j]), upper + 1e-12)


class TestHullWhite1F(unittest.TestCase):
    def test_hw1f_zcb_matches_paths_mc(self) -> None:
        params = HestonHWParams(r0=0.035, kappa_r=0.55, theta_r=0.025, sigma_r=0.015)
        mat = 2.0
        analytic_zcb = hw1f_zcb_price(
            params.r0, params.kappa_r, params.theta_r, params.sigma_r, 0.0, mat
        )
        n_paths = 20_000
        res = simulate_one_period(
            dim=4,
            w=torch.ones(n_paths, dtype=torch.float64),
            a=torch.ones(n_paths, dtype=torch.float64),
            t_start=0.0,
            dt=mat,
            params=params,
            n_substeps=100,
            antithetic=True,
            seed=42,
            device="cpu",
            dtype=torch.float64,
            alpha=0.0,
        )
        mc_zcb = float(res["discount_survival"].mean().item())
        # Within 5 bps of analytic ZCB (discretization + MC sampling error)
        self.assertLess(abs(mc_zcb - analytic_zcb) * 1e4, 5.0)

    def test_hw1f_bond_option_put_call_parity_and_caplet_identity(self) -> None:
        r0, kr, tr, sr = 0.03, 0.50, 0.035, 0.015
        t1, t2 = 1.5, 3.0
        p1 = hw1f_zcb_price(r0, kr, tr, sr, 0.0, t1)
        p2 = hw1f_zcb_price(r0, kr, tr, sr, 0.0, t2)

        for strike in (0.90, 0.95, 1.00):
            call = hw1f_zcb_option_price(r0, kr, tr, sr, t1, t2, strike, is_call=True)
            put = hw1f_zcb_option_price(r0, kr, tr, sr, t1, t2, strike, is_call=False)
            self.assertAlmostEqual(call - put, p2 - strike * p1, places=13)
            self.assertGreaterEqual(call, 0.0)
            self.assertGreaterEqual(put, 0.0)

        # Caplet vs exact ZCB put mapping and small-kappa limit
        cap_rate = 0.03
        notional = 100.0
        delta = t2 - t1
        caplet = hw1f_caplet_price(r0, kr, tr, sr, t1, t2, cap_rate, notional=notional)
        expected = notional * (1.0 + delta * cap_rate) * hw1f_zcb_option_price(
            r0, kr, tr, sr, t1, t2, 1.0 / (1.0 + delta * cap_rate), is_call=False
        )
        self.assertAlmostEqual(caplet, expected, places=13)
        self.assertGreater(caplet, 0.0)

        # Smooth kappa_r -> 0 limit for hw1f_b and hw1f_zcb_price
        self.assertAlmostEqual(hw1f_b(0.0, 2.5, 0.0), 2.5, places=12)
        p_zero_k = hw1f_zcb_price(0.03, 0.0, 0.03, 0.01, 0.0, 2.0)
        p_tiny_k = hw1f_zcb_price(0.03, 1e-7, 0.03, 0.01, 0.0, 2.0)
        self.assertAlmostEqual(p_zero_k, p_tiny_k, places=10)


class TestHybridHestonHullWhite(unittest.TestCase):
    HESTON = (0.04, 2.0, 0.04, 0.30, -0.70)  # v0, kappa_v, theta_v, sigma_v, rho_sv
    RATES = {"kappa_r": 0.5, "sigma_r": 0.015, "rho_sr": 0.20}

    def test_zero_rate_vol_degenerates_to_pure_heston(self) -> None:
        strikes = np.array([0.8, 1.0, 1.2])
        mats = np.array([0.25, 1.0, 5.0])
        grid = (1.0, strikes, mats, np.array([0.02, 0.03, 0.035]), 0.01, *self.HESTON)
        for rho_sr in (-0.4, 0.0, 0.4):
            hybrid = heston_hw_iv_surface(*grid, kappa_r=0.5, sigma_r=0.0, rho_sr=rho_sr)
            self.assertLess(float(np.max(np.abs(hybrid - heston_iv_surface(*grid)))), 1e-12)
        args = (1.0, 1.1, 3.0, 0.03, 0.01, *self.HESTON)
        self.assertEqual(heston_hw_call_price(*args, kappa_r=0.5), heston_call_price(*args))

    def test_integrated_rate_variance_matches_quadrature(self) -> None:
        for kr in (0.0, 1e-8, 0.02, 0.0999, 0.1001, 0.5, 4.0):
            for mat in (0.25, 5.0, 20.0):
                b_fn = lambda t: hw1f_b(t, mat, kr)
                bond, _ = quad(lambda t: b_fn(t) ** 2, 0.0, mat, epsabs=0.0, epsrel=1e-12)
                got = hw1f_integrated_rate_variance(kr, 0.015, mat)
                self.assertLess(abs(got / (0.015**2 * bond) - 1.0), 1e-10)

        # rho_sr cross term with deterministic variance (xi = 0): E[sqrt(v)] = sqrt(E[v])
        cross, _ = quad(
            lambda t: math.sqrt(0.04 + 0.05 * math.exp(-2.0 * t)) * hw1f_b(t, 3.0, 0.5), 0.0, 3.0, epsrel=1e-12
        )
        kw = {"v0": 0.09, "kappa_v": 2.0, "theta_v": 0.04, "xi": 0.0}
        diff = hw1f_integrated_rate_variance(0.5, 0.015, 3.0, rho_sr=0.2, **kw) - hw1f_integrated_rate_variance(
            0.5, 0.015, 3.0
        )
        self.assertAlmostEqual(diff, 2.0 * 0.2 * 0.015 * cross, places=13)

        with self.assertRaises(ValueError):
            hw1f_integrated_rate_variance(0.5, 0.015, 1.0, rho_sr=0.2)  # CIR parameters missing
        with self.assertRaises(ValueError):
            hw1f_integrated_rate_variance(0.5, 0.015, 1.0, rho_sr=1.0, **kw)

    def test_cir_expected_sqrt_matches_noncentral_chi_square(self) -> None:
        t = np.array([0.05, 0.25, 1.0, 5.0])
        # Second case strongly violates Feller, where the moment-matched closed form breaks down
        for v0, kappa, theta, xi in ((0.04, 2.0, 0.04, 0.3), (0.04, 1.0, 0.04, 0.9)):
            c = xi * xi * (1.0 - np.exp(-kappa * t)) / (4.0 * kappa)
            d = 4.0 * kappa * theta / (xi * xi)
            lam = v0 * np.exp(-kappa * t) / c
            exact = np.sqrt(2.0 * c) * np.exp(gammaln(0.5 * (d + 1.0)) - gammaln(0.5 * d)) * hyp1f1(
                -0.5, 0.5 * d, -0.5 * lam
            )
            np.testing.assert_allclose(_cir_expected_sqrt(t, v0, kappa, theta, xi), exact, rtol=1e-5)

    def test_char_fn_martingale_and_surface_matches_scalar(self) -> None:
        strikes = np.array([0.8, 1.0, 1.2])
        mats = np.array([0.25, 1.0, 5.0, 20.0])
        for rho_sr in (0.2, -0.6):  # -0.6 gives negative rate variance (truncated Lewis integral)
            rates = {**self.RATES, "rho_sr": rho_sr}
            phi = heston_hw_char_fn(np.array([0.0, -1j]), 5.0, 0.03, 0.01, *self.HESTON, **rates)
            np.testing.assert_allclose(phi, [1.0, math.exp(0.02 * 5.0)], rtol=1e-12)
            surf = heston_hw_call_surface(1.0, strikes, mats, 0.03, 0.01, *self.HESTON, **rates)
            for i, mat in enumerate(mats):
                for j, strike in enumerate(strikes):
                    scalar = heston_hw_call_price(
                        1.0, float(strike), float(mat), 0.03, 0.01, *self.HESTON, **rates
                    )
                    self.assertLess(abs(float(surf[i, j]) - scalar), 1e-9)

        # Deterministic variance: hybrid price is exactly Black-Scholes with the summed variance
        extra = hw1f_integrated_rate_variance(
            0.5, 0.015, 5.0, v0=0.04, kappa_v=2.0, theta_v=0.04, xi=0.0, rho_sr=0.2
        )
        price = heston_hw_call_price(1.0, 1.1, 5.0, 0.03, 0.0, 0.04, 2.0, 0.04, 0.0, -0.7, **self.RATES)
        self.assertAlmostEqual(price, bs_call_price(1.0, 1.1, 5.0, 0.03, math.sqrt(0.04 + extra / 5.0)), places=13)

    def test_hybrid_iv_matches_paths_mc(self) -> None:
        """H1-HW vs the ``sim.paths`` SDE at 1Y/3Y/5Y.

        Raw MC has a 5-11 bps IV standard error, too large to test a 5 bps tolerance. Pure
        Heston on the same equity/variance shocks is therefore used as a control variate: its
        price is known analytically, and it also cancels the shared variance-Euler bias.
        """
        params = HestonHWParams()
        r_ctrl = 0.03
        control = dataclasses.replace(params, sigma_r=0.0, r0=r_ctrl, theta_r=r_ctrl)
        heston = (params.v0, params.kappa_v, params.theta_v, params.xi, params.rho_sv)
        rates = {"kappa_r": params.kappa_r, "sigma_r": params.sigma_r, "rho_sr": params.rho_sr}
        moneyness = np.array([0.8, 1.0, 1.2])  # strike / forward
        n_paths = 100_000
        half = n_paths // 2
        ones = torch.ones(n_paths, dtype=torch.float64)
        state = {key: {"w": ones, "v": None, "r": None, "disc": ones} for key in ("hybrid", "control")}

        def pair_payoff(st: dict, strike: float) -> np.ndarray:
            pay = st["disc"] * torch.clamp(st["w"] - strike, min=0.0)
            return (0.5 * (pay[:half] + pay[half:])).numpy()

        print("\n  T  K/F   pure Heston  H1-HW hybrid   MC (control variate)      raw MC        pure-MC  hybrid-MC  [bps]")
        for year in range(1, 6):
            for key, prm in (("hybrid", params), ("control", control)):
                st = state[key]
                res = simulate_one_period(
                    dim=4, w=st["w"], a=ones, t_start=year - 1.0, dt=1.0, params=prm, v=st["v"], r=st["r"],
                    n_substeps=48, antithetic=True, seed=2026 + year, device="cpu", dtype=torch.float64, alpha=0.0,
                )
                state[key] = {
                    "w": res["w"], "v": res["v"], "r": res["r"], "disc": st["disc"] * res["discount_survival"]
                }
            if year not in (1, 3, 5):
                continue

            mats = np.array([float(year)])
            zcb = hw1f_zcb_price(params.r0, params.kappa_r, params.theta_r, params.sigma_r, 0.0, float(year))
            zero_yield = -math.log(zcb) / year
            strikes = moneyness / zcb
            ctrl_strikes = moneyness * math.exp(r_ctrl * year)
            grid = (1.0, strikes, mats, zero_yield, 0.0, *heston)
            hybrid_iv = heston_hw_iv_surface(*grid, **rates)[0]
            pure_iv = heston_iv_surface(*grid)[0]
            ctrl_exact = heston_call_surface(1.0, ctrl_strikes, mats, r_ctrl, 0.0, *heston)[0]

            for j, strike in enumerate(strikes):
                bump = 1e-4
                vega = (
                    bs_call_price(1.0, strike, year, zero_yield, pure_iv[j] + bump)
                    - bs_call_price(1.0, strike, year, zero_yield, pure_iv[j] - bump)
                ) / (2.0 * bump)
                raw = pair_payoff(state["hybrid"], strike)
                adjusted = raw - (pair_payoff(state["control"], ctrl_strikes[j]) - ctrl_exact[j])
                (mc_iv, mc_se), (raw_iv, raw_se) = (
                    (
                        bs_implied_vol(float(x.mean()), 1.0, strike, year, zero_yield),
                        1e4 * float(x.std(ddof=1)) / math.sqrt(half) / vega,
                    )
                    for x in (adjusted, raw)
                )
                err_pure = 1e4 * (pure_iv[j] - mc_iv)
                err_hybrid = 1e4 * (hybrid_iv[j] - mc_iv)
                print(
                    f"  {year}  {moneyness[j]:.1f}  {1e4 * pure_iv[j]:11.2f}  {1e4 * hybrid_iv[j]:12.2f}  "
                    f"{1e4 * mc_iv:12.2f} +/- {mc_se:4.2f}  {1e4 * raw_iv:9.2f} +/- {raw_se:5.2f}  "
                    f"{err_pure:8.2f}  {err_hybrid:9.2f}"
                )
                self.assertLess(mc_se, 1.5)
                self.assertLess(abs(err_hybrid), 5.0)
                self.assertLess(err_pure, -7.0)  # pure Heston is biased low at every point
                self.assertLess(abs(raw_iv - mc_iv) * 1e4, 4.0 * raw_se)


class TestMarketCalibration(unittest.TestCase):
    def test_noisy_market_calibration_recovers_params(self) -> None:
        true_params = HestonHWParams()
        clean = generate_synthetic_market_data(true_params)
        mkt = generate_synthetic_market_data(true_params, iv_noise_bps=5.0, seed=2026)
        self.assertGreater(float(np.max(np.abs(mkt["market_ivs"] - clean["market_ivs"]))), 1e-4)
        result = calibrate_heston_hw_market(
            **{key: val for key, val in mkt.items() if key not in ("r_eff", "market_calls", "hybrid_rate_variance")},
            rho_sr=true_params.rho_sr,
            rho_vr=true_params.rho_vr,
        )
        cal: HestonHWParams = result["params"]
        true_iv_err = 1e4 * float(np.sqrt(np.mean((result["iv_fit"] - clean["market_ivs"]) ** 2)))
        print(
            f"\n  noisy calibration (5 bps): iv_rmse={result['iv_rmse_bps']:.3f} bps, "
            f"rmse to noiseless surface={true_iv_err:.3f} bps, min_corr_eig={result['min_corr_eig']:.4f}, "
            f"v0={cal.v0:.5f}, kappa_v={cal.kappa_v:.4f}, theta_v={cal.theta_v:.5f}, xi={cal.xi:.4f}, "
            f"rho_sv={cal.rho_sv:.4f}"
        )
        self.assertTrue(result["success"])
        self.assertGreater(result["iv_rmse_bps"], 3.0)
        self.assertLess(result["iv_rmse_bps"], 7.0)
        self.assertLess(true_iv_err, 5.0)  # the fit filters noise instead of chasing it
        self.assertGreater(result["min_corr_eig"], 0.0)
        self.assertAlmostEqual(cal.v0, true_params.v0, delta=1e-3)
        self.assertAlmostEqual(cal.kappa_v, true_params.kappa_v, delta=0.2)
        self.assertAlmostEqual(cal.theta_v, true_params.theta_v, delta=1e-3)
        self.assertAlmostEqual(cal.xi, true_params.xi, delta=0.02)
        self.assertAlmostEqual(cal.rho_sv, true_params.rho_sv, delta=0.03)

    def test_hybrid_flag_and_diagnostics(self) -> None:
        true_params = HestonHWParams()
        pure = generate_synthetic_market_data(true_params, hybrid_rate_variance=False)
        hybrid = generate_synthetic_market_data(true_params)
        self.assertFalse(pure["hybrid_rate_variance"])
        self.assertTrue(hybrid["hybrid_rate_variance"])
        expected = heston_iv_surface(
            1.0, pure["strikes"], pure["maturities"], pure["r_eff"], 0.0,
            true_params.v0, true_params.kappa_v, true_params.theta_v, true_params.xi, true_params.rho_sv,
        )
        np.testing.assert_array_equal(pure["market_ivs"], expected)
        self.assertTrue(np.all(hybrid["market_ivs"] > pure["market_ivs"]))

        inputs = {k: v for k, v in hybrid.items() if k not in ("r_eff", "market_calls", "hybrid_rate_variance")}
        fits = {
            flag: calibrate_heston_hw_market(**inputs, rho_sr=true_params.rho_sr, hybrid_rate_variance=flag)
            for flag in (True, False)
        }
        for flag, fit in fits.items():
            self.assertIs(fit["hybrid_rate_variance"], flag)
            adj = fit["rate_variance_adj_bps"]
            self.assertIs(adj["applied"], flag)
            self.assertEqual(len(adj["total_variance_bps"]), hybrid["maturities"].size)
            self.assertTrue(np.all(np.diff(adj["atm_iv_shift_bps"]) > 0.0))
            json.dumps(adj)
            for phrase in ("Vasicek", "E[sqrt(v_t)]", "rho_vr", "round-trip"):
                self.assertIn(phrase, fit["model_limitations"])
        # Ignoring rate variance leaves a misfit and biases theta_v upwards
        self.assertLess(fits[True]["iv_rmse_bps"], 0.01)
        self.assertGreater(fits[False]["iv_rmse_bps"], 2.0)
        self.assertGreater(fits[False]["params"].theta_v, true_params.theta_v + 1e-3)

    def test_synthetic_recovery_from_perturbed_guess(self) -> None:
        true_params = HestonHWParams(
            v0=0.045,
            kappa_v=2.2,
            theta_v=0.04,
            xi=0.32,
            r0=0.032,
            kappa_r=0.55,
            theta_r=0.028,
            sigma_r=0.016,
            rho_sv=-0.68,
            rho_sr=0.15,
            rho_vr=0.0,
        )
        mkt = generate_synthetic_market_data(true_params, spot=1.0, q=0.005)

        perturbed_guess = {
            "v0": 0.06,
            "kappa_v": 1.4,
            "theta_v": 0.055,
            "sigma_v": 0.45,
            "rho_sv": -0.40,
            "r0": 0.045,
            "kappa_r": 0.25,
            "theta_r": 0.045,
            "sigma_r": 0.025,
        }

        result = calibrate_heston_hw_market(
            spot=mkt["spot"],
            q=mkt["q"],
            maturities=mkt["maturities"],
            strikes=mkt["strikes"],
            market_ivs=mkt["market_ivs"],
            zcb_maturities=mkt["zcb_maturities"],
            market_zcb_prices=mkt["market_zcb_prices"],
            caplet_resets=mkt["caplet_resets"],
            caplet_pays=mkt["caplet_pays"],
            caplet_rates=mkt["caplet_rates"],
            caplet_prices=mkt["caplet_prices"],
            rho_sr=true_params.rho_sr,
            rho_vr=true_params.rho_vr,
            initial_guess=perturbed_guess,
            max_nfev=300,
        )

        self.assertTrue(result["success"])
        self.assertIsInstance(result["params"], HestonHWParams)
        self.assertLess(result["iv_rmse_bps"], 2.0)
        self.assertLess(result["zcb_rmse_bps"], 1.0)
        self.assertIsNotNone(result["caplet_rmse_bps"])
        self.assertLess(result["caplet_rmse_bps"], 1.0)
        self.assertGreater(result["min_corr_eig"], 0.0)
        self.assertGreater(result["feller_ratio"], 0.0)
        self.assertEqual(result["iv_fit"].shape, mkt["market_ivs"].shape)
        self.assertEqual(result["iv_residuals_bps"].shape, mkt["market_ivs"].shape)
        self.assertEqual(result["zcb_fit"].shape, mkt["market_zcb_prices"].shape)

        cal: HestonHWParams = result["params"]
        self.assertAlmostEqual(cal.v0, true_params.v0, delta=1e-3)
        self.assertAlmostEqual(cal.theta_v, true_params.theta_v, delta=2e-3)
        self.assertAlmostEqual(cal.rho_sv, true_params.rho_sv, delta=1e-2)
        self.assertAlmostEqual(cal.r0, true_params.r0, delta=1e-4)
        self.assertAlmostEqual(cal.kappa_r, true_params.kappa_r, delta=5e-3)
        self.assertAlmostEqual(cal.theta_r, true_params.theta_r, delta=1e-3)
        self.assertAlmostEqual(cal.sigma_r, true_params.sigma_r, delta=1e-3)

    def test_calibration_without_caplets(self) -> None:
        true_params = HestonHWParams()
        mkt = generate_synthetic_market_data(true_params, spot=1.0, q=0.0)
        result = calibrate_heston_hw_market(
            spot=mkt["spot"],
            q=mkt["q"],
            maturities=mkt["maturities"],
            strikes=mkt["strikes"],
            market_ivs=mkt["market_ivs"],
            zcb_maturities=mkt["zcb_maturities"],
            market_zcb_prices=mkt["market_zcb_prices"],
            rho_sr=true_params.rho_sr,
            rho_vr=true_params.rho_vr,
            max_nfev=300,
        )
        self.assertTrue(result["success"])
        self.assertIsNone(result["caplet_rmse_bps"])
        self.assertLess(result["iv_rmse_bps"], 2.0)
        self.assertLess(result["zcb_rmse_bps"], 1.0)
        self.assertGreater(result["min_corr_eig"], 0.0)


class TestValidationAndArbitrage(unittest.TestCase):
    def test_bs_invalid_and_arbitrage_bounds(self) -> None:
        with self.assertRaises(ValueError):
            bs_call_price(-1.0, 100.0, 1.0, 0.03, 0.2)
        with self.assertRaises(ValueError):
            bs_call_price(100.0, 100.0, -0.5, 0.03, 0.2)
        with self.assertRaises(ValueError):
            bs_call_price(100.0, 100.0, 1.0, 0.03, -0.1)

        # Below lower arbitrage bound
        with self.assertRaises(ValueError):
            bs_implied_vol(5.0, spot=100.0, strike=80.0, maturity=1.0, r=0.05, q=0.0)
        # Above upper arbitrage bound (S * exp(-q*T))
        with self.assertRaises(ValueError):
            bs_implied_vol(100.0, spot=100.0, strike=100.0, maturity=1.0, r=0.03, q=0.0)
        # Zero maturity
        with self.assertRaises(ValueError):
            bs_implied_vol(5.0, spot=100.0, strike=100.0, maturity=0.0, r=0.03, q=0.0)

    def test_heston_and_hw1f_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            heston_call_price(100.0, 100.0, 1.0, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, rho_sv=1.0)
        with self.assertRaises(ValueError):
            heston_call_price(100.0, 100.0, 1.0, 0.03, 0.0, -0.01, 2.0, 0.04, 0.3, rho_sv=-0.5)
        with self.assertRaises(ValueError):
            hw1f_zcb_price(0.03, -0.5, 0.03, 0.01, 0.0, 1.0)
        with self.assertRaises(ValueError):
            hw1f_zcb_price(0.03, 0.5, 0.03, 0.01, 2.0, 1.0)
        with self.assertRaises(ValueError):
            hw1f_caplet_price(0.03, 0.5, 0.03, 0.01, reset_time=2.0, pay_time=1.0, cap_rate=0.03)

    def test_calibrator_rejects_non_pd_correlations(self) -> None:
        mkt = generate_synthetic_market_data(HestonHWParams(), spot=1.0, q=0.0)
        with self.assertRaises(ValueError):
            calibrate_heston_hw_market(
                spot=mkt["spot"],
                q=mkt["q"],
                maturities=mkt["maturities"],
                strikes=mkt["strikes"],
                market_ivs=mkt["market_ivs"],
                zcb_maturities=mkt["zcb_maturities"],
                market_zcb_prices=mkt["market_zcb_prices"],
                rho_sr=1.0,
                rho_vr=0.0,
            )


if __name__ == "__main__":
    unittest.main()

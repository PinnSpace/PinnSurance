"""Numerical regressions for curve-fitted short rates."""

import unittest

import numpy as np
from scipy.integrate import quad

from pinnsurance.calibration import market_calibrator as mc
from pinnsurance.calibration.yield_curve_hw import (
    TimeDependentHW1F, ZeroCurve, calibrate_hw1f_to_curve_and_caplets,
    heston_tdhw_iv_surface,
)


def inverted():
    return ZeroCurve.from_zero_rates([0, 1, 2, 5, 10], [.055, .048, .041, .032, .025])


class CurveHWTests(unittest.TestCase):
    def test_shapes(self):
        t = np.linspace(0, 30, 61)
        x = t / 3
        loading = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
        for slope, hump in [(0, 0), (-.05, 0), (.04, 0), (-.01, .09)]:
            rates = .055 + slope * loading + hump * (loading - np.exp(-x))
            curve = ZeroCurve.from_zero_rates(t, rates)
            hw = TimeDependentHW1F(curve, .13, .016)
            np.testing.assert_allclose(curve.zero_rate(t), rates, atol=1e-13, rtol=0)
            np.testing.assert_allclose(curve.discount(t), np.exp(-t * rates), atol=1e-13, rtol=0)
            grid = np.linspace(0, 35, 113)
            error = max(abs(hw.zcb_price(0, T, hw.r0) - curve.discount(T)) for T in grid)
            print("Curve max error (grid, input quotes)", error,
                  np.max(np.abs(curve.discount(t) - np.exp(-t*rates))))
            self.assertLess(error, 1e-13)

    def test_derivatives_and_drift(self):
        curve = inverted()
        for k in [0, .2]:
            hw = TimeDependentHW1F(curve, k, .018)
            for t in [.4, 1.7, 6., 12.]:
                h = 1e-5
                f = np.log(curve.discount(t-h) / curve.discount(t+h)) / (2*h)
                self.assertAlmostEqual(curve.forward(t), f, delta=2e-10)
                derivative = (hw.phi(t+h) - hw.phi(t-h)) / (2*h)
                self.assertAlmostEqual(hw.drift(t, .03), derivative + k*(hw.phi(t)-.03),
                                       delta=2e-10)

    def test_vasicek(self):
        r, k, theta, s = .025, .24, .045, .012
        times = np.linspace(0, 10, 5001)
        bonds = [mc.hw1f_zcb_price(r, k, theta, s, 0, T) for T in times]
        hw = TimeDependentHW1F(ZeroCurve(times, bonds, short_rate=r), k, s)
        errors = []
        for t, T in [(0, 4), (.5, 1), (2, 5), (4, 9)]:
            errors.append(abs(hw.zcb_price(t, T, r) - mc.hw1f_zcb_price(r, k, theta, s, t, T)))
            errors.append(abs(hw.caplet_price(t, T, .035)
                              - mc.hw1f_caplet_price(r, k, theta, s, t, T, .035)))
        print("Vasicek max error", max(errors))
        self.assertLess(max(errors), 1e-12)

    def test_effective_rate_and_time_domain(self):
        flat = ZeroCurve([5.], [np.exp(-.15)])
        self.assertAlmostEqual(flat.forward(2.), .03)
        for curve in (flat, inverted()):
            for k in (0., 1e-8, .2):
                hw = TimeDependentHW1F(curve, k, .015)
                for horizon in (1., 7., 10.):
                    p = hw.to_hhw_params(horizon=horizon, rho_sv=-.4)
                    self.assertEqual(p.rho_sv, -.4)
                    self.assertEqual(p.kappa_r, k)
                    if k:
                        self.assertEqual(p.r0, hw.r0)
                    price = mc.hw1f_zcb_price(p.r0, k, p.theta_r, p.sigma_r, 0., horizon)
                    self.assertLess(abs(price - curve.discount(horizon)), 1e-13)
        for t, maturity in ((-1., 2.), (2., 1.)):
            with self.assertRaises(ValueError):
                hw.zcb_price(t, maturity, .03)
            with self.assertRaises(ValueError):
                hw.zcb_option_price(t, maturity, .95)
        with self.assertRaises(ValueError):
            hw.effective_theta_r(0.)
        with self.assertRaises(ValueError):
            hw.to_hhw_params(rho_sv=1.1)

    def test_caplet_simulation(self):
        curve = inverted()
        k, s, reset, pay, strike = .18, .017, 2., 2.5, .03
        hw = TimeDependentHW1F(curve, k, s)
        # Exact Gaussian SDE transition for (x_reset, integral_0^pay x dt).
        # Their Brownian kernels are exp(-k(reset-u)) and s-free B(u,pay).
        def loading(u):
            return -np.expm1(-k * (pay-u)) / k

        variance = s*s * quad(lambda u: loading(u)**2, 0, pay)[0]
        cross = s*s * quad(lambda u: np.exp(-k*(reset-u))*loading(u), 0, reset)[0]
        var_x = s*s * (1-np.exp(-2*k*reset))/(2*k)
        rng = np.random.default_rng(731)
        x, integral = rng.multivariate_normal([0, 0], [[var_x, cross], [cross, variance]], 128).T
        shift = quad(hw.phi, 0, pay, points=[1., 2.])[0]
        # Conditional Gaussian expectation of the discount over the accrual period.
        var_future = s*s * quad(lambda u: loading(u)**2, reset, pay)[0]
        log_inverse = quad(hw.phi, reset, pay)[0] + loading(reset)*x - .5*var_future
        pv = np.exp(-shift-integral) * np.maximum(np.expm1(log_inverse)-(pay-reset)*strike, 0)
        exact = hw.caplet_price(reset, pay, strike)
        se = pv.std(ddof=1)/np.sqrt(pv.size)
        print("MC, exact, SE, z", pv.mean(), exact, se, (pv.mean()-exact)/se)
        self.assertLess(abs(pv.mean()-exact), 2.5*se)

    def test_fit(self):
        curve = inverted()
        hw = TimeDependentHW1F(curve, .27, .019)
        resets = np.array([.25, .5, 1., 2., 3., 5., 8.])
        pays = resets + .5
        strikes = 2*(curve.discount(resets)/curve.discount(pays)-1)
        prices = [hw.caplet_price(*args) for args in zip(resets, pays, strikes)]
        fit = calibrate_hw1f_to_curve_and_caplets(curve, resets, pays, strikes, prices)
        print("Fit kappa, sigma, RMSE", fit["kappa_r"], fit["sigma_r"], fit["rmse"])
        self.assertTrue(fit["success"])
        self.assertIs(fit["model"].curve, curve)
        self.assertAlmostEqual(fit["kappa_r"], hw.kappa_r, delta=1e-9)
        self.assertAlmostEqual(fit["sigma_r"], hw.sigma_r, delta=1e-10)
        self.assertLess(fit["rmse"], 1e-13)

    def test_surface(self):
        hw = TimeDependentHW1F(inverted(), .25, .025)
        t = np.array([1., 3.])
        params = (.01, .04, 1.5, .04, .3, -.6)
        actual = heston_tdhw_iv_surface(100, [100], t, hw, *params, rho_sr=.2)
        expected = mc.heston_hw_iv_surface(
            100, np.array([100]), t, -np.log(hw.curve.discount(t))/t, *params,
            kappa_r=.25, sigma_r=.025, rho_sr=.2)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)
        self.assertTrue(np.all(np.isfinite(actual)))

    def test_option_parity(self):
        curve = inverted()
        for k, s in [(0, .02), (.3, 0.), (.3, .02)]:
            hw = TimeDependentHW1F(curve, k, s)
            call = hw.zcb_option_price(1, 3, .95)
            put = hw.zcb_option_price(1, 3, .95, False)
            self.assertAlmostEqual(call-put, curve.discount(3)-.95*curve.discount(1), places=14)

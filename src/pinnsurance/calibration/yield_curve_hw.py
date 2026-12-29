"""Curve-fitted Hull-White 1F and H1-HW pricing, with times in years."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import ndtr

from pinnsurance.specs import HestonHWParams
from .market_calibrator import heston_hw_iv_surface, hw1f_b, hw1f_zcb_price


class ZeroCurve:
    """Cubic interpolation of -log P, with a flat forward beyond the last knot.

    Supply positive discount factors in increasing maturity order. P(0)=1
    is implicit. A natural right boundary keeps the forward slope continuous
    into extrapolation. Supply short_rate to pin the initial forward.
    """

    def __init__(self, maturities: ArrayLike, discounts: ArrayLike, *,
                 short_rate: float | None = None):
        t = np.asarray(maturities, dtype=float)
        p = np.asarray(discounts, dtype=float)
        if (t.ndim != 1 or t.shape != p.shape or not t.size
                or not np.all(np.isfinite(t)) or not np.all(np.isfinite(p))
                or t[0] < 0 or t[-1] <= 0 or np.any(np.diff(t) <= 0)
                or np.any(p <= 0)):
            raise ValueError("Expected increasing nonnegative times and positive discounts.")
        if t[0] > 0:
            t, p = np.r_[0., t], np.r_[1., p]
        elif p[0] != 1:
            raise ValueError("The time-zero discount must equal one.")
        left = "natural" if t.size == 2 else "not-a-knot"
        if short_rate is not None:
            left = (1, float(short_rate))
        self._integral = CubicSpline(t, -np.log(p), bc_type=(left, "natural"))
        self._end = t[-1]
        self._last_forward = float(self._integral(self._end, 1))

    @classmethod
    def from_zero_rates(cls, maturities: ArrayLike, rates: ArrayLike) -> ZeroCurve:
        """Continuously compounded yields. A quote at zero pins the short rate."""
        t, y = np.asarray(maturities, float), np.asarray(rates, float)
        if t.ndim != 1 or t.shape != y.shape or not t.size or not np.all(np.isfinite(y)):
            raise ValueError("Expected matching time and finite yield vectors.")
        return cls(t, np.exp(-t * y), short_rate=y[0] if t[0] == 0 else None)

    def _evaluate(self, T: ArrayLike, order: int):
        t = np.asarray(T, float)
        if np.any(~np.isfinite(t)) or np.any(t < 0):
            raise ValueError("Curve times must be finite and nonnegative.")
        result = self._integral(np.minimum(t, self._end), order)
        if order == 0:
            result += self._last_forward * np.maximum(t - self._end, 0.)
        return float(result) if t.ndim == 0 else result

    def discount(self, T: ArrayLike):
        """Market P(0,T), scalar or array."""
        return np.exp(-self._evaluate(T, 0))

    def zero_rate(self, T: ArrayLike):
        """Continuously compounded zero yield with its short-rate limit."""
        t = np.asarray(T, float)
        result = np.divide(self._evaluate(t, 0), t,
                           out=np.full_like(t, self.forward(0.)), where=t != 0)
        return float(result) if t.ndim == 0 else result

    def forward(self, T: ArrayLike):
        return self._evaluate(T, 1)

    def forward_derivative(self, T: ArrayLike):
        return self._evaluate(T, 2)


@dataclass(frozen=True)
class TimeDependentHW1F:
    """Brigo-Mercurio shifted OU model r(t) = x(t) + phi(t), x(0) = 0."""

    curve: ZeroCurve
    kappa_r: float
    sigma_r: float

    def __post_init__(self):
        if not all(math.isfinite(x) and x >= 0 for x in (self.kappa_r, self.sigma_r)):
            raise ValueError("Mean reversion and volatility must be finite and nonnegative.")

    @property
    def r0(self) -> float:
        return self.curve.forward(0.)

    def effective_theta_r(self, horizon: float = 10.0) -> float:
        """Match a single discount using the affine loading T - B on theta.

        As kappa tends to zero, kappa * theta has a finite limit but theta
        itself generally diverges. At zero, theta drops out. Return the
        equivalent constant initial rate used by to_hhw_params in that case.
        """
        if not math.isfinite(horizon) or horizon <= 0:
            raise ValueError("horizon must be positive and finite")
        b = hw1f_b(0., horizon, self.kappa_r)
        if b == horizon:
            return self.curve.zero_rate(horizon) + self.sigma_r**2 * horizon**2 / 6
        # With theta=0 the remaining log price contains exactly the same
        # convexity correction (including the small-k series) as the pricer.
        reference = hw1f_zcb_price(self.r0, self.kappa_r, 0., self.sigma_r, 0., horizon)
        return (math.log(reference) + self.curve.zero_rate(horizon) * horizon) / (horizon - b)

    def to_hhw_params(self, *, horizon: float = 10.0, **overrides) -> HestonHWParams:
        """Project the curve onto a constant-rate-parameter Heston/HW model.

        Preserve the initial forward whenever theta has a nonzero loading.
        At zero reversion only r0 can be used to match the target discount.
        """
        theta = self.effective_theta_r(horizon)
        r0 = theta if hw1f_b(0., horizon, self.kappa_r) == horizon else self.r0
        params = HestonHWParams(r0=r0, kappa_r=self.kappa_r, theta_r=theta,
                                sigma_r=self.sigma_r, **overrides)
        if (not all(math.isfinite(x) for x in params.to_dict().values() if x is not None)
                or min(params.v0, params.kappa_v, params.theta_v, params.xi) < 0
                or np.linalg.eigvalsh(params.correlation_matrix()).min() <= 0):
            raise ValueError("Invalid Heston/HW parameters or correlation matrix")
        return params

    def phi(self, t: float) -> float:
        return self.curve.forward(t) + 0.5 * (self.sigma_r * hw1f_b(0, t, self.kappa_r))**2

    def _variance(self, t: float) -> float:
        return self.sigma_r**2 * hw1f_b(0, t, 2 * self.kappa_r)

    def drift(self, t: float, r_t: float) -> float:
        """Risk-neutral drift of r, including the kappa_r = 0 limit."""
        return (self.curve.forward_derivative(t)
                + self.kappa_r * (self.curve.forward(t) - r_t) + self._variance(t))

    def zcb_price(self, t: float, T: float, r_t: float) -> float:
        """Conditional P(t,T) with log A and -B r combined for precision."""
        if not 0 <= t <= T:
            raise ValueError("Require 0 <= t <= T")
        if not math.isfinite(r_t):
            raise ValueError("Expected a finite short rate.")
        b = hw1f_b(t, T, self.kappa_r)
        adjustment = b * (self.curve.forward(t) - r_t) - 0.5 * self._variance(t) * b**2
        return float(self.curve.discount(T) / self.curve.discount(t)) * math.exp(adjustment)

    def zcb_option_price(self, expiry: float, bond_maturity: float,
                         strike: float, is_call: bool = True) -> float:
        """Time-zero European bond option under the expiry-forward measure."""
        if not 0 <= expiry <= bond_maturity:
            raise ValueError("Require 0 <= expiry <= bond_maturity")
        if not math.isfinite(strike) or strike <= 0:
            raise ValueError("Bond strike must be positive and finite.")
        cash = strike * self.curve.discount(expiry)
        bond = self.curve.discount(bond_maturity)
        vol = hw1f_b(expiry, bond_maturity, self.kappa_r) * math.sqrt(self._variance(expiry))
        sign = 1 if is_call else -1
        if vol <= 1e-15:
            return float(max(sign * (bond - cash), 0.))
        d1 = math.log(bond / cash) / vol + 0.5 * vol
        return float(sign * (bond * ndtr(sign * d1) - cash * ndtr(sign * (d1 - vol))))

    def caplet_price(self, reset_time: float, pay_time: float, cap_rate: float,
                     notional: float = 1.) -> float:
        """Simple-rate caplet paid in arrears, with accrual equal to elapsed time."""
        scale = 1 + (pay_time - reset_time) * cap_rate
        if (pay_time <= reset_time or not math.isfinite(scale) or scale <= 0
                or not math.isfinite(notional) or notional < 0):
            raise ValueError("Require positive tenor and strike scale, nonnegative notional.")
        return notional * scale * self.zcb_option_price(reset_time, pay_time, 1 / scale, False)


def calibrate_hw1f_to_curve_and_caplets(
    curve: ZeroCurve, caplet_resets: ArrayLike, caplet_pays: ArrayLike,
    caplet_strikes: ArrayLike, caplet_prices: ArrayLike,
) -> dict[str, Any]:
    """Fit unit-notional prices by least squares, holding the full curve fixed."""
    quotes = [np.asarray(v, float) for v in
              (caplet_resets, caplet_pays, caplet_strikes, caplet_prices)]
    prices = quotes[-1]
    if (prices.size < 2 or np.any(prices < 0)
            or any(v.ndim != 1 or v.shape != prices.shape or not np.all(np.isfinite(v))
                   for v in quotes)):
        raise ValueError("Expected matching finite vectors with at least two nonnegative prices.")
    contracts = list(zip(*quotes[:3]))

    def residual(x):
        model = TimeDependentHW1F(curve, *x)
        return 1e4 * (np.array([model.caplet_price(*c) for c in contracts]) - prices)

    fit = least_squares(residual, [0.1, 0.015], bounds=(0., np.inf),
                        x_scale="jac", ftol=1e-13, xtol=1e-13, gtol=1e-13)
    model = TimeDependentHW1F(curve, *map(float, fit.x))
    return dict(model=model, kappa_r=model.kappa_r, sigma_r=model.sigma_r,
                rmse=float(np.sqrt(np.mean(fit.fun**2)) / 1e4),
                success=bool(fit.success and np.linalg.matrix_rank(fit.jac) == 2))


def heston_tdhw_iv_surface(
    spot: float, strikes: ArrayLike, maturities: ArrayLike, hw: TimeDependentHW1F,
    q: float, v0: float, kappa_v: float, theta_v: float, sigma_v: float, rho_sv: float,
    *, rho_sr: float = 0., tol: float = 1e-10,
) -> np.ndarray:
    """H1-HW approximation with curve-implied yields and stochastic-rate variance."""
    mats = np.asarray(maturities, float).reshape(-1)
    if np.any(mats <= 0):
        raise ValueError("IV maturities must be positive.")
    yields = hw.curve.zero_rate(mats)
    return heston_hw_iv_surface(
        spot, np.asarray(strikes), mats, yields, q, v0, kappa_v, theta_v, sigma_v, rho_sv,
        kappa_r=hw.kappa_r, sigma_r=hw.sigma_r, rho_sr=rho_sr, tol=tol,
    )

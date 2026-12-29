"""Heston + Hull-White 1F market calibration module.

Provides:
- Black-Scholes European call pricing and robust Brent implied volatility inversion.
- Heston semi-analytical call pricing using the numerically stable Albrecher et al.
  (2007) ("little Heston trap") characteristic function and Lewis (2001) single-integral
  representation, plus vectorized surface pricers.
- Hybrid Heston + Hull-White pricing under the T-forward measure with the Grzelak &
  Oosterlee (2011) H1-HW stochastic-rate variance terms (``heston_hw_*``).
- Exact analytical Hull-White 1F (constant-theta_r Vasicek parameterization matching
  ``pinnsurance.specs.HestonHWParams`` and ``pinnsurance.sim.paths``) zero-coupon bond,
  bond option (Jamshidian), and LIBOR caplet pricers.
- Two-stage nonlinear least-squares market calibrator returning a validated
  ``HestonHWParams`` instance and fit diagnostics in basis points.
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr

from pinnsurance.specs import HestonHWParams

# Precomputed Gauss-Legendre nodes/weights on [-1, 1] mapped to (0, inf) via
# u = scale * (1 + x) / (1 - x) for fast, high-precision vectorized Lewis integration.
_GL_N = 128
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_N)
_GL_SCALE = 8.0
_ONE_MINUS_X = 1.0 - _GL_X
_GL_U = _GL_SCALE * (1.0 + _GL_X) / _ONE_MINUS_X  # shape (_GL_N,)
_GL_DU = _GL_W * (2.0 * _GL_SCALE) / (_ONE_MINUS_X * _ONE_MINUS_X)  # Jacobian * weight
_GL_WEIGHT_OVER_DENOM = _GL_DU / (_GL_U * _GL_U + 0.25)  # du / (u^2 + 1/4)

# Rules for E[sqrt(v_t)] (Laplace variable y in (0, inf)) and for time integrals on
# [0, T] with t = T * x^2, which resolves the sqrt(t) behaviour near t = 0.
_SQRT_X, _SQRT_W = np.polynomial.legendre.leggauss(64)
_SQRT_Y = (1.0 + _SQRT_X) / (1.0 - _SQRT_X)
_SQRT_DY = _SQRT_W * 2.0 / (1.0 - _SQRT_X) ** 2
_TIME_X, _TIME_W = np.polynomial.legendre.leggauss(48)
_TIME_X01 = 0.5 * (1.0 + _TIME_X)
_TIME_FRAC = _TIME_X01 * _TIME_X01  # t / T
_TIME_DFRAC = _TIME_W * _TIME_X01  # dt / T

_HYBRID_MODEL_LIMITATIONS = (
    "(a) The rate curve is Vasicek (constant theta_r), so it cannot fit an arbitrary initial "
    "yield curve. (b) The H1-HW hybrid formula is an approximation: it replaces sqrt(v_t) by "
    "its deterministic expectation E[sqrt(v_t)] in the rho_sr cross-variance, and when "
    "rho_vr != 0 it omits the T-forward variance drift -rho_vr*xi*sigma_r*B(t,T)*sqrt(v_t) and "
    "the matching forward/variance covariance +rho_vr*xi*sigma_r*B(t,T)*sqrt(v_t). "
    "(c) Noiseless round-trip fit errors use the same formula to generate and fit the data, so "
    "they do not measure model-to-SDE discrepancy. (d) Without caplets sigma_r is identified "
    "only by bond convexity, and errors in it feed into the equity rate-variance terms."
)
_PURE_HESTON_MODEL_LIMITATIONS = (
    " hybrid_rate_variance=False: the equity fit ignores stochastic-rate variance entirely, so "
    "implied volatilities are inconsistent with the simulated Heston + HW1F dynamics."
)


# ---------------------------------------------------------------------------
# 1. Black-Scholes Pricing & Implied Volatility Inverter
# ---------------------------------------------------------------------------


def bs_call_price(
    spot: float | np.ndarray,
    strike: float | np.ndarray,
    maturity: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
    q: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """European call option price under Black-Scholes with continuous dividend yield ``q``.

    Supports scalar floats or broadcastable NumPy arrays. Returns a Python ``float``
    when all inputs are scalar, and a ``float64`` ``np.ndarray`` otherwise.
    """
    is_scalar = all(np.ndim(x) == 0 for x in (spot, strike, maturity, r, sigma, q))

    s_arr, k_arr, t_arr, r_arr, sig_arr, q_arr = np.broadcast_arrays(
        np.asarray(spot, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(maturity, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(q, dtype=np.float64),
    )

    if not (
        np.all(np.isfinite(s_arr))
        and np.all(np.isfinite(k_arr))
        and np.all(np.isfinite(t_arr))
        and np.all(np.isfinite(r_arr))
        and np.all(np.isfinite(sig_arr))
        and np.all(np.isfinite(q_arr))
    ):
        raise ValueError("All Black-Scholes inputs must be finite.")
    if np.any(s_arr <= 0.0) or np.any(k_arr <= 0.0):
        raise ValueError("spot and strike must be strictly positive.")
    if np.any(t_arr < 0.0):
        raise ValueError("maturity must be non-negative.")
    if np.any(sig_arr < 0.0):
        raise ValueError("sigma must be non-negative.")

    df_r = np.exp(-r_arr * t_arr)
    df_q = np.exp(-q_arr * t_arr)
    intrinsic = np.maximum(s_arr * df_q - k_arr * df_r, 0.0)

    vol_sqrt_t = sig_arr * np.sqrt(t_arr)
    pos = vol_sqrt_t > 0.0

    price = np.array(intrinsic, dtype=np.float64, copy=True)
    if np.any(pos):
        v_p = vol_sqrt_t[pos]
        s_p = s_arr[pos]
        k_p = k_arr[pos]
        t_p = t_arr[pos]
        r_p = r_arr[pos]
        q_p = q_arr[pos]
        sig_p = sig_arr[pos]

        d1 = (np.log(s_p / k_p) + (r_p - q_p + 0.5 * sig_p * sig_p) * t_p) / v_p
        d2 = d1 - v_p
        price[pos] = s_p * df_q[pos] * ndtr(d1) - k_p * df_r[pos] * ndtr(d2)

    if is_scalar:
        return float(price.item())
    return price


def bs_implied_vol(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    r: float,
    q: float = 0.0,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Invert Black-Scholes European call price for implied volatility via Brent's method.

    Validates strict no-arbitrage bounds:
        max(S * exp(-q*T) - K * exp(-r*T), 0) <= price < S * exp(-q*T).
    """
    price_f = float(price)
    spot_f = float(spot)
    strike_f = float(strike)
    mat_f = float(maturity)
    r_f = float(r)
    q_f = float(q)

    if not all(math.isfinite(x) for x in (price_f, spot_f, strike_f, mat_f, r_f, q_f)):
        raise ValueError("All inputs to bs_implied_vol must be finite.")
    if spot_f <= 0.0 or strike_f <= 0.0:
        raise ValueError(f"spot ({spot_f}) and strike ({strike_f}) must be > 0.")
    if mat_f <= 0.0:
        raise ValueError(f"maturity ({mat_f}) must be > 0 for implied volatility inversion.")
    if tol <= 0.0 or max_iter < 1:
        raise ValueError("tol must be > 0 and max_iter must be >= 1.")

    disc_s = spot_f * math.exp(-q_f * mat_f)
    disc_k = strike_f * math.exp(-r_f * mat_f)
    lower_bound = max(disc_s - disc_k, 0.0)
    upper_bound = disc_s

    if price_f < lower_bound - 1e-14:
        raise ValueError(
            f"Call price {price_f:.12g} violates lower arbitrage bound {lower_bound:.12g}."
        )
    if price_f >= upper_bound:
        raise ValueError(
            f"Call price {price_f:.12g} violates upper arbitrage bound {upper_bound:.12g}."
        )
    if price_f <= lower_bound + 1e-15:
        return 0.0

    def _obj(sig: float) -> float:
        return float(bs_call_price(spot_f, strike_f, mat_f, r_f, sig, q_f)) - price_f

    lo = 1e-12
    f_lo = _obj(lo)
    if abs(f_lo) <= tol:
        return lo
    if f_lo > 0.0:
        # Numerical floor: price is indistinguishable from intrinsic at sigma = 1e-12
        return 0.0

    hi = 1.0
    f_hi = _obj(hi)
    while f_hi < 0.0 and hi < 100.0:
        hi *= 2.0
        f_hi = _obj(hi)

    if f_hi < 0.0:
        raise ValueError(
            f"Could not bracket implied volatility up to sigma={hi} for price={price_f:.12g}."
        )

    return float(brentq(_obj, lo, hi, xtol=tol, rtol=tol, maxiter=max_iter))


# ---------------------------------------------------------------------------
# 2. Heston Semi-Analytical Call Pricer (Albrecher Little Trap + Lewis 2001)
# ---------------------------------------------------------------------------


def _validate_heston_params(
    maturity: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
) -> None:
    if not all(math.isfinite(x) for x in (maturity, v0, kappa_v, theta_v, sigma_v, rho_sv)):
        raise ValueError("All Heston parameters must be finite.")
    if maturity < 0.0:
        raise ValueError(f"maturity must be >= 0, got {maturity}.")
    if v0 < 0.0:
        raise ValueError(f"v0 must be >= 0, got {v0}.")
    if kappa_v <= 0.0:
        raise ValueError(f"kappa_v must be > 0, got {kappa_v}.")
    if theta_v < 0.0:
        raise ValueError(f"theta_v must be >= 0, got {theta_v}.")
    if sigma_v < 0.0:
        raise ValueError(f"sigma_v must be >= 0, got {sigma_v}.")
    if abs(rho_sv) >= 1.0:
        raise ValueError(f"|rho_sv| must be < 1, got {rho_sv}.")


def heston_char_fn(
    u: complex | float | np.ndarray,
    maturity: float,
    r: float,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
) -> complex | np.ndarray:
    """Characteristic function E[exp(i * u * ln(S_T / S_0))] under Heston dynamics.

    Uses the numerically stable Albrecher et al. (2007) ("little Heston trap")
    formulation with decaying exponential ``exp(-d * T)`` so there are no branch-cut
    discontinuities even for long maturities.
    """
    _validate_heston_params(maturity, v0, kappa_v, theta_v, sigma_v, rho_sv)
    is_scalar = np.ndim(u) == 0
    u_raw = np.asarray(u, dtype=np.complex128)
    orig_shape = u_raw.shape
    u_arr = u_raw.reshape(-1)

    if maturity == 0.0:
        out = np.ones_like(u_arr, dtype=np.complex128).reshape(orig_shape)
        return complex(out.item()) if is_scalar else out

    # Deterministic-variance limit when sigma_v is negligible (avoids 0/0 cancellation)
    if sigma_v < 1e-7:
        e_kt = math.exp(-kappa_v * maturity)
        int_v = theta_v * maturity + (v0 - theta_v) * (1.0 - e_kt) / kappa_v
        exponent = 1j * u_arr * (r - q) * maturity - 0.5 * (u_arr * u_arr + 1j * u_arr) * int_v
        out = np.exp(exponent).reshape(orig_shape)
        return complex(out.item()) if is_scalar else out

    sig2 = sigma_v * sigma_v
    u_quad = u_arr * u_arr + 1j * u_arr
    alpha = kappa_v - rho_sv * sigma_v * 1j * u_arr
    # Principal square root has Re(d) >= 0 so exp(-d * T) is bounded in magnitude by 1.
    d = np.sqrt(alpha * alpha + sig2 * u_quad)
    alpha_plus_d = alpha + d

    # Rationalized (alpha - d) / sigma_v^2 = -(u^2 + i*u) / (alpha + d) avoids all
    # catastrophic cancellation as sigma_v -> 0.
    neg_ratio = -u_quad / alpha_plus_d
    g_tilde = u_quad / (alpha_plus_d * alpha_plus_d)  # g = -sig2 * g_tilde
    g = -sig2 * g_tilde
    exp_neg_dt = np.exp(-d * maturity)
    one_minus_e = -np.expm1(-d * maturity)  # 1 - exp(-d * T)

    # Compute log((1 - g * exp(-d*T)) / (1 - g)) / sigma_v^2 stably across all |g|
    w_tilde = g_tilde * one_minus_e / (1.0 - g)
    w = -sig2 * w_tilde
    small_w = np.abs(w) < 1e-4
    log_over_sig2 = np.empty_like(w, dtype=np.complex128)
    if np.any(small_w):
        ws = w[small_w]
        log_over_sig2[small_w] = -w_tilde[small_w] * (
            1.0 - 0.5 * ws + (ws * ws) / 3.0 - (ws * ws * ws) / 4.0
        )
    if np.any(~small_w):
        log_over_sig2[~small_w] = np.log1p(w[~small_w]) / sig2

    c_term = 1j * u_arr * (r - q) * maturity + kappa_v * theta_v * (
        neg_ratio * maturity - 2.0 * log_over_sig2
    )
    d_term = neg_ratio * (one_minus_e / (1.0 - g * exp_neg_dt))
    out = np.exp(c_term + d_term * v0).reshape(orig_shape)

    if is_scalar:
        return complex(out.item())
    return out


def heston_call_price(
    spot: float,
    strike: float,
    maturity: float,
    r: float,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
) -> float:
    """European call option price under Heston dynamics via Lewis (2001) quadrature.

    Uses adaptive quadrature (``scipy.integrate.quad``) on the Lewis (2001) formula:
        C = S*e^{-qT} - (sqrt(S*K)*e^{-(r+q)T/2} / pi)
            * int_0^inf Re[exp(i*u*k) * phi_0(u - i/2)] / (u^2 + 1/4) du
    where k = ln(S/K) + (r - q)*T and phi_0 is the forward characteristic function.
    """
    return _lewis_call_price(
        spot, strike, maturity, r, q, v0, kappa_v, theta_v, sigma_v, rho_sv, extra_variance=0.0
    )


def _rate_variance_cutoff(phi_0: np.ndarray, extra_variance: float) -> int:
    """Number of leading ``_GL_U`` nodes to keep when the extra variance is negative.

    ``rho_sr < 0`` can make the extra variance negative. The factor
    ``exp(-(u^2 + 1/4) * extra / 2)`` then grows like a Gaussian and eventually beats the
    exponential decay of the Heston characteristic function, so the Lewis integral is only
    asymptotic. It is cut where the integrand's modulus is smallest, which is the optimal
    truncation; a warning is raised if the modulus there is not negligible.
    """
    log_mod = np.log(np.maximum(np.abs(phi_0), 1e-300)) - 0.5 * extra_variance * (_GL_U * _GL_U + 0.25)
    n_keep = int(np.argmin(log_mod)) + 1
    if n_keep < _GL_N and log_mod[n_keep - 1] > math.log(1e-6):
        warnings.warn(
            "Negative stochastic-rate variance adjustment is too large for the H1-HW "
            f"approximation (truncated integrand modulus {math.exp(log_mod[n_keep - 1]):.1e}); "
            "the hybrid price may be inaccurate.",
            RuntimeWarning,
            stacklevel=4,
        )
    return n_keep


def _lewis_call_price(
    spot: float,
    strike: float,
    maturity: float,
    r: float,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
    extra_variance: float,
) -> float:
    """Adaptive Lewis pricer with deterministic total variance ``extra_variance`` added."""
    spot_f = float(spot)
    strike_f = float(strike)
    mat_f = float(maturity)
    r_f = float(r)
    q_f = float(q)

    if spot_f <= 0.0 or strike_f <= 0.0:
        raise ValueError(f"spot ({spot_f}) and strike ({strike_f}) must be > 0.")
    _validate_heston_params(mat_f, v0, kappa_v, theta_v, sigma_v, rho_sv)

    disc_s = spot_f * math.exp(-q_f * mat_f)
    disc_k = strike_f * math.exp(-r_f * mat_f)
    if mat_f == 0.0:
        return max(spot_f - strike_f, 0.0)

    if sigma_v < 1e-7:
        e_kt = math.exp(-kappa_v * mat_f)
        avg_v = (theta_v * mat_f + (v0 - theta_v) * (1.0 - e_kt) / kappa_v) / mat_f
        avg_v += extra_variance / mat_f
        return float(bs_call_price(spot_f, strike_f, mat_f, r_f, math.sqrt(max(avg_v, 0.0)), q_f))

    k_log = math.log(spot_f / strike_f) + (r_f - q_f) * mat_f
    prefactor = math.sqrt(spot_f * strike_f) * math.exp(-0.5 * (r_f + q_f) * mat_f) / math.pi

    def _integrand(u_val: float) -> float:
        z = complex(u_val, -0.5)
        phi_0 = heston_char_fn(z, mat_f, 0.0, 0.0, v0, kappa_v, theta_v, sigma_v, rho_sv)
        if extra_variance != 0.0:
            # z^2 + i*z = u^2 + 1/4 on the Lewis contour z = u - i/2
            phi_0 *= math.exp(-0.5 * extra_variance * (u_val * u_val + 0.25))
        val = np.exp(1j * u_val * k_log) * phi_0
        return float(val.real) / (u_val * u_val + 0.25)

    u_max = np.inf
    if extra_variance < 0.0:
        phi_nodes = np.asarray(
            heston_char_fn(_GL_U - 0.5j, mat_f, 0.0, 0.0, v0, kappa_v, theta_v, sigma_v, rho_sv)
        )
        u_max = float(_GL_U[_rate_variance_cutoff(phi_nodes, extra_variance) - 1])

    integral, _ = quad(_integrand, 0.0, u_max, epsabs=1e-12, epsrel=1e-11, limit=200)
    price = disc_s - prefactor * integral
    lower = max(disc_s - disc_k, 0.0)
    return float(np.clip(price, lower, disc_s))


def _normalize_rate_vector(r: float | np.ndarray, n_maturities: int) -> np.ndarray:
    r_arr = np.asarray(r, dtype=np.float64)
    if r_arr.ndim == 0:
        return np.full(n_maturities, float(r_arr.item()), dtype=np.float64)
    if r_arr.shape != (n_maturities,):
        raise ValueError(
            f"r must be a scalar or 1D array of length {n_maturities}, got shape {r_arr.shape}."
        )
    return r_arr


def heston_call_surface(
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float | np.ndarray,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
) -> np.ndarray:
    """Vectorized Heston call price surface on a ``(len(maturities), len(strikes))`` grid.

    ``r`` may be a scalar flat rate or a 1D array of per-maturity continuously compounded
    zero yields of shape ``(len(maturities),)``.
    """
    return _lewis_call_surface(
        spot, strikes, maturities, r, q, v0, kappa_v, theta_v, sigma_v, rho_sv, extra_variance=None
    )


def _lewis_call_surface(
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float | np.ndarray,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
    extra_variance: np.ndarray | None,
) -> np.ndarray:
    """Vectorized Lewis pricer; ``extra_variance`` is added total variance per maturity."""
    spot_f = float(spot)
    q_f = float(q)
    mats = np.asarray(maturities, dtype=np.float64).reshape(-1)
    ks = np.asarray(strikes, dtype=np.float64).reshape(-1)

    if spot_f <= 0.0 or np.any(ks <= 0.0):
        raise ValueError("spot and all strikes must be > 0.")
    if np.any(mats < 0.0):
        raise ValueError("All maturities must be >= 0.")
    _validate_heston_params(float(np.max(mats)) if mats.size else 0.0, v0, kappa_v, theta_v, sigma_v, rho_sv)

    r_vec = _normalize_rate_vector(r, mats.size)
    surface = np.empty((mats.size, ks.size), dtype=np.float64)
    z_nodes = _GL_U - 0.5j  # shape (_GL_N,)

    for i, mat in enumerate(mats):
        r_i = float(r_vec[i])
        extra = 0.0 if extra_variance is None else float(extra_variance[i])
        disc_s = spot_f * math.exp(-q_f * mat)
        disc_k = ks * math.exp(-r_i * mat)
        lower = np.maximum(disc_s - disc_k, 0.0)

        if mat == 0.0:
            surface[i] = np.maximum(spot_f - ks, 0.0)
            continue

        if sigma_v < 1e-7:
            e_kt = math.exp(-kappa_v * mat)
            avg_v = (theta_v * mat + (v0 - theta_v) * (1.0 - e_kt) / kappa_v) / mat
            avg_v += extra / mat
            surface[i] = bs_call_price(spot_f, ks, mat, r_i, math.sqrt(max(avg_v, 0.0)), q_f)
            continue

        phi_0 = np.asarray(
            heston_char_fn(z_nodes, float(mat), 0.0, 0.0, v0, kappa_v, theta_v, sigma_v, rho_sv),
            dtype=np.complex128,
        )  # shape (_GL_N,)
        if extra != 0.0:
            n_keep = _rate_variance_cutoff(phi_0, extra) if extra < 0.0 else _GL_N
            damped = np.zeros_like(phi_0)
            damped[:n_keep] = phi_0[:n_keep] * np.exp(
                -0.5 * extra * (_GL_U[:n_keep] * _GL_U[:n_keep] + 0.25)
            )
            phi_0 = damped
        weighted_phi = phi_0 * _GL_WEIGHT_OVER_DENOM  # shape (_GL_N,)

        k_log = np.log(spot_f / ks) + (r_i - q_f) * mat  # shape (N_K,)
        # Matrix-vector product across quadrature nodes and strikes
        phase = np.exp(1j * np.outer(k_log, _GL_U))  # shape (N_K, _GL_N)
        integrals = np.real(phase @ weighted_phi)  # shape (N_K,)

        prefactor = np.sqrt(spot_f * ks) * math.exp(-0.5 * (r_i + q_f) * mat) / math.pi
        prices = disc_s - prefactor * integrals
        surface[i] = np.clip(prices, lower, disc_s)

    return surface


def heston_iv_surface(
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float | np.ndarray,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
    tol: float = 1e-10,
) -> np.ndarray:
    """Compute Black-Scholes implied volatility surface for Heston call prices.

    Returns an array of shape ``(len(maturities), len(strikes))``.
    """
    mats = np.asarray(maturities, dtype=np.float64).reshape(-1)
    ks = np.asarray(strikes, dtype=np.float64).reshape(-1)
    if np.any(mats <= 0.0):
        raise ValueError("All maturities must be > 0 for implied volatility surface.")

    r_vec = _normalize_rate_vector(r, mats.size)
    prices = heston_call_surface(spot, ks, mats, r_vec, q, v0, kappa_v, theta_v, sigma_v, rho_sv)
    return _invert_iv_surface(prices, spot, ks, mats, r_vec, q, tol)


def _invert_iv_surface(
    prices: np.ndarray,
    spot: float,
    ks: np.ndarray,
    mats: np.ndarray,
    r_vec: np.ndarray,
    q: float,
    tol: float,
) -> np.ndarray:
    ivs = np.empty_like(prices)
    for i, mat in enumerate(mats):
        r_i = float(r_vec[i])
        for j, k_val in enumerate(ks):
            ivs[i, j] = bs_implied_vol(
                float(prices[i, j]),
                float(spot),
                float(k_val),
                float(mat),
                r_i,
                float(q),
                tol=tol,
            )
    return ivs


# ---------------------------------------------------------------------------
# 3. Hull-White 1F Analytical Zero-Coupon Bond & Caplet/Floorlet Pricer
#    Matches constant-theta_r OU dynamics in pinnsurance.sim.paths:
#        dr_t = kappa_r * (theta_r - r_t) dt + sigma_r dW_t^r
# ---------------------------------------------------------------------------


def hw1f_b(t: float, T: float, kappa_r: float) -> float:
    """Hull-White 1F / Vasicek bond loading B(t, T) = (1 - exp(-kappa_r * (T - t))) / kappa_r."""
    tau = float(T) - float(t)
    if tau < 0.0:
        raise ValueError(f"Bond maturity T ({T}) must be >= t ({t}).")
    kr = float(kappa_r)
    if kr < 0.0:
        raise ValueError(f"kappa_r must be >= 0, got {kr}.")
    if tau == 0.0:
        return 0.0
    x = kr * tau
    if x < 1e-6:
        # Smooth Taylor expansion around kappa_r = 0
        return tau * (1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0)
    return -math.expm1(-x) / kr


def hw1f_zcb_price(
    r0: float,
    kappa_r: float,
    theta_r: float,
    sigma_r: float,
    t: float,
    T: float,
) -> float:
    """Analytical zero-coupon bond price P(t, T) under constant-theta_r HW1F / Vasicek."""
    r0_f = float(r0)
    kr = float(kappa_r)
    tr = float(theta_r)
    sr = float(sigma_r)
    tau = float(T) - float(t)

    if not all(math.isfinite(x) for x in (r0_f, kr, tr, sr, tau)):
        raise ValueError("All HW1F ZCB inputs must be finite.")
    if tau < 0.0:
        raise ValueError(f"Bond maturity T ({T}) must be >= t ({t}).")
    if kr < 0.0:
        raise ValueError(f"kappa_r must be >= 0, got {kr}.")
    if sr < 0.0:
        raise ValueError(f"sigma_r must be >= 0, got {sr}.")
    if tau == 0.0:
        return 1.0

    b_val = hw1f_b(t, T, kr)
    x = kr * tau
    if x < 1e-4:
        # Exact small-(kappa_r * tau) series avoiding 1/kappa_r^2 cancellation:
        #   ln A = theta_r * (B - tau) + sigma_r^2 * tau^3 * (1/6 - x/8 + 7*x^2/120 - ...)
        conv_term = (sr * sr) * (tau ** 3) * (1.0 / 6.0 - x / 8.0 + 7.0 * x * x / 120.0)
        ln_a = tr * (b_val - tau) + conv_term
    else:
        ln_a = (tr - (sr * sr) / (2.0 * kr * kr)) * (b_val - tau) - (sr * sr) / (4.0 * kr) * (b_val * b_val)

    return math.exp(ln_a - b_val * r0_f)


def hw1f_zcb_option_price(
    r0: float,
    kappa_r: float,
    theta_r: float,
    sigma_r: float,
    expiry: float,
    bond_maturity: float,
    strike: float,
    is_call: bool = True,
) -> float:
    """Exact Jamshidian / Gaussian European option price on a zero-coupon bond at t = 0."""
    t1 = float(expiry)
    t2 = float(bond_maturity)
    k_val = float(strike)
    kr = float(kappa_r)
    sr = float(sigma_r)

    if t1 < 0.0 or t2 < t1:
        raise ValueError(f"Require 0 <= expiry ({t1}) <= bond_maturity ({t2}).")
    if k_val <= 0.0:
        raise ValueError(f"strike must be > 0, got {k_val}.")
    if kr < 0.0 or sr < 0.0:
        raise ValueError(f"kappa_r ({kr}) and sigma_r ({sr}) must be >= 0.")

    p1 = hw1f_zcb_price(r0, kr, theta_r, sr, 0.0, t1)
    p2 = hw1f_zcb_price(r0, kr, theta_r, sr, 0.0, t2)

    b12 = hw1f_b(t1, t2, kr)
    if t1 == 0.0 or sr == 0.0 or b12 == 0.0:
        if is_call:
            return max(p2 - k_val * p1, 0.0)
        return max(k_val * p1 - p2, 0.0)

    x = 2.0 * kr * t1
    if x < 1e-6:
        var_factor = t1 * (1.0 - 0.5 * x + (x * x) / 6.0)
    else:
        var_factor = -math.expm1(-x) / (2.0 * kr)
    sigma_p = sr * math.sqrt(var_factor) * b12

    if sigma_p <= 1e-15:
        if is_call:
            return max(p2 - k_val * p1, 0.0)
        return max(k_val * p1 - p2, 0.0)

    h = math.log(p2 / (p1 * k_val)) / sigma_p + 0.5 * sigma_p
    if is_call:
        return float(p2 * ndtr(h) - k_val * p1 * ndtr(h - sigma_p))
    return float(k_val * p1 * ndtr(-h + sigma_p) - p2 * ndtr(-h))


def hw1f_caplet_price(
    r0: float,
    kappa_r: float,
    theta_r: float,
    sigma_r: float,
    reset_time: float,
    pay_time: float,
    cap_rate: float,
    notional: float = 1.0,
) -> float:
    """Exact Hull-White 1F LIBOR caplet price via ZCB put-option equivalence.

    A caplet on [T_1, T_2] with accrual delta = T_2 - T_1 and cap rate K_cap equals
    ``notional * (1 + delta * K_cap)`` units of a ZCB put expiring at T_1 on a bond
    maturing at T_2 with strike ``1 / (1 + delta * K_cap)``.
    """
    t1 = float(reset_time)
    t2 = float(pay_time)
    delta = t2 - t1
    if t1 < 0.0 or delta <= 0.0:
        raise ValueError(f"Require 0 <= reset_time ({t1}) < pay_time ({t2}).")
    if notional < 0.0:
        raise ValueError(f"notional must be >= 0, got {notional}.")
    scale = 1.0 + delta * float(cap_rate)
    if scale <= 0.0:
        raise ValueError(f"1 + (pay_time - reset_time) * cap_rate must be > 0, got {scale}.")

    zcb_strike = 1.0 / scale
    zbp = hw1f_zcb_option_price(
        r0=r0,
        kappa_r=kappa_r,
        theta_r=theta_r,
        sigma_r=sigma_r,
        expiry=t1,
        bond_maturity=t2,
        strike=zcb_strike,
        is_call=False,
    )
    return float(notional * scale * zbp)


# ---------------------------------------------------------------------------
# 4. Hybrid Heston + HW1F pricing (Grzelak & Oosterlee 2011, H1-HW)
#
#    ``pinnsurance.sim.paths`` simulates, under the risk-neutral measure Q,
#        dS/S = (r - q) dt + sqrt(v) dW_S        (q = 0 there, fees handled separately)
#        dv   = kappa_v (theta_v - v) dt + xi sqrt(v) dW_v
#        dr   = kappa_r (theta_r - r) dt + sigma_r dW_r
#    with correlations (rho_sv, rho_sr, rho_vr). The bond has dP/P = r dt - sigma_r B dW_r,
#    so under the T-forward measure Q^T the forward F(t,T) = S e^{-q(T-t)} / P(t,T) is a
#    martingale with
#        dF/F = sqrt(v) dW_S^T + sigma_r B(t,T) dW_r^T,
#        (dF/F)^2 / dt = v + 2 rho_sr sigma_r B sqrt(v) + sigma_r^2 B^2.
#    H1-HW replaces sqrt(v_t) by E[sqrt(v_t)] in the cross term, so both rate terms are
#    deterministic variance D(T) and multiply the Heston characteristic function by
#        exp(-(u^2 + i u) D(T) / 2),
#    which equals 1 at u = 0 and u = -i (martingale normalization is preserved).
#
#    Under Q^T the variance also gains the drift -rho_vr xi sigma_r B sqrt(v), and
#    d<ln F, v> gains +rho_vr xi sigma_r B sqrt(v). Both vanish identically for the default
#    rho_vr = 0 and are omitted here; for rho_vr != 0 this is a first-order-in-rho_vr error.
# ---------------------------------------------------------------------------


def _cir_expected_sqrt(
    t: np.ndarray, v0: float, kappa_v: float, theta_v: float, xi: float
) -> np.ndarray:
    """E[sqrt(v_t)] for the CIR process, from its exact Laplace transform.

    Uses E[sqrt(X)] = pi^{-1/2} * int_0^inf (1 - E[exp(-y^2 X)]) / y^2 dy. This is preferred
    to the Grzelak-Oosterlee closed form sqrt(E[v] - Var[v] / (4 E[v])), which degrades (and
    can have a negative radicand) when the Feller condition is strongly violated.
    """
    t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
    decayed_v0 = v0 * np.exp(-kappa_v * t_arr)
    one_minus_e = -np.expm1(-kappa_v * t_arr)
    mean = decayed_v0 + theta_v * one_minus_e
    if xi < 1e-7:
        return np.sqrt(mean)

    out = np.zeros_like(mean)
    pos = mean > 0.0
    if not np.any(pos):
        return out
    scale = 1.0 / np.sqrt(mean[pos])[:, None]
    y_sq = (scale * _SQRT_Y) ** 2
    two_c_s = xi * xi * one_minus_e[pos][:, None] / (2.0 * kappa_v) * y_sq
    log_laplace = (
        -(2.0 * kappa_v * theta_v / (xi * xi)) * np.log1p(two_c_s)
        - decayed_v0[pos][:, None] * y_sq / (1.0 + two_c_s)
    )
    integrand = -np.expm1(log_laplace) / y_sq
    out[pos] = (integrand * scale) @ _SQRT_DY / math.sqrt(math.pi)
    return out


def hw1f_integrated_rate_variance(
    kappa_r: float,
    sigma_r: float,
    maturity: float,
    *,
    v0: float | None = None,
    kappa_v: float | None = None,
    theta_v: float | None = None,
    xi: float | None = None,
    rho_sr: float = 0.0,
) -> float:
    """Stochastic-rate contribution D(T) to the total log-variance of the T-forward stock.

    ``D(T) = sigma_r^2 int_0^T B(t,T)^2 dt + 2 rho_sr sigma_r int_0^T E[sqrt(v_t)] B(t,T) dt``.
    The first (pure bond) term is exact and in closed form. The second needs the CIR
    parameters ``(v0, kappa_v, theta_v, xi)``, which are required only if ``rho_sr != 0``
    (and ``sigma_r > 0``). ``D(T)`` can be negative when ``rho_sr < 0``.
    """
    kr, sr, mat, rho = float(kappa_r), float(sigma_r), float(maturity), float(rho_sr)
    if not all(math.isfinite(x) for x in (kr, sr, mat, rho)):
        raise ValueError("All rate-variance inputs must be finite.")
    if kr < 0.0 or sr < 0.0 or mat < 0.0:
        raise ValueError(f"kappa_r ({kr}), sigma_r ({sr}) and maturity ({mat}) must be >= 0.")
    if abs(rho) >= 1.0:
        raise ValueError(f"|rho_sr| must be < 1, got {rho}.")
    if sr == 0.0 or mat == 0.0:
        return 0.0

    x = kr * mat
    if x < 0.5:
        # Series of int_0^1 ((1 - e^{-x s}) / x)^2 ds; avoids 1/x^3 cancellation as kappa_r -> 0
        int_b2 = mat ** 3 * math.fsum(
            (-1.0) ** n * (2.0 ** n - 2.0) / math.factorial(n) * x ** (n - 2) / (n + 1)
            for n in range(2, 22)
        )
    else:
        int_b2 = (mat + 2.0 * math.expm1(-x) / kr - math.expm1(-2.0 * x) / (2.0 * kr)) / (kr * kr)
    total = sr * sr * int_b2

    if rho != 0.0:
        if v0 is None or kappa_v is None or theta_v is None or xi is None:
            raise ValueError("v0, kappa_v, theta_v and xi are required when rho_sr != 0.")
        _validate_heston_params(mat, float(v0), float(kappa_v), float(theta_v), float(xi), 0.0)
        t_nodes = mat * _TIME_FRAC
        tau = mat - t_nodes
        b_nodes = -np.expm1(-kr * tau) / kr if kr > 1e-10 else tau
        e_sqrt = _cir_expected_sqrt(t_nodes, float(v0), float(kappa_v), float(theta_v), float(xi))
        total += 2.0 * rho * sr * mat * float(np.sum(_TIME_DFRAC * b_nodes * e_sqrt))
    return float(total)


def heston_hw_char_fn(
    u: complex | float | np.ndarray,
    maturity: float,
    r: float,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
    *,
    kappa_r: float = 0.0,
    sigma_r: float = 0.0,
    rho_sr: float = 0.0,
) -> complex | np.ndarray:
    """H1-HW characteristic function E^T[exp(i u ln(S_T / S_0))] under the T-forward measure.

    ``r`` is the zero yield ``-ln P(0,T) / T``. For ``rho_sr < 0`` the rate variance may be
    negative; the formula is then a formal approximation that grows for large real ``u``.
    """
    phi = heston_char_fn(u, maturity, r, q, v0, kappa_v, theta_v, sigma_v, rho_sv)
    extra = hw1f_integrated_rate_variance(
        kappa_r, sigma_r, maturity, v0=v0, kappa_v=kappa_v, theta_v=theta_v, xi=sigma_v, rho_sr=rho_sr
    )
    if extra == 0.0:
        return phi
    u_arr = np.asarray(u, dtype=np.complex128)
    out = phi * np.exp(-0.5 * (u_arr * u_arr + 1j * u_arr) * extra)
    return complex(out) if np.ndim(u) == 0 else out


def heston_hw_call_price(
    spot: float,
    strike: float,
    maturity: float,
    r: float,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
    *,
    kappa_r: float = 0.0,
    sigma_r: float = 0.0,
    rho_sr: float = 0.0,
) -> float:
    """European call under hybrid Heston + HW1F (H1-HW), by adaptive Lewis quadrature.

    ``r`` is the zero yield ``-ln P(0,T) / T``, not the short rate. Assumes ``rho_vr = 0``.
    """
    extra = hw1f_integrated_rate_variance(
        kappa_r, sigma_r, maturity, v0=v0, kappa_v=kappa_v, theta_v=theta_v, xi=sigma_v, rho_sr=rho_sr
    )
    return _lewis_call_price(
        spot, strike, maturity, r, q, v0, kappa_v, theta_v, sigma_v, rho_sv, extra_variance=extra
    )


def heston_hw_call_surface(
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float | np.ndarray,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
    *,
    kappa_r: float = 0.0,
    sigma_r: float = 0.0,
    rho_sr: float = 0.0,
) -> np.ndarray:
    """Vectorized H1-HW call surface of shape ``(len(maturities), len(strikes))``.

    ``r`` holds zero yields ``-ln P(0,T) / T`` (scalar or one per maturity).
    """
    mats = np.asarray(maturities, dtype=np.float64).reshape(-1)
    extra = np.array(
        [
            hw1f_integrated_rate_variance(
                kappa_r, sigma_r, float(m), v0=v0, kappa_v=kappa_v, theta_v=theta_v, xi=sigma_v, rho_sr=rho_sr
            )
            for m in mats
        ],
        dtype=np.float64,
    )
    return _lewis_call_surface(
        spot, strikes, mats, r, q, v0, kappa_v, theta_v, sigma_v, rho_sv, extra_variance=extra
    )


def heston_hw_iv_surface(
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float | np.ndarray,
    q: float,
    v0: float,
    kappa_v: float,
    theta_v: float,
    sigma_v: float,
    rho_sv: float,
    *,
    kappa_r: float = 0.0,
    sigma_r: float = 0.0,
    rho_sr: float = 0.0,
    tol: float = 1e-10,
) -> np.ndarray:
    """Black-Scholes implied volatilities of :func:`heston_hw_call_surface` prices."""
    mats = np.asarray(maturities, dtype=np.float64).reshape(-1)
    ks = np.asarray(strikes, dtype=np.float64).reshape(-1)
    if np.any(mats <= 0.0):
        raise ValueError("All maturities must be > 0 for implied volatility surface.")
    r_vec = _normalize_rate_vector(r, mats.size)
    prices = heston_hw_call_surface(
        spot, ks, mats, r_vec, q, v0, kappa_v, theta_v, sigma_v, rho_sv,
        kappa_r=kappa_r, sigma_r=sigma_r, rho_sr=rho_sr,
    )
    return _invert_iv_surface(prices, spot, ks, mats, r_vec, q, tol)


def _rate_variance_summary(
    params: HestonHWParams, maturities: np.ndarray, r_eff: np.ndarray, applied: bool
) -> dict[str, Any]:
    """Size of the stochastic-rate variance terms per maturity (JSON-serializable)."""
    rate_kw = {"kappa_r": params.kappa_r, "sigma_r": params.sigma_r, "rho_sr": params.rho_sr}
    heston = (params.v0, params.kappa_v, params.theta_v, params.xi, params.rho_sv)
    total_var, iv_shift = [], []
    for mat, r_i in zip(maturities, r_eff):
        total_var.append(
            1e4 * hw1f_integrated_rate_variance(
                params.kappa_r, params.sigma_r, float(mat), v0=params.v0, kappa_v=params.kappa_v,
                theta_v=params.theta_v, xi=params.xi, rho_sr=params.rho_sr,
            )
        )
        atm_forward = np.array([math.exp(float(r_i) * float(mat))])  # spot = 1, q = 0
        grid = (1.0, atm_forward, np.array([mat]), float(r_i), 0.0, *heston)
        iv_shift.append(
            1e4 * float((heston_hw_iv_surface(*grid, **rate_kw) - heston_iv_surface(*grid))[0, 0])
        )
    return {
        "applied": bool(applied),
        "maturities": [float(m) for m in maturities],
        "total_variance_bps": total_var,
        "atm_iv_shift_bps": iv_shift,
        "max_abs_atm_iv_shift_bps": float(np.max(np.abs(iv_shift))),
    }


# ---------------------------------------------------------------------------
# 5. Joint / Two-Stage Market Calibrator & Synthetic Market Data Generator
# ---------------------------------------------------------------------------


def _rho_sv_pd_bounds(rho_sr: float, rho_vr: float, eps: float = 1e-4) -> tuple[float, float]:
    """Compute exact strict positive-definiteness interval for rho_sv given (rho_sr, rho_vr)."""
    if abs(rho_sr) >= 1.0 or abs(rho_vr) >= 1.0:
        raise ValueError(f"|rho_sr| ({rho_sr}) and |rho_vr| ({rho_vr}) must be < 1.")
    center = rho_sr * rho_vr
    half_width = math.sqrt((1.0 - rho_sr * rho_sr) * (1.0 - rho_vr * rho_vr))
    lo = max(-0.999, center - half_width + eps)
    hi = min(0.999, center + half_width - eps)
    if lo >= hi:
        raise ValueError(
            f"No strictly PD correlation matrix exists for rho_sr={rho_sr}, rho_vr={rho_vr}."
        )
    return lo, hi


def _extract_guess(
    initial_guess: dict[str, float] | HestonHWParams | None,
    key: str,
    default: float,
    alt_key: str | None = None,
) -> float:
    if initial_guess is None:
        return default
    if isinstance(initial_guess, HestonHWParams):
        attr = alt_key if (alt_key is not None and hasattr(initial_guess, alt_key)) else key
        return float(getattr(initial_guess, attr, default))
    if key in initial_guess:
        return float(initial_guess[key])
    if alt_key is not None and alt_key in initial_guess:
        return float(initial_guess[alt_key])
    return default


def generate_synthetic_market_data(
    true_params: HestonHWParams,
    spot: float = 1.0,
    q: float = 0.0,
    maturities: np.ndarray | None = None,
    strikes: np.ndarray | None = None,
    zcb_maturities: np.ndarray | None = None,
    caplet_resets: np.ndarray | None = None,
    caplet_pays: np.ndarray | None = None,
    caplet_rates: np.ndarray | None = None,
    iv_noise_bps: float = 0.0,
    zcb_noise_bps: float = 0.0,
    seed: int = 2026,
    hybrid_rate_variance: bool = True,
) -> dict[str, Any]:
    """Generate a reproducible synthetic Heston + HW1F market dataset for calibration.

    With ``hybrid_rate_variance=True`` option prices include the H1-HW stochastic-rate
    variance terms; ``False`` gives pure Heston prices on the HW1F zero curve.
    """
    mats = (
        np.array([0.25, 0.5, 1.0, 2.0, 5.0], dtype=np.float64)
        if maturities is None
        else np.asarray(maturities, dtype=np.float64)
    )
    ks = (
        spot * np.array([0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20], dtype=np.float64)
        if strikes is None
        else np.asarray(strikes, dtype=np.float64)
    )
    zcb_mats = (
        np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0], dtype=np.float64)
        if zcb_maturities is None
        else np.asarray(zcb_maturities, dtype=np.float64)
    )
    if caplet_resets is None:
        c_resets = np.array([0.5, 1.0, 2.0, 3.0, 5.0], dtype=np.float64)
        c_pays = c_resets + 0.5
    else:
        c_resets = np.asarray(caplet_resets, dtype=np.float64)
        c_pays = (
            c_resets + 0.5
            if caplet_pays is None
            else np.asarray(caplet_pays, dtype=np.float64)
        )

    market_zcb_prices = np.array(
        [
            hw1f_zcb_price(
                true_params.r0,
                true_params.kappa_r,
                true_params.theta_r,
                true_params.sigma_r,
                0.0,
                float(t_m),
            )
            for t_m in zcb_mats
        ],
        dtype=np.float64,
    )

    if caplet_rates is None:
        # ATM forward LIBOR rates for each caplet interval
        c_rates = np.empty_like(c_resets)
        for idx, (t1, t2) in enumerate(zip(c_resets, c_pays)):
            p1 = hw1f_zcb_price(
                true_params.r0, true_params.kappa_r, true_params.theta_r, true_params.sigma_r, 0.0, float(t1)
            )
            p2 = hw1f_zcb_price(
                true_params.r0, true_params.kappa_r, true_params.theta_r, true_params.sigma_r, 0.0, float(t2)
            )
            c_rates[idx] = (p1 / p2 - 1.0) / float(t2 - t1)
    else:
        c_rates = np.asarray(caplet_rates, dtype=np.float64)

    caplet_prices = np.array(
        [
            hw1f_caplet_price(
                true_params.r0,
                true_params.kappa_r,
                true_params.theta_r,
                true_params.sigma_r,
                float(t1),
                float(t2),
                float(k_r),
            )
            for t1, t2, k_r in zip(c_resets, c_pays, c_rates)
        ],
        dtype=np.float64,
    )

    # Effective zero yields at each option maturity from the true HW1F curve
    r_eff = np.array(
        [
            -math.log(
                hw1f_zcb_price(
                    true_params.r0,
                    true_params.kappa_r,
                    true_params.theta_r,
                    true_params.sigma_r,
                    0.0,
                    float(t_m),
                )
            )
            / float(t_m)
            for t_m in mats
        ],
        dtype=np.float64,
    )

    # sigma_r = 0 switches the rate-variance terms off exactly (pure Heston)
    surface_kwargs = dict(
        spot=spot,
        strikes=ks,
        maturities=mats,
        r=r_eff,
        q=q,
        v0=true_params.v0,
        kappa_v=true_params.kappa_v,
        theta_v=true_params.theta_v,
        sigma_v=true_params.xi,
        rho_sv=true_params.rho_sv,
        kappa_r=true_params.kappa_r,
        sigma_r=true_params.sigma_r if hybrid_rate_variance else 0.0,
        rho_sr=true_params.rho_sr,
    )
    market_calls = heston_hw_call_surface(**surface_kwargs)
    market_ivs = heston_hw_iv_surface(**surface_kwargs)

    rng = np.random.default_rng(seed)
    if iv_noise_bps > 0.0:
        market_ivs = np.maximum(market_ivs + rng.normal(0.0, iv_noise_bps * 1e-4, size=market_ivs.shape), 1e-4)
    if zcb_noise_bps > 0.0:
        market_zcb_prices = np.clip(
            market_zcb_prices + rng.normal(0.0, zcb_noise_bps * 1e-4, size=market_zcb_prices.shape),
            1e-6,
            2.0,
        )

    return {
        "spot": float(spot),
        "q": float(q),
        "maturities": mats,
        "strikes": ks,
        "r_eff": r_eff,
        "market_calls": market_calls,
        "market_ivs": market_ivs,
        "zcb_maturities": zcb_mats,
        "market_zcb_prices": market_zcb_prices,
        "caplet_resets": c_resets,
        "caplet_pays": c_pays,
        "caplet_rates": c_rates,
        "caplet_prices": caplet_prices,
        "hybrid_rate_variance": bool(hybrid_rate_variance),
    }


def calibrate_heston_hw_market(
    spot: float,
    q: float,
    maturities: np.ndarray,
    strikes: np.ndarray,
    market_ivs: np.ndarray,
    zcb_maturities: np.ndarray,
    market_zcb_prices: np.ndarray,
    caplet_resets: np.ndarray | None = None,
    caplet_pays: np.ndarray | None = None,
    caplet_rates: np.ndarray | None = None,
    caplet_prices: np.ndarray | None = None,
    rho_sr: float = 0.0,
    rho_vr: float = 0.0,
    initial_guess: dict[str, float] | HestonHWParams | None = None,
    max_nfev: int = 300,
    r0: float | None = None,
    hybrid_rate_variance: bool = True,
) -> dict[str, Any]:
    """Two-stage calibration of Heston + Hull-White 1F to rates and equity IV surface.

    Stage 1: Calibrates Hull-White 1F ``(kappa_r, theta_r, sigma_r)`` (and ``r0`` when
        not explicitly pinned and sufficient rate instruments exist) to
        ``market_zcb_prices`` and optional ``caplet_prices``.
    Stage 2: Calibrates Heston ``(v0, kappa_v, theta_v, sigma_v, rho_sv)`` to
        ``market_ivs`` using exact zero yields implied by the Stage-1 HW1F curve. With
        ``hybrid_rate_variance=True`` the model IVs also include the H1-HW stochastic-rate
        variance implied by the Stage-1 ``(kappa_r, sigma_r)`` and the supplied ``rho_sr``.

    Supply caplets when using ``hybrid_rate_variance=True`` on noisy data: zero-coupon bonds
    alone identify ``sigma_r`` only through convexity.

    Returns a dictionary containing the calibrated ``HestonHWParams`` instance and
    comprehensive fit/stability diagnostics, including ``rate_variance_adj_bps`` (total
    variance and ATM-forward IV shift per maturity; ``applied`` says whether the fit used
    it) and ``model_limitations``.
    """
    t_start = time.perf_counter()

    spot_f = float(spot)
    q_f = float(q)
    mats = np.asarray(maturities, dtype=np.float64).reshape(-1)
    ks = np.asarray(strikes, dtype=np.float64).reshape(-1)
    mkt_ivs = np.asarray(market_ivs, dtype=np.float64)
    zcb_mats = np.asarray(zcb_maturities, dtype=np.float64).reshape(-1)
    mkt_zcbs = np.asarray(market_zcb_prices, dtype=np.float64).reshape(-1)

    if spot_f <= 0.0 or np.any(ks <= 0.0):
        raise ValueError("spot and all strikes must be strictly positive.")
    if mats.size == 0 or ks.size == 0:
        raise ValueError("maturities and strikes must be non-empty.")
    if np.any(mats <= 0.0):
        raise ValueError("All option maturities must be strictly positive.")
    if mkt_ivs.shape != (mats.size, ks.size):
        raise ValueError(
            f"market_ivs must have shape {(mats.size, ks.size)}, got {mkt_ivs.shape}."
        )
    if np.any(~np.isfinite(mkt_ivs)) or np.any(mkt_ivs <= 0.0):
        raise ValueError("All market_ivs must be finite and strictly positive.")
    if zcb_mats.size == 0 or zcb_mats.shape != mkt_zcbs.shape:
        raise ValueError("zcb_maturities and market_zcb_prices must be non-empty with equal shape.")
    if np.any(zcb_mats <= 0.0) or np.any(mkt_zcbs <= 0.0):
        raise ValueError("zcb_maturities and market_zcb_prices must be strictly positive.")

    has_caplets = caplet_prices is not None
    if has_caplets:
        if caplet_resets is None or caplet_pays is None or caplet_rates is None:
            raise ValueError(
                "caplet_resets, caplet_pays, and caplet_rates must all be provided with caplet_prices."
            )
        c_resets = np.asarray(caplet_resets, dtype=np.float64).reshape(-1)
        c_pays = np.asarray(caplet_pays, dtype=np.float64).reshape(-1)
        c_rates = np.asarray(caplet_rates, dtype=np.float64).reshape(-1)
        c_prices = np.asarray(caplet_prices, dtype=np.float64).reshape(-1)
        if not (c_resets.shape == c_pays.shape == c_rates.shape == c_prices.shape):
            raise ValueError("All caplet arrays must have the same length.")
        if np.any(c_prices < 0.0):
            raise ValueError("caplet_prices must be non-negative.")
    else:
        c_resets = c_pays = c_rates = c_prices = None

    rho_lo, rho_hi = _rho_sv_pd_bounds(float(rho_sr), float(rho_vr))

    # -----------------------------------------------------------------------
    # Stage 1: Hull-White 1F Calibration
    # -----------------------------------------------------------------------
    min_idx = int(np.argmin(zcb_mats))
    short_yield_est = -math.log(float(mkt_zcbs[min_idx])) / float(zcb_mats[min_idx])
    long_idx = int(np.argmax(zcb_mats))
    long_yield_est = -math.log(float(mkt_zcbs[long_idx])) / float(zcb_mats[long_idx])

    r0_init = float(r0) if r0 is not None else _extract_guess(initial_guess, "r0", short_yield_est)
    kr_init = _extract_guess(initial_guess, "kappa_r", 0.5)
    tr_init = _extract_guess(initial_guess, "theta_r", long_yield_est)
    sr_init = _extract_guess(initial_guess, "sigma_r", 0.015)

    n_rate_obs = zcb_mats.size + (c_prices.size if has_caplets and c_prices is not None else 0)
    optimize_r0 = (r0 is None) and (n_rate_obs >= 4)

    # Caplet prices are typically O(1e-3), so weighting them up balances ZCB O(1) scale
    caplet_weight = 20.0

    def _hw_residuals(x: np.ndarray) -> np.ndarray:
        if optimize_r0:
            r0_c, kr_c, tr_c, sr_c = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        else:
            r0_c = r0_init
            kr_c, tr_c, sr_c = float(x[0]), float(x[1]), float(x[2])

        zcb_model = np.array(
            [hw1f_zcb_price(r0_c, kr_c, tr_c, sr_c, 0.0, float(tm)) for tm in zcb_mats],
            dtype=np.float64,
        )
        res_list = [zcb_model - mkt_zcbs]
        if has_caplets and c_resets is not None and c_pays is not None and c_rates is not None and c_prices is not None:
            cap_model = np.array(
                [
                    hw1f_caplet_price(r0_c, kr_c, tr_c, sr_c, float(t1), float(t2), float(kr_i))
                    for t1, t2, kr_i in zip(c_resets, c_pays, c_rates)
                ],
                dtype=np.float64,
            )
            res_list.append(caplet_weight * (cap_model - c_prices))
        return np.concatenate(res_list)

    if optimize_r0:
        hw_lb = np.array([-0.10, 1e-3, -0.10, 1e-4], dtype=np.float64)
        hw_ub = np.array([0.30, 10.0, 0.30, 0.25], dtype=np.float64)
        hw_x0 = np.clip(np.array([r0_init, kr_init, tr_init, sr_init], dtype=np.float64), hw_lb + 1e-6, hw_ub - 1e-6)
    else:
        hw_lb = np.array([1e-3, -0.10, 1e-4], dtype=np.float64)
        hw_ub = np.array([10.0, 0.30, 0.25], dtype=np.float64)
        hw_x0 = np.clip(np.array([kr_init, tr_init, sr_init], dtype=np.float64), hw_lb + 1e-6, hw_ub - 1e-6)

    res_hw = least_squares(
        _hw_residuals,
        hw_x0,
        bounds=(hw_lb, hw_ub),
        method="trf",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=max_nfev,
    )

    if optimize_r0:
        r0_hat, kappa_r_hat, theta_r_hat, sigma_r_hat = (float(v) for v in res_hw.x)
    else:
        r0_hat = r0_init
        kappa_r_hat, theta_r_hat, sigma_r_hat = (float(v) for v in res_hw.x)

    zcb_fit = np.array(
        [hw1f_zcb_price(r0_hat, kappa_r_hat, theta_r_hat, sigma_r_hat, 0.0, float(tm)) for tm in zcb_mats],
        dtype=np.float64,
    )
    zcb_rmse_bps = float(1e4 * np.sqrt(np.mean((zcb_fit - mkt_zcbs) ** 2)))

    if has_caplets and c_resets is not None and c_pays is not None and c_rates is not None and c_prices is not None:
        caplet_fit: np.ndarray | None = np.array(
            [
                hw1f_caplet_price(r0_hat, kappa_r_hat, theta_r_hat, sigma_r_hat, float(t1), float(t2), float(kr_i))
                for t1, t2, kr_i in zip(c_resets, c_pays, c_rates)
            ],
            dtype=np.float64,
        )
        caplet_rmse_bps: float | None = float(1e4 * np.sqrt(np.mean((caplet_fit - c_prices) ** 2)))
    else:
        caplet_fit = None
        caplet_rmse_bps = None

    # -----------------------------------------------------------------------
    # Stage 2: Heston Calibration using exact calibrated HW1F discounting
    # -----------------------------------------------------------------------
    r_eff = np.array(
        [
            -math.log(hw1f_zcb_price(r0_hat, kappa_r_hat, theta_r_hat, sigma_r_hat, 0.0, float(tm))) / float(tm)
            for tm in mats
        ],
        dtype=np.float64,
    )

    atm_var_est = float(np.median(mkt_ivs) ** 2)
    v0_init = _extract_guess(initial_guess, "v0", atm_var_est)
    kv_init = _extract_guess(initial_guess, "kappa_v", 2.0)
    tv_init = _extract_guess(initial_guess, "theta_v", atm_var_est)
    sv_init = _extract_guess(initial_guess, "sigma_v", 0.30, alt_key="xi")
    rho_init = _extract_guess(initial_guess, "rho_sv", -0.50)

    h_lb = np.array([1e-4, 1e-2, 1e-4, 1e-3, rho_lo], dtype=np.float64)
    h_ub = np.array([1.0, 20.0, 1.0, 3.0, rho_hi], dtype=np.float64)
    h_x0 = np.clip(
        np.array([v0_init, kv_init, tv_init, sv_init, rho_init], dtype=np.float64),
        h_lb + 1e-5,
        h_ub - 1e-5,
    )

    # sigma_r = 0 switches the rate-variance terms off exactly (pure Heston)
    rate_kwargs = {
        "kappa_r": kappa_r_hat,
        "sigma_r": sigma_r_hat if hybrid_rate_variance else 0.0,
        "rho_sr": float(rho_sr),
    }

    def _heston_residuals(x: np.ndarray) -> np.ndarray:
        v0_c, kv_c, tv_c, sv_c, rho_c = (float(val) for val in x)
        iv_model = heston_hw_iv_surface(
            spot=spot_f,
            strikes=ks,
            maturities=mats,
            r=r_eff,
            q=q_f,
            v0=v0_c,
            kappa_v=kv_c,
            theta_v=tv_c,
            sigma_v=sv_c,
            rho_sv=rho_c,
            **rate_kwargs,
            tol=1e-9,
        )
        return (iv_model - mkt_ivs).ravel()

    res_heston = least_squares(
        _heston_residuals,
        h_x0,
        bounds=(h_lb, h_ub),
        method="trf",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=max_nfev,
    )

    v0_hat, kappa_v_hat, theta_v_hat, sigma_v_hat, rho_sv_hat = (float(val) for val in res_heston.x)

    iv_fit = heston_hw_iv_surface(
        spot=spot_f,
        strikes=ks,
        maturities=mats,
        r=r_eff,
        q=q_f,
        v0=v0_hat,
        kappa_v=kappa_v_hat,
        theta_v=theta_v_hat,
        sigma_v=sigma_v_hat,
        rho_sv=rho_sv_hat,
        **rate_kwargs,
        tol=1e-10,
    )
    iv_residuals_bps = 1e4 * (iv_fit - mkt_ivs)
    iv_rmse_bps = float(np.sqrt(np.mean(iv_residuals_bps ** 2)))
    iv_max_abs_bps = float(np.max(np.abs(iv_residuals_bps)))

    params = HestonHWParams(
        v0=v0_hat,
        kappa_v=kappa_v_hat,
        theta_v=theta_v_hat,
        xi=sigma_v_hat,
        r0=r0_hat,
        kappa_r=kappa_r_hat,
        theta_r=theta_r_hat,
        sigma_r=sigma_r_hat,
        rho_sv=rho_sv_hat,
        rho_sr=float(rho_sr),
        rho_vr=float(rho_vr),
    )

    min_corr_eig = float(np.min(np.linalg.eigvalsh(params.correlation_matrix())))
    if min_corr_eig <= 0.0:
        raise ValueError(
            f"Calibrated correlation matrix is not positive definite (min eigenvalue={min_corr_eig:.6e})."
        )

    feller_ratio = float(2.0 * kappa_v_hat * theta_v_hat / (sigma_v_hat * sigma_v_hat))
    runtime_s = float(time.perf_counter() - t_start)

    return {
        "params": params,
        "iv_rmse_bps": iv_rmse_bps,
        "iv_max_abs_bps": iv_max_abs_bps,
        "zcb_rmse_bps": zcb_rmse_bps,
        "caplet_rmse_bps": caplet_rmse_bps,
        "iv_fit": iv_fit,
        "iv_residuals_bps": iv_residuals_bps,
        "zcb_fit": zcb_fit,
        "caplet_fit": caplet_fit,
        "feller_ratio": feller_ratio,
        "min_corr_eig": min_corr_eig,
        "hybrid_rate_variance": bool(hybrid_rate_variance),
        "rate_variance_adj_bps": _rate_variance_summary(params, mats, r_eff, hybrid_rate_variance),
        "model_limitations": _HYBRID_MODEL_LIMITATIONS
        + ("" if hybrid_rate_variance else _PURE_HESTON_MODEL_LIMITATIONS),
        "success": bool(res_hw.success and res_heston.success and min_corr_eig > 0.0),
        "nfev_hw": int(res_hw.nfev),
        "nfev_heston": int(res_heston.nfev),
        "runtime_s": runtime_s,
    }

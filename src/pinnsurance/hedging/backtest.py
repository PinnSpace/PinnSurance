"""Leak-free, strictly self-financing dynamic hedging backtest for GMWB liabilities.

Mathematical accounting (ZERO fee double-counting):
    Between anniversary dates t_{k-1} < t < t_k, the GMWB PDE already satisfies

        dV_t = r_t V_t dt
               + (W_t V_W) sqrt(v_t) dZ_t^S
               + V_v xi sqrt(v_t) dZ_t^v
               + V_r sigma_r dZ_t^r,

    because the management fee drag ``-alpha W_t V_W dt`` inside ``dW_t`` cancels
    against the drift term in the PDE. Hedging dollar equity exposure
    ``E_t = W_t Delta_t`` in the *gross* equity index ``S_t`` (which has ``alpha = 0``)
    replicates ``dV_t`` without ever adding ``+alpha W_t dt`` manually to ``dPi_t``.

Instruments in 4D Heston + Hull-White Delta-Vega-Rho (``pinn_dvr``):
    1. Gross equity index ``S_t``: dollar position ``E_j = w_j * delta_j``.
    2. Rolling Hull-White zero-coupon bond of maturity ``tau_b`` (default 5y):
       duration ``B_b = (1 - exp(-kappa_r * tau_b)) / kappa_r``,
       dollar position ``Q_j = rho_j / (-B_b)``,
       exact Q-martingale return ratio
       ``P_ratio = exp(r_j * dt_sub - B_b * (r_{j+1} - mu_r) - 0.5 * B_b^2 * var_r)``,
       satisfying ``E[P_ratio | F_j] = exp(r_j * dt_sub)`` identically.
    3. Zero-cost rolling variance swap of tenor ``tau_v`` (default 1y):
       sensitivity ``K_v = (1 - exp(-kappa_v * tau_v)) / (kappa_v * tau_v)``,
       notional ``N_j = vega_v_j / K_v``,
       mark-to-market increment ``N_j * K_v * (v_{j+1} - E[v_{j+1} | F_j])``.
       :mod:`pinnsurance.sim.paths` exposes ``v_{j+1} = max(Y, 0)`` for a Gaussian Euler
       draw ``Y ~ N(m, s^2)``, so the conditional mean is ``m Phi(m/s) + s phi(m/s)``.
       It exceeds the Euler drift ``m``; centering on ``m`` would give the swap a
       positive drift whenever truncation has nonnegligible probability.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
from scipy.special import ndtr

from pinnsurance.sim.paths import simulate_paths
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)


def hw_bond_duration(kappa_r: float, tau_b: float = 5.0) -> float:
    """Hull-White zero-coupon bond sensitivity B(tau_b) = (1 - exp(-kappa_r * tau_b)) / kappa_r."""
    k = float(kappa_r)
    t = float(tau_b)
    if abs(k) > 1e-12:
        return -math.expm1(-k * t) / k
    return t


def hw_conditional_moments(
    r_cur: np.ndarray,
    dt_sub: float,
    kappa_r: float,
    theta_r: float,
    sigma_r: float,
) -> tuple[np.ndarray, float]:
    """Exact conditional mean and variance of Hull-White short rate r_{j+1} given r_j."""
    k = float(kappa_r)
    th = float(theta_r)
    sig = float(sigma_r)
    h = float(dt_sub)
    if abs(k) > 1e-12:
        decay = math.exp(-k * h)
        mu_r = r_cur * decay + th * (1.0 - decay)
        var_r = (sig * sig) * (-math.expm1(-2.0 * k * h)) / (2.0 * k)
    else:
        mu_r = r_cur.copy()
        var_r = (sig * sig) * h
    return mu_r, float(var_r)


def hw_bond_return_ratio(
    r_cur: np.ndarray,
    r_next: np.ndarray,
    dt_sub: float,
    hhw_params: HestonHWParams,
    bond_maturity: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Exact Q-martingale rolling zero-coupon bond gross return P_{j+1}/P_j and duration B_b."""
    b_b = hw_bond_duration(hhw_params.kappa_r, bond_maturity)
    mu_r, var_r = hw_conditional_moments(
        r_cur,
        dt_sub=dt_sub,
        kappa_r=hhw_params.kappa_r,
        theta_r=hhw_params.theta_r,
        sigma_r=hhw_params.sigma_r,
    )
    exponent = r_cur * dt_sub - b_b * (r_next - mu_r) - 0.5 * (b_b * b_b) * var_r
    return np.exp(exponent), b_b


def varswap_sensitivity(kappa_v: float, tau_v: float = 1.0) -> float:
    """Rolling variance swap sensitivity K_v = (1 - exp(-kappa_v * tau_v)) / (kappa_v * tau_v)."""
    k = float(kappa_v)
    t = float(tau_v)
    kt = k * t
    if abs(kt) > 1e-12:
        return -math.expm1(-kt) / kt
    return 1.0


def _normal_pdf(x: np.ndarray) -> np.ndarray:
    # The square can overflow for tiny standard deviations, where the density is zero.
    with np.errstate(over="ignore"):
        return np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _censored_normal_mean(m: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``E[max(Y, 0)]`` and ``Phi(m / sd)`` for ``Y ~ N(m, sd^2)``, with ``max(m, 0)`` at sd=0."""
    d = np.divide(m, sd, out=np.zeros_like(m), where=sd > 0)
    prob = ndtr(d)
    return np.where(sd > 0, m * prob + sd * _normal_pdf(d), np.maximum(m, 0)), prob


def varswap_innovation(
    v_cur: np.ndarray,
    v_next: np.ndarray,
    dt_sub: float,
    hhw_params: HestonHWParams,
) -> np.ndarray:
    """Conditionally centered variance innovation ``v_{j+1} - E[v_{j+1} | F_j]``.

    Matches the full-truncation Euler step of paths.py, whose exposed variance is ``max(Y, 0)``
    for Gaussian ``Y``. At ``v_cur = 0`` the hidden raw variance may be negative, so the exposed
    state does not give the mean. The next variance is then deterministic given the full history,
    and its innovation is zero.
    """
    v_cur = np.asarray(v_cur, dtype=np.float64)
    h = float(dt_sub)
    v_pos = np.maximum(v_cur, 0.0)
    m = v_cur + float(hhw_params.kappa_v) * (float(hhw_params.theta_v) - v_pos) * h
    sd = float(hhw_params.xi) * np.sqrt(v_pos * h)
    return np.where(sd > 0, v_next - _censored_normal_mean(m, sd)[0], 0.0)


class _GreekAudit:
    """Count non-finite model outputs that are replaced with zero, or raise on the first one."""

    def __init__(self, strict: bool = False) -> None:
        self.strict = bool(strict)
        self.count = 0

    def record(self, n_bad: int, size: int, name: str) -> None:
        self.count += int(n_bad)
        if self.strict:
            raise FloatingPointError(f"{n_bad} of {size} values of '{name}' are non-finite")


def _sanitize_nonfinite(
    arr: Any, expected_len: int, audit: _GreekAudit | None = None, name: str = "greek"
) -> np.ndarray:
    """Convert to a float64 vector, replacing only non-finite values with 0.0 and reporting them."""
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        out = np.asarray(arr, dtype=np.float64)
    out = out.reshape(-1)
    if out.shape[0] != expected_len:
        out = np.broadcast_to(out, (expected_len,)).copy()
    finite = np.isfinite(out)
    if not finite.all():
        if audit is not None:
            audit.record(out.size - np.count_nonzero(finite), out.size, name)
        out = np.where(finite, out, 0.0)
    return out


def _eval_model_greeks(
    model: Any,
    t: float,
    w: np.ndarray,
    a: np.ndarray,
    v: np.ndarray | None = None,
    r: np.ndarray | None = None,
    *,
    is_fd: bool = False,
    audit: _GreekAudit | None = None,
) -> dict[str, np.ndarray]:
    """Uniform duck-typed wrapper around FD2DSolver and BackwardQVIPINN Greek evaluators."""
    n = w.shape[0]
    if is_fd:
        val, delta, gamma = model.eval_value_and_greeks(t, w, a, side="plus")
        return {
            "V": _sanitize_nonfinite(val, n, audit, "V"),
            "delta": _sanitize_nonfinite(delta, n, audit, "delta"),
            "gamma": _sanitize_nonfinite(gamma, n, audit, "gamma"),
        }

    if v is None and r is None:
        raw = model.eval_value_and_greeks(t, w, a)
    else:
        raw = model.eval_value_and_greeks(t, w, a, v=v, r=r)

    if isinstance(raw, dict):
        res: dict[str, np.ndarray] = {}
        for key in ("V", "delta", "gamma", "vega_v", "rho", "mort_sens"):
            if key in raw and raw[key] is not None:
                res[key] = _sanitize_nonfinite(raw[key], n, audit, key)
        return res

    # Fallback for tuple-returning models (V, delta, gamma)
    val, delta, gamma = raw
    return {
        "V": _sanitize_nonfinite(val, n, audit, "V"),
        "delta": _sanitize_nonfinite(delta, n, audit, "delta"),
        "gamma": _sanitize_nonfinite(gamma, n, audit, "gamma"),
    }


def _eval_initial_price(
    model: Any,
    contract: GMWBContract,
    v0: float | None = None,
    r0: float | None = None,
    *,
    is_fd: bool = False,
    audit: _GreekAudit | None = None,
) -> float:
    """Resolve normalized inception price V(0, w0, a0, ...) from a solver or PINN."""
    if hasattr(model, "price_at_inception"):
        return float(model.price_at_inception())
    w_arr = np.array([contract.w0], dtype=np.float64)
    a_arr = np.array([contract.a0_norm], dtype=np.float64)
    v_arr = None if v0 is None else np.array([v0], dtype=np.float64)
    r_arr = None if r0 is None else np.array([r0], dtype=np.float64)
    out = _eval_model_greeks(model, 0.0, w_arr, a_arr, v=v_arr, r=r_arr, is_fd=is_fd, audit=audit)
    return float(out["V"][0])


def _call_policy_fn(
    policy_fn: Callable[..., Any],
    k: int,
    w: np.ndarray,
    a: np.ndarray,
    v: np.ndarray | None = None,
    r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Invoke a 2D or 4D policy function and return clamped float64 gamma and bool surrender."""
    if v is None and r is None:
        gamma_raw, surr_raw = policy_fn(k, w, a)
    else:
        gamma_raw, surr_raw = policy_fn(k, w, a, v=v, r=r)

    if isinstance(gamma_raw, torch.Tensor):
        gamma_np = gamma_raw.detach().cpu().numpy().astype(np.float64)
    else:
        gamma_np = np.asarray(gamma_raw, dtype=np.float64)

    if isinstance(surr_raw, torch.Tensor):
        surr_np = surr_raw.detach().cpu().numpy().astype(bool)
    else:
        surr_np = np.asarray(surr_raw, dtype=bool)

    gamma_np = np.clip(gamma_np.reshape(-1), 0.0, a)
    surr_np = surr_np.reshape(-1)
    return gamma_np, surr_np


def summarize_pnl(
    pnl: np.ndarray,
    initial_price: float,
    unhedged_std: float | None = None,
    separate_account_std: float | None = None,
) -> dict[str, float | int]:
    """Compute hedging P&L diagnostics in normalized units and bps of initial premium A_0.

    Convention:
        ``pnl > 0`` means hedging profit; ``loss = -pnl > 0`` means hedging loss.
        ``cvar_95`` and ``cvar_99`` report positive expected tail losses (mean of ``-pnl``
        over the worst 5% and 1% P&L outcomes), while ``q05`` and ``q01`` report the
        signed lower quantiles of ``pnl``.
    """
    arr = np.asarray(pnl, dtype=np.float64).reshape(-1)
    n_paths = int(arr.size)
    if n_paths == 0:
        raise ValueError("pnl array must be non-empty.")

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n_paths > 1 else 0.0
    rmse = float(np.sqrt(np.mean(arr * arr)))
    mae = float(np.mean(np.abs(arr)))

    q05 = float(np.quantile(arr, 0.05))
    q01 = float(np.quantile(arr, 0.01))
    tail_95 = arr[arr <= q05]
    tail_99 = arr[arr <= q01]
    cvar_95 = float(np.mean(-tail_95)) if tail_95.size > 0 else float(-q05)
    cvar_99 = float(np.mean(-tail_99)) if tail_99.size > 0 else float(-q01)

    if unhedged_std is None or unhedged_std <= 0.0:
        std_reduction_pct = 0.0
    else:
        std_reduction_pct = 100.0 * (1.0 - std / float(unhedged_std))

    if separate_account_std is None or separate_account_std <= 0.0:
        std_reduction_vs_fund_pct = 0.0
    else:
        std_reduction_vs_fund_pct = 100.0 * (1.0 - std / float(separate_account_std))

    return {
        "mean": mean,
        "std": std,
        "rmse": rmse,
        "mae": mae,
        "q05": q05,
        "q01": q01,
        "cvar_95": cvar_95,
        "cvar_99": cvar_99,
        "mean_bps": 1e4 * mean,
        "std_bps": 1e4 * std,
        "rmse_bps": 1e4 * rmse,
        "mae_bps": 1e4 * mae,
        "q05_bps": 1e4 * q05,
        "q01_bps": 1e4 * q01,
        "cvar_95_bps": 1e4 * cvar_95,
        "cvar_99_bps": 1e4 * cvar_99,
        "std_reduction_pct": float(std_reduction_pct),
        "std_reduction_vs_fund_pct": float(std_reduction_vs_fund_pct),
        "initial_price": float(initial_price),
        "n_paths": n_paths,
    }


def strip_pnl_arrays(backtest_result: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable copy of a backtest result without raw per-path P&L arrays."""
    out = {k: v for k, v in backtest_result.items() if k != "strategies"}
    out["strategies"] = {
        name: {"summary": dict(payload["summary"])}
        for name, payload in backtest_result["strategies"].items()
    }
    return out


def no_trade_band_equity(
    drifted: np.ndarray,
    w: np.ndarray,
    delta: np.ndarray,
    gamma: np.ndarray,
    tc_bps: float,
    band_scale: float,
    discount: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Project drifted equity dollars onto the Whalley-Wilmott interval.

    Local variance cancels between delta diffusion and tracking risk.
    With normalized wealth, scale = (3 / (2 * risk_aversion)) ** (1/3).
    Use exp(-r_t * (T-t)) as the local discount approximation under stochastic
    rates. Bound the half-width at 0.5 delta units near payoff kinks.
    Dollar projection preserves in-band holdings exactly even after withdrawals.
    """
    if not math.isfinite(tc_bps) or tc_bps < 0 or not math.isfinite(band_scale) or band_scale < 0:
        raise ValueError("tc_bps and band_scale must be finite and nonnegative")
    if tc_bps == 0 or band_scale == 0:
        return w * delta
    curvature = np.maximum(np.abs(gamma), 1e-6)
    # Take cube roots before squaring to avoid overflow at extreme curvature.
    width = band_scale * np.cbrt(tc_bps * 1e-4 * w * discount) * np.cbrt(curvature) ** 2
    width = np.minimum(width, 0.5)
    return np.clip(drifted, w * (delta - width), w * (delta + width))


def run_no_trade_band_hedging(
    fd_solver: Any,
    *,
    tc_bps: float = 10.0,
    band_scale: float = 0.1,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compare fixed and band FD hedges net of costs on identical 2D paths.

    Accepts the simulation options of run_2d_hedging_backtest. Both FD hedges
    pay inception and rebalance costs, with no terminal liquidation charge.
    """
    return run_2d_hedging_backtest(fd_solver, tc_bps=tc_bps, band_scale=band_scale, **kwargs)


def run_2d_hedging_backtest(
    fd_solver: Any,
    pinn_model: Any | None = None,
    contract: GMWBContract | None = None,
    bs_params: BlackScholesParams | None = None,
    n_paths: int = 1500,
    substeps_per_year: int = 24,
    seed: int = 31415,
    device: torch.device | str | None = None,
    initial_price: float | None = None,
    *,
    tc_bps: float = 0.0,
    band_scale: float | None = None,
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Run strictly self-financing 2D Black-Scholes dynamic hedging backtest.

    Evaluates ``unhedged``, ``fd_delta``, and (when ``pinn_model`` is supplied)
    ``pinn_delta`` in lockstep on identical gross equity index paths and optimal
    policyholder actions from ``fd_solver.policy_fn``. Costs apply to FD hedges
    only. A non-None scale adds ``fd_delta_band`` alongside fixed ``fd_delta``.

    Non-finite model values and Greeks are set to zero and counted in
    ``nonfinite_greek_count``. ``strict_finite=True`` raises ``FloatingPointError`` instead.
    """
    audit = _GreekAudit(strict_finite)
    c = contract if contract is not None else getattr(fd_solver, "contract", GMWBContract())
    bs = bs_params if bs_params is not None else getattr(fd_solver, "bs_params", BlackScholesParams())

    v0 = (
        float(initial_price)
        if initial_price is not None
        else _eval_initial_price(fd_solver, c, is_fd=True, audit=audit)
    )

    sim = simulate_paths(
        dim=2,
        n_paths=int(n_paths),
        contract=c,
        params=bs,
        substeps_per_year=int(substeps_per_year),
        antithetic=(int(n_paths) % 2 == 0),
        seed=int(seed),
        device=device,
        dtype=torch.float64,
        return_full_paths=True,
    )

    times = sim["times"].detach().cpu().numpy().astype(np.float64)
    s_index = sim["s_index"].detach().cpu().numpy().astype(np.float64)
    dt_sub = float(sim["dt_sub"])
    anniv_indices: list[int] = list(sim["anniversary_step_indices"])

    n_p = s_index.shape[1]
    n_periods = c.n_periods
    n_sub = anniv_indices[0]
    alpha = float(c.fee_rate)
    fee_decay = math.exp(-alpha * dt_sub)
    r_const = float(bs.r)
    cash_acc = math.exp(r_const * dt_sub)
    disc_sub = math.exp(-r_const * dt_sub)
    g_step = float(c.g_step)
    kappa = float(c.surrender_penalty)

    strategy_names = ["unhedged", "separate_account", "fd_delta"]
    if not math.isfinite(tc_bps) or tc_bps < 0:
        raise ValueError("tc_bps must be finite and nonnegative")
    if band_scale is not None:
        strategy_names.append("fd_delta_band")
    fd_names = strategy_names[2:]
    drifted = {name: np.zeros(n_p) for name in fd_names}
    costs = {name: np.zeros(n_p) for name in fd_names}
    if pinn_model is not None:
        strategy_names.append("pinn_delta")

    pi_port = {name: np.full(n_p, v0, dtype=np.float64) for name in strategy_names}
    pnl = {name: np.zeros(n_p, dtype=np.float64) for name in strategy_names}

    w = np.full(n_p, float(c.w0), dtype=np.float64)
    a = np.full(n_p, float(c.a0_norm), dtype=np.float64)
    disc = np.ones(n_p, dtype=np.float64)
    alive = np.ones(n_p, dtype=bool)

    for k in range(1, n_periods + 1):
        step_start = (k - 1) * n_sub
        step_end = k * n_sub

        for j in range(step_start, step_end):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break

            t_j = float(times[j])
            w_a = w[idx]
            a_a = a[idx]
            s_ratio = s_index[j + 1, idx] / s_index[j, idx]

            # 1) Unhedged: 100% cash at r
            pi_port["unhedged"][idx] *= cash_acc

            # 2) Separate account (passive fund replication, E_j = w_j, Delta = 1)
            pi_sa = pi_port["separate_account"][idx]
            pi_port["separate_account"][idx] = (pi_sa - w_a) * cash_acc + w_a * s_ratio

            # 3) FD Delta hedge: E_j = w_j * delta_fd in gross equity S_t
            fd_g = _eval_model_greeks(fd_solver, t_j, w_a, a_a, is_fd=True, audit=audit)
            for name in fd_names:
                prev = drifted[name][idx]
                e_fd = w_a * fd_g["delta"]
                if name == "fd_delta_band" and band_scale is not None:
                    e_fd = no_trade_band_equity(
                        prev, w_a, fd_g["delta"], fd_g["gamma"], tc_bps, band_scale,
                        math.exp(-r_const * (c.maturity - t_j)),
                    )
                tc = tc_bps * 1e-4 * np.abs(e_fd - prev)
                costs[name][idx] += disc[idx] * tc
                pi_fd = pi_port[name][idx] - tc
                drifted[name][idx] = e_fd * s_ratio
                pi_port[name][idx] = (pi_fd - e_fd) * cash_acc + drifted[name][idx]

            # 3) PINN Delta hedge (optional)
            if pinn_model is not None:
                pinn_g = _eval_model_greeks(pinn_model, t_j, w_a, a_a, audit=audit)
                e_pinn = w_a * pinn_g["delta"]
                pi_pinn = pi_port["pinn_delta"][idx]
                pi_port["pinn_delta"][idx] = (pi_pinn - e_pinn) * cash_acc + e_pinn * s_ratio

            # Advance policyholder wealth (fee drag alpha applied here, NOT to Pi) and discount
            w[idx] = w_a * s_ratio * fee_decay
            disc[idx] *= disc_sub

        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break

        if k < n_periods:
            gamma_star, is_surr = _call_policy_fn(fd_solver.policy_fn, k, w[idx], a[idx])
            surr_idx = idx[is_surr]
            cont_idx = idx[~is_surr]

            if surr_idx.size > 0:
                s_pay = surrender_payoff(w[surr_idx], a[surr_idx], g_step, kappa)
                for name in strategy_names:
                    pnl[name][surr_idx] = disc[surr_idx] * (pi_port[name][surr_idx] - s_pay)
                    pi_port[name][surr_idx] -= s_pay
                alive[surr_idx] = False
                w[surr_idx] = 0.0
                a[surr_idx] = 0.0

            if cont_idx.size > 0:
                g_cont = gamma_star[~is_surr]
                cf = withdrawal_cashflow(g_cont, g_step, kappa)
                for name in strategy_names:
                    pi_port[name][cont_idx] -= cf
                w[cont_idx] = np.maximum(w[cont_idx] - g_cont, 0.0)
                a[cont_idx] = np.maximum(a[cont_idx] - g_cont, 0.0)
        else:
            t_pay = terminal_payoff(w[idx], a[idx], g_step, kappa)
            for name in strategy_names:
                pnl[name][idx] = disc[idx] * (pi_port[name][idx] - t_pay)
                pi_port[name][idx] -= t_pay
            alive[idx] = False

    unhedged_summary = summarize_pnl(pnl["unhedged"], initial_price=v0)
    unhedged_std = float(unhedged_summary["std"])
    sa_std = float(summarize_pnl(pnl["separate_account"], initial_price=v0)["std"])

    strategies: dict[str, dict[str, Any]] = {}
    for name in strategy_names:
        summary = summarize_pnl(
            pnl[name],
            initial_price=v0,
            unhedged_std=None if name == "unhedged" else unhedged_std,
            separate_account_std=None if name in ("unhedged", "separate_account") else sa_std,
        )
        strategies[name] = {
            "summary": summary,
            "pnl": pnl[name],
        }

    if band_scale is not None or tc_bps:
        for name in fd_names:
            strategies[name]["summary"]["mean_tc_bps"] = float(1e4 * costs[name].mean())
            strategies[name]["discounted_tc"] = costs[name]

    return {
        "strategies": strategies,
        "initial_price": float(v0),
        "day_one_shortfall_bps": float(1e4 * (v0 - float(c.w0))),
        "n_paths": int(n_p),
        "substeps_per_year": int(substeps_per_year),
        "seed": int(seed),
        "nonfinite_greek_count": audit.count,
    }


def run_4d_hedging_backtest(
    pinn_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    policy_fn: Callable[..., Any] | None = None,
    n_paths: int = 1500,
    substeps_per_year: int = 24,
    seed: int = 27182,
    bond_maturity: float = 5.0,
    varswap_tenor: float = 1.0,
    device: torch.device | str | None = None,
    initial_price: float | None = None,
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Run strictly self-financing 4D Heston + Hull-White dynamic hedging backtest.

    Evaluates ``unhedged``, ``pinn_delta`` (equity-only), and ``pinn_dvr``
    (Delta + rolling variance swap Vega + Hull-White zero-coupon bond Rho)
    in lockstep on identical 4D trajectories.

    Non-finite model values and Greeks are set to zero and counted in
    ``nonfinite_greek_count``. ``strict_finite=True`` raises ``FloatingPointError`` instead.
    """
    audit = _GreekAudit(strict_finite)
    c = contract if contract is not None else getattr(pinn_model, "contract", GMWBContract())
    if hhw_params is not None:
        hhw = hhw_params
    else:
        mp = getattr(pinn_model, "market_params", None) or getattr(pinn_model, "hhw_params", None)
        hhw = mp if isinstance(mp, HestonHWParams) else HestonHWParams()

    pol = policy_fn if policy_fn is not None else pinn_model.policy_fn
    v0 = (
        float(initial_price)
        if initial_price is not None
        else _eval_initial_price(pinn_model, c, v0=hhw.v0, r0=hhw.r0, audit=audit)
    )

    sim = simulate_paths(
        dim=4,
        n_paths=int(n_paths),
        contract=c,
        params=hhw,
        substeps_per_year=int(substeps_per_year),
        antithetic=(int(n_paths) % 2 == 0),
        seed=int(seed),
        device=device,
        dtype=torch.float64,
        return_full_paths=True,
    )

    times = sim["times"].detach().cpu().numpy().astype(np.float64)
    s_index = sim["s_index"].detach().cpu().numpy().astype(np.float64)
    v_path = sim["v"].detach().cpu().numpy().astype(np.float64)
    r_path = sim["r"].detach().cpu().numpy().astype(np.float64)
    dt_sub = float(sim["dt_sub"])
    anniv_indices: list[int] = list(sim["anniversary_step_indices"])

    n_p = s_index.shape[1]
    n_periods = c.n_periods
    n_sub = anniv_indices[0]
    alpha = float(c.fee_rate)
    fee_decay = math.exp(-alpha * dt_sub)
    g_step = float(c.g_step)
    kappa = float(c.surrender_penalty)
    k_v = varswap_sensitivity(hhw.kappa_v, varswap_tenor)

    strategy_names = ["unhedged", "separate_account", "pinn_delta", "pinn_dvr"]
    pi_port = {name: np.full(n_p, v0, dtype=np.float64) for name in strategy_names}
    pnl = {name: np.zeros(n_p, dtype=np.float64) for name in strategy_names}

    w = np.full(n_p, float(c.w0), dtype=np.float64)
    a = np.full(n_p, float(c.a0_norm), dtype=np.float64)
    disc = np.ones(n_p, dtype=np.float64)
    alive = np.ones(n_p, dtype=bool)

    for k in range(1, n_periods + 1):
        step_start = (k - 1) * n_sub
        step_end = k * n_sub

        for j in range(step_start, step_end):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break

            t_j = float(times[j])
            w_a = w[idx]
            a_a = a[idx]
            v_j = v_path[j, idx]
            v_next = v_path[j + 1, idx]
            r_j = r_path[j, idx]
            r_next = r_path[j + 1, idx]

            s_ratio = s_index[j + 1, idx] / s_index[j, idx]
            cash_acc = np.exp(r_j * dt_sub)
            disc_sub = np.exp(-r_j * dt_sub)

            # Query PINN Greeks once per substep for both pinn_delta and pinn_dvr
            greeks = _eval_model_greeks(pinn_model, t_j, w_a, a_a, v=v_j, r=r_j, audit=audit)
            delta_j = greeks["delta"]
            vega_v_j = greeks.get("vega_v", np.zeros_like(delta_j))
            rho_j = greeks.get("rho", np.zeros_like(delta_j))

            e_j = w_a * delta_j

            # 1) Unhedged: 100% money-market account at r_j
            pi_port["unhedged"][idx] *= cash_acc

            # 2) Separate account (passive fund replication, E_j = w_j, Delta = 1)
            pi_sa = pi_port["separate_account"][idx]
            pi_port["separate_account"][idx] = (pi_sa - w_a) * cash_acc + w_a * s_ratio

            # 3) PINN Delta-only: equity S_t + money-market account
            pi_d = pi_port["pinn_delta"][idx]
            pi_port["pinn_delta"][idx] = (pi_d - e_j) * cash_acc + e_j * s_ratio

            # 3) PINN Delta-Vega-Rho: equity + 5y HW bond + rolling variance swap + cash
            p_ratio, b_b = hw_bond_return_ratio(
                r_j, r_next, dt_sub=dt_sub, hhw_params=hhw, bond_maturity=bond_maturity
            )
            q_j = rho_j / (-b_b)
            n_j = vega_v_j / k_v
            dv_innov = varswap_innovation(v_j, v_next, dt_sub=dt_sub, hhw_params=hhw)
            d_varswap = n_j * k_v * dv_innov

            pi_dvr = pi_port["pinn_dvr"][idx]
            pi_port["pinn_dvr"][idx] = (
                (pi_dvr - e_j - q_j) * cash_acc
                + e_j * s_ratio
                + q_j * p_ratio
                + d_varswap
            )

            # Advance policyholder wealth (fee drag alpha inside w only) and discount factor
            w[idx] = w_a * s_ratio * fee_decay
            disc[idx] *= disc_sub

        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break

        if k < n_periods:
            v_anniv = v_path[step_end, idx]
            r_anniv = r_path[step_end, idx]
            gamma_star, is_surr = _call_policy_fn(pol, k, w[idx], a[idx], v=v_anniv, r=r_anniv)
            surr_idx = idx[is_surr]
            cont_idx = idx[~is_surr]

            if surr_idx.size > 0:
                s_pay = surrender_payoff(w[surr_idx], a[surr_idx], g_step, kappa)
                for name in strategy_names:
                    pnl[name][surr_idx] = disc[surr_idx] * (pi_port[name][surr_idx] - s_pay)
                    pi_port[name][surr_idx] -= s_pay
                alive[surr_idx] = False
                w[surr_idx] = 0.0
                a[surr_idx] = 0.0

            if cont_idx.size > 0:
                g_cont = gamma_star[~is_surr]
                cf = withdrawal_cashflow(g_cont, g_step, kappa)
                for name in strategy_names:
                    pi_port[name][cont_idx] -= cf
                w[cont_idx] = np.maximum(w[cont_idx] - g_cont, 0.0)
                a[cont_idx] = np.maximum(a[cont_idx] - g_cont, 0.0)
        else:
            t_pay = terminal_payoff(w[idx], a[idx], g_step, kappa)
            for name in strategy_names:
                pnl[name][idx] = disc[idx] * (pi_port[name][idx] - t_pay)
                pi_port[name][idx] -= t_pay
            alive[idx] = False

    unhedged_summary = summarize_pnl(pnl["unhedged"], initial_price=v0)
    unhedged_std = float(unhedged_summary["std"])
    sa_std = float(summarize_pnl(pnl["separate_account"], initial_price=v0)["std"])

    strategies: dict[str, dict[str, Any]] = {}
    for name in strategy_names:
        summary = summarize_pnl(
            pnl[name],
            initial_price=v0,
            unhedged_std=None if name == "unhedged" else unhedged_std,
            separate_account_std=None if name in ("unhedged", "separate_account") else sa_std,
        )
        strategies[name] = {
            "summary": summary,
            "pnl": pnl[name],
        }

    return {
        "strategies": strategies,
        "initial_price": float(v0),
        "day_one_shortfall_bps": float(1e4 * (v0 - float(c.w0))),
        "n_paths": int(n_p),
        "substeps_per_year": int(substeps_per_year),
        "seed": int(seed),
        "nonfinite_greek_count": audit.count,
        "bond_maturity": float(bond_maturity),
        "varswap_tenor": float(varswap_tenor),
    }


__all__ = [
    "no_trade_band_equity",
    "run_no_trade_band_hedging",
    "hw_bond_duration",
    "hw_conditional_moments",
    "hw_bond_return_ratio",
    "varswap_sensitivity",
    "varswap_innovation",
    "summarize_pnl",
    "strip_pnl_arrays",
    "run_2d_hedging_backtest",
    "run_4d_hedging_backtest",
]

"""Institutional dynamic hedging stress lab for 4D, 5D, and FiLM-PINO GMWB portfolios.

Builds on the leak-free self-financing accounting of :mod:`pinnsurance.hedging.backtest`
without modifying it, adding five institutional risk-management diagnostics:

1. :func:`run_hedging_efficiency_frontier`: Rebalancing frequency vs. proportional
   transaction-cost frontier for 4D ``pinn_delta`` and ``pinn_dvr`` with exact CRN
   reuse of simulated paths and PINN Greeks across transaction-cost tiers.
2. :func:`run_misspecification_stress`: Model-risk stress tests hedging realized
   vol-of-vol, crash-correlation, and rate-volatility regimes with a PINN trained
   under base dynamics while market-traded bond and variance-swap instruments remain
   fair Q-martingales under the realized dynamics.
3. :func:`run_5d_hedging_backtest`: Cohort-level 5D Heston + Hull-White + CIR
   stochastic mortality hedging (pooling unsystematic deaths via law of large
   numbers while retaining systematic longevity risk ``mu_t``).
4. :func:`run_pino_portfolio_hedging`: Batched dynamic hedging of a heterogeneous
   VA book queried from a single FiLM-PINO neural operator across all
   ``(alive_policy, path)`` pairs.
5. :func:`decompose_hedging_pnl`: Exact telescoping Ito/Taylor attribution of
   discounted ``pinn_dvr`` hedging P&L into discrete gamma-theta, higher-order
   vanna/volga/residual, anniversary policy/valuation jump, and transaction costs.

Variance-swap gains use the exact conditional mean of the truncated Euler variance step
(see :func:`pinnsurance.hedging.backtest.varswap_innovation`). Every function counts non-finite
model values and Greeks that it sets to zero in ``nonfinite_greek_count``, and raises
``FloatingPointError`` on the first one when called with ``strict_finite=True``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
import inspect
import math
from typing import Any

import numpy as np
import torch

from pinnsurance.benchmarks.solvency2 import generate_portfolio
from pinnsurance.hedging.backtest import (
    _GreekAudit,
    _sanitize_nonfinite,
    hw_bond_return_ratio,
    no_trade_band_equity,
    run_4d_hedging_backtest,
    summarize_pnl,
    varswap_innovation,
    varswap_sensitivity,
)
from pinnsurance.sim.paths import simulate_paths
from pinnsurance.specs import (
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    PINOParamRanges,
    gompertz_mortality,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)


def _resolve_4d_params(
    model: Any,
    contract: GMWBContract | None,
    hhw_params: HestonHWParams | None,
) -> tuple[GMWBContract, HestonHWParams]:
    c = contract if contract is not None else getattr(model, "contract", GMWBContract())
    if hhw_params is not None:
        hhw = hhw_params
    else:
        mp = getattr(model, "market_params", None)
        if not isinstance(mp, HestonHWParams):
            mp = getattr(model, "hhw_params", None)
        hhw = mp if isinstance(mp, HestonHWParams) else HestonHWParams()
    return c, hhw


def _eval_4d_or_5d_greeks(
    model: Any,
    t: float,
    w: np.ndarray,
    a: np.ndarray,
    v: np.ndarray,
    r: np.ndarray,
    mu: np.ndarray | None = None,
    audit: _GreekAudit | None = None,
) -> dict[str, np.ndarray]:
    """Duck-typed wrapper around 4D/5D BackwardQVIPINN or analytical stub evaluators."""
    n = w.shape[0]
    if mu is None:
        raw = model.eval_value_and_greeks(t, w, a, v=v, r=r)
    else:
        try:
            raw = model.eval_value_and_greeks(t, w, a, v=v, r=r, mu=mu)
        except TypeError:
            raw = model.eval_value_and_greeks(t, w, a, v=v, r=r)

    if isinstance(raw, dict):
        res: dict[str, np.ndarray] = {}
        for key in ("V", "delta", "gamma", "vega_v", "rho", "mort_sens"):
            if key in raw and raw[key] is not None:
                res[key] = _sanitize_nonfinite(raw[key], n, audit, key)
        return res

    val, delta, gamma = raw
    return {
        "V": _sanitize_nonfinite(val, n, audit, "V"),
        "delta": _sanitize_nonfinite(delta, n, audit, "delta"),
        "gamma": _sanitize_nonfinite(gamma, n, audit, "gamma"),
    }


def _eval_pre_anniversary_value(
    model: Any,
    k: int,
    t_k: float,
    dt_sub: float,
    contract: GMWBContract,
    w: np.ndarray,
    a: np.ndarray,
    v: np.ndarray,
    r: np.ndarray,
    audit: _GreekAudit | None = None,
) -> np.ndarray:
    """Evaluate pre-withdrawal value ``V(t_k^-, w, a, v, r)`` at anniversary ``t_k < T``.

    For :class:`BackwardQVIPINN`, evaluates period ``k`` directly at exact ``tau = 0``.
    For duck-typed stubs, evaluates just before ``t_k`` inside period ``k`` so
    time-splitting lands cleanly on the pre-withdrawal side.
    """
    n = w.shape[0]
    if (
        hasattr(model, "period_nets")
        and hasattr(model, "_value")
        and hasattr(model, "_ingest")
        and str(k) in getattr(model, "period_nets", {})
    ):
        x, restore = model._ingest(w=w, a=a, v=v, r=r)
        x["tau"] = torch.zeros_like(x["w"])
        val = restore(model._value(k, x))
        return _sanitize_nonfinite(val, n, audit, "V")

    eps = min(max(2e-6 * float(contract.maturity), 1e-8), 0.1 * float(dt_sub))
    t_minus = max(float(t_k) - eps, 0.0)
    out = _eval_4d_or_5d_greeks(model, t_minus, w, a, v=v, r=r, audit=audit)
    return out["V"]


def _eval_initial_value(
    model: Any,
    contract: GMWBContract,
    v0: float,
    r0: float,
    mu0: float | None = None,
    audit: _GreekAudit | None = None,
) -> float:
    """Evaluate normalized model value at ``(t=0, w0, a0, v0, r0[, mu0])``."""
    w_arr = np.array([float(contract.w0)], dtype=np.float64)
    a_arr = np.array([float(contract.a0_norm)], dtype=np.float64)
    v_arr = np.array([float(v0)], dtype=np.float64)
    r_arr = np.array([float(r0)], dtype=np.float64)
    mu_arr = None if mu0 is None else np.array([float(mu0)], dtype=np.float64)
    out = _eval_4d_or_5d_greeks(model, 0.0, w_arr, a_arr, v=v_arr, r=r_arr, mu=mu_arr, audit=audit)
    return float(out["V"][0])


def _call_policy(
    policy_fn: Callable[..., Any],
    k: int,
    w: np.ndarray,
    a: np.ndarray,
    v: np.ndarray,
    r: np.ndarray,
    mu: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Invoke 4D or 5D policy function and return clamped float64 gamma and bool surrender."""
    if mu is None:
        gamma_raw, surr_raw = policy_fn(k, w, a, v=v, r=r)
    else:
        try:
            gamma_raw, surr_raw = policy_fn(k, w, a, v=v, r=r, mu=mu)
        except TypeError:
            gamma_raw, surr_raw = policy_fn(k, w, a, v=v, r=r)

    gamma_np = (
        gamma_raw.detach().cpu().numpy().astype(np.float64)
        if isinstance(gamma_raw, torch.Tensor)
        else np.asarray(gamma_raw, dtype=np.float64)
    )
    surr_np = (
        surr_raw.detach().cpu().numpy().astype(bool)
        if isinstance(surr_raw, torch.Tensor)
        else np.asarray(surr_raw, dtype=bool)
    )
    return np.clip(gamma_np.reshape(-1), 0.0, a), surr_np.reshape(-1)


def _eval_pino_greeks(
    pino_model: Any,
    t: float,
    w: np.ndarray,
    a: np.ndarray,
    v: np.ndarray,
    r: np.ndarray,
    psi: np.ndarray,
    audit: _GreekAudit | None = None,
) -> dict[str, np.ndarray]:
    """Duck-typed wrapper around ``GMWBPINO.eval_value_and_greeks`` and test stubs.

    Note: :meth:`pinnsurance.models.pino.GMWBPINO.eval_value_and_greeks` takes
    ``(t, w, a, v, r, psi, chunk_size=16384)`` without a ``side`` argument; this
    wrapper supports both positional and keyword signatures.
    """
    n = w.shape[0]
    try:
        raw = pino_model.eval_value_and_greeks(t, w, a, v, r, psi)
    except TypeError:
        raw = pino_model.eval_value_and_greeks(t, w, a, v=v, r=r, psi=psi)

    if isinstance(raw, dict):
        res: dict[str, np.ndarray] = {}
        for key in ("V", "delta", "gamma", "vega_v", "rho"):
            if key in raw and raw[key] is not None:
                res[key] = _sanitize_nonfinite(raw[key], n, audit, key)
        return res

    val, delta, gamma = raw
    return {
        "V": _sanitize_nonfinite(val, n, audit, "V"),
        "delta": _sanitize_nonfinite(delta, n, audit, "delta"),
        "gamma": _sanitize_nonfinite(gamma, n, audit, "gamma"),
    }


def _policy_fn_accepts_psi(fn: Callable[..., Any]) -> bool:
    """Return True if ``fn`` accepts a ``psi`` keyword argument or ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "psi" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _eval_pino_portfolio_policy(
    pino_model: Any,
    per_policy_fns: list[Callable[..., Any]] | None,
    k: int,
    w_alive: np.ndarray,
    a_alive: np.ndarray,
    v_alive: np.ndarray,
    r_alive: np.ndarray,
    psi_alive: np.ndarray,
    p_idx_alive: np.ndarray,
    g_step_policies: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate optimal anniversary policy across alive ``(policy, path)`` pairs."""
    n = w_alive.shape[0]
    if per_policy_fns is not None:
        gamma_out = np.zeros(n, dtype=np.float64)
        surr_out = np.zeros(n, dtype=bool)
        for p in np.unique(p_idx_alive).tolist():
            mask = p_idx_alive == p
            g_p, s_p = _call_policy(
                per_policy_fns[p],
                k,
                w_alive[mask],
                a_alive[mask],
                v=v_alive[mask],
                r=r_alive[mask],
            )
            gamma_out[mask] = g_p
            surr_out[mask] = s_p
        return gamma_out, surr_out

    pol = getattr(pino_model, "policy_fn", None)
    if callable(pol):
        if _policy_fn_accepts_psi(pol):
            gamma_raw, surr_raw = pol(k, w_alive, a_alive, v=v_alive, r=r_alive, psi=psi_alive)
        else:
            gamma_raw, surr_raw = pol(k, w_alive, a_alive, v=v_alive, r=r_alive)
        gamma_np = (
            gamma_raw.detach().cpu().numpy().astype(np.float64)
            if isinstance(gamma_raw, torch.Tensor)
            else np.asarray(gamma_raw, dtype=np.float64)
        )
        surr_np = (
            surr_raw.detach().cpu().numpy().astype(bool)
            if isinstance(surr_raw, torch.Tensor)
            else np.asarray(surr_raw, dtype=bool)
        )
        return np.clip(gamma_np.reshape(-1), 0.0, a_alive), surr_np.reshape(-1)

    # Fallback: deterministic guaranteed withdrawal with no surrender
    gamma_fb = np.minimum(g_step_policies[p_idx_alive], a_alive)
    return gamma_fb, np.zeros(n, dtype=bool)


def run_hedging_efficiency_frontier(
    pinn_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    substeps_list: Sequence[int] = (4, 12, 24, 52),
    tc_bps_list: Sequence[float] = (0.0, 5.0, 15.0),
    n_paths: int = 1000,
    bond_maturity: float = 5.0,
    varswap_tenor: float = 1.0,
    seed: int = 5100,
    device: torch.device | str | None = None,
    initial_price: float | None = None,
    band_scales: Sequence[float] = (),
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Evaluate 4D ``pinn_delta`` and ``pinn_dvr`` across rebalancing frequencies and TC tiers.

    For each ``substeps`` in ``substeps_list``, 4D paths, optimal anniversary actions,
    and PINN Greeks are evaluated **once** and reused identically across every
    ``tc_bps`` in ``tc_bps_list`` (guaranteeing exact Common Random Numbers across
    transaction-cost tiers).

    Each supplied scale adds a ``pinn_dvr_band`` row per grid point. Only
    equity trades to the nearest band edge. Bond and swap trades stay identical.

    Proportional transaction costs are deducted directly from the money-market
    account at every rebalance step before cash accrual:
        ``tc_eq = tc_bps * 1e-4``,
        ``tc_bond = 0.5 * tc_eq``,
        ``tc_vswap = 2.0 * tc_eq``,
        ``tc_j = tc_eq * |E_new - E_old_drifted| + tc_bond * |Q_new - Q_old_drifted| + tc_vswap * |N_new - N_old| * K_v``.
    """
    audit = _GreekAudit(strict_finite)
    c, hhw = _resolve_4d_params(pinn_model, contract, hhw_params)
    pol = pinn_model.policy_fn
    v0 = (
        float(initial_price)
        if initial_price is not None
        else _eval_initial_value(pinn_model, c, v0=hhw.v0, r0=hhw.r0, audit=audit)
    )

    sub_list = [int(s) for s in substeps_list]
    tc_list = [float(tc) for tc in tc_bps_list]
    n_tc = len(tc_list)
    if not sub_list or not tc_list:
        raise ValueError("substeps_list and tc_bps_list must both be non-empty.")

    k_v = varswap_sensitivity(hhw.kappa_v, varswap_tenor)
    alpha = float(c.fee_rate)
    g_step = float(c.g_step)
    kappa = float(c.surrender_penalty)
    n_periods = c.n_periods

    grid_delta: list[dict[str, Any]] = []
    grid_dvr: list[dict[str, Any]] = []
    grid_band: list[dict[str, Any]] = []
    scales = [float(scale) for scale in band_scales]

    for substeps in sub_list:
        sim = simulate_paths(
            dim=4,
            n_paths=int(n_paths),
            contract=c,
            params=hhw,
            substeps_per_year=substeps,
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
        n_sub = anniv_indices[0]
        fee_decay = math.exp(-alpha * dt_sub)

        # Benchmarks for variance-reduction ratios at this rebalancing frequency
        pi_unhedged = np.full(n_p, v0, dtype=np.float64)
        pi_sa = np.full(n_p, v0, dtype=np.float64)
        pnl_unhedged = np.zeros(n_p, dtype=np.float64)
        pnl_sa = np.zeros(n_p, dtype=np.float64)

        # Portfolios, cumulative discounted TC, and turnover across all TC tiers
        pi_delta = [np.full(n_p, v0, dtype=np.float64) for _ in range(n_tc)]
        pi_dvr = [np.full(n_p, v0, dtype=np.float64) for _ in range(n_tc)]
        pnl_delta = [np.zeros(n_p, dtype=np.float64) for _ in range(n_tc)]
        pnl_dvr = [np.zeros(n_p, dtype=np.float64) for _ in range(n_tc)]
        tc_disc_delta = [np.zeros(n_p, dtype=np.float64) for _ in range(n_tc)]
        tc_disc_dvr = [np.zeros(n_p, dtype=np.float64) for _ in range(n_tc)]

        # Previous drifted positions are identical across TC tiers (since Greeks/w/a are TC-independent)
        e_prev_drifted = np.zeros(n_p, dtype=np.float64)
        q_prev_drifted = np.zeros(n_p, dtype=np.float64)
        n_prev = np.zeros(n_p, dtype=np.float64)
        turnover_delta = np.zeros(n_p, dtype=np.float64)
        turnover_dvr = np.zeros(n_p, dtype=np.float64)
        band_shape = (n_tc, len(scales), n_p)
        band_equity = np.zeros(band_shape)
        band_gain = np.zeros(band_shape)
        band_cost = np.zeros(band_shape)
        band_turnover = np.zeros(band_shape)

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
                disc_j = disc[idx]

                # Evaluate PINN Greeks ONCE per substep for all TC tiers
                greeks = _eval_4d_or_5d_greeks(pinn_model, t_j, w_a, a_a, v=v_j, r=r_j, audit=audit)
                delta_j = greeks["delta"]
                vega_v_j = greeks.get("vega_v", np.zeros_like(delta_j))
                rho_j = greeks.get("rho", np.zeros_like(delta_j))

                e_new = w_a * delta_j
                p_ratio, b_b = hw_bond_return_ratio(
                    r_j, r_next, dt_sub=dt_sub, hhw_params=hhw, bond_maturity=bond_maturity
                )
                q_new = rho_j / (-b_b)
                n_new = vega_v_j / k_v
                dv_innov = varswap_innovation(v_j, v_next, dt_sub=dt_sub, hhw_params=hhw)
                d_varswap = n_new * k_v * dv_innov

                # Trade notionals (from 0.0 at j = 0, from drifted holdings thereafter)
                de_abs = np.abs(e_new - e_prev_drifted[idx])
                dq_abs = np.abs(q_new - q_prev_drifted[idx])
                dn_kv_abs = np.abs(n_new - n_prev[idx]) * k_v

                turnover_delta[idx] += de_abs
                turnover_dvr[idx] += de_abs + dq_abs + dn_kv_abs

                # Benchmarks (zero TC)
                pi_unhedged[idx] *= cash_acc
                pi_sa[idx] = (pi_sa[idx] - w_a) * cash_acc + w_a * s_ratio

                # Replay all TC tiers on cached Greeks and market returns
                if scales:
                    discount = np.exp(-r_j * (c.maturity - t_j))
                    discounted_excess = disc_j * disc_sub * (s_ratio - cash_acc)
                for t_i, tc_bps in enumerate(tc_list):
                    tc_eq = tc_bps * 1e-4
                    tc_bond = 0.5 * tc_eq
                    tc_vswap = 2.0 * tc_eq

                    tc_d = tc_eq * de_abs
                    tc_dvr = tc_eq * de_abs + tc_bond * dq_abs + tc_vswap * dn_kv_abs

                    # Relative to fixed DVR, common cashflows, bond and swap
                    # gains cancel. Accumulate discounted excess equity gains
                    # only while alive, then replace fixed costs at settlement.
                    for b_i, scale in enumerate(scales):
                        key = (t_i, b_i, idx)
                        prev = band_equity[key]
                        equity = no_trade_band_equity(
                            prev, w_a, delta_j, greeks["gamma"], tc_bps, scale, discount
                        )
                        traded = np.abs(equity - prev)
                        band_gain[key] += (equity - e_new) * discounted_excess
                        band_cost[key] += disc_j * (
                            tc_eq * traded + tc_bond * dq_abs + tc_vswap * dn_kv_abs
                        )
                        band_turnover[key] += traded + dq_abs + dn_kv_abs
                        band_equity[key] = equity * s_ratio

                    if tc_bps != 0.0:
                        tc_disc_delta[t_i][idx] += disc_j * tc_d
                        tc_disc_dvr[t_i][idx] += disc_j * tc_dvr

                    pi_d_after = pi_delta[t_i][idx] - tc_d
                    pi_delta[t_i][idx] = (pi_d_after - e_new) * cash_acc + e_new * s_ratio

                    pi_v_after = pi_dvr[t_i][idx] - tc_dvr
                    pi_dvr[t_i][idx] = (
                        (pi_v_after - e_new - q_new) * cash_acc
                        + e_new * s_ratio
                        + q_new * p_ratio
                        + d_varswap
                    )

                # Update drifted positions, policyholder wealth, and discount factor
                e_prev_drifted[idx] = e_new * s_ratio
                q_prev_drifted[idx] = q_new * p_ratio
                n_prev[idx] = n_new

                w[idx] = w_a * s_ratio * fee_decay
                disc[idx] *= disc_sub

            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break

            if k < n_periods:
                v_anniv = v_path[step_end, idx]
                r_anniv = r_path[step_end, idx]
                gamma_star, is_surr = _call_policy(pol, k, w[idx], a[idx], v=v_anniv, r=r_anniv)
                surr_idx = idx[is_surr]
                cont_idx = idx[~is_surr]

                if surr_idx.size > 0:
                    s_pay = surrender_payoff(w[surr_idx], a[surr_idx], g_step, kappa)
                    pnl_unhedged[surr_idx] = disc[surr_idx] * (pi_unhedged[surr_idx] - s_pay)
                    pi_unhedged[surr_idx] -= s_pay
                    pnl_sa[surr_idx] = disc[surr_idx] * (pi_sa[surr_idx] - s_pay)
                    pi_sa[surr_idx] -= s_pay
                    for t_i in range(n_tc):
                        pnl_delta[t_i][surr_idx] = disc[surr_idx] * (pi_delta[t_i][surr_idx] - s_pay)
                        pi_delta[t_i][surr_idx] -= s_pay
                        pnl_dvr[t_i][surr_idx] = disc[surr_idx] * (pi_dvr[t_i][surr_idx] - s_pay)
                        pi_dvr[t_i][surr_idx] -= s_pay
                    alive[surr_idx] = False
                    w[surr_idx] = 0.0
                    a[surr_idx] = 0.0

                if cont_idx.size > 0:
                    g_cont = gamma_star[~is_surr]
                    cf = withdrawal_cashflow(g_cont, g_step, kappa)
                    pi_unhedged[cont_idx] -= cf
                    pi_sa[cont_idx] -= cf
                    for t_i in range(n_tc):
                        pi_delta[t_i][cont_idx] -= cf
                        pi_dvr[t_i][cont_idx] -= cf
                    w[cont_idx] = np.maximum(w[cont_idx] - g_cont, 0.0)
                    a[cont_idx] = np.maximum(a[cont_idx] - g_cont, 0.0)
            else:
                t_pay = terminal_payoff(w[idx], a[idx], g_step, kappa)
                pnl_unhedged[idx] = disc[idx] * (pi_unhedged[idx] - t_pay)
                pi_unhedged[idx] -= t_pay
                pnl_sa[idx] = disc[idx] * (pi_sa[idx] - t_pay)
                pi_sa[idx] -= t_pay
                for t_i in range(n_tc):
                    pnl_delta[t_i][idx] = disc[idx] * (pi_delta[t_i][idx] - t_pay)
                    pi_delta[t_i][idx] -= t_pay
                    pnl_dvr[t_i][idx] = disc[idx] * (pi_dvr[t_i][idx] - t_pay)
                    pi_dvr[t_i][idx] -= t_pay
                alive[idx] = False

        unhedged_std = float(summarize_pnl(pnl_unhedged, initial_price=v0)["std"])
        sa_std = float(summarize_pnl(pnl_sa, initial_price=v0)["std"])
        mean_turn_delta = float(np.mean(turnover_delta))
        mean_turn_dvr = float(np.mean(turnover_dvr))

        for t_i, tc_bps in enumerate(tc_list):
            sum_d = summarize_pnl(
                pnl_delta[t_i],
                initial_price=v0,
                unhedged_std=unhedged_std,
                separate_account_std=sa_std,
            )
            sum_v = summarize_pnl(
                pnl_dvr[t_i],
                initial_price=v0,
                unhedged_std=unhedged_std,
                separate_account_std=sa_std,
            )
            mean_tc_d = 0.0 if tc_bps == 0.0 else float(1e4 * np.mean(tc_disc_delta[t_i]))
            mean_tc_v = 0.0 if tc_bps == 0.0 else float(1e4 * np.mean(tc_disc_dvr[t_i]))
            for b_i, scale in enumerate(scales):
                cost = band_cost[t_i, b_i]
                pnl = pnl_dvr[t_i] + band_gain[t_i, b_i] + (tc_disc_dvr[t_i] - cost)
                grid_band.append({
                    "substeps": substeps,
                    "tc_bps": tc_bps,
                    "band_scale": scale,
                    "mean_tc_bps": float(1e4 * cost.mean()),
                    "mean_turnover": float(band_turnover[t_i, b_i].mean()),
                    **summarize_pnl(pnl, v0, unhedged_std, sa_std),
                })

            grid_delta.append(
                {
                    "substeps": int(substeps),
                    "tc_bps": float(tc_bps),
                    "mean_tc_bps": mean_tc_d,
                    "mean_turnover": mean_turn_delta,
                    **sum_d,
                }
            )
            grid_dvr.append(
                {
                    "substeps": int(substeps),
                    "tc_bps": float(tc_bps),
                    "mean_tc_bps": mean_tc_v,
                    "mean_turnover": mean_turn_dvr,
                    **sum_v,
                }
            )

    return {
        "substeps_list": sub_list,
        "tc_bps_list": tc_list,
        "n_paths": int(n_paths),
        "initial_price": float(v0),
        "seed": int(seed),
        "nonfinite_greek_count": audit.count,
        "bond_maturity": float(bond_maturity),
        "varswap_tenor": float(varswap_tenor),
        "grid": {
            "pinn_delta": grid_delta,
            "pinn_dvr": grid_dvr,
            **({"pinn_dvr_band": grid_band} if scales else {}),
        },
    }


def run_misspecification_stress(
    pinn_model: Any,
    contract: GMWBContract | None = None,
    base_hhw: HestonHWParams | None = None,
    n_paths: int = 1000,
    substeps_per_year: int = 24,
    bond_maturity: float = 5.0,
    varswap_tenor: float = 1.0,
    seed: int = 5200,
    device: torch.device | str | None = None,
    initial_price: float | None = None,
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Stress-test a PINN trained under ``base_hhw`` across 4 realized market regimes.

    Accounting convention (fair market instruments under misspecified hedger model):
        - Simulated paths and market-traded hedging instruments (the rolling Hull-White
          zero-coupon bond and variance swap) follow the **realized** regime dynamics
          ``realized_hhw`` so traded instruments remain exact Q-martingales under the
          realized measure.
        - The hedger's Greeks (Delta, Vega, Rho), anniversary policy, and (when
          ``initial_price`` is omitted) inception valuation come from the misspecified
          ``pinn_model`` trained under ``base_hhw``, evaluated at the realized state.
    """
    c, base = _resolve_4d_params(pinn_model, contract, base_hhw)

    regime_defs: dict[str, HestonHWParams] = {
        "base": base,
        "high_vol_of_vol": replace(base, xi=0.50, v0=0.06),
        "crash_correlation": replace(base, rho_sv=-0.88, v0=0.08, theta_v=0.06),
        "rate_volatility_shock": replace(base, sigma_r=0.030, r0=0.01),
    }

    regimes_out: dict[str, dict[str, Any]] = {}
    nonfinite = 0
    for name, realized_hhw in regime_defs.items():
        audit = _GreekAudit(strict_finite)
        v0_regime = (
            float(initial_price)
            if initial_price is not None
            else _eval_initial_value(pinn_model, c, v0=realized_hhw.v0, r0=realized_hhw.r0, audit=audit)
        )
        res = run_4d_hedging_backtest(
            pinn_model=pinn_model,
            contract=c,
            hhw_params=realized_hhw,
            n_paths=int(n_paths),
            substeps_per_year=int(substeps_per_year),
            seed=int(seed),
            bond_maturity=float(bond_maturity),
            varswap_tenor=float(varswap_tenor),
            device=device,
            initial_price=v0_regime,
            strict_finite=strict_finite,
        )
        regime_count = audit.count + res["nonfinite_greek_count"]
        nonfinite += regime_count
        regimes_out[name] = {
            "params": realized_hhw.to_dict(),
            "strategies": {
                strat: dict(payload["summary"])
                for strat, payload in res["strategies"].items()
            },
            "initial_price": float(v0_regime),
            "nonfinite_greek_count": regime_count,
        }

    return {
        "regimes": regimes_out,
        "nonfinite_greek_count": nonfinite,
        "n_paths": int(n_paths),
        "substeps_per_year": int(substeps_per_year),
        "seed": int(seed),
        "bond_maturity": float(bond_maturity),
        "varswap_tenor": float(varswap_tenor),
    }


def run_5d_hedging_backtest(
    pinn_5d_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    mortality_params: MortalityParams | None = None,
    policy_fn: Callable[..., Any] | None = None,
    n_paths: int = 1000,
    substeps_per_year: int = 24,
    bond_maturity: float = 5.0,
    varswap_tenor: float = 1.0,
    seed: int = 5300,
    device: torch.device | str | None = None,
    initial_price: float | None = None,
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Run cohort-level 5D Heston + Hull-White + CIR stochastic mortality hedging backtest.

    Cohort pooling (law of large numbers for idiosyncratic deaths while retaining
    systematic stochastic longevity risk ``mu_t``):
        - Surviving cohort fraction starts at ``surv = 1.0`` and updates each substep
          via ``p_surv = exp(-mu_j^+ * dt_sub)`` and ``d_frac = 1 - p_surv``.
        - Hedging positions scale by ``surv``:
          ``E_j = surv * w_j * delta_j``,
          ``Q_j = surv * rho_j / (-B_b)``,
          ``N_j = surv * vega_v_j / K_v``.
        - Dying cohort receives ``surv * d_frac * w_{j+1}`` at substep end, yielding
          an exact pathwise zero-leak identity on linear ``V = w`` when ``alpha = 0``
          (``surv * w_j * s_ratio - surv * (1 - p_surv) * w_j * s_ratio = surv_next * w_next``).
    """
    audit = _GreekAudit(strict_finite)
    c, hhw = _resolve_4d_params(pinn_5d_model, contract, hhw_params)
    if mortality_params is not None:
        mort = mortality_params
    else:
        mp_m = getattr(pinn_5d_model, "mortality_params", None)
        mort = mp_m if isinstance(mp_m, MortalityParams) else MortalityParams()

    pol = policy_fn if policy_fn is not None else pinn_5d_model.policy_fn
    v0 = (
        float(initial_price)
        if initial_price is not None
        else _eval_initial_value(pinn_5d_model, c, v0=hhw.v0, r0=hhw.r0, mu0=mort.mu0, audit=audit)
    )

    sim = simulate_paths(
        dim=5,
        n_paths=int(n_paths),
        contract=c,
        params=hhw,
        mortality_params=mort,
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
    mu_path = sim["mu"].detach().cpu().numpy().astype(np.float64)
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
    surv = np.ones(n_p, dtype=np.float64)
    disc = np.ones(n_p, dtype=np.float64)
    alive = np.ones(n_p, dtype=bool)

    mort_abs_sum = 0.0
    mort_abs_count = 0
    mort_abs_max = 0.0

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
            surv_a = surv[idx]
            v_j = v_path[j, idx]
            v_next = v_path[j + 1, idx]
            r_j = r_path[j, idx]
            r_next = r_path[j + 1, idx]
            mu_j = np.maximum(mu_path[j, idx], 0.0)

            s_ratio = s_index[j + 1, idx] / s_index[j, idx]
            cash_acc = np.exp(r_j * dt_sub)
            disc_sub = np.exp(-r_j * dt_sub)
            p_surv_sub = np.exp(-mu_j * dt_sub)
            d_frac = -np.expm1(-mu_j * dt_sub)

            greeks = _eval_4d_or_5d_greeks(
                pinn_5d_model, t_j, w_a, a_a, v=v_j, r=r_j, mu=mu_j, audit=audit
            )
            delta_j = greeks["delta"]
            vega_v_j = greeks.get("vega_v", np.zeros_like(delta_j))
            rho_j = greeks.get("rho", np.zeros_like(delta_j))
            mort_sens_j = greeks.get("mort_sens")
            if mort_sens_j is not None and mort_sens_j.size > 0:
                abs_ms = np.abs(mort_sens_j)
                mort_abs_sum += float(np.sum(abs_ms))
                mort_abs_count += int(abs_ms.size)
                step_max = float(np.max(abs_ms))
                if step_max > mort_abs_max:
                    mort_abs_max = step_max

            e_sa = surv_a * w_a
            e_j = surv_a * w_a * delta_j
            p_ratio, b_b = hw_bond_return_ratio(
                r_j, r_next, dt_sub=dt_sub, hhw_params=hhw, bond_maturity=bond_maturity
            )
            q_j = surv_a * (rho_j / (-b_b))
            n_j = surv_a * (vega_v_j / k_v)
            dv_innov = varswap_innovation(v_j, v_next, dt_sub=dt_sub, hhw_params=hhw)
            d_varswap = n_j * k_v * dv_innov

            w_next = w_a * s_ratio * fee_decay
            death_payout = surv_a * d_frac * w_next

            # 1) Unhedged: cash minus dying cohort payout
            pi_port["unhedged"][idx] = pi_port["unhedged"][idx] * cash_acc - death_payout

            # 2) Separate account: passive fund replication scaled to surviving cohort
            pi_sa = pi_port["separate_account"][idx]
            pi_port["separate_account"][idx] = (
                (pi_sa - e_sa) * cash_acc + e_sa * s_ratio - death_payout
            )

            # 3) PINN Delta-only
            pi_d = pi_port["pinn_delta"][idx]
            pi_port["pinn_delta"][idx] = (
                (pi_d - e_j) * cash_acc + e_j * s_ratio - death_payout
            )

            # 4) PINN Delta-Vega-Rho (mortality unhedged — no liquid longevity swap)
            pi_dvr = pi_port["pinn_dvr"][idx]
            pi_port["pinn_dvr"][idx] = (
                (pi_dvr - e_j - q_j) * cash_acc
                + e_j * s_ratio
                + q_j * p_ratio
                + d_varswap
                - death_payout
            )

            w[idx] = w_next
            surv[idx] = surv_a * p_surv_sub
            disc[idx] *= disc_sub

        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break

        if k < n_periods:
            v_anniv = v_path[step_end, idx]
            r_anniv = r_path[step_end, idx]
            mu_anniv = np.maximum(mu_path[step_end, idx], 0.0)
            gamma_star, is_surr = _call_policy(
                pol, k, w[idx], a[idx], v=v_anniv, r=r_anniv, mu=mu_anniv
            )
            surr_idx = idx[is_surr]
            cont_idx = idx[~is_surr]

            if surr_idx.size > 0:
                s_pay = surv[surr_idx] * surrender_payoff(w[surr_idx], a[surr_idx], g_step, kappa)
                for name in strategy_names:
                    pnl[name][surr_idx] = disc[surr_idx] * (pi_port[name][surr_idx] - s_pay)
                    pi_port[name][surr_idx] -= s_pay
                alive[surr_idx] = False
                w[surr_idx] = 0.0
                a[surr_idx] = 0.0

            if cont_idx.size > 0:
                g_cont = gamma_star[~is_surr]
                cf = surv[cont_idx] * withdrawal_cashflow(g_cont, g_step, kappa)
                for name in strategy_names:
                    pi_port[name][cont_idx] -= cf
                w[cont_idx] = np.maximum(w[cont_idx] - g_cont, 0.0)
                a[cont_idx] = np.maximum(a[cont_idx] - g_cont, 0.0)
        else:
            t_pay = surv[idx] * terminal_payoff(w[idx], a[idx], g_step, kappa)
            for name in strategy_names:
                pnl[name][idx] = disc[idx] * (pi_port[name][idx] - t_pay)
                pi_port[name][idx] -= t_pay
            alive[idx] = False

    unhedged_std = float(summarize_pnl(pnl["unhedged"], initial_price=v0)["std"])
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

    # Unconditional cohort survival over full horizon [0, T]
    full_surv = np.exp(-np.sum(np.maximum(mu_path[:-1], 0.0) * dt_sub, axis=0))
    mortality_exposure = {
        "mean_abs_mort_sens": float(mort_abs_sum / mort_abs_count) if mort_abs_count > 0 else 0.0,
        "max_abs_mort_sens": float(mort_abs_max),
        "mean_terminal_survival": float(np.mean(full_surv)),
    }

    return {
        "strategies": strategies,
        "mortality_exposure": mortality_exposure,
        "initial_price": float(v0),
        "day_one_shortfall_bps": float(1e4 * (v0 - float(c.w0))),
        "n_paths": int(n_p),
        "substeps_per_year": int(substeps_per_year),
        "seed": int(seed),
        "nonfinite_greek_count": audit.count,
        "bond_maturity": float(bond_maturity),
        "varswap_tenor": float(varswap_tenor),
    }


def run_pino_portfolio_hedging(
    pino_model: Any,
    n_policies: int = 20,
    n_paths: int = 500,
    substeps_per_year: int = 12,
    bond_maturity: float = 5.0,
    varswap_tenor: float = 1.0,
    seed: int = 5400,
    device: torch.device | str | None = None,
    hhw_params: HestonHWParams | None = None,
    ranges: PINOParamRanges | None = None,
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Dynamic portfolio hedging of ``n_policies`` heterogeneous VAs using a single FiLM-PINO.

    All policies share the same 4D Heston + Hull-White market trajectories
    ``(s_index, v_path, r_path)`` while maintaining policy-specific wealth ``w_p(t)``,
    benefit base ``a_p(t)``, fee ``alpha_p``, guarantee ``g_p``, surrender penalty
    ``kappa_p``, and deterministic Gompertz cohort survival ``lambda(t; x0_p)``.

    At each substep ``j``, a single batched ``pino_model.eval_value_and_greeks`` call
    evaluates all alive ``(policy, path)`` pairs and aggregates net book dollar
    exposures ``(E_book, Q_book, N_book)``. Final P&L is normalized by total initial
    premium ``sum_p notional_p`` so summary metrics are in bps of initial book premium.
    """
    audit = _GreekAudit(strict_finite)
    c = getattr(pino_model, "contract", GMWBContract())
    hhw = hhw_params if hhw_params is not None else getattr(pino_model, "hhw_params", HestonHWParams())
    r_spec = ranges if ranges is not None else getattr(pino_model, "param_ranges", PINOParamRanges())
    bounds = getattr(pino_model, "bounds", DomainBounds())

    portfolio = generate_portfolio(
        n_policies=int(n_policies),
        seed=int(seed),
        ranges=r_spec,
        bounds=bounds,
        notional_per_policy=100.0,
        fixed_rho_sv=float(hhw.rho_sv),
    )

    n_pol = int(n_policies)
    w0 = portfolio["w0"]
    a0 = portfolio["a0"]
    psi = portfolio["psi"]
    alpha_p = portfolio["alpha"]
    g_p = portfolio["g"]
    kappa_p = portfolio["kappa"]
    x0_p = portfolio["x0"]
    notional = portfolio["notional"]
    total_notional = float(np.sum(notional))
    g_step_p = g_p * float(c.dt)

    # Initial book valuation V0_book = sum_p notional_p * V0_p in one batched PINO call
    v0_vec = np.full(n_pol, float(hhw.v0), dtype=np.float64)
    r0_vec = np.full(n_pol, float(hhw.r0), dtype=np.float64)
    g0 = _eval_pino_greeks(pino_model, 0.0, w0, a0, v0_vec, r0_vec, psi, audit=audit)
    v0_per_policy = g0["V"]
    v0_book_dollars = float(np.sum(notional * v0_per_policy))
    v0_book_norm = v0_book_dollars / total_notional

    # Pre-bind per-policy FiLM policy callables when using GMWBPINO
    per_policy_fns: list[Callable[..., Any]] | None = None
    if hasattr(pino_model, "policy_fn_for_params"):
        per_policy_fns = [pino_model.policy_fn_for_params(psi[p]) for p in range(n_pol)]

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
    fee_decay_p = np.exp(-alpha_p * dt_sub)
    k_v = varswap_sensitivity(hhw.kappa_v, varswap_tenor)

    strategy_names = ["unhedged", "separate_account", "pino_delta", "pino_dvr"]
    pi_port = {name: np.full(n_p, v0_book_dollars, dtype=np.float64) for name in strategy_names}

    # State matrices of shape (n_policies, n_paths)
    w = np.broadcast_to(w0[:, None], (n_pol, n_p)).copy()
    a = np.broadcast_to(a0[:, None], (n_pol, n_p)).copy()
    alive = np.ones((n_pol, n_p), dtype=bool)
    surv_p = np.ones(n_pol, dtype=np.float64)
    disc = np.ones(n_p, dtype=np.float64)

    for k in range(1, n_periods + 1):
        step_start = (k - 1) * n_sub
        step_end = k * n_sub

        for j in range(step_start, step_end):
            t_j = float(times[j])
            v_j = v_path[j]
            v_next = v_path[j + 1]
            r_j = r_path[j]
            r_next = r_path[j + 1]

            s_ratio = s_index[j + 1] / s_index[j]
            cash_acc = np.exp(r_j * dt_sub)
            disc_sub = np.exp(-r_j * dt_sub)

            p_ratio, b_b = hw_bond_return_ratio(
                r_j, r_next, dt_sub=dt_sub, hhw_params=hhw, bond_maturity=bond_maturity
            )
            dv_innov = varswap_innovation(v_j, v_next, dt_sub=dt_sub, hhw_params=hhw)

            # Deterministic Gompertz survival step per policy (matches GMWBPINO PDE)
            lam_p = np.asarray(gompertz_mortality(t_j + 0.5 * dt_sub, x0_p), dtype=np.float64)
            p_surv_sub = np.exp(-lam_p * dt_sub)
            d_frac_p = -np.expm1(-lam_p * dt_sub)

            p_idx, s_idx = np.nonzero(alive)
            if p_idx.size > 0:
                w_flat = w[p_idx, s_idx]
                a_flat = a[p_idx, s_idx]
                v_flat = v_j[s_idx]
                r_flat = r_j[s_idx]
                psi_flat = psi[p_idx]

                # Single batched FiLM-PINO call across all alive (policy, path) pairs
                greeks = _eval_pino_greeks(
                    pino_model, t_j, w_flat, a_flat, v_flat, r_flat, psi_flat, audit=audit
                )
                delta_flat = greeks["delta"]
                vega_flat = greeks.get("vega_v", np.zeros_like(delta_flat))
                rho_flat = greeks.get("rho", np.zeros_like(delta_flat))

                scale = notional[p_idx] * surv_p[p_idx]
                sa_book = np.bincount(s_idx, weights=scale * w_flat, minlength=n_p)
                e_book = np.bincount(s_idx, weights=scale * w_flat * delta_flat, minlength=n_p)
                q_book = np.bincount(s_idx, weights=scale * (rho_flat / (-b_b)), minlength=n_p)
                n_book = np.bincount(s_idx, weights=scale * (vega_flat / k_v), minlength=n_p)

                w_next_flat = w_flat * s_ratio[s_idx] * fee_decay_p[p_idx]
                w[p_idx, s_idx] = w_next_flat

                death_pair = scale * d_frac_p[p_idx] * w_next_flat
                death_book = np.bincount(s_idx, weights=death_pair, minlength=n_p)
            else:
                sa_book = np.zeros(n_p, dtype=np.float64)
                e_book = np.zeros(n_p, dtype=np.float64)
                q_book = np.zeros(n_p, dtype=np.float64)
                n_book = np.zeros(n_p, dtype=np.float64)
                death_book = np.zeros(n_p, dtype=np.float64)

            d_varswap = n_book * k_v * dv_innov

            pi_port["unhedged"] = pi_port["unhedged"] * cash_acc - death_book
            pi_port["separate_account"] = (
                (pi_port["separate_account"] - sa_book) * cash_acc
                + sa_book * s_ratio
                - death_book
            )
            pi_port["pino_delta"] = (
                (pi_port["pino_delta"] - e_book) * cash_acc
                + e_book * s_ratio
                - death_book
            )
            pi_port["pino_dvr"] = (
                (pi_port["pino_dvr"] - e_book - q_book) * cash_acc
                + e_book * s_ratio
                + q_book * p_ratio
                + d_varswap
                - death_book
            )

            surv_p *= p_surv_sub
            disc *= disc_sub

        p_idx, s_idx = np.nonzero(alive)
        if p_idx.size == 0:
            continue

        if k < n_periods:
            w_al = w[p_idx, s_idx]
            a_al = a[p_idx, s_idx]
            v_al = v_path[step_end, s_idx]
            r_al = r_path[step_end, s_idx]
            psi_al = psi[p_idx]

            gamma_star, is_surr = _eval_pino_portfolio_policy(
                pino_model=pino_model,
                per_policy_fns=per_policy_fns,
                k=k,
                w_alive=w_al,
                a_alive=a_al,
                v_alive=v_al,
                r_alive=r_al,
                psi_alive=psi_al,
                p_idx_alive=p_idx,
                g_step_policies=g_step_p,
            )

            scale_al = notional[p_idx] * surv_p[p_idx]
            cashflow_al = np.zeros_like(w_al)

            if np.any(is_surr):
                s_p = p_idx[is_surr]
                s_s = s_idx[is_surr]
                s_pay = surrender_payoff(
                    w_al[is_surr], a_al[is_surr], g_step_p[s_p], kappa_p[s_p]
                )
                cashflow_al[is_surr] = scale_al[is_surr] * s_pay
                alive[s_p, s_s] = False
                w[s_p, s_s] = 0.0
                a[s_p, s_s] = 0.0

            cont = ~is_surr
            if np.any(cont):
                c_p = p_idx[cont]
                c_s = s_idx[cont]
                g_c = gamma_star[cont]
                cf = withdrawal_cashflow(g_c, g_step_p[c_p], kappa_p[c_p])
                cashflow_al[cont] = scale_al[cont] * cf
                w[c_p, c_s] = np.maximum(w_al[cont] - g_c, 0.0)
                a[c_p, c_s] = np.maximum(a_al[cont] - g_c, 0.0)

            book_cf = np.bincount(s_idx, weights=cashflow_al, minlength=n_p)
            for name in strategy_names:
                pi_port[name] -= book_cf
        else:
            t_pay = terminal_payoff(
                w[p_idx, s_idx], a[p_idx, s_idx], g_step_p[p_idx], kappa_p[p_idx]
            )
            term_pair = notional[p_idx] * surv_p[p_idx] * t_pay
            term_book = np.bincount(s_idx, weights=term_pair, minlength=n_p)
            for name in strategy_names:
                pi_port[name] -= term_book
            alive[p_idx, s_idx] = False

    pnl_norm = {
        name: (disc * pi_port[name]) / total_notional
        for name in strategy_names
    }
    unhedged_std = float(summarize_pnl(pnl_norm["unhedged"], initial_price=v0_book_norm)["std"])
    sa_std = float(summarize_pnl(pnl_norm["separate_account"], initial_price=v0_book_norm)["std"])

    strategies: dict[str, dict[str, Any]] = {}
    for name in strategy_names:
        summary = summarize_pnl(
            pnl_norm[name],
            initial_price=v0_book_norm,
            unhedged_std=None if name == "unhedged" else unhedged_std,
            separate_account_std=None if name in ("unhedged", "separate_account") else sa_std,
        )
        strategies[name] = {
            "summary": summary,
            "pnl": pnl_norm[name],
        }

    return {
        "strategies": strategies,
        "n_policies": int(n_pol),
        "n_paths": int(n_p),
        "substeps_per_year": int(substeps_per_year),
        "total_notional": float(total_notional),
        "initial_book_value": float(v0_book_dollars),
        "initial_price": float(v0_book_norm),
        "seed": int(seed),
        "nonfinite_greek_count": audit.count,
        "bond_maturity": float(bond_maturity),
        "varswap_tenor": float(varswap_tenor),
        "policy_summary": {
            "alpha_range": [float(alpha_p.min()), float(alpha_p.max())],
            "g_range": [float(g_p.min()), float(g_p.max())],
            "kappa_range": [float(kappa_p.min()), float(kappa_p.max())],
            "x0_range": [float(x0_p.min()), float(x0_p.max())],
            "w0_range": [float(w0.min()), float(w0.max())],
            "a0_range": [float(a0.min()), float(a0.max())],
        },
    }


def _component_summary(arr: np.ndarray) -> dict[str, float]:
    vals = np.asarray(arr, dtype=np.float64).reshape(-1)
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "mean_bps": float(1e4 * mean),
        "std_bps": float(1e4 * std),
    }


def decompose_hedging_pnl(
    pinn_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    n_paths: int = 800,
    substeps_per_year: int = 24,
    tc_bps: float = 5.0,
    bond_maturity: float = 5.0,
    varswap_tenor: float = 1.0,
    seed: int = 5500,
    device: torch.device | str | None = None,
    initial_price: float | None = None,
    band_scale: float | None = None,
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Step-by-step Ito/Taylor attribution of discounted 4D ``pinn_dvr`` hedging P&L.

    With band_scale set, the residual includes the equity tracking error.
    Telescoping conservation identity (exact to floating-point precision on every path):
        Let ``E_t = D_t (Pi_t - V_t)``.
        - Between ``t_j`` and ``t_{j+1}``:
          ``dE_j = dPi_gross_disc_j - dV_disc_j - D_j tc_j``
          ``     = gamma_theta_j + vanna_volga_j + (-D_j tc_j)``.
        - Across anniversary ``t_k < T`` with cashflow ``C_k``:
          ``jump_k = D_k (V(t_k^-) - C_k - V(t_k^+))`` (with ``V(t_k^+) = 0`` on surrender).
        - At maturity ``T``: ``V_T = payoff_T``.
        Hence ``gamma_theta + vanna_volga + anniv_jump + transaction_cost + (Pi_0 - V_0) == total_pnl``
        identically (where ``Pi_0 - V_0 == 0`` when funded at model value ``V_0``).
    """
    audit = _GreekAudit(strict_finite)
    c, hhw = _resolve_4d_params(pinn_model, contract, hhw_params)
    pol = pinn_model.policy_fn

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

    tc_eq = float(tc_bps) * 1e-4
    tc_bond = 0.5 * tc_eq
    tc_vswap = 2.0 * tc_eq

    w = np.full(n_p, float(c.w0), dtype=np.float64)
    a = np.full(n_p, float(c.a0_norm), dtype=np.float64)
    disc = np.ones(n_p, dtype=np.float64)
    alive = np.ones(n_p, dtype=bool)

    # Initial state evaluation at t = 0
    greeks_cur = _eval_4d_or_5d_greeks(
        pinn_model, float(times[0]), w, a, v=v_path[0], r=r_path[0], audit=audit
    )
    v_model_0 = greeks_cur["V"].copy()
    v0 = float(initial_price) if initial_price is not None else float(v_model_0[0])
    initial_basis = v0 - v_model_0  # exact 0.0 when funded at V(0)

    pi_port = np.full(n_p, v0, dtype=np.float64)
    total_pnl = np.zeros(n_p, dtype=np.float64)

    e_prev_drifted = np.zeros(n_p, dtype=np.float64)
    q_prev_drifted = np.zeros(n_p, dtype=np.float64)
    n_prev = np.zeros(n_p, dtype=np.float64)

    comp_gamma_theta = np.zeros(n_p, dtype=np.float64)
    comp_vanna_volga = np.zeros(n_p, dtype=np.float64)
    comp_anniv_jump = np.zeros(n_p, dtype=np.float64)
    comp_tc = np.zeros(n_p, dtype=np.float64)

    # Active-indexed cache matching `np.flatnonzero(alive)`
    cur_idx = np.arange(n_p, dtype=np.int64)
    v_minus_anniv = np.zeros(n_p, dtype=np.float64)

    for k in range(1, n_periods + 1):
        step_start = (k - 1) * n_sub
        step_end = k * n_sub

        for j in range(step_start, step_end):
            idx = np.flatnonzero(alive)
            if idx.size == 0:
                break

            w_a = w[idx]
            a_a = a[idx]
            v_j = v_path[j, idx]
            v_next = v_path[j + 1, idx]
            r_j = r_path[j, idx]
            r_next = r_path[j + 1, idx]

            s_ratio = s_index[j + 1, idx] / s_index[j, idx]
            cash_acc = np.exp(r_j * dt_sub)
            disc_sub = np.exp(-r_j * dt_sub)
            disc_j = disc[idx]
            disc_next = disc_j * disc_sub

            # Reuse cached Greeks if active index matches; otherwise evaluate fresh
            if cur_idx.shape != idx.shape or not np.array_equal(cur_idx, idx):
                greeks_cur = _eval_4d_or_5d_greeks(
                    pinn_model, float(times[j]), w_a, a_a, v=v_j, r=r_j, audit=audit
                )
                cur_idx = idx

            v_val_j = greeks_cur["V"]
            delta_j = greeks_cur["delta"]
            gamma_j = greeks_cur.get("gamma", np.zeros_like(delta_j))
            vega_v_j = greeks_cur.get("vega_v", np.zeros_like(delta_j))
            rho_j = greeks_cur.get("rho", np.zeros_like(delta_j))

            e_new = w_a * delta_j
            if band_scale is not None:
                e_new = no_trade_band_equity(
                    e_prev_drifted[idx], w_a, delta_j, greeks_cur["gamma"], tc_bps,
                    band_scale, np.exp(-r_j * (c.maturity - float(times[j]))),
                )
            p_ratio, b_b = hw_bond_return_ratio(
                r_j, r_next, dt_sub=dt_sub, hhw_params=hhw, bond_maturity=bond_maturity
            )
            q_new = rho_j / (-b_b)
            n_new = vega_v_j / k_v
            dv_innov = varswap_innovation(v_j, v_next, dt_sub=dt_sub, hhw_params=hhw)
            d_varswap = n_new * k_v * dv_innov

            de_abs = np.abs(e_new - e_prev_drifted[idx])
            dq_abs = np.abs(q_new - q_prev_drifted[idx])
            dn_kv_abs = np.abs(n_new - n_prev[idx]) * k_v
            tc_j = tc_eq * de_abs + tc_bond * dq_abs + tc_vswap * dn_kv_abs

            pi_before = pi_port[idx]
            pi_gross_next = (
                (pi_before - e_new - q_new) * cash_acc
                + e_new * s_ratio
                + q_new * p_ratio
                + d_varswap
            )
            pi_after_tc = pi_before - tc_j
            pi_next = (
                (pi_after_tc - e_new - q_new) * cash_acc
                + e_new * s_ratio
                + q_new * p_ratio
                + d_varswap
            )

            w_next = w_a * s_ratio * fee_decay

            # Evaluate V_{j+1} on the same period-k side (exact terminal payoff at T)
            if j + 1 < step_end:
                greeks_next = _eval_4d_or_5d_greeks(
                    pinn_model, float(times[j + 1]), w_next, a_a, v=v_next, r=r_next, audit=audit
                )
                v_val_next = greeks_next["V"]
            elif k == n_periods:
                greeks_next = None
                v_val_next = terminal_payoff(w_next, a_a, g_step, kappa)
            else:
                greeks_next = None
                v_val_next = _eval_pre_anniversary_value(
                    pinn_model,
                    k=k,
                    t_k=float(times[step_end]),
                    dt_sub=dt_sub,
                    contract=c,
                    w=w_next,
                    a=a_a,
                    v=v_next,
                    r=r_next,
                    audit=audit,
                )
                v_minus_anniv[idx] = v_val_next

            # Step-level discounted attribution
            d_pi_gross_disc = disc_next * pi_gross_next - disc_j * pi_before
            d_v_disc = disc_next * v_val_next - disc_j * v_val_j
            err_j = d_pi_gross_disc - d_v_disc

            ret = s_ratio - 1.0
            gamma_theta_j = -disc_j * (0.5 * (w_a * w_a) * gamma_j * (ret * ret - v_j * dt_sub))
            vanna_volga_j = err_j - gamma_theta_j
            tc_disc_j = disc_j * tc_j

            comp_gamma_theta[idx] += gamma_theta_j
            comp_vanna_volga[idx] += vanna_volga_j
            comp_tc[idx] -= tc_disc_j

            pi_port[idx] = pi_next
            e_prev_drifted[idx] = e_new * s_ratio
            q_prev_drifted[idx] = q_new * p_ratio
            n_prev[idx] = n_new
            w[idx] = w_next
            disc[idx] = disc_next

            if greeks_next is not None:
                greeks_cur = greeks_next
                cur_idx = idx
            else:
                cur_idx = np.empty(0, dtype=np.int64)

        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break

        if k < n_periods:
            v_anniv = v_path[step_end, idx]
            r_anniv = r_path[step_end, idx]
            gamma_star, is_surr = _call_policy(pol, k, w[idx], a[idx], v=v_anniv, r=r_anniv)
            surr_idx = idx[is_surr]
            cont_idx = idx[~is_surr]

            if surr_idx.size > 0:
                s_pay = surrender_payoff(w[surr_idx], a[surr_idx], g_step, kappa)
                comp_anniv_jump[surr_idx] += disc[surr_idx] * (v_minus_anniv[surr_idx] - s_pay)
                total_pnl[surr_idx] = disc[surr_idx] * (pi_port[surr_idx] - s_pay)
                pi_port[surr_idx] -= s_pay
                alive[surr_idx] = False
                w[surr_idx] = 0.0
                a[surr_idx] = 0.0

            if cont_idx.size > 0:
                g_cont = gamma_star[~is_surr]
                cf = withdrawal_cashflow(g_cont, g_step, kappa)
                pi_port[cont_idx] -= cf
                w[cont_idx] = np.maximum(w[cont_idx] - g_cont, 0.0)
                a[cont_idx] = np.maximum(a[cont_idx] - g_cont, 0.0)

                # Evaluate V(t_k^+) on post-withdrawal state and cache for period k+1 start
                greeks_post = _eval_4d_or_5d_greeks(
                    pinn_model,
                    float(times[step_end]),
                    w[cont_idx],
                    a[cont_idx],
                    v=v_path[step_end, cont_idx],
                    r=r_path[step_end, cont_idx],
                    audit=audit,
                )
                v_plus = greeks_post["V"]
                comp_anniv_jump[cont_idx] += disc[cont_idx] * (
                    v_minus_anniv[cont_idx] - cf - v_plus
                )
                greeks_cur = greeks_post
                cur_idx = cont_idx
        else:
            t_pay = terminal_payoff(w[idx], a[idx], g_step, kappa)
            total_pnl[idx] = disc[idx] * (pi_port[idx] - t_pay)
            pi_port[idx] -= t_pay
            alive[idx] = False

    reconstructed = (
        comp_gamma_theta + comp_vanna_volga + comp_anniv_jump + comp_tc + initial_basis
    )
    max_conservation_err_bps = float(1e4 * np.max(np.abs(reconstructed - total_pnl)))

    s_gt = _component_summary(comp_gamma_theta)
    s_vv = _component_summary(comp_vanna_volga)
    s_aj = _component_summary(comp_anniv_jump)
    s_tc = _component_summary(comp_tc)
    s_tot = _component_summary(total_pnl)

    return {
        "components": {
            "discrete_gamma_theta": s_gt,
            "vanna_volga_higher_order": s_vv,
            "anniversary_jump": s_aj,
            "transaction_cost": s_tc,
            "total_pnl": s_tot,
        },
        "discrete_gamma_theta": s_gt,
        "vanna_volga_higher_order": s_vv,
        "anniversary_jump": s_aj,
        "transaction_cost": s_tc,
        "total_pnl": s_tot,
        "initial_basis_bps": float(1e4 * np.mean(initial_basis)),
        "max_conservation_err_bps": max_conservation_err_bps,
        "initial_price": float(v0),
        "n_paths": int(n_p),
        "substeps_per_year": int(substeps_per_year),
        "tc_bps": float(tc_bps),
        "seed": int(seed),
        "nonfinite_greek_count": audit.count,
        "bond_maturity": float(bond_maturity),
        "varswap_tenor": float(varswap_tenor),
    }


__all__ = [
    "run_hedging_efficiency_frontier",
    "run_misspecification_stress",
    "run_5d_hedging_backtest",
    "run_pino_portfolio_hedging",
    "decompose_hedging_pnl",
]

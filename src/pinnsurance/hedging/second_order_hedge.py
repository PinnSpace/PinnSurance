"""Second-order GMWB replication with a locally modelled rolling ATM straddle.

The straddle is a synthetic variance/gamma instrument. Its premium is a
Black-Scholes value at the mean Heston variance, and its P&L is a quadratic
expansion that is centered by exact conditional moments, so it earns the cash
rate on average by construction. It is not a fixed-strike option marked to
independent market quotes, so results exclude smile, skew-repricing and
quote risk. Outputs label this option_pricing_mode="synthetic_centered_quadratic".
One option can span one curvature direction. Its vanna and volga are carried in
the gain; their residuals are reported when a differentiable liability is supplied.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable

import numpy as np
import torch
from scipy.special import ndtr

from pinnsurance.hedging.backtest import (
    _call_policy_fn, _censored_normal_mean, _eval_initial_price, _eval_model_greeks,
    _GreekAudit, _normal_pdf, _sanitize_nonfinite, hw_bond_return_ratio,
    no_trade_band_equity, summarize_pnl, varswap_innovation, varswap_sensitivity,
)
from pinnsurance.sim.paths import simulate_paths
from pinnsurance.solvers.pino_certificate import FixedParamPINOAdapter, _vector
from pinnsurance.specs import (
    GMWBContract, HestonHWParams, gompertz_mortality, surrender_payoff, terminal_payoff, withdrawal_cashflow,
)

__all__ = ["eval_fl_hessian_greeks", "run_second_order_hedging_backtest"]


def _straddle(w, v, r, tau, p):
    """Fixed-strike BS derivatives at K=w, using mean Heston integrated variance."""
    k = varswap_sensitivity(p.kappa_v, tau)
    variance = k * v + (1 - k) * p.theta_v
    u = np.maximum(variance, 1e-10)
    slope = np.where(variance > 1e-10, k, 0.0)
    z = np.sqrt(u * tau)
    d1 = r * tau / z + z / 2
    d2 = d1 - z
    density = _normal_pdf(d1)
    delta = 2 * ndtr(d1) - 1
    bond = w * np.exp(-r * tau) * (2 * ndtr(d2) - 1)
    return dict(
        price=w * delta - bond, delta=delta, rho=tau * bond,
        gamma=np.divide(2 * density, w * z, out=np.zeros_like(z), where=w > 0),
        vega_v=w * density * z * slope / u,
        vanna=np.where(w > 0, -density * d2 * slope / u, 0.0),
        volga=w * density * z * (d1 * d2 - 1) * slope**2 / (2 * u**2),
    )


def _variance_terms(v, vn, h, p):
    """Centered innovation, variance and covariance with S'/S divided by cash.

    Paths expose max(Y,0) for a Gaussian Euler draw Y. Exponential tilting
    by the discounted stock shifts its mean by rho_sv * xi * v * h.
    At v=0 the hidden raw variance may be negative, but the next variance
    is deterministic conditional on the full history, so its innovation is zero.
    """
    mu = v + p.kappa_v * (p.theta_v - v) * h
    sd = p.xi * np.sqrt(v * h)
    mean, prob = _censored_normal_mean(mu, sd)
    tilted, _ = _censored_normal_mean(mu + p.rho_sv * p.xi * v * h, sd)
    var = sd**2 * prob + mean * (mu - mean)
    return varswap_innovation(v, vn, h, p), np.maximum(var, 0), tilted - mean


def _option_gain(o, w, v, h, stock, cash, rate_gain, terms):
    """One straddle's excess dollar gain over financing its premium.

    The spot is rescaled to w at each roll. Each quadratic product is
    centered by its conditional moment, never a realized sample average.
    rate_gain is the excess bond return per unit of rho.
    """
    dv, var, cov = terms
    dx = w * (stock - cash)
    forward = w * cash
    return (
        o["delta"] * dx + o["vega_v"] * dv + o["rho"] * rate_gain
        + 0.5 * o["gamma"] * (dx**2 - forward**2 * np.expm1(v * h))
        + o["vanna"] * (dx * dv - forward * cov)
        + 0.5 * o["volga"] * (dv**2 - var)
    )


def _default_psi(model, c, p):
    age = p.mortality_age_x0
    return [c.fee_rate, c.guaranteed_rate, c.surrender_penalty,
            np.mean(model.param_ranges.x0) if age is None else age, p.rho_sv]


@torch.enable_grad()
def _external_cross(net, x):
    """Differentiate only the external baseline, which need not be a BS put."""
    z = x.detach().requires_grad_()
    base = net.baseline(*z[:, :5].unbind(1), z[:, 5:])
    zeros = torch.zeros_like(x[:, 0])
    if not base.requires_grad:
        return zeros, zeros
    first, = torch.autograd.grad(base.sum(), z, create_graph=True, allow_unused=True)
    if first is None or not first.requires_grad:
        return zeros, zeros
    second, = torch.autograd.grad(first[:, 3].sum(), z, allow_unused=True)
    if second is None:
        return zeros, zeros
    return second[:, 1].detach(), second[:, 3].detach()


def _put_cross(x, contract):
    """BS put derivatives with respect to spot and instantaneous variance."""
    tau, w, a, v, r = x[:, :5].unbind(1)
    if x.shape[1] == 10:
        alpha, g, penalty = x[:, 5:8].unbind(1)
    else:
        alpha, g, penalty = contract.fee_rate, contract.guaranteed_rate, contract.surrender_penalty
    strike = a - penalty * (a - g * contract.dt).clamp_min(0)
    regular = (tau > 1e-8) & (w > 1e-8) & (strike > 1e-8) & (v > 1e-4)
    tau, w, strike, v = (torch.where(regular, u, 1.) for u in (tau, w, strike, v))
    z = (v * tau).sqrt()
    d1 = ((w / strike).log() + (r - alpha) * tau) / z + z / 2
    d2 = d1 - z
    density = regular * torch.exp(-alpha * tau - 0.5 * d1.square()) / math.sqrt(2 * math.pi)
    return -density * d2 / (2 * v), w * density * z * (d1 * d2 - 1) / (4 * v.square())


@torch.no_grad()
def eval_fl_hessian_greeks(model, t, w, a, v, r, *, psi=None, side="plus"):
    """Return native four-factor Greeks plus V_wv and V_vv in physical units."""
    import fltorch as fl

    if side not in ("plus", "minus"):
        raise ValueError("side must be 'plus' or 'minus'")
    if isinstance(model, FixedParamPINOAdapter):
        if psi is None:
            psi = model.psi if any(torch.is_tensor(z) for z in (t, w, a, v, r)) else model._psi_np
        model = model.pino_model
    c = model.contract
    params = None
    if hasattr(model, "_value_period"):
        if psi is None:
            psi = _default_psi(model, c, model.hhw_params)
        if side == "minus":
            # Match the native PINO adapter's left-limit convention for Greeks.
            times = torch.as_tensor(t, dtype=torch.float64, device=model.device)
            k = (times / c.dt).round()
            tol = 1e-6 * c.maturity
            edge = (k > 0) & (k < c.n_periods) & ((times - k * c.dt).abs() <= tol)
            times = torch.where(edge, k * c.dt - 2 * tol, times)
            t = times if torch.is_tensor(t) else (times.item() if not times.ndim else times.cpu().numpy())
        native = model.eval_value_and_greeks(t, w, a, v, r, psi=psi)
        state, params, restore = model._ingest(t, w, a, v, r, psi)
        periods, state["tau"] = model._split_time(state.pop("t"))
    else:
        if getattr(model, "dim", None) != 4:
            raise ValueError("Expected a four-factor FL model")
        native = model.eval_value_and_greeks(t, w, a, v, r, side=side)
        state, restore = model._ingest(t=t, w=w, a=a, v=v, r=r)
        periods, state["tau"] = model._split_time(state.pop("t"), side)
    out = {key: native[key] for key in ("V", "delta", "gamma", "vega_v", "rho")}
    vanna, volga = (torch.zeros_like(state["w"]) for _ in range(2))
    active = ((state["w"] <= model.bounds.w_max)
              & ((state["w"] > 1e-7) | (state["a"] > 1e-7)))
    for k in periods.unique().tolist():
        if k > c.n_periods:
            continue
        net = model.period_nets[str(k)]
        for ids in (active & (periods == k)).nonzero()[:, 0].split(65536):
            if not ids.numel():
                continue
            part = {name: col[ids] for name, col in state.items()}
            coords = model._project(part) if params is None else model._clamp_state(part)
            x = torch.stack(coords, 1)
            if params is not None:
                x = torch.cat((x, params[ids]), 1)
            x = x.to(net.dtype)
            mixed = fl.forward_operator(net.correction_from_x, x, dims=[1, 3], grad=False,
                                        A=x.new_tensor([[0., 1.], [1., 0.]])).lap[:, 0]
            vv = fl.forward_operator(net.correction_from_x, x, dims=[3], grad=False,
                                     A=x.new_tensor([2.])).lap[:, 0]
            if getattr(net, "baseline_fn", None) is not None:
                bwv, bvv = _external_cross(net, x)
            elif k == c.n_periods:
                bwv, bvv = _put_cross(x, c)
            else:
                bwv = bvv = 0.
            vanna[ids], volga[ids] = (mixed + bwv).to(vanna), (vv + bvv).to(volga)
    return dict(**out, vanna=restore(vanna), volga=restore(volga))


def run_second_order_hedging_backtest(
    pinn_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    policy_fn: Callable[..., Any] | None = None,
    n_paths: int = 1500,
    substeps_per_year: int = 24,
    seed: int = 27182,
    bond_maturity: float = 5.0,
    varswap_tenor: float = 1.0,
    device: torch.device | str = "cpu",
    initial_price: float | None = None,
    *,
    psi: Any = None,
    compute_fl_cross_greeks: bool = False,
    option_tenor: float = 0.25,
    h_max: float = 10.0,
    tc_bps: float = 0.0,
    band_scale: float = 0.0,
    full_value_fn: Callable[[float, torch.Tensor], torch.Tensor] | None = None,
    multi_leg_tc: bool = False,
    tc_bond_bps: float | None = None,
    tc_varswap_bps: float | None = None,
    tc_option_bps: float | None = None,
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Compare DVR and gamma hedges on common paths, in normalized units.

    Supply full_value_fn(t, state) on (w,a,v,r) tensors to use the full
    Hessian instead of eval_value_and_greeks. As in backtest.py, spread
    applies to equity turnover including inception, excluding liquidation.
    Both strategies use the same band on their respective equity targets,
    scaled by liability curvature because the option strike resets each step.

    By default only equity trades are charged (tc_scope="equity_only").
    multi_leg_tc=True charges every leg at each rebalance j:

        c_S |dE| + c_B |dB| + c_V |dN| K_v + c_O (|close premium| + |open premium|)

    dE and dB are changes from the drifted dollar positions, and dN K_v is the
    change in dollar variance exposure of the zero-cost swap. The straddle's
    strike and tenor reset every step, so the old contract is sold at its
    closing mark and a new one is bought at its premium. These are separate
    trades and are not netted. Terminal liquidation is excluded for every leg.

    Unset leg rates default to illustrative institutional half-spreads, not
    market data: 0.2 tc_bps for bonds, 0.5 tc_bps for variance swaps and
    2.0 tc_bps for option premium. Explicit leg rates need multi_leg_tc=True.
    The no-trade band applies to the equity leg only.

    Each summary reports discounted mean costs in bps of A_0 as tc_equity_bps,
    tc_bond_bps, tc_varswap_bps, tc_option_bps and their sum tc_total_bps
    (equal to mean_tc_bps). The rates used are in tc_rates_bps.

    The straddle P&L is synthetic (see the module docstring). Non-finite Greeks
    are zeroed and counted, or raise FloatingPointError if strict_finite=True.
    """
    for x in (bond_maturity, varswap_tenor, option_tenor):
        if not math.isfinite(x) or x <= 0:
            raise ValueError("Instrument tenors must be finite and positive")
    for x in (tc_bps, band_scale, h_max):
        if not math.isfinite(x) or x < 0:
            raise ValueError("Costs, band scale and position limit must be finite and nonnegative")
    leg_rates = dict(bond=tc_bond_bps, varswap=tc_varswap_bps, option=tc_option_bps)
    if not multi_leg_tc and any(x is not None for x in leg_rates.values()):
        raise ValueError("Per-leg transaction costs require multi_leg_tc=True")
    defaults = dict(bond=0.2, varswap=0.5, option=2.0)
    rates = dict(equity=float(tc_bps))
    for leg, x in leg_rates.items():
        rate = (defaults[leg] * tc_bps if multi_leg_tc else 0.0) if x is None else float(x)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("Per-leg transaction costs must be finite and nonnegative")
        rates[leg] = rate
    audit = _GreekAudit(strict_finite)
    c = contract or getattr(pinn_model, "contract", GMWBContract())
    p = (hhw_params or getattr(pinn_model, "market_params", None)
         or getattr(pinn_model, "hhw_params", None) or HestonHWParams())
    age = p.mortality_age_x0
    if age is None:
        age = getattr(pinn_model, "mortality_age_x0", None)
    if psi is not None:
        alpha, g_step, penalty, age, rho = _vector(psi).tolist()
        c = replace(c, fee_rate=alpha, guaranteed_rate=g_step, surrender_penalty=penalty)
        p = replace(p, mortality_age_x0=age, rho_sv=rho)
        if isinstance(pinn_model, FixedParamPINOAdapter):
            pinn_model = pinn_model.pino_model
    elif hasattr(pinn_model, "_value_period"):
        psi = _default_psi(pinn_model, c, p)
    if psi is not None:
        pinn_model = FixedParamPINOAdapter(pinn_model, psi, c, p)
    if initial_price is None and full_value_fn is not None:
        inception = torch.tensor(
            [[c.w0, c.a0_norm, p.v0, p.r0]], dtype=torch.float64, device=device,
        )
        initial_price = float(full_value_fn(0.0, inception).detach().item())
    elif initial_price is None:
        initial_price = _eval_initial_price(pinn_model, c, p.v0, p.r0, audit=audit)
    sim = simulate_paths(
        dim=4, n_paths=n_paths, contract=c, params=p, substeps_per_year=substeps_per_year,
        antithetic=n_paths % 2 == 0, seed=seed, device=device, dtype=torch.float64,
        return_full_paths=True, mortality_age_x0=age,
    )
    times, s, vs, rs = (sim[key].detach().cpu().numpy() for key in ("times", "s_index", "v", "r"))
    h = float(sim["dt_sub"])
    kv = varswap_sensitivity(p.kappa_v, varswap_tenor)
    fee = math.exp(-c.fee_rate * h)
    w = np.full(n_paths, c.w0, dtype=float)
    a = np.full(n_paths, c.a0_norm, dtype=float)
    discount = np.ones(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    names = ("pinn_dvr", "pinn_dvr_gamma")
    portfolio = np.full((2, n_paths), initial_price, dtype=float)
    ledger = portfolio.copy()
    drifted = np.zeros_like(portfolio)
    # Previous bond dollars (drifted), swap notional and closing straddle value.
    bond_prev, swap_prev, option_prev = (np.zeros_like(portfolio) for _ in range(3))
    leg_costs = {leg: np.zeros_like(portfolio) for leg in rates}
    residuals = {key: np.zeros(2) for key in ("gamma", "vanna", "volga")}
    observations = 0
    surv = 1.0
    start = 0
    for k, end in enumerate(sim["anniversary_step_indices"], 1):
        i = np.flatnonzero(alive)
        if not i.size:
            break
        for j in range(start, end):
            t = float(times[j])
            x, v, r = w[i], vs[j, i], rs[j, i]
            if full_value_fn is None and compute_fl_cross_greeks:
                raw = eval_fl_hessian_greeks(pinn_model, t, x, a[i], v, r)
                g = {key: _sanitize_nonfinite(val, i.size, audit, key) for key, val in raw.items()}
            elif full_value_fn is None:
                g = _eval_model_greeks(pinn_model, t, x, a[i], v, r, audit=audit)
            else:
                from pinnsurance.analysis.higher_greeks import compute_full_hessian_greeks

                state = torch.as_tensor(np.column_stack((x, a[i], v, r)), device=device)
                raw = compute_full_hessian_greeks(lambda y: full_value_fn(t, y), state, 4)
                g = {key: _sanitize_nonfinite(val, i.size, audit, key) for key, val in raw.items()}
            o = _straddle(x, v, r, option_tenor, p)
            units = np.divide(g["gamma"], o["gamma"], out=np.zeros_like(x), where=o["gamma"] > 0)
            per_contract = np.vstack((np.zeros_like(x), np.clip(units, -h_max, h_max)))
            positions = surv * per_contract
            observations += i.size
            for key in residuals:
                if key in g:
                    residuals[key] += np.abs(surv * g[key] - positions * o[key]).sum(axis=1)
            equity = no_trade_band_equity(
                drifted[:, i], surv * x, g["delta"] - per_contract * o["delta"], g["gamma"],
                tc_bps, band_scale, np.exp(-r * (c.maturity - t)),
            )
            stock = s[j + 1, i] / s[j, i]
            cash = np.exp(r * h)
            bond, duration = hw_bond_return_ratio(r, rs[j + 1, i], h, p, bond_maturity)
            q = (surv * g["rho"] - positions * o["rho"]) / -duration
            swap = (surv * g["vega_v"] - positions * o["vega_v"]) / kv
            terms = _variance_terms(v, vs[j + 1, i], h, p)
            swap_gain = swap * kv * terms[0]
            gain = _option_gain(o, x, v, h, stock, cash, (cash - bond) / duration, terms)
            premium = positions * o["price"]
            traded = dict(equity=np.abs(equity - drifted[:, i]))
            if multi_leg_tc:
                traded.update(
                    bond=np.abs(q - bond_prev[:, i]),
                    varswap=np.abs(swap - swap_prev[:, i]) * kv,
                    option=np.abs(option_prev[:, i]) + np.abs(premium),
                )
            tc = np.zeros_like(equity)
            for leg, dollars in traded.items():
                cost = rates[leg] * 1e-4 * dollars
                leg_costs[leg][:, i] += discount[i] * cost
                tc += cost
            drifted[:, i] = equity * stock
            bank = portfolio[:, i] - tc - equity - q - premium
            portfolio[:, i] = (
                bank * cash + drifted[:, i] + q * bond + swap_gain
                + positions * (o["price"] * cash + gain)
            )
            bond_prev[:, i], swap_prev[:, i] = q * bond, swap
            option_prev[:, i] = positions * (o["price"] * cash + gain)
            # Independent discounted gains ledger, with linear option legs
            # combined analytically to check residual sizing and financing.
            discount[i] /= cash
            ledger[:, i] += discount[i] * (
                (equity + positions * o["delta"] * x) * (stock - cash)
                + surv * g["rho"] * (cash - bond) / duration + surv * g["vega_v"] * terms[0]
                + positions * (gain - o["delta"] * x * (stock - cash)
                               - o["rho"] * (cash - bond) / duration - o["vega_v"] * terms[0])
            )
            if age is not None:
                hazard = float(gompertz_mortality(t + 0.5 * h, age))
                p_death = -math.expm1(-hazard * h)
                death_out = surv * p_death * 0.5 * (x * cash + x * stock * fee)
                portfolio[:, i] -= death_out
                ledger[:, i] -= discount[i] * death_out
                surv *= math.exp(-hazard * h)
            w[i] = x * stock * fee
        start = end
        if k == c.n_periods:
            payout = terminal_payoff(w[i], a[i], c.g_step, c.surrender_penalty)
            alive[i] = False
        else:
            withdrawal, stop = _call_policy_fn(
                policy_fn or pinn_model.policy_fn, k, w[i], a[i], vs[end, i], rs[end, i],
            )
            payout = np.where(
                stop, surrender_payoff(w[i], a[i], c.g_step, c.surrender_penalty),
                withdrawal_cashflow(withdrawal, c.g_step, c.surrender_penalty),
            )
            alive[i[stop]] = False
            w[i] = np.maximum(w[i] - withdrawal, 0)
            a[i] = np.maximum(a[i] - withdrawal, 0)
        payout = surv * payout
        portfolio[:, i] -= payout
        ledger[:, i] -= discount[i] * payout

    pnl = portfolio * discount
    costs = sum(leg_costs.values())
    error = 1e4 * np.max(np.abs(pnl - (ledger - costs)), axis=1)
    strategies = {}
    for row, name in enumerate(names):
        summary = summarize_pnl(pnl[row], initial_price)
        by_leg = {f"tc_{leg}_bps": float(1e4 * x[row].mean()) for leg, x in leg_costs.items()}
        total = sum(by_leg.values())
        summary.update(by_leg, tc_total_bps=total, mean_tc_bps=total)
        summary["max_conservation_err_bps"] = float(error[row])
        for key, totals in residuals.items():
            if key == "gamma" or full_value_fn is not None or compute_fl_cross_greeks:
                summary[f"mean_abs_residual_{key}"] = float(totals[row] / observations)
        strategies[name] = dict(summary=summary, pnl=pnl[row], discounted_tc=costs[row])
    return dict(
        strategies=strategies, initial_price=initial_price, n_paths=n_paths, seed=seed,
        substeps_per_year=substeps_per_year, bond_maturity=bond_maturity,
        varswap_tenor=varswap_tenor, option_tenor=option_tenor, h_max=h_max,
        tc_bps=tc_bps, band_scale=band_scale, tc_rates_bps=rates,
        tc_scope="four_leg" if multi_leg_tc else "equity_only",
        option_pricing_mode="synthetic_centered_quadratic",
        nonfinite_greek_count=audit.count, max_conservation_err_bps=float(error.max()),
    )

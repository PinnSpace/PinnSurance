"""Information-relaxation estimates for ratcheted GMWB and pro-rata GLWB."""

import math
import time
import warnings
from typing import Any, Callable

import numpy as np
import torch

from pinnsurance.models.fl_ratchet_pinn import (
    _GAMMA_TOL, _effective_g_step, apply_ratchet_impulse_operator,
)
from pinnsurance.sim.paths import simulate_one_period, simulate_paths
from pinnsurance.solvers.lsm import _cross_fit_controls, _martingale_increment
from pinnsurance.solvers.dual_bounds import (
    _impulse_reference,
    _ito_penalty as _ratchet_ito_penalty,
    _make_dual_w_grid,
    _outer_increments,
    _pchip_slopes_w,
    _resolve_device,
    _resolve_specs,
)
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    asymptotic_slopes,
    get_device,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)

__all__ = ["compute_ratchet_dual_upper_bound", "evaluate_ratchet_policy_oos_cv"]


def _impulse(values, w_grid, a_grid, wealth, base, contract, slope, *,
             reference=None, **options):
    """Interpolate post-action values separately for each outer path."""
    if reference is not None:
        values = values - reference
    slopes_w = _pchip_slopes_w(w_grid, values)

    def continuation(w, a, path):
        i = torch.searchsorted(w_grid, w).clamp(1, len(w_grid) - 1)
        j = torch.searchsorted(a_grid, a).clamp(1, len(a_grid) - 1)
        h = w_grid[i] - w_grid[i - 1]
        x = ((w - w_grid[i - 1]) / h).clamp(0, 1)
        y = ((a - a_grid[j - 1]) / (a_grid[j] - a_grid[j - 1])).clamp(0, 1)
        lo = torch.lerp(values[path, i - 1, j - 1], values[path, i - 1, j], y)
        hi = torch.lerp(values[path, i, j - 1], values[path, i, j], y)
        d_lo = torch.lerp(slopes_w[path, i - 1, j - 1], slopes_w[path, i - 1, j], y)
        d_hi = torch.lerp(slopes_w[path, i, j - 1], slopes_w[path, i, j], y)
        cubic = (torch.lerp(lo, hi, x.square() * (3 - 2*x))
                 + h * x * (1 - x) * ((1 - x) * d_lo - x * d_hi))
        if reference is not None:
            # Reconstruct at the endpoint before extending the original tail.
            cubic += _impulse_reference(w.clamp_max(w_grid[-1]), a, contract)
        return cubic + slope * (w - w_grid[-1]).clamp_min(0)

    # The operator carries extra factors unchanged through candidate chunking.
    # Market factors are already fixed on each path, so carry just its index.
    paths = torch.arange(len(values), device=values.device)[:, None, None]
    return apply_ratchet_impulse_operator(
        continuation, wealth, base, contract, v=paths, **options
    )[0]


@torch.no_grad()
def compute_ratchet_dual_upper_bound(
    value_model: Any,
    dim: int,
    *,
    contract: GMWBContract | None = None,
    params: BlackScholesParams | HestonHWParams | None = None,
    bounds: DomainBounds | None = None,
    enable_ratchet: bool = True,
    ratchet_cap: float = 2.0,
    glwb_mode: bool = False,
    mortality_age_x0: float | None = 65.0,
    n_outer: int = 64,
    n_w: int = 51,
    n_a: int = 25,
    n_gamma: int = 41,
    substeps_per_year: int = 24,
    seed: int = 4040,
    device: torch.device | str | None = None,
    outer_chunk: int = 8,
    val_batch_size: int = 65536,
    antithetic: bool = True,
    refine_steps: int = 0,
    use_residual_interp: bool = False,
    use_mixed_innovations: bool = False,
    use_exact_terminal_hedge: bool = False,
    strict_finite: bool = False,
) -> dict[str, Any]:
    """Estimate the normalized dual value using predictable, left-endpoint Greeks.

    Only post-action continuation is gridded. Apply the anniversary operator
    at realized wealth, including at the first decision, and pay the terminal
    benefit directly without a final step-up. Sampling SE excludes time,
    state interpolation and action discretization errors.
    """
    started = time.perf_counter()
    if glwb_mode and (use_residual_interp or use_exact_terminal_hedge):
        raise ValueError("GLWB requires a different reference and exact terminal strike")
    if dim not in (2, 4) or getattr(value_model, "dim", dim) != dim:
        raise ValueError("dim must be 2 or 4 and match the oracle")
    if min(n_outer, outer_chunk, val_batch_size, substeps_per_year) < 1:
        raise ValueError("path, chunk, batch and substep counts must be positive")
    if min(n_w, n_a) < 2 or n_gamma < 4:
        raise ValueError("require n_w, n_a >= 2 and n_gamma >= 4")
    dev = _resolve_device(device, value_model)
    c, p, _, b, _ = _resolve_specs(
        value_model, dim, contract, params, None, bounds, mortality_age_x0
    )
    if enable_ratchet and (ratchet_cap <= 0 or ratchet_cap < c.a0_norm):
        raise ValueError("ratchet_cap must be positive and cover the initial base")
    # Explicit None follows the OOS simulator's market mortality convention.
    age = mortality_age_x0
    if age is None and isinstance(p, HestonHWParams):
        age = p.mortality_age_x0
    paired = antithetic and n_outer >= 4 and n_outer % 2 == 0
    outer = simulate_paths(
        dim=dim, n_paths=n_outer, contract=c, params=p, seed=seed,
        substeps_per_year=substeps_per_year, antithetic=paired,
        return_full_paths=True, device=dev, dtype=torch.float64, mortality_age_x0=age,
    )
    increments = _outer_increments(
        dim, p, outer["anniversary_step_indices"][0], n_outer,
        c.n_periods, seed, paired, dev, outer["dt_sub"],
    )
    a_max = max(b.a_max, ratchet_cap if enable_ratchet else c.a0_norm)
    w_grid = _make_dual_w_grid(b.w_min, max(5.0, b.w_max, a_max + 2.0), n_w, a_max, dev)
    a_grid = torch.linspace(0.0 if enable_ratchet else b.a_min, a_max, n_a,
                            device=dev, dtype=torch.float64)
    initial = w_grid.new_tensor([c.w0]), a_grid.new_tensor([c.a0_norm])
    slopes = asymptotic_slopes(c)
    pathwise = np.empty(n_outer)
    diagnostics = {"nonfinite_greek_count": 0}
    reference = _impulse_reference(w_grid[:, None], a_grid, c) if use_residual_interp else None

    for start in range(0, n_outer, outer_chunk):
        paths = slice(start, min(start + outer_chunk, n_outer))
        for k in range(c.n_periods, 0, -1):
            wg, ag = initial if k == 1 else (w_grid, a_grid)
            penalty = _ratchet_ito_penalty(
                value_model, c, p, None, age, outer, increments, k, paths,
                wg, ag, val_batch_size,
                use_mixed_innovations=use_mixed_innovations,
                use_exact_terminal_hedge=use_exact_terminal_hedge,
                strict_finite=strict_finite, diagnostics=diagnostics,
            )
            wealth = wg[None, :, None]
            end = wealth * outer["w_ratio"][k - 1, paths, None, None]
            if k == c.n_periods:
                guarantee = c.g_step * ag if glwb_mode else c.g_step
                payoff = terminal_payoff(end, ag, guarantee, c.surrender_penalty)
            else:
                payoff = _impulse(
                    post, w_grid, a_grid, end, ag, c, slopes[k],
                    enable_ratchet=enable_ratchet, ratchet_cap=ratchet_cap,
                    glwb_mode=glwb_mode, n_gamma=n_gamma, chunk_size=val_batch_size,
                    refine_steps=refine_steps, reference=reference,
                )
            death = outer["unit_death_pv"][k - 1, paths, None, None]
            discount = outer["discount_survival"][k - 1, paths, None, None]
            post = wealth * death + discount * payoff - penalty
        pathwise[paths] = post[:, 0, 0].cpu().numpy()

    n_bad = diagnostics["nonfinite_greek_count"]
    if n_bad:
        warnings.warn(f"{n_bad} non-finite Greeks were replaced by zero in the dual penalty",
                      RuntimeWarning)
    if strict_finite and not np.isfinite(pathwise).all():
        raise ValueError("non-finite pathwise dual bounds")
    samples = pathwise.reshape(2, -1).mean(0) if paired else pathwise
    se = float(samples.std(ddof=1) / math.sqrt(samples.size)) if samples.size > 1 else math.nan
    mean = float(pathwise.mean())
    return {
        "upper_bound": mean, "std_err": se, "ci95_high": mean + 1.96 * se,
        "method_used": "ito", "elapsed_sec": time.perf_counter() - started,
        "pathwise_bounds": pathwise, "dim": dim, "n_outer": n_outer,
        "use_residual_interp": use_residual_interp,
        "use_mixed_innovations": use_mixed_innovations,
        "use_exact_terminal_hedge": use_exact_terminal_hedge,
        "strict_finite": strict_finite, "nonfinite_greek_count": n_bad,
        "n_inner": 0, "n_w": n_w, "n_a": n_a,
    }


@torch.no_grad()
def evaluate_ratchet_policy_oos_cv(
    policy_fn: Callable[..., Any],
    dim: int,
    contract: GMWBContract,
    params: BlackScholesParams | HestonHWParams,
    enable_ratchet: bool = True,
    ratchet_cap: float = 2.0,
    glwb_mode: bool = False,
    mortality_age_x0: float | None = 65.0,
    n_paths: int = 30_000,
    substeps_per_year: int = 24,
    seed: int = 7777,
    device: torch.device | str | None = None,
    batch_size: int = 15_000,
    *,
    control_variate: bool = True,
    rich_controls: bool = False,
    antithetic: bool = True,
) -> dict[str, Any]:
    """Price a fixed policy on fresh paths with cross-fitted equity and optional rich market controls.

    Form controls from post-decision states and past discounts only. Average
    antithetic pairs before splitting the independent observations into folds.
    """
    if dim not in (2, 4) or min(n_paths, batch_size) < 1:
        raise ValueError("Require dim 2 or 4 and positive path and batch counts")
    if antithetic and n_paths % 2:
        raise ValueError("antithetic=True requires even n_paths")
    if antithetic:
        batch_size = max(2, batch_size - batch_size % 2)
    dev = get_device() if device is None else torch.device(device)
    started = time.perf_counter()
    dt, penalty = contract.dt, contract.surrender_penalty
    n_sub = max(1, round(substeps_per_year * dt))
    counts = torch.zeros(4, dtype=torch.long, device=dev)
    samples = []
    done = 0
    while done < n_paths:
        b = min(batch_size, n_paths - done)
        batch_seed = seed + 1_000_003 * len(samples)
        w = torch.full((b,), contract.w0, dtype=torch.float64, device=dev)
        a = torch.full_like(w, contract.a0_norm)
        v = torch.full_like(w, params.v0) if dim == 4 else None
        r = torch.full_like(w, params.r0) if dim == 4 else None
        alive = torch.ones_like(w, dtype=torch.bool)
        cum_df = torch.ones_like(w)
        pv = torch.zeros_like(w)
        controls = None
        for k in range(1, contract.n_periods + 1):
            step = simulate_one_period(
                dim=dim, w=w, a=a, v=v, r=r, t_start=(k - 1) * dt, dt=dt, params=params,
                n_substeps=n_sub, antithetic=antithetic, seed=batch_seed + 10_007 * (k - 1),
                device=dev, dtype=w.dtype, mortality_age_x0=mortality_age_x0,
                alpha=contract.fee_rate,
            )
            increment = _martingale_increment(
                w, a, alive * cum_df, step["s_ratio"], step["int_r"],
                ratchet_cap=ratchet_cap if enable_ratchet else None,
                rich_controls=rich_controls, time_fraction=(k - 1) / contract.n_periods,
                dt=dt, n_sub=n_sub, params=params, v=v, r=r, r_end=step["r"],
            )
            controls = increment if controls is None else controls + increment
            pv += torch.where(alive, cum_df * step["death_pv"], 0.)
            cum_df *= step["discount_survival"]
            w = step["w"]
            if dim == 4:
                v, r = step["v"], step["r"]
            if k == contract.n_periods:
                g = _effective_g_step(a, contract, glwb_mode)
                pv += torch.where(alive, cum_df * terminal_payoff(w, a, g, penalty), 0.)
                break

            if enable_ratchet:
                a = torch.maximum(a, w).clamp_max(ratchet_cap)
            action, stop = policy_fn(k, w, a) if dim == 2 else policy_fn(k, w, a, v, r)
            gamma = torch.as_tensor(action, device=dev, dtype=w.dtype).reshape(-1)
            stop = torch.as_tensor(stop, device=dev, dtype=torch.bool).reshape(-1)
            g = _effective_g_step(a, contract, glwb_mode)
            if glwb_mode:
                limit = torch.where(a > 1e-12, torch.maximum(g, w), 0.)
                surrender = w - penalty * (w - torch.minimum(g, w)).clamp_min(0.)
            else:
                limit = a
                surrender = surrender_payoff(w, a, g, penalty)
            gamma = torch.minimum(gamma.clamp_min(0.), limit)
            cash = torch.where(stop, surrender, withdrawal_cashflow(gamma, g, penalty))
            pv += cum_df * torch.where(alive, cash, 0.)
            regime = (gamma > _GAMMA_TOL).long() + (gamma > g + _GAMMA_TOL).long()
            regime = torch.where(stop, 3, regime)
            counts += torch.stack([(alive & (regime == code)).sum() for code in range(4)])
            alive = alive & ~stop
            post = (w - gamma).clamp_min(0.)
            if glwb_mode:
                reduce = (gamma > g + 1e-12) & (a > 1e-12)
                a = torch.where(reduce, a * post / (w - g).clamp_min(1e-12), a)
            else:
                a = (a - gamma).clamp_min(0.)
            w, a = torch.where(alive, post, 0.), torch.where(alive, a, 0.)

        units = torch.cat((pv[:, None], controls), 1)
        if antithetic:
            units = units.reshape(2, b // 2, -1).mean(0)
        samples.append(units.cpu())
        done += b

    data = torch.cat(samples)
    raw, x = data[:, 0], data[:, 1:]
    if control_variate:
        adjusted, beta = _cross_fit_controls(raw, x)
    else:
        adjusted, beta = raw, x.new_zeros((2, x.shape[1]))

    def se(z):
        return z.std(0) / math.sqrt(len(z)) if len(z) > 1 else torch.full_like(z[0], math.nan)

    raw_se, std_err = float(se(raw)), float(se(adjusted))
    reduction = (raw_se / std_err)**2 if std_err else (math.inf if raw_se else 1.)
    total = int(counts.sum())
    fractions = (counts.double() / total).tolist() if total else [1., 0., 0., 0.]
    return dict(
        price=float(adjusted.mean()), std_err=std_err, raw_price=float(raw.mean()),
        raw_std_err=raw_se, variance_reduction_factor=reduction, cv_beta=beta.tolist(),
        cv_adjustment_std_err=float(se(adjusted - raw)),
        cv_mean=x.mean(0).tolist(), cv_std_err=se(x).tolist(),
        regime_fractions=dict(zip(("hold", "guaranteed", "excess", "surrender"), fractions)),
        n_paths=n_paths, elapsed_sec=time.perf_counter() - started,
    )

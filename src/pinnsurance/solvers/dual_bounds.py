"""Brown-Smith-Sun (2010) information-relaxation dual upper estimates for GMWB.

Estimates the dual side of a sampling-only numerical primal-dual bracket for the
discrete-withdrawal GMWB price in 2D Black-Scholes, 4D Heston + Hull-White (with optional
deterministic Gompertz mortality), and 5D Heston + Hull-White + CIR stochastic mortality.

What the bracket covers. The penalties have exact zero conditional mean under the simulated
(time-discretized) dynamics, so weak duality holds for the exact pathwise control problem.
The implementation solves that problem numerically: PCHIP-in-w / linear-in-a interpolation
and maximization over finitely many withdrawals have no general one-sided error guarantee
(a finite maximum is biased low), and the SDE time step is not covered either. The
reported standard errors and 95% limits therefore measure Monte Carlo sampling error only.
They are not a rigorous certificate for the continuous-state, continuous-control price.

The default for Greek oracles is a discrete predictable Ito integral (see _ito_penalty).

Nested formulation (Brown, Smith, and Sun 2010):
    For any outer market trajectory ``omega = (xi_1, ..., xi_M)`` and any approximate
    pre-anniversary value surface ``V_hat(t_k^-, w, a, z)``, define the one-step
    martingale penalty on period ``k in {1, ..., M}``:

        p_k(w, a; omega) =
            [w * u_k^{death}(omega) + D_k(omega) * V_hat(t_k^-, w * R_k(omega), a, z_k(omega))]
          - (1 / n_inner) * sum_{m=1}^{n_inner}
            [w * u_k^{death,(m)} + D_k^{(m)} * V_hat(t_k^-, w * R_k^{(m)}, a, z_k^{(m)})],

    where ``{(R_k^{(m)}, D_k^{(m)}, u_k^{death,(m)}, z_k^{(m)})}`` are ``n_inner``
    independent (optionally antithetic-paired) transitions from ``z_{k-1}(omega)`` drawn
    independently of ``xi_k(omega)``. Because ``E[p_k(w, a; omega) | F_{k-1}] = 0`` holds
    identically for every adapted state ``(w, a)`` even for finite ``n_inner``, solving
    exactly the penalized perfect-information dynamic program backward along ``omega`` yields a
    random variable ``U_0(omega)`` satisfying ``E[U_0] >= V_0^*``. When ``V_hat`` equals
    the true value function ``V^*``, the optimal penalty cancels pathwise randomness and
    ``U_0(omega) -> V_0^*`` with near-zero variance.
"""

from __future__ import annotations

import inspect
import math
import time
import warnings
from typing import Any

import numpy as np
import torch

from pinnsurance.sim.paths import _draw_standard_normals, simulate_one_period, simulate_paths
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    asymptotic_slopes,
    build_candidate_withdrawals,
    get_device,
    gompertz_mortality,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)

_EXHAUSTED_TOL = 1e-7
_SURRENDER_W_TOL = 1e-6
_SURRENDER_TIE_TOL = 1e-12


def _resolve_device(
    device: torch.device | str | None,
    value_model: Any = None,
) -> torch.device:
    if device is not None:
        return torch.device(device)
    model_dev = getattr(value_model, "device", None)
    if model_dev is not None:
        return torch.device(model_dev)
    return get_device()


def _resolve_specs(
    value_model: Any,
    dim: int,
    contract: GMWBContract | None,
    params: BlackScholesParams | HestonHWParams | None,
    mortality_params: MortalityParams | None,
    bounds: DomainBounds | None,
    mortality_age_x0: float | None,
) -> tuple[
    GMWBContract,
    BlackScholesParams | HestonHWParams,
    MortalityParams | None,
    DomainBounds,
    float | None,
]:
    if dim not in (2, 4, 5):
        raise ValueError(f"Unsupported dim={dim}; expected one of (2, 4, 5).")

    if contract is None:
        model_contract = getattr(value_model, "contract", None)
        c = model_contract if isinstance(model_contract, GMWBContract) else GMWBContract()
    else:
        c = contract

    if params is None:
        if dim == 2:
            cand = getattr(value_model, "bs_params", None)
            if not isinstance(cand, BlackScholesParams):
                cand = getattr(value_model, "market_params", None)
            p: BlackScholesParams | HestonHWParams = (
                cand if isinstance(cand, BlackScholesParams) else BlackScholesParams()
            )
        else:
            cand = getattr(value_model, "market_params", None)
            if not isinstance(cand, HestonHWParams):
                cand = getattr(value_model, "hhw_params", None)
            p = cand if isinstance(cand, HestonHWParams) else HestonHWParams()
    else:
        p = params

    if dim == 2 and not isinstance(p, BlackScholesParams):
        raise TypeError(f"dim=2 requires BlackScholesParams, got {type(p).__name__}.")
    if dim in (4, 5) and not isinstance(p, HestonHWParams):
        raise TypeError(f"dim={dim} requires HestonHWParams, got {type(p).__name__}.")

    if dim == 5:
        if mortality_params is None:
            cand_m = getattr(value_model, "mortality_params", None)
            mp: MortalityParams | None = (
                cand_m if isinstance(cand_m, MortalityParams) else MortalityParams()
            )
        else:
            mp = mortality_params
    else:
        mp = None

    if bounds is None:
        cand_b = getattr(value_model, "bounds", None)
        b = cand_b if isinstance(cand_b, DomainBounds) else DomainBounds()
    else:
        b = bounds

    age_x0 = mortality_age_x0
    if age_x0 is None:
        model_age = getattr(value_model, "mortality_age_x0", None)
        if model_age is not None:
            age_x0 = float(model_age)
        elif dim == 4 and isinstance(p, HestonHWParams) and p.mortality_age_x0 is not None:
            age_x0 = float(p.mortality_age_x0)
    else:
        age_x0 = float(age_x0)

    return c, p, mp, b, age_x0


def _make_dual_w_grid(
    w_min: float,
    w_max: float,
    n_w: int,
    a_max: float = 1.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Build smoothly stretched sinh wealth grid on ``[w_min, w_max]`` clustered on ``[0, 2]``."""
    center = w_min + min(0.60 * a_max, 0.25 * (w_max - w_min))
    scale = max(0.75 * a_max, 0.15 * (w_max - w_min))
    xi_min = math.asinh((w_min - center) / scale)
    xi_max = math.asinh((w_max - center) / scale)
    xi = np.linspace(xi_min, xi_max, n_w, dtype=np.float64)
    w_np = center + scale * np.sinh(xi)
    w_np[0] = float(w_min)
    w_np[-1] = float(w_max)
    return torch.as_tensor(w_np, dtype=dtype, device=device)


def _is_qvi_pinn(value_model: Any) -> bool:
    return (
        hasattr(value_model, "period_nets")
        and hasattr(value_model, "_value")
        and hasattr(value_model, "factors")
        and not hasattr(value_model, "_value_period")
    )


def _is_gmwb_pino(value_model: Any) -> bool:
    return (
        hasattr(value_model, "period_nets")
        and hasattr(value_model, "_value_period")
        and hasattr(value_model, "param_ranges")
    )


def _is_fd2d(value_model: Any) -> bool:
    return hasattr(value_model, "V_grids") and hasattr(value_model, "eval_value")


def _callable_accepts(fn: Any, param_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == param_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


@torch.no_grad()
def _eval_value_minus_flat(
    value_model: Any,
    k: int,
    t_k: float,
    w_flat: torch.Tensor,
    a_flat: torch.Tensor,
    v_flat: torch.Tensor | None,
    r_flat: torch.Tensor | None,
    mu_flat: torch.Tensor | None,
    *,
    dim: int,
    contract: GMWBContract,
    params: BlackScholesParams | HestonHWParams,
    mortality_age_x0: float | None,
    device: torch.device,
    val_batch_size: int,
    pino_film_cache: dict[int, Any] | None = None,
) -> torch.Tensor:
    """Evaluate ``V_hat(t_k^-, w, a, z)`` on flat 1D tensors in bounded batches."""
    n_total = int(w_flat.shape[0])
    dtype = torch.float64
    if n_total == 0:
        return torch.empty(0, dtype=dtype, device=device)

    m_periods = contract.n_periods
    g_step = contract.g_step
    kappa = contract.surrender_penalty

    # 1) BackwardQVIPINN: period k at tau = 0 IS V(t_k^-, ...); period M is exact terminal payoff.
    if _is_qvi_pinn(value_model):
        if k == m_periods:
            return terminal_payoff(w_flat, a_flat, g_step, kappa).to(device=device, dtype=dtype)
        net = value_model.period_nets[str(k)]
        net_dtype = getattr(net, "dtype", torch.float32)
        model_dev = torch.device(getattr(value_model, "device", device))
        out = torch.empty(n_total, dtype=dtype, device=device)
        factors: tuple[str, ...] = tuple(value_model.factors)
        for s0 in range(0, n_total, val_batch_size):
            s1 = min(s0 + val_batch_size, n_total)
            wc = w_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            ac = a_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            x: dict[str, torch.Tensor] = {
                "tau": torch.zeros_like(wc),
                "w": wc,
                "a": ac,
            }
            if "v" in factors:
                assert v_flat is not None
                x["v"] = v_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            if "r" in factors:
                assert r_flat is not None
                x["r"] = r_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            if "mu" in factors:
                assert mu_flat is not None
                x["mu"] = mu_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            vc = value_model._value(k, x, chunk_size=val_batch_size)
            exhausted = (wc <= _EXHAUSTED_TOL) & (ac <= _EXHAUSTED_TOL)
            vc = torch.where(exhausted, torch.zeros_like(vc), vc)
            out[s0:s1] = vc.to(device=device, dtype=dtype)
        return out

    # 2) GMWBPINO: period k at tau = 0 with fixed psi vector; period M is exact terminal payoff.
    if _is_gmwb_pino(value_model):
        if k == m_periods:
            return terminal_payoff(w_flat, a_flat, g_step, kappa).to(device=device, dtype=dtype)
        assert isinstance(params, HestonHWParams)
        net = value_model.period_nets[str(k)]
        net_dtype = getattr(net, "dtype", torch.float32)
        model_dev = torch.device(getattr(value_model, "device", device))
        age = 65.0 if mortality_age_x0 is None else float(mortality_age_x0)
        psi_const = torch.tensor(
            [
                float(contract.fee_rate),
                float(contract.guaranteed_rate),
                float(contract.surrender_penalty),
                age,
                float(params.rho_sv),
            ],
            dtype=net_dtype,
            device=model_dev,
        )
        film_fixed = None
        if hasattr(net, "compute_film_params"):
            if pino_film_cache is not None and k in pino_film_cache:
                film_fixed = pino_film_cache[k]
            else:
                film_fixed = net.compute_film_params(psi_const.unsqueeze(0))
                if pino_film_cache is not None:
                    pino_film_cache[k] = film_fixed

        out = torch.empty(n_total, dtype=dtype, device=device)
        for s0 in range(0, n_total, val_batch_size):
            s1 = min(s0 + val_batch_size, n_total)
            wc = w_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            ac = a_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            assert v_flat is not None and r_flat is not None
            vc_in = v_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            rc_in = r_flat[s0:s1].to(device=model_dev, dtype=net_dtype)
            psi_batch = psi_const.unsqueeze(0).expand(s1 - s0, 5)
            x = {
                "tau": torch.zeros_like(wc),
                "w": wc,
                "a": ac,
                "v": vc_in,
                "r": rc_in,
            }
            val = value_model._value_period(
                k, x, psi_batch, chunk_size=val_batch_size, film_fixed=film_fixed
            )
            exhausted = (wc <= _EXHAUSTED_TOL) & (ac <= _EXHAUSTED_TOL)
            val = torch.where(exhausted, torch.zeros_like(val), val)
            out[s0:s1] = val.to(device=device, dtype=dtype)
        return out

    # 3) FD2DSolver: exact terminal payoff at k = M; side="minus" spline evaluation at k < M.
    if _is_fd2d(value_model):
        if k == m_periods:
            return terminal_payoff(w_flat, a_flat, g_step, kappa).to(device=device, dtype=dtype)
        w_np_all = w_flat.detach().cpu().numpy()
        a_np_all = a_flat.detach().cpu().numpy()
        out = torch.empty(n_total, dtype=dtype, device=device)
        for s0 in range(0, n_total, val_batch_size):
            s1 = min(s0 + val_batch_size, n_total)
            vals = value_model.eval_value(t_k, w_np_all[s0:s1], a_np_all[s0:s1], side="minus")
            out[s0:s1] = torch.as_tensor(vals, dtype=dtype, device=device).reshape(-1)
        return out

    # 4) Generic duck-typed value model or custom stub (callable or `.eval_value`).
    eval_fn = value_model.eval_value if hasattr(value_model, "eval_value") else value_model
    if not callable(eval_fn):
        raise TypeError(
            f"value_model must define .eval_value(...) or be callable, got {type(value_model).__name__}."
        )
    accepts_side = _callable_accepts(eval_fn, "side")
    accepts_v = dim >= 4 and v_flat is not None and _callable_accepts(eval_fn, "v")
    accepts_r = dim >= 4 and r_flat is not None and _callable_accepts(eval_fn, "r")
    accepts_mu = dim == 5 and mu_flat is not None and _callable_accepts(eval_fn, "mu")

    out = torch.empty(n_total, dtype=dtype, device=device)
    for s0 in range(0, n_total, val_batch_size):
        s1 = min(s0 + val_batch_size, n_total)
        wc = w_flat[s0:s1]
        ac = a_flat[s0:s1]
        kwargs: dict[str, Any] = {}
        if accepts_side:
            kwargs["side"] = "minus"
        if accepts_v and v_flat is not None:
            kwargs["v"] = v_flat[s0:s1]
        if accepts_r and r_flat is not None:
            kwargs["r"] = r_flat[s0:s1]
        if accepts_mu and mu_flat is not None:
            kwargs["mu"] = mu_flat[s0:s1]

        try:
            raw = eval_fn(t_k, wc, ac, **kwargs)
        except TypeError:
            # Fallback to NumPy inputs for pure-NumPy stubs when running on GPU.
            np_kwargs: dict[str, Any] = {}
            if accepts_side:
                np_kwargs["side"] = "minus"
            if accepts_v and v_flat is not None:
                np_kwargs["v"] = v_flat[s0:s1].detach().cpu().numpy()
            if accepts_r and r_flat is not None:
                np_kwargs["r"] = r_flat[s0:s1].detach().cpu().numpy()
            if accepts_mu and mu_flat is not None:
                np_kwargs["mu"] = mu_flat[s0:s1].detach().cpu().numpy()
            raw = eval_fn(
                t_k,
                wc.detach().cpu().numpy(),
                ac.detach().cpu().numpy(),
                **np_kwargs,
            )

        res_t = torch.as_tensor(raw, dtype=dtype, device=device)
        if res_t.ndim == 0:
            out[s0:s1] = res_t.expand(s1 - s0)
        else:
            out[s0:s1] = res_t.reshape(-1)
    return out


def _n_drivers_for_dim(dim: int) -> int:
    if dim == 2:
        return 1
    if dim == 4:
        return 3
    if dim == 5:
        return 4
    raise ValueError(f"Unsupported dim={dim}; expected one of (2, 4, 5).")


def _draw_stratified_bridge_shocks(
    n_substeps: int,
    n_drivers: int,
    b_out: int,
    n_inner: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Draw exact unbiased stratified-antithetic Brownian-bridge shocks ``(S, d, B_out * n_inner)``.

    Stratifies the period-sum normal ``Z_tot = (1 / sqrt(S)) * sum_s z_{s,0}`` of the
    equity Brownian driver across ``n_inner`` equal-probability strata (paired antithetically
    via ``(U_j, 1 - U_j)`` when ``n_inner`` is even) and projects substep shocks via the
    exact Brownian bridge. The mixture law over the ``n_inner`` branches for every outer
    path is identically ``N(0, I_{S * d})``, preserving exact zero conditional mean
    ``E[p_k | F_{k-1}] = 0`` for any finite ``n_inner >= 1`` while sharply reducing
    nested-MC variance on convex GMWB payoffs.
    """
    inv_sqrt_s = 1.0 / math.sqrt(float(n_substeps))
    sqrt2 = math.sqrt(2.0)

    if n_inner >= 2 and n_inner % 2 == 0:
        half = n_inner // 2
        strata = torch.arange(half, dtype=dtype, device=device)[None, :]
        eps = torch.rand((b_out, half), dtype=dtype, device=device, generator=generator).clamp(
            1e-12, 1.0 - 1e-12
        )
        u = (strata + eps) / float(n_inner)  # strictly inside (0, 0.5), symmetric with 1 - u
        z_tot = sqrt2 * torch.erfinv(2.0 * u - 1.0)  # (B_out, half)

        eta0 = torch.randn((n_substeps, b_out, half), dtype=dtype, device=device, generator=generator)
        z0_half = eta0 - eta0.mean(dim=0, keepdim=True) + z_tot[None, :, :] * inv_sqrt_s

        if n_drivers > 1:
            z_rest_half = torch.randn(
                (n_substeps, n_drivers - 1, b_out, half),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            z_half = torch.cat([z0_half.unsqueeze(1), z_rest_half], dim=1)
        else:
            z_half = z0_half.unsqueeze(1)

        # Pair [z_half, -z_half] along the inner dimension for each outer path independently
        z_full = torch.cat([z_half, -z_half], dim=3)  # (S, d, B_out, n_inner)
        return z_full.reshape(n_substeps, n_drivers, b_out * n_inner)

    # Odd n_inner: exact n_inner-stratum stratified Brownian bridge
    strata = torch.arange(n_inner, dtype=dtype, device=device)[None, :]
    eps = torch.rand((b_out, n_inner), dtype=dtype, device=device, generator=generator).clamp(
        1e-12, 1.0 - 1e-12
    )
    u = (strata + eps) / float(n_inner)
    z_tot = sqrt2 * torch.erfinv(2.0 * u - 1.0)

    eta0 = torch.randn((n_substeps, b_out, n_inner), dtype=dtype, device=device, generator=generator)
    z0 = eta0 - eta0.mean(dim=0, keepdim=True) + z_tot[None, :, :] * inv_sqrt_s

    if n_drivers > 1:
        z_rest = torch.randn(
            (n_substeps, n_drivers - 1, b_out, n_inner),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        z_full = torch.cat([z0.unsqueeze(1), z_rest], dim=1)
    else:
        z_full = z0.unsqueeze(1)
    return z_full.reshape(n_substeps, n_drivers, b_out * n_inner)


@torch.no_grad()
def _simulate_inner_transitions(
    dim: int,
    t_start: float,
    dt: float,
    b_out: int,
    n_inner: int,
    params: BlackScholesParams | HestonHWParams,
    mortality_params: MortalityParams | None,
    v_prev: torch.Tensor | None,
    r_prev: torch.Tensor | None,
    mu_prev: torch.Tensor | None,
    n_substeps: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    mortality_age_x0: float | None,
    alpha: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Draw ``n_inner`` independent stratified-antithetic transitions per outer path."""
    n_drv = _n_drivers_for_dim(dim)
    shocks = _draw_stratified_bridge_shocks(
        n_substeps=n_substeps,
        n_drivers=n_drv,
        b_out=b_out,
        n_inner=n_inner,
        generator=generator,
        device=device,
        dtype=dtype,
    )

    n_base = b_out * n_inner
    unit_w = torch.ones(n_base, dtype=dtype, device=device)
    unit_a = torch.ones(n_base, dtype=dtype, device=device)
    v_in = None if v_prev is None else v_prev.unsqueeze(1).expand(b_out, n_inner).reshape(-1)
    r_in = None if r_prev is None else r_prev.unsqueeze(1).expand(b_out, n_inner).reshape(-1)
    mu_in = None if mu_prev is None else mu_prev.unsqueeze(1).expand(b_out, n_inner).reshape(-1)

    step = simulate_one_period(
        dim=dim,
        w=unit_w,
        a=unit_a,
        t_start=t_start,
        dt=dt,
        params=params,
        mortality_params=mortality_params,
        v=v_in,
        r=r_in,
        mu=mu_in,
        n_substeps=n_substeps,
        antithetic=False,
        double_antithetic=False,
        shocks=shocks,
        device=device,
        dtype=dtype,
        mortality_age_x0=mortality_age_x0,
        alpha=alpha,
    )

    def _unpack(x: torch.Tensor | None) -> torch.Tensor | None:
        if x is None:
            return None
        return x.reshape(b_out, n_inner)

    r_out = _unpack(step["w"])
    d_out = _unpack(step["discount_survival"])
    u_death_out = _unpack(step["death_pv"])
    assert r_out is not None and d_out is not None and u_death_out is not None
    return r_out, d_out, u_death_out, _unpack(step["v"]), _unpack(step["r"]), _unpack(step["mu"])


@torch.no_grad()
def _compute_step_penalty(
    value_model: Any,
    dim: int,
    k: int,
    contract: GMWBContract,
    params: BlackScholesParams | HestonHWParams,
    mortality_params: MortalityParams | None,
    w_grid: torch.Tensor,
    a_grid: torch.Tensor,
    r_out: torch.Tensor,
    d_out: torch.Tensor,
    u_death_out: torch.Tensor,
    z_prev: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    z_out: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    n_inner: int,
    n_substeps: int,
    generator: torch.Generator,
    device: torch.device,
    mortality_age_x0: float | None,
    val_batch_size: int,
    pino_film_cache: dict[int, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute one-step martingale penalty ``p_k = realized - cond_exp`` on ``(w_grid, a_grid)``.

    Parameters
    ----------
    w_grid : torch.Tensor, shape (n_w,)
        Wealth grid nodes at ``t_{k-1}^+``.
    a_grid : torch.Tensor, shape (n_a,)
        Benefit base grid nodes at ``t_{k-1}^+``.
    r_out, d_out, u_death_out : torch.Tensor, shape (B_out,)
        Outer transition factors over period ``k`` (``[t_{k-1}, t_k]``).
    z_prev, z_out : tuple of (v, r, mu) tensors of shape (B_out,) or None
        Exogenous factors at ``t_{k-1}`` and ``t_k`` respectively.

    Returns
    -------
    penalty, realized, cond_exp : torch.Tensor, each shape (B_out, n_w, n_a)
        Exact zero-conditional-mean dual martingale penalty ``p_k`` and its components.
    """
    b_out = int(r_out.shape[0])
    n_w = int(w_grid.shape[0])
    n_a = int(a_grid.shape[0])
    dt = contract.dt
    t_start = (k - 1) * dt
    t_k = k * dt
    dtype = torch.float64

    v_prev, r_prev, mu_prev = z_prev
    v_out, r_rate_out, mu_out = z_out

    # 1) Realized 1-step continuation on outer paths: shape (B_out, n_w, n_a)
    w_out_next = r_out[:, None, None] * w_grid[None, :, None]  # (B_out, n_w, 1)
    w_out_full = w_out_next.expand(b_out, n_w, n_a).reshape(-1)
    a_out_full = a_grid[None, None, :].expand(b_out, n_w, n_a).reshape(-1)
    v_out_full = (
        None if v_out is None else v_out[:, None, None].expand(b_out, n_w, n_a).reshape(-1)
    )
    r_out_full = (
        None
        if r_rate_out is None
        else r_rate_out[:, None, None].expand(b_out, n_w, n_a).reshape(-1)
    )
    mu_out_full = (
        None if mu_out is None else mu_out[:, None, None].expand(b_out, n_w, n_a).reshape(-1)
    )

    v_hat_out = _eval_value_minus_flat(
        value_model,
        k,
        t_k,
        w_out_full,
        a_out_full,
        v_out_full,
        r_out_full,
        mu_out_full,
        dim=dim,
        contract=contract,
        params=params,
        mortality_age_x0=mortality_age_x0,
        device=device,
        val_batch_size=val_batch_size,
        pino_film_cache=pino_film_cache,
    ).reshape(b_out, n_w, n_a)

    realized = (
        w_grid[None, :, None] * u_death_out[:, None, None]
        + d_out[:, None, None] * v_hat_out
    )

    # 2) Independent inner draws from z_{k-1}(omega) -> shape (B_out, n_inner)
    r_in, d_in, u_death_in, v_in, r_rate_in, mu_in = _simulate_inner_transitions(
        dim=dim,
        t_start=t_start,
        dt=dt,
        b_out=b_out,
        n_inner=n_inner,
        params=params,
        mortality_params=mortality_params,
        v_prev=v_prev,
        r_prev=r_prev,
        mu_prev=mu_prev,
        n_substeps=n_substeps,
        generator=generator,
        device=device,
        dtype=dtype,
        mortality_age_x0=mortality_age_x0,
        alpha=contract.fee_rate,
    )

    # 3) Accumulate conditional expectation over inner draws in memory-bounded slices
    pts_per_inner = max(1, b_out * n_w * n_a)
    m_step = max(1, (2 * val_batch_size) // pts_per_inner)
    cond_sum = torch.zeros((b_out, n_w, n_a), dtype=dtype, device=device)

    for m0 in range(0, n_inner, m_step):
        m1 = min(m0 + m_step, n_inner)
        dm = m1 - m0
        r_sl = r_in[:, m0:m1]  # (B_out, dm)
        d_sl = d_in[:, m0:m1]
        u_sl = u_death_in[:, m0:m1]

        w_in_full = (
            (r_sl[:, :, None] * w_grid[None, None, :])
            .unsqueeze(-1)
            .expand(b_out, dm, n_w, n_a)
            .reshape(-1)
        )
        a_in_full = a_grid[None, None, None, :].expand(b_out, dm, n_w, n_a).reshape(-1)
        v_in_full = (
            None
            if v_in is None
            else v_in[:, m0:m1, None, None].expand(b_out, dm, n_w, n_a).reshape(-1)
        )
        r_in_full = (
            None
            if r_rate_in is None
            else r_rate_in[:, m0:m1, None, None].expand(b_out, dm, n_w, n_a).reshape(-1)
        )
        mu_in_full = (
            None
            if mu_in is None
            else mu_in[:, m0:m1, None, None].expand(b_out, dm, n_w, n_a).reshape(-1)
        )

        v_hat_in = _eval_value_minus_flat(
            value_model,
            k,
            t_k,
            w_in_full,
            a_in_full,
            v_in_full,
            r_in_full,
            mu_in_full,
            dim=dim,
            contract=contract,
            params=params,
            mortality_age_x0=mortality_age_x0,
            device=device,
            val_batch_size=val_batch_size,
            pino_film_cache=pino_film_cache,
        ).reshape(b_out, dm, n_w, n_a)

        step_vals = (
            w_grid[None, None, :, None] * u_sl[:, :, None, None]
            + d_sl[:, :, None, None] * v_hat_in
        )
        cond_sum = cond_sum + step_vals.sum(dim=1)

    cond_exp = cond_sum / float(n_inner)
    penalty = realized - cond_exp
    return penalty, realized, cond_exp


def _pchip_slopes_w(w_grid: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Shape-preserving Fritsch-Carlson PCHIP derivatives dV/dw along dim=1 of ``(B, n_w, n_a)``."""
    n_w = int(w_grid.shape[0])
    h = (w_grid[1:] - w_grid[:-1])[None, :, None]  # (1, n_w - 1, 1)
    delta = (values[:, 1:, :] - values[:, :-1, :]) / h  # (B, n_w - 1, n_a)
    if n_w == 2:
        return torch.cat([delta, delta], dim=1)

    d_left = delta[:, :-1, :]
    d_right = delta[:, 1:, :]
    same_sign = (d_left * d_right) > 0.0
    w1 = 2.0 * h[:, 1:, :] + h[:, :-1, :]
    w2 = h[:, 1:, :] + 2.0 * h[:, :-1, :]
    safe_l = torch.where(same_sign, d_left, torch.ones_like(d_left))
    safe_r = torch.where(same_sign, d_right, torch.ones_like(d_right))
    d_int = torch.where(same_sign, (w1 + w2) / (w1 / safe_l + w2 / safe_r), torch.zeros_like(d_left))

    # Fritsch-Butland / SciPy PCHIP three-point endpoint slopes
    h0 = h[:, 0, :]
    h1 = h[:, 1, :]
    del0 = delta[:, 0, :]
    del1 = delta[:, 1, :]
    d0 = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1)
    d0 = torch.where(d0 * del0 <= 0.0, torch.zeros_like(d0), d0)
    d0 = torch.where(
        (del0 * del1 <= 0.0) & (d0.abs() > 3.0 * del0.abs()),
        3.0 * del0,
        d0,
    )

    hm1 = h[:, -1, :]
    hm2 = h[:, -2, :]
    delm1 = delta[:, -1, :]
    delm2 = delta[:, -2, :]
    dn = ((2.0 * hm1 + hm2) * delm1 - hm1 * delm2) / (hm1 + hm2)
    dn = torch.where(dn * delm1 <= 0.0, torch.zeros_like(dn), dn)
    dn = torch.where(
        (delm1 * delm2 <= 0.0) & (dn.abs() > 3.0 * delm1.abs()),
        3.0 * delm1,
        dn,
    )
    return torch.cat([d0.unsqueeze(1), d_int, dn.unsqueeze(1)], dim=1)


def _interp_1d_w_pchip(
    w_grid: torch.Tensor,
    values: torch.Tensor,
    w_query: torch.Tensor,
    slope_hi: float,
) -> torch.Tensor:
    """Shape-preserving PCHIP interpolation along ``w`` with exact linear tail above ``w_grid[-1]``.

    Parameters
    ----------
    w_grid : torch.Tensor, shape (n_w,)
    values : torch.Tensor, shape (B_out, n_w, n_a)
    w_query : torch.Tensor, shape (B_out, n_q)
    slope_hi : float
        Asymptotic slope for linear extrapolation when ``w_query > w_grid[-1]``.

    Returns
    -------
    torch.Tensor, shape (B_out, n_q, n_a)
    """
    n_w = int(w_grid.shape[0])
    n_a = int(values.shape[2])
    w_min = w_grid[0]
    w_max = w_grid[-1]

    slopes_w = _pchip_slopes_w(w_grid, values)

    w_clamped = w_query.clamp(min=w_min, max=w_max)
    idx = torch.searchsorted(w_grid, w_clamped, right=True) - 1
    idx = idx.clamp(0, n_w - 2)
    w_lo = w_grid[idx]
    w_hi = w_grid[idx + 1]
    h_i = w_hi - w_lo
    t = (w_clamped - w_lo) / h_i
    t2 = t * t
    t3 = t2 * t
    h00 = (2.0 * t3 - 3.0 * t2 + 1.0).unsqueeze(-1)
    h10 = ((t3 - 2.0 * t2 + t) * h_i).unsqueeze(-1)
    h01 = (-2.0 * t3 + 3.0 * t2).unsqueeze(-1)
    h11 = ((t3 - t2) * h_i).unsqueeze(-1)

    idx_exp = idx.unsqueeze(-1).expand(-1, -1, n_a)
    v_lo = torch.gather(values, dim=1, index=idx_exp)
    v_hi = torch.gather(values, dim=1, index=idx_exp + 1)
    d_lo = torch.gather(slopes_w, dim=1, index=idx_exp)
    d_hi = torch.gather(slopes_w, dim=1, index=idx_exp + 1)

    out = h00 * v_lo + h10 * d_lo + h01 * v_hi + h11 * d_hi
    excess = (w_query - w_max).clamp(min=0.0)
    return out + float(slope_hi) * excess.unsqueeze(-1)


def _interp_2d_pchip_point(
    w_grid: torch.Tensor,
    a_grid: torch.Tensor,
    values: torch.Tensor,
    w_query: torch.Tensor,
    a_scalar: float,
    slope_hi: float,
) -> torch.Tensor:
    """Interpolate ``values`` ``(B_out, n_w, n_a)`` at ``(w_query[b], a_scalar)`` (linear in a, PCHIP in w)."""
    n_a = int(a_grid.shape[0])
    a_q = torch.tensor([float(a_scalar)], dtype=a_grid.dtype, device=a_grid.device).clamp(
        min=a_grid[0], max=a_grid[-1]
    )
    ia = (torch.searchsorted(a_grid, a_q, right=True) - 1).clamp(0, n_a - 2)
    ia0 = int(ia.item())
    ta = float(((a_q - a_grid[ia0]) / (a_grid[ia0 + 1] - a_grid[ia0])).item())

    # Collapse along a first -> shape (B_out, n_w, 1)
    val_at_a = ((1.0 - ta) * values[:, :, ia0] + ta * values[:, :, ia0 + 1]).unsqueeze(-1)
    out = _interp_1d_w_pchip(w_grid, val_at_a, w_query.unsqueeze(1), slope_hi=slope_hi)
    return out[:, 0, 0]


def _precompute_impulse_operator_tables(
    w_grid: torch.Tensor,
    a_grid: torch.Tensor,
    contract: GMWBContract,
    n_gamma: int,
    use_residual_interp: bool = False,
) -> dict[str, torch.Tensor]:
    """Precompute state-grid PCHIP-in-w / linear-in-a tables for vectorized impulse control."""
    n_w = int(w_grid.shape[0])
    n_a = int(a_grid.shape[0])
    g_step = contract.g_step
    kappa = contract.surrender_penalty

    w_mesh = w_grid[:, None]
    a_mesh = a_grid[None, :]
    cand_gammas = build_candidate_withdrawals(w_mesh, a_mesh, g_step, n_grid=n_gamma)
    cf_cand = withdrawal_cashflow(cand_gammas, g_step, kappa)
    surr_grid = surrender_payoff(w_mesh, a_mesh, g_step, kappa)
    surr_guard = w_mesh > _SURRENDER_W_TOL

    w_post = (w_grid[:, None, None] - cand_gammas).clamp(min=0.0)
    a_post = (a_grid[None, :, None] - cand_gammas).clamp(min=0.0)
    exhausted = (w_post <= _EXHAUSTED_TOL) & (a_post <= _EXHAUSTED_TOL)

    w_clamped = w_post.clamp(min=w_grid[0], max=w_grid[-1])
    a_clamped = a_post.clamp(min=a_grid[0], max=a_grid[-1])

    iw = (torch.searchsorted(w_grid, w_clamped, right=True) - 1).clamp(0, n_w - 2)
    ia = (torch.searchsorted(a_grid, a_clamped, right=True) - 1).clamp(0, n_a - 2)
    h_w = w_grid[iw + 1] - w_grid[iw]
    tw = (w_clamped - w_grid[iw]) / h_w
    tw2 = tw * tw
    tw3 = tw2 * tw
    hw00 = 2.0 * tw3 - 3.0 * tw2 + 1.0
    hw10 = (tw3 - 2.0 * tw2 + tw) * h_w
    hw01 = -2.0 * tw3 + 3.0 * tw2
    hw11 = (tw3 - tw2) * h_w

    ta = (a_clamped - a_grid[ia]) / (a_grid[ia + 1] - a_grid[ia])
    one_m_ta = 1.0 - ta

    idx00 = (iw * n_a + ia).reshape(-1)
    idx01 = (iw * n_a + (ia + 1)).reshape(-1)
    idx10 = ((iw + 1) * n_a + ia).reshape(-1)
    idx11 = ((iw + 1) * n_a + (ia + 1)).reshape(-1)

    tables = {
        "cf_cand": cf_cand,
        "surr_grid": surr_grid,
        "surr_guard": surr_guard,
        "exhausted": exhausted,
        "idx00": idx00,
        "idx01": idx01,
        "idx10": idx10,
        "idx11": idx11,
        "vw00": (hw00 * one_m_ta).reshape(-1),
        "vw01": (hw00 * ta).reshape(-1),
        "vw10": (hw01 * one_m_ta).reshape(-1),
        "vw11": (hw01 * ta).reshape(-1),
        "dw00": (hw10 * one_m_ta).reshape(-1),
        "dw01": (hw10 * ta).reshape(-1),
        "dw10": (hw11 * one_m_ta).reshape(-1),
        "dw11": (hw11 * ta).reshape(-1),
    }
    if use_residual_interp:
        tables["reference"] = _impulse_reference(w_mesh, a_mesh, contract)
        tables["post_reference"] = _impulse_reference(w_post, a_post, contract)
    return tables


def _apply_grid_impulse_control(
    w_grid: torch.Tensor,
    u_plus: torch.Tensor,
    tables: dict[str, torch.Tensor],
    n_gamma: int,
) -> torch.Tensor:
    """Apply exact anniversary impulse control ``M`` to ``u_plus`` of shape ``(B_out, n_w, n_a)``."""
    b_out, n_w, n_a = u_plus.shape
    if "reference" in tables:
        u_plus = u_plus - tables["reference"]
    du_dw = _pchip_slopes_w(w_grid, u_plus)
    u_flat = u_plus.reshape(b_out, n_w * n_a)
    d_flat = du_dw.reshape(b_out, n_w * n_a)

    i00, i01, i10, i11 = tables["idx00"], tables["idx01"], tables["idx10"], tables["idx11"]
    v_post = (
        tables["vw00"][None, :] * u_flat[:, i00]
        + tables["vw01"][None, :] * u_flat[:, i01]
        + tables["vw10"][None, :] * u_flat[:, i10]
        + tables["vw11"][None, :] * u_flat[:, i11]
        + tables["dw00"][None, :] * d_flat[:, i00]
        + tables["dw01"][None, :] * d_flat[:, i01]
        + tables["dw10"][None, :] * d_flat[:, i10]
        + tables["dw11"][None, :] * d_flat[:, i11]
    ).reshape(b_out, n_w, n_a, n_gamma)

    if "post_reference" in tables:
        v_post += tables["post_reference"]
    v_post = torch.where(tables["exhausted"][None, :, :, :], torch.zeros_like(v_post), v_post)
    best_withdraw = (tables["cf_cand"][None, :, :, :] + v_post).max(dim=-1).values

    surr_grid = tables["surr_grid"][None, :, :]
    use_surr = (surr_grid > best_withdraw + _SURRENDER_TIE_TOL) & tables["surr_guard"][None, :, :]
    return torch.where(use_surr, surr_grid.expand_as(best_withdraw), best_withdraw)


def _outer_increments(
    dim: int, params: BlackScholesParams | HestonHWParams, n_sub: int,
    n_outer: int, periods: int, seed: int, paired: bool, device: torch.device, h: float,
) -> torch.Tensor:
    """Replay simulate_paths' per-period RNG streams, including clipped CIR shocks."""
    chol = None
    if dim >= 4:
        assert isinstance(params, HestonHWParams)
        chol = torch.linalg.cholesky(
            torch.as_tensor(params.correlation_matrix(), dtype=torch.float64, device=device)
        )
    increments = []
    for period in range(periods):
        gen = torch.Generator(device=device).manual_seed(seed + 10_007 * period)
        z = _draw_standard_normals(
            n_sub, _n_drivers_for_dim(dim), n_outer, paired, device, torch.float64, gen
        )
        if chol is not None:
            z[:, :3] = chol @ z[:, :3]  # fourth driver is independent
        increments.append(z * math.sqrt(h))
    return torch.cat(increments)


def _lognormal_max_mean(
    forward: torch.Tensor, strike: torch.Tensor, variance: torch.Tensor
) -> torch.Tensor:
    """``E[max(X, K)]`` for lognormal ``X`` with mean ``forward`` and log-variance ``variance``.

    This is ``forward`` plus an undiscounted Black-Scholes put. Where the forward, the strike
    or the variance vanishes, ``X`` is deterministic or the put is worthless, and the result
    is ``max(forward, strike)``.
    """
    forward, strike, variance = torch.broadcast_tensors(forward, strike, variance)
    regular = (forward > 0.0) & (strike > 0.0) & (variance > 0.0)
    f, x, total = (torch.where(regular, z, 1.0) for z in (forward, strike, variance))
    vol = total.sqrt()
    d1 = (f.log() - x.log()) / vol + 0.5 * vol
    value = x * torch.special.ndtr(vol - d1) + f * torch.special.ndtr(d1)
    return torch.where(regular, value, torch.maximum(forward, strike))


def _impulse_reference(w: torch.Tensor, a: torch.Tensor, contract: GMWBContract) -> torch.Tensor:
    """Smooth terminal payoff with fixed total log-variance 0.04."""
    strike = a - contract.surrender_penalty * (a - contract.g_step).clamp_min(0.)
    return _lognormal_max_mean(w, strike, w.new_tensor(.04))


# Factor shock belonging to each factor Greek: (row of `increments`, correlation with equity).
_FACTOR_SHOCKS = {"vega_v": (1, "rho_sv"), "rho": (2, "rho_sr"), "mort_sens": (3, None)}
_MIXED_STENCIL = 0.01  # relative wealth bump when a period starts from a single wealth


@torch.no_grad()
def _ito_penalty(
    model: Any, contract: GMWBContract, params: BlackScholesParams | HestonHWParams,
    mortality: MortalityParams | None, age: float | None, outer: dict[str, Any],
    increments: torch.Tensor, k: int, paths: slice, w_grid: torch.Tensor,
    a_grid: torch.Tensor, batch_size: int, *,
    use_mixed_innovations: bool = False, use_exact_terminal_hedge: bool = False,
    strict_finite: bool = False, diagnostics: dict[str, int] | None = None,
) -> torch.Tensor:
    """Period-local discounted integral on each post-action (w,a) grid point.

    Left-endpoint Greeks and discount factors multiply centered innovations.
    The log-Euler equity return and its centered square have conditional
    mean zero for any mesh, as do the Gaussian factor shocks. The trapezoid
    death benefit shares half the equity innovation at the right endpoint.
    This does not remove SDE, interpolation or control-grid approximation error.

    Mixed innovations. One substep takes ``w`` to ``w G (1 + m1)`` with
    ``G = exp((r - alpha) h)`` and ``m1 = exp(sqrt(v) dB_S - v h / 2) - 1``, and factor ``i``
    away from its conditional mean by ``s_i dB_i``. The cross term of the Taylor expansion is
    ``V_wi w G s_i m1 dB_i``. By Girsanov ``E[m1 dB_i | F_j] = rho_Si sqrt(v) h`` holds
    exactly, not just to leading order, so ``m1 dB_i - rho_Si sqrt(v) h`` is centered for any
    ``h``. Mortality is independent of equity. ``w V_wi`` is the wealth-grid derivative
    of the factor Greek; it is predictable, so its error costs variance but adds no bias.

    Exact terminal hedge. Over the last substep of period ``M`` the rate, variance and hazard
    are frozen and the payoff ``max(W_T, K(A))`` depends on equity alone. Its exact centered
    innovation then replaces every Greek term of that substep. The death benefit innovation
    is kept. Only valid for the plain payoff strike ``K(A) = A - kappa (A - G)^+``.

    Non-finite Greeks are counted in ``diagnostics["nonfinite_greek_count"]`` and replaced by
    zero (with a warning if ``diagnostics`` is None). That choice is predictable, so the
    penalty stays centered but hedges less. With ``strict_finite`` they raise ``ValueError``.
    """
    single = use_mixed_innovations and not isinstance(params, BlackScholesParams) \
        and w_grid.numel() == 1
    if single:  # e.g. period 1, which starts from w0 alone: add neighbours to difference
        w_grid = w_grid * w_grid.new_tensor([1 - _MIXED_STENCIL, 1.0, 1 + _MIXED_STENCIL])
    h = outer["dt_sub"]
    end = outer["anniversary_step_indices"][k - 1]
    start = 0 if k == 1 else outer["anniversary_step_indices"][k - 2]
    index = outer["s_index"][:, paths]
    discount = torch.ones_like(index[start])
    shape = (discount.numel(), w_grid.numel(), a_grid.numel())
    penalty = w_grid.new_zeros(shape)
    a = a_grid.expand(shape).reshape(-1)
    fn = model.eval_value_and_greeks
    options = {"side": "plus"} if _callable_accepts(fn, "side") else {}
    if _is_gmwb_pino(model):
        assert isinstance(params, HestonHWParams)
        options["psi"] = w_grid.new_tensor([
            contract.fee_rate, contract.guaranteed_rate, contract.surrender_penalty,
            65.0 if age is None else age, params.rho_sv,
        ])

    def broadcast(x: torch.Tensor) -> torch.Tensor:
        return x[:, None, None].expand(shape).reshape(-1)

    fee = math.exp(-contract.fee_rate * h)
    ou_scale = 1.0
    if isinstance(params, HestonHWParams) and params.kappa_r > 1e-12:
        z = 2 * params.kappa_r * h
        ou_scale = math.sqrt(-math.expm1(-z) / z)

    for j in range(start, end):
        elapsed = (j - start) * h
        t = (k - 1) * contract.dt + elapsed
        ratio = index[j] / index[start] * math.exp(-contract.fee_rate * elapsed)
        w = (ratio[:, None, None] * w_grid[None, :, None]).expand(shape).reshape(-1)
        dw = increments[j, :, paths]
        terminal = use_exact_terminal_hedge and k == contract.n_periods and j == end - 1
        factors = {}
        factor_scale = {}
        if isinstance(params, BlackScholesParams):
            rate = params.r
            vol = params.sigma
            variance = vol**2
            hazard = max(0.0, params.mortality_rate)
        else:
            factors["v"] = outer["v"][j, paths]
            rate = factors["r"] = outer["r"][j, paths]
            variance = factors["v"]
            vol = variance.sqrt()
            factor_scale["vega_v"] = params.xi * vol
            factor_scale["rho"] = params.sigma_r * ou_scale
            hazard = 0.0
        if mortality is not None:
            hazard = factors["mu"] = outer["mu"][j, paths]
            factor_scale["mort_sens"] = mortality.sigma_mu * hazard.sqrt()
        elif age is not None:
            hazard = float(gompertz_mortality(t + 0.5 * h, age))

        rate = torch.as_tensor(rate, device=w.device, dtype=w.dtype)
        hazard = torch.as_tensor(hazard, device=w.device, dtype=w.dtype)
        vh = torch.as_tensor(variance * h, device=w.device, dtype=w.dtype)
        d_next = discount * torch.exp(-(rate + hazard) * h)
        p_death = -torch.expm1(-hazard * h)
        m1 = torch.expm1(vol * dw[0] - 0.5 * vh)
        m2 = m1.square() - torch.expm1(vh)
        shocks = {name: x * dw[_FACTOR_SHOCKS[name][0]] for name, x in factor_scale.items()}
        penalty.view(-1).add_(w * broadcast(0.5 * discount * p_death * fee * m1))
        growth = torch.exp((rate - contract.fee_rate) * h)
        if terminal:
            strike = a - contract.surrender_penalty * (a - contract.g_step).clamp(min=0.0)
            forward = w * broadcast(growth.expand_as(discount))
            payoff = torch.maximum(forward * broadcast(1.0 + m1), strike)
            mean = _lognormal_max_mean(forward, strike, broadcast(vh.expand_as(discount)))
            penalty.view(-1).add_(broadcast(d_next) * (payoff - mean))
            break  # nothing else of period M depends on the last substep
        inputs = {name: broadcast(x) for name, x in factors.items()}
        weights = {name: broadcast(d_next * x) for name, x in shocks.items()}
        weights["delta"] = w * broadcast(discount * fee * torch.exp(-hazard * h) * m1)
        weights["gamma"] = w.square() * broadcast(
            0.5 * d_next * torch.exp(2 * (rate - contract.fee_rate) * h) * m2
        )
        cross = {name: torch.zeros_like(w) for name in shocks} if use_mixed_innovations else {}
        for offset in range(0, w.numel(), batch_size):
            rows = slice(offset, offset + batch_size)
            kwargs = {name: x[rows] for name, x in inputs.items()}
            wc, ac = w[rows], a[rows]
            if _is_fd2d(model):
                wc, ac = wc.cpu().numpy(), ac.cpu().numpy()
            with torch.enable_grad():
                result = fn(t, wc, ac, **kwargs, **options)
            greeks = result if isinstance(result, dict) else dict(zip(("delta", "gamma"), result[1:]))
            for name, weight in weights.items():
                if greeks.get(name) is None:
                    continue
                greek = torch.as_tensor(greeks[name], device=w.device, dtype=w.dtype).detach()
                greek = greek.reshape(-1).expand(weight[rows].numel())
                bad = ~torch.isfinite(greek)
                n_bad = int(bad.sum())
                if n_bad:
                    if strict_finite:
                        raise ValueError(f"{n_bad} non-finite {name} values at t={t:.6g}")
                    if diagnostics is None:
                        warnings.warn(f"{n_bad} non-finite {name} values set to zero", RuntimeWarning)
                    else:
                        diagnostics["nonfinite_greek_count"] = (
                            diagnostics.get("nonfinite_greek_count", 0) + n_bad
                        )
                    greek = greek.masked_fill(bad, 0.0)
                penalty.view(-1)[rows].add_(weight[rows] * greek)
                if name in cross:
                    cross[name][rows] = greek
        for name, greek in cross.items():
            # w dX/dw = w_grid dX/dw_grid: on each path wealth is a multiple of the grid.
            (slope,) = torch.gradient(greek.view(shape), spacing=(w_grid,), dim=1)
            row, corr = _FACTOR_SHOCKS[name]
            mean = 0.0 if corr is None else getattr(params, corr) * vol * h
            scale = d_next * growth * factor_scale[name] * (m1 * dw[row] - mean)
            penalty.add_(scale[:, None, None] * w_grid[None, :, None] * slope)
        discount = d_next
    return penalty[:, 1:2] if single else penalty


@torch.no_grad()
def compute_dual_upper_bound(
    value_model: Any,
    dim: int,
    contract: GMWBContract | None = None,
    params: BlackScholesParams | HestonHWParams | None = None,
    mortality_params: MortalityParams | None = None,
    bounds: DomainBounds | None = None,
    n_outer: int = 64,
    n_inner: int = 64,
    n_w: int = 51,
    n_a: int = 21,
    n_gamma: int = 41,
    substeps_per_year: int = 24,
    seed: int = 4040,
    device: torch.device | str | None = None,
    mortality_age_x0: float | None = None,
    outer_chunk: int = 8,
    val_batch_size: int = 65536,
    method: str = "auto",
    antithetic: bool = True,
    use_mixed_innovations: bool = True,
    use_exact_terminal_hedge: bool = True,
    strict_finite: bool = False,
    lower_bound: float | None = None,
    lower_se: float = 0.0,
    use_residual_interp: bool = False,
) -> dict[str, Any]:
    """Estimate the Brown-Smith-Sun (2010) information-relaxation dual upper bound.

    Together with a primal estimate this gives a sampling-only numerical primal-dual bracket.
    PCHIP interpolation and finite action maximization have no general one-sided guarantee,
    so neither endpoint is a certificate beyond Monte Carlo error (see the module docstring).

    Parameters
    ----------
    value_model : Any
        Approximate pre-anniversary value oracle (``FD2DSolver``, ``BackwardQVIPINN``,
        ``GMWBPINO``, or any custom duck-typed object exposing ``.eval_value`` or callable).
    dim : int
        State dimension: ``2`` (Black-Scholes), ``4`` (Heston + Hull-White), or
        ``5`` (Heston + Hull-White + CIR stochastic mortality).
    contract, params, mortality_params, bounds : optional
        Contract, market, mortality, and domain specifications (defaulting to those on
        ``value_model`` when available, else standard defaults from ``pinnsurance.specs``).
    n_outer : int, default 64
        Number of outer Monte Carlo paths.
    n_inner : int, default 64
        Number of independent inner transitions per outer path and period (antithetic when even).
    n_w, n_a : int, default 51, 21
        Wealth and benefit-base grid sizes for the pathwise backward dynamic program.
    n_gamma : int, default 41
        Number of candidate withdrawal levels (including exact kink points) at anniversaries.
    substeps_per_year : int, default 24
        SDE substeps per year shared between outer and inner path simulators.
    seed : int, default 4040
        Base random seed (inner transitions use strictly disjoint derived seeds).
    device : torch.device or str or None
        Target compute device (defaults to ``value_model.device`` or ``get_device()``).
    mortality_age_x0 : float or None
        Optional deterministic Gompertz initial age (for 2D or 4D).
    outer_chunk : int, default 8
        Number of outer paths processed per chunk to bound peak memory.
    val_batch_size : int, default 65536
        Maximum flat batch size per oracle evaluation.
    method : {"auto", "ito", "nested_mc"}
        Auto selects the predictable integral for Greek oracles, otherwise
        nested MC. The integral ignores n_inner (zero is allowed).
    antithetic : bool
        Pair even outer samples of size at least four. SE uses independent pair averages.
        Nested inner stratification is independent of this option.
    use_residual_interp : bool
        Interpolate post-action residuals around a smooth terminal payoff. The
        separate pre-action wealth transport keeps its ordinary interpolation.
    use_mixed_innovations : bool
        Hedge the centered wealth-factor cross terms (ito only; no effect in 2D).
    use_exact_terminal_hedge : bool
        Replace the Greek hedge of the last substep before maturity by the exact centered
        innovation of the terminal payoff (ito only).
        With this and ``use_mixed_innovations`` both False the earlier estimator is recovered.
    strict_finite : bool
        Raise ``ValueError`` on a non-finite Greek or pathwise bound. Otherwise non-finite
        Greeks are zeroed (which keeps the penalty centered), counted and warned about.
    lower_bound, lower_se : float
        Optional primal estimate and its standard error, used only for the gap entries.

    Returns
    -------
    dict[str, Any]
        ``method_used``, ``dim``, ``upper_bound``, ``std_err``, ``ci95_high``, ``elapsed_sec``,
        ``pathwise_bounds`` (float64 NumPy array of shape ``(n_outer,)``), the settings
        ``n_outer``, ``n_inner``, ``n_w``, ``n_a``, ``n_gamma``, ``substeps_per_year``,
        ``use_mixed_innovations``, ``use_exact_terminal_hedge`` (the last two False if the
        method did not use them), ``nonfinite_greek_count``, and the gaps

        - ``mean_gap_bps``: mean upper minus mean lower estimate,
        - ``ci95_gap_bps``: width between the outer 95% limits,
        - ``gap_bps``: here always equal to ``ci95_gap_bps``.

        The gaps are ``None`` without ``lower_bound``, since a dual value alone has no gap.
    """
    t0 = time.perf_counter()

    if n_outer < 1:
        raise ValueError(f"n_outer must be >= 1, got {n_outer}.")
    has_greeks = callable(getattr(value_model, "eval_value_and_greeks", None))
    if method == "auto":
        method = "ito" if has_greeks else "nested_mc"
    if method not in ("ito", "nested_mc"):
        raise ValueError("method must be auto, ito or nested_mc")
    if method == "ito" and not has_greeks:
        raise ValueError("ito requires eval_value_and_greeks")
    if n_inner < 0 or (method == "nested_mc" and n_inner == 0):
        raise ValueError(f"Invalid n_inner={n_inner} for {method}")
    # A single pair cannot furnish an independent-sample SE.
    paired = antithetic and n_outer >= 4 and n_outer % 2 == 0
    if n_w < 2:
        raise ValueError(f"n_w must be >= 2, got {n_w}.")
    if n_a < 2:
        raise ValueError(f"n_a must be >= 2, got {n_a}.")
    if n_gamma < 4:
        raise ValueError(f"n_gamma must be >= 4, got {n_gamma}.")
    if outer_chunk < 1:
        raise ValueError(f"outer_chunk must be >= 1, got {outer_chunk}.")
    if val_batch_size < 1:
        raise ValueError(f"val_batch_size must be >= 1, got {val_batch_size}.")

    use_mixed_innovations = bool(use_mixed_innovations) and method == "ito"
    use_exact_terminal_hedge = bool(use_exact_terminal_hedge) and method == "ito"
    diagnostics = {"nonfinite_greek_count": 0}

    dev = _resolve_device(device, value_model=value_model)
    dtype = torch.float64

    c, p, mp, b, age_x0 = _resolve_specs(
        value_model,
        dim=dim,
        contract=contract,
        params=params,
        mortality_params=mortality_params,
        bounds=bounds,
        mortality_age_x0=mortality_age_x0,
    )

    m_periods = c.n_periods
    dt = c.dt
    g_step = c.g_step
    kappa = c.surrender_penalty
    n_sub = max(1, int(round(substeps_per_year * dt)))

    # 1) Simulate outer market trajectories in float64
    outer = simulate_paths(
        dim=dim,
        n_paths=n_outer,
        contract=c,
        params=p,
        mortality_params=mp,
        substeps_per_year=substeps_per_year,
        antithetic=paired,
        return_full_paths=method == "ito",
        seed=seed,
        device=dev,
        dtype=dtype,
        mortality_age_x0=age_x0,
    )
    increments = None
    if method == "ito":
        increments = _outer_increments(
            dim, p, n_sub, n_outer, m_periods, seed, paired, dev, outer["dt_sub"]
        )
    w_ratio_all: torch.Tensor = outer["w_ratio"]  # (M, n_outer)
    d_all: torch.Tensor = outer["discount_survival"]  # (M, n_outer)
    u_death_all: torch.Tensor = outer["unit_death_pv"]  # (M, n_outer)
    v_end_all: torch.Tensor | None = outer["v_end"]
    r_end_all: torch.Tensor | None = outer["r_end"]
    mu_end_all: torch.Tensor | None = outer["mu_end"]

    # 2) Build spatial grids and precompute impulse-control tables
    w_grid_max = max(5.0, float(b.w_max))
    w_grid = _make_dual_w_grid(
        w_min=float(b.w_min),
        w_max=w_grid_max,
        n_w=n_w,
        a_max=float(b.a_max),
        device=dev,
        dtype=dtype,
    )
    a_grid = torch.linspace(float(b.a_min), float(b.a_max), n_a, dtype=dtype, device=dev)
    slopes = asymptotic_slopes(c)  # 1-indexed: slopes[k] is asymptotic slope at t_k^-
    impulse_tables = _precompute_impulse_operator_tables(
        w_grid, a_grid, c, n_gamma=n_gamma, use_residual_interp=use_residual_interp
    )

    w0_t = torch.tensor([float(c.w0)], dtype=dtype, device=dev)
    a0_t = torch.tensor([float(c.a0_norm)], dtype=dtype, device=dev)

    pino_film_cache: dict[int, Any] = {}
    pathwise_bounds = np.empty(n_outer, dtype=np.float64)

    # 3) Backward information-relaxation DP over chunks of outer paths
    for c0 in range(0, n_outer, outer_chunk):
        c1 = min(c0 + outer_chunk, n_outer)
        b_out = c1 - c0

        # Terminal condition at t_M^-: exact terminal payoff on (w_grid, a_grid)
        u_next = terminal_payoff(w_grid[:, None], a_grid[None, :], g_step, kappa).unsqueeze(0).expand(
            b_out, n_w, n_a
        ).clone()

        for k in range(m_periods, 0, -1):
            r_out = w_ratio_all[k - 1, c0:c1]
            d_out = d_all[k - 1, c0:c1]
            u_death_out = u_death_all[k - 1, c0:c1]

            # Exogenous factors at t_{k-1} (start of period k) and t_k (end of period k)
            if dim >= 4:
                assert isinstance(p, HestonHWParams)
                assert v_end_all is not None and r_end_all is not None
                if k == 1:
                    v_prev: torch.Tensor | None = torch.full((b_out,), float(p.v0), dtype=dtype, device=dev)
                    r_prev: torch.Tensor | None = torch.full((b_out,), float(p.r0), dtype=dtype, device=dev)
                else:
                    v_prev = v_end_all[k - 2, c0:c1]
                    r_prev = r_end_all[k - 2, c0:c1]
                v_out: torch.Tensor | None = v_end_all[k - 1, c0:c1]
                r_rate_out: torch.Tensor | None = r_end_all[k - 1, c0:c1]
            else:
                v_prev = r_prev = v_out = r_rate_out = None

            if dim == 5:
                assert mp is not None and mu_end_all is not None
                if k == 1:
                    mu_prev: torch.Tensor | None = torch.full(
                        (b_out,), float(mp.mu0), dtype=dtype, device=dev
                    )
                else:
                    mu_prev = mu_end_all[k - 2, c0:c1]
                mu_out: torch.Tensor | None = mu_end_all[k - 1, c0:c1]
            else:
                mu_prev = mu_out = None

            wg, ag = (w0_t, a0_t) if k == 1 else (w_grid, a_grid)
            if increments is not None:
                p_k = _ito_penalty(
                    value_model, c, p, mp, age_x0, outer, increments, k,
                    slice(c0, c1), wg, ag, val_batch_size,
                    use_mixed_innovations=use_mixed_innovations,
                    use_exact_terminal_hedge=use_exact_terminal_hedge,
                    strict_finite=strict_finite, diagnostics=diagnostics,
                )
            else:
                inner_seed = int(seed) + 1_000_003 * k + 100_003 * (c0 + 1) + 7919
                inner_gen = torch.Generator(device=dev).manual_seed(inner_seed)
                p_k, _, _ = _compute_step_penalty(
                    value_model=value_model, dim=dim, k=k, contract=c, params=p,
                    mortality_params=mp, w_grid=wg, a_grid=ag, r_out=r_out,
                    d_out=d_out, u_death_out=u_death_out,
                    z_prev=(v_prev, r_prev, mu_prev), z_out=(v_out, r_rate_out, mu_out),
                    n_inner=n_inner, n_substeps=n_sub, generator=inner_gen, device=dev,
                    mortality_age_x0=age_x0, val_batch_size=val_batch_size,
                    pino_film_cache=pino_film_cache,
                )

            if k == 1:
                p1_vec = p_k[:, 0, 0]
                w1_out = float(c.w0) * r_out
                if m_periods == 1:
                    u1_interp = terminal_payoff(w1_out, float(c.a0_norm), g_step, kappa)
                else:
                    u1_interp = _interp_2d_pchip_point(
                        w_grid=w_grid,
                        a_grid=a_grid,
                        values=u_next,
                        w_query=w1_out,
                        a_scalar=float(c.a0_norm),
                        slope_hi=float(slopes[1]),
                    )
                u0_chunk = float(c.w0) * u_death_out + d_out * u1_interp - p1_vec
                pathwise_bounds[c0:c1] = u0_chunk.detach().cpu().numpy()
                continue

            w_prime = r_out[:, None] * w_grid[None, :]  # (B_out, n_w)
            if k == m_periods:
                # Exact terminal payoff at t_M^- eliminates kink grid-interpolation error
                u_next_interp = terminal_payoff(
                    w_prime[:, :, None], a_grid[None, None, :], g_step, kappa
                )
            else:
                u_next_interp = _interp_1d_w_pchip(
                    w_grid=w_grid,
                    values=u_next,
                    w_query=w_prime,
                    slope_hi=float(slopes[k]),
                )

            u_plus = (
                w_grid[None, :, None] * u_death_out[:, None, None]
                + d_out[:, None, None] * u_next_interp
                - p_k
            )

            # Apply exact vectorized anniversary impulse control M at t_{k-1}
            u_next = _apply_grid_impulse_control(w_grid, u_plus, impulse_tables, n_gamma=n_gamma)

    n_bad = diagnostics["nonfinite_greek_count"]
    if n_bad:
        warnings.warn(
            f"{n_bad} non-finite Greeks were replaced by zero in the dual penalty",
            RuntimeWarning, stacklevel=2,
        )
    if strict_finite and not np.isfinite(pathwise_bounds).all():
        raise ValueError("non-finite pathwise dual bounds")

    upper_bound = float(np.mean(pathwise_bounds))
    samples = pathwise_bounds.reshape(2, -1).mean(axis=0) if paired else pathwise_bounds
    std_err = float(samples.std(ddof=1) / math.sqrt(samples.size)) if samples.size > 1 else 0.0
    ci95_high = float(upper_bound + 1.96 * std_err)
    elapsed_sec = float(time.perf_counter() - t0)
    if lower_bound is None:
        gaps = dict.fromkeys(("mean_gap_bps", "ci95_gap_bps", "gap_bps"))
    else:
        gaps = _gap_entries(float(lower_bound), float(lower_se), upper_bound, std_err)

    return {
        "method_used": method,
        "dim": int(dim),
        "upper_bound": upper_bound,
        "std_err": std_err,
        "ci95_high": ci95_high,
        "n_outer": int(n_outer),
        "n_inner": int(n_inner),
        "n_w": int(n_w),
        "n_a": int(n_a),
        "n_gamma": int(n_gamma),
        "substeps_per_year": int(substeps_per_year),
        "use_mixed_innovations": use_mixed_innovations,
        "use_exact_terminal_hedge": use_exact_terminal_hedge,
        "nonfinite_greek_count": n_bad,
        "use_residual_interp": use_residual_interp,
        **gaps,
        "elapsed_sec": elapsed_sec,
        "pathwise_bounds": pathwise_bounds,
    }


def _gap_entries(lb: float, lb_se: float, ub: float, ub_se: float) -> dict[str, float]:
    """Mean gap and signed 95% width in bps; a negative width means that the limits cross."""
    mean = 1e4 * (ub - lb)
    ci95 = 1e4 * ((ub + 1.96 * ub_se) - (lb - 1.96 * lb_se))
    return {"mean_gap_bps": mean, "ci95_gap_bps": ci95, "gap_bps": ci95}


def summarize_primal_dual_gap(
    lower_bound: float,
    lower_se: float,
    upper_bound: float,
    upper_se: float,
    point_estimate: float | None = None,
) -> dict[str, Any]:
    """Summarize a sampling-only numerical primal-dual bracket and check a point estimate.

    The interval covers Monte Carlo error only, not time stepping, interpolation or the
    finite action grid (see the module docstring).

    Parameters
    ----------
    lower_bound, lower_se : float
        Primal OOS lower bound and its standard error (normalized by ``A_0``).
    upper_bound, upper_se : float
        Dual information-relaxation upper bound and its standard error.
    point_estimate : float or None, optional
        Optional model point estimate (e.g., PINN or FD price) to check against the
        95% sampling interval ``[lower - 1.96*lower_se, upper + 1.96*upper_se]``.

    Returns
    -------
    dict[str, Any]
        Summary metrics including combined SE in bps, midpoint, 95% sampling interval and
        point-estimate containment flag. ``mean_gap_bps`` (also ``duality_gap_bps``) is the
        difference of the means; ``ci95_gap_bps`` (also ``gap_bps``) the 95% interval width.
    """
    lb = float(lower_bound)
    lse = float(lower_se)
    ub = float(upper_bound)
    use = float(upper_se)
    ci_lo = float(lb - 1.96 * lse)
    ci_hi = float(ub + 1.96 * use)
    pe = None if point_estimate is None else float(point_estimate)
    in_interval = None if pe is None else bool(ci_lo <= pe <= ci_hi)

    return {
        "lower_bound": lb,
        "lower_se": lse,
        "upper_bound": ub,
        "upper_se": use,
        "duality_gap_bps": float(1e4 * (ub - lb)),
        **_gap_entries(lb, lse, ub, use),
        "gap_se_bps": float(1e4 * math.hypot(lse, use)),
        "midpoint": float(0.5 * (lb + ub)),
        "point_estimate": pe,
        "point_in_interval": in_interval,
        "ci95_interval": [ci_lo, ci_hi],
    }


__all__ = [
    "compute_dual_upper_bound",
    "summarize_primal_dual_gap",
]

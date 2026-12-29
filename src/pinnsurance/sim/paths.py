"""GPU-accelerated PyTorch SDE path simulator for 2D BS, 4D Heston+HW, and 5D + CIR mortality.

All contract parameters, market parameter dataclasses, and deterministic Gompertz
mortality definitions are imported from ``pinnsurance.specs`` so that MC baselines,
PDE/FD references, PINN/PINO solvers, and dynamic hedging share identical dynamics.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    get_device,
    gompertz_mortality,
)


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return get_device()
    return torch.device(device)


def _make_generator(
    device: torch.device,
    seed: int | None,
    generator: torch.Generator | None = None,
) -> torch.Generator | None:
    if generator is not None:
        return generator
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def _n_drivers(dim: int) -> int:
    if dim == 2:
        return 1
    if dim == 4:
        return 3
    if dim == 5:
        return 4
    raise ValueError(f"Unsupported dim={dim}; expected one of (2, 4, 5).")


def _resolve_mortality_age(
    dim: int,
    params: BlackScholesParams | HestonHWParams,
    mortality_age_x0: float | None,
) -> float | None:
    if mortality_age_x0 is not None:
        return float(mortality_age_x0)
    if dim == 4 and isinstance(params, HestonHWParams) and params.mortality_age_x0 is not None:
        return float(params.mortality_age_x0)
    return None


def _draw_standard_normals(
    n_substeps: int,
    n_drivers: int,
    n_paths: int,
    antithetic: bool,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Draw standard normal shocks of shape (n_substeps, n_drivers, n_paths).

    Draws each Brownian driver sequentially so driver 0 (equity W_S) is identical across
    dim=2/4/5 and drivers 0..2 (W_S, W_v, W_r) are identical across dim=4/5 for the same
    seed (automatic cross-dimension CRN).
    """
    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError(f"antithetic=True requires even n_paths, got {n_paths}.")
        half = n_paths // 2
        drivers = [
            torch.randn((n_substeps, half), device=device, dtype=dtype, generator=generator)
            for _ in range(n_drivers)
        ]
        z_half = torch.stack(drivers, dim=1)
        return torch.cat([z_half, -z_half], dim=-1)
    drivers = [
        torch.randn((n_substeps, n_paths), device=device, dtype=dtype, generator=generator)
        for _ in range(n_drivers)
    ]
    return torch.stack(drivers, dim=1)


def evolve_wealth_from_index(
    w_prev: torch.Tensor,
    s_prev: torch.Tensor,
    s_next: torch.Tensor,
    alpha: float,
    dt: float,
) -> torch.Tensor:
    """Evolve wealth between withdrawals from gross equity index ``s_index`` and fee ``alpha``."""
    return w_prev * (s_next / s_prev) * math.exp(-alpha * dt)


@torch.no_grad()
def simulate_one_period(
    dim: int,
    w: torch.Tensor,
    a: torch.Tensor,
    t_start: float,
    dt: float,
    params: BlackScholesParams | HestonHWParams,
    mortality_params: MortalityParams | None = None,
    v: torch.Tensor | None = None,
    r: torch.Tensor | None = None,
    mu: torch.Tensor | None = None,
    n_substeps: int = 24,
    antithetic: bool = False,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    mortality_age_x0: float | None = None,
    alpha: float = 0.015,
    double_antithetic: bool = False,
    shocks: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Simulate a single inter-anniversary period ``[t_start, t_start + dt]`` with no withdrawals.

    Discretization:
        - Exact log-Euler for wealth ``w`` using adapted left-point ``r`` and ``v^+``
          (exact discounted wealth martingale at every substep).
        - Exact Ornstein-Uhlenbeck transition for Hull-White short rate ``r``.
        - Lord et al. full-truncation Euler for CIR variance ``v`` and mortality ``mu``,
          returning non-negative ``v = clamp(v_raw, min=0)`` and ``mu = clamp(mu_raw, min=0)``.
        - Mortality death benefit PV accumulated via exact substep survival weights
          ``(1 - exp(-lambda * h)) * 0.5 * (w_j + exp(-r_j * h) * w_{j+1})`` so that
          ``E[death_pv + D_k * w_end] = w_start`` holds identically when ``alpha = 0``.

    Antithetic modes:
        - ``double_antithetic=True``: duplicates inputs of shape ``(N,)`` to ``(2*N,)`` and
          simulates ``[Z, -Z]`` antithetic branches; caller can pair ``[:N]`` with ``[N:]``.
        - ``antithetic=True`` (and ``double_antithetic=False``): requires even ``N`` and
          pairs ``[Z, -Z]`` across ``[:N//2]`` and ``[N//2:]`` preserving shape ``(N,)``.
        - ``shocks`` (optional): pre-generated standard normal tensor of shape
          ``(n_substeps, n_drivers, P)`` where ``P == N`` or ``N % P == 0`` (enabling
          zero-copy Common Random Numbers across outer scenarios).

    Returns:
        Dictionary with keys ``w``, ``a``, ``v``, ``r``, ``mu``, ``discount_survival``,
        ``death_pv``, ``int_r``, and ``s_ratio``.
    """
    n_drv = _n_drivers(dim)
    if n_substeps < 1:
        raise ValueError(f"n_substeps must be >= 1, got {n_substeps}.")

    dev = _resolve_device(device if device is not None else (w.device if isinstance(w, torch.Tensor) else None))
    w_cur = torch.as_tensor(w, dtype=dtype, device=dev).reshape(-1).clone()
    a_cur = torch.as_tensor(a, dtype=dtype, device=dev).reshape(-1).clone()
    if w_cur.shape != a_cur.shape:
        w_cur, a_cur = torch.broadcast_tensors(w_cur, a_cur)
        w_cur = w_cur.clone()
        a_cur = a_cur.clone()

    if dim == 2:
        if not isinstance(params, BlackScholesParams):
            raise TypeError(f"dim=2 requires BlackScholesParams, got {type(params).__name__}.")
        v_raw = None
        r_cur = None
        mu_raw = None
    else:
        if not isinstance(params, HestonHWParams):
            raise TypeError(f"dim={dim} requires HestonHWParams, got {type(params).__name__}.")
        if v is None:
            v_raw = torch.full_like(w_cur, float(params.v0))
        else:
            v_raw = torch.as_tensor(v, dtype=dtype, device=dev).reshape(-1).clone()
        if r is None:
            r_cur = torch.full_like(w_cur, float(params.r0))
        else:
            r_cur = torch.as_tensor(r, dtype=dtype, device=dev).reshape(-1).clone()
        if dim == 5:
            if mortality_params is None:
                mortality_params = MortalityParams()
            if mu is None:
                mu_raw = torch.full_like(w_cur, float(mortality_params.mu0))
            else:
                mu_raw = torch.as_tensor(mu, dtype=dtype, device=dev).reshape(-1).clone()
        else:
            mu_raw = None

    if double_antithetic:
        w_cur = torch.cat([w_cur, w_cur], dim=0)
        a_cur = torch.cat([a_cur, a_cur], dim=0)
        if v_raw is not None:
            v_raw = torch.cat([v_raw, v_raw], dim=0)
        if r_cur is not None:
            r_cur = torch.cat([r_cur, r_cur], dim=0)
        if mu_raw is not None:
            mu_raw = torch.cat([mu_raw, mu_raw], dim=0)
        use_antithetic = True
    else:
        use_antithetic = antithetic

    n_batch = w_cur.shape[0]
    gen = _make_generator(dev, seed, generator)

    if shocks is not None:
        if shocks.ndim != 3 or shocks.shape[0] != n_substeps or shocks.shape[1] != n_drv:
            raise ValueError(
                f"shocks must have shape ({n_substeps}, {n_drv}, P), got {tuple(shocks.shape)}."
            )
        p_shocks = shocks.shape[2]
        if n_batch % p_shocks != 0:
            raise ValueError(
                f"Batch size {n_batch} must be a multiple of shocks path dimension {p_shocks}."
            )
        z_all = shocks.to(device=dev, dtype=dtype)
        tile_factor = n_batch // p_shocks
    else:
        z_all = _draw_standard_normals(
            n_substeps=n_substeps,
            n_drivers=n_drv,
            n_paths=n_batch,
            antithetic=use_antithetic,
            device=dev,
            dtype=dtype,
            generator=gen,
        )
        tile_factor = 1

    h = float(dt) / float(n_substeps)
    sqrt_h = math.sqrt(h)
    alpha_f = float(alpha)

    d_cum = torch.ones(n_batch, dtype=dtype, device=dev)
    death_pv = torch.zeros(n_batch, dtype=dtype, device=dev)
    int_r = torch.zeros(n_batch, dtype=dtype, device=dev)
    s_ratio = torch.ones(n_batch, dtype=dtype, device=dev)

    det_age = _resolve_mortality_age(dim, params, mortality_age_x0)

    if dim == 2:
        assert isinstance(params, BlackScholesParams)
        r_const = float(params.r)
        sigma = float(params.sigma)
        drift_s = (r_const - 0.5 * sigma * sigma) * h
        vol_s = sigma * sqrt_h
        fee_factor = math.exp(-alpha_f * h)
        d_sub_r = math.exp(-r_const * h)
        r_h = r_const * h
        const_lam = float(params.mortality_rate)

        for step in range(n_substeps):
            z_step = z_all[step, 0]
            if tile_factor > 1:
                z_step = z_step.repeat(tile_factor)

            s_mult = torch.exp(drift_s + vol_s * z_step)
            w_next = w_cur * (s_mult * fee_factor)
            s_ratio = s_ratio * s_mult

            if det_age is not None:
                t_mid = float(t_start) + (step + 0.5) * h
                lam_val = float(gompertz_mortality(t_mid, det_age))
            else:
                lam_val = const_lam

            if lam_val > 0.0:
                d_sub_lam = math.exp(-lam_val * h)
                p_death = -math.expm1(-lam_val * h)
                death_pv = death_pv + d_cum * (p_death * 0.5) * (w_cur + d_sub_r * w_next)
                d_cum = d_cum * (d_sub_r * d_sub_lam)
            else:
                d_cum = d_cum * d_sub_r

            int_r = int_r + r_h
            w_cur = w_next

        return {
            "w": w_cur,
            "a": a_cur,
            "v": None,
            "r": None,
            "mu": None,
            "discount_survival": d_cum,
            "death_pv": death_pv,
            "int_r": int_r,
            "s_ratio": s_ratio,
        }

    # 4D Heston + Hull-White (and 5D + CIR mortality)
    assert isinstance(params, HestonHWParams)
    assert v_raw is not None and r_cur is not None

    corr_np = params.correlation_matrix()
    chol = torch.linalg.cholesky(torch.as_tensor(corr_np, dtype=torch.float64, device=dev)).to(dtype=dtype)
    l10 = float(chol[1, 0].item())
    l11 = float(chol[1, 1].item())
    l20 = float(chol[2, 0].item())
    l21 = float(chol[2, 1].item())
    l22 = float(chol[2, 2].item())

    kappa_v = float(params.kappa_v)
    theta_v = float(params.theta_v)
    xi = float(params.xi)

    kappa_r = float(params.kappa_r)
    theta_r = float(params.theta_r)
    sigma_r = float(params.sigma_r)
    if kappa_r > 1e-12:
        ou_decay = math.exp(-kappa_r * h)
        ou_mean_weight = theta_r * (1.0 - ou_decay)
        ou_std = sigma_r * math.sqrt(-math.expm1(-2.0 * kappa_r * h) / (2.0 * kappa_r))
    else:
        ou_decay = 1.0
        ou_mean_weight = 0.0
        ou_std = sigma_r * sqrt_h

    fee_factor = math.exp(-alpha_f * h)

    if dim == 5:
        assert mortality_params is not None and mu_raw is not None
        kappa_mu = float(mortality_params.kappa_mu)
        sigma_mu = float(mortality_params.sigma_mu)
    else:
        kappa_mu = 0.0
        sigma_mu = 0.0

    for step in range(n_substeps):
        z_step = z_all[step]  # (n_drv, P)
        if tile_factor > 1:
            z_step = z_step.repeat(1, tile_factor)

        z0 = z_step[0]
        z1 = z_step[1]
        z2 = z_step[2]

        dw_s = z0
        dw_v = l10 * z0 + l11 * z1
        dw_r = l20 * z0 + l21 * z1 + l22 * z2

        v_pos = torch.clamp(v_raw, min=0.0)
        sqrt_v = torch.sqrt(v_pos)

        # Adapted left-point r_cur for exact discounted wealth martingale
        r_step = r_cur
        s_mult = torch.exp((r_step - 0.5 * v_pos) * h + sqrt_v * (sqrt_h * dw_s))
        w_next = w_cur * (s_mult * fee_factor)
        s_ratio = s_ratio * s_mult

        d_sub_r = torch.exp(-r_step * h)
        int_r = int_r + r_step * h

        # Mortality & discounting
        if dim == 5:
            assert mortality_params is not None and mu_raw is not None
            mu_pos = torch.clamp(mu_raw, min=0.0)
            p_death = -torch.expm1(-mu_pos * h)
            d_sub_lam = torch.exp(-mu_pos * h)
            death_pv = death_pv + d_cum * (p_death * 0.5) * (w_cur + d_sub_r * w_next)
            d_cum = d_cum * (d_sub_r * d_sub_lam)

            t_cur = float(t_start) + step * h
            theta_mu_t = float(mortality_params.theta_mu(t_cur))
            mu_raw = mu_raw + kappa_mu * (theta_mu_t - mu_pos) * h + sigma_mu * torch.sqrt(mu_pos) * (sqrt_h * z_step[3])
        elif det_age is not None:
            t_mid = float(t_start) + (step + 0.5) * h
            lam_val = float(gompertz_mortality(t_mid, det_age))
            d_sub_lam = math.exp(-lam_val * h)
            p_death = -math.expm1(-lam_val * h)
            death_pv = death_pv + d_cum * (p_death * 0.5) * (w_cur + d_sub_r * w_next)
            d_cum = d_cum * (d_sub_r * d_sub_lam)
        else:
            d_cum = d_cum * d_sub_r

        # Variance full-truncation Euler
        v_raw = v_raw + kappa_v * (theta_v - v_pos) * h + xi * sqrt_v * (sqrt_h * dw_v)
        # Exact OU update for short rate
        r_cur = r_cur * ou_decay + ou_mean_weight + ou_std * dw_r
        w_cur = w_next

    v_out = torch.clamp(v_raw, min=0.0)
    mu_out = torch.clamp(mu_raw, min=0.0) if mu_raw is not None else None

    return {
        "w": w_cur,
        "a": a_cur,
        "v": v_out,
        "r": r_cur,
        "mu": mu_out,
        "discount_survival": d_cum,
        "death_pv": death_pv,
        "int_r": int_r,
        "s_ratio": s_ratio,
    }


@torch.no_grad()
def simulate_paths(
    dim: int,
    n_paths: int,
    contract: GMWBContract,
    params: BlackScholesParams | HestonHWParams,
    mortality_params: MortalityParams | None = None,
    v0: float | None = None,
    r0: float | None = None,
    mu0: float | None = None,
    substeps_per_year: int = 24,
    antithetic: bool = True,
    seed: int = 2026,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    mortality_age_x0: float | None = None,
    return_full_paths: bool = False,
) -> dict[str, Any]:
    """Simulate full-horizon GMWB market trajectories across all ``M = contract.n_periods`` periods.

    Returns per-period tensors of shape ``(M, n_paths)`` (suitable for fast vectorized OOS
    evaluation) and, when ``return_full_paths=True``, full fine-grid trajectories including
    ``s_index`` (gross equity index starting at 1.0 with ``alpha = 0``) for dynamic hedging.
    """
    n_drv = _n_drivers(dim)
    if antithetic and n_paths % 2 != 0:
        raise ValueError(f"antithetic=True requires even n_paths, got {n_paths}.")

    dev = _resolve_device(device)

    n_periods = contract.n_periods
    dt_period = contract.dt
    n_sub = max(1, int(round(substeps_per_year * dt_period)))
    h = dt_period / float(n_sub)
    sqrt_h = math.sqrt(h)
    alpha_f = float(contract.fee_rate)
    fee_factor = math.exp(-alpha_f * h)

    w_cur = torch.full((n_paths,), float(contract.w0), dtype=dtype, device=dev)
    s_cur = torch.ones((n_paths,), dtype=dtype, device=dev)
    a_const = torch.full((n_paths,), float(contract.a0_norm), dtype=dtype, device=dev)

    if dim == 2:
        if not isinstance(params, BlackScholesParams):
            raise TypeError(f"dim=2 requires BlackScholesParams, got {type(params).__name__}.")
        v_raw = None
        r_cur = None
        mu_raw = None
    else:
        if not isinstance(params, HestonHWParams):
            raise TypeError(f"dim={dim} requires HestonHWParams, got {type(params).__name__}.")
        v_init = float(params.v0 if v0 is None else v0)
        r_init = float(params.r0 if r0 is None else r0)
        v_raw = torch.full((n_paths,), v_init, dtype=dtype, device=dev)
        r_cur = torch.full((n_paths,), r_init, dtype=dtype, device=dev)
        if dim == 5:
            if mortality_params is None:
                mortality_params = MortalityParams()
            mu_init = float(mortality_params.mu0 if mu0 is None else mu0)
            mu_raw = torch.full((n_paths,), mu_init, dtype=dtype, device=dev)
        else:
            mu_raw = None

    det_age = _resolve_mortality_age(dim, params, mortality_age_x0)

    w_end = torch.empty((n_periods, n_paths), dtype=dtype, device=dev)
    w_ratio = torch.empty((n_periods, n_paths), dtype=dtype, device=dev)
    discount_survival = torch.empty((n_periods, n_paths), dtype=dtype, device=dev)
    cum_discount_survival = torch.empty((n_periods, n_paths), dtype=dtype, device=dev)
    death_pv = torch.empty((n_periods, n_paths), dtype=dtype, device=dev)
    unit_death_pv = torch.empty((n_periods, n_paths), dtype=dtype, device=dev)
    int_r = torch.empty((n_periods, n_paths), dtype=dtype, device=dev)

    v_end = torch.empty((n_periods, n_paths), dtype=dtype, device=dev) if dim >= 4 else None
    r_end = torch.empty((n_periods, n_paths), dtype=dtype, device=dev) if dim >= 4 else None
    mu_end = torch.empty((n_periods, n_paths), dtype=dtype, device=dev) if dim == 5 else None

    if return_full_paths:
        total_steps = n_periods * n_sub
        times = torch.linspace(0.0, float(contract.maturity), total_steps + 1, dtype=dtype, device=dev)
        w_full = torch.empty((total_steps + 1, n_paths), dtype=dtype, device=dev)
        s_full = torch.empty((total_steps + 1, n_paths), dtype=dtype, device=dev)
        w_full[0] = w_cur
        s_full[0] = s_cur
        v_full = torch.empty((total_steps + 1, n_paths), dtype=dtype, device=dev) if dim >= 4 else None
        r_full = torch.empty((total_steps + 1, n_paths), dtype=dtype, device=dev) if dim >= 4 else None
        mu_full = torch.empty((total_steps + 1, n_paths), dtype=dtype, device=dev) if dim == 5 else None
        if v_full is not None and v_raw is not None:
            v_full[0] = torch.clamp(v_raw, min=0.0)
        if r_full is not None and r_cur is not None:
            r_full[0] = r_cur
        if mu_full is not None and mu_raw is not None:
            mu_full[0] = torch.clamp(mu_raw, min=0.0)
    else:
        times = None
        w_full = None
        s_full = None
        v_full = None
        r_full = None
        mu_full = None

    cum_d_running = torch.ones((n_paths,), dtype=dtype, device=dev)

    if dim >= 4:
        assert isinstance(params, HestonHWParams)
        corr_np = params.correlation_matrix()
        chol = torch.linalg.cholesky(torch.as_tensor(corr_np, dtype=torch.float64, device=dev)).to(dtype=dtype)
        l10 = float(chol[1, 0].item())
        l11 = float(chol[1, 1].item())
        l20 = float(chol[2, 0].item())
        l21 = float(chol[2, 1].item())
        l22 = float(chol[2, 2].item())
        kappa_v = float(params.kappa_v)
        theta_v = float(params.theta_v)
        xi = float(params.xi)
        kappa_r = float(params.kappa_r)
        theta_r = float(params.theta_r)
        sigma_r = float(params.sigma_r)
        if kappa_r > 1e-12:
            ou_decay = math.exp(-kappa_r * h)
            ou_mean_weight = theta_r * (1.0 - ou_decay)
            ou_std = sigma_r * math.sqrt(-math.expm1(-2.0 * kappa_r * h) / (2.0 * kappa_r))
        else:
            ou_decay = 1.0
            ou_mean_weight = 0.0
            ou_std = sigma_r * sqrt_h
        kappa_mu = float(mortality_params.kappa_mu) if (dim == 5 and mortality_params is not None) else 0.0
        sigma_mu = float(mortality_params.sigma_mu) if (dim == 5 and mortality_params is not None) else 0.0

    for period_idx in range(n_periods):
        t_start = period_idx * dt_period
        gen_p = _make_generator(dev, int(seed) + 10_007 * period_idx)
        if not return_full_paths:
            # Delegate to simulate_one_period on unit wealth so linear scaling yields both
            # hold-only wealth and unit_death_pv without duplicating SDE code.
            w_start_period = w_cur
            unit_w = torch.ones((n_paths,), dtype=dtype, device=dev)
            step_res = simulate_one_period(
                dim=dim,
                w=unit_w,
                a=a_const,
                t_start=t_start,
                dt=dt_period,
                params=params,
                mortality_params=mortality_params,
                v=v_raw,
                r=r_cur,
                mu=mu_raw,
                n_substeps=n_sub,
                antithetic=antithetic,
                generator=gen_p,
                device=dev,
                dtype=dtype,
                mortality_age_x0=mortality_age_x0,
                alpha=alpha_f,
            )
            w_mult = step_res["w"]
            assert w_mult is not None
            w_cur = w_start_period * w_mult
            d_k = step_res["discount_survival"]
            u_dpv = step_res["death_pv"]
            ir_k = step_res["int_r"]
            assert d_k is not None and u_dpv is not None and ir_k is not None

            cum_d_running = cum_d_running * d_k
            w_end[period_idx] = w_cur
            w_ratio[period_idx] = w_mult
            discount_survival[period_idx] = d_k
            cum_discount_survival[period_idx] = cum_d_running
            unit_death_pv[period_idx] = u_dpv
            death_pv[period_idx] = w_start_period * u_dpv
            int_r[period_idx] = ir_k

            if dim >= 4:
                v_raw = step_res["v"]
                r_cur = step_res["r"]
                assert v_end is not None and r_end is not None and v_raw is not None and r_cur is not None
                v_end[period_idx] = v_raw
                r_end[period_idx] = r_cur
            if dim == 5:
                mu_raw = step_res["mu"]
                assert mu_end is not None and mu_raw is not None
                mu_end[period_idx] = mu_raw
            continue

        # Full fine-grid recording branch
        z_all = _draw_standard_normals(
            n_substeps=n_sub,
            n_drivers=n_drv,
            n_paths=n_paths,
            antithetic=antithetic,
            device=dev,
            dtype=dtype,
            generator=gen_p,
        )
        w_start_period = w_cur
        w_unit = torch.ones((n_paths,), dtype=dtype, device=dev)
        d_k = torch.ones((n_paths,), dtype=dtype, device=dev)
        u_dpv = torch.zeros((n_paths,), dtype=dtype, device=dev)
        ir_k = torch.zeros((n_paths,), dtype=dtype, device=dev)

        for sub in range(n_sub):
            g_step_idx = period_idx * n_sub + sub + 1
            if dim == 2:
                assert isinstance(params, BlackScholesParams)
                r_const = float(params.r)
                sigma = float(params.sigma)
                s_mult = torch.exp((r_const - 0.5 * sigma * sigma) * h + sigma * sqrt_h * z_all[sub, 0])
                w_unit_next = w_unit * (s_mult * fee_factor)
                w_next = w_cur * (s_mult * fee_factor)
                s_cur = s_cur * s_mult
                d_sub_r = math.exp(-r_const * h)

                if det_age is not None:
                    lam_val = float(gompertz_mortality(t_start + (sub + 0.5) * h, det_age))
                else:
                    lam_val = float(params.mortality_rate)
                if lam_val > 0.0:
                    p_death = -math.expm1(-lam_val * h)
                    d_sub_lam = math.exp(-lam_val * h)
                    u_dpv = u_dpv + d_k * (p_death * 0.5) * (w_unit + d_sub_r * w_unit_next)
                    d_k = d_k * (d_sub_r * d_sub_lam)
                else:
                    d_k = d_k * d_sub_r

                ir_k = ir_k + (r_const * h)
                w_unit = w_unit_next
                w_cur = w_next
            else:
                assert v_raw is not None and r_cur is not None
                z0 = z_all[sub, 0]
                z1 = z_all[sub, 1]
                z2 = z_all[sub, 2]
                dw_s = z0
                dw_v = l10 * z0 + l11 * z1
                dw_r = l20 * z0 + l21 * z1 + l22 * z2

                v_pos = torch.clamp(v_raw, min=0.0)
                sqrt_v = torch.sqrt(v_pos)
                r_step = r_cur

                s_mult = torch.exp((r_step - 0.5 * v_pos) * h + sqrt_v * (sqrt_h * dw_s))
                w_unit_next = w_unit * (s_mult * fee_factor)
                w_next = w_cur * (s_mult * fee_factor)
                s_cur = s_cur * s_mult

                d_sub_r = torch.exp(-r_step * h)
                ir_k = ir_k + r_step * h

                if dim == 5:
                    assert mortality_params is not None and mu_raw is not None
                    mu_pos = torch.clamp(mu_raw, min=0.0)
                    p_death = -torch.expm1(-mu_pos * h)
                    d_sub_lam = torch.exp(-mu_pos * h)
                    u_dpv = u_dpv + d_k * (p_death * 0.5) * (w_unit + d_sub_r * w_unit_next)
                    d_k = d_k * (d_sub_r * d_sub_lam)
                    theta_mu_t = float(mortality_params.theta_mu(t_start + sub * h))
                    mu_raw = mu_raw + kappa_mu * (theta_mu_t - mu_pos) * h + sigma_mu * torch.sqrt(mu_pos) * (sqrt_h * z_all[sub, 3])
                elif det_age is not None:
                    lam_val = float(gompertz_mortality(t_start + (sub + 0.5) * h, det_age))
                    p_death = -math.expm1(-lam_val * h)
                    d_sub_lam = math.exp(-lam_val * h)
                    u_dpv = u_dpv + d_k * (p_death * 0.5) * (w_unit + d_sub_r * w_unit_next)
                    d_k = d_k * (d_sub_r * d_sub_lam)
                else:
                    d_k = d_k * d_sub_r

                v_raw = v_raw + kappa_v * (theta_v - v_pos) * h + xi * sqrt_v * (sqrt_h * dw_v)
                r_cur = r_cur * ou_decay + ou_mean_weight + ou_std * dw_r
                w_unit = w_unit_next
                w_cur = w_next

            assert w_full is not None and s_full is not None
            w_full[g_step_idx] = w_cur
            s_full[g_step_idx] = s_cur
            if v_full is not None and v_raw is not None:
                v_full[g_step_idx] = torch.clamp(v_raw, min=0.0)
            if r_full is not None and r_cur is not None:
                r_full[g_step_idx] = r_cur
            if mu_full is not None and mu_raw is not None:
                mu_full[g_step_idx] = torch.clamp(mu_raw, min=0.0)

        if v_raw is not None:
            v_raw = torch.clamp(v_raw, min=0.0)
        if mu_raw is not None:
            mu_raw = torch.clamp(mu_raw, min=0.0)

        cum_d_running = cum_d_running * d_k
        w_end[period_idx] = w_cur
        w_ratio[period_idx] = w_unit
        discount_survival[period_idx] = d_k
        cum_discount_survival[period_idx] = cum_d_running
        unit_death_pv[period_idx] = u_dpv
        death_pv[period_idx] = w_start_period * u_dpv
        int_r[period_idx] = ir_k
        if v_end is not None and v_raw is not None:
            v_end[period_idx] = v_raw
        if r_end is not None and r_cur is not None:
            r_end[period_idx] = r_cur
        if mu_end is not None and mu_raw is not None:
            mu_end[period_idx] = mu_raw

    result: dict[str, Any] = {
        "w_end": w_end,
        "w_ratio": w_ratio,
        "v_end": v_end,
        "r_end": r_end,
        "mu_end": mu_end,
        "discount_survival": discount_survival,
        "cum_discount_survival": cum_discount_survival,
        "death_pv": death_pv,
        "unit_death_pv": unit_death_pv,
        "int_r": int_r,
    }
    if return_full_paths:
        result.update(
            {
                "times": times,
                "w": w_full,
                "s_index": s_full,
                "v": v_full,
                "r": r_full,
                "mu": mu_full,
                "dt_sub": h,
                "anniversary_step_indices": [(k + 1) * n_sub for k in range(n_periods)],
            }
        )
    return result

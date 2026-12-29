"""Autograd PDE residuals, Greeks and the analytical put control variate.

Within one contract period the local clock is time to the anniversary,
``tau = t_k - t``. All residuals are ``dV/dtau - L V`` and are zero for an exact
solution.

``value_fn`` is called positionally as ``value_fn(tau, w, a[, v, r[, mu]])`` with
``(B, 1)`` columns and must act pointwise (row ``i`` of the output depends on row ``i``
of the inputs only). It may return ``(B, 1)`` or ``(B,)``. The coordinates accepted by
the public functions may be scalars, ``(B,)`` or ``(B, 1)``; everything returned is
``(B, 1)``. The benefit base ``a`` is a frozen parameter between anniversaries and is
never differentiated.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from pinnsurance.specs import (
    BlackScholesParams,
    HestonHWParams,
    MortalityParams,
    gompertz_mortality,
)

ValueFn = Callable[..., Tensor]
Scalar = Tensor | float
Residual = tuple[Tensor, Tensor, dict[str, Tensor]]

_PUT_EPS = 1e-8


# --------------------------------------------------------------------- baseline


def bs_put_baseline(
    tau: Scalar, w: Scalar, K: Scalar, r: Scalar, alpha: Scalar, sigma: Scalar
) -> Tensor:
    """Black-Scholes put ``E[e^{-r tau} max(K - W_tau, 0)]`` with drift ``r - alpha``.

    Arguments are floats or mutually broadcastable tensors; the result has the dtype
    and device of the first floating-point tensor (float64 on the CPU if all are floats).

    Where any of ``tau, w, K, sigma`` is numerically zero, the closed form is evaluated
    at harmless dummy arguments and replaced by its limit, the discounted intrinsic
    value ``max(K e^{-r tau} - w e^{-alpha tau}, 0)``. Neither branch can therefore
    produce NaN or inf, in the value or in any derivative.
    """
    args = (tau, w, K, r, alpha, sigma)
    ref = next((x for x in args if isinstance(x, Tensor) and x.is_floating_point()), None)
    dtype = torch.float64 if ref is None else ref.dtype
    device = None if ref is None else ref.device
    tau, w, K, r, alpha, sigma = (torch.as_tensor(x, dtype=dtype, device=device) for x in args)

    pv_strike = K * torch.exp(-r * tau)
    pv_wealth = w * torch.exp(-alpha * tau)
    intrinsic = torch.relu(pv_strike - pv_wealth)  # relu: zero slope at the origin

    regular = (tau > _PUT_EPS) & (w > _PUT_EPS) & (K > _PUT_EPS) & (sigma > _PUT_EPS)
    tau_s, w_s, K_s, sigma_s = (
        torch.where(regular, x, torch.ones_like(x)) for x in (tau, w, K, sigma)
    )
    total_vol = sigma_s * torch.sqrt(tau_s)
    d1 = (torch.log(w_s) - torch.log(K_s) + (r - alpha) * tau_s) / total_vol + 0.5 * total_vol
    d2 = d1 - total_vol
    root2 = math.sqrt(2.0)
    put = pv_strike * 0.5 * torch.erfc(d2 / root2) - pv_wealth * 0.5 * torch.erfc(d1 / root2)
    return torch.where(regular, put, intrinsic)


# -------------------------------------------------------------------- utilities


def _as_columns(coords: Sequence[Scalar | None]) -> list[Tensor]:
    """Detached ``(B, 1)`` copies of the coordinates (independent autograd leaves)."""
    ref = next((x for x in coords if isinstance(x, Tensor) and x.is_floating_point()), None)
    if ref is None:
        raise TypeError("at least one coordinate must be a floating-point tensor")
    if any(x is None for x in coords):
        raise ValueError("a state coordinate (v, r or mu) is missing for this dimension")
    flat = [torch.as_tensor(x, dtype=ref.dtype, device=ref.device).detach() for x in coords]
    n = max(x.numel() for x in flat)
    return [x.reshape(-1, 1).expand(n, 1).clone() for x in flat]


def _as_param(x: Scalar, ref: Tensor) -> Scalar:
    """Keep scalars, turn per-sample ``(B,)`` tensors into columns (graph preserved)."""
    if not isinstance(x, Tensor):
        return x
    col = x.to(ref).reshape(-1, 1)
    if col.shape[0] not in (1, ref.shape[0]):
        raise ValueError(f"parameter has {col.shape[0]} entries for a batch of {ref.shape[0]}")
    return col


def _evaluate(value_fn: ValueFn, cols: Sequence[Tensor]) -> Tensor:
    value = value_fn(*cols)
    if value.numel() != cols[0].shape[0]:
        raise ValueError(f"value_fn returned shape {tuple(value.shape)} for {cols[0].shape[0]} rows")
    return value.reshape(-1, 1)


def _partials(y: Tensor, xs: Sequence[Tensor], create_graph: bool = True) -> list[Tensor]:
    """Pointwise ``dy/dx`` for every ``x``; zero where ``y`` does not depend on ``x``."""
    if not y.requires_grad:
        return [torch.zeros_like(x) for x in xs]
    return list(
        torch.autograd.grad(
            y,
            list(xs),
            grad_outputs=torch.ones_like(y),
            create_graph=create_graph,
            retain_graph=True,
            materialize_grads=True,
        )
    )


def _pack(residual: Tensor, value: Tensor, grads: dict[str, Tensor], keep_graph: bool) -> Residual:
    if keep_graph:
        return residual, value, grads
    return residual.detach(), value.detach(), {name: g.detach() for name, g in grads.items()}


# -------------------------------------------------------------------- residuals


def bs_2d_pde_residual(
    value_fn: ValueFn,
    tau: Tensor,
    w: Tensor,
    a: Tensor,
    alpha: Scalar,
    bs_params: BlackScholesParams,
    lam_override: Scalar | None = None,
    create_graph: bool = True,
) -> Residual:
    """Black-Scholes residual ``dV/dtau - L V`` with

    ``L V = 0.5 sigma^2 w^2 V_ww + (r - alpha) w V_w - (r + lam) V + lam w``.

    ``lam`` is ``bs_params.mortality_rate`` unless ``lam_override`` is given.
    Returns ``(residual, V, {"V_tau", "V_w", "V_ww"})``.
    """
    with torch.enable_grad():
        tau, w, a = _as_columns((tau, w, a))
        value = _evaluate(value_fn, (tau.requires_grad_(), w.requires_grad_(), a))
        V_tau, V_w = _partials(value, (tau, w))
        (V_ww,) = _partials(V_w, (w,), create_graph)

        x = w.detach()
        r = bs_params.r
        alpha = _as_param(alpha, x)
        lam = _as_param(bs_params.mortality_rate if lam_override is None else lam_override, x)
        generator = (
            0.5 * bs_params.sigma**2 * x.square() * V_ww
            + (r - alpha) * x * V_w
            - (r + lam) * value
            + lam * x
        )
        residual = V_tau - generator
    return _pack(residual, value, {"V_tau": V_tau, "V_w": V_w, "V_ww": V_ww}, create_graph)


def _market_generator(
    value: Tensor,
    state: Sequence[Tensor],
    first: Sequence[Tensor],
    alpha: Scalar,
    params: HestonHWParams,
    rho_sv: Scalar,
    lam: Scalar,
    create_graph: bool,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Heston + Hull-White generator incl. discounting and the death benefit ``lam w``."""
    w, v, r = state
    V_w, V_v, V_r = first
    V_ww, V_wv, V_wr = _partials(V_w, (w, v, r), create_graph)
    V_vv, V_vr = _partials(V_v, (v, r), create_graph)
    (V_rr,) = _partials(V_r, (r,), create_graph)

    w, v, r = w.detach(), v.detach(), r.detach()
    vol = v.clamp(min=0.0).sqrt()
    alpha, rho_sv, lam = (_as_param(p, w) for p in (alpha, rho_sv, lam))
    xi, sigma_r = params.xi, params.sigma_r

    diffusion = 0.5 * (v * w.square() * V_ww + xi**2 * v * V_vv + sigma_r**2 * V_rr)
    correlation = (
        rho_sv * xi * v * w * V_wv
        + params.rho_sr * sigma_r * vol * w * V_wr
        + params.rho_vr * xi * sigma_r * vol * V_vr
    )
    drift = (
        (r - alpha) * w * V_w
        + params.kappa_v * (params.theta_v - v) * V_v
        + params.kappa_r * (params.theta_r - r) * V_r
    )
    generator = diffusion + correlation + drift - (r + lam) * value + lam * w
    grads = {
        "V_w": V_w,
        "V_v": V_v,
        "V_r": V_r,
        "V_ww": V_ww,
        "V_vv": V_vv,
        "V_rr": V_rr,
        "V_wv": V_wv,
        "V_wr": V_wr,
        "V_vr": V_vr,
    }
    return generator, grads


def heston_hw_4d_pde_residual(
    value_fn: ValueFn,
    tau: Tensor,
    w: Tensor,
    a: Tensor,
    v: Tensor,
    r: Tensor,
    alpha: Scalar,
    hhw_params: HestonHWParams,
    period_t_end: Scalar | None = None,
    rho_sv_override: Scalar | None = None,
    lam_override: Scalar | None = None,
    create_graph: bool = True,
) -> Residual:
    """Heston + Hull-White residual in ``(w, v, r)``.

    ``alpha``, ``rho_sv_override``, ``lam_override`` (and ``period_t_end``) are floats or
    per-sample ``(B,)`` tensors. The mortality hazard is, in order of precedence,
    ``lam_override``; the deterministic Gompertz hazard at ``t = period_t_end - tau`` if
    ``hhw_params.mortality_age_x0`` is set; zero.

    Returns ``(residual, V, grads)`` with all first and second partials in ``grads``.
    """
    with torch.enable_grad():
        tau, w, a, v, r = _as_columns((tau, w, a, v, r))
        if lam_override is not None:
            lam: Scalar = lam_override
        elif hhw_params.mortality_age_x0 is not None:
            if period_t_end is None:
                raise ValueError("Gompertz mortality needs period_t_end")
            lam = gompertz_mortality(
                _as_param(period_t_end, tau) - tau.detach(), hhw_params.mortality_age_x0
            )
        else:
            lam = 0.0
        rho_sv = hhw_params.rho_sv if rho_sv_override is None else rho_sv_override

        active = [x.requires_grad_() for x in (tau, w, v, r)]
        value = _evaluate(value_fn, (tau, w, a, v, r))
        V_tau, *first = _partials(value, active)
        generator, grads = _market_generator(
            value, active[1:], first, alpha, hhw_params, rho_sv, lam, create_graph
        )
        residual = V_tau - generator
    return _pack(residual, value, {"V_tau": V_tau, **grads}, create_graph)


def heston_hw_mort_5d_pde_residual(
    value_fn: ValueFn,
    tau: Tensor,
    w: Tensor,
    a: Tensor,
    v: Tensor,
    r: Tensor,
    mu: Tensor,
    alpha: Scalar,
    hhw_params: HestonHWParams,
    mort_params: MortalityParams,
    period_t_end: Scalar,
    create_graph: bool = True,
) -> Residual:
    """4D residual with hazard ``lam = mu`` plus the CIR mortality generator

    ``0.5 sigma_mu^2 mu V_mumu + kappa_mu (theta_mu(period_t_end - tau) - mu) V_mu``.

    ``mu`` is independent of the market factors, so its mixed partials do not enter the
    PDE and are not computed.
    """
    with torch.enable_grad():
        tau, w, a, v, r, mu = _as_columns((tau, w, a, v, r, mu))
        active = [x.requires_grad_() for x in (tau, w, v, r, mu)]
        value = _evaluate(value_fn, (tau, w, a, v, r, mu))
        V_tau, V_w, V_v, V_r, V_mu = _partials(value, active)
        (V_mumu,) = _partials(V_mu, (mu,), create_graph)

        hazard = mu.detach()
        generator, grads = _market_generator(
            value,
            active[1:4],
            (V_w, V_v, V_r),
            alpha,
            hhw_params,
            hhw_params.rho_sv,
            hazard,
            create_graph,
        )
        target = mort_params.theta_mu(_as_param(period_t_end, tau) - tau.detach())
        generator = (
            generator
            + 0.5 * mort_params.sigma_mu**2 * hazard * V_mumu
            + mort_params.kappa_mu * (target - hazard) * V_mu
        )
        residual = V_tau - generator
    grads = {"V_tau": V_tau, **grads, "V_mu": V_mu, "V_mumu": V_mumu}
    return _pack(residual, value, grads, create_graph)


# ----------------------------------------------------------------------- Greeks


def compute_greeks(
    value_fn: ValueFn,
    dim: int,
    tau: Tensor,
    w: Tensor,
    a: Tensor,
    v: Tensor | None = None,
    r: Tensor | None = None,
    mu: Tensor | None = None,
    create_graph: bool = False,
) -> dict[str, Tensor | None]:
    """Value and sensitivities of ``value_fn`` in normalized units.

    Keys: ``V``, ``delta = V_w``, ``gamma = V_ww``, ``vega_v = V_v`` (with respect to the
    *variance*), ``rho = V_r`` and ``mort_sens = V_mu``. Sensitivities to factors that do
    not exist for ``dim`` are ``None``.
    """
    factors = {2: (), 4: (v, r), 5: (v, r, mu)}.get(dim)
    if factors is None:
        raise ValueError(f"dim must be 2, 4 or 5, got {dim}")
    with torch.enable_grad():
        tau, w, a, *z = _as_columns((tau, w, a, *factors))
        active = [x.requires_grad_() for x in (w, *z)]
        value = _evaluate(value_fn, (tau, w, a, *z))
        first = _partials(value, active)
        (gamma,) = _partials(first[0], (w,), create_graph)

    names = ("delta", "vega_v", "rho", "mort_sens")
    out: dict[str, Tensor | None] = {"V": value, "gamma": gamma, **dict.fromkeys(names)}
    out.update(zip(names, first))
    if not create_graph:
        out = {name: None if x is None else x.detach() for name, x in out.items()}
    return out


__all__ = [
    "bs_2d_pde_residual",
    "bs_put_baseline",
    "compute_greeks",
    "heston_hw_4d_pde_residual",
    "heston_hw_mort_5d_pde_residual",
]

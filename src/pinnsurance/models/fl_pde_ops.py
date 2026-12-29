"""Forward-mode pricing operators for pointwise scalar models with fltorch.

The input columns are (tau, w, a[, v, r[, mu]]). A model takes the entire
matrix and returns one column. The gradient includes every input coordinate,
but neither tau nor the frozen benefit base a enters the spatial operator.
"""

from __future__ import annotations

from collections.abc import Callable

import fltorch as fl
import torch
from torch import Tensor

from pinnsurance.specs import (
    BlackScholesParams,
    HestonHWParams,
    MortalityParams,
    gompertz_mortality,
)

_Model = Callable[[Tensor], Tensor]
_Scalar = float | Tensor
_Residual = tuple[Tensor, Tensor, Tensor]


class _BlackScholesDims(list[int]):
    """Keep the constant rate with the pool, even when its tensors are subsampled.

    There is no r column in 2D, and (r - alpha) * w cannot determine r.
    """

    def __init__(self, r: float) -> None:
        super().__init__([1])
        self.r = r


def _check_state(x: Tensor, dim: int) -> None:
    if dim not in (2, 4, 5):
        raise ValueError(f"dim must be 2, 4 or 5, got {dim}")
    if x.ndim != 2 or x.shape[1] != dim + 1 or not x.is_floating_point():
        raise ValueError(f"expected floating-point x with shape (N, {dim + 1})")


def _rows(value: _Scalar, x: Tensor) -> Tensor:
    """Map scalars, vectors and columns to one value per row without an outer product."""
    n = x.shape[0]
    if not isinstance(value, Tensor):
        return x.new_full((n,), value)
    if value.shape == (n,):
        return value.to(x)
    if value.numel() not in (1, n):
        raise ValueError(f"parameter has {value.numel()} entries for a batch of {n}")
    return value.to(x).reshape(-1).expand(n)


def build_diffusion_and_drift(
    dim: int,
    x: Tensor,
    alpha: _Scalar,
    market_params: BlackScholesParams | HestonHWParams,
    mortality_params: MortalityParams | None = None,
    t_end: _Scalar | None = None,
    rho_sv_override: _Scalar | None = None,
    lam_override: _Scalar | None = None,
) -> tuple[Tensor, Tensor, Tensor, list[int]]:
    """Build (covariance, drift, hazard, active columns) once per collocation pool.

    fltorch supplies the factor 1/2 in the Hessian contraction. Each mixed
    partial occurs twice, so both entries store the full covariance.
    Keep the returned dims when slicing a pool. In 2D it also carries r.
    """
    _check_state(x, dim)
    tau, w = x[:, 0], x[:, 1]
    alpha = _rows(alpha, x)
    if dim == 2:
        if not isinstance(market_params, BlackScholesParams):
            raise TypeError("dim=2 requires BlackScholesParams")
        p = market_params
        A = (p.sigma * w).square().unsqueeze(1)
        drift = ((p.r - alpha) * w).unsqueeze(1)
        lam = _rows(p.mortality_rate if lam_override is None else lam_override, x)
        return A, drift, lam, _BlackScholesDims(p.r)

    if not isinstance(market_params, HestonHWParams):
        raise TypeError("dim=4 or 5 requires HestonHWParams")
    h = market_params
    v, r = x[:, 3].clamp(min=0.0), x[:, 4]
    sqrt_v = v.sqrt()
    rho_sv = h.rho_sv if rho_sv_override is None else _rows(rho_sv_override, x)
    dims = [1, 3, 4] if dim == 4 else [1, 3, 4, 5]
    A = x.new_zeros((x.shape[0], len(dims), len(dims)))
    A[:, 0, 0] = v * w.square()
    A[:, 1, 1] = h.xi**2 * v
    A[:, 2, 2] = h.sigma_r**2
    A[:, 0, 1] = A[:, 1, 0] = rho_sv * h.xi * v * w
    A[:, 0, 2] = A[:, 2, 0] = h.rho_sr * h.sigma_r * sqrt_v * w
    A[:, 1, 2] = A[:, 2, 1] = h.rho_vr * h.xi * h.sigma_r * sqrt_v
    components = [
        (r - alpha) * w,
        h.kappa_v * (h.theta_v - v),
        h.kappa_r * (h.theta_r - r),
    ]
    if dim == 5:
        if mortality_params is None or t_end is None:
            raise ValueError("dim=5 requires mortality_params and t_end")
        mu = x[:, 5].clamp(min=0.0)
        target = mortality_params.theta_mu(_rows(t_end, x) - tau)
        A[:, 3, 3] = mortality_params.sigma_mu**2 * mu
        components.append(mortality_params.kappa_mu * (target - mu))
        lam = mu if lam_override is None else _rows(lam_override, x)
    elif lam_override is not None:
        lam = _rows(lam_override, x)
    elif h.mortality_age_x0 is not None and t_end is not None:
        lam = gompertz_mortality(_rows(t_end, x) - tau, h.mortality_age_x0)
    else:
        lam = torch.zeros_like(w)
    return A, torch.stack(components, dim=1), lam, dims


def _residual(
    model_fn: _Model, x: Tensor, A: Tensor, drift: Tensor, lam: Tensor, dims: list[int]
) -> _Residual:
    r: _Scalar
    if x.shape[1] == 3:
        if not isinstance(dims, _BlackScholesDims):
            raise ValueError("2D discounting requires the dims returned by build_diffusion_and_drift")
        r = dims.r
    else:
        r = x[:, 4]
    d = fl.forward_operator(model_fn, x, A=A, drift=drift, dims=dims, grad=True)
    assert d.grad is not None
    value, grad = d.value[:, 0], d.grad[:, 0, :]
    generator = d.lap[:, 0] - (r + lam) * value + lam * x[:, 1]
    return grad[:, 0] - generator, value, grad


def fl_bs_2d_pde_residual(
    model_fn: _Model,
    x: Tensor,
    alpha: _Scalar,
    bs_params: BlackScholesParams,
    lam_override: _Scalar | None = None,
) -> _Residual:
    """Return (V_tau - L V, V, grad V) for Black-Scholes with a death benefit."""
    coeffs = build_diffusion_and_drift(2, x, alpha, bs_params, lam_override=lam_override)
    return _residual(model_fn, x, *coeffs)


def fl_heston_hw_4d_pde_residual(
    model_fn: _Model,
    x: Tensor,
    alpha: _Scalar,
    hhw_params: HestonHWParams,
    rho_sv_override: _Scalar | None = None,
    lam_override: _Scalar | None = None,
    t_end: _Scalar | None = None,
) -> _Residual:
    """Return (V_tau - L V, V, grad V) for Heston and Hull-White."""
    coeffs = build_diffusion_and_drift(
        4,
        x,
        alpha,
        hhw_params,
        t_end=t_end,
        rho_sv_override=rho_sv_override,
        lam_override=lam_override,
    )
    return _residual(model_fn, x, *coeffs)


def fl_heston_hw_mort_5d_pde_residual(
    model_fn: _Model,
    x: Tensor,
    t_end: _Scalar,
    alpha: _Scalar,
    hhw_params: HestonHWParams,
    mortality_params: MortalityParams,
) -> _Residual:
    """Return (V_tau - L V, V, grad V) with an independent CIR hazard."""
    coeffs = build_diffusion_and_drift(5, x, alpha, hhw_params, mortality_params, t_end)
    return _residual(model_fn, x, *coeffs)


def fl_residual_from_precomputed(
    model_fn: _Model,
    x: Tensor,
    A: Tensor,
    drift: Tensor,
    lam: Tensor,
    dims: list[int],
    source: Tensor | None = None,
) -> Tensor:
    """Evaluate a pool's residual, optionally adding P(baseline) - P(0).

    P already includes the affine term -lambda * w. The baseline contribution
    must therefore exclude it, as in the PINN and PINO collocation pools.
    """
    residual, _, _ = _residual(model_fn, x, A, drift, _rows(lam, x), dims)
    return residual if source is None else residual + _rows(source, x)


def fl_wmax_gamma_residual(model_fn: _Model, x: Tensor) -> Tensor:
    """Return V_ww on the upper wealth boundary."""
    A = x.new_full((x.shape[0], 1), 2.0)
    return fl.forward_operator(model_fn, x, A=A, dims=[1], grad=False).lap[:, 0]


def fl_a0_homogeneity_residual(model_fn: _Model, x: Tensor) -> Tensor:
    """Return V - w V_w on the zero benefit-base boundary."""
    A = x.new_zeros((x.shape[0], 1))
    d = fl.forward_operator(model_fn, x, A=A, dims=[1], grad=True)
    assert d.grad is not None
    return d.value[:, 0] - x[:, 1] * d.grad[:, 0, 1]


def fl_compute_greeks(model_fn: _Model, x: Tensor, dim: int) -> dict[str, Tensor | None]:
    """Evaluate value, gamma and first sensitivities in one forward pass."""
    _check_state(x, dim)
    A = x.new_full((x.shape[0], 1), 2.0)
    d = fl.forward_operator(model_fn, x, A=A, dims=[1], grad=True)
    assert d.grad is not None
    return {
        "V": d.value[:, 0],
        "delta": d.grad[:, 0, 1],
        "gamma": d.lap[:, 0],
        "vega_v": d.grad[:, 0, 3] if dim >= 4 else None,
        "rho": d.grad[:, 0, 4] if dim >= 4 else None,
        "mort_sens": d.grad[:, 0, 5] if dim == 5 else None,
    }


__all__ = [
    "build_diffusion_and_drift",
    "fl_bs_2d_pde_residual",
    "fl_heston_hw_4d_pde_residual",
    "fl_heston_hw_mort_5d_pde_residual",
    "fl_wmax_gamma_residual",
    "fl_a0_homogeneity_residual",
    "fl_compute_greeks",
    "fl_residual_from_precomputed",
]

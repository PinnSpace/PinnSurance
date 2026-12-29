"""Full Hessian cross-Greeks engine via fltorch polarization and model-risk PDE validators.

Computes exact 1st-order, pure 2nd-order, and mixed cross-Greeks using
``fltorch.forward_operator`` polarization without building a second-order autograd
graph, and provides interior PDE residual and no-arbitrage diagnostics for model risk
management, matching ``pinnsurance.models.pde_ops``.

Regulatory context: the function names refer to SR 11-7, "Guidance on Model Risk Management"
(Federal Reserve, April 4, 2011). It was superseded on April 17, 2026 by SR 26-2, "Revised
Guidance on Model Risk Management", so ``sr11_7`` in a name is historical. Neither letter
prescribes the numerical tests or thresholds used here: they are choices of this project, and
passing them is evidence for a validation file, not regulatory compliance.

State coordinate ordering:
    - 2D: ``(w, a)``
    - 4D: ``(w, a, v, r)``
    - 5D: ``(w, a, v, r, mu)``
    With optional leading/indexed backward-time coordinate ``tau = t_k - t``.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence
from typing import Any

import fltorch as fl
import torch
from torch import Tensor

from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    gompertz_mortality,
)

__all__ = [
    "compare_greeks_with_fd",
    "compute_full_hessian_greeks",
    "format_sr11_7_report",
    "validate_model_pde_sr11_7",
    "validate_sr11_7_interior",
    "validate_sr11_7_multi_period",
]

_VALID_DIMS = (2, 4, 5)
_COORD_NAMES: dict[int, tuple[str, ...]] = {
    2: ("w", "a"),
    4: ("w", "a", "v", "r"),
    5: ("w", "a", "v", "r", "mu"),
}


def _validate_dim(dim: int) -> None:
    if dim not in _VALID_DIMS:
        raise ValueError(f"dim must be one of {_VALID_DIMS}, got {dim}")


def _ensure_col(out: Tensor) -> Tensor:
    """Normalize a model output of shape ``(N,)`` or ``(N, 1)`` to ``(N, 1)``."""
    if out.ndim == 1:
        return out.unsqueeze(-1)
    if out.ndim == 2 and out.shape[1] == 1:
        return out
    raise ValueError(f"model_fn must return shape (N,) or (N, 1), got {tuple(out.shape)}")


def _ensure_flat(out: Tensor) -> Tensor:
    """Normalize a tensor of shape ``(N,)`` or ``(N, 1)`` to ``(N,)``."""
    if out.ndim == 1:
        return out
    if out.ndim == 2 and out.shape[1] == 1:
        return out[:, 0]
    raise ValueError(f"expected shape (N,) or (N, 1), got {tuple(out.shape)}")


def _resolve_tau_layout(
    x: Tensor,
    dim: int,
    tau_idx: int,
    include_tau: bool | None,
    tau_scalar: float | None,
) -> tuple[Tensor, int | None, list[int]]:
    """Return ``(x_work, t_col, state_cols)`` without mutating ``x``."""
    if x.ndim != 2:
        raise ValueError(f"x must be a 2D tensor of shape (N, d_in), got {tuple(x.shape)}")
    n, d_in = x.shape

    if include_tau is None:
        if d_in == dim + 1:
            use_tau = True
        elif d_in == dim:
            use_tau = False
        else:
            raise ValueError(
                f"Expected x.shape[1] to be {dim} or {dim + 1} for dim={dim}, got {d_in}"
            )
    else:
        use_tau = bool(include_tau)

    if use_tau:
        if d_in == dim:
            if tau_scalar is None:
                raise ValueError(
                    f"include_tau=True with x.shape[1]={d_in} requires tau_scalar to be provided"
                )
            t_col = tau_idx % (dim + 1)
            tau_col = torch.full((n, 1), float(tau_scalar), dtype=x.dtype, device=x.device)
            parts = [x[:, :t_col], tau_col, x[:, t_col:]]
            x_out = torch.cat(parts, dim=1)
        elif d_in == dim + 1:
            t_col = tau_idx % (dim + 1)
            x_out = x
        else:
            raise ValueError(
                f"include_tau=True expects x.shape[1] in ({dim}, {dim + 1}), got {d_in}"
            )
        state_cols = [i for i in range(dim + 1) if i != t_col]
        return x_out, t_col, state_cols

    if d_in != dim:
        raise ValueError(f"include_tau=False expects x.shape[1]={dim}, got {d_in}")
    return x, None, list(range(dim))


def compute_full_hessian_greeks(
    model_fn: Callable[[Tensor], Tensor],
    x: Tensor,
    dim: int,
    *,
    tau_idx: int = 0,
    include_tau: bool | None = None,
    tau_scalar: float | None = None,
    model_fn_t: Callable[[float, Tensor], Tensor] | None = None,
    t_eval: float | None = None,
    dt_eps: float = 1e-4,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """Compute exact 1st-order, pure 2nd-order, and cross-Greeks via ``fltorch`` polarization.

    Uses ``fltorch.forward_operator`` with:
        - ``A = [2.0]`` on ``dims=[i]`` to extract ``d^2 V / dx_i^2`` directly, and
        - ``A = [[0, 1], [1, 0]]`` on ``dims=[i, j]`` to extract ``d^2 V / (dx_i dx_j)``.

    Args:
        model_fn: Callable mapping ``coords`` of shape ``(N, d_in)`` to ``(N,)`` or ``(N, 1)``.
        x: Evaluation coordinates of shape ``(N, dim)`` or ``(N, dim + 1)``. Not mutated.
        dim: State dimension (2, 4, or 5).
        tau_idx: Column index of backward time ``tau = t_k - t`` when ``tau`` is included.
        include_tau: Explicit flag for whether ``model_fn`` takes ``tau``. Inferred from
            ``x.shape[1]`` when ``None``.
        tau_scalar: Scalar ``tau`` value to insert at ``tau_idx`` when ``include_tau=True``
            and ``x`` has only ``dim`` state columns.
        model_fn_t: Optional two-argument callable ``V(t, state)`` used to compute centered
            finite-difference ``theta = dV/dt`` when ``tau`` is not in ``x``.
        t_eval: Calendar time at which to evaluate ``theta`` via ``model_fn_t``.
        dt_eps: Finite-difference step for ``theta`` when using ``model_fn_t``.
        device: Optional target device for computation.
        dtype: Optional target floating-point dtype for computation.

    Returns:
        Dictionary mapping Greek names to detached 1D tensors of shape ``(N,)``.
    """
    _validate_dim(dim)
    target_device = x.device if device is None else torch.device(device)
    target_dtype = x.dtype if dtype is None else dtype
    x_base = x.detach().to(device=target_device, dtype=target_dtype)
    x_work, t_col, state_cols = _resolve_tau_layout(x_base, dim, tau_idx, include_tau, tau_scalar)

    def _wrapped(coords: Tensor) -> Tensor:
        return _ensure_col(model_fn(coords))

    a_pure = torch.tensor([2.0], dtype=target_dtype, device=target_device)
    a_mix = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=target_dtype, device=target_device)

    w_col, a_col = state_cols[0], state_cols[1]

    with torch.no_grad():
        # Single pass with grad=True yields value, all 1st derivatives, and V_ww (gamma).
        res_ww = fl.forward_operator(_wrapped, x_work, A=a_pure, dims=[w_col], grad=True)
        value = res_ww.value[:, 0].detach()
        grad = res_ww.grad[:, 0, :].detach()
        gamma = res_ww.lap[:, 0].detach()

        def _pure(col: int) -> Tensor:
            return fl.forward_operator(
                _wrapped, x_work, A=a_pure, dims=[col], grad=False
            ).lap[:, 0].detach()

        def _mixed(col_i: int, col_j: int) -> Tensor:
            return fl.forward_operator(
                _wrapped, x_work, A=a_mix, dims=[col_i, col_j], grad=False
            ).lap[:, 0].detach()

        out: dict[str, Tensor] = {
            "value": value,
            "delta": grad[:, w_col].detach(),
            "gamma": gamma,
            "sens_a": grad[:, a_col].detach(),
            "convex_a": _pure(a_col),
            "cross_wa": _mixed(w_col, a_col),
        }

        if t_col is not None:
            # Backward time tau = t_k - t => theta = dV/dt = -dV/dtau.
            out["theta"] = (-grad[:, t_col]).detach()
        elif model_fn_t is not None and t_eval is not None:
            v_plus = _ensure_flat(model_fn_t(float(t_eval) + dt_eps, x_work))
            v_minus = _ensure_flat(model_fn_t(float(t_eval) - dt_eps, x_work))
            out["theta"] = ((v_plus - v_minus) / (2.0 * dt_eps)).detach()

        if dim >= 4:
            v_col, r_col = state_cols[2], state_cols[3]
            out["vega_v"] = grad[:, v_col].detach()
            out["volga"] = _pure(v_col)
            out["vanna"] = _mixed(w_col, v_col)
            out["rho"] = grad[:, r_col].detach()
            out["rate_convexity"] = _pure(r_col)
            out["cross_wr"] = _mixed(w_col, r_col)
            out["cross_vr"] = _mixed(v_col, r_col)

        if dim >= 5:
            v_col, r_col, mu_col = state_cols[2], state_cols[3], state_cols[4]
            out["mort_sens"] = grad[:, mu_col].detach()
            out["mort_convexity"] = _pure(mu_col)
            out["cross_wmu"] = _mixed(w_col, mu_col)
            out["cross_vmu"] = _mixed(v_col, mu_col)
            out["cross_rmu"] = _mixed(r_col, mu_col)

    return out


def compare_greeks_with_fd(
    model_fn: Callable[[Tensor], Tensor],
    x: Tensor,
    dim: int,
    *,
    tau_idx: int = 0,
    include_tau: bool | None = None,
    tau_scalar: float | None = None,
    eps: float = 1e-4,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, dict[str, float]]:
    """Verify ``compute_full_hessian_greeks`` against centered finite differences.

    Returns a JSON-serializable dictionary mapping each derivative Greek name to
    ``{"max_abs_err", "rms_err", "rel_rms_err"}``.
    """
    _validate_dim(dim)
    target_device = x.device if device is None else torch.device(device)
    target_dtype = x.dtype if dtype is None else dtype
    x_base = x.detach().to(device=target_device, dtype=target_dtype)
    x_work, t_col, state_cols = _resolve_tau_layout(x_base, dim, tau_idx, include_tau, tau_scalar)

    greeks = compute_full_hessian_greeks(
        model_fn,
        x_work,
        dim,
        tau_idx=tau_idx,
        include_tau=(t_col is not None),
        device=target_device,
        dtype=target_dtype,
    )

    h = float(eps)

    def _eval(coords: Tensor) -> Tensor:
        return _ensure_flat(model_fn(coords)).detach()

    def _shift(col: int, delta: float) -> Tensor:
        shifted = x_work.clone()
        shifted[:, col] = shifted[:, col] + delta
        return shifted

    def _shift2(col_i: int, di: float, col_j: int, dj: float) -> Tensor:
        shifted = x_work.clone()
        shifted[:, col_i] = shifted[:, col_i] + di
        shifted[:, col_j] = shifted[:, col_j] + dj
        return shifted

    with torch.no_grad():
        f0 = _eval(x_work)

        def _fd1(col: int) -> Tensor:
            return (_eval(_shift(col, h)) - _eval(_shift(col, -h))) / (2.0 * h)

        def _fd2(col: int) -> Tensor:
            return (_eval(_shift(col, h)) - 2.0 * f0 + _eval(_shift(col, -h))) / (h * h)

        def _fd_mix(col_i: int, col_j: int) -> Tensor:
            return (
                _eval(_shift2(col_i, h, col_j, h))
                - _eval(_shift2(col_i, h, col_j, -h))
                - _eval(_shift2(col_i, -h, col_j, h))
                + _eval(_shift2(col_i, -h, col_j, -h))
            ) / (4.0 * h * h)

        w_col, a_col = state_cols[0], state_cols[1]
        fd_map: dict[str, Tensor] = {
            "delta": _fd1(w_col),
            "gamma": _fd2(w_col),
            "sens_a": _fd1(a_col),
            "convex_a": _fd2(a_col),
            "cross_wa": _fd_mix(w_col, a_col),
        }
        if t_col is not None:
            fd_map["theta"] = -_fd1(t_col)

        if dim >= 4:
            v_col, r_col = state_cols[2], state_cols[3]
            fd_map["vega_v"] = _fd1(v_col)
            fd_map["volga"] = _fd2(v_col)
            fd_map["vanna"] = _fd_mix(w_col, v_col)
            fd_map["rho"] = _fd1(r_col)
            fd_map["rate_convexity"] = _fd2(r_col)
            fd_map["cross_wr"] = _fd_mix(w_col, r_col)
            fd_map["cross_vr"] = _fd_mix(v_col, r_col)

        if dim >= 5:
            v_col, r_col, mu_col = state_cols[2], state_cols[3], state_cols[4]
            fd_map["mort_sens"] = _fd1(mu_col)
            fd_map["mort_convexity"] = _fd2(mu_col)
            fd_map["cross_wmu"] = _fd_mix(w_col, mu_col)
            fd_map["cross_vmu"] = _fd_mix(v_col, mu_col)
            fd_map["cross_rmu"] = _fd_mix(r_col, mu_col)

        report: dict[str, dict[str, float]] = {}
        for name, fd_val in fd_map.items():
            diff = greeks[name] - fd_val
            max_abs = float(diff.abs().max().item())
            rms = float(torch.sqrt(torch.mean(diff.square())).item())
            scale = max(float(torch.sqrt(torch.mean(fd_val.square())).item()), 1e-12)
            report[name] = {
                "max_abs_err": max_abs,
                "rms_err": rms,
                "rel_rms_err": rms / scale,
            }

    return report


def _sample_interior_sobol(
    dim: int,
    bounds: DomainBounds,
    n_points: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    margin: float,
) -> Tensor:
    """Draw scrambled Sobol interior points scaled to ``bounds``."""
    if not (0.0 <= margin < 0.5):
        raise ValueError(f"interior_margin must be in [0, 0.5), got {margin}")
    sobol = torch.quasirandom.SobolEngine(dimension=dim, scramble=True, seed=seed)
    u = sobol.draw(n_points).to(device=device, dtype=dtype)
    u = margin + (1.0 - 2.0 * margin) * u

    ranges = [(bounds.w_min, bounds.w_max), (bounds.a_min, bounds.a_max)]
    if dim >= 4:
        ranges.extend([(bounds.v_min, bounds.v_max), (bounds.r_min, bounds.r_max)])
    if dim >= 5:
        ranges.append((bounds.mu_min, bounds.mu_max))

    lo = torch.tensor([r[0] for r in ranges], dtype=dtype, device=device)
    hi = torch.tensor([r[1] for r in ranges], dtype=dtype, device=device)
    return lo + u * (hi - lo)


def _accepts_single_arg(fn: Callable[..., Tensor]) -> bool:
    """Detect whether ``fn`` expects a single joint ``(N, dim + 1)`` tensor vs ``(t, state)``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs:
        return False
    return len(pos_params) == 1


def _build_pde_operator_coeffs(
    state: Tensor,
    dim: int,
    t_eval: float,
    alpha: float,
    bs_params: BlackScholesParams,
    hhw_params: HestonHWParams,
    mort_params: MortalityParams,
) -> tuple[list[int], Tensor, Tensor, Tensor, Tensor]:
    """Build ``(op_dims_in_state, A, drift, r_disc, lam)`` matching ``pde_ops.py``."""
    n = state.shape[0]
    dtype, device = state.dtype, state.device
    w = state[:, 0]

    if dim == 2:
        a_diag = ((bs_params.sigma ** 2) * w.square()).unsqueeze(-1)
        drift = ((bs_params.r - alpha) * w).unsqueeze(-1)
        r_disc = torch.full((n,), float(bs_params.r), dtype=dtype, device=device)
        lam = torch.full((n,), float(bs_params.mortality_rate), dtype=dtype, device=device)
        return [0], a_diag, drift, r_disc, lam

    v = state[:, 2]
    r = state[:, 3]
    vol = v.clamp(min=0.0).sqrt()
    xi = hhw_params.xi
    sigma_r = hhw_params.sigma_r

    k = 3 if dim == 4 else 4
    a_mat = torch.zeros((n, k, k), dtype=dtype, device=device)
    a_mat[:, 0, 0] = v * w.square()
    a_mat[:, 1, 1] = (xi ** 2) * v
    a_mat[:, 2, 2] = sigma_r ** 2
    cov_wv = hhw_params.rho_sv * xi * v * w
    cov_wr = hhw_params.rho_sr * sigma_r * vol * w
    cov_vr = hhw_params.rho_vr * xi * sigma_r * vol
    a_mat[:, 0, 1] = cov_wv
    a_mat[:, 1, 0] = cov_wv
    a_mat[:, 0, 2] = cov_wr
    a_mat[:, 2, 0] = cov_wr
    a_mat[:, 1, 2] = cov_vr
    a_mat[:, 2, 1] = cov_vr

    drift = torch.empty((n, k), dtype=dtype, device=device)
    drift[:, 0] = (r - alpha) * w
    drift[:, 1] = hhw_params.kappa_v * (hhw_params.theta_v - v)
    drift[:, 2] = hhw_params.kappa_r * (hhw_params.theta_r - r)

    if dim == 4:
        if hhw_params.mortality_age_x0 is not None:
            lam_val = float(gompertz_mortality(t_eval, hhw_params.mortality_age_x0))
            lam = torch.full((n,), lam_val, dtype=dtype, device=device)
        else:
            lam = torch.zeros((n,), dtype=dtype, device=device)
        return [0, 2, 3], a_mat, drift, r, lam

    mu = state[:, 4]
    a_mat[:, 3, 3] = (mort_params.sigma_mu ** 2) * mu
    theta_mu_t = float(mort_params.theta_mu(t_eval))
    drift[:, 3] = mort_params.kappa_mu * (theta_mu_t - mu)
    return [0, 2, 3, 4], a_mat, drift, r, mu


def validate_model_pde_sr11_7(
    model_fn_for_period: Callable[..., Tensor],
    dim: int,
    *,
    t_eval: float,
    bounds: DomainBounds | None = None,
    contract: GMWBContract | None = None,
    bs_params: BlackScholesParams | None = None,
    hhw_params: HestonHWParams | None = None,
    mort_params: MortalityParams | None = None,
    n_points: int = 512,
    seed: int = 2026,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    theta_fn: Callable[[float, Tensor], Tensor] | None = None,
    dt_eps: float = 1e-4,
    include_death_benefit: bool = True,
    period_t_end: float | None = None,
    interior_margin: float = 0.05,
    pde_rms_max: float | None = None,
) -> dict[str, Any]:
    """Run interior PDE residual and no-arbitrage diagnostics at one calendar time.

    Historically an SR 11-7 (2011) check; that letter is superseded by SR 26-2 (April 2026),
    see the module docstring. One time slice says nothing about the others: use
    :func:`validate_sr11_7_multi_period` for all contract periods.

    Evaluates the continuous PDE residual
    ``R = dV/dt + L V - (r + lam) V [+ lam w]`` (matching ``pinnsurance.models.pde_ops``)
    on ``n_points`` scrambled Sobol interior points using ``fltorch.forward_operator``.

    Args:
        model_fn_for_period: Either a two-argument callable ``V(t, state)`` (calendar time
            ``t`` and ``state`` of shape ``(N, dim)``), or a single-argument callable
            ``V(coords)`` taking ``(tau, *state)`` of shape ``(N, dim + 1)`` (with
            ``tau = period_t_end - t_eval`` when ``period_t_end`` is set, else ``t_eval``).
        dim: State dimension (2, 4, or 5).
        t_eval: Calendar time ``t`` at which to evaluate the PDE.
        bounds: Domain bounds for interior Sobol sampling.
        contract: GMWB contract parameters (supplies fee rate ``alpha``).
        bs_params: 2D Black-Scholes parameters.
        hhw_params: 4D/5D Heston + Hull-White parameters.
        mort_params: 5D CIR stochastic mortality parameters.
        n_points: Number of scrambled Sobol interior points.
        seed: Sobol scrambling seed.
        device: Computation device (default ``"cpu"``).
        dtype: Floating-point dtype (default ``torch.float64``).
        theta_fn: Optional exact time-derivative callable ``theta_fn(t, state) -> dV/dt``.
        dt_eps: Centered finite-difference step for ``dV/dt`` when ``theta_fn`` is ``None``
            and ``model_fn_for_period`` takes ``(t, state)``.
        include_death_benefit: Include the ``+ lam * w`` death benefit term from ``pde_ops.py``
            (default ``True``; no effect when ``lam == 0``).
        period_t_end: Anniversary end time ``t_k`` for single-argument ``(tau, state)`` models
            where ``tau = period_t_end - t_eval``.
        interior_margin: Relative margin trimmed from each bound edge (default ``0.05``).
        pde_rms_max: Optional largest acceptable RMS residual. If given, it also gates
            ``passed_basic_bounds``. If ``None`` the residual is reported but not judged.

    Returns:
        JSON-serializable diagnostics dictionary. ``passed_pde_residual`` is ``None`` without
        ``pde_rms_max``; ``passed_all_gates`` requires the bounds and every gate that was set.
    """
    _validate_dim(dim)
    _check_pde_rms_max(pde_rms_max)
    if n_points < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")

    bounds = bounds or DomainBounds()
    contract = contract or GMWBContract()
    bs_params = bs_params or BlackScholesParams()
    hhw_params = hhw_params or HestonHWParams()
    mort_params = mort_params or MortalityParams()
    dev = torch.device(device)
    t_val = float(t_eval)

    state = _sample_interior_sobol(dim, bounds, n_points, seed, dev, dtype, interior_margin)
    op_dims_state, a_coeff, drift, r_disc, lam = _build_pde_operator_coeffs(
        state, dim, t_val, contract.fee_rate, bs_params, hhw_params, mort_params
    )

    single_arg = _accepts_single_arg(model_fn_for_period)

    with torch.no_grad():
        if single_arg:
            use_backward_tau = period_t_end is not None
            t_coord = float(period_t_end) - t_val if use_backward_tau else t_val
            t_col = torch.full((n_points, 1), t_coord, dtype=dtype, device=dev)
            coords = torch.cat([t_col, state], dim=1)
            op_dims = [d + 1 for d in op_dims_state]

            def _wrapped_joint(c: Tensor) -> Tensor:
                return _ensure_col(model_fn_for_period(c))

            res_op = fl.forward_operator(
                _wrapped_joint, coords, A=a_coeff, drift=drift, dims=op_dims, grad=True
            )
            value = res_op.value[:, 0].detach()
            l_v = res_op.lap[:, 0].detach()
            if theta_fn is not None:
                d_v_dt = _ensure_flat(theta_fn(t_val, state)).detach()
            else:
                d_v_dc0 = res_op.grad[:, 0, 0].detach()
                d_v_dt = -d_v_dc0 if use_backward_tau else d_v_dc0

            greeks = compute_full_hessian_greeks(
                _wrapped_joint, coords, dim, tau_idx=0, include_tau=True, device=dev, dtype=dtype
            )
            greeks["theta"] = d_v_dt
        else:
            def _wrapped_spatial(s: Tensor) -> Tensor:
                return _ensure_col(model_fn_for_period(t_val, s))

            res_op = fl.forward_operator(
                _wrapped_spatial, state, A=a_coeff, drift=drift, dims=op_dims_state, grad=False
            )
            value = res_op.value[:, 0].detach()
            l_v = res_op.lap[:, 0].detach()

            if theta_fn is not None:
                d_v_dt = _ensure_flat(theta_fn(t_val, state)).detach()
            else:
                v_plus = _ensure_flat(model_fn_for_period(t_val + dt_eps, state)).detach()
                v_minus = _ensure_flat(model_fn_for_period(t_val - dt_eps, state)).detach()
                d_v_dt = (v_plus - v_minus) / (2.0 * dt_eps)

            greeks = compute_full_hessian_greeks(
                _wrapped_spatial, state, dim, include_tau=False, device=dev, dtype=dtype
            )
            greeks["theta"] = d_v_dt

        w = state[:, 0]
        death_term = lam * w if include_death_benefit else torch.zeros_like(value)
        residual = d_v_dt + l_v - (r_disc + lam) * value + death_term
        abs_res = residual.abs()

        res_rms = float(torch.sqrt(torch.mean(residual.square())).item())
        res_max_abs = float(abs_res.max().item())
        res_p95_abs = float(torch.quantile(abs_res, 0.95).item())
        res_median_abs = float(torch.median(abs_res).item())
        mean_abs_v = float(value.abs().mean().item())
        rel_res_rms = res_rms / max(mean_abs_v, 1e-12)

        delta = greeks["delta"]
        gamma = greeks["gamma"]
        sens_a = greeks["sens_a"]

        frac_v_nonneg = float((value >= 0.0).to(dtype).mean().item())
        frac_delta_nonneg = float((delta >= -1e-3).to(dtype).mean().item())
        frac_gamma_nonneg = float((gamma >= -1e-3).to(dtype).mean().item())
        frac_va_nonneg = float((sens_a >= -1e-3).to(dtype).mean().item())

        no_arb_checks: dict[str, float] = {
            "frac_v_nonneg": frac_v_nonneg,
            "frac_delta_nonneg": frac_delta_nonneg,
            "frac_gamma_nonneg": frac_gamma_nonneg,
            "frac_va_nonneg": frac_va_nonneg,
            "value_min": float(value.min().item()),
            "value_max": float(value.max().item()),
            "delta_min": float(delta.min().item()),
            "delta_max": float(delta.max().item()),
            "gamma_min": float(gamma.min().item()),
            "gamma_p05": float(torch.quantile(gamma, 0.05).item()),
            "gamma_p95": float(torch.quantile(gamma, 0.95).item()),
        }

        top_k = min(5, n_points)
        _, top_indices = torch.topk(abs_res, k=top_k)
        coord_names = _COORD_NAMES[dim]
        worst_points: list[dict[str, Any]] = []
        for idx_t in top_indices.tolist():
            worst_points.append(
                {
                    "coords": {
                        name: float(state[idx_t, j].item()) for j, name in enumerate(coord_names)
                    },
                    "value": float(value[idx_t].item()),
                    "residual": float(residual[idx_t].item()),
                    "abs_residual": float(abs_res[idx_t].item()),
                }
            )

        worst_no_arb_violations: dict[str, dict[str, Any]] = {}
        for g_key, g_vec in (("delta", delta), ("gamma", gamma), ("sens_a", sens_a)):
            min_idx = int(torch.argmin(g_vec).item())
            worst_no_arb_violations[g_key] = {
                "min_val": float(g_vec[min_idx].item()),
                # Complement of the frac_* checks, so NaN entries also count as violations.
                "n_violations": int((~(g_vec >= -1e-3)).sum().item()),
                "coords": {
                    name: float(state[min_idx, j].item()) for j, name in enumerate(coord_names)
                },
            }

        greeks_summary: dict[str, dict[str, float]] = {}
        for g_name, g_val in greeks.items():
            greeks_summary[g_name] = {
                "mean": float(g_val.mean().item()),
                "std": float(g_val.std(unbiased=False).item()),
                "p05": float(torch.quantile(g_val, 0.05).item()),
                "p95": float(torch.quantile(g_val, 0.95).item()),
            }

        all_finite = bool(
            torch.isfinite(residual).all().item() and torch.isfinite(value).all().item()
        )
        passed_basic_bounds = bool(
            all_finite
            and frac_v_nonneg == 1.0
            and frac_delta_nonneg == 1.0
            and frac_gamma_nonneg == 1.0
            and frac_va_nonneg == 1.0
        )
        passed_pde_residual = None if pde_rms_max is None else bool(res_rms <= pde_rms_max)
        passed_basic_bounds = passed_basic_bounds and passed_pde_residual is not False

    return {
        "n_points": int(n_points),
        "dim": int(dim),
        "t_eval": t_val,
        "pde_residual_rms": res_rms,
        "pde_residual_max_abs": res_max_abs,
        "pde_residual_p95_abs": res_p95_abs,
        "pde_residual_median_abs": res_median_abs,
        "relative_residual_rms": rel_res_rms,
        "no_arb_checks": no_arb_checks,
        "worst_no_arb_violations": worst_no_arb_violations,
        "worst_points": worst_points,
        "greeks_summary": greeks_summary,
        "pde_rms_max": None if pde_rms_max is None else float(pde_rms_max),
        "passed_pde_residual": passed_pde_residual,
        "passed_basic_bounds": passed_basic_bounds,
        "passed_all_gates": passed_basic_bounds,
    }


validate_sr11_7_interior = validate_model_pde_sr11_7


_SHAPE_TOL = 1e-3  # a Greek counts as negative below -_SHAPE_TOL, as in the interior check
_CORNER_BOX = ((0.01, 0.30), (0.01, 0.25))  # w and a of the depleted corner
_SECANT_STEP = 1e-3


def _check_pde_rms_max(pde_rms_max: float | None) -> None:
    if pde_rms_max is not None and not (math.isfinite(pde_rms_max) and pde_rms_max > 0):
        raise ValueError("pde_rms_max must be finite and positive")


def _violations(values: Tensor, state: Tensor, dim: int) -> dict[str, Any]:
    """Count of values below ``-_SHAPE_TOL`` and the worst one; NaN counts and ranks worst."""
    n = len(values)
    count = int((~(values >= -_SHAPE_TOL)).sum())
    worst = int(values.nan_to_num(nan=-math.inf, neginf=-math.inf, posinf=math.inf).argmin())
    return {
        "n_violations": count,
        "compliance": 1.0 - count / n,
        "worst_value": float(values[worst]),
        "worst_coords": {name: float(x) for name, x in zip(_COORD_NAMES[dim], state[worst])},
        "passed_99pct": count <= max(1, int(0.01 * n)),
        "passed_strict": count == 0,
    }


def validate_sr11_7_multi_period(
    model: Any,
    dim: int,
    *,
    periods: Sequence[int] | None = None,
    tau_slices: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    n_points: int = 512,
    margin: float = 0.05,
    include_depleted_corner: bool = True,
    pde_rms_max: float | None = 5e-3,
    seed: int = 2026,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Sweep shape constraints and the PDE residual over contract periods and time slices.

    Intended as outcomes-analysis evidence for a model validation file. The current US
    interagency guidance is SR 26-2, "Revised Guidance on Model Risk Management" (April 17,
    2026), which superseded SR 11-7, "Guidance on Model Risk Management" (April 4, 2011); the
    function keeps the historical name. The slices, tolerances and the 99% rule are choices of
    this project, not requirements of either letter.

    Every slice evaluates ``delta = V_w``, ``gamma = V_ww`` and ``va = V_a`` by autograd at
    scrambled Sobol states, separately from the forward-mode operators used in training. A
    value below ``-1e-3`` or NaN is a violation. At each interior anniversary ``t_k`` of the
    sweep the value has kinks and no classical Gamma, so only one-sided secants in ``w`` and
    ``a`` are checked there, on ``eval_value`` before the withdrawal if it takes ``side``.

    Args:
        model: model with ``contract`` and ``period_nets[str(k)](tau, w, a, *z)``. The PDE
            residual also needs ``model._residual`` of :class:`BackwardQVIPINN`, the
            anniversary check ``model.eval_value``.
        dim: state dimension (2, 4 or 5).
        periods: contract periods, default ``1, ..., n_periods``.
        tau_slices: backward times ``tau = t_k - t`` as fractions of the period length.
        n_points: Sobol states per slice.
        margin: relative margin trimmed from each edge of the state box.
        include_depleted_corner: add to every slice one with ``w`` in ``[0.01, 0.3]`` and
            ``a`` in ``[0.01, 0.25]``.
        pde_rms_max: largest acceptable RMS residual per slice; ``None`` only reports it.
        seed: seed of the Sobol scrambling.
        device: device of the evaluation, default that of the model.

    Returns:
        JSON-serializable dictionary with one record per slice in ``slices`` and
        ``anniversary_checks``, the worst case per Greek in ``summary``, and the flags

        - ``passed_99pct``: at most ``max(1, int(0.01 * n_points))`` violations per Greek and slice,
        - ``passed_strict``: no violations at all,
        - ``passed_pde_residual``: every slice within ``pde_rms_max``; ``None`` if that is
          ``None`` or a residual is not available,
        - ``passed_all_gates_99pct`` and ``passed_all_gates`` (strict): the former flags combined.
          A requested residual gate that could not be evaluated does not pass.
    """
    _validate_dim(dim)
    _check_pde_rms_max(pde_rms_max)
    nets, contract = getattr(model, "period_nets", None), getattr(model, "contract", None)
    if nets is None or contract is None:
        raise TypeError("model needs `contract` and `period_nets`")
    if getattr(model, "dim", dim) != dim:
        raise ValueError(f"model has dim={model.dim}, not {dim}")
    if n_points < 1:
        raise ValueError("n_points must be positive")
    periods = list(range(1, contract.n_periods + 1) if periods is None else map(int, periods))
    if not periods or not set(periods) <= set(range(1, contract.n_periods + 1)):
        raise ValueError(f"periods must be a nonempty subset of 1..{contract.n_periods}")
    tau_slices = [float(x) for x in tau_slices]
    if not tau_slices or not all(0.0 < x <= 1.0 for x in tau_slices):
        raise ValueError("tau_slices must be fractions of the period in (0, 1]")

    device = torch.device(device or getattr(model, "device", None) or "cpu")
    bounds = getattr(model, "bounds", None) or DomainBounds()
    residual_fn = getattr(model, "_residual", None)
    regions = ["interior"] + ["depleted_corner"] * bool(include_depleted_corner)

    def sample(region: str, sample_seed: int) -> Tensor:
        x = _sample_interior_sobol(dim, bounds, n_points, sample_seed, device, torch.float64, margin)
        if region == "depleted_corner":
            box = ((bounds.w_min, bounds.w_max), (bounds.a_min, bounds.a_max))
            for col, ((lo, hi), (c_lo, c_hi)) in enumerate(zip(box, _CORNER_BOX)):
                u = ((x[:, col] - lo) / (hi - lo) - margin) / (1.0 - 2.0 * margin)
                x[:, col] = c_lo + (c_hi - c_lo) * u
        return x

    def shape_greeks(net: Any, tau: float, state: Tensor) -> dict[str, Tensor]:
        w, a, *z = (col.detach().clone() for col in state.unbind(1))
        with torch.enable_grad():
            w.requires_grad_(), a.requires_grad_()
            value = net(torch.full_like(w, tau), w, a, *z)
            delta, va = torch.autograd.grad(value.sum(), (w, a), create_graph=True, materialize_grads=True)
            gamma = torch.zeros_like(w)
            if delta.requires_grad:
                (gamma,) = torch.autograd.grad(delta.sum(), w, materialize_grads=True)
        return {"delta": delta.detach(), "gamma": gamma.detach(), "va": va.detach()}

    def verdict(greeks: dict[str, dict[str, Any]]) -> dict[str, bool]:
        return {key: all(g[key] for g in greeks.values()) for key in ("passed_99pct", "passed_strict")}

    slices: list[dict[str, Any]] = []
    for k in periods:
        net = nets[str(k)]
        for i, fraction in enumerate(tau_slices):
            tau = fraction * contract.dt
            for j, region in enumerate(regions):
                state = sample(region, seed + 1000 * k + 10 * i + j)
                greeks = {name: _violations(x, state, dim)
                          for name, x in shape_greeks(net, tau, state).items()}
                rms = None
                if callable(residual_fn):
                    rows = torch.cat([torch.full_like(state[:, :1], tau), state], dim=1)
                    residual = residual_fn(k, net, rows, False)[0]
                    rms = float(residual.double().square().mean().sqrt())
                slices.append({
                    "period": k, "tau_fraction": fraction, "tau": tau, "t": k * contract.dt - tau,
                    "region": region, "greeks": greeks, "pde_rms": rms,
                    "passed_pde_residual": (
                        None if rms is None or pde_rms_max is None else rms <= pde_rms_max
                    ),
                    **verdict(greeks),
                })

    anniversary_checks: list[dict[str, Any]] = []
    eval_value = getattr(model, "eval_value", None)
    if callable(eval_value):
        parameters = inspect.signature(eval_value).parameters.values()
        has_side = any(q.name == "side" or q.kind == q.VAR_KEYWORD for q in parameters)
        options = {"side": "minus"} if has_side else {}
        for k in (k for k in periods if k < contract.n_periods):
            for j, region in enumerate(regions):
                state = sample(region, seed + 1000 * k + 900 + j)

                def value(col: int = 0, shift: float = 0.0) -> Tensor:
                    x = state.clone()
                    x[:, col] += shift
                    out = eval_value(k * contract.dt, x[:, 0], x[:, 1],
                                     **dict(zip(("v", "r", "mu"), x[:, 2:].unbind(1))), **options)
                    return torch.as_tensor(out, dtype=torch.float64, device=device).reshape(-1)

                with torch.no_grad():
                    center = value()
                    secants = {
                        f"{name}_{side}": sign * (value(col, sign * _SECANT_STEP) - center) / _SECANT_STEP
                        for col, name in enumerate(("delta", "va"))
                        for side, sign in (("left", -1.0), ("right", 1.0))
                    }
                greeks = {name: _violations(x, state, dim) for name, x in secants.items()}
                anniversary_checks.append({
                    "period": k, "t": k * contract.dt, "region": region,
                    "side": options.get("side", "default"), "greeks": greeks, **verdict(greeks),
                })

    records = slices + anniversary_checks
    summary: dict[str, Any] = {}
    for name in ("delta", "gamma", "va"):
        entries = [(r, g) for r in records for key, g in r["greeks"].items() if key.split("_")[0] == name]
        rank = {id(g): -math.inf if math.isnan(g["worst_value"]) else g["worst_value"] for _, g in entries}
        record, worst = min(entries, key=lambda e: rank[id(e[1])])
        summary[name] = {
            "n_violations": sum(g["n_violations"] for _, g in entries),
            "n_checks": n_points * len(entries),
            "max_violations_per_slice": max(g["n_violations"] for _, g in entries),
            "worst_value": worst["worst_value"],
            "worst_at": {"period": record["period"], "t": record["t"], "region": record["region"],
                         **worst["worst_coords"]},
        }
    rms = [r["pde_rms"] for r in slices if r["pde_rms"] is not None]
    summary["max_pde_rms"] = None if not rms else max(rms, key=lambda x: math.inf if math.isnan(x) else x)
    summary["n_slices_failing_99pct"] = sum(not r["passed_99pct"] for r in records)
    summary["n_slices_failing_strict"] = sum(not r["passed_strict"] for r in records)
    summary["n_slices_failing_pde"] = sum(r["passed_pde_residual"] is False for r in slices)

    pde = [r["passed_pde_residual"] for r in slices]
    passed_pde = None if None in pde else all(pde)
    gate = pde_rms_max is None or passed_pde is True
    flags = verdict({str(i): r for i, r in enumerate(records)})
    return {
        "dim": dim, "periods": periods, "tau_slices": tau_slices, "n_points": n_points,
        "margin": float(margin), "seed": seed, "shape_tolerance": _SHAPE_TOL,
        "pde_rms_max": None if pde_rms_max is None else float(pde_rms_max),
        "slices": slices, "anniversary_checks": anniversary_checks, "summary": summary,
        **flags, "passed_pde_residual": passed_pde,
        "passed_all_gates_99pct": flags["passed_99pct"] and gate,
        "passed_all_gates": flags["passed_strict"] and gate,
    }


def format_sr11_7_report(diag: dict[str, Any]) -> str:
    """Format the result of :func:`validate_model_pde_sr11_7` as a concise Markdown report."""
    status = "PASS" if diag.get("passed_basic_bounds", False) else "FAIL"
    lines: list[str] = [
        f"# SR 11-7 PDE Validation Report ({diag['dim']}D, t={diag['t_eval']:.4f})",
        "",
        f"- **Points evaluated**: {diag['n_points']}",
        f"- **Basic bounds check**: **{status}**",
        *([] if diag.get("pde_rms_max") is None else [
            f"- **PDE residual gate** (RMS <= {diag['pde_rms_max']:.1e}): "
            f"**{'PASS' if diag['passed_pde_residual'] else 'FAIL'}**"
        ]),
        "",
        "## PDE Residual Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| RMS Residual | `{diag['pde_residual_rms']:.3e}` |",
        f"| Relative RMS Residual | `{diag['relative_residual_rms']:.3e}` |",
        f"| Max Abs Residual | `{diag['pde_residual_max_abs']:.3e}` |",
        f"| P95 Abs Residual | `{diag['pde_residual_p95_abs']:.3e}` |",
        f"| Median Abs Residual | `{diag['pde_residual_median_abs']:.3e}` |",
        "",
        "## No-Arbitrage & Monotonicity Checks",
        "",
        "| Check / Quantile | Value |",
        "| --- | ---: |",
    ]
    checks = diag["no_arb_checks"]
    for key, label in (
        ("frac_v_nonneg", "Fraction V >= 0"),
        ("frac_delta_nonneg", "Fraction delta >= -1e-3"),
        ("frac_gamma_nonneg", "Fraction gamma >= -1e-3"),
        ("frac_va_nonneg", "Fraction V_a >= -1e-3"),
        ("value_min", "V min"),
        ("value_max", "V max"),
        ("delta_min", "delta min"),
        ("delta_max", "delta max"),
        ("gamma_min", "gamma min"),
        ("gamma_p05", "gamma p05"),
        ("gamma_p95", "gamma p95"),
    ):
        val = checks[key]
        fmt = f"{val:.4f}" if key.startswith("frac_") else f"{val:.4e}"
        lines.append(f"| {label} | `{fmt}` |")

    violations = diag.get("worst_no_arb_violations")
    if violations:
        lines.extend(
            [
                "",
                "## Worst No-Arbitrage Violations by Check",
                "",
                "A violation is a value below `-1e-3`. Coordinates locate the minimum of each check, "
                "whether or not it is a violation.",
                "",
                "| Check | Violations | Min Value | Coordinates |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for key, label in (("delta", "delta"), ("gamma", "gamma"), ("sens_a", "V_a")):
            entry = violations[key]
            coords = ", ".join(f"{name}={val:.4f}" for name, val in entry["coords"].items())
            lines.append(
                f"| {label} | {entry['n_violations']} | `{entry['min_val']:.4e}` | `{coords}` |"
            )

    lines.extend(
        [
            "",
            "## Greeks Summary",
            "",
            "| Greek | Mean | Std | P05 | P95 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, stats in diag["greeks_summary"].items():
        lines.append(
            f"| `{name}` | `{stats['mean']:.4e}` | `{stats['std']:.4e}` "
            f"| `{stats['p05']:.4e}` | `{stats['p95']:.4e}` |"
        )

    lines.extend(["", "## Top Worst-Residual Points", ""])
    if diag["worst_points"]:
        coord_keys = list(diag["worst_points"][0]["coords"].keys())
        header = "| # | " + " | ".join(coord_keys) + " | V | Residual |"
        sep = "| ---: | " + " | ".join(["---:"] * len(coord_keys)) + " | ---: | ---: |"
        lines.extend([header, sep])
        for rank, pt in enumerate(diag["worst_points"], start=1):
            c_str = " | ".join(f"`{pt['coords'][k]:.4f}`" for k in coord_keys)
            lines.append(
                f"| {rank} | {c_str} | `{pt['value']:.4e}` | `{pt['residual']:.3e}` |"
            )

    return "\n".join(lines) + "\n"

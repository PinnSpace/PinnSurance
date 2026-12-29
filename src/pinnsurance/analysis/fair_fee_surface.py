"""Single-policy PINO parameter Greeks and inverse pricing in physical units."""

import math
from typing import Any

import torch

_PARAMS = ("alpha", "g", "kappa", "x0", "rho_sv")


@torch.enable_grad()
def eval_param_sensitivities(
    pino_model, psi, *, w0=None, a0=None, v0=None, r0=None, period_k=1
) -> dict[str, float]:
    """Return V and dV_d<parameter> at the start of a one-based period.

    The parameter order is alpha, g, kappa, x0, rho_sv. Models without period
    networks must provide a differentiable eval_value accepting a flat psi.
    """
    contract = getattr(pino_model, "contract", None)
    market = getattr(pino_model, "hhw_params", None)
    if not 1 <= period_k <= getattr(contract, "n_periods", 1):
        raise ValueError("Invalid period_k")
    dt = getattr(contract, "dt", 1.0)
    nets = getattr(pino_model, "period_nets", None)
    net = nets[str(period_k)] if nets is not None else None
    p = torch.as_tensor(psi, device=getattr(pino_model, "device", "cpu"),
                        dtype=getattr(net, "dtype", torch.float64))
    if p.shape not in ((5,), (1, 5)):
        raise ValueError("Expected a single five-parameter vector")
    p = p.detach().reshape(5).requires_grad_()
    defaults = (getattr(contract, "w0", 1.), getattr(contract, "a0_norm", 1.),
                getattr(market, "v0", .04), getattr(market, "r0", .03))
    state = p.new_tensor([dt] + [d if z is None else z for z, d in
                                 zip((w0, a0, v0, r0), defaults)]).view(1, 5)
    raw = dict(zip(("tau", "w", "a", "v", "r"), state.unbind(1)))
    extra_grad = torch.zeros_like(p)
    if net is None:
        value = pino_model.eval_value((period_k - 1) * dt, *state[:, 1:].unbind(1), p)
        if not isinstance(value, torch.Tensor) or not value.requires_grad:
            raise ValueError("eval_value must return a tensor differentiable with respect to psi")
    else:
        # The public inference wrapper detaches psi. Mirror its state and tail handling.
        clamp = getattr(pino_model, "_clamp_state", None)
        cols = clamp(raw) if clamp else state.unbind(1)
        params = p[None, :]
        forward_mode = hasattr(net, "correction_from_x") and hasattr(net, "baseline")
        if forward_mode:
            import fltorch as fl

            x = torch.cat((torch.stack(cols, 1), params), 1)
            # A zero diffusion keeps the full Jacobian without needing a PDE operator.
            with torch.no_grad():
                corr = fl.forward_operator(net.correction_from_x, x, A=x.new_zeros(1),
                                           dims=[0], grad=True)
            value = net.baseline(*cols, params) + corr.value
            extra_grad = corr.grad.reshape(-1, 10)[0, 5:]
        else:
            value = net(*cols, params)
        if hasattr(pino_model, "_tail"):
            slope, excess = pino_model._tail(period_k, raw["tau"], raw["w"], params)
            value = value + slope * excess
        if forward_mode and cols[1].item() <= 1e-7 and cols[2].item() <= 1e-7:
            value = torch.zeros_like(value)
            extra_grad = torch.zeros_like(p)

    value = value.reshape(())
    grad = extra_grad
    if value.requires_grad:
        base_grad, = torch.autograd.grad(value, p, allow_unused=net is not None)
        if base_grad is not None:
            grad = grad + base_grad
    return {"V": value.item(), **{f"dV_d{k}": z for k, z in zip(_PARAMS, grad.tolist())}}


def solve_fair_fee_newton(
    pino_model, g, kappa, x0, rho_sv, *, target_value=1.0, alpha_bounds=None,
    tol=1e-9, max_iter=20, w0=None, a0=None, v0=None, r0=None, period_k=1,
) -> dict[str, Any]:
    """Solve V = target_value with a bracketed Newton iteration.

    Without a sign change return the closer endpoint as unconverged. IFT
    derivatives are keyed by parameter and omitted for failed or singular roots.
    Iterations count interior evaluations, excluding the two bracket endpoints.
    """
    if alpha_bounds is None:
        alpha_bounds = getattr(getattr(pino_model, "param_ranges", None), "alpha", (0., .1))
    lo, hi = map(float, alpha_bounds)
    if not (lo < hi and tol > 0 and max_iter >= 1 and
            all(map(math.isfinite, (lo, hi, tol, target_value)))):
        raise ValueError("Expected finite increasing bounds, finite target and positive tol/max_iter")

    def evaluate(alpha):
        s = eval_param_sensitivities(
            pino_model, [alpha, g, kappa, x0, rho_sv],
            w0=w0, a0=a0, v0=v0, r0=r0, period_k=period_k,
        )
        residual = s["V"] - target_value
        if not math.isfinite(residual):
            raise ValueError("Non-finite PINO value")
        return residual, s

    def result(alpha, residual, s, iterations):
        slope = s["dV_dalpha"]
        converged = abs(residual) <= tol
        ift = {}
        if converged and math.isfinite(slope) and slope != 0:
            ift = {k: -s[f"dV_d{k}"] / slope for k in _PARAMS[1:]}
        return dict(alpha_star=alpha, value_at_alpha=s["V"], dV_dalpha=slope,
                    iterations=iterations, converged=converged, ift_sensitivities=ift)

    left, sl = evaluate(lo)
    right, sr = evaluate(hi)
    if min(abs(left), abs(right)) <= tol or (left > 0) == (right > 0):
        return result(lo, left, sl, 0) if abs(left) <= abs(right) else result(hi, right, sr, 0)

    alpha = (lo + hi) / 2
    for i in range(1, max_iter + 1):
        f, s = evaluate(alpha)
        if abs(f) <= tol or i == max_iter:
            return result(alpha, f, s, i)
        if (left > 0) == (f > 0):
            lo, left = alpha, f
        else:
            hi = alpha
        slope = s["dV_dalpha"]
        candidate = alpha - f / slope if slope and math.isfinite(slope) else math.nan
        alpha = candidate if lo < candidate < hi else (lo + hi) / 2


def compute_fair_fee_frontier(
    pino_model, g_grid, x0_grid, *, kappa=0.10, rho_sv=-0.7,
    w0=None, a0=None, v0=None, r0=None, period_k=1,
    target_value=1.0, alpha_bounds=None, tol=1e-9, max_iter=20,
) -> dict[str, Any]:
    """Evaluate the Cartesian grid in guarantee-major order, retaining solver diagnostics."""
    gs, ages = list(map(float, g_grid)), list(map(float, x0_grid))
    options = dict(w0=w0, a0=a0, v0=v0, r0=r0, period_k=period_k,
                   target_value=target_value, alpha_bounds=alpha_bounds, tol=tol, max_iter=max_iter)
    rows = [dict(g=g, x0=x, **solve_fair_fee_newton(pino_model, g, kappa, x, rho_sv, **options))
            for g in gs for x in ages]
    return dict(g_grid=gs, x0_grid=ages, kappa=kappa, rho_sv=rho_sv, rows=rows)


def format_fair_fee_markdown(report) -> str:
    """Display annual fees in basis points and local fee derivatives in decimal units."""
    lines = ["## Fair fee frontier", "",
             f"Penalty {report['kappa']:.2%}, correlation {report['rho_sv']:g}", "",
             "| Guarantee | Age | Fee (bp) | Value | Iterations | Converged | dα/dg | dα/dκ | dα/dx₀ | dα/dρ |",
             "|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|"]
    for row in report["rows"]:
        ift = row["ift_sensitivities"]
        derivatives = " | ".join(f"{ift[k]:.6g}" if k in ift else "—" for k in _PARAMS[1:])
        lines.append(f"| {row['g']:.2%} | {row['x0']:g} | {row['alpha_star'] * 1e4:.4f} | "
                     f"{row['value_at_alpha']:.9f} | {row['iterations']} | "
                     f"{'yes' if row['converged'] else 'no'} | {derivatives} |")
    return "\n".join(lines)

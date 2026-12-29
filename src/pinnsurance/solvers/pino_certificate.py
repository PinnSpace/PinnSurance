"""Pointwise primal/dual certificates for four-factor parametric GMWB operators."""
from __future__ import annotations

from dataclasses import replace
from statistics import fmean
from typing import Any

import torch

from pinnsurance.specs import DomainBounds, GMWBContract, HestonHWParams
from .dual_bounds import _callable_accepts, compute_dual_upper_bound, summarize_primal_dual_gap
from .lsm import ControlRandomizedLSM, evaluate_policy_oos

__all__ = [
    "FixedParamPINOAdapter", "certify_pino_contract", "certify_pino_lhs_suite",
    "format_pino_certificate_markdown",
]


def _vector(psi):
    x = torch.as_tensor(psi, dtype=torch.float64).detach()
    if x.shape != (5,) or not torch.isfinite(x).all():
        raise ValueError("Expected finite psi = (alpha, g, kappa, x0, rho_sv)")
    return x


class FixedParamPINOAdapter:
    """Bind one physical parameter vector without exposing the operator's networks."""

    def __init__(self, pino_model, psi, contract_i, hhw_i, *, bounds=None, device=None,
                 refine_steps: int = 0):
        self.pino_model = pino_model
        self.contract = contract_i
        self.hhw_params = hhw_i
        self.bounds = bounds or getattr(pino_model, "bounds", None) or DomainBounds()
        self.device = torch.device(device or getattr(pino_model, "device", None) or "cpu")
        self.psi = _vector(psi).to(self.device, copy=True)
        self._psi_np = self.psi.cpu().numpy().copy()
        self.mortality_age_x0 = float(self.psi[3])
        self._value_fn = pino_model.eval_value
        self._greek_fn = pino_model.eval_value_and_greeks
        self._value_side = _callable_accepts(self._value_fn, "side")
        self._greek_side = _callable_accepts(self._greek_fn, "side")
        self._split_time = hasattr(pino_model, "_split_time")
        factory = getattr(pino_model, "policy_fn_for_params", None)
        policy = factory if callable(factory) else getattr(pino_model, "policy_fn", None)
        opts = {"refine_steps": refine_steps} if _callable_accepts(policy, "refine_steps") else {}
        if callable(factory):
            self._policy = factory(self.psi, **opts)
        else:
            self._policy = lambda k, w, a, v, r: policy(k, w, a, v, r, psi=self.psi, **opts)

    @torch.no_grad()
    def _minus_value(self, t, w, a, v, r, psi):
        """Use the preceding network at tau=0, including in mixed-date batches."""
        model, c = self.pino_model, self.contract
        state, params, restore = model._ingest(t, w, a, v, r, psi)
        times = state.pop("t")
        periods, tau = model._split_time(times)
        k = (times / c.dt).round().long()
        edge = (k > 0) & (k < c.n_periods) & ((times - k * c.dt).abs() <= 1e-6 * c.maturity)
        periods = torch.where(edge, k, periods)
        state["tau"] = tau.masked_fill(edge, 0.)
        out = torch.empty_like(times)
        for period in periods.unique().tolist():
            rows = periods == period
            part = {key: col[rows] for key, col in state.items()}
            if period <= c.n_periods:
                out[rows] = model._value_period(period, part, params[rows])
            else:
                out[rows] = self._value_fn(times[rows], part["w"], part["a"], part["v"],
                                            part["r"], psi=params[rows])
        return restore(out)

    def _evaluate(self, fn, accepts_side, t, w, a, v, r, side):
        if side not in ("minus", "plus"):
            raise ValueError("side must be 'minus' or 'plus'")
        tensor_input = any(isinstance(z, torch.Tensor) for z in (t, w, a, v, r))
        psi = self.psi if tensor_input else self._psi_np
        options = {"side": side} if accepts_side else {}
        if side == "minus" and not accepts_side and self._split_time:
            if fn is self._value_fn and all(hasattr(self.pino_model, name) for name in
                                            ("period_nets", "_value_period", "_ingest")):
                return self._minus_value(t, w, a, v, r, psi)
            # Native PINOs round dates within 1e-6*T to the next period.
            # Approach interior anniversaries from the left, preserving terminal payoff.
            c = self.contract
            times = torch.as_tensor(t, device=self.device, dtype=torch.float64)
            k = (times / c.dt).round()
            tol = 1e-6 * c.maturity
            edge = (k > 0) & (k < c.n_periods) & ((times - k * c.dt).abs() <= tol)
            t = torch.where(edge, k * c.dt - 2 * tol, times)
            if not tensor_input:
                t = t.item() if t.ndim == 0 else t.cpu().numpy()
        return fn(t, w, a, v, r, psi=psi, **options)

    def eval_value(self, t, w, a, v, r, side="plus"):
        return self._evaluate(self._value_fn, self._value_side, t, w, a, v, r, side)

    @torch.enable_grad()
    def eval_value_and_greeks(self, t, w, a, v, r, side="plus"):
        return self._evaluate(self._greek_fn, self._greek_side, t, w, a, v, r, side)

    def policy_fn(self, k, w, a, v=None, r=None, mu=None):
        return self._policy(k, w, a, v, r)

    @torch.no_grad()
    def price_at_inception(self) -> float:
        c, p = self.contract, self.hhw_params
        return float(self.eval_value(0., self.psi.new_tensor(c.w0), self.psi.new_tensor(c.a0_norm),
                                     self.psi.new_tensor(p.v0), self.psi.new_tensor(p.r0)))


def certify_pino_contract(
    pino_model, psi, *, base_contract=None, base_hhw=None, bounds=None, n_oos=20_000,
    n_outer=64, n_w=41, n_a=17, substeps_per_year=24, run_lsm=True,
    lsm_n_reg=15_000, seed=2026, device=None, refine_steps: int = 0,
    outer_chunk: int = 8, val_batch_size: int = 65536,
) -> dict[str, Any]:
    """Estimate a pointwise 95% bracket, excluding grid and time discretization error.

    The lower endpoint always uses the PINO policy. LSM shares its OOS draws for
    comparison only. Independent dual paths allow combining the two SEs in quadrature.
    """
    params = _vector(psi).tolist()
    alpha, g, penalty, age, rho = params
    contract = replace(base_contract or getattr(pino_model, "contract", None) or GMWBContract(),
                       fee_rate=alpha, guaranteed_rate=g, surrender_penalty=penalty)
    hhw = replace(base_hhw or getattr(pino_model, "hhw_params", None) or HestonHWParams(),
                  mortality_age_x0=age, rho_sv=rho)
    adapter = FixedParamPINOAdapter(pino_model, params, contract, hhw, bounds=bounds,
                                    device=device, refine_steps=refine_steps)
    point = adapter.price_at_inception()
    specs = dict(dim=4, contract=contract, params=hhw, device=adapter.device, mortality_age_x0=age)
    oos = dict(**specs, n_paths=n_oos, substeps_per_year=substeps_per_year, seed=seed,
               control_variate=True, antithetic=n_oos % 2 == 0)
    lower = evaluate_policy_oos(adapter.policy_fn, **oos)
    dual = compute_dual_upper_bound(
        adapter, dim=4, method="ito", n_inner=0, antithetic=True, n_outer=n_outer,
        n_w=n_w, n_a=n_a, substeps_per_year=substeps_per_year, seed=seed + 1,
        device=adapter.device, outer_chunk=outer_chunk, val_batch_size=val_batch_size,
    )
    summary = summarize_primal_dual_gap(lower["price"], lower["std_err"],
                                        dual["upper_bound"], dual["std_err"], point)
    lsm_oos = None
    if run_lsm:
        lsm = ControlRandomizedLSM(**specs, bounds=adapter.bounds)
        lsm.fit(n_reg=lsm_n_reg, conditioned_basis=True, seed=seed + 2,
                substeps_per_year=substeps_per_year)
        lsm_oos = evaluate_policy_oos(lsm.policy_fn, **oos)
    lo, hi = summary["ci95_interval"]
    return {
        "psi": params, "pino_point": point, "pino_oos": lower, "lsm_oos": lsm_oos,
        "lb_mean": lower["price"], "lb_se": lower["std_err"], "lb_95": lo,
        "ub_mean": dual["upper_bound"], "ub_se": dual["std_err"], "ub_95": hi,
        "gap_bps": summary["duality_gap_bps"], "gap_se": summary["gap_se_bps"] / 1e4,
        "gap_se_bps": summary["gap_se_bps"], "point_in_interval": summary["point_in_interval"],
        "dual_method_used": dual["method_used"], "n_inner": dual["n_inner"],
        "variance_reduction_factor": lower["variance_reduction_factor"],
        "pino_minus_lsm_policy_bps": (
            None if lsm_oos is None else 1e4 * (lower["price"] - lsm_oos["price"])
        ),
    }


def certify_pino_lhs_suite(pino_model, psi_matrix, *, seed=2026, **kwargs) -> dict[str, Any]:
    """Certify each supplied LHS row in order with distinct random streams."""
    matrix = torch.as_tensor(psi_matrix, dtype=torch.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 5 or not len(matrix):
        raise ValueError("Expected nonempty psi_matrix of shape (n, 5)")
    rows = [certify_pino_contract(pino_model, psi, seed=seed + 3 * i, **kwargs)
            for i, psi in enumerate(matrix)]
    return {
        "rows": rows, "n_contracts": len(rows),
        "mean_gap_bps": fmean(row["gap_bps"] for row in rows),
        "point_in_interval_rate": fmean(row["point_in_interval"] for row in rows),
    }


def format_pino_certificate_markdown(report) -> str:
    """Render a single certificate or an ordered LHS suite."""
    rows = report.get("rows", [report])
    lines = [
        "## PINO primal–dual certificate", "",
        "| # | ψ (α, g, κ, age, ρ) | Point | Policy LB | Dual UB | 95% interval | "
        "Gap (bps) | Inside | PINO − LSM (bps) | Method |",
        "|---:|:---|---:|---:|---:|:---|---:|:---:|---:|:---|",
    ]
    for i, row in enumerate(rows, 1):
        diff = row["pino_minus_lsm_policy_bps"]
        advantage = "—" if diff is None else f"{diff:+.2f}"
        psi = ", ".join(f"{x:.5g}" for x in row["psi"])
        lines.append(
            f"| {i} | {psi} | {row['pino_point']:.6f} | {row['lb_mean']:.6f} | "
            f"{row['ub_mean']:.6f} | [{row['lb_95']:.6f}, {row['ub_95']:.6f}] | "
            f"{row['gap_bps']:.2f} | {'Yes' if row['point_in_interval'] else 'No'} | "
            f"{advantage} | {row['dual_method_used']} |"
        )
    lines.extend(["", "Intervals are pointwise and cover sampling uncertainty only."])
    return "\n".join(lines) + "\n"

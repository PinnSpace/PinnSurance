"""Anniversary exercise boundaries in normalized wealth and benefit units."""

from inspect import signature
from typing import Any

import numpy as np
import torch

from pinnsurance.specs import build_candidate_withdrawals, surrender_payoff, withdrawal_cashflow


def _grid(x, name):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return x


class _Anniversary:
    def __init__(self, model, k, v, r, mu, psi):
        c = model.contract
        if not isinstance(k, (int, np.integer)) or not 1 <= k < c.n_periods:
            raise ValueError("k must be an interior anniversary")
        self.value = model.eval_value
        self.t = k * c.dt
        self.g, self.penalty = c.g_step, c.surrender_penalty
        params = signature(self.value).parameters
        self.kw = {key: x for key, x in dict(v=v, r=r, mu=mu, side="plus").items()
                   if key in params}
        self.neural = hasattr(model, "period_nets") or hasattr(model, "_value_fn")
        if psi is None and "psi" in params and hasattr(model, "param_ranges"):
            p = model.hhw_params
            age = p.mortality_age_x0
            psi = [c.fee_rate, c.guaranteed_rate, c.surrender_penalty,
                   np.mean(model.param_ranges.x0) if age is None else age, p.rho_sv]
        if psi is not None:
            if "psi" not in params:
                raise ValueError("psi requires a parametric solver")
            psi = np.asarray(psi, dtype=float).reshape(5)
            self.kw["psi"] = psi
            self.g, self.penalty = psi[1] * c.dt, psi[2]

    def optimize(self, w, a, steps=6):
        """Return best withdrawal and surrender minus the continuation envelope."""
        w, a = np.broadcast_arrays(w, a)
        shape = w.shape
        w, a = w.ravel(), a.ravel()
        gamma, gap = np.empty_like(w), np.empty_like(w)
        for i in range(0, w.size, 1024):
            s = slice(i, i + 1024)
            gamma[s], gap[s] = self._batch(w[s], a[s], steps)
        return gamma.reshape(shape), gap.reshape(shape)

    def _batch(self, w, a, steps):
        def objective(x):
            wp = np.maximum(w[:, None] - x, 0).ravel()
            ap = (a[:, None] - x).ravel()
            post = self.value(self.t, wp, ap, **self.kw)
            if isinstance(post, torch.Tensor):
                post = post.detach().cpu().numpy()
            post = np.asarray(post).reshape(-1)
            if self.neural:
                post = np.where((wp <= 1e-7) & (ap <= 1e-7), 0., post)
            return withdrawal_cashflow(x, self.g, self.penalty) + post.reshape(x.shape)

        # Match FD.policy_fn before local refinement. Keep kink optima on ties.
        grid = build_candidate_withdrawals(w, a, self.g, n_grid=51)
        rows = np.arange(w.size)
        values = objective(grid)
        idx = values.argmax(axis=1)
        best, gamma = values[rows, idx], grid[rows, idx]
        if steps:
            lo = np.where(grid < gamma[:, None], grid, 0.).max(axis=1)
            hi = np.where(grid > gamma[:, None], grid, a[:, None]).min(axis=1)
            for _ in range(steps):
                left, right = (lo + gamma) / 2, (gamma + hi) / 2
                vl, vr = objective(np.column_stack((left, right))).T
                move_l = (vl > best) & (vl >= vr)
                move_r = (vr > best) & (vr > vl)
                lo = np.where(move_l, lo, np.where(move_r, gamma, left))
                hi = np.where(move_r, hi, np.where(move_l, gamma, right))
                gamma = np.where(move_l, left, np.where(move_r, right, gamma))
                best = np.maximum(best, np.maximum(vl, vr))
        return gamma, surrender_payoff(w, a, self.g, self.penalty) - best


def extract_surrender_boundary(model, k, a_grid, *, v=None, r=None, mu=None, psi=None,
                               w_min=0.05, w_max=4.0, n_scan=65, tol=1e-5) -> dict[str, np.ndarray]:
    """First entry into strict surrender along increasing wealth, for fixed factors.

    Return one w_surr and signed residual (surrender minus optimal continuation)
    per a_grid entry. Missing brackets are NaN. Precision refers to the numerical
    envelope with six local withdrawal refinements, subject to solver precision.
    """
    if not (0 <= w_min < w_max and n_scan >= 2 and tol > 0):
        raise ValueError("invalid wealth scan or tolerance")
    a = _grid(a_grid, "a_grid")
    op = _Anniversary(model, k, v, r, mu, psi)
    scan = np.linspace(w_min, w_max, n_scan)
    _, gap = op.optimize(scan, a[:, None])
    # Ignore roundoff on intervals of indifference (e.g. exhausted benefits).
    take = gap > 1e-12
    entry = ~take[:, :-1] & take[:, 1:]
    found = entry.any(axis=1)
    root = np.full_like(a, np.nan)
    residual = root.copy()
    if found.any():
        idx = entry[found].argmax(axis=1)
        lo, hi = scan[idx], scan[idx + 1]
        steps = max(20, int(np.ceil(np.log2((scan[1] - scan[0]) / tol))))
        for _ in range(steps):
            mid = (lo + hi) / 2
            _, diff = op.optimize(mid, a[found])
            right = diff > 1e-12
            lo, hi = np.where(right, lo, mid), np.where(right, mid, hi)
        root[found] = (lo + hi) / 2
        _, residual[found] = op.optimize(root[found], a[found])
    return dict(a_grid=a, w_surr=root, residual=residual, found=found)


def extract_withdrawal_regime_map(model, k, w_grid, a_grid, *, v=None, r=None, mu=None,
                                  psi=None, refine_steps=6) -> dict[str, np.ndarray]:
    """Return (wealth, benefit) arrays of gamma_star and regime_code.

    Codes 0..3 mean hold, positive up to G, excess, and surrender respectively.
    Boundaries are the minimum sampled wealth in each named regime per benefit
    (NaN if absent). Zero refinement uses the FD policy candidate set exactly.
    """
    if not isinstance(refine_steps, (int, np.integer)) or refine_steps < 0:
        raise ValueError("refine_steps must be a nonnegative integer")
    w, a = _grid(w_grid, "w_grid"), _grid(a_grid, "a_grid")
    op = _Anniversary(model, k, v, r, mu, psi)
    gamma, gap = op.optimize(w[:, None], a, refine_steps)
    take = (gap > 1e-6) & (w[:, None] > 1e-6) if op.neural else gap > 1e-12
    code = np.select([take, gamma > op.g + 1e-8, gamma > 1e-8], [3, 2, 1], 0)

    def boundary(regime):
        first = np.where(code == regime, w[:, None], np.inf).min(axis=0)
        return np.where(np.isfinite(first), first, np.nan)

    return dict(w_grid=w, a_grid=a, gamma_star=np.where(take, 0., gamma),
                regime_code=code, hold_boundary=boundary(0), excess_boundary=boundary(2))


def analyze_stochastic_boundary_shift(model, k, a_val, v_values, r_values, *, psi=None,
                                      w_min=0.05, w_max=4.0, n_scan=65, tol=1e-5, mu=None) -> dict[str, Any]:
    """Boundary and finite differences per unit variance and rate, axes (v, r).

    Use increasing factor grids. A singleton axis has undefined derivative.
    """
    v, r = _grid(v_values, "v_values"), _grid(r_values, "r_values")
    if np.any(np.diff(v) <= 0) or np.any(np.diff(r) <= 0):
        raise ValueError("factor grids must be strictly increasing")
    roots = np.empty((v.size, r.size))
    for i, j in np.ndindex(roots.shape):
        result = extract_surrender_boundary(
            model, k, [a_val], v=v[i], r=r[j], psi=psi, mu=mu,
            w_min=w_min, w_max=w_max, n_scan=n_scan, tol=tol,
        )
        roots[i, j] = result["w_surr"][0]

    def derivative(x, axis):
        if x.size == 1:
            return np.full_like(roots, np.nan)
        d = np.gradient(roots, x, axis=axis, edge_order=min(2, x.size - 1))
        return np.where(np.isfinite(roots), d, np.nan)

    return dict(v_values=v, r_values=r, w_surr=roots,
                dw_dv=derivative(v, 0), dw_dr=derivative(r, 1))

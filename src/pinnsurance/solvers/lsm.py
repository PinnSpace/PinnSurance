"""Control-Randomized Longstaff-Schwartz (LSM) solver and strict OOS policy evaluator.

Supports 2D Black-Scholes, 4D Heston + Hull-White (with optional deterministic Gompertz
mortality), and 5D Heston + Hull-White + CIR stochastic mortality.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch

from pinnsurance.sim.paths import simulate_one_period
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    build_candidate_withdrawals,
    get_device,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)


PolicyFn = Callable[..., tuple[Any, Any]]


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return get_device()
    return torch.device(device)


def build_basis(
    w: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor | None,
    r: torch.Tensor | None,
    mu: torch.Tensor | None,
    dim: int,
    g_step: float,
    terminal_penalty: float | None = None,
) -> torch.Tensor:
    """Build polynomial + kink + smooth-ridge regression basis for Control-Randomized LSM.

    Features (scaled for numerical conditioning):
        2D (26): polynomial degree <= 3 in (w, a), kinks max(a-w,0), max(w-a,0), max(a-g,0),
                 plus smooth ATM-ridge, exponential moneyness decay, and wealth knots that
                 eliminate Runge oscillation around the guarantee kink.
        4D (+12 = 38): v, v^2, w*v, a*v, r, r^2, w*r, a*r, v*r plus ATM/ITM v, r interactions.
        5D (+7 = 45): mu, mu^2, w*mu, a*mu, v*mu, r*mu plus ITM mu interaction.
    """
    ws = w * 0.5
    as_ = a
    ones = torch.ones_like(ws)
    w2 = ws * ws
    a2 = as_ * as_
    wa = ws * as_

    diff_aw = a - w
    kink_aw = torch.clamp(diff_aw, min=0.0)
    kink_wa = torch.clamp(-diff_aw, min=0.0)
    kink_ag = torch.clamp(a - float(g_step), min=0.0)

    atm_tight = torch.sqrt(diff_aw * diff_aw + 0.04)
    atm_wide = torch.sqrt(diff_aw * diff_aw + 0.25)
    exp_otm = torch.exp(-2.0 * kink_wa)
    exp_itm = torch.exp(-2.0 * kink_aw)

    cols = [
        ones,
        ws,
        as_,
        w2,
        a2,
        wa,
        w2 * ws,
        w2 * as_,
        ws * a2,
        a2 * as_,
        kink_aw,
        kink_wa * 0.5,
        kink_ag,
        atm_tight,
        atm_wide,
        kink_aw * as_,
        kink_aw * kink_aw,
        as_ * exp_otm,
        exp_otm,
        as_ * exp_itm,
        kink_ag * exp_otm,
        kink_ag * kink_aw,
        torch.clamp(w - 0.5, min=0.0),
        torch.clamp(w - 1.0, min=0.0),
        torch.clamp(w - 1.5, min=0.0),
        torch.clamp(w - 2.0, min=0.0),
    ]

    if terminal_penalty is not None:
        # (w-a)+ is already spanned by w, a and (a-w)+. Replace it with
        # the hinge at the actual net maturity guarantee K(a).
        cols[11] = (w - withdrawal_cashflow(a, g_step, terminal_penalty)).clamp_min(0.0) * 0.5

    if dim >= 4:
        if v is None or r is None:
            raise ValueError(f"dim={dim} requires non-None v and r tensors.")
        vs = (v - 0.04) * 20.0
        rs = (r - 0.03) * (1.0 / 0.03)
        cols.extend(
            [
                vs,
                vs * vs,
                ws * vs,
                as_ * vs,
                rs,
                rs * rs,
                ws * rs,
                as_ * rs,
                vs * rs,
                atm_tight * vs,
                kink_aw * vs,
                kink_aw * rs,
            ]
        )
        if dim == 5:
            if mu is None:
                raise ValueError("dim=5 requires non-None mu tensor.")
            ms = (mu - 0.01) * 100.0
            cols.extend(
                [
                    ms,
                    ms * ms,
                    ws * ms,
                    as_ * ms,
                    vs * ms,
                    rs * ms,
                    kink_aw * ms,
                ]
            )
    elif dim != 2:
        raise ValueError(f"Unsupported dim={dim}; expected one of (2, 4, 5).")

    return torch.stack(cols, dim=-1)


def _solve_ridge(
    x: torch.Tensor,
    y: torch.Tensor,
    ridge_alpha: float,
    adaptive: bool = False,
) -> torch.Tensor:
    """Solve unpenalized-intercept Ridge normal equations ``(X^T X + reg) beta = X^T y`` in float64."""
    x64 = x.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)
    n_features = x64.shape[1]
    xtx = x64.T @ x64
    xty = x64.T @ y64

    reg = torch.full((n_features,), float(ridge_alpha), dtype=torch.float64, device=x64.device)
    if adaptive:
        # Ridge on RMS-normalized columns, with a floor for inactive factors.
        reg *= (xtx.diagonal() / x64.shape[0]).clamp_min(1e-4)
    reg[0] = 0.0
    xtx = xtx + torch.diag(reg)

    try:
        beta = torch.linalg.solve(xtx, xty)
    except RuntimeError:
        beta = torch.linalg.lstsq(xtx, xty.unsqueeze(-1)).solution.squeeze(-1)
    return beta.to(dtype=x.dtype)


def static_guaranteed_policy_fn(contract: GMWBContract) -> PolicyFn:
    """Return a static policy withdrawing ``min(G, a)`` at every anniversary with no surrender."""
    g_step = float(contract.g_step)

    def _policy(
        k: int,
        w: np.ndarray | torch.Tensor,
        a: np.ndarray | torch.Tensor,
        v: np.ndarray | torch.Tensor | None = None,
        r: np.ndarray | torch.Tensor | None = None,
        mu: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
        del k, w, v, r, mu
        if isinstance(a, torch.Tensor):
            gamma = torch.clamp(a, min=0.0, max=g_step)
            is_surr = torch.zeros_like(gamma, dtype=torch.bool)
            return gamma, is_surr
        a_np = np.asarray(a, dtype=np.float64)
        gamma_np = np.clip(a_np, 0.0, g_step)
        is_surr_np = np.zeros(gamma_np.shape, dtype=bool)
        return gamma_np, is_surr_np

    return _policy


class ControlRandomizedLSM:
    """Control-Randomized Longstaff-Schwartz solver for discrete-withdrawal GMWB contracts.

    Indexing convention:
        ``continuation_models[k]`` (for ``k = 1, ..., M``) approximates the post-anniversary
        continuation value ``V(t_{k-1}^+, w, a, z)``. In particular:
            - ``continuation_models[1]`` approximates inception value ``V(0, w, a, z)``.
            - At anniversary ``t_k`` (``k = 1, ..., M - 1``), optimal withdrawal/surrender uses
              ``continuation_models[k + 1]`` (= ``V(t_k^+, ...)``).
    """

    def __init__(
        self,
        dim: int,
        contract: GMWBContract,
        params: BlackScholesParams | HestonHWParams,
        mortality_params: MortalityParams | None = None,
        bounds: DomainBounds | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        mortality_age_x0: float | None = None,
    ) -> None:
        if dim not in (2, 4, 5):
            raise ValueError(f"Unsupported dim={dim}; expected one of (2, 4, 5).")
        if dim == 2 and not isinstance(params, BlackScholesParams):
            raise TypeError(f"dim=2 requires BlackScholesParams, got {type(params).__name__}.")
        if dim in (4, 5) and not isinstance(params, HestonHWParams):
            raise TypeError(f"dim={dim} requires HestonHWParams, got {type(params).__name__}.")

        self.dim = dim
        self.contract = contract
        self.params = params
        self.mortality_params = mortality_params if (dim == 5 and mortality_params is not None) else (
            MortalityParams() if dim == 5 else None
        )
        self.bounds = bounds if bounds is not None else DomainBounds()
        self.device = _resolve_device(device)
        self.dtype = dtype
        self.mortality_age_x0 = (
            float(mortality_age_x0)
            if mortality_age_x0 is not None
            else (
                float(params.mortality_age_x0)
                if (dim == 4 and isinstance(params, HestonHWParams) and params.mortality_age_x0 is not None)
                else None
            )
        )

        # Fitted weights indexed 1..M (index 0 unused)
        self.continuation_models: dict[int, torch.Tensor] = {}
        self.n_gamma_: int = 41
        self.w_cap_: float = min(3.5, self.bounds.w_max - 0.25)
        self.fit_info_: dict[str, Any] = {}
        self.conditioned_basis_ = False

    def _basis(self, w, a, v, r, mu) -> torch.Tensor:
        penalty = self.contract.surrender_penalty if self.conditioned_basis_ else None
        return build_basis(w, a, v, r, mu, self.dim, self.contract.g_step, penalty)

    def _is_v_active(self) -> bool:
        if self.dim < 4:
            return False
        assert isinstance(self.params, HestonHWParams)
        return abs(self.params.xi) > 1e-12 or abs(self.params.kappa_v) > 1e-12

    def _is_r_active(self) -> bool:
        if self.dim < 4:
            return False
        assert isinstance(self.params, HestonHWParams)
        return abs(self.params.sigma_r) > 1e-12 or abs(self.params.kappa_r) > 1e-12

    def _is_mu_active(self) -> bool:
        if self.dim != 5 or self.mortality_params is None:
            return False
        return (
            abs(self.mortality_params.sigma_mu) > 1e-12
            or abs(self.mortality_params.kappa_mu) > 1e-12
        )

    @torch.no_grad()
    def _sample_wa(self, n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample randomized (w, a) states with coverage across core, tails, and boundary edges."""
        dev = self.device
        dt = self.dtype
        w_max = float(self.bounds.w_max)
        a_max = float(self.bounds.a_max)

        n_core = int(0.50 * n)
        n_tail = int(0.25 * n)
        n_w0 = int(0.10 * n)
        n_a0 = int(0.10 * n)
        n_a1 = n - (n_core + n_tail + n_w0 + n_a0)

        w_parts = [
            torch.rand(n_core, device=dev, dtype=dt, generator=gen) * min(2.2, w_max),
            torch.rand(n_tail, device=dev, dtype=dt, generator=gen) * w_max,
            torch.zeros(n_w0, device=dev, dtype=dt),
            torch.rand(n_a0, device=dev, dtype=dt, generator=gen) * min(3.5, w_max),
            torch.rand(n_a1, device=dev, dtype=dt, generator=gen) * min(3.0, w_max),
        ]
        a_parts = [
            torch.rand(n_core, device=dev, dtype=dt, generator=gen) * a_max,
            torch.rand(n_tail, device=dev, dtype=dt, generator=gen) * a_max,
            torch.rand(n_w0, device=dev, dtype=dt, generator=gen) * a_max,
            torch.zeros(n_a0, device=dev, dtype=dt),
            torch.full((n_a1,), a_max, device=dev, dtype=dt),
        ]
        w = torch.cat(w_parts, dim=0)
        a = torch.cat(a_parts, dim=0)

        perm = torch.randperm(n, device=dev, generator=gen)
        return w[perm], a[perm]

    @torch.no_grad()
    def _sample_exogenous_by_period(
        self,
        n_reg: int,
        substeps_per_year: int,
        gen: torch.Generator,
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None], list[torch.Tensor | None]]:
        """Generate exogenous (v, r, mu) training samples at t_0, t_1, ..., t_{M-1}."""
        m = self.contract.n_periods
        if self.dim == 2:
            return [None] * m, [None] * m, [None] * m

        assert isinstance(self.params, HestonHWParams)
        dev = self.device
        dt = self.dtype
        v_active = self._is_v_active()
        r_active = self._is_r_active()
        mu_active = self._is_mu_active()

        v_cur = torch.full((n_reg,), float(self.params.v0), device=dev, dtype=dt)
        r_cur = torch.full((n_reg,), float(self.params.r0), device=dev, dtype=dt)
        mu_cur = (
            torch.full((n_reg,), float(self.mortality_params.mu0), device=dev, dtype=dt)
            if (self.dim == 5 and self.mortality_params is not None)
            else None
        )
        w_dummy = torch.ones((n_reg,), device=dev, dtype=dt)
        a_dummy = torch.ones((n_reg,), device=dev, dtype=dt)
        n_sub = max(1, int(round(substeps_per_year * self.contract.dt)))

        v_list: list[torch.Tensor | None] = []
        r_list: list[torch.Tensor | None] = []
        mu_list: list[torch.Tensor | None] = []

        n_broad_k0 = int(0.35 * n_reg)
        n_broad_later = int(0.20 * n_reg)

        for idx in range(m):
            v_k = v_cur.clone()
            r_k = r_cur.clone()
            mu_k = mu_cur.clone() if mu_cur is not None else None

            n_broad = n_broad_k0 if idx == 0 else n_broad_later
            if n_broad > 0:
                if v_active:
                    v_lo = max(float(self.bounds.v_min), 0.005)
                    v_hi = min(float(self.bounds.v_max), 0.22)
                    v_k[:n_broad] = v_lo + (v_hi - v_lo) * torch.rand(n_broad, device=dev, dtype=dt, generator=gen)
                if r_active:
                    r_lo = max(float(self.bounds.r_min), -0.015)
                    r_hi = min(float(self.bounds.r_max), 0.10)
                    r_k[:n_broad] = r_lo + (r_hi - r_lo) * torch.rand(n_broad, device=dev, dtype=dt, generator=gen)
                if mu_active and mu_k is not None:
                    mu_lo = max(float(self.bounds.mu_min), 0.001)
                    mu_hi = min(float(self.bounds.mu_max), 0.05)
                    mu_k[:n_broad] = mu_lo + (mu_hi - mu_lo) * torch.rand(n_broad, device=dev, dtype=dt, generator=gen)

            perm = torch.randperm(n_reg, device=dev, generator=gen)
            v_list.append(v_k[perm])
            r_list.append(r_k[perm])
            mu_list.append(mu_k[perm] if mu_k is not None else None)

            if idx < m - 1:
                nxt = simulate_one_period(
                    dim=self.dim,
                    w=w_dummy,
                    a=a_dummy,
                    t_start=idx * self.contract.dt,
                    dt=self.contract.dt,
                    params=self.params,
                    mortality_params=self.mortality_params,
                    v=v_cur,
                    r=r_cur,
                    mu=mu_cur,
                    n_substeps=n_sub,
                    antithetic=(n_reg % 2 == 0),
                    generator=gen,
                    device=dev,
                    dtype=dt,
                    mortality_age_x0=self.mortality_age_x0,
                    alpha=self.contract.fee_rate,
                )
                assert nxt["v"] is not None and nxt["r"] is not None
                v_cur = nxt["v"]
                r_cur = nxt["r"]
                mu_cur = nxt["mu"]

        return v_list, r_list, mu_list

    @torch.no_grad()
    def _predict_continuation_torch(
        self,
        period_k: int,
        w: torch.Tensor,
        a: torch.Tensor,
        v: torch.Tensor | None = None,
        r: torch.Tensor | None = None,
        mu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate fitted ``C_{period_k}(w, a, v, r, mu)`` with linear tail extrapolation for ``w > w_cap``."""
        if period_k not in self.continuation_models:
            raise RuntimeError(f"Continuation model for period {period_k} is not fitted. Call fit() first.")
        beta = self.continuation_models[period_k]
        w_cap = self.w_cap_

        needs_extrap = bool((w > w_cap).any().item())
        if not needs_extrap:
            phi = self._basis(w, a, v, r, mu)
            return torch.clamp(phi @ beta, min=0.0)

        w_clamped = torch.clamp(w, max=w_cap)
        phi_base = self._basis(w_clamped, a, v, r, mu)
        val_base = phi_base @ beta

        high_mask = w > w_cap
        dw_fd = 0.25
        w_hi_cap = torch.full((int(high_mask.sum().item()),), w_cap, dtype=w.dtype, device=w.device)
        w_lo_cap = w_hi_cap - dw_fd
        a_hi = a[high_mask]
        v_hi = v[high_mask] if v is not None else None
        r_hi = r[high_mask] if r is not None else None
        mu_hi = mu[high_mask] if mu is not None else None

        c_hi = self._basis(w_hi_cap, a_hi, v_hi, r_hi, mu_hi) @ beta
        c_lo = self._basis(w_lo_cap, a_hi, v_hi, r_hi, mu_hi) @ beta
        slope = torch.clamp((c_hi - c_lo) / dw_fd, min=1.0 - float(self.contract.surrender_penalty), max=1.0)

        out = val_base.clone()
        out[high_mask] = c_hi + slope * (w[high_mask] - w_cap)
        return torch.clamp(out, min=0.0)

    @torch.no_grad()
    def _impulse_operator_torch(
        self,
        anniversary_k: int,
        w: torch.Tensor,
        a: torch.Tensor,
        v: torch.Tensor | None = None,
        r: torch.Tensor | None = None,
        mu: torch.Tensor | None = None,
        n_gamma: int | None = None,
        chunk_size: int = 8192,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply exact discrete impulse operator at anniversary ``t_k`` (``k = 1, ..., M - 1``).

        Returns:
            ``(v_minus, gamma_opt, is_surrender)`` each of shape ``(N,)``.
        """
        n_total = w.shape[0]
        n_grid = self.n_gamma_ if n_gamma is None else n_gamma
        g_step = float(self.contract.g_step)
        kappa = float(self.contract.surrender_penalty)
        next_period = anniversary_k + 1

        v_minus = torch.empty(n_total, dtype=w.dtype, device=w.device)
        gamma_opt = torch.empty(n_total, dtype=w.dtype, device=w.device)
        is_surrender = torch.empty(n_total, dtype=torch.bool, device=w.device)

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            wc = w[start:end]
            ac = a[start:end]
            vc = v[start:end] if v is not None else None
            rc = r[start:end] if r is not None else None
            muc = mu[start:end] if mu is not None else None
            bsz = end - start

            cand = build_candidate_withdrawals(wc, ac, g_step, n_grid=n_grid)  # (bsz, n_grid)
            cf = withdrawal_cashflow(cand, g_step, kappa)  # (bsz, n_grid)

            w_post = torch.clamp(wc.unsqueeze(-1) - cand, min=0.0).reshape(-1)
            a_post = torch.clamp(ac.unsqueeze(-1) - cand, min=0.0).reshape(-1)
            v_post = vc.unsqueeze(-1).expand(bsz, n_grid).reshape(-1) if vc is not None else None
            r_post = rc.unsqueeze(-1).expand(bsz, n_grid).reshape(-1) if rc is not None else None
            mu_post = muc.unsqueeze(-1).expand(bsz, n_grid).reshape(-1) if muc is not None else None

            cont = self._predict_continuation_torch(next_period, w_post, a_post, v_post, r_post, mu_post)
            q_vals = cf + cont.reshape(bsz, n_grid)

            best_q, best_idx = torch.max(q_vals, dim=-1)
            best_gamma = torch.gather(cand, dim=-1, index=best_idx.unsqueeze(-1)).squeeze(-1)

            surr_val = surrender_payoff(wc, ac, g_step, kappa)
            surr_mask = (surr_val > best_q + 1e-12) & (wc > 1e-12)

            v_minus[start:end] = torch.where(surr_mask, surr_val, best_q)
            gamma_opt[start:end] = torch.where(surr_mask, torch.zeros_like(best_gamma), best_gamma)
            is_surrender[start:end] = surr_mask

        return v_minus, gamma_opt, is_surrender

    @torch.no_grad()
    def fit(
        self,
        n_reg: int = 50_000,
        substeps_per_year: int = 24,
        ridge_alpha: float = 1e-4,
        n_gamma: int = 41,
        seed: int = 1001,
        chunk_size: int = 8192,
        conditioned_basis: bool = False,
    ) -> "ControlRandomizedLSM":
        """Fit backward regressions, optionally using the net guarantee kink and RMS-scaled ridge."""
        t0 = time.perf_counter()
        self.conditioned_basis_ = conditioned_basis
        self.n_gamma_ = int(n_gamma)
        self.continuation_models.clear()

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        m = self.contract.n_periods
        dt_period = self.contract.dt
        n_sub = max(1, int(round(substeps_per_year * dt_period)))
        g_step = float(self.contract.g_step)
        kappa = float(self.contract.surrender_penalty)

        v_by_period, r_by_period, mu_by_period = self._sample_exogenous_by_period(
            n_reg=n_reg,
            substeps_per_year=substeps_per_year,
            gen=gen,
        )

        for k in range(m, 0, -1):
            t_start = (k - 1) * dt_period
            w_train, a_train = self._sample_wa(n_reg, gen)
            v_train = v_by_period[k - 1]
            r_train = r_by_period[k - 1]
            mu_train = mu_by_period[k - 1]

            # Paired antithetic 1-period simulation from each randomized state
            sim = simulate_one_period(
                dim=self.dim,
                w=w_train,
                a=a_train,
                t_start=t_start,
                dt=dt_period,
                params=self.params,
                mortality_params=self.mortality_params,
                v=v_train,
                r=r_train,
                mu=mu_train,
                n_substeps=n_sub,
                double_antithetic=True,
                generator=gen,
                device=self.device,
                dtype=self.dtype,
                mortality_age_x0=self.mortality_age_x0,
                alpha=self.contract.fee_rate,
            )

            w_end = sim["w"]
            a_end = sim["a"]
            v_end = sim["v"]
            r_end = sim["r"]
            mu_end = sim["mu"]
            d_k = sim["discount_survival"]
            dpv_k = sim["death_pv"]
            assert w_end is not None and a_end is not None and d_k is not None and dpv_k is not None

            if k == m:
                v_next = terminal_payoff(w_end, a_end, g_step, kappa)
            else:
                v_next, _, _ = self._impulse_operator_torch(
                    anniversary_k=k,
                    w=w_end,
                    a=a_end,
                    v=v_end,
                    r=r_end,
                    mu=mu_end,
                    n_gamma=self.n_gamma_,
                    chunk_size=chunk_size,
                )

            y_both = dpv_k + d_k * v_next
            y_target = 0.5 * (y_both[:n_reg] + y_both[n_reg:])

            phi = self._basis(w_train, a_train, v_train, r_train, mu_train)
            beta = _solve_ridge(phi, y_target, ridge_alpha, adaptive=conditioned_basis)
            self.continuation_models[k] = beta

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        self.fit_info_ = {
            "n_reg": int(n_reg),
            "substeps_per_year": int(substeps_per_year),
            "ridge_alpha": float(ridge_alpha),
            "conditioned_basis": conditioned_basis,
            "n_gamma": int(n_gamma),
            "seed": int(seed),
            "elapsed_sec": float(elapsed),
            "inception_regression_price": self.price_at_inception_regression(),
        }
        return self

    @torch.no_grad()
    def price_at_inception_regression(self) -> float:
        """Return fitted continuation regression value at inception ``(t=0, w0, a0, v0, r0, mu0)``."""
        w0 = torch.tensor([self.contract.w0], dtype=self.dtype, device=self.device)
        a0 = torch.tensor([self.contract.a0_norm], dtype=self.dtype, device=self.device)
        if self.dim == 2:
            val = self._predict_continuation_torch(1, w0, a0)
        elif self.dim == 4:
            assert isinstance(self.params, HestonHWParams)
            v0 = torch.tensor([self.params.v0], dtype=self.dtype, device=self.device)
            r0 = torch.tensor([self.params.r0], dtype=self.dtype, device=self.device)
            val = self._predict_continuation_torch(1, w0, a0, v0, r0)
        else:
            assert isinstance(self.params, HestonHWParams) and self.mortality_params is not None
            v0 = torch.tensor([self.params.v0], dtype=self.dtype, device=self.device)
            r0 = torch.tensor([self.params.r0], dtype=self.dtype, device=self.device)
            mu0 = torch.tensor([self.mortality_params.mu0], dtype=self.dtype, device=self.device)
            val = self._predict_continuation_torch(1, w0, a0, v0, r0, mu0)
        return float(val.item())

    @torch.no_grad()
    def eval_value(
        self,
        k: int,
        w: np.ndarray | torch.Tensor | float,
        a: np.ndarray | torch.Tensor | float,
        v: np.ndarray | torch.Tensor | float | None = None,
        r: np.ndarray | torch.Tensor | float | None = None,
        mu: np.ndarray | torch.Tensor | float | None = None,
    ) -> np.ndarray | torch.Tensor:
        """Evaluate fitted post-anniversary value ``V(t_k^+, ...)`` (``k=0`` gives ``t=0`` value)."""
        m = self.contract.n_periods
        if k < 0 or k > m:
            raise ValueError(f"k must be in [0, {m}], got {k}.")

        input_is_torch = isinstance(w, torch.Tensor) or isinstance(a, torch.Tensor)
        ref_dev = w.device if isinstance(w, torch.Tensor) else (a.device if isinstance(a, torch.Tensor) else None)

        w_t = torch.as_tensor(w, dtype=self.dtype, device=self.device)
        a_t = torch.as_tensor(a, dtype=self.dtype, device=self.device)
        orig_shape = torch.broadcast_shapes(w_t.shape, a_t.shape)

        tensors: list[torch.Tensor] = [w_t, a_t]
        v_t = r_t = mu_t = None
        if self.dim >= 4:
            assert isinstance(self.params, HestonHWParams)
            v_t = torch.as_tensor(self.params.v0 if v is None else v, dtype=self.dtype, device=self.device)
            r_t = torch.as_tensor(self.params.r0 if r is None else r, dtype=self.dtype, device=self.device)
            orig_shape = torch.broadcast_shapes(orig_shape, v_t.shape, r_t.shape)
            tensors.extend([v_t, r_t])
        if self.dim == 5:
            assert self.mortality_params is not None
            mu_t = torch.as_tensor(
                self.mortality_params.mu0 if mu is None else mu,
                dtype=self.dtype,
                device=self.device,
            )
            orig_shape = torch.broadcast_shapes(orig_shape, mu_t.shape)
            tensors.append(mu_t)

        bcast = torch.broadcast_tensors(*tensors)
        w_f = bcast[0].reshape(-1)
        a_f = bcast[1].reshape(-1)
        v_f = bcast[2].reshape(-1) if self.dim >= 4 else None
        r_f = bcast[3].reshape(-1) if self.dim >= 4 else None
        mu_f = bcast[4].reshape(-1) if self.dim == 5 else None

        if k == m:
            out_f = terminal_payoff(w_f, a_f, self.contract.g_step, self.contract.surrender_penalty)
        else:
            out_f = self._predict_continuation_torch(k + 1, w_f, a_f, v_f, r_f, mu_f)

        out = out_f.reshape(orig_shape)
        if input_is_torch:
            return out.to(device=ref_dev) if ref_dev is not None else out
        return out.detach().cpu().numpy()

    @torch.no_grad()
    def policy_fn(
        self,
        k: int,
        w: np.ndarray | torch.Tensor,
        a: np.ndarray | torch.Tensor,
        v: np.ndarray | torch.Tensor | None = None,
        r: np.ndarray | torch.Tensor | None = None,
        mu: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
        """Return optimal ``(gamma, is_surrender)`` at interior anniversary ``k in 1..M-1``."""
        m = self.contract.n_periods
        if k < 1 or k >= m:
            raise ValueError(f"Interior anniversary k must be in [1, {m - 1}], got {k}.")

        input_is_torch = isinstance(w, torch.Tensor) or isinstance(a, torch.Tensor)
        ref_dev = w.device if isinstance(w, torch.Tensor) else (a.device if isinstance(a, torch.Tensor) else None)

        w_t = torch.as_tensor(w, dtype=self.dtype, device=self.device)
        a_t = torch.as_tensor(a, dtype=self.dtype, device=self.device)
        orig_shape = torch.broadcast_shapes(w_t.shape, a_t.shape)

        tensors: list[torch.Tensor] = [w_t, a_t]
        if self.dim >= 4:
            assert isinstance(self.params, HestonHWParams)
            v_t = torch.as_tensor(self.params.v0 if v is None else v, dtype=self.dtype, device=self.device)
            r_t = torch.as_tensor(self.params.r0 if r is None else r, dtype=self.dtype, device=self.device)
            orig_shape = torch.broadcast_shapes(orig_shape, v_t.shape, r_t.shape)
            tensors.extend([v_t, r_t])
        if self.dim == 5:
            assert self.mortality_params is not None
            mu_t = torch.as_tensor(
                self.mortality_params.mu0 if mu is None else mu,
                dtype=self.dtype,
                device=self.device,
            )
            orig_shape = torch.broadcast_shapes(orig_shape, mu_t.shape)
            tensors.append(mu_t)

        bcast = torch.broadcast_tensors(*tensors)
        w_f = bcast[0].reshape(-1)
        a_f = bcast[1].reshape(-1)
        v_f = bcast[2].reshape(-1) if self.dim >= 4 else None
        r_f = bcast[3].reshape(-1) if self.dim >= 4 else None
        mu_f = bcast[4].reshape(-1) if self.dim == 5 else None

        _, gamma_f, is_surr_f = self._impulse_operator_torch(
            anniversary_k=k,
            w=w_f,
            a=a_f,
            v=v_f,
            r=r_f,
            mu=mu_f,
        )
        gamma_out = gamma_f.reshape(orig_shape)
        surr_out = is_surr_f.reshape(orig_shape)

        if input_is_torch:
            if ref_dev is not None:
                return gamma_out.to(device=ref_dev), surr_out.to(device=ref_dev)
            return gamma_out, surr_out
        return gamma_out.detach().cpu().numpy(), surr_out.detach().cpu().numpy()


def _invoke_policy(
    policy_fn: PolicyFn,
    k: int,
    w: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor | None,
    r: torch.Tensor | None,
    mu: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    gamma_raw, surr_raw = policy_fn(k, w, a, v=v, r=r, mu=mu)
    gamma = torch.as_tensor(gamma_raw, dtype=dtype, device=device).reshape(w.shape)
    gamma = torch.minimum(torch.clamp(gamma, min=0.0), a)
    is_surr = torch.as_tensor(surr_raw, dtype=torch.bool, device=device).reshape(w.shape)
    return gamma, is_surr


def _martingale_increment(
    w: torch.Tensor, a: torch.Tensor, cum_d: torch.Tensor,
    s_ratio: torch.Tensor, int_r: torch.Tensor, *,
    ratchet_cap: float | None = None, rich_controls: bool = False,
    time_fraction: float = 0., dt: float = 1., n_sub: int = 1,
    params: BlackScholesParams | HestonHWParams | None = None,
    v: torch.Tensor | None = None, r: torch.Tensor | None = None,
    r_end: torch.Tensor | None = None,
) -> torch.Tensor:
    """Predictable equity and optional discrete OU controls, weighted by past survival.

    Each substep multiplier after rate cancellation is exp(sqrt(v*h) Z - v*h/2)
    with left-point variance, hence has conditional mean one. Iterated conditioning
    gives the same for the period product. Only *past* survival enters cum_d.
    Fees and withdrawals affect starting wealth, which is zero after surrender.
    """
    excess = s_ratio.double() * torch.exp(-int_r.double()) - 1.0
    exposures = [w, (w - a).clamp_min(0.)]
    if ratchet_cap is not None:
        exposures.append((w - ratchet_cap).clamp_min(0.))
    weighted = cum_d * excess
    columns = [weighted * x for x in exposures]
    if rich_controls:
        if r is not None:
            assert isinstance(params, HestonHWParams) and r_end is not None and v is not None
            # Match the simulator's exact OU endpoint and left-point rate sum.
            h = dt / n_sub
            k = params.kappa_r if params.kappa_r > 1e-12 else 0.
            decay = math.exp(-k * dt)
            b = h * math.expm1(-k * dt) / math.expm1(-k * h) if k else dt
            offset = r.double() - params.theta_r
            z = r_end.double() - params.theta_r - decay * offset
            j = int_r.double() - params.theta_r * dt - b * offset
            columns.extend(cum_d * x for x in (a*z, a*j, w*z, w*j))
        equity = [time_fraction * w, (w - .7*a).clamp_min(0.), (w - 1.3*a).clamp_min(0.)]
        if r is not None:
            equity.extend((w * (v - .04), w * (r - .03)))
        equity.append(w * (w - a))
        columns.extend(weighted * x for x in equity)
    return torch.stack(columns, dim=1)


def _cross_fit_controls(y: torch.Tensor, controls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit centered OLS on the opposite fold and subtract uncentered controls."""
    adjusted = y.clone()
    betas = controls.new_zeros((2, controls.shape[1]))
    for fold in range(2):
        train = slice(1 - fold, None, 2)
        test = slice(fold, None, 2)
        x = controls[train]
        if len(x) <= controls.shape[1] + 1:
            continue
        # SVD handles zero exposure and collinear columns (e.g. a0=0).
        betas[fold] = torch.linalg.lstsq(
            x - x.mean(0), y[train] - y[train].mean(), driver="gelsd", rcond=1e-8
        ).solution
        adjusted[test] -= controls[test] @ betas[fold]
    return adjusted, betas


@torch.no_grad()
def evaluate_policy_oos(
    policy_fn: PolicyFn,
    dim: int,
    contract: GMWBContract,
    params: BlackScholesParams | HestonHWParams,
    mortality_params: MortalityParams | None = None,
    n_paths: int = 60_000,
    substeps_per_year: int = 24,
    seed: int = 9999,
    device: torch.device | str | None = None,
    mortality_age_x0: float | None = None,
    batch_size: int = 20_000,
    w0: float | None = None,
    a0: float | None = None,
    v0: float | None = None,
    r0: float | None = None,
    mu0: float | None = None,
    antithetic: bool = True,
    dtype: torch.dtype = torch.float32,
    control_variate: bool = False,
    rich_controls: bool = False,
) -> dict[str, Any]:
    """Strict out-of-sample Monte Carlo valuation (valid unbiased lower bound) for any policy.

    Simulates fresh trajectories in chunks of ``batch_size`` so VRAM stays well below 1 GB.
    With control_variate=True, cross-fit on independent paths or whole antithetic
    pairs for a fixed pathwise policy. cv_beta rows apply to even/odd observations,
    with optional rich_controls adding time, moneyness and market exposures. The adjusted standard
    error is asymptotic because folds share estimated coefficients.
    """
    t0 = time.perf_counter()
    dev = _resolve_device(device)
    if antithetic and n_paths % 2 != 0:
        raise ValueError(f"antithetic=True requires even n_paths, got {n_paths}.")
    if antithetic and batch_size % 2 != 0:
        batch_size = max(2, batch_size - 1)

    if dim == 5 and mortality_params is None:
        mortality_params = MortalityParams()

    m = contract.n_periods
    dt_period = contract.dt
    n_sub = max(1, int(round(substeps_per_year * dt_period)))
    g_step = float(contract.g_step)
    kappa = float(contract.surrender_penalty)
    tol = 1e-4 * max(g_step, 1e-3)

    w0_val = float(contract.w0 if w0 is None else w0)
    a0_val = float(contract.a0_norm if a0 is None else a0)
    if dim >= 4:
        assert isinstance(params, HestonHWParams)
        v0_val = float(params.v0 if v0 is None else v0)
        r0_val = float(params.r0 if r0 is None else r0)
    else:
        v0_val = r0_val = 0.0
    if dim == 5:
        assert mortality_params is not None
        mu0_val = float(mortality_params.mu0 if mu0 is None else mu0)
    else:
        mu0_val = 0.0

    # Welford/batch statistics on independent samples (antithetic pairs when antithetic=True)
    sample_chunks: list[torch.Tensor] = []
    control_chunks: list[torch.Tensor] = []
    count_hold = 0
    count_guar = 0
    count_excess = 0
    count_surr = 0

    batch_idx = 0
    remaining = int(n_paths)
    while remaining > 0:
        bsz = min(int(batch_size), remaining)
        if antithetic and bsz % 2 != 0:
            bsz = max(2, bsz - 1)
        remaining -= bsz

        batch_seed_base = int(seed) + 1_000_003 * batch_idx
        batch_idx += 1

        w = torch.full((bsz,), w0_val, dtype=dtype, device=dev)
        a = torch.full((bsz,), a0_val, dtype=dtype, device=dev)
        v = torch.full((bsz,), v0_val, dtype=dtype, device=dev) if dim >= 4 else None
        r = torch.full((bsz,), r0_val, dtype=dtype, device=dev) if dim >= 4 else None
        mu = torch.full((bsz,), mu0_val, dtype=dtype, device=dev) if dim == 5 else None

        alive = torch.ones((bsz,), dtype=torch.bool, device=dev)
        cum_d = torch.ones((bsz,), dtype=dtype, device=dev)
        pv = torch.zeros((bsz,), dtype=dtype, device=dev)
        controls = None

        for k in range(1, m + 1):
            t_start = (k - 1) * dt_period
            gen_k = torch.Generator(device=dev)
            gen_k.manual_seed(batch_seed_base + 10_007 * (k - 1))
            step = simulate_one_period(
                dim=dim,
                w=w,
                a=a,
                t_start=t_start,
                dt=dt_period,
                params=params,
                mortality_params=mortality_params,
                v=v,
                r=r,
                mu=mu,
                n_substeps=n_sub,
                antithetic=antithetic,
                generator=gen_k,
                device=dev,
                dtype=dtype,
                mortality_age_x0=mortality_age_x0,
                alpha=contract.fee_rate,
            )

            d_k = step["discount_survival"]
            dpv_k = step["death_pv"]
            assert d_k is not None and dpv_k is not None
            if control_variate:
                assert step["s_ratio"] is not None and step["int_r"] is not None
                increment = _martingale_increment(
                    w, a, cum_d * alive, step["s_ratio"], step["int_r"],
                    rich_controls=rich_controls, time_fraction=(k - 1) / m,
                    dt=dt_period, n_sub=n_sub, params=params, v=v, r=r, r_end=step["r"],
                )
                controls = increment if controls is None else controls + increment
            w = step["w"]
            assert w is not None
            v = step["v"]
            r = step["r"]
            mu = step["mu"]

            alive_f = alive.to(dtype=dtype)
            pv = pv + alive_f * cum_d * dpv_k
            cum_d = cum_d * d_k

            if k < m:
                gamma, is_surr = _invoke_policy(policy_fn, k, w, a, v, r, mu, dev, dtype)
                surr_active = alive & is_surr
                cont_active = alive & (~is_surr)

                g_cap = torch.minimum(torch.full_like(a, g_step), a)
                hold_mask = cont_active & (gamma <= tol)
                guar_mask = cont_active & (gamma > tol) & (gamma <= g_cap + tol)
                excess_mask = cont_active & (gamma > g_cap + tol)

                count_surr += int(surr_active.sum().item())
                count_hold += int(hold_mask.sum().item())
                count_guar += int(guar_mask.sum().item())
                count_excess += int(excess_mask.sum().item())

                if bool(surr_active.any().item()):
                    surr_cf = surrender_payoff(w, a, g_step, kappa)
                    pv = pv + surr_active.to(dtype=dtype) * cum_d * surr_cf
                    alive = alive & (~is_surr)
                    w = torch.where(alive, w, torch.zeros_like(w))
                    a = torch.where(alive, a, torch.zeros_like(a))

                if bool(cont_active.any().item()):
                    w_cf = withdrawal_cashflow(gamma, g_step, kappa)
                    pv = pv + cont_active.to(dtype=dtype) * cum_d * w_cf
                    w = torch.where(cont_active, torch.clamp(w - gamma, min=0.0), w)
                    a = torch.where(cont_active, torch.clamp(a - gamma, min=0.0), a)
            else:
                term_cf = terminal_payoff(w, a, g_step, kappa)
                pv = pv + alive.to(dtype=dtype) * cum_d * term_cf

        if antithetic:
            half = bsz // 2
            pair_pv = 0.5 * (pv[:half] + pv[half:])
            sample_chunks.append(pair_pv.to(dtype=torch.float64).cpu())
            if controls is not None:
                controls = 0.5 * (controls[:half] + controls[half:])
        else:
            sample_chunks.append(pv.to(dtype=torch.float64).cpu())
        if controls is not None:
            control_chunks.append(controls.cpu())

    all_samples = torch.cat(sample_chunks, dim=0)
    price = float(all_samples.mean().item())
    n_indep = int(all_samples.numel())
    std_err = float(all_samples.std(unbiased=True).item() / (n_indep ** 0.5)) if n_indep > 1 else math.nan
    diagnostics = {}
    if control_variate:
        x = torch.cat(control_chunks)
        adjusted, betas = _cross_fit_controls(all_samples, x)
        adjusted_se = float(adjusted.std() / n_indep**0.5) if n_indep > 1 else math.nan
        diagnostics = {
            "raw_price": price,
            "raw_std_err": std_err,
            "cv_beta": betas.tolist(),
            "cv_mean": x.mean(0).tolist(),
            "cv_std_err": (x.std(0) / n_indep**0.5).tolist() if n_indep > 1 else [math.nan] * x.shape[1],
            "variance_reduction_factor": (std_err / adjusted_se)**2 if adjusted_se else (
                float("inf") if std_err else 1.0
            ),
        }
        price, std_err = float(adjusted.mean()), adjusted_se

    total_decisions = count_hold + count_guar + count_excess + count_surr
    if total_decisions > 0:
        regime_fractions = {
            "hold": count_hold / total_decisions,
            "guaranteed": count_guar / total_decisions,
            "excess": count_excess / total_decisions,
            "surrender": count_surr / total_decisions,
        }
    else:
        regime_fractions = {
            "hold": 1.0,
            "guaranteed": 0.0,
            "excess": 0.0,
            "surrender": 0.0,
        }

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0

    return {
        **diagnostics,
        "price": price,
        "std_err": std_err,
        "regime_fractions": regime_fractions,
        "n_paths": int(n_paths),
        "elapsed_sec": float(elapsed),
    }

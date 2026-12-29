"""2D Black-Scholes Finite Difference Solver for High-Water-Mark Ratchet GMWB & Lifetime GLWB.

Extends the Rannacher + Crank-Nicolson 2D Black-Scholes impulse-control PDE solver
(``pinnsurance.solvers.fd_2d.FD2DSolver``) with two actuarial product features:

1. **Annual High-Water-Mark Ratchet Step-Up** (``enable_ratchet=True``):
   At every interior anniversary ``t_k < T`` immediately prior to the withdrawal/surrender
   decision, the benefit base steps up to the capped high-water mark:
       ``a_eff = min(max(a, w), ratchet_cap)``

2. **Guaranteed Lifetime Withdrawal Benefit (GLWB) Mode** (``glwb_mode=True``):
   - Guaranteed withdrawal scales with current benefit base:
         ``G(a) = contract.guaranteed_rate * a * contract.dt``
   - Withdrawals ``gamma <= G(a)`` do NOT deplete the benefit base (``a_post = a``) and
     continue to be paid for life even when account wealth ``w == 0``.
   - Excess withdrawals ``gamma > G(a)`` (feasible up to ``w`` when ``w > G(a)``) reduce
     the benefit base pro-rata:
         ``a_post = a * max(w - gamma, 0) / max(w - G(a), 1e-12)``
   - Surrender payoff:
         ``w - kappa * max(w - min(G(a), w), 0)``
   - Terminal payoff at horizon ``T``:
         ``max(w, a - kappa * max(a - G(a), 0))``

When ``enable_ratchet=False`` and ``glwb_mode=False``, ``FD2DRatchetSolver`` reduces
identically to ``FD2DSolver`` (constant ``G = contract.g_step``).
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import solve_banded
import torch

from pinnsurance.solvers.fd_2d import (
    REGIME_EXCESS,
    REGIME_GUARANTEED,
    REGIME_HOLD,
    REGIME_SURRENDER,
    _hermite_basis,
    _make_sinh_w_grid,
    _pchip_slopes_axis0,
)
from pinnsurance.specs import (
    ArrayLike,
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    build_candidate_withdrawals,
    gompertz_mortality,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)


class FD2DRatchetSolver:
    """2D Black-Scholes FD solver supporting High-Water-Mark Ratchet GMWB and Lifetime GLWB."""

    REGIME_HOLD = REGIME_HOLD
    REGIME_GUARANTEED = REGIME_GUARANTEED
    REGIME_EXCESS = REGIME_EXCESS
    REGIME_SURRENDER = REGIME_SURRENDER

    def __init__(
        self,
        contract: GMWBContract | None = None,
        bs_params: BlackScholesParams | None = None,
        bounds: DomainBounds | None = None,
        n_w: int = 161,
        n_a: int = 71,
        n_tau: int = 40,
        mortality_age_x0: float | None = None,
        enable_ratchet: bool = True,
        ratchet_cap: float = 2.0,
        glwb_mode: bool = False,
    ) -> None:
        if n_w < 5:
            raise ValueError(f"n_w must be >= 5, got {n_w}")
        if n_a < 2:
            raise ValueError(f"n_a must be >= 2, got {n_a}")
        if n_tau < 1:
            raise ValueError(f"n_tau must be >= 1, got {n_tau}")

        self.contract: GMWBContract = contract if contract is not None else GMWBContract()
        self.bs_params: BlackScholesParams = (
            bs_params if bs_params is not None else BlackScholesParams()
        )
        self.bounds: DomainBounds = bounds if bounds is not None else DomainBounds()
        self.n_w: int = int(n_w)
        self.n_a: int = int(n_a)
        self.n_tau: int = int(n_tau)
        self.mortality_age_x0: float | None = (
            None if mortality_age_x0 is None else float(mortality_age_x0)
        )
        self.enable_ratchet: bool = bool(enable_ratchet)
        self.ratchet_cap: float = float(ratchet_cap)
        self.glwb_mode: bool = bool(glwb_mode)

        if self.bs_params.mortality_rate < 0.0:
            raise ValueError(
                f"bs_params.mortality_rate must be >= 0, got {self.bs_params.mortality_rate}"
            )
        if self.ratchet_cap <= 0.0:
            raise ValueError(f"ratchet_cap must be > 0, got {self.ratchet_cap}")
        if self.enable_ratchet and self.ratchet_cap < self.contract.a0_norm - 1e-12:
            raise ValueError(
                f"ratchet_cap ({self.ratchet_cap}) must be >= contract.a0_norm ({self.contract.a0_norm})"
            )

        self.a_min_eff: float = 0.0 if self.enable_ratchet else float(self.bounds.a_min)
        if self.enable_ratchet:
            self.a_max_eff: float = self.ratchet_cap
        elif bounds is not None:
            self.a_max_eff = max(float(bounds.a_max), float(self.contract.a0_norm))
        else:
            self.a_max_eff = float(self.contract.a0_norm)

        self.w_min_eff: float = float(self.bounds.w_min)
        if bounds is not None:
            self.w_max_eff: float = float(bounds.w_max)
        else:
            self.w_max_eff = max(float(self.bounds.w_max), 1.5 * self.a_max_eff)

        # Build spatial and local backward time grids
        self.w_grid: np.ndarray = _make_sinh_w_grid(
            self.w_min_eff,
            self.w_max_eff,
            self.n_w,
            a_max=self.bounds.a_max,
        )
        self.a_grid: np.ndarray = np.linspace(
            self.a_min_eff,
            self.a_max_eff,
            self.n_a,
            dtype=np.float64,
        )
        self.tau_grid: np.ndarray = np.linspace(
            0.0,
            self.contract.dt,
            self.n_tau + 1,
            dtype=np.float64,
        )

        # Time-independent tridiagonal spatial operator L_0 along w
        self._l0_lower, self._l0_diag, self._l0_upper = self._build_spatial_operator()

        # Precompute candidate withdrawal grids per a_j for plain/ratchet GMWB mode
        self._cand_gammas: list[np.ndarray] = self._build_anniversary_candidates()

        # Solution containers populated by .solve()
        self.V_grids: dict[int, np.ndarray] = {}
        self.V_minus: dict[int, np.ndarray] = {}
        self.V_plus: dict[int, np.ndarray] = {}
        self.V_start: dict[int, np.ndarray] = {}
        self.gamma_star: dict[int, np.ndarray] = {}
        self.action_regime: dict[int, np.ndarray] = {}
        self._spline_cache: dict[tuple[int, int], RectBivariateSpline] = {}
        self._solved: bool = False

    # ------------------------------------------------------------------
    # Spatial operator & Rannacher + Crank-Nicolson time-stepping
    # ------------------------------------------------------------------
    def _mortality_rate(self, t: float) -> float:
        """Return instantaneous mortality intensity lambda(t)."""
        if self.mortality_age_x0 is not None:
            return float(gompertz_mortality(t, self.mortality_age_x0))
        return float(self.bs_params.mortality_rate)

    def _g_for_a(self, a: ArrayLike) -> ArrayLike:
        """Return guaranteed withdrawal step G(a) (scaled in GLWB mode, constant in GMWB mode)."""
        if self.glwb_mode:
            return (self.contract.guaranteed_rate * self.contract.dt) * np.asarray(a, dtype=np.float64)
        return float(self.contract.g_step)

    def _terminal_condition(self) -> np.ndarray:
        """Evaluate V(T^-, w, a) on (w_grid, a_grid)."""
        w_col = self.w_grid[:, None]
        a_row = self.a_grid[None, :]
        kappa = self.contract.surrender_penalty
        if self.glwb_mode:
            g_a = (self.contract.guaranteed_rate * self.contract.dt) * a_row
            return np.asarray(terminal_payoff(w_col, a_row, g_a, kappa), dtype=np.float64)
        return np.asarray(
            terminal_payoff(w_col, a_row, self.contract.g_step, kappa),
            dtype=np.float64,
        )

    def _build_spatial_operator(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct tridiagonal spatial operator L_0 = 0.5*sigma^2*w^2*d_ww + (r-alpha)*w*d_w."""
        w = self.w_grid
        n = self.n_w - 1
        r = self.bs_params.r
        alpha = self.contract.fee_rate
        sigma = self.bs_params.sigma

        lower = np.zeros(self.n_w, dtype=np.float64)
        diag = np.zeros(self.n_w, dtype=np.float64)
        upper = np.zeros(self.n_w, dtype=np.float64)

        hm = w[1:n] - w[0 : n - 1]
        hp = w[2 : n + 1] - w[1:n]
        hsum = hm + hp

        diff = 0.5 * (sigma ** 2) * (w[1:n] ** 2)
        conv = (r - alpha) * w[1:n]

        a_diff = 2.0 * diff / (hm * hsum)
        c_diff = 2.0 * diff / (hp * hsum)
        a_coef = a_diff - conv * hp / (hm * hsum)
        c_coef = c_diff + conv * hm / (hp * hsum)

        mask_pos = (a_coef < 0.0) & (conv > 0.0)
        if np.any(mask_pos):
            a_coef[mask_pos] = a_diff[mask_pos]
            c_coef[mask_pos] = c_diff[mask_pos] + conv[mask_pos] / hp[mask_pos]

        mask_neg = (c_coef < 0.0) & (conv < 0.0)
        if np.any(mask_neg):
            a_coef[mask_neg] = a_diff[mask_neg] - conv[mask_neg] / hm[mask_neg]
            c_coef[mask_neg] = c_diff[mask_neg]

        lower[1:n] = a_coef
        diag[1:n] = -(a_coef + c_coef)
        upper[1:n] = c_coef

        hm_n = w[n] - w[n - 1]
        conv_n = (r - alpha) * w[n]
        lower[n] = -conv_n / hm_n
        diag[n] = conv_n / hm_n

        return lower, diag, upper

    def _build_banded_lhs(self, h: float, theta: float, lam: float) -> np.ndarray:
        """Build (3, n_w) banded matrix for I - theta * h * (L_0 - (r + lam) * I)."""
        ab = np.zeros((3, self.n_w), dtype=np.float64)
        ab[0, 1:] = -theta * h * self._l0_upper[:-1]
        ab[1, :] = 1.0 - theta * h * (self._l0_diag - (self.bs_params.r + lam))
        ab[2, :-1] = -theta * h * self._l0_lower[1:]
        return ab

    def _apply_explicit_rhs(
        self,
        V: np.ndarray,
        h: float,
        theta: float,
        lam_old: float,
        lam_new: float,
    ) -> np.ndarray:
        """Compute (I + (1-theta)*h*(L_0 - (r+lam_old)*I)) V + h*(theta*lam_new + (1-theta)*lam_old)*w."""
        one_minus_theta = 1.0 - theta
        if one_minus_theta > 0.0:
            coeff = one_minus_theta * h
            rhs = (1.0 + coeff * (self._l0_diag - (self.bs_params.r + lam_old)))[:, None] * V
            rhs[1:] += (coeff * self._l0_lower[1:])[:, None] * V[:-1]
            rhs[:-1] += (coeff * self._l0_upper[:-1])[:, None] * V[1:]
        else:
            rhs = V.copy()

        lam_src = theta * lam_new + one_minus_theta * lam_old
        if lam_src != 0.0:
            rhs += (h * lam_src) * self.w_grid[:, None]
        return rhs

    def _march_period(
        self,
        V_init: np.ndarray,
        period_k: int,
        store_all: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Advance PDE backward across period k (tau = 0 -> dt) via Rannacher (4 IE half-steps) + CN."""
        dt = self.contract.dt
        t_k = period_k * dt
        dtau = dt / self.n_tau
        const_mort = self.mortality_age_x0 is None

        V_all: np.ndarray | None = None
        if store_all:
            V_all = np.empty((self.n_tau + 1, self.n_w, self.n_a), dtype=np.float64)
            V_all[0] = V_init

        V = V_init.copy()

        if const_mort:
            lam_c = float(self.bs_params.mortality_rate)
            ab_ie = self._build_banded_lhs(0.5 * dtau, 1.0, lam_c)
            ab_cn = self._build_banded_lhs(dtau, 0.5, lam_c)
        else:
            lam_c = 0.0
            ab_ie = None
            ab_cn = None

        n_ie_full = min(2, self.n_tau)
        tau = 0.0
        for m in range(1, n_ie_full + 1):
            for _ in range(2):
                h = 0.5 * dtau
                tau_mid = tau + 0.5 * h
                if const_mort:
                    lam_mid = lam_c
                    ab = ab_ie
                else:
                    lam_mid = self._mortality_rate(t_k - tau_mid)
                    ab = self._build_banded_lhs(h, 1.0, lam_mid)
                rhs = self._apply_explicit_rhs(V, h, 1.0, lam_mid, lam_mid)
                V = solve_banded((1, 1), ab, rhs, overwrite_ab=False, overwrite_b=True)
                tau += h
            if V_all is not None:
                V_all[m] = V

        for m in range(n_ie_full + 1, self.n_tau + 1):
            tau_old = tau
            tau_new = m * dtau
            h = tau_new - tau_old
            if const_mort:
                lam_old = lam_c
                lam_new = lam_c
                ab = ab_cn
            else:
                lam_old = self._mortality_rate(t_k - tau_old)
                lam_new = self._mortality_rate(t_k - tau_new)
                ab = self._build_banded_lhs(h, 0.5, lam_new)
            rhs = self._apply_explicit_rhs(V, h, 0.5, lam_old, lam_new)
            V = solve_banded((1, 1), ab, rhs, overwrite_ab=False, overwrite_b=True)
            tau = tau_new
            if V_all is not None:
                V_all[m] = V

        return V, V_all

    # ------------------------------------------------------------------
    # Anniversary step-up & impulse control operators (GMWB & GLWB)
    # ------------------------------------------------------------------
    def _build_anniversary_candidates(self) -> list[np.ndarray]:
        """Precompute candidate withdrawal grids in [0, a_j] for each a_j node (GMWB mode)."""
        g_step = self.contract.g_step
        n_uniform = max(51, self.n_a)
        cands: list[np.ndarray] = []
        for j in range(self.n_a):
            aj = float(self.a_grid[j])
            if aj <= 0.0:
                cands.append(np.array([0.0], dtype=np.float64))
                continue
            grid_aligned = aj - self.a_grid[: j + 1]
            uniform = np.linspace(0.0, aj, n_uniform, dtype=np.float64)
            kinks = np.array([0.0, min(g_step, aj), aj], dtype=np.float64)
            combined = np.unique(
                np.clip(np.concatenate([grid_aligned, uniform, kinks]), 0.0, aj)
            )
            cands.append(combined)
        return cands

    def _eval_gmwb_single_point(
        self,
        V_plus: np.ndarray,
        dVa: np.ndarray,
        w_idx: int,
        a_val: float,
    ) -> tuple[float, float, int]:
        """Evaluate GMWB impulse operator at (w = w_grid[w_idx], a = a_val) via 2D PCHIP."""
        w = self.w_grid
        a = self.a_grid
        wi = float(w[w_idx])
        g_step = self.contract.g_step
        kappa = self.contract.surrender_penalty
        regime_tol = 1e-3

        n_uniform = max(51, self.n_a)
        grid_aligned_a = a_val - a[a <= a_val]
        uniform = np.linspace(0.0, a_val, n_uniform, dtype=np.float64)
        kinks = np.array([0.0, min(g_step, a_val), min(wi, a_val), a_val], dtype=np.float64)
        g_cand = np.unique(
            np.clip(np.concatenate([grid_aligned_a, uniform, kinks]), 0.0, a_val)
        )

        a_q = a_val - g_cand
        w_q = np.maximum(wi - g_cand, 0.0)

        ia, ha00, ha10, ha01, ha11 = _hermite_basis(a, a_q)
        V_at_aq = (
            ha00[None, :] * V_plus[:, ia]
            + ha10[None, :] * dVa[:, ia]
            + ha01[None, :] * V_plus[:, ia + 1]
            + ha11[None, :] * dVa[:, ia + 1]
        )
        dVw_at_aq = _pchip_slopes_axis0(w, V_at_aq)
        iw, hw00, hw10, hw01, hw11 = _hermite_basis(w, w_q)
        cols = np.arange(g_cand.shape[0])
        cont = (
            hw00 * V_at_aq[iw, cols]
            + hw10 * dVw_at_aq[iw, cols]
            + hw01 * V_at_aq[iw + 1, cols]
            + hw11 * dVw_at_aq[iw + 1, cols]
        )

        cf = np.asarray(withdrawal_cashflow(g_cand, g_step, kappa), dtype=np.float64)
        total = cf + cont
        best_idx = int(np.argmax(total))
        best_val = float(total[best_idx])
        best_gamma = float(g_cand[best_idx])

        surr_val = float(surrender_payoff(wi, a_val, g_step, kappa))
        is_surr = surr_val > best_val + 1e-12
        val_out = surr_val if is_surr else best_val
        gam_out = 0.0 if is_surr else best_gamma

        free_limit = min(g_step, a_val)
        if is_surr:
            reg_out = REGIME_SURRENDER
        elif gam_out > free_limit + regime_tol:
            reg_out = REGIME_EXCESS
        elif gam_out > regime_tol:
            reg_out = REGIME_GUARANTEED
        else:
            reg_out = REGIME_HOLD
        return val_out, gam_out, reg_out

    def _apply_gmwb_impulse_control(
        self, V_plus: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply GMWB impulse control (with optional High-Water-Mark Ratchet step-up)."""
        w = self.w_grid
        a = self.a_grid
        g_step = self.contract.g_step
        kappa = self.contract.surrender_penalty
        regime_tol = 1e-3

        dVa = _pchip_slopes_axis0(a, V_plus.T).T
        dVw = _pchip_slopes_axis0(w, V_plus)

        S_surr = np.asarray(surrender_payoff(w[:, None], a[None, :], g_step, kappa), dtype=np.float64)
        U_grid = np.empty_like(V_plus)
        gamma_grid = np.zeros_like(V_plus)
        regime_grid = np.zeros((self.n_w, self.n_a), dtype=np.int8)

        for j in range(self.n_a):
            aj = float(a[j])
            surr_j = S_surr[:, j]

            if aj <= 0.0:
                cont_0 = V_plus[:, 0]
                is_surr = surr_j > cont_0 + 1e-12
                U_grid[:, j] = np.where(is_surr, surr_j, cont_0)
                gamma_grid[:, j] = 0.0
                regime_grid[:, j] = np.where(is_surr, REGIME_SURRENDER, REGIME_HOLD).astype(np.int8)
                continue

            g_cand = self._cand_gammas[j]
            a_q_1d = aj - g_cand

            ia, ha00, ha10, ha01, ha11 = _hermite_basis(a, a_q_1d)
            V_at_aq = (
                ha00[None, :] * V_plus[:, ia]
                + ha10[None, :] * dVa[:, ia]
                + ha01[None, :] * V_plus[:, ia + 1]
                + ha11[None, :] * dVa[:, ia + 1]
            )

            dVw_at_aq = _pchip_slopes_axis0(w, V_at_aq)
            w_q = np.maximum(w[:, None] - g_cand[None, :], 0.0)
            iw, hw00, hw10, hw01, hw11 = _hermite_basis(w, w_q)
            cols = np.arange(g_cand.shape[0])[None, :]
            cont = (
                hw00 * V_at_aq[iw, cols]
                + hw10 * dVw_at_aq[iw, cols]
                + hw01 * V_at_aq[iw + 1, cols]
                + hw11 * dVw_at_aq[iw + 1, cols]
            )

            cf = np.asarray(withdrawal_cashflow(g_cand, g_step, kappa), dtype=np.float64)
            total = cf[None, :] + cont
            best_idx = np.argmax(total, axis=1)
            best_val = total[np.arange(self.n_w), best_idx]
            best_gamma = g_cand[best_idx].copy()

            # Explicit evaluation at exact state-dependent kink gamma = min(w_i, aj)
            g_w = np.minimum(w, aj)
            cf_w = np.asarray(withdrawal_cashflow(g_w, g_step, kappa), dtype=np.float64)
            w_q2 = np.maximum(w - g_w, 0.0)
            a_q2 = aj - g_w

            ia2, ha00_2, ha10_2, ha01_2, ha11_2 = _hermite_basis(a, a_q2)
            cont_w0 = (
                ha00_2 * V_plus[0, ia2]
                + ha10_2 * dVa[0, ia2]
                + ha01_2 * V_plus[0, ia2 + 1]
                + ha11_2 * dVa[0, ia2 + 1]
            )
            iw2, hw00_2, hw10_2, hw01_2, hw11_2 = _hermite_basis(w, w_q2)
            cont_a0 = (
                hw00_2 * V_plus[iw2, 0]
                + hw10_2 * dVw[iw2, 0]
                + hw01_2 * V_plus[iw2 + 1, 0]
                + hw11_2 * dVw[iw2 + 1, 0]
            )
            val_w = cf_w + np.where(w <= aj, cont_w0, cont_a0)
            better_w = val_w > best_val + 1e-14
            best_val = np.where(better_w, val_w, best_val)
            best_gamma = np.where(better_w, g_w, best_gamma)

            is_surr = surr_j > best_val + 1e-12
            U_grid[:, j] = np.where(is_surr, surr_j, best_val)
            gamma_j = np.where(is_surr, 0.0, best_gamma)
            gamma_grid[:, j] = gamma_j

            free_limit = min(g_step, aj)
            regime_j = np.full(self.n_w, REGIME_HOLD, dtype=np.int8)
            regime_j = np.where(gamma_j > regime_tol, REGIME_GUARANTEED, regime_j)
            regime_j = np.where(gamma_j > free_limit + regime_tol, REGIME_EXCESS, regime_j)
            regime_j = np.where(is_surr, REGIME_SURRENDER, regime_j)
            regime_grid[:, j] = regime_j.astype(np.int8)

        if not self.enable_ratchet:
            return U_grid, gamma_grid, regime_grid

        # Apply High-Water-Mark Ratchet step-up a_eff = min(max(a, w), ratchet_cap)
        V_minus = U_grid.copy()
        gamma_star = gamma_grid.copy()
        action_regime = regime_grid.copy()

        cap = self.ratchet_cap
        for i in range(self.n_w):
            wi = float(w[i])
            if wi <= float(a[0]):
                continue
            if wi >= cap - 1e-14:
                V_minus[i, :] = U_grid[i, -1]
                gamma_star[i, :] = gamma_grid[i, -1]
                action_regime[i, :] = regime_grid[i, -1]
                continue

            mask_step = a < wi - 1e-14
            if not np.any(mask_step):
                continue
            val_d, gam_d, reg_d = self._eval_gmwb_single_point(V_plus, dVa, i, wi)
            # Enforce monotonicity floor against the highest grid node <= wi
            j_lo = int(np.searchsorted(a, wi, side="right")) - 1
            if 0 <= j_lo < self.n_a and val_d < U_grid[i, j_lo]:
                val_d = float(U_grid[i, j_lo])
                gam_d = float(gamma_grid[i, j_lo])
                reg_d = int(regime_grid[i, j_lo])
            V_minus[i, mask_step] = val_d
            gamma_star[i, mask_step] = gam_d
            action_regime[i, mask_step] = np.int8(reg_d)

        return V_minus, gamma_star, action_regime

    def _solve_glwb_for_a_scalar(
        self,
        V_plus: np.ndarray,
        dVa: np.ndarray,
        a_val: float,
        w_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve GLWB impulse optimization for scalar benefit base a_val over w_grid[w_indices]."""
        w = self.w_grid
        a = self.a_grid
        w_sub = w[w_indices]
        kappa = self.contract.surrender_penalty
        regime_tol = 1e-3

        if a_val <= 0.0:
            surr_0 = (1.0 - kappa) * w_sub
            cont_0 = V_plus[w_indices, 0]
            is_surr = (surr_0 > cont_0 + 1e-12) & (w_sub > 1e-12)
            v_out = np.where(is_surr, surr_0, cont_0)
            g_out = np.zeros_like(w_sub)
            reg_out = np.where(is_surr, REGIME_SURRENDER, REGIME_HOLD).astype(np.int8)
            return v_out, g_out, reg_out

        g_a = self.contract.guaranteed_rate * a_val * self.contract.dt

        # Regime A: gamma in [0, G(a)] -> a_post = a_val (lifetime guarantee, no base reduction)
        ia0, ha00_0, ha10_0, ha01_0, ha11_0 = _hermite_basis(
            a, np.array([a_val], dtype=np.float64)
        )
        i0 = int(ia0[0])
        V_at_aval = (
            ha00_0[0] * V_plus[:, i0]
            + ha10_0[0] * dVa[:, i0]
            + ha01_0[0] * V_plus[:, i0 + 1]
            + ha11_0[0] * dVa[:, i0 + 1]
        )
        dVw_at_aval = _pchip_slopes_axis0(w, V_at_aval[:, None])[:, 0]

        g_reg_a = np.linspace(0.0, g_a, 25, dtype=np.float64)
        w_q_a = np.maximum(w_sub[:, None] - g_reg_a[None, :], 0.0)
        iw_a, hw00_a, hw10_a, hw01_a, hw11_a = _hermite_basis(w, w_q_a)
        cont_a = (
            hw00_a * V_at_aval[iw_a]
            + hw10_a * dVw_at_aval[iw_a]
            + hw01_a * V_at_aval[iw_a + 1]
            + hw11_a * dVw_at_aval[iw_a + 1]
        )
        tot_a = g_reg_a[None, :] + cont_a
        best_idx_a = np.argmax(tot_a, axis=1)
        best_val = tot_a[np.arange(w_sub.shape[0]), best_idx_a]
        best_gamma = g_reg_a[best_idx_a].copy()

        # State-dependent kink gamma = min(w_sub, G(a))
        g_kink = np.minimum(w_sub, g_a)
        wq_k = np.maximum(w_sub - g_kink, 0.0)
        iw_k, hw00_k, hw10_k, hw01_k, hw11_k = _hermite_basis(w, wq_k)
        val_k = g_kink + (
            hw00_k * V_at_aval[iw_k]
            + hw10_k * dVw_at_aval[iw_k]
            + hw01_k * V_at_aval[iw_k + 1]
            + hw11_k * dVw_at_aval[iw_k + 1]
        )
        better_k = val_k > best_val + 1e-14
        best_val = np.where(better_k, val_k, best_val)
        best_gamma = np.where(better_k, g_kink, best_gamma)

        # Regime B: excess withdrawal gamma in (G(a), w] when w > G(a), pro-rata base reduction
        # Parameterizing gamma = G(a) + theta * (w - G(a)) for theta in (0, 1] yields
        # exact w_post = (1 - theta) * (w - G(a)) and a_post = (1 - theta) * a_val!
        mask_ex = w_sub > g_a + 1e-12
        if np.any(mask_ex):
            w_ex = w_sub[mask_ex]
            n_uniform = max(51, self.n_a)
            theta_grid_aligned = 1.0 - a[a < a_val] / a_val
            theta_uniform = np.linspace(0.0, 1.0, n_uniform, dtype=np.float64)[1:]
            theta_cand = np.unique(
                np.clip(np.concatenate([theta_grid_aligned, theta_uniform]), 1e-8, 1.0)
            )
            one_minus_th = 1.0 - theta_cand
            a_q_b = one_minus_th * a_val

            ia_b, ha00_b, ha10_b, ha01_b, ha11_b = _hermite_basis(a, a_q_b)
            V_at_aqb = (
                ha00_b[None, :] * V_plus[:, ia_b]
                + ha10_b[None, :] * dVa[:, ia_b]
                + ha01_b[None, :] * V_plus[:, ia_b + 1]
                + ha11_b[None, :] * dVa[:, ia_b + 1]
            )
            dVw_at_aqb = _pchip_slopes_axis0(w, V_at_aqb)

            excess_room = w_ex - g_a
            w_q_b = excess_room[:, None] * one_minus_th[None, :]
            iw_b, hw00_b, hw10_b, hw01_b, hw11_b = _hermite_basis(w, w_q_b)
            cols_b = np.arange(theta_cand.shape[0])[None, :]
            cont_b = (
                hw00_b * V_at_aqb[iw_b, cols_b]
                + hw10_b * dVw_at_aqb[iw_b, cols_b]
                + hw01_b * V_at_aqb[iw_b + 1, cols_b]
                + hw11_b * dVw_at_aqb[iw_b + 1, cols_b]
            )

            gamma_b = g_a + excess_room[:, None] * theta_cand[None, :]
            cf_b = g_a + (1.0 - kappa) * excess_room[:, None] * theta_cand[None, :]
            tot_b = cf_b + cont_b
            idx_b = np.argmax(tot_b, axis=1)
            rows_b = np.arange(w_ex.shape[0])
            val_b = tot_b[rows_b, idx_b]
            gam_b = gamma_b[rows_b, idx_b]

            cur_ex_val = best_val[mask_ex]
            cur_ex_gam = best_gamma[mask_ex]
            better_b = val_b > cur_ex_val + 1e-14
            best_val[mask_ex] = np.where(better_b, val_b, cur_ex_val)
            best_gamma[mask_ex] = np.where(better_b, gam_b, cur_ex_gam)

        # Compare against GLWB surrender payoff: w - kappa * max(w - min(G(a), w), 0)
        surr_val = w_sub - kappa * np.maximum(w_sub - np.minimum(g_a, w_sub), 0.0)
        is_surr = (surr_val > best_val + 1e-12) & (w_sub > 1e-12)
        v_out = np.where(is_surr, surr_val, best_val)
        g_out = np.where(is_surr, 0.0, best_gamma)

        reg_out = np.full(w_sub.shape[0], REGIME_HOLD, dtype=np.int8)
        reg_out = np.where(g_out > regime_tol, REGIME_GUARANTEED, reg_out)
        reg_out = np.where(g_out > g_a + regime_tol, REGIME_EXCESS, reg_out)
        reg_out = np.where(is_surr, REGIME_SURRENDER, reg_out)
        return v_out, g_out, reg_out.astype(np.int8)

    def _apply_glwb_impulse_control(
        self, V_plus: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply GLWB impulse control (with optional High-Water-Mark Ratchet step-up)."""
        w = self.w_grid
        a = self.a_grid
        dVa = _pchip_slopes_axis0(a, V_plus.T).T
        all_w_idx = np.arange(self.n_w)

        U_grid = np.empty_like(V_plus)
        gamma_grid = np.zeros_like(V_plus)
        regime_grid = np.zeros((self.n_w, self.n_a), dtype=np.int8)

        for j in range(self.n_a):
            u_j, g_j, r_j = self._solve_glwb_for_a_scalar(V_plus, dVa, float(a[j]), all_w_idx)
            U_grid[:, j] = u_j
            gamma_grid[:, j] = g_j
            regime_grid[:, j] = r_j

        if not self.enable_ratchet:
            return U_grid, gamma_grid, regime_grid

        V_minus = U_grid.copy()
        gamma_star = gamma_grid.copy()
        action_regime = regime_grid.copy()
        cap = self.ratchet_cap

        for i in range(self.n_w):
            wi = float(w[i])
            if wi <= float(a[0]):
                continue
            if wi >= cap - 1e-14:
                V_minus[i, :] = U_grid[i, -1]
                gamma_star[i, :] = gamma_grid[i, -1]
                action_regime[i, :] = regime_grid[i, -1]
                continue

            mask_step = a < wi - 1e-14
            if not np.any(mask_step):
                continue
            u_d, g_d, r_d = self._solve_glwb_for_a_scalar(
                V_plus, dVa, wi, np.array([i], dtype=np.int64)
            )
            val_d = float(u_d[0])
            gam_d = float(g_d[0])
            reg_d = int(r_d[0])
            j_lo = int(np.searchsorted(a, wi, side="right")) - 1
            if 0 <= j_lo < self.n_a and val_d < U_grid[i, j_lo]:
                val_d = float(U_grid[i, j_lo])
                gam_d = float(gamma_grid[i, j_lo])
                reg_d = int(regime_grid[i, j_lo])
            V_minus[i, mask_step] = val_d
            gamma_star[i, mask_step] = gam_d
            action_regime[i, mask_step] = np.int8(reg_d)

        return V_minus, gamma_star, action_regime

    def _apply_impulse_control(
        self, V_plus: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dispatch anniversary impulse control (and step-up) for GMWB or GLWB mode."""
        if self.glwb_mode:
            return self._apply_glwb_impulse_control(V_plus)
        return self._apply_gmwb_impulse_control(V_plus)

    def _eval_static_for_a_vec(
        self,
        V_plus: np.ndarray,
        dVa: np.ndarray,
        a_vec: np.ndarray,
        w_query_rows: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate forced static guaranteed withdrawal across 1D benefit-base vector a_vec.

        If ``w_query_rows`` is None, returns full ``(n_w, len(a_vec))`` grid; otherwise
        evaluates diagonal ``(w_grid[w_query_rows[m]], a_vec[m])`` of shape ``(len(a_vec),)``.
        """
        w = self.w_grid
        a = self.a_grid
        kappa = self.contract.surrender_penalty

        if self.glwb_mode:
            g_vec = (self.contract.guaranteed_rate * self.contract.dt) * a_vec
            a_q = a_vec.copy()
            cf = g_vec.copy()
        else:
            g_step = self.contract.g_step
            g_vec = np.minimum(g_step, a_vec)
            a_q = a_vec - g_vec
            cf = np.asarray(withdrawal_cashflow(g_vec, g_step, kappa), dtype=np.float64)

        ia, ha00, ha10, ha01, ha11 = _hermite_basis(a, a_q)
        V_at_aq = (
            ha00[None, :] * V_plus[:, ia]
            + ha10[None, :] * dVa[:, ia]
            + ha01[None, :] * V_plus[:, ia + 1]
            + ha11[None, :] * dVa[:, ia + 1]
        )
        dVw_at_aq = _pchip_slopes_axis0(w, V_at_aq)

        if w_query_rows is None:
            w_q = np.maximum(w[:, None] - g_vec[None, :], 0.0)
            iw, hw00, hw10, hw01, hw11 = _hermite_basis(w, w_q)
            cols = np.arange(a_vec.shape[0])[None, :]
            cont = (
                hw00 * V_at_aq[iw, cols]
                + hw10 * dVw_at_aq[iw, cols]
                + hw01 * V_at_aq[iw + 1, cols]
                + hw11 * dVw_at_aq[iw + 1, cols]
            )
            return cf[None, :] + cont

        w_diag = w[w_query_rows]
        w_q_diag = np.maximum(w_diag - g_vec, 0.0)
        iw, hw00, hw10, hw01, hw11 = _hermite_basis(w, w_q_diag)
        cols_1d = np.arange(a_vec.shape[0])
        cont_diag = (
            hw00 * V_at_aq[iw, cols_1d]
            + hw10 * dVw_at_aq[iw, cols_1d]
            + hw01 * V_at_aq[iw + 1, cols_1d]
            + hw11 * dVw_at_aq[iw + 1, cols_1d]
        )
        return cf + cont_diag

    def _apply_static_guaranteed_withdrawal(self, V_plus: np.ndarray) -> np.ndarray:
        """Apply forced static guaranteed withdrawal (with ratchet step-up if enabled)."""
        w = self.w_grid
        a = self.a_grid
        dVa = _pchip_slopes_axis0(a, V_plus.T).T

        U_static = self._eval_static_for_a_vec(V_plus, dVa, a, w_query_rows=None)
        if not self.enable_ratchet:
            return U_static

        V_minus = U_static.copy()
        cap = self.ratchet_cap

        # Rows above ratchet_cap step up to a[-1] == ratchet_cap
        high_rows = w >= cap - 1e-14
        if np.any(high_rows):
            V_minus[high_rows, :] = U_static[high_rows, -1:]

        # Interior rows 0 < w_i < ratchet_cap step up where a_j < w_i
        mid_rows = np.where((w > float(a[0])) & (w < cap - 1e-14))[0]
        if mid_rows.size > 0:
            diag_vals = self._eval_static_for_a_vec(
                V_plus, dVa, w[mid_rows], w_query_rows=mid_rows
            )
            for idx_m, i in enumerate(mid_rows):
                wi = float(w[i])
                mask_step = a < wi - 1e-14
                if np.any(mask_step):
                    V_minus[i, mask_step] = diag_vals[idx_m]

        return V_minus

    # ------------------------------------------------------------------
    # Public solve, evaluation & pricing API
    # ------------------------------------------------------------------
    def solve(self) -> FD2DRatchetSolver:
        """Solve the 2D Ratchet GMWB / Lifetime GLWB QVI backward from t = T to t = 0."""
        self.V_grids.clear()
        self.V_minus.clear()
        self.V_plus.clear()
        self.V_start.clear()
        self.gamma_star.clear()
        self.action_regime.clear()
        self._spline_cache.clear()

        m_periods = self.contract.n_periods
        V_curr = self._terminal_condition()

        for k in range(m_periods, 0, -1):
            V_start_k, V_all_k = self._march_period(V_curr, period_k=k, store_all=True)
            assert V_all_k is not None
            self.V_grids[k] = V_all_k
            self.V_minus[k] = V_all_k[0]
            self.V_start[k] = V_all_k[-1]

            if k > 1:
                self.V_plus[k - 1] = V_start_k
                V_curr, gamma_k, regime_k = self._apply_impulse_control(V_start_k)
                self.gamma_star[k - 1] = gamma_k
                self.action_regime[k - 1] = regime_k

        self._solved = True
        return self

    def _require_solved(self) -> None:
        if not self._solved:
            raise RuntimeError(
                "FD2DRatchetSolver must be solved before evaluation. Call .solve() first."
            )

    def _time_to_period_tau(self, t: float, side: str = "minus") -> tuple[int, float]:
        """Map continuous calendar time t in [0, T] to (period_k, tau in [0, dt])."""
        t_val = float(t)
        maturity = self.contract.maturity
        dt = self.contract.dt
        m_periods = self.contract.n_periods
        tol = 1e-12

        if t_val < -tol or t_val > maturity + tol:
            raise ValueError(f"Time t={t_val} outside contract horizon [0, {maturity}]")
        t_val = min(max(t_val, 0.0), maturity)

        if t_val <= tol:
            return 1, dt
        if t_val >= maturity - tol:
            return m_periods, 0.0

        k_near = int(round(t_val / dt))
        if 1 <= k_near < m_periods and abs(t_val - k_near * dt) <= tol:
            if side == "minus":
                return k_near, 0.0
            if side == "plus":
                return k_near + 1, dt
            raise ValueError(f"side must be 'minus' or 'plus', got {side!r}")

        k = int(math.floor(t_val / dt)) + 1
        k = min(max(k, 1), m_periods)
        tau = min(max(k * dt - t_val, 0.0), dt)
        return k, tau

    def _get_spline(self, period_k: int, tau_idx: int) -> RectBivariateSpline:
        """Return cached smooth 2D bicubic spline for slice (period_k, tau_idx)."""
        key = (period_k, tau_idx)
        spl = self._spline_cache.get(key)
        if spl is None:
            kx = min(3, self.n_w - 1)
            ky = min(3, self.n_a - 1)
            spl = RectBivariateSpline(
                self.w_grid,
                self.a_grid,
                self.V_grids[period_k][tau_idx],
                kx=kx,
                ky=ky,
            )
            self._spline_cache[key] = spl
        return spl

    def _eval_spline_with_extrap(
        self,
        spl: RectBivariateSpline,
        w_flat: np.ndarray,
        a_flat: np.ndarray,
        need_greeks: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Evaluate spline on [w_min_eff, w_max_eff] x [a_min_eff, a_max_eff] with linear w-tail."""
        a_clamped = np.clip(a_flat, self.a_min_eff, self.a_max_eff)
        w_clamped = np.clip(w_flat, self.w_min_eff, self.w_max_eff)

        val = spl.ev(w_clamped, a_clamped)
        above = w_flat > self.w_max_eff

        if not need_greeks:
            if np.any(above):
                slope_max = spl.ev(
                    np.full(int(np.sum(above)), self.w_max_eff),
                    a_clamped[above],
                    dx=1,
                    dy=0,
                )
                val = val.copy()
                val[above] += slope_max * (w_flat[above] - self.w_max_eff)
            return val, None, None

        delta = spl.ev(w_clamped, a_clamped, dx=1, dy=0)
        gamma = spl.ev(w_clamped, a_clamped, dx=2, dy=0)
        if np.any(above):
            val = val.copy()
            gamma = gamma.copy()
            val[above] += delta[above] * (w_flat[above] - self.w_max_eff)
            gamma[above] = 0.0
        return val, delta, gamma

    def _to_numpy_broadcast(
        self, w: ArrayLike, a: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        w_np = w.detach().cpu().numpy() if isinstance(w, torch.Tensor) else w
        a_np = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else a
        w_b, a_b = np.broadcast_arrays(
            np.asarray(w_np, dtype=np.float64),
            np.asarray(a_np, dtype=np.float64),
        )
        return w_b.ravel(), a_b.ravel(), w_b.shape

    def price_at_inception(self) -> float:
        """Return normalized contract value V(0, w0, a0_norm) at inception."""
        self._require_solved()
        return float(self.eval_value(0.0, self.contract.w0, self.contract.a0_norm))

    def eval_value(
        self,
        t: float,
        w: ArrayLike,
        a: ArrayLike,
        side: str = "minus",
    ) -> np.ndarray:
        """Evaluate value surface V(t, w, a) at any continuous t in [0, T]."""
        self._require_solved()
        k, tau = self._time_to_period_tau(t, side=side)
        w_flat, a_flat, out_shape = self._to_numpy_broadcast(w, a)

        dtau = self.contract.dt / self.n_tau
        pos = tau / dtau
        m0 = min(max(int(math.floor(pos)), 0), self.n_tau - 1)
        alpha_t = min(max(pos - m0, 0.0), 1.0)

        spl0 = self._get_spline(k, m0)
        v0, _, _ = self._eval_spline_with_extrap(spl0, w_flat, a_flat, need_greeks=False)
        if alpha_t <= 1e-14:
            out = v0
        elif alpha_t >= 1.0 - 1e-14:
            spl1 = self._get_spline(k, m0 + 1)
            out, _, _ = self._eval_spline_with_extrap(spl1, w_flat, a_flat, need_greeks=False)
        else:
            spl1 = self._get_spline(k, m0 + 1)
            v1, _, _ = self._eval_spline_with_extrap(spl1, w_flat, a_flat, need_greeks=False)
            out = (1.0 - alpha_t) * v0 + alpha_t * v1

        return out.reshape(out_shape)

    def eval_value_and_greeks(
        self,
        t: float,
        w: ArrayLike,
        a: ArrayLike,
        *,
        side: str = "minus",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (V, Delta=dV/dw, Gamma=d2V/dw2) smoothly at any continuous t in [0, T]."""
        self._require_solved()
        k, tau = self._time_to_period_tau(t, side=side)
        w_flat, a_flat, out_shape = self._to_numpy_broadcast(w, a)

        dtau = self.contract.dt / self.n_tau
        pos = tau / dtau
        m0 = min(max(int(math.floor(pos)), 0), self.n_tau - 1)
        alpha_t = min(max(pos - m0, 0.0), 1.0)

        spl0 = self._get_spline(k, m0)
        v0, d0, g0 = self._eval_spline_with_extrap(spl0, w_flat, a_flat, need_greeks=True)
        assert d0 is not None and g0 is not None

        if alpha_t <= 1e-14:
            v_out, d_out, g_out = v0, d0, g0
        elif alpha_t >= 1.0 - 1e-14:
            spl1 = self._get_spline(k, m0 + 1)
            v_out, d_out, g_out = self._eval_spline_with_extrap(
                spl1, w_flat, a_flat, need_greeks=True
            )
            assert d_out is not None and g_out is not None
        else:
            spl1 = self._get_spline(k, m0 + 1)
            v1, d1, g1 = self._eval_spline_with_extrap(spl1, w_flat, a_flat, need_greeks=True)
            assert d1 is not None and g1 is not None
            w0_t = 1.0 - alpha_t
            v_out = w0_t * v0 + alpha_t * v1
            d_out = w0_t * d0 + alpha_t * d1
            g_out = w0_t * g0 + alpha_t * g1

        return v_out.reshape(out_shape), d_out.reshape(out_shape), g_out.reshape(out_shape)

    def static_guaranteed_price(self) -> float:
        """Compute normalized inception price under static guaranteed withdrawal.

        Uses the exact same PDE discretization, grids, ratchet step-up rule, and
        mortality model without mutating the solved optimal control state.
        """
        m_periods = self.contract.n_periods
        V_curr = self._terminal_condition()

        for k in range(m_periods, 0, -1):
            V_start_k, _ = self._march_period(V_curr, period_k=k, store_all=False)
            if k > 1:
                V_curr = self._apply_static_guaranteed_withdrawal(V_start_k)
            else:
                V_curr = V_start_k

        kx = min(3, self.n_w - 1)
        ky = min(3, self.n_a - 1)
        spl = RectBivariateSpline(self.w_grid, self.a_grid, V_curr, kx=kx, ky=ky)
        return float(spl.ev(self.contract.w0, self.contract.a0_norm))

    def policy_fn(
        self,
        k: int,
        w: ArrayLike,
        a: ArrayLike,
        v: Any = None,
        r: Any = None,
        mu: Any = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[torch.Tensor, torch.Tensor]:
        """Evaluate optimal anniversary policy (gamma, is_surrender) at anniversary t_k."""
        del v, r, mu
        self._require_solved()
        if not (1 <= k < self.contract.n_periods):
            raise ValueError(
                f"Anniversary index k must satisfy 1 <= k <= {self.contract.n_periods - 1}, got {k}"
            )

        is_torch_input = isinstance(w, torch.Tensor) or isinstance(a, torch.Tensor)
        ref: torch.Tensor | None = None
        if is_torch_input:
            ref = w if isinstance(w, torch.Tensor) else a  # type: ignore[assignment]
            assert isinstance(ref, torch.Tensor)
            w_t = torch.as_tensor(w, dtype=ref.dtype, device=ref.device)
            a_t = torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
            w_b_t, a_b_t = torch.broadcast_tensors(w_t, a_t)
            out_shape = tuple(w_b_t.shape)
            w_flat = w_b_t.detach().cpu().numpy().astype(np.float64).ravel()
            a_flat = a_b_t.detach().cpu().numpy().astype(np.float64).ravel()
        else:
            w_b, a_b = np.broadcast_arrays(
                np.asarray(w, dtype=np.float64),
                np.asarray(a, dtype=np.float64),
            )
            out_shape = w_b.shape
            w_flat = w_b.ravel()
            a_flat = a_b.ravel()

        w_eff = np.maximum(w_flat, 0.0)
        a_clamped = np.clip(a_flat, 0.0, self.a_max_eff)
        if self.enable_ratchet:
            a_eff = np.minimum(np.maximum(a_clamped, w_eff), self.ratchet_cap)
        else:
            a_eff = a_clamped

        kappa = self.contract.surrender_penalty
        spl_plus = self._get_spline(k + 1, self.n_tau)
        n_cand = 51
        row_idx = np.arange(w_eff.shape[0])

        if not self.glwb_mode:
            g_step = self.contract.g_step
            cand = np.asarray(
                build_candidate_withdrawals(w_eff, a_eff, g_step, n_grid=n_cand),
                dtype=np.float64,
            )
            w_post = np.maximum(w_eff[:, None] - cand, 0.0)
            a_post = np.maximum(a_eff[:, None] - cand, 0.0)
            cont_flat, _, _ = self._eval_spline_with_extrap(
                spl_plus, w_post.ravel(), a_post.ravel(), need_greeks=False
            )
            cont = cont_flat.reshape(cand.shape)
            cf = np.asarray(withdrawal_cashflow(cand, g_step, kappa), dtype=np.float64)
            total = cf + cont
            best_idx = np.argmax(total, axis=1)
            best_val = total[row_idx, best_idx]
            best_gamma = cand[row_idx, best_idx]
            surr_val = np.asarray(surrender_payoff(w_eff, a_eff, g_step, kappa), dtype=np.float64)
        else:
            g_a = (self.contract.guaranteed_rate * self.contract.dt) * a_eff
            # Regime A: [0, G(a)] with a_post = a_eff
            frac_a = np.linspace(0.0, 1.0, 25, dtype=np.float64)
            cand_a = g_a[:, None] * frac_a[None, :]
            kink_a = np.minimum(w_eff, g_a)[:, None]
            cand_a = np.concatenate([cand_a, kink_a], axis=1)
            w_post_a = np.maximum(w_eff[:, None] - cand_a, 0.0)
            a_post_a = np.broadcast_to(a_eff[:, None], cand_a.shape)
            cont_a, _, _ = self._eval_spline_with_extrap(
                spl_plus, w_post_a.ravel(), a_post_a.ravel(), need_greeks=False
            )
            tot_a = cand_a + cont_a.reshape(cand_a.shape)
            idx_a = np.argmax(tot_a, axis=1)
            best_val = tot_a[row_idx, idx_a]
            best_gamma = cand_a[row_idx, idx_a]

            # Regime B: excess withdrawals when w > G(a)
            mask_ex = w_eff > g_a + 1e-12
            if np.any(mask_ex):
                theta_b = np.linspace(0.0, 1.0, n_cand, dtype=np.float64)[1:]
                w_ex = w_eff[mask_ex]
                a_ex = a_eff[mask_ex]
                g_ex = g_a[mask_ex]
                room = w_ex - g_ex
                cand_b = g_ex[:, None] + room[:, None] * theta_b[None, :]
                w_post_b = room[:, None] * (1.0 - theta_b)[None, :]
                a_post_b = a_ex[:, None] * (1.0 - theta_b)[None, :]
                cont_b, _, _ = self._eval_spline_with_extrap(
                    spl_plus, w_post_b.ravel(), a_post_b.ravel(), need_greeks=False
                )
                cf_b = g_ex[:, None] + (1.0 - kappa) * room[:, None] * theta_b[None, :]
                tot_b = cf_b + cont_b.reshape(cand_b.shape)
                idx_b = np.argmax(tot_b, axis=1)
                ex_rows = np.arange(w_ex.shape[0])
                val_b = tot_b[ex_rows, idx_b]
                gam_b = cand_b[ex_rows, idx_b]
                better_b = val_b > best_val[mask_ex] + 1e-14
                best_val[mask_ex] = np.where(better_b, val_b, best_val[mask_ex])
                best_gamma[mask_ex] = np.where(better_b, gam_b, best_gamma[mask_ex])

            surr_val = w_eff - kappa * np.maximum(w_eff - np.minimum(g_a, w_eff), 0.0)

        is_surr = (surr_val > best_val + 1e-12) & (w_eff > 1e-12)
        gamma_out = np.where(is_surr, 0.0, best_gamma)

        gamma_arr = gamma_out.reshape(out_shape)
        surr_arr = is_surr.reshape(out_shape)

        if is_torch_input:
            assert isinstance(ref, torch.Tensor)
            return (
                torch.as_tensor(gamma_arr, dtype=ref.dtype, device=ref.device),
                torch.as_tensor(surr_arr, dtype=torch.bool, device=ref.device),
            )
        return gamma_arr, surr_arr


def compare_gmwb_ratchet_glwb(
    contract: GMWBContract | None = None,
    bs_params: BlackScholesParams | None = None,
    mortality_age_x0: float | None = 65.0,
    n_w: int = 121,
    n_a: int = 51,
    n_tau: int = 30,
    ratchet_cap: float = 2.0,
    glwb_horizon: float = 25.0,
    glwb_rate: float = 0.05,
) -> dict[str, Any]:
    """Compare Plain GMWB, Annual High-Water-Mark Ratchet GMWB, and Lifetime GLWB via 2D FD.

    Solves:
        1. Plain GMWB (default ``T=10, g=0.10``, Gompertz ``x0=65``)
        2. High-Water-Mark Ratchet GMWB (``T=10, g=0.10, cap=ratchet_cap``, Gompertz ``x0=65``)
        3. Lifetime GLWB (``T=glwb_horizon, g=glwb_rate``, Gompertz ``x0=65``)
        4. Equal-horizon GLWB (``glwb_10y`` at ``contract.maturity, contract.guaranteed_rate``)
           for direct apples-to-apples comparison against Plain GMWB.
    """
    base_c = contract if contract is not None else GMWBContract()
    bs = bs_params if bs_params is not None else BlackScholesParams()

    glwb_periods = max(1, int(round(float(glwb_horizon) / base_c.dt)))
    glwb_c = replace(
        base_c,
        maturity=float(glwb_horizon),
        n_periods=glwb_periods,
        guaranteed_rate=float(glwb_rate),
    )

    plain_solver = FD2DRatchetSolver(
        contract=base_c,
        bs_params=bs,
        n_w=n_w,
        n_a=n_a,
        n_tau=n_tau,
        mortality_age_x0=mortality_age_x0,
        enable_ratchet=False,
        ratchet_cap=ratchet_cap,
        glwb_mode=False,
    ).solve()

    ratchet_solver = FD2DRatchetSolver(
        contract=base_c,
        bs_params=bs,
        n_w=n_w,
        n_a=n_a,
        n_tau=n_tau,
        mortality_age_x0=mortality_age_x0,
        enable_ratchet=True,
        ratchet_cap=ratchet_cap,
        glwb_mode=False,
    ).solve()

    glwb_solver = FD2DRatchetSolver(
        contract=glwb_c,
        bs_params=bs,
        n_w=n_w,
        n_a=n_a,
        n_tau=n_tau,
        mortality_age_x0=mortality_age_x0,
        enable_ratchet=False,
        ratchet_cap=ratchet_cap,
        glwb_mode=True,
    ).solve()

    glwb_10y_solver = FD2DRatchetSolver(
        contract=base_c,
        bs_params=bs,
        n_w=n_w,
        n_a=n_a,
        n_tau=n_tau,
        mortality_age_x0=mortality_age_x0,
        enable_ratchet=False,
        ratchet_cap=ratchet_cap,
        glwb_mode=True,
    ).solve()

    plain_opt = plain_solver.price_at_inception()
    plain_stat = plain_solver.static_guaranteed_price()

    ratchet_opt = ratchet_solver.price_at_inception()
    ratchet_stat = ratchet_solver.static_guaranteed_price()

    glwb_opt = glwb_solver.price_at_inception()
    glwb_stat = glwb_solver.static_guaranteed_price()

    glwb_10y_opt = glwb_10y_solver.price_at_inception()
    glwb_10y_stat = glwb_10y_solver.static_guaranteed_price()

    plain_ctrl_bps = 1e4 * (plain_opt - plain_stat)
    ratchet_ctrl_bps = 1e4 * (ratchet_opt - ratchet_stat)
    glwb_ctrl_bps = 1e4 * (glwb_opt - glwb_stat)
    glwb_10y_ctrl_bps = 1e4 * (glwb_10y_opt - glwb_10y_stat)

    w_slice = np.linspace(0.0, plain_solver.w_max_eff, 101, dtype=np.float64)
    a0_val = float(base_c.a0_norm)
    value_slices = {
        "w_grid": w_slice,
        "a0": a0_val,
        "plain_gmwb": np.asarray(plain_solver.eval_value(0.0, w_slice, a0_val), dtype=np.float64),
        "ratchet_gmwb": np.asarray(
            ratchet_solver.eval_value(0.0, w_slice, a0_val), dtype=np.float64
        ),
        "glwb_lifetime": np.asarray(
            glwb_solver.eval_value(0.0, w_slice, a0_val), dtype=np.float64
        ),
        "glwb_10y": np.asarray(
            glwb_10y_solver.eval_value(0.0, w_slice, a0_val), dtype=np.float64
        ),
    }

    return {
        "plain_price": float(plain_opt),
        "plain_static_price": float(plain_stat),
        "ratchet_price": float(ratchet_opt),
        "ratchet_static_price": float(ratchet_stat),
        "ratchet_option_value_bps": float(1e4 * (ratchet_opt - plain_opt)),
        "ratchet_static_option_value_bps": float(1e4 * (ratchet_stat - plain_stat)),
        "glwb_optimal_price": float(glwb_opt),
        "glwb_static_price": float(glwb_stat),
        "glwb_10y_optimal_price": float(glwb_10y_opt),
        "glwb_10y_static_price": float(glwb_10y_stat),
        "glwb_10y_vs_plain_bps": float(1e4 * (glwb_10y_opt - plain_opt)),
        "optimal_control_value_bps": {
            "plain_gmwb": float(plain_ctrl_bps),
            "ratchet_gmwb": float(ratchet_ctrl_bps),
            "glwb_lifetime": float(glwb_ctrl_bps),
            "glwb_10y": float(glwb_10y_ctrl_bps),
        },
        "products": {
            "plain_gmwb": {
                "optimal_price": float(plain_opt),
                "static_price": float(plain_stat),
                "optimal_control_value_bps": float(plain_ctrl_bps),
                "maturity": float(base_c.maturity),
                "guaranteed_rate": float(base_c.guaranteed_rate),
                "enable_ratchet": False,
                "glwb_mode": False,
            },
            "ratchet_gmwb": {
                "optimal_price": float(ratchet_opt),
                "static_price": float(ratchet_stat),
                "optimal_control_value_bps": float(ratchet_ctrl_bps),
                "maturity": float(base_c.maturity),
                "guaranteed_rate": float(base_c.guaranteed_rate),
                "enable_ratchet": True,
                "ratchet_cap": float(ratchet_cap),
                "glwb_mode": False,
            },
            "glwb_lifetime": {
                "optimal_price": float(glwb_opt),
                "static_price": float(glwb_stat),
                "optimal_control_value_bps": float(glwb_ctrl_bps),
                "maturity": float(glwb_c.maturity),
                "guaranteed_rate": float(glwb_c.guaranteed_rate),
                "enable_ratchet": False,
                "glwb_mode": True,
            },
            "glwb_10y": {
                "optimal_price": float(glwb_10y_opt),
                "static_price": float(glwb_10y_stat),
                "optimal_control_value_bps": float(glwb_10y_ctrl_bps),
                "maturity": float(base_c.maturity),
                "guaranteed_rate": float(base_c.guaranteed_rate),
                "enable_ratchet": False,
                "glwb_mode": True,
            },
        },
        "value_slices": value_slices,
    }


__all__ = [
    "FD2DRatchetSolver",
    "compare_gmwb_ratchet_glwb",
]

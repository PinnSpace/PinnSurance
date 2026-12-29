"""2D Black-Scholes GMWB Finite Difference Solver (Rannacher + Crank-Nicolson).

Solves the exact 2D Black-Scholes impulse-control QVI for a discrete-withdrawal
Variable Annuity with a Guaranteed Minimum Withdrawal Benefit (GMWB), with
optional constant or deterministic Gompertz mortality hazard.

Mathematical formulation (all definitions imported from ``pinnsurance.specs``):
    Normalized state:
        w = W / A_0 in [0, w_max]  (default w_max = 4.0)
        a = A / A_0 in [0, 1.0]

    Terminal condition at t_M = T:
        V(T^-, w, a) = terminal_payoff(w, a, G, kappa)

    PDE on period k (t in (t_{k-1}, t_k), local backward time tau = t_k - t in [0, dt]):
        dV/dtau = 0.5 * sigma^2 * w^2 * V_ww
                  + (r - alpha) * w * V_w
                  - (r + lam(t)) * V
                  + lam(t) * w
      where t = t_k - tau, alpha = contract.fee_rate, and lam(t) is either
      constant ``bs_params.mortality_rate`` or ``gompertz_mortality(t, mortality_age_x0)``.

    Boundary conditions:
        w = 0:     dV/dtau = -(r + lam(t)) * V  (exact zero w-derivatives)
        w = w_max: V_ww = 0                     (linear asymptotic behavior)

    Anniversary impulse control at t_k (k = 1, ..., M - 1):
        V(t_k^-, w, a) = max(
            surrender_payoff(w, a, G, kappa),
            sup_{gamma in [0, a]} {
                withdrawal_cashflow(gamma, G, kappa)
                + V(t_k^+, max(w - gamma, 0), a - gamma)
            }
        )
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import solve_banded
import torch

from pinnsurance.specs import (
    ArrayLike,
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    asymptotic_slopes,
    build_candidate_withdrawals,
    gompertz_mortality,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)

# Gompertz hazard slope matching pinnsurance.specs.gompertz_mortality default
_GOMPERTZ_SLOPE = 0.085

# Action regime int8 codes
REGIME_HOLD: int = 0
REGIME_GUARANTEED: int = 1
REGIME_EXCESS: int = 2
REGIME_SURRENDER: int = 3


def _make_sinh_w_grid(w_min: float, w_max: float, n_w: int, a_max: float = 1.0) -> np.ndarray:
    """Build a smoothly stretched sinh grid on [w_min, w_max] clustered near [0, 1.5]."""
    center = w_min + min(0.5 * a_max, 0.25 * (w_max - w_min))
    scale = max(0.6 * a_max, 0.15 * (w_max - w_min))
    xi_min = math.asinh((w_min - center) / scale)
    xi_max = math.asinh((w_max - center) / scale)
    xi = np.linspace(xi_min, xi_max, n_w, dtype=np.float64)
    w = center + scale * np.sinh(xi)
    w[0] = float(w_min)
    w[-1] = float(w_max)
    return w


def _pchip_slopes_axis0(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute shape-preserving Fritsch-Carlson PCHIP derivatives along axis 0.

    Parameters
    ----------
    x : np.ndarray, shape (n,)
        Strictly increasing grid nodes.
    y : np.ndarray, shape (n, m)
        Values on the grid.

    Returns
    -------
    np.ndarray, shape (n, m)
        Monotonicity-preserving first derivatives dy/dx.
    """
    n = x.shape[0]
    if n < 2:
        return np.zeros_like(y)
    h = np.diff(x)[:, None]  # (n-1, 1)
    delta = np.diff(y, axis=0) / h  # (n-1, m)
    if n == 2:
        return np.repeat(delta, 2, axis=0)

    d = np.zeros_like(y)
    same_sign = (delta[:-1] * delta[1:]) > 0.0
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    w1_b = np.broadcast_to(w1, delta[:-1].shape)
    w2_b = np.broadcast_to(w2, delta[:-1].shape)

    d_int = np.zeros_like(delta[:-1])
    d_int[same_sign] = (w1_b[same_sign] + w2_b[same_sign]) / (
        w1_b[same_sign] / delta[:-1][same_sign] + w2_b[same_sign] / delta[1:][same_sign]
    )
    d[1:-1] = d_int

    # Non-centered shape-preserving three-point endpoint formulas (Fritsch-Butland / SciPy PCHIP)
    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    d0 = np.where(d0 * delta[0] <= 0.0, 0.0, d0)
    d0 = np.where(
        (delta[0] * delta[1] <= 0.0) & (np.abs(d0) > 3.0 * np.abs(delta[0])),
        3.0 * delta[0],
        d0,
    )
    d[0] = d0

    dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    dn = np.where(dn * delta[-1] <= 0.0, 0.0, dn)
    dn = np.where(
        (delta[-1] * delta[-2] <= 0.0) & (np.abs(dn) > 3.0 * np.abs(delta[-1])),
        3.0 * delta[-1],
        dn,
    )
    d[-1] = dn
    return d


def _hermite_basis(
    grid: np.ndarray, x_q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Locate interval indices and cubic Hermite basis weights for query points x_q."""
    idx = np.searchsorted(grid, x_q, side="right") - 1
    idx = np.clip(idx, 0, grid.shape[0] - 2)
    h = grid[idx + 1] - grid[idx]
    t = (x_q - grid[idx]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = (t3 - 2.0 * t2 + t) * h
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = (t3 - t2) * h
    return idx, h00, h10, h01, h11


def exact_w0_value(
    contract: GMWBContract | None = None,
    bs_params: BlackScholesParams | None = None,
    mortality_age_x0: float | None = None,
    a0: float | None = None,
) -> float:
    """Exact 1D backward dynamic-program value at w = 0 (zero diffusion).

    At w = 0, wealth stays identically at 0 and the PDE reduces to
        dV/dtau = -(r + lam(t)) * V
    with exact discount factor D(0, t_k) = exp(-int_0^{t_k} (r + lam(s)) ds).

    Because the withdrawal payoff f(gamma) = min(gamma, G) + (1 - kappa) * max(gamma - G, 0)
    is piecewise linear and concave in gamma, maximizing
        sum_{k=1}^M D(0, t_k) * f(gamma_k)   subject to   gamma_k >= 0, sum_k gamma_k <= a_0
    reduces to an exact continuous knapsack over guaranteed buckets of size G (marginal value
    D(0, t_k)) and unlimited excess buckets (marginal value (1 - kappa) * D(0, t_k)).
    """
    c = contract if contract is not None else GMWBContract()
    bs = bs_params if bs_params is not None else BlackScholesParams()
    rem = float(c.a0_norm if a0 is None else a0)
    if rem <= 0.0:
        return 0.0

    m = c.n_periods
    dt = c.dt
    g_step = c.g_step
    one_minus_kappa = 1.0 - c.surrender_penalty

    # Exact cumulative discount factors P(0, t_k) = exp(-int_0^{t_k} (r + lam(s)) ds)
    discounts = np.empty(m, dtype=np.float64)
    for k in range(1, m + 1):
        t_k = k * dt
        if mortality_age_x0 is not None:
            lam_0 = float(gompertz_mortality(0.0, mortality_age_x0))
            lam_tk = float(gompertz_mortality(t_k, mortality_age_x0))
            mort_int = (lam_tk - lam_0) / _GOMPERTZ_SLOPE
        else:
            mort_int = float(bs.mortality_rate) * t_k
        discounts[k - 1] = math.exp(-(bs.r * t_k + mort_int))

    # Build exact marginal-return buckets: (unit_value, capacity)
    # Guaranteed buckets have capacity G; best excess bucket has unlimited capacity.
    best_excess_rate = float(np.max(discounts)) * one_minus_kappa
    buckets: list[tuple[float, float]] = [(float(d), g_step) for d in discounts]
    buckets.append((best_excess_rate, float("inf")))
    buckets.sort(key=lambda item: item[0], reverse=True)

    value = 0.0
    for rate, cap in buckets:
        if rem <= 0.0 or rate <= 0.0:
            break
        take = min(rem, cap)
        value += rate * take
        rem -= take
    return float(value)


class FD2DSolver:
    """Exact 2D Black-Scholes GMWB Finite Difference solver.

    Uses a smoothly stretched sinh grid in wealth ``w``, a uniform grid in
    benefit base ``a``, second-order positive-coefficient spatial discretization
    (with automatic local upwinding only if Peclet > 2), Rannacher time-stepping
    (4 implicit Euler half-steps followed by Crank-Nicolson steps per period),
    and shape-preserving 2D PCHIP interpolation in the anniversary impulse
    control operator.
    """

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
        n_a: int = 51,
        n_tau: int = 40,
        mortality_age_x0: float | None = None,
    ) -> None:
        if n_w < 5:
            raise ValueError(f"n_w must be >= 5, got {n_w}")
        if n_a < 2:
            raise ValueError(f"n_a must be >= 2, got {n_a}")
        if n_tau < 1:
            raise ValueError(f"n_tau must be >= 1, got {n_tau}")

        self.contract: GMWBContract = contract if contract is not None else GMWBContract()
        self.bs_params: BlackScholesParams = bs_params if bs_params is not None else BlackScholesParams()
        self.bounds: DomainBounds = bounds if bounds is not None else DomainBounds()
        self.n_w: int = int(n_w)
        self.n_a: int = int(n_a)
        self.n_tau: int = int(n_tau)
        self.mortality_age_x0: float | None = (
            None if mortality_age_x0 is None else float(mortality_age_x0)
        )

        if self.bs_params.mortality_rate < 0.0:
            raise ValueError(
                f"bs_params.mortality_rate must be >= 0, got {self.bs_params.mortality_rate}"
            )

        # Build spatial and local backward time grids
        self.w_grid: np.ndarray = _make_sinh_w_grid(
            self.bounds.w_min, self.bounds.w_max, self.n_w, a_max=self.bounds.a_max
        )
        self.a_grid: np.ndarray = np.linspace(
            self.bounds.a_min, self.bounds.a_max, self.n_a, dtype=np.float64
        )
        self.tau_grid: np.ndarray = np.linspace(
            0.0, self.contract.dt, self.n_tau + 1, dtype=np.float64
        )

        # Build time-independent spatial operator L_0 along w
        self._l0_lower, self._l0_diag, self._l0_upper = self._build_spatial_operator()

        # Precompute candidate withdrawal grids per a_j for impulse control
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
    # Spatial operator & time-stepping helpers
    # ------------------------------------------------------------------
    def _mortality_rate(self, t: float) -> float:
        """Return instantaneous mortality intensity lambda(t)."""
        if self.mortality_age_x0 is not None:
            return float(gompertz_mortality(t, self.mortality_age_x0))
        return float(self.bs_params.mortality_rate)

    def _build_spatial_operator(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct tridiagonal spatial operator L_0 = 0.5*sigma^2*w^2*d_ww + (r-alpha)*w*d_w.

        Uses exact second-order non-uniform 3-point stencils at interior nodes,
        falling back to local upwind for V_w ONLY at nodes where the Peclet
        condition would yield a negative off-diagonal coefficient.
        Boundary conditions:
            i = 0 (w = 0):       L_0 = 0  (dV/dtau = -(r + lam) * V)
            i = N (w = w_max):   V_ww = 0, V_w = (V_N - V_{N-1}) / (w_N - w_{N-1})
        """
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

        # Standard 2nd-order central discretization on non-uniform grid
        a_diff = 2.0 * diff / (hm * hsum)
        c_diff = 2.0 * diff / (hp * hsum)
        a_coef = a_diff - conv * hp / (hm * hsum)
        c_coef = c_diff + conv * hm / (hp * hsum)

        # Positive-coefficient (M-matrix) safeguard for convection-dominated regimes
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

        # Upper boundary w = w_max: V_ww = 0 => V_w = (V_N - V_{N-1}) / (w_N - w_{N-1})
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
        """Advance PDE backward across period k (tau = 0 -> dt) via Rannacher + CN.

        Performs 4 implicit Euler half-steps (h = dtau / 2) across [0, 2*dtau]
        followed by (n_tau - 2) Crank-Nicolson steps (h = dtau) across [2*dtau, dt].
        (If n_tau == 1, performs 2 implicit Euler half-steps across [0, dt].)
        """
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

        # Rannacher smoothing: 4 implicit Euler half-steps covering first 2*dtau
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

        # Crank-Nicolson steps for remaining time levels m = n_ie_full + 1 .. n_tau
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
    # Anniversary impulse control operator M
    # ------------------------------------------------------------------
    def _build_anniversary_candidates(self) -> list[np.ndarray]:
        """Precompute candidate withdrawal grids in [0, a_j] for each a_j node."""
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
            combined = np.unique(np.clip(np.concatenate([grid_aligned, uniform, kinks]), 0.0, aj))
            cands.append(combined)
        return cands

    def _apply_impulse_control(
        self, V_plus: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply optimal impulse control & surrender operator M to V(t_k^+, w, a).

        Uses shape-preserving 2D PCHIP interpolation (monotone cubic Hermite
        in a, then monotone cubic Hermite in w) for zero overshoot and high-order
        accuracy across non-aligned grids.

        Returns
        -------
        V_minus : np.ndarray, shape (n_w, n_a)
        gamma_star : np.ndarray, shape (n_w, n_a)
        action_regime : np.ndarray, shape (n_w, n_a), dtype int8
        """
        w = self.w_grid
        a = self.a_grid
        g_step = self.contract.g_step
        kappa = self.contract.surrender_penalty
        regime_tol = 1e-3

        dVa = _pchip_slopes_axis0(a, V_plus.T).T  # (n_w, n_a)
        dVw = _pchip_slopes_axis0(w, V_plus)  # (n_w, n_a)

        S_surr = surrender_payoff(w[:, None], a[None, :], g_step, kappa)
        V_minus = np.empty_like(V_plus)
        gamma_star = np.zeros_like(V_plus)
        action_regime = np.zeros((self.n_w, self.n_a), dtype=np.int8)

        for j in range(self.n_a):
            aj = float(a[j])
            surr_j = S_surr[:, j]

            if aj <= 0.0:
                cont_0 = V_plus[:, 0]
                is_surr = surr_j > cont_0 + 1e-12
                V_minus[:, j] = np.where(is_surr, surr_j, cont_0)
                gamma_star[:, j] = 0.0
                action_regime[:, j] = np.where(is_surr, REGIME_SURRENDER, REGIME_HOLD).astype(np.int8)
                continue

            g_cand = self._cand_gammas[j]  # (n_c,)
            a_q_1d = aj - g_cand  # (n_c,)

            # 1) Interpolate V_plus along a to all a_q_1d -> shape (n_w, n_c)
            ia, ha00, ha10, ha01, ha11 = _hermite_basis(a, a_q_1d)
            V_at_aq = (
                ha00[None, :] * V_plus[:, ia]
                + ha10[None, :] * dVa[:, ia]
                + ha01[None, :] * V_plus[:, ia + 1]
                + ha11[None, :] * dVa[:, ia + 1]
            )

            # 2) Interpolate along w at w_q = max(w_i - g_cand, 0) via PCHIP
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

            cf = withdrawal_cashflow(g_cand, g_step, kappa)
            total = cf[None, :] + cont
            best_idx = np.argmax(total, axis=1)
            best_val = total[np.arange(self.n_w), best_idx]
            best_gamma = g_cand[best_idx].copy()

            # 3) Explicitly evaluate exact state-dependent kink gamma = min(w_i, aj)
            g_w = np.minimum(w, aj)
            cf_w = withdrawal_cashflow(g_w, g_step, kappa)
            w_q2 = np.maximum(w - g_w, 0.0)
            a_q2 = aj - g_w

            # When w_i <= aj: w' = 0 -> 1D PCHIP along a at w = 0
            ia2, ha00_2, ha10_2, ha01_2, ha11_2 = _hermite_basis(a, a_q2)
            cont_w0 = (
                ha00_2 * V_plus[0, ia2]
                + ha10_2 * dVa[0, ia2]
                + ha01_2 * V_plus[0, ia2 + 1]
                + ha11_2 * dVa[0, ia2 + 1]
            )
            # When w_i > aj: a' = 0 -> 1D PCHIP along w at a = 0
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

            # 4) Compare against full surrender
            is_surr = surr_j > best_val + 1e-12
            V_minus[:, j] = np.where(is_surr, surr_j, best_val)
            gamma_j = np.where(is_surr, 0.0, best_gamma)
            gamma_star[:, j] = gamma_j

            # 5) Classify action regime: 0=Hold, 1=Guaranteed, 2=Excess, 3=Surrender
            free_limit = min(g_step, aj)
            regime_j = np.full(self.n_w, REGIME_HOLD, dtype=np.int8)
            regime_j = np.where(gamma_j > regime_tol, REGIME_GUARANTEED, regime_j)
            regime_j = np.where(gamma_j > free_limit + regime_tol, REGIME_EXCESS, regime_j)
            regime_j = np.where(is_surr, REGIME_SURRENDER, regime_j)
            action_regime[:, j] = regime_j.astype(np.int8)

        return V_minus, gamma_star, action_regime

    def _apply_static_guaranteed_withdrawal(self, V_plus: np.ndarray) -> np.ndarray:
        """Apply forced static guaranteed withdrawal gamma = min(G, a) with no surrender."""
        w = self.w_grid
        a = self.a_grid
        g_step = self.contract.g_step
        kappa = self.contract.surrender_penalty

        dVa = _pchip_slopes_axis0(a, V_plus.T).T
        V_minus = np.empty_like(V_plus)

        g_vec = np.minimum(g_step, a)  # (n_a,)
        a_q = a - g_vec  # (n_a,)
        ia, ha00, ha10, ha01, ha11 = _hermite_basis(a, a_q)
        V_at_aq = (
            ha00[None, :] * V_plus[:, ia]
            + ha10[None, :] * dVa[:, ia]
            + ha01[None, :] * V_plus[:, ia + 1]
            + ha11[None, :] * dVa[:, ia + 1]
        )
        dVw_at_aq = _pchip_slopes_axis0(w, V_at_aq)
        w_q = np.maximum(w[:, None] - g_vec[None, :], 0.0)
        iw, hw00, hw10, hw01, hw11 = _hermite_basis(w, w_q)
        cols = np.arange(self.n_a)[None, :]
        cont = (
            hw00 * V_at_aq[iw, cols]
            + hw10 * dVw_at_aq[iw, cols]
            + hw01 * V_at_aq[iw + 1, cols]
            + hw11 * dVw_at_aq[iw + 1, cols]
        )
        cf = withdrawal_cashflow(g_vec, g_step, kappa)
        V_minus[:] = cf[None, :] + cont
        return V_minus

    # ------------------------------------------------------------------
    # Public solve & pricing API
    # ------------------------------------------------------------------
    def solve(self) -> FD2DSolver:
        """Solve the 2D GMWB QVI backward from t = T to t = 0."""
        self.V_grids.clear()
        self.V_minus.clear()
        self.V_plus.clear()
        self.V_start.clear()
        self.gamma_star.clear()
        self.action_regime.clear()
        self._spline_cache.clear()

        m_periods = self.contract.n_periods
        V_curr = terminal_payoff(
            self.w_grid[:, None],
            self.a_grid[None, :],
            self.contract.g_step,
            self.contract.surrender_penalty,
        )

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
            raise RuntimeError("FD2DSolver must be solved before evaluation. Call .solve() first.")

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

        # Check whether t lies on an interior anniversary t_k = k * dt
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
        """Evaluate spline with linear asymptotic extrapolation above w_max."""
        w_min = self.bounds.w_min
        w_max = self.bounds.w_max
        a_clamped = np.clip(a_flat, self.bounds.a_min, self.bounds.a_max)
        w_clamped = np.clip(w_flat, w_min, w_max)

        val = spl.ev(w_clamped, a_clamped)
        above = w_flat > w_max

        if not need_greeks:
            if np.any(above):
                slope_max = spl.ev(np.full(np.sum(above), w_max), a_clamped[above], dx=1, dy=0)
                val = val.copy()
                val[above] += slope_max * (w_flat[above] - w_max)
            return val, None, None

        delta = spl.ev(w_clamped, a_clamped, dx=1, dy=0)
        gamma = spl.ev(w_clamped, a_clamped, dx=2, dy=0)
        if np.any(above):
            val = val.copy()
            gamma = gamma.copy()
            val[above] += delta[above] * (w_flat[above] - w_max)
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
        *,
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
        """Compute normalized inception price under static guaranteed withdrawal gamma = min(G, a).

        Uses the exact same PDE discretization, grids, and mortality model without
        mutating the solved optimal control state.
        """
        m_periods = self.contract.n_periods
        V_curr = terminal_payoff(
            self.w_grid[:, None],
            self.a_grid[None, :],
            self.contract.g_step,
            self.contract.surrender_penalty,
        )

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
        """Evaluate optimal anniversary policy (gamma, is_surrender) at anniversary t_k.

        Compatible with LSM out-of-sample evaluation: accepts NumPy arrays, scalars,
        or PyTorch tensors (and ignores extra higher-dimensional state arguments
        ``v``, ``r``, ``mu``), returning matching container type, shape, dtype,
        and device.

        Parameters
        ----------
        k : int
            Anniversary index in ``1 .. n_periods - 1``.
        w : ArrayLike
            Normalized wealth W / A_0.
        a : ArrayLike
            Normalized benefit base A / A_0.
        v, r, mu : Any, optional
            Unused higher-dimensional state variables accepted for API compatibility.

        Returns
        -------
        gamma : np.ndarray or torch.Tensor
            Optimal gross withdrawal in [0, a] (set to 0.0 where ``is_surrender`` is True).
        is_surrender : np.ndarray or torch.Tensor (bool)
            Boolean indicator for optimal full surrender.
        """
        del v, r, mu
        self._require_solved()
        if not (1 <= k < self.contract.n_periods):
            raise ValueError(
                f"Anniversary index k must satisfy 1 <= k <= {self.contract.n_periods - 1}, got {k}"
            )

        is_torch_input = isinstance(w, torch.Tensor) or isinstance(a, torch.Tensor)
        if is_torch_input:
            ref = w if isinstance(w, torch.Tensor) else a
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
        a_eff = np.clip(a_flat, 0.0, self.bounds.a_max)

        g_step = self.contract.g_step
        kappa = self.contract.surrender_penalty

        # Dense candidate withdrawals including exact kink points 0, min(G,a), min(w,a), a
        n_cand = 51
        cand = build_candidate_withdrawals(w_eff, a_eff, g_step, n_grid=n_cand)  # (N, n_cand)
        w_post = np.maximum(w_eff[:, None] - cand, 0.0)
        a_post = np.maximum(a_eff[:, None] - cand, 0.0)

        # Continuation surface V(t_k^+, w', a') = V_grids[k + 1][n_tau]
        spl_plus = self._get_spline(k + 1, self.n_tau)
        cont_flat, _, _ = self._eval_spline_with_extrap(
            spl_plus, w_post.ravel(), a_post.ravel(), need_greeks=False
        )
        cont = cont_flat.reshape(cand.shape)
        cf = withdrawal_cashflow(cand, g_step, kappa)
        total = cf + cont

        best_idx = np.argmax(total, axis=1)
        row_idx = np.arange(w_eff.shape[0])
        best_val = total[row_idx, best_idx]
        best_gamma = cand[row_idx, best_idx]

        surr_val = surrender_payoff(w_eff, a_eff, g_step, kappa)
        is_surr = surr_val > best_val + 1e-12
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


__all__ = [
    "FD2DSolver",
    "REGIME_EXCESS",
    "REGIME_GUARANTEED",
    "REGIME_HOLD",
    "REGIME_SURRENDER",
    "exact_w0_value",
    "asymptotic_slopes",
]

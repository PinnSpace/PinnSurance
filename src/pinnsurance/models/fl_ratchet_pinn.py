"""Forward-Laplacian Levenberg-Marquardt QVI-PINN for Ratchet GMWB & Pro-Rata GLWB.

Provides ``FLRatchetQVIPINN``, a self-contained high-dimensional (2D Black-Scholes and
4D Heston + Hull-White, with optional deterministic Gompertz mortality) neural PDE solver
for:

1. **Annual High-Water-Mark Ratchet GMWB** (``enable_ratchet=True, glwb_mode=False``):
   At every interior anniversary ``t_k < T`` immediately prior to the withdrawal/surrender
   decision, the benefit base steps up to the capped high-water mark:
       ``a_eff = min(max(a, w), ratchet_cap)``

2. **Pro-Rata Guaranteed Lifetime Withdrawal Benefit (GLWB)** (``glwb_mode=True``):
   - Guaranteed withdrawal scales with the active benefit base:
         ``G(a_eff) = contract.guaranteed_rate * a_eff * contract.dt``
   - Withdrawals ``gamma <= G(a_eff)`` do NOT reduce the benefit base (``a_post = a_eff``)
     and remain payable even when account wealth ``w == 0``.
   - Excess withdrawals ``gamma > G(a_eff)`` (feasible up to ``w`` when ``w > G(a_eff)``
     and ``a_eff > 0``) reduce the benefit base pro-rata:
         ``a_post = a_eff * max(w - gamma, 0) / max(w - G(a_eff), 1e-12)``
   - Surrender payoff:
         ``w - kappa * max(w - min(G(a_eff), w), 0)``
   - Terminal payoff at horizon ``T``:
         ``max(w, a - kappa * max(a - G(a), 0))``

A depleted GMWB account (``w = 0, a > 0``) has an exact value, computed by
:class:`DepletedGMWBDP`. It replaces the networks there in the continuation, in the ``w = 0``
boundary data and at inference. GLWB has a different entitlement recursion and does not use it.

Powered by ``fltorch`` FP64 MLPs, ``forward_operator`` (single-pass forward-mode
PDE residuals and Greeks), and ``LevenbergMarquardt`` with layerwise per-point Jacobians,
RAD collocation refreshes within each period, and a monotonic validation guard.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import fltorch as fl
import numpy as np
import torch
from torch import Tensor, nn

from pinnsurance.models.fl_qvi_pinn import _check_lm_options, _lm_solver, _stop_lm
from pinnsurance.models.pde_ops import (
    bs_2d_pde_residual,
    bs_put_baseline,
    heston_hw_4d_pde_residual,
)
from pinnsurance.sim.paths import simulate_one_period
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    asymptotic_slopes,
    build_candidate_withdrawals,
    get_device,
    gompertz_mortality,
    set_seed,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)

REGIME_HOLD = 0
REGIME_GUARANTEED = 1
REGIME_EXCESS = 2
REGIME_SURRENDER = 3

GREEK_NAMES = ("V", "delta", "gamma", "vega_v", "rho", "mort_sens")

_FACTORS: dict[int, tuple[str, ...]] = {2: (), 4: ("v", "r")}
_GAMMA_TOL = 1e-3
_EXACT_RMSE = 1e-5
_TAU_MIN = 0.003
_TAU_WEIGHT = 0.03
_PUT_EPS = 1e-8
_DEPLETED_TOL = 1e-7  # wealth or benefit base at or below this counts as zero
_VAL_EVERY = 5  # LM steps between held-out evaluations
_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------- helpers


def _tie_tol(dtype: torch.dtype) -> float:
    return 1e-10 if dtype == torch.float64 else 1e-6


def _effective_g_step(
    a: Tensor, contract: GMWBContract, glwb_mode: bool
) -> Tensor | float:
    if glwb_mode:
        return (contract.guaranteed_rate * contract.dt) * a
    return float(contract.g_step)


def _glwb_candidate_withdrawals(
    w: Tensor,
    a_eff: Tensor,
    g_a: Tensor,
    n_gamma: int,
) -> Tensor:
    """Build ``(N, n_gamma)`` candidate withdrawals for GLWB covering ``[0, G(a)]`` and ``(G(a), w]``."""
    if n_gamma < 4:
        raise ValueError(f"n_gamma must be >= 4, got {n_gamma}")

    n_reg_a = max(2, n_gamma // 2)
    n_reg_b = n_gamma - n_reg_a

    # Regime A: [0, G(a_eff)] including exact kink min(w, G(a_eff))
    if n_reg_a == 2:
        cand_a = torch.stack([torch.zeros_like(g_a), g_a], dim=1)
    else:
        frac_a = torch.linspace(0.0, 1.0, n_reg_a - 1, dtype=w.dtype, device=w.device)
        kink_w = torch.minimum(w, g_a)[:, None]
        cand_a = torch.cat([g_a[:, None] * frac_a[None, :], kink_w], dim=1)

    # Regime B: excess withdrawals (G(a_eff), w] only when a_eff > 0 and w > G(a_eff)
    room = torch.where(
        a_eff > 1e-12,
        (w - g_a).clamp(min=0.0),
        torch.zeros_like(w),
    )
    theta_b = torch.linspace(0.0, 1.0, n_reg_b + 1, dtype=w.dtype, device=w.device)[1:]
    cand_b = g_a[:, None] + room[:, None] * theta_b[None, :]
    return torch.cat([cand_a, cand_b], dim=1)


# ---------------------------------------------------- depleted-account DP


class DepletedGMWBDP:
    """Exact GMWB value ``Z_k(tau, a, r)`` of a depleted account (``w = 0``).

    Zero wealth stays at zero, pays no death benefit and never raises the ratchet, so the
    only state left is the benefit base ``a`` and, in 4D, the short rate ``r``. With
    ``G = contract.g_step`` the value is piecewise linear and concave in ``a``,

        ``Z(a, r) = sum_j s_j(r) * min(G, max(a - j * G, 0))``,  ``s_0 >= s_1 >= ...``

    because both operations of the recursion keep that form:

    * Anniversary: ``max_{0 <= g <= a} g - kappa * (g - G)^+ + C(a - g, r)`` is a
      sup-convolution of two concave functions with kinks on the same lattice. Its slopes are
      the slopes ``(1, 1 - kappa, 1 - kappa, ...)`` of the cash flow and those of ``C``, merged
      in descending order. The first ``n_slopes = ceil(a_max / G)`` cover ``[0, a_max]``, also
      when ``a_max`` ends inside the last bucket.
    * Discounting is a positive linear operator, so it preserves the ordering of the slopes.

    Rates follow the scheme of ``simulate_one_period``: exact OU steps of ``h = dt / n_sub`` and
    left-point discounting ``I = h * sum(r_l)``. ``(I, R)`` is jointly Gaussian, hence

        ``E[exp(-I) f(R)] = exp(-m_I + var_I / 2) * E[f(R~)]``, ``R~ ~ N(m_R - cov_IR, var_R)``.

    For ``tau = delta + j * h`` with ``0 <= delta < h`` the simulation starts with one shorter
    step of length ``delta``. This is exact on the substep grid and continuous in ``tau``.

    ``f`` is interpolated linearly between the nodes of the rate grid and that interpolant is
    integrated exactly. Unlike bin probabilities alone, this stays accurate when the standard
    deviation of ``R`` falls below the grid spacing (``tau -> 0``). The Gaussian mass outside the
    grid is assigned to the end nodes, so constants are discounted without quadrature error.

    Conventions match the period networks: ``eval(k, 0, a, r)`` is the value at ``t_k^-``,
    after the optimal withdrawal, and ``eval(k, dt, a, r)`` the one at ``t_{k-1}^+``, which is
    also ``eval_continuation(k - 1, a, r)``. ``tau``, ``a`` and ``r`` are clamped to
    ``[0, dt]``, ``[0, a_max]`` and the rate grid.
    """

    _DIRECT_CHUNK = 8192

    def __init__(
        self,
        dim: int,
        contract: GMWBContract,
        market_params: BlackScholesParams | HestonHWParams,
        a_max: float = 2.0,
        mortality_age_x0: float | None = None,
        substeps_per_year: int = 24,
        r_low: float = -0.12,
        r_high: float = 0.18,
        dr: float = 0.0005,
        device: torch.device | str | None = None,
    ) -> None:
        if dim not in _FACTORS:
            raise ValueError(f"dim must be 2 or 4, got {dim}")
        if not a_max > 0.0:
            raise ValueError(f"a_max must be > 0, got {a_max}")
        if substeps_per_year < 1:
            raise ValueError(f"substeps_per_year must be >= 1, got {substeps_per_year}")
        self.dim = int(dim)
        self.contract = contract
        self.market_params = market_params
        self.a_max = float(a_max)
        self.device = torch.device("cpu" if device is None else device)
        if mortality_age_x0 is None and isinstance(market_params, HestonHWParams):
            mortality_age_x0 = market_params.mortality_age_x0
        self.mortality_age_x0 = mortality_age_x0

        kappa = float(contract.surrender_penalty)
        g_step = float(contract.g_step)
        # Without a free amount every withdrawal is penalized and one bucket suffices.
        self.width = g_step if g_step > 0.0 else self.a_max
        self.n_slopes = max(1, math.ceil(self.a_max / self.width - 1e-9))
        self.cash_slopes = self._tensor([1.0 - kappa] * self.n_slopes)
        if g_step > 0.0:
            self.cash_slopes[0] = 1.0
        self.breakpoints = self.width * torch.arange(
            self.n_slopes + 1, dtype=torch.float64, device=self.device
        )

        if self.dim == 4:
            self._init_rate_model(substeps_per_year, r_low, r_high, dr)
        else:
            self.r_grid = self._tensor([float(market_params.r)])

        # _cont[k] holds the slopes of C_k = Z_{k+1}(dt) and _post[k] those of Z_k(0), both on r_grid.
        m, n_r = contract.n_periods, len(self.r_grid)
        shape = (m + 1, n_r, self.n_slopes)
        self._cont = torch.full(shape, torch.nan, dtype=torch.float64, device=self.device)
        self._dcont = self._cont.clone()  # derivative in r
        self._post = self._cont.clone()
        self._post[m] = self.cash_slopes
        tau = torch.full((n_r,), contract.dt, dtype=torch.float64, device=self.device)
        for k in range(m, 0, -1):
            self._cont[k - 1], self._dcont[k - 1] = self._propagate(k, tau, self.r_grid)
            if k > 1:
                self._post[k - 1], _ = self._merge(self._cont[k - 1], self._dcont[k - 1])
        # Values at the breakpoints, for lookups that cost O(1) per row.
        pad = torch.zeros((m + 1, n_r, 1), dtype=torch.float64, device=self.device)
        self._cont_val = torch.cat((pad, self.width * self._cont.cumsum(2)), dim=2)

    def _tensor(self, x: Any) -> Tensor:
        return torch.as_tensor(x, dtype=torch.float64, device=self.device)

    # ------------------------------------------------------------- dynamics

    def _init_rate_model(self, substeps_per_year: int, r_low: float, r_high: float, dr: float) -> None:
        p, dt = self.market_params, self.contract.dt
        assert isinstance(p, HestonHWParams)
        self.n_sub = max(1, int(round(substeps_per_year * dt)))
        self.h = dt / self.n_sub

        # Widen the grid when the rate can plausibly leave it before maturity.
        horizon = self._tensor(self.contract.maturity)
        reach = 6.0 * float(self._ou_step(horizon)[1])
        low = min(r_low, p.theta_r - reach, p.r0 - reach)
        high = max(r_high, p.theta_r + reach, p.r0 + reach)
        n_low, n_high = (math.ceil(x / dr - 1e-9) for x in (r_low - low, high - r_high))
        n = round((r_high - r_low) / dr) + n_low + n_high
        self.dr = float(dr)
        self.r_grid = r_low + self.dr * torch.arange(-n_low, n - n_low + 1, dtype=torch.float64, device=self.device)

        # Moments of (I, R - theta) after j full steps, given R_0 = r: the mean of I is
        # j * h * theta + B_j * (r - theta) and that of R - theta is rho^j * (r - theta).
        rho, std = (float(x) for x in self._ou_step(self._tensor(self.h)))
        rows = [(0.0, 1.0, 0.0, 0.0, 0.0)]
        for _ in range(self.n_sub):
            b, decay, var_i, var_r, cov = rows[-1]
            # Append one step: I += h * R, then R <- rho * R + std * Z.
            rows.append((
                b + self.h * decay,
                rho * decay,
                var_i + 2.0 * self.h * cov + self.h**2 * var_r,
                rho**2 * var_r + std**2,
                rho * (cov + self.h * var_r),
            ))
        self._step_moments = self._tensor(rows)

    def _ou_step(self, tau: Tensor) -> tuple[Tensor, Tensor]:
        """Decay and standard deviation of one exact OU step of length ``tau``."""
        p = self.market_params
        assert isinstance(p, HestonHWParams)
        if p.kappa_r > 1e-12:
            var = -torch.expm1(-2.0 * p.kappa_r * tau) / (2.0 * p.kappa_r)
            return torch.exp(-p.kappa_r * tau), p.sigma_r * var.sqrt()
        return torch.ones_like(tau), p.sigma_r * tau.sqrt()

    def rate_moments(self, tau: Any, r: Any) -> dict[str, Tensor]:
        """Conditional moments of ``(I, R)`` over ``tau`` in ``[0, dt]`` given the rate ``r``.

        Also returns the derivatives ``dm_I`` and ``dm_R`` of both means in ``r``.
        """
        if self.dim != 4:
            raise ValueError("the 2D model has a constant rate")
        tau, r = torch.broadcast_tensors(self._tensor(tau), self._tensor(r))
        theta = float(self.market_params.theta_r)  # type: ignore[union-attr]
        steps = torch.floor(tau / self.h + 1e-9).clamp(0, self.n_sub)
        delta = (tau - steps * self.h).clamp(min=0.0)
        b, decay, var_i, var_r, cov = self._step_moments[steps.long()].unbind(-1)
        rho, std = self._ou_step(delta)
        dm_i = delta + b * rho
        dm_r = decay * rho
        var = std.square()
        return {
            "m_I": tau * theta + dm_i * (r - theta),
            "var_I": b.square() * var + var_i,
            "m_R": theta + dm_r * (r - theta),
            "var_R": decay.square() * var + var_r,
            "cov_IR": b * decay * var + cov,
            "dm_I": dm_i,
            "dm_R": dm_r,
        }

    def survival(self, k: int, tau: Any) -> Tensor:
        """Exact probability ``exp(-int lambda)`` of surviving from ``t_k - tau`` to ``t_k``."""
        tau = self._tensor(tau)
        if self.mortality_age_x0 is not None:
            now, later = (float(gompertz_mortality(t, self.mortality_age_x0)) for t in (0.0, 1.0))
            growth = math.log(later / now)  # the hazard grows exponentially
            hazard = float(gompertz_mortality(k * self.contract.dt, self.mortality_age_x0))
            return torch.exp(hazard * torch.expm1(-growth * tau) / growth)
        if isinstance(self.market_params, BlackScholesParams):
            return torch.exp(-self.market_params.mortality_rate * tau)
        return torch.ones_like(tau)

    def _propagate(self, k: int, tau: Tensor, r: Tensor) -> tuple[Tensor, Tensor]:
        """Slopes of ``Z_k(tau, ., r)`` and their derivatives in ``r``, shape ``(N, n_slopes)``."""
        post, survival = self._post[k], self.survival(k, tau)
        if self.dim == 2:
            out = (survival * torch.exp(-self.r_grid * tau))[:, None] * post
            return out, torch.zeros_like(out)
        q = self.rate_moments(tau, r)
        mean, std = q["m_R"] - q["cov_IR"], q["var_R"].sqrt().clamp(min=1e-14)
        gap = mean[:, None] - self.r_grid
        d = gap / std[:, None]
        cdf = 0.5 * torch.erfc(-d / _SQRT_2)
        call = std[:, None] * _INV_SQRT_2PI * torch.exp(-0.5 * d.square()) + gap * cdf  # E[(R - x_i)^+]
        rise = post.diff(dim=0) / self.dr
        # E[f(R)] = f_0 + sum_i f'_i * (E[(R - x_i)^+] - E[(R - x_{i+1})^+]), and likewise its derivative.
        expected = post[0] - call.diff(dim=1) @ rise
        d_expected = -cdf.diff(dim=1) @ rise
        discount = (survival * torch.exp(0.5 * q["var_I"] - q["m_I"]))[:, None]
        slopes = discount * expected
        return slopes, discount * q["dm_R"][:, None] * d_expected - q["dm_I"][:, None] * slopes

    def _merge(self, cont: Tensor, dcont: Tensor) -> tuple[Tensor, Tensor]:
        """Slopes after the optimal withdrawal, with the derivatives carried along."""
        both = torch.cat((cont, self.cash_slopes.expand_as(cont)), dim=1)
        top, order = both.sort(dim=1, descending=True, stable=True)
        d_both = torch.cat((dcont, torch.zeros_like(dcont)), dim=1)
        n = self.n_slopes
        return top[:, :n], d_both.gather(1, order[:, :n])

    # ----------------------------------------------------------- evaluation

    def _rate_cell(self, r: Tensor) -> tuple[Tensor, Tensor]:
        n = len(self.r_grid)
        if n == 1:
            return torch.zeros_like(r, dtype=torch.long), torch.zeros_like(r)
        pos = ((r - self.r_grid[0]) / self.dr).clamp(0.0, n - 1.0)
        i = pos.floor().clamp(max=n - 2)
        return i.long(), pos - i

    def _interp(self, table: Tensor, i: Tensor, frac: Tensor) -> Tensor:
        """Linear interpolation in ``r`` of a table of shape ``(n_r, n_slopes)``."""
        upper = (i + 1).clamp(max=len(self.r_grid) - 1)
        return torch.lerp(table[i], table[upper], frac[:, None])

    def _lookup(self, k: int, a: Tensor, r: Tensor) -> Tensor:
        """Interpolate ``C_k`` between its breakpoint values, which is exact in ``a``."""
        table = self._cont_val[k]
        i, fr = self._rate_cell(r)
        pos = a / self.width
        j = pos.floor().clamp(max=self.n_slopes - 1)
        fa, j = pos - j, j.long()
        upper = (i + 1).clamp(max=len(self.r_grid) - 1)
        low, high = (torch.lerp(table[n, j], table[n, j + 1], fa) for n in (i, upper))
        return torch.lerp(low, high, fr)

    def _slopes(self, k: int, tau: Tensor, r: Tensor) -> tuple[Tensor, Tensor]:
        """Slopes and their ``r`` derivatives for flat rows of any ``tau`` in ``[0, dt]``."""
        dt, n = self.contract.dt, len(tau)
        slopes = torch.empty((n, self.n_slopes), dtype=torch.float64, device=self.device)
        d_slopes = torch.empty_like(slopes)

        def fill(rows: Tensor, table: Tensor, d_table: Tensor) -> None:
            cell = self._rate_cell(r[rows])
            slopes[rows], d_slopes[rows] = self._interp(table, *cell), self._interp(d_table, *cell)

        at_end, at_start = tau <= 1e-9 * dt, tau >= (1.0 - 1e-9) * dt
        rows = at_end.nonzero()[:, 0]
        if len(rows) and k == self.contract.n_periods:
            slopes[rows], d_slopes[rows] = self.cash_slopes, 0.0
        elif len(rows):
            # Merge after interpolating, so that this is the exact maximum over C_k(., r).
            fill(rows, self._cont[k], self._dcont[k])
            slopes[rows], d_slopes[rows] = self._merge(slopes[rows], d_slopes[rows])
        rows = at_start.nonzero()[:, 0]
        if len(rows):
            fill(rows, self._cont[k - 1], self._dcont[k - 1])

        rows = (~(at_end | at_start)).nonzero()[:, 0]
        if len(rows):
            times, group = tau[rows].unique(return_inverse=True)
            if len(times) * len(self.r_grid) < len(rows):
                # Many states share few times: tabulate each time once on the rate grid.
                for i, t in enumerate(times):
                    fill(rows[group == i], *self._propagate(k, t.expand_as(self.r_grid), self.r_grid))
            else:
                for part in rows.split(self._DIRECT_CHUNK):
                    rate = r[part].clamp(self.r_grid[0], self.r_grid[-1])
                    slopes[part], d_slopes[part] = self._propagate(k, tau[part], rate)
        return slopes, d_slopes

    def _flatten(self, *inputs: Any) -> tuple[list[Tensor], Callable[[Tensor], Tensor]]:
        """Broadcast ``(..., a, r)`` to flat rows and return the map back to the input layout."""
        *head, a, r = inputs
        if r is None:
            p = self.market_params
            r = p.r0 if isinstance(p, HestonHWParams) else p.r
        ref = next((x for x in (a, r, *head) if isinstance(x, Tensor) and x.is_floating_point()), None)
        wide = torch.broadcast_tensors(*(self._tensor(x) for x in (*head, a, r)))
        shape = wide[0].shape
        flat = [x.reshape(-1) for x in wide]
        flat[-2] = flat[-2].clamp(0.0, self.a_max)

        def restore(x: Tensor) -> Tensor:
            return x.reshape(shape) if ref is None else x.reshape(shape).to(ref)

        return flat, restore

    @torch.no_grad()
    def eval_with_grads(self, k: int, tau: Any, a: Any, r: Any = None) -> dict[str, Tensor]:
        """``Z_k(tau, a, r)`` as ``V`` with derivatives ``V_a`` and ``V_r``.

        ``V_a`` is the right derivative at a kink ``a = j * G`` and the left one at ``a_max``.
        """
        if not 1 <= int(k) <= self.contract.n_periods:
            raise ValueError(f"k must be in 1..{self.contract.n_periods}, got {k}")
        (tau, a, r), restore = self._flatten(tau, a, r)
        slopes, d_slopes = self._slopes(int(k), tau, r)
        filled = (a[:, None] - self.breakpoints[:-1]).clamp(0.0, self.width)
        bucket = torch.floor(a / self.width + 1e-9).long().clamp(max=self.n_slopes - 1)
        return {
            "V": restore((slopes * filled).sum(1)),
            "V_a": restore(slopes.gather(1, bucket[:, None])[:, 0]),
            "V_r": restore((d_slopes * filled).sum(1)),
        }

    def eval(self, k: int, tau: Any, a: Any, r: Any = None) -> Tensor:
        """Value ``Z_k(tau, a, r)`` in period ``k = 1..M`` with ``tau`` in ``[0, dt]`` left."""
        return self.eval_with_grads(k, tau, a, r)["V"]

    @torch.no_grad()
    def eval_continuation(self, k: int, a: Any, r: Any = None) -> Tensor:
        """Value ``C_k(a, r) = Z_{k+1}(dt, a, r)`` at ``t_k^+`` for ``k = 0..M-1``."""
        if not 0 <= int(k) < self.contract.n_periods:
            raise ValueError(f"k must be in 0..{self.contract.n_periods - 1}, got {k}")
        (a, r), restore = self._flatten(a, r)
        return restore(self._lookup(int(k), a, r))


# --------------------------------------------------------- impulse operator


@torch.no_grad()
def apply_ratchet_impulse_operator(
    eval_next_fn: Callable[..., Tensor],
    w: Tensor,
    a: Tensor,
    contract: GMWBContract,
    v: Tensor | None = None,
    r: Tensor | None = None,
    mu: Tensor | None = None,
    enable_ratchet: bool = True,
    ratchet_cap: float = 2.0,
    glwb_mode: bool = False,
    n_gamma: int = 41,
    chunk_size: int = 32768,
    refine_steps: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact anniversary ratchet step-up + optimal impulse operator (GMWB or Pro-Rata GLWB).

    By default use the FD grid, plus the GMWB breakpoints ``a_eff - j * G``. After a withdrawal
    ``gamma >= w`` the value is piecewise linear with exactly these kinks, so the maximum over
    all withdrawals that deplete the account is attained on the grid. Each optional refinement step performs two
    golden-section contractions in both adjacent cells of the grid winner.
    GLWB withdrawals extend to max(G, w) for a positive base, even above the cap.

    Contract rules:
      1. If ``enable_ratchet=True``, steps up ``a_eff = min(max(a, w), ratchet_cap)``
         before the withdrawal/surrender decision.
      2. For ``glwb_mode=False`` (GMWB / Ratchet GMWB):
         ``G = contract.g_step``, ``w_post = (w - gamma)^+``, ``a_post = (a_eff - gamma)^+``,
         cashflow ``f(gamma; G, kappa)``, surrender ``S_surr(w, a_eff; G, kappa)``.
      3. For ``glwb_mode=True`` (GLWB / Ratchet GLWB):
         ``G(a_eff) = contract.guaranteed_rate * a_eff * contract.dt``.
         For ``gamma <= G(a_eff)``: ``a_post = a_eff`` (paid even when ``w == 0``).
         For ``gamma > G(a_eff)``: ``a_post = a_eff * (w - gamma)^+ / max(w - G(a_eff), 1e-12)``.
         Surrender: ``w - kappa * max(w - min(G(a_eff), w), 0)``.

    Returns:
        ``(V_minus, gamma_star, regime_code)`` in the broadcast shape, where ``regime_code``
        is ``int64`` with ``0=Hold, 1=Guaranteed, 2=Excess, 3=Surrender``.
    """
    extras = [x for x in (v, r, mu) if x is not None]
    state = torch.broadcast_tensors(w, a, *extras)
    shape = state[0].shape
    w_flat, a_flat, *z_flat = (x.reshape(-1) for x in state)
    dtype = w_flat.dtype
    tie_tol = _tie_tol(dtype)
    kappa = float(contract.surrender_penalty)

    w_eff = w_flat.clamp(min=0.0)
    a_in = a_flat.clamp(min=0.0)
    if enable_ratchet:
        a_eff = torch.clamp(torch.maximum(a_in, w_eff), max=float(ratchet_cap))
    else:
        a_eff = a_in

    if glwb_mode:
        g_eff = (contract.guaranteed_rate * contract.dt) * a_eff
        gammas = _glwb_candidate_withdrawals(w_eff, a_eff, g_eff, n_gamma=n_gamma)
        if refine_steps and n_gamma < 6:
            # Small GLWB grids omit the wealth kink inside the guaranteed branch.
            gammas = torch.cat((gammas, torch.minimum(w_eff, g_eff)[:, None]), dim=1)
        surr_val = w_eff - kappa * torch.clamp(w_eff - torch.minimum(g_eff, w_eff), min=0.0)
        g_limit = g_eff
    else:
        g_step = float(contract.g_step)
        gammas = build_candidate_withdrawals(w_eff, a_eff, g_step, n_grid=n_gamma)
        if g_step > 0.0 and a_eff.numel():
            a_top = float(ratchet_cap) if enable_ratchet else float(a_eff.max())
            j = torch.arange(math.ceil(a_top / g_step - 1e-9) + 1, dtype=dtype, device=w_flat.device)
            breaks = (a_eff[:, None] - j * g_step).clamp(min=0.0)
            # Rounding must not turn the free withdrawal G into one just beside it.
            breaks = torch.where((breaks - g_step).abs() <= tie_tol, g_step, breaks)
            gammas = torch.cat((gammas, torch.minimum(breaks, a_eff[:, None])), dim=1)
        surr_val = surrender_payoff(w_eff, a_eff, g_step, kappa)
        g_limit = torch.full_like(a_eff, g_step)

    def objective(actions: Tensor) -> Tensor:
        wp = (w_eff[:, None] - actions).clamp_min(0)
        if glwb_mode:
            excess = (actions > g_limit[:, None] + 1e-12) & (a_eff[:, None] > 1e-12)
            denom = (w_eff - g_limit).clamp_min(1e-12)[:, None]
            ap = torch.where(excess, a_eff[:, None] * wp / denom, a_eff[:, None])
        else:
            ap = (a_eff[:, None] - actions).clamp_min(0)
        factors = [x.repeat_interleave(actions.shape[1]) for x in z_flat]
        chunks = zip(*(x.flatten().split(chunk_size) for x in (wp, ap, *factors)))
        continuation = torch.cat([eval_next_fn(*c).reshape(-1).to(dtype) for c in chunks])
        exhausted = (wp <= 1e-7) & (ap <= 1e-7)
        cash = withdrawal_cashflow(actions, g_limit[:, None], kappa)
        return cash + continuation.view_as(actions).masked_fill(exhausted, 0.0)

    if refine_steps < 0:
        raise ValueError("refine_steps must be nonnegative")
    best, idx = objective(gammas).max(dim=1)
    gamma = gammas.gather(1, idx[:, None])[:, 0]
    if refine_steps:
        # The grid is unsorted with duplicate kinks. Strict neighbors partition
        # the search at every kink, including when the winner itself is one.
        center = gamma[:, None]
        left = gammas.masked_fill(gammas >= center, 0.0).amax(1)
        right = gammas.masked_fill(gammas <= center, torch.inf).amin(1)
        right = torch.where(right.isfinite(), right, gamma)
        lo, hi = torch.stack((left, gamma), 1), torch.stack((gamma, right), 1)
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        x, y = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        fx, fy = objective(torch.cat((x, y), 1)).chunk(2, dim=1)
        for _ in range(2 * refine_steps):
            # Reuse one evaluation after each contraction.
            keep_left = fx >= fy
            lo, hi = torch.where(keep_left, lo, x), torch.where(keep_left, y, hi)
            width = ratio * (hi - lo)
            new = torch.where(keep_left, hi - width, lo + width)
            score = objective(new)
            x, y = torch.where(keep_left, new, y), torch.where(keep_left, x, new)
            fx, fy = torch.where(keep_left, score, fy), torch.where(keep_left, fx, score)
        scores = torch.cat((best[:, None], fx, fy), 1)
        actions = torch.cat((center, x, y), 1)
        best, idx = scores.max(1)
        gamma = actions.gather(1, idx[:, None])[:, 0]

    surrender = (surr_val > best + tie_tol) & (w_eff > 1e-6)
    regime = (gamma > _GAMMA_TOL).long() + (gamma > g_limit + _GAMMA_TOL).long()
    regime = regime.masked_fill(surrender, REGIME_SURRENDER)
    gamma = gamma.masked_fill(surrender, 0.0)
    value = torch.where(surrender, surr_val, best)
    return value.reshape(shape), gamma.reshape(shape), regime.reshape(shape)


# ----------------------------------------------------------- period network


class FLRatchetPeriodNet(nn.Module):
    """Single-period value network using a modified, plain or weight-factorized MLP.

    For period ``k = M`` (``use_put_baseline=True``):
        ``V = slope_M * exp(-alpha * tau) * w + Put(tau, w; K(a)) + tau * MLP(x_norm)``
    where ``K(a) = a - kappa * max(a - G_eff(a), 0)`` matches ``FD2DRatchetSolver`` verbatim.

    For period ``k < M`` (``use_put_baseline=False``):
        ``V = slope_k * exp(-alpha * tau) * w + MLP(x_norm)``

    Because the High-Water-Mark Ratchet caps ``a_eff <= ratchet_cap``, once ``w >> ratchet_cap``
    the asymptotic slope in ``w`` remains ``slope_k * exp(-alpha * tau)`` for all variants
    (Plain GMWB, Ratchet GMWB, GLWB, and Ratchet GLWB).
    """

    def __init__(
        self,
        dim: int,
        slope: float,
        alpha: float,
        low: Sequence[float],
        high: Sequence[float],
        hidden_dim: int = 48,
        num_layers: int = 3,
        activation: str = "silu",
        use_put_baseline: bool = False,
        bs_r: float = 0.0,
        bs_sigma: float = 0.0,
        g_step: float = 0.10,
        guaranteed_rate: float = 0.10,
        dt: float = 1.0,
        kappa: float = 0.10,
        glwb_mode: bool = False,
        dtype: torch.dtype = torch.float64,
        arch: str = "modified_mlp",
    ) -> None:
        super().__init__()
        if dim not in _FACTORS:
            raise ValueError(f"dim must be 2 or 4, got {dim}")
        if len(low) != dim + 1 or len(high) != dim + 1:
            raise ValueError(f"low and high must have length {dim + 1}")

        self.dim = int(dim)
        self.slope = float(slope)
        self.alpha = float(alpha)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.activation = str(activation)
        self.use_put_baseline = bool(use_put_baseline)
        self.plain_correction: Callable[[Tensor], Tensor] | None = None
        self.bs_r = float(bs_r)
        self.bs_sigma = float(bs_sigma)
        self.g_step = float(g_step)
        self.guaranteed_rate = float(guaranteed_rate)
        self.dt = float(dt)
        self.kappa = float(kappa)
        self.glwb_mode = bool(glwb_mode)

        x_low = torch.as_tensor(low, dtype=dtype)
        x_high = torch.as_tensor(high, dtype=dtype)
        if not bool((x_high > x_low).all()):
            raise ValueError("every upper bound in high must strictly exceed low")
        self.register_buffer("x_low", x_low)
        self.register_buffer("x_high", x_high)

        sizes = [self.dim + 1] + [self.hidden_dim] * self.num_layers + [1]
        self.arch = arch
        if arch == "modified_mlp":
            self.mlp = fl.ModifiedMLP(sizes, activation=self.activation)
        elif arch in ("mlp", "rwf_mlp"):
            self.mlp = fl.mlp(sizes, activation=self.activation)
            if arch == "rwf_mlp":
                for i, layer in enumerate(self.mlp):
                    if isinstance(layer, nn.Linear):
                        self.mlp[i] = fl.RWFLinear(layer.in_features, layer.out_features)
        else:
            raise ValueError(f"Unknown ratchet architecture {arch!r}")
        self.mlp.to(dtype=dtype)
        self.reset_parameters()

    @property
    def dtype(self) -> torch.dtype:
        return self.x_low.dtype

    @property
    def device(self) -> torch.device:
        return self.x_low.device

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Reset all MLP weights; zero output layer on Period M so initial correction is 0."""
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, fl.RWFLinear):
                # W = exp(s) * V. Initialize the effective weight, not a temporary view.
                module.s.normal_(0.5, 0.1)
                nn.init.xavier_normal_(module.V).mul_(torch.exp(-module.s))
                module.bias.zero_()
        out = self.mlp.out if self.arch == "modified_mlp" else self.mlp[-1]
        weight = out.V if isinstance(out, fl.RWFLinear) else out.weight
        weight.mul_(0.0 if self.use_put_baseline else 0.1)

        if self.premium:
            out.bias.fill_(-4.)

    @property
    def premium(self) -> bool:
        return self.plain_correction is not None

    def _columns(self, coords: Sequence[Tensor]) -> list[Tensor]:
        if len(coords) != self.dim + 1 or any(c is None for c in coords):
            raise ValueError(f"a {self.dim}D period network requires {self.dim + 1} coordinates")
        return [c.reshape(-1, 1).to(device=self.device, dtype=self.dtype) for c in coords]

    def strike(self, a: Tensor) -> Tensor:
        """Effective maturity guarantee strike ``K(a) = a - kappa * max(a - G_eff(a), 0)``."""
        g_eff = (self.guaranteed_rate * self.dt) * a if self.glwb_mode else self.g_step
        return a - self.kappa * torch.clamp(a - g_eff, min=0.0)

    def baseline_from_x(self, x: Tensor) -> Tensor:
        """Parameter-free analytical baseline evaluated on stacked ``x = (tau, w, a, *z)``."""
        tau = x[:, 0:1]
        w = x[:, 1:2]
        a = x[:, 2:3]
        linear = self.slope * torch.exp(-self.alpha * tau) * w
        if not self.use_put_baseline:
            return linear

        tau64, w64, a64 = tau.double(), w.double(), a.double()
        k64 = self.strike(a64)
        if self.dim == 2:
            rate: Tensor | float = self.bs_r
            sigma: Tensor | float = self.bs_sigma
        else:
            sigma = x[:, 3:4].double().clamp(min=1e-4).sqrt()
            rate = x[:, 4:5].double()
        put = bs_put_baseline(tau64, w64, k64, rate, self.alpha, sigma).to(x.dtype)
        return linear + put

    def baseline(self, *coords: Tensor) -> Tensor:
        """Parameter-free analytical baseline accepting positional coordinate tensors."""
        cols = self._columns(coords)
        return self.baseline_from_x(torch.cat(cols, dim=1))

    def baseline_value_and_greeks(self, x: Tensor, include_a: bool = False) -> dict[str, Tensor]:
        """Exact analytical value and Greeks of the baseline on ``x = (tau, w, a, *z)``."""
        tau64 = x[:, 0].double()
        w64 = x[:, 1].double()
        a64 = x[:, 2].double()
        exp_a = torch.exp(-self.alpha * tau64)

        val = self.slope * exp_a * w64
        delta = self.slope * exp_a
        gamma = torch.zeros_like(w64)
        vega_v = torch.zeros_like(w64) if self.dim == 4 else None
        rho = torch.zeros_like(w64) if self.dim == 4 else None

        if self.use_put_baseline:
            k64 = self.strike(a64)
            if self.dim == 2:
                rate = torch.full_like(w64, self.bs_r)
                sigma = torch.full_like(w64, self.bs_sigma)
            else:
                v64 = x[:, 3].double()
                sigma = v64.clamp(min=1e-4).sqrt()
                rate = x[:, 4].double()

            pv_k = k64 * torch.exp(-rate * tau64)
            pv_w = w64 * exp_a
            intrinsic = torch.relu(pv_k - pv_w)
            in_money = pv_k > pv_w

            regular = (
                (tau64 > _PUT_EPS)
                & (w64 > _PUT_EPS)
                & (k64 > _PUT_EPS)
                & (sigma > _PUT_EPS)
            )
            ones = torch.ones_like(w64)
            tau_s = torch.where(regular, tau64, ones)
            w_s = torch.where(regular, w64, ones)
            k_s = torch.where(regular, k64, ones)
            sigma_s = torch.where(regular, sigma, ones)

            sqrt_tau = torch.sqrt(tau_s)
            total_vol = sigma_s * sqrt_tau
            d1 = (torch.log(w_s) - torch.log(k_s) + (rate - self.alpha) * tau_s) / total_vol + 0.5 * total_vol
            d2 = d1 - total_vol
            nd1_neg = 0.5 * torch.erfc(d1 / _SQRT_2)
            nd2_neg = 0.5 * torch.erfc(d2 / _SQRT_2)
            pdf_d1 = _INV_SQRT_2PI * torch.exp(-0.5 * d1.square())

            put_val = torch.where(regular, pv_k * nd2_neg - pv_w * nd1_neg, intrinsic)
            put_delta = torch.where(
                regular,
                -exp_a * nd1_neg,
                torch.where(in_money, -exp_a, torch.zeros_like(w64)),
            )
            put_gamma = torch.where(
                regular,
                exp_a * pdf_d1 / (w_s * total_vol),
                torch.zeros_like(w64),
            )
            val = val + put_val
            delta = delta + put_delta
            gamma = gamma + put_gamma

            if self.dim == 4:
                assert vega_v is not None and rho is not None
                v64 = x[:, 3].double()
                put_vega_sigma = torch.where(
                    regular,
                    w_s * exp_a * pdf_d1 * sqrt_tau,
                    torch.zeros_like(w64),
                )
                vega_v = torch.where(v64 > 1e-4, put_vega_sigma / (2.0 * sigma_s), torch.zeros_like(w64))
                rho = torch.where(
                    regular,
                    -tau_s * pv_k * nd2_neg,
                    torch.where(in_money, -tau64 * pv_k, torch.zeros_like(w64)),
                )

        out: dict[str, Tensor] = {
            "V": val.to(x.dtype),
            "delta": delta.to(x.dtype),
            "gamma": gamma.to(x.dtype),
        }
        if include_a:
            if not self.use_put_baseline:
                out["V_a"] = torch.zeros_like(x[:, 2])
            else:
                if self.glwb_mode:
                    dk = 1. - self.kappa * max(1. - self.guaranteed_rate * self.dt, 0.)
                else:
                    dk = 1. - self.kappa * (a64 >= self.g_step).to(a64)
                prob = torch.where(regular, nd2_neg, in_money.to(a64))
                out["V_a"] = (torch.exp(-rate * tau64) * prob * dk).to(x.dtype)
        if self.dim == 4:
            assert vega_v is not None and rho is not None
            out["vega_v"] = vega_v.to(x.dtype)
            out["rho"] = rho.to(x.dtype)
        return out

    def correction_from_x(self, x: Tensor) -> Tensor:
        """Trainable network correction on stacked ``x`` (compatible with ``fltorch.Jet``)."""
        x_norm = 2.0 * (x - self.x_low) / (self.x_high - self.x_low) - 1.0
        if self.premium:
            # Bounded wealth feature keeps both the premium and its tail slope finite.
            gate = torch.tanh(x[:, 1:2])
            features = torch.cat((x_norm[:, :1], 2 * gate - 1, x_norm[:, 2:]), dim=1)
            return gate * nn.functional.softplus(self.mlp(features))
        out = self.mlp(x_norm)
        return x[:, :1] * out if self.use_put_baseline else out

    def correction(self, *coords: Tensor) -> Tensor:
        """Trainable network correction accepting positional coordinate tensors."""
        cols = self._columns(coords)
        return self.correction_from_x(torch.cat(cols, dim=1))

    def forward(
        self,
        tau: Tensor,
        w: Tensor,
        a: Tensor,
        v: Tensor | None = None,
        r: Tensor | None = None,
    ) -> Tensor:
        coords = (tau, w, a, v, r)[: self.dim + 1]
        cols = self._columns(coords)
        x = torch.cat(cols, dim=1)
        base = self.baseline_from_x(x)
        if self.plain_correction is not None:
            base = base + self.plain_correction(x)
        return base + self.correction_from_x(x)


# ------------------------------------------------------ collocation bundle


@dataclass
class _CollocationBatch:
    """Precomputed collocation tensors and affine baseline sources for one period."""

    x_pde: Tensor
    A_pde: Tensor
    b_pde: Tensor
    disc_pde: Tensor
    src_pde: Tensor
    w_tau: Tensor

    # w = 0: a PDE residual, or exact values ``tgt_w0`` for the correction when available.
    x_w0: Tensor
    A_w0: Tensor | None
    b_w0: Tensor | None
    disc_w0: Tensor | None
    src_w0: Tensor | None
    tgt_w0: Tensor | None

    x_wmax: Tensor
    A_wmax: Tensor
    src_wmax: Tensor

    x_term: Tensor | None
    tgt_term: Tensor | None

    x_zero: Tensor
    x_a0: Tensor | None
    plain_slopes: tuple[Tensor, Tensor] | None = None


def _snapshot(
    net: nn.Module, opt: fl.LevenbergMarquardt
) -> tuple[dict[str, Tensor], dict[str, Any] | None]:
    """Copies of the network and optimizer states, the latter ``None`` if not supported."""
    state = {name: t.detach().clone() for name, t in net.state_dict().items()}
    if not (hasattr(opt, "state_dict") and hasattr(opt, "load_state_dict")):
        return state, None
    return state, copy.deepcopy(opt.state_dict())


# --------------------------------------------------------------- main solver


class FLRatchetQVIPINN:
    """2D & 4D Forward-Laplacian LM QVI-PINN for Ratchet GMWB and Pro-Rata GLWB."""

    REGIME_HOLD = REGIME_HOLD
    REGIME_GUARANTEED = REGIME_GUARANTEED
    REGIME_EXCESS = REGIME_EXCESS
    REGIME_SURRENDER = REGIME_SURRENDER

    def __init__(
        self,
        dim: int = 4,
        contract: GMWBContract | None = None,
        market_params: BlackScholesParams | HestonHWParams | None = None,
        bounds: DomainBounds | None = None,
        mortality_age_x0: float | None = 65.0,
        enable_ratchet: bool = True,
        ratchet_cap: float = 2.0,
        glwb_mode: bool = False,
        hidden_dim: int = 48,
        num_layers: int = 3,
        activation: str = "silu",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        arch: str = "modified_mlp",
        use_depleted_dp: bool = True,
        plain_reference_model: FLRatchetQVIPINN | None = None,
    ) -> None:
        """``use_depleted_dp=False`` keeps the networks at ``w = 0`` for counterfactual runs.

        A plain reference enables structural dominance for ratchet GMWB. Both models
        must use the exact depleted boundary. Newly trained plain GMWBs include the
        full ratchet cap so their last period is valid after a benefit-base reset.
        """
        if dim not in _FACTORS:
            raise ValueError(f"dim must be 2 or 4, got {dim}")
        market_type = BlackScholesParams if dim == 2 else HestonHWParams
        if market_params is None:
            market_params = market_type()
        elif not isinstance(market_params, market_type):
            raise TypeError(f"dim={dim} requires {market_type.__name__}, got {type(market_params).__name__}")

        self.dim = int(dim)
        self.factors: tuple[str, ...] = _FACTORS[self.dim]
        self.contract: GMWBContract = GMWBContract() if contract is None else contract
        self.market_params: BlackScholesParams | HestonHWParams = market_params
        self.bounds: DomainBounds = DomainBounds() if bounds is None else bounds
        self.enable_ratchet: bool = bool(enable_ratchet)
        self.ratchet_cap: float = float(ratchet_cap)
        self.glwb_mode: bool = bool(glwb_mode)
        self.hidden_dim: int = int(hidden_dim)
        self.num_layers: int = int(num_layers)
        self.activation: str = str(activation)
        self.arch = arch
        self.dtype: torch.dtype = dtype
        self.device: torch.device = get_device() if device is None else torch.device(device)

        if self.ratchet_cap <= 0.0:
            raise ValueError(f"ratchet_cap must be > 0, got {self.ratchet_cap}")
        if self.enable_ratchet and self.ratchet_cap < self.contract.a0_norm - 1e-12:
            raise ValueError(
                f"ratchet_cap ({self.ratchet_cap}) must be >= contract.a0_norm ({self.contract.a0_norm})"
            )

        if mortality_age_x0 is not None:
            self.mortality_age_x0: float | None = float(mortality_age_x0)
        elif self.dim == 4 and isinstance(market_params, HestonHWParams) and market_params.mortality_age_x0 is not None:
            self.mortality_age_x0 = float(market_params.mortality_age_x0)
        else:
            self.mortality_age_x0 = None

        # Effective spatial box matching FD2DRatchetSolver (with extended w_max if cap > 2)
        self.a_min_eff: float = 0.0 if self.enable_ratchet else float(self.bounds.a_min)
        # A plain reference must see post-ratchet guarantees up to the cap,
        # including in the shared last period. Old saves restore their trained box.
        if self.enable_ratchet:
            self.a_max_eff: float = self.ratchet_cap
        else:
            self.a_max_eff = max(float(self.bounds.a_max), float(self.contract.a0_norm),
                                 0. if self.glwb_mode else self.ratchet_cap)

        self.w_min_eff: float = float(self.bounds.w_min)
        if self.enable_ratchet:
            self.w_max_eff: float = max(float(self.bounds.w_max), self.ratchet_cap + 2.0)
        else:
            self.w_max_eff = float(self.bounds.w_max)

        self.use_depleted_dp: bool = bool(use_depleted_dp)
        self.depleted_dp: DepletedGMWBDP | None = None
        if not self.glwb_mode:
            self.depleted_dp = DepletedGMWBDP(
                self.dim, self.contract, market_params, a_max=self.a_max_eff,
                mortality_age_x0=self.mortality_age_x0, device=self.device,
            )

        self.slopes: np.ndarray = asymptotic_slopes(self.contract)
        self.history: dict[str, Any] = {}
        self.last_optimizer: fl.LevenbergMarquardt | None = None

        c = self.contract
        box = [(0.0, c.dt)] + [self._range(name) for name in ("w", "a", *self.factors)]
        low, high = zip(*box)

        self.period_nets = nn.ModuleDict()
        for k in range(1, c.n_periods + 1):
            self.period_nets[str(k)] = FLRatchetPeriodNet(
                dim=self.dim,
                slope=float(self.slopes[k]),
                alpha=c.fee_rate,
                low=low,
                high=high,
                hidden_dim=self.hidden_dim,
                num_layers=self.num_layers,
                activation=self.activation,
                arch=self.arch,
                use_put_baseline=(k == c.n_periods),
                bs_r=market_params.r if self.dim == 2 else 0.0,
                bs_sigma=market_params.sigma if self.dim == 2 else 0.0,
                g_step=c.g_step,
                guaranteed_rate=c.guaranteed_rate,
                dt=c.dt,
                kappa=c.surrender_penalty,
                glwb_mode=self.glwb_mode,
                dtype=self.dtype,
            )
        self.period_nets.to(device=self.device, dtype=self.dtype)

        self.plain_reference_model = None
        if plain_reference_model is not None:
            ref = plain_reference_model
            if not self.enable_ratchet or self.glwb_mode or ref.enable_ratchet or ref.glwb_mode:
                raise ValueError("Expected a ratchet GMWB and a plain GMWB reference")
            for name in ("dim", "contract", "market_params", "ratchet_cap", "mortality_age_x0"):
                if getattr(self, name) != getattr(ref, name):
                    raise ValueError(f"Plain reference mismatch in {name}")
            if not self.use_depleted_dp or not ref.use_depleted_dp:
                raise ValueError("Structural dominance requires depleted DP")
            if self.dtype != ref.dtype or self.w_min_eff != 0 or ref.w_min_eff != 0:
                raise ValueError("Expected matching precision and zero minimum wealth")
            if any(self._range(z) != ref._range(z) for z in self.factors):
                raise ValueError("Expected matching market factor bounds")
            # Snapshot independently of the caller and keep frozen weights out of LM.
            frozen = copy.copy(ref)
            frozen.device = self.device
            frozen.last_optimizer = None
            frozen.period_nets = copy.deepcopy(ref.period_nets).to(self.device).requires_grad_(False)
            frozen.depleted_dp = self.depleted_dp
            self.plain_reference_model = frozen
            for k in range(1, c.n_periods):
                net = self.period_nets[str(k)]
                # A bound method keeps the frozen module out of trainable parameters.
                net.plain_correction = frozen.period_nets[str(k)].correction_from_x
                net.reset_parameters()
            self.period_nets[str(c.n_periods)] = frozen.period_nets[str(c.n_periods)]

    def _range(self, name: str) -> tuple[float, float]:
        if name == "w":
            return self.w_min_eff, self.w_max_eff
        if name == "a":
            return self.a_min_eff, self.a_max_eff
        return float(getattr(self.bounds, f"{name}_min")), float(getattr(self.bounds, f"{name}_max"))

    @property
    def _active_dp(self) -> DepletedGMWBDP | None:
        """The depleted-account table, or ``None`` for GLWB and when it is switched off."""
        return self.depleted_dp if self.use_depleted_dp else None

    @property
    def has_mortality(self) -> bool:
        if self.mortality_age_x0 is not None:
            return True
        if self.dim == 2:
            assert isinstance(self.market_params, BlackScholesParams)
            return self.market_params.mortality_rate > 0.0
        return False

    def _lambda_at(self, period_k: int, tau: Tensor) -> Tensor:
        """Mortality hazard lambda(t_k - tau) of shape ``(N,)``."""
        if self.mortality_age_x0 is not None:
            t_end = period_k * self.contract.dt
            return gompertz_mortality(t_end - tau, self.mortality_age_x0)
        if self.dim == 2:
            assert isinstance(self.market_params, BlackScholesParams)
            return torch.full_like(tau, float(self.market_params.mortality_rate))
        return torch.zeros_like(tau)

    # ------------------------------------------------- PDE operator assembly

    def _pde_coeffs(self, period_k: int, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Build ``(A, drift, disc = r + lam, lam)`` for ``fl.forward_operator``."""
        tau, w = x[:, 0], x[:, 1]
        lam = self._lambda_at(period_k, tau)
        alpha = float(self.contract.fee_rate)

        if self.dim == 2:
            assert isinstance(self.market_params, BlackScholesParams)
            r_val = float(self.market_params.r)
            sigma = float(self.market_params.sigma)
            A = (sigma * sigma * w.square()).unsqueeze(1)
            drift = ((r_val - alpha) * w).unsqueeze(1)
            disc = r_val + lam
            return A, drift, disc, lam

        assert isinstance(self.market_params, HestonHWParams)
        p = self.market_params
        v = x[:, 3]
        r = x[:, 4]
        v_pos = v.clamp(min=0.0)
        vol = v_pos.sqrt()
        n = x.shape[0]
        A = torch.zeros((n, 3, 3), dtype=x.dtype, device=x.device)
        A[:, 0, 0] = v_pos * w.square()
        A[:, 1, 1] = (p.xi ** 2) * v_pos
        A[:, 2, 2] = p.sigma_r ** 2
        cov_wv = p.rho_sv * p.xi * v_pos * w
        cov_wr = p.rho_sr * p.sigma_r * vol * w
        cov_vr = p.rho_vr * p.xi * p.sigma_r * vol
        A[:, 0, 1] = cov_wv
        A[:, 1, 0] = cov_wv
        A[:, 0, 2] = cov_wr
        A[:, 2, 0] = cov_wr
        A[:, 1, 2] = cov_vr
        A[:, 2, 1] = cov_vr

        drift = torch.stack(
            [
                (r - alpha) * w,
                p.kappa_v * (p.theta_v - v),
                p.kappa_r * (p.theta_r - r),
            ],
            dim=1,
        )
        disc = r + lam
        return A, drift, disc, lam

    def _pde_dims(self) -> list[int]:
        return [1] if self.dim == 2 else [1, 3, 4]

    def _plain_x(self, x: Tensor) -> Tensor:
        ref = self.plain_reference_model
        y = x.clone()
        y[:, 1] = y[:, 1].clamp(*ref._range("w"))
        y[:, 2] = y[:, 2].clamp(*ref._range("a"))
        return y

    @torch.no_grad()
    def _training_base(self, k: int, x: Tensor) -> Tensor:
        net = self.period_nets[str(k)]
        base = net.baseline_from_x(x)[:, 0]
        if net.premium:
            ref = self.plain_reference_model
            base = base + net.plain_correction(self._plain_x(x))[:, 0]
            depleted = x[:, 1] <= _DEPLETED_TOL
            ids = depleted.nonzero()[:, 0]
            if len(ids):
                rate = x[ids, 4] if self.dim == 4 else None
                base[ids] = ref.depleted_dp.eval(k, x[ids, 0], x[ids, 2], rate)
        return base

    @torch.no_grad()
    def _plain_operator(self, k, x, curvature=False):
        ref = self.plain_reference_model
        y = self._plain_x(x)
        tail = x[:, 1] > ref.w_max_eff
        fn = ref.period_nets[str(k)].correction_from_x
        if curvature:
            d = fl.forward_operator(fn, y, A=x.new_tensor([2.]), dims=[1], grad=True)
            return d.lap[:, 0].masked_fill(tail, 0.), d
        # The linear part extends unchanged. Only the frozen correction is flat in the tail.
        A, b, disc, _ = self._pde_coeffs(k, x)
        A[tail, 0] = 0.
        if self.dim == 4:
            A[tail, :, 0] = 0.
        b[tail, 0] = 0.
        d = fl.forward_operator(fn, y, A=A, drift=b, dims=self._pde_dims(), grad=True)
        return d.grad[:, 0, 0] - d.lap[:, 0] + disc * d.value[:, 0], d

    def _baseline_pde_source(
        self, period_k: int, x: Tensor, lam: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return ``(res_baseline, d2_baseline_dw2)`` of shape ``(N,)``."""
        net: FLRatchetPeriodNet = self.period_nets[str(period_k)]  # type: ignore[assignment]
        if not net.use_put_baseline:
            # B = s_k * exp(-alpha * tau) * w => D(B) - lam * w = lam * (B - w), B_ww = 0
            B = net.baseline_from_x(x)[:, 0]
            return lam * (B - x[:, 1]), torch.zeros_like(B)

        alpha = float(self.contract.fee_rate)
        t_end = period_k * self.contract.dt
        if self.dim == 2:
            assert isinstance(self.market_params, BlackScholesParams)
            res, _, grads = bs_2d_pde_residual(
                net.baseline,
                x[:, 0],
                x[:, 1],
                x[:, 2],
                alpha,
                self.market_params,
                lam_override=lam,
                create_graph=False,
            )
        else:
            assert isinstance(self.market_params, HestonHWParams)
            res, _, grads = heston_hw_4d_pde_residual(
                net.baseline,
                x[:, 0],
                x[:, 1],
                x[:, 2],
                x[:, 3],
                x[:, 4],
                alpha,
                self.market_params,
                period_t_end=t_end,
                lam_override=lam,
                create_graph=False,
            )
        return res[:, 0].to(x.dtype), grads["V_ww"][:, 0].to(x.dtype)

    # ---------------------------------------------- Sobol + Ratchet sampling

    def _sample_sobol_states(self, n: int, sobol_seed: int, gen: torch.Generator) -> Tensor:
        """Scrambled Sobol QMC points with extra density along ``w ≈ a`` and ``w ≈ ratchet_cap``."""
        if n <= 0:
            return torch.empty((0, self.dim + 1), dtype=self.dtype, device=self.device)

        engine = torch.quasirandom.SobolEngine(
            dimension=self.dim + 1, scramble=True, seed=int(sobol_seed)
        )
        u = engine.draw(n, dtype=torch.float64).to(device=self.device, dtype=self.dtype)

        dt = self.contract.dt
        w_lo, w_hi = self._range("w")
        a_lo, a_hi = self._range("a")

        # tau: 35% quadratically concentrated near tau = 0
        pick_tau = torch.rand(n, generator=gen, device=self.device, dtype=self.dtype)
        u_tau = torch.where(pick_tau < 0.35, u[:, 0].square(), u[:, 0])
        tau = dt * (_TAU_MIN + (1.0 - _TAU_MIN) * u_tau)

        # a: spans [a_lo, a_hi] with atoms at 0, a0_norm, a_hi + small-a kink emphasis
        a = a_lo + (a_hi - a_lo) * (1.12 * u[:, 2] - 0.04).clamp(0.0, 1.0)
        pick_a = torch.rand(n, generator=gen, device=self.device, dtype=self.dtype)
        g_ref = float(self.contract.g_step)
        low_a = (a_lo + 2.0 * g_ref * u[:, 2]).clamp(max=a_hi)
        a = torch.where(pick_a < 0.12, low_a, a)
        # Anchor inception benefit base a = a0_norm = 1.0 on ~6% of rows
        a = torch.where((pick_a >= 0.12) & (pick_a < 0.18), torch.full_like(a, self.contract.a0_norm), a)

        # Retain broad coverage and add narrow bands around the payoff kinks.
        pick_w = torch.rand(n, generator=gen, device=self.device, dtype=self.dtype)
        w_unif = w_lo + (w_hi - w_lo) * u[:, 1]
        lower_hi = min(w_hi, max(1.6, 1.4 * a_hi))
        w_low = w_lo + (lower_hi - w_lo) * u[:, 1]

        if self.enable_ratchet:
            diag_spread = (0.02 + 0.09 * a) * torch.randn(
                n, generator=gen, device=self.device, dtype=self.dtype
            )
            w_diag = (a + diag_spread).clamp(w_lo, w_hi)
            cap_spread = 0.12 * torch.randn(
                n, generator=gen, device=self.device, dtype=self.dtype
            )
            w_cap = (self.ratchet_cap + cap_spread).clamp(w_lo, w_hi)

            w = w_unif
            w = torch.where(pick_w < 0.65, w_low, w)
            w = torch.where(pick_w < 0.40, w_diag, w)
            w = torch.where(pick_w < 0.15, w_cap, w)
        else:
            elbow_spread = (0.03 + 0.25 * a) * torch.randn(
                n, generator=gen, device=self.device, dtype=self.dtype
            )
            w_elbow = (a + elbow_spread).clamp(w_lo, w_hi)
            w = w_unif
            w = torch.where(pick_w < 0.65, w_low, w)
            w = torch.where(pick_w < 0.30, w_elbow, w)

        a = a.clamp(a_lo, a_hi)
        strike = self.period_nets["1"].strike(a)
        # Reuse the Sobol wealth coordinate within each randomly chosen stratum.
        near_strike = strike + (0.03 + 0.10 * a) * (2 * u[:, 1] - 1)
        w = torch.where((pick_w >= 0.40) & (pick_w < 0.53), near_strike, w)
        depleted = w_lo + max(0.0, min(0.6, w_hi) - w_lo) * u[:, 1]
        w = torch.where((pick_w >= 0.65) & (pick_w < 0.75), depleted, w)
        cols = [tau, w.clamp(w_lo, w_hi), a]
        for idx, name in enumerate(self.factors, start=3):
            lo, hi = self._range(name)
            cols.append(lo + (hi - lo) * u[:, idx])
        return torch.stack(cols, dim=1)

    def _sample_pool(
        self, n: int, sobol_seed: int, gen: torch.Generator, inception_fraction: float
    ) -> tuple[Tensor, Tensor]:
        """``n`` rows, and the leading ones among them that every RAD refresh keeps.

        A share ``inception_fraction`` lies in a small box around the inception state. The strata
        on and next to ``w = 0`` need no protection here: ``_build_collocation_batch`` adds them
        to every pool. Reserving further low-wealth rows made short 2D fits worse.
        """
        n_inc = round(inception_fraction * n)
        x = self._sample_sobol_states(n_inc, sobol_seed + 5, gen)
        if n_inc:
            center = [self.contract.w0, self.contract.a0_norm]
            if self.dim == 4:
                assert isinstance(self.market_params, HestonHWParams)
                center += [self.market_params.v0, self.market_params.r0]
            radius = x.new_tensor([0.15, 0.15, 0.015, 0.015][: self.dim])
            u = torch.rand((n_inc, self.dim), generator=gen, device=self.device, dtype=self.dtype)
            x[:n_inc, 1:] = x.new_tensor(center) + radius * (2.0 * u - 1.0)
        low, high = x.new_tensor([self._range(name) for name in ("w", "a", *self.factors)]).T
        x[:, 1:] = x[:, 1:].clamp(low, high)
        return torch.cat((x, self._sample_sobol_states(n - n_inc, sobol_seed, gen))), x

    def _breakpoint_states(self, u: Tensor) -> Tensor:
        """Map uniform ``u`` to random depleted-account breakpoints ``a = j * G <= a_max``."""
        assert self.depleted_dp is not None
        points = self.depleted_dp.breakpoints.to(self.dtype).clamp(*self._range("a"))
        return points[(u * len(points)).long().clamp(max=len(points) - 1)]

    def _anniversary_anchors(self, n: int, sobol_seed: int, gen: torch.Generator) -> Tensor:
        """Structural anniversary rows on the kinks of the depleted value and of the ratchet.

        A quarter each: ``w = 0, a = j * G``; the neighbourhood of these points; ``w = a``; and
        ``w = ratchet_cap`` (without a ratchet also ``w = a``).
        """
        x = self._sample_sobol_states(n, sobol_seed, gen)
        x[:, 0] = 0.0
        kind = torch.arange(n, device=self.device) % 4
        u = torch.rand((3, n), generator=gen, device=self.device, dtype=self.dtype)
        g_step = self.contract.g_step
        near = kind == 1
        point = self._breakpoint_states(u[0])
        a = torch.where(kind == 0, point, x[:, 2])
        a = torch.where(near, point + 0.2 * g_step * (u[1] - 0.5), a).clamp(*self._range("a"))
        w = torch.where(near, 0.5 * g_step * u[2], torch.zeros_like(a))
        w = torch.where(kind >= 2, a, w)
        if self.enable_ratchet:
            w = w.masked_fill(kind == 3, self.ratchet_cap)
        x[:, 1], x[:, 2] = w.clamp(*self._range("w")), a
        return x

    def _continuation(self, period_k: int) -> Callable[..., Tensor]:
        """Evaluate ``V(t_k^+, w, a, *z)`` from already-trained period ``k + 1``.

        For a depleted GMWB account the exact value replaces the network.
        """
        dp = self._active_dp
        net_next = self.period_nets[str(period_k + 1)]
        dt = self.contract.dt
        w_lo, w_hi = self._range("w")
        a_lo, a_hi = self._range("a")
        slope_next = float(self.slopes[period_k + 1]) * math.exp(-self.contract.fee_rate * dt)

        if self.plain_reference_model is not None:
            plain = self.plain_reference_model._continuation(period_k)
            if not net_next.premium:
                return plain

            def paired(w, a, *z):
                x = self._project_x(dict(tau=torch.full_like(w, dt), w=w, a=a,
                                         **dict(zip(self.factors, z))))
                extra = net_next.correction_from_x(x)[:, 0]
                return plain(w, a, *z) + extra.masked_fill(w <= _DEPLETED_TOL, 0.)

            return paired

        def eval_fn(w: Tensor, a: Tensor, *z: Tensor) -> Tensor:
            w_clamped = w.clamp(w_lo, w_hi)
            a_clamped = a.clamp(a_lo, a_hi)
            tau = torch.full_like(w_clamped, dt)
            z_clamped = [
                zi.clamp(*self._range(name)) for zi, name in zip(z, self.factors)
            ]
            val = net_next(tau, w_clamped, a_clamped, *z_clamped)[:, 0]
            excess = (w - w_hi).clamp(min=0.0)
            val = val + slope_next * excess
            if dp is None:
                return val
            depleted = w <= _DEPLETED_TOL
            exact = dp.eval_continuation(period_k, a, z[1] if self.dim == 4 else None).to(val)
            val = torch.where(depleted, exact, val)
            return val.masked_fill(depleted & (a <= _DEPLETED_TOL), 0.0)

        return eval_fn

    def _build_collocation_batch(
        self,
        period_k: int,
        x_pde: Tensor,
        x_term: Tensor | None,
        n_bc: int,
        n_gamma: int,
        sobol_seed: int,
        gen: torch.Generator,
        refine_steps: int = 0,
    ) -> _CollocationBatch:
        """Assemble PDE coefficients, boundary points, and anniversary impulse targets.

        With the depleted-account table, ``max(4, len(x_term) // 8)`` structural anniversary
        rows from :meth:`_anniversary_anchors` are appended to ``x_term``.
        """
        net: FLRatchetPeriodNet = self.period_nets[str(period_k)]  # type: ignore[assignment]
        c = self.contract
        dt = c.dt

        # Interior PDE
        A_pde, b_pde, disc_pde, lam_pde = self._pde_coeffs(period_k, x_pde)
        src_pde, _ = self._baseline_pde_source(period_k, x_pde, lam_pde)
        plain_slopes = None
        if net.premium:
            plain_source, d = self._plain_operator(period_k, x_pde)
            src_pde = src_pde + plain_source
            ref = self.plain_reference_model
            plain_slopes = (d.grad[:, 0, 1].masked_fill(x_pde[:, 1] > ref.w_max_eff, 0.),
                            d.grad[:, 0, 2].masked_fill(x_pde[:, 2] > ref.a_max_eff, 0.))
        tau_pde = x_pde[:, 0]
        w_tau = torch.sqrt(tau_pde / (tau_pde + _TAU_WEIGHT * dt))

        # Split BC budget cleanly
        n_each = max(16, n_bc // 4)
        bc_raw = self._sample_sobol_states(4 * n_each, sobol_seed + 31, gen)
        x_w0 = bc_raw[:n_each].clone()
        x_w0[:, 1] = self.w_min_eff
        x_wmax = bc_raw[n_each : 2 * n_each].clone()
        x_wmax[:, 1] = self.w_max_eff
        x_zero = bc_raw[2 * n_each : 3 * n_each].clone()
        x_zero[:, 1] = 0.0
        x_zero[:, 2] = 0.0

        # Only impose a = 0 boundary condition when a = 0 remains 0 (no ratchet, or final period M)
        use_a0_bc = (not self.enable_ratchet) or (period_k == c.n_periods)
        if use_a0_bc:
            x_a0: Tensor | None = bc_raw[3 * n_each : 4 * n_each].clone()
            x_a0[:, 2] = 0.0
        else:
            x_a0 = None

        A_w0 = b_w0 = disc_w0 = src_w0 = tgt_w0 = None
        dp = self._active_dp if self.w_min_eff <= _DEPLETED_TOL else None
        if dp is None:
            A_w0, b_w0, disc_w0, lam_w0 = self._pde_coeffs(period_k, x_w0)
            src_w0, _ = self._baseline_pde_source(period_k, x_w0, lam_w0)
        else:
            # Exact values: a quarter of the rows at tau = dt, which the previous period reads,
            # a quarter at tau = 0 (exact by construction in period M), and half in between.
            # Every other group of four rows sits on the breakpoints in a.
            index = torch.arange(n_each, device=self.device)
            x_w0[index % 4 == 1, 0] = dt
            if period_k < c.n_periods:
                x_w0[index % 4 == 3, 0] = 0.0
            u = torch.rand(n_each, generator=gen, device=self.device, dtype=self.dtype)
            x_w0[:, 2] = torch.where(index // 4 % 2 == 0, self._breakpoint_states(u), x_w0[:, 2])
            exact = dp.eval(period_k, x_w0[:, 0], x_w0[:, 2], x_w0[:, 4] if self.dim == 4 else None)
            with torch.no_grad():
                tgt_w0 = torch.zeros_like(exact) if net.premium else exact - net.baseline_from_x(x_w0)[:, 0]

        A_wmax = torch.full((x_wmax.shape[0], 1), 2.0, dtype=self.dtype, device=self.device)
        lam_wmax = self._lambda_at(period_k, x_wmax[:, 0])
        if net.premium:
            src_wmax = self._plain_operator(period_k, x_wmax, curvature=True)[0]
        else:
            _, src_wmax = self._baseline_pde_source(period_k, x_wmax, lam_wmax)

        # Anniversary / terminal data rows (Period M satisfies terminal payoff identically!)
        tgt_term: Tensor | None = None
        if period_k < c.n_periods and x_term is not None and x_term.shape[0] > 0:
            x_term = x_term.clone()
            x_term[:, 0] = 0.0
            if dp is not None:
                n_anchor = max(4, x_term.shape[0] // 8)
                x_term = torch.cat((x_term, self._anniversary_anchors(n_anchor, sobol_seed + 57, gen)))
            z_kwargs = dict(zip(self.factors, x_term[:, 3:].unbind(1)))
            v_minus, _, _ = apply_ratchet_impulse_operator(
                self._continuation(period_k),
                x_term[:, 1],
                x_term[:, 2],
                c,
                **z_kwargs,
                enable_ratchet=self.enable_ratchet,
                ratchet_cap=self.ratchet_cap,
                glwb_mode=self.glwb_mode,
                n_gamma=n_gamma,
                refine_steps=refine_steps,
                chunk_size=131072,
            )
            with torch.no_grad():
                tgt_term = v_minus - self._training_base(period_k, x_term)
        else:
            x_term = None

        return _CollocationBatch(
            plain_slopes=plain_slopes,
            x_pde=x_pde,
            A_pde=A_pde,
            b_pde=b_pde,
            disc_pde=disc_pde,
            src_pde=src_pde,
            w_tau=w_tau,
            x_w0=x_w0,
            A_w0=A_w0,
            b_w0=b_w0,
            disc_w0=disc_w0,
            src_w0=src_w0,
            tgt_w0=tgt_w0,
            x_wmax=x_wmax,
            A_wmax=A_wmax,
            src_wmax=src_wmax,
            x_term=x_term,
            tgt_term=tgt_term,
            x_zero=x_zero,
            x_a0=x_a0,
        )

    def _residual_blocks(
        self,
        period_k: int,
        batch: _CollocationBatch,
        w_term: float = 4.0,
        w_w0: float = 1.0,
        w_wmax: float = 1.0,
        w_zero: float = 4.0,
        w_a0: float = 2.0,
        w_no_arb: float = 0.0,
    ) -> dict[str, Tensor]:
        """Compute weighted residual blocks via ``fl.forward_operator`` (layerwise-compatible)."""
        net: FLRatchetPeriodNet = self.period_nets[str(period_k)]  # type: ignore[assignment]
        dims = self._pde_dims()

        # 1. Interior PDE residual: dR/dtau - (L_0 R - (r + lam) R) + src_baseline
        d_pde = fl.forward_operator(
            net.correction_from_x,
            batch.x_pde,
            A=batch.A_pde,
            drift=batch.b_pde,
            dims=dims,
            grad=True,
        )
        r_pde_raw = (
            d_pde.grad[:, 0, 0]
            - d_pde.lap[:, 0]
            + batch.disc_pde * d_pde.value[:, 0]
            + batch.src_pde
        )
        blocks: dict[str, Tensor] = {
            "pde": batch.w_tau * r_pde_raw
        }

        # 2. w = 0 boundary: exact depleted-account values, or else the degenerate PDE
        if batch.tgt_w0 is not None:
            r_w0_raw = net.correction_from_x(batch.x_w0)[:, 0] - batch.tgt_w0
        else:
            d_w0 = fl.forward_operator(
                net.correction_from_x,
                batch.x_w0,
                A=batch.A_w0,
                drift=batch.b_w0,
                dims=dims,
                grad=True,
            )
            r_w0_raw = (
                d_w0.grad[:, 0, 0]
                - d_w0.lap[:, 0]
                + batch.disc_w0 * d_w0.value[:, 0]
                + batch.src_w0
            )
        blocks["w0"] = math.sqrt(w_w0) * r_w0_raw

        # 3. w = w_max linearity condition: V_ww = 0
        d_wmax = fl.forward_operator(
            net.correction_from_x,
            batch.x_wmax,
            A=batch.A_wmax,
            dims=[1],
            grad=False,
        )
        r_wmax_raw = d_wmax.lap[:, 0] + batch.src_wmax
        blocks["wmax"] = math.sqrt(w_wmax) * r_wmax_raw

        # 4. Anniversary condition at tau = 0 (periods k < M)
        if batch.x_term is not None and batch.tgt_term is not None:
            r_term_raw = net.correction_from_x(batch.x_term)[:, 0] - batch.tgt_term
            blocks["term"] = math.sqrt(w_term) * r_term_raw

        # 5. Exact exhausted contract (w = 0, a = 0) -> V = 0
        r_zero_raw = net.correction_from_x(batch.x_zero)[:, 0]
        blocks["zero"] = math.sqrt(w_zero) * r_zero_raw

        # 6. a = 0 boundary (when applicable: no ratchet, or period M)
        if batch.x_a0 is not None:
            if self.has_mortality:
                # Exact 1-homogeneity in w at a = 0 with mortality: R - w * R_w = 0
                d_a0 = fl.forward_operator(
                    net.correction_from_x,
                    batch.x_a0,
                    A=torch.zeros((batch.x_a0.shape[0], 1), dtype=self.dtype, device=self.device),
                    dims=[1],
                    grad=True,
                )
                r_a0_raw = d_a0.value[:, 0] - batch.x_a0[:, 1] * d_a0.grad[:, 0, 1]
            else:
                r_a0_raw = net.correction_from_x(batch.x_a0)[:, 0]
            blocks["a0"] = math.sqrt(w_a0) * r_a0_raw

        if w_no_arb > 0:
            x = batch.x_pde
            d = fl.forward_operator(net.correction_from_x, x, A=x.new_tensor([2.]),
                                    dims=[1], grad=True)
            base = net.baseline_value_and_greeks(x, include_a=True)
            slopes = [base["delta"] + d.grad[:, 0, 1], base["V_a"] + d.grad[:, 0, 2]]
            if batch.plain_slopes is not None:
                slopes = [s + p for s, p in zip(slopes, batch.plain_slopes)]
            # The capped ratchet has a downward slope jump at w = ratchet_cap.
            if not self.enable_ratchet:
                slopes.append(base["gamma"] + d.lap[:, 0])
            negative = nn.functional.softplus(-torch.stack(slopes, dim=1), beta=1000.)
            blocks["no_arb"] = math.sqrt(w_no_arb) * (negative.square().sum(1) + 1e-24).sqrt()

        return blocks

    @torch.no_grad()
    def _block_losses(
        self, period_k: int, batch: _CollocationBatch, **weights: float
    ) -> dict[str, float]:
        """Weighted mean square of every residual block. They sum to the loss of ``_eval_metrics``."""
        blocks = self._residual_blocks(period_k, batch, **weights)
        return {name: float(b.square().mean()) for name, b in blocks.items()}

    @torch.no_grad()
    def _eval_metrics(
        self, period_k: int, batch: _CollocationBatch, **weights: float
    ) -> dict[str, float]:
        """Compute total weighted loss, unweighted interior PDE RMSE, and terminal RMSE."""
        net: FLRatchetPeriodNet = self.period_nets[str(period_k)]  # type: ignore[assignment]
        blocks = self._residual_blocks(period_k, batch, **weights)
        loss = sum(b.square().mean() for b in blocks.values())

        r_pde_raw = blocks["pde"] / batch.w_tau
        pde_rmse = r_pde_raw.square().mean().sqrt()

        if batch.x_term is not None and batch.tgt_term is not None:
            w_term = weights.get("w_term", 4.0)
            r_term_raw = (blocks["term"] / math.sqrt(w_term) if w_term > 0
                          else net.correction_from_x(batch.x_term)[:, 0] - batch.tgt_term)
            term_rmse = r_term_raw.square().mean().sqrt()
        else:
            term_rmse = torch.zeros((), dtype=self.dtype, device=self.device)

        return {
            "loss": float(loss.item()),
            "pde_rmse": float(pde_rmse.item()),
            "term_rmse": float(term_rmse.item()),
        }

    @torch.no_grad()
    def _rad_refresh_batch(
        self,
        period_k: int,
        n_pde: int,
        n_term: int,
        n_bc: int,
        n_gamma: int,
        sobol_seed: int,
        gen: torch.Generator,
        refine_steps: int = 0,
        keep_pde: Tensor | None = None,
        keep_term: Tensor | None = None,
    ) -> _CollocationBatch:
        """RAD refresh: the protected rows ``keep_*``, then half fresh Sobol, half adaptive rows.

        ``n_pde`` and ``n_term`` include the protected rows. Interior candidates are scored by
        the residual that LM minimizes, with the same time weight.
        """
        net: FLRatchetPeriodNet = self.period_nets[str(period_k)]  # type: ignore[assignment]
        dims = self._pde_dims()

        # Interior PDE RAD candidates
        if keep_pde is not None:
            n_pde -= len(keep_pde)
        if keep_term is not None:
            n_term -= len(keep_term)
        n_cand_pde = max(n_pde * 3, n_pde + 128)
        cand_pde = self._sample_sobol_states(n_cand_pde, sobol_seed + 101, gen)
        A_c, b_c, disc_c, lam_c = self._pde_coeffs(period_k, cand_pde)
        src_c, _ = self._baseline_pde_source(period_k, cand_pde, lam_c)
        if net.premium:
            src_c = src_c + self._plain_operator(period_k, cand_pde)[0]
        d_c = fl.forward_operator(
            net.correction_from_x, cand_pde, A=A_c, drift=b_c, dims=dims, grad=True
        )
        err_pde = (
            d_c.grad[:, 0, 0] - d_c.lap[:, 0] + disc_c * d_c.value[:, 0] + src_c
        ).abs()
        tau_c = cand_pde[:, 0]
        err_pde = err_pde * torch.sqrt(tau_c / (tau_c + _TAU_WEIGHT * self.contract.dt))
        prob_pde = err_pde / err_pde.mean().clamp(min=1e-12) + 1.0
        prob_pde = prob_pde / prob_pde.sum()

        n_rad_pde = n_pde // 2
        parts = [] if keep_pde is None else [keep_pde]
        parts.append(self._sample_sobol_states(n_pde - n_rad_pde, sobol_seed + 211, gen))
        if n_rad_pde:
            idx_pde = torch.multinomial(prob_pde, n_rad_pde, replacement=False, generator=gen)
            parts.append(cand_pde[idx_pde])
        x_pde = torch.cat(parts, dim=0)

        # Anniversary / terminal RAD candidates (for k < M)
        x_term = keep_term
        if period_k < self.contract.n_periods and n_term > 0:
            n_cand_term = max(n_term * 3, n_term + 128)
            cand_term = self._sample_sobol_states(n_cand_term, sobol_seed + 307, gen)
            cand_term[:, 0] = 0.0
            z_kwargs = dict(zip(self.factors, cand_term[:, 3:].unbind(1)))
            v_minus, _, _ = apply_ratchet_impulse_operator(
                self._continuation(period_k),
                cand_term[:, 1],
                cand_term[:, 2],
                self.contract,
                **z_kwargs,
                enable_ratchet=self.enable_ratchet,
                ratchet_cap=self.ratchet_cap,
                glwb_mode=self.glwb_mode,
                n_gamma=n_gamma,
                refine_steps=refine_steps,
                chunk_size=131072,
            )
            pred_term = self._training_base(period_k, cand_term) + net.correction_from_x(cand_term)[:, 0]
            err_term = (pred_term - v_minus).abs()
            prob_term = err_term / err_term.mean().clamp(min=1e-12) + 1.0
            prob_term = prob_term / prob_term.sum()

            n_rad_term = n_term // 2
            parts = [] if keep_term is None else [keep_term]
            parts.append(self._sample_sobol_states(n_term - n_rad_term, sobol_seed + 409, gen))
            if n_rad_term:
                idx_term = torch.multinomial(prob_term, n_rad_term, replacement=False, generator=gen)
                parts.append(cand_term[idx_term])
            x_term = torch.cat(parts, dim=0)  # tau is reset to 0 below

        return self._build_collocation_batch(
            period_k=period_k,
            x_pde=x_pde,
            x_term=x_term,
            n_bc=n_bc,
            n_gamma=n_gamma,
            sobol_seed=sobol_seed + 503,
            gen=gen,
            refine_steps=refine_steps,
        )

    # -------------------------------------------------------------- training

    def fit(
        self,
        first_period_steps: int = 35,
        warm_period_steps: int = 20,
        n_pde: int = 1536,
        n_term: int = 1024,
        n_bc: int = 256,
        n_gamma: int = 41,
        log_every: int = 10,
        seed: int = 2026,
        *,
        scaling: str = "marquardt",
        w_term: float = 4.0,
        w_w0: float = 1.0,
        w_wmax: float = 1.0,
        w_zero: float = 4.0,
        w_a0: float = 2.0,
        w_no_arb: float = 0.0,
        refine_steps: int = 0,
        solver: str = "auto",
        geodesic: bool = False,
        inception_fraction: float = 0.10,
        n_rad_passes: int = 3,
        use_depleted_dp: bool | None = None,
    ) -> dict[str, Any]:
        """Train all periods backward from ``k = M`` to ``1`` via multi-pass FP64 LM.

        Positive w_no_arb enforces monotonicity in w and a, plus convexity in w
        only without the ratchet. Refine withdrawals with refine_steps iterations.
        Uses ``fl.LevenbergMarquardt(..., damping="auto", scaling=scaling, solver=solver,
        jacobian="layerwise", solve_dtype=torch.float64)`` with a RAD collocation refresh
        between passes and a monotonic validation guard. The held-out loss is evaluated every
        ``_VAL_EVERY`` steps and at the end of each pass. The network and the optimizer state of
        the lowest loss are restored before each refresh, and the network at the end of the period.

        Args beyond the usual counts and weights:
            w_w0: weight of the ``w = 0`` block, exact depleted-account values or, for GLWB and
                without the table, the PDE residual. The table replaces the network at ``w = 0``
                itself, so this block only guides the fit nearby. A weight of 10 made short 2D
                fits unreliable: one seed in three missed the FD price by 196 bps.
            inception_fraction: share of interior and anniversary rows around the inception
                state. RAD refreshes keep them.
            n_rad_passes: number of collocation pools sharing the step budget: 1 (no refresh),
                2 (50/50) or 3 (50/25/25).
            use_depleted_dp: if given, replaces the attribute set by the constructor.

        ``history["periods"][k]`` records ``best_step`` (0 for the initial network) and the
        weighted held-out ``val_block_losses``, whose sum is ``val_loss_final``.
        """
        if n_pde < 16 or n_bc < 16:
            raise ValueError("n_pde and n_bc must be at least 16")
        _check_lm_options(refine_steps, solver)
        if not 0.0 <= inception_fraction <= 1.0:
            raise ValueError("inception_fraction must be in [0, 1]")
        if n_rad_passes not in (1, 2, 3):
            raise ValueError("n_rad_passes must be 1, 2 or 3")
        if use_depleted_dp is not None:
            if self.plain_reference_model is not None and not use_depleted_dp:
                raise ValueError("Structural dominance requires depleted DP")
            self.use_depleted_dp = bool(use_depleted_dp)
        weights = dict(w_term=w_term, w_w0=w_w0, w_wmax=w_wmax, w_zero=w_zero, w_a0=w_a0,
                       w_no_arb=w_no_arb)
        if any(not math.isfinite(x) or x < 0 for x in weights.values()):
            raise ValueError("Residual weights must be finite and nonnegative")
        set_seed(seed)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))

        m = self.contract.n_periods
        periods: dict[int, dict[str, Any]] = {}
        t0 = time.perf_counter()

        n_val_pde = min(1024, max(256, n_pde // 2))
        n_val_term = min(1024, max(256, n_term // 2)) if n_term > 0 else 0
        n_val_bc = min(256, max(64, n_bc))

        for k in range(m, 0, -1):
            p_start = time.perf_counter()
            net: FLRatchetPeriodNet = self.period_nets[str(k)]  # type: ignore[assignment]
            if k == m and self.plain_reference_model is not None:
                periods[k] = dict(steps=0, best_step=0, jacobian="skipped", solver=None,
                                  elapsed_sec=0., log=[], shared_plain=True)
                continue
            fresh = k >= m - 1
            if fresh:
                net.reset_parameters()
            else:
                net.mlp.load_state_dict(self.period_nets[str(k + 1)].mlp.state_dict())
            net.requires_grad_(True)

            base_seed = int(seed) + 1009 * (m - k + 1)

            # Held-out validation batch
            val_x_pde, _ = self._sample_pool(n_val_pde, base_seed + 17, gen, inception_fraction)
            val_x_term = None
            if k < m and n_val_term > 0:
                val_x_term, _ = self._sample_pool(n_val_term, base_seed + 29, gen, inception_fraction)
            val_batch = self._build_collocation_batch(
                period_k=k,
                x_pde=val_x_pde,
                x_term=val_x_term,
                n_bc=n_val_bc,
                n_gamma=n_gamma,
                sobol_seed=base_seed + 41,
                refine_steps=refine_steps,
                gen=gen,
            )

            before = self._eval_metrics(k, val_batch, **weights)
            steps = int(first_period_steps if fresh else warm_period_steps)
            if max(before["pde_rmse"], before["term_rmse"]) < _EXACT_RMSE:
                steps = 0

            best_step = 0
            log: list[dict[str, float]] = []
            jac_mode: str = "skipped"
            method = None

            if steps > 0:
                x_pde_1, keep_pde = self._sample_pool(n_pde, base_seed + 59, gen, inception_fraction)
                x_term_1 = keep_term = None
                if k < m and n_term > 0:
                    x_term_1, keep_term = self._sample_pool(n_term, base_seed + 71, gen, inception_fraction)
                train_batch = self._build_collocation_batch(
                    period_k=k,
                    x_pde=x_pde_1,
                    x_term=x_term_1,
                    n_bc=n_bc,
                    n_gamma=n_gamma,
                    sobol_seed=base_seed + 83,
                    refine_steps=refine_steps,
                    gen=gen,
                )

                best_val_loss = before["loss"]
                rows = n_pde * (1 + int(w_no_arb > 0)) + sum(
                    len(x) for x in (train_batch.x_w0, train_batch.x_wmax, train_batch.x_zero,
                                     train_batch.x_a0, train_batch.x_term) if x is not None
                )
                method = _lm_solver(net, rows, solver)
                opt = fl.LevenbergMarquardt(
                    net,
                    damping="auto",
                    scaling=scaling,
                    solver=method,
                    geodesic=geodesic,
                    jacobian="layerwise",
                    solve_dtype=torch.float64,
                )
                self.last_optimizer = opt
                jac_mode = opt.jacobian

                best_state, best_opt = _snapshot(net, opt)
                first = steps if n_rad_passes == 1 else max(1, steps // 2)
                second = steps - first if n_rad_passes < 3 else (steps - first + 1) // 2
                budgets = (first, second, steps - first - second)

                def check_val(step_idx: int, train_loss: float, accepted: bool) -> None:
                    nonlocal best_val_loss, best_state, best_opt, best_step
                    metrics = self._eval_metrics(k, val_batch, **weights)
                    if math.isfinite(metrics["loss"]) and metrics["loss"] < best_val_loss:
                        best_val_loss = metrics["loss"]
                        best_state, best_opt = _snapshot(net, opt)
                        best_step = step_idx
                    log.append(
                        {
                            "step": float(step_idx),
                            "train_loss": float(train_loss),
                            "accepted": 1.0 if accepted else 0.0,
                            **metrics,
                        }
                    )

                steps = 0
                for index, budget in enumerate(budgets):
                    if not budget:
                        continue
                    if index:
                        # Adapt to, and continue from, the best network with its own damping.
                        net.load_state_dict(best_state)
                        if best_opt is not None:
                            opt.load_state_dict(best_opt)
                        train_batch = self._rad_refresh_batch(
                            period_k=k, n_pde=n_pde, n_term=n_term, n_bc=n_bc, n_gamma=n_gamma,
                            sobol_seed=base_seed + 701 * index, gen=gen, refine_steps=refine_steps,
                            keep_pde=keep_pde, keep_term=keep_term,
                        )
                        opt.resampled(decay_scaling=0.5)
                    rejected = 0
                    for j in range(budget):
                        info = opt.step(lambda: self._residual_blocks(k, train_batch, **weights))
                        if opt.jacobian != "layerwise":
                            raise RuntimeError("Unexpected LM Jacobian fallback")
                        steps += 1
                        rejected = 0 if info.accepted else rejected + 1
                        stop = _stop_lm(info, rejected)
                        if stop or steps == 1 or j + 1 == budget or steps % _VAL_EVERY == 0:
                            check_val(steps, float(info.loss), bool(info.accepted))
                        if stop:
                            break

                net.load_state_dict(best_state)
                if best_opt is not None:
                    opt.load_state_dict(best_opt)

            after = self._eval_metrics(k, val_batch, **weights)
            if not math.isfinite(after["loss"]):
                raise FloatingPointError(f"training of period {k} diverged")
            net.requires_grad_(False)

            periods[k] = {
                "steps": steps,
                "jacobian": jac_mode,
                "solver": method,
                "pde_rmse": after["pde_rmse"],
                "term_rmse": after["term_rmse"],
                "val_loss_initial": before["loss"],
                "val_loss_final": after["loss"],
                "val_block_losses": self._block_losses(k, val_batch, **weights),
                "best_step": best_step,
                "elapsed_sec": time.perf_counter() - p_start,
                "log": log,
            }
            if log_every > 0:
                tag = "GLWB" if self.glwb_mode else ("Ratchet" if self.enable_ratchet else "GMWB")
                print(
                    f"[{self.dim}D FL-{tag}] period {k:2d}/{m}: {steps} LM steps ({jac_mode}), "
                    f"val loss {before['loss']:.2e} -> {after['loss']:.2e}, "
                    f"pde rmse {after['pde_rmse']:.2e}, term rmse {after['term_rmse']:.2e}, "
                    f"{periods[k]['elapsed_sec']:.1f}s",
                    flush=True,
                )

        self.history = {
            "periods": periods,
            "total_elapsed_sec": time.perf_counter() - t0,
            "price_at_inception": self.price_at_inception(),
        }
        return self.history

    # ------------------------------------------------------------- inference

    def _ingest(self, **inputs: Any) -> tuple[dict[str, Tensor], Callable[[Tensor], Any]]:
        """Broadcast inputs to flat device tensors and return an inverse type converter."""
        defaults: dict[str, float] = {}
        if self.dim == 4:
            assert isinstance(self.market_params, HestonHWParams)
            defaults = {"v": self.market_params.v0, "r": self.market_params.r0}

        raw = {
            name: defaults[name] if val is None else val
            for name, val in inputs.items()
            if name not in ("v", "r", "mu") or name in self.factors
        }
        tensors = [x for x in raw.values() if isinstance(x, Tensor)]
        ref = next((x for x in tensors if x.is_floating_point()), tensors[0] if tensors else None)
        out_dtype = ref.dtype if ref is not None and ref.is_floating_point() else self.dtype
        scalar = all(np.isscalar(x) for x in raw.values())

        moved = [
            x.detach().to(device=self.device, dtype=self.dtype)
            if isinstance(x, Tensor)
            else torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=self.dtype, device=self.device)
            for x in raw.values()
        ]
        wide = torch.broadcast_tensors(*moved)
        shape = wide[0].shape

        def restore(out: Tensor) -> Any:
            out = out.reshape(shape)
            if ref is not None:
                if out.dtype == torch.bool:
                    return out.to(device=ref.device)
                return out.to(device=ref.device, dtype=out_dtype)
            return out.item() if scalar else out.cpu().numpy()

        return {name: col.reshape(-1) for name, col in zip(raw, wide)}, restore

    def _split_time(self, t: Tensor, side: str = "minus") -> tuple[Tensor, Tensor]:
        """Map calendar time ``t in [0, T]`` to ``(period_k, tau)``; ``M + 1`` marks ``t = T``."""
        if side not in ("minus", "plus"):
            raise ValueError(f"side must be 'minus' or 'plus', got {side!r}")
        c = self.contract
        tol = 1e-6 * c.maturity
        if t.numel() and not bool(((t >= -tol) & (t <= c.maturity + tol)).all()):
            raise ValueError(f"t must lie in [0, {c.maturity}]")
        t_clamped = t.clamp(0.0, c.maturity)
        at_maturity = t_clamped >= c.maturity - tol

        if side == "plus":
            k = (torch.floor((t_clamped + tol) / c.dt).long() + 1).clamp(min=1, max=c.n_periods)
            tau = (k * c.dt - t_clamped).clamp(0.0, c.dt)
        else:
            at_zero = t_clamped <= tol
            k = torch.ceil((t_clamped - tol) / c.dt).long().clamp(min=1, max=c.n_periods)
            k = torch.where(at_zero, torch.ones_like(k), k)
            tau = (k * c.dt - t_clamped).clamp(0.0, c.dt)
            tau = torch.where(at_zero, torch.full_like(tau, c.dt), tau)

        k = torch.where(at_maturity, torch.full_like(k, c.n_periods + 1), k)
        tau = torch.where(at_maturity, torch.zeros_like(tau), tau)
        return k, tau

    def _project_x(self, part: dict[str, Tensor]) -> Tensor:
        cols = [part["tau"]] + [
            part[name].clamp(*self._range(name)) for name in ("w", "a", *self.factors)
        ]
        return torch.stack(cols, dim=1)

    def _tail(self, period_k: int, part: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        slope = float(self.slopes[period_k]) * torch.exp(-self.contract.fee_rate * part["tau"])
        excess = (part["w"] - self.w_max_eff).clamp(min=0.0)
        return slope, excess

    @torch.no_grad()
    def _eval_period_value(self, period_k: int, part: dict[str, Tensor], chunk_size: int = 131072) -> Tensor:
        net: FLRatchetPeriodNet = self.period_nets[str(period_k)]  # type: ignore[assignment]
        if self.plain_reference_model is not None:
            val = self.plain_reference_model._eval_period_value(period_k, part, chunk_size)
            if not net.premium:
                return val
            extra = torch.cat([net.correction_from_x(x)[:, 0]
                               for x in self._project_x(part).split(chunk_size)])
            return val + extra.masked_fill(part["w"] <= _DEPLETED_TOL, 0.)
        x = self._project_x(part)
        vals = [
            (net.baseline_from_x(xc) + net.correction_from_x(xc))[:, 0]
            for xc in x.split(chunk_size)
        ]
        val = torch.cat(vals, dim=0)
        slope, excess = self._tail(period_k, part)
        val = val + slope * excess
        depleted = part["w"] <= _DEPLETED_TOL
        rows = depleted.nonzero()[:, 0]
        if self._active_dp is not None and len(rows):
            rate = part["r"][rows] if self.dim == 4 else None
            val[rows] = self._active_dp.eval(period_k, part["tau"][rows], part["a"][rows], rate)
        return val.masked_fill(depleted & (part["a"] <= _DEPLETED_TOL), 0.)

    def eval_value(
        self,
        t: Any,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        side: str = "minus",
    ) -> float | np.ndarray | Tensor:
        """Evaluate normalized contract value ``V(t, w, a[, v, r])``.

        A depleted GMWB account (``w <= 1e-7``) has its exact value, see :class:`DepletedGMWBDP`.
        """
        x, restore = self._ingest(t=t, w=w, a=a, v=v, r=r)
        k, x["tau"] = self._split_time(x.pop("t"), side=side)
        c = self.contract
        g_t = _effective_g_step(x["a"], c, self.glwb_mode)
        out = terminal_payoff(x["w"], x["a"], g_t, c.surrender_penalty)
        out.masked_fill_((x["w"] <= 1e-7) & (x["a"] <= 1e-7), 0.)
        for period in torch.unique(k).tolist():
            if period <= c.n_periods:
                rows = (k == period).nonzero()[:, 0]
                out[rows] = self._eval_period_value(
                    period, {name: col[rows] for name, col in x.items()}
                )
        return restore(out)

    @torch.no_grad()
    def eval_value_and_greeks(
        self,
        t: Any,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        side: str = "plus",
        chunk_size: int = 16384,
    ) -> dict[str, Any]:
        """Single-pass forward-mode value & Greeks via ``fl.forward_operator``.

        Returns ``{"V", "delta", "gamma", "vega_v", "rho", "mort_sens"}`` in normalized
        units; sensitivities absent for ``dim`` are ``None``.

        For a depleted GMWB account (``w <= 1e-7``) ``V`` and ``rho`` are the exact value and its
        derivative, and ``gamma = vega_v = 0``. ``delta`` stays the one-sided derivative of the
        network at ``w = 0+``, except for ``w < 0``, where clamping makes the value constant and
        ``delta`` is 0. The derivative in ``a`` is available from
        ``self.depleted_dp.eval_with_grads``.
        """
        if self.plain_reference_model is not None:
            return self._paired_greeks(t, w, a, v, r, side, chunk_size)
        x, restore = self._ingest(t=t, w=w, a=a, v=v, r=r)
        k, x["tau"] = self._split_time(x.pop("t"), side=side)
        c = self.contract
        active_names = GREEK_NAMES[: 3 + len(self.factors)]
        out = {name: torch.zeros_like(x["w"]) for name in active_names}

        for period in torch.unique(k).tolist():
            for rows in (k == period).nonzero()[:, 0].split(chunk_size):
                part = {name: col[rows] for name, col in x.items()}
                if period > c.n_periods:
                    g_t = _effective_g_step(part["a"], c, self.glwb_mode)
                    payoff = terminal_payoff(part["w"], part["a"], g_t, c.surrender_penalty)
                    out["V"][rows] = payoff
                    out["delta"][rows] = (part["w"] >= payoff).to(payoff.dtype)
                    continue

                net: FLRatchetPeriodNet = self.period_nets[str(period)]  # type: ignore[assignment]
                x_proj = self._project_x(part)
                base = net.baseline_value_and_greeks(x_proj)

                # Single forward-mode pass gives V, all first partials, and V_ww = 0.5 * 2 * V_ww
                A_gamma = torch.full(
                    (x_proj.shape[0], 1), 2.0, dtype=self.dtype, device=self.device
                )
                d = fl.forward_operator(
                    net.correction_from_x, x_proj, A=A_gamma, dims=[1], grad=True
                )

                val = base["V"] + d.value[:, 0]
                delta = base["delta"] + d.grad[:, 0, 1]
                gamma = base["gamma"] + d.lap[:, 0]

                slope, excess = self._tail(period, part)
                beyond = excess > 0.0
                out["V"][rows] = val + slope * excess
                out["delta"][rows] = torch.where(beyond, slope, delta)
                out["gamma"][rows] = gamma.masked_fill(beyond, 0.0)

                if self.dim == 4:
                    out["vega_v"][rows] = base["vega_v"] + d.grad[:, 0, 3]
                    out["rho"][rows] = base["rho"] + d.grad[:, 0, 4]

                depleted = (part["w"] <= _DEPLETED_TOL).nonzero()[:, 0]
                if self._active_dp is not None and len(depleted):
                    ids = rows[depleted]
                    exact = self._active_dp.eval_with_grads(
                        period, *(part[name][depleted] for name in ("tau", "a", *self.factors[1:]))
                    )
                    out["V"][ids] = exact["V"]
                    out["gamma"][ids] = 0.0
                    out["delta"][ids] = out["delta"][ids].masked_fill(part["w"][depleted] < 0.0, 0.0)
                    if self.dim == 4:
                        out["vega_v"][ids] = 0.0
                        out["rho"][ids] = exact["V_r"]

        out["V"].masked_fill_((x["w"] <= 1e-7) & (x["a"] <= 1e-7), 0.)
        return {name: restore(out[name]) if name in out else None for name in GREEK_NAMES}

    def _paired_greeks(self, t, w, a, v, r, side, chunk_size):
        x, restore = self._ingest(t=t, w=w, a=a, v=v, r=r)
        out = self.plain_reference_model.eval_value_and_greeks(**x, side=side, chunk_size=chunk_size)
        k, x["tau"] = self._split_time(x.pop("t"), side=side)
        for period in range(1, self.contract.n_periods):
            net = self.period_nets[str(period)]
            for ids in (k == period).nonzero()[:, 0].split(chunk_size):
                if not len(ids):
                    continue
                part = {name: col[ids] for name, col in x.items()}
                y = self._project_x(part)
                d = fl.forward_operator(net.correction_from_x, y, A=y.new_tensor([2.]), dims=[1], grad=True)
                depleted = part["w"] <= _DEPLETED_TOL
                tail = part["w"] > self.w_max_eff
                out["V"][ids] += d.value[:, 0].masked_fill(depleted, 0.)
                out["delta"][ids] += d.grad[:, 0, 1].masked_fill(tail | (part["w"] < 0), 0.)
                out["gamma"][ids] += d.lap[:, 0].masked_fill(tail | depleted, 0.)
                if self.dim == 4:
                    out["vega_v"][ids] += d.grad[:, 0, 3].masked_fill(depleted, 0.)
                    out["rho"][ids] += d.grad[:, 0, 4].masked_fill(depleted, 0.)
        return {key: restore(val) if val is not None else None for key, val in out.items()}

    def price_at_inception(self) -> float:
        """Normalized contract value ``V(0, w0, a0_norm)`` at inception."""
        return float(self.eval_value(0.0, self.contract.w0, self.contract.a0_norm, side="minus"))

    def policy_fn(
        self,
        k: int,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        mu: Any = None,
        n_gamma: int = 41,
        refine_steps: int = 0,
    ) -> tuple[Any, Any]:
        """Optimal anniversary action ``(gamma_star, is_surrender)`` at ``t_k``."""
        del mu
        k_int, m = int(k), self.contract.n_periods
        if not 1 <= k_int <= m:
            raise ValueError(f"k must be in 1..{m}, got {k}")
        x, restore = self._ingest(w=w, a=a, v=v, r=r)
        x = {
            name: col.clamp(min=0.0) if name in ("w", "a") else col
            for name, col in x.items()
        }
        if k_int == m:
            zeros = torch.zeros_like(x["w"])
            return restore(zeros), restore(zeros.bool())

        _, gamma, regime = apply_ratchet_impulse_operator(
            self._continuation(k_int),
            x["w"],
            x["a"],
            self.contract,
            v=x.get("v"),
            r=x.get("r"),
            enable_ratchet=self.enable_ratchet,
            ratchet_cap=self.ratchet_cap,
            glwb_mode=self.glwb_mode,
            n_gamma=n_gamma,
            refine_steps=refine_steps,
            chunk_size=131072,
        )
        return restore(gamma), restore(regime == REGIME_SURRENDER)

    # ----------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        """Save a self-contained checkpoint loadable with ``weights_only=True``."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._checkpoint(), out_path)

    def _checkpoint(self):
        return {
            "plain_reference_state": (self.plain_reference_model._checkpoint()
                                      if self.plain_reference_model is not None else None),
            "dim": self.dim,
            "contract": self.contract.to_dict(),
            "market_params": self.market_params.to_dict(),
            "bounds": self.bounds.to_dict(),
            "mortality_age_x0": self.mortality_age_x0,
            "enable_ratchet": self.enable_ratchet,
            "ratchet_cap": self.ratchet_cap,
            "glwb_mode": self.glwb_mode,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "activation": self.activation,
            "arch": self.arch,
            "use_depleted_dp": self.use_depleted_dp,
            "dtype_name": "float64" if self.dtype == torch.float64 else "float32",
            "state_dict": self.period_nets.state_dict(),
            "history": self.history,
        }

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device | str | None = None,
        use_depleted_dp: bool | None = None,
    ) -> FLRatchetQVIPINN:
        """Load a checkpoint saved by :meth:`save` with ``weights_only=True``.

        The depleted-account table is rebuilt from the contract, so older checkpoints use it too.
        ``use_depleted_dp`` overrides the saved flag.
        """
        dev = get_device() if device is None else torch.device(device)
        ckpt = torch.load(path, map_location=dev, weights_only=True)
        return cls._from_checkpoint(ckpt, dev, use_depleted_dp)

    @classmethod
    def _from_checkpoint(cls, ckpt, dev, use_depleted_dp):
        plain = ckpt.get("plain_reference_state")
        market_type = BlackScholesParams if ckpt["dim"] == 2 else HestonHWParams
        dtype = torch.float64 if ckpt.get("dtype_name", "float64") == "float64" else torch.float32
        model = cls(
            plain_reference_model=cls._from_checkpoint(plain, dev, True) if plain else None,
            dim=ckpt["dim"],
            contract=GMWBContract(**ckpt["contract"]),
            market_params=market_type(**ckpt["market_params"]),
            bounds=DomainBounds(**ckpt["bounds"]),
            mortality_age_x0=ckpt["mortality_age_x0"],
            enable_ratchet=ckpt["enable_ratchet"],
            ratchet_cap=ckpt["ratchet_cap"],
            glwb_mode=ckpt["glwb_mode"],
            hidden_dim=ckpt["hidden_dim"],
            num_layers=ckpt["num_layers"],
            activation=ckpt["activation"],
            arch=ckpt.get("arch", "modified_mlp"),
            use_depleted_dp=(
                ckpt.get("use_depleted_dp", True) if use_depleted_dp is None else use_depleted_dp
            ),
            dtype=dtype,
            device=dev,
        )
        model.period_nets.load_state_dict(ckpt["state_dict"])
        if not model.enable_ratchet:
            trained_max = float(model.period_nets["1"].x_high[2])
            if trained_max != model.a_max_eff and model.depleted_dp is not None:
                model.depleted_dp = DepletedGMWBDP(
                    model.dim, model.contract, model.market_params, a_max=trained_max,
                    mortality_age_x0=model.mortality_age_x0, device=model.device)
            model.a_max_eff = trained_max
        model.period_nets.requires_grad_(False)
        model.history = ckpt["history"]
        return model


# ------------------------------------------------------ OOS policy evaluator


@torch.no_grad()
def evaluate_ratchet_policy_oos(
    policy_fn: Callable[..., Any],
    dim: int,
    contract: GMWBContract,
    params: BlackScholesParams | HestonHWParams,
    enable_ratchet: bool = True,
    ratchet_cap: float = 2.0,
    glwb_mode: bool = False,
    mortality_age_x0: float | None = 65.0,
    n_paths: int = 30_000,
    substeps_per_year: int = 24,
    seed: int = 7777,
    device: torch.device | str | None = None,
    batch_size: int = 15_000,
) -> dict[str, Any]:
    """Out-of-sample Monte Carlo lower-bound evaluation for Ratchet GMWB & Pro-Rata GLWB.

    Simulates exact 2D Black-Scholes or 4D Heston + Hull-White paths via
    ``simulate_one_period`` (with Gompertz mortality when ``mortality_age_x0 is not None``),
    applies the exact anniversary ratchet step-up ``a = min(max(a, w), ratchet_cap)``
    before calling ``policy_fn(k, w, a[, v, r])``, and updates ``(w, a)`` using exact GMWB
    or pro-rata GLWB transition rules.
    """
    if dim not in (2, 4):
        raise ValueError(f"dim must be 2 or 4, got {dim}")
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dev = get_device() if device is None else torch.device(device)
    t0 = time.perf_counter()

    m_periods = contract.n_periods
    dt = contract.dt
    n_sub = max(1, int(round(substeps_per_year * dt)))
    kappa = float(contract.surrender_penalty)

    all_unit_pvs: list[Tensor] = []
    count_hold = 0
    count_guar = 0
    count_excess = 0
    count_surr = 0

    done = 0
    batch_idx = 0
    while done < n_paths:
        b = min(batch_size, n_paths - done)
        # Keep batches even whenever possible for antithetic variance reduction
        if b > 1 and (b % 2 == 1) and (done + b < n_paths):
            b -= 1
        use_antithetic = (b >= 2) and (b % 2 == 0)
        batch_seed = int(seed) + 1_000_003 * batch_idx

        w = torch.full((b,), float(contract.w0), dtype=torch.float64, device=dev)
        a = torch.full((b,), float(contract.a0_norm), dtype=torch.float64, device=dev)
        if dim == 4:
            assert isinstance(params, HestonHWParams)
            v: Tensor | None = torch.full((b,), float(params.v0), dtype=torch.float64, device=dev)
            r: Tensor | None = torch.full((b,), float(params.r0), dtype=torch.float64, device=dev)
        else:
            v = None
            r = None

        alive = torch.ones((b,), dtype=torch.bool, device=dev)
        cum_df = torch.ones((b,), dtype=torch.float64, device=dev)
        pv = torch.zeros((b,), dtype=torch.float64, device=dev)
        zeros = torch.zeros((b,), dtype=torch.float64, device=dev)

        for k in range(1, m_periods + 1):
            t_start = (k - 1) * dt
            step = simulate_one_period(
                dim=dim,
                w=w,
                a=a,
                t_start=t_start,
                dt=dt,
                params=params,
                v=v,
                r=r,
                n_substeps=n_sub,
                antithetic=use_antithetic,
                seed=batch_seed + 10_007 * (k - 1),
                device=dev,
                dtype=torch.float64,
                mortality_age_x0=mortality_age_x0,
                alpha=contract.fee_rate,
            )
            w_end = step["w"]
            d_k = step["discount_survival"]
            death_pv_k = step["death_pv"]
            assert w_end is not None and d_k is not None and death_pv_k is not None

            pv = pv + torch.where(alive, cum_df * death_pv_k, zeros)
            cum_df = cum_df * d_k
            w = w_end
            if dim == 4:
                v = step["v"]
                r = step["r"]

            if k == m_periods:
                g_t = _effective_g_step(a, contract, glwb_mode)
                term = terminal_payoff(w, a, g_t, kappa)
                pv = pv + torch.where(alive, cum_df * term, zeros)
                continue

            # Interior anniversary t_k < T: apply ratchet step-up BEFORE withdrawal decision
            if enable_ratchet:
                a = torch.clamp(torch.maximum(a, w), max=float(ratchet_cap))

            if dim == 2:
                gamma_raw, surr_raw = policy_fn(k, w, a)
            else:
                gamma_raw, surr_raw = policy_fn(k, w, a, v, r)

            gamma = torch.as_tensor(gamma_raw, dtype=torch.float64, device=dev).reshape(-1)
            is_surr = torch.as_tensor(surr_raw, dtype=torch.bool, device=dev).reshape(-1)

            do_surr = alive & is_surr
            do_with = alive & (~is_surr)

            if glwb_mode:
                g_eff = (contract.guaranteed_rate * dt) * a
                max_gamma = torch.where(a > 1e-12, torch.maximum(g_eff, w), zeros)
                gamma = torch.clamp(gamma, min=zeros, max=max_gamma)
                cf_w = withdrawal_cashflow(gamma, g_eff, kappa)
                cf_s = w - kappa * torch.clamp(w - torch.minimum(g_eff, w), min=0.0)
                cf = torch.where(do_surr, cf_s, torch.where(do_with, cf_w, zeros))
                pv = pv + cum_df * cf

                w_post = (w - gamma).clamp(min=0.0)
                is_excess = (gamma > g_eff + 1e-12) & (a > 1e-12)
                a_post_ex = a * w_post / torch.clamp(w - g_eff, min=1e-12)
                a_post = torch.where(is_excess, a_post_ex, a)

                count_hold += int((do_with & (gamma <= _GAMMA_TOL)).sum().item())
                count_guar += int((do_with & (gamma > _GAMMA_TOL) & (gamma <= g_eff + _GAMMA_TOL)).sum().item())
                count_excess += int((do_with & (gamma > g_eff + _GAMMA_TOL)).sum().item())
                count_surr += int(do_surr.sum().item())
            else:
                g_step = float(contract.g_step)
                gamma = torch.clamp(gamma, min=zeros, max=a)
                cf_w = withdrawal_cashflow(gamma, g_step, kappa)
                cf_s = surrender_payoff(w, a, g_step, kappa)
                cf = torch.where(do_surr, cf_s, torch.where(do_with, cf_w, zeros))
                pv = pv + cum_df * cf

                w_post = (w - gamma).clamp(min=0.0)
                a_post = (a - gamma).clamp(min=0.0)

                count_hold += int((do_with & (gamma <= _GAMMA_TOL)).sum().item())
                count_guar += int((do_with & (gamma > _GAMMA_TOL) & (gamma <= g_step + _GAMMA_TOL)).sum().item())
                count_excess += int((do_with & (gamma > g_step + _GAMMA_TOL)).sum().item())
                count_surr += int(do_surr.sum().item())

            w = torch.where(do_with, w_post, zeros)
            a = torch.where(do_with, a_post, zeros)
            alive = alive & (~is_surr)

        if use_antithetic:
            half = b // 2
            unit_pv = 0.5 * (pv[:half] + pv[half:])
        else:
            unit_pv = pv
        all_unit_pvs.append(unit_pv.cpu())

        done += b
        batch_idx += 1

    units = torch.cat(all_unit_pvs, dim=0)
    price = float(units.mean().item())
    if units.numel() > 1:
        std_err = float(units.std(unbiased=True).item() / math.sqrt(units.numel()))
    else:
        std_err = 0.0

    total_decisions = count_hold + count_guar + count_excess + count_surr
    if total_decisions > 0:
        regime_fractions = {
            "hold": count_hold / total_decisions,
            "guaranteed": count_guar / total_decisions,
            "excess": count_excess / total_decisions,
            "surrender": count_surr / total_decisions,
        }
    else:
        regime_fractions = {"hold": 1.0, "guaranteed": 0.0, "excess": 0.0, "surrender": 0.0}

    return {
        "price": price,
        "std_err": std_err,
        "regime_fractions": regime_fractions,
        "n_paths": int(n_paths),
        "elapsed_sec": float(time.perf_counter() - t0),
    }


__all__ = [
    "DepletedGMWBDP",
    "FLRatchetPeriodNet",
    "FLRatchetQVIPINN",
    "GREEK_NAMES",
    "REGIME_EXCESS",
    "REGIME_GUARANTEED",
    "REGIME_HOLD",
    "REGIME_SURRENDER",
    "apply_ratchet_impulse_operator",
    "evaluate_ratchet_policy_oos",
]

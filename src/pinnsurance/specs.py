"""Unified contract, market, domain, and payoff specifications for PinnSurance.

All solvers (2D Crank-Nicolson FD, Control-Randomized LSM, Nested MC,
Backward QVI-PINN, FiLM-PINO, and self-financing dynamic hedging) MUST import
their mathematical definitions from this module to guarantee exact consistency.

Normalization convention:
    Wealth w = W / A_0 in [0, w_max] (default w_max = 4.0)
    Benefit base a = A / A_0 in [0, 1.0]
    Dollar price = A_0 * v_norm
    Error in bps of initial premium A_0 = 1e4 * |v_model - v_ref|
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import os
import random
from typing import Any, Tuple

import numpy as np
import torch


ArrayLike = np.ndarray | torch.Tensor | float


def _is_torch(x: Any) -> bool:
    return isinstance(x, torch.Tensor)


def _any_torch(*args: Any) -> bool:
    return any(isinstance(a, torch.Tensor) for a in args)


@dataclass(frozen=True)
class GMWBContract:
    """Discrete-withdrawal Variable Annuity with GMWB guarantee."""

    a0: float = 100.0
    maturity: float = 10.0
    n_periods: int = 10
    guaranteed_rate: float = 0.10
    fee_rate: float = 0.015
    surrender_penalty: float = 0.10
    w0: float = 1.0
    a0_norm: float = 1.0

    @property
    def dt(self) -> float:
        return self.maturity / self.n_periods

    @property
    def g_step(self) -> float:
        """Normalized guaranteed withdrawal amount per anniversary date."""
        return self.guaranteed_rate * self.dt

    @property
    def anniversary_times(self) -> Tuple[float, ...]:
        """Withdrawal anniversary dates t_1, ..., t_M (t_M = T)."""
        return tuple(self.dt * k for k in range(1, self.n_periods + 1))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BlackScholesParams:
    """2D Black-Scholes market parameters (with optional constant mortality)."""

    r: float = 0.03
    sigma: float = 0.20
    mortality_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HestonHWParams:
    """4D Heston stochastic volatility + Hull-White stochastic short rate."""

    v0: float = 0.04
    kappa_v: float = 2.0
    theta_v: float = 0.04
    xi: float = 0.30
    r0: float = 0.03
    kappa_r: float = 0.50
    theta_r: float = 0.03
    sigma_r: float = 0.015
    rho_sv: float = -0.70
    rho_sr: float = 0.20
    rho_vr: float = 0.0
    mortality_age_x0: float | None = None

    def feller_satisfied(self) -> bool:
        return 2.0 * self.kappa_v * self.theta_v > self.xi ** 2

    def correlation_matrix(self) -> np.ndarray:
        """3x3 correlation matrix for (W_S, W_v, W_r)."""
        return np.array(
            [
                [1.0, self.rho_sv, self.rho_sr],
                [self.rho_sv, 1.0, self.rho_vr],
                [self.rho_sr, self.rho_vr, 1.0],
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MortalityParams:
    """CIR stochastic mortality intensity with Gompertz-type mean reversion."""

    age_x0: float = 65.0
    mu0: float = 0.008
    mu_bar0: float = 0.008
    gompertz_b: float = 0.085
    kappa_mu: float = 0.50
    sigma_mu: float = 0.02

    def feller_satisfied(self) -> bool:
        return 2.0 * self.kappa_mu * self.mu_bar0 > self.sigma_mu ** 2

    def theta_mu(self, t: ArrayLike) -> ArrayLike:
        """Time-varying mean-reversion target theta_mu(t) = mu_bar0 * exp(b * t)."""
        if _is_torch(t):
            return self.mu_bar0 * torch.exp(self.gompertz_b * t)
        return self.mu_bar0 * np.exp(self.gompertz_b * np.asarray(t, dtype=np.float64))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DomainBounds:
    """State-space truncation bounds shared across PDE, PINN, PINO, and LSM."""

    w_min: float = 0.0
    w_max: float = 4.0
    a_min: float = 0.0
    a_max: float = 1.0
    v_min: float = 0.005
    v_max: float = 0.25
    r_min: float = -0.02
    r_max: float = 0.12
    mu_min: float = 0.001
    mu_max: float = 0.06

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PINOParamRanges:
    """Parameter hypercube for Stage 3 parameter-conditioned FiLM-PINO.

    Order: (alpha, g, kappa, x0, rho_sv)
    """

    alpha: Tuple[float, float] = (0.005, 0.030)
    g: Tuple[float, float] = (0.05, 0.15)
    kappa: Tuple[float, float] = (0.05, 0.20)
    x0: Tuple[float, float] = (55.0, 75.0)
    rho_sv: Tuple[float, float] = (-0.85, -0.30)

    def as_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        low = np.array(
            [self.alpha[0], self.g[0], self.kappa[0], self.x0[0], self.rho_sv[0]],
            dtype=np.float64,
        )
        high = np.array(
            [self.alpha[1], self.g[1], self.kappa[1], self.x0[1], self.rho_sv[1]],
            dtype=np.float64,
        )
        return low, high

    def normalize(self, psi: ArrayLike) -> ArrayLike:
        """Map physical parameter tensor/array (..., 5) to [-1, 1]."""
        low, high = self.as_bounds()
        if _is_torch(psi):
            lo = torch.as_tensor(low, dtype=psi.dtype, device=psi.device)
            hi = torch.as_tensor(high, dtype=psi.dtype, device=psi.device)
            return 2.0 * (psi - lo) / (hi - lo) - 1.0
        psi_arr = np.asarray(psi, dtype=np.float64)
        return 2.0 * (psi_arr - low) / (high - low) - 1.0

    def denormalize(self, psi_norm: ArrayLike) -> ArrayLike:
        """Map normalized parameter tensor/array (..., 5) in [-1, 1] to physical units."""
        low, high = self.as_bounds()
        if _is_torch(psi_norm):
            lo = torch.as_tensor(low, dtype=psi_norm.dtype, device=psi_norm.device)
            hi = torch.as_tensor(high, dtype=psi_norm.dtype, device=psi_norm.device)
            return 0.5 * (psi_norm + 1.0) * (hi - lo) + lo
        arr = np.asarray(psi_norm, dtype=np.float64)
        return 0.5 * (arr + 1.0) * (high - low) + low

    def sample_uniform(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Sample n parameter vectors uniformly from the hypercube."""
        if rng is None:
            rng = np.random.default_rng(seed)
        low, high = self.as_bounds()
        return rng.uniform(low, high, size=(n, 5))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def gompertz_mortality(
    t: ArrayLike,
    age_x0: ArrayLike,
    base_rate: float = 0.004,
    base_age: float = 60.0,
    slope: float = 0.085,
) -> ArrayLike:
    """Deterministic Gompertz mortality hazard lambda(t; x0) = 0.004 * exp(0.085 * (x0 - 60 + t))."""
    if _any_torch(t, age_x0):
        ref = t if _is_torch(t) else age_x0
        t_t = torch.as_tensor(t, dtype=ref.dtype, device=ref.device)
        x_t = torch.as_tensor(age_x0, dtype=ref.dtype, device=ref.device)
        return base_rate * torch.exp(slope * (x_t - base_age + t_t))
    return base_rate * np.exp(slope * (np.asarray(age_x0, dtype=np.float64) - base_age + np.asarray(t, dtype=np.float64)))


def withdrawal_cashflow(gamma: ArrayLike, g_step: ArrayLike, kappa: ArrayLike) -> ArrayLike:
    """Net cash received by policyholder from gross withdrawal gamma in [0, a].

    f(gamma; G, kappa) = gamma - kappa * max(gamma - G, 0)
    """
    if _any_torch(gamma, g_step, kappa):
        ref = next(x for x in (gamma, g_step, kappa) if _is_torch(x))
        gm = torch.as_tensor(gamma, dtype=ref.dtype, device=ref.device)
        gs = torch.as_tensor(g_step, dtype=ref.dtype, device=ref.device)
        kp = torch.as_tensor(kappa, dtype=ref.dtype, device=ref.device)
        return gm - kp * torch.clamp(gm - gs, min=0.0)
    gm_np = np.asarray(gamma, dtype=np.float64)
    return gm_np - kappa * np.maximum(gm_np - g_step, 0.0)


def surrender_payoff(
    w: ArrayLike,
    a: ArrayLike,
    g_step: ArrayLike,
    kappa: ArrayLike,
) -> ArrayLike:
    """Full surrender payoff at anniversary t_k < T.

    S_surr(w, a; G, kappa) = w - kappa * max(w - min(G, a), 0)
    """
    if _any_torch(w, a, g_step, kappa):
        ref = next(x for x in (w, a, g_step, kappa) if _is_torch(x))
        w_t = torch.as_tensor(w, dtype=ref.dtype, device=ref.device)
        a_t = torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
        gs = torch.as_tensor(g_step, dtype=ref.dtype, device=ref.device)
        kp = torch.as_tensor(kappa, dtype=ref.dtype, device=ref.device)
        free_amt = torch.minimum(gs, a_t)
        return w_t - kp * torch.clamp(w_t - free_amt, min=0.0)
    w_np = np.asarray(w, dtype=np.float64)
    a_np = np.asarray(a, dtype=np.float64)
    free_amt = np.minimum(g_step, a_np)
    return w_np - kappa * np.maximum(w_np - free_amt, 0.0)


def terminal_payoff(
    w: ArrayLike,
    a: ArrayLike,
    g_step: ArrayLike,
    kappa: ArrayLike,
) -> ArrayLike:
    """Terminal payoff at maturity t_M = T (no surrender penalty on w at maturity).

    V(T^-, w, a, z) = max(w, a - kappa * max(a - G, 0))
    """
    if _any_torch(w, a, g_step, kappa):
        ref = next(x for x in (w, a, g_step, kappa) if _is_torch(x))
        w_t = torch.as_tensor(w, dtype=ref.dtype, device=ref.device)
        a_t = torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
        gs = torch.as_tensor(g_step, dtype=ref.dtype, device=ref.device)
        kp = torch.as_tensor(kappa, dtype=ref.dtype, device=ref.device)
        guar_net = a_t - kp * torch.clamp(a_t - gs, min=0.0)
        return torch.maximum(w_t, guar_net)
    w_np = np.asarray(w, dtype=np.float64)
    a_np = np.asarray(a, dtype=np.float64)
    guar_net = a_np - kappa * np.maximum(a_np - g_step, 0.0)
    return np.maximum(w_np, guar_net)


def asymptotic_slopes(contract: GMWBContract) -> np.ndarray:
    """Compute asymptotic slopes s[0..M] for w >> a (1-indexed period k uses s[k]).

    s_M = 1.0
    s_k = max(s_{k+1} * exp(-alpha * dt), 1 - kappa) for k = M-1, ..., 1
    Returns array of length n_periods + 1 where index k corresponds to period k (k=1..M).
    Index 0 is set to NaN to prevent accidental 0-based indexing bugs.
    """
    m = contract.n_periods
    slopes = np.full(m + 1, np.nan, dtype=np.float64)
    slopes[m] = 1.0
    decay = math.exp(-contract.fee_rate * contract.dt)
    floor = 1.0 - contract.surrender_penalty
    for k in range(m - 1, 0, -1):
        slopes[k] = max(slopes[k + 1] * decay, floor)
    return slopes


def asymptotic_slope_batch_torch(
    period_k: int,
    n_periods: int,
    dt: float,
    alpha: torch.Tensor,
    kappa: torch.Tensor,
) -> torch.Tensor:
    """Differentiable per-sample asymptotic slope s_k(alpha, kappa) for PINO batches."""
    s = torch.ones_like(alpha)
    decay = torch.exp(-alpha * dt)
    floor = 1.0 - kappa
    for _ in range(n_periods - period_k):
        s = torch.maximum(s * decay, floor)
    return s


def build_candidate_withdrawals(
    w: ArrayLike,
    a: ArrayLike,
    g_step: ArrayLike,
    n_grid: int = 41,
) -> ArrayLike:
    """Construct dense candidate withdrawals gamma in [0, a] including exact kink points.

    Explicitly includes:
        0, min(G, a), min(w, a), a
    alongside uniformly spaced interior points across [0, a].

    If inputs are 1D/ND tensors or arrays of shape (...), returns shape (..., n_grid)
    where n_grid >= 4.
    """
    if n_grid < 4:
        raise ValueError(f"n_grid must be >= 4 to include all kink points, got {n_grid}")
    n_uniform = n_grid - 4

    if _any_torch(w, a, g_step):
        ref = next(x for x in (w, a, g_step) if _is_torch(x))
        w_t = torch.as_tensor(w, dtype=ref.dtype, device=ref.device)
        a_t = torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
        gs = torch.as_tensor(g_step, dtype=ref.dtype, device=ref.device)
        w_b, a_b, gs_b = torch.broadcast_tensors(w_t, a_t, gs)

        kink_0 = torch.zeros_like(a_b)
        kink_g = torch.minimum(gs_b, a_b)
        kink_w = torch.minimum(torch.clamp(w_b, min=0.0), a_b)
        kink_a = a_b
        kinks = torch.stack([kink_0, kink_g, kink_w, kink_a], dim=-1)

        if n_uniform > 0:
            frac = torch.linspace(0.0, 1.0, n_uniform + 2, dtype=ref.dtype, device=ref.device)[1:-1]
            interior = a_b.unsqueeze(-1) * frac
            cand = torch.cat([kinks, interior], dim=-1)
        else:
            cand = kinks
        cand, _ = torch.sort(cand, dim=-1)
        return cand

    w_np = np.asarray(w, dtype=np.float64)
    a_np = np.asarray(a, dtype=np.float64)
    gs_np = np.asarray(g_step, dtype=np.float64)
    w_b, a_b, gs_b = np.broadcast_arrays(w_np, a_np, gs_np)

    kink_0 = np.zeros_like(a_b)
    kink_g = np.minimum(gs_b, a_b)
    kink_w = np.minimum(np.maximum(w_b, 0.0), a_b)
    kink_a = a_b
    kinks = np.stack([kink_0, kink_g, kink_w, kink_a], axis=-1)

    if n_uniform > 0:
        frac = np.linspace(0.0, 1.0, n_uniform + 2, dtype=np.float64)[1:-1]
        interior = a_b[..., None] * frac
        cand = np.concatenate([kinks, interior], axis=-1)
    else:
        cand = kinks
    cand.sort(axis=-1)
    return cand


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device if requested and available, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def price_error_bps(v_model: float, v_ref: float) -> float:
    """Absolute price error in basis points of initial premium A_0 (10^4 * |v - v_ref|)."""
    return 1e4 * abs(float(v_model) - float(v_ref))


def relative_error_bps(v_model: float, v_ref: float, eps: float = 1e-12) -> float:
    """Relative price error in basis points (10^4 * |v - v_ref| / |v_ref|)."""
    return 1e4 * abs(float(v_model) - float(v_ref)) / max(abs(float(v_ref)), eps)

"""Parameter-conditioned FiLM-PINO neural operator for discrete-withdrawal GMWB.

Each contract period ``k = 1, ..., M`` covers ``t in [t_{k-1}, t_k]`` in the local
time-to-anniversary clock ``tau = t_k - t`` and is approximated by a FiLM-modulated
residual network conditioned on the 5D physical parameter vector

    psi = (alpha, g, kappa, x0, rho_sv)

in the exact order of :class:`pinnsurance.specs.PINOParamRanges`:

    k = M:  V = s_M(alpha, kappa) e^{-alpha tau} w + Put(tau, w; K(a, g, kappa), r, alpha, sqrt(v)) + tau * R_M(tau, w, a, v, r; psi)
    k < M:  V = s_k(alpha, kappa) e^{-alpha tau} w + R_k(tau, w, a, v, r; psi)

The market dynamics follow the 4D Heston + Hull-White generator with per-sample fee
rate ``alpha``, spot-variance correlation ``rho_sv``, and deterministic Gompertz
mortality hazard ``lambda(t_k - tau; x0)``.

Because the pricing PDE is affine in ``V``, the analytical baseline residual is
pre-computed once per collocation pool (with ``create_graph=False``) and stored as a
source term, so each training step differentiates only the network correction.

FiLM-PINO v3 adds an optional second-order Levenberg-Marquardt polish per period
(``GMWBPINO.fit(lm_steps > 0)``). Its residuals are built with ``fltorch.forward_operator``
(Taylor-mode jets, exact parity with :func:`heston_hw_4d_pde_residual`), its Jacobian with
``fltorch``'s layerwise ``LinearTape`` over both branch and trunk parameters, and the
polished weights are kept only if they lower the held-out loss.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from pinnsurance.models.networks import FiLMModifiedMLP, FiLMParams
from pinnsurance.models.pde_ops import (
    bs_put_baseline,
    compute_greeks,
    heston_hw_4d_pde_residual,
)
from pinnsurance.specs import (
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    PINOParamRanges,
    asymptotic_slope_batch_torch,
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

_REGIME_TOL = 1e-3  # withdrawals within 1e-3 of 0 or G classify as Hold / Guaranteed
_TIE_TOL = 1e-6  # surrender must beat best withdrawal by more than float32 noise
_TAU_MIN = 0.003  # smallest interior collocation time in units of dt
_TAU_WEIGHT = 0.03  # interior PDE weight: tau / (tau + _TAU_WEIGHT * dt)
_FINITE_CHECK_EVERY = 100  # avoid per-step GPU->CPU syncs
_GRAPH_WARMUP = 3  # eager steps before CUDA graph capture (initializes Adam state)
_GRAPH_MIN_STEPS = 20  # short runs do not repay capture overhead

# Strata as (name, rows per interior row). `wmax` is always last in _PDE_STRATA.
_PDE_STRATA = (("interior", 1.0), ("w0", 0.125), ("wmax", 0.125))
_DATA_STRATA = (("terminal", 1.0), ("a0", 0.125), ("zero", 0.125))


def _strata_sizes(strata: Sequence[tuple[str, float]], n: int) -> list[int]:
    return [max(1, int(round(n * share))) for _, share in strata]


def _rad_sample_indices(
    abs_err: Tensor,
    num_samples: int,
    rad_beta: float,
    rad_c: float,
    gen: torch.Generator,
) -> Tensor:
    """Draw ``num_samples`` indices with probability proportional to ``|e|^beta / mean(|e|^beta) + c``."""
    n_cand = int(abs_err.shape[0])
    if num_samples <= 0:
        return torch.empty(0, dtype=torch.long, device=abs_err.device)
    err = torch.nan_to_num(abs_err.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    beta = float(rad_beta)
    powered = err.pow(beta) if beta != 1.0 else err
    weights = powered / (powered.mean() + 1e-12) + float(rad_c)
    probs = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=1e-12)
    probs = probs / probs.sum()
    replacement = num_samples > n_cand
    try:
        return torch.multinomial(probs, num_samples=num_samples, replacement=replacement, generator=gen)
    except RuntimeError:
        return torch.multinomial(probs, num_samples=num_samples, replacement=True, generator=gen)


def _np_to_tensor(x: Any, dtype: torch.dtype, device: torch.device) -> Tensor:
    arr = np.asarray(x, dtype=np.float64)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.as_tensor(arr, dtype=dtype, device=device)


def _require_fltorch() -> Any:
    """Import :mod:`fltorch` lazily so the default (Adam-only) path does not depend on it."""
    try:
        import fltorch
    except ImportError as err:  # pragma: no cover - exercised only without fltorch installed
        raise ImportError("lm_steps > 0 and the fltorch operators need the 'fltorch' package") from err
    return fltorch


class PeriodPINONet(nn.Module):
    """Parameter-conditioned FiLM neural operator for one GMWB contract period.

    The branch MLP maps normalized physical parameters ``psi_norm in [-1, 1]^5`` to
    per-layer FiLM modulation pairs ``(gamma_l, beta_l)`` of shape ``(B, hidden_dim)``.
    Its output linear layer is zero-initialized so initial FiLM modulation is exact
    identity. The trunk is a :class:`FiLMModifiedMLP` over ``(tau, w, a, v, r)``.
    """

    psi_low: Tensor
    psi_high: Tensor

    def __init__(
        self,
        period_k: int,
        n_periods: int,
        dt: float,
        low: Sequence[float],
        high: Sequence[float],
        param_ranges: PINOParamRanges | None = None,
        hidden_dim: int = 160,
        num_layers: int = 4,
        branch_hidden: int = 128,
        use_put_baseline: bool = False,
    ) -> None:
        super().__init__()
        if not (1 <= int(period_k) <= int(n_periods)):
            raise ValueError(f"period_k must be in 1..{n_periods}, got {period_k}")
        self.period_k = int(period_k)
        self.n_periods = int(n_periods)
        self.dt = float(dt)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.branch_hidden = int(branch_hidden)
        self.use_put_baseline = bool(use_put_baseline)

        ranges = PINOParamRanges() if param_ranges is None else param_ranges
        lo_np, hi_np = ranges.as_bounds()
        self.register_buffer("psi_low", torch.as_tensor(lo_np, dtype=torch.get_default_dtype()))
        self.register_buffer("psi_high", torch.as_tensor(hi_np, dtype=torch.get_default_dtype()))

        self.branch = nn.Sequential(
            nn.Linear(5, self.branch_hidden),
            nn.SiLU(),
            nn.Linear(self.branch_hidden, self.branch_hidden),
            nn.SiLU(),
            nn.Linear(self.branch_hidden, self.num_layers * 2 * self.hidden_dim),
        )
        self.trunk = FiLMModifiedMLP(
            in_dim=5,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            out_dim=1,
            low=low,
            high=high,
            head_gain=0.0 if self.use_put_baseline else 0.1,
        )
        self._reset_branch_parameters()

    @property
    def dtype(self) -> torch.dtype:
        return self.trunk.head.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.psi_low.device

    def _reset_branch_parameters(self) -> None:
        """Xavier-init hidden branch layers and zero-init output head for identity FiLM."""
        linears = [m for m in self.branch if isinstance(m, nn.Linear)]
        for layer in linears[:-1]:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(linears[-1].weight)
        nn.init.zeros_(linears[-1].bias)

    def reset_parameters(self) -> None:
        """Reset both trunk and branch parameters to their initial distributions."""
        self.trunk.reset_parameters()
        self._reset_branch_parameters()

    def param_ranges_norm(self, psi: Tensor) -> Tensor:
        """Normalize physical parameters ``psi`` of shape ``(..., 5)`` to ``[-1, 1]^5``."""
        psi_t = psi.to(device=self.psi_low.device, dtype=self.psi_low.dtype)
        return (2.0 * psi_t - (self.psi_high + self.psi_low)) / (self.psi_high - self.psi_low)

    def compute_film_params(self, psi: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Compute ``num_layers`` FiLM pairs ``(gamma_l, beta_l)`` of shape ``(B, hidden_dim)``."""
        if psi.ndim == 1:
            if psi.shape[0] != 5:
                raise ValueError(f"Expected 5 parameter values, got shape {tuple(psi.shape)}")
            psi = psi.unsqueeze(0)
        elif psi.ndim != 2 or psi.shape[1] != 5:
            raise ValueError(f"Expected psi shape (B, 5) or (5,), got {tuple(psi.shape)}")
        psi_norm = self.param_ranges_norm(psi)
        raw = self.branch(psi_norm).view(psi_norm.shape[0], self.num_layers, 2, self.hidden_dim)
        return [(raw[:, l, 0, :], raw[:, l, 1, :]) for l in range(self.num_layers)]

    def _prepare_inputs(
        self,
        tau: Tensor,
        w: Tensor,
        a: Tensor,
        v: Tensor,
        r: Tensor,
        psi: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        dev, dt = self.device, self.dtype
        cols = [x.reshape(-1, 1).to(device=dev, dtype=dt) for x in (tau, w, a, v, r)]
        batch = max(c.shape[0] for c in cols)
        cols = [c.expand(batch, 1) if c.shape[0] == 1 else c for c in cols]
        for c in cols:
            if c.shape[0] != batch:
                raise ValueError(f"Mismatched batch size {c.shape[0]} vs {batch}")

        psi_t = psi.to(device=dev, dtype=dt)
        if psi_t.ndim == 1:
            if psi_t.shape[0] != 5:
                raise ValueError(f"Expected 5 parameter values, got {tuple(psi_t.shape)}")
            psi_t = psi_t.unsqueeze(0).expand(batch, 5)
        elif psi_t.ndim == 2 and psi_t.shape[1] == 5:
            if psi_t.shape[0] == 1 and batch > 1:
                psi_t = psi_t.expand(batch, 5)
            elif psi_t.shape[0] != batch:
                raise ValueError(f"psi batch {psi_t.shape[0]} does not match state batch {batch}")
        else:
            raise ValueError(f"Expected psi shape (B, 5) or (5,), got {tuple(psi_t.shape)}")
        return cols[0], cols[1], cols[2], cols[3], cols[4], psi_t

    def baseline(
        self,
        tau: Tensor,
        w: Tensor,
        a: Tensor,
        v: Tensor,
        r: Tensor,
        psi: Tensor,
    ) -> Tensor:
        """Analytical baseline (asymptotic linear term + Period-M Black-Scholes put)."""
        tau_c, w_c, a_c, v_c, r_c, psi_b = self._prepare_inputs(tau, w, a, v, r, psi)
        alpha = psi_b[:, 0:1]
        g = psi_b[:, 1:2]
        kappa = psi_b[:, 2:3]
        s_k = asymptotic_slope_batch_torch(self.period_k, self.n_periods, self.dt, alpha, kappa)
        linear = s_k * torch.exp(-alpha * tau_c) * w_c
        if not self.use_put_baseline:
            return linear

        # Evaluate put control variate in float64 so autograd Gamma stays accurate near tau -> 0.
        tau_d = tau_c.double()
        w_d = w_c.double()
        a_d = a_c.double()
        v_d = v_c.double()
        r_d = r_c.double()
        alpha_d = alpha.double()
        g_step_d = g.double() * self.dt
        kappa_d = kappa.double()
        strike_d = a_d - kappa_d * torch.clamp(a_d - g_step_d, min=0.0)
        sigma_eff_d = torch.sqrt(torch.clamp(v_d, min=1e-4))
        put = bs_put_baseline(tau_d, w_d, strike_d, r_d, alpha_d, sigma_eff_d).to(self.dtype)
        return linear + put

    def correction(
        self,
        tau: Tensor,
        w: Tensor,
        a: Tensor,
        v: Tensor,
        r: Tensor,
        psi: Tensor,
        film_params: FiLMParams | None = None,
    ) -> Tensor:
        """Trainable FiLM-trunk residual (scaled by ``tau`` on Period ``M``)."""
        tau_c, w_c, a_c, v_c, r_c, psi_b = self._prepare_inputs(tau, w, a, v, r, psi)
        if film_params is None:
            film_params = self.compute_film_params(psi_b)
        x_state = torch.cat([tau_c, w_c, a_c, v_c, r_c], dim=1)
        res = self.trunk(x_state, film_params=film_params)
        return tau_c * res if self.use_put_baseline else res

    def forward(
        self,
        tau: Tensor,
        w: Tensor,
        a: Tensor,
        v: Tensor,
        r: Tensor,
        psi: Tensor,
        film_params: FiLMParams | None = None,
    ) -> Tensor:
        """Evaluate ``V(tau, w, a, v, r; psi)`` with shape ``(B, 1)``."""
        return self.baseline(tau, w, a, v, r, psi) + self.correction(
            tau, w, a, v, r, psi, film_params=film_params
        )


@torch.no_grad()
def apply_impulse_operator_pino(
    eval_next_fn: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor],
    w: Tensor,
    a: Tensor,
    v: Tensor,
    r: Tensor,
    psi: Tensor,
    dt: float,
    n_gamma: int = 41,
    chunk_size: int = 32768,
) -> tuple[Tensor, Tensor, Tensor]:
    """Vectorized per-sample impulse operator ``M`` at an anniversary ``t_k < T``.

    ``V(t_k^-) = max( S(w, a; G_i, kappa_i), max_{gamma in [0, a]} f(gamma; G_i, kappa_i) + V(t_k^+, (w - gamma)^+, a - gamma, v, r; psi_i) )``

    Args:
        eval_next_fn: ``eval_next_fn(w_post, a_post, v_rep, r_rep, psi_rep)`` returning
            ``V(t_k^+)`` for flat chunks of length ``<= chunk_size``.
        w, a, v, r: pre-withdrawal state tensors, mutually broadcastable.
        psi: physical parameters ``(..., 5)`` or ``(5,)`` with order
            ``(alpha, g, kappa, x0, rho_sv)``.
        dt: anniversary period length ``T / M``.
        n_gamma: number of candidate withdrawal grid points (includes all kink points).
        chunk_size: maximum flattened elements per ``eval_next_fn`` call.

    Returns:
        ``(v_minus, gamma_star, regime_code)`` in the broadcast state shape.
        ``regime_code`` is ``int64`` with ``0=Hold, 1=Guaranteed, 2=Excess, 3=Surrender``.
        ``gamma_star`` is set to ``0.0`` where surrender is optimal.
    """
    if psi.shape[-1] != 5:
        raise ValueError(f"Expected psi last dimension 5, got shape {tuple(psi.shape)}")
    psi_lead = torch.empty(psi.shape[:-1], dtype=w.dtype, device=w.device)
    w_b, a_b, v_b, r_b, _ = torch.broadcast_tensors(w, a, v, r, psi_lead)
    shape = w_b.shape
    psi_b = psi.to(device=w_b.device, dtype=w_b.dtype).expand(*shape, 5)

    w_f = w_b.reshape(-1)
    a_f = a_b.reshape(-1)
    v_f = v_b.reshape(-1)
    r_f = r_b.reshape(-1)
    psi_f = psi_b.reshape(-1, 5)

    n_total = w_f.shape[0]
    v_minus_out = torch.empty(n_total, dtype=w_f.dtype, device=w_f.device)
    gamma_out = torch.empty(n_total, dtype=w_f.dtype, device=w_f.device)
    regime_out = torch.empty(n_total, dtype=torch.long, device=w_f.device)

    rows_per_chunk = max(1, int(chunk_size) // int(n_gamma))
    for start in range(0, n_total, rows_per_chunk):
        end = min(start + rows_per_chunk, n_total)
        w_s = w_f[start:end]
        a_s = a_f[start:end]
        v_s = v_f[start:end]
        r_s = r_f[start:end]
        psi_s = psi_f[start:end]
        g_step_s = psi_s[:, 1] * float(dt)
        kappa_s = psi_s[:, 2]

        cand_s = build_candidate_withdrawals(w_s, a_s, g_step_s, n_grid=n_gamma)
        w_post = torch.clamp(w_s[:, None] - cand_s, min=0.0).reshape(-1)
        a_post = torch.clamp(a_s[:, None] - cand_s, min=0.0).reshape(-1)
        v_rep = v_s.repeat_interleave(n_gamma)
        r_rep = r_s.repeat_interleave(n_gamma)
        psi_rep = psi_s.repeat_interleave(n_gamma, dim=0)

        if w_post.shape[0] <= chunk_size:
            v_post = eval_next_fn(w_post, a_post, v_rep, r_rep, psi_rep).reshape(-1).to(w_s.dtype)
        else:
            parts = []
            for c0 in range(0, w_post.shape[0], chunk_size):
                c1 = min(c0 + chunk_size, w_post.shape[0])
                part = eval_next_fn(
                    w_post[c0:c1], a_post[c0:c1], v_rep[c0:c1], r_rep[c0:c1], psi_rep[c0:c1]
                )
                parts.append(part.reshape(-1).to(w_s.dtype))
            v_post = torch.cat(parts, dim=0)

        # Exhausted contracts (w = a = 0) have exact zero continuation value.
        exhausted = (w_post <= 1e-7) & (a_post <= 1e-7)
        v_post = torch.where(exhausted, torch.zeros_like(v_post), v_post)

        total = withdrawal_cashflow(cand_s, g_step_s[:, None], kappa_s[:, None]) + v_post.view_as(
            cand_s
        )
        best, idx = total.max(dim=1)
        gamma_s = cand_s.gather(1, idx[:, None])[:, 0]
        surr_s = surrender_payoff(w_s, a_s, g_step_s, kappa_s)
        is_surr = (surr_s > best + _TIE_TOL) & (w_s > 1e-6)

        regime_s = (gamma_s > _REGIME_TOL).long() + (gamma_s > g_step_s + _REGIME_TOL).long()
        regime_s = regime_s.masked_fill(is_surr, REGIME_SURRENDER)
        gamma_s = gamma_s.masked_fill(is_surr, 0.0)
        v_minus_s = torch.maximum(best, surr_s)

        v_minus_out[start:end] = v_minus_s
        gamma_out[start:end] = gamma_s
        regime_out[start:end] = regime_s

    return v_minus_out.reshape(shape), gamma_out.reshape(shape), regime_out.reshape(shape)


@dataclass
class _PINOPool:
    """Pre-sampled GPU/CPU training pool for one period.

    ``pde`` rows are ``(tau, w, a, v, r, alpha, g, kappa, x0, rho_sv, weight, source)`` (12 cols).
    ``data`` rows are ``(tau, w, a, v, r, alpha, g, kappa, x0, rho_sv, weight, target)`` (12 cols).
    """

    n: int
    pde_sizes: list[int]
    data_sizes: list[int]
    pde: Tensor
    data: Tensor


class GMWBPINO:
    """Backward-in-time FiLM-PINO neural operator across the 5D GMWB parameter space."""

    def __init__(
        self,
        contract: GMWBContract | None = None,
        hhw_params: HestonHWParams | None = None,
        bounds: DomainBounds | None = None,
        param_ranges: PINOParamRanges | None = None,
        hidden_dim: int = 160,
        num_layers: int = 4,
        branch_hidden: int = 128,
        device: torch.device | str | None = None,
    ) -> None:
        self.contract = GMWBContract() if contract is None else contract
        self.hhw_params = HestonHWParams() if hhw_params is None else hhw_params
        self.bounds = DomainBounds() if bounds is None else bounds
        self.param_ranges = PINOParamRanges() if param_ranges is None else param_ranges
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.branch_hidden = int(branch_hidden)
        self.device = get_device() if device is None else torch.device(device)
        self.history: dict[str, Any] = {}
        self._sobol_seed: int = 0

        b = self.bounds
        c = self.contract
        low = [0.0, b.w_min, b.a_min, b.v_min, b.r_min]
        high = [c.dt, b.w_max, b.a_max, b.v_max, b.r_max]

        self.period_nets = nn.ModuleDict()
        for k in range(1, c.n_periods + 1):
            self.period_nets[str(k)] = PeriodPINONet(
                period_k=k,
                n_periods=c.n_periods,
                dt=c.dt,
                low=low,
                high=high,
                param_ranges=self.param_ranges,
                hidden_dim=self.hidden_dim,
                num_layers=self.num_layers,
                branch_hidden=self.branch_hidden,
                use_put_baseline=(k == c.n_periods),
            )
        self.period_nets.to(self.device)

    # ------------------------------------------------------------ sampling & PDE

    def _sample_states_and_psi(
        self,
        n: int,
        gen: torch.Generator,
        use_sobol: bool = True,
        sobol_seed: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample ``n`` stratified state rows ``(tau, w, a, v, r)`` and parameter rows ``psi``.

        When ``use_sobol=True``, the 10D unit-cube base draws come from a fresh scrambled
        Sobol QMC sequence (drawn on CPU then transferred to ``self.device``) with an
        advancing seed counter so consecutive pools are independent. Includes:
        - 15% of ``psi`` draws pushed toward faces / outer 10% margins of ``param_ranges``
        - kink-focused ``w`` draws near both ``w = a`` and ``w = K(a) = a - kappa * (a - G)^+``
        All sampled ``x`` and ``psi`` are guaranteed to stay strictly within bounds.
        """
        dev = self.device
        dt = self.contract.dt
        b = self.bounds

        def rand(shape: tuple[int, ...] = (n,)) -> Tensor:
            return torch.rand(shape, generator=gen, device=dev)

        if use_sobol:
            if sobol_seed is None:
                sobol_seed = self._sobol_seed
                self._sobol_seed += 1
            engine = torch.quasirandom.SobolEngine(
                dimension=10, scramble=True, seed=int(sobol_seed)
            )
            u_base = engine.draw(n, dtype=torch.float32).to(dev).clamp(0.0, 1.0)
            tau_u, w_u, a_u, v_u, r_u = u_base[:, 0], u_base[:, 1], u_base[:, 2], u_base[:, 3], u_base[:, 4]
            psi_u = u_base[:, 5:10].clone()
        else:
            tau_u = rand()
            w_u = rand()
            a_u = rand()
            v_u = rand()
            r_u = rand()
            psi_u = rand((n, 5))

        # Push 15% of psi draws toward faces or outer 10% margins along 1 random parameter dim
        if n > 0:
            is_face = rand() < 0.15
            face_rows = is_face.nonzero(as_tuple=False).reshape(-1)
            n_face = int(face_rows.shape[0])
            if n_face > 0:
                dim_idx = torch.randint(0, 5, (n_face,), generator=gen, device=dev)
                hi_side = torch.rand((n_face,), generator=gen, device=dev) < 0.5
                exact_face = torch.rand((n_face,), generator=gen, device=dev) < 0.5
                margin = 0.10 * torch.rand((n_face,), generator=gen, device=dev)
                u_edge = torch.where(exact_face, torch.zeros_like(margin), margin)
                u_face = torch.where(hi_side, 1.0 - u_edge, u_edge)
                psi_u[face_rows, dim_idx] = u_face

        lo_np, hi_np = self.param_ranges.as_bounds()
        psi_lo = torch.as_tensor(lo_np, dtype=torch.float32, device=dev)
        psi_hi = torch.as_tensor(hi_np, dtype=torch.float32, device=dev)
        psi = (psi_lo + (psi_hi - psi_lo) * psi_u).clamp(min=psi_lo, max=psi_hi)

        # tau: 40% squeezed quadratically toward anniversary (tau -> 0)
        u_tau = torch.where(rand() < 0.4, tau_u.square(), tau_u)
        tau = (dt * (_TAU_MIN + (1.0 - _TAU_MIN) * u_tau)).clamp(dt * _TAU_MIN, dt)

        # a: 10% exact a=0 (mortality boundary), 10% exact a=1 (inception), 15% near [0, 2G], 65% bulk
        g_step = psi[:, 1] * dt
        pick_a = rand()
        a = b.a_min + (b.a_max - b.a_min) * a_u
        low_a = (b.a_min + 2.0 * g_step * a_u).clamp(min=b.a_min, max=b.a_max)
        a = torch.where(pick_a < 0.35, low_a, a)
        a = torch.where(pick_a < 0.20, torch.full_like(a, b.a_max), a)
        a = torch.where(pick_a < 0.10, torch.full_like(a, b.a_min), a).clamp(b.a_min, b.a_max)

        # w: 20% near w=a, 15% near effective strike K(a)=a-kappa*(a-G)^+, 30% lower range, 35% full
        kappa = psi[:, 2]
        strike_k = a - kappa * torch.clamp(a - g_step, min=0.0)
        spread_a = (0.03 + 0.25 * a) * torch.randn(n, generator=gen, device=dev)
        spread_k = (0.02 + 0.20 * strike_k) * torch.randn(n, generator=gen, device=dev)
        pick_w = rand()
        w = b.w_min + (b.w_max - b.w_min) * w_u
        w = torch.where(pick_w < 0.65, b.w_min + 0.4 * (b.w_max - b.w_min) * w_u, w)
        w = torch.where(pick_w < 0.35, strike_k + spread_k, w)
        w = torch.where(pick_w < 0.20, a + spread_a, w).clamp(b.w_min, b.w_max)

        v = (b.v_min + (b.v_max - b.v_min) * v_u).clamp(b.v_min, b.v_max)
        r = (b.r_min + (b.r_max - b.r_min) * r_u).clamp(b.r_min, b.r_max)
        x = torch.stack([tau, w, a, v, r], dim=1)
        return x, psi

    def _residual(
        self,
        k: int,
        value_fn: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor],
        x: Tensor,
        psi: Tensor,
        create_graph: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        tau, w, a, v, r = x.unbind(1)
        t_end = k * self.contract.dt
        alpha_b = psi[:, 0]
        x0_b = psi[:, 3]
        rho_sv_b = psi[:, 4]
        lam_b = gompertz_mortality(t_end - tau.detach(), x0_b)
        return heston_hw_4d_pde_residual(
            value_fn,
            tau,
            w,
            a,
            v,
            r,
            alpha=alpha_b,
            hhw_params=self.hhw_params,
            rho_sv_override=rho_sv_b,
            lam_override=lam_b,
            create_graph=create_graph,
        )

    def _penalized(
        self,
        k: int,
        value_fn: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor],
        x: Tensor,
        psi: Tensor,
        n_wmax: int,
        create_graph: bool,
    ) -> Tensor:
        """PDE residual on interior + ``w = 0`` strata, and ``V_ww`` on trailing ``w = w_max``."""
        residual, _, grads = self._residual(k, value_fn, x, psi, create_graph)
        return torch.cat([residual[:-n_wmax], grads["V_ww"][-n_wmax:]], dim=0)

    def _baseline_source_chunked(
        self,
        k: int,
        net: PeriodPINONet,
        x: Tensor,
        psi: Tensor,
        n_wmax: int,
        chunk_size: int = 16384,
    ) -> Tensor:
        """Pre-compute affine PDE source ``P(base) - P(0)`` in chunks with ``create_graph=False``."""
        n_total = x.shape[0]
        n_pde = n_total - n_wmax
        out = torch.empty((n_total, 1), dtype=x.dtype, device=x.device)

        def zero(tau: Tensor, *_: Tensor) -> Tensor:
            return torch.zeros_like(tau)

        # Interior + w0 rows: residual(base) - residual(0)
        for s0 in range(0, n_pde, chunk_size):
            s1 = min(s0 + chunk_size, n_pde)
            x_c, psi_c = x[s0:s1], psi[s0:s1]
            res_base, _, _ = self._residual(
                k, lambda t_, w_, a_, v_, r_: net.baseline(t_, w_, a_, v_, r_, psi_c), x_c, psi_c, False
            )
            res_zero, _, _ = self._residual(k, zero, x_c, psi_c, False)
            out[s0:s1] = (res_base - res_zero).detach()

        # wmax rows: V_ww(base) - V_ww(0) = V_ww(base)
        for s0 in range(n_pde, n_total, chunk_size):
            s1 = min(s0 + chunk_size, n_total)
            x_c, psi_c = x[s0:s1], psi[s0:s1]
            _, _, grads_base = self._residual(
                k, lambda t_, w_, a_, v_, r_: net.baseline(t_, w_, a_, v_, r_, psi_c), x_c, psi_c, False
            )
            out[s0:s1] = grads_base["V_ww"].detach()

        return out

    def _pde_rows(
        self,
        k: int,
        n: int,
        gen: torch.Generator,
        coef: dict[str, float],
        use_sobol: bool = True,
    ) -> tuple[list[int], Tensor]:
        net, dt = self.period_nets[str(k)], self.contract.dt
        sizes = _strata_sizes(_PDE_STRATA, n)
        total = sum(sizes)
        x, psi = self._sample_states_and_psi(total, gen, use_sobol=use_sobol)
        _, w0_part, wmax_part = x.split(sizes)
        w0_part[:, 1] = self.bounds.w_min
        wmax_part[:, 1] = self.bounds.w_max

        weight = torch.cat(
            [x.new_full((m, 1), coef[name] / m) for (name, _), m in zip(_PDE_STRATA, sizes)],
            dim=0,
        )
        weight *= total  # loss takes mean over all PDE rows
        tau_int = x[: sizes[0], :1]
        weight[: sizes[0]] *= tau_int / (tau_int + _TAU_WEIGHT * dt)

        source = self._baseline_source_chunked(k, net, x, psi, n_wmax=sizes[-1])
        return sizes, torch.cat([x, psi, weight, source], dim=1)

    def _pde_rows_rad(
        self,
        k: int,
        n: int,
        gen: torch.Generator,
        coef: dict[str, float],
        rad_beta: float,
        rad_c: float,
        use_sobol: bool = True,
        chunk_size: int = 16384,
    ) -> tuple[list[int], Tensor]:
        """Build a RAD-refreshed PDE pool by scoring an oversampled interior candidate set."""
        net, dt = self.period_nets[str(k)], self.contract.dt
        sizes = _strata_sizes(_PDE_STRATA, n)
        n_int, n_w0, n_wmax = sizes
        total = sum(sizes)

        n_cand = max(n_int, min(2 * n, 131072))
        x_cand, psi_cand = self._sample_states_and_psi(n_cand, gen, use_sobol=use_sobol)
        source_cand = torch.empty((n_cand, 1), dtype=x_cand.dtype, device=x_cand.device)
        abs_res = torch.empty((n_cand,), dtype=x_cand.dtype, device=x_cand.device)

        def zero(tau: Tensor, *_: Tensor) -> Tensor:
            return torch.zeros_like(tau)

        prev_req_grad = [p.requires_grad for p in net.parameters()]
        net.requires_grad_(False)
        try:
            for s0 in range(0, n_cand, chunk_size):
                s1 = min(s0 + chunk_size, n_cand)
                x_c, psi_c = x_cand[s0:s1], psi_cand[s0:s1]
                res_base, _, _ = self._residual(
                    k, lambda t_, w_, a_, v_, r_: net.baseline(t_, w_, a_, v_, r_, psi_c), x_c, psi_c, False
                )
                res_zero, _, _ = self._residual(k, zero, x_c, psi_c, False)
                src_c = (res_base - res_zero).detach()
                res_corr, _, _ = self._residual(
                    k, lambda t_, w_, a_, v_, r_: net.correction(t_, w_, a_, v_, r_, psi_c), x_c, psi_c, False
                )
                source_cand[s0:s1] = src_c
                abs_res[s0:s1] = (res_corr.detach() + src_c)[:, 0].abs()
        finally:
            for p, req in zip(net.parameters(), prev_req_grad):
                p.requires_grad_(req)

        sel = _rad_sample_indices(abs_res, n_int, rad_beta=rad_beta, rad_c=rad_c, gen=gen)
        x_int = x_cand[sel]
        psi_int = psi_cand[sel]
        source_int = source_cand[sel]

        # Fresh boundary strata (w = w_min and w = w_max)
        x_bnd, psi_bnd = self._sample_states_and_psi(n_w0 + n_wmax, gen, use_sobol=use_sobol)
        x_bnd[:n_w0, 1] = self.bounds.w_min
        x_bnd[n_w0:, 1] = self.bounds.w_max
        source_bnd = self._baseline_source_chunked(k, net, x_bnd, psi_bnd, n_wmax=n_wmax, chunk_size=chunk_size)

        x = torch.cat([x_int, x_bnd], dim=0)
        psi = torch.cat([psi_int, psi_bnd], dim=0)
        source = torch.cat([source_int, source_bnd], dim=0)

        weight = torch.cat(
            [x.new_full((m, 1), coef[name] / m) for (name, _), m in zip(_PDE_STRATA, sizes)],
            dim=0,
        )
        weight *= total
        tau_int = x[:n_int, :1]
        weight[:n_int] *= tau_int / (tau_int + _TAU_WEIGHT * dt)
        return sizes, torch.cat([x, psi, weight, source], dim=1)

    def _continuation(self, k: int) -> Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]:
        """Post-withdrawal continuation ``V(t_k^+, w, a, v, r; psi)`` from trained period ``k + 1``."""
        net, dt = self.period_nets[str(k + 1)], self.contract.dt
        return lambda w, a, v, r, psi: net(torch.full_like(w, dt), w, a, v, r, psi)

    def _data_rows(
        self,
        k: int,
        n: int,
        gen: torch.Generator,
        data_coef: dict[str, float],
        n_gamma: int,
        use_sobol: bool = True,
    ) -> tuple[list[int], Tensor]:
        net, c = self.period_nets[str(k)], self.contract
        sizes = _strata_sizes(_DATA_STRATA, n)
        n_term, n_a0, n_zero = sizes
        total = sum(sizes)
        x, psi = self._sample_states_and_psi(total, gen, use_sobol=use_sobol)
        term_x, a0_x, zero_x = x.split(sizes)
        term_x[:, 0] = 0.0  # tau = 0 (at anniversary t_k^-)
        a0_x[:, 2] = 0.0  # a = 0 (1-homogeneous in w under Gompertz mortality)
        zero_x[:, 1] = 0.0  # w = 0, a = 0 (exhausted contract -> exact 0)
        zero_x[:, 2] = 0.0

        w_t, a_t, v_t, r_t = term_x[:, 1], term_x[:, 2], term_x[:, 3], term_x[:, 4]
        psi_t = psi[:n_term]

        if k == c.n_periods:
            value = terminal_payoff(w_t, a_t, psi_t[:, 1] * c.dt, psi_t[:, 2])
        else:
            value, _, _ = apply_impulse_operator_pino(
                self._continuation(k),
                w_t,
                a_t,
                v_t,
                r_t,
                psi_t,
                dt=c.dt,
                n_gamma=n_gamma,
                chunk_size=131072,
            )
        with torch.no_grad():
            base = net.baseline(term_x[:, 0], w_t, a_t, v_t, r_t, psi_t)
            target_term = value[:, None] - base
            target = torch.cat([target_term, target_term.new_zeros(n_a0 + n_zero, 1)], dim=0)
        weight = torch.cat(
            [x.new_full((m, 1), data_coef[name] / m) for (name, _), m in zip(_DATA_STRATA, sizes)],
            dim=0,
        )
        weight *= total
        return sizes, torch.cat([x, psi, weight, target], dim=1)

    def _data_rows_rad(
        self,
        k: int,
        n: int,
        gen: torch.Generator,
        data_coef: dict[str, float],
        n_gamma: int,
        rad_beta: float,
        rad_c: float,
        use_sobol: bool = True,
        chunk_size: int = 16384,
    ) -> tuple[list[int], Tensor]:
        """Build a RAD-refreshed data pool: 50% Sobol/uniform + 50% RAD terminal rows plus fresh boundaries."""
        net, c = self.period_nets[str(k)], self.contract
        sizes = _strata_sizes(_DATA_STRATA, n)
        n_term, n_a0, n_zero = sizes
        total = sum(sizes)

        n_cand = min(max(n_term, int(round(1.5 * n_term))), max(n_term, 49152))
        term_x_cand, psi_cand = self._sample_states_and_psi(n_cand, gen, use_sobol=use_sobol)
        term_x_cand[:, 0] = 0.0

        w_t, a_t, v_t, r_t = term_x_cand[:, 1], term_x_cand[:, 2], term_x_cand[:, 3], term_x_cand[:, 4]
        if k == c.n_periods:
            value = terminal_payoff(w_t, a_t, psi_cand[:, 1] * c.dt, psi_cand[:, 2])
        else:
            value, _, _ = apply_impulse_operator_pino(
                self._continuation(k),
                w_t,
                a_t,
                v_t,
                r_t,
                psi_cand,
                dt=c.dt,
                n_gamma=n_gamma,
                chunk_size=131072,
            )

        with torch.no_grad():
            base = net.baseline(term_x_cand[:, 0], w_t, a_t, v_t, r_t, psi_cand)
            target_cand = value[:, None] - base
            corr_parts = []
            for s0 in range(0, n_cand, chunk_size):
                s1 = min(s0 + chunk_size, n_cand)
                xc = term_x_cand[s0:s1]
                corr_parts.append(
                    net.correction(xc[:, 0], xc[:, 1], xc[:, 2], xc[:, 3], xc[:, 4], psi_cand[s0:s1])
                )
            corr_cand = torch.cat(corr_parts, dim=0)
            abs_err = (corr_cand - target_cand)[:, 0].abs()

        n_term_unif = n_term // 2
        n_term_rad = n_term - n_term_unif
        unif_idx = torch.arange(n_term_unif, dtype=torch.long, device=self.device)
        if n_cand - n_term_unif > n_term_rad:
            rad_local = _rad_sample_indices(
                abs_err[n_term_unif:], n_term_rad, rad_beta=rad_beta, rad_c=rad_c, gen=gen
            )
            rad_idx = rad_local + n_term_unif
        else:
            rad_idx = _rad_sample_indices(abs_err, n_term_rad, rad_beta=rad_beta, rad_c=rad_c, gen=gen)
        sel = torch.cat([unif_idx, rad_idx], dim=0)

        term_x = term_x_cand[sel]
        term_psi = psi_cand[sel]
        target_term = target_cand[sel]

        # Fresh a = 0 and exhausted (w = a = 0) boundary strata
        bnd_x, bnd_psi = self._sample_states_and_psi(n_a0 + n_zero, gen, use_sobol=use_sobol)
        bnd_x[:n_a0, 2] = 0.0
        bnd_x[n_a0:, 1] = 0.0
        bnd_x[n_a0:, 2] = 0.0

        x = torch.cat([term_x, bnd_x], dim=0)
        psi = torch.cat([term_psi, bnd_psi], dim=0)
        target = torch.cat([target_term, target_term.new_zeros(n_a0 + n_zero, 1)], dim=0)
        weight = torch.cat(
            [x.new_full((m, 1), data_coef[name] / m) for (name, _), m in zip(_DATA_STRATA, sizes)],
            dim=0,
        )
        weight *= total
        return sizes, torch.cat([x, psi, weight, target], dim=1)

    def _batch_indices(
        self, pool: _PINOPool, batch: int, steps: int, gen: torch.Generator
    ) -> tuple[Tensor, Tensor, list[int], list[int]]:
        def draw(strata: Sequence[tuple[str, float]], pool_sizes: list[int]) -> tuple[Tensor, list[int]]:
            b_sizes = _strata_sizes(strata, batch)
            blocks = []
            offset = 0
            for pool_sz, take in zip(pool_sizes, b_sizes):
                idx = torch.randint(pool_sz, (steps, take), generator=gen, device=self.device)
                blocks.append(idx + offset)
                offset += pool_sz
            return torch.cat(blocks, dim=1), b_sizes

        pde_idx, pde_b_sizes = draw(_PDE_STRATA, pool.pde_sizes)
        data_idx, data_b_sizes = draw(_DATA_STRATA, pool.data_sizes)
        return pde_idx, data_idx, pde_b_sizes, data_b_sizes

    def _loss(
        self,
        k: int,
        pde: Tensor,
        data: Tensor,
        n_wmax: int,
        data_sizes: list[int],
        create_graph: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        net = self.period_nets[str(k)]
        x, psi, weight, source = pde.split((5, 5, 1, 1), dim=1)
        pde_err = (
            self._penalized(
                k,
                lambda t_, w_, a_, v_, r_: net.correction(t_, w_, a_, v_, r_, psi),
                x,
                psi,
                n_wmax=n_wmax,
                create_graph=create_graph,
            )
            + source
        )
        x_d, psi_d, weight_d, target = data.split((5, 5, 1, 1), dim=1)
        n_term, n_a0, n_zero = data_sizes
        with torch.set_grad_enabled(create_graph):
            term_x, a0_x, zero_x = x_d.split(data_sizes, dim=0)
            term_psi, a0_psi, zero_psi = psi_d.split(data_sizes, dim=0)
            corr_term = net.correction(
                term_x[:, 0], term_x[:, 1], term_x[:, 2], term_x[:, 3], term_x[:, 4], term_psi
            )
            corr_zero = net.correction(
                zero_x[:, 0], zero_x[:, 1], zero_x[:, 2], zero_x[:, 3], zero_x[:, 4], zero_psi
            )
            # At a = 0 with mortality > 0, V is 1-homogeneous in w (and baseline is linear in w): R - w * R_w = 0.
            with torch.enable_grad():
                w_a0 = a0_x[:, 1:2].detach().clone().requires_grad_(True)
                corr_a0 = net.correction(
                    a0_x[:, 0:1], w_a0, a0_x[:, 2:3], a0_x[:, 3:4], a0_x[:, 4:5], a0_psi
                )
                (dcorr_dw,) = torch.autograd.grad(
                    corr_a0,
                    w_a0,
                    grad_outputs=torch.ones_like(corr_a0),
                    create_graph=create_graph,
                    retain_graph=create_graph,
                )
                homog_err = corr_a0 - w_a0 * dcorr_dw
                if not create_graph:
                    homog_err = homog_err.detach()
            corr_d = torch.cat([corr_term, homog_err, corr_zero], dim=0)
            data_err = corr_d - target
            loss = (weight * pde_err.square()).mean() + (weight_d * data_err.square()).mean()
        return loss, pde_err.detach(), data_err.detach()

    def _metrics(self, k: int, pool: _PINOPool) -> dict[str, float]:
        n_int = pool.pde_sizes[0]
        n_wmax = pool.pde_sizes[-1]
        n_term = pool.data_sizes[0]
        loss, pde_err, data_err = self._loss(
            k, pool.pde, pool.data, n_wmax=n_wmax, data_sizes=pool.data_sizes, create_graph=False
        )
        pde_rmse = pde_err[:n_int].square().mean().sqrt()
        term_rmse = data_err[:n_term].square().mean().sqrt()
        vals = torch.stack([loss.detach(), pde_rmse, term_rmse]).tolist()
        return {"loss": vals[0], "pde_rmse": vals[1], "term_rmse": vals[2]}

    # ------------------------------------------------- fltorch operators & LM

    def _build_4d_operator_coeffs(
        self, k: int, x: Tensor, psi: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, list[int]]:
        """Per-point coefficients of the Heston + Hull-White generator for ``fltorch.forward_operator``.

        Returns ``(A, drift, lam, dims)`` with ``dims = [1, 3, 4]`` (``w, v, r``), ``A`` of shape
        ``(N, 3, 3)`` and ``drift`` of shape ``(N, 3)`` such that
        ``0.5 tr(A H) + drift . grad`` equals the diffusion + correlation + drift part of
        :func:`heston_hw_4d_pde_residual` verbatim (per-sample ``alpha``, ``rho_sv`` and Gompertz
        hazard ``lam = gompertz_mortality(k dt - tau, x0)`` of shape ``(N,)``).
        """
        p = self.hhw_params
        tau, w, _, v, r = x.detach().unbind(1)
        psi_d = psi.detach().to(x)
        alpha, x0, rho_sv = psi_d[:, 0], psi_d[:, 3], psi_d[:, 4]
        lam = gompertz_mortality(k * self.contract.dt - tau, x0)
        v_pos = v.clamp(min=0.0)
        sqrt_v = v_pos.sqrt()
        xi, sigma_r = p.xi, p.sigma_r

        a_ww = v * w.square()
        a_vv = (xi**2) * v
        a_rr = torch.full_like(v, sigma_r**2)
        a_wv = rho_sv * xi * v * w
        a_wr = p.rho_sr * sigma_r * sqrt_v * w
        a_vr = p.rho_vr * xi * sigma_r * sqrt_v
        A = torch.stack(
            [
                torch.stack([a_ww, a_wv, a_wr], dim=1),
                torch.stack([a_wv, a_vv, a_vr], dim=1),
                torch.stack([a_wr, a_vr, a_rr], dim=1),
            ],
            dim=1,
        )
        drift = torch.stack(
            [
                (r - alpha) * w,
                p.kappa_v * (p.theta_v - v),
                p.kappa_r * (p.theta_r - r),
            ],
            dim=1,
        )
        return A, drift, lam, [1, 3, 4]

    @staticmethod
    def _fl_correction_fn(net: PeriodPINONet, film: FiLMParams) -> Callable[[Any], Any]:
        """``x -> correction(x)`` on a ``(N, 5)`` state (or ``fltorch`` jet) with fixed FiLM pairs."""
        if net.use_put_baseline:
            return lambda x_in: x_in[:, 0:1] * net.trunk(x_in, film_params=film)
        return lambda x_in: net.trunk(x_in, film_params=film)

    def _fl_pde_residual(
        self,
        k: int,
        value_fn: Callable[[Any], Any],
        x: Tensor,
        psi: Tensor,
        coeffs: tuple[Tensor, Tensor, Tensor, list[int]] | None = None,
    ) -> Tensor:
        """``fltorch`` jet version of :func:`heston_hw_4d_pde_residual`, shape ``(N,)``.

        ``value_fn`` maps a ``(N, 5)`` state ``(tau, w, a, v, r)`` to ``(N, 1)`` and must be
        built from operations ``fltorch.forward_operator`` supports.
        """
        fl = _require_fltorch()
        A, drift, lam, dims = self._build_4d_operator_coeffs(k, x, psi) if coeffs is None else coeffs
        d = fl.forward_operator(value_fn, x, A=A, drift=drift, dims=dims, grad=True)
        w, r = x[:, 1].detach(), x[:, 4].detach()
        value = d.value[:, 0]
        generator = d.lap[:, 0] - (r + lam) * value + lam * w
        return d.grad[:, 0, 0] - generator

    def _build_lm_residuals(
        self,
        k: int,
        pde_sizes: list[int],
        pde_t: Tensor,
        data_sizes: list[int],
        data_t: Tensor,
    ) -> Callable[[], dict[str, Tensor]]:
        """Residual closure for ``fltorch.LevenbergMarquardt`` on a fixed polish pool.

        ``pde_t`` / ``data_t`` are rows as built by :meth:`_pde_rows` / :meth:`_data_rows`.
        The closure returns blocks ``pde`` (interior + ``w = 0``), ``wmax``, ``term``, ``a0``
        and ``zero`` with ``sum_b mean_i r_b[i]^2 == _loss(k, pde_t, data_t, ...)``.
        """
        fl = _require_fltorch()
        net = self.period_nets[str(k)]
        pde_t, data_t = pde_t.detach(), data_t.detach()
        n_int, n_w0, n_wmax = pde_sizes
        n_main, n_pde_all = n_int + n_w0, sum(pde_sizes)
        x_p, psi_p, wt_p, src_p = pde_t.split((5, 5, 1, 1), dim=1)
        x_main, psi_main, src_main = x_p[:n_main], psi_p[:n_main], src_p[:n_main, 0]
        x_wmax, psi_wmax, src_wmax = x_p[n_main:], psi_p[n_main:], src_p[n_main:, 0]
        s_main = (wt_p[:n_main, 0] * (n_main / n_pde_all)).sqrt()
        s_wmax = (wt_p[n_main:, 0] * (n_wmax / n_pde_all)).sqrt()

        coeffs_main = self._build_4d_operator_coeffs(k, x_main, psi_main)
        lam_main = coeffs_main[2]
        r_main, w_main = x_main[:, 4], x_main[:, 1]
        disc_main = r_main + lam_main
        death_main = lam_main * w_main
        a_wmax = torch.full((1,), 2.0, dtype=x_p.dtype, device=x_p.device)  # 0.5 * 2 * V_ww

        n_term, n_a0, n_zero = data_sizes
        n_data_all = sum(data_sizes)
        x_d, psi_d, wt_d, tgt_d = data_t.split((5, 5, 1, 1), dim=1)
        x_term, x_a0, x_zero = x_d.split(data_sizes, dim=0)
        psi_term, psi_a0, psi_zero = psi_d.split(data_sizes, dim=0)
        wt_term, wt_a0, wt_zero = wt_d[:, 0].split(data_sizes, dim=0)
        tgt_term = tgt_d[:n_term, 0]
        s_term = (wt_term * (n_term / n_data_all)).sqrt()
        s_a0 = (wt_a0 * (n_a0 / n_data_all)).sqrt()
        s_zero = (wt_zero * (n_zero / n_data_all)).sqrt()
        a_zero = torch.zeros(1, dtype=x_d.dtype, device=x_d.device)

        A_main, drift_main, _, dims_main = coeffs_main

        def residuals() -> dict[str, Tensor]:
            # One FiLM branch + trunk evaluation per block, all inside the closure, so the
            # LinearTape records branch and trunk layers and every row depends on its own point.
            corr = self._fl_correction_fn(net, net.compute_film_params(psi_main))
            d = fl.forward_operator(corr, x_main, A=A_main, drift=drift_main, dims=dims_main, grad=True)
            pde = d.grad[:, 0, 0] - (d.lap[:, 0] - disc_main * d.value[:, 0] + death_main) + src_main

            corr = self._fl_correction_fn(net, net.compute_film_params(psi_wmax))
            d_w = fl.forward_operator(corr, x_wmax, A=a_wmax, dims=[1], grad=False)
            wmax = d_w.lap[:, 0] + src_wmax

            corr = self._fl_correction_fn(net, net.compute_film_params(psi_term))
            term = corr(x_term)[:, 0] - tgt_term

            corr = self._fl_correction_fn(net, net.compute_film_params(psi_a0))
            d_a = fl.forward_operator(corr, x_a0, A=a_zero, dims=[1], grad=True)
            a0 = d_a.value[:, 0] - x_a0[:, 1] * d_a.grad[:, 0, 1]

            corr = self._fl_correction_fn(net, net.compute_film_params(psi_zero))
            zero = corr(x_zero)[:, 0]
            return {
                "pde": s_main * pde,
                "wmax": s_wmax * wmax,
                "term": s_term * term,
                "a0": s_a0 * a0,
                "zero": s_zero * zero,
            }

        return residuals

    def _run_fltorch_lm_polish(
        self,
        k: int,
        held_out: _PINOPool,
        data_coef: dict[str, float],
        coef: dict[str, float],
        n_gamma: int,
        gen: torch.Generator,
        lm_steps: int,
        lm_n_pde: int,
        lm_n_term: int,
        lm_solver: str = "woodbury",
        lm_damping: float | str = "auto",
        lm_scaling: str = "marquardt",
        lm_solve_dtype: torch.dtype = torch.float64,
        use_sobol: bool = True,
    ) -> dict[str, Any]:
        """Second-order ``fltorch`` Levenberg-Marquardt polish of period ``k`` on a fresh QMC pool.

        The LM objective ``sum_b mean_i |r_b[i]|^2`` equals :meth:`_loss` on the polish pool
        exactly: every stratum keeps the ``_PDE_STRATA`` / ``_DATA_STRATA`` proportions and
        each block is scaled by ``sqrt(weight * n_b / n_group)``. The polished weights are kept
        only if the held-out loss strictly decreases; otherwise the pre-LM state is restored.
        """
        fl = _require_fltorch()
        t0 = time.perf_counter()
        net = self.period_nets[str(k)]
        net.requires_grad_(True)

        # Fresh polish pool; baseline sources and impulse targets are computed once here.
        pde_sizes, pde_t = self._pde_rows(k, lm_n_pde, gen, coef, use_sobol=use_sobol)
        data_sizes, data_t = self._data_rows(
            k, lm_n_term, gen, data_coef=data_coef, n_gamma=n_gamma, use_sobol=use_sobol
        )
        residuals = self._build_lm_residuals(k, pde_sizes, pde_t, data_sizes, data_t)
        n_rows = int(pde_t.shape[0] + data_t.shape[0])

        pre_state = {n: t.detach().clone() for n, t in net.state_dict().items()}
        pre_val = self._metrics(k, held_out)
        best_state = pre_state
        best_val = pre_val
        best_step = 0
        last_val: dict[str, float] | None = None

        opt = fl.LevenbergMarquardt(
            net,
            damping=lm_damping,
            scaling=lm_scaling,
            solver=lm_solver,
            jacobian="auto",
            solve_dtype=lm_solve_dtype,
        )
        steps_run = 0
        accepted = 0
        rejected_streak = 0
        train_losses: list[float] = []
        failure: str | None = None
        last_checked_step = 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(int(lm_steps)):
                try:
                    info = opt.step(residuals)
                except (FloatingPointError, torch.linalg.LinAlgError) as err:
                    failure = f"{type(err).__name__}: {err}"
                    break
                steps_run += 1
                if not train_losses:
                    train_losses.append(float(info.previous_loss))
                train_losses.append(float(info.loss))
                if not math.isfinite(info.loss):
                    failure = "non-finite LM objective"
                    break
                if info.accepted:
                    accepted += 1
                    rejected_streak = 0
                    if steps_run % 2 == 0 or steps_run == int(lm_steps):
                        if all(bool(torch.isfinite(p).all()) for p in net.parameters()):
                            cur_val = self._metrics(k, held_out)
                            last_val = cur_val
                            last_checked_step = steps_run
                            if math.isfinite(cur_val["loss"]) and cur_val["loss"] < best_val["loss"]:
                                best_val = cur_val
                                best_state = {n: t.detach().clone() for n, t in net.state_dict().items()}
                                best_step = steps_run
                else:
                    rejected_streak += 1
                if rejected_streak >= 3 or info.loss < 1e-9:
                    break
        fallback_warnings: list[str] = []
        for w in caught:
            if "autograd Jacobian" in str(w.message):
                fallback_warnings.append(str(w.message))
            else:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)

        if failure is None and accepted > 0 and steps_run > last_checked_step:
            if all(bool(torch.isfinite(p).all()) for p in net.parameters()):
                cur_val = self._metrics(k, held_out)
                last_val = cur_val
                if math.isfinite(cur_val["loss"]) and cur_val["loss"] < best_val["loss"]:
                    best_val = cur_val
                    best_state = {n: t.detach().clone() for n, t in net.state_dict().items()}
                    best_step = steps_run

        selected = (
            failure is None
            and best_step > 0
            and math.isfinite(best_val["loss"])
            and best_val["loss"] < pre_val["loss"]
        )
        if selected:
            net.load_state_dict(best_state)
        else:
            net.load_state_dict(pre_state)
        final = best_val if selected else pre_val
        reported_val = best_val if selected else last_val

        if opt.jacobian == "autograd":
            jac_mode = "autograd"
        elif steps_run > 0 or accepted > 0:
            jac_mode = "layerwise"
        else:
            jac_mode = "none"
        return {
            "lm_steps_run": int(steps_run),
            "lm_accepted_steps": int(accepted),
            "lm_best_step": int(best_step) if selected else 0,
            "lm_selected": bool(selected),
            "pre_lm_val_loss": float(pre_val["loss"]),
            "lm_val_loss": float(reported_val["loss"]) if reported_val is not None else float("nan"),
            "lm_jacobian_mode": jac_mode,
            "lm_solver": str(lm_solver),
            "lm_train_losses": train_losses,
            "lm_final_damping": float(opt.damping) if not isinstance(opt.damping, str) else float("nan"),
            "lm_failure": failure,
            "lm_fallback_warnings": fallback_warnings,
            "lm_num_params": int(opt.num_params),
            "lm_rows": n_rows,
            "lm_elapsed_sec": time.perf_counter() - t0,
            "metrics": final,
        }

    def _run_adam(
        self,
        k: int,
        pool: _PINOPool,
        held_out: _PINOPool,
        steps: int,
        batch_size: int,
        lr: float,
        min_lr: float,
        log_every: int,
        gen: torch.Generator,
        use_cuda_graph: bool,
        step_offset: int = 0,
        total_steps: int | None = None,
        ema_decay: float | None = None,
        ema_start_step: int = 0,
        init_adam_state: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, float]], list[Tensor] | None, list[dict[str, Any]]]:
        params = list(self.period_nets[str(k)].parameters())
        on_cuda = self.device.type == "cuda"
        pde_index, data_index, pde_b_sizes, data_b_sizes = self._batch_indices(pool, batch_size, steps, gen)
        n_wmax_batch = pde_b_sizes[-1]

        # Continuous cosine annealing LR schedule tabulated on device (CUDA-graph compatible)
        full_steps = steps if total_steps is None else int(total_steps)
        global_progress = torch.arange(
            step_offset, step_offset + steps, dtype=torch.float32, device=self.device
        )
        denom = max(1, full_steps - 1)
        rates = min_lr + 0.5 * (lr - min_lr) * (1.0 + torch.cos(math.pi * global_progress / denom))
        warmup_steps = min(full_steps, max(10, full_steps // 20))
        if warmup_steps > 1:
            rates = rates * ((global_progress + 1.0) / float(warmup_steps)).clamp(max=1.0)

        rate = torch.zeros((), dtype=torch.float32, device=self.device)
        last_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        cursor = torch.zeros(1, dtype=torch.long, device=self.device)

        # Optional CUDA-graph-compatible EMA weights: weight=1.0 before ema_start_step,
        # then weight=(1 - ema_decay) thereafter -> zero device->host sync or dynamic branching.
        use_ema = ema_decay is not None and 0.0 < float(ema_decay) < 1.0
        ema_params: list[Tensor] | None = None
        ema_weights: Tensor | None = None
        ema_w: Tensor | None = None
        if use_ema:
            param_dtype = params[0].dtype if params else torch.float32
            ema_params = [p.detach().clone() for p in params]
            ema_weights = torch.full(
                (steps,), 1.0 - float(ema_decay), dtype=param_dtype, device=self.device
            )
            start_clamped = max(0, min(steps, int(ema_start_step)))
            if start_clamped > 0:
                ema_weights[:start_clamped] = 1.0
            ema_w = torch.zeros((), dtype=param_dtype, device=self.device)

        optimizer = torch.optim.Adam(
            params,
            lr=rate,
            betas=(0.9, 0.99),
            fused=on_cuda,
            capturable=on_cuda,
        )
        if init_adam_state is not None:
            for p, st in zip(params, init_adam_state):
                if st:
                    optimizer.state[p] = {
                        k_s: (v_s.detach().clone() if isinstance(v_s, Tensor) else v_s)
                        for k_s, v_s in st.items()
                    }

        def step_once() -> None:
            rate.copy_(rates[cursor][0])
            pde_b = pool.pde[pde_index[cursor][0]]
            data_b = pool.data[data_index[cursor][0]]
            loss, _, _ = self._loss(
                k, pde_b, data_b, n_wmax=n_wmax_batch, data_sizes=data_b_sizes, create_graph=True
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            if ema_params is not None and ema_weights is not None and ema_w is not None:
                with torch.no_grad():
                    ema_w.copy_(ema_weights[cursor][0])
                    for ep, p in zip(ema_params, params):
                        ep.lerp_(p, ema_w)
            last_loss.copy_(loss.detach())
            cursor.add_(1)

        advance: Callable[[], None] = step_once
        graph: torch.cuda.CUDAGraph | None = None
        can_graph = on_cuda and use_cuda_graph and steps >= _GRAPH_MIN_STEPS
        log: list[dict[str, float]] = []

        for done in range(1, steps + 1):
            if can_graph and done == _GRAPH_WARMUP + 1:
                try:
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        step_once()
                    advance = graph.replay
                except Exception:
                    graph = None
                    advance = step_once
            advance()
            global_done = step_offset + done
            if done % _FINITE_CHECK_EVERY == 0 and not math.isfinite(last_loss.item()):
                raise FloatingPointError(f"non-finite loss in period {k} at step {global_done}")
            if (
                global_done == 1
                or global_done == full_steps
                or (log_every > 0 and global_done % log_every == 0)
            ):
                log.append({"step": global_done, **self._metrics(k, held_out)})

        optimizer.zero_grad(set_to_none=True)
        adam_state = [
            {
                k_s: (v_s.detach().clone() if isinstance(v_s, Tensor) else v_s)
                for k_s, v_s in optimizer.state[p].items()
            }
            for p in params
        ]
        graph = None
        return log, ema_params, adam_state

    def fit(
        self,
        first_period_steps: int = 2200,
        warm_period_steps: int = 1100,
        batch_size: int = 1536,
        lr: float = 3e-3,
        min_lr: float = 1e-4,
        w_term: float = 25.0,
        w_w0: float = 2.0,
        w_wmax: float = 1.0,
        w_a0: float = 10.0,
        w_zero: float = 20.0,
        n_gamma: int = 41,
        log_every: int = 400,
        seed: int = 2026,
        use_cuda_graph: bool = True,
        use_sobol: bool = True,
        use_rad: bool = True,
        rad_beta: float = 1.0,
        rad_c: float = 1.0,
        ema_decay: float | None = 0.995,
        lm_steps: int = 0,
        lm_n_pde: int = 1536,
        lm_n_term: int = 1024,
        lm_solver: str = "woodbury",
        lm_damping: float | str = "auto",
        lm_scaling: str = "marquardt",
        lm_solve_dtype: torch.dtype = torch.float64,
    ) -> dict[str, Any]:
        """Train all periods backward from ``k = M`` down to ``k = 1``.

        With ``lm_steps > 0`` every period ends with an ``fltorch`` Levenberg-Marquardt polish
        (after Adam + RAD + EMA) on a fresh QMC pool of ``lm_n_pde`` interior PDE rows and
        ``lm_n_term`` terminal rows (plus the boundary strata in their usual proportions).
        The polish is kept only if it lowers the held-out loss. ``lm_steps=0`` (the default)
        leaves training exactly as before.
        """
        if batch_size < 16:
            raise ValueError(f"batch_size must be >= 16, got {batch_size}")
        if lm_steps < 0:
            raise ValueError(f"lm_steps must be >= 0, got {lm_steps}")
        if lm_steps > 0:
            if lm_n_pde < 8 or lm_n_term < 8:
                raise ValueError(f"lm_n_pde and lm_n_term must be >= 8, got {lm_n_pde}, {lm_n_term}")
            if lm_solver not in ("woodbury", "cg", "exact", "auto"):
                raise ValueError(f"unknown lm_solver {lm_solver!r}")
            _require_fltorch()
        set_seed(seed)
        self._sobol_seed = int(seed)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        coef = {"interior": 1.0, "w0": float(w_w0), "wmax": float(w_wmax)}
        data_coef = {"terminal": float(w_term), "a0": float(w_a0), "zero": float(w_zero)}

        m = self.contract.n_periods
        pool_n = 16 * max(1, min(65536, max(batch_size, batch_size * 32)) // 16)
        val_n = 16 * max(16, min(4096, batch_size * 4) // 16)
        periods: dict[int, dict[str, Any]] = {}
        t_start_all = time.perf_counter()

        for k in range(m, 0, -1):
            t_period = time.perf_counter()
            net = self.period_nets[str(k)]
            fresh = k >= m - 1
            if fresh:
                net.reset_parameters()
            else:
                net.load_state_dict(self.period_nets[str(k + 1)].state_dict())
            net.requires_grad_(True)

            def make_pool(n_rows: int) -> _PINOPool:
                sizes, pde_t = self._pde_rows(k, n_rows, gen, coef, use_sobol=use_sobol)
                d_sizes, data_t = self._data_rows(
                    k, n_rows, gen, data_coef=data_coef, n_gamma=n_gamma, use_sobol=use_sobol
                )
                return _PINOPool(n=n_rows, pde_sizes=sizes, data_sizes=d_sizes, pde=pde_t, data=data_t)

            def make_pool_rad(n_rows: int) -> _PINOPool:
                sizes, pde_t = self._pde_rows_rad(
                    k,
                    n_rows,
                    gen,
                    coef,
                    rad_beta=rad_beta,
                    rad_c=rad_c,
                    use_sobol=use_sobol,
                )
                d_sizes, data_t = self._data_rows_rad(
                    k,
                    n_rows,
                    gen,
                    data_coef=data_coef,
                    n_gamma=n_gamma,
                    rad_beta=rad_beta,
                    rad_c=rad_c,
                    use_sobol=use_sobol,
                )
                return _PINOPool(n=n_rows, pde_sizes=sizes, data_sizes=d_sizes, pde=pde_t, data=data_t)

            held_out = make_pool(val_n)
            before = self._metrics(k, held_out)
            steps = int(first_period_steps if fresh else warm_period_steps)
            log: list[dict[str, float]] = []
            ema_params: list[Tensor] | None = None
            rad_refreshed = False

            if steps > 0:
                if use_rad and steps >= 40:
                    steps_p1 = steps // 2
                    steps_p2 = steps - steps_p1
                    pool1 = make_pool(pool_n)
                    log1, _, adam_state = self._run_adam(
                        k=k,
                        pool=pool1,
                        held_out=held_out,
                        steps=steps_p1,
                        batch_size=batch_size,
                        lr=lr,
                        min_lr=min_lr,
                        log_every=log_every,
                        gen=gen,
                        use_cuda_graph=use_cuda_graph,
                        step_offset=0,
                        total_steps=steps,
                        ema_decay=None,
                    )
                    del pool1
                    pool2 = make_pool_rad(pool_n)
                    log2, ema_params, _ = self._run_adam(
                        k=k,
                        pool=pool2,
                        held_out=held_out,
                        steps=steps_p2,
                        batch_size=batch_size,
                        lr=lr,
                        min_lr=min_lr,
                        log_every=log_every,
                        gen=gen,
                        use_cuda_graph=use_cuda_graph,
                        step_offset=steps_p1,
                        total_steps=steps,
                        ema_decay=ema_decay,
                        ema_start_step=0,
                        init_adam_state=adam_state,
                    )
                    del pool2
                    log = log1 + log2
                    rad_refreshed = True
                else:
                    pool = make_pool(pool_n)
                    ema_start = int(round(0.7 * steps))
                    log, ema_params, _ = self._run_adam(
                        k=k,
                        pool=pool,
                        held_out=held_out,
                        steps=steps,
                        batch_size=batch_size,
                        lr=lr,
                        min_lr=min_lr,
                        log_every=log_every,
                        gen=gen,
                        use_cuda_graph=use_cuda_graph,
                        step_offset=0,
                        total_steps=steps,
                        ema_decay=ema_decay,
                        ema_start_step=ema_start,
                    )
                    del pool

            raw_val = self._metrics(k, held_out)
            raw_val_loss = raw_val["loss"]
            ema_selected = False
            ema_val_loss = raw_val_loss
            after = raw_val

            if ema_params is not None:
                params = list(net.parameters())
                raw_backup = [p.detach().clone() for p in params]
                with torch.no_grad():
                    for p, ep in zip(params, ema_params):
                        p.copy_(ep)
                ema_val = self._metrics(k, held_out)
                ema_val_loss = ema_val["loss"]
                if math.isfinite(ema_val_loss) and ema_val_loss <= raw_val_loss:
                    ema_selected = True
                    after = ema_val
                else:
                    with torch.no_grad():
                        for p, rp in zip(params, raw_backup):
                            p.copy_(rp)

            if not math.isfinite(after["loss"]):
                raise FloatingPointError(f"training of period {k} diverged")

            lm_info: dict[str, Any] | None = None
            if lm_steps > 0:
                lm_info = self._run_fltorch_lm_polish(
                    k=k,
                    held_out=held_out,
                    data_coef=data_coef,
                    coef=coef,
                    n_gamma=n_gamma,
                    gen=gen,
                    lm_steps=lm_steps,
                    lm_n_pde=lm_n_pde,
                    lm_n_term=lm_n_term,
                    lm_solver=lm_solver,
                    lm_damping=lm_damping,
                    lm_scaling=lm_scaling,
                    lm_solve_dtype=lm_solve_dtype,
                    use_sobol=use_sobol,
                )
                after = lm_info.pop("metrics")
            net.requires_grad_(False)

            elapsed = time.perf_counter() - t_period
            periods[k] = {
                "steps": steps,
                "pde_rmse": after["pde_rmse"],
                "term_rmse": after["term_rmse"],
                "val_loss_initial": before["loss"],
                "val_loss_final": after["loss"],
                "rad_refreshed": bool(rad_refreshed),
                "ema_selected": bool(ema_selected),
                "raw_val_loss": float(raw_val_loss),
                "ema_val_loss": float(ema_val_loss),
                "elapsed_sec": elapsed,
                "log": log,
            }
            if lm_info is not None:
                periods[k].update(lm_info)
            if log_every > 0:
                tags = []
                if rad_refreshed:
                    tags.append("RAD")
                if ema_selected:
                    tags.append("EMA")
                if lm_info is not None:
                    lm_tag = (
                        f"LM{lm_info['lm_accepted_steps']}/{lm_info['lm_steps_run']}"
                        f"{'' if lm_info['lm_selected'] else '-rejected'}"
                    )
                    if lm_info["lm_jacobian_mode"] == "autograd":
                        lm_tag += "-autograd"
                    tags.append(lm_tag)
                tag_str = f" [{'+'.join(tags)}]" if tags else ""
                print(
                    f"[FiLM-PINO] period {k:2d}/{m}{tag_str}: {steps} steps, "
                    f"val loss {before['loss']:.2e} -> {after['loss']:.2e}, "
                    f"pde rmse {after['pde_rmse']:.2e}, term rmse {after['term_rmse']:.2e}, "
                    f"{elapsed:.1f}s",
                    flush=True,
                )

        self.history = {
            "periods": periods,
            "total_elapsed_sec": time.perf_counter() - t_start_all,
        }
        return self.history

    # --------------------------------------------------------------- inference

    def _ingest(
        self,
        t: Any | None,
        w: Any,
        a: Any,
        v: Any,
        r: Any,
        psi: Any,
    ) -> tuple[dict[str, Tensor], Tensor, Callable[[Tensor], Any]]:
        """Broadcast state and parameter inputs to flat tensors on ``self.device``."""
        v_in = self.hhw_params.v0 if v is None else v
        r_in = self.hhw_params.r0 if r is None else r

        state_raw: dict[str, Any] = {"w": w, "a": a, "v": v_in, "r": r_in}
        if t is not None:
            state_raw["t"] = t

        all_inputs = [*state_raw.values(), psi]
        tensors = [x for x in all_inputs if isinstance(x, Tensor)]
        ref = next((x for x in tensors if x.is_floating_point()), tensors[0] if tensors else None)
        out_dtype = ref.dtype if ref is not None and ref.is_floating_point() else torch.float64

        if isinstance(psi, Tensor):
            psi_t = psi.detach().to(device=self.device, dtype=out_dtype)
        else:
            psi_t = _np_to_tensor(psi, dtype=out_dtype, device=self.device)
        if psi_t.ndim == 0 or psi_t.shape[-1] != 5:
            raise ValueError(f"Expected psi shape (..., 5) or (5,), got {tuple(psi_t.shape)}")

        scalar_state = all(np.isscalar(x) for x in state_raw.values())
        scalar_out = scalar_state and psi_t.ndim == 1

        moved_state = [
            x.detach().to(device=self.device, dtype=out_dtype)
            if isinstance(x, Tensor)
            else _np_to_tensor(x, dtype=out_dtype, device=self.device)
            for x in state_raw.values()
        ]
        psi_lead = torch.empty(psi_t.shape[:-1], dtype=out_dtype, device=self.device)
        wide = torch.broadcast_tensors(*moved_state, psi_lead)
        shape = wide[0].shape
        psi_wide = psi_t.expand(*shape, 5).reshape(-1, 5)
        state_flat = {name: col.reshape(-1) for name, col in zip(state_raw.keys(), wide[:-1])}

        def restore(out: Tensor) -> Any:
            out_r = out.reshape(shape)
            if ref is not None:
                return out_r.to(device=ref.device)
            return out_r.item() if scalar_out else out_r.cpu().numpy()

        return state_flat, psi_wide, restore

    def _split_time(self, t: Tensor) -> tuple[Tensor, Tensor]:
        c = self.contract
        tol = 1e-6 * c.maturity
        if t.numel() and not bool(((t >= -tol) & (t <= c.maturity + tol)).all()):
            raise ValueError(f"t must lie in [0, {c.maturity}]")
        k = (torch.floor((t + tol) / c.dt).long() + 1).clamp(min=1, max=c.n_periods + 1)
        return k, (k * c.dt - t).clamp(0.0, c.dt)

    def _clamp_state(self, x: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        b = self.bounds
        return (
            x["tau"],
            x["w"].clamp(b.w_min, b.w_max),
            x["a"].clamp(b.a_min, b.a_max),
            x["v"].clamp(b.v_min, b.v_max),
            x["r"].clamp(b.r_min, b.r_max),
        )

    def _tail(self, period: int, tau: Tensor, w: Tensor, psi: Tensor) -> tuple[Tensor, Tensor]:
        alpha = psi[:, 0]
        kappa = psi[:, 2]
        s_k = asymptotic_slope_batch_torch(
            period, self.contract.n_periods, self.contract.dt, alpha, kappa
        )
        slope = s_k * torch.exp(-alpha * tau)
        excess = (w - self.bounds.w_max).clamp(min=0.0)
        return slope, excess

    @torch.no_grad()
    def _value_period(
        self,
        period: int,
        x: dict[str, Tensor],
        psi: Tensor,
        chunk_size: int = 131072,
        film_fixed: FiLMParams | None = None,
    ) -> Tensor:
        net = self.period_nets[str(period)]
        tau_c, w_c, a_c, v_c, r_c = self._clamp_state(x)
        n = w_c.shape[0]
        vals = []
        for s0 in range(0, n, chunk_size):
            s1 = min(s0 + chunk_size, n)
            v_chunk = net(
                tau_c[s0:s1],
                w_c[s0:s1],
                a_c[s0:s1],
                v_c[s0:s1],
                r_c[s0:s1],
                psi[s0:s1],
                film_params=film_fixed,
            )[:, 0]
            vals.append(v_chunk.to(x["w"].dtype))
        value = torch.cat(vals, dim=0) if vals else torch.empty_like(x["w"])
        slope, excess = self._tail(period, x["tau"], x["w"], psi)
        return value + slope * excess

    def eval_value(self, t: Any, w: Any, a: Any, v: Any, r: Any, psi: Any) -> Any:
        """Evaluate normalized value ``V(t, w, a, v, r; psi)``.

        At ``t = T`` returns ``terminal_payoff``. At an anniversary ``t_k < T`` returns
        the post-withdrawal value ``V(t_k^+)``. Values for ``w > w_max`` are extended
        linearly with per-sample asymptotic slope ``s_k(alpha, kappa) * exp(-alpha * tau)``.
        """
        x, psi_f, restore = self._ingest(t=t, w=w, a=a, v=v, r=r, psi=psi)
        k, x["tau"] = self._split_time(x.pop("t"))
        dt = self.contract.dt
        out = terminal_payoff(x["w"], x["a"], psi_f[:, 1] * dt, psi_f[:, 2])
        for period in torch.unique(k).tolist():
            if period <= self.contract.n_periods:
                rows = (k == period).nonzero()[:, 0]
                part = {name: col[rows] for name, col in x.items()}
                out[rows] = self._value_period(period, part, psi_f[rows])
        return restore(out)

    def eval_value_and_greeks(
        self,
        t: Any,
        w: Any,
        a: Any,
        v: Any,
        r: Any,
        psi: Any,
        chunk_size: int = 16384,
    ) -> dict[str, Any]:
        """Evaluate value and exact autograd Greeks ``{"V", "delta", "gamma", "vega_v", "rho"}``."""
        x, psi_f, restore = self._ingest(t=t, w=w, a=a, v=v, r=r, psi=psi)
        k, x["tau"] = self._split_time(x.pop("t"))
        dt = self.contract.dt
        names = ("V", "delta", "gamma", "vega_v", "rho")
        out = {name: torch.zeros_like(x["w"]) for name in names}

        for period in torch.unique(k).tolist():
            for rows in (k == period).nonzero()[:, 0].split(chunk_size):
                part = {name: col[rows] for name, col in x.items()}
                psi_part = psi_f[rows]
                if period > self.contract.n_periods:
                    payoff = terminal_payoff(
                        part["w"], part["a"], psi_part[:, 1] * dt, psi_part[:, 2]
                    )
                    out["V"][rows] = payoff
                    out["delta"][rows] = (part["w"] >= payoff).to(payoff.dtype)
                    continue

                net = self.period_nets[str(period)]
                tau_c, w_c, a_c, v_c, r_c = (
                    c.to(net.dtype) for c in self._clamp_state(part)
                )
                psi_net = psi_part.to(net.dtype)
                with torch.no_grad():
                    film_chunk = net.compute_film_params(psi_net)
                greeks = compute_greeks(
                    lambda t_, w_, a_, v_, r_: net(
                        t_, w_, a_, v_, r_, psi_net, film_params=film_chunk
                    ),
                    dim=4,
                    tau=tau_c,
                    w=w_c,
                    a=a_c,
                    v=v_c,
                    r=r_c,
                    create_graph=False,
                )
                slope, excess = self._tail(period, part["tau"], part["w"], psi_part)
                beyond = excess > 0.0
                for name in names:
                    col = greeks[name][:, 0].to(slope.dtype)
                    if name == "V":
                        col = col + slope * excess
                    elif name == "delta":
                        col = torch.where(beyond, slope, col)
                    elif name == "gamma":
                        col = col.masked_fill(beyond, 0.0)
                    out[name][rows] = col

        return {name: restore(out[name]) for name in names}

    def policy_fn_for_params(self, psi: Any) -> Callable[..., tuple[Any, Any]]:
        """Return ``policy_fn(k, w, a, v=None, r=None, mu=None, n_gamma=41)`` for fixed ``psi``.

        Compatible directly with :func:`pinnsurance.solvers.lsm.evaluate_policy_oos`.
        """
        psi_arr = np.asarray(psi.detach().cpu().numpy() if isinstance(psi, Tensor) else psi, dtype=np.float64)
        if psi_arr.shape != (5,):
            raise ValueError(f"Expected 1D psi of length 5, got shape {psi_arr.shape}")
        psi_const = torch.as_tensor(psi_arr, dtype=torch.float32, device=self.device)

        def policy_fn(
            k: int,
            w: Any,
            a: Any,
            v: Any = None,
            r: Any = None,
            mu: Any = None,
            n_gamma: int = 41,
        ) -> tuple[Any, Any]:
            del mu  # 4D Heston+HW + deterministic Gompertz does not use stochastic mu
            k_int, m = int(k), self.contract.n_periods
            if not 1 <= k_int <= m:
                raise ValueError(f"k must be in 1..{m}, got {k}")

            v_in = self.hhw_params.v0 if v is None else v
            r_in = self.hhw_params.r0 if r is None else r
            raw_inputs = {"w": w, "a": a, "v": v_in, "r": r_in}
            tensors = [x for x in raw_inputs.values() if isinstance(x, Tensor)]
            ref = next((x for x in tensors if x.is_floating_point()), tensors[0] if tensors else None)
            out_dtype = ref.dtype if ref is not None and ref.is_floating_point() else torch.float64
            scalar = all(np.isscalar(x) for x in raw_inputs.values())

            moved = [
                x.detach().to(device=self.device, dtype=out_dtype)
                if isinstance(x, Tensor)
                else _np_to_tensor(x, dtype=out_dtype, device=self.device)
                for x in raw_inputs.values()
            ]
            w_b, a_b, v_b, r_b = torch.broadcast_tensors(*moved)
            shape = w_b.shape
            w_f = w_b.reshape(-1).clamp(min=0.0)
            a_f = a_b.reshape(-1).clamp(min=0.0)
            v_f = v_b.reshape(-1)
            r_f = r_b.reshape(-1)

            def restore(out: Tensor) -> Any:
                out_r = out.reshape(shape)
                if ref is not None:
                    return out_r.to(device=ref.device)
                return out_r.item() if scalar else out_r.cpu().numpy()

            if k_int == m:
                zeros = torch.zeros_like(w_f)
                return restore(zeros), restore(zeros.bool())

            next_net = self.period_nets[str(k_int + 1)]
            with torch.no_grad():
                film_fixed = next_net.compute_film_params(psi_const.unsqueeze(0))

            dt = self.contract.dt

            def continuation(
                w_p: Tensor, a_p: Tensor, v_p: Tensor, r_p: Tensor, psi_p: Tensor
            ) -> Tensor:
                tau_p = torch.full_like(w_p, dt)
                return self._value_period(
                    k_int + 1,
                    {"tau": tau_p, "w": w_p, "a": a_p, "v": v_p, "r": r_p},
                    psi_p,
                    chunk_size=262144,
                    film_fixed=film_fixed,
                )

            _, gamma, regime = apply_impulse_operator_pino(
                continuation,
                w_f,
                a_f,
                v_f,
                r_f,
                psi_const.to(dtype=out_dtype),
                dt=dt,
                n_gamma=n_gamma,
                chunk_size=131072,
            )
            return restore(gamma), restore(regime == REGIME_SURRENDER)

        return policy_fn

    def price_portfolio_scenarios(
        self,
        policies: dict[str, Any],
        scenarios: dict[str, Any],
        batch_size: int = 100_000,
        compute_greeks: bool = False,
        use_amp: bool = False,
        period_k: int = 1,
    ) -> dict[str, np.ndarray]:
        """Evaluate ``N_s`` stress scenarios across ``N_p`` heterogeneous VA policies at start of ``period_k``.

        At ``period_k = 1`` this evaluates at ``t = 0`` (matching :mod:`pinnsurance.benchmarks.solvency2`
        verbatim). In general ``period_k in 1..M`` evaluates post-withdrawal value ``V(t_{k-1}^+)``
        at ``tau = dt`` using ``period_nets[str(period_k)]``. Evaluates in bounded tiles of at most
        ``batch_size`` valuations so peak VRAM stays low even for 10,000 policies x 1,000 scenarios.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        k_int = int(period_k)
        if not (1 <= k_int <= self.contract.n_periods):
            raise ValueError(f"period_k must be in 1..{self.contract.n_periods}, got {period_k}")

        dev = self.device
        net = self.period_nets[str(k_int)]
        net_dtype = net.dtype
        dt = self.contract.dt
        b = self.bounds

        w0_p = _np_to_tensor(policies["w0"], dtype=net_dtype, device=dev).reshape(-1)
        a0_p = _np_to_tensor(policies["a0"], dtype=net_dtype, device=dev).reshape(-1)
        psi_p = _np_to_tensor(policies["psi"], dtype=net_dtype, device=dev)
        if psi_p.ndim != 2 or psi_p.shape[1] != 5:
            raise ValueError(f"Expected policies['psi'] shape (N_p, 5), got {tuple(psi_p.shape)}")

        s_mult_s = _np_to_tensor(scenarios["s_mult"], dtype=net_dtype, device=dev).reshape(-1)
        v_s = _np_to_tensor(scenarios["v"], dtype=net_dtype, device=dev).reshape(-1)
        r_s = _np_to_tensor(scenarios["r"], dtype=net_dtype, device=dev).reshape(-1)

        n_p = int(w0_p.shape[0])
        n_s = int(s_mult_s.shape[0])
        if a0_p.shape[0] != n_p or psi_p.shape[0] != n_p:
            raise ValueError("Mismatched policy lengths in policies dict")
        if v_s.shape[0] != n_s or r_s.shape[0] != n_s:
            raise ValueError("Mismatched scenario lengths in scenarios dict")

        # Precompute per-policy asymptotic slope * exp(-alpha * dt) and FiLM parameters ONCE.
        with torch.no_grad():
            alpha_p = psi_p[:, 0]
            g_p = psi_p[:, 1]
            kappa_p = psi_p[:, 2]
            sk_p = asymptotic_slope_batch_torch(k_int, self.contract.n_periods, dt, alpha_p, kappa_p)
            slope_p = (sk_p * torch.exp(-alpha_p * dt)).to(torch.float32)

            if n_p <= 65536:
                film_all: list[tuple[Tensor, Tensor]] | None = net.compute_film_params(psi_p)
            else:
                film_all = None

        prices = np.empty((n_s, n_p), dtype=np.float64)
        out: dict[str, np.ndarray] = {"prices": prices}
        if compute_greeks:
            delta_out = np.empty((n_s, n_p), dtype=np.float64)
            gamma_out = np.empty((n_s, n_p), dtype=np.float64)
            vega_out = np.empty((n_s, n_p), dtype=np.float64)
            rho_out = np.empty((n_s, n_p), dtype=np.float64)
            out.update({"delta": delta_out, "gamma": gamma_out, "vega_v": vega_out, "rho": rho_out})

        if batch_size >= n_p:
            p_step = n_p
            s_step = max(1, int(batch_size) // max(n_p, 1))
        else:
            s_step = 1
            p_step = int(batch_size)

        on_cuda = dev.type == "cuda"
        amp_enabled = bool(use_amp) and on_cuda and (not compute_greeks)
        amp_dtype = (
            torch.bfloat16
            if (amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        a0_clamped_all = a0_p.clamp(b.a_min, b.a_max)
        v_clamped_all = v_s.clamp(b.v_min, b.v_max)
        r_clamped_all = r_s.clamp(b.r_min, b.r_max)

        def _put_term_2d(
            w_t: Tensor,
            a_t: Tensor,
            v_t: Tensor,
            r_t: Tensor,
            alpha_slice: Tensor,
            g_slice: Tensor,
            kappa_slice: Tensor,
        ) -> Tensor:
            g_step_d = g_slice[None, :].double() * dt
            kappa_d = kappa_slice[None, :].double()
            a_d = a_t.double()
            strike_d = a_d - kappa_d * torch.clamp(a_d - g_step_d, min=0.0)
            sigma_d = torch.sqrt(torch.clamp(v_t.double(), min=1e-4))
            tau_d = torch.full_like(w_t, dt, dtype=torch.float64)
            return bs_put_baseline(
                tau_d, w_t.double(), strike_d, r_t.double(), alpha_slice[None, :].double(), sigma_d
            ).to(torch.float32)

        for s0 in range(0, n_s, s_step):
            s1 = min(s0 + s_step, n_s)
            ns = s1 - s0
            sm_tile = s_mult_s[s0:s1]
            v_tile_1d = v_clamped_all[s0:s1]
            r_tile_1d = r_clamped_all[s0:s1]

            for p0 in range(0, n_p, p_step):
                p1 = min(p0 + p_step, n_p)
                np_ = p1 - p0
                w0_tile = w0_p[p0:p1]
                a_tile_1d = a0_clamped_all[p0:p1]
                sl_tile = slope_p[p0:p1]

                if film_all is not None:
                    film_tile = [(gm[p0:p1].unsqueeze(0), bt[p0:p1].unsqueeze(0)) for gm, bt in film_all]
                else:
                    with torch.no_grad():
                        ft = net.compute_film_params(psi_p[p0:p1])
                    film_tile = [(gm.unsqueeze(0), bt.unsqueeze(0)) for gm, bt in ft]

                w_raw = sm_tile[:, None] * w0_tile[None, :]
                w_clamped = w_raw.clamp(b.w_min, b.w_max)
                excess = (w_raw - b.w_max).clamp(min=0.0)

                if not compute_greeks:
                    with torch.no_grad():
                        tau_grid = torch.full((ns, np_), dt, dtype=net_dtype, device=dev)
                        a_grid = a_tile_1d.unsqueeze(0).expand(ns, np_)
                        v_grid = v_tile_1d.unsqueeze(1).expand(ns, np_)
                        r_grid = r_tile_1d.unsqueeze(1).expand(ns, np_)
                        x_state = torch.stack([tau_grid, w_clamped, a_grid, v_grid, r_grid], dim=-1)

                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                            res = net.trunk(x_state, film_params=film_tile)[..., 0]
                        res_f32 = res.to(torch.float32)
                        if net.use_put_baseline:
                            res_f32 = dt * res_f32

                        base = sl_tile[None, :] * w_clamped.to(torch.float32)
                        if net.use_put_baseline:
                            base = base + _put_term_2d(
                                w_clamped,
                                a_grid,
                                v_grid,
                                r_grid,
                                alpha_p[p0:p1],
                                g_p[p0:p1],
                                kappa_p[p0:p1],
                            )
                        val = base + res_f32 + sl_tile[None, :] * excess.to(torch.float32)
                        prices[s0:s1, p0:p1] = val.cpu().numpy()
                else:
                    with torch.enable_grad():
                        w_leaf = w_clamped.detach().clone().requires_grad_(True)
                        v_leaf = v_tile_1d.unsqueeze(1).expand(ns, np_).detach().clone().requires_grad_(True)
                        r_leaf = r_tile_1d.unsqueeze(1).expand(ns, np_).detach().clone().requires_grad_(True)
                        tau_grid = torch.full((ns, np_), dt, dtype=net_dtype, device=dev)
                        a_grid = a_tile_1d.unsqueeze(0).expand(ns, np_)
                        x_state = torch.stack([tau_grid, w_leaf, a_grid, v_leaf, r_leaf], dim=-1)

                        res = net.trunk(x_state, film_params=film_tile)[..., 0]
                        if net.use_put_baseline:
                            res = dt * res
                        base = sl_tile[None, :].to(net_dtype) * w_leaf
                        if net.use_put_baseline:
                            base = base + _put_term_2d(
                                w_leaf,
                                a_grid,
                                v_leaf,
                                r_leaf,
                                alpha_p[p0:p1],
                                g_p[p0:p1],
                                kappa_p[p0:p1],
                            ).to(net_dtype)
                        val_in = base + res

                        ones = torch.ones_like(val_in)
                        v_w, v_v, v_r = torch.autograd.grad(
                            val_in,
                            (w_leaf, v_leaf, r_leaf),
                            grad_outputs=ones,
                            create_graph=True,
                            retain_graph=True,
                        )
                        (v_ww,) = torch.autograd.grad(
                            v_w,
                            (w_leaf,),
                            grad_outputs=ones,
                            create_graph=False,
                            retain_graph=False,
                        )

                    beyond = excess > 0.0
                    sl_grid = sl_tile[None, :].expand(ns, np_)
                    val_full = val_in.detach().to(torch.float32) + sl_grid * excess.to(torch.float32)
                    delta_t = torch.where(beyond, sl_grid, v_w.detach().to(torch.float32))
                    gamma_t = v_ww.detach().to(torch.float32).masked_fill(beyond, 0.0)
                    vega_t = v_v.detach().to(torch.float32)
                    rho_t = v_r.detach().to(torch.float32)

                    prices[s0:s1, p0:p1] = val_full.cpu().numpy()
                    delta_out[s0:s1, p0:p1] = delta_t.cpu().numpy()
                    gamma_out[s0:s1, p0:p1] = gamma_t.cpu().numpy()
                    vega_out[s0:s1, p0:p1] = vega_t.cpu().numpy()
                    rho_out[s0:s1, p0:p1] = rho_t.cpu().numpy()

        return out

    @torch.no_grad()
    def solve_fair_fee(
        self,
        w0: Any,
        a0: Any,
        v0: Any,
        r0: Any,
        g: Any,
        kappa: Any,
        x0: Any,
        rho_sv: Any,
        target_price: Any = 1.0,
        n_iter: int = 25,
    ) -> Any:
        """Batched bisection for fair fee ``alpha*`` in ``param_ranges.alpha`` such that ``V(0; alpha*) = target_price``.

        Clamps cleanly to ``alpha_min`` or ``alpha_max`` when ``target_price`` lies
        outside ``[V(alpha_max), V(alpha_min)]``. Returns a Python ``float`` for scalar
        inputs, a NumPy array for array inputs, or a PyTorch tensor for tensor inputs.
        """
        raw = (w0, a0, v0, r0, g, kappa, x0, rho_sv, target_price)
        tensors = [x for x in raw if isinstance(x, Tensor)]
        ref = next((x for x in tensors if x.is_floating_point()), tensors[0] if tensors else None)
        out_dtype = ref.dtype if ref is not None and ref.is_floating_point() else torch.float64
        scalar = all(np.isscalar(x) for x in raw)

        moved = [
            x.detach().to(device=self.device, dtype=out_dtype)
            if isinstance(x, Tensor)
            else _np_to_tensor(x, dtype=out_dtype, device=self.device)
            for x in raw
        ]
        wide = torch.broadcast_tensors(*moved)
        shape = wide[0].shape
        w_f, a_f, v_f, r_f, g_f, kap_f, x0_f, rho_f, target_f = (col.reshape(-1) for col in wide)
        n = w_f.shape[0]
        tau_f = torch.full((n,), self.contract.dt, dtype=out_dtype, device=self.device)
        state = {"tau": tau_f, "w": w_f, "a": a_f, "v": v_f, "r": r_f}

        def eval_at_alpha(alpha_vec: Tensor) -> Tensor:
            psi_vec = torch.stack([alpha_vec, g_f, kap_f, x0_f, rho_f], dim=1)
            return self._value_period(1, state, psi_vec)

        alpha_min, alpha_max = float(self.param_ranges.alpha[0]), float(self.param_ranges.alpha[1])
        lo = torch.full((n,), alpha_min, dtype=out_dtype, device=self.device)
        hi = torch.full((n,), alpha_max, dtype=out_dtype, device=self.device)
        v_lo = eval_at_alpha(lo)
        v_hi = eval_at_alpha(hi)

        for _ in range(int(n_iter)):
            mid = 0.5 * (lo + hi)
            v_mid = eval_at_alpha(mid)
            # Value decreases as fee alpha increases
            too_high_val = v_mid > target_f
            lo = torch.where(too_high_val, mid, lo)
            hi = torch.where(too_high_val, hi, mid)

        alpha_star = 0.5 * (lo + hi)
        alpha_star = torch.where(target_f >= v_lo, torch.full_like(alpha_star, alpha_min), alpha_star)
        alpha_star = torch.where(target_f <= v_hi, torch.full_like(alpha_star, alpha_max), alpha_star)

        out = alpha_star.reshape(shape)
        if ref is not None:
            return out.to(device=ref.device)
        return out.item() if scalar else out.cpu().numpy()

    # -------------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        """Write a self-contained checkpoint loadable with ``weights_only=True``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ranges_dict = {k: list(v) for k, v in self.param_ranges.to_dict().items()}
        checkpoint = {
            "contract": self.contract.to_dict(),
            "hhw_params": self.hhw_params.to_dict(),
            "bounds": self.bounds.to_dict(),
            "param_ranges": ranges_dict,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "branch_hidden": self.branch_hidden,
            "use_put_baseline": {k: net.use_put_baseline for k, net in self.period_nets.items()},
            "state_dict": self.period_nets.state_dict(),
            "history": self.history,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str | None = None) -> GMWBPINO:
        """Rebuild a :class:`GMWBPINO` model saved by :meth:`save`."""
        dev = get_device() if device is None else torch.device(device)
        ckpt = torch.load(path, map_location=dev, weights_only=True)
        ranges_raw = {k: (float(v[0]), float(v[1])) for k, v in ckpt["param_ranges"].items()}
        model = cls(
            contract=GMWBContract(**ckpt["contract"]),
            hhw_params=HestonHWParams(**ckpt["hhw_params"]),
            bounds=DomainBounds(**ckpt["bounds"]),
            param_ranges=PINOParamRanges(**ranges_raw),
            hidden_dim=int(ckpt["hidden_dim"]),
            num_layers=int(ckpt["num_layers"]),
            branch_hidden=int(ckpt["branch_hidden"]),
            device=dev,
        )
        for k, flag in ckpt.get("use_put_baseline", {}).items():
            model.period_nets[k].use_put_baseline = bool(flag)
        model.period_nets.load_state_dict(ckpt["state_dict"])
        model.period_nets.requires_grad_(False)
        model.history = ckpt.get("history", {})
        return model


__all__ = [
    "REGIME_EXCESS",
    "REGIME_GUARANTEED",
    "REGIME_HOLD",
    "REGIME_SURRENDER",
    "GMWBPINO",
    "PeriodPINONet",
    "apply_impulse_operator_pino",
]

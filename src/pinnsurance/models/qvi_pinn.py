"""Backward-in-time QVI-PINN for the discrete-withdrawal GMWB.

Contract period ``k = 1, ..., M`` covers ``t in [t_{k-1}, t_k]`` and gets its own
network in the local clock ``tau = t_k - t``. With ``z = ()``, ``(v, r)`` or
``(v, r, mu)`` for ``dim = 2, 4, 5`` the value functions are (in units of ``A_0``)

    k = M:  V = s_M e^{-alpha tau} w + Put(tau, w; K(a)) + tau * R_M(tau, w, a, z)
    k < M:  V = s_k e^{-alpha tau} w + R_k(tau, w, a, z)

where ``K(a) = a - kappa max(a - G, 0)`` and ``s_k`` are the asymptotic slopes. The put
control variate carries the payoff kink, whose ``tau^{-1/2}`` Gamma singularity is not
square integrable, and makes the terminal condition of period ``M`` exact. For 2D
Black-Scholes without mortality it is the whole solution, i.e. ``R_M = 0``.

Training runs from ``k = M`` down to ``1``; the data of period ``k < M`` at ``tau = 0``
are the impulse operator applied to the already trained period ``k + 1`` at ``tau = dt``.

Implementation note: the pricing PDE is affine in ``V``. The residual of the analytical
baseline is therefore computed once per collocation pool and stored as a source term,
so a training step differentiates only the network correction.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from pinnsurance.models.networks import ModifiedMLP
from pinnsurance.models.pde_ops import (
    bs_2d_pde_residual,
    bs_put_baseline,
    compute_greeks,
    heston_hw_4d_pde_residual,
    heston_hw_mort_5d_pde_residual,
)
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    asymptotic_slopes,
    build_candidate_withdrawals,
    get_device,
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

_FACTORS = {2: (), 4: ("v", "r"), 5: ("v", "r", "mu")}
_GAMMA_TOL = 1e-3  # withdrawals closer than this to 0 or G count as 0 or G (as in fd_2d)
_TIE_TOL = 1e-6  # surrender must beat the best withdrawal by more than float32 noise
_EXACT_RMSE = 1e-5  # a period whose untrained ansatz is this accurate is not trained
_TAU_MIN = 0.003  # smallest interior collocation time, in units of dt
_TAU_WEIGHT = 0.03  # interior residuals are weighted by tau / (tau + _TAU_WEIGHT * dt)
_FINITE_CHECK_EVERY = 50  # reading the loss stalls the CUDA queue, so do it rarely
_GRAPH_WARMUP = 3  # eager steps before CUDA graph capture (they initialize Adam's state)
_GRAPH_MIN_STEPS = 20  # shorter runs do not repay the capture


class PeriodNet(nn.Module):
    """Value function of one contract period: analytical baseline plus network correction.

    Can be passed as ``value_fn`` to :mod:`pinnsurance.models.pde_ops`. Inputs may be
    ``(B,)`` or ``(B, 1)`` and of any floating dtype; the output is ``(B, 1)`` in the
    dtype of the network parameters.

    Args:
        dim: state dimension (2, 4 or 5).
        slope: asymptotic slope ``s_k`` of the period.
        alpha: continuous fee rate.
        low, high: training box of ``(tau, w, a, *z)``.
        use_put_baseline: use the period-``M`` ansatz (put control variate, correction
            multiplied by ``tau``). The correction then starts at exactly zero.
        bs_r, bs_sigma: rate and volatility of the 2D put; in 4D/5D the local ``r`` and
            ``sqrt(v)`` are used instead.
        g_step, kappa: guaranteed withdrawal and penalty that define the strike.
    """

    def __init__(
        self,
        dim: int,
        slope: float,
        alpha: float,
        low: Sequence[float],
        high: Sequence[float],
        hidden_dim: int = 128,
        num_layers: int = 4,
        use_put_baseline: bool = False,
        bs_r: float = 0.0,
        bs_sigma: float = 0.0,
        g_step: float = 0.10,
        kappa: float = 0.10,
    ) -> None:
        super().__init__()
        if dim not in _FACTORS:
            raise ValueError(f"dim must be 2, 4 or 5, got {dim}")
        self.dim = dim
        self.slope = float(slope)
        self.alpha = float(alpha)
        self.use_put_baseline = bool(use_put_baseline)
        self.bs_r = float(bs_r)
        self.bs_sigma = float(bs_sigma)
        self.g_step = float(g_step)
        self.kappa = float(kappa)
        self.mlp = ModifiedMLP(
            dim + 1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            low=low,
            high=high,
            head_gain=0.0 if use_put_baseline else 0.1,
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.mlp.head.weight.dtype

    def _columns(self, coords: Sequence[Tensor]) -> list[Tensor]:
        if len(coords) != self.dim + 1 or any(x is None for x in coords):
            raise ValueError(f"a {self.dim}D period network takes {self.dim + 1} coordinates")
        return [x.reshape(-1, 1).to(self.dtype) for x in coords]

    def baseline(self, *coords: Tensor) -> Tensor:
        """Parameter-free part of the ansatz."""
        tau, w, a, *z = self._columns(coords)
        linear = self.slope * torch.exp(-self.alpha * tau) * w
        if not self.use_put_baseline:
            return linear
        # Double precision: the autograd Gamma of the put is a difference of large terms.
        tau, w, a = tau.double(), w.double(), a.double()
        strike = a - self.kappa * (a - self.g_step).clamp(min=0.0)
        if self.dim == 2:
            rate, sigma = self.bs_r, self.bs_sigma
        else:
            rate, sigma = z[1].double(), z[0].double().clamp(min=1e-4).sqrt()
        return linear + bs_put_baseline(tau, w, strike, rate, self.alpha, sigma).to(self.dtype)

    def correction(self, *coords: Tensor) -> Tensor:
        """Trainable part of the ansatz."""
        cols = self._columns(coords)
        out = self.mlp(torch.cat(cols, dim=1))
        return cols[0] * out if self.use_put_baseline else out

    def forward(
        self,
        tau: Tensor,
        w: Tensor,
        a: Tensor,
        v: Tensor | None = None,
        r: Tensor | None = None,
        mu: Tensor | None = None,
    ) -> Tensor:
        coords = (tau, w, a, v, r, mu)[: self.dim + 1]
        return self.baseline(*coords) + self.correction(*coords)


@torch.no_grad()
def apply_impulse_operator(
    eval_next_fn: Callable[..., Tensor],
    w: Tensor,
    a: Tensor,
    contract: GMWBContract,
    v: Tensor | None = None,
    r: Tensor | None = None,
    mu: Tensor | None = None,
    n_gamma: int = 41,
    chunk_size: int = 32768,
) -> tuple[Tensor, Tensor, Tensor]:
    """Optimal withdrawal or surrender at an anniversary ``t_k < T``.

    ``V(t_k^-) = max( S(w, a), max_{gamma in [0, a]} f(gamma) + V(t_k^+, (w - gamma)^+, a - gamma) )``

    Args:
        eval_next_fn: ``eval_next_fn(w_post, a_post, *z)`` returns ``V(t_k^+)``. It gets
            flat ``(N,)`` tensors with ``N <= chunk_size``; ``z`` holds those of
            ``v, r, mu`` that were given, in this order.
        w, a, v, r, mu: pre-withdrawal state, broadcast against each other.
        n_gamma: number of candidate withdrawals (all payoff kinks are included).

    Returns:
        ``(V_minus, gamma_star, regime_code)`` in the broadcast shape. ``regime_code`` is
        int64 with 0 = hold, 1 = guaranteed (``gamma <= G``), 2 = excess, 3 = surrender.
        ``gamma_star`` is 0 where surrender is optimal, as in ``FD2DSolver``.
    """
    state = torch.broadcast_tensors(w, a, *(x for x in (v, r, mu) if x is not None))
    shape = state[0].shape
    w, a, *z = (x.reshape(-1) for x in state)
    g_step, kappa = contract.g_step, contract.surrender_penalty

    gammas = build_candidate_withdrawals(w, a, g_step, n_grid=n_gamma)
    w_post = (w[:, None] - gammas).clamp(min=0.0).reshape(-1)
    a_post = (a[:, None] - gammas).clamp(min=0.0).reshape(-1)
    z_post = [x.repeat_interleave(n_gamma) for x in z]
    chunks = zip(*(x.split(chunk_size) for x in (w_post, a_post, *z_post)))
    v_post = torch.cat([eval_next_fn(*chunk).reshape(-1).to(w.dtype) for chunk in chunks])
    # Exact boundary invariant: an exhausted contract (w = a = 0) has zero continuation value.
    exhausted = (w_post <= 1e-7) & (a_post <= 1e-7)
    v_post = torch.where(exhausted, torch.zeros_like(v_post), v_post)

    total = withdrawal_cashflow(gammas, g_step, kappa) + v_post.view_as(gammas)
    best, index = total.max(dim=1)
    gamma = gammas.gather(1, index[:, None])[:, 0]
    surrender_value = surrender_payoff(w, a, g_step, kappa)
    surrender = (surrender_value > best + _TIE_TOL) & (w > 1e-6)

    regime = (gamma > _GAMMA_TOL).long() + (gamma > g_step + _GAMMA_TOL).long()
    regime = regime.masked_fill(surrender, REGIME_SURRENDER)
    gamma = gamma.masked_fill(surrender, 0.0)
    value = torch.maximum(best, surrender_value)
    return value.reshape(shape), gamma.reshape(shape), regime.reshape(shape)


@dataclass
class _Pool:
    """Pre-sampled training rows on the device.

    ``pde`` rows are ``(tau, w, a, *z, weight, source)`` and ``data`` rows are
    ``(tau, w, a, *z, weight, target)``. ``source`` is the baseline's contribution to the
    penalized quantity, ``target`` is the value left for the correction to fit. Rows come
    in consecutive strata of ``n * share`` rows; batches keep the same proportions.
    """

    n: int
    pde: Tensor
    data: Tensor


# Strata as (name, rows per interior row). Order matters: `wmax` must be last in _PDE.
_PDE_STRATA = (("interior", 1.0), ("w0", 0.125), ("wmax", 0.125))
_DATA_STRATA = (("terminal", 1.0), ("a0", 0.125), ("zero", 0.125))


def _strata_sizes(strata: Sequence[tuple[str, float]], n: int) -> list[int]:
    return [int(n * share) for _, share in strata]


class BackwardQVIPINN:
    """Backward sequence of period PINNs with a common pricing, Greeks and policy API.

    Args:
        dim: 2 (Black-Scholes), 4 (Heston + Hull-White) or 5 (+ stochastic mortality).
        contract: contract terms.
        market_params: :class:`BlackScholesParams` for ``dim=2``, else
            :class:`HestonHWParams`.
        mortality_params: :class:`MortalityParams`, used by ``dim=5`` only.
        bounds: truncated state domain.
        hidden_dim, num_layers: size of every period network.
        device: defaults to CUDA when available.
    """

    def __init__(
        self,
        dim: int,
        contract: GMWBContract | None = None,
        market_params: BlackScholesParams | HestonHWParams | None = None,
        mortality_params: MortalityParams | None = None,
        bounds: DomainBounds | None = None,
        hidden_dim: int = 128,
        num_layers: int = 4,
        device: torch.device | str | None = None,
    ) -> None:
        if dim not in _FACTORS:
            raise ValueError(f"dim must be 2, 4 or 5, got {dim}")
        market_type = BlackScholesParams if dim == 2 else HestonHWParams
        if market_params is None:
            market_params = market_type()
        elif not isinstance(market_params, market_type):
            raise TypeError(f"dim={dim} needs {market_type.__name__}")
        if dim == 5 and mortality_params is None:
            mortality_params = MortalityParams()

        self.dim = dim
        self.factors: tuple[str, ...] = _FACTORS[dim]
        self.contract = GMWBContract() if contract is None else contract
        self.market_params = market_params
        self.mortality_params = mortality_params if dim == 5 else None
        self.bounds = DomainBounds() if bounds is None else bounds
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.device = get_device() if device is None else torch.device(device)
        self.slopes = asymptotic_slopes(self.contract)
        self.history: dict[str, Any] = {}

        c = self.contract
        box = [(0.0, c.dt)] + [self._range(name) for name in ("w", "a", *self.factors)]
        low, high = zip(*box)
        self.period_nets = nn.ModuleDict()
        for k in range(1, c.n_periods + 1):
            self.period_nets[str(k)] = PeriodNet(
                dim,
                slope=self.slopes[k],
                alpha=c.fee_rate,
                low=low,
                high=high,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                use_put_baseline=k == c.n_periods,
                bs_r=market_params.r if dim == 2 else 0.0,
                bs_sigma=market_params.sigma if dim == 2 else 0.0,
                g_step=c.g_step,
                kappa=c.surrender_penalty,
            )
        self.period_nets.to(self.device)

    def _range(self, name: str) -> tuple[float, float]:
        return getattr(self.bounds, f"{name}_min"), getattr(self.bounds, f"{name}_max")

    @property
    def has_mortality(self) -> bool:
        if self.dim == 2:
            return self.market_params.mortality_rate > 0.0
        return self.dim == 5 or self.market_params.mortality_age_x0 is not None

    # ------------------------------------------------------------ training data

    def _sample_states(self, n: int, gen: torch.Generator) -> Tensor:
        """``n`` collocation rows ``(tau, w, a, *z)``, denser where the solution bends."""

        def rand() -> Tensor:
            return torch.rand(n, generator=gen, device=self.device)

        dt = self.contract.dt
        w_lo, w_hi = self._range("w")
        a_lo, a_hi = self._range("a")

        # tau: uniform, with 40% squeezed quadratically towards the anniversary
        u = rand()
        u = torch.where(rand() < 0.4, u.square(), u)
        tau = dt * (_TAU_MIN + (1.0 - _TAU_MIN) * u)

        # a: uniform with atoms at the edges, where the contract starts (a = 1) and ends (a = 0)
        # plus 15% in [0, 2G]: for a <= G the payoff kink reappears at every anniversary
        a = a_lo + (a_hi - a_lo) * (1.15 * rand() - 0.05).clamp(0.0, 1.0)
        low_a = (a_lo + 2.0 * self.contract.g_step * rand()).clamp(max=a_hi)
        a = torch.where(rand() < 0.15, low_a, a)

        # w: 35% uniform, 35% on the lower part of the range, 30% around the elbow w = a,
        # whose width grows with a
        spread = (0.03 + 0.27 * a) * torch.randn(n, generator=gen, device=self.device)
        u, pick = rand(), rand()
        w = w_lo + (w_hi - w_lo) * u
        w = torch.where(pick < 0.65, w_lo + 0.4 * (w_hi - w_lo) * u, w)
        w = torch.where(pick < 0.30, a + spread, w).clamp(w_lo, w_hi)

        z = [lo + (hi - lo) * rand() for lo, hi in map(self._range, self.factors)]
        return torch.stack([tau, w, a, *z], dim=1)

    def _residual(self, k: int, value_fn: Callable[..., Tensor], x: Tensor, create_graph: bool):
        """PDE residual of ``value_fn`` in period ``k`` at rows ``x``."""
        coords = x.unbind(1)
        alpha, t_end = self.contract.fee_rate, k * self.contract.dt
        if self.dim == 2:
            return bs_2d_pde_residual(
                value_fn, *coords, alpha, self.market_params, create_graph=create_graph
            )
        if self.dim == 4:
            return heston_hw_4d_pde_residual(
                value_fn,
                *coords,
                alpha,
                self.market_params,
                period_t_end=t_end,
                create_graph=create_graph,
            )
        return heston_hw_mort_5d_pde_residual(
            value_fn,
            *coords,
            alpha,
            self.market_params,
            self.mortality_params,
            t_end,
            create_graph=create_graph,
        )

    def _penalized(self, k: int, value_fn: Callable[..., Tensor], x: Tensor, create_graph: bool):
        """PDE residual on the leading rows and ``V_ww`` on the trailing ``w = w_max`` stratum."""
        residual, _, grads = self._residual(k, value_fn, x, create_graph)
        shares = [share for _, share in _PDE_STRATA]
        n_max = round(x.shape[0] * shares[-1] / sum(shares))
        return torch.cat([residual[:-n_max], grads["V_ww"][-n_max:]])

    def _pde_rows(self, k: int, n: int, gen: torch.Generator, coef: dict[str, float]) -> Tensor:
        net, dt = self.period_nets[str(k)], self.contract.dt
        sizes = _strata_sizes(_PDE_STRATA, n)
        x = self._sample_states(sum(sizes), gen)
        _, w0, wmax = x.split(sizes)
        w0[:, 1], wmax[:, 1] = self.bounds.w_min, self.bounds.w_max

        weight = torch.cat([x.new_full((m, 1), coef[s] / m) for (s, _), m in zip(_PDE_STRATA, sizes)])
        weight *= sum(sizes)  # the loss is a mean over all rows
        tau = x[: sizes[0], :1]
        weight[: sizes[0]] *= tau / (tau + _TAU_WEIGHT * dt)

        # The residual is affine in V: res(base + corr) = [res(base) - res(0)] + res(corr).
        def zero(tau: Tensor, *_: Tensor) -> Tensor:
            return torch.zeros_like(tau)

        source = self._penalized(k, net.baseline, x, False) - self._penalized(k, zero, x, False)
        return torch.cat([x, weight, source], dim=1)

    def _data_rows(
        self, k: int, n: int, gen: torch.Generator, coef: dict[str, float], n_gamma: int
    ) -> Tensor:
        net, c = self.period_nets[str(k)], self.contract
        sizes = _strata_sizes(_DATA_STRATA, n)
        n_term, n_a0, n_zero = sizes
        x = self._sample_states(sum(sizes), gen)
        term, a0_rows, zero_rows = x.split(sizes)
        term[:, 0] = 0.0
        a0_rows[:, 2] = 0.0
        zero_rows[:, 1] = 0.0
        zero_rows[:, 2] = 0.0

        if k == c.n_periods:
            value = terminal_payoff(term[:, 1], term[:, 2], c.g_step, c.surrender_penalty)
        else:
            z = dict(zip(self.factors, term[:, 3:].unbind(1)))
            value, _, _ = apply_impulse_operator(
                self._continuation(k), term[:, 1], term[:, 2], c, **z,
                n_gamma=n_gamma, chunk_size=262144,
            )  # fmt: skip
        with torch.no_grad():
            target_term = value[:, None] - net.baseline(*term.unbind(1))
            # a=0 (exact zero-hazard value; homogeneity penalty when mortality > 0) and (w=0, a=0) -> 0.
            target = torch.cat([target_term, target_term.new_zeros(n_a0 + n_zero, 1)])
        weight = torch.cat([x.new_full((m, 1), coef[s] / m) for (s, _), m in zip(_DATA_STRATA, sizes)])
        return torch.cat([x, weight * sum(sizes), target], dim=1)

    def _continuation(self, k: int) -> Callable[..., Tensor]:
        """``V(t_k^+, w, a, *z)`` of a trained period, for flat inputs inside the domain."""
        net, dt = self.period_nets[str(k + 1)], self.contract.dt
        return lambda w, a, *z: net(torch.full_like(w, dt), w, a, *z)

    def _batch_indices(self, pool: _Pool, batch: int, steps: int, gen: torch.Generator):
        """Row indices of ``steps`` stratified batches into ``pool.pde`` and ``pool.data``."""

        def draw(strata: Sequence[tuple[str, float]], rows: int) -> Tensor:
            blocks, offset = [], 0
            for size, take in zip(_strata_sizes(strata, pool.n), _strata_sizes(strata, batch)):
                if offset < rows:
                    index = torch.randint(size, (steps, take), generator=gen, device=self.device)
                    blocks.append(index + offset)
                offset += size
            return torch.cat(blocks, dim=1)

        return draw(_PDE_STRATA, pool.pde.shape[0]), draw(_DATA_STRATA, pool.data.shape[0])

    # ----------------------------------------------------------------- training

    def _loss(self, k: int, pde: Tensor, data: Tensor, create_graph: bool = True):
        """Total loss with the raw PDE-side and data-side errors it is made of."""
        net, d = self.period_nets[str(k)], self.dim + 1
        x, weight, source = pde.split((d, 1, 1), dim=1)
        pde_err = self._penalized(k, net.correction, x, create_graph) + source
        x_d, weight_d, target = data.split((d, 1, 1), dim=1)
        shares = [share for _, share in _DATA_STRATA]
        n_d = round(data.shape[0] / sum(shares))
        sizes_d = _strata_sizes(_DATA_STRATA, n_d)
        n_term, n_a0, n_zero = sizes_d
        with torch.set_grad_enabled(create_graph):
            if self.has_mortality and n_a0 > 0:
                # At a = 0 with mortality > 0, V is exactly 1-homogeneous in w: R - w * R_w = 0.
                term_x = x_d[:n_term]
                a0_x = x_d[n_term : n_term + n_a0]
                zero_x = x_d[n_term + n_a0 :]
                corr_term = net.correction(*term_x.unbind(1))
                corr_zero = net.correction(*zero_x.unbind(1))
                with torch.enable_grad():
                    w_a0 = a0_x[:, 1].detach().clone().requires_grad_(True)
                    a0_cols = [a0_x[:, 0], w_a0, *a0_x[:, 2:].unbind(1)]
                    corr_a0 = net.correction(*a0_cols)
                    (dcorr_dw,) = torch.autograd.grad(
                        corr_a0,
                        w_a0,
                        grad_outputs=torch.ones_like(corr_a0),
                        create_graph=create_graph,
                        retain_graph=create_graph,
                    )
                    homog_err = corr_a0 - w_a0[:, None] * dcorr_dw[:, None]
                    if not create_graph:
                        homog_err = homog_err.detach()
                corr_d = torch.cat([corr_term, homog_err, corr_zero], dim=0)
                data_err = corr_d - target
            else:
                data_err = net.correction(*x_d.unbind(1)) - target
            loss = (weight * pde_err.square()).mean() + (weight_d * data_err.square()).mean()
        return loss, pde_err.detach(), data_err.detach()

    def _metrics(self, k: int, pde: Tensor, data: Tensor) -> dict[str, float]:
        """Loss, interior PDE RMSE and terminal RMSE on given rows (synchronizes the GPU)."""
        n = round(pde.shape[0] / sum(share for _, share in _PDE_STRATA))
        loss, pde_err, data_err = self._loss(k, pde, data, create_graph=False)
        rmse = [e[:n].square().mean().sqrt() for e in (pde_err, data_err)]
        values = torch.stack([loss.detach(), *rmse]).tolist()
        return dict(zip(("loss", "pde_rmse", "term_rmse"), values))

    def fit(
        self,
        first_period_steps: int = 2500,
        warm_period_steps: int = 1200,
        batch_size: int = 1536,
        lr: float = 5e-3,
        min_lr: float = 1e-4,
        w_term: float = 25.0,
        lbfgs_steps: int = 0,
        n_gamma: int = 41,
        log_every: int = 200,
        seed: int = 2026,
        w_w0: float = 2.0,
        w_wmax: float = 1.0,
        w_a0: float = 10.0,
        w_zero: float = 20.0,
    ) -> dict[str, Any]:
        """Train all periods backward from ``k = M`` to ``1``.

        Periods ``M`` and ``M - 1`` start from fresh weights (their corrections have
        different scales); every earlier period starts from its successor. A period whose
        untrained ansatz is already exact (period ``M`` in 2D without mortality) is
        skipped and reported with ``steps = 0``.

        Args:
            first_period_steps: Adam steps for the freshly initialized periods.
            warm_period_steps: Adam steps for the warm-started periods.
            batch_size: interior PDE points, and terminal points, per step.
            lr, min_lr: peak and final learning rate (short warm-up, then cosine).
            w_term, w_w0, w_wmax, w_a0: loss weights of the condition at ``tau = 0``, the
                PDE at ``w = 0``, ``V_ww = 0`` at ``w_max``, and the exact value at
                ``a = 0`` (used only without mortality), relative to the interior PDE.
            lbfgs_steps: optional L-BFGS iterations per period, kept only if they reduce
                the validation loss.
            n_gamma: withdrawal candidates in the impulse operator.
            log_every: print and log interval in steps; ``<= 0`` disables printing.
            seed: seeds initialization and sampling.

        Returns:
            ``{"periods": {k: {"steps", "pde_rmse", "term_rmse", "val_loss_initial",
            "val_loss_final", "elapsed_sec", "log"}}, "total_elapsed_sec",
            "price_at_inception"}``; also stored in ``self.history``.
        """
        if batch_size < 16:
            raise ValueError("batch_size must be at least 16")
        set_seed(seed)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        coef = {
            "interior": 1.0,
            "w0": w_w0,
            "wmax": w_wmax,
            "terminal": w_term,
            "a0": w_a0,
            "zero": w_zero,
        }
        m = self.contract.n_periods
        periods: dict[int, dict[str, Any]] = {}
        start = time.perf_counter()

        for k in range(m, 0, -1):
            period_start = time.perf_counter()
            net = self.period_nets[str(k)]
            fresh = k >= m - 1
            if fresh:
                net.mlp.reset_parameters()
            else:
                net.mlp.load_state_dict(self.period_nets[str(k + 1)].mlp.state_dict())
            net.requires_grad_(True)

            def make_pool(n: int) -> _Pool:
                pde = self._pde_rows(k, n, gen, coef)
                return _Pool(n, pde, self._data_rows(k, n, gen, coef, n_gamma))

            held_out = make_pool(4096)
            before = self._metrics(k, held_out.pde, held_out.data)
            steps = first_period_steps if fresh else warm_period_steps
            if max(before["pde_rmse"], before["term_rmse"]) < _EXACT_RMSE:
                steps = 0
            log: list[dict[str, float]] = []
            if steps > 0:
                pool = make_pool(16 * (min(65536, batch_size * 32) // 16))
                log = self._run_adam(
                    k, pool, held_out, steps, batch_size, lr, min_lr, log_every, gen
                )
                if lbfgs_steps > 0:
                    self._run_lbfgs(k, pool, held_out, lbfgs_steps, 2 * batch_size, gen)

            after = self._metrics(k, held_out.pde, held_out.data)
            if not math.isfinite(after["loss"]):
                raise FloatingPointError(f"training of period {k} diverged")
            net.requires_grad_(False)
            periods[k] = {
                "steps": steps,
                "pde_rmse": after["pde_rmse"],
                "term_rmse": after["term_rmse"],
                "val_loss_initial": before["loss"],
                "val_loss_final": after["loss"],
                "elapsed_sec": time.perf_counter() - period_start,
                "log": log,
            }
            if log_every > 0:
                print(
                    f"[{self.dim}D QVI-PINN] period {k:2d}/{m}: {steps} steps, "
                    f"val loss {before['loss']:.2e} -> {after['loss']:.2e}, "
                    f"pde rmse {after['pde_rmse']:.2e}, terminal rmse {after['term_rmse']:.2e}, "
                    f"{periods[k]['elapsed_sec']:.1f}s",
                    flush=True,
                )

        self.history = {
            "periods": periods,
            "total_elapsed_sec": time.perf_counter() - start,
            "price_at_inception": self.price_at_inception(),
        }
        return self.history

    def _run_adam(
        self,
        k: int,
        pool: _Pool,
        held_out: _Pool,
        steps: int,
        batch_size: int,
        lr: float,
        min_lr: float,
        log_every: int,
        gen: torch.Generator,
    ) -> list[dict[str, float]]:
        """Adam with linear warm-up and cosine decay; returns the held-out metrics log.

        Batch indices and learning rates are tabulated on the device and addressed by a
        device-side step counter. One step then needs nothing from the host, and on CUDA it
        is recorded once and replayed as a CUDA graph, i.e. with a single launch per step.
        """
        params = list(self.period_nets[str(k)].parameters())
        on_cuda = self.device.type == "cuda"
        pde_index, data_index = self._batch_indices(pool, batch_size, steps, gen)
        progress = torch.arange(steps, dtype=torch.float32, device=self.device)
        rates = min_lr + (lr - min_lr) * 0.5 * (1.0 + torch.cos(math.pi * progress / steps))
        rates *= ((progress + 1.0) / max(1, steps // 20)).clamp(max=1.0)
        rate = torch.zeros((), device=self.device)
        last_loss = torch.zeros((), device=self.device)
        cursor = torch.zeros(1, dtype=torch.long, device=self.device)
        # beta2 = 0.99: the default 0.999 averages over more steps than a period can afford.
        optimizer = torch.optim.Adam(
            params, lr=rate, betas=(0.9, 0.99), fused=True, capturable=on_cuda
        )

        def step_once() -> None:
            rate.copy_(rates[cursor][0])
            pde, data = pool.pde[pde_index[cursor][0]], pool.data[data_index[cursor][0]]
            loss, _, _ = self._loss(k, pde, data)
            optimizer.zero_grad(set_to_none=True)
            # `inputs` keeps autograd from also accumulating gradients on the coordinates.
            loss.backward(inputs=params)
            optimizer.step()
            last_loss.copy_(loss.detach())
            cursor.add_(1)

        advance, graph = step_once, None
        log: list[dict[str, float]] = []
        for done in range(1, steps + 1):
            if on_cuda and done == _GRAPH_WARMUP + 1 and steps >= _GRAPH_MIN_STEPS:
                optimizer.zero_grad(set_to_none=True)  # gradients must live in the graph's pool
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):  # records the step without executing it
                    step_once()
                advance = graph.replay
            advance()
            if done % _FINITE_CHECK_EVERY == 0 and not math.isfinite(last_loss.item()):
                raise FloatingPointError(f"non-finite loss in period {k} at step {done}")
            if done == 1 or done == steps or (log_every > 0 and done % log_every == 0):
                log.append({"step": done, **self._metrics(k, held_out.pde, held_out.data)})
        optimizer.zero_grad(set_to_none=True)
        return log

    def _run_lbfgs(
        self, k: int, pool: _Pool, held_out: _Pool, steps: int, batch: int, gen: torch.Generator
    ) -> None:
        net = self.period_nets[str(k)]
        params = list(net.parameters())
        backup = {name: x.clone() for name, x in net.state_dict().items()}
        before = self._metrics(k, held_out.pde, held_out.data)["loss"]
        pde_index, data_index = self._batch_indices(pool, batch, 1, gen)
        pde, data = pool.pde[pde_index[0]], pool.data[data_index[0]]
        optimizer = torch.optim.LBFGS(
            params, max_iter=steps, history_size=50, line_search_fn="strong_wolfe"
        )

        def closure() -> Tensor:
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = self._loss(k, pde, data)
            loss.backward(inputs=params)
            return loss

        optimizer.step(closure)
        if not self._metrics(k, held_out.pde, held_out.data)["loss"] < before:
            net.load_state_dict(backup)

    # ---------------------------------------------------------------- inference

    def _ingest(self, **inputs: Any) -> tuple[dict[str, Tensor], Callable[[Tensor], Any]]:
        """Broadcast inputs to flat device tensors; also return the inverse conversion.

        Tensor inputs give tensors of the same dtype and device, NumPy inputs (or
        sequences) give arrays, and pure scalars give Python scalars.
        """
        defaults = {}
        if self.dim >= 4:
            defaults = {"v": self.market_params.v0, "r": self.market_params.r0}
        if self.dim == 5:
            defaults["mu"] = self.mortality_params.mu0
        raw = {
            name: defaults[name] if x is None else x
            for name, x in inputs.items()
            if name not in ("v", "r", "mu") or name in self.factors
        }
        tensors = [x for x in raw.values() if isinstance(x, Tensor)]
        ref = next((x for x in tensors if x.is_floating_point()), tensors[0] if tensors else None)
        dtype = ref.dtype if ref is not None and ref.is_floating_point() else torch.float64
        scalar = all(np.isscalar(x) for x in raw.values())

        moved = [
            x.detach().to(self.device, dtype)
            if isinstance(x, Tensor)
            else torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=dtype, device=self.device)
            for x in raw.values()
        ]
        wide = torch.broadcast_tensors(*moved)
        shape = wide[0].shape

        def restore(out: Tensor) -> Any:
            out = out.reshape(shape)
            if ref is not None:
                return out.to(ref.device)
            return out.item() if scalar else out.cpu().numpy()

        return {name: x.reshape(-1) for name, x in zip(raw, wide)}, restore

    def _split_time(self, t: Tensor) -> tuple[Tensor, Tensor]:
        """Period index and ``tau`` of calendar times; index ``M + 1`` stands for ``t = T``.

        An anniversary ``t_k < T`` belongs to period ``k + 1`` (post-withdrawal).
        """
        c = self.contract
        tol = 1e-6 * c.maturity
        if t.numel() and not bool(((t >= -tol) & (t <= c.maturity + tol)).all()):
            raise ValueError(f"t must lie in [0, {c.maturity}]")
        k = (torch.floor((t + tol) / c.dt).long() + 1).clamp(min=1, max=c.n_periods + 1)
        return k, (k * c.dt - t).clamp(0.0, c.dt)

    def _project(self, x: dict[str, Tensor]) -> list[Tensor]:
        """Network coordinates ``(tau, w, a, *z)`` projected onto the training box."""
        return [x["tau"]] + [x[name].clamp(*self._range(name)) for name in ("w", "a", *self.factors)]

    def _tail(self, k: int, x: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Slope of the linear extension above ``w_max`` and distance beyond it."""
        slope = self.slopes[k] * torch.exp(-self.contract.fee_rate * x["tau"])
        return slope, (x["w"] - self.bounds.w_max).clamp(min=0.0)

    @torch.no_grad()
    def _value(self, k: int, x: dict[str, Tensor], chunk_size: int = 262144) -> Tensor:
        """``V`` of period ``k`` at flat states ``x`` (with key ``tau``), any ``w >= 0``."""
        net = self.period_nets[str(k)]
        chunks = zip(*(c.split(chunk_size) for c in self._project(x)))
        value = torch.cat([net(*chunk)[:, 0] for chunk in chunks]).to(x["w"].dtype)
        slope, excess = self._tail(k, x)
        return value + slope * excess

    def eval_value(
        self, t: Any, w: Any, a: Any, v: Any = None, r: Any = None, mu: Any = None
    ) -> Any:
        """Normalized value at calendar time ``t``.

        At an anniversary ``t_k < T`` this is the post-withdrawal value ``V(t_k^+)``; at
        ``t = T`` it is the terminal payoff. Inputs broadcast and the output has their
        type (see :meth:`_ingest`). Missing ``v, r, mu`` default to their time-0 values;
        factors that ``dim`` does not have are ignored. Above ``w_max`` the value is
        extended linearly with the asymptotic slope; otherwise states are projected onto
        the domain.
        """
        x, restore = self._ingest(t=t, w=w, a=a, v=v, r=r, mu=mu)
        k, x["tau"] = self._split_time(x.pop("t"))
        c = self.contract
        out = terminal_payoff(x["w"], x["a"], c.g_step, c.surrender_penalty)
        for period in torch.unique(k).tolist():
            if period <= c.n_periods:
                rows = (k == period).nonzero()[:, 0]
                out[rows] = self._value(period, {name: col[rows] for name, col in x.items()})
        return restore(out)

    def eval_value_and_greeks(
        self,
        t: Any,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        mu: Any = None,
        chunk_size: int = 16384,
    ) -> dict[str, Any]:
        """Value and Greeks with the conventions of :meth:`eval_value`.

        Returns ``{"V", "delta", "gamma", "vega_v", "rho", "mort_sens"}`` in normalized
        units (see :func:`compute_greeks`); entries that do not exist for ``dim`` are
        ``None``. At ``t = T`` they are the derivatives of the terminal payoff.
        """
        x, restore = self._ingest(t=t, w=w, a=a, v=v, r=r, mu=mu)
        k, x["tau"] = self._split_time(x.pop("t"))
        c = self.contract
        names = GREEK_NAMES[: 3 + len(self.factors)]
        out = {name: torch.zeros_like(x["w"]) for name in names}
        for period in torch.unique(k).tolist():
            for rows in (k == period).nonzero()[:, 0].split(chunk_size):
                part = {name: col[rows] for name, col in x.items()}
                if period > c.n_periods:
                    payoff = terminal_payoff(part["w"], part["a"], c.g_step, c.surrender_penalty)
                    out["V"][rows] = payoff
                    out["delta"][rows] = (part["w"] >= payoff).to(payoff.dtype)
                    continue
                net = self.period_nets[str(period)]
                greeks = compute_greeks(net, self.dim, *(col.to(net.dtype) for col in self._project(part)))
                slope, excess = self._tail(period, part)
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
        return {name: restore(out[name]) if name in out else None for name in GREEK_NAMES}

    def policy_fn(
        self,
        k: int,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        mu: Any = None,
        n_gamma: int = 41,
    ) -> tuple[Any, Any]:
        """Optimal action ``(gamma_star, is_surrender)`` at anniversary ``t_k``.

        ``k`` runs over ``1, ..., M`` and the outputs have the type of the inputs. Where
        ``is_surrender`` is true ``gamma_star`` is 0 and must be ignored: the holder
        receives ``surrender_payoff(w, a)``. At maturity (``k = M``) nothing is left to
        decide, since the terminal payoff applies, and the result is zeros and ``False``.
        """
        k, m = int(k), self.contract.n_periods
        if not 1 <= k <= m:
            raise ValueError(f"k must be in 1..{m}, got {k}")
        x, restore = self._ingest(w=w, a=a, v=v, r=r, mu=mu)
        x = {name: x[name].clamp(min=0.0) if name in ("w", "a") else x[name] for name in x}
        if k == m:
            zeros = torch.zeros_like(x["w"])
            return restore(zeros), restore(zeros.bool())

        def continuation(w: Tensor, a: Tensor, *z: Tensor) -> Tensor:
            tau = torch.full_like(w, self.contract.dt)
            return self._value(k + 1, {"tau": tau, "w": w, "a": a, **dict(zip(self.factors, z))})

        _, gamma, regime = apply_impulse_operator(
            continuation, **x, contract=self.contract, n_gamma=n_gamma, chunk_size=262144
        )
        return restore(gamma), restore(regime == REGIME_SURRENDER)

    def price_at_inception(self) -> float:
        """Normalized price at ``t = 0``; multiply by ``contract.a0`` for dollars."""
        return float(self.eval_value(0.0, self.contract.w0, self.contract.a0_norm))

    # -------------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        """Write a self-contained checkpoint (parameters, weights, training history)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mortality = self.mortality_params
        checkpoint = {
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "contract": self.contract.to_dict(),
            "market_params": self.market_params.to_dict(),
            "mortality_params": None if mortality is None else mortality.to_dict(),
            "bounds": self.bounds.to_dict(),
            "use_put_baseline": {k: net.use_put_baseline for k, net in self.period_nets.items()},
            "state_dict": self.period_nets.state_dict(),
            "history": self.history,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str | None = None) -> BackwardQVIPINN:
        """Rebuild a model written by :meth:`save` (tensors and plain containers only)."""
        device = get_device() if device is None else torch.device(device)
        ckpt = torch.load(path, map_location=device, weights_only=True)
        market_type = BlackScholesParams if ckpt["dim"] == 2 else HestonHWParams
        mortality = ckpt["mortality_params"]
        model = cls(
            ckpt["dim"],
            contract=GMWBContract(**ckpt["contract"]),
            market_params=market_type(**ckpt["market_params"]),
            mortality_params=None if mortality is None else MortalityParams(**mortality),
            bounds=DomainBounds(**ckpt["bounds"]),
            hidden_dim=ckpt["hidden_dim"],
            num_layers=ckpt["num_layers"],
            device=device,
        )
        for k, flag in ckpt["use_put_baseline"].items():
            model.period_nets[k].use_put_baseline = flag
        model.period_nets.load_state_dict(ckpt["state_dict"])
        model.period_nets.requires_grad_(False)
        model.history = ckpt["history"]
        return model


__all__ = [
    "REGIME_EXCESS",
    "REGIME_GUARANTEED",
    "REGIME_HOLD",
    "REGIME_SURRENDER",
    "BackwardQVIPINN",
    "PeriodNet",
    "apply_impulse_operator",
]

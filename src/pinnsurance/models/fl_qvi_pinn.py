"""Second-order (Levenberg-Marquardt) QVI-PINN in float64, built on ``fltorch``.

Same problem, ansatz and public API as :mod:`pinnsurance.models.qvi_pinn`; what changes is
how a period is trained:

* ``(R, grad R, L R)`` of the network correction ``R`` comes out of one forward pass of
  :func:`fltorch.forward_operator`, without second-order backpropagation;
* the weighted residuals on fixed scrambled Sobol pools are a least-squares problem, solved
  by :class:`fltorch.LevenbergMarquardt` with the exact layerwise Jacobian. All trainable
  parameters live in supported ``nn.Linear`` or ``fl.RWFLinear`` layers.

Source term. The residual of :mod:`~pinnsurance.models.pde_ops` is affine in ``V``,
``P(V) = V_tau - G V - lam w`` with ``G V = 0.5 tr(A V_zz) + b . V_z - (r + lam) V``. The
forward operator yields only the homogeneous part, so for ``V = base + R``::

    P(V) = P(base) + (R_tau - G R)

and the stored source is ``P(base)``, *including* the death benefit ``-lam w``. (In
``qvi_pinn`` the source is ``P(base) - P(0)`` because there ``P(R)`` brings its own ``-lam w``.)
"""

from __future__ import annotations

import copy
import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import fltorch as fl
import torch
from torch import Tensor, nn

from pinnsurance.models.pde_ops import bs_put_baseline
from pinnsurance.models.qvi_pinn import (
    GREEK_NAMES,
    REGIME_EXCESS,
    REGIME_GUARANTEED,
    REGIME_HOLD,
    REGIME_SURRENDER,
    _TIE_TOL,
    BackwardQVIPINN,
    apply_impulse_operator,
)
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    build_candidate_withdrawals,
    get_device,
    gompertz_mortality,
    set_seed,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)

_EXACT_RMSE = 1e-6  # period M is not trained if its untrained ansatz is this accurate
_EXHAUSTED_TOL = 1e-7  # w and a below this: nothing is left, the value is exactly zero
_TAU_MIN = 0.003  # smallest interior collocation time, in units of dt
_TAU_WEIGHT = 0.03  # interior residuals are weighted by tau / (tau + _TAU_WEIGHT * dt)
_PUT_EPS = 1e-8  # as in pde_ops: below this the put is replaced by its intrinsic value
_MIN_VARIANCE = 1e-4  # floor of the local variance in the 4D/5D put
_PASS_1_SHARE = 0.6  # share of the steps before the collocation points are refreshed
_RAD_CANDIDATES = 4  # candidates per interior point in the adaptive refresh
_VALIDATE_EVERY = 5  # LM steps between held-out evaluations within a pass
_SHAPE_TAU = (0.005, 0.05)  # boundary layer of the shape rows, in units of dt
# Shares of the shape rows: boundary layer and full tau range over the whole state box (50%
# together), depleted corner, withdrawal/strike neighborhoods, reachable states.
_SHAPE_SHARES = (0.25, 0.25, 0.20, 0.15, 0.15)
_SHAPE_CORNER = (0.30, 0.25)  # largest w and a of the depleted corner
_SHAPE_RETAIN = 0.25  # share of the earlier active shape rows kept by a refresh
_LOSS_FLOOR = 1e-11
_MAX_REJECTED = 4  # consecutive steps without progress before a pass is stopped
_MAX_DAMPING = 1e12
_CHECKPOINT_KIND = "FLBackwardQVIPINN"


def _lm_solver(net: nn.Module, rows: int, solver: str) -> str:
    """Prefer the smaller row-space system unless the dense Jacobian is too large."""
    if solver != "auto":
        return solver
    p = sum(z.numel() for z in net.parameters())
    if rows * p > 100_000_000:
        return "cg"
    return "woodbury" if rows < p else "auto"


def _check_lm_options(refine_steps: int, solver: str) -> None:
    if not isinstance(refine_steps, int) or refine_steps < 0:
        raise ValueError("refine_steps must be a nonnegative integer")
    if solver not in ("auto", "woodbury", "cg"):
        raise ValueError("Expected auto, woodbury or cg")


def _stop_lm(info, rejected: int, loss_floor: float = _LOSS_FLOOR) -> bool:
    return info.loss < loss_floor or rejected >= _MAX_REJECTED or info.damping >= _MAX_DAMPING


def _optimizer_state(opt: Any) -> Any:
    """Independent copy of the optimizer state, or None if ``opt`` cannot save and load one."""
    if not all(callable(getattr(opt, name, None)) for name in ("state_dict", "load_state_dict")):
        return None
    return copy.deepcopy(opt.state_dict())


def _truncated_normal(u: Tensor, mean: Tensor, std: Tensor, low: Tensor, high: Tensor) -> Tensor:
    """Inverse-CDF draws of a normal law conditioned on ``[low, high]``, without edge atoms."""
    p_low, p_high = (torch.special.ndtr((x - mean) / std) for x in (low, high))
    x = mean + std * torch.special.ndtri(torch.lerp(p_low, p_high, u))
    return torch.minimum(torch.maximum(x, low), high)  # rounding only


def _balanced_worst(scores: Tensor, budget: int) -> Tensor:
    """Columns of ``scores`` (criteria x points) holding the worst points of every criterion.

    Points are ordered by their best rank within any one criterion, so each criterion with
    active points gets the same number of them, whatever its scale. A criterion that runs out
    leaves its share to the others. Scores divided by the 95th percentile of the positive
    scores of their criterion break ties. Points without a positive score come last.
    """
    n = scores.shape[1]
    if not n or budget <= 0:
        return torch.zeros(0, dtype=torch.long, device=scores.device)
    order = scores.argsort(dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(n, device=scores.device).expand_as(order))
    rank = rank.masked_fill(scores <= 0, n).amin(0)
    size = [row[row > 0].quantile(0.95) if bool((row > 0).any()) else row.new_ones(()) for row in scores]
    severity = (scores / torch.stack(size)[:, None]).amax(0)
    order = severity.argsort(descending=True, stable=True)
    return order[rank[order].argsort(stable=True)][:budget]


class FLPeriodNet(nn.Module):
    """Value function of one contract period: analytical baseline plus MLP correction.

    Drop-in for :class:`pinnsurance.models.qvi_pinn.PeriodNet`: inputs are ``(B,)`` or
    ``(B, 1)`` columns ``tau, w, a[, v, r[, mu]]``, the output is ``(B, 1)`` in the dtype of
    the parameters. ``correction_from_x`` takes the same coordinates as one ``(B, dim + 1)``
    tensor and also runs on the jets of :func:`fltorch.forward_operator`.

    Note on mortality: the linear part ``s_k exp(-alpha tau) w`` is the exact ``w >> a``
    solution only without mortality. A constant hazard ``lam`` pays ``lam w`` at death, so the
    slope satisfies ``s' = lam - (alpha + lam) s`` and equals ``q + (s_k - q) exp(-(alpha +
    lam) tau)`` with ``q = lam / (alpha + lam)``; the ``s_k`` of the earlier periods inherit the
    difference. For ``alpha = 0.015, lam = 0.02`` it is about 1.5 bps of ``w`` per year.
    Inside the box the correction learns it, since the PDE residual contains the death
    benefit, but the linear extension above ``w_max`` does not have it. The baseline is kept
    because it is part of every stored checkpoint: changing it would alter their values.

    Args:
        dim: state dimension (2, 4 or 5).
        slope: asymptotic slope ``s_k`` of the period.
        alpha: continuous fee rate.
        low, high: training box of ``(tau, w, a, *z)``, mapped to ``[-1, 1]``.
        hidden_dim, num_layers, activation: correction network configuration.
        arch: "modified_mlp" (gated), "mlp" or "rwf_mlp" (factorized weights).
        use_put_baseline: period-``M`` ansatz: put control variate and a correction multiplied
            by ``tau``, which starts at exactly zero.
        bs_r, bs_sigma: rate and volatility of the 2D put; 4D/5D use the local ``r, sqrt(v)``.
        g_step, kappa: guaranteed withdrawal and penalty that define the strike.
        dt: length of the period.
        head_gain: initial scale of the output weights without the put baseline.
    """

    x_low: Tensor
    x_high: Tensor
    head_gain: Tensor

    @classmethod
    def create(cls, dim: int, *, arch: str = "modified_mlp", **kwargs: Any) -> FLPeriodNet:
        """Build a period, importing the constrained architecture only on request."""
        if arch == "shape_convex":
            from pinnsurance.models.fl_shape_net import FLShapePeriodNet

            return FLShapePeriodNet(dim, arch=arch, **kwargs)
        return cls(dim, arch=arch, **kwargs)

    def __init__(
        self,
        dim: int,
        slope: float,
        alpha: float,
        low: Sequence[float],
        high: Sequence[float],
        hidden_dim: int = 64,
        num_layers: int = 3,
        activation: str = "silu",
        use_put_baseline: bool = False,
        bs_r: float = 0.0,
        bs_sigma: float = 0.0,
        g_step: float = 0.10,
        kappa: float = 0.10,
        dt: float = 1.0,
        head_gain: float = 0.1,
        dtype: torch.dtype = torch.float64,
        arch: str = "modified_mlp",
    ) -> None:
        super().__init__()
        if dim not in (2, 4, 5):
            raise ValueError(f"dim must be 2, 4 or 5, got {dim}")
        x_low, x_high = (torch.as_tensor(b, dtype=torch.float64).clone() for b in (low, high))
        if x_low.shape != (dim + 1,) or x_high.shape != (dim + 1,) or not bool((x_low < x_high).all()):
            raise ValueError(f"low and high need {dim + 1} entries with low < high")
        self.dim = dim
        self.slope = float(slope)
        self.alpha = float(alpha)
        self.use_put_baseline = bool(use_put_baseline)
        self.bs_r = float(bs_r)
        self.bs_sigma = float(bs_sigma)
        self.g_step = float(g_step)
        self.kappa = float(kappa)
        self.dt = float(dt)
        self.register_buffer("x_low", x_low)
        self.register_buffer("x_high", x_high)
        self.register_buffer("head_gain", torch.tensor(float(head_gain), dtype=torch.float64))
        self.arch = arch
        sizes = [dim + 1] + [hidden_dim] * num_layers + [1]
        if arch == "modified_mlp":
            self.net = fl.ModifiedMLP(sizes, activation=activation)
        elif arch in ("mlp", "rwf_mlp"):
            self.net = fl.mlp(sizes, activation=activation)
            if arch == "rwf_mlp":
                for i, (s, t) in enumerate(zip(sizes[:-1], sizes[1:])):
                    self.net[2 * i] = fl.RWFLinear(s, t)
        else:
            raise ValueError(f"unknown arch {arch!r}")
        self.to(dtype)
        self.reset_parameters()

    @property
    def dtype(self) -> torch.dtype:
        return self.x_low.dtype

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Xavier-uniform layers with zero biases; output layer zero or scaled by ``head_gain``."""
        for layer in self.net.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, fl.RWFLinear):
                # W = exp(s) V. Initialize the effective W, then solve for V.
                layer.s.normal_(0.5, 0.1)
                nn.init.xavier_uniform_(layer.V).mul_((-layer.s).exp())
                nn.init.zeros_(layer.bias)
        head = self.net.out if self.arch == "modified_mlp" else self.net[-1]
        weight = head.V if isinstance(head, fl.RWFLinear) else head.weight
        weight.mul_(0.0 if self.use_put_baseline else self.head_gain)

    def _columns(self, coords: Sequence[Tensor | None]) -> list[Tensor]:
        if len(coords) != self.dim + 1 or any(x is None for x in coords):
            raise ValueError(f"a {self.dim}D period network takes {self.dim + 1} coordinates")
        return [x.reshape(-1, 1).to(self.dtype) for x in coords]

    def _put_inputs(self, a: Tensor, z: Sequence[Tensor]) -> tuple[Tensor, Any, Any]:
        """Strike, rate and volatility of the put control variate."""
        strike = a - self.kappa * (a - self.g_step).clamp(min=0.0)
        if self.dim == 2:
            return strike, self.bs_r, self.bs_sigma
        return strike, z[1], z[0].clamp(min=_MIN_VARIANCE).sqrt()

    def baseline(self, tau: Tensor, w: Tensor, a: Tensor, *z: Tensor) -> Tensor:
        """Parameter-free part of the ansatz."""
        tau, w, a, *z = self._columns((tau, w, a, *z))
        linear = self.slope * torch.exp(-self.alpha * tau) * w
        if not self.use_put_baseline:
            return linear
        tau, w, a, *z = (x.double() for x in (tau, w, a, *z))
        strike, rate, sigma = self._put_inputs(a, z)
        return linear + bs_put_baseline(tau, w, strike, rate, self.alpha, sigma).to(self.dtype)

    @torch.no_grad()
    def baseline_greeks(
        self, tau: Tensor, w: Tensor, a: Tensor, *z: Tensor, include_a: bool = False
    ) -> dict[str, Tensor]:
        """Closed-form value and Greeks of :meth:`baseline`, keyed as in ``compute_greeks``."""
        tau, w, a, *z = self._columns((tau, w, a, *z))
        fee = torch.exp(-self.alpha * tau)
        out = {name: torch.zeros_like(w) for name in GREEK_NAMES[: self.dim + 1]}
        out["V"], out["delta"] = self.slope * fee * w, self.slope * fee
        if include_a:
            out["V_a"] = torch.zeros_like(w)
        if not self.use_put_baseline:
            return out

        strike, rate, sigma = self._put_inputs(a, z)
        rate, sigma = (torch.as_tensor(x, dtype=w.dtype, device=w.device) for x in (rate, sigma))
        discount = torch.exp(-rate * tau)
        regular = (tau > _PUT_EPS) & (w > _PUT_EPS) & (strike > _PUT_EPS) & (sigma > _PUT_EPS)
        one = torch.ones_like(w)
        tau_s, w_s, strike_s, sigma_s = (torch.where(regular, x, one) for x in (tau, w, strike, sigma))
        total_vol = sigma_s * tau_s.sqrt()
        d1 = (torch.log(w_s / strike_s) + (rate - self.alpha) * tau_s) / total_vol + 0.5 * total_vol
        root2 = math.sqrt(2.0)
        below = (strike * discount > w * fee).to(w.dtype)  # exercised for sure if not `regular`
        n1 = torch.where(regular, 0.5 * torch.erfc(d1 / root2), below)  # N(-d1)
        n2 = torch.where(regular, 0.5 * torch.erfc((d1 - total_vol) / root2), below)  # N(-d2)
        density = torch.exp(-0.5 * d1.square()) / math.sqrt(2.0 * math.pi) * regular

        out["V"] = out["V"] + strike * discount * n2 - w * fee * n1
        out["delta"] = out["delta"] - fee * n1
        out["gamma"] = fee * density / (w_s * total_vol)
        if include_a:
            out["V_a"] = discount * n2 * (1.0 - self.kappa * (a >= self.g_step).to(a.dtype))
        if self.dim > 2:
            # d/dv = (d/dsigma) / (2 sigma); the floor on the variance switches it off
            out["vega_v"] = w * fee * density * tau_s.sqrt() / (2.0 * sigma_s) * (z[0] > _MIN_VARIANCE)
            out["rho"] = -tau * strike * discount * n2
        return out

    def correction_from_x(self, x: Tensor) -> Tensor:
        """Trainable part of the ansatz at rows ``x = (tau, w, a, *z)``."""
        x_norm = (2.0 * x - (self.x_high + self.x_low)) / (self.x_high - self.x_low)
        out = self.net(x_norm)
        return x[:, :1] * out if self.use_put_baseline else out

    def correction(self, *coords: Tensor) -> Tensor:
        """:meth:`correction_from_x` for separate columns."""
        return self.correction_from_x(torch.cat(self._columns(coords), dim=1))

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


@dataclass
class _Rows:
    """PDE rows with everything that does not depend on the network."""

    x: Tensor  # (N, dim + 1)
    A: Tensor  # (N, k, k) diffusion matrix over the coordinates `dims`
    drift: Tensor  # (N, k)
    kill: Tensor  # (N,) discount rate plus hazard
    source: Tensor  # (N,) PDE residual of the baseline
    root_weight: Tensor  # (N,) square root of the time weight

    def __getitem__(self, index: Tensor) -> _Rows:
        return _Rows(*(getattr(self, name)[index] for name in self.__dataclass_fields__))


@dataclass
class _Pool:
    """Fixed collocation points of one least-squares problem."""

    interior: _Rows
    w0: _Rows
    wmax: Tensor
    wmax_source: Tensor
    term: Tensor
    term_target: Tensor
    a0: Tensor
    zero: Tensor
    impulse_options: tuple[int, int]
    reserved: tuple[int, int] = (0, 0)
    shape_x: Tensor | None = None
    shape_root_weight: Tensor | None = None
    shape_active: int = 0  # leading shape rows that were selected for a violation
    no_arb_margin: float = 0.0
    no_arb_beta: float | None = None
    shape_tau_min: float = _SHAPE_TAU[0]


@lru_cache(maxsize=16)
def _plain_depleted_dp(dim, contract, market_params, bounds, device, substeps_per_year):
    # The frozen market parameters include the constant hazard or Gompertz age.
    from pinnsurance.models.fl_ratchet_pinn import DepletedGMWBDP

    return DepletedGMWBDP(
        dim, contract, market_params, a_max=bounds.a_max, device=device,
        mortality_age_x0=getattr(market_params, "mortality_age_x0", None),
        substeps_per_year=substeps_per_year,
    )


class FLBackwardQVIPINN(BackwardQVIPINN):
    """Backward sequence of period PINNs trained by Levenberg-Marquardt in float64.

    A :class:`BackwardQVIPINN` with a different network (:class:`FLPeriodNet`) and
    :meth:`fit`. Pricing, Greeks, policy and persistence keep their conventions, except that
    the two evaluation methods also take ``side``: at an interior anniversary ``t_k``,
    ``"minus"`` is the value before the withdrawal (period ``k`` at ``tau = 0``) and
    ``"plus"`` the value after it (period ``k + 1`` at ``tau = dt``). The defaults differ:
    ``eval_value`` uses ``"minus"`` like ``FD2DSolver.eval_value``, while
    ``eval_value_and_greeks`` uses ``"plus"`` like ``BackwardQVIPINN`` (which is always
    post-withdrawal), because hedges and dual penalties start from the post-withdrawal
    state. Both are kept for existing callers. Pass ``side`` explicitly to compare values and
    Greeks at an anniversary; at all other times it has no effect.

    Above ``w_max`` values continue linearly in ``w``. The slope is the fee baseline
    ``B = s_k exp(-alpha tau)``, except for the 5D ``shape_convex`` network, whose slope is its
    full equity factor ``E(tau, z) >= B`` (:meth:`FLShapePeriodNet.equity_slope`). That
    network has ``V_w <= E`` inside the box, so the extended value stays convex across
    ``w_max``. States with ``w`` and ``a`` both at or below ``1e-7`` are exhausted and worth
    exactly zero.

    Args:
        dim, contract, market_params, mortality_params, bounds, device: see
            :class:`BackwardQVIPINN`.
        hidden_dim, num_layers, activation: size of every period network.
        dtype: dtype of the networks and of the training.
        arch: architecture for every period, as in FLPeriodNet.create.
        net_kwargs: extra period constructor options, e.g. n_strikes for shape_convex.
        use_depleted_dp: use the exact 2D/4D boundary for wealth at or below 1e-7.
            Delta and Gamma still come from the network on the wealth side of the boundary.
    """

    def __init__(
        self,
        dim: int,
        contract: GMWBContract | None = None,
        market_params: BlackScholesParams | HestonHWParams | None = None,
        mortality_params: MortalityParams | None = None,
        bounds: DomainBounds | None = None,
        hidden_dim: int = 64,
        num_layers: int = 3,
        activation: str = "silu",
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        arch: str = "modified_mlp",
        net_kwargs: dict[str, Any] | None = None,
        use_depleted_dp: bool = False,
    ) -> None:
        if use_depleted_dp and dim not in (2, 4):
            raise ValueError("use_depleted_dp supports only 2D and 4D")
        super().__init__(
            dim, contract, market_params, mortality_params, bounds, hidden_dim, num_layers, device
        )
        self.activation = activation
        self.arch = arch
        self.net_kwargs = copy.deepcopy(net_kwargs) if net_kwargs else {}
        self.use_depleted_dp = use_depleted_dp
        self.depleted_dp = (
            _plain_depleted_dp(dim, self.contract, self.market_params, self.bounds, self.device, 24)
            if use_depleted_dp else None
        )
        self.dtype = dtype
        c = self.contract
        box = [(0.0, c.dt)] + [self._range(name) for name in ("w", "a", *self.factors)]
        low, high = zip(*box)
        self.period_nets = nn.ModuleDict()  # replaces the networks of the base class
        for k in range(1, c.n_periods + 1):
            self.period_nets[str(k)] = FLPeriodNet.create(
                dim,
                slope=self.slopes[k],
                alpha=c.fee_rate,
                low=low,
                high=high,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                activation=activation,
                arch=arch,
                use_put_baseline=k == c.n_periods,
                bs_r=self.market_params.r if dim == 2 else 0.0,
                bs_sigma=self.market_params.sigma if dim == 2 else 0.0,
                g_step=c.g_step,
                kappa=c.surrender_penalty,
                dt=c.dt,
                dtype=dtype,
                **self.net_kwargs,
            )
        self.period_nets.to(self.device)

    # ------------------------------------------------------------- PDE operator

    @property
    def _pde_dims(self) -> list[int]:
        """Columns of ``x`` the generator differentiates: ``w`` and ``z``, but not ``a``."""
        return [1, *range(3, self.dim + 1)]

    def _operator(self, k: int, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``(A, drift, r + lam)`` of the pricing PDE at rows ``x``, as in ``pde_ops``."""
        alpha, w = self.contract.fee_rate, x[:, 1]
        t = k * self.contract.dt - x[:, 0]
        if self.dim == 2:
            p = self.market_params
            A = (p.sigma**2 * w.square())[:, None, None]
            return A, ((p.r - alpha) * w)[:, None], torch.full_like(w, p.r + p.mortality_rate)

        p = self.market_params
        v, r = x[:, 3], x[:, 4]
        vol = v.clamp(min=0.0).sqrt()
        n_factors = self.dim - 1
        A = x.new_zeros(x.shape[0], n_factors, n_factors)
        A[:, 0, 0] = v * w.square()
        A[:, 1, 1] = p.xi**2 * v
        A[:, 2, 2] = p.sigma_r**2
        A[:, 0, 1] = A[:, 1, 0] = p.rho_sv * p.xi * v * w
        A[:, 0, 2] = A[:, 2, 0] = p.rho_sr * p.sigma_r * vol * w
        A[:, 1, 2] = A[:, 2, 1] = p.rho_vr * p.xi * p.sigma_r * vol
        drift = [(r - alpha) * w, p.kappa_v * (p.theta_v - v), p.kappa_r * (p.theta_r - r)]
        if self.dim == 5:
            q, mu = self.mortality_params, x[:, 5]
            A[:, 3, 3] = q.sigma_mu**2 * mu
            drift.append(q.kappa_mu * (q.theta_mu(t) - mu))
            lam = mu
        elif p.mortality_age_x0 is not None:
            lam = gompertz_mortality(t, p.mortality_age_x0)
        else:
            lam = torch.zeros_like(w)
        return A, torch.stack(drift, dim=1), r + lam

    def _pde_rows(self, k: int, x: Tensor) -> _Rows:  # type: ignore[override]
        A, drift, kill = self._operator(k, x)
        source = self._residual(k, self.period_nets[str(k)].baseline, x, False)[0][:, 0]
        return _Rows(x, A, drift, kill, source, self._time_root_weight(x))

    def _time_root_weight(self, x: Tensor) -> Tensor:
        tau = x[:, 0]
        return (tau / (tau + _TAU_WEIGHT * self.contract.dt)).sqrt()

    def _pde_residual(self, k: int, rows: _Rows) -> Tensor:
        """``V_tau - L V`` of period ``k``, shape ``(N,)``, from one forward pass."""
        net = self.period_nets[str(k)]
        d = fl.forward_operator(
            net.correction_from_x, rows.x, A=rows.A, drift=rows.drift, dims=self._pde_dims, grad=True
        )
        return d.grad[:, 0, 0] - d.lap[:, 0] + rows.kill * d.value[:, 0] + rows.source

    def _w_operator(self, k: int, x: Tensor, coef: float, grad: bool) -> fl.Derivatives:
        """Forward pass with ``lap = 0.5 * coef * R_ww``."""
        A = torch.tensor([coef], dtype=x.dtype, device=x.device)
        net = self.period_nets[str(k)]
        return fl.forward_operator(net.correction_from_x, x, A=A, dims=[1], grad=grad)

    # ------------------------------------------------------------ training data

    def _sample_states(self, n: int, seed: int, reserved: int = 0) -> Tensor:  # type: ignore[override]
        """``n`` scrambled Sobol rows ``(tau, w, a, *z)``, denser where the solution bends."""
        engine = torch.quasirandom.SobolEngine(self.dim + 4, scramble=True, seed=seed)
        u = engine.draw(n, dtype=torch.float64).to(self.device)
        u_tau, u_w, u_a, pick_tau, pick_a, pick_w, *u_z = u.unbind(1)
        c = self.contract
        w_lo, w_hi = self._range("w")
        a_lo, a_hi = self._range("a")

        # Retain uniform time coverage while resolving the short-time diffusion layer.
        u_tau = torch.where(pick_tau < 0.4, u_tau.pow(3), u_tau)
        tau = c.dt * (_TAU_MIN + (1.0 - _TAU_MIN) * u_tau)

        # a: uniform with atoms at the edges a = 0 and a = 1, plus 15% in [0, 2G]
        a = a_lo + (a_hi - a_lo) * (1.15 * u_a - 0.05).clamp(0.0, 1.0)
        a = torch.where(pick_a < 0.15, (a_lo + 2.0 * c.g_step * u_a).clamp(max=a_hi), a)

        # 35% global, 25% low wealth, 20% each around K(a) and the diagonal.
        # Diffusive width shrinks like sqrt(tau), with a floor for shifted kinks.
        strike = a - c.surrender_penalty * (a - c.g_step).clamp(min=0.0)
        normal = math.sqrt(2.0) * torch.erfinv((2.0 * u_w - 1.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        width = 0.025 + 0.25 * a * tau.sqrt()
        near_kink = torch.where(pick_w < 0.20, strike, a) + width * normal
        low_hi = min(w_hi, max(w_lo, 0.6))
        w = w_lo + torch.where(pick_w < 0.65, (low_hi - w_lo) * u_w, (w_hi - w_lo) * u_w)
        w = torch.where(pick_w < 0.40, near_kink, w).clamp(w_lo, w_hi)

        z = [lo + (hi - lo) * s for s, (lo, hi) in zip(u_z, map(self._range, self.factors))]
        x = torch.stack([tau, w, a, *z], dim=1).to(self.dtype)
        if reserved:
            # Use the original uniform coordinates, before kink/edge sampling.
            center = [c.w0, c.a0_norm]
            if self.dim >= 4:
                center.extend([self.market_params.v0, self.market_params.r0])
            if self.dim == 5:
                center.append(self.mortality_params.mu0)
            net = self.period_nets["1"]
            radius = x.new_tensor([0.15, 0.15] + [0.015] * len(z))
            uniform = torch.cat((u[:reserved, 1:3], u[:reserved, 6:]), dim=1)
            # Rescale to the part of the neighborhood inside the box. Clamping the draws would
            # put half of them on a = 1 and a quarter on mu = mu_min.
            low, high = net.x_low[1:], net.x_high[1:]
            center = torch.minimum(torch.maximum(x.new_tensor(center), low), high)
            local = torch.lerp(torch.maximum(center - radius, low),
                               torch.minimum(center + radius, high), uniform.to(x.dtype))
            x[:reserved, 1:] = local
        return x

    @torch.no_grad()
    def _terminal_rows(
        self, k: int, n: int, n_gamma: int, seed: int, refine_steps: int = 0,
        solver: str = "auto", geodesic: bool = False, reserved: int = 0,
        reachable_fraction: float = 0.0,
    ) -> tuple[Tensor, Tensor]:
        """Rows at ``tau = 0`` and the values left there for the correction."""
        _check_lm_options(refine_steps, solver)
        x = self._sample_states(n, seed, reserved)
        x[:, 0] = 0.0
        if reachable_fraction:
            self._anchor_reachable(k, x, reachable_fraction, seed)
        return x, self._terminal_target(k, x, n_gamma, refine_steps)

    def _terminal_target(self, k: int, x: Tensor, n_gamma: int, refine_steps: int) -> Tensor:
        net, c = self.period_nets[str(k)], self.contract
        w, a, *z = x[:, 1:].unbind(1)
        if k == c.n_periods:
            value = terminal_payoff(w, a, c.g_step, c.surrender_penalty)
        elif refine_steps or self.use_depleted_dp:
            value, _, _ = self._impulse_with_refinement(
                k, w, a, dict(zip(self.factors, z)), n_gamma, refine_steps
            )
        else:
            value, _, _ = apply_impulse_operator(
                self._continuation(k), w, a, c, *z, n_gamma=n_gamma, chunk_size=262144
            )
        return value - net.baseline(*x.unbind(1))[:, 0]

    def _sample_shape_states(self, k: int, n: int, seed: int, tau_min: float = _SHAPE_TAU[0]) -> Tensor:
        """``n`` rows for the shape penalty, by the shares in ``_SHAPE_SHARES``.

        Half covers the state box with scrambled Sobol points, of which half (25% of all rows)
        lie in the boundary layer ``0.005 dt <= tau <= 0.05 dt``. The rest goes to the depleted
        corner, to wealth near ``a``, the net guarantee and ``G``, and to states that
        a contract started at inception can reach. ``tau`` spans ``[0.005 dt, dt]`` there.
        """
        net, c = self.period_nets[str(k)], self.contract
        low, high = net.x_low.double(), net.x_high.double()
        edges = [round(n * sum(_SHAPE_SHARES[:i])) for i in range(1, len(_SHAPE_SHARES))]
        sizes = [b - a for a, b in zip([0, *edges], [*edges, n])]
        blocks = []
        for group, size in enumerate(sizes):
            if not size:
                continue
            engine = torch.quasirandom.SobolEngine(self.dim + 2, scramble=True, seed=seed + 1_000_003 * group)
            u = engine.draw(size, dtype=torch.float64).to(low)
            u, pick = u[:, :-1], u[:, -1]
            lo, hi = low.clone(), high.clone()
            lo[0], hi[0] = tau_min * c.dt, (_SHAPE_TAU[1] if group == 0 else 1.0) * c.dt
            if group == 2:
                for col, edge in enumerate(_SHAPE_CORNER, start=1):
                    if edge > lo[col]:
                        hi[col] = min(edge, float(hi[col]))
            x = torch.lerp(lo, hi, u)
            if group == 3:
                tau, a = x[:, 0], x[:, 2]
                strike = a - c.surrender_penalty * (a - c.g_step).clamp(min=0.0)
                center = torch.where(pick < 1 / 3, a, torch.where(pick < 2 / 3, strike, c.g_step))
                width = 0.025 + 0.25 * center * tau.sqrt()
                x[:, 1] = _truncated_normal(u[:, 1], center, width, lo[1], hi[1])
            elif group == 4:
                self._reachable(k, x, u, pick)
            blocks.append(x)
        return torch.cat(blocks).to(net.x_low)

    def _reachable(self, k: int, x: Tensor, u: Tensor, pick: Tensor) -> None:
        """Replace the states of ``x`` by ones a contract reaches at ``t = k dt - tau``.

        A random part ``pick`` of the guaranteed withdrawals so far is taken from both accounts;
        the fund is lognormal, the factors have their mean-reverting Gaussian moments. All laws
        are truncated to the training box.
        """
        c, p, net = self.contract, self.market_params, self.period_nets[str(k)]
        low, high = net.x_low.double(), net.x_high.double()
        t = k * c.dt - x[:, 0]
        a0 = min(max(c.a0_norm, float(low[2])), float(high[2]))
        taken = pick * min((k - 1) * c.g_step, a0 - float(low[2]))
        x[:, 2] = a0 - taken
        rate, vol = (p.r, p.sigma) if self.dim == 2 else (p.r0, math.sqrt(p.v0))
        std = (vol * t.sqrt()).clamp(min=0.05)
        mean = math.log(c.w0) + (rate - c.fee_rate) * t - 0.5 * std.square()
        # Truncate the fund before withdrawals such that wealth after them is in the box.
        fund = _truncated_normal(u[:, 1], mean, std, (low[1] + taken).log(), (high[1] + taken).log())
        x[:, 1] = (fund.exp() - taken).clamp(low[1], high[1])
        if self.dim == 2:
            return
        laws = [(p.v0, p.kappa_v, p.theta_v, p.xi * math.sqrt(max(p.v0, p.theta_v))),
                (p.r0, p.kappa_r, p.theta_r, p.sigma_r)]
        if self.dim == 5:
            q = self.mortality_params
            theta = q.theta_mu(t)
            laws.append((q.mu0, q.kappa_mu, theta, q.sigma_mu * theta.sqrt()))
        for col, (start, speed, target, sigma) in enumerate(laws, start=3):
            speed = max(speed, 1e-8)
            mean = target + (start - target) * torch.exp(-speed * t)
            std = sigma * (-torch.expm1(-2.0 * speed * t) / (2.0 * speed)).sqrt()
            std = std.clamp(min=float(0.01 * (high[col] - low[col])))
            x[:, col] = _truncated_normal(u[:, col], mean, std, low[col], high[col])

    def _anchor_reachable(self, k: int, x: Tensor, fraction: float, seed: int) -> None:
        """Use the actual row time, including tau=0 at the anniversary, for the fund law."""
        n = round(fraction * len(x))
        if n:
            engine = torch.quasirandom.SobolEngine(self.dim + 2, scramble=True, seed=seed + 5_000_000)
            u = engine.draw(n, dtype=torch.float64).to(x.device)
            self._reachable(k, x[:n], u[:, :-1], u[:, -1])

    def _make_pool(
        self, k: int, n_pde: int, n_term: int, n_bc: int, n_gamma: int, seed: int,
        refine_steps: int = 0, inception_fraction: float = 0.0,
        n_no_arb: int | None = None, no_arb_margin: float = 0.0, no_arb_beta: float | None = None,
        reachable_fraction: float = 0.0, shape_tau_min: float = _SHAPE_TAU[0],
    ) -> _Pool:
        protected = inception_fraction + reachable_fraction
        ni, nt = round(protected * n_pde), round(protected * n_term)
        interior = self._sample_states(n_pde, seed, ni)
        shape_x = self._sample_shape_states(k, n_no_arb, seed + 9, shape_tau_min) if n_no_arb else None
        w0, wmax, a0, zero = (self._sample_states(n_bc, seed + i) for i in range(1, 5))
        w0[:, 1] = self.bounds.w_min
        wmax[:, 1] = self.bounds.w_max
        a0[:, 2] = 0.0
        zero[:, 1:3] = 0.0
        if reachable_fraction:
            self._anchor_reachable(k, interior, reachable_fraction, seed)
        term, term_target = self._terminal_rows(
            k, n_term, n_gamma, seed + 5, refine_steps, reserved=nt, reachable_fraction=reachable_fraction
        )
        _, _, base_grads = self._residual(k, self.period_nets[str(k)].baseline, wmax, False)
        return _Pool(
            interior=self._pde_rows(k, interior),
            w0=self._pde_rows(k, w0),
            wmax=wmax,
            wmax_source=base_grads["V_ww"][:, 0],
            term=term,
            term_target=term_target,
            a0=a0,
            zero=zero,
            impulse_options=(n_gamma, refine_steps),
            reserved=(ni, nt),
            shape_x=shape_x,
            shape_root_weight=self._time_root_weight(shape_x) if shape_x is not None else None,
            no_arb_margin=no_arb_margin,
            no_arb_beta=no_arb_beta,
            shape_tau_min=shape_tau_min,
        )

    @torch.no_grad()
    def _adapt_pool(
        self, k: int, pool: _Pool, seed: int, n_gamma: int = 41, refine_steps: int = 0,
    ) -> _Pool:
        """Refresh interior, anniversary and shape rows by their respective residuals."""
        ni, keep = pool.reserved
        n = len(pool.interior.x) - ni
        gen = torch.Generator(device=self.device).manual_seed(seed)
        if n:
            rows = self._pde_rows(k, self._sample_states(_RAD_CANDIDATES * n, seed))
            size = (rows.root_weight * self._pde_residual(k, rows)).abs()
            density = size / size.mean().clamp(min=torch.finfo(size.dtype).tiny) + 1.0
            chosen = torch.multinomial(density, n, generator=gen)
            fresh = rows[chosen]
            if ni:
                fresh = _Rows(*(torch.cat((getattr(pool.interior, key)[:ni], getattr(fresh, key)))
                                for key in _Rows.__dataclass_fields__))
            pool = replace(pool, interior=fresh)
        if k < self.contract.n_periods:
            nt = len(pool.term) - keep
            reuse = pool.impulse_options == (n_gamma, refine_steps)
            if not reuse:
                # Reprice even the reserved prefix when withdrawal settings change.
                target = self._terminal_target(k, pool.term, n_gamma, refine_steps)
                pool = replace(pool, term_target=target, impulse_options=(n_gamma, refine_steps))
            if nt:
                term, target = self._terminal_rows(k, nt if reuse else 2 * nt, n_gamma, seed + 5, refine_steps)
                if reuse:
                    term = torch.cat((pool.term[keep:], term))
                    target = torch.cat((pool.term_target[keep:], target))
                gen.manual_seed(seed + 5)
                error = (self.period_nets[str(k)].correction_from_x(term)[:, 0] - target).abs()
                ids = torch.multinomial(error + error.mean() + 1e-15, nt, generator=gen)
                pool = replace(pool, term=torch.cat((pool.term[:keep], term[ids])),
                               term_target=torch.cat((pool.term_target[:keep], target[ids])))
        if pool.shape_x is not None:
            pool = self._adapt_shape(k, pool, seed)
        return pool

    def _adapt_shape(self, k: int, pool: _Pool, seed: int) -> _Pool:
        """Active-set refresh of at most half the shape rows, balanced over the three Greeks.

        Violations are ranked separately for delta, Gamma (with its time weight) and V_a, so an
        extreme Gamma cannot take the rows of the other two. A quarter of the rows that were
        active before, by selection or because they violate now, stay in the pool: a constraint
        that is dropped once satisfied tends to be violated again. The remaining rows are new
        draws of :meth:`_sample_shape_states`.
        """
        n = len(pool.shape_x)
        cand = self._sample_shape_states(k, _RAD_CANDIDATES * n, seed + 19, pool.shape_tau_min)
        x = torch.cat((cand, pool.shape_x))
        v = self._no_arb(k, x, margin=pool.no_arb_margin, beta=None)
        scores = torch.stack([v["no_arb_delta"], v["no_arb_gamma"] * self._time_root_weight(x), v["no_arb_va"]])
        new, old = scores.nan_to_num(nan=0.0).split((len(cand), n), dim=1)
        active = (old > 0).any(0)
        active[: pool.shape_active] = True
        rows = active.nonzero()[:, 0]
        n_keep = min(n // 2, math.ceil(_SHAPE_RETAIN * len(rows)))
        kept = rows[_balanced_worst(old[:, rows], n_keep)]
        n_new = min(n // 2 - n_keep, int((new > 0).any(0).sum()))
        chosen = _balanced_worst(new, n_new)
        fresh = self._sample_shape_states(k, n - n_keep - n_new, seed + 29, pool.shape_tau_min)
        shape_x = torch.cat((pool.shape_x[kept], cand[chosen], fresh))
        return replace(pool, shape_x=shape_x, shape_root_weight=self._time_root_weight(shape_x),
                       shape_active=n_keep + n_new)

    # ----------------------------------------------------------------- training

    def _no_arb(
        self, k: int, x: Tensor, margin: float = 0.0, beta: float | None = None,
    ) -> dict[str, Tensor]:
        """Separate hinge residuals share one jet, preserving point order in each block."""
        d = self._w_operator(k, x, 2.0, grad=True)
        base = self.period_nets[str(k)].baseline_greeks(*x.unbind(1), include_a=True)

        def hinge(slope: Tensor) -> Tensor:
            gap = margin - slope
            return gap.relu() if beta is None else nn.functional.softplus(gap, beta=beta)

        return {
            "no_arb_delta": hinge(d.grad[:, 0, 1] + base["delta"][:, 0]),
            "no_arb_gamma": hinge(d.lap[:, 0] + base["gamma"][:, 0]),
            "no_arb_va": hinge(d.grad[:, 0, 2] + base["V_a"][:, 0]),
        }

    def _errors(self, k: int, pool: _Pool, no_arb: bool = False) -> dict[str, Tensor]:
        """Unweighted residual blocks, each of shape (n_block,)."""
        net = self.period_nets[str(k)]
        out = {name: self._pde_residual(k, getattr(pool, name)) for name in ("interior", "w0")}
        out["wmax"] = self._w_operator(k, pool.wmax, 2.0, grad=False).lap[:, 0] + pool.wmax_source
        out["terminal"] = net.correction_from_x(pool.term)[:, 0] - pool.term_target
        if self.has_mortality:
            # At a = 0 the value is 1-homogeneous in w, and so is the baseline: R = w R_w.
            d = self._w_operator(k, pool.a0, 0.0, grad=True)
            out["a0"] = d.value[:, 0] - pool.a0[:, 1] * d.grad[:, 0, 1]
        else:
            out["a0"] = net.correction_from_x(pool.a0)[:, 0]  # the linear baseline is exact
        out["zero"] = net.correction_from_x(pool.zero)[:, 0]
        if no_arb:
            x = pool.interior.x if pool.shape_x is None else pool.shape_x
            out.update(self._no_arb(k, x, pool.no_arb_margin, pool.no_arb_beta))
        return out

    @staticmethod
    def _weighted(errors: dict[str, Tensor], pool: _Pool, coef: dict[str, float]) -> dict[str, Tensor]:
        """Blocks whose summed mean squares are the training loss."""
        root = {"interior": pool.interior.root_weight, "w0": pool.w0.root_weight}
        root["no_arb_gamma"] = (pool.interior.root_weight if pool.shape_root_weight is None
                                else pool.shape_root_weight)
        return {name: math.sqrt(coef[name]) * root.get(name, 1.0) * e for name, e in errors.items()}

    @torch.no_grad()
    def _metrics(  # type: ignore[override]
        self, k: int, pool: _Pool, coef: dict[str, float]
    ) -> dict[str, float]:
        """Weighted loss and the unweighted RMSE of every block.

        ``bc_rmse`` pools the blocks ``w0``, ``wmax``, ``a0`` and ``zero``. The shape blocks
        (``no_arb_*_rmse``) are the hinge violations of each Greek, if they are trained.
        """
        errors = self._errors(k, pool, "no_arb_delta" in coef)
        loss = sum(b.square().mean() for b in self._weighted(errors, pool, coef).values())
        names = {"interior": "pde_rmse", "terminal": "term_rmse"}
        out = {names.get(name, name + "_rmse"): e.square().mean().sqrt() for name, e in errors.items()}
        out["term_mean"] = errors["terminal"].mean()
        out["pde_mean"] = errors["interior"].mean()
        out["bc_rmse"] = torch.cat([errors[name] for name in ("w0", "wmax", "a0", "zero")]).square().mean().sqrt()
        return dict(zip(("loss", *out), torch.stack([loss, *out.values()]).tolist()))

    @staticmethod
    def _optimizer(
        net: nn.Module, scaling: str = "marquardt", jacobian: str = "layerwise",
        solver: str = "auto", geodesic: bool = False,
    ) -> fl.LevenbergMarquardt:
        return fl.LevenbergMarquardt(
            net,
            damping="auto",
            scaling=scaling,
            solver=solver,
            geodesic=geodesic,
            jacobian=jacobian,
            solve_dtype=torch.float64,
        )

    def fit(  # type: ignore[override]
        self,
        first_period_steps: int = 45,
        warm_period_steps: int = 25,
        n_pde: int = 2048,
        n_term: int = 1536,
        n_bc: int = 256,
        w_term: float = 25.0,
        w_w0: float = 2.0,
        w_wmax: float = 1.0,
        w_a0: float = 10.0,
        w_zero: float = 20.0,
        n_gamma: int = 41,
        use_rad: bool = True,
        use_ntk_balance: bool = False,
        log_every: int = 10,
        seed: int = 2026,
        scaling: str = "marquardt",
        w_no_arb: float = 0.0,
        refine_steps: int = 0,
        solver: str = "auto",
        geodesic: bool = False,
        inception_fraction: float = 0.0,
        n_rad_passes: int = 2,
        n_no_arb: int | None = None,
        no_arb_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        no_arb_margin: float = 0.0,
        no_arb_beta: float | None = None,
        reachable_fraction: float = 0.0,
        shape_tau_min: float = _SHAPE_TAU[0],
    ) -> dict[str, Any]:
        """Train all periods backward from ``k = M`` to ``1`` by Levenberg-Marquardt.

        By default each period takes 60% of its steps on a first pool and the rest on a second.
        The loss on held-out points is evaluated every 5 steps and at the end of each pass. The
        best weights so far are kept together with the optimizer state they had, and both are
        restored before the next pool is built. A period never ends worse than it started. Periods ``M`` and ``M - 1``
        start from fresh weights, earlier ones from their successor.

        Args:
            first_period_steps, warm_period_steps: LM steps of fresh and warm-started periods.
            n_pde, n_term, n_bc: interior points, points at ``tau = 0``, and points for each
                of ``w = 0``, ``w = w_max``, ``a = 0`` and ``w = a = 0``.
            w_term, w_w0, w_wmax, w_a0, w_zero: loss weights relative to the interior PDE.
            w_no_arb: weight for squared negative parts of delta, gamma and V_a.
                Zero skips the extra forward operator entirely.
            inception_fraction: fraction of interior and terminal rows protected from RAD.
            reachable_fraction: additional protected share drawn from the approximate
                period-specific fund and factor laws of _reachable. Zero preserves sampling.
            shape_tau_min: lower time limit in units of dt (up to 0.05), for isolating
                short-time shape sensitivity. This does not recreate historical RAD rules.
            n_rad_passes: two or three pools sharing the same LM step budget.
            n_no_arb: number of shape states, default min(n_pde, 512). They include the
                boundary layer 0.005 * dt <= tau <= 0.05 * dt and the depleted corner.
                Only the Gamma penalty shares the PDE time weight.
            no_arb_weights: relative squared loss weights for delta, gamma and V_a.
            no_arb_margin: minimum desired slope or curvature.
            no_arb_beta: positive softplus sharpness, or None for the squared ReLU loss.
            n_gamma: withdrawal candidates in the impulse operator.
            refine_steps: golden-section iterations around the best grid withdrawal.
            solver: auto, woodbury or cg. Auto uses the actual training row count.
            geodesic: enable LM geodesic acceleration.
            use_rad: choose interior and anniversary points by residual size and up to
                half the shape points by violation size, balanced over the three Greeks.
                Otherwise use fresh Sobol sets.
            use_ntk_balance: multiply the loss weights by :func:`fltorch.balance_blocks`,
                recomputed at the start of each pass. Held-out losses keep the plain weights.
            log_every: print and log interval in steps; ``<= 0`` disables printing.
            seed: seeds initialization and sampling.
            scaling: damping metric of :class:`fltorch.LevenbergMarquardt`. With the default
                64 x 3 network ``"identity"`` converged much faster than ``"marquardt"``: the
                small initial output weights make most of ``diag(J^T J)`` tiny, and the damping
                then starts near 1e4 and stalls around 1.

        Returns:
            The dictionary of :meth:`BackwardQVIPINN.fit` with ``max_`` / ``mean_`` of
            ``pde_rmse`` and ``term_rmse`` and ``n_periods``; also stored in ``self.history``.
            Periods also report ``jacobian``, the Jacobian mode that was used (``None`` if the
            period was not trained), ``best_step``, the LM step whose weights were kept (0 for
            the initial ones), and ``validation``, the held-out RMSE of every loss block there.
        """
        _check_lm_options(refine_steps, solver)
        if min(first_period_steps, warm_period_steps, n_pde, n_term, n_bc) < 1:
            raise ValueError("step counts and point counts must be positive")
        if not math.isfinite(w_no_arb) or w_no_arb < 0:
            raise ValueError("w_no_arb must be finite and nonnegative")
        if not 0 <= inception_fraction <= 1:
            raise ValueError("inception_fraction must be in [0, 1]")
        if not 0 <= reachable_fraction <= 1 or inception_fraction + reachable_fraction > 1:
            raise ValueError("reachable_fraction must be nonnegative and protected shares sum to at most 1")
        if not 0 < shape_tau_min <= _SHAPE_TAU[1]:
            raise ValueError("shape_tau_min must be in (0, 0.05]")
        if not isinstance(n_rad_passes, int) or n_rad_passes not in (2, 3):
            raise ValueError("n_rad_passes must be 2 or 3")
        if n_no_arb is not None and (not isinstance(n_no_arb, int) or n_no_arb < 1):
            raise ValueError("n_no_arb must be a positive integer")
        if len(no_arb_weights) != 3 or any(not math.isfinite(w) or w < 0 for w in no_arb_weights):
            raise ValueError("expected three finite nonnegative no_arb_weights")
        if not math.isfinite(no_arb_margin) or no_arb_margin < 0:
            raise ValueError("no_arb_margin must be finite and nonnegative")
        if no_arb_beta is not None and (not math.isfinite(no_arb_beta) or no_arb_beta <= 0):
            raise ValueError("no_arb_beta must be finite and positive")
        set_seed(seed)
        coef = {
            "interior": 1.0,
            "w0": w_w0,
            "wmax": w_wmax,
            "terminal": w_term,
            "a0": w_a0,
            "zero": w_zero,
        }
        if w_no_arb:
            for name, weight in zip(("delta", "gamma", "va"), no_arb_weights):
                coef["no_arb_" + name] = w_no_arb * weight
            if n_no_arb is None:
                n_no_arb = min(n_pde, 512)
        else:
            n_no_arb = None
        m = self.contract.n_periods
        sizes = (n_pde, n_term, n_bc, n_gamma)
        periods: dict[int, dict[str, Any]] = {}
        start = time.perf_counter()

        for k in range(m, 0, -1):
            period_start = time.perf_counter()
            period_seed = 1000 * seed + 100 * k
            net = self.period_nets[str(k)]
            fresh = k >= m - 1
            if fresh:
                net.reset_parameters()
            else:
                net.net.load_state_dict(self.period_nets[str(k + 1)].net.state_dict())
            net.requires_grad_(True)

            held_out = self._make_pool(k, 2 * n_pde, 2 * n_term, n_bc, n_gamma, period_seed + 50,
                                       refine_steps, inception_fraction, n_no_arb, no_arb_margin, no_arb_beta,
                                       reachable_fraction, shape_tau_min)
            before = self._metrics(k, held_out, coef)
            exact = k == m and max(before["pde_rmse"], before["term_rmse"]) < _EXACT_RMSE
            steps, log, jacobian, best_step = 0, [], None, 0
            if not exact:
                budget = first_period_steps if fresh else warm_period_steps
                steps, log, jacobian, best_step = self._run_lm(
                    k, held_out, before["loss"], budget, sizes, coef, use_rad, use_ntk_balance,
                    log_every, period_seed, scaling, refine_steps, solver, geodesic,
                    inception_fraction, n_rad_passes, reachable_fraction,
                )  # fmt: skip
            after = self._metrics(k, held_out, coef)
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
                "jacobian": jacobian,
                "best_step": best_step,
                "validation": {name: x for name, x in after.items() if name != "loss"},
            }
            if log_every > 0:
                print(
                    f"[{self.dim}D FL-QVI-PINN] period {k:2d}/{m}: {steps} LM steps, "
                    f"val loss {before['loss']:.2e} -> {after['loss']:.2e}, "
                    f"pde rmse {after['pde_rmse']:.2e}, terminal rmse {after['term_rmse']:.2e}, "
                    f"{periods[k]['elapsed_sec']:.1f}s",
                    flush=True,
                )

        pde_rmse, term_rmse = ([p[key] for p in periods.values()] for key in ("pde_rmse", "term_rmse"))
        self.history = {
            "periods": periods,
            "total_elapsed_sec": time.perf_counter() - start,
            "price_at_inception": self.price_at_inception(),
            "max_pde_rmse": max(pde_rmse),
            "max_term_rmse": max(term_rmse),
            "mean_pde_rmse": sum(pde_rmse) / m,
            "mean_term_rmse": sum(term_rmse) / m,
            "n_periods": m,
        }
        return self.history

    def _run_lm(
        self,
        k: int,
        held_out: _Pool,
        best_loss: float,
        budget: int,
        sizes: tuple[int, int, int, int],
        coef: dict[str, float],
        use_rad: bool,
        use_ntk_balance: bool,
        log_every: int,
        seed: int,
        scaling: str,
        refine_steps: int = 0,
        solver: str = "auto",
        geodesic: bool = False,
        inception_fraction: float = 0.0,
        n_rad_passes: int = 2,
        reachable_fraction: float = 0.0,
    ) -> tuple[int, list[dict[str, float]], str, int]:
        """LM passes that leave the best held-out weights in the network.

        Returns the number of steps, the validation log, the Jacobian mode and the best step.
        """
        net = self.period_nets[str(k)]
        n_pde, n_term, n_bc, n_gamma = sizes
        n_shape = None if held_out.shape_x is None else len(held_out.shape_x)
        rows = n_pde + n_term + 4 * n_bc
        if "no_arb_delta" in coef:
            rows += 3 * (n_shape or n_pde)
        opt = self._optimizer(net, scaling, solver=_lm_solver(net, rows, solver), geodesic=geodesic)

        def snapshot() -> tuple[dict[str, Tensor], Any]:
            return {name: x.clone() for name, x in net.state_dict().items()}, _optimizer_state(opt)

        best, best_step = snapshot(), 0
        pass_1 = math.ceil(_PASS_1_SHARE * budget)
        done, log = 0, []

        passes = (pass_1, budget - pass_1)
        if n_rad_passes == 3:
            first = max(1, budget // 2)
            second = (budget - first + 1) // 2
            passes = (first, second, budget - first - second)
        for number, pass_steps in enumerate(passes):
            if pass_steps == 0:
                continue
            key = seed + 10 * number
            if number and use_rad:
                pool = self._adapt_pool(k, pool, key, n_gamma, refine_steps)
            else:
                pool = self._make_pool(k, *sizes, key, refine_steps, inception_fraction,
                                       n_shape, held_out.no_arb_margin, held_out.no_arb_beta,
                                       reachable_fraction, held_out.shape_tau_min)
            if number:
                opt.resampled()

            def residuals() -> dict[str, Tensor]:
                return self._weighted(self._errors(k, pool, "no_arb_delta" in coef), pool, train_coef)

            train_coef = coef
            if use_ntk_balance:
                balance = fl.balance_blocks(net, residuals)
                train_coef = {name: coef[name] * balance[name] for name in coef}

            rejected = 0
            for i in range(pass_steps):
                info = opt.step(residuals)
                done += 1
                rejected = 0 if info.accepted else rejected + 1
                stop = _stop_lm(info, rejected)
                last = stop or i == pass_steps - 1
                due = done % _VALIDATE_EVERY == 0 or (log_every > 0 and done % log_every == 0)
                if done == 1 or last or due:
                    metrics = self._metrics(k, held_out, coef)
                    log.append(
                        {"step": done, **metrics, "train_loss": info.loss, "damping": info.damping}
                    )
                    if metrics["loss"] < best_loss:
                        best_loss, best, best_step = metrics["loss"], snapshot(), done
                if stop:
                    break

            # The damping belongs to the weights it was adapted to, so both go back together.
            net.load_state_dict(best[0])
            if best[1] is not None:
                opt.load_state_dict(copy.deepcopy(best[1]))
        return done, log, opt.jacobian, best_step

    # ---------------------------------------------------------------- inference

    @torch.no_grad()
    def anniversary_residuals(
        self, paths: dict[str, Any], n_gamma: int = 41, refine_steps: int = 0,
    ) -> tuple[Tensor, Tensor]:
        """Discounted signed jump errors and their depleted-account component.

        Pass a batch from simulate_paths for this contract. Each result has shape
        (M-1, paths). Sum over anniversaries then average over paths for the signed
        contribution in price units. Error is V_minus minus cash and continuation
        under this model's policy. Surrender and exhaustion stop subsequent errors.
        The same market draws can be reused across models.
        """
        c = self.contract
        ratio = paths["w_ratio"].to(device=self.device, dtype=self.dtype)
        discount = paths["cum_discount_survival"].to(ratio)
        if ratio.ndim != 2 or len(ratio) != c.n_periods or discount.shape != ratio.shape:
            raise ValueError("expected one wealth ratio and cumulative discount per period and path")
        w, a = torch.full_like(ratio[0], c.w0), torch.full_like(ratio[0], c.a0_norm)
        live = torch.ones_like(w, dtype=torch.bool)
        errors = torch.zeros_like(ratio[:-1])
        depleted = torch.zeros_like(errors)
        for i in range(c.n_periods - 1):
            w = w * ratio[i]
            z = {f: paths[f + "_end"][i].to(ratio) for f in self.factors}
            g, stop = self.policy_fn(i + 1, w, a, **z, n_gamma=n_gamma, refine_steps=refine_steps)
            before = self._value(i + 1, dict(tau=torch.zeros_like(w), w=w, a=a, **z))
            post = dict(tau=torch.full_like(w, c.dt), w=(w-g).clamp_min(0), a=(a-g).clamp_min(0), **z)
            target = torch.where(
                stop, surrender_payoff(w, a, c.g_step, c.surrender_penalty),
                withdrawal_cashflow(g, c.g_step, c.surrender_penalty) + self._value(i + 2, post),
            )
            errors[i] = torch.where(live, discount[i] * (before - target), 0.)
            depleted[i] = torch.where((w <= _EXHAUSTED_TOL) & (a > _EXHAUSTED_TOL), errors[i], 0.)
            w, a = post["w"], post["a"]
            live = live & ~stop & ~self._exhausted(post)
        return errors, depleted

    @torch.no_grad()
    def policy_fn(
        self, k: int, w: Any, a: Any, v: Any = None, r: Any = None, mu: Any = None,
        n_gamma: int = 41, refine_steps: int = 0,
    ) -> tuple[Any, Any]:
        """Optionally refine the best grid withdrawal by a local golden-section search."""
        if not isinstance(refine_steps, int) or refine_steps < 0:
            raise ValueError("refine_steps must be a nonnegative integer")
        k, c = int(k), self.contract
        if not (refine_steps or self.use_depleted_dp) or not 1 <= k < c.n_periods:
            return super().policy_fn(k, w, a, v, r, mu, n_gamma)
        x, restore = self._ingest(w=w, a=a, v=v, r=r, mu=mu)
        w, a = x.pop("w").clamp_min(0), x.pop("a").clamp_min(0)

        _, gamma, take = self._impulse_with_refinement(k, w, a, x, n_gamma, refine_steps)
        return restore(gamma), restore(take)

    def _impulse_with_refinement(
        self, k: int, w: Tensor, a: Tensor, x: dict[str, Tensor], n_gamma: int, refine_steps: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return the Bellman value, withdrawal and surrender flag on flat states."""
        c = self.contract

        def objective(g: Tensor) -> Tensor:
            # Both the initial grid and each subsequent trial have shape (batch, count).
            post = {key: val[:, None].expand_as(g).reshape(-1) for key, val in x.items()}
            post["tau"] = torch.full_like(g.reshape(-1), c.dt)
            post["w"] = (w[:, None] - g).clamp_min(0).reshape(-1)
            post["a"] = (a[:, None] - g).clamp_min(0).reshape(-1)
            return withdrawal_cashflow(g, c.g_step, c.surrender_penalty) + self._post_value(k, post).view_as(g)

        grid = build_candidate_withdrawals(w, a, c.g_step, n_grid=n_gamma)
        scores = objective(grid)
        if self.use_depleted_dp and c.g_step > 0:
            # Score only depleted actions here, without adding duplicate network evaluations.
            breaks = (a[:, None] - self.depleted_dp.breakpoints.to(a)).clamp_min(0)
            breaks = torch.where((breaks - c.g_step).abs() <= _TIE_TOL, c.g_step, breaks)
            breaks = torch.minimum(breaks, a[:, None])
            feasible = w[:, None] - breaks <= _EXHAUSTED_TOL
            remaining = a[:, None] - breaks
            rate = x["r"][:, None] if self.dim == 4 else None
            cont = self.depleted_dp.eval_continuation(k, remaining, rate)
            extra = withdrawal_cashflow(breaks, c.g_step, c.surrender_penalty)
            extra = extra + cont.masked_fill(remaining <= _EXHAUSTED_TOL, 0.)
            grid = torch.cat((grid, breaks.masked_fill(~feasible, 0.)), 1)
            scores = torch.cat((scores, extra.masked_fill(~feasible, -torch.inf)), 1)
        best, index = scores.max(dim=1, keepdim=True)
        gamma = grid.gather(1, index)
        if refine_steps:
            # Skip duplicate kink points, including repeated endpoints.
            lo = torch.where(grid < gamma, grid, 0.0).amax(dim=1, keepdim=True)
            hi = torch.where(grid > gamma, grid, a[:, None]).amin(dim=1, keepdim=True)
            ratio = (math.sqrt(5.0) - 1.0) / 2.0
            left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
            flt, frt = objective(torch.cat([left, right], 1)).chunk(2, dim=1)
            for step in range(refine_steps):
                go_right = frt > flt
                score = torch.maximum(flt, frt)
                gamma = torch.where(score > best, torch.where(go_right, right, left), gamma)
                best = torch.maximum(best, score)
                if step + 1 == refine_steps:
                    break
                lo, hi = torch.where(go_right, left, lo), torch.where(go_right, hi, right)
                trial = torch.where(go_right, lo + ratio * (hi - lo), hi - ratio * (hi - lo))
                value = objective(trial)
                left, right = torch.where(go_right, right, trial), torch.where(go_right, trial, left)
                flt, frt = torch.where(go_right, frt, value), torch.where(go_right, value, flt)

        surrender = surrender_payoff(w, a, c.g_step, c.surrender_penalty)
        take = (surrender > best[:, 0] + _TIE_TOL) & (w > 1e-6)
        return torch.maximum(best[:, 0], surrender), gamma[:, 0].masked_fill(take, 0.0), take

    def _split_time(self, t: Tensor, side: str = "plus") -> tuple[Tensor, Tensor]:
        """Period index and ``tau``; ``side`` decides to which period an anniversary belongs."""
        if side not in ("minus", "plus"):
            raise ValueError(f"side must be 'minus' or 'plus', got {side!r}")
        k, tau = super()._split_time(t)
        if side == "minus":
            c = self.contract
            at_start = (t - (k - 1) * c.dt).abs() <= 1e-6 * c.maturity
            before = at_start & (k > 1) & (k <= c.n_periods)
            k, tau = torch.where(before, k - 1, k), tau.masked_fill(before, 0.0)
        return k, tau

    def _tail(self, k: int, x: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Slope of the linear extension above ``w_max`` and distance beyond it.

        The 5D shape network uses its equity factor ``E`` at the projected factors. It is
        evaluated only on rows beyond ``w_max``; the slope elsewhere is the unused baseline.
        """
        slope, excess = super()._tail(k, x)
        net = self.period_nets[str(k)]
        if self.dim == 5 and hasattr(net, "equity_slope"):
            idx = (excess > 0.0).nonzero()[:, 0]
            if idx.numel():
                tau, _, _, *z = self._project(x)
                slope = slope.clone()
                slope[idx] = net.equity_slope(tau[idx], *(u[idx] for u in z)).to(slope)
        return slope, excess

    @staticmethod
    def _exhausted(x: dict[str, Tensor]) -> Tensor:
        return (x["w"] <= _EXHAUSTED_TOL) & (x["a"] <= _EXHAUSTED_TOL)

    def _value(self, k: int, x: dict[str, Tensor], chunk_size: int = 262144) -> Tensor:
        """``V`` of period ``k`` at flat states; exactly zero for an exhausted contract."""
        value = super()._value(k, x, chunk_size).masked_fill(self._exhausted(x), 0.0)
        if self.use_depleted_dp:
            rows = self._depleted_rows(x)
            rate = x["r"][rows] if self.dim == 4 else None
            value[rows] = self.depleted_dp.eval(k, x["tau"][rows], x["a"][rows], rate).to(value)
        return value

    @staticmethod
    def _depleted_rows(x: dict[str, Tensor]) -> Tensor:
        return ((x["w"] <= _EXHAUSTED_TOL) & (x["a"] > _EXHAUSTED_TOL)).nonzero()[:, 0]

    def _continuation(self, k: int) -> Callable[..., Tensor]:
        network = super()._continuation(k)
        if not self.use_depleted_dp:
            return network

        def continuation(w: Tensor, a: Tensor, *z: Tensor) -> Tensor:
            value = network(w, a, *z)
            depleted = w <= _EXHAUSTED_TOL
            rate = z[1][depleted] if self.dim == 4 else None
            exact = self.depleted_dp.eval_continuation(k, a[depleted], rate)
            value[depleted, 0] = exact.masked_fill(a[depleted] <= _EXHAUSTED_TOL, 0.).to(value)
            return value

        return continuation

    def _post_value(self, k: int, state: dict[str, Tensor]) -> Tensor:
        """Fast anniversary lookup, avoiding network calls for depleted candidates."""
        if not self.use_depleted_dp:
            return self._value(k + 1, state)
        value = torch.zeros_like(state["w"])
        live = (state["w"] > _EXHAUSTED_TOL).nonzero()[:, 0]
        if len(live):
            value[live] = super()._value(k + 1, {key: col[live] for key, col in state.items()})
        rows = self._depleted_rows(state)
        rate = state["r"][rows] if self.dim == 4 else None
        value[rows] = self.depleted_dp.eval_continuation(k, state["a"][rows], rate).to(value)
        return value

    def eval_value(
        self,
        t: Any,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        mu: Any = None,
        side: str = "minus",
    ) -> Any:
        """Normalized value at calendar time ``t`` (terminal payoff at ``t = T``).

        ``side`` matters only at interior anniversaries and defaults to ``"minus"`` here but to
        ``"plus"`` in :meth:`eval_value_and_greeks`; see the class docstring. Inputs
        broadcast and the output has their type. Missing ``v, r, mu`` default to their time-0
        values. Above ``w_max`` the value continues linearly with the slope of :meth:`_tail`;
        the other coordinates are projected onto the box. The value is exactly zero where both
        ``w`` and ``a`` are at most ``1e-7``.
        """
        x, restore = self._ingest(t=t, w=w, a=a, v=v, r=r, mu=mu)
        k, x["tau"] = self._split_time(x.pop("t"), side)
        c = self.contract
        out = terminal_payoff(x["w"], x["a"], c.g_step, c.surrender_penalty)
        for period in torch.unique(k).tolist():
            if period <= c.n_periods:
                rows = (k == period).nonzero()[:, 0]
                out[rows] = self._value(period, {name: col[rows] for name, col in x.items()})
        return restore(out)

    @torch.no_grad()
    def eval_value_and_greeks(  # type: ignore[override]
        self,
        t: Any,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        mu: Any = None,
        side: str = "plus",
        chunk_size: int = 65536,
        strict_finite: bool = False,
    ) -> dict[str, Any]:
        """Value and Greeks from one forward pass per chunk, without backpropagation.

        Returns ``{"V", "delta", "gamma", "vega_v", "rho", "mort_sens"}`` in normalized units
        (``vega_v`` with respect to the variance); entries that do not exist for ``dim`` are
        ``None``. At ``t = T`` they are the derivatives of the terminal payoff.

        ``side`` defaults to ``"plus"``, unlike in :meth:`eval_value`; see the class docstring.

        Outside the training box the Greeks are those of the function :meth:`eval_value`
        returns, which projects the state onto the box: the derivative in a coordinate that was
        strictly clamped is zero, except that wealth above ``w_max`` keeps the slope of the
        linear extension. Where that slope is the 5D equity factor ``E(tau, z)``, the factor
        Greeks above ``w_max`` include ``(w - w_max) dE/dz``. On the edge itself they are
        one-sided, from the inside. In exhausted states (``w`` and ``a`` at most ``1e-7``) only
        ``V`` is set to zero; the other entries are the one-sided derivatives of the network.

        Non-finite results raise ``ValueError`` if ``strict_finite``, else they are returned as
        they are with a ``RuntimeWarning``.
        """
        x, restore = self._ingest(t=t, w=w, a=a, v=v, r=r, mu=mu)
        k, x["tau"] = self._split_time(x.pop("t"), side)
        c = self.contract
        names = GREEK_NAMES[: self.dim + 1]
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
                projected = self._project(part)
                clamped = dict(zip(names[3:], (y != part[name] for name, y in zip(self.factors, projected[3:]))))
                below = part["w"] < projected[1]
                coords = [col.to(net.dtype) for col in projected]
                d = self._w_operator(period, torch.stack(coords, dim=1), 2.0, grad=True)
                partials = (d.value[:, 0], d.grad[:, 0, 1], d.lap[:, 0], *d.grad[:, 0, 3:].unbind(1))
                base = net.baseline_greeks(*coords)
                slope, excess = self._tail(period, part)
                beyond = excess > 0.0
                idx, tail_grad = beyond.nonzero()[:, 0], {}
                if self.dim == 5 and hasattr(net, "equity_slope_from_tz") and idx.numel():
                    # Forward mode again, so this also works under torch.inference_mode().
                    # ``dims`` may not be empty; with A = 0 it does not limit the gradient.
                    tz = torch.stack([y[idx] for y in (coords[0], *coords[3:])], dim=1)
                    e = fl.forward_operator(
                        net.equity_slope_from_tz, tz, A=tz.new_zeros(1, 1), dims=[0], grad=True
                    )
                    tail_grad = dict(zip(names[3:], e.grad[:, 0, 1:].unbind(1)))
                for name, partial in zip(names, partials):
                    col = (base[name][:, 0] + partial).to(slope.dtype)
                    if name == "V":
                        col = (col + slope * excess).masked_fill(self._exhausted(part), 0.0)
                    elif name == "delta":
                        col = torch.where(beyond, slope, col).masked_fill(below, 0.0)
                    elif name == "gamma":
                        col = col.masked_fill(beyond | below, 0.0)
                    else:
                        if name in tail_grad:
                            col[idx] += excess[idx] * tail_grad[name].to(col)
                        col = col.masked_fill(clamped[name], 0.0)
                    out[name][rows] = col
                if self.use_depleted_dp:
                    idx = self._depleted_rows(part)
                    rate = part["r"][idx] if self.dim == 4 else None
                    exact = self.depleted_dp.eval_with_grads(period, part["tau"][idx], part["a"][idx], rate)
                    ids = rows[idx]
                    # The boundary table supplies no right-hand wealth derivatives.
                    out["V"][ids] = exact["V"]
                    if self.dim == 4:
                        out["rho"][ids] = exact["V_r"]
                        out["vega_v"][ids] = 0.
        n_bad = int(sum((~torch.isfinite(col)).sum() for col in out.values()))
        if n_bad:
            message = f"{n_bad} non-finite entries in the value and Greeks"
            if strict_finite:
                raise ValueError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return {name: restore(out[name]) if name in out else None for name in GREEK_NAMES}

    # -------------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        """Write a self-contained checkpoint (parameters, weights, training history)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mortality = self.mortality_params
        checkpoint = {
            "kind": _CHECKPOINT_KIND,
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "activation": self.activation,
            "arch": self.arch,
            "net_kwargs": self.net_kwargs,
            "use_depleted_dp": self.use_depleted_dp,
            "dtype": str(self.dtype).removeprefix("torch."),
            "contract": self.contract.to_dict(),
            "market_params": self.market_params.to_dict(),
            "mortality_params": None if mortality is None else mortality.to_dict(),
            "bounds": self.bounds.to_dict(),
            "state_dict": self.period_nets.state_dict(),
            "history": self.history,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(
        cls, path: str | Path, device: torch.device | str | None = None,
        use_depleted_dp: bool | None = None,
    ) -> FLBackwardQVIPINN:
        """Rebuild a model written by :meth:`save` (tensors and plain containers only)."""
        device = get_device() if device is None else torch.device(device)
        ckpt = torch.load(path, map_location=device, weights_only=True)
        if ckpt.get("kind") != _CHECKPOINT_KIND:
            raise ValueError(f"{path} is not a {_CHECKPOINT_KIND} checkpoint")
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
            activation=ckpt["activation"],
            arch=ckpt.get("arch", "modified_mlp"),
            net_kwargs=ckpt.get("net_kwargs"),
            use_depleted_dp=ckpt.get("use_depleted_dp", False) if use_depleted_dp is None else use_depleted_dp,
            dtype=getattr(torch, ckpt["dtype"]),
            device=device,
        )
        model.period_nets.load_state_dict(ckpt["state_dict"])
        model.period_nets.requires_grad_(False)
        model.history = ckpt["history"]
        return model


__all__ = [
    "REGIME_EXCESS",
    "REGIME_GUARANTEED",
    "REGIME_HOLD",
    "REGIME_SURRENDER",
    "FLBackwardQVIPINN",
    "FLPeriodNet",
    "apply_impulse_operator",
]

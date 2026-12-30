"""Shape-constrained period solution for the plain withdrawal QVI."""

from __future__ import annotations

from collections.abc import Sequence

import fltorch as fl
import torch
from fltorch.laplacian import Jet
from torch import Tensor, nn
from torch.nn import functional as F

from .fl_qvi_pinn import FLPeriodNet
from .qvi_pinn import GREEK_NAMES


def _value(x):
    # Branches select one-sided derivatives at fixed knots and degenerate BS inputs.
    return x.value if isinstance(x, Jet) else x


def _positive(x):
    return x * (_value(x) > 0).to(_value(x).dtype)


def _puts(t, w, strike, rate, alpha, sigma, *, equity=None):
    """Black-Scholes puts with finite jets even at expiry and the axes."""
    stock = w * (torch.exp(-alpha * t) if equity is None else equity)
    bond = strike * torch.exp(-rate * t)
    active = ((_value(t) > 0) & (_value(w) > 0) & (_value(strike) > 0)
              & (_value(sigma) > 0))
    mask = active.to(_value(w).dtype)
    off = 1 - mask
    vol = sigma * torch.sqrt(t * mask + off) * mask + off
    d1 = torch.log((stock * mask + off) / (bond * mask + off)) / vol + 0.5 * vol
    n1 = 0.5 * torch.erfc(d1 * (0.5 ** 0.5))
    n2 = 0.5 * torch.erfc((d1 - vol) * (0.5 ** 0.5))
    return mask * (bond * n2 - stock * n1) + off * _positive(bond - stock)


class FLShapePeriodNet(FLPeriodNet):
    r"""A portfolio of puts with learned nondecreasing piecewise linear strikes.

    V = s exp(-alpha t) w + exp(-rt) C(a) + s sum_i p_i P(t,w,K_i(a)).
    Softmax masses sum to one. C and every K start at zero and have softplus
    slopes on a common grid. Network inputs exclude w and a. Thus V_a >= 0
    since P_K >= 0, and -exp(-alpha t) <= P_w <= 0 gives the delta bounds.
    P_ww >= 0 gives convexity. At expiry these statements concern one-sided
    slopes and distributional curvature. In 4D and 5D the stock leg of
    every put is the full equity term E(t,z) w, with no outer s multiplier.
    Each atom has its own volatility and discount rate. Thus its delta
    lies in [-E,0]. At a=0 only E w remains. In 5D E can exceed the fee
    baseline, with the difference included in the trainable correction.
    The last period uses the contractual strike for every atom.
    In 2D constant portfolio parameters give exact BS propagation for zero
    mortality (up to the roundoff reserve below). In higher dimensions the
    parameters may depend on time and z.

    To avoid cancellation at zero delta and subnormal BS tail derivatives,
    reserve b of the put mass for a^2/(2(1+w+a)) times the fee discount.
    Its w slope is in [-1/2,0], curvature and a derivative are nonnegative.
    b is 64 machine epsilons and vanishes at maturity expiry. This is a
    perturbation of the price itself, with no clamping of reported Greeks.

    This also implies V_wa <= 0, an extra assumption. There is no universal
    approximation theorem for the three requested inequalities alone. For
    example w + (1-a) exp(-w)/4 + a/2 on the unit a interval
    has positive mixed derivative. The rectangle inequality for submodular
    functions survives uniform limits. Increasing gates on fixed puts face
    the same limitation. For continuous bounded monotone strike quantiles,
    however, equal-mass quantile sums converge uniformly at fixed factors:
    the put is discount-Lipschitz in strike, so the quadrature error is at
    most discount times the strike range divided by the number of atoms.
    Linear interpolation of each continuous quantile in a converges uniformly
    by uniform continuity. Zero slopes are limits of softplus slopes.
    """

    def __init__(
        self, dim: int, slope: float, alpha: float, low: Sequence[float],
        high: Sequence[float], hidden_dim: int = 64, num_layers: int = 3,
        activation: str = "silu", use_put_baseline: bool = False,
        bs_r: float = 0.0, bs_sigma: float = 0.0, g_step: float = 0.10,
        kappa: float = 0.10, dt: float = 1.0, head_gain: float = 0.1,
        dtype: torch.dtype = torch.float64, arch: str = "shape_convex",
        *, n_strikes: int = 8, n_a_gates: int = 10,
    ) -> None:
        nn.Module.__init__(self)
        if dim not in (2, 4, 5) or arch != "shape_convex":
            raise ValueError("expected shape_convex and dim 2, 4 or 5")
        if not (0 <= slope <= 1 and alpha >= 0 and 0 <= kappa <= 1 and bs_sigma >= 0):
            raise ValueError("invalid slope, fee, penalty or volatility")
        if min(n_strikes, n_a_gates, g_step, dt) <= 0:
            raise ValueError("positive basis sizes and contract intervals required")
        lo, hi = (torch.as_tensor(x, dtype=dtype).clone() for x in (low, high))
        if lo.shape != (dim + 1,) or hi.shape != lo.shape or not (lo < hi).all() or hi[2] <= 0:
            raise ValueError("invalid period box")
        self.dim, self.arch = dim, arch
        self.slope, self.alpha, self.dt = float(slope), float(alpha), float(dt)
        self.bs_r, self.bs_sigma = float(bs_r), float(bs_sigma)
        self.g_step, self.kappa = float(g_step), float(kappa)
        self.use_put_baseline = use_put_baseline
        self.n_strikes, self.n_a_gates = n_strikes, n_a_gates
        self.hidden_dim, self.num_layers, self.activation = hidden_dim, num_layers, activation
        self.register_buffer("x_low", lo)
        self.register_buffer("x_high", hi)
        self.register_buffer("head_gain", lo.new_tensor(head_gain))
        self.register_buffer("knots", torch.linspace(0, float(hi[2]), n_a_gates + 1, dtype=dtype))
        size = 1 if use_put_baseline else n_strikes + (n_strikes + 1) * n_a_gates
        # A constant input needs only one linear map. Hidden layers would
        # introduce redundant LM columns for exactly the same portfolio.
        if dim == 2:
            self.net = nn.Sequential(nn.Linear(1, size, bias=False))
        else:
            # Logits, volatility shifts, rate shifts, optional cash rate
            # and slopes, then one mortality adjustment in 5D.
            size = 3 * n_strikes + int(dim == 5)
            if not use_put_baseline:
                size += 1 + (n_strikes + 1) * n_a_gates
            self.net = fl.mlp([dim - 1] + [hidden_dim] * num_layers + [size], activation=activation)
        self.to(dtype)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    layer.bias.zero_()
        head = self.net[-1]
        head.weight.mul_(0 if self.dim == 2 or self.use_put_baseline else self.head_gain)
        init = head.weight[:, 0] if self.dim == 2 else head.bias
        m = self.n_strikes
        if self.dim != 2:
            spread = torch.linspace(-.15, .15, m, device=init.device, dtype=init.dtype)
            init[m:2 * m] = spread if m > 1 else 0
            head.weight[2 * m:3 * m + int(not self.use_put_baseline)].zero_()
            if self.use_put_baseline:
                # Seed negative skew by pairing higher volatilities with
                # lower discounted strikes despite the common face amount.
                init[2 * m:3 * m] = init[m:2 * m]
        if not self.use_put_baseline:
            start = m if self.dim == 2 else 3 * m + 1
            slopes = init[start:start + (m + 1) * self.n_a_gates].view(m + 1, -1)
            slopes[0].fill_(-5)
            slopes[0, 0] = -3
            levels = torch.linspace(0.7, 1.3, m, device=init.device, dtype=init.dtype)
            slopes[1:] = levels.expm1().log()[:, None]

    def config(self):
        """Constructor arguments to store beside state_dict (weights_only safe)."""
        names = ("dim", "slope", "alpha", "hidden_dim", "num_layers", "activation",
                 "use_put_baseline", "bs_r", "bs_sigma", "g_step", "kappa", "dt",
                 "dtype", "arch", "n_strikes", "n_a_gates")
        return dict(low=self.x_low.tolist(), high=self.x_high.tolist(),
                    head_gain=float(self.head_gain), **{k: getattr(self, k) for k in names})

    def tail_slope(self, tau):
        return self.slope * torch.exp(-self.alpha * tau)

    def baseline(self, tau, w, a, *z):
        # Keep the entire put in the correction, including at maturity.
        t, w, *_ = self._columns((tau, w, a, *z))
        return self.tail_slope(t) * w

    @torch.no_grad()
    def baseline_greeks(self, tau, w, a, *z, include_a=False):
        t, w, *_ = self._columns((tau, w, a, *z))
        out = {k: torch.zeros_like(w) for k in GREEK_NAMES[:self.dim + 1]}
        out["delta"] = self.tail_slope(t)
        out["V"] = out["delta"] * w
        if include_a:
            out["V_a"] = torch.zeros_like(w)
        return out

    def correction_from_x(self, x: Tensor) -> Tensor:
        if self.dim != 2:
            return self._factor_correction(x)
        t, w, a = x[:, :1], x[:, 1:2], x[:, 2:3]
        reserve = 64 * torch.finfo(self.dtype).eps
        if self.use_put_baseline:
            reserve = reserve * (t / (self.dt + t))
        guard = self.tail_slope(t) * a * a / (2 * (1 + w + a))
        return (1 - reserve) * self._portfolio(x) + reserve * guard

    def _portfolio(self, x):
        t, w, a = x[:, :1], x[:, 1:2], x[:, 2:3]
        raw = self.net(t * 0 + 1)
        rate, sigma = self.bs_r, t * 0 + self.bs_sigma
        if self.use_put_baseline:
            strike = a - self.kappa * _positive(a - self.g_step)
            sigma = sigma * torch.exp(torch.tanh(raw))
            return self.slope * _puts(t, w, strike, rate, self.alpha, sigma)

        m = self.n_strikes
        weights = torch.softmax(raw[:, :m], dim=1)
        curves = self._curves(a, raw[:, m:])
        puts = _puts(t, w, curves[:, 1:], rate, self.alpha, sigma)
        return (torch.exp(-rate * t) * curves[:, :1]
                + self.slope * (weights * puts).sum(dim=1, keepdim=True))

    def _curves(self, a, raw):
        slopes = F.softplus(raw).reshape(-1, self.n_strikes + 1, self.n_a_gates)
        hinges = _positive(a - self.knots)
        lengths = hinges[:, :-1] - hinges[:, 1:]
        return (slopes * lengths[:, None, :]).sum(dim=2)

    def _factor_correction(self, x):
        t, w, a = x[:, :1], x[:, 1:2], x[:, 2:3]
        norm = (2 * x - self.x_high - self.x_low) / (self.x_high - self.x_low)
        raw = self.net(torch.cat([norm[:, :1], norm[:, 3:]], dim=1))
        m = self.n_strikes
        weights = torch.softmax(raw[:, :m], dim=1)
        # Smooth approximations to time-averaged factors under the default
        # mean reversion. These are initial priors, not fixed market inputs.
        v = .04 + (x[:, 3:4] - .04) / (1 + t + t * t / 3)
        r = .03 + (x[:, 4:5] - .03) / (1 + .25 * t + t * t / 48)
        sigma = torch.sqrt(1e-4 + _positive(v - 1e-4)) * torch.exp(
            1.5 * torch.tanh(raw[:, m:2 * m]))
        base = self.tail_slope(t)
        equity = base
        if self.dim == 5:
            mu = _positive(x[:, 5:6])
            r = r + mu
            # For small fees and mortality the recovered fraction of lost
            # fees is approximately mu * remaining life / 2.
            future = (1 - self.slope) / max(self.alpha, 1e-8)
            odds = .5 * (mu + .001) * (t + future) * torch.exp(3 * torch.tanh(raw[:, -1:]))
            equity = base + (1 - base) * (odds / (1 + odds))
        rate = r + .5 * torch.tanh(raw[:, 2 * m:3 * m])
        reserve = 64 * torch.finfo(self.dtype).eps
        if self.use_put_baseline:
            strike = a - self.kappa * _positive(a - self.g_step)
            cash = 0
        else:
            start = 3 * m + 1
            rc = r + .5 * torch.tanh(raw[:, start - 1:start])
            curves = self._curves(a, raw[:, start:start + (m + 1) * self.n_a_gates])
            strike = curves[:, 1:]
            cash = torch.exp(-rc * t) * curves[:, :1]
        puts = _puts(t, w, strike, rate, self.alpha, sigma, equity=equity)
        guard = equity * a * a / (2 * (1 + w + a))
        value = (equity - base) * w + cash + reserve * guard
        value = value + (1 - reserve) * (weights * puts).sum(dim=1, keepdim=True)
        if self.use_put_baseline:
            # Avoid softmax roundoff at the common expiry kink.
            live = (_value(t) > 0).to(self.dtype)
            value = live * value + (1 - live) * (_positive(strike - w) + (1 - base) * w)
        return value

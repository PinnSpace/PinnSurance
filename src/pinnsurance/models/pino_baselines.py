"""FP64 control variates for the physical ten-coordinate PINO input.

Smooth cashflows regularize benefit exhaustion, not the contract's exact
surrender-slope switch, variance floor or terminal max. The Black formula is
smooth in the positive interior away from those switches. Its wealth gamma
is strictly positive for positive strike, wealth and total variance.
"""
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from pinnsurance.specs import (
    GMWBContract, HestonHWParams, asymptotic_slope_batch_torch,
    gompertz_mortality, withdrawal_cashflow,
)


def _double(*args):
    device = next((z.device for z in args if isinstance(z, Tensor)), None)
    return tuple(torch.as_tensor(z, device=device, dtype=torch.float64) for z in args)


def gompertz_survival_torch(t_start, t_end, x0):
    """Conditional survival, integrating the exponential hazard from t_start."""
    start, end, age = _double(t_start, t_end, x0)
    hazard = gompertz_mortality(start, age)
    return torch.exp(-hazard * torch.expm1(0.085 * (end - start)) / 0.085)


def _bond(t, r, p):
    """Return P and the loading B, so dP/dr = -B P."""
    k, theta, var = p.kappa_r, p.theta_r, p.sigma_r ** 2
    if k < 0 or p.sigma_r < 0:
        raise ValueError("HW mean reversion and volatility must be nonnegative")
    if k == 0:
        return torch.exp(-r * t + var * t**3 / 6), t
    z = k * t
    b = torch.where(z < 1e-6, t * (1 - z/2 + z**2/6 - z**3/24), -torch.expm1(-z)/k)
    small = theta * (b - t) + var * t**3 * (1/6 - z/8 + 7*z**2/120)
    regular = (theta - var/(2*k*k)) * (b - t) - var/(4*k) * b.square()
    return torch.exp(torch.where(z < 1e-4, small, regular) - b*r), b


def hw1f_zcb_price_torch(delta_t, r, hhw_params):
    """Constant-theta Hull-White discount factor for nonnegative tenors."""
    t, rate = _double(delta_t, r)
    if (t < 0).any():
        raise ValueError("Negative bond tenor")
    return _bond(t, rate, hhw_params)[0]


class BaselineGreeks(NamedTuple):
    value: Tensor
    delta: Tensor
    gamma: Tensor
    vega_v: Tensor
    rho: Tensor


@dataclass(frozen=True)
class HWGompertzPutBaseline:
    """Inputs (N,10) in PINO order, outputs (N,), periods 1 through M.

    smooth_beta=None gives exact static withdrawals. With terminal_v4=True,
    the final period uses the original exact strike and flat-rate BS price.
    Set False to discount the exact final payoff with HW and survival at M.
    """
    contract: GMWBContract = GMWBContract()
    hhw_params: HestonHWParams = HestonHWParams()
    smooth_beta: float | None = 40.0
    c_rem: float = 0.35
    terminal_v4: bool = True

    def __post_init__(self):
        if self.c_rem < 0 or (self.smooth_beta is not None and self.smooth_beta <= 0):
            raise ValueError("Require c_rem >= 0 and positive smooth_beta or None")

    def _remaining(self, k):
        if not 1 <= k <= self.contract.n_periods:
            raise ValueError("Period must be in 1..M")
        return self.contract.n_periods - k

    def _stream(self, k, tau, a, r, g, kappa, x0, params):
        n = self._remaining(k) + 1
        dt = self.contract.dt
        tau, a, r, g, kappa, x0 = (u[..., None] for u in _double(tau, a, r, g, kappa, x0))
        j = torch.arange(n, dtype=a.dtype, device=a.device)
        cap = (j + 1) * g * dt
        # R_i is the balance after i free withdrawals. Anchor softplus
        # at a=0 so empty accounts never generate spurious cashflows.
        if n == 1 or self.smooth_beta is None:
            balance = (a - cap).relu()
        else:
            beta = self.smooth_beta
            zero = torch.zeros_like(cap)
            balance = (torch.logaddexp(zero, beta*(a-cap))
                       - torch.logaddexp(zero, -beta*cap)) / beta
        before = torch.cat((a.expand_as(balance[..., :1]), balance[..., :-1]), -1)
        cash = before - balance
        # Liquidate the residual at maturity, charging only excess penalty.
        if n == 1:
            cash = a - kappa * balance
        else:
            cash = cash + (j == n-1) * (1-kappa) * balance
        tenor = tau + j * dt
        start = k * dt - tau
        survival = gompertz_survival_torch(start, (k+j)*dt, x0)
        price, loading = _bond(tenor, r, params)
        pv = cash * survival * price
        return pv.sum(-1), -(pv * loading).sum(-1)

    def static_pv(self, k, tau, a, r, g, kappa, x0):
        """PV of guaranteed withdrawals followed by full terminal liquidation."""
        return self._stream(k, tau, a, r, g, kappa, x0, self.hhw_params)[0]

    def _black(self, k, x, params):
        rem = self._remaining(k)
        tau, w, a, v, r, alpha, g, penalty, age, _ = x.double().unbind(1)
        dt = self.contract.dt
        slope = asymptotic_slope_batch_torch(k, self.contract.n_periods, dt, alpha, penalty)
        slope = slope * torch.exp(-alpha * tau)
        spot = slope * w
        if rem == 0 and self.terminal_v4:
            pv = withdrawal_cashflow(a, g*dt, penalty) * torch.exp(-r*tau)
            rho_pv = -tau * pv
        else:
            pv, rho_pv = self._stream(k, tau, a, r, g, penalty, age, params)
        time = tau + self.c_rem * rem * dt
        regular = (spot > 1e-12) & (pv > 1e-12) & (time > 1e-12)
        # Never differentiate log(0) or sqrt(0), even on inactive branches.
        s, p, t = (torch.where(regular, z, 1.) for z in (spot, pv, time))
        vol = (v.clamp_min(1e-4) * t).sqrt()
        d1 = (s.log() - p.log()) / vol + vol/2
        d2 = d1 - vol
        ns = torch.where(regular, 0.5*torch.erfc(-d1/math.sqrt(2)), (spot >= pv).double())
        npv = torch.where(regular, 0.5*torch.erfc(d2/math.sqrt(2)), (spot < pv).double())
        value = spot * ns + pv * npv
        return value, slope, ns, npv, rho_pv, regular, d1, s, vol, t, v

    def baseline(self, k: int, x: Tensor) -> Tensor:
        return self.baseline_value(k, x)

    def base_greeks(self, k: int, x: Tensor, slope: Tensor | None = None) -> BaselineGreeks:
        return self.baseline_value_and_greeks(k, x)

    def baseline_value(self, k, x):
        """Discounted wealth plus a put on that wealth."""
        return self._black(k, x, self.hhw_params)[0]

    def baseline_value_and_greeks(self, k, x):
        """Analytical value, d_w, d_ww, d_v and d_r in v4 order."""
        value, slope, ns, npv, rho_pv, regular, d1, s, vol, t, v = self._black(
            k, x, self.hhw_params)
        density = regular * torch.exp(-0.5*d1.square()) / math.sqrt(2*math.pi)
        return BaselineGreeks(value, slope*ns, slope.square()*density/(s*vol),
                              s*density*t/(2*vol)*(v >= 1e-4), rho_pv*npv)

    @torch.enable_grad()
    def baseline_pde_source(self, k, x, A, drift, lam, hhw_params=None):
        """Detached affine residual B_tau - L B + (r+lambda) B - lambda w.

        A is the full covariance (N,3,3), drift (N,3), both in w,v,r order.
        Coefficients are held fixed when taking the spatial Hessian.
        """
        x = x.detach().double().requires_grad_(True)
        b = self._black(k, x, hhw_params or self.hhw_params)[0]
        grad = torch.autograd.grad(b.sum(), x, create_graph=True)[0]
        dims = [1, 3, 4]
        hess = torch.stack([
            torch.autograd.grad(grad[:, i].sum(), x, retain_graph=i != 4)[0][:, dims]
            for i in dims
        ], 1)
        lam = lam.reshape(-1)
        generator = (drift * grad[:, dims]).sum(1) + 0.5*(A*hess).sum((1, 2))
        return (grad[:, 0] - generator + (x[:, 4]+lam)*b - lam*x[:, 1]).detach()

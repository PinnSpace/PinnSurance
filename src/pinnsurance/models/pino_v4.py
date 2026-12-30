"""FP64 parametric GMWB operator. Only the correction goes on fltorch's tape."""
from __future__ import annotations

import math
import time
import warnings
from copy import deepcopy
from typing import NamedTuple

import fltorch as fl
import numpy as np
import torch
from fltorch.jacobian import StructureError
from torch import Tensor, nn

from pinnsurance.models.fl_qvi_pinn import _check_lm_options, _lm_solver, _stop_lm
from pinnsurance.models.pino_baselines import HWGompertzPutBaseline
from pinnsurance.models.pde_ops import bs_put_baseline
from pinnsurance.models.pino import GMWBPINO, REGIME_SURRENDER, _TIE_TOL, apply_impulse_operator_pino
from pinnsurance.specs import (
    DomainBounds, GMWBContract, HestonHWParams, PINOParamRanges,
    asymptotic_slope_batch_torch, get_device, terminal_payoff,
    build_candidate_withdrawals, surrender_payoff, withdrawal_cashflow,
)

_NAMES = ("V", "delta", "gamma", "vega_v", "rho")


def _strike(a, g, penalty, dt):
    return a - penalty * (a - g * dt).relu()


def _check_refinement(steps):
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("refine_steps must be a nonnegative integer")


def _arb_count(n_pde, n_no_arb):
    if n_no_arb is None:
        return n_pde
    if type(n_no_arb) is not int or n_no_arb < 1:
        raise ValueError("n_no_arb must be a positive integer or None")
    return min(n_pde, n_no_arb)


def _impulse(continuation, w, a, v, r, psi, dt, n_gamma, refine_steps):
    """Flat batches. Keep the grid winner until a strictly better trial appears."""
    _check_refinement(refine_steps)
    if not refine_steps:
        value, gamma, regime = apply_impulse_operator_pino(
            continuation, w, a, v, r, psi, dt, n_gamma)
        return value, gamma, regime == REGIME_SURRENDER

    guarantee, penalty = psi[:, 1] * dt, psi[:, 2]

    def objective(g):
        count = g.shape[1]
        wp, ap = (w[:, None] - g).relu(), (a[:, None] - g).relu()
        post = continuation(wp.flatten(), ap.flatten(), v.repeat_interleave(count),
                            r.repeat_interleave(count), psi.repeat_interleave(count, 0))
        post = post.reshape_as(g).masked_fill((wp <= 1e-7) & (ap <= 1e-7), 0.)
        return withdrawal_cashflow(g, guarantee[:, None], penalty[:, None]) + post

    grid = build_candidate_withdrawals(w, a, guarantee, n_grid=n_gamma)
    best, index = objective(grid).max(1, keepdim=True)
    gamma = grid.gather(1, index)
    lo = torch.where(grid < gamma, grid, 0.).amax(1, keepdim=True)
    hi = torch.where(grid > gamma, grid, a[:, None]).amin(1, keepdim=True)
    ratio = (math.sqrt(5.) - 1.) / 2.
    left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    flt, frt = objective(torch.cat((left, right), 1)).chunk(2, 1)
    for step in range(refine_steps):
        move = frt > flt
        score = torch.maximum(flt, frt)
        gamma = torch.where(score > best, torch.where(move, right, left), gamma)
        best = torch.maximum(best, score)
        if step + 1 == refine_steps:
            break
        lo, hi = torch.where(move, left, lo), torch.where(move, hi, right)
        trial = torch.where(move, lo + ratio * (hi - lo), hi - ratio * (hi - lo))
        value = objective(trial)
        left, right = torch.where(move, right, trial), torch.where(move, trial, left)
        flt, frt = torch.where(move, frt, value), torch.where(move, value, flt)
    surrender = surrender_payoff(w, a, guarantee, penalty)
    take = (surrender > best[:, 0] + _TIE_TOL) & (w > 1e-6)
    return torch.maximum(best[:, 0], surrender), gamma[:, 0].masked_fill(take, 0.), take


class _Period(nn.Module):
    def __init__(self, k, contract, low, high, width, depth, arch, activation: str = "tanh", baseline_fn=None):
        super().__init__()
        if activation not in ("tanh", "silu"):
            raise ValueError("Expected tanh or silu")
        # Even an nn.Module provider is external to the correction's parameters.
        object.__setattr__(self, "baseline_fn", baseline_fn)
        self.k, self.m, self.dt = k, contract.n_periods, contract.dt
        self.register_buffer("low", low.clone())
        self.register_buffer("high", high.clone())
        sizes = [10] + [width] * depth + [1]
        if arch == "modified_mlp":
            self.net = fl.ModifiedMLP(sizes, activation=activation)
        elif arch in ("mlp", "rwf_mlp"):
            linear = fl.RWFLinear if arch == "rwf_mlp" else nn.Linear
            layers = []
            for i, j in zip(sizes, sizes[1:]):
                layers.extend([linear(i, j), nn.Tanh() if activation == "tanh" else nn.SiLU()])
            self.net = nn.Sequential(*layers[:-1])
        else:
            raise ValueError(f"Unknown architecture {arch}")
        self.double()
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        for layer in self.net.modules():
            if isinstance(layer, fl.RWFLinear):
                layer.s.normal_(0.5, 0.1)
                nn.init.xavier_uniform_(layer.V)
                layer.V.mul_((-layer.s).exp())
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        # Start near the analytic baseline with nonzero hidden-layer Jacobians.
        head = self.net.out if isinstance(self.net, fl.ModifiedMLP) else self.net[-1]
        (head.V if isinstance(head, fl.RWFLinear) else head.weight).mul_(.05 if self.baseline_fn is not None else .1)

    @property
    def dtype(self):
        return self.low.dtype

    def correction_from_x(self, x):
        y = self.net((2 * x - (self.low + self.high)) / (self.high - self.low))
        return x[:, :1] * y if self.k == self.m else y

    def slope(self, tau, psi):
        alpha = psi[:, 0]
        return asymptotic_slope_batch_torch(
            self.k, self.m, self.dt, alpha, psi[:, 2]
        ) * torch.exp(-alpha * tau)

    def baseline(self, tau, w, a, v, r, psi):
        tau, w, a, v, r = (z.reshape(-1) for z in (tau, w, a, v, r))
        psi = psi.expand(tau.numel(), 5)
        if self.baseline_fn is not None:
            x = torch.cat((torch.stack((tau, w, a, v, r), 1), psi), 1)
            value = getattr(self.baseline_fn, "baseline", None) or self.baseline_fn.baseline_value
            return value(self.k, x).reshape(-1, 1).to(x.dtype)
        base = self.slope(tau, psi) * w
        if self.k == self.m:
            strike = _strike(a, psi[:, 1], psi[:, 2], self.dt)
            base = base + bs_put_baseline(tau, w, strike, r, psi[:, 0], v.clamp_min(1e-4).sqrt())
        return base[:, None]

    def forward(self, tau, w, a, v, r, psi):
        state = torch.stack([z.reshape(-1) for z in (tau, w, a, v, r)], 1)
        x = torch.cat((state, psi.expand(len(state), 5)), 1).to(self.low)
        return self.baseline(*x[:, :5].unbind(1), x[:, 5:]) + self.correction_from_x(x)

    def base_greeks(self, x, slope):
        if self.baseline_fn is not None:
            greeks = getattr(self.baseline_fn, "base_greeks", None)
            values = (greeks(self.k, x, slope) if callable(greeks)
                      else self.baseline_fn.baseline_value_and_greeks(self.k, x))
            return tuple(z.reshape(-1).to(x.dtype) for z in values)
        t, w, a, v, r, alpha, g, penalty = x[:, :8].unbind(1)
        zero = torch.zeros_like(w)
        if self.k != self.m:
            return slope * w, slope, zero, zero, zero
        strike = _strike(a, g, penalty, self.dt)
        pv = strike * torch.exp(-r * t)
        regular = (w > 1e-8) & (strike > 1e-8) & (t > 1e-8)
        ts, ws, ks = (torch.where(regular, z, 1.) for z in (t, w, strike))
        vol = (ts * v.clamp_min(1e-4)).sqrt()
        d = ((ws.log() - ks.log()) + (r - alpha) * ts) / vol + vol / 2
        intrinsic = (pv > w * slope).to(w)
        n1, n2 = (torch.where(regular, 0.5 * torch.erfc(z / math.sqrt(2)), intrinsic)
                  for z in (d, d - vol))
        pdf = regular * torch.exp(-0.5 * d.square()) / math.sqrt(2 * math.pi)
        delta = slope * (1 - n1)
        return (delta * w + pv * n2, delta, slope * pdf / (ws * vol),
                w * slope * pdf * ts / (2 * vol) * (v >= 1e-4), -t * pv * n2)


class _Rows(NamedTuple):
    x: Tensor
    A: Tensor
    drift: Tensor
    kill: Tensor
    source: Tensor


class _Pool(NamedTuple):
    interior: _Rows
    w0: _Rows
    wmax: Tensor
    gamma: Tensor
    a0: Tensor
    zero: Tensor
    term: Tensor
    target: Tensor
    arb_base: Tensor | None = None
    a0_base: Tensor | float = 0.
    zero_base: Tensor | float = 0.


class FLParametricPINO(GMWBPINO):
    """Ten physical coordinates (tau,w,a,v,r,alpha,g,kappa,x0,rho_sv).

    Reuse GMWBPINO's broadcasting, time convention, pricing coefficients,
    impulse and fee bisection. An external baseline_fn supplies differentiable
    baseline(k, x) and base_greeks(k, x, slope) returning (V, delta, gamma,
    vega_v, rho) on physical rows. It must match the maturity payoff at tau=0.
    Reattach external providers when loading. The built-in "hw_gompertz"
    mode stores its configuration and uses HW discounting through maturity.
    All trainable periods are independent FP64 nets.
    """

    def __init__(self, contract=None, hhw_params=None, bounds=None, param_ranges=None,
                 hidden_dim=64, num_layers=4, arch="modified_mlp", device=None,
                 fast_fp32=False, activation: str = "tanh", baseline_fn=None,
                 baseline_mode: str = "linear", baseline_kwargs: dict | None = None):
        self.contract = contract or GMWBContract()
        self.hhw_params = hhw_params or HestonHWParams()
        self.bounds = bounds or DomainBounds()
        self.param_ranges = param_ranges or PINOParamRanges()
        self.device = get_device() if device is None else torch.device(device)
        self.hidden_dim, self.num_layers, self.arch = hidden_dim, num_layers, arch
        self.fast_fp32 = fast_fp32
        if baseline_mode not in ("linear", "hw_gompertz"):
            raise ValueError("Expected linear or hw_gompertz baseline_mode")
        self.baseline_mode, self.baseline_kwargs = baseline_mode, {}
        if baseline_mode == "hw_gompertz":
            if baseline_fn is not None:
                raise ValueError("Cannot combine baseline_fn with a built-in nonlinear baseline")
            kwargs = {"terminal_v4": False, **(baseline_kwargs or {})}
            baseline_fn = HWGompertzPutBaseline(contract=self.contract, hhw_params=self.hhw_params,
                                                **kwargs)
            beta = baseline_fn.smooth_beta
            self.baseline_kwargs = dict(smooth_beta=None if beta is None else float(beta),
                                        c_rem=float(baseline_fn.c_rem),
                                        terminal_v4=bool(baseline_fn.terminal_v4))
        self.activation, self.baseline_fn = activation, baseline_fn
        self.history = {}
        b, c = self.bounds, self.contract
        lo, hi = self.param_ranges.as_bounds()
        low = torch.tensor([0., b.w_min, b.a_min, b.v_min, b.r_min, *lo], dtype=torch.float64)
        high = torch.tensor([c.dt, b.w_max, b.a_max, b.v_max, b.r_max, *hi], dtype=torch.float64)
        if not (low < high).all() or hidden_dim < 1 or num_layers < 1:
            raise ValueError("Expected positive widths, depths and coordinate spans")
        self.period_nets = nn.ModuleDict({
            str(k): _Period(k, c, low, high, hidden_dim, num_layers, arch, activation, baseline_fn)
            for k in range(1, c.n_periods + 1)
        }).to(self.device)

    def _pde_rows(self, k, x):
        state, psi = x[:, :5], x[:, 5:]
        A, drift, lam, _ = self._build_4d_operator_coeffs(k, state, psi)
        net = self.period_nets[str(k)]
        # For B=s exp(-alpha tau) w all terms cancel except lam (B-w).
        # At M cache the full affine operator on B+put, including -lam*w once.
        source_fn = getattr(net.baseline_fn, "baseline_pde_source", None)
        if callable(source_fn):
            source = source_fn(k, x, A, drift, lam, self.hhw_params).reshape(-1).to(x.dtype)
        elif k == net.m or net.baseline_fn is not None:
            source = self._residual(k, lambda *z: net.baseline(*z, psi), state, psi, False)[0][:, 0]
        else:
            source = lam * x[:, 1] * (net.slope(x[:, 0], psi) - 1)
        return _Rows(x, A, drift, x[:, 4] + lam, source)

    def _pde_residual(self, k, rows):
        d = fl.forward_operator(self.period_nets[str(k)].correction_from_x, rows.x,
                                A=rows.A, drift=rows.drift, dims=[1, 3, 4], grad=True)
        return d.grad[:, 0, 0] - d.lap[:, 0] + rows.kill * d.value[:, 0] + rows.source

    def _sample(self, n, seed):
        net = self.period_nets["1"]
        u = torch.quasirandom.SobolEngine(10, scramble=True, seed=seed).draw(n, dtype=torch.float64)
        # Shuffle strata independently of the Sobol coordinates.
        gen = torch.Generator().manual_seed(seed)
        idx = torch.randperm(n, generator=gen)[:round(.15 * n)]
        j = torch.randint(5, 10, idx.shape, generator=gen)
        u[idx, j] = u[idx, j].round()
        kink, atm, low = torch.randperm(n, generator=gen)[:3 * (n // 5)].reshape(3, -1).to(self.device)
        early = torch.randperm(n, generator=gen)[:round(.35 * n)]
        u[early, 0] = u[early, 0].square()
        u[:, 0].mul_(.997).add_(.003)
        strata = torch.randperm(n, generator=gen)
        top, small = strata[:round(.1*n)], strata[round(.1*n):round(.25*n)]
        u[top, 2] = 1. - .05 * u[top, 2]
        x = net.low + u.to(self.device) * (net.high - net.low)
        a, g, penalty = x[:, 2], x[:, 6], x[:, 7]
        small = small.to(self.device)
        b, dt = self.bounds, self.contract.dt
        upper = (2 * g[small] * dt).clamp(b.a_min, b.a_max)
        a[small] = b.a_min + (upper - b.a_min) * (a[small] - b.a_min) / (b.a_max - b.a_min)
        z = u[:, 1].to(self.device)
        band = (.03 + .30 * a * (x[:, 0] / dt).sqrt()) * (2 * z - 1)
        x[kink, 1] = (_strike(a, g, penalty, dt) + band)[kink]
        x[atm, 1] = (a + band)[atm]
        x[low, 1] = .6 * z[low]
        x[:, 1].abs_().clamp_(b.w_min, b.w_max)
        x.clamp_(net.low, net.high)
        return x

    def _inception(self, x, count):
        # Reserved Sobol rows retain their time and parameter coordinates.
        z = x[len(x) - count:, 1:5]
        net = self.period_nets["1"]
        lo, hi = net.low[1:5], net.high[1:5]
        c, p = self.contract, self.hhw_params
        center = z.new_tensor([c.w0, c.a0_norm, p.v0, p.r0])
        radius = z.new_tensor([.1, .1, .01, .01])
        z.copy_((center + radius * (2 * (z - lo) / (hi - lo) - 1)).clamp(lo, hi))

    @torch.no_grad()
    def _make_pool(self, k, n_pde, n_term, n_bc, n_gamma, seed, rad=False,
                   refine_steps: int = 0, no_arb=False, inception=True, n_no_arb: int | None = None):
        net = self.period_nets[str(k)]
        n_arb = _arb_count(n_pde, n_no_arb)
        n = n_pde * (4 if rad else 1)
        nt = n_term * (2 if rad and k != net.m else 1)
        x, w0, wmax, a0, zero, term = self._sample(n + 4*n_bc + nt, seed).split(
            [n, n_bc, n_bc, n_bc, n_bc, nt])
        n_inc = round(.1 * n_pde) if inception else 0
        nt_inc = round(.1 * n_term) if inception else 0
        if inception:
            self._inception(x, n_inc)
            self._inception(term, nt_inc)
        w0[:, 1], wmax[:, 1], a0[:, 2], zero[:, 1:3], term[:, 0] = 0., self.bounds.w_max, 0., 0., 0.
        rows = self._pde_rows(k, x)
        if rad:
            gen = torch.Generator(device=self.device).manual_seed(seed + 7)

            def select(score, size, reserved):
                # The tail is reserved for inception and never competes in RAD.
                end = len(score) - reserved
                s = score[:end]
                ids = torch.multinomial(s + s.mean() + 1e-15, size - reserved, generator=gen)
                return torch.cat((ids, torch.arange(end, len(score), device=score.device)))

            tau = rows.x[:, 0]
            score = self._pde_residual(k, rows).abs() * (tau / (tau + .03 * net.dt)).sqrt()
            ids = select(score, n_pde, n_inc)
            rows = _Rows(*(z[ids] for z in rows))
        gamma = net.base_greeks(wmax, net.slope(wmax[:, 0], wmax[:, 5:]))[2]
        psi = term[:, 5:]
        if k == net.m:
            target = torch.zeros_like(term[:, 0])  # identically satisfied
        else:
            impulse = _impulse(
                self._continuation(k), *term[:, 1:5].unbind(1), psi, net.dt, n_gamma, refine_steps)[0]
            target = impulse - net.baseline(*term[:, :5].unbind(1), psi)[:, 0]
            if rad:
                # Adapt to the actual anniversary kink, which can differ from K(a).
                score = (net.correction_from_x(term)[:, 0] - target).abs()
                ids = select(score, n_term, nt_inc)
                term, target = term[ids], target[ids]
        arb_base = self._base_slopes(net, rows.x[:n_arb]) if no_arb else None
        a0_base = zero_base = 0.
        if net.baseline_fn is not None:
            value, delta, *_ = net.base_greeks(a0, net.slope(a0[:, 0], a0[:, 5:]))
            a0_base = value - a0[:, 1] * delta
            zero_base = net.baseline(*zero[:, :5].unbind(1), zero[:, 5:])[:, 0]
        return _Pool(rows, self._pde_rows(k, w0), wmax, gamma, a0, zero, term, target,
                     arb_base, a0_base, zero_base)

    @staticmethod
    @torch.no_grad()
    def _base_slopes(net, x):
        with torch.enable_grad():
            z = x.detach().requires_grad_()
            value = net.baseline(*z[:, :5].unbind(1), z[:, 5:])
            grad = (torch.autograd.grad(value.sum(), z, create_graph=False,
                                        materialize_grads=True)[0].detach()
                    if value.requires_grad else torch.zeros_like(z))
        gamma = net.base_greeks(x, net.slope(x[:, 0], x[:, 5:]))[2]
        return torch.stack((grad[:, 1], gamma, grad[:, 2], -grad[:, 5],
                            grad[:, 6], -grad[:, 7]), 1)

    def _no_arb(self, k, x, base=None):
        net = self.period_nets[str(k)]
        if base is None:
            base = self._base_slopes(net, x)
        d = self._wealth(net, x, 2.)
        g = d.grad[:, 0]
        slopes = base + torch.stack((g[:, 1], d.lap[:, 0], g[:, 2], -g[:, 5],
                                     g[:, 6], -g[:, 7]), 1)
        violations = nn.functional.softplus(-slopes, beta=1000.)
        return (violations.square().sum(dim=1) + 1e-24).sqrt()

    @staticmethod
    def _wealth(net, x, coefficient, grad=True):
        return fl.forward_operator(net.correction_from_x, x, A=x.new_tensor([coefficient]),
                                   dims=[1], grad=grad)

    def _errors(self, k, pool, no_arb=False):
        net = self.period_nets[str(k)]
        d = self._wealth(net, pool.a0, 0.)
        errors = dict(
            interior=self._pde_residual(k, pool.interior),
            w0=self._pde_residual(k, pool.w0),
            wmax=self._wealth(net, pool.wmax, 2., False).lap[:, 0] + pool.gamma,
            a0=d.value[:, 0] - pool.a0[:, 1] * d.grad[:, 0, 1] + pool.a0_base,
            zero=net.correction_from_x(pool.zero)[:, 0] + pool.zero_base,
        )
        if k != net.m:
            errors["terminal"] = net.correction_from_x(pool.term)[:, 0] - pool.target
        if no_arb:
            x = pool.interior.x
            if pool.arb_base is not None:
                x = x[:len(pool.arb_base)]
            errors["no_arb"] = self._no_arb(k, x, pool.arb_base)
        return errors

    def _weighted(self, k, pool, weights):
        errors = self._errors(k, pool, weights.get("no_arb", 0.) > 0)
        for name in ("interior", "w0"):
            t = getattr(pool, name).x[:, 0]
            errors[name] = errors[name] * (t / (t + .03 * self.contract.dt)).sqrt()
        return {key: val * math.sqrt(weights[key]) for key, val in errors.items()}

    @staticmethod
    def _optimizer(net, solver="auto", geodesic=False):
        return fl.LevenbergMarquardt(net, damping="auto", scaling="identity", solver=solver,
                                     jacobian="layerwise", solve_dtype=torch.float64,
                                     geodesic=geodesic)

    def fit(self, first_period_steps=30, warm_period_steps=15, n_pde=768, n_term=640,
            n_bc=96, w_term=25., w_w0=2., w_wmax=1., w_a0=10., w_zero=20.,
            n_gamma=41, use_rad=True, log_every=5, seed=2026, solver="auto",
            w_no_arb: float = 0.0, refine_steps: int = 0, n_rad_passes: int = 2,
            geodesic: bool = False, use_ntk_balance: bool = False, n_no_arb: int | None = None):
        """Direct LM. Fresh M and M-1, then warm starts from the next period."""
        if min(n_pde, n_term, n_bc) < 1 or min(first_period_steps, warm_period_steps) < 0:
            raise ValueError("Use positive pool sizes and nonnegative budgets")
        _check_lm_options(refine_steps, solver)
        n_arb = _arb_count(n_pde, n_no_arb)
        if n_rad_passes not in (2, 3) or not math.isfinite(w_no_arb) or w_no_arb < 0:
            raise ValueError("Expected 2 or 3 passes and nonnegative w_no_arb")
        torch.manual_seed(seed)
        start = time.perf_counter()
        periods = {}
        defaults = dict(interior=1., w0=w_w0, wmax=w_wmax, a0=w_a0, zero=w_zero, terminal=w_term)
        if w_no_arb:
            defaults["no_arb"] = w_no_arb
        options = dict(refine_steps=refine_steps, no_arb=w_no_arb > 0, n_no_arb=n_no_arb)
        m = self.contract.n_periods
        for k in range(m, 0, -1):
            net = self.period_nets[str(k)]
            if k >= m - 1:
                net.reset_parameters()
                steps = first_period_steps
            else:
                net.load_state_dict(self.period_nets[str(k + 1)].state_dict())
                steps = warm_period_steps
            rows = n_pde + (n_arb if w_no_arb else 0) + 4*n_bc + (n_term if k < m else 0)
            method = _lm_solver(net, rows, solver)
            opt = self._optimizer(net, method, geodesic)
            key = seed + 100*k
            # Keep validation and the initial fit global. Focus subsequent pools near inception.
            val = self._make_pool(k, n_pde, n_term, n_bc, n_gamma, key, inception=False, **options)
            train_weights = defaults.copy()
            if use_ntk_balance:
                factors = fl.balance_blocks(net, lambda: self._errors(k, val, w_no_arb > 0))
                for name, factor in factors.items():
                    train_weights[name] *= min(10., max(.1, float(factor)))

            @torch.no_grad()
            def validate():
                return sum(z.square().mean() for z in self._weighted(k, val, defaults).values()).item()

            initial = best_loss = validate()
            best = deepcopy(net.state_dict())
            best_opt = deepcopy(opt.state_dict())
            best_step = 0
            done, log = 0, []
            cut = math.ceil(.6 * steps)
            budgets = (cut, steps - cut)
            if n_rad_passes == 3:
                first = min((steps + 1) // 2, max(1, steps - 2))
                budgets = (first, (steps - first + 1) // 2, (steps - first) // 2)
            for i, budget in enumerate(budgets):
                if not budget:
                    continue
                pool = self._make_pool(k, n_pde, n_term, n_bc, n_gamma, key+i+1,
                                       bool(i and use_rad), inception=bool(i) or budgets[0] == steps, **options)
                if i:
                    opt.resampled()
                rejected = 0
                for j in range(budget):
                    try:
                        info = opt.step(lambda: self._weighted(k, pool, train_weights))
                    except StructureError:
                        warnings.warn("Layerwise Jacobian failed, refusing fallback", stacklevel=2)
                        raise
                    if opt.jacobian != "layerwise":
                        raise RuntimeError("Unexpected LM Jacobian fallback")
                    done += 1
                    rejected = 0 if info.accepted else rejected + 1
                    stop = _stop_lm(info, rejected, 1e-12)
                    # Check every accepted iterate independently of log frequency.
                    if info.accepted or stop or j + 1 == budget or (log_every and done % log_every == 0):
                        loss = validate()
                        if math.isfinite(loss) and loss < best_loss:
                            best_loss, best_step = loss, done
                            best = deepcopy(net.state_dict())
                            best_opt = deepcopy(opt.state_dict())
                    if stop or j + 1 == budget or (log_every and done % log_every == 0):
                        log.append(dict(step=done, loss=loss, train_loss=info.loss))
                    if stop:
                        break
                net.load_state_dict(best)
                opt.load_state_dict(best_opt)
            with torch.no_grad():
                errors = self._errors(k, val)
                periods[k] = dict(steps=done, best_step=best_step, log=log, jacobian=opt.jacobian, solver=method,
                                  val_loss_initial=initial, val_loss_final=best_loss,
                                  pde_mean=errors["interior"].mean().item(),
                                  term_mean=errors["terminal"].mean().item() if k < m else 0.,
                                  pde_rmse=errors["interior"].square().mean().sqrt().item(),
                                  term_rmse=errors["terminal"].square().mean().sqrt().item()
                                  if k < m else 0.)
        self.history = dict(periods=periods, n_periods=m, price_at_inception=self.price_at_inception(),
                            total_elapsed_sec=time.perf_counter()-start)
        return self.history

    def price_at_inception(self, psi=None):
        c, p = self.contract, self.hhw_params
        if psi is None:
            age = p.mortality_age_x0
            psi = [c.fee_rate, c.guaranteed_rate, c.surrender_penalty,
                   np.mean(self.param_ranges.x0) if age is None else age, p.rho_sv]
        return self.eval_value(0., c.w0, c.a0_norm, p.v0, p.r0, psi)

    def _evaluate(self, net, state, psi, greeks, slope=None):
        tau, w, a, v, r = self._clamp_state(state)
        x = torch.cat((torch.stack((tau, w, a, v, r), 1), psi), 1).to(net.low)
        if slope is None:
            slope = net.slope(x[:, 0], x[:, 5:])
        excess = (state["w"] - self.bounds.w_max).clamp_min(0)
        exhausted = (w <= 1e-7) & (a <= 1e-7)
        if greeks:
            d = self._wealth(net, x, 2.)
            corr = (d.value[:, 0], d.grad[:, 0, 1], d.lap[:, 0], d.grad[:, 0, 3], d.grad[:, 0, 4])
            value, delta, gamma, vega, rho = (b + z for b, z in zip(net.base_greeks(x, slope), corr))
            tail = excess > 0
            other = (torch.where(tail, slope, delta), gamma.masked_fill(tail, 0.), vega, rho)
        else:
            if net.k == net.m or net.baseline_fn is not None:
                base = net.baseline(*x[:, :5].unbind(1), x[:, 5:])[:, 0]
            else:
                base = x[:, 1] * slope
            value = base + net.correction_from_x(x)[:, 0]
            other = ()
        return ((value + slope * excess).masked_fill(exhausted, 0.), *other)

    @torch.no_grad()
    def _value_period(self, period, x, psi, chunk_size=131072, film_fixed=None):
        out = torch.empty_like(x["w"])
        for i in range(0, len(out), chunk_size):
            s = slice(i, i + chunk_size)
            part = {key: col[s] for key, col in x.items()}
            out[s] = self._evaluate(self.period_nets[str(period)], part, psi[s], False)[0]
        return out

    @torch.no_grad()
    def eval_value_and_greeks(self, t, w, a, v, r, psi, chunk_size=65536):
        x, params, restore = self._ingest(t, w, a, v, r, psi)
        periods, x["tau"] = self._split_time(x.pop("t"))
        out = {name: torch.zeros_like(x["w"]) for name in _NAMES}
        for k in periods.unique().tolist():
            for ids in (periods == k).nonzero()[:, 0].split(chunk_size):
                part = {key: col[ids] for key, col in x.items()}
                p = params[ids]
                if k > self.contract.n_periods:
                    payoff = terminal_payoff(part["w"], part["a"], p[:, 1]*self.contract.dt, p[:, 2])
                    out["V"][ids] = payoff
                    out["delta"][ids] = (part["w"] >= payoff).to(payoff)
                else:
                    values = self._evaluate(self.period_nets[str(k)], part, p, True)
                    for name, value in zip(_NAMES, values):
                        out[name][ids] = value.to(out[name])
        return {name: restore(z) for name, z in out.items()}

    @torch.no_grad()
    def policy_fn(self, k, w, a, v, r, psi, n_gamma=41, refine_steps: int = 0):
        _check_refinement(refine_steps)
        if not 1 <= k <= self.contract.n_periods:
            raise ValueError("Invalid anniversary")
        x, p, restore = self._ingest(None, w, a, v, r, psi)
        if k == self.contract.n_periods:
            z = torch.zeros_like(x["w"])
            return restore(z), restore(z.bool())

        def continuation(w, a, v, r, params):
            state = dict(w=w, a=a, v=v, r=r, tau=torch.full_like(w, self.contract.dt))
            return self._value_period(k+1, state, params)

        _, gamma, surrender = _impulse(
            continuation, x["w"].relu(), x["a"].relu(), x["v"], x["r"], p,
            self.contract.dt, n_gamma, refine_steps)
        return restore(gamma), restore(surrender)

    def policy_fn_for_params(self, psi, refine_steps: int = 0):
        _check_refinement(refine_steps)
        fixed = np.asarray(psi.detach().cpu() if isinstance(psi, Tensor) else psi, dtype=np.float64)
        if fixed.shape != (5,):
            raise ValueError("Expected a single parameter vector")

        def policy(k, w, a, v=None, r=None, mu=None, n_gamma=41, refine_steps=refine_steps):
            return self.policy_fn(k, w, a, v, r, fixed, n_gamma, refine_steps)
        return policy

    @torch.no_grad()
    def price_portfolio_scenarios(self, policies, scenarios, batch_size=100_000, compute_greeks=False,
                                  use_amp=False, period_k=1, fast_fp32=None):
        if batch_size < 1 or not 1 <= period_k <= self.contract.n_periods:
            raise ValueError("Invalid batch size or period")
        net = self.period_nets[str(period_k)]
        if use_amp or (self.fast_fp32 if fast_fp32 is None else fast_fp32):
            net = deepcopy(net).float()

        def move(z):
            return torch.as_tensor(z, device=self.device, dtype=net.dtype)

        w, a, p = (move(policies[key]) for key in ("w0", "a0", "psi"))
        s, v, r = (move(scenarios[key]) for key in ("s_mult", "v", "r"))
        if w.ndim != 1 or a.shape != w.shape or p.shape != (len(w), 5):
            raise ValueError("Invalid policy shapes")
        if s.ndim != 1 or v.shape != s.shape or r.shape != s.shape:
            raise ValueError("Invalid scenario shapes")
        slope = net.slope(torch.full_like(w, net.dt), p)
        total = len(w) * len(s)
        names = ("prices", *_NAMES[1:]) if compute_greeks else ("prices",)
        out = {key: w.new_empty(total) for key in names}
        # Keep forward-mode derivatives in at least FP32.
        amp = use_amp and self.device.type == "cuda" and not compute_greeks
        with torch.autocast("cuda", enabled=amp):
            for start in range(0, total, batch_size):
                end = min(total, start + batch_size)
                idx = torch.arange(start, end, device=self.device)
                i, j = idx // len(w), idx % len(w)
                wealth = w[j] * s[i]
                state = dict(w=wealth, a=a[j], v=v[i], r=r[i], tau=torch.full_like(wealth, net.dt))
                values = self._evaluate(net, state, p[j], compute_greeks, slope[j])
                for key, z in zip(names, values):
                    out[key][start:end] = z
        return {key: z.view(len(s), len(w)).cpu().numpy() for key, z in out.items()}

    def save(self, path):
        config = dict(contract=self.contract.to_dict(), hhw_params=self.hhw_params.to_dict(),
                      bounds=self.bounds.to_dict(), param_ranges=self.param_ranges.to_dict(),
                      hidden_dim=self.hidden_dim, num_layers=self.num_layers, arch=self.arch,
                      fast_fp32=self.fast_fp32, activation=self.activation,
                      baseline_mode=self.baseline_mode, baseline_kwargs=self.baseline_kwargs,
                      external_baseline=self.baseline_fn is not None and self.baseline_mode == "linear")
        torch.save(dict(config=config, weights=self.period_nets.state_dict(), history=self.history), path)

    @classmethod
    def load(cls, path, device=None, baseline_fn=None):
        data = torch.load(path, map_location="cpu", weights_only=True)
        config = data["config"]
        for key, typ in (("contract", GMWBContract), ("hhw_params", HestonHWParams),
                         ("bounds", DomainBounds), ("param_ranges", PINOParamRanges)):
            config[key] = typ(**config[key])
        config.setdefault("baseline_mode", "linear")
        if config.pop("external_baseline", False) and baseline_fn is None:
            raise ValueError("Supply the original baseline_fn for this checkpoint")
        model = cls(**config, device=device, baseline_fn=baseline_fn)
        model.period_nets.load_state_dict(data["weights"])
        model.history = data["history"]
        return model

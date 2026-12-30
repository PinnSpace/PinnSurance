"""Trajectory-weighted backward LM refinement for FP64 parametric GMWB networks."""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from inspect import Parameter, signature
from typing import Any

import fltorch as fl
import torch
from torch import Tensor

from pinnsurance.models.fl_qvi_pinn import _check_lm_options, _lm_solver, _stop_lm
from pinnsurance.models.pino import apply_impulse_operator_pino
from pinnsurance.models.pino_v4 import _arb_count, _check_refinement, _impulse


@torch.no_grad()
def sample_on_policy_trajectories(
    model, n_paths=1024, *, substeps_per_year=12, seed=2026, n_gamma: int = 41, refine_steps: int = 0,
    inception_share: float = .5,
) -> dict[int, dict[str, Tensor]]:
    """Return period -> {interior, terminal}, each FP64 (N, 10) on model.device.

    Columns are tau,w,a,v,r,alpha,g,kappa,x0,rho_sv. Interior rows are
    left endpoints (0 < tau <= dt), terminal rows are pre-action (tau=0)
    and empty at maturity. Occupancy is conditional on survival and stops
    at surrender. Only in-domain observations are retained, without clipping
    the simulated paths or changing the policy's inputs.
    """
    if not 0 <= inception_share <= 1:
        raise ValueError("inception_share must be in [0,1]")
    if n_paths < 1 or substeps_per_year <= 0:
        raise ValueError("Expected positive path count and substep frequency")
    _check_refinement(refine_steps)
    policy_options = {}
    if refine_steps or n_gamma != 41:
        policy_options["n_gamma"] = n_gamma
    if refine_steps:
        policy_options["refine_steps"] = refine_steps
    c, p, b = model.contract, model.hhw_params, model.bounds
    steps = math.ceil(c.dt * substeps_per_year)
    h = c.dt / steps
    gen = torch.Generator(device=model.device).manual_seed(seed)
    opts = dict(device=model.device, dtype=torch.float64)
    lo, hi = (torch.as_tensor(z, **opts) for z in model.param_ranges.as_bounds())
    # Independent Latin hypercube permutations keep every marginal stratified.
    u = torch.stack([torch.randperm(n_paths, device=model.device, generator=gen)
                     for _ in range(5)], 1)
    psi = lo + (hi - lo) * ((u + torch.rand(u.shape, generator=gen, **opts)) / n_paths)
    w = torch.full((n_paths,), c.w0, **opts)
    a = torch.full_like(w, c.a0_norm)
    n = int(n_paths * (1 - inception_share))
    w[:n].uniform_(b.w_min, b.w_max, generator=gen)
    a[:n].uniform_(b.a_min, b.a_max, generator=gen)
    v, r = torch.full_like(w, p.v0), torch.full_like(w, p.r0)
    decay = math.exp(-p.kappa_r * h)
    std = p.sigma_r * math.sqrt(-math.expm1(-2*p.kappa_r*h)/(2*p.kappa_r)
                                if p.kappa_r else h)
    # Factor the fixed (equity, rate) pair first, then each contract's variance.
    sr = math.sqrt(1 - p.rho_sr**2)
    rho = psi[:, 4]
    cross = (p.rho_vr - rho*p.rho_sr) / sr if sr else torch.zeros_like(rho)
    rest = 1 - rho.square() - cross.square()
    if (rest < -1e-12).any() or (not sr and (rho*p.rho_sr != p.rho_vr).any()):
        raise ValueError("Inconsistent Heston/Hull-White correlations")
    factors = torch.stack((rho, cross, rest.clamp_min(0).sqrt()), 1)
    lower = w.new_tensor([b.w_min, b.a_min, b.v_min, b.r_min])
    upper = w.new_tensor([b.w_max, b.a_max, b.v_max, b.r_max])

    def observe(tau):
        state = torch.stack((w, a, v.relu(), r), 1)
        valid = ((state >= lower) & (state <= upper)).all(1)
        return torch.cat((torch.full_like(w[:, None], tau), state, psi), 1)[valid]

    paths = {}
    for k in range(1, c.n_periods + 1):
        interior = []
        for j in range(steps):
            interior.append(observe((steps-j)*h))
            shocks = torch.randn((len(w), 3), generator=gen, **opts)
            zs = shocks[:, 0]
            zr = p.rho_sr * zs + sr * shocks[:, 1]
            zv = (shocks * factors).sum(1)
            vp = v.relu()
            vol = (vp*h).sqrt()
            w = w * ((r - psi[:, 0] - .5*vp)*h + vol*zs).exp()
            v = v + p.kappa_v*(p.theta_v - vp)*h + p.xi*vol*zv
            r = p.theta_r + (r - p.theta_r)*decay + std*zr
        v = v.relu()
        terminal = observe(0.) if k < c.n_periods else psi.new_empty((0, 10))
        paths[k] = dict(interior=torch.cat(interior), terminal=terminal)
        if k < c.n_periods and len(w):
            gamma, surrender = model.policy_fn(k, w, a, v, r, psi, **policy_options)
            keep = ~surrender.reshape(-1).bool()
            gamma = gamma.reshape(-1)
            w, a = (w - gamma).relu()[keep], (a - gamma).relu()[keep]
            v, r, psi, factors = (z[keep] for z in (v, r, psi, factors))
    return paths


# Keeps the untouched test streams away from the training and validation seeds.
_TEST_SEED_OFFSET = 99_991


@contextmanager
def _shared_continuation(model, continuation):
    """Make ``model`` reuse one frozen next-period continuation while a pool is built."""
    model._continuation = lambda k: continuation
    try:
        yield
    finally:
        del model._continuation


@torch.no_grad()
def _mixed_pool(model, k, paths, sizes, fraction, seed, *, n_gamma: int = 41,
                refine_steps: int = 0, w_no_arb: float = 0., n_no_arb: int | None = None,
                continuation=None):
    options = dict(refine_steps=refine_steps, no_arb=w_no_arb > 0, n_no_arb=n_no_arb)
    # Minimal providers may only accept the original positional arguments.
    params = signature(model._make_pool).parameters
    if not any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
        options = {key: value for key, value in options.items() if key in params}
    pool = model._make_pool(k, *sizes, n_gamma, seed, **options)
    if not fraction:
        return pool
    gen = torch.Generator(device=model.device).manual_seed(seed + 1)

    def mix(global_rows, visited):
        n = round(fraction * len(global_rows))
        if not n or not len(visited):
            return global_rows
        if n <= len(visited):
            idx = torch.randperm(len(visited), device=model.device, generator=gen)[:n]
        else:
            idx = torch.randint(len(visited), (n,), device=model.device, generator=gen)
        return torch.cat((global_rows[n:], visited[idx]))

    x = mix(pool.interior.x, paths["interior"])
    if x is not pool.interior.x:
        if w_no_arb > 0:
            n = _arb_count(len(x), n_no_arb)
            if n < len(x):
                # Keep both visited and global states represented in the prefix.
                x = x[torch.randperm(len(x), device=model.device, generator=gen)]
            pool = pool._replace(arb_base=model._base_slopes(model.period_nets[str(k)], x[:n]))
        pool = pool._replace(interior=model._pde_rows(k, x))
    term = mix(pool.term, paths["terminal"])
    if k < model.contract.n_periods and term is not pool.term:
        psi = term[:, 5:]
        args = (continuation or model._continuation(k), *term[:, 1:5].unbind(1), psi, model.contract.dt, n_gamma)
        value = (_impulse(*args, refine_steps) if refine_steps else apply_impulse_operator_pino(*args))[0]
        base = model.period_nets[str(k)].baseline(*term[:, :5].unbind(1), psi)
        pool = pool._replace(term=term, target=value - base.reshape(-1))
    return pool


def polish_pino_on_policy_trajectories(
    model, *, n_paths=2048, polish_steps=10, n_pde=1024, n_term=1024, n_bc=96,
    on_policy_fraction=0.5, solver="auto", seed=2026, n_gamma: int = 41, refine_steps: int = 0,
    w_no_arb: float = 0., n_no_arb: int | None = None, geodesic: bool = False,
    inception_share: float = 1., w_interior: float = 1.,
    w_term=25., w_w0=2., w_wmax=1., w_a0=10., w_zero=20., n_test_paths: int | None = None,
) -> dict[str, Any]:
    """Refine in place and return held-out metrics under result['periods'][k].

    By default every visited trajectory starts at contract inception. The
    remaining global Sobol pool retains coverage away from the policy.
    Set inception_share=.5 for the original half-random initial states.
    w_interior weights the PDE block independently of anniversary errors.

    Freeze occupancy under the incoming policy. Use independent training and
    validation paths, filling empty strata from global Sobol rows. Both pools
    use the best retained next-period continuation. Maturity has no impulse
    defect because the model enforces its payoff analytically.

    The validation pool selects the retained iterate, so its improvement is
    optimistic. A third pool, on independent paths seeded with seed + 99991, is
    evaluated once before and once after each period's polish and never affects
    selection. n_test_paths defaults to 16384, or 8 * n_paths for smaller runs.
    """
    sizes = n_pde, n_term, n_bc
    if n_test_paths is None:
        n_test_paths = min(16_384, 8 * n_paths)
    if min(*sizes, n_paths, n_test_paths) < 1 or polish_steps < 0 or not 0 <= on_policy_fraction <= 1:
        raise ValueError("Expected positive sizes, nonnegative steps and fraction in [0,1]")
    _check_lm_options(refine_steps, solver)
    n_arb = _arb_count(n_pde, n_no_arb)
    weights = dict(interior=w_interior, w0=w_w0, wmax=w_wmax, a0=w_a0, zero=w_zero, terminal=w_term)
    if w_no_arb:
        weights["no_arb"] = w_no_arb
    if any(not math.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("Residual weights must be finite and nonnegative")
    policy = dict(n_gamma=n_gamma, refine_steps=refine_steps)
    sampling = dict(inception_share=inception_share, **policy)
    train, valid = (sample_on_policy_trajectories(model, n_paths, seed=seed+i, **sampling)
                    if on_policy_fraction else {} for i in range(2))
    test_seed = seed + _TEST_SEED_OFFSET
    test = sample_on_policy_trajectories(model, n_test_paths, seed=test_seed, **sampling) if on_policy_fraction else {}
    periods = {}
    m = model.contract.n_periods
    for k in range(m, 0, -1):
        net = model.period_nets[str(k)]
        options = dict(w_no_arb=w_no_arb, n_no_arb=n_no_arb, **policy)
        frozen = model._continuation(k) if k < m else None
        pool = _mixed_pool(model, k, train.get(k), sizes, on_policy_fraction, seed+4*k, **options)
        held = _mixed_pool(model, k, valid.get(k), sizes, on_policy_fraction, seed+4*k+2,
                           continuation=frozen, **options)
        with _shared_continuation(model, frozen) if k < m else nullcontext():
            untouched = _mixed_pool(model, k, test.get(k), sizes, on_policy_fraction, test_seed+4*k,
                                    continuation=frozen, **options)

        @torch.no_grad()
        def validate(data=held):
            return sum(z.square().mean() for z in model._weighted(k, data, weights).values()).item()

        @torch.no_grad()
        def rmse(data=held):
            errors = model._errors(k, data)
            pde = errors["interior"].square().mean().sqrt().item()
            term = errors["terminal"].square().mean().sqrt().item() if "terminal" in errors else 0.
            signed = (errors["interior"].mean().item(),
                      errors["terminal"].mean().item() if "terminal" in errors else 0.)
            return pde, term, signed

        rows = n_pde + (n_arb if w_no_arb else 0) + 4*n_bc + (n_term if k < m else 0)
        method = _lm_solver(net, rows, solver)
        opt = fl.LevenbergMarquardt(net, damping="auto", scaling="identity", solver=method,
                                    jacobian="layerwise", solve_dtype=torch.float64, geodesic=geodesic)
        before = best = validate()
        pde_before, term_before, _ = rmse()
        pre_test = validate(untouched)
        pre_test_pde, pre_test_term, pre_signed = rmse(untouched)
        best_step = 0
        opt_state = deepcopy(opt.state_dict())
        state = deepcopy(net.state_dict())
        rejected = 0
        try:
            for step in range(1, polish_steps + 1):
                info = opt.step(lambda: model._weighted(k, pool, weights))
                if opt.jacobian != "layerwise":
                    raise RuntimeError("Unexpected LM Jacobian fallback")
                candidate = validate()
                if math.isfinite(candidate) and candidate < best:
                    best, state = candidate, deepcopy(net.state_dict())
                    opt_state = deepcopy(opt.state_dict())
                    best_step = step
                if info is not None:
                    rejected = 0 if info.accepted else rejected + 1
                    if _stop_lm(info, rejected, 1e-12):
                        break
        finally:
            net.load_state_dict(state)
            opt.load_state_dict(opt_state)
        pde_after, term_after, _ = rmse()
        post_test = validate(untouched)
        post_test_pde, post_test_term, post_signed = rmse(untouched)
        periods[k] = dict(before_loss=before, after_loss=best,
                          best_step=best_step,
                          pre_test_pde_mean=pre_signed[0], post_test_pde_mean=post_signed[0],
                          pre_test_term_mean=pre_signed[1], post_test_term_mean=post_signed[1],
                          pre_test_term_rmse=pre_test_term, post_test_term_rmse=post_test_term,
                          accepted=best < before, jacobian=opt.jacobian, solver=method,
                          pde_rmse_before=pde_before, pde_rmse_after=pde_after,
                          term_rmse_before=term_before, term_rmse_after=term_after,
                          pre_test_loss=pre_test, post_test_loss=post_test,
                          test_loss_ratio=post_test / pre_test if pre_test else 1.,
                          pre_test_pde_rmse=pre_test_pde, post_test_pde_rmse=post_test_pde)
    return {"periods": periods, "n_test_paths": n_test_paths, "test_seed": test_seed}

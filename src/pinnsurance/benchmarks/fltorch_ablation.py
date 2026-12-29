"""Systematic fltorch architecture, solver, preconditioner, and NTK-balancing ablation.

Benchmarks ``fltorch`` neural network architectures, Levenberg-Marquardt linear solvers,
Krylov preconditioners, geodesic acceleration, and NTK residual-block balancing on the
final-period 2D Black-Scholes GMWB PDE (t in [T - dt, T], local backward time tau = T - t
in [0, dt]), ground-truthed against :class:`pinnsurance.solvers.fd_2d.FD2DSolver`.

PDE formulation on tau in [0, dt], w in [0, w_max], a in [0, a_max]:
    dV/dtau = 0.5 * sigma^2 * w^2 * V_ww + (r - alpha) * w * V_w - (r + lam) * V + lam * w

Terminal and boundary conditions:
    tau = 0:      V(0, w, a) = max(w, a - kappa * max(a - G, 0))
    w = 0:        V(tau, 0, a) = exp(-(r + lam) * tau) * (a - kappa * max(a - G, 0))
    w = w_max:    V_ww(tau, w_max, a) = 0
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
import tracemalloc
from typing import Any, Sequence

import fltorch as fl
import numpy as np
import torch
from torch import Tensor, nn

from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    get_device,
    set_seed,
    terminal_payoff,
)

__all__ = [
    "ARCHITECTURES",
    "AblationConfig",
    "build_ablation_model",
    "count_parameters",
    "default_ablation_configs",
    "format_ablation_markdown",
    "run_fltorch_ablation",
]

ARCHITECTURES: tuple[str, ...] = ("mlp", "modified_mlp", "rwf_mlp", "fourier_mlp")

_ACTIVATION_FACTORIES: dict[str, type[nn.Module]] = {
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "mish": nn.Mish,
}


@dataclass(frozen=True)
class AblationConfig:
    """Configuration for a single fltorch ablation run."""

    name: str
    arch: str = "modified_mlp"
    solver: str = "auto"
    precond: str = "auto"
    geodesic: bool = False
    ntk_balanced: bool = False
    width: int | None = None
    depth: int | None = None
    activation: str = "silu"
    max_steps: int | None = None
    cg_max_iters: int = 16
    cg_nystrom_rank: int = 24
    ntk_refresh_every: int = 5
    fourier_features: int = 16
    fourier_scale: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _ModePreset:
    width: int
    exact_width: int
    depth: int
    exact_depth: int
    max_steps: int
    n_pde: int
    n_term: int
    n_bc_w0: int
    n_bc_wmax: int
    fd_n_w: int
    fd_n_a: int
    fd_n_tau: int
    eval_n_w: int
    eval_n_a: int
    fourier_features: int


_MODE_PRESETS: dict[str, _ModePreset] = {
    "quick": _ModePreset(
        width=16,
        exact_width=12,
        depth=2,
        exact_depth=2,
        max_steps=8,
        n_pde=128,
        n_term=64,
        n_bc_w0=32,
        n_bc_wmax=32,
        fd_n_w=81,
        fd_n_a=31,
        fd_n_tau=20,
        eval_n_w=31,
        eval_n_a=15,
        fourier_features=12,
    ),
    "standard": _ModePreset(
        width=32,
        exact_width=20,
        depth=3,
        exact_depth=2,
        max_steps=25,
        n_pde=512,
        n_term=256,
        n_bc_w0=128,
        n_bc_wmax=128,
        fd_n_w=161,
        fd_n_a=61,
        fd_n_tau=40,
        eval_n_w=61,
        eval_n_a=29,
        fourier_features=16,
    ),
}


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "sin":
        return fl.Sin()
    if key not in _ACTIVATION_FACTORIES:
        raise ValueError(
            f"Unknown activation {name!r}; choose from {sorted((*_ACTIVATION_FACTORIES, 'sin'))}"
        )
    return _ACTIVATION_FACTORIES[key]()


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in ``model``."""
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


def build_ablation_model(
    arch: str,
    width: int = 32,
    depth: int = 3,
    activation: str = "silu",
    *,
    fourier_features: int = 16,
    fourier_scale: float = 0.5,
    dt: float = 1.0,
    w_max: float = 4.0,
    a_max: float = 1.5,
    seed: int | None = None,
) -> nn.Module:
    """Build one of the 4 ``fltorch`` architectures mapping ``(tau, w, a) -> V``.

    Wraps the core network in :class:`fltorch.AffineModel` so inputs on
    ``[0, dt] x [0, w_max] x [0, a_max]`` are mapped to ``[-1, 1]^3`` before
    entering the network.
    """
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown arch {arch!r}; expected one of {ARCHITECTURES}")
    if width < 2:
        raise ValueError(f"width must be >= 2, got {width}")
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")

    if seed is not None:
        torch.manual_seed(seed)

    hidden = [int(width)] * int(depth)
    if arch == "mlp":
        core: nn.Module = fl.mlp([3, *hidden, 1], activation=activation)
    elif arch == "modified_mlp":
        core = fl.ModifiedMLP([3, *hidden, 1], activation=activation)
    elif arch == "rwf_mlp":
        sizes = [3, *hidden, 1]
        layers: list[nn.Module] = []
        for idx, (in_dim, out_dim) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            layers.append(fl.RWFLinear(in_dim, out_dim))
            if idx < len(sizes) - 2:
                layers.append(_make_activation(activation))
        core = nn.Sequential(*layers)
    elif arch == "fourier_mlp":
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed + 1009)
        ff = fl.FourierFeatures(3, int(fourier_features), scale=float(fourier_scale), generator=gen)
        core = nn.Sequential(
            ff,
            fl.mlp([ff.out_features, *hidden, 1], activation=activation),
        )
    else:  # pragma: no cover - guarded above
        raise ValueError(f"Unknown arch {arch!r}")

    x_mean = [0.5 * float(dt), 0.5 * float(w_max), 0.5 * float(a_max)]
    x_scale = [0.5 * float(dt), 0.5 * float(w_max), 0.5 * float(a_max)]
    return fl.AffineModel(core, x_mean, x_scale, [0.0], [1.0])


def default_ablation_configs(mode: str = "quick") -> list[AblationConfig]:
    """Return the systematic architecture, solver, preconditioner, and NTK ablation suite."""
    if mode not in _MODE_PRESETS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(_MODE_PRESETS)}")
    p = _MODE_PRESETS[mode]
    return [
        # 1. Architecture ablation (shared solver="auto")
        AblationConfig(
            name="mlp",
            arch="mlp",
            solver="auto",
            precond="auto",
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
        ),
        AblationConfig(
            name="modified_mlp",
            arch="modified_mlp",
            solver="auto",
            precond="auto",
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
        ),
        AblationConfig(
            name="rwf_mlp",
            arch="rwf_mlp",
            solver="auto",
            precond="auto",
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
        ),
        AblationConfig(
            name="fourier_mlp",
            arch="fourier_mlp",
            solver="auto",
            precond="auto",
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
            fourier_features=p.fourier_features,
        ),
        # 2. Solver / preconditioner / feature ablation
        AblationConfig(
            name="lm_auto",
            arch="modified_mlp",
            solver="auto",
            precond="auto",
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
        ),
        AblationConfig(
            name="lm_exact",
            arch="mlp",
            solver="exact",
            precond="auto",
            width=p.exact_width,
            depth=p.exact_depth,
            max_steps=p.max_steps,
        ),
        AblationConfig(
            name="lm_woodbury",
            arch="modified_mlp",
            solver="woodbury",
            precond="auto",
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
        ),
        AblationConfig(
            name="lm_cg_kfac",
            arch="modified_mlp",
            solver="cg",
            precond="kfac",
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
            cg_max_iters=16,
        ),
        AblationConfig(
            name="lm_cg_nystrom",
            arch="modified_mlp",
            solver="cg",
            precond="nystrom",
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
            cg_max_iters=16,
            cg_nystrom_rank=min(24, p.width),
        ),
        AblationConfig(
            name="lm_geodesic",
            arch="modified_mlp",
            solver="auto",
            precond="auto",
            geodesic=True,
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
        ),
        AblationConfig(
            name="lm_ntk_balance",
            arch="modified_mlp",
            solver="auto",
            precond="auto",
            ntk_balanced=True,
            width=p.width,
            depth=p.depth,
            max_steps=p.max_steps,
            ntk_refresh_every=max(2, p.max_steps // 2),
        ),
    ]


def _resolve_configs(
    configs: Sequence[AblationConfig | str | dict[str, Any]] | None,
    mode: str,
) -> list[AblationConfig]:
    defaults = default_ablation_configs(mode)
    if configs is None:
        return defaults
    by_name = {cfg.name: cfg for cfg in defaults}
    resolved: list[AblationConfig] = []
    for item in configs:
        if isinstance(item, AblationConfig):
            resolved.append(item)
        elif isinstance(item, str):
            if item not in by_name:
                raise ValueError(f"Unknown config name {item!r}; available: {sorted(by_name)}")
            resolved.append(by_name[item])
        elif isinstance(item, dict):
            resolved.append(AblationConfig(**item))
        else:
            raise TypeError(f"Unsupported config entry type: {type(item)!r}")
    return resolved


def _sample_collocation(
    contract: GMWBContract,
    bs_params: BlackScholesParams,
    bounds: DomainBounds,
    preset: _ModePreset,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    """Generate identical deterministic collocation points for all ablation configs."""
    rng = np.random.default_rng(seed)
    dt = contract.dt
    w_max = bounds.w_max
    a_max = bounds.a_max
    r = bs_params.r
    lam = bs_params.mortality_rate

    # Interior PDE points: cluster 65% in [0, 2.0] around the payoff kink and 35% in [2.0, w_max]
    n_pde = preset.n_pde
    n_low = int(round(0.65 * n_pde))
    n_high = n_pde - n_low
    w_pde = np.concatenate(
        [
            rng.uniform(0.0, min(2.0, w_max), size=n_low),
            rng.uniform(min(2.0, w_max), w_max, size=n_high),
        ]
    )
    rng.shuffle(w_pde)
    tau_pde = rng.uniform(0.0, dt, size=n_pde)
    a_pde = rng.uniform(0.0, a_max, size=n_pde)
    x_pde = np.stack([tau_pde, w_pde, a_pde], axis=-1)

    # Terminal condition points at tau = 0
    n_term = preset.n_term
    n_term_low = int(round(0.65 * n_term))
    w_term = np.concatenate(
        [
            rng.uniform(0.0, min(2.0, w_max), size=n_term_low),
            rng.uniform(min(2.0, w_max), w_max, size=n_term - n_term_low),
        ]
    )
    a_term = rng.uniform(0.0, a_max, size=n_term)
    x_term = np.stack([np.zeros(n_term), w_term, a_term], axis=-1)
    v_term = terminal_payoff(w_term, a_term, contract.g_step, contract.surrender_penalty)

    # Lower boundary w = 0: exact analytical ODE solution V(tau, 0, a) = exp(-(r+lam)*tau) * V(0, 0, a)
    n_w0 = preset.n_bc_w0
    tau_w0 = rng.uniform(0.0, dt, size=n_w0)
    a_w0 = rng.uniform(0.0, a_max, size=n_w0)
    x_bc_w0 = np.stack([tau_w0, np.zeros(n_w0), a_w0], axis=-1)
    v_bc_w0 = np.exp(-(r + lam) * tau_w0) * terminal_payoff(
        np.zeros(n_w0), a_w0, contract.g_step, contract.surrender_penalty
    )

    # Upper boundary w = w_max: V_ww(tau, w_max, a) = 0
    n_wmax = preset.n_bc_wmax
    tau_wmax = rng.uniform(0.0, dt, size=n_wmax)
    a_wmax = rng.uniform(0.0, a_max, size=n_wmax)
    x_bc_wmax = np.stack([tau_wmax, np.full(n_wmax, w_max), a_wmax], axis=-1)

    def _to_t(arr: np.ndarray) -> Tensor:
        return torch.as_tensor(arr, dtype=dtype, device=device)

    x_pde_t = _to_t(x_pde)
    w_pde_col = x_pde_t[:, 1:2]
    A_pde = (bs_params.sigma ** 2) * (w_pde_col ** 2)
    drift_pde = (r - contract.fee_rate) * w_pde_col
    A_wmax = torch.full((1,), 2.0, dtype=dtype, device=device)

    return {
        "x_pde": x_pde_t,
        "A_pde": A_pde,
        "drift_pde": drift_pde,
        "x_term": _to_t(x_term),
        "v_term": _to_t(v_term),
        "x_bc_w0": _to_t(x_bc_w0),
        "v_bc_w0": _to_t(v_bc_w0),
        "x_bc_wmax": _to_t(x_bc_wmax),
        "A_wmax": A_wmax,
    }


def _make_residual_closure(
    model: nn.Module,
    colloc: dict[str, Tensor],
    bs_params: BlackScholesParams,
) -> Any:
    r_plus_lam = float(bs_params.r + bs_params.mortality_rate)
    lam = float(bs_params.mortality_rate)
    x_pde = colloc["x_pde"]
    w_pde = x_pde[:, 1]
    A_pde = colloc["A_pde"]
    drift_pde = colloc["drift_pde"]
    x_term = colloc["x_term"]
    v_term = colloc["v_term"]
    x_bc_w0 = colloc["x_bc_w0"]
    v_bc_w0 = colloc["v_bc_w0"]
    x_bc_wmax = colloc["x_bc_wmax"]
    A_wmax = colloc["A_wmax"]

    def residuals() -> dict[str, Tensor]:
        out = fl.forward_operator(
            model, x_pde, A=A_pde, drift=drift_pde, dims=[1], grad=True
        )
        # Always slice [:, 0] / [:, 0, 0] to avoid (N, N) broadcasting!
        r_pde = out.grad[:, 0, 0] - out.lap[:, 0] + r_plus_lam * out.value[:, 0] - lam * w_pde
        r_term = model(x_term)[:, 0] - v_term
        r_bc_w0 = model(x_bc_w0)[:, 0] - v_bc_w0
        out_wmax = fl.forward_operator(
            model, x_bc_wmax, A=A_wmax, dims=[1], grad=False
        )
        r_bc_wmax = out_wmax.lap[:, 0]
        return {
            "pde": r_pde,
            "term": r_term,
            "bc_w0": r_bc_w0,
            "bc_wmax": r_bc_wmax,
        }

    return residuals


def _evaluate_unweighted_losses(
    model: nn.Module,
    colloc: dict[str, Tensor],
    bs_params: BlackScholesParams,
) -> tuple[float, float, float, float]:
    """Compute unweighted (final_loss, pde_loss, term_loss, bc_loss)."""
    closure = _make_residual_closure(model, colloc, bs_params)
    with torch.no_grad():
        blocks = closure()
        pde_loss = float(blocks["pde"].square().mean().item())
        term_loss = float(blocks["term"].square().mean().item())
        bc_w0_loss = float(blocks["bc_w0"].square().mean().item())
        bc_wmax_loss = float(blocks["bc_wmax"].square().mean().item())
        bc_loss = bc_w0_loss + bc_wmax_loss
        final_loss = pde_loss + term_loss + bc_loss
    return final_loss, pde_loss, term_loss, bc_loss


def _solve_fd_reference(
    contract: GMWBContract,
    bs_params: BlackScholesParams,
    bounds: DomainBounds,
    preset: _ModePreset,
) -> tuple[FD2DSolver, np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Solve FD2DSolver once and build the held-out evaluation grid at t = T - dt."""
    t0 = time.perf_counter()
    fd = FD2DSolver(
        contract=contract,
        bs_params=bs_params,
        bounds=bounds,
        n_w=preset.fd_n_w,
        n_a=preset.fd_n_a,
        n_tau=preset.fd_n_tau,
    )
    fd.solve()
    solve_time_s = time.perf_counter() - t0

    t_eval = float(contract.maturity - contract.dt)
    side = "plus" if contract.n_periods > 1 else "minus"

    w_eval = np.linspace(0.0, 3.0, preset.eval_n_w, dtype=np.float64)
    a_eval = np.linspace(0.1, 1.5, preset.eval_n_a, dtype=np.float64)
    ww, aa = np.meshgrid(w_eval, a_eval, indexing="ij")
    x_eval_np = np.stack(
        [np.full(ww.size, contract.dt, dtype=np.float64), ww.ravel(), aa.ravel()],
        axis=-1,
    )
    v_fd_grid = np.asarray(fd.eval_value(t_eval, ww.ravel(), aa.ravel(), side=side), dtype=np.float64)
    v_fd_inception = float(fd.eval_value(t_eval, 1.0, 1.0, side=side))

    # Verify FD consistency against exact w = 0 ODE at (t = T - dt, w = 0, a = 1.0)
    v_fd_w0_a1 = float(fd.eval_value(t_eval, 0.0, 1.0, side=side))
    v_exact_w0_a1 = float(
        math.exp(-(bs_params.r + bs_params.mortality_rate) * contract.dt)
        * float(terminal_payoff(0.0, 1.0, contract.g_step, contract.surrender_penalty))
    )
    w0_ode_err_bps = 1e4 * abs(v_fd_w0_a1 - v_exact_w0_a1)

    # Verify terminal condition at t = T (tau = 0) on the FD grid nodes
    v_fd_term = fd.V_grids[contract.n_periods][0]
    v_exact_term = np.asarray(
        terminal_payoff(
            fd.w_grid[:, None],
            fd.a_grid[None, :],
            contract.g_step,
            contract.surrender_penalty,
        ),
        dtype=np.float64,
    )
    fd_term_max_err_bps = float(1e4 * np.max(np.abs(v_fd_term - v_exact_term)))

    fd_meta: dict[str, Any] = {
        "t_eval": t_eval,
        "tau_eval": float(contract.dt),
        "side": side,
        "n_w": preset.fd_n_w,
        "n_a": preset.fd_n_a,
        "n_tau": preset.fd_n_tau,
        "eval_grid_shape": [preset.eval_n_w, preset.eval_n_a],
        "eval_n_points": int(ww.size),
        "v_inception_slice": v_fd_inception,
        "v_w0_a1_fd": v_fd_w0_a1,
        "v_w0_a1_exact": v_exact_w0_a1,
        "w0_ode_err_bps": w0_ode_err_bps,
        "fd_term_max_err_bps": fd_term_max_err_bps,
        "solve_time_s": float(solve_time_s),
    }
    return fd, x_eval_np, v_fd_grid, v_fd_inception, fd_meta


def _run_single_config(
    cfg: AblationConfig,
    preset: _ModePreset,
    contract: GMWBContract,
    bs_params: BlackScholesParams,
    bounds: DomainBounds,
    colloc: dict[str, Tensor],
    x_eval_t: Tensor,
    x_inception_t: Tensor,
    v_fd_grid: np.ndarray,
    v_fd_inception: float,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> dict[str, Any]:
    width = cfg.width if cfg.width is not None else (preset.exact_width if cfg.solver == "exact" else preset.width)
    depth = cfg.depth if cfg.depth is not None else (preset.exact_depth if cfg.solver == "exact" else preset.depth)
    max_steps = cfg.max_steps if cfg.max_steps is not None else preset.max_steps

    base_record: dict[str, Any] = {
        "name": cfg.name,
        "arch": cfg.arch,
        "solver": cfg.solver,
        "precond": cfg.precond,
        "geodesic": bool(cfg.geodesic),
        "ntk_balanced": bool(cfg.ntk_balanced),
        "n_params": 0,
        "steps": 0,
        "accepted_steps": 0,
        "runtime_s": 0.0,
        "ms_per_step": 0.0,
        "final_loss": float("nan"),
        "pde_loss": float("nan"),
        "term_loss": float("nan"),
        "bc_loss": float("nan"),
        "fd_median_bps": float("nan"),
        "fd_mean_abs_bps": float("nan"),
        "fd_max_abs_bps": float("nan"),
        "fd_rmse_bps": float("nan"),
        "inception_slice_err_bps": float("nan"),
        "peak_mem_mb": 0.0,
        "status": "error",
        "error_msg": None,
    }

    is_cuda = device.type == "cuda"
    use_tracemalloc = not is_cuda and not tracemalloc.is_tracing()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    elif use_tracemalloc:
        tracemalloc.start()

    t0 = time.perf_counter()
    try:
        set_seed(seed)
        model = build_ablation_model(
            cfg.arch,
            width=width,
            depth=depth,
            activation=cfg.activation,
            fourier_features=cfg.fourier_features,
            fourier_scale=cfg.fourier_scale,
            dt=contract.dt,
            w_max=bounds.w_max,
            a_max=bounds.a_max,
            seed=seed,
        ).to(device=device, dtype=dtype)
        n_params = count_parameters(model)
        base_record["n_params"] = n_params

        raw_closure = _make_residual_closure(model, colloc, bs_params)

        opt = fl.LevenbergMarquardt(
            model,
            damping="auto",
            solver=cfg.solver,
            cg_precond=cfg.precond,
            cg_max_iters=cfg.cg_max_iters,
            cg_nystrom_rank=cfg.cg_nystrom_rank,
            geodesic=cfg.geodesic,
            solve_dtype=torch.float64,
        )

        ntk_weights: dict[str, float] | None = None
        active_closure = raw_closure
        steps_run = 0
        accepted_steps = 0

        for step_idx in range(max_steps):
            if cfg.ntk_balanced and (
                ntk_weights is None
                or (cfg.ntk_refresh_every > 0 and step_idx % cfg.ntk_refresh_every == 0)
            ):
                ntk_weights = fl.balance_blocks(
                    model,
                    raw_closure,
                    method="ntk",
                    prev=ntk_weights,
                )
                sqrt_w = {k: math.sqrt(float(v)) for k, v in ntk_weights.items()}

                def _weighted_closure(sw: dict[str, float] = sqrt_w) -> dict[str, Tensor]:
                    raw = raw_closure()
                    return {k: sw[k] * v for k, v in raw.items()}

                active_closure = _weighted_closure
                if step_idx > 0:
                    opt.reset("auto")

            info = opt.step(active_closure)
            steps_run += 1
            if info.accepted:
                accepted_steps += 1
            if not math.isfinite(info.loss):
                raise FloatingPointError(f"Non-finite loss at step {step_idx}: {info.loss}")

        if is_cuda:
            torch.cuda.synchronize(device)
        runtime_s = time.perf_counter() - t0

        final_loss, pde_loss, term_loss, bc_loss = _evaluate_unweighted_losses(
            model, colloc, bs_params
        )

        with torch.no_grad():
            v_pred_grid = model(x_eval_t)[:, 0].detach().cpu().numpy().astype(np.float64)
            v_pred_inc = float(model(x_inception_t)[0, 0].detach().cpu().item())

        abs_err_bps = 1e4 * np.abs(v_pred_grid - v_fd_grid)
        fd_median_bps = float(np.median(abs_err_bps))
        fd_mean_abs_bps = float(np.mean(abs_err_bps))
        fd_max_abs_bps = float(np.max(abs_err_bps))
        fd_rmse_bps = float(np.sqrt(np.mean(abs_err_bps ** 2)))
        inception_slice_err_bps = 1e4 * abs(v_pred_inc - v_fd_inception)

        if is_cuda:
            peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        elif use_tracemalloc:
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_mem_mb = float(peak_bytes / (1024.0 ** 2))
        else:
            peak_mem_mb = 0.0

        base_record.update(
            {
                "steps": steps_run,
                "accepted_steps": accepted_steps,
                "runtime_s": float(runtime_s),
                "ms_per_step": float(1e3 * runtime_s / max(steps_run, 1)),
                "final_loss": final_loss,
                "pde_loss": pde_loss,
                "term_loss": term_loss,
                "bc_loss": bc_loss,
                "fd_median_bps": fd_median_bps,
                "fd_mean_abs_bps": fd_mean_abs_bps,
                "fd_max_abs_bps": fd_max_abs_bps,
                "fd_rmse_bps": fd_rmse_bps,
                "inception_slice_err_bps": float(inception_slice_err_bps),
                "peak_mem_mb": peak_mem_mb,
                "status": "ok",
                "error_msg": None,
            }
        )
    except Exception as exc:  # pragma: no cover - recorded accurately without silent skip
        runtime_s = time.perf_counter() - t0
        base_record["runtime_s"] = float(runtime_s)
        base_record["status"] = "error"
        base_record["error_msg"] = f"{type(exc).__name__}: {exc}"
    finally:
        if use_tracemalloc and tracemalloc.is_tracing():
            tracemalloc.stop()

    return base_record


def run_fltorch_ablation(
    mode: str = "quick",
    device: str | torch.device | None = None,
    seed: int = 2026,
    configs: Sequence[AblationConfig | str | dict[str, Any]] | None = None,
    contract: GMWBContract | None = None,
    bs_params: BlackScholesParams | None = None,
) -> dict[str, Any]:
    """Run the systematic ``fltorch`` ablation benchmark against :class:`FD2DSolver`.

    Parameters
    ----------
    mode : {"quick", "standard"}
        Preset controlling network widths, collocation counts, FD resolution, and step budget.
    device : str | torch.device | None
        Target compute device; defaults to CUDA if available, otherwise CPU.
    seed : int
        Master RNG seed shared across collocation sampling and model initializations.
    configs : sequence of AblationConfig | str | dict, optional
        Subset or custom list of ablation configurations. Defaults to
        :func:`default_ablation_configs(mode)`.
    contract : GMWBContract, optional
        GMWB contract specification.
    bs_params : BlackScholesParams, optional
        Black-Scholes market parameters.

    Returns
    -------
    dict[str, Any]
        JSON-serializable ablation report containing ``mode``, ``device``, ``dtype``,
        ``seed``, ``fd_reference``, ``results``, ``best_by_median_bps``,
        ``best_by_speed``, and ``total_runtime_s``.
    """
    if mode not in _MODE_PRESETS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(_MODE_PRESETS)}")

    t_start = time.perf_counter()
    preset = _MODE_PRESETS[mode]
    dev = get_device(prefer_cuda=True) if device is None else torch.device(device)
    dtype = torch.float64
    c = contract if contract is not None else GMWBContract()
    bs = bs_params if bs_params is not None else BlackScholesParams()
    bounds = DomainBounds(w_min=0.0, w_max=4.0, a_min=0.0, a_max=1.5)

    resolved_configs = _resolve_configs(configs, mode)

    _, x_eval_np, v_fd_grid, v_fd_inception, fd_meta = _solve_fd_reference(
        c, bs, bounds, preset
    )

    colloc = _sample_collocation(c, bs, bounds, preset, seed, dev, dtype)
    x_eval_t = torch.as_tensor(x_eval_np, dtype=dtype, device=dev)
    x_inception_t = torch.tensor([[c.dt, 1.0, 1.0]], dtype=dtype, device=dev)

    results: list[dict[str, Any]] = []
    for cfg in resolved_configs:
        rec = _run_single_config(
            cfg=cfg,
            preset=preset,
            contract=c,
            bs_params=bs,
            bounds=bounds,
            colloc=colloc,
            x_eval_t=x_eval_t,
            x_inception_t=x_inception_t,
            v_fd_grid=v_fd_grid,
            v_fd_inception=v_fd_inception,
            device=dev,
            dtype=dtype,
            seed=seed,
        )
        results.append(rec)

    ok_runs = [r for r in results if r["status"] == "ok" and math.isfinite(r["fd_median_bps"])]
    best_by_median_bps = (
        min(ok_runs, key=lambda r: r["fd_median_bps"])["name"] if ok_runs else None
    )
    best_by_speed = (
        min(ok_runs, key=lambda r: r["ms_per_step"])["name"] if ok_runs else None
    )
    total_runtime_s = float(time.perf_counter() - t_start)

    return {
        "mode": mode,
        "device": str(dev),
        "dtype": str(dtype),
        "seed": int(seed),
        "fd_reference": fd_meta,
        "results": results,
        "best_by_median_bps": best_by_median_bps,
        "best_by_speed": best_by_speed,
        "total_runtime_s": total_runtime_s,
    }


def _fmt_num(val: Any, fmt: str) -> str:
    if isinstance(val, (int, float)) and math.isfinite(val):
        return format(val, fmt)
    return "n/a"


def format_ablation_markdown(report: dict[str, Any]) -> str:
    """Format an ablation report dict as a clean Markdown table sorted by ``fd_median_bps``."""
    results = list(report.get("results", []))

    def _sort_key(r: dict[str, Any]) -> tuple[int, float, str]:
        is_ok = r.get("status") == "ok" and math.isfinite(float(r.get("fd_median_bps", float("nan"))))
        val = float(r["fd_median_bps"]) if is_ok else float("inf")
        return (0 if is_ok else 1, val, str(r.get("name", "")))

    ordered = sorted(results, key=_sort_key)

    lines: list[str] = [
        f"### fltorch 2D GMWB Ablation (`mode={report.get('mode')}`, "
        f"`device={report.get('device')}`, `dtype={report.get('dtype')}`, "
        f"`total={_fmt_num(report.get('total_runtime_s'), '.2f')}s`)",
        "",
        f"- **Best accuracy (median bps)**: `{report.get('best_by_median_bps')}`",
        f"- **Fastest per step (ms/step)**: `{report.get('best_by_speed')}`",
        "",
        "| Run | Arch | Solver | Precond | Geo | NTK | Params | Steps | Time (s) | ms/step | Final Loss | Median (bps) | Mean (bps) | Max (bps) | RMSE (bps) | Inc (bps) | Status |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for r in ordered:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r.get("name", "")),
                    str(r.get("arch", "")),
                    str(r.get("solver", "")),
                    str(r.get("precond", "")),
                    "Y" if r.get("geodesic") else "N",
                    "Y" if r.get("ntk_balanced") else "N",
                    str(r.get("n_params", 0)),
                    str(r.get("steps", 0)),
                    _fmt_num(r.get("runtime_s"), ".3f"),
                    _fmt_num(r.get("ms_per_step"), ".1f"),
                    _fmt_num(r.get("final_loss"), ".2e"),
                    _fmt_num(r.get("fd_median_bps"), ".2f"),
                    _fmt_num(r.get("fd_mean_abs_bps"), ".2f"),
                    _fmt_num(r.get("fd_max_abs_bps"), ".2f"),
                    _fmt_num(r.get("fd_rmse_bps"), ".2f"),
                    _fmt_num(r.get("inception_slice_err_bps"), ".2f"),
                    str(r.get("status", "unknown")),
                ]
            )
            + " |"
        )
    return "\n".join(lines)

"""Staged fltorch second-order Levenberg-Marquardt benchmark runner CLI for PinnSurance.

Stages:
    pinn2d    : 2D Black-Scholes FP64 LM QVI-PINN vs FD2DSolver, OOS, and 2D hedging
    pinn4d    : 4D Heston + Hull-White FP64 LM QVI-PINN, OOS, and 4D DVR hedging
    pinn5d    : 5D Heston + Hull-White + CIR Mortality FP64 LM QVI-PINN and OOS
    dual_fl   : Certified Brown-Smith-Sun primal-dual bounds for 2D/4D/5D fltorch models
    pino_v3   : FiLM-PINO v3 (Adam + fltorch Krylov-CG LM polish), 20 LHS unseen & S2 SCR
    pino_v4   : Direct LM parametric PINO with on-policy polish, paired CV-LSM, primal-dual
                certificates and importance-sampled SCR
    ratchet4d : 2D FD Ratchet parity & 4D Heston+HW Plain vs High-Water-Mark Ratchet GMWB
                (multi-seed via --ratchet-seeds; sequential runs accumulate per seed),
                with a dual upper bound on the primary seed
    plots     : Generate Fig 8 fltorch breakthrough publication figure
    dashboard : Build offline HTML5 executive dashboard with fltorch 2nd-Order LM tab

Output goes to ``results/`` in standard mode and ``results_quick/`` in quick mode.
Quick mode refuses to write into ``results/`` unless ``--force-overwrite`` is given.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import importlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping

# Ensure src/ is importable when running directly from repository root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    PINOParamRanges,
    price_error_bps,
    set_seed,
)
from pinnsurance.viz.plots_fltorch import (
    _paired_pino_comparison, enrich_pino_v3_metrics, format_pino_v3_verdict,
    format_pino_v4_verdict, pino_comparison_blocks, pino_unseen_error_stats,
)


ALL_STAGES: tuple[str, ...] = (
    "pinn2d",
    "pinn4d",
    "pinn5d",
    "dual_fl",
    "pino_v3",
    "pino_v4",
    "ratchet4d",
    "plots",
    "dashboard",
)


FLTORCH_PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "pinn2d": {
            "arch": "rwf_mlp",
            "w_no_arb": 1.0,
            "control_variate": True,
            "refine_steps": 2,
            "hidden_dim": 16,
            "num_layers": 2,
            "activation": "silu",
            "first_period_steps": 4,
            "warm_period_steps": 3,
            "scaling": "identity",
            "log_every": 0,
            "n_pde": 64,
            "n_term": 64,
            "n_bc": 16,
            "fd_nw": 41,
            "fd_na": 21,
            "fd_ntau": 12,
            "n_oos": 200,
            "oos_substeps": 12,
            "hedge_paths": 50,
            "hedge_substeps": 12,
            "solver": "auto",
        },
        "pinn4d": {
            "arch": "rwf_mlp",
            "w_no_arb": 1.0,
            "control_variate": True,
            "refine_steps": 2,
            "hidden_dim": 16,
            "num_layers": 2,
            "activation": "silu",
            "first_period_steps": 4,
            "warm_period_steps": 3,
            "scaling": "identity",
            "log_every": 0,
            "n_pde": 64,
            "n_term": 64,
            "n_bc": 16,
            "n_oos": 200,
            "oos_substeps": 12,
            "hedge_paths": 50,
            "hedge_substeps": 12,
            "solver": "auto",
        },
        "pinn5d": {
            "arch": "rwf_mlp",
            "w_no_arb": 1.0,
            "control_variate": True,
            "refine_steps": 2,
            "hidden_dim": 16,
            "num_layers": 2,
            "activation": "silu",
            "first_period_steps": 4,
            "warm_period_steps": 3,
            "scaling": "identity",
            "log_every": 0,
            "n_pde": 64,
            "n_term": 64,
            "n_bc": 16,
            "n_oos": 200,
            "oos_substeps": 12,
            "solver": "auto",
        },
        "dual_fl": {
            "n_outer": 4,
            "n_inner": 0,
            "method": "ito",
            "antithetic": True,
            "outer_chunk": 2,
            "n_w": 17,
            "n_a": 11,
            "substeps_per_year": 12,
            "fallback_oos": 200,
        },
        "pino_v3": {
            "hidden_dim": 16,
            "num_layers": 2,
            "branch_hidden": 16,
            "first_period_steps": 4,
            "warm_period_steps": 3,
            "batch_size": 64,
            "lr": 3e-3,
            "lm_steps": 2,
            "lm_n_pde": 64,
            "lm_n_term": 64,
            "lm_solver": "woodbury",
            "log_every": 4,
            "use_cuda_graph": False,
            "n_unseen": 2,
            "lsm_n_reg": 200,
            "lsm_n_oos": 200,
            "substeps_per_year": 12,
            "s2_policies": 100,
            "s2_scenarios": 20,
            "s2_batch_size": 10_000,
        },
        "pino_v4": {
            "hidden_dim": 16,
            "num_layers": 2,
            "arch": "rwf_mlp",
            "activation": "silu",
            "baseline_mode": "hw_gompertz",
            "baseline_kwargs": {"smooth_beta": 40.0, "c_rem": 0.35, "terminal_v4": False},
            "fast_fp32": True,
            "first_period_steps": 3,
            "warm_period_steps": 2,
            "n_pde": 64,
            "n_term": 64,
            "n_bc": 16,
            "n_gamma": 17,
            "w_no_arb": 1.0,
            "n_no_arb": 32,
            "refine_steps": 2,
            "n_rad_passes": 2,
            "solver": "auto",
            "use_rad": True,
            "log_every": 5,
            "polish_paths": 64,
            "polish_steps": 2,
            "polish_on_policy_fraction": 0.5,
            "cert_contracts": 1,
            "cert_n_outer": 4,
            "cert_n_oos": 200,
            "cert_n_w": 17,
            "cert_n_a": 11,
            "n_unseen": 2,
            "lsm_n_reg": 200,
            "lsm_n_oos": 200,
            "substeps_per_year": 12,
            "s2_policies": 100,
            "s2_scenarios": 20,
            "s2_batch_size": 10_000,
            "s2_is_scenarios": 32,
            "s2_is_replicates": 4,
        },
        "ratchet4d": {
            "arch": "rwf_mlp",
            "scaling": "identity",
            "w_no_arb": 1.0,
            "control_variate": True,
            "refine_steps": 2,
            "fd_nw": 41,
            "fd_na": 21,
            "fd_ntau": 12,
            "mortality_age_x0": 65.0,
            "ratchet_cap": 2.0,
            "hidden_dim": 16,
            "num_layers": 2,
            "activation": "silu",
            "first_period_steps": 4,
            "warm_period_steps": 3,
            "log_every": 0,
            "n_pde": 64,
            "n_term": 64,
            "n_bc": 16,
            "n_oos": 200,
            "oos_substeps": 12,
            "solver": "auto",
            "dual_n_outer": 4,
            "dual_n_w": 17,
            "dual_n_a": 11,
            "use_cv_oos": True,
        },
    },
    "standard": {
        "pinn2d": {
            "arch": "rwf_mlp",
            "w_no_arb": 0.0,
            "control_variate": True,
            "refine_steps": 6,
            "hidden_dim": 48,
            "num_layers": 3,
            "activation": "silu",
            "first_period_steps": 120,
            "warm_period_steps": 50,
            "scaling": "identity",
            "log_every": 25,
            "n_pde": 2048,
            "n_term": 1536,
            "n_bc": 256,
            "fd_nw": 161,
            "fd_na": 51,
            "fd_ntau": 40,
            "n_oos": 60_000,
            "oos_substeps": 24,
            "hedge_paths": 1_500,
            "hedge_substeps": 24,
            "solver": "auto",
        },
        "pinn4d": {
            "arch": "rwf_mlp",
            "w_no_arb": 0.0,
            "control_variate": True,
            "refine_steps": 6,
            "hidden_dim": 64,
            "num_layers": 3,
            "activation": "silu",
            "first_period_steps": 110,
            "warm_period_steps": 45,
            "scaling": "identity",
            "log_every": 25,
            "n_pde": 2048,
            "n_term": 1536,
            "n_bc": 256,
            "n_oos": 60_000,
            "oos_substeps": 24,
            "hedge_paths": 1_500,
            "hedge_substeps": 24,
            "solver": "auto",
        },
        "pinn5d": {
            "arch": "rwf_mlp",
            "w_no_arb": 0.0,
            "control_variate": True,
            "refine_steps": 6,
            "hidden_dim": 64,
            "num_layers": 3,
            "activation": "silu",
            "first_period_steps": 100,
            "warm_period_steps": 45,
            "scaling": "identity",
            "log_every": 25,
            "n_pde": 2048,
            "n_term": 1536,
            "n_bc": 256,
            "n_oos": 60_000,
            "oos_substeps": 24,
            "solver": "auto",
        },
        "dual_fl": {
            "n_outer": 256,
            "n_inner": 0,
            "method": "ito",
            "antithetic": True,
            "outer_chunk": 16,
            "n_w": 51,
            "n_a": 21,
            "substeps_per_year": 24,
            "fallback_oos": 60_000,
        },
        "pino_v3": {
            "hidden_dim": 160,
            "num_layers": 4,
            "branch_hidden": 128,
            "first_period_steps": 1800,
            "warm_period_steps": 900,
            "batch_size": 1536,
            "lr": 3e-3,
            "lm_steps": 10,
            "lm_n_pde": 8192,
            "lm_n_term": 6144,
            "lm_solver": "cg",
            "lm_scaling": "marquardt",
            "log_every": 400,
            "use_cuda_graph": True,
            "n_unseen": 20,
            "lsm_n_reg": 25_000,
            "lsm_n_oos": 30_000,
            "substeps_per_year": 24,
            "s2_policies": 10_000,
            "s2_scenarios": 1_000,
            "s2_batch_size": 100_000,
        },
        "pino_v4": {
            "hidden_dim": 56,
            "num_layers": 3,
            "arch": "rwf_mlp",
            "activation": "silu",
            "baseline_mode": "linear",
            "baseline_kwargs": {},
            "fast_fp32": True,
            "first_period_steps": 65,
            "warm_period_steps": 35,
            "n_pde": 6144,
            "n_term": 5120,
            "n_bc": 384,
            "n_gamma": 41,
            "w_no_arb": 0.0,
            "n_no_arb": 256,
            "refine_steps": 6,
            "n_rad_passes": 3,
            "solver": "auto",
            "use_rad": True,
            "log_every": 10,
            "polish_paths": 4096,
            "polish_steps": 20,
            "polish_on_policy_fraction": 0.65,
            "cert_contracts": 3,
            "cert_n_outer": 32,
            "cert_n_oos": 30_000,
            "cert_n_w": 31,
            "cert_n_a": 15,
            "n_unseen": 20,
            "lsm_n_reg": 30_000,
            "lsm_n_oos": 50_000,
            "substeps_per_year": 24,
            "s2_policies": 10_000,
            "s2_scenarios": 1_000,
            "s2_batch_size": 100_000,
            "s2_is_scenarios": 8_192,
            "s2_is_replicates": 8,
        },
        "ratchet4d": {
            "arch": "rwf_mlp",
            "scaling": "identity",
            "w_no_arb": 0.0,
            "control_variate": True,
            "refine_steps": 8,
            "fd_nw": 121,
            "fd_na": 51,
            "fd_ntau": 30,
            "mortality_age_x0": 65.0,
            "ratchet_cap": 2.0,
            "hidden_dim": 48,
            "num_layers": 3,
            "activation": "silu",
            "first_period_steps": 40,
            "warm_period_steps": 20,
            "log_every": 25,
            "n_pde": 4096,
            "n_term": 4096,
            "n_bc": 512,
            "n_oos": 300_000,
            "oos_substeps": 24,
            "solver": "auto",
            "dual_n_outer": 128,
            "dual_n_w": 51,
            "dual_n_a": 25,
            "use_cv_oos": True,
        },
    },
}


# ---------------------------------------------------------------------------
# Persistence, Memory, Lazy Import & Signature Adaptation Helpers
# ---------------------------------------------------------------------------
def _resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def _json_sanitize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return _json_sanitize(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return str(obj)


def _load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_sanitize(data), f, indent=2)


def _cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stratified_lhs(ranges: PINOParamRanges, n: int, seed: int) -> np.ndarray:
    """Stratified Latin Hypercube Sample across the 5D PINO parameter hypercube."""
    rng = np.random.default_rng(int(seed))
    low, high = ranges.as_bounds()
    u = np.empty((n, 5), dtype=np.float64)
    for d in range(5):
        perm = rng.permutation(n)
        u[:, d] = (perm + rng.uniform(0.0, 1.0, size=n)) / n
    return low[None, :] + u * (high - low)[None, :]


def _call_adapted(
    fn: Callable[..., Any],
    candidates: Mapping[str, Any],
    aliases: Mapping[str, tuple[str, ...]] | None = None,
) -> Any:
    """Invoke ``fn`` matching parameter names cleanly against ``inspect.signature``.

    ``candidates`` holds canonical keyword arguments; ``aliases`` optionally maps
    a canonical key to alternative parameter names accepted by parallel modules.
    """
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    # Build lookup from alias -> canonical value
    alias_lookup: dict[str, Any] = {}
    if aliases:
        for canon, alt_names in aliases.items():
            if canon in candidates:
                for alt in alt_names:
                    alias_lookup.setdefault(alt, candidates[canon])

    if accepts_var_kw:
        kwargs = {k: v for k, v in candidates.items() if not k.startswith("_alias_")}
        for pname in params:
            if pname not in kwargs and pname in alias_lookup:
                kwargs[pname] = alias_lookup[pname]
        return fn(**kwargs)

    kwargs = {}
    for pname in params:
        if pname in candidates:
            kwargs[pname] = candidates[pname]
        elif pname in alias_lookup:
            kwargs[pname] = alias_lookup[pname]
    return fn(**kwargs)


def _import_symbol(
    module_candidates: tuple[str, ...],
    symbol_name: str,
    search_subpkgs: tuple[str, ...] = (),
) -> Any:
    """Lazily resolve ``symbol_name`` across canonical module candidates (with safe fallback scan)."""
    last_err: Exception | None = None
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name or (exc.name and mod_name.startswith(exc.name + ".")):
                last_err = exc
                continue
            raise
        if hasattr(mod, symbol_name):
            return getattr(mod, symbol_name)

    # Fallback: scan target subpackage directories for a file defining symbol_name
    markers = (f"class {symbol_name}", f"def {symbol_name}")
    for subpkg in search_subpkgs:
        pkg_dir = _SRC_DIR / Path(*subpkg.split("."))
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            try:
                text = py_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if any(m in text for m in markers):
                mod_name = f"{subpkg}.{py_file.stem}"
                mod = importlib.import_module(mod_name)
                if hasattr(mod, symbol_name):
                    return getattr(mod, symbol_name)

    tried = ", ".join(module_candidates)
    raise ImportError(
        f"Could not import '{symbol_name}' from any of [{tried}]"
        + (f" (last error: {last_err})" if last_err else "")
    )


def _compact_pinn_history(
    history: Mapping[str, Any] | None,
    fallback_elapsed: float | None = None,
    fallback_price: float | None = None,
) -> dict[str, Any]:
    """Summarize QVI-PINN / PINO training history matching ``run_all_experiments.py`` keys."""
    hist = history if isinstance(history, Mapping) else {}
    periods_raw = hist.get("periods")
    period_items: list[Mapping[str, Any]] = []
    if isinstance(periods_raw, Mapping):
        period_items = [v for v in periods_raw.values() if isinstance(v, Mapping)]
    elif isinstance(periods_raw, list):
        period_items = [v for v in periods_raw if isinstance(v, Mapping)]

    pde_rmses: list[float] = []
    term_rmses: list[float] = []
    for p in period_items:
        for pk in ("pde_rmse", "final_pde_rmse", "pde_residual_rmse"):
            if pk in p and p[pk] is not None:
                pde_rmses.append(float(p[pk]))
                break
        for tk in ("term_rmse", "final_term_rmse", "terminal_rmse"):
            if tk in p and p[tk] is not None:
                term_rmses.append(float(p[tk]))
                break

    elapsed = hist.get("total_elapsed_sec", hist.get("elapsed_sec", fallback_elapsed))
    price = hist.get("price_at_inception", fallback_price)
    return {
        "total_elapsed_sec": float(elapsed) if elapsed is not None else 0.0,
        "price_at_inception": float(price) if price is not None else None,
        "max_pde_rmse": float(max(pde_rmses)) if pde_rmses else (
            float(hist["max_pde_rmse"]) if hist.get("max_pde_rmse") is not None else None
        ),
        "max_term_rmse": float(max(term_rmses)) if term_rmses else (
            float(hist["max_term_rmse"]) if hist.get("max_term_rmse") is not None else None
        ),
        "mean_pde_rmse": float(np.mean(pde_rmses)) if pde_rmses else (
            float(hist["mean_pde_rmse"]) if hist.get("mean_pde_rmse") is not None else None
        ),
        "mean_term_rmse": float(np.mean(term_rmses)) if term_rmses else (
            float(hist["mean_term_rmse"]) if hist.get("mean_term_rmse") is not None else None
        ),
        "n_periods": len(period_items) if period_items else int(hist.get("n_periods", 0)),
    }


def _enrich_pino_v3_metrics(
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return a copy of ``fltorch_metrics`` with honest PINO v2/v3 comparison fields.

    Adds ``rmse_bps``, ``signed_std_bps``, ``n_below_lsm_2se`` and ``mean_pde_rmse`` to both
    ``pino_v3["unseen_summary"]`` and ``pino_v3["v2_ref"]``, plus ``paired_comparison`` over
    the contracts both versions were evaluated on. The implementation is shared with Fig 8
    and the dashboard, so every output reports the same numbers.
    """
    return enrich_pino_v3_metrics(fltorch_metrics, base_metrics)


def _load_fl_qvipinn_cls() -> Any:
    return _import_symbol(
        (
            "pinnsurance.models.fl_qvi_pinn",
            "pinnsurance.models.qvi_pinn_fl",
            "pinnsurance.models.fl_pinn",
            "pinnsurance.models.qvi_pinn",
            "pinnsurance.models",
        ),
        "FLBackwardQVIPINN",
        search_subpkgs=("pinnsurance.models",),
    )


def _load_fl_ratchet_cls() -> Any:
    return _import_symbol(
        (
            "pinnsurance.models.fl_ratchet_pinn",
            "pinnsurance.models.fl_ratchet_qvi_pinn",
            "pinnsurance.models.ratchet_qvi_pinn",
            "pinnsurance.models.fl_qvi_pinn",
            "pinnsurance.models",
        ),
        "FLRatchetQVIPINN",
        search_subpkgs=("pinnsurance.models",),
    )


def _load_eval_ratchet_oos() -> Callable[..., Any]:
    return _import_symbol(
        (
            "pinnsurance.models.fl_ratchet_pinn",
            "pinnsurance.models.fl_ratchet_qvi_pinn",
            "pinnsurance.models.ratchet_qvi_pinn",
            "pinnsurance.solvers.lsm",
            "pinnsurance.solvers.fd_2d_ratchet",
            "pinnsurance.solvers.ratchet_oos",
        ),
        "evaluate_ratchet_policy_oos",
        search_subpkgs=("pinnsurance.models", "pinnsurance.solvers"),
    )


def _load_optional(module: str, symbol: str) -> Callable[..., Any] | None:
    """Import an optional upgrade, or report that it is unavailable and return ``None``."""
    try:
        return _import_symbol((module,), symbol)
    except ImportError as exc:
        print(f"[fltorch] {module}.{symbol} is unavailable, skipping it: {exc}", flush=True)
        return None


def _refined_policy(policy: Callable[..., Any], steps: int) -> Callable[..., Any]:
    if steps > 0 and "refine_steps" in inspect.signature(policy).parameters:
        return lambda *args, **kwargs: policy(*args, **kwargs, refine_steps=steps)
    return policy


def _load_or_fit_fl_qvipinn(
    dim: int,
    ckpt_path: Path,
    preset: Mapping[str, Any],
    mode: str,
    device: torch.device,
    seed: int,
) -> Any:
    FLBackwardQVIPINN = _load_fl_qvipinn_cls()
    if ckpt_path.exists():
        return _call_adapted(
            FLBackwardQVIPINN.load,
            {"path": ckpt_path, "device": device},
            aliases={"path": ("ckpt_path", "checkpoint_path", "filepath")},
        )
    if mode != "quick":
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Run --stages pinn{dim}d first or pass --mode quick."
        )

    cfg = preset[f"pinn{dim}d"]
    contract = GMWBContract()
    bounds = DomainBounds()
    if dim == 2:
        market: Any = BlackScholesParams()
        mort = None
    elif dim == 4:
        market = HestonHWParams()
        mort = None
    elif dim == 5:
        market = HestonHWParams()
        mort = MortalityParams()
    else:
        raise ValueError(f"Unsupported dim={dim}")

    model = _call_adapted(
        FLBackwardQVIPINN,
        {
            "dim": dim,
            "contract": contract,
            "market_params": market,
            "mortality_params": mort,
            "bounds": bounds,
            "hidden_dim": cfg["hidden_dim"],
            "num_layers": cfg["num_layers"],
            "activation": cfg["activation"],
            "arch": cfg["arch"],
            "dtype": torch.float64,
            "device": device,
        },
        aliases={"market_params": ("params", "bs_params", "hhw_params")},
    )
    _call_adapted(
        model.fit,
        {
            "first_period_steps": cfg["first_period_steps"],
            "warm_period_steps": cfg["warm_period_steps"],
            "n_pde": cfg["n_pde"],
            "n_term": cfg["n_term"],
            "n_bc": cfg["n_bc"],
            "w_no_arb": cfg["w_no_arb"],
            "refine_steps": cfg["refine_steps"],
            "solver": cfg["solver"],
            "scaling": cfg.get("scaling", "identity"),
            "log_every": cfg.get("log_every", 25),
            "seed": seed,
        },
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_path)
    return model


# ---------------------------------------------------------------------------
# Stage 1: pinn2d
# ---------------------------------------------------------------------------
def run_stage_pinn2d(
    preset: Mapping[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    from pinnsurance.hedging.backtest import run_2d_hedging_backtest, strip_pnl_arrays
    from pinnsurance.solvers.fd_2d import FD2DSolver
    from pinnsurance.solvers.lsm import evaluate_policy_oos

    FLBackwardQVIPINN = _load_fl_qvipinn_cls()

    t0 = time.perf_counter()
    cfg = preset["pinn2d"]
    contract = GMWBContract()
    bs = BlackScholesParams()
    bounds = DomainBounds()

    # 1) Exact 2D FD reference
    t_fd0 = time.perf_counter()
    fd = FD2DSolver(
        contract=contract,
        bs_params=bs,
        bounds=bounds,
        n_w=cfg["fd_nw"],
        n_a=cfg["fd_na"],
        n_tau=cfg["fd_ntau"],
    ).solve()
    fd_elapsed = time.perf_counter() - t_fd0
    fd_price = float(fd.price_at_inception())

    # 2) 2D fltorch FP64 LM QVI-PINN
    model = _call_adapted(
        FLBackwardQVIPINN,
        {
            "dim": 2,
            "contract": contract,
            "market_params": bs,
            "bounds": bounds,
            "hidden_dim": cfg["hidden_dim"],
            "num_layers": cfg["num_layers"],
            "activation": cfg["activation"],
            "arch": cfg["arch"],
            "dtype": torch.float64,
            "device": device,
        },
        aliases={"market_params": ("params", "bs_params")},
    )
    t_fit0 = time.perf_counter()
    hist = _call_adapted(
        model.fit,
        {
            "first_period_steps": cfg["first_period_steps"],
            "warm_period_steps": cfg["warm_period_steps"],
            "n_pde": cfg["n_pde"],
            "n_term": cfg["n_term"],
            "n_bc": cfg["n_bc"],
            "w_no_arb": cfg["w_no_arb"],
            "refine_steps": cfg["refine_steps"],
            "solver": cfg["solver"],
            "scaling": cfg.get("scaling", "identity"),
            "log_every": cfg.get("log_every", 25),
            "seed": seed,
        },
    )
    fit_elapsed = time.perf_counter() - t_fit0
    ckpt_path = out_dir / "checkpoints" / "fl_pinn_2d.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_path)
    pinn_price = float(model.price_at_inception())

    # 3) 51x31 surface error on [0, 3] x [0, 1]
    ew = np.linspace(0.0, 3.0, 51, dtype=np.float64)
    ea = np.linspace(0.0, 1.0, 31, dtype=np.float64)
    ww, aa = np.meshgrid(ew, ea, indexing="ij")
    v_fd_hm = np.asarray(fd.eval_value(0.0, ww, aa), dtype=np.float64)
    v_pinn_hm = np.asarray(model.eval_value(0.0, ww, aa), dtype=np.float64)
    err_bps_hm = 1e4 * np.abs(v_pinn_hm - v_fd_hm)

    # 4) 2D OOS policy lower bound
    oos_pinn = _call_adapted(evaluate_policy_oos, dict(
        policy_fn=_refined_policy(model.policy_fn, cfg["refine_steps"]),
        control_variate=cfg["control_variate"],
        dim=2,
        contract=contract,
        params=bs,
        n_paths=cfg["n_oos"],
        substeps_per_year=cfg["oos_substeps"],
        seed=seed + 102,
        device=device,
    ))

    # 5) 2D Dynamic Hedging Backtest
    hedge_2d = run_2d_hedging_backtest(
        fd_solver=fd,
        pinn_model=model,
        contract=contract,
        bs_params=bs,
        n_paths=cfg["hedge_paths"],
        substeps_per_year=cfg["hedge_substeps"],
        seed=seed + 201,
        device=device,
        initial_price=fd_price,
    )

    elapsed = time.perf_counter() - t0
    compact_hist = _compact_pinn_history(hist, fallback_elapsed=fit_elapsed, fallback_price=pinn_price)
    res = {
        "a0_dollars": float(contract.a0),
        "fd_price": fd_price,
        "fd_elapsed_sec": float(fd_elapsed),
        "pinn_price": pinn_price,
        "pinn_vs_fd_bps": price_error_bps(pinn_price, fd_price),
        "surface_err_median_bps": float(np.median(err_bps_hm)),
        "surface_err_mean_bps": float(np.mean(err_bps_hm)),
        "surface_err_max_bps": float(np.max(err_bps_hm)),
        "pinn_history": compact_hist,
        "oos": {"pinn": oos_pinn},
        "hedging": strip_pnl_arrays(hedge_2d),
        "checkpoint": str(ckpt_path),
        "stage_elapsed_sec": float(elapsed),
    }
    print(
        f"[fltorch: pinn2d] FD={fd_price:.5f}, FL-PINN={pinn_price:.5f} ({res['pinn_vs_fd_bps']:.2f} bps), "
        f"SurfMed={res['surface_err_median_bps']:.2f} bps, OOS={oos_pinn['price']:.5f} +/- {oos_pinn['std_err']:.5f}, "
        f"train={compact_hist['total_elapsed_sec']:.1f}s, total={elapsed:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Stage 2: pinn4d
# ---------------------------------------------------------------------------
def run_stage_pinn4d(
    preset: Mapping[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    from pinnsurance.hedging.backtest import run_4d_hedging_backtest, strip_pnl_arrays
    from pinnsurance.solvers.lsm import evaluate_policy_oos

    FLBackwardQVIPINN = _load_fl_qvipinn_cls()

    t0 = time.perf_counter()
    cfg = preset["pinn4d"]
    contract = GMWBContract()
    hhw = HestonHWParams()
    bounds = DomainBounds()

    model = _call_adapted(
        FLBackwardQVIPINN,
        {
            "dim": 4,
            "contract": contract,
            "market_params": hhw,
            "bounds": bounds,
            "hidden_dim": cfg["hidden_dim"],
            "num_layers": cfg["num_layers"],
            "activation": cfg["activation"],
            "arch": cfg["arch"],
            "dtype": torch.float64,
            "device": device,
        },
        aliases={"market_params": ("params", "hhw_params")},
    )
    t_fit0 = time.perf_counter()
    hist = _call_adapted(
        model.fit,
        {
            "first_period_steps": cfg["first_period_steps"],
            "warm_period_steps": cfg["warm_period_steps"],
            "n_pde": cfg["n_pde"],
            "n_term": cfg["n_term"],
            "n_bc": cfg["n_bc"],
            "w_no_arb": cfg["w_no_arb"],
            "refine_steps": cfg["refine_steps"],
            "solver": cfg["solver"],
            "scaling": cfg.get("scaling", "identity"),
            "log_every": cfg.get("log_every", 25),
            "seed": seed,
        },
    )
    fit_elapsed = time.perf_counter() - t_fit0
    ckpt_path = out_dir / "checkpoints" / "fl_pinn_4d.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_path)
    pinn_price = float(model.price_at_inception())

    oos_pinn = _call_adapted(evaluate_policy_oos, dict(
        policy_fn=_refined_policy(model.policy_fn, cfg["refine_steps"]),
        control_variate=cfg["control_variate"],
        dim=4,
        contract=contract,
        params=hhw,
        n_paths=cfg["n_oos"],
        substeps_per_year=cfg["oos_substeps"],
        seed=seed + 321,
        device=device,
    ))

    hedge_4d = run_4d_hedging_backtest(
        pinn_model=model,
        contract=contract,
        hhw_params=hhw,
        policy_fn=_refined_policy(model.policy_fn, cfg["refine_steps"]),
        n_paths=cfg["hedge_paths"],
        substeps_per_year=cfg["hedge_substeps"],
        seed=seed + 350,
        device=device,
        initial_price=pinn_price,
    )

    elapsed = time.perf_counter() - t0
    compact_hist = _compact_pinn_history(hist, fallback_elapsed=fit_elapsed, fallback_price=pinn_price)
    res = {
        "a0_dollars": float(contract.a0),
        "pinn_price": pinn_price,
        "pinn_history": compact_hist,
        "oos": {"pinn": oos_pinn},
        "hedging": strip_pnl_arrays(hedge_4d),
        "checkpoint": str(ckpt_path),
        "stage_elapsed_sec": float(elapsed),
    }
    print(
        f"[fltorch: pinn4d] FL-PINN={pinn_price:.5f}, OOS={oos_pinn['price']:.5f} +/- {oos_pinn['std_err']:.5f}, "
        f"train={compact_hist['total_elapsed_sec']:.1f}s, total={elapsed:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Stage 3: pinn5d
# ---------------------------------------------------------------------------
def run_stage_pinn5d(
    preset: Mapping[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    from pinnsurance.solvers.lsm import evaluate_policy_oos

    FLBackwardQVIPINN = _load_fl_qvipinn_cls()

    t0 = time.perf_counter()
    cfg = preset["pinn5d"]
    contract = GMWBContract()
    hhw = HestonHWParams()
    mort = MortalityParams()
    bounds = DomainBounds()

    model = _call_adapted(
        FLBackwardQVIPINN,
        {
            "dim": 5,
            "contract": contract,
            "market_params": hhw,
            "mortality_params": mort,
            "bounds": bounds,
            "hidden_dim": cfg["hidden_dim"],
            "num_layers": cfg["num_layers"],
            "activation": cfg["activation"],
            "arch": cfg["arch"],
            "dtype": torch.float64,
            "device": device,
        },
        aliases={"market_params": ("params", "hhw_params")},
    )
    t_fit0 = time.perf_counter()
    hist = _call_adapted(
        model.fit,
        {
            "first_period_steps": cfg["first_period_steps"],
            "warm_period_steps": cfg["warm_period_steps"],
            "n_pde": cfg["n_pde"],
            "n_term": cfg["n_term"],
            "n_bc": cfg["n_bc"],
            "w_no_arb": cfg["w_no_arb"],
            "refine_steps": cfg["refine_steps"],
            "solver": cfg["solver"],
            "scaling": cfg.get("scaling", "identity"),
            "log_every": cfg.get("log_every", 25),
            "seed": seed,
        },
    )
    fit_elapsed = time.perf_counter() - t_fit0
    ckpt_path = out_dir / "checkpoints" / "fl_pinn_5d.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_path)
    pinn_price = float(model.price_at_inception())

    oos_pinn = _call_adapted(evaluate_policy_oos, dict(
        policy_fn=_refined_policy(model.policy_fn, cfg["refine_steps"]),
        control_variate=cfg["control_variate"],
        dim=5,
        contract=contract,
        params=hhw,
        mortality_params=mort,
        n_paths=cfg["n_oos"],
        substeps_per_year=cfg["oos_substeps"],
        seed=seed + 511,
        device=device,
    ))

    elapsed = time.perf_counter() - t0
    compact_hist = _compact_pinn_history(hist, fallback_elapsed=fit_elapsed, fallback_price=pinn_price)
    res = {
        "a0_dollars": float(contract.a0),
        "pinn_price": pinn_price,
        "pinn_history": compact_hist,
        "oos": {"pinn": oos_pinn},
        "checkpoint": str(ckpt_path),
        "stage_elapsed_sec": float(elapsed),
    }
    print(
        f"[fltorch: pinn5d] FL-PINN={pinn_price:.5f}, OOS={oos_pinn['price']:.5f} +/- {oos_pinn['std_err']:.5f}, "
        f"train={compact_hist['total_elapsed_sec']:.1f}s, total={elapsed:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Stage 4: dual_fl
# ---------------------------------------------------------------------------
def run_stage_dual_fl(
    preset: Mapping[str, Any],
    mode: str,
    device: torch.device,
    seed: int,
    out_dir: Path,
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    from pinnsurance.solvers.dual_bounds import compute_dual_upper_bound, summarize_primal_dual_gap
    from pinnsurance.solvers.lsm import evaluate_policy_oos

    t0 = time.perf_counter()
    cfg = preset["dual_fl"]
    contract = GMWBContract()
    bs = BlackScholesParams()
    hhw = HestonHWParams()
    mort = MortalityParams()
    bounds = DomainBounds()
    ckpt_dir = out_dir / "checkpoints"

    pinn_2d = _load_or_fit_fl_qvipinn(2, ckpt_dir / "fl_pinn_2d.pt", preset, mode, device, seed)
    pinn_4d = _load_or_fit_fl_qvipinn(4, ckpt_dir / "fl_pinn_4d.pt", preset, mode, device, seed)
    pinn_5d = _load_or_fit_fl_qvipinn(5, ckpt_dir / "fl_pinn_5d.pt", preset, mode, device, seed)

    def _get_oos(
        fl_key: str,
        base_key: str,
        model: Any,
        dim: int,
        m_params: Any,
        mort_p: Any,
    ) -> dict[str, float]:
        for src, k in ((fltorch_metrics, fl_key), (base_metrics, base_key)):
            oos_blk = (src.get(k) or {}).get("oos", {}).get("pinn")
            if isinstance(oos_blk, Mapping) and "price" in oos_blk:
                return {"price": float(oos_blk["price"]), "std_err": float(oos_blk.get("std_err", 0.0))}
        res = _call_adapted(evaluate_policy_oos, dict(
            policy_fn=_refined_policy(model.policy_fn, preset[fl_key]["refine_steps"]),
            control_variate=preset[fl_key]["control_variate"],
            dim=dim,
            contract=contract,
            params=m_params,
            mortality_params=mort_p,
            n_paths=cfg["fallback_oos"],
            substeps_per_year=cfg["substeps_per_year"],
            seed=seed + dim * 10,
            device=device,
        ))
        return {"price": float(res["price"]), "std_err": float(res["std_err"])}

    def _run_one(
        label: str,
        dim: int,
        solver_obj: Any,
        market_p: Any,
        mort_p: Any,
        oos_info: dict[str, float],
        point_est: float,
        fd_oracle: float | None = None,
        seed_offset: int = 0,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        ub_raw = _call_adapted(
            compute_dual_upper_bound,
            {
                "value_model": solver_obj,
                "dim": dim,
                "contract": contract,
                "params": market_p,
                "mortality_params": mort_p,
                "bounds": bounds,
                "n_outer": cfg["n_outer"],
                "n_inner": cfg["n_inner"],
                "method": cfg["method"],
                "antithetic": cfg["antithetic"],
                "outer_chunk": cfg["outer_chunk"],
                "n_w": cfg["n_w"],
                "n_a": cfg["n_a"],
                "substeps_per_year": cfg["substeps_per_year"],
                "seed": seed + seed_offset,
                "device": device,
            },
            aliases={
                "value_model": ("model", "pinn_model", "solver"),
                "params": ("market_params",),
            },
        )
        details = ub_raw if isinstance(ub_raw, Mapping) else {}
        ub_mean = float(
            ub_raw.get("ub_mean", ub_raw.get("upper_bound", ub_raw.get("price")))
            if isinstance(ub_raw, Mapping)
            else ub_raw
        )
        ub_se = float(ub_raw.get("ub_se", ub_raw.get("std_err", 0.0)) if isinstance(ub_raw, Mapping) else 0.0)
        lb_mean = float(oos_info["price"])
        lb_se = float(oos_info["std_err"])
        lb_95 = lb_mean - 1.96 * lb_se
        ub_95 = ub_mean + 1.96 * ub_se
        summary = _call_adapted(
            summarize_primal_dual_gap,
            {
                "lower_bound": lb_mean,
                "lower_se": lb_se,
                "upper_bound": ub_mean,
                "upper_se": ub_se,
                "point_estimate": float(point_est),
            },
        )
        out = dict(summary) if isinstance(summary, Mapping) else {}
        out.update(
            {
                "label": label,
                "method_used": details.get("method_used", "unknown"),
                "n_outer": details.get("n_outer", cfg["n_outer"]),
                "n_inner": details.get("n_inner", cfg["n_inner"]),
                "elapsed_sec": details.get("elapsed_sec", time.perf_counter() - started),
                "lb_mean": lb_mean,
                "lb_se": lb_se,
                "lb_95": float(out.get("lb_95", lb_95)),
                "ub_mean": ub_mean,
                "ub_se": ub_se,
                "ub_95": float(out.get("ub_95", ub_95)),
                "point_estimate": float(point_est),
                "duality_gap_bps": float(out.get("duality_gap_bps", 1e4 * (ub_mean - lb_mean))),
                "gap_bps": float(1e4 * max(ub_95 - lb_95, 0.0)),
                "mid_gap_bps": float(1e4 * (ub_mean - lb_mean)),
            }
        )
        if fd_oracle is not None:
            out["fd_oracle"] = float(fd_oracle)
        return out

    fd_oracle_2d = (fltorch_metrics.get("pinn2d") or {}).get("fd_price")
    if fd_oracle_2d is None:
        fd_oracle_2d = (base_metrics.get("stage1") or {}).get("fd_price")

    oos_2d = _get_oos("pinn2d", "stage1", pinn_2d, 2, bs, None)
    oos_4d = _get_oos("pinn4d", "stage2a", pinn_4d, 4, hhw, None)
    oos_5d = _get_oos("pinn5d", "stage2b", pinn_5d, 5, hhw, mort)

    res_2d = _run_one(
        "2D BS (fltorch)",
        2,
        pinn_2d,
        bs,
        None,
        oos_2d,
        float(pinn_2d.price_at_inception()),
        fd_oracle=float(fd_oracle_2d) if fd_oracle_2d is not None else None,
        seed_offset=11,
    )
    res_4d = _run_one(
        "4D Heston+HW (fltorch)",
        4,
        pinn_4d,
        hhw,
        None,
        oos_4d,
        float(pinn_4d.price_at_inception()),
        seed_offset=21,
    )
    res_5d = _run_one(
        "5D Mortality (fltorch)",
        5,
        pinn_5d,
        hhw,
        mort,
        oos_5d,
        float(pinn_5d.price_at_inception()),
        seed_offset=31,
    )

    elapsed = time.perf_counter() - t0
    print(
        f"[fltorch: dual_fl] 2D gap={res_2d['gap_bps']:.1f} bps | 4D gap={res_4d['gap_bps']:.1f} bps | "
        f"5D gap={res_5d['gap_bps']:.1f} bps | elapsed={elapsed:.1f}s",
        flush=True,
    )
    return {
        "2d": res_2d,
        "4d": res_4d,
        "5d": res_5d,
        "stage_elapsed_sec": float(elapsed),
    }


# ---------------------------------------------------------------------------
# Stage 5: pino_v3
# ---------------------------------------------------------------------------
def run_stage_pino_v3(
    preset: Mapping[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
    base_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    from pinnsurance.benchmarks.solvency2 import run_solvency2_benchmark
    from pinnsurance.models.pino import GMWBPINO
    from pinnsurance.solvers.lsm import ControlRandomizedLSM, evaluate_policy_oos

    t0 = time.perf_counter()
    cfg = preset["pino_v3"]
    base_contract = GMWBContract()
    base_hhw = HestonHWParams()
    bounds = DomainBounds()
    ranges = PINOParamRanges()

    # 1) Train FiLM-PINO v3 (Adam + fltorch LM polish)
    pino = _call_adapted(
        GMWBPINO,
        {
            "contract": base_contract,
            "hhw_params": base_hhw,
            "bounds": bounds,
            "param_ranges": ranges,
            "hidden_dim": cfg["hidden_dim"],
            "num_layers": cfg["num_layers"],
            "branch_hidden": cfg["branch_hidden"],
            "device": device,
        },
    )
    t_fit0 = time.perf_counter()
    pino_hist = _call_adapted(
        pino.fit,
        {
            "first_period_steps": cfg["first_period_steps"],
            "warm_period_steps": cfg["warm_period_steps"],
            "batch_size": cfg["batch_size"],
            "lr": cfg["lr"],
            "lm_steps": cfg["lm_steps"],
            "lm_n_pde": cfg["lm_n_pde"],
            "lm_n_term": cfg["lm_n_term"],
            "lm_solver": cfg["lm_solver"],
            "lm_scaling": cfg.get("lm_scaling", "marquardt"),
            "log_every": cfg["log_every"],
            "seed": seed,
            "use_cuda_graph": cfg["use_cuda_graph"] and device.type == "cuda",
        },
    )
    fit_elapsed = time.perf_counter() - t_fit0
    ckpt_path = out_dir / "checkpoints" / "pino_4d_v3.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    pino.save(ckpt_path)

    # 2) Unseen stratified LHS generalization vs 4D LSM (EXACT same seed+700 contract grid)
    n_unseen = int(cfg["n_unseen"])
    psi_unseen = _stratified_lhs(ranges, n_unseen, seed=seed + 700)
    unseen_rows: list[dict[str, Any]] = []
    unseen_err_bps = np.empty(n_unseen, dtype=np.float64)
    unseen_signed_bps = np.empty(n_unseen, dtype=np.float64)

    for idx in range(n_unseen):
        alpha_i, g_i, kappa_i, x0_i, rho_i = [float(x) for x in psi_unseen[idx]]
        c_i = replace(
            base_contract,
            fee_rate=alpha_i,
            guaranteed_rate=g_i,
            surrender_penalty=kappa_i,
        )
        h_i = replace(base_hhw, rho_sv=rho_i, mortality_age_x0=x0_i)

        v_pino = float(
            np.asarray(
                pino.eval_value(
                    0.0,
                    c_i.w0,
                    c_i.a0_norm,
                    h_i.v0,
                    h_i.r0,
                    psi_unseen[idx],
                )
            ).item()
        )
        lsm_i = ControlRandomizedLSM(
            dim=4,
            contract=c_i,
            params=h_i,
            bounds=bounds,
            device=device,
            mortality_age_x0=x0_i,
        ).fit(
            n_reg=cfg["lsm_n_reg"],
            substeps_per_year=cfg["substeps_per_year"],
            seed=seed + 1000 + idx,
        )
        oos_i = evaluate_policy_oos(
            lsm_i.policy_fn,
            dim=4,
            contract=c_i,
            params=h_i,
            n_paths=cfg["lsm_n_oos"],
            substeps_per_year=cfg["substeps_per_year"],
            seed=seed + 2000 + idx,
            device=device,
            mortality_age_x0=x0_i,
        )
        v_lsm = float(oos_i["price"])
        err_bps = price_error_bps(v_pino, v_lsm)
        signed_bps = 1e4 * (v_pino - v_lsm)
        unseen_err_bps[idx] = err_bps
        unseen_signed_bps[idx] = signed_bps
        unseen_rows.append(
            {
                "policy_idx": idx,
                "alpha": alpha_i,
                "g": g_i,
                "kappa": kappa_i,
                "x0": x0_i,
                "rho_sv": rho_i,
                "pino_norm": v_pino,
                "lsm_norm": v_lsm,
                "lsm_se_norm": float(oos_i["std_err"]),
                "pino_dollars": float(c_i.a0) * v_pino,
                "lsm_dollars": float(c_i.a0) * v_lsm,
                "err_bps": err_bps,
                "signed_err_bps": signed_bps,
            }
        )

    # 3) Fast Solvency II 10,000 x 1,000 SCR check (nmc_policy_fn=None)
    compact_hist = _compact_pinn_history(pino_hist, fallback_elapsed=fit_elapsed)
    periods_map = pino_hist.get("periods") if isinstance(pino_hist, Mapping) else {}
    if isinstance(periods_map, Mapping):
        compact_hist["lm_accepted_periods"] = sum(
            1 for p in periods_map.values() if isinstance(p, Mapping) and p.get("lm_selected")
        )
    else:
        compact_hist["lm_accepted_periods"] = 0
    compact_hist["lm_solver"] = str(cfg["lm_solver"])
    s2_res = _call_adapted(
        run_solvency2_benchmark,
        {
            "pino_model": pino,
            "nmc_policy_fn": None,
            "contract": base_contract,
            "hhw_params": base_hhw,
            "n_policies": cfg["s2_policies"],
            "n_scenarios": cfg["s2_scenarios"],
            "batch_size": cfg["s2_batch_size"],
            "compute_greeks_timing": False,
            "seed": seed,
            "device": device,
            "ranges": ranges,
            "bounds": bounds,
            "pino_train_elapsed_sec": float(compact_hist["total_elapsed_sec"]),
            "fix_portfolio_rho_sv": True,
        },
    )
    s2_json = {
        k: v
        for k, v in s2_res.items()
        if k not in ("scenario_nav", "scenario_net_liability", "scenario_losses")
    }
    price_only = s2_res.get("pino_price_only") or {}
    s2_json["elapsed_sec"] = float(price_only.get("elapsed_sec", 0.0))
    s2_json["throughput_val_per_sec"] = float(price_only.get("throughput_val_per_sec", 0.0))

    v2_ref: dict[str, Any] | None = None
    v2_train_sec: float | None = None
    s3_base = base_metrics.get("stage3")
    if isinstance(s3_base, Mapping):
        if isinstance(s3_base.get("unseen_summary"), Mapping):
            v2_ref = dict(s3_base["unseen_summary"])
        if isinstance(s3_base.get("pino_history"), Mapping) and s3_base["pino_history"].get("total_elapsed_sec") is not None:
            v2_train_sec = float(s3_base["pino_history"]["total_elapsed_sec"])

    elapsed = time.perf_counter() - t0
    res: dict[str, Any] = {
        "pino_history": compact_hist,
        "unseen_summary": {
            "n_unseen": n_unseen,
            "median_err_bps": float(np.median(unseen_err_bps)),
            "mean_err_bps": float(np.mean(unseen_err_bps)),
            "mean_signed_err_bps": float(np.mean(unseen_signed_bps)),
            "max_err_bps": float(np.max(unseen_err_bps)),
        },
        "unseen_policies": unseen_rows,
        "solvency2": s2_json,
        "checkpoint": str(ckpt_path),
        "stage_elapsed_sec": float(elapsed),
    }
    if v2_ref is not None:
        res["v2_ref"] = v2_ref
    if v2_train_sec is not None:
        res["v2_train_elapsed_sec"] = v2_train_sec
    res = _enrich_pino_v3_metrics({"pino_v3": res}, base_metrics)["pino_v3"]

    print(
        f"[fltorch: pino_v3] Unseen Med={res['unseen_summary']['median_err_bps']:.1f} bps "
        f"(RMSE={res['unseen_summary']['rmse_bps']:.1f} bps, "
        f"Max={res['unseen_summary']['max_err_bps']:.1f} bps), "
        f"S2 SCR=${s2_res['scr_metrics']['var_995']:,.0f} ({s2_json['elapsed_sec']:.2f}s, "
        f"{s2_json['throughput_val_per_sec']/1e6:.2f}M val/s), elapsed={elapsed:.1f}s",
        flush=True,
    )
    print(f"[fltorch: pino_v3] {format_pino_v3_verdict(res.get('paired_comparison'))}", flush=True)
    return res


def _polish_pino_v4(pino: Any, cfg: Mapping[str, Any], seed: int) -> dict[str, Any] | None:
    """Refine the fitted PINO in place on its own trajectories; ``None`` if polish is unavailable."""
    polish = _load_optional(
        "pinnsurance.models.pino_policy_polish", "polish_pino_on_policy_trajectories"
    )
    if polish is None:
        return None
    started = time.perf_counter()
    report = _call_adapted(
        polish,
        {
            "model": pino,
            "n_paths": cfg["polish_paths"],
            "polish_steps": cfg["polish_steps"],
            "on_policy_fraction": cfg["polish_on_policy_fraction"],
            "seed": seed + 5000,
            **{k: cfg[k] for k in ("n_pde", "n_term", "n_bc", "n_gamma", "refine_steps",
                                   "w_no_arb", "n_no_arb", "solver")},
        },
    )
    periods = {str(k): dict(p) for k, p in report["periods"].items()}
    return {
        "accepted_periods": sum(bool(p["accepted"]) for p in periods.values()),
        "total_periods": len(periods),
        "elapsed_sec": time.perf_counter() - started,
        "periods": periods,
    }


def _certify_pino_v4(
    pino: Any,
    psi: np.ndarray,
    cfg: Mapping[str, Any],
    contract: GMWBContract,
    hhw: HestonHWParams,
    bounds: DomainBounds,
    device: torch.device,
    seed: int,
) -> dict[str, Any] | None:
    """Primal-dual brackets for the first unseen contracts; ``None`` if disabled or unavailable."""
    if not len(psi):
        return None
    certify = _load_optional("pinnsurance.solvers.pino_certificate", "certify_pino_lhs_suite")
    if certify is None:
        return None
    started = time.perf_counter()
    report = dict(_call_adapted(
        certify,
        {
            "pino_model": pino,
            "psi_matrix": psi,
            "base_contract": contract,
            "base_hhw": hhw,
            "bounds": bounds,
            "n_oos": cfg["cert_n_oos"],
            "n_outer": cfg["cert_n_outer"],
            "n_w": cfg["cert_n_w"],
            "n_a": cfg["cert_n_a"],
            "refine_steps": cfg["refine_steps"],
            "substeps_per_year": cfg["substeps_per_year"],
            "run_lsm": False,  # the unseen suite already prices the LSM policy
            "seed": seed + 3000,
            "device": device,
        },
    ))
    # As in dual_fl, the 95% gap spans both confidence limits; gap_bps is mean UB minus mean LB.
    report["rows"] = [
        {**row, "policy_idx": i, "ci95_gap_bps": 1e4 * max(row["ub_95"] - row["lb_95"], 0.0)}
        for i, row in enumerate(report["rows"])
    ]
    report["mean_ci95_gap_bps"] = float(np.mean([row["ci95_gap_bps"] for row in report["rows"]]))
    report["elapsed_sec"] = time.perf_counter() - started
    return report


def run_stage_pino_v4(
    preset: Mapping[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
    base_metrics: Mapping[str, Any],
    fltorch_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit and polish PINO v4, then reprice every checkpoint against one CV-LSM sample per contract."""
    from pinnsurance.benchmarks.solvency2 import (
        run_solvency2_benchmark, run_solvency2_importance_sampling_scr,
    )
    from pinnsurance.models.pino import GMWBPINO
    from pinnsurance.solvers.lsm import ControlRandomizedLSM, evaluate_policy_oos

    started = time.perf_counter()
    cfg = preset["pino_v4"]
    contract, hhw = GMWBContract(), HestonHWParams()
    ranges, bounds = PINOParamRanges(), DomainBounds()
    cls = _import_symbol(("pinnsurance.models.pino_v4",), "FLParametricPINO")
    model_keys = ("hidden_dim", "num_layers", "arch", "activation", "fast_fp32",
                  "baseline_mode", "baseline_kwargs")
    pino = _call_adapted(cls, dict(
        contract=contract, hhw_params=hhw, param_ranges=ranges, bounds=bounds, device=device,
        **{k: cfg[k] for k in model_keys},
    ))
    fit_keys = ("first_period_steps", "warm_period_steps", "n_pde", "n_term", "n_bc", "n_gamma",
                "w_no_arb", "n_no_arb", "refine_steps", "n_rad_passes", "solver", "use_rad", "log_every")
    fit_start = time.perf_counter()
    history = _call_adapted(pino.fit, {"seed": seed, **{k: cfg[k] for k in fit_keys}})
    hist = _compact_pinn_history(history, time.perf_counter() - fit_start)
    hist["fit_elapsed_sec"] = hist["total_elapsed_sec"]
    hist["polish_elapsed_sec"] = 0.0
    print(
        f"[fltorch: pino_v4] fit: price={_fmt_md(hist['price_at_inception'], '.5f')}, "
        f"mean PDE RMSE={_fmt_md(hist['mean_pde_rmse'], '.2e')}, "
        f"mean terminal RMSE={_fmt_md(hist['mean_term_rmse'], '.2e')}, {hist['fit_elapsed_sec']:.1f}s",
        flush=True,
    )

    # Polish in place before saving, so the checkpoint is the model evaluated below.
    polish_summary = _polish_pino_v4(pino, cfg, seed) if cfg.get("polish_steps", 0) > 0 else None
    if polish_summary is not None:
        hist["polish_elapsed_sec"] = polish_summary["elapsed_sec"]
        hist["total_elapsed_sec"] = hist["fit_elapsed_sec"] + hist["polish_elapsed_sec"]
        hist["price_at_inception"] = float(pino.price_at_inception())
        # Polish validates on its own mixed on-policy pool, so its RMSEs stay in polish_summary.
        hist["rmse_basis"] = "fit validation pool, before on-policy polish"
        if isinstance(getattr(pino, "history", None), dict):
            pino.history.update(
                total_elapsed_sec=hist["total_elapsed_sec"],
                price_at_inception=hist["price_at_inception"],
                polish=polish_summary,
            )
        print(
            f"[fltorch: pino_v4] polish: accepted {polish_summary['accepted_periods']}/"
            f"{polish_summary['total_periods']} periods, price={hist['price_at_inception']:.5f}, "
            f"{polish_summary['elapsed_sec']:.1f}s (fit + polish {hist['total_elapsed_sec']:.1f}s)",
            flush=True,
        )
    checkpoint = out_dir / "checkpoints" / "pino_4d_v4.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    pino.save(checkpoint)

    models = {"v4": pino}
    for version, name in (("v2", "pino_4d.pt"), ("v3", "pino_4d_v3.pt")):
        path = checkpoint.parent / name
        if path.exists():
            models[version] = GMWBPINO.load(path, device=device)
    rows: dict[str, list[dict[str, Any]]] = {key: [] for key in models}
    unseen = _stratified_lhs(ranges, cfg["n_unseen"], seed=seed + 700)
    for idx, psi in enumerate(unseen):
        alpha, g, kappa, age, rho = map(float, psi)
        c = replace(contract, fee_rate=alpha, guaranteed_rate=g, surrender_penalty=kappa)
        h = replace(hhw, rho_sv=rho, mortality_age_x0=age)
        common = dict(dim=4, contract=c, params=h, device=device, mortality_age_x0=age)
        lsm = ControlRandomizedLSM(**common, bounds=bounds).fit(
            n_reg=cfg["lsm_n_reg"], substeps_per_year=cfg["substeps_per_year"],
            seed=seed + 1000 + idx, conditioned_basis=True,
        )
        oos = dict(**common, n_paths=cfg["lsm_n_oos"], substeps_per_year=cfg["substeps_per_year"],
                   seed=seed + 2000 + idx, control_variate=True)
        reference = evaluate_policy_oos(lsm.policy_fn, **oos)
        policy = _call_adapted(pino.policy_fn_for_params, {"psi": psi, "refine_steps": cfg["refine_steps"]})
        own = evaluate_policy_oos(policy, **oos)
        price = float(reference["price"])
        for version, model in models.items():
            value = float(model.eval_value(0.0, c.w0, c.a0_norm, h.v0, h.r0, psi))
            rows[version].append(dict(
                policy_idx=idx, alpha=alpha, g=g, kappa=kappa, x0=age, rho_sv=rho,
                pino_norm=value, lsm_norm=price, lsm_se_norm=float(reference["std_err"]),
                pino_dollars=c.a0 * value, lsm_dollars=c.a0 * price,
                err_bps=price_error_bps(value, price), signed_err_bps=1e4 * (value - price),
            ))
        rows["v4"][-1].update(pino_oos_norm=float(own["price"]), pino_oos_se_norm=float(own["std_err"]))

    result = dict(checkpoint=str(checkpoint), pino_history=hist, unseen_policies=rows["v4"],
                  unseen_summary=pino_unseen_error_stats(rows["v4"]))
    result["unseen_summary"]["mean_pde_rmse"] = hist["mean_pde_rmse"]
    for version, block in (("v2", base_metrics.get("stage3")), ("v3", fltorch_metrics.get("pino_v3"))):
        if version not in rows:
            continue
        seconds = ((block or {}).get("pino_history") or {}).get("total_elapsed_sec")
        ratio = hist["total_elapsed_sec"] / seconds if seconds else None
        paired = _paired_pino_comparison(rows["v4"], rows[version], ratio)
        paired["n_v4_wins"] = paired.pop("n_v3_wins")
        result[f"paired_vs_{version}"] = paired
        result[f"{version}_ref"] = pino_unseen_error_stats(rows[version])
        result[f"{version}_unseen_policies"] = rows[version]
    if "v2" in rows and "v3" in rows:
        result["v3_vs_v2"] = _paired_pino_comparison(rows["v3"], rows["v2"], None)
    if polish_summary is not None:
        result["polish_summary"] = polish_summary
    for version in sorted(rows):
        stats = result["unseen_summary"] if version == "v4" else result[f"{version}_ref"]
        line = (f"[fltorch: pino_v4] unseen {version} (n={len(rows[version])}): "
                f"RMSE={stats['rmse_bps']:.1f}, median={stats['median_err_bps']:.1f}, "
                f"bias={stats['mean_signed_err_bps']:+.1f}, max={stats['max_err_bps']:.1f} bps")
        paired = result.get(f"paired_vs_{version}")
        if paired and paired["n_pairs"]:
            line += (f" | v4 abs. error change {paired['paired_abs_diff_mean_bps']:+.1f} +/- "
                     f"{_fmt_md(paired['paired_abs_diff_se_bps'], '.1f')} bps, "
                     f"v4 wins {paired['n_v4_wins']}/{paired['n_pairs']}")
        print(line, flush=True)

    certificates = _certify_pino_v4(
        pino, unseen[:int(cfg.get("cert_contracts", 0))], cfg, contract, hhw, bounds, device, seed
    )
    if certificates is not None:
        result["dual_certificates"] = certificates
        print(
            f"[fltorch: pino_v4] dual certificates (n={certificates['n_contracts']}): "
            f"mean UB-LB={certificates['mean_gap_bps']:+.1f} bps, "
            f"mean 95% gap={certificates['mean_ci95_gap_bps']:.1f} bps, "
            f"point inside {certificates['point_in_interval_rate']:.0%}, "
            f"{certificates['elapsed_sec']:.1f}s",
            flush=True,
        )

    s2_args = dict(pino_model=pino, contract=contract, hhw_params=hhw, ranges=ranges, bounds=bounds,
                   n_policies=cfg["s2_policies"], batch_size=cfg["s2_batch_size"], seed=seed,
                   device=device, fix_portfolio_rho_sv=True, fast_fp32=cfg["fast_fp32"])
    throughput = _call_adapted(run_solvency2_benchmark, dict(
        **s2_args, n_scenarios=cfg["s2_scenarios"], nmc_policy_fn=None,
        compute_greeks_timing=False, pino_train_elapsed_sec=hist["total_elapsed_sec"],
    ))
    importance = _call_adapted(run_solvency2_importance_sampling_scr, dict(
        **s2_args, n_scenarios=cfg["s2_is_scenarios"], n_replicates=cfg["s2_is_replicates"],
    ))
    for key, report in (("solvency2", throughput), ("solvency2_is", importance)):
        result[key] = {k: v for k, v in report.items()
                       if k not in ("scenario_nav", "scenario_net_liability", "scenario_losses", "weights")}
    for key in ("elapsed_sec", "throughput_val_per_sec"):
        result["solvency2"][key] = throughput["pino_price_only"][key]
    result["stage_elapsed_sec"] = time.perf_counter() - started
    is_scr = importance["scr_metrics"]
    print(
        f"[fltorch: pino_v4] S2: SCR=${throughput['scr_metrics']['var_995']:,.0f}, "
        f"{result['solvency2']['throughput_val_per_sec'] / 1e6:.2f}M val/s "
        f"({result['solvency2']['elapsed_sec']:.2f}s) | IS SCR=${is_scr['var_995']:,.0f} +/- "
        f"{_fmt_md(is_scr.get('var_995_se'), ',.0f')}, SE reduction vs equal-budget MC: "
        f"VaR {_fmt_md(is_scr.get('se_reduction_var'), '.1f', 'x')}, "
        f"ES {_fmt_md(is_scr.get('se_reduction_es'), '.1f', 'x')} | "
        f"stage elapsed={result['stage_elapsed_sec']:.1f}s",
        flush=True,
    )
    return result


# ---------------------------------------------------------------------------
# Stage 7: ratchet4d
# ---------------------------------------------------------------------------
RATCHET_SEED_METRICS: tuple[str, ...] = (
    "fl_2d_ratchet_vs_fd_bps",
    "fl_4d_plain_price",
    "fl_4d_ratchet_price",
    "fl_4d_ratchet_oos_price",
    "fl_4d_fd_policy_oos_price",
    "pinn_vs_own_oos_gap_bps",
    "pinn_vs_fd_policy_gap_bps",
    "ratchet_option_value_4d_pinn_bps",
    "ratchet_option_value_4d_oos_bps",
    "ratchet_option_value_4d_fd_oos_bps",
    # Extras needed to keep the mirrored top-level fields mutually consistent
    "fl_2d_ratchet_price",
    "fl_4d_plain_oos_price",
)


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _summarize_ratchet_seeds(per_seed: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed ratchet metrics into ``{metric: {mean, std, min, max, n}}``.

    ``std`` is the sample standard deviation (``ddof=1``), or ``0.0`` for a single seed.
    Metrics that no seed recorded are omitted.
    """
    seeds = sorted(int(k) for k in per_seed)
    summary: dict[str, Any] = {"n_seeds": len(seeds), "seeds": seeds}
    for key in RATCHET_SEED_METRICS:
        vals = [v for v in (_finite_or_none(per_seed[str(s)].get(key)) for s in seeds) if v is not None]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "n": int(arr.size),
        }
    return summary


def _combine_seed_oos(blocks: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean OOS price over seeds with SE ``sqrt(mean(se^2)) / sqrt(n)`` (single seed: unchanged)."""
    if len(blocks) == 1:
        return {**blocks[0], "n_seeds": 1, "std_err_kind": "single-seed Monte Carlo SE"}
    prices = np.asarray([b["price"] for b in blocks], dtype=np.float64)
    ses = np.asarray([b["std_err"] for b in blocks], dtype=np.float64)
    n = len(blocks)
    out: dict[str, Any] = {
        "price": float(np.mean(prices)),
        "std_err": float(math.sqrt(float(np.mean(ses**2))) / math.sqrt(n)),
        "std_err_kind": (
            f"combined Monte Carlo SE of the {n}-seed mean, sqrt(mean(se^2))/sqrt(n); "
            "excludes training-seed spread"
        ),
        "price_std_across_seeds": float(np.std(prices, ddof=1)),
        "n_seeds": n,
    }
    if all(b.get("n_paths") is not None for b in blocks):
        out["n_paths"] = int(sum(int(b["n_paths"]) for b in blocks))
    return out


def _aggregate_ratchet4d(
    per_seed: Mapping[str, Mapping[str, Any]],
    static_fields: Mapping[str, Any],
    existing_ratchet4d: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``ratchet4d`` metrics block from all accumulated seeds.

    Headline prices, option values and OOS blocks are means over seeds. Histories, value
    slices and checkpoints come from the primary (smallest) seed.
    """
    seeds = sorted(int(k) for k in per_seed)
    ordered = {str(s): dict(per_seed[str(s)]) for s in seeds}
    primary = ordered[str(seeds[0])]
    summary = _summarize_ratchet_seeds(ordered)
    n = len(seeds)

    res: dict[str, Any] = dict(static_fields)
    res["primary_seed"] = seeds[0]
    res["headline_basis"] = (
        f"mean over {n} training seeds ({', '.join(map(str, seeds))})"
        if n >= 2
        else f"single training seed ({seeds[0]})"
    )
    for key in (
        "fl_2d_ratchet_price",
        "fl_2d_ratchet_vs_fd_bps",
        "fl_4d_plain_price",
        "fl_4d_ratchet_price",
        "ratchet_option_value_4d_pinn_bps",
        "ratchet_option_value_4d_oos_bps",
        "ratchet_option_value_4d_fd_oos_bps",
    ):
        if key in summary:
            res[key] = summary[key]["mean"]
    if "ratchet_option_value_4d_pinn_bps" in res:
        res["ratchet_option_value_bps"] = res["ratchet_option_value_4d_pinn_bps"]
    for key in ("fl_4d_plain_oos", "fl_4d_ratchet_oos", "fl_4d_fd_policy_oos"):
        blocks = [
            b
            for b in (ordered[str(s)].get(key) for s in seeds)
            if isinstance(b, Mapping) and b.get("price") is not None and b.get("std_err") is not None
        ]
        if blocks:
            res[key] = _combine_seed_oos(blocks)
    for key in (
        "fl_2d_ratchet_history",
        "fl_4d_plain_history",
        "fl_4d_ratchet_history",
        "value_slices",
        "checkpoints",
    ):
        val = primary.get(key)
        if val is None and isinstance(existing_ratchet4d, Mapping):
            val = existing_ratchet4d.get(key)
        if val is not None:
            res[key] = val
    # Only the seed that owns the unsuffixed checkpoints carries a dual bound, and seeds added
    # later can be smaller than it.
    dual = next(
        (e["fl_4d_ratchet_dual"] for e in ordered.values() if isinstance(e.get("fl_4d_ratchet_dual"), Mapping)),
        None,
    )
    if dual is not None:
        res["fl_4d_ratchet_dual"] = dual
    res["per_seed"] = ordered
    res["multi_seed_summary"] = summary
    res["stage_elapsed_sec"] = float(
        sum(_finite_or_none(e.get("stage_elapsed_sec")) or 0.0 for e in ordered.values())
    )
    return res


def _retained_ratchet_seeds(
    existing_ratchet4d: Mapping[str, Any] | None,
    config: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return earlier per-seed results that were produced with the same ratchet preset."""
    prior = existing_ratchet4d.get("per_seed") if isinstance(existing_ratchet4d, Mapping) else None
    kept: dict[str, dict[str, Any]] = {}
    for key, entry in (prior.items() if isinstance(prior, Mapping) else ()):
        if not isinstance(entry, Mapping):
            continue
        if entry.get("config") is not None and dict(entry["config"]) != dict(config):
            print(
                f"[fltorch: ratchet4d] Dropping stored seed {key}: it used a different preset "
                "and cannot be averaged with the current one.",
                flush=True,
            )
            continue
        kept[str(int(key))] = dict(entry)
    return kept


def _ratchet_ckpt_suffix(seed: int, retained: Mapping[str, Mapping[str, Any]]) -> str:
    """Unsuffixed checkpoints belong to the first seed; every other seed gets ``_s{seed}``.

    A seed never takes over unsuffixed files that a different stored seed still points to.
    """
    others = {int(k): v for k, v in retained.items() if int(k) != seed}
    if any(seed > s for s in others):
        return f"_s{seed}"
    for entry in others.values():
        ckpts = entry.get("checkpoints")
        if isinstance(ckpts, Mapping) and str(ckpts.get("ratchet_4d", "")).endswith("fl_ratchet_4d.pt"):
            return f"_s{seed}"
    return ""


def run_stage_ratchet4d(
    preset: Mapping[str, Any],
    device: torch.device,
    ratchet_seeds: list[int],
    out_dir: Path,
    existing_ratchet4d: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train and evaluate the ratchet models for each seed, merged with stored seeds."""
    from pinnsurance.solvers.fd_2d_ratchet import FD2DRatchetSolver

    seeds = list(dict.fromkeys(int(s) for s in ratchet_seeds))
    if not seeds:
        raise ValueError("ratchet_seeds must contain at least one seed")

    FLRatchetQVIPINN = _load_fl_ratchet_cls()
    cfg = preset["ratchet4d"]
    evaluate_oos = (
        _load_optional("pinnsurance.solvers.ratchet_dual", "evaluate_ratchet_policy_oos_cv")
        if cfg.get("use_cv_oos", True)
        else None
    )
    use_cv = evaluate_oos is not None
    if evaluate_oos is None:
        evaluate_oos = _load_eval_ratchet_oos()
    # Dual settings do not affect any metric averaged over seeds.
    config = _json_sanitize({
        k: v for k, v in cfg.items() if k != "log_every" and not k.startswith("dual_")
    })
    contract = GMWBContract()
    bs = BlackScholesParams()
    hhw = HestonHWParams()
    bounds = DomainBounds()
    x0 = float(cfg["mortality_age_x0"])
    ratchet_cap = float(cfg["ratchet_cap"])
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1) 2D FD references (plain & ratchet with Gompertz x0=65.0)
    fd_plain = FD2DRatchetSolver(
        contract=contract,
        bs_params=bs,
        bounds=bounds,
        n_w=cfg["fd_nw"],
        n_a=cfg["fd_na"],
        n_tau=cfg["fd_ntau"],
        mortality_age_x0=x0,
        enable_ratchet=False,
        ratchet_cap=ratchet_cap,
    ).solve()
    fd_ratchet = FD2DRatchetSolver(
        contract=contract,
        bs_params=bs,
        bounds=bounds,
        n_w=cfg["fd_nw"],
        n_a=cfg["fd_na"],
        n_tau=cfg["fd_ntau"],
        mortality_age_x0=x0,
        enable_ratchet=True,
        ratchet_cap=ratchet_cap,
    ).solve()
    fd_2d_plain_price = float(fd_plain.price_at_inception())
    fd_2d_ratchet_price = float(fd_ratchet.price_at_inception())

    static_fields = {
        "mortality_age_x0": x0,
        "ratchet_cap": ratchet_cap,
        "fd_2d_plain_price": fd_2d_plain_price,
        "fd_2d_ratchet_price": fd_2d_ratchet_price,
        "fd_2d_ratchet_option_value_bps": float(1e4 * (fd_2d_ratchet_price - fd_2d_plain_price)),
    }

    def _fit_ratchet_model(
        dim: int,
        enable_ratchet: bool,
        market_p: Any,
        ckpt_name: str,
        fit_seed: int,
    ) -> tuple[Any, dict[str, Any], Path]:
        model = _call_adapted(
            FLRatchetQVIPINN,
            {
                "dim": dim,
                "contract": contract,
                "market_params": market_p,
                "bounds": bounds,
                "enable_ratchet": enable_ratchet,
                "ratchet_cap": ratchet_cap,
                "mortality_age_x0": x0,
                "hidden_dim": cfg["hidden_dim"],
                "num_layers": cfg["num_layers"],
                "activation": cfg["activation"],
                "arch": cfg["arch"],
                "dtype": torch.float64,
                "device": device,
            },
            aliases={"market_params": ("params", "bs_params", "hhw_params")},
        )
        t_f0 = time.perf_counter()
        hist = _call_adapted(
            model.fit,
            {
                "first_period_steps": cfg["first_period_steps"],
                "warm_period_steps": cfg["warm_period_steps"],
                "n_pde": cfg["n_pde"],
                "n_term": cfg["n_term"],
                "n_bc": cfg["n_bc"],
                "w_no_arb": cfg["w_no_arb"],
                "refine_steps": cfg["refine_steps"],
                "solver": cfg["solver"],
                "log_every": cfg.get("log_every", 25),
                "scaling": cfg["scaling"],
                "seed": fit_seed,
            },
        )
        f_elapsed = time.perf_counter() - t_f0
        p = ckpt_dir / ckpt_name
        model.save(p)
        price_val = float(model.price_at_inception())
        return model, _compact_pinn_history(hist, fallback_elapsed=f_elapsed, fallback_price=price_val), p

    def _evaluate_oos(policy_fn: Any, enable_ratchet: bool, oos_seed: int) -> dict[str, Any]:
        return _call_adapted(
            evaluate_oos,
            {
                "policy_fn": _refined_policy(policy_fn, cfg["refine_steps"]),
                "control_variate": use_cv,
                "dim": 4,
                "contract": contract,
                "params": hhw,
                "enable_ratchet": enable_ratchet,
                "ratchet_cap": ratchet_cap,
                "mortality_age_x0": x0,
                "n_paths": cfg["n_oos"],
                "substeps_per_year": cfg["oos_substeps"],
                "seed": oos_seed,
                "device": device,
            },
            aliases={
                "policy_fn": ("model", "pinn_model"),
                "params": ("market_params", "hhw_params"),
            },
        )

    def _dual_bound(model: Any, oos: Mapping[str, Any], point: float, s: int) -> dict[str, Any] | None:
        """Dual upper bound for the 4D ratchet, paired with the model's own-policy lower bound."""
        compute_dual = _load_optional(
            "pinnsurance.solvers.ratchet_dual", "compute_ratchet_dual_upper_bound"
        )
        if compute_dual is None:
            return None
        from pinnsurance.solvers.dual_bounds import summarize_primal_dual_gap

        ub = _call_adapted(
            compute_dual,
            {
                "value_model": model,
                "dim": 4,
                "contract": contract,
                "params": hhw,
                "bounds": bounds,
                "enable_ratchet": True,
                "ratchet_cap": ratchet_cap,
                "mortality_age_x0": x0,
                "n_outer": cfg["dual_n_outer"],
                "n_w": cfg["dual_n_w"],
                "n_a": cfg["dual_n_a"],
                "substeps_per_year": cfg["oos_substeps"],
                "refine_steps": cfg["refine_steps"],
                "seed": s + 631,
                "device": device,
            },
        )
        out = dict(summarize_primal_dual_gap(
            float(oos["price"]), float(oos["std_err"]),
            float(ub["upper_bound"]), float(ub["std_err"]), point,
        ))
        lb_95, ub_95 = out["ci95_interval"]
        out.update(
            seed=s,
            label="4D Heston+HW Ratchet (fltorch)",
            lb_mean=out["lower_bound"], lb_se=out["lower_se"], lb_95=lb_95,
            ub_mean=out["upper_bound"], ub_se=out["upper_se"], ub_95=ub_95,
            gap_bps=1e4 * max(ub_95 - lb_95, 0.0),
            **{k: ub[k] for k in ("method_used", "n_outer", "n_w", "n_a", "elapsed_sec") if k in ub},
        )
        return out

    # Value slices along w in [0, 3] (61 points each: compact JSON payload)
    w_slice = np.linspace(0.0, 3.0, 61, dtype=np.float64)
    a_ones = np.ones_like(w_slice)
    v_init = np.full_like(w_slice, hhw.v0)
    r_init = np.full_like(w_slice, hhw.r0)
    slice_fd_ratchet = np.asarray(fd_ratchet.eval_value(0.0, w_slice, a_ones), dtype=np.float64).reshape(-1)

    def _run_seed(s: int, suffix: str) -> dict[str, Any]:
        t_s0 = time.perf_counter()
        # 2) Train 2D Ratchet (FD parity), 4D Plain (Gompertz mortality), and 4D Ratchet
        fl_ratchet_2d, hist_2d, ckpt_2d = _fit_ratchet_model(
            2, True, bs, f"fl_ratchet_2d{suffix}.pt", s + 601
        )
        fl_plain_4d, hist_4d_plain, ckpt_4d_plain = _fit_ratchet_model(
            4, False, hhw, f"fl_plain_4d_mort{suffix}.pt", s + 602
        )
        fl_ratchet_4d, hist_4d_ratchet, ckpt_4d_ratchet = _fit_ratchet_model(
            4, True, hhw, f"fl_ratchet_4d{suffix}.pt", s + 603
        )
        price_2d = float(fl_ratchet_2d.price_at_inception())
        price_plain = float(fl_plain_4d.price_at_inception())
        price_ratchet = float(fl_ratchet_4d.price_at_inception())

        # 3) OOS lower bounds. The 2D FD policy ignores (v, r) and reuses the ratchet paths,
        #    so its difference from the PINN policy is a common-random-number comparison.
        oos_plain = _evaluate_oos(fl_plain_4d.policy_fn, False, s + 621)
        oos_ratchet = _evaluate_oos(fl_ratchet_4d.policy_fn, True, s + 622)
        oos_fd_policy = _evaluate_oos(fd_ratchet.policy_fn, True, s + 622)
        oos_plain_p = float(oos_plain["price"])
        oos_ratchet_p = float(oos_ratchet["price"])
        oos_fd_pol_p = float(oos_fd_policy["price"])
        dual = _dual_bound(fl_ratchet_4d, oos_ratchet, price_ratchet, s) if suffix == "" else None

        slice_plain_4d, slice_ratchet_4d = (
            np.asarray(m.eval_value(0.0, w_slice, a_ones, v=v_init, r=r_init), dtype=np.float64).reshape(-1)
            for m in (fl_plain_4d, fl_ratchet_4d)
        )
        return {
            "seed": s,
            "config": config,
            "fl_2d_ratchet_price": price_2d,
            "fl_2d_ratchet_vs_fd_bps": price_error_bps(price_2d, fd_2d_ratchet_price),
            "fl_2d_ratchet_history": hist_2d,
            "fl_4d_plain_price": price_plain,
            "fl_4d_plain_history": hist_4d_plain,
            "fl_4d_plain_oos": oos_plain,
            "fl_4d_plain_oos_price": oos_plain_p,
            "fl_4d_ratchet_price": price_ratchet,
            "fl_4d_ratchet_history": hist_4d_ratchet,
            "fl_4d_ratchet_oos": oos_ratchet,
            "fl_4d_ratchet_oos_price": oos_ratchet_p,
            "fl_4d_fd_policy_oos": oos_fd_policy,
            "fl_4d_fd_policy_oos_price": oos_fd_pol_p,
            **({"fl_4d_ratchet_dual": dual} if dual is not None else {}),
            "pinn_vs_own_oos_gap_bps": float(1e4 * (price_ratchet - oos_ratchet_p)),
            "pinn_vs_fd_policy_gap_bps": float(1e4 * (price_ratchet - oos_fd_pol_p)),
            "ratchet_option_value_4d_pinn_bps": float(1e4 * (price_ratchet - price_plain)),
            "ratchet_option_value_4d_oos_bps": float(1e4 * (oos_ratchet_p - oos_plain_p)),
            "ratchet_option_value_4d_fd_oos_bps": float(1e4 * (oos_fd_pol_p - oos_plain_p)),
            "value_slices": {
                "w": w_slice.tolist(),
                "plain_4d": slice_plain_4d.tolist(),
                "ratchet_4d": slice_ratchet_4d.tolist(),
                "ratchet_2d_fd": slice_fd_ratchet.tolist(),
            },
            "checkpoints": {
                "ratchet_2d": str(ckpt_2d),
                "plain_4d_mort": str(ckpt_4d_plain),
                "ratchet_4d": str(ckpt_4d_ratchet),
            },
            "stage_elapsed_sec": float(time.perf_counter() - t_s0),
        }

    per_seed = _retained_ratchet_seeds(existing_ratchet4d, config)
    for s in sorted(seeds):
        entry = _run_seed(s, _ratchet_ckpt_suffix(s, per_seed))
        per_seed[str(s)] = entry
        print(
            f"[fltorch: ratchet4d] seed={s} | 2D Ratchet FD={fd_2d_ratchet_price:.5f} vs "
            f"FL={entry['fl_2d_ratchet_price']:.5f} ({entry['fl_2d_ratchet_vs_fd_bps']:.2f} bps) | "
            f"4D Plain={entry['fl_4d_plain_price']:.5f}, 4D Ratchet FL-PINN={entry['fl_4d_ratchet_price']:.5f}, "
            f"own OOS={entry['fl_4d_ratchet_oos_price']:.5f} +/- {float(entry['fl_4d_ratchet_oos']['std_err']):.5f} "
            f"(gap {entry['pinn_vs_own_oos_gap_bps']:+.1f} bps), "
            f"2D-FD-policy OOS={entry['fl_4d_fd_policy_oos_price']:.5f} +/- "
            f"{float(entry['fl_4d_fd_policy_oos']['std_err']):.5f} "
            f"(gap {entry['pinn_vs_fd_policy_gap_bps']:+.1f} bps), elapsed={entry['stage_elapsed_sec']:.1f}s",
            flush=True,
        )
        if "fl_4d_ratchet_dual" in entry:
            dual = entry["fl_4d_ratchet_dual"]
            print(
                f"[fltorch: ratchet4d] seed={s} | dual UB={dual['ub_mean']:.5f} +/- {dual['ub_se']:.5f}, "
                f"own-policy LB={dual['lb_mean']:.5f} +/- {dual['lb_se']:.5f}, "
                f"95% gap={dual['gap_bps']:.1f} bps, point inside={dual['point_in_interval']}, "
                f"{dual.get('elapsed_sec', 0.0):.1f}s",
                flush=True,
            )
        _cleanup_memory()

    res = _aggregate_ratchet4d(per_seed, static_fields, existing_ratchet4d)
    summary = res["multi_seed_summary"]
    print(
        f"[fltorch: ratchet4d] {res['headline_basis']} | ratchet option value (mean +/- std): "
        + " / ".join(
            f"{summary[key]['mean']:+.1f} +/- {summary[key]['std']:.1f} bps {label}"
            for key, label in (
                ("ratchet_option_value_4d_pinn_bps", "PINN"),
                ("ratchet_option_value_4d_oos_bps", "own OOS"),
                ("ratchet_option_value_4d_fd_oos_bps", "2D-FD-policy OOS"),
            )
        ),
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Summary Markdown Writer
# ---------------------------------------------------------------------------
def _fmt_md(val: Any, spec: str = ".2f", suffix: str = "", default: str = "N/A") -> str:
    if val is None:
        return default
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return f"{f:{spec}}{suffix}"
    except (TypeError, ValueError):
        return default


def _fmt_seed_stat(stat: Any, spec: str, suffix: str = "") -> str:
    """Format a ``multi_seed_summary`` entry as ``mean ± std`` (or just the value for one seed)."""
    if not isinstance(stat, Mapping):
        return "N/A"
    mean_s = _fmt_md(stat.get("mean"), spec)
    if mean_s == "N/A":
        return mean_s
    if int(stat.get("n", 2)) >= 2:
        mean_s += f" ± {_fmt_md(stat.get('std'), spec.replace('+', ''))}"
    return mean_s + suffix


def _ratchet_summary_md_lines(r4d: Mapping[str, Any]) -> list[str]:
    """Section 4: product table, multi-seed statistics, and per-seed breakdown."""

    def _oos(blk: Any) -> str:
        if not isinstance(blk, Mapping) or blk.get("price") is None:
            return "N/A"
        return f"{_fmt_md(blk.get('price'), '.5f')} +/- {_fmt_md(blk.get('std_err'), '.5f')}"

    raw_summary = r4d.get("multi_seed_summary")
    summary: Mapping[str, Any] = raw_summary if isinstance(raw_summary, Mapping) else {}
    n_seeds = int(summary.get("n_seeds", 1))
    multi = n_seeds >= 2

    def _price(key: str) -> str:
        return _fmt_seed_stat(summary[key], ".5f") if multi and key in summary else _fmt_md(r4d.get(key), ".5f")

    def _opt(key: str) -> str:
        if multi and key in summary:
            return _fmt_seed_stat(summary[key], "+.1f", " bps")
        return _fmt_md(r4d.get(key), "+.1f", " bps")

    basis = r4d.get("headline_basis") or "single training seed"
    price_hdr = "Inception Price (mean ± std)" if multi else "Inception Price"
    se_note = " OOS errors are the combined Monte Carlo SE of the seed mean." if multi else ""
    lines = [
        "## 4. 4D Heston+HW High-Water-Mark Ratchet GMWB",
        "",
        f"`fltorch` rows: {basis}. FD rows are deterministic.{se_note}",
        "",
        f"| Model | {price_hdr} | OOS LB +/- SE | Note |",
        "|---|---:|---:|---|",
        f"| 2D BS Plain (FD) | {_fmt_md(r4d.get('fd_2d_plain_price'), '.5f')} | N/A | "
        f"Gompertz x0={_fmt_md(r4d.get('mortality_age_x0'), '.0f')} |",
        f"| 2D BS Ratchet (FD) | {_fmt_md(r4d.get('fd_2d_ratchet_price'), '.5f')} | N/A | "
        f"Ratchet option: {_fmt_md(r4d.get('fd_2d_ratchet_option_value_bps'), '+.1f', ' bps')} |",
        f"| 2D BS Ratchet (fltorch LM) | {_price('fl_2d_ratchet_price')} | N/A | "
        f"{'Mean ' if multi else ''}abs. error vs FD: {_fmt_md(r4d.get('fl_2d_ratchet_vs_fd_bps'), '.2f', ' bps')} |",
        f"| 4D Heston+HW Plain (fltorch LM) | {_price('fl_4d_plain_price')} | "
        f"{_oos(r4d.get('fl_4d_plain_oos'))} | Baseline (no step-up) |",
        f"| 4D Heston+HW Ratchet (fltorch LM) | {_price('fl_4d_ratchet_price')} | "
        f"{_oos(r4d.get('fl_4d_ratchet_oos'))} | Ratchet option: "
        f"{_opt('ratchet_option_value_4d_pinn_bps')} PINN / {_opt('ratchet_option_value_4d_oos_bps')} own OOS |",
        f"| 4D Heston+HW Ratchet (2D-FD policy) | N/A | {_oos(r4d.get('fl_4d_fd_policy_oos'))} | "
        f"Second lower bound, policy ignores v and r. Ratchet option: "
        f"{_opt('ratchet_option_value_4d_fd_oos_bps')} |",
        "",
    ]

    dual = r4d.get("fl_4d_ratchet_dual")
    if isinstance(dual, Mapping) and dual:
        inside = dual.get("point_in_interval")
        lines.extend([
            f"### 4D ratchet primal-dual bracket (seed {dual.get('seed', 'N/A')})",
            "",
            "| Own-policy OOS LB +/- SE | Dual UB +/- SE | PINN | 95% Interval | "
            "95% Certified Gap (bps) | PINN Inside |",
            "|---:|---:|---:|---:|---:|:---:|",
            f"| {_fmt_md(dual.get('lb_mean'), '.5f')} +/- {_fmt_md(dual.get('lb_se'), '.5f')} | "
            f"{_fmt_md(dual.get('ub_mean'), '.5f')} +/- {_fmt_md(dual.get('ub_se'), '.5f')} | "
            f"{_fmt_md(dual.get('point_estimate'), '.5f')} | "
            f"[{_fmt_md(dual.get('lb_95'), '.5f')}, {_fmt_md(dual.get('ub_95'), '.5f')}] | "
            f"{_fmt_md(dual.get('gap_bps'), '.1f')} | "
            f"{'N/A' if inside is None else 'Yes' if inside else 'No'} |",
            "",
            "The interval covers sampling error only, not time, state-grid or action discretization.",
            "",
        ])

    metric_rows = [
        ("2D ratchet abs. error vs FD (bps)", "fl_2d_ratchet_vs_fd_bps", ".2f"),
        ("4D plain PINN price", "fl_4d_plain_price", ".5f"),
        ("4D ratchet PINN price", "fl_4d_ratchet_price", ".5f"),
        ("4D ratchet own-policy OOS", "fl_4d_ratchet_oos_price", ".5f"),
        ("4D ratchet 2D-FD-policy OOS", "fl_4d_fd_policy_oos_price", ".5f"),
        ("PINN minus own-policy OOS (bps)", "pinn_vs_own_oos_gap_bps", "+.1f"),
        ("PINN minus 2D-FD-policy OOS (bps)", "pinn_vs_fd_policy_gap_bps", "+.1f"),
        ("Ratchet option value, PINN (bps)", "ratchet_option_value_4d_pinn_bps", "+.1f"),
        ("Ratchet option value, own OOS (bps)", "ratchet_option_value_4d_oos_bps", "+.1f"),
        ("Ratchet option value, 2D-FD-policy OOS (bps)", "ratchet_option_value_4d_fd_oos_bps", "+.1f"),
    ]
    stat_rows = [
        f"| {label} | {_fmt_seed_stat(summary[key], spec)} | {_fmt_md(summary[key].get('min'), spec)} | "
        f"{_fmt_md(summary[key].get('max'), spec)} |"
        for label, key, spec in metric_rows
        if isinstance(summary.get(key), Mapping)
    ]
    if stat_rows:
        lines.extend([
            f"### Spread across seeds (n = {n_seeds})",
            "",
            f"| Metric | {'Mean ± std' if multi else 'Value'} | Min | Max |",
            "|---|---:|---:|---:|",
            *stat_rows,
            "",
        ])

    per_seed = r4d.get("per_seed")
    if isinstance(per_seed, Mapping) and per_seed:
        lines.extend([
            "### Per-seed breakdown",
            "",
            "| Seed | 2D vs FD (bps) | 4D Plain | 4D Ratchet PINN | Own-policy OOS +/- SE | 2D-FD-policy OOS +/- SE | "
            "Gap to own (bps) | Gap to FD policy (bps) | Option PINN / own / FD policy (bps) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for seed_key in sorted(per_seed, key=int):
            e = per_seed[seed_key]
            lines.append(
                f"| {seed_key} | {_fmt_md(e.get('fl_2d_ratchet_vs_fd_bps'), '.2f')} | "
                f"{_fmt_md(e.get('fl_4d_plain_price'), '.5f')} | {_fmt_md(e.get('fl_4d_ratchet_price'), '.5f')} | "
                f"{_oos(e.get('fl_4d_ratchet_oos'))} | {_oos(e.get('fl_4d_fd_policy_oos'))} | "
                f"{_fmt_md(e.get('pinn_vs_own_oos_gap_bps'), '+.1f')} | "
                f"{_fmt_md(e.get('pinn_vs_fd_policy_gap_bps'), '+.1f')} | "
                f"{_fmt_md(e.get('ratchet_option_value_4d_pinn_bps'), '+.1f')} / "
                f"{_fmt_md(e.get('ratchet_option_value_4d_oos_bps'), '+.1f')} / "
                f"{_fmt_md(e.get('ratchet_option_value_4d_fd_oos_bps'), '+.1f')} |"
            )
        lines.append("")
    return lines


def _pino_v4_extra_md_lines(v4: Mapping[str, Any]) -> list[str]:
    """Polish timing and pointwise dual certificates of PINO v4, when recorded."""
    lines: list[str] = []
    polish = v4.get("polish_summary")
    if isinstance(polish, Mapping) and polish:
        hist = v4.get("pino_history") or {}
        lines.extend([
            f"PINO v4 train time is {_fmt_md(hist.get('fit_elapsed_sec'), '.1f', ' s')} of LM fitting plus "
            f"{_fmt_md(polish.get('elapsed_sec'), '.1f', ' s')} of on-policy polish, which improved "
            f"{polish.get('accepted_periods', 'N/A')} of {polish.get('total_periods', 'N/A')} periods. "
            "Its mean PDE RMSE was measured before the polish.",
            "",
        ])
    cert = v4.get("dual_certificates")
    rows = cert.get("rows") if isinstance(cert, Mapping) else None
    if rows:
        lines.extend([
            "### PINO v4 dual certificates (unseen contracts)",
            "",
            "| Policy | PINO v4 | Policy OOS LB +/- SE | Dual UB +/- SE | 95% Interval | "
            "95% Certified Gap (bps) | PINO Inside |",
            "|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for i, row in enumerate(rows):
            lines.append(
                f"| {row.get('policy_idx', i)} | {_fmt_md(row.get('pino_point'), '.5f')} | "
                f"{_fmt_md(row.get('lb_mean'), '.5f')} +/- {_fmt_md(row.get('lb_se'), '.5f')} | "
                f"{_fmt_md(row.get('ub_mean'), '.5f')} +/- {_fmt_md(row.get('ub_se'), '.5f')} | "
                f"[{_fmt_md(row.get('lb_95'), '.5f')}, {_fmt_md(row.get('ub_95'), '.5f')}] | "
                f"{_fmt_md(row.get('ci95_gap_bps'), '.1f')} | {'Yes' if row.get('point_in_interval') else 'No'} |"
            )
        lines.extend([
            "",
            f"Mean 95% gap: {_fmt_md(cert.get('mean_ci95_gap_bps'), '.1f', ' bps')} over {len(rows)} contract(s). "
            "Intervals are pointwise and cover sampling error only.",
            "",
        ])
    return lines


def write_fltorch_summary_md(
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fltorch_metrics = _enrich_pino_v3_metrics(fltorch_metrics, base_metrics)
    lines: list[str] = ["# PinnSurance `fltorch` Second-Order LM Benchmarks Summary", ""]
    meta = fltorch_metrics.get("meta") or {}
    if meta:
        lines.append(
            f"- **Mode:** `{meta.get('mode', 'standard')}` | **Device:** `{meta.get('device', 'cpu')}` | "
            f"**Seed:** `{meta.get('seed', 2026)}`"
        )
        lines.append("")

    # 1. Head-to-head QVI-PINN (Adam vs fltorch LM)
    pinn_rows: list[str] = []
    for dim_lbl, base_key, fl_key in (
        ("2D BS", "stage1", "pinn2d"),
        ("4D Heston+HW", "stage2a", "pinn4d"),
        ("5D Mortality", "stage2b", "pinn5d"),
    ):
        b_blk = base_metrics.get(base_key)
        if isinstance(b_blk, Mapping) and b_blk:
            bh = b_blk.get("pinn_history") or {}
            boos = (b_blk.get("oos") or {}).get("pinn") or {}
            pinn_rows.append(
                f"| {dim_lbl} | Adam QVI-PINN | {_fmt_md(b_blk.get('pinn_price'), '.5f')} | "
                f"{_fmt_md(boos.get('price'), '.5f')} +/- {_fmt_md(boos.get('std_err'), '.5f')} | "
                f"{_fmt_md(bh.get('mean_pde_rmse'), '.2e')} | {_fmt_md(bh.get('max_pde_rmse'), '.2e')} | "
                f"{_fmt_md(bh.get('total_elapsed_sec'), '.1f')} |"
            )
        f_blk = fltorch_metrics.get(fl_key)
        if isinstance(f_blk, Mapping) and f_blk:
            fh = f_blk.get("pinn_history") or {}
            foos = (f_blk.get("oos") or {}).get("pinn") or {}
            pinn_rows.append(
                f"| {dim_lbl} | fltorch FP64 LM | {_fmt_md(f_blk.get('pinn_price'), '.5f')} | "
                f"{_fmt_md(foos.get('price'), '.5f')} +/- {_fmt_md(foos.get('std_err'), '.5f')} | "
                f"{_fmt_md(fh.get('mean_pde_rmse'), '.2e')} | {_fmt_md(fh.get('max_pde_rmse'), '.2e')} | "
                f"{_fmt_md(fh.get('total_elapsed_sec'), '.1f')} |"
            )
    if pinn_rows:
        lines.extend([
            "## 1. Adam QVI-PINN vs `fltorch` FP64 LM QVI-PINN",
            "",
            "| Dimension | Solver | Inception Price | OOS LB +/- SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |",
            "|---|---|---:|---:|---:|---:|---:|",
            *pinn_rows,
            "",
        ])

    # 2. Primal-Dual Gaps
    dual = fltorch_metrics.get("dual_fl")
    if isinstance(dual, Mapping) and dual:
        lines.extend([
            "## 2. `fltorch` Certified Primal-Dual Gaps",
            "",
            "| Dimension | Method | OOS LB Mean | Dual UB Mean | fltorch Est. | 95% Certified Gap (bps) |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for key in ("2d", "4d", "5d"):
            item = dual.get(key)
            if isinstance(item, Mapping):
                lines.append(
                    f"| {item.get('label', key)} | {item.get('method_used', 'N/A')} | {_fmt_md(item.get('lb_mean'), '.5f')} | "
                    f"{_fmt_md(item.get('ub_mean'), '.5f')} | {_fmt_md(item.get('point_estimate'), '.5f')} | "
                    f"{_fmt_md(item.get('gap_bps'), '.1f')} |"
                )
        lines.append("")

    # 3. FiLM-PINO v2 vs v3
    pino_v3, v4 = pino_comparison_blocks(fltorch_metrics)
    if pino_v3 or v4:
        v3_sum = pino_v3.get("unseen_summary") or {}
        v3_hist = pino_v3.get("pino_history") or {}
        v2_ref = pino_v3.get("v2_ref") or ((base_metrics.get("stage3") or {}).get("unseen_summary"))
        v2_time = pino_v3.get("v2_train_elapsed_sec") or (
            ((base_metrics.get("stage3") or {}).get("pino_history") or {}).get("total_elapsed_sec")
        )
        lines.extend([
            "## 3. FiLM-PINO v2 vs FiLM-PINO v3 (`fltorch` LM Polish)" + (" vs FLParametricPINO v4" if v4 else ""),
            "",
            "| Model | RMSE (bps) | Median (bps) | Mean Abs (bps) | Bias (bps) | Signed Std (bps) | Max (bps) | "
            "< LSM - 2 SE | Mean PDE RMSE | Train Time (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for label, summ, train_sec in (
            ("FiLM-PINO v2 (Adam)", v2_ref, v2_time),
            ("FiLM-PINO v3 (fltorch LM Polish)", v3_sum, v3_hist.get("total_elapsed_sec")),
            ("FLParametricPINO v4", v4.get("unseen_summary"), (v4.get("pino_history") or {}).get("total_elapsed_sec")),
        ):
            if not isinstance(summ, Mapping) or not summ:
                continue
            lines.append(
                f"| {label} | {_fmt_md(summ.get('rmse_bps'), '.1f')} | {_fmt_md(summ.get('median_err_bps'), '.1f')} | "
                f"{_fmt_md(summ.get('mean_err_bps'), '.1f')} | {_fmt_md(summ.get('mean_signed_err_bps'), '+.1f')} | "
                f"{_fmt_md(summ.get('signed_std_bps'), '.1f')} | {_fmt_md(summ.get('max_err_bps'), '.1f')} | "
                f"{_fmt_md(summ.get('n_below_lsm_2se'), '.0f')} | {_fmt_md(summ.get('mean_pde_rmse'), '.2e')} | "
                f"{_fmt_md(train_sec, '.1f')} |"
            )
        lines.extend([
            "",
            f"> {format_pino_v3_verdict(pino_v3.get('paired_comparison'))}",
            "",
            *([f"> {format_pino_v4_verdict(v4.get('paired_vs_v2'))}", ""] if v4 else []),
            "`< LSM - 2 SE` counts policies priced more than two standard errors below the LSM lower bound.",
            "",
            *_pino_v4_extra_md_lines(v4),
        ])

    # 4. 4D Ratchet GMWB
    r4d = fltorch_metrics.get("ratchet4d")
    if isinstance(r4d, Mapping) and r4d:
        lines.extend(_ratchet_summary_md_lines(r4d))

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run fltorch second-order LM benchmarks, Fig 8, and interactive HTML5 dashboard."
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "standard"],
        default="standard",
        help="Experiment preset controlling network/collocation/MC sizes (default: standard).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=list(ALL_STAGES),
        default=list(ALL_STAGES),
        help="Benchmark stages to execute in sequence (default: all 8).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Global random seed (default: 2026).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output root directory (default: results in standard mode, results_quick in quick mode).",
    )
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Allow --mode quick to write into results/ and replace the standard outputs there.",
    )
    parser.add_argument(
        "--ratchet-seeds",
        nargs="+",
        type=int,
        default=None,
        metavar="SEED",
        help=(
            "Training seeds for the ratchet4d stage (default: SEED, SEED+1, SEED+2 in standard mode; "
            "SEED in quick mode). Seeds already stored in fltorch_metrics.json are kept."
        ),
    )
    return parser


def _resolve_out_dir(args: argparse.Namespace) -> Path:
    """Pick the output root, refusing quick-mode writes into the standard ``results/``."""
    if args.out_dir is None:
        out_dir = Path("results_quick" if args.mode == "quick" else "results")
    else:
        out_dir = Path(args.out_dir)
    protected = {Path("results").resolve(), (_REPO_ROOT / "results").resolve()}
    if args.mode == "quick" and out_dir.resolve() in protected and not args.force_overwrite:
        raise ValueError(
            f"--mode quick would overwrite the standard checkpoints and metrics in '{out_dir}'. "
            "Use another --out-dir (default: results_quick) or pass --force-overwrite."
        )
    return out_dir


def _resolve_ratchet_seeds(args: argparse.Namespace) -> list[int]:
    if args.ratchet_seeds is not None:
        return list(dict.fromkeys(int(s) for s in args.ratchet_seeds))
    if args.mode == "quick":
        return [int(args.seed)]
    return [int(args.seed) + k for k in range(3)]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        out_dir = _resolve_out_dir(args)
    except ValueError as exc:
        parser.error(str(exc))
    ratchet_seeds = _resolve_ratchet_seeds(args)

    set_seed(args.seed)
    device = _resolve_device(args.device)
    preset = FLTORCH_PRESETS[args.mode]
    out_dir.mkdir(parents=True, exist_ok=True)

    base_metrics_path = out_dir / "metrics.json"
    upgrades_metrics_path = out_dir / "upgrades_metrics.json"
    fltorch_metrics_path = out_dir / "fltorch_metrics.json"

    base_metrics = _load_json(base_metrics_path)
    upgrades_metrics = _load_json(upgrades_metrics_path)
    fltorch_metrics = _load_json(fltorch_metrics_path)

    fltorch_metrics["meta"] = {
        "mode": args.mode,
        "device": str(device),
        "seed": int(args.seed),
        "stages_last_run": list(args.stages),
    }

    print(
        f"=== PinnSurance fltorch LM Runner | mode={args.mode} | stages={args.stages} | device={device} | "
        f"out_dir={out_dir} ===",
        flush=True,
    )

    for stage in args.stages:
        if stage == "pinn2d":
            fltorch_metrics["pinn2d"] = run_stage_pinn2d(preset, device, args.seed, out_dir)
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "pinn4d":
            fltorch_metrics["pinn4d"] = run_stage_pinn4d(preset, device, args.seed, out_dir)
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "pinn5d":
            fltorch_metrics["pinn5d"] = run_stage_pinn5d(preset, device, args.seed, out_dir)
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "dual_fl":
            fltorch_metrics["dual_fl"] = run_stage_dual_fl(
                preset, args.mode, device, args.seed, out_dir, fltorch_metrics, base_metrics
            )
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "pino_v3":
            fltorch_metrics["pino_v3"] = run_stage_pino_v3(
                preset, device, args.seed, out_dir, base_metrics
            )
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "pino_v4":
            fltorch_metrics["pino_v4"] = run_stage_pino_v4(
                preset, device, args.seed, out_dir, base_metrics, fltorch_metrics
            )
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "ratchet4d":
            fltorch_metrics["ratchet4d"] = run_stage_ratchet4d(
                preset,
                device,
                ratchet_seeds,
                out_dir,
                existing_ratchet4d=fltorch_metrics.get("ratchet4d"),
            )
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "plots":
            fltorch_metrics = _enrich_pino_v3_metrics(fltorch_metrics, base_metrics)
            plot_fig8 = _import_symbol(
                (
                    "pinnsurance.viz.plots_extended",
                    "pinnsurance.viz.plots_fltorch",
                    "pinnsurance.viz.plots",
                    "pinnsurance.viz",
                ),
                "plot_fig8_fltorch_breakthrough",
                search_subpkgs=("pinnsurance.viz",),
            )
            t_p0 = time.perf_counter()
            fig8_path = out_dir / "figures" / "fig8_fltorch_breakthrough.png"
            out_fig = _call_adapted(
                plot_fig8,
                {
                    "fltorch_metrics": fltorch_metrics,
                    "base_metrics": base_metrics,
                    "upgrades_metrics": upgrades_metrics,
                    "out_path": fig8_path,
                },
                aliases={
                    "fltorch_metrics": ("fl_metrics",),
                    "base_metrics": ("metrics",),
                    "out_path": ("output_path", "save_path", "path"),
                },
            )
            elapsed_p = time.perf_counter() - t_p0
            print(f"[fltorch: Plots] Generated {out_fig} in {elapsed_p:.2f}s", flush=True)
            _cleanup_memory()
        elif stage == "dashboard":
            from pinnsurance.viz.dashboard import build_interactive_dashboard

            fltorch_metrics = _enrich_pino_v3_metrics(fltorch_metrics, base_metrics)
            t_d0 = time.perf_counter()
            dash_path = build_interactive_dashboard(
                base_metrics,
                upgrades_metrics,
                out_dir / "figures",
                out_dir / "dashboard" / "pinnsurance_dashboard.html",
                fltorch_metrics=fltorch_metrics,
            )
            elapsed_d = time.perf_counter() - t_d0
            print(f"[fltorch: Dashboard] Built {dash_path} in {elapsed_d:.2f}s", flush=True)
            _cleanup_memory()

    fltorch_metrics = _enrich_pino_v3_metrics(fltorch_metrics, base_metrics)
    _save_json(fltorch_metrics_path, fltorch_metrics)
    write_fltorch_summary_md(
        fltorch_metrics, base_metrics, out_dir / "tables" / "fltorch_summary.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

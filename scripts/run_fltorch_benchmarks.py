"""Staged fltorch second-order Levenberg-Marquardt benchmark runner CLI for PinnSurance.

Stages:
    pinn2d    : 2D Black-Scholes FP64 LM QVI-PINN vs FD2DSolver, OOS, and 2D hedging
    pinn4d    : 4D Heston + Hull-White FP64 LM QVI-PINN, OOS, and 4D DVR hedging
    pinn5d    : 5D Heston + Hull-White + CIR Mortality FP64 LM QVI-PINN and OOS
                (all three: multi-seed via --pinn-seeds; sequential runs accumulate per seed)
    hedge4d   : Refresh the primary 4D hedge from its checkpoint without training (opt-in)
    dual_fl   : Certified Brown-Smith-Sun primal-dual bounds for 2D/4D/5D fltorch models
    pino_v3   : FiLM-PINO v3 (Adam + fltorch Krylov-CG LM polish), 20 LHS unseen & S2 SCR
    pino_v4   : Direct LM parametric PINO with on-policy polish, paired CV-LSM, primal-dual
                certificates and importance-sampled SCR (--pino-eval-only reprices the
                unseen contracts with the saved checkpoints, without training; adding
                --pino-refresh-certs also certifies contracts of that same evaluation)
    ratchet4d : 2D FD Ratchet parity & 4D Heston+HW Plain vs High-Water-Mark Ratchet GMWB
                (multi-seed via --ratchet-seeds; sequential runs accumulate per seed), with dual
                upper bounds and ratchet-minus-plain dominance checks for every seed
    plots     : Generate Fig 8 fltorch breakthrough publication figure
    dashboard : Build offline HTML5 executive dashboard with fltorch 2nd-Order LM tab

Output goes to ``results/`` in standard mode and ``results_quick/`` in quick mode.
Quick mode refuses to write into ``results/`` unless ``--force-overwrite`` is given.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from datetime import datetime, timezone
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

from pinnsurance.benchmarks.fltorch_ablation import (
    build_run_manifest,
    json_sanitize as _json_sanitize,
    sha256_file,
    stamp_nonfinite_conversions,
)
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
    _paired_note, _paired_pino_comparison, dual_inclusion_status, enrich_pino_v3_metrics,
    format_pino_v3_verdict, format_pino_v4_verdict, pino_certificate_provenance,
    pino_comparison_blocks, pino_own_oos_comparison, pino_unseen_error_stats, primal_dual_interval,
    plain_seed_inclusion, ratchet_dominance, ratchet_dual_by_seed,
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
            "w_no_arb": 0.05,
            "n_no_arb": 32,
            "no_arb_weights": (1.0, 0.5, 6.0),
            "no_arb_margin": 0.0,
            "no_arb_beta": None,
            "inception_fraction": 0.10,
            "n_rad_passes": 2,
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
            "w_no_arb": 0.05,
            "n_no_arb": 32,
            "no_arb_weights": (1.0, 0.5, 6.0),
            "no_arb_margin": 0.0,
            "no_arb_beta": None,
            "inception_fraction": 0.10,
            "n_rad_passes": 2,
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
            "w_no_arb": 0.05,
            "n_no_arb": 32,
            "no_arb_weights": (1.0, 0.5, 6.0),
            "no_arb_margin": 0.0,
            "no_arb_beta": None,
            "inception_fraction": 0.10,
            "n_rad_passes": 2,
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
            "use_mixed_innovations": True,
            "use_exact_terminal_hedge": True,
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
            "polish_test_paths": 256,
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
            "w_term": 10.0,
            "w_w0": 1.0,
            "inception_fraction": 0.10,
            "n_rad_passes": 2,
            "n_gamma": 17,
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
            "arch": "shape_convex",
            "w_no_arb": 0.0,
            "n_no_arb": 1024,
            "no_arb_weights": (1.0, 0.5, 6.0),
            "no_arb_margin": 0.0,
            "no_arb_beta": None,
            "inception_fraction": 0.10,
            "n_rad_passes": 2,
            "control_variate": True,
            "refine_steps": 6,
            "hidden_dim": 32,
            "num_layers": 2,
            "activation": "silu",
            "first_period_steps": 70,
            "warm_period_steps": 35,
            "scaling": "identity",
            "log_every": 25,
            "n_pde": 2048,
            "n_term": 2048,
            "n_bc": 256,
            "w_term": 25.0,
            "reachable_fraction": 0.15,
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
            "arch": "shape_convex",
            "w_no_arb": 0.0,
            "n_no_arb": 1024,
            "no_arb_weights": (1.0, 0.5, 6.0),
            "no_arb_margin": 0.0,
            "no_arb_beta": None,
            "inception_fraction": 0.10,
            "n_rad_passes": 2,
            "control_variate": True,
            "refine_steps": 6,
            "hidden_dim": 32,
            "num_layers": 2,
            "activation": "silu",
            "first_period_steps": 70,
            "warm_period_steps": 35,
            "scaling": "identity",
            "log_every": 25,
            "n_pde": 2048,
            "n_term": 2048,
            "n_bc": 256,
            "w_term": 25.0,
            "reachable_fraction": 0.15,
            "n_oos": 60_000,
            "oos_substeps": 24,
            "hedge_paths": 1_500,
            "hedge_substeps": 24,
            "solver": "auto",
        },
        "pinn5d": {
            "arch": "shape_convex",
            "w_no_arb": 0.0,
            "n_no_arb": 1024,
            "no_arb_weights": (1.0, 0.5, 6.0),
            "no_arb_margin": 0.0,
            "no_arb_beta": None,
            "inception_fraction": 0.10,
            "n_rad_passes": 2,
            "control_variate": True,
            "refine_steps": 6,
            "hidden_dim": 40,
            "num_layers": 2,
            "activation": "silu",
            "first_period_steps": 80,
            "warm_period_steps": 50,
            "scaling": "identity",
            "log_every": 25,
            "n_pde": 2560,
            "n_term": 2560,
            "n_bc": 256,
            "w_term": 25.0,
            "reachable_fraction": 0.15,
            "n_oos": 60_000,
            "oos_substeps": 24,
            "solver": "auto",
        },
        "dual_fl": {
            "n_outer": 256,
            "n_inner": 0,
            "method": "ito",
            "antithetic": True,
            "use_mixed_innovations": True,
            "use_exact_terminal_hedge": True,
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
            "polish_test_paths": 16_384,
            "polish_on_policy_fraction": 0.65,
            "cert_contracts": 3,
            "cert_n_outer": 32,
            "cert_n_oos": 30_000,
            "cert_n_w": 31,
            "cert_n_a": 15,
            "n_unseen": 60,
            "lsm_n_reg": 25_000,
            "lsm_n_oos": 40_000,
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
            "w_term": 10.0,
            "w_w0": 1.0,
            "inception_fraction": 0.10,
            "n_rad_passes": 3,
            "n_gamma": 41,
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
            "first_period_steps": 48,
            "warm_period_steps": 24,
            "log_every": 25,
            "n_pde": 3584,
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


def _load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_json(path: Path, data: Mapping[str, Any]) -> None:
    if "dual_fl" in data:
        data = {**data, "plain_seed_inclusion": plain_seed_inclusion(data)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(stamp_nonfinite_conversions(data, "fltorch"), f, indent=2)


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


# Older call sites passed one object under several names. Dropping the extra names is harmless.
_LEGACY_ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"model", "pinn_model", "value_model"}),
    frozenset({"params", "market_params", "bs_params", "hhw_params"}),
)


def _call_adapted(
    fn: Callable[..., Any],
    candidates: Mapping[str, Any],
    aliases: Mapping[str, tuple[str, ...]] | None = None,
) -> Any:
    """Invoke ``fn`` with ``candidates``, renaming arguments through ``aliases`` where needed.

    ``aliases`` maps a canonical key to alternative parameter names. A candidate that ``fn`` does
    not accept raises ``TypeError``, so a requested option can never be ignored silently. The only
    exception is a duplicate name from ``_LEGACY_ALIAS_GROUPS`` whose value was already passed,
    which is dropped with a message.
    """
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**candidates)

    kwargs: dict[str, Any] = {}
    unmatched: list[str] = []
    for key, value in candidates.items():
        names = (key, *(aliases or {}).get(key, ()))
        target = next((name for name in names if name in params and name not in kwargs), None)
        if target is None:
            unmatched.append(key)
        else:
            kwargs[target] = value
    duplicates = [
        key for key in unmatched
        if any(key in group and any(name in kwargs for name in group) for group in _LEGACY_ALIAS_GROUPS)
    ]
    unexpected = sorted(set(unmatched) - set(duplicates))
    fn_name = getattr(fn, "__qualname__", repr(fn))
    if unexpected:
        raise TypeError(f"{fn_name} does not accept the requested argument(s): {', '.join(unexpected)}")
    if duplicates:
        print(f"[fltorch] {fn_name}: dropped duplicate alias argument(s) {', '.join(duplicates)}", flush=True)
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


PINN_FIT_KEYS: tuple[str, ...] = (
    "first_period_steps",
    "warm_period_steps",
    "n_pde",
    "n_term",
    "n_bc",
    "w_no_arb",
    "n_no_arb",
    "no_arb_weights",
    "no_arb_margin",
    "no_arb_beta",
    "inception_fraction",
    "n_rad_passes",
    "refine_steps",
    "solver",
    "scaling",
    "log_every",
)


def _pinn_market(dim: int) -> tuple[Any, MortalityParams | None]:
    """Default market and mortality parameters of the ``dim``-dimensional benchmark."""
    if dim == 2:
        return BlackScholesParams(), None
    if dim == 4:
        return HestonHWParams(), None
    if dim == 5:
        return HestonHWParams(), MortalityParams()
    raise ValueError(f"Unsupported dim={dim}")


def _fit_fl_qvipinn(
    dim: int, cfg: Mapping[str, Any], device: torch.device, seed: int
) -> tuple[Any, dict[str, Any]]:
    """Build and train one fltorch QVI-PINN. Returns the model and its compact history."""
    market, mort = _pinn_market(dim)
    model = _call_adapted(
        _load_fl_qvipinn_cls(),
        {
            "dim": dim,
            "contract": GMWBContract(),
            "market_params": market,
            "mortality_params": mort,
            "bounds": DomainBounds(),
            "hidden_dim": cfg["hidden_dim"],
            "num_layers": cfg["num_layers"],
            "activation": cfg["activation"],
            "arch": cfg["arch"],
            **{k: cfg[k] for k in ("net_kwargs", "use_depleted_dp") if k in cfg},
            "dtype": torch.float64,
            "device": device,
        },
        aliases={"market_params": ("params", "bs_params", "hhw_params")},
    )
    started = time.perf_counter()
    fit_args = {k: cfg[k] for k in PINN_FIT_KEYS}
    fit_args.update({k: cfg[k] for k in ("reachable_fraction", "shape_tau_min", "w_term") if k in cfg})
    hist = _call_adapted(model.fit, {"seed": seed, **fit_args})
    elapsed = time.perf_counter() - started
    price = float(model.price_at_inception())
    return model, _compact_pinn_history(hist, fallback_elapsed=elapsed, fallback_price=price)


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
            {"path": ckpt_path, "device": device,
             **({"use_depleted_dp": True} if preset[f"pinn{dim}d"].get("use_depleted_dp") else {})},
            aliases={"path": ("ckpt_path", "checkpoint_path", "filepath")},
        )
    if mode != "quick":
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Run --stages pinn{dim}d first or pass --mode quick."
        )

    model, _ = _fit_fl_qvipinn(dim, preset[f"pinn{dim}d"], device, seed)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_path)
    return model


# ---------------------------------------------------------------------------
# Stages 1-3: pinn2d, pinn4d, pinn5d
# ---------------------------------------------------------------------------
PINN_SEED_METRICS: tuple[str, ...] = (
    "pinn_price",
    "oos_price",
    "mean_pde_rmse",
    # 2D only
    "pinn_vs_fd_bps",
    "surface_err_median_bps",
)


def _pinn_primary_seed(per_seed: Mapping[str, Mapping[str, Any]], dim: int) -> int | None:
    """Seed whose model is stored in the unsuffixed ``fl_pinn_{dim}d.pt``, if any."""
    name = f"fl_pinn_{dim}d.pt"
    return next((int(k) for k, e in per_seed.items() if str(e.get("checkpoint", "")).endswith(name)), None)


def _aggregate_pinn_seeds(
    per_seed: Mapping[str, Mapping[str, Any]], dim: int, static_fields: Mapping[str, Any]
) -> dict[str, Any]:
    """Build a ``pinn{dim}d`` metrics block from all accumulated seeds.

    Unlike ``ratchet4d``, the top-level results are not seed means: they belong to the primary
    seed, so later stages that load ``fl_pinn_{dim}d.pt`` see the metrics of that exact model.
    """
    ordered = {str(s): dict(per_seed[str(s)]) for s in sorted(int(k) for k in per_seed)}
    primary_seed = _pinn_primary_seed(ordered, dim)
    if primary_seed is None:
        raise ValueError(f"No stored seed owns fl_pinn_{dim}d.pt")
    per_seed_only = ("seed", "config", "preset_config", "oos_price", "mean_pde_rmse")
    res = dict(static_fields)
    res.update({k: v for k, v in ordered[str(primary_seed)].items() if k not in per_seed_only})
    res["primary_seed"] = primary_seed
    res["per_seed"] = ordered
    res["multi_seed_summary"] = _summarize_seeds(ordered, PINN_SEED_METRICS)
    res["stage_elapsed_sec"] = float(static_fields.get("fd_elapsed_sec", 0.0)) + sum(
        _finite_or_none(e.get("stage_elapsed_sec")) or 0.0 for e in ordered.values()
    )
    return res


def _run_pinn_seeds(
    dim: int,
    preset: Mapping[str, Any],
    device: torch.device,
    pinn_seeds: list[int],
    out_dir: Path,
    existing: Mapping[str, Any] | None,
    oos_seed_offset: int,
    static_fields: Mapping[str, Any] | None = None,
    extras: Callable[[Any, float, int, bool], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train and evaluate a QVI-PINN for each seed, merged with stored seeds.

    ``extras(model, price, seed, is_primary)`` adds dimension-specific results to a seed.
    """
    from pinnsurance.solvers.lsm import evaluate_policy_oos

    seeds = sorted({int(s) for s in pinn_seeds})
    if not seeds:
        raise ValueError("pinn_seeds must contain at least one seed")
    stage = f"pinn{dim}d"
    cfg = preset[stage]
    config = _json_sanitize({k: v for k, v in cfg.items() if k != "log_every"})
    contract = GMWBContract()
    market, mort = _pinn_market(dim)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if existing and not existing.get("per_seed"):
        print(f"[fltorch: {stage}] Replacing a stored result that has no per-seed data.", flush=True)
    per_seed = _retained_seeds(existing, config, stage)
    for s in seeds:
        started = time.perf_counter()
        # A seed never takes over the unsuffixed checkpoint of a different stored seed.
        is_primary = _pinn_primary_seed(per_seed, dim) in (None, s)
        ckpt_path = ckpt_dir / f"fl_pinn_{dim}d{'' if is_primary else f'_s{s}'}.pt"
        model, hist = _fit_fl_qvipinn(dim, cfg, device, s)
        model.save(ckpt_path)
        price = float(model.price_at_inception())
        oos = _call_adapted(evaluate_policy_oos, dict(
            policy_fn=_refined_policy(model.policy_fn, cfg["refine_steps"]),
            control_variate=cfg["control_variate"],
            dim=dim,
            contract=contract,
            params=market,
            mortality_params=mort,
            n_paths=cfg["n_oos"],
            substeps_per_year=cfg["oos_substeps"],
            seed=s + oos_seed_offset,
            device=device,
        ))
        entry: dict[str, Any] = {
            "seed": s,
            "config": config,
            "preset_config": config,
            "pinn_price": price,
            "pinn_history": hist,
            "mean_pde_rmse": hist["mean_pde_rmse"],
            "oos": {"pinn": oos},
            "oos_price": float(oos["price"]),
            **(extras(model, price, s, is_primary) if extras is not None else {}),
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": sha256_file(ckpt_path),
        }
        entry["stage_elapsed_sec"] = float(time.perf_counter() - started)
        per_seed[str(s)] = entry
        fd_note = (
            f" ({entry['pinn_vs_fd_bps']:.2f} bps vs FD, SurfMed={entry['surface_err_median_bps']:.2f} bps)"
            if "pinn_vs_fd_bps" in entry
            else ""
        )
        print(
            f"[fltorch: {stage}] seed={s}{' (primary)' if is_primary else ''} | FL-PINN={price:.5f}{fd_note}, "
            f"OOS={oos['price']:.5f} +/- {oos['std_err']:.5f}, train={hist['total_elapsed_sec']:.1f}s, "
            f"total={entry['stage_elapsed_sec']:.1f}s",
            flush=True,
        )
        del model
        _cleanup_memory()

    res = _aggregate_pinn_seeds(per_seed, dim, {"a0_dollars": float(contract.a0), **(static_fields or {})})
    summary = res["multi_seed_summary"]
    if summary["n_seeds"] >= 2:
        print(
            f"[fltorch: {stage}] {summary['n_seeds']} seeds (primary {res['primary_seed']}), mean +/- std: "
            + ", ".join(
                f"{key}={summary[key]['mean']:{spec}} +/- {summary[key]['std']:{spec}}"
                for key, spec in (("pinn_price", ".5f"), ("oos_price", ".5f"), ("mean_pde_rmse", ".2e"))
                if key in summary
            ),
            flush=True,
        )
    return res


def run_stage_pinn2d(
    preset: Mapping[str, Any],
    device: torch.device,
    pinn_seeds: list[int],
    out_dir: Path,
    existing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from pinnsurance.hedging.backtest import run_2d_hedging_backtest, strip_pnl_arrays
    from pinnsurance.solvers.fd_2d import FD2DSolver

    cfg = preset["pinn2d"]
    contract = GMWBContract()
    bs = BlackScholesParams()

    # Fine-grid 2D FD reference, shared by every seed
    t_fd0 = time.perf_counter()
    fd = FD2DSolver(
        contract=contract,
        bs_params=bs,
        bounds=DomainBounds(),
        n_w=cfg["fd_nw"],
        n_a=cfg["fd_na"],
        n_tau=cfg["fd_ntau"],
    ).solve()
    fd_elapsed = time.perf_counter() - t_fd0
    fd_price = float(fd.price_at_inception())
    print(f"[fltorch: pinn2d] Fine-grid 2D FD={fd_price:.5f}, {fd_elapsed:.1f}s", flush=True)

    # 51x31 surface error grid on [0, 3] x [0, 1]
    ew = np.linspace(0.0, 3.0, 51, dtype=np.float64)
    ea = np.linspace(0.0, 1.0, 31, dtype=np.float64)
    ww, aa = np.meshgrid(ew, ea, indexing="ij")
    v_fd = np.asarray(fd.eval_value(0.0, ww, aa), dtype=np.float64)

    def _extras(model: Any, price: float, s: int, is_primary: bool) -> dict[str, Any]:
        err_bps = 1e4 * np.abs(np.asarray(model.eval_value(0.0, ww, aa), dtype=np.float64) - v_fd)
        out: dict[str, Any] = {
            "pinn_vs_fd_bps": price_error_bps(price, fd_price),
            "surface_err_median_bps": float(np.median(err_bps)),
            "surface_err_mean_bps": float(np.mean(err_bps)),
            "surface_err_max_bps": float(np.max(err_bps)),
        }
        if is_primary:
            out["hedging"] = strip_pnl_arrays(run_2d_hedging_backtest(
                fd_solver=fd,
                pinn_model=model,
                contract=contract,
                bs_params=bs,
                n_paths=cfg["hedge_paths"],
                substeps_per_year=cfg["hedge_substeps"],
                seed=s + 201,
                device=device,
                initial_price=fd_price,
            ))
        return out

    return _run_pinn_seeds(
        2, preset, device, pinn_seeds, out_dir, existing, oos_seed_offset=102,
        static_fields={"fd_price": fd_price, "fd_elapsed_sec": float(fd_elapsed)}, extras=_extras,
    )


def _hedge4d(model: Any, cfg: Mapping[str, Any], price: float, seed: int, device: torch.device) -> dict[str, Any]:
    from pinnsurance.hedging.backtest import run_4d_hedging_backtest, strip_pnl_arrays

    return strip_pnl_arrays(run_4d_hedging_backtest(
        pinn_model=model, contract=GMWBContract(), hhw_params=HestonHWParams(),
        policy_fn=_refined_policy(model.policy_fn, cfg["refine_steps"]),
        n_paths=cfg["hedge_paths"], substeps_per_year=cfg["hedge_substeps"],
        seed=seed + 350, device=device, initial_price=price,
    ))


def run_stage_hedge4d(metrics: dict[str, Any], device: torch.device, out_dir: Path) -> None:
    block = metrics.get("pinn4d") or {}
    seed = block.get("primary_seed")
    entry = (block.get("per_seed") or {}).get(str(seed))
    if not entry:
        raise ValueError("hedge4d requires existing pinn4d primary seed metrics")
    path = out_dir / "checkpoints" / "fl_pinn_4d.pt"
    model = _load_fl_qvipinn_cls().load(path, device=device)
    if not all(_lb_matches_checkpoint(row, path, model) for row in (block, entry)):
        raise ValueError("hedge4d checkpoint does not match the primary pinn4d metrics")
    block["hedging"] = entry["hedging"] = _hedge4d(model, entry["config"], entry["pinn_price"], int(seed), device)


def run_stage_pinn4d(
    preset: Mapping[str, Any],
    device: torch.device,
    pinn_seeds: list[int],
    out_dir: Path,
    existing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    def _extras(model: Any, price: float, s: int, is_primary: bool) -> dict[str, Any]:
        return {"hedging": _hedge4d(model, preset["pinn4d"], price, s, device)} if is_primary else {}

    return _run_pinn_seeds(
        4, preset, device, pinn_seeds, out_dir, existing, oos_seed_offset=321, extras=_extras
    )


def run_stage_pinn5d(
    preset: Mapping[str, Any],
    device: torch.device,
    pinn_seeds: list[int],
    out_dir: Path,
    existing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return _run_pinn_seeds(5, preset, device, pinn_seeds, out_dir, existing, oos_seed_offset=511)


# ---------------------------------------------------------------------------
# Stage 4: dual_fl
# ---------------------------------------------------------------------------
def _lb_matches_checkpoint(block: Mapping[str, Any], ckpt_path: Path, model: Any) -> bool:
    """Whether a stored stage result belongs to ``model``, which was loaded from ``ckpt_path``."""
    # A load-time boundary override changes the policy without changing the file hash.
    primary = (block.get("per_seed") or {}).get(str(block.get("primary_seed")), {})
    config = block.get("config") or primary.get("config") or {}
    if (getattr(model, "use_depleted_dp", False) is True) != bool(config.get("use_depleted_dp")):
        return False
    stored_hash = block.get("checkpoint_sha256")
    if stored_hash is not None:
        return ckpt_path.exists() and stored_hash == sha256_file(ckpt_path)
    # Results saved before hashes were recorded are identified by their inception price.
    price = _finite_or_none(block.get("pinn_price"))
    return price is not None and abs(price - float(model.price_at_inception())) <= 1e-9


def run_stage_dual_fl(
    preset: Mapping[str, Any],
    mode: str,
    device: torch.device,
    seed: int,
    out_dir: Path,
    fltorch_metrics: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
    allow_stale_lb: bool = False,
) -> dict[str, Any]:
    """Bracket each saved QVI-PINN between its own policy's OOS value and a dual upper bound.

    A stored lower bound is used only if it belongs to the loaded checkpoint. Otherwise the policy
    is simulated again, unless ``allow_stale_lb`` accepts a stored bound of another model.
    """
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
    ) -> dict[str, Any]:
        def _stored(block: Any) -> dict[str, float] | None:
            oos = ((block or {}).get("oos") or {}).get("pinn") or {}
            if oos.get("price") is None or oos.get("std_err") is None:
                return None
            return {"price": float(oos["price"]), "std_err": float(oos["std_err"])}

        block = fltorch_metrics.get(fl_key) or {}
        stored = _stored(block)
        if stored and _lb_matches_checkpoint(block, ckpt_dir / f"fl_pinn_{dim}d.pt", model):
            return {**stored, "lb_source": "stored, same checkpoint"}
        if allow_stale_lb:
            for source, old in ((f"stale fltorch {fl_key}", stored),
                                (f"stale Adam {base_key}", _stored(base_metrics.get(base_key)))):
                if old:
                    print(f"[fltorch: dual_fl] WARNING: {dim}D uses a {source} lower bound, which belongs "
                          "to a different policy.", flush=True)
                    return {**old, "lb_source": source}
        print(f"[fltorch: dual_fl] {dim}D has no lower bound for the current checkpoint, simulating it.", flush=True)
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
        return {"price": float(res["price"]), "std_err": float(res["std_err"]), "lb_source": "fresh"}

    def _run_one(
        label: str,
        dim: int,
        solver_obj: Any,
        market_p: Any,
        mort_p: Any,
        oos_info: dict[str, Any],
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
                "use_mixed_innovations": cfg["use_mixed_innovations"],
                "use_exact_terminal_hedge": cfg["use_exact_terminal_hedge"],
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
                "mean_gap_bps": float(1e4 * (ub_mean - lb_mean)),
                "ci95_gap_bps": float(1e4 * (ub_95 - lb_95)),
                "price_in_ci95": bool(lb_95 <= float(point_est) <= ub_95),
                "lb_source": oos_info["lb_source"],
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


def _polish_pino_v4(pino: Any, cfg: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Refine the fitted PINO in place and report held-out residuals."""
    polish = _load_optional(
        "pinnsurance.models.pino_policy_polish", "polish_pino_on_policy_trajectories"
    )
    if polish is None:
        raise ImportError("PINO polish requested but polish_pino_on_policy_trajectories is unavailable")
    started = time.perf_counter()
    report = _call_adapted(
        polish,
        {
            "model": pino,
            "n_paths": cfg["polish_paths"],
            "polish_steps": cfg["polish_steps"],
            "n_test_paths": cfg["polish_test_paths"],
            "on_policy_fraction": cfg["polish_on_policy_fraction"],
            **{k: cfg["polish_" + k] for k in ("w_interior", "inception_share") if "polish_" + k in cfg},
            "seed": seed + 5000,
            **{k: cfg[k] for k in ("n_pde", "n_term", "n_bc", "n_gamma", "refine_steps",
                                   "w_no_arb", "n_no_arb", "solver")},
        },
    )
    periods = {str(k): dict(p) for k, p in report["periods"].items()}
    signed = {
        key: float(np.mean([p[key] for p in periods.values()]))
        for key in ("pre_test_pde_mean", "post_test_pde_mean", "pre_test_term_mean", "post_test_term_mean")
        if periods and all(key in p for p in periods.values())
    }
    if signed:
        print("[fltorch: pino_v4] signed test residuals " +
              ", ".join(f"{key}={value:+.4e}" for key, value in signed.items()), flush=True)
    return {
        **signed,
        "accepted_periods": sum(bool(p["accepted"]) for p in periods.values()),
        "total_periods": len(periods),
        "elapsed_sec": time.perf_counter() - started,
        "n_test_paths": report["n_test_paths"],
        "test_seed": report["test_seed"],
        "mean_test_loss_ratio": float(np.mean([p["test_loss_ratio"] for p in periods.values()])),
        "test_improved_periods": sum(p["post_test_loss"] < p["pre_test_loss"] for p in periods.values()),
        "periods": periods,
    }


def _select_certificate_contracts(policies: list[Mapping[str, Any]], n: int) -> list[int]:
    """Row positions of ``n`` evaluated contracts, the most underpriced against their own policy first.

    This ordering makes the hardest contracts part of every partial cohort, which therefore is not
    representative of the population. All positions are returned when ``n`` covers the population.
    """
    if n >= len(policies):
        return list(range(len(policies)))

    def underpricing(i: int) -> float:
        price, own = (_finite_or_none(policies[i].get(k)) for k in ("pino_norm", "pino_oos_norm"))
        return math.inf if price is None or own is None else price - own

    return sorted(range(len(policies)), key=lambda i: (underpricing(i), i))[:max(n, 0)]


def _certify_pino_v4(
    pino: Any,
    policies: list[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    contract: GMWBContract,
    hhw: HestonHWParams,
    bounds: DomainBounds,
    device: torch.device,
    seed: int,
    checkpoint_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Primal-dual brackets for contracts of the current unseen evaluation.

    ``policies`` are its v4 rows. Every bracket records the ``eval_index`` and exact parameters of
    its contract. Returns ``None`` if disabled or unavailable.
    """
    chosen = _select_certificate_contracts(policies, int(cfg.get("cert_contracts", 0)))
    if not chosen:
        return None
    certify = _load_optional("pinnsurance.solvers.pino_certificate", "certify_pino_lhs_suite")
    if certify is None:
        return None
    psi = np.array([[policies[i][k] for k in ("alpha", "g", "kappa", "x0", "rho_sv")] for i in chosen])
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
    # As in dual_fl, the 95% gap spans both confidence limits; mean_gap_bps is mean UB minus mean LB.
    report["rows"] = [
        {
            **row,
            "eval_index": int(policies[i].get("policy_idx", i)),
            "policy_idx": int(policies[i].get("policy_idx", i)),
            "psi": psi[j].tolist(),
            "checkpoint_sha256": checkpoint_sha256,
            "mean_gap_bps": 1e4 * (row["ub_mean"] - row["lb_mean"]),
            "ci95_gap_bps": 1e4 * (row["ub_95"] - row["lb_95"]),
            "source_eval_population": "current_eval",
        }
        for j, (i, row) in enumerate(zip(chosen, report["rows"], strict=True))
    ]
    report.update(
        n_outer=int(cfg["cert_n_outer"]),
        n_oos=int(cfg["cert_n_oos"]),
        n_eval_population=len(policies),
        selection="all" if len(chosen) == len(policies) else "most_underpriced_vs_own_oos_first",
        checkpoint_sha256=checkpoint_sha256,
        mean_gap_bps=float(np.mean([row["mean_gap_bps"] for row in report["rows"]])),
        mean_ci95_gap_bps=float(np.mean([row["ci95_gap_bps"] for row in report["rows"]])),
        elapsed_sec=time.perf_counter() - started,
    )
    print(
        f"[fltorch: pino_v4] dual certificates (n={report['n_contracts']} of {len(policies)} evaluated): "
        f"mean UB-LB={report['mean_gap_bps']:+.1f} bps, mean 95% gap={report['mean_ci95_gap_bps']:.1f} bps, "
        f"point inside {report['point_in_interval_rate']:.0%}, {report['elapsed_sec']:.1f}s",
        flush=True,
    )
    return report


def _evaluate_pino_v4_unseen(
    pino: Any,
    ckpt_dir: Path,
    cfg: Mapping[str, Any],
    device: torch.device,
    seed: int,
    hist: Mapping[str, Any],
    base_metrics: Mapping[str, Any],
    fltorch_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Price v4 and any saved v2/v3 on the same unseen contracts, against one CV-LSM each.

    ``hist`` is the compact v4 training history, or empty if unknown. Returns the metrics to
    store in ``pino_v4``, including every version against the v4 own-policy OOS value.
    """
    from pinnsurance.models.pino import GMWBPINO
    from pinnsurance.solvers.lsm import ControlRandomizedLSM, evaluate_policy_oos

    started = time.perf_counter()
    contract, hhw = GMWBContract(), HestonHWParams()
    ranges, bounds = PINOParamRanges(), DomainBounds()
    models = {"v4": pino}
    for version, name in (("v2", "pino_4d.pt"), ("v3", "pino_4d_v3.pt")):
        path = ckpt_dir / name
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

    result: dict[str, Any] = dict(unseen_policies=rows["v4"], unseen_summary=pino_unseen_error_stats(rows["v4"]))
    if hist.get("mean_pde_rmse") is not None:
        result["unseen_summary"]["mean_pde_rmse"] = hist["mean_pde_rmse"]
    v4_seconds = hist.get("total_elapsed_sec")
    for version, block in (("v2", base_metrics.get("stage3")), ("v3", fltorch_metrics.get("pino_v3"))):
        if version not in rows:
            continue
        seconds = ((block or {}).get("pino_history") or {}).get("total_elapsed_sec")
        ratio = v4_seconds / seconds if v4_seconds and seconds else None
        paired = _paired_pino_comparison(rows["v4"], rows[version], ratio)
        paired["n_v4_wins"] = paired.pop("n_v3_wins")
        result[f"paired_vs_{version}"] = paired
        result[f"{version}_ref"] = pino_unseen_error_stats(rows[version])
        result[f"{version}_unseen_policies"] = rows[version]
    if "v2" in rows and "v3" in rows:
        result["v3_vs_v2"] = _paired_pino_comparison(rows["v3"], rows["v2"], None)
    result.update(pino_own_oos_comparison(rows))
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
    own_stats = result["v4_vs_own_oos"]
    print(
        f"[fltorch: pino_v4] v4 vs own-policy OOS: mean={own_stats['mean_bps']:+.1f}, "
        f"MAE={own_stats['mae_bps']:.1f}, RMSE={own_stats['rmse_bps']:.1f} bps, below by > 2 SE: "
        f"{own_stats['n_below_own_2se']}/{own_stats['n']} ({own_stats['n_below_own_bonferroni']} Bonferroni), "
        f"worst contract {own_stats['worst_policy_idx']} ({own_stats['worst_diff_bps']:+.1f} bps)",
        flush=True,
    )
    result["eval_elapsed_sec"] = time.perf_counter() - started
    return result


# Results of a full pino_v4 run that an evaluation-only run cannot refresh.
PINO_V4_TRAINING_KEYS: tuple[str, ...] = (
    "checkpoint",
    "pino_history",
    "polish_summary",
    "dual_certificates",
    "solvency2",
    "solvency2_is",
    "stage_elapsed_sec",
)


def run_stage_pino_v4_eval_only(
    preset: Mapping[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
    base_metrics: Mapping[str, Any],
    fltorch_metrics: Mapping[str, Any],
    refresh_certs: bool = False,
) -> dict[str, Any]:
    """Refresh the unseen-contract evaluation from saved checkpoints, which are never written.

    ``refresh_certs`` also replaces the stored dual certificates by certificates of contracts from
    this evaluation. Without it, stored certificates are kept and reported as historical unless
    they match the current contracts and checkpoint.
    """
    checkpoint = out_dir / "checkpoints" / "pino_4d_v4.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"--pino-eval-only needs {checkpoint}. Run --stages pino_v4 without the flag first."
        )
    cls = _import_symbol(("pinnsurance.models.pino_v4",), "FLParametricPINO")
    pino = cls.load(checkpoint, device=device)
    prior = fltorch_metrics.get("pino_v4") or {}
    result = {"checkpoint": str(checkpoint), **{k: prior[k] for k in PINO_V4_TRAINING_KEYS if k in prior}}
    cfg = preset["pino_v4"]
    result["baseline_mode"] = getattr(pino, "baseline_mode", "linear")
    checkpoint_hash = sha256_file(checkpoint)
    result.update(_evaluate_pino_v4_unseen(
        pino, checkpoint.parent, cfg, device, seed, result.get("pino_history") or {},
        base_metrics, fltorch_metrics,
    ), eval_only=True, checkpoint_sha256=checkpoint_hash)
    if refresh_certs:
        certificates = _certify_pino_v4(
            pino, result["unseen_policies"], cfg, GMWBContract(), HestonHWParams(), DomainBounds(),
            device, seed, checkpoint_hash,
        )
        if certificates is None:
            raise RuntimeError("--pino-refresh-certs was requested, but no certificates could be computed")
        result["dual_certificates"] = certificates
    cohort = pino_certificate_provenance(result)
    if cohort and not cohort["is_current"]:
        print(f"[fltorch: pino_v4] WARNING: dual certificates not refreshed. {cohort['text']}", flush=True)
    print(
        f"[fltorch: pino_v4] evaluation only (n={len(result['unseen_policies'])}): "
        f"{result['eval_elapsed_sec']:.1f}s, no training",
        flush=True,
    )
    return result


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
            f"mean untouched-test loss ratio={polish_summary['mean_test_loss_ratio']:.3f} "
            f"({polish_summary['test_improved_periods']} improved), "
            f"{polish_summary['elapsed_sec']:.1f}s (fit + polish {hist['total_elapsed_sec']:.1f}s)",
            flush=True,
        )
    checkpoint = out_dir / "checkpoints" / "pino_4d_v4.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    pino.save(checkpoint)

    result: dict[str, Any] = {
        "baseline_mode": cfg["baseline_mode"], "baseline_kwargs": cfg["baseline_kwargs"],
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint), "pino_history": hist,
    }
    if polish_summary is not None:
        result["polish_summary"] = polish_summary
    result.update(_evaluate_pino_v4_unseen(
        pino, checkpoint.parent, cfg, device, seed, hist, base_metrics, fltorch_metrics
    ))

    certificates = _certify_pino_v4(
        pino, result["unseen_policies"], cfg, contract, hhw, bounds, device, seed, result["checkpoint_sha256"]
    )
    if certificates is not None:
        result["dual_certificates"] = certificates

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
    "ratchet_dual_ci95_gap_bps",
)

# Simulation seeds of consecutive training seeds are this far apart. Without the stride, the ratchet
# paths of one seed (s + 622) would equal the plain paths of the next one (s + 1 + 621).
RATCHET_SIM_SEED_STRIDE = 100_000
_RATCHET_SIM_BASE_SEED = 2026


def _ratchet_sim_seed(seed: int, offset: int) -> int:
    """Simulation seed for training seed ``seed``, independent of which other seeds are run with it."""
    seed_idx = (seed - _RATCHET_SIM_BASE_SEED) % 10_000
    return seed + RATCHET_SIM_SEED_STRIDE * seed_idx + offset


def _joint_option_value(ratchet: Mapping[str, Any], plain: Mapping[str, Any]) -> dict[str, Any]:
    """Bracket ``V_ratchet - V_plain`` by ``[L_R - U_P, U_R - L_P]``, in bps.

    ``L_R - L_P`` alone is a difference of two lower bounds and bounds the option value on neither side.
    """
    return {
        "seed": ratchet.get("seed"),
        "mean_bps": [1e4 * (ratchet["lb_mean"] - plain["ub_mean"]), 1e4 * (ratchet["ub_mean"] - plain["lb_mean"])],
        "ci95_bps": [1e4 * (ratchet["lb_95"] - plain["ub_95"]), 1e4 * (ratchet["ub_95"] - plain["lb_95"])],
        "lower_minus_lower_bps": 1e4 * (ratchet["lb_mean"] - plain["lb_mean"]),
        "note": (
            "[L_R - U_P, U_R - L_P]. ci95_bps combines four one-sided 97.5% limits, so its sampling "
            "coverage is at least 90% by Bonferroni."
        ),
    }


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _summarize_seeds(
    per_seed: Mapping[str, Mapping[str, Any]], metrics: tuple[str, ...]
) -> dict[str, Any]:
    """Aggregate per-seed metrics into ``{metric: {mean, std, min, max, n}}``.

    ``std`` is the sample standard deviation (``ddof=1``), or ``0.0`` for a single seed.
    Metrics that no seed recorded are omitted.
    """
    seeds = sorted(int(k) for k in per_seed)
    summary: dict[str, Any] = {"n_seeds": len(seeds), "seeds": seeds}
    for key in metrics:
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
    summary = _summarize_seeds(ordered, RATCHET_SEED_METRICS)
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
    # Every seed carries its own bounds; the top level shows those of the first seed that has them.
    for key in ("fl_4d_ratchet_dual", "fl_4d_plain_dual", "ratchet_option_value_joint"):
        first = next((e[key] for e in ordered.values() if isinstance(e.get(key), Mapping)), None)
        if first is not None:
            res[key] = first
    checks = [e["ratchet_dominance"] for e in ordered.values() if isinstance(e.get("ratchet_dominance"), Mapping)]
    if checks:
        res["ratchet_dominance"] = {
            "n_violations": sum(c["n_violations"] for c in checks),
            "worst_violation_bps": min(c["worst_violation_bps"] for c in checks),
            "n_grid": sum(c["n_grid"] for c in checks),
            "n_seeds": len(checks),
        }
    res["per_seed"] = ordered
    res["multi_seed_summary"] = summary
    res["stage_elapsed_sec"] = float(
        sum(_finite_or_none(e.get("stage_elapsed_sec")) or 0.0 for e in ordered.values())
    )
    return res


def _retained_seeds(
    existing: Mapping[str, Any] | None,
    config: Mapping[str, Any],
    stage: str,
) -> dict[str, dict[str, Any]]:
    """Return earlier per-seed results of ``stage`` that were produced with the same preset.

    Entries without a recorded preset are dropped, because they cannot be shown to match.
    """
    prior = existing.get("per_seed") if isinstance(existing, Mapping) else None
    kept: dict[str, dict[str, Any]] = {}
    for key, entry in (prior.items() if isinstance(prior, Mapping) else ()):
        if not isinstance(entry, Mapping):
            continue
        recorded = entry.get("preset_config", entry.get("config"))
        if not isinstance(recorded, Mapping) or not recorded:
            print(
                f"[fltorch: {stage}] Dropping stored seed {key}: it has no recorded preset, so it cannot "
                "be matched with the current one.",
                flush=True,
            )
            continue
        if dict(recorded) != dict(config):
            print(
                f"[fltorch: {stage}] Dropping stored seed {key}: it used a different preset "
                "and cannot be averaged with the current one.",
                flush=True,
            )
            continue
        kept[str(int(key))] = dict(entry)
    return kept


def _retained_ratchet_seeds(
    existing_ratchet4d: Mapping[str, Any] | None,
    config: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    return _retained_seeds(existing_ratchet4d, config, "ratchet4d")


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
    if cfg.get("residual_dom"):
        params = inspect.signature(FLRatchetQVIPINN).parameters
        if "plain_reference_model" not in params and not any(p.kind == p.VAR_KEYWORD for p in params.values()):
            raise TypeError("--ratchet-residual-dom requires FLRatchetQVIPINN(plain_reference_model=...)")
    evaluate_oos = (
        _load_optional("pinnsurance.solvers.ratchet_dual", "evaluate_ratchet_policy_oos_cv")
        if cfg.get("use_cv_oos", True)
        else None
    )
    use_cv = evaluate_oos is not None
    if evaluate_oos is None:
        evaluate_oos = _load_eval_ratchet_oos()
    # Dual settings do not affect the prices averaged over seeds.
    config = _json_sanitize({
        **{k: v for k, v in cfg.items() if k != "log_every" and not k.startswith("dual_")},
        "sim_seed_stride": RATCHET_SIM_SEED_STRIDE,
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
        reference: Any = None,
    ) -> tuple[Any, dict[str, Any], Path]:
        model = _call_adapted(
            FLRatchetQVIPINN,
            {
                "dim": dim,
                "contract": contract,
                "market_params": market_p,
                "bounds": bounds,
                "enable_ratchet": enable_ratchet,
                **({"plain_reference_model": reference} if reference is not None else {}),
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
                "n_gamma": cfg["n_gamma"],
                "w_term": cfg["w_term"],
                "w_w0": cfg["w_w0"],
                "w_no_arb": cfg["w_no_arb"],
                "inception_fraction": cfg["inception_fraction"],
                "n_rad_passes": cfg["n_rad_passes"],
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
                **({"control_variate": True} if use_cv else {}),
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

    def _dual_bound(
        model: Any, oos: Mapping[str, Any], point: float, s: int, enable_ratchet: bool
    ) -> dict[str, Any] | None:
        """4D dual upper bound, paired with the model's own-policy lower bound."""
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
                "enable_ratchet": enable_ratchet,
                "ratchet_cap": ratchet_cap,
                "mortality_age_x0": x0,
                "n_outer": cfg["dual_n_outer"],
                "n_w": cfg["dual_n_w"],
                "n_a": cfg["dual_n_a"],
                "substeps_per_year": cfg["oos_substeps"],
                "refine_steps": cfg["refine_steps"],
                "seed": _ratchet_sim_seed(s, 631 if enable_ratchet else 632),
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
            label=f"4D Heston+HW {'Ratchet' if enable_ratchet else 'Plain'} (fltorch)",
            lb_mean=out["lower_bound"], lb_se=out["lower_se"], lb_95=lb_95,
            ub_mean=out["upper_bound"], ub_se=out["upper_se"], ub_95=ub_95,
            gap_bps=1e4 * max(ub_95 - lb_95, 0.0),
            mean_gap_bps=1e4 * (out["upper_bound"] - out["lower_bound"]),
            ci95_gap_bps=1e4 * (ub_95 - lb_95),
            price_in_ci95=bool(lb_95 <= point <= ub_95),
            **{k: ub[k] for k in ("method_used", "n_outer", "n_w", "n_a", "elapsed_sec") if k in ub},
        )
        return out

    # Value slices along w in [0, 3] (61 points each: compact JSON payload)
    w_slice = np.linspace(0.0, 3.0, 61, dtype=np.float64)
    a_ones = np.ones_like(w_slice)
    v_init = np.full_like(w_slice, hhw.v0)
    r_init = np.full_like(w_slice, hhw.r0)
    # Same-seed ratchet and plain values are also compared on a wider state grid at t = 0.
    dominance_axes = {
        "w": w_slice,
        "a": np.array([0.25, 0.5, 0.75, 1.0]),
        "v": hhw.v0 * np.array([0.5, 1.0, 2.0]),
        "r": hhw.r0 + np.array([-0.02, 0.0, 0.02]),
    }
    dominance_grid = [z.reshape(-1) for z in np.meshgrid(*dominance_axes.values(), indexing="ij")]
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
            4, True, hhw, f"fl_ratchet_4d{suffix}.pt", s + 603,
            reference=fl_plain_4d if cfg.get("residual_dom") else None,
        )
        price_2d = float(fl_ratchet_2d.price_at_inception())
        price_plain = float(fl_plain_4d.price_at_inception())
        price_ratchet = float(fl_ratchet_4d.price_at_inception())

        # 3) OOS lower bounds. The 2D FD policy ignores (v, r) and reuses the ratchet paths,
        #    so its difference from the PINN policy is a common-random-number comparison.
        oos_plain = _evaluate_oos(fl_plain_4d.policy_fn, False, _ratchet_sim_seed(s, 621))
        oos_ratchet = _evaluate_oos(fl_ratchet_4d.policy_fn, True, _ratchet_sim_seed(s, 622))
        oos_fd_policy = _evaluate_oos(fd_ratchet.policy_fn, True, _ratchet_sim_seed(s, 622))
        oos_plain_p = float(oos_plain["price"])
        oos_ratchet_p = float(oos_ratchet["price"])
        oos_fd_pol_p = float(oos_fd_policy["price"])
        dual = _dual_bound(fl_ratchet_4d, oos_ratchet, price_ratchet, s, True)
        dual_plain = _dual_bound(fl_plain_4d, oos_plain, price_plain, s, False)
        gw, ga, gv, gr = dominance_grid
        dominance = ratchet_dominance(*(
            np.asarray(m.eval_value(0.0, gw, ga, v=gv, r=gr), dtype=np.float64)
            for m in (fl_ratchet_4d, fl_plain_4d)
        ))
        dominance["grid"] = {name: len(axis) for name, axis in dominance_axes.items()}

        slice_plain_4d, slice_ratchet_4d = (
            np.asarray(m.eval_value(0.0, w_slice, a_ones, v=v_init, r=r_init), dtype=np.float64).reshape(-1)
            for m in (fl_plain_4d, fl_ratchet_4d)
        )
        return {
            "seed": s,
            "config": config,
            "preset_config": config,
            "sim_seeds": {
                "plain_oos": _ratchet_sim_seed(s, 621), "ratchet_oos": _ratchet_sim_seed(s, 622),
                "ratchet_dual": _ratchet_sim_seed(s, 631), "plain_dual": _ratchet_sim_seed(s, 632),
            },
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
            **({"fl_4d_ratchet_dual": dual, "ratchet_dual_ci95_gap_bps": dual["ci95_gap_bps"]} if dual else {}),
            **({"fl_4d_plain_dual": dual_plain} if dual_plain else {}),
            **({"ratchet_option_value_joint": _joint_option_value(dual, dual_plain)} if dual and dual_plain else {}),
            "ratchet_dominance": {
                **dominance, "slice": ratchet_dominance(slice_ratchet_4d, slice_plain_4d),
            },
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
            "checkpoints_sha256": {
                p.name: sha256_file(p) for p in (ckpt_2d, ckpt_4d_plain, ckpt_4d_ratchet)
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
        check, joint = entry["ratchet_dominance"], entry.get("ratchet_option_value_joint")
        print(
            f"[fltorch: ratchet4d] seed={s} | ratchet < plain at {check['n_violations']}/{check['n_grid']} "
            f"grid points (worst {check['worst_violation_bps']:.1f} bps)"
            + (
                f" | option value bracket [{joint['ci95_bps'][0]:+.1f}, {joint['ci95_bps'][1]:+.1f}] bps, "
                f"L_R - L_P = {joint['lower_minus_lower_bps']:+.1f} bps"
                if joint
                else ""
            ),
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


def _plain_inclusion_md_lines(metrics: Mapping[str, Any]) -> list[str]:
    report = plain_seed_inclusion(metrics)
    if not report["rows"]:
        return []
    lines = [
        f"### Plain PINN seeds vs dual bounds — {report['n_inside']}/{report['n_total']} INSIDE CI95",
        "",
        "Each dimension shares one dual bracket across seeds. Outside distances are negative below and positive above.",
        "",
        "| Dim | Seed | Price | Own OOS | PINN - own OOS (bps) | CI95 | Inclusion | Outside (bps) |",
        "|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['dim'].upper()} | {row['seed']} | {row['price']:.7f} | {_fmt_md(row['own_oos'], '.7f')} | "
            f"{_fmt_md(row['pinn_minus_own_oos_bps'], '+.2f')} | [{row['lb_95']:.7f}, {row['ub_95']:.7f}] | "
            f"{'INSIDE CI95' if row['inside_ci95'] else 'OUTSIDE CI95'} | {row['outside_bps']:+.2f} |"
        )
    return [*lines, ""]


def _pinn_multi_seed_md_lines(fltorch_metrics: Mapping[str, Any]) -> list[str]:
    """Spread over training seeds for each QVI-PINN stage that has at least two of them."""
    rows: list[str] = []
    primaries: list[str] = []
    for dim_lbl, key in (("2D BS", "pinn2d"), ("4D Heston+HW", "pinn4d"), ("5D Mortality", "pinn5d")):
        blk = fltorch_metrics.get(key) or {}
        summary = blk.get("multi_seed_summary") or {}
        if int(summary.get("n_seeds", 0)) < 2:
            continue
        primaries.append(f"{dim_lbl} {blk.get('primary_seed', 'N/A')}")
        for label, metric, spec in (
            ("Inception price", "pinn_price", ".5f"),
            ("OOS LB price", "oos_price", ".5f"),
            ("Mean PDE RMSE", "mean_pde_rmse", ".2e"),
            ("Abs. error vs Fine-grid 2D FD (bps)", "pinn_vs_fd_bps", ".2f"),
            ("Median surface error vs Fine-grid 2D FD (bps)", "surface_err_median_bps", ".2f"),
        ):
            stat = summary.get(metric)
            if isinstance(stat, Mapping):
                rows.append(
                    f"| {dim_lbl} | {label} | {_fmt_seed_stat(stat, spec)} | {_fmt_md(stat.get('min'), spec)} | "
                    f"{_fmt_md(stat.get('max'), spec)} | {stat.get('n', 'N/A')} |"
                )
    if not rows:
        return []
    return [
        "### Multi-Seed Stability",
        "",
        "| Dimension | Metric | Mean ± std | Min | Max | n |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
        "`std` is the sample standard deviation over seeds, each with its own training and OOS draws. "
        f"The `fltorch` rows of the first table show the primary seed ({', '.join(primaries)}).",
        "",
    ]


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

    by_seed = ratchet_dual_by_seed(r4d)
    if len(by_seed) >= 2:
        lines.extend([
            "### 4D ratchet dual inclusion by seed", "",
            "| Seed | 95% Interval | 95% Gap (bps) | PINN | Status |", "|---:|---:|---:|---:|---|",
            *(
                f"| {s} | [{_fmt_md(i['lb_95'], '.5f')}, {_fmt_md(i['ub_95'], '.5f')}] | "
                f"{_fmt_md(i['gap_bps'], '.1f')} | {_fmt_md(i['point'], '.5f')} | "
                f"{dual_inclusion_status(i) or 'N/A'} |"
                for s, i in by_seed.items()
            ),
            "",
        ])
    checked = {
        s: e for s, e in sorted((r4d.get("per_seed") or {}).items(), key=lambda kv: int(kv[0]))
        if isinstance(e.get("ratchet_dominance"), Mapping)
    }
    if checked:
        lines.extend([
            "### Ratchet-minus-plain consistency", "",
            "The ratchet contract dominates the plain one, so every negative price difference is a model error. "
            "`L_R - L_P` is a difference of two lower bounds. Only `[L_R - U_P, U_R - L_P]` brackets the option "
            "value (sampling coverage at least 90% by Bonferroni).", "",
            "| Seed | Grid points below zero | Worst (bps) | L_R - L_P (bps) | [L_R - U_P, U_R - L_P] at 95% limits (bps) |",
            "|---:|---:|---:|---:|---:|",
        ])
        for s, e in checked.items():
            check, joint = e["ratchet_dominance"], e.get("ratchet_option_value_joint") or {}
            lo, hi = joint.get("ci95_bps") or (None, None)
            lines.append(
                f"| {s} | {check['n_violations']} / {check['n_grid']} | {_fmt_md(check['worst_violation_bps'], '.1f')} | "
                f"{_fmt_md(joint.get('lower_minus_lower_bps'), '+.1f')} | "
                f"[{_fmt_md(lo, '+.1f')}, {_fmt_md(hi, '+.1f')}] |"
            )
        lines.append("")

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


def _pino_own_oos_md_lines(v4: Mapping[str, Any]) -> list[str]:
    """Every PINO version against the v4 own-policy OOS value, ranked by RMSE."""
    common = v4.get("common_reference")
    if not isinstance(common, Mapping) or not common.get("versions"):
        return []
    own, versions = v4["v4_vs_own_oos"], common["versions"]
    lines = [
        "### PINO vs v4 own-policy OOS value",
        "",
        f"Reference: {common['reference']}. {common.get('caveat', '')} The v4 row separates value-function error "
        "from policy suboptimality: a price below the value of its own policy is a pricing error.",
        "",
        "| Rank | Model | n | Mean (bps) | MAE (bps) | RMSE (bps) | n_below_own_2se | n_below_own_bonferroni | "
        "n_above_own_2se | worst_policy_idx | Worst (bps) | Worst z |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, version in enumerate(common["ranking_by_rmse"], 1):
        s = versions[version]
        name = "v4 vs v4_own_OOS" if version == "v4" else version
        lines.append(
            f"| {rank} | {name} | {s['n']} | {_fmt_md(s['mean_bps'], '+.1f')} | {_fmt_md(s['mae_bps'], '.1f')} | "
            f"{_fmt_md(s['rmse_bps'], '.1f')} | {s['n_below_own_2se']} | {s['n_below_own_bonferroni']} | "
            f"{s['n_above_own_2se']} | {s['worst_policy_idx']} | {_fmt_md(s['worst_diff_bps'], '+.1f')} | "
            f"{_fmt_md(s['worst_z_score'], '+.1f')} |"
        )
    failing = own["failing_2se_indices"]
    lines.extend([
        "",
        f"v4 contracts priced more than 2 SE below their own policy: {', '.join(map(str, failing)) or 'none'}. "
        f"Bonferroni (|z| > {own['bonferroni_z']:.2f}): "
        f"{', '.join(map(str, own['failing_bonferroni_indices'])) or 'none'}.",
        "",
    ])
    pairs = [
        f"{key.replace('_vs_', ' vs ')} {p['paired_abs_diff_mean_bps']:+.1f} ± {_fmt_md(p['paired_abs_diff_se_bps'], '.1f')} "
        f"(closer on {p['n_wins']}/{p['n_pairs']})"
        for key, p in (common.get("paired") or {}).items() if p["n_pairs"]
    ]
    if pairs:
        lines.extend([f"Paired change in absolute error, mean ± SE in bps: {'; '.join(pairs)}.", ""])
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
            f"{polish.get('accepted_periods', 'N/A')} of {polish.get('total_periods', 'N/A')} periods on the "
            "validation pool that selects the iterate. Its mean PDE RMSE was measured before the polish.",
            "",
        ])
        if polish.get("mean_test_loss_ratio") is not None:
            lines.extend([
                f"On an untouched test pool ({_fmt_md(polish.get('n_test_paths'), ',.0f')} independent paths, "
                "evaluated once before and once after), the mean loss ratio after/before was "
                f"{polish['mean_test_loss_ratio']:.3f}, and {polish.get('test_improved_periods', 'N/A')} of "
                f"{polish.get('total_periods', 'N/A')} periods improved.",
                "",
            ])
    if v4.get("eval_elapsed_sec") is not None:
        lines.extend([
            f"The unseen-contract evaluation took {_fmt_md(v4['eval_elapsed_sec'], '.1f', ' s')}, which is not part "
            "of the train time."
            + (
                " It was rerun on the saved checkpoints (`--pino-eval-only`). Training results and SCR come from "
                "the earlier full run."
                if v4.get("eval_only")
                else ""
            ),
            "",
        ])
    lines.extend(_pino_own_oos_md_lines(v4))
    cert = v4.get("dual_certificates")
    rows = cert.get("rows") if isinstance(cert, Mapping) else None
    if rows:
        cohort = pino_certificate_provenance(v4)
        lines.extend([
            f"### PINO v4 dual certificates ({'current evaluation' if cohort['is_current'] else 'historical'})",
            "",
            cohort["text"],
            "",
            f"| {'Eval index' if cohort['is_current'] else 'Policy (earlier run)'} | PINO v4 | Policy OOS LB +/- SE | Dual UB +/- SE | 95% Interval | "
            "95% Certified Gap (bps) | PINO Inside |",
            "|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for i, row in enumerate(rows):
            lines.append(
                f"| {row['eval_index'] if row.get('eval_index') is not None else row.get('policy_idx', i)} | "
                f"{_fmt_md(row.get('pino_point'), '.5f')} | "
                f"{_fmt_md(row.get('lb_mean'), '.5f')} +/- {_fmt_md(row.get('lb_se'), '.5f')} | "
                f"{_fmt_md(row.get('ub_mean'), '.5f')} +/- {_fmt_md(row.get('ub_se'), '.5f')} | "
                f"[{_fmt_md(row.get('lb_95'), '.5f')}, {_fmt_md(row.get('ub_95'), '.5f')}] | "
                f"{_fmt_md(row.get('ci95_gap_bps'), '.1f')} | {'Yes' if row.get('point_in_interval') else 'No'} |"
            )
        lines.extend([
            "",
            f"Mean UB - LB: {_fmt_md(cert.get('mean_gap_bps'), '+.1f', ' bps')}. "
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
    manifest = fltorch_metrics.get("run_manifest") or {}
    if manifest:
        head = manifest.get("git_head")
        lines.extend([
            f"- **Last run:** `{manifest.get('started_utc')}` | **Python:** `{manifest.get('python')}` | "
            f"**PyTorch:** `{manifest.get('torch')}` | **fltorch:** `{manifest.get('fltorch')}` | "
            f"**CUDA:** `{manifest.get('cuda')}` | **GPU:** `{manifest.get('gpu_name') or 'not used'}` | "
            f"**Git:** `{head[:12] if head else 'N/A'}{' (modified)' if manifest.get('git_dirty') else ''}`",
            "",
        ])
    nonfinite = fltorch_metrics.get("json_nonfinite_conversions") or {}
    if nonfinite.get("count"):
        lines.extend([f"> **Warning:** {nonfinite['count']} non-finite value(s) are stored as `null`.", ""])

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
            *_pinn_multi_seed_md_lines(fltorch_metrics),
            *_plain_inclusion_md_lines(fltorch_metrics),
        ])

    # 2. Primal-Dual Gaps
    dual = fltorch_metrics.get("dual_fl")
    if isinstance(dual, Mapping) and dual:
        lines.extend([
            "## 2. `fltorch` Certified Primal-Dual Gaps",
            "",
            "| Dimension | Method | OOS LB +/- lb_se | Dual UB +/- ub_se | fltorch Est. | [lb_95, ub_95] | "
            "mean_gap_bps | ci95_gap_bps | price_in_ci95 | LB source |",
            "|---|---|---:|---:|---:|---:|---:|---:|:---:|---|",
        ])
        for key in ("2d", "4d", "5d"):
            item = dual.get(key)
            if isinstance(item, Mapping):
                iv = primal_dual_interval(item)
                lb, ub = iv.get("lb_mean"), iv.get("ub_mean")
                status = dual_inclusion_status(iv) if iv else ""
                mean_gap = 1e4 * (ub - lb) if lb is not None and ub is not None else None
                lines.append(
                    f"| {item.get('label', key)} | {item.get('method_used', 'N/A')} | "
                    f"{_fmt_md(lb, '.5f')} +/- {_fmt_md(iv.get('lb_se'), '.5f')} | "
                    f"{_fmt_md(ub, '.5f')} +/- {_fmt_md(iv.get('ub_se'), '.5f')} | "
                    f"{_fmt_md(item.get('point_estimate'), '.5f')} | "
                    f"[{_fmt_md(iv.get('lb_95'), '.5f')}, {_fmt_md(iv.get('ub_95'), '.5f')}] | "
                    f"{_fmt_md(mean_gap, '+.1f')} | {_fmt_md(iv.get('gap_bps'), '.1f')} | "
                    f"{'N/A' if not status else 'Yes' if status == 'INSIDE CI95' else 'No (' + status + ')'} | "
                    f"{item.get('lb_source', 'not recorded')} |"
                )
        lines.extend([
            "",
            "`mean_gap_bps` is mean UB minus mean LB, `ci95_gap_bps` the width of `[lb_95, ub_95]`. Intervals "
            "cover sampling error only, not time, state-grid or action discretization.",
            "",
        ])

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
        counts: list[str] = []
        for label, summ, train_sec in (
            ("FiLM-PINO v2 (Adam)", v2_ref, v2_time),
            ("FiLM-PINO v3 (fltorch LM Polish)", v3_sum, v3_hist.get("total_elapsed_sec")),
            ("FLParametricPINO v4", v4.get("unseen_summary"), (v4.get("pino_history") or {}).get("total_elapsed_sec")),
        ):
            if not isinstance(summ, Mapping) or not summ:
                continue
            counts.append(f"{label} n={summ.get('n_unseen', 'N/A')}")
            lines.append(
                f"| {label} | {_fmt_md(summ.get('rmse_bps'), '.1f')} | {_fmt_md(summ.get('median_err_bps'), '.1f')} | "
                f"{_fmt_md(summ.get('mean_err_bps'), '.1f')} | {_fmt_md(summ.get('mean_signed_err_bps'), '+.1f')} | "
                f"{_fmt_md(summ.get('signed_std_bps'), '.1f')} | {_fmt_md(summ.get('max_err_bps'), '.1f')} | "
                f"{_fmt_md(summ.get('n_below_lsm_2se'), '.0f')} | {_fmt_md(summ.get('mean_pde_rmse'), '.2e')} | "
                f"{_fmt_md(train_sec, '.1f')} |"
            )
        lines.extend([
            "",
            f"Unseen LHS contracts: {', '.join(counts) or 'N/A'}.",
            "",
            f"> {format_pino_v3_verdict(pino_v3.get('paired_comparison'))}",
            "",
            *(
                [
                    f"> PINO {_paired_note('v4', 'v3', v4.get('paired_vs_v3'))}",
                    "",
                    f"> {format_pino_v4_verdict(v4.get('paired_vs_v2'))}",
                    "",
                ]
                if v4
                else []
            ),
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
def _net_options(raw: str) -> dict[str, Any]:
    options = json.loads(raw)
    if not isinstance(options, dict):
        raise argparse.ArgumentTypeError("--pinn-net-kwargs requires a JSON object")
    json.dumps(options, allow_nan=False)
    return options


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
        choices=[*ALL_STAGES, "hedge4d"],
        default=list(ALL_STAGES),
        help="Benchmark stages to execute in sequence (default: all except hedge4d).",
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
    parser.add_argument("--pinn-arch", help="Plain PINN architecture, e.g. rwf_mlp, mlp, modified_mlp or shape_convex")
    parser.add_argument("--pinn-no-arb-weights", type=float, nargs=3, metavar=("DELTA", "GAMMA", "VA"))
    parser.add_argument("--pinn-no-arb-margin", type=float)
    parser.add_argument("--pinn-net-kwargs", type=_net_options, help="JSON object passed to the PINN as net_kwargs")
    parser.add_argument("--ratchet-residual-dom", action="store_true",
                        help="Train the 4D ratchet as a residual over the same seed's plain mortality model")
    parser.add_argument("--pino-baseline", choices=("linear", "hw_gompertz"))
    parser.add_argument("--pinn-use-depleted-dp", action="store_true",
                        help="Use exact depleted continuation in plain 2D and 4D only")
    parser.add_argument("--pino-n-rad-passes", type=int, choices=(2, 3))
    parser.add_argument("--pino-polish-w-interior", type=float)
    parser.add_argument("--pino-polish-inception-share", type=float)
    parser.add_argument("--pino-polish-paths", type=int)
    parser.add_argument("--pino-polish-steps", type=int)
    parser.add_argument("--pino-on-policy-fraction", type=float)
    parser.add_argument(
        "--pinn-seeds",
        nargs="+",
        type=int,
        default=None,
        metavar="SEED",
        help=(
            "Training seeds for the plain PINNs (default: three consecutive seeds in standard, one in quick). "
            "Seeds already stored in fltorch_metrics.json with the same preset are kept."
        ),
    )
    parser.add_argument(
        "--pino-eval-only",
        action="store_true",
        help=(
            "In the pino_v4 stage, skip training and reprice the unseen contracts with the saved "
            "checkpoints. Other stages are unaffected."
        ),
    )
    parser.add_argument(
        "--pino-refresh-certs",
        action="store_true",
        help=(
            "In the pino_v4 stage, compute dual certificates for contracts of the current unseen evaluation, "
            "sized by the --pino-cert-* flags. Works with and without --pino-eval-only."
        ),
    )
    parser.add_argument(
        "--pino-cert-n", type=int, default=60, metavar="N",
        help="Contracts certified by --pino-refresh-certs, most underpriced first if fewer than evaluated (default: 60).",
    )
    parser.add_argument(
        "--pino-cert-outer", type=int, default=64, metavar="N",
        help="Outer dual paths per certificate for --pino-refresh-certs (default: 64).",
    )
    parser.add_argument(
        "--pino-cert-primal", type=int, default=100_000, metavar="N",
        help="Primal OOS paths per certificate for --pino-refresh-certs (default: 100000).",
    )
    parser.add_argument(
        "--allow-stale-lb",
        action="store_true",
        help=(
            "In the dual_fl stage, accept a stored lower bound of another checkpoint, or the Adam one, instead "
            "of simulating the current policy. The result is labeled stale."
        ),
    )
    for flag, kind, text in (
        ("--pinn-w-no-arb", float, "no-arbitrage loss weight w_no_arb"),
        ("--pinn-n-no-arb", int, "number of shape states n_no_arb"),
        ("--pinn-n-rad-passes", int, "number of collocation passes n_rad_passes"),
        ("--pinn-inception-frac", float, "protected inception share inception_fraction"),
        ("--pinn-reachable-frac", float, "protected reachable share"),
        ("--pinn-shape-tau-min", float, "minimum shape time fraction"),
        ("--pinn-hidden-dim", int, "hidden width"),
        ("--pinn-num-layers", int, "layer count"),
        ("--pinn-first-steps", int, "first period steps"),
        ("--pinn-warm-steps", int, "warm period steps"),
        ("--pinn-n-pde", int, "interior sample count"),
        ("--pinn-n-term", int, "terminal sample count"),
        ("--pinn-w-term", float, "terminal loss weight"),
    ):
        parser.add_argument(
            flag, type=kind, default=None,
            help=f"Override the preset {text} in the pinn2d, pinn4d and pinn5d stages.",
        )
    return parser


def _resolve_preset(args: argparse.Namespace) -> dict[str, Any]:
    """Preset of the selected mode with command-line overrides. The shared presets are not modified."""
    preset = copy.deepcopy(FLTORCH_PRESETS[args.mode])
    if args.ratchet_residual_dom:
        preset["ratchet4d"]["residual_dom"] = True
    if args.pino_baseline:
        if args.pino_eval_only:
            raise ValueError("--pino-baseline requires training. Remove --pino-eval-only.")
        preset["pino_v4"].update(baseline_mode=args.pino_baseline, baseline_kwargs=copy.deepcopy(
            FLTORCH_PRESETS["quick"]["pino_v4"]["baseline_kwargs"] if args.pino_baseline == "hw_gompertz" else {}
        ))
    overrides = {
        "arch": args.pinn_arch,
        "no_arb_weights": tuple(args.pinn_no_arb_weights) if args.pinn_no_arb_weights else None,
        "no_arb_margin": args.pinn_no_arb_margin,
        "net_kwargs": args.pinn_net_kwargs,
        "w_no_arb": args.pinn_w_no_arb,
        "n_no_arb": args.pinn_n_no_arb,
        "n_rad_passes": args.pinn_n_rad_passes,
        "inception_fraction": args.pinn_inception_frac,
        "reachable_fraction": args.pinn_reachable_frac,
        "shape_tau_min": args.pinn_shape_tau_min,
        "hidden_dim": args.pinn_hidden_dim,
        "num_layers": args.pinn_num_layers,
        "first_period_steps": args.pinn_first_steps,
        "warm_period_steps": args.pinn_warm_steps,
        "n_pde": args.pinn_n_pde,
        "n_term": args.pinn_n_term,
        "w_term": args.pinn_w_term,
    }
    for stage in ("pinn2d", "pinn4d", "pinn5d"):
        preset[stage].update({k: v for k, v in overrides.items() if v is not None})
    if args.pinn_use_depleted_dp:
        for stage in ("pinn2d", "pinn4d"):
            preset[stage]["use_depleted_dp"] = True
    pino = {
        "n_rad_passes": args.pino_n_rad_passes,
        "polish_w_interior": args.pino_polish_w_interior,
        "polish_inception_share": args.pino_polish_inception_share,
        "polish_paths": args.pino_polish_paths,
        "polish_steps": args.pino_polish_steps,
        "polish_on_policy_fraction": args.pino_on_policy_fraction,
    }
    requested = {k: v for k, v in pino.items() if v is not None}
    if requested and args.pino_eval_only:
        raise ValueError("PINO fit and polish overrides require training. Remove --pino-eval-only.")
    if args.pino_polish_steps is not None and (
        args.pino_polish_steps < 0 or (args.pino_polish_steps == 0 and
        any(k.startswith("polish_") and k != "polish_steps" for k in requested))
    ):
        raise ValueError("PINO polish options require positive --pino-polish-steps")
    preset["pino_v4"].update(requested)
    if args.pino_refresh_certs:
        if args.pino_cert_n < 1 or args.pino_cert_outer < 2 or args.pino_cert_primal < 2:
            raise ValueError("--pino-cert-n must be at least 1, --pino-cert-outer and --pino-cert-primal at least 2")
        preset["pino_v4"].update(
            cert_contracts=args.pino_cert_n, cert_n_outer=args.pino_cert_outer, cert_n_oos=args.pino_cert_primal
        )
    return preset


class _RunRecorder:
    """Keep ``run_manifest`` in the metrics current, and archive the manifests of earlier runs."""

    def __init__(self, metrics: dict[str, Any], argv: list[str], device: torch.device, ckpt_dir: Path) -> None:
        self.ckpt_dir = ckpt_dir
        self.before = self._hashes()
        if metrics.get("run_manifest"):
            metrics.setdefault("run_manifest_history", []).append(metrics["run_manifest"])
        self.manifest = build_run_manifest(argv, device)
        self.manifest["completed_stages"] = []
        self._update_checkpoints()
        metrics["run_manifest"] = self.manifest

    def _hashes(self) -> dict[str, str]:
        return {p.name: sha256_file(p) for p in sorted(self.ckpt_dir.glob("*.pt"))}

    def _update_checkpoints(self) -> None:
        self.manifest.pop("checkpoints_sha256", None)
        # "available" files existed before this run and are the ones that its stages could load.
        self.manifest["checkpoints"] = {
            name: {"sha256": digest, "status": "available" if self.before.get(name) == digest else "written"}
            for name, digest in self._hashes().items()
        }

    def finish_stage(self, stage: str, metrics: dict[str, Any]) -> None:
        self.manifest["completed_stages"].append(stage)
        self.manifest["last_update_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._update_checkpoints()
        metrics["run_manifest"] = self.manifest
        # Stage results can come from different runs, so each stage names the run that produced it.
        metrics.setdefault("stage_runs", {})[stage] = self.manifest["started_utc"]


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


def _resolve_pinn_seeds(args: argparse.Namespace) -> list[int]:
    if args.pinn_seeds is not None:
        return list(dict.fromkeys(args.pinn_seeds))
    return [args.seed + k for k in range(3 if args.mode == "standard" else 1)]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        out_dir = _resolve_out_dir(args)
        preset = _resolve_preset(args)
    except ValueError as exc:
        parser.error(str(exc))
    ratchet_seeds = _resolve_ratchet_seeds(args)
    pinn_seeds = _resolve_pinn_seeds(args)

    set_seed(args.seed)
    device = _resolve_device(args.device)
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
    recorder = _RunRecorder(
        fltorch_metrics, list(sys.argv[1:] if argv is None else argv), device, out_dir / "checkpoints"
    )

    print(
        f"=== PinnSurance fltorch LM Runner | mode={args.mode} | stages={args.stages} | device={device} | "
        f"out_dir={out_dir} ===",
        flush=True,
    )

    validation = {}
    if "plots" in args.stages or "dashboard" in args.stages:
        v3 = _load_json(out_dir / "v3_modules_metrics.json")
        if v3.get("sr26_2_multi_period"):
            validation["sr26_2_multi_period"] = v3["sr26_2_multi_period"]
    for stage in args.stages:
        if stage in ("pinn2d", "pinn4d", "pinn5d"):
            run_pinn = {"pinn2d": run_stage_pinn2d, "pinn4d": run_stage_pinn4d, "pinn5d": run_stage_pinn5d}[stage]
            fltorch_metrics[stage] = run_pinn(
                preset, device, pinn_seeds, out_dir, existing=fltorch_metrics.get(stage)
            )
            recorder.finish_stage(stage, fltorch_metrics)
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "hedge4d":
            run_stage_hedge4d(fltorch_metrics, device, out_dir)
            recorder.finish_stage(stage, fltorch_metrics)
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "dual_fl":
            fltorch_metrics["dual_fl"] = run_stage_dual_fl(
                preset, args.mode, device, args.seed, out_dir, fltorch_metrics, base_metrics,
                allow_stale_lb=args.allow_stale_lb,
            )
            recorder.finish_stage(stage, fltorch_metrics)
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "pino_v3":
            fltorch_metrics["pino_v3"] = run_stage_pino_v3(
                preset, device, args.seed, out_dir, base_metrics
            )
            recorder.finish_stage(stage, fltorch_metrics)
            _save_json(fltorch_metrics_path, fltorch_metrics)
            _cleanup_memory()
        elif stage == "pino_v4":
            pino_args = (preset, device, args.seed, out_dir, base_metrics, fltorch_metrics)
            fltorch_metrics["pino_v4"] = (
                run_stage_pino_v4_eval_only(*pino_args, refresh_certs=args.pino_refresh_certs)
                if args.pino_eval_only
                else run_stage_pino_v4(*pino_args)
            )
            recorder.finish_stage(stage, fltorch_metrics)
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
            recorder.finish_stage(stage, fltorch_metrics)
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
                    "fltorch_metrics": {**fltorch_metrics, **validation},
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
            recorder.finish_stage(stage, fltorch_metrics)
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
                fltorch_metrics={**fltorch_metrics, **validation},
            )
            elapsed_d = time.perf_counter() - t_d0
            print(f"[fltorch: Dashboard] Built {dash_path} in {elapsed_d:.2f}s", flush=True)
            recorder.finish_stage(stage, fltorch_metrics)
            _cleanup_memory()

    fltorch_metrics = _enrich_pino_v3_metrics(fltorch_metrics, base_metrics)
    _save_json(fltorch_metrics_path, fltorch_metrics)
    write_fltorch_summary_md(
        fltorch_metrics, base_metrics, out_dir / "tables" / "fltorch_summary.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Staged upgrade experiment runner CLI for PinnSurance.

Stages:
    dual       : Certified primal-dual upper & OOS lower bounds across 2D, 4D, 5D
    solvency2  : 500M-valuation streaming SCR, 1-yr forward BOF, and risk attribution
    hedging    : Efficiency frontier, misspecification stress, 5D/PINO & Ito attribution
    extensions : Ratchet/GLWB product ladder, rho_vr sensitivity, longevity & behavioral lapse
    plots      : Generate extended publication figures (Fig 5 - Fig 7)
    dashboard  : Build self-contained offline HTML5 executive dashboard
"""

from __future__ import annotations

import argparse
import gc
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
    set_seed,
)


UPGRADE_PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "dual": {"n_outer": 8, "n_inner": 8, "n_w": 21, "n_a": 11, "substeps_per_year": 12, "fd_nw": 61, "fd_na": 21, "fd_ntau": 15},
        "solvency2": {
            "streaming_policies": 100,
            "streaming_scenarios": 100,
            "chunk_size": 50,
            "fwd_policies": 100,
            "fwd_scenarios": 40,
            "attr_policies": 100,
            "attr_scenarios": 40,
        },
        "hedging": {
            "frontier_paths": 40,
            "stress_paths": 40,
            "d5_paths": 40,
            "pino_policies": 4,
            "pino_paths": 40,
            "decompose_paths": 40,
            "decompose_tc_bps": 5.0,
        },
        "extensions": {
            "fd_nw": 41,
            "fd_na": 21,
            "fd_ntau": 12,
            "mc_reg": 2_000,
            "mc_oos": 3_000,
            "beh_paths": 2_000,
        },
    },
    "standard": {
        "dual": {"n_outer": 64, "n_inner": 64, "n_w": 51, "n_a": 21, "substeps_per_year": 24, "fd_nw": 121, "fd_na": 41, "fd_ntau": 30},
        "solvency2": {
            "streaming_policies": 10_000,
            "streaming_scenarios": 50_000,
            "chunk_size": 5_000,
            "fwd_policies": 10_000,
            "fwd_scenarios": 1_000,
            "attr_policies": 10_000,
            "attr_scenarios": 1_000,
        },
        "hedging": {
            "frontier_paths": 800,
            "stress_paths": 800,
            "d5_paths": 800,
            "pino_policies": 20,
            "pino_paths": 400,
            "decompose_paths": 800,
            "decompose_tc_bps": 5.0,
        },
        "extensions": {
            "fd_nw": 121,
            "fd_na": 51,
            "fd_ntau": 30,
            "mc_reg": 25_000,
            "mc_oos": 40_000,
            "beh_paths": 30_000,
        },
    },
}


# ---------------------------------------------------------------------------
# Persistence, Memory & Signature Helpers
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


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _save_npz(path: Path, data: Mapping[str, Any]) -> None:
    if not data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in data.items()}
    np.savez_compressed(path, **arrays)


def _cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _strip_large_arrays(
    obj: Any,
    plot_data: dict[str, Any],
    prefix: str,
    keep_small_2d: bool = True,
    max_inline_len: int = 128,
) -> Any:
    """Recursively strip large arrays/lists into ``plot_data`` so JSON stays compact."""
    if isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        if keep_small_2d and obj.ndim == 2 and obj.size <= max_inline_len:
            return obj.tolist()
        if obj.size > max_inline_len or obj.ndim >= 1 and obj.size > 64:
            plot_data[prefix] = obj
            return {"_npz_key": prefix, "shape": list(obj.shape)}
        return obj.tolist()
    if isinstance(obj, list):
        if len(obj) > max_inline_len and all(isinstance(x, (int, float, np.number)) for x in obj):
            arr = np.asarray(obj, dtype=np.float64)
            plot_data[prefix] = arr
            return {"_npz_key": prefix, "shape": list(arr.shape)}
        return [_strip_large_arrays(v, plot_data, f"{prefix}_{i}", keep_small_2d, max_inline_len) for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            # Explicit large-array keys always go to npz
            if key_str in ("scenario_losses", "losses", "bof_losses", "scenario_nav", "scenario_net_liability", "pnl"):
                if isinstance(v, (np.ndarray, torch.Tensor, list)):
                    arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float64)
                    plot_data[f"{prefix}_{key_str}"] = arr
                    continue
            out[key_str] = _strip_large_arrays(v, plot_data, f"{prefix}_{key_str}", keep_small_2d, max_inline_len)
        return out
    return obj


def _call_adapted(fn: Callable[..., Any], candidates: Mapping[str, Any]) -> Any:
    """Invoke ``fn`` matching parameter names cleanly against ``inspect.signature``."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        # Filter out alias duplicates when **kwargs is accepted
        clean = {k: v for k, v in candidates.items() if not k.startswith("_alias_")}
        return fn(**clean)

    kwargs: dict[str, Any] = {}
    for pname in params:
        if pname in candidates:
            kwargs[pname] = candidates[pname]
    return fn(**kwargs)


# ---------------------------------------------------------------------------
# Checkpoint Loaders (with --mode quick fallbacks)
# ---------------------------------------------------------------------------
def _load_or_fit_qvipinn(
    dim: int,
    ckpt_path: Path,
    mode: str,
    device: torch.device,
    seed: int,
) -> Any:
    from pinnsurance.models.qvi_pinn import BackwardQVIPINN

    if ckpt_path.exists():
        return BackwardQVIPINN.load(ckpt_path, device=device)
    if mode != "quick":
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Run scripts/run_all_experiments.py first or pass --mode quick."
        )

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

    model = BackwardQVIPINN(
        dim=dim,
        contract=contract,
        market_params=market,
        mortality_params=mort,
        bounds=bounds,
        hidden_dim=32,
        num_layers=2,
        device=device,
    )
    model.fit(
        first_period_steps=20,
        warm_period_steps=10,
        batch_size=128,
        lr=5e-3,
        log_every=20,
        seed=seed,
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(ckpt_path)
    return model


def _load_or_fit_pino(
    ckpt_path: Path,
    mode: str,
    device: torch.device,
    seed: int,
) -> Any:
    from pinnsurance.models.pino import GMWBPINO

    if ckpt_path.exists():
        return GMWBPINO.load(ckpt_path, device=device)
    if mode != "quick":
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Run scripts/run_all_experiments.py first or pass --mode quick."
        )

    pino = GMWBPINO(
        contract=GMWBContract(),
        hhw_params=HestonHWParams(),
        bounds=DomainBounds(),
        param_ranges=PINOParamRanges(),
        hidden_dim=32,
        num_layers=2,
        branch_hidden=32,
        device=device,
    )
    pino.fit(
        first_period_steps=20,
        warm_period_steps=10,
        batch_size=128,
        lr=3e-3,
        log_every=20,
        seed=seed,
        use_cuda_graph=False,
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    pino.save(ckpt_path)
    return pino


# ---------------------------------------------------------------------------
# Stage 1: Primal-Dual Bounds
# ---------------------------------------------------------------------------
def run_stage_dual(
    preset: Mapping[str, Any],
    mode: str,
    device: torch.device,
    seed: int,
    out_dir: Path,
    base_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    from pinnsurance.solvers.dual_bounds import compute_dual_upper_bound, summarize_primal_dual_gap
    from pinnsurance.solvers.fd_2d import FD2DSolver
    from pinnsurance.solvers.lsm import evaluate_policy_oos

    t0 = time.perf_counter()
    cfg = preset["dual"]
    contract = GMWBContract()
    bs = BlackScholesParams()
    hhw = HestonHWParams()
    mort = MortalityParams()
    bounds = DomainBounds()
    ckpt_dir = out_dir / "checkpoints"

    pinn_2d = _load_or_fit_qvipinn(2, ckpt_dir / "pinn_2d.pt", mode, device, seed)
    pinn_4d = _load_or_fit_qvipinn(4, ckpt_dir / "pinn_4d.pt", mode, device, seed)
    pinn_5d = _load_or_fit_qvipinn(5, ckpt_dir / "pinn_5d.pt", mode, device, seed)

    fd_solver = FD2DSolver(
        contract=contract,
        bs_params=bs,
        bounds=bounds,
        n_w=cfg["fd_nw"],
        n_a=cfg["fd_na"],
        n_tau=cfg["fd_ntau"],
    ).solve()
    fd_price = float(fd_solver.price_at_inception())

    def _simulate_oos(model: Any, dim: int, m_params: Any, mort_p: Any, oos_seed: int) -> dict[str, float]:
        res = evaluate_policy_oos(
            model.policy_fn,
            dim=dim,
            contract=contract,
            params=m_params,
            mortality_params=mort_p,
            n_paths=1_000 if mode == "quick" else 20_000,
            substeps_per_year=cfg["substeps_per_year"],
            seed=oos_seed,
            device=device,
        )
        return {"price": float(res["price"]), "std_err": float(res["std_err"])}

    def _get_oos(stage_key: str, model: Any, dim: int, m_params: Any, mort_p: Any) -> dict[str, Any]:
        oos_blk = (base_metrics.get(stage_key) or {}).get("oos", {}).get("pinn")
        if isinstance(oos_blk, Mapping) and "price" in oos_blk:
            return {
                "price": float(oos_blk["price"]), "std_err": float(oos_blk.get("std_err", 0.0)), "policy": "own PINN",
            }
        return {**_simulate_oos(model, dim, m_params, mort_p, seed + dim * 10), "policy": "own PINN"}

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
        # The published comparators use nested simulation. The solver's "auto" mode would switch models
        # with analytic Greeks to the Ito method and silently change what these rows measure.
        ub_raw = compute_dual_upper_bound(
            value_model=solver_obj,
            dim=dim,
            contract=contract,
            params=market_p,
            mortality_params=mort_p,
            bounds=bounds,
            n_outer=cfg["n_outer"],
            n_inner=cfg["n_inner"],
            n_w=cfg["n_w"],
            n_a=cfg["n_a"],
            substeps_per_year=cfg["substeps_per_year"],
            seed=seed + seed_offset,
            device=device,
            method="nested_mc",
        )
        ub_mean = float(ub_raw["upper_bound"])
        ub_se = float(ub_raw["std_err"])
        lb_mean = float(oos_info["price"])
        lb_se = float(oos_info["std_err"])
        lb_95 = lb_mean - 1.96 * lb_se
        ub_95 = ub_mean + 1.96 * ub_se
        summary = summarize_primal_dual_gap(
            lower_bound=lb_mean,
            lower_se=lb_se,
            upper_bound=ub_mean,
            upper_se=ub_se,
            point_estimate=float(point_est),
        )
        out = dict(summary) if isinstance(summary, Mapping) else {}
        out.update(
            {
                "label": label,
                "method_used": ub_raw["method_used"],
                "n_inner": ub_raw["n_inner"],
                "lb_policy": oos_info["policy"],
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

    oos_2d = _get_oos("stage1", pinn_2d, 2, bs, None)
    # The FD row is bracketed by the FD oracle's own policy, not by that of the PINN.
    oos_2d_fd = {**_simulate_oos(fd_solver, 2, bs, None, seed + 22), "policy": "own FD oracle"}
    oos_4d = _get_oos("stage2a", pinn_4d, 4, hhw, None)
    oos_5d = _get_oos("stage2b", pinn_5d, 5, hhw, mort)

    res_2d = _run_one("2D BS", 2, pinn_2d, bs, None, oos_2d, float(pinn_2d.price_at_inception()), fd_oracle=fd_price, seed_offset=11)
    res_2d_fd = _run_one("2D FD Oracle", 2, fd_solver, bs, None, oos_2d_fd, fd_price, fd_oracle=fd_price, seed_offset=12)
    res_4d = _run_one("4D Heston+HW", 4, pinn_4d, hhw, None, oos_4d, float(pinn_4d.price_at_inception()), seed_offset=21)
    res_5d = _run_one("5D Mortality", 5, pinn_5d, hhw, mort, oos_5d, float(pinn_5d.price_at_inception()), seed_offset=31)

    elapsed = time.perf_counter() - t0
    print(
        f"[Upgrade: Dual] 2D gap={res_2d['gap_bps']:.1f} bps | 4D gap={res_4d['gap_bps']:.1f} bps | "
        f"5D gap={res_5d['gap_bps']:.1f} bps | elapsed={elapsed:.1f}s",
        flush=True,
    )
    return {
        "2d": res_2d,
        "2d_fd_oracle": res_2d_fd,
        "4d": res_4d,
        "5d": res_5d,
        "stage_elapsed_sec": float(elapsed),
    }


# ---------------------------------------------------------------------------
# Stage 2: Solvency II 500M-Valuation Streaming, 1-Yr BOF & Attribution
# ---------------------------------------------------------------------------
def run_stage_solvency2(
    preset: Mapping[str, Any],
    mode: str,
    device: torch.device,
    seed: int,
    out_dir: Path,
    plot_data: dict[str, Any],
) -> dict[str, Any]:
    from pinnsurance.benchmarks.solvency2 import (
        run_solvency2_1yr_forward,
        run_solvency2_risk_attribution,
        run_solvency2_streaming,
    )

    t0 = time.perf_counter()
    cfg = preset["solvency2"]
    contract = GMWBContract()
    hhw = HestonHWParams()
    bounds = DomainBounds()
    ranges = PINOParamRanges()

    pino = _load_or_fit_pino(out_dir / "checkpoints" / "pino_4d.pt", mode, device, seed)

    streaming_res = _call_adapted(
        run_solvency2_streaming,
        {
            "pino_model": pino,
            "contract": contract,
            "hhw_params": hhw,
            "n_policies": cfg["streaming_policies"],
            "n_scenarios": cfg["streaming_scenarios"],
            "scenario_chunk_size": cfg["chunk_size"],
            "chunk_size": cfg["chunk_size"],
            "batch_size": 100_000 if mode == "standard" else 10_000,
            "seed": seed,
            "device": device,
            "ranges": ranges,
            "bounds": bounds,
        },
    )

    fwd_res = _call_adapted(
        run_solvency2_1yr_forward,
        {
            "pino_model": pino,
            "contract": contract,
            "hhw_params": hhw,
            "n_policies": cfg["fwd_policies"],
            "n_scenarios": cfg["fwd_scenarios"],
            "batch_size": 100_000 if mode == "standard" else 10_000,
            "seed": seed + 100,
            "device": device,
            "ranges": ranges,
            "bounds": bounds,
        },
    )

    attr_res = _call_adapted(
        run_solvency2_risk_attribution,
        {
            "pino_model": pino,
            "contract": contract,
            "hhw_params": hhw,
            "n_policies": cfg["attr_policies"],
            "n_scenarios": cfg["attr_scenarios"],
            "batch_size": 100_000 if mode == "standard" else 10_000,
            "seed": seed + 200,
            "device": device,
            "ranges": ranges,
            "bounds": bounds,
        },
    )

    # Extract raw loss arrays into upgrades_plot_data.npz
    if isinstance(streaming_res, Mapping):
        for lk in ("scenario_losses", "losses"):
            if lk in streaming_res and streaming_res[lk] is not None:
                plot_data["s2_inst_losses"] = np.asarray(streaming_res[lk], dtype=np.float64)
                break
    if isinstance(fwd_res, Mapping):
        for lk in ("bof_losses", "scenario_losses", "losses"):
            if lk in fwd_res and fwd_res[lk] is not None:
                plot_data["s2_1yr_losses"] = np.asarray(fwd_res[lk], dtype=np.float64)
                break

    streaming_json = _strip_large_arrays(streaming_res, plot_data, "s2_stream")
    fwd_json = _strip_large_arrays(fwd_res, plot_data, "s2_fwd")
    attr_json = _strip_large_arrays(attr_res, plot_data, "s2_attr")

    cohort_tail = attr_json.get("cohort_heatmap") if isinstance(attr_json, Mapping) else None
    if cohort_tail is None:
        for src in (streaming_json, fwd_json, attr_json):
            if isinstance(src, Mapping) and src.get("cohort_tail_risk") is not None:
                cohort_tail = src["cohort_tail_risk"]
                break

    elapsed = time.perf_counter() - t0
    print(f"[Upgrade: Solvency2] Completed streaming/1yr-forward/attribution in {elapsed:.1f}s", flush=True)
    out = {
        "streaming": streaming_json,
        "forward_1yr": fwd_json,
        "attribution": attr_json,
        "stage_elapsed_sec": float(elapsed),
    }
    if cohort_tail is not None:
        out["cohort_tail_risk"] = cohort_tail
    return out


# ---------------------------------------------------------------------------
# Stage 3: Dynamic Hedging Stress Lab
# ---------------------------------------------------------------------------
def run_stage_hedging(
    preset: Mapping[str, Any],
    mode: str,
    device: torch.device,
    seed: int,
    out_dir: Path,
    plot_data: dict[str, Any],
) -> dict[str, Any]:
    from pinnsurance.hedging.stress_lab import (
        decompose_hedging_pnl,
        run_5d_hedging_backtest,
        run_hedging_efficiency_frontier,
        run_misspecification_stress,
        run_pino_portfolio_hedging,
    )

    t0 = time.perf_counter()
    cfg = preset["hedging"]
    contract = GMWBContract()
    hhw = HestonHWParams()
    mort = MortalityParams()
    bounds = DomainBounds()
    ranges = PINOParamRanges()
    ckpt_dir = out_dir / "checkpoints"

    pinn_4d = _load_or_fit_qvipinn(4, ckpt_dir / "pinn_4d.pt", mode, device, seed)
    pinn_5d = _load_or_fit_qvipinn(5, ckpt_dir / "pinn_5d.pt", mode, device, seed)
    pino_4d = _load_or_fit_pino(ckpt_dir / "pino_4d.pt", mode, device, seed)

    frontier = _call_adapted(
        run_hedging_efficiency_frontier,
        {
            "pinn_model": pinn_4d,
            "model": pinn_4d,
            "contract": contract,
            "hhw_params": hhw,
            "params": hhw,
            "policy_fn": pinn_4d.policy_fn,
            "n_paths": cfg["frontier_paths"],
            "seed": seed + 10,
            "device": device,
        },
    )
    stress = _call_adapted(
        run_misspecification_stress,
        {
            "pinn_model": pinn_4d,
            "model": pinn_4d,
            "contract": contract,
            "base_hhw": hhw,
            "hhw_params": hhw,
            "params": hhw,
            "policy_fn": pinn_4d.policy_fn,
            "n_paths": cfg["stress_paths"],
            "seed": seed + 20,
            "device": device,
        },
    )
    hedge_5d = _call_adapted(
        run_5d_hedging_backtest,
        {
            "pinn_5d_model": pinn_5d,
            "pinn_model": pinn_5d,
            "model": pinn_5d,
            "contract": contract,
            "hhw_params": hhw,
            "mortality_params": mort,
            "policy_fn": pinn_5d.policy_fn,
            "n_paths": cfg["d5_paths"],
            "seed": seed + 30,
            "device": device,
        },
    )
    pino_port = _call_adapted(
        run_pino_portfolio_hedging,
        {
            "pino_model": pino_4d,
            "contract": contract,
            "hhw_params": hhw,
            "ranges": ranges,
            "param_ranges": ranges,
            "bounds": bounds,
            "n_policies": cfg["pino_policies"],
            "n_paths": cfg["pino_paths"],
            "seed": seed + 40,
            "device": device,
        },
    )
    ito_decomp = _call_adapted(
        decompose_hedging_pnl,
        {
            "pinn_model": pinn_4d,
            "model": pinn_4d,
            "contract": contract,
            "hhw_params": hhw,
            "params": hhw,
            "policy_fn": pinn_4d.policy_fn,
            "n_paths": cfg["decompose_paths"],
            "tc_bps": cfg["decompose_tc_bps"],
            "seed": seed + 50,
            "device": device,
        },
    )

    elapsed = time.perf_counter() - t0
    print(f"[Upgrade: Hedging] Completed frontier, misspecification, 5D, PINO portfolio & Ito decomposition in {elapsed:.1f}s", flush=True)
    return {
        "frontier": _strip_large_arrays(frontier, plot_data, "hedge_frontier"),
        "misspecification": _strip_large_arrays(stress, plot_data, "hedge_stress"),
        "hedging_5d": _strip_large_arrays(hedge_5d, plot_data, "hedge_5d"),
        "pino_portfolio": _strip_large_arrays(pino_port, plot_data, "hedge_pino_port"),
        "pnl_attribution": _strip_large_arrays(ito_decomp, plot_data, "hedge_ito"),
        "stage_elapsed_sec": float(elapsed),
    }


# ---------------------------------------------------------------------------
# Stage 4: Actuarial & Behavioral Extensions
# ---------------------------------------------------------------------------
def run_stage_extensions(
    preset: Mapping[str, Any],
    mode: str,
    device: torch.device,
    seed: int,
    out_dir: Path,
    plot_data: dict[str, Any],
) -> dict[str, Any]:
    from pinnsurance.analysis.sensitivity import (
        run_behavioral_lapse_spectrum,
        run_mortality_longevity_bridge,
        run_rho_vr_sensitivity,
    )
    from pinnsurance.solvers.fd_2d_ratchet import compare_gmwb_ratchet_glwb

    t0 = time.perf_counter()
    cfg = preset["extensions"]
    contract = GMWBContract()
    bs = BlackScholesParams()
    hhw = HestonHWParams()
    mort = MortalityParams()
    bounds = DomainBounds()

    pinn_4d = _load_or_fit_qvipinn(4, out_dir / "checkpoints" / "pinn_4d.pt", mode, device, seed)

    ladder = _call_adapted(
        compare_gmwb_ratchet_glwb,
        {
            "contract": contract,
            "bs_params": bs,
            "bounds": bounds,
            "n_w": cfg["fd_nw"],
            "n_a": cfg["fd_na"],
            "n_tau": cfg["fd_ntau"],
        },
    )
    rho_vr = _call_adapted(
        run_rho_vr_sensitivity,
        {
            "contract": contract,
            "base_hhw": hhw,
            "hhw_params": hhw,
            "bounds": bounds,
            "n_reg": cfg["mc_reg"],
            "n_oos": cfg["mc_oos"],
            "seed": seed + 10,
            "device": device,
        },
    )
    mort_bridge = _call_adapted(
        run_mortality_longevity_bridge,
        {
            "contract": contract,
            "base_hhw": hhw,
            "hhw_params": hhw,
            "mortality_params": mort,
            "bounds": bounds,
            "n_reg": cfg["mc_reg"],
            "n_oos": cfg["mc_oos"],
            "seed": seed + 20,
            "device": device,
        },
    )
    beh_spectrum = _call_adapted(
        run_behavioral_lapse_spectrum,
        {
            "pinn_model": pinn_4d,
            "model": pinn_4d,
            "dim": 4,
            "contract": contract,
            "params": hhw,
            "hhw_params": hhw,
            "bounds": bounds,
            "n_paths": cfg["beh_paths"],
            "seed": seed + 30,
            "device": device,
        },
    )

    elapsed = time.perf_counter() - t0
    print(f"[Upgrade: Extensions] Completed product ladder, rho_vr, longevity bridge & behavioral spectrum in {elapsed:.1f}s", flush=True)
    return {
        "product_ladder": _strip_large_arrays(ladder, plot_data, "ext_ladder"),
        "rho_vr_sensitivity": _strip_large_arrays(rho_vr, plot_data, "ext_rhovr"),
        "mortality_longevity_bridge": _strip_large_arrays(mort_bridge, plot_data, "ext_mort"),
        "behavioral_lapse": _strip_large_arrays(beh_spectrum, plot_data, "ext_beh"),
        "stage_elapsed_sec": float(elapsed),
    }


# ---------------------------------------------------------------------------
# Summary Markdown Writer
# ---------------------------------------------------------------------------
def write_upgrades_summary_md(
    upgrades_metrics: Mapping[str, Any],
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# PinnSurance Upgrade Experiments Summary",
        "",
    ]
    meta = upgrades_metrics.get("meta") or {}
    if meta:
        lines.append(
            f"- **Mode:** `{meta.get('mode', 'standard')}` | **Device:** `{meta.get('device', 'cpu')}` | **Seed:** `{meta.get('seed', 2026)}`"
        )
        lines.append("")

    dual = upgrades_metrics.get("dual")
    if isinstance(dual, Mapping) and dual:
        lines.extend([
            "## 1. Certified Primal-Dual Bounds",
            "",
            "| Dimension | OOS LB Mean | Dual UB Mean | PINN Est. | 95% Certified Gap (bps) |",
            "|---|---:|---:|---:|---:|",
        ])
        for key in ("2d", "2d_fd_oracle", "4d", "5d"):
            item = dual.get(key)
            if isinstance(item, Mapping):
                lines.append(
                    f"| {item.get('label', key)} | {item.get('lb_mean', 0.0):.5f} | "
                    f"{item.get('ub_mean', 0.0):.5f} | {item.get('point_estimate', 0.0):.5f} | "
                    f"{item.get('gap_bps', 0.0):.1f} |"
                )
        lines.append("")

    s2 = upgrades_metrics.get("solvency2")
    if isinstance(s2, Mapping) and s2:
        lines.extend(["## 2. Solvency II 500M-Valuation Stress & Attribution", ""])
        streaming = s2.get("streaming") or {}
        fwd = s2.get("forward_1yr") or {}
        if isinstance(streaming, Mapping) and streaming:
            lines.append(
                f"- **Streaming Stress:** total_valuations={streaming.get('total_valuations', 'N/A')}, "
                f"throughput={streaming.get('throughput_val_per_sec', 'N/A')} val/s"
            )
        if isinstance(fwd, Mapping) and fwd:
            scr = fwd.get("scr_metrics", fwd)
            if isinstance(scr, Mapping):
                lines.append(f"- **1-Yr Forward BOF 99.5% VaR SCR:** {scr.get('var_995', 'N/A')}")
        attr = s2.get("attribution") or {}
        if isinstance(attr, Mapping) and attr.get("diversification_benefit_pct") is not None:
            lines.append(f"- **Diversification Benefit:** {float(attr['diversification_benefit_pct']):.2f}%")
        lines.append("")

    hedging = upgrades_metrics.get("hedging")
    if isinstance(hedging, Mapping) and hedging:
        lines.extend(["## 3. Dynamic Hedging Stress Lab", ""])
        for subk, title in [
            ("frontier", "Hedging Efficiency Frontier"),
            ("misspecification", "Model-Misspecification Regimes"),
            ("hedging_5d", "5D Stochastic-Mortality Hedging"),
            ("pino_portfolio", "FiLM-PINO Portfolio Hedging"),
            ("pnl_attribution", "Ito P&L Attribution"),
        ]:
            if subk in hedging:
                lines.append(f"- **{title}:** completed")
        lines.append("")

    ext = upgrades_metrics.get("extensions")
    if isinstance(ext, Mapping) and ext:
        lines.extend(["## 4. Actuarial & Behavioral Extensions", ""])
        beh = ext.get("behavioral_lapse") or {}
        if isinstance(beh, Mapping):
            dlrc = beh.get("cost_of_rationality_bps", beh.get("dynamic_lapse_risk_charge_bps"))
            if dlrc is not None:
                lines.append(f"- **Dynamic Lapse Risk Charge:** {float(dlrc):+.1f} bps")
        ladder = ext.get("product_ladder") or {}
        if isinstance(ladder, Mapping) and ladder.get("ratchet_option_value_bps") is not None:
            lines.append(f"- **Annual Ratchet Option Value:** {float(ladder['ratchet_option_value_bps']):+.1f} bps")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run PinnSurance upgrade stages, extended figures, and interactive HTML5 dashboard."
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "standard"],
        default="standard",
        help="Experiment preset controlling grid/MC sizes (default: standard).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["dual", "solvency2", "hedging", "extensions", "plots", "dashboard"],
        default=["dual", "solvency2", "hedging", "extensions", "plots", "dashboard"],
        help="Upgrade stages to execute in sequence (default: all 6).",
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
        default="results",
        help="Output root directory (default: results).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = _resolve_device(args.device)
    preset = UPGRADE_PRESETS[args.mode]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_metrics_path = out_dir / "metrics.json"
    upgrades_metrics_path = out_dir / "upgrades_metrics.json"
    base_plot_path = out_dir / "plot_data.npz"
    upgrades_plot_path = out_dir / "upgrades_plot_data.npz"

    base_metrics = _load_json(base_metrics_path)
    upgrades_metrics = _load_json(upgrades_metrics_path)
    upgrades_plot_data: dict[str, Any] = _load_npz(upgrades_plot_path)

    upgrades_metrics["meta"] = {
        "mode": args.mode,
        "device": str(device),
        "seed": int(args.seed),
        "stages_last_run": list(args.stages),
    }

    print(
        f"=== PinnSurance Upgrade Runner | mode={args.mode} | stages={args.stages} | device={device} ===",
        flush=True,
    )

    for stage in args.stages:
        if stage == "dual":
            upgrades_metrics["dual"] = run_stage_dual(preset, args.mode, device, args.seed, out_dir, base_metrics)
            _save_json(upgrades_metrics_path, upgrades_metrics)
            _cleanup_memory()
        elif stage == "solvency2":
            upgrades_metrics["solvency2"] = run_stage_solvency2(
                preset, args.mode, device, args.seed, out_dir, upgrades_plot_data
            )
            _save_json(upgrades_metrics_path, upgrades_metrics)
            _save_npz(upgrades_plot_path, upgrades_plot_data)
            _cleanup_memory()
        elif stage == "hedging":
            upgrades_metrics["hedging"] = run_stage_hedging(
                preset, args.mode, device, args.seed, out_dir, upgrades_plot_data
            )
            _save_json(upgrades_metrics_path, upgrades_metrics)
            _save_npz(upgrades_plot_path, upgrades_plot_data)
            _cleanup_memory()
        elif stage == "extensions":
            upgrades_metrics["extensions"] = run_stage_extensions(
                preset, args.mode, device, args.seed, out_dir, upgrades_plot_data
            )
            _save_json(upgrades_metrics_path, upgrades_metrics)
            _save_npz(upgrades_plot_path, upgrades_plot_data)
            _cleanup_memory()
        elif stage == "plots":
            from pinnsurance.viz.plots_extended import generate_extended_figures

            t_p0 = time.perf_counter()
            base_plot_data = _load_npz(base_plot_path)
            view_dict = dict(upgrades_metrics)
            for k, v in upgrades_plot_data.items():
                view_dict[k] = v
            if "s2_inst_losses" not in view_dict and "fig4_s2_losses" in base_plot_data:
                view_dict["s2_inst_losses"] = base_plot_data["fig4_s2_losses"]
            figs = generate_extended_figures(view_dict, out_dir / "figures")
            elapsed_p = time.perf_counter() - t_p0
            print(
                f"[Upgrade: Plots] Generated {len(figs)} figure(s) in {elapsed_p:.2f}s: "
                + ", ".join(p.name for p in figs),
                flush=True,
            )
            _cleanup_memory()
        elif stage == "dashboard":
            from pinnsurance.viz.dashboard import build_interactive_dashboard

            t_d0 = time.perf_counter()
            dash_path = build_interactive_dashboard(
                base_metrics,
                upgrades_metrics,
                out_dir / "figures",
                out_dir / "dashboard" / "pinnsurance_dashboard.html",
                fltorch_metrics={
                    **_load_json(out_dir / "fltorch_metrics.json"),
                    "sr26_2_multi_period": _load_json(out_dir / "v3_modules_metrics.json").get("sr26_2_multi_period"),
                },
            )
            elapsed_d = time.perf_counter() - t_d0
            print(f"[Upgrade: Dashboard] Built {dash_path} in {elapsed_d:.2f}s", flush=True)
            _cleanup_memory()

    _save_json(upgrades_metrics_path, upgrades_metrics)
    _save_npz(upgrades_plot_path, upgrades_plot_data)
    write_upgrades_summary_md(upgrades_metrics, out_dir / "tables" / "upgrades_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

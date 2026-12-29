"""End-to-end staged experiment runner CLI for PinnSurance.

Stages:
    1     : 2D Black-Scholes exact FD verification, QVI-PINN, LSM, and 2D hedging
    2a    : 4D Heston + Hull-White QVI-PINN, LSM, CRN Greeks, and 4D DVR hedging
    2b    : 5D Heston + Hull-White + CIR stochastic mortality QVI-PINN & LSM
    3     : Parameter-conditioned FiLM-PINO, unseen LHS generalization, fair-fee,
            and 10,000 x 1,000 Solvency II balance-sheet stress benchmark
    plots : Generate publication figures from accumulated plot_data.npz
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

# Ensure src/ is importable when running directly from repository root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from pinnsurance.benchmarks.solvency2 import run_solvency2_benchmark
from pinnsurance.hedging.backtest import (
    run_2d_hedging_backtest,
    run_4d_hedging_backtest,
    strip_pnl_arrays,
)
from pinnsurance.models.qvi_pinn import BackwardQVIPINN
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.solvers.lsm import (
    ControlRandomizedLSM,
    evaluate_policy_oos,
    static_guaranteed_policy_fn,
)
from pinnsurance.solvers.nested_mc import NestedMCPricer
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
from pinnsurance.viz.plots import generate_all_figures


PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "fd": {"n_w": 81, "n_a": 26, "n_tau": 20},
        "pinn_2d": {
            "hidden_dim": 64,
            "num_layers": 2,
            "first_period_steps": 60,
            "warm_period_steps": 30,
            "batch_size": 512,
            "lr": 5e-3,
            "log_every": 30,
        },
        "pinn_4d": {
            "hidden_dim": 64,
            "num_layers": 2,
            "first_period_steps": 60,
            "warm_period_steps": 30,
            "batch_size": 512,
            "lr": 5e-3,
            "log_every": 30,
        },
        "pinn_5d": {
            "hidden_dim": 64,
            "num_layers": 2,
            "first_period_steps": 60,
            "warm_period_steps": 30,
            "batch_size": 512,
            "lr": 5e-3,
            "log_every": 30,
        },
        "lsm_2d": {"n_reg": 4_000, "n_oos": 6_000, "substeps_per_year": 12},
        "lsm_4d": {"n_reg": 4_000, "n_oos": 6_000, "substeps_per_year": 12},
        "lsm_5d": {"n_reg": 4_000, "n_oos": 6_000, "substeps_per_year": 12},
        "crn_greeks": {"n_w": 5, "n_paths": 1_000, "substeps_per_year": 12, "nmc_inner_paths": 200},
        "hedging": {"n_paths": 200, "substeps_per_year": 12},
        "pino": {
            "hidden_dim": 64,
            "num_layers": 2,
            "branch_hidden": 64,
            "first_period_steps": 60,
            "warm_period_steps": 30,
            "batch_size": 512,
            "lr": 3e-3,
            "log_every": 30,
            "use_cuda_graph": True,
        },
        "pino_unseen": {"n_unseen": 3, "lsm_n_reg": 4_000, "lsm_n_oos": 6_000},
        "solvency2": {
            "n_policies": 200,
            "n_scenarios": 50,
            "batch_size": 50_000,
            "nmc_n_policies": 2,
            "nmc_n_outer": 5,
            "nmc_inner_paths": 200,
            "greeks_target_valuations": 10_000,
        },
    },
    "standard": {
        "fd": {"n_w": 161, "n_a": 51, "n_tau": 40},
        "pinn_2d": {
            "hidden_dim": 128,
            "num_layers": 4,
            "first_period_steps": 2500,
            "warm_period_steps": 1200,
            "batch_size": 1536,
            "lr": 5e-3,
            "log_every": 500,
        },
        "pinn_4d": {
            "hidden_dim": 128,
            "num_layers": 4,
            "first_period_steps": 2000,
            "warm_period_steps": 1000,
            "batch_size": 1536,
            "lr": 5e-3,
            "log_every": 500,
        },
        "pinn_5d": {
            "hidden_dim": 128,
            "num_layers": 4,
            "first_period_steps": 1800,
            "warm_period_steps": 900,
            "batch_size": 1280,
            "lr": 5e-3,
            "log_every": 450,
        },
        "lsm_2d": {"n_reg": 40_000, "n_oos": 60_000, "substeps_per_year": 24},
        "lsm_4d": {"n_reg": 50_000, "n_oos": 60_000, "substeps_per_year": 24},
        "lsm_5d": {"n_reg": 45_000, "n_oos": 50_000, "substeps_per_year": 24},
        "crn_greeks": {"n_w": 9, "n_paths": 6_000, "substeps_per_year": 12, "nmc_inner_paths": 1_000},
        "hedging": {"n_paths": 1_500, "substeps_per_year": 24},
        "pino": {
            "hidden_dim": 160,
            "num_layers": 4,
            "branch_hidden": 128,
            "first_period_steps": 2200,
            "warm_period_steps": 1100,
            "batch_size": 1536,
            "lr": 3e-3,
            "log_every": 400,
            "use_cuda_graph": True,
        },
        "pino_unseen": {"n_unseen": 20, "lsm_n_reg": 25_000, "lsm_n_oos": 30_000},
        "solvency2": {
            "n_policies": 10_000,
            "n_scenarios": 1_000,
            "batch_size": 100_000,
            "nmc_n_policies": 10,
            "nmc_n_outer": 100,
            "nmc_inner_paths": 1_000,
            "greeks_target_valuations": 500_000,
        },
    },
    "paper": {
        "fd": {"n_w": 241, "n_a": 76, "n_tau": 60},
        "pinn_2d": {
            "hidden_dim": 256,
            "num_layers": 5,
            "first_period_steps": 5000,
            "warm_period_steps": 2500,
            "batch_size": 2048,
            "lr": 3e-3,
            "log_every": 500,
        },
        "pinn_4d": {
            "hidden_dim": 256,
            "num_layers": 5,
            "first_period_steps": 5000,
            "warm_period_steps": 2500,
            "batch_size": 2048,
            "lr": 3e-3,
            "log_every": 500,
        },
        "pinn_5d": {
            "hidden_dim": 256,
            "num_layers": 5,
            "first_period_steps": 5000,
            "warm_period_steps": 2500,
            "batch_size": 2048,
            "lr": 3e-3,
            "log_every": 500,
        },
        "lsm_2d": {"n_reg": 100_000, "n_oos": 250_000, "substeps_per_year": 24},
        "lsm_4d": {"n_reg": 100_000, "n_oos": 250_000, "substeps_per_year": 24},
        "lsm_5d": {"n_reg": 100_000, "n_oos": 250_000, "substeps_per_year": 24},
        "crn_greeks": {"n_w": 9, "n_paths": 15_000, "substeps_per_year": 24, "nmc_inner_paths": 2_000},
        "hedging": {"n_paths": 10_000, "substeps_per_year": 52},
        "pino": {
            "hidden_dim": 256,
            "num_layers": 5,
            "branch_hidden": 128,
            "first_period_steps": 5000,
            "warm_period_steps": 2500,
            "batch_size": 2048,
            "lr": 2e-3,
            "log_every": 500,
            "use_cuda_graph": True,
        },
        "pino_unseen": {"n_unseen": 100, "lsm_n_reg": 50_000, "lsm_n_oos": 100_000},
        "solvency2": {
            "n_policies": 10_000,
            "n_scenarios": 1_000,
            "batch_size": 100_000,
            "nmc_n_policies": 50,
            "nmc_n_outer": 100,
            "nmc_inner_paths": 2_000,
            "greeks_target_valuations": 1_000_000,
        },
    },
}


# ---------------------------------------------------------------------------
# Persistence & Utilities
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


def _load_metrics(path: Path) -> dict[str, Any]:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_metrics(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_sanitize(data), f, indent=2)


def _load_plot_data(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def _save_plot_data(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in data.items()}
    np.savez_compressed(path, **arrays)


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


def _compact_pinn_history(history: dict[str, Any]) -> dict[str, Any]:
    """Summarize BackwardQVIPINN/GMWBPINO history without bloating metrics.json."""
    periods = history.get("periods", {})
    pde_rmses = [float(p["pde_rmse"]) for p in periods.values() if "pde_rmse" in p]
    term_rmses = [float(p["term_rmse"]) for p in periods.values() if "term_rmse" in p]
    return {
        "total_elapsed_sec": float(history.get("total_elapsed_sec", 0.0)),
        "price_at_inception": float(history.get("price_at_inception", 0.0))
        if "price_at_inception" in history
        else None,
        "max_pde_rmse": max(pde_rmses) if pde_rmses else None,
        "max_term_rmse": max(term_rmses) if term_rmses else None,
        "mean_pde_rmse": float(np.mean(pde_rmses)) if pde_rmses else None,
        "mean_term_rmse": float(np.mean(term_rmses)) if term_rmses else None,
        "n_periods": len(periods),
    }


# ---------------------------------------------------------------------------
# Stage 1: 2D Black-Scholes
# ---------------------------------------------------------------------------
def run_stage_1(
    preset: dict[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
    plot_data: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    contract = GMWBContract()
    bs = BlackScholesParams()
    bounds = DomainBounds()

    # 1) Exact 2D FD reference
    fd_cfg = preset["fd"]
    t_fd0 = time.perf_counter()
    fd = FD2DSolver(
        contract=contract,
        bs_params=bs,
        bounds=bounds,
        n_w=fd_cfg["n_w"],
        n_a=fd_cfg["n_a"],
        n_tau=fd_cfg["n_tau"],
    ).solve()
    fd_elapsed = time.perf_counter() - t_fd0
    fd_price = float(fd.price_at_inception())
    fd_static_price = float(fd.static_guaranteed_price())

    # 2) 2D Backward QVI-PINN
    p_cfg = preset["pinn_2d"]
    pinn_2d = BackwardQVIPINN(
        dim=2,
        contract=contract,
        market_params=bs,
        bounds=bounds,
        hidden_dim=p_cfg["hidden_dim"],
        num_layers=p_cfg["num_layers"],
        device=device,
    )
    pinn_hist = pinn_2d.fit(
        first_period_steps=p_cfg["first_period_steps"],
        warm_period_steps=p_cfg["warm_period_steps"],
        batch_size=p_cfg["batch_size"],
        lr=p_cfg["lr"],
        log_every=p_cfg["log_every"],
        seed=seed,
    )
    pinn_2d.save(out_dir / "checkpoints" / "pinn_2d.pt")
    pinn_price = float(pinn_2d.price_at_inception())

    # Surface verification over (w, a) at t = 0.0
    w_sl = np.linspace(0.0, 3.0, 101, dtype=np.float64)
    a_sls = np.array([0.3, 0.6, 1.0], dtype=np.float64)
    fd_sls = np.vstack([fd.eval_value(0.0, w_sl, np.full_like(w_sl, av)) for av in a_sls])
    pinn_sls = np.vstack([pinn_2d.eval_value(0.0, w_sl, np.full_like(w_sl, av)) for av in a_sls])

    ew = np.linspace(0.0, 3.0, 51, dtype=np.float64)
    ea = np.linspace(0.0, 1.0, 31, dtype=np.float64)
    ww, aa = np.meshgrid(ew, ea, indexing="ij")
    v_fd_hm = fd.eval_value(0.0, ww, aa)
    v_pinn_hm = pinn_2d.eval_value(0.0, ww, aa)
    err_bps_hm = 1e4 * np.abs(v_pinn_hm - v_fd_hm)

    gw = np.linspace(0.05, 3.0, 101, dtype=np.float64)
    ga = np.ones_like(gw)
    _, fd_delta, fd_gamma = fd.eval_value_and_greeks(0.0, gw, ga, side="plus")
    pinn_greeks = pinn_2d.eval_value_and_greeks(0.0, gw, ga)

    # 3) 2D Control-Randomized LSM & OOS policy checks
    lsm_cfg = preset["lsm_2d"]
    lsm_2d = ControlRandomizedLSM(2, contract, bs, bounds=bounds, device=device).fit(
        n_reg=lsm_cfg["n_reg"],
        substeps_per_year=lsm_cfg["substeps_per_year"],
        seed=seed + 11,
    )
    lsm_reg_price = float(lsm_2d.price_at_inception_regression())

    n_oos = lsm_cfg["n_oos"]
    oos_sub = lsm_cfg["substeps_per_year"]
    oos_fd = evaluate_policy_oos(fd.policy_fn, 2, contract, bs, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 101, device=device)
    oos_pinn = evaluate_policy_oos(pinn_2d.policy_fn, 2, contract, bs, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 102, device=device)
    oos_lsm = evaluate_policy_oos(lsm_2d.policy_fn, 2, contract, bs, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 103, device=device)
    oos_static = evaluate_policy_oos(static_guaranteed_policy_fn(contract), 2, contract, bs, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 104, device=device)

    # 4) 2D Dynamic Hedging Backtest
    h_cfg = preset["hedging"]
    hedge_2d = run_2d_hedging_backtest(
        fd_solver=fd,
        pinn_model=pinn_2d,
        contract=contract,
        bs_params=bs,
        n_paths=h_cfg["n_paths"],
        substeps_per_year=h_cfg["substeps_per_year"],
        seed=seed + 201,
        device=device,
        initial_price=fd_price,
    )

    # Populate Fig 1 + Fig 3 (2D) plot arrays
    plot_data.update(
        {
            "fig1_w_slice": w_sl,
            "fig1_a_slices": a_sls,
            "fig1_fd_slices": fd_sls,
            "fig1_pinn_slices": pinn_sls,
            "fig1_err_w": ew,
            "fig1_err_a": ea,
            "fig1_err_bps": err_bps_hm,
            "fig1_greek_w": gw,
            "fig1_fd_delta": fd_delta,
            "fig1_pinn_delta": np.asarray(pinn_greeks["delta"], dtype=np.float64),
            "fig1_fd_gamma": fd_gamma,
            "fig1_pinn_gamma": np.asarray(pinn_greeks["gamma"], dtype=np.float64),
            "fig1_regime_w": fd.w_grid,
            "fig1_regime_a": fd.a_grid,
            "fig1_regime_map": fd.action_regime[1],
            "fig3_2d_pnl_unhedged": hedge_2d["strategies"]["unhedged"]["pnl"],
            "fig3_2d_pnl_separate_account": hedge_2d["strategies"]["separate_account"]["pnl"],
            "fig3_2d_pnl_fd_delta": hedge_2d["strategies"]["fd_delta"]["pnl"],
            "fig3_2d_pnl_pinn_delta": hedge_2d["strategies"]["pinn_delta"]["pnl"],
        }
    )

    elapsed = time.perf_counter() - t0
    res = {
        "a0_dollars": float(contract.a0),
        "fd_price": fd_price,
        "fd_static_price": fd_static_price,
        "fd_elapsed_sec": float(fd_elapsed),
        "pinn_price": pinn_price,
        "pinn_vs_fd_bps": price_error_bps(pinn_price, fd_price),
        "surface_err_median_bps": float(np.median(err_bps_hm)),
        "surface_err_mean_bps": float(np.mean(err_bps_hm)),
        "surface_err_max_bps": float(np.max(err_bps_hm)),
        "pinn_history": _compact_pinn_history(pinn_hist),
        "lsm_reg_price": lsm_reg_price,
        "lsm_vs_fd_bps": price_error_bps(lsm_reg_price, fd_price),
        "lsm_fit_sec": float(lsm_2d.fit_info_["elapsed_sec"]),
        "oos": {
            "fd": oos_fd,
            "pinn": oos_pinn,
            "lsm": oos_lsm,
            "static": oos_static,
        },
        "hedging": strip_pnl_arrays(hedge_2d),
        "stage_elapsed_sec": float(elapsed),
    }
    print(
        f"[Stage 1] 2D FD={fd_price:.5f}, PINN={pinn_price:.5f} ({res['pinn_vs_fd_bps']:.1f} bps), "
        f"SurfMed={res['surface_err_median_bps']:.1f} bps, OOS(PINN={oos_pinn['price']:.5f}, FD={oos_fd['price']:.5f}), "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Stage 2a: 4D Heston + Hull-White
# ---------------------------------------------------------------------------
def run_stage_2a(
    preset: dict[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
    plot_data: dict[str, Any],
    existing_metrics: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    contract = GMWBContract()
    bs = BlackScholesParams()
    hhw = HestonHWParams()
    bounds = DomainBounds()

    # 1) 4D -> 2D degenerate limit check against exact 2D FD
    if "stage1" in existing_metrics and "fd_price" in existing_metrics["stage1"]:
        fd_2d_ref = float(existing_metrics["stage1"]["fd_price"])
    else:
        fd_ref_solver = FD2DSolver(contract, bs, bounds, n_w=121, n_a=41, n_tau=30).solve()
        fd_2d_ref = float(fd_ref_solver.price_at_inception())

    hhw_degen = HestonHWParams(
        v0=bs.sigma ** 2,
        kappa_v=0.0,
        theta_v=bs.sigma ** 2,
        xi=0.0,
        r0=bs.r,
        kappa_r=0.0,
        theta_r=bs.r,
        sigma_r=0.0,
        rho_sv=0.0,
        rho_sr=0.0,
        rho_vr=0.0,
    )
    lsm_degen = ControlRandomizedLSM(4, contract, hhw_degen, bounds=bounds, device=device).fit(
        n_reg=min(20_000, preset["lsm_4d"]["n_reg"]),
        substeps_per_year=preset["lsm_4d"]["substeps_per_year"],
        seed=seed + 301,
    )
    oos_degen = evaluate_policy_oos(
        lsm_degen.policy_fn,
        dim=4,
        contract=contract,
        params=hhw_degen,
        n_paths=min(30_000, preset["lsm_4d"]["n_oos"]),
        substeps_per_year=preset["lsm_4d"]["substeps_per_year"],
        seed=seed + 302,
        device=device,
    )
    degen_check = {
        "fd_2d_ref": fd_2d_ref,
        "lsm_4d_degen_reg": float(lsm_degen.price_at_inception_regression()),
        "lsm_4d_degen_oos": float(oos_degen["price"]),
        "lsm_4d_degen_oos_se": float(oos_degen["std_err"]),
        "diff_bps": price_error_bps(float(oos_degen["price"]), fd_2d_ref),
    }

    # 2) Full 4D Control-Randomized LSM
    lsm_cfg = preset["lsm_4d"]
    lsm_4d = ControlRandomizedLSM(4, contract, hhw, bounds=bounds, device=device).fit(
        n_reg=lsm_cfg["n_reg"],
        substeps_per_year=lsm_cfg["substeps_per_year"],
        seed=seed + 310,
    )
    lsm_4d_reg = float(lsm_4d.price_at_inception_regression())

    # 3) 4D Backward QVI-PINN
    p_cfg = preset["pinn_4d"]
    pinn_4d = BackwardQVIPINN(
        dim=4,
        contract=contract,
        market_params=hhw,
        bounds=bounds,
        hidden_dim=p_cfg["hidden_dim"],
        num_layers=p_cfg["num_layers"],
        device=device,
    )
    pinn_hist = pinn_4d.fit(
        first_period_steps=p_cfg["first_period_steps"],
        warm_period_steps=p_cfg["warm_period_steps"],
        batch_size=p_cfg["batch_size"],
        lr=p_cfg["lr"],
        log_every=p_cfg["log_every"],
        seed=seed,
    )
    pinn_4d.save(out_dir / "checkpoints" / "pinn_4d.pt")
    pinn_4d_price = float(pinn_4d.price_at_inception())

    # 4) 4D OOS policy lower bounds
    n_oos = lsm_cfg["n_oos"]
    oos_sub = lsm_cfg["substeps_per_year"]
    oos_pinn = evaluate_policy_oos(pinn_4d.policy_fn, 4, contract, hhw, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 321, device=device)
    oos_lsm = evaluate_policy_oos(lsm_4d.policy_fn, 4, contract, hhw, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 322, device=device)
    oos_static = evaluate_policy_oos(static_guaranteed_policy_fn(contract), 4, contract, hhw, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 323, device=device)

    # 5) 4D price slices across w for low/mid/high variance v
    w4 = np.linspace(0.05, 3.0, 61, dtype=np.float64)
    v_lvls = np.array([0.015, 0.04, 0.12], dtype=np.float64)
    pinn_v = np.vstack([
        pinn_4d.eval_value(0.0, w4, np.ones_like(w4), v=np.full_like(w4, vv), r=np.full_like(w4, hhw.r0))
        for vv in v_lvls
    ])
    lsm_w = np.linspace(0.25, 2.75, 7, dtype=np.float64)
    lsm_v = np.vstack([
        lsm_4d.eval_value(0, lsm_w, np.ones_like(lsm_w), v=np.full_like(lsm_w, vv), r=np.full_like(lsm_w, hhw.r0))
        for vv in v_lvls
    ])
    crn_cfg = preset["crn_greeks"]
    nmc_w = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    nmc_v = np.vstack([
        NestedMCPricer.price_outer_scenarios(
            lsm_4d.policy_fn,
            dim=4,
            contract=contract,
            params=hhw,
            w_outer=nmc_w,
            a_outer=np.ones_like(nmc_w),
            v_outer=np.full_like(nmc_w, vv),
            r_outer=np.full_like(nmc_w, hhw.r0),
            inner_paths=crn_cfg["nmc_inner_paths"],
            substeps_per_year=crn_cfg["substeps_per_year"],
            seed=seed + 330 + i,
            device=device,
        )["prices"]
        for i, vv in enumerate(v_lvls)
    ])

    # 6) Smooth PINN autodiff Greeks vs CRN MC bump-and-revalue
    gw = np.linspace(0.25, 2.55, 81, dtype=np.float64)
    ga = np.ones_like(gw)
    pinn_g = pinn_4d.eval_value_and_greeks(
        0.0, gw, ga, v=np.full_like(gw, hhw.v0), r=np.full_like(gw, hhw.r0)
    )
    mc_w = np.linspace(0.30, 2.50, crn_cfg["n_w"], dtype=np.float64)
    mc_deltas, mc_vegas, mc_rhos = [], [], []
    for wi in mc_w:
        bg = NestedMCPricer.compute_bump_greeks(
            lsm_4d.policy_fn,
            dim=4,
            contract=contract,
            params=hhw,
            w0=float(wi),
            a0=1.0,
            v0=hhw.v0,
            r0=hhw.r0,
            n_paths=crn_cfg["n_paths"],
            substeps_per_year=crn_cfg["substeps_per_year"],
            seed=seed + 340,
            device=device,
        )
        mc_deltas.append(bg["delta"])
        mc_vegas.append(bg["vega_v"])
        mc_rhos.append(bg["rho"])

    # 7) 4D Dynamic Hedging Backtest
    h_cfg = preset["hedging"]
    hedge_4d = run_4d_hedging_backtest(
        pinn_model=pinn_4d,
        contract=contract,
        hhw_params=hhw,
        policy_fn=pinn_4d.policy_fn,
        n_paths=h_cfg["n_paths"],
        substeps_per_year=h_cfg["substeps_per_year"],
        seed=seed + 350,
        device=device,
        initial_price=pinn_4d_price,
    )

    plot_data.update(
        {
            "fig2_4d_w": w4,
            "fig2_4d_v_levels": v_lvls,
            "fig2_4d_pinn_v": pinn_v,
            "fig2_4d_lsm_w": lsm_w,
            "fig2_4d_lsm_v": lsm_v,
            "fig2_4d_nmc_w": nmc_w,
            "fig2_4d_nmc_v": nmc_v,
            "fig2_oos_4d_means": np.array([oos_pinn["price"], oos_lsm["price"], oos_static["price"]], dtype=np.float64),
            "fig2_oos_4d_se": np.array([oos_pinn["std_err"], oos_lsm["std_err"], oos_static["std_err"]], dtype=np.float64),
            "fig2_greek_w": gw,
            "fig2_pinn_delta": np.asarray(pinn_g["delta"], dtype=np.float64),
            "fig2_pinn_vega_v": np.asarray(pinn_g["vega_v"], dtype=np.float64),
            "fig2_pinn_rho": np.asarray(pinn_g["rho"], dtype=np.float64),
            "fig2_mc_w": mc_w,
            "fig2_mc_delta": np.array(mc_deltas, dtype=np.float64),
            "fig2_mc_vega_v": np.array(mc_vegas, dtype=np.float64),
            "fig2_mc_rho": np.array(mc_rhos, dtype=np.float64),
            "fig3_4d_pnl_unhedged": hedge_4d["strategies"]["unhedged"]["pnl"],
            "fig3_4d_pnl_separate_account": hedge_4d["strategies"]["separate_account"]["pnl"],
            "fig3_4d_pnl_pinn_delta": hedge_4d["strategies"]["pinn_delta"]["pnl"],
            "fig3_4d_pnl_pinn_dvr": hedge_4d["strategies"]["pinn_dvr"]["pnl"],
        }
    )

    elapsed = time.perf_counter() - t0
    res = {
        "a0_dollars": float(contract.a0),
        "degen_4d_to_2d": degen_check,
        "pinn_price": pinn_4d_price,
        "pinn_history": _compact_pinn_history(pinn_hist),
        "lsm_reg_price": lsm_4d_reg,
        "lsm_fit_sec": float(lsm_4d.fit_info_["elapsed_sec"]),
        "pinn_vs_lsm_oos_bps": price_error_bps(pinn_4d_price, float(oos_lsm["price"])),
        "oos": {
            "pinn": oos_pinn,
            "lsm": oos_lsm,
            "static": oos_static,
        },
        "crn_greeks": {
            "w": mc_w.tolist(),
            "mc_delta": mc_deltas,
            "mc_vega_v": mc_vegas,
            "mc_rho": mc_rhos,
        },
        "hedging": strip_pnl_arrays(hedge_4d),
        "stage_elapsed_sec": float(elapsed),
    }
    print(
        f"[Stage 2a] 4D PINN={pinn_4d_price:.5f}, OOS(PINN={oos_pinn['price']:.5f}, LSM={oos_lsm['price']:.5f}, "
        f"Static={oos_static['price']:.5f}), DegenDiff={degen_check['diff_bps']:.1f} bps, elapsed={elapsed:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Stage 2b: 5D Heston + Hull-White + CIR Stochastic Mortality
# ---------------------------------------------------------------------------
def run_stage_2b(
    preset: dict[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
    plot_data: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    contract = GMWBContract()
    hhw = HestonHWParams()
    mort = MortalityParams()
    bounds = DomainBounds()

    # 1) 5D Control-Randomized LSM
    lsm_cfg = preset["lsm_5d"]
    lsm_5d = ControlRandomizedLSM(5, contract, hhw, mortality_params=mort, bounds=bounds, device=device).fit(
        n_reg=lsm_cfg["n_reg"],
        substeps_per_year=lsm_cfg["substeps_per_year"],
        seed=seed + 501,
    )
    lsm_5d_reg = float(lsm_5d.price_at_inception_regression())

    # 2) 5D Backward QVI-PINN
    p_cfg = preset["pinn_5d"]
    pinn_5d = BackwardQVIPINN(
        dim=5,
        contract=contract,
        market_params=hhw,
        mortality_params=mort,
        bounds=bounds,
        hidden_dim=p_cfg["hidden_dim"],
        num_layers=p_cfg["num_layers"],
        device=device,
    )
    pinn_hist = pinn_5d.fit(
        first_period_steps=p_cfg["first_period_steps"],
        warm_period_steps=p_cfg["warm_period_steps"],
        batch_size=p_cfg["batch_size"],
        lr=p_cfg["lr"],
        log_every=p_cfg["log_every"],
        seed=seed,
    )
    pinn_5d.save(out_dir / "checkpoints" / "pinn_5d.pt")
    pinn_5d_price = float(pinn_5d.price_at_inception())

    # 3) 5D OOS policy lower bounds
    n_oos = lsm_cfg["n_oos"]
    oos_sub = lsm_cfg["substeps_per_year"]
    oos_pinn = evaluate_policy_oos(pinn_5d.policy_fn, 5, contract, hhw, mortality_params=mort, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 511, device=device)
    oos_lsm = evaluate_policy_oos(lsm_5d.policy_fn, 5, contract, hhw, mortality_params=mort, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 512, device=device)
    oos_static = evaluate_policy_oos(static_guaranteed_policy_fn(contract), 5, contract, hhw, mortality_params=mort, n_paths=n_oos, substeps_per_year=oos_sub, seed=seed + 513, device=device)

    # 4) Mortality impact slices across w and mu in {0.004, 0.008, 0.025}
    w5 = np.linspace(0.05, 3.0, 61, dtype=np.float64)
    mu_lvls = np.array([0.004, 0.008, 0.025], dtype=np.float64)
    pinn_mu = np.vstack([
        pinn_5d.eval_value(
            0.0,
            w5,
            np.ones_like(w5),
            v=np.full_like(w5, hhw.v0),
            r=np.full_like(w5, hhw.r0),
            mu=np.full_like(w5, mv),
        )
        for mv in mu_lvls
    ])
    lsm5_w = np.linspace(0.25, 2.75, 7, dtype=np.float64)
    lsm5_mu = np.vstack([
        lsm_5d.eval_value(
            0,
            lsm5_w,
            np.ones_like(lsm5_w),
            v=np.full_like(lsm5_w, hhw.v0),
            r=np.full_like(lsm5_w, hhw.r0),
            mu=np.full_like(lsm5_w, mv),
        )
        for mv in mu_lvls
    ])

    plot_data.update(
        {
            "fig2_oos_5d_means": np.array([oos_pinn["price"], oos_lsm["price"], oos_static["price"]], dtype=np.float64),
            "fig2_oos_5d_se": np.array([oos_pinn["std_err"], oos_lsm["std_err"], oos_static["std_err"]], dtype=np.float64),
            "fig2_5d_w": w5,
            "fig2_5d_mu_levels": mu_lvls,
            "fig2_5d_pinn_mu": pinn_mu,
            "fig2_5d_lsm_w": lsm5_w,
            "fig2_5d_lsm_mu": lsm5_mu,
        }
    )

    elapsed = time.perf_counter() - t0
    res = {
        "a0_dollars": float(contract.a0),
        "pinn_price": pinn_5d_price,
        "pinn_history": _compact_pinn_history(pinn_hist),
        "lsm_reg_price": lsm_5d_reg,
        "lsm_fit_sec": float(lsm_5d.fit_info_["elapsed_sec"]),
        "pinn_vs_lsm_oos_bps": price_error_bps(pinn_5d_price, float(oos_lsm["price"])),
        "oos": {
            "pinn": oos_pinn,
            "lsm": oos_lsm,
            "static": oos_static,
        },
        "mortality_levels": mu_lvls.tolist(),
        "inception_by_mu": [float(pinn_5d.eval_value(0.0, contract.w0, contract.a0_norm, hhw.v0, hhw.r0, mv)) for mv in mu_lvls],
        "stage_elapsed_sec": float(elapsed),
    }
    print(
        f"[Stage 2b] 5D PINN={pinn_5d_price:.5f}, OOS(PINN={oos_pinn['price']:.5f}, LSM={oos_lsm['price']:.5f}, "
        f"Static={oos_static['price']:.5f}), elapsed={elapsed:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Stage 3: Parameter-Conditioned FiLM-PINO & Solvency II Stress Test
# ---------------------------------------------------------------------------
def run_stage_3(
    preset: dict[str, Any],
    device: torch.device,
    seed: int,
    out_dir: Path,
    plot_data: dict[str, Any],
) -> dict[str, Any]:
    from pinnsurance.models.pino import GMWBPINO

    t0 = time.perf_counter()
    base_contract = GMWBContract()
    base_hhw = HestonHWParams()
    bounds = DomainBounds()
    ranges = PINOParamRanges()

    # 1) Train parameter-conditioned FiLM-PINO
    p_cfg = preset["pino"]
    pino = GMWBPINO(
        contract=base_contract,
        hhw_params=base_hhw,
        bounds=bounds,
        param_ranges=ranges,
        hidden_dim=p_cfg["hidden_dim"],
        num_layers=p_cfg["num_layers"],
        branch_hidden=p_cfg["branch_hidden"],
        device=device,
    )
    pino_hist = pino.fit(
        first_period_steps=p_cfg["first_period_steps"],
        warm_period_steps=p_cfg["warm_period_steps"],
        batch_size=p_cfg["batch_size"],
        lr=p_cfg["lr"],
        log_every=p_cfg["log_every"],
        seed=seed,
        use_cuda_graph=p_cfg["use_cuda_graph"],
    )
    pino.save(out_dir / "checkpoints" / "pino_4d.pt")

    # 2) Unseen LHS parameter generalization benchmark vs 4D LSM
    u_cfg = preset["pino_unseen"]
    n_unseen = int(u_cfg["n_unseen"])
    psi_unseen = _stratified_lhs(ranges, n_unseen, seed=seed + 700)
    unseen_rows: list[dict[str, Any]] = []
    pino_dollars = np.empty(n_unseen, dtype=np.float64)
    lsm_dollars = np.empty(n_unseen, dtype=np.float64)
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
            n_reg=u_cfg["lsm_n_reg"],
            substeps_per_year=24,
            seed=seed + 1000 + idx,
        )
        oos_i = evaluate_policy_oos(
            lsm_i.policy_fn,
            dim=4,
            contract=c_i,
            params=h_i,
            n_paths=u_cfg["lsm_n_oos"],
            substeps_per_year=24,
            seed=seed + 2000 + idx,
            device=device,
            mortality_age_x0=x0_i,
        )
        v_lsm = float(oos_i["price"])
        err_bps = price_error_bps(v_pino, v_lsm)
        signed_bps = 1e4 * (v_pino - v_lsm)

        pino_dollars[idx] = float(c_i.a0) * v_pino
        lsm_dollars[idx] = float(c_i.a0) * v_lsm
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
                "pino_dollars": pino_dollars[idx],
                "lsm_dollars": lsm_dollars[idx],
                "err_bps": err_bps,
                "signed_err_bps": signed_bps,
            }
        )

    # 3) Fair-fee solver demo across 5 (g, x0) combinations
    fair_fee_combos = [
        (0.06, 60.0),
        (0.08, 65.0),
        (0.10, 65.0),
        (0.12, 65.0),
        (0.10, 72.0),
    ]
    fair_fee_results: list[dict[str, Any]] = []
    for g_val, x0_val in fair_fee_combos:
        ff_out = pino.solve_fair_fee(
            w0=base_contract.w0,
            a0=base_contract.a0_norm,
            v0=base_hhw.v0,
            r0=base_hhw.r0,
            g=g_val,
            kappa=base_contract.surrender_penalty,
            x0=x0_val,
            rho_sv=base_hhw.rho_sv,
            target_price=1.0,
            n_iter=25,
        )
        if isinstance(ff_out, dict):
            alpha_star = float(ff_out.get("alpha", ff_out.get("fair_fee", next(iter(ff_out.values())))))
        else:
            alpha_star = float(ff_out)
        psi_star = np.array(
            [alpha_star, g_val, base_contract.surrender_penalty, x0_val, base_hhw.rho_sv],
            dtype=np.float64,
        )
        v_check = float(
            np.asarray(
                pino.eval_value(0.0, base_contract.w0, base_contract.a0_norm, base_hhw.v0, base_hhw.r0, psi_star)
            ).item()
        )
        fair_fee_results.append(
            {
                "g": g_val,
                "x0": x0_val,
                "fair_alpha": alpha_star,
                "fair_alpha_bps": 1e4 * alpha_star,
                "v_at_fair_alpha": v_check,
                "residual_bps": 1e4 * abs(v_check - 1.0),
            }
        )

    # 4) Solvency II 10,000 x 1,000 portfolio stress test & fair LSM Nested MC runtime comparison
    s2_cfg = preset["solvency2"]
    lsm_nmc_ref = ControlRandomizedLSM(
        dim=4,
        contract=base_contract,
        params=replace(base_hhw, mortality_age_x0=65.0),
        bounds=bounds,
        device=device,
        mortality_age_x0=65.0,
    ).fit(n_reg=min(25_000, u_cfg["lsm_n_reg"]), substeps_per_year=24, seed=seed + 888)
    nmc_pol = lsm_nmc_ref.policy_fn

    s2_res = run_solvency2_benchmark(
        pino_model=pino,
        nmc_policy_fn=nmc_pol,
        contract=base_contract,
        hhw_params=base_hhw,
        n_policies=s2_cfg["n_policies"],
        n_scenarios=s2_cfg["n_scenarios"],
        batch_size=s2_cfg["batch_size"],
        nmc_n_policies=s2_cfg["nmc_n_policies"],
        nmc_n_outer=s2_cfg["nmc_n_outer"],
        nmc_inner_paths=s2_cfg["nmc_inner_paths"],
        nmc_outer_batch_size=100,
        compute_greeks_timing=True,
        greeks_target_valuations=s2_cfg["greeks_target_valuations"],
        seed=seed,
        device=device,
        ranges=ranges,
        bounds=bounds,
        pino_train_elapsed_sec=float(pino_hist["total_elapsed_sec"]),
        fix_portfolio_rho_sv=True,
    )

    plot_data.update(
        {
            "fig4_pino_dollars": pino_dollars,
            "fig4_lsm_dollars": lsm_dollars,
            "fig4_unseen_err_bps": unseen_err_bps,
            "fig4_signed_err_bps": unseen_signed_bps,
            "fig4_s2_losses": s2_res["scenario_losses"],
            "fig4_s2_base_nav": np.array(s2_res["base_net_guarantee_liability"], dtype=np.float64),
            "fig4_s2_base_aum": np.array(s2_res["base_fund_aum"], dtype=np.float64),
            "fig4_s2_var_995": np.array(s2_res["scr_metrics"]["var_995"], dtype=np.float64),
            "fig4_s2_cvar_995": np.array(s2_res["scr_metrics"]["cvar_995"], dtype=np.float64),
            "fig4_s2_cvar_99": np.array(s2_res["scr_metrics"]["cvar_99"], dtype=np.float64),
            "fig4_time_pino_price_sec": np.array(s2_res["pino_price_only"]["elapsed_sec"], dtype=np.float64),
            "fig4_time_pino_greeks_sec": np.array(s2_res["pino_with_greeks"]["estimated_full_sec"], dtype=np.float64),
            "fig4_time_pino_greeks_extrap": np.array(int(bool(s2_res["pino_with_greeks"]["is_extrapolated"])), dtype=np.int8),
            "fig4_time_nmc_sec": np.array(s2_res["nmc_benchmark"]["extrapolated_target_sec"], dtype=np.float64),
            "fig4_speedup_price": np.array(s2_res["speedup_price_only"], dtype=np.float64),
        }
    )

    s2_json = {
        k: v
        for k, v in s2_res.items()
        if k not in ("scenario_nav", "scenario_net_liability", "scenario_losses")
    }
    elapsed = time.perf_counter() - t0
    res = {
        "pino_history": _compact_pinn_history(pino_hist),
        "unseen_summary": {
            "n_unseen": n_unseen,
            "median_err_bps": float(np.median(unseen_err_bps)),
            "mean_err_bps": float(np.mean(unseen_err_bps)),
            "mean_signed_err_bps": float(np.mean(unseen_signed_bps)),
            "max_err_bps": float(np.max(unseen_err_bps)),
        },
        "unseen_policies": unseen_rows,
        "fair_fee_demo": fair_fee_results,
        "solvency2": s2_json,
        "stage_elapsed_sec": float(elapsed),
    }
    print(
        f"[Stage 3] PINO Unseen MedErr={res['unseen_summary']['median_err_bps']:.1f} bps "
        f"(Max={res['unseen_summary']['max_err_bps']:.1f} bps), "
        f"SCR(99.5% VaR)=${s2_res['scr_metrics']['var_995']:,.0f}, "
        f"Speedup={s2_res['speedup_price_only']:,.0f}x, elapsed={elapsed:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run staged PinnSurance experiments and generate publication figures."
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "standard", "paper"],
        default="standard",
        help="Experiment preset controlling grid/network/MC sizes (default: standard).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["1", "2a", "2b", "3", "plots"],
        default=["1", "2a", "2b", "3", "plots"],
        help="Stages to execute in sequence (default: 1 2a 2b 3 plots).",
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
        help="Output root directory for checkpoints, metrics, plot data, and figures (default: results).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = _resolve_device(args.device)
    preset = PRESETS[args.mode]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    plot_data_path = out_dir / "plot_data.npz"

    metrics = _load_metrics(metrics_path)
    plot_data: dict[str, Any] = _load_plot_data(plot_data_path)

    metrics["meta"] = {
        "mode": args.mode,
        "device": str(device),
        "seed": int(args.seed),
        "stages_last_run": list(args.stages),
    }

    print(
        f"=== PinnSurance Experiment Runner | mode={args.mode} | stages={args.stages} | device={device} ===",
        flush=True,
    )

    for stage in args.stages:
        if stage == "1":
            metrics["stage1"] = run_stage_1(preset, device, args.seed, out_dir, plot_data)
            _save_metrics(metrics_path, metrics)
            _save_plot_data(plot_data_path, plot_data)
            _cleanup_memory()
        elif stage == "2a":
            metrics["stage2a"] = run_stage_2a(preset, device, args.seed, out_dir, plot_data, metrics)
            _save_metrics(metrics_path, metrics)
            _save_plot_data(plot_data_path, plot_data)
            _cleanup_memory()
        elif stage == "2b":
            metrics["stage2b"] = run_stage_2b(preset, device, args.seed, out_dir, plot_data)
            _save_metrics(metrics_path, metrics)
            _save_plot_data(plot_data_path, plot_data)
            _cleanup_memory()
        elif stage == "3":
            metrics["stage3"] = run_stage_3(preset, device, args.seed, out_dir, plot_data)
            _save_metrics(metrics_path, metrics)
            _save_plot_data(plot_data_path, plot_data)
            _cleanup_memory()
        elif stage == "plots":
            t_p0 = time.perf_counter()
            figs = generate_all_figures(plot_data, out_dir / "figures")
            elapsed_p = time.perf_counter() - t_p0
            print(
                f"[Plots] Generated {len(figs)} figure(s) in {elapsed_p:.2f}s: "
                + ", ".join(p.name for p in figs),
                flush=True,
            )

    _save_metrics(metrics_path, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

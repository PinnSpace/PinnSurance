"""Isolated primal-dual gap tightening & discretization sensitivity study (Astra §4.4).

Runs on frozen verified checkpoints without modifying ``results/``:
  - Fresh LB (2D/4D/5D): 600,000 antithetic paths, cross-fitted CV, refine_steps=6, seed 61000+d
  - Paired UB pilot (64 outer paths, seed 41000+d): legacy penalty vs mixed innovations +
    exact terminal hedge, computing exact paired pathwise difference & SE
  - Independent Final UB (384 outer paths, seed 51000+d, 51x21, 24 substeps, improved penalty)
  - Discretization sensitivity (64 outer paths, common shocks):
      * Plain 2D/4D/5D: state grid 51x21 vs 65x31, actions 41 vs 81, substeps 24 vs 48
      * 4D Ratchet:     state grid 51x25 vs 65x33, actions 41 vs 81, substeps 24 vs 48

All outputs are written to ``results_exp_gap/gap_tightening_metrics.json`` (configurable).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN
from pinnsurance.models.fl_ratchet_pinn import FLRatchetQVIPINN
from pinnsurance.solvers.dual_bounds import compute_dual_upper_bound, summarize_primal_dual_gap
from pinnsurance.solvers.lsm import evaluate_policy_oos
from pinnsurance.solvers.ratchet_dual import compute_ratchet_dual_upper_bound
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    get_device,
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _paired_diff_bps(a_res: dict[str, Any], b_res: dict[str, Any], *, antithetic: bool = True) -> dict[str, float]:
    """Paired difference (b - a) in bps with antithetic pair SE."""
    pa = np.asarray(a_res["pathwise_bounds"], dtype=np.float64)
    pb = np.asarray(b_res["pathwise_bounds"], dtype=np.float64)
    if pa.shape != pb.shape:
        return {"mean_diff_bps": float(1e4 * (b_res["upper_bound"] - a_res["upper_bound"])), "se_diff_bps": math.nan}
    d = pb - pa
    n = d.size
    if antithetic and n >= 4 and n % 2 == 0:
        half = n // 2
        units = 0.5 * (d[:half] + d[half:])
    else:
        units = d
    mean_d = float(units.mean()) * 1e4
    se_d = float(units.std(ddof=1) / math.sqrt(units.size)) * 1e4 if units.size > 1 else 0.0
    return {"mean_diff_bps": mean_d, "se_diff_bps": se_d, "n_units": int(units.size)}


def _build_manifest(ckpt_paths: list[Path], device: torch.device, args: argparse.Namespace) -> dict[str, Any]:
    git_head = None
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass
    try:
        import importlib.metadata as md
        fl_ver = md.version("forward-laplacian-torch")
    except Exception:
        fl_ver = None
    return {
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "forward_laplacian_torch": fl_ver,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "git_head": git_head,
        "argv": list(sys.argv),
        "checkpoints_sha256": {str(p): _sha256(p) for p in ckpt_paths},
        "protocol": "Astra Math Diagnosis §4.4 (sampling-only numerical primal-dual brackets)",
    }


def _run_plain_dim(
    dim: int,
    ckpt_path: Path,
    contract: GMWBContract,
    bounds: DomainBounds,
    device: torch.device,
    *,
    n_lb: int,
    n_pilot: int,
    n_final: int,
    refine_steps: int,
    chunk: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if dim == 2:
        params: Any = BlackScholesParams()
        mort = None
    else:
        params = HestonHWParams()
        mort = MortalityParams() if dim == 5 else None

    model = FLBackwardQVIPINN.load(ckpt_path, device=device)
    point = float(model.price_at_inception())

    def policy_fn(k: int, w: torch.Tensor, a: torch.Tensor, v: Any = None, r: Any = None, mu: Any = None):
        return model.policy_fn(k, w, a, v, r, mu, refine_steps=refine_steps)

    print(f"[GapStudy {dim}D] Fresh LB ({n_lb:,} paths, seed={61000 + dim})...", flush=True)
    lb_res = evaluate_policy_oos(
        policy_fn,
        dim=dim,
        contract=contract,
        params=params,
        mortality_params=mort,
        n_paths=n_lb,
        substeps_per_year=24,
        seed=61000 + dim,
        device=device,
        control_variate=True,
    )
    lb_mean = float(lb_res["price"])
    lb_se = float(lb_res["std_err"])
    print(f"  LB={lb_mean:.6f} +/- {lb_se:.6f} (CV factor={lb_res.get('cv_variance_reduction', math.nan):.2f}x, {lb_res['elapsed_sec']:.1f}s)", flush=True)

    # Paired pilot (baseline vs improved penalty, common outer shocks)
    pilot_seed = 41000 + dim
    print(f"[GapStudy {dim}D] Paired UB pilot ({n_pilot} outer paths, seed={pilot_seed})...", flush=True)
    ub_base = compute_dual_upper_bound(
        model, dim, contract=contract, params=params, mortality_params=mort, bounds=bounds,
        n_outer=n_pilot, n_inner=0, n_w=51, n_a=21, n_gamma=41, substeps_per_year=24,
        seed=pilot_seed, device=device, outer_chunk=chunk, method="ito", antithetic=True,
        use_mixed_innovations=False, use_exact_terminal_hedge=False,
        lower_bound=lb_mean, lower_se=lb_se,
    )
    ub_imp = compute_dual_upper_bound(
        model, dim, contract=contract, params=params, mortality_params=mort, bounds=bounds,
        n_outer=n_pilot, n_inner=0, n_w=51, n_a=21, n_gamma=41, substeps_per_year=24,
        seed=pilot_seed, device=device, outer_chunk=chunk, method="ito", antithetic=True,
        use_mixed_innovations=True, use_exact_terminal_hedge=True,
        lower_bound=lb_mean, lower_se=lb_se,
    )
    pilot_diff = _paired_diff_bps(ub_base, ub_imp, antithetic=True)
    print(
        f"  Pilot base UB={ub_base['upper_bound']:.6f}+/-{ub_base['std_err']:.6f} | "
        f"imp UB={ub_imp['upper_bound']:.6f}+/-{ub_imp['std_err']:.6f} | "
        f"diff={pilot_diff['mean_diff_bps']:+.2f}+/-{pilot_diff['se_diff_bps']:.2f} bps",
        flush=True,
    )

    # Discretization sensitivity on common pilot shocks (grid, actions, substeps)
    print(f"[GapStudy {dim}D] Discretization sensitivity ({n_pilot} outer paths)...", flush=True)
    ub_grid65 = compute_dual_upper_bound(
        model, dim, contract=contract, params=params, mortality_params=mort, bounds=bounds,
        n_outer=n_pilot, n_inner=0, n_w=65, n_a=31, n_gamma=41, substeps_per_year=24,
        seed=pilot_seed, device=device, outer_chunk=chunk, method="ito", antithetic=True,
        use_mixed_innovations=True, use_exact_terminal_hedge=True,
    )
    ub_act81 = compute_dual_upper_bound(
        model, dim, contract=contract, params=params, mortality_params=mort, bounds=bounds,
        n_outer=n_pilot, n_inner=0, n_w=51, n_a=21, n_gamma=81, substeps_per_year=24,
        seed=pilot_seed, device=device, outer_chunk=chunk, method="ito", antithetic=True,
        use_mixed_innovations=True, use_exact_terminal_hedge=True,
    )
    ub_sub48 = compute_dual_upper_bound(
        model, dim, contract=contract, params=params, mortality_params=mort, bounds=bounds,
        n_outer=n_pilot, n_inner=0, n_w=51, n_a=21, n_gamma=41, substeps_per_year=48,
        seed=pilot_seed, device=device, outer_chunk=max(4, chunk // 2), method="ito", antithetic=True,
        use_mixed_innovations=True, use_exact_terminal_hedge=True,
    )
    sens_grid = _paired_diff_bps(ub_imp, ub_grid65, antithetic=True)
    sens_act = _paired_diff_bps(ub_imp, ub_act81, antithetic=True)
    sens_sub = {
        "mean_diff_bps": float(1e4 * (ub_sub48["upper_bound"] - ub_imp["upper_bound"])),
        "ub_24": float(ub_imp["upper_bound"]), "ub_24_se": float(ub_imp["std_err"]),
        "ub_48": float(ub_sub48["upper_bound"]), "ub_48_se": float(ub_sub48["std_err"]),
        "note": "Different Brownian refinement grids; unpaired SE = sqrt(se_24^2 + se_48^2).",
        "unpaired_se_diff_bps": float(1e4 * math.hypot(ub_sub48["std_err"], ub_imp["std_err"])),
    }
    print(
        f"  b_grid(65x31-51x21)={sens_grid['mean_diff_bps']:+.2f}+/-{sens_grid['se_diff_bps']:.2f} bps | "
        f"b_action(81-41)={sens_act['mean_diff_bps']:+.2f}+/-{sens_act['se_diff_bps']:.2f} bps | "
        f"b_substep(48-24)={sens_sub['mean_diff_bps']:+.2f}+/-{sens_sub['unpaired_se_diff_bps']:.2f} bps",
        flush=True,
    )

    # Independent Final UB (no selection on pilot outcome)
    final_seed = 51000 + dim
    print(f"[GapStudy {dim}D] Independent Final UB ({n_final} outer paths, seed={final_seed})...", flush=True)
    ub_final = compute_dual_upper_bound(
        model, dim, contract=contract, params=params, mortality_params=mort, bounds=bounds,
        n_outer=n_final, n_inner=0, n_w=51, n_a=21, n_gamma=41, substeps_per_year=24,
        seed=final_seed, device=device, outer_chunk=chunk, method="ito", antithetic=True,
        use_mixed_innovations=True, use_exact_terminal_hedge=True,
        lower_bound=lb_mean, lower_se=lb_se,
    )
    bracket = summarize_primal_dual_gap(
        lower_bound=lb_mean, lower_se=lb_se,
        upper_bound=float(ub_final["upper_bound"]), upper_se=float(ub_final["std_err"]),
        point_estimate=point,
    )
    print(
        f"  FINAL {dim}D: PINN={point:.6f} | LB={lb_mean:.6f}+/-{lb_se:.6f} | UB={ub_final['upper_bound']:.6f}+/-{ub_final['std_err']:.6f} | "
        f"mean_gap={bracket['mean_gap_bps']:.2f} bps | ci95_gap={bracket['ci95_gap_bps']:.2f} bps | INSIDE={bracket['point_in_interval']}",
        flush=True,
    )

    return {
        "dim": dim,
        "checkpoint": str(ckpt_path),
        "pinn_price": point,
        "lb": {k: float(lb_res[k]) for k in ("price", "std_err", "elapsed_sec") if k in lb_res} | {
            "n_paths": n_lb, "seed": 61000 + dim,
            "cv_variance_reduction": float(lb_res.get("cv_variance_reduction", math.nan)),
        },
        "pilot": {
            "n_outer": n_pilot, "seed": pilot_seed,
            "baseline_ub": float(ub_base["upper_bound"]), "baseline_se": float(ub_base["std_err"]),
            "baseline_se_bps": float(1e4 * ub_base["std_err"]),
            "improved_ub": float(ub_imp["upper_bound"]), "improved_se": float(ub_imp["std_err"]),
            "improved_se_bps": float(1e4 * ub_imp["std_err"]),
            "paired_diff_bps": pilot_diff,
            "nonfinite_greek_count_base": int(ub_base.get("nonfinite_greek_count", 0)),
            "nonfinite_greek_count_imp": int(ub_imp.get("nonfinite_greek_count", 0)),
        },
        "sensitivity": {
            "grid_65x31_vs_51x21_bps": sens_grid,
            "actions_81_vs_41_bps": sens_act,
            "substeps_48_vs_24_bps": sens_sub,
        },
        "final": {
            **bracket,
            "n_outer": n_final, "seed": final_seed,
            "nonfinite_greek_count": int(ub_final.get("nonfinite_greek_count", 0)),
            "elapsed_sec": float(ub_final["elapsed_sec"]),
        },
        "total_elapsed_sec": float(time.perf_counter() - t0),
    }


def _run_ratchet_sensitivity(
    ckpt_path: Path,
    contract: GMWBContract,
    bounds: DomainBounds,
    device: torch.device,
    *,
    n_pilot: int,
    chunk: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    hhw = HestonHWParams()
    model = FLRatchetQVIPINN.load(ckpt_path, device=device, use_depleted_dp=True)
    seed = 71004
    print(f"[GapStudy Ratchet 4D] Discretization sensitivity ({n_pilot} outer paths, seed={seed})...", flush=True)

    r_base = compute_ratchet_dual_upper_bound(
        model, 4, contract=contract, params=hhw, bounds=bounds,
        enable_ratchet=True, ratchet_cap=2.0, mortality_age_x0=65.0,
        n_outer=n_pilot, n_w=51, n_a=25, n_gamma=41, refine_steps=8,
        substeps_per_year=24, seed=seed, device=device, outer_chunk=chunk, antithetic=True,
    )
    r_grid = compute_ratchet_dual_upper_bound(
        model, 4, contract=contract, params=hhw, bounds=bounds,
        enable_ratchet=True, ratchet_cap=2.0, mortality_age_x0=65.0,
        n_outer=n_pilot, n_w=65, n_a=33, n_gamma=41, refine_steps=8,
        substeps_per_year=24, seed=seed, device=device, outer_chunk=chunk, antithetic=True,
    )
    r_act = compute_ratchet_dual_upper_bound(
        model, 4, contract=contract, params=hhw, bounds=bounds,
        enable_ratchet=True, ratchet_cap=2.0, mortality_age_x0=65.0,
        n_outer=n_pilot, n_w=51, n_a=25, n_gamma=81, refine_steps=8,
        substeps_per_year=24, seed=seed, device=device, outer_chunk=chunk, antithetic=True,
    )
    r_sub = compute_ratchet_dual_upper_bound(
        model, 4, contract=contract, params=hhw, bounds=bounds,
        enable_ratchet=True, ratchet_cap=2.0, mortality_age_x0=65.0,
        n_outer=n_pilot, n_w=51, n_a=25, n_gamma=41, refine_steps=8,
        substeps_per_year=48, seed=seed, device=device, outer_chunk=max(4, chunk // 2), antithetic=True,
    )
    out = {
        "checkpoint": str(ckpt_path),
        "n_outer": n_pilot,
        "seed": seed,
        "base_51x25_41_24": {"ub": float(r_base["upper_bound"]), "se": float(r_base["std_err"])},
        "grid_65x33_vs_51x25_bps": _paired_diff_bps(r_base, r_grid, antithetic=True),
        "actions_81_vs_41_bps": _paired_diff_bps(r_base, r_act, antithetic=True),
        "substeps_48_vs_24_bps": {
            "mean_diff_bps": float(1e4 * (r_sub["upper_bound"] - r_base["upper_bound"])),
            "ub_24": float(r_base["upper_bound"]), "ub_24_se": float(r_base["std_err"]),
            "ub_48": float(r_sub["upper_bound"]), "ub_48_se": float(r_sub["std_err"]),
            "unpaired_se_diff_bps": float(1e4 * math.hypot(r_sub["std_err"], r_base["std_err"])),
        },
        "total_elapsed_sec": float(time.perf_counter() - t0),
    }
    print(
        f"  Ratchet b_grid(65x33-51x25)={out['grid_65x33_vs_51x25_bps']['mean_diff_bps']:+.2f}+/-{out['grid_65x33_vs_51x25_bps']['se_diff_bps']:.2f} bps | "
        f"b_action(81-41)={out['actions_81_vs_41_bps']['mean_diff_bps']:+.2f}+/-{out['actions_81_vs_41_bps']['se_diff_bps']:.2f} bps | "
        f"b_substep(48-24)={out['substeps_48_vs_24_bps']['mean_diff_bps']:+.2f}+/-{out['substeps_48_vs_24_bps']['unpaired_se_diff_bps']:.2f} bps",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=Path, default=Path("results/checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_exp_gap"))
    parser.add_argument("--n-lb", type=int, default=600_000)
    parser.add_argument("--n-pilot", type=int, default=64)
    parser.add_argument("--n-final", type=int, default=384)
    parser.add_argument("--refine-steps", type=int, default=6)
    parser.add_argument("--outer-chunk", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = get_device() if args.device is None else torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    contract = GMWBContract()
    bounds = DomainBounds()

    ckpt_map = {
        2: args.ckpt_dir / "fl_pinn_2d.pt",
        4: args.ckpt_dir / "fl_pinn_4d.pt",
        5: args.ckpt_dir / "fl_pinn_5d.pt",
    }
    ratchet_ckpt = args.ckpt_dir / "fl_ratchet_4d.pt"
    all_ckpts = [*ckpt_map.values(), ratchet_ckpt]
    t_all = time.perf_counter()

    plain_results: dict[str, Any] = {}
    for d in (2, 4, 5):
        plain_results[f"{d}d"] = _run_plain_dim(
            d, ckpt_map[d], contract, bounds, device,
            n_lb=args.n_lb, n_pilot=args.n_pilot, n_final=args.n_final,
            refine_steps=args.refine_steps, chunk=args.outer_chunk,
        )

    ratchet_sens = None
    if ratchet_ckpt.is_file():
        ratchet_sens = _run_ratchet_sensitivity(
            ratchet_ckpt, contract, bounds, device, n_pilot=args.n_pilot, chunk=args.outer_chunk,
        )

    payload = {
        "run_manifest": _build_manifest(all_ckpts, device, args),
        "total_elapsed_sec": float(time.perf_counter() - t_all),
        "plain": plain_results,
        "ratchet_4d_sensitivity": ratchet_sens,
    }
    out_file = args.out_dir / "gap_tightening_metrics.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[GapStudy] Saved {out_file} in {payload['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

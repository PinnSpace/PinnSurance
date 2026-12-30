"""Exact submodularity (V_wa <= 0) kill-test on progressively refined 2D FD grids.

Solves the default 2D Black-Scholes GMWB impulse-control QVI in float64 via
``FD2DSolver`` on three grids (161x51x40, 321x101x80, 641x201x160) and checks:

1. Exact discrete rectangle inequality (cellwise mixed divided difference):
       rect[i, j] = V[i+1, j+1] - V[i+1, j] - V[i, j+1] + V[i, j]
       v_wa_cell[i, j] = rect[i, j] / ((w[i+1] - w[i]) * (a[j+1] - a[j]))
   Note that FLShapePeriodNet satisfies rect <= 0 everywhere by construction.
2. Interior 2nd-order centered finite-difference V_wa using non-uniform 3-point
   d/dw weights composed with central d/da.

Reports both interior time slices (tau_idx = 1..n_tau, i.e., tau in (0, dt]) and
all slices including pre-impulse / maturity boundary slices (tau_idx = 0..n_tau),
and evaluates the promoted 2D FLShapePeriodNet checkpoint at the worst positive
hotspots on the finest grid as well as over the standard 51x31 surface at t = 0.

CPU-only, deterministic, FP64. Writes ``results/submodularity_kill_test.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch

from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.specs import BlackScholesParams, DomainBounds, GMWBContract

GRIDS: tuple[tuple[int, int, int], ...] = (
    (161, 51, 40),
    (321, 101, 80),
    (641, 201, 160),
)


def _centered_dw(w: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Non-uniform 3-point centered dV/dw on interior nodes i = 1..n_w-2."""
    hm = (w[1:-1] - w[:-2])[:, None]
    hp = (w[2:] - w[1:-1])[:, None]
    cm = -hp / (hm * (hm + hp))
    c0 = (hp - hm) / (hm * hp)
    cp = hm / (hp * (hm + hp))
    return cm * V[:-2, :] + c0 * V[1:-1, :] + cp * V[2:, :]


def _centered_v_wa(w: np.ndarray, a: np.ndarray, V: np.ndarray) -> np.ndarray:
    """2nd-order interior mixed derivative V_wa on nodes [1:-1, 1:-1]."""
    dvw = _centered_dw(w, V)
    return (dvw[:, 2:] - dvw[:, :-2]) / (a[2:] - a[:-2])[None, :]


def _empty_acc() -> dict[str, Any]:
    return {
        "n_total": 0,
        "n_pos": 0,
        "n_gt_1e-6": 0,
        "n_gt_1e-4": 0,
        "n_gt_1e-3": 0,
        "max_v_wa": -math.inf,
        "min_v_wa": math.inf,
        "max_rect_raw": -math.inf,
        "hotspot_v_wa": None,
        "hotspot_rect": None,
    }


def _update_acc(
    acc: dict[str, Any],
    arr: np.ndarray,
    w_coords: np.ndarray,
    a_coords: np.ndarray,
    V_coords: np.ndarray,
    period_k: int,
    tau_idx: int,
    tau: float,
    t_cal: float,
    rect: np.ndarray | None = None,
) -> None:
    acc["n_total"] += int(arr.size)
    acc["n_pos"] += int(np.sum(arr > 0.0))
    acc["n_gt_1e-6"] += int(np.sum(arr > 1e-6))
    acc["n_gt_1e-4"] += int(np.sum(arr > 1e-4))
    acc["n_gt_1e-3"] += int(np.sum(arr > 1e-3))

    loc_max = float(np.max(arr))
    loc_min = float(np.min(arr))
    if loc_min < acc["min_v_wa"]:
        acc["min_v_wa"] = loc_min
    if loc_max > acc["max_v_wa"]:
        ii, jj = np.unravel_index(int(np.argmax(arr)), arr.shape)
        acc["max_v_wa"] = loc_max
        acc["hotspot_v_wa"] = {
            "period_k": int(period_k),
            "tau_idx": int(tau_idx),
            "tau": float(tau),
            "t_calendar": float(t_cal),
            "w": float(w_coords[ii]),
            "a": float(a_coords[jj]),
            "V": float(V_coords[ii, jj]),
            "i": int(ii),
            "j": int(jj),
            "v_wa": float(loc_max),
        }

    if rect is not None:
        r_max = float(np.max(rect))
        if r_max > acc["max_rect_raw"]:
            ri, rj = np.unravel_index(int(np.argmax(rect)), rect.shape)
            acc["max_rect_raw"] = r_max
            acc["hotspot_rect"] = {
                "period_k": int(period_k),
                "tau_idx": int(tau_idx),
                "tau": float(tau),
                "t_calendar": float(t_cal),
                "w": float(w_coords[ri]),
                "a": float(a_coords[rj]),
                "V": float(V_coords[ri, rj]),
                "i": int(ri),
                "j": int(rj),
                "rect_raw": float(r_max),
                "rect_bps": float(1e4 * r_max),
                "v_wa_cell": float(arr[ri, rj]),
            }


def _finalize_acc(acc: dict[str, Any]) -> dict[str, Any]:
    n = acc["n_total"]
    max_raw = float(acc["max_v_wa"])
    max_pos = max(0.0, max_raw)
    min_raw = float(acc["min_v_wa"])
    ratio = (max_pos / abs(min_raw)) if min_raw < 0.0 else None
    out: dict[str, Any] = {
        "n_total": n,
        "n_pos": acc["n_pos"],
        "frac_pos": acc["n_pos"] / n if n else 0.0,
        "n_gt_1e-6": acc["n_gt_1e-6"],
        "frac_gt_1e-6": acc["n_gt_1e-6"] / n if n else 0.0,
        "n_gt_1e-4": acc["n_gt_1e-4"],
        "frac_gt_1e-4": acc["n_gt_1e-4"] / n if n else 0.0,
        "n_gt_1e-3": acc["n_gt_1e-3"],
        "frac_gt_1e-3": acc["n_gt_1e-3"] / n if n else 0.0,
        "max_v_wa_raw": max_raw,
        "max_v_wa": max_pos,
        "min_v_wa": min_raw,
        "pos_to_neg_ratio": ratio,
        "hotspot_v_wa": acc["hotspot_v_wa"],
    }
    if acc["hotspot_rect"] is not None:
        max_rect_raw = float(acc["max_rect_raw"])
        out["max_positive_rect_raw"] = max(0.0, max_rect_raw)
        out["max_positive_rect_bps"] = float(1e4 * max(0.0, max_rect_raw))
        out["max_rect_raw"] = max_rect_raw
        out["hotspot_rect"] = acc["hotspot_rect"]
    return out


def _analyze_grid(
    n_w: int,
    n_a: int,
    n_tau: int,
    contract: GMWBContract,
    bs: BlackScholesParams,
    bounds: DomainBounds,
) -> tuple[dict[str, Any], FD2DSolver]:
    t0 = time.perf_counter()
    solver = FD2DSolver(
        contract=contract,
        bs_params=bs,
        bounds=bounds,
        n_w=n_w,
        n_a=n_a,
        n_tau=n_tau,
    ).solve()
    elapsed = time.perf_counter() - t0
    w = solver.w_grid
    a = solver.a_grid
    dw = np.diff(w)[:, None]
    da = np.diff(a)[None, :]
    area = dw * da
    w_mid = 0.5 * (w[:-1] + w[1:])
    a_mid = 0.5 * (a[:-1] + a[1:])
    w_int = w[1:-1]
    a_int = a[1:-1]
    dt = contract.dt
    dtau = dt / n_tau

    groups = {
        "interior_tau_gt_0": {"cellwise_rect": _empty_acc(), "centered_fd": _empty_acc()},
        "all_slices_including_tau0": {"cellwise_rect": _empty_acc(), "centered_fd": _empty_acc()},
    }
    per_period: dict[str, Any] = {}

    for k in range(1, contract.n_periods + 1):
        V_all = solver.V_grids[k]
        t_k = k * dt
        p_int_rect = _empty_acc()
        p_int_fd = _empty_acc()
        p_all_rect = _empty_acc()
        p_all_fd = _empty_acc()

        for tau_idx in range(n_tau + 1):
            V = V_all[tau_idx]
            tau = tau_idx * dtau
            t_cal = t_k - tau

            rect = V[1:, 1:] - V[1:, :-1] - V[:-1, 1:] + V[:-1, :-1]
            v_wa_cell = rect / area
            V_cell_avg = 0.25 * (V[:-1, :-1] + V[1:, :-1] + V[:-1, 1:] + V[1:, 1:])

            v_wa_fd = _centered_v_wa(w, a, V)
            V_int = V[1:-1, 1:-1]

            _update_acc(groups["all_slices_including_tau0"]["cellwise_rect"], v_wa_cell, w_mid, a_mid, V_cell_avg, k, tau_idx, tau, t_cal, rect=rect)
            _update_acc(groups["all_slices_including_tau0"]["centered_fd"], v_wa_fd, w_int, a_int, V_int, k, tau_idx, tau, t_cal)
            _update_acc(p_all_rect, v_wa_cell, w_mid, a_mid, V_cell_avg, k, tau_idx, tau, t_cal, rect=rect)
            _update_acc(p_all_fd, v_wa_fd, w_int, a_int, V_int, k, tau_idx, tau, t_cal)

            if tau_idx > 0:
                _update_acc(groups["interior_tau_gt_0"]["cellwise_rect"], v_wa_cell, w_mid, a_mid, V_cell_avg, k, tau_idx, tau, t_cal, rect=rect)
                _update_acc(groups["interior_tau_gt_0"]["centered_fd"], v_wa_fd, w_int, a_int, V_int, k, tau_idx, tau, t_cal)
                _update_acc(p_int_rect, v_wa_cell, w_mid, a_mid, V_cell_avg, k, tau_idx, tau, t_cal, rect=rect)
                _update_acc(p_int_fd, v_wa_fd, w_int, a_int, V_int, k, tau_idx, tau, t_cal)

        f_ir = _finalize_acc(p_int_rect)
        f_if = _finalize_acc(p_int_fd)
        f_ar = _finalize_acc(p_all_rect)
        f_af = _finalize_acc(p_all_fd)
        per_period[str(k)] = {
            "interior_tau_gt_0": {
                "cellwise_rect": {
                    "max_v_wa": f_ir["max_v_wa"],
                    "frac_gt_1e-6": f_ir["frac_gt_1e-6"],
                    "max_positive_rect_bps": f_ir["max_positive_rect_bps"],
                    "hotspot_v_wa": f_ir["hotspot_v_wa"],
                },
                "centered_fd": {
                    "max_v_wa": f_if["max_v_wa"],
                    "frac_gt_1e-6": f_if["frac_gt_1e-6"],
                    "hotspot_v_wa": f_if["hotspot_v_wa"],
                },
            },
            "all_slices_including_tau0": {
                "cellwise_rect": {
                    "max_v_wa": f_ar["max_v_wa"],
                    "frac_gt_1e-6": f_ar["frac_gt_1e-6"],
                    "max_positive_rect_bps": f_ar["max_positive_rect_bps"],
                    "hotspot_v_wa": f_ar["hotspot_v_wa"],
                },
                "centered_fd": {
                    "max_v_wa": f_af["max_v_wa"],
                    "frac_gt_1e-6": f_af["frac_gt_1e-6"],
                    "hotspot_v_wa": f_af["hotspot_v_wa"],
                },
            },
        }

    result = {
        "grid": [n_w, n_a, n_tau],
        "label": f"{n_w}x{n_a}x{n_tau}",
        "fd_inception_price": float(solver.price_at_inception()),
        "fd_elapsed_sec": float(elapsed),
        "slice_groups": {
            gname: {est: _finalize_acc(acc) for est, acc in ests.items()}
            for gname, ests in groups.items()
        },
        "per_period": per_period,
    }
    return result, solver


def _eval_shape_net_vs_finest(
    ckpt_path: Path,
    solver: FD2DSolver,
    finest_report: dict[str, Any],
    contract: GMWBContract,
) -> dict[str, Any]:
    model = FLBackwardQVIPINN.load(ckpt_path, device="cpu")
    ew = np.linspace(0.0, 3.0, 51, dtype=np.float64)
    ea = np.linspace(0.0, 1.0, 31, dtype=np.float64)
    ww, aa = np.meshgrid(ew, ea, indexing="ij")
    v_fd_0 = np.asarray(solver.eval_value(0.0, ww, aa), dtype=np.float64)
    v_pinn_0 = np.asarray(model.eval_value(0.0, ww, aa), dtype=np.float64)
    signed_bps = 1e4 * (v_pinn_0 - v_fd_0)
    abs_bps = np.abs(signed_bps)

    hotspots: dict[str, Any] = {}
    candidates = [
        ("interior_cellwise_v_wa", finest_report["slice_groups"]["interior_tau_gt_0"]["cellwise_rect"]["hotspot_v_wa"]),
        ("interior_cellwise_rect", finest_report["slice_groups"]["interior_tau_gt_0"]["cellwise_rect"]["hotspot_rect"]),
        ("interior_centered_fd_v_wa", finest_report["slice_groups"]["interior_tau_gt_0"]["centered_fd"]["hotspot_v_wa"]),
        ("all_cellwise_v_wa", finest_report["slice_groups"]["all_slices_including_tau0"]["cellwise_rect"]["hotspot_v_wa"]),
        ("all_cellwise_rect", finest_report["slice_groups"]["all_slices_including_tau0"]["cellwise_rect"]["hotspot_rect"]),
        ("all_centered_fd_v_wa", finest_report["slice_groups"]["all_slices_including_tau0"]["centered_fd"]["hotspot_v_wa"]),
    ]
    n_tau = solver.n_tau
    for name, hs in candidates:
        if hs is None:
            continue
        t_cal = float(hs["t_calendar"])
        w_q = float(hs["w"])
        a_q = float(hs["a"])
        tau_idx = int(hs["tau_idx"])
        side = "plus" if tau_idx == n_tau else "minus"
        v_fd_h = float(solver.eval_value(t_cal, w_q, a_q, side=side))
        v_pinn_h = float(model.eval_value(t_cal, w_q, a_q, side=side))
        err_bps = 1e4 * (v_pinn_h - v_fd_h)
        hotspots[name] = {
            "period_k": int(hs["period_k"]),
            "tau_idx": tau_idx,
            "tau": float(hs["tau"]),
            "t_calendar": t_cal,
            "side": side,
            "w": w_q,
            "a": a_q,
            "metric_value": float(hs.get("v_wa", hs.get("rect_bps"))),
            "v_fd": v_fd_h,
            "v_pinn": v_pinn_h,
            "signed_err_bps": float(err_bps),
            "abs_err_bps": float(abs(err_bps)),
        }

    # Also check period-level positive V_wa hotspots (interior tau > 0, centered_fd)
    period_hotspots = []
    for k_str, pdata in finest_report["per_period"].items():
        hs = pdata["interior_tau_gt_0"]["centered_fd"]["hotspot_v_wa"]
        if hs is not None and hs["v_wa"] > 0.0:
            tau_idx = int(hs["tau_idx"])
            side = "plus" if tau_idx == n_tau else "minus"
            v_fd_h = float(solver.eval_value(hs["t_calendar"], hs["w"], hs["a"], side=side))
            v_pinn_h = float(model.eval_value(hs["t_calendar"], hs["w"], hs["a"], side=side))
            period_hotspots.append({
                "period_k": int(k_str),
                "tau": float(hs["tau"]),
                "w": float(hs["w"]),
                "a": float(hs["a"]),
                "v_wa": float(hs["v_wa"]),
                "signed_err_bps": float(1e4 * (v_pinn_h - v_fd_h)),
                "abs_err_bps": float(1e4 * abs(v_pinn_h - v_fd_h)),
            })

    return {
        "checkpoint": str(ckpt_path),
        "reference_grid": finest_report["label"],
        "t0_inception_fd": float(solver.price_at_inception()),
        "t0_inception_pinn": float(model.price_at_inception()),
        "t0_inception_signed_err_bps": float(1e4 * (model.price_at_inception() - solver.price_at_inception())),
        "surface_51x31_t0": {
            "w_range": [0.0, 3.0],
            "a_range": [0.0, 1.0],
            "median_abs_err_bps": float(np.median(abs_bps)),
            "mean_abs_err_bps": float(np.mean(abs_bps)),
            "max_abs_err_bps": float(np.max(abs_bps)),
            "max_abs_err_at": {
                "w": float(ww.ravel()[int(np.argmax(abs_bps))]),
                "a": float(aa.ravel()[int(np.argmax(abs_bps))]),
                "signed_err_bps": float(signed_bps.ravel()[int(np.argmax(abs_bps))]),
            },
        },
        "hotspots": hotspots,
        "per_period_interior_positive_hotspots": period_hotspots,
    }


def main() -> int:
    torch.set_default_dtype(torch.float64)
    contract = GMWBContract()
    bs = BlackScholesParams()
    bounds = DomainBounds()

    print("=== Submodularity (V_wa <= 0) Kill-Test on 2D Black-Scholes FD (FP64) ===", flush=True)
    grid_reports: list[dict[str, Any]] = []
    finest_solver: FD2DSolver | None = None

    for n_w, n_a, n_tau in GRIDS:
        rep, solver = _analyze_grid(n_w, n_a, n_tau, contract, bs, bounds)
        grid_reports.append(rep)
        finest_solver = solver
        ic = rep["slice_groups"]["interior_tau_gt_0"]["cellwise_rect"]
        ifd = rep["slice_groups"]["interior_tau_gt_0"]["centered_fd"]
        ac = rep["slice_groups"]["all_slices_including_tau0"]["cellwise_rect"]
        afd = rep["slice_groups"]["all_slices_including_tau0"]["centered_fd"]
        print(
            f"[{rep['label']}] price={rep['fd_inception_price']:.9f} ({rep['fd_elapsed_sec']:.2f}s)\n"
            f"  interior tau>0  | cellwise: max_v_wa={ic['max_v_wa']:.4e} (min={ic['min_v_wa']:.4e}, ratio={ic['pos_to_neg_ratio']:.4e}), "
            f"pos={100*ic['frac_pos']:.3f}%, >1e-6={100*ic['frac_gt_1e-6']:.3f}%, >1e-4={100*ic['frac_gt_1e-4']:.3f}%, "
            f"max_rect={ic['max_positive_rect_bps']:.4e} bps\n"
            f"  interior tau>0  | centered: max_v_wa={ifd['max_v_wa']:.4e} (min={ifd['min_v_wa']:.4e}, ratio={ifd['pos_to_neg_ratio']:.4e}), "
            f"pos={100*ifd['frac_pos']:.3f}%, >1e-6={100*ifd['frac_gt_1e-6']:.3f}%, >1e-4={100*ifd['frac_gt_1e-4']:.3f}%\n"
            f"  all incl tau=0  | cellwise: max_v_wa={ac['max_v_wa']:.4e} (pos={100*ac['frac_pos']:.3f}%, max_rect={ac['max_positive_rect_bps']:.4e} bps)\n"
            f"  all incl tau=0  | centered: max_v_wa={afd['max_v_wa']:.4e} (pos={100*afd['frac_pos']:.3f}%)",
            flush=True,
        )

    assert finest_solver is not None
    ckpt = Path("results/checkpoints/fl_pinn_2d.pt")
    pinn_eval = _eval_shape_net_vs_finest(ckpt, finest_solver, grid_reports[-1], contract)
    s0 = pinn_eval["surface_51x31_t0"]
    print(
        f"[FLShapePeriodNet 2D vs {pinn_eval['reference_grid']}] "
        f"t0 err={pinn_eval['t0_inception_signed_err_bps']:+.3f} bps | "
        f"51x31 med={s0['median_abs_err_bps']:.3f}, mean={s0['mean_abs_err_bps']:.3f}, "
        f"max={s0['max_abs_err_bps']:.3f} bps",
        flush=True,
    )
    for name, hs in pinn_eval["hotspots"].items():
        print(
            f"  hotspot {name}: k={hs['period_k']} tau={hs['tau']:.4f} w={hs['w']:.4f} a={hs['a']:.4f} "
            f"val={hs['metric_value']:.4e} | pinn-fd={hs['signed_err_bps']:+.3f} bps",
            flush=True,
        )

    payload = {
        "contract": {
            "n_periods": contract.n_periods,
            "dt": contract.dt,
            "maturity": contract.maturity,
            "g_step": contract.g_step,
            "surrender_penalty": contract.surrender_penalty,
            "fee_rate": contract.fee_rate,
        },
        "bs_params": {
            "r": bs.r,
            "sigma": bs.sigma,
            "mortality_rate": bs.mortality_rate,
        },
        "bounds": {
            "w_min": bounds.w_min,
            "w_max": bounds.w_max,
            "a_min": bounds.a_min,
            "a_max": bounds.a_max,
        },
        "grids": grid_reports,
        "finest_grid_shape_net_check": pinn_eval,
    }
    out_path = Path("results/submodularity_kill_test.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

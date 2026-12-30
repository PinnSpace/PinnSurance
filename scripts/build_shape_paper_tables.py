"""Generate and validate every reported number in docs/shape_preserving_fl_qvi_paper.tex.

Reads the metric JSON files, checks the promoted checkpoints against them, recomputes the
aggregates that can be recomputed, repeats a few small deterministic CPU calculations (see
``control_run``, ``closed_form``, ``surface`` and ``tail_paths``), and writes

    docs/generated_shape_paper_tables.tex     \\V{key} numbers and \\Tab{name} table bodies
    docs/figures/shape_paper_submodularity.pdf
    docs/figures/shape_paper_brackets.pdf
    docs/figures/shape_paper_refinement_ablation.pdf

    python scripts/build_shape_paper_tables.py [--check]

``--check`` writes nothing. It recomputes everything, compares the .tex file byte for byte, and
compares the hash of each figure's source data with the hash stored in the PDF metadata.
CPU only, two threads, about a minute.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import hashlib
import inspect
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from scipy.stats import gamma as gamma_law

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pinnsurance.models.fl_qvi_pinn import (  # noqa: E402
    _EXHAUSTED_TOL, _TAU_WEIGHT, FLBackwardQVIPINN, FLPeriodNet, _lm_solver,
)
from pinnsurance.models.fl_shape_net import FLShapePeriodNet, _puts  # noqa: E402
from pinnsurance.sim.paths import simulate_paths  # noqa: E402
from pinnsurance.solvers.fd_2d import FD2DSolver, _hermite_basis, _pchip_slopes_axis0  # noqa: E402
from pinnsurance.specs import (  # noqa: E402
    BlackScholesParams, DomainBounds, GMWBContract, HestonHWParams, MortalityParams, gompertz_mortality,
    surrender_payoff, withdrawal_cashflow,
)

DOCS = ROOT / "docs"
OUT = DOCS / "generated_shape_paper_tables.tex"
PAPER = DOCS / "shape_preserving_fl_qvi_paper.tex"
FIGDIR = DOCS / "figures"
CKPT = ROOT / "results" / "checkpoints"
SOURCES = {
    "fl": "results/fltorch_metrics.json",
    "v3": "results/v3_modules_metrics.json",
    "kill": "results/submodularity_kill_test.json",
    "adam": "results/metrics.json",
    "upg": "results/upgrades_metrics.json",
    "old": "results_exp_shape_v2/old_plain_backup.json",
    "oldv3": "results_exp_shape_v2/old_v3_modules_backup.json",
    "pilot": "results_exp_plain/plain_pilot_comparison.json",
    "pilotfl": "results_exp_plain/fltorch_metrics.json",
    "pre": "results_exp_paper/pre_fix_backup/fltorch_metrics.json",
    "abl": "results_exp_paper/controlled_ablation.json",
    "ref": "results_exp_paper/shape_dual_refinement.json",
    "s5": "results_exp_paper/robustness_seeds5.json",
    "reg": "results_exp_paper/robustness_regimes4d.json",
}
SEEDS = ("2026", "2027", "2028")
SEEDS5 = (*SEEDS, "2029", "2030")
DIMS = ("2d", "4d", "5d")
FORBIDDEN = (
    "breakthrough", "revolutionary", "production-ready", "state-of-the-art", "bulletproof",
    "provably valid", "certified bound", "certified interval", "certified gap",
    "groundbreaking", "dramatically", "unprecedented", "smashes", "crushes", "ironclad",
)
VALUES: dict[str, str] = {}
TABLES: dict[str, str] = {}
FIGS: dict[str, dict[str, Any]] = {}
D: dict[str, Any] = {}


class Audit:
    passed = 0
    failures: list[str] = []

    def check(self, ok: bool, msg: str) -> None:
        if ok:
            self.passed += 1
        else:
            self.failures.append(msg)

    def close(self, a: float, b: float, msg: str, tol: float = 1e-9) -> None:
        self.check(math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol, f"{msg}: {a} vs {b}")


A = Audit()


# ---------------------------------------------------------------- formatting

def f(x: float, n: int = 2) -> str:
    s = f"{x:.{n}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", r"\ensuremath{-}")


def sg(x: float, n: int = 2) -> str:
    s = f(x, n)
    return s if s.startswith(r"\ensuremath") or float(s) == 0 else r"\ensuremath{+}" + s


def sci(x: float, n: int = 1) -> str:
    if x == 0:
        return "0"
    m, e = f"{x:.{n}e}".split("e")
    return rf"\ensuremath{{{m}\times10^{{{int(e)}}}}}"


def below(x: float) -> str:
    """Smallest power of ten above ``x``, for round-off sized quantities."""
    return rf"\ensuremath{{10^{{{math.floor(math.log10(x)) + 1}}}}}"


def n0(x: float) -> str:
    return f"{int(x):,}".replace(",", "{,}")


def put(key: str, text: Any) -> None:
    assert key not in VALUES, key
    VALUES[key] = str(text)


def rows(lines: list[list[str]], gaps: tuple[int, ...] = ()) -> str:
    return "\n".join(
        " & ".join(x) + r" \\" + (r"\addlinespace[3pt]" if i in gaps else "") for i, x in enumerate(lines)
    )


def table(name: str, spec: str, head: str, body: str) -> None:
    TABLES[name] = f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}"


# ------------------------------------------------- architecture and training

def architecture() -> None:
    body, layerwise, trained = [], 0, 0
    for d in DIMS:
        dim, block = int(d[0]), D["fl"]["pinn" + d]
        cfg = block["per_seed"]["2026"]["config"]
        for s in SEEDS:
            c = block["per_seed"][s]["config"]
            A.check(c == cfg, f"{d}: seed {s} shares the configuration")
        A.check(
            cfg["arch"] == "shape_convex" and cfg["scaling"] == "identity" and cfg["w_no_arb"] == 0
            and cfg["w_term"] == 25 and cfg["reachable_fraction"] == 0.15 and cfg["refine_steps"] == 6
            and cfg["inception_fraction"] == 0.10, f"{d}: solver settings stated in the text")
        size = {}
        for last in (False, True):
            net = FLShapePeriodNet(
                dim, 0.9, 0.015, [0.0] * (dim + 1), [1.0] * (dim + 1), hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"], activation=cfg["activation"], use_put_baseline=last, bs_sigma=0.2)
            size[last] = sum(p.numel() for p in net.parameters())
            m, q, h = 8, 10, cfg["hidden_dim"]
            if dim == 2:
                hand = 1 if last else m + (m + 1) * q
            else:
                out = 3 * m + (dim == 5) + (0 if last else 1 + (m + 1) * q)
                hand = (dim - 1) * h + h + h * h + h + h * out + out
            A.check(size[last] == hand, f"{d}: parameter count formula, last={last}")
            n_rows = cfg["n_pde"] + cfg["n_term"] + 4 * cfg["n_bc"]
            choice = _lm_solver(net, n_rows, cfg["solver"])
            put(f"arch.{d}.solver.{'M' if last else 'k'}", "Woodbury" if choice == "woodbury" else "Cholesky")
            A.check((choice == "woodbury") == (n_rows < size[last]) and choice != "cg", f"{d}: linear solver")
        total = 9 * size[False] + size[True]
        for s in SEEDS:
            entry = block["per_seed"][s]
            path = CKPT / f"fl_pinn_{d}{'' if s == '2026' else '_s' + s}.pt"
            A.check(hashlib.sha256(path.read_bytes()).hexdigest() == entry["checkpoint_sha256"], f"{path.name}: sha256")
            model = FLBackwardQVIPINN.load(path, device="cpu")
            counts = {int(k): sum(p.numel() for p in v.parameters()) for k, v in model.period_nets.items()}
            A.check(model.arch == "shape_convex" and model.dtype == torch.float64, f"{path.name}: architecture, dtype")
            A.check(all(counts[k] == size[k == 10] for k in range(1, 11)), f"{path.name}: parameters per period")
            A.close(model.history["total_elapsed_sec"], entry["pinn_history"]["total_elapsed_sec"], f"{path.name}: time")
            A.close(model.price_at_inception(), entry["pinn_price"], f"{path.name}: price on CPU", 1e-9)
            for k, p in model.history["periods"].items():
                skipped = dim == 2 and int(k) == 10
                A.check(p["steps"] == 0 if skipped else p["jacobian"] == "layerwise", f"{path.name}: period {k}")
                trained += not skipped
                layerwise += p["jacobian"] == "layerwise"
        rwf = D["old"]["pinn" + d]["per_seed"]["2026"]["config"]
        net = FLPeriodNet(dim, 0.9, 0.015, [0.0] * (dim + 1), [1.0] * (dim + 1), arch="rwf_mlp",
                          hidden_dim=rwf["hidden_dim"], num_layers=rwf["num_layers"])
        A.check(rwf["arch"] == "rwf_mlp" and rwf["w_no_arb"] == 0.05, f"{d}: baseline configuration")
        rwf_total = 10 * sum(p.numel() for p in net.parameters())
        hidden = "none" if dim == 2 else rf"$2\times{cfg['hidden_dim']}$"
        body.append([dim_label(d), hidden, n0(size[False]), n0(size[True]), n0(total), n0(n_rows),
                     VALUES[f"arch.{d}.solver.k"], VALUES[f"arch.{d}.solver.M"] if dim > 2 else "not trained",
                     f"{cfg['first_period_steps']} / {cfg['warm_period_steps']}", n0(rwf_total)])
        for key, x in (("pk", size[False]), ("pM", size[True]), ("ptot", total), ("rows", n_rows), ("rwf", rwf_total)):
            put(f"arch.{d}.{key}", n0(x))
    A.check(layerwise == trained, "no layerwise fallback in any trained period")
    table("arch", "@{}llrrrrllrr@{}",
          r"& Hidden & $k<M$ & $k=M$ & Total & Rows & Solve, $k<M$ & Solve, $k=M$ & LM steps & \texttt{rwf\_mlp} total",
          rows(body))


def tail_jump(model: FLBackwardQVIPINN, seed: str) -> None:
    """Slope and factor derivatives of the actual 5D evaluator across w = w_max.

    Every state is evaluated on the side that belongs to its own period (tau = 0 with "minus",
    tau = dt with "plus"), and the stated slope is compared with secants of the values.
    """
    # Double precision from the start: rounded box limits would lie outside the box and be projected.
    axes = ((0, 1, 6), (0, 1, 6), (0.005, 0.25, 5), (-0.02, 0.12, 5), (0.001, 0.06, 6))
    grid = torch.cartesian_prod(*(torch.linspace(*x, dtype=torch.float64) for x in axes))
    box, drop, jump, greek = model.bounds, 0.0, 0.0, 0.0
    A.check(_EXHAUSTED_TOL == 1e-7, "exhaustion tolerance stated in the text")
    for k in range(1, 11):
        net = model.period_nets[str(k)]
        for side in ("minus", "plus"):
            rows = grid[grid[:, 0] < 1] if side == "minus" else grid[grid[:, 0] == 1]
            if k == 10:
                rows = rows[rows[:, 0] > 0]  # at maturity the evaluator is the payoff
            tau, a, v, r, mu = rows.unbind(1)
            t, edge = k - tau, torch.full_like(tau, box.w_max)
            with torch.no_grad():
                equity = net.equity_slope(tau, v, r, mu)
            inside = model.eval_value_and_greeks(t, edge, a, v, r, mu, side=side)
            above = model.eval_value_and_greeks(t, edge + 1, a, v, r, mu, side=side)
            A.check(bool((inside["delta"] - equity <= 1e-13).all()), f"5D s{seed} period {k}: no slope drop at w_max")
            A.close(float((above["delta"] - equity).abs().max()), 0.0, f"5D s{seed} period {k}: tail slope is E", 1e-13)
            value = [model.eval_value(t, edge + h, a, v, r, mu, side=side) for h in (-0.2, 0.0, 0.2, 0.4)]
            A.check(all(bool((x + z - 2 * y >= -1e-13).all()) for x, y, z in zip(value, value[1:], value[2:])),
                    f"5D s{seed} period {k}: convex across w_max")
            base = net.tail_slope(tau)
            A.check(bool((equity >= base).all() and (equity <= 1).all()), f"5D s{seed} period {k}: E in [B, 1]")
            drop = max(drop, float((inside["delta"] - equity).max()))
            jump = max(jump, float((equity - base).max()))
            # Factor derivatives above w_max contain (w - w_max) dE/dz: compare with differences.
            mid = (v > 0.01) & (v < 0.24) & (r > -0.01) & (r < 0.11) & (mu > 0.002) & (mu < 0.059)
            x = [t[mid], edge[mid] + 1, a[mid], v[mid], r[mid], mu[mid]]
            for col, (name, h) in enumerate((("vega_v", 1e-4), ("rho", 1e-4), ("mort_sens", 1e-5)), start=3):
                up, dn = list(x), list(x)
                up[col], dn[col] = x[col] + h, x[col] - h
                fd = (model.eval_value(*up, side=side) - model.eval_value(*dn, side=side)) / (2 * h)
                greek = max(greek, float((fd - above[name][mid]).abs().max()))
    A.check(greek < 1e-4, f"5D s{seed}: factor derivatives above w_max agree with differences: {greek}")
    # a strictly clamped factor has derivative zero, as the evaluator projects it onto the box
    out = model.eval_value_and_greeks(0.5, box.w_max + 1, 0.5, 0.3, 0.13, 0.07)
    A.check(all(float(out[n]) == 0 for n in ("vega_v", "rho", "mort_sens")), f"5D s{seed}: clamped factors")
    D.setdefault("drop", {})[seed] = drop
    D.setdefault("jump", {})[seed] = jump
    D.setdefault("greek", {})[seed] = greek


def dim_label(d: str) -> str:
    return d.upper()


# --------------------------------------------------------- submodularity test

class BaseGridFD(FD2DSolver):
    """FD2DSolver whose anniversary step never interpolates a smooth function across a kink in a.

    Withdrawals are restricted to those that leave the base on a grid node, plus gamma = w, for
    which the depleted continuation (piecewise linear in a) is interpolated linearly. Transport
    in tau and PCHIP interpolation in w are those of the parent class.
    """

    def _apply_impulse_control(self, V_plus):  # type: ignore[override]
        w, a, c = self.w_grid, self.a_grid, self.contract
        value = np.empty_like(V_plus)
        best = np.zeros_like(V_plus)
        slopes = _pchip_slopes_axis0(w, V_plus)
        surrender = surrender_payoff(w[:, None], a[None, :], c.g_step, c.surrender_penalty)
        for j, aj in enumerate(a):
            gamma = aj - a[: j + 1]
            i, h00, h10, h01, h11 = _hermite_basis(w, np.maximum(w[:, None] - gamma, 0.0))
            col = np.arange(j + 1)[None, :]
            total = (withdrawal_cashflow(gamma, c.g_step, c.surrender_penalty) + h00 * V_plus[i, col]
                     + h10 * slopes[i, col] + h01 * V_plus[i + 1, col] + h11 * slopes[i + 1, col])
            pick = total.argmax(1)
            value[:, j], best[:, j] = total.max(1), gamma[pick]
            take = np.minimum(w, aj)
            deplete = np.where(w <= aj, withdrawal_cashflow(take, c.g_step, c.surrender_penalty)
                               + np.interp(aj - take, a, V_plus[0]), -np.inf)
            best[:, j] = np.where(deplete > value[:, j], take, best[:, j])
            value[:, j] = np.maximum(value[:, j], deplete)
        return np.maximum(value, surrender), best, np.zeros(V_plus.shape, dtype=np.int8)


def control_run() -> list[float]:
    """Repeat the three grids with :class:`BaseGridFD` and return max positive rectangles in bps."""
    worst, shift = [], []
    for g in D["kill"]["grids"]:
        n_w, n_a, n_tau = g["grid"]
        fd = BaseGridFD(GMWBContract(), BlackScholesParams(), DomainBounds(), n_w=n_w, n_a=n_a, n_tau=n_tau).solve()
        top = 0.0
        for k in range(1, 11):
            for V in np.asarray(fd.V_grids[k]):
                dw = V[1:] - V[:-1]
                top = max(top, float((dw[:, 1:] - dw[:, :-1]).max()))
        worst.append(1e4 * top)
        shift.append(1e4 * abs(fd.price_at_inception() - g["fd_inception_price"]))
        del fd
    A.check(max(worst) < 1e-8, f"control run has no positive rectangle above round-off: {worst}")
    A.check(max(shift) < 1e-3, f"control run reproduces the inception price: {shift}")
    return [*worst, max(shift)]


def closed_form() -> tuple[int, float]:
    """Rectangles at the stored period-9 hotspots from the closed-form period-10 value.

    At the ninth anniversary the continuation is a Black-Scholes price, so the Bellman value at the
    corners of a stored cell needs no grid. Returns the number of cells and the largest rectangle.
    """
    c, p = GMWBContract(), BlackScholesParams()

    def pay(x):
        return withdrawal_cashflow(x, c.g_step, c.surrender_penalty)

    def cont(w, a):
        strike, live = pay(a), (w > 0) & (pay(a) > 0)
        ws, ks = np.where(live, w, 1.0), np.where(live, strike, 1.0)
        d1 = (np.log(ws / ks) + p.r - c.fee_rate) / p.sigma + 0.5 * p.sigma
        fwd, disc = math.exp(-c.fee_rate), math.exp(-p.r)
        put_ = ks * disc * ndtr(p.sigma - d1) - ws * fwd * ndtr(-d1)
        return w * fwd + np.where(live, put_, np.maximum(strike * disc - w * fwd, 0.0))

    def bellman(w, a):
        def q(g):
            return pay(g) + cont(np.maximum(w - g, 0.0), a - g)
        kinks = [x for x in (0.0, c.g_step, w, a, a - c.g_step) if 0 <= x <= a]
        g = np.unique(np.concatenate([np.linspace(0, a, 4001), kinks]))
        v = q(g)
        top = float(v.max())
        for i in np.argsort(v)[-3:]:
            res = minimize_scalar(lambda x: -q(x), bounds=(g[max(i - 1, 0)], g[min(i + 1, len(g) - 1)]),
                                  method="bounded", options={"xatol": 1e-13})
            top = max(top, -float(res.fun))
        return max(top, float(surrender_payoff(w, a, c.g_step, c.surrender_penalty)))

    worst, cells = 0.0, 0
    for g in D["kill"]["grids"]:
        da = 1.0 / (g["grid"][1] - 1)
        for group in g["slice_groups"].values():
            hs = group["cellwise_rect"]["hotspot_rect"]
            if hs["period_k"] != 9:
                continue
            dw = hs["rect_raw"] / hs["v_wa_cell"] / da
            w0, w1, a0, a1 = hs["w"] - dw / 2, hs["w"] + dw / 2, hs["a"] - da / 2, hs["a"] + da / 2
            rect = bellman(w1, a1) - bellman(w1, a0) - bellman(w0, a1) + bellman(w0, a0)
            worst, cells = max(worst, 1e4 * rect), cells + 1
    A.check(cells == 4 and worst < 1e-8, f"closed-form rectangles at period 9: {cells} cells, {worst} bps")
    return cells, worst


def submodularity() -> None:
    grids = D["kill"]["grids"]
    *control, shift = control_run()
    control = [max(x, 1.01e-10) for x in control]  # round-off: report one power of ten for all grids
    put("ctl.max", below(max(control)))
    put("ctl.shift", below(shift))
    cells, worst = closed_form()
    put("cf.cells", {4: "four"}[cells])
    put("cf.max", below(max(worst, 1e-10)))
    body = []
    groups = {"interior_tau_gt_0": (r"$\tau>0$", "int"), "all_slices_including_tau0": ("all", "all")}
    fig: dict[str, Any] = {"n_w": [g["grid"][0] for g in grids], "control": control}
    for name, (label, key) in groups.items():
        rects, dens = [], []
        for i, g in enumerate(grids):
            x = g["slice_groups"][name]["cellwise_rect"]
            hs = x["hotspot_rect"]
            A.close(x["frac_gt_1e-4"], x["n_gt_1e-4"] / x["n_total"], "kill-test fraction")
            A.close(x["pos_to_neg_ratio"], x["max_v_wa"] / -x["min_v_wa"], "kill-test ratio")
            A.close(x["max_positive_rect_bps"], 1e4 * hs["rect_raw"], "kill-test rectangle")
            rects.append(x["max_positive_rect_bps"])
            dens.append(x["max_v_wa"])
            grid = r"\ensuremath{\times}".join(map(str, g["grid"]))
            body.append([label if i == 0 else "", grid, f(x["max_positive_rect_bps"], 3),
                         f(100 * x["frac_gt_1e-4"], 4), f(x["max_v_wa"], 3), sci(x["pos_to_neg_ratio"]),
                         f"{hs['period_k']}", f"({f(hs['w'], 3)}, {f(hs['a'], 3)})", sg(hs["a"] - hs["w"], 3),
                         rf"$<${below(control[i])}"])
            put(f"kill.{key}.rect.{i}", f(rects[-1], 3))
            put(f"kill.{key}.vwa.{i}", f(dens[-1], 3))
            put(f"kill.{key}.frac.{i}", f(100 * x["frac_gt_1e-4"], 4))
        put(f"kill.{key}.factor", f(rects[1] / rects[2], 1))
        fig[key] = {"rect": rects, "vwa": dens}
        A.check(rects[0] > rects[1] > rects[2], f"{name}: rectangle defect shrinks on refinement")
    A.check(fig["all"]["vwa"][0] < fig["all"]["vwa"][1] < fig["all"]["vwa"][2], "max V_wa grows at tau=0")
    for i in (1, 2):
        for name in groups:
            hs = grids[i]["slice_groups"][name]["cellwise_rect"]["hotspot_rect"]
            A.check(hs["period_k"] == 9 and abs(hs["a"] - hs["w"] - 0.1) < 0.005, "finer hotspots sit near a - w = G")
    coarse = grids[0]["slice_groups"]["all_slices_including_tau0"]["cellwise_rect"]["hotspot_rect"]
    A.check(coarse["period_k"] == 1 and coarse["a"] < coarse["w"], "coarse hotspot is elsewhere, in period 1")
    fig["offset"] = []
    for k in (7, 8, 9):
        hs = grids[2]["per_period"][str(k)]["interior_tau_gt_0"]["cellwise_rect"]["hotspot_v_wa"]
        off = hs["a"] - hs["w"]
        A.check(abs(off - (10 - k) * 0.1) < 0.005, f"period {k} hotspot sits near a - w = (M-k) G")
        put(f"kill.off.{k}", f(off, 3))
        fig["offset"].append([k, off])
    quiet = [k for k, x in grids[2]["per_period"].items()
             if x["interior_tau_gt_0"]["cellwise_rect"]["max_v_wa"] < 1e-6]
    A.check(quiet == ["3", "4", "5", "6", "10"], "periods without positive density above 1e-6")
    put("kill.finest", r"\ensuremath{" + r"\times".join(map(str, grids[2]["grid"])) + "}")
    put("kill.ncells", f(grids[2]["slice_groups"]["all_slices_including_tau0"]["cellwise_rect"]["n_total"] / 1e6, 0))
    FIGS["submodularity"] = fig
    table("kill", "@{}llrrrrrrrr@{}",
          r"$\tau$ & Grid $(n_w,n_a,n_\tau)$ & \shortstack[r]{Max.\ rect.\\(bps)} & \shortstack[r]{Cells\\$>\!10^{-4}$ (\%)}"
          r" & \shortstack[r]{Max.\\$V_{wa}$} & \shortstack[r]{Pos./neg.\\ratio} & $k$ & Hotspot $(w,a)$ & $a-w$"
          r" & \shortstack[r]{Control\\(bps)}", rows(body, (2,)))

    # promoted 2D network against the finest grid
    s = D["kill"]["finest_grid_shape_net_check"]
    A.check(s["reference_grid"] == "641x201x160" and s["t0_inception_pinn"] == D["fl"]["pinn2d"]["pinn_price"],
            "hotspot check used the promoted 2D price")
    put("net.t0", sg(s["t0_inception_signed_err_bps"]))
    surf = s["surface_51x31_t0"]
    for key in ("median", "mean", "max"):
        put(f"net.{key}", f(surf[f"{key}_abs_err_bps"]))
    put("net.maxat", f"({f(surf['max_abs_err_at']['w'])}, {f(surf['max_abs_err_at']['a'])})")
    hot = [x["abs_err_bps"] for x in s["hotspots"].values()]
    A.check(len(hot) == 6, "six global hotspots")
    put("net.hotmin", f(min(hot)))
    put("net.hotmax", f(max(hot)))
    per = {x["period_k"]: x["abs_err_bps"] for x in s["per_period_interior_positive_hotspots"]}
    A.check(max(per.values()) < surf["max_abs_err_bps"], "hotspot errors are below the surface maximum")
    put("net.permax", f(max(per.values())))
    put("net.per9", f(per[9]))


# --------------------------------------------------------------- benchmark

def failing(audit: dict[str, Any], msg: str) -> int:
    """Recount the failing slices of one stored audit."""
    checks = audit["slices"] + audit["anniversary_checks"]
    bad = sum(not c["passed_strict"] for c in checks)
    A.check(len(audit["slices"]) == 100 and len(audit["anniversary_checks"]) == 18, f"{msg}: 118 slices")
    A.check(bad == audit["summary"]["n_slices_failing_strict"], f"{msg}: failing slices")
    A.check(audit["n_points"] == 4096 if "n_points" in audit else True, f"{msg}: points per slice")
    return bad


def hardware(manifest: dict[str, Any], msg: str) -> None:
    A.check("i7-9700K" in manifest["cpu_model"] and "3.60GHz" in manifest["cpu_model"]
            and manifest["gpu_name"] == "NVIDIA GeForce RTX 2080" and manifest["omp_threads"] == 4
            and manifest["device"] == "cuda", f"{msg}: recorded hardware")


def trained_here(entry: dict[str, Any], msg: str) -> None:
    """The stored time belongs to a double precision training run on the recorded machine."""
    t = entry["training"]
    hardware(t["runtime_device"], msg)
    A.check(t["source"] == "trained" and t["job_config"]["dtype"] == "float64", f"{msg}: trained here in FP64")
    A.check(t["jacobian_fallbacks"] == 0, f"{msg}: no Jacobian fallback")
    A.close(t["train_elapsed_sec"], entry["train_elapsed_sec"], f"{msg}: training time")


def own_bracket(entry: dict[str, Any], key: str, n_outer: int, grid: tuple[int, int], msg: str) -> dict[str, Any]:
    d, o = entry[key], entry["oos"]
    g = d["bracket_vs_own_oos"]
    A.check((d["n_outer"], d["n_w"], d["n_a"], d["n_gamma"]) == (n_outer, *grid, 81), f"{msg}: dual settings")
    A.check(d["nonfinite_greek_count"] == 0 and o["n_paths"] == 60000, f"{msg}: samples")
    A.close(g["lower_bound"], o["price"], f"{msg}: lower endpoint")
    A.close(g["mean_gap_bps"], 1e4 * (d["upper_bound"] - o["price"]), f"{msg}: gap", 1e-7)
    A.close(g["gap_se_bps"], 1e4 * math.hypot(d["std_err"], o["std_err"]), f"{msg}: gap SE", 1e-7)
    return g


def benchmark() -> None:
    main, brackets = [], {}
    for d in DIMS:
        new, old = D["fl"]["pinn" + d], D["old"]["pinn" + d]
        rerun = D["abl"]["hardware_rwf"][d]
        adam = D["adam"][{"2d": "stage1", "4d": "stage2a", "5d": "stage2b"}[d]]
        dual = {"new": D["fl"]["dual_fl"][d], "old": D["old"]["dual_fl"][d], "adam": D["upg"]["dual"][d],
                "pilot": D["pilotfl"]["dual_fl"][d]}
        fails: dict[str, list[int]] = {}
        for name, x in {"new": D["v3"], "old": D["oldv3"]}.items():
            sweep = x["sr26_2_multi_period"]
            A.check(sweep["n_points"] == 4096, "audit size")
            fails[name] = []
            for s, m in zip(SEEDS, sweep["models"][d].values()):
                fails[name].append(failing(m, f"{name} {d} s{s}"))
                A.check(m["passed_pde_residual"] and m["pde_rms_max"] == 5e-3, f"{name} {d} s{s}: residual gate")
                A.check(m["passed_all_gates"] == (name == "new"), f"{name} {d} s{s}: gate")
        A.check(fails["new"] == [0, 0, 0] and min(fails["old"]) >= 108, f"{d}: audit counts")
        D.setdefault("oldfails", []).extend(fails["old"])
        sd, inside = {}, {}
        for name, block in (("new", new), ("old", old)):
            prices = [block["per_seed"][s]["pinn_price"] for s in SEEDS]
            sd[name] = 1e4 * statistics.stdev(prices)
            A.close(sd[name], 1e4 * block["multi_seed_summary"]["pinn_price"]["std"], f"{name} {d}: seed SD", 1e-7)
            g = dual[name]
            lo, hi = g["lower_bound"] - 1.96 * g["lower_se"], g["upper_bound"] + 1.96 * g["upper_se"]
            A.close(lo, g["ci95_interval"][0], f"{name} {d}: lower limit")
            A.close(hi, g["ci95_interval"][1], f"{name} {d}: upper limit")
            A.close(1e4 * (g["upper_bound"] - g["lower_bound"]), g["mean_gap_bps"], f"{name} {d}: gap", 1e-7)
            oos = block["per_seed"]["2026"]["oos"]["pinn"]
            A.close(oos["price"], g["lower_bound"], f"{name} {d}: lower endpoint is the seed-2026 policy value")
            A.close((oos["raw_std_err"] / oos["std_err"]) ** 2, oos["variance_reduction_factor"],
                    f"{name} {d}: variance reduction", 1e-3 * oos["variance_reduction_factor"])
            A.check(oos["n_paths"] == 60000 and g["n_outer"] == 256 and g["method_used"] == "ito", f"{name} {d}: samples")
            inside[name] = [lo <= p <= hi for p in prices]
            put(f"{name}.{d}.sd", f(sd[name]))
            put(f"{name}.{d}.gap", f(g["mean_gap_bps"], 1))
            if name == "old":
                brackets[d] = {name: {"lo": lo, "hi": hi, "lower": g["lower_bound"], "upper": g["upper_bound"],
                                      "prices": prices, "inside": inside[name]}}
        A.check(inside["new"] == [True] * 3 and inside["old"] == [True, True, False], f"{d}: seed inclusion")
        put(f"sdratio.{d}", f(sd["old"] / sd["new"], 1))

        # the archived baseline configuration, trained again with the hardware on record
        msg = f"{d} rwf rerun"
        trained_here(rerun, msg)
        A.check(rerun["historical_config_check"].startswith("matches results_exp_shape_v2/old_plain_backup"), msg)
        A.check(rerun["seed"] == 2026 and rerun["config"]["w_no_arb"] == 0.05, f"{msg}: configuration")
        g64 = own_bracket(rerun, "dual_screening", 64, (101, 51), msg)
        rr_fail = failing(rerun["shape_audit"], msg)
        shift = 1e4 * (rerun["pinn_price"] - old["per_seed"]["2026"]["pinn_price"])
        D.setdefault("rerun_shift", []).append(abs(shift))

        P = D["pilotfl"]["pinn" + d]["per_seed"]["2026"]
        ps = D["pilot"][f"{d}_s2026"]["new_pilot"]["summary"]
        A.check(ps["delta"]["n_checks"] == 512 * 136, "pilot audit used 512 points per slice")
        for label, name, e in (("Adam", "adam", None), (r"\texttt{rwf\_mlp}, archived", "old", old["per_seed"]["2026"]),
                               (r"\texttt{rwf\_mlp}, rerun", "rerun", rerun),
                               ("soft-penalty pilot", "pilot", P), ("shape net", "new", new["per_seed"]["2026"])):
            src = adam if e is None else e
            if name == "rerun":
                h, oos, g = {**e, "total_elapsed_sec": e["train_elapsed_sec"]}, e["oos"], g64
            else:
                h, oos, g = src["pinn_history"], src["oos"]["pinn"], dual[name]
            fail = {"adam": "--", "old": str(fails["old"][0]), "new": "0", "rerun": str(rr_fail),
                    "pilot": f"{ps['n_slices_failing_strict']}$^\\dagger$"}[name]
            vrf = oos.get("variance_reduction_factor")
            mark = {"adam": "$^\\ddagger$", "rerun": "$^\\S$"}.get(name, "")
            gap = g["mean_gap_bps"] if name == "rerun" else g["mid_gap_bps"]
            main.append([dim_label(d) if name == "adam" else "", label, f(src["pinn_price"], 5),
                         f(sd[name]) if name in sd else "--", sci(h["mean_pde_rmse"]), sci(h["max_pde_rmse"]),
                         f"{f(oos['price'], 5)} ({f(1e4 * oos['std_err'], 1)})", "--" if vrf is None else f(vrf, 1),
                         f(gap, 1) + mark, f(g["gap_bps"], 1), fail, f(h["total_elapsed_sec"], 0)])
            put(f"{name}.{d}.time", f(h["total_elapsed_sec"], 0))
            put(f"{name}.{d}.pde", sci(h["mean_pde_rmse"]))
        lo, hi = dual["pilot"]["ci95_interval"]
        D.setdefault("pilot_in", []).append(lo <= P["pinn_price"] <= hi)
        ratio = new["per_seed"]["2026"]["pinn_history"]["total_elapsed_sec"] / rerun["train_elapsed_sec"]
        put(f"speed.{d}", f(ratio, 2))
        A.check({"2d": 0.5 < ratio < 0.6, "4d": 0.95 < ratio < 1.05, "5d": 1.8 < ratio < 2.0}[d], f"{d}: runtime statement")
        A.check(new["per_seed"]["2026"]["pinn_history"]["total_elapsed_sec"] > adam["pinn_history"]["total_elapsed_sec"],
                f"{d}: slower than Adam")
    # The metric files do not store the grid of the standard brackets, only the benchmark preset does.
    preset = (ROOT / "scripts" / "run_fltorch_benchmarks.py").read_text(encoding="utf-8")
    A.check(re.search(r'"dual_fl": \{\s+"n_outer": 256,[^}]*"n_w": 51,\s+"n_a": 21,', preset) is not None, "standard dual grid")
    A.check(D["fl"]["run_manifest"]["gpu_name"] == "NVIDIA GeForce RTX 2080", "GPU of the promoted runs")
    A.check(D["adam"]["meta"]["device"] == D["pilotfl"]["meta"]["device"] == "cuda", "Adam and pilot ran on a GPU")
    A.check(D["pilot_in"] == [True, False, False], "pilot prices against their own brackets")
    put("rerun.shiftmin", f(min(D["rerun_shift"]), 1))
    put("rerun.shiftmax", f(max(D["rerun_shift"]), 1))
    A.check(max(D["rerun_shift"]) == D["rerun_shift"][1], "largest rerun shift is in 4D")
    put("inc.old", sum(sum(x["old"]["inside"]) for x in brackets.values()))
    put("aud.oldmin", min(D["oldfails"]))
    put("aud.oldmax", max(D["oldfails"]))
    old_g = [m["summary"]["gamma"]["worst_value"] for x in D["oldv3"]["sr26_2_multi_period"]["models"].values()
             for m in x.values()]
    put("aud.oldgamma", f(min(old_g), 1))
    D["brackets"] = brackets
    table("main", "@{}llrrrrrrrrrr@{}",
          r"& Method & Price & \shortstack[r]{Seed SD\\(bps)} & \shortstack[r]{PDE RMS\\mean} & \shortstack[r]{PDE RMS\\max}"
          r" & \shortstack[r]{OOS value\\(SE, bps)} & \shortstack[r]{CV\\factor} & \shortstack[r]{Est.\ gap\\(bps)}"
          r" & \shortstack[r]{CI95\\width} & \shortstack[r]{Failing\\slices} & \shortstack[r]{Train\\(s)}",
          rows(main, (4, 9)))


# ----------------------------------------------- 4D ablation on one machine

ARMS = (
    ("rwf_47x3_nopen", r"\texttt{rwf} $47\times3$, no penalty"), ("rwf_48x3_nopen", r"\texttt{rwf} $48\times3$, no penalty"),
    ("rwf_48x3_pen005", r"\texttt{rwf} $48\times3$, penalty"), ("shape_s8_a10", "shape $(8,10)$, default"),
    ("shape_s4_a10", "shape $(4,10)$"), ("shape_s12_a10", "shape $(12,10)$"),
    ("shape_s8_a6", "shape $(8,6)$"), ("shape_s8_a14", "shape $(8,14)$"),
)


def ablation() -> None:
    arms, body = D["abl"]["ablation4d"], []
    A.check(set(arms) == {k for k, _ in ARMS}, "eight ablation arms")
    hardware(D["abl"]["manifest"], "ablation manifest")
    put("hw.threads", D["abl"]["manifest"]["omp_threads"])
    budget = ("n_pde", "n_term", "n_bc", "first_period_steps", "warm_period_steps", "scaling", "w_term",
              "inception_fraction", "reachable_fraction", "refine_steps", "n_gamma")
    for key, label in ARMS:
        x = arms[key]
        trained_here(x, key)
        own_bracket(x, "dual_screening", 64, (101, 51), key)
        fail = failing(x["shape_audit"], key)
        A.check(fail == (0 if key.startswith("shape") else 118), f"{key}: audit")
        A.check(x["shape_audit"]["summary"]["n_slices_failing_pde"] == 0, f"{key}: residual gate")
        A.check(all(x["config"][b] == arms["shape_s8_a10"]["config"][b] for b in budget), f"{key}: common budget")
        A.check(x["oos"]["seed"] == arms["shape_s8_a10"]["oos"]["seed"], f"{key}: common simulation seed")
        A.check(x["params_total"] == 9 * x["params_k"] + x["params_M"], f"{key}: parameter total")
        s = {"cholesky": "C", "woodbury": "W"}
        body.append([label, f"{n0(x['params_k'])} / {n0(x['params_M'])} / {n0(x['params_total'])}", n0(x["rows"]),
                     f"{s[x['solver_k']]} / {s[x['solver_M']]}", sci(x["mean_pde_rmse"], 2),
                     f"{f(x['oos']['price'], 5)} ({f(1e4 * x['oos']['std_err'], 1)})",
                     rf"{f(x['dual_screening']['upper_bound'], 5)} $\pm$ {f(1e4 * x['dual_screening']['std_err'], 1)}",
                     str(fail), f(x["train_elapsed_sec"], 1)])
    a, b = arms["shape_s8_a10"], arms["rwf_47x3_nopen"]
    A.check(a["solver_k"] == b["solver_k"] == "cholesky" and a["rows"] == b["rows"] and b["config"]["w_no_arb"] == 0,
            "matched control")
    A.close(a["pinn_price"], D["fl"]["pinn4d"]["pinn_price"], "shape net rerun reproduces the promoted price", 1e-12)
    put("abl.pk.shape", n0(a["params_k"]))
    put("abl.pk.rwf", n0(b["params_k"]))
    put("abl.rows", n0(a["rows"]))
    put("abl.pde", f(b["mean_pde_rmse"] / a["mean_pde_rmse"], 1))
    put("abl.oos", f(1e4 * (a["oos"]["price"] - b["oos"]["price"]), 1))
    put("abl.oosse", f(1e4 * math.hypot(a["oos"]["std_err"], b["oos"]["std_err"]), 1))
    put("abl.time", f(a["train_elapsed_sec"] / b["train_elapsed_sec"], 1))
    put("abl.tshape", f(a["train_elapsed_sec"], 1))
    put("abl.trwf", f(b["train_elapsed_sec"], 1))
    put("abl.s4", f(arms["shape_s4_a10"]["mean_pde_rmse"] / a["mean_pde_rmse"], 1))
    put("abl.s4ub", f(1e4 * (arms["shape_s4_a10"]["dual_screening"]["upper_bound"] - a["dual_screening"]["upper_bound"]), 1))
    rest = [arms[k] for k in ("shape_s8_a10", "shape_s12_a10", "shape_s8_a6", "shape_s8_a14")]
    ub = [1e4 * x["dual_screening"]["upper_bound"] for x in rest]
    put("abl.ubspread", f(max(ub) - min(ub), 1))
    pde = [x["mean_pde_rmse"] for x in rest]
    put("abl.pdelo", sci(min(pde)))
    put("abl.pdehi", sci(max(pde)))
    tm = [arms[k]["train_elapsed_sec"] for k, _ in ARMS[3:]]
    put("abl.tlo", f(min(tm), 0))
    put("abl.thi", f(max(tm), 0))
    put("abl.term", sci(a["mean_term_rmse"]))
    put("abl.term4", sci(arms["shape_s4_a10"]["mean_term_rmse"]))
    put("abl.term12", sci(arms["shape_s12_a10"]["mean_term_rmse"]))
    table("ablation", "@{}lrrlrrrrr@{}",
          r"Arm & \shortstack[r]{Parameters\\$k<M$ / $k=M$ / total} & Rows & Solve & PDE RMS & \shortstack[r]{OOS value\\(SE, bps)}"
          r" & \shortstack[r]{$\widehat U_{64}\pm\SE$\\(SE in bps)} & \shortstack[r]{Failing\\slices} & \shortstack[r]{Train\\(s)}",
          rows(body, (2, 3)))
    FIGS.setdefault("refinement_ablation", {})["basis"] = {
        k: [arms[k]["mean_pde_rmse"], arms[k]["dual_screening"]["upper_bound"], arms[k]["dual_screening"]["std_err"]]
        for k, _ in ARMS if k in ("rwf_47x3_nopen",) or k.startswith("shape")}


# --------------------------------------------- refinement of the upper estimate

LADDER = ("51x21", "65x31", "101x51", "161x81")


def refinement() -> None:
    R, ladder, cols, memory = D["ref"]["dimensions"], {}, {}, []
    hardware(D["ref"]["manifest"], "refinement manifest")

    def pairs(d: str, tag: str) -> np.ndarray:
        """Antithetic pair averages in bps from the stored pathwise values, checked against the JSON."""
        run = R[d]["runs"][tag]
        p = np.load(ROOT / "results_exp_paper" / "dual_pathwise" / f"{d}_{tag}.npy")
        half = len(p) // 2
        u = 0.5 * (p[:half] + p[half:])
        A.close(float(p.mean()), run["upper_bound"], f"{d} {tag}: mean", 1e-12)
        A.close(float(u.std(ddof=1)) / math.sqrt(half), run["std_err"], f"{d} {tag}: SE", 1e-12)
        A.check(len(p) == run["n_outer"] and run["nonfinite_greek_count"] == 0 and run["oom_retries"] == 0, f"{d} {tag}: run")
        return 1e4 * u

    def diff(b: np.ndarray, a: np.ndarray) -> tuple[float, float]:
        x = b - a
        return float(x.mean()), float(x.std(ddof=1)) / math.sqrt(len(x))

    def same(got: tuple[float, float], stored: dict[str, Any], msg: str) -> tuple[float, float]:
        A.close(got[0], stored["mean_diff_bps"], msg, 1e-7)
        A.close(got[1], stored["se_diff_bps"], msg + " SE", 1e-7)
        return got

    for d in DIMS:
        x, dim = R[d], d[0]
        A.close(x["pinn_price"], D["fl"]["pinn" + d]["pinn_price"], f"refinement {d}: promoted price", 1e-12)
        A.check(x["checkpoint_sha256"] == D["fl"]["pinn" + d]["checkpoint_sha256"], f"refinement {d}: promoted checkpoint")
        memory += [r["memory"]["peak_reserved_mib"] for r in x["runs"].values()]
        tag = lambda g, act=81, sub=24, n=64, seed=41000, res="": f"{g}_g{act}_s{sub}_n{n}_seed{seed + int(dim)}{res}"  # noqa: E731
        u = {g: pairs(d, tag(g)) for g in LADDER}
        steps = [same(diff(u[b], u[a]), x["grid_ladder"]["paired_diffs"][f"{b}_minus_{a}"], f"{d} {b}-{a}")
                 for a, b in zip(LADDER, LADDER[1:])]
        c161, c201 = pairs(d, tag("161x81", n=32, seed=43000)), pairs(d, tag("201x101", n=32, seed=43000))
        steps.append(same(diff(c201, c161), x["finest_grid_check"]["paired_diffs"]["201x101_minus_161x81"], f"{d} finest"))
        A.check(len(u["51x21"]) == 32 and len(c161) == 16, f"{d}: pairs")
        act, res = [], []
        for g in ("51x21", "101x51"):
            q = x["action_and_interpolation"][g]["paired_diffs"]
            act.append(same(diff(u[g], pairs(d, tag(g, act=41))), q["g81_minus_g41"], f"{d} {g} actions"))
            ru = pairs(d, tag(g, res="_residual"))
            res.append(same(diff(ru, u[g]), q["residual_minus_direct"], f"{d} {g} residual"))
            ladder.setdefault(d, {})["res" + g] = diff(ru, u["161x81"])
        fine = pairs(d, tag("101x51", sub=48, seed=42000))
        sub = (float(fine.mean() - u["101x51"].mean()),
               math.hypot(1e4 * x["runs"][tag("101x51", sub=48, seed=42000)]["std_err"], 1e4 * x["runs"][tag("101x51")]["std_err"]))
        A.close(sub[0], x["substep_comparison"]["mean_diff_bps"], f"{d} substeps", 1e-7)
        A.close(sub[1], x["substep_comparison"]["unpaired_se_diff_bps"], f"{d} substeps SE", 1e-7)
        A.check(abs(sub[0]) < 1.96 * sub[1], f"{d}: substep shift is not resolved")
        for g in LADDER[:3]:
            ladder[d][g] = diff(u[g], u["161x81"])
        ladder[d]["201x101"] = steps[3]

        b = x["final_bracket"]
        grid = "161x81" if d != "5d" else "101x51"
        A.check(x["selected_grid"] == [int(v) for v in grid.split("x")], f"{d}: selected grid")
        A.check(b["upper_run"]["n_outer"] == 512 and b["lower_n_paths"] == 600000, f"{d}: final samples")
        pairs(d, tag(grid, n=512, seed=51000))
        lo, hi = b["lower_bound"] - 1.96 * b["lower_se"], b["upper_bound"] + 1.96 * b["upper_se"]
        A.close(lo, b["ci95_interval"][0], f"{d}: refined lower limit")
        A.close(hi, b["ci95_interval"][1], f"{d}: refined upper limit")
        gap, gse = 1e4 * (b["upper_bound"] - b["lower_bound"]), 1e4 * math.hypot(b["lower_se"], b["upper_se"])
        A.close(gap, b["mean_gap_bps"], f"{d}: refined gap", 1e-7)
        A.close(gse, b["gap_se_bps"], f"{d}: refined gap SE", 1e-7)
        prices = [D["s5"]["dimensions"][d]["per_seed"][s]["pinn_price"] for s in SEEDS5]
        D["brackets"][d]["new"] = {"lo": lo, "hi": hi, "lower": b["lower_bound"], "upper": b["upper_bound"],
                                   "prices": prices, "inside": [lo <= p <= hi for p in prices]}
        # change expected from one more refinement of the grid that was used
        last = steps[3] if d != "5d" else steps[2]
        tail = abs(last[0]) + 1.96 * last[1]
        A.check(tail < 0.3, f"{d}: next refinement below 0.3 bps")
        put(f"ref.{d}.next", f(tail))
        put(f"ref.{d}.gap", f(gap))
        put(f"ref.{d}.gapse", f(gse))
        put(f"ref.{d}.gapz", f(gap / gse, 1))
        put(f"ref.{d}.width", f(1e4 * (hi - lo)))
        put(f"ref.{d}.finest", sg(steps[3][0], 3))
        put(f"ref.{d}.finestse", f(steps[3][1], 3))
        put(f"ref.{d}.res", sg(res[0][0]))
        put(f"ref.{d}.resfine", sg(res[1][0]))
        put(f"ref.{d}.sub", sg(sub[0]))
        put(f"ref.{d}.subse", f(sub[1]))
        put(f"ref.{d}.total", sg(diff(u["161x81"], u["51x21"])[0], 1))
        put(f"ref.{d}.actfine", f(act[1][0]))
        o = x["final_lower_bound"]
        put(f"ref.{d}.pinnlb", sg(1e4 * (x["pinn_price"] - o["price"])))
        cell = lambda v, n=2: f"{sg(v[0], n)} ({f(v[1], n)})"  # noqa: E731
        cols[d] = [*(cell(s) for s in steps[:3]), cell(steps[3], 3), cell(act[0]), cell(act[1]), cell(res[0]), cell(res[1]), cell(sub),
                   "$" + grid.replace("x", r"\times") + "$", f"{f(b['lower_bound'], 6)} ({f(1e4 * b['lower_se'])})",
                   f"{f(b['upper_bound'], 6)} ({f(1e4 * b['upper_se'])})", f"{f(gap)} ({f(gse)})", f(1e4 * (hi - lo)), f(tail)]
    fd = D["kill"]["grids"][2]["fd_inception_price"]
    n2 = D["brackets"]["2d"]["new"]
    A.check(n2["lo"] < fd < n2["hi"], "finest FD price lies in the refined 2D interval")
    put("ref.2d.ubfd", f(1e4 * (n2["upper"] - fd)))
    put("ref.vram", f(max(memory) / 1024, 1))
    t = lambda s: "$" + s.replace("x", r"\times") + "$"  # noqa: E731
    names = [*(rf"Grid {t(b)} vs {t(a)}" for a, b in zip(LADDER, LADDER[1:])), rf"Grid {t('201x101')} vs {t('161x81')}$^\ast$",
             rf"Actions 81 vs 41, {t('51x21')}", rf"Actions 81 vs 41, {t('101x51')}",
             rf"Residual vs direct interpolation, {t('51x21')}", rf"Residual vs direct interpolation, {t('101x51')}",
             rf"Substeps 48 vs 24, {t('101x51')} (unpaired)", "Grid of the refined bracket", r"$\widehat L$", r"$\widehat U$",
             r"Estimated gap $\widehat U-\widehat L$", "CI95 width", r"Next grid step, $|{\rm shift}|+1.96\,\SE$"]
    table("refine", "@{}lrrr@{}", "Quantity (bps, SE in parentheses) & 2D & 4D & 5D",
          rows([[n, *(cols[d][i] for d in DIMS)] for i, n in enumerate(names)], (3, 5, 7, 8)))
    FIGS.setdefault("refinement_ablation", {})["ladder"] = ladder
    FIGS["brackets"] = {"dims": D["brackets"], "fd": fd}


# ------------------------------------------------------------------ five seeds

def seeds() -> None:
    body, n_std, n_ref, n_pass, worst, pde, modes = [], 0, 0, 0, [], [], []
    hardware(D["s5"]["manifest"], "seed manifest")
    for d in DIMS:
        block = D["s5"]["dimensions"][d]
        g, ref = D["fl"]["dual_fl"][d]["ci95_interval"], D["brackets"][d]["new"]
        prices, offs = [], []
        for i, s in enumerate(SEEDS5):
            e, msg = block["per_seed"][s], f"5 seeds {d} s{s}"
            if s in SEEDS:
                promoted = D["fl"]["pinn" + d]["per_seed"][s]
                A.close(e["pinn_price"], promoted["pinn_price"], f"{msg}: price", 1e-12)
                A.close(e["oos"]["price"], promoted["oos_price"], f"{msg}: OOS", 1e-9)
                A.check(e["checkpoint_sha256"] == promoted["checkpoint_sha256"], f"{msg}: checkpoint")
            else:
                trained_here(e, msg)
                path = ROOT / "results_exp_paper" / "checkpoints" / f"fl_pinn_{d}_s{s}.pt"
                A.check(hashlib.sha256(path.read_bytes()).hexdigest() == e["checkpoint_sha256"], f"{msg}: checkpoint")
            modes += [e["training"]["jacobian"][str(k)] for k in range(1, 11) if (d, k) != ("2d", 10)]
            p, o = e["pinn_price"], e["oos"]
            fail = failing(e["shape_audit"], msg)
            a = e["shape_audit"]["summary"]
            worst += [a[q]["worst_value"] for q in ("delta", "gamma", "va")]
            if d == "5d":
                pde.append(a["max_pde_rms"])
            std, inr = g[0] <= p <= g[1], ref["lo"] <= p <= ref["hi"]
            n_std, n_ref, n_pass = n_std + std, n_ref + inr, n_pass + (fail == 0 and e["shape_audit"]["passed_all_gates"])
            off = 1e4 * (p - o["price"])
            A.close(off, o["pinn_minus_oos_bps"], f"{msg}: offset", 1e-6)
            prices.append(p)
            offs.append(off)
            put(f"s5.{d}.{s}.off", sg(off))
            mark = {True: r"\checkmark", False: r"$\times$"}
            body.append([dim_label(d) if i == 0 else "", s, f(p, 6), mark[std], mark[inr], str(fail),
                         f"{f(o['price'], 5)} ({f(1e4 * o['std_err'], 1)})", sg(off), f(o["variance_reduction_factor"], 1),
                         sci(e["mean_pde_rmse"]), sci(e["max_pde_rmse"]), f(e["train_elapsed_sec"], 0)])
        sd = 1e4 * statistics.stdev(prices)
        A.close(sd, block["summary"]["pinn_price_dispersion_bps"]["std"], f"{d}: five-seed SD", 1e-6)
        put(f"s5.{d}.sd", f(sd))
        put(f"s5.{d}.offmean", sg(statistics.mean(offs)))
        put(f"s5.{d}.offlo", sg(min(offs)))
        put(f"s5.{d}.offhi", sg(max(offs)))
        if d == "4d":
            A.check([x < 0 for x in offs] == [True, True, True, False, True], "4D offsets: four of five negative")
            miss = 1e4 * (ref["lo"] - prices[4])
            A.check(miss > 0 and ref["inside"] == [True] * 4 + [False], "only 4D s2030 is outside")
            put("s5.miss", f(miss))
        else:
            A.check(all(ref["inside"]), f"{d}: all inside the refined limits")
        if d == "5d":
            se = [1e4 * block["per_seed"][s]["oos"]["std_err"] for s in SEEDS5]
            A.check([abs(x) > 1.96 * y for x, y in zip(offs, se)] == [False, True, True, False, False], "5D offsets beyond 1.96 SE")
    A.check((n_std, n_ref, n_pass) == (15, 14, 15), "five-seed counts")
    A.check(len(modes) == 145 and set(modes) == {"layerwise"}, "layerwise Jacobian in every trained period")
    put("arch.trained", len(modes))
    put("s5.std", n_std)
    put("s5.ref", n_ref)
    put("s5.pass", n_pass)
    A.check(min(worst) > -1e-12, "worst audited value is round-off")
    put("aud.worst", sci(min(worst)))
    put("aud.pde5", sci(max(pde)))
    table("seeds", "@{}llrccrrrrrrr@{}",
          r"& Seed & Price & \shortstack[c]{In\\std.} & \shortstack[c]{In\\ref.} & Fail & OOS (SE, bps) & \shortstack[r]{Price $-$\\OOS} & CV"
          r" & \shortstack[r]{PDE RMS\\mean} & \shortstack[r]{PDE RMS\\max} & \shortstack[r]{Train\\(s)}", rows(body, (4, 9)))


# --------------------------------------------------------- 2D surface errors

def archived_2d(self: FLShapePeriodNet, x: torch.Tensor) -> torch.Tensor:
    """The 2D formula before it was unified with Eq. (4): strikes scaled by s, reserve also on C."""
    t, w, a = x[:, :1], x[:, 1:2], x[:, 2:3]
    raw, sigma, eps = self.net(t * 0 + 1), t * 0 + self.bs_sigma, 64 * torch.finfo(self.dtype).eps
    if self.use_put_baseline:
        eps = eps * (t / (self.dt + t))
        strike = a - self.kappa * (a - self.g_step).clamp_min(0)
        value = self.slope * _puts(t, w, strike, self.bs_r, self.alpha, sigma * torch.exp(torch.tanh(raw)))
    else:
        m = self.n_strikes
        curves = self._curves(a, raw[:, m:])
        puts = _puts(t, w, curves[:, 1:], self.bs_r, self.alpha, sigma)
        value = torch.exp(-self.bs_r * t) * curves[:, :1] + self.slope * (torch.softmax(raw[:, :m], 1) * puts).sum(1, keepdim=True)
    return (1 - eps) * value + eps * self.tail_slope(t) * a * a / (2 * (1 + w + a))


def surface() -> None:
    """2D errors by method and seed, and where the largest error of the shape net comes from."""
    fl, old, s5 = D["fl"]["pinn2d"], D["old"]["pinn2d"], D["s5"]["dimensions"]["2d"]["per_seed"]
    ref, body, peaks, share, atoms = fl["fd_price"], [], [], [], []
    adam, pilot_, pre = D["adam"]["stage1"], D["pilotfl"]["pinn2d"]["per_seed"]["2026"], D["pre"]["pinn2d"]["per_seed"]
    listing = [("Adam", "2026", adam, "adam")] + [(r"\texttt{rwf\_mlp}, archived", s, old["per_seed"][s], "old") for s in SEEDS]
    listing += [("soft-penalty pilot", "2026", pilot_, "pilot")]
    listing += [("shape net, before unification", s, pre[s], "pre") for s in SEEDS]
    last = ""
    for label, s, e, key in listing:
        A.close(e["pinn_vs_fd_bps"], 1e4 * abs(e["pinn_price"] - ref), f"2D {label} {s}: FD error", 1e-6)
        body.append([label if label != last else "", s, f(e["pinn_vs_fd_bps"])]
                    + [f(e[f"surface_err_{q}_bps"]) for q in ("median", "mean", "max")] + ["--"])
        last = label
        put(f"{key}.max.{s}", f(e["surface_err_max_bps"]))
        if s == "2026":
            put(f"{key}.med.2026", f(e["surface_err_median_bps"]))
    fd = FD2DSolver(GMWBContract(), BlackScholesParams(), DomainBounds(), n_w=161, n_a=51, n_tau=40).solve()
    A.close(fd.price_at_inception(), ref, "standard FD solution reproduced", 1e-12)
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights, bs, c = weights / weights.sum(), BlackScholesParams(), GMWBContract()
    growth = np.exp(bs.r - c.fee_rate - 0.5 * bs.sigma**2 + bs.sigma * nodes)

    def misfit(model: FLBackwardQVIPINN, k: int, w: Any, a: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Network minus Bellman target of its own continuation at anniversary k, in bps."""
        w = torch.as_tensor(np.atleast_1d(np.asarray(w, dtype=np.float64)))
        a_ = torch.full_like(w, a)
        best, gamma, _ = model._impulse_with_refinement(k, w, a_, {}, 161, 12)
        v = model.eval_value(torch.full_like(w, float(k)), w, a_, side="minus")
        return 1e4 * (v - best).numpy(), gamma.numpy(), w.numpy()

    ww, aa = np.meshgrid(np.linspace(0, 3, 51), np.linspace(0, 1, 31), indexing="ij")
    med = []
    for i, s in enumerate(SEEDS5):
        e = s5[s]["fd2d"]
        folder = CKPT if s in SEEDS else ROOT / "results_exp_paper" / "checkpoints"
        model = FLBackwardQVIPINN.load(folder / f"fl_pinn_2d{'' if s == '2026' else '_s' + s}.pt", device="cpu")
        err = 1e4 * (model.eval_value(0.0, ww, aa) - fd.eval_value(0.0, ww, aa))
        at = np.unravel_index(np.abs(err).argmax(), err.shape)
        A.close(float(err[at]), e["max_signed_err_bps"], f"2D s{s}: largest surface error", 1e-6)
        A.close(float(np.median(np.abs(err))), e["surface_err_median_bps"], f"2D s{s}: median surface error", 1e-6)
        A.check(abs(ww[at] - 0.6) < 1e-9 and abs(aa[at] - 2 * c.g_step) < 1e-9, f"2D s{s}: peak at w=0.6, a=2G")
        peak = float(err[at])
        own = math.exp(-bs.r) * float(weights @ misfit(model, 1, 0.6 * growth, 0.2)[0])
        share.append(own / peak)
        peaks.append(peak)
        # around a = 2G the target changes from withdrawing G to withdrawing a - G
        g = [float(misfit(model, 1, 0.6, x)[1][0]) for x in (0.2, 0.225, 0.25)]
        A.check(abs(g[0] - 0.1) < 1e-3 and abs(g[1] - 0.125) < 1e-3 and abs(g[2] - 0.15) < 1e-3, f"2D s{s}: action near a=2G {g}")
        net = model.period_nets["1"]
        with torch.no_grad():
            raw = net.net(torch.ones(1, 1, dtype=torch.float64))
            k = np.sort((net._curves(torch.tensor([[0.2]], dtype=torch.float64), raw[:, 8:])[0, 1:] / net.slope).numpy())
        atoms.append((float(k[-2]), float(k[-1])))
        med.append(e["surface_err_median_bps"])
        body.append(["shape net" if i == 0 else "", s, f(s5[s]["fd2d"]["pinn_vs_fd_bps"])]
                    + [f(e[f"surface_err_{q}_bps"]) for q in ("median", "mean", "max")]
                    + [f"({f(ww[at])}, {f(aa[at])})"])
        put(f"new.max.{s}", f(e["surface_err_max_bps"]))
    put("new.med.2026", f(med[0]))
    A.close(statistics.stdev(peaks), D["s5"]["dimensions"]["2d"]["summary"]["surface_err_max_bps"]["std"], "2D peak SD", 1e-6)
    put("peak.mean", f(statistics.mean(peaks)))
    put("peak.sd", f(statistics.stdev(peaks)))
    put("peak.at", "(0.60, 0.20)")
    A.check(min(share) > 0.98 and max(share) < 1.01, f"period-1 misfit explains the peak: {share}")
    put("peak.share", f(math.floor(1000 * min(share)) / 10, 1))
    A.check(all(a < 0.4 and 0.5 < b < 0.75 for a, b in atoms), f"one strike between the kinks at a=2G: {atoms}")
    put("peak.klo", f(max(a for a, _ in atoms)))
    put("peak.khilo", f(min(b for _, b in atoms)))
    put("peak.khihi", f(max(b for _, b in atoms)))
    put("new.medlo", f(min(med)))
    put("new.medhi", f(max(med)))
    omed = [old["per_seed"][s]["surface_err_median_bps"] for s in SEEDS]
    put("old.medlo", f(min(omed)))
    put("old.medhi", f(max(omed)))
    put("new.fdmax", f(max(s5[s]["fd2d"]["pinn_vs_fd_bps"] for s in SEEDS5)))
    put("old.fdmax", f(max(old["per_seed"][s]["pinn_vs_fd_bps"] for s in SEEDS)))

    # the outlier before the unification, evaluated with the formula it was trained with
    current = FLShapePeriodNet.correction_from_x
    FLShapePeriodNet.correction_from_x = archived_2d
    try:
        folder = ROOT / "results_exp_paper" / "pre_fix_backup" / "checkpoints"
        model = FLBackwardQVIPINN.load(folder / "fl_pinn_2d_s2027.pt", device="cpu")
        A.close(model.price_at_inception(), pre["2027"]["pinn_price"], "archived 2D formula reproduces the stored price", 1e-12)
        err = 1e4 * (model.eval_value(0.0, ww, aa) - fd.eval_value(0.0, ww, aa))
        at = np.unravel_index(np.abs(err).argmax(), err.shape)
        A.close(float(abs(err[at])), pre["2027"]["surface_err_max_bps"], "archived 2D surface maximum", 1e-6)
        put("prepeak", sg(float(err[at])))
        put("prepeak.at", f"({f(ww[at])}, {f(aa[at])})")
        cash = misfit(model, 3, [2.0, 2.5, 3.0], 0.4)[0]
        A.check(cash.min() > 40 and np.ptp(cash) < 5, f"period-3 misfit at a=0.4 is a cash error, flat in w: {cash}")
        put("prepeak.cashlo", f(cash.min(), 0))
        put("prepeak.cashhi", f(cash.max(), 0))
        own = math.exp(-bs.r) * float(weights @ misfit(model, 1, ww[at] * growth, float(aa[at]))[0])
        put("prepeak.own", sg(own, 1))
        A.check(abs(own) < 0.05 * abs(err[at]), "the outlier is inherited, not a period-1 misfit")
        walk = [1e4 * float(model.eval_value(k, 1.26, a) - fd.eval_value(k, 1.26, a)) for k, a in ((3.0, 0.4), (2.0, 0.5), (1.0, 0.6))]
        A.check(min(walk) > 40, f"error along the withdrawal path: {walk}")
        for name, x in zip("321", walk):
            put(f"prepeak.walk{name}", f(x, 0))
    finally:
        FLShapePeriodNet.correction_from_x = current
    table("fd", "@{}llrrrrr@{}", r"Method & Seed & $|\text{price error}|$ & Median & Mean & Max & Max at $(w,a)$",
          rows(body, (0, 3, 4, 7)))


# ------------------------------------------------------- two more 4D regimes

def regimes() -> None:
    body = []
    hardware(D["reg"]["manifest"], "regime manifest")
    for r in "AB":
        x = D["reg"]["regimes"][r]
        static, bracket = x["static_baseline"], x["refined_bracket"]
        lo, hi = bracket["ci95_interval"]
        A.check(static["n_paths"] == 60000, f"regime {r}: static sample")
        A.close(lo, bracket["lower_bound"] - 1.96 * bracket["lower_se"], f"regime {r}: lower limit")
        A.close(hi, bracket["upper_bound"] + 1.96 * bracket["upper_se"], f"regime {r}: upper limit")
        body.append([r, "static withdrawals", "--", "--", f"{f(static['price'], 5)} ({f(1e4 * static['std_err'], 1)})",
                     "0", "--", "--", "--", "--", "--"])
        audits, gains, offs, prices = [], {}, {}, []
        for name in ("shape_s2026", "shape_s2027", "shape_s2028", "rwf_s2026"):
            e, msg, shape = x["runs"][name], f"regime {r} {name}", name.startswith("shape")
            trained_here(e, msg)
            fail = failing(e["shape_audit"], msg)
            A.check(fail == (0 if shape else 118) and e["shape_audit"]["passed_all_gates"] == shape, f"{msg}: audit")
            p, o = e["pinn_price"], e["oos"]
            gains[name], offs[name] = 1e4 * (o["price"] - static["price"]), 1e4 * (p - o["price"])
            A.close(offs[name], o["pinn_minus_oos_bps"], f"{msg}: offset", 1e-6)
            A.close(gains[name], x["summary"]["optimal_control_gain"][name]["gain_bps"], f"{msg}: gain", 1e-6)
            gap = "--"
            if name == "shape_s2026":
                g = own_bracket(e, "dual_refined", 256, (101, 51), msg)
                gap = f"{sg(g['mean_gap_bps'])} ({f(g['gap_se_bps'])})"
                put(f"reg.{r}.gap", sg(g["mean_gap_bps"]))
                put(f"reg.{r}.gapse", f(g["gap_se_bps"]))
                put(f"reg.{r}.width", f(g["ci95_gap_bps"]))
            elif not shape:
                g = own_bracket(e, "dual_screening", 64, (101, 51), msg)
                gap = f"{sg(g['mean_gap_bps'])} ({f(g['gap_se_bps'])})$^\\S$"
                in_own = g["ci95_interval"][0] <= p <= g["ci95_interval"][1]
                A.check(in_own == (r == "A"), f"{msg}: price against its own bracket")
            if shape:
                A.check(lo <= p <= hi, f"{msg}: inside CI95")
                audits.append(e["shape_audit"]["summary"]["max_pde_rms"])
                prices.append(p)
            body.append(["", (r"\texttt{rwf\_mlp}" if not shape else "shape net") + f", {name[-4:]}", f(p, 5),
                         r"\checkmark" if shape else "--", f"{f(o['price'], 5)} ({f(1e4 * o['std_err'], 1)})",
                         sg(gains[name], 1 if r == "A" else 2), sg(offs[name]), sci(e["mean_pde_rmse"]), str(fail), gap, f(e["train_elapsed_sec"], 0)])
        a, b = x["runs"]["shape_s2026"], x["runs"]["rwf_s2026"]
        put(f"reg.{r}.gain", f(gains["shape_s2026"], 1 if r == "A" else 2))
        put(f"reg.{r}.gainrwf", f(gains["rwf_s2026"], 1 if r == "A" else 2))
        put(f"reg.{r}.gainse", f(1e4 * math.hypot(a["oos"]["std_err"], static["std_err"]), 1))
        put(f"reg.{r}.pde", f(b["mean_pde_rmse"] / a["mean_pde_rmse"], 1))
        put(f"reg.{r}.sd", f(1e4 * statistics.stdev(prices)))
        put(f"reg.{r}.audit", f(1e3 * max(audits), 2))
        for name, v in offs.items():
            put(f"reg.{r}.off.{name}", sg(v))
        n_ = a["oos"]["regime_fractions"]
        put(f"reg.{r}.guar", f(100 * n_["guaranteed"], 2 if r == "B" else 1))
    A.check(VALUES["reg.A.pde"] == VALUES["reg.B.pde"], "the text gives one residual ratio for both regimes")
    A.check(D["reg"]["regimes"]["A"]["bounds"] == D["reg"]["regimes"]["B"]["bounds"] == DomainBounds().to_dict(), "regimes inherit the box")
    table("regimes", "@{}llrcrrrrrrr@{}",
          r"& Policy or model & Price & In & OOS (SE, bps) & \shortstack[r]{Gain over\\static} & \shortstack[r]{Price $-$\\OOS} & PDE RMS"
          r" & Fail & Est.\ gap (SE) & \shortstack[r]{Train\\(s)}", rows(body, (4,)))


# ----------------------------------------------- 5D tail and the training box

def tail_paths() -> None:
    """Share of simulated 5D paths whose wealth ever exceeds w_max under each network policy.

    Withdrawals only lower wealth, so the policy is run on the paths that exceed the bound without
    any withdrawal. The factors do not depend on the policy.
    """
    n, box, kept = 60000, DomainBounds(), []
    for b in range(3):
        s = simulate_paths(5, n // 3, GMWBContract(), HestonHWParams(), MortalityParams(), substeps_per_year=24,
                           seed=2537 + 1_000_003 * b, device="cpu", dtype=torch.float64)
        top = s["w_ratio"].cumprod(0).amax(0) > box.w_max
        kept.append([s[k][:, top] for k in ("w_ratio", "v_end", "r_end", "mu_end")])
    ratio, v, r, mu = (torch.cat(x, 1) for x in zip(*kept))
    rate = []
    for s in SEEDS5:
        folder = CKPT if s in SEEDS else ROOT / "results_exp_paper" / "checkpoints"
        model = FLBackwardQVIPINN.load(folder / f"fl_pinn_5d{'' if s == '2026' else '_s' + s}.pt", device="cpu")
        tail_jump(model, s)
        w = torch.ones(ratio.shape[1], dtype=torch.float64)
        a, live, over = w.clone(), torch.ones_like(w, dtype=torch.bool), torch.zeros_like(w, dtype=torch.bool)
        for k in range(1, 11):
            w = w * ratio[k - 1]
            over |= live & (w > box.w_max)
            if k < 10:
                gamma, stop = model.policy_fn(k, w, a, v[k - 1], r[k - 1], mu[k - 1], refine_steps=6)
                live &= ~stop
                w, a = (w - gamma).clamp_min(0) * live, (a - gamma).clamp_min(0) * live
        rate.append(1e4 * int(over.sum()) / n)
    A.check(3 <= min(rate) and max(rate) <= 5, f"paths above w_max per 10,000: {rate}")
    put("tail.lo", f(min(rate), 1))
    put("tail.hi", f(max(rate), 1))
    put("tail.n", n0(n))
    put("tail.drop", below(max(max(D["drop"].values()), 1.01e-16)))
    put("tail.old", f(100 * max(D["jump"].values()), 2))
    put("tail.greek", below(max(D["greek"].values())))
    moved = [(1e4 * abs(D["fl"]["pinn5d"]["per_seed"][s][key] - D["pre"]["pinn5d"]["per_seed"][s][key]))
             for s in SEEDS for key in ("pinn_price", "oos_price")]
    A.check(max(moved) < 1e-3, f"5D prices and OOS values unchanged by the fix: {moved}")
    put("tail.moved", below(max(max(moved), 1.01e-10)))
    box_v = {}
    for name, p in (("def", HestonHWParams()), ("A", regime_market("A")), ("B", regime_market("B"))):
        shape, scale = 2 * p.kappa_v * p.theta_v / p.xi**2, p.xi**2 / (2 * p.kappa_v)
        box_v[name] = 100 * float(gamma_law.cdf(box.v_min, shape, scale=scale))
        put(f"vlow.{name}", f(box_v[name], 1))
        A.check(float(gamma_law.sf(box.v_max, shape, scale=scale)) < 0.002, f"{name}: mass above v_max")
    A.close(box_v["def"], box_v["B"], "regime B has the default variance law", 1e-12)


def regime_market(name: str) -> HestonHWParams:
    return HestonHWParams(**D["reg"]["regimes"][name]["market_params"])


# ------------------------------------------------------- appendix tables

def appendix() -> None:
    cols = []
    for name in ("def", "A", "B"):
        if name == "def":
            c, p = GMWBContract(), HestonHWParams()
        else:
            c, p = GMWBContract(**D["reg"]["regimes"][name]["contract"]), regime_market(name)
        eig = float(np.linalg.eigvalsh(p.correlation_matrix()).min())
        lhs, rhs = 2 * p.kappa_v * p.theta_v, p.xi**2
        A.check(lhs > rhs and p.feller_satisfied() and eig > 0, f"{name}: Feller and correlation")
        if name != "def":
            meta = D["reg"]["regimes"][name]["metadata"]
            A.close(meta["min_correlation_eigenvalue"], eig, f"regime {name}: eigenvalue")
            A.close(meta["feller_lhs_2_kappa_theta"], lhs, f"regime {name}: Feller LHS")
            A.close(meta["feller_rhs_xi_squared"], rhs, f"regime {name}: Feller RHS")
        g = lambda x: f"{x:g}".replace("-", r"\ensuremath{-}")  # noqa: E731
        cols.append([g(c.fee_rate), g(c.surrender_penalty), f"{c.n_periods} / {g(c.dt)} / {g(c.g_step)}",
                     f"{g(p.v0)} / {g(p.theta_v)}", f"{g(p.kappa_v)} / {g(p.xi)}", f"{g(p.r0)} / {g(p.theta_r)}",
                     f"{g(p.kappa_r)} / {g(p.sigma_r)}", f"{g(p.rho_sv)} / {g(p.rho_sr)} / {g(p.rho_vr)}",
                     f"{lhs:.4f} $>$ {rhs:.4f}", f"{eig:.4f}"])
        A.check(p.mortality_age_x0 is None, f"{name}: no Gompertz mortality")
    names = [r"Fee $\alpha$", r"Penalty $\kappa$", r"$M$ / $d$ / $G$", r"$v_0$ / $\theta_v$", r"$\kappa_v$ / $\xi$", r"$r_0$ / $\theta_r$",
             r"$\kappa_r$ / $\sigma_r$", r"$\rho_{Sv}$ / $\rho_{Sr}$ / $\rho_{vr}$", r"Feller, $2\kappa_v\theta_v>\xi^2$",
             r"Smallest eigenvalue of $C_3$"]
    table("params", "@{}lrrr@{}", "& Default & Regime A & Regime B", rows([[n, *(c[i] for c in cols)] for i, n in enumerate(names)]))
    q, b, bs = MortalityParams(), DomainBounds(), BlackScholesParams()
    A.check((bs.r, bs.sigma, bs.mortality_rate) == (0.03, 0.2, 0.0), "2D market constants in the text")
    A.check((q.mu0, q.mu_bar0, q.gompertz_b, q.kappa_mu, q.sigma_mu) == (0.008, 0.008, 0.085, 0.5, 0.02), "mortality constants in the text")
    A.check(q.feller_satisfied(), "mortality Feller condition")
    put("mort.lhs", f"{2 * q.kappa_mu * q.mu_bar0:.4f}")
    put("mort.rhs", f"{q.sigma_mu**2:.4f}")
    A.check((b.w_min, b.w_max, b.a_min, b.a_max, b.v_min, b.v_max, b.r_min, b.r_max, b.mu_min, b.mu_max)
            == (0, 4, 0, 1, 0.005, 0.25, -0.02, 0.12, 0.001, 0.06), "training box in the text")
    A.close(gompertz_mortality(0.0, 60.0), 0.004, "Gompertz base rate in the text")
    A.close(gompertz_mortality(1.0, 60.0), 0.004 * math.exp(0.085), "Gompertz slope in the text")
    A.check(_TAU_WEIGHT == 0.03, "time taper in the text")

    # loss blocks and default weights of the solver
    sig = inspect.signature(FLBackwardQVIPINN.fit).parameters
    w = {k: sig["w_" + k].default for k in ("w0", "wmax", "term", "a0", "zero")}
    n = {d: [D["fl"]["pinn" + d]["per_seed"]["2026"]["config"][k] for k in ("n_pde", "n_term", "n_bc")] for d in DIMS}
    A.check(n["2d"] == n["4d"], "2D and 4D share the row counts")
    cnt = lambda i: f"{n0(n['4d'][i])} / {n0(n['5d'][i])}"  # noqa: E731
    table("loss", "@{}lllrr@{}", r"Block & Points & Residual & Weight & Rows (2D, 4D / 5D)", rows([
        ["interior", r"$\tau>0$, box", r"$\sqrt{\omega(\tau)}\,R(V)$", "1", cnt(0)],
        ["$w=0$", r"$\tau>0$, $w=0$", r"$\sqrt{\omega(\tau)}\,R(V)$", f"{w['w0']:g}", cnt(2)],
        [r"$w=w_{\max}$", r"$\tau>0$, $w=w_{\max}$", "$V_{ww}$", f"{w['wmax']:g}", cnt(2)],
        ["anniversary", r"$\tau=0$", r"$V-\mathcal HU$, or $V-\max\{w,f(a)\}$ for $k=M$", f"{w['term']:g}", cnt(1)],
        ["$a=0$", r"$\tau>0$, $a=0$", r"$V-Bw$ in 2D and 4D, $(V-Bw)-w\,\partial_w(V-Bw)$ in 5D", f"{w['a0']:g}", cnt(2)],
        ["$w=a=0$", r"$\tau>0$, $w=a=0$", "$V$", f"{w['zero']:g}", cnt(2)]]))


# ------------------------------------------------------ pilot, FD reference

def pilot() -> None:
    for key, x in D["pilot"].items():
        a, b = x["old_results"]["summary"], x["new_pilot"]["summary"]
        for g in ("delta", "gamma", "va"):
            put(f"pil.{key}.{g}.old", n0(a[g]["n_violations"]))
            put(f"pil.{key}.{g}.new", n0(b[g]["n_violations"]))
        put(f"pil.{key}.fail", b["n_slices_failing_strict"])
        A.check(b["n_slices_failing_strict"] > 100 and b["max_pde_rms"] > a["max_pde_rms"] * 0.999, f"pilot {key}")
        A.check(b["delta"]["n_violations"] < a["delta"]["n_violations"]
                and b["gamma"]["n_violations"] < a["gamma"]["n_violations"], f"pilot {key}: fewer delta/gamma violations")
    fails = [x["new_pilot"]["summary"]["n_slices_failing_strict"] for x in D["pilot"].values()]
    put("pil.min", min(fails))
    put("pil.max", max(fails))
    moves = [1e4 * abs(x["new_pilot"]["price"] - x["old_results"]["price"]) for x in D["pilot"].values()]
    put("pil.move5", f(1e4 * (D["pilot"]["5d_s2026"]["new_pilot"]["price"] - D["pilot"]["5d_s2026"]["old_results"]["price"]), 1))
    put("pil.moven", len(moves))


def settings() -> None:
    sweep, cfg = D["v3"]["sr26_2_multi_period"], D["fl"]["pinn2d"]["per_seed"]["2026"]["config"]
    put("set.points", n0(sweep["n_points"]))
    put("set.paths", n0(cfg["n_oos"]))
    put("set.sub", cfg["oos_substeps"])
    put("set.outer", D["fl"]["dual_fl"]["2d"]["n_outer"])
    put("set.studylb", n0(D["ref"]["dimensions"]["2d"]["final_bracket"]["lower_n_paths"]))
    put("set.studyub", D["ref"]["dimensions"]["2d"]["final_bracket"]["upper_run"]["n_outer"])
    put("set.pilotpts", D["pilot"]["2d_s2026"]["new_pilot"]["summary"]["delta"]["n_checks"] // 136)


def fd_reference() -> None:
    c = D["v3"]["fd_convergence"]
    s = c["standard_grid"]
    A.close(s["inception_price"], D["fl"]["pinn2d"]["fd_price"], "standard FD grid price", 1e-12)
    A.close(c["grids"][-1]["inception_price"], D["kill"]["grids"][2]["fd_inception_price"], "finest FD grid price", 1e-12)
    put("fd.std", r"\ensuremath{" + r"\times".join(map(str, s["grid"])) + "}")
    put("fd.err", f(abs(s["inception_err_vs_finest_bps"])))
    put("fd.surfmax", f(s["surface_max_err_vs_finest_bps"]))
    put("fd.order", f(c["observed_order"], 1))
    put("fd.price", f(D["fl"]["pinn2d"]["fd_price"], 5))
    put("fd.fine", f(D["kill"]["grids"][2]["fd_inception_price"], 5))


# ----------------------------------------------------------------- figures

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
FIG_VERSION = 7


def digest(name: str) -> str:
    text = json.dumps([FIG_VERSION, FIGS[name]], sort_keys=True)
    return "data-sha256:" + hashlib.sha256(text.encode()).hexdigest()


def fig_path(name: str) -> Path:
    return FIGDIR / f"shape_paper_{name}.pdf"


def draw() -> None:
    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator

    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 8.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6,
    })
    FIGDIR.mkdir(exist_ok=True)

    def save(fig: Any, name: str) -> None:
        fig.savefig(fig_path(name), metadata={"CreationDate": None, "Keywords": digest(name)})
        plt.close(fig)

    x = FIGS["submodularity"]
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.15), layout="constrained")
    series = (("all", BLUE, "o", r"all $\tau$, reference"), ("int", ORANGE, "s", r"$\tau>0$, reference"))
    for key, color, marker, label in series:
        ax[0].plot(x["n_w"], x[key]["rect"], color=color, marker=marker, ms=5, label=label)
        ax[1].plot(x["n_w"], x[key]["vwa"], color=color, marker=marker, ms=5)
    ax[0].plot(x["n_w"], x["control"], color=AQUA, marker="^", ms=5, label=r"all $\tau$, control")
    ax[0].set(xscale="log", yscale="log", ylim=(1e-12, 30), title="(a) Largest positive rectangle (bps)")
    ax[0].legend(frameon=False, fontsize=7.5, loc="center", bbox_to_anchor=(0.55, 0.52), handlelength=1.6)
    ax[1].set(xscale="log", ylim=(0, 0.4), title=r"(b) Largest cell density $V_{wa}$")
    ax[1].text(330, 0.265, r"all $\tau$", ha="right", fontsize=7.5)
    ax[1].text(430, 0.115, r"$\tau>0$", ha="center", fontsize=7.5)
    for i in (0, 1):
        ax[i].xaxis.set_major_locator(FixedLocator(x["n_w"]))
        ax[i].xaxis.set_minor_locator(NullLocator())
        ax[i].set_xticklabels(map(str, x["n_w"]))
        ax[i].set_xlabel(r"wealth nodes $n_w$")
        ax[i].grid(axis="y")
    k, off = zip(*x["offset"])
    ax[2].plot([6.7, 9.3], [0.33, 0.07], color=MUTED, lw=1, ls=(0, (4, 3)))
    ax[2].plot(k, off, ls="", marker="s", ms=6, color=ORANGE)
    ax[2].text(7.75, 0.265, r"$a-w=(M-k)G$", fontsize=7.5)
    ax[2].set(xlim=(6.6, 9.4), ylim=(0, 0.36), xticks=k, xlabel=r"period $k$", title=r"(c) Hotspot offset $a-w$, finest grid")
    ax[2].grid(axis="y")
    save(fig, "submodularity")

    x = FIGS["brackets"]
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.45), layout="constrained")
    bps = lambda v: 1e4 * (v - 1)  # noqa: E731
    for p, d in zip(ax, DIMS):
        for y, (name, color) in ((0.0, ("new", BLUE)), (1.25, ("old", ORANGE))):
            b = x["dims"][d][name]
            p.plot([bps(b["lo"]), bps(b["hi"])], [y, y], color=color, lw=1.6, solid_capstyle="butt")
            p.plot([bps(b["lower"]), bps(b["upper"])], [y, y], color=color, lw=7, alpha=0.35, solid_capstyle="butt")
            step = 0.14 if name == "new" else 0.0
            for i, (v, ok) in enumerate(zip(b["prices"], b["inside"])):
                p.plot(bps(v), y + 0.24 + step * i, marker="v", ms=4.6, mfc=color if ok else "white", mec=color, mew=1.0, ls="")
        if d == "2d":
            p.axvline(bps(x["fd"]), color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=0)
            p.text(bps(x["fd"]) + 0.6, -0.5, "FD", fontsize=7.5, va="center")
        p.set(ylim=(-0.6, 1.75), yticks=(0, 1.25), title=dim_label(d), xlabel=r"$10^4(\mathrm{value}-1)$ (bps)")
        p.set_yticklabels(("shape net,\nrefined", "rwf_mlp,\narchived") if d == "2d" else ("", ""))
        p.tick_params(axis="y", length=0)
        p.grid(axis="x")
    handles = [Line2D([], [], marker="v", ls="", mfc=MUTED, mec=MUTED, ms=5), Line2D([], [], marker="v", ls="", mfc="white", mec=MUTED, ms=5),
               Line2D([], [], color=MUTED, lw=7, alpha=0.35), Line2D([], [], color=MUTED, lw=1.6)]
    fig.legend(handles, ["seed price, inside", "seed price, outside", "lower to upper estimate", "CI95 limits"],
               loc="outside upper center", ncols=4, frameon=False, fontsize=7.5)
    save(fig, "brackets")

    x = FIGS["refinement_ablation"]
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.3), layout="constrained", width_ratios=(1.5, 1, 1))
    grids = (*LADDER, "201x101")
    for off, d, color, marker in zip((-0.08, 0, 0.08), DIMS, (BLUE, ORANGE, AQUA), "osD"):
        y = {**x["ladder"][d], "161x81": (0.0, 0.0)}
        ax[0].errorbar([i + off for i in range(5)], [y[g][0] for g in grids], [1.96 * y[g][1] for g in grids], color=color,
                       marker=marker, ms=4, lw=1.3, elinewidth=0.8, label=dim_label(d))
        ax[0].errorbar([i + 2.2 * off for i in (0, 2)], [y["res" + g][0] for g in ("51x21", "101x51")],
                       [1.96 * y["res" + g][1] for g in ("51x21", "101x51")], color=color, marker=marker, ms=4.5, mfc="white", ls="",
                       elinewidth=0.8)
    ax[0].axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax[0].set(title=r"(a) $\widehat U$ minus its value at $161\times81$ (bps)", xlabel="state grid", xticks=range(5))
    ax[0].set_xticklabels([rf"$\mathregular{{{g.replace('x', chr(92) + 'times')}}}$" for g in grids], fontsize=7)
    ax[0].grid(axis="y")
    ax[0].legend(handles=[Line2D([], [], color=c, marker=m, ms=4, lw=1.3) for c, m in zip((BLUE, ORANGE, AQUA), "osD")]
                 + [Line2D([], [], color=MUTED, marker="o", ms=4.5, ls=""), Line2D([], [], color=MUTED, marker="o", mfc="white", ms=4.5, ls="")],
                 labels=["2D", "4D", "5D", "direct", "residual"], frameon=False, fontsize=7.5, loc="upper right", ncols=2, columnspacing=1.0)
    arms = x["basis"]
    sweeps = ((("shape_s4_a10", "shape_s8_a10", "shape_s12_a10"), BLUE, "o"), (("shape_s8_a6", "shape_s8_a10", "shape_s8_a14"), ORANGE, "s"))
    ticks = ["4,10", "8,10", "12,10", "8,6", "8,10", "8,14"]
    for j, (keys, color, marker) in enumerate(sweeps):
        pos = [4 * j + i for i in range(3)]
        ax[1].plot(pos, [1e3 * arms[k][0] for k in keys], color=color, marker=marker, ms=5)
        ax[2].errorbar(pos, [bps(arms[k][1]) for k in keys], [1e4 * arms[k][2] for k in keys], color=color, marker=marker, ms=5,
                       elinewidth=0.9)
    control = arms["rwf_47x3_nopen"]
    ax[1].axhline(1e3 * control[0], color=MUTED, lw=1, ls=(0, (4, 3)))
    ax[1].text(6.2, 1e3 * control[0] - 0.07, "matched rwf_mlp", ha="right", va="top", fontsize=7.5)
    ax[1].set(ylim=(0, 3), title=r"(b) 4D PDE RMS ($\times10^{-3}$)")
    ax[2].set(title=r"(c) 4D $\widehat U_{64}$, $10^4(\widehat U-1)$ (bps)")
    for p in ax[1:]:
        p.set(xlim=(-0.5, 6.5), xticks=[0, 1, 2, 4, 5, 6], xlabel="strikes, base segments")
        p.set_xticklabels(ticks, fontsize=7)
        p.grid(axis="y")
    save(fig, "refinement_ablation")


# ------------------------------------------------------------------ output

HEADER = r"""% GENERATED FILE. Do not edit. Source: scripts/build_shape_paper_tables.py
% Every number below is computed from the sources listed in that script.
\makeatletter
\providecommand{\V}{}
\DeclareRobustCommand{\V}[1]{\ifcsname val@#1\endcsname\csname val@#1\endcsname\else\PackageError{paper}{Undefined value key '#1'}{}\fi}
\providecommand{\Tab}{}
\DeclareRobustCommand{\Tab}[1]{\ifcsname tab@#1\endcsname\csname tab@#1\endcsname\else\PackageError{paper}{Undefined table '#1'}{}\fi}
"""


def render() -> str:
    out = [HEADER]
    out += [rf"\expandafter\def\csname val@{k}\endcsname{{{VALUES[k]}}}" for k in sorted(VALUES)]
    out += [f"\\expandafter\\def\\csname tab@{k}\\endcsname{{%\n{TABLES[k]}}}" for k in sorted(TABLES)]
    out += [f"% figure {k}: {digest(k)}" for k in sorted(FIGS)]
    return "\n".join([*out, "\\makeatother\n"])


# Definitions and exact constants of the text that look like results to the lint.
# The market constants and box limits among them are compared with the code in ``appendix``.
ALLOWED = {"1.5", "1.96", "0.10", "0.015", "0.20", "0.03", "0.04", "0.05", "0.15", "0.001", "0.005", "0.25", "0.02", "0.12",
           "0.06", "0.008", "0.085", "0.004", "0.5", "0.4", "3.60"}
# Failures that concern the wording of the paper do not block regeneration of its inputs.
PROSE = ("paper", "table use", "figure", "hand-typed", "excluded wording", "no reference", "author", "statement")
AI_STATEMENT = (r"\paragraph{Use of AI tools} AI assistants were used for coding, experiments, and editing; the author verified all "
                "mathematical arguments, code, and results and takes full responsibility.")


def lint(generated: str) -> None:
    """Undefined keys, unused tables, hand-typed results and excluded wording."""
    if not PAPER.exists():
        print("[paper] paper .tex not found, prose lint skipped")
        return
    raw = PAPER.read_text(encoding="utf-8")
    tex = re.sub(r"(?<!\\)%.*", "", raw)
    keys = sorted(set(re.findall(r"\\V\{([^}#]+)\}", tex)))
    for k in keys:
        A.check(k in VALUES, f"paper uses undefined value {k}")
    used = set(re.findall(r"\\Tab\{([^}#]+)\}", tex))
    A.check(used == set(TABLES), f"table use differs: {sorted(used ^ set(TABLES))}")
    for name in FIGS:
        A.check(fig_path(name).name in tex, f"figure {name} is used")
    body = tex.split(r"\begin{thebibliography}")[0].split(r"\begin{document}")[-1]
    typed = [t for t in re.findall(r"(?<![\w.])\d+\.\d+", re.sub(r"\\vspace\{[^}]*\}|\\setlength\{[^}]*\}\{[^}]*\}|\\includegraphics(?:\[[^]]*\])?\{[^}]*\}", "", body))
             if t not in ALLOWED]
    typed += re.findall(r"\b\d+(?:~|\\,|\s)*(?:bps|seconds|paths|parameters|rows)\b", body)
    A.check(not typed, f"hand-typed result literals: {typed}")
    for word in FORBIDDEN:
        A.check(word not in re.sub(r"\s+", " ", (raw + generated).lower()), f"excluded wording: {word}")
    A.check(not re.search(r"SR[\s~]*26-2", raw + generated, re.I), "no reference to the external guidance")
    A.check("\\author{Ole Morten G\u00e5rden}" in raw, "author")
    A.check(AI_STATEMENT in raw, "statement on AI tools")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="validate and compare with the files on disk, write nothing")
    args = ap.parse_args()
    for k, p in SOURCES.items():
        D[k] = json.loads((ROOT / p).read_text(encoding="utf-8"))
        A.check(bool(D[k]), p)
    for step in (architecture, submodularity, benchmark, ablation, refinement, seeds, surface, regimes, tail_paths, appendix,
                 pilot, settings, fd_reference):
        step()
    text = render()
    A.check(not re.search(r"\b(nan|inf|None)\b", text), "no nan, inf or None in the output")
    lint(text)
    if args.check:
        A.check(OUT.exists() and OUT.read_text(encoding="utf-8") == text, f"{OUT.name} is up to date")
        for name in FIGS:
            path = fig_path(name)
            A.check(path.exists() and digest(name).encode() in path.read_bytes(), f"{path.name} matches its source data")
    elif not [x for x in A.failures if not x.startswith(PROSE)]:
        OUT.write_text(text, encoding="utf-8", newline="\n")
        draw()
    for x in A.failures:
        print("FAIL", x)
    print(f"[paper] {len(VALUES)} values, {len(TABLES)} tables, {len(FIGS)} figures from {len(SOURCES)} JSON files")
    print(f"[paper] assertions: {A.passed} passed, {len(A.failures)} failed")
    return 1 if A.failures else 0


if __name__ == "__main__":
    sys.exit(main())

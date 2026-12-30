"""Generate and validate every reported number in docs/shape_preserving_fl_qvi_paper.tex.

Reads the metric JSON files, checks the promoted checkpoints against them, recomputes the
aggregates that can be recomputed, repeats two small deterministic CPU calculations (see
``control_run`` and ``closed_form``), and writes

    docs/generated_shape_paper_tables.tex     \\V{key} numbers and \\Tab{name} table bodies
    docs/figures/shape_paper_submodularity.pdf
    docs/figures/shape_paper_brackets.pdf

    python scripts/build_shape_paper_tables.py [--check]

``--check`` writes nothing. It recomputes everything, compares the .tex file byte for byte, and
compares the hash of each figure's source data with the hash stored in the PDF metadata.
CPU only, two threads, about half a minute.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import hashlib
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

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN, FLPeriodNet, _lm_solver  # noqa: E402
from pinnsurance.models.fl_shape_net import FLShapePeriodNet  # noqa: E402
from pinnsurance.solvers.fd_2d import FD2DSolver, _hermite_basis, _pchip_slopes_axis0  # noqa: E402
from pinnsurance.specs import (  # noqa: E402
    BlackScholesParams, DomainBounds, GMWBContract, surrender_payoff, withdrawal_cashflow,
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
    "gap": "results_exp_gap/gap_tightening_metrics.json",
}
SEEDS = ("2026", "2027", "2028")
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
            if dim == 5:
                tail_jump(model, s)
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
    put("arch.trained", trained)
    put("arch.fallback", trained - layerwise)
    put("tail.jump", f(100 * max(D["jump"].values()), 2))
    put("tail.k", D["jumpk"])
    table("arch", "@{}llrrrrllrr@{}",
          r"& Hidden & $k<M$ & $k=M$ & Total & Rows & Solve, $k<M$ & Solve, $k=M$ & LM steps & \texttt{rwf\_mlp} total",
          rows(body))


def tail_jump(model: FLBackwardQVIPINN, seed: str) -> None:
    """Largest E - s_k exp(-alpha tau): the slope drop where the 5D evaluator leaves the box."""
    axes = (torch.linspace(0, 1, 11), torch.linspace(0.005, 0.25, 5), torch.linspace(-0.02, 0.12, 5),
            torch.linspace(0.001, 0.06, 13))
    t, v, r, mu = torch.cartesian_prod(*(x.double() for x in axes)).unbind(1)
    one, worst = torch.ones_like(t), {}
    for k in range(1, 11):
        net = model.period_nets[str(k)]
        equity = net(t, one, 0 * one, v, r, mu)[:, 0]  # V = E w at a = 0
        gap = equity - net.tail_slope(t)
        A.check(bool((gap >= 0).all() and (equity <= 1).all()), f"5D s{seed} period {k}: E in [B, 1]")
        worst[k] = float(gap.max())
    D.setdefault("jump", {})[seed] = max(worst.values())
    D["jumpk"] = max(worst, key=worst.get)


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

def benchmark() -> None:
    main, seeds, fdrows, brackets = [], [], [], {}
    ref = D["fl"]["pinn2d"]["fd_price"]
    for d in DIMS:
        new, old = D["fl"]["pinn" + d], D["old"]["pinn" + d]
        adam = D["adam"][{"2d": "stage1", "4d": "stage2a", "5d": "stage2b"}[d]]
        dual = {"new": D["fl"]["dual_fl"][d], "old": D["old"]["dual_fl"][d], "adam": D["upg"]["dual"][d],
                "pilot": D["pilotfl"]["dual_fl"][d]}
        audit = {"new": D["v3"], "old": D["oldv3"]}
        fails: dict[str, list[int]] = {}
        for name, x in audit.items():
            sweep = x["sr26_2_multi_period"]
            A.check(sweep["n_points"] == 4096, "audit size")
            fails[name] = []
            for s, m in zip(SEEDS, sweep["models"][d].values()):
                checks = m["slices"] + m["anniversary_checks"]
                bad = sum(not c["passed_strict"] for c in checks)
                A.check(len(m["slices"]) == 100 and len(m["anniversary_checks"]) == 18, "118 slices")
                A.check(bad == m["summary"]["n_slices_failing_strict"], f"{name} {d} s{s}: failing slices")
                A.check(m["passed_pde_residual"] and m["pde_rms_max"] == 5e-3, f"{name} {d} s{s}: residual gate")
                A.check(m["passed_all_gates"] == (name == "new"), f"{name} {d} s{s}: gate")
                fails[name].append(bad)
        A.check(fails["new"] == [0, 0, 0] and min(fails["old"]) >= 108, f"{d}: audit counts")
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
            brackets.setdefault(d, {})[name] = {
                "lo": lo, "hi": hi, "lower": g["lower_bound"], "upper": g["upper_bound"],
                "prices": prices, "inside": inside[name]}
            put(f"{name}.{d}.sd", f(sd[name]))
            put(f"{name}.{d}.gap", f(g["mean_gap_bps"], 1))
            put(f"{name}.{d}.gapse", f(1e4 * math.hypot(g["lower_se"], g["upper_se"]), 1))
            put(f"{name}.{d}.width", f(g["ci95_gap_bps"], 1))
        A.check(inside["new"] == [True] * 3 and inside["old"] == [True, True, False], f"{d}: seed inclusion")
        put(f"sdratio.{d}", f(sd["old"] / sd["new"], 1))
        put(f"dub.{d}", sg(1e4 * (dual["new"]["upper_bound"] - dual["old"]["upper_bound"]), 1))
        put(f"dlb.{d}", sg(1e4 * (dual["new"]["lower_bound"] - dual["old"]["lower_bound"]), 1))
        if d == "2d":
            slack = 1e4 * (dual["new"]["upper_bound"] - D["kill"]["grids"][2]["fd_inception_price"])
            put("ub.fd", sg(slack, 1))

        # one line per method, primary seed
        P = D["pilotfl"]["pinn" + d]["per_seed"]["2026"]
        ps = D["pilot"][f"{d}_s2026"]["new_pilot"]["summary"]
        A.check(ps["delta"]["n_checks"] == 512 * 136, "pilot audit used 512 points per slice")
        for label, name, e in (("Adam", "adam", None), (r"\texttt{rwf\_mlp}", "old", old["per_seed"]["2026"]),
                               ("soft-penalty pilot", "pilot", P), ("shape net", "new", new["per_seed"]["2026"])):
            src = adam if e is None else e
            h, oos, g = src["pinn_history"], src["oos"]["pinn"], dual[name]
            fail = {"adam": "--", "old": str(fails["old"][0]), "new": "0",
                    "pilot": f"{ps['n_slices_failing_strict']}$^\\dagger$"}[name]
            vrf = oos.get("variance_reduction_factor")
            main.append([dim_label(d) if name == "adam" else "", label, f(src["pinn_price"], 5),
                         f(sd[name]) if name in sd else "--", sci(h["mean_pde_rmse"]), sci(h["max_pde_rmse"]),
                         f"{f(oos['price'], 5)} ({f(1e4 * oos['std_err'], 1)})", "--" if vrf is None else f(vrf, 1),
                         f(g["mid_gap_bps"], 1) + ("$^\\ddagger$" if name == "adam" else ""),
                         f(g["gap_bps"], 1), fail, f(h["total_elapsed_sec"], 0)])
            put(f"{name}.{d}.time", f(h["total_elapsed_sec"], 0))
            put(f"{name}.{d}.price", f(src["pinn_price"], 5))
            put(f"{name}.{d}.pde", sci(h["mean_pde_rmse"]))
            put(f"{name}.{d}.pdemax", sci(h["max_pde_rmse"]))
            put(f"{name}.{d}.fail0", fail.replace(r"$^\dagger$", ""))
            if vrf is not None:
                put(f"{name}.{d}.vrf", f(vrf, 1))
        lo, hi = dual["pilot"]["ci95_interval"]
        D.setdefault("pilot_in", []).append(lo <= P["pinn_price"] <= hi)
        t = {n: x["pinn_history"]["total_elapsed_sec"] for n, x in
             (("new", new["per_seed"]["2026"]), ("old", old["per_seed"]["2026"]), ("adam", adam))}
        put(f"speed.{d}", f(t["new"] / t["old"], 2))
        put(f"speed.adam.{d}", f(t["new"] / t["adam"], 2))
        A.check({"2d": t["new"] < 0.6 * t["old"] and t["new"] > t["adam"], "4d": abs(t["new"] / t["old"] - 1) < 0.05,
                 "5d": 1.8 < t["new"] / t["old"] < 2.2}[d], f"{d}: runtime statement")

        for i, s in enumerate(SEEDS):
            a, b = old["per_seed"][s], new["per_seed"][s]
            mark = {True: r"\checkmark", False: r"$\times$"}
            seeds.append([dim_label(d) if i == 0 else "", s, f(a["pinn_price"], 5), mark[inside["old"][i]],
                          str(fails["old"][i]), f(b["pinn_price"], 5), mark[inside["new"][i]], str(fails["new"][i]),
                          f"{f(b['oos_price'], 5)} ({f(1e4 * b['oos']['pinn']['std_err'], 1)})",
                          f(b["oos"]["pinn"]["variance_reduction_factor"], 1),
                          sci(b["pinn_history"]["mean_pde_rmse"]), sci(b["pinn_history"]["max_pde_rmse"]),
                          f(a["pinn_history"]["total_elapsed_sec"], 0), f(b["pinn_history"]["total_elapsed_sec"], 0)])
            put(f"new.{d}.{s}.off", sg(1e4 * (b["pinn_price"] - b["oos_price"]), 1))
        if d == "2d":
            listing = [("Adam", "2026", adam)] + [(r"\texttt{rwf\_mlp}", s, old["per_seed"][s]) for s in SEEDS]
            listing += [("soft-penalty pilot", "2026", P)] + [("shape net", s, new["per_seed"][s]) for s in SEEDS]
            for i, (label, s, e) in enumerate(listing):
                A.close(e["pinn_vs_fd_bps"], 1e4 * abs(e["pinn_price"] - ref), f"2D {label} {s}: FD error", 1e-6)
                fdrows.append([label if i in (0, 1, 4, 5) else "", s, f(e["pinn_vs_fd_bps"])]
                              + [f(e[f"surface_err_{q}_bps"]) for q in ("median", "mean", "max")])
                if s == "2026":
                    for q in ("median", "mean", "max"):
                        key = {"Adam": "adam", "soft-penalty pilot": "pilot", "shape net": "new"}.get(label, "old")
                        put(f"{key}.surf.{q}", f(e[f"surface_err_{q}_bps"], 1))
            put("new.fdmax", f(max(new["per_seed"][s]["pinn_vs_fd_bps"] for s in SEEDS)))
            put("old.fdmax", f(max(old["per_seed"][s]["pinn_vs_fd_bps"] for s in SEEDS)))
            for key, e in (("new", new), ("old", old)):
                for s in ("2027", "2028"):
                    put(f"{key}.max.{s}", f(e["per_seed"][s]["surface_err_max_bps"], 1))
                med = [e["per_seed"][s]["surface_err_median_bps"] for s in SEEDS]
                put(f"{key}.medlo", f(min(med)))
                put(f"{key}.medhi", f(max(med)))
    A.check(D["pilot_in"] == [True, False, False], "pilot prices against their own brackets")
    inc = D["fl"]["plain_seed_inclusion"]
    A.check(inc["n_inside"] == inc["n_total"] == 9 and all(r["inside_ci95"] for r in inc["rows"]), "9/9 stored inclusion")
    n_old = sum(sum(x["old"]["inside"]) for x in brackets.values())
    put("inc.new", inc["n_inside"])
    put("inc.old", n_old)
    old_f = [int(r[4]) for r in seeds]
    put("aud.oldmin", min(old_f))
    put("aud.oldmax", max(old_f))
    put("aud.new", f"{sum(r[7] == '0' for r in seeds)}/9")
    worst = [m["summary"][g]["worst_value"] for x in D["v3"]["sr26_2_multi_period"]["models"].values()
             for m in x.values() for g in ("delta", "gamma", "va")]
    A.check(min(worst) > -1e-12, "worst audited value is round-off")
    put("aud.worst", sci(min(worst)).replace("{-", "{-"))
    old_g = [m["summary"]["gamma"]["worst_value"] for x in D["oldv3"]["sr26_2_multi_period"]["models"].values()
             for m in x.values()]
    put("aud.oldgamma", f(min(old_g), 1))
    pde = [m["summary"]["max_pde_rms"] for m in D["v3"]["sr26_2_multi_period"]["models"]["5d"].values()]
    put("aud.pde5", sci(max(pde)))
    FIGS["brackets"] = {"dims": brackets, "fd": D["kill"]["grids"][2]["fd_inception_price"]}
    table("main", "@{}llrrrrrrrrrr@{}",
          r"& Method & Price & \shortstack[r]{Seed SD\\(bps)} & \shortstack[r]{PDE RMS\\mean} & \shortstack[r]{PDE RMS\\max}"
          r" & \shortstack[r]{OOS value\\(SE, bps)} & \shortstack[r]{CV\\factor} & \shortstack[r]{Est.\ gap\\(bps)}"
          r" & \shortstack[r]{CI95\\width} & \shortstack[r]{Failing\\slices} & \shortstack[r]{Train\\(s)}",
          rows(main, (3, 7)))
    table("seeds", "@{}llrcrrcrrrrrrr@{}",
          r"&& \multicolumn{3}{c}{\texttt{rwf\_mlp}} & \multicolumn{7}{c}{shape net} & \multicolumn{2}{c@{}}{Train (s)} \\"
          "\n" r"\cmidrule(lr){3-5}\cmidrule(lr){6-12}\cmidrule(l){13-14}" "\n"
          r"& Seed & Price & In & Fail & Price & In & Fail & OOS (SE, bps) & CV & RMS mean & RMS max & \texttt{rwf} & shape",
          rows(seeds, (2, 5)))
    table("fd", "@{}llrrrr@{}",
          r"Method & Seed & $|\text{price error}|$ & Median & Mean & Max", rows(fdrows, (0, 3, 4)))


# --------------------------------------------- dual sensitivity, pilot, FD reference

def dual_bias() -> None:
    body, res = [], D["gap"]["plain"]
    for d in DIMS:
        x, s = res[d], res[d]["sensitivity"]
        A.close(x["pinn_price"], D["old"]["pinn" + d]["pinn_price"], f"gap study {d} used the earlier checkpoint")
        g, a, h = s["grid_65x31_vs_51x21_bps"], s["actions_81_vs_41_bps"], s["substeps_48_vs_24_bps"]
        A.check(g["mean_diff_bps"] + 1.96 * g["se_diff_bps"] < 0 < a["mean_diff_bps"] - 1.96 * a["se_diff_bps"],
                f"gap study {d}: signs of the grid and action shifts")
        A.check(abs(h["mean_diff_bps"]) < h["unpaired_se_diff_bps"], f"gap study {d}: substep shift not resolved")
        A.check(x["pilot"]["n_outer"] == 64 and x["final"]["n_outer"] == 384 and x["lb"]["n_paths"] == 600000, "sizes")
        cell = lambda v, e: f"{sg(v)} ({f(e)})"  # noqa: E731
        body.append([dim_label(d), cell(g["mean_diff_bps"], g["se_diff_bps"]), cell(a["mean_diff_bps"], a["se_diff_bps"]),
                     cell(h["mean_diff_bps"], h["unpaired_se_diff_bps"]),
                     f"{f(x['final']['mean_gap_bps'], 1)} ({f(x['final']['gap_se_bps'], 1)})",
                     f"{VALUES[f'old.{d}.gap']} ({VALUES[f'old.{d}.gapse']})",
                     f"{VALUES[f'new.{d}.gap']} ({VALUES[f'new.{d}.gapse']})"])
        put(f"bias.{d}.grid", sg(g["mean_diff_bps"], 1))
        put(f"bias.{d}.act", sg(a["mean_diff_bps"], 1))
    table("bias", "@{}lrrrrrr@{}",
          r"& \shortstack[r]{State grid\\$65\!\times\!31$ vs $51\!\times\!21$} & \shortstack[r]{Actions\\81 vs 41}"
          r" & \shortstack[r]{Substeps\\48 vs 24} & \shortstack[r]{Est.\ gap, study\\(\texttt{rwf\_mlp})}"
          r" & \shortstack[r]{Est.\ gap\\(\texttt{rwf\_mlp})} & \shortstack[r]{Est.\ gap\\(shape net)}", rows(body))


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
    put("set.studylb", n0(D["gap"]["plain"]["2d"]["lb"]["n_paths"]))
    put("set.studyub", D["gap"]["plain"]["2d"]["final"]["n_outer"])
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
FIG_VERSION = 5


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
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.75), layout="constrained")
    bps = lambda v: 1e4 * (v - 1)  # noqa: E731
    for p, d in zip(ax, DIMS):
        for y, (name, color) in enumerate((("new", BLUE), ("old", ORANGE))):
            b = x["dims"][d][name]
            p.plot([bps(b["lo"]), bps(b["hi"])], [y, y], color=color, lw=1.6, solid_capstyle="butt")
            p.plot([bps(b["lower"]), bps(b["upper"])], [y, y], color=color, lw=7, alpha=0.35, solid_capstyle="butt")
            for v, ok in zip(b["prices"], b["inside"]):
                p.plot(bps(v), y + 0.27, marker="v", ms=5.5, mfc=color if ok else "white", mec=color, mew=1.1, ls="")
        if d == "2d":
            p.axvline(bps(x["fd"]), color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=0)
            p.text(bps(x["fd"]) + 0.4, -0.52, "FD", fontsize=7.5, va="center")
        p.set(ylim=(-0.7, 1.6), yticks=(0, 1), title=dim_label(d), xlabel=r"$10^4(\mathrm{value}-1)$ (bps)")
        p.set_yticklabels(("shape net", "rwf_mlp") if d == "2d" else ("", ""))
        p.tick_params(axis="y", length=0)
        p.grid(axis="x")
    handles = [Line2D([], [], marker="v", ls="", mfc=MUTED, mec=MUTED, ms=5), Line2D([], [], marker="v", ls="", mfc="white", mec=MUTED, ms=5),
               Line2D([], [], color=MUTED, lw=7, alpha=0.35), Line2D([], [], color=MUTED, lw=1.6)]
    fig.legend(handles, ["seed price, inside", "seed price, outside", "lower to upper estimate", "CI95 limits"],
               loc="outside upper center", ncols=4, frameon=False, fontsize=7.5)
    save(fig, "brackets")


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
ALLOWED = {"1.5", "1.96", "0.10", "0.015", "0.20", "0.03", "0.04", "0.05", "0.15", "0.001"}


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="validate and compare with the files on disk, write nothing")
    args = ap.parse_args()
    for k, p in SOURCES.items():
        D[k] = json.loads((ROOT / p).read_text(encoding="utf-8"))
        A.check(bool(D[k]), p)
    for step in (architecture, submodularity, benchmark, dual_bias, pilot, settings, fd_reference):
        step()
    text = render()
    A.check(not re.search(r"\b(nan|inf|None)\b", text), "no nan, inf or None in the output")
    lint(text)
    if args.check:
        A.check(OUT.exists() and OUT.read_text(encoding="utf-8") == text, f"{OUT.name} is up to date")
        for name in FIGS:
            path = fig_path(name)
            A.check(path.exists() and digest(name).encode() in path.read_bytes(), f"{path.name} matches its source data")
    elif not [x for x in A.failures if not x.startswith(("paper", "table use", "figure", "hand-typed"))]:
        OUT.write_text(text, encoding="utf-8", newline="\n")
        draw()
    for x in A.failures:
        print("FAIL", x)
    print(f"[paper] {len(VALUES)} values, {len(TABLES)} tables, {len(FIGS)} figures from {len(SOURCES)} JSON files")
    print(f"[paper] assertions: {A.passed} passed, {len(A.failures)} failed")
    return 1 if A.failures else 0


if __name__ == "__main__":
    sys.exit(main())

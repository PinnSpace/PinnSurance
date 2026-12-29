"""Generate and validate every reported number in docs/pinnsurance_report.tex.

Reads the metric JSON files, recomputes the aggregates that can be recomputed
from stored rows, asserts the qualitative statements made in the prose, and
writes docs/generated_tables.tex. That file defines

    \\V{key}    one formatted number,
    \\Tab{name} one complete table body.

The report never types a result by hand. Run without arguments to regenerate,
or with --check to validate and confirm that the file on disk is up to date.

    python scripts/build_report_tables.py [--check]

Standard library only. No GPU, no torch, single-threaded.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "generated_tables.tex"
REPORT = DOCS / "pinnsurance_report.tex"

SOURCES = {
    "fl": "results/fltorch_metrics.json",
    "v3": "results/v3_modules_metrics.json",
    "base": "results/metrics.json",
    "upg": "results/upgrades_metrics.json",
    "gap": "results_exp_gap/gap_tightening_metrics.json",
    "pilot": "results_exp_plain/plain_pilot_comparison.json",
    "pilotfl": "results_exp_plain/fltorch_metrics.json",
    "frozen": "results_exp_ratchet/frozen_counterfactual_300k.json",
    "old": "results_exp_ratchet/old_ratchet4d_backup.json",
}
SEEDS = ("2026", "2027", "2028")
DIMS = ("2d", "4d", "5d")
DIMLABEL = {"2d": "2D BS", "4d": "4D Heston+HW", "5d": "5D Heston+HW+CIR"}


class Audit:
    """Counts assertions and keeps the failures."""

    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []
        self.missing = 0
        self.nonfinite = 0

    def check(self, ok: bool, msg: str) -> None:
        if ok:
            self.passed += 1
        else:
            self.failures.append(msg)

    def close(self, a: float, b: float, msg: str, tol: float = 1e-9) -> None:
        self.check(math.isclose(a, b, rel_tol=tol, abs_tol=tol), f"{msg}: {a!r} != {b!r}")


A = Audit()
DATA: dict[str, Any] = {}
VALUES: dict[str, str] = {}
TABLES: dict[str, str] = {}


def get(src: str, *path: Any) -> Any:
    """Fetch a value. A missing key or a null/NaN number is an audit failure."""
    node = DATA[src]
    for key in path:
        try:
            node = node[key]
        except (KeyError, IndexError, TypeError):
            A.missing += 1
            A.failures.append(f"missing key {src}:{'/'.join(map(str, path))}")
            return float("nan")
    if node is None or (isinstance(node, float) and not math.isfinite(node)):
        A.nonfinite += 1
        A.failures.append(f"non-finite value {src}:{'/'.join(map(str, path))}")
        return float("nan")
    A.passed += 1
    return node


# --------------------------------------------------------------- formatting
def _finite(x: float) -> float:
    if not math.isfinite(x):
        A.nonfinite += 1
        A.failures.append("tried to format a non-finite number")
    return x


def _minus(s: str) -> str:
    return s.replace("-", r"\ensuremath{-}").replace("+", r"\ensuremath{+}")


def fx(x: float, nd: int = 1) -> str:
    s = f"{_finite(x):.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return _minus(s)


def sg(x: float, nd: int = 1) -> str:
    return _minus(f"{_finite(x):+.{nd}f}")


def pr(x: float) -> str:
    return fx(x, 5)


def big(x: float, nd: int = 0) -> str:
    return _minus(f"{_finite(x):,.{nd}f}").replace(",", "{,}")


def sci(x: float, nd: int = 2) -> str:
    m, e = f"{_finite(x):.{nd}e}".split("e")
    return rf"\ensuremath{{{m}\times10^{{{int(e)}}}}}"


def pm(a: str, b: str) -> str:
    return rf"{a}\,\ensuremath{{\pm}}\,{b}"


def iv(lo: str, hi: str) -> str:
    return f"[{lo}, {hi}]"


def setv(key: str, text: str) -> None:
    A.check(key not in VALUES, f"duplicate value key {key}")
    VALUES[key] = text


def rows(lines: Iterable[Iterable[str]]) -> str:
    return "\n".join(" & ".join(cells) + r" \\" for cells in lines)


def table(name: str, spec: str, head: str, body: str) -> None:
    TABLES[name] = (
        rf"\begin{{tabular}}{{{spec}}}" + "\n\\toprule\n" + head + " \\\\\n\\midrule\n"
        + body + "\n\\bottomrule\n\\end{tabular}"
    )


def mean(v: Iterable[float]) -> float:
    return statistics.fmean(v)


# ----------------------------------------------------------------- sections
def spec_defaults() -> None:
    """Contract and market defaults, read from the source by AST (no import)."""
    tree = ast.parse((ROOT / "src/pinnsurance/specs.py").read_text(encoding="utf-8"))
    found: dict[str, dict[str, Any]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            found[node.name] = {
                s.target.id: ast.literal_eval(s.value)
                for s in node.body
                if isinstance(s, ast.AnnAssign) and s.value is not None and isinstance(s.target, ast.Name)
            }
    c, b, h, m, d, p = (found[k] for k in (
        "GMWBContract", "BlackScholesParams", "HestonHWParams", "MortalityParams", "DomainBounds", "PINOParamRanges"))
    A.check(c["maturity"] == 10.0 and c["n_periods"] == 10, "contract is ten annual periods")
    A.check(2 * h["kappa_v"] * h["theta_v"] > h["xi"] ** 2, "default Feller condition")
    g = lambda x: _minus(f"{x:g}")
    table("params", "@{}llll@{}", "Block & Symbols & Values & Used in", rows([
        ("Contract", r"$T,M,g,\alpha,\kappa$",
         f"{g(c['maturity'])}, {c['n_periods']}, {g(c['guaranteed_rate'])}, {g(c['fee_rate'])}, {g(c['surrender_penalty'])}", "all"),
        ("Black--Scholes", r"$r,\sigma$", f"{g(b['r'])}, {g(b['sigma'])}", "2D"),
        ("Heston", r"$v_0,\kappa_v,\theta_v,\xi$",
         f"{g(h['v0'])}, {g(h['kappa_v'])}, {g(h['theta_v'])}, {g(h['xi'])}", "4D, 5D, 10D"),
        ("Hull--White (constant $\\theta_r$)", r"$r_0,\kappa_r,\theta_r,\sigma_r$",
         f"{g(h['r0'])}, {g(h['kappa_r'])}, {g(h['theta_r'])}, {g(h['sigma_r'])}", "4D, 5D, 10D"),
        ("Correlation", r"$\rho_{Sv},\rho_{Sr},\rho_{vr}$",
         f"{g(h['rho_sv'])}, {g(h['rho_sr'])}, {g(h['rho_vr'])}", "4D, 5D, 10D"),
        ("CIR mortality", r"$\bar\mu_0,b_\mu,\kappa_\mu,\sigma_\mu$",
         f"{g(m['mu_bar0'])}, {g(m['gompertz_b'])}, {g(m['kappa_mu'])}, {g(m['sigma_mu'])}", "5D"),
        ("State domain", r"$w,a,v,r,\mu$",
         f"[{g(d['w_min'])}, {g(d['w_max'])}], [{g(d['a_min'])}, {g(d['a_max'])}], [{g(d['v_min'])}, {g(d['v_max'])}], "
         f"[{g(d['r_min'])}, {g(d['r_max'])}], [{g(d['mu_min'])}, {g(d['mu_max'])}]", "PDE, PINN"),
        ("PINO parameter box", r"$\alpha,g,\kappa,x_0,\rho_{Sv}$",
         ", ".join(f"[{g(p[k][0])}, {g(p[k][1])}]" for k in ("alpha", "g", "kappa", "x0", "rho_sv")), "10D"),
    ]))


def fd_convergence() -> None:
    fd = DATA["v3"]["fd_convergence"]
    grids, orders = fd["grids"], fd["observed_orders"]
    body = []
    for i, g in enumerate(grids):
        get("v3", "fd_convergence", "grids", i, "inception_price")
        kink = g["guarantee_kink_offset_cells"]
        body.append((
            r"$" + r"\times".join(map(str, g["grid"])) + "$", fx(g["inception_price"], 7),
            "--" if g["step_diff_bps"] is None else fx(g["step_diff_bps"], 3),
            "--" if orders[i] is None else fx(orders[i], 2),
            "half cell" if kink > 0.4 else "on node", fx(g["elapsed_sec"], 2)))
        if i:
            A.close(1e4 * (g["inception_price"] - grids[i - 1]["inception_price"]), g["step_diff_bps"],
                    f"FD step difference level {i}", 1e-6)
        if i > 1:
            ratio = abs(grids[i - 1]["step_diff_bps"] / g["step_diff_bps"])
            # The two coarsest grids are not exactly nested in n_a, hence the tolerance.
            A.close(math.log2(ratio), orders[i], f"FD observed order level {i}", 1e-2 if i == 2 else 1e-6)
    table("fd", "@{}lrrrlr@{}",
          r"Grid ($n_w\times n_a\times n_\tau$) & Price & Step (bps) & Order & Kink $w=G$ & Time (s)", rows(body))
    std = fd["standard_grid"]
    A.check(len(grids) == 5, "five FD levels")
    A.check(fd["second_order_regime_observed"] is False, "FD study reports no confirmed second-order regime")
    setv("fd.ord.first", fx(orders[2], 2)); setv("fd.ord.kink", fx(orders[3], 2)); setv("fd.ord.last", fx(orders[4], 2))
    setv("fd.rich", sg(get("v3", "fd_convergence", "standard_grid", "inception_err_vs_richardson_bps"), 3))
    setv("fd.rich.price", fx(fd["richardson_price"], 7))
    setv("fd.finest", sg(std["inception_err_vs_finest_bps"], 3))
    setv("fd.surfmax", fx(std["surface_max_err_vs_finest_bps"], 3))
    setv("fd.surfmed", fx(std["surface_median_err_vs_finest_bps"], 4))
    setv("fd.step4", fx(grids[3]["step_diff_bps"], 3)); setv("fd.step5", fx(grids[4]["step_diff_bps"], 3))
    A.check(grids[3]["step_diff_bps"] > 0.05 > grids[4]["step_diff_bps"], "FD: only the last step is below 0.05 bps")
    st = fd["sensitivity"]["studies"]
    names = {"n_w": "$n_w$", "n_tau": r"$n_\tau$", "n_a": "$n_a$", "n_gamma": r"$n_\gamma$"}
    body = []
    for k, lab in names.items():
        lv, df = st[k]["levels"], st[k]["diff_vs_finest_bps"]
        A.check(len(lv) == len(df) and df[-1] == 0.0, f"FD isolated study {k}")
        body.append((lab, ", ".join(map(str, lv)), ", ".join(fx(x, 4 if abs(x) < 0.01 else 3) for x in df[:-1]),
                     fx(st[k]["last_step_bps"], 4)))
    table("fdiso", "@{}lllr@{}", "Axis & Levels & Price minus finest level (bps) & Last step (bps)", rows(body))


def plain_pinn() -> None:
    fd_price = get("fl", "pinn2d", "fd_price")
    setv("fd.price", fx(fd_price, 6))
    body = []
    for d in DIMS:
        s = f"pinn{d}"
        ivl = get("fl", "dual_fl", d, "ci95_interval")
        for sd in SEEDS:
            r = DATA["fl"][s]["per_seed"][sd]
            p, o = get("fl", s, "per_seed", sd, "pinn_price"), get("fl", s, "per_seed", sd, "oos_price")
            se = get("fl", s, "per_seed", sd, "oos", "pinn", "std_err")
            z = (p - o) / se
            body.append((DIMLABEL[d] if sd == "2026" else "", sd, pr(p), pm(pr(o), fx(1e4 * se, 1)),
                         sg(1e4 * (p - o)), sg(z), sci(r["mean_pde_rmse"]),
                         fx(r["surface_err_median_bps"]) if d == "2d" else "--",
                         "yes" if ivl[0] <= p <= ivl[1] else "no"))
            setv(f"{s}.{sd}.gap", sg(1e4 * (p - o))); setv(f"{s}.{sd}.z", sg(z)); setv(f"{s}.{sd}.p", pr(p))
        m = DATA["fl"][s]["multi_seed_summary"]
        prices = [DATA["fl"][s]["per_seed"][sd]["pinn_price"] for sd in SEEDS]
        A.close(mean(prices), m["pinn_price"]["mean"], f"{s} seed mean")
        A.close(statistics.stdev(prices), m["pinn_price"]["std"], f"{s} seed std", 1e-7)
        setv(f"{s}.mean", pr(m["pinn_price"]["mean"])); setv(f"{s}.sdbps", fx(1e4 * m["pinn_price"]["std"]))
        setv(f"{s}.oosmean", pr(m["oos_price"]["mean"])); setv(f"{s}.oossd", fx(1e4 * m["oos_price"]["std"]))
        setv(f"{s}.pde", sci(m["mean_pde_rmse"]["mean"]))
        body.append(("", r"\emph{mean}", pr(m["pinn_price"]["mean"]), pr(m["oos_price"]["mean"]), "",
                     "", sci(m["mean_pde_rmse"]["mean"]),
                     fx(m["surface_err_median_bps"]["mean"]) if d == "2d" else "--", ""))
        body.append((r"\addlinespace[1pt]", r"\emph{std (bps)}", fx(1e4 * m["pinn_price"]["std"]),
                     fx(1e4 * m["oos_price"]["std"]), "", "", "", "", ""))
        inside = [ivl[0] <= p <= ivl[1] for p in prices]
        A.check(inside[0] and not inside[2], f"{d}: seed 2026 inside and seed 2028 outside the seed-2026 interval")
        hp = DATA["gap"]["plain"][d]["final"]["ci95_interval"]
        A.check(hp[0] <= prices[0] <= hp[1] and not hp[0] <= prices[2] <= hp[1], f"{d}: same for high-precision interval")
    text = rows(body).replace(r"\addlinespace[1pt] &", "&")
    table("plain", "@{}llrrrrrrc@{}",
          r"Model & Seed & PINN price & OOS value $\pm$ SE (bps) & PINN$-$OOS & $z$ & PDE RMSE & 2D med. & In CI",
          re.sub(r"(\\emph\{std \(bps\)\}[^\n]*)\n", r"\1\n\\addlinespace\n", text))
    r5 = DATA["fl"]["pinn5d"]["per_seed"]["2028"]
    A.check((r5["pinn_price"] - r5["oos_price"]) / r5["oos"]["pinn"]["std_err"] < -4, "5D seed 2028 breaches its own lower bound")
    setv("p2.err", fx(get("fl", "pinn2d", "pinn_vs_fd_bps"), 2))
    e = DATA["fl"]["pinn2d"]["multi_seed_summary"]["pinn_vs_fd_bps"]
    setv("p2.errmean", fx(e["mean"], 2)); setv("p2.errmin", fx(e["min"], 2)); setv("p2.errmax", fx(e["max"], 2))
    setv("p2.med", fx(get("fl", "pinn2d", "surface_err_median_bps"), 2)); setv("p2.max", fx(get("fl", "pinn2d", "surface_err_max_bps")))
    A.close(1e4 * abs(DATA["fl"]["pinn2d"]["pinn_price"] - fd_price), DATA["fl"]["pinn2d"]["pinn_vs_fd_bps"], "2D FD error", 1e-7)

    # Architecture: RWF layers carry V, s and b.
    cfg = DATA["fl"]["pinn2d"]["per_seed"]["2026"]["config"]
    h, layers = cfg["hidden_dim"], cfg["num_layers"]

    def n_params(n_in: int, width: int, depth: int) -> int:
        return (width * n_in + 2 * width) + (depth - 1) * (width * width + 2 * width) + (width + 2)

    A.check(n_params(3, h, layers) == get("v3", "pinn_convergence", "results", 0, "n_params"), "2D parameter count")
    for d, n in (("2d", 3), ("4d", 5), ("5d", 6)):
        setv(f"np.{d}", big(n_params(n, h, layers)))
    setv("np.v4", big(n_params(10, 56, 3)))
    setv("arch.h", str(h)); setv("arch.l", str(layers))
    setv("arch.pde", big(cfg["n_pde"])); setv("arch.term", big(cfg["n_term"])); setv("arch.bc", str(cfg["n_bc"]))
    setv("arch.noarb", big(cfg["n_no_arb"]))

    body = []
    adam = {"2d": ("stage1", "2d"), "4d": ("stage2a", "4d"), "5d": ("stage2b", "5d")}
    for d in DIMS:
        ah, fh = DATA["base"][adam[d][0]]["pinn_history"], DATA["fl"][f"pinn{d}"]["pinn_history"]
        for lab, hist, price, gp in (
                ("Adam", ah, get("base", adam[d][0], "pinn_price"), get("upg", "dual", d, "gap_bps")),
                ("FL--LM", fh, DATA["fl"][f"pinn{d}"]["pinn_price"], get("fl", "dual_fl", d, "ci95_gap_bps"))):
            body.append((DIMLABEL[d] if lab == "Adam" else "", lab, pr(price), sci(hist["mean_pde_rmse"]),
                         sci(hist["max_pde_rmse"]), fx(hist["total_elapsed_sec"]), fx(gp)))
        q = fh["mean_pde_rmse"] / ah["mean_pde_rmse"]
        setv(f"adam.{d}.pde", sg(100 * (q - 1))); setv(f"adam.{d}.maxpde", sg(100 * (fh["max_pde_rmse"] / ah["max_pde_rmse"] - 1)))
        setv(f"adam.{d}.time", fx(fh["total_elapsed_sec"] / ah["total_elapsed_sec"], 2))
        setv(f"adam.{d}.gap", fx(DATA["upg"]["dual"][d]["gap_bps"]))
        A.check((q > 1) == (d == "2d"), f"{d}: LM residual is higher in 2D and lower in 4D/5D")
        A.check(fh["total_elapsed_sec"] > ah["total_elapsed_sec"], f"{d}: LM trains longer than Adam")
    table("adam", "@{}llrrrrr@{}",
          r"Model & Optimizer & Price & Mean PDE RMSE & Max PDE RMSE & Train (s) & 95\% width (bps)", rows(body))
    setv("adam.2d.med", fx(get("base", "stage1", "surface_err_median_bps"), 2))
    A.check(DATA["base"]["stage1"]["surface_err_median_bps"] < DATA["fl"]["pinn2d"]["surface_err_median_bps"],
            "Adam has the lower 2D surface median")

    ab = DATA["v3"]["ablation"]["results"]
    A.check(DATA["v3"]["ablation"]["best_by_median_bps"] == "rwf_mlp", "rwf_mlp has the lowest ablation median")
    best = {r["name"]: r for r in ab}
    for k in ("mlp", "rwf_mlp", "modified_mlp", "fourier_mlp"):
        setv(f"abl.{k.replace('_', '')}", fx(best[k]["fd_median_bps"]))
    pc = DATA["v3"]["pinn_convergence"]["results"]
    setv("pc.first", str(pc[0]["n_pde"])); setv("pc.last", big(pc[-1]["n_pde"]))
    setv("pc.pde0", sci(pc[0]["pde_rmse"])); setv("pc.pde1", sci(pc[-1]["pde_rmse"]))
    setv("pc.med0", fx(pc[0]["surface_median_bps"], 2)); setv("pc.med1", fx(pc[-1]["surface_median_bps"], 2))


def dual_gaps() -> None:
    body = []
    for study in ("std", "hp"):
        for d in DIMS:
            q = DATA["fl"]["dual_fl"][d] if study == "std" else DATA["gap"]["plain"][d]["final"]
            lb, ls, ub, us = q["lower_bound"], q["lower_se"], q["upper_bound"], q["upper_se"]
            lo, hi = q["ci95_interval"]
            A.close(lb - 1.96 * ls, lo, f"{study} {d} lower limit", 1e-6)
            A.close(ub + 1.96 * us, hi, f"{study} {d} upper limit", 1e-6)
            A.close(1e4 * (hi - lo), q["ci95_gap_bps"], f"{study} {d} width", 1e-6)
            A.close(1e4 * (ub - lb), q["mean_gap_bps"], f"{study} {d} mean gap", 1e-6)
            A.check(q["point_in_interval"] and lo <= q["point_estimate"] <= hi, f"{study} {d} inside")
            body.append((("Standard" if study == "std" else "High precision") if d == "2d" else "", DIMLABEL[d],
                         pm(fx(lb, 6), fx(1e4 * ls, 2)), pm(fx(ub, 6), fx(1e4 * us, 2)),
                         fx(q["mean_gap_bps"], 1), fx(q["ci95_gap_bps"], 1), "yes"))
            setv(f"{study}.{d}.ci", fx(q["ci95_gap_bps"])); setv(f"{study}.{d}.mg", fx(q["mean_gap_bps"]))
        n = {DATA["fl"]["dual_fl"][d]["n_outer"] if study == "std" else DATA["gap"]["plain"][d]["final"]["n_outer"] for d in DIMS}
        A.check(len(n) == 1, f"{study}: common outer-path count")
        setv(f"{study}.nouter", str(n.pop()))
    setv("std.nlb", big(DATA["fl"]["pinn2d"]["oos"]["pinn"]["n_paths"])); setv("hp.nlb", big(get("gap", "plain", "2d", "lb", "n_paths")))
    lines = rows(body).split("\n")
    table("dual", "@{}llrrrrc@{}",
          r"Study & Model & $\widehat L\pm$ SE (bps) & $\widehat U\pm$ SE (bps) & $\widehat U-\widehat L$ & 95\% width & PINN in",
          "\n".join(lines[:3]) + "\n\\addlinespace\n" + "\n".join(lines[3:]))

    body = []
    for d in (*DIMS, "ratchet"):
        if d == "ratchet":
            s = DATA["gap"]["ratchet_4d_sensitivity"]; lab = "4D ratchet"; gk = "grid_65x33_vs_51x25_bps"; key = "r"
        else:
            s = DATA["gap"]["plain"][d]["sensitivity"]; lab = DIMLABEL[d]; gk = "grid_65x31_vs_51x21_bps"; key = d
        g, a, b = s[gk], s["actions_81_vs_41_bps"], s["substeps_48_vs_24_bps"]
        cells = [lab]
        for nm, q, e in (("g", g, g["se_diff_bps"]), ("a", a, a["se_diff_bps"]), ("s", b, b["unpaired_se_diff_bps"])):
            _finite(q["mean_diff_bps"]); _finite(e)
            cells.append(pm(sg(q["mean_diff_bps"], 2), fx(e, 2)))
            setv(f"sens.{key}.{nm}", pm(sg(q["mean_diff_bps"], 2), fx(e, 2)))
        body.append(cells)
        A.check(g["mean_diff_bps"] < -3 * g["se_diff_bps"], f"{lab}: grid refinement lowers UB by more than 3 SE")
        A.check(a["mean_diff_bps"] > 2 * a["se_diff_bps"], f"{lab}: action refinement raises UB by more than 2 SE")
        A.check(abs(b["mean_diff_bps"]) < 1.96 * b["unpaired_se_diff_bps"], f"{lab}: substep shift is not resolved")
        A.check(abs(g["mean_diff_bps"]) > (3 if d == "ratchet" else 1), f"{lab}: misses the R1-M1 refinement gate")
    table("sens", "@{}lrrr@{}", r"Model & State grid & Action grid ($41\to81$) & Substeps ($24\to48$, unpaired SE)", rows(body))
    for d in ("4d", "5d"):
        p = DATA["gap"]["plain"][d]["pilot"]
        setv(f"pilot.{d}.a", fx(p["baseline_se_bps"], 2)); setv(f"pilot.{d}.b", fx(p["improved_se_bps"], 2))


def plain_pilot() -> None:
    body, ratios = [], []
    accuracy = {
        "2d_s2026": ("2D med.\\ surface", DATA["fl"]["pinn2d"]["surface_err_median_bps"], DATA["pilotfl"]["pinn2d"]["surface_err_median_bps"]),
    }
    for run, d, sd in (("4d_s2026", "4d", "2026"), ("5d_s2026", "5d", "2026"), ("5d_s2028", "5d", "2028")):
        o, n = DATA["fl"][f"pinn{d}"]["per_seed"][sd], DATA["pilotfl"][f"pinn{d}"]["per_seed"][sd]
        accuracy[run] = ("PINN$-$OOS", 1e4 * (o["pinn_price"] - o["oos_price"]), 1e4 * (n["pinn_price"] - n["oos_price"]))
    for run, lab in (("2d_s2026", "2D, 2026"), ("4d_s2026", "4D, 2026"), ("5d_s2026", "5D, 2026"), ("5d_s2028", "5D, 2028")):
        o, n = get("pilot", run, "old_results", "summary"), get("pilot", run, "new_pilot", "summary")
        go, gn = o["gamma"]["worst_value"], n["gamma"]["worst_value"]
        ratios.append(go / gn)
        nm, ao, an = accuracy[run]
        body.append((lab, fx(go, 2), fx(gn, 2), fx(go / gn) + r"$\times$", f"{o['n_slices_failing_99pct']}", f"{n['n_slices_failing_99pct']}",
                     nm, sg(ao) if "OOS" in nm else fx(ao), sg(an) if "OOS" in nm else fx(an)))
        key = run.replace("_s", ".")
        setv(f"pil.{key}.old", sg(ao)); setv(f"pil.{key}.new", sg(an))
    table("pilot", "@{}lrrrrrlrr@{}",
          r"& \multicolumn{3}{c}{Worst $\Gamma$} & \multicolumn{2}{c}{Failing slices} & \multicolumn{3}{c}{Accuracy (bps)} \\"
          "\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-9}\n"
          r"Run & Ref. & Pilot & Ratio & Ref. & Pilot & Metric & Ref. & Pilot", rows(body))
    setv("pil.rmin", f"{min(ratios):.0f}"); setv("pil.rmax", f"{max(ratios):.0f}")
    pd = DATA["pilotfl"]["dual_fl"]
    for d in DIMS:
        setv(f"pil.{d}.ci", fx(pd[d]["ci95_gap_bps"]))
        A.check(pd[d]["ci95_gap_bps"] > DATA["fl"]["dual_fl"][d]["ci95_gap_bps"], f"pilot {d}: wider interval")
    A.check(pd["2d"]["point_in_interval"] and not pd["4d"]["point_in_interval"] and not pd["5d"]["point_in_interval"],
            "pilot: 4D and 5D prices fall outside their own intervals")
    A.check(abs(accuracy["5d_s2028"][2]) < abs(accuracy["5d_s2028"][1]), "pilot improves the 5D seed 2028 price gap")
    for d in DIMS:
        for sd, r in DATA["fl"][f"pinn{d}"]["per_seed"].items():
            A.check(r["config"]["n_no_arb"] == 1024, f"{d}/{sd}: headline run used 1024 shape rows")
    # The script preset has moved to the pilot settings. Read it statically.
    tree = ast.parse((ROOT / "scripts/run_fltorch_benchmarks.py").read_text(encoding="utf-8"))
    preset = None
    for node in tree.body:
        tgt = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        if isinstance(tgt, ast.Name) and tgt.id == "FLTORCH_PRESETS":
            for k, v in zip(node.value.keys, node.value.values):
                if ast.literal_eval(k) == "standard":
                    for kk, vv in zip(v.keys, v.values):
                        if ast.literal_eval(kk) == "pinn2d":
                            preset = {ast.literal_eval(a): b.value for a, b in zip(vv.keys, vv.values) if isinstance(b, ast.Constant)}
    A.check(preset is not None and preset["n_no_arb"] == 2048, "standard preset currently holds the pilot shape settings")


def ratchet() -> None:
    new, old, frz = DATA["fl"]["ratchet4d"], DATA["old"], DATA["frozen"]["rows"]
    body = []
    for r in frz:
        A.close(1e4 * (r["oos_on"] - r["oos_off"]), r["paired_lift_bps"], f"frozen lift {r['seed']}", 1e-6)
        A.check(r["n_paths"] == 300000, "300k frozen paths")
        A.check(r["paired_lift_bps"] > 60 * r["paired_lift_se_bps"], f"frozen lift {r['seed']} exceeds 60 SE")
        A.check(r["pinn_off"] == r["pinn_on"], f"frozen network price unchanged {r['seed']}")
        body.append((str(r["seed"]), fx(r["oos_off"], 6), fx(r["oos_on"], 6),
                     pm(sg(r["paired_lift_bps"], 2), fx(r["paired_lift_se_bps"], 2)),
                     sg(r["pinn_minus_oos_off_bps"]), sg(r["pinn_minus_oos_on_bps"])))
        setv(f"frz.{r['seed']}", pm(sg(r["paired_lift_bps"], 2), fx(r["paired_lift_se_bps"], 2)))
    table("frozen", "@{}lrrrrr@{}",
          r"Seed & Value, DP off & Value, DP on & Paired lift (bps) & PINN$-$value, off & PINN$-$value, on", rows(body))

    def slice_dom(r: dict) -> tuple[int, float]:
        d = [1e4 * (x - y) for x, y in zip(r["value_slices"]["ratchet_4d"], r["value_slices"]["plain_4d"])]
        return sum(x < 0 for x in d), min(d)

    so, sn = old["multi_seed_summary"], new["multi_seed_summary"]
    for key in ("fl_2d_ratchet_vs_fd_bps", "fl_4d_ratchet_price", "fl_4d_ratchet_oos_price", "pinn_vs_own_oos_gap_bps"):
        for lab, s, src in (("old", so, old), ("new", sn, new)):
            vals = [src["per_seed"][sd][key] for sd in SEEDS]
            A.close(mean(vals), s[key]["mean"], f"ratchet {lab} {key} mean", 1e-9)

    def ms(s: dict, k: str, nd: int = 1, scale: float = 1.0, signed: bool = False) -> str:
        f = sg if signed else fx
        return pm(f(scale * s[k]["mean"], nd), fx(scale * s[k]["std"], nd))

    def price(s: dict, k: str) -> str:
        return pm(pr(s[k]["mean"]), fx(1e4 * s[k]["std"], 1))

    own_fd = {}
    for lab, s, src in (("old", so, old), ("new", sn, new)):
        d = [1e4 * (src["per_seed"][sd]["fl_4d_ratchet_oos_price"] - src["per_seed"][sd]["fl_4d_fd_policy_oos_price"]) for sd in SEEDS]
        A.check(all(x > 0 for x in d) if lab == "new" else all(x < 0 for x in d), f"{lab}: sign of own minus FD-policy value, 3/3 seeds")
        own_fd[lab] = mean(d)
    dn = [new["per_seed"][sd]["fl_4d_ratchet_dual"] for sd in SEEDS]
    od = old["per_seed"]["2026"]["fl_4d_ratchet_dual"]
    A.check(not od["point_in_interval"] and "fl_4d_ratchet_dual" not in old["per_seed"]["2027"], "old dual exists for one seed, outside")
    A.check(all(q["point_in_interval"] for q in dn), "new ratchet prices inside for 3/3 seeds")
    so_dom, sn_dom = [slice_dom(old["per_seed"][s]) for s in SEEDS], [slice_dom(new["per_seed"][s]) for s in SEEDS]
    dom = [new["per_seed"][s]["ratchet_dominance"] for s in SEEDS]
    for s, a, q in zip(SEEDS, sn_dom, dom):
        A.check(a[0] == q["slice"]["n_violations"], f"slice dominance count {s}")
        A.check(q["n_grid"] == 2196, "2196-point dominance grid")
    j = "/".join
    table("rbefore", "@{}lrr@{}", "Quantity (three seeds, mean $\\pm$ std) & Before DP & After DP and retraining", rows([
        ("2D ratchet $|$PINN$-$FD$|$ (bps)", ms(so, "fl_2d_ratchet_vs_fd_bps"), ms(sn, "fl_2d_ratchet_vs_fd_bps")),
        ("4D ratchet PINN price (std in bps)", price(so, "fl_4d_ratchet_price"), price(sn, "fl_4d_ratchet_price")),
        ("4D own-policy OOS value (std in bps)", price(so, "fl_4d_ratchet_oos_price"), price(sn, "fl_4d_ratchet_oos_price")),
        ("4D value of the 2D-FD policy (std in bps)", price(so, "fl_4d_fd_policy_oos_price"), price(sn, "fl_4d_fd_policy_oos_price")),
        ("Own policy minus 2D-FD policy (bps)", sg(own_fd["old"]), sg(own_fd["new"])),
        ("PINN minus own-policy value (bps)", ms(so, "pinn_vs_own_oos_gap_bps", signed=True), ms(sn, "pinn_vs_own_oos_gap_bps", signed=True)),
        ("Option value, own-policy OOS (bps)", ms(so, "ratchet_option_value_4d_oos_bps", signed=True), ms(sn, "ratchet_option_value_4d_oos_bps", signed=True)),
        ("Seeds with a dual interval / PINN inside", "1 / 0", "3 / 3"),
        ("95\\% interval width (bps), by seed", fx(od["gap_bps"]) + " / -- / --", j(f" {fx(q['gap_bps'])} " for q in dn).strip()),
        ("$V_R<V_P$ on the 61-point slice, by seed", j(f" {a[0]} " for a in so_dom).strip(), j(f" {a[0]} " for a in sn_dom).strip()),
        ("Worst slice violation (bps)", fx(min(a[1] for a in so_dom)), fx(min(a[1] for a in sn_dom))),
        ("$V_R<V_P$ on the 2{,}196-point grid, by seed", "not measured", j(f" {q['n_violations']} " for q in dom).strip()),
        ("Worst grid violation (bps), by seed", "not measured", j(f" {fx(q['worst_violation_bps'])} " for q in dom).strip()),
    ]))
    body = []
    for sd, q, dm in zip(SEEDS, dn, dom):
        r = new["per_seed"][sd]; jt = r["ratchet_option_value_joint"]["ci95_bps"]; pl = r["fl_4d_plain_dual"]
        A.close(1e4 * (q["ci95_interval"][0] - pl["ci95_interval"][1]), jt[0], f"joint bracket low {sd}", 1e-6)
        A.close(1e4 * (q["ci95_interval"][1] - pl["ci95_interval"][0]), jt[1], f"joint bracket high {sd}", 1e-6)
        body.append((sd, pr(r["fl_4d_ratchet_price"]), pm(pr(q["lower_bound"]), fx(1e4 * q["lower_se"], 1)),
                     pm(pr(q["upper_bound"]), fx(1e4 * q["upper_se"], 1)), iv(pr(q["ci95_interval"][0]), pr(q["ci95_interval"][1])),
                     fx(q["gap_bps"]), iv(sg(jt[0]), sg(jt[1]))))
        setv(f"r.{sd}.ci", fx(q["gap_bps"])); setv(f"r.{sd}.dom", str(dm["n_violations"])); setv(f"r.{sd}.worst", fx(dm["worst_violation_bps"]))
    table("rdual", "@{}lrrrrrr@{}",
          r"Seed & PINN & $\widehat L\pm$ SE (bps) & $\widehat U\pm$ SE (bps) & 95\% interval & Width & Option bracket (bps)", rows(body))
    jl = [new["per_seed"][s]["ratchet_option_value_joint"]["ci95_bps"] for s in SEEDS]
    setv("r.jlo", sg(min(x[0] for x in jl), 0)); setv("r.jhi", sg(max(x[1] for x in jl), 0))
    setv("r.ownfd.old", sg(own_fd["old"])); setv("r.ownfd.new", sg(own_fd["new"]))
    setv("r.2d.old", fx(so["fl_2d_ratchet_vs_fd_bps"]["mean"])); setv("r.2d.new", fx(sn["fl_2d_ratchet_vs_fd_bps"]["mean"]))
    setv("r.over.old", ms(so, "pinn_vs_own_oos_gap_bps", signed=True)); setv("r.over.new", ms(sn, "pinn_vs_own_oos_gap_bps", signed=True))
    setv("r.sd.old", fx(1e4 * so["fl_4d_ratchet_price"]["std"])); setv("r.sd.new", fx(1e4 * sn["fl_4d_ratchet_price"]["std"]))
    setv("r.fdopt", sg(get("fl", "ratchet4d", "fd_2d_ratchet_option_value_bps")))
    setv("r.fdr", pr(new["fd_2d_ratchet_price"])); setv("r.fdp", pr(new["fd_2d_plain_price"]))
    setv("r.optpinn", ms(sn, "ratchet_option_value_4d_pinn_bps", signed=True)); setv("r.optoos", ms(sn, "ratchet_option_value_4d_oos_bps", signed=True))
    setv("r.oldci", fx(od["gap_bps"])); setv("r.oldout", fx(1e4 * (od["point_estimate"] - od["ci95_interval"][1])))
    setv("r.domtot", str(sum(q["n_violations"] for q in dom))); setv("r.domgrid", big(sum(q["n_grid"] for q in dom)))
    setv("r.domworst", fx(min(q["worst_violation_bps"] for q in dom)))
    setv("r.wmin", fx(min(q["gap_bps"] for q in dn))); setv("r.wmax", fx(max(q["gap_bps"] for q in dn)))


def pino() -> None:
    P = DATA["fl"]["pino_v4"]
    n = P["unseen_summary"]["n_unseen"]
    A.check(n == 60 and P["v2_ref"]["n_unseen"] == 60 and P["v3_ref"]["n_unseen"] == 60, "60 contracts for all versions")
    body = []
    for lab, s, rowset in (("v2, FiLM + Adam", P["v2_ref"], P["v2_unseen_policies"]), ("v3, v2 + CG polish", P["v3_ref"], P["v3_unseen_policies"]),
                           ("v4, FP64 LM", P["unseen_summary"], P["unseen_policies"])):
        e = [r["signed_err_bps"] for r in rowset]
        A.close(math.sqrt(mean(x * x for x in e)), s["rmse_bps"], f"{lab} RMSE", 1e-6)
        A.close(mean(e), s["mean_signed_err_bps"], f"{lab} bias", 1e-6)
        A.close(max(map(abs, e)), s["max_err_bps"], f"{lab} max", 1e-6)
        c = P["common_reference"]["versions"][lab[:2]]
        body.append((lab, fx(s["rmse_bps"]), fx(s["median_err_bps"]), sg(s["mean_signed_err_bps"]), fx(s["signed_std_bps"]), fx(s["max_err_bps"]),
                     str(s["n_below_lsm_2se"]), sg(c["mean_bps"]), fx(c["mae_bps"]), fx(c["rmse_bps"]), str(c["n_below_own_2se"]), str(c["n_below_own_bonferroni"])))
        k = lab[:2]
        setv(f"{k}.rmse", fx(s["rmse_bps"])); setv(f"{k}.ormse", fx(c["rmse_bps"]))
    table("pino", "@{}l rrrrrr rrrrr@{}",
          r"& \multicolumn{6}{c}{Against LSM policy value (bps)} & \multicolumn{5}{c}{Against v4 own-policy value (bps)} \\"
          "\n\\cmidrule(lr){2-7}\\cmidrule(l){8-12}\n"
          r"Version & RMSE & Med. & Bias & SD & Max & $<\!-2$SE & Mean & MAE & RMSE & $<\!-2$SE & Bonf.", rows(body))
    A.check(P["common_reference"]["ranking_by_rmse"] == ["v4", "v2", "v3"], "common-reference ranking")

    pairs = (("v42", P["paired_vs_v2"], "n_v4_wins"), ("v43", P["paired_vs_v3"], "n_v4_wins"), ("v32", P["v3_vs_v2"], "n_v3_wins"))
    for k, q, w in pairs:
        t = q["paired_abs_diff_mean_bps"] / q["paired_abs_diff_se_bps"]
        p = math.erfc(abs(t) / math.sqrt(2))
        setv(f"{k}", pm(sg(q["paired_abs_diff_mean_bps"]), fx(q["paired_abs_diff_se_bps"]))); setv(f"{k}.w", str(q[w])); setv(f"{k}.p", fx(p, 3))
        A.check(p > 0.05 / 3, f"{k}: not significant at the three-way Bonferroni level")
    for k, q in P["common_reference"]["paired"].items():
        setv("c" + k.replace("_vs_", ""), pm(sg(q["paired_abs_diff_mean_bps"]), fx(q["paired_abs_diff_se_bps"]))); setv("c" + k.replace("_vs_", "") + ".w", str(q["n_wins"]))
    setv("bonf3", fx(0.05 / 3, 4))

    O = P["v4_vs_own_oos"]
    d = [1e4 * (r["pino_norm"] - r["pino_oos_norm"]) for r in P["unseen_policies"]]
    z = [1e-4 * x / r["pino_oos_se_norm"] for x, r in zip(d, P["unseen_policies"])]
    A.close(mean(d), O["mean_bps"], "v4-own mean", 1e-6); A.close(math.sqrt(mean(x * x for x in d)), O["rmse_bps"], "v4-own RMSE", 1e-6)
    A.check(sum(x < -2 for x in z) == O["n_below_own_2se"] == 15, "15 contracts below own policy by 2 SE")
    A.check(sum(x < -O["bonferroni_z"] for x in z) == O["n_below_own_bonferroni"] == 9, "9 Bonferroni breaches")
    A.check(d.index(min(d)) == O["worst_policy_idx"] == 56, "worst contract index")
    for k, v in (("mean", sg(O["mean_bps"])), ("mae", fx(O["mae_bps"])), ("rmse", fx(O["rmse_bps"])), ("n2", str(O["n_below_own_2se"])),
                 ("nb", str(O["n_below_own_bonferroni"])), ("na", str(O["n_above_own_2se"])), ("idx", str(O["worst_policy_idx"])),
                 ("worst", fx(O["worst_diff_bps"])), ("wz", fx(O["worst_z_score"])), ("bz", fx(O["bonferroni_z"], 2)),
                 ("list", ", ".join(map(str, O["failing_bonferroni_indices"])))):
        setv(f"own.{k}", v)
    ol = mean(1e4 * (r["pino_oos_norm"] - r["lsm_norm"]) for r in P["unseen_policies"])
    setv("own.lsm", sg(ol)); setv("own.total", sg(P["unseen_summary"]["mean_signed_err_bps"]))
    A.close(ol + O["mean_bps"], P["unseen_summary"]["mean_signed_err_bps"], "PINO error decomposition", 1e-6)
    A.check(all(r["pino_oos_norm"] > r["lsm_norm"] for r in P["unseen_policies"]), "v4 policy beats the LSM policy on 60/60")

    C = P["dual_certificates"]; R = C["rows"]
    A.check(len(R) == C["n_contracts"] == C["n_eval_population"] == 60, "60/60 certificates")
    keys = ("alpha", "g", "kappa", "x0", "rho_sv")
    A.check(all(tuple(r["psi"]) == tuple(u[k] for k in keys) and r["pino_point"] == u["pino_norm"] for r, u in zip(R, P["unseen_policies"])),
            "certificate tuples and prices equal the evaluation tuples")
    A.check({r["checkpoint_sha256"] for r in R} == {P["checkpoint_sha256"]}, "one certificate checkpoint hash")
    A.close(mean(r["mean_gap_bps"] for r in R), C["mean_gap_bps"], "certificate mean gap", 1e-7)
    A.close(mean(r["ci95_gap_bps"] for r in R), C["ci95_gap_bps"], "certificate mean width", 1e-7)
    ins = sum(r["lb_95"] <= r["pino_point"] <= r["ub_95"] for r in R)
    A.close(ins / 60, C["price_inside_ci95_rate"], "certificate inside rate")
    below, above = sum(r["pino_point"] < r["lb_95"] for r in R), sum(r["pino_point"] > r["ub_95"] for r in R)
    neg = [r["eval_index"] for r in R if r["ub_mean"] < r["lb_mean"]]
    A.check(neg == [17], "one crossed certificate")
    for k, v in (("mg", sg(C["mean_gap_bps"])), ("ci", fx(C["ci95_gap_bps"])), ("in", str(ins)), ("pct", f"{100 * ins / 60:.0f}"),
                 ("below", str(below)), ("above", str(above)), ("nout", str(C["n_outer"])), ("nlb", big(C["n_oos"])),
                 ("min", fx(min(r["ci95_gap_bps"] for r in R))), ("max", fx(max(r["ci95_gap_bps"] for r in R))),
                 ("cross", str(neg[0])), ("crossgap", fx(R[neg[0]]["mean_gap_bps"])), ("time", big(C["elapsed_sec"])),
                 ("grid", rf"\ensuremath{{{R[0]['n_w']}\times{R[0]['n_a']}}}")):
        setv(f"cert.{k}", v)

    def cert_cells(r: dict) -> list[str]:
        return [str(r["eval_index"]), fx(r["pino_point"], 4), fx(r["lb_mean"], 4), fx(r["ub_mean"], 4), fx(r["ci95_gap_bps"]),
                "in" if r["lb_95"] <= r["pino_point"] <= r["ub_95"] else (r"\textbf{lo}" if r["pino_point"] < r["lb_95"] else r"\textbf{hi}")]
    body = [cert_cells(R[i]) + cert_cells(R[i + 20]) + cert_cells(R[i + 40]) for i in range(20)]
    h = r"\# & v4 & $\widehat L$ & $\widehat U$ & W & "
    table("certs", "@{}rrrrrc@{\\quad\\ }rrrrrc@{\\quad\\ }rrrrrc@{}", (h + "&") * 2 + h, rows(body))
    setv("v4.fit", fx(P["pino_history"]["fit_elapsed_sec"])); setv("v4.polish", fx(P["pino_history"]["polish_elapsed_sec"]))
    setv("v4.pde", sci(P["pino_history"]["mean_pde_rmse"]))

    F = DATA["v3"]["fair_fee_frontier"]; V = F["verification"]
    body, big5 = [], 0
    for r, q in zip(V["rows"], F["rows"]):
        A.close(1e4 * (r["mc_price"] - q["value_at_alpha"]), r["eps_bps"], "fair-fee residual", 1e-6)
        A.close(-r["eps_bps"] / r["dV_dalpha"], r["fee_error_bps"], "IFT fee error", 1e-6)
        big5 += abs(r["eps_bps"]) > 5
        body.append((fx(r["g"], 2), fx(r["x0"], 0), fx(1e4 * r["alpha_star"]), fx(r["dV_dalpha"], 3), pm(fx(r["mc_price"], 5), fx(1e4 * r["mc_se"], 1)),
                     sg(r["eps_bps"]), sg(r["z_score"]), sg(r["fee_error_bps"], 2), str(q["iterations"])))
    table("fees", "@{}rrrrrrrrr@{}",
          r"$g$ & $x_0$ & $\alpha^*$ (bp) & $V_\alpha$ & MC price at $\alpha^*$ $\pm$ SE (bps) & $\widehat\epsilon$ (bps) & $z$ & $\Delta\alpha$ (bp) & Iter.", rows(body))
    A.check(F["n_converged"] == V["n_checked"] == 12, "12 converged and checked roots")
    A.close(max(abs(r["eps_bps"]) for r in V["rows"]), V["max_abs_eps_bps"], "max fee residual")
    setv("fee.eps", fx(V["max_abs_eps_bps"])); setv("fee.da", fx(V["max_abs_fee_error_bps"], 2)); setv("fee.ift", sci(V["max_ift_relative_diff"], 1))
    setv("fee.n5", str(big5)); setv("fee.paths", big(V["n_paths"]))
    setv("fee.nz", str(sum(abs(r["z_score"]) > 2 for r in V["rows"])))

    B = DATA["v3"]["free_boundary"]; ref = B["reference"]
    A.check(B["n_found"] == 0 and B["k"] == 5 and ref["n_found"] == 9 and ref["k"] == 1, "surrender boundary found at k=1 only")
    for a, w in zip(ref["boundary"]["a_grid"], ref["boundary"]["w_surr"]):
        setv(f"fb.{a:g}".replace("0.", ""), fx(w, 4))
    sh = ref["shift"]
    setv("fb.dv", sg(sh["dw_dv"][1][1], 2)); setv("fb.dr", sg(sh["dw_dr"][1][1], 2))
    setv("fb.drag5", fx(B["remaining_fee_drag"], 3)); setv("fb.drag1", fx(ref["remaining_fee_drag"], 3)); setv("fb.kappa", fx(B["surrender_penalty"], 2))
    A.check(B["remaining_fee_drag"] < B["surrender_penalty"] < ref["remaining_fee_drag"], "fee drag straddles the penalty")


def market_hedge() -> None:
    H = DATA["v3"]["calibration"]["hybrid_mc_parity"]
    body = []
    for r in H["regime_summary"]:
        q = [x for x in H["rows"] if x["regime"] == r["regime"]]
        A.check(len(q) == r["n_quotes"] == 35, f"{r['regime']}: 35 quotes")
        A.close(math.sqrt(mean(x["hybrid_minus_mc_bps"] ** 2 for x in q)), r["hybrid_rmse_bps"], f"{r['regime']} RMSE", 1e-6)
        A.check(r["hybrid_rmse_bps"] < r["pure_rmse_bps"], f"{r['regime']}: hybrid closer to MC than pure Heston")
        b = mean(x["hybrid_minus_mc_bps"] for x in q)
        body.append((r["regime"].capitalize(), fx(r["hybrid_rmse_bps"]), fx(r["hybrid_max_abs_bps"]), sg(b), fx(r["pure_rmse_bps"]),
                     fx(r["mean_mc_se_bps"]), f"{r['n_uplift_outside_2se']}/35", fx(r["discretization_rmse_bps"])))
        if abs(b) > 2:
            setv(f"cal.bias.{r['regime'].split()[0]}", sg(b))
    A.check(sum(k.startswith("cal.bias") for k in VALUES) == 2, "two regimes exceed the 2 bps bias gate")
    table("parity", "@{}lrrrrrrr@{}",
          r"Regime & Hybrid RMSE & Max & Mean bias & Pure RMSE & MC SE & Uplift $>2$SE & Twin RMSE", rows(body))
    hr = [r["hybrid_rmse_bps"] for r in H["regime_summary"]]; pu = [r["pure_rmse_bps"] for r in H["regime_summary"]]
    setv("cal.hmin", fx(min(hr))); setv("cal.hmax", fx(max(hr))); setv("cal.pmin", fx(min(pu))); setv("cal.pmax", fx(max(pu)))
    c = DATA["v3"]["calibration"]
    setv("cal.rmse", fx(c["noisy_iv_rmse_bps"], 3)); setv("cal.noise", fx(c["iv_noise_bps"], 0)); setv("cal.paths", big(H["n_paths"]))
    y = DATA["v3"]["yield_curve_hw"]
    A.check(y["max_curve_abs_error"] <= y["curve_tolerance"], "curve reproduced to tolerance")
    setv("yc.tol", r"\ensuremath{10^{-13}}"); setv("yc.cap", fx(y["caplet_rmse_bps"], 4)); setv("yc.proj", fx(y["hhw_bridge"]["max_abs_zero_rate_error_bps"]))

    S = DATA["v3"]["second_order_hedge"]
    cases = [("4D, mortality off", "a", S), ("5D, expected hazard", "b", S["mortality_on"]["5d_mean_hazard"]), ("4D, Gompertz", "c", S["mortality_on"]["4d_gompertz"])]
    body, cut, errs = [], [], []
    for lab, k, q in cases:
        A.check(q["n_paths"] == 50000 and q["multi_leg_tc"], f"{lab}: 50k paths, four-leg costs")
        for run, tc in (("tc_0bps", "0"), ("tc_10bps", "10")):
            R = q["runs"][run]
            errs.append(R["max_conservation_err_bps"])
            A.check(R["tc_scope"] == "four_leg", f"{lab} {run} scope")
            for s, sl in (("pinn_dvr", "DVR"), ("pinn_dvr_gamma", r"DVR+$\Gamma$")):
                x = R["strategies"][s]
                A.close(x["tc_equity_bps"] + x["tc_bond_bps"] + x["tc_varswap_bps"] + x["tc_option_bps"], x["tc_total_bps"], f"{lab} {run} {s} cost legs", 1e-6)
                body.append((lab if (tc, s) == ("0", "pinn_dvr") else "", tc, sl, fx(x["rmse_bps"]), sg(x["mean_bps"]), fx(x["std_bps"]), fx(x["cvar_99_bps"]),
                             fx(x["tc_equity_bps"]), fx(x["tc_bond_bps"]), fx(x["tc_varswap_bps"]), fx(x["tc_option_bps"]), fx(x["tc_total_bps"])))
                setv(f"h.{k}.{tc}.{'g' if 'gamma' in s else 'd'}", fx(x["rmse_bps"]))
                setv(f"h.{k}.{tc}.{'g' if 'gamma' in s else 'd'}.sd", fx(x["std_bps"]))
        a0, a1 = q["runs"]["tc_0bps"]["strategies"], q["runs"]["tc_10bps"]["strategies"]
        red = 100 * (1 - a0["pinn_dvr_gamma"]["rmse_bps"] / a0["pinn_dvr"]["rmse_bps"])
        cut.append(red); setv(f"h.{k}.cut", fx(red, 0))
        A.check(red > 50 and a1["pinn_dvr_gamma"]["rmse_bps"] > a1["pinn_dvr"]["rmse_bps"], f"{lab}: ranking reverses at 10 bps")
        A.check(a1["pinn_dvr_gamma"]["std_bps"] < a1["pinn_dvr"]["std_bps"], f"{lab}: gamma leg still lowers dispersion at 10 bps")
    lines = rows(body).split("\n")
    table("hedge", "@{}lrlrrrr rrrrr@{}",
          r"& & & & & & & \multicolumn{5}{c}{Mean discounted cost by leg (bps)} \\" "\n\\cmidrule(l){8-12}\n"
          r"Case & TC & Strategy & RMSE & Mean & SD & CVaR$_{99}$ & Eq. & Bond & VarS & Opt. & Total",
          "\n\\addlinespace\n".join("\n".join(lines[i:i + 4]) for i in (0, 4, 8)))
    setv("h.cutmin", fx(min(cut), 0)); setv("h.cutmax", fx(max(cut), 0))
    setv("h.errmin", sci(min(errs), 1)); setv("h.errmax", sci(max(errs), 1))
    A.check(max(errs) < 1e-8, "ledger discrepancy below 1e-8 bps")
    tr = S["runs"]["tc_10bps"]["tc_rates_bps"]
    setv("h.rates", ", ".join(fx(tr[k], 0) for k in ("equity", "bond", "varswap", "option")))
    M = DATA["upg"]["hedging"]["pnl_attribution"]["max_conservation_err_bps"]
    setv("h.legacyerr", sci(M, 1))
    N = DATA["v3"]["no_trade_band"]["2d"]
    setv("band.a", fx(N["0.0"]["mean_tc_bps"])); setv("band.b", fx(N["0.1"]["mean_tc_bps"]))
    setv("band.ra", fx(N["0.0"]["rmse_bps"])); setv("band.rb", fx(N["0.1"]["rmse_bps"]))


def capital() -> None:
    I, W, X = DATA["v3"]["solvency2_is"], DATA["v3"]["solvency2_forward_1yr"], DATA["v3"]["fp32_parity"]
    s, m, f = I["scr_metrics"], I["equal_budget_mc"], W["scr_metrics"]
    reps = [r["var_995"] for r in I["replicate_metrics"]]
    A.check(len(reps) == I["n_replicates"] == 32, "32 QMC replicates")
    A.close(mean(reps), s["var_995_rep_mean"], "replicate mean VaR", 1e-7)
    A.close(statistics.stdev(reps) / math.sqrt(32), s["var_995_se"], "replicate VaR SE", 1e-6)
    A.close(s["var_995_rep_mean"] - s["t_crit_975"] * s["var_995_se"], s["var_995_ci95"][0], "Student-t limit", 1e-7)
    A.close(m["var_995_se"] / s["var_995_se"], m["measured_se_reduction_var"], "measured SE reduction", 1e-6)
    setv("s2.var", big(s["var_995"])); setv("s2.rep", big(s["var_995_rep_mean"], 1)); setv("s2.se", fx(s["var_995_se"], 1)); setv("s2.se0", fx(s["var_995_se"], 0))
    setv("s2.ci", iv(big(s["var_995_ci95"][0]), big(s["var_995_ci95"][1]))); setv("s2.es", big(s["es_995"])); setv("s2.esse", fx(s["es_995_se"], 1))
    setv("s2.essr", fx(100 * s["ess_ratio"], 1)); setv("s2.ess", fx(s["ess"], 0)); setv("s2.n", big(I["n_scenarios"])); setv("s2.mw", fx(s["mean_weight"], 4))
    setv("s2.redv", fx(m["measured_se_reduction_var"], 2)); setv("s2.rede", fx(m["measured_se_reduction_es"], 2)); setv("s2.mcse", fx(m["var_995_se"], 1))
    setv("s2.fwd", big(f["var_995"])); setv("s2.fse", fx(f["bootstrap_var_995_se"], 0)); setv("s2.fes", big(f["cvar_995"])); setv("s2.aum", big(W["base_fund_aum"]))
    setv("s2.fpct", fx(f["scr_pct_of_aum"])); setv("s2.pct", fx(s["scr_pct_of_aum"])); setv("s2.fsep", fx(100 * f["bootstrap_var_995_se"] / f["var_995"], 2))
    A.check(W["n_scenarios"] == 50000 and f["bootstrap_var_995_se"] / f["var_995"] <= 0.02, "forward BOF: 50k scenarios, SE below 2%")
    A.check(I["n_policies"] == W["n_policies"] == 1000 and I["base_fund_aum"] == W["base_fund_aum"], "same rider portfolio")
    table("s2", "@{}lrrrr@{}", r"Estimator & Scenarios & VaR$_{99.5}$ & SE & ES$_{99.5}$", rows([
        ("Instantaneous stress, 32$\\times$ QMC+IS (pooled)", rf"$32\times{big(I['n_scenarios'])}$", big(s["var_995"]), fx(s["var_995_se"], 1), big(s["es_995"])),
        ("Instantaneous stress, 32$\\times$ plain MC (pooled)", rf"$32\times{big(m['n_scenarios'])}$", big(m["var_995"]), fx(m["var_995_se"], 1), big(m["es_995"])),
        ("One-year forward BOF, plain MC", big(W["n_scenarios"]), big(f["var_995"]), fx(f["bootstrap_var_995_se"], 1), big(f["cvar_995"]))]))
    setv("fp.max", fx(X["max_abs_price_err_bps"], 4)); setv("fp.rmse", fx(X["rmse_price_err_bps"], 4)); setv("fp.var", sci(X["var_995_rel_diff_pct"], 1))
    A.check(X["max_abs_price_err_bps"] <= 0.1 and X["rmse_price_err_bps"] <= 0.01 and X["var_995_rel_diff_pct"] <= 0.01, "FP32 price gates")
    A.check(not any("greek" in k for k in X), "FP32 parity file reports no Greek error")

    N = DATA["v3"]["json_nonfinite_conversions"]
    raw = sum(r["var_995_raw_cdf"] is None for r in I["replicate_metrics"])
    A.check(raw == sum("var_995_raw_cdf" in p for p in N["paths"]), "every null raw-CDF replicate is logged")

    def nulls(o: Any) -> int:
        if isinstance(o, dict):
            return sum(map(nulls, o.values()))
        if isinstance(o, list):
            return sum(map(nulls, o))
        return int(o is None)
    fb = nulls({k: DATA["v3"]["free_boundary"][k] for k in ("boundary", "shift")})
    A.check(raw + fb == N["count"], "non-finite count splits into raw-CDF and free-boundary entries")
    setv("nf.total", str(N["count"])); setv("nf.raw", str(raw)); setv("nf.fb", str(fb))

    names = (("In force, non-financial", "ifrs17", "if"), ("In force, market proxy", "ifrs17_market_proxy", "ifm"),
             ("New business, non-financial", "ifrs17_new_business", "nb"), ("New business, market proxy", "ifrs17_new_business_market_proxy", "nbm"))
    body = []
    for lab, k, key in names:
        q = DATA["v3"][k]
        A.close(q["bel"] + q["ra"], q["fcf"], f"{k} FCF identity", 1e-9)
        A.close(q["fcf"] + q["csm"] - q["loss_component"], q["premium"], f"{k} day-one identity", 1e-9)
        A.check(q["relative_identity_error"] == 0 and q["max_group_reconciliation_err"] < 1e-12, f"{k} group reconciliation")
        A.check(q["ra_risk_type"] == ("market_proxy" if "proxy" in k else "non_financial"), f"{k} RA type")
        A.check(q["vfa_eligibility"].startswith("not_assessed"), f"{k} VFA eligibility not assessed")
        body.append((lab, big(q["premium"]), big(q["bel"]), big(q["ra"], 2), big(q["csm"], 1), big(q["loss_component"], 1),
                     f"{q['profitable_group_count']}/{q['onerous_group_count']}"))
        setv(f"ra.{key}", big(q["ra"], 2))
        setv(f"clip.{key}", big(q["n_mortality_shifts_clipped"]))
    table("ifrs", "@{}lrrrrrr@{}", "Block and RA basis & Premium & BEL & RA & CSM & Loss & Profitable/onerous groups", rows(body))
    setv("ifrs.rec", sci(max(DATA["v3"][k]["max_group_reconciliation_err"] for _, k, _ in names), 1))


def validation() -> None:
    body, fails, rms, worst = [], [], [], 0.0
    M = DATA["v3"]["sr26_2_multi_period"]
    A.check(M["n_points"] == 4096, "4096 points per slice")
    for d in DIMS:
        for name, m in M["models"][d].items():
            s = m["summary"]
            nsl = len(m["slices"]) + len(m["anniversary_checks"])
            A.check(nsl == 118 and m["n_points"] == 4096, f"{name}: 118 slices")
            rms.append(max(x["pde_rms"] for x in m["slices"]))
            A.close(rms[-1], s["max_pde_rms"], f"{name} max PDE RMS")
            A.check(m["passed_pde_residual"] and s["max_pde_rms"] < m["pde_rms_max"], f"{name} passes the PDE gate")
            A.check(not m["passed_99pct"], f"{name} fails the shape gate")
            fails.append(s["n_slices_failing_99pct"]); worst = min(worst, s["gamma"]["worst_value"])
            rate = lambda g: fx(100 * s[g]["n_violations"] / s[g]["n_checks"])
            body.append((DIMLABEL[d] if not name.endswith(("2027", "2028")) else "", name[-4:] if "_s20" in name else "2026",
                         sci(s["max_pde_rms"]), rate("delta"), fx(s["delta"]["worst_value"], 3), rate("gamma"), fx(s["gamma"]["worst_value"], 2),
                         rate("va"), fx(s["va"]["worst_value"], 3), f"{s['n_slices_failing_99pct']}/118", f"{s['n_slices_failing_strict']}/118"))
    A.check(len(body) == 9, "nine checkpoints")
    table("sr", "@{}llrrrrrrrrr@{}",
          r"& & & \multicolumn{2}{c}{$\Delta$} & \multicolumn{2}{c}{$\Gamma$} & \multicolumn{2}{c}{$V_a$} & \multicolumn{2}{c}{Failing slices} \\"
          "\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(l){10-11}\n"
          r"Model & Seed & Max PDE RMS & viol.\,\% & worst & viol.\,\% & worst & viol.\,\% & worst & 99\% & strict", rows(body))
    setv("sr.min", str(min(fails))); setv("sr.max", str(max(fails))); setv("sr.rms", sci(max(rms))); setv("sr.worst", fx(worst, 1))
    regions = {s["summary"]["gamma"]["worst_at"]["region"] for d in DIMS for s in M["models"][d].values()}
    A.check(regions == {"depleted_corner"}, "every worst gamma lies in the depleted corner")

    man = DATA["v3"]["run_manifest"]; f = DATA["fl"]["run_manifest"]
    A.check(man["git_dirty"] and f["git_dirty"] and man["git_head"] == f["git_head"], "manifests share a head and record a dirty tree")
    A.check(f["checkpoints"]["pino_4d_v4.pt"]["sha256"] == man["checkpoints_sha256"]["pino_4d_v4.pt"] == DATA["fl"]["pino_v4"]["checkpoint_sha256"],
            "PINO v4 hash agrees across files")
    for d in DIMS:
        A.check(man["checkpoints_sha256"][f"fl_pinn_{d}.pt"] == f["checkpoints"][f"fl_pinn_{d}.pt"]["sha256"], f"{d} checkpoint hash agrees")
    A.check("run_manifest" not in DATA["base"] and "run_manifest" not in DATA["upg"], "legacy metrics have no manifest")
    esc = lambda t: str(t).replace("_", r"\_").replace("\\cuda", "cuda")
    table("manifest", "@{}ll@{}", "Field & Recorded value", rows([
        ("Git head (short)", rf"\texttt{{{man['git_head'][:12]}}}, working tree modified"),
        ("Python / PyTorch / CUDA", f"{man['python']} / {esc(man['torch'])} / {man['cuda']}"),
        ("NumPy / \\texttt{fltorch}", f"{man['numpy']} / {man['fltorch']}"),
        ("GPU", esc(man["gpu_name"])),
        ("Extended-module run (UTC)", man["started_utc"][:16].replace("T", " ")),
        ("Dual-bound run (UTC)", DATA["fl"]["stage_runs"]["dual_fl"][:16].replace("T", " ")),
        ("PINO v4 evaluation (UTC)", DATA["fl"]["stage_runs"]["pino_v4"][:16].replace("T", " ")),
        ("Gap-tightening run (UTC)", DATA["gap"]["run_manifest"]["utc_timestamp"][:16].replace("T", " ")),
        ("Hashed checkpoints", str(len(man["checkpoints_sha256"])) + " files, SHA-256"),
        ("PINO v4 checkpoint", rf"\texttt{{{man['checkpoints_sha256']['pino_4d_v4.pt'][:16]}}}\ldots"),
    ]))
    log = (ROOT / "AUTONOMOUS_LOG.md").read_text(encoding="utf-8")
    hits = re.findall(r"\*\*`(\d+) / (\d+) OK`\*\*", log)
    A.check(bool(hits), "test-suite result present in the log")
    ok, tot = max(hits, key=lambda t: int(t[1]))
    A.check(ok == tot, "logged test run has no failures")
    setv("tests", f"{ok}/{tot}")


def register() -> None:
    """Count the audit statuses set in the report, so the prose cannot drift from the table."""
    tex = REPORT.read_text(encoding="utf-8") if REPORT.exists() else ""
    ids = re.findall(r"^R1-([Mm])(\d+) &.*& \\st([CPO]) \\\\", tex, flags=re.M)
    A.check(sorted((a, int(b)) for a, b, _ in ids) == [("M", i) for i in range(1, 15)] + [("m", i) for i in range(1, 13)],
            "register lists R1-M1..M14 and R1-m1..m12 once each")
    for k in "CPO":
        setv(f"reg.{k}", str(sum(st == k for *_, st in ids)))
    A.check(all("method_used" not in q for q in DATA["upg"]["dual"].values() if isinstance(q, dict)), "legacy duals do not record a method")


def headline() -> None:
    v = VALUES
    table("headline", "@{}lll@{}", "Quantity & Result & Reading", rows([
        ("2D FD reference, Richardson sensitivity at inception", v["fd.rich"] + " bps", "sensitivity, not a bound"),
        ("2D PINN against fine-grid FD, three seeds", f"{v['p2.errmin']}--{v['p2.errmax']} bps", "inception error"),
        ("Plain 95\\% sampling intervals, 2D / 4D / 5D", f"{v['std.2d.ci']} / {v['std.4d.ci']} / {v['std.5d.ci']} bps", "seed 2026 inside; seed 2028 outside"),
        ("Same, high-precision study", f"{v['hp.2d.ci']} / {v['hp.4d.ci']} / {v['hp.5d.ci']} bps", "sampling error only"),
        ("Ratchet policy lift from depleted-account DP", f"{sg(min(r['paired_lift_bps'] for r in DATA['frozen']['rows']), 1)} to {sg(max(r['paired_lift_bps'] for r in DATA['frozen']['rows']), 1)} bps", "paired, 3/3 seeds"),
        ("Ratchet 95\\% intervals, three seeds", f"{v['r.wmin']}--{v['r.wmax']} bps", "3/3 inside"),
        ("Ratchet dominance violations on the full grid", f"{v['r.domtot']} of {v['r.domgrid']}", f"worst {v['r.domworst']} bps; open"),
        ("PINO v4 RMSE against own-policy value", f"{v['own.rmse']} bps", f"{v['own.nb']}/60 significant breaches; open"),
        ("PINO v4 mean 95\\% interval width, 60 contracts", f"{v['cert.ci']} bps", f"{v['cert.in']}/60 inside"),
        ("Four-leg $\\Gamma$ hedge, RMSE at 0 bps cost (4D)", f"{v['h.a.0.d']} $\\to$ {v['h.a.0.g']} bps", "improves"),
        ("Four-leg $\\Gamma$ hedge, RMSE at 10 bps cost (4D)", f"{v['h.a.10.d']} $\\to$ {v['h.a.10.g']} bps", "ranking reverses"),
        ("Shape validation, 9 checkpoints", f"{v['sr.min']}--{v['sr.max']} of 118 fail", "all checkpoints fail; open"),
    ]))


HEADER = r"""% GENERATED FILE. Do not edit. Source: scripts/build_report_tables.py
% Every number below is formatted from the JSON files listed in that script.
\makeatletter
\providecommand{\V}{}
\DeclareRobustCommand{\V}[1]{\ifcsname val@#1\endcsname\csname val@#1\endcsname\else\PackageError{report}{Undefined value key '#1'}{}\fi}
\providecommand{\Tab}{}
\DeclareRobustCommand{\Tab}[1]{\ifcsname tab@#1\endcsname\csname tab@#1\endcsname\else\PackageError{report}{Undefined table '#1'}{}\fi}
"""


def render() -> str:
    out = [HEADER]
    for k in sorted(VALUES):
        out.append(rf"\expandafter\def\csname val@{k}\endcsname{{{VALUES[k]}}}")
    for k in sorted(TABLES):
        out.append(f"\\expandafter\\def\\csname tab@{k}\\endcsname{{%\n{TABLES[k]}}}")
    out.append("\\makeatother\n")
    return "\n".join(out)


def lint_report() -> None:
    """Every key used by the report must exist, and every table must be used."""
    if not REPORT.exists():
        print("[report] pinnsurance_report.tex not found, key lint skipped")
        return
    tex = re.sub(r"(?<!\\)%.*", "", REPORT.read_text(encoding="utf-8"))
    for k in sorted(set(re.findall(r"\\V\{([^}#]+)\}", tex))):
        A.check(k in VALUES, f"report uses undefined value {k}")
    used = set(re.findall(r"\\Tab\{([^}#]+)\}", tex))
    for k in sorted(used):
        A.check(k in TABLES, f"report uses undefined table {k}")
    A.check(used == set(TABLES), f"unused tables: {sorted(set(TABLES) - used)}")
    # Result-like literals ("12.3 bps", "1.02345") must come from \V, not from typing.
    typed = re.findall(r"(?<![\w.])\d+\.\d+\s*(?:~|\\,|\s)*bps?\b|\b[01]\.\d{4,}\b", tex)
    typed = [t for t in typed if t not in ALLOWED_LITERALS]
    A.check(not typed, f"hand-typed result literals in the report: {typed}")


# Exact constants of the PCHIP counterexample in Theorem 4 and one acceptance gate.
ALLOWED_LITERALS = {"2.1875", "0.05 bps", "0.1 bps", "0.05~bps", "0.1~bps"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="validate only and compare with the file on disk")
    args = ap.parse_args()
    for k, p in SOURCES.items():
        DATA[k] = json.loads((ROOT / p).read_text(encoding="utf-8"))
        A.passed += 1
    steps: list[Callable[[], None]] = [spec_defaults, fd_convergence, plain_pinn, dual_gaps, plain_pilot, ratchet,
                                       pino, market_hedge, capital, validation, register, headline]
    for s in steps:
        s()
    text = render()
    A.check(not re.search(r"\b(nan|inf|None)\b", re.sub(r"\\csname[^{]*", "", text)), "no nan/inf/None in the output")
    lint_report()
    if args.check:
        A.check(OUT.exists() and OUT.read_text(encoding="utf-8") == text, "generated_tables.tex is up to date")
    elif not A.failures:
        OUT.write_text(text, encoding="utf-8", newline="\n")
    for f in A.failures:
        print("FAIL", f)
    print(f"[report] {len(VALUES)} values, {len(TABLES)} tables from {len(SOURCES)} JSON files")
    print(f"[report] assertions: {A.passed} passed, {len(A.failures)} failed | missing keys: {A.missing} | non-finite: {A.nonfinite}")
    return 1 if A.failures else 0


if __name__ == "__main__":
    sys.exit(main())

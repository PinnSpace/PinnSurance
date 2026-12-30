"""Check README.md, docs/methodology.md and RUN_QUEUE.md against the metrics files.

Every expected string is formatted from a JSON value at run time, so a re-run of a benchmark
makes the check fail until the documents are updated. Four kinds of checks are made:

* ``source``: the metrics still support a statement made in words, such as "3/3 seeds inside"
* ``row`` / ``text``: a table row holds all its values on one line, or a passage is present
* ``stale``: superseded numbers and overstatements are absent, or marked as historical
* ``structure``: relative links and anchors resolve, tables are rectangular, commands use real flags

The checks cover the current results and the main v1/v2 baselines. They do not cover every
number, in particular not model constants or results marked as audit, development or console.

Usage:
    python scripts/verify_docs_consistency.py [--root DIR] [--verbose] [--strict-links]

The exit code is 0 only if there are no mismatches. CPU only; no model is loaded. A link to the
separately built report that has no file yet is a warning, or a mismatch with ``--strict-links``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable

README, METHOD, QUEUE = "README.md", "docs/methodology.md", "RUN_QUEUE.md"
DOCS = (README, METHOD, QUEUE)
BOTH = (README, METHOD)
SOURCES = {
    "fl": "results/fltorch_metrics.json",
    "v3": "results/v3_modules_metrics.json",
    "base": "results/metrics.json",
    "up": "results/upgrades_metrics.json",
    "gap": "results_exp_gap/gap_tightening_metrics.json",
    "pilot": "results_exp_plain/plain_pilot_comparison.json",
    "pilot_fl": "results_exp_plain/fltorch_metrics.json",
    "frozen": "results_exp_ratchet/frozen_counterfactual_300k.json",
    "old": "results_exp_ratchet/old_ratchet4d_backup.json",
    "old_fl": "results_exp_shape_v2/old_plain_backup.json",
    "old_v3": "results_exp_shape_v2/old_v3_modules_backup.json",
    "submod": "results/submodularity_kill_test.json",
    "ablation": "results_exp_paper/controlled_ablation.json",
    "refine": "results_exp_paper/shape_dual_refinement.json",
    "seeds5": "results_exp_paper/robustness_seeds5.json",
    "regimes": "results_exp_paper/robustness_regimes4d.json",
    "pre_fix": "results_exp_paper/pre_fix_backup/fltorch_metrics.json",
}
# Built by a separate job, so they may be missing while the documents already link to them.
PENDING_TARGETS = {"docs/pinnsurance_report.pdf", "docs/pinnsurance_report.tex"}
SEEDS = ("2026", "2027", "2028")
DIMS = {"2d": "2D", "4d": "4D", "5d": "5D"}
LABEL = {"2d": "2D BS", "4d": "4D Heston+HW", "5d": "5D Mortality"}
ADAM = {"2d": "stage1", "4d": "stage2a", "5d": "stage2b"}


# ------------------------------------------------------------------ formatting and matching


def norm(text: str) -> str:
    """Drop Markdown emphasis and unify minus signs, dashes and spaces."""
    text = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")
    text = re.sub(r"[`*]", "", text)
    return re.sub(r"[ \t]+", " ", text)


def pm(mean: float, err: float, digits: int = 5, sign: bool = False) -> str:
    return f"{mean:{'+' if sign else ''}.{digits}f} ± {err:.{digits}f}"


def ci(pair: Iterable[float], digits: int = 5, sign: bool = False) -> str:
    lo, hi = pair
    plus = "+" if sign else ""
    return f"[{lo:{plus}.{digits}f}, {hi:{plus}.{digits}f}]"


def slashed(values: Iterable[float], fmt: str) -> str:
    return " / ".join(format(v, fmt) for v in values)


def seeds_std(q: dict[str, Any], digits: int = 5, sign: bool = False) -> str:
    return pm(q["mean"], q["std"], digits, sign)


def contains(line: str, token: str) -> bool:
    """Substring match that never starts or ends inside a longer number."""
    left = r"(?<![\d.,])" if token[:1].isdigit() else (r"(?<![\de])" if token[:1] == "-" else "")
    right = r"(?![\d])(?![.,]\d)" if token[-1:].isdigit() else ""
    return re.search(left + re.escape(token) + right, line) is not None


class Checker:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.raw = {d: (root / d).read_text(encoding="utf-8") for d in DOCS}
        self.lines = {d: [norm(x) for x in t.splitlines()] for d, t in self.raw.items()}
        self.text = {d: "\n".join(x) for d, x in self.lines.items()}
        self.n = 0
        self.by_kind: dict[str, int] = {}
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def check(self, ok: bool, kind: str, message: str) -> None:
        self.n += 1
        self.by_kind[kind] = self.by_kind.get(kind, 0) + 1
        if not ok:
            self.failures.append(f"[{kind}] {message}")

    def source(self, ok: bool, message: str) -> None:
        self.check(bool(ok), "source", message)

    def text_in(self, docs: str | Iterable[str], label: str, *tokens: str) -> None:
        for doc in (docs,) if isinstance(docs, str) else docs:
            for token in tokens:
                self.check(contains(self.text[doc], norm(token)), "text", f"{doc}: {label}: '{token}' not found")

    def row(self, docs: str | Iterable[str], label: str, *tokens: str, table: bool = True) -> None:
        """One line of ``doc`` holds all ``tokens`` in this order (table rows by default)."""
        want = [norm(t) for t in tokens]
        for doc in (docs,) if isinstance(docs, str) else docs:
            best, missing = -1, want
            for line in self.lines[doc]:
                if table and not line.startswith("|"):
                    continue
                pos, found = 0, 0
                absent = []
                for token in want:
                    left = r"(?<![\d.,])" if token[:1].isdigit() else ""
                    right = r"(?![\d])(?![.,]\d)" if token[-1:].isdigit() else ""
                    hit = re.search(left + re.escape(token) + right, line[pos:])
                    if hit:
                        pos, found = pos + hit.end(), found + 1
                    else:
                        absent.append(token)
                if found > best:
                    best, missing = found, absent
                if not absent:
                    break
            self.check(not missing, "row", f"{doc}: {label}: closest line lacks {missing}")

    def absent(self, docs: str | Iterable[str], pattern: str, why: str, unless: str | None = None) -> None:
        """``pattern`` is absent, or only where the line or its table header matches ``unless``."""
        for doc in (docs,) if isinstance(docs, str) else docs:
            bad, header = [], ""
            for i, line in enumerate(self.lines[doc], 1):
                header = (header or line) if line.startswith("|") else ""
                if re.search(pattern, line, re.I) and not (unless and re.search(unless, header + "\n" + line, re.I)):
                    bad.append(i)
            self.check(not bad, "stale", f"{doc}: {why}: /{pattern}/ on line(s) {bad[:5]}")


# ------------------------------------------------------------------ content checks


def check_plain(c: Checker, s: dict[str, Any]) -> None:
    fl, base, old_fl = s["fl"], s["base"], s["old_fl"]
    expected_cfg = {
        "2d": (0.0, 32, 2, 70, 35, 2048, 2048, 256, 25.0, 0.15, "shape_convex", "silu"),
        "4d": (0.0, 32, 2, 70, 35, 2048, 2048, 256, 25.0, 0.15, "shape_convex", "silu"),
        "5d": (0.0, 40, 2, 80, 50, 2560, 2560, 256, 25.0, 0.15, "shape_convex", "silu"),
    }
    for d, name in LABEL.items():
        p, adam, dual, op = fl["pinn" + d], base[ADAM[d]], fl["dual_fl"][d], old_fl["pinn" + d]
        h, o = p["pinn_history"], p["oos"]["pinn"]
        ah, ao = adam["pinn_history"], adam["oos"]["pinn"]
        c.source(sorted(p["per_seed"]) == list(SEEDS) and p["primary_seed"] == 2026, f"pinn{d} has seeds {SEEDS}")
        c.row(BOTH, f"{d} Adam", name, "Adam", f"{adam['pinn_price']:.5f}", pm(ao["price"], ao["std_err"]),
              f"{ah['mean_pde_rmse']:.2e}", f"{ah['max_pde_rmse']:.2e}", f"{ah['total_elapsed_sec']:.1f}")
        c.row(BOTH, f"{d} old rwf_mlp", name, "rwf_mlp", f"{op['pinn_price']:.5f}", pm(op["oos"]["pinn"]["price"], op["oos"]["pinn"]["std_err"]),
              f"{op['pinn_history']['mean_pde_rmse']:.2e}", f"{op['pinn_history']['max_pde_rmse']:.2e}", f"{op['pinn_history']['total_elapsed_sec']:.1f}")
        c.row(BOTH, f"{d} shape_convex", name, "shape_convex", f"{p['pinn_price']:.5f}", pm(o["price"], o["std_err"]),
              f"{h['mean_pde_rmse']:.2e}", f"{h['max_pde_rmse']:.2e}", f"{h['total_elapsed_sec']:.1f}")
        for seed, q in p["per_seed"].items():
            cfg, w = q["config"], q["oos"]["pinn"]
            c.source(
                (cfg["w_no_arb"], cfg["hidden_dim"], cfg["num_layers"], cfg["first_period_steps"], cfg["warm_period_steps"],
                 cfg["n_pde"], cfg["n_term"], cfg["n_bc"], cfg["w_term"], cfg["reachable_fraction"], cfg["arch"], cfg["activation"])
                == expected_cfg[d],
                f"pinn{d} seed {seed}: documented shape_convex configuration",
            )
            lo, hi = dual["ci95_interval"]
            c.source(lo <= q["pinn_price"] <= hi, f"pinn{d} seed {seed}: inside standard bracket")
            c.row(BOTH, f"{d} seed {seed}", name, seed, f"{q['pinn_price']:.5f}", pm(w["price"], w["std_err"]),
                  f"{1e4 * (q['pinn_price'] - w['price']):+.1f}", f"{q['mean_pde_rmse']:.2e}",
                  f"{w['variance_reduction_factor']:.2f}×", f"{q['pinn_history']['total_elapsed_sec']:.1f}", "inside")
        t = p["multi_seed_summary"]
        c.row(BOTH, f"{d} seed mean", name, seeds_std(t["pinn_price"]), seeds_std(t["oos_price"]),
              f"{t['mean_pde_rmse']['mean']:.2e}")
        c.row(QUEUE, f"{d} seed mean", f"pinn{d}", seeds_std(t["pinn_price"]), seeds_std(t["oos_price"]))
        c.text_in(BOTH, f"{d} CV factor", f"{o['variance_reduction_factor']:.2f}×")

    c.source(fl["plain_seed_inclusion"]["n_inside"] == 9 and fl["plain_seed_inclusion"]["n_total"] == 9,
             "9/9 plain seeds inside standard brackets")
    c.text_in(DOCS, "9/9 inside", "9/9")
    c.text_in(BOTH, "shape_convex params", "883", "46,787", "62,229", "5,120", "6,144")
    f2, a2, o2 = fl["pinn2d"], base["stage1"], old_fl["pinn2d"]
    for key, label in (("pinn_vs_fd_bps", "Inception error"), ("surface_err_median_bps", "Surface median"),
                       ("surface_err_mean_bps", "Surface mean"), ("surface_err_max_bps", "Surface max")):
        extra = [seeds_std(f2["multi_seed_summary"][key], 2)] if key in f2["multi_seed_summary"] else []
        digits = 3 if key != "surface_err_mean_bps" else 3
        c.row(BOTH, label, label, f"{a2[key]:.2f}", f"{o2[key]:.3f}", *(f"{f2['per_seed'][x][key]:.3f}" for x in SEEDS), *extra)
        if key != "surface_err_mean_bps":
            c.text_in(DOCS, label + " 2D primary", f"{f2[key]:.{digits}f}")
    c.source(f2["pinn_history"]["mean_pde_rmse"] < a2["pinn_history"]["mean_pde_rmse"], "2D shape_convex PDE residual is below Adam's")
    c.row(METHOD, "CV table ratchet", "4D ratchet, own policy", *(
        slashed((fl["ratchet4d"]["per_seed"][x]["fl_4d_ratchet_oos"][k] for x in SEEDS), f)
        for k, f in (("raw_std_err", ".5f"), ("std_err", ".5f"), ("variance_reduction_factor", ".2f"))))


def check_dual(c: Checker, s: dict[str, Any]) -> None:
    fl, gap, up, old_fl = s["fl"], s["gap"], s["up"], s["old_fl"]
    for d, name in LABEL.items():
        q, h, oq = fl["dual_fl"][d], gap["plain"][d]["final"], old_fl["dual_fl"][d]
        c.source(q["price_in_ci95"] and h["point_in_interval"], f"{d}: primary price inside standard & historical brackets")
        c.source(q["n_outer"] == 256 and h["n_outer"] == 384 and gap["plain"][d]["lb"]["n_paths"] == 600_000,
                 f"{d}: documented dual budgets")
        c.row(BOTH, f"{d} standard bracket", name, pm(q["lb_mean"], q["lb_se"]), pm(q["ub_mean"], q["ub_se"]),
              f"{q['point_estimate']:.5f}", ci(q["ci95_interval"]), pm(q["mean_gap_bps"], q["gap_se_bps"], 1, True),
              f"{q['ci95_gap_bps']:.1f}", f"{oq['ci95_gap_bps']:.1f}", f"{up['dual'][d]['gap_bps']:.1f}", "Yes")
        c.row(BOTH, f"{d} high-budget bracket", name, pm(h["lower_bound"], h["lower_se"], 6),
              pm(h["upper_bound"], h["upper_se"], 6), f"{h['point_estimate']:.5f}", ci(h["ci95_interval"]),
              pm(h["mean_gap_bps"], h["gap_se_bps"], 2, True), f"{h['ci95_gap_bps']:.2f}", "Yes")
        t, p = gap["plain"][d]["sensitivity"], gap["plain"][d]["pilot"]
        a, b, e = t["grid_65x31_vs_51x21_bps"], t["actions_81_vs_41_bps"], t["substeps_48_vs_24_bps"]
        c.row(BOTH, f"{d} discretization sensitivity", name, pm(a["mean_diff_bps"], a["se_diff_bps"], 2, True),
              pm(b["mean_diff_bps"], b["se_diff_bps"], 2, True),
              pm(e["mean_diff_bps"], e["unpaired_se_diff_bps"], 2, True),
              f"{p['baseline_se_bps']:.2f} → {p['improved_se_bps']:.2f}")
        c.source(a["mean_diff_bps"] < -2 * a["se_diff_bps"] and b["mean_diff_bps"] > 0
                 and abs(e["mean_diff_bps"]) < 2 * e["unpaired_se_diff_bps"], f"{d}: signs of b_grid, b_action, b_substep")
    q = gap["ratchet_4d_sensitivity"]
    a, b, e = q["grid_65x33_vs_51x25_bps"], q["actions_81_vs_41_bps"], q["substeps_48_vs_24_bps"]
    c.row(BOTH, "ratchet discretization sensitivity", "4D ratchet", pm(a["mean_diff_bps"], a["se_diff_bps"], 2, True),
          pm(b["mean_diff_bps"], b["se_diff_bps"], 2, True), pm(e["mean_diff_bps"], e["unpaired_se_diff_bps"], 2, True))
    c.text_in((README, QUEUE), "standard widths", slashed((fl["dual_fl"][d]["ci95_gap_bps"] for d in DIMS), ".1f"))
    c.text_in((README, QUEUE), "high-budget widths",
              slashed((gap["plain"][d]["final"]["ci95_gap_bps"] for d in DIMS), ".2f"))
    c.text_in(README, "v2 widths", slashed((up["dual"][d]["gap_bps"] for d in DIMS), ".1f"))
    c.text_in(BOTH, "bracket framing", "sampling-only numerical primal-dual bracket")


def check_pilot(c: Checker, s: dict[str, Any]) -> None:
    fl, x, y = s["old_fl"], s["pilot"], s["pilot_fl"]
    ratios = []
    for d, seed in (("2d", "2026"), ("4d", "2026"), ("5d", "2026"), ("5d", "2028")):
        old, new = x[f"{d}_s{seed}"]["old_results"]["summary"], x[f"{d}_s{seed}"]["new_pilot"]["summary"]
        p, q = fl["pinn" + d]["per_seed"][seed], y["pinn" + d]["per_seed"][seed]
        g0, g1 = old["gamma"]["worst_value"], new["gamma"]["worst_value"]
        ratios.append(g0 / g1)
        tail = []
        if seed == "2026":
            z = y["dual_fl"][d]
            tail = [f"{fl['dual_fl'][d]['ci95_gap_bps']:.1f} → {z['ci95_gap_bps']:.1f}", "Yes" if z["price_in_ci95"] else "No"]
        c.row(BOTH, f"pilot {d} seed {seed}", f"{DIMS[d]}, seed {seed}", f"{g0:.2f} → {g1:.2f}", f"{g0 / g1:.0f}×",
              f"{old['gamma']['n_violations']:,} → {new['gamma']['n_violations']:,}",
              f"{old['n_slices_failing_99pct']} → {new['n_slices_failing_99pct']}",
              f"{1e4 * (p['pinn_price'] - p['oos_price']):+.1f} → {1e4 * (q['pinn_price'] - q['oos_price']):+.1f}",
              f"{p['mean_pde_rmse']:.2e} → {q['mean_pde_rmse']:.2e}", *tail)
        c.source(new["n_slices_failing_99pct"] > 0, "pilot still fails the shape gate")
    c.source(round(min(ratios)) == 11 and round(max(ratios)) == 17, "worst gamma shrinks 11-17x")
    c.text_in((README, QUEUE), "pilot gamma range", "11-17×")
    c.text_in(METHOD, "pilot gamma range", "11 to 17 times")
    old_med, new_med = fl["pinn2d"]["surface_err_median_bps"], y["pinn2d"]["surface_err_median_bps"]
    c.text_in(DOCS, "pilot surface median", f"{old_med:.2f}", f"{new_med:.2f}")
    c.text_in(README, "pilot widths", slashed((y["dual_fl"][d]["ci95_gap_bps"] for d in DIMS), ".1f"))
    c.text_in(README, "pilot decision", "not promoted")
    c.text_in(METHOD, "pilot decision", "Not promoted")
    c.text_in(QUEUE, "pilot decision", "Ikke tatt i bruk")


def check_submod(c: Checker, s: dict[str, Any]) -> None:
    sub = s["submod"]
    for g in sub["grids"]:
        ic = g["slice_groups"]["interior_tau_gt_0"]["cellwise_rect"]
        ac = g["slice_groups"]["all_slices_including_tau0"]["cellwise_rect"]
        c.row(BOTH, f"submod {g['label']}", "×".join(map(str, g["grid"])),
              f"{ic['max_positive_rect_bps']:.4f}", f"{100 * ic['frac_gt_1e-4']:.3f}%",
              f"{ic['max_v_wa']:.2e}", f"{ic['pos_to_neg_ratio']:.2e}",
              f"{ac['max_positive_rect_bps']:.4f}", f"{ac['max_v_wa']:.2e}")
    chk = sub["finest_grid_shape_net_check"]
    c.source(chk["t0_inception_pinn"] == s["fl"]["pinn2d"]["pinn_price"], "kill-test uses the current 2D checkpoint")
    c.text_in(BOTH, "submod hotspot",
              f"{chk['t0_inception_signed_err_bps']:+.3f}",
              *(f"{chk['surface_51x31_t0'][k]:.3f}" for k in ("median_abs_err_bps", "mean_abs_err_bps", "max_abs_err_bps")),
              f"{chk['hotspots']['interior_cellwise_v_wa']['signed_err_bps']:+.3f}",
              f"{chk['hotspots']['all_cellwise_v_wa']['signed_err_bps']:+.3f}")


def check_revision(c: Checker, s: dict[str, Any]) -> None:
    """Revision studies in ``results_exp_paper/``."""
    fl, arms, hardware = s["fl"], s["ablation"]["ablation4d"], s["ablation"]["hardware_rwf"]
    refine, seeds5, regimes = s["refine"]["dimensions"], s["seeds5"]["dimensions"], s["regimes"]["regimes"]

    def failing(q: dict[str, Any]) -> tuple[int, int]:
        m = q["shape_audit"]["summary"]
        return m["n_slices_failing_99pct"], m["n_slices_failing_strict"]

    def run_row(docs: str | Iterable[str], label: str, q: dict[str, Any]) -> None:
        o = q["oos"]
        c.row(docs, "revision run " + label, label, f"{q['params_k']:,}", f"{q['rows']:,}", f"{q['config']['w_no_arb']:g}",
              f"{q['pinn_price']:.5f}", pm(o["price"], o["std_err"]), f"{o['pinn_minus_oos_bps']:+.1f}",
              f"{q['mean_pde_rmse']:.2e}", "{} / {}".format(*failing(q)), f"{q['train_elapsed_sec']:.1f}")

    # Same-hardware baseline and matched-budget ablation
    for d, name in LABEL.items():
        run_row(BOTH, f"{name}, hardware_rwf", hardware[d])
    for name, q in arms.items():
        run_row(METHOD, name, q)
        c.source(failing(q) == ((0, 0) if name.startswith("shape") else (118, 118)), f"{name}: 0/118 or 118/118 slices fail")
    rwf, shape = arms["rwf_47x3_nopen"], arms["shape_s8_a10"]
    run_row(README, "4D matched, rwf_47x3_nopen", rwf)
    run_row(README, "4D matched, shape_s8_a10", shape)
    c.source(rwf["rows"] == shape["rows"] and rwf["steps"] == shape["steps"] and rwf["solver_k"] == shape["solver_k"]
             and rwf["config"]["w_no_arb"] == shape["config"]["w_no_arb"] == 0.0, "matched arms share rows, steps and solver")
    ratio, gain = rwf["mean_pde_rmse"] / shape["mean_pde_rmse"], 1e4 * (shape["oos"]["price"] - rwf["oos"]["price"])
    times = (f"{shape['train_elapsed_sec']:.1f}", f"{rwf['train_elapsed_sec']:.1f} s")
    c.row(README, "matched pair", "At matched budget", f"{ratio:.1f}×", f"{gain:.1f} bps",
          f"{shape['train_elapsed_sec'] / rwf['train_elapsed_sec']:.1f}×", *times, table=False)
    c.row(METHOD, "matched pair", "Matched pair.", f"{ratio:.1f}×", f"{gain:.1f} bps", *times, table=False)
    c.row(QUEUE, "matched pair", "hardware_rwf + ablation4d", f"{shape['mean_pde_rmse']:.2e}", f"{rwf['mean_pde_rmse']:.2e}",
          f"{shape['oos']['price']:.5f}", f"{rwf['oos']['price']:.5f}", "0/118", "118/118", *times)
    speed = [hardware[d]["train_elapsed_sec"] / fl["pinn" + d]["pinn_history"]["total_elapsed_sec"] for d in DIMS]
    c.source(round(speed[1], 1) == 1.0, "4D training time equals the same-hardware baseline")
    c.row(README, "same-hardware times", "Against the same-hardware", f"{speed[0]:.1f}× faster in 2D", f"{1 / speed[2]:.1f}× slower in 5D",
          f"{hardware['2d']['pinn_price']:.5f}", f"{s['old_fl']['pinn2d']['pinn_price']:.5f}", table=False)

    # Refined brackets, with the two regimes at a smaller budget
    def bracket_row(label: str, b: dict[str, Any], grid: str, budget: str, inside: dict[str, Any]) -> None:
        c.row(BOTH, "refined bracket " + label, label, grid, budget, pm(b["lower_bound"], b["lower_se"], 6),
              pm(b["upper_bound"], b["upper_se"], 6), ci(b["ci95_interval"]), pm(b["mean_gap_bps"], b["gap_se_bps"], 2, True),
              f"{b['ci95_gap_bps']:.2f}", f"{inside['n_inside']}/{inside['n']}")

    last = []
    for d, name in LABEL.items():
        q, held = refine[d], seeds5[d]["summary"]["containment"]
        b, up = q["final_bracket"], q["final_bracket"]["upper_run"]
        c.source(q["checkpoint_sha256"] == fl["pinn" + d]["checkpoint_sha256"] and b["point_in_ci95"],
                 f"{d}: refined bracket holds the current primary checkpoint")
        bracket_row(name, b, "×".join(map(str, q["selected_grid"])), f"{b['lower_n_paths']:,} / {up['n_outer']}", held["refined"])
        steps = [q["grid_ladder"]["paired_diffs"][k] for k in ("65x31_minus_51x21", "101x51_minus_65x31", "161x81_minus_101x51")]
        steps.append(q["finest_grid_check"]["paired_diffs"]["201x101_minus_161x81"])
        last.append(abs(steps[-1]["mean_diff_bps"]))
        sub = q["substep_comparison"]
        c.row(METHOD, "grid ladder " + d, name, *(pm(z["mean_diff_bps"], z["se_diff_bps"], 2, True) for z in steps),
              pm(sub["mean_diff_bps"], sub["unpaired_se_diff_bps"], 2, True))
    c.text_in((README, QUEUE), "last grid step", f"{min(last):.2f}-{max(last):.2f} bps")
    c.text_in(METHOD, "last grid step", f"{min(last):.2f} to {max(last):.2f} bps")
    c.text_in((README, QUEUE), "refined widths", slashed((refine[d]["final_bracket"]["ci95_gap_bps"] for d in DIMS), ".2f"))

    # Five seeds
    total = {"shape": 0, "standard": 0, "refined": 0}
    for d, name in LABEL.items():
        q = seeds5[d]["summary"]
        held, n_shape = q["containment"], sum(q["shape_audit"]["passed_strict"].values())
        c.source(q["seeds"] == ["2026", "2027", "2028", "2029", "2030"], f"{d}: five seeds")
        total["shape"] += n_shape
        for k in ("standard", "refined"):
            total[k] += held[k]["n_inside"]
        c.row(METHOD, "five seeds " + d, name, seeds_std(q["pinn_price"]), seeds_std(q["oos_price"]), f"{q['mean_pde_rmse']['mean']:.2e}",
              f"{n_shape}/5", f"{held['standard']['n_inside']}/5", f"{held['refined']['n_inside']}/5")
        for seed in SEEDS:
            c.source(seeds5[d]["per_seed"][seed]["pinn_price"] == fl["pinn" + d]["per_seed"][seed]["pinn_price"],
                     f"{d} seed {seed}: revision study uses the current checkpoint")
    miss = 1e4 * (refine["4d"]["final_bracket"]["ci95_interval"][0] - seeds5["4d"]["per_seed"]["2030"]["pinn_price"])
    c.source(miss > 0 and not seeds5["4d"]["summary"]["containment"]["refined"]["price_in_ci95"]["2030"], "4D seed 2030 is below")
    for doc, start in ((README, "Five seeds, 2026-2030"), (METHOD, "In total"), (QUEUE, "| ✅ | seeds5")):
        c.row(doc, "five-seed totals", start, *(f"{total[k]}/15" for k in ("shape", "standard", "refined")), f"{miss:.1f} bps", table=False)

    # Two further 4D regimes
    gains, gate = [], []
    for k, q in regimes.items():
        t, w = q["summary"], q["runs"]["rwf_s2026"]
        shapes = [q["runs"]["shape_s" + x] for x in SEEDS]
        dual = shapes[0]["dual_refined"]
        gains.append(f"{t['optimal_control_gain']['shape_s2026']['gain_bps']:+.2f}")
        gate.append(failing(w)[0])
        c.source(all(failing(z) == (0, 0) for z in shapes) and failing(w)[1] == 118 and t["containment"]["n_inside"] == 3,
                 f"regime {k}: 0/118 against 118/118 strict failures, 3/3 seeds inside")
        bracket_row(f"4D regime {k}", q["refined_bracket"], f"{dual['n_w']}×{dual['n_a']}",
                    f"{shapes[0]['oos']['n_paths']:,} / {dual['n_outer']}", t["containment"])
        c.row(METHOD, f"regime {k} shape", f"| {k} | shape_convex", seeds_std(t["shape_pinn_price"]), seeds_std(t["shape_oos_price"]),
              f"{sum(z['mean_pde_rmse'] for z in shapes) / 3:.2e}", "0 / 0", gains[-1])
        c.row(METHOD, f"regime {k} rwf", f"| {k} | rwf_mlp", f"{w['pinn_price']:.5f}", pm(w["oos"]["price"], w["oos"]["std_err"]),
              f"{w['mean_pde_rmse']:.2e}", "{} / {}".format(*failing(w)), f"{t['optimal_control_gain']['rwf_s2026']['gain_bps']:+.2f}")
    short = f"{float(gains[0]):+.1f} bps"
    c.row(README, "regimes", "Two more 4D regimes", "0/118", "118/118", f"{gate[0]} and {gate[1]}", short, f"{gains[1]} bps", table=False)
    c.row(QUEUE, "regimes", "regimes4d", "3/3", *(f"{q['refined_bracket']['ci95_gap_bps']:.2f}" for q in regimes.values()),
          "0/118", "118/118", f"{gate[0]} og {gate[1]}", short, f"{gains[1]} bps")

    # Effect of the unified 2D formula and of the 5D tail fix
    before, now = s["pre_fix"], fl
    peaks = [slashed((x["pinn2d"]["per_seed"][z]["surface_err_max_bps"] for z in SEEDS), ".2f") for x in (before, now)]
    errors = [seeds_std(x["pinn2d"]["multi_seed_summary"]["pinn_vs_fd_bps"], 2) for x in (before, now)]
    c.row(BOTH, "unified 2D formula", " → ".join(peaks), " → ".join(errors), table=False)
    c.source(all(before["pinn5d"]["per_seed"][z]["pinn_price"] == now["pinn5d"]["per_seed"][z]["pinn_price"] for z in SEEDS),
             "the 5D tail fix left the stored prices unchanged")
    for doc in BOTH:
        c.text_in(doc, "5D tail fix", "equity factor $E(\\tau, z)$", "stays convex across $w_{\\max}$")


def check_ratchet(c: Checker, s: dict[str, Any]) -> None:
    r, old = s["fl"]["ratchet4d"], s["old"]
    for q in s["frozen"]["rows"]:
        lift = pm(q["paired_lift_bps"], q["paired_lift_se_bps"], 2, True)
        c.row(BOTH, f"counterfactual {q['seed']}", str(q["seed"]), f"{q['oos_off']:.6f}", f"{q['oos_on']:.6f}", lift,
              f"{q['pinn_minus_oos_off_bps']:+.1f} → {q['pinn_minus_oos_on_bps']:+.1f}")
        c.text_in(QUEUE, f"counterfactual {q['seed']}", lift)
        c.source(q["n_paths"] == 300_000, "counterfactual uses 300,000 paths")
    a, b = old["multi_seed_summary"], r["multi_seed_summary"]
    for label, key, digits, sign in (
        ("2D ratchet error", "fl_2d_ratchet_vs_fd_bps", 1, False), ("4D ratchet PINN price", "fl_4d_ratchet_price", 5, False),
        ("4D own-policy OOS", "fl_4d_ratchet_oos_price", 5, False), ("4D 2D-FD-policy OOS", "fl_4d_fd_policy_oos_price", 5, False),
        ("PINN - own OOS", "pinn_vs_own_oos_gap_bps", 1, True), ("PINN - 2D-FD-policy OOS", "pinn_vs_fd_policy_gap_bps", 1, True),
    ):
        c.row(BOTH, "before/after " + label, label, seeds_std(a[key], digits, sign), seeds_std(b[key], digits, sign))
    own = [1e4 * (q["fl_4d_ratchet_oos_price"]["mean"] - q["fl_4d_fd_policy_oos_price"]["mean"]) for q in (a, b)]
    c.row(BOTH, "own minus FD policy", "Own - 2D-FD-policy OOS", f"{own[0]:+.1f}", f"{own[1]:+.1f}")
    c.text_in(QUEUE, "ratchet summary", f"{a['fl_2d_ratchet_vs_fd_bps']['mean']:.1f} → {b['fl_2d_ratchet_vs_fd_bps']['mean']:.1f}",
              f"{own[0]:+.1f} → {own[1]:+.1f}",
              f"{a['pinn_vs_own_oos_gap_bps']['mean']:+.1f} → {b['pinn_vs_own_oos_gap_bps']['mean']:+.1f}")
    per = r["per_seed"]
    c.source(all(per[x]["fl_4d_ratchet_dual"]["price_in_ci95"] for x in SEEDS), "ratchet price inside on 3/3 seeds")
    c.source(not old["fl_4d_ratchet_dual"]["point_in_interval"], "old ratchet price was outside")
    c.source(all(per[x]["fl_4d_ratchet_oos_price"] > per[x]["fl_4d_fd_policy_oos_price"] for x in SEEDS),
             "own policy beats the FD policy on 3/3 seeds")
    c.text_in(DOCS, "ratchet inside", "3/3")
    c.row(BOTH, "ratchet widths", "ci95_gap_bps", f"{old['fl_4d_ratchet_dual']['gap_bps']:.1f}",
          slashed((per[x]["ratchet_dual_ci95_gap_bps"] for x in SEEDS), ".1f"))

    def dominance(block: dict[str, Any]) -> tuple[str, float]:
        diffs = [[1e4 * (u - v) for u, v in zip(block["per_seed"][x]["value_slices"]["ratchet_4d"],
                                               block["per_seed"][x]["value_slices"]["plain_4d"])] for x in SEEDS]
        return " / ".join(str(sum(z < 0 for z in w)) for w in diffs), min(min(w) for w in diffs)

    (n0, w0), (n1, w1) = dominance(old), dominance(r)
    c.row(BOTH, "slice dominance", "61-point slice", f"{n0}, worst {w0:.1f} bps", f"{n1}, worst {w1:.1f} bps")
    dom = [per[x]["ratchet_dominance"] for x in SEEDS]
    c.source(all(q["n_grid"] == 2196 for q in dom), "dominance grid has 2,196 points")
    counts, worst = " / ".join(str(q["n_violations"]) for q in dom), slashed((q["worst_violation_bps"] for q in dom), ".1f")
    c.row(BOTH, "grid dominance", "2,196-point grid", counts, worst)
    c.text_in(QUEUE, "grid dominance", counts, f"{min(q['worst_violation_bps'] for q in dom):.1f}")
    joint = [per[x]["ratchet_option_value_joint"]["ci95_bps"] for x in SEEDS]
    for x, j in zip(SEEDS, joint):
        q, f = per[x]["fl_4d_ratchet_dual"], per[x]["fl_4d_fd_policy_oos"]
        c.row(BOTH, f"ratchet seed {x}", x, f"{per[x]['fl_2d_ratchet_vs_fd_bps']:.1f}", f"{q['point_estimate']:.5f}",
              pm(q["lb_mean"], q["lb_se"]), pm(f["price"], f["std_err"]), pm(q["ub_mean"], q["ub_se"]),
              ci(q["ci95_interval"]), f"{q['mean_gap_bps']:+.1f}", f"{q['ci95_gap_bps']:.1f}", "Yes", ci(j, 1, True))
    c.text_in(BOTH, "joint option bracket", ci((min(j[0] for j in joint), max(j[1] for j in joint)), 1, True))
    c.row(BOTH, "ratchet price table", "4D Ratchet (fltorch LM)", seeds_std(b["fl_4d_ratchet_price"]),
          pm(r["fl_4d_ratchet_oos"]["price"], r["fl_4d_ratchet_oos"]["std_err"]))
    c.row(BOTH, "plain price table", "4D Plain (fltorch LM)", seeds_std(b["fl_4d_plain_price"]),
          pm(r["fl_4d_plain_oos"]["price"], r["fl_4d_plain_oos"]["std_err"]))
    c.row(BOTH, "FD policy table", "4D Ratchet, 2D FD policy", pm(r["fl_4d_fd_policy_oos"]["price"], r["fl_4d_fd_policy_oos"]["std_err"]))
    c.text_in(BOTH, "2D FD option value", f"{r['fd_2d_ratchet_option_value_bps']:+.1f}")
    c.source(not per["2028"]["fl_4d_plain_dual"]["price_in_ci95"] and per["2026"]["fl_4d_plain_dual"]["price_in_ci95"]
             and per["2027"]["fl_4d_plain_dual"]["price_in_ci95"], "plain-with-mortality price outside on seed 2028 only")
    cfg = per["2026"]["config"]
    c.source((cfg["w_w0"], cfg["w_term"], cfg["n_pde"], cfg["n_term"], cfg["n_bc"], cfg["first_period_steps"],
              cfg["warm_period_steps"], cfg["n_rad_passes"]) == (1.0, 10.0, 3584, 4096, 512, 48, 24, 3),
             "documented ratchet configuration")


def check_pino(c: Checker, s: dict[str, Any]) -> None:
    from scipy.stats import t as student_t

    p = s["fl"]["pino_v4"]
    versions = (p["v2_ref"], p["v3_ref"], p["unseen_summary"])
    c.source(all(q["n_unseen"] == 60 for q in versions), "PINO comparison uses 60 contracts")
    for label, key, f in (
        ("RMSE (bps)", "rmse_bps", ".1f"), ("Median abs error", "median_err_bps", ".1f"),
        ("Mean abs error", "mean_err_bps", ".1f"), ("Mean signed error", "mean_signed_err_bps", "+.1f"),
        ("Std of signed error", "signed_std_bps", ".1f"), ("Max abs error", "max_err_bps", ".1f"),
        ("Contracts > 2 SE below", "n_below_lsm_2se", "d"),
    ):
        c.row(BOTH, "PINO " + label, label, *(format(q[key], f) for q in versions))
    c.text_in(DOCS, "v4 RMSE", f"{p['unseen_summary']['rmse_bps']:.1f}")
    common = p["common_reference"]
    for label, pair, other, wins in (("v4 vs v2", p["paired_vs_v2"], "v4_vs_v2", "n_v4_wins"),
                                     ("v4 vs v3", p["paired_vs_v3"], "v4_vs_v3", "n_v4_wins"),
                                     ("v3 vs v2", p["v3_vs_v2"], "v3_vs_v2", "n_v3_wins")):
        q = common["paired"][other]
        c.row(BOTH, "paired " + label, label,
              f"{pm(pair['paired_abs_diff_mean_bps'], pair['paired_abs_diff_se_bps'], 1, True)} ({pair[wins]}/60)",
              f"{pm(q['paired_abs_diff_mean_bps'], q['paired_abs_diff_se_bps'], 1, True)} ({q['n_wins']}/60)")
    z = p["paired_vs_v2"]["paired_abs_diff_mean_bps"] / p["paired_vs_v2"]["paired_abs_diff_se_bps"]
    pval = 2 * student_t.sf(abs(z), 59)
    c.source(0.05 / 3 < pval < 0.05, "v4 vs v2 is nominally significant but fails Bonferroni")
    c.text_in(DOCS, "v4 vs v2 significance", f"p ≈ {pval:.3f}", "0.0167", "Bonferroni")
    for q in (p["paired_vs_v2"], p["paired_vs_v3"]):
        c.text_in(QUEUE, "paired change", pm(q["paired_abs_diff_mean_bps"], q["paired_abs_diff_se_bps"], 1))
    own = p["v4_vs_own_oos"]
    c.source(common["ranking_by_rmse"] == ["v4", "v2", "v3"], "common-reference ranking v4, v2, v3")
    for rank, name in enumerate(common["ranking_by_rmse"], 1):
        q = common["versions"][name]
        c.row(BOTH, "common reference " + name, f"| {rank} | {name}", f"{q['mean_bps']:+.1f}", f"{q['mae_bps']:.1f}",
              f"{q['rmse_bps']:.1f}", f"{q['n_below_own_2se']}/60", f"{q['n_below_own_bonferroni']}/60",
              f"#{q['worst_policy_idx']}: {q['worst_diff_bps']:.1f}")
    c.text_in(BOTH, "own-policy decomposition", f"#{own['worst_policy_idx']}", f"{own['worst_diff_bps']:.1f}")
    c.text_in(QUEUE, "own-policy decomposition", f"{own['n_below_own_2se']}/60")
    for label, value in (("Mean absolute error (bps)", f"{own['mae_bps']:.1f}"), ("RMSE (bps)", f"{own['rmse_bps']:.1f}"),
                         ("More than 2 SE below", f"{own['n_below_own_2se']} / 60"),
                         ("Below after Bonferroni", f"{own['n_below_own_bonferroni']} / 60")):
        c.row(METHOD, "own-policy " + label, label, value)
    beats = [1e4 * (q["pino_oos_norm"] - q["lsm_norm"]) for q in p["unseen_policies"]]
    c.source(min(beats) > 0, "v4 policy beats LSM on 60/60 contracts")
    c.text_in(BOTH, "v4 policy vs LSM", f"{sum(beats) / 60:.1f} bps on average")

    cert = p["dual_certificates"]
    rows = cert["rows"]
    c.source(len(rows) == cert["n_contracts"] == 60 and cert["n_outer"] == 64 and cert["n_oos"] == 100_000,
             "60 certificates with the documented budget")
    c.source({q["checkpoint_sha256"] for q in rows} == {p["checkpoint_sha256"]}, "certificates match the checkpoint")
    c.source(all(abs(q["pinn_price"] - u["pino_norm"]) < 1e-9 for q, u in zip(rows, p["unseen_policies"])),
             "certificates match the evaluated contracts")
    inside = sum(q["price_inside_ci95"] for q in rows)
    below, above = sum(q["pinn_price"] < q["lb_95"] for q in rows), sum(q["pinn_price"] > q["ub_95"] for q in rows)
    gap, width = f"{cert['mean_gap_bps']:+.1f}", f"{cert['mean_ci95_gap_bps']:.1f}"
    c.row(README, "certificates", "60 / 60", gap, width, f"{inside}/60 ({100 * inside / 60:.0f}%)", f"{below} / {above}")
    for label, value in (("Mean UB - LB (bps)", gap), ("Mean 95% gap (bps)", width), ("PINO price inside", f"{inside} / 60"),
                         ("PINO price below / above", f"{below} / {above}"), ("Contracts certified", "60 / 60")):
        c.row(METHOD, "certificates " + label, label, value)
    c.row(QUEUE, "certificates", "60/60", gap, width, f"{100 * inside / 60:.0f} %")
    for name, q in (("FiLM-PINO v2", s["base"]["stage3"]["solvency2"]), ("FiLM-PINO v3", s["fl"]["pino_v3"]["solvency2"]),
                    ("FLParametricPINO v4", p["solvency2"])):
        m, speed = q["scr_metrics"], q["pino_price_only"]
        c.row(README, "throughput " + name, name, f"{speed['elapsed_sec']:.3f}", f"{speed['throughput_val_per_sec']:,.0f}",
              f"{m['var_995']:,.0f}", f"{m['cvar_995']:,.0f}", f"{m['bootstrap_var_995_se']:,.0f}")


def check_modules(c: Checker, s: dict[str, Any]) -> None:
    v = s["v3"]
    # H1-HW parity
    regimes = v["calibration"]["hybrid_mc_parity"]["regime_summary"]
    c.source(len(regimes) == 5 and all(q["n_quotes"] == 35 for q in regimes), "five regimes with 35 quotes each")
    for q in regimes:
        c.row(BOTH, "parity " + q["regime"], q["regime"], f"{q['hybrid_rmse_bps']:.1f}", f"{q['hybrid_max_abs_bps']:.1f}",
              f"{q['pure_rmse_bps']:.1f}", f"{q['mean_mc_se_bps']:.1f}", f"{q['uplift_rmse_bps']:.1f}",
              f"{q['n_uplift_outside_2se']}/35", f"{q['discretization_rmse_bps']:.1f}")
    for key in ("hybrid_rmse_bps", "pure_rmse_bps"):
        values = [q[key] for q in regimes]
        c.text_in(DOCS, "parity range " + key, f"{min(values):.1f}-{max(values):.1f}")
    c.text_in(BOTH, "calibration fit", f"{v['calibration']['noisy_iv_rmse_bps']:.3f}", f"{v['calibration']['noisy_iv_max_abs_bps']:.3f}")
    curve = v["yield_curve_hw"]
    c.source(curve["max_curve_abs_error"] == 0.0, "curve reproduced within tolerance")
    c.text_in(BOTH, "curve fit", f"{curve['caplet_rmse_bps']:.4f}", f"{curve['hhw_bridge']['max_abs_zero_rate_error_bps']:.1f}")
    c.text_in(README, "curve scope", "standalone")
    c.text_in(METHOD, "curve scope", "Standalone Curve Demonstrator")

    # SR 26-2 sweep and the single-slice check
    sweep = v["sr26_2_multi_period"]
    worst_rms, n_models = 0.0, 0
    for d, models in sweep["models"].items():
        for name, q in models.items():
            n_models += 1
            m = q["summary"]
            c.source(q["n_points"] == 4096 and len(q["slices"]) + len(q["anniversary_checks"]) == 118,
                     f"{name}: 118 slices of 4,096 points")
            c.source(q["passed_pde_residual"] and q["passed_99pct"] and q["passed_strict"]
                     and m["n_slices_failing_99pct"] == 0,
                     f"{name}: passes PDE and strict shape gates (0/118)")
            worst_rms = max(worst_rms, m["max_pde_rms"])
            c.row(BOTH, "sweep " + name, DIMS[d], name + ".pt",
                  *(f"{m[g]['n_violations']:,} ({m[g]['worst_value']:.2e})" for g in ("delta", "gamma", "va")),
                  f"{m['max_pde_rms']:.2e}", "0/118", "Pass", "PASS")
    c.source(n_models == 9, "nine checkpoints in the sweep")
    c.text_in(BOTH, "sweep range", f"{worst_rms:.2e}", "4,096", "SR 26-2", "April 17, 2026", "SR 11-7", "0/118")
    c.text_in(QUEUE, "sweep range", f"{worst_rms:.2e}".replace("e-0", "e-"), "SR 26-2", "9/9", "0/118")
    for d, name in LABEL.items():
        q = v["sr11_7"][d]
        w = q["worst_no_arb_violations"]
        c.source(q["passed_basic_bounds"], f"{d}: single-slice check passes")
        c.row(METHOD, "single slice " + d, name, f"{q['pde_residual_rms']:.3e}", f"{q['pde_residual_max_abs']:.3e}",
              *(f"{w[g]['n_violations']} / {w[g]['min_val']:.2e}" for g in ("delta", "gamma", "sens_a")), "PASS")
        g = q["atm_hessian_greeks"]
        c.row(METHOD, "Hessian " + d, name, *(f"{g[k]:.4f}" for k in (
            "value", "delta", "gamma", "cross_wa", "vega_v", "vanna", "volga", "rho", "cross_wr", "cross_vr", "mort_sens") if k in g))

    # IFRS 17
    a, b, free = v["ifrs17"], v["ifrs17_new_business"], v["ifrs17_new_business"]["without_front_load"]
    pa, pb = v["ifrs17_market_proxy"], v["ifrs17_new_business_market_proxy"]
    for label, key in (("Premium", "premium"), ("Best Estimate Liability", "bel"), ("Risk Adjustment", "ra"),
                       ("| CSM |", "csm"), ("Loss component", "loss_component")):
        c.row(BOTH, "IFRS 17 " + label, label, *(f"{q[key]:,.2f}" for q in (a, b, free, pa, pb)))
    c.row(BOTH, "IFRS 17 groups", "Profitable / onerous groups",
          *(f"{q['profitable_group_count']} / {q['onerous_group_count']}" for q in (a, b, free, pa, pb)))
    c.source(all(q["relative_identity_error"] == 0 for q in (a, b, pa, pb)), "IFRS 17 identity error is 0")
    c.source(a["ra_risk_type"] == b["ra_risk_type"] == "non_financial" and a["csm_amortization_mode"] == "per_group",
             "headline RA is non-financial and CSM is released per group")
    c.source(free["csm"] > 0 and free["onerous_group_count"] == 0, "new business is profitable at zero load")
    c.text_in(QUEUE, "IFRS 17", *(f"${q['ra']:,.2f}" for q in (a, b, pa, pb)))
    c.text_in(BOTH, "IFRS 17 margin", f"{b['fee_margin_before_load_and_ra']:,.2f}", f"{free['csm']:,.2f}")

    # Solvency II
    i, e, large = v["solvency2_is"]["scr_metrics"], v["solvency2_is"]["equal_budget_mc"], s["fl"]["pino_v4"]["solvency2_is"]["scr_metrics"]
    c.source(v["solvency2_is"]["n_replicates"] == e["n_replicates"] == 32, "32 scrambles and 32 plain replicates")
    for label, key, red in (("99.5% VaR ± SE", "var_995", "measured_se_reduction_var"), ("99.5% ES ± SE", "es_995", "measured_se_reduction_es")):
        c.row(BOTH, label, label, *(f"{q[key]:,.0f} ± {q[key + '_se']:,.0f}" for q in (large, i, e)), f"{e[red]:.1f}×")
    c.row(BOTH, "VaR intervals", "Student-", "[{:,.0f}, {:,.0f}]".format(*i["var_995_ci95"]),
          "[{:,.0f}, {:,.0f}]".format(*e["var_995_ci95"]))
    c.text_in(QUEUE, "IS VaR", f"${i['var_995']:,.0f} ± ${i['var_995_se']:,.0f}")
    f = v["solvency2_forward_1yr"]
    m = f["scr_metrics"]
    c.source(f["n_scenarios"] == 50_000, "forward run has 50,000 scenarios")
    c.text_in(DOCS, "forward VaR", f"{m['var_995']:,.0f}")
    c.row(README, "forward run", f"{m['var_995']:,.0f}", f"{m['scr_pct_of_aum']:.2f}%", f"{m['bootstrap_var_995_se']:.0f}",
          f"{m['cvar_995']:,.0f}", f"{f['mean_first_year_death_benefit_pv']:.1f}", f"{100 * f['surrender_fraction']:.2f}%")
    c.text_in(METHOD, "forward run", f"{m['scr_pct_of_aum']:.2f}%", f"{m['bootstrap_var_995_se']:.0f}", f"{m['cvar_995']:,.0f}")
    c.text_in(DOCS, "FP32 parity", f"{v['fp32_parity']['max_abs_price_err_bps']:.4f}")
    nulls = sum(q["var_995_raw_cdf"] is None for q in v["solvency2_is"]["replicate_metrics"])
    total = v["json_nonfinite_conversions"]["count"]
    shift, bnd = v["free_boundary"]["shift"], v["free_boundary"]["boundary"]
    missing = sum(x is None for k in ("w_surr", "dw_dv", "dw_dr") for w in shift[k] for x in w)
    missing += sum(x is None for k in ("w_surr", "residual") for x in bnd[k])
    c.source(total == 0 and nulls == 22 and missing == 35, "0 non-finite conversions; 22 raw-CDF and 35 boundary nulls normalized explicitly")
    c.text_in(README, "null conversions", "json_nonfinite_conversions", f"{nulls}", f"{missing}")
    c.text_in(METHOD, "null conversions", "json_nonfinite_conversions.count = 0", f"{nulls} of the 32 replicates", f"{missing} absent surrender-boundary")
    c.text_in(QUEUE, "null conversions", "json_nonfinite_conversions", f"{nulls}", f"{missing}")

    # FD convergence
    fd = v["fd_convergence"]
    for q, order in zip(fd["grids"], fd["observed_orders"]):
        step = [] if q.get("step_diff_bps") is None else [f"{q['step_diff_bps']:+.4f}"]
        c.row(BOTH, f"FD grid {q['grid']}", "×".join(map(str, q["grid"])), f"{q['inception_price']:.9f}", *step,
              *([] if order is None else [f"{order:.2f}"]), f"{q['guarantee_kink_offset_cells']:.2f}")
    std = fd["standard_grid"]
    c.text_in(DOCS, "FD reference error", f"{std['inception_err_vs_richardson_bps']:.3f}", f"{std['surface_max_err_vs_finest_bps']:.3f}")
    c.text_in(README, "FD caveat", "not a proven error bound", "kink-alignment")
    c.text_in(METHOD, "FD caveat", "not a proven error bound", "Kink alignment")

    # Hedging
    h = v["second_order_hedge"]
    c.source(h["n_paths"] == 50_000 and h["multi_leg_tc"], "50,000 paths with four-leg costs")
    ledger = []
    for label, q in (("4D, mortality off", h), ("5D, expected hazard", h["mortality_on"]["5d_mean_hazard"]),
                     ("4D, Gompertz", h["mortality_on"]["4d_gompertz"])):
        for tc, cost in (("tc_0bps", "0"), ("tc_10bps", "10")):
            run = q["runs"][tc]
            ledger.append(run["max_conservation_err_bps"])
            x, y = run["strategies"]["pinn_dvr"], run["strategies"]["pinn_dvr_gamma"]
            for name, z in (("pinn_dvr |", x), ("pinn_dvr_gamma |", y)):
                c.row(BOTH, f"hedge {label} {tc}", label, f"| {cost} |", name, f"{z['rmse_bps']:.1f}", f"{z['cvar_99_bps']:.1f}",
                      *(f"{z[k]:.1f}" for k in ("tc_equity_bps", "tc_bond_bps", "tc_varswap_bps", "tc_option_bps", "tc_total_bps")))
            c.text_in((README, QUEUE), f"hedge {label} {tc}", f"{x['rmse_bps']:.1f}→{y['rmse_bps']:.1f}")
            c.source((y["rmse_bps"] < x["rmse_bps"]) == (cost == "0"), f"{label}: gamma leg helps only without costs")
    c.text_in(BOTH, "ledger error", f"{min(ledger):.1e}", f"{max(ledger):.1e}")
    rows = [(v["no_trade_band"]["2d"][k], "2D FD delta", k) for k in ("0.0", "0.1")]
    rows += [(v["no_trade_band"]["4d"]["grid"][k][0], "4D PINN", b_) for k, b_ in (("pinn_dvr", "0.0"), ("pinn_dvr_band", "0.1"))]
    for q, label, scale in rows:
        c.row(BOTH, f"band {label} {scale}", label, f"| {scale} |", *(f"{q[k]:.2f}" for k in ("mean_tc_bps", "std_bps", "rmse_bps")))

    # Fair fees and the surrender boundary
    fee = v["fair_fee_frontier"]
    c.source(fee["n_converged"] == 12, "12/12 fair-fee roots converged")
    for g in fee["g_grid"]:
        c.row(BOTH, f"fair fee g={g}", f"$g = {100 * g:.0f}\\%$", *(f"{1e4 * q['alpha_star']:.2f}" for q in fee["rows"] if q["g"] == g))
    check = fee["verification"]
    for q in check["rows"]:
        c.row(METHOD, f"repricing g={q['g']} x0={q['x0']}", f"| {100 * q['g']:.0f}% | {q['x0']:.0f} |", f"{1e4 * q['alpha_star']:.2f}",
              pm(q["mc_price"], q["mc_se"]), f"{q['eps_bps']:+.1f}", pm(q["fee_error_bps"], q["fee_error_se_bps"], 2, True))
    c.text_in(DOCS, "repricing maxima", f"{check['max_abs_eps_bps']:.1f}", f"{check['max_abs_fee_error_bps']:.2f}")
    c.text_in(README, "IFT check", f"{check['max_ift_relative_diff']:.1e}".replace("e-0", "e-"))
    c.text_in(METHOD, "IFT check", f"{check['max_ift_relative_diff']:.1e}")
    ref = v["free_boundary"]["reference"]
    c.source(ref["n_found"] == 9 and v["free_boundary"]["n_found"] == 0, "boundary at k=1 only")
    c.text_in(DOCS, "base-state boundary", f"{ref['shift']['w_surr'][1][1]:.4f}")
    for vol, w in zip(ref["shift"]["v_values"], ref["shift"]["w_surr"]):
        c.row(BOTH, f"boundary v={vol}", f"$v = {vol:.2f}$", *(f"{x:.4f}" for x in w))

    # Ablation
    for q in v["ablation"]["results"]:
        c.row(README, "ablation " + q["name"], f"| {q['name']} |", f"{q['n_params']:,}", f"{q['ms_per_step']:.1f}", f"{q['final_loss']:.2e}",
              f"{q['fd_median_bps']:.2f}", f"{q['fd_mean_abs_bps']:.1f}", f"{q['fd_max_abs_bps']:,.1f}")
        if q["name"] not in ("lm_auto", "lm_woodbury"):
            c.row(METHOD, "ablation " + q["name"], q["name"], f"{q['n_params']:,}", f"{q['final_loss']:.2e}",
                  f"{q['fd_median_bps']:.2f}", f"{q['fd_max_abs_bps']:,.1f}")


def check_baselines(c: Checker, s: dict[str, Any]) -> None:
    """Main v1/v2 numbers, which are kept as baselines."""
    base, up = s["base"], s["up"]
    q = base["stage1"]
    c.row(README, "stage 1 FD", "FD2DSolver", f"{q['fd_price']:.5f}")
    c.row(README, "stage 1 LSM", "ControlRandomizedLSM-2D", f"{q['lsm_reg_price']:.5f}", f"{q['lsm_vs_fd_bps']:.2f}")
    for stage, d in (("stage2a", "4D"), ("stage2b", "5D")):
        o = base[stage]["oos"]["pinn"]
        c.row(README, stage, f"BackwardQVIPINN-{d}", f"{base[stage]['pinn_price']:.5f}", pm(o["price"], o["std_err"]))
    for key, label in (("2d", "2D BS (pinn_2d)"), ("2d_fd_oracle", "2D FD Oracle"), ("4d", "4D Heston+HW (pinn_4d)"), ("5d", "5D Mortality (pinn_5d)")):
        z = up["dual"][key]
        c.row(README, "v2 bracket " + key, label, pm(z["lower_bound"], z["lower_se"]), pm(z["upper_bound"], z["upper_se"]),
              f"{z['point_estimate']:.5f}", ci(z["ci95_interval"]), f"{z['gap_bps']:.1f}")
    scr = base["stage3"]["solvency2"]["scr_metrics"]
    c.text_in(README, "v2 SCR", f"${scr['var_995']:,.2f}", f"${scr['cvar_995']:,.2f}")
    u = base["stage3"]["unseen_summary"]
    c.text_in(README, "v2 PINO, 20 contracts", *(f"{u[k]:.2f} bps" for k in ("median_err_bps", "mean_err_bps", "max_err_bps")))


def check_prose(c: Checker, s: dict[str, Any]) -> None:
    """Statements in running text, tied to the sentence they belong to and recomputed from the metrics."""
    fl, v, base, up, gap, old = s["fl"], s["v3"], s["base"], s["up"], s["gap"], s["old"]
    old_fl, old_v3 = s["old_fl"], s["old_v3"]

    def line(docs: str | Iterable[str], *tokens: str) -> None:
        c.row(docs, "statement", *tokens, table=False)

    # Plain solvers and brackets
    p2, a2 = fl["pinn2d"], base["stage1"]
    op2 = old_fl["pinn2d"]
    drop = [100 * (1 - fl["pinn" + d]["pinn_history"]["mean_pde_rmse"] / base[ADAM[d]]["pinn_history"]["mean_pde_rmse"])
            for d in ("2d", "4d", "5d")]
    median = seeds_std(p2["multi_seed_summary"]["surface_err_median_bps"], 2)
    widths = slashed((fl["dual_fl"][d]["ci95_gap_bps"] for d in DIMS), ".1f")
    old_widths = slashed((old_fl["dual_fl"][d]["ci95_gap_bps"] for d in DIMS), ".1f")
    pilot_widths = slashed((s["pilot_fl"]["dual_fl"][d]["ci95_gap_bps"] for d in DIMS), ".1f")
    line(README, "| Sampling-only 95% bracket width", slashed((up["dual"][d]["gap_bps"] for d in DIMS), ".1f"),
         old_widths, widths, slashed((gap["plain"][d]["final"]["ci95_gap_bps"] for d in DIMS), ".2f"))
    line(README, "| 2D surface error vs FD", f"{a2['surface_err_median_bps']:.2f} / {a2['surface_err_max_bps']:.2f}",
         f"{op2['surface_err_median_bps']:.3f} / {op2['surface_err_max_bps']:.3f}",
         f"{p2['surface_err_median_bps']:.3f} / {p2['surface_err_max_bps']:.3f}", median)
    line(README, "PDE residuals fall in all three", f"-{drop[0]:.1f}%", f"-{drop[1]:.1f}%", f"-{drop[2]:.1f}%")
    line(METHOD, "Residuals. Compared with Adam", f"{drop[0]:.1f}%", f"{drop[1]:.1f}%", f"{drop[2]:.1f}%")
    line(README, "2D accuracy & speed", f"{p2['multi_seed_summary']['pinn_vs_fd_bps']['mean']:.2f}",
         f"{op2['surface_err_median_bps']:.3f}", f"{p2['surface_err_median_bps']:.3f}", median)
    line(METHOD, "2D accuracy.", f"{p2['pinn_vs_fd_bps']:.3f}", f"{p2['multi_seed_summary']['pinn_vs_fd_bps']['mean']:.2f}",
         f"{p2['surface_err_median_bps']:.3f}", f"{p2['surface_err_max_bps']:.3f}",
         f"{op2['surface_err_median_bps']:.3f}", f"{a2['surface_err_median_bps']:.2f}")
    spread = {d: fl["pinn" + d]["multi_seed_summary"] for d in DIMS}
    line(METHOD, "Policy values vary by only", *(f"{1e4 * spread[d]['oos_price']['std']:.1f}" for d in DIMS))
    line(README, "small standard errors come from", *(f"{fl['pinn' + d]['oos']['pinn']['variance_reduction_factor']:.2f}×" for d in DIMS))
    for d in DIMS:
        q = [fl["pinn" + d]["per_seed"][x]["oos"]["pinn"] for x in SEEDS]
        line(METHOD, f"| {DIMS[d]} LM | 60,000", *(slashed((z[k] for z in q), f) for k, f in (
            ("raw_std_err", ".5f"), ("std_err", ".5f"), ("variance_reduction_factor", ".2f"))))
    for label, key in (("4D ratchet, 2D-FD policy", "fl_4d_fd_policy_oos"), ("4D plain with mortality", "fl_4d_plain_oos")):
        q = [fl["ratchet4d"]["per_seed"][x][key] for x in SEEDS]
        line(METHOD, f"| {label} | 300,000", *(slashed((z[k] for z in q), f) for k, f in (
            ("raw_std_err", ".5f"), ("std_err", ".5f"), ("variance_reduction_factor", ".2f"))))
    for d, strategy, label in (("2d", "pinn_delta", "2D delta hedge"), ("4d", "pinn_dvr", "4D pinn_dvr")):
        line(METHOD, "Volatility reduction", f"{fl['pinn' + d]['hedging']['strategies'][strategy]['summary']['std_reduction_vs_fund_pct']:.1f}% for", label)
    grid = [abs(gap["plain"][d]["sensitivity"]["grid_65x31_vs_51x21_bps"]["mean_diff_bps"]) for d in DIMS]
    ratchet_grid = gap["ratchet_4d_sensitivity"]["grid_65x33_vs_51x25_bps"]
    grid.append(abs(ratchet_grid["mean_diff_bps"]))
    line(README, "The brackets are not rigorous", f"{min(grid):.1f} to {max(grid):.1f} bps")
    line(METHOD, "Discretization. Refining", pm(abs(ratchet_grid["mean_diff_bps"]), ratchet_grid["se_diff_bps"], 1))
    pilots = [gap["plain"][d]["pilot"] for d in ("4d", "5d")]
    line(METHOD, "cuts the pilot UB standard error", *(f"{q['baseline_se_bps']:.2f} to {q['improved_se_bps']:.2f}" for q in pilots))

    # Pilot (compared against superseded rwf_mlp)
    new2 = s["pilot_fl"]["pinn2d"]
    line(README, "Pricing got worse", f"{op2['surface_err_median_bps']:.2f} to {new2['surface_err_median_bps']:.2f}", old_widths, pilot_widths)
    line(METHOD, "Cost. The 2D surface median", f"{op2['surface_err_median_bps']:.2f} to {new2['surface_err_median_bps']:.2f}",
         f"{op2['surface_err_max_bps']:.1f} to {new2['surface_err_max_bps']:.1f}")
    line(QUEUE, "Pilot med sterkere", "11-17×", f"{op2['surface_err_median_bps']:.2f} til {new2['surface_err_median_bps']:.2f}")
    late = [1e4 * (q["pinn_price"] - q["oos_price"]) for q in (old_fl["pinn5d"]["per_seed"]["2028"], s["pilot_fl"]["pinn5d"]["per_seed"]["2028"])]
    line(METHOD, "Exception. 5D seed 2028", f"{late[0]:+.1f} to {late[1]:+.1f}")

    # Ratchet
    r = fl["ratchet4d"]
    a, b = old["multi_seed_summary"], r["multi_seed_summary"]
    own = [1e4 * (q["fl_4d_ratchet_oos_price"]["mean"] - q["fl_4d_fd_policy_oos_price"]["mean"]) for q in (a, b)]
    bias = [q["pinn_vs_own_oos_gap_bps"] for q in (a, b)]
    policy_gain = 1e4 * (b["fl_4d_ratchet_oos_price"]["mean"] - a["fl_4d_ratchet_oos_price"]["mean"])
    price_drop = 1e4 * (a["fl_4d_ratchet_price"]["mean"] - b["fl_4d_ratchet_price"]["mean"])
    dom = [r["per_seed"][x]["ratchet_dominance"] for x in SEEDS]
    worst = slashed((q["worst_violation_bps"] for q in dom), ".1f")
    counts = " / ".join(str(q["n_violations"]) for q in dom)
    fd_value, own_value = f"{r['fd_2d_ratchet_option_value_bps']:+.1f}", b["ratchet_option_value_4d_oos_bps"]
    line(README, "| 4D ratchet PINN price - own-policy value", seeds_std(bias[0], 1, True), seeds_std(bias[1], 1, True))
    line(README, "| 4D ratchet own policy - 2D-FD policy", f"{own[0]:+.1f}", f"{own[1]:+.1f}")
    line(README, "The ratchet surface is still below", counts, f"{max(-q['worst_violation_bps'] for q in dom):.1f} bps")
    line(README, "The policy gains about 40 bps", f"{-own[0]:.1f} bps")
    line(README, "Before, it lost by", f"{-own[0]:.1f} bps")
    line(README, "sits high in it", seeds_std(bias[1], 1, True), f"{bias[0]['mean']:+.1f}", f"{policy_gain:+.1f}", f"{price_drop:.1f}")
    line(METHOD, "Price. All three PINN prices", seeds_std(bias[1], 1), f"{bias[0]['mean'] - bias[1]['mean']:.1f}",
         f"{policy_gain:.1f}", f"{price_drop:.1f}")
    line(METHOD, "Nothing was retrained", f"{-own[0]:.1f} bps")
    line(METHOD, "Policy. The learned 4D policy", f"{own[1]:.1f} bps")
    line(README, "Option value. Across", fd_value, f"{own_value['mean']:+.1f}")
    line(METHOD, "Option value. By", *(ci(r["per_seed"][x]["ratchet_option_value_joint"]["ci95_bps"], 1, True) for x in SEEDS),
         seeds_std(own_value, 1, True), fd_value)
    line(README, "Dominance is still violated", counts, worst)
    line(METHOD, "Dominance violations remain", counts, worst)
    line(README, "| Ratchet price biased high", f"{bias[0]['mean']:+.1f} to {bias[1]['mean']:+.1f}")
    line(METHOD, "| C1 4D ratchet", f"{bias[1]['mean']:+.1f}")
    line(BOTH, "| 2D BS Plain (FD)", f"{r['fd_2d_plain_price']:.5f}")
    line(BOTH, "| 2D BS Ratchet (FD)", f"{r['fd_2d_ratchet_price']:.5f}", fd_value)
    line(BOTH, "| 2D BS Ratchet (fltorch LM)", seeds_std(b["fl_2d_ratchet_price"]), f"{b['fl_2d_ratchet_vs_fd_bps']['mean']:.1f}")
    plain = r["per_seed"]["2028"]["fl_4d_plain_dual"]
    line(METHOD, "The plain comparison model", f"{1e4 * (plain['lb_95'] - plain['point_estimate']):.1f} bps")

    # PINO
    p = fl["pino_v4"]
    x, y, w = p["paired_vs_v2"], p["paired_vs_v3"], p["v4_vs_own_oos"]
    rmse = [q["rmse_bps"] for q in (p["v2_ref"], p["v3_ref"], p["unseen_summary"])]
    change = [pm(q["paired_abs_diff_mean_bps"], q["paired_abs_diff_se_bps"], 1) for q in (x, y)]
    line(README, "| PINO RMSE on 60", *(f"{z:.1f}" for z in rmse))
    line(README, "| 10M portfolio valuations", f"{base['stage3']['solvency2']['pino_price_only']['elapsed_sec']:.3f}",
         f"{p['solvency2']['pino_price_only']['elapsed_sec']:.3f}", f"{v['fp32_parity']['max_abs_price_err_bps']:.4f}")
    line(README, "v4 against v2 is suggestive", change[0].lstrip("-"), "0.023", "0.0167")
    line(METHOD, "v4 against v2. The improvement", change[0].lstrip("-"), "0.023", "0.0167")
    line(BOTH, "| v4 vs v2", "0.023", "0.0167")
    line(README, "v4 and v3 are statistically", change[1])
    line(METHOD, "v4 against v3 is", change[1])
    line(QUEUE, "PINO v4 på 60", f"{rmse[2]:.1f}", change[0], "0.023", "0.0167", change[1], f"{w['n_below_own_2se']}/60")
    line(README, "v4 is close on average", f"{w['mean_bps']:+.1f}", f"{w['n_below_own_2se']} of 60", f"{w['n_below_own_bonferroni']} of them",
         f"#{w['worst_policy_idx']}", f"{w['worst_diff_bps']:.1f}")
    line(METHOD, "| Mean (bps)", f"{w['mean_bps']:+.1f}")
    line(METHOD, "| Worst contract", f"#{w['worst_policy_idx']}, {w['worst_diff_bps']:.1f}")
    line(METHOD, "| Below after Bonferroni", f"{w['bonferroni_z']:.2f}")
    line(METHOD, "Decomposition against", f"{p['unseen_summary']['mean_signed_err_bps']:+.1f}")
    line(BOTH, "| Train time (s)", f"{fl['pino_v3']['v2_train_elapsed_sec']:.1f}",
         f"{fl['pino_v3']['pino_history']['total_elapsed_sec']:.1f}", f"{p['pino_history']['total_elapsed_sec']:.1f}")
    rows = p["dual_certificates"]["rows"]
    low = min(rows, key=lambda q: q["mean_gap_bps"])
    line(METHOD, "| Widest 95% gap", f"{max(q['ci95_gap_bps'] for q in rows):.1f}")
    line(METHOD, "A well-calibrated price", f"#{low['policy_idx']}", f"{-low['mean_gap_bps']:.1f}", f"{-low['mean_gap_bps'] / low['gap_se_bps']:.1f}")
    speed = [base["stage3"]["solvency2"]["pino_price_only"], p["solvency2"]["pino_price_only"]]
    line(README, "v4 is", f"{speed[0]['elapsed_sec'] / speed[1]['elapsed_sec']:.1f}× faster than v2")
    line(METHOD, "Throughput.", f"{speed[1]['elapsed_sec']:.3f}", f"{speed[1]['throughput_val_per_sec'] / 1e6:.2f} million",
         f"{fl['pino_v3']['solvency2']['pino_price_only']['throughput_val_per_sec'] / 1e6:.2f} million")

    # Extended modules
    h = v["second_order_hedge"]
    models = (h, h["mortality_on"]["5d_mean_hazard"], h["mortality_on"]["4d_gompertz"])
    pairs = {t: [tuple(q["runs"][t]["strategies"][k]["rmse_bps"] for k in ("pinn_dvr", "pinn_dvr_gamma")) for q in models]
             for t in ("tc_0bps", "tc_10bps")}
    line(README, "The gamma leg does not survive", "{:.1f} to {:.1f} bps".format(*pairs["tc_10bps"][0]))
    line(METHOD, "Without costs the straddle", *("{:.1f} to {:.1f}".format(*q) for q in pairs["tc_0bps"]))
    line(METHOD, "At 10 bps the ranking reverses", *("{:.1f} to {:.1f}".format(*q) for q in pairs["tc_10bps"]))
    cut = [100 * (1 - q[1] / q[0]) for q in pairs["tc_0bps"]]
    line(README, "Without costs the straddle", f"{min(cut):.0f}-{max(cut):.0f}%")
    option = [q["runs"]["tc_10bps"]["strategies"]["pinn_dvr_gamma"]["tc_option_bps"] for q in models]
    line(README, "Option trading alone costs", f"{min(option):.0f}-{max(option):.0f} bps")
    free = h["runs"]["tc_0bps"]["strategies"]
    line(METHOD, "Residual curvature.", *(f"{free[a_][k]:.2f}" for k in ("residual_gamma", "residual_volga") for a_ in ("pinn_dvr", "pinn_dvr_gamma")))
    f1, i1 = v["solvency2_forward_1yr"], v["solvency2_is"]["scr_metrics"]
    line(README, "One-year forward run (corrected)", f"{f1['elapsed_sec']:.1f} s")
    line(METHOD, "The bootstrap now resamples", f"{f1['elapsed_sec']:.1f} s")
    ageing = f"{100 * (math.exp(0.085) - 1):.2f}"
    line(README, "What was fixed", ageing)
    line(METHOD, "Double ageing.", ageing)
    line(METHOD, "| Forward 1-year run", ageing)
    line(README, "FP32 vs FP64", f"{v['fp32_parity']['max_abs_price_err_bps']:.4f}")
    line(METHOD, "Precision.", f"{v['fp32_parity']['max_abs_price_err_bps']:.4f}", f"{v['fp32_parity']['rmse_price_err_bps']:.4f}")
    large = p["solvency2_is"]["scr_metrics"]
    line(BOTH, "| Effective sample size", *(f"{q['ess']:.0f} ({100 * q['ess_ratio']:.1f}%)" for q in (large, i1)))
    line(METHOD, "earlier 10,000-policy run", f"{large['se_reduction_var']:.2f}×", f"{large['se_reduction_es']:.2f}×")
    fd = v["fd_convergence"]
    orders = [f"{z:.2f}" for z in fd["observed_orders"][-2:]]
    line(README, "The observed order is erratic", *orders)
    line(METHOD, "Kink alignment.", *orders)
    line(METHOD, "Over the 51 × 31", f"{fd['standard_grid']['surface_max_err_vs_finest_bps']:.3f}", f"{fd['standard_grid']['surface_median_err_vs_finest_bps']:.3f}")
    study = fd["sensitivity"]["studies"]
    line(METHOD, "In one-parameter refinements", *(f"{abs(study[k]['diff_vs_finest_bps'][j]):.2f} bps" for k, j in (("n_w", 1), ("n_tau", 2))))
    for q in fd["grids"]:
        line(BOTH, "| " + "×".join(map(str, q["grid"])), f"{q['elapsed_sec']:.2f} |")
    line(README, "Total runtime was", f"{v['meta']['total_elapsed_sec']:.1f} s")
    x1, x2, x3, x4 = v["ifrs17"], v["ifrs17_new_business"], v["ifrs17_market_proxy"], v["ifrs17_new_business_market_proxy"]
    margin, zero = f"{x2['fee_margin_before_load_and_ra']:,.2f}", x2["without_front_load"]["csm"]
    line(BOTH, "| Cost-of-capital RA", *(f"{q['ra_coc_based']:,.2f}" for q in (x1, x2, x3, x4)))
    line(README, "New business is profitable even", margin, f"{x2['ra']:.2f}", f"{zero:,.2f}")
    line(METHOD, "New business has", margin, f"{x2['ra']:.2f}", f"{zero:,.2f}")
    line(METHOD, "In-force CSM release", *(f"{q['csm_schedule'][j]['csm_released']:.2f}" for q in (x1, x2) for j in (0, 9)))
    line(METHOD, "| IFRS 17 RA used market risk", f"{x3['ra']:,.2f} to {x1['ra']:.2f}")
    fee, ref = v["fair_fee_frontier"], v["free_boundary"]["reference"]["shift"]
    for q in fee["rows"]:
        if q["x0"] == 65.0:
            line(BOTH, f"| $g = {100 * q['g']:.0f}\\%$", *(f"{q['ift_sensitivities'][k]:.4f}" for k in ("g", "kappa")))
    top = [f"{fee['verification'][k]:.{n}f}" for k, n in (("max_abs_eps_bps", 1), ("max_abs_fee_error_bps", 2))]
    line(README, "Each root was repriced", *top)
    line(METHOD, "Largest price error", top[0])
    line(METHOD, "Largest implied fee error", top[1])
    line(QUEUE, "| Rettferdig gebyr", *top)
    every = [z for row in ref["w_surr"] for z in row]
    other = v["free_boundary"]["reference"]["boundary"]["w_surr"][:3]
    line(README, "At k = 1 a boundary", f"{ref['w_surr'][1][1]:.4f}")
    line(METHOD, "In the base state ($k = 1$", f"{ref['w_surr'][1][1]:.4f}", f"{ref['dw_dv'][1][1]:+.3f}", f"{ref['dw_dr'][1][1]:.3f}",
         f"{min(every):.4f}", f"{max(every):.4f}", *(f"{z:.4f}" for z in other))
    sweep = old_v3["sr26_2_multi_period"]["models"]["2d"]["fl_pinn_2d"]
    coarse = s["pilot"]["2d_s2026"]["old_results"]
    line(METHOD, "Historical comparison.", f"{sweep['summary']['gamma']['worst_value']:.1f}", f"{coarse['summary']['gamma']['worst_value']:.1f}")
    uplift = [q["uplift_rmse_bps"] for q in v["calibration"]["hybrid_mc_parity"]["regime_summary"]]
    line(METHOD, "Against sampling error", f"{min(uplift):.1f} to {max(uplift):.1f}")
    cal, curve = v["calibration"], v["yield_curve_hw"]
    line(METHOD, "The showcase fits", f"{cal['runtime_s']:.2f} s", f"{cal['noisy_iv_rmse_bps']:.3f}", f"{cal['noisy_iv_max_abs_bps']:.3f}",
         f"{cal['feller_ratio']:.3f}", f"{cal['min_corr_eig']:.3f}")
    line(METHOD, "Caplets. For 18", f"{curve['caplet_rmse_bps']:.4f}", f"{curve['caplet_rmse_vs_clean_bps']:.4f}", f"{curve['kappa_r']:.5f}", f"{curve['sigma_r']:.5f}")
    line(METHOD, "Projection to the 4D", f"{100 * curve['effective_theta_r']['10.0']:.4f}", f"{curve['hhw_bridge']['max_abs_zero_rate_error_bps']:.1f}",
         f"{100 * curve['effective_theta_r']['5.0']:.4f}")
    best = min(v["ablation"]["results"], key=lambda q: q["fd_median_bps"])
    line(QUEUE, "| Arkitektur", best["name"], f"{best['fd_median_bps']:.2f}")
    for q in v["ablation"]["results"]:
        if q["name"] not in ("lm_auto", "lm_woodbury", "modified_mlp"):
            line(METHOD, f"| {q['name']} |", f"{q['ms_per_step']:.1f}", f"{q['final_loss']:.2e}")
    line(QUEUE, "--stages 2a", f"{base['stage2a']['oos']['pinn']['price']:.5f}")
    line(QUEUE, "--stages 2b", f"{base['stage2b']['oos']['pinn']['price']:.5f}")


# ------------------------------------------------------------------ stale content and structure


def check_stale(c: Checker) -> None:
    history = r"before|superseded|erstattet|→|older|earlier|old |v2 figure|was compared"
    for pattern, why in (
        (r"15\.1 / 20\.8 / 20\.1", "superseded dual widths"),
        (r"\b(308|321)(/308|/321)?[ -](unit )?test", "old test count"), (r"308/308", "old test count"),
        (r"2\.1347", "surrender boundary of an old checkpoint"),
        (r"0\.9\s?[x×] lower", "wrong direction of the 2D residual change"),
        (r"\b1\.02(577|129)\b", "LM prices of the previous plain run"),
        (r"4,608|\b8,962\b|\b9,026\b", "row and parameter counts of the previous plain run"),
        (r"\b(0\.69|19\.7|25\.7) bps", "errors of the previous plain run"),
        (r"31\.4×|12\.8×|12\.9×", "variance reduction of the previous plain run"),
        (r"9\.5 ± 3\.8|10\.0 ± 5\.1|0\.4 ± 7\.1", "20-contract PINO comparison"),
        (r"32\.9 bps", "width of the three old certificates"),
        (r"88\.82|28\.17|100\.12|58\.55", "400-path hedge without four-leg costs"),
        (r"100\.29|86\.39", "no-trade band of the previous checkpoint"),
        (r"every group is onerous|profitable only because", "IFRS 17 conclusion from the market proxy"),
        (r"-?1108\.0|\+1075\.8|\+1029\.6", "old ratchet option values"),
        (r"single[- ]seed \(2026\)", "single-seed claim"),
        (r"exact FD|exact finite-difference", "FD is a fine-grid reference"),
        (r"exact cross-solver", "overstated consistency"),
        (r"unconditional(ly)?[ -]certif", "overstated certification"),
        (r"production[- ]ready|bulletproof|state-of-the-art", "marketing language"),
        (r"provably valid|certified (primal|ci|bound|gap|interval|dual)", "brackets are sampling-only"),
        (r"matches the codebase verbatim|verified empirical", "overstated verification"),
        (r">=0\.4\.1(?!,<0\.5)", "unbounded fltorch requirement"),
        (r"(?<![\d.,])429(?![\d.,]\d)", "old test count"), (r"\b8-(page|sider)", "page count of the first paper version"),
        (r"retains the zero-mortality baseline slope|linear extension above .{0,20} does not", "5D tail before the fix"),
        (r"8\.97 / 12\.45|\b9\.0 / 12\.4", "dual widths before the revision"),
    ):
        c.absent(DOCS, pattern, why)
    for pattern, why in (
        (r"\b123\.7\b", "old ratchet width without context"), (r"\b84\.7\b", "old ratchet bias without context"),
        (r"1\.13208|1\.12362", "old ratchet prices without context"),
        (r"17\.5 / 21\.1 / 22\.1", "widths from the older penalty without context"),
        (r"274,995", "forward run with double ageing"),
        (r"\b27\.11|\b38\.73|\b15\.35|\b0\.728\b|31\.97×", "2D errors before the unified formula"),
    ):
        c.absent(DOCS, pattern, why, unless=history + r"|1-Yr Forward BOF 99\.5% VaR SCR|Bias reduced|narrowing from")
    c.text_in(README, "superseded forward run is labelled", "Superseded", "8.87%")
    c.text_in(BOTH, "variance-swap correction", "E[Y^+]")
    c.text_in(DOCS, "test count", "436")
    c.text_in(README, "requirement", "forward-laplacian-torch>=0.4.1,<0.5")
    c.text_in(README, "provenance", "run_manifest", "stage_runs")
    c.text_in(README, "preset aligned", "matches all 12 published plain and ratchet seeds with zero configuration differences")
    c.text_in(METHOD, "preset aligned", "matches all 12 published plain and ratchet seeds with zero configuration differences")
    c.text_in(QUEUE, "open work", "Fase 6b", "Astra runde 2", "10 treningsfrø")
    runner = (c.root / "scripts/run_fltorch_benchmarks.py").read_text(encoding="utf-8")
    preset = runner[runner.index('"standard": {'):]
    for d, hdim, steps in (("2d", 32, 70), ("4d", 32, 70), ("5d", 40, 80)):
        block = preset[preset.index(f'"pinn{d}": {{'):][:900]
        c.source('"arch": "shape_convex",' in block and '"w_no_arb": 0.0,' in block
                 and f'"hidden_dim": {hdim},' in block and f'"first_period_steps": {steps},' in block,
                 f"the standard preset of pinn{d} uses the promoted shape_convex v2 configuration")
    pin = (c.root / "pyproject.toml").read_text(encoding="utf-8")
    c.source("forward-laplacian-torch>=0.4.1,<0.5" in pin, "pyproject.toml pins fltorch as documented")


def slug(heading: str) -> str:
    """GitHub anchor of a heading."""
    heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", heading).replace(" ", "-")


def anchors(text: str) -> set[str]:
    out: set[str] = set()
    text = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
    for heading in re.findall(r"^#{1,6} +(.+?)\s*$", text, flags=re.M):
        base, i = slug(heading), 0
        name = base
        while name in out:
            i += 1
            name = f"{base}-{i}"
        out.add(name)
    return out


def check_structure(c: Checker, strict_links: bool) -> None:
    for doc in DOCS:
        text = re.sub(r"^```.*?^```", "", c.raw[doc], flags=re.S | re.M)
        for target in sorted(set(re.findall(r"\]\(([^)\s]+)\)", text))):
            if re.match(r"[a-z]+:", target):
                continue
            path, _, anchor = target.partition("#")
            file = (c.root / doc).parent / path if path else c.root / doc
            rel = file.resolve().relative_to(c.root.resolve()).as_posix()
            if not file.exists() and rel in PENDING_TARGETS and not strict_links:
                c.warnings.append(f"{doc}: {rel} is linked but not built yet")
                continue
            ok = file.exists() and (not anchor or anchor in anchors(file.read_text(encoding="utf-8")))
            c.check(ok, "structure", f"{doc}: broken link '{target}'")
        header = None
        for i, line in enumerate(text.splitlines(), 1):
            if not line.startswith("|"):
                header = None
                continue
            width = len(re.findall(r"(?<!\\)\|", line))
            if header is None:
                header = width
                c.check(True, "structure", "")
            elif width != header:
                c.check(False, "structure", f"{doc}: table row with {width} instead of {header} separators: {line[:80]}")
        c.check("<<" not in text and "nan" not in re.findall(r"[a-z]+", text), "structure", f"{doc}: unfilled value")
    c.check(len({len(re.findall(r'^```', c.raw[d], flags=re.M)) % 2 for d in DOCS} - {0}) == 0, "structure", "unbalanced code fence")
    for doc in (README, QUEUE):
        for script, args in re.findall(r"^python (scripts/\w+\.py)([^\n#]*)", c.raw[doc], flags=re.M):
            file = c.root / script
            c.check(file.exists(), "structure", f"{doc}: {script} does not exist")
            source = file.read_text(encoding="utf-8") if file.exists() else ""
            for flag in re.findall(r"--[a-z][\w-]*", args):
                c.check(f'"{flag}"' in source, "structure", f"{doc}: {script} has no option {flag}")
    c.text_in(README, "commands", "--pinn-seeds 2026 2027 2028", "--ratchet-seeds 2026 2027 2028",
              "--pino-eval-only --pino-refresh-certs", "run_v3_modules.py --sr-points 4096", "scripts/run_gap_tightening.py",
              "scripts/run_paper_revision_experiments.py --stages all",
              "unittest discover -s tests -v", '"src;tests"', 'method="nested_mc"')
    c.text_in(README, "documents", "docs/theory_derivations.md", "docs/pinnsurance_report.pdf", "docs/pinnsurance_report.tex",
              "docs/shape_preserving_fl_qvi_paper.pdf", "docs/shape_preserving_fl_qvi_paper.tex",
              *(SOURCES[k] for k in ("ablation", "refine", "seeds5", "regimes")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the documentation against the metrics files.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="repository root")
    parser.add_argument("--verbose", action="store_true", help="also print the number of checks per kind")
    parser.add_argument("--strict-links", action="store_true", help="treat links to an unbuilt report as mismatches")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    data = {k: json.loads((args.root / p).read_text(encoding="utf-8")) for k, p in SOURCES.items()}
    c = Checker(args.root)
    for check in (check_plain, check_dual, check_pilot, check_submod, check_revision, check_ratchet, check_pino, check_modules, check_baselines, check_prose):
        check(c, data)
    check_stale(c)
    check_structure(c, args.strict_links)

    for warning in c.warnings:
        print("WARNING  " + warning)
    for failure in c.failures:
        print("MISMATCH " + failure)
    if args.verbose:
        print(", ".join(f"{k}: {v}" for k, v in sorted(c.by_kind.items())))
    print(f"{c.n} checks, {len(c.failures)} mismatches")
    return 1 if c.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

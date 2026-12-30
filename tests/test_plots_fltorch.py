"""CPU unit tests for Figure 8 (fltorch Levenberg-Marquardt benchmark summary)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np

import matplotlib.pyplot as plt

from pinnsurance.viz import plots_fltorch
from pinnsurance.viz.plots_fltorch import format_pino_v3_verdict, plot_fig8_fltorch_breakthrough

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import run_fltorch_benchmarks as runner


def _make_synthetic_fltorch_metrics() -> dict:
    w = np.linspace(0.0, 3.0, 61)
    plain_4d = 0.92 + 0.10 * w + 0.08 * np.maximum(w - 1.0, 0.0)
    ratchet_4d = plain_4d + 0.025 * np.exp(-0.5 * ((w - 1.0) / 0.8) ** 2) + 0.005
    fd_2d_ratchet = ratchet_4d - 0.002

    return {
        "pinn2d": {
            "pinn_vs_fd_bps": 0.42,
            "surface_err_median_bps": 0.35,
            "surface_err_max_bps": 3.10,
            "mean_pde_rmse": 1.2e-6,
            "max_pde_rmse": 3.4e-6,
        },
        "pinn4d": {
            "mean_pde_rmse": 2.8e-6,
            "max_pde_rmse": 6.1e-6,
        },
        "pinn5d": {
            "mean_pde_rmse": 4.5e-6,
            "max_pde_rmse": 9.2e-6,
        },
        "adam_ref": {
            "2d": {
                "pinn_vs_fd_bps": 9.70,
                "surface_err_median_bps": 3.29,
                "surface_err_max_bps": 44.08,
                "mean_pde_rmse": 9.71e-4,
            },
            "4d": {"mean_pde_rmse": 2.35e-3},
            "5d": {"mean_pde_rmse": 3.27e-3},
        },
        "pino_v3": {
            "unseen_summary": {
                "n_unseen": 20,
                "median_err_bps": 11.4,
                "mean_err_bps": 14.2,
                "mean_signed_err_bps": -1.8,
                "max_err_bps": 38.5,
            },
            "v1_ref": {
                "unseen_summary": {
                    "n_unseen": 20,
                    "median_err_bps": 58.2,
                    "mean_err_bps": 64.5,
                    "mean_signed_err_bps": 42.1,
                    "max_err_bps": 168.0,
                }
            },
        },
        "dual_fl": {
            "2d": {"gap_bps": 11.2, "duality_gap_bps": 1.4},
            "4d": {"gap_bps": 36.8, "duality_gap_bps": 8.9},
            "5d": {"gap_bps": 48.5, "duality_gap_bps": 14.2},
        },
        "ratchet4d": {
            "plain_price": float(np.interp(1.0, w, plain_4d)),
            "ratchet_price": float(np.interp(1.0, w, ratchet_4d)),
            "ratchet_option_value_bps": 300.0,
            "value_slices": {
                "w": w,
                "plain_4d": plain_4d,
                "ratchet_4d": ratchet_4d,
                "fd_2d_ratchet": fd_2d_ratchet,
            },
        },
    }


def _make_synthetic_base_metrics() -> dict:
    return {
        "stage1": {
            "pinn_vs_fd_bps": 9.70195,
            "surface_err_median_bps": 3.28663,
            "surface_err_max_bps": 44.07575,
            "pinn_history": {"mean_pde_rmse": 0.00097115},
        },
        "stage2a": {
            "pinn_history": {"mean_pde_rmse": 0.00234688},
        },
        "stage2b": {
            "pinn_history": {"mean_pde_rmse": 0.00327261},
        },
        "stage3": {
            "unseen_summary": {
                "n_unseen": 20,
                "median_err_bps": 30.5556,
                "mean_err_bps": 36.4204,
                "mean_signed_err_bps": 28.8556,
                "max_err_bps": 99.5106,
            }
        },
    }


def _make_synthetic_upgrades_metrics() -> dict:
    return {
        "dual": {
            "2d": {"gap_bps": 28.09, "duality_gap_bps": -7.59},
            "4d": {"gap_bps": 86.23, "duality_gap_bps": 25.52},
            "5d": {"gap_bps": 109.05, "duality_gap_bps": 54.77},
        }
    }


_LSM_SE = 0.001  # 2 SE = 20 bps
_V2_SIGNED = (10.0, 20.0, 30.0, 40.0, 50.0)
_V3_SIGNED = (-25.0, 10.0, -30.0, 35.0, 60.0)


def _unseen_rows(signed_bps: tuple[float, ...]) -> list[dict]:
    return [
        {
            "policy_idx": i,
            "alpha": 0.01 + 0.001 * i,
            "g": 0.06 + 0.01 * i,
            "kappa": 0.10,
            "x0": 60.0 + i,
            "rho_sv": -0.7,
            "pino_norm": 1.0 + 1e-4 * err,
            "lsm_norm": 1.0,
            "lsm_se_norm": _LSM_SE,
        }
        for i, err in enumerate(signed_bps)
    ]


def _make_paired_pino_metrics() -> tuple[dict, dict]:
    fl = {
        "pino_v3": {
            "unseen_policies": _unseen_rows(_V3_SIGNED),
            "unseen_summary": {"n_unseen": 5},
            "pino_history": {"total_elapsed_sec": 300.0, "mean_pde_rmse": 2.6e-3},
        }
    }
    base = {
        "stage3": {
            "unseen_policies": _unseen_rows(_V2_SIGNED),
            "unseen_summary": {"n_unseen": 5},
            "pino_history": {"total_elapsed_sec": 200.0, "mean_pde_rmse": 2.2e-3},
        }
    }
    return fl, base


def _make_seed_entry(seed: int, ratchet: float, own: float, fd_pol: float, plain: float = 1.02) -> dict:
    w = np.linspace(0.0, 3.0, 61)
    return {
        "seed": seed,
        "config": {"n_oos": 300_000},
        "fl_2d_ratchet_price": 1.1232,
        "fl_2d_ratchet_vs_fd_bps": 1.0 + (seed - 2026),
        "fl_4d_plain_price": plain,
        "fl_4d_plain_oos_price": plain,
        "fl_4d_plain_oos": {"price": plain, "std_err": 0.0005, "n_paths": 300_000},
        "fl_4d_ratchet_price": ratchet,
        "fl_4d_ratchet_oos_price": own,
        "fl_4d_ratchet_oos": {"price": own, "std_err": 0.0003 + 1e-4 * (seed - 2026), "n_paths": 300_000},
        "fl_4d_fd_policy_oos_price": fd_pol,
        "fl_4d_fd_policy_oos": {"price": fd_pol, "std_err": 0.0005, "n_paths": 300_000},
        "pinn_vs_own_oos_gap_bps": 1e4 * (ratchet - own),
        "pinn_vs_fd_policy_gap_bps": 1e4 * (ratchet - fd_pol),
        "ratchet_option_value_4d_pinn_bps": 1e4 * (ratchet - plain),
        "ratchet_option_value_4d_oos_bps": 1e4 * (own - plain),
        "ratchet_option_value_4d_fd_oos_bps": 1e4 * (fd_pol - plain),
        "value_slices": {
            "w": w.tolist(),
            "plain_4d": (0.9 + 0.5 * w).tolist(),
            "ratchet_4d": (0.9 + 0.6 * w).tolist(),
            "ratchet_2d_fd": (0.9 + 0.59 * w).tolist(),
        },
        "checkpoints": {"ratchet_4d": f"ckpt_{seed}.pt"},
        "stage_elapsed_sec": 10.0,
    }


_STATIC_RATCHET = {
    "mortality_age_x0": 65.0,
    "ratchet_cap": 2.0,
    "fd_2d_plain_price": 1.01997,
    "fd_2d_ratchet_price": 1.12327,
    "fd_2d_ratchet_option_value_bps": 1033.0,
}


def _make_three_seed_ratchet() -> dict:
    per_seed = {
        "2028": _make_seed_entry(2028, 1.128, 1.1255, 1.1275),
        "2026": _make_seed_entry(2026, 1.126, 1.1245, 1.1265),
        "2027": _make_seed_entry(2027, 1.127, 1.1250, 1.1270),
    }
    return runner._aggregate_ratchet4d(per_seed, _STATIC_RATCHET)


class TestPinoV3Enrichment(unittest.TestCase):
    def test_exact_error_statistics_and_pairing(self) -> None:
        fl, base = _make_paired_pino_metrics()
        before = copy.deepcopy((fl, base))
        out = runner._enrich_pino_v3_metrics(fl, base)["pino_v3"]
        self.assertEqual((fl, base), before, "inputs must not be mutated")

        for summ, signed, n_below, pde in (
            (out["unseen_summary"], _V3_SIGNED, 2, 2.6e-3),
            (out["v2_ref"], _V2_SIGNED, 0, 2.2e-3),
        ):
            arr = np.asarray(signed)
            self.assertAlmostEqual(summ["rmse_bps"], float(np.sqrt(np.mean(arr**2))), places=6)
            self.assertAlmostEqual(summ["signed_std_bps"], float(np.std(arr, ddof=1)), places=6)
            self.assertAlmostEqual(summ["mean_signed_err_bps"], float(np.mean(arr)), places=6)
            self.assertEqual(summ["n_below_lsm_2se"], n_below)
            self.assertEqual(summ["mean_pde_rmse"], pde)

        # |v3| - |v2| = [15, -10, 0, -5, 10]
        paired = out["paired_comparison"]
        diffs = np.asarray([15.0, -10.0, 0.0, -5.0, 10.0])
        self.assertEqual(paired["n_pairs"], 5)
        self.assertAlmostEqual(paired["paired_abs_diff_mean_bps"], 2.0, places=6)
        self.assertAlmostEqual(
            paired["paired_abs_diff_se_bps"], float(np.std(diffs, ddof=1) / np.sqrt(5)), places=6
        )
        self.assertEqual(paired["n_v3_wins"], 2)
        self.assertAlmostEqual(paired["train_time_ratio"], 1.5)

    def test_different_contracts_are_not_paired(self) -> None:
        fl, base = _make_paired_pino_metrics()
        for row in base["stage3"]["unseen_policies"][:2]:
            row["alpha"] += 0.005
        paired = runner._enrich_pino_v3_metrics(fl, base)["pino_v3"]["paired_comparison"]
        self.assertEqual(paired["n_pairs"], 3)

    def test_enrichment_is_idempotent_and_survives_missing_base(self) -> None:
        fl, base = _make_paired_pino_metrics()
        once = runner._enrich_pino_v3_metrics(fl, base)
        self.assertEqual(runner._enrich_pino_v3_metrics(once, base), once)
        self.assertEqual(runner._enrich_pino_v3_metrics(once, {}), once)
        self.assertEqual(runner._enrich_pino_v3_metrics({}, None), {})

    def test_verdict_follows_the_data(self) -> None:
        def verdict(mean: float, se: float, n: int = 20) -> str:
            return format_pino_v3_verdict(
                {"n_pairs": n, "paired_abs_diff_mean_bps": mean, "paired_abs_diff_se_bps": se, "n_v3_wins": 7}
            )

        self.assertIn("statistically indistinguishable from v2", verdict(-0.3, 6.3))
        self.assertIn("-0.3 ± 6.3 bps", verdict(-0.3, 6.3))
        self.assertIn("7 of 20", verdict(-0.3, 6.3))
        self.assertIn("shows lower LSM-rel. err than v2", verdict(-20.0, 3.0))
        self.assertIn("shows higher LSM-rel. err than v2", verdict(20.0, 3.0))
        self.assertIn("fails 3-way Bonferroni", verdict(-6.6, 3.0))
        self.assertNotIn("indistinguishable", verdict(-0.3, 6.3, n=2))
        self.assertIn("no accuracy claim", format_pino_v3_verdict(None))


class TestPinoV4Reports(unittest.TestCase):
    def setUp(self) -> None:
        self.fl, self.base = _make_paired_pino_metrics()
        rows = _unseen_rows((5.0, -15.0, 25.0, -35.0, 45.0))
        paired = plots_fltorch._paired_pino_comparison(
            rows, self.base["stage3"]["unseen_policies"], None
        )
        paired["n_v4_wins"] = paired.pop("n_v3_wins")
        self.fl["pino_v4"] = {
            "unseen_policies": rows,
            "paired_vs_v2": paired,
            "paired_vs_v3": {"n_pairs": 60, "paired_abs_diff_mean_bps": -9.5,
                             "paired_abs_diff_se_bps": 3.8, "n_v4_wins": 42},
        }
        self.fl["dual_fl"] = {"2d": {"method_used": "ito", "lb_mean": 1.0, "lb_se": 0.001, "ub_mean": 1.002,
                                     "ub_se": 0.0005, "point_estimate": 1.004}}

    def test_panel_c_v4(self) -> None:
        fig, ax = plt.subplots()
        try:
            plots_fltorch._plot_panel_c_pino_unseen(ax, self.fl, self.base)
            self.assertEqual(len(ax.patches), 12)
            self.assertEqual(ax.get_title(), "(c) 10D PINO (4 states + τ + 4 contract/holder + ρ_sv): Unseen (n=5)")
            self.assertEqual(ax.get_ylabel(), "Observed LSM-relative error (bps)")
            self.assertEqual(
                [t.get_text() for t in ax.get_legend().get_texts()],
                ["PINO v2 (Adam)", "PINO v3 (fltorch LM)", "PINO v4 (direct LM)"],
            )
            self.assertAlmostEqual(ax.containers[2][1].get_height(), np.sqrt(825))
            notes = "\n".join(t.get_text() for t in ax.texts)
            self.assertIn("v3 is statistically indistinguishable from v2", notes)
            self.assertIn("v4 shows lower LSM-rel. err than v2: Δ|error| = -5.0 ± 0.0 bps (SE), wins 5/5 (100%)", notes)
            self.assertIn("v4 shows lower LSM-rel. err than v3: Δ|error| = -9.5 ± 3.8 bps (SE), wins 42/60 (70%)", notes)
        finally:
            plt.close(fig)

    def test_panel_c_title_follows_sample_size(self) -> None:
        for block, n in (
            ({"unseen_summary": {"n_unseen": 60, "median_err_bps": 20.0}}, 60),
            ({"unseen_policies": _unseen_rows((5.0,) * 7)}, 7),
        ):
            with self.subTest(n=n):
                fig, ax = plt.subplots()
                try:
                    plots_fltorch._plot_panel_c_pino_unseen(ax, {"pino_v4": block}, {})
                    self.assertTrue(ax.get_title().endswith(f"(n={n})"), ax.get_title())
                finally:
                    plt.close(fig)

    def test_panel_a_names_the_fine_grid_reference(self) -> None:
        for mode in ("standard", "quick"):
            fig, ax = plt.subplots()
            try:
                fl = {**_make_synthetic_fltorch_metrics(), "meta": {"mode": mode}}
                plots_fltorch._plot_panel_a_2d_fd(ax, fl, {})
                self.assertIn("2D Fine-Grid FD", ax.get_title())
                self.assertEqual(ax.get_ylabel(), "Error vs Fine-Grid 2D FD (bps)")
                # The quoted discretization error was measured on the standard grid only.
                self.assertEqual("161×51×40" in ax.get_xlabel(), mode == "standard")
            finally:
                plt.close(fig)

    def test_summary_v4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = runner.write_fltorch_summary_md(self.fl, self.base, Path(tmp) / "summary.md")
            md = path.read_text(encoding="utf-8")
        self.assertIn("| ito |", md)
        # 95% limits [0.99804, 1.00298], so the estimate lies 10.2 bps above the interval.
        self.assertIn("| 1.00000 +/- 0.00100 | 1.00200 +/- 0.00050 | 1.00400 | [0.99804, 1.00298] | "
                      "+20.0 | 49.4 | No (PINN +10.2 bps vs UB_95) |", md)
        for column in ("lb_se", "ub_se", "[lb_95, ub_95]", "mean_gap_bps", "ci95_gap_bps", "price_in_ci95"):
            self.assertIn(column, md)
        self.assertIn("| FLParametricPINO v4 | 28.7 | 25.0 |", md)
        self.assertIn("statistically indistinguishable from v2", md)
        self.assertIn("wins 5/5", md)

    def test_dashboard_v4(self) -> None:
        from pinnsurance.viz.dashboard import build_interactive_dashboard

        with tempfile.TemporaryDirectory() as tmp:
            path = build_interactive_dashboard(self.base, {}, tmp, Path(tmp) / "dash.html", self.fl)
            page = path.read_text(encoding="utf-8")
        self.assertIn("fltorch LM: FLParametricPINO v4", page)
        self.assertIn(">FLParametricPINO v4<", page)
        self.assertIn("statistically indistinguishable from v2", page)
        self.assertIn("Δ|error| vs v2 = -5.0 ± 0.0 bps", page)
        self.assertIn("wins 5/5 (100%)", page)


def _find_layout_collisions(fig) -> list[str]:
    """Overlaps among texts, legends, bars and curves, plus text outside its axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems: list[str] = []
    for ax in fig.axes:
        frame = ax.get_window_extent(renderer)
        label = ax.xaxis.get_label().get_window_extent(renderer)
        if ax.get_xlabel() and (label.x0 < frame.x0 or label.x1 > frame.x1):
            problems.append(f"{ax.get_title()}: x label is wider than the axes")
        boxes = [
            ("inset", child.get_tightbbox(renderer)) for child in ax.child_axes
        ]
        for text in ax.texts:
            patch = text.get_bbox_patch()
            boxes.append((text.get_text(), (patch or text).get_window_extent(renderer)))
        if ax.get_legend() is not None:
            boxes.append(("legend", ax.get_legend().get_window_extent(renderer)))
        bars = [bar.get_window_extent(renderer) for group in ax.containers for bar in group]
        curves = []
        for line in ax.lines:
            x, y = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
            if x.size > 2:  # skip the zero line
                dense = np.linspace(x.min(), x.max(), 2000)
                curves.append(ax.transData.transform(np.c_[dense, np.interp(dense, x, y)]))
        for i, (name, box) in enumerate(boxes):
            if box.x0 < frame.x0 or box.x1 > frame.x1 or box.y0 < frame.y0 or box.y1 > frame.y1:
                problems.append(f"{ax.get_title()}: {name!r} leaves the axes")
            for other, other_box in boxes[i + 1:]:
                if box.overlaps(other_box):
                    problems.append(f"{ax.get_title()}: {name!r} overlaps {other!r}")
            if any(box.overlaps(bar) for bar in bars):
                problems.append(f"{ax.get_title()}: {name!r} overlaps a bar")
            for pts in curves:
                inside = (pts[:, 0] > box.x0) & (pts[:, 0] < box.x1) & (pts[:, 1] > box.y0) & (pts[:, 1] < box.y1)
                if inside.any():
                    problems.append(f"{ax.get_title()}: {name!r} overlaps a curve")
    return problems


def _make_full_v4_metrics() -> tuple[dict, dict, dict]:
    """All optional blocks at once: v2/v3/v4, Ito duals, certificates and the ratchet dual."""
    paired_fl, paired_base = _make_paired_pino_metrics()
    fl = {**_make_synthetic_fltorch_metrics(), **paired_fl, "meta": {"mode": "standard"}}
    rows = _unseen_rows((5.0, -15.0, 25.0, -35.0, 45.0))
    paired = plots_fltorch._paired_pino_comparison(rows, paired_base["stage3"]["unseen_policies"], None)
    paired["n_v4_wins"] = paired.pop("n_v3_wins")
    fl["pino_v4"] = {
        "unseen_policies": rows,
        "paired_vs_v2": paired,
        # The longest verdict wording at the largest planned sample size
        "paired_vs_v3": {"n_pairs": 60, "paired_abs_diff_mean_bps": -10.0,
                         "paired_abs_diff_se_bps": 15.1, "n_v4_wins": 42},
        "dual_certificates": {
            "rows": [
                # gap_bps is the UB - LB mean gap here, as in certify_pino_contract
                {"lb_mean": 1.0, "lb_95": 0.999, "ub_mean": 1.001, "ub_95": 1.002, "gap_bps": 10.0,
                 "point_in_interval": True, "dual_method_used": "ito"},
                {"lb_mean": 1.0, "lb_95": 0.999, "ub_mean": 1.003, "ub_95": 1.004, "gap_bps": 30.0,
                 "point_in_interval": False, "dual_method_used": "ito"},
            ],
        },
    }
    for key, method in (("2d", "ito"), ("4d", "ito"), ("5d", "nested_mc")):
        fl["dual_fl"][key]["method_used"] = method
    fl["ratchet4d"] = _make_three_seed_ratchet()
    fl["ratchet4d"]["fl_4d_ratchet_oos"] = {"price": 1.125, "std_err": 0.0005}
    fl["ratchet4d"]["fl_4d_ratchet_dual"] = {
        # Keys returned by compute_ratchet_dual_upper_bound
        "upper_bound": 1.129, "std_err": 0.001, "ci95_high": 1.129 + 1.96 * 0.001, "method_used": "ito",
        "seed": 2026,
    }
    return fl, {**_make_synthetic_base_metrics(), **paired_base}, _make_synthetic_upgrades_metrics()


# 1e4 * [(1.129 + 1.96 * 0.001) - (1.125 - 1.96 * 0.0005)]
_RATCHET_DUAL_GAP = "69.4 bps"


class TestDualCertificateReports(unittest.TestCase):
    def _render_fig8(self, *metrics) -> tuple[list[str], dict[str, str]]:
        """Render Fig 8, returning layout collisions and each panel's annotations."""
        problems: list[str] = []
        texts: dict[str, str] = {}
        save = plots_fltorch._save_fig

        def audit_then_save(fig, out_path):
            problems.extend(_find_layout_collisions(fig))
            texts["suptitle"] = fig.get_suptitle()
            texts["titles"] = " ".join(child.get_title() for ax in fig.axes for child in [ax, *ax.child_axes])
            texts.update({f"{ax.get_title()[:3]} xlabel": ax.get_xlabel() for ax in fig.axes})
            texts.update({ax.get_title()[:3]: "\n".join(t.get_text() for t in ax.texts) for ax in fig.axes})
            return save(fig, out_path)

        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with mock.patch.object(plots_fltorch, "_save_fig", audit_then_save):
                path = plot_fig8_fltorch_breakthrough(*metrics, Path(tmp) / "fig8.png")
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
            self.assertGreater(path.stat().st_size, 1024)
        self.assertEqual([str(w.message) for w in caught], [])
        return problems, texts

    def test_fig8_full_v4_has_no_warnings_or_overlaps(self) -> None:
        problems, texts = self._render_fig8(*_make_full_v4_metrics())
        self.assertEqual(problems, [])
        self.assertEqual(
            texts["suptitle"], "fltorch Second-Order LM: 2D Fine-Grid FD, PDE Residuals, 10D PINO & 4D Ratchet"
        )
        self.assertIn("v4 is statistically indistinguishable from v3", texts["(c)"])
        self.assertIn("v4 shows lower LSM-rel. err than v2", texts["(c)"])
        # The plain QVI-PINN gaps belong to the panel that shows these models, not to the PINO panel.
        self.assertNotIn("Primal-Dual", texts["(c)"])
        self.assertIn("4D: 86.2 → 36.8", texts["(b) xlabel"])
        self.assertIn(f"4D Dual 95% Gap: {_RATCHET_DUAL_GAP} (seed 2026)", texts["(d)"])
        # Seed 2026 is priced at 1.126, inside [1.12402, 1.13096]; the seed mean must not be used.
        self.assertIn("INSIDE CI95", texts["(d)"])
        self.assertEqual(texts["(b)"].count("x lower"), 3)

    def test_structural_pass_figure_layout(self) -> None:
        fl, base, upgrades = _make_full_v4_metrics()
        record = {"passed_all_gates": True, "passed_all_gates_99pct": True,
                  "summary": {g: {"n_violations": 0} for g in ("delta", "gamma", "va")}}
        fl["sr26_2_multi_period"] = {"models": {"4d": {"shape_convex": record}}}
        r4d = fl["ratchet4d"]
        r4d["ratchet_dominance"] = {"n_grid": 6588, "n_violations": 0, "n_seeds": 3}
        for entry in r4d["per_seed"].values():
            entry["ratchet_dominance"] = {"n_grid": 2196, "n_violations": 0}
        problems, texts = self._render_fig8(fl, base, upgrades)
        self.assertEqual(problems, [])
        self.assertIn("0 Greek violations, strict PASS", texts["titles"])
        self.assertIn("0/2196 per seed (PASS)", texts["titles"])

    def test_fig8_layout_without_v4_and_with_v1(self) -> None:
        fl, base, upgrades = _make_full_v4_metrics()
        del fl["pino_v4"], fl["ratchet4d"]["fl_4d_ratchet_dual"]
        fl["pino_v3"]["v1_ref"] = {"median_err_bps": 58.2, "rmse_bps": 70.0,
                                   "mean_signed_err_bps": 42.1, "max_err_bps": 168.0}
        problems, texts = self._render_fig8(fl, base, upgrades)
        self.assertEqual(problems, [])
        self.assertNotIn("4D Dual", texts["(d)"])

    def test_panel_b_badges_stay_clear_at_any_scale(self) -> None:
        for lm in (1.5e-3, 1e-5, 1e-10):
            with self.subTest(lm=lm), plt.rc_context(plots_fltorch._PUBLICATION_RC):
                fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)
                try:
                    fl = {key: {"mean_pde_rmse": lm} for key in ("pinn2d", "pinn4d", "pinn5d")}
                    base = {key: {"mean_pde_rmse": 3e-3} for key in ("stage1", "stage2a", "stage2b")}
                    plots_fltorch._plot_panel_b_pde_residuals(axes[0, 1], fl, base)
                    self.assertEqual(_find_layout_collisions(fig), [])
                finally:
                    plt.close(fig)

    def test_panel_b_badge_direction_and_color(self) -> None:
        palette = plots_fltorch.OKABE_ITO
        badge = plots_fltorch._pde_change_badge
        self.assertEqual(badge(9.71e-4, 1.106e-3), ("+13.9% higher", palette["vermillion"]))
        self.assertEqual(badge(9.71e-4, 1.106e-3, -5.0), ("+13.9% higher\nmax PDE -5.0%", palette["vermillion"]))
        self.assertEqual(badge(2.4e-3, 2.0e-3, -10.9), ("1.2x lower\nmax PDE -10.9%", palette["green"]))
        self.assertEqual(badge(2.4e-3, 2.0e-3, 20.0), ("1.2x lower\nmax PDE +20.0%", palette["orange"]))
        self.assertEqual(badge(9.71e-4, 1.92e-16), ("5.1e+12x lower", palette["green"]))
        self.assertEqual(badge(9.71e-4, 1.92e-16, -99.9), ("5.1e+12x lower\nmax PDE -99.9%", palette["green"]))
        self.assertEqual(badge(1.0, 0.98), ("-2.0% lower", palette["green"]))
        self.assertEqual(badge(1.0, 1.0), ("no change", palette["grey"]))

        fig, ax = plt.subplots()
        try:
            fl = {"pinn2d": {"pinn_history": {"mean_pde_rmse": 1.106e-3, "max_pde_rmse": 2.42e-3}}}
            base = {"stage1": {"pinn_history": {"mean_pde_rmse": 9.71e-4, "max_pde_rmse": 1.476e-3}}}
            plots_fltorch._plot_panel_b_pde_residuals(ax, fl, base)
            self.assertEqual(ax.get_title(), "(b) Interior PDE RMSE: Adam vs FL-LM")
            badges = [t for t in ax.texts if "max PDE" in t.get_text()]
            self.assertEqual([t.get_text() for t in badges], ["+13.9% higher\nmax PDE +64.0%"])
            self.assertNotEqual(badges[0].get_color(), palette["green"])
            self.assertNotIn("lower", "".join(t.get_text() for t in ax.texts))
        finally:
            plt.close(fig)

    def test_panel_a_shows_primary_seed_and_spread(self) -> None:
        def seed(*errors: float) -> dict:
            return dict(zip(("pinn_vs_fd_bps", "surface_err_median_bps", "surface_err_max_bps"), errors))

        pinn = {**seed(0.5, 5.8, 36.1), "primary_seed": 2026,
                "per_seed": {"2026": seed(0.5, 5.8, 36.1), "2027": seed(2.5, 4.7, 25.7), "2028": seed(6.4, 2.7, 37.5)}}
        with plt.rc_context(plots_fltorch._PUBLICATION_RC):
            fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)
            try:
                ax = axes[0, 0]
                fl = {"pinn2d": pinn, "meta": {"mode": "standard"}}
                plots_fltorch._plot_panel_a_2d_fd(ax, fl, _make_synthetic_base_metrics())
                self.assertEqual(_find_layout_collisions(fig), [])
                legend = [t.get_text() for t in ax.get_legend().get_texts()]
                self.assertIn("FLBackwardQVIPINN (fltorch LM, seed 2026)", legend)
                self.assertIn("Min–max over 3 seeds", legend)
                self.assertIn("0.50\n[0.50–6.40]", [t.get_text() for t in ax.texts])
                self.assertIn("2nd order assumed", ax.get_xlabel())
                self.assertIn("not a proven error bound", ax.get_xlabel())
            finally:
                plt.close(fig)

    def test_panel_d_dominance_inset_and_inclusion(self) -> None:
        r4d = _make_three_seed_ratchet()
        slices = r4d["value_slices"]
        slices["ratchet_4d"][3] = slices["plain_4d"][3] - 0.0012
        dual = {"lb_mean": 1.12, "lb_se": 0.0, "ub_mean": 1.125, "ub_se": 0.0, "seed": 2026}
        r4d["fl_4d_ratchet_dual"] = dual
        for s, e in r4d["per_seed"].items():
            e["fl_4d_ratchet_dual"] = {**dual, "seed": int(s), "ub_mean": 1.125 if s == "2026" else 1.13}
        fig, ax = plt.subplots()
        try:
            plots_fltorch._plot_panel_d_ratchet_curves(ax, {"ratchet4d": r4d})
            (inset,) = ax.child_axes
            # w = 0 has a zero difference, which is not a violation.
            self.assertIn("1/61 points < 0, worst -12.0", inset.get_title())
            self.assertTrue(any(np.allclose(line.get_ydata(), 0.0) for line in inset.lines))
            text = "\n".join(t.get_text() for t in ax.texts)
            self.assertIn("PINN +10.0 bps vs UB_95 | 2/3 seeds inside", text)
        finally:
            plt.close(fig)
        status = plots_fltorch.dual_inclusion_status
        self.assertEqual(status({"point": 0.99, "lb_95": 1.0, "ub_95": 1.1}), "PINN -100.0 bps vs LB_95")
        self.assertEqual(status({"point": 1.05, "lb_95": 1.0, "ub_95": 1.1}), "INSIDE CI95")
        self.assertEqual(status({"point": None, "lb_95": 1.0, "ub_95": 1.1}), "")

    def test_ratchet_dual_interval_inputs(self) -> None:
        interval = plots_fltorch.ratchet_dual_interval
        self.assertEqual(interval({}), {})
        self.assertEqual(interval({"fl_4d_ratchet_dual": {}}), {})
        self.assertAlmostEqual(interval({"fl_4d_ratchet_dual": {"gap_bps": 42.0}})["gap_bps"], 42.0)
        # The recorded endpoints win over an ambiguous stored gap, and crossed bounds stay negative.
        record = {"lb_95": 1.0, "ub_95": 1.01, "gap_bps": 5.0}
        self.assertAlmostEqual(interval({"fl_4d_ratchet_dual": record})["gap_bps"], 100.0)
        record = {"ci95_interval": [1.01, 1.0], "upper_bound": 1.0}
        self.assertAlmostEqual(interval({"fl_4d_ratchet_dual": record})["gap_bps"], -100.0)
        # No lower bound anywhere: the upper bound is kept, but no gap is claimed.
        only_ub = interval({"fl_4d_ratchet_dual": {"upper_bound": 1.1, "std_err": 0.001}})
        self.assertIsNone(only_ub["gap_bps"])
        self.assertAlmostEqual(only_ub["ub_95"], 1.10196)

    def test_dashboard_full_v4(self) -> None:
        from pinnsurance.viz.dashboard import build_interactive_dashboard

        fl, base, upgrades = _make_full_v4_metrics()

        def render(fl_metrics: dict) -> str:
            with tempfile.TemporaryDirectory() as tmp:
                path = build_interactive_dashboard(base, upgrades, tmp, Path(tmp) / "dash.html", fl_metrics)
                return path.read_text(encoding="utf-8").split('id="tab-fltorch"', 1)[1]

        page = render(fl)
        for token in (
            "<td>Ito</td>",
            "<td>Nested MC</td>",
            "<td>FLParametricPINO v4</td>",
            "PINO v4 is",
            "PINO v4 dual certificates: 2 contracts | mean 95% gap 40.0 bps (max 50.0) | "
            "mean UB - LB +20.0 bps | PINO price inside 1/2 | method Ito",
            "4D Heston+HW Ratchet GMWB (Certified Dual UB, Ito)",
            "<td>1.12900 +/- 0.00100</td><td>1.12500 +/- 0.00050</td>",
            f"95% gap: {_RATCHET_DUAL_GAP}",
            "interval [1.12402, 1.13096]; seed 2026 only; sampling error only",
        ):
            self.assertIn(token, page)

        del fl["pino_v4"], fl["ratchet4d"]["fl_4d_ratchet_dual"]
        for key in ("2d", "4d", "5d"):
            del fl["dual_fl"][key]["method_used"]
        page = render(fl)
        for token in ("dual certificates", "Certified Dual UB", ">Method "):
            self.assertNotIn(token, page)


class TestMultiSeedRatchet(unittest.TestCase):
    def test_summary_statistics(self) -> None:
        res = _make_three_seed_ratchet()
        summary = res["multi_seed_summary"]
        self.assertEqual(summary["n_seeds"], 3)
        self.assertEqual(summary["seeds"], [2026, 2027, 2028])
        for key in (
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
        ):
            self.assertLessEqual({"mean", "std", "min", "max"}, set(summary[key]))
        stat = summary["fl_4d_ratchet_price"]
        self.assertAlmostEqual(stat["mean"], 1.127)
        self.assertAlmostEqual(stat["std"], 0.001)  # ddof=1
        self.assertAlmostEqual(stat["min"], 1.126)
        self.assertAlmostEqual(stat["max"], 1.128)
        self.assertAlmostEqual(summary["pinn_vs_own_oos_gap_bps"]["mean"], 20.0, places=6)

    def test_top_level_fields_mirror_seed_means(self) -> None:
        res = _make_three_seed_ratchet()
        self.assertAlmostEqual(res["fl_4d_ratchet_price"], 1.127)
        self.assertAlmostEqual(res["ratchet_option_value_bps"], 1070.0, places=6)
        self.assertAlmostEqual(res["ratchet_option_value_4d_oos_bps"], 1050.0, places=6)
        self.assertAlmostEqual(res["ratchet_option_value_4d_fd_oos_bps"], 1070.0, places=6)
        self.assertAlmostEqual(res["fl_4d_ratchet_oos"]["price"], 1.125)
        ses = np.asarray([0.0003, 0.0004, 0.0005])
        self.assertAlmostEqual(
            res["fl_4d_ratchet_oos"]["std_err"], float(np.sqrt(np.mean(ses**2)) / np.sqrt(3)), places=12
        )
        self.assertIn("combined", res["fl_4d_ratchet_oos"]["std_err_kind"])
        self.assertEqual(res["primary_seed"], 2026)
        self.assertEqual(res["checkpoints"], {"ratchet_4d": "ckpt_2026.pt"})
        self.assertEqual(res["fd_2d_ratchet_price"], _STATIC_RATCHET["fd_2d_ratchet_price"])

    def test_single_seed_keeps_its_own_se(self) -> None:
        res = runner._aggregate_ratchet4d(
            {"2026": _make_seed_entry(2026, 1.126, 1.1245, 1.1265)}, _STATIC_RATCHET
        )
        self.assertEqual(res["multi_seed_summary"]["fl_4d_ratchet_price"]["std"], 0.0)
        self.assertEqual(res["fl_4d_ratchet_oos"]["std_err"], 0.0003)

    def test_stored_seeds_need_a_matching_preset(self) -> None:
        existing = _make_three_seed_ratchet()
        for source in ("config", "preset_config"):
            entry = {k: v for k, v in existing["per_seed"]["2026"].items() if k != "config"}
            with self.subTest(source=source), contextlib.redirect_stdout(io.StringIO()):
                one = {"per_seed": {"2026": {**entry, source: {"n_oos": 300_000}}}}
                self.assertEqual(sorted(runner._retained_ratchet_seeds(one, {"n_oos": 300_000})), ["2026"])
                one["per_seed"]["2026"].pop(source)
                self.assertEqual(runner._retained_ratchet_seeds(one, {"n_oos": 300_000}), {})
        kept = runner._retained_ratchet_seeds(existing, {"n_oos": 300_000})
        self.assertEqual(sorted(kept), ["2026", "2027", "2028"])
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(runner._retained_ratchet_seeds(existing, {"n_oos": 200}), {})
        self.assertIn("different preset", buf.getvalue())
        self.assertEqual(runner._retained_ratchet_seeds(None, {}), {})

    def test_checkpoint_suffixes_never_take_over_another_seed(self) -> None:
        first = {"2026": {"checkpoints": {"ratchet_4d": "x/fl_ratchet_4d.pt"}}}
        self.assertEqual(runner._ratchet_ckpt_suffix(2026, {}), "")
        self.assertEqual(runner._ratchet_ckpt_suffix(2026, first), "")
        self.assertEqual(runner._ratchet_ckpt_suffix(2027, first), "_s2027")
        self.assertEqual(runner._ratchet_ckpt_suffix(2025, first), "_s2025")

    def test_summary_markdown_reports_all_bounds(self) -> None:
        fl, base = _make_paired_pino_metrics()
        fl["ratchet4d"] = _make_three_seed_ratchet()
        with tempfile.TemporaryDirectory() as tmp:
            text = runner.write_fltorch_summary_md(fl, base, Path(tmp) / "s.md").read_text(encoding="utf-8")
        for token in (
            "1.12700 ± 0.00100",
            "2D-FD policy",
            "### Per-seed breakdown",
            "| 2028 |",
            "Signed Std (bps)",
            "< LSM - 2 SE",
            "statistically indistinguishable from v2",
        ):
            self.assertIn(token, text)


class TestRunnerCli(unittest.TestCase):
    def _args(self, *argv: str):
        return runner.build_parser().parse_args(list(argv))

    def test_out_dir_defaults(self) -> None:
        self.assertEqual(runner._resolve_out_dir(self._args("--mode", "quick")), Path("results_quick"))
        self.assertEqual(runner._resolve_out_dir(self._args()), Path("results"))

    def test_quick_mode_refuses_standard_results(self) -> None:
        repo_results = str(Path(runner.__file__).resolve().parents[1] / "results")
        for target in ("results", "./results/", repo_results):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    runner._resolve_out_dir(self._args("--mode", "quick", "--out-dir", target))
                forced = self._args("--mode", "quick", "--out-dir", target, "--force-overwrite")
                self.assertEqual(runner._resolve_out_dir(forced), Path(target))
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as ctx:
            runner.main(["--mode", "quick", "--stages", "plots", "--device", "cpu", "--out-dir", "results"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--force-overwrite", err.getvalue())

    def test_ratchet_seed_defaults_and_preset(self) -> None:
        resolve = runner._resolve_ratchet_seeds
        self.assertEqual(resolve(self._args("--seed", "7")), [7, 8, 9])
        self.assertEqual(resolve(self._args("--seed", "7", "--mode", "quick")), [7])
        self.assertEqual(resolve(self._args("--ratchet-seeds", "2027", "2026", "2027")), [2027, 2026])
        cfg = runner.FLTORCH_PRESETS["standard"]["ratchet4d"]
        self.assertEqual(
            [cfg[k] for k in ("n_oos", "n_pde", "n_term", "n_bc", "first_period_steps", "warm_period_steps")],
            [300_000, 3584, 4096, 512, 48, 24],
        )


class TestRunnerContracts(unittest.TestCase):
    """Provenance, strict option passing and seed separation of the benchmark runner."""

    def _args(self, *argv: str):
        return runner.build_parser().parse_args(list(argv))

    def test_standard_presets(self) -> None:
        published = runner._load_json(_SCRIPTS_DIR.parent / "results" / "fltorch_metrics.json")
        self.assertEqual(runner._resolve_pinn_seeds(self._args()), [2026, 2027, 2028])
        self.assertEqual(runner._resolve_pinn_seeds(self._args("--mode", "quick")), [2026])
        for stage in ("pinn2d", "pinn4d", "pinn5d", "ratchet4d"):
            cfg = runner._resolve_preset(self._args())[stage]
            config = {k: v for k, v in cfg.items() if k != "log_every" and not k.startswith("dual_")}
            if stage == "ratchet4d":
                config["sim_seed_stride"] = runner.RATCHET_SIM_SEED_STRIDE
            for seed in ("2026", "2027", "2028"):
                with self.subTest(stage=stage, seed=seed):
                    self.assertEqual(runner._json_sanitize(config), published[stage]["per_seed"][seed]["config"])

    def test_plain_seed_inclusion_and_serialization(self) -> None:
        metrics = {"dual_fl": {}}
        for dim in ("2d", "4d", "5d"):
            metrics["dual_fl"][dim] = {"ci95_interval": [1.0, 1.01]}
            metrics["pinn" + dim] = {"per_seed": {
                str(2026 + i): {"pinn_price": p, "oos_price": 1.0}
                for i, p in enumerate((1.0, 0.999, 1.012))
            }}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fltorch_metrics.json"
            runner._save_json(path, metrics)
            report = runner._load_json(path)["plain_seed_inclusion"]
        self.assertEqual((report["n_inside"], report["n_total"]), (3, 9))
        np.testing.assert_allclose([r["outside_bps"] for r in report["rows"]], [0, -10, 20] * 3)
        self.assertAlmostEqual(report["rows"][2]["pinn_minus_own_oos_bps"], 120)
        self.assertIn("3/9 INSIDE CI95", runner._plain_inclusion_md_lines(metrics)[0])

    def test_ablation_flags(self) -> None:
        cfg = runner._resolve_preset(self._args(
            "--pinn-arch", "shape_convex", "--pinn-no-arb-weights", "1", "2", "3",
            "--pinn-no-arb-margin", "0.002", "--pinn-net-kwargs", '{"width": 12}',
            "--ratchet-residual-dom", "--pino-baseline", "hw_gompertz",
        ))
        for dim in ("2d", "4d", "5d"):
            plain = cfg["pinn" + dim]
            self.assertEqual(plain["arch"], "shape_convex")
            self.assertEqual(plain["no_arb_weights"], (1., 2., 3.))
            self.assertEqual(plain["no_arb_margin"], 0.002)
            self.assertEqual(plain["net_kwargs"], {"width": 12})
        self.assertTrue(cfg["ratchet4d"]["residual_dom"])
        self.assertEqual(cfg["pino_v4"]["baseline_mode"], "hw_gompertz")
        with self.assertRaisesRegex(ValueError, "requires training"):
            runner._resolve_preset(self._args("--pino-baseline", "linear", "--pino-eval-only"))

    def test_wave_one_overrides_reach_training_and_polish(self):
        before = copy.deepcopy(runner.FLTORCH_PRESETS)
        preset = runner._resolve_preset(self._args(
            "--pinn-use-depleted-dp", "--pinn-reachable-frac", ".2", "--pinn-shape-tau-min", ".01",
            "--pinn-hidden-dim", "32", "--pinn-num-layers", "2", "--pinn-first-steps", "12",
            "--pinn-warm-steps", "6", "--pinn-n-pde", "128", "--pinn-n-term", "96", "--pinn-w-term", "17",
            "--pino-n-rad-passes", "2", "--pino-polish-w-interior", "4", "--pino-polish-paths", "123",
            "--pino-polish-steps", "7", "--pino-on-policy-fraction", ".7", "--pino-polish-inception-share", ".9",
        ))
        self.assertEqual(before, runner.FLTORCH_PRESETS)
        self.assertNotIn("use_depleted_dp", preset["pinn5d"])
        self.assertTrue(preset["pinn4d"]["use_depleted_dp"])
        with mock.patch.object(runner, "_load_fl_qvipinn_cls") as load:
            cls = load.return_value
            cls.return_value.fit.return_value = {}
            cls.return_value.price_at_inception.return_value = 1.
            runner._fit_fl_qvipinn(2, preset["pinn2d"], "cpu", 12)
            for key, value in dict(use_depleted_dp=True, hidden_dim=32, num_layers=2).items():
                self.assertEqual(cls.call_args.kwargs[key], value)
            for key, value in dict(first_period_steps=12, warm_period_steps=6, n_pde=128, n_term=96,
                                   w_term=17., reachable_fraction=.2, shape_tau_min=.01).items():
                self.assertEqual(cls.return_value.fit.call_args.kwargs[key], value)
        cfg = preset["pino_v4"]
        self.assertEqual(cfg["n_rad_passes"], 2)
        with mock.patch.object(runner, "_load_optional") as load, contextlib.redirect_stdout(io.StringIO()) as out:
            load.return_value.return_value = dict(n_test_paths=4, test_seed=5, periods={1: dict(
                accepted=True, test_loss_ratio=.5, pre_test_loss=2., post_test_loss=1.,
                pre_test_pde_mean=-.3, post_test_pde_mean=.1, pre_test_term_mean=.5, post_test_term_mean=-.2)})
            report = runner._polish_pino_v4(object(), cfg, 123)
            for key, value in dict(w_interior=4., n_paths=123, polish_steps=7,
                                   on_policy_fraction=.7, inception_share=.9).items():
                self.assertEqual(load.return_value.call_args.kwargs[key], value)
            self.assertIn("post_test_term_mean=-", out.getvalue())
            self.assertEqual(report["post_test_term_mean"], -.2)
            self.assertEqual(report["periods"]["1"]["pre_test_pde_mean"], -.3)
        with self.assertRaises(ValueError):
            runner._resolve_preset(self._args("--pino-polish-w-interior", "4", "--pino-eval-only"))

    def test_refresh_hedge_without_training(self) -> None:
        entry = {"pinn_price": 1.02, "config": {"hedge_paths": 1500}}
        block = {"primary_seed": 2026, "pinn_price": 1.02, "per_seed": {"2026": entry}}
        with mock.patch.object(runner, "_load_fl_qvipinn_cls") as cls, mock.patch.object(runner, "_hedge4d") as hedge:
            model = cls.return_value.load.return_value
            model.price_at_inception.return_value = 1.02
            runner.run_stage_hedge4d({"pinn4d": block}, "cpu", Path("out"))
            hedge.assert_called_once_with(model, entry["config"], 1.02, 2026, "cpu")
            self.assertIs(block["hedging"], entry["hedging"])
            model.price_at_inception.return_value = 1.03
            with self.assertRaisesRegex(ValueError, "does not match"):
                runner.run_stage_hedge4d({"pinn4d": block}, "cpu", Path("out"))

    def test_missing_boundary_and_raw_cdf_are_separate_from_anomalies(self) -> None:
        import run_v3_modules as v3

        part = {"boundary": {"found": [False], "w_surr": [math.nan], "residual": [math.nan]},
                "shift": {k: np.array([[math.nan]]) for k in ("w_surr", "dw_dv", "dw_dr")}}
        v3._normalize_absent_boundary(part)
        self.assertIsNone(part["shift"]["w_surr"][0][0])
        with contextlib.redirect_stdout(io.StringIO()):
            clean = v3._v3_json_payload({"free_boundary": part, "other": math.inf,
                "solvency2_is": {"replicate_metrics": [{"var_995_raw_cdf": math.nan}]}})
        self.assertEqual(clean["json_nonfinite_conversions"]["paths"], ["/other"])
        self.assertEqual(clean["solvency2_is"]["raw_cdf_unreached_count"], 1)

    def test_cli_overrides_do_not_touch_the_shared_presets(self) -> None:
        before = copy.deepcopy(runner.FLTORCH_PRESETS)
        preset = runner._resolve_preset(self._args(
            "--pinn-w-no-arb", "0.2", "--pinn-n-no-arb", "99", "--pinn-n-rad-passes", "2",
            "--pinn-inception-frac", "0.3",
        ))
        for stage in ("pinn2d", "pinn4d", "pinn5d"):
            self.assertEqual(
                [preset[stage][k] for k in ("w_no_arb", "n_no_arb", "n_rad_passes", "inception_fraction")],
                [0.2, 99, 2, 0.3],
            )
        self.assertEqual(preset["pino_v4"], before["standard"]["pino_v4"])
        args = self._args("--pino-refresh-certs")
        self.assertEqual((args.pino_cert_n, args.pino_cert_outer, args.pino_cert_primal), (60, 64, 100_000))
        cfg = runner._resolve_preset(args)["pino_v4"]
        self.assertEqual([cfg[k] for k in ("cert_contracts", "cert_n_outer", "cert_n_oos")], [60, 64, 100_000])
        self.assertEqual(runner.FLTORCH_PRESETS, before)

    def test_every_forwarded_option_is_accepted_by_its_target(self) -> None:
        import inspect

        from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN
        from pinnsurance.models.fl_ratchet_pinn import FLRatchetQVIPINN
        from pinnsurance.solvers.dual_bounds import compute_dual_upper_bound

        ratchet = ("inception_fraction", "n_rad_passes", "w_term", "w_w0", "n_gamma")
        for fn, names in ((FLBackwardQVIPINN.fit, runner.PINN_FIT_KEYS), (FLRatchetQVIPINN.fit, ratchet),
                          (compute_dual_upper_bound, ("use_mixed_innovations", "use_exact_terminal_hedge"))):
            self.assertLessEqual(set(names), set(inspect.signature(fn).parameters), fn.__qualname__)

    def test_call_adapted_never_drops_options_silently(self) -> None:
        def target(value_model, params=None, seed=0):
            return value_model, params, seed

        call = runner._call_adapted
        self.assertEqual(call(target, {"value_model": 1, "seed": 3}), (1, None, 3))
        self.assertEqual(call(target, {"value_model": 1, "market": 2}, {"market": ("params",)}), (1, 2, 0))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(call(target, {"value_model": 1, "model": 1, "pinn_model": 1}), (1, None, 0))
        self.assertIn("dropped duplicate alias argument(s) model, pinn_model", out.getvalue())
        with self.assertRaisesRegex(TypeError, "use_mixed_innovations"):
            call(target, {"value_model": 1, "use_mixed_innovations": True})
        # An alias is only a duplicate if its value was passed under another name.
        with self.assertRaisesRegex(TypeError, "model"):
            call(lambda seed=0: seed, {"model": 1})
        self.assertEqual(call(lambda **kw: kw, {"anything": 1}), {"anything": 1})

    def test_ratchet_simulation_streams_never_repeat(self) -> None:
        # Offsets of the plain OOS, ratchet OOS and both duals, with the per-period and per-batch strides
        # of the simulators.
        used = [
            runner._ratchet_sim_seed(s, off) + 1_000_003 * batch + 10_007 * k
            for s in range(2020, 2036) for off in (621, 622, 631, 632) for batch in range(20) for k in range(10)
        ]
        self.assertEqual(len(used), len(set(used)))
        self.assertEqual(runner._ratchet_sim_seed(2026, 622), 2648)
        self.assertEqual(runner._ratchet_sim_seed(2027, 621), 2027 + 100_000 + 621)

    def test_joint_option_value_and_dominance(self) -> None:
        def bound(lb: float, ub: float, se: float) -> dict:
            return {"seed": 7, "lb_mean": lb, "ub_mean": ub, "lb_95": lb - 1.96 * se, "ub_95": ub + 1.96 * se}

        joint = runner._joint_option_value(bound(1.12, 1.13, 1e-3), bound(1.02, 1.03, 5e-4))
        self.assertAlmostEqual(joint["mean_bps"][0], 900.0)
        self.assertAlmostEqual(joint["mean_bps"][1], 1100.0)
        self.assertAlmostEqual(joint["lower_minus_lower_bps"], 1000.0)
        self.assertAlmostEqual(joint["ci95_bps"][0], 900.0 - 1.96 * 15.0)
        self.assertAlmostEqual(joint["ci95_bps"][1], 1100.0 + 1.96 * 15.0)
        check = plots_fltorch.ratchet_dominance([1.0, 1.1, 1.2], [1.0, 1.1005, 1.1])
        self.assertEqual((check["n_violations"], check["n_grid"]), (1, 3))
        self.assertAlmostEqual(check["worst_violation_bps"], -5.0)

        res = _make_three_seed_ratchet()
        for i, e in enumerate(res["per_seed"].values()):
            e["ratchet_dominance"] = {"n_violations": i, "worst_violation_bps": -float(i), "n_grid": 10}
            e["ratchet_option_value_joint"] = {**joint, "seed": e["seed"]}
        res = runner._aggregate_ratchet4d(res["per_seed"], _STATIC_RATCHET)
        self.assertEqual(
            res["ratchet_dominance"],
            {"n_violations": 3, "worst_violation_bps": -2.0, "n_grid": 30, "n_seeds": 3},
        )
        self.assertEqual(res["ratchet_option_value_joint"]["seed"], 2026)
        md = "\n".join(runner._ratchet_summary_md_lines(res))
        self.assertIn("| 2028 | 2 / 10 | -2.0 | +1000.0 | [+870.6, +1129.4] |", md)

    def test_stored_lower_bound_must_match_the_checkpoint(self) -> None:
        model = mock.Mock(price_at_inception=lambda: 1.02)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "m.pt"
            ckpt.write_bytes(b"weights")
            digest = runner.sha256_file(ckpt)
            matches = runner._lb_matches_checkpoint
            self.assertTrue(matches({"checkpoint_sha256": digest}, ckpt, model))
            # A recorded hash decides, even if the price agrees.
            self.assertFalse(matches({"checkpoint_sha256": "0" * 64, "pinn_price": 1.02}, ckpt, model))
            self.assertTrue(matches({"pinn_price": 1.02}, ckpt, model))
            self.assertFalse(matches({"pinn_price": 1.0201}, ckpt, model))
            self.assertFalse(matches({}, ckpt, model))
            model.use_depleted_dp = True
            block = {"checkpoint_sha256": digest}
            self.assertFalse(matches(block, ckpt, model))
            block.update(primary_seed=12, per_seed={"12": {"config": {"use_depleted_dp": True}}})
            self.assertTrue(matches(block, ckpt, model))

    def test_run_manifest_records_this_run_and_archives_older_ones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            (out / "checkpoints").mkdir()
            (out / "checkpoints" / "fl_pinn_2d.pt").write_bytes(b"abc")
            argv = ["--mode", "quick", "--device", "cpu", "--stages", "dashboard", "--out-dir", tmp]
            for _ in range(2):
                self.assertEqual(runner.main(argv), 0)
            metrics = json.loads((out / "fltorch_metrics.json").read_text(encoding="utf-8"))
        manifest = metrics["run_manifest"]
        self.assertEqual(manifest["argv"], argv)
        self.assertEqual(manifest["completed_stages"], ["dashboard"])
        self.assertTrue(manifest["started_utc"].endswith("+00:00"))
        for key in ("python", "torch", "fltorch", "cuda", "gpu_name", "git_head"):
            self.assertIn(key, manifest)
        self.assertIsNone(manifest["gpu_name"])
        self.assertEqual(manifest["checkpoints"], {"fl_pinn_2d.pt": {
            "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "status": "available",
        }})
        self.assertEqual(len(metrics["run_manifest_history"]), 1)
        self.assertEqual(metrics["stage_runs"]["dashboard"], manifest["started_utc"])

    def test_nonfinite_values_are_reported_when_saved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(tmp) / "m.json"
            runner._save_json(path, {"a": {"b": math.nan, "c": [1.0, math.inf]}, "ok": None})
            stored = runner._load_json(path)
            self.assertEqual(stored["a"], {"b": None, "c": [1.0, None]})
            self.assertEqual(stored["json_nonfinite_conversions"], {"count": 2, "paths": ["/a/b", "/a/c/1"]})
            # A later save keeps the record of values that are still null and drops repaired ones.
            stored["a"]["b"] = 2.0
            runner._save_json(path, stored)
            self.assertEqual(runner._load_json(path)["json_nonfinite_conversions"], {"count": 1, "paths": ["/a/c/1"]})
        self.assertIn("WARNING: stored 2 non-finite value(s) as null: /a/b, /a/c/1", out.getvalue())


def _own_oos_rows() -> dict[str, list[dict]]:
    """v2-v4 rows whose signed differences from the v4 own-policy value 1.0 are known (SE 10 bps)."""
    signed = {"v4": (5.0, -25.0, -60.0, 30.0), "v2": (40.0, 10.0, -30.0, 20.0), "v3": (0.0, 0.0, 0.0, 100.0)}
    rows = {v: _unseen_rows(x) for v, x in signed.items()}
    for v, x in rows.items():
        for row in x:
            row["lsm_norm"] = 0.99  # the LSM reference must not enter the comparison
    for row in rows["v4"]:
        row.update(pino_oos_norm=1.0, pino_oos_se_norm=0.001)
    return rows


class TestPinoOwnPolicyAndCertificates(unittest.TestCase):
    def test_v4_vs_own_oos_decomposition(self) -> None:
        out = plots_fltorch.pino_own_oos_comparison(_own_oos_rows())
        own = out["v4_vs_own_oos"]
        self.assertAlmostEqual(own["mean_bps"], -12.5)
        self.assertAlmostEqual(own["mae_bps"], 30.0)
        self.assertAlmostEqual(own["rmse_bps"], math.sqrt((25 + 625 + 3600 + 900) / 4))
        # Two-sided Bonferroni limit for n = 4 is z = 2.498, so contract 1 (z = -2.5) just fails.
        self.assertEqual((own["n_below_own_2se"], own["n_below_own_bonferroni"], own["n_above_own_2se"]), (2, 2, 1))
        self.assertAlmostEqual(own["bonferroni_z"], 2.4977, places=3)
        self.assertEqual(own["worst_policy_idx"], 2)
        self.assertAlmostEqual(own["worst_diff_bps"], -60.0)
        self.assertAlmostEqual(own["worst_z_score"], -6.0)
        self.assertEqual(own["failing_2se_indices"], [1, 2])
        self.assertEqual(own["failing_bonferroni_indices"], [1, 2])

        common = out["common_reference"]
        self.assertEqual(common["versions"]["v4"], own)
        self.assertAlmostEqual(common["versions"]["v3"]["rmse_bps"], 50.0)
        self.assertEqual(common["ranking_by_rmse"], ["v2", "v4", "v3"])
        # |v4| - |v2| = [-35, 15, 30, 10]
        self.assertAlmostEqual(common["paired"]["v4_vs_v2"]["paired_abs_diff_mean_bps"], 5.0)
        self.assertEqual(common["paired"]["v4_vs_v2"]["n_wins"], 1)
        self.assertEqual(plots_fltorch.pino_own_oos_comparison({"v4": _unseen_rows((1.0, 2.0))}), {})

    def test_decomposition_reaches_every_report(self) -> None:
        from pinnsurance.viz.dashboard import build_interactive_dashboard

        rows = _own_oos_rows()
        fl = {"pino_v4": {"unseen_policies": rows["v4"], "v2_unseen_policies": rows["v2"],
                          "v3_unseen_policies": rows["v3"], "v2_ref": {"n_unseen": 4}, "eval_only": True,
                          "eval_elapsed_sec": 12.0, "stage_elapsed_sec": 400.0}}
        _, base = _make_paired_pino_metrics()
        with tempfile.TemporaryDirectory() as tmp:
            md = runner.write_fltorch_summary_md(fl, base, Path(tmp) / "s.md").read_text(encoding="utf-8")
            page = build_interactive_dashboard(base, {}, tmp, Path(tmp) / "d.html", fl).read_text(encoding="utf-8")
        self.assertIn("| 2 | v4 vs v4_own_OOS | 4 | -12.5 | 30.0 | 35.9 | 2 | 2 | 1 | 2 | -60.0 | -6.0 |", md)
        self.assertIn("priced more than 2 SE below their own policy: 1, 2.", md)
        for token in (
            'id="tbl-fl-pino-own"',
            "<td>2 (-60.0 bps, z = -6.0)</td>",
            "3 stochastic: W, v, r + piecewise-constant A",
            "Current: PINO v2 / v3 / v4 on the Same Unseen Contracts (n=4)",
            "Historical: PINO v2 Original Run on Its Own Contracts (n=5)",
            "10D PINO v2 Unseen Med. Err (historical run)",
            "<td>400.0 s (historical run)</td>",
            "<td>fltorch LM: PINO v2/v3/v4 refreshed evaluation</td>",
            "<td>12.0 s</td>",
        ):
            self.assertIn(token, page)

    def test_certificate_contract_selection(self) -> None:
        rows = _own_oos_rows()["v4"]
        self.assertEqual(runner._select_certificate_contracts(rows, 2), [2, 1])
        self.assertEqual(runner._select_certificate_contracts(rows, 3), [2, 1, 0])
        for n in (4, 60):
            self.assertEqual(runner._select_certificate_contracts(rows, n), [0, 1, 2, 3])
        self.assertEqual(runner._select_certificate_contracts(rows, 0), [])

    def test_refreshed_certificates_carry_their_provenance(self) -> None:
        rows = _own_oos_rows()["v4"]
        seen = {}

        def certify(pino_model, psi_matrix, **kwargs):
            seen.update(psi=np.array(psi_matrix), **kwargs)
            out = [{"lb_mean": 1.0, "ub_mean": 1.001, "lb_95": 0.999, "ub_95": 1.003, "point_in_interval": True}
                   for _ in psi_matrix]
            return {"rows": out, "n_contracts": len(out), "point_in_interval_rate": 1.0}

        cfg = runner._resolve_preset(self._refresh_args("2"))["pino_v4"]
        with mock.patch.object(runner, "_load_optional", return_value=certify), \
                contextlib.redirect_stdout(io.StringIO()):
            cert = runner._certify_pino_v4(None, rows, cfg, None, None, None, None, 2026, "f" * 64)
        keys = ("alpha", "g", "kappa", "x0", "rho_sv")
        np.testing.assert_array_equal(seen["psi"], [[rows[i][k] for k in keys] for i in (2, 1)])
        self.assertEqual((seen["n_outer"], seen["n_oos"]), (64, 100_000))
        first = cert["rows"][0]
        self.assertEqual(first["eval_index"], 2)
        self.assertEqual(first["psi"], [rows[2][k] for k in keys])
        self.assertEqual(first["checkpoint_sha256"], "f" * 64)
        self.assertEqual(first["source_eval_population"], "current_eval")
        self.assertAlmostEqual(first["mean_gap_bps"], 10.0)
        self.assertAlmostEqual(first["ci95_gap_bps"], 40.0)

        provenance = plots_fltorch.pino_certificate_provenance
        v4 = {"unseen_policies": rows, "dual_certificates": cert, "checkpoint_sha256": "f" * 64}
        info = provenance(v4)
        self.assertTrue(info["is_current"])
        self.assertEqual((info["n_certs"], info["n_eval"], info["n_outer"]), (2, 4, 64))
        self.assertIn("not a representative sample", info["text"])
        # A new checkpoint, other contracts, or a missing index all make the cohort historical.
        self.assertIn("checkpoint has changed", provenance({**v4, "checkpoint_sha256": "0" * 64})["text"])
        moved = [{**r, "alpha": r["alpha"] + 1e-3} for r in rows]
        self.assertIn("parameters differ", provenance({**v4, "unseen_policies": moved})["text"])
        old = {"rows": [{k: v for k, v in r.items() if k != "eval_index"} for r in cert["rows"]]}
        self.assertIn("eval_index is absent", provenance({**v4, "dual_certificates": old})["text"])
        self.assertEqual(provenance({"unseen_policies": rows}), {})

    def _refresh_args(self, n: str):
        return runner.build_parser().parse_args(["--pino-eval-only", "--pino-refresh-certs", "--pino-cert-n", n])


class TestPlotsFlTorch(unittest.TestCase):
    def _assert_no_matplotlib_warnings(self, caught: list[warnings.WarningMessage]) -> None:
        bad = [
            str(w.message)
            for w in caught
            if issubclass(w.category, UserWarning)
            or "mathtext" in str(w.message).lower()
            or "parse" in str(w.message).lower()
        ]
        self.assertEqual(bad, [], f"Unexpected matplotlib warnings: {bad}")

    def test_full_fig8_generation_and_zero_warnings(self) -> None:
        fl_metrics = _make_synthetic_fltorch_metrics()
        base_metrics = _make_synthetic_base_metrics()
        upg_metrics = _make_synthetic_upgrades_metrics()

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "figures" / "fig8_fltorch_breakthrough.png"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = plot_fig8_fltorch_breakthrough(
                    fltorch_metrics=fl_metrics,
                    base_metrics=base_metrics,
                    upgrades_metrics=upg_metrics,
                    out_path=out_path,
                )

            self._assert_no_matplotlib_warnings(caught)
            self.assertEqual(res, out_path)
            self.assertTrue(out_path.is_file(), f"Missing generated PNG: {out_path}")
            self.assertGreater(out_path.stat().st_size, 1024, "PNG file too small")

    def test_fig8_without_optional_base_and_upgrades_dicts(self) -> None:
        fl_metrics = _make_synthetic_fltorch_metrics()
        # Strip optional fields to exercise interpolation and single-source fallbacks
        fl_metrics["ratchet4d"].pop("ratchet_option_value_bps", None)
        fl_metrics["ratchet4d"].pop("plain_price", None)
        fl_metrics["ratchet4d"].pop("ratchet_price", None)
        fl_metrics["ratchet4d"]["value_slices"].pop("fd_2d_ratchet", None)
        fl_metrics["pino_v3"].pop("v1_ref", None)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "fig8_minimal.png"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = plot_fig8_fltorch_breakthrough(
                    fltorch_metrics=fl_metrics,
                    base_metrics=None,
                    upgrades_metrics=None,
                    out_path=out_path,
                )

            self._assert_no_matplotlib_warnings(caught)
            self.assertTrue(res.is_file() and res.stat().st_size > 1024)

    def test_fig8_multi_seed_and_paired_pino(self) -> None:
        fl_metrics = _make_synthetic_fltorch_metrics()
        paired_fl, paired_base = _make_paired_pino_metrics()
        fl_metrics["pino_v3"] = paired_fl["pino_v3"]
        fl_metrics["ratchet4d"] = _make_three_seed_ratchet()
        base_metrics = {**_make_synthetic_base_metrics(), **paired_base}

        with tempfile.TemporaryDirectory() as tmp:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = plot_fig8_fltorch_breakthrough(
                    fl_metrics, base_metrics, _make_synthetic_upgrades_metrics(), Path(tmp) / "fig8.png"
                )
            self._assert_no_matplotlib_warnings(caught)
            self.assertGreater(res.stat().st_size, 1024)

        fig, (ax_c, ax_d) = plt.subplots(1, 2)
        try:
            plots_fltorch._plot_panel_c_pino_unseen(ax_c, fl_metrics, base_metrics)
            plots_fltorch._plot_panel_d_ratchet_curves(ax_d, fl_metrics)
            self.assertEqual(
                [t.get_text() for t in ax_c.get_xticklabels()], ["Median", "RMSE", "Mean signed diff\nvs LSM", "Max"]
            )
            text_c = "\n".join(t.get_text() for t in ax_c.texts)
            text_d = "\n".join(t.get_text() for t in ax_d.texts)
        finally:
            plt.close(fig)
        self.assertIn("statistically indistinguishable from v2", text_c)
        rmse_v3 = float(np.sqrt(np.mean(np.asarray(_V3_SIGNED) ** 2)))
        self.assertIn(f"{rmse_v3:.1f}", text_c)
        self.assertIn("mean ± std, 3 seeds", text_d)
        self.assertIn("PINN: +1070.0 ± 10.0 bps", text_d)
        self.assertIn("own OOS: +1050.0 ± 5.0 bps", text_d)
        self.assertIn("2D-FD-policy OOS: +1070.0 ± 5.0 bps", text_d)

    def test_partial_and_empty_dicts_degrade_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_path = Path(tmp) / "fig8_empty.png"
            partial_path = Path(tmp) / "fig8_partial.png"

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res_empty = plot_fig8_fltorch_breakthrough({}, None, None, empty_path)
                res_partial = plot_fig8_fltorch_breakthrough(
                    {"pinn2d": {"pinn_vs_fd_bps": 0.5, "mean_pde_rmse": 1e-6}},
                    base_metrics={"stage1": {"pinn_vs_fd_bps": 9.7}},
                    upgrades_metrics={},
                    out_path=partial_path,
                )

            self._assert_no_matplotlib_warnings(caught)
            self.assertTrue(res_empty.is_file() and res_empty.stat().st_size > 1024)
            self.assertTrue(res_partial.is_file() and res_partial.stat().st_size > 1024)


if __name__ == "__main__":
    unittest.main()

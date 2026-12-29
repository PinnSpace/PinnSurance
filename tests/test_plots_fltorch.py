"""CPU unit tests for Figure 8 (fltorch FP64 Levenberg-Marquardt breakthrough)."""

from __future__ import annotations

import contextlib
import copy
import io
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
        self.assertIn("more accurate than v2", verdict(-20.0, 3.0))
        self.assertIn("less accurate than v2", verdict(20.0, 3.0))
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
        self.fl["pino_v4"] = {"unseen_policies": rows, "paired_vs_v2": paired}
        self.fl["dual_fl"] = {"2d": {"method_used": "ito"}}

    def test_panel_c_v4(self) -> None:
        fig, ax = plt.subplots()
        try:
            plots_fltorch._plot_panel_c_pino_unseen(ax, self.fl, self.base, {})
            self.assertEqual(len(ax.patches), 12)
            self.assertIn("v2 / v3 / v4", ax.get_title())
            self.assertAlmostEqual(ax.containers[2][1].get_height(), np.sqrt(825))
            notes = "\n".join(t.get_text() for t in ax.texts)
            self.assertIn("v3 ≈ v2", notes)
            self.assertIn("Δ|error| vs v2 = -5.0 ± 0.0 bps", notes)
            self.assertIn("wins 5/5 (100%)", notes)
        finally:
            plt.close(fig)

    def test_summary_v4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = runner.write_fltorch_summary_md(self.fl, self.base, Path(tmp) / "summary.md")
            md = path.read_text(encoding="utf-8")
        self.assertIn("| ito |", md)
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
        boxes = []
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
    fl = {**_make_synthetic_fltorch_metrics(), **paired_fl}
    rows = _unseen_rows((5.0, -15.0, 25.0, -35.0, 45.0))
    paired = plots_fltorch._paired_pino_comparison(rows, paired_base["stage3"]["unseen_policies"], None)
    paired["n_v4_wins"] = paired.pop("n_v3_wins")
    fl["pino_v4"] = {
        "unseen_policies": rows,
        "paired_vs_v2": paired,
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
        self.assertIn("PINO v4 is", texts["(c)"])
        self.assertIn("Primal-Dual 95% Gap:", texts["(c)"])
        self.assertIn(f"4D Dual 95% Gap: {_RATCHET_DUAL_GAP} (seed 2026)", texts["(d)"])
        self.assertEqual(texts["(b)"].count("x lower"), 3)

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
            [300_000, 4096, 4096, 512, 40, 20],
        )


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
            plots_fltorch._plot_panel_c_pino_unseen(ax_c, fl_metrics, base_metrics, {})
            plots_fltorch._plot_panel_d_ratchet_curves(ax_d, fl_metrics)
            self.assertEqual(
                [t.get_text() for t in ax_c.get_xticklabels()], ["Median", "RMSE", "Bias", "Max"]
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

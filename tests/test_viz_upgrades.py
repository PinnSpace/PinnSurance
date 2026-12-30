"""CPU unit tests for extended figures, offline HTML5 dashboard, and upgrade CLI."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np

from pinnsurance.viz.dashboard import build_interactive_dashboard
from pinnsurance.viz.plots_extended import (
    generate_extended_figures,
    plot_fig5_primal_dual_and_behavior,
    plot_fig6_hedging_frontier_and_attribution,
    plot_fig7_solvency2_deep_dive,
)


def _make_synthetic_metrics() -> dict:
    return {
        "meta": {"mode": "quick", "device": "cpu", "seed": 2026},
        "stage1": {
            "fd_price": 1.02212,
            "pinn_price": 1.02115,
            "pinn_vs_fd_bps": 9.7,
            "surface_err_median_bps": 3.3,
            "oos": {"pinn": {"price": 1.02315, "std_err": 0.00146}},
            "stage_elapsed_sec": 12.3,
        },
        "stage2a": {
            "pinn_price": 1.02368,
            "oos": {"pinn": {"price": 1.02489, "std_err": 0.00111}},
            "hedging": {
                "strategies": {
                    "pinn_dvr": {
                        "summary": {
                            "std_bps": 114.9,
                            "std_reduction_pct": 96.4,
                            "cvar_95_bps": 269.9,
                        }
                    }
                }
            },
            "stage_elapsed_sec": 24.5,
        },
        "stage2b": {
            "pinn_price": 1.02367,
            "oos": {"pinn": {"price": 1.02041, "std_err": 0.00114}},
            "stage_elapsed_sec": 28.1,
        },
        "stage3": {
            "unseen_summary": {
                "n_unseen": 5,
                "median_err_bps": 33.7,
                "max_err_bps": 81.9,
            },
            "unseen_policies": [
                {
                    "policy_idx": i,
                    "alpha": 0.012 + 0.003 * i,
                    "g": 0.06 + 0.015 * i,
                    "kappa": 0.10,
                    "x0": 60.0 + 3.0 * i,
                    "rho_sv": -0.70,
                    "pino_dollars": 101.0 + 0.8 * i,
                    "lsm_dollars": 100.8 + 0.8 * i,
                    "err_bps": 20.0 + 5.0 * i,
                }
                for i in range(5)
            ],
            "fair_fee_demo": [
                {"g": 0.06, "x0": 60.0, "fair_alpha_bps": 195.0, "v_at_fair_alpha": 1.0},
                {"g": 0.08, "x0": 65.0, "fair_alpha_bps": 206.4, "v_at_fair_alpha": 1.0},
                {"g": 0.10, "x0": 65.0, "fair_alpha_bps": 222.0, "v_at_fair_alpha": 1.0},
                {"g": 0.12, "x0": 65.0, "fair_alpha_bps": 240.2, "v_at_fair_alpha": 1.0},
                {"g": 0.10, "x0": 72.0, "fair_alpha_bps": 215.0, "v_at_fair_alpha": 1.0},
            ],
            "solvency2": {
                "total_valuations": 10_000_000,
                "scr_metrics": {"var_995": 244266.8},
                "pino_price_only": {"throughput_val_per_sec": 7_216_447.9},
            },
            "stage_elapsed_sec": 40.2,
        },
    }


def _make_synthetic_upgrades(seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    inst_losses = rng.normal(15_000.0, 70_000.0, size=600)
    fwd_losses = rng.normal(22_000.0, 82_000.0, size=600)

    frontier_rows = []
    for tc in (0.0, 5.0, 15.0):
        for freq in (4, 12, 24, 52):
            base_rmse = 260.0 / np.sqrt(freq / 4.0)
            cum_tc = tc * (freq / 12.0) * 1.4
            frontier_rows.append(
                {
                    "tc_bps": tc,
                    "rebal_freq": freq,
                    "pinn_dvr": {
                        "rmse_bps": float(base_rmse + 0.6 * cum_tc),
                        "cum_tc_bps": float(cum_tc),
                    },
                    "pinn_delta": {
                        "rmse_bps": float(base_rmse * 2.1 + 0.5 * cum_tc),
                        "cum_tc_bps": float(cum_tc * 0.85),
                    },
                }
            )

    return {
        "meta": {"mode": "quick", "device": "cpu", "seed": seed},
        "dual": {
            "2d": {
                "label": "2D BS",
                "lb_mean": 1.0210,
                "lb_se": 0.0014,
                "ub_mean": 1.0235,
                "ub_se": 0.0008,
                "point_estimate": 1.0218,
                "fd_oracle": 1.0221,
                "gap_bps": 68.1,
            },
            "4d": {
                "label": "4D Heston+HW",
                "lb_mean": 1.0238,
                "lb_se": 0.0011,
                "ub_mean": 1.0279,
                "ub_se": 0.0010,
                "point_estimate": 1.0249,
                "gap_bps": 82.2,
            },
            "5d": {
                "label": "5D Mortality",
                "lb_mean": 1.0195,
                "lb_se": 0.0012,
                "ub_mean": 1.0245,
                "ub_se": 0.0011,
                "point_estimate": 1.0218,
                "gap_bps": 95.1,
            },
        },
        "extensions": {
            "behavioral_lapse": {
                "strategies": {
                    "static_guaranteed": {"price": 1.0145, "std_err": 0.0010},
                    "naive_lapse": {"price": 1.0172, "std_err": 0.0011},
                    "behavioral_logit": {"price": 1.0206, "std_err": 0.0011},
                    "optimal_qvi": {"price": 1.0249, "std_err": 0.0011},
                },
                "dynamic_lapse_risk_charge_bps": 104.0,
            },
            "product_ladder": {
                "products": {
                    "gmwb": {"price": 1.0221},
                    "ratchet_gmwb": {"price": 1.0468},
                    "glwb": {"price": 1.0595},
                },
                "ratchet_option_value_bps": 247.0,
            },
        },
        "hedging": {
            "frontier": {"rows": frontier_rows},
            "misspecification": {
                "regimes": {
                    "base": {"separate_account": 1760.0, "pinn_delta": 295.0, "pinn_dvr": 115.0},
                    "high_vol_of_vol": {"separate_account": 1910.0, "pinn_delta": 385.0, "pinn_dvr": 148.0},
                    "crash_correlation": {"separate_account": 2120.0, "pinn_delta": 410.0, "pinn_dvr": 162.0},
                    "rate_volatility_shock": {"separate_account": 1840.0, "pinn_delta": 355.0, "pinn_dvr": 136.0},
                }
            },
            "pnl_attribution": {
                "gamma_theta_bps": 14.2,
                "vanna_volga_bps": -5.8,
                "anniversary_jump_bps": -11.4,
                "transaction_cost_bps": -8.6,
                "total_net_pnl_bps": -11.6,
            },
        },
        "solvency2": {
            "streaming": {
                "total_valuations": 500_000_000,
                "throughput_val_per_sec": 7_450_000.0,
                "var_995": float(np.quantile(inst_losses, 0.995)),
                "convergence": [
                    {"n_scenarios": 500, "var_995": 249_000.0, "bootstrap_se": 36_000.0},
                    {"n_scenarios": 2000, "var_995": 245_500.0, "bootstrap_se": 17_800.0},
                    {"n_scenarios": 10000, "var_995": 244_100.0, "bootstrap_se": 7_900.0},
                    {"n_scenarios": 50000, "var_995": 243_800.0, "bootstrap_se": 3_400.0},
                ],
            },
            "forward_1yr": {
                "scr_metrics": {"var_995": float(np.quantile(fwd_losses, 0.995))},
            },
            "attribution": {
                "factors": {
                    "equity": 195_000.0,
                    "vol": 62_000.0,
                    "rates": 48_000.0,
                    "longevity": 29_000.0,
                    "sum_market": 334_000.0,
                    "combined_diversified": 243_800.0,
                },
                "diversification_benefit_pct": 27.0,
            },
            "cohort_tail_risk": {
                "age_edges": [55.0, 60.0, 65.0, 70.0, 75.0],
                "g_edges": [0.05, 0.075, 0.10, 0.125, 0.15],
                "matrix": [
                    [18.2, 22.5, 29.1, 36.4],
                    [20.4, 25.7, 33.0, 41.2],
                    [22.1, 27.9, 36.5, 45.8],
                    [19.5, 24.8, 32.4, 40.1],
                ],
            },
        },
        "s2_inst_losses": inst_losses,
        "s2_1yr_losses": fwd_losses,
    }


class TestVizUpgrades(unittest.TestCase):
    def test_extended_figures_and_zero_mathtext_warnings(self) -> None:
        upgrades = _make_synthetic_upgrades()
        with tempfile.TemporaryDirectory() as tmp:
            fig_dir = Path(tmp) / "figures"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                paths = generate_extended_figures(upgrades, fig_dir)

            bad_warnings = [
                str(w.message)
                for w in caught
                if issubclass(w.category, UserWarning)
                or "mathtext" in str(w.message).lower()
                or "parse" in str(w.message).lower()
            ]
            self.assertEqual(bad_warnings, [], f"Unexpected matplotlib warnings: {bad_warnings}")

            expected_names = [
                "fig5_primal_dual_and_behavior.png",
                "fig6_hedging_frontier_and_attribution.png",
                "fig7_solvency2_deep_dive.png",
            ]
            self.assertEqual([p.name for p in paths], expected_names)
            for p in paths:
                self.assertTrue(p.is_file(), f"Missing generated PNG: {p}")
                self.assertGreater(p.stat().st_size, 1024, f"PNG too small / empty: {p}")

    def test_partial_figure_generation_and_single_dist_fig7(self) -> None:
        upgrades = _make_synthetic_upgrades()
        with tempfile.TemporaryDirectory() as tmp:
            fig_dir = Path(tmp) / "partial"
            only_hedging = {"hedging": upgrades["hedging"]}
            paths = generate_extended_figures(only_hedging, fig_dir)
            self.assertEqual([p.name for p in paths], ["fig6_hedging_frontier_and_attribution.png"])

            # Verify Fig 7 handles single distribution gracefully
            single_s2 = {
                "solvency2": upgrades["solvency2"],
                "s2_inst_losses": upgrades["s2_inst_losses"],
            }
            p7 = plot_fig7_solvency2_deep_dive(single_s2, fig_dir / "fig7_single.png")
            self.assertTrue(p7.is_file() and p7.stat().st_size > 1024)

            # Direct calls to fig5 & fig6 also work cleanly
            p5 = plot_fig5_primal_dual_and_behavior(upgrades, fig_dir / "fig5_direct.png")
            p6 = plot_fig6_hedging_frontier_and_attribution(upgrades, fig_dir / "fig6_direct.png")
            self.assertTrue(p5.is_file() and p5.stat().st_size > 1024)
            self.assertTrue(p6.is_file() and p6.stat().st_size > 1024)

    def test_offline_html_dashboard(self) -> None:
        metrics = _make_synthetic_metrics()
        upgrades = _make_synthetic_upgrades()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fig_dir = tmp_path / "figures"
            generate_extended_figures(upgrades, fig_dir)
            out_html = tmp_path / "dashboard" / "pinnsurance_dashboard.html"

            res_path = build_interactive_dashboard(metrics, upgrades, fig_dir, out_html)
            self.assertTrue(res_path.is_file())
            content = res_path.read_text(encoding="utf-8")

            # Strictly offline: zero external http/https URLs or CDN links
            self.assertNotRegex(content, re.compile(r"https?://", re.IGNORECASE))
            self.assertNotIn("<script src=", content.lower())
            self.assertNotIn("<link ", content.lower())

            # Sober framing, reference definitions and scope
            self.assertNotRegex(content, r"(?i)executive|institutional|production|exact (2D )?FD|breakthrough (figure|<)")
            for phrase in (
                "Focused research prototype and quantitative benchmark",
                "IFRS 17 and market calibration modules are synthetic demonstrations",
                "Error vs Fine-grid 2D FD",
                "Fine-grid 2D FD is a numerical reference, not an exact solution",
                "-0.17 bps at inception vs Richardson",
                "by at most 0.79 bps",
                "10D PINO = 4 states (3 stochastic: W, v, r + piecewise-constant A) + time τ + 4 contract/holder parameters",
                "a sensitivity estimate, not a proven error bound",
            ):
                self.assertIn(phrase, content)

            # Base64 PNG images embedded
            self.assertIn("data:image/png;base64,", content)

            # All 5 required tab labels
            for tab_label in (
                "Overview",
                "Pricing &amp; Dual Bounds",
                "Dynamic Hedging Lab",
                "Solvency II 500M Stress",
                "Actuarial Extensions",
            ):
                self.assertIn(tab_label, content)

            # Interactive explorer slider IDs
            for slider_id in (
                "slider-g",
                "slider-x0",
                "slider-tc",
                "slider-freq",
                "slider-scenarios",
            ):
                self.assertIn(f'id="{slider_id}"', content)

    def test_dashboard_speed_reports_training_and_evaluation(self) -> None:
        metrics, upgrades = _make_synthetic_metrics(), _make_synthetic_upgrades()
        fl_metrics = self._make_synthetic_fltorch_metrics()

        def render() -> str:
            with tempfile.TemporaryDirectory() as tmp:
                path = build_interactive_dashboard(metrics, upgrades, tmp, Path(tmp) / "d.html", fl_metrics)
                return path.read_text(encoding="utf-8")

        # Without timings, training is reported as missing rather than dropped.
        del fl_metrics["pino_v3"]["v2_train_elapsed_sec"]
        page = render()
        self.assertIn("Training N/A + evaluation N/A", page)
        self.assertIn("<td>10D PINO v2</td><td>10,000,000</td><td>N/A</td><td>N/A</td><td>N/A</td>", page)
        self.assertNotIn("the ratio to extrapolated", page)

        metrics["stage3"]["pino_history"] = {"total_elapsed_sec": 200.0}
        metrics["stage3"]["solvency2"].update(
            pino_price_only={"elapsed_sec": 1.25, "throughput_val_per_sec": 8_000_000.0},
            nmc_benchmark={"extrapolated_target_sec": 100_000.0, "target_valuations": 10_000_000,
                           "measured_valuations": 1000, "inner_paths": 500, "throughput_val_per_sec": 100.0},
            speedup_price_only=80_000.0,
            speedup_end_to_end_incl_training=496.9,
        )
        upgrades["solvency2"]["streaming"]["elapsed_sec"] = 50.0
        page = render()
        for token in (
            "Training 200.0 s + evaluation 50.0 s",
            "<td>10D PINO v2</td><td>10,000,000</td><td>200.0</td><td>1.25</td><td>201.2</td><td>8,000,000</td>",
            "<td>500,000,000</td><td>200.0</td><td>50.00</td><td>250.0</td><td>7,450,000</td><td>2,000,000</td>",
            "<td>10D PINO v3</td><td>N/A</td><td>261.4</td><td>1.38</td><td>262.8</td>",
            "Extrapolated from 1,000 valuations (500 inner paths); LSM policy fit not timed",
            "depends on the accuracy budget and on amortization",
            "497x with training and 80,000x for inference alone",
        ):
            self.assertIn(token, page)

    def test_run_upgrades_cli_help_and_plots_dashboard_stages(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        script_path = repo_root / "scripts" / "run_upgrades.py"
        proc = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--mode", "--stages", "--device", "--seed", "--out-dir"):
            self.assertIn(flag, proc.stdout)

        # Verify CPU execution of plots + dashboard stages in a temp directory
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            metrics = _make_synthetic_metrics()
            upgrades = _make_synthetic_upgrades()
            inst = upgrades.pop("s2_inst_losses")
            fwd = upgrades.pop("s2_1yr_losses")
            (out_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            (out_dir / "upgrades_metrics.json").write_text(json.dumps(upgrades), encoding="utf-8")
            np.savez_compressed(out_dir / "upgrades_plot_data.npz", s2_inst_losses=inst, s2_1yr_losses=fwd)

            run_proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--mode",
                    "quick",
                    "--stages",
                    "plots",
                    "dashboard",
                    "--device",
                    "cpu",
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run_proc.returncode, 0, msg=run_proc.stderr + "\n" + run_proc.stdout)
            self.assertTrue((out_dir / "figures" / "fig5_primal_dual_and_behavior.png").is_file())
            self.assertTrue((out_dir / "figures" / "fig6_hedging_frontier_and_attribution.png").is_file())
            self.assertTrue((out_dir / "figures" / "fig7_solvency2_deep_dive.png").is_file())
            self.assertTrue((out_dir / "dashboard" / "pinnsurance_dashboard.html").is_file())
            self.assertTrue((out_dir / "tables" / "upgrades_summary.md").is_file())

    def _make_synthetic_fltorch_metrics(self) -> dict:
        w_slice = np.linspace(0.0, 3.0, 61, dtype=np.float64)
        return {
            "meta": {"mode": "quick", "device": "cpu", "seed": 2026},
            "pinn2d": {
                "fd_price": 1.02212,
                "pinn_price": 1.02209,
                "pinn_vs_fd_bps": 0.3,
                "surface_err_median_bps": 0.4,
                "surface_err_mean_bps": 0.6,
                "surface_err_max_bps": 2.1,
                "pinn_history": {
                    "total_elapsed_sec": 18.4,
                    "price_at_inception": 1.02209,
                    "max_pde_rmse": 8.5e-5,
                    "max_term_rmse": 4.2e-5,
                    "mean_pde_rmse": 4.1e-5,
                    "mean_term_rmse": 2.3e-5,
                    "n_periods": 10,
                },
                "oos": {"pinn": {"price": 1.02218, "std_err": 0.00141}},
                "stage_elapsed_sec": 22.1,
            },
            "pinn4d": {
                "pinn_price": 1.02472,
                "pinn_history": {
                    "total_elapsed_sec": 44.2,
                    "price_at_inception": 1.02472,
                    "max_pde_rmse": 1.9e-4,
                    "max_term_rmse": 9.1e-5,
                    "mean_pde_rmse": 1.1e-4,
                    "mean_term_rmse": 5.4e-5,
                    "n_periods": 10,
                },
                "oos": {"pinn": {"price": 1.02505, "std_err": 0.00109}},
                "stage_elapsed_sec": 51.3,
            },
            "pinn5d": {
                "pinn_price": 1.02115,
                "pinn_history": {
                    "total_elapsed_sec": 52.8,
                    "price_at_inception": 1.02115,
                    "max_pde_rmse": 2.6e-4,
                    "max_term_rmse": 1.2e-4,
                    "mean_pde_rmse": 1.5e-4,
                    "mean_term_rmse": 7.0e-5,
                    "n_periods": 10,
                },
                "oos": {"pinn": {"price": 1.02095, "std_err": 0.00112}},
                "stage_elapsed_sec": 58.6,
            },
            "dual_fl": {
                "2d": {
                    "label": "2D BS (fltorch)",
                    "lb_mean": 1.02218,
                    "lb_se": 0.00141,
                    "ub_mean": 1.02262,
                    "ub_se": 0.00052,
                    "point_estimate": 1.02209,
                    "fd_oracle": 1.02212,
                    "gap_bps": 42.2,
                },
                "4d": {
                    "label": "4D Heston+HW (fltorch)",
                    "lb_mean": 1.02505,
                    "lb_se": 0.00109,
                    "ub_mean": 1.02680,
                    "ub_se": 0.00075,
                    "point_estimate": 1.02472,
                    "gap_bps": 53.6,
                },
                "5d": {
                    "label": "5D Mortality (fltorch)",
                    "lb_mean": 1.02095,
                    "lb_se": 0.00112,
                    "ub_mean": 1.02310,
                    "ub_se": 0.00084,
                    "point_estimate": 1.02115,
                    "gap_bps": 59.9,
                },
                "stage_elapsed_sec": 35.0,
            },
            "pino_v3": {
                "pino_history": {
                    "total_elapsed_sec": 261.4,
                    "price_at_inception": None,
                    "max_pde_rmse": 7.4e-4,
                    "max_term_rmse": 3.5e-4,
                    "mean_pde_rmse": 4.9e-4,
                    "mean_term_rmse": 2.2e-4,
                    "n_periods": 10,
                },
                "unseen_summary": {
                    "n_unseen": 20,
                    "median_err_bps": 14.8,
                    "mean_err_bps": 17.6,
                    "mean_signed_err_bps": 3.2,
                    "max_err_bps": 41.5,
                },
                "v2_ref": {
                    "n_unseen": 20,
                    "median_err_bps": 30.6,
                    "mean_err_bps": 36.4,
                    "mean_signed_err_bps": 28.9,
                    "max_err_bps": 99.5,
                },
                "v2_train_elapsed_sec": 229.9,
                "solvency2": {
                    "elapsed_sec": 1.38,
                    "throughput_val_per_sec": 7_246_376.8,
                    "scr_metrics": {"var_995": 243812.5},
                },
                "stage_elapsed_sec": 290.5,
            },
            "ratchet4d": {
                "mortality_age_x0": 65.0,
                "ratchet_cap": 2.0,
                "fd_2d_plain_price": 1.01820,
                "fd_2d_ratchet_price": 1.04290,
                "fd_2d_ratchet_option_value_bps": 247.0,
                "fl_2d_ratchet_price": 1.04284,
                "fl_2d_ratchet_vs_fd_bps": 0.6,
                "fl_4d_plain_price": 1.02140,
                "fl_4d_plain_oos": {"price": 1.02125, "std_err": 0.00120},
                "fl_4d_ratchet_price": 1.04890,
                "fl_4d_ratchet_oos": {"price": 1.04860, "std_err": 0.00135},
                "ratchet_option_value_4d_pinn_bps": 275.0,
                "ratchet_option_value_4d_oos_bps": 273.5,
                "value_slices": {
                    "w": w_slice.tolist(),
                    "plain_4d": (1.0 + 0.35 * w_slice).tolist(),
                    "ratchet_4d": (1.03 + 0.37 * w_slice).tolist(),
                    "ratchet_2d_fd": (1.025 + 0.365 * w_slice).tolist(),
                },
                "stage_elapsed_sec": 88.2,
            },
        }

    def test_fltorch_dashboard_tab_and_fig8_embedding(self) -> None:
        import matplotlib.pyplot as plt
        import pinnsurance.viz.plots_extended as plots_ext

        metrics = _make_synthetic_metrics()
        upgrades = _make_synthetic_upgrades()
        fl_metrics = self._make_synthetic_fltorch_metrics()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fig_dir = tmp_path / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            fig8_path = fig_dir / "fig8_fltorch_breakthrough.png"

            if hasattr(plots_ext, "plot_fig8_fltorch_breakthrough"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    out_p8 = plots_ext.plot_fig8_fltorch_breakthrough(
                        fl_metrics,
                        base_metrics=metrics,
                        upgrades_metrics=upgrades,
                        out_path=fig8_path,
                    )
                bad_warnings = [
                    str(w.message)
                    for w in caught
                    if issubclass(w.category, UserWarning)
                    or "mathtext" in str(w.message).lower()
                    or "parse" in str(w.message).lower()
                ]
                self.assertEqual(bad_warnings, [], f"Unexpected Fig 8 warnings: {bad_warnings}")
                self.assertTrue(Path(out_p8).is_file())
                self.assertGreater(Path(out_p8).stat().st_size, 1024)
            else:
                fig, ax = plt.subplots(figsize=(4, 2))
                ax.plot([0, 1], [1.0, 1.05])
                fig.savefig(fig8_path, dpi=100)
                plt.close(fig)

            out_html = tmp_path / "dashboard" / "pinnsurance_dashboard.html"
            res_path = build_interactive_dashboard(
                metrics, upgrades, fig_dir, out_html, fltorch_metrics=fl_metrics
            )
            self.assertTrue(res_path.is_file())
            content = res_path.read_text(encoding="utf-8")

            # Strictly offline: zero external URLs or CDN tags
            self.assertNotRegex(content, re.compile(r"https?://", re.IGNORECASE))
            self.assertNotIn("<script src=", content.lower())
            self.assertNotIn("<link ", content.lower())

            # 6th tab button and panel present
            self.assertIn("fltorch 2nd-Order LM", content)
            self.assertIn('id="tab-fltorch"', content)

            # All 4 fltorch tables and synthetic headline metrics rendered
            for expected_token in (
                'id="tbl-fl-h2h"',
                'id="tbl-fl-dual"',
                'id="tbl-fl-pino"',
                'id="tbl-fl-ratchet"',
                "fltorch FP64 LM",
                "1.02209",
                "4.10e-05",
                "FiLM-PINO v3 (fltorch LM Polish)",
                "14.8",
                "4D Heston+HW Ratchet GMWB (fltorch LM)",
                "+275.0 bps",
                "fig8_fltorch_breakthrough.png",
            ):
                self.assertIn(expected_token, content)

            # Fig 8 embedded as base64 inside the fltorch tab panel
            fl_section = content.split('id="tab-fltorch"', 1)[1]
            self.assertIn("data:image/png;base64,", fl_section)
            self.assertNotIn("fig-missing", fl_section)

            # Backwards-compatible 4-arg call also renders cleanly
            out_4arg = tmp_path / "dashboard" / "dash_4arg.html"
            res_4arg = build_interactive_dashboard(metrics, upgrades, fig_dir, out_4arg)
            self.assertTrue(res_4arg.is_file())
            self.assertIn("fltorch 2nd-Order LM", res_4arg.read_text(encoding="utf-8"))

    def test_structural_validation_pass(self) -> None:
        fl = self._make_synthetic_fltorch_metrics()
        fl["ratchet4d"]["ratchet_dominance"] = {"n_grid": 2196, "n_violations": 0}
        record = {"passed_all_gates": True, "passed_all_gates_99pct": True,
                  "summary": {g: {"n_violations": 0} for g in ("delta", "gamma", "va")}}
        fl["sr26_2_multi_period"] = {"models": {"4d": {"shape_convex": record}}}
        with tempfile.TemporaryDirectory() as tmp:
            page = build_interactive_dashboard(
                _make_synthetic_metrics(), _make_synthetic_upgrades(), Path(tmp), Path(tmp) / "index.html", fl
            ).read_text(encoding="utf-8")
        self.assertIn("0/2196 grid points below zero (PASS)", page)
        self.assertIn("<td>shape_convex</td><td>0</td><td>0</td><td>0</td><td>PASS</td><td>PASS</td>", page)

    def test_fltorch_dashboard_honest_pino_and_multi_seed_ratchet(self) -> None:
        metrics = _make_synthetic_metrics()
        fl_metrics = self._make_synthetic_fltorch_metrics()

        def rows(signed: list[float]) -> list[dict]:
            return [
                {"policy_idx": i, "pino_norm": 1.0 + 1e-4 * e, "lsm_norm": 1.0, "lsm_se_norm": 0.001}
                for i, e in enumerate(signed)
            ]

        metrics["stage3"]["unseen_policies"] = rows([10.0, 20.0, 30.0, 40.0, 50.0])
        fl_metrics["pino_v3"]["unseen_policies"] = rows([-25.0, 10.0, -30.0, 35.0, 60.0])
        r4d = fl_metrics["ratchet4d"]
        r4d["fl_4d_fd_policy_oos"] = {"price": 1.04911, "std_err": 0.00077}
        r4d["ratchet_option_value_4d_fd_oos_bps"] = 278.6

        with tempfile.TemporaryDirectory() as tmp:
            def section(name: str) -> str:
                path = build_interactive_dashboard(
                    metrics, _make_synthetic_upgrades(), Path(tmp), Path(tmp) / name, fltorch_metrics=fl_metrics
                )
                return path.read_text(encoding="utf-8").split('id="tab-fltorch"', 1)[1]

            single = section("single.html")
            r4d["multi_seed_summary"] = {
                "n_seeds": 3,
                "fl_4d_ratchet_price": {"mean": 1.0489, "std": 0.0012, "min": 1.0477, "max": 1.0501},
                "ratchet_option_value_4d_pinn_bps": {"mean": 275.0, "std": 12.3, "min": 262.7, "max": 287.3},
            }
            multi = section("multi.html")

        for token in (
            "RMSE (bps)",
            "Signed Std (bps)",
            "&lt; LSM - 2 SE",
            "statistically indistinguishable from v2",
            "1.04911 +/- 0.00077",
            "+278.6 bps",
        ):
            self.assertIn(token, single)
        self.assertNotIn("mean ± std", single)
        self.assertIn("1.04890 ± 0.00120", multi)
        self.assertIn("+275.0 ± 12.3 bps", multi)
        self.assertIn("mean ± std over 3 seeds", multi)

    def test_run_fltorch_benchmarks_cli_help_and_dashboard_stage(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        script_path = repo_root / "scripts" / "run_fltorch_benchmarks.py"
        self.assertTrue(script_path.is_file(), f"Missing script: {script_path}")

        proc = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for token in (
            "--mode",
            "--stages",
            "--device",
            "--seed",
            "--out-dir",
            "--force-overwrite",
            "--ratchet-seeds",
            "--pinn-w-no-arb",
            "--pinn-n-no-arb",
            "--pinn-n-rad-passes",
            "--pinn-inception-frac",
            "--allow-stale-lb",
            "--pino-refresh-certs",
            "--pino-cert-n",
            "--pino-cert-outer",
            "--pino-cert-primal",
            "pinn2d",
            "pinn4d",
            "pinn5d",
            "dual_fl",
            "pino_v3",
            "ratchet4d",
            "plots",
            "dashboard",
        ):
            self.assertIn(token, proc.stdout)

        # Verify CPU execution of the dashboard stage + summary writer in a temp directory
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            metrics = _make_synthetic_metrics()
            upgrades = _make_synthetic_upgrades()
            upgrades.pop("s2_inst_losses", None)
            upgrades.pop("s2_1yr_losses", None)
            fl_metrics = self._make_synthetic_fltorch_metrics()

            (out_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            (out_dir / "upgrades_metrics.json").write_text(json.dumps(upgrades), encoding="utf-8")
            (out_dir / "fltorch_metrics.json").write_text(json.dumps(fl_metrics), encoding="utf-8")

            run_proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--mode",
                    "quick",
                    "--stages",
                    "dashboard",
                    "--device",
                    "cpu",
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run_proc.returncode, 0, msg=run_proc.stderr + "\n" + run_proc.stdout)
            dash_html = out_dir / "dashboard" / "pinnsurance_dashboard.html"
            summary_md = out_dir / "tables" / "fltorch_summary.md"
            self.assertTrue(dash_html.is_file())
            self.assertTrue(summary_md.is_file())
            self.assertIn("fltorch 2nd-Order LM", dash_html.read_text(encoding="utf-8"))
            self.assertIn("FiLM-PINO v3", summary_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

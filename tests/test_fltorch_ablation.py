"""CPU unit tests for pinnsurance.benchmarks.fltorch_ablation."""

from __future__ import annotations

import json
import math
import unittest

from pathlib import Path
import tempfile
from unittest import mock

import fltorch as fl
import torch

from pinnsurance.benchmarks.fltorch_ablation import (
    ARCHITECTURES,
    AblationConfig,
    build_ablation_model,
    count_parameters,
    default_ablation_configs,
    format_ablation_markdown,
    format_fd_convergence_markdown,
    format_pinn_convergence_markdown,
    run_2d_fd_grid_convergence,
    run_2d_fd_sensitivity,
    run_fltorch_ablation,
    run_pinn_convergence_study,
)


class TestFltorchAblationArchitectures(unittest.TestCase):
    """Verify all 4 fltorch architectures build cleanly with exact shapes and param counts."""

    def test_all_architectures_shapes_and_forward_operator(self) -> None:
        n_pts = 17
        x = torch.rand(n_pts, 3, dtype=torch.float64)
        A = 0.04 * (x[:, 1:2] ** 2)
        drift = 0.015 * x[:, 1:2]

        for arch in ARCHITECTURES:
            with self.subTest(arch=arch):
                model = build_ablation_model(
                    arch,
                    width=12,
                    depth=2,
                    activation="silu",
                    fourier_features=8,
                    seed=123,
                ).double()
                n_params = count_parameters(model)
                self.assertGreater(n_params, 0)

                y = model(x)
                self.assertEqual(tuple(y.shape), (n_pts, 1))
                self.assertTrue(torch.isfinite(y).all().item())

                out = fl.forward_operator(model, x, A=A, drift=drift, dims=[1], grad=True)
                self.assertEqual(tuple(out.value.shape), (n_pts, 1))
                self.assertEqual(tuple(out.lap.shape), (n_pts, 1))
                self.assertIsNotNone(out.grad)
                self.assertEqual(tuple(out.grad.shape), (n_pts, 1, 3))
                self.assertTrue(torch.isfinite(out.value).all().item())
                self.assertTrue(torch.isfinite(out.lap).all().item())
                self.assertTrue(torch.isfinite(out.grad).all().item())

    def test_invalid_arch_and_mode_raise(self) -> None:
        with self.assertRaises(ValueError):
            build_ablation_model("unknown_arch")
        with self.assertRaises(ValueError):
            default_ablation_configs("invalid_mode")
        with self.assertRaises(ValueError):
            run_fltorch_ablation(mode="invalid_mode", device="cpu")


class TestFltorchAblationBenchmark(unittest.TestCase):
    """Verify full quick CPU ablation across all core architectures and LM solver modes."""

    def test_run_all_core_configs_and_markdown(self) -> None:
        core_names = [
            "mlp",
            "modified_mlp",
            "rwf_mlp",
            "fourier_mlp",
            "lm_auto",
            "lm_exact",
            "lm_woodbury",
            "lm_cg_kfac",
            "lm_cg_nystrom",
            "lm_geodesic",
            "lm_ntk_balance",
        ]
        defaults = {cfg.name: cfg for cfg in default_ablation_configs("quick")}
        tiny_configs = [
            AblationConfig(
                name=defaults[name].name,
                arch=defaults[name].arch,
                solver=defaults[name].solver,
                precond=defaults[name].precond,
                geodesic=defaults[name].geodesic,
                ntk_balanced=defaults[name].ntk_balanced,
                width=12 if name != "lm_exact" else 10,
                depth=2,
                activation=defaults[name].activation,
                max_steps=4,
                cg_max_iters=12,
                cg_nystrom_rank=12,
                ntk_refresh_every=2,
                fourier_features=8,
            )
            for name in core_names
        ]

        report = run_fltorch_ablation(
            mode="quick",
            device="cpu",
            seed=2026,
            configs=tiny_configs,
        )

        # JSON serializability
        serialized = json.dumps(report)
        self.assertIsInstance(serialized, str)

        self.assertEqual(report["mode"], "quick")
        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["seed"], 2026)
        self.assertGreater(report["total_runtime_s"], 0.0)
        self.assertIn(report["best_by_median_bps"], core_names)
        self.assertIn(report["best_by_speed"], core_names)

        # FD reference sanity checks
        fd_ref = report["fd_reference"]
        self.assertLess(fd_ref["w0_ode_err_bps"], 1.0)
        self.assertLess(fd_ref["fd_term_max_err_bps"], 1e-9)

        results = report["results"]
        self.assertEqual(len(results), len(core_names))

        required_fields = (
            "name",
            "arch",
            "solver",
            "precond",
            "geodesic",
            "ntk_balanced",
            "n_params",
            "steps",
            "runtime_s",
            "ms_per_step",
            "final_loss",
            "pde_loss",
            "term_loss",
            "bc_loss",
            "fd_median_bps",
            "fd_mean_abs_bps",
            "fd_max_abs_bps",
            "fd_rmse_bps",
            "inception_slice_err_bps",
            "peak_mem_mb",
            "status",
        )
        for rec in results:
            with self.subTest(config=rec["name"]):
                for field in required_fields:
                    self.assertIn(field, rec)
                self.assertEqual(rec["status"], "ok", msg=f"Failed {rec['name']}: {rec.get('error_msg')}")
                self.assertEqual(rec["steps"], 4)
                self.assertGreater(rec["n_params"], 0)
                self.assertGreater(rec["runtime_s"], 0.0)
                self.assertGreater(rec["ms_per_step"], 0.0)
                for metric in (
                    "final_loss",
                    "pde_loss",
                    "term_loss",
                    "bc_loss",
                    "fd_median_bps",
                    "fd_mean_abs_bps",
                    "fd_max_abs_bps",
                    "fd_rmse_bps",
                    "inception_slice_err_bps",
                ):
                    self.assertTrue(
                        math.isfinite(rec[metric]),
                        msg=f"{rec['name']} has non-finite {metric}={rec[metric]}",
                    )

        # Markdown formatting checks: contains every run name and is sorted by fd_median_bps
        md = format_ablation_markdown(report)
        self.assertIn("| Run |", md)
        for name in core_names:
            self.assertIn(f"| {name} |", md)

        table_rows = [
            line
            for line in md.splitlines()
            if line.startswith("| ")
            and not line.startswith("| Run |")
            and not line.startswith("| :---")
        ]
        self.assertEqual(len(table_rows), len(core_names))
        parsed_medians = [float(row.split("|")[12].strip()) for row in table_rows]
        self.assertEqual(parsed_medians, sorted(parsed_medians))


class TestConvergenceStudies(unittest.TestCase):
    def test_grid_convergence(self) -> None:
        ref = (81, 21, 20)
        report = run_2d_fd_grid_convergence(
            grids=((161, 41, 40), (41, 11, 10), ref), reference_grid=ref,
        )
        json.dumps(report, allow_nan=False)
        coarse, middle, fine = report["grids"]
        self.assertIsNone(coarse["step_diff_bps"])
        self.assertEqual(report["finest_grid"], [161, 41, 40])
        self.assertAlmostEqual(
            report["observed_order"], math.log2(middle["step_diff_bps"] / fine["step_diff_bps"])
        )
        self.assertEqual(report["eval_shape"], [51, 31])
        diff = fine["inception_price"] - middle["inception_price"]
        self.assertAlmostEqual(fine["step_diff_bps"], 1e4 * diff)
        self.assertAlmostEqual(report["richardson_price"], fine["inception_price"] + diff / 3)
        standard = report["standard_grid"]
        self.assertAlmostEqual(standard["inception_err_vs_finest_bps"], -1e4 * diff)
        self.assertAlmostEqual(standard["inception_err_vs_richardson_bps"], -4e4 * diff / 3)
        for stat in ("median", "mean", "max"):
            value = standard[f"surface_{stat}_err_vs_finest_bps"]
            self.assertGreater(value, 0)
            self.assertLessEqual(value, standard["surface_max_err_vs_finest_bps"])
        md = format_fd_convergence_markdown(report)
        self.assertIn("Fine-grid 2D FD", md)
        self.assertIn("Richardson", md)
        self.assertIn("51×31", md)
        self.assertNotIn("Exact", md)

    def test_five_levels_and_isolated_sensitivity(self) -> None:
        grids = ((21, 6, 5), (41, 11, 10), (81, 21, 20), (161, 41, 40), (241, 61, 60))
        levels = {"n_w": (21, 41), "n_tau": (5, 10), "n_a": (11, 21), "n_gamma": (11, 51)}
        report = run_2d_fd_grid_convergence(
            grids=grids, reference_grid=(41, 11, 10), include_sensitivity=True, sensitivity_levels=levels,
        )
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["n_levels"], 5)
        self.assertEqual(report["finest_grid"], [241, 61, 60])
        self.assertEqual(len(report["observed_orders"]), 5)
        self.assertEqual(report["observed_orders"][:2], [None, None])
        self.assertIsNone(report["observed_orders"][-1])  # the last refinement ratio differs
        self.assertEqual(report["richardson_assumed_order"], 2)
        # G = 0.1 is halfway between nodes for 5 guarantee intervals and on a node for 10 or more.
        offsets = [row["guarantee_kink_offset_cells"] for row in report["grids"]]
        for value, expected in zip(offsets, (0.5, 0.0, 0.0, 0.0, 0.0)):
            self.assertAlmostEqual(value, expected)

        base_price = report["grids"][1]["inception_price"]
        studies = report["sensitivity"]["studies"]
        self.assertEqual(set(studies), set(levels))
        for name, i in (("n_w", 1), ("n_tau", 1), ("n_a", 0)):
            # The level equal to the base grid reproduces its price, so only one parameter moves.
            self.assertAlmostEqual(studies[name]["inception_prices"][i], base_price, places=14)
        for study in studies.values():
            self.assertEqual(study["diff_vs_finest_bps"][-1], 0.0)
        # A nested action set can only raise the value of every impulse.
        self.assertGreaterEqual(studies["n_gamma"]["last_step_bps"], -1e-6)

        md = format_fd_convergence_markdown(report)
        self.assertIn("2nd-order Richardson sensitivity (not a proven error bound)", md)
        self.assertIn("pre-asymptotic", md)
        self.assertIn("kink-alignment", md)
        self.assertIn("| Withdrawal actions `n_gamma` | 11, 51 |", md)
        with self.assertRaises(ValueError):
            run_2d_fd_sensitivity(levels={"n_x": (1, 2)})
        with self.assertRaises(ValueError):
            run_2d_fd_sensitivity(levels={"n_w": (41, 41)})

    def test_default_study_has_five_levels(self) -> None:
        import inspect

        grids = inspect.signature(run_2d_fd_grid_convergence).parameters["grids"].default
        self.assertEqual(len(grids), 5)
        self.assertIn((161, 51, 40), grids)

    def test_threefold_refinement(self) -> None:
        ref = (11, 6, 3)
        report = run_2d_fd_grid_convergence(grids=(ref, (31, 16, 9)), reference_grid=ref)
        coarse, fine = (row["inception_price"] for row in report["grids"])
        self.assertAlmostEqual(report["richardson_price"], fine + (fine - coarse) / 8)
        self.assertIsNone(report["observed_order"])

    def test_quick_pinn_convergence(self) -> None:
        report = run_pinn_convergence_study(mode="quick", device="cpu")
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["n_periods"], 2)
        self.assertEqual(report["maturity"], 2.0)
        low, high = report["results"]
        for row, n in ((low, 64), (high, 128)):
            self.assertEqual(row["n_pde"], n)
            self.assertEqual(row["rows"], n + 128 + 4 * 64)
            self.assertEqual(row["steps_by_period"], [row["steps"], 0])
            for key in (
                "steps", "n_params", "pde_rmse", "term_rmse", "inception_err_bps",
                "surface_median_bps", "surface_mean_bps", "surface_max_bps", "train_sec",
            ):
                self.assertGreater(row[key], 0, key)
        for key in ("pde_rmse", "surface_median_bps", "surface_max_bps", "inception_err_bps"):
            self.assertAlmostEqual(report["slopes"]["slope_" + key], math.log2(high[key] / low[key]))
        md = format_pinn_convergence_markdown(report)
        self.assertIn("2 periods", md)
        self.assertIn("OLS slopes", md)
        self.assertIn("| 64 |", md)
        self.assertIn("| 128 |", md)

    def test_invalid_inputs(self) -> None:
        ref = (21, 11, 5)
        for grids in ((ref,), (ref, ref), (ref, (41, 21, 0)), (ref, (41, 6, 10))):
            with self.subTest(grids=grids), self.assertRaises(ValueError):
                run_2d_fd_grid_convergence(grids=grids, reference_grid=ref)
        with self.assertRaises(ValueError):
            run_2d_fd_grid_convergence(eval_n_w=0)
        with self.assertRaises(ValueError):
            run_2d_fd_grid_convergence(reference_grid=ref)
        for kwargs in (
            {"mode": "unknown"}, {"n_periods": 1}, {"hidden_dim": 0},
            {"levels": ()}, {"levels": ((32, 1, 1), (64, 0, 1))},
            {"levels": ((32, 1, 1), (32, 2, 2))},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_pinn_convergence_study(device="cpu", **kwargs)


class TestPolishTestSplit(unittest.TestCase):
    """The untouched test pool of the PINO polish is evaluated twice and never selects anything."""

    def _polish(self, **kwargs):
        from pinnsurance.models.pino_policy_polish import polish_pino_on_policy_trajectories
        from pinnsurance.models.pino_v4 import FLParametricPINO
        from pinnsurance.specs import GMWBContract

        torch.manual_seed(5)
        model = FLParametricPINO(GMWBContract(maturity=2.0, n_periods=2), hidden_dim=6, num_layers=2, device="cpu")
        report = polish_pino_on_policy_trajectories(
            model, n_paths=16, polish_steps=2, n_pde=24, n_term=16, n_bc=4, n_gamma=9, **kwargs
        )
        return model, report

    def test_metrics_and_independence(self) -> None:
        from pinnsurance.models import pino_policy_polish as polish

        seeds = []
        sample = polish.sample_on_policy_trajectories

        def record(model, n_paths, *, seed, **kwargs):
            seeds.append((n_paths, seed))
            return sample(model, n_paths, seed=seed, **kwargs)

        with mock.patch.object(polish, "sample_on_policy_trajectories", record):
            first, small = self._polish(n_test_paths=32)
        self.assertEqual(seeds, [(16, 2026), (16, 2027), (32, 2026 + 99_991)])
        for row in small["periods"].values():
            for key in ("pre_test_loss", "post_test_loss", "test_loss_ratio", "pre_test_pde_rmse", "post_test_pde_rmse"):
                self.assertTrue(math.isfinite(row[key]), key)
            self.assertAlmostEqual(row["test_loss_ratio"], row["post_test_loss"] / row["pre_test_loss"])
            self.assertNotEqual(row["pre_test_loss"], row["before_loss"])

        # Another test pool changes the test metrics, but neither the training nor the selection.
        second, large = self._polish(n_test_paths=64)
        for a, b in zip(first.period_nets.parameters(), second.period_nets.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for k, row in small["periods"].items():
            self.assertEqual(row["after_loss"], large["periods"][k]["after_loss"])
            self.assertNotEqual(row["pre_test_loss"], large["periods"][k]["pre_test_loss"])

    def test_default_test_paths_scale_with_small_runs(self) -> None:
        _, report = self._polish()
        self.assertEqual(report["n_test_paths"], 8 * 16)
        self.assertEqual(report["test_seed"], 2026 + 99_991)


class TestRunnerProvenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import sys

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import run_upgrades
        import run_v3_modules

        cls.upgrades, cls.v3 = run_upgrades, run_v3_modules

    def test_manifest_and_hash(self) -> None:
        from pinnsurance.benchmarks.fltorch_ablation import build_run_manifest

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.pt"
            path.write_bytes(b"abc")
            manifest = build_run_manifest(["--x"], "cpu", [path, Path(tmp) / "missing.pt"])
        json.dumps(manifest)
        self.assertEqual(list(manifest["checkpoints_sha256"]), ["a.pt"])
        self.assertEqual(manifest["checkpoints_sha256"]["a.pt"][:8], "ba7816bf")
        self.assertEqual(manifest["argv"], ["--x"])
        self.assertEqual(manifest["fltorch"], fl.__version__)

    def test_upgrades_dual_uses_nested_mc_and_the_oracles_own_policy(self) -> None:
        from pinnsurance.solvers import dual_bounds, lsm

        calls, policies = [], []

        def bound(**kwargs):
            calls.append(kwargs)
            return {"upper_bound": 1.03, "std_err": 1e-3, "method_used": kwargs["method"], "n_inner": kwargs["n_inner"]}

        def oos(policy_fn, **kwargs):
            policies.append(policy_fn)
            return {"price": 1.01 + 0.001 * len(policies), "std_err": 1e-3}

        stored = {"oos": {"pinn": {"price": 1.0, "std_err": 1e-3}}}
        base = {"stage1": stored, "stage2a": stored, "stage2b": stored}
        pinn = mock.Mock(price_at_inception=lambda: 1.02)
        preset = self.upgrades.UPGRADE_PRESETS["quick"]
        with mock.patch.object(dual_bounds, "compute_dual_upper_bound", bound), \
                mock.patch.object(lsm, "evaluate_policy_oos", oos), \
                mock.patch.object(self.upgrades, "_load_or_fit_qvipinn", return_value=pinn):
            res = self.upgrades.run_stage_dual(preset, "quick", torch.device("cpu"), 1, Path("unused"), base)
        self.assertEqual([c["method"] for c in calls], ["nested_mc"] * 4)
        for key in ("2d", "2d_fd_oracle", "4d", "5d"):
            self.assertEqual(res[key]["method_used"], "nested_mc")
            self.assertEqual(res[key]["n_inner"], preset["dual"]["n_inner"])
        # Only the FD row needs a new simulation, and it uses the FD policy.
        (policy,) = policies
        self.assertEqual(type(policy.__self__).__name__, "FD2DSolver")
        self.assertAlmostEqual(res["2d_fd_oracle"]["lb_mean"], 1.011)
        self.assertEqual(res["2d"]["lb_mean"], 1.0)

    def test_v3_quick_mode_refuses_standard_results(self) -> None:
        import contextlib
        import io

        parse = self.v3.build_parser().parse_args
        repo = Path(self.v3.__file__).resolve().parents[1]
        self.assertEqual(self.v3._resolve_dirs(parse([]))[0], Path("results"))
        self.assertEqual(self.v3._resolve_dirs(parse(["--ablation-mode", "quick"]))[0], Path("results_quick"))
        for target in ("results", str(repo / "results")):
            args = ["--ablation-mode", "quick", "--out-dir", target]
            with self.assertRaises(ValueError):
                self.v3._resolve_dirs(parse(args))
            self.assertEqual(self.v3._resolve_dirs(parse([*args, "--force-overwrite"]))[0], Path(target))
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self.v3.main(["--ablation-mode", "quick", "--out-dir", "results"])
        self.assertIn("--force-overwrite", err.getvalue())

    def test_parity_twin_keeps_the_yield(self) -> None:
        for params in self.v3._parity_regimes(self.v3.HestonHWParams()).values():
            for maturity in (0.5, 5.0):
                twin = self.v3._deterministic_rate_twin(params, maturity)
                self.assertEqual(twin.sigma_r, 0.0)
                self.assertAlmostEqual(
                    self.v3._zero_yield(twin, maturity), self.v3._zero_yield(params, maturity), places=13
                )
        self.assertEqual(self.v3._SIZES["standard"]["parity_regimes"], 5)
        self.assertEqual(len(self.v3._SIZES["standard"]["parity_maturities"]) * self.v3._SIZES["standard"]["parity_strikes"], 35)

    def test_mean_hazard_view_matches_the_cir_mean(self) -> None:
        from pinnsurance.specs import DomainBounds, GMWBContract, MortalityParams, gompertz_mortality
        import numpy as np

        mort = MortalityParams()
        model = mock.Mock(contract=GMWBContract(), mortality_params=mort, bounds=DomainBounds())
        view = self.v3._MeanHazardView(model)
        t = np.linspace(0.0, 10.0, 20_001)
        mean = view.mean_hazard(t)
        self.assertAlmostEqual(float(mean[0]), mort.mu0)
        # d E[mu] / dt = kappa (theta(t) - E[mu])
        residual = np.gradient(mean, t)[1:-1] - mort.kappa_mu * (mort.theta_mu(t) - mean)[1:-1]
        self.assertLess(np.abs(residual).max(), 1e-8)
        self.assertAlmostEqual(
            np.trapezoid(mean, t), np.trapezoid(gompertz_mortality(t, view.mortality_age_x0), t), places=7
        )



if __name__ == "__main__":
    unittest.main()

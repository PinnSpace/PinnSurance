"""CPU unit tests for pinnsurance.benchmarks.fltorch_ablation."""

from __future__ import annotations

import json
import math
import unittest

import fltorch as fl
import torch

from pinnsurance.benchmarks.fltorch_ablation import (
    ARCHITECTURES,
    AblationConfig,
    build_ablation_model,
    count_parameters,
    default_ablation_configs,
    format_ablation_markdown,
    run_fltorch_ablation,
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


if __name__ == "__main__":
    unittest.main()

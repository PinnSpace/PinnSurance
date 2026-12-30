"""Unit tests for GPU path simulator, Control-Randomized LSM, and Nested MC pricer."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from pinnsurance.sim.paths import evolve_wealth_from_index, simulate_one_period, simulate_paths
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.solvers.lsm import (
    _cross_fit_controls,
    _martingale_increment,
    ControlRandomizedLSM,
    build_basis,
    evaluate_policy_oos,
    static_guaranteed_policy_fn,
)
from pinnsurance.solvers.nested_mc import NestedMCPricer
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    get_device,
    price_error_bps,
)


class TestMCBaselines(unittest.TestCase):
    # A single 40k-path CPU draw has SE comparable to the 15-20 bp limits.
    # Pool independent batches to preserve those limits and bound peak memory.
    conservation_batches = 8

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = get_device(prefer_cuda=True)

    def test_2d_bs_martingale_property(self) -> None:
        contract = GMWBContract()
        bs = BlackScholesParams()
        estimates = []
        for batch in range(self.conservation_batches):
            sim = simulate_paths(
                dim=2,
                n_paths=40_000,
                contract=contract,
                params=bs,
                substeps_per_year=24,
                antithetic=True,
                seed=2026 + batch,
                device=self.device,
            )
            w_t = sim["w_end"][-1].to(dtype=torch.float64)
            disc = sim["cum_discount_survival"][-1].to(dtype=torch.float64)
            estimates.append(float((disc * w_t).mean().item()))
            self.assertEqual(float(sim["death_pv"].abs().max().item()), 0.0)
            del sim
        est = sum(estimates) / len(estimates)
        exact = contract.w0 * math.exp(-contract.fee_rate * contract.maturity)
        err_bps = price_error_bps(est, exact)
        self.assertLess(err_bps, 15.0, f"2D BS martingale error {err_bps:.2f} bps >= 15 bps")

    def test_4d_heston_hw_martingale_property(self) -> None:
        contract = GMWBContract()
        hhw = HestonHWParams()
        estimates = []
        for batch in range(self.conservation_batches):
            sim = simulate_paths(
                dim=4,
                n_paths=40_000,
                contract=contract,
                params=hhw,
                substeps_per_year=24,
                antithetic=True,
                seed=2029 + batch,
                device=self.device,
            )
            w_t = sim["w_end"][-1].to(dtype=torch.float64)
            disc = torch.exp(-sim["int_r"].sum(dim=0).to(dtype=torch.float64))
            estimates.append(float((disc * w_t).mean().item()))
            del sim
        est = sum(estimates) / len(estimates)
        exact = contract.w0 * math.exp(-contract.fee_rate * contract.maturity)
        err_bps = price_error_bps(est, exact)
        self.assertLess(err_bps, 20.0, f"4D Heston+HW martingale error {err_bps:.2f} bps >= 20 bps")

    def test_5d_mortality_conservation_and_nonnegativity(self) -> None:
        contract = GMWBContract(fee_rate=0.0)
        hhw = HestonHWParams()
        mort = MortalityParams()
        estimates = []
        for batch in range(self.conservation_batches):
            sim = simulate_paths(
                dim=5,
                n_paths=40_000,
                contract=contract,
                params=hhw,
                mortality_params=mort,
                substeps_per_year=24,
                antithetic=True,
                seed=2028 + batch,
                device=self.device,
                return_full_paths=True,
            )
            # Non-negativity of v and mu across entire fine grid
            self.assertGreaterEqual(float(sim["v"].min().item()), 0.0)
            self.assertGreaterEqual(float(sim["mu"].min().item()), 0.0)
            self.assertGreaterEqual(float(sim["v_end"].min().item()), 0.0)
            self.assertGreaterEqual(float(sim["mu_end"].min().item()), 0.0)

            # Full-path shapes and wealth/index identity
            n_steps = contract.n_periods * 24
            self.assertEqual(sim["times"].shape, (n_steps + 1,))
            self.assertEqual(sim["s_index"].shape, (n_steps + 1, 40_000))
            self.assertEqual(sim["anniversary_step_indices"][-1], n_steps)
            w_from_s = evolve_wealth_from_index(
                sim["w"][0], sim["s_index"][0], sim["s_index"][-1], contract.fee_rate, contract.maturity
            )
            self.assertLess(float((w_from_s - sim["w"][-1]).abs().max().item()), 1e-4)

            # Conservation: E[death_pv_total + D_total * W_T] = W_0 when alpha = 0
            m = contract.n_periods
            cum_d = sim["cum_discount_survival"].to(dtype=torch.float64)
            dpv = sim["death_pv"].to(dtype=torch.float64)
            total_death_pv = dpv[0].clone()
            for k in range(1, m):
                total_death_pv = total_death_pv + cum_d[k - 1] * dpv[k]
            terminal_term = cum_d[-1] * sim["w_end"][-1].to(dtype=torch.float64)
            estimates.append(float((total_death_pv + terminal_term).mean().item()))
            self.assertGreater(float(total_death_pv.mean().item()), 0.05)
            del sim
        est = sum(estimates) / len(estimates)
        err_bps = price_error_bps(est, contract.w0)
        self.assertLess(err_bps, 20.0, f"5D mortality conservation error {err_bps:.2f} bps >= 20 bps")

    def test_4d_to_2d_degenerate_limit_matches_bs(self) -> None:
        contract = GMWBContract()
        bs = BlackScholesParams(r=0.03, sigma=0.20, mortality_rate=0.0)
        hhw_deg = HestonHWParams(
            v0=0.04,
            kappa_v=0.0,
            theta_v=0.04,
            xi=0.0,
            r0=0.03,
            kappa_r=0.0,
            theta_r=0.03,
            sigma_r=0.0,
            rho_sv=-0.70,
            rho_sr=0.20,
            rho_vr=0.0,
        )

        # Static expectation parity on degenerate limit
        static_pol = static_guaranteed_policy_fn(contract)
        static_2d = evaluate_policy_oos(
            static_pol, dim=2, contract=contract, params=bs, n_paths=60_000, seed=4242, device=self.device
        )
        static_4d = evaluate_policy_oos(
            static_pol, dim=4, contract=contract, params=hhw_deg, n_paths=60_000, seed=4242, device=self.device
        )
        self.assertLess(price_error_bps(static_4d["price"], static_2d["price"]), 20.0)

        # Control-Randomized LSM parity on degenerate limit
        lsm_2d = ControlRandomizedLSM(dim=2, contract=contract, params=bs, device=self.device).fit(
            n_reg=20_000, substeps_per_year=12, ridge_alpha=1e-4, n_gamma=25, seed=1001
        )
        lsm_4d = ControlRandomizedLSM(dim=4, contract=contract, params=hhw_deg, device=self.device).fit(
            n_reg=20_000, substeps_per_year=12, ridge_alpha=1e-4, n_gamma=25, seed=1001
        )

        oos_2d = evaluate_policy_oos(
            lsm_2d.policy_fn, dim=2, contract=contract, params=bs, n_paths=40_000, seed=9999, device=self.device
        )
        oos_4d = evaluate_policy_oos(
            lsm_4d.policy_fn, dim=4, contract=contract, params=hhw_deg, n_paths=40_000, seed=9999, device=self.device
        )
        diff_bps = price_error_bps(oos_4d["price"], oos_2d["price"])
        self.assertLess(diff_bps, 25.0, f"4D->2D degenerate LSM diff {diff_bps:.2f} bps >= 25 bps")

    def test_lsm_2d_sanity_and_nested_mc_greeks_and_benchmark(self) -> None:
        contract = GMWBContract()
        bs = BlackScholesParams()

        lsm = ControlRandomizedLSM(dim=2, contract=contract, params=bs, device=self.device).fit(
            n_reg=20_000, substeps_per_year=12, ridge_alpha=1e-4, n_gamma=31, seed=1001
        )
        reg_price = lsm.price_at_inception_regression()
        self.assertGreater(reg_price, 0.90)
        self.assertLess(reg_price, 1.30)

        # NumPy & Torch parity for eval_value and policy_fn
        w_np = np.array([0.2, 1.0, 2.5], dtype=np.float32)
        a_np = np.array([0.8, 1.0, 0.5], dtype=np.float32)
        v_np = lsm.eval_value(0, w_np, a_np)
        v_pt = lsm.eval_value(0, torch.tensor(w_np), torch.tensor(a_np)).numpy()
        np.testing.assert_allclose(v_np, v_pt, atol=1e-5)
        self.assertAlmostEqual(float(lsm.eval_value(0, contract.w0, contract.a0_norm)), reg_price, places=6)

        g_np, s_np = lsm.policy_fn(5, w_np, a_np)
        g_pt, s_pt = lsm.policy_fn(5, torch.tensor(w_np), torch.tensor(a_np))
        np.testing.assert_allclose(g_np, g_pt.numpy(), atol=1e-6)
        np.testing.assert_array_equal(s_np, s_pt.numpy())

        # OOS LSM >= OOS static guaranteed withdrawal (up to tiny MC SE tolerance)
        oos_lsm = evaluate_policy_oos(
            lsm.policy_fn, dim=2, contract=contract, params=bs, n_paths=24_000, seed=9999, device=self.device
        )
        oos_static = evaluate_policy_oos(
            static_guaranteed_policy_fn(contract),
            dim=2,
            contract=contract,
            params=bs,
            n_paths=24_000,
            seed=9999,
            device=self.device,
        )
        se_tol = 3.0 * math.hypot(oos_lsm["std_err"], oos_static["std_err"])
        self.assertGreaterEqual(
            oos_lsm["price"] + se_tol,
            oos_static["price"],
            f"OOS LSM ({oos_lsm['price']:.5f}) < static ({oos_static['price']:.5f})",
        )
        rf = oos_lsm["regime_fractions"]
        self.assertEqual(set(rf.keys()), {"hold", "guaranteed", "excess", "surrender"})
        self.assertAlmostEqual(sum(rf.values()), 1.0, places=10)

        # NestedMCPricer CRN bump Greeks (2D and 4D)
        greeks_2d = NestedMCPricer.compute_bump_greeks(
            policy_fn=lsm.policy_fn,
            dim=2,
            contract=contract,
            params=bs,
            w0=1.0,
            a0=1.0,
            n_paths=4_000,
            seed=7777,
            substeps_per_year=12,
            device=self.device,
        )
        for key in ("price", "delta", "gamma", "vega_v", "rho", "elapsed_sec"):
            self.assertIn(key, greeks_2d)
            self.assertTrue(math.isfinite(greeks_2d[key]), f"Non-finite {key}: {greeks_2d[key]}")
        self.assertGreater(greeks_2d["delta"], 0.1)
        self.assertLess(greeks_2d["delta"], 1.1)

        # NestedMCPricer runtime benchmark
        bench = NestedMCPricer.benchmark_runtime(
            policy_fn=lsm.policy_fn,
            dim=2,
            contract=contract,
            params=bs,
            n_policies=2,
            n_outer=8,
            inner_paths=400,
            target_policies=10_000,
            target_outer=1_000,
            device=self.device,
            seed=5555,
            substeps_per_year=12,
        )
        for key in (
            "measured_elapsed_sec",
            "measured_valuations",
            "throughput_val_per_sec",
            "extrapolated_target_sec",
            "is_extrapolated",
        ):
            self.assertIn(key, bench)
        self.assertEqual(bench["measured_valuations"], 16)
        self.assertTrue(bench["is_extrapolated"])
        self.assertGreater(bench["throughput_val_per_sec"], 0.0)
        self.assertGreater(bench["extrapolated_target_sec"], 0.0)

    def test_4d_gompertz_and_5d_lsm_smoke_and_basis_shapes(self) -> None:
        contract = GMWBContract()
        hhw = HestonHWParams(mortality_age_x0=65.0)
        mort = MortalityParams()

        # Check basis shapes directly
        w = torch.ones(8, device=self.device)
        a = torch.ones(8, device=self.device)
        v = torch.full((8,), 0.04, device=self.device)
        r = torch.full((8,), 0.03, device=self.device)
        mu = torch.full((8,), 0.008, device=self.device)
        self.assertEqual(build_basis(w, a, None, None, None, 2, 0.1).shape, (8, 26))
        self.assertEqual(build_basis(w, a, v, r, None, 4, 0.1).shape, (8, 38))
        self.assertEqual(build_basis(w, a, v, r, mu, 5, 0.1).shape, (8, 45))

        # Check simulate_one_period double_antithetic shape
        one = simulate_one_period(
            dim=5,
            w=w,
            a=a,
            t_start=0.0,
            dt=1.0,
            params=hhw,
            mortality_params=mort,
            v=v,
            r=r,
            mu=mu,
            n_substeps=12,
            double_antithetic=True,
            seed=123,
            device=self.device,
        )
        self.assertEqual(one["w"].shape, (16,))
        self.assertEqual(one["mu"].shape, (16,))

        # 4D + Gompertz LSM fit & OOS
        lsm_4d = ControlRandomizedLSM(
            dim=4, contract=contract, params=hhw, mortality_age_x0=65.0, device=self.device
        ).fit(n_reg=8_000, substeps_per_year=12, n_gamma=21, seed=202)
        oos_4d = evaluate_policy_oos(
            lsm_4d.policy_fn,
            dim=4,
            contract=contract,
            params=hhw,
            mortality_age_x0=65.0,
            n_paths=8_000,
            substeps_per_year=12,
            seed=303,
            device=self.device,
        )
        self.assertGreater(oos_4d["price"], 0.85)
        self.assertAlmostEqual(sum(oos_4d["regime_fractions"].values()), 1.0, places=10)

        # 5D CIR mortality LSM fit, OOS & 4D/5D CRN Greeks
        lsm_5d = ControlRandomizedLSM(
            dim=5, contract=contract, params=HestonHWParams(), mortality_params=mort, device=self.device
        ).fit(n_reg=8_000, substeps_per_year=12, n_gamma=21, seed=404)
        oos_5d = evaluate_policy_oos(
            lsm_5d.policy_fn,
            dim=5,
            contract=contract,
            params=HestonHWParams(),
            mortality_params=mort,
            n_paths=8_000,
            substeps_per_year=12,
            seed=505,
            device=self.device,
        )
        self.assertGreater(oos_5d["price"], 0.85)
        self.assertAlmostEqual(sum(oos_5d["regime_fractions"].values()), 1.0, places=10)

        greeks_5d = NestedMCPricer.compute_bump_greeks(
            policy_fn=lsm_5d.policy_fn,
            dim=5,
            contract=contract,
            params=HestonHWParams(),
            mortality_params=mort,
            w0=1.0,
            a0=1.0,
            n_paths=2_000,
            seed=606,
            substeps_per_year=12,
            device=self.device,
        )
        for key in ("price", "delta", "gamma", "vega_v", "rho", "elapsed_sec"):
            self.assertTrue(math.isfinite(greeks_5d[key]))


class TestMartingaleControls(unittest.TestCase):
    markets = (
        (2, BlackScholesParams(mortality_rate=0.02)),
        (4, HestonHWParams(mortality_age_x0=65.0)),
        (5, HestonHWParams()),
    )

    def test_conditional_drift_by_gaussian_quadrature(self):
        # Integrate one substep conditional on the starting state. Other
        # drivers only affect the next state, so no Monte Carlo noise here.
        nodes, weights = np.polynomial.hermite.hermgauss(24)
        for dim, params in self.markets:
            with self.subTest(dim=dim):
                shocks = torch.zeros((1, dim - 1, len(nodes)), dtype=torch.float64)
                shocks[0, 0] = torch.from_numpy(nodes * math.sqrt(2))
                w = torch.full_like(shocks[0, 0], 1.4)
                a = torch.ones_like(w)
                step = simulate_one_period(
                    dim, w, a, 0.0, 0.5, params, n_substeps=1, shocks=shocks,
                    dtype=w.dtype, device="cpu", mortality_params=MortalityParams(),
                )
                self.assertGreater(step["death_pv"].mean().item(), 0)
                x = _martingale_increment(w, a, a * 0.9, step["s_ratio"], step["int_r"])
                drift = weights @ x.numpy() / math.sqrt(math.pi)
                self.assertLess(np.max(np.abs(drift)), 1e-12)

    def test_rich_controls(self):
        contract = GMWBContract()
        policy = static_guaranteed_policy_fn(contract)
        for dim, params in self.markets:
            result = evaluate_policy_oos(
                policy, dim, contract, params, n_paths=4096, batch_size=4096,
                control_variate=True, rich_controls=True, dtype=torch.float64, device="cpu",
            )
            self.assertEqual(len(result["cv_mean"]), 6 if dim == 2 else 12)
            for mean, se in zip(result["cv_mean"], result["cv_std_err"]):
                self.assertLessEqual(abs(mean), 5 * se)
            self.assertTrue(np.isfinite(result["cv_beta"]).all())
        y = torch.arange(64, dtype=torch.float64)
        adjusted, beta = _cross_fit_controls(y, y.new_zeros((64, 12)))
        torch.testing.assert_close(adjusted, y)
        self.assertEqual(beta.count_nonzero(), 0)

    def test_cross_fit_excludes_evaluation_fold(self):
        x = torch.arange(12, dtype=torch.float64)
        controls = torch.stack((x, x.square()), dim=1)
        y = torch.where(x % 2 == 0, 1 + 2*x, 4 - x.square())
        adjusted, beta = _cross_fit_controls(y, controls)
        np.testing.assert_allclose(beta.numpy(), [[0, -1], [2, 0]], atol=1e-12)
        torch.testing.assert_close(adjusted[::2], y[::2] + x[::2].square())

    def test_oos_control_means_and_variance_reduction(self):
        contract = GMWBContract()
        policy = static_guaranteed_policy_fn(contract)
        for dim, params in self.markets:
            with self.subTest(dim=dim):
                kwargs = dict(n_paths=12_000, batch_size=5000, substeps_per_year=6,
                              seed=2026, device="cpu", mortality_params=MortalityParams())
                result = evaluate_policy_oos(policy, dim, contract, params, control_variate=True, **kwargs)
                raw = evaluate_policy_oos(policy, dim, contract, params, **kwargs)
                self.assertEqual(result["raw_price"], raw["price"])
                self.assertEqual(result["raw_std_err"], raw["std_err"])
                for mean, se in zip(result["cv_mean"], result["cv_std_err"]):
                    self.assertLess(abs(mean), 2 * se)
                self.assertLess(abs(result["price"] - raw["price"]), 2.5 * raw["std_err"])
                factor = (raw["std_err"] / result["std_err"]) ** 2
                print(f"{dim}D variance reduction {factor:.6f}x")
                self.assertAlmostEqual(result["variance_reduction_factor"], factor)
                self.assertGreater(factor, 2.0)

    def test_conditioned_basis_vs_fd(self):
        contract = GMWBContract(maturity=4, n_periods=4, guaranteed_rate=0.25)
        bs = BlackScholesParams()
        w, a = torch.rand((2, 1024), generator=torch.Generator().manual_seed(17), dtype=torch.float64)
        args = (3 * w, a, None, None, None, 2, contract.g_step)
        original = build_basis(*args)
        improved = build_basis(*args, terminal_penalty=contract.surrender_penalty)
        self.assertLess(torch.linalg.cond(improved), torch.linalg.cond(original) / 100)
        fd = FD2DSolver(contract=contract, bs_params=bs, n_w=101, n_a=41, n_tau=24).solve()
        reference = fd.price_at_inception()
        errors = []
        for conditioned in (False, True):
            model = ControlRandomizedLSM(2, contract, bs, device="cpu").fit(
                n_reg=4000, n_gamma=13, substeps_per_year=4, conditioned_basis=conditioned,
            )
            self.assertTrue(all(torch.isfinite(b).all() for b in model.continuation_models.values()))
            result = evaluate_policy_oos(model.policy_fn, 2, contract, bs, n_paths=6000,
                                         substeps_per_year=4, device="cpu", control_variate=True)
            errors.append(abs(reference - result["price"]))
        self.assertLess(errors[1], 0.01)
        self.assertLessEqual(errors[1], errors[0] + 2 * result["std_err"])


if __name__ == "__main__":
    unittest.main()

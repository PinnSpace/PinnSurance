"""Fast unit tests for the parameter-conditioned FiLM-PINO solver (GMWBPINO)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pinnsurance.benchmarks.solvency2 import generate_portfolio, generate_solvency2_scenarios
from pinnsurance.models.pde_ops import heston_hw_4d_pde_residual
from pinnsurance.models.pino import (
    GMWBPINO,
    REGIME_EXCESS,
    REGIME_GUARANTEED,
    REGIME_HOLD,
    REGIME_SURRENDER,
    PeriodPINONet,
    apply_impulse_operator_pino,
)
from pinnsurance.solvers.lsm import evaluate_policy_oos
from pinnsurance.specs import (
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    PINOParamRanges,
    gompertz_mortality,
    terminal_payoff,
)


class TestPeriodPINONet(unittest.TestCase):
    def test_film_branch_zero_head_identity_and_baseline(self) -> None:
        torch.manual_seed(0)
        bounds = DomainBounds()
        ranges = PINOParamRanges()
        dt = 1.0
        low = [0.0, bounds.w_min, bounds.a_min, bounds.v_min, bounds.r_min]
        high = [dt, bounds.w_max, bounds.a_max, bounds.v_max, bounds.r_max]

        # Period M (use_put_baseline=True) has zero trunk head and zero branch head -> exact baseline
        net_m = PeriodPINONet(
            period_k=10,
            n_periods=10,
            dt=dt,
            low=low,
            high=high,
            param_ranges=ranges,
            hidden_dim=32,
            num_layers=3,
            branch_hidden=32,
            use_put_baseline=True,
        )
        psi = torch.tensor(ranges.sample_uniform(16, seed=1), dtype=torch.float32)
        film = net_m.compute_film_params(psi)
        self.assertEqual(len(film), 3)
        for gamma, beta in film:
            self.assertEqual(gamma.shape, (16, 32))
            self.assertEqual(beta.shape, (16, 32))
            self.assertTrue(torch.allclose(gamma, torch.zeros_like(gamma), atol=0.0))
            self.assertTrue(torch.allclose(beta, torch.zeros_like(beta), atol=0.0))

        # Parameter normalization buffers map hypercube corners to [-1, 1]^5
        lo_np, hi_np = ranges.as_bounds()
        corners = torch.tensor(np.stack([lo_np, hi_np], axis=0), dtype=torch.float32)
        corners_norm = net_m.param_ranges_norm(corners)
        self.assertTrue(torch.allclose(corners_norm[0], torch.full((5,), -1.0), atol=1e-6))
        self.assertTrue(torch.allclose(corners_norm[1], torch.full((5,), 1.0), atol=1e-6))

        tau = torch.linspace(0.05, 1.0, 16)[:, None]
        w = torch.linspace(0.2, 3.0, 16)[:, None]
        a = torch.linspace(0.0, 1.0, 16)[:, None]
        v = torch.linspace(0.01, 0.20, 16)[:, None]
        r = torch.linspace(0.0, 0.08, 16)[:, None]

        # FiLM identity check on trunk directly
        x_state = torch.cat([tau, w, a, v, r], dim=1)
        out_film = net_m.trunk(x_state, film_params=film)
        out_plain = net_m.trunk(x_state, film_params=None)
        self.assertTrue(torch.allclose(out_film, out_plain, atol=1e-7))

        # Period M initial output equals exact analytical baseline
        val_m = net_m(tau, w, a, v, r, psi)
        base_m = net_m.baseline(tau, w, a, v, r, psi)
        self.assertEqual(val_m.shape, (16, 1))
        self.assertTrue(torch.allclose(val_m, base_m, atol=1e-6))

        # At tau = 0, Period M matches terminal payoff exactly
        tau0 = torch.zeros_like(tau)
        val_t0 = net_m(tau0, w, a, v, r, psi)[:, 0]
        expected_t0 = terminal_payoff(w[:, 0], a[:, 0], psi[:, 1] * dt, psi[:, 2])
        self.assertTrue(torch.allclose(val_t0, expected_t0, atol=1e-5))

        # Period k < M starts close to baseline (small head_gain=0.1, zero FiLM)
        net_mid = PeriodPINONet(
            period_k=5,
            n_periods=10,
            dt=dt,
            low=low,
            high=high,
            param_ranges=ranges,
            hidden_dim=32,
            num_layers=3,
            branch_hidden=32,
            use_put_baseline=False,
        )
        diff_mid = (net_mid(tau, w, a, v, r, psi) - net_mid.baseline(tau, w, a, v, r, psi)).abs()
        self.assertLess(float(diff_mid.mean().item()), 1.0)
        self.assertTrue(torch.all(torch.isfinite(diff_mid)))


class TestPDEResidualAndAffineSplit(unittest.TestCase):
    def test_per_sample_param_conditioned_pde_residual(self) -> None:
        hhw = HestonHWParams()
        ranges = PINOParamRanges()
        batch = 12
        psi = torch.tensor(ranges.sample_uniform(batch, seed=42), dtype=torch.float64)
        alpha = psi[:, 0]
        x0 = psi[:, 3]
        rho_sv = psi[:, 4]

        tau = torch.linspace(0.1, 0.9, batch, dtype=torch.float64)
        w = torch.linspace(0.4, 2.5, batch, dtype=torch.float64)
        a = torch.linspace(0.2, 1.0, batch, dtype=torch.float64)
        v = torch.linspace(0.02, 0.18, batch, dtype=torch.float64)
        r = torch.linspace(0.005, 0.07, batch, dtype=torch.float64)
        t_end = 7.0
        lam = gompertz_mortality(t_end - tau, x0)

        # Smooth polynomial test function with all mixed terms
        c_t, c_w, c_ww, c_vv, c_rr = 0.3, 1.2, 0.4, 2.5, 3.0
        c_wv, c_wr, c_vr = 0.7, -0.5, 0.9

        def value_fn(tau_: torch.Tensor, w_: torch.Tensor, a_: torch.Tensor, v_: torch.Tensor, r_: torch.Tensor):
            return (
                c_t * tau_
                + c_w * w_
                + 0.5 * c_ww * w_.square()
                + 0.5 * c_vv * v_.square()
                + 0.5 * c_rr * r_.square()
                + c_wv * w_ * v_
                + c_wr * w_ * r_
                + c_vr * v_ * r_
                + 0.25 * a_
            )

        res, val, _ = heston_hw_4d_pde_residual(
            value_fn,
            tau,
            w,
            a,
            v,
            r,
            alpha=alpha,
            hhw_params=hhw,
            rho_sv_override=rho_sv,
            lam_override=lam,
            create_graph=False,
        )

        # Analytical derivatives
        v_tau = torch.full_like(tau, c_t)
        v_w = c_w + c_ww * w + c_wv * v + c_wr * r
        v_v = c_vv * v + c_wv * w + c_vr * r
        v_r = c_rr * r + c_wr * w + c_vr * v
        vol = torch.sqrt(v)
        gen_expected = (
            0.5 * (v * w.square() * c_ww + hhw.xi**2 * v * c_vv + hhw.sigma_r**2 * c_rr)
            + rho_sv * hhw.xi * v * w * c_wv
            + hhw.rho_sr * hhw.sigma_r * vol * w * c_wr
            + hhw.rho_vr * hhw.xi * hhw.sigma_r * vol * c_vr
            + (r - alpha) * w * v_w
            + hhw.kappa_v * (hhw.theta_v - v) * v_v
            + hhw.kappa_r * (hhw.theta_r - r) * v_r
            - (r + lam) * val[:, 0]
            + lam * w
        )
        expected_res = (v_tau - gen_expected)[:, None]
        self.assertTrue(torch.allclose(res, expected_res, rtol=1e-10, atol=1e-10))

    def test_period_m_affine_baseline_source_linearity(self) -> None:
        torch.manual_seed(7)
        contract = GMWBContract(maturity=2.0, n_periods=2)
        hhw = HestonHWParams()
        model = GMWBPINO(
            contract=contract,
            hhw_params=hhw,
            hidden_dim=24,
            num_layers=2,
            branch_hidden=24,
            device="cpu",
        )
        net = model.period_nets["2"]
        # Give head non-zero weights so correction != 0
        with torch.no_grad():
            net.trunk.head.weight.fill_(0.05)

        gen = torch.Generator(device="cpu").manual_seed(11)
        x, psi = model._sample_states_and_psi(32, gen)

        res_full, _, _ = model._residual(
            2, lambda t_, w_, a_, v_, r_: net(t_, w_, a_, v_, r_, psi), x, psi, False
        )
        res_base, _, _ = model._residual(
            2, lambda t_, w_, a_, v_, r_: net.baseline(t_, w_, a_, v_, r_, psi), x, psi, False
        )
        res_zero, _, _ = model._residual(
            2, lambda t_, *_: torch.zeros_like(t_), x, psi, False
        )
        res_corr, _, _ = model._residual(
            2, lambda t_, w_, a_, v_, r_: net.correction(t_, w_, a_, v_, r_, psi), x, psi, False
        )
        reconstructed = (res_base - res_zero) + res_corr
        self.assertTrue(torch.allclose(res_full, reconstructed, rtol=1e-4, atol=1e-4))


class TestImpulseOperatorPINO(unittest.TestCase):
    def test_all_four_regimes_heterogeneous_params_and_chunking(self) -> None:
        # 4 rows with distinct (g_i, kappa_i) designed to hit Hold, Guaranteed, Excess, Surrender.
        dt = 1.0
        w = torch.tensor([1.0, 0.5, 0.2, 3.0], dtype=torch.float64)
        a = torch.tensor([1.0, 0.8, 1.0, 0.4], dtype=torch.float64)
        v = torch.tensor([0.04, 0.05, 0.06, 0.03], dtype=torch.float64)
        r = torch.tensor([0.03, 0.03, 0.02, 0.04], dtype=torch.float64)
        # psi = (alpha, g, kappa, x0, rho_sv)
        psi = torch.tensor(
            [
                [0.010, 0.08, 0.10, 60.0, -0.70],  # Row 0: Hold (high continuation bonus on a)
                [0.015, 0.12, 0.18, 65.0, -0.60],  # Row 1: Guaranteed (a worth ~0.92 < 1.0 but > 1-kappa=0.82)
                [0.020, 0.06, 0.05, 70.0, -0.50],  # Row 2: Excess (a worth 0.5 < 1-kappa=0.95, w small)
                [0.025, 0.10, 0.08, 72.0, -0.40],  # Row 3: Surrender (w=3.0, continuation heavily discounted)
            ],
            dtype=torch.float64,
        )

        def eval_next_fn(
            w_post: torch.Tensor,
            a_post: torch.Tensor,
            v_rep: torch.Tensor,
            r_rep: torch.Tensor,
            psi_rep: torch.Tensor,
        ) -> torch.Tensor:
            del v_rep, r_rep
            alpha = psi_rep[:, 0]
            # Encode row-specific continuation slopes via alpha:
            # 0.010 -> Hold: V_next = w_post + 1.40 * a_post (marginal cost 2.40 > 1.0)
            # 0.015 -> Guaranteed: V_next = 0.05 * w_post + 0.88 * a_post
            #          (sum 0.93 < 1.0 for gamma <= G, but 0.88 > 1 - kappa = 0.82 for gamma > G)
            # 0.020 -> Excess: V_next = 0.50 * w_post + 0.40 * a_post (sum 0.90 < 1 - kappa = 0.95)
            # 0.025 -> Surrender: V_next = 0.70 * w_post + 0.40 * a_post (<< surrender payoff ~ 0.92 * 3.0)
            out = torch.empty_like(w_post)
            m0 = alpha < 0.012
            m1 = (alpha >= 0.012) & (alpha < 0.017)
            m2 = (alpha >= 0.017) & (alpha < 0.022)
            m3 = alpha >= 0.022
            out[m0] = w_post[m0] + 1.40 * a_post[m0]
            out[m1] = 0.05 * w_post[m1] + 0.88 * a_post[m1]
            out[m2] = 0.50 * w_post[m2] + 0.40 * a_post[m2]
            out[m3] = 0.70 * w_post[m3] + 0.40 * a_post[m3]
            return out

        v_minus, gamma_star, regime = apply_impulse_operator_pino(
            eval_next_fn, w, a, v, r, psi, dt=dt, n_gamma=41, chunk_size=4096
        )
        self.assertEqual(regime.dtype, torch.int64)
        self.assertEqual(regime.tolist(), [REGIME_HOLD, REGIME_GUARANTEED, REGIME_EXCESS, REGIME_SURRENDER])
        self.assertAlmostEqual(float(gamma_star[0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(gamma_star[1].item()), 0.12, places=6)
        self.assertAlmostEqual(float(gamma_star[2].item()), 1.0, places=6)
        self.assertAlmostEqual(float(gamma_star[3].item()), 0.0, places=6)
        self.assertTrue(torch.all(torch.isfinite(v_minus)))

        # Chunk invariance check (even when chunk_size < n_gamma)
        v_c, g_c, r_c = apply_impulse_operator_pino(
            eval_next_fn, w, a, v, r, psi, dt=dt, n_gamma=41, chunk_size=17
        )
        self.assertTrue(torch.allclose(v_minus, v_c, atol=1e-12))
        self.assertTrue(torch.allclose(gamma_star, g_c, atol=1e-12))
        self.assertTrue(torch.equal(regime, r_c))


class TestPortfolioScenariosAndFairFee(unittest.TestCase):
    def test_price_portfolio_scenarios_chunking_and_greeks(self) -> None:
        torch.manual_seed(123)
        contract = GMWBContract(maturity=2.0, n_periods=2)
        model = GMWBPINO(
            contract=contract,
            hidden_dim=32,
            num_layers=2,
            branch_hidden=32,
            device="cpu",
        )
        # Non-zero branch head so FiLM modulation is actively exercised
        with torch.no_grad():
            for p in model.period_nets["1"].branch.parameters():
                p.uniform_(-0.1, 0.1)

        policies = generate_portfolio(n_policies=19, seed=101)
        scenarios = generate_solvency2_scenarios(n_scenarios=7, seed=202)
        # Force one scenario above w_max to verify linear tail consistency across APIs
        scenarios["s_mult"][-1] = 8.0

        res_large = model.price_portfolio_scenarios(policies, scenarios, batch_size=1000, compute_greeks=False)
        res_small = model.price_portfolio_scenarios(policies, scenarios, batch_size=17, compute_greeks=False)
        res_tiny = model.price_portfolio_scenarios(policies, scenarios, batch_size=5, compute_greeks=False)

        self.assertEqual(res_large["prices"].shape, (7, 19))
        self.assertEqual(res_large["prices"].dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(res_large["prices"])))
        self.assertTrue(np.allclose(res_large["prices"], res_small["prices"], rtol=1e-5, atol=1e-5))
        self.assertTrue(np.allclose(res_large["prices"], res_tiny["prices"], rtol=1e-5, atol=1e-5))

        # Greeks consistency against eval_value_and_greeks across all (s, p) pairs
        res_g = model.price_portfolio_scenarios(policies, scenarios, batch_size=23, compute_greeks=True)
        for key in ("prices", "delta", "gamma", "vega_v", "rho"):
            self.assertIn(key, res_g)
            self.assertEqual(res_g[key].shape, (7, 19))
            self.assertEqual(res_g[key].dtype, np.float64)
            self.assertTrue(np.all(np.isfinite(res_g[key])))

        w_grid = scenarios["s_mult"][:, None] * policies["w0"][None, :]
        a_grid = np.broadcast_to(policies["a0"][None, :], (7, 19))
        v_grid = np.broadcast_to(scenarios["v"][:, None], (7, 19))
        r_grid = np.broadcast_to(scenarios["r"][:, None], (7, 19))
        psi_grid = np.broadcast_to(policies["psi"][None, :, :], (7, 19, 5))

        ref_g = model.eval_value_and_greeks(0.0, w_grid, a_grid, v_grid, r_grid, psi_grid)
        self.assertTrue(np.allclose(res_g["prices"], ref_g["V"], rtol=1e-5, atol=1e-5))
        self.assertTrue(np.allclose(res_g["delta"], ref_g["delta"], rtol=1e-5, atol=1e-5))
        self.assertTrue(np.allclose(res_g["gamma"], ref_g["gamma"], rtol=1e-4, atol=1e-4))
        self.assertTrue(np.allclose(res_g["vega_v"], ref_g["vega_v"], rtol=1e-5, atol=1e-5))
        self.assertTrue(np.allclose(res_g["rho"], ref_g["rho"], rtol=1e-5, atol=1e-5))

        # Above w_max (last scenario), gamma must be 0
        self.assertTrue(np.all(res_g["gamma"][-1] == 0.0))

    def test_solve_fair_fee_monotonicity_residual_and_clamping(self) -> None:
        # 1-period model starts at exact BS put baseline (monotone decreasing in alpha, increasing in g)
        contract = GMWBContract(maturity=2.0, n_periods=1)
        ranges = PINOParamRanges()
        model = GMWBPINO(
            contract=contract,
            param_ranges=ranges,
            hidden_dim=24,
            num_layers=2,
            branch_hidden=24,
            device="cpu",
        )

        g_vals = np.array([0.05, 0.10, 0.15], dtype=np.float64)
        kappa_val = 0.15
        x0_val = 65.0
        rho_val = -0.70

        # Pick an interior target price bracketed by V(alpha_max) and V(alpha_min) for all g
        psi_lo = np.stack(
            [np.full(3, ranges.alpha[0]), g_vals, np.full(3, kappa_val), np.full(3, x0_val), np.full(3, rho_val)],
            axis=1,
        )
        psi_hi = psi_lo.copy()
        psi_hi[:, 0] = ranges.alpha[1]
        v_at_lo = model.eval_value(0.0, 1.0, 1.0, 0.04, 0.03, psi_lo)
        v_at_hi = model.eval_value(0.0, 1.0, 1.0, 0.04, 0.03, psi_hi)
        target = float(0.5 * (np.max(v_at_hi) + np.min(v_at_lo)))

        alpha_star = model.solve_fair_fee(
            w0=1.0,
            a0=1.0,
            v0=0.04,
            r0=0.03,
            g=g_vals,
            kappa=kappa_val,
            x0=x0_val,
            rho_sv=rho_val,
            target_price=target,
            n_iter=25,
        )
        self.assertIsInstance(alpha_star, np.ndarray)
        self.assertEqual(alpha_star.shape, (3,))
        # Higher guarantee g requires higher fair fee alpha*
        self.assertGreater(alpha_star[1], alpha_star[0])
        self.assertGreater(alpha_star[2], alpha_star[1])

        psi_star = psi_lo.copy()
        psi_star[:, 0] = alpha_star
        v_star = model.eval_value(0.0, 1.0, 1.0, 0.04, 0.03, psi_star)
        max_resid = float(np.max(np.abs(v_star - target)))
        self.assertLess(max_resid, 20e-4)  # < 20 bps

        # Scalar call returns float and endpoint clamping works cleanly
        a_high_target = model.solve_fair_fee(1.0, 1.0, 0.04, 0.03, 0.10, 0.10, 65.0, -0.7, target_price=5.0)
        a_low_target = model.solve_fair_fee(1.0, 1.0, 0.04, 0.03, 0.10, 0.10, 65.0, -0.7, target_price=0.1)
        self.assertIsInstance(a_high_target, float)
        self.assertIsInstance(a_low_target, float)
        self.assertAlmostEqual(a_high_target, ranges.alpha[0], places=10)
        self.assertAlmostEqual(a_low_target, ranges.alpha[1], places=10)


class TestSmokeFitSaveLoadAndPolicy(unittest.TestCase):
    def test_two_period_smoke_fit_roundtrip_and_policy(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2)
        hhw = HestonHWParams()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = GMWBPINO(
            contract=contract,
            hhw_params=hhw,
            hidden_dim=32,
            num_layers=2,
            branch_hidden=32,
            device=dev,
        )
        hist = model.fit(
            first_period_steps=25,
            warm_period_steps=15,
            batch_size=256,
            lr=3e-3,
            min_lr=1e-4,
            use_cuda_graph=False,
            log_every=0,
            seed=2026,
        )
        self.assertIn("periods", hist)
        self.assertIn("total_elapsed_sec", hist)
        for k in (1, 2):
            p = hist["periods"][k]
            self.assertTrue(math.isfinite(p["val_loss_initial"]))
            self.assertTrue(math.isfinite(p["val_loss_final"]))
            self.assertTrue(math.isfinite(p["pde_rmse"]))
            self.assertTrue(math.isfinite(p["term_rmse"]))
            self.assertLess(p["val_loss_final"], p["val_loss_initial"])

        # Save / load round-trip (weights_only=True)
        psi_test = np.array([0.015, 0.10, 0.10, 65.0, -0.70], dtype=np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "pino_smoke.pt"
            model.save(ckpt_path)
            loaded = GMWBPINO.load(ckpt_path, device=dev)

        for t_eval, w_eval in ((0.0, 1.0), (0.5, 5.2), (1.0, 0.8), (2.0, 1.2)):
            v1 = model.eval_value(t_eval, w_eval, 1.0, 0.04, 0.03, psi_test)
            v2 = loaded.eval_value(t_eval, w_eval, 1.0, 0.04, 0.03, psi_test)
            self.assertIsInstance(v1, float)
            self.assertAlmostEqual(v1, v2, places=6)

        # policy_fn_for_params works with NumPy, PyTorch, scalars, and evaluate_policy_oos
        policy_fn = loaded.policy_fn_for_params(psi_test)

        # NumPy array input
        w_np = np.array([0.5, 1.0, 2.5], dtype=np.float64)
        a_np = np.array([1.0, 1.0, 0.5], dtype=np.float64)
        v_np = np.full(3, 0.04)
        r_np = np.full(3, 0.03)
        gm_np, surr_np = policy_fn(1, w_np, a_np, v=v_np, r=r_np)
        self.assertIsInstance(gm_np, np.ndarray)
        self.assertIsInstance(surr_np, np.ndarray)
        self.assertEqual(gm_np.shape, (3,))
        self.assertEqual(surr_np.dtype, np.bool_)
        self.assertTrue(np.all((gm_np >= 0.0) & (gm_np <= a_np + 1e-12)))

        # PyTorch tensor input
        w_t = torch.tensor(w_np, dtype=torch.float32, device=dev)
        a_t = torch.tensor(a_np, dtype=torch.float32, device=dev)
        v_t = torch.tensor(v_np, dtype=torch.float32, device=dev)
        r_t = torch.tensor(r_np, dtype=torch.float32, device=dev)
        gm_t, surr_t = policy_fn(1, w_t, a_t, v=v_t, r=r_t, mu=None)
        self.assertIsInstance(gm_t, torch.Tensor)
        self.assertIsInstance(surr_t, torch.Tensor)
        self.assertEqual(gm_t.device.type, torch.device(dev).type)
        self.assertEqual(surr_t.dtype, torch.bool)
        self.assertTrue(np.allclose(gm_np, gm_t.detach().cpu().numpy(), atol=1e-5))

        # Maturity k=M returns zeros and False
        gm_m, surr_m = policy_fn(contract.n_periods, w_np, a_np, v=v_np, r=r_np)
        self.assertTrue(np.all(gm_m == 0.0))
        self.assertTrue(np.all(~surr_m))

        # Direct compatibility with lsm.evaluate_policy_oos
        oos = evaluate_policy_oos(
            policy_fn=policy_fn,
            dim=4,
            contract=contract,
            params=hhw,
            n_paths=64,
            substeps_per_year=4,
            seed=99,
            device=dev,
            mortality_age_x0=65.0,
        )
        self.assertTrue(math.isfinite(oos["price"]))
        self.assertGreater(oos["price"], 0.0)


class TestPINOv2Upgrades(unittest.TestCase):
    def test_sobol_qmc_bounds_and_low_discrepancy(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2)
        bounds = DomainBounds()
        ranges = PINOParamRanges()
        model = GMWBPINO(
            contract=contract,
            bounds=bounds,
            param_ranges=ranges,
            hidden_dim=16,
            num_layers=2,
            branch_hidden=16,
            device="cpu",
        )
        gen = torch.Generator(device="cpu").manual_seed(1234)
        x1, psi1 = model._sample_states_and_psi(2048, gen, use_sobol=True)
        x2, psi2 = model._sample_states_and_psi(2048, gen, use_sobol=True)

        # Consecutive calls advance Sobol seed and produce independent draws
        self.assertFalse(torch.allclose(x1, x2))
        self.assertFalse(torch.allclose(psi1, psi2))

        # Strict domain & parameter bounds check
        lo_x = torch.tensor([0.0, bounds.w_min, bounds.a_min, bounds.v_min, bounds.r_min])
        hi_x = torch.tensor([contract.dt, bounds.w_max, bounds.a_max, bounds.v_max, bounds.r_max])
        lo_np, hi_np = ranges.as_bounds()
        lo_psi = torch.tensor(lo_np, dtype=torch.float32)
        hi_psi = torch.tensor(hi_np, dtype=torch.float32)

        for x_cur, psi_cur in ((x1, psi1), (x2, psi2)):
            self.assertTrue(torch.all(torch.isfinite(x_cur)))
            self.assertTrue(torch.all(torch.isfinite(psi_cur)))
            self.assertTrue(bool((x_cur >= lo_x - 1e-7).all() and (x_cur <= hi_x + 1e-7).all()))
            self.assertTrue(bool((psi_cur >= lo_psi - 1e-7).all() and (psi_cur <= hi_psi + 1e-7).all()))
            # Verify strict clamping within exact float32 bounds
            self.assertTrue(bool((x_cur[:, 0] >= 0.0).all() and (x_cur[:, 0] <= contract.dt).all()))
            self.assertTrue(bool((x_cur[:, 1] >= bounds.w_min).all() and (x_cur[:, 1] <= bounds.w_max).all()))
            self.assertTrue(bool((x_cur[:, 2] >= bounds.a_min).all() and (x_cur[:, 2] <= bounds.a_max).all()))
            self.assertTrue(bool((x_cur[:, 3] >= bounds.v_min).all() and (x_cur[:, 3] <= bounds.v_max).all()))
            self.assertTrue(bool((x_cur[:, 4] >= bounds.r_min).all() and (x_cur[:, 4] <= bounds.r_max).all()))
            self.assertTrue(bool((psi_cur >= lo_psi).all() and (psi_cur <= hi_psi).all()))

        # Confirm boundary/face push produces points in outer 10% margins of psi
        psi_unit = (psi1 - lo_psi) / (hi_psi - lo_psi)
        on_exact_face = ((psi_unit <= 1e-6) | (psi_unit >= 1.0 - 1e-6)).any(dim=1)
        self.assertGreater(float(on_exact_face.float().mean().item()), 0.04)

        # Low-discrepancy check on small N=256 (v and r marginals are pure Sobol vs pure uniform)
        def ks_and_bin_var(u: np.ndarray, n_bins: int = 16) -> tuple[float, float]:
            u_sorted = np.sort(u)
            n = len(u_sorted)
            grid = np.arange(1, n + 1, dtype=np.float64) / n
            ks = float(max(np.max(np.abs(grid - u_sorted)), np.max(np.abs((grid - 1.0 / n) - u_sorted))))
            counts, _ = np.histogram(u, bins=n_bins, range=(0.0, 1.0))
            return ks, float(np.var(counts))

        sobol_ks, unif_ks = [], []
        sobol_var, unif_var = [], []
        for trial in range(12):
            g_s = torch.Generator(device="cpu").manual_seed(100 + trial)
            g_u = torch.Generator(device="cpu").manual_seed(200 + trial)
            xs, _ = model._sample_states_and_psi(256, g_s, use_sobol=True, sobol_seed=1000 + trial)
            xu, _ = model._sample_states_and_psi(256, g_u, use_sobol=False)
            for col, lo_c, hi_c in ((3, bounds.v_min, bounds.v_max), (4, bounds.r_min, bounds.r_max)):
                us = ((xs[:, col].numpy() - lo_c) / (hi_c - lo_c)).astype(np.float64)
                uu = ((xu[:, col].numpy() - lo_c) / (hi_c - lo_c)).astype(np.float64)
                k_s, v_s = ks_and_bin_var(us)
                k_u, v_u = ks_and_bin_var(uu)
                sobol_ks.append(k_s)
                unif_ks.append(k_u)
                sobol_var.append(v_s)
                unif_var.append(v_u)

        self.assertLess(float(np.mean(sobol_ks)), float(np.mean(unif_ks)))
        self.assertLess(float(np.mean(sobol_var)), float(np.mean(unif_var)))

    def test_two_pass_rad_and_ema_fit_cpu(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2)
        hhw = HestonHWParams()
        model = GMWBPINO(
            contract=contract,
            hhw_params=hhw,
            hidden_dim=24,
            num_layers=2,
            branch_hidden=24,
            device="cpu",
        )
        hist = model.fit(
            first_period_steps=44,
            warm_period_steps=44,
            batch_size=64,
            lr=3e-3,
            min_lr=1e-4,
            use_cuda_graph=False,
            use_sobol=True,
            use_rad=True,
            rad_beta=1.0,
            rad_c=1.0,
            ema_decay=0.98,
            log_every=0,
            seed=2026,
        )
        for k in (1, 2):
            p = hist["periods"][k]
            self.assertTrue(p["rad_refreshed"])
            self.assertIsInstance(p["ema_selected"], bool)
            self.assertTrue(math.isfinite(p["raw_val_loss"]))
            self.assertTrue(math.isfinite(p["ema_val_loss"]))
            self.assertTrue(math.isfinite(p["val_loss_final"]))
            # Monotonic non-degradation guarantee from EMA selection
            self.assertLessEqual(p["val_loss_final"], p["raw_val_loss"] + 1e-12)
            expected_final = p["ema_val_loss"] if p["ema_selected"] else p["raw_val_loss"]
            self.assertAlmostEqual(p["val_loss_final"], expected_final, places=10)
            self.assertLess(p["val_loss_final"], p["val_loss_initial"])

        # Also verify single-pass fallback when use_rad=False
        hist_no_rad = model.fit(
            first_period_steps=40,
            warm_period_steps=40,
            batch_size=64,
            lr=3e-3,
            min_lr=1e-4,
            use_cuda_graph=False,
            use_sobol=True,
            use_rad=False,
            ema_decay=0.98,
            log_every=0,
            seed=2027,
        )
        for k in (1, 2):
            self.assertFalse(hist_no_rad["periods"][k]["rad_refreshed"])
            self.assertIsInstance(hist_no_rad["periods"][k]["ema_selected"], bool)

    def test_price_portfolio_scenarios_period_k_and_greeks(self) -> None:
        torch.manual_seed(321)
        contract = GMWBContract(maturity=3.0, n_periods=3)
        dt = contract.dt
        model = GMWBPINO(
            contract=contract,
            hidden_dim=24,
            num_layers=2,
            branch_hidden=24,
            device="cpu",
        )
        with torch.no_grad():
            for k_str in ("1", "2", "3"):
                for p in model.period_nets[k_str].branch.parameters():
                    p.uniform_(-0.1, 0.1)
                model.period_nets[k_str].trunk.head.weight.uniform_(-0.05, 0.05)

        policies = generate_portfolio(n_policies=13, seed=77)
        scenarios = generate_solvency2_scenarios(n_scenarios=6, seed=88)
        scenarios["s_mult"][-1] = 8.0  # exercise linear tail above w_max

        w_grid = scenarios["s_mult"][:, None] * policies["w0"][None, :]
        a_grid = np.broadcast_to(policies["a0"][None, :], (6, 13))
        v_grid = np.broadcast_to(scenarios["v"][:, None], (6, 13))
        r_grid = np.broadcast_to(scenarios["r"][:, None], (6, 13))
        psi_grid = np.broadcast_to(policies["psi"][None, :, :], (6, 13, 5))

        # Check both period_k=2 (no put baseline) and period_k=3 (put baseline active)
        for k_sel in (2, 3):
            t_eval = (k_sel - 1) * dt
            res_p = model.price_portfolio_scenarios(
                policies, scenarios, batch_size=19, compute_greeks=False, period_k=k_sel
            )
            res_g = model.price_portfolio_scenarios(
                policies, scenarios, batch_size=19, compute_greeks=True, period_k=k_sel
            )
            ref_v = model.eval_value(t_eval, w_grid, a_grid, v_grid, r_grid, psi_grid)
            ref_g = model.eval_value_and_greeks(t_eval, w_grid, a_grid, v_grid, r_grid, psi_grid)

            self.assertTrue(np.allclose(res_p["prices"], ref_v, rtol=1e-5, atol=1e-5))
            self.assertTrue(np.allclose(res_g["prices"], ref_v, rtol=1e-5, atol=1e-5))
            self.assertTrue(np.allclose(res_g["delta"], ref_g["delta"], rtol=1e-5, atol=1e-5))
            self.assertTrue(np.allclose(res_g["gamma"], ref_g["gamma"], rtol=1e-5, atol=1e-5))
            self.assertTrue(np.allclose(res_g["vega_v"], ref_g["vega_v"], rtol=1e-5, atol=1e-5))
            self.assertTrue(np.allclose(res_g["rho"], ref_g["rho"], rtol=1e-5, atol=1e-5))
            self.assertTrue(np.all(res_g["gamma"][-1] == 0.0))

        with self.assertRaises(ValueError):
            model.price_portfolio_scenarios(policies, scenarios, period_k=0)
        with self.assertRaises(ValueError):
            model.price_portfolio_scenarios(policies, scenarios, period_k=4)

    def test_v1_checkpoint_backwards_compatibility(self) -> None:
        # Part A: Synthetic v1 checkpoint without any v2 history keys
        torch.manual_seed(55)
        contract = GMWBContract(maturity=2.0, n_periods=2)
        src_model = GMWBPINO(
            contract=contract,
            hidden_dim=24,
            num_layers=2,
            branch_hidden=24,
            device="cpu",
        )
        v1_ckpt = {
            "contract": src_model.contract.to_dict(),
            "hhw_params": src_model.hhw_params.to_dict(),
            "bounds": src_model.bounds.to_dict(),
            "param_ranges": {k: list(v) for k, v in src_model.param_ranges.to_dict().items()},
            "hidden_dim": src_model.hidden_dim,
            "num_layers": src_model.num_layers,
            "branch_hidden": src_model.branch_hidden,
            "use_put_baseline": {k: net.use_put_baseline for k, net in src_model.period_nets.items()},
            "state_dict": src_model.period_nets.state_dict(),
            "history": {
                "periods": {
                    1: {"steps": 10, "pde_rmse": 0.1, "term_rmse": 0.05, "val_loss_initial": 1.0, "val_loss_final": 0.2, "elapsed_sec": 0.5, "log": []},
                    2: {"steps": 10, "pde_rmse": 0.1, "term_rmse": 0.05, "val_loss_initial": 1.0, "val_loss_final": 0.2, "elapsed_sec": 0.5, "log": []},
                },
                "total_elapsed_sec": 1.0,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            v1_path = Path(tmp) / "v1_mock.pt"
            torch.save(v1_ckpt, v1_path)
            loaded = GMWBPINO.load(v1_path, device="cpu")

        psi_test = np.array([0.015, 0.10, 0.10, 65.0, -0.70], dtype=np.float64)
        for t_eval in (0.0, 1.0):
            v_src = src_model.eval_value(t_eval, 1.0, 1.0, 0.04, 0.03, psi_test)
            v_ld = loaded.eval_value(t_eval, 1.0, 1.0, 0.04, 0.03, psi_test)
            self.assertAlmostEqual(v_src, v_ld, places=6)

        # Part B: Real v1 checkpoint on disk (skip cleanly if absent)
        real_ckpt = Path("results/checkpoints/pino_4d.pt")
        if real_ckpt.exists():
            real_model = GMWBPINO.load(real_ckpt, device="cpu")
            v0 = real_model.eval_value(0.0, 1.0, 1.0, 0.04, 0.03, psi_test)
            self.assertTrue(math.isfinite(v0))
            self.assertGreater(v0, 0.0)
            policies = generate_portfolio(n_policies=4, seed=1)
            scenarios = generate_solvency2_scenarios(n_scenarios=3, seed=2)
            out_p2 = real_model.price_portfolio_scenarios(policies, scenarios, period_k=2)
            self.assertEqual(out_p2["prices"].shape, (3, 4))
            self.assertTrue(np.all(np.isfinite(out_p2["prices"])))


class TestPINOv3FltorchLM(unittest.TestCase):
    """FiLM-PINO v3: fltorch jet operators and the Levenberg-Marquardt polish (CPU only)."""

    @staticmethod
    def _perturbed_float64_model(hhw: HestonHWParams, seed: int) -> GMWBPINO:
        torch.manual_seed(seed)
        model = GMWBPINO(
            contract=GMWBContract(maturity=2.0, n_periods=2),
            hhw_params=hhw,
            hidden_dim=16,
            num_layers=2,
            branch_hidden=16,
            device="cpu",
        )
        model.period_nets.double()
        with torch.no_grad():
            for net in model.period_nets.values():
                # Non-identity FiLM branch and non-zero trunk head (Period M starts at zero head)
                for p in net.parameters():
                    p.add_(0.1 * torch.randn_like(p))
        model.period_nets.requires_grad_(False)
        return model

    def test_fltorch_operator_parity_with_autograd(self) -> None:
        import fltorch as fl

        hhw = HestonHWParams(rho_vr=0.35, rho_sr=0.25)
        model = self._perturbed_float64_model(hhw, seed=7)
        n_periods = model.contract.n_periods
        gen = torch.Generator(device="cpu").manual_seed(99)
        x32, psi32 = model._sample_states_and_psi(96, gen, use_sobol=True)
        x, psi = x32.double(), psi32.double()
        self.assertGreater(float(psi[:, 0].std()), 0.0)  # per-sample alpha
        self.assertGreater(float(psi[:, 4].std()), 0.0)  # per-sample rho_sv

        for k in (n_periods, 1):
            net = model.period_nets[str(k)]
            self.assertEqual(net.use_put_baseline, k == n_periods)

            # Operator coefficients: symmetric, per-sample, exact Gompertz hazard
            A, drift, lam, dims = model._build_4d_operator_coeffs(k, x, psi)
            self.assertEqual(dims, [1, 3, 4])
            self.assertEqual(A.shape, (96, 3, 3))
            self.assertEqual(drift.shape, (96, 3))
            self.assertTrue(torch.equal(A, A.transpose(1, 2)))
            sqrt_v = x[:, 3].clamp(min=0.0).sqrt()
            expected_vr = hhw.rho_vr * hhw.xi * hhw.sigma_r * sqrt_v
            self.assertLess(float((A[:, 1, 2] - expected_vr).abs().max()), 1e-15)
            self.assertGreater(float(A[:, 1, 2].abs().min()), 0.0)
            lam_ref = gompertz_mortality(k * model.contract.dt - x[:, 0], psi[:, 3])
            self.assertLess(float((lam - lam_ref).abs().max()), 1e-15)

            # Full PDE residual of the correction: jets vs autograd heston_hw_4d_pde_residual
            film = net.compute_film_params(psi)
            corr_fn = model._fl_correction_fn(net, film)
            res_fl = model._fl_pde_residual(k, corr_fn, x, psi).detach()
            res_ag, _, grads_ag = heston_hw_4d_pde_residual(
                lambda t_, w_, a_, v_, r_: net.correction(t_, w_, a_, v_, r_, psi),
                x[:, 0],
                x[:, 1],
                x[:, 2],
                x[:, 3],
                x[:, 4],
                alpha=psi[:, 0],
                hhw_params=hhw,
                rho_sv_override=psi[:, 4],
                lam_override=lam_ref,
                create_graph=False,
            )
            scale = max(1.0, float(res_ag.abs().max()))
            parity = float((res_fl - res_ag[:, 0]).abs().max()) / scale
            self.assertLess(parity, 1e-11, f"period {k} PDE parity {parity:.2e}")
            self.assertGreater(float(res_ag.abs().max()), 1e-3)  # non-trivial residual

            # Same residual through GMWBPINO._residual (the training path)
            res_train, _, _ = model._residual(
                k, lambda t_, w_, a_, v_, r_: net.correction(t_, w_, a_, v_, r_, psi), x, psi, False
            )
            self.assertLess(float((res_fl - res_train[:, 0]).abs().max()) / scale, 1e-11)

            # Period M: jet correction is exactly tau * trunk (value and tau-derivative)
            d = fl.forward_operator(corr_fn, x, A=A, drift=drift, dims=dims, grad=True)
            corr_ref = net.correction(x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4], psi)
            self.assertLess(float((d.value[:, 0] - corr_ref[:, 0]).abs().max()), 1e-13)
            self.assertLess(float((d.grad[:, 0, 0] - grads_ag["V_tau"][:, 0]).abs().max()), 1e-11)

            # wmax block: V_ww via A = 2 on dims=[1]
            d_ww = fl.forward_operator(
                corr_fn, x, A=torch.full((1,), 2.0, dtype=x.dtype), dims=[1], grad=False
            )
            self.assertLess(float((d_ww.lap[:, 0] - grads_ag["V_ww"][:, 0]).abs().max()), 1e-11)

            # a0 block: homogeneity residual R - w R_w
            d_a0 = fl.forward_operator(corr_fn, x, A=torch.zeros(1, dtype=x.dtype), dims=[1], grad=True)
            homog_fl = d_a0.value[:, 0] - x[:, 1] * d_a0.grad[:, 0, 1]
            homog_ag = corr_ref[:, 0] - x[:, 1] * grads_ag["V_w"][:, 0]
            self.assertLess(float((homog_fl - homog_ag).abs().max()), 1e-11)

    def test_fltorch_lm_objective_matches_loss_and_guard_restores(self) -> None:
        import fltorch as fl

        hhw = HestonHWParams(rho_vr=0.35)
        model = self._perturbed_float64_model(hhw, seed=11)
        coef = {"interior": 1.0, "w0": 2.0, "wmax": 1.0}
        data_coef = {"terminal": 25.0, "a0": 10.0, "zero": 20.0}
        gen = torch.Generator(device="cpu").manual_seed(5)

        for k in (2, 1):
            net = model.period_nets[str(k)]
            pde_sizes, pde_t = model._pde_rows(k, 48, gen, coef)
            data_sizes, data_t = model._data_rows(k, 40, gen, data_coef=data_coef, n_gamma=11)
            pde_t, data_t = pde_t.double(), data_t.double()

            residuals = model._build_lm_residuals(k, pde_sizes, pde_t, data_sizes, data_t)
            with torch.no_grad():
                blocks = residuals()
            self.assertEqual(set(blocks), {"pde", "wmax", "term", "a0", "zero"})
            self.assertEqual(blocks["pde"].shape, (pde_sizes[0] + pde_sizes[1],))
            self.assertEqual(blocks["wmax"].shape, (pde_sizes[2],))
            self.assertEqual(blocks["term"].shape, (data_sizes[0],))
            lm_obj = sum(float(b.square().mean()) for b in blocks.values())
            loss_ref, _, _ = model._loss(
                k, pde_t, data_t, n_wmax=pde_sizes[-1], data_sizes=data_sizes, create_graph=False
            )
            rel = abs(lm_obj - float(loss_ref)) / float(loss_ref)
            self.assertLess(rel, 1e-11, f"period {k} LM objective vs _loss rel err {rel:.2e}")

            # The layerwise LinearTape Jacobian (branch + trunk) passes fltorch's own autograd check
            net.requires_grad_(True)
            opt = fl.LevenbergMarquardt(net, solver="woodbury", jacobian="layerwise")
            info = opt.step(residuals)
            self.assertEqual(opt.jacobian, "layerwise")
            self.assertTrue(math.isfinite(info.loss))
            self.assertAlmostEqual(info.previous_loss, lm_obj, delta=1e-10 * lm_obj)
            net.requires_grad_(False)

        # Monotonic safety guard: a worse held-out loss restores the pre-LM weights exactly
        from unittest import mock

        k = 1
        net = model.period_nets[str(k)]
        held_sizes, held_pde = model._pde_rows(k, 32, gen, coef)
        held_dsizes, held_data = model._data_rows(k, 32, gen, data_coef=data_coef, n_gamma=11)
        from pinnsurance.models.pino import _PINOPool

        held = _PINOPool(32, held_sizes, held_dsizes, held_pde.double(), held_data.double())
        before = {n: t.clone() for n, t in net.state_dict().items()}
        fake = [
            {"loss": 1.0, "pde_rmse": 1.0, "term_rmse": 1.0},
            {"loss": 2.0, "pde_rmse": 1.0, "term_rmse": 1.0},
        ]
        with mock.patch.object(model, "_metrics", side_effect=fake):
            info = model._run_fltorch_lm_polish(
                k, held, data_coef, coef, 11, gen, lm_steps=2, lm_n_pde=32, lm_n_term=32
            )
        self.assertGreaterEqual(info["lm_accepted_steps"], 1)
        self.assertFalse(info["lm_selected"])
        self.assertEqual(info["metrics"]["loss"], 1.0)
        for name, t in net.state_dict().items():
            self.assertTrue(torch.equal(t, before[name]), name)

    def test_fltorch_lm_polish_layerwise_and_monotonic_cpu(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2)
        hhw = HestonHWParams()
        model = GMWBPINO(
            contract=contract,
            hhw_params=hhw,
            hidden_dim=24,
            num_layers=2,
            branch_hidden=24,
            device="cpu",
        )
        keys_before = list(model.period_nets.state_dict().keys())
        hist = model.fit(
            first_period_steps=40,
            warm_period_steps=40,
            batch_size=64,
            lr=3e-3,
            min_lr=1e-4,
            use_cuda_graph=False,
            log_every=0,
            seed=2026,
            lm_steps=4,
            lm_n_pde=64,
            lm_n_term=64,
        )
        # state_dict layout is unchanged by v3 (old checkpoints keep loading)
        self.assertEqual(list(model.period_nets.state_dict().keys()), keys_before)

        for k in (2, 1):  # Period M (tau * trunk) and Period M-1
            p = hist["periods"][k]
            self.assertNotEqual(p["lm_jacobian_mode"], "autograd")
            self.assertEqual(p["lm_jacobian_mode"], "layerwise")
            self.assertEqual(p["lm_fallback_warnings"], [])
            self.assertIsNone(p["lm_failure"])
            self.assertGreaterEqual(p["lm_steps_run"], 1)
            self.assertLessEqual(p["lm_steps_run"], 4)
            self.assertLessEqual(p["lm_accepted_steps"], p["lm_steps_run"])
            self.assertIsInstance(p["lm_selected"], bool)
            self.assertTrue(math.isfinite(p["pre_lm_val_loss"]))
            self.assertTrue(math.isfinite(p["val_loss_final"]))
            # Monotonic non-degradation guarantee of the LM polish
            self.assertLessEqual(p["val_loss_final"], p["pre_lm_val_loss"])
            if p["lm_selected"]:
                self.assertLess(p["lm_val_loss"], p["pre_lm_val_loss"])
                self.assertAlmostEqual(p["val_loss_final"], p["lm_val_loss"], places=12)
            else:
                self.assertAlmostEqual(p["val_loss_final"], p["pre_lm_val_loss"], places=12)
            # pre-LM loss is the Adam + RAD + EMA selection result
            expected_pre = p["ema_val_loss"] if p["ema_selected"] else p["raw_val_loss"]
            self.assertAlmostEqual(p["pre_lm_val_loss"], expected_pre, places=10)
            self.assertLess(p["val_loss_final"], p["val_loss_initial"])
            # LM training objective never increases (accepted steps only)
            losses = p["lm_train_losses"]
            self.assertTrue(all(b <= a for a, b in zip(losses, losses[1:])))

        psi_test = np.array([0.015, 0.10, 0.10, 65.0, -0.70], dtype=np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "pino_lm.pt"
            model.save(ckpt_path)
            loaded = GMWBPINO.load(ckpt_path, device="cpu")
        self.assertEqual(
            loaded.history["periods"][1]["lm_jacobian_mode"], hist["periods"][1]["lm_jacobian_mode"]
        )
        for t_eval, w_eval in ((0.0, 1.0), (0.5, 5.2), (1.0, 0.8), (1.5, 1.2)):
            v1 = model.eval_value(t_eval, w_eval, 1.0, 0.04, 0.03, psi_test)
            v2 = loaded.eval_value(t_eval, w_eval, 1.0, 0.04, 0.03, psi_test)
            self.assertTrue(math.isfinite(v1))
            self.assertAlmostEqual(v1, v2, places=6)


if __name__ == "__main__":
    unittest.main()

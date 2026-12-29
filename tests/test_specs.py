"""Unit tests for unified mathematical specifications in pinnsurance.specs."""

import math
import unittest

import numpy as np
import torch

from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    PINOParamRanges,
    asymptotic_slope_batch_torch,
    asymptotic_slopes,
    build_candidate_withdrawals,
    get_device,
    gompertz_mortality,
    price_error_bps,
    relative_error_bps,
    set_seed,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)


class TestSpecs(unittest.TestCase):
    def test_contract_defaults_and_feller(self) -> None:
        c = GMWBContract()
        self.assertAlmostEqual(c.dt, 1.0)
        self.assertAlmostEqual(c.g_step, 0.10)
        self.assertEqual(len(c.anniversary_times), 10)
        self.assertAlmostEqual(c.anniversary_times[0], 1.0)
        self.assertAlmostEqual(c.anniversary_times[-1], 10.0)

        bs = BlackScholesParams()
        self.assertAlmostEqual(bs.r, 0.03)
        self.assertAlmostEqual(bs.sigma, 0.20)
        self.assertAlmostEqual(bs.mortality_rate, 0.0)

        hhw = HestonHWParams()
        self.assertTrue(hhw.feller_satisfied())
        corr = hhw.correlation_matrix()
        eigvals = np.linalg.eigvalsh(corr)
        self.assertTrue(np.all(eigvals > 0.0))

        mort = MortalityParams()
        self.assertTrue(mort.feller_satisfied())
        self.assertAlmostEqual(mort.theta_mu(0.0), mort.mu_bar0)

        bounds = DomainBounds()
        self.assertLess(bounds.w_min, bounds.w_max)
        self.assertLess(bounds.v_min, bounds.v_max)

    def test_payoffs_numpy_and_torch_parity(self) -> None:
        w = np.array([0.0, 0.05, 0.5, 1.2])
        a = np.array([1.0, 0.08, 0.5, 0.4])
        g = 0.10
        k = 0.10

        gamma = np.array([0.0, 0.05, 0.10, 0.30])
        cf_np = withdrawal_cashflow(gamma, g, k)
        cf_pt = withdrawal_cashflow(torch.tensor(gamma), g, k).numpy()
        np.testing.assert_allclose(cf_np, cf_pt, atol=1e-12)
        np.testing.assert_allclose(cf_np, [0.0, 0.05, 0.10, 0.28], atol=1e-12)

        sp_np = surrender_payoff(w, a, g, k)
        sp_pt = surrender_payoff(torch.tensor(w), torch.tensor(a), g, k).numpy()
        np.testing.assert_allclose(sp_np, sp_pt, atol=1e-12)
        # w=0 -> 0; w=0.05<=min(0.1,0.08)=0.08 -> 0.05; w=0.5, free=0.1 -> 0.46; w=1.2, free=0.1 -> 1.09
        np.testing.assert_allclose(sp_np, [0.0, 0.05, 0.46, 1.09], atol=1e-12)

        tp_np = terminal_payoff(w, a, g, k)
        tp_pt = terminal_payoff(torch.tensor(w), torch.tensor(a), g, k).numpy()
        np.testing.assert_allclose(tp_np, tp_pt, atol=1e-12)
        # a=1.0 -> 0.91; a=0.08 -> 0.08; a=0.5 -> 0.46 vs w=0.5 -> 0.5; w=1.2 -> 1.2
        np.testing.assert_allclose(tp_np, [0.91, 0.08, 0.50, 1.20], atol=1e-12)

    def test_asymptotic_slopes(self) -> None:
        c = GMWBContract()
        s = asymptotic_slopes(c)
        self.assertTrue(np.isnan(s[0]))
        self.assertAlmostEqual(s[10], 1.0)
        self.assertAlmostEqual(s[9], max(math.exp(-0.015), 0.90))
        self.assertAlmostEqual(s[1], max(math.exp(-9 * 0.015), 0.90))
        self.assertGreaterEqual(s[1], 0.90)

        alpha_t = torch.tensor([0.015, 0.030], dtype=torch.float64)
        kappa_t = torch.tensor([0.10, 0.05], dtype=torch.float64)
        s1_t = asymptotic_slope_batch_torch(1, 10, 1.0, alpha_t, kappa_t)
        self.assertAlmostEqual(s1_t[0].item(), s[1], places=12)
        # For alpha=0.030, kappa=0.05: exp(-9*0.03)=0.7634 < 0.95 -> floor binds at 0.95
        self.assertAlmostEqual(s1_t[1].item(), 0.95, places=12)

    def test_candidate_withdrawals_contain_kinks(self) -> None:
        w = np.array([0.0, 0.35, 1.5])
        a = np.array([0.8, 0.60, 0.5])
        g = 0.10
        cand_np = build_candidate_withdrawals(w, a, g, n_grid=41)
        cand_pt = build_candidate_withdrawals(torch.tensor(w), torch.tensor(a), g, n_grid=41).numpy()
        self.assertEqual(cand_np.shape, (3, 41))
        np.testing.assert_allclose(cand_np, cand_pt, atol=1e-12)
        for i in range(3):
            row = cand_np[i]
            self.assertTrue(np.all(np.diff(row) >= -1e-15))
            for expected in (0.0, min(g, a[i]), min(w[i], a[i]), a[i]):
                self.assertTrue(np.any(np.isclose(row, expected, atol=1e-12)))

    def test_pino_ranges_and_gompertz(self) -> None:
        ranges = PINOParamRanges()
        samples = ranges.sample_uniform(16, seed=42)
        norm_np = ranges.normalize(samples)
        rec_np = ranges.denormalize(norm_np)
        np.testing.assert_allclose(rec_np, samples, atol=1e-12)
        self.assertTrue(np.all(norm_np >= -1.0) and np.all(norm_np <= 1.0))

        samples_t = torch.tensor(samples, dtype=torch.float64)
        rec_t = ranges.denormalize(ranges.normalize(samples_t)).numpy()
        np.testing.assert_allclose(rec_t, samples, atol=1e-12)

        lam_np = gompertz_mortality(np.array([0.0, 5.0]), 60.0)
        lam_pt = gompertz_mortality(torch.tensor([0.0, 5.0], dtype=torch.float64), 60.0).numpy()
        np.testing.assert_allclose(lam_np, lam_pt, atol=1e-12)
        self.assertAlmostEqual(lam_np[0], 0.004, places=12)
        self.assertGreater(lam_np[1], lam_np[0])

    def test_helpers(self) -> None:
        set_seed(123)
        dev = get_device(prefer_cuda=False)
        self.assertEqual(dev.type, "cpu")
        self.assertAlmostEqual(price_error_bps(1.0125, 1.0100), 25.0)
        self.assertAlmostEqual(relative_error_bps(1.01, 1.00), 100.0)


if __name__ == "__main__":
    unittest.main()

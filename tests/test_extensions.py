"""CPU unit tests for actuarial product extensions and sensitivity/behavioral analysis."""

from __future__ import annotations

import math
from typing import Any
import unittest

import numpy as np
import torch

from pinnsurance.analysis import (
    run_behavioral_lapse_spectrum,
    run_mortality_longevity_bridge,
    run_rho_vr_sensitivity,
)
from pinnsurance.models.qvi_pinn import apply_impulse_operator
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.solvers.fd_2d_ratchet import (
    FD2DRatchetSolver,
    compare_gmwb_ratchet_glwb,
)
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    gompertz_mortality,
    price_error_bps,
    terminal_payoff,
)


class DummyQuadraticPINNStub:
    """CPU-only analytical smooth linear/quadratic stub matching BackwardQVIPINN's API."""

    def __init__(
        self,
        dim: int = 4,
        contract: GMWBContract | None = None,
        market_params: BlackScholesParams | HestonHWParams | None = None,
    ) -> None:
        self.dim = dim
        self.contract = contract if contract is not None else GMWBContract()
        if market_params is None:
            self.market_params: BlackScholesParams | HestonHWParams = (
                BlackScholesParams() if dim == 2 else HestonHWParams()
            )
        else:
            self.market_params = market_params
        self.mortality_params = None
        self.device = torch.device("cpu")

    def eval_value(
        self,
        t: Any,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        mu: Any = None,
    ) -> torch.Tensor:
        del v, mu
        w_t = torch.as_tensor(w, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        t_val = float(t)
        rem = max(self.contract.maturity - t_val, 0.0)
        if rem <= 1e-9:
            out = terminal_payoff(
                w_t, a_t, self.contract.g_step, self.contract.surrender_penalty
            )
            assert isinstance(out, torch.Tensor)
            return out

        r_base = (
            float(self.market_params.r)
            if isinstance(self.market_params, BlackScholesParams)
            else float(self.market_params.r0)
        )
        r_eff = (
            torch.as_tensor(r, dtype=torch.float32, device=self.device).clamp(min=0.005)
            if r is not None
            else torch.full_like(w_t, max(r_base, 0.005))
        )

        fee_disc = math.exp(-self.contract.fee_rate * rem)
        w_fee = fee_disc * w_t
        guar_disc = torch.exp(-0.5 * r_eff * rem)
        guar_pv = guar_disc * a_t
        quad_smooth = 0.02 * (rem / max(self.contract.maturity, 1.0)) * (a_t * a_t)
        val = 0.5 * (
            w_fee
            + guar_pv
            + torch.sqrt((w_fee - guar_pv) ** 2 + quad_smooth + 1e-12)
        )
        exhausted = (w_t <= 1e-7) & (a_t <= 1e-7)
        return torch.where(exhausted, torch.zeros_like(val), val)

    def policy_fn(
        self,
        k: int,
        w: Any,
        a: Any,
        v: Any = None,
        r: Any = None,
        mu: Any = None,
        n_gamma: int = 41,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_t = torch.as_tensor(w, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        v_t = (
            torch.as_tensor(v, dtype=torch.float32, device=self.device)
            if v is not None
            else None
        )
        r_t = (
            torch.as_tensor(r, dtype=torch.float32, device=self.device)
            if r is not None
            else None
        )
        mu_t = (
            torch.as_tensor(mu, dtype=torch.float32, device=self.device)
            if mu is not None
            else None
        )
        t_k = float(k * self.contract.dt)

        def _cont(wp: torch.Tensor, ap: torch.Tensor, *z: torch.Tensor) -> torch.Tensor:
            rz = z[1] if len(z) >= 2 else None
            return self.eval_value(t_k, wp, ap, r=rz)

        _, gamma, regime = apply_impulse_operator(
            _cont,
            w=w_t,
            a=a_t,
            contract=self.contract,
            v=v_t,
            r=r_t,
            mu=mu_t,
            n_gamma=n_gamma,
        )
        return gamma, regime == 3


class TestFD2DRatchetAndGLWB(unittest.TestCase):
    """Unit tests for FD2DRatchetSolver and compare_gmwb_ratchet_glwb."""

    def test_exact_parity_with_fd2d_solver(self) -> None:
        """FD2DRatchetSolver(enable_ratchet=False, glwb_mode=False) matches FD2DSolver < 1.0 bps."""
        contract = GMWBContract()
        bs = BlackScholesParams()

        for mort_age in (None, 65.0):
            ref = FD2DSolver(
                contract=contract,
                bs_params=bs,
                n_w=81,
                n_a=31,
                n_tau=20,
                mortality_age_x0=mort_age,
            ).solve()
            ext = FD2DRatchetSolver(
                contract=contract,
                bs_params=bs,
                n_w=81,
                n_a=31,
                n_tau=20,
                mortality_age_x0=mort_age,
                enable_ratchet=False,
                glwb_mode=False,
            ).solve()

            err_opt_bps = price_error_bps(ext.price_at_inception(), ref.price_at_inception())
            err_stat_bps = price_error_bps(
                ext.static_guaranteed_price(), ref.static_guaranteed_price()
            )
            self.assertLess(err_opt_bps, 1.0)
            self.assertLess(err_stat_bps, 1.0)

            w_pts = np.array([0.0, 0.5, 1.0, 1.8, 3.2], dtype=np.float64)
            a_pts = np.array([0.0, 0.4, 0.8, 1.0, 0.6], dtype=np.float64)
            for side in ("minus", "plus"):
                v_ref = ref.eval_value(3.0, w_pts, a_pts, side=side)
                v_ext = ext.eval_value(3.0, w_pts, a_pts, side=side)
                np.testing.assert_allclose(v_ext, v_ref, rtol=1e-11, atol=1e-11)

    def test_ratchet_monotonicity_vs_plain_fd2d(self) -> None:
        """Enabling the High-Water-Mark Ratchet strictly dominates plain GMWB."""
        contract = GMWBContract()
        bs = BlackScholesParams()

        plain_fd = FD2DSolver(
            contract=contract,
            bs_params=bs,
            n_w=81,
            n_a=31,
            n_tau=20,
            mortality_age_x0=65.0,
        ).solve()
        ratchet_low = FD2DRatchetSolver(
            contract=contract,
            bs_params=bs,
            n_w=81,
            n_a=41,
            n_tau=20,
            mortality_age_x0=65.0,
            enable_ratchet=True,
            ratchet_cap=1.5,
            glwb_mode=False,
        ).solve()
        ratchet_high = FD2DRatchetSolver(
            contract=contract,
            bs_params=bs,
            n_w=81,
            n_a=41,
            n_tau=20,
            mortality_age_x0=65.0,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
        ).solve()

        p_plain = plain_fd.price_at_inception()
        p_cap15 = ratchet_low.price_at_inception()
        p_cap20 = ratchet_high.price_at_inception()

        self.assertGreaterEqual(p_cap15, p_plain)
        self.assertGreater(p_cap20, p_plain)
        self.assertGreaterEqual(p_cap20, p_cap15 - 1e-6)

        # Also verify default grid monotonicity directly against FD2DSolver()
        p_default_plain = FD2DSolver().solve().price_at_inception()
        p_default_ratchet = FD2DRatchetSolver(enable_ratchet=True).solve().price_at_inception()
        self.assertGreaterEqual(p_default_ratchet, p_default_plain)

    def test_glwb_sanity_above_static_gmwb(self) -> None:
        """GLWB mode produces a finite price strictly above static GMWB at equal rate/horizon."""
        contract = GMWBContract(maturity=10.0, n_periods=10, guaranteed_rate=0.10)
        bs = BlackScholesParams()

        gmwb = FD2DRatchetSolver(
            contract=contract,
            bs_params=bs,
            n_w=71,
            n_a=31,
            n_tau=16,
            mortality_age_x0=65.0,
            enable_ratchet=False,
            glwb_mode=False,
        ).solve()
        glwb = FD2DRatchetSolver(
            contract=contract,
            bs_params=bs,
            n_w=71,
            n_a=31,
            n_tau=16,
            mortality_age_x0=65.0,
            enable_ratchet=False,
            glwb_mode=True,
        ).solve()

        gmwb_static = gmwb.static_guaranteed_price()
        glwb_static = glwb.static_guaranteed_price()
        glwb_opt = glwb.price_at_inception()

        self.assertTrue(math.isfinite(glwb_opt))
        self.assertTrue(math.isfinite(glwb_static))
        self.assertGreater(glwb_static, gmwb_static)
        self.assertGreater(glwb_opt, gmwb_static)
        self.assertGreaterEqual(glwb_opt, glwb_static - 1e-6)

        # Even at w = 0, lifetime guaranteed withdrawals keep V(0, w=0, a=1) strictly positive
        v_w0 = float(glwb.eval_value(0.0, 0.0, 1.0))
        self.assertGreater(v_w0, 0.5)

    def test_compare_gmwb_ratchet_glwb_smoke(self) -> None:
        """Smoke test compare_gmwb_ratchet_glwb on compact 41x21x12 grid."""
        summary = compare_gmwb_ratchet_glwb(
            n_w=41,
            n_a=21,
            n_tau=12,
            mortality_age_x0=65.0,
            ratchet_cap=2.0,
            glwb_horizon=25.0,
            glwb_rate=0.05,
        )

        required_keys = {
            "plain_price",
            "plain_static_price",
            "ratchet_price",
            "ratchet_static_price",
            "ratchet_option_value_bps",
            "glwb_optimal_price",
            "glwb_static_price",
            "glwb_10y_optimal_price",
            "glwb_10y_static_price",
            "optimal_control_value_bps",
            "products",
            "value_slices",
        }
        self.assertTrue(required_keys.issubset(summary.keys()))
        self.assertGreater(summary["ratchet_option_value_bps"], 0.0)
        self.assertGreater(summary["glwb_10y_optimal_price"], summary["plain_static_price"])
        self.assertTrue(math.isfinite(summary["glwb_optimal_price"]))
        self.assertTrue(math.isfinite(summary["glwb_static_price"]))

        slices = summary["value_slices"]
        self.assertEqual(slices["w_grid"].shape, (101,))
        for key in ("plain_gmwb", "ratchet_gmwb", "glwb_lifetime", "glwb_10y"):
            arr = slices[key]
            self.assertEqual(arr.shape, (101,))
            self.assertTrue(np.all(np.isfinite(arr)))
            # Monotone non-decreasing in wealth w (up to tiny spline tolerance)
            self.assertTrue(np.all(np.diff(arr) >= -1e-4))


class TestSensitivityAndBehavioralAnalysisCPU(unittest.TestCase):
    """CPU-only smoke tests for sensitivity, longevity bridge, and behavioral lapse spectrum."""

    def test_run_rho_vr_sensitivity_cpu(self) -> None:
        contract = GMWBContract(maturity=5.0, n_periods=5, guaranteed_rate=0.20)
        out = run_rho_vr_sensitivity(
            rho_vr_values=(-0.25, 0.0, 0.25),
            contract=contract,
            n_reg=300,
            n_oos=400,
            substeps_per_year=4,
            seed=6100,
            device="cpu",
        )

        self.assertEqual(out["rho_vr_values"], [-0.25, 0.0, 0.25])
        self.assertEqual(len(out["results"]), 3)
        for row in out["results"]:
            for key in (
                "rho_vr",
                "min_eig",
                "lsm_reg_price",
                "oos_price",
                "oos_se",
                "static_price",
                "static_se",
                "optimal_gain_bps",
            ):
                self.assertIn(key, row)
                self.assertTrue(math.isfinite(float(row[key])))
            self.assertGreater(row["min_eig"], 0.0)
            self.assertGreater(row["oos_price"], 0.0)
            self.assertGreaterEqual(row["oos_se"], 0.0)

        # Invalid non-positive-definite rho_vr must raise ValueError
        with self.assertRaises(ValueError):
            run_rho_vr_sensitivity(
                rho_vr_values=(0.95,),
                contract=contract,
                n_reg=100,
                n_oos=100,
                substeps_per_year=2,
                device="cpu",
            )

    def test_run_mortality_longevity_bridge_cpu(self) -> None:
        contract = GMWBContract(maturity=5.0, n_periods=5, guaranteed_rate=0.20)
        out = run_mortality_longevity_bridge(
            contract=contract,
            age_x0=65.0,
            sigma_mu_values=(0.0, 0.02, 0.04),
            n_reg=300,
            n_oos=400,
            substeps_per_year=4,
            seed=6200,
            device="cpu",
        )

        expected_mu0 = float(gompertz_mortality(0.0, 65.0))
        self.assertAlmostEqual(out["mu_init"], expected_mu0, places=12)
        self.assertEqual(len(out["results"]), 3)

        r0, r1, r2 = out["results"]
        self.assertEqual(r0["dim"], 4)
        self.assertAlmostEqual(r0["longevity_vol_premium_bps"], 0.0, places=10)
        self.assertEqual(r1["dim"], 5)
        self.assertEqual(r2["dim"], 5)
        for row in out["results"]:
            self.assertTrue(math.isfinite(row["oos_price"]))
            self.assertTrue(math.isfinite(row["longevity_vol_premium_bps"]))
            self.assertGreater(row["oos_price"], 0.0)

    def test_run_behavioral_lapse_spectrum_cpu(self) -> None:
        contract = GMWBContract()
        hhw = HestonHWParams(mortality_age_x0=65.0)
        stub = DummyQuadraticPINNStub(dim=4, contract=contract, market_params=hhw)

        out = run_behavioral_lapse_spectrum(
            pinn_model=stub,
            dim=4,
            contract=contract,
            params=hhw,
            n_paths=500,
            substeps_per_year=4,
            logit_temperature=0.02,
            n_gamma=21,
            seed=6300,
            device="cpu",
        )

        self.assertEqual(out["dim"], 4)
        self.assertEqual(out["n_paths"], 500)
        self.assertAlmostEqual(out["logit_temperature"], 0.02, places=12)
        self.assertIn("cost_of_rationality_bps", out)
        self.assertIn("rational_vs_logit_bps", out)

        expected_policies = {
            "static_guaranteed",
            "naive_lapse",
            "behavioral_logit",
            "optimal_qvi",
        }
        self.assertEqual(set(out["policies"].keys()), expected_policies)

        for name, pinfo in out["policies"].items():
            self.assertTrue(math.isfinite(pinfo["price"]), msg=f"Non-finite price for {name}")
            self.assertGreaterEqual(pinfo["std_err"], 0.0)
            fracs = pinfo["regime_fractions"]
            self.assertAlmostEqual(sum(fracs.values()), 1.0, places=6)

        p_opt = out["policies"]["optimal_qvi"]["price"]
        se_opt = out["policies"]["optimal_qvi"]["std_err"]
        p_stat = out["policies"]["static_guaranteed"]["price"]
        se_stat = out["policies"]["static_guaranteed"]["std_err"]
        combined_se = math.hypot(se_opt, se_stat)
        self.assertGreaterEqual(p_opt, p_stat - 3.0 * max(combined_se, 1e-6))

        # Reproducibility check for seeded behavioral_logit sampling
        out_repeat = run_behavioral_lapse_spectrum(
            pinn_model=stub,
            dim=4,
            contract=contract,
            params=hhw,
            n_paths=500,
            substeps_per_year=4,
            logit_temperature=0.02,
            n_gamma=21,
            seed=6300,
            device="cpu",
        )
        self.assertAlmostEqual(
            out["policies"]["behavioral_logit"]["price"],
            out_repeat["policies"]["behavioral_logit"]["price"],
            places=12,
        )
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()

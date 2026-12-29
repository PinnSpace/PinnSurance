"""CPU unit tests for full Hessian cross-Greeks and SR 11-7 PDE validation."""

from __future__ import annotations

import json
import math
import unittest

import torch

from pinnsurance.analysis.higher_greeks import (
    compare_greeks_with_fd,
    compute_full_hessian_greeks,
    format_sr11_7_report,
    validate_model_pde_sr11_7,
    validate_sr11_7_interior,
    validate_sr11_7_multi_period,
)
from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN
from pinnsurance.models.pde_ops import (
    bs_2d_pde_residual,
    heston_hw_4d_pde_residual,
    heston_hw_mort_5d_pde_residual,
)
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
)


def _smooth_poly_5d(coords: torch.Tensor) -> torch.Tensor:
    """Analytic polynomial + smooth cross-term test function on (tau, w, a, v, r, mu)."""
    return _smooth_poly_eval(
        coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3], coords[:, 4], coords[:, 5]
    )


def _smooth_poly_eval(tau, w, a, v, r, mu):
    """Componentwise analytic polynomial + smooth cross-term test function."""
    return (
        1.2
        - 0.35 * tau
        + 0.25 * tau * tau
        + 0.8 * w
        + 0.45 * w * w
        + 0.15 * w * w * w
        + 0.6 * a
        - 0.30 * a * a
        + 0.70 * w * a
        + 0.50 * v
        + 0.40 * v * v
        - 0.65 * w * v
        + 0.90 * r
        - 0.55 * r * r
        + 0.85 * w * r
        + 0.75 * v * r
        + 0.30 * mu
        + 0.60 * mu * mu
        - 0.45 * w * mu
        + 0.52 * v * mu
        - 0.38 * r * mu
        + 0.20 * torch.sin(w * a)
        + 0.15 * torch.exp(0.3 * w + 0.5 * v - 0.4 * r + 0.6 * mu)
    )


def _exact_greeks_5d(coords: torch.Tensor) -> dict[str, torch.Tensor]:
    """Closed-form derivatives of ``_smooth_poly_5d``."""
    tau = coords[:, 0]
    w = coords[:, 1]
    a = coords[:, 2]
    v = coords[:, 3]
    r = coords[:, 4]
    mu = coords[:, 5]

    s = torch.sin(w * a)
    c = torch.cos(w * a)
    e = torch.exp(0.3 * w + 0.5 * v - 0.4 * r + 0.6 * mu)

    val = _smooth_poly_5d(coords)
    # theta = -dV/dtau
    theta = -(-0.35 + 0.50 * tau)
    delta = (
        0.8
        + 0.90 * w
        + 0.45 * w * w
        + 0.70 * a
        - 0.65 * v
        + 0.85 * r
        - 0.45 * mu
        + 0.20 * a * c
        + 0.15 * 0.3 * e
    )
    gamma = 0.90 + 0.90 * w - 0.20 * a * a * s + 0.15 * 0.09 * e
    sens_a = 0.6 - 0.60 * a + 0.70 * w + 0.20 * w * c
    convex_a = -0.60 - 0.20 * w * w * s
    cross_wa = 0.70 + 0.20 * (c - w * a * s)

    vega_v = 0.50 + 0.80 * v - 0.65 * w + 0.75 * r + 0.52 * mu + 0.15 * 0.5 * e
    volga = 0.80 + 0.15 * 0.25 * e
    vanna = -0.65 + 0.15 * 0.15 * e

    rho = 0.90 - 1.10 * r + 0.85 * w + 0.75 * v - 0.38 * mu + 0.15 * (-0.4) * e
    rate_convexity = -1.10 + 0.15 * 0.16 * e
    cross_wr = 0.85 + 0.15 * (-0.12) * e
    cross_vr = 0.75 + 0.15 * (-0.20) * e

    mort_sens = 0.30 + 1.20 * mu - 0.45 * w + 0.52 * v - 0.38 * r + 0.15 * 0.6 * e
    mort_convexity = 1.20 + 0.15 * 0.36 * e
    cross_wmu = -0.45 + 0.15 * 0.18 * e
    cross_vmu = 0.52 + 0.15 * 0.30 * e
    cross_rmu = -0.38 + 0.15 * (-0.24) * e

    return {
        "value": val,
        "theta": theta,
        "delta": delta,
        "gamma": gamma,
        "sens_a": sens_a,
        "convex_a": convex_a,
        "cross_wa": cross_wa,
        "vega_v": vega_v,
        "volga": volga,
        "vanna": vanna,
        "rho": rho,
        "rate_convexity": rate_convexity,
        "cross_wr": cross_wr,
        "cross_vr": cross_vr,
        "mort_sens": mort_sens,
        "mort_convexity": mort_convexity,
        "cross_wmu": cross_wmu,
        "cross_vmu": cross_vmu,
        "cross_rmu": cross_rmu,
    }


def _hw_zcb_price_and_dt(
    t: float,
    maturity: float,
    r: torch.Tensor,
    params: HestonHWParams,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Hull-White zero-coupon bond P(t, T; r) and exact dP/dt."""
    tau = maturity - t
    kr = params.kappa_r
    tr = params.theta_r
    sr = params.sigma_r

    exp_kt = math.exp(-kr * tau)
    b = (1.0 - exp_kt) / kr
    b_prime = exp_kt
    a = (tr - (sr * sr) / (2.0 * kr * kr)) * (b - tau) - (sr * sr) / (4.0 * kr) * (b * b)
    a_prime = (tr - (sr * sr) / (2.0 * kr * kr)) * (b_prime - 1.0) - (sr * sr) / (2.0 * kr) * b * b_prime

    price = torch.exp(a - b * r)
    # dP/dt = -dP/dtau = -(a' - b' * r) * P
    d_dt = -(a_prime - b_prime * r) * price
    return price, d_dt


def _cir_survival_and_dt(
    t: float,
    maturity: float,
    mu: torch.Tensor,
    params: MortalityParams,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CIR survival probability S(t, T; mu) and dS/dt for constant target (gompertz_b=0)."""
    tau = maturity - t
    km = params.kappa_mu
    mbar = params.mu_bar0
    sm = params.sigma_mu

    gam = math.sqrt(km * km + 2.0 * sm * sm)
    e_gt = math.exp(gam * tau)
    denom = (gam + km) * (e_gt - 1.0) + 2.0 * gam
    b = 2.0 * (e_gt - 1.0) / denom
    a = (2.0 * km * mbar / (sm * sm)) * math.log(
        2.0 * gam * math.exp(0.5 * (km + gam) * tau) / denom
    )
    # Riccati ODEs: B'(tau) = 1 - km*B - 0.5*sm^2*B^2, A'(tau) = -km*mbar*B
    b_prime = 1.0 - km * b - 0.5 * sm * sm * b * b
    a_prime = -km * mbar * b

    surv = torch.exp(a - b * mu)
    d_dt = -(a_prime - b_prime * mu) * surv
    return surv, d_dt


class TestHigherGreeks(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(12345)

    def test_exact_analytic_greeks_2d_4d_5d_fp64(self) -> None:
        n = 17
        x5 = torch.tensor(
            [
                [0.4 + 0.03 * i, 0.7 + 0.11 * i, 0.2 + 0.04 * i, 0.03 + 0.008 * i, 0.01 + 0.004 * i, 0.005 + 0.002 * i]
                for i in range(n)
            ],
            dtype=torch.float64,
        )
        x5_orig = x5.clone()

        # 5D check
        g5 = compute_full_hessian_greeks(_smooth_poly_5d, x5, dim=5, tau_idx=0)
        ref5 = _exact_greeks_5d(x5)
        self.assertTrue(torch.equal(x5, x5_orig), "input tensor x must not be mutated")
        self.assertEqual(set(g5.keys()), set(ref5.keys()))
        for name, expected in ref5.items():
            got = g5[name]
            self.assertEqual(got.shape, (n,), f"shape mismatch for {name} (broadcast bug check)")
            self.assertEqual(got.dtype, torch.float64)
            self.assertFalse(got.requires_grad)
            max_err = (got - expected).abs().max().item()
            self.assertLess(max_err, 1e-10, f"5D {name} max_err={max_err}")

        # 4D check (fix mu = 0.01)
        mu_const = 0.01
        x4 = x5[:, :5].clone()

        def fn4(c: torch.Tensor) -> torch.Tensor:
            return _smooth_poly_eval(c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4], mu_const).unsqueeze(-1)

        x5_for_4 = torch.cat([x4, torch.full((n, 1), mu_const, dtype=torch.float64)], dim=1)
        ref4 = _exact_greeks_5d(x5_for_4)
        g4 = compute_full_hessian_greeks(fn4, x4, dim=4, tau_idx=0)
        expected_4d_keys = {
            "value",
            "theta",
            "delta",
            "gamma",
            "sens_a",
            "convex_a",
            "cross_wa",
            "vega_v",
            "volga",
            "vanna",
            "rho",
            "rate_convexity",
            "cross_wr",
            "cross_vr",
        }
        self.assertEqual(set(g4.keys()), expected_4d_keys)
        for name in expected_4d_keys:
            self.assertEqual(g4[name].shape, (n,))
            max_err = (g4[name] - ref4[name]).abs().max().item()
            self.assertLess(max_err, 1e-10, f"4D {name} max_err={max_err}")

        # 2D check (fix v, r, mu) + test tau_scalar insertion and non-zero tau_idx
        x2_state = x5[:, 1:3].clone()
        tau_val = 0.55

        def fn2_joint(c: torch.Tensor) -> torch.Tensor:
            # c has (tau, w, a)
            return _smooth_poly_eval(c[:, 0], c[:, 1], c[:, 2], 0.04, 0.03, 0.01)

        x5_for_2 = torch.cat(
            [
                torch.full((n, 1), tau_val, dtype=torch.float64),
                x2_state,
                torch.tensor([[0.04, 0.03, 0.01]], dtype=torch.float64).expand(n, -1),
            ],
            dim=1,
        )
        ref2 = _exact_greeks_5d(x5_for_2)
        g2 = compute_full_hessian_greeks(
            fn2_joint, x2_state, dim=2, include_tau=True, tau_scalar=tau_val
        )
        expected_2d_keys = {"value", "theta", "delta", "gamma", "sens_a", "convex_a", "cross_wa"}
        self.assertEqual(set(g2.keys()), expected_2d_keys)
        for name in expected_2d_keys:
            self.assertEqual(g2[name].shape, (n,))
            max_err = (g2[name] - ref2[name]).abs().max().item()
            self.assertLess(max_err, 1e-10, f"2D {name} max_err={max_err}")

    def test_float32_and_period_model_fn_t(self) -> None:
        n = 11
        state = torch.rand((n, 2), dtype=torch.float32) + 0.5

        def model_t(t: float, s: torch.Tensor) -> torch.Tensor:
            w, a = s[:, 0], s[:, 1]
            return math.exp(-0.2 * t) * (w * w + 0.5 * w * a + a * a)

        t_eval = 1.5
        g = compute_full_hessian_greeks(
            lambda s: model_t(t_eval, s),
            state,
            dim=2,
            include_tau=False,
            model_fn_t=model_t,
            t_eval=t_eval,
            dt_eps=1e-3,
        )
        self.assertIn("theta", g)
        for name, tensor in g.items():
            self.assertEqual(tensor.shape, (n,))
            self.assertEqual(tensor.dtype, torch.float32)
        expected_theta = -0.2 * model_t(t_eval, state)
        self.assertLess((g["theta"] - expected_theta).abs().max().item(), 1e-4)

    def test_compare_greeks_with_fd_nonlinear(self) -> None:
        n = 13
        x = torch.rand((n, 5), dtype=torch.float64) * 0.5 + 0.3

        def nonlinear_fn(c: torch.Tensor) -> torch.Tensor:
            tau, w, a, v, r = c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4]
            return (
                torch.sin(1.1 * w + 0.7 * a - 0.5 * tau)
                + torch.exp(0.4 * w * v - 0.3 * r)
                + 0.5 * torch.cos(0.9 * v + 1.2 * r) * (w + 0.2 * a)
            )

        diff_report = compare_greeks_with_fd(nonlinear_fn, x, dim=4, eps=1e-4)
        self.assertIn("vanna", diff_report)
        self.assertIn("volga", diff_report)
        self.assertIn("cross_vr", diff_report)
        self.assertIn("theta", diff_report)
        for name, errs in diff_report.items():
            self.assertLess(errs["max_abs_err"], 1e-6, f"FD mismatch for {name}: {errs}")

    def test_sr11_7_2d_black_scholes_exact(self) -> None:
        contract = GMWBContract(fee_rate=0.015, maturity=10.0)
        bs = BlackScholesParams(r=0.03, sigma=0.22, mortality_rate=0.0)
        maturity = 2.0
        strike = 1.0
        t_eval = 0.75
        root2 = math.sqrt(2.0)

        def bs_call(t: float, state: torch.Tensor) -> torch.Tensor:
            w = state[:, 0]
            tau = maturity - t
            vol_sqrt_t = bs.sigma * math.sqrt(tau)
            d1 = (torch.log(w / strike) + (bs.r - contract.fee_rate + 0.5 * bs.sigma**2) * tau) / vol_sqrt_t
            d2 = d1 - vol_sqrt_t
            nd1 = 0.5 * torch.erfc(-d1 / root2)
            nd2 = 0.5 * torch.erfc(-d2 / root2)
            return w * math.exp(-contract.fee_rate * tau) * nd1 - strike * math.exp(-bs.r * tau) * nd2

        def bs_call_theta(t: float, state: torch.Tensor) -> torch.Tensor:
            w = state[:, 0]
            tau = maturity - t
            vol_sqrt_t = bs.sigma * math.sqrt(tau)
            d1 = (torch.log(w / strike) + (bs.r - contract.fee_rate + 0.5 * bs.sigma**2) * tau) / vol_sqrt_t
            d2 = d1 - vol_sqrt_t
            nd1 = 0.5 * torch.erfc(-d1 / root2)
            nd2 = 0.5 * torch.erfc(-d2 / root2)
            pdf_d1 = torch.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
            return (
                -w * math.exp(-contract.fee_rate * tau) * pdf_d1 * bs.sigma / (2.0 * math.sqrt(tau))
                + contract.fee_rate * w * math.exp(-contract.fee_rate * tau) * nd1
                - bs.r * strike * math.exp(-bs.r * tau) * nd2
            )

        diag_exact = validate_model_pde_sr11_7(
            bs_call,
            dim=2,
            t_eval=t_eval,
            contract=contract,
            bs_params=bs,
            n_points=256,
            theta_fn=bs_call_theta,
            dtype=torch.float64,
        )
        self.assertLess(diag_exact["pde_residual_rms"], 1e-9)
        self.assertTrue(diag_exact["passed_basic_bounds"])
        self.assertEqual(len(diag_exact["worst_points"]), 5)
        # Ensure JSON serializability
        json.dumps(diag_exact)

        # Also verify centered FD time derivative path (theta_fn=None)
        diag_fd = validate_model_pde_sr11_7(
            bs_call,
            dim=2,
            t_eval=t_eval,
            contract=contract,
            bs_params=bs,
            n_points=128,
            theta_fn=None,
            dt_eps=1e-5,
            dtype=torch.float64,
        )
        self.assertLess(diag_fd["pde_residual_rms"], 1e-8)

    def test_sr11_7_4d_heston_hw_exact_and_pde_ops_parity(self) -> None:
        contract = GMWBContract(fee_rate=0.015, maturity=10.0)
        hhw = HestonHWParams(
            v0=0.04,
            kappa_v=2.0,
            theta_v=0.04,
            xi=0.30,
            r0=0.03,
            kappa_r=0.50,
            theta_r=0.03,
            sigma_r=0.015,
            rho_sv=-0.70,
            rho_sr=0.20,
            rho_vr=0.15,
        )
        maturity = 3.0
        t_eval = 1.1

        # 1) Exact analytical solution V(t, w, a, v, r) = w * exp(-alpha*(T-t)) + P_HW(t, T; r)
        def model_4d(t: float, state: torch.Tensor) -> torch.Tensor:
            w, r = state[:, 0], state[:, 3]
            tau = maturity - t
            zcb, _ = _hw_zcb_price_and_dt(t, maturity, r, hhw)
            return w * math.exp(-contract.fee_rate * tau) + zcb

        def theta_4d(t: float, state: torch.Tensor) -> torch.Tensor:
            w, r = state[:, 0], state[:, 3]
            tau = maturity - t
            _, zcb_dt = _hw_zcb_price_and_dt(t, maturity, r, hhw)
            return contract.fee_rate * w * math.exp(-contract.fee_rate * tau) + zcb_dt

        diag = validate_model_pde_sr11_7(
            model_4d,
            dim=4,
            t_eval=t_eval,
            contract=contract,
            hhw_params=hhw,
            n_points=256,
            theta_fn=theta_4d,
            dtype=torch.float64,
        )
        self.assertLess(diag["pde_residual_rms"], 1e-8)
        self.assertTrue(diag["passed_basic_bounds"])

        # 2) Parity with pde_ops.heston_hw_4d_pde_residual on a rich nonlinear function
        # exercising ALL 3 correlation terms (rho_sv, rho_sr, rho_vr) + drift + discounting.
        def rich_4d_joint(coords: torch.Tensor) -> torch.Tensor:
            tau, w, a, v, r = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3], coords[:, 4]
            return (
                torch.exp(-0.2 * tau)
                * (0.5 * w * w * torch.exp(0.8 * v - 1.2 * r) + 0.3 * w * v * r + 0.1 * a * w)
            )

        def rich_4d_pos(tau, w, a, v, r):
            return rich_4d_joint(torch.cat([tau, w, a, v, r], dim=1))

        # Verify residual matches pde_ops.heston_hw_4d_pde_residual identically
        period_t_end = 2.0
        diag_joint = validate_model_pde_sr11_7(
            rich_4d_joint,
            dim=4,
            t_eval=t_eval,
            contract=contract,
            hhw_params=hhw,
            n_points=64,
            period_t_end=period_t_end,
            dtype=torch.float64,
        )
        # Re-evaluate pde_ops on the exact same Sobol points
        sobol = torch.quasirandom.SobolEngine(dimension=4, scramble=True, seed=2026)
        u = 0.05 + 0.90 * sobol.draw(64).to(torch.float64)
        b = DomainBounds()
        lo = torch.tensor([b.w_min, b.a_min, b.v_min, b.r_min], dtype=torch.float64)
        hi = torch.tensor([b.w_max, b.a_max, b.v_max, b.r_max], dtype=torch.float64)
        pts = lo + u * (hi - lo)
        tau_col = torch.full((64, 1), period_t_end - t_eval, dtype=torch.float64)
        res_ops, _, _ = heston_hw_4d_pde_residual(
            rich_4d_pos,
            tau_col,
            pts[:, 0:1],
            pts[:, 1:2],
            pts[:, 2:3],
            pts[:, 3:4],
            contract.fee_rate,
            hhw,
            create_graph=False,
        )
        ops_rms = torch.sqrt(torch.mean(res_ops.square())).item()
        self.assertAlmostEqual(diag_joint["pde_residual_rms"], ops_rms, places=11)

    def test_sr11_7_5d_cir_mortality_exact_and_pde_ops_parity(self) -> None:
        # 1) Exact analytical 5D solution with CIR mortality (constant target gompertz_b=0)
        # and alpha=0 so V(t, w, a, v, r, mu) = w + P_HW(t, T; r) * S_CIR(t, T; mu)
        # satisfies dV/dt + L_5D V - (r + mu) V + mu * w = 0 identically!
        contract_zero_fee = GMWBContract(fee_rate=0.0, maturity=10.0)
        hhw = HestonHWParams(rho_sv=-0.70, rho_sr=0.20, rho_vr=0.10)
        mort_const = MortalityParams(
            mu0=0.008, mu_bar0=0.010, gompertz_b=0.0, kappa_mu=0.50, sigma_mu=0.02
        )
        maturity = 4.0
        t_eval = 1.25

        def model_5d(t: float, state: torch.Tensor) -> torch.Tensor:
            w, r, mu = state[:, 0], state[:, 3], state[:, 4]
            zcb, _ = _hw_zcb_price_and_dt(t, maturity, r, hhw)
            surv, _ = _cir_survival_and_dt(t, maturity, mu, mort_const)
            return w + zcb * surv

        def theta_5d(t: float, state: torch.Tensor) -> torch.Tensor:
            r, mu = state[:, 3], state[:, 4]
            zcb, zcb_dt = _hw_zcb_price_and_dt(t, maturity, r, hhw)
            surv, surv_dt = _cir_survival_and_dt(t, maturity, mu, mort_const)
            return zcb_dt * surv + zcb * surv_dt

        diag_5d = validate_model_pde_sr11_7(
            model_5d,
            dim=5,
            t_eval=t_eval,
            contract=contract_zero_fee,
            hhw_params=hhw,
            mort_params=mort_const,
            n_points=256,
            theta_fn=theta_5d,
            dtype=torch.float64,
        )
        self.assertLess(diag_5d["pde_residual_rms"], 1e-8)
        self.assertTrue(diag_5d["passed_basic_bounds"])
        self.assertIn("mort_sens", diag_5d["greeks_summary"])
        self.assertIn("mort_convexity", diag_5d["greeks_summary"])
        self.assertIn("cross_wmu", diag_5d["greeks_summary"])
        self.assertIn("cross_vmu", diag_5d["greeks_summary"])
        self.assertIn("cross_rmu", diag_5d["greeks_summary"])

        # 2) Parity with pde_ops.heston_hw_mort_5d_pde_residual with time-varying Gompertz target
        contract = GMWBContract(fee_rate=0.015, maturity=10.0)
        mort_gomp = MortalityParams(gompertz_b=0.085)
        period_t_end = 3.0

        def rich_5d_joint(coords: torch.Tensor) -> torch.Tensor:
            tau, w, a, v, r, mu = (
                coords[:, 0],
                coords[:, 1],
                coords[:, 2],
                coords[:, 3],
                coords[:, 4],
                coords[:, 5],
            )
            return torch.exp(-0.15 * tau) * (
                0.4 * w * w * torch.exp(0.6 * v - 0.9 * r - 2.0 * mu)
                + 0.25 * w * v * r
                + 0.5 * mu * mu * (1.0 + w)
                + 0.1 * a
            )

        def rich_5d_pos(tau, w, a, v, r, mu):
            return rich_5d_joint(torch.cat([tau, w, a, v, r, mu], dim=1))

        diag_joint_5d = validate_model_pde_sr11_7(
            rich_5d_joint,
            dim=5,
            t_eval=t_eval,
            contract=contract,
            hhw_params=hhw,
            mort_params=mort_gomp,
            n_points=64,
            period_t_end=period_t_end,
            dtype=torch.float64,
        )
        sobol = torch.quasirandom.SobolEngine(dimension=5, scramble=True, seed=2026)
        u = 0.05 + 0.90 * sobol.draw(64).to(torch.float64)
        b = DomainBounds()
        lo = torch.tensor([b.w_min, b.a_min, b.v_min, b.r_min, b.mu_min], dtype=torch.float64)
        hi = torch.tensor([b.w_max, b.a_max, b.v_max, b.r_max, b.mu_max], dtype=torch.float64)
        pts = lo + u * (hi - lo)
        tau_col = torch.full((64, 1), period_t_end - t_eval, dtype=torch.float64)
        res_ops, _, _ = heston_hw_mort_5d_pde_residual(
            rich_5d_pos,
            tau_col,
            pts[:, 0:1],
            pts[:, 1:2],
            pts[:, 2:3],
            pts[:, 3:4],
            pts[:, 4:5],
            contract.fee_rate,
            hhw,
            mort_gomp,
            period_t_end=period_t_end,
            create_graph=False,
        )
        ops_rms = torch.sqrt(torch.mean(res_ops.square())).item()
        self.assertAlmostEqual(diag_joint_5d["pde_residual_rms"], ops_rms, places=11)

        # Also verify 2D parity with bs_2d_pde_residual including non-zero mortality_rate
        bs_mort = BlackScholesParams(r=0.03, sigma=0.20, mortality_rate=0.012)

        def rich_2d_joint(coords: torch.Tensor) -> torch.Tensor:
            tau, w, a = coords[:, 0], coords[:, 1], coords[:, 2]
            return torch.exp(-0.1 * tau) * (0.3 * w * w + 0.2 * w * a + 0.5)

        def rich_2d_pos(tau, w, a):
            return rich_2d_joint(torch.cat([tau, w, a], dim=1))

        diag_joint_2d = validate_model_pde_sr11_7(
            rich_2d_joint,
            dim=2,
            t_eval=t_eval,
            contract=contract,
            bs_params=bs_mort,
            n_points=64,
            period_t_end=period_t_end,
            dtype=torch.float64,
        )
        sobol2 = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=2026)
        u2 = 0.05 + 0.90 * sobol2.draw(64).to(torch.float64)
        lo2 = torch.tensor([b.w_min, b.a_min], dtype=torch.float64)
        hi2 = torch.tensor([b.w_max, b.a_max], dtype=torch.float64)
        pts2 = lo2 + u2 * (hi2 - lo2)
        res_ops2, _, _ = bs_2d_pde_residual(
            rich_2d_pos,
            tau_col,
            pts2[:, 0:1],
            pts2[:, 1:2],
            contract.fee_rate,
            bs_mort,
            create_graph=False,
        )
        ops_rms2 = torch.sqrt(torch.mean(res_ops2.square())).item()
        self.assertAlmostEqual(diag_joint_2d["pde_residual_rms"], ops_rms2, places=11)

    def test_format_sr11_7_report(self) -> None:
        contract = GMWBContract(fee_rate=0.015)
        bs = BlackScholesParams(r=0.03, sigma=0.20, mortality_rate=0.0)
        maturity = 2.0

        def discounted_wealth(t: float, state: torch.Tensor) -> torch.Tensor:
            return state[:, 0] * math.exp(-contract.fee_rate * (maturity - t))

        diag = validate_model_pde_sr11_7(
            discounted_wealth,
            dim=2,
            t_eval=0.5,
            contract=contract,
            bs_params=bs,
            n_points=64,
            dtype=torch.float64,
        )
        report = format_sr11_7_report(diag)
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 100)
        self.assertIn("SR 11-7 PDE Validation Report", report)
        self.assertIn("PASS", report)
        self.assertIn("RMS Residual", report)
        self.assertIn("delta", report)
        self.assertIn("gamma", report)
        self.assertIn(f"{diag['pde_residual_rms']:.3e}", report)

    def test_worst_no_arb_violations_reported_and_fail_retained(self) -> None:
        # V = 5 - 0.2 w - 0.3 w^2 - 0.1 a is positive on the domain but violates all three checks:
        #   delta = -0.2 - 0.6 w (minimum at the largest w), gamma = -0.6, V_a = -0.1.
        n_points = 64

        def concave_decreasing(t: float, state: torch.Tensor) -> torch.Tensor:
            w, a = state[:, 0], state[:, 1]
            return 5.0 - 0.2 * w - 0.3 * w * w - 0.1 * a

        bounds = DomainBounds(w_max=3.0)
        diag = validate_model_pde_sr11_7(
            concave_decreasing,
            dim=2,
            t_eval=0.5,
            bounds=bounds,
            n_points=n_points,
            dtype=torch.float64,
        )

        self.assertEqual(diag["no_arb_checks"]["frac_v_nonneg"], 1.0)
        self.assertFalse(diag["passed_basic_bounds"])

        worst = json.loads(json.dumps(diag, allow_nan=False))["worst_no_arb_violations"]
        self.assertEqual(set(worst), {"delta", "gamma", "sens_a"})
        for entry in worst.values():
            self.assertEqual(set(entry), {"min_val", "n_violations", "coords"})
            self.assertEqual(set(entry["coords"]), {"w", "a"})
            self.assertEqual(entry["n_violations"], n_points)

        # Reported coordinates must be the evaluated point that attains the minimum delta.
        sobol = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=2026)
        u_w = 0.05 + 0.90 * sobol.draw(n_points).to(torch.float64)[:, 0]
        w_largest = float((bounds.w_min + u_w * (bounds.w_max - bounds.w_min)).max())
        self.assertAlmostEqual(worst["delta"]["coords"]["w"], w_largest, places=12)
        self.assertAlmostEqual(worst["delta"]["min_val"], -0.2 - 0.6 * w_largest, places=10)
        self.assertAlmostEqual(worst["gamma"]["min_val"], -0.6, places=10)
        self.assertAlmostEqual(worst["sens_a"]["min_val"], -0.1, places=10)

        report = format_sr11_7_report(diag)
        self.assertIn("## Worst No-Arbitrage Violations by Check", report)
        self.assertIn("| Check | Violations | Min Value | Coordinates |", report)
        for key, label in (("delta", "delta"), ("gamma", "gamma"), ("sens_a", "V_a")):
            entry = worst[key]
            coords = ", ".join(f"{k}={v:.4f}" for k, v in entry["coords"].items())
            self.assertIn(
                f"| {label} | {n_points} | `{entry['min_val']:.4e}` | `{coords}` |", report
            )
        self.assertIn("**FAIL**", report)
        self.assertNotIn("**PASS**", report)


class _AnalyticModel:
    """Period "networks" given by one closed-form value function."""

    def __init__(self, fn, dim=2, residual=0.0):
        self.dim, self.contract = dim, GMWBContract(maturity=3.0, n_periods=3)
        self.period_nets = {str(k): fn for k in (1, 2, 3)}
        if residual is not None:
            self._residual = lambda k, net, x, create_graph: (torch.full_like(x[:, 0], residual), None, None)

    def eval_value(self, t, w, a, v=None, r=None, mu=None, side="minus"):
        assert side == "minus"
        return self.period_nets["1"](torch.zeros_like(w), w, a)


class TestModelRiskGates(unittest.TestCase):
    def test_pde_gate(self) -> None:
        def value(t, state):  # increasing and convex, but no solution of the PDE
            return 1.0 + state[:, 0] + 0.1 * state[:, 0] ** 2 + state[:, 1]

        self.assertIs(validate_sr11_7_interior, validate_model_pde_sr11_7)
        run = lambda **kw: validate_model_pde_sr11_7(value, 2, t_eval=0.5, n_points=64, **kw)  # noqa: E731
        plain = run()
        self.assertTrue(plain["passed_basic_bounds"] and plain["passed_all_gates"])
        self.assertIsNone(plain["passed_pde_residual"])
        self.assertNotIn("PDE residual gate", format_sr11_7_report(plain))
        rms = plain["pde_residual_rms"]
        for limit, ok in ((1.01 * rms, True), (0.99 * rms, False)):
            diag = run(pde_rms_max=limit)
            for key in ("passed_pde_residual", "passed_basic_bounds", "passed_all_gates"):
                self.assertIs(diag[key], ok)
            self.assertIn("PASS" if ok else "FAIL", format_sr11_7_report(diag))
        for bad in (0.0, -1.0, math.nan):
            with self.assertRaises(ValueError):
                run(pde_rms_max=bad)

    def test_multi_period_flags(self) -> None:
        def good(tau, w, a, *z):
            return w + 0.5 * a + 0.05 * w**2

        res = validate_sr11_7_multi_period(_AnalyticModel(good), 2, n_points=32)
        json.dumps(res)
        self.assertEqual(len(res["slices"]), 3 * 5 * 2)
        self.assertEqual(len(res["anniversary_checks"]), 2 * 2)  # t_1 and t_2, two regions
        for key in ("passed_99pct", "passed_strict", "passed_pde_residual",
                    "passed_all_gates_99pct", "passed_all_gates"):
            self.assertIs(res[key], True)
        self.assertNotIn("gamma", " ".join(res["anniversary_checks"][0]["greeks"]))

        # Decreasing in `a` in the depleted corner only: invisible without that slice.
        def corner(tau, w, a, *z):
            return good(tau, w, a) - 2.0 * a * torch.exp(-((w / 0.1) ** 2))

        full = validate_sr11_7_multi_period(_AnalyticModel(corner), 2, n_points=128, periods=[2])
        self.assertFalse(full["passed_99pct"])
        self.assertEqual(full["summary"]["va"]["worst_at"]["region"], "depleted_corner")
        coords = full["summary"]["va"]["worst_at"]
        self.assertTrue(0.01 <= coords["w"] <= 0.3 and 0.01 <= coords["a"] <= 0.25)
        self.assertLess(full["summary"]["va"]["worst_value"], -1.0)

        # A residual above the limit, and one that cannot be evaluated, both close the gate.
        large = validate_sr11_7_multi_period(_AnalyticModel(good, residual=6e-3), 2, n_points=16)
        self.assertTrue(large["passed_strict"])
        self.assertIs(large["passed_pde_residual"], False)
        self.assertFalse(large["passed_all_gates"] or large["passed_all_gates_99pct"])
        self.assertEqual(large["summary"]["n_slices_failing_pde"], 30)
        missing = validate_sr11_7_multi_period(_AnalyticModel(good, residual=None), 2, n_points=16)
        self.assertIsNone(missing["passed_pde_residual"])
        self.assertFalse(missing["passed_all_gates"])
        ungated = validate_sr11_7_multi_period(
            _AnalyticModel(good, residual=None), 2, n_points=16, pde_rms_max=None)
        self.assertTrue(ungated["passed_all_gates"])

    def test_multi_period_99pct_rule_and_nan(self) -> None:
        def few(tau, w, a, *z):  # V_a = -1 for the largest a only
            return w - 2.0 * torch.relu(a - 0.944) + 1.0 * a

        options = dict(n_points=512, periods=[3], tau_slices=(0.5,), include_depleted_corner=False)
        res = validate_sr11_7_multi_period(_AnalyticModel(few), 2, **options)
        count = res["slices"][0]["greeks"]["va"]["n_violations"]
        self.assertTrue(1 <= count <= 5, count)
        self.assertTrue(res["passed_99pct"])
        self.assertFalse(res["passed_strict"])

        def broken(tau, w, a, *z):
            return w * torch.where(w > 2.0, math.nan, 1.0)

        res = validate_sr11_7_multi_period(_AnalyticModel(broken), 2, **options)
        self.assertGreater(res["slices"][0]["greeks"]["delta"]["n_violations"], 100)
        self.assertTrue(math.isnan(res["summary"]["delta"]["worst_value"]))

    def test_multi_period_on_networks(self) -> None:
        """All dimensions and periods; Greeks and residual agree with the forward-mode operators."""
        for dim in (2, 4, 5):
            torch.manual_seed(3)
            model = FLBackwardQVIPINN(
                dim, GMWBContract(maturity=2.0, n_periods=2), hidden_dim=8, num_layers=2, device="cpu"
            )
            res = validate_sr11_7_multi_period(model, dim, n_points=32, tau_slices=(0.25, 0.75))
            json.dumps(res)
            self.assertEqual(len(res["slices"]), 8)
            self.assertEqual({r["side"] for r in res["anniversary_checks"]}, {"minus"})
            for row in res["slices"]:
                self.assertTrue(math.isfinite(row["pde_rms"]))
                for name, key in (("delta", "delta"), ("gamma", "gamma")):
                    worst = row["greeks"][name]
                    g = model.eval_value_and_greeks(row["t"], **worst["worst_coords"])
                    self.assertAlmostEqual(g[key], worst["worst_value"], places=8)
            if dim == 2:  # the put ansatz of the last period is the exact solution
                last = [r for r in res["slices"] if r["period"] == 2]
                self.assertTrue(all(r["passed_strict"] and r["pde_rms"] < 1e-12 for r in last))

    def test_multi_period_arguments(self) -> None:
        model = _AnalyticModel(lambda tau, w, a: w)
        for kwargs in (dict(periods=[4]), dict(periods=[]), dict(tau_slices=(0.0,)), dict(n_points=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                validate_sr11_7_multi_period(model, 2, **kwargs)
        with self.assertRaises(ValueError):
            validate_sr11_7_multi_period(model, 4)
        with self.assertRaises(TypeError):
            validate_sr11_7_multi_period(object(), 2)


if __name__ == "__main__":
    unittest.main()

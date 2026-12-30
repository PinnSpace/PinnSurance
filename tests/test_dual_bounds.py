"""CPU unit tests for the Brown-Smith-Sun (2010) dual upper estimates."""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np
import torch

from pinnsurance.models.qvi_pinn import BackwardQVIPINN
from pinnsurance.sim.paths import simulate_paths
from pinnsurance.solvers.dual_bounds import (
    _apply_grid_impulse_control,
    _impulse_reference,
    _precompute_impulse_operator_tables,
    _compute_step_penalty,
    _ito_penalty,
    _lognormal_max_mean,
    _outer_increments,
    compute_dual_upper_bound,
    summarize_primal_dual_gap,
)
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    build_candidate_withdrawals,
    terminal_payoff,
)


class _SmoothOracle:
    """Bounded, wealth-dependent Greeks for every factor; not the Greeks of any value."""

    def eval_value_and_greeks(self, t, w, a, v=None, r=None, mu=None, side="plus"):
        z = torch.zeros_like(w)
        out = dict(delta=1 - 0.4 * torch.exp(-w), gamma=0.4 * torch.exp(-w))
        if v is not None:
            out.update(vega_v=torch.sin(2 * w) + a, rho=-w * torch.exp(-w) * (1 + r))
        if mu is not None:
            out["mort_sens"] = torch.cos(3 * w) * (1 + mu)
        return {name: x + z for name, x in out.items()}


def _penalty_case(dim, n, steps, *, periods=1, seed=11, r0=None, age=None, **contract):
    """Outer paths and the leading arguments of ``_ito_penalty`` for a one-year period."""
    c = GMWBContract(maturity=float(periods), n_periods=periods, **contract)
    if dim == 2:
        p = BlackScholesParams()
    else:
        p = HestonHWParams() if r0 is None else HestonHWParams(r0=r0)
    mp = MortalityParams() if dim == 5 else None
    outer = simulate_paths(
        dim, n, c, p, mp, substeps_per_year=steps, seed=seed, antithetic=False,
        mortality_age_x0=age, device="cpu", dtype=torch.float64, return_full_paths=True,
    )
    dw = _outer_increments(dim, p, steps, n, periods, seed, False, torch.device("cpu"), 1 / steps)
    return c, p, mp, outer, dw


class _ZeroValueStub:
    """Naive value oracle returning identically zero (zero-penalty perfect foresight)."""

    def eval_value(
        self,
        t: float,
        w: torch.Tensor | np.ndarray,
        a: torch.Tensor | np.ndarray,
        **kwargs,
    ) -> torch.Tensor | np.ndarray:
        del t, a, kwargs
        if isinstance(w, torch.Tensor):
            return torch.zeros_like(w)
        return np.zeros_like(np.asarray(w, dtype=np.float64))


class TestDualBounds(unittest.TestCase):
    """Unit tests for information-relaxation dual upper bounds on CPU."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = GMWBContract()
        cls.bs_params = BlackScholesParams()
        cls.fd_solver = FD2DSolver(
            contract=cls.contract,
            bs_params=cls.bs_params,
            n_w=81,
            n_a=26,
            n_tau=20,
        ).solve()
        cls.fd_price = cls.fd_solver.price_at_inception()

    def test_exact_oracle_near_zero_variance_2d(self) -> None:
        """With exact FD2DSolver oracle, dual upper bound matches FD within 10 bps and SE < 10 bps."""
        res = compute_dual_upper_bound(
            value_model=self.fd_solver,
            dim=2,
            contract=self.contract,
            params=self.bs_params,
            n_outer=32,
            n_inner=64,
            method="nested_mc",
            n_w=41,
            n_a=21,
            n_gamma=41,
            substeps_per_year=12,
            seed=4040,
            device="cpu",
            outer_chunk=8,
            val_batch_size=65536,
        )

        required_keys = {
            "method_used",
            "dim",
            "upper_bound",
            "std_err",
            "ci95_high",
            "n_outer",
            "n_inner",
            "n_w",
            "n_a",
            "n_gamma",
            "substeps_per_year",
            "use_mixed_innovations",
            "use_residual_interp",
            "use_exact_terminal_hedge",
            "nonfinite_greek_count",
            "mean_gap_bps",
            "ci95_gap_bps",
            "gap_bps",
            "elapsed_sec",
            "pathwise_bounds",
        }
        self.assertEqual(set(res.keys()), required_keys)
        self.assertEqual(res["dim"], 2)
        self.assertEqual(res["n_outer"], 32)
        self.assertEqual(res["n_inner"], 64)
        self.assertEqual(res["n_w"], 41)
        self.assertEqual(res["n_a"], 21)
        self.assertEqual((res["n_gamma"], res["substeps_per_year"]), (41, 12))
        self.assertFalse(res["use_mixed_innovations"] or res["use_exact_terminal_hedge"])  # nested
        self.assertEqual(res["nonfinite_greek_count"], 0)
        self.assertIsNone(res["gap_bps"])  # a dual value alone has no gap
        self.assertIsInstance(res["pathwise_bounds"], np.ndarray)
        self.assertEqual(res["pathwise_bounds"].shape, (32,))
        self.assertEqual(res["pathwise_bounds"].dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(res["pathwise_bounds"])))

        expected_se = float(np.std(res["pathwise_bounds"].reshape(2, 16).mean(0), ddof=1) / math.sqrt(16))
        self.assertAlmostEqual(res["std_err"], expected_se, places=12)
        self.assertAlmostEqual(
            res["ci95_high"], res["upper_bound"] + 1.96 * res["std_err"], places=12
        )

        err_bps = abs(res["upper_bound"] - self.fd_price) * 1e4
        se_bps = res["std_err"] * 1e4
        print(
            f"\n[Exact Oracle 2D] fd_price={self.fd_price:.6f}, "
            f"upper_bound={res['upper_bound']:.6f}, err_bps={err_bps:.2f}, "
            f"se_bps={se_bps:.2f}, elapsed={res['elapsed_sec']:.2f}s"
        )
        self.assertLess(err_bps, 10.0)
        self.assertLess(se_bps, 10.0)

    def test_zero_penalty_naive_oracle_upper_bound(self) -> None:
        """Dummy zero oracle (zero martingale penalty) gives a strict upper bound above FD price."""
        stub = _ZeroValueStub()
        res = compute_dual_upper_bound(
            value_model=stub,
            dim=2,
            contract=self.contract,
            params=self.bs_params,
            n_outer=32,
            n_inner=16,
            n_w=41,
            n_a=21,
            n_gamma=41,
            substeps_per_year=12,
            seed=5050,
            device="cpu",
            outer_chunk=8,
            val_batch_size=65536,
        )
        self.assertEqual(res["method_used"], "nested_mc")
        gap_bps = (res["upper_bound"] - self.fd_price) * 1e4
        print(
            f"\n[Zero-Penalty Stub 2D] fd_price={self.fd_price:.6f}, "
            f"upper_bound={res['upper_bound']:.6f}, se={res['std_err']:.6f}, "
            f"gap_bps={gap_bps:.1f}, elapsed={res['elapsed_sec']:.2f}s"
        )
        self.assertTrue(math.isfinite(res["upper_bound"]))
        self.assertGreater(res["upper_bound"], self.fd_price)

    def test_martingale_penalty_zero_conditional_mean(self) -> None:
        """One-step dual penalty p_k has conditional mean consistent with 0 within 3*SE."""
        dev = torch.device("cpu")
        dtype = torch.float64
        n_rep = 128
        k = 5  # interior anniversary t_5

        outer = simulate_paths(
            dim=2,
            n_paths=n_rep,
            contract=self.contract,
            params=self.bs_params,
            substeps_per_year=12,
            antithetic=False,
            seed=7777,
            device=dev,
            dtype=dtype,
        )
        r_out = outer["w_ratio"][k - 1]
        d_out = outer["discount_survival"][k - 1]
        u_death_out = outer["unit_death_pv"][k - 1]

        w_pts = torch.tensor([0.5, 1.0, 1.5], dtype=dtype, device=dev)
        a_pts = torch.tensor([0.2, 0.6, 1.0], dtype=dtype, device=dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(99991)

        penalty, _, _ = _compute_step_penalty(
            value_model=self.fd_solver,
            dim=2,
            k=k,
            contract=self.contract,
            params=self.bs_params,
            mortality_params=None,
            w_grid=w_pts,
            a_grid=a_pts,
            r_out=r_out,
            d_out=d_out,
            u_death_out=u_death_out,
            z_prev=(None, None, None),
            z_out=(None, None, None),
            n_inner=8,  # finite n_inner still yields exact zero conditional mean
            n_substeps=12,
            generator=gen,
            device=dev,
            mortality_age_x0=None,
            val_batch_size=32768,
        )
        self.assertEqual(penalty.shape, (n_rep, 3, 3))

        p_np = penalty.cpu().numpy()
        means = p_np.mean(axis=0)
        ses = p_np.std(axis=0, ddof=1) / math.sqrt(n_rep)
        z_scores = np.abs(means) / np.maximum(ses, 1e-15)
        self.assertTrue(
            np.all(z_scores < 3.0),
            msg=f"Max |z-score|={z_scores.max():.2f} exceeded 3.0; means={means}, ses={ses}",
        )

    def test_ito_zero_mean_and_death_pv(self):
        class Oracle:
            def eval_value_and_greeks(self, t, w, a, **kwargs):
                return dict(delta=w, vega_v=a, rho=-w, mort_sens=2 * a)

        n, steps, seed = 8192, 16, 315
        c = GMWBContract(maturity=1, n_periods=1)
        unit = torch.ones(1, dtype=torch.float64)
        for dim, age in [(2, None), (2, 75), (4, 65), (5, None)]:
            p = self.bs_params if dim == 2 else HestonHWParams()
            mp = MortalityParams() if dim == 5 else None
            outer = simulate_paths(
                dim, n, c, p, mp, substeps_per_year=steps, seed=seed, antithetic=False,
                mortality_age_x0=age, device="cpu", dtype=unit.dtype, return_full_paths=True,
            )
            dw = _outer_increments(dim, p, steps, n, 1, seed, False, unit.device, c.dt / steps)
            penalty = _ito_penalty(
                Oracle(), c, p, mp, age, outer, dw, 1, slice(None), unit, unit, 4096,
            ).flatten()
            z = float(penalty.mean() * math.sqrt(n) / penalty.std())
            print(f"\n[ito {dim}D age={age}] z={z:.4f}")
            self.assertLess(abs(z), 3)
            if dim == 2:
                fd = self.fd_solver if age is None else FD2DSolver(
                    contract=self.contract, bs_params=p, mortality_age_x0=age,
                    n_w=81, n_a=26, n_tau=20,
                ).solve()
                # Interior FD continuation at year one of the ten-year contract.
                hedge = _ito_penalty(
                    fd, self.contract, p, mp, age, outer, dw, 1,
                    slice(None), unit, unit, 8192,
                ).flatten()
                value = fd.eval_value(1.0, outer["w_end"][0].numpy(), 1.0)
                pv = outer["discount_survival"][0] * torch.as_tensor(value) + outer["death_pv"][0]
                ratio = float((pv - hedge).var() / pv.var())
                print(f"[FD hedge] residual variance fraction={ratio:.6f}")
                self.assertLess(ratio, 0.03)

    def test_discrete_equity_martingales(self):
        class Equity:
            def eval_value_and_greeks(self, t, w, a, **kwargs):
                return {"delta": torch.ones_like(w)}

        class Curvature:
            def eval_value_and_greeks(self, t, w, a, **kwargs):
                return w, w, 1. + w

        class BadGamma:
            def eval_value_and_greeks(self, t, w, a, **kwargs):
                return dict(delta=1., gamma=torch.full_like(w, math.inf))

        n, steps = 2048, 3
        c = GMWBContract(maturity=1., n_periods=1, fee_rate=0.)
        unit = torch.ones(1, dtype=torch.float64)
        for dim, age in ((2, None), (2, 78.), (4, None), (4, 65.), (5, None)):
            p = BlackScholesParams() if dim == 2 else HestonHWParams()
            mp = MortalityParams() if dim == 5 else None
            seed = 817 + dim
            outer = simulate_paths(
                dim, n, c, p, mp, substeps_per_year=steps, seed=seed, antithetic=False,
                mortality_age_x0=age, device="cpu", dtype=unit.dtype, return_full_paths=True,
            )
            dw = _outer_increments(dim, p, steps, n, 1, seed, False, unit.device, 1 / steps)
            args = (c, p, mp, age, outer, dw, 1, slice(None), unit, unit, 512)
            pv = outer["discount_survival"][0] * outer["w_end"][0] + outer["death_pv"][0]
            for oracle in (Equity(), BadGamma(), Curvature()):
                hedge = _ito_penalty(oracle, *args).flatten()
                self.assertLess(abs(hedge.mean().item()), 3 * hedge.std().item() / math.sqrt(n))
                if not isinstance(oracle, Curvature):
                    torch.testing.assert_close(pv - hedge, torch.ones_like(pv), atol=3e-15, rtol=0.)

    def test_mixed_and_terminal_innovations_are_centered(self):
        """Each term alone, and the full penalty, has zero mean at every (w, a) within 3 SE."""
        n, steps = 60000, 4  # the maximum over 9 cells and 13 blocks needs small errors
        w = torch.tensor([0.4, 1.0, 1.5], dtype=torch.float64)
        a = torch.tensor([0.05, 0.5, 1.0], dtype=torch.float64)
        for dim, age, seed in ((2, None, 41), (2, 75.0, 42), (4, None, 43), (4, 70.0, 44), (5, None, 45)):
            c, p, mp, outer, dw = _penalty_case(dim, n, steps, seed=seed, age=age)

            def penalty(mixed, terminal):
                return _ito_penalty(
                    _SmoothOracle(), c, p, mp, age, outer, dw, 1, slice(None), w, a, 1 << 20,
                    use_mixed_innovations=mixed, use_exact_terminal_hedge=terminal,
                )

            plain, mixed, terminal, full = (
                penalty(*flags) for flags in ((False, False), (True, False), (False, True), (True, True))
            )
            blocks = {"terminal": terminal - plain, "full": full}
            if dim == 2:
                self.assertTrue(torch.equal(mixed, plain))
            else:
                blocks["mixed"] = mixed - plain
            for name, x in blocks.items():
                self.assertGreater(float(x.std(0).min()), 0.0)
                z = float((x.mean(0) * math.sqrt(n) / x.std(0)).abs().max())
                print(f"\n[centering {dim}D age={age} {name}] max |z|={z:.2f}", end="")
                self.assertLess(z, 3.0)

    def test_residual_impulse_before_max(self):
        c = GMWBContract()
        w = torch.tensor([0., .2, .7, 1., 1.6, 3.], dtype=torch.float64)
        a = w[:5]
        tables = _precompute_impulse_operator_tables(w, a, c, 11, use_residual_interp=True)

        def surface(x, y):
            return _impulse_reference(x, y, c) + .17*x - .13*y

        values = surface(w[:, None], a)
        got = _apply_grid_impulse_control(w, values[None], tables, 11)[0]
        g = build_candidate_withdrawals(w[:, None], a[None], c.g_step, n_grid=11)
        post = surface((w[:, None, None] - g).clamp_min(0.), (a[:, None] - g).clamp_min(0.))
        best = (tables["cf_cand"] + post).amax(-1)
        expected = torch.where(tables["surr_guard"], torch.maximum(best, tables["surr_grid"]), best)
        torch.testing.assert_close(got, expected, atol=1e-11, rtol=0.)

    def test_mixed_gaussian_moments(self):
        h, vol = 1 / 24, .2
        x, y = torch.randn(2, 65536, generator=torch.Generator().manual_seed(755),
                           dtype=torch.float64) * math.sqrt(h)
        m = torch.expm1(vol*x - .5*vol**2*h)
        for rho in (-.7, .7):
            centered = m * (rho*x + math.sqrt(1 - rho**2)*y) - rho*vol*h
            self.assertLess(abs(centered.mean()), 5 * centered.std() / math.sqrt(len(x)))

    def test_mixed_innovation_mean_is_exact(self):
        """``E[m1 dB_i] = rho sqrt(v) h`` by Gauss-Hermite quadrature, for large steps too."""
        x, weight = np.polynomial.hermite_e.hermegauss(80)
        weight = weight / weight.sum()
        for rho, v, h in ((-0.7, 0.04, 1 / 24), (0.2, 0.25, 1.0), (-0.85, 0.09, 0.5)):
            shock = math.sqrt(h) * x  # the independent part of dB_i integrates to zero
            m1 = np.expm1(math.sqrt(v) * shock - v * h / 2)
            self.assertAlmostEqual(float(weight @ (m1 * rho * shock)), rho * math.sqrt(v) * h, places=13)

    def test_mixed_terms_replicate_a_bilinear_payoff(self):
        """For ``w (v + r + mu)`` and zero carry the mixed terms complete the exact hedge."""

        class Bilinear:
            """Left-endpoint Greeks, with the delta taken at the conditional factor means."""

            def __init__(self, mean):
                self.mean = mean

            def eval_value_and_greeks(self, t, w, a, v, r, mu=None, side="plus"):
                g = dict(delta=torch.full_like(w, self.mean), gamma=0 * w, vega_v=w, rho=w)
                return g if mu is None else dict(g, mort_sens=w)

        fee = 0.015
        for dim in (4, 5):
            c, p, mp, outer, dw = _penalty_case(dim, 512, 1, periods=2, r0=fee, fee_rate=fee)
            h = 1.0  # one step per period, so that conditioning is on time 0
            decay = math.exp(-p.kappa_r * h)
            mean = p.v0 + p.kappa_v * (p.theta_v - p.v0) * h + p.theta_r + (p.r0 - p.theta_r) * decay
            total = outer["v"][1] + outer["r"][1]
            mu0 = 0.0
            if mp is not None:
                mu0 = mp.mu0
                mean += mu0 + mp.kappa_mu * (mp.theta_mu(0.0) - mu0) * h
                total = total + outer["mu"][1]
            # Paths whose factors were clipped at zero do not follow the linear Euler step.
            keep = (outer["v"][1] > 0) & (total > 0)
            if mp is not None:
                keep &= outer["mu"][1] > 0
            self.assertGreater(int(keep.sum()), 256)
            scale_r = p.sigma_r * math.sqrt(-math.expm1(-2 * p.kappa_r * h) / (2 * p.kappa_r * h))
            covariance = math.sqrt(p.v0) * h * (
                p.rho_sv * p.xi * math.sqrt(p.v0) + p.rho_sr * scale_r
            )
            discount = math.exp(-(p.r0 + mu0) * h)
            for grid in ([1.0], [0.3, 0.7, 1.0, 1.9]):  # one wealth uses the local stencil
                w = torch.tensor(grid, dtype=torch.float64)
                ratio = outer["w_ratio"][0][:, None]
                got = _ito_penalty(
                    Bilinear(mean), c, p, mp, None, outer, dw, 1, slice(None), w, w[:1], 4096,
                    use_mixed_innovations=True,
                )[:, :, 0]
                want = discount * w * (ratio * total[:, None] - mean - covariance)
                want = want + 0.5 * w * -math.expm1(-mu0 * h) * math.exp(-fee * h) * (ratio - 1)
                torch.testing.assert_close(got[keep], want[keep], atol=1e-13, rtol=0.0)

    def test_lognormal_max_mean(self):
        got = _lognormal_max_mean(*torch.tensor(
            [[1.0, 0.9, 0.0], [0.0, 0.5, 0.1], [1.0, 0.0, 0.1], [0.4, 0.9, 0.0], [1.0, 0.8, 0.09]],
            dtype=torch.float64,
        ).T)
        torch.testing.assert_close(got[:4], got.new_tensor([1.0, 0.5, 1.0, 0.9]))
        grid = np.linspace(-10, 10, 400001)
        density = np.exp(-grid**2 / 2) / math.sqrt(2 * math.pi) * (grid[1] - grid[0])
        want = float(density @ np.maximum(np.exp(0.3 * grid - 0.045), 0.8))
        self.assertAlmostEqual(float(got[4]), want, places=9)

    def test_exact_terminal_hedge_removes_last_substep(self):
        """With one substep, survivors' payoff minus its hedge is constant on every path."""
        w = torch.tensor([0.0, 0.5, 0.93, 1.4], dtype=torch.float64)
        a = torch.tensor([0.0, 0.08, 1.0], dtype=torch.float64)
        for dim, age in ((2, None), (2, 75.0), (4, None), (4, 70.0), (5, None)):
            c, p, mp, outer, dw = _penalty_case(dim, 256, 1, age=age, seed=5)
            got = _ito_penalty(  # the oracle is never called on the last substep
                _SmoothOracle(), c, p, mp, age, outer, dw, 1, slice(None), w, a, 512,
                use_mixed_innovations=True, use_exact_terminal_hedge=True,
            )
            end = outer["w_ratio"][0][:, None, None] * w[None, :, None]
            pv = (outer["discount_survival"][0][:, None, None]
                  * terminal_payoff(end, a, c.g_step, c.surrender_penalty)
                  + outer["unit_death_pv"][0][:, None, None] * w[None, :, None])
            self.assertLess(float((pv - got).std(0).max()), 1e-14)

    def test_new_hedges_reduce_dispersion_and_flags_restore_the_old_estimator(self):
        fd = FD2DSolver(contract=GMWBContract(maturity=1, n_periods=1), n_w=161, n_a=11, n_tau=48).solve()
        args = dict(value_model=fd, dim=2, n_outer=1024, outer_chunk=1024, n_w=9, n_a=5, n_gamma=9,
                    substeps_per_year=12, device="cpu", seed=9)
        old = compute_dual_upper_bound(**args, use_exact_terminal_hedge=False)
        new = compute_dual_upper_bound(**args)
        print(f"\n[terminal hedge 2D] SE {1e4*old['std_err']:.3f} -> {1e4*new['std_err']:.3f} bps")
        self.assertTrue(new["use_exact_terminal_hedge"])
        self.assertFalse(old["use_exact_terminal_hedge"])
        self.assertLess(new["std_err"], old["std_err"])
        self.assertLess(abs(new["upper_bound"] - old["upper_bound"]),
                        3 * math.hypot(new["std_err"], old["std_err"]))

    def test_nonfinite_greeks(self):
        class Bad(_SmoothOracle):
            def eval_value_and_greeks(self, t, w, a, **kwargs):
                g = super().eval_value_and_greeks(t, w, a, **kwargs)
                g["gamma"] = torch.where(w < 0.5, math.nan, g["gamma"])
                g["vega_v"] = torch.where(w > 3.0, math.inf, g["vega_v"])
                return g

        args = dict(dim=4, contract=GMWBContract(maturity=2.0, n_periods=2), n_outer=4, n_w=9, n_a=5,
                    n_gamma=9, substeps_per_year=3, device="cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            clean = compute_dual_upper_bound(_SmoothOracle(), **args, strict_finite=True)
        self.assertEqual(clean["nonfinite_greek_count"], 0)
        with self.assertWarns(RuntimeWarning):
            res = compute_dual_upper_bound(Bad(), **args)
        self.assertGreater(res["nonfinite_greek_count"], 0)
        self.assertTrue(np.isfinite(res["pathwise_bounds"]).all())
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compute_dual_upper_bound(Bad(), **args, strict_finite=True)

    def test_unified_gap_schema(self):
        args = dict(value_model=_SmoothOracle(), dim=4, contract=GMWBContract(maturity=1.0, n_periods=1),
                    n_outer=8, n_w=9, n_a=5, n_gamma=9, substeps_per_year=3, device="cpu")
        res = compute_dual_upper_bound(**args, lower_bound=0.9, lower_se=1e-3)
        summary = summarize_primal_dual_gap(0.9, 1e-3, res["upper_bound"], res["std_err"])
        for name in ("mean_gap_bps", "ci95_gap_bps", "gap_bps"):
            self.assertEqual(res[name], summary[name])
        self.assertAlmostEqual(res["mean_gap_bps"], 1e4 * (res["upper_bound"] - 0.9), places=9)
        width = 1e4 * (res["ci95_high"] - (0.9 - 1.96e-3))
        self.assertAlmostEqual(res["ci95_gap_bps"], width, places=8)
        self.assertEqual(res["gap_bps"], res["ci95_gap_bps"])

    def test_replay_correlated_shocks(self):
        p, mp = HestonHWParams(), MortalityParams()
        c = GMWBContract(maturity=2, n_periods=2)
        paths = simulate_paths(
            5, 32, c, p, mp, substeps_per_year=8, seed=77, antithetic=True,
            device="cpu", dtype=torch.float64, return_full_paths=True,
        )
        h = paths["dt_sub"]
        dw = _outer_increments(5, p, 8, 32, 2, 77, True, torch.device("cpu"), h)
        torch.testing.assert_close(dw[:, :, :16], -dw[:, :, 16:])
        for j in (0, 8):
            v, r, mu = (paths[name][j] for name in ("v", "r", "mu"))
            s = paths["s_index"][j] * torch.exp((r - v / 2) * h + v.sqrt() * dw[j, 0])
            var = v + p.kappa_v * (p.theta_v - v) * h + p.xi * v.sqrt() * dw[j, 1]
            decay = math.exp(-p.kappa_r * h)
            scale = math.sqrt((1 - decay**2) / (2 * p.kappa_r * h))
            rate = p.theta_r + (r - p.theta_r) * decay + p.sigma_r * scale * dw[j, 2]
            intensity = (mu + mp.kappa_mu * (mp.theta_mu(j * h) - mu) * h
                         + mp.sigma_mu * mu.sqrt() * dw[j, 3])
            torch.testing.assert_close(paths["s_index"][j + 1], s)
            torch.testing.assert_close(paths["v"][j + 1], var.clamp_min(0))
            torch.testing.assert_close(paths["r"][j + 1], rate)
            torch.testing.assert_close(paths["mu"][j + 1], intensity.clamp_min(0))

    def test_ito_fd_upper_bound_and_se(self):
        c = GMWBContract(maturity=1, n_periods=1)
        fd = FD2DSolver(contract=c, bs_params=self.bs_params, n_w=161, n_a=11, n_tau=48).solve()
        args = dict(value_model=fd, dim=2, n_outer=4096, outer_chunk=4096, n_w=9,
                    n_a=5, n_gamma=9, substeps_per_year=48, device="cpu", seed=4040)
        ito = compute_dual_upper_bound(**args, method="ito", n_inner=0)
        nested = compute_dual_upper_bound(**args, method="nested_mc", n_inner=4)
        larger = compute_dual_upper_bound(
            **{**args, "n_outer": 16384}, method="nested_mc", n_inner=4,
        )
        print(f"[4x outer nested] SE={larger['std_err']*1e4:.3f}bps "
              f"({larger['elapsed_sec']:.3f}s)")
        price = fd.price_at_inception()
        print(f"\n[1Y FD] price={price:.8f} ito={ito['upper_bound']:.8f} "
              f"SE={ito['std_err']*1e4:.3f}bps ({ito['elapsed_sec']:.3f}s) "
              f"nested SE={nested['std_err']*1e4:.3f}bps ({nested['elapsed_sec']:.3f}s)")
        self.assertGreaterEqual(ito["upper_bound"], price - 2 * ito["std_err"])
        self.assertLess(ito["std_err"], nested["std_err"] / 2)

    def test_antithetic_reduction(self):
        class ZeroGreeks:
            def eval_value_and_greeks(self, t, w, a):
                return {"delta": np.zeros(len(w))}

        args = dict(value_model=ZeroGreeks(), dim=2, contract=GMWBContract(maturity=1, n_periods=1),
                    n_outer=2048, outer_chunk=2048, n_w=9, n_a=5, n_gamma=9, device="cpu")
        plain = compute_dual_upper_bound(**args, antithetic=False)
        paired = compute_dual_upper_bound(**args, antithetic=True)
        self.assertEqual(paired["method_used"], "ito")
        self.assertLess(paired["std_err"], plain["std_err"])

    def test_summarize_primal_dual_gap(self) -> None:
        """Hand-checked primal-dual gap summary with and without point estimate."""
        crossed = summarize_primal_dual_gap(1.0, 0.0, 0.99, 0.0)
        self.assertAlmostEqual(crossed["ci95_gap_bps"], -100.0)  # crossing limits stay visible
        lb, lse = 1.0200, 0.0003
        ub, use = 1.0230, 0.0004

        summary_in = summarize_primal_dual_gap(lb, lse, ub, use, point_estimate=1.0215)
        self.assertAlmostEqual(summary_in["lower_bound"], lb, places=12)
        self.assertAlmostEqual(summary_in["lower_se"], lse, places=12)
        self.assertAlmostEqual(summary_in["upper_bound"], ub, places=12)
        self.assertAlmostEqual(summary_in["upper_se"], use, places=12)
        self.assertAlmostEqual(summary_in["duality_gap_bps"], 30.0, places=9)
        self.assertAlmostEqual(summary_in["gap_se_bps"], 5.0, places=9)  # 3-4-5 triangle
        self.assertAlmostEqual(summary_in["midpoint"], 1.0215, places=12)
        self.assertAlmostEqual(summary_in["point_estimate"], 1.0215, places=12)
        self.assertTrue(summary_in["point_in_interval"])
        self.assertAlmostEqual(summary_in["ci95_interval"][0], lb - 1.96 * lse, places=12)
        self.assertAlmostEqual(summary_in["ci95_interval"][1], ub + 1.96 * use, places=12)

        summary_out = summarize_primal_dual_gap(lb, lse, ub, use, point_estimate=1.0500)
        self.assertFalse(summary_out["point_in_interval"])

        summary_none = summarize_primal_dual_gap(lb, lse, ub, use, point_estimate=None)
        self.assertIsNone(summary_none["point_estimate"])
        self.assertIsNone(summary_none["point_in_interval"])

    def test_smoke_4d_and_5d_qvi_pinn_cpu(self) -> None:
        """4D and 5D CPU smoke tests using tiny BackwardQVIPINN models."""
        short_contract = GMWBContract(maturity=4.0, n_periods=4, guaranteed_rate=0.25)
        hhw = HestonHWParams()
        mort = MortalityParams()

        for dim in (4, 5):
            model = BackwardQVIPINN(
                dim=dim,
                contract=short_contract,
                market_params=hhw,
                mortality_params=mort if dim == 5 else None,
                hidden_dim=16,
                num_layers=2,
                device="cpu",
            )
            res = compute_dual_upper_bound(
                value_model=model,
                dim=dim,
                contract=short_contract,
                params=hhw,
                mortality_params=mort if dim == 5 else None,
                n_outer=4,
                n_inner=4,
                n_w=17,
                n_a=11,
                n_gamma=17,
                substeps_per_year=6,
                seed=6000 + dim,
                device="cpu",
                outer_chunk=2,
                val_batch_size=8192,
            )
            self.assertEqual(res["method_used"], "ito")
            self.assertEqual(res["dim"], dim)
            self.assertEqual(res["pathwise_bounds"].shape, (4,))
            self.assertTrue(np.all(np.isfinite(res["pathwise_bounds"])))
            self.assertTrue(math.isfinite(res["upper_bound"]))
            self.assertGreater(res["upper_bound"], 0.0)
            self.assertGreaterEqual(res["std_err"], 0.0)
            self.assertGreaterEqual(res["ci95_high"], res["upper_bound"])


if __name__ == "__main__":
    unittest.main()

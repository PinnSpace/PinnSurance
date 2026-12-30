"""CPU unit tests for the Levenberg-Marquardt QVI-PINN built on ``fltorch``."""

from __future__ import annotations

import inspect
import itertools
import math
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import fltorch as fl
import numpy as np
import torch
from fltorch.jacobian import StructureError
from torch import nn

from pinnsurance.models.fl_qvi_pinn import (
    _TAU_WEIGHT,
    FLBackwardQVIPINN,
    FLPeriodNet,
    _balanced_worst,
    _lm_solver,
    _optimizer_state,
)
from pinnsurance.models.fl_ratchet_pinn import FLRatchetQVIPINN
from pinnsurance.models.pino_policy_polish import polish_pino_on_policy_trajectories
from pinnsurance.models.pino_v4 import FLParametricPINO
from pinnsurance.models.pde_ops import compute_greeks
from pinnsurance.models.qvi_pinn import (
    REGIME_SURRENDER,
    BackwardQVIPINN,
    PeriodNet,
    apply_impulse_operator,
)
from pinnsurance.solvers.fd_2d import FD2DSolver, exact_w0_value
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    terminal_payoff,
    withdrawal_cashflow,
)

TWO_PERIODS = GMWBContract(maturity=2.0, n_periods=2)
COEF = dict.fromkeys(("interior", "w0", "wmax", "terminal", "a0", "zero"), 1.0)
# All correlations and hazards are non-zero, so that no term of the generator can hide.
CASES = {
    "2d": (2, BlackScholesParams()),
    "2d_mortality": (2, BlackScholesParams(mortality_rate=0.02)),
    "4d": (4, HestonHWParams(rho_vr=0.15)),
    "4d_gompertz": (4, HestonHWParams(rho_vr=0.15, mortality_age_x0=65.0)),
    "5d": (5, HestonHWParams(rho_vr=0.15)),
}


def sample(low: float, high: float, seed: int, n: int = 60) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(n, generator=gen, dtype=torch.float64)


W, A = sample(0.0, 4.0, 2), sample(0.0, 1.0, 3)
V, R, MU = sample(0.005, 0.25, 4), sample(-0.02, 0.12, 5), sample(0.001, 0.06, 6)


def small_model(case: str, contract: GMWBContract = TWO_PERIODS, noise: float = 0.3):
    """Untrained model whose output layers are random, so that every correction is non-zero."""
    dim, params = CASES[case]
    torch.manual_seed(0)
    model = FLBackwardQVIPINN(
        dim, contract, params, hidden_dim=12, num_layers=2, device="cpu"
    )
    for net in model.period_nets.values():
        nn.init.normal_(net.net.out.weight, std=noise)
        nn.init.normal_(net.net.out.bias, std=noise)
    return model


class TestCase(unittest.TestCase):
    def assertAllClose(self, got, want, atol: float) -> None:
        got = torch.as_tensor(got, dtype=torch.float64).detach().reshape(-1)
        want = torch.as_tensor(want, dtype=torch.float64).detach().reshape(-1)
        self.assertEqual(got.shape, want.shape)
        self.assertLessEqual(float((got - want).abs().max()), atol)  # also fails on NaN


class TestPeriodNet(TestCase):
    def test_all_parameters_are_in_linear_layers(self):
        net = small_model("5d").period_nets["1"]
        linear = {id(p) for m in net.modules() if isinstance(m, nn.Linear) for p in m.parameters()}
        self.assertEqual(linear, {id(p) for p in net.parameters()})
        self.assertEqual({p.dtype for p in net.parameters()}, {torch.float64})
        self.assertEqual({name for name, _ in net.named_buffers()}, {"x_low", "x_high", "head_gain"})

    def test_initialization(self):
        for case in CASES:
            dim, params = CASES[case]
            model = FLBackwardQVIPINN(dim, TWO_PERIODS, params, hidden_dim=8, num_layers=2, device="cpu")
            z = (V, R, MU)[: max(dim - 2, 0)]
            last = model.period_nets["2"]
            self.assertTrue(last.use_put_baseline)
            self.assertEqual(float(last.correction(torch.ones_like(W), W, A, *z).detach().abs().max()), 0.0)
            self.assertAllClose(
                last(torch.zeros_like(W), W, A, *z), terminal_payoff(W, A, 0.1, 0.1), 1e-14
            )
            self.assertGreater(float(model.period_nets["1"].net.out.weight.detach().abs().max()), 0.0)

    def test_terminal_condition_is_exact_for_any_weights(self):
        net = small_model("2d").period_nets["2"]
        self.assertAllClose(net(torch.zeros_like(W), W, A), terminal_payoff(W, A, 0.1, 0.1), 1e-14)

    def test_baseline_matches_period_net(self):
        for dim in (2, 4, 5):
            for put in (False, True):
                kw = dict(low=[0.0] * (dim + 1), high=[4.0] * (dim + 1), hidden_dim=8, num_layers=2,
                          use_put_baseline=put, bs_r=0.03, bs_sigma=0.2)  # fmt: skip
                x = [sample(0.0, 1.0, 1), W, A, V, R, MU][: dim + 1]
                want = PeriodNet(dim, 0.98, 0.015, **kw).double().baseline(*x)
                self.assertAllClose(FLPeriodNet(dim, 0.98, 0.015, **kw).baseline(*x), want, 1e-14)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            FLBackwardQVIPINN(2, TWO_PERIODS, arch="bad", device="cpu")
        with self.assertRaises(ValueError):
            small_model("2d").fit(w_no_arb=-1)
        with self.assertRaises(ValueError):
            FLPeriodNet(3, 1.0, 0.0, [0.0] * 4, [1.0] * 4)
        with self.assertRaises(ValueError):
            FLPeriodNet(2, 1.0, 0.0, [0.0] * 2, [1.0] * 2)
        with self.assertRaises(ValueError):
            small_model("4d").period_nets["1"](W, W, A)


class TestOperators(TestCase):
    def test_reachable_rows_preserved_and_priced(self):
        for case in ("2d", "4d", "5d"):
            m = small_model(case)
            p = m._make_pool(1, 64, 48, 8, 9, 123, inception_fraction=.125,
                             reachable_fraction=.25, n_no_arb=32, shape_tau_min=.03)
            self.assertEqual(p.reserved, (24, 18))
            self.assertTrue((p.term[:12, 2] == m.contract.a0_norm).all())
            self.assertTrue((p.term[:, 0] == 0).all())
            self.assertAllClose(p.term_target, m._terminal_target(1, p.term, 9, 0), 1e-14)
            q = m._adapt_pool(1, p, 133, 9)
            self.assertAllClose(q.term[:18], p.term[:18], 0.)
            self.assertAllClose(q.interior.x[:24], p.interior.x[:24], 0.)
            self.assertTrue((q.shape_x[:, 0] >= .03 * m.contract.dt).all())

    def test_shape_residual_includes_put_derivatives(self):
        model = small_model("5d")
        x = model._sample_states(48, 19)
        for k in (1, 2):
            tau, w, a, *z = x.unbind(1)
            w, a = w.requires_grad_(), a.requires_grad_()
            value = model.period_nets[str(k)](tau, w, a, *z)
            delta, va = torch.autograd.grad(value.sum(), (w, a), create_graph=True)
            (gamma,) = torch.autograd.grad(delta.sum(), w)
            gaps = 5e-4 - torch.stack([delta, gamma, va])
            for beta in (None, 100.0):
                got = model._no_arb(k, x, margin=5e-4, beta=beta)
                self.assertEqual(list(got), ["no_arb_delta", "no_arb_gamma", "no_arb_va"])
                want = gaps.relu() if beta is None else nn.functional.softplus(gaps, beta=beta)
                self.assertAllClose(torch.stack(list(got.values())), want, 2e-11)

    def test_mortality_source_and_calendar_time(self):
        model = small_model("5d", GMWBContract(maturity=3., n_periods=2))
        q = model.mortality_params
        for k in (1, 2):
            x = model._sample_states(128, seed=74)
            tau, w, _, _, r, mu = x.unbind(1)
            net = model.period_nets[str(k)]
            rows = model._pde_rows(k, x)
            self.assertAllClose(rows.kill, r + mu, 1e-14)
            self.assertAllClose(rows.drift[:, -1], q.kappa_mu * (q.theta_mu(k * 1.5 - tau) - mu), 1e-14)
            self.assertAllClose(rows.A[:, -1, -1], q.sigma_mu**2 * mu, 1e-14)
            if k == 1:
                base = net.baseline(*x.unbind(1))[:, 0]
                self.assertAllClose(rows.source, mu * (base - w), 1e-14)
            want = model._residual(k, net, x, False)[0]
            self.assertAllClose(model._pde_residual(k, rows), want, 9e-14)

    def test_reserved_states_across_rad_passes(self):
        model = small_model("5d")
        for fraction in (0.25, 1.0):
            pool = model._make_pool(1, 19, 13, 4, 7, 21, inception_fraction=fraction, n_no_arb=64)
            ni, nt = round(19 * fraction), round(13 * fraction)
            self.assertEqual(pool.reserved, (ni, nt))
            x = torch.cat((pool.interior.x[:ni], pool.term[:nt]))
            center = x.new_tensor([1., 1., model.market_params.v0, model.market_params.r0,
                                   model.mortality_params.mu0])
            radius = x.new_tensor([.15, .15, .015, .015, .015])
            self.assertTrue(((x[:, 1:] - center).abs() <= radius + 1e-15).all())
            self.assertTrue((pool.shape_x[:, 1] > 3.).any())
            refreshed = pool
            for seed in (31, 41):
                refreshed = model._adapt_pool(1, refreshed, seed, 7)
                self.assertTrue(torch.equal(refreshed.interior.x[:ni], pool.interior.x[:ni]))
                self.assertTrue(torch.equal(refreshed.term[:nt], pool.term[:nt]))
                self.assertTrue(torch.equal(refreshed.term_target[:nt], pool.term_target[:nt]))
                self.assertFalse(torch.equal(refreshed.shape_x, pool.shape_x))
                self.assertEqual(len(refreshed.shape_x), 64)
                if ni < 19:
                    self.assertFalse(torch.equal(refreshed.interior.x[ni:], pool.interior.x[ni:]))

    def test_shape_time_weight_only_applies_to_gamma(self):
        model = small_model("2d", GMWBContract(maturity=3., n_periods=2))
        dt = model.contract.dt
        for n in (None, 64):
            pool = model._make_pool(1, 19, 13, 4, 7, 21, n_no_arb=n)
            tau = pool.interior.x[:, 0] if n is None else pool.shape_x[:, 0]
            root = (tau / (tau + _TAU_WEIGHT * dt)).sqrt()
            if n is not None:
                self.assertTrue(((tau >= .005 * dt) & (tau <= dt)).all())
                self.assertAllClose(pool.shape_root_weight, root, 1e-15)
            ones = torch.ones_like(tau)
            errors = dict(no_arb_delta=ones, no_arb_gamma=ones, no_arb_va=ones)
            weighted = model._weighted(errors, pool, dict.fromkeys(errors, 1.0))
            self.assertAllClose(weighted["no_arb_gamma"], root, 1e-15)
            self.assertTrue(torch.equal(weighted["no_arb_delta"], ones))
            self.assertTrue(torch.equal(weighted["no_arb_va"], ones))

    def test_shape_sampling_strata(self):
        n = 400
        for case in ("2d", "5d"):
            m = small_model(case, GMWBContract(maturity=6., n_periods=4))
            c, dt = m.contract, m.contract.dt
            for k in (1, 3, 4):
                net = m.period_nets[str(k)]
                x = m._sample_shape_states(k, n, 5)
                self.assertEqual((len(x), x.dtype), (n, torch.float64))
                self.assertTrue(((x >= net.x_low) & (x <= net.x_high)).all())
                self.assertTrue(torch.equal(x, m._sample_shape_states(k, n, 5)))
                layer, full, corner, kink, reach = x.split([100, 100, 80, 60, 60])
                self.assertGreaterEqual(float(x[:, 0].min()), .005 * dt)
                self.assertTrue((layer[:, 0] <= .05 * dt).all())
                for block in (layer, full):  # both cover the whole state box
                    for col in range(1, x.shape[1]):
                        u = (block[:, col] - net.x_low[col]) / (net.x_high[col] - net.x_low[col])
                        self.assertLess(abs(float(u.mean()) - .5), .02)
                self.assertTrue(((corner[:, 1] <= .3) & (corner[:, 2] <= .25)).all())
                a = kink[:, 2]
                strike = a - c.surrender_penalty * (a - c.g_step).relu()
                centers = torch.stack([a, strike, torch.full_like(a, c.g_step)])
                self.assertLess(float((kink[:, 1] - centers).abs().amin(0).median()), .15)
                self.assertGreaterEqual(float(reach[:, 2].min()), 1 - (k - 1) * c.g_step - 1e-12)
                # Truncation instead of clamping: no two draws share an edge.
                for block in (kink, reach):
                    for col in range(1, x.shape[1]):
                        if block is reach and col == 2 and k == 1:
                            continue  # a = a_0 until the first withdrawal
                        self.assertEqual(len(block[:, col].unique()), 60)

    def test_inception_sampling_has_no_edge_atoms(self):
        m = small_model("5d")
        x = m._sample_states(256, 3, reserved=256)
        net = m.period_nets["1"]
        low = torch.maximum(x.new_tensor([.85, .85, .025, .015, -.007]), net.x_low[1:])
        high = torch.minimum(x.new_tensor([1.15, 1.15, .055, .045, .023]), net.x_high[1:])
        u = (x[:, 1:] - low) / (high - low)
        self.assertTrue(((u >= 0) & (u <= 1)).all())
        self.assertAllClose(u.mean(0), torch.full((5,), .5), .01)
        at_edge = (x[:, 1:] == net.x_low[1:]) | (x[:, 1:] == net.x_high[1:])
        self.assertLessEqual(int(at_edge.sum()), 1)

    def test_balanced_worst(self):
        """An extreme criterion takes its share and no more; idle criteria pass theirs on."""
        n = 90
        scores = torch.zeros(3, n, dtype=torch.float64)
        scores[0, :30] = torch.arange(1., 31.) * 1e-6
        scores[1, 30:60] = torch.arange(1., 31.) * 1e3
        scores[2, 60:] = torch.arange(1., 31.)
        ids = _balanced_worst(scores, 12)
        self.assertEqual(sorted(ids.tolist()), [*range(26, 30), *range(56, 60), *range(86, 90)])
        scores[0] = 0.
        self.assertEqual(sorted(_balanced_worst(scores, 6).tolist()), [57, 58, 59, 87, 88, 89])
        self.assertEqual(len(_balanced_worst(scores, 0)), 0)

    def test_shape_rad_active_and_fresh_rows(self):
        model = small_model("2d")
        n = 40
        pool = model._make_pool(2, 16, 8, 4, 7, 21, n_no_arb=n, no_arb_margin=.01, no_arb_beta=100.)
        cand = model._sample_shape_states(2, 4 * n, 50)
        names = ("no_arb_delta", "no_arb_gamma", "no_arb_va")
        outlier = {name: pool.shape_x.new_zeros(5 * n) for name in names}
        outlier["no_arb_gamma"][:100] = 1e3 + torch.arange(100.)  # swamps a common ranking
        outlier["no_arb_delta"][100:105] = 1e-3
        outlier["no_arb_va"][105:110] = 1e-3
        outlier["no_arb_va"][4 * n + 7] = 1.  # a violating row of the present pool
        for violations, n_new, kept in (
            ({name: x * 0 for name, x in outlier.items()}, 0, []), (outlier, 19, [7]),
        ):
            with patch.object(model, "_no_arb", return_value=violations) as score:
                new = model._adapt_pool(2, pool, 31, 7)
            score.assert_called_once()
            self.assertTrue(torch.equal(score.call_args.args[1], torch.cat((cand, pool.shape_x))))
            self.assertEqual(score.call_args.kwargs, dict(margin=.01, beta=None))
            active = len(kept) + n_new
            self.assertEqual((len(new.shape_x), new.shape_active), (n, active))
            self.assertTrue(torch.equal(new.shape_x[:len(kept)], pool.shape_x[kept]))
            fresh = model._sample_shape_states(2, n - active, 60)
            self.assertTrue(torch.equal(new.shape_x[active:], fresh))
            tau = new.shape_x[:, 0]
            root = (tau / (tau + _TAU_WEIGHT * model.contract.dt)).sqrt()
            self.assertAllClose(new.shape_root_weight, root, 1e-15)
        chosen = new.shape_x[1:20]

        def picked(rows):
            return int((chosen[:, None] == cand[rows]).all(2).any(1).sum())

        self.assertEqual((picked(slice(100, 105)), picked(slice(105, 110))), (5, 5))
        self.assertEqual(picked(slice(0, 100)), 9)
        # Satisfied rows of the last active set are retained too: ceil(20 / 4) of them.
        with patch.object(model, "_no_arb", return_value={k: v * 0 for k, v in outlier.items()}):
            again = model._adapt_pool(2, new, 41, 7)
        self.assertEqual(again.shape_active, 5)
        self.assertTrue(torch.equal(again.shape_x[:5], new.shape_x[:5]))

    def test_three_pass_budget_and_solver_rows(self):
        m = small_model("2d")
        with patch.object(m, "_adapt_pool", wraps=m._adapt_pool) as adapt, patch(
            "pinnsurance.models.fl_qvi_pinn._lm_solver", wraps=_lm_solver
        ) as solver:
            h = m.fit(3, 3, 19, 13, 4, n_gamma=7, inception_fraction=.25, n_rad_passes=3,
                      w_no_arb=.1, n_no_arb=11, no_arb_weights=(.5, 2., 1.), log_every=0)
        self.assertEqual(adapt.call_count, 2)
        self.assertEqual(adapt.call_args.args[1].reserved, (5, 3))
        self.assertEqual(solver.call_args.args[1], 19 + 13 + 4 * 4 + 3 * 11)
        self.assertEqual(h["periods"][1]["steps"], 3)

    def test_invalid_sampling_and_shape_options(self):
        m = small_model("2d")
        for kwargs in (dict(inception_fraction=1.1), dict(n_rad_passes=4), dict(n_no_arb=0),
                       dict(no_arb_weights=(1., -1., 1.)), dict(no_arb_margin=float("nan")),
                       dict(no_arb_beta=0.), dict(shape_tau_min=0.), dict(reachable_fraction=-.1),
                       dict(inception_fraction=.8, reachable_fraction=.3)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                m.fit(**kwargs)

    def test_pde_residual_matches_pde_ops(self):
        """Both ansatz types, all generators; fails if the source omits ``-lam w``."""
        for case in CASES:
            model = small_model(case)
            for k in (1, 2):
                with self.subTest(case=case, k=k):
                    net = model.period_nets[str(k)]
                    x = model._sample_states(200, seed=k)
                    want, _, _ = model._residual(k, net, x, False)
                    got = model._pde_residual(k, model._pde_rows(k, x))
                    self.assertEqual(got.shape, (200,))
                    self.assertAllClose(got, want, 9e-14)
                    self.assertGreater(float(want.abs().max()), 1e-3)  # not trivially zero

    def test_boundary_blocks_match_autograd(self):
        for case in CASES:
            model = small_model(case)
            for k in (1, 2):
                with self.subTest(case=case, k=k):
                    net = model.period_nets[str(k)]
                    pool = model._make_pool(k, 64, 48, 32, 9, seed=3)
                    got = model._errors(k, pool)
                    greeks = compute_greeks(net, model.dim, *pool.wmax.unbind(1))
                    self.assertAllClose(got["wmax"], greeks["gamma"], 9e-14)
                    self.assertAllClose(got["w0"], model._residual(k, net, pool.w0.x, False)[0], 9e-14)
                    c = compute_greeks(net.correction, model.dim, *pool.a0.unbind(1))
                    want = c["V"][:, 0]
                    if model.has_mortality:
                        want = want - pool.a0[:, 1] * c["delta"][:, 0]
                    self.assertAllClose(got["a0"], want, 9e-14)
                    self.assertAllClose(got["zero"], net(*pool.zero.unbind(1)), 9e-14)
                    self.assertAllClose(
                        got["terminal"] + pool.term_target, net.correction(*pool.term.unbind(1)), 1e-12
                    )

    def test_exact_solution_at_zero_benefit_base(self):
        """Without mortality ``s_k exp(-alpha tau) w`` is what the impulse operator returns."""
        model = small_model("2d", noise=0.0)
        rows = torch.stack([torch.zeros_like(W), W, torch.zeros_like(W)], dim=1)
        value, _, _ = apply_impulse_operator(model._continuation(1), W, 0 * A, model.contract)
        self.assertAllClose(model.period_nets["1"](*rows.unbind(1)), value, 1e-12)

    def test_sampling_stays_in_the_domain(self):
        model = small_model("5d")
        x = model._sample_states(1024, seed=1)
        net = model.period_nets["1"]
        self.assertTrue(bool(((x >= net.x_low) & (x <= net.x_high)).all()))
        self.assertGreater(float(x[:, 0].min()), 0.0)
        self.assertTrue(torch.equal(x, model._sample_states(1024, seed=1)))
        self.assertFalse(torch.equal(x, model._sample_states(1024, seed=2)))
        tau, w, a = x[:, :3].unbind(1)
        strike = a - model.contract.surrender_penalty * (a - model.contract.g_step).relu()
        for mask, fraction in (
            (tau < 0.05, 0.15), (w < 0.6, 0.45),
            ((w - a).abs() < 0.05, 0.14), ((w - strike).abs() < 0.05, 0.14),
        ):
            self.assertGreater(mask.double().mean().item(), fraction)


class TestLayerwiseJacobian(TestCase):
    def test_reachable_jacobian(self):
        m = small_model("5d", noise=.05)
        pool = m._make_pool(1, 32, 24, 8, 9, 23, reachable_fraction=.25)
        net = m.period_nets["1"]

        def residuals():
            return m._weighted(m._errors(1, pool), pool, COEF)

        opt = m._optimizer(net)
        _, actual = opt.linearize(residuals)
        _, expected = m._optimizer(net, jacobian="autograd").linearize(residuals)
        self.assertEqual(opt.jacobian, "layerwise")
        self.assertLess(float((actual - expected).abs().max()), 1e-12)

    def test_every_dimension_and_period(self):
        """The strict mode raises instead of falling back, and is checked against autograd."""
        for case in CASES:
            model = small_model(case, noise=0.05)
            for k in (2, 1):
                with self.subTest(case=case, k=k):
                    net = model.period_nets[str(k)]
                    pool = model._make_pool(k, 48, 32, 16, 9, seed=5)

                    def residuals():
                        return model._weighted(model._errors(k, pool), pool, COEF)

                    opt = model._optimizer(net)
                    r, J = opt.linearize(residuals)
                    self.assertEqual(opt.jacobian, "layerwise")
                    slow = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(residuals)
                    self.assertAllClose(r, slow[0], 1e-14)
                    self.assertAllClose(J, slow[1], 1e-11)
                    info = opt.step(residuals)
                    self.assertTrue(info.accepted)
                    self.assertLess(info.loss, info.previous_loss)
                    self.assertEqual(opt.jacobian, "layerwise")

    def test_architectures_with_shape_penalty(self):
        for dim, arch in itertools.product((2, 4, 5), ("modified_mlp", "mlp", "rwf_mlp")):
            torch.manual_seed(42)
            model = FLBackwardQVIPINN(dim, TWO_PERIODS, hidden_dim=6, num_layers=2,
                                      arch=arch, device="cpu")
            for k in (1, 2):
                with self.subTest(dim=dim, arch=arch, k=k):
                    net = model.period_nets[str(k)]
                    pool = model._make_pool(k, 16, 8, 4, 5, seed=5, n_no_arb=11,
                                            no_arb_margin=.01, no_arb_beta=None if k == 1 else 100.)
                    self.assertIsNotNone(pool.shape_root_weight)
                    coef = dict(COEF, no_arb_delta=.1, no_arb_gamma=.2, no_arb_va=.3)

                    def residuals():
                        return model._weighted(model._errors(k, pool, True), pool, coef)

                    opt = model._optimizer(net)
                    with patch.object(model, "_w_operator", wraps=model._w_operator) as op:
                        r, J = opt.linearize(residuals)
                        self.assertEqual(sum(c.args[1] is pool.shape_x for c in op.call_args_list), 1)
                    self.assertEqual(opt.jacobian, "layerwise")
                    self.assertEqual(J.shape[0], 16 + 8 + 4 * 4 + 3 * 11)
                    slow = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(residuals)
                    self.assertAllClose(r, slow[0], 1e-14)
                    self.assertLess((J - slow[1]).abs().max().item(), 1e-12)

    def test_refined_terminal_rad_and_geodesic_woodbury(self):
        model = small_model("5d")
        net = model.period_nets["1"]
        pool = model._make_pool(1, 16, 12, 4, 7, seed=5, refine_steps=4)
        _, coarse = model._terminal_rows(1, 12, 7, 10)
        self.assertTrue((pool.term_target >= coarse - 1e-13).all())
        rad = model._adapt_pool(1, pool, 18, 7, 4)
        again = model._adapt_pool(1, pool, 18, 7, 4)
        for key in ("term", "term_target"):
            self.assertFalse(torch.equal(getattr(pool, key), getattr(rad, key)))
            self.assertTrue(torch.equal(getattr(again, key), getattr(rad, key)))
        self.assertEqual(len(rad.term), 12)
        w, a, *z = rad.term[:, 1:].unbind(1)
        value, _, _ = model._impulse_with_refinement(1, w, a, dict(zip(model.factors, z)), 7, 4)
        torch.testing.assert_close(rad.term_target, value-net.baseline(*rad.term.unbind(1))[:, 0])
        def closure():
            return model._errors(1, rad, no_arb=True)
        opt = model._optimizer(net, solver="woodbury", geodesic=True)
        _, jac = opt.linearize(closure)
        _, ref = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(closure)
        self.assertLess((jac-ref).abs().max().item(), 1e-11)
        with patch.object(model, "_optimizer", wraps=model._optimizer) as make:
            h = model.fit(3, 2, 16, 12, 4, n_gamma=7, refine_steps=4, w_no_arb=1.,
                          scaling="identity", geodesic=True, solver="auto", log_every=0)
            self.assertEqual(make.call_args.kwargs, dict(solver="woodbury", geodesic=True))
        self.assertEqual(h["periods"][1]["jacobian"], "layerwise")

    def test_structure_errors_propagate(self):
        model = small_model("2d")
        strict = model._optimizer
        calls = []

        def broken(net, scaling="marquardt", jacobian="layerwise", **options):
            calls.append(jacobian)
            opt = strict(net, scaling, jacobian, **options)
            if jacobian == "layerwise":

                def fail(_):
                    raise StructureError("test")

                opt.step = fail
            return opt

        model._optimizer = broken
        with self.assertRaises(StructureError):
            model.fit(2, 1, n_pde=32, n_term=32, n_bc=8, n_gamma=9, log_every=0)
        self.assertEqual(calls, ["layerwise"])


class TestPlainDepletedDP(TestCase):
    def test_anniversary_regret_and_training(self):
        a = torch.tensor([.037, .1, .235, 1.], dtype=torch.float64).repeat(3)
        r = torch.tensor([-.02, .03, .08], dtype=a.dtype).repeat_interleave(4)
        w = torch.zeros_like(a)
        for dim in (2, 4):
            model = FLBackwardQVIPINN(dim, use_depleted_dp=True, hidden_dim=8, device="cpu")
            dp = model.depleted_dp
            self.assertEqual(dp.n_slopes, 10)
            if dim == 2:
                self.assertAlmostEqual(model.eval_value(0., 0., 1.), exact_w0_value(), delta=1e-10)
            factors = [] if dim == 2 else [w + .04, r]
            x = torch.stack([w, w, a, *factors], 1)
            for k in range(1, model.contract.n_periods):
                optimum = dp.eval(k, 0., a, r)
                self.assertAllClose(model._continuation(k)(w, a, *factors), dp.eval_continuation(k, a, r), 1e-12)
                for steps in (0, 2):
                    g, stop = model.policy_fn(k, w, a, r=r, n_gamma=4, refine_steps=steps)
                    self.assertFalse(stop.any())
                    self.assertTrue(((g >= 0) & (g <= a)).all())
                    value = withdrawal_cashflow(g, .1, .1) + dp.eval_continuation(k, a-g, r)
                    self.assertAllClose(value, optimum, 1e-8)
                    base = model.period_nets[str(k)].baseline(*x.unbind(1))[:, 0]
                    self.assertAllClose(model._terminal_target(k, x, 4, steps) + base, optimum, 1e-8)

    def test_cutoff_mortality_and_greeks(self):
        for dim, params in (CASES["2d_mortality"], CASES["4d_gompertz"]):
            model = FLBackwardQVIPINN(dim, market_params=params, device="cpu", use_depleted_dp=True)
            self.assertIs(model.depleted_dp, FLBackwardQVIPINN(
                dim, market_params=params, device="cpu", use_depleted_dp=True).depleted_dp)
            if dim == 2:
                self.assertAlmostEqual(model.eval_value(0., 0., 1.), exact_w0_value(bs_params=params), delta=1e-10)
            else:
                self.assertEqual(model.depleted_dp.mortality_age_x0, 65.)
            w = torch.tensor([0., 1e-7, 1.00001e-7, .5], dtype=torch.float64)
            factors = [] if dim == 2 else [w * 0 + .04, w * 0 + .03]
            args = (w, torch.full_like(w, .235), *factors)
            with patch.object(model, "use_depleted_dp", False):
                old = model.eval_value(.5, w, .235)
                old_cont = model._continuation(1)(*args)
            self.assertAllClose(model._continuation(1)(*args)[2:], old_cont[2:], 0.)
            value = model.eval_value(.5, w, .235)
            self.assertAllClose(value[2:], old[2:], 0.)
            exact = model.depleted_dp.eval_with_grads(1, .5, .235)
            self.assertAllClose(value[:2], exact["V"].expand(2), 1e-12)
            greeks = model.eval_value_and_greeks(.5, w, .235)
            self.assertAllClose(greeks["V"], value, 1e-12)
            if dim == 4:
                self.assertAllClose(greeks["rho"][:2], exact["V_r"].expand(2), 1e-12)
                self.assertAllClose(greeks["vega_v"][:2], [0., 0.], 0.)

    def test_checkpoint_and_zero_guarantee(self):
        with self.assertRaisesRegex(ValueError, "2D and 4D"):
            FLBackwardQVIPINN(5, device="cpu", use_depleted_dp=True)
        c = GMWBContract(guaranteed_rate=0.)
        model = FLBackwardQVIPINN(2, contract=c, device="cpu", use_depleted_dp=True)
        self.assertAlmostEqual(model.eval_value(0., 0., 1.), exact_w0_value(c), delta=1e-10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plain.pt"
            model.save(path)
            self.assertTrue(model.load(path, "cpu").use_depleted_dp)
            self.assertFalse(model.load(path, "cpu", use_depleted_dp=False).use_depleted_dp)
            old = torch.load(path, weights_only=True, map_location="cpu")
            del old["use_depleted_dp"]
            torch.save(old, path)
            self.assertFalse(model.load(path, "cpu").use_depleted_dp)
            self.assertTrue(model.load(path, "cpu", use_depleted_dp=True).use_depleted_dp)


class TestEvaluation(TestCase):
    def test_signed_anniversary_decomposition(self):
        m = small_model("2d", GMWBContract(maturity=3., n_periods=3))
        paths = dict(w_ratio=torch.tensor([[0., 1.], [1., 1.], [1., 1.]], dtype=torch.float64),
                     cum_discount_survival=torch.full((3, 2), .75, dtype=torch.float64))
        w, a = paths["w_ratio"][0], torch.ones(2, dtype=torch.float64)
        target = apply_impulse_operator(m._continuation(1), w, a, m.contract, n_gamma=9)[0]
        want = .75 * (m.eval_value(1., w, a, side="minus") - target)
        errors, depleted = m.anniversary_residuals(paths, n_gamma=9)
        self.assertEqual(errors.shape, (2, 2))
        self.assertAllClose(errors[0], want, 1e-13)
        self.assertAllClose(depleted[0], want * (w == 0), 1e-13)
        with patch.object(m, "policy_fn", return_value=(torch.zeros_like(w), w.bool())):
            errors, _ = m.anniversary_residuals(paths)
            self.assertEqual(float(errors[1, 1]), 0.)

    def test_shape_factory_checkpoint(self):
        from pinnsurance.models.fl_shape_net import FLShapePeriodNet

        options = dict(n_strikes=3, n_a_gates=4)
        model = FLBackwardQVIPINN(2, TWO_PERIODS, arch="shape_convex", net_kwargs=options, device="cpu")
        options["n_strikes"] = 9
        self.assertIsInstance(model.period_nets["1"], FLShapePeriodNet)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shape.pt"
            model.save(path)
            other = FLBackwardQVIPINN.load(path, device="cpu")
        self.assertEqual(other.net_kwargs, dict(n_strikes=3, n_a_gates=4))
        self.assertAllClose(model.eval_value(0., W, A), other.eval_value(0., W, A), 0.)

    def test_greeks_match_autograd(self):
        for case in CASES:
            model = small_model(case)
            z = (V, R, MU)[: max(model.dim - 2, 0)]
            for t, k, tau in ((0.4, 1, 0.6), (1.3, 2, 0.7), (1.99, 2, 0.01)):
                with self.subTest(case=case, t=t):
                    got = model.eval_value_and_greeks(t, W, A, *z)
                    net = model.period_nets[str(k)]
                    want = compute_greeks(net, model.dim, torch.full_like(W, tau), W, A, *z)
                    for name, x in want.items():
                        if x is None:
                            self.assertIsNone(got[name])
                        else:
                            self.assertAllClose(got[name], x, 1e-8)

    def test_greeks_at_degenerate_states(self):
        for case in ("2d", "5d"):
            g = small_model(case).eval_value_and_greeks(1.5, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.5, 0.0]))
            for x in g.values():
                self.assertTrue(x is None or bool(np.isfinite(x).all()))
            self.assertEqual(g["V"][0], 0.0)

    def test_sides_of_an_anniversary(self):
        m = small_model("2d")
        with torch.no_grad():
            before = m.period_nets["1"](torch.zeros_like(W), W, A)
            after = m.period_nets["2"](torch.ones_like(W), W, A)
        self.assertAllClose(m.eval_value(1.0, W, A), before, 1e-12)
        self.assertAllClose(m.eval_value(1.0, W, A, side="minus"), before, 1e-12)
        self.assertAllClose(m.eval_value(1.0, W, A, side="plus"), after, 1e-12)
        self.assertAllClose(m.eval_value_and_greeks(1.0, W, A)["V"], after, 1e-12)
        self.assertAllClose(m.eval_value_and_greeks(1.0, W, A, side="minus")["V"], before, 1e-12)
        for t in (0.0, 0.3, 1.7, 2.0):  # no jump there
            self.assertAllClose(m.eval_value(t, W, A), m.eval_value(t, W, A, side="plus"), 0.0)
            self.assertAllClose(m.eval_value(t, W, A), m.eval_value_and_greeks(t, W, A)["V"], 1e-12)
        self.assertAllClose(m.eval_value(2.0, W, A), terminal_payoff(W, A, 0.1, 0.1), 1e-14)
        with self.assertRaises(ValueError):
            m.eval_value(1.0, W, A, side="left")
        with self.assertRaises(ValueError):
            m.eval_value(2.1, W, A)

    def test_greeks_outside_the_box_match_bumps_of_the_value(self):
        m = small_model("5d")
        b, h = m.bounds, 1e-5
        base = dict(w=1.1, a=.7, v=.06, r=.03, mu=.01)
        greek = dict(w="delta", v="vega_v", r="rho", mu="mort_sens")
        for t in (.4, 1.3):
            for name, x in (("v", b.v_min / 2), ("v", b.v_max + .1), ("r", b.r_min - .01),
                            ("r", b.r_max + .05), ("mu", b.mu_min / 2), ("mu", b.mu_max + .1),
                            ("w", -.2), ("w", b.w_max + 1), ("a", 1.3), ("w", 1.2)):
                state = dict(base, **{name: x})
                g = m.eval_value_and_greeks(t, **state)
                for coord, key in greek.items():
                    up, down = (m.eval_value(t, **dict(state, **{coord: state[coord] + s * h})) for s in (1, -1))
                    self.assertAlmostEqual(g[key], (up - down) / (2 * h), delta=1e-6, msg=f"{name}={x} {key}")
                if name in ("v", "r", "mu"):
                    self.assertEqual(g[greek[name]], 0.)
                if name == "w" and not b.w_min <= x <= b.w_max:
                    self.assertEqual(g["gamma"], 0.)
        edge = m.eval_value_and_greeks(.4, **dict(base, v=b.v_max))  # not strictly outside
        self.assertNotEqual(edge["vega_v"], 0.)

    def test_nonfinite_greeks_are_reported(self):
        m = small_model("4d")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m.eval_value_and_greeks(.4, W, A, strict_finite=True)
        with torch.no_grad():
            m.period_nets["1"].net.out.bias.fill_(math.nan)
        with self.assertWarns(RuntimeWarning):
            self.assertTrue(math.isnan(m.eval_value_and_greeks(.4, 1., 1.)["V"]))
        with self.assertRaises(ValueError):
            m.eval_value_and_greeks(.4, 1., 1., strict_finite=True)

    def test_types_tail_and_exhausted_contract(self):
        m = small_model("4d")
        self.assertIsInstance(m.eval_value(0.0, 1.0, 1.0), float)
        self.assertIsInstance(m.eval_value(0.0, W.numpy(), 1.0), np.ndarray)
        got = m.eval_value(0.0, W.float().reshape(10, 6), 1.0)
        self.assertEqual((got.dtype, got.shape), (torch.float32, (10, 6)))
        self.assertEqual(m.eval_value(0.0, 0.0, 0.0), 0.0)
        slope = m.slopes[1] * math.exp(-0.015 * 0.6)
        self.assertAlmostEqual(m.eval_value(0.4, 6.0, 0.5) - m.eval_value(0.4, 4.0, 0.5), 2 * slope, places=12)
        g = m.eval_value_and_greeks(0.4, np.array([0.7, 6.0]), 0.5, chunk_size=1)
        self.assertAllClose(g["V"], m.eval_value(0.4, np.array([0.7, 6.0]), 0.5), 1e-12)
        self.assertAlmostEqual(g["delta"][1], slope, places=12)
        self.assertEqual(g["gamma"][1], 0.0)

    def test_policy(self):
        """Same result and types as ``BackwardQVIPINN`` holding the same networks."""
        for case in ("2d", "5d"):
            m = small_model(case, noise=0.01)
            z = (V, R, MU)[: m.dim - 2]
            twin = BackwardQVIPINN(m.dim, m.contract, m.market_params, hidden_dim=4, num_layers=1, device="cpu")
            twin.period_nets = m.period_nets
            gamma, surrender = m.policy_fn(1, W, A, *z)
            for got, want in zip((gamma, surrender), twin.policy_fn(1, W, A, *z)):
                self.assertTrue(torch.equal(got, want))
            dt = torch.ones_like(W)
            _, _, regime = apply_impulse_operator(
                lambda w, a, *y: m.period_nets["2"](dt[:1].expand_as(w), w, a, *y), W, A, m.contract, *z
            )
            self.assertTrue(torch.equal(surrender, regime == REGIME_SURRENDER))
            gamma_np, surrender_np = m.policy_fn(1, W.numpy(), A.numpy(), *(x.numpy() for x in z))
            self.assertEqual((gamma_np.dtype, surrender_np.dtype), (np.float64, np.bool_))
            self.assertTrue(np.array_equal(gamma_np, gamma.numpy()))
            self.assertFalse(bool(m.policy_fn(2, W, A, *z)[0].any()))

    def test_refine_policy(self):
        model = small_model("5d")
        c = model.contract

        def quadratic(k, post):
            g = 1 - post["a"]
            return 5 - (g - post["v"]).square() - withdrawal_cashflow(
                g, c.g_step, c.surrender_penalty
            )

        model._value = quadratic
        target = torch.tensor([0.037, 0.143, 0.224], dtype=torch.float64)
        grid, _ = model.policy_fn(1, 2., 1., target, n_gamma=7)
        refined, take = model.policy_fn(1, 2., 1., target, n_gamma=7, refine_steps=6)
        self.assertFalse(bool(take.any()))
        self.assertTrue(bool(((refined - target).abs() < (grid - target).abs()).all()))
        self.assertAllClose(refined, target, 0.01)
        self.assertEqual(model.policy_fn(1, 0., 0., refine_steps=6), (0., False))
        with self.assertRaises(ValueError):
            model.policy_fn(1, W, A, refine_steps=-1)

    def test_checkpoint_architectures(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "net.pt"
            for arch in ("modified_mlp", "mlp", "rwf_mlp"):
                model = FLBackwardQVIPINN(2, TWO_PERIODS, hidden_dim=8, arch=arch, device="cpu")
                model.save(path)
                ckpt = torch.load(path, weights_only=True)
                self.assertEqual(ckpt.pop("arch"), arch)
                if arch == "modified_mlp":
                    ckpt.pop("net_kwargs")
                    torch.save(ckpt, path)  # legacy checkpoint
                loaded = FLBackwardQVIPINN.load(path, device="cpu")
                self.assertEqual(loaded.arch, arch)
                self.assertAllClose(loaded.eval_value(0., W, A), model.eval_value(0., W, A), 0.)

    def test_save_load(self):
        m = FLBackwardQVIPINN(
            5, TWO_PERIODS, HestonHWParams(xi=0.2), MortalityParams(mu0=0.01), hidden_dim=8,
            num_layers=3, activation="tanh", device="cpu",
        )  # fmt: skip
        h = m.fit(2, 1, n_pde=32, n_term=32, n_bc=8, n_gamma=9, log_every=0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "model.pt"
            m.save(path)
            loaded = FLBackwardQVIPINN.load(path, device="cpu")
            other = Path(folder) / "other.pt"
            BackwardQVIPINN(2, TWO_PERIODS, hidden_dim=4, num_layers=1, device="cpu").save(other)
            with self.assertRaises(ValueError):
                FLBackwardQVIPINN.load(other, device="cpu")
        self.assertEqual(loaded.history, h)
        self.assertEqual((loaded.contract, loaded.market_params), (m.contract, m.market_params))
        self.assertEqual((loaded.mortality_params, loaded.dtype), (m.mortality_params, torch.float64))
        for t in (0.0, 1.0, 1.5):
            got, want = (x.eval_value(t, W, A, V, R, MU) for x in (loaded, m))
            self.assertTrue(torch.equal(got, want))


def seed_stability(dim: int = 2):
    """Optional paired CPU benchmark, separate from the fast unittest suite.

    With src and tests on PYTHONPATH run
    python -c "from test_fl_qvi_pinn import seed_stability; print(seed_stability())".
    Only the constant-rate 2D contract has a matching FD oracle.
    """
    c = GMWBContract(maturity=3., n_periods=3)
    fd = FD2DSolver(contract=c, n_w=161, n_a=51, n_tau=40).solve().price_at_inception() if dim == 2 else None
    results = {}
    for fraction in (0., .2):
        prices, rms = [], []
        for seed in range(2026, 2031):
            m = FLBackwardQVIPINN(dim, c, hidden_dim=16, num_layers=2, arch="rwf_mlp", device="cpu")
            h = m.fit(40, 25, n_pde=256, n_term=192, n_bc=32, n_gamma=17, seed=seed,
                      scaling="identity", log_every=0, inception_fraction=.1, reachable_fraction=fraction,
                      w_no_arb=.05, n_no_arb=64, no_arb_weights=(1., .5, 6.))
            if any(p["jacobian"] != "layerwise" for p in h["periods"].values() if p["steps"]):
                raise AssertionError("unexpected Jacobian fallback")
            prices.append(h["price_at_inception"])
            rms.append(h["mean_pde_rmse"])
        results[fraction] = dict(prices=prices, sd_bps=float(np.std(prices, ddof=1) * 1e4),
                                 max_fd_bps=None if fd is None else max(abs(x - fd) for x in prices) * 1e4,
                                 mean_pde_rmse=float(np.mean(rms)))
    return results


class TestTraining2D(TestCase):
    def test_low_wealth_shape_and_price(self):
        c = GMWBContract(maturity=3.0, n_periods=3)
        fd = FD2DSolver(contract=c, n_w=81, n_a=26, n_tau=20).solve().price_at_inception()

        def evaluate(weight):
            m = FLBackwardQVIPINN(2, c, hidden_dim=10, num_layers=2, arch="rwf_mlp", device="cpu")
            h = m.fit(20, 10, n_pde=96, n_term=96, n_bc=16, n_gamma=9, log_every=0,
                      scaling="identity", w_no_arb=weight)
            tau = sample(0.01, 1., 10, 512)
            w = sample(0.001, 0.6, 11, 512).requires_grad_()
            a = sample(0.001, 1., 12, 512).requires_grad_()
            slopes = []
            for k in (1, 2):
                self.assertEqual(h["periods"][k]["jacobian"], "layerwise")
                value = m.period_nets[str(k)](tau, w, a)
                delta, va = torch.autograd.grad(value.sum(), (w, a), create_graph=True)
                (gamma,) = torch.autograd.grad(delta.sum(), w)
                slopes.append(torch.stack([delta, gamma, va]).detach())
            s = torch.cat(slopes, dim=1)
            return abs(m.price_at_inception() - fd), (s < 0).sum(1), s.clamp(max=0).norm()

        error, counts, size = evaluate(0.0)
        penalized_error, penalized_counts, penalized_size = evaluate(1.0)
        self.assertLess(penalized_error, error)
        self.assertTrue(bool((penalized_counts < counts).all()))
        self.assertLess(penalized_counts.sum(), 0.65 * counts.sum())
        self.assertLess(penalized_size, 0.3 * size)

    def test_accuracy_against_finite_differences(self):
        contract = GMWBContract(maturity=3.0, n_periods=3)
        fd = FD2DSolver(contract=contract, n_w=81, n_a=26, n_tau=20).solve()
        model = FLBackwardQVIPINN(2, contract, hidden_dim=24, num_layers=2, device="cpu")
        start = time.perf_counter()
        h = model.fit(80, 40, n_pde=512, n_term=384, n_bc=64, log_every=0, scaling="identity")
        elapsed = time.perf_counter() - start
        price_bps = 1e4 * (model.price_at_inception() - fd.price_at_inception())
        w, a = np.meshgrid(np.linspace(0, 3, 31), np.linspace(0, 1, 11), indexing="ij")
        error = model.eval_value(0.0, w, a) - fd.eval_value(0.0, w, a)
        grid_bps = 1e4 * float(np.sqrt(np.mean(error**2)))
        print(
            f"\n2D, 3 periods: price error {price_bps:+.2f} bps, grid RMS {grid_bps:.1f} bps, "
            f"max PDE RMSE {h['max_pde_rmse']:.2e}, max terminal RMSE {h['max_term_rmse']:.2e}, "
            f"{elapsed:.1f}s"
        )
        self.assertLess(abs(price_bps), 25.0)
        self.assertLess(grid_bps, 60.0)

        periods = h["periods"]
        self.assertEqual(sorted(periods), [1, 2, 3])
        self.assertEqual(periods[3]["steps"], 0)  # the put ansatz is already exact
        self.assertLess(max(periods[3]["pde_rmse"], periods[3]["term_rmse"]), 1e-6)
        for k in (1, 2):
            self.assertEqual(periods[k]["jacobian"], "layerwise")
            self.assertLess(periods[k]["val_loss_final"], 0.1 * periods[k]["val_loss_initial"])
            log = periods[k]["log"]
            self.assertEqual(log[-1]["step"], periods[k]["steps"])
            best = min(log, key=lambda row: row["loss"])
            self.assertEqual(periods[k]["best_step"], best["step"])
            self.assertEqual(periods[k]["val_loss_final"], best["loss"])
        self.assertEqual(h["price_at_inception"], model.price_at_inception())
        self.assertEqual(h["max_pde_rmse"], max(p["pde_rmse"] for p in periods.values()))


class TestTrainingSmoke(TestCase):
    def test_optimizer_snapshot_is_independent(self):
        net = small_model("2d").period_nets["1"]
        opt = FLBackwardQVIPINN._optimizer(net)
        opt._diag = torch.ones(4)
        saved = _optimizer_state(opt)
        opt._diag.zero_()
        self.assertTrue((saved["diag"] == 1).all())
        opt.load_state_dict(saved)
        damping = opt.damping
        opt.resampled()
        self.assertEqual(opt.damping, damping)
        self.assertTrue((opt._diag == 1).all())

    def check(self, case: str, **options):
        dim, params = CASES[case]
        m = FLBackwardQVIPINN(dim, TWO_PERIODS, params, hidden_dim=16, num_layers=2, device="cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a fallback from the layerwise Jacobian warns
            h = m.fit(5, 3, n_pde=128, n_term=96, n_bc=16, n_gamma=9, log_every=0, **options)
        for k, p in h["periods"].items():
            with self.subTest(case=case, k=k):
                self.assertEqual(p["jacobian"], "layerwise")
                self.assertLess(p["val_loss_final"], p["val_loss_initial"])
        self.assertLess(h["periods"][2]["term_rmse"], 1e-14)
        self.assertEqual(h["n_periods"], 2)
        self.assertTrue(math.isfinite(h["price_at_inception"]))
        z = (V, R, MU)[: max(dim - 2, 0)]
        g = m.eval_value_and_greeks(1.0, W, A, *z)
        present = [x for x in g.values() if x is not None]
        self.assertEqual(len(present), dim + 1)
        self.assertTrue(all(bool(torch.isfinite(x).all()) for x in present))

    def test_production_options_and_dispatch(self):
        """Bind the production recipes on CPU without taking any LM steps."""
        common = dict(device="cpu", hidden_dim=64, arch="modified_mlp", activation="silu")
        fit = dict(first_period_steps=35, warm_period_steps=20, n_pde=1536, n_term=1024,
                   n_bc=192, refine_steps=6, w_no_arb=1., solver="auto", scaling="identity")
        for cls, dim, rows in ((FLBackwardQVIPINN, 4, 4864), (FLBackwardQVIPINN, 5, 4864),
                               (FLRatchetQVIPINN, 4, 4240)):
            m = cls(dim, TWO_PERIODS, num_layers=3, **common)
            inspect.signature(m.fit).bind(**fit)
            self.assertEqual(_lm_solver(m.period_nets["1"], rows, "auto"), "woodbury")
        m = FLParametricPINO(TWO_PERIODS, num_layers=4, baseline_mode="hw_gompertz",
                             baseline_kwargs=dict(smooth_beta=40., c_rem=.35, terminal_v4=False),
                             **common)
        sizes = dict(n_pde=1024, n_term=768, n_bc=96, refine_steps=6, w_no_arb=1.,
                     n_no_arb=256, solver="auto")
        inspect.signature(m.fit).bind(first_period_steps=30, warm_period_steps=16, n_gamma=41,
                                      use_rad=True, n_rad_passes=2, **sizes)
        inspect.signature(polish_pino_on_policy_trajectories).bind(
            m, n_paths=2048, polish_steps=6, on_policy_fraction=.5, **sizes)
        net = m.period_nets["1"]
        self.assertEqual(sum(z.numel() for z in net.parameters()), 14657)
        self.assertEqual(_lm_solver(net, 2432, "auto"), "woodbury")
        self.assertEqual(_lm_solver(net, 7000, "auto"), "cg")
        self.assertEqual(_lm_solver(net, 7000, "woodbury"), "woodbury")
        self.assertEqual(_lm_solver(nn.Linear(2, 1), 3, "auto"), "auto")

    def test_2d_with_mortality_trains_the_last_period(self):
        self.check("2d_mortality")

    def test_4d(self):
        self.check("4d_gompertz")
        self.check("4d", scaling="identity")

    def test_5d(self):
        self.check("5d")

    def test_options(self):
        self.check("4d_gompertz", use_rad=False, use_ntk_balance=True)

    def test_weights_are_kept_only_if_they_validate(self):
        """A best loss that cannot be beaten must leave the initial weights untouched."""
        m = small_model("2d_mortality")
        net = m.period_nets["1"]
        before = {name: x.clone() for name, x in net.state_dict().items()}
        held_out = m._make_pool(1, 32, 32, 8, 9, seed=1)
        m._run_lm(1, held_out, 0.0, 4, (32, 32, 8, 9), COEF, True, False, 0, 7, "marquardt")
        for name, x in net.state_dict().items():
            self.assertTrue(torch.equal(x, before[name]))

    def test_intermediate_checkpoint_and_optimizer_state(self):
        """The best validated step wins, with its damping, and seeds the next pool."""
        coef = dict(COEF, no_arb_delta=.1, no_arb_gamma=.1, no_arb_va=.1)
        for stateful in (True, False):
            m = small_model("2d_mortality")
            net = m.period_nets["1"]
            held_out = m._make_pool(1, 32, 32, 8, 9, seed=1, n_no_arb=16)
            # Scripted held-out losses. Steps 1, 5, 10, 12 are validated in pass one (60% of
            # 20 steps) and 15, 20 in pass two; step 5 is the best.
            losses = iter([5., 1., 3., 4., 2., 1.])
            metrics, make, adapt = m._metrics, m._optimizer, m._adapt_pool
            seen, opts, at_refresh = {}, [], []

            def scripted(k, pool, c):
                out = dict(metrics(k, pool, c), loss=next(losses))
                state = opts[0].damping, opts[0]._growth
                seen[len(seen)] = {n: x.clone() for n, x in net.state_dict().items()}, state
                return out

            def optimizer(*args, **kwargs):
                opt = make(*args, **kwargs)
                opts.append(opt)
                if not stateful:
                    opt.state_dict = None
                return opt

            def refresh(*args, **kwargs):
                at_refresh.append(({n: x.clone() for n, x in net.state_dict().items()}, opts[0].damping))
                return adapt(*args, **kwargs)

            m._metrics, m._optimizer, m._adapt_pool = scripted, optimizer, refresh
            done, log, _, best_step = m._run_lm(
                1, held_out, 10., 20, (32, 32, 8, 9), coef, True, False, 0, 7, "identity")
            self.assertEqual((done, best_step), (20, 5))
            self.assertEqual([row["step"] for row in log], [1, 5, 10, 12, 15, 20])
            weights, (damping, _) = seen[1]
            for state in (at_refresh[0][0], net.state_dict()):  # an equal later loss does not win
                for name, x in state.items():
                    self.assertTrue(torch.equal(x, weights[name]))
            self.assertFalse(torch.equal(seen[3][0]["net.out.weight"], weights["net.out.weight"]))
            self.assertNotEqual(seen[3][1][0], damping)
            self.assertEqual(at_refresh[0][1], damping if stateful else seen[3][1][0])
            self.assertEqual(opts[0].damping, damping if stateful else seen[5][1][0])
            for key in ("pde_rmse", "term_rmse", "bc_rmse", "w0_rmse", "wmax_rmse", "a0_rmse", "zero_rmse",
                        "no_arb_delta_rmse", "no_arb_gamma_rmse", "no_arb_va_rmse"):
                self.assertTrue(all(math.isfinite(row[key]) for row in log), key)

    def test_history_has_validation_components(self):
        m = small_model("2d")
        h = m.fit(6, 3, 32, 32, 8, n_gamma=9, w_no_arb=.1, n_no_arb=16, log_every=0)
        self.assertEqual((h["periods"][2]["best_step"], h["periods"][2]["log"]), (0, []))
        p = h["periods"][1]
        row = next(x for x in p["log"] if x["step"] == p["best_step"])
        for name, x in p["validation"].items():
            self.assertAlmostEqual(row[name], x, places=14)
        self.assertEqual(p["validation"]["pde_rmse"], p["pde_rmse"])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            small_model("2d").fit(n_pde=0)
        for bad in (dict(refine_steps=-1), dict(solver="bad")):
            with self.assertRaises(ValueError):
                small_model("2d").fit(**bad)
            with self.assertRaises(ValueError):
                small_model("2d")._terminal_rows(1, 8, 5, 1, **bad)


if __name__ == "__main__":
    unittest.main()

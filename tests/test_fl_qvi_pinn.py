"""CPU unit tests for the Levenberg-Marquardt QVI-PINN built on ``fltorch``."""

from __future__ import annotations

import inspect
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

from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN, FLPeriodNet, _lm_solver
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
from pinnsurance.solvers.fd_2d import FD2DSolver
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
    def test_shape_residual_includes_put_derivatives(self):
        model = small_model("5d")
        x = model._sample_states(48, 19)
        for k in (1, 2):
            tau, w, a, *z = x.unbind(1)
            w, a = w.requires_grad_(), a.requires_grad_()
            value = model.period_nets[str(k)](tau, w, a, *z)
            delta, va = torch.autograd.grad(value.sum(), (w, a), create_graph=True)
            (gamma,) = torch.autograd.grad(delta.sum(), w)
            violations = nn.functional.softplus(-torch.stack([delta, gamma, va]), beta=1000.)
            self.assertAllClose(model._no_arb(k, x), violations.norm(dim=0), 2e-11)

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
                    self.assertAllClose(got, want, 1e-11)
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
                    self.assertAllClose(got["wmax"], greeks["gamma"], 1e-10)
                    c = compute_greeks(net.correction, model.dim, *pool.a0.unbind(1))
                    want = c["V"][:, 0]
                    if model.has_mortality:
                        want = want - pool.a0[:, 1] * c["delta"][:, 0]
                    self.assertAllClose(got["a0"], want, 1e-12)
                    self.assertAllClose(got["zero"], net(*pool.zero.unbind(1)), 1e-12)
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
        for arch in ("modified_mlp", "mlp", "rwf_mlp"):
            torch.manual_seed(42)
            model = FLBackwardQVIPINN(5, TWO_PERIODS, hidden_dim=6, num_layers=2,
                                      arch=arch, device="cpu")
            for k in (1, 2):
                net = model.period_nets[str(k)]
                pool = model._make_pool(k, 16, 8, 4, 5, seed=5)
                coef = dict(COEF, no_arb=0.1)

                def residuals():
                    return model._weighted(model._errors(k, pool, True), pool, coef)

                opt = model._optimizer(net)
                r, J = opt.linearize(residuals)
                self.assertEqual(opt.jacobian, "layerwise")
                slow = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(residuals)
                self.assertAllClose(r, slow[0], 1e-14)
                self.assertLess((J - slow[1]).abs().max().item(), 1e-11)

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


class TestEvaluation(TestCase):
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
            self.assertEqual(periods[k]["log"][-1]["step"], periods[k]["steps"])
        self.assertEqual(h["price_at_inception"], model.price_at_inception())
        self.assertEqual(h["max_pde_rmse"], max(p["pde_rmse"] for p in periods.values()))


class TestTrainingSmoke(TestCase):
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

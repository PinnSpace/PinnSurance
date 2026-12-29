"""CPU unit tests for the PINN networks, PDE operators and the backward QVI solver."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

from pinnsurance.models.networks import FiLMModifiedMLP, InputScaler, ModifiedMLP
from pinnsurance.models.pde_ops import (
    bs_2d_pde_residual,
    bs_put_baseline,
    compute_greeks,
    heston_hw_4d_pde_residual,
    heston_hw_mort_5d_pde_residual,
)
from pinnsurance.models.qvi_pinn import (
    REGIME_EXCESS,
    REGIME_GUARANTEED,
    REGIME_HOLD,
    REGIME_SURRENDER,
    BackwardQVIPINN,
    PeriodNet,
    apply_impulse_operator,
)
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    gompertz_mortality,
    terminal_payoff,
)
from pinnsurance.solvers.fd_2d import FD2DSolver

ATOL = 1e-5


def sample(low: float, high: float, seed: int, n: int = 50) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(n, generator=gen, dtype=torch.float64)


TAU, W, A = sample(0.0, 1.0, 1), sample(0.0, 4.0, 2), sample(0.0, 1.0, 3)
V, R, MU = sample(0.005, 0.25, 4), sample(-0.02, 0.12, 5), sample(0.001, 0.06, 6)


def poly(tau, w, a, v=0.0, r=0.0, mu=0.0):
    """Test function (1 + tau^2) * P(w, a, v, r, mu) with every mixed partial non-zero."""
    p = w**2 * a + w * v**2 + w * r + v * r**2 + w**2 * v * r + w * mu**2 + mu * v
    return (1.0 + tau**2) * p


def poly_partials(tau, w, a, v=0.0, r=0.0, mu=0.0) -> dict[str, torch.Tensor]:
    """Hand-derived partial derivatives of :func:`poly`."""
    p = {
        "V_w": 2 * w * a + v**2 + r + 2 * w * v * r + mu**2,
        "V_ww": 2 * a + 2 * v * r,
        "V_v": 2 * w * v + r**2 + w**2 * r + mu,
        "V_vv": 2 * w,
        "V_r": w + 2 * v * r + w**2 * v,
        "V_rr": 2 * v,
        "V_wv": 2 * v + 2 * w * r,
        "V_wr": 1 + 2 * w * v,
        "V_vr": 2 * r + w**2,
        "V_mu": 2 * w * mu + v,
        "V_mumu": 2 * w,
    }
    out = {name: (1.0 + tau**2) * x for name, x in p.items()}
    out["V_tau"] = 2.0 * tau * poly(torch.zeros_like(tau), w, a, v, r, mu)
    return out


class TensorTestCase(unittest.TestCase):
    def assertAllClose(self, got, want, atol: float = ATOL) -> None:
        got = torch.as_tensor(got, dtype=torch.float64).detach().reshape(-1)
        want = torch.as_tensor(want, dtype=torch.float64).detach().reshape(-1)
        error = float((got - want).abs().max())
        self.assertLessEqual(error, atol)  # also fails on NaN


class TestResiduals(TensorTestCase):
    HHW = HestonHWParams(rho_sv=-0.7, rho_sr=0.2, rho_vr=0.15)

    def heston_residual(self, d, value, alpha, rho_sv, lam, p):
        """Residual dV/dtau - L_4D V written out term by term."""
        lv = (
            0.5 * V * W**2 * d["V_ww"]
            + 0.5 * p.xi**2 * V * d["V_vv"]
            + 0.5 * p.sigma_r**2 * d["V_rr"]
            + rho_sv * p.xi * V * W * d["V_wv"]
            + p.rho_sr * p.sigma_r * torch.sqrt(V) * W * d["V_wr"]
            + p.rho_vr * p.xi * p.sigma_r * torch.sqrt(V) * d["V_vr"]
            + (R - alpha) * W * d["V_w"]
            + p.kappa_v * (p.theta_v - V) * d["V_v"]
            + p.kappa_r * (p.theta_r - R) * d["V_r"]
            - (R + lam) * value
            + lam * W
        )
        return d["V_tau"] - lv

    def test_2d(self):
        p = BlackScholesParams(r=0.03, sigma=0.2, mortality_rate=0.01)
        d, value = poly_partials(TAU, W, A), poly(TAU, W, A)
        per_sample = (sample(0.005, 0.03, 7), sample(0.0, 0.05, 8))
        for alpha, lam in ((0.015, None), per_sample):
            hazard = p.mortality_rate if lam is None else lam
            lv = (
                0.5 * p.sigma**2 * W**2 * d["V_ww"]
                + (p.r - alpha) * W * d["V_w"]
                - (p.r + hazard) * value
                + hazard * W
            )
            res, got, grads = bs_2d_pde_residual(poly, TAU, W, A, alpha, p, lam_override=lam)
            self.assertEqual(res.shape, (50, 1))
            self.assertAllClose(res, d["V_tau"] - lv)
            self.assertAllClose(got, value)
            for name, grad in grads.items():
                self.assertAllClose(grad, d[name])

    def test_4d(self):
        d, value = poly_partials(TAU, W, A, V, R), poly(TAU, W, A, V, R)
        args = (poly, TAU, W, A, V, R)
        res, _, grads = heston_hw_4d_pde_residual(*args, 0.015, self.HHW)
        self.assertAllClose(res, self.heston_residual(d, value, 0.015, -0.7, 0.0, self.HHW))
        self.assertEqual(len(grads), 10)
        for name, grad in grads.items():
            self.assertAllClose(grad, d[name])

    def test_4d_per_sample_parameters(self):
        d, value = poly_partials(TAU, W, A, V, R), poly(TAU, W, A, V, R)
        alpha, rho, lam = sample(0.005, 0.03, 7), sample(-0.85, -0.3, 8), sample(0.0, 0.05, 9)
        res, _, _ = heston_hw_4d_pde_residual(
            poly, TAU, W, A, V, R, alpha, self.HHW, rho_sv_override=rho, lam_override=lam
        )
        self.assertAllClose(res, self.heston_residual(d, value, alpha, rho, lam, self.HHW))

    def test_4d_gompertz(self):
        p = HestonHWParams(rho_vr=0.15, mortality_age_x0=65.0)
        d, value = poly_partials(TAU, W, A, V, R), poly(TAU, W, A, V, R)
        res, _, _ = heston_hw_4d_pde_residual(poly, TAU, W, A, V, R, 0.015, p, period_t_end=4.0)
        lam = gompertz_mortality(4.0 - TAU, 65.0)
        self.assertAllClose(res, self.heston_residual(d, value, 0.015, p.rho_sv, lam, p))
        with self.assertRaises(ValueError):
            heston_hw_4d_pde_residual(poly, TAU, W, A, V, R, 0.015, p)

    def test_5d(self):
        m = MortalityParams()
        d, value = poly_partials(TAU, W, A, V, R, MU), poly(TAU, W, A, V, R, MU)
        res, _, grads = heston_hw_mort_5d_pde_residual(
            poly, TAU, W, A, V, R, MU, 0.015, self.HHW, m, period_t_end=6.0
        )
        theta = m.mu_bar0 * torch.exp(m.gompertz_b * (6.0 - TAU))
        mortality = (
            0.5 * m.sigma_mu**2 * MU * d["V_mumu"] + m.kappa_mu * (theta - MU) * d["V_mu"]
        )
        want = self.heston_residual(d, value, 0.015, -0.7, MU, self.HHW) - mortality
        self.assertAllClose(res, want)
        for name, grad in grads.items():
            self.assertAllClose(grad, d[name])

    def test_graph_control_and_inputs_untouched(self):
        scale = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)

        def fn(tau, w, a):
            self.assertFalse(a.requires_grad)
            return scale * poly(tau, w, a)

        p = BlackScholesParams()
        res, _, _ = bs_2d_pde_residual(fn, TAU, W, A, 0.015, p)
        res.square().mean().backward()
        self.assertGreater(abs(float(scale.grad)), 0.0)
        res, value, grads = bs_2d_pde_residual(fn, TAU, W, A, 0.015, p, create_graph=False)
        self.assertFalse(any(x.requires_grad for x in (res, value, *grads.values(), W)))

    def test_greeks(self):
        d = poly_partials(TAU, W, A, V, R, MU)
        g = compute_greeks(poly, 5, TAU, W, A, V, R, MU)
        self.assertAllClose(g["V"], poly(TAU, W, A, V, R, MU))
        pairs = {"delta": "V_w", "gamma": "V_ww", "vega_v": "V_v", "rho": "V_r", "mort_sens": "V_mu"}
        for greek, partial in pairs.items():
            self.assertAllClose(g[greek], d[partial])
        self.assertIsNone(compute_greeks(poly, 4, TAU, W, A, V, R)["mort_sens"])
        g = compute_greeks(poly, 2, TAU, W, A)
        self.assertAllClose(g["gamma"], poly_partials(TAU, W, A)["V_ww"])
        self.assertEqual([k for k, x in g.items() if x is None], ["vega_v", "rho", "mort_sens"])


class TestPutBaseline(TensorTestCase):
    def test_matches_black_scholes(self):
        r, alpha = 0.03, 0.015
        tau, w = TAU.numpy() + 1e-3, W.numpy() + 1e-3
        strike, sigma = A.numpy() + 1e-2, np.sqrt(V.numpy())
        d1 = (np.log(w / strike) + (r - alpha + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
        d2 = d1 - sigma * np.sqrt(tau)
        put = strike * np.exp(-r * tau) * norm.cdf(-d2) - w * np.exp(-alpha * tau) * norm.cdf(-d1)
        args = [torch.tensor(x) for x in (tau, w, strike, sigma)]
        got = bs_put_baseline(*args[:3], r, alpha, args[3])
        self.assertAllClose(got, put, 1e-12)
        got = bs_put_baseline(*(x.float() for x in args[:3]), r, alpha, args[3].float())
        self.assertEqual(got.dtype, torch.float32)
        self.assertAllClose(got, put, 1e-6)
        g = compute_greeks(lambda t, x, k: bs_put_baseline(t, x, k, r, alpha, 0.2), 2, *args[:3])
        d1 = (np.log(w / strike) + (r - alpha + 0.02) * tau) / (0.2 * np.sqrt(tau))
        decay = np.exp(-alpha * tau)
        self.assertAllClose(g["delta"], -decay * norm.cdf(-d1), 1e-10)
        self.assertAllClose(g["gamma"], decay * norm.pdf(d1) / (w * 0.2 * np.sqrt(tau)), 1e-7)

    def test_scalars_and_limits(self):
        disc = math.exp(-0.03 * 0.5)
        self.assertAllClose(bs_put_baseline(0.5, 0.0, 0.8, 0.03, 0.01, 0.2), 0.8 * disc, 1e-12)
        self.assertAllClose(bs_put_baseline(0.5, 0.7, 0.0, 0.03, 0.01, 0.2), 0.0, 0.0)
        self.assertAllClose(bs_put_baseline(0.0, 0.7, 0.8, 0.03, 0.01, 0.2), 0.1, 1e-12)
        self.assertAllClose(bs_put_baseline(0.0, 0.9, 0.8, 0.03, 0.01, 0.2), 0.0, 0.0)

    def test_solves_the_pde(self):
        p = BlackScholesParams()

        def put(tau, w, a):
            return bs_put_baseline(tau, w, a, p.r, 0.015, p.sigma)

        res, _, _ = bs_2d_pde_residual(put, TAU + 0.01, W, A, 0.015, p)
        self.assertAllClose(res, torch.zeros(50), 1e-9)

    def test_no_nan_on_the_degenerate_set(self):
        """Derivatives up to third order are finite on and next to w = 0, K = 0, tau = 0."""
        edge = [0.0, 1e-12, 1e-8, 1.1e-8, 1e-4, 0.5]
        for dtype in (torch.float32, torch.float64):
            grid = torch.cartesian_prod(*[torch.tensor(edge, dtype=dtype)] * 3)
            tau, w, strike = (x.clone().requires_grad_() for x in grid.unbind(1))
            sigma = torch.full_like(w, 0.2).requires_grad_()
            leaves = (tau, w, strike, sigma)
            put = bs_put_baseline(tau, w, strike, 0.03, 0.015, sigma)
            first = torch.autograd.grad(put.sum(), leaves, create_graph=True)
            second = torch.autograd.grad(first[1].sum(), leaves, create_graph=True)
            third = torch.autograd.grad(second[1].sum(), leaves)
            for x in (put, *first, *second, *third):
                self.assertTrue(bool(torch.isfinite(x).all()))
            wealth_is_zero = (w == 0) & (strike > 0)
            self.assertAllClose(first[1][wealth_is_zero], -torch.exp(-0.015 * tau[wealth_is_zero]))


class TestNetworks(TensorTestCase):
    def test_scaler(self):
        scaler = InputScaler([0.0, -1.0], [4.0, 3.0])
        x = torch.tensor([[0.0, -1.0], [4.0, 3.0], [2.0, 1.0]], requires_grad=True)
        y = scaler(x)
        self.assertAllClose(y, [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0], 1e-6)
        self.assertAllClose(torch.autograd.grad(y.sum(), x)[0], torch.full((3, 2), 0.5), 1e-6)
        self.assertEqual(set(dict(scaler.named_buffers())), {"low", "high"})
        with self.assertRaises(ValueError):
            InputScaler([0.0], [0.0])

    def test_residual_architecture(self):
        net = ModifiedMLP(3, hidden_dim=16, num_layers=2, out_dim=2, low=[0.0] * 3, high=[1.0] * 3)
        x = torch.rand(5, 3)
        z = torch.nn.functional.silu(net.embed(2.0 * x - 1.0))
        for block in net.blocks:
            z = z + torch.nn.functional.silu(block(z))
        self.assertEqual(net(x).shape, (5, 2))
        self.assertAllClose(net(x), net.head(z), 1e-6)
        zero = ModifiedMLP(3, hidden_dim=8, head_gain=0.0)
        self.assertEqual(float(zero(x).detach().abs().max()), 0.0)

    def test_film(self):
        net = FiLMModifiedMLP(3, hidden_dim=16, num_layers=2)
        x = torch.rand(5, 3)
        zeros = [(torch.zeros(5, 16), torch.zeros(1, 16))] * 2
        self.assertAllClose(net(x), net(x, film_params=zeros), 0.0)
        gen = torch.Generator().manual_seed(0)
        film = [(torch.randn(5, 16, generator=gen), torch.randn(16, generator=gen)) for _ in "ab"]
        z = torch.nn.functional.silu(net.embed(x))
        for block, (gamma, beta) in zip(net.blocks, film):
            z = z + torch.nn.functional.silu((1 + gamma) * block(z) + beta)
        self.assertAllClose(net(x, film), net.head(z), 1e-6)
        self.assertGreater(float((net(x, film) - net(x)).detach().abs().max()), 1e-4)
        with self.assertRaises(ValueError):
            net(x, film[:1])


class TestPeriodNet(TensorTestCase):
    def test_put_ansatz_has_exact_terminal_condition(self):
        """Holds for arbitrary weights, since the correction is multiplied by tau."""
        c = GMWBContract()
        low, high = [0.0, 0.0, 0.0, 0.005, -0.02, 0.001], [1.0, 4.0, 1.0, 0.25, 0.12, 0.06]
        for dim in (2, 4, 5):
            net = PeriodNet(
                dim, 1.0, c.fee_rate, low[: dim + 1], high[: dim + 1], hidden_dim=16,
                use_put_baseline=True, bs_r=0.03, bs_sigma=0.2, g_step=0.1, kappa=0.1,
            )  # fmt: skip
            torch.nn.init.normal_(net.mlp.head.weight)
            coords = [torch.zeros_like(W), W, A, V, R, MU][: dim + 1]
            self.assertAllClose(net(*coords), terminal_payoff(W, A, 0.1, 0.1), 1e-6)

    def test_interior_ansatz(self):
        net = PeriodNet(2, 0.95, 0.015, [0.0] * 3, [1.0, 4.0, 1.0], hidden_dim=16)
        x = torch.stack([TAU, W, A], dim=1).float()
        want = 0.95 * torch.exp(-0.015 * x[:, 0:1]) * x[:, 1:2] + net.mlp(x)
        self.assertAllClose(net(TAU, W, A), want, 1e-6)


class TestImpulseOperator(TensorTestCase):
    CONTRACT = GMWBContract()  # G = 0.1, kappa = 0.1

    def check(self, eval_next, w, a, value, gamma, regime):
        state = [torch.tensor([x], dtype=torch.float64) for x in (w, a)]
        got = apply_impulse_operator(eval_next, *state, self.CONTRACT)
        self.assertAllClose(got[0], value, 1e-12)
        self.assertAllClose(got[1], gamma, 1e-12)
        self.assertEqual(got[2].dtype, torch.int64)
        self.assertEqual(int(got[2]), regime)

    def test_regimes(self):
        self.check(lambda w, a: w + 5 * a, 1.0, 0.8, 5.0, 0.0, REGIME_HOLD)
        self.check(lambda w, a: 0.95 * w, 1.0, 1.0, 0.1 + 0.95 * 0.9, 0.1, REGIME_GUARANTEED)
        self.check(lambda w, a: 0.5 * w, 0.5, 1.0, 0.91, 1.0, REGIME_EXCESS)
        self.check(lambda w, a: 0.0 * w, 1.0, 0.2, 0.91, 0.0, REGIME_SURRENDER)

    def test_factors_shapes_and_chunks(self):
        def eval_next(w, a, v, r, mu):
            self.assertEqual({x.dim() for x in (w, a, v, r, mu)}, {1})
            return torch.sqrt(w + a) + v * w - r * a + mu

        w, a = W.reshape(10, 5), A.reshape(10, 5)
        z = dict(v=V.reshape(10, 5), r=torch.tensor(0.03).double(), mu=MU.reshape(10, 5))
        whole = apply_impulse_operator(eval_next, w, a, self.CONTRACT, **z)
        parts = apply_impulse_operator(eval_next, w, a, self.CONTRACT, **z, chunk_size=97)
        for x, y in zip(whole, parts):
            self.assertEqual(x.shape, (10, 5))
            self.assertTrue(torch.equal(x, y))


class TestSolver2D(TensorTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = BackwardQVIPINN(
            2, contract=GMWBContract(maturity=3.0, n_periods=3), hidden_dim=32, num_layers=2,
            device="cpu",
        )  # fmt: skip
        cls.history = cls.model.fit(
            first_period_steps=600, warm_period_steps=300, batch_size=256, log_every=0
        )

    def test_history(self):
        periods = self.history["periods"]
        self.assertEqual(sorted(periods), [1, 2, 3])
        self.assertEqual(periods[3]["steps"], 0)  # the put ansatz is already exact
        self.assertLess(periods[3]["term_rmse"], 1e-6)
        self.assertLess(periods[3]["pde_rmse"], 1e-6)
        for k in (1, 2):
            self.assertLess(periods[k]["val_loss_final"], 0.5 * periods[k]["val_loss_initial"])
            self.assertEqual(periods[k]["log"][-1]["step"], periods[k]["steps"])
        self.assertEqual(self.history["price_at_inception"], self.model.price_at_inception())

    def test_close_to_finite_differences(self):
        """Even this tiny network and budget gets within a few percent of the FD solution."""
        fd = FD2DSolver(contract=self.model.contract, n_w=81, n_a=21, n_tau=20).solve()
        w, a = np.meshgrid(np.linspace(0, 3, 13), np.linspace(0, 1, 6), indexing="ij")
        for t, bound in ((2.0, 1e-3), (1.0, 0.04), (0.0, 0.05)):
            error = self.model.eval_value(t, w, a) - fd.eval_value(t, w, a, side="plus")
            self.assertLess(float(np.sqrt(np.mean(error**2))), bound)

    def test_eval_value_types_and_time_convention(self):
        m = self.model
        self.assertIsInstance(m.eval_value(0.0, 1.0, 1.0), float)
        self.assertIsInstance(m.eval_value(0.0, W.numpy(), 1.0), np.ndarray)
        got = m.eval_value(0.0, W.float().reshape(10, 5), 1.0)
        self.assertEqual((got.dtype, got.shape), (torch.float32, (10, 5)))
        self.assertAllClose(m.eval_value(3.0, W, A), terminal_payoff(W, A, 0.1, 0.1), 1e-12)
        # t_1 is post-withdrawal: period 2 at tau = dt, continuous from the right
        with torch.no_grad():
            want = m.period_nets["2"](torch.ones_like(W), W, A)
        self.assertAllClose(m.eval_value(1.0, W, A), want, 1e-6)
        self.assertAllClose(m.eval_value(1.0, W, A), m.eval_value(1.0001, W, A), 1e-3)
        mixed = m.eval_value(np.array([0.0, 1.0, 3.0]), 1.0, 0.5)
        self.assertAllClose(mixed, [m.eval_value(t, 1.0, 0.5) for t in (0.0, 1.0, 3.0)], 1e-6)
        with self.assertRaises(ValueError):
            m.eval_value(3.1, 1.0, 1.0)

    def test_linear_tail_and_greeks(self):
        m = self.model
        slope = m.slopes[1] * math.exp(-0.015 * 0.6)
        jump = m.eval_value(0.4, 6.0, 0.5) - m.eval_value(0.4, 4.0, 0.5)
        self.assertAlmostEqual(jump, 2.0 * slope, places=5)
        g = m.eval_value_and_greeks(0.4, np.array([0.7, 6.0]), 0.5, chunk_size=1)
        self.assertAllClose(g["V"], m.eval_value(0.4, np.array([0.7, 6.0]), 0.5), 1e-6)
        h = 1e-2
        up, down = m.eval_value(0.4, 0.7 + h, 0.5), m.eval_value(0.4, 0.7 - h, 0.5)
        self.assertAllClose(g["delta"], [(up - down) / (2 * h), slope], 2e-3)
        self.assertEqual(g["gamma"][1], 0.0)
        self.assertTrue(all(g[name] is None for name in ("vega_v", "rho", "mort_sens")))
        g = m.eval_value_and_greeks(3.0, torch.tensor([0.2, 2.0]), 0.5)
        self.assertAllClose(g["delta"], [0.0, 1.0], 0.0)

    def test_policy(self):
        gamma, surrender = self.model.policy_fn(1, W.numpy(), A.numpy())
        self.assertEqual((gamma.dtype, surrender.dtype), (np.float64, np.bool_))
        self.assertTrue(np.all((gamma >= 0.0) & (gamma <= A.numpy())))
        self.assertTrue(np.all(gamma[surrender] == 0.0))
        gamma_t, surrender_t = self.model.policy_fn(1, W, A)
        self.assertTrue(np.array_equal(gamma_t.numpy(), gamma))
        self.assertEqual(surrender_t.dtype, torch.bool)
        gamma, surrender = self.model.policy_fn(3, W, A)
        self.assertFalse(bool(gamma.any() or surrender.any()))
        # Deep in the money the guarantee is cashed in one period early.
        gamma, surrender = self.model.policy_fn(2, 0.1, 1.0)
        self.assertGreater(gamma, 0.5)
        self.assertFalse(surrender)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "model.pt"
            self.model.save(path)
            loaded = BackwardQVIPINN.load(path, device="cpu")
        self.assertEqual(loaded.contract, self.model.contract)
        self.assertEqual(loaded.history, self.history)
        flags = [net.use_put_baseline for net in loaded.period_nets.values()]
        self.assertEqual(flags, [False, False, True])
        for t in (0.0, 1.5, 2.5):
            self.assertTrue(torch.equal(loaded.eval_value(t, W, A), self.model.eval_value(t, W, A)))


class TestSolverSmoke(TensorTestCase):
    def test_4d_and_5d(self):
        contract = GMWBContract(maturity=2.0, n_periods=2)
        cases = [
            (4, HestonHWParams()),
            (4, HestonHWParams(mortality_age_x0=65.0)),
            (5, HestonHWParams()),
        ]
        for dim, params in cases:
            m = BackwardQVIPINN(dim, contract, params, hidden_dim=16, num_layers=2, device="cpu")
            h = m.fit(first_period_steps=1, warm_period_steps=1, batch_size=32, log_every=0)
            self.assertEqual(h["periods"][2]["steps"], 1)
            # The frozen-factor put is a good but, unlike in 2D, not an exact solution.
            self.assertLess(h["periods"][2]["term_rmse"], 1e-6)
            self.assertLess(h["periods"][2]["pde_rmse"], 0.5)
            self.assertTrue(math.isfinite(h["price_at_inception"]))
            z = (V, R, MU)[: dim - 2]
            g = m.eval_value_and_greeks(1.5, W, A, *z)
            present = [name for name, x in g.items() if x is not None]
            self.assertEqual(len(present), dim + 1)
            self.assertTrue(all(bool(torch.isfinite(g[name]).all()) for name in present))
            gamma, surrender = m.policy_fn(1, W, A, *z)
            self.assertEqual((gamma.shape, surrender.dtype), (W.shape, torch.bool))

    def test_2d_with_mortality_trains_the_last_period(self):
        m = BackwardQVIPINN(
            2, GMWBContract(maturity=1.0, n_periods=1), BlackScholesParams(mortality_rate=0.02),
            hidden_dim=16, num_layers=2, device="cpu",
        )  # fmt: skip
        h = m.fit(first_period_steps=60, batch_size=128, log_every=0, lbfgs_steps=5)["periods"][1]
        self.assertEqual(h["steps"], 60)
        self.assertLess(h["val_loss_final"], h["val_loss_initial"])


if __name__ == "__main__":
    unittest.main()

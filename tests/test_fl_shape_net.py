"""CPU checks. Run benchmark() explicitly for the longer FD comparison."""
import io
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import fltorch as fl
import numpy as np
import torch

from pinnsurance.analysis.higher_greeks import validate_sr11_7_multi_period
from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN
from pinnsurance.models.fl_shape_net import FLShapePeriodNet
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.specs import GMWBContract


def model(d=2, n=2, shape=True):
    c = GMWBContract(maturity=float(n), n_periods=n)
    return FLBackwardQVIPINN(
        d, contract=c, device="cpu", hidden_dim=12, num_layers=2,
        arch="shape_convex" if shape else "mlp",
        net_kwargs={"n_strikes": 8, "n_a_gates": 10} if shape else None,
    )


def benchmark():
    torch.set_num_threads(1)
    w, a = np.meshgrid(np.linspace(0, 3, 51), np.linspace(0, 1, 31), indexing="ij")
    for n in (2, 10):
        fd = FD2DSolver(contract=model(n=n).contract, n_w=321, n_a=101, n_tau=80).solve()
        ref = fd.eval_value(0., w, a)
        mixed = np.diff(np.diff(ref, axis=0), axis=1) / (.06 / 30)
        print(n, "FD", fd.price_at_inception(), "mixed", mixed.min(), mixed.max(),
              "positive >1e-4", (mixed > 1e-4).sum(), flush=True)
        for shape, penalty in [(True, 0.), (False, 0.), (False, .05)]:
            b = model(n=n, shape=shape)
            start = time.perf_counter()
            with redirect_stdout(io.StringIO()):
                hist = b.fit(first_period_steps=25, warm_period_steps=15,
                             n_pde=256, n_term=512, n_bc=32, n_gamma=41,
                             use_rad=False, w_no_arb=penalty, w_term=25., seed=2026)
            seconds = time.perf_counter() - start
            err = 1e4 * np.abs(b.eval_value(0., w, a) - ref)
            inc = 1e4 * abs(hist["price_at_inception"] - fd.price_at_inception())
            report = validate_sr11_7_multi_period(b, 2, device="cpu")
            rms = np.sqrt(np.mean([s["pde_rms"] ** 2 for s in report["slices"]]))
            print(n, shape, penalty, inc, np.median(err), err.max(), rms, seconds,
                  report["summary"]["n_slices_failing_99pct"],
                  report["summary"]["n_slices_failing_pde"], flush=True)

def perturb(b, scale):
    with torch.no_grad():
        for p in b.period_nets.parameters():
            p.add_(scale * torch.randn_like(p))


def interior(b, n, seed):
    """Random states whose factors stay away from the box edges, for central differences."""
    x = b._sample_states(n, seed)
    net = b.period_nets["1"]
    lo, hi = net.x_low[3:], net.x_high[3:]
    x[:, 3:] = lo + (.1 + .8 * (x[:, 3:] - lo) / (hi - lo)) * (hi - lo)
    return x


def independent(net, x, dims, A, drift, kill):
    x = x.detach().requires_grad_(True)
    value = net(*x.unbind(1))
    grad = torch.autograd.grad(value.sum(), x, create_graph=True)[0]
    hess = torch.stack([
        torch.autograd.grad(grad[:, j].sum(), x, create_graph=True)[0][:, dims]
        for j in dims
    ], dim=1)
    L = (grad[:, dims] * drift).sum(1) + .5 * (A * hess).sum((1, 2)) - kill * value[:, 0]
    return torch.cat([value, grad, hess[:, :1, 0], L[:, None]], dim=1)


def jets(net, x, dims, A, drift, kill):
    def full(x):
        return net.tail_slope(x[:, :1]) * x[:, 1:2] + net.correction_from_x(x)

    d = fl.forward_operator(full, x, A=A, drift=drift, dims=dims, grad=True)
    gamma = fl.forward_operator(full, x, A=x.new_full((1, 1), 2.), dims=[1], grad=False)
    return torch.cat([d.value, d.grad[:, 0], gamma.lap, d.lap - kill[:, None] * d.value], dim=1)


class ShapeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def test_5d_terminal_death_atom(self):
        b = FLBackwardQVIPINN(5, device="cpu", arch="shape_convex", hidden_dim=12, num_layers=2,
                              net_kwargs={"death_atom": True})
        net = b.period_nets[str(b.contract.n_periods)]
        self.assertFalse(b.period_nets["1"].death_atom)
        t = torch.tensor([.1, .5, 1.], dtype=torch.float64)
        w = torch.tensor([0., 1e-10, 1e-7], dtype=t.dtype, requires_grad=True)
        a = torch.full_like(t, .6)
        z = (torch.full_like(t, .04), torch.full_like(t, .03), torch.full_like(t, .02))
        delta, = torch.autograd.grad(net(t, w, a, *z).sum(), w)
        # At initialization the learned log-hazard adjustment is zero.
        survival = torch.exp(-t * (.02 + .004 * t) / (1 + .25 * t))
        self.assertTrue((delta > 0).all())
        torch.testing.assert_close(delta.flatten(), net.equity_slope(t, *z) * (1 - survival),
                                   atol=2e-14, rtol=0.)
        x = torch.tensor([0., .4, 1.], dtype=t.dtype)
        face = a - net.kappa * (a - net.g_step).relu()
        torch.testing.assert_close(net(0 * t, x, a, *z).flatten(), torch.maximum(x, face))
        perturb(b, .15)
        states = interior(b, 128, 712)
        states[:, 0].clamp_(min=.01)
        states[:, 1] = states[:, 2] * .9
        args = (net, states, b._pde_dims, *b._operator(b.contract.n_periods, states))
        result = jets(*args)
        torch.testing.assert_close(result, independent(*args), atol=1e-10, rtol=1e-10)
        equity = net.equity_slope(states[:, 0], *states[:, 3:].unbind(1))
        self.assertTrue(((result[:, 2] >= 0) & (result[:, 2] <= equity)).all())
        self.assertTrue((result[:, [3, -2]] >= 0).all())  # V_a and V_ww
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "atom.pt"
            b.save(path)
            copy = FLBackwardQVIPINN.load(path, device="cpu")
            torch.testing.assert_close(copy.period_nets[str(b.contract.n_periods)](t, w, a, *z),
                                       net(t, w, a, *z))

    def test_2d_exact_propagation(self):
        b = model()
        for k in (1, 2):
            x = b._sample_states(1024, 345)
            x[:, 0].clamp_(min=.001)
            err = b._pde_residual(k, b._pde_rows(k, x))
            self.assertLess(float(err.detach().abs().max()), 1e-14)

    def test_factor_greeks_and_extension(self):
        for d in (4, 5):
            b = model(d)
            for k in (1, 2):
                net = b.period_nets[str(k)]
                x = b._sample_states(32, 712)
                x[:, 0] = .5
                x[:, 1] = .9 * x[:, 2]
                expected = independent(net, x, b._pde_dims, *b._operator(k, x))
                args = (k - .5, *x[:, 1:].unbind(1))
                got = b.eval_value_and_greeks(*args)
                for name, col in zip(("V", "delta", "gamma", "vega_v", "rho", "mort_sens"),
                                     [0, 2, d + 2, *range(4, d + 2)]):
                    torch.testing.assert_close(got[name], expected[:, col], atol=1e-12, rtol=0)
                x[:, 1] = b.bounds.w_max
                edge = net(*x.unbind(1))[:, 0]
                args = (k - .5, x[:, 1] + .5, *x[:, 2:].unbind(1))
                if d == 5:
                    slope = net.equity_slope(x[:, 0], *x[:, 3:].unbind(1)).detach()
                else:
                    slope = net.tail_slope(x[:, 0])
                tail = b.eval_value_and_greeks(*args)
                torch.testing.assert_close(b.eval_value(*args), edge + .5 * slope)
                torch.testing.assert_close(tail["V"], b.eval_value(*args))
                torch.testing.assert_close(tail["delta"], slope)
                self.assertTrue((tail["gamma"] == 0).all())

    def check_layerwise(self, net, x, dims, A, drift, kill):
        """Layerwise LM Jacobian of PDE and price rows against reverse mode, row by row."""
        args = (net, x, dims, A, drift, kill)

        def residual(y):
            return (y[:, 1] - y[:, -1], y[:, 0])

        opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
        r, jac = opt.linearize(lambda: residual(jets(*args)))
        ref = torch.cat(residual(independent(*args))) / (len(x) ** .5)
        rows = []
        for scalar in ref:
            grads = torch.autograd.grad(scalar, tuple(net.parameters()), retain_graph=True)
            rows.append(torch.cat([g.flatten() for g in grads]))
        self.assertEqual(opt.jacobian, "layerwise")  # no fallback
        torch.testing.assert_close(r, ref, atol=1e-12, rtol=0)
        torch.testing.assert_close(jac, torch.stack(rows), atol=1e-12, rtol=0)
        return jac

    def test_5d_tail_convexity(self):
        b = model(5, n=3)
        perturb(b, .2)
        wmax, m = b.bounds.w_max, b.contract.n_periods
        for k in range(1, m + 1):
            net = b.period_nets[str(k)]
            for case in ("random", "expiry", "a0"):
                with self.subTest(period=k, case=case), torch.no_grad():
                    x = b._sample_states(256, 40 + k)
                    x[:, 0].clamp_(min=.001)
                    if case == "expiry":
                        x[:, 0] = 0
                    elif case == "a0":
                        x[:, 2] = 0
                    tau, a, z = x[:, 0], x[:, 2], x[:, 3:].unbind(1)
                    E, B = net.equity_slope(tau, *z), net.tail_slope(tau)
                    if case != "expiry" or k < m:
                        self.assertTrue((E > B).all())
                        self.assertTrue((E < 1).all())
                    else:
                        self.assertTrue((E == 1).all() and (B == 1).all())

                    # Side "minus" keeps tau = 0 in period k; tau = 1 is an anniversary too.
                    t = k * b.contract.dt - tau
                    edge = torch.full_like(tau, wmax)
                    inside = b.eval_value_and_greeks(t, edge, a, *z, side="minus")
                    above = b.eval_value_and_greeks(t, edge + 1e-9, a, *z, side="minus")
                    torch.testing.assert_close(above["delta"], E, atol=1e-13, rtol=0)
                    self.assertTrue((inside["delta"] <= above["delta"] + 1e-13).all())
                    if case == "a0":
                        torch.testing.assert_close(inside["delta"], E, atol=1e-13, rtol=0)
                    for h in (1e-3, .5, 7.):
                        torch.testing.assert_close(
                            b.eval_value(t, edge + h, a, *z), inside["V"] + h * E, atol=1e-13, rtol=0)
                    # Secant slopes of the evaluator itself do not decrease across w_max.
                    v = torch.stack([b.eval_value(t, edge + h, a, *z) for h in (-.2, -.1, 0., .1, .2)])
                    self.assertTrue((v.diff(dim=0).diff(dim=0) >= -1e-13).all())

    def test_tail_other_dimensions_unchanged(self):
        for d in (2, 4):
            b = model(d)
            net = b.period_nets["1"]
            x = b._sample_states(16, 9)
            B = net.tail_slope(x[:, 0])
            self.assertTrue(torch.equal(net.equity_slope(x[:, 0], *x[:, 3:].unbind(1)), B))
            part = dict(zip(("tau", "w", "a", *b.factors), (*x[:, :1].unbind(1), x[:, 1] + 5,
                                                           *x[:, 2:].unbind(1))))
            slope, _ = b._tail(1, part)
            torch.testing.assert_close(slope, B, atol=1e-15, rtol=0)

    def test_5d_tail_greeks(self):
        b = model(5)
        perturb(b, .2)
        names = ("delta", "vega_v", "rho", "mort_sens")
        for k in (1, 2):
            with self.subTest(period=k):
                x = interior(b, 24, 17)
                x[:, 0] = torch.linspace(.1, .9, 24)
                coords = [b.bounds.w_max + .5 + 0 * x[:, 0], *x[:, 2:].unbind(1)]
                t = k - x[:, 0]
                got = b.eval_value_and_greeks(t, *coords)

                def central(q, j, h):
                    up, down = list(q), list(q)
                    up[j], down[j] = q[j] + h, q[j] - h
                    return (b.eval_value(t, *up) - b.eval_value(t, *down)) / (2 * h)

                for name, j, h in zip(names, (0, 2, 3, 4), (1e-3, 1e-6, 1e-5, 1e-6)):
                    torch.testing.assert_close(got[name], central(coords, j, h), atol=2e-7, rtol=0)
                self.assertTrue((got["gamma"] == 0).all())
                torch.testing.assert_close(got["V"], b.eval_value(t, *coords), atol=1e-14, rtol=0)

                # The difference to the edge Greeks is excess * dE/dz, by reverse mode, not zero.
                edge = b.eval_value_and_greeks(t, b.bounds.w_max + 0 * t, *coords[1:])
                tz = torch.cat((x[:, :1], x[:, 3:]), dim=1).requires_grad_(True)
                dE = torch.autograd.grad(b.period_nets[str(k)].equity_slope_from_tz(tz).sum(), tz)[0]
                for i, name in enumerate(names[1:], 1):
                    torch.testing.assert_close(got[name] - edge[name], .5 * dE[:, i], atol=1e-12, rtol=0)
                    self.assertGreater(float(dE[:, i].abs().min()), 1e-9)
                    self.assertGreater(float(dE[:, i].abs().max()), 1e-5)

                with torch.inference_mode():
                    again = b.eval_value_and_greeks(t, *coords)
                for name in ("V", "gamma", *names):
                    self.assertTrue(torch.equal(got[name], again[name]))

                # Strictly clamped factors: zero, like the projected value itself.
                for sign in (-1, 1):
                    out = coords[:2] + [c + sign for c in coords[2:]]
                    clamped = b.eval_value_and_greeks(t, *out)
                    for name, j in zip(names[1:], (2, 3, 4)):
                        self.assertTrue((clamped[name] == 0).all())
                        self.assertTrue((central(out, j, 1e-3) == 0).all())
                # Rows below w_max in the same batch are not affected.
                mixed = [torch.cat((c, c)) for c in coords]
                mixed[0][:24] = 1.
                both = b.eval_value_and_greeks(torch.cat((t, t)), *mixed)
                low = b.eval_value_and_greeks(t, *(c[:24] for c in mixed))
                for name in ("V", *names):
                    torch.testing.assert_close(both[name], torch.cat((low[name], got[name])),
                                               atol=1e-13, rtol=0)

    def test_2d_equation_4(self):
        b = model()
        perturb(b, .3)
        p, c = b.market_params, b.contract
        eps = 64 * torch.finfo(torch.float64).eps
        x = b._sample_states(1024, 345)
        x[:, 0].clamp_(min=.001)
        x[:, 1:3].clamp_(min=1e-3)  # the plain reference formula below needs w, a > 0
        t, w, a = (x[:, i:i + 1] for i in range(3))

        def put(K, B):
            vol = p.sigma * t.sqrt()
            bond = K * torch.exp(-p.r * t)
            d1 = torch.log(B * w / bond) / vol + vol / 2
            N = torch.special.ndtr
            return bond * N(vol - d1) - B * w * N(-d1)

        for huge in (False, True):
            net = b.period_nets["1"]
            m, g = net.n_strikes, net.n_a_gates
            if huge:  # cash slopes near 1e6 make a factor 1 - eps on C(a) visible
                with torch.no_grad():
                    net.net[-1].weight[m:m + g] = 1e6
            with torch.no_grad():
                raw = net.net[-1].weight[:, 0]
                slopes = torch.nn.functional.softplus(raw[m:]).view(m + 1, g)
                width = (a - net.knots[:-1]).clamp(min=0) - (a - net.knots[1:]).clamp(min=0)
                curves = width @ slopes.T
                B = net.tail_slope(t)
                cash = torch.exp(-p.r * t) * curves[:, :1]
                puts = (raw[:m].softmax(0) * put(curves[:, 1:], B)).sum(1, keepdim=True)
                want = cash + (1 - eps) * puts + eps * B * a * a / (2 * (1 + w + a))
                got = net.correction_from_x(x)
            if huge:
                big = a[:, 0] > .1
                error = ((got - want).abs() / cash)[big].max()
                self.assertLess(float(error), eps / 16)
            else:
                torch.testing.assert_close(got, want, atol=3e-15, rtol=0)
                for k in (1, 2):
                    err = b._pde_residual(k, b._pde_rows(k, x))
                    self.assertLess(float(err.detach().abs().max()), 1e-14)

        # Last period: one put with the contractual strike and the market volatility.
        net = b.period_nets["2"]
        self.assertNotEqual(float(net.net[-1].weight.detach()), 0.)
        B = net.tail_slope(t)
        strike = a - c.surrender_penalty * (a - c.g_step).clamp(min=0)
        e = eps * t / (c.dt + t)
        want = (1 - e) * put(strike, B) + e * B * a * a / (2 * (1 + w + a))
        value = net.correction_from_x(x)
        torch.testing.assert_close(value.detach(), want, atol=1e-15, rtol=0)
        grad, = torch.autograd.grad(value.sum(), net.net[-1].weight)
        self.assertTrue((grad == 0).all())
        x[:, 0] = 0
        payoff = torch.maximum(w, strike)
        torch.testing.assert_close(net(*x.unbind(1)).detach(), payoff, atol=1e-15, rtol=0)

        for k in (1, 2):
            q = b._sample_states(5, 111)
            q[:, 0] = torch.linspace(.15, .95, 5)
            fresh = model().period_nets[str(k)]
            jac = self.check_layerwise(fresh, q, b._pde_dims, *b._operator(k, q))
            self.assertEqual(bool((jac == 0).all()), k == 2)

    def test_2d_initial_strikes(self):
        for slope in (.8, 1., 0.):
            net = FLShapePeriodNet(2, slope, .015, (0, 0, 0), (1, 4, 1), bs_r=.03, bs_sigma=.2)
            m = net.n_strikes
            slopes = torch.nn.functional.softplus(net.net[-1].weight[m:, 0]).view(m + 1, -1)[1:]
            want = slope * torch.linspace(.7, 1.3, m, dtype=torch.float64)[:, None]
            torch.testing.assert_close(slopes.detach(), want.expand_as(slopes), atol=2e-8, rtol=0)
            q = torch.tensor([[.5, 1., .9]], dtype=torch.float64)
            out = fl.forward_operator(net.correction_from_x, q, A=q.new_ones(1, 1), dims=[1])
            self.assertTrue(all(torch.isfinite(y).all() for y in out))

    def test_2d_last_period_fit_with_mortality(self):
        # The frozen volatility leaves LM with a zero Jacobian where period M is not exact.
        b = model()
        b.market_params = replace(b.market_params, mortality_rate=.02)
        with redirect_stdout(io.StringIO()):
            hist = b.fit(first_period_steps=3, warm_period_steps=3, n_pde=64, n_term=96, n_bc=8,
                         n_gamma=11, use_rad=False)
        self.assertGreater(hist["periods"][2]["steps"], 0)
        self.assertTrue(np.isfinite(hist["max_pde_rmse"]))
        self.assertTrue(all(torch.isfinite(p).all() for p in b.period_nets.parameters()))

    def test_custom_basis_sizes(self):
        cases = {(4, 10): (3263, 1580), (8, 10): (4979, 1976), (12, 10): (6695, 2372),
                 (8, 6): (3791, 1976), (8, 14): (6167, 1976)}
        for (m, g), counts in cases.items():
            b = FLBackwardQVIPINN(
                4, contract=GMWBContract(maturity=2., n_periods=2), device="cpu", hidden_dim=32,
                num_layers=2, arch="shape_convex", net_kwargs={"n_strikes": m, "n_a_gates": g})
            perturb(b, .02)
            for k in (1, 2):
                with self.subTest(n_strikes=m, n_a_gates=g, period=k):
                    net = b.period_nets[str(k)]
                    self.assertEqual(sum(p.numel() for p in net.parameters()), counts[k - 1])
                    x = b._sample_states(4, 111)
                    x[:, 0] = torch.linspace(.15, .95, 4)
                    x[:, 2] = torch.linspace(.25, .85, 4)
                    x[:, 1] = x[:, 2] * .94
                    args = (net, x, b._pde_dims, *b._operator(k, x))
                    torch.testing.assert_close(jets(*args), independent(*args), atol=1e-12, rtol=0)
                    self.check_layerwise(*args)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "shape.pt"
                b.save(path)
                other = FLBackwardQVIPINN.load(path, device="cpu")
            self.assertEqual(other.net_kwargs, {"n_strikes": m, "n_a_gates": g})
            x = b._sample_states(64, 5)
            for t in (.3, 1.4):
                self.assertTrue(torch.equal(b.eval_value(t, *x[:, 1:].unbind(1)),
                                            other.eval_value(t, *x[:, 1:].unbind(1))))

    def test_operator_and_layerwise(self):
        for d in (2, 4, 5):
            b = model(d)
            for k in (1, 2):
                with self.subTest(dim=d, period=k):
                    net = b.period_nets[str(k)]
                    with torch.no_grad():
                        for p in net.parameters():
                            p.add_(torch.randn_like(p) * .04)
                    x = b._sample_states(5, 111)
                    x[:, 0] = torch.linspace(.15, .95, 5)
                    x[:, 2] = torch.linspace(.25, .85, 5)
                    x[:, 1] = x[:, 2] * .94
                    args = (net, x, b._pde_dims, *b._operator(k, x))
                    expected = independent(*args)
                    actual = jets(*args)
                    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
                    self.check_layerwise(*args)

    def test_shape(self):
        for d in (2, 4, 5):
            b = model(d)
            unit = torch.rand(12000, d + 1, dtype=torch.float64)
            net = b.period_nets["1"]
            x = net.x_low + unit * (net.x_high - net.x_low)
            x[:, 0].clamp_(min=.001)
            x[:6000, 1:3] = .001 + torch.rand_like(x[:6000, 1:3]) * x.new_tensor([.299, .249])
            x[3000:9000, 0] = .001 + .049 * torch.rand_like(x[3000:9000, 0])
            for trained in (False, True):
                if trained:
                    with redirect_stdout(io.StringIO()):
                        hist = b.fit(first_period_steps=3, n_pde=64, n_term=96, n_bc=8,
                                     n_gamma=11, use_rad=False)
                    self.assertGreater(hist["periods"][1]["steps"], 0)
                for k, net in b.period_nets.items():
                    with self.subTest(dim=d, trained=trained, period=k):
                        if not trained:
                            with torch.no_grad():
                                for p in net.parameters():
                                    p.add_(.35 * torch.randn_like(p))
                        for chunk in x.split(1500):
                            q = chunk.detach().requires_grad_(True)
                            y = net(*q.unbind(1))
                            g = torch.autograd.grad(y.sum(), q, create_graph=True)[0]
                            delta, va = g[:, 1], g[:, 2]
                            gamma = torch.autograd.grad(delta.sum(), q)[0][:, 1]
                            ok = (delta >= 0) & (delta <= 1) & (gamma >= 0) & (va >= 0)
                            self.assertTrue(ok.all(), (int((~ok).sum()), delta.min(),
                                                        gamma.min(), va.min()))
                            with torch.no_grad():
                                jet = b._w_operator(int(k), chunk, 2., grad=True)
                                djet = net.tail_slope(chunk[:, 0]) + jet.grad[:, 0, 1]
                                self.assertTrue(((djet >= 0) & (djet <= 1)
                                                 & (jet.grad[:, 0, 2] >= 0)
                                                 & (jet.lap[:, 0] >= 0)).all())

    def test_expiry_axes_and_checkpoint(self):
        for d in (2, 4, 5):
            b = model(d)
            for k, net in b.period_nets.items():
                buf = io.BytesIO()
                torch.save((net.config(), net.state_dict()), buf)
                buf.seek(0)
                cfg, state = torch.load(buf, weights_only=True)
                clone = FLShapePeriodNet(**cfg)
                clone.load_state_dict(state)
                x = b._sample_states(128, 112)
                torch.testing.assert_close(net(*x.unbind(1)), clone(*x.unbind(1)))
                x[:, 2] = 0
                if d == 5:
                    correction = net.correction_from_x(x)[:, 0]
                    jet = b._w_operator(int(k), x, 2., grad=True)
                    self.assertTrue((correction > 0).any())
                    torch.testing.assert_close(correction, x[:, 1] * jet.grad[:, 0, 1])
                    self.assertTrue((jet.lap == 0).all())
                else:
                    self.assertTrue((net.correction_from_x(x) == 0).all())
                if k == "2":
                    x[:, 0] = 0
                    x[:, 2] = torch.linspace(0, 1, len(x), dtype=x.dtype)
                    w, a = x[:, 1], x[:, 2]
                    target = torch.maximum(w, a - .1 * (a - .1).relu())
                    torch.testing.assert_close(net(*x.unbind(1))[:, 0], target, atol=1e-15, rtol=0)



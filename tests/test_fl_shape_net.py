"""CPU checks. Run benchmark() explicitly for the longer FD comparison."""
import io
import time
import unittest
from contextlib import redirect_stdout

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
                slope = net.tail_slope(x[:, 0])
                tail = b.eval_value_and_greeks(*args)
                torch.testing.assert_close(b.eval_value(*args), edge + .5 * slope)
                torch.testing.assert_close(tail["V"], b.eval_value(*args))
                torch.testing.assert_close(tail["delta"], slope)
                self.assertTrue((tail["gamma"] == 0).all())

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
                    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
                    # Include a PDE block and price rows. Differentiate the independent
                    # reverse-mode reference once per row, including all Hessian terms.
                    def residual(y):
                        return (y[:, 1] - y[:, -1], y[:, 0])

                    r, jac = opt.linearize(lambda: residual(jets(*args)))
                    ref = torch.cat(residual(expected)) / (len(x) ** .5)
                    rows = []
                    for scalar in ref:
                        grads = torch.autograd.grad(scalar, tuple(net.parameters()), retain_graph=True)
                        rows.append(torch.cat([g.flatten() for g in grads]))
                    self.assertEqual(opt.jacobian, "layerwise")
                    torch.testing.assert_close(r, ref, atol=1e-12, rtol=0)
                    torch.testing.assert_close(jac, torch.stack(rows), atol=1e-12, rtol=0)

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



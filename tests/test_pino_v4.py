"""Small CPU parity and regression tests for the parametric fltorch solver."""
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import fltorch as fl
import numpy as np
import torch

from pinnsurance.models.pde_ops import heston_hw_4d_pde_residual
from pinnsurance.models.pino_v4 import FLParametricPINO, _impulse
from pinnsurance.specs import GMWBContract, HestonHWParams, gompertz_mortality, terminal_payoff


def model(arch="modified_mlp", width=6, **kwargs):
    torch.manual_seed(314)
    return FLParametricPINO(GMWBContract(maturity=2., n_periods=2),
                            HestonHWParams(rho_vr=.13, mortality_age_x0=64.),
                            hidden_dim=width, num_layers=2, arch=arch, device="cpu", **kwargs)


class TestOperator(unittest.TestCase):
    def test_pde_and_greeks(self):
        for mode in ("linear", "hw_gompertz"):
            with self.subTest(mode=mode):
                self._check_pde_and_greeks(model(baseline_mode=mode))

    def _check_pde_and_greeks(self, m):
        x = m._sample(37, 67)
        x[0, 1] = 0
        t, w, a, v, r = x[:, :5].unbind(1)
        psi = x[:, 5:]
        for k in (1, 2):
            net = m.period_nets[str(k)]
            ref, value, derivatives = heston_hw_4d_pde_residual(
                lambda *z: net(*z, psi), t, w, a, v, r, psi[:, 0], m.hhw_params,
                rho_sv_override=psi[:, 4], lam_override=gompertz_mortality(k-t, psi[:, 3]),
                create_graph=False)
            res = m._pde_residual(k, m._pde_rows(k, x))
            error = (ref.flatten() - res).abs().max().item()
            print("PDE", k, error)
            self.assertLess(error, 1e-12)
            result = m.eval_value_and_greeks(k-t, w, a, v, r, psi, chunk_size=11)
            for name, expected in zip(("V", "delta", "gamma", "vega_v", "rho"),
                                      (value, *(derivatives[key] for key in ("V_w", "V_ww", "V_v", "V_r")))):
                torch.testing.assert_close(result[name], expected.flatten(), atol=1e-12, rtol=0)

    def test_layerwise(self):
        for arch in ("modified_mlp", "mlp", "rwf_mlp"):
            m = model(arch, 4)
            for k in (1, 2):
                net = m.period_nets[str(k)]
                pool = m._make_pool(k, 7, 5, 3, 7, 91)

                def residuals():
                    return m._errors(k, pool)

                opt = m._optimizer(net)
                self.assertEqual(opt.jacobian, "layerwise")
                r, J = opt.linearize(residuals)
                slow = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(residuals)
                torch.testing.assert_close(r, slow[0], atol=1e-14, rtol=0)
                error = (J - slow[1]).abs().max().item()
                print(arch, k, error)
                self.assertEqual(opt.jacobian, "layerwise")
                self.assertLess(error, 1e-12)

    def test_maturity_tail_and_exhaustion(self):
        for mode in ("linear", "hw_gompertz"):
            with self.subTest(mode=mode):
                self._check_maturity_tail_and_exhaustion(model(baseline_mode=mode))

    def _check_maturity_tail_and_exhaustion(self, m):
        x = m._sample(64, 15)
        x[:, 0] = 0.
        p = x[:, 5:]
        expected = terminal_payoff(x[:, 1], x[:, 2], p[:, 1], p[:, 2])
        value = m.period_nets["2"](*x[:, :5].unbind(1), p)[:, 0]
        torch.testing.assert_close(value, expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(m.eval_value(2., *x[:, 1:5].unbind(1), p), expected)
        self.assertEqual(m.eval_value(0., 0., 0., None, None, p[0]).item(), 0.)
        w = np.array([[4.], [5.], [6.]])
        z = m.eval_value_and_greeks(.3, w, 1., None, None, p[:2].numpy())
        np.testing.assert_allclose(np.diff(z["V"], axis=0), z["delta"][1:])
        np.testing.assert_equal(z["gamma"][1:], 0.)

    def test_fit(self):
        m = model(width=12)
        h = m.fit(10, 5, n_pde=128, n_term=96, n_bc=24, n_gamma=9, log_every=2)
        for k, rec in h["periods"].items():
            print("loss", k, rec["val_loss_initial"], rec["val_loss_final"])
            self.assertEqual(rec["jacobian"], "layerwise")
            self.assertLess(rec["val_loss_final"], .2 * rec["val_loss_initial"])

    def test_cg_warm_start_and_checkpoint(self):
        m = FLParametricPINO(GMWBContract(maturity=3., n_periods=3), hidden_dim=5,
                             num_layers=2, arch="mlp", device="cpu")
        history = m.fit(2, 1, n_pde=24, n_term=16, n_bc=6, n_gamma=7, solver="cg")
        self.assertEqual(history["periods"][1]["steps"], 1)
        for rec in history["periods"].values():
            self.assertEqual(rec["jacobian"], "layerwise")
            self.assertLessEqual(rec["val_loss_final"], rec["val_loss_initial"])
        buf = io.BytesIO()
        m.save(buf)
        buf.seek(0)
        restored = m.load(buf, device="cpu")
        self.assertEqual(restored.history, history)
        self.assertEqual(restored.price_at_inception(), m.price_at_inception())

    def test_portfolio(self):
        for mode in ("linear", "hw_gompertz"):
            with self.subTest(mode=mode):
                self._check_portfolio(model(baseline_mode=mode))

    def _check_portfolio(self, m):
        p = m._sample(3, 36)[:, 5:].numpy()
        w, a = np.array([.8, 1., 1.5]), np.array([.7, .9, 1.])
        s, v, r = np.array([.7, 3.]), np.array([.04, .05]), np.array([.03, .04])
        policies, scenarios = dict(w0=w, a0=a, psi=p), dict(s_mult=s, v=v, r=r)
        for k in (1, 2):
            ref = m.eval_value_and_greeks(k-1, s[:, None]*w, a, v[:, None], r[:, None], p)
            for amp, fast in ((False, False), (False, True), (True, False)):
                for greeks in (False, True):
                    out = m.price_portfolio_scenarios(policies, scenarios, 2, greeks, amp, k, fast)
                    self.assertEqual(out["prices"].dtype, np.float32 if amp or fast else np.float64)
                    for key, z in out.items():
                        np.testing.assert_allclose(z, ref["V" if key == "prices" else key],
                                                   atol=1e-5 if fast or amp else 1e-13, rtol=0)
        self.assertTrue(all(z.dtype == torch.float64 for z in m.period_nets.parameters()))

    def test_policy_fee_save(self):
        m = model()
        p = np.array([.015, .10, .1, 64., -.7])
        self.assertAlmostEqual(m.price_at_inception(), m.price_at_inception(p))
        buf = io.BytesIO()
        m.save(buf)
        buf.seek(0)
        restored = m.load(buf, device="cpu")
        self.assertEqual(restored.price_at_inception(), m.price_at_inception())
        w = np.array([.5, 1., 2.])
        gamma, surr = restored.policy_fn(1, w, 1., None, None, p)
        self.assertTrue(((gamma >= 0) & (gamma <= 1)).all())
        self.assertEqual(surr.dtype, np.bool_)
        np.testing.assert_equal(gamma, m.policy_fn_for_params(p)(1, w, 1.)[0])
        self.assertEqual(m.policy_fn_for_params(p)(2, 1., 1.), (0., False))
        with torch.no_grad():
            for z in m.period_nets.parameters():
                z.zero_()
        target = m.price_at_inception(p)
        root = m.solve_fair_fee(1., 1., .04, .03, *p[1:], target_price=target)
        self.assertAlmostEqual(root, p[0], places=8)


    def test_dominance_layerwise(self):
        m = model(width=4, activation="silu")
        for k in (1, 2):
            net = m.period_nets[str(k)]
            pool = m._make_pool(k, 9, 6, 3, 7, 91, no_arb=True)
            weights = dict.fromkeys(m._errors(k, pool, True), 1.)
            def residuals():
                return m._weighted(k, pool, weights)

            opt = m._optimizer(net)
            _, jac = opt.linearize(residuals)
            self.assertEqual(opt.jacobian, "layerwise")
            _, ref = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(residuals)
            error = (jac - ref).abs().max().item()
            print("dominance Jacobian", k, error)
            self.assertLess(error, 1e-13)

            x = pool.interior.x.clone().requires_grad_()
            value = net(*x[:, :5].unbind(1), x[:, 5:])
            g = torch.autograd.grad(value.sum(), x, create_graph=True)[0]
            gamma = torch.autograd.grad(g[:, 1].sum(), x)[0][:, 1]
            slopes = torch.stack((g[:, 1], gamma, g[:, 2], -g[:, 5], g[:, 6], -g[:, 7]), 1)
            neg = torch.nn.functional.softplus(-slopes, beta=1000.)
            expected = (neg.square().sum(1) + 1e-24).sqrt()
            torch.testing.assert_close(residuals()["no_arb"], expected, atol=1e-13, rtol=0)

    def test_external_baseline(self):
        original = model()

        class Provider:
            def baseline(self, k, x):
                base = original.period_nets[str(k)].baseline(*x[:, :5].unbind(1), x[:, 5:])
                return base[:, 0] + x[:, 0] * x[:, 6] * x[:, 2]

            def base_greeks(self, k, x, slope):
                _, *greeks = original.period_nets[str(k)].base_greeks(x, slope)
                return self.baseline(k, x), *greeks

        provider = Provider()
        m = model(baseline_fn=provider)
        self.assertEqual(m.period_nets.state_dict().keys(), original.period_nets.state_dict().keys())
        # Match corrections before isolating the external baseline's price contribution.
        head = m.period_nets["1"].net.out.weight
        torch.testing.assert_close(head, .5 * original.period_nets["1"].net.out.weight)
        self.assertGreater(head.norm().item(), 0.)
        m.period_nets.load_state_dict(original.period_nets.state_dict())
        self.assertAlmostEqual(m.price_at_inception() - original.price_at_inception(), .1)
        pool = m._make_pool(1, 8, 6, 3, 5, 13, no_arb=True)
        x = pool.interior.x
        torch.testing.assert_close(pool.arb_base[:, 4], x[:, 0] * x[:, 2])
        buf = io.BytesIO()
        m.save(buf)
        buf.seek(0)
        restored = m.load(buf, device="cpu", baseline_fn=provider)
        self.assertEqual(restored.price_at_inception(), m.price_at_inception())

    def test_hw_fit_and_checkpoint(self):
        m = model(width=8, activation="silu", baseline_mode="hw_gompertz")
        self.assertEqual(m.baseline_kwargs, dict(smooth_beta=40., c_rem=.35, terminal_v4=False))
        with patch.object(m, "_residual", side_effect=AssertionError("duplicated PDE construction")):
            h = m.fit(5, 2, 48, 32, 8, n_gamma=9, w_no_arb=1., n_no_arb=16,
                      refine_steps=4, use_rad=True, log_every=1)
        for rec in h["periods"].values():
            self.assertEqual(rec["jacobian"], "layerwise")
            self.assertLess(rec["val_loss_final"], rec["val_loss_initial"])
        buf = io.BytesIO()
        m.save(buf)
        buf.seek(0)
        self.assertFalse(torch.load(buf, weights_only=True)["config"]["external_baseline"])
        buf.seek(0)
        restored = FLParametricPINO.load(buf, device="cpu")
        self.assertEqual(restored.baseline_mode, m.baseline_mode)
        self.assertEqual(restored.baseline_kwargs, m.baseline_kwargs)
        self.assertEqual(restored.price_at_inception(), m.price_at_inception())
        x = m._sample(10, 8)
        for k in (1, 2):
            args = (k-x[:, 0], *x[:, 1:5].unbind(1), x[:, 5:])
            torch.testing.assert_close(restored.eval_value_and_greeks(*args),
                                       m.eval_value_and_greeks(*args), atol=0, rtol=0)

    def test_hw_subset_jacobian(self):
        m = model(width=4, baseline_mode="hw_gompertz")
        for k in (1, 2):
            net = m.period_nets[str(k)]
            pool = m._make_pool(k, 9, 6, 3, 7, 91, no_arb=True, n_no_arb=4)
            weights = dict.fromkeys(m._errors(k, pool, True), 1.)
            def closure():
                return m._weighted(k, pool, weights)
            self.assertEqual(closure()["no_arb"].shape, (4,))
            _, actual = m._optimizer(net).linearize(closure)
            _, expected = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(closure)
            self.assertLess((actual - expected).abs().max().item(), 1e-11)

    def test_rad_sampling_and_validation(self):
        m = model(width=4)
        net = m.period_nets["1"]
        x = m._sample(2048, 23)
        self.assertTrue(((x >= net.low) & (x <= net.high)).all())
        self.assertGreater((x[:, 0] < .1).sum().item(), 300)
        self.assertGreater((x[:, 2] > .95).sum().item(), 200)
        self.assertGreater((x[:, 2] <= 2*x[:, 6]).sum().item(), 300)
        self.assertGreaterEqual(x[:, 0].min().item(), .003)
        args = (1, 50, 30, 6, 7, 22)
        pool = m._make_pool(*args, rad=True)
        torch.rand(100)
        again = m._make_pool(*args, rad=True)
        torch.testing.assert_close(pool, again, atol=0, rtol=0)
        for rows in (pool.interior.x[-5:], pool.term[-3:]):
            center = rows.new_tensor([1., 1., .04, .03])
            self.assertTrue(((rows[:, 1:5]-center).abs() <= rows.new_tensor([.1,.1,.01,.01])+1e-14).all())
        plain = m.fit(0, 0, 12, 8, 3)
        with patch.object(fl, "balance_blocks", return_value={"interior": 1e6, "zero": 1e-8}):
            balanced = m.fit(0, 0, 12, 8, 3, use_ntk_balance=True)
        for k in (1, 2):
            self.assertEqual(plain["periods"][k]["val_loss_initial"],
                             balanced["periods"][k]["val_loss_initial"])

    def test_unlogged_best_and_optimizer_restored(self):
        m = model(width=4)
        markers = []
        dampings = iter([7., 11., 13., 9., 17., 19.])
        original = fl.LevenbergMarquardt.load_state_dict

        def restore(opt, state):
            markers.append(state["damping"])
            return original(opt, state)

        def step(opt, closure):
            opt.damping = next(dampings)
            return SimpleNamespace(accepted=True, damping=1., loss=1.)

        # Force the minimum at the unlogged first step of each first pass.
        losses = iter([4., 1., 2., 3.] * 2)
        def score(*args):
            return {"interior": torch.tensor([next(losses)])}

        with (patch.object(m, "_weighted", side_effect=score),
              patch.object(fl.LevenbergMarquardt, "step", step),
              patch.object(fl.LevenbergMarquardt, "load_state_dict", restore)):
            h = m.fit(3, 3, 12, 8, 3, log_every=0)
        for row in h["periods"].values():
            self.assertEqual(row["best_step"], 1)
            self.assertEqual(row["val_loss_final"], 1.)
        self.assertEqual(markers, [7., 7., 9., 9.])

    def test_stall_guard_and_ntk_weights(self):
        m = model(width=4)
        info = SimpleNamespace(accepted=False, damping=1., loss=1.)
        factors = {"interior": 100., "zero": .001}
        with (patch.object(fl, "balance_blocks", return_value=factors),
              patch.object(fl.LevenbergMarquardt, "step", return_value=info),
              patch.object(m, "_weighted", wraps=m._weighted) as weighted):
            h = m.fit(12, 12, 12, 8, 3, use_ntk_balance=True, log_every=0)
        self.assertTrue(all(rec["steps"] == 8 for rec in h["periods"].values()))
        for call in weighted.call_args_list:
            self.assertEqual(call.args[-1]["interior"], 1.)
            self.assertEqual(call.args[-1]["zero"], 20.)

        def step(closure):
            closure()
            return SimpleNamespace(accepted=True, damping=1e12, loss=1.)
        with (patch.object(fl, "balance_blocks", return_value=factors),
              patch.object(fl.LevenbergMarquardt, "step", side_effect=step),
              patch.object(m, "_weighted", wraps=m._weighted) as weighted):
            h = m.fit(12, 12, 12, 8, 3, use_ntk_balance=True, log_every=0)
        self.assertTrue(all(rec["steps"] == 2 for rec in h["periods"].values()))
        self.assertEqual(weighted.call_args_list[1].args[-1]["interior"], 10.)
        self.assertEqual(weighted.call_args_list[1].args[-1]["zero"], 2.)

    def test_baseline_options_and_legacy_provider(self):
        with self.assertRaises(ValueError):
            model(baseline_mode="bad")
        with self.assertRaises(ValueError):
            model(baseline_mode="hw_gompertz", baseline_fn=object())
        with self.assertRaises(ValueError):
            model().fit(n_no_arb=0)
        m = model(baseline_mode="hw_gompertz", baseline_kwargs={"smooth_beta": None, "terminal_v4": True})
        self.assertTrue(m.baseline_fn.terminal_v4)
        self.assertIsNone(m.baseline_fn.smooth_beta)
        class Legacy:
            baseline_value = m.baseline_fn.baseline_value
            baseline_value_and_greeks = m.baseline_fn.baseline_value_and_greeks
        legacy = model(baseline_fn=Legacy())
        x = m._sample(6, 8)
        args = (1-x[:, 0], *x[:, 1:5].unbind(1), x[:, 5:])
        torch.testing.assert_close(legacy.eval_value_and_greeks(*args), m.eval_value_and_greeks(*args))
        linear = model()
        buf = io.BytesIO()
        linear.save(buf)
        buf.seek(0)
        data = torch.load(buf, weights_only=True)
        for key in ("baseline_mode", "baseline_kwargs"):
            del data["config"][key]
        buf = io.BytesIO()
        torch.save(data, buf)
        buf.seek(0)
        self.assertEqual(FLParametricPINO.load(buf, device="cpu").baseline_mode, "linear")

    def test_refinement(self):
        m = model()
        # A known off-grid optimum at gamma=.37 tests strict improvement.
        def continuation(w, a, v, r, psi):
            return 2. + a - (a - .63).square()

        one = torch.ones(3, dtype=torch.float64)
        psi = m._sample(3, 12)[:, 5:]
        psi[:, 2] = 0.
        args = (continuation, one, one, one, one, psi, 1., 5)
        coarse = _impulse(*args, 0)[0]
        refined = _impulse(*args, 6)[0]
        self.assertTrue(torch.all(refined > coarse))
        print("minimum impulse improvement", (refined - coarse).min().item())
        grid = m._make_pool(1, 8, 64, 3, 5, 32)
        fine = m._make_pool(1, 8, 64, 3, 5, 32, refine_steps=6)
        self.assertTrue(torch.all(fine.target >= grid.target - 1e-14))
        x = grid.term
        p = x[0, 5:]
        args = (1, *x[:, 1:5].unbind(1))
        direct = m.policy_fn(*args, p, n_gamma=5, refine_steps=6)
        fixed = m.policy_fn_for_params(p, refine_steps=6)(*args, n_gamma=5)
        for a, b in zip(direct, fixed):
            torch.testing.assert_close(a, b)

    def test_three_pass_geodesic(self):
        m = model(width=4, activation="silu")
        history = m.fit(3, 1, 16, 12, 3, n_gamma=5, n_rad_passes=3, geodesic=True,
                        w_no_arb=1., refine_steps=6, use_ntk_balance=True)
        for record in history["periods"].values():
            self.assertEqual(record["steps"], 3)
            self.assertEqual(record["jacobian"], "layerwise")
            self.assertTrue(np.isfinite(record["val_loss_final"]))
        buf = io.BytesIO()
        m.save(buf)
        buf.seek(0)
        restored = m.load(buf, device="cpu")
        self.assertEqual(restored.activation, "silu")
        self.assertEqual(restored.price_at_inception(), m.price_at_inception())

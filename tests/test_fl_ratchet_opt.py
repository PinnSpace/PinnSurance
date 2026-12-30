"""Small deterministic CPU checks for ratchet LM and impulse refinement."""

import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import fltorch as fl
import torch

from pinnsurance.models.fl_ratchet_pinn import (
    FLRatchetQVIPINN,
    apply_ratchet_impulse_operator,
)
from pinnsurance.specs import GMWBContract


ARCHS = ("modified_mlp", "mlp", "rwf_mlp")
CONTRACT = GMWBContract(maturity=2.0, n_periods=2)
WEIGHTS = dict(w_term=7.25, w_w0=0.5, w_wmax=1.3, w_zero=2.25, w_a0=0.75)


def model_for(arch, dim=4, **kwargs):
    torch.manual_seed(31)
    return FLRatchetQVIPINN(
        dim=dim, contract=CONTRACT, arch=arch, hidden_dim=8, num_layers=2,
        device="cpu", dtype=torch.float64, **kwargs,
    )


class TestRatchetOptions(unittest.TestCase):
    def test_premium_layerwise_and_reference_validation(self):
        for dim in (2, 4):
            plain = model_for("mlp", dim, enable_ratchet=False)
            model = model_for("modified_mlp", dim, plain_reference_model=plain)
            gen = torch.Generator().manual_seed(23)
            batch = model._build_collocation_batch(
                1, model._sample_sobol_states(23, 1, gen),
                model._sample_sobol_states(13, 2, gen), 16, 7, 3, gen)
            net = model.period_nets["1"]
            closure = lambda: model._residual_blocks(1, batch, w_no_arb=.3)
            opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
            frozen = model.plain_reference_model.period_nets["1"]
            with mock.patch.object(frozen, "correction_from_x", side_effect=AssertionError):
                _, jac = opt.linearize(closure)
                _, expected = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(closure)
            self.assertEqual(opt.jacobian, "layerwise")
            self.assertLess((jac - expected).abs().max().item(), 1e-12)
            self.assertGreater(jac.abs().max().item(), 1e-5)
            self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
            for kwargs in (dict(enable_ratchet=False), dict(glwb_mode=True),
                           dict(ratchet_cap=3.), dict(mortality_age_x0=70.)):
                with self.assertRaises(ValueError):
                    model_for("mlp", dim, plain_reference_model=plain, **kwargs)

    def test_layerwise_and_custom_objective(self):
        for arch in ARCHS:
            with self.subTest(arch=arch):
                model = model_for(arch, enable_ratchet=False)
                gen = torch.Generator().manual_seed(23)
                batch = model._build_collocation_batch(
                    1, model._sample_sobol_states(23, 1, gen),
                    model._sample_sobol_states(13, 2, gen), 16, 7, 3, gen,
                )
                net = model.period_nets["1"]

                def closure():
                    return model._residual_blocks(1, batch, **WEIGHTS)

                blocks = closure()
                self.assertEqual(set(blocks), {"pde", "term", "zero", "w0", "wmax", "a0"})
                loss = model._eval_metrics(1, batch, **WEIGHTS)["loss"]
                self.assertAlmostEqual(loss, sum(b.detach().square().mean().item() for b in blocks.values()), 14)
                opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
                res, jac = opt.linearize(closure)
                self.assertEqual(opt.jacobian, "layerwise")
                self.assertAlmostEqual(loss, res.square().sum().item(), 14)
                _, ref = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(closure)
                err = (jac - ref).abs().max().item()
                print(f"{arch} maximum Jacobian error {err:.3e}")
                self.assertLess(err, 1e-11)

    def test_shape_constraint_and_jacobian(self):
        for ratchet in (True, False):
            for glwb in (False, True):
                model = model_for("modified_mlp", enable_ratchet=ratchet, glwb_mode=glwb)
                gen = torch.Generator().manual_seed(5)
                batch = model._rad_refresh_batch(1, 24, 12, 16, 7, 19, gen, refine_steps=4)
                net = model.period_nets["1"]
                # Force negative wealth curvature to exercise the ratchet exception.
                with torch.no_grad():
                    net.mlp.out.weight.neg_()
                x = batch.x_pde.clone().requires_grad_()
                value = net.baseline_from_x(x) + net.correction_from_x(x)
                grad = torch.autograd.grad(value.sum(), x, create_graph=True)[0]
                gamma = torch.autograd.grad(grad[:, 1].sum(), x)[0][:, 1]
                self.assertLess(gamma.min().item(), -1e-5)
                slopes = [grad[:, 1], grad[:, 2]]
                if not ratchet:
                    slopes.append(gamma)
                neg = torch.nn.functional.softplus(-torch.stack(slopes, 1), beta=1000.)
                expected = (neg.square().sum(1) + 1e-24).sqrt()

                def closure():
                    return model._residual_blocks(1, batch, w_no_arb=1.)

                torch.testing.assert_close(closure()["no_arb"], expected, atol=1e-13, rtol=0)
                opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
                _, jac = opt.linearize(closure)
                _, ref = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(closure)
                self.assertEqual(opt.jacobian, "layerwise")
                self.assertLess((jac - ref).abs().max().item(), 1e-11)
                rmse = model._eval_metrics(1, batch, w_term=0.)["term_rmse"]
                self.assertAlmostEqual(rmse, model._eval_metrics(1, batch)["term_rmse"], 14)

    def test_glwb_refined_fit_and_exhaustion(self):
        model = model_for("modified_mlp", glwb_mode=True, enable_ratchet=True)
        for bad in (dict(solver="bad"), dict(refine_steps=-1), dict(w_no_arb=-1.)):
            with self.assertRaises(ValueError):
                model.fit(**bad)
        h = model.fit(2, 1, 24, 16, 16, n_gamma=7, log_every=0, refine_steps=4,
                      w_no_arb=1., solver="auto", geodesic=True, scaling="identity")
        for row in h["periods"].values():
            self.assertEqual(row["jacobian"], "layerwise")
            self.assertEqual(row["solver"], "woodbury")
            self.assertLessEqual(row["val_loss_final"], row["val_loss_initial"])
        for t in (0., 1.5, 2.):
            for w, a in ((0., 0.), (1e-8, 1e-7)):
                self.assertEqual(model.eval_value(t, w, a), 0.)
                self.assertEqual(model.eval_value_and_greeks(t, w, a)["V"], 0.)

    def test_interior_refinement(self):
        w = torch.ones(2, dtype=torch.float64)
        target = torch.tensor([0.03713, 0.36471], dtype=w.dtype)
        for glwb in (False, True):
            # Cancel cash flow so the Bellman value is 2 - (gamma - target)^2.
            def continuation(wp, ap, optimum):
                action = 1 - wp
                cash = action - 0.1 * (action - 0.1).relu()
                return 2 - cash - (action - optimum).square()

            def solve(steps):
                return apply_ratchet_impulse_operator(
                    continuation, w, w, CONTRACT, v=target, glwb_mode=glwb,
                    n_gamma=9, chunk_size=3, refine_steps=steps,
                )

            coarse, _, _ = solve(0)
            fine, action, regime = solve(8)
            self.assertTrue((fine > coarse).all())
            self.assertLess((action - target).abs().max().item(), 1e-4)
            self.assertEqual(regime.tolist(), [1, 2])
            print(f"GLWB={glwb} gains {(fine - coarse).tolist()}, actions {action.tolist()}")

    def test_kinks_and_limits(self):
        w = torch.tensor([0., 0.04, 1., 3.], dtype=torch.float64)
        a = torch.ones_like(w)
        for glwb in (False, True):
            _, action, _ = apply_ratchet_impulse_operator(
                # Marginal continuation cost lies between the two cash slopes.
                lambda wp, ap: 1. + 0.95 * (wp if glwb else ap), w, a, CONTRACT,
                glwb_mode=glwb, n_gamma=4, refine_steps=8,
            )
            self.assertEqual(action.tolist(), [0.1, 0.1, 0.1, 0.2 if glwb else 0.1])
            _, action, _ = apply_ratchet_impulse_operator(
                lambda wp, ap: torch.zeros_like(wp), w, a, CONTRACT,
                glwb_mode=glwb, n_gamma=4, refine_steps=8,
            )
            self.assertEqual(action[-1].item(), 3.0 if glwb else 0.0)  # GMWB surrenders

    def test_breakpoint_candidates(self):
        """After depletion the optimum sits at g = a_eff - j * G, between the uniform nodes."""
        w = torch.tensor([0., 0.03, 0.03, 0.2], dtype=torch.float64)
        a = torch.tensor([0.73, 0.73, 1.95, 0.57], dtype=torch.float64)
        seen = []

        def continuation(wp, ap):
            seen.append((wp, ap))
            # Kink at a = 0.4: the slope drops from 0.95 to 0.5, below the net cash 0.9.
            return 0.95 * ap.clamp(max=0.4) + 0.5 * (ap - 0.4).clamp(min=0) + 0.2 * wp

        value, gamma, regime = apply_ratchet_impulse_operator(continuation, w, a, CONTRACT, n_gamma=9)
        self.assertEqual(len(value), 4)
        self.assertEqual(regime.dtype, torch.int64)
        torch.testing.assert_close(gamma, a - 0.4, atol=1e-12, rtol=0)
        cash = gamma - 0.1 * (gamma - 0.1)
        torch.testing.assert_close(value, cash + 0.38 + 0.2 * (w - gamma).clamp(min=0), atol=1e-12, rtol=0)

        wp, ap = (torch.cat(x).view(4, -1) for x in zip(*seen))
        for i in range(4):
            for target in torch.arange(0, a[i], 0.1, dtype=torch.float64):
                self.assertLess((ap[i] - target).abs().min().item(), 1e-12)
            self.assertLess((ap[i] - (a[i] - w[i])).abs().min().item(), 1e-12)  # g = w
        # A coarse grid without the breakpoints loses value.
        g = torch.linspace(0, 1, 9, dtype=torch.float64) * a[:, None]
        coarse = (g - 0.1 * (g - 0.1).clamp(min=0)
                  + continuation((w[:, None] - g).clamp(min=0), a[:, None] - g)).amax(1)
        self.assertTrue((value > coarse + 1e-4).all())
        zero = torch.zeros(1, dtype=torch.float64)
        out = apply_ratchet_impulse_operator(lambda wp, ap: 1 + wp, zero, zero, CONTRACT)
        self.assertEqual([float(x) for x in out], [0., 0., 0.])

    def test_fit_passes_and_inception_rows(self):
        for bad in (dict(inception_fraction=-.1), dict(inception_fraction=1.1), dict(n_rad_passes=4)):
            with self.assertRaises(ValueError):
                model_for("mlp").fit(**bad)
        for passes, pools in ((1, 0), (2, 1), (3, 2)):
            model = model_for("mlp")
            batches, build = [], model._rad_refresh_batch

            def refresh(**kwargs):
                batches.append((kwargs, build(**kwargs)))
                return batches[-1][1]

            with mock.patch.object(model, "_rad_refresh_batch", refresh):
                h = model.fit(8, 8, 60, 40, 16, n_gamma=7, log_every=0,
                              inception_fraction=.2, n_rad_passes=passes)
            self.assertEqual(len(batches), 2 * pools)
            for kwargs, batch in batches:
                self.assertEqual(len(batch.x_pde), 60)
                keep = kwargs["keep_pde"]
                self.assertEqual(len(keep), 12)
                self.assertTrue(torch.equal(batch.x_pde[:len(keep)], keep))
                center = keep.new_tensor([1., 1., .04, .03])
                radius = keep.new_tensor([.15, .15, .015, .015]) + 1e-12
                self.assertTrue(((keep[:, 1:] - center).abs() <= radius).all())
                # The depleted strata return in every pool.
                self.assertEqual(batch.x_w0[:, 1].abs().max().item(), 0.)
                if batch.x_term is not None:
                    self.assertEqual(len(batch.x_term), 40 + 5)
                    self.assertLessEqual(batch.x_term[40:42, 1].max().item(), .05)
                    self.assertTrue(torch.equal(batch.x_term[:len(kwargs["keep_term"]), 1:], kwargs["keep_term"][:, 1:]))
            for row in h["periods"].values():
                self.assertEqual(row["steps"], 8)
                losses = [row["val_loss_initial"], *(x["loss"] for x in row["log"])]
                self.assertEqual(row["val_loss_final"], min(losses))
                steps = [0, *(int(x["step"]) for x in row["log"])]
                self.assertIn(5, steps)
                self.assertEqual(row["best_step"], steps[losses.index(min(losses))])
                self.assertAlmostEqual(sum(row["val_block_losses"].values()), row["val_loss_final"], 13)

    def test_best_network_and_damping_are_restored_before_refresh(self):
        model = model_for("mlp", dim=2)
        seen, best, evaluate, refresh = [], {}, model._eval_metrics, model._rad_refresh_batch
        fake = iter([9., 5., 8., 8., 8., 8., 8.])  # step 1 validates best, all later steps are worse

        def metrics(k, batch, **weights):
            out = evaluate(k, batch, **weights)
            if k == 2 and (loss := next(fake, None)) is not None:
                out["loss"] = loss
                if loss == 5.:
                    best.update(net={n: x.clone() for n, x in model.period_nets["2"].state_dict().items()},
                                opt=model.last_optimizer.state_dict())
            return out

        def spy(**kwargs):
            if kwargs["period_k"] == 2:
                state, opt = model.period_nets["2"].state_dict(), model.last_optimizer.state_dict()
                seen.append(all(torch.equal(x, best["net"][n]) for n, x in state.items())
                            and opt["damping"] == best["opt"]["damping"]
                            and torch.equal(opt["diag"], best["opt"]["diag"]))
            return refresh(**kwargs)

        with mock.patch.object(model, "_eval_metrics", metrics), \
                mock.patch.object(model, "_rad_refresh_batch", spy):
            h = model.fit(12, 2, 64, 48, 16, n_gamma=7, log_every=0)
        self.assertEqual(seen, [True, True])
        self.assertEqual(h["periods"][2]["best_step"], 1)
        for name, x in model.period_nets["2"].state_dict().items():
            self.assertTrue(torch.equal(x, best["net"][name]))

    def test_flag_and_saved_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            model = model_for("mlp")
            model.fit(1, 1, 24, 16, 16, n_gamma=7, log_every=0, n_rad_passes=1, use_depleted_dp=False)
            self.assertFalse(model.use_depleted_dp)
            self.assertNotEqual(model.eval_value(.5, 0., 1.), float(model.depleted_dp.eval(1, .5, 1.)))
            model.save(path)
            self.assertFalse(FLRatchetQVIPINN.load(path, device="cpu").use_depleted_dp)
            restored = FLRatchetQVIPINN.load(path, device="cpu", use_depleted_dp=True)
            self.assertEqual(restored.eval_value(.5, 0., 1.), float(model.depleted_dp.eval(1, .5, 1.)))

    def test_policy_forwards_refinement(self):
        model = model_for("mlp", dim=2)
        model._continuation = lambda k: lambda wp, ap: 2 + wp - (wp - 0.96287).square()
        coarse, _ = model.policy_fn(1, 1., 1., n_gamma=9)
        fine, surrender = model.policy_fn(1, 1., 1., n_gamma=9, refine_steps=8)
        self.assertFalse(surrender)
        self.assertEqual(coarse, 0.)
        self.assertAlmostEqual(fine, 0.03713, delta=1e-4)

    def test_arch_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            for arch in ARCHS:
                model = model_for(arch)
                model.save(path)
                if arch == "modified_mlp":
                    legacy = torch.load(path, weights_only=True)
                    del legacy["arch"]
                    torch.save(legacy, path)
                restored = FLRatchetQVIPINN.load(path, device="cpu")
                self.assertEqual(restored.arch, arch)
                self.assertEqual(restored.price_at_inception(), model.price_at_inception())

    def test_collocation(self):
        for glwb in (False, True):
            model = model_for("mlp", glwb_mode=glwb)
            net = model.period_nets["1"]

            def sample():
                return model._sample_sobol_states(2048, 5, torch.Generator().manual_seed(2))

            x = sample()
            self.assertTrue(torch.equal(x, sample()))
            self.assertTrue(((net.x_low <= x) & (x <= net.x_high)).all())
            w, a = x[:, 1], x[:, 2]
            for mask in (w < 0.6, (w-a).abs() < 0.1, (w-net.strike(a)).abs() < 0.1,
                         (w-model.ratchet_cap).abs() < 0.1):
                self.assertGreater(mask.double().mean().item(), 0.08)

    def test_tiny_2d_scaling_comparison(self):
        for arch in ARCHS:
            for scaling in ("marquardt", "identity"):
                with self.subTest(arch=arch, scaling=scaling):
                    model = model_for(arch, dim=2)
                    hist = model.fit(first_period_steps=4, warm_period_steps=2,
                                     n_pde=96, n_term=96, n_bc=32, n_gamma=11,
                                     scaling=scaling, log_every=0, **WEIGHTS)
                    p = hist["periods"][1]
                    self.assertEqual(model.last_optimizer.jacobian, "layerwise")
                    self.assertTrue(math.isfinite(hist["price_at_inception"]))
                    self.assertLessEqual(p["val_loss_final"], p["val_loss_initial"])
                    print(f"{arch} {scaling} loss={p['val_loss_final']:.5g} "
                          f"pde={p['pde_rmse']:.5g} term={p['term_rmse']:.5g}")

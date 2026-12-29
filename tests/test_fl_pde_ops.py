"""CPU, float64 checks of the forward operators and their parameter Jacobians."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import fltorch as fl
import torch

from pinnsurance.models import fl_pde_ops as ops
from pinnsurance.models import pde_ops as ref
from pinnsurance.models.networks import ModifiedMLP
from pinnsurance.models.pino import PeriodPINONet
from pinnsurance.specs import (
    BlackScholesParams,
    HestonHWParams,
    MortalityParams,
    PINOParamRanges,
    gompertz_mortality,
)


LOW = [0.0, 0.0, 0.0, 0.0, -0.02, 0.0]
HIGH = [1.0, 4.0, 1.0, 0.25, 0.12, 0.06]
HHW = HestonHWParams(rho_vr=0.15, rho_sr=0.25, rho_sv=-0.55)
MORT = MortalityParams(kappa_mu=0.65, sigma_mu=0.035, gompertz_b=0.11)


def states(dim):
    rng = torch.Generator(device="cpu").manual_seed(108)
    lo, hi = (torch.tensor(b, dtype=torch.float64, device="cpu") for b in (LOW, HIGH))
    x = lo + (hi - lo) * torch.rand((11, 6), generator=rng, dtype=lo.dtype, device="cpu")
    x[0, 0] = x[1, 1] = x[2, 3] = x[3, 5] = 0.0
    x[4, 3] = x[4, 5] = 0.0
    x[5, 4] = -0.015
    return x[:, : dim + 1]


def poly(tau, w, a, v=0.0, r=0.0, mu=0.0):
    """Nonzero mixed partials, even with the independent mortality coordinate."""
    z = w + 2 * v - 3 * r + 4 * mu
    return (1 + tau**2) * (z**3 + a * w + 0.25) + w**2 * (1 + v) + v**2 * r


def model(x):
    return poly(*x.split(1, dim=1))


class OperatorCase(unittest.TestCase):
    def assertExact(self, got, expected):
        self.assertEqual(got.shape, expected.shape)
        self.assertEqual(got.device.type, "cpu")
        self.assertEqual(got.dtype, torch.float64)
        error = (got.detach() - expected.detach()).abs().max().item()
        self.assertLess(error, 1e-12)


class TestForwardOperators(OperatorCase):
    def check_residual(self, x, actual, reference, pool):
        residual, value, grad = actual
        ref_residual, ref_value, partials = reference
        self.assertExact(residual, ref_residual[:, 0])
        self.assertExact(value, ref_value[:, 0])
        self.assertEqual(grad.shape, x.shape)
        for j, name in enumerate(("V_tau", "V_w", "V_a", "V_v", "V_r", "V_mu")[: x.shape[1]]):
            # Autograd skips a, which is frozen in the PDE.
            expected = (1 + x[:, 0] ** 2) * x[:, 1] if j == 2 else partials[name][:, 0]
            self.assertExact(grad[:, j], expected)

        A, drift, lam, dims = pool
        n = len(x)
        self.assertEqual(dims, [1, *range(3, x.shape[1])])
        k = len(dims)
        self.assertEqual(A.shape, (n, 1) if k == 1 else (n, k, k))
        self.assertEqual(drift.shape, (n, k))
        self.assertEqual(lam.shape, (n,))
        if k > 1:
            self.assertTrue(torch.equal(A, A.mT))
        # Subsample all three tensors, keeping the pool's rate even at zero wealth.
        rows = slice(1, None, 2)
        fast = ops.fl_residual_from_precomputed(model, x[rows], A[rows], drift[rows], lam[rows], dims)
        self.assertExact(fast, ref_residual[rows, 0])

    def test_bs_2d(self):
        x = states(2)
        for hazard, override in ((0.0, None), (0.02, None), (0.02, x[:, 0] * 0.03)):
            with self.subTest(hazard=hazard, override=override is not None):
                bs = BlackScholesParams(r=0.047, sigma=0.32, mortality_rate=hazard)
                alpha = 0.015 if override is None else 0.005 + x[:, 2] * 0.02
                actual = ops.fl_bs_2d_pde_residual(model, x, alpha, bs, override)
                reference = ref.bs_2d_pde_residual(poly, *x.unbind(1), alpha, bs, override)
                pool = ops.build_diffusion_and_drift(2, x, alpha, bs, lam_override=override)
                self.check_residual(x, actual, reference, pool)

    def test_heston_hw_4d(self):
        x = states(4)
        with_age = HestonHWParams(rho_vr=0.15, mortality_age_x0=69.0)
        ends = 1.0 + 9.0 * x[:, 2]
        alpha = 0.01 + 0.005 * x[:, 1]
        rho = -0.7 + 0.35 * x[:, 2]
        hazard = 0.003 + 0.02 * x[:, 0]
        for params, fee, corr, lam, end in (
            (HHW, 0.017, None, None, None),
            (with_age, alpha, None, None, ends),
            (with_age, alpha, rho, hazard, ends),
            (with_age, alpha[:, None], rho[:, None], hazard[:, None], None),
        ):
            with self.subTest(age=params.mortality_age_x0, override=lam is not None, end=end is not None):
                actual = ops.fl_heston_hw_4d_pde_residual(model, x, fee, params, corr, lam, end)
                reference = ref.heston_hw_4d_pde_residual(
                    poly, *x.unbind(1), fee, params, end, corr, lam
                )
                pool = ops.build_diffusion_and_drift(
                    4, x, fee, params, t_end=end, rho_sv_override=corr, lam_override=lam
                )
                self.check_residual(x, actual, reference, pool)

    def test_heston_hw_mort_5d(self):
        x = states(5)
        for end in (7.0, 2.0 + 6.0 * x[:, 2]):
            with self.subTest(per_row=torch.is_tensor(end)):
                alpha = 0.01 + x[:, 0] * 0.01
                actual = ops.fl_heston_hw_mort_5d_pde_residual(model, x, end, alpha, HHW, MORT)
                reference = ref.heston_hw_mort_5d_pde_residual(
                    poly, *x.unbind(1), alpha, HHW, MORT, end
                )
                pool = ops.build_diffusion_and_drift(5, x, alpha, HHW, MORT, end)
                self.check_residual(x, actual, reference, pool)
                A, drift, lam, _ = pool
                self.assertExact(lam, x[:, 5])
                self.assertExact(A[:, 3, 3], MORT.sigma_mu**2 * lam)
                self.assertEqual(A[:, 3, :3].count_nonzero(), 0)
                target = MORT.theta_mu(end - x[:, 0])
                self.assertExact(drift[:, 3], MORT.kappa_mu * (target - lam))

    def test_clamped_coefficients_and_overrides(self):
        # Outside the physical domain only the new API applies full truncation.
        x = states(5)
        x[0, 3] = -0.1
        x[1, 5] = -0.12
        clipped = x.clone()
        clipped[:, 3::2].clamp_(min=0)
        pool = ops.build_diffusion_and_drift(5, x, 0.015, HHW, MORT, 8.0)
        other = ops.build_diffusion_and_drift(5, clipped, 0.015, HHW, MORT, 8.0)
        for a, b in zip(pool[:3], other[:3]):
            self.assertExact(a, b)
        lam = torch.tensor(0.025, dtype=torch.float64, device="cpu")
        override = ops.build_diffusion_and_drift(5, x, 0.015, HHW, MORT, 8.0, lam_override=lam)
        self.assertExact(override[0], pool[0])
        self.assertExact(override[1], pool[1])
        self.assertExact(override[2], lam.expand(len(x)))
        params = HestonHWParams(mortality_age_x0=70)
        no_end = ops.build_diffusion_and_drift(4, x[:, :5], 0.015, params)
        self.assertEqual(no_end[2].count_nonzero(), 0)
        for mort, end in ((None, 3.0), (MORT, None)):
            with self.assertRaises(ValueError):
                ops.build_diffusion_and_drift(5, x, 0.015, HHW, mort, end)

    def test_precomputed_columns_and_singletons(self):
        for dim in (2, 4, 5):
            for n in (1, 4):
                with self.subTest(dim=dim, n=n):
                    states64 = states(dim)[:n]
                    x = states64.float()
                    params = BlackScholesParams(r=-0.01) if dim == 2 else HHW
                    A, drift, lam, dims = ops.build_diffusion_and_drift(
                        dim, x, states64[:, 0] * 0.01, params, MORT, t_end=7.0,
                        rho_sv_override=states64.new_tensor(-0.4),
                        lam_override=states64[:, 2] * 0.01,
                    )
                    for coefficient in (A, drift, lam):
                        self.assertEqual(coefficient.dtype, x.dtype)
                        self.assertEqual(coefficient.device, x.device)
                    raw = ops.fl_residual_from_precomputed(model, x, A, drift, lam, dims)
                    source = x[:, 2:3]
                    shifted = ops.fl_residual_from_precomputed(
                        model, x, A, drift, lam[:, None], dims, source
                    )
                    self.assertEqual(shifted.shape, (n,))
                    self.assertEqual(shifted.dtype, x.dtype)
                    self.assertTrue(torch.equal(shifted, raw + source[:, 0]))

    def test_greeks_single_forward_pass(self):
        for dim in (2, 4, 5):
            with self.subTest(dim=dim):
                x = states(dim)
                expected = ref.compute_greeks(poly, dim, *x.unbind(1))
                with patch.object(fl, "forward_operator", wraps=fl.forward_operator) as run:
                    with patch("torch.autograd.grad", side_effect=AssertionError("reverse mode")):
                        actual = ops.fl_compute_greeks(model, x, dim)
                    run.assert_called_once()
                self.assertEqual(actual.keys(), expected.keys())
                for key, value in expected.items():
                    if value is None:
                        self.assertIsNone(actual[key])
                    else:
                        self.assertExact(actual[key], value[:, 0])

    def test_wealth_boundaries(self):
        for dim in (2, 4, 5):
            for boundary in ("wmax", "a0"):
                with self.subTest(dim=dim, boundary=boundary):
                    x = states(5)
                    x[:, dim + 1 :] = 0.0
                    if boundary == "wmax":
                        x[:, 1] = HIGH[1]
                    else:
                        x[:, 2] = 0.0
                    tau, w, a, v, r, mu = x.unbind(1)
                    z = w + 2 * v - 3 * r + 4 * mu
                    x = x[:, : dim + 1]
                    g = ref.compute_greeks(poly, dim, *x.unbind(1))
                    if boundary == "wmax":
                        gamma = ops.fl_wmax_gamma_residual(model, x)
                        self.assertExact(gamma, 6 * (1 + tau**2) * z + 2 * (1 + v))
                        self.assertExact(gamma, g["gamma"][:, 0])
                    else:
                        hom = ops.fl_a0_homogeneity_residual(model, x)
                        delta = (1 + tau**2) * (3 * z**2 + a) + 2 * w * (1 + v)
                        self.assertExact(hom, model(x)[:, 0] - w * delta)
                        self.assertExact(hom, g["V"][:, 0] - w * g["delta"][:, 0])


class TestLayerwiseLM(OperatorCase):
    def setUp(self):
        self.enterContext(torch.device("cpu"))
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(192)

    def check_lm(self, net, closure):
        opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
        # Independent first-order parameter gradients of the normalized residual rows.
        raw = closure()
        normalized = raw / len(raw) ** 0.5
        rows = []
        for entry in normalized:
            grads = torch.autograd.grad(entry, tuple(net.parameters()), retain_graph=True)
            rows.append(torch.cat([g.flatten() for g in grads]))
        with patch("fltorch.optim.autograd_jacobian", side_effect=AssertionError("LM fallback")):
            residual, jac = opt.linearize(closure)
            self.assertExact(residual, normalized)
            self.assertExact(jac, torch.stack(rows))
            step = opt.step(closure)
        self.assertEqual(opt.jacobian, "layerwise")
        self.assertTrue(step.accepted)
        self.assertLess(step.loss, step.previous_loss)
        return jac

    def test_modified_mlps(self):
        for dim in (2, 4, 5):
            d = dim + 1
            x = states(dim)
            params = BlackScholesParams(r=0.037, mortality_rate=0.01) if dim == 2 else HHW
            pool = ops.build_diffusion_and_drift(dim, x, 0.015, params, MORT, 6.0)
            for net in (
                fl.ModifiedMLP([d, 6, 6, 1]),
                ModifiedMLP(d, 6, 2, low=LOW[:d], high=HIGH[:d]),
            ):
                with self.subTest(dim=dim, model=type(net).__module__):
                    net.to(device="cpu", dtype=torch.float64)
                    self.check_lm(net, lambda: ops.fl_residual_from_precomputed(net, x, *pool))

    def test_period_pino(self):
        x = states(4)
        psi = torch.tensor(PINOParamRanges().sample_uniform(len(x), seed=3), device="cpu")
        for k in (4, 10):
            with self.subTest(period=k):
                net = PeriodPINONet(
                    k, 10, 1.0, LOW[:5], HIGH[:5], hidden_dim=6, num_layers=2,
                    branch_hidden=5, use_put_baseline=k == 10,
                ).to(device="cpu", dtype=torch.float64)
                # A zero FiLM or trunk head would hide errors in upstream columns.
                with torch.no_grad():
                    net.branch[-1].weight.normal_(std=0.12)
                    net.trunk.head.weight.normal_(std=0.1)
                lam = gompertz_mortality(k - x[:, 0], psi[:, 3])
                kwargs = dict(rho_sv_override=psi[:, 4], lam_override=lam)
                pool = ops.build_diffusion_and_drift(4, x, psi[:, 0], HHW, **kwargs)

                def correction(z):
                    # Evaluate the branch inside LinearTape. Only the trunk sees a Jet.
                    out = net.trunk(z, net.compute_film_params(psi))
                    return z[:, :1] * out if net.use_put_baseline else out

                def reference(fn):
                    return ref.heston_hw_4d_pde_residual(
                        lambda *cols: fn(*cols, psi), *x.unbind(1), psi[:, 0], HHW,
                        create_graph=False, **kwargs,
                    )[0]

                # The affine term in P(0) is -lambda*w. Use a column as in PINO pools.
                source = reference(net.baseline) + (lam * x[:, 1])[:, None]

                def closure():
                    return ops.fl_residual_from_precomputed(correction, x, *pool, source=source)

                self.assertExact(closure(), reference(net)[:, 0])
                jac = self.check_lm(net, closure)
                branch_size = sum(p.numel() for p in net.branch.parameters())
                self.assertGreater(jac[:, :branch_size].abs().max().item(), 0.0)
                self.assertGreater(jac[:, branch_size:].abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()

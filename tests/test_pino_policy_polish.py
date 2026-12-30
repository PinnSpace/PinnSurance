"""Small independent FP64 operator exercising the real layerwise LM tape."""
import unittest
from collections import namedtuple
from unittest.mock import patch

import fltorch as fl
import torch
from torch import nn

from pinnsurance.models.pino import apply_impulse_operator_pino
from pinnsurance.models.pino_v4 import FLParametricPINO, _impulse
from pinnsurance.models.pino_policy_polish import (
    _mixed_pool, polish_pino_on_policy_trajectories, sample_on_policy_trajectories,
)
from pinnsurance.specs import (
    DomainBounds, GMWBContract, HestonHWParams, PINOParamRanges, terminal_payoff,
)

Rows = namedtuple("Rows", "x")
Pool = namedtuple("Pool", "interior w0 wmax gamma a0 zero term target")


class Period(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k, self.m = k, 2
        self.net = nn.Sequential(nn.Linear(10, 6), nn.Tanh(), nn.Linear(6, 1)).double()
        nn.init.constant_(self.net[-1].bias, 1.5)

    def correction_from_x(self, x):
        scale = torch.tensor([1, 4, 1, .25, .1, .03, .15, .2, 75, 1], dtype=torch.float64)
        y = self.net(x / scale)
        return x[:, :1]*y if self.k == self.m else y

    def baseline(self, tau, w, a, v, r, psi):
        if self.k == self.m:
            return terminal_payoff(w, a, psi[:, 1], psi[:, 2])[:, None]
        return w[:, None]

    def forward(self, tau, w, a, v, r, psi):
        x = torch.cat((torch.stack((tau, w, a, v, r), 1), psi), 1)
        return self.baseline(tau, w, a, v, r, psi) + self.correction_from_x(x)


class Fixture:
    device = torch.device("cpu")
    contract = GMWBContract(maturity=2., n_periods=2)
    hhw_params = HestonHWParams()
    bounds = DomainBounds()
    param_ranges = PINOParamRanges()

    def __init__(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(37)
            self.period_nets = nn.ModuleDict({str(k): Period(k) for k in (1, 2)})
        self.continuations = []

    def policy_fn(self, k, w, a, v, r, psi, n_gamma=41):
        return torch.minimum(a, psi[:, 1]), psi[:, 3] > 70

    def _continuation(self, k):
        net = self.period_nets[str(k+1)]
        self.continuations.append(net.net[-1].bias.item())
        return lambda w, a, v, r, psi: net(torch.ones_like(w), w, a, v, r, psi)

    def _pde_rows(self, k, x):
        return Rows(x)

    def _pde_residual(self, k, rows):
        # Manufactured parabolic PDE on the correction.
        x = rows.x
        d = fl.forward_operator(self.period_nets[str(k)].correction_from_x, x,
                                A=x.new_tensor([.04]), dims=[1], grad=True)
        return d.grad[:, 0, 0] - d.lap[:, 0] + x[:, 4]*d.value[:, 0]

    def _make_pool(self, k, n_pde, n_term, n_bc, n_gamma, seed, rad=False):
        lo, hi = self.param_ranges.as_bounds()
        low = torch.tensor([0., 0., 0., .005, -.02, *lo], dtype=torch.float64)
        high = torch.tensor([1., 4., 1., .25, .12, *hi], dtype=torch.float64)
        u = torch.quasirandom.SobolEngine(10, scramble=True, seed=seed).draw(
            n_pde + 4*n_bc + n_term, dtype=torch.float64)
        x, w0, wmax, a0, zero, term = (low + u*(high-low)).split([n_pde]+[n_bc]*4+[n_term])
        w0[:, 1], wmax[:, 1], a0[:, 2], zero[:, 1:3], term[:, 0] = 0., 4., 0., 0., 0.
        target = torch.zeros_like(term[:, 0])
        if k == 1:
            target = apply_impulse_operator_pino(
                self._continuation(k), *term[:, 1:5].unbind(1), term[:, 5:], 1., n_gamma
            )[0] - term[:, 1]
        return Pool(Rows(x), Rows(w0), wmax, None, a0, zero, term, target)

    def _errors(self, k, pool):
        corr = self.period_nets[str(k)].correction_from_x
        errors = dict(interior=self._pde_residual(k, pool.interior),
                      w0=self._pde_residual(k, pool.w0), zero=corr(pool.zero)[:, 0],
                      a0=corr(pool.a0)[:, 0], wmax=corr(pool.wmax)[:, 0])
        if k == 1:
            errors["terminal"] = corr(pool.term)[:, 0] - pool.target
        return errors

    def _weighted(self, k, pool, weights):
        return {name: err*weights[name]**.5 for name, err in self._errors(k, pool).items()}


def refine(model, steps=4):
    return polish_pino_on_policy_trajectories(
        model, n_paths=64, polish_steps=steps, n_pde=40, n_term=40, n_bc=8
    )["periods"]


class TestPolicyPolish(unittest.TestCase):
    def test_occupancy(self):
        model = Fixture()
        paths = sample_on_policy_trajectories(model, 64, substeps_per_year=4)
        lo, hi = model.param_ranges.as_bounds()
        for k, data in paths.items():
            for name, x in data.items():
                self.assertEqual(x.dtype, torch.float64)
                self.assertEqual(x.shape[1], 10)
                self.assertTrue((x >= x.new_tensor([0, 0, 0, .005, -.02, *lo])).all())
                self.assertTrue((x <= x.new_tensor([1, 4, 1, .25, .12, *hi])).all())
                self.assertTrue(((x[:, 0] == 0) == (name == "terminal")).all())
            self.assertGreater(len(data["interior"]), 64)
        first = paths[1]["interior"][:64]
        self.assertEqual(int((first[:, 2] == 1).sum()), 32)
        self.assertTrue((first[32:, 1] == 1).all())
        strata = ((first[:, 5:] - first.new_tensor(lo))/(first.new_tensor(hi)-first.new_tensor(lo))*64)
        torch.testing.assert_close(strata.long().sort(0).values, torch.arange(64)[:, None].expand(-1, 5))
        pre = paths[1]["terminal"]
        self.assertGreater(len(pre), 30)
        post = paths[2]["interior"]
        post = post[post[:, 0] == 1]
        self.assertTrue((post[:, 8] <= 70).all())
        self.assertEqual(len(paths[2]["terminal"]), 0)
        live = pre[pre[:, 8] <= 70]
        idx = (live[:, None, 8] == post[None, :, 8]).long().argmax(1)
        torch.testing.assert_close(post[idx, 1:3], (live[:, 1:3]-torch.minimum(live[:, 2:3], live[:, 6:7])).relu())
        torch.testing.assert_close(post[idx, 3:], live[:, 3:])

    def test_empty_occupancy_and_global_only(self):
        model = Fixture()
        model.policy_fn = lambda k, w, *args: (w*0, torch.ones_like(w, dtype=torch.bool))
        paths = sample_on_policy_trajectories(model, 8, substeps_per_year=1)
        self.assertEqual(paths[2]["interior"].shape, (0, 10))
        for fraction in (1., 0.):
            report = polish_pino_on_policy_trajectories(
                model, n_paths=8, n_pde=8, n_term=8, n_bc=2, polish_steps=0,
                on_policy_fraction=fraction)
            for row in report["periods"].values():
                self.assertEqual(row["before_loss"], row["after_loss"])
                self.assertFalse(row["accepted"])

    def test_layerwise_backward_polish(self):
        model = Fixture()
        report = refine(model)
        self.assertEqual(list(report), [2, 1])
        for row in report.values():
            self.assertEqual(row["jacobian"], "layerwise")
            self.assertLessEqual(row["after_loss"], row["before_loss"])
            self.assertEqual(row["accepted"], row["after_loss"] < row["before_loss"])
        self.assertLess(report[1]["term_rmse_after"], report[1]["term_rmse_before"])
        self.assertLess(report[2]["pde_rmse_after"], report[2]["pde_rmse_before"])
        bias = model.period_nets["2"].net[-1].bias.item()
        self.assertNotEqual(bias, 1.5)
        self.assertEqual(model.continuations, [bias]*4)

    def test_real_hw_mixed_pool(self):
        torch.manual_seed(133)
        model = FLParametricPINO(Fixture.contract, hidden_dim=6, num_layers=2, device="cpu",
                                 baseline_mode="hw_gompertz", activation="silu")
        options = dict(n_gamma=7, refine_steps=4, w_no_arb=1., n_no_arb=16)
        paths = sample_on_policy_trajectories(model, 24, n_gamma=7, refine_steps=4)
        pool = _mixed_pool(model, 1, paths[1], (24, 16, 4), .5, 50, **options)
        net = model.period_nets["1"]
        x = pool.interior.x[:16]
        torch.testing.assert_close(pool.arb_base, model._base_slopes(net, x), atol=0, rtol=0)
        term = pool.term
        target = _impulse(model._continuation(1), *term[:, 1:5].unbind(1), term[:, 5:], 1., 7, 4)[0]
        torch.testing.assert_close(pool.target, target-net.baseline(*term[:, :5].unbind(1), term[:, 5:])[:, 0])
        weights = dict.fromkeys(model._errors(1, pool, True), 1.)
        def closure():
            return model._weighted(1, pool, weights)
        _, jac = model._optimizer(net).linearize(closure)
        _, ref = fl.LevenbergMarquardt(net, jacobian="autograd").linearize(closure)
        self.assertLess((jac-ref).abs().max().item(), 1e-11)

        report = polish_pino_on_policy_trajectories(
            model, n_paths=24, polish_steps=2, n_pde=24, n_term=16, n_bc=4,
            w_term=7., geodesic=True, **options)
        for row in report["periods"].values():
            self.assertEqual(row["jacobian"], "layerwise")
            self.assertEqual(row["solver"], "woodbury")
            self.assertLessEqual(row["after_loss"], row["before_loss"])
            self.assertEqual(row["accepted"], row["after_loss"] < row["before_loss"])

    def test_inception_polish_against_independent_own_policy(self):
        from pinnsurance.solvers.lsm import evaluate_policy_oos

        torch.manual_seed(314)
        m = FLParametricPINO(GMWBContract(maturity=2., n_periods=2),
                             HestonHWParams(rho_vr=.13, mortality_age_x0=64.),
                             hidden_dim=8, num_layers=2, device="cpu")
        m.fit(12, 12, 128, 96, 16, n_gamma=11, log_every=0)
        psi = [.015, .1, .1, 64., -.7]

        def gap():
            result = evaluate_policy_oos(
                m.policy_fn_for_params(psi), 4, m.contract, m.hhw_params,
                n_paths=2048, substeps_per_year=12, seed=981, device="cpu",
                mortality_age_x0=64., dtype=torch.float64, control_variate=True)
            return (m.price_at_inception(psi) - result["price"]) * 1e4

        before = gap()
        report = polish_pino_on_policy_trajectories(
            m, n_paths=128, polish_steps=12, n_pde=128, n_term=96,
            n_bc=16, n_gamma=11, w_interior=4., inception_share=1.)
        after = gap()
        print(f"Controlled own-OOS gap {before:.2f} -> {after:.2f} bps")
        self.assertLess(before, 0.)
        self.assertLess(abs(after), .5 * abs(before))
        row = report["periods"][1]
        self.assertLess(row["post_test_pde_rmse"], row["pre_test_pde_rmse"])
        self.assertLess(abs(row["post_test_term_mean"]), abs(row["pre_test_term_mean"]))

    def test_reject_worse_step(self):
        model = Fixture()
        original = {k: v.clone() for k, v in model.period_nets.state_dict().items()}

        order = iter((2, 1))

        @torch.no_grad()
        def corrupt(opt, closure):
            net = model.period_nets[str(next(order))]
            net.net[-1].bias.fill_(1000.)

        with patch.object(fl.LevenbergMarquardt, "step", corrupt):
            for row in refine(model, 1).values():
                self.assertFalse(row["accepted"])
                self.assertEqual(row["before_loss"], row["after_loss"])
        torch.testing.assert_close(model.period_nets.state_dict(), original)


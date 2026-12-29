"""Small deterministic verification of the HW/Gompertz control variate."""
import math
import unittest
from dataclasses import replace

import numpy as np
import torch
from scipy.integrate import quad

from pinnsurance.calibration.market_calibrator import hw1f_zcb_price
from pinnsurance.models.pde_ops import bs_put_baseline
from pinnsurance.models.pino_baselines import (
    HWGompertzPutBaseline, gompertz_survival_torch, hw1f_zcb_price_torch,
)
from pinnsurance.solvers.fd_2d import FD2DSolver
from pinnsurance.specs import (
    GMWBContract, HestonHWParams, PINOParamRanges, asymptotic_slope_batch_torch,
    gompertz_mortality, terminal_payoff, withdrawal_cashflow,
)


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.c = GMWBContract(maturity=5., n_periods=5)
        self.b = HWGompertzPutBaseline(self.c)
        state = np.random.default_rng(32).uniform(
            [.01, .01, .01, .005, .01], [1., 1.2, 1., .25, .12], (48, 5))
        self.x = torch.from_numpy(np.column_stack(
            (state, PINOParamRanges().sample_uniform(48, seed=9))))

    def test_discount_factors(self):
        errors = []
        for start, end, age in [(0., 10., 75.), (3., 3., 55.), (.24, 4.1, 65.)]:
            integral = quad(lambda t: gompertz_mortality(t, age), start, end)[0]
            errors.append(abs(gompertz_survival_torch(start, end, age).item()
                              - math.exp(-integral)))
        bonds = []
        for kr in [0., 1e-8, .5, 2.]:
            p = HestonHWParams(kappa_r=kr)
            for t in [0., 1e-7, .5, 10.]:
                for r in [-.02, .12]:
                    ref = hw1f_zcb_price(r, kr, p.theta_r, p.sigma_r, 0., t)
                    bonds.append(abs(hw1f_zcb_price_torch(t, r, p).item() - ref))
        print('max errors survival, bond', max(errors), max(bonds))
        self.assertLess(max(errors), 1e-14)
        self.assertLess(max(bonds), 1e-14)

    def test_static_and_terminal(self):
        b = replace(self.b, smooth_beta=None, contract=GMWBContract(maturity=2.5, n_periods=5))
        t, w, a, v, r, alpha, g, penalty, age, _ = self.x.unbind(1)
        t = t/2
        for k in range(1, 6):
            expected = 0.
            left = a
            for j in range(k, 6):
                amount = torch.minimum(left, g/2) if j < 5 else left
                expected += (withdrawal_cashflow(amount, g/2, penalty)
                             * gompertz_survival_torch(k/2-t, j/2, age)
                             * hw1f_zcb_price_torch(t+(j-k)/2, r, b.hhw_params))
                left = left - amount
            actual = b.static_pv(k, t, a, r, g, penalty, age)
            torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)
        x = self.x.clone()
        x[:, 0] = t
        strike = withdrawal_cashflow(a, g/2, penalty)
        ref = w*torch.exp(-alpha*t) + bs_put_baseline(t, w, strike, r, alpha, v.sqrt())
        torch.testing.assert_close(b.baseline_value(5, x), ref, atol=1e-14, rtol=0)
        x[:, 0] = 0
        self.assertTrue(torch.equal(b.baseline_value(5, x), terminal_payoff(w, a, g/2, penalty)))

    def test_hw_terminal_and_zero_wealth_source(self):
        b = replace(self.b, terminal_v4=False, smooth_beta=40.)
        p = b.hhw_params
        x = self.x.clone()
        t, w, a, v, r, alpha, g, penalty, age, _ = x.unbind(1)
        t.zero_()
        w[:24] = 0.
        a[:3] = g[:3] + x.new_tensor([-.001, 0., .001])
        expected = terminal_payoff(w, a, g*self.c.dt, penalty)
        torch.testing.assert_close(b.baseline(5, x), expected, atol=1e-15, rtol=0)
        t.copy_(self.x[:, 0])
        w.zero_()
        a[0] = 0.
        w[1] = 1e-320
        A = x.new_zeros(len(x), 3, 3)
        A[:, 1, 1] = v*p.xi**2
        A[:, 2, 2] = p.sigma_r**2
        drift = torch.stack(((r-alpha)*w, p.kappa_v*(p.theta_v-v), p.kappa_r*(p.theta_r-r)), 1)
        for k in range(1, 6):
            lam = gompertz_mortality(k*self.c.dt-t, age)
            source = b.baseline_pde_source(k, x, A, drift, lam)
            self.assertLess(source.abs().max().item(), 1e-12)
            self.assertTrue(torch.equal(b.baseline(k, x), b.baseline_value(k, x)))
            actual = b.base_greeks(k, x, torch.ones_like(w))
            self.assertTrue(torch.isfinite(torch.stack(actual)).all())
            torch.testing.assert_close(actual, b.baseline_value_and_greeks(k, x), atol=0, rtol=0)

    def test_limits(self):
        for b in [self.b, replace(self.b, terminal_v4=False, smooth_beta=None)]:
            for k in range(1, 6):
                x = self.x.clone()
                t, w, a, _, r, alpha, g, penalty, age, _ = x.unbind(1)
                w.zero_()
                pv = b.static_pv(k, t, a, r, g, penalty, age)
                if k == 5 and b.terminal_v4:
                    pv = withdrawal_cashflow(a, g, penalty)*torch.exp(-r*t)
                self.assertTrue(torch.equal(b.baseline_value(k, x), pv))
                a.zero_()
                self.assertTrue(torch.equal(b.baseline_value(k, x), w))
                a.fill_(1.)
                w.fill_(1e6)
                slope = asymptotic_slope_batch_torch(k, 5, 1., alpha, penalty)
                self.assertTrue(torch.equal(b.baseline_value(k, x), slope*torch.exp(-alpha*t)*w))

    def test_greeks(self):
        x = self.x.requires_grad_()
        errors = []
        for k in range(1, 6):
            b = self.b.baseline_value(k, x)
            grad = torch.autograd.grad(b.sum(), x, create_graph=True)[0]
            gamma = torch.autograd.grad(grad[:, 1].sum(), x)[0][:, 1]
            actual = self.b.baseline_value_and_greeks(k, x)
            for z, ref in zip(actual, (b, grad[:, 1], gamma, grad[:, 3], grad[:, 4])):
                errors.append((z-ref).abs().max().item())
            self.assertTrue((grad[:, [1, 2, 6]] >= -1e-13).all())
            self.assertTrue((grad[:, [5, 7]] <= 1e-13).all())
            self.assertTrue((actual.gamma >= 0).all())
        print('max Greek error', max(errors))
        self.assertLess(max(errors), 1e-11)

    def test_source(self):
        x = self.x[:6].clone()
        x[0, 1:3] = 0
        x[1, 1] = 0
        x[2, 2] = 0
        t, w, _, v, r, alpha, _, _, age, _ = x.unbind(1)
        lam = gompertz_mortality(5-t, age)
        A = x.new_zeros(len(x), 3, 3)
        A[:, 0, 0] = v*w.square()
        drift = x.new_zeros(len(x), 3)
        drift[:, 0] = (r-alpha)*w
        # Flat-rate BS solves the homogeneous PDE, leaving only mortality.
        source = self.b.baseline_pde_source(5, x, A, drift, lam)
        torch.testing.assert_close(source, lam*(self.b.baseline_value(5, x)-w),
                                   atol=1e-13, rtol=0)
        direction = x.new_tensor([.3, .02, -.01])
        A = (A*0 + direction.outer(direction))
        z = x.new_zeros(len(x), requires_grad=True)
        shift = torch.zeros_like(x)
        shift[:, [1, 3, 4]] = direction
        y = self.b.baseline_value(2, x + z[:, None]*shift)
        first = torch.autograd.grad(y.sum(), z, create_graph=True)[0]
        second = torch.autograd.grad(first.sum(), z)[0]
        with torch.no_grad():
            diff = (self.b.baseline_pde_source(2, x, A, drift, lam)
                    - self.b.baseline_pde_source(2, x, A*0, drift, lam))
        torch.testing.assert_close(diff, -second/2, atol=1e-13, rtol=0)

    def test_fd_reduction(self):
        fd = FD2DSolver(self.c, n_w=41, n_a=11, n_tau=8, mortality_age_x0=65.).solve()
        b = replace(self.b, hhw_params=HestonHWParams(sigma_r=0.))
        errors = []
        for k in range(1, 6):
            for i in [2, 4, 6, 8]:
                w, a = np.meshgrid(fd.w_grid[::2], fd.a_grid[::2], indexing='ij')
                x = torch.tensor([fd.tau_grid[i], 0., 0., .04, .03, .015, .1, .1, 65., -.7],
                                 dtype=torch.float64).repeat(w.size, 1)
                x[:, 1] = torch.from_numpy(w.ravel())
                x[:, 2] = torch.from_numpy(a.ravel())
                ref = torch.from_numpy(fd.V_grids[k][i, ::2, ::2].ravel())
                slope = asymptotic_slope_batch_torch(k, 5, 1., x[:, 5], x[:, 7])
                linear = x[:, 1]*slope*torch.exp(-x[:, 5]*x[:, 0])
                errors.append(torch.stack((ref-linear, ref-b.baseline_value(k, x))))
        old, new = torch.cat(errors, 1).square().mean(1).sqrt().tolist()
        print('FD RMS linear, baseline, reduction', old, new, old/new)
        self.assertLess(new, old/2)

"""CPU unit tests for Forward-Laplacian LM Ratchet GMWB & Pro-Rata GLWB QVI-PINN."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest

import fltorch as fl
import numpy as np
import torch

from pinnsurance.models.fl_ratchet_pinn import (
    FLRatchetPeriodNet,
    FLRatchetQVIPINN,
    REGIME_EXCESS,
    REGIME_GUARANTEED,
    REGIME_HOLD,
    REGIME_SURRENDER,
    apply_ratchet_impulse_operator,
    evaluate_ratchet_policy_oos,
)
from pinnsurance.models.pde_ops import compute_greeks
from pinnsurance.solvers.fd_2d_ratchet import FD2DRatchetSolver
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
)


class TestRatchetImpulseOperator(unittest.TestCase):
    """Verify apply_ratchet_impulse_operator matches FD2DRatchetSolver verbatim."""

    def test_ratchet_gmwb_matches_fd_solver(self) -> None:
        contract = GMWBContract(maturity=5.0, n_periods=5, guaranteed_rate=0.10, fee_rate=0.015, surrender_penalty=0.10)
        bs = BlackScholesParams(r=0.03, sigma=0.20)
        fd = FD2DRatchetSolver(
            contract=contract,
            bs_params=bs,
            n_w=101,
            n_a=51,
            n_tau=20,
            mortality_age_x0=65.0,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
        ).solve()

        k = 2
        t_k = k * contract.dt

        def eval_next(w: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            vals = fd.eval_value(t_k, w.cpu().numpy(), a.cpu().numpy(), side="plus")
            return torch.as_tensor(vals, dtype=w.dtype, device=w.device)

        # Cover w < a, w ≈ a, a < w < cap, w > cap, w = 0, a = 0
        w_pts = torch.tensor([0.0, 0.0, 0.5, 1.0, 1.4, 2.5, 3.8], dtype=torch.float64)
        a_pts = torch.tensor([0.0, 0.8, 1.0, 1.0, 0.8, 1.0, 0.5], dtype=torch.float64)

        v_op, gamma_op, regime_op = apply_ratchet_impulse_operator(
            eval_next,
            w_pts,
            a_pts,
            contract,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
            n_gamma=81,
        )
        v_fd = fd.eval_value(t_k, w_pts.numpy(), a_pts.numpy(), side="minus")
        max_diff = float(np.max(np.abs(v_op.numpy() - v_fd)))
        self.assertLess(max_diff, 3e-3, f"Ratchet GMWB impulse mismatch vs FD: max_diff={max_diff:.3e}")
        # Exhausted contract (0, 0) must be exactly 0
        self.assertEqual(float(v_op[0].item()), 0.0)
        self.assertEqual(int(regime_op[0].item()), REGIME_HOLD)
        # Verify ratchet step-up: when w = 1.4 > a = 0.8, V_minus(1.4, 0.8) == V_minus(1.4, 1.4)
        v_diag, _, _ = apply_ratchet_impulse_operator(
            eval_next,
            torch.tensor([1.4], dtype=torch.float64),
            torch.tensor([1.4], dtype=torch.float64),
            contract,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
            n_gamma=81,
        )
        self.assertAlmostEqual(float(v_op[4].item()), float(v_diag[0].item()), places=10)
        # Verify ratchet cap: when w = 2.5 > cap = 2.0, V_minus(2.5, 1.0) == V_minus(2.5, 2.0)
        v_cap, _, _ = apply_ratchet_impulse_operator(
            eval_next,
            torch.tensor([2.5], dtype=torch.float64),
            torch.tensor([2.0], dtype=torch.float64),
            contract,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
            n_gamma=81,
        )
        self.assertAlmostEqual(float(v_op[5].item()), float(v_cap[0].item()), places=10)
        self.assertTrue(torch.all(gamma_op >= 0.0))

    def test_glwb_prorata_and_lifetime_benefit_matches_fd_solver(self) -> None:
        contract = GMWBContract(maturity=5.0, n_periods=5, guaranteed_rate=0.08, fee_rate=0.015, surrender_penalty=0.10)
        bs = BlackScholesParams(r=0.03, sigma=0.20)
        fd = FD2DRatchetSolver(
            contract=contract,
            bs_params=bs,
            n_w=101,
            n_a=51,
            n_tau=20,
            mortality_age_x0=65.0,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=True,
        ).solve()

        k = 2
        t_k = k * contract.dt

        def eval_next(w: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            vals = fd.eval_value(t_k, w.cpu().numpy(), a.cpu().numpy(), side="plus")
            return torch.as_tensor(vals, dtype=w.dtype, device=w.device)

        w_pts = torch.tensor([0.0, 0.0, 0.3, 1.0, 1.5, 2.6, 3.8], dtype=torch.float64)
        a_pts = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.9, 1.0, 0.5], dtype=torch.float64)

        v_op, gamma_op, regime_op = apply_ratchet_impulse_operator(
            eval_next,
            w_pts,
            a_pts,
            contract,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=True,
            n_gamma=81,
        )
        v_fd = fd.eval_value(t_k, w_pts.numpy(), a_pts.numpy(), side="minus")
        max_diff = float(np.max(np.abs(v_op.numpy() - v_fd)))
        self.assertLess(max_diff, 3e-3, f"Ratchet GLWB impulse mismatch vs FD: max_diff={max_diff:.3e}")

        # Exact GLWB lifetime check at w = 0, a = 1: must withdraw G(a) = 0.08 without reducing a!
        g_1 = contract.guaranteed_rate * contract.dt * 1.0
        v_plus_0_1 = float(fd.eval_value(t_k, 0.0, 1.0, side="plus"))
        self.assertAlmostEqual(float(gamma_op[1].item()), g_1, places=6)
        self.assertAlmostEqual(float(v_op[1].item()), g_1 + v_plus_0_1, places=6)
        self.assertEqual(int(regime_op[1].item()), REGIME_GUARANTEED)

    def test_glwb_prorata_formula_directly(self) -> None:
        """Directly check pro-rata reduction a_post = a * (w - gamma) / (w - G(a)) on synthetic V_plus."""
        contract = GMWBContract(maturity=2.0, n_periods=2, guaranteed_rate=0.10, fee_rate=0.015, surrender_penalty=0.05)

        # Synthetic continuation V_plus(w, a) = 0.5 * w + 0.2 * a favors partial/full excess withdrawal
        def synth_next(w: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            return 0.5 * w + 0.2 * a

        w = torch.tensor([2.0], dtype=torch.float64)
        a = torch.tensor([1.0], dtype=torch.float64)
        # With glwb_mode=True, enable_ratchet=False: G(a) = 0.1, room = 1.9.
        # For theta in [0, 1], gamma = 0.1 + 1.9*theta, cf = 0.1 + 0.95*1.9*theta,
        # w_post = 1.9*(1 - theta), a_post = 1.0*(1 - theta),
        # V_post = (0.5*1.9 + 0.2*1.0)*(1 - theta) = 1.15*(1 - theta).
        # Total = 0.1 + 1.15 + (1.805 - 1.15)*theta = 1.25 + 0.655*theta -> max at theta=1 (gamma=2.0, val=1.905)
        v_op, gamma_op, regime_op = apply_ratchet_impulse_operator(
            synth_next,
            w,
            a,
            contract,
            enable_ratchet=False,
            ratchet_cap=2.0,
            glwb_mode=True,
            n_gamma=41,
        )
        self.assertAlmostEqual(float(v_op[0].item()), 1.905, places=10)
        self.assertIn(int(regime_op[0].item()), (REGIME_EXCESS, REGIME_SURRENDER))
        if int(regime_op[0].item()) == REGIME_EXCESS:
            self.assertAlmostEqual(float(gamma_op[0].item()), 2.0, places=10)


class TestFLRatchetBaselineAndGreeks(unittest.TestCase):
    """Verify exact analytical baseline Greeks and single-pass forward-mode Greeks."""

    def test_baseline_and_forward_mode_greeks_2d_and_4d(self) -> None:
        torch.manual_seed(42)
        for dim in (2, 4):
            for glwb_mode in (False, True):
                contract = GMWBContract(maturity=4.0, n_periods=4, guaranteed_rate=0.08)
                mp = BlackScholesParams() if dim == 2 else HestonHWParams()
                model = FLRatchetQVIPINN(
                    dim=dim,
                    contract=contract,
                    market_params=mp,
                    mortality_age_x0=65.0,
                    enable_ratchet=True,
                    ratchet_cap=2.0,
                    glwb_mode=glwb_mode,
                    hidden_dim=16,
                    num_layers=2,
                    dtype=torch.float64,
                    device="cpu",
                )
                # Give Period M a non-zero correction so both baseline and MLP Greeks are tested
                net_m = model.period_nets[str(contract.n_periods)]
                with torch.no_grad():
                    net_m.mlp.out.weight.fill_(0.05)

                t = torch.tensor([3.4, 3.7, 1.5], dtype=torch.float64)
                w = torch.tensor([0.7, 1.3, 1.1], dtype=torch.float64)
                a = torch.tensor([1.0, 1.6, 1.2], dtype=torch.float64)
                v = torch.tensor([0.04, 0.08, 0.05], dtype=torch.float64) if dim == 4 else None
                r = torch.tensor([0.03, 0.05, 0.02], dtype=torch.float64) if dim == 4 else None

                # Check Period M baseline analytical Greeks vs autograd compute_greeks
                tau_m = torch.tensor([0.6, 0.3], dtype=torch.float64)
                x_m = torch.stack(
                    [tau_m, w[:2], a[:2]] + ([v[:2], r[:2]] if dim == 4 else []), dim=1
                )
                base_ana = net_m.baseline_value_and_greeks(x_m)
                self.assertNotIn("V_a", base_ana)
                # Include intrinsic branches, the guaranteed-withdrawal kink and a linear period.
                states = x_m.detach().repeat(3, 1)
                states[2:4, 0] = 0.
                states[4:, 1] = 0.
                states[4, 2] = contract.g_step
                states.requires_grad_()
                for period in ("1", "4"):
                    net = model.period_nets[period]
                    va = net.baseline_value_and_greeks(states, include_a=True)["V_a"]
                    ref = torch.autograd.grad(net.baseline_from_x(states).sum(), states)[0][:, 2]
                    torch.testing.assert_close(va, ref, atol=1e-12, rtol=0)
                base_ref = compute_greeks(
                    net_m.baseline,
                    dim,
                    tau_m,
                    w[:2],
                    a[:2],
                    v=v[:2] if dim == 4 else None,
                    r=r[:2] if dim == 4 else None,
                )
                for key in ("V", "delta", "gamma") + (("vega_v", "rho") if dim == 4 else ()):
                    err = (base_ana[key] - base_ref[key][:, 0]).abs().max().item()
                    self.assertLess(err, 1e-12, f"dim={dim} glwb={glwb_mode} baseline {key} err={err}")

                # Check full eval_value_and_greeks (forward_operator) vs autograd compute_greeks
                fl_greeks = model.eval_value_and_greeks(t, w, a, v=v, r=r, side="plus")
                self.assertIsNone(fl_greeks["mort_sens"])
                if dim == 2:
                    self.assertIsNone(fl_greeks["vega_v"])
                    self.assertIsNone(fl_greeks["rho"])

                # Verify first two rows (Period M) and third row (Period 2) against autograd
                for row_idx, period_k, tau_val in [(0, 4, 0.6), (1, 4, 0.3), (2, 2, 0.5)]:
                    net_k = model.period_nets[str(period_k)]
                    ref = compute_greeks(
                        net_k,
                        dim,
                        torch.tensor([tau_val], dtype=torch.float64),
                        w[row_idx : row_idx + 1],
                        a[row_idx : row_idx + 1],
                        v=v[row_idx : row_idx + 1] if dim == 4 else None,
                        r=r[row_idx : row_idx + 1] if dim == 4 else None,
                    )
                    for key in ("V", "delta", "gamma") + (("vega_v", "rho") if dim == 4 else ()):
                        err = abs(float(fl_greeks[key][row_idx].item()) - float(ref[key][0, 0].item()))
                        self.assertLess(err, 1e-11, f"dim={dim} glwb={glwb_mode} row={row_idx} {key} err={err}")


class TestLMObjectiveParity(unittest.TestCase):
    """Regression for audit item C2: LM and ``_eval_metrics`` must share one block-mean objective."""

    # Block weights documented by the defaults of ``_residual_blocks`` ("pde" carries w_tau instead)
    BLOCK_WEIGHTS = {"w0": 1.0, "wmax": 1.0, "term": 4.0, "zero": 4.0, "a0": 2.0}
    # Every per-row batch field of each boundary / data block
    BLOCK_FIELDS = {
        "w0": ("x_w0", "A_w0", "b_w0", "disc_w0", "src_w0"),
        "wmax": ("x_wmax", "A_wmax", "src_wmax"),
        "term": ("x_term", "tgt_term"),
        "zero": ("x_zero",),
        "a0": ("x_a0",),
    }

    def _assert_rel(self, actual: float, expected: float, msg: str, tol: float = 1e-12) -> float:
        rel = abs(actual - expected) / abs(expected)
        self.assertLess(rel, tol, f"{msg}: {actual!r} vs {expected!r} (rel={rel:.3e})")
        return rel

    def test_eval_metrics_matches_fltorch_lm_block_mean_objective(self) -> None:
        contract = GMWBContract(maturity=2.0, n_periods=2, guaranteed_rate=0.10, fee_rate=0.015, surrender_penalty=0.10)
        n_pde, n_term, n_bc = 256, 96, 64
        common = {"pde", "w0", "wmax", "zero"}
        # (dim, enable_ratchet, period, expected blocks): Period 1 has "term" but "a0" only without
        # a ratchet; the final period has "a0" even with one, but no "term".
        cases = [
            (2, False, 1, common | {"term", "a0"}),
            (2, True, 1, common | {"term"}),
            (2, True, 2, common | {"a0"}),
            (4, True, 1, common | {"term"}),
        ]
        max_rel = 0.0

        for dim, enable_ratchet, k, expected_blocks in cases:
            label = f"dim={dim} ratchet={enable_ratchet} k={k}"
            with self.subTest(label):
                torch.manual_seed(7)
                model = FLRatchetQVIPINN(
                    dim=dim,
                    contract=contract,
                    market_params=BlackScholesParams() if dim == 2 else HestonHWParams(),
                    mortality_age_x0=65.0,
                    enable_ratchet=enable_ratchet,
                    ratchet_cap=2.0,
                    hidden_dim=12,
                    num_layers=2,
                    dtype=torch.float64,
                    device="cpu",
                )
                # Non-zero output layers make every correction (and the continuation) non-trivial
                with torch.no_grad():
                    for period_net in model.period_nets.values():
                        period_net.mlp.out.weight.normal_(std=0.2)
                        period_net.mlp.out.bias.fill_(0.1)

                gen = torch.Generator(device="cpu").manual_seed(11)
                batch = model._build_collocation_batch(
                    period_k=k,
                    x_pde=model._sample_sobol_states(n_pde, 101, gen),
                    x_term=model._sample_sobol_states(n_term, 103, gen),
                    n_bc=n_bc,
                    n_gamma=11,
                    sobol_seed=107,
                    gen=gen,
                )
                net = model.period_nets[str(k)]

                def closure() -> dict[str, torch.Tensor]:
                    return model._residual_blocks(k, batch)

                with torch.no_grad():
                    blocks = closure()
                self.assertEqual(set(blocks), expected_blocks)
                means = {name: float(b.square().mean()) for name, b in blocks.items()}
                for name, mean in means.items():
                    self.assertGreater(mean, 1e-10, f"{label}: block {name!r} is trivial")
                # Unequal block sizes, otherwise a 1/sqrt(n) bug would only rescale the total loss
                for name in expected_blocks - {"pde", "term"}:
                    self.assertEqual(blocks[name].shape[0], n_bc // 4)

                # 1. Validation loss == block-mean objective == objective LM actually minimises
                eval_loss = model._eval_metrics(k, batch)["loss"]
                max_rel = max(max_rel, self._assert_rel(eval_loss, sum(means.values()), f"{label} block means"))

                opt = fl.LevenbergMarquardt(
                    net,
                    damping="auto",
                    scaling="marquardt",
                    solver="auto",
                    jacobian="layerwise",
                    solve_dtype=torch.float64,
                )
                res, jac = opt.linearize(closure)
                self.assertEqual(res.shape[0], sum(b.shape[0] for b in blocks.values()))
                self.assertEqual(jac.shape, (res.shape[0], opt.num_params))
                max_rel = max(max_rel, self._assert_rel(float(res.square().sum()), eval_loss, f"{label} linearize"))
                # ... block by block, not just in total
                for (name, b), seg in zip(blocks.items(), res.split([b.shape[0] for b in blocks.values()])):
                    self._assert_rel(float(seg.square().sum()), means[name], f"{label} LM block {name!r}")

                # 2. Residual rows are raw, sqrt(weight)-scaled values with no 1/sqrt(n) factor
                with torch.no_grad():
                    raw_zero = net.correction_from_x(batch.x_zero)[:, 0]
                    self._assert_rel(
                        means["zero"],
                        self.BLOCK_WEIGHTS["zero"] * float(raw_zero.square().mean()),
                        f"{label} raw zero",
                    )
                    if "term" in blocks:
                        raw_term = net.correction_from_x(batch.x_term)[:, 0] - batch.tgt_term
                        self._assert_rel(
                            means["term"],
                            self.BLOCK_WEIGHTS["term"] * float(raw_term.square().mean()),
                            f"{label} raw term",
                        )

                # 3. Changing n_pde / n_bc by repeating a block's rows must leave its LM weight alone.
                # Under C2 each repeated block's share of the objective would shrink by ``reps``.
                reps = 5
                for name in expected_blocks - {"pde"}:
                    repeated = replace(
                        batch,
                        **{
                            f: torch.cat([getattr(batch, f)] * reps, dim=0)
                            for f in self.BLOCK_FIELDS[name]
                        },
                    )
                    with torch.no_grad():
                        rep_block = model._residual_blocks(k, repeated)[name]
                    self.assertEqual(rep_block.shape[0], reps * blocks[name].shape[0])
                    self._assert_rel(float(rep_block.square().mean()), means[name], f"{label} repeated {name!r}")
                    res_rep, _ = opt.linearize(lambda: model._residual_blocks(k, repeated))
                    self._assert_rel(float(res_rep.square().sum()), eval_loss, f"{label} LM with repeated {name!r}")
                    self._assert_rel(
                        model._eval_metrics(k, repeated)["loss"], eval_loss, f"{label} eval with repeated {name!r}"
                    )

                # 4. The old double normalisation (blocks / sqrt(n), then the LM mean) is a
                # different objective here, so the checks above can tell the two apart.
                buggy_res, _ = opt.linearize(
                    lambda: {name: b / math.sqrt(b.shape[0]) for name, b in closure().items()}
                )
                self.assertGreater(abs(float(buggy_res.square().sum()) - eval_loss) / eval_loss, 0.5)

                # 5. A real LM step starts from, and reports, the same objective
                info = opt.step(closure)
                max_rel = max(max_rel, self._assert_rel(info.previous_loss, eval_loss, f"{label} previous_loss"))
                self.assertTrue(info.accepted)
                self.assertLess(info.loss, info.previous_loss)
                max_rel = max(
                    max_rel,
                    self._assert_rel(info.loss, model._eval_metrics(k, batch)["loss"], f"{label} loss after step"),
                )

        print(f"\n[C2 parity] max relative error LM vs _eval_metrics = {max_rel:.3e}", flush=True)


class TestFLRatchet2DAccuracy(unittest.TestCase):
    """2D Ratchet CPU accuracy vs FD2DRatchetSolver and layerwise Jacobian check."""

    def test_2d_ratchet_layerwise_and_fd_accuracy(self) -> None:
        contract = GMWBContract(
            maturity=5.0,
            n_periods=5,
            guaranteed_rate=0.10,
            fee_rate=0.015,
            surrender_penalty=0.10,
        )
        bs = BlackScholesParams(r=0.03, sigma=0.20)

        fd_plain = FD2DRatchetSolver(
            contract=contract,
            bs_params=bs,
            n_w=101,
            n_a=51,
            n_tau=25,
            mortality_age_x0=65.0,
            enable_ratchet=False,
            ratchet_cap=2.0,
            glwb_mode=False,
        ).solve()
        fd_ratchet = FD2DRatchetSolver(
            contract=contract,
            bs_params=bs,
            n_w=101,
            n_a=51,
            n_tau=25,
            mortality_age_x0=65.0,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
        ).solve()

        plain_static = fd_plain.static_guaranteed_price()
        fd_ratchet_price = fd_ratchet.price_at_inception()

        model = FLRatchetQVIPINN(
            dim=2,
            contract=contract,
            market_params=bs,
            mortality_age_x0=65.0,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
            hidden_dim=32,
            num_layers=3,
            activation="silu",
            dtype=torch.float64,
            device="cpu",
        )
        hist = model.fit(
            first_period_steps=35,
            warm_period_steps=20,
            n_pde=1024,
            n_term=768,
            n_bc=256,
            n_gamma=41,
            log_every=0,
            seed=2026,
        )

        # Verify layerwise Jacobian was active
        self.assertIsNotNone(model.last_optimizer)
        assert model.last_optimizer is not None
        self.assertEqual(model.last_optimizer.jacobian, "layerwise")
        for k in range(1, contract.n_periods + 1):
            self.assertEqual(hist["periods"][k]["jacobian"], "layerwise")
            # Monotonic validation guard: final val loss <= initial val loss
            self.assertLessEqual(
                hist["periods"][k]["val_loss_final"],
                hist["periods"][k]["val_loss_initial"] + 1e-12,
            )

        pinn_price = model.price_at_inception()
        gap_bps = 1e4 * abs(pinn_price - fd_ratchet_price)

        # Print diagnostic line for clear reporting
        print(
            f"\n[2D Ratchet 5Y] FL-PINN={pinn_price:.6f}, FD-Ratchet={fd_ratchet_price:.6f}, "
            f"FD-Plain-Static={plain_static:.6f}, gap={gap_bps:.2f} bps",
            flush=True,
        )

        self.assertGreater(pinn_price, plain_static, "Ratchet PINN price must beat plain GMWB static value")
        self.assertLess(gap_bps, 50.0, f"2D Ratchet PINN gap too large vs FD: {gap_bps:.2f} bps")

        # OOS evaluation check on CPU
        oos = evaluate_ratchet_policy_oos(
            model.policy_fn,
            dim=2,
            contract=contract,
            params=bs,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
            mortality_age_x0=65.0,
            n_paths=6_000,
            substeps_per_year=12,
            seed=7777,
            device="cpu",
            batch_size=3_000,
        )
        self.assertTrue(math.isfinite(oos["price"]))
        self.assertGreater(oos["std_err"], 0.0)
        self.assertAlmostEqual(sum(oos["regime_fractions"].values()), 1.0, places=6)
        # OOS lower bound should be within a few standard errors of FD ratchet optimal price
        self.assertLess(abs(oos["price"] - fd_ratchet_price), max(0.015, 5.0 * oos["std_err"]))


class TestFLRatchet4DSmokeAndPersistence(unittest.TestCase):
    """4D Ratchet GMWB & 4D Ratchet GLWB CPU smoke tests, OOS, and save/load round-trip."""

    def test_4d_ratchet_gmwb_smoke_oos_and_save_load(self) -> None:
        contract = GMWBContract(maturity=3.0, n_periods=3, guaranteed_rate=0.10, fee_rate=0.015, surrender_penalty=0.10)
        hhw = HestonHWParams()
        model = FLRatchetQVIPINN(
            dim=4,
            contract=contract,
            market_params=hhw,
            mortality_age_x0=65.0,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
            hidden_dim=20,
            num_layers=2,
            activation="silu",
            dtype=torch.float64,
            device="cpu",
        )
        hist = model.fit(
            first_period_steps=8,
            warm_period_steps=6,
            n_pde=256,
            n_term=256,
            n_bc=64,
            n_gamma=25,
            log_every=0,
            seed=1234,
        )
        self.assertIsNotNone(model.last_optimizer)
        assert model.last_optimizer is not None
        self.assertEqual(model.last_optimizer.jacobian, "layerwise")

        price = model.price_at_inception()
        self.assertTrue(math.isfinite(price))
        self.assertGreater(price, 0.90)
        self.assertLess(price, 1.50)
        self.assertAlmostEqual(price, hist["price_at_inception"], places=12)

        # Test eval_value side="minus" vs side="plus" and eval_value_and_greeks
        v_m = model.eval_value(1.0, 1.2, 1.0, side="minus")
        v_p = model.eval_value(1.0, 1.2, 1.0, side="plus")
        self.assertIsInstance(v_m, float)
        self.assertIsInstance(v_p, float)
        self.assertTrue(math.isfinite(v_m) and math.isfinite(v_p))

        greeks = model.eval_value_and_greeks(0.5, np.array([0.8, 1.2]), np.array([1.0, 1.5]), side="plus")
        for key in ("V", "delta", "gamma", "vega_v", "rho"):
            self.assertEqual(greeks[key].shape, (2,))
            self.assertTrue(np.all(np.isfinite(greeks[key])))
        self.assertIsNone(greeks["mort_sens"])

        # OOS policy evaluation in 4D
        oos = evaluate_ratchet_policy_oos(
            model.policy_fn,
            dim=4,
            contract=contract,
            params=hhw,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=False,
            mortality_age_x0=65.0,
            n_paths=2_000,
            substeps_per_year=12,
            seed=7777,
            device="cpu",
            batch_size=1_000,
        )
        self.assertTrue(math.isfinite(oos["price"]))
        self.assertEqual(oos["n_paths"], 2_000)
        self.assertAlmostEqual(sum(oos["regime_fractions"].values()), 1.0, places=6)

        # Save / load round-trip (weights_only=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "fl_ratchet_4d.pt"
            model.save(ckpt_path)
            loaded = FLRatchetQVIPINN.load(ckpt_path, device="cpu")
            self.assertEqual(loaded.dim, 4)
            self.assertEqual(loaded.enable_ratchet, True)
            self.assertEqual(loaded.ratchet_cap, 2.0)
            self.assertEqual(loaded.glwb_mode, False)
            self.assertEqual(loaded.mortality_age_x0, 65.0)
            self.assertAlmostEqual(loaded.price_at_inception(), price, places=12)

            v_orig = model.eval_value(1.25, 1.3, 1.1, v=0.06, r=0.04, side="minus")
            v_load = loaded.eval_value(1.25, 1.3, 1.1, v=0.06, r=0.04, side="minus")
            self.assertAlmostEqual(float(v_orig), float(v_load), places=12)

    def test_4d_ratchet_glwb_smoke_and_oos(self) -> None:
        contract = GMWBContract(maturity=3.0, n_periods=3, guaranteed_rate=0.06, fee_rate=0.015, surrender_penalty=0.10)
        hhw = HestonHWParams()
        model = FLRatchetQVIPINN(
            dim=4,
            contract=contract,
            market_params=hhw,
            mortality_age_x0=65.0,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=True,
            hidden_dim=20,
            num_layers=2,
            activation="silu",
            dtype=torch.float64,
            device="cpu",
        )
        hist = model.fit(
            first_period_steps=8,
            warm_period_steps=6,
            n_pde=256,
            n_term=256,
            n_bc=64,
            n_gamma=25,
            log_every=0,
            seed=4321,
        )
        self.assertIsNotNone(model.last_optimizer)
        assert model.last_optimizer is not None
        self.assertEqual(model.last_optimizer.jacobian, "layerwise")
        for k in range(1, contract.n_periods + 1):
            self.assertEqual(hist["periods"][k]["jacobian"], "layerwise")

        price = model.price_at_inception()
        self.assertTrue(math.isfinite(price))
        self.assertGreater(price, 0.90)

        oos = evaluate_ratchet_policy_oos(
            model.policy_fn,
            dim=4,
            contract=contract,
            params=hhw,
            enable_ratchet=True,
            ratchet_cap=2.0,
            glwb_mode=True,
            mortality_age_x0=65.0,
            n_paths=2_000,
            substeps_per_year=12,
            seed=8888,
            device="cpu",
            batch_size=1_000,
        )
        self.assertTrue(math.isfinite(oos["price"]))
        self.assertGreater(oos["price"], 0.90)
        self.assertAlmostEqual(sum(oos["regime_fractions"].values()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()

"""Nested Monte Carlo pricer, CRN finite-difference Greeks, and runtime benchmark."""

from __future__ import annotations

from dataclasses import replace
import math
import time
from typing import Any

import numpy as np
import torch

from pinnsurance.sim.paths import _draw_standard_normals, _n_drivers, simulate_one_period
from pinnsurance.solvers.lsm import PolicyFn, _invoke_policy, evaluate_policy_oos
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    get_device,
    surrender_payoff,
    terminal_payoff,
    withdrawal_cashflow,
)


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return get_device()
    return torch.device(device)


class NestedMCPricer:
    """Nested Monte Carlo valuation engine with Common Random Numbers (CRN)."""

    @staticmethod
    @torch.no_grad()
    def price_outer_scenarios(
        policy_fn: PolicyFn,
        dim: int,
        contract: GMWBContract,
        params: BlackScholesParams | HestonHWParams,
        w_outer: np.ndarray | torch.Tensor,
        a_outer: np.ndarray | torch.Tensor | None = None,
        v_outer: np.ndarray | torch.Tensor | None = None,
        r_outer: np.ndarray | torch.Tensor | None = None,
        mu_outer: np.ndarray | torch.Tensor | None = None,
        mortality_params: MortalityParams | None = None,
        inner_paths: int = 2_000,
        substeps_per_year: int = 24,
        seed: int = 7777,
        device: torch.device | str | None = None,
        mortality_age_x0: float | None = None,
        outer_batch_size: int = 16,
        antithetic: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, Any]:
        """Price a vector of outer scenarios using shared CRN inner Monte Carlo trajectories."""
        t0 = time.perf_counter()
        dev = _resolve_device(device)
        if antithetic and inner_paths % 2 != 0:
            raise ValueError(f"antithetic=True requires even inner_paths, got {inner_paths}.")
        if dim == 5 and mortality_params is None:
            mortality_params = MortalityParams()

        w_out = torch.as_tensor(w_outer, dtype=dtype, device=dev).reshape(-1)
        n_outer = int(w_out.shape[0])
        a_out = (
            torch.full((n_outer,), float(contract.a0_norm), dtype=dtype, device=dev)
            if a_outer is None
            else torch.as_tensor(a_outer, dtype=dtype, device=dev).reshape(-1)
        )
        if dim >= 4:
            assert isinstance(params, HestonHWParams)
            v_out = (
                torch.full((n_outer,), float(params.v0), dtype=dtype, device=dev)
                if v_outer is None
                else torch.as_tensor(v_outer, dtype=dtype, device=dev).reshape(-1)
            )
            r_out = (
                torch.full((n_outer,), float(params.r0), dtype=dtype, device=dev)
                if r_outer is None
                else torch.as_tensor(r_outer, dtype=dtype, device=dev).reshape(-1)
            )
        else:
            v_out = None
            r_out = None
        if dim == 5:
            assert mortality_params is not None
            mu_out = (
                torch.full((n_outer,), float(mortality_params.mu0), dtype=dtype, device=dev)
                if mu_outer is None
                else torch.as_tensor(mu_outer, dtype=dtype, device=dev).reshape(-1)
            )
        else:
            mu_out = None

        m = contract.n_periods
        dt_period = contract.dt
        n_sub = max(1, int(round(substeps_per_year * dt_period)))
        n_drv = _n_drivers(dim)
        g_step = float(contract.g_step)
        kappa = float(contract.surrender_penalty)

        # Pre-draw per-period CRN shocks shared across every outer scenario
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        period_shocks = [
            _draw_standard_normals(
                n_substeps=n_sub,
                n_drivers=n_drv,
                n_paths=inner_paths,
                antithetic=antithetic,
                device=dev,
                dtype=dtype,
                generator=gen,
            )
            for _ in range(m)
        ]

        prices = torch.empty((n_outer,), dtype=torch.float64, device=dev)
        std_errs = torch.empty((n_outer,), dtype=torch.float64, device=dev)

        for start in range(0, n_outer, outer_batch_size):
            end = min(start + outer_batch_size, n_outer)
            b_out = end - start
            total = b_out * inner_paths

            w = w_out[start:end].repeat_interleave(inner_paths)
            a = a_out[start:end].repeat_interleave(inner_paths)
            v = v_out[start:end].repeat_interleave(inner_paths) if v_out is not None else None
            r = r_out[start:end].repeat_interleave(inner_paths) if r_out is not None else None
            mu = mu_out[start:end].repeat_interleave(inner_paths) if mu_out is not None else None

            alive = torch.ones((total,), dtype=torch.bool, device=dev)
            cum_d = torch.ones((total,), dtype=dtype, device=dev)
            pv = torch.zeros((total,), dtype=dtype, device=dev)

            for k in range(1, m + 1):
                step = simulate_one_period(
                    dim=dim,
                    w=w,
                    a=a,
                    t_start=(k - 1) * dt_period,
                    dt=dt_period,
                    params=params,
                    mortality_params=mortality_params,
                    v=v,
                    r=r,
                    mu=mu,
                    n_substeps=n_sub,
                    antithetic=False,
                    device=dev,
                    dtype=dtype,
                    mortality_age_x0=mortality_age_x0,
                    alpha=contract.fee_rate,
                    shocks=period_shocks[k - 1],
                )

                d_k = step["discount_survival"]
                dpv_k = step["death_pv"]
                assert d_k is not None and dpv_k is not None
                w = step["w"]
                assert w is not None
                v = step["v"]
                r = step["r"]
                mu = step["mu"]

                pv = pv + alive.to(dtype=dtype) * cum_d * dpv_k
                cum_d = cum_d * d_k

                if k < m:
                    gamma, is_surr = _invoke_policy(policy_fn, k, w, a, v, r, mu, dev, dtype)
                    surr_active = alive & is_surr
                    cont_active = alive & (~is_surr)

                    if bool(surr_active.any().item()):
                        surr_cf = surrender_payoff(w, a, g_step, kappa)
                        pv = pv + surr_active.to(dtype=dtype) * cum_d * surr_cf
                        alive = alive & (~is_surr)
                        w = torch.where(alive, w, torch.zeros_like(w))
                        a = torch.where(alive, a, torch.zeros_like(a))

                    if bool(cont_active.any().item()):
                        w_cf = withdrawal_cashflow(gamma, g_step, kappa)
                        pv = pv + cont_active.to(dtype=dtype) * cum_d * w_cf
                        w = torch.where(cont_active, torch.clamp(w - gamma, min=0.0), w)
                        a = torch.where(cont_active, torch.clamp(a - gamma, min=0.0), a)
                else:
                    term_cf = terminal_payoff(w, a, g_step, kappa)
                    pv = pv + alive.to(dtype=dtype) * cum_d * term_cf

            pv_mat = pv.to(dtype=torch.float64).reshape(b_out, inner_paths)
            if antithetic:
                half = inner_paths // 2
                pair_mat = 0.5 * (pv_mat[:, :half] + pv_mat[:, half:])
                prices[start:end] = pair_mat.mean(dim=-1)
                std_errs[start:end] = (
                    pair_mat.std(dim=-1, unbiased=True) / math.sqrt(half)
                    if half > 1
                    else torch.zeros(b_out, dtype=torch.float64, device=dev)
                )
            else:
                prices[start:end] = pv_mat.mean(dim=-1)
                std_errs[start:end] = (
                    pv_mat.std(dim=-1, unbiased=True) / math.sqrt(inner_paths)
                    if inner_paths > 1
                    else torch.zeros(b_out, dtype=torch.float64, device=dev)
                )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0
        return {
            "prices": prices.cpu().numpy(),
            "std_errs": std_errs.cpu().numpy(),
            "n_outer": n_outer,
            "inner_paths": int(inner_paths),
            "elapsed_sec": float(elapsed),
        }

    @staticmethod
    @torch.no_grad()
    def compute_bump_greeks(
        policy_fn: PolicyFn,
        dim: int,
        contract: GMWBContract,
        params: BlackScholesParams | HestonHWParams,
        w0: float,
        a0: float,
        v0: float | None = None,
        r0: float | None = None,
        mu0: float | None = None,
        n_paths: int = 10_000,
        seed: int = 7777,
        dw: float = 0.02,
        dv: float = 0.005,
        dr: float = 0.002,
        substeps_per_year: int = 24,
        device: torch.device | str | None = None,
        mortality_params: MortalityParams | None = None,
        mortality_age_x0: float | None = None,
        batch_size: int = 20_000,
    ) -> dict[str, float]:
        """Compute CRN central-difference Greeks ``(price, delta, gamma, vega_v, rho)``."""
        t0 = time.perf_counter()
        dev = _resolve_device(device)
        if dim == 5 and mortality_params is None:
            mortality_params = MortalityParams()

        def _eval(
            w_val: float,
            p_override: BlackScholesParams | HestonHWParams = params,
            v_val: float | None = v0,
            r_val: float | None = r0,
        ) -> dict[str, Any]:
            return evaluate_policy_oos(
                policy_fn=policy_fn,
                dim=dim,
                contract=contract,
                params=p_override,
                mortality_params=mortality_params,
                n_paths=n_paths,
                substeps_per_year=substeps_per_year,
                seed=seed,
                device=dev,
                mortality_age_x0=mortality_age_x0,
                batch_size=batch_size,
                w0=w_val,
                a0=a0,
                v0=v_val,
                r0=r_val,
                mu0=mu0,
                antithetic=True,
            )

        base = _eval(w0)
        p0 = base["price"]

        # Wealth bumps (handle boundary near w0 = 0 cleanly)
        w_up = w0 + dw
        w_dn = max(0.0, w0 - dw)
        p_w_up = _eval(w_up)["price"]
        if w0 - dw >= 0.0:
            p_w_dn = _eval(w_dn)["price"]
            delta = (p_w_up - p_w_dn) / (w_up - w_dn)
            gamma = (p_w_up - 2.0 * p0 + p_w_dn) / (dw * dw)
        else:
            p_w_up2 = _eval(w0 + 2.0 * dw)["price"]
            delta = (p_w_up - p0) / dw
            gamma = (p_w_up2 - 2.0 * p_w_up + p0) / (dw * dw)

        # Variance (vega_v) and short-rate (rho) bumps
        if dim == 2:
            assert isinstance(params, BlackScholesParams)
            v_base = params.sigma * params.sigma
            v_up = v_base + dv
            v_dn = max(1e-8, v_base - dv)
            p_v_up = _eval(w0, replace(params, sigma=math.sqrt(v_up)))["price"]
            p_v_dn = _eval(w0, replace(params, sigma=math.sqrt(v_dn)))["price"]
            vega_v = (p_v_up - p_v_dn) / (v_up - v_dn)

            p_r_up = _eval(w0, replace(params, r=params.r + dr))["price"]
            p_r_dn = _eval(w0, replace(params, r=params.r - dr))["price"]
            rho = (p_r_up - p_r_dn) / (2.0 * dr)
        else:
            assert isinstance(params, HestonHWParams)
            v_base = float(params.v0 if v0 is None else v0)
            r_base = float(params.r0 if r0 is None else r0)
            v_up = v_base + dv
            v_dn = max(1e-6, v_base - dv)
            p_v_up = _eval(w0, params, v_val=v_up, r_val=r_base)["price"]
            p_v_dn = _eval(w0, params, v_val=v_dn, r_val=r_base)["price"]
            vega_v = (p_v_up - p_v_dn) / (v_up - v_dn)

            p_r_up = _eval(w0, params, v_val=v_base, r_val=r_base + dr)["price"]
            p_r_dn = _eval(w0, params, v_val=v_base, r_val=r_base - dr)["price"]
            rho = (p_r_up - p_r_dn) / (2.0 * dr)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0

        return {
            "price": float(p0),
            "std_err": float(base["std_err"]),
            "delta": float(delta),
            "gamma": float(gamma),
            "vega_v": float(vega_v),
            "rho": float(rho),
            "elapsed_sec": float(elapsed),
        }

    @staticmethod
    @torch.no_grad()
    def benchmark_runtime(
        policy_fn: PolicyFn,
        dim: int,
        contract: GMWBContract,
        params: BlackScholesParams | HestonHWParams,
        n_policies: int = 20,
        n_outer: int = 50,
        inner_paths: int = 2_000,
        target_policies: int = 10_000,
        target_outer: int = 1_000,
        device: torch.device | str | None = None,
        seed: int = 5555,
        mortality_params: MortalityParams | None = None,
        mortality_age_x0: float | None = None,
        substeps_per_year: int = 24,
        outer_batch_size: int = 25,
    ) -> dict[str, Any]:
        """Time a calibrated nested-MC workload and extrapolate to a full balance-sheet run."""
        dev = _resolve_device(device)
        rng = np.random.default_rng(int(seed))

        # Calibrated outer scenario shocks
        w_outer = rng.uniform(0.5, 2.0, size=n_outer).astype(np.float32)
        a_outer = rng.uniform(0.5, 1.0, size=n_outer).astype(np.float32)
        if dim >= 4:
            assert isinstance(params, HestonHWParams)
            v_outer = np.clip(rng.normal(params.v0, 0.015, size=n_outer), 0.005, 0.20).astype(np.float32)
            r_outer = np.clip(rng.normal(params.r0, 0.010, size=n_outer), -0.01, 0.08).astype(np.float32)
        else:
            v_outer = None
            r_outer = None
        if dim == 5:
            mp = mortality_params if mortality_params is not None else MortalityParams()
            mu_outer = np.clip(rng.normal(mp.mu0, 0.003, size=n_outer), 0.001, 0.04).astype(np.float32)
        else:
            mu_outer = None

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        price_accum = 0.0
        for p_idx in range(n_policies):
            # Vary initial benefit-base / wealth slightly per contract in the portfolio
            w_scale = float(rng.uniform(0.8, 1.2))
            res = NestedMCPricer.price_outer_scenarios(
                policy_fn=policy_fn,
                dim=dim,
                contract=contract,
                params=params,
                w_outer=w_outer * w_scale,
                a_outer=a_outer,
                v_outer=v_outer,
                r_outer=r_outer,
                mu_outer=mu_outer,
                mortality_params=mortality_params,
                inner_paths=inner_paths,
                substeps_per_year=substeps_per_year,
                seed=int(seed) + 101 * p_idx,
                device=dev,
                mortality_age_x0=mortality_age_x0,
                outer_batch_size=outer_batch_size,
                antithetic=True,
            )
            price_accum += float(np.mean(res["prices"]))

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0

        measured_valuations = int(n_policies * n_outer)
        throughput = measured_valuations / max(elapsed, 1e-12)
        target_valuations = int(target_policies * target_outer)
        extrapolated_target_sec = target_valuations / throughput

        return {
            "measured_elapsed_sec": float(elapsed),
            "measured_valuations": measured_valuations,
            "throughput_val_per_sec": float(throughput),
            "target_valuations": target_valuations,
            "extrapolated_target_sec": float(extrapolated_target_sec),
            "is_extrapolated": True,
            "n_policies": int(n_policies),
            "n_outer": int(n_outer),
            "inner_paths": int(inner_paths),
            "target_policies": int(target_policies),
            "target_outer": int(target_outer),
            "mean_price": float(price_accum / max(n_policies, 1)),
            "device": str(dev),
        }

"""Quantitative sensitivity, stochastic longevity bridge, and behavioral lapse analysis.

Provides Common-Random-Numbers (CRN) experiments on top of ``ControlRandomizedLSM``,
``evaluate_policy_oos``, and ``BackwardQVIPINN``:
    1. ``run_rho_vr_sensitivity``: variance-interest rate correlation ``rho_vr`` sweep with
       strict positive-definiteness validation of the 3x3 correlation matrix.
    2. ``run_mortality_longevity_bridge``: exact age-calibrated bridge between 4D
       deterministic Gompertz mortality and 5D CIR stochastic mortality using cross-dimension
       CRN Brownian drivers.
    3. ``run_behavioral_lapse_spectrum``: valuation across four policyholder rationality
       regimes (static guaranteed, naive ITM/OTM lapse rule, bounded-rationality quantal
       response logit, and 100% rational HJB-QVI optimal control).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import inspect
from typing import Any

import numpy as np
import torch

from pinnsurance.solvers.lsm import (
    ControlRandomizedLSM,
    PolicyFn,
    evaluate_policy_oos,
    static_guaranteed_policy_fn,
)
from pinnsurance.specs import (
    BlackScholesParams,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    build_candidate_withdrawals,
    get_device,
    gompertz_mortality,
    surrender_payoff,
    withdrawal_cashflow,
)


def _resolve_device(
    device: torch.device | str | None,
    fallback_device: torch.device | str | None = None,
) -> torch.device:
    if device is not None:
        return torch.device(device)
    if fallback_device is not None:
        return torch.device(fallback_device)
    return get_device()


def _validate_pd_correlation(hhw: HestonHWParams) -> float:
    """Validate that the 3x3 (W_S, W_v, W_r) correlation matrix is strictly positive definite."""
    corr = hhw.correlation_matrix()
    if corr.shape != (3, 3) or not np.all(np.isfinite(corr)):
        raise ValueError(f"Invalid correlation matrix for rho_vr={hhw.rho_vr}: {corr}")
    eigs = np.linalg.eigvalsh(corr)
    min_eig = float(np.min(eigs))
    if min_eig <= 1e-12:
        raise ValueError(
            f"Correlation matrix is not strictly positive definite for rho_vr={hhw.rho_vr} "
            f"(rho_sv={hhw.rho_sv}, rho_sr={hhw.rho_sr}): min_eig={min_eig:.6e}"
        )
    return min_eig


def run_rho_vr_sensitivity(
    rho_vr_values: Sequence[float] = (-0.25, 0.0, 0.25),
    contract: GMWBContract | None = None,
    base_hhw: HestonHWParams | None = None,
    n_reg: int = 25_000,
    n_oos: int = 40_000,
    substeps_per_year: int = 24,
    seed: int = 6100,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Run CRN sensitivity sweep over variance-rate correlation ``rho_vr`` in 4D Heston+HW."""
    c = contract if contract is not None else GMWBContract()
    hhw_base = base_hhw if base_hhw is not None else HestonHWParams()
    dev = _resolve_device(device)
    antithetic = int(n_oos) >= 2 and (int(n_oos) % 2 == 0)
    oos_seed = int(seed) + 500_000

    rho_list = [float(r) for r in rho_vr_values]
    hhw_configs: list[tuple[float, HestonHWParams, float]] = []
    for rho_val in rho_list:
        hhw_cur = replace(hhw_base, rho_vr=rho_val)
        min_eig = _validate_pd_correlation(hhw_cur)
        hhw_configs.append((rho_val, hhw_cur, min_eig))

    static_fn = static_guaranteed_policy_fn(c)
    results: list[dict[str, Any]] = []

    for rho_val, hhw_cur, min_eig in hhw_configs:
        lsm = ControlRandomizedLSM(
            dim=4,
            contract=c,
            params=hhw_cur,
            device=dev,
            mortality_age_x0=hhw_cur.mortality_age_x0,
        )
        lsm.fit(
            n_reg=int(n_reg),
            substeps_per_year=int(substeps_per_year),
            seed=int(seed),
        )
        lsm_reg_price = float(lsm.price_at_inception_regression())

        oos_opt = evaluate_policy_oos(
            policy_fn=lsm.policy_fn,
            dim=4,
            contract=c,
            params=hhw_cur,
            n_paths=int(n_oos),
            substeps_per_year=int(substeps_per_year),
            seed=oos_seed,
            device=dev,
            mortality_age_x0=hhw_cur.mortality_age_x0,
            antithetic=antithetic,
        )
        oos_stat = evaluate_policy_oos(
            policy_fn=static_fn,
            dim=4,
            contract=c,
            params=hhw_cur,
            n_paths=int(n_oos),
            substeps_per_year=int(substeps_per_year),
            seed=oos_seed,
            device=dev,
            mortality_age_x0=hhw_cur.mortality_age_x0,
            antithetic=antithetic,
        )

        oos_price = float(oos_opt["price"])
        oos_se = float(oos_opt["std_err"])
        static_price = float(oos_stat["price"])
        static_se = float(oos_stat["std_err"])

        results.append(
            {
                "rho_vr": float(rho_val),
                "min_eig": float(min_eig),
                "lsm_reg_price": lsm_reg_price,
                "oos_price": oos_price,
                "oos_se": oos_se,
                "static_price": static_price,
                "static_se": static_se,
                "optimal_gain_bps": float(1e4 * (oos_price - static_price)),
                "regime_fractions": dict(oos_opt["regime_fractions"]),
            }
        )

    return {
        "rho_vr_values": rho_list,
        "n_reg": int(n_reg),
        "n_oos": int(n_oos),
        "seed": int(seed),
        "results": results,
    }


def run_mortality_longevity_bridge(
    contract: GMWBContract | None = None,
    base_hhw: HestonHWParams | None = None,
    age_x0: float = 65.0,
    sigma_mu_values: Sequence[float] = (0.0, 0.02, 0.04),
    n_reg: int = 25_000,
    n_oos: int = 40_000,
    substeps_per_year: int = 24,
    seed: int = 6200,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Compare 4D deterministic Gompertz vs 5D CIR stochastic mortality on CRN Brownian paths."""
    c = contract if contract is not None else GMWBContract()
    hhw_base = base_hhw if base_hhw is not None else HestonHWParams()
    dev = _resolve_device(device)
    antithetic = int(n_oos) >= 2 and (int(n_oos) % 2 == 0)
    oos_seed = int(seed) + 500_000

    x0 = float(age_x0)
    mu_init = float(gompertz_mortality(0.0, x0))
    sig_list = [float(s) for s in sigma_mu_values]
    if any(s < 0.0 for s in sig_list):
        raise ValueError(f"sigma_mu_values must be non-negative, got {sig_list}")

    _validate_pd_correlation(hhw_base)
    static_fn = static_guaranteed_policy_fn(c)

    # 4D deterministic Gompertz baseline (exact cross-dimension CRN anchor)
    hhw_det = replace(hhw_base, mortality_age_x0=x0)
    lsm_det = ControlRandomizedLSM(
        dim=4,
        contract=c,
        params=hhw_det,
        device=dev,
        mortality_age_x0=x0,
    )
    lsm_det.fit(
        n_reg=int(n_reg),
        substeps_per_year=int(substeps_per_year),
        seed=int(seed),
    )
    det_reg_price = float(lsm_det.price_at_inception_regression())
    det_opt = evaluate_policy_oos(
        policy_fn=lsm_det.policy_fn,
        dim=4,
        contract=c,
        params=hhw_det,
        n_paths=int(n_oos),
        substeps_per_year=int(substeps_per_year),
        seed=oos_seed,
        device=dev,
        mortality_age_x0=x0,
        antithetic=antithetic,
    )
    det_stat = evaluate_policy_oos(
        policy_fn=static_fn,
        dim=4,
        contract=c,
        params=hhw_det,
        n_paths=int(n_oos),
        substeps_per_year=int(substeps_per_year),
        seed=oos_seed,
        device=dev,
        mortality_age_x0=x0,
        antithetic=antithetic,
    )
    det_oos_price = float(det_opt["price"])
    det_oos_se = float(det_opt["std_err"])
    det_static_price = float(det_stat["price"])
    det_static_se = float(det_stat["std_err"])

    hhw_5d = replace(hhw_base, mortality_age_x0=None)
    results: list[dict[str, Any]] = []

    for sig in sig_list:
        if abs(sig) <= 1e-12:
            results.append(
                {
                    "sigma_mu": 0.0,
                    "dim": 4,
                    "feller_satisfied": True,
                    "lsm_reg_price": det_reg_price,
                    "oos_price": det_oos_price,
                    "oos_se": det_oos_se,
                    "static_price": det_static_price,
                    "static_se": det_static_se,
                    "optimal_gain_bps": float(1e4 * (det_oos_price - det_static_price)),
                    "longevity_vol_premium_bps": 0.0,
                    "static_longevity_vol_premium_bps": 0.0,
                    "regime_fractions": dict(det_opt["regime_fractions"]),
                }
            )
            continue

        mort_params = MortalityParams(
            age_x0=x0,
            mu0=mu_init,
            mu_bar0=mu_init,
            sigma_mu=sig,
        )
        lsm_5d = ControlRandomizedLSM(
            dim=5,
            contract=c,
            params=hhw_5d,
            mortality_params=mort_params,
            device=dev,
        )
        lsm_5d.fit(
            n_reg=int(n_reg),
            substeps_per_year=int(substeps_per_year),
            seed=int(seed),
        )
        reg_price = float(lsm_5d.price_at_inception_regression())

        oos_opt = evaluate_policy_oos(
            policy_fn=lsm_5d.policy_fn,
            dim=5,
            contract=c,
            params=hhw_5d,
            mortality_params=mort_params,
            n_paths=int(n_oos),
            substeps_per_year=int(substeps_per_year),
            seed=oos_seed,
            device=dev,
            antithetic=antithetic,
        )
        oos_stat = evaluate_policy_oos(
            policy_fn=static_fn,
            dim=5,
            contract=c,
            params=hhw_5d,
            mortality_params=mort_params,
            n_paths=int(n_oos),
            substeps_per_year=int(substeps_per_year),
            seed=oos_seed,
            device=dev,
            antithetic=antithetic,
        )

        oos_price = float(oos_opt["price"])
        oos_se = float(oos_opt["std_err"])
        static_price = float(oos_stat["price"])
        static_se = float(oos_stat["std_err"])

        results.append(
            {
                "sigma_mu": float(sig),
                "dim": 5,
                "feller_satisfied": bool(mort_params.feller_satisfied()),
                "lsm_reg_price": reg_price,
                "oos_price": oos_price,
                "oos_se": oos_se,
                "static_price": static_price,
                "static_se": static_se,
                "optimal_gain_bps": float(1e4 * (oos_price - static_price)),
                "longevity_vol_premium_bps": float(1e4 * (oos_price - det_oos_price)),
                "static_longevity_vol_premium_bps": float(
                    1e4 * (static_price - det_static_price)
                ),
                "regime_fractions": dict(oos_opt["regime_fractions"]),
            }
        )

    return {
        "age_x0": x0,
        "mu_init": mu_init,
        "sigma_mu_values": sig_list,
        "det_oos_price": det_oos_price,
        "det_oos_se": det_oos_se,
        "det_static_price": det_static_price,
        "det_static_se": det_static_se,
        "n_reg": int(n_reg),
        "n_oos": int(n_oos),
        "seed": int(seed),
        "results": results,
    }


def _make_naive_lapse_policy_fn(contract: GMWBContract) -> PolicyFn:
    """Withdraw min(G, a) unless w > 1.5 * a and w > 1e-6, in which case surrender in full."""
    g_step = float(contract.g_step)

    def _policy(
        k: int,
        w: np.ndarray | torch.Tensor,
        a: np.ndarray | torch.Tensor,
        v: np.ndarray | torch.Tensor | None = None,
        r: np.ndarray | torch.Tensor | None = None,
        mu: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
        del k, v, r, mu
        if isinstance(w, torch.Tensor) or isinstance(a, torch.Tensor):
            ref = w if isinstance(w, torch.Tensor) else a
            assert isinstance(ref, torch.Tensor)
            w_t = torch.as_tensor(w, dtype=ref.dtype, device=ref.device)
            a_t = torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
            is_surr = (w_t > 1.5 * a_t) & (w_t > 1e-6)
            guar = torch.clamp(a_t, min=0.0, max=g_step)
            gamma = torch.where(is_surr, torch.zeros_like(guar), guar)
            return gamma, is_surr

        w_np = np.asarray(w, dtype=np.float64)
        a_np = np.asarray(a, dtype=np.float64)
        is_surr_np = (w_np > 1.5 * a_np) & (w_np > 1e-6)
        guar_np = np.clip(a_np, 0.0, g_step)
        gamma_np = np.where(is_surr_np, 0.0, guar_np)
        return gamma_np, is_surr_np

    return _policy


def _build_post_anniversary_evaluator(
    pinn_model: Any,
    contract: GMWBContract,
    chunk_size: int = 32_768,
):
    """Build a unified chunked post-anniversary V(t_k^+, w, a, v, r, mu) evaluator."""
    eval_fn = pinn_model.eval_value
    sig = inspect.signature(eval_fn)
    params_map = sig.parameters
    param_names = [
        name
        for name, p in params_map.items()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params_map.values()
    )
    has_side = "side" in params_map
    accepts_factors = has_var_kw or ("v" in params_map)
    has_mu = has_var_kw or ("mu" in params_map)
    uses_period_k = len(param_names) > 0 and param_names[0] == "k"

    @torch.no_grad()
    def _eval_post(
        k: int,
        w_post: torch.Tensor,
        a_post: torch.Tensor,
        v_post: torch.Tensor | None,
        r_post: torch.Tensor | None,
        mu_post: torch.Tensor | None,
    ) -> torch.Tensor:
        t_k = float(k * contract.dt)
        n_total = w_post.shape[0]
        chunks: list[torch.Tensor] = []

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            wc = w_post[start:end]
            ac = a_post[start:end]
            vc = v_post[start:end] if v_post is not None else None
            rc = r_post[start:end] if r_post is not None else None
            mc = mu_post[start:end] if mu_post is not None else None

            if has_side and accepts_factors:
                if has_mu:
                    raw = eval_fn(t_k, wc, ac, v=vc, r=rc, mu=mc, side="plus")
                else:
                    raw = eval_fn(t_k, wc, ac, v=vc, r=rc, side="plus")
            elif has_side:
                raw = eval_fn(t_k, wc, ac, side="plus")
            elif uses_period_k and accepts_factors:
                raw = eval_fn(k, wc, ac, v=vc, r=rc, mu=mc)
            elif accepts_factors:
                raw = eval_fn(t_k, wc, ac, v=vc, r=rc, mu=mc)
            else:
                raw = eval_fn(t_k, wc, ac)

            val = torch.as_tensor(raw, dtype=w_post.dtype, device=w_post.device).reshape(-1)
            chunks.append(val)

        out = torch.cat(chunks, dim=0)
        exhausted = (w_post <= 1e-7) & (a_post <= 1e-7)
        return torch.where(exhausted, torch.zeros_like(out), out)

    return _eval_post


def _make_behavioral_logit_policy_fn(
    pinn_model: Any,
    contract: GMWBContract,
    logit_temperature: float,
    n_gamma: int,
    seed: int,
) -> PolicyFn:
    """Build bounded-rationality quantal response (softmax) policy over Bellman Q-values."""
    temp = float(logit_temperature)
    if temp <= 0.0:
        raise ValueError(f"logit_temperature must be > 0, got {temp}")
    if n_gamma < 4:
        raise ValueError(f"n_gamma must be >= 4, got {n_gamma}")

    g_step = float(contract.g_step)
    kappa = float(contract.surrender_penalty)
    eval_post = _build_post_anniversary_evaluator(pinn_model, contract)
    call_counts: dict[int, int] = {}

    @torch.no_grad()
    def _policy(
        k: int,
        w: np.ndarray | torch.Tensor,
        a: np.ndarray | torch.Tensor,
        v: np.ndarray | torch.Tensor | None = None,
        r: np.ndarray | torch.Tensor | None = None,
        mu: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ref_dev = w.device if isinstance(w, torch.Tensor) else torch.device("cpu")
        ref_dt = w.dtype if isinstance(w, torch.Tensor) else torch.float32

        w_t = torch.as_tensor(w, dtype=ref_dt, device=ref_dev).reshape(-1)
        a_t = torch.as_tensor(a, dtype=ref_dt, device=ref_dev).reshape(-1)
        v_t = torch.as_tensor(v, dtype=ref_dt, device=ref_dev).reshape(-1) if v is not None else None
        r_t = torch.as_tensor(r, dtype=ref_dt, device=ref_dev).reshape(-1) if r is not None else None
        mu_t = (
            torch.as_tensor(mu, dtype=ref_dt, device=ref_dev).reshape(-1)
            if mu is not None
            else None
        )

        w_c = torch.clamp(w_t, min=0.0)
        a_c = torch.clamp(a_t, min=0.0)
        bsz = w_c.shape[0]

        gammas = build_candidate_withdrawals(w_c, a_c, g_step, n_grid=n_gamma)
        assert isinstance(gammas, torch.Tensor)
        w_post = torch.clamp(w_c[:, None] - gammas, min=0.0).reshape(-1)
        a_post = torch.clamp(a_c[:, None] - gammas, min=0.0).reshape(-1)
        v_post = v_t.repeat_interleave(n_gamma) if v_t is not None else None
        r_post = r_t.repeat_interleave(n_gamma) if r_t is not None else None
        mu_post = mu_t.repeat_interleave(n_gamma) if mu_t is not None else None

        v_cont = eval_post(int(k), w_post, a_post, v_post, r_post, mu_post).reshape(bsz, n_gamma)
        cf = withdrawal_cashflow(gammas, g_step, kappa)
        assert isinstance(cf, torch.Tensor)
        q_withdraw = cf + v_cont

        q_surr = surrender_payoff(w_c, a_c, g_step, kappa)
        assert isinstance(q_surr, torch.Tensor)
        q_surr_64 = torch.where(
            w_c > 1e-6,
            q_surr.to(torch.float64),
            torch.full_like(q_surr, float("-inf"), dtype=torch.float64),
        )

        q_all = torch.cat([q_withdraw.to(torch.float64), q_surr_64.unsqueeze(-1)], dim=-1)
        logits = q_all / temp
        logits = logits - logits.max(dim=-1, keepdim=True).values
        probs = torch.softmax(logits, dim=-1)

        # Deterministic per-anniversary (and per-batch) seeded Generator
        batch_call = call_counts.get(int(k), 0)
        call_counts[int(k)] = batch_call + 1
        gen = torch.Generator(device=ref_dev)
        gen.manual_seed(int(seed) + int(k) + 1_000_003 * batch_call)

        u = torch.rand((bsz, 1), dtype=torch.float64, device=ref_dev, generator=gen)
        cdf = torch.cumsum(probs, dim=-1)
        cdf[:, -1] = 1.0
        choice = torch.searchsorted(cdf, u, right=False).squeeze(-1).clamp(min=0, max=n_gamma)

        is_surr = (choice == n_gamma) & (w_c > 1e-6)
        cand_idx = choice.clamp(max=n_gamma - 1)
        gamma_sel = gammas.gather(1, cand_idx.unsqueeze(-1)).squeeze(-1)
        gamma_out = torch.where(is_surr, torch.zeros_like(gamma_sel), gamma_sel)
        return gamma_out, is_surr

    return _policy


def _wrap_optimal_policy_fn(pinn_model: Any, n_gamma: int) -> PolicyFn:
    """Wrap pinn_model.policy_fn, passing n_gamma if supported by its signature."""
    raw_policy = pinn_model.policy_fn
    sig = inspect.signature(raw_policy)
    if "n_gamma" in sig.parameters:
        return lambda k, w, a, v=None, r=None, mu=None: raw_policy(
            k, w, a, v=v, r=r, mu=mu, n_gamma=n_gamma
        )
    return raw_policy


def run_behavioral_lapse_spectrum(
    pinn_model: Any,
    dim: int = 4,
    contract: GMWBContract | None = None,
    params: BlackScholesParams | HestonHWParams | None = None,
    mortality_params: MortalityParams | None = None,
    n_paths: int = 30_000,
    substeps_per_year: int = 24,
    logit_temperature: float = 0.02,
    n_gamma: int = 41,
    seed: int = 6300,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate 4 policyholder behavior models on identical CRN paths via OOS Monte Carlo."""
    if dim not in (2, 4, 5):
        raise ValueError(f"Unsupported dim={dim}; expected one of (2, 4, 5).")

    c = (
        contract
        if contract is not None
        else (getattr(pinn_model, "contract", None) or GMWBContract())
    )
    if params is None:
        model_params = getattr(pinn_model, "market_params", None) or getattr(
            pinn_model, "params", None
        )
        if dim == 2:
            mkt_params: BlackScholesParams | HestonHWParams = (
                model_params
                if isinstance(model_params, BlackScholesParams)
                else BlackScholesParams()
            )
        else:
            mkt_params = (
                model_params if isinstance(model_params, HestonHWParams) else HestonHWParams()
            )
    else:
        mkt_params = params

    if dim == 5:
        mort_p: MortalityParams | None = (
            mortality_params
            if mortality_params is not None
            else (getattr(pinn_model, "mortality_params", None) or MortalityParams())
        )
    else:
        mort_p = None

    model_dev = getattr(pinn_model, "device", None)
    dev = _resolve_device(device, fallback_device=model_dev)
    antithetic = int(n_paths) >= 2 and (int(n_paths) % 2 == 0)
    mort_age_x0 = (
        mkt_params.mortality_age_x0
        if (dim == 4 and isinstance(mkt_params, HestonHWParams))
        else getattr(pinn_model, "mortality_age_x0", None)
    )

    policy_map: dict[str, PolicyFn] = {
        "static_guaranteed": static_guaranteed_policy_fn(c),
        "naive_lapse": _make_naive_lapse_policy_fn(c),
        "behavioral_logit": _make_behavioral_logit_policy_fn(
            pinn_model=pinn_model,
            contract=c,
            logit_temperature=float(logit_temperature),
            n_gamma=int(n_gamma),
            seed=int(seed),
        ),
        "optimal_qvi": _wrap_optimal_policy_fn(pinn_model, n_gamma=int(n_gamma)),
    }

    policies_out: dict[str, dict[str, Any]] = {}
    for name, fn in policy_map.items():
        res = evaluate_policy_oos(
            policy_fn=fn,
            dim=int(dim),
            contract=c,
            params=mkt_params,
            mortality_params=mort_p,
            n_paths=int(n_paths),
            substeps_per_year=int(substeps_per_year),
            seed=int(seed),
            device=dev,
            mortality_age_x0=mort_age_x0,
            antithetic=antithetic,
        )
        policies_out[name] = {
            "price": float(res["price"]),
            "std_err": float(res["std_err"]),
            "regime_fractions": dict(res["regime_fractions"]),
        }

    p_static = policies_out["static_guaranteed"]["price"]
    p_logit = policies_out["behavioral_logit"]["price"]
    p_opt = policies_out["optimal_qvi"]["price"]

    return {
        "dim": int(dim),
        "n_paths": int(n_paths),
        "logit_temperature": float(logit_temperature),
        "policies": policies_out,
        "cost_of_rationality_bps": float(1e4 * (p_opt - p_static)),
        "rational_vs_logit_bps": float(1e4 * (p_opt - p_logit)),
    }


__all__ = [
    "run_behavioral_lapse_spectrum",
    "run_mortality_longevity_bridge",
    "run_rho_vr_sensitivity",
]

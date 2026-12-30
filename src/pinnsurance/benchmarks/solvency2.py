"""Solvency II 1-year balance-sheet stress test and PINO vs Nested MC benchmark.

Shared PINO Portfolio-Scenario Valuation Contract
=================================================
``pino_model.price_portfolio_scenarios`` must satisfy the following duck-typed API:

Signature:
    ``pino_model.price_portfolio_scenarios(policies, scenarios, batch_size=100_000, compute_greeks=False, use_amp=False)``

Input ``policies: dict[str, np.ndarray]`` (length ``N_p`` heterogeneous VA contracts):
    - ``"w0"``: float64 array ``(N_p,)`` — normalized wealth ``W_0 / A_0`` in ``[0.6, 1.8]``.
    - ``"a0"``: float64 array ``(N_p,)`` — normalized benefit base ``A_0_norm`` in ``[0.6, 1.0]``.
    - ``"psi"``: float64 array ``(N_p, 5)`` — physical parameters in exact
      :class:`pinnsurance.specs.PINOParamRanges` order ``(alpha, g, kappa, x0, rho_sv)``.
    - ``"alpha"``, ``"g"``, ``"kappa"``, ``"x0"``, ``"rho_sv"``: float64 arrays ``(N_p,)``
      matching columns ``0..4`` of ``"psi"``.
    - ``"notional"``: float64 array ``(N_p,)`` — contract dollar scale ``A_0`` (default 100.0).
    - ``"a0_dollars"``: float64 array ``(N_p,)`` — ``notional * a0``.

Input ``scenarios: dict[str, np.ndarray]`` (length ``N_s`` outer stress scenarios):
    - ``"s_mult"``: float64 array ``(N_s,)`` — multiplicative equity shock so shocked
      wealth for scenario ``s`` and policy ``p`` is ``w_sp = policies["w0"][p] * scenarios["s_mult"][s]``.
    - ``"v"``: float64 array ``(N_s,)`` — shocked variance clipped to ``[bounds.v_min, bounds.v_max]``.
    - ``"r"``: float64 array ``(N_s,)`` — shocked short rate clipped to ``[bounds.r_min, bounds.r_max]``.
    - ``"dw_shock"``, ``"dv_shock"``, ``"dr_shock"``: float64 arrays ``(N_s,)`` for diagnostics.

Valuation convention:
    Instantaneous 1-year Solvency II balance-sheet stress evaluated at ``t = 0.0``
    (preserving the full 10-year horizon and benefit base ``a0`` across all policies).

Output:
    Either a ``dict`` with key ``"prices"`` (and optional ``"delta"``, ``"gamma"``,
    ``"vega_v"``, ``"rho"`` when ``compute_greeks=True``), or a raw array/tensor of
    prices. Canonical matrix shape is ``(N_s, N_p)``; ``(N_p, N_s)`` (when ``N_s != N_p``)
    and flat scenario-major ``(N_s * N_p,)`` outputs are also accepted cleanly.
"""

from __future__ import annotations

import inspect
from copy import deepcopy
from dataclasses import replace
import math
import time
from typing import Any

import numpy as np
import torch

from pinnsurance.models.pino import (
    REGIME_EXCESS,
    REGIME_GUARANTEED,
    REGIME_HOLD,
    REGIME_SURRENDER,
    apply_impulse_operator_pino,
)
from pinnsurance.sim.paths import simulate_paths
from pinnsurance.solvers.lsm import PolicyFn
from pinnsurance.solvers.nested_mc import NestedMCPricer
from pinnsurance.specs import (
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    PINOParamRanges,
    get_device,
    gompertz_mortality,
    terminal_payoff,
)


def _sync_if_cuda(device: torch.device | str | None) -> None:
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(dev)
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def _to_numpy_2d(
    value: np.ndarray | torch.Tensor,
    n_scenarios: int,
    n_policies: int,
) -> np.ndarray:
    """Convert array/tensor to float64 matrix of canonical shape ``(n_scenarios, n_policies)``."""
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(value, dtype=np.float64)

    if arr.ndim == 2:
        if arr.shape == (n_scenarios, n_policies):
            return arr
        if arr.shape == (n_policies, n_scenarios):
            return arr.T
    elif arr.ndim == 1 and arr.size == n_scenarios * n_policies:
        return arr.reshape(n_scenarios, n_policies)

    raise ValueError(
        f"Expected price/Greek array of shape ({n_scenarios}, {n_policies}) or "
        f"({n_policies}, {n_scenarios}), got shape {arr.shape}."
    )


def _extract_pino_output(
    raw_output: Any,
    n_scenarios: int,
    n_policies: int,
) -> dict[str, np.ndarray]:
    """Normalize dict or raw-array output from ``pino_model.price_portfolio_scenarios``."""
    if isinstance(raw_output, dict):
        if "prices" not in raw_output:
            raise KeyError("PINO output dictionary must contain key 'prices'.")
        out: dict[str, np.ndarray] = {
            "prices": _to_numpy_2d(raw_output["prices"], n_scenarios, n_policies)
        }
        for key in ("delta", "gamma", "vega_v", "rho"):
            if key in raw_output and raw_output[key] is not None:
                out[key] = _to_numpy_2d(raw_output[key], n_scenarios, n_policies)
        return out

    return {"prices": _to_numpy_2d(raw_output, n_scenarios, n_policies)}


def _slice_scenarios(scenarios: dict[str, np.ndarray], count: int) -> dict[str, np.ndarray]:
    return {k: v[:count] for k, v in scenarios.items()}


def generate_portfolio(
    n_policies: int = 10_000,
    seed: int = 2026,
    ranges: PINOParamRanges | None = None,
    bounds: DomainBounds | None = None,
    notional_per_policy: float = 100.0,
    fixed_rho_sv: float | None = None,
) -> dict[str, np.ndarray]:
    """Generate ``n_policies`` heterogeneous Variable Annuity GMWB contracts.

    All contract/market parameters ``psi = (alpha, g, kappa, x0, rho_sv)`` lie strictly
    inside ``ranges`` (default :class:`PINOParamRanges`); normalized initial wealth ``w0``
    is sampled realistically around 1.0 in ``[0.6, 1.8]`` and benefit base ``a0`` in
    ``[0.6, 1.0]``. When ``fixed_rho_sv`` is given, every policy shares that market
    spot-variance correlation for consistency with portfolio stress scenarios.
    """
    n_p = int(n_policies)
    if n_p < 1:
        raise ValueError(f"n_policies must be >= 1, got {n_policies}.")

    r_spec = ranges if ranges is not None else PINOParamRanges()
    b_spec = bounds if bounds is not None else DomainBounds()
    rng = np.random.default_rng(int(seed))

    psi = r_spec.sample_uniform(n_p, rng=rng).astype(np.float64)
    if fixed_rho_sv is not None:
        psi[:, 4] = float(fixed_rho_sv)

    w_lo = max(0.6, float(b_spec.w_min))
    w_hi = min(1.8, float(b_spec.w_max))
    w0 = np.clip(rng.lognormal(mean=0.0, sigma=0.25, size=n_p), w_lo, w_hi).astype(np.float64)

    a_lo = max(0.6, float(b_spec.a_min))
    a_hi = min(1.0, float(b_spec.a_max))
    a0 = np.clip(rng.uniform(a_lo, a_hi, size=n_p), a_lo, a_hi).astype(np.float64)

    notional = np.full(n_p, float(notional_per_policy), dtype=np.float64)

    return {
        "w0": w0,
        "a0": a0,
        "psi": psi,
        "alpha": psi[:, 0].copy(),
        "g": psi[:, 1].copy(),
        "kappa": psi[:, 2].copy(),
        "x0": psi[:, 3].copy(),
        "rho_sv": psi[:, 4].copy(),
        "notional": notional,
        "a0_dollars": (notional * a0).astype(np.float64),
    }


def generate_solvency2_scenarios(
    n_scenarios: int = 1_000,
    hhw_params: HestonHWParams | None = None,
    seed: int = 2027,
    bounds: DomainBounds | None = None,
    equity_vol: float = 0.22,
    t_df: float = 10.0,
) -> dict[str, np.ndarray]:
    """Generate correlated 1-year Solvency II outer economic stress scenarios.

    Uses a unit-variance multivariate Student-t copula (``df = t_df``) with the exact
    3x3 correlation matrix of ``hhw_params`` so that severe equity crashes naturally
    co-occur with variance spikes (``rho_sv < 0``) and lower short rates (``rho_sr > 0``).
    Variance ``v`` and short rate ``r`` are clipped to ``bounds``.
    """
    n_s = int(n_scenarios)
    if n_s < 1:
        raise ValueError(f"n_scenarios must be >= 1, got {n_scenarios}.")

    hhw = hhw_params if hhw_params is not None else HestonHWParams()
    b_spec = bounds if bounds is not None else DomainBounds()
    rng = np.random.default_rng(int(seed))

    chol = np.linalg.cholesky(hhw.correlation_matrix())
    z_gauss = rng.standard_normal((n_s, 3)) @ chol.T

    if t_df > 2.0:
        # Unit-variance multivariate Student-t scaling preserves linear correlation matrix
        chi2 = rng.chisquare(float(t_df), size=n_s)
        t_scale = np.sqrt((float(t_df) - 2.0) / chi2)[:, None]
        z_corr = z_gauss * t_scale
    else:
        z_corr = z_gauss

    return _scenarios_from_shocks(z_corr, hhw, b_spec, equity_vol)


def _scenarios_from_shocks(
    z_corr: np.ndarray, hhw: HestonHWParams, b_spec: DomainBounds, equity_vol: float
) -> dict[str, np.ndarray]:
    z_s = z_corr[:, 0]
    z_v = z_corr[:, 1]
    z_r = z_corr[:, 2]

    # Equity 1-year multiplicative shock (~22% vol with fat tail covering ~0.45x..1.8x)
    sig_eq = float(equity_vol)
    log_s_mult = -0.5 * sig_eq * sig_eq + sig_eq * z_s
    s_mult = np.clip(np.exp(log_s_mult), 0.35, 2.20).astype(np.float64)

    # Variance 1-year log-shock negatively correlated with equity, clipped to [v_min, v_max]
    sig_v_1y = 0.55
    v_raw = float(hhw.v0) * np.exp(-0.5 * sig_v_1y * sig_v_1y + sig_v_1y * z_v)
    v_scn = np.clip(v_raw, float(b_spec.v_min), float(b_spec.v_max)).astype(np.float64)

    # Short-rate 1-year shock mildly positively correlated with equity, clipped to [r_min, r_max]
    if abs(hhw.kappa_r) > 1e-12:
        hw_std_1y = float(hhw.sigma_r) * math.sqrt(
            -math.expm1(-2.0 * float(hhw.kappa_r)) / (2.0 * float(hhw.kappa_r))
        )
    else:
        hw_std_1y = float(hhw.sigma_r)
    sig_r_1y = max(0.015, hw_std_1y)
    r_scn = np.clip(float(hhw.r0) + sig_r_1y * z_r, float(b_spec.r_min), float(b_spec.r_max)).astype(
        np.float64
    )

    return {
        "s_mult": s_mult,
        "v": v_scn,
        "r": r_scn,
        "dw_shock": np.log(s_mult).astype(np.float64),
        "dv_shock": (v_scn - float(hhw.v0)).astype(np.float64),
        "dr_shock": (r_scn - float(hhw.r0)).astype(np.float64),
    }


def _sobol_shocks(
    n: int, hhw: HestonHWParams, seed: int, t_df: float, mu: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.special import ndtri
    from scipy.stats import chi2

    engine = torch.quasirandom.SobolEngine(dimension=4, scramble=True, seed=seed)
    u = engine.draw(n, dtype=torch.float64).numpy()
    # Protect inverse transforms from endpoints on the finite Sobol grid.
    np.clip(u, 2.0**-31, 1.0 - 2.0**-31, out=u)
    eps = ndtri(u[:, :3]) + mu
    weights = np.exp(0.5 * (mu @ mu) - eps @ mu)
    shocks = eps @ np.linalg.cholesky(hhw.correlation_matrix()).T
    if t_df > 2.0:
        shocks *= np.sqrt((t_df - 2.0) / chi2.ppf(u[:, 3], t_df))[:, None]
    return shocks, weights


def generate_solvency2_scenarios_qmc(
    n_scenarios: int = 1_000,
    hhw_params: HestonHWParams | None = None,
    seed: int = 2027,
    bounds: DomainBounds | None = None,
    equity_vol: float = 0.22,
    t_df: float = 10.0,
    n_replicates: int = 1,
) -> dict[str, np.ndarray]:
    """Return flat arrays of n_scenarios split into equal independent scrambles.

    Reshape each field to (n_replicates, -1) for replicate means. Prefer a
    power of two per scramble. Like the MC generator, t_df <= 2 selects Gaussian.
    """
    if n_replicates < 1 or n_scenarios < 1 or n_scenarios % n_replicates:
        raise ValueError("n_scenarios must be a positive multiple of n_replicates")
    hhw = hhw_params or HestonHWParams()
    shocks = np.concatenate([
        _sobol_shocks(n_scenarios // n_replicates, hhw, seed + i, t_df, np.zeros(3))[0]
        for i in range(n_replicates)
    ])
    return _scenarios_from_shocks(shocks, hhw, bounds or DomainBounds(), equity_vol)


def _bootstrap_indices(
    n_scenarios: int, n_bootstrap: int, seed: int, antithetic: bool = False
) -> np.ndarray:
    """Resampling indices of shape ``(n_bootstrap, n_scenarios)``.

    With ``antithetic=True`` and even ``n_scenarios``, resample the independent units, which are
    the pairs ``(i, i + n_scenarios // 2)`` of the simulator's ``[Z, -Z]`` layout.
    """
    rng = np.random.default_rng(int(seed))
    if antithetic and n_scenarios % 2 == 0:
        half = n_scenarios // 2
        pairs = rng.integers(0, half, size=(int(n_bootstrap), half))
        return np.concatenate([pairs, pairs + half], axis=1)
    return rng.integers(0, n_scenarios, size=(int(n_bootstrap), n_scenarios))


def compute_scr_metrics(
    scenario_nav: np.ndarray,
    base_nav: float,
    base_fund_aum: float | None = None,
    n_bootstrap: int = 500,
    seed: int = 2028,
    antithetic: bool = False,
) -> dict[str, float | int]:
    """Compute Solvency II Solvency Capital Requirement (SCR) metrics from scenario liabilities.

    Insurer net guarantee (rider) liability convention:
        Pass ``scenario_nav = sum(V_{s,p} - W_{s,p})`` and ``base_nav = sum(V_{0,p} - W_{0,p})``
        so that ``loss = scenario_nav - base_nav`` rises during equity crashes (when the
        guarantee moves in the money). ``var_995`` is the 99.5% Value-at-Risk (1-in-200-year
        Solvency II SCR), ``cvar_995`` is the 99.5% Expected Shortfall (>= ``var_995``), and
        ``scr_pct_of_aum`` expresses SCR relative to ``base_fund_aum`` (since the net base
        rider liability can be close to zero or negative).

    Set ``antithetic=True`` when scenarios ``i`` and ``i + n // 2`` share antithetic shocks. The
    bootstrap standard error then resamples whole pairs (odd sample sizes use the iid bootstrap).
    """
    nav = np.asarray(scenario_nav, dtype=np.float64).reshape(-1)
    n_s = int(nav.size)
    if n_s == 0:
        raise ValueError("scenario_nav must be non-empty.")

    base = float(base_nav)
    loss = nav - base

    var_995 = float(np.quantile(loss, 0.995))
    tail_995 = loss[loss >= var_995]
    cvar_995 = float(np.mean(tail_995)) if tail_995.size > 0 else var_995

    q99 = float(np.quantile(loss, 0.99))
    tail_99 = loss[loss >= q99]
    cvar_99 = float(np.mean(tail_99)) if tail_99.size > 0 else q99

    q95 = float(np.quantile(loss, 0.95))
    tail_95 = loss[loss >= q95]
    cvar_95 = float(np.mean(tail_95)) if tail_95.size > 0 else q95

    mean_loss = float(np.mean(loss))
    std_loss = float(np.std(loss, ddof=1)) if n_s > 1 else 0.0
    scr_pct_of_base = (100.0 * var_995 / base) if abs(base) > 1e-12 else 0.0
    cvar_99_pct_of_base = (100.0 * cvar_99 / base) if abs(base) > 1e-12 else 0.0

    aum_denom = float(base_fund_aum) if base_fund_aum is not None else abs(base)
    scr_pct_of_aum = (100.0 * var_995 / aum_denom) if abs(aum_denom) > 1e-12 else 0.0
    cvar_995_pct_of_aum = (100.0 * cvar_995 / aum_denom) if abs(aum_denom) > 1e-12 else 0.0

    bootstrap_se = 0.0
    if n_s >= 20 and n_bootstrap > 1:
        idx = _bootstrap_indices(n_s, int(n_bootstrap), seed, antithetic)
        boot_vars = np.quantile(loss[idx], 0.995, axis=1)
        bootstrap_se = float(np.std(boot_vars, ddof=1))

    return {
        "base_nav": base,
        "base_fund_aum": float(aum_denom),
        "mean_scenario_nav": float(np.mean(nav)),
        "var_995": var_995,
        "cvar_995": cvar_995,
        "cvar_99": cvar_99,
        "cvar_95": cvar_95,
        "mean_loss": mean_loss,
        "std_loss": std_loss,
        "max_loss": float(np.max(loss)),
        "min_loss": float(np.min(loss)),
        "scr_pct_of_base": float(scr_pct_of_base),
        "cvar_99_pct_of_base": float(cvar_99_pct_of_base),
        "scr_pct_of_aum": float(scr_pct_of_aum),
        "cvar_995_pct_of_aum": float(cvar_995_pct_of_aum),
        "bootstrap_var_995_se": bootstrap_se,
        "n_scenarios": n_s,
    }


def run_solvency2_benchmark(
    pino_model: Any,
    nmc_policy_fn: PolicyFn | None = None,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    n_policies: int = 10_000,
    n_scenarios: int = 1_000,
    batch_size: int = 100_000,
    nmc_n_policies: int = 10,
    nmc_n_outer: int = 50,
    nmc_inner_paths: int = 1000,
    nmc_outer_batch_size: int = 100,
    compute_greeks_timing: bool = True,
    greeks_target_valuations: int = 500_000,
    seed: int = 2026,
    device: torch.device | str | None = None,
    use_amp: bool = False,
    ranges: PINOParamRanges | None = None,
    bounds: DomainBounds | None = None,
    pino_train_elapsed_sec: float | None = None,
    fix_portfolio_rho_sv: bool = True,
    fast_fp32: bool | None = None,
) -> dict[str, Any]:
    """Run the Solvency II balance-sheet stress test and PINO vs Nested MC speedup benchmark.

    Evaluates all ``n_policies * n_scenarios`` instantaneous 1-year-calibrated shock
    valuations at ``t = 0.0`` via ``pino_model.price_portfolio_scenarios``. Computes
    insurer **net guarantee (rider) liability** ``L_net = V - W`` (since the segregated
    sub-account ``W`` is backed by policyholder fund assets), base AUM, SCR metrics
    (99.5% VaR, 99.5% ES, and 99% ES), base portfolio Greeks, and optionally benchmarks
    Nested MC on a calibrated subset (explicitly marked ``is_extrapolated=True``).
    """
    c = contract if contract is not None else GMWBContract()
    hhw = hhw_params if hhw_params is not None else HestonHWParams()
    dev = get_device() if device is None else torch.device(device)

    policies = generate_portfolio(
        n_policies=n_policies,
        seed=seed,
        ranges=ranges,
        bounds=bounds,
        notional_per_policy=float(c.a0),
        fixed_rho_sv=float(hhw.rho_sv) if fix_portfolio_rho_sv else None,
    )
    scenarios = generate_solvency2_scenarios(
        n_scenarios=n_scenarios,
        hhw_params=hhw,
        seed=seed + 1,
        bounds=bounds,
    )

    notional = policies["notional"]
    n_p = int(policies["w0"].shape[0])
    n_s = int(scenarios["s_mult"].shape[0])
    total_valuations = n_p * n_s

    # 1) Base portfolio valuation (t = 0.0, unshocked s_mult=1, v=v0, r=r0) + base Greeks
    base_scenario = {
        "s_mult": np.array([1.0], dtype=np.float64),
        "v": np.array([float(hhw.v0)], dtype=np.float64),
        "r": np.array([float(hhw.r0)], dtype=np.float64),
        "dw_shock": np.array([0.0], dtype=np.float64),
        "dv_shock": np.array([0.0], dtype=np.float64),
        "dr_shock": np.array([0.0], dtype=np.float64),
    }
    base_raw = _call_price_portfolio(
        pino_model, policies,
        base_scenario,
        batch_size=min(int(batch_size), max(n_p, 1)),
        compute_greeks=bool(compute_greeks_timing),
        use_amp=bool(use_amp), fast_fp32=fast_fp32,
    )
    base_out = _extract_pino_output(base_raw, n_scenarios=1, n_policies=n_p)
    base_prices = base_out["prices"][0]
    base_nav = float(np.sum(base_prices * notional))

    base_greeks: dict[str, float | None] = {
        "total_delta_notional": None,
        "total_delta_unit": None,
        "total_vega_v": None,
        "total_rho": None,
    }
    if "delta" in base_out:
        delta_base = base_out["delta"][0]
        base_greeks["total_delta_notional"] = float(np.sum(delta_base * policies["w0"] * notional))
        base_greeks["total_delta_unit"] = float(np.sum(delta_base * notional))
    if "vega_v" in base_out:
        base_greeks["total_vega_v"] = float(np.sum(base_out["vega_v"][0] * notional))
    if "rho" in base_out:
        base_greeks["total_rho"] = float(np.sum(base_out["rho"][0] * notional))

    # 2) Full PINO stress evaluation across ALL n_policies * n_scenarios (price-only)
    _sync_if_cuda(dev)
    t0 = time.perf_counter()
    stress_raw = _call_price_portfolio(
        pino_model, policies,
        scenarios,
        batch_size=int(batch_size),
        compute_greeks=False,
        use_amp=bool(use_amp), fast_fp32=fast_fp32,
    )
    _sync_if_cuda(dev)
    price_only_elapsed = time.perf_counter() - t0

    stress_out = _extract_pino_output(stress_raw, n_scenarios=n_s, n_policies=n_p)
    base_fund_aum = float(np.sum(policies["w0"] * notional))
    base_contract_value = base_nav
    base_net_guarantee_liability = base_contract_value - base_fund_aum

    scenario_fund_aum = (
        policies["w0"][None, :] * scenarios["s_mult"][:, None] * notional[None, :]
    ).sum(axis=1)
    scenario_contract_value = (stress_out["prices"] * notional[None, :]).sum(axis=1)
    scenario_net_liability = scenario_contract_value - scenario_fund_aum
    scenario_losses = scenario_net_liability - base_net_guarantee_liability
    scr_metrics = compute_scr_metrics(
        scenario_net_liability,
        base_nav=base_net_guarantee_liability,
        base_fund_aum=base_fund_aum,
    )
    loss_s_mult_corr = (
        float(np.corrcoef(scenario_losses, scenarios["s_mult"])[0, 1]) if n_s > 1 else 0.0
    )

    pino_price_only = {
        "elapsed_sec": float(price_only_elapsed),
        "total_valuations": int(total_valuations),
        "throughput_val_per_sec": float(total_valuations / max(price_only_elapsed, 1e-12)),
        "is_extrapolated": False,
        "batch_size": int(batch_size),
        "use_amp": bool(use_amp),
        "device": str(dev),
    }

    # 3) Optional PINO price + Greeks timing (full or calibrated chunked subset)
    pino_with_greeks: dict[str, Any] | None = None
    if compute_greeks_timing:
        n_g_scn = min(n_s, max(1, int(greeks_target_valuations) // max(n_p, 1)))
        sub_scenarios = _slice_scenarios(scenarios, n_g_scn)
        greeks_batch = min(int(batch_size), 50_000)

        _sync_if_cuda(dev)
        tg0 = time.perf_counter()
        _ = _call_price_portfolio(
            pino_model, policies,
            sub_scenarios,
            batch_size=greeks_batch,
            compute_greeks=True,
            use_amp=False, fast_fp32=fast_fp32,
        )
        _sync_if_cuda(dev)
        greeks_elapsed = time.perf_counter() - tg0

        measured_g_vals = n_p * n_g_scn
        g_throughput = measured_g_vals / max(greeks_elapsed, 1e-12)
        is_extrap = n_g_scn < n_s
        estimated_full_g_sec = float(total_valuations / g_throughput) if is_extrap else float(greeks_elapsed)

        pino_with_greeks = {
            "measured_elapsed_sec": float(greeks_elapsed),
            "measured_valuations": int(measured_g_vals),
            "measured_scenarios": int(n_g_scn),
            "target_valuations": int(total_valuations),
            "estimated_full_sec": float(estimated_full_g_sec),
            "throughput_val_per_sec": float(g_throughput),
            "is_extrapolated": bool(is_extrap),
            "batch_size": int(greeks_batch),
            "device": str(dev),
        }

    # 4) Optional calibrated Nested MC runtime baseline (explicitly marked extrapolated)
    nmc_benchmark: dict[str, Any] | None = None
    speedup_price_only: float | None = None
    speedup_with_greeks: float | None = None
    speedup_end_to_end: float | None = None
    if nmc_policy_fn is not None:
        nmc_benchmark = NestedMCPricer.benchmark_runtime(
            policy_fn=nmc_policy_fn,
            dim=4,
            contract=c,
            params=hhw,
            n_policies=int(nmc_n_policies),
            n_outer=int(nmc_n_outer),
            inner_paths=int(nmc_inner_paths),
            target_policies=n_p,
            target_outer=n_s,
            device=dev,
            seed=int(seed) + 999,
            outer_batch_size=int(nmc_outer_batch_size),
        )
        nmc_target_sec = float(nmc_benchmark["extrapolated_target_sec"])
        speedup_price_only = nmc_target_sec / max(price_only_elapsed, 1e-12)
        if pino_with_greeks is not None:
            speedup_with_greeks = nmc_target_sec / max(float(pino_with_greeks["estimated_full_sec"]), 1e-12)
        if pino_train_elapsed_sec is not None:
            speedup_end_to_end = nmc_target_sec / max(price_only_elapsed + float(pino_train_elapsed_sec), 1e-12)

    return {
        "n_policies": n_p,
        "n_scenarios": n_s,
        "total_valuations": int(total_valuations),
        "valuation_time": 0.0,
        "stress_horizon_label": "Instantaneous 1-year-calibrated shock at t=0",
        "base_nav": float(base_contract_value),
        "base_fund_aum": float(base_fund_aum),
        "base_contract_value": float(base_contract_value),
        "base_net_guarantee_liability": float(base_net_guarantee_liability),
        "scenario_nav": scenario_contract_value,
        "scenario_net_liability": scenario_net_liability,
        "scenario_losses": scenario_losses,
        "loss_s_mult_corr": loss_s_mult_corr,
        "scr_metrics": scr_metrics,
        "base_greeks": base_greeks,
        "pino_price_only": pino_price_only,
        "pino_with_greeks": pino_with_greeks,
        "pino_train_elapsed_sec": None if pino_train_elapsed_sec is None else float(pino_train_elapsed_sec),
        "nmc_benchmark": nmc_benchmark,
        "speedup_price_only": speedup_price_only,
        "speedup_with_greeks": speedup_with_greeks,
        "speedup_end_to_end_incl_training": speedup_end_to_end,
    }


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if callable ``fn`` accepts keyword argument ``kwarg`` or ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg:
            return True
    return False


def _call_price_portfolio(
    pino_model: Any,
    policies: dict[str, np.ndarray],
    scenarios: dict[str, np.ndarray],
    batch_size: int = 100_000,
    compute_greeks: bool = False,
    use_amp: bool = False,
    period_k: int = 1,
    fast_fp32: bool | None = None,
) -> Any:
    """Forward optional pricing modes only to compatible portfolio oracles."""
    fn = pino_model.price_portfolio_scenarios
    kwargs = dict(batch_size=int(batch_size), compute_greeks=bool(compute_greeks))
    for key, value in (("period_k", int(period_k)), ("fast_fp32", fast_fp32),
                       ("use_amp", bool(use_amp))):
        if _supports_kwarg(fn, key):
            kwargs[key] = value
    return fn(policies, scenarios, **kwargs)


def _make_base_scenario(hhw: HestonHWParams) -> dict[str, np.ndarray]:
    return {
        "s_mult": np.array([1.0], dtype=np.float64),
        "v": np.array([float(hhw.v0)], dtype=np.float64),
        "r": np.array([float(hhw.r0)], dtype=np.float64),
        "dw_shock": np.array([0.0], dtype=np.float64),
        "dv_shock": np.array([0.0], dtype=np.float64),
        "dr_shock": np.array([0.0], dtype=np.float64),
    }


def _evaluate_base_portfolio(
    pino_model: Any,
    policies: dict[str, np.ndarray],
    hhw: HestonHWParams,
    batch_size: int,
    fast_fp32: bool | None = None,
    use_amp: bool = False,
) -> tuple[np.ndarray, float, float, float]:
    """Price unshocked base portfolio at t=0 and return (prices, fund_aum, contract_val, net_liability)."""
    n_p = int(policies["w0"].shape[0])
    notional = policies["notional"]
    base_raw = _call_price_portfolio(
        pino_model,
        policies,
        _make_base_scenario(hhw),
        batch_size=min(int(batch_size), max(n_p, 1)),
        compute_greeks=False,
        use_amp=use_amp, fast_fp32=fast_fp32,
        period_k=1,
    )
    base_prices = _extract_pino_output(base_raw, n_scenarios=1, n_policies=n_p)["prices"][0]
    base_contract_value = float(np.sum(base_prices * notional))
    base_fund_aum = float(np.sum(policies["w0"] * notional))
    base_net_guarantee_liability = base_contract_value - base_fund_aum
    return base_prices, base_fund_aum, base_contract_value, base_net_guarantee_liability


def _stream_scenario_net_liability(
    pino_model: Any,
    policies: dict[str, np.ndarray],
    scenarios: dict[str, np.ndarray],
    scenario_chunk_size: int,
    batch_size: int,
    fast_fp32: bool | None = None,
    use_amp: bool = False,
) -> np.ndarray:
    """Evaluate portfolio net guarantee liability ``V - W`` across scenarios in bounded chunks."""
    n_p = int(policies["w0"].shape[0])
    n_s = int(scenarios["s_mult"].shape[0])
    notional = policies["notional"]
    w0_notional = policies["w0"] * notional
    chunk_sz = max(1, int(scenario_chunk_size))
    scn_net = np.empty(n_s, dtype=np.float64)

    for s0 in range(0, n_s, chunk_sz):
        s1 = min(s0 + chunk_sz, n_s)
        scn_slice = {k: v[s0:s1] for k, v in scenarios.items()}
        raw = _call_price_portfolio(
            pino_model,
            policies,
            scn_slice,
            batch_size=int(batch_size),
            compute_greeks=False,
            use_amp=use_amp, fast_fp32=fast_fp32,
            period_k=1,
        )
        prices_chunk = _extract_pino_output(raw, n_scenarios=s1 - s0, n_policies=n_p)["prices"]
        # Sub-slice reduction avoids allocating a second (chunk_sz, n_p) temporary matrix.
        for j0 in range(0, s1 - s0, 500):
            j1 = min(j0 + 500, s1 - s0)
            c_val = (prices_chunk[j0:j1] * notional[None, :]).sum(axis=1)
            f_aum = (w0_notional[None, :] * scn_slice["s_mult"][j0:j1, None]).sum(axis=1)
            scn_net[s0 + j0 : s0 + j1] = c_val - f_aum
        del raw, prices_chunk

    return scn_net


def _make_period2_continuation_fn(
    pino_model: Any,
    dt: float,
    n_periods: int,
    batch_size: int,
    fast_fp32: bool | None = None,
) -> Any:
    """Build ``eval_next_fn(w_post, a_post, v_rep, r_rep, psi_rep)`` for Period 2 (t = dt^+)."""
    has_period_nets = (
        hasattr(pino_model, "_value_period")
        and hasattr(pino_model, "period_nets")
        and n_periods >= 2
        and "2" in pino_model.period_nets
    )
    has_eval_value = hasattr(pino_model, "eval_value")

    if has_period_nets:
        use_f32 = getattr(pino_model, "fast_fp32", False) if fast_fp32 is None else fast_fp32
        net_f32 = None
        if use_f32 and hasattr(pino_model, "_evaluate"):
            net_f32 = deepcopy(pino_model.period_nets["2"]).float()
        chunk = max(1, int(batch_size))

        @torch.no_grad()
        def eval_next_fn(
            w_p: torch.Tensor,
            a_p: torch.Tensor,
            v_p: torch.Tensor,
            r_p: torch.Tensor,
            psi_p: torch.Tensor,
        ) -> torch.Tensor:
            state = dict(tau=torch.full_like(w_p, dt), w=w_p, a=a_p, v=v_p, r=r_p)
            if net_f32 is None:
                return pino_model._value_period(2, state, psi_p, chunk_size=chunk)
            out = torch.empty_like(w_p)
            for start in range(0, len(out), chunk):
                rows = slice(start, start + chunk)
                part = {key: col[rows].float() for key, col in state.items()}
                out[rows] = pino_model._evaluate(net_f32, part, psi_p[rows].float(), False)[0]
            return out

        return eval_next_fn

    if has_eval_value:

        @torch.no_grad()
        def eval_next_fn(
            w_p: torch.Tensor,
            a_p: torch.Tensor,
            v_p: torch.Tensor,
            r_p: torch.Tensor,
            psi_p: torch.Tensor,
        ) -> torch.Tensor:
            out = pino_model.eval_value(t=dt, w=w_p, a=a_p, v=v_p, r=r_p, psi=psi_p)
            return torch.as_tensor(out, dtype=w_p.dtype, device=w_p.device)

        return eval_next_fn

    def eval_next_stub(
        w_p: torch.Tensor,
        a_p: torch.Tensor,
        v_p: torch.Tensor,
        r_p: torch.Tensor,
        psi_p: torch.Tensor,
    ) -> torch.Tensor:
        w_np = w_p.detach().cpu().numpy().astype(np.float64, copy=False)
        a_np = a_p.detach().cpu().numpy().astype(np.float64, copy=False)
        v_np = v_p.detach().cpu().numpy().astype(np.float64, copy=False)
        r_np = r_p.detach().cpu().numpy().astype(np.float64, copy=False)
        psi_np = psi_p.detach().cpu().numpy().astype(np.float64, copy=False)
        n_items = int(w_np.shape[0])
        out_np = np.empty(n_items, dtype=np.float64)

        def _eval_slice(mask_idx: np.ndarray, v_val: float, r_val: float) -> None:
            m = int(mask_idx.shape[0])
            psi_sub = psi_np[mask_idx]
            pol = {
                "w0": w_np[mask_idx],
                "a0": a_np[mask_idx],
                "psi": psi_sub,
                "alpha": psi_sub[:, 0],
                "g": psi_sub[:, 1],
                "kappa": psi_sub[:, 2],
                "x0": psi_sub[:, 3],
                "rho_sv": psi_sub[:, 4],
            }
            scn = {
                "s_mult": np.array([1.0], dtype=np.float64),
                "v": np.array([v_val], dtype=np.float64),
                "r": np.array([r_val], dtype=np.float64),
                "dw_shock": np.array([0.0], dtype=np.float64),
                "dv_shock": np.array([0.0], dtype=np.float64),
                "dr_shock": np.array([0.0], dtype=np.float64),
            }
            raw = _call_price_portfolio(
                pino_model,
                pol,
                scn,
                batch_size=max(1, min(int(batch_size), m)),
                compute_greeks=False,
                use_amp=False,
                period_k=2, fast_fp32=fast_fp32,
            )
            out_np[mask_idx] = _extract_pino_output(raw, n_scenarios=1, n_policies=m)["prices"][0]

        if n_items == 0:
            return torch.empty(0, dtype=w_p.dtype, device=w_p.device)
        if np.all(v_np == v_np[0]) and np.all(r_np == r_np[0]):
            _eval_slice(np.arange(n_items), float(v_np[0]), float(r_np[0]))
        else:
            vr_pairs = np.stack([v_np, r_np], axis=1)
            uniq_vr, inv = np.unique(vr_pairs, axis=0, return_inverse=True)
            for idx_u in range(uniq_vr.shape[0]):
                _eval_slice(np.flatnonzero(inv == idx_u), float(uniq_vr[idx_u, 0]), float(uniq_vr[idx_u, 1]))
        return torch.as_tensor(out_np, dtype=w_p.dtype, device=w_p.device)

    return eval_next_stub


def run_solvency2_streaming(
    pino_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    n_policies: int = 10_000,
    n_scenarios: int = 50_000,
    scenario_chunk_size: int = 5_000,
    batch_size: int = 100_000,
    seed: int = 2026,
    device: torch.device | str | None = None,
    ranges: PINOParamRanges | None = None,
    bounds: DomainBounds | None = None,
    fix_portfolio_rho_sv: bool = True,
    n_bootstrap: int = 500,
    convergence_checkpoints: tuple[int, ...] = (500, 1000, 2500, 5000, 10000, 25000, 50000),
    fast_fp32: bool | None = None,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Memory-bounded streaming Solvency II stress engine (supports 50k x 10k = 500M+ valuations)."""
    c = contract if contract is not None else GMWBContract()
    hhw = hhw_params if hhw_params is not None else HestonHWParams()
    dev = get_device() if device is None else torch.device(device)

    policies = generate_portfolio(
        n_policies=n_policies,
        seed=seed,
        ranges=ranges,
        bounds=bounds,
        notional_per_policy=float(c.a0),
        fixed_rho_sv=float(hhw.rho_sv) if fix_portfolio_rho_sv else None,
    )
    scenarios = generate_solvency2_scenarios(
        n_scenarios=n_scenarios,
        hhw_params=hhw,
        seed=seed + 1,
        bounds=bounds,
    )

    n_p = int(policies["w0"].shape[0])
    n_s = int(scenarios["s_mult"].shape[0])
    total_valuations = n_p * n_s

    _, base_fund_aum, base_contract_value, base_net = _evaluate_base_portfolio(
        pino_model, policies, hhw, batch_size=batch_size, fast_fp32=fast_fp32, use_amp=use_amp,
    )

    _sync_if_cuda(dev)
    t0 = time.perf_counter()
    scn_net = _stream_scenario_net_liability(
        pino_model,
        policies,
        scenarios,
        scenario_chunk_size=scenario_chunk_size,
        batch_size=batch_size, fast_fp32=fast_fp32, use_amp=use_amp,
    )
    _sync_if_cuda(dev)
    elapsed_sec = time.perf_counter() - t0

    scenario_losses = scn_net - base_net
    loss_s_mult_corr = (
        float(np.corrcoef(scenario_losses, scenarios["s_mult"])[0, 1])
        if n_s > 1 and np.std(scenario_losses) > 0.0
        else 0.0
    )
    scr_metrics = compute_scr_metrics(
        scn_net,
        base_nav=base_net,
        base_fund_aum=base_fund_aum,
        n_bootstrap=n_bootstrap,
        seed=seed + 2,
    )

    checkpoints = sorted({int(m) for m in convergence_checkpoints if 20 <= int(m) <= n_s} | {n_s})
    convergence_curve: list[dict[str, float | int]] = []
    for m in checkpoints:
        cm = compute_scr_metrics(
            scn_net[:m],
            base_nav=base_net,
            base_fund_aum=base_fund_aum,
            n_bootstrap=n_bootstrap,
            seed=seed + 2,
        )
        convergence_curve.append(
            {
                "n_scenarios": int(m),
                "var_995": float(cm["var_995"]),
                "cvar_995": float(cm["cvar_995"]),
                "cvar_99": float(cm["cvar_99"]),
                "bootstrap_var_995_se": float(cm["bootstrap_var_995_se"]),
                "scr_pct_of_aum": float(cm["scr_pct_of_aum"]),
            }
        )

    return {
        "n_policies": n_p,
        "n_scenarios": n_s,
        "total_valuations": int(total_valuations),
        "elapsed_sec": float(elapsed_sec),
        "throughput_val_per_sec": float(total_valuations / max(elapsed_sec, 1e-12)),
        "base_fund_aum": float(base_fund_aum),
        "base_contract_value": float(base_contract_value),
        "base_net_guarantee_liability": float(base_net),
        "loss_s_mult_corr": float(loss_s_mult_corr),
        "scr_metrics": scr_metrics,
        "scenario_losses": scenario_losses,
        "convergence_curve": convergence_curve,
    }


def _weighted_scr(losses: np.ndarray, weights: np.ndarray) -> dict[str, float | bool | None]:
    """Invert the upper tail, splitting the mass at VaR for discrete losses."""
    order = np.argsort(losses)[::-1]
    x, w = losses[order], weights[order]
    mass = np.cumsum(w)
    n = len(x)
    if not np.isfinite(mass[-1]) or mass[-1] <= 0.005 * n:
        raise ValueError("Insufficient importance mass. Reduce the shift or increase sample size.")

    def tail(total: float) -> tuple[float, float]:
        target = 0.005 * total
        q = float(x[np.searchsorted(mass, target, side="right")])
        return q, q + float(w @ np.maximum(x - q, 0.0)) / target

    q, es = tail(n)
    q_h, es_h = tail(mass[-1])
    cdf = float(w[x <= q].sum()) / n
    # Raw CDF may never reach .995. Keep this diagnostic separate from
    # the much lower variance inversion of 1 - P(loss > x).
    lower = np.cumsum(w[::-1])
    j = np.searchsorted(lower, 0.995 * n)
    return {
        "var_995": q, "es_995": es,
        "var_995_hajek": q_h, "es_995_hajek": es_h,
        "cdf_at_var": cdf, "cdf_at_var_hajek": cdf * n / float(mass[-1]),
        "weight_sum_ratio": float(w.sum() / n),
        "raw_cdf_crossed_995": bool(j < n),
        "var_995_raw_cdf": float(x[::-1][j]) if j < n else None,
    }


def _replicate_statistics(replicates: list[dict[str, float | bool | None]]) -> dict[str, Any]:
    """Mean, standard error and 95% Student-t interval over independent replicate estimates."""
    from scipy.stats import t as student_t

    n_rep = len(replicates)
    df = n_rep - 1
    crit = float(student_t.ppf(0.975, df))
    out: dict[str, Any] = {"t_crit_df": df, "t_crit_975": crit}
    for key in ("var_995", "es_995"):
        values = np.array([row[key] for row in replicates], dtype=np.float64)
        mean = float(values.mean())
        se = float(values.std(ddof=1) / math.sqrt(n_rep))
        out[key + "_rep_mean"] = mean
        out[key + "_se"] = se
        out[key + "_ci95"] = [mean - crit * se, mean + crit * se]
    return out


def run_solvency2_importance_sampling_scr(
    pino_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    n_policies: int = 10_000,
    n_scenarios: int = 50_000,
    scenario_chunk_size: int = 5_000,
    batch_size: int = 100_000,
    seed: int = 2026,
    device: torch.device | str | None = None,
    ranges: PINOParamRanges | None = None,
    bounds: DomainBounds | None = None,
    fix_portfolio_rho_sv: bool = True,
    shift: tuple[float, float, float] = (-2.0, 0.0, 0.0),
    t_df: float = 10.0,
    equity_vol: float = 0.22,
    n_replicates: int = 8,
    fast_fp32: bool | None = None,
    use_amp: bool = False,
    run_equal_budget_mc: bool = False,
) -> dict[str, Any]:
    """Estimate pooled 99.5% VaR and ES with shifted, scrambled Sobol points.

    Under g, eps = N(mu,I) is independent of the unchanged chi-square draw.
    Dividing the two joint densities cancels the chi-square factor and gives
    exp((||eps-mu||^2 - ||eps||^2)/2) = exp(-mu.eps + ||mu||^2/2).
    Thus E_g[w h] = integral h f for every integrable payoff of the transformed
    shocks, including constants and fixed-threshold indicators, even after
    clipping. Quantiles, plug-in ES and Hajek ratios can have finite-sample bias.

    n_scenarios is the total pricing budget across independent scrambles.
    SEs use between-scramble variance of replicate estimates divided by R
    (approximate for pooled nonlinear estimates). Equal-budget iid MC SEs
    use the quantile and excess-loss influence functions under the target
    law, without extra pricing. These approximations assume a smooth positive
    loss density near VaR. The model controls pricing device placement.

    ``scr_metrics`` holds the pooled estimates (``var_995``, ``es_995``) and the replicate means
    (``*_rep_mean``). The Student-t intervals (``*_ci95``, ``t_crit_df = n_replicates - 1``) are
    centered on the replicate means. They cover sampling error only, not the finite-sample bias of
    a tail quantile within one replicate or the error of the pricing model.

    ``run_equal_budget_mc=True`` also prices ``n_scenarios`` iid scenarios from separate seeds,
    split into the same number and size of replicates and passed to the same tail estimator.
    ``equal_budget_mc["measured_se_reduction_*"]`` is the ratio of the two measured replicate SEs,
    unlike ``se_reduction_*``, which uses the influence-function approximation. It doubles the
    pricing cost and is excluded from ``elapsed_sec``.
    """
    device = device if device is not None else getattr(pino_model, "device", None)
    if n_replicates < 2 or n_scenarios < n_replicates or n_scenarios % n_replicates:
        raise ValueError("Require >= 2 replicates dividing n_scenarios evenly")
    mu = np.asarray(shift, dtype=np.float64)
    if mu.shape != (3,) or not np.isfinite(mu).all():
        raise ValueError("shift must contain three finite numbers")
    hhw = hhw_params or HestonHWParams()
    policies = generate_portfolio(
        n_policies=n_policies, seed=seed, ranges=ranges, bounds=bounds,
        notional_per_policy=float((contract or GMWBContract()).a0),
        fixed_rho_sv=float(hhw.rho_sv) if fix_portfolio_rho_sv else None,
    )
    _, aum, _, base = _evaluate_base_portfolio(
        pino_model, policies, hhw, batch_size, fast_fp32=fast_fp32, use_amp=use_amp,
    )
    _sync_if_cuda(device)
    started = time.perf_counter()
    size = n_scenarios // n_replicates
    losses = np.empty((n_replicates, size))
    weights = np.empty_like(losses)
    replicates = []
    for i in range(n_replicates):
        shocks, weights[i] = _sobol_shocks(size, hhw, seed + 1 + i, t_df, mu)
        scenarios = _scenarios_from_shocks(shocks, hhw, bounds or DomainBounds(), equity_vol)
        losses[i] = _stream_scenario_net_liability(
            pino_model, policies, scenarios, scenario_chunk_size, batch_size,
            fast_fp32=fast_fp32, use_amp=use_amp,
        ) - base
        replicates.append(_weighted_scr(losses[i], weights[i]))

    _sync_if_cuda(device)
    elapsed = time.perf_counter() - started
    x, w = losses.ravel(), weights.ravel()
    metrics = _weighted_scr(x, w)
    ess = float(w.sum() ** 2 / (w @ w))
    metrics.update(ess=ess, ess_ratio=ess / n_scenarios, mean_weight=float(w.mean()))
    q = metrics["var_995"]
    pct = 100.0 / aum if abs(aum) > 1e-12 else 0.0
    metrics.update(scr_pct_of_aum=pct * q, es_995_pct_of_aum=pct * metrics["es_995"])
    # Estimate inverse density by a symmetric difference of tail quantiles.
    order = np.argsort(x)[::-1]
    mass = np.cumsum(w[order])
    indexes = np.searchsorted(mass, np.array([0.004, 0.006]) * n_scenarios)
    dq = float(x[order[indexes[0]]] - x[order[indexes[1]]]) if indexes[1] < len(x) else math.nan
    metrics.update(_replicate_statistics(replicates))
    excess = np.maximum(x - q, 0.0) / 0.005
    variance = float(w @ (excess**2)) / n_scenarios - (metrics["es_995"] - q) ** 2
    for name, naive_se in (
        ("var", dq / 0.002 * math.sqrt(0.005 * 0.995 / n_scenarios)),
        ("es", math.sqrt(max(variance, 0.0) / n_scenarios)),
    ):
        key = name + "_995"
        se = metrics[key + "_se"]
        metrics["naive_" + key + "_se"] = naive_se
        metrics["se_reduction_" + name] = naive_se / se if se > 0 else math.nan

    equal_budget_mc: dict[str, Any] | None = None
    if run_equal_budget_mc:
        mc_seed = int(seed) + 500_009  # disjoint from the portfolio and scramble seeds
        _sync_if_cuda(device)
        mc_started = time.perf_counter()
        mc_losses = np.empty_like(losses)
        unit = np.ones(size)
        for i in range(n_replicates):
            scenarios = generate_solvency2_scenarios(
                size, hhw, seed=mc_seed + i, bounds=bounds, equity_vol=equity_vol, t_df=t_df,
            )
            mc_losses[i] = _stream_scenario_net_liability(
                pino_model, policies, scenarios, scenario_chunk_size, batch_size,
                fast_fp32=fast_fp32, use_amp=use_amp,
            ) - base
        _sync_if_cuda(device)
        mc_elapsed = time.perf_counter() - mc_started
        pooled = _weighted_scr(mc_losses.ravel(), np.ones(n_scenarios))
        equal_budget_mc = {
            "var_995": pooled["var_995"], "es_995": pooled["es_995"],
            **_replicate_statistics([_weighted_scr(row, unit) for row in mc_losses]),
            "n_policies": n_policies, "n_scenarios": n_scenarios, "n_replicates": n_replicates,
            "total_valuations": n_policies * n_scenarios, "seed": mc_seed,
            "elapsed_sec": mc_elapsed,
        }
        for name in ("var", "es"):
            se = metrics[name + "_995_se"]
            equal_budget_mc["measured_se_reduction_" + name] = (
                equal_budget_mc[name + "_995_se"] / se if se > 0 else math.nan
            )

    return {
        "scr_metrics": metrics, "replicate_metrics": replicates,
        "equal_budget_mc": equal_budget_mc,
        "scenario_losses": x, "weights": w, "base_fund_aum": aum,
        "base_net_guarantee_liability": base, "n_policies": n_policies,
        "n_scenarios": n_scenarios, "n_replicates": n_replicates,
        "total_valuations": n_policies * n_scenarios, "elapsed_sec": elapsed,
        "throughput_val_per_sec": n_policies * n_scenarios / max(elapsed, 1e-12),
    }


def measure_fp32_vs_fp64_parity(
    pino_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    n_policies: int = 1_000,
    n_scenarios: int = 1_000,
    batch_size: int = 100_000,
    scenario_chunk_size: int = 1_000,
    seed: int = 2026,
    device: torch.device | str | None = None,
    ranges: PINOParamRanges | None = None,
    bounds: DomainBounds | None = None,
    fix_portfolio_rho_sv: bool = True,
) -> dict[str, Any]:
    """Price one portfolio and scenario set with ``fast_fp32`` on and off, and compare.

    Price errors are in bps of the contract notional. VaR and ES use net liability losses, each
    against its own base valuation, and relative differences are absolute percentages of the FP64
    value. ``fast_fp32=False`` means the model's native precision, reported as ``reference_dtype``.

    The model fixes the device, so a conflicting ``device`` raises ``ValueError``. If the pricer
    has no ``fast_fp32`` argument there is nothing to compare: ``fast_fp32_supported`` is False
    and every comparison field is NaN, rather than a zero error that was never measured.
    """
    model_device = getattr(pino_model, "device", None)
    if device is None:
        dev = torch.device(model_device) if model_device is not None else torch.device("cpu")
    else:
        dev = torch.device(device)
        if model_device is not None:
            actual = torch.device(model_device)
            if actual.type != dev.type or (dev.index is not None and dev.index != (actual.index or 0)):
                raise ValueError(f"Model is on {actual}, not the requested device {dev}")
    if n_scenarios < 1 or scenario_chunk_size < 1:
        raise ValueError("n_scenarios and scenario_chunk_size must be positive")

    hhw = hhw_params or HestonHWParams()
    policies = generate_portfolio(
        n_policies=n_policies, seed=seed, ranges=ranges, bounds=bounds,
        notional_per_policy=float((contract or GMWBContract()).a0),
        fixed_rho_sv=float(hhw.rho_sv) if fix_portfolio_rho_sv else None,
    )
    scenarios = generate_solvency2_scenarios(n_scenarios, hhw, seed=seed + 1, bounds=bounds)
    notional = policies["notional"]
    supported = _supports_kwarg(pino_model.price_portfolio_scenarios, "fast_fp32")
    modes = (False, True) if supported else (False,)
    base = {
        fast: _evaluate_base_portfolio(pino_model, policies, hhw, batch_size, fast_fp32=fast)[3]
        for fast in modes
    }
    losses = {fast: np.empty(n_scenarios) for fast in modes}
    max_err = sum_sq = 0.0
    for start in range(0, n_scenarios, scenario_chunk_size):
        rows = slice(start, min(start + scenario_chunk_size, n_scenarios))
        part = {key: col[rows] for key, col in scenarios.items()}
        count = len(part["s_mult"])
        fund = part["s_mult"] * float(policies["w0"] @ notional)
        prices = {}
        for fast in modes:
            raw = _call_price_portfolio(
                pino_model, policies, part, batch_size=batch_size, fast_fp32=fast,
            )
            prices[fast] = _extract_pino_output(raw, count, n_policies)["prices"]
            losses[fast][rows] = prices[fast] @ notional - fund - base[fast]
        if supported:
            err = prices[True] - prices[False]
            max_err = max(max_err, float(np.abs(err).max()))
            sum_sq += float((err * err).sum())

    nan = math.nan
    ref = compute_scr_metrics(losses[False], base_nav=0.0, n_bootstrap=0)
    fast_m = compute_scr_metrics(losses[True], base_nav=0.0, n_bootstrap=0) if supported else None
    out: dict[str, Any] = {
        "fast_fp32_supported": supported,
        "max_abs_price_err_bps": 1e4 * max_err if supported else nan,
        "rmse_price_err_bps": (
            1e4 * math.sqrt(sum_sq / (n_policies * n_scenarios)) if supported else nan
        ),
    }
    for name, key in (("var_995", "var_995"), ("es_995", "cvar_995")):
        exact = float(ref[key])
        approx = nan if fast_m is None else float(fast_m[key])
        out[name + "_fp64"] = exact
        out[name + "_fp32"] = approx
        out[name + "_rel_diff_pct"] = 100.0 * abs(approx - exact) / max(abs(exact), 1e-12)
    params = pino_model.parameters() if isinstance(pino_model, torch.nn.Module) else (
        pino_model.period_nets.parameters() if hasattr(pino_model, "period_nets") else iter(())
    )
    first = next(iter(params), None)
    out.update(
        n_policies=int(n_policies), n_scenarios=int(n_scenarios), device=str(dev),
        reference_dtype=None if first is None else str(first.dtype).removeprefix("torch."),
        seed=int(seed),
    )
    return out


_FORWARD_SCOPE_DISCLAIMER = (
    "Models one GMWB rider portfolio evolved for one year under the risk-neutral pricing dynamics. "
    "It is not an undertaking-level Solvency II Article 101 calculation: it has no real-world "
    "measure, no own-funds or asset balance sheet, and no other risk modules, expenses, taxes, "
    "new business or risk margin."
)


def _first_year_decrements(
    x0: np.ndarray, alpha: np.ndarray, dt: float, n_substeps: int
) -> dict[str, np.ndarray]:
    """Per-policy death weights on the substep grid, following ``simulate_one_period``.

    In substep ``j`` the simulator pays ``D_j p_j q_j (w_j + exp(-r_j h) w_{j+1}) / 2``, with
    discount factor ``D_j``, survival ``p_j`` and ``q_j = 1 - exp(-lam_mid h)``. Since
    ``D_j w_j = w0 exp(-alpha t_j) M_j`` for the discounted gross index ``M_j``, the year's total
    is ``w0 * sum_j M_j * death[j]``. ``fund`` holds the same weights without the fee drag, and
    ``survival`` is ``p`` at the end of the year.
    """
    h = float(dt) / n_substeps
    mid = (np.arange(n_substeps) + 0.5)[:, None] * h
    hazard = np.asarray(gompertz_mortality(mid, np.asarray(x0)[None, :])) * h
    start = np.exp(-np.vstack([np.zeros_like(hazard[:1]), np.cumsum(hazard, axis=0)]))
    deaths = start[:-1] * -np.expm1(-hazard)
    fund = np.zeros_like(start)
    fund[:-1] += 0.5 * deaths
    fund[1:] += 0.5 * deaths
    fee = np.exp(-np.asarray(alpha)[None, :] * h * np.arange(n_substeps + 1)[:, None])
    return {"death": fund * fee, "fund": fund, "survival": start[-1]}


def run_solvency2_1yr_forward(
    pino_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    n_policies: int = 10_000,
    n_scenarios: int = 1_000,
    substeps_per_year: int = 24,
    batch_size: int = 100_000,
    n_gamma: int = 21,
    action_mode: str = "kinks",
    seed: int = 2026,
    device: torch.device | str | None = None,
    ranges: PINOParamRanges | None = None,
    bounds: DomainBounds | None = None,
    fix_portfolio_rho_sv: bool = True,
    n_bootstrap: int = 500,
    fast_fp32: bool | None = None,
) -> dict[str, Any]:
    """Forward-evolve one GMWB rider portfolio for a year, with t=1 optimal control and mortality.

    Scope: a single rider portfolio under the pricing (risk-neutral) dynamics. This is not the
    full real-world basic own funds calculation of an undertaking under Solvency II Article 101.
    The result repeats this in ``scope_disclaimer``.

    Mortality: ``psi[:, 3]`` is the *issue* age. The PINO PDE already evaluates the hazard at
    calendar time, ``lambda(k dt - tau; x0)``, so Period 2 receives ``policies["psi"]`` unchanged.
    Adding ``dt`` to the age would count the first year twice and scale the hazard by
    ``exp(0.085 dt)``.

    Cash flows: first-year death benefits are paid along the substeps with the discounting,
    midpoint hazard and trapezoid rule of :func:`pinnsurance.sim.paths.simulate_one_period`. The
    net liability per policy, discounted to t=0, is

        death benefits + D(dt) S(dt) V(dt) - (discounted gross fund backing the policy),

    where the fund units of a policyholder who dies are released at the time of death. A pure
    fund claim (``V = w``, no fee) therefore has zero net liability on every path.
    """
    if action_mode not in ("kinks", "grid"):
        raise ValueError(f"action_mode must be 'kinks' or 'grid', got {action_mode!r}.")

    c = contract if contract is not None else GMWBContract()
    hhw = hhw_params if hhw_params is not None else HestonHWParams()
    r_spec = ranges if ranges is not None else PINOParamRanges()
    dev = get_device() if device is None else torch.device(device)
    dt = float(c.dt)
    n_cand = 4 if action_mode == "kinks" else max(4, int(n_gamma))

    policies = generate_portfolio(
        n_policies=n_policies,
        seed=seed,
        ranges=r_spec,
        bounds=bounds,
        notional_per_policy=float(c.a0),
        fixed_rho_sv=float(hhw.rho_sv) if fix_portfolio_rho_sv else None,
    )
    n_p = int(policies["w0"].shape[0])
    n_s = int(n_scenarios)
    if n_s < 1:
        raise ValueError(f"n_scenarios must be >= 1, got {n_scenarios}.")

    _, base_fund_aum, base_contract_value, base_net = _evaluate_base_portfolio(
        pino_model, policies, hhw, batch_size=batch_size, fast_fp32=fast_fp32,
    )

    # Gross index, variance and rate on the substep grid. The draws equal those of
    # simulate_one_period with the same seed; the full grid is needed for death benefit timing.
    n_sub = int(substeps_per_year)
    antithetic = n_s % 2 == 0
    sim = simulate_paths(
        dim=4,
        n_paths=n_s,
        contract=replace(c, maturity=dt, n_periods=1, fee_rate=0.0),
        params=hhw,
        substeps_per_year=n_sub / dt,
        antithetic=antithetic,
        seed=int(seed) + 10,
        device=dev,
        dtype=torch.float64,
        return_full_paths=True,
    )
    s_ratio_1y_t, v_1_t, r_1_t = (sim[key][-1] for key in ("s_index", "v", "r"))
    s_ratio_1y_np = s_ratio_1y_t.cpu().numpy()
    int_r = torch.cumsum(sim["r"][:-1] * sim["dt_sub"], dim=0)
    df_grid = torch.exp(-torch.cat([torch.zeros_like(int_r[:1]), int_r]))
    disc_index_t = (df_grid * sim["s_index"]).T  # (n_s, n_sub + 1)

    decrements = _first_year_decrements(policies["x0"], policies["alpha"], dt, n_sub)

    eval_dev = torch.device(pino_model.device) if hasattr(pino_model, "device") else dev
    w0_t = torch.as_tensor(policies["w0"], dtype=torch.float64, device=eval_dev)
    a0_t = torch.as_tensor(policies["a0"], dtype=torch.float64, device=eval_dev)
    fee_decay_t = torch.exp(-torch.as_tensor(policies["alpha"], dtype=torch.float64, device=eval_dev) * dt)
    # psi[:, 3] is the issue age: the PINO hazard already runs on calendar time.
    psi_t = torch.as_tensor(policies["psi"], dtype=torch.float64, device=eval_dev)
    p_surv_t = torch.as_tensor(decrements["survival"], dtype=torch.float64, device=eval_dev)
    # Death benefit net of the fund units it releases, and the gross benefit for reporting.
    w0_notional = policies["w0"] * policies["notional"]
    net_death_t = torch.as_tensor(
        (decrements["death"] - decrements["fund"]) * policies["w0"], dtype=torch.float64, device=eval_dev
    )
    mean_death_pv = float(
        disc_index_t.mean(dim=0).cpu().numpy() @ (decrements["death"] @ w0_notional)
    )
    notional_t = torch.as_tensor(policies["notional"], dtype=torch.float64, device=eval_dev)

    s_ratio_eval = s_ratio_1y_t.to(device=eval_dev, dtype=torch.float64)
    v_1_eval = v_1_t.to(device=eval_dev, dtype=torch.float64)
    r_1_eval = r_1_t.to(device=eval_dev, dtype=torch.float64)
    df_1y_eval = df_grid[-1].to(device=eval_dev, dtype=torch.float64)
    disc_index_eval = disc_index_t.to(device=eval_dev, dtype=torch.float64)

    eval_next_fn = _make_period2_continuation_fn(
        pino_model, dt=dt, n_periods=c.n_periods, batch_size=batch_size, fast_fp32=fast_fp32
    )
    is_stub_fallback = not (
        (hasattr(pino_model, "_value_period") and hasattr(pino_model, "period_nets") and c.n_periods >= 2 and "2" in pino_model.period_nets)
        or hasattr(pino_model, "eval_value")
    )

    scn_chunk = 1 if is_stub_fallback else max(1, min(n_s, max(1, (int(batch_size) * 2) // max(n_p, 1))))
    scn_net_1y = np.empty(n_s, dtype=np.float64)
    regime_counts = np.zeros(4, dtype=np.int64)
    continuing_count = 0
    sum_withdrawal_rate = 0.0

    _sync_if_cuda(eval_dev)
    t0 = time.perf_counter()
    with torch.no_grad():
        for s0 in range(0, n_s, scn_chunk):
            s1 = min(s0 + scn_chunk, n_s)
            ns_c = s1 - s0
            fund_gross = s_ratio_eval[s0:s1, None] * w0_t[None, :]
            w_minus = fund_gross * fee_decay_t[None, :]

            if c.n_periods <= 1:
                g_step_t = psi_t[None, :, 1] * dt
                kappa_t = psi_t[None, :, 2]
                v_opt = terminal_payoff(w_minus, a0_t[None, :], g_step_t, kappa_t)
                gamma_star = torch.zeros_like(w_minus)
                regime = torch.zeros(w_minus.shape, dtype=torch.long, device=eval_dev)
            else:
                a_grid = a0_t[None, :].expand(ns_c, n_p)
                v_grid = v_1_eval[s0:s1, None].expand(ns_c, n_p)
                r_grid = r_1_eval[s0:s1, None].expand(ns_c, n_p)
                psi_grid = psi_t[None, :, :].expand(ns_c, n_p, 5)
                v_opt, gamma_star, regime = apply_impulse_operator_pino(
                    eval_next_fn,
                    w_minus,
                    a_grid,
                    v_grid,
                    r_grid,
                    psi_grid,
                    dt=dt,
                    n_gamma=n_cand,
                    chunk_size=max(n_cand, int(batch_size)),
                )

            # Discounted to t=0: survivors at dt plus first-year deaths, net of the backing fund.
            net_policy = (
                df_1y_eval[s0:s1, None] * p_surv_t[None, :] * (v_opt - fund_gross)
                + disc_index_eval[s0:s1] @ net_death_t
            )
            scn_net_1y[s0:s1] = (net_policy * notional_t[None, :]).sum(dim=1).cpu().numpy()

            reg_flat = regime.reshape(-1)
            for code in range(4):
                regime_counts[code] += int((reg_flat == code).sum().item())
            cont_mask = regime != REGIME_SURRENDER
            n_cont = int(cont_mask.sum().item())
            if n_cont > 0:
                a0_exp = a0_t[None, :].expand(ns_c, n_p)
                wr = gamma_star[cont_mask] / torch.clamp(a0_exp[cont_mask], min=1e-12)
                sum_withdrawal_rate += float(wr.sum().item())
                continuing_count += n_cont

    _sync_if_cuda(eval_dev)
    elapsed_sec = time.perf_counter() - t0

    loss_1y = scn_net_1y - base_net
    loss_s_mult_corr = (
        float(np.corrcoef(loss_1y, s_ratio_1y_np)[0, 1])
        if n_s > 1 and np.std(loss_1y) > 0.0 and np.std(s_ratio_1y_np) > 0.0
        else 0.0
    )
    scr_metrics = compute_scr_metrics(
        scn_net_1y,
        base_nav=base_net,
        base_fund_aum=base_fund_aum,
        n_bootstrap=n_bootstrap,
        seed=seed + 2,
        antithetic=antithetic,
    )

    total_decisions = max(1, n_p * n_s)
    total_valuations = (n_p * n_s * n_cand) if c.n_periods >= 2 else (n_p * n_s)
    regime_fractions = {
        "hold": float(regime_counts[REGIME_HOLD] / total_decisions),
        "guaranteed": float(regime_counts[REGIME_GUARANTEED] / total_decisions),
        "excess": float(regime_counts[REGIME_EXCESS] / total_decisions),
        "surrender": float(regime_counts[REGIME_SURRENDER] / total_decisions),
    }
    mean_withdrawal_rate = (sum_withdrawal_rate / continuing_count) if continuing_count > 0 else 0.0

    return {
        "n_policies": n_p,
        "n_scenarios": n_s,
        "total_valuations": int(total_valuations),
        "elapsed_sec": float(elapsed_sec),
        "action_mode": str(action_mode),
        "stress_horizon_label": "Full 1-year forward-evolved BOF (t=0 -> t=1 with Period-2 optimal control & mortality)",
        "scope_disclaimer": _FORWARD_SCOPE_DISCLAIMER,
        "substeps_per_year": n_sub,
        "mean_first_year_death_benefit_pv": mean_death_pv,
        "base_fund_aum": float(base_fund_aum),
        "base_contract_value": float(base_contract_value),
        "base_net_guarantee_liability": float(base_net),
        "loss_s_mult_corr": float(loss_s_mult_corr),
        "scr_metrics": scr_metrics,
        "scenario_losses": loss_1y,
        "mean_withdrawal_rate": float(mean_withdrawal_rate),
        "surrender_fraction": float(regime_fractions["surrender"]),
        "regime_fractions": regime_fractions,
    }


def run_solvency2_risk_attribution(
    pino_model: Any,
    contract: GMWBContract | None = None,
    hhw_params: HestonHWParams | None = None,
    n_policies: int = 10_000,
    n_scenarios: int = 1_000,
    batch_size: int = 100_000,
    seed: int = 2026,
    device: torch.device | str | None = None,
    ranges: PINOParamRanges | None = None,
    bounds: DomainBounds | None = None,
    fix_portfolio_rho_sv: bool = True,
    n_bootstrap: int = 500,
    longevity_age_shift: float = -3.0,
    fast_fp32: bool | None = None,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Decompose Solvency II SCR across standalone risk drivers, diversification, and 4x4 cohort tail risk."""
    c = contract if contract is not None else GMWBContract()
    hhw = hhw_params if hhw_params is not None else HestonHWParams()
    r_spec = ranges if ranges is not None else PINOParamRanges()
    b_spec = bounds if bounds is not None else DomainBounds()
    dev = get_device() if device is None else torch.device(device)

    policies = generate_portfolio(
        n_policies=n_policies,
        seed=seed,
        ranges=r_spec,
        bounds=b_spec,
        notional_per_policy=float(c.a0),
        fixed_rho_sv=float(hhw.rho_sv) if fix_portfolio_rho_sv else None,
    )
    scenarios = generate_solvency2_scenarios(
        n_scenarios=n_scenarios,
        hhw_params=hhw,
        seed=seed + 1,
        bounds=b_spec,
    )
    n_p = int(policies["w0"].shape[0])
    n_s = int(scenarios["s_mult"].shape[0])
    notional = policies["notional"]

    _sync_if_cuda(dev)
    t0 = time.perf_counter()

    base_prices, base_fund_aum, _, base_net = _evaluate_base_portfolio(
        pino_model, policies, hhw, batch_size=batch_size, fast_fp32=fast_fp32, use_amp=use_amp,
    )

    ones_s = np.ones(n_s, dtype=np.float64)
    zeros_s = np.zeros(n_s, dtype=np.float64)
    v0_s = np.full(n_s, float(hhw.v0), dtype=np.float64)
    r0_s = np.full(n_s, float(hhw.r0), dtype=np.float64)

    factor_scenarios = {
        "equity_only": {
            "s_mult": scenarios["s_mult"],
            "v": v0_s,
            "r": r0_s,
            "dw_shock": scenarios["dw_shock"],
            "dv_shock": zeros_s,
            "dr_shock": zeros_s,
        },
        "vol_only": {
            "s_mult": ones_s,
            "v": scenarios["v"],
            "r": r0_s,
            "dw_shock": zeros_s,
            "dv_shock": scenarios["dv_shock"],
            "dr_shock": zeros_s,
        },
        "rate_only": {
            "s_mult": ones_s,
            "v": v0_s,
            "r": scenarios["r"],
            "dw_shock": zeros_s,
            "dv_shock": zeros_s,
            "dr_shock": scenarios["dr_shock"],
        },
    }

    chunk_sz = max(1, min(n_s, 5_000))
    standalone: dict[str, dict[str, Any]] = {}
    for name, scn_dict in factor_scenarios.items():
        scn_net = _stream_scenario_net_liability(
            pino_model, policies, scn_dict, scenario_chunk_size=chunk_sz, batch_size=batch_size,
            fast_fp32=fast_fp32, use_amp=use_amp,
        )
        standalone[name] = compute_scr_metrics(
            scn_net,
            base_nav=base_net,
            base_fund_aum=base_fund_aum,
            n_bootstrap=n_bootstrap,
            seed=seed + 2,
        )

    # Deterministic longevity shock: shift effective issue age younger -> longer life expectancy.
    policies_long = dict(policies)
    x0_long = np.clip(
        policies["x0"] + float(longevity_age_shift), float(r_spec.x0[0]), float(r_spec.x0[1])
    )
    psi_long = policies["psi"].copy()
    psi_long[:, 3] = x0_long
    policies_long["psi"] = psi_long
    policies_long["x0"] = x0_long
    long_raw = _call_price_portfolio(
        pino_model,
        policies_long,
        _make_base_scenario(hhw),
        batch_size=min(int(batch_size), max(n_p, 1)),
        compute_greeks=False,
        use_amp=use_amp, fast_fp32=fast_fp32,
        period_k=1,
    )
    long_prices = _extract_pino_output(long_raw, n_scenarios=1, n_policies=n_p)["prices"][0]
    stressed_net_long = float(np.sum(long_prices * notional)) - base_fund_aum
    longevity_loss = float(stressed_net_long - base_net)
    standalone["mortality_longevity"] = {
        "var_995": longevity_loss,
        "longevity_loss": longevity_loss,
        "stressed_net_liability": stressed_net_long,
        "base_net_liability": float(base_net),
        "scr_pct_of_aum": float(100.0 * longevity_loss / max(base_fund_aum, 1e-12)),
        "age_shift": float(longevity_age_shift),
    }

    # Combined run + 4x4 Cohort Tail Risk Heatmap on worst 1% of combined scenarios.
    combined_net = _stream_scenario_net_liability(
        pino_model, policies, scenarios, scenario_chunk_size=chunk_sz, batch_size=batch_size,
        fast_fp32=fast_fp32, use_amp=use_amp,
    )
    combined = compute_scr_metrics(
        combined_net,
        base_nav=base_net,
        base_fund_aum=base_fund_aum,
        n_bootstrap=n_bootstrap,
        seed=seed + 2,
    )
    combined_losses = combined_net - base_net
    n_tail = max(1, int(math.ceil(0.01 * n_s)))
    tail_idx = np.argsort(combined_losses)[-n_tail:]
    tail_scenarios = {k: v[tail_idx] for k, v in scenarios.items()}
    tail_raw = _call_price_portfolio(
        pino_model,
        policies,
        tail_scenarios,
        batch_size=int(batch_size),
        compute_greeks=False,
        use_amp=use_amp, fast_fp32=fast_fp32,
        period_k=1,
    )
    tail_prices = _extract_pino_output(tail_raw, n_scenarios=n_tail, n_policies=n_p)["prices"]
    base_net_per_dollar = base_prices - policies["w0"]
    tail_net_per_dollar = tail_prices - tail_scenarios["s_mult"][:, None] * policies["w0"][None, :]
    mean_tail_loss_p = np.mean(tail_net_per_dollar - base_net_per_dollar[None, :], axis=0)

    age_edges = np.linspace(float(r_spec.x0[0]), float(r_spec.x0[1]), 5, dtype=np.float64)
    g_edges = np.linspace(float(r_spec.g[0]), float(r_spec.g[1]), 5, dtype=np.float64)
    age_idx = np.clip(np.searchsorted(age_edges[1:-1], policies["x0"], side="right"), 0, 3)
    g_idx = np.clip(np.searchsorted(g_edges[1:-1], policies["g"], side="right"), 0, 3)

    policy_counts = np.zeros((4, 4), dtype=np.int64)
    sum_tail_loss = np.zeros((4, 4), dtype=np.float64)
    np.add.at(policy_counts, (age_idx, g_idx), 1)
    np.add.at(sum_tail_loss, (age_idx, g_idx), mean_tail_loss_p)
    mean_tail_loss_per_dollar = np.where(
        policy_counts > 0, sum_tail_loss / np.maximum(policy_counts, 1), 0.0
    )

    _sync_if_cuda(dev)
    elapsed_sec = time.perf_counter() - t0

    scr_eq = float(standalone["equity_only"]["var_995"])
    scr_vol = float(standalone["vol_only"]["var_995"])
    scr_rate = float(standalone["rate_only"]["var_995"])
    scr_long = float(standalone["mortality_longevity"]["var_995"])
    combined_scr = float(combined["var_995"])
    sum_market_standalone_scr = scr_eq + scr_vol + scr_rate
    sum_standalone_scr = sum_market_standalone_scr + scr_long
    diversification_benefit_dollars = sum_market_standalone_scr - combined_scr
    diversification_benefit_pct = (
        100.0 * diversification_benefit_dollars / max(sum_market_standalone_scr, 1e-12)
    )

    return {
        "standalone": standalone,
        "combined": combined,
        "sum_market_standalone_scr": float(sum_market_standalone_scr),
        "sum_standalone_scr": float(sum_standalone_scr),
        "combined_scr": float(combined_scr),
        "diversification_benefit_dollars": float(diversification_benefit_dollars),
        "diversification_benefit_pct": float(diversification_benefit_pct),
        "cohort_heatmap": {
            "age_edges": age_edges,
            "g_edges": g_edges,
            "mean_tail_loss_per_dollar": mean_tail_loss_per_dollar,
            "policy_counts": policy_counts,
        },
        "base_fund_aum": float(base_fund_aum),
        "base_net_guarantee_liability": float(base_net),
        "elapsed_sec": float(elapsed_sec),
        "n_policies": n_p,
        "n_scenarios": n_s,
    }


__all__ = [
    "generate_portfolio",
    "generate_solvency2_scenarios",
    "generate_solvency2_scenarios_qmc",
    "run_solvency2_importance_sampling_scr",
    "measure_fp32_vs_fp64_parity",
    "compute_scr_metrics",
    "run_solvency2_benchmark",
    "run_solvency2_streaming",
    "run_solvency2_1yr_forward",
    "run_solvency2_risk_attribution",
]

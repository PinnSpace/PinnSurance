"""IFRS 17 Variable Fee Approach (VFA) valuation & CSM amortization for GMWB portfolios.

Implements actuarially consistent IFRS 17 measurement at initial recognition and
subsequent Contractual Service Margin (CSM) coverage-unit release for heterogeneous
Variable Annuity Guaranteed Minimum Withdrawal Benefit (GMWB) portfolios:

1. **Best Estimate Liability (BEL)**:
   Policy-level fair value at valuation date ``t = 0`` (or ``period_index``),
   ``BEL_i = notional_i * v_norm_i`` in monetary units, with ``BEL = sum_i BEL_i``.
2. **Risk Adjustment (RA)**:
   Derived from the scenario fair-value distribution ``V(s)`` via quantile Value-at-Risk
   (``ra_var_based = max(0, VaR_alpha(V - E[V]))``) and Cost-of-Capital present value
   (``ra_coc_based`` over survival-weighted coverage units), allocated to policies
   non-negatively (``RA_i >= 0``, ``sum_i RA_i == RA``) via tail-contribution weights.
   ``ra_risk_type`` selects what drives the scenarios. ``"market_proxy"`` (default) uses the
   financial market shocks as an illustration only: IFRS 17 B86-B92 define the risk adjustment as
   compensation for *non-financial* risk. ``"non_financial"`` holds the market at its base state
   and uses mortality and lapse/withdrawal shocks.
3. **Non-Offsetting Grouping & Inception Identity**:
   Policies are grouped into 2D cohorts ``(age_edges x g_edges)``. For every cohort ``g``:
       ``FCF_g = BEL_g + RA_g``
       ``Net_Inflow_g = Premium_g - FCF_g``
       ``CSM_g = max(0, Net_Inflow_g)``
       ``Loss_Component_g = max(0, -Net_Inflow_g)``
   Profitable and onerous cohorts are NEVER offset against one another, and the exact
   accounting identity holds at both cohort and portfolio levels:
       ``BEL + RA + CSM - Loss_Component == Premium``
4. **CSM Amortization Schedule**:
   Each profitable cohort ``g`` releases its own CSM over ``year = 1..horizon_years`` in proportion
   to its own in-force survival-weighted coverage units ``CU_{g,t} = sum_{i in g} A_{0,i} S_i(t)``,
   with optional interest accretion via ``discount_rates``. The portfolio schedule is the sum of
   the group schedules.

This is an illustrative bridge. It does not test eligibility for the Variable Fee Approach
(IFRS 17 B101-B109) or adjust the CSM for the entity's share of underlying items, so accretion and
release follow general measurement model mechanics.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import inspect
import math
import time
from typing import Any

import numpy as np
import torch

from pinnsurance.specs import GMWBContract, HestonHWParams, gompertz_mortality, surrender_payoff


# 8-point Gauss-Legendre nodes/weights on [0, 1] for integrating custom mortality_fn.
_GL8_X_STD, _GL8_W_STD = np.polynomial.legendre.leggauss(8)
_GL8_NODES = 0.5 * (_GL8_X_STD + 1.0)
_GL8_WEIGHTS = 0.5 * _GL8_W_STD

_GOMPERTZ_SLOPE_DEFAULT = 0.085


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


def _to_numpy_2d(
    value: Any,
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
        f"Expected price array of shape ({n_scenarios}, {n_policies}) or "
        f"({n_policies}, {n_scenarios}), got shape {arr.shape}."
    )


def _extract_prices(
    raw_output: Any,
    n_scenarios: int,
    n_policies: int,
) -> np.ndarray:
    """Normalize dict or raw-array output from ``price_portfolio_scenarios`` or ``pricer_fn``."""
    if isinstance(raw_output, dict):
        if "prices" not in raw_output:
            raise KeyError("Pricer output dictionary must contain key 'prices'.")
        return _to_numpy_2d(raw_output["prices"], n_scenarios, n_policies)
    return _to_numpy_2d(raw_output, n_scenarios, n_policies)


def _as_1d_float(value: Any, length: int, name: str) -> np.ndarray:
    """Convert scalar or 1D sequence/array/tensor into float64 array of shape ``(length,)``."""
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(length, float(arr.item()), dtype=np.float64)
    arr = arr.reshape(-1)
    if arr.shape[0] == 1 and length > 1:
        return np.full(length, float(arr[0]), dtype=np.float64)
    if arr.shape[0] != length:
        raise ValueError(f"Expected '{name}' of length {length}, got shape {arr.shape}.")
    return arr.astype(np.float64, copy=False)


def _normalize_policies(
    policies: Any,
    contract: GMWBContract,
    hhw: HestonHWParams,
) -> dict[str, np.ndarray]:
    """Normalize heterogeneous policy dict/dataclass into canonical float64 portfolio arrays."""
    if dataclasses.is_dataclass(policies) and not isinstance(policies, type):
        raw: dict[str, Any] = dataclasses.asdict(policies)
    elif isinstance(policies, dict):
        raw = dict(policies)
    else:
        raise TypeError(
            f"policies must be a dict or dataclass matching solvency2 conventions, got {type(policies).__name__}."
        )

    # Infer portfolio size N_p from the first available array-like field.
    n_p: int | None = None
    for key in ("w0", "w", "a0", "a", "psi", "x0", "age", "g", "G", "premium", "notional"):
        if key in raw and raw[key] is not None:
            val = raw[key]
            arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
            if arr.ndim >= 1:
                n_p = int(arr.shape[0])
                break
            elif arr.ndim == 0 and n_p is None:
                n_p = 1
    if n_p is None or n_p < 1:
        raise ValueError("policies must contain at least one policy.")

    psi_in = raw.get("psi")
    psi_arr: np.ndarray | None = None
    if psi_in is not None:
        psi_np = (
            psi_in.detach().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(psi_in, torch.Tensor)
            else np.asarray(psi_in, dtype=np.float64)
        )
        if psi_np.ndim == 1 and psi_np.shape[0] == 5:
            psi_np = np.broadcast_to(psi_np[None, :], (n_p, 5)).copy()
        if psi_np.ndim != 2 or psi_np.shape != (n_p, 5):
            raise ValueError(f"Expected policies['psi'] shape ({n_p}, 5), got {psi_np.shape}.")
        psi_arr = psi_np.astype(np.float64, copy=True)

    w0_raw = raw.get("w0", raw.get("w", float(contract.w0)))
    a0_raw = raw.get("a0", raw.get("a", float(contract.a0_norm)))
    w0 = _as_1d_float(w0_raw, n_p, "w0")
    a0 = _as_1d_float(a0_raw, n_p, "a0")

    alpha_default = psi_arr[:, 0] if psi_arr is not None else float(contract.fee_rate)
    g_default = psi_arr[:, 1] if psi_arr is not None else float(contract.guaranteed_rate)
    kappa_default = psi_arr[:, 2] if psi_arr is not None else float(contract.surrender_penalty)
    x0_default = psi_arr[:, 3] if psi_arr is not None else 65.0
    rho_default = psi_arr[:, 4] if psi_arr is not None else float(hhw.rho_sv)

    alpha = _as_1d_float(raw.get("alpha", alpha_default), n_p, "alpha")
    g = _as_1d_float(raw.get("g", raw.get("G", g_default)), n_p, "g")
    kappa = _as_1d_float(raw.get("kappa", kappa_default), n_p, "kappa")
    x0 = _as_1d_float(raw.get("x0", raw.get("age", x0_default)), n_p, "x0")
    rho_sv = _as_1d_float(raw.get("rho_sv", rho_default), n_p, "rho_sv")

    psi = np.column_stack([alpha, g, kappa, x0, rho_sv]).astype(np.float64)

    notional_raw = raw.get("notional", float(contract.a0))
    notional = _as_1d_float(notional_raw, n_p, "notional")
    if np.any(notional <= 0.0):
        raise ValueError("All policy notionals must be strictly positive.")

    a0_dollars_raw = raw.get("a0_dollars")
    a0_dollars = (
        _as_1d_float(a0_dollars_raw, n_p, "a0_dollars")
        if a0_dollars_raw is not None
        else (notional * a0).astype(np.float64)
    )

    if "premium" in raw and raw["premium"] is not None:
        premium = _as_1d_float(raw["premium"], n_p, "premium")
    else:
        # Initial monetary deposit paid into the VA sub-account (W_0 = w0 * notional).
        premium = (w0 * notional).astype(np.float64)

    maturities_raw = raw.get("maturity", raw.get("maturities", float(contract.maturity)))
    maturities = _as_1d_float(maturities_raw, n_p, "maturities")

    return {
        "w0": w0,
        "a0": a0,
        "psi": psi,
        "alpha": alpha,
        "g": g,
        "kappa": kappa,
        "x0": x0,
        "rho_sv": rho_sv,
        "notional": notional,
        "a0_dollars": a0_dollars,
        "premium": premium,
        "maturities": maturities,
    }


def _normalize_scenarios(
    scenarios: Any,
    hhw: HestonHWParams,
) -> dict[str, np.ndarray]:
    """Normalize scenario dict or 1D/2D array into canonical ``solvency2`` scenario dict."""
    if isinstance(scenarios, dict):
        if "s_mult" not in scenarios:
            raise KeyError("scenarios dict must contain key 's_mult'.")
        s_raw = scenarios["s_mult"]
        s_mult = (
            s_raw.detach().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(s_raw, torch.Tensor)
            else np.asarray(s_raw, dtype=np.float64)
        ).reshape(-1)
        n_s = int(s_mult.shape[0])
        if n_s < 1:
            raise ValueError("scenarios must contain at least one scenario.")
        v = _as_1d_float(scenarios.get("v", float(hhw.v0)), n_s, "v")
        r = _as_1d_float(scenarios.get("r", float(hhw.r0)), n_s, "r")
    else:
        arr = (
            scenarios.detach().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(scenarios, torch.Tensor)
            else np.asarray(scenarios, dtype=np.float64)
        )
        if arr.ndim == 1:
            n_s = int(arr.shape[0])
            if n_s < 1:
                raise ValueError("scenarios array must be non-empty.")
            s_mult = arr.astype(np.float64, copy=False)
            v = np.full(n_s, float(hhw.v0), dtype=np.float64)
            r = np.full(n_s, float(hhw.r0), dtype=np.float64)
        elif arr.ndim == 2:
            n_s, d = int(arr.shape[0]), int(arr.shape[1])
            if n_s < 1 or d < 1:
                raise ValueError(f"scenarios array must be non-empty, got shape {arr.shape}.")
            s_mult = arr[:, 0].astype(np.float64, copy=False)
            v = arr[:, 1].astype(np.float64, copy=False) if d >= 2 else np.full(n_s, float(hhw.v0), dtype=np.float64)
            r = arr[:, 2].astype(np.float64, copy=False) if d >= 3 else np.full(n_s, float(hhw.r0), dtype=np.float64)
        else:
            raise ValueError(f"scenarios array must be 1D or 2D, got shape {arr.shape}.")

    return {
        "s_mult": s_mult,
        "v": v,
        "r": r,
        "dw_shock": np.log(np.clip(s_mult, 1e-12, None)).astype(np.float64),
        "dv_shock": (v - float(hhw.v0)).astype(np.float64),
        "dr_shock": (r - float(hhw.r0)).astype(np.float64),
    }


def generate_nonfinancial_scenarios(
    n_scenarios: int = 1_000,
    seed: int = 2029,
    mortality_vol: float = 0.15,
    mean_lapse: float = 0.03,
    lapse_vol: float = 0.50,
) -> dict[str, np.ndarray]:
    """Draw mortality and lapse shocks for ``ra_risk_type="non_financial"``.

    ``mortality_mult`` is a lognormal multiplier of the Gompertz hazard with mean one, and
    ``lapse_fraction`` an independent lognormal fraction of the contract surrendered at once,
    capped at one. The default sizes are illustrative and not calibrated to experience data.
    """
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive")
    if min(mortality_vol, mean_lapse, lapse_vol) < 0.0:
        raise ValueError("Shock sizes must be nonnegative")
    z = np.random.default_rng(int(seed)).standard_normal((2, int(n_scenarios)))
    return {
        "mortality_mult": np.exp(mortality_vol * z[0] - 0.5 * mortality_vol**2),
        "lapse_fraction": np.minimum(
            mean_lapse * np.exp(lapse_vol * z[1] - 0.5 * lapse_vol**2), 1.0
        ),
    }


def _normalize_nonfinancial_shocks(scenarios: Any) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(mortality_mult, lapse_fraction, supplied)``, with neutral values when absent."""
    keys = ("mortality_mult", "lapse_fraction")
    given = {
        key: np.atleast_1d(np.asarray(scenarios[key], dtype=np.float64)).reshape(-1)
        for key in keys
        if isinstance(scenarios, dict) and scenarios.get(key) is not None
    }
    if given:
        n_s = max(arr.size for arr in given.values())
        if isinstance(scenarios.get("s_mult"), (np.ndarray, torch.Tensor, list, tuple)):
            n_s = len(scenarios["s_mult"])
    elif isinstance(scenarios, dict):
        n_s = int(np.size(scenarios["s_mult"]))
    else:
        n_s = len(scenarios)
    mult = _as_1d_float(given.get(keys[0], 1.0), n_s, keys[0])
    lapse = _as_1d_float(given.get(keys[1], 0.0), n_s, keys[1])
    if not np.all(np.isfinite(mult) & (mult > 0.0)):
        raise ValueError("mortality_mult must be finite and strictly positive")
    if not np.all((lapse >= 0.0) & (lapse <= 1.0)):
        raise ValueError("lapse_fraction must be in [0, 1]")
    return mult, lapse, bool(given)


def _amortize_group_csm(
    csm: float, coverage_units: np.ndarray, accretion_rates: np.ndarray
) -> dict[str, np.ndarray]:
    """Release one group's CSM over its own coverage units ``CU_1..CU_H``.

    Each year accretes interest, then releases ``CU_t / sum_{s >= t} CU_s`` of the balance. The
    last year releases whatever is left.
    """
    h_years = len(coverage_units)
    out = {key: np.zeros(h_years) for key in ("opening", "accretion", "released", "closing")}
    remaining = np.cumsum(coverage_units[::-1])[::-1]
    balance = float(csm)
    for yr in range(h_years):
        out["opening"][yr] = balance
        out["accretion"][yr] = balance * accretion_rates[yr]
        before = balance + out["accretion"][yr]
        if yr == h_years - 1:
            frac = 1.0
        elif remaining[yr] > 1e-12:
            frac = float(np.clip(coverage_units[yr] / remaining[yr], 0.0, 1.0))
        else:
            frac = 0.0
        out["released"][yr] = before * frac
        balance = 0.0 if yr == h_years - 1 else before - out["released"][yr]
        out["closing"][yr] = balance
    return out


def _invoke_pricer(
    pino_model: Any,
    pricer_fn: Callable[..., Any] | None,
    policies: dict[str, np.ndarray],
    scenarios: dict[str, np.ndarray],
    *,
    batch_size: int,
    period_k: int,
) -> np.ndarray:
    """Evaluate normalized policy prices ``(N_s, N_p)`` via ``pricer_fn`` or ``pino_model``."""
    n_s = int(scenarios["s_mult"].shape[0])
    n_p = int(policies["w0"].shape[0])

    if pricer_fn is not None:
        fn = pricer_fn
    elif pino_model is not None and hasattr(pino_model, "price_portfolio_scenarios"):
        fn = pino_model.price_portfolio_scenarios
    elif callable(pino_model):
        fn = pino_model
    else:
        raise ValueError(
            "Either pino_model exposing price_portfolio_scenarios(...) or a callable pricer_fn must be provided."
        )

    kwargs: dict[str, Any] = {}
    if _supports_kwarg(fn, "batch_size"):
        kwargs["batch_size"] = int(batch_size)
    if _supports_kwarg(fn, "compute_greeks"):
        kwargs["compute_greeks"] = False
    if _supports_kwarg(fn, "use_amp"):
        kwargs["use_amp"] = False
    if _supports_kwarg(fn, "period_k"):
        kwargs["period_k"] = int(period_k)

    raw = fn(policies, scenarios, **kwargs)
    return _extract_prices(raw, n_scenarios=n_s, n_policies=n_p)


def compute_survival_coverage_units(
    ages: np.ndarray | Sequence[float] | float,
    maturities: np.ndarray | Sequence[float] | float,
    *,
    mortality_fn: Callable[[Any, Any], Any] | None = None,
    coverage_weights: np.ndarray | Sequence[float] | None = None,
    horizon_years: int | None = None,
) -> np.ndarray:
    """Compute annual in-force survival probabilities (or weighted coverage units) for ``t = 0..T_max``.

    For each policy ``i`` with issue age ``x_{0,i}`` and maturity ``T_i``:
        ``S_i(0) = 1.0``
        ``S_i(t) = exp(-integral_0^t mu(s; x_{0,i}) ds) = prod_{s=0}^{t-1} (1 - q_{x_{0,i}+s})``
    for ``1 <= t <= T_i``, and ``0.0`` for ``t > T_i``.

    When ``mortality_fn is None``, uses the exact closed-form integral of
    :func:`pinnsurance.specs.gompertz_mortality`. When a custom ``mortality_fn(t, age_x0)``
    is supplied, integrates each annual interval ``[s, s+1]`` using 8-point Gauss-Legendre
    quadrature.

    Args:
        ages: Issue age(s) ``x0`` — scalar or 1D array of length ``N_p``.
        maturities: Contract maturity in years — scalar or 1D array of length ``N_p``.
        mortality_fn: Optional hazard rate callable ``(t, age_x0) -> lambda``.
        coverage_weights: Optional coverage weights of shape ``(N_p,)`` or ``(N_p, T_max + 1)``
            to scale survival probabilities into monetary coverage units.
        horizon_years: Optional explicit horizon ``T_max`` (defaults to ``ceil(max(maturities))``).

    Returns:
        Float64 array of shape ``(N_p, T_max + 1)`` for array inputs, or ``(T_max + 1,)``
        when both ``ages`` and ``maturities`` are scalar and ``coverage_weights is None``.
    """
    is_scalar = np.isscalar(ages) and np.isscalar(maturities) and coverage_weights is None
    ages_arr = np.atleast_1d(np.asarray(ages, dtype=np.float64)).reshape(-1)
    mat_arr = np.atleast_1d(np.asarray(maturities, dtype=np.float64)).reshape(-1)

    if ages_arr.size == 1 and mat_arr.size > 1:
        ages_arr = np.full(mat_arr.size, float(ages_arr[0]), dtype=np.float64)
    elif mat_arr.size == 1 and ages_arr.size > 1:
        mat_arr = np.full(ages_arr.size, float(mat_arr[0]), dtype=np.float64)
    elif ages_arr.size != mat_arr.size:
        raise ValueError(
            f"ages (len={ages_arr.size}) and maturities (len={mat_arr.size}) must have matching lengths."
        )

    n_p = int(ages_arr.size)
    if n_p < 1:
        raise ValueError("ages must be non-empty.")
    if np.any(mat_arr < 0.0):
        raise ValueError("maturities must be non-negative.")

    t_max = int(horizon_years) if horizon_years is not None else int(math.ceil(float(np.max(mat_arr))))
    if t_max < 0:
        raise ValueError(f"horizon_years must be >= 0, got {t_max}.")

    t_grid = np.arange(0, t_max + 1, dtype=np.float64)  # (T_max + 1,)
    surv = np.ones((n_p, t_max + 1), dtype=np.float64)

    if t_max > 0:
        if mortality_fn is None:
            # Exact closed-form integral of gompertz_mortality(s, x0) = 0.004 * exp(0.085 * (x0 - 60 + s)).
            lam0 = np.asarray(gompertz_mortality(0.0, ages_arr), dtype=np.float64)[:, None]
            lam_t = np.asarray(
                gompertz_mortality(t_grid[None, 1:], ages_arr[:, None]), dtype=np.float64
            )
            cum_hazard = np.maximum((lam_t - lam0) / _GOMPERTZ_SLOPE_DEFAULT, 0.0)
            surv[:, 1:] = np.exp(-cum_hazard)
        else:
            # 8-point Gauss-Legendre integration over each annual interval [s, s + 1].
            step_starts = np.arange(0, t_max, dtype=np.float64)  # (T_max,)
            quad_t = step_starts[:, None] + _GL8_NODES[None, :]  # (T_max, 8)
            lam_q = np.asarray(
                mortality_fn(quad_t[None, :, :], ages_arr[:, None, None]),
                dtype=np.float64,
            )
            if lam_q.shape != (n_p, t_max, _GL8_NODES.size):
                lam_q = np.broadcast_to(lam_q, (n_p, t_max, _GL8_NODES.size))
            step_hazard = np.maximum(np.tensordot(lam_q, _GL8_WEIGHTS, axes=([2], [0])), 0.0)
            # S(t) = prod_{s=0}^{t-1} (1 - q_{x+s}) where q_{x+s} = 1 - exp(-step_hazard_s).
            one_minus_q = np.exp(-step_hazard)
            surv[:, 1:] = np.cumprod(one_minus_q, axis=1)

    # Zero out periods strictly beyond each contract's maturity.
    beyond_mat = t_grid[None, :] > (mat_arr[:, None] + 1e-12)
    surv = np.where(beyond_mat, 0.0, surv)

    if coverage_weights is not None:
        w_arr = np.asarray(coverage_weights, dtype=np.float64)
        if w_arr.ndim == 1:
            if w_arr.shape[0] != n_p:
                raise ValueError(f"Expected coverage_weights length {n_p}, got {w_arr.shape}.")
            surv = surv * w_arr[:, None]
        elif w_arr.ndim == 2:
            if w_arr.shape != (n_p, t_max + 1):
                raise ValueError(
                    f"Expected coverage_weights shape ({n_p}, {t_max + 1}), got {w_arr.shape}."
                )
            surv = surv * w_arr
        else:
            raise ValueError(f"coverage_weights must be 1D or 2D, got shape {w_arr.shape}.")

    return surv[0] if is_scalar else surv


def _resolve_discount_rates(
    discount_rates: float | Sequence[float] | np.ndarray | None,
    horizon_years: int,
    default_rate: float,
) -> np.ndarray:
    """Resolve annual rate curve of length ``horizon_years``."""
    if discount_rates is None:
        return np.full(horizon_years, float(default_rate), dtype=np.float64)
    if np.isscalar(discount_rates):
        return np.full(horizon_years, float(discount_rates), dtype=np.float64)
    arr = np.asarray(discount_rates, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(horizon_years, float(arr[0]), dtype=np.float64)
    if arr.size != horizon_years:
        raise ValueError(
            f"discount_rates must be scalar or length {horizon_years}, got length {arr.size}."
        )
    return arr.astype(np.float64, copy=False)


def _validate_bin_edges(edges: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(edges, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"{name} must have at least 2 edges, got {arr.size}.")
    if np.any(np.diff(arr) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing, got {arr.tolist()}.")
    return arr


def _assign_cohort_bins(
    values: np.ndarray,
    edges: np.ndarray,
    *,
    value_name: str,
    edges_name: str,
    clip_out_of_range: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign ``values`` to the bins of ``edges`` (last bin closed on the right).

    Returns ``(bin_index, outside_mask)``. Values strictly outside ``[edges[0], edges[-1]]``
    raise ``ValueError`` unless ``clip_out_of_range`` is set, in which case they are placed
    in the nearest end bin. Non-finite values always raise.
    """
    if not np.all(np.isfinite(values)):
        raise ValueError(f"policies['{value_name}'] contains non-finite values.")
    lo, hi = float(edges[0]), float(edges[-1])
    outside = (values < lo) | (values > hi)
    n_out = int(np.sum(outside))
    if n_out > 0 and not clip_out_of_range:
        raise ValueError(
            f"{n_out} of {values.size} policies have '{value_name}' outside {edges_name} range "
            f"[{lo:g}, {hi:g}] (observed [{float(np.min(values)):g}, {float(np.max(values)):g}]). "
            f"Widen {edges_name} to cover the portfolio, or pass clip_out_of_range=True to place "
            "these policies in the end cohorts."
        )
    idx = np.clip(np.searchsorted(edges[1:-1], values, side="right"), 0, edges.size - 2)
    return idx, outside


def run_ifrs17_vfa_valuation(
    pino_model: Any,
    policies: Any,
    scenarios: Any,
    *,
    contract: GMWBContract | None = None,
    confidence_level: float = 0.75,
    ra_method: str = "var_coc",
    coc_rate: float = 0.06,
    horizon_years: int = 10,
    age_edges: Sequence[float] = (55, 62, 69, 76),
    g_edges: Sequence[float] = (0.05, 0.08, 0.11, 0.15),
    chunk_size: int = 250_000,
    period_index: int = 0,
    discount_rates: float | Sequence[float] | np.ndarray | None = None,
    pricer_fn: Callable[..., Any] | None = None,
    seed: int = 2026,
    clip_out_of_range: bool = False,
    ra_risk_type: str = "market_proxy",
) -> dict[str, Any]:
    """Run IFRS 17 Variable Fee Approach (VFA) valuation, cohort grouping, and CSM amortization.

    Args:
        pino_model: Duck-typed model exposing ``price_portfolio_scenarios(policies, scenarios, ...)``
            (or ``None`` when ``pricer_fn`` is provided).
        policies: Portfolio dict or dataclass matching :mod:`pinnsurance.benchmarks.solvency2`
            conventions (keys ``w0``/``w``, ``a0``/``a``, ``x0``/``age``, ``g``/``G``, ``kappa``,
            ``alpha``, ``notional``, optional ``premium``).
        scenarios: Scenario dict (``s_mult``, ``v``, ``r``) or 1D/2D array of risk scenarios.
        contract: Optional :class:`pinnsurance.specs.GMWBContract` for defaults.
        confidence_level: Quantile level ``alpha in (0, 1)`` for VaR-based RA (default ``0.75``).
        ra_method: Active Risk Adjustment method: ``"var_coc"`` (conservative max of VaR and CoC),
            ``"var"``, or ``"coc"``.
        coc_rate: Annual Cost-of-Capital rate for ``ra_coc_based`` (default ``0.06``).
        horizon_years: Number of annual periods for CSM amortization schedule (default ``10``).
        age_edges: Monotonically increasing cohort bin edges for issue age ``x0``.
        g_edges: Monotonically increasing cohort bin edges for guaranteed withdrawal rate ``g``.
        chunk_size: Maximum policy-scenario valuations per chunked pricer call.
        period_index: 0-based valuation period index (``0`` = inception ``t = 0``, maps to ``period_k = 1``).
        discount_rates: Optional annual interest accretion rate(s) for the CSM schedule
            (``None`` defaults to ``0.0`` accretion; CoC discounting falls back to ``r0``).
        pricer_fn: Optional callable fallback ``pricer_fn(policies, scenarios, ...)`` returning
            normalized prices ``(N_s, N_p)`` or dict ``{"prices": ...}``.
        seed: Deterministic seed recorded for reproducibility metadata.
        clip_out_of_range: When ``False`` (default), raise ``ValueError`` if any policy's ``x0`` or
            ``g`` lies strictly outside its cohort edges. When ``True``, place such policies in the
            nearest end cohort; their count is reported as ``n_policies_clipped``.
        ra_risk_type: ``"market_proxy"`` (default) computes the RA from the financial shocks in
            ``scenarios``. ``"non_financial"`` ignores ``s_mult``, ``v`` and ``r`` and uses the
            optional scenario keys ``mortality_mult`` (multiplier of the Gompertz hazard) and
            ``lapse_fraction`` (fraction of each contract surrendered at once for its surrender
            value; by homogeneity also a proportional excess withdrawal). See
            :func:`generate_nonfinancial_scenarios`. Without these keys the RA is zero and
            ``nonfinancial_shocks_supplied`` is False. A hazard multiplier ``m`` is priced as the
            equivalent age shift ``log(m) / 0.085``, limited to the model's trained age range. The
            number of policy-scenario pairs limited this way is ``n_mortality_shifts_clipped``.

    Returns:
        JSON-serializable dictionary with portfolio IFRS 17 bridge, Risk Adjustment details,
        cohort breakdown (list + 2D matrices), and CSM amortization schedule.
    """
    t0 = time.perf_counter()

    if not (0.0 < float(confidence_level) < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")
    if ra_method not in ("var_coc", "var", "coc"):
        raise ValueError(f"ra_method must be 'var_coc', 'var', or 'coc', got {ra_method!r}.")
    if ra_risk_type not in ("market_proxy", "non_financial"):
        raise ValueError(f"ra_risk_type must be 'market_proxy' or 'non_financial', got {ra_risk_type!r}.")
    non_financial = ra_risk_type == "non_financial"
    if float(coc_rate) < 0.0:
        raise ValueError(f"coc_rate must be >= 0, got {coc_rate}.")
    if int(horizon_years) < 1:
        raise ValueError(f"horizon_years must be >= 1, got {horizon_years}.")
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    if int(period_index) < 0:
        raise ValueError(f"period_index must be >= 0, got {period_index}.")

    age_edges_arr = _validate_bin_edges(age_edges, "age_edges")
    g_edges_arr = _validate_bin_edges(g_edges, "g_edges")

    c = contract if contract is not None else getattr(pino_model, "contract", None) or GMWBContract()
    hhw = getattr(pino_model, "hhw_params", None) or HestonHWParams()

    pol = _normalize_policies(policies, contract=c, hhw=hhw)
    shocks_supplied = False
    if non_financial:
        # The market stays at its base state: financial shocks never reach the pricer.
        mort_mult, lapse_frac, shocks_supplied = _normalize_nonfinancial_shocks(scenarios)
        scn = _normalize_scenarios(np.ones(mort_mult.size), hhw=hhw)
    else:
        scn = _normalize_scenarios(scenarios, hhw=hhw)

    n_p = int(pol["w0"].shape[0])
    n_s = int(scn["s_mult"].shape[0])

    # Resolve cohort membership before pricing so uncovered policies fail fast.
    age_idx, age_outside = _assign_cohort_bins(
        pol["x0"],
        age_edges_arr,
        value_name="x0",
        edges_name="age_edges",
        clip_out_of_range=clip_out_of_range,
    )
    g_idx, g_outside = _assign_cohort_bins(
        pol["g"],
        g_edges_arr,
        value_name="g",
        edges_name="g_edges",
        clip_out_of_range=clip_out_of_range,
    )
    n_policies_clipped = int(np.sum(age_outside | g_outside))

    notional = pol["notional"]
    premium_i = pol["premium"]
    period_k = int(period_index) + 1
    h_years = int(horizon_years)

    # 1) Base t=0 (or period_index) fair values: BEL_i = notional_i * v_norm_i
    base_scenario = {
        "s_mult": np.array([1.0], dtype=np.float64),
        "v": np.array([float(hhw.v0)], dtype=np.float64),
        "r": np.array([float(hhw.r0)], dtype=np.float64),
        "dw_shock": np.array([0.0], dtype=np.float64),
        "dv_shock": np.array([0.0], dtype=np.float64),
        "dr_shock": np.array([0.0], dtype=np.float64),
    }
    base_prices_norm = _invoke_pricer(
        pino_model,
        pricer_fn,
        pol,
        base_scenario,
        batch_size=min(int(chunk_size), max(n_p, 1)),
        period_k=period_k,
    )[0]
    bel_i = (base_prices_norm * notional).astype(np.float64)
    bel_total = float(np.sum(bel_i))

    # 2) Chunked scenario valuation:
    # Under IFRS 17 VFA, policyholder segregated fund value W_{s,i} = s_mult_s * w0_i * notional_i
    # is backed by underlying assets; insurer risk exposure is net guarantee liability L_{s,i} = V_{s,i} - W_{s,i}.
    # (When s_mult is constant, L_{s,i} - E[L_i] == V_{s,i} - E[V_i] identically.)
    scn_chunk = max(1, int(chunk_size) // max(n_p, 1))
    v_port_scn = np.empty(n_s, dtype=np.float64)
    l_port_scn = np.empty(n_s, dtype=np.float64)
    sum_l_policy = np.zeros(n_p, dtype=np.float64)
    w0_dollars = (pol["w0"] * notional).astype(np.float64)

    # Keep scenario chunks only if needed for Euler tail allocation; for moderate sizes store directly,
    # otherwise do a lightweight second pass over only the adverse tail scenarios.
    store_full_matrix = (n_s * n_p) <= 2_000_000
    l_scn_matrix = np.empty((n_s, n_p), dtype=np.float64) if store_full_matrix else None

    n_age_clipped = 0
    if non_financial:
        # A hazard multiplier is a shift of the Gompertz issue age. Each distinct multiplier gets
        # its own pricer call, so callables always see the original portfolio size.
        ranges = getattr(pino_model, "param_ranges", None) if pricer_fn is None else None
        surrender_i = notional * surrender_payoff(pol["w0"], pol["a0"], pol["g"] * c.dt, pol["kappa"])
        unique_mult, mult_idx = np.unique(mort_mult, return_inverse=True)
        v_by_mult = np.empty((unique_mult.size, n_p), dtype=np.float64)
        for u, mult in enumerate(unique_mult):
            if mult == 1.0:
                v_by_mult[u] = bel_i
                continue
            target = pol["x0"] + math.log(mult) / _GOMPERTZ_SLOPE_DEFAULT
            shifted = target
            if ranges is not None:
                # Never move a policy that already lies outside the range further from its base.
                shifted = np.clip(
                    target,
                    np.minimum(pol["x0"], ranges.x0[0]),
                    np.maximum(pol["x0"], ranges.x0[1]),
                )
                n_age_clipped += int(np.sum(shifted != target)) * int(np.sum(mult_idx == u))
            pol_u = dict(pol, x0=shifted, psi=pol["psi"].copy())
            pol_u["psi"][:, 3] = shifted
            v_by_mult[u] = notional * _invoke_pricer(
                pino_model, pricer_fn, pol_u, base_scenario,
                batch_size=min(int(chunk_size), max(n_p, 1)), period_k=period_k,
            )[0]

    def _scenario_values(rows: Any) -> tuple[np.ndarray, np.ndarray]:
        """Contract values and net liabilities in dollars, both ``(len(rows), N_p)``."""
        if non_financial:
            # Work with changes from the base value, so unshocked scenarios are exactly zero.
            lapse = lapse_frac[rows][:, None]
            v_dollars = v_by_mult[mult_idx[rows]]
            v_dollars = v_dollars + lapse * (surrender_i[None, :] - v_dollars)
            return v_dollars, v_dollars - bel_i[None, :]
        scn_part = {k: v[rows] for k, v in scn.items()}
        p_norm = _invoke_pricer(
            pino_model, pricer_fn, pol, scn_part, batch_size=int(chunk_size), period_k=period_k
        )
        v_dollars = p_norm * notional[None, :]
        return v_dollars, v_dollars - scn_part["s_mult"][:, None] * w0_dollars[None, :]

    for s0 in range(0, n_s, scn_chunk):
        s1 = min(s0 + scn_chunk, n_s)
        v_dollars, l_dollars = _scenario_values(slice(s0, s1))
        v_port_scn[s0:s1] = np.sum(v_dollars, axis=1)
        l_port_scn[s0:s1] = np.sum(l_dollars, axis=1)
        sum_l_policy += np.sum(l_dollars, axis=0)
        if l_scn_matrix is not None:
            l_scn_matrix[s0:s1] = l_dollars

    mean_v_port = float(np.mean(v_port_scn))
    mean_l_port = float(np.mean(l_port_scn))
    mean_l_policy = sum_l_policy / float(n_s)
    centered_dev = l_port_scn - mean_l_port

    # 3) Risk Adjustment (VaR-based and Cost-of-Capital PV)
    var_alpha = float(np.quantile(centered_dev, float(confidence_level)))
    ra_var_based = float(max(0.0, var_alpha))

    # Survival probabilities for coverage units (both for CoC runoff and CSM amortization)
    surv_mat = compute_survival_coverage_units(
        pol["x0"],
        pol["maturities"],
        horizon_years=h_years,
    )  # (N_p, h_years + 1)
    cu_all_t = np.sum(pol["a0_dollars"][:, None] * surv_mat, axis=0)  # (h_years + 1,)

    # Cost-of-Capital Risk Adjustment PV over survival-weighted coverage units
    scr_proxy = float(max(0.0, np.quantile(centered_dev, 0.995)))
    coc_disc_rates = _resolve_discount_rates(discount_rates, h_years, default_rate=float(hhw.r0))
    disc_factors = np.cumprod(1.0 / np.maximum(1.0 + coc_disc_rates, 1e-12))
    cu0_total = float(cu_all_t[0])
    if cu0_total > 1e-12 and scr_proxy > 0.0:
        runoff_weights = cu_all_t[:h_years] / cu0_total
        ra_coc_based = float(float(coc_rate) * scr_proxy * np.sum(runoff_weights * disc_factors))
    else:
        ra_coc_based = 0.0

    if ra_method == "var":
        ra_total = ra_var_based
    elif ra_method == "coc":
        ra_total = ra_coc_based
    else:  # "var_coc"
        ra_total = float(max(ra_var_based, ra_coc_based))

    # Non-negative exact Euler/tail allocation of RA to policies: RA_i >= 0, sum_i RA_i == RA
    if ra_total <= 0.0:
        ra_i = np.zeros(n_p, dtype=np.float64)
    else:
        tail_mask = centered_dev >= var_alpha - 1e-12
        tail_idx = np.flatnonzero(tail_mask)
        if tail_idx.size == 0:
            tail_idx = np.array([int(np.argmax(centered_dev))], dtype=np.int64)

        if l_scn_matrix is not None:
            tail_mean_policy = np.mean(l_scn_matrix[tail_idx], axis=0)
        else:
            tail_sum = np.zeros(n_p, dtype=np.float64)
            n_tail = int(tail_idx.size)
            for t0_i in range(0, n_tail, scn_chunk):
                idx_c = tail_idx[t0_i : min(t0_i + scn_chunk, n_tail)]
                tail_sum += np.sum(_scenario_values(idx_c)[1], axis=0)
            tail_mean_policy = tail_sum / float(n_tail)

        contrib = np.maximum(tail_mean_policy - mean_l_policy, 0.0)
        contrib_sum = float(np.sum(contrib))
        if contrib_sum > 1e-12:
            ra_weights = contrib / contrib_sum
        else:
            bel_pos = np.maximum(bel_i, 0.0)
            bel_pos_sum = float(np.sum(bel_pos))
            if bel_pos_sum > 1e-12:
                ra_weights = bel_pos / bel_pos_sum
            else:
                ra_weights = np.full(n_p, 1.0 / float(n_p), dtype=np.float64)

        ra_i = (ra_total * ra_weights).astype(np.float64)
        # Ensure exact sum preservation after floating-point rounding.
        ra_diff = ra_total - float(np.sum(ra_i))
        if abs(ra_diff) > 0.0:
            max_idx = int(np.argmax(ra_i))
            ra_i[max_idx] = max(0.0, ra_i[max_idx] + ra_diff)

    # Policy-level fulfilment cash flows and net inflow
    fcf_i = bel_i + ra_i
    net_inflow_i = premium_i - fcf_i

    # 4) Cohort grouping (age_edges x g_edges) — IFRS 17 non-offsetting rule
    n_age_bins = int(age_edges_arr.size - 1)
    n_g_bins = int(g_edges_arr.size - 1)

    mat_n = np.zeros((n_age_bins, n_g_bins), dtype=np.int64)
    mat_prem = np.zeros((n_age_bins, n_g_bins), dtype=np.float64)
    mat_bel = np.zeros((n_age_bins, n_g_bins), dtype=np.float64)
    mat_ra = np.zeros((n_age_bins, n_g_bins), dtype=np.float64)
    mat_csm = np.zeros((n_age_bins, n_g_bins), dtype=np.float64)
    mat_loss = np.zeros((n_age_bins, n_g_bins), dtype=np.float64)
    mat_onerous_ratio = np.zeros((n_age_bins, n_g_bins), dtype=np.float64)
    mat_margin_pct = np.zeros((n_age_bins, n_g_bins), dtype=np.float64)
    mat_is_onerous = np.zeros((n_age_bins, n_g_bins), dtype=bool)

    cohorts: list[dict[str, Any]] = []
    profitable_groups: list[tuple[int, int, float, np.ndarray]] = []
    profitable_group_count = 0
    onerous_group_count = 0

    for a_b in range(n_age_bins):
        age_label = f"[{age_edges_arr[a_b]:.1f}, {age_edges_arr[a_b + 1]:.1f})"
        if a_b == n_age_bins - 1:
            age_label = f"[{age_edges_arr[a_b]:.1f}, {age_edges_arr[a_b + 1]:.1f}]"
        for g_b in range(n_g_bins):
            g_label = f"[{g_edges_arr[g_b]:.3f}, {g_edges_arr[g_b + 1]:.3f})"
            if g_b == n_g_bins - 1:
                g_label = f"[{g_edges_arr[g_b]:.3f}, {g_edges_arr[g_b + 1]:.3f}]"

            mask = (age_idx == a_b) & (g_idx == g_b)
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue

            prem_g = float(np.sum(premium_i[mask]))
            bel_g = float(np.sum(bel_i[mask]))
            ra_g = float(np.sum(ra_i[mask]))
            fcf_g = bel_g + ra_g
            net_g = prem_g - fcf_g
            csm_g = float(max(0.0, net_g))
            loss_g = float(max(0.0, -net_g))
            is_onerous_g = bool(net_g < 0.0)
            onerous_ratio_g = float(np.mean(net_inflow_i[mask] < 0.0))
            margin_pct_g = (100.0 * net_g / prem_g) if abs(prem_g) > 1e-12 else 0.0

            if is_onerous_g:
                onerous_group_count += 1
            else:
                profitable_group_count += 1
                profitable_groups.append((a_b, g_b, csm_g, mask))

            mat_n[a_b, g_b] = cnt
            mat_prem[a_b, g_b] = prem_g
            mat_bel[a_b, g_b] = bel_g
            mat_ra[a_b, g_b] = ra_g
            mat_csm[a_b, g_b] = csm_g
            mat_loss[a_b, g_b] = loss_g
            mat_onerous_ratio[a_b, g_b] = onerous_ratio_g
            mat_margin_pct[a_b, g_b] = margin_pct_g
            mat_is_onerous[a_b, g_b] = is_onerous_g

            cohorts.append(
                {
                    "age_bin_index": int(a_b),
                    "g_bin_index": int(g_b),
                    "age_bin": age_label,
                    "g_bin": g_label,
                    "n_policies": cnt,
                    "premium": prem_g,
                    "bel": bel_g,
                    "ra": ra_g,
                    "fcf": fcf_g,
                    "csm": csm_g,
                    "loss_component": loss_g,
                    "onerous_ratio": onerous_ratio_g,
                    "profitability_margin_pct": float(margin_pct_g),
                    "is_onerous": is_onerous_g,
                }
            )

    # Portfolio totals (summed across cohorts WITHOUT offsetting onerous vs profitable groups)
    premium_total = float(np.sum(premium_i))
    ra_total_sum = float(np.sum(ra_i))
    fcf_total = bel_total + ra_total_sum
    csm_total = float(np.sum(mat_csm))
    loss_component_total = float(np.sum(mat_loss))
    insurance_liability_total = bel_total + ra_total_sum + csm_total

    # Fundamental IFRS 17 identity check: BEL + RA + CSM - Loss_Component == Premium
    identity_lhs = bel_total + ra_total_sum + csm_total - loss_component_total
    offset_check_err = float(abs(identity_lhs - premium_total))
    relative_identity_error = float(offset_check_err / max(abs(premium_total), 1.0))

    # 5) CSM Amortization Schedule over year = 1..horizon_years
    accretion_rates = _resolve_discount_rates(discount_rates, h_years, default_rate=0.0)
    pv_factors = np.cumprod(1.0 + accretion_rates)
    totals = {key: np.zeros(h_years) for key in ("opening", "accretion", "released", "closing")}
    cu_years = np.zeros(h_years, dtype=np.float64)
    group_schedules: list[dict[str, Any]] = []
    group_pv = 0.0
    for a_b, g_b, csm_g, mask in profitable_groups:
        cu_g = np.sum(pol["a0_dollars"][mask, None] * surv_mat[mask, 1 : h_years + 1], axis=0)
        sched = _amortize_group_csm(csm_g, cu_g, accretion_rates)
        # Two independent identities: undiscounted roll-forward and present value of releases.
        errors = [abs(csm_g + sched["accretion"].sum() - sched["released"].sum() - sched["closing"][-1])]
        if np.all(np.abs(pv_factors) > 1e-12):
            pv_g = float(np.sum(sched["released"] / pv_factors))
            group_pv += pv_g
            errors.append(abs(pv_g - csm_g))
        group_schedules.append(
            {
                "age_bin_index": int(a_b),
                "g_bin_index": int(g_b),
                "initial_csm": float(csm_g),
                "coverage_units": cu_g.tolist(),
                "opening_csm": sched["opening"].tolist(),
                "interest_accretion": sched["accretion"].tolist(),
                "csm_released": sched["released"].tolist(),
                "closing_csm": sched["closing"].tolist(),
                "reconciliation_err": float(max(errors) / max(csm_g, 1.0)),
            }
        )
        cu_years += cu_g
        for key, total in totals.items():
            total += sched[key]

    max_group_err = max((grp["reconciliation_err"] for grp in group_schedules), default=0.0)
    total_accretion = float(totals["accretion"].sum())
    total_released = float(totals["released"].sum())
    before_release = totals["opening"] + totals["accretion"]
    csm_schedule: list[dict[str, Any]] = [
        {
            "year": yr + 1,
            "opening_csm": float(totals["opening"][yr]),
            "interest_accretion": float(totals["accretion"][yr]),
            "accretion_rate": float(accretion_rates[yr]),
            "coverage_units": float(cu_years[yr]),
            # Effective portfolio release; each group has its own fraction.
            "release_fraction": (
                float(totals["released"][yr] / before_release[yr])
                if abs(before_release[yr]) > 1e-12
                else float(yr == h_years - 1)
            ),
            "csm_released": float(totals["released"][yr]),
            "closing_csm": float(totals["closing"][yr]),
        }
        for yr in range(h_years)
    ]
    portfolio_err = abs(csm_total + total_accretion - total_released - totals["closing"][-1]) / max(
        csm_total, 1.0
    )

    if non_financial:
        ra_classification = "non_financial_mortality_lapse_ra"
        ra_disclosure = (
            "Uses mortality and lapse/withdrawal shocks at the base market state; financial shocks "
            "are excluded. Expense risk is not modelled."
        )
        if not shocks_supplied:
            ra_disclosure += (
                " No mortality or lapse shocks were supplied, so the RA is zero by construction. "
                "This does not mean that non-financial risk is absent."
            )
    else:
        ra_classification = "illustrative_market_risk_proxy"
        ra_disclosure = (
            "Uses financial market shocks as an illustrative proxy; IFRS 17 B86-B92 requires "
            "non-financial risk."
        )

    elapsed_sec = time.perf_counter() - t0

    return {
        "methodology": "IFRS 17 Variable Fee Approach (VFA)",
        "n_policies": n_p,
        "n_policies_clipped": n_policies_clipped,
        "n_scenarios": n_s,
        "period_index": int(period_index),
        "horizon_years": h_years,
        "confidence_level": float(confidence_level),
        "ra_method": str(ra_method),
        "ra_risk_type": str(ra_risk_type),
        "ra_classification": ra_classification,
        "ra_disclosure": ra_disclosure,
        "nonfinancial_shocks_supplied": bool(shocks_supplied),
        "n_mortality_shifts_clipped": n_age_clipped,
        "vfa_eligibility": "not_assessed_illustrative_gmm_bridge",
        "coc_rate": float(coc_rate),
        "seed": int(seed),
        "elapsed_sec": float(elapsed_sec),
        "monetary_unit_note": "BEL_i = notional_i * v_norm_i; Premium_i in identical monetary units.",
        # Core IFRS 17 Inception Bridge
        "premium": premium_total,
        "bel": bel_total,
        "ra": ra_total_sum,
        "ra_var_based": float(ra_var_based),
        "ra_coc_based": float(ra_coc_based),
        "fcf": float(fcf_total),
        "csm": csm_total,
        "loss_component": loss_component_total,
        "insurance_liability_total": float(insurance_liability_total),
        "offset_check_err": offset_check_err,
        "relative_identity_error": relative_identity_error,
        "profitable_group_count": int(profitable_group_count),
        "onerous_group_count": int(onerous_group_count),
        "mean_scenario_bel": float(mean_v_port),
        "scenario_bel_std": float(np.std(v_port_scn, ddof=1)) if n_s > 1 else 0.0,
        # Cohort Breakdown
        "cohorts": cohorts,
        "cohort_matrix": {
            "age_edges": age_edges_arr.tolist(),
            "g_edges": g_edges_arr.tolist(),
            "n_policies": mat_n.tolist(),
            "premium": mat_prem.tolist(),
            "bel": mat_bel.tolist(),
            "ra": mat_ra.tolist(),
            "csm": mat_csm.tolist(),
            "loss_component": mat_loss.tolist(),
            "onerous_ratio": mat_onerous_ratio.tolist(),
            "profitability_margin_pct": mat_margin_pct.tolist(),
            "is_onerous": mat_is_onerous.tolist(),
        },
        # CSM Amortization Schedule
        "csm_amortization_mode": "per_group",
        "max_group_reconciliation_err": float(max(max_group_err, portfolio_err)),
        "csm_group_schedules": group_schedules,
        "csm_schedule": csm_schedule,
        "csm_amortization_summary": {
            "initial_csm": float(csm_total),
            "total_interest_accretion": float(total_accretion),
            "total_csm_released": float(total_released),
            "pv_csm_released": float(group_pv),
            "final_closing_csm": float(csm_schedule[-1]["closing_csm"]) if csm_schedule else 0.0,
        },
    }


def format_ifrs17_markdown(report: dict[str, Any]) -> str:
    """Format an IFRS 17 VFA valuation report dictionary into concise GitHub-flavored Markdown."""
    lines: list[str] = []
    lines.append("## IFRS 17 VFA Valuation Summary")
    lines.append("")
    lines.append(
        f"- **Policies:** {report.get('n_policies', 0):,} | "
        f"**Scenarios:** {report.get('n_scenarios', 0):,} | "
        f"**RA Method:** `{report.get('ra_method', 'var_coc')}` "
        f"(alpha={float(report.get('confidence_level', 0.75)):.2%}, "
        f"CoC={float(report.get('coc_rate', 0.06)):.2%})"
    )
    lines.append(
        f"- **Groups:** {report.get('profitable_group_count', 0)} profitable, "
        f"{report.get('onerous_group_count', 0)} onerous | "
        f"**Identity Residual:** `{float(report.get('offset_check_err', 0.0)):.3e}` "
        f"(rel `{float(report.get('relative_identity_error', 0.0)):.3e}`)"
    )
    if "ra_disclosure" in report:
        lines.append(f"- **RA basis:** `{report['ra_classification']}`. {report['ra_disclosure']}")
    if "vfa_eligibility" in report:
        lines.append(
            f"- **VFA eligibility:** `{report['vfa_eligibility']}` | "
            f"**CSM amortization:** `{report.get('csm_amortization_mode', 'n/a')}`"
        )
    n_clipped = int(report.get("n_policies_clipped", 0))
    if n_clipped > 0:
        lines.append(
            f"- **Warning:** {n_clipped:,} policies lie outside the cohort edges and were placed "
            "in the nearest end cohort."
        )
    lines.append("")

    # 1. IFRS 17 Accounting Bridge
    lines.append("### Inception Accounting Bridge")
    lines.append("")
    lines.append("| Component | Amount |")
    lines.append("| :--- | ---: |")
    bridge_rows = [
        ("Premium (Initial Consideration)", report.get("premium", 0.0)),
        ("Best Estimate Liability (BEL)", report.get("bel", 0.0)),
        ("Risk Adjustment (RA)", report.get("ra", 0.0)),
        ("  - RA (VaR-based)", report.get("ra_var_based", 0.0)),
        ("  - RA (CoC-based)", report.get("ra_coc_based", 0.0)),
        ("Fulfilment Cash Flows (FCF = BEL + RA)", report.get("fcf", 0.0)),
        ("Contractual Service Margin (CSM)", report.get("csm", 0.0)),
        ("Loss Component (Onerous P&L)", report.get("loss_component", 0.0)),
        ("**Insurance Liability Total (BEL + RA + CSM)**", report.get("insurance_liability_total", 0.0)),
    ]
    for label, val in bridge_rows:
        lines.append(f"| {label} | {float(val):,.2f} |")
    lines.append("")

    # 2. Cohort Breakdown
    cohorts = report.get("cohorts", [])
    if cohorts:
        lines.append("### Cohort Breakdown (Age x Guaranteed Rate)")
        lines.append("")
        lines.append(
            "| Age Bin | G Bin | Policies | Premium | BEL | RA | CSM | Loss Comp. | Margin % | Onerous |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        )
        for ch in cohorts:
            status = "YES" if ch.get("is_onerous") else "No"
            lines.append(
                f"| {ch['age_bin']} | {ch['g_bin']} | {int(ch['n_policies']):,} | "
                f"{float(ch['premium']):,.2f} | {float(ch['bel']):,.2f} | {float(ch['ra']):,.2f} | "
                f"{float(ch['csm']):,.2f} | {float(ch['loss_component']):,.2f} | "
                f"{float(ch['profitability_margin_pct']):.2f}% | {status} |"
            )
        lines.append("")

    # 3. CSM Amortization Schedule
    schedule = report.get("csm_schedule", [])
    if schedule:
        lines.append("### CSM Amortization Schedule (Coverage-Unit Release)")
        lines.append("")
        lines.append(
            "| Year | Opening CSM | Accretion | Coverage Units | Release % | CSM Released | Closing CSM |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in schedule:
            lines.append(
                f"| {int(row['year'])} | {float(row['opening_csm']):,.2f} | "
                f"{float(row['interest_accretion']):,.2f} | {float(row['coverage_units']):,.2f} | "
                f"{100.0 * float(row['release_fraction']):.2f}% | "
                f"{float(row['csm_released']):,.2f} | {float(row['closing_csm']):,.2f} |"
            )
        lines.append("")

    return "\n".join(lines)


__all__ = [
    "compute_survival_coverage_units",
    "generate_nonfinancial_scenarios",
    "run_ifrs17_vfa_valuation",
    "format_ifrs17_markdown",
]

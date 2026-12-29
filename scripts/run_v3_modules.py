"""Run showcase benchmarks for the PinnSurance v3 extended modules.

Sequentially executes:
1. Heston + Hull-White 1F calibration to noisy synthetic quotes, plus an independent
   hybrid Monte Carlo parity check of the implied-volatility formula
1b. Time-dependent Hull-White 1F fit to a humped, inverted synthetic yield curve and caplets
2. SR 11-7 interior PDE residual diagnostics & full Hessian cross-Greeks via
   ``fltorch.forward_operator`` polarization on saved ``fl_pinn_{2d,4d,5d}.pt``
3. IFRS 17 VFA valuation, onerous cohort breakdown, and 10-year CSM amortization
   on the newest available v4, v3 or v2 checkpoint, for an in-force
   portfolio and a new-business cohort, plus importance-sampled Solvency II SCR
4. Systematic ``fltorch`` architecture, solver, preconditioner, geodesic, and
   NTK-balancing ablation against exact ``FD2DSolver``
5. Daily 2D FD and weekly 4D PINN hedging with no-trade bands
5b. Weekly 4D hedging with an added gamma leg, with residual vanna and volga
6. Fair-fee frontier from PINO inverse pricing, and the 4D surrender boundary

Outputs:
    <out-dir>/v3_modules_metrics.json
    <out-dir>/tables/v3_modules_summary.md
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import dataclasses
import gc
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch

from pinnsurance.analysis.higher_greeks import (
    compute_full_hessian_greeks,
    format_sr11_7_report,
    validate_model_pde_sr11_7,
)
from pinnsurance.benchmarks.fltorch_ablation import (
    format_ablation_markdown,
    run_fltorch_ablation,
)
from pinnsurance.benchmarks.ifrs17 import (
    format_ifrs17_markdown,
    run_ifrs17_vfa_valuation,
)
from pinnsurance.benchmarks.solvency2 import (
    generate_portfolio,
    generate_solvency2_scenarios,
)
from pinnsurance.calibration import market_calibrator
from pinnsurance.calibration.market_calibrator import (
    bs_implied_vol,
    calibrate_heston_hw_market,
    generate_synthetic_market_data,
    heston_iv_surface,
    hw1f_zcb_price,
)
from pinnsurance.models.fl_qvi_pinn import FLBackwardQVIPINN
from pinnsurance.models.pino import GMWBPINO
from pinnsurance.sim.paths import simulate_one_period
from pinnsurance.specs import (
    BlackScholesParams,
    DomainBounds,
    GMWBContract,
    HestonHWParams,
    MortalityParams,
    PINOParamRanges,
    set_seed,
)

_IFRS17_AGE_EDGES = (55, 62, 69, 76)
_IFRS17_G_EDGES = (0.05, 0.08, 0.11, 0.15)
_CALIBRATED_PARAM_NAMES = ("v0", "kappa_v", "theta_v", "xi", "rho_sv", "kappa_r", "theta_r", "sigma_r")


def _json_sanitize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return _json_sanitize(obj.detach().cpu().tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if hasattr(obj, "to_dict"):
        return _json_sanitize(obj.to_dict())
    return str(obj)


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    return name in inspect.signature(fn).parameters


def _supported_kwargs(fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    """Keep only the keyword arguments that ``fn`` accepts."""
    return {name: value for name, value in kwargs.items() if _accepts_kwarg(fn, name)}


def _find_pino_checkpoint(
    out_dir: Path, names: tuple[str, ...] = ("pino_4d_v4.pt", "pino_4d_v3.pt", "pino_4d.pt")
) -> Path | None:
    """Return the first existing checkpoint, newest model generation first."""
    paths = (out_dir / "checkpoints" / name for name in names)
    return next((path for path in paths if path.exists()), None)


def _load_pino(ckpt_path: Path, device: torch.device) -> Any:
    if ckpt_path.name == "pino_4d_v4.pt":
        from pinnsurance.models.pino_v4 import FLParametricPINO

        # load() restores the saved baseline_mode, including the built-in hw_gompertz baseline.
        return FLParametricPINO.load(ckpt_path, device=device)
    return GMWBPINO.load(ckpt_path, device=device)


def _mc_call_samples(
    params: HestonHWParams, maturity: float, strike: float, n_paths: int, substeps_per_year: int, seed: int
) -> np.ndarray:
    """Discounted call payoffs, one value per antithetic pair, for spot 1 and no fee or mortality.

    The discounted stock has mean exactly 1 in the simulated scheme, so it is used as a
    control variate.
    """
    ones = torch.ones(n_paths, dtype=torch.float64)
    sim = simulate_one_period(
        dim=4,
        w=ones,
        a=ones,
        t_start=0.0,
        dt=maturity,
        params=params,
        n_substeps=max(1, round(substeps_per_year * maturity)),
        antithetic=True,
        seed=seed,
        device="cpu",
        dtype=torch.float64,
        alpha=0.0,
    )
    disc, stock = sim["discount_survival"].numpy(), sim["w"].numpy()
    half = n_paths // 2
    payoff = disc * np.maximum(stock - strike, 0.0)
    control = disc * stock - 1.0
    payoff = 0.5 * (payoff[:half] + payoff[half:])
    control = 0.5 * (control[:half] + control[half:])
    beta = np.cov(payoff, control)[0, 1] / np.var(control, ddof=1)
    return payoff - beta * control


def _iv_and_vega(price: float, strike: float, maturity: float, zero_yield: float) -> tuple[float, float]:
    """Black-Scholes implied volatility and vega for spot 1 and no dividends."""
    iv = float(bs_implied_vol(price, 1.0, strike, maturity, zero_yield, 0.0))
    sd = iv * math.sqrt(maturity)
    d1 = (-math.log(strike) + zero_yield * maturity) / sd + 0.5 * sd
    return iv, math.sqrt(maturity / (2.0 * math.pi)) * math.exp(-0.5 * d1 * d1)


def run_hybrid_mc_parity(
    params: HestonHWParams,
    seed: int,
    n_paths: int = 60_000,
    substeps_per_year: int = 24,
    maturities: tuple[float, ...] = (1.0, 3.0, 5.0),
    strike: float = 1.0,
) -> dict[str, Any]:
    """Compare pure Heston and hybrid H1-HW implied vols with a full Heston + HW1F simulation.

    Besides the direct MC implied vol, the rate-variance uplift is estimated against a twin
    simulation with ``sigma_r = 0`` on the same random numbers. That difference has a much
    smaller standard error than either level.
    """
    if n_paths < 4 or n_paths % 2 != 0:
        raise ValueError(f"n_paths must be even and >= 4, got {n_paths}.")
    t0 = time.perf_counter()
    hybrid_iv_fn = getattr(market_calibrator, "heston_hw_iv_surface", None)
    twin = dataclasses.replace(params, sigma_r=0.0)
    strikes = np.array([strike], dtype=np.float64)
    heston_args = (params.v0, params.kappa_v, params.theta_v, params.xi, params.rho_sv)

    def _zero_yield(p: HestonHWParams, mat: float) -> float:
        return -math.log(hw1f_zcb_price(p.r0, p.kappa_r, p.theta_r, p.sigma_r, 0.0, mat)) / mat

    rows: list[dict[str, Any]] = []
    for i, mat in enumerate(maturities):
        y_hyb, y_twin = _zero_yield(params, mat), _zero_yield(twin, mat)
        mats = np.array([mat], dtype=np.float64)
        pure_iv = float(heston_iv_surface(1.0, strikes, mats, y_hyb, 0.0, *heston_args)[0, 0])
        hybrid_iv = (
            float(
                hybrid_iv_fn(
                    1.0, strikes, mats, y_hyb, 0.0, *heston_args,
                    kappa_r=params.kappa_r, sigma_r=params.sigma_r, rho_sr=params.rho_sr,
                )[0, 0]
            )
            if hybrid_iv_fn is not None
            else None
        )
        x_hyb = _mc_call_samples(params, mat, strike, n_paths, substeps_per_year, seed + i)
        x_twin = _mc_call_samples(twin, mat, strike, n_paths, substeps_per_year, seed + i)
        mc_iv, vega = _iv_and_vega(float(x_hyb.mean()), strike, mat, y_hyb)
        twin_iv, twin_vega = _iv_and_vega(float(x_twin.mean()), strike, mat, y_twin)
        root_n = math.sqrt(x_hyb.size)
        se = float(np.std(x_hyb, ddof=1)) / vega / root_n
        uplift_se = float(np.std(x_hyb / vega - x_twin / twin_vega, ddof=1)) / root_n
        uplift = mc_iv - twin_iv
        row: dict[str, Any] = {
            "maturity": float(mat),
            "strike": float(strike),
            "pure_heston_iv": pure_iv,
            "hybrid_h1hw_iv": hybrid_iv,
            "mc_iv": mc_iv,
            "mc_iv_se_bps": 1e4 * se,
            "pure_minus_mc_bps": 1e4 * (pure_iv - mc_iv),
            "hybrid_minus_mc_bps": None if hybrid_iv is None else 1e4 * (hybrid_iv - mc_iv),
            "formula_uplift_bps": None if hybrid_iv is None else 1e4 * (hybrid_iv - pure_iv),
            "mc_uplift_bps": 1e4 * uplift,
            "mc_uplift_se_bps": 1e4 * uplift_se,
        }
        rows.append(row)
        hyb_txt = "n/a" if hybrid_iv is None else f"{1e4 * hybrid_iv:.1f}"
        form_txt = "n/a" if hybrid_iv is None else f"{row['formula_uplift_bps']:.1f}"
        print(
            f"[v3: hybrid MC] T={mat:g}: IV bps pure={1e4 * pure_iv:.1f}, hybrid={hyb_txt}, "
            f"MC={1e4 * mc_iv:.1f} +/- {row['mc_iv_se_bps']:.1f} | uplift bps formula={form_txt}, "
            f"MC={row['mc_uplift_bps']:.1f} +/- {row['mc_uplift_se_bps']:.1f}",
            flush=True,
        )
    return {
        "params": params.to_dict(),
        "n_paths": int(n_paths),
        "antithetic": True,
        "substeps_per_year": int(substeps_per_year),
        "seed": int(seed),
        "hybrid_formula_available": hybrid_iv_fn is not None,
        "rows": rows,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def _calibration_limitations(hybrid: bool) -> list[str]:
    return [
        "The rate curve is Vasicek (constant theta_r), so it cannot fit an arbitrary initial yield curve.",
        "The calibration errors are a round trip: the same formula generates and fits the quotes. They "
        "measure noise and identifiability, not the error of the formula against the simulated SDE.",
        (
            "The equity fit uses the H1-HW hybrid approximation, which replaces sqrt(v_t) by its "
            "expectation in the equity-rate covariance."
            if hybrid
            else "The equity fit is pure Heston on deterministic yields and ignores stochastic-rate variance."
        ),
        "The Monte Carlo parity check is the evidence on SDE error. It covers one parameter set and one "
        "strike, and includes time-discretization error from the Euler variance scheme.",
    ]


def run_calibration_showcase(
    seed: int, iv_noise_bps: float = 2.0, n_mc_paths: int = 60_000
) -> dict[str, Any]:
    true_params = HestonHWParams()
    # Generator and calibrator must use the same model, so enable the hybrid only if both support it.
    hybrid = all(
        _accepts_kwarg(fn, "hybrid_rate_variance")
        for fn in (generate_synthetic_market_data, calibrate_heston_hw_market)
    )
    hybrid_kwargs: dict[str, Any] = {"hybrid_rate_variance": True} if hybrid else {}
    data = generate_synthetic_market_data(
        true_params, spot=1.0, q=0.0, iv_noise_bps=iv_noise_bps, seed=seed, **hybrid_kwargs
    )
    guess = {
        "v0": true_params.v0 * 1.35,
        "kappa_v": true_params.kappa_v * 0.70,
        "theta_v": true_params.theta_v * 1.25,
        "xi": true_params.xi * 0.80,
        "rho_sv": min(0.5, true_params.rho_sv + 0.20),
        "kappa_r": true_params.kappa_r * 0.70,
        "theta_r": true_params.theta_r + 0.010,
        "sigma_r": true_params.sigma_r * 1.40,
    }
    res = calibrate_heston_hw_market(
        spot=data["spot"],
        q=data["q"],
        maturities=data["maturities"],
        strikes=data["strikes"],
        market_ivs=data["market_ivs"],
        zcb_maturities=data["zcb_maturities"],
        market_zcb_prices=data["market_zcb_prices"],
        caplet_resets=data["caplet_resets"],
        caplet_pays=data["caplet_pays"],
        caplet_rates=data["caplet_rates"],
        caplet_prices=data["caplet_prices"],
        rho_sr=true_params.rho_sr,
        rho_vr=true_params.rho_vr,
        initial_guess=guess,
        r0=true_params.r0,
        **hybrid_kwargs,
    )
    recovery: dict[str, dict[str, float]] = {}
    for name in _CALIBRATED_PARAM_NAMES:
        true_val, fit_val = float(getattr(true_params, name)), float(getattr(res["params"], name))
        recovery[name] = {
            "true": true_val,
            "calibrated": fit_val,
            "error": fit_val - true_val,
            "relative_error_pct": 100.0 * (fit_val - true_val) / abs(true_val),
        }

    out = {
        "true_params": true_params.to_dict(),
        "initial_guess": guess,
        "calibrated_params": res["params"].to_dict(),
        "parameter_recovery": recovery,
        "iv_noise_bps": float(iv_noise_bps),
        "hybrid_rate_variance": hybrid,
        "noisy_iv_rmse_bps": res["iv_rmse_bps"],
        "noisy_iv_max_abs_bps": res["iv_max_abs_bps"],
        "zcb_rmse_bps": res["zcb_rmse_bps"],
        "caplet_rmse_bps": res["caplet_rmse_bps"],
        "rate_variance_adj_bps": res.get("rate_variance_adj_bps"),
        "feller_ratio": res["feller_ratio"],
        "min_corr_eig": res["min_corr_eig"],
        "success": res["success"],
        "nfev_hw": res["nfev_hw"],
        "nfev_heston": res["nfev_heston"],
        "runtime_s": res["runtime_s"],
        "n_maturities": int(len(data["maturities"])),
        "n_strikes": int(len(data["strikes"])),
        "n_zcbs": int(len(data["zcb_maturities"])),
        "n_caplets": int(len(data["caplet_resets"])),
    }
    print(
        f"[v3: calibration] noise={iv_noise_bps:g} bps, hybrid={hybrid}, "
        f"noisy IV RMSE={out['noisy_iv_rmse_bps']:.3f} bps (max {out['noisy_iv_max_abs_bps']:.3f} bps), "
        f"Feller={out['feller_ratio']:.3f}, elapsed={out['runtime_s']:.2f}s",
        flush=True,
    )
    print(
        "[v3: calibration] parameter errors vs truth: "
        + ", ".join(f"{k}={v['error']:+.2e} ({v['relative_error_pct']:+.2f}%)" for k, v in recovery.items()),
        flush=True,
    )
    out["hybrid_mc_parity"] = run_hybrid_mc_parity(true_params, seed=seed, n_paths=n_mc_paths)
    out["model_limitations"] = _calibration_limitations(hybrid)
    out["calibrator_model_limitations"] = res.get("model_limitations")
    return out


def format_calibration_markdown(calib: Mapping[str, Any]) -> str:
    """Render the calibration showcase: noisy fit, parameter recovery, MC parity and limitations."""
    model = "hybrid H1-HW" if calib["hybrid_rate_variance"] else "pure Heston"
    parity = calib["hybrid_mc_parity"]
    lines = [
        f"- **Quotes:** {calib['n_maturities']} x {calib['n_strikes']} synthetic implied vols with "
        f"`{calib['iv_noise_bps']:g} bps` Gaussian noise | **Equity model:** {model}",
        f"- **Fit to noisy quotes:** IV RMSE `{calib['noisy_iv_rmse_bps']:.3f} bps` "
        f"(max `{calib['noisy_iv_max_abs_bps']:.3f} bps`)",
        f"- **Feller Ratio:** `{calib['feller_ratio']:.4f}` | **Min Corr Eig:** `{calib['min_corr_eig']:.5f}` "
        f"| **Runtime:** `{calib['runtime_s']:.2f}s`",
        "",
        "### Parameter Recovery",
        "",
        "Zero-coupon bond and caplet quotes are noise-free, so the rate parameters are recovered almost exactly.",
        "",
        "| Parameter | True | Calibrated | Error | Relative error |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in calib["parameter_recovery"].items():
        lines.append(
            f"| `{name}` | {row['true']:.5f} | {row['calibrated']:.5f} | {row['error']:+.2e} "
            f"| {row['relative_error_pct']:+.2f}% |"
        )

    def _num(value: float | None, scale: float = 1.0) -> str:
        return "n/a" if value is None else f"{scale * value:.1f}"

    lines.extend(
        [
            "",
            "### Hybrid Monte Carlo Parity",
            "",
            f"Full Heston + HW1F simulation at the true parameters: {parity['n_paths']:,} antithetic paths, "
            f"{parity['substeps_per_year']} substeps per year. Uplift is the implied-vol increase caused by "
            "stochastic rates; the MC uplift uses a `sigma_r = 0` twin run on the same random numbers. "
            "All values except `T` and `K` are in bps, with one standard error after `±`.",
            "",
            "| T | K | Pure Heston IV | Hybrid IV | MC IV | Hybrid − MC | Formula uplift | MC uplift |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in parity["rows"]:
        lines.append(
            f"| {row['maturity']:g} | {row['strike']:g} | {_num(row['pure_heston_iv'], 1e4)} "
            f"| {_num(row['hybrid_h1hw_iv'], 1e4)} | {_num(row['mc_iv'], 1e4)} ± {row['mc_iv_se_bps']:.1f} "
            f"| {_num(row['hybrid_minus_mc_bps'])} | {_num(row['formula_uplift_bps'])} "
            f"| {row['mc_uplift_bps']:.1f} ± {row['mc_uplift_se_bps']:.1f} |"
        )
    lines.extend(["", "### Model Limitations", ""])
    lines.extend(f"- {item}" for item in calib["model_limitations"])
    return "\n".join(lines)


def run_yield_curve_showcase(seed: int, caplet_noise_bps: float = 0.1) -> dict[str, Any]:
    """Fit a time-dependent HW1F model to a humped, inverted synthetic curve and noisy caplets."""
    from pinnsurance.calibration.yield_curve_hw import (
        TimeDependentHW1F,
        ZeroCurve,
        calibrate_hw1f_to_curve_and_caplets,
    )

    t0 = time.perf_counter()
    # Nelson-Siegel yields: 4.3% at the short end, a hump near two years, then a decline towards 3.6%.
    mats = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    x = mats / 1.5
    loading = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0.0)
    zero_rates = 0.036 + 0.007 * loading + 0.030 * (loading - np.exp(-x))
    market_discounts = np.exp(-mats * zero_rates)
    curve = ZeroCurve.from_zero_rates(mats, zero_rates)

    true_kappa, true_sigma = 0.12, 0.011
    truth = TimeDependentHW1F(curve, true_kappa, true_sigma)
    tenor = 0.5
    contracts = []
    for reset in (1.0, 2.0, 3.0, 5.0, 7.0, 9.0):
        forward = (curve.discount(reset) / curve.discount(reset + tenor) - 1.0) / tenor
        contracts.extend((reset, reset + tenor, forward + shift) for shift in (-0.005, 0.0, 0.005))
    clean = np.array([truth.caplet_price(*c) for c in contracts])
    noise = np.random.default_rng(seed).normal(0.0, 1e-4 * caplet_noise_bps, clean.size)
    resets, pays, strikes = (np.array(col) for col in zip(*contracts))
    fit = calibrate_hw1f_to_curve_and_caplets(
        curve, resets, pays, strikes, np.maximum(clean + noise, 0.0)
    )
    model = fit["model"]
    model_discounts = np.array([model.zcb_price(0.0, float(T), model.r0) for T in mats])
    curve_err = float(np.max(np.abs(model_discounts - market_discounts)))
    fitted = np.array([model.caplet_price(*c) for c in contracts])

    out: dict[str, Any] = {
        "maturities": mats,
        "market_zero_rates": zero_rates,
        "r0": model.r0,
        "true_params": {"kappa_r": true_kappa, "sigma_r": true_sigma},
        "kappa_r": fit["kappa_r"],
        "sigma_r": fit["sigma_r"],
        "success": fit["success"],
        "n_caplets": len(contracts),
        "caplet_noise_bps": float(caplet_noise_bps),
        "caplet_rmse_bps": 1e4 * fit["rmse"],
        "caplet_rmse_vs_clean_bps": 1e4 * float(np.sqrt(np.mean((fitted - clean) ** 2))),
        "max_curve_abs_error": curve_err,
        "curve_tolerance": 1e-13,
        "curve_reproduced": curve_err < 1e-13,
        "effective_theta_r": None,
        "hhw_bridge": None,
    }
    horizon = 10.0
    if hasattr(model, "effective_theta_r"):
        out["effective_theta_r"] = {str(h): model.effective_theta_r(h) for h in (5.0, horizon)}
    if hasattr(model, "to_hhw_params"):
        params = model.to_hhw_params(horizon=horizon)
        # A constant theta_r matches the horizon only, so measure what it loses elsewhere.
        yields = np.array(
            [
                -math.log(hw1f_zcb_price(params.r0, params.kappa_r, params.theta_r, params.sigma_r, 0.0, T)) / T
                for T in mats[1:]
            ]
        )
        error_bps = 1e4 * (yields - zero_rates[1:])
        out["hhw_bridge"] = {
            "horizon": horizon,
            "params": params.to_dict(),
            "horizon_zero_rate_error_bps": float(error_bps[mats[1:] == horizon][0]),
            "max_abs_zero_rate_error_bps": float(np.max(np.abs(error_bps))),
        }
    out["elapsed_sec"] = float(time.perf_counter() - t0)
    print(
        f"[v3: yield curve] max curve error={curve_err:.2e} (< 1e-13: {out['curve_reproduced']}), "
        f"caplet RMSE={out['caplet_rmse_bps']:.4f} bps, kappa_r={out['kappa_r']:.4f}, "
        f"sigma_r={out['sigma_r']:.5f}, elapsed={out['elapsed_sec']:.2f}s",
        flush=True,
    )
    return out


def format_yield_curve_markdown(report: Mapping[str, Any]) -> str:
    """Render the curve fit, caplet fit and constant-parameter projection."""
    true = report["true_params"]
    status = "within" if report["curve_reproduced"] else "**outside**"
    lines = [
        f"- **Curve:** {len(report['maturities'])} synthetic zero rates, "
        f"{report['market_zero_rates'][0]:.2%} at the short end, peak {max(report['market_zero_rates']):.2%}, "
        f"{report['market_zero_rates'][-1]:.2%} at {report['maturities'][-1]:g} years.",
        f"- **Curve reproduction:** max discount-factor error `{report['max_curve_abs_error']:.2e}`, {status} "
        f"the `{report['curve_tolerance']:.0e}` tolerance. The model fits the curve by construction, so this "
        "checks the implementation, not predictive accuracy.",
        f"- **Caplets:** {report['n_caplets']} quotes with `{report['caplet_noise_bps']:g} bps` of notional noise. "
        f"RMSE `{report['caplet_rmse_bps']:.4f} bps` against the quotes and "
        f"`{report['caplet_rmse_vs_clean_bps']:.4f} bps` against the noise-free prices.",
        f"- **Parameters (fitted / true):** `kappa_r` {report['kappa_r']:.5f} / {true['kappa_r']:.5f}, "
        f"`sigma_r` {report['sigma_r']:.5f} / {true['sigma_r']:.5f}. The same model generates and fits the quotes.",
    ]
    if report["effective_theta_r"]:
        thetas = ", ".join(f"{float(h):g} years {v:.4%}" for h, v in report["effective_theta_r"].items())
        lines.append(f"- **Effective constant `theta_r` by horizon:** {thetas}.")
    bridge = report["hhw_bridge"]
    if bridge:
        lines.append(
            f"- **Constant-parameter projection for the 4D solvers:** zero-rate error "
            f"`{bridge['horizon_zero_rate_error_bps']:.1e} bps` at the {bridge['horizon']:g}-year horizon and up "
            f"to `{bridge['max_abs_zero_rate_error_bps']:.1f} bps` at the other maturities."
        )
    return "\n".join(lines)


def run_sr11_7_showcase(
    out_dir: Path,
    device: torch.device,
    seed: int,
    n_points: int = 512,
    t_eval: float = 0.5,
) -> tuple[dict[str, Any], list[str]]:
    ckpt_dir = out_dir / "checkpoints"
    bounds = DomainBounds()
    contract = GMWBContract()
    bs = BlackScholesParams()
    hhw = HestonHWParams()
    mort = MortalityParams()

    results: dict[str, Any] = {}
    md_sections: list[str] = []

    specs = (
        ("2d", 2, ckpt_dir / "fl_pinn_2d.pt", [contract.dt - t_eval, 1.0, 1.0]),
        ("4d", 4, ckpt_dir / "fl_pinn_4d.pt", [contract.dt - t_eval, 1.0, 1.0, hhw.v0, hhw.r0]),
        ("5d", 5, ckpt_dir / "fl_pinn_5d.pt", [contract.dt - t_eval, 1.0, 1.0, hhw.v0, hhw.r0, mort.mu0]),
    )
    for label, dim, ckpt_path, atm_coords in specs:
        if not ckpt_path.exists():
            print(f"[v3: sr11_7] Skipping {label} (missing {ckpt_path})", flush=True)
            continue
        t0 = time.perf_counter()
        model = FLBackwardQVIPINN.load(ckpt_path, device=device)
        net = model.period_nets["1"]

        def _make_period_fn(n: Any) -> Any:
            assert not n.use_put_baseline, "Period 1 must use linear asymptotic baseline for Jet eval"

            def _fn(coords: torch.Tensor) -> torch.Tensor:
                base = n.slope * torch.exp(-n.alpha * coords[:, 0:1]) * coords[:, 1:2]
                return base + n.correction_from_x(coords)

            return _fn

        _period_fn = _make_period_fn(net)

        diag = validate_model_pde_sr11_7(
            _period_fn,
            dim=dim,
            t_eval=t_eval,
            bounds=bounds,
            contract=contract,
            bs_params=bs,
            hhw_params=hhw,
            mort_params=mort,
            n_points=n_points,
            seed=seed + dim,
            device=device,
            dtype=torch.float64,
            period_t_end=float(contract.dt),
        )
        x_atm = torch.tensor([atm_coords], dtype=torch.float64, device=device)
        greeks_raw = compute_full_hessian_greeks(
            _period_fn,
            x_atm,
            dim=dim,
            tau_idx=0,
            include_tau=True,
            device=device,
            dtype=torch.float64,
        )
        greeks_atm = {k: float(v[0].item()) for k, v in greeks_raw.items()}
        elapsed = time.perf_counter() - t0
        diag["atm_hessian_greeks"] = greeks_atm
        diag["checkpoint"] = str(ckpt_path)
        diag["elapsed_sec"] = float(elapsed)
        results[label] = diag
        md_sections.append(f"### SR 11-7 Validation — {label.upper()} (`t={t_eval}`)\n\n" + format_sr11_7_report(diag))
        print(
            f"[v3: sr11_7 {label}] PDE RMS={diag['pde_residual_rms']:.3e}, "
            f"rel RMS={diag['relative_residual_rms']:.3e}, max={diag['pde_residual_max_abs']:.3e}, "
            f"delta={greeks_atm['delta']:.4f}, gamma={greeks_atm['gamma']:.4f}, "
            f"elapsed={elapsed:.2f}s",
            flush=True,
        )
        del model, net
        _cleanup()

    return results, md_sections


def generate_new_business_portfolio(
    n_policies: int,
    seed: int,
    rho_sv: float,
    ranges: PINOParamRanges,
    front_load: float = 0.0,
) -> dict[str, np.ndarray]:
    """New policies at issue (``w0 = a0 = 1``) with fees near the top of the PINO training range.

    ``alpha`` starts at 2.5% and is capped at ``ranges.alpha[1]``, because the PINO is not
    trained beyond it. ``front_load`` is an up-front sales charge as a fraction of the account
    value: the policyholder pays ``(1 + front_load) * notional`` and ``notional`` is invested.
    """
    if front_load < 0.0:
        raise ValueError(f"front_load must be >= 0, got {front_load}.")
    n = int(n_policies)
    rng = np.random.default_rng(int(seed))
    # Column order must match PINOParamRanges: (alpha, g, kappa, x0, rho_sv).
    psi = np.column_stack(
        [
            rng.uniform(0.025, ranges.alpha[1], n),
            rng.uniform(0.05, 0.10, n),
            rng.uniform(0.10, 0.18, n),
            rng.uniform(55.0, 75.0, n),
            np.full(n, float(rho_sv)),
        ]
    )
    low, high = ranges.as_bounds()
    if np.any(psi < low) or np.any(psi > high):
        raise ValueError("New-business parameters fall outside the PINO training ranges.")
    notional = np.full(n, 100.0)
    policies = {
        "w0": np.ones(n),
        "a0": np.ones(n),
        "psi": psi,
        "alpha": psi[:, 0].copy(),
        "g": psi[:, 1].copy(),
        "kappa": psi[:, 2].copy(),
        "x0": psi[:, 3].copy(),
        "rho_sv": psi[:, 4].copy(),
        "notional": notional,
    }
    if front_load > 0.0:
        policies["premium"] = notional * (1.0 + front_load)
    return policies


def run_ifrs17_showcase(
    out_dir: Path,
    device: torch.device,
    seed: int,
    n_policies: int = 1000,
    n_scenarios: int = 500,
    new_business_load: float = 0.05,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Value the in-force portfolio and the new-business cohort.

    Return reports and Markdown for both cohorts and the Solvency II SCR estimate.
    """
    ckpt_path = _find_pino_checkpoint(out_dir)
    if ckpt_path is None:
        print("[v3: ifrs17] Skipping (no pino_4d checkpoint found)", flush=True)
        return {"ifrs17": {}, "ifrs17_new_business": {}}, {"ifrs17": "", "ifrs17_new_business": ""}

    hhw = HestonHWParams()
    contract = GMWBContract()
    pino = _load_pino(ckpt_path, device)
    scenarios = generate_solvency2_scenarios(n_scenarios=n_scenarios, hhw_params=hhw, seed=seed + 1)

    def _value(label: str, policies: dict[str, np.ndarray]) -> dict[str, Any]:
        report = run_ifrs17_vfa_valuation(
            pino,
            policies,
            scenarios,
            contract=contract,
            confidence_level=0.75,
            ra_method="var",
            coc_rate=0.06,
            horizon_years=contract.n_periods,
            age_edges=_IFRS17_AGE_EDGES,
            g_edges=_IFRS17_G_EDGES,
            seed=seed,
        )
        report["checkpoint"] = str(ckpt_path)
        print(
            f"[v3: {label}] ({ckpt_path.name}) Prem={report['premium']:,.2f}, BEL={report['bel']:,.2f}, "
            f"RA={report['ra']:,.2f}, CSM={report['csm']:,.2f}, Loss={report['loss_component']:,.2f}, "
            f"closing CSM={report['csm_amortization_summary']['final_closing_csm']:,.2f}, "
            f"rel_err={report['relative_identity_error']:.3e}, elapsed={report['elapsed_sec']:.2f}s",
            flush=True,
        )
        return report

    in_force = _value(
        "ifrs17", generate_portfolio(n_policies=n_policies, seed=seed, fixed_rho_sv=hhw.rho_sv)
    )

    ranges = pino.param_ranges
    nb_args = {"n_policies": n_policies, "seed": seed + 2, "rho_sv": hhw.rho_sv, "ranges": ranges}
    new_business = _value(
        "ifrs17_new_business", generate_new_business_portfolio(**nb_args, front_load=new_business_load)
    )
    # Same policies without the sales charge, so the source of the CSM stays visible.
    no_load = _value("ifrs17_new_business, no load", generate_new_business_portfolio(**nb_args))
    account_value = no_load["premium"]
    new_business.update(
        {
            "front_load": float(new_business_load),
            "account_value": account_value,
            "fee_margin_before_load_and_ra": account_value - new_business["bel"],
            "parameter_ranges": {
                "alpha": [0.025, float(ranges.alpha[1])],
                "g": [0.05, 0.10],
                "kappa": [0.10, 0.18],
                "x0": [55.0, 75.0],
                "rho_sv": float(hhw.rho_sv),
            },
            "without_front_load": {
                k: no_load[k]
                for k in (
                    "premium", "bel", "ra", "csm", "loss_component",
                    "profitable_group_count", "onerous_group_count",
                )
            },
        }
    )
    nb_notes = [
        f"- **Cohort:** new policies with `w0 = a0 = 1`, fees `{0.025:.1%}` to `{ranges.alpha[1]:.1%}` "
        "(the top of the PINO training range), `g` 5% to 10%, surrender penalty 10% to 18%.",
        f"- **Front-end load:** `{new_business_load:.1%}` of the account value, included in the premium. "
        "Acquisition costs are not modelled, so the CSM is before any commission.",
        f"- **Fee margin before load and RA:** {new_business['fee_margin_before_load_and_ra']:,.2f} on an "
        f"account value of {account_value:,.2f}. The RA is {new_business['ra']:,.2f}.",
        f"- **Same policies without the load:** CSM {no_load['csm']:,.2f}, loss component "
        f"{no_load['loss_component']:,.2f}, {no_load['profitable_group_count']} profitable and "
        f"{no_load['onerous_group_count']} onerous groups.",
        "",
    ]
    from pinnsurance.benchmarks.solvency2 import run_solvency2_importance_sampling_scr

    scr = run_solvency2_importance_sampling_scr(
        pino, contract=contract, hhw_params=hhw, ranges=ranges, n_policies=1000,
        n_scenarios=4000, n_replicates=8, seed=seed, device=device,
        **_supported_kwargs(run_solvency2_importance_sampling_scr, fast_fp32=True),
    )
    scr = {k: v for k, v in scr.items() if k not in ("scenario_losses", "weights")}
    scr["checkpoint"] = str(ckpt_path)
    scr["baseline_mode"] = getattr(pino, "baseline_mode", None)
    # Only the v4 pricer has an FP32 path. Older checkpoints ignore the request.
    scr["fast_fp32"] = _accepts_kwarg(run_solvency2_importance_sampling_scr, "fast_fp32") and _accepts_kwarg(
        pino.price_portfolio_scenarios, "fast_fp32"
    )
    risk = scr["scr_metrics"]
    del pino
    _cleanup()
    return (
        {"ifrs17": in_force, "ifrs17_new_business": new_business, "solvency2_is": scr},
        {
            "solvency2_is": (
                f"Using `{ckpt_path.name}` for 1,000 policies and 4,000 scenarios across 8 replicates, "
                f"99.5% VaR was {risk['var_995']:,.2f} and expected shortfall was {risk['es_995']:,.2f}."
            ),
            "ifrs17": format_ifrs17_markdown(in_force),
            "ifrs17_new_business": "\n".join(nb_notes) + "\n" + format_ifrs17_markdown(new_business),
        },
    )


def run_ablation_showcase(
    mode: str,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], str]:
    report = run_fltorch_ablation(mode=mode, device=str(device), seed=seed)
    md = format_ablation_markdown(report)
    print(
        f"[v3: ablation] mode={mode}, device={device}, best_acc={report['best_by_median_bps']}, "
        f"best_speed={report['best_by_speed']}, total={report['total_runtime_s']:.2f}s",
        flush=True,
    )
    _cleanup()
    return report, md


def run_no_trade_band_showcase(
    out_dir: Path, device: torch.device, seed: int,
) -> tuple[dict[str, Any], str]:
    """Compare discounted trading costs and net hedge risk on common paths."""
    from pinnsurance.hedging.backtest import run_no_trade_band_hedging
    from pinnsurance.hedging.stress_lab import run_hedging_efficiency_frontier
    from pinnsurance.solvers.fd_2d import FD2DSolver

    fd = FD2DSolver().solve()
    report: dict[str, Any] = {"2d": {}}
    lines = [
        "Trading costs are 10 bps. The daily FD hedge uses 500 paths and the weekly 4D hedge uses 400.",
        "", "| Hedge | Band scale | Mean trading cost (bps) | Net P&L std (bps) |",
        "|---|---:|---:|---:|",
    ]

    def add_row(label: str, scale: float, stats: Mapping[str, Any]) -> None:
        lines.append(f"| {label} | {scale:.1f} | {stats['mean_tc_bps']:.2f} | {1e4 * stats['std']:.2f} |")

    for scale in (0.0, 0.1):
        run = run_no_trade_band_hedging(
            fd, n_paths=500, substeps_per_year=252, tc_bps=10.0, band_scale=scale,
            seed=seed, device=device,
        )
        stats = run["strategies"]["fd_delta_band"]["summary"]
        report["2d"][str(scale)] = stats
        add_row("2D FD delta", scale, stats)

    path = out_dir / "checkpoints" / "fl_pinn_4d.pt"
    if path.exists():
        model = FLBackwardQVIPINN.load(path, device=device)
        frontier = run_hedging_efficiency_frontier(
            model, substeps_list=(52,), tc_bps_list=(10.0,), band_scales=(0.1,),
            n_paths=400, seed=seed, device=device,
        )
        report["4d"] = frontier
        for key, scale in (("pinn_dvr", 0.0), ("pinn_dvr_band", 0.1)):
            add_row("4D PINN delta/vega/rho", scale, frontier["grid"][key][0])
    else:
        lines.extend(["", "Skipped the 4D frontier because `fl_pinn_4d.pt` was unavailable."])
    return report, "\n".join(lines)


def run_second_order_hedge_showcase(
    out_dir: Path, device: torch.device, seed: int, n_paths: int = 400,
) -> tuple[dict[str, Any], str]:
    """Compare delta/vega/rho hedging with and without a gamma leg on common paths."""
    path = out_dir / "checkpoints" / "fl_pinn_4d.pt"
    if not path.exists():
        print(f"[v3: second-order hedge] Skipping (missing {path})", flush=True)
        return {}, ""
    from pinnsurance.hedging.second_order_hedge import run_second_order_hedging_backtest

    model = FLBackwardQVIPINN.load(path, device=device)
    cross = _supported_kwargs(run_second_order_hedging_backtest, compute_fl_cross_greeks=True)
    report: dict[str, Any] = {
        "checkpoint": str(path), "n_paths": n_paths, "substeps_per_year": 52,
        "cross_greeks": bool(cross), "runs": {},
    }
    lines = [
        f"Weekly rebalancing on {n_paths} common paths. `pinn_dvr` hedges delta, vega and rho. "
        "`pinn_dvr_gamma` adds a rolling at-the-money straddle sized to gamma. One option cannot also "
        "hedge vanna and volga, so their residuals are reported. Residuals are mean absolute values. "
        "Residual gamma is not zero because the straddle position is capped (`h_max`).",
        "",
        "| Cost (bps) | Band scale | Strategy | RMSE (bps) | CVaR 99% (bps) | Mean cost (bps) "
        "| Residual gamma | Residual vanna | Residual volga | Ledger error (bps) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    keys = ("rmse_bps", "cvar_99_bps", "mean_bps", "std_bps", "mean_tc_bps", "max_conservation_err_bps")
    for tc_bps, band_scale in ((0.0, 0.0), (10.0, 0.1)):
        t0 = time.perf_counter()
        run = run_second_order_hedging_backtest(
            model, n_paths=n_paths, substeps_per_year=52, seed=seed, device=device,
            tc_bps=tc_bps, band_scale=band_scale, **cross,
        )
        elapsed = time.perf_counter() - t0
        rows: dict[str, Any] = {}
        for name in ("pinn_dvr", "pinn_dvr_gamma"):
            stats = run["strategies"][name]["summary"]
            row = {key: stats[key] for key in keys}
            for greek in ("gamma", "vanna", "volga"):
                row[f"residual_{greek}"] = stats.get(f"mean_abs_residual_{greek}")
            rows[name] = row
            lines.append(
                f"| {tc_bps:g} | {band_scale:g} | `{name}` | {row['rmse_bps']:.2f} | {row['cvar_99_bps']:.2f} "
                f"| {row['mean_tc_bps']:.2f} | {_fmt(row['residual_gamma'])} | {_fmt(row['residual_vanna'])} "
                f"| {_fmt(row['residual_volga'])} | {row['max_conservation_err_bps']:.1e} |"
            )
        report["runs"][f"tc_{tc_bps:g}bps"] = {
            "tc_bps": tc_bps, "band_scale": band_scale, "strategies": rows,
            "max_conservation_err_bps": run["max_conservation_err_bps"], "elapsed_sec": elapsed,
        }
        print(
            f"[v3: second-order hedge] tc={tc_bps:g} bps, band={band_scale:g}: RMSE bps "
            f"dvr={rows['pinn_dvr']['rmse_bps']:.2f}, dvr+gamma={rows['pinn_dvr_gamma']['rmse_bps']:.2f}, "
            f"ledger err={run['max_conservation_err_bps']:.1e} bps, elapsed={elapsed:.2f}s",
            flush=True,
        )
    del model
    _cleanup()
    return report, "\n".join(lines)


def run_fair_fee_showcase(out_dir: Path, device: torch.device) -> tuple[dict[str, Any], str]:
    """Solve for fees that make the contract worth its premium, using the v4 or v3 PINO."""
    path = _find_pino_checkpoint(out_dir, ("pino_4d_v4.pt", "pino_4d_v3.pt"))
    if path is None:
        print("[v3: fair fee] Skipping (no v4 or v3 PINO checkpoint found)", flush=True)
        return {}, ""
    from pinnsurance.analysis.fair_fee_surface import compute_fair_fee_frontier, format_fair_fee_markdown

    t0 = time.perf_counter()
    pino = _load_pino(path, device)
    report = compute_fair_fee_frontier(pino, g_grid=[0.06, 0.08, 0.10, 0.12], x0_grid=[60.0, 65.0, 70.0])
    rows = report["rows"]
    report["checkpoint"] = str(path)
    report["n_converged"] = sum(bool(row["converged"]) for row in rows)
    report["elapsed_sec"] = float(time.perf_counter() - t0)
    print(
        f"[v3: fair fee] ({path.name}) {report['n_converged']}/{len(rows)} roots converged, "
        f"max iterations={max(row['iterations'] for row in rows)}, elapsed={report['elapsed_sec']:.2f}s",
        flush=True,
    )
    # The summary supplies its own section heading.
    table = format_fair_fee_markdown(report).removeprefix("## Fair fee frontier").strip()
    note = (
        f"Checkpoint `{path.name}`: {report['n_converged']} of {len(rows)} roots converged. Fees outside the "
        "trained range are not extrapolated. Such rows show the closer range endpoint and `no`."
    )
    del pino
    _cleanup()
    return report, f"{note}\n\n{table}"


def run_free_boundary_showcase(
    out_dir: Path, device: torch.device, k: int = 5, a_val: float = 1.0, reference_k: int = 1,
) -> tuple[dict[str, Any], str]:
    """Locate the 4D surrender boundary and its shift with variance and the short rate.

    With the default fee and penalty no surrender region exists at ``k = 5``, so an early
    anniversary is evaluated as well.
    """
    path = out_dir / "checkpoints" / "fl_pinn_4d.pt"
    if not path.exists():
        print(f"[v3: free boundary] Skipping (missing {path})", flush=True)
        return {}, ""
    from pinnsurance.analysis.free_boundary import analyze_stochastic_boundary_shift, extract_surrender_boundary

    t0 = time.perf_counter()
    model = FLBackwardQVIPINN.load(path, device=device)
    c = model.contract
    v_values, r_values = [0.02, 0.04, 0.08], [0.01, 0.03, 0.05]

    def _analyze(period: int) -> dict[str, Any]:
        boundary = extract_surrender_boundary(model, period, [0.25, 0.5, 0.75, a_val])
        shift = analyze_stochastic_boundary_shift(model, period, a_val, v_values, r_values)
        n_found = int(np.isfinite(shift["w_surr"]).sum())
        fee_drag = -math.expm1(-c.fee_rate * (c.maturity - period * c.dt))
        print(
            f"[v3: free boundary] k={period}, a={a_val:g}: boundary found at {n_found}/{shift['w_surr'].size} "
            f"(v, r) nodes, remaining fee drag={fee_drag:.2%}, penalty={c.surrender_penalty:.2%}",
            flush=True,
        )
        return {
            "k": period, "a": a_val, "boundary": boundary, "shift": shift,
            "n_found": n_found, "remaining_fee_drag": fee_drag,
        }

    report = _analyze(k)
    report["reference"] = _analyze(reference_k)
    report["checkpoint"] = str(path)
    report["surrender_penalty"] = c.surrender_penalty
    report["elapsed_sec"] = float(time.perf_counter() - t0)

    def _num(value: float, digits: int = 4) -> str:
        return f"{value:.{digits}f}" if math.isfinite(value) else "—"

    lines = [
        "`w*` is the wealth at which surrender first beats the best withdrawal, scanned over `w` in "
        "[0.05, 4]. A dash means that no boundary was found. Derivatives are finite differences on this grid.",
        "",
        "| k | a | v | r | w* | dw*/dv | dw*/dr |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for part in (report, report["reference"]):
        shift = part["shift"]
        if not part["n_found"]:
            lines.append(f"| {part['k']} | {a_val:g} | all | all | — | — | — |")
            continue
        for i, j in np.ndindex(shift["w_surr"].shape):
            lines.append(
                f"| {part['k']} | {a_val:g} | {v_values[i]:g} | {r_values[j]:g} | {_num(shift['w_surr'][i, j])} "
                f"| {_num(shift['dw_dv'][i, j], 3)} | {_num(shift['dw_dr'][i, j], 3)} |"
            )
    lines.append("")
    for part in (report, report["reference"]):
        relation = "above" if part["remaining_fee_drag"] > c.surrender_penalty else "below"
        lines.append(
            f"- At `k = {part['k']}`, remaining fees cost about {part['remaining_fee_drag']:.1%} of wealth, "
            f"{relation} the {c.surrender_penalty:.1%} surrender penalty. For large wealth, surrender pays "
            "only when remaining fees exceed the penalty."
        )
    del model
    _cleanup()
    return report, "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run PinnSurance v3 extended module showcase benchmarks.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--ablation-mode", choices=["quick", "standard"], default="standard")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out-dir", type=str, default="results")
    p.add_argument("--n-sr11-points", type=int, default=512)
    p.add_argument("--ifrs17-policies", type=int, default=1000)
    p.add_argument("--ifrs17-scenarios", type=int, default=500)
    p.add_argument(
        "--new-business-load",
        type=float,
        default=0.05,
        help="front-end sales charge of the IFRS 17 new-business cohort, as a fraction of account value",
    )
    p.add_argument(
        "--mc-paths", type=int, default=60_000, help="antithetic paths for the hybrid MC parity check (even)"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"=== PinnSurance v3 Modules Showcase | device={device} | ablation={args.ablation_mode} ===", flush=True)

    calib = run_calibration_showcase(seed=args.seed, n_mc_paths=args.mc_paths)
    yield_curve = run_yield_curve_showcase(args.seed)
    sr11_7, sr11_md = run_sr11_7_showcase(
        out_dir=out_dir, device=device, seed=args.seed, n_points=args.n_sr11_points
    )
    ifrs17_reports, ifrs17_md = run_ifrs17_showcase(
        out_dir=out_dir,
        device=device,
        seed=args.seed,
        n_policies=args.ifrs17_policies,
        n_scenarios=args.ifrs17_scenarios,
        new_business_load=args.new_business_load,
    )
    ablation, ablation_md = run_ablation_showcase(
        mode=args.ablation_mode, device=device, seed=args.seed
    )

    bands, bands_md = run_no_trade_band_showcase(out_dir, device, args.seed)
    second_order, second_order_md = run_second_order_hedge_showcase(out_dir, device, args.seed)
    fair_fee, fair_fee_md = run_fair_fee_showcase(out_dir, device)
    boundary, boundary_md = run_free_boundary_showcase(out_dir, device)
    payload: dict[str, Any] = {
        "meta": {
            "device": str(device),
            "seed": int(args.seed),
            "ablation_mode": args.ablation_mode,
            "total_elapsed_sec": float(time.perf_counter() - t_all),
        },
        "calibration": calib,
        "yield_curve_hw": yield_curve,
        "sr11_7": sr11_7,
        **ifrs17_reports,
        "ablation": ablation,
        "no_trade_band": bands,
        "second_order_hedge": second_order,
        "fair_fee_frontier": fair_fee,
        "free_boundary": boundary,
    }

    json_path = out_dir / "v3_modules_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(_json_sanitize(payload), f, indent=2)

    md_parts = [
        "# PinnSurance v3 Extended Modules Summary",
        "",
        f"- **Device:** `{device}` | **Seed:** `{args.seed}` | **Total Elapsed:** `{payload['meta']['total_elapsed_sec']:.2f}s`",
        "",
        "## 1. Heston + Hull-White 1F Synthetic Market Calibration",
        "",
        format_calibration_markdown(calib),
        "",
        "## 1b. Time-Dependent Hull-White 1F Yield-Curve Fit",
        "",
        format_yield_curve_markdown(yield_curve),
        "",
    ]
    if sr11_md:
        md_parts.extend(["## 2. SR 11-7 PDE Residual Validation & Hessian Cross-Greeks", "", *sr11_md, ""])
    if ifrs17_md["ifrs17"]:
        md_parts.extend(["## 3a. IFRS 17 VFA: In-Force Portfolio", "", ifrs17_md["ifrs17"], ""])
    if ifrs17_md["ifrs17_new_business"]:
        md_parts.extend(
            ["## 3b. IFRS 17 VFA: New-Business Cohort", "", ifrs17_md["ifrs17_new_business"], ""]
        )
    if ifrs17_md.get("solvency2_is"):
        md_parts.extend(["## 3c. Solvency II importance sampling", "", ifrs17_md["solvency2_is"], ""])
    if ablation_md:
        md_parts.extend(["## 4. `fltorch` Architecture & Solver Ablation", "", ablation_md, ""])

    md_parts.extend(["## 5. No-trade band hedging", "", bands_md, ""])
    if second_order_md:
        md_parts.extend(["## 5b. Second-order hedging with a gamma leg", "", second_order_md, ""])
    if fair_fee_md:
        md_parts.extend(["## 6a. PINO inverse pricing: fair-fee frontier", "", fair_fee_md, ""])
    if boundary_md:
        md_parts.extend(["## 6b. QVI free boundary: surrender", "", boundary_md, ""])
    md_path = out_dir / "tables" / "v3_modules_summary.md"
    md_path.write_text("\n".join(md_parts), encoding="utf-8")
    print(f"=== Wrote {json_path} and {md_path} ({payload['meta']['total_elapsed_sec']:.1f}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

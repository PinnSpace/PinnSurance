"""Run showcase benchmarks for the PinnSurance v3 extended modules.

Sequentially executes:
1. Heston + Hull-White 1F calibration to noisy synthetic quotes, plus an independent hybrid
   Monte Carlo parity check of the implied-volatility formula over parameter regimes and quotes
1b. Time-dependent Hull-White 1F fit to a humped, inverted synthetic yield curve and caplets
2. SR 11-7 interior PDE residual diagnostics & full Hessian cross-Greeks via
   ``fltorch.forward_operator`` polarization on saved ``fl_pinn_{2d,4d,5d}.pt``
2b. SR 26-2 sweep of shape constraints and PDE residuals over all periods, time slices,
   anniversaries and saved training seeds
3. IFRS 17 VFA valuation, onerous cohort breakdown, and 10-year CSM amortization
   on the newest available v4, v3 or v2 checkpoint, for an in-force portfolio and a
   new-business cohort, with non-financial and illustrative market-proxy risk adjustments
3c. Solvency II: importance-sampled SCR, one-year forward run and FP32 parity
4. Systematic ``fltorch`` architecture, solver, preconditioner, geodesic, and
   NTK-balancing ablation against fine-grid 2D FD (``FD2DSolver``)
4b. Grid convergence and one-parameter sensitivity of the 2D FD reference, and
   collocation/step convergence of the 2D QVI-PINN
5. Daily 2D FD and weekly 4D PINN hedging with no-trade bands
5b. Weekly hedging with an added gamma leg and four-leg trading costs, with and without mortality
6. Fair-fee frontier from PINO inverse pricing, repriced by Monte Carlo, and the 4D surrender boundary

Quick mode (``--ablation-mode quick``) refuses to write into ``results/`` unless
``--force-overwrite`` is given. Checkpoints are only read, from ``--checkpoint-dir``.

Outputs:
    <out-dir>/v3_modules_metrics.json
    <out-dir>/tables/v3_modules_summary.md
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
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
    validate_sr11_7_multi_period,
)
from pinnsurance.benchmarks.fltorch_ablation import (
    build_run_manifest,
    format_ablation_markdown,
    format_fd_convergence_markdown,
    format_pinn_convergence_markdown,
    run_2d_fd_grid_convergence,
    run_fltorch_ablation,
    run_pinn_convergence_study,
    stamp_nonfinite_conversions,
)
from pinnsurance.benchmarks.ifrs17 import (
    format_ifrs17_markdown,
    generate_nonfinancial_scenarios,
    run_ifrs17_vfa_valuation,
)
from pinnsurance.benchmarks.solvency2 import (
    generate_portfolio,
    generate_solvency2_scenarios,
    measure_fp32_vs_fp64_parity,
    run_solvency2_1yr_forward,
    run_solvency2_importance_sampling_scr,
)
from pinnsurance.calibration.market_calibrator import (
    bs_implied_vol,
    calibrate_heston_hw_market,
    generate_synthetic_market_data,
    heston_hw_iv_surface,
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
    gompertz_mortality,
    set_seed,
)

_IFRS17_AGE_EDGES = (55, 62, 69, 76)
_IFRS17_G_EDGES = (0.05, 0.08, 0.11, 0.15)
# Workload per mode. Values that also have a command-line flag are only its default.
_SIZES: dict[str, dict[str, Any]] = {
    "quick": {
        "sr_points": 64, "mc_paths": 2_000, "parity_regimes": 2, "parity_strikes": 3,
        "parity_maturities": (0.5, 1.0), "scr_scenarios": 256, "scr_replicates": 4, "equal_budget_mc": False,
        "forward_policies": 50, "forward_scenarios": 1_000, "parity_policies": 50, "parity_scenarios": 50,
        "band_paths": (40, 20), "hedge_paths": 200, "reprice_paths": 1_000,
    },
    "standard": {
        "sr_points": 4_096, "mc_paths": 60_000, "parity_regimes": 5, "parity_strikes": 7,
        "parity_maturities": (0.5, 1.0, 2.0, 3.0, 5.0), "scr_scenarios": 32_768, "scr_replicates": 32,
        "equal_budget_mc": True, "forward_policies": 1_000, "forward_scenarios": 50_000,
        "parity_policies": 1_000, "parity_scenarios": 1_000,
        "band_paths": (500, 400), "hedge_paths": 50_000, "reprice_paths": 50_000,
    },
}
_SR_TAU_SLICES = (0.05, 0.25, 0.5, 0.75, 0.95)
_CALIBRATED_PARAM_NAMES = ("v0", "kappa_v", "theta_v", "xi", "rho_sv", "kappa_r", "theta_r", "sigma_r")


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _find_pino_checkpoint(
    ckpt_dir: Path, names: tuple[str, ...] = ("pino_4d_v4.pt", "pino_4d_v3.pt", "pino_4d.pt")
) -> Path | None:
    """Return the first existing checkpoint, newest model generation first."""
    paths = (ckpt_dir / name for name in names)
    return next((path for path in paths if path.exists()), None)


def _load_pino(ckpt_path: Path, device: torch.device) -> Any:
    if ckpt_path.name == "pino_4d_v4.pt":
        from pinnsurance.models.pino_v4 import FLParametricPINO

        # load() restores the saved baseline_mode, including the built-in hw_gompertz baseline.
        return FLParametricPINO.load(ckpt_path, device=device)
    return GMWBPINO.load(ckpt_path, device=device)


def _mc_call_samples(
    params: HestonHWParams, maturity: float, strikes: np.ndarray, n_paths: int, substeps_per_year: int, seed: int
) -> np.ndarray:
    """Discounted call payoffs, one row per antithetic pair and one column per strike.

    Spot is 1, without fee or mortality. The discounted stock has mean exactly 1 in the
    simulated scheme, so it is used as a control variate.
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
    payoff = disc[:, None] * np.maximum(stock[:, None] - strikes[None, :], 0.0)
    control = disc * stock - 1.0
    payoff = 0.5 * (payoff[:half] + payoff[half:])
    control = 0.5 * (control[:half] + control[half:])
    centered = control - control.mean()
    beta = centered @ payoff / (centered @ centered)
    return payoff - control[:, None] * beta


def _iv_and_vega(price: float, strike: float, maturity: float, zero_yield: float) -> tuple[float, float]:
    """Black-Scholes implied volatility and vega for spot 1 and no dividends."""
    iv = float(bs_implied_vol(price, 1.0, strike, maturity, zero_yield, 0.0))
    sd = iv * math.sqrt(maturity)
    d1 = (-math.log(strike) + zero_yield * maturity) / sd + 0.5 * sd
    return iv, math.sqrt(maturity / (2.0 * math.pi)) * math.exp(-0.5 * d1 * d1)


def _zero_yield(p: HestonHWParams, maturity: float) -> float:
    return -math.log(hw1f_zcb_price(p.r0, p.kappa_r, p.theta_r, p.sigma_r, 0.0, maturity)) / maturity


def _deterministic_rate_twin(params: HestonHWParams, maturity: float) -> HestonHWParams:
    """Set ``sigma_r = 0`` and shift ``theta_r`` so that the zero yield to ``maturity`` is unchanged.

    Without the shift the twin has another forward and discount factor, and the difference in
    implied volatility would mix the rate-variance effect with a move along the smile.
    """
    flat = dataclasses.replace(params, sigma_r=0.0)
    y0, y1 = (_zero_yield(dataclasses.replace(flat, theta_r=x), maturity) for x in (0.0, 1.0))
    return dataclasses.replace(flat, theta_r=(_zero_yield(params, maturity) - y0) / (y1 - y0))


def _parity_regimes(base: HestonHWParams) -> dict[str, HestonHWParams]:
    return {
        "base": base,
        "high vol-of-vol": dataclasses.replace(base, xi=0.60, kappa_v=1.5),
        "slow variance reversion": dataclasses.replace(base, v0=0.09, kappa_v=0.8),
        "high rate volatility": dataclasses.replace(base, sigma_r=0.025, kappa_r=0.15),
        "negative equity-rate correlation": dataclasses.replace(base, rho_sr=-0.30, rho_sv=-0.50),
    }


def run_hybrid_mc_parity(
    params: HestonHWParams,
    seed: int,
    n_paths: int = 60_000,
    substeps_per_year: int = 24,
    maturities: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0),
    n_strikes: int = 7,
    n_regimes: int = 5,
) -> dict[str, Any]:
    """Compare pure Heston and hybrid H1-HW implied vols with a full Heston + HW1F simulation.

    Runs ``n_regimes`` parameter sets, starting with ``params``. Strikes are placed at equal steps
    of +-1.5 standard deviations around the forward of each maturity. The rate-variance uplift is
    estimated against a ``sigma_r = 0`` twin on the same random numbers. The pure Heston formula,
    the hybrid formula and both simulations use one zero yield, and so the same forward and
    discount factor. The formula of the twin is exactly the pure Heston one, so
    ``twin_minus_pure_bps`` measures the time-discretization error of the simulation.
    """
    if n_paths < 4 or n_paths % 2 != 0:
        raise ValueError(f"n_paths must be even and >= 4, got {n_paths}.")
    t0 = time.perf_counter()
    regimes = dict(list(_parity_regimes(params).items())[:n_regimes])
    moneyness = np.linspace(-1.5, 1.5, n_strikes) if n_strikes > 1 else np.zeros(1)
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for i_reg, (regime, p) in enumerate(regimes.items()):
        if np.linalg.eigvalsh(p.correlation_matrix())[0] <= 0.0:
            raise ValueError(f"Regime {regime!r} has an indefinite correlation matrix")
        heston_args = (p.v0, p.kappa_v, p.theta_v, p.xi, p.rho_sv)
        for i, mat in enumerate(maturities):
            y = _zero_yield(p, mat)
            twin = _deterministic_rate_twin(p, mat)
            strikes = np.exp(y * mat + moneyness * math.sqrt(p.theta_v * mat))
            mats = np.array([mat], dtype=np.float64)
            pure = np.asarray(heston_iv_surface(1.0, strikes, mats, y, 0.0, *heston_args)).reshape(-1)
            hybrid = np.asarray(heston_hw_iv_surface(
                1.0, strikes, mats, y, 0.0, *heston_args,
                kappa_r=p.kappa_r, sigma_r=p.sigma_r, rho_sr=p.rho_sr,
            )).reshape(-1)
            run_seed = seed + 100 * i_reg + i
            x_hyb = _mc_call_samples(p, mat, strikes, n_paths, substeps_per_year, run_seed)
            x_twin = _mc_call_samples(twin, mat, strikes, n_paths, substeps_per_year, run_seed)
            root_n = math.sqrt(len(x_hyb))
            for j, strike in enumerate(map(float, strikes)):
                mc_iv, vega = _iv_and_vega(float(x_hyb[:, j].mean()), strike, mat, y)
                twin_iv, twin_vega = _iv_and_vega(float(x_twin[:, j].mean()), strike, mat, y)
                pure_iv, hybrid_iv = float(pure[j]), float(hybrid[j])
                uplift_samples = x_hyb[:, j] / vega - x_twin[:, j] / twin_vega
                rows.append({
                    "regime": regime,
                    "maturity": float(mat),
                    "strike": strike,
                    "moneyness_sd": float(moneyness[j]),
                    "zero_yield": y,
                    "pure_heston_iv": pure_iv,
                    "hybrid_h1hw_iv": hybrid_iv,
                    "mc_iv": mc_iv,
                    "mc_iv_se_bps": 1e4 * float(np.std(x_hyb[:, j], ddof=1)) / vega / root_n,
                    "pure_minus_mc_bps": 1e4 * (pure_iv - mc_iv),
                    "hybrid_minus_mc_bps": 1e4 * (hybrid_iv - mc_iv),
                    "formula_uplift_bps": 1e4 * (hybrid_iv - pure_iv),
                    "mc_uplift_bps": 1e4 * (mc_iv - twin_iv),
                    "mc_uplift_se_bps": 1e4 * float(np.std(uplift_samples, ddof=1)) / root_n,
                    "twin_minus_pure_bps": 1e4 * (twin_iv - pure_iv),
                })
        part = [r for r in rows if r["regime"] == regime]
        err = np.array([r["hybrid_minus_mc_bps"] for r in part])
        uplift_err = np.array([r["formula_uplift_bps"] - r["mc_uplift_bps"] for r in part])
        uplift_se = np.array([r["mc_uplift_se_bps"] for r in part])
        summary.append({
            "regime": regime,
            "params": p.to_dict(),
            "n_quotes": len(part),
            "hybrid_rmse_bps": float(np.sqrt(np.mean(err**2))),
            "hybrid_max_abs_bps": float(np.max(np.abs(err))),
            "pure_rmse_bps": float(np.sqrt(np.mean([r["pure_minus_mc_bps"] ** 2 for r in part]))),
            "mean_mc_se_bps": float(np.mean([r["mc_iv_se_bps"] for r in part])),
            "uplift_rmse_bps": float(np.sqrt(np.mean(uplift_err**2))),
            "uplift_max_abs_bps": float(np.max(np.abs(uplift_err))),
            "n_uplift_outside_2se": int(np.sum(np.abs(uplift_err) > 2.0 * uplift_se)),
            "discretization_rmse_bps": float(np.sqrt(np.mean([r["twin_minus_pure_bps"] ** 2 for r in part]))),
        })
        s = summary[-1]
        print(
            f"[v3: hybrid MC] {regime} ({s['n_quotes']} quotes): IV RMSE bps hybrid={s['hybrid_rmse_bps']:.1f}, "
            f"pure={s['pure_rmse_bps']:.1f} (mean MC SE {s['mean_mc_se_bps']:.1f}) | uplift RMSE="
            f"{s['uplift_rmse_bps']:.1f}, outside 2 SE {s['n_uplift_outside_2se']}/{s['n_quotes']} | "
            f"simulation vs pure Heston={s['discretization_rmse_bps']:.1f}",
            flush=True,
        )
    return {
        "params": params.to_dict(),
        "n_paths": int(n_paths),
        "antithetic": True,
        "substeps_per_year": int(substeps_per_year),
        "seed": int(seed),
        "hybrid_formula_available": True,
        "yield_convention": "one zero yield per regime and maturity for both formulas and both simulations",
        "n_regimes": len(regimes),
        "n_quotes_per_regime": len(maturities) * len(moneyness),
        "regime_summary": summary,
        "rows": rows,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def _calibration_limitations(parity: Mapping[str, Any]) -> list[str]:
    return [
        "The rate curve is Vasicek (constant theta_r), so it cannot fit an arbitrary initial yield curve.",
        "The calibration errors are a round trip: the same formula generates and fits the quotes. They "
        "measure noise and identifiability, not the error of the formula against the simulated SDE.",
        "The equity fit uses the H1-HW hybrid approximation, which replaces sqrt(v_t) by its "
        "expectation in the equity-rate covariance.",
        f"The Monte Carlo parity check is the evidence on SDE error. It covers {parity['n_regimes']} parameter "
        f"sets with {parity['n_quotes_per_regime']} quotes each, and includes time-discretization error from "
        "the Euler variance scheme.",
    ]


def run_calibration_showcase(
    seed: int, iv_noise_bps: float = 2.0, n_mc_paths: int = 60_000, **parity_options: Any
) -> dict[str, Any]:
    true_params = HestonHWParams()
    # Generator and calibrator must use the same model.
    hybrid = True
    hybrid_kwargs: dict[str, Any] = {"hybrid_rate_variance": hybrid}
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
    out["hybrid_mc_parity"] = run_hybrid_mc_parity(true_params, seed=seed, n_paths=n_mc_paths, **parity_options)
    out["model_limitations"] = _calibration_limitations(out["hybrid_mc_parity"])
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

    lines.extend(
        [
            "",
            "### Hybrid Monte Carlo Parity",
            "",
            f"Full Heston + HW1F simulation: {parity['n_paths']:,} antithetic paths and "
            f"{parity['substeps_per_year']} substeps per year, for {parity['n_regimes']} parameter regimes with "
            f"{parity['n_quotes_per_regime']} quotes each. Both formulas and both simulations use the same zero "
            "yield per maturity. Uplift is the implied-vol increase caused by stochastic rates; the MC uplift "
            "uses a `sigma_r = 0` twin run on the same random numbers. The last column compares that twin with the "
            "pure Heston formula, which it should reproduce, so it measures simulation error. Values are in bps.",
            "",
            "| Regime | Hybrid − MC RMSE | Hybrid − MC max | Pure − MC RMSE | Mean MC SE | Uplift RMSE "
            "| Uplift outside 2 SE | Simulation error RMSE |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in parity["regime_summary"]:
        lines.append(
            f"| {s['regime']} | {s['hybrid_rmse_bps']:.1f} | {s['hybrid_max_abs_bps']:.1f} | {s['pure_rmse_bps']:.1f} "
            f"| {s['mean_mc_se_bps']:.1f} | {s['uplift_rmse_bps']:.1f} | {s['n_uplift_outside_2se']} / {s['n_quotes']} "
            f"| {s['discretization_rmse_bps']:.1f} |"
        )
    lines.extend(
        [
            "",
            "At-the-forward quotes of the base regime, with one standard error after `±`:",
            "",
            "| T | K | Pure Heston IV | Hybrid IV | MC IV | Hybrid − MC | Formula uplift | MC uplift |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in parity["rows"]:
        if row["regime"] != "base" or abs(row["moneyness_sd"]) > 1e-9:
            continue
        lines.append(
            f"| {row['maturity']:g} | {row['strike']:.4f} | {1e4 * row['pure_heston_iv']:.1f} "
            f"| {1e4 * row['hybrid_h1hw_iv']:.1f} | {1e4 * row['mc_iv']:.1f} ± {row['mc_iv_se_bps']:.1f} "
            f"| {row['hybrid_minus_mc_bps']:.1f} | {row['formula_uplift_bps']:.1f} "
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
    ckpt_dir: Path,
    device: torch.device,
    seed: int,
    n_points: int = 512,
    t_eval: float = 0.5,
) -> tuple[dict[str, Any], list[str]]:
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


def run_sr26_2_multi_period_showcase(
    ckpt_dir: Path, device: torch.device, seed: int, n_points: int = 4_096
) -> tuple[dict[str, Any], str]:
    """Sweep every period, time slice and saved training seed, plus the depleted corner and anniversaries."""
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "guidance": "SR 26-2 (April 17, 2026), which superseded SR 11-7",
        "tau_slices": list(_SR_TAU_SLICES), "n_points": int(n_points), "models": {},
    }
    lines = [
        f"All contract periods x {len(_SR_TAU_SLICES)} time slices (tau / dt = "
        f"{', '.join(f'{x:g}' for x in _SR_TAU_SLICES)}) x every saved training seed, with {n_points:,} Sobol "
        "states per slice in the interior and again in the depleted corner. Interior anniversaries use "
        "one-sided secants, because the value has kinks there. Values below `-1e-3` are violations. "
        "The 99% rule and the residual limit are project choices, not requirements of the guidance.",
        "",
        "| Model | Checkpoint | Delta violations (worst) | Gamma violations (worst) | V_a violations (worst) "
        "| Max PDE RMS | Slices failing 99% | Slices failing PDE limit | 99% gate | Strict gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for dim in (2, 4, 5):
        for path in sorted(ckpt_dir.glob(f"fl_pinn_{dim}d.pt")) + sorted(ckpt_dir.glob(f"fl_pinn_{dim}d_s*.pt")):
            started = time.perf_counter()
            model = FLBackwardQVIPINN.load(path, device=device)
            res = validate_sr11_7_multi_period(
                model, dim, periods=range(1, model.contract.n_periods + 1), tau_slices=_SR_TAU_SLICES,
                n_points=n_points, include_depleted_corner=True, seed=seed + dim, device=device,
            )
            if not res["anniversary_checks"]:
                raise RuntimeError(f"No anniversary checks were run for {path}")
            res.update(checkpoint=str(path), elapsed_sec=time.perf_counter() - started)
            # Flags per Greek follow from the counts, so only counts and worst cases are stored.
            for record in res["slices"] + res["anniversary_checks"]:
                record["greeks"] = {
                    name: {k: g[k] for k in ("n_violations", "worst_value", "worst_coords")}
                    for name, g in record["greeks"].items()
                }
            report["models"].setdefault(f"{dim}d", {})[path.stem] = res
            s = res["summary"]
            cells = [
                f"{s[g]['n_violations']:,} / {s[g]['n_checks']:,} ({s[g]['worst_value']:.2e})"
                for g in ("delta", "gamma", "va")
            ]
            rms = "n/a" if s["max_pde_rms"] is None else f"{s['max_pde_rms']:.2e}"
            n_slices = len(res["slices"]) + len(res["anniversary_checks"])
            lines.append(
                f"| {dim}D | `{path.name}` | {' | '.join(cells)} | {rms} | {s['n_slices_failing_99pct']} / {n_slices} "
                f"| {s['n_slices_failing_pde']} / {len(res['slices'])} "
                f"| {'PASS' if res['passed_all_gates_99pct'] else 'FAIL'} "
                f"| {'PASS' if res['passed_all_gates'] else 'FAIL'} |"
            )
            print(
                f"[v3: sr26_2 {path.stem}] violations delta/gamma/V_a={s['delta']['n_violations']}/"
                f"{s['gamma']['n_violations']}/{s['va']['n_violations']}, max PDE RMS={rms}, slices failing 99%="
                f"{s['n_slices_failing_99pct']}/{n_slices}, 99% gate={res['passed_all_gates_99pct']}, "
                f"strict={res['passed_all_gates']}, {res['elapsed_sec']:.1f}s",
                flush=True,
            )
            del model
            _cleanup()
    if not report["models"]:
        print(f"[v3: sr26_2] Skipping (no fl_pinn checkpoints in {ckpt_dir})", flush=True)
        return {}, ""
    report["elapsed_sec"] = float(time.perf_counter() - t0)
    return report, "\n".join(lines)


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


def _csm_group_release_markdown(report: Mapping[str, Any]) -> str:
    """CSM release per profitable group. Groups are amortized separately and never offset each other."""
    groups = report["csm_group_schedules"]
    if not groups:
        return "No group has a positive CSM, so there is no release schedule."
    ages, gs = report["cohort_matrix"]["age_edges"], report["cohort_matrix"]["g_edges"]
    years = [y for y in (1, 2, 3, 5, 10) if y <= report["horizon_years"]]
    lines = [
        "### CSM Release per Group", "",
        f"| Age | G | Initial CSM | {' | '.join(f'Year {y}' for y in years)} | Closing CSM | Reconciliation error |",
        "| :--- | :--- | ---: |" + " ---: |" * (len(years) + 2),
    ]
    for grp in groups:
        i, j = grp["age_bin_index"], grp["g_bin_index"]
        released = " | ".join(f"{grp['csm_released'][y - 1]:,.2f}" for y in years)
        lines.append(
            f"| {ages[i]:g}-{ages[i + 1]:g} | {gs[j]:.0%}-{gs[j + 1]:.0%} | {grp['initial_csm']:,.2f} | {released} "
            f"| {grp['closing_csm'][-1]:,.2f} | {grp['reconciliation_err']:.1e} |"
        )
    return "\n".join(lines) + "\n"


def _ra_basis_markdown(non_financial: Mapping[str, Any], proxy: Mapping[str, Any]) -> str:
    lines = [
        "### Risk Adjustment Basis", "",
        "| RA basis | RA | CSM | Loss component | Profitable / onerous groups | Status |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for name, rep, status in (
        ("Mortality and lapse shocks", non_financial, "headline; shock sizes are not calibrated to experience"),
        ("Market shocks (proxy)", proxy, "illustrative only, not an IFRS 17 risk adjustment"),
    ):
        lines.append(
            f"| {name} | {rep['ra']:,.2f} | {rep['csm']:,.2f} | {rep['loss_component']:,.2f} "
            f"| {rep['profitable_group_count']} / {rep['onerous_group_count']} | {status} |"
        )
    return "\n".join(lines) + "\n"


def run_ifrs17_showcase(
    ckpt_dir: Path,
    device: torch.device,
    seed: int,
    n_policies: int = 1000,
    n_scenarios: int = 500,
    new_business_load: float = 0.05,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Value the in-force portfolio and the new-business cohort.

    ``ifrs17`` and ``ifrs17_new_business`` use the risk adjustment for non-financial (mortality and
    lapse) risk. The ``*_market_proxy`` reports use financial shocks and are illustrative only.
    """
    ckpt_path = _find_pino_checkpoint(ckpt_dir)
    if ckpt_path is None:
        print("[v3: ifrs17] Skipping (no pino_4d checkpoint found)", flush=True)
        return {"ifrs17": {}, "ifrs17_new_business": {}}, {"ifrs17": "", "ifrs17_new_business": ""}

    hhw = HestonHWParams()
    contract = GMWBContract()
    pino = _load_pino(ckpt_path, device)
    scenarios = {
        "non_financial": generate_nonfinancial_scenarios(n_scenarios=n_scenarios, seed=seed + 3),
        "market_proxy": generate_solvency2_scenarios(n_scenarios=n_scenarios, hhw_params=hhw, seed=seed + 1),
    }

    def _value(label: str, policies: dict[str, np.ndarray], ra_risk_type: str = "non_financial") -> dict[str, Any]:
        report = run_ifrs17_vfa_valuation(
            pino,
            policies,
            scenarios[ra_risk_type],
            ra_risk_type=ra_risk_type,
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
            f"[v3: {label}, RA {ra_risk_type}] ({ckpt_path.name}) Prem={report['premium']:,.2f}, BEL={report['bel']:,.2f}, "
            f"RA={report['ra']:,.2f}, CSM={report['csm']:,.2f}, Loss={report['loss_component']:,.2f}, "
            f"closing CSM={report['csm_amortization_summary']['final_closing_csm']:,.2f}, "
            f"rel_err={report['relative_identity_error']:.3e}, elapsed={report['elapsed_sec']:.2f}s",
            flush=True,
        )
        return report

    in_force_policies = generate_portfolio(n_policies=n_policies, seed=seed, fixed_rho_sv=hhw.rho_sv)
    in_force = _value("ifrs17", in_force_policies)
    in_force_proxy = _value("ifrs17", in_force_policies, "market_proxy")

    ranges = pino.param_ranges
    nb_args = {"n_policies": n_policies, "seed": seed + 2, "rho_sv": hhw.rho_sv, "ranges": ranges}
    nb_policies = generate_new_business_portfolio(**nb_args, front_load=new_business_load)
    new_business = _value("ifrs17_new_business", nb_policies)
    new_business_proxy = _value("ifrs17_new_business", nb_policies, "market_proxy")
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
    del pino
    _cleanup()
    return (
        {
            "ifrs17": in_force,
            "ifrs17_market_proxy": in_force_proxy,
            "ifrs17_new_business": new_business,
            "ifrs17_new_business_market_proxy": new_business_proxy,
        },
        {
            "ifrs17": "\n".join((
                format_ifrs17_markdown(in_force),
                _csm_group_release_markdown(in_force),
                _ra_basis_markdown(in_force, in_force_proxy),
            )),
            "ifrs17_new_business": "\n".join((
                *nb_notes,
                format_ifrs17_markdown(new_business),
                _csm_group_release_markdown(new_business),
                _ra_basis_markdown(new_business, new_business_proxy),
            )),
        },
    )


def run_solvency2_showcase(
    ckpt_dir: Path, device: torch.device, seed: int, sizes: Mapping[str, Any]
) -> tuple[dict[str, Any], str]:
    """Importance-sampled SCR, one-year forward run and FP32 parity on the newest PINO."""
    ckpt_path = _find_pino_checkpoint(ckpt_dir)
    if ckpt_path is None:
        print("[v3: solvency2] Skipping (no pino_4d checkpoint found)", flush=True)
        return {}, ""
    pino = _load_pino(ckpt_path, device)
    is_v4 = ckpt_path.name == "pino_4d_v4.pt"  # only v4 has an FP32 inference path
    common = dict(
        contract=GMWBContract(), hhw_params=HestonHWParams(), ranges=pino.param_ranges, seed=seed, device=device
    )
    scr = run_solvency2_importance_sampling_scr(
        pino, **common, n_policies=1000, n_scenarios=sizes["scr_scenarios"],
        n_replicates=sizes["scr_replicates"], run_equal_budget_mc=sizes["equal_budget_mc"], fast_fp32=is_v4,
    )
    scr = {k: v for k, v in scr.items() if k not in ("scenario_losses", "weights")}
    scr.update(checkpoint=str(ckpt_path), baseline_mode=getattr(pino, "baseline_mode", None), fast_fp32=is_v4)
    forward = run_solvency2_1yr_forward(
        pino, **common, n_policies=sizes["forward_policies"], n_scenarios=sizes["forward_scenarios"],
        fast_fp32=is_v4,
    )
    forward = {k: v for k, v in forward.items() if k != "scenario_losses"}
    forward["checkpoint"] = str(ckpt_path)
    parity = measure_fp32_vs_fp64_parity(
        pino, **common, n_policies=sizes["parity_policies"], n_scenarios=sizes["parity_scenarios"]
    )
    parity["checkpoint"] = str(ckpt_path)
    del pino
    _cleanup()

    risk, fwd = scr["scr_metrics"], forward["scr_metrics"]
    lines = [
        f"All runs use `{ckpt_path.name}`. {forward['scope_disclaimer']}",
        "",
        f"- **Importance-sampled instantaneous SCR:** {scr['n_policies']:,} policies and {scr['n_scenarios']:,} "
        f"scenarios over {scr['n_replicates']} scrambled Sobol replicates. 99.5% VaR "
        f"{risk['var_995']:,.2f} (SE {risk['var_995_se']:,.2f}), expected shortfall {risk['es_995']:,.2f} "
        f"(SE {risk['es_995_se']:,.2f}).",
    ]
    mc = scr["equal_budget_mc"]
    if mc:
        lines.append(
            f"- **Equal-budget plain MC, measured:** 99.5% VaR {mc['var_995']:,.2f} (SE {mc['var_995_se']:,.2f}). "
            f"The measured SE reduction is {mc['measured_se_reduction_var']:.1f}x for VaR and "
            f"{mc['measured_se_reduction_es']:.1f}x for expected shortfall."
        )
    lines.append(
        f"- **One-year forward run:** {forward['n_policies']:,} policies x {forward['n_scenarios']:,} scenarios, "
        f"99.5% VaR {fwd['var_995']:,.2f}, mean first-year death benefit PV "
        f"{forward['mean_first_year_death_benefit_pv']:,.4g}, surrender fraction {forward['surrender_fraction']:.2%}."
    )
    if parity["fast_fp32_supported"]:
        lines.append(
            f"- **FP32 vs {parity['reference_dtype']} inference:** {parity['n_policies']:,} policies x "
            f"{parity['n_scenarios']:,} scenarios, max price difference {parity['max_abs_price_err_bps']:.2e} bps, "
            f"RMSE {parity['rmse_price_err_bps']:.2e} bps, 99.5% VaR difference "
            f"{parity['var_995_rel_diff_pct']:.2e}%."
        )
    else:
        lines.append("- **FP32 parity:** not measured, because this checkpoint has no FP32 inference path.")
    print(
        f"[v3: solvency2] ({ckpt_path.name}) IS VaR={risk['var_995']:,.0f} +/- {risk['var_995_se']:,.0f}, "
        f"forward VaR={fwd['var_995']:,.0f} ({forward['elapsed_sec']:.1f}s), FP32 max price error="
        f"{parity['max_abs_price_err_bps']:.2e} bps",
        flush=True,
    )
    return {"solvency2_is": scr, "solvency2_forward_1yr": forward, "fp32_parity": parity}, "\n".join(lines)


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


def run_convergence_showcase(
    mode: str, device: torch.device, seed: int
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Measure the error of the 2D FD reference and how the 2D QVI-PINN error falls with budget."""
    if mode == "quick":
        fd = run_2d_fd_grid_convergence(
            grids=((21, 6, 5), (41, 11, 10), (61, 16, 15), (81, 21, 20), (121, 31, 30)),
            reference_grid=(41, 11, 10), include_sensitivity=True,
            sensitivity_levels={"n_w": (21, 41, 81), "n_tau": (5, 10, 20), "n_a": (6, 11, 21), "n_gamma": (11, 51)},
        )
    else:
        fd = run_2d_fd_grid_convergence(include_sensitivity=True)
    ref = fd["standard_grid"]
    print(
        f"[v3: convergence] fine-grid 2D FD {ref['grid']}: {ref['inception_err_vs_richardson_bps']:+.3f} bps vs "
        f"2nd-order Richardson (sensitivity, not a bound), surface max {ref['surface_max_err_vs_finest_bps']:.3f} bps vs {fd['finest_grid']}, "
        f"elapsed={fd['total_elapsed_sec']:.2f}s",
        flush=True,
    )
    pinn = run_pinn_convergence_study(mode=mode, device=device, seed=seed)
    first, last = pinn["results"][0], pinn["results"][-1]
    print(
        f"[v3: convergence] QVI-PINN, {first['n_pde']} -> {last['n_pde']} PDE points: "
        f"PDE RMSE {first['pde_rmse']:.2e} -> {last['pde_rmse']:.2e}, surface median "
        f"{first['surface_median_bps']:.2f} -> {last['surface_median_bps']:.2f} bps, "
        f"elapsed={pinn['total_elapsed_sec']:.2f}s",
        flush=True,
    )
    _cleanup()
    md = format_fd_convergence_markdown(fd) + "\n\n" + format_pinn_convergence_markdown(pinn)
    return fd, pinn, md


def run_no_trade_band_showcase(
    ckpt_dir: Path, device: torch.device, seed: int, n_paths: tuple[int, int] = (500, 400),
) -> tuple[dict[str, Any], str]:
    """Compare discounted trading costs and net hedge risk on common paths."""
    from pinnsurance.hedging.backtest import run_no_trade_band_hedging
    from pinnsurance.hedging.stress_lab import run_hedging_efficiency_frontier
    from pinnsurance.solvers.fd_2d import FD2DSolver

    fd = FD2DSolver().solve()
    report: dict[str, Any] = {"2d": {}}
    lines = [
        f"Trading costs are 10 bps. The daily FD hedge uses {n_paths[0]} paths and the weekly 4D hedge {n_paths[1]}.",
        "", "| Hedge | Band scale | Mean trading cost (bps) | Net P&L std (bps) |",
        "|---|---:|---:|---:|",
    ]

    def add_row(label: str, scale: float, stats: Mapping[str, Any]) -> None:
        lines.append(f"| {label} | {scale:.1f} | {stats['mean_tc_bps']:.2f} | {1e4 * stats['std']:.2f} |")

    for scale in (0.0, 0.1):
        run = run_no_trade_band_hedging(
            fd, n_paths=n_paths[0], substeps_per_year=252, tc_bps=10.0, band_scale=scale,
            seed=seed, device=device,
        )
        stats = run["strategies"]["fd_delta_band"]["summary"]
        report["2d"][str(scale)] = stats
        add_row("2D FD delta", scale, stats)

    path = ckpt_dir / "fl_pinn_4d.pt"
    if path.exists():
        model = FLBackwardQVIPINN.load(path, device=device)
        frontier = run_hedging_efficiency_frontier(
            model, substeps_list=(52,), tc_bps_list=(10.0,), band_scales=(0.1,),
            n_paths=n_paths[1], seed=seed, device=device,
        )
        report["4d"] = frontier
        for key, scale in (("pinn_dvr", 0.0), ("pinn_dvr_band", 0.1)):
            add_row("4D PINN delta/vega/rho", scale, frontier["grid"][key][0])
    else:
        lines.extend(["", "Skipped the 4D frontier because `fl_pinn_4d.pt` was unavailable."])
    return report, "\n".join(lines)


class _MeanHazardView:
    """A 5D stochastic-mortality model evaluated at its expected hazard, as a four-factor model.

    The gamma-hedging backtest simulates four factors and a Gompertz hazard. ``mortality_age_x0``
    is the issue age whose Gompertz hazard gives the same survival to maturity as the mean of the
    model's CIR hazard, so deaths are paid at nearly the priced rate. Unexpected changes in
    mortality are not simulated, so their hedging risk is missing from the results.
    """

    def __init__(self, model: Any) -> None:
        self.model, self.contract, self.market_params = model, model.contract, model.market_params
        self.bounds, self.device = model.bounds, model.device
        self.mort = model.mortality_params or MortalityParams()
        # One value per day is enough for both integrated hazards.
        t = np.linspace(0.0, self.contract.maturity, round(365 * self.contract.maturity) + 1)
        base = np.trapezoid(gompertz_mortality(t, 60.0), t)
        slope = math.log(gompertz_mortality(1.0, 60.0) / gompertz_mortality(0.0, 60.0))
        self.mortality_age_x0 = 60.0 + math.log(np.trapezoid(self.mean_hazard(t), t) / base) / slope

    def mean_hazard(self, t: Any) -> Any:
        """``E[mu_t]`` for the CIR hazard with target ``mu_bar0 * exp(b t)``."""
        m = self.mort
        decay = np.exp(-m.kappa_mu * np.asarray(t))
        drift = m.kappa_mu * m.mu_bar0 / (m.kappa_mu + m.gompertz_b)
        return m.mu0 * decay + drift * (np.exp(m.gompertz_b * np.asarray(t)) - decay)

    def price_at_inception(self) -> float:
        return float(self.model.price_at_inception())

    def eval_value_and_greeks(self, t: Any, w: Any, a: Any, v: Any = None, r: Any = None, **kwargs: Any) -> Any:
        mu = np.full_like(np.asarray(w, dtype=np.float64), float(self.mean_hazard(t)))
        return self.model.eval_value_and_greeks(t, w, a, v=v, r=r, mu=mu, **kwargs)

    def policy_fn(self, k: int, w: Any, a: Any, v: Any = None, r: Any = None, **kwargs: Any) -> Any:
        mu = np.full_like(np.asarray(w, dtype=np.float64), float(self.mean_hazard(k * self.contract.dt)))
        return self.model.policy_fn(k, w, a, v=v, r=r, mu=mu, **kwargs)


_TC_LEGS = ("tc_equity_bps", "tc_bond_bps", "tc_varswap_bps", "tc_option_bps", "tc_total_bps")


def run_second_order_hedge_showcase(
    ckpt_dir: Path, device: torch.device, seed: int, n_paths: int = 50_000,
) -> tuple[dict[str, Any], str]:
    """Compare delta/vega/rho hedging with and without a gamma leg, with and without mortality.

    Trading costs are charged on all four legs. ``runs`` holds the mortality-off results, and
    ``mortality_on`` those of the 5D checkpoint and of the self-consistent 4D Gompertz checkpoint.
    """
    from pinnsurance.hedging.second_order_hedge import run_second_order_hedging_backtest
    from pinnsurance.models.fl_ratchet_pinn import FLRatchetQVIPINN

    cases = (
        ("4d_no_mortality", "4D, mortality off", "fl_pinn_4d.pt", FLBackwardQVIPINN.load, True),
        ("5d_mean_hazard", "5D, mortality on (expected hazard)", "fl_pinn_5d.pt",
         lambda path, device: _MeanHazardView(FLBackwardQVIPINN.load(path, device=device)), False),
        ("4d_gompertz", "4D, mortality on (Gompertz)", "fl_plain_4d_mort.pt", FLRatchetQVIPINN.load, False),
    )
    keys = ("rmse_bps", "cvar_99_bps", "mean_bps", "std_bps", "mean_tc_bps", "max_conservation_err_bps", *_TC_LEGS)
    reports: dict[str, dict[str, Any]] = {}
    lines = [
        f"Weekly rebalancing on {n_paths:,} common paths. `pinn_dvr` hedges delta, vega and rho. "
        "`pinn_dvr_gamma` adds a rolling at-the-money straddle sized to gamma. One option cannot also "
        "hedge vanna and volga, so their residuals are reported where available. Residuals are mean "
        "absolute values. Residual gamma is not zero because the straddle position is capped (`h_max`).",
        "",
        "Costs are charged on every leg: equity at the quoted rate, bonds at 0.2x, variance swaps at 0.5x "
        "and option premium at 2x of it. These ratios are illustrative, not market data. The straddle is a "
        "synthetic instrument without smile or quote risk, so its benefit is an upper-end estimate.",
        "",
        "The 5D row evaluates the stochastic-mortality model at its expected hazard and pays deaths at a "
        "Gompertz hazard with the same survival to maturity. It leaves out unexpected mortality changes.",
        "",
        "| Model | Cost (bps) | Band | Strategy | RMSE (bps) | CVaR 99% (bps) | Equity cost | Bond cost "
        "| Var-swap cost | Option cost | Total cost (bps) | Residual gamma | Residual vanna | Residual volga "
        "| Ledger error (bps) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    for case, label, filename, load, cross in cases:
        path = ckpt_dir / filename
        if not path.exists():
            print(f"[v3: second-order hedge] Skipping {label} (missing {path})", flush=True)
            lines.append(f"| {label} |" + " |" * 13 + f" skipped, `{filename}` is missing |")
            continue
        model = load(path, device=device)
        report: dict[str, Any] = {
            "label": label, "checkpoint": str(path), "n_paths": n_paths, "substeps_per_year": 52,
            "cross_greeks": cross, "multi_leg_tc": True,
            "mortality_age_x0": getattr(model, "mortality_age_x0", None), "runs": {},
        }
        for tc_bps, band_scale in ((0.0, 0.0), (10.0, 0.1)):
            t0 = time.perf_counter()
            run = run_second_order_hedging_backtest(
                model, n_paths=n_paths, substeps_per_year=52, seed=seed, device=device,
                tc_bps=tc_bps, band_scale=band_scale, multi_leg_tc=True, compute_fl_cross_greeks=cross,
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
                    f"| {label} | {tc_bps:g} | {band_scale:g} | `{name}` | {row['rmse_bps']:.2f} "
                    f"| {row['cvar_99_bps']:.2f} | {' | '.join(f'{row[key]:.2f}' for key in _TC_LEGS)} "
                    f"| {_fmt(row['residual_gamma'])} | {_fmt(row['residual_vanna'])} "
                    f"| {_fmt(row['residual_volga'])} | {row['max_conservation_err_bps']:.1e} |"
                )
            report["runs"][f"tc_{tc_bps:g}bps"] = {
                "tc_bps": tc_bps, "band_scale": band_scale, "strategies": rows,
                "tc_rates_bps": run["tc_rates_bps"], "tc_scope": run["tc_scope"],
                "option_pricing_mode": run["option_pricing_mode"],
                "nonfinite_greek_count": run["nonfinite_greek_count"],
                "max_conservation_err_bps": run["max_conservation_err_bps"], "elapsed_sec": elapsed,
            }
            print(
                f"[v3: second-order hedge] {label}, tc={tc_bps:g} bps, band={band_scale:g}: RMSE bps "
                f"dvr={rows['pinn_dvr']['rmse_bps']:.2f}, dvr+gamma={rows['pinn_dvr_gamma']['rmse_bps']:.2f}, "
                f"total cost bps {rows['pinn_dvr']['tc_total_bps']:.2f} / {rows['pinn_dvr_gamma']['tc_total_bps']:.2f}, "
                f"ledger err={run['max_conservation_err_bps']:.1e} bps, elapsed={elapsed:.2f}s",
                flush=True,
            )
        reports[case] = report
        del model
        _cleanup()
    if not reports:
        return {}, ""
    return (
        {
            **reports.get("4d_no_mortality", {}),
            "mortality_on": {k: v for k, v in reports.items() if k != "4d_no_mortality"},
        },
        "\n".join(lines),
    )


# Central-difference steps for the implicit-function sensitivities, in the units of each parameter.
_IFT_BUMPS = {"g": 1e-4, "kappa": 1e-4, "x0": 1e-2, "rho_sv": 1e-3}


def verify_fair_fees(
    pino: Any, report: Mapping[str, Any], device: torch.device, seed: int, n_paths: int
) -> dict[str, Any]:
    """Check the converged fair-fee roots against Monte Carlo and finite differences.

    ``eps`` is the simulated value of the PINO's own policy at the root minus the target value.
    To first order, the fee that removes it differs by ``Delta_alpha = -eps / V_alpha``. The
    simulated value is a lower bound on the optimal one, so the corrected fee tends to be low.
    """
    from pinnsurance.analysis.fair_fee_surface import solve_fair_fee_newton
    from pinnsurance.solvers.lsm import evaluate_policy_oos

    t0 = time.perf_counter()
    kappa, rho = report["kappa"], report["rho_sv"]
    rows: list[dict[str, Any]] = []
    for i, root in enumerate(report["rows"]):
        row: dict[str, Any] = {"g": root["g"], "x0": root["x0"], "alpha_star": root["alpha_star"]}
        rows.append(row)
        if not root["converged"]:
            row["skipped"] = "root did not converge"
            continue
        psi = np.array([root["alpha_star"], root["g"], kappa, root["x0"], rho])
        contract = dataclasses.replace(
            pino.contract, fee_rate=root["alpha_star"], guaranteed_rate=root["g"], surrender_penalty=kappa
        )
        params = dataclasses.replace(pino.hhw_params, rho_sv=rho, mortality_age_x0=root["x0"])
        oos = evaluate_policy_oos(
            pino.policy_fn_for_params(psi), dim=4, contract=contract, params=params, n_paths=n_paths,
            seed=seed + 7_000 + i, device=device, mortality_age_x0=root["x0"], control_variate=True,
        )
        slope = root["dV_dalpha"]
        eps = float(oos["price"]) - root["value_at_alpha"]
        delta = -eps / slope
        row.update(
            mc_price=float(oos["price"]), mc_se=float(oos["std_err"]), eps_bps=1e4 * eps,
            z_score=eps / float(oos["std_err"]) if oos["std_err"] > 0 else None,
            dV_dalpha=slope, fee_error_bps=1e4 * delta,
            fee_error_se_bps=1e4 * float(oos["std_err"]) / abs(slope), sensitivities={},
        )
        base = {"g": root["g"], "kappa": kappa, "x0": root["x0"], "rho_sv": rho}
        for name, h in _IFT_BUMPS.items():
            up, down = (
                solve_fair_fee_newton(pino, **{**base, name: base[name] + sign * h}, tol=1e-11, max_iter=40)
                for sign in (1.0, -1.0)
            )
            fd = (
                (up["alpha_star"] - down["alpha_star"]) / (2.0 * h)
                if up["converged"] and down["converged"]
                else None
            )
            ift = root["ift_sensitivities"][name]
            row["sensitivities"][name] = {
                "ift": ift, "central_fd": fd,
                "relative_diff": None if fd is None else abs(ift - fd) / max(abs(fd), 1e-12),
            }
    checked = [r for r in rows if "skipped" not in r]
    diffs = [
        s["relative_diff"] for r in checked for s in r["sensitivities"].values() if s["relative_diff"] is not None
    ]
    return {
        "n_paths": int(n_paths), "bumps": dict(_IFT_BUMPS), "rows": rows, "n_checked": len(checked),
        "max_abs_fee_error_bps": max((abs(r["fee_error_bps"]) for r in checked), default=None),
        "max_abs_eps_bps": max((abs(r["eps_bps"]) for r in checked), default=None),
        "max_ift_relative_diff": max(diffs, default=None),
        "n_fd_unavailable": 4 * len(checked) - len(diffs),
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def _format_fair_fee_check(check: Mapping[str, Any]) -> str:
    lines = [
        "### Independent check of the roots", "",
        f"Each root is repriced with {check['n_paths']:,} Monte Carlo paths under the PINO's own policy. `eps` is "
        "that value minus the PINO value at the root, and `Delta_alpha = -eps / V_alpha` the first-order fee error "
        "it implies, with one standard error. The simulated value is a lower bound, so the corrected fee tends to "
        "be low. IFT sensitivities are compared with central differences of re-solved roots.", "",
        "| Guarantee | Age | Fee (bp) | MC value ± SE | eps (bps) | Delta_alpha (bp) | Largest IFT vs FD difference |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in check["rows"]:
        head = f"| {r['g']:.2%} | {r['x0']:g} | {1e4 * r['alpha_star']:.2f} "
        if "skipped" in r:
            lines.append(head + f"| {r['skipped']} | — | — | — |")
            continue
        diffs = [s["relative_diff"] for s in r["sensitivities"].values() if s["relative_diff"] is not None]
        lines.append(
            head + f"| {r['mc_price']:.5f} ± {r['mc_se']:.5f} | {r['eps_bps']:+.1f} "
            f"| {r['fee_error_bps']:+.2f} ± {r['fee_error_se_bps']:.2f} "
            f"| {f'{max(diffs):.1e}' if diffs else 'n/a'} |"
        )
    return "\n".join(lines)


def run_fair_fee_showcase(
    ckpt_dir: Path, device: torch.device, seed: int = 2026, n_paths: int = 50_000
) -> tuple[dict[str, Any], str]:
    """Solve for fees that make the contract worth its premium, using the v4 or v3 PINO."""
    path = _find_pino_checkpoint(ckpt_dir, ("pino_4d_v4.pt", "pino_4d_v3.pt"))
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
    check = verify_fair_fees(pino, report, device, seed, n_paths)
    report["verification"] = check
    report["elapsed_sec"] = float(time.perf_counter() - t0)
    print(
        f"[v3: fair fee] ({path.name}) {report['n_converged']}/{len(rows)} roots converged, "
        f"max iterations={max(row['iterations'] for row in rows)}, elapsed={report['elapsed_sec']:.2f}s",
        flush=True,
    )
    if check["n_checked"]:
        ift_note = "n/a" if check["max_ift_relative_diff"] is None else f"{check['max_ift_relative_diff']:.1e}"
        print(
            f"[v3: fair fee] MC repricing of {check['n_checked']} roots: max |eps|={check['max_abs_eps_bps']:.1f} bps, "
            f"max |Delta_alpha|={check['max_abs_fee_error_bps']:.2f} bp, max IFT vs FD relative difference={ift_note}",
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
    return report, f"{note}\n\n{table}\n\n{_format_fair_fee_check(check)}"


def _normalize_absent_boundary(part: dict[str, Any]) -> None:
    """Represent missing roots and their undefined differences as JSON nulls."""
    boundary, shift = part["boundary"], part["shift"]
    for key in ("w_surr", "residual"):
        boundary[key] = np.where(boundary["found"], boundary[key], None).tolist()
    missing = np.isnan(shift["w_surr"])
    for key in ("w_surr", "dw_dv", "dw_dr"):
        values = shift[key]
        shift[key] = np.where(np.isnan(values) & missing, None, values).tolist()


def _v3_json_payload(payload: dict[str, Any]) -> dict[str, Any]:
    # The raw empirical CDF need not reach 99.5% with unnormalized importance weights.
    importance = payload.get("solvency2_is") or {}
    pooled = importance.get("scr_metrics") or {}
    raw = pooled.get("var_995_raw_cdf")
    if raw is not None and math.isnan(raw):
        pooled["var_995_raw_cdf"] = None
        print("[v3] Pooled var_995_raw_cdf unavailable (raw CDF below 0.995). Stored as null.", flush=True)
    replicates = importance.get("replicate_metrics") or []
    absent = 0
    for row in replicates:
        raw = row.get("var_995_raw_cdf")
        if raw is not None and math.isnan(raw):
            row["var_995_raw_cdf"] = None
            absent += 1
    if absent:
        importance["raw_cdf_unreached_count"] = absent
        print(f"[v3] var_995_raw_cdf unavailable in {absent}/{len(replicates)} replicates "
              "(raw CDF below 0.995). Stored as null.", flush=True)
    return stamp_nonfinite_conversions(payload, "v3")


def run_free_boundary_showcase(
    ckpt_dir: Path, device: torch.device, k: int = 5, a_val: float = 1.0, reference_k: int = 1,
) -> tuple[dict[str, Any], str]:
    """Locate the 4D surrender boundary and its shift with variance and the short rate.

    With the default fee and penalty no surrender region exists at ``k = 5``, so an early
    anniversary is evaluated as well.
    """
    path = ckpt_dir / "fl_pinn_4d.pt"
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
        _normalize_absent_boundary(part)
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
    p.add_argument(
        "--out-dir", type=str, default=None,
        help="output directory (default: results in standard mode, results_quick in quick mode)",
    )
    p.add_argument(
        "--checkpoint-dir", type=str, default=None,
        help="directory of saved models, read only (default: OUT_DIR/checkpoints, or results/checkpoints if it has none)",
    )
    p.add_argument(
        "--force-overwrite", action="store_true",
        help="allow --ablation-mode quick to write into results/ and replace the standard outputs there",
    )
    p.add_argument(
        "--sr-points", type=int, default=None,
        help="states per slice of the multi-period SR 26-2 sweep (default: 4096 standard, 64 quick)",
    )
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
        "--mc-paths", type=int, default=None,
        help="antithetic paths for the hybrid MC parity check, even (default: 60000 standard, 2000 quick)",
    )
    return p


def _resolve_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    """Output and checkpoint directories, refusing quick-mode writes into the standard ``results/``."""
    quick = args.ablation_mode == "quick"
    out_dir = Path(args.out_dir or ("results_quick" if quick else "results"))
    protected = {Path("results").resolve(), (_REPO_ROOT / "results").resolve()}
    if quick and out_dir.resolve() in protected and not args.force_overwrite:
        raise ValueError(
            f"--ablation-mode quick would overwrite the standard metrics in '{out_dir}'. "
            "Use another --out-dir (default: results_quick) or pass --force-overwrite."
        )
    if args.checkpoint_dir is not None:
        return out_dir, Path(args.checkpoint_dir)
    ckpt_dir = out_dir / "checkpoints"
    if not any(ckpt_dir.glob("*.pt")):
        ckpt_dir = _REPO_ROOT / "results" / "checkpoints"
    return out_dir, ckpt_dir


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        out_dir, ckpt_dir = _resolve_dirs(args)
    except ValueError as exc:
        parser.error(str(exc))
    sizes = _SIZES[args.ablation_mode]
    sr_points = args.sr_points if args.sr_points is not None else sizes["sr_points"]
    set_seed(args.seed)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(
        f"=== PinnSurance v3 Modules Showcase | device={device} | ablation={args.ablation_mode} | "
        f"checkpoints={ckpt_dir} ===",
        flush=True,
    )
    manifest = build_run_manifest(argv, device, ckpt_dir.glob("*.pt"))
    manifest["checkpoint_dir"] = str(ckpt_dir)

    calib = run_calibration_showcase(
        seed=args.seed,
        n_mc_paths=args.mc_paths if args.mc_paths is not None else sizes["mc_paths"],
        maturities=sizes["parity_maturities"],
        n_strikes=sizes["parity_strikes"],
        n_regimes=sizes["parity_regimes"],
    )
    yield_curve = run_yield_curve_showcase(args.seed)
    sr11_7, sr11_md = run_sr11_7_showcase(
        ckpt_dir=ckpt_dir, device=device, seed=args.seed, n_points=args.n_sr11_points
    )
    sr26_2, sr26_md = run_sr26_2_multi_period_showcase(ckpt_dir, device, args.seed, n_points=sr_points)
    ifrs17_reports, ifrs17_md = run_ifrs17_showcase(
        ckpt_dir=ckpt_dir,
        device=device,
        seed=args.seed,
        n_policies=args.ifrs17_policies,
        n_scenarios=args.ifrs17_scenarios,
        new_business_load=args.new_business_load,
    )
    solvency2, solvency2_md = run_solvency2_showcase(ckpt_dir, device, args.seed, sizes)
    ablation, ablation_md = run_ablation_showcase(
        mode=args.ablation_mode, device=device, seed=args.seed
    )
    fd_convergence, pinn_convergence, convergence_md = run_convergence_showcase(
        mode=args.ablation_mode, device=device, seed=args.seed
    )

    bands, bands_md = run_no_trade_band_showcase(ckpt_dir, device, args.seed, sizes["band_paths"])
    second_order, second_order_md = run_second_order_hedge_showcase(
        ckpt_dir, device, args.seed, n_paths=sizes["hedge_paths"]
    )
    fair_fee, fair_fee_md = run_fair_fee_showcase(ckpt_dir, device, args.seed, sizes["reprice_paths"])
    boundary, boundary_md = run_free_boundary_showcase(ckpt_dir, device)
    payload: dict[str, Any] = {
        "run_manifest": manifest,
        "meta": {
            "device": str(device),
            "seed": int(args.seed),
            "ablation_mode": args.ablation_mode,
            "sr_points": int(sr_points),
            "total_elapsed_sec": float(time.perf_counter() - t_all),
        },
        "calibration": calib,
        "yield_curve_hw": yield_curve,
        "sr11_7": sr11_7,
        "sr26_2_multi_period": sr26_2,
        **ifrs17_reports,
        **solvency2,
        "ablation": ablation,
        "fd_convergence": fd_convergence,
        "pinn_convergence": pinn_convergence,
        "no_trade_band": bands,
        "second_order_hedge": second_order,
        "fair_fee_frontier": fair_fee,
        "free_boundary": boundary,
    }

    json_path = out_dir / "v3_modules_metrics.json"
    if json_path.exists():
        with json_path.open(encoding="utf-8") as f:
            previous = json.load(f)
        payload["run_manifest_history"] = previous.get("run_manifest_history", []) + (
            [previous["run_manifest"]] if previous.get("run_manifest") else []
        )
    payload = _v3_json_payload(payload)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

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
    if sr26_md:
        md_parts.extend(["## 2b. SR 26-2 Multi-Period Validation (supersedes SR 11-7)", "", sr26_md, ""])
    if ifrs17_md["ifrs17"]:
        md_parts.extend(["## 3a. IFRS 17 VFA: In-Force Portfolio", "", ifrs17_md["ifrs17"], ""])
    if ifrs17_md["ifrs17_new_business"]:
        md_parts.extend(
            ["## 3b. IFRS 17 VFA: New-Business Cohort", "", ifrs17_md["ifrs17_new_business"], ""]
        )
    if solvency2_md:
        md_parts.extend(["## 3c. Solvency II: Importance Sampling, One-Year Forward Run and FP32 Parity", "", solvency2_md, ""])
    if ablation_md:
        md_parts.extend(["## 4. `fltorch` Architecture & Solver Ablation", "", ablation_md, ""])
    md_parts.extend(["## 4b. Convergence Analysis", "", convergence_md, ""])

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

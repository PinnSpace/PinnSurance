# PinnSurance v3 Extended Modules Summary

- **Device:** `cuda` | **Seed:** `2026` | **Total Elapsed:** `478.35s`

## 1. Heston + Hull-White 1F Synthetic Market Calibration

- **Quotes:** 5 x 7 synthetic implied vols with `2 bps` Gaussian noise | **Equity model:** hybrid H1-HW
- **Fit to noisy quotes:** IV RMSE `1.653 bps` (max `3.629 bps`)
- **Feller Ratio:** `1.7925` | **Min Corr Eig:** `0.27010` | **Runtime:** `1.94s`

### Parameter Recovery

Zero-coupon bond and caplet quotes are noise-free, so the rate parameters are recovered almost exactly.

| Parameter | True | Calibrated | Error | Relative error |
| :--- | ---: | ---: | ---: | ---: |
| `v0` | 0.04000 | 0.03999 | -1.24e-05 | -0.03% |
| `kappa_v` | 2.00000 | 2.00083 | +8.30e-04 | +0.04% |
| `theta_v` | 0.04000 | 0.04000 | +3.89e-06 | +0.01% |
| `xi` | 0.30000 | 0.29884 | -1.16e-03 | -0.39% |
| `rho_sv` | -0.70000 | -0.70197 | -1.97e-03 | -0.28% |
| `kappa_r` | 0.50000 | 0.50000 | +7.39e-14 | +0.00% |
| `theta_r` | 0.03000 | 0.03000 | -4.16e-17 | -0.00% |
| `sigma_r` | 0.01500 | 0.01500 | +1.02e-15 | +0.00% |

### Hybrid Monte Carlo Parity

Full Heston + HW1F simulation: 60,000 antithetic paths and 24 substeps per year, for 5 parameter regimes with 35 quotes each. Both formulas and both simulations use the same zero yield per maturity. Uplift is the implied-vol increase caused by stochastic rates; the MC uplift uses a `sigma_r = 0` twin run on the same random numbers. The last column compares that twin with the pure Heston formula, which it should reproduce, so it measures simulation error. Values are in bps.

| Regime | Hybrid − MC RMSE | Hybrid − MC max | Pure − MC RMSE | Mean MC SE | Uplift RMSE | Uplift outside 2 SE | Simulation error RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 7.7 | 13.3 | 31.9 | 7.7 | 3.6 | 19 / 35 | 7.3 |
| high vol-of-vol | 23.2 | 58.3 | 42.4 | 7.4 | 6.1 | 28 / 35 | 24.1 |
| slow variance reversion | 16.6 | 44.9 | 37.0 | 9.4 | 5.7 | 22 / 35 | 16.1 |
| high rate volatility | 9.9 | 21.7 | 98.5 | 7.9 | 7.5 | 19 / 35 | 8.1 |
| negative equity-rate correlation | 6.3 | 15.4 | 31.5 | 7.8 | 3.4 | 25 / 35 | 6.2 |

At-the-forward quotes of the base regime, with one standard error after `±`:

| T | K | Pure Heston IV | Hybrid IV | MC IV | Hybrid − MC | Formula uplift | MC uplift |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1.0151 | 1932.4 | 1939.7 | 1948.3 ± 7.5 | -8.6 | 7.3 | 6.9 ± 0.3 |
| 1 | 1.0304 | 1911.9 | 1926.0 | 1920.3 ± 7.5 | 5.7 | 14.1 | 13.4 ± 0.5 |
| 2 | 1.0617 | 1908.8 | 1934.5 | 1921.3 ± 7.5 | 13.3 | 25.7 | 23.5 ± 0.8 |
| 3 | 1.0938 | 1914.2 | 1949.0 | 1952.7 ± 7.4 | -3.7 | 34.8 | 35.2 ± 1.0 |
| 5 | 1.1606 | 1923.4 | 1970.8 | 1967.8 ± 7.0 | 3.0 | 47.4 | 46.8 ± 1.3 |

### Model Limitations

- The rate curve is Vasicek (constant theta_r), so it cannot fit an arbitrary initial yield curve.
- The calibration errors are a round trip: the same formula generates and fits the quotes. They measure noise and identifiability, not the error of the formula against the simulated SDE.
- The equity fit uses the H1-HW hybrid approximation, which replaces sqrt(v_t) by its expectation in the equity-rate covariance.
- The Monte Carlo parity check is the evidence on SDE error. It covers 5 parameter sets with 35 quotes each, and includes time-discretization error from the Euler variance scheme.

## 1b. Time-Dependent Hull-White 1F Yield-Curve Fit

- **Curve:** 12 synthetic zero rates, 4.30% at the short end, peak 4.85%, 3.78% at 30 years.
- **Curve reproduction:** max discount-factor error `0.00e+00`, within the `1e-13` tolerance. The model fits the curve by construction, so this checks the implementation, not predictive accuracy.
- **Caplets:** 18 quotes with `0.1 bps` of notional noise. RMSE `0.0694 bps` against the quotes and `0.0036 bps` against the noise-free prices.
- **Parameters (fitted / true):** `kappa_r` 0.11986 / 0.12000, `sigma_r` 0.01100 / 0.01100. The same model generates and fits the quotes.
- **Effective constant `theta_r` by horizon:** 5 years 5.4959%, 10 years 4.1574%.
- **Constant-parameter projection for the 4D solvers:** zero-rate error `0.0e+00 bps` at the 10-year horizon and up to `57.5 bps` at the other maturities.

## 2. SR 11-7 PDE Residual Validation & Hessian Cross-Greeks

### SR 11-7 Validation — 2D (`t=0.5`)

# SR 11-7 PDE Validation Report (2D, t=0.5000)

- **Points evaluated**: 512
- **Basic bounds check**: **FAIL**

## PDE Residual Summary

| Metric | Value |
| --- | ---: |
| RMS Residual | `1.056e-03` |
| Relative RMS Residual | `5.794e-04` |
| Max Abs Residual | `2.488e-03` |
| P95 Abs Residual | `1.716e-03` |
| Median Abs Residual | `9.693e-04` |

## No-Arbitrage & Monotonicity Checks

| Check / Quantile | Value |
| --- | ---: |
| Fraction V >= 0 | `1.0000` |
| Fraction delta >= -1e-3 | `0.9980` |
| Fraction gamma >= -1e-3 | `0.8828` |
| Fraction V_a >= -1e-3 | `0.9375` |
| V min | `2.0034e-01` |
| V max | `3.3978e+00` |
| delta min | `-1.2682e-03` |
| delta max | `8.9421e-01` |
| gamma min | `-3.2779e-03` |
| gamma p05 | `-1.5228e-03` |
| gamma p95 | `1.3870e+00` |

## Worst No-Arbitrage Violations by Check

A violation is a value below `-1e-3`. Coordinates locate the minimum of each check, whether or not it is a violation.

| Check | Violations | Min Value | Coordinates |
| --- | ---: | ---: | --- |
| delta | 1 | `-1.2682e-03` | `w=0.2019, a=0.9037` |
| gamma | 60 | `-3.2779e-03` | `w=0.3111, a=0.8477` |
| V_a | 32 | `-1.7984e-03` | `w=3.7799, a=0.3307` |

## Greeks Summary

| Greek | Mean | Std | P05 | P95 |
| --- | ---: | ---: | ---: | ---: |
| `value` | `1.8222e+00` | `8.9392e-01` | `5.0788e-01` | `3.2422e+00` |
| `delta` | `8.1404e-01` | `2.1092e-01` | `1.5136e-01` | `8.9368e-01` |
| `gamma` | `1.9561e-01` | `5.6390e-01` | `-1.5228e-03` | `1.3870e+00` |
| `sens_a` | `1.0058e-01` | `2.1981e-01` | `-1.0883e-03` | `7.8468e-01` |
| `convex_a` | `1.5457e-01` | `5.7298e-01` | `-4.7354e-01` | `1.2506e+00` |
| `cross_wa` | `-2.0378e-01` | `5.2000e-01` | `-1.4421e+00` | `6.2255e-03` |
| `theta` | `2.6569e-02` | `1.4396e-02` | `2.9390e-03` | `4.9068e-02` |

## Top Worst-Residual Points

| # | w | a | V | Residual |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `0.7756` | `0.8942` | `8.6114e-01` | `-2.488e-03` |
| 2 | `0.6966` | `0.9411` | `8.6860e-01` | `2.297e-03` |
| 3 | `1.0105` | `0.5886` | `9.3011e-01` | `-2.117e-03` |
| 4 | `0.9751` | `0.1517` | `8.7946e-01` | `2.112e-03` |
| 5 | `1.0972` | `0.1841` | `9.8909e-01` | `2.049e-03` |

### SR 11-7 Validation — 4D (`t=0.5`)

# SR 11-7 PDE Validation Report (4D, t=0.5000)

- **Points evaluated**: 512
- **Basic bounds check**: **FAIL**

## PDE Residual Summary

| Metric | Value |
| --- | ---: |
| RMS Residual | `8.427e-04` |
| Relative RMS Residual | `4.621e-04` |
| Max Abs Residual | `3.836e-03` |
| P95 Abs Residual | `1.643e-03` |
| Median Abs Residual | `4.514e-04` |

## No-Arbitrage & Monotonicity Checks

| Check / Quantile | Value |
| --- | ---: |
| Fraction V >= 0 | `1.0000` |
| Fraction delta >= -1e-3 | `1.0000` |
| Fraction gamma >= -1e-3 | `0.9785` |
| Fraction V_a >= -1e-3 | `0.9922` |
| V min | `1.9286e-01` |
| V max | `3.4005e+00` |
| delta min | `-6.4161e-05` |
| delta max | `8.9413e-01` |
| gamma min | `-4.2457e-03` |
| gamma p05 | `-2.8438e-04` |
| gamma p95 | `1.3237e+00` |

## Worst No-Arbitrage Violations by Check

A violation is a value below `-1e-3`. Coordinates locate the minimum of each check, whether or not it is a violation.

| Check | Violations | Min Value | Coordinates |
| --- | ---: | ---: | --- |
| delta | 0 | `-6.4161e-05` | `w=0.2624, a=0.8967, v=0.0659, r=0.0731` |
| gamma | 11 | `-4.2457e-03` | `w=0.4780, a=0.0534, v=0.0804, r=0.0182` |
| V_a | 4 | `-2.8954e-03` | `w=2.2937, a=0.7429, v=0.0225, r=0.1019` |

## Greeks Summary

| Greek | Mean | Std | P05 | P95 |
| --- | ---: | ---: | ---: | ---: |
| `value` | `1.8234e+00` | `8.9306e-01` | `5.1485e-01` | `3.2425e+00` |
| `delta` | `8.1478e-01` | `2.0434e-01` | `1.8559e-01` | `8.9355e-01` |
| `gamma` | `1.8829e-01` | `5.3241e-01` | `-2.8438e-04` | `1.3237e+00` |
| `sens_a` | `1.0458e-01` | `2.1501e-01` | `6.1897e-04` | `7.5472e-01` |
| `convex_a` | `1.5315e-01` | `5.3127e-01` | `-5.9061e-01` | `1.1455e+00` |
| `cross_wa` | `-1.9800e-01` | `4.6523e-01` | `-1.2310e+00` | `1.8771e-03` |
| `theta` | `2.6613e-02` | `1.4880e-02` | `3.1822e-03` | `4.9128e-02` |
| `vega_v` | `2.2398e-02` | `3.7663e-02` | `5.4256e-05` | `1.1140e-01` |
| `volga` | `1.3173e-02` | `7.7607e-02` | `-8.0090e-02` | `8.7414e-02` |
| `vanna` | `-3.7751e-03` | `1.4201e-01` | `-1.2722e-01` | `8.1719e-02` |
| `rho` | `-8.3465e-02` | `1.6450e-01` | `-4.5740e-01` | `2.5243e-03` |
| `rate_convexity` | `5.2863e-01` | `1.3835e+00` | `-3.3452e-01` | `3.1011e+00` |
| `cross_wr` | `9.7852e-02` | `2.3340e-01` | `-1.2537e-02` | `5.9812e-01` |
| `cross_vr` | `-6.7496e-02` | `1.2078e-01` | `-3.1161e-01` | `4.3305e-02` |

## Top Worst-Residual Points

| # | w | a | v | r | V | Residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.4120` | `0.9450` | `0.2215` | `0.0336` | `1.3292e+00` | `-3.836e-03` |
| 2 | `1.2923` | `0.8757` | `0.2036` | `0.0163` | `1.2250e+00` | `-3.367e-03` |
| 3 | `2.2781` | `0.9393` | `0.2010` | `0.0457` | `2.0532e+00` | `2.597e-03` |
| 4 | `0.3532` | `0.2386` | `0.1929` | `-0.0008` | `3.4436e-01` | `2.583e-03` |
| 5 | `1.5926` | `0.9001` | `0.1934` | `-0.0123` | `1.4766e+00` | `-2.540e-03` |

### SR 11-7 Validation — 5D (`t=0.5`)

# SR 11-7 PDE Validation Report (5D, t=0.5000)

- **Points evaluated**: 512
- **Basic bounds check**: **FAIL**

## PDE Residual Summary

| Metric | Value |
| --- | ---: |
| RMS Residual | `1.136e-03` |
| Relative RMS Residual | `6.220e-04` |
| Max Abs Residual | `5.982e-03` |
| P95 Abs Residual | `2.247e-03` |
| Median Abs Residual | `6.780e-04` |

## No-Arbitrage & Monotonicity Checks

| Check / Quantile | Value |
| --- | ---: |
| Fraction V >= 0 | `1.0000` |
| Fraction delta >= -1e-3 | `1.0000` |
| Fraction gamma >= -1e-3 | `0.9922` |
| Fraction V_a >= -1e-3 | `0.9883` |
| V min | `2.0137e-01` |
| V max | `3.4038e+00` |
| delta min | `4.7663e-03` |
| delta max | `8.9657e-01` |
| gamma min | `-3.2113e-02` |
| gamma p05 | `-4.9813e-04` |
| gamma p95 | `1.3730e+00` |

## Worst No-Arbitrage Violations by Check

A violation is a value below `-1e-3`. Coordinates locate the minimum of each check, whether or not it is a violation.

| Check | Violations | Min Value | Coordinates |
| --- | ---: | ---: | --- |
| delta | 0 | `4.7663e-03` | `w=0.4023, a=0.8423, v=0.1053, r=0.0772, mu=0.0075` |
| gamma | 4 | `-3.2113e-02` | `w=0.2317, a=0.0967, v=0.2283, r=0.1073, mu=0.0309` |
| V_a | 6 | `-2.9310e-03` | `w=2.7922, a=0.5192, v=0.0329, r=0.0726, mu=0.0056` |

## Greeks Summary

| Greek | Mean | Std | P05 | P95 |
| --- | ---: | ---: | ---: | ---: |
| `value` | `1.8258e+00` | `8.9581e-01` | `4.9639e-01` | `3.2444e+00` |
| `delta` | `8.1910e-01` | `1.9798e-01` | `3.3036e-01` | `8.9517e-01` |
| `gamma` | `1.8874e-01` | `5.6537e-01` | `-4.9813e-04` | `1.3730e+00` |
| `sens_a` | `1.0327e-01` | `2.0740e-01` | `6.9258e-04` | `6.7070e-01` |
| `convex_a` | `1.5683e-01` | `5.5809e-01` | `-5.9283e-01` | `1.2789e+00` |
| `cross_wa` | `-1.9895e-01` | `5.0192e-01` | `-1.2610e+00` | `4.5697e-03` |
| `theta` | `2.2565e-02` | `1.2316e-02` | `3.3023e-03` | `4.2285e-02` |
| `vega_v` | `2.0305e-02` | `3.6235e-02` | `-1.5324e-03` | `1.0804e-01` |
| `volga` | `2.6274e-02` | `8.1263e-02` | `-9.0656e-02` | `1.5338e-01` |
| `vanna` | `-7.2933e-03` | `1.1426e-01` | `-1.4798e-01` | `9.6120e-02` |
| `rho` | `-7.6250e-02` | `1.3406e-01` | `-3.9213e-01` | `-6.0384e-04` |
| `rate_convexity` | `5.8170e-01` | `1.1392e+00` | `-4.5329e-01` | `2.7031e+00` |
| `cross_wr` | `8.1261e-02` | `2.1116e-01` | `-1.0790e-02` | `5.6720e-01` |
| `cross_vr` | `-3.4513e-02` | `1.1655e-01` | `-2.7928e-01` | `5.3688e-02` |
| `mort_sens` | `1.0253e-01` | `1.0967e-01` | `-1.2246e-01` | `2.1752e-01` |
| `mort_convexity` | `1.2482e+00` | `7.5725e-01` | `2.8721e-02` | `2.4263e+00` |
| `cross_wmu` | `9.4624e-02` | `1.8832e-01` | `-6.2024e-02` | `5.3906e-01` |
| `cross_vmu` | `-6.3005e-03` | `5.9122e-02` | `-9.5620e-02` | `8.9669e-02` |
| `cross_rmu` | `1.5307e-01` | `6.7617e-01` | `-4.4493e-01` | `1.4112e+00` |

## Top Worst-Residual Points

| # | w | a | v | r | mu | V | Residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.7732` | `0.8786` | `0.0905` | `0.1061` | `0.0466` | `8.1622e-01` | `5.982e-03` |
| 2 | `1.3805` | `0.7549` | `0.2300` | `0.0835` | `0.0548` | `1.2736e+00` | `-5.692e-03` |
| 3 | `1.2183` | `0.7160` | `0.2261` | `0.0998` | `0.0497` | `1.1290e+00` | `-5.077e-03` |
| 4 | `0.4944` | `0.8946` | `0.1860` | `0.0973` | `0.0554` | `7.7439e-01` | `-3.990e-03` |
| 5 | `0.5990` | `0.6898` | `0.0702` | `0.1093` | `0.0427` | `6.3597e-01` | `3.846e-03` |


## 2b. SR 26-2 Multi-Period Validation (supersedes SR 11-7)

All contract periods x 5 time slices (tau / dt = 0.05, 0.25, 0.5, 0.75, 0.95) x every saved training seed, with 4,096 Sobol states per slice in the interior and again in the depleted corner. Interior anniversaries use one-sided secants, because the value has kinks there. Values below `-1e-3` are violations. The 99% rule and the residual limit are project choices, not requirements of the guidance.

| Model | Checkpoint | Delta violations (worst) | Gamma violations (worst) | V_a violations (worst) | Max PDE RMS | Slices failing 99% | Slices failing PDE limit | 99% gate | Strict gate |
|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 2D | `fl_pinn_2d.pt` | 27,294 / 557,056 (-7.24e-02) | 31,749 / 409,600 (-2.41e+01) | 16,310 / 557,056 (-4.82e-02) | 2.48e-03 | 108 / 118 | 0 / 100 | FAIL | FAIL |
| 2D | `fl_pinn_2d_s2027.pt` | 32,582 / 557,056 (-4.80e-02) | 53,170 / 409,600 (-3.66e+00) | 12,480 / 557,056 (-1.13e-02) | 2.10e-03 | 108 / 118 | 0 / 100 | FAIL | FAIL |
| 2D | `fl_pinn_2d_s2028.pt` | 35,831 / 557,056 (-3.47e-02) | 42,685 / 409,600 (-2.05e+00) | 14,140 / 557,056 (-2.87e-02) | 1.51e-03 | 107 / 118 | 0 / 100 | FAIL | FAIL |
| 4D | `fl_pinn_4d.pt` | 21,435 / 557,056 (-8.30e-02) | 32,145 / 409,600 (-6.27e+00) | 9,482 / 557,056 (-5.21e-02) | 2.52e-03 | 115 / 118 | 0 / 100 | FAIL | FAIL |
| 4D | `fl_pinn_4d_s2027.pt` | 21,442 / 557,056 (-1.11e-01) | 35,414 / 409,600 (-7.67e+00) | 10,220 / 557,056 (-2.33e-02) | 3.47e-03 | 118 / 118 | 0 / 100 | FAIL | FAIL |
| 4D | `fl_pinn_4d_s2028.pt` | 24,453 / 557,056 (-7.44e-02) | 31,892 / 409,600 (-6.08e+00) | 9,481 / 557,056 (-8.05e-02) | 3.10e-03 | 113 / 118 | 0 / 100 | FAIL | FAIL |
| 5D | `fl_pinn_5d.pt` | 19,193 / 557,056 (-7.39e-02) | 34,626 / 409,600 (-8.56e+00) | 5,212 / 557,056 (-2.43e-02) | 3.49e-03 | 118 / 118 | 0 / 100 | FAIL | FAIL |
| 5D | `fl_pinn_5d_s2027.pt` | 19,184 / 557,056 (-9.45e-02) | 36,619 / 409,600 (-1.23e+01) | 6,082 / 557,056 (-5.85e-02) | 2.50e-03 | 115 / 118 | 0 / 100 | FAIL | FAIL |
| 5D | `fl_pinn_5d_s2028.pt` | 15,682 / 557,056 (-8.01e-02) | 33,985 / 409,600 (-4.07e+00) | 7,522 / 557,056 (-2.83e-02) | 3.34e-03 | 118 / 118 | 0 / 100 | FAIL | FAIL |

## 3a. IFRS 17 VFA: In-Force Portfolio

## IFRS 17 VFA Valuation Summary

- **Policies:** 1,000 | **Scenarios:** 500 | **RA Method:** `var` (alpha=75.00%, CoC=6.00%)
- **Groups:** 9 profitable, 0 onerous | **Identity Residual:** `0.000e+00` (rel `0.000e+00`)
- **RA basis:** `non_financial_mortality_lapse_ra`. Uses mortality and lapse/withdrawal shocks at the base market state; financial shocks are excluded. Expense risk is not modelled.
- **VFA eligibility:** `not_assessed_illustrative_gmm_bridge` | **CSM amortization:** `per_group`

### Inception Accounting Bridge

| Component | Amount |
| :--- | ---: |
| Premium (Initial Consideration) | 104,090.96 |
| Best Estimate Liability (BEL) | 100,151.05 |
| Risk Adjustment (RA) | 90.69 |
|   - RA (VaR-based) | 90.69 |
|   - RA (CoC-based) | 84.78 |
| Fulfilment Cash Flows (FCF = BEL + RA) | 100,241.74 |
| Contractual Service Margin (CSM) | 3,849.22 |
| Loss Component (Onerous P&L) | 0.00 |
| **Insurance Liability Total (BEL + RA + CSM)** | 104,090.96 |

### Cohort Breakdown (Age x Guaranteed Rate)

| Age Bin | G Bin | Policies | Premium | BEL | RA | CSM | Loss Comp. | Margin % | Onerous |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| [55.0, 62.0) | [0.050, 0.080) | 101 | 10,371.79 | 9,920.42 | 9.29 | 442.08 | 0.00 | 4.26% | No |
| [55.0, 62.0) | [0.080, 0.110) | 117 | 12,113.39 | 11,658.29 | 11.15 | 443.94 | 0.00 | 3.66% | No |
| [55.0, 62.0) | [0.110, 0.150] | 132 | 14,118.85 | 13,560.81 | 12.40 | 545.64 | 0.00 | 3.86% | No |
| [62.0, 69.0) | [0.050, 0.080) | 109 | 11,450.82 | 10,921.38 | 10.21 | 519.23 | 0.00 | 4.53% | No |
| [62.0, 69.0) | [0.080, 0.110) | 100 | 10,791.33 | 10,306.27 | 8.92 | 476.15 | 0.00 | 4.41% | No |
| [62.0, 69.0) | [0.110, 0.150] | 144 | 15,309.93 | 14,879.78 | 14.20 | 415.96 | 0.00 | 2.72% | No |
| [69.0, 76.0] | [0.050, 0.080) | 82 | 8,219.43 | 7,822.87 | 6.49 | 390.08 | 0.00 | 4.75% | No |
| [69.0, 76.0] | [0.080, 0.110) | 96 | 9,704.15 | 9,368.49 | 7.58 | 328.07 | 0.00 | 3.38% | No |
| [69.0, 76.0] | [0.110, 0.150] | 119 | 12,011.26 | 11,712.73 | 10.45 | 288.08 | 0.00 | 2.40% | No |

### CSM Amortization Schedule (Coverage-Unit Release)

| Year | Opening CSM | Accretion | Coverage Units | Release % | CSM Released | Closing CSM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,849.22 | 0.00 | 79,338.51 | 10.44% | 401.73 | 3,447.49 |
| 2 | 3,447.49 | 0.00 | 78,724.24 | 11.57% | 398.70 | 3,048.79 |
| 3 | 3,048.79 | 0.00 | 78,062.09 | 12.97% | 395.44 | 2,653.35 |
| 4 | 2,653.35 | 0.00 | 77,348.95 | 14.77% | 391.92 | 2,261.43 |
| 5 | 2,261.43 | 0.00 | 76,581.60 | 17.16% | 388.13 | 1,873.30 |
| 6 | 1,873.30 | 0.00 | 75,756.77 | 20.50% | 384.06 | 1,489.24 |
| 7 | 1,489.24 | 0.00 | 74,871.14 | 25.50% | 379.69 | 1,109.55 |
| 8 | 1,109.55 | 0.00 | 73,921.34 | 33.80% | 375.00 | 734.56 |
| 9 | 734.56 | 0.00 | 72,904.06 | 50.37% | 369.97 | 364.59 |
| 10 | 364.59 | 0.00 | 71,816.01 | 100.00% | 364.59 | 0.00 |

### CSM Release per Group

| Age | G | Initial CSM | Year 1 | Year 2 | Year 3 | Year 5 | Year 10 | Closing CSM | Reconciliation error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 55-62 | 5%-8% | 442.08 | 45.25 | 45.06 | 44.86 | 44.42 | 42.93 | 0.00 | 2.6e-16 |
| 55-62 | 8%-11% | 443.94 | 45.43 | 45.25 | 45.05 | 44.60 | 43.12 | 0.00 | 1.3e-16 |
| 55-62 | 11%-15% | 545.64 | 55.86 | 55.63 | 55.38 | 54.82 | 52.97 | 0.00 | 0.0e+00 |
| 62-69 | 5%-8% | 519.23 | 54.14 | 53.74 | 53.31 | 52.35 | 49.22 | 0.00 | 0.0e+00 |
| 62-69 | 8%-11% | 476.15 | 49.56 | 49.21 | 48.84 | 47.99 | 45.24 | 0.00 | 1.2e-16 |
| 62-69 | 11%-15% | 415.96 | 43.41 | 43.08 | 42.73 | 41.95 | 39.39 | 0.00 | 0.0e+00 |
| 69-76 | 5%-8% | 390.08 | 41.93 | 41.39 | 40.82 | 39.55 | 35.53 | 0.00 | 0.0e+00 |
| 69-76 | 8%-11% | 328.07 | 35.21 | 34.77 | 34.30 | 33.25 | 29.94 | 0.00 | 1.7e-16 |
| 69-76 | 11%-15% | 288.08 | 30.95 | 30.56 | 30.14 | 29.20 | 26.25 | 0.00 | 0.0e+00 |

### Risk Adjustment Basis

| RA basis | RA | CSM | Loss component | Profitable / onerous groups | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Mortality and lapse shocks | 90.69 | 3,849.22 | 0.00 | 9 / 0 | headline; shock sizes are not calibrated to experience |
| Market shocks (proxy) | 3,860.46 | 401.47 | 322.02 | 5 / 4 | illustrative only, not an IFRS 17 risk adjustment |


## 3b. IFRS 17 VFA: New-Business Cohort

- **Cohort:** new policies with `w0 = a0 = 1`, fees `2.5%` to `3.0%` (the top of the PINO training range), `g` 5% to 10%, surrender penalty 10% to 18%.
- **Front-end load:** `5.0%` of the account value, included in the premium. Acquisition costs are not modelled, so the CSM is before any commission.
- **Fee margin before load and RA:** 3,516.19 on an account value of 100,000.00. The RA is 110.08.
- **Same policies without the load:** CSM 3,406.11, loss component 0.00, 6 profitable and 0 onerous groups.

## IFRS 17 VFA Valuation Summary

- **Policies:** 1,000 | **Scenarios:** 500 | **RA Method:** `var` (alpha=75.00%, CoC=6.00%)
- **Groups:** 6 profitable, 0 onerous | **Identity Residual:** `0.000e+00` (rel `0.000e+00`)
- **RA basis:** `non_financial_mortality_lapse_ra`. Uses mortality and lapse/withdrawal shocks at the base market state; financial shocks are excluded. Expense risk is not modelled.
- **VFA eligibility:** `not_assessed_illustrative_gmm_bridge` | **CSM amortization:** `per_group`

### Inception Accounting Bridge

| Component | Amount |
| :--- | ---: |
| Premium (Initial Consideration) | 105,000.00 |
| Best Estimate Liability (BEL) | 96,483.81 |
| Risk Adjustment (RA) | 110.08 |
|   - RA (VaR-based) | 110.08 |
|   - RA (CoC-based) | 104.36 |
| Fulfilment Cash Flows (FCF = BEL + RA) | 96,593.89 |
| Contractual Service Margin (CSM) | 8,406.11 |
| Loss Component (Onerous P&L) | 0.00 |
| **Insurance Liability Total (BEL + RA + CSM)** | 105,000.00 |

### Cohort Breakdown (Age x Guaranteed Rate)

| Age Bin | G Bin | Policies | Premium | BEL | RA | CSM | Loss Comp. | Margin % | Onerous |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| [55.0, 62.0) | [0.050, 0.080) | 215 | 22,575.00 | 20,647.90 | 22.43 | 1,904.67 | 0.00 | 8.44% | No |
| [55.0, 62.0) | [0.080, 0.110) | 158 | 16,590.00 | 15,358.07 | 17.79 | 1,214.14 | 0.00 | 7.32% | No |
| [62.0, 69.0) | [0.050, 0.080) | 214 | 22,470.00 | 20,595.79 | 22.86 | 1,851.35 | 0.00 | 8.24% | No |
| [62.0, 69.0) | [0.080, 0.110) | 139 | 14,595.00 | 13,511.85 | 16.14 | 1,067.01 | 0.00 | 7.31% | No |
| [69.0, 76.0] | [0.050, 0.080) | 182 | 19,110.00 | 17,442.56 | 19.99 | 1,647.45 | 0.00 | 8.62% | No |
| [69.0, 76.0] | [0.080, 0.110) | 92 | 9,660.00 | 8,927.63 | 10.87 | 721.49 | 0.00 | 7.47% | No |

### CSM Amortization Schedule (Coverage-Unit Release)

| Year | Opening CSM | Accretion | Coverage Units | Release % | CSM Released | Closing CSM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8,406.11 | 0.00 | 99,305.87 | 10.44% | 877.95 | 7,528.17 |
| 2 | 7,528.17 | 0.00 | 98,556.91 | 11.57% | 871.21 | 6,656.95 |
| 3 | 6,656.95 | 0.00 | 97,749.43 | 12.98% | 863.96 | 5,793.00 |
| 4 | 5,793.00 | 0.00 | 96,879.60 | 14.78% | 856.14 | 4,936.86 |
| 5 | 4,936.86 | 0.00 | 95,943.45 | 17.17% | 847.73 | 4,089.13 |
| 6 | 4,089.13 | 0.00 | 94,936.94 | 20.51% | 838.69 | 3,250.44 |
| 7 | 3,250.44 | 0.00 | 93,855.95 | 25.50% | 828.98 | 2,421.46 |
| 8 | 2,421.46 | 0.00 | 92,696.33 | 33.80% | 818.57 | 1,602.90 |
| 9 | 1,602.90 | 0.00 | 91,453.93 | 50.37% | 807.41 | 795.48 |
| 10 | 795.48 | 0.00 | 90,124.68 | 100.00% | 795.48 | 0.00 |

### CSM Release per Group

| Age | G | Initial CSM | Year 1 | Year 2 | Year 3 | Year 5 | Year 10 | Closing CSM | Reconciliation error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 55-62 | 5%-8% | 1,904.67 | 194.95 | 194.16 | 193.30 | 191.36 | 184.93 | 0.00 | 1.2e-16 |
| 55-62 | 8%-11% | 1,214.14 | 124.23 | 123.73 | 123.19 | 121.97 | 117.94 | 0.00 | 1.9e-16 |
| 62-69 | 5%-8% | 1,851.35 | 193.12 | 191.69 | 190.15 | 186.68 | 175.42 | 0.00 | 1.2e-16 |
| 62-69 | 8%-11% | 1,067.01 | 111.18 | 110.38 | 109.51 | 107.57 | 101.25 | 0.00 | 0.0e+00 |
| 69-76 | 5%-8% | 1,647.45 | 176.90 | 174.68 | 172.29 | 166.99 | 150.25 | 0.00 | 1.4e-16 |
| 69-76 | 8%-11% | 721.49 | 77.56 | 76.57 | 75.51 | 73.15 | 65.70 | 0.00 | 0.0e+00 |

### Risk Adjustment Basis

| RA basis | RA | CSM | Loss component | Profitable / onerous groups | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Mortality and lapse shocks | 110.08 | 8,406.11 | 0.00 | 6 / 0 | headline; shock sizes are not calibrated to experience |
| Market shocks (proxy) | 6,961.09 | 1,555.10 | 0.00 | 6 / 0 | illustrative only, not an IFRS 17 risk adjustment |


## 3c. Solvency II: Importance Sampling, One-Year Forward Run and FP32 Parity

All runs use `pino_4d_v4.pt`. Models one GMWB rider portfolio evolved for one year under the risk-neutral pricing dynamics. It is not an undertaking-level Solvency II Article 101 calculation: it has no real-world measure, no own-funds or asset balance sheet, and no other risk modules, expenses, taxes, new business or risk margin.

- **Importance-sampled instantaneous SCR:** 1,000 policies and 32,768 scenarios over 32 scrambled Sobol replicates. 99.5% VaR 24,205.08 (SE 70.62), expected shortfall 28,993.14 (SE 87.61).
- **Equal-budget plain MC, measured:** 99.5% VaR 24,344.93 (SE 364.56). The measured SE reduction is 5.2x for VaR and 5.8x for expected shortfall.
- **One-year forward run:** 1,000 policies x 50,000 scenarios, 99.5% VaR 26,500.84, mean first-year death benefit PV 731.3, surrender fraction 11.53%.
- **FP32 vs float64 inference:** 1,000 policies x 1,000 scenarios, max price difference 2.37e-02 bps, RMSE 2.30e-03 bps, 99.5% VaR difference 2.40e-05%.

## 4. `fltorch` Architecture & Solver Ablation

### fltorch 2D GMWB Ablation (`mode=standard`, `device=cuda`, `dtype=torch.float64`, `total=22.65s`)

- **Best accuracy (median bps)**: `rwf_mlp`
- **Fastest per step (ms/step)**: `lm_exact`

| Run | Arch | Solver | Precond | Geo | NTK | Params | Steps | Time (s) | ms/step | Final Loss | Median (bps) | Mean (bps) | Max (bps) | RMSE (bps) | Inc (bps) | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| rwf_mlp | rwf_mlp | auto | auto | N | N | 2370 | 25 | 1.039 | 41.6 | 2.59e-05 | 9.68 | 15.88 | 186.44 | 25.37 | 9.07 | ok |
| mlp | mlp | auto | auto | N | N | 2273 | 25 | 0.954 | 38.2 | 3.34e-05 | 10.55 | 17.18 | 195.63 | 27.18 | 11.41 | ok |
| lm_exact | mlp | exact | auto | N | N | 521 | 25 | 0.640 | 25.6 | 7.83e-05 | 21.41 | 33.94 | 284.21 | 52.90 | 1.69 | ok |
| lm_auto | modified_mlp | auto | auto | N | N | 2529 | 25 | 1.340 | 53.6 | 1.88e-04 | 33.98 | 53.03 | 370.47 | 77.97 | 29.24 | ok |
| lm_woodbury | modified_mlp | woodbury | auto | N | N | 2529 | 25 | 1.348 | 53.9 | 1.88e-04 | 33.98 | 53.03 | 370.47 | 77.97 | 29.24 | ok |
| modified_mlp | modified_mlp | auto | auto | N | N | 2529 | 25 | 1.326 | 53.1 | 1.88e-04 | 33.98 | 53.03 | 370.47 | 77.97 | 29.24 | ok |
| lm_geodesic | modified_mlp | auto | auto | Y | N | 2529 | 25 | 2.309 | 92.4 | 2.39e-04 | 40.03 | 62.87 | 424.85 | 93.18 | 48.17 | ok |
| lm_cg_nystrom | modified_mlp | cg | nystrom | N | N | 2529 | 25 | 4.519 | 180.7 | 4.11e-04 | 45.08 | 80.67 | 548.92 | 124.79 | 133.56 | ok |
| lm_cg_kfac | modified_mlp | cg | kfac | N | N | 2529 | 25 | 5.920 | 236.8 | 5.10e-04 | 83.94 | 124.94 | 646.26 | 172.65 | 303.95 | ok |
| lm_ntk_balance | modified_mlp | auto | auto | N | Y | 2529 | 25 | 1.478 | 59.1 | 1.53e-03 | 177.09 | 240.12 | 1106.10 | 321.95 | 603.66 | ok |
| fourier_mlp | fourier_mlp | auto | auto | N | N | 3201 | 25 | 0.948 | 37.9 | 1.13e-05 | 977.82 | 2141.19 | 15125.72 | 3344.54 | 138.58 | ok |

## 4b. Convergence Analysis

### Fine-grid 2D FD convergence

| Grid | Inception price | Change (bps) | Observed order | Kink offset (cells) | Seconds |
|:---|---:|---:|---:|---:|---:|
| 41×14×10 | 1.021757064 | n/a | n/a | 0.50 | 0.060 |
| 81×26×20 | 1.021929385 | +1.7232 | n/a | 0.50 | 0.148 |
| 161×51×40 | 1.022123168 | +1.9378 | -0.17 | 0.00 | 0.499 |
| 321×101×80 | 1.022135986 | +0.1282 | 3.92 | 0.00 | 3.025 |
| 641×201×160 | 1.022139349 | +0.0336 | 1.93 | 0.00 | 53.077 |

2nd-order Richardson sensitivity (not a proven error bound): price 1.022140470, assuming p = 2. Observed order of the finest three grids 1.930. The observed orders do not settle near 2, so the grids may still be pre-asymptotic. Payoff and withdrawal kinks limit smoothness. The kink offset is the largest distance from a multiple of the free withdrawal G to the guarantee grid. When it changes between levels, part of the price change is a kink-alignment effect rather than truncation error.

Grid 161×51×40 differs by -0.1730 bps from Richardson and -0.1618 bps from the finest grid. Absolute errors over the 51×31 inception surface against the finest grid have median 0.0074, mean 0.0441 and maximum 0.7797 bps.

#### One-parameter sensitivity around 161×51×40

Each row refines one parameter and holds the others fixed. Values are inception-price differences in bps from the finest level of that row. The action study uses uniform actions plus kinks, without the grid-aligned actions of the standard solver.

| Parameter | Levels | Difference from finest level (bps) |
|:---|:---|:---|
| Wealth grid `n_w` | 81, 161, 321, 641 | -0.6629, -0.1359, -0.0287, +0.0000 |
| Time steps `n_tau` | 10, 20, 40, 80, 160 | -0.4467, -0.1104, -0.0263, -0.0053, +0.0000 |
| Guarantee grid `n_a` | 26, 51, 101, 201 | -1.3612, -0.0011, -0.0009, +0.0000 |
| Withdrawal actions `n_gamma` | 11, 21, 51, 101, 201 | -1.1495, -0.6562, -0.1258, -0.0353, +0.0000 |

### 2D QVI-PINN convergence over 2 periods (full benchmark uses 10 periods)

Fine-grid 2D FD reference 241×76×60. Price errors are absolute in bps on the 51×31 inception grid. RMSEs are the largest held-out values across periods.

| PDE points | Budget (first/warm) | Steps taken | PDE RMSE | Terminal RMSE | Inception | Median | Mean | Max | Train (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 20/12 | 20 | 7.668e-03 | 5.395e-03 | 112.608 | 29.759 | 39.175 | 318.099 | 1.56 |
| 512 | 35/20 | 35 | 5.305e-03 | 2.148e-03 | 65.974 | 15.942 | 23.582 | 133.228 | 2.41 |
| 1024 | 55/30 | 55 | 3.241e-03 | 9.765e-04 | 1.614 | 9.440 | 12.081 | 65.489 | 4.15 |
| 2048 | 80/45 | 80 | 1.757e-03 | 4.949e-04 | 1.957 | 4.533 | 5.451 | 27.778 | 10.09 |

Observed log-log OLS slopes against PDE points are PDE RMSE -0.709, inception -2.289, surface median -0.890, surface maximum -1.158.

Slopes reflect both collocation and step budgets. Fixed network capacity and limited steps can constrain the maximum error near withdrawal kinks.

## 5. No-trade band hedging

Trading costs are 10 bps. The daily FD hedge uses 500 paths and the weekly 4D hedge 400.

| Hedge | Band scale | Mean trading cost (bps) | Net P&L std (bps) |
|---|---:|---:|---:|
| 2D FD delta | 0.0 | 105.19 | 64.22 |
| 2D FD delta | 0.1 | 52.53 | 53.87 |
| 4D PINN delta/vega/rho | 0.0 | 125.81 | 100.08 |
| 4D PINN delta/vega/rho | 0.1 | 111.81 | 100.63 |

## 5b. Second-order hedging with a gamma leg

Weekly rebalancing on 50,000 common paths. `pinn_dvr` hedges delta, vega and rho. `pinn_dvr_gamma` adds a rolling at-the-money straddle sized to gamma. One option cannot also hedge vanna and volga, so their residuals are reported where available. Residuals are mean absolute values. Residual gamma is not zero because the straddle position is capped (`h_max`).

Costs are charged on every leg: equity at the quoted rate, bonds at 0.2x, variance swaps at 0.5x and option premium at 2x of it. These ratios are illustrative, not market data. The straddle is a synthetic instrument without smile or quote risk, so its benefit is an upper-end estimate.

The 5D row evaluates the stochastic-mortality model at its expected hazard and pays deaths at a Gompertz hazard with the same survival to maturity. It leaves out unexpected mortality changes.

| Model | Cost (bps) | Band | Strategy | RMSE (bps) | CVaR 99% (bps) | Equity cost | Bond cost | Var-swap cost | Option cost | Total cost (bps) | Residual gamma | Residual vanna | Residual volga | Ledger error (bps) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4D, mortality off | 0 | 0 | `pinn_dvr` | 85.78 | 260.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 4.1476 | 0.1869 | 0.1790 | 1.5e-10 |
| 4D, mortality off | 0 | 0 | `pinn_dvr_gamma` | 33.11 | 71.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 3.6060 | 0.1769 | 0.4700 | 1.5e-10 |
| 4D, mortality off | 10 | 0.1 | `pinn_dvr` | 104.17 | 355.68 | 35.09 | 6.06 | 15.11 | 0.00 | 56.26 | 4.1476 | 0.1869 | 0.1790 | 1.6e-10 |
| 4D, mortality off | 10 | 0.1 | `pinn_dvr_gamma` | 142.68 | 361.82 | 36.32 | 6.05 | 12.72 | 77.13 | 132.21 | 3.6060 | 0.1769 | 0.4700 | 1.4e-10 |
| 5D, mortality on (expected hazard) | 0 | 0 | `pinn_dvr` | 90.08 | 264.86 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 6.9615 | n/a | n/a | 1.5e-10 |
| 5D, mortality on (expected hazard) | 0 | 0 | `pinn_dvr_gamma` | 38.77 | 81.66 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 6.4781 | n/a | n/a | 1.5e-10 |
| 5D, mortality on (expected hazard) | 10 | 0.1 | `pinn_dvr` | 104.94 | 365.44 | 35.79 | 5.69 | 15.92 | 0.00 | 57.39 | 6.9615 | n/a | n/a | 1.5e-10 |
| 5D, mortality on (expected hazard) | 10 | 0.1 | `pinn_dvr_gamma` | 141.66 | 377.27 | 37.19 | 5.67 | 13.53 | 78.74 | 135.13 | 6.4781 | n/a | n/a | 1.7e-10 |
| 4D, mortality on (Gompertz) | 0 | 0 | `pinn_dvr` | 83.03 | 258.41 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.5002 | n/a | n/a | 1.5e-10 |
| 4D, mortality on (Gompertz) | 0 | 0 | `pinn_dvr_gamma` | 31.74 | 67.70 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0000 | n/a | n/a | 1.7e-10 |
| 4D, mortality on (Gompertz) | 10 | 0.1 | `pinn_dvr` | 97.25 | 342.66 | 34.67 | 5.51 | 9.22 | 0.00 | 49.40 | 0.5002 | n/a | n/a | 1.6e-10 |
| 4D, mortality on (Gompertz) | 10 | 0.1 | `pinn_dvr_gamma` | 132.39 | 342.53 | 35.95 | 5.49 | 6.62 | 74.56 | 122.62 | 0.0000 | n/a | n/a | 1.8e-10 |

## 6a. PINO inverse pricing: fair-fee frontier

Checkpoint `pino_4d_v4.pt`: 12 of 12 roots converged. Fees outside the trained range are not extrapolated. Such rows show the closer range endpoint and `no`.

Penalty 10.00%, correlation -0.7

| Guarantee | Age | Fee (bp) | Value | Iterations | Converged | dα/dg | dα/dκ | dα/dx₀ | dα/dρ |
|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| 6.00% | 60 | 193.7249 | 1.000000000 | 4 | yes | 0.03964 | -0.0785795 | 2.45058e-05 | -0.0010477 |
| 6.00% | 65 | 193.8132 | 1.000000000 | 4 | yes | 0.0393761 | -0.0772322 | -2.0789e-05 | -0.00103111 |
| 6.00% | 70 | 191.6604 | 1.000000000 | 4 | yes | 0.0387431 | -0.0801561 | -6.57652e-05 | -0.00107482 |
| 8.00% | 60 | 202.9629 | 1.000000000 | 5 | yes | 0.0552837 | -0.100316 | 2.65312e-05 | -0.000763703 |
| 8.00% | 65 | 202.8753 | 1.000000000 | 5 | yes | 0.053701 | -0.0947187 | -2.92583e-05 | -0.000745386 |
| 8.00% | 70 | 200.2136 | 1.000000000 | 5 | yes | 0.0486452 | -0.0768956 | -7.5143e-05 | -0.000752643 |
| 10.00% | 60 | 217.2245 | 1.000000000 | 5 | yes | 0.0902868 | -0.156712 | 3.15943e-05 | -0.000191975 |
| 10.00% | 65 | 216.7561 | 1.000000000 | 5 | yes | 0.0887995 | -0.157941 | -5.01845e-05 | -0.00019965 |
| 10.00% | 70 | 212.4389 | 1.000000000 | 4 | yes | 0.07861 | -0.133751 | -0.000117373 | -0.000295256 |
| 12.00% | 60 | 239.2054 | 1.000000000 | 5 | yes | 0.1296 | -0.165372 | 3.74701e-05 | 0.000825896 |
| 12.00% | 65 | 238.5709 | 1.000000000 | 5 | yes | 0.128361 | -0.173066 | -6.35724e-05 | 0.000833349 |
| 12.00% | 70 | 232.8435 | 1.000000000 | 5 | yes | 0.123323 | -0.179023 | -0.000164924 | 0.000727021 |

### Independent check of the roots

Each root is repriced with 50,000 Monte Carlo paths under the PINO's own policy. `eps` is that value minus the PINO value at the root, and `Delta_alpha = -eps / V_alpha` the first-order fee error it implies, with one standard error. The simulated value is a lower bound, so the corrected fee tends to be low. IFT sensitivities are compared with central differences of re-solved roots.

| Guarantee | Age | Fee (bp) | MC value ± SE | eps (bps) | Delta_alpha (bp) | Largest IFT vs FD difference |
|---:|---:|---:|---:|---:|---:|---:|
| 6.00% | 60 | 193.72 | 0.99827 ± 0.00032 | -17.3 | -3.84 ± 0.71 | 9.9e-05 |
| 6.00% | 65 | 193.81 | 0.99868 ± 0.00031 | -13.2 | -2.90 ± 0.69 | 1.0e-04 |
| 6.00% | 70 | 191.66 | 0.99880 ± 0.00031 | -12.0 | -2.67 ± 0.69 | 9.1e-05 |
| 8.00% | 60 | 202.96 | 0.99929 ± 0.00030 | -7.1 | -1.96 ± 0.84 | 4.8e-05 |
| 8.00% | 65 | 202.88 | 0.99910 ± 0.00030 | -9.0 | -2.42 ± 0.81 | 6.6e-05 |
| 8.00% | 70 | 200.21 | 0.99984 ± 0.00030 | -1.6 | -0.40 ± 0.74 | 1.0e-04 |
| 10.00% | 60 | 217.22 | 0.99923 ± 0.00029 | -7.7 | -3.07 ± 1.15 | 3.8e-05 |
| 10.00% | 65 | 216.76 | 0.99932 ± 0.00029 | -6.8 | -2.73 ± 1.14 | 4.1e-05 |
| 10.00% | 70 | 212.44 | 1.00006 ± 0.00028 | +0.6 | +0.23 ± 1.01 | 1.1e-05 |
| 12.00% | 60 | 239.21 | 0.99904 ± 0.00028 | -9.6 | -4.78 ± 1.39 | 8.7e-06 |
| 12.00% | 65 | 238.57 | 0.99884 ± 0.00027 | -11.6 | -5.87 ± 1.39 | 7.7e-06 |
| 12.00% | 70 | 232.84 | 1.00007 ± 0.00027 | +0.7 | +0.36 ± 1.38 | 2.2e-06 |

## 6b. QVI free boundary: surrender

`w*` is the wealth at which surrender first beats the best withdrawal, scanned over `w` in [0.05, 4]. A dash means that no boundary was found. Derivatives are finite differences on this grid.

| k | a | v | r | w* | dw*/dv | dw*/dr |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | all | all | — | — | — |
| 1 | 1 | 0.02 | 0.01 | 2.1352 | 1.377 | -3.116 |
| 1 | 1 | 0.02 | 0.03 | 2.0725 | 1.327 | -3.154 |
| 1 | 1 | 0.02 | 0.05 | 2.0091 | 1.309 | -3.192 |
| 1 | 1 | 0.04 | 0.01 | 2.1629 | 1.387 | -3.183 |
| 1 | 1 | 0.04 | 0.03 | 2.0992 | 1.334 | -3.190 |
| 1 | 1 | 0.04 | 0.05 | 2.0353 | 1.311 | -3.197 |
| 1 | 1 | 0.08 | 0.01 | 2.2188 | 1.406 | -3.320 |
| 1 | 1 | 0.08 | 0.03 | 2.1528 | 1.349 | -3.274 |
| 1 | 1 | 0.08 | 0.05 | 2.0878 | 1.315 | -3.228 |

- At `k = 5`, remaining fees cost about 7.2% of wealth, below the 10.0% surrender penalty. For large wealth, surrender pays only when remaining fees exceed the penalty.
- At `k = 1`, remaining fees cost about 12.6% of wealth, above the 10.0% surrender penalty. For large wealth, surrender pays only when remaining fees exceed the penalty.

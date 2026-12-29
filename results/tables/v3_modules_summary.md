# PinnSurance v3 Extended Modules Summary

- **Device:** `cuda` | **Seed:** `2026` | **Total Elapsed:** `55.48s`

## 1. Heston + Hull-White 1F Synthetic Market Calibration

- **Quotes:** 5 x 7 synthetic implied vols with `2 bps` Gaussian noise | **Equity model:** hybrid H1-HW
- **Fit to noisy quotes:** IV RMSE `1.653 bps` (max `3.629 bps`)
- **Feller Ratio:** `1.7925` | **Min Corr Eig:** `0.27010` | **Runtime:** `2.01s`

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

Full Heston + HW1F simulation at the true parameters: 60,000 antithetic paths, 24 substeps per year. Uplift is the implied-vol increase caused by stochastic rates; the MC uplift uses a `sigma_r = 0` twin run on the same random numbers. All values except `T` and `K` are in bps, with one standard error after `±`.

| T | K | Pure Heston IV | Hybrid IV | MC IV | Hybrid − MC | Formula uplift | MC uplift |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1955.8 | 1968.9 | 1978.1 ± 7.6 | -9.2 | 13.1 | 12.6 ± 0.4 |
| 3 | 1 | 1976.3 | 2007.9 | 2000.0 ± 7.5 | 7.9 | 31.7 | 30.4 ± 1.0 |
| 5 | 1 | 1990.5 | 2033.3 | 2027.8 ± 7.1 | 5.5 | 42.9 | 42.2 ± 1.2 |

### Model Limitations

- The rate curve is Vasicek (constant theta_r), so it cannot fit an arbitrary initial yield curve.
- The calibration errors are a round trip: the same formula generates and fits the quotes. They measure noise and identifiability, not the error of the formula against the simulated SDE.
- The equity fit uses the H1-HW hybrid approximation, which replaces sqrt(v_t) by its expectation in the equity-rate covariance.
- The Monte Carlo parity check is the evidence on SDE error. It covers one parameter set and one strike, and includes time-discretization error from the Euler variance scheme.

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
| RMS Residual | `4.336e-04` |
| Relative RMS Residual | `2.380e-04` |
| Max Abs Residual | `2.212e-03` |
| P95 Abs Residual | `8.239e-04` |
| Median Abs Residual | `3.036e-04` |

## No-Arbitrage & Monotonicity Checks

| Check / Quantile | Value |
| --- | ---: |
| Fraction V >= 0 | `1.0000` |
| Fraction delta >= -1e-3 | `0.9883` |
| Fraction gamma >= -1e-3 | `0.8945` |
| Fraction V_a >= -1e-3 | `0.7910` |
| V min | `1.9997e-01` |
| V max | `3.3991e+00` |
| delta min | `-1.5535e-03` |
| delta max | `8.9541e-01` |
| gamma min | `-5.9430e-02` |
| gamma p05 | `-3.4371e-03` |
| gamma p95 | `1.4363e+00` |

## Worst No-Arbitrage Violations by Check

A violation is a value below `-1e-3`. Coordinates locate the minimum of each check, whether or not it is a violation.

| Check | Violations | Min Value | Coordinates |
| --- | ---: | ---: | --- |
| delta | 6 | `-1.5535e-03` | `w=0.2639, a=0.8000` |
| gamma | 54 | `-5.9430e-02` | `w=0.2285, a=0.5507` |
| V_a | 107 | `-9.6916e-03` | `w=2.6086, a=0.2667` |

## Greeks Summary

| Greek | Mean | Std | P05 | P95 |
| --- | ---: | ---: | ---: | ---: |
| `value` | `1.8223e+00` | `8.9380e-01` | `5.0876e-01` | `3.2417e+00` |
| `delta` | `8.1405e-01` | `2.1176e-01` | `1.4523e-01` | `8.9409e-01` |
| `gamma` | `1.8975e-01` | `5.4855e-01` | `-3.4371e-03` | `1.4363e+00` |
| `sens_a` | `9.9140e-02` | `2.2111e-01` | `-6.0101e-03` | `7.9054e-01` |
| `convex_a` | `1.3664e-01` | `6.0123e-01` | `-7.0336e-01` | `1.2772e+00` |
| `cross_wa` | `-2.0061e-01` | `5.0649e-01` | `-1.4034e+00` | `1.2314e-02` |
| `theta` | `2.6728e-02` | `1.4288e-02` | `2.9614e-03` | `4.8446e-02` |

## Top Worst-Residual Points

| # | w | a | V | Residual |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `0.6387` | `0.9292` | `8.5214e-01` | `-2.212e-03` |
| 2 | `0.2620` | `0.2240` | `2.6267e-01` | `-1.596e-03` |
| 3 | `1.0105` | `0.5886` | `9.3038e-01` | `-1.241e-03` |
| 4 | `0.9574` | `0.5154` | `8.7897e-01` | `-1.159e-03` |
| 5 | `0.8870` | `0.0948` | `8.0075e-01` | `1.100e-03` |

### SR 11-7 Validation — 4D (`t=0.5`)

# SR 11-7 PDE Validation Report (4D, t=0.5000)

- **Points evaluated**: 512
- **Basic bounds check**: **FAIL**

## PDE Residual Summary

| Metric | Value |
| --- | ---: |
| RMS Residual | `7.754e-04` |
| Relative RMS Residual | `4.252e-04` |
| Max Abs Residual | `3.812e-03` |
| P95 Abs Residual | `1.564e-03` |
| Median Abs Residual | `4.351e-04` |

## No-Arbitrage & Monotonicity Checks

| Check / Quantile | Value |
| --- | ---: |
| Fraction V >= 0 | `1.0000` |
| Fraction delta >= -1e-3 | `0.9844` |
| Fraction gamma >= -1e-3 | `0.9668` |
| Fraction V_a >= -1e-3 | `0.8574` |
| V min | `1.9280e-01` |
| V max | `3.4014e+00` |
| delta min | `-7.1763e-03` |
| delta max | `8.9514e-01` |
| gamma min | `-9.5963e-02` |
| gamma p05 | `-5.4531e-04` |
| gamma p95 | `1.3309e+00` |

## Worst No-Arbitrage Violations by Check

A violation is a value below `-1e-3`. Coordinates locate the minimum of each check, whether or not it is a violation.

| Check | Violations | Min Value | Coordinates |
| --- | ---: | ---: | --- |
| delta | 8 | `-7.1763e-03` | `w=0.3979, a=0.7300, v=0.0471, r=-0.0050` |
| gamma | 17 | `-9.5963e-02` | `w=0.3624, a=0.8151, v=0.0777, r=0.0875` |
| V_a | 73 | `-1.2758e-02` | `w=1.4478, a=0.2606, v=0.0433, r=0.1015` |

## Greeks Summary

| Greek | Mean | Std | P05 | P95 |
| --- | ---: | ---: | ---: | ---: |
| `value` | `1.8237e+00` | `8.9306e-01` | `5.1524e-01` | `3.2434e+00` |
| `delta` | `8.1477e-01` | `2.0512e-01` | `1.8575e-01` | `8.9423e-01` |
| `gamma` | `1.9181e-01` | `5.4266e-01` | `-5.4531e-04` | `1.3309e+00` |
| `sens_a` | `1.0418e-01` | `2.1591e-01` | `-6.2140e-03` | `7.6001e-01` |
| `convex_a` | `1.3980e-01` | `5.6218e-01` | `-7.4748e-01` | `1.1551e+00` |
| `cross_wa` | `-2.0107e-01` | `4.7586e-01` | `-1.2169e+00` | `4.3388e-03` |
| `theta` | `2.6406e-02` | `1.4700e-02` | `3.1334e-03` | `4.8550e-02` |
| `vega_v` | `2.1668e-02` | `3.7869e-02` | `-1.1775e-03` | `1.1246e-01` |
| `volga` | `5.4421e-03` | `8.6023e-02` | `-7.9673e-02` | `1.1635e-01` |
| `vanna` | `-3.0841e-03` | `1.4448e-01` | `-1.4281e-01` | `1.1594e-01` |
| `rho` | `-8.5293e-02` | `1.6512e-01` | `-4.5927e-01` | `3.1931e-03` |
| `rate_convexity` | `5.3655e-01` | `1.2352e+00` | `-3.3300e-01` | `2.9331e+00` |
| `cross_wr` | `1.0184e-01` | `2.3251e-01` | `-1.8949e-02` | `6.6095e-01` |
| `cross_vr` | `-5.4611e-02` | `1.2987e-01` | `-3.1744e-01` | `6.0562e-02` |

## Top Worst-Residual Points

| # | w | a | v | r | V | Residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.7521` | `0.9274` | `0.0223` | `0.0037` | `1.5925e+00` | `-3.812e-03` |
| 2 | `1.6431` | `0.8700` | `0.1620` | `0.0960` | `1.4911e+00` | `3.544e-03` |
| 3 | `1.7156` | `0.8424` | `0.1011` | `0.1120` | `1.5487e+00` | `2.858e-03` |
| 4 | `0.8939` | `0.9484` | `0.0389` | `0.1057` | `9.0165e-01` | `2.670e-03` |
| 5 | `3.2286` | `0.8889` | `0.2352` | `0.0826` | `2.8949e+00` | `2.517e-03` |

### SR 11-7 Validation — 5D (`t=0.5`)

# SR 11-7 PDE Validation Report (5D, t=0.5000)

- **Points evaluated**: 512
- **Basic bounds check**: **FAIL**

## PDE Residual Summary

| Metric | Value |
| --- | ---: |
| RMS Residual | `1.265e-03` |
| Relative RMS Residual | `6.928e-04` |
| Max Abs Residual | `8.861e-03` |
| P95 Abs Residual | `2.686e-03` |
| Median Abs Residual | `5.900e-04` |

## No-Arbitrage & Monotonicity Checks

| Check / Quantile | Value |
| --- | ---: |
| Fraction V >= 0 | `1.0000` |
| Fraction delta >= -1e-3 | `1.0000` |
| Fraction gamma >= -1e-3 | `0.9668` |
| Fraction V_a >= -1e-3 | `0.8906` |
| V min | `2.0140e-01` |
| V max | `3.4040e+00` |
| delta min | `1.5874e-03` |
| delta max | `8.9671e-01` |
| gamma min | `-9.4065e-02` |
| gamma p05 | `-2.6252e-04` |
| gamma p95 | `1.3579e+00` |

## Worst No-Arbitrage Violations by Check

A violation is a value below `-1e-3`. Coordinates locate the minimum of each check, whether or not it is a violation.

| Check | Violations | Min Value | Coordinates |
| --- | ---: | ---: | --- |
| delta | 0 | `1.5874e-03` | `w=0.2229, a=0.6723, v=0.2086, r=0.0252, mu=0.0142` |
| gamma | 17 | `-9.4065e-02` | `w=0.3417, a=0.7139, v=0.0935, r=0.0432, mu=0.0353` |
| V_a | 56 | `-6.8822e-03` | `w=3.7952, a=0.3087, v=0.1179, r=-0.0012, mu=0.0231` |

## Greeks Summary

| Greek | Mean | Std | P05 | P95 |
| --- | ---: | ---: | ---: | ---: |
| `value` | `1.8263e+00` | `8.9560e-01` | `4.9681e-01` | `3.2450e+00` |
| `delta` | `8.1893e-01` | `1.9875e-01` | `3.2745e-01` | `8.9569e-01` |
| `gamma` | `1.9129e-01` | `5.9251e-01` | `-2.6252e-04` | `1.3579e+00` |
| `sens_a` | `1.0329e-01` | `2.0739e-01` | `-3.0943e-03` | `6.6912e-01` |
| `convex_a` | `1.5227e-01` | `5.6779e-01` | `-6.5731e-01` | `1.2650e+00` |
| `cross_wa` | `-2.0190e-01` | `5.1518e-01` | `-1.2950e+00` | `2.3186e-03` |
| `theta` | `2.2506e-02` | `1.2341e-02` | `2.7043e-03` | `4.2320e-02` |
| `vega_v` | `2.0673e-02` | `3.6088e-02` | `-2.4850e-03` | `1.0719e-01` |
| `volga` | `1.2289e-02` | `7.5766e-02` | `-1.3932e-01` | `7.5637e-02` |
| `vanna` | `-5.0922e-03` | `1.2969e-01` | `-1.5703e-01` | `9.6199e-02` |
| `rho` | `-7.8893e-02` | `1.3228e-01` | `-3.8073e-01` | `3.0361e-03` |
| `rate_convexity` | `5.0454e-01` | `1.2290e+00` | `-2.4356e-01` | `2.2716e+00` |
| `cross_wr` | `7.8082e-02` | `2.1151e-01` | `-6.7009e-03` | `5.2963e-01` |
| `cross_vr` | `-6.7863e-02` | `1.1649e-01` | `-3.0253e-01` | `3.8502e-02` |
| `mort_sens` | `9.8509e-02` | `1.0685e-01` | `-1.2473e-01` | `2.3272e-01` |
| `mort_convexity` | `1.0633e+00` | `1.5825e+00` | `-9.7208e-01` | `4.1881e+00` |
| `cross_wmu` | `9.7529e-02` | `1.7865e-01` | `-8.8440e-02` | `4.7231e-01` |
| `cross_vmu` | `-1.8447e-04` | `9.4510e-02` | `-1.8378e-01` | `1.4268e-01` |
| `cross_rmu` | `6.2589e-02` | `7.6505e-01` | `-6.6919e-01` | `1.0316e+00` |

## Top Worst-Residual Points

| # | w | a | v | r | mu | V | Residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.5938` | `0.7648` | `0.1557` | `-0.0072` | `0.0052` | `1.4592e+00` | `-8.861e-03` |
| 2 | `2.2091` | `0.9210` | `0.1584` | `0.1082` | `0.0215` | `1.9898e+00` | `6.521e-03` |
| 3 | `0.6410` | `0.9426` | `0.0772` | `0.0970` | `0.0235` | `8.2341e-01` | `6.433e-03` |
| 4 | `3.4634` | `0.7827` | `0.2131` | `0.0448` | `0.0517` | `3.1135e+00` | `-4.597e-03` |
| 5 | `1.5516` | `0.5116` | `0.2034` | `0.0090` | `0.0505` | `1.4115e+00` | `-4.390e-03` |


## 3a. IFRS 17 VFA: In-Force Portfolio

## IFRS 17 VFA Valuation Summary

- **Policies:** 1,000 | **Scenarios:** 500 | **RA Method:** `var` (alpha=75.00%, CoC=6.00%)
- **Groups:** 5 profitable, 4 onerous | **Identity Residual:** `0.000e+00` (rel `0.000e+00`)

### Inception Accounting Bridge

| Component | Amount |
| :--- | ---: |
| Premium (Initial Consideration) | 104,090.96 |
| Best Estimate Liability (BEL) | 100,151.05 |
| Risk Adjustment (RA) | 3,860.46 |
|   - RA (VaR-based) | 3,860.46 |
|   - RA (CoC-based) | 11,779.34 |
| Fulfilment Cash Flows (FCF = BEL + RA) | 104,011.51 |
| Contractual Service Margin (CSM) | 401.47 |
| Loss Component (Onerous P&L) | 322.02 |
| **Insurance Liability Total (BEL + RA + CSM)** | 104,412.99 |

### Cohort Breakdown (Age x Guaranteed Rate)

| Age Bin | G Bin | Policies | Premium | BEL | RA | CSM | Loss Comp. | Margin % | Onerous |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| [55.0, 62.0) | [0.050, 0.080) | 101 | 10,371.79 | 9,920.42 | 374.21 | 77.16 | 0.00 | 0.74% | No |
| [55.0, 62.0) | [0.080, 0.110) | 117 | 12,113.39 | 11,658.29 | 462.05 | 0.00 | 6.96 | -0.06% | YES |
| [55.0, 62.0) | [0.110, 0.150] | 132 | 14,118.85 | 13,560.81 | 517.26 | 40.78 | 0.00 | 0.29% | No |
| [62.0, 69.0) | [0.050, 0.080) | 109 | 11,450.82 | 10,921.38 | 425.07 | 104.37 | 0.00 | 0.91% | No |
| [62.0, 69.0) | [0.080, 0.110) | 100 | 10,791.33 | 10,306.27 | 377.22 | 107.85 | 0.00 | 1.00% | No |
| [62.0, 69.0) | [0.110, 0.150] | 144 | 15,309.93 | 14,879.78 | 554.25 | 0.00 | 124.10 | -0.81% | YES |
| [69.0, 76.0] | [0.050, 0.080) | 82 | 8,219.43 | 7,822.87 | 325.24 | 71.32 | 0.00 | 0.87% | No |
| [69.0, 76.0] | [0.080, 0.110) | 96 | 9,704.15 | 9,368.49 | 374.33 | 0.00 | 38.67 | -0.40% | YES |
| [69.0, 76.0] | [0.110, 0.150] | 119 | 12,011.26 | 11,712.73 | 450.83 | 0.00 | 152.30 | -1.27% | YES |

### CSM Amortization Schedule (Coverage-Unit Release)

| Year | Opening CSM | Accretion | Coverage Units | Release % | CSM Released | Closing CSM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 401.47 | 0.00 | 41,615.73 | 10.39% | 41.70 | 359.77 |
| 2 | 359.77 | 0.00 | 41,337.66 | 11.51% | 41.42 | 318.35 |
| 3 | 318.35 | 0.00 | 41,037.51 | 12.92% | 41.12 | 277.23 |
| 4 | 277.23 | 0.00 | 40,713.78 | 14.72% | 40.80 | 236.44 |
| 5 | 236.44 | 0.00 | 40,364.88 | 17.11% | 40.45 | 195.99 |
| 6 | 195.99 | 0.00 | 39,989.20 | 20.44% | 40.07 | 155.92 |
| 7 | 155.92 | 0.00 | 39,585.06 | 25.44% | 39.67 | 116.25 |
| 8 | 116.25 | 0.00 | 39,150.76 | 33.74% | 39.23 | 77.02 |
| 9 | 77.02 | 0.00 | 38,684.56 | 50.33% | 38.76 | 38.26 |
| 10 | 38.26 | 0.00 | 38,184.72 | 100.00% | 38.26 | 0.00 |


## 3b. IFRS 17 VFA: New-Business Cohort

- **Cohort:** new policies with `w0 = a0 = 1`, fees `2.5%` to `3.0%` (the top of the PINO training range), `g` 5% to 10%, surrender penalty 10% to 18%.
- **Front-end load:** `5.0%` of the account value, included in the premium. Acquisition costs are not modelled, so the CSM is before any commission.
- **Fee margin before load and RA:** 3,516.19 on an account value of 100,000.00. The RA is 6,961.09.
- **Same policies without the load:** CSM 0.00, loss component 3,444.90, 0 profitable and 6 onerous groups.

## IFRS 17 VFA Valuation Summary

- **Policies:** 1,000 | **Scenarios:** 500 | **RA Method:** `var` (alpha=75.00%, CoC=6.00%)
- **Groups:** 6 profitable, 0 onerous | **Identity Residual:** `0.000e+00` (rel `0.000e+00`)

### Inception Accounting Bridge

| Component | Amount |
| :--- | ---: |
| Premium (Initial Consideration) | 105,000.00 |
| Best Estimate Liability (BEL) | 96,483.81 |
| Risk Adjustment (RA) | 6,961.09 |
|   - RA (VaR-based) | 6,961.09 |
|   - RA (CoC-based) | 18,293.28 |
| Fulfilment Cash Flows (FCF = BEL + RA) | 103,444.90 |
| Contractual Service Margin (CSM) | 1,555.10 |
| Loss Component (Onerous P&L) | 0.00 |
| **Insurance Liability Total (BEL + RA + CSM)** | 105,000.00 |

### Cohort Breakdown (Age x Guaranteed Rate)

| Age Bin | G Bin | Policies | Premium | BEL | RA | CSM | Loss Comp. | Margin % | Onerous |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| [55.0, 62.0) | [0.050, 0.080) | 215 | 22,575.00 | 20,647.90 | 1,513.38 | 413.71 | 0.00 | 1.83% | No |
| [55.0, 62.0) | [0.080, 0.110) | 158 | 16,590.00 | 15,358.07 | 1,111.46 | 120.46 | 0.00 | 0.73% | No |
| [62.0, 69.0) | [0.050, 0.080) | 214 | 22,470.00 | 20,595.79 | 1,489.86 | 384.35 | 0.00 | 1.71% | No |
| [62.0, 69.0) | [0.080, 0.110) | 139 | 14,595.00 | 13,511.85 | 965.43 | 117.72 | 0.00 | 0.81% | No |
| [69.0, 76.0] | [0.050, 0.080) | 182 | 19,110.00 | 17,442.56 | 1,252.23 | 415.21 | 0.00 | 2.17% | No |
| [69.0, 76.0] | [0.080, 0.110) | 92 | 9,660.00 | 8,927.63 | 628.72 | 103.64 | 0.00 | 1.07% | No |

### CSM Amortization Schedule (Coverage-Unit Release)

| Year | Opening CSM | Accretion | Coverage Units | Release % | CSM Released | Closing CSM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,555.10 | 0.00 | 99,305.87 | 10.44% | 162.30 | 1,392.80 |
| 2 | 1,392.80 | 0.00 | 98,556.91 | 11.57% | 161.08 | 1,231.72 |
| 3 | 1,231.72 | 0.00 | 97,749.43 | 12.97% | 159.76 | 1,071.96 |
| 4 | 1,071.96 | 0.00 | 96,879.60 | 14.77% | 158.34 | 913.63 |
| 5 | 913.63 | 0.00 | 95,943.45 | 17.16% | 156.81 | 756.82 |
| 6 | 756.82 | 0.00 | 94,936.94 | 20.50% | 155.16 | 601.66 |
| 7 | 601.66 | 0.00 | 93,855.95 | 25.50% | 153.39 | 448.27 |
| 8 | 448.27 | 0.00 | 92,696.33 | 33.80% | 151.50 | 296.77 |
| 9 | 296.77 | 0.00 | 91,453.93 | 50.37% | 149.47 | 147.30 |
| 10 | 147.30 | 0.00 | 90,124.68 | 100.00% | 147.30 | 0.00 |


## 3c. Solvency II importance sampling

Using `pino_4d_v4.pt` for 1,000 policies and 4,000 scenarios across 8 replicates, 99.5% VaR was 24,013.04 and expected shortfall was 28,752.68.

## 4. `fltorch` Architecture & Solver Ablation

### fltorch 2D GMWB Ablation (`mode=standard`, `device=cuda`, `dtype=torch.float64`, `total=23.26s`)

- **Best accuracy (median bps)**: `rwf_mlp`
- **Fastest per step (ms/step)**: `lm_exact`

| Run | Arch | Solver | Precond | Geo | NTK | Params | Steps | Time (s) | ms/step | Final Loss | Median (bps) | Mean (bps) | Max (bps) | RMSE (bps) | Inc (bps) | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| rwf_mlp | rwf_mlp | auto | auto | N | N | 2370 | 25 | 1.054 | 42.2 | 2.59e-05 | 9.68 | 15.88 | 186.44 | 25.37 | 9.07 | ok |
| mlp | mlp | auto | auto | N | N | 2273 | 25 | 1.357 | 54.3 | 3.34e-05 | 10.55 | 17.18 | 195.63 | 27.18 | 11.41 | ok |
| lm_exact | mlp | exact | auto | N | N | 521 | 25 | 0.658 | 26.3 | 7.83e-05 | 21.41 | 33.94 | 284.21 | 52.90 | 1.69 | ok |
| lm_auto | modified_mlp | auto | auto | N | N | 2529 | 25 | 1.348 | 53.9 | 1.88e-04 | 33.98 | 53.03 | 370.47 | 77.97 | 29.24 | ok |
| lm_woodbury | modified_mlp | woodbury | auto | N | N | 2529 | 25 | 1.347 | 53.9 | 1.88e-04 | 33.98 | 53.03 | 370.47 | 77.97 | 29.24 | ok |
| modified_mlp | modified_mlp | auto | auto | N | N | 2529 | 25 | 1.344 | 53.8 | 1.88e-04 | 33.98 | 53.03 | 370.47 | 77.97 | 29.24 | ok |
| lm_geodesic | modified_mlp | auto | auto | Y | N | 2529 | 25 | 2.328 | 93.1 | 2.39e-04 | 40.03 | 62.87 | 424.85 | 93.18 | 48.17 | ok |
| lm_cg_nystrom | modified_mlp | cg | nystrom | N | N | 2529 | 25 | 4.608 | 184.3 | 4.11e-04 | 45.08 | 80.67 | 548.92 | 124.79 | 133.56 | ok |
| lm_cg_kfac | modified_mlp | cg | kfac | N | N | 2529 | 25 | 5.996 | 239.8 | 5.10e-04 | 83.94 | 124.94 | 646.26 | 172.65 | 303.95 | ok |
| lm_ntk_balance | modified_mlp | auto | auto | N | Y | 2529 | 25 | 1.497 | 59.9 | 1.53e-03 | 177.09 | 240.12 | 1106.10 | 321.95 | 603.66 | ok |
| fourier_mlp | fourier_mlp | auto | auto | N | N | 3201 | 25 | 0.945 | 37.8 | 1.13e-05 | 977.82 | 2141.19 | 15125.72 | 3344.54 | 138.58 | ok |

## 5. No-trade band hedging

Trading costs are 10 bps. The daily FD hedge uses 500 paths and the weekly 4D hedge uses 400.

| Hedge | Band scale | Mean trading cost (bps) | Net P&L std (bps) |
|---|---:|---:|---:|
| 2D FD delta | 0.0 | 105.19 | 64.22 |
| 2D FD delta | 0.1 | 52.53 | 53.87 |
| 4D PINN delta/vega/rho | 0.0 | 100.29 | 97.59 |
| 4D PINN delta/vega/rho | 0.1 | 86.39 | 97.91 |

## 5b. Second-order hedging with a gamma leg

Weekly rebalancing on 400 common paths. `pinn_dvr` hedges delta, vega and rho. `pinn_dvr_gamma` adds a rolling at-the-money straddle sized to gamma. One option cannot also hedge vanna and volga, so their residuals are reported. Residuals are mean absolute values. Residual gamma is not zero because the straddle position is capped (`h_max`).

| Cost (bps) | Band scale | Strategy | RMSE (bps) | CVaR 99% (bps) | Mean cost (bps) | Residual gamma | Residual vanna | Residual volga | Ledger error (bps) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | `pinn_dvr` | 88.82 | 296.96 | 0.00 | 6.1917 | 0.1758 | 0.1628 | 8.9e-11 |
| 0 | 0 | `pinn_dvr_gamma` | 28.17 | 76.86 | 0.00 | 5.6565 | 0.1659 | 0.4640 | 9.4e-11 |
| 10 | 0.1 | `pinn_dvr` | 100.12 | 372.76 | 35.20 | 6.1917 | 0.1758 | 0.1628 | 8.3e-11 |
| 10 | 0.1 | `pinn_dvr_gamma` | 58.55 | 162.87 | 36.47 | 5.6565 | 0.1659 | 0.4640 | 1.0e-10 |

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

## 6b. QVI free boundary: surrender

`w*` is the wealth at which surrender first beats the best withdrawal, scanned over `w` in [0.05, 4]. A dash means that no boundary was found. Derivatives are finite differences on this grid.

| k | a | v | r | w* | dw*/dv | dw*/dr |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | all | all | — | — | — |
| 1 | 1 | 0.02 | 0.01 | 2.1673 | 1.405 | -3.036 |
| 1 | 1 | 0.02 | 0.03 | 2.1081 | 1.339 | -2.886 |
| 1 | 1 | 0.02 | 0.05 | 2.0518 | 1.287 | -2.737 |
| 1 | 1 | 0.04 | 0.01 | 2.1952 | 1.388 | -3.110 |
| 1 | 1 | 0.04 | 0.03 | 2.1347 | 1.321 | -2.944 |
| 1 | 1 | 0.04 | 0.05 | 2.0774 | 1.273 | -2.779 |
| 1 | 1 | 0.08 | 0.01 | 2.2500 | 1.354 | -3.268 |
| 1 | 1 | 0.08 | 0.03 | 2.1868 | 1.285 | -3.057 |
| 1 | 1 | 0.08 | 0.05 | 2.1278 | 1.244 | -2.845 |

- At `k = 5`, remaining fees cost about 7.2% of wealth, below the 10.0% surrender penalty. For large wealth, surrender pays only when remaining fees exceed the penalty.
- At `k = 1`, remaining fees cost about 12.6% of wealth, above the 10.0% surrender penalty. For large wealth, surrender pays only when remaining fees exceed the penalty.

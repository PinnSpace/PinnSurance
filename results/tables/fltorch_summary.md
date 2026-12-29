# PinnSurance `fltorch` Second-Order LM Benchmarks Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

## 1. Adam QVI-PINN vs `fltorch` FP64 LM QVI-PINN

| Dimension | Solver | Inception Price | OOS LB +/- SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| 2D BS | Adam QVI-PINN | 1.02115 | 1.02315 +/- 0.00146 | 9.71e-04 | 1.47e-03 | 51.2 |
| 2D BS | fltorch FP64 LM | 1.02205 | 1.02216 +/- 0.00025 | 7.46e-04 | 1.22e-03 | 84.1 |
| 4D Heston+HW | Adam QVI-PINN | 1.02368 | 1.02489 +/- 0.00111 | 2.35e-03 | 3.20e-03 | 104.3 |
| 4D Heston+HW | fltorch FP64 LM | 1.02577 | 1.02642 +/- 0.00032 | 2.05e-03 | 3.20e-03 | 117.5 |
| 5D Mortality | Adam QVI-PINN | 1.02367 | 1.02041 +/- 0.00114 | 3.27e-03 | 4.65e-03 | 111.2 |
| 5D Mortality | fltorch FP64 LM | 1.02129 | 1.02386 +/- 0.00031 | 2.50e-03 | 3.36e-03 | 119.8 |

## 2. `fltorch` Certified Primal-Dual Gaps

| Dimension | Method | OOS LB Mean | Dual UB Mean | fltorch Est. | 95% Certified Gap (bps) |
|---|---|---:|---:|---:|---:|
| 2D BS (fltorch) | ito | 1.02216 | 1.02299 | 1.02205 | 15.1 |
| 4D Heston+HW (fltorch) | ito | 1.02642 | 1.02750 | 1.02577 | 20.8 |
| 5D Mortality (fltorch) | ito | 1.02386 | 1.02485 | 1.02129 | 20.1 |

## 3. FiLM-PINO v2 vs FiLM-PINO v3 (`fltorch` LM Polish) vs FLParametricPINO v4

| Model | RMSE (bps) | Median (bps) | Mean Abs (bps) | Bias (bps) | Signed Std (bps) | Max (bps) | < LSM - 2 SE | Mean PDE RMSE | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FiLM-PINO v2 (Adam) | 42.3 | 41.9 | 35.2 | +31.9 | 28.5 | 67.9 | 3 | N/A | 229.9 |
| FiLM-PINO v3 (fltorch LM Polish) | 38.8 | 29.4 | 34.7 | +12.1 | 37.8 | 75.7 | 5 | N/A | 328.4 |
| FLParametricPINO v4 | 28.5 | 24.7 | 25.2 | +24.1 | 15.5 | 46.0 | 1 | 2.49e-03 | 260.6 |

> FiLM-PINO v3 is statistically indistinguishable from v2 overall: the paired change in absolute error is -0.4 ± 7.1 bps (mean ± SE), and v3 is closer to LSM on 12 of 20 contracts.

> PINO v4 is statistically indistinguishable from v2. Δ|error| vs v2 = -10.0 ± 5.1 bps (SE) · wins 14/20 (70%)

`< LSM - 2 SE` counts policies priced more than two standard errors below the LSM lower bound.

PINO v4 train time is 180.1 s of LM fitting plus 80.5 s of on-policy polish, which improved 10 of 10 periods. Its mean PDE RMSE was measured before the polish.

### PINO v4 dual certificates (unseen contracts)

| Policy | PINO v4 | Policy OOS LB +/- SE | Dual UB +/- SE | 95% Interval | 95% Certified Gap (bps) | PINO Inside |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 1.00567 | 1.00375 +/- 0.00039 | 1.00515 +/- 0.00064 | [1.00299, 1.00640] | 34.1 | Yes |
| 1 | 1.00950 | 1.01051 +/- 0.00041 | 1.01087 +/- 0.00036 | [1.00971, 1.01158] | 18.7 | No |
| 2 | 1.03470 | 1.03355 +/- 0.00043 | 1.03642 +/- 0.00045 | [1.03270, 1.03729] | 45.9 | Yes |

Mean 95% gap: 32.9 bps over 3 contract(s). Intervals are pointwise and cover sampling error only.

## 4. 4D Heston+HW High-Water-Mark Ratchet GMWB

`fltorch` rows: mean over 3 training seeds (2026, 2027, 2028). FD rows are deterministic. OOS errors are the combined Monte Carlo SE of the seed mean.

| Model | Inception Price (mean ± std) | OOS LB +/- SE | Note |
|---|---:|---:|---|
| 2D BS Plain (FD) | 1.01997 | N/A | Gompertz x0=65 |
| 2D BS Ratchet (FD) | 1.12327 | N/A | Ratchet option: +1033.0 bps |
| 2D BS Ratchet (fltorch LM) | 1.12409 ± 0.00480 | N/A | Mean abs. error vs FD: 36.58 bps |
| 4D Heston+HW Plain (fltorch LM) | 1.02451 ± 0.00051 | 1.02362 +/- 0.00008 | Baseline (no step-up) |
| 4D Heston+HW Ratchet (fltorch LM) | 1.13208 ± 0.00397 | 1.12362 +/- 0.00013 | Ratchet option: +1075.8 ± 41.2 bps PINN / +1000.0 ± 8.2 bps own OOS |
| 4D Heston+HW Ratchet (2D-FD policy) | N/A | 1.12658 +/- 0.00013 | Second lower bound, policy ignores v and r. Ratchet option: +1029.6 ± 4.0 bps |

### 4D ratchet primal-dual bracket (seed 2026)

| Own-policy OOS LB +/- SE | Dual UB +/- SE | PINN | 95% Interval | 95% Certified Gap (bps) | PINN Inside |
|---:|---:|---:|---:|---:|:---:|
| 1.12306 +/- 0.00023 | 1.13302 +/- 0.00100 | 1.13557 | [1.12261, 1.13498] | 123.7 | No |

The interval covers sampling error only, not time, state-grid or action discretization.

### Spread across seeds (n = 3)

| Metric | Mean ± std | Min | Max |
|---|---:|---:|---:|
| 2D ratchet abs. error vs FD (bps) | 36.58 ± 20.05 | 14.22 | 52.95 |
| 4D plain PINN price | 1.02451 ± 0.00051 | 1.02393 | 1.02483 |
| 4D ratchet PINN price | 1.13208 ± 0.00397 | 1.12776 | 1.13557 |
| 4D ratchet own-policy OOS | 1.12362 ± 0.00055 | 1.12306 | 1.12417 |
| 4D ratchet 2D-FD-policy OOS | 1.12658 ± 0.00010 | 1.12647 | 1.12665 |
| PINN minus own-policy OOS (bps) | +84.7 ± 45.2 | +35.9 | +125.1 |
| PINN minus 2D-FD-policy OOS (bps) | +55.0 ± 39.9 | +11.3 | +89.2 |
| Ratchet option value, PINN (bps) | +1075.8 ± 41.2 | +1029.3 | +1108.0 |
| Ratchet option value, own OOS (bps) | +1000.0 ± 8.2 | +993.4 | +1009.2 |
| Ratchet option value, 2D-FD-policy OOS (bps) | +1029.6 ± 4.0 | +1025.8 | +1033.8 |

### Per-seed breakdown

| Seed | 2D vs FD (bps) | 4D Plain | 4D Ratchet PINN | Own-policy OOS +/- SE | 2D-FD-policy OOS +/- SE | Gap to own (bps) | Gap to FD policy (bps) | Option PINN / own / FD policy (bps) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026 | 14.22 | 1.02477 | 1.13557 | 1.12306 +/- 0.00023 | 1.12665 +/- 0.00023 | +125.1 | +89.2 | +1108.0 / +993.4 / +1029.3 |
| 2027 | 52.95 | 1.02483 | 1.12776 | 1.12417 +/- 0.00023 | 1.12663 +/- 0.00023 | +35.9 | +11.3 | +1029.3 / +1009.2 / +1033.8 |
| 2028 | 42.57 | 1.02393 | 1.13292 | 1.12362 +/- 0.00023 | 1.12647 +/- 0.00023 | +93.0 | +64.5 | +1090.0 / +997.3 / +1025.8 |

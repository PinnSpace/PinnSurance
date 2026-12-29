# PinnSurance Experiment Summary Report

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026` | **Stages:** `['3', 'plots']`

## Stage 1: 2D Black-Scholes Exact FD Verification

| Metric / Model | Value (Norm) | Error vs FD (bps) | OOS Lower Bound ± SE |
|---|---:|---:|---:|
| FD2DSolver (Exact) | 1.02212 | 0.0 | 1.02378 ± 0.00143 |
| BackwardQVIPINN-2D | 1.02115 | 9.70 | 1.02315 ± 0.00146 |
| ControlRandomizedLSM-2D (value-iter reg.) | 1.02977 | 76.43 | 1.02157 ± 0.00136 |
| Static Guaranteed | 1.01447 | N/A | 1.01700 ± 0.00123 |

- **2D Surface Error over $(w, a)$:** median `3.29` bps, mean `4.98` bps, max `44.08` bps.

## Stage 2a: 4D Heston + Hull-White Scaling

- **4D → 2D Degenerate Limit Check:** FD Ref = `1.02212`, 4D Degenerate OOS = `1.01922` ± `0.00198` (diff `29.06` bps).

| Model | Inception Price (Norm) | OOS Lower Bound ± SE | Runtime (s) |
|---|---:|---:|---:|
| BackwardQVIPINN-4D | 1.02368 | 1.02489 ± 0.00111 | 104.3 |
| ControlRandomizedLSM-4D | 1.03381 | 1.02706 ± 0.00120 | 1.7 |
| Static Guaranteed | N/A | 1.01809 ± 0.00099 | N/A |

## Stage 2b: 5D Heston + Hull-White + CIR Stochastic Mortality

| Model | Inception Price (Norm) | OOS Lower Bound ± SE | Runtime (s) |
|---|---:|---:|---:|
| BackwardQVIPINN-5D | 1.02367 | 1.02041 ± 0.00114 | 111.2 |
| ControlRandomizedLSM-5D | 1.03239 | 1.01830 ± 0.00123 | 2.2 |
| Static Guaranteed | N/A | 1.01036 ± 0.00101 | N/A |

## Dynamic Hedging Backtest Summary (Discounted P&L in bps of $A_0$, funded at $V_0$)

| Stage | Strategy | Mean (bps) | Std (bps) | RMSE (bps) | CVaR 95% (bps) | Std Red. vs Cash (%) | Std Red. vs Fund (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Stage 1 (2D BS) | `unhedged` | 40.8 | 3705.9 | 3704.9 | 12340.9 | 0.0 | 0.0 |
| Stage 1 (2D BS) | `separate_account` | -14.6 | 1602.5 | 1602.1 | 2785.3 | 56.8 | 0.0 |
| Stage 1 (2D BS) | `fd_delta` | -2.5 | 102.1 | 102.1 | 235.1 | 97.2 | 93.6 |
| Stage 1 (2D BS) | `pinn_delta` | -2.9 | 102.8 | 102.8 | 235.4 | 97.2 | 93.6 |
| Stage 2a (4D Heston+HW) | `unhedged` | -92.0 | 3195.3 | 3195.5 | 9807.1 | 0.0 | 0.0 |
| Stage 2a (4D Heston+HW) | `separate_account` | -14.8 | 1761.2 | 1760.6 | 3668.6 | 44.9 | 0.0 |
| Stage 2a (4D Heston+HW) | `pinn_delta` | -8.3 | 294.8 | 294.8 | 683.2 | 90.8 | 83.3 |
| Stage 2a (4D Heston+HW) | `pinn_dvr` | -14.2 | 114.9 | 115.7 | 269.9 | 96.4 | 93.5 |

## Stage 3: Parameter-Conditioned FiLM-PINO & Solvency II Benchmark

- **Unseen LHS Generalization ($N=20$ contracts vs 4D LSM):** median `30.56` bps, mean abs `36.42` bps, mean signed `+28.86` bps, max `99.51` bps.

### Fair-Fee Solver Verification ($V(0; \alpha^*) = 1.0$)

| $g$ | Age $x_0$ | Fair Fee $\alpha^*$ (bps) | $V(0; \alpha^*)$ | Residual (bps) |
|---:|---:|---:|---:|---:|
| 0.06 | 60.0 | 196.5 | 1.00000 | 0.00 |
| 0.08 | 65.0 | 208.8 | 1.00000 | 0.00 |
| 0.10 | 65.0 | 223.1 | 1.00000 | 0.00 |
| 0.12 | 65.0 | 239.2 | 1.00000 | 0.00 |
| 0.10 | 72.0 | 219.0 | 1.00000 | 0.00 |

### Solvency II Balance-Sheet Stress Test (10,000 Policies × 1,000 Scenarios = 10,000,000 Valuations)

- **Stress Definition:** Instantaneous 1-year-calibrated shock at t=0
- **Base Fund AUM ($W_0$):** `$1,030,849.94`
- **Base Contract Value ($V_0$):** `$995,533.20`
- **Base Net Guarantee Liability ($V_0 - W_0$):** `$-35,316.75`
- **99.5% VaR SCR (Net Loss):** `$244,377.63` (`23.71%` of AUM, bootstrap SE `$34,495`)
- **99.5% Expected Shortfall (CVaR):** `$312,065.53` (`30.27%` of AUM)
- **99% Expected Shortfall (CVaR):** `$272,067.87`
- **Loss–Equity Shock Correlation ($\mathrm{corr}(\Delta(V-W), S_{mult})$):** `-0.955`
- **Base Portfolio Greeks:** Notional Delta `$747,309.04`, Vega_v `$128,413.95`, Rho `$-380,354.53`

### Wall-Clock Runtime & Speedup (Measured vs Extrapolated, Fair LSM Nested MC)

| Engine | Mode | Timing Basis | Full Balance-Sheet Time (s) | Throughput (val/s) | Speedup vs Nested MC |
|---|---|---|---:|---:|---:|
| FiLM-PINO GPU | Prices Only (Inference) | **Measured** (all 10,000,000 valuations) | 1.293 | 7,733,143 | 111,271.0× |
| FiLM-PINO GPU | Train + 10M Prices | **Measured** (229.9 s train + 1.293 s eval) | 231.20 | 43,252 | 622.3× |
| FiLM-PINO GPU | Prices + Autodiff Greeks | **Extrapolated** from 500,000 measured valuations (0.393 s) | 7.864 | 1,271,593 | 18,296.7× |
| Nested MC | Prices Only (1000 inner paths) | **Extrapolated** from 1,000 measured valuations (14.389 s) | 143,888.4 | 69.5 | 1.0× |

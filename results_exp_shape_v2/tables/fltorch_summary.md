# PinnSurance `fltorch` Second-Order LM Benchmarks Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

- **Last run:** `2026-12-29T23:08:49+00:00` | **Python:** `3.13.5` | **PyTorch:** `2.11.0+cu128` | **fltorch:** `0.4.1` | **CUDA:** `12.8` | **GPU:** `NVIDIA GeForce RTX 2080` | **Git:** `949386c24b2e (modified)`

## 1. Adam QVI-PINN vs `fltorch` FP64 LM QVI-PINN

| Dimension | Solver | Inception Price | OOS LB +/- SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| 2D BS | fltorch FP64 LM | 1.02216 | 1.02243 +/- 0.00025 | 1.92e-16 | 1.27e-15 | 55.7 |
| 4D Heston+HW | fltorch FP64 LM | 1.02640 | 1.02670 +/- 0.00032 | 6.87e-04 | 1.26e-03 | 145.5 |
| 5D Mortality | fltorch FP64 LM | 1.02405 | 1.02420 +/- 0.00030 | 2.03e-03 | 2.73e-03 | 283.9 |

### Multi-Seed Stability

| Dimension | Metric | Mean ± std | Min | Max | n |
|---|---|---:|---:|---:|---:|
| 2D BS | Inception price | 1.02213 ± 0.00003 | 1.02209 | 1.02216 | 3 |
| 2D BS | OOS LB price | 1.02224 ± 0.00022 | 1.02199 | 1.02243 | 3 |
| 2D BS | Mean PDE RMSE | 1.87e-16 ± 4.36e-18 | 1.84e-16 | 1.92e-16 | 3 |
| 2D BS | Abs. error vs Fine-grid 2D FD (bps) | 0.23 ± 0.20 | 0.01 | 0.38 | 3 |
| 2D BS | Median surface error vs Fine-grid 2D FD (bps) | 0.80 ± 0.08 | 0.73 | 0.89 | 3 |
| 4D Heston+HW | Inception price | 1.02649 ± 0.00008 | 1.02640 | 1.02656 | 3 |
| 4D Heston+HW | OOS LB price | 1.02671 ± 0.00007 | 1.02664 | 1.02678 | 3 |
| 4D Heston+HW | Mean PDE RMSE | 6.80e-04 ± 3.33e-05 | 6.44e-04 | 7.09e-04 | 3 |
| 5D Mortality | Inception price | 1.02423 ± 0.00016 | 1.02405 | 1.02438 | 3 |
| 5D Mortality | OOS LB price | 1.02379 ± 0.00036 | 1.02356 | 1.02420 | 3 |
| 5D Mortality | Mean PDE RMSE | 1.80e-03 ± 2.39e-04 | 1.55e-03 | 2.03e-03 | 3 |

`std` is the sample standard deviation over seeds, each with its own training and OOS draws. The `fltorch` rows of the first table show the primary seed (2D BS 2026, 4D Heston+HW 2026, 5D Mortality 2026).

### Plain PINN seeds vs dual bounds — 9/9 INSIDE CI95

Each dimension shares one dual bracket across seeds. Outside distances are negative below and positive above.

| Dim | Seed | Price | Own OOS | PINN - own OOS (bps) | CI95 | Inclusion | Outside (bps) |
|---|---:|---:|---:|---:|---|---|---:|
| 2D | 2026 | 1.0221613 | 1.0224318 | -2.70 | [1.0219351, 1.0228319] | INSIDE CI95 | +0.00 |
| 2D | 2027 | 1.0220940 | 1.0222939 | -2.00 | [1.0219351, 1.0228319] | INSIDE CI95 | +0.00 |
| 2D | 2028 | 1.0221226 | 1.0219929 | +1.30 | [1.0219351, 1.0228319] | INSIDE CI95 | +0.00 |
| 4D | 2026 | 1.0264033 | 1.0267047 | -3.01 | [1.0260683, 1.0273132] | INSIDE CI95 | +0.00 |
| 4D | 2027 | 1.0264940 | 1.0266431 | -1.49 | [1.0260683, 1.0273132] | INSIDE CI95 | +0.00 |
| 4D | 2028 | 1.0265642 | 1.0267788 | -2.15 | [1.0260683, 1.0273132] | INSIDE CI95 | +0.00 |
| 5D | 2026 | 1.0240546 | 1.0242003 | -1.46 | [1.0236034, 1.0247232] | INSIDE CI95 | +0.00 |
| 5D | 2027 | 1.0242640 | 1.0236025 | +6.62 | [1.0236034, 1.0247232] | INSIDE CI95 | +0.00 |
| 5D | 2028 | 1.0243785 | 1.0235579 | +8.21 | [1.0236034, 1.0247232] | INSIDE CI95 | +0.00 |

## 2. `fltorch` Certified Primal-Dual Gaps

| Dimension | Method | OOS LB +/- lb_se | Dual UB +/- ub_se | fltorch Est. | [lb_95, ub_95] | mean_gap_bps | ci95_gap_bps | price_in_ci95 | LB source |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| 2D BS (fltorch) | ito | 1.02243 +/- 0.00025 | 1.02272 +/- 0.00006 | 1.02216 | [1.02194, 1.02283] | +2.9 | 9.0 | Yes | stored, same checkpoint |
| 4D Heston+HW (fltorch) | ito | 1.02670 +/- 0.00032 | 1.02710 +/- 0.00011 | 1.02640 | [1.02607, 1.02731] | +3.9 | 12.4 | Yes | stored, same checkpoint |
| 5D Mortality (fltorch) | ito | 1.02420 +/- 0.00030 | 1.02444 +/- 0.00015 | 1.02405 | [1.02360, 1.02472] | +2.4 | 11.2 | Yes | stored, same checkpoint |

`mean_gap_bps` is mean UB minus mean LB, `ci95_gap_bps` the width of `[lb_95, ub_95]`. Intervals cover sampling error only, not time, state-grid or action discretization.

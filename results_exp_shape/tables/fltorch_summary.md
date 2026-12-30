# PinnSurance `fltorch` Second-Order LM Benchmarks Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

- **Last run:** `2026-12-29T22:32:44+00:00` | **Python:** `3.13.5` | **PyTorch:** `2.11.0+cu128` | **fltorch:** `0.4.1` | **CUDA:** `12.8` | **GPU:** `NVIDIA GeForce RTX 2080` | **Git:** `949386c24b2e (modified)`

## 1. Adam QVI-PINN vs `fltorch` FP64 LM QVI-PINN

| Dimension | Solver | Inception Price | OOS LB +/- SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| 2D BS | fltorch FP64 LM | 1.02216 | 1.02241 +/- 0.00025 | 1.89e-16 | 1.24e-15 | 38.9 |
| 4D Heston+HW | fltorch FP64 LM | 1.03054 | 1.02548 +/- 0.00036 | 5.93e-03 | 1.05e-02 | 69.9 |
| 5D Mortality | fltorch FP64 LM | 1.02786 | 1.02354 +/- 0.00032 | 6.07e-03 | 8.71e-03 | 81.8 |

### Plain PINN seeds vs dual bounds — 1/3 INSIDE CI95

Each dimension shares one dual bracket across seeds. Outside distances are negative below and positive above.

| Dim | Seed | Price | Own OOS | PINN - own OOS (bps) | CI95 | Inclusion | Outside (bps) |
|---|---:|---:|---:|---:|---|---|---:|
| 2D | 2026 | 1.0221618 | 1.0224128 | -2.51 | [1.0219194, 1.0228154] | INSIDE CI95 | +0.00 |
| 4D | 2026 | 1.0305372 | 1.0254777 | +50.60 | [1.0247805, 1.0294434] | OUTSIDE CI95 | +10.94 |
| 5D | 2026 | 1.0278614 | 1.0235417 | +43.20 | [1.0229047, 1.0262082] | OUTSIDE CI95 | +16.53 |

## 2. `fltorch` Certified Primal-Dual Gaps

| Dimension | Method | OOS LB +/- lb_se | Dual UB +/- ub_se | fltorch Est. | [lb_95, ub_95] | mean_gap_bps | ci95_gap_bps | price_in_ci95 | LB source |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| 2D BS (fltorch) | ito | 1.02241 +/- 0.00025 | 1.02270 +/- 0.00006 | 1.02216 | [1.02192, 1.02282] | +2.9 | 9.0 | Yes | stored, same checkpoint |
| 4D Heston+HW (fltorch) | ito | 1.02548 +/- 0.00036 | 1.02860 +/- 0.00043 | 1.03054 | [1.02478, 1.02944] | +31.3 | 46.6 | No (PINN +10.9 bps vs UB_95) | stored, same checkpoint |
| 5D Mortality (fltorch) | ito | 1.02354 +/- 0.00032 | 1.02558 +/- 0.00032 | 1.02786 | [1.02290, 1.02621] | +20.4 | 33.0 | No (PINN +16.5 bps vs UB_95) | stored, same checkpoint |

`mean_gap_bps` is mean UB minus mean LB, `ci95_gap_bps` the width of `[lb_95, ub_95]`. Intervals cover sampling error only, not time, state-grid or action discretization.

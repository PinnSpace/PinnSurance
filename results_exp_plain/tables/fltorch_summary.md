# PinnSurance `fltorch` Second-Order LM Benchmarks Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

- **Last run:** `2026-12-29T16:51:06+00:00` | **Python:** `3.13.5` | **PyTorch:** `2.11.0+cu128` | **fltorch:** `0.4.1` | **CUDA:** `12.8` | **GPU:** `NVIDIA GeForce RTX 2080` | **Git:** `1512485bc8e4 (modified)`

## 1. Adam QVI-PINN vs `fltorch` FP64 LM QVI-PINN

| Dimension | Solver | Inception Price | OOS LB +/- SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| 2D BS | fltorch FP64 LM | 1.02191 | 1.02172 +/- 0.00024 | 1.52e-03 | 2.88e-03 | 121.0 |
| 4D Heston+HW | fltorch FP64 LM | 1.02809 | 1.02595 +/- 0.00034 | 2.70e-03 | 3.79e-03 | 155.0 |
| 5D Mortality | fltorch FP64 LM | 1.02675 | 1.02306 +/- 0.00032 | 2.81e-03 | 3.61e-03 | 164.4 |

### Multi-Seed Stability

| Dimension | Metric | Mean ± std | Min | Max | n |
|---|---|---:|---:|---:|---:|
| 5D Mortality | Inception price | 1.02484 ± 0.00271 | 1.02292 | 1.02675 | 2 |
| 5D Mortality | OOS LB price | 1.02282 ± 0.00034 | 1.02258 | 1.02306 | 2 |
| 5D Mortality | Mean PDE RMSE | 3.04e-03 ± 3.31e-04 | 2.81e-03 | 3.28e-03 | 2 |

`std` is the sample standard deviation over seeds, each with its own training and OOS draws. The `fltorch` rows of the first table show the primary seed (5D Mortality 2026).

## 2. `fltorch` Certified Primal-Dual Gaps

| Dimension | Method | OOS LB +/- lb_se | Dual UB +/- ub_se | fltorch Est. | [lb_95, ub_95] | mean_gap_bps | ci95_gap_bps | price_in_ci95 | LB source |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| 2D BS (fltorch) | ito | 1.02172 +/- 0.00024 | 1.02361 +/- 0.00012 | 1.02191 | [1.02125, 1.02384] | +18.9 | 25.9 | Yes | stored, same checkpoint |
| 4D Heston+HW (fltorch) | ito | 1.02595 +/- 0.00034 | 1.02751 +/- 0.00019 | 1.02809 | [1.02529, 1.02787] | +15.6 | 25.8 | No (PINN +2.2 bps vs UB_95) | stored, same checkpoint |
| 5D Mortality (fltorch) | ito | 1.02306 +/- 0.00032 | 1.02475 +/- 0.00020 | 1.02675 | [1.02243, 1.02513] | +16.9 | 27.1 | No (PINN +16.2 bps vs UB_95) | stored, same checkpoint |

`mean_gap_bps` is mean UB minus mean LB, `ci95_gap_bps` the width of `[lb_95, ub_95]`. Intervals cover sampling error only, not time, state-grid or action discretization.

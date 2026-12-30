# PinnSurance `fltorch` Second-Order LM Benchmarks Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

- **Last run:** `2026-12-29T23:29:36+00:00` | **Python:** `3.13.5` | **PyTorch:** `2.11.0+cu128` | **fltorch:** `0.4.1` | **CUDA:** `12.8` | **GPU:** `NVIDIA GeForce RTX 2080` | **Git:** `949386c24b2e (modified)`

## 4. 4D Heston+HW High-Water-Mark Ratchet GMWB

`fltorch` rows: mean over 3 training seeds (2026, 2027, 2028). FD rows are deterministic. OOS errors are the combined Monte Carlo SE of the seed mean.

| Model | Inception Price (mean ± std) | OOS LB +/- SE | Note |
|---|---:|---:|---|
| 2D BS Plain (FD) | 1.01997 | N/A | Gompertz x0=65 |
| 2D BS Ratchet (FD) | 1.12327 | N/A | Ratchet option: +1033.0 bps |
| 2D BS Ratchet (fltorch LM) | 1.12388 ± 0.00112 | N/A | Mean abs. error vs FD: 10.55 bps |
| 4D Heston+HW Plain (fltorch LM) | 1.02488 ± 0.00014 | 1.02403 +/- 0.00008 | Baseline (no step-up) |
| 4D Heston+HW Ratchet (fltorch LM) | 1.12668 ± 0.00222 | 1.12764 +/- 0.00013 | Ratchet option: +1018.0 ± 21.7 bps PINN / +1036.2 ± 3.2 bps own OOS |
| 4D Heston+HW Ratchet (2D-FD policy) | N/A | 1.12637 +/- 0.00013 | Second lower bound, policy ignores v and r. Ratchet option: +1023.4 ± 3.7 bps |

### 4D ratchet primal-dual bracket (seed 2026)

| Own-policy OOS LB +/- SE | Dual UB +/- SE | PINN | 95% Interval | 95% Certified Gap (bps) | PINN Inside |
|---:|---:|---:|---:|---:|:---:|
| 1.12778 +/- 0.00023 | 1.13125 +/- 0.00090 | 1.12913 | [1.12734, 1.13301] | 56.7 | Yes |

The interval covers sampling error only, not time, state-grid or action discretization.

### 4D ratchet dual inclusion by seed

| Seed | 95% Interval | 95% Gap (bps) | PINN | Status |
|---:|---:|---:|---:|---|
| 2026 | [1.12734, 1.13301] | 56.7 | 1.12913 | INSIDE CI95 |
| 2027 | [1.12691, 1.13193] | 50.1 | 1.12482 | PINN -20.9 bps vs LB_95 |
| 2028 | [1.12735, 1.13147] | 41.2 | 1.12608 | PINN -12.7 bps vs LB_95 |

### Ratchet-minus-plain consistency

The ratchet contract dominates the plain one, so every negative price difference is a model error. `L_R - L_P` is a difference of two lower bounds. Only `[L_R - U_P, U_R - L_P]` brackets the option value (sampling coverage at least 90% by Bonferroni).

| Seed | Grid points below zero | Worst (bps) | L_R - L_P (bps) | [L_R - U_P, U_R - L_P] at 95% limits (bps) |
|---:|---:|---:|---:|---:|
| 2026 | 0 / 2196 | 0.0 | +1037.7 | [+1014.2, +1092.7] |
| 2027 | 0 / 2196 | 0.0 | +1032.5 | [+1012.8, +1080.9] |
| 2028 | 0 / 2196 | 0.0 | +1038.3 | [+1008.6, +1077.7] |

### Spread across seeds (n = 3)

| Metric | Mean ± std | Min | Max |
|---|---:|---:|---:|
| 2D ratchet abs. error vs FD (bps) | 10.55 ± 3.81 | 6.70 | 14.32 |
| 4D plain PINN price | 1.02488 ± 0.00014 | 1.02473 | 1.02502 |
| 4D ratchet PINN price | 1.12668 ± 0.00222 | 1.12482 | 1.12913 |
| 4D ratchet own-policy OOS | 1.12764 ± 0.00025 | 1.12735 | 1.12779 |
| 4D ratchet 2D-FD-policy OOS | 1.12637 ± 0.00031 | 1.12603 | 1.12665 |
| PINN minus own-policy OOS (bps) | -9.7 ± 20.5 | -25.4 | +13.5 |
| PINN minus 2D-FD-policy OOS (bps) | +3.1 ± 19.3 | -12.1 | +24.8 |
| Ratchet option value, PINN (bps) | +1018.0 ± 21.7 | +1000.9 | +1042.5 |
| Ratchet option value, own OOS (bps) | +1036.2 ± 3.2 | +1032.5 | +1038.3 |
| Ratchet option value, 2D-FD-policy OOS (bps) | +1023.4 ± 3.7 | +1019.2 | +1026.4 |

### Per-seed breakdown

| Seed | 2D vs FD (bps) | 4D Plain | 4D Ratchet PINN | Own-policy OOS +/- SE | 2D-FD-policy OOS +/- SE | Gap to own (bps) | Gap to FD policy (bps) | Option PINN / own / FD policy (bps) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026 | 14.32 | 1.02488 | 1.12913 | 1.12778 +/- 0.00023 | 1.12665 +/- 0.00023 | +13.5 | +24.8 | +1042.5 / +1037.7 / +1026.4 |
| 2027 | 6.70 | 1.02473 | 1.12482 | 1.12735 +/- 0.00023 | 1.12603 +/- 0.00023 | -25.4 | -12.1 | +1000.9 / +1032.5 / +1019.2 |
| 2028 | 10.63 | 1.02502 | 1.12608 | 1.12779 +/- 0.00023 | 1.12643 +/- 0.00023 | -17.1 | -3.4 | +1010.7 / +1038.3 / +1024.6 |

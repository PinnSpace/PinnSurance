# PinnSurance `fltorch` Second-Order LM Benchmarks Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

- **Last run:** `2026-12-29T16:21:52+00:00` | **Python:** `3.13.5` | **PyTorch:** `2.11.0+cu128` | **fltorch:** `0.4.1` | **CUDA:** `12.8` | **GPU:** `NVIDIA GeForce RTX 2080` | **Git:** `1512485bc8e4 (modified)`

## 4. 4D Heston+HW High-Water-Mark Ratchet GMWB

`fltorch` rows: mean over 3 training seeds (2026, 2027, 2028). FD rows are deterministic. OOS errors are the combined Monte Carlo SE of the seed mean.

| Model | Inception Price (mean ± std) | OOS LB +/- SE | Note |
|---|---:|---:|---|
| 2D BS Plain (FD) | 1.01997 | N/A | Gompertz x0=65 |
| 2D BS Ratchet (FD) | 1.12327 | N/A | Ratchet option: +1033.0 bps |
| 2D BS Ratchet (fltorch LM) | 1.12388 ± 0.00112 | N/A | Mean abs. error vs FD: 10.55 bps |
| 4D Heston+HW Plain (fltorch LM) | 1.02458 ± 0.00092 | 1.02401 +/- 0.00008 | Baseline (no step-up) |
| 4D Heston+HW Ratchet (fltorch LM) | 1.13071 ± 0.00143 | 1.12764 +/- 0.00013 | Ratchet option: +1061.2 ± 20.7 bps PINN / +1036.2 ± 1.7 bps own OOS |
| 4D Heston+HW Ratchet (2D-FD policy) | N/A | 1.12637 +/- 0.00013 | Second lower bound, policy ignores v and r. Ratchet option: +1023.6 ± 2.2 bps |

### 4D ratchet primal-dual bracket (seed 2026)

| Own-policy OOS LB +/- SE | Dual UB +/- SE | PINN | 95% Interval | 95% Certified Gap (bps) | PINN Inside |
|---:|---:|---:|---:|---:|:---:|
| 1.12782 +/- 0.00023 | 1.13218 +/- 0.00084 | 1.13156 | [1.12737, 1.13382] | 64.5 | Yes |

The interval covers sampling error only, not time, state-grid or action discretization.

### 4D ratchet dual inclusion by seed

| Seed | 95% Interval | 95% Gap (bps) | PINN | Status |
|---:|---:|---:|---:|---|
| 2026 | [1.12737, 1.13382] | 64.5 | 1.13156 | INSIDE CI95 |
| 2027 | [1.12690, 1.13210] | 52.0 | 1.12905 | INSIDE CI95 |
| 2028 | [1.12729, 1.13329] | 60.0 | 1.13150 | INSIDE CI95 |

### Ratchet-minus-plain consistency

The ratchet contract dominates the plain one, so every negative price difference is a model error. `L_R - L_P` is a difference of two lower bounds. Only `[L_R - U_P, U_R - L_P]` brackets the option value (sampling coverage at least 90% by Bonferroni).

| Seed | Grid points below zero | Worst (bps) | L_R - L_P (bps) | [L_R - U_P, U_R - L_P] at 95% limits (bps) |
|---:|---:|---:|---:|---:|
| 2026 | 93 / 2196 | -33.5 | +1037.2 | [+1020.4, +1099.9] |
| 2027 | 48 / 2196 | -38.8 | +1034.3 | [+1016.5, +1084.4] |
| 2028 | 127 / 2196 | -69.6 | +1037.3 | [+1014.7, +1095.4] |

### Spread across seeds (n = 3)

| Metric | Mean ± std | Min | Max |
|---|---:|---:|---:|
| 2D ratchet abs. error vs FD (bps) | 10.55 ± 3.81 | 6.70 | 14.32 |
| 4D plain PINN price | 1.02458 ± 0.00092 | 1.02352 | 1.02516 |
| 4D ratchet PINN price | 1.13071 ± 0.00143 | 1.12905 | 1.13156 |
| 4D ratchet own-policy OOS | 1.12764 ± 0.00025 | 1.12735 | 1.12782 |
| 4D ratchet 2D-FD-policy OOS | 1.12637 ± 0.00031 | 1.12603 | 1.12665 |
| PINN minus own-policy OOS (bps) | +30.7 ± 11.8 | +17.0 | +37.7 |
| PINN minus 2D-FD-policy OOS (bps) | +43.4 ± 11.4 | +30.3 | +50.8 |
| Ratchet option value, PINN (bps) | +1061.2 ± 20.7 | +1039.0 | +1079.8 |
| Ratchet option value, own OOS (bps) | +1036.2 ± 1.7 | +1034.3 | +1037.3 |
| Ratchet option value, 2D-FD-policy OOS (bps) | +1023.6 ± 2.2 | +1021.1 | +1025.4 |

### Per-seed breakdown

| Seed | 2D vs FD (bps) | 4D Plain | 4D Ratchet PINN | Own-policy OOS +/- SE | 2D-FD-policy OOS +/- SE | Gap to own (bps) | Gap to FD policy (bps) | Option PINN / own / FD policy (bps) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026 | 14.32 | 1.02507 | 1.13156 | 1.12782 +/- 0.00023 | 1.12665 +/- 0.00023 | +37.4 | +49.1 | +1064.9 / +1037.2 / +1025.4 |
| 2027 | 6.70 | 1.02516 | 1.12905 | 1.12735 +/- 0.00023 | 1.12603 +/- 0.00023 | +17.0 | +30.3 | +1039.0 / +1034.3 / +1021.1 |
| 2028 | 10.63 | 1.02352 | 1.13150 | 1.12774 +/- 0.00023 | 1.12643 +/- 0.00023 | +37.7 | +50.8 | +1079.8 / +1037.3 / +1024.2 |

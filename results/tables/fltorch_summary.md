# PinnSurance `fltorch` Second-Order LM Benchmarks Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

- **Last run:** `2026-12-30T15:30:09+00:00` | **Python:** `3.13.5` | **PyTorch:** `2.11.0+cu128` | **fltorch:** `0.4.1` | **CUDA:** `12.8` | **GPU:** `NVIDIA GeForce RTX 2080` | **Git:** `d5f1a7abc13b (modified)`

## 1. Adam QVI-PINN vs `fltorch` FP64 LM QVI-PINN

| Dimension | Solver | Inception Price | OOS LB +/- SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| 2D BS | Adam QVI-PINN | 1.02115 | 1.02315 +/- 0.00146 | 9.71e-04 | 1.47e-03 | 51.2 |
| 2D BS | fltorch FP64 LM | 1.02220 | 1.02242 +/- 0.00025 | 1.87e-16 | 1.27e-15 | 58.8 |
| 4D Heston+HW | Adam QVI-PINN | 1.02368 | 1.02489 +/- 0.00111 | 2.35e-03 | 3.20e-03 | 104.3 |
| 4D Heston+HW | fltorch FP64 LM | 1.02640 | 1.02670 +/- 0.00032 | 6.87e-04 | 1.26e-03 | 145.5 |
| 5D Mortality | Adam QVI-PINN | 1.02367 | 1.02041 +/- 0.00114 | 3.27e-03 | 4.65e-03 | 111.2 |
| 5D Mortality | fltorch FP64 LM | 1.02405 | 1.02420 +/- 0.00030 | 2.03e-03 | 2.73e-03 | 283.1 |

### Multi-Seed Stability

| Dimension | Metric | Mean ± std | Min | Max | n |
|---|---|---:|---:|---:|---:|
| 2D BS | Inception price | 1.02218 ± 0.00004 | 1.02213 | 1.02220 | 3 |
| 2D BS | OOS LB price | 1.02225 ± 0.00019 | 1.02205 | 1.02242 | 3 |
| 2D BS | Mean PDE RMSE | 1.88e-16 ± 2.52e-19 | 1.87e-16 | 1.88e-16 | 3 |
| 2D BS | Abs. error vs Fine-grid 2D FD (bps) | 0.54 ± 0.43 | 0.05 | 0.80 | 3 |
| 2D BS | Median surface error vs Fine-grid 2D FD (bps) | 0.70 ± 0.16 | 0.56 | 0.87 | 3 |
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
| 2D | 2026 | 1.0222011 | 1.0224230 | -2.22 | [1.0219273, 1.0228006] | INSIDE CI95 | +0.00 |
| 2D | 2027 | 1.0221278 | 1.0222914 | -1.64 | [1.0219273, 1.0228006] | INSIDE CI95 | +0.00 |
| 2D | 2028 | 1.0222030 | 1.0220491 | +1.54 | [1.0219273, 1.0228006] | INSIDE CI95 | +0.00 |
| 4D | 2026 | 1.0264033 | 1.0267047 | -3.01 | [1.0260683, 1.0273132] | INSIDE CI95 | +0.00 |
| 4D | 2027 | 1.0264940 | 1.0266431 | -1.49 | [1.0260683, 1.0273132] | INSIDE CI95 | +0.00 |
| 4D | 2028 | 1.0265642 | 1.0267788 | -2.15 | [1.0260683, 1.0273132] | INSIDE CI95 | +0.00 |
| 5D | 2026 | 1.0240546 | 1.0242003 | -1.46 | [1.0236034, 1.0247232] | INSIDE CI95 | +0.00 |
| 5D | 2027 | 1.0242640 | 1.0236025 | +6.62 | [1.0236034, 1.0247232] | INSIDE CI95 | +0.00 |
| 5D | 2028 | 1.0243785 | 1.0235579 | +8.21 | [1.0236034, 1.0247232] | INSIDE CI95 | +0.00 |

## 2. `fltorch` Certified Primal-Dual Gaps

| Dimension | Method | OOS LB +/- lb_se | Dual UB +/- ub_se | fltorch Est. | [lb_95, ub_95] | mean_gap_bps | ci95_gap_bps | price_in_ci95 | LB source |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| 2D BS (fltorch) | ito | 1.02242 +/- 0.00025 | 1.02269 +/- 0.00006 | 1.02220 | [1.02193, 1.02280] | +2.7 | 8.7 | Yes | stored, same checkpoint |
| 4D Heston+HW (fltorch) | ito | 1.02670 +/- 0.00032 | 1.02710 +/- 0.00011 | 1.02640 | [1.02607, 1.02731] | +3.9 | 12.4 | Yes | stored, same checkpoint |
| 5D Mortality (fltorch) | ito | 1.02420 +/- 0.00030 | 1.02444 +/- 0.00015 | 1.02405 | [1.02360, 1.02472] | +2.4 | 11.2 | Yes | stored, same checkpoint |

`mean_gap_bps` is mean UB minus mean LB, `ci95_gap_bps` the width of `[lb_95, ub_95]`. Intervals cover sampling error only, not time, state-grid or action discretization.

## 3. FiLM-PINO v2 vs FiLM-PINO v3 (`fltorch` LM Polish) vs FLParametricPINO v4

| Model | RMSE (bps) | Median (bps) | Mean Abs (bps) | Bias (bps) | Signed Std (bps) | Max (bps) | < LSM - 2 SE | Mean PDE RMSE | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FiLM-PINO v2 (Adam) | 40.9 | 31.3 | 34.2 | +31.2 | 26.7 | 86.9 | 5 | N/A | 229.9 |
| FiLM-PINO v3 (fltorch LM Polish) | 36.3 | 28.6 | 29.9 | +9.9 | 35.2 | 98.8 | 16 | N/A | 328.4 |
| FLParametricPINO v4 | 32.8 | 28.5 | 28.3 | +28.1 | 17.2 | 74.2 | 0 | 2.49e-03 | 260.6 |

Unseen LHS contracts: FiLM-PINO v2 (Adam) n=60, FiLM-PINO v3 (fltorch LM Polish) n=60, FLParametricPINO v4 n=60.

> FiLM-PINO v3 is statistically indistinguishable from v2 overall: the paired change in absolute error is -4.3 ± 4.0 bps (mean ± SE), and v3 is closer to LSM on 37 of 60 contracts.

> PINO v4 is statistically indistinguishable from v3: Δ|error| = -1.6 ± 3.1 bps (SE), wins 30/60 (50%)

> PINO v4 is shows lower LSM-rel. err than v2 (fails 3-way Bonferroni). Δ|error| vs v2 = -5.8 ± 2.5 bps (SE) · wins 39/60 (65%)

`< LSM - 2 SE` counts policies priced more than two standard errors below the LSM lower bound.

PINO v4 train time is 180.1 s of LM fitting plus 80.5 s of on-policy polish, which improved 10 of 10 periods on the validation pool that selects the iterate. Its mean PDE RMSE was measured before the polish.

The unseen-contract evaluation took 266.1 s, which is not part of the train time. It was rerun on the saved checkpoints (`--pino-eval-only`). Training results and SCR come from the earlier full run.

### PINO vs v4 own-policy OOS value

Reference: PINO v4 own-policy OOS value (Monte Carlo lower bound). The reference policy comes from the v4 network, so it is not neutral between versions. The v4 row separates value-function error from policy suboptimality: a price below the value of its own policy is a pricing error.

| Rank | Model | n | Mean (bps) | MAE (bps) | RMSE (bps) | n_below_own_2se | n_below_own_bonferroni | n_above_own_2se | worst_policy_idx | Worst (bps) | Worst z |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | v4 vs v4_own_OOS | 60 | +3.1 | 11.3 | 13.7 | 15 | 9 | 23 | 56 | -31.9 | -9.3 |
| 2 | v2 | 60 | +6.1 | 18.6 | 22.1 | 17 | 13 | 31 | 26 | -36.9 | -8.5 |
| 3 | v3 | 60 | -15.1 | 26.1 | 35.3 | 35 | 29 | 16 | 26 | -116.2 | -26.8 |

v4 contracts priced more than 2 SE below their own policy: 1, 7, 8, 16, 27, 32, 34, 37, 38, 43, 45, 47, 50, 55, 56. Bonferroni (|z| > 3.34): 1, 7, 16, 34, 38, 43, 45, 47, 56.

Paired change in absolute error, mean ± SE in bps: v4 vs v3 -14.8 ± 3.4 (closer on 44/60); v4 vs v2 -7.3 ± 1.8 (closer on 42/60); v3 vs v2 +7.5 ± 3.5 (closer on 26/60).

### PINO v4 dual certificates (current evaluation)

Current cohort: 60 of 60 evaluated contracts, all of them (n_outer=64, n_oos=100,000, checkpoint sha256 b93b2b6b63f1).

| Eval index | PINO v4 | Policy OOS LB +/- SE | Dual UB +/- SE | 95% Interval | 95% Certified Gap (bps) | PINO Inside |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 0.99690 | 0.99469 +/- 0.00020 | 0.99751 +/- 0.00034 | [0.99431, 0.99817] | 38.6 | Yes |
| 1 | 1.06458 | 1.06581 +/- 0.00025 | 1.06643 +/- 0.00041 | [1.06532, 1.06724] | 19.2 | No |
| 2 | 0.98533 | 0.98412 +/- 0.00021 | 0.98561 +/- 0.00031 | [0.98372, 0.98622] | 25.0 | Yes |
| 3 | 0.98089 | 0.97900 +/- 0.00018 | 0.98198 +/- 0.00062 | [0.97865, 0.98319] | 45.5 | Yes |
| 4 | 1.00963 | 1.00833 +/- 0.00021 | 1.01161 +/- 0.00037 | [1.00791, 1.01234] | 44.3 | Yes |
| 5 | 1.01813 | 1.01616 +/- 0.00023 | 1.01775 +/- 0.00048 | [1.01571, 1.01869] | 29.8 | Yes |
| 6 | 1.07651 | 1.07609 +/- 0.00027 | 1.07619 +/- 0.00039 | [1.07556, 1.07696] | 13.9 | Yes |
| 7 | 1.04603 | 1.04833 +/- 0.00026 | 1.04863 +/- 0.00041 | [1.04782, 1.04944] | 16.2 | No |
| 8 | 1.04354 | 1.04464 +/- 0.00027 | 1.04581 +/- 0.00026 | [1.04412, 1.04632] | 22.1 | No |
| 9 | 1.08116 | 1.08087 +/- 0.00027 | 1.08185 +/- 0.00046 | [1.08034, 1.08275] | 24.1 | Yes |
| 10 | 0.98133 | 0.98143 +/- 0.00021 | 0.98263 +/- 0.00026 | [0.98102, 0.98315] | 21.3 | Yes |
| 11 | 1.00088 | 1.00036 +/- 0.00020 | 1.00457 +/- 0.00048 | [0.99998, 1.00551] | 55.3 | Yes |
| 12 | 0.99120 | 0.99014 +/- 0.00021 | 0.99160 +/- 0.00039 | [0.98972, 0.99237] | 26.4 | Yes |
| 13 | 1.05885 | 1.05965 +/- 0.00026 | 1.06028 +/- 0.00031 | [1.05914, 1.06088] | 17.4 | No |
| 14 | 1.04074 | 1.04064 +/- 0.00026 | 1.04401 +/- 0.00051 | [1.04014, 1.04502] | 48.8 | Yes |
| 15 | 0.98525 | 0.98434 +/- 0.00021 | 0.98637 +/- 0.00025 | [0.98393, 0.98686] | 29.3 | Yes |
| 16 | 1.00314 | 1.00483 +/- 0.00022 | 1.00664 +/- 0.00016 | [1.00440, 1.00696] | 25.6 | No |
| 17 | 1.06699 | 1.06641 +/- 0.00026 | 1.06570 +/- 0.00034 | [1.06589, 1.06636] | 4.7 | No |
| 18 | 1.00870 | 1.00608 +/- 0.00022 | 1.00744 +/- 0.00027 | [1.00564, 1.00797] | 23.2 | No |
| 19 | 1.02076 | 1.01956 +/- 0.00024 | 1.02221 +/- 0.00052 | [1.01909, 1.02322] | 41.3 | Yes |
| 20 | 1.02872 | 1.02869 +/- 0.00023 | 1.03097 +/- 0.00036 | [1.02823, 1.03168] | 34.4 | Yes |
| 21 | 1.00998 | 1.00948 +/- 0.00022 | 1.01092 +/- 0.00017 | [1.00904, 1.01125] | 22.1 | Yes |
| 22 | 1.01318 | 1.01300 +/- 0.00020 | 1.01578 +/- 0.00034 | [1.01260, 1.01645] | 38.5 | Yes |
| 23 | 0.99693 | 0.99725 +/- 0.00022 | 0.99864 +/- 0.00018 | [0.99681, 0.99899] | 21.8 | Yes |
| 24 | 1.00094 | 0.99927 +/- 0.00020 | 1.00348 +/- 0.00077 | [0.99888, 1.00500] | 61.2 | Yes |
| 25 | 0.97590 | 0.97461 +/- 0.00021 | 0.97615 +/- 0.00029 | [0.97420, 0.97672] | 25.2 | Yes |
| 26 | 1.09260 | 1.09211 +/- 0.00028 | 1.09265 +/- 0.00048 | [1.09157, 1.09360] | 20.3 | Yes |
| 27 | 1.02575 | 1.02680 +/- 0.00023 | 1.02986 +/- 0.00030 | [1.02636, 1.03045] | 40.9 | No |
| 28 | 1.06153 | 1.06173 +/- 0.00025 | 1.06238 +/- 0.00028 | [1.06123, 1.06293] | 17.0 | Yes |
| 29 | 1.01105 | 1.00806 +/- 0.00020 | 1.01102 +/- 0.00032 | [1.00766, 1.01165] | 39.9 | Yes |
| 30 | 1.00959 | 1.00671 +/- 0.00021 | 1.01015 +/- 0.00044 | [1.00629, 1.01101] | 47.2 | Yes |
| 31 | 0.99415 | 0.99313 +/- 0.00020 | 0.99634 +/- 0.00043 | [0.99274, 0.99719] | 44.4 | Yes |
| 32 | 1.03264 | 1.03438 +/- 0.00026 | 1.03567 +/- 0.00023 | [1.03388, 1.03611] | 22.4 | No |
| 33 | 1.01011 | 1.01032 +/- 0.00022 | 1.01324 +/- 0.00031 | [1.00990, 1.01386] | 39.6 | Yes |
| 34 | 0.95885 | 0.96047 +/- 0.00018 | 0.96244 +/- 0.00024 | [0.96012, 0.96291] | 27.9 | No |
| 35 | 1.08287 | 1.08116 +/- 0.00027 | 1.08211 +/- 0.00064 | [1.08064, 1.08336] | 27.2 | Yes |
| 36 | 1.04684 | 1.04691 +/- 0.00026 | 1.04870 +/- 0.00027 | [1.04640, 1.04923] | 28.3 | Yes |
| 37 | 1.02074 | 1.02197 +/- 0.00024 | 1.02304 +/- 0.00024 | [1.02150, 1.02352] | 20.2 | No |
| 38 | 1.04316 | 1.04488 +/- 0.00027 | 1.04702 +/- 0.00038 | [1.04435, 1.04777] | 34.2 | No |
| 39 | 1.05884 | 1.05815 +/- 0.00026 | 1.05908 +/- 0.00031 | [1.05764, 1.05968] | 20.4 | Yes |
| 40 | 1.03220 | 1.03310 +/- 0.00024 | 1.03616 +/- 0.00038 | [1.03264, 1.03691] | 42.8 | No |
| 41 | 1.01979 | 1.02002 +/- 0.00021 | 1.02254 +/- 0.00024 | [1.01960, 1.02300] | 34.0 | Yes |
| 42 | 0.99692 | 0.99640 +/- 0.00022 | 0.99812 +/- 0.00019 | [0.99597, 0.99849] | 25.2 | Yes |
| 43 | 0.98624 | 0.98881 +/- 0.00021 | 0.99008 +/- 0.00020 | [0.98839, 0.99047] | 20.8 | No |
| 44 | 1.04014 | 1.04011 +/- 0.00025 | 1.04090 +/- 0.00043 | [1.03963, 1.04174] | 21.1 | Yes |
| 45 | 0.98181 | 0.98291 +/- 0.00019 | 0.98662 +/- 0.00031 | [0.98254, 0.98723] | 46.9 | No |
| 46 | 0.98263 | 0.98289 +/- 0.00019 | 0.98544 +/- 0.00035 | [0.98251, 0.98612] | 36.0 | Yes |
| 47 | 0.95118 | 0.95210 +/- 0.00019 | 0.95248 +/- 0.00027 | [0.95173, 0.95300] | 12.7 | No |
| 48 | 0.99202 | 0.99128 +/- 0.00020 | 0.99426 +/- 0.00073 | [0.99089, 0.99569] | 48.0 | Yes |
| 49 | 1.00925 | 1.00925 +/- 0.00020 | 1.01162 +/- 0.00030 | [1.00885, 1.01220] | 33.5 | Yes |
| 50 | 1.06386 | 1.06462 +/- 0.00027 | 1.06553 +/- 0.00031 | [1.06409, 1.06614] | 20.6 | No |
| 51 | 0.99833 | 0.99806 +/- 0.00020 | 1.00152 +/- 0.00033 | [0.99766, 1.00216] | 45.0 | Yes |
| 52 | 0.98122 | 0.97917 +/- 0.00018 | 0.98194 +/- 0.00060 | [0.97881, 0.98312] | 43.1 | Yes |
| 53 | 0.96962 | 0.96796 +/- 0.00021 | 0.96891 +/- 0.00027 | [0.96755, 0.96944] | 19.0 | No |
| 54 | 1.02772 | 1.02672 +/- 0.00024 | 1.02885 +/- 0.00023 | [1.02625, 1.02930] | 30.4 | Yes |
| 55 | 1.01507 | 1.01662 +/- 0.00021 | 1.01874 +/- 0.00034 | [1.01620, 1.01940] | 32.0 | No |
| 56 | 1.00269 | 1.00524 +/- 0.00022 | 1.00673 +/- 0.00024 | [1.00481, 1.00721] | 23.9 | No |
| 57 | 0.96978 | 0.96968 +/- 0.00019 | 0.97289 +/- 0.00041 | [0.96931, 0.97369] | 43.8 | Yes |
| 58 | 0.96620 | 0.96406 +/- 0.00020 | 0.96525 +/- 0.00026 | [0.96366, 0.96576] | 21.0 | No |
| 59 | 1.04075 | 1.04048 +/- 0.00026 | 1.04136 +/- 0.00025 | [1.03997, 1.04185] | 18.7 | Yes |

Mean UB - LB: +19.1 bps. Mean 95% gap: 30.4 bps over 60 contract(s). Intervals are pointwise and cover sampling error only.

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

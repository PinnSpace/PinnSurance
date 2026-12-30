# PinnSurance `fltorch` Second-Order LM Benchmarks Summary

- **Mode:** `standard` | **Device:** `cuda` | **Seed:** `2026`

- **Last run:** `2026-12-29T23:50:29+00:00` | **Python:** `3.13.5` | **PyTorch:** `2.11.0+cu128` | **fltorch:** `0.4.1` | **CUDA:** `12.8` | **GPU:** `NVIDIA GeForce RTX 2080` | **Git:** `949386c24b2e (modified)`

## 3. FiLM-PINO v2 vs FiLM-PINO v3 (`fltorch` LM Polish) vs FLParametricPINO v4

| Model | RMSE (bps) | Median (bps) | Mean Abs (bps) | Bias (bps) | Signed Std (bps) | Max (bps) | < LSM - 2 SE | Mean PDE RMSE | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLParametricPINO v4 | 33.6 | 28.3 | 29.4 | +28.7 | 17.5 | 80.1 | 0 | 3.01e-03 | 325.2 |

Unseen LHS contracts: FLParametricPINO v4 n=60.

> No paired v2/v3 comparison is available, so no accuracy claim is made for FiLM-PINO v3.

> PINO v4 vs v3: no paired data

> PINO v4 vs v2 has insufficient paired data for an accuracy claim.

`< LSM - 2 SE` counts policies priced more than two standard errors below the LSM lower bound.

PINO v4 train time is 218.2 s of LM fitting plus 106.9 s of on-policy polish, which improved 10 of 10 periods on the validation pool that selects the iterate. Its mean PDE RMSE was measured before the polish.

On an untouched test pool (16,384 independent paths, evaluated once before and once after), the mean loss ratio after/before was 0.319, and 10 of 10 periods improved.

The unseen-contract evaluation took 302.9 s, which is not part of the train time.

### PINO vs v4 own-policy OOS value

Reference: PINO v4 own-policy OOS value (Monte Carlo lower bound). The reference policy comes from the v4 network, so it is not neutral between versions. The v4 row separates value-function error from policy suboptimality: a price below the value of its own policy is a pricing error.

| Rank | Model | n | Mean (bps) | MAE (bps) | RMSE (bps) | n_below_own_2se | n_below_own_bonferroni | n_above_own_2se | worst_policy_idx | Worst (bps) | Worst z |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | v4 vs v4_own_OOS | 60 | +2.7 | 11.6 | 13.9 | 15 | 11 | 24 | 43 | -23.1 | -6.8 |

v4 contracts priced more than 2 SE below their own policy: 1, 7, 10, 16, 17, 22, 23, 28, 31, 37, 43, 50, 53, 56, 58. Bonferroni (|z| > 3.34): 1, 10, 16, 17, 22, 28, 31, 37, 43, 53, 58.

### PINO v4 dual certificates (current evaluation)

Current cohort: 3 of 60 evaluated contracts, chosen with the most underpriced contracts first, so not a representative sample (n_outer=32, n_oos=30,000, checkpoint sha256 9e7bd618bbdc).

| Eval index | PINO v4 | Policy OOS LB +/- SE | Dual UB +/- SE | 95% Interval | 95% Certified Gap (bps) | PINO Inside |
|---:|---:|---:|---:|---:|---:|:---:|
| 43 | 0.98680 | 0.98973 +/- 0.00040 | 0.99151 +/- 0.00096 | [0.98895, 0.99340] | 44.5 | No |
| 1 | 1.06391 | 1.06644 +/- 0.00045 | 1.06566 +/- 0.00096 | [1.06556, 1.06755] | 19.8 | No |
| 17 | 1.06393 | 1.06572 +/- 0.00048 | 1.06751 +/- 0.00074 | [1.06478, 1.06897] | 41.9 | No |

Mean UB - LB: +9.3 bps. Mean 95% gap: 35.4 bps over 3 contract(s). Intervals are pointwise and cover sampling error only.

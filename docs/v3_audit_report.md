# PinnSurance v3: independent audit report

- **Date:** 2026-12-29
- **Scope:** `fltorch 0.4.1` upgrade, extended v3 modules, figures, dashboard and result files
- **Method:** code reading, inference on the saved checkpoints, and eight short in-memory ratchet fits that were never saved. No code or result files were changed.

## Verdict: PASS WITH CAVEATS

The PDE operators, death-benefit terms and impulse rules are correct. The 2D, 4D and 5D plain-GMWB results hold up.

Do not publish these as they stand:

- the 4D ratchet price
- the claim that PINO v3 is an improvement
- the IFRS 17 showcase
- the calibrator's "2e-7 bps" as an accuracy figure

### Fix order

1. C5: delete the premium override and fix the cohort edges.
2. C2, then the C1 rerun.
3. Reword the PINO v3 and calibrator claims (C3, C4).
4. Correct Fig 8 and rebuild the dashboard.

## Critical

### C1. The 4D ratchet price of 1.13120 is biased high, and its policy is suboptimal

| 4D ratchet quantity | Value |
|---|---|
| Published model price | 1.13120 |
| Its own policy, 1M paths | 1.12365 ± 0.00026 (gap **+75.5 bps, 29 SE**) |
| 2D FD policy (ignores `v`, `r`) run in 4D | 1.12696 ± 0.00042 (400k paths), 1.12602 ± 0.00059 (200k paths) |

- **Not noise or time-stepping.** With 96 substeps per year the gap is 78.7 bps.
- **Split of the gap.** On identical paths the 2D FD policy beats the 4D PINN policy by about 29 bps. The model is therefore overpriced by at most roughly 45 bps relative to the best lower bound.
- **Most likely cause: too few collocation points.** `scripts/run_fltorch_benchmarks.py:244-261` gives about 2,816 rows for 5,617 parameters. More steps did not help, but a larger pool did:

| Refit (one run each) | Price | Gap to own policy |
|---|---:|---:|
| Published settings, rerun | 1.12999 | 48.5 bps |
| 100/50 steps, same pool, C2 fix | 1.13211 | 86.5 bps |
| 4096/4096/512 points, 40/20 steps | 1.12695 | **12.7 bps** |
| Same larger pool, with C2 fix | 1.12620 | 13.1 bps |

**Fix:** rerun with `n_pde=4096, n_term=4096, n_bc=512` and at least three seeds. Use at least 300k OOS paths and add the 2D FD policy as a second lower bound.

## Moderate

### C2. The ratchet LM trains on a different objective from the one it validates

- `src/pinnsurance/models/fl_ratchet_pinn.py:930, 948, 959, 964, 968, 984` divide each block by √n, but `fltorch` already takes the mean of each block (confirmed numerically).
- Boundary blocks are therefore over-weighted by about 24× relative to the PDE block.
- This is a real bug, but fixing it alone did **not** close the C1 gap. Switching to `scaling="identity"` made the gap worse (131 bps in 4D, 246 bps in 2D).

**Fix:** drop the √n in the LM closure and keep it in `_eval_metrics`.

### C3. PINO v3 is not measurably better than v2

Both versions were compared against identical LSM references.

| | v2 | v3 |
|---|---:|---:|
| RMSE (bps) | 43.9 | 43.0 |
| Mean signed error (bps) | +28.9 | +9.1 |
| Standard deviation of signed error (bps) | 33.9 | **43.1** |
| Mean PDE RMSE | 2.17e-3 | **2.62e-3** |
| Policies more than 2 SE **below** the LSM lower bound | 0 | **3** |

- The paired change in absolute error is −0.3 ± 6.3 bps. v3 wins on 12 of 20 policies and takes 43% longer to train.
- The lower bias is a downward shift, not better accuracy. Policies 8, 9 and 12 are now underpriced, at −2.1, −4.8 and −3.6 SE.
- LM lowered held-out loss by only 5–14% in the nine accepted periods. The best-step guard itself works correctly.

**Fix:** describe v3 as "statistically indistinguishable from v2", not as an improvement.

### C4. The calibrator ignores stochastic-rate variance

- `src/pinnsurance/calibration/market_calibrator.py:755-778` and `:972-1010` price Heston with deterministic yields, but `sim/paths.py` simulates the full hybrid model.
- The true hybrid implied vol is higher by 9–18 bps at 1Y, 27–36 bps at 3Y and **38–46 bps at 5Y**.
- The 2e-7 bps fit is a round trip: the same formula generates and fits the data.
- The "Hull-White" curve uses a constant `theta_r` (Vasicek), so it cannot fit an arbitrary yield curve.

**Fix:** add the bond-volatility and `rho_sr` variance terms, or document the limit.

### C5. The IFRS 17 showcase uses the wrong premium

`scripts/run_v3_modules.py:260` overrides the module's correct default (`w0 * notional`) with the guarantee base. BEL includes the account value, so the two are not comparable.

| Setup | Premium | BEL | RA | CSM | Loss | Profitable / onerous |
|---|---:|---:|---:|---:|---:|---|
| Current script | 79,908 | 100,236 | 11,682 | 0 | 32,010 | 0 / 9 |
| `w0 * notional` | 104,091 | 100,236 | 11,682 | 0 | 7,827 | 0 / 9 |
| Same, `ra_method="var"` | 104,091 | 100,236 | 3,858 | 266 | 269 | 5 / 4 |

**Cohort labels are also wrong for 375 of 1,000 policies.** The edges span 0.06–0.12 but `g` spans 0.05–0.15, and `src/pinnsurance/benchmarks/ifrs17.py:664-665` silently clips.

**Fix:**

- Delete line 260.
- Use cohort edges covering 0.05–0.15, or raise an error for values outside them.
- To demonstrate CSM release, use new business (`w0 = a0 = 1`) with fees above the fair fee. At the current random fees, new business is onerous before RA (BEL 101,333 vs premium 100,000).

### C6. The SR 11-7 FAIL is genuine, but it is local approximation error, not an operator bug

- The FD solver passes at the same 2D points (minimum gamma −2.4e-5), so the constraints are valid.
- **Gamma:** the worst 2D point is `w=0.362, a=0.147`, with PINN −0.185 against FD +0.050. The largest gamma violations are at low wealth, inside the domain rather than on its boundary.
- **Delta:** violations occur only at `w < 0.4`, where the true 2D delta is about 0.
- **`V_a`:** there are 87 violations in 2D, with a minimum of −0.015. At the worst of them the true value is 0.
- Overall 2D delta RMSE is 0.0016, while gamma RMSE is 0.047 (max error 0.75).

**Fix:** `src/pinnsurance/analysis/higher_greeks.py:602-616` ranks `worst_points` by PDE residual, so it never shows these points. Add a list of the worst violations per check, and keep the FAIL.

## Minor

- **Fig 8** (`src/pinnsurance/viz/plots_fltorch.py`):
  - `:360` says v1 / v2 / v3, but only v2 and v3 are plotted.
  - `:206` and `:582` say "PDE Residual Collapse" for reductions of 1.8×, 1.2× and 1.4×.
  - `:524-550` shows only +1083.3 bps, without the OOS figure.
  - The title implies FP64 throughout, but PINO residuals are FP32 with an FP64 solve.
- **Solver label:** `scripts/run_fltorch_benchmarks.py:8` and `:1080` say Woodbury, but the standard preset uses CG (`:232`).
- **Missing dependency:** `pyproject.toml` does not list `fltorch`. Pin `fltorch==0.4.1`.
- **Silent fallbacks:**
  - `_call_adapted` drops unknown arguments (`scripts/run_fltorch_benchmarks.py:355-361`).
  - `_sanitize_nonfinite` in `hedging/backtest.py` turns NaN Greeks into 0.
  - `models/pino.py:1367` swallows CUDA-graph errors.
  - The JSON writers turn NaN into `null`.
- **Overwrite risk:** `--mode quick` writes to `results/` by default and would replace the standard checkpoints.
- **Stale docs:** `docs/methodology.md:422` and `RUN_QUEUE.md:128-135` still list the 4D ratchet as future work.

## Empirical interpretation notes

Suggested caveats for the README and methodology:

- **2D price:** "Inception error is below the FD reference's own grid error (about 1.5 bps); surface error is 1.44 bps median and 24.4 bps max." Do not headline 0.21 bps.
- **2D dual bounds:** "The −12.9 bps point gap is −0.88 combined SE, consistent with sampling noise." Four fresh 600k-path seeds average 1.02194, below the 1.02238 upper bound.
- **Dual-gap width:** do not present 28.1 → 21.6 bps as better accuracy. About 5.3 of those 6.5 bps come from the point gap being more negative.
- **4D and 5D, 1M paths:** the 4D gap is +3.3 bps (1.2 SE). The 5D gap is +7.7 bps (2.8 SE), a small but detectable upward bias.
- **Ratchet option value:** report both +1083.3 bps (PINN, biased high) and +1010.8 bps (OOS, suboptimal policy). Best current evidence is roughly **+1035 to +1040 bps** as a lower-bound estimate, close to 2D FD's +1033 to +1036 bps.
- **Ratchet reproducibility:** the same seed and settings gave 1.12999 against the published 1.13120, so quote a multi-seed spread.
- **Ablation:**
  - It covers one seed, 25 steps and the final period only.
  - `lm_auto`, `lm_woodbury` and `modified_mlp` are the same result three times.
  - `lm_exact` also changes the network (521 parameters), so it is not a clean solver comparison.
  - `fourier_mlp` has the lowest training loss but a 978 bps median error, which is overfitting.
  - The production `modified_mlp` (34 bps) loses to plain `mlp` (10.5 bps) and `rwf_mlp` (9.7 bps).

## Verified clean checks

- **Covariance factor:** `0.5 * tr(A @ H)` is confirmed. Residuals match autograd to about 1e-15 in `fl_pde_ops`, `fl_qvi_pinn` and `fl_ratchet_pinn`, tested in 2D and 4D. `higher_greeks` agrees in RMS. `fltorch_ablation` was checked by reading only.
- **Death benefit:** no double-counting or omission. Each module's source convention is internally consistent.
- **PINO LM objective:** equals the Adam loss to float precision.
- **Impulse rules vs `FD2DRatchetSolver`:** median difference is at most 0.1 bps and mean at most 0.25 bps in all four modes.
- **Heston and HW1F:** the little-trap form, Lewis integral, bond and caplet formulas are correct. The fast quadrature matches adaptive quadrature to 1.3e-12.
- **IFRS 17:** non-offsetting is correct and CSM releases fully to zero. The identity holds by construction, so it is not independent evidence.
- **`analysis/sensitivity.py:390-445`:** the `has_side` / `accepts_factors` fix is correct.
- **Safety:** every `torch.load` uses `weights_only=True`. The JSON files contain no NaN or Inf, and their nulls are fields that were not computed or do not apply. No hardcoded results were found.
- **Tests:** all 97 tests in the eleven v3-related test files pass. One PINO test failed when the GPU was hidden and passed normally.

## Limits of this audit

- The 5D operator was checked by reading and the passing tests. The output of the separate autograd comparison was not seen.
- Isolated impulse-rule differences of up to 24 bps (ratchet) and 71 bps (ratchet GLWB) were not traced.
- No 4D GLWB has been trained or benchmarked, so that product is unverified in 4D.
- Each ratchet refit in C1 and C2 is a single run. The larger-pool result needs confirmation over several seeds.

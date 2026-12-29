# PinnSurance

**Physics-Informed Neural Networks (QVI-PINN) and Parametric Neural Operators (PINO) for High-Dimensional Variable Annuities with Guaranteed Minimum Withdrawal Benefits (GMWB)**

PinnSurance solves the discrete-withdrawal Hamilton–Jacobi–Bellman / Quasi-Variational Inequality (HJB–QVI) for GMWB contracts under **2D Black–Scholes**, **4D Heston + Hull–White** and **5D + CIR stochastic mortality**, and learns a **10D parametric pricing operator** over contract terms. Around the solvers it provides primal–dual bounds, dynamic hedging, ratchet and lifetime (GLWB) products, market calibration, SR 11-7 validation, IFRS 17 valuation and Solvency II stress testing.

> **Interactive dashboard:** open **[results/dashboard/pinnsurance_dashboard.html](results/dashboard/pinnsurance_dashboard.html)** in any browser. It is self-contained and works offline.

---

## Key Results (`--mode standard`, NVIDIA RTX 2080)

### Before and After

| Result | Before | After (v4) | Caveat |
|---|---:|---:|---|
| 2D surface error vs FD, median / max (bps) | 3.29 / 44.08 (v1) | **2.15 / 16.85** | One seed |
| Primal–dual 95% width, 2D / 4D / 5D (bps) | 28.1 / 86.2 / 109.1 (v2) | **15.1 / 20.8 / 20.1** | 4D and 5D network prices fall below their intervals |
| PINO RMSE on 20 unseen contracts (bps) | 42.3 (v2), 38.8 (v3) | **28.5** | Gain is significant vs v3, not vs v2 |
| PINO parameters per period | 286,561 (v2, v3) | **7,226** | 39.7× fewer |
| `10M` Solvency II valuations (s) | 1.293 (v2) | **0.216** | FP32 inference |
| 99.5% VaR / ES standard error | Plain MC, same budget | **5.06× / 9.04× smaller** | QMC + importance sampling |

### What Does Not Work Yet

- **The 5D network price is too low** by `19.7 bps` relative to its 95% lower limit; the 4D price misses by `0.2 bps`.
- **The 4D ratchet network price is biased high** and varies by seed: `1.13208 ± 0.00397` against a best lower bound of `1.12658 ± 0.00013`. On seed `2026` it lies above its dual interval.
- **All three LM models `FAIL` the strict SR 11-7 no-arbitrage check.**
- **PINO v3 is statistically indistinguishable from v2.** One of three PINO v4 dual certificates excludes the network price.
- **Most v4 results use one training seed.** Only the ratchet study uses three.

### Results Carried Over from v1/v2

- **Solvency II:** `500,000,000` streaming valuations in `67.96 s` cut the 99.5% VaR SCR bootstrap SE by `91.7%`. The 1-year forward BOF SCR is `$274,995` (`26.74%` of AUM).
- **Hedging:** self-financing 4D delta–vega–rho hedging reduces P&L std by `93.5%` vs the passive fund. Under `15 bps` costs, `24` rebalances per year is the best of the tested frequencies.
- **Products and behavior (2D FD / 4D LSM):** the annual ratchet adds `+1033.0 bps` to the plain GMWB. The dynamic lapse risk charge is `+78.1 bps`.

### Version Guide

| Version | What it adds | Metrics file |
|---|---|---|
| **v1** | Adam QVI-PINN in 2D / 4D / 5D | [results/metrics.json](results/metrics.json) |
| **v2** | Adam FiLM-PINO, nested-MC dual bounds, stress labs, 2D ratchet/GLWB | [results/metrics.json](results/metrics.json), [results/upgrades_metrics.json](results/upgrades_metrics.json) |
| **v3** | `fltorch` LM training, PINO LM polish, calibration, SR 11-7, IFRS 17 | [results/fltorch_metrics.json](results/fltorch_metrics.json) |
| **v4** | Audit fixes, Itô dual bounds, direct-LM PINO, 3-seed ratchet, second-order hedging, fair-fee frontier | [results/fltorch_metrics.json](results/fltorch_metrics.json), [results/v3_modules_metrics.json](results/v3_modules_metrics.json) |

---

## System Architecture

```mermaid
flowchart LR
    Specs["specs.py<br/>Contract, Market, Payoffs,<br/>Bounds & PINO Hypercube"]

    subgraph Solvers["Pricing, Control & Bounding Solvers"]
        FD["fd_2d.py & fd_2d_ratchet.py<br/>2D CN + Rannacher + PCHIP<br/>Plain GMWB, Ratchet & GLWB"]
        MC["lsm.py & nested_mc.py<br/>2D / 4D / 5D GPU Baselines<br/>Control-Randomized LSM & NMC"]
        PINN["qvi_pinn.py<br/>2D / 4D / 5D Put-Baseline<br/>Residual SiLU + CUDA Graphs"]
        PINO["pino.py & pino_v4.py<br/>10D FiLM-PINO v2/v3 (Adam, LM polish)<br/>& FLParametricPINO v4 (direct LM)"]
        FL["fl_qvi_pinn.py & fl_ratchet_pinn.py<br/>fltorch FP64 LM<br/>2D / 4D / 5D & Ratchet GMWB"]
        Dual["dual_bounds.py, ratchet_dual.py<br/>& pino_certificate.py<br/>Nested-MC & Ito Dual Bounds"]
    end

    subgraph Risk["Risk, Hedging & Actuarial Engines"]
        Hedge["backtest.py, stress_lab.py & second_order_hedge.py<br/>Self-Financing 2D/4D/5D/PINO Hedging,<br/>TC Frontier, No-Trade Bands & Gamma Leg"]
        S2["solvency2.py<br/>500M Streaming SCR, 1-Yr Forward BOF,<br/>Factor Attribution, Heatmap & QMC+IS"]
        Sens["sensitivity.py<br/>rho_vr Sweep, Age-65 Longevity Bridge<br/>& Behavioral Lapse Spectrum"]
        V3["Extended Modules<br/>market_calibrator.py, yield_curve_hw.py,<br/>higher_greeks.py (SR 11-7), ifrs17.py, fair_fee_surface.py,<br/>free_boundary.py & fltorch_ablation.py"]
    end

    subgraph Outputs["Publication Reports & Interactive UI"]
        Report["generate_report.py, plots.py,<br/>plots_extended.py & plots_fltorch.py (Fig 1-8, CSV, MD)"]
        Dash["dashboard.py<br/>Self-Contained Offline HTML5 Dashboard"]
    end

    Specs --> FD
    Specs --> MC
    Specs --> PINN
    Specs --> PINO
    Specs --> FL

    FD --> Dual
    PINN --> Dual
    PINO --> Dual
    FL --> Dual

    FD --> Hedge
    PINN --> Hedge
    PINO --> Hedge

    MC --> S2
    PINO --> S2

    FL --> V3
    PINO --> V3

    MC --> Sens
    PINN --> Sens

    FD --> Report
    MC --> Report
    PINN --> Report
    Dual --> Report
    Hedge --> Report
    S2 --> Report
    Sens --> Report
    FL --> Report
    V3 --> Report
    Report --> Dash
```

---

## Mathematical Problem Summary

All quantities are normalized by the initial premium / benefit base $A_0 = \$100$:

$$w = \frac{W}{A_0} \in [0, 4], \qquad a = \frac{A}{A_0} \in [0, 1], \qquad \tau = t_k - t \in [0, \Delta t],$$

with default contract maturity $T = 10$ years, $M = 10$ annual anniversaries ($\Delta t = 1$), guaranteed withdrawal $G = g\Delta t = 0.10$, management fee $\alpha = 1.5\%$, and excess/surrender penalty $\kappa = 10\%$.

- **Terminal & Anniversary Payoffs:**
  $$f(\gamma; G, \kappa) = \gamma - \kappa(\gamma - G)^+, \qquad S_{\text{surr}}(w, a) = w - \kappa(w - \min(G, a))^+, \qquad V(T^-, w, a, z) = \max\!\big(w,\, a - \kappa(a - G)^+\big).$$
- **Anniversary Impulse Operator $\mathcal{M}$ at $t_k < T$:**
  $$V(t_k^-, w, a, z) = \max\!\left(S_{\text{surr}}(w, a),\; \sup_{\gamma \in [0, a]} \Big\{ f(\gamma; G, \kappa) + V\big(t_k^+, (w - \gamma)^+, a - \gamma, z\big) \Big\}\right),$$
  subject to the exact exhausted-contract invariant $V(t_k^+, 0, 0, z) = 0$ and non-degenerate surrender guard $w > 10^{-6}$.
- **Inter-Anniversary Pricing PDEs ($\partial_\tau V = \mathcal{L} V$):**
  - **2D Black–Scholes:** $\mathcal{L}_{\text{BS}} V = \tfrac{1}{2}\sigma^2 w^2 V_{ww} + (r - \alpha) w V_w - (r + \lambda) V + \lambda w$.
  - **4D Heston + Hull–White ($z = (v, r)$):** adds variance diffusion $\tfrac{1}{2}\xi^2 v V_{vv}$, rate diffusion $\tfrac{1}{2}\sigma_r^2 V_{rr}$, mean-reversion drifts $\kappa_v(\theta_v - v) V_v + \kappa_r(\theta_r - r) V_r$, and mixed cross-partials ($\rho_{Sv}, \rho_{Sr}, \rho_{vr}$), with optional deterministic Gompertz hazard $\lambda(t; x_0) = 0.004\,e^{0.085(x_0 - 60 + t)}$.
  - **5D + CIR Stochastic Mortality ($z = (v, r, \mu)$):** sets $\lambda = \mu$ and adds $\tfrac{1}{2}\sigma_\mu^2 \mu V_{\mu\mu} + \kappa_\mu(\theta_\mu(t) - \mu) V_\mu$ with $\theta_\mu(t) = \bar{\mu}_0 e^{b t}$.
- **10D PINO Hypercube (v2, v3 and v4):** conditions the 4D Heston + Hull–White + Gompertz PDE and impulse operator on the 5D physical parameter vector
  $$\psi = (\alpha, g, \kappa, x_0, \rho_{Sv}) \in [0.005, 0.030] \times [0.05, 0.15] \times [0.05, 0.20] \times [55, 75] \times [-0.85, -0.30],$$
  FiLM-PINO v2 is trained with scrambled 10D Sobol QMC sampling (with face/kink warps), 2-pass Residual-based Adaptive Distribution (RAD) collocation refresh, and CUDA-graph-compatible Exponential Moving Average (EMA) weights with monotonic held-out selection.

Complete mathematical derivations—covering Period-$M$ put control variates, Brown–Smith–Sun dual penalties, FiLM-PINO v2 training, Article 101 1-year forward BOF accounting, telescoping Itô/Taylor hedging attribution, Ratchet/GLWB rules, and quantal-response behavioral lapse—are documented in [docs/methodology.md](docs/methodology.md). The v3/v4 methods (Itô dual penalty, direct-LM PINO, hybrid H1-HW calibration, fair-fee and boundary solvers) are covered in the same document.

---

## v1/v2 Core Empirical Results (`--mode standard`)

All core figures below are taken verbatim from [results/metrics.json](results/metrics.json) and [results/tables/summary.md](results/tables/summary.md).

### Stage 1: 2D Black–Scholes Exact FD Verification

| Metric / Model | Value (Norm) | Error vs FD (bps) | OOS Lower Bound ± SE |
|---|---:|---:|---:|
| `FD2DSolver` (Exact) | 1.02212 | 0.00 | 1.02378 ± 0.00143 |
| `BackwardQVIPINN-2D` | 1.02115 | 9.70 | 1.02315 ± 0.00146 |
| `ControlRandomizedLSM-2D` (value-iter reg.) | 1.02977 | 76.43 | 1.02157 ± 0.00136 |
| Static Guaranteed | 1.01447 | N/A | 1.01700 ± 0.00123 |

- **2D Surface Error over $(w, a) \in [0, 3] \times [0, 1]$ (`51 × 31` grid):** median **`3.29 bps`**, mean **`4.98 bps`**, max **`44.08 bps`**.
- **Runtime:** FD `0.50 s`, PINN-2D `51.2 s`, LSM-2D `0.84 s` (total stage `61.8 s`).

![Figure 1: 2D Black-Scholes Exact FD Verification](results/figures/fig1_2d_verification.png)

### Stage 2a & 2b: 4D Heston + Hull–White & 5D CIR Stochastic Mortality Scaling

- **4D → 2D Degenerate Limit Check:** 2D FD Ref = `1.02212`, 4D Degenerate LSM OOS = `1.01922 ± 0.00198` (diff `29.06 bps`).

| Stage | Model | Inception Price (Norm) | OOS Lower Bound ± SE | Train / Fit Time (s) |
|---|---|---:|---:|---:|
| Stage 2a (4D Heston+HW) | `BackwardQVIPINN-4D` | 1.02368 | 1.02489 ± 0.00111 | 104.3 |
| Stage 2a (4D Heston+HW) | `ControlRandomizedLSM-4D` | 1.03381 | 1.02706 ± 0.00120 | 1.7 |
| Stage 2a (4D Heston+HW) | Static Guaranteed | N/A | 1.01809 ± 0.00099 | N/A |
| Stage 2b (5D + CIR Mort.) | `BackwardQVIPINN-5D` | 1.02367 | 1.02041 ± 0.00114 | 111.2 |
| Stage 2b (5D + CIR Mort.) | `ControlRandomizedLSM-5D` | 1.03239 | 1.01830 ± 0.00123 | 2.2 |
| Stage 2b (5D + CIR Mort.) | Static Guaranteed | N/A | 1.01036 ± 0.00101 | N/A |

- **5D Mortality Monotonicity (`BackwardQVIPINN-5D` inception price):** $\mu_0 = 0.004 \to 1.02390$, $\mu_0 = 0.008 \to 1.02367$, $\mu_0 = 0.025 \to 1.02286$.

![Figure 2: 4D Heston+HW & 5D Stochastic-Mortality Scaling](results/figures/fig2_4d_5d_scaling.png)

### Baseline Dynamic Hedging Backtest (Strictly Self-Financing, Funded at $V_0$)

Discounted hedging P&L in bps of $A_0$ across `1,500` paths (`24` substeps/yr). Portfolios are funded at model inception value $V_0$ (day-one shortfall $V_0 - W_0$ is `221.2 bps` in 2D BS and `236.8 bps` in 4D Heston+HW). Both cash-only (`unhedged`) and passive fund replication (`separate_account`, $E_t = W_t$, $\Delta = 1$) baselines are reported.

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

![Figure 3: Self-Financing Dynamic Hedging P&L Distributions](results/figures/fig3_hedging_pnl.png)

### Stage 3: 10D Parameter-Conditioned FiLM-PINO v2 & Solvency II Baseline

- **FiLM-PINO v2 (Sobol QMC + 2-Pass RAD + CUDA-Graph EMA):** `229.9 s` training (`289.8 s` full Stage 3). Across `20` unseen LHS contracts vs 4D Control-Randomized LSM OOS:
  - Median abs error: **`30.56 bps`**
  - Mean abs error: **`36.42 bps`**
  - Mean signed error: **`+28.86 bps`**
  - Max abs error: **`99.51 bps`** (all 20 unseen contracts `< 100 bps`)

#### Fair-Fee Solver Demo ($V(0; \alpha^*) = 1.0$)

`Residual (bps)` verifies 25-step bisection convergence on FiLM-PINO v2 itself; the rightmost column provides an independent 2D Black–Scholes + Gompertz FD cross-check (`FD2DSolver`, `81 × 26 × 20`; recomputed on CPU, not stored in the metrics files) confirming identical economic ordering (fair fee increases with $g$ and decreases with age $x_0$).

| $g$ | Age $x_0$ | FiLM-PINO v2 Fair Fee $\alpha^*$ (bps) | $V(0; \alpha^*)$ | Bisection Residual (bps) | Independent 2D Gompertz FD $\alpha^*$ (bps) |
|---:|---:|---:|---:|---:|---:|
| 0.06 | 60.0 | 196.5 | 1.00000 | 0.00 | 182.7 |
| 0.08 | 65.0 | 208.8 | 1.00000 | 0.00 | 194.4 |
| 0.10 | 65.0 | 223.1 | 1.00000 | 0.00 | 210.9 |
| 0.12 | 65.0 | 239.2 | 1.00000 | 0.00 | 233.6 |
| 0.10 | 72.0 | 219.0 | 1.00000 | 0.00 | 206.9 |

#### Solvency II Baseline (`10,000` Policies × `1,000` Scenarios = `10,000,000` Valuations)

- **Stress Definition:** Instantaneous 1-year-calibrated shock at `t = 0` (unit-variance multivariate Student-$t$ copula, $\nu = 10$, matching Heston+HW correlation matrix).
- **Base Fund AUM ($W_0$):** `$1,030,849.94` | **Base Contract Value ($V_0$):** `$995,533.20` | **Base Net Guarantee Liability ($V_0 - W_0$):** `$-35,316.75`
- **99.5% VaR SCR (Net Liability Loss $\Delta(V - W)$):** **`$244,377.63`** (`23.71%` of AUM; `1,000`-scenario bootstrap SE `$34,495`, stabilized to `$3,278` at `50,000` scenarios below).
- **Tail Risk & Sanity Check:** 99.5% Expected Shortfall (CVaR) **`$312,065.53`** (`30.27%` of AUM), 99% ES **`$272,067.87`**, loss–equity shock correlation $\mathrm{corr}(\Delta(V - W), S_{\text{mult}}) = \mathbf{-0.955}$.
- **Base Portfolio Autodiff Greeks:** Notional Delta `$747,309.04`, $\text{Vega}_v$ `$128,413.95`, Rho `$-380,354.53`.

#### Wall-Clock Runtime & Speedup (Measured vs Extrapolated, Fair Batched LSM Nested MC)

| Engine | Mode | Timing Basis | Full Balance-Sheet Time (s) | Throughput (val/s) | Speedup vs Nested MC |
|---|---|---|---:|---:|---:|
| FiLM-PINO v2 GPU | Prices Only (`10M` val.) | **Measured** (all 10,000,000 valuations) | **1.293** | 7,733,143 | **111,271.0×** |
| FiLM-PINO v2 GPU | Streaming (`500M` val.) | **Measured** (all 500,000,000 valuations) | **67.96** | **7,356,871** | — |
| FiLM-PINO v2 GPU | Train + `10M` Prices | **Measured** (229.9 s train + 1.293 s eval) | 231.20 | 43,252 | **622.3×** |
| FiLM-PINO v2 GPU | Prices + Autodiff Greeks | **Extrapolated** from 500,000 measured valuations (0.393 s) | 7.864 | 1,271,593 | **18,296.7×** |
| Nested MC (LSM) | Prices Only (1,000 inner paths) | **Extrapolated** from 1,000 measured valuations (14.389 s) | 143,888.4 | 69.5 | 1.0× |

![Figure 4: FiLM-PINO v2 Generalization & Solvency II Stress Test](results/figures/fig4_pino_portfolio_solvency2.png)

---

## v2 Research & Institutional Upgrades (`scripts/run_upgrades.py`)

All upgrade figures below are taken verbatim from [results/upgrades_metrics.json](results/upgrades_metrics.json) and [results/tables/upgrades_summary.md](results/tables/upgrades_summary.md).

### 1. Brown–Smith–Sun Information-Relaxation Primal–Dual Bounds (Nested MC)

> These are the original v2 bounds. The v4 [Itô dual bounds](#2-itô-martingale-dual-bounds-vs-v2-nested-mc-bounds) are much tighter.

Using `dual_bounds.py` (`n_outer = 64`, `n_inner = 64` stratified-antithetic Brownian-bridge inner transitions, `51 × 21` PCHIP state grid, `24` substeps/yr; total elapsed **`20.1 s`**), we construct statistical upper bounds $\mathbb{E}[U_0] \ge V_0^*$ paired with independent OOS Monte Carlo lower bounds $\mathbb{E}[L_0] \le V_0^*$. Because `LB` and `UB` are independent unbiased estimators, a slightly negative point gap in 2D (`-7.59 bps`, within `0.5σ` of zero) reflects tight near-zero duality gap. Every v2 model estimate lies inside its 95% interval (`point_in_interval = True` in all four rows), but these intervals are wide. They cover sampling error only, not discretization error.

| Model / Dimension | OOS Lower Bound ± SE | Dual Upper Bound ± SE | Point Est. | Point Gap (UB − LB, bps) | 95% Certified CI | 95% CI Width (bps) |
|---|---:|---:|---:|---:|---|---:|
| 2D BS (`pinn_2d`) | 1.02315 ± 0.00146 | 1.02239 ± 0.00036 | 1.02115 | -7.59 ± 15.04 | `[1.02029, 1.02310]` | **28.1** |
| 2D FD Oracle (`FD2DSolver`) | 1.02315 ± 0.00146 | 1.02281 ± 0.00045 | 1.02211 | -3.42 ± 15.28 | `[1.02029, 1.02369]` | **34.0** |
| 4D Heston+HW (`pinn_4d`) | 1.02489 ± 0.00111 | 1.02744 ± 0.00199 | 1.02368 | +25.52 ± 22.76 | `[1.02271, 1.03134]` | **86.2** |
| 5D Mortality (`pinn_5d`) | 1.02041 ± 0.00114 | 1.02589 ± 0.00163 | 1.02367 | +54.77 ± 19.90 | `[1.01819, 1.02909]` | **109.1** |

### 2. Actuarial Product Ladder, Sensitivity Studies & Behavioral Lapse Spectrum

Stage elapsed: **`23.9 s`** (`fd_2d_ratchet.py` + `sensitivity.py`).

#### Product Ladder (2D Black–Scholes FD, `121 × 51 × 30`)

| Product Variant | Horizon & Rate | Optimal Price | Static Price | Optimal Control Value (bps) | Value vs Plain GMWB (bps) |
|---|---|---:|---:|---:|---:|
| Plain GMWB | 10y, $g = 10\%$ | 1.01997 | 1.00915 | +108.2 | 0.0 |
| Annual High-Water-Mark Ratchet GMWB (cap `2.0`) | 10y, $g = 10\%$ | 1.12327 | 1.08156 | +417.1 | **+1033.0** |
| GLWB Lifetime (pro-rata excess reduction) | 25y, $g = 5\%$ | 1.17966 | 1.17356 | +61.0 | — |
| GLWB Equal-Horizon (non-depleting base) | 10y, $g = 10\%$ | 1.43953 | 1.43953 | 0.0 | **+4195.7** |

#### Variance–Rate Correlation (`rho_vr`) & Age-65 Gompertz-vs-CIR Longevity Bridge (CRN LSM, `25k` reg / `40k` OOS)

| Study | Setting | OOS Optimal ± SE | Static Guaranteed ± SE | Optimal Gain (bps) | Notes |
|---|---|---:|---:|---:|---|
| `rho_vr` Sweep | $\rho_{vr} = -0.25$ | 1.02385 ± 0.00145 | 1.01773 ± 0.00119 | +61.2 | $\lambda_{\min}(\mathbf{R}) = 0.2980$ |
| `rho_vr` Sweep | $\rho_{vr} = 0.00$ | 1.02374 ± 0.00145 | 1.01757 ± 0.00120 | +61.7 | $\lambda_{\min}(\mathbf{R}) = 0.2720$ |
| `rho_vr` Sweep | $\rho_{vr} = +0.25$ | 1.02362 ± 0.00145 | 1.01742 ± 0.00120 | +62.0 | $\lambda_{\min}(\mathbf{R}) = 0.1769$ (`-2.3 bps` total span) |
| Longevity Bridge ($x_0 = 65$, $\mu_0 = 0.00612$) | 4D Det. Gompertz ($\sigma_\mu = 0$) | 1.02310 ± 0.00133 | 1.01337 ± 0.00116 | +97.4 | Deterministic baseline |
| Longevity Bridge ($x_0 = 65$, $\mu_0 = 0.00612$) | 5D CIR ($\sigma_\mu = 0.02$) | 1.02247 ± 0.00146 | 1.01405 ± 0.00117 | +84.2 | Feller satisfied; `+6.8 bps` static, `-6.4 bps` opt |
| Longevity Bridge ($x_0 = 65$, $\mu_0 = 0.00612$) | 5D CIR ($\sigma_\mu = 0.04$) | 1.02253 ± 0.00146 | 1.01406 ± 0.00117 | +84.8 | Feller satisfied; `+6.9 bps` static, `-5.7 bps` opt |

#### Behavioral Lapse Spectrum (4D Heston+HW, `30,000` CRN paths, logit temperature `0.02`)

| Policyholder Behavior Regime | Value ± SE | Hold (%) | Guaranteed (%) | Excess (%) | Surrender (%) |
|---|---:|---:|---:|---:|---:|
| `static_guaranteed` | 1.01687 ± 0.00138 | 0.0 | 100.0 | 0.0 | 0.0 |
| `naive_lapse` (surrender if $w > 1.5a$) | 1.00332 ± 0.00073 | 0.0 | 93.6 | 0.0 | 6.4 |
| `behavioral_logit` ($\tau_{\text{logit}} = 0.02$) | 0.98963 ± 0.00100 | 13.1 | 54.0 | 32.5 | 0.4 |
| `optimal_qvi` (100% rational) | 1.02467 ± 0.00158 | 38.1 | 51.7 | 10.2 | 0.0 |

- **Dynamic Lapse Risk Charge (Optimal QVI − Static Guaranteed):** **`+78.1 bps`** (`+78.05 bps`).
- **Rationality Premium vs Bounded-Rationality Logit:** **`+350.4 bps`** (`+350.42 bps`).

![Figure 5: Certified Primal-Dual Bounds, Actuarial Product Ladder & Behavioral Lapse Spectrum](results/figures/fig5_primal_dual_and_behavior.png)

### 3. Institutional Dynamic Hedging Stress Lab (`stress_lab.py`, elapsed `23.9 s`)

#### Rebalancing Frequency vs Transaction-Cost Efficiency Frontier (`800` CRN paths, 4D `pinn_dvr`)

Proportional transaction costs (`tc_eq = tc_bps`, `tc_bond = 0.5 × tc_eq`, `tc_vswap = 2.0 × tc_eq`) are charged on drifted position turnover. Under `TC = 15 bps`, **`24/yr` achieves the interior RMSE & CVaR95 optimum** (`176.8 bps` RMSE vs `199.9 bps` at `12/yr` and `191.4 bps` at `52/yr`):

| Rebalance Freq. | Mean Turnover | TC = 0 bps RMSE (bps) | TC = 5 bps RMSE (bps) | TC = 15 bps RMSE (bps) | TC = 15 bps Mean TC (bps) | TC = 15 bps CVaR 95% (bps) |
|---|---:|---:|---:|---:|---:|---:|
| `4 / yr` (Quarterly) | 3.99× | 283.2 | 283.5 | 288.2 | 56.0 | 715.1 |
| `12 / yr` (Monthly) | 5.88× | 171.0 | 176.5 | 199.9 | 82.0 | 530.0 |
| **`24 / yr` (Bi-Weekly)** | **7.81×** | **119.3** | **130.2** | **176.8** | **108.4** | **437.4** |
| `52 / yr` (Weekly) | 10.64× | 87.3 | 108.2 | 191.4 | 147.1 | 447.0 |

#### Model-Misspecification Stress Regimes (`800` paths, `24/yr`, base-trained PINN vs realized regimes)

Market-traded bond and variance-swap hedge instruments remain fair $\mathbb{Q}$-martingales under the realized dynamics while the hedger uses misspecified base-trained PINN Greeks and policy:

| Realized Market Regime | `pinn_delta` Std (bps) | `pinn_dvr` Mean (bps) | `pinn_dvr` Std (bps) | `pinn_dvr` RMSE (bps) | `pinn_dvr` CVaR 95% (bps) | `pinn_dvr` Std Red. vs Fund (%) |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 292.5 | -10.2 | 115.2 | 115.5 | 266.5 | **93.5** |
| `high_vol_of_vol` ($\xi=0.50, v_0=0.06$) | 375.2 | +17.0 | 154.7 | 155.5 | 313.0 | **92.0** |
| `crash_correlation` ($\rho_{Sv}=-0.88, v_0=0.08, \theta_v=0.06$) | 292.6 | -270.7 | 223.0 | 350.6 | 820.3 | **89.0** |
| `rate_volatility_shock` ($\sigma_r=0.030, r_0=0.01$) | 493.6 | -105.8 | 128.2 | 166.2 | 406.5 | **93.7** |

#### 5D Stochastic-Mortality Hedging & FiLM-PINO Multi-Policy Book Hedging

- **5D Cohort-Pooled Stochastic Mortality (`800` paths, `24/yr`, `pinn_5d`):** Mean terminal survival `89.59%`, mean $|\partial V / \partial \mu| = 0.0621$ (max `0.7372`). Even without a traded longevity swap, `pinn_dvr` eliminates `92.7%` of P&L std vs passive fund replication (`96.0%` vs cash).
- **FiLM-PINO Heterogeneous Portfolio (`20` contracts, `400` paths, `12/yr`, total notional `$2,000`, initial book value `$1,972.20` = `0.98610` norm):** A single batched FiLM-PINO queries all alive `(policy, path)` Greeks simultaneously, cutting book P&L std by `91.3%` vs fund (`96.3%` vs cash).

| Backtest Suite | Strategy | Mean (bps) | Std (bps) | RMSE (bps) | CVaR 95% (bps) | Std Red. vs Cash (%) | Std Red. vs Fund (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| 5D Stochastic Mortality | `unhedged` | -13.3 | 3075.1 | 3073.2 | 9475.2 | 0.0 | 0.0 |
| 5D Stochastic Mortality | `separate_account` | +76.2 | 1671.3 | 1672.0 | 3483.4 | 45.6 | 0.0 |
| 5D Stochastic Mortality | `pinn_delta` | +26.1 | 275.9 | 277.0 | 571.1 | 91.0 | 83.5 |
| 5D Stochastic Mortality | `pinn_dvr` | +24.6 | **121.9** | **124.2** | **250.7** | **96.0** | **92.7** |
| 20-Policy FiLM-PINO Book | `unhedged` | +120.9 | 2141.9 | 2142.6 | 5895.3 | 0.0 | 0.0 |
| 20-Policy FiLM-PINO Book | `separate_account` | +17.2 | 921.3 | 920.3 | 2389.7 | 57.0 | 0.0 |
| 20-Policy FiLM-PINO Book | `pino_delta` | +34.1 | 136.7 | 140.7 | 328.5 | 93.6 | 85.2 |
| 20-Policy FiLM-PINO Book | `pino_dvr` | +36.2 | **80.2** | **87.9** | **137.7** | **96.3** | **91.3** |

#### Exact Telescoping Itô/Taylor P&L Decomposition (`800` paths, `24/yr`, `TC = 5 bps`, 4D `pinn_dvr`)

| P&L Component | Mean (bps) | Std (bps) |
|---|---:|---:|
| Discrete Gamma–Theta | +6.60 | 123.04 |
| Vanna / Volga / Higher-Order | -11.31 | 36.88 |
| Anniversary Policy & Valuation Jump | -0.06 | 17.99 |
| Proportional Transaction Costs (`5 bps`) | -35.73 | 14.25 |
| **Total Discounted Hedging P&L** | **-40.51** | **120.84** |

- **Max Pathwise Conservation Error (`|reconstructed − total_pnl|`):** **`5.70e-11 bps`** (exact floating-point identity across all `800` paths).

![Figure 6: Dynamic Hedging Efficiency Frontier, Misspecification Regimes & Ito P&L Attribution](results/figures/fig6_hedging_frontier_and_attribution.png)

### 4. Solvency II 500M-Valuation Streaming SCR, 1-Yr Forward BOF & Risk Attribution

Stage elapsed: **`82.6 s`** (`solvency2.py`, using FiLM-PINO v2).

#### 500M-Valuation Streaming Convergence (`10,000` Policies × `50,000` Scenarios = `67.96 s`, `7,356,871 val/s`)

Scaling from `N = 500` to `N = 50,000` scenarios cuts the nonparametric bootstrap SE on 99.5% VaR SCR by **`91.7%`** (from `$39,658` down to `$3,278`, i.e., `1.35%` of SCR), locking in `SCR = $242,241.81` (`23.50%` of AUM), `99.5% ES = $290,443.69` (`28.18%` of AUM), and loss–equity correlation `-0.954`:

| Outer Scenarios $N_s$ | Total Valuations | 99.5% VaR SCR ($) | SCR (% AUM) | 99.5% ES ($) | Bootstrap SE ($) |
|---:|---:|---:|---:|---:|---:|
| 500 | 5,000,000 | 290,056 | 28.14% | 349,910 | **39,658** |
| 1,000 | 10,000,000 | 245,250 | 23.79% | 315,663 | 21,901 |
| 2,500 | 25,000,000 | 248,180 | 24.08% | 322,105 | 21,103 |
| 5,000 | 50,000,000 | 242,302 | 23.51% | 304,722 | 9,770 |
| 10,000 | 100,000,000 | 248,060 | 24.06% | 296,891 | 5,926 |
| 25,000 | 250,000,000 | 242,482 | 23.52% | 292,809 | 4,094 |
| **50,000** | **500,000,000** | **242,242** | **23.50%** | **290,444** | **3,278** |

#### Article 101 1-Year Forward-Evolved BOF (`10,000` Policies × `1,000` Scenarios, `40M` valuations in `8.01 s`)

Evolves each contract across `[0, 1]` under 4D Heston+HW paths with fee decay $e^{-\alpha}$, exact 1-year Gompertz survival, ageing $x_0 \to x_0 + 1$, and optimal Period-2 impulse control (`kinks` mode):

- **Base Fund AUM:** `$1,028,287.05` | **Base Contract Value:** `$993,250.36` | **Base Net Liability:** `$-35,036.69`
- **1-Yr Forward BOF 99.5% VaR SCR:** **`$274,995.40`** (**`26.74%`** of AUM, bootstrap SE `$22,718`)
- **99.5% ES (CVaR):** **`$325,888.46`** (`31.69%` of AUM) | **99% ES:** `$291,325.25` | **Loss–Equity Corr:** `-0.958`
- **Endogenous $t = 1$ Policyholder Regimes:** `20.97%` Hold, `62.58%` Guaranteed, `5.40%` Excess, `11.05%` Surrender (mean continuing withdrawal rate `13.46%` of $a_0$).

#### Risk-Factor Attribution & Diversification (`10,000` Policies × `1,000` Scenarios in `5.57 s`)

| Risk Driver | Standalone 99.5% VaR SCR ($) | % of Base AUM (`$1,028,795`) |
|---|---:|---:|
| Equity Only ($S_{\text{mult}}$) | 219,455.99 | 21.33% |
| Volatility Only ($v$) | 14,415.90 | 1.40% |
| Interest Rates Only ($r$) | 18,200.38 | 1.77% |
| Longevity (Age Shift `-3 yrs`) | -106.78 (`-$107`) | -0.01% |
| **Sum of Market Standalone SCRs** | **252,072.27** | **24.50%** |
| **Combined Correlated SCR** | **236,765.02** | **23.01%** |
| **Market Diversification Benefit** | **15,307.25** | **6.07%** of standalone sum |

> **Economic Note on Longevity Sign (`-$107` / `-0.01%` AUM):** Because this heterogeneous book has a negative base net guarantee liability (`-$35,197`, i.e., `-$35.2k` net OTM, where the present value of management fee revenue $\alpha W$ slightly exceeds embedded guarantee option value in aggregate), shifting policyholders 3 years younger reduces early death terminations that forfeit future management fees. Consequently, longer survival marginally increases net fee income slightly faster than guarantee cost at $t = 0$ (whereas on deeply ITM cohorts, longevity stress increases liability).

![Figure 7: Solvency II 500M Convergence, 1-Yr Forward BOF, Risk Attribution & Cohort Tail Risk Heatmap](results/figures/fig7_solvency2_deep_dive.png)

---

## v3 → v4 `fltorch` Second-Order LM Results (`scripts/run_fltorch_benchmarks.py`)

v3 introduced a second training route built on `fltorch 0.4.1`: forward-mode PDE operators with damped Gauss–Newton / Levenberg–Marquardt (LM) optimization in FP64. v4 re-ran all of it on CUDA with new settings, and added a directly trained parametric operator, Itô dual bounds and a three-seed ratchet study. Numbers come from [results/fltorch_metrics.json](results/fltorch_metrics.json) (summary: [results/tables/fltorch_summary.md](results/tables/fltorch_summary.md)). Figures marked *audit* come from the [v3 audit report](docs/v3_audit_report.md) and describe the superseded pre-v4 run. **Everything here is single-seed (`2026`) except the ratchet study (§4).**

### 1. Adam vs `fltorch` FP64 LM QVI-PINN in 2D, 4D and 5D

The v4 configuration is `rwf_mlp + silu + scaling="identity" + w_no_arb=0.0 + refine_steps=6`, with a cross-fitted martingale control variate (CV) on the out-of-sample (OOS) lower bound.

| Dimension | Solver | Inception Price | OOS LB ± SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| 2D BS | Adam QVI-PINN (v1) | 1.02115 | 1.02315 ± 0.00146 | 9.71e-04 | 1.47e-03 | 51.2 |
| 2D BS | `fltorch` FP64 LM (v4) | 1.02205 | 1.02216 ± 0.00025 | 7.46e-04 | 1.22e-03 | 84.1 |
| 4D Heston+HW | Adam QVI-PINN (v1) | 1.02368 | 1.02489 ± 0.00111 | 2.35e-03 | 3.20e-03 | 104.3 |
| 4D Heston+HW | `fltorch` FP64 LM (v4) | 1.02577 | 1.02642 ± 0.00032 | 2.05e-03 | 3.20e-03 | 117.5 |
| 5D Mortality | Adam QVI-PINN (v1) | 1.02367 | 1.02041 ± 0.00114 | 3.27e-03 | 4.65e-03 | 111.2 |
| 5D Mortality | `fltorch` FP64 LM (v4) | 1.02129 | 1.02386 ± 0.00031 | 2.50e-03 | 3.36e-03 | 119.8 |

2D error against the FD reference:

| Metric (bps) | Adam (v1) | `fltorch` LM (v4) |
|---|---:|---:|
| Inception error | 9.70 | 0.69 |
| Surface median | 3.29 | 2.15 |
| Surface mean | 4.98 | 2.93 |
| Surface max | 44.08 | 16.85 |

Effect of the control variate on the LM policies' lower bounds (`60,000` paths each):

| Dimension | Raw OOS ± SE | CV-OOS ± SE | Variance Reduction |
|---|---:|---:|---:|
| 2D BS | 1.02362 ± 0.00141 | 1.02216 ± 0.00025 | **31.4×** |
| 4D Heston+HW | 1.02605 ± 0.00116 | 1.02642 ± 0.00032 | **12.8×** |
| 5D Mortality | 1.02268 ± 0.00110 | 1.02386 ± 0.00031 | **12.9×** |

- **2D accuracy:** the inception error is below the FD reference's own grid error (about `1.5 bps`, *audit*), so it shows agreement to within that error, not that the PINN beats FD. The audited v3 run had a lower surface median (`1.44 bps`) but a higher max (`24.4 bps`).
- **PDE residuals improve only modestly:** the mean PDE RMSE is `1.3×` / `1.1×` / `1.3×` lower in 2D / 4D / 5D. The 4D max is essentially unchanged.
- **The smaller standard errors come from the control variate, not from a better policy.** The Adam lower bounds use no control variate.
- **Not a pure optimizer comparison:** the LM runs also use smaller networks (`48 × 3` in 2D and `64 × 3` in 4D/5D, vs `128 × 4` for Adam), FP64 and different collocation sets. LM also took longer to train in all three dimensions.

### 2. Itô Martingale Dual Bounds vs v2 Nested-MC Bounds

v4 replaces the nested-MC penalty with a discrete Itô integral of the model's Greeks (`dual_fl`, `n_outer=256`, `n_inner=0`). Its increments have an exact conditional mean of zero, so no inner simulation is needed.

| Dimension | OOS LB ± SE | Dual UB ± SE | LM Price | 95% Interval | v2 Nested-MC Width (bps) | v4 Itô Width (bps) | LM Price Inside |
|---|---:|---:|---:|---|---:|---:|:---:|
| 2D BS | 1.02216 ± 0.00025 | 1.02299 ± 0.00009 | 1.02205 | `[1.02167, 1.02317]` | 28.1 | **15.1** | Yes |
| 4D Heston+HW | 1.02642 ± 0.00032 | 1.02750 ± 0.00019 | 1.02577 | `[1.02579, 1.02787]` | 86.2 | **20.8** | **No** |
| 5D Mortality | 1.02386 ± 0.00031 | 1.02485 ± 0.00022 | 1.02129 | `[1.02326, 1.02527]` | 109.1 | **20.1** | **No** |

- **The 4D and 5D LM prices fall outside their own intervals.** The 4D price is `0.2 bps` below `lb_95`, a marginal miss. The 5D price is **`19.7 bps`** below `lb_95`, so it is clearly too low. Use the interval, not the network's inception price, as the 4D/5D result.
- **LM is not uniformly better than Adam at inception.** The 5D Adam price (`1.02367`) lies inside the new 5D interval, while the LM price does not. The 2D and 4D Adam prices lie outside the new intervals.
- **What narrowed the intervals:** both sides changed. The control variate shrinks the lower-bound error, and the Itô penalty shrinks the upper-bound error. The models and `n_outer` (`64` in v2) also differ.
- **What the intervals cover:** sampling error only. They do not cover time-stepping, state-grid interpolation or control-grid error, so "certified" is conditional on that discretization.

### 3. Parametric PINO: v2 (Adam) vs v3 (LM Polish) vs v4 (Direct LM)

- **v3** adds a matrix-free Krylov-CG LM polish to the v2 FiLM network. It was accepted in `9/10` periods.
- **v4 (`FLParametricPINO`)** drops FiLM for a plain `56 × 3` network per period (`rwf_mlp + silu + linear` baseline) trained by LM from the start. Each period has more residual rows than parameters (overdetermined), so the step is solved by a direct Cholesky factorization. An on-policy polish follows and was accepted in `10/10` periods.

All three are scored on the same 20 unseen Latin Hypercube contracts against a new, tighter CV-LSM reference (`30k` regression / `50k` CV-OOS paths). Stage 3 above uses the older, noisier LSM reference, so its v2 errors differ.

| Metric | FiLM-PINO v2 (Adam) | FiLM-PINO v3 (LM polish) | `FLParametricPINO` v4 |
|---|---:|---:|---:|
| RMSE (bps) | 42.3 | 38.8 | 28.5 |
| Median abs error (bps) | 41.9 | 29.4 | 24.7 |
| Mean abs error (bps) | 35.2 | 34.7 | 25.2 |
| Mean signed error (bps) | +31.9 | +12.1 | +24.1 |
| Std of signed error (bps) | 28.5 | 37.8 | 15.5 |
| Max abs error (bps) | 67.9 | 75.7 | 46.0 |
| Contracts > 2 SE below the LSM lower bound | 3 | 5 | 1 |
| Trainable parameters per period | 286,561 | 286,561 | **7,226** (39.7× fewer) |
| Train time (s) | 229.9 | 328.4 | 260.6 |

Parameter counts are read from the saved checkpoints; they are not in the JSON.

| Paired change in absolute error | Mean ± SE (bps) | Wins | Reading |
|---|---:|:---:|---|
| v4 vs v3 | **-9.5 ± 3.8** | 14/20 | v4 better, `2.5σ` |
| v4 vs v2 | **-10.0 ± 5.1** | 14/20 | Not significant at 95%, `1.96σ` |
| v3 vs v2 | **-0.4 ± 7.1** | 12/20 | **Statistically indistinguishable** |

- **Be careful with the ranking.** This is one training seed and 20 contracts, with no correction for multiple comparisons. v4 has the lowest RMSE and spread, but only its gain over v3 clears two standard errors.
- **The LSM reference is itself a loose lower bound.** v4's own policy earns more than LSM on `20/20` contracts, by `20.6 bps` on average. Most of v4's `+24.1 bps` bias is therefore LSM suboptimality: v4 prices sit only `3.5 bps` above their own policy value on average.
- **The polish trades one error for another.** It lowers the loss in every period, but the PDE RMSE rose in `7` of 10 periods while the terminal error fell. The stored mean PDE RMSE (`2.49e-03`) was measured before the polish.

#### PINO v4 Dual Certificates (`n = 3`)

| Policy | PINO v4 | Policy OOS LB ± SE | Dual UB ± SE | 95% Interval | Width (bps) | PINO Inside |
|---:|---:|---:|---:|---|---:|:---:|
| 0 | 1.00567 | 1.00375 ± 0.00039 | 1.00515 ± 0.00064 | `[1.00299, 1.00640]` | 34.1 | Yes |
| 1 | 1.00950 | 1.01051 ± 0.00041 | 1.01087 ± 0.00036 | `[1.00971, 1.01158]` | 18.7 | **No** |
| 2 | 1.03470 | 1.03355 ± 0.00043 | 1.03642 ± 0.00045 | `[1.03270, 1.03729]` | 45.9 | Yes |

Mean width is `32.9 bps`. Policy 1 is priced `2.1 bps` below its interval. Three contracts are a spot check, not a certificate for the whole parameter range, and the intervals are pointwise.

#### Solvency II: `10M`-Valuation Throughput and QMC + Importance Sampling

Same `10,000`-policy × `1,000`-scenario stress as Stage 3. v4 trains in FP64 and is cast to FP32 for pricing (`fast_fp32`).

| Model | Time (s) | Throughput (val/s) | 99.5% VaR SCR ($) | 99.5% ES ($) | Bootstrap SE ($) |
|---|---:|---:|---:|---:|---:|
| FiLM-PINO v2 | 1.293 | 7,733,143 | 244,378 | 312,066 | 34,495 |
| FiLM-PINO v3 | 1.312 | 7,623,647 | 241,658 | 308,836 | 34,247 |
| `FLParametricPINO` v4 | 0.216 | 46,218,752 | 244,102 | 311,916 | 34,656 |

v4 is `6.0×` faster than v2 and gives almost the same SCR. With only `1,000` scenarios the sampling error is large, which the scrambled-Sobol + importance-sampling estimator addresses (`8,192` scenarios in `8` scrambles, `81,920,000` valuations in `3.07 s`):

| Measure | QMC + IS Estimate ($) | SE ($) | Plain MC SE, Same Budget ($) | SE Reduction |
|---|---:|---:|---:|---:|
| 99.5% VaR SCR | 241,291 | 1,639 | 8,289 | **5.06×** |
| 99.5% ES | 289,066 | 1,106 | 10,005 | **9.04×** |

The SE is estimated from only `8` scrambles, and the plain-MC SE is an analytic estimate, not a separate run. The effective sample size is `272` (`3.3%`), which is expected when sampling is aimed at the tail. The VaR agrees with the v2 `500M`-valuation result (`$242,242`) within one SE.

### 4. 4D Heston + Hull–White High-Water-Mark Ratchet GMWB (3 Seeds)

Training seeds `2026`, `2027` and `2028`; `300,000` CV-OOS paths per seed (`900,000` combined); Gompertz mortality with $x_0 = 65$; ratchet cap `2.0`; `4096/4096/512` collocation points. "±" is the standard deviation across seeds for prices, and the combined Monte Carlo SE for OOS bounds.

| Model | Inception Price | OOS LB ± SE | Note |
|---|---:|---:|---|
| 2D BS Plain (FD) | 1.01997 | N/A | Deterministic |
| 2D BS Ratchet (FD) | 1.12327 | N/A | Ratchet option `+1033.0 bps` |
| 2D BS Ratchet (`fltorch` LM) | 1.12409 ± 0.00480 | N/A | Mean abs. error vs FD `36.6 bps` |
| 4D Heston+HW Plain (`fltorch` LM) | 1.02451 ± 0.00051 | 1.02362 ± 0.00008 | No step-up |
| 4D Heston+HW Ratchet (`fltorch` LM) | 1.13208 ± 0.00397 | 1.12362 ± 0.00013 | Own policy |
| 4D Heston+HW Ratchet, 2D FD policy | N/A | **1.12658 ± 0.00013** | Second lower bound; ignores $v$ and $r$ |

| Seed | 2D Error vs FD (bps) | 4D PINN Price | Own-Policy OOS | 2D-FD-Policy OOS | PINN − Own (bps) | PINN − FD Policy (bps) | Option Value: PINN / Own / FD Policy (bps) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026 | 14.2 | 1.13557 | 1.12306 ± 0.00023 | 1.12665 ± 0.00023 | +125.1 | +89.2 | +1108.0 / +993.4 / +1029.3 |
| 2027 | 52.9 | 1.12776 | 1.12417 ± 0.00023 | 1.12663 ± 0.00023 | +35.9 | +11.3 | +1029.3 / +1009.2 / +1033.8 |
| 2028 | 42.6 | 1.13292 | 1.12362 ± 0.00023 | 1.12647 ± 0.00023 | +93.0 | +64.5 | +1090.0 / +997.3 / +1025.8 |
| **Mean ± std** | 36.6 ± 20.0 | 1.13208 ± 0.00397 | 1.12362 ± 0.00055 | 1.12658 ± 0.00010 | +84.7 ± 45.2 | +55.0 ± 39.9 | +1075.8 ± 41.2 / +1000.0 ± 8.2 / +1029.6 ± 4.0 |

Itô dual bracket for the 4D ratchet (seed `2026`, `n_outer=128`):

| Own-Policy OOS LB ± SE | Dual UB ± SE | PINN | 95% Interval | Width (bps) | PINN Inside |
|---:|---:|---:|---|---:|:---:|
| 1.12306 ± 0.00023 | 1.13302 ± 0.00100 | 1.13557 | `[1.12261, 1.13498]` | **123.7** | **No** |

- **The 4D ratchet network price is biased high; do not use it as the price.** It exceeds the better lower bound on every seed, and on seed `2026` it lies `5.9 bps` above the 95% dual upper limit (`1.13498`).
- **The bias found by the audit (C1) is not fixed.** The audit's single larger-pool refit had a gap of only `12.7 bps` to its own policy. Three seeds give `+84.7 ± 45.2 bps`, so that result did not replicate.
- **The learned policy is suboptimal.** The simpler 2D FD policy earns `29.7 bps` more on average.
- **Best current estimate of the ratchet option:** about `+1030 bps` from the 2D FD policy. It is stable across seeds and close to the 2D FD value. It is a difference of two lower bounds, so it is not itself a bound.
- **Low-wealth error remains.** On the saved $t = 0$, $a = 1$ slices the ratchet surface falls below the plain surface at some points with $w \le 0.55$, by up to `44.6 bps`. A ratchet cannot be worth less than the plain contract, so this is approximation error.

![fltorch Second-Order LM Breakthrough](results/figures/fig8_fltorch_breakthrough.png)

*Figure 8: 2D accuracy, PDE residuals, PINO v2/v3/v4 errors and the 4D ratchet. Read it with the caveats above. In particular, panel (a)'s inception bar is below the FD grid error, and panel (d) shows the biased seed-`2026` price.*

---

## Extended Modules (`scripts/run_v3_modules.py`)

Numbers come from [results/v3_modules_metrics.json](results/v3_modules_metrics.json) (full tables: [results/tables/v3_modules_summary.md](results/tables/v3_modules_summary.md)). Total runtime was `55.5 s` on the RTX 2080, seed `2026`.

### 1. Heston + Hull–White Calibration with Stochastic-Rate Variance (C4)

The equity leg now uses the hybrid H1-HW approximation, which includes the stochastic-rate variance that the audit found missing. The test data are 5 × 7 synthetic implied vols with `2 bps` of noise.

| IV RMSE (bps) | IV Max Error (bps) | Feller Ratio | Min Correlation Eigenvalue | Runtime (s) |
|---:|---:|---:|---:|---:|
| 1.653 | 3.629 | 1.7925 | 0.2701 | 2.01 |

| Parameter | `v0` | `kappa_v` | `theta_v` | `xi` | `rho_sv` |
|---|---:|---:|---:|---:|---:|
| True | 0.04000 | 2.00000 | 0.04000 | 0.30000 | -0.70000 |
| Calibrated | 0.03999 | 2.00083 | 0.04000 | 0.29884 | -0.70197 |

Parity against a full Heston + HW1F simulation (`60,000` antithetic paths, `24` substeps/yr, at-the-money, implied vols in bps). "Uplift" is the vol added by stochastic rates.

| Maturity (yr) | Pure Heston IV | Hybrid IV | MC IV ± SE | Hybrid − MC | Formula Uplift | MC Uplift ± SE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1955.8 | 1968.9 | 1978.1 ± 7.6 | -9.2 | 13.1 | 12.6 ± 0.4 |
| 3 | 1976.3 | 2007.9 | 2000.0 ± 7.5 | +7.9 | 31.7 | 30.4 ± 1.0 |
| 5 | 1990.5 | 2033.3 | 2027.8 ± 7.1 | +5.5 | 42.9 | 42.2 ± 1.2 |

- **Parity holds within sampling error:** every Hybrid − MC difference is below `1.3` SE. The check covers one parameter set and one strike.
- **The parameter fit is a round trip.** The same formula generates and fits the quotes, so it measures noise and identifiability, not market accuracy.
- **Constant `theta_r`.** This calibrator's rate curve is Vasicek and cannot fit an arbitrary yield curve. The next module can.

### 2. Brigo–Mercurio `TimeDependentHW1F` Yield-Curve Fit

| Quantity | Value |
|---|---:|
| Curve nodes | 12 synthetic zero rates, 0 to 30 years |
| Max discount-factor error | `0.00e+00` (tolerance `1e-13`) |
| Caplet RMSE vs 18 noisy quotes | 0.0694 bps |
| Caplet RMSE vs noise-free prices | 0.0036 bps |
| `kappa_r` fitted / true | 0.11986 / 0.12000 |
| `sigma_r` fitted / true | 0.01100 / 0.01100 |
| Effective constant `theta_r`, 5-year horizon | 5.4959% |
| Effective constant `theta_r`, 10-year horizon | 4.1574% |
| Constant-`theta_r` zero-rate error at 10 years | 0.0 bps |
| Constant-`theta_r` zero-rate error, worst maturity | **57.5 bps** |

- **Exact curve reproduction holds by construction.** It checks the implementation, not predictive accuracy.
- **The 4D solvers still use a constant `theta_r`.** Projecting the curve onto one number matches the 10-year rate but misses other maturities by up to `57.5 bps`.

### 3. SR 11-7 PDE Validation & Hessian Cross-Greeks: All Three Models `FAIL`

Each LM model is checked at `512` interior points at $t = 0.5$. The check requires $V \ge 0$, and `delta`, `gamma` and $V_a \ge -10^{-3}$, at **every** point.

| Dimension | Basic Bounds | RMS Residual | Max Abs Residual | Points OK: `delta` / `gamma` / `V_a` |
|---|:---:|---:|---:|---:|
| 2D BS | **`FAIL`** | 4.336e-04 | 2.212e-03 | 98.8% / 89.5% / 79.1% |
| 4D Heston+HW | **`FAIL`** | 7.754e-04 | 3.812e-03 | 98.4% / 96.7% / 85.7% |
| 5D Mortality | **`FAIL`** | 1.265e-03 | 8.861e-03 | 100.0% / 96.7% / 89.1% |

Worst violations: minimum value, number of violating points, and location $(w, a)$ of the minimum.

| Dimension | `delta` | `gamma` | `V_a` |
|---|---|---|---|
| 2D BS | -1.5535e-03 (6 pts) at (0.264, 0.800) | -5.9430e-02 (54 pts) at (0.228, 0.551) | -9.6916e-03 (107 pts) at (2.609, 0.267) |
| 4D Heston+HW | -7.1763e-03 (8 pts) at (0.398, 0.730) | -9.5963e-02 (17 pts) at (0.362, 0.815) | -1.2758e-02 (73 pts) at (1.448, 0.261) |
| 5D Mortality | 1.5874e-03 (0 pts) at (0.223, 0.672) | -9.4065e-02 (17 pts) at (0.342, 0.714) | -6.8822e-03 (56 pts) at (3.795, 0.309) |

- **The `FAIL` is genuine and is kept.** The 5D model has no `delta` violations but fails on `gamma` and `V_a`.
- **It is not an operator bug.** The 2D FD solver passed at the audit's 2D points (*audit*), so the constraints are valid and the error is local approximation error in the networks. Small PDE residuals do not guarantee arbitrage-free Greeks.
- v4 trains with `w_no_arb=0.0`, so nothing in the loss penalizes these violations.

Full-Hessian Greeks at $w = a = 1$, $t = 0.5$ (normalized units):

| Dimension | `value` | `delta` | `gamma` | `cross_wa` | `vega_v` | `vanna` | `volga` | `rho` | `cross_wr` | `cross_vr` | `mort_sens` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2D BS | 1.0235 | 0.5523 | 0.9891 | -1.0070 | — | — | — | — | — | — | — |
| 4D Heston+HW | 1.0275 | 0.5826 | 0.9239 | -0.9277 | 0.2175 | -0.1550 | -0.3835 | -0.7022 | 1.0033 | 0.2802 | — |
| 5D Mortality | 1.0230 | 0.5987 | 0.9367 | -0.9228 | 0.2250 | -0.1584 | -0.3436 | -0.6296 | 0.9006 | 0.1534 | -0.0186 |

### 4. IFRS 17 Variable Fee Approach (C5)

`1,000` synthetic policies and `500` scenarios, valued with PINO v4 and a 75% VaR risk adjustment. The in-force book is the audit's portfolio with the corrected premium and cohort edges. The new-business cohort has $w_0 = a_0 = 1$ and a `5%` front-end load.

| Component | In-Force Book | New Business, 5% Load | Same New Business, No Load |
|---|---:|---:|---:|
| Premium | 104,090.96 | 105,000.00 | 100,000.00 |
| Best Estimate Liability (BEL) | 100,151.05 | 96,483.81 | 96,483.81 |
| Risk Adjustment (RA) | 3,860.46 | 6,961.09 | 6,961.09 |
| **Contractual Service Margin (CSM)** | 401.47 | 1,555.10 | 0.00 |
| **Loss component** | 322.02 | 0.00 | 3,444.90 |
| Profitable / onerous groups | 5 / 4 | 6 / 0 | 0 / 6 |
| Identity residual | `0.000e+00` | `0.000e+00` | not stored |
| Closing CSM, year 10 | 0.00 | 0.00 | not stored |

- **The new business is profitable only because of the load.** Without it, the fee margin of `3,516.19` does not cover the RA of `6,961.09`, and every group is onerous. Acquisition costs are not modelled, so the CSM is before commission.
- **The zero identity residual holds by construction.** `BEL + RA + CSM − Loss = Premium` is how CSM and loss are defined.
- **The in-force CSM is close to model noise.** It is about `39 bps` of premium, similar to PINO v4's `25.2 bps` mean pricing error, so do not rely on individual group classifications.
- **The result depends on the RA method.** The cost-of-capital RA would be `11,779.34` (in-force) and `18,293.28` (new business).

### 5. `fltorch` 2D Architecture & Solver Ablation (`11/11 ok`)

Errors are against `FD2DSolver` on the final contract period (`1,769` grid points) after 25 LM steps. By median error the best run is **`rwf_mlp`**; the fastest per step is **`lm_exact`**.

| Run | Architecture | Params | Time (s) | ms/step | Final Loss | Median (bps) | Mean (bps) | Max (bps) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rwf_mlp` | RWF MLP | 2,370 | 1.054 | 42.2 | 2.59e-05 | 9.7 | 15.9 | 186.4 |
| `mlp` | MLP | 2,273 | 1.357 | 54.3 | 3.34e-05 | 10.5 | 17.2 | 195.6 |
| `lm_exact` | MLP | 521 | 0.658 | 26.3 | 7.83e-05 | 21.4 | 33.9 | 284.2 |
| `modified_mlp` | Modified MLP | 2,529 | 1.344 | 53.8 | 1.88e-04 | 34.0 | 53.0 | 370.5 |
| `lm_auto` | Modified MLP | 2,529 | 1.348 | 53.9 | 1.88e-04 | 34.0 | 53.0 | 370.5 |
| `lm_woodbury` | Modified MLP | 2,529 | 1.347 | 53.9 | 1.88e-04 | 34.0 | 53.0 | 370.5 |
| `lm_geodesic` | Modified MLP | 2,529 | 2.328 | 93.1 | 2.39e-04 | 40.0 | 62.9 | 424.8 |
| `lm_cg_nystrom` | Modified MLP | 2,529 | 4.608 | 184.3 | 4.11e-04 | 45.1 | 80.7 | 548.9 |
| `lm_cg_kfac` | Modified MLP | 2,529 | 5.996 | 239.8 | 5.10e-04 | 83.9 | 124.9 | 646.3 |
| `lm_ntk_balance` | Modified MLP | 2,529 | 1.497 | 59.9 | 1.53e-03 | 177.1 | 240.1 | 1106.1 |
| `fourier_mlp` | Fourier MLP | 3,201 | 0.945 | 37.8 | 1.13e-05 | 977.8 | 2141.2 | 15125.7 |

- **Limited scope:** one seed, 25 steps, final period only. `rwf_mlp` is the v4 production choice, but its lead over plain `mlp` is under `1 bps` in the median.
- **Nine distinct results, not eleven:** `lm_auto`, `lm_woodbury` and `modified_mlp` differ only in timing.
- **`lm_exact` is not a clean solver comparison**, because it also uses a smaller `521`-parameter network.
- **Low loss can mislead:** `fourier_mlp` has the lowest training loss and by far the worst error.

### 6. Whalley–Wilmott No-Trade Band Hedging

Trading cost is `10 bps`. The 2D FD hedge rebalances daily on `500` paths, and the 4D PINN delta–vega–rho hedge weekly on `400` paths.

| Hedge | Band Scale | Mean Cost (bps) | P&L Std (bps) | P&L RMSE (bps) |
|---|---:|---:|---:|---:|
| 2D FD delta | 0.0 | 105.19 | 64.22 | 121.96 |
| 2D FD delta | 0.1 | 52.53 | 53.87 | 75.08 |
| 4D PINN delta–vega–rho | 0.0 | 100.29 | 97.59 | 137.60 |
| 4D PINN delta–vega–rho | 0.1 | 86.39 | 97.91 | 128.99 |

The band halves the 2D cost and also lowers risk. In 4D it saves `13.9 bps` of cost with essentially unchanged P&L std. Only the equity leg has a band.

### 7. Second-Order Hedging with a Gamma Leg (`dvr + gamma`)

Weekly rebalancing on `400` common paths with the 4D LM model. `pinn_dvr_gamma` adds a rolling at-the-money straddle sized to the liability's gamma.

| Cost (bps) | Band | Strategy | RMSE (bps) | CVaR 99% (bps) | Mean Cost (bps) | Residual Gamma | Residual Vanna | Residual Volga | Max Ledger Error (bps) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | `pinn_dvr` | 88.82 | 296.96 | 0.00 | 6.1917 | 0.1758 | 0.1628 | 8.9e-11 |
| 0 | 0 | `pinn_dvr_gamma` | 28.17 | 76.86 | 0.00 | 5.6565 | 0.1659 | 0.4640 | 9.4e-11 |
| 10 | 0.1 | `pinn_dvr` | 100.12 | 372.76 | 35.20 | 6.1917 | 0.1758 | 0.1628 | 8.3e-11 |
| 10 | 0.1 | `pinn_dvr_gamma` | 58.55 | 162.87 | 36.47 | 5.6565 | 0.1659 | 0.4640 | 1.0e-10 |

- **The gamma leg cuts RMSE by `68%` without costs and by `42%` with costs.** The cost model charges only equity turnover. **Trading the straddle, bond and variance swap is free here**, so the cost-adjusted gain is optimistic, and these costs are not comparable with §6.
- **Residual gamma stays high** because the straddle position is capped (`h_max = 10` contracts). It is a mean absolute value dominated by the points where the cap binds.
- **Vanna and volga are not hedged.** One option cannot offset all three curvatures, and mean residual volga rises when the straddle is added.
- **The option is marked by a local second-order approximation**, not by a full Heston repricing.
- **The ledger check** compares two independent P&L accounts. The code includes Gompertz survival and death benefits in both, but this run used a checkpoint without mortality, so survival was 1 throughout. The error above therefore does not test the survival terms.

### 8. Newton Fair-Fee Frontier on `pino_4d_v4.pt`

Fair fees $\alpha^*$ solve $V(0; \alpha^*) = 1$ by Newton iteration, with sensitivities from the implicit function theorem. **`12/12` roots converged** in at most `5` iterations (penalty `10%`, $\rho_{Sv} = -0.7$).

| Fair Fee (bps) | $x_0 = 60$ | $x_0 = 65$ | $x_0 = 70$ | $d\alpha^*/dg$ at $x_0 = 65$ | $d\alpha^*/d\kappa$ at $x_0 = 65$ |
|---|---:|---:|---:|---:|---:|
| $g = 6\%$ | 193.72 | 193.81 | 191.66 | 0.0394 | -0.0772 |
| $g = 8\%$ | 202.96 | 202.88 | 200.21 | 0.0537 | -0.0947 |
| $g = 10\%$ | 217.22 | 216.76 | 212.44 | 0.0888 | -0.1579 |
| $g = 12\%$ | 239.21 | 238.57 | 232.84 | 0.1284 | -0.1731 |

The fee rises with the guarantee rate and falls with the surrender penalty. The age effect is small and not monotone: at $g = 6\%$ the fee is marginally higher at 65 than at 60. Convergence means the root of the *network* was found; the fees inherit PINO v4's pricing error.

### 9. 4D Surrender Free Boundary

$w^*$ is the wealth above which surrender beats the best withdrawal, scanned over $w \in [0.05, 4]$ with the 4D LM model at $a = 1$.

| Anniversary | Remaining Fee Drag | Surrender Penalty | Boundary Found | $w^*$ at $v = 0.04$, $r = 0.03$ | Range of $w^*$ over $(v, r)$ |
|---:|---:|---:|:---:|---:|---:|
| `k = 5` | 7.2% | 10.0% | 0/9 | — | — |
| `k = 1` | 12.6% | 10.0% | 9/9 | 2.1347 | 2.0518 to 2.2500 |

- **The economics explain the difference.** For large wealth the guarantee is nearly worthless, so surrender pays only when the remaining fees exceed the penalty. That holds at `k = 1` but not at `k = 5`.
- **At `k = 1`** the boundary rises with variance and falls with the short rate.

---

## Independent Audit Notes

### v1/v2 Audit

Before the v2 results were frozen, an independent quantitative audit identified and resolved five subtle modeling and benchmarking issues:

1. **Net Guarantee Liability SCR ($V - W$):** Solvency II SCR was moved from gross contract value $V$ to insurer net rider liability $V - W$ (segregated fund assets $W$ offset policyholder account value), locking in the economically required loss–equity correlation of `-0.955` (`-0.954` at `50k` scenarios, `-0.958` on 1-year forward BOF).
2. **Exact Boundary Invariants under Mortality:** Enforced the exhausted-contract zero-continuation condition $(w, a) = (0, 0) \implies V = 0$ in both impulse operators and training pools (`w_zero = 20.0`), and replaced the zero-mortality $a = 0$ closed form with exact 1-homogeneity $V - w V_w = 0$ whenever mortality $> 0$.
3. **Degenerate Zero-Wealth Surrender Guard:** Added `w > 1e-6` to surrender eligibility alongside tie-break tolerance `1e-6`, eliminating spurious zero-wealth surrender classification.
4. **Passive Fund Hedging Baseline:** Added `separate_account` ($E_t = W_t$, $\Delta = 1$) alongside cash-only `unhedged` across 2D, 4D, 5D, and FiLM-PINO portfolio backtests so active dynamic hedging gains are benchmarked honestly against holding the underlying fund.
5. **Fair Batched Nested MC & End-to-End Speedup:** Upgraded Nested MC to GPU-batched outer evaluation (`outer_batch_size=100`, `1,000` inner paths) and reported both measured inference-only (`111,271.0×`) and measured end-to-end including training (`622.3×`) speedups alongside explicit `Measured` vs `Extrapolated` disclosure.

### v3 Audit and v4 Remediation (C1–C6)

A second audit covered the v3 upgrade and returned **PASS WITH CAVEATS**: see [docs/v3_audit_report.md](docs/v3_audit_report.md). The report describes the state *before* the fixes below, so its numbers differ from those in this README. All six findings have been addressed in code or wording and re-run on CUDA, **but re-running did not remove every underlying problem.**

| Finding | What changed | Result after the re-run |
|---|---|---|
| **C1:** 4D ratchet price biased high | `4096/4096/512` collocation, 3 seeds, `300,000` CV-OOS paths per seed, 2D-FD-policy lower bound, dual upper bound | **Protocol fixed, bias remains.** PINN price is `+55.0 ± 39.9 bps` above the better lower bound. |
| **C2:** ratchet LM block weighting | Extra `sqrt(n)` scaling removed from the LM objective | **Fixed.** |
| **C3:** PINO v3 not better than v2 | Claim reworded; new direct-LM v4 operator | **v3 is still indistinguishable from v2** (`-0.4 ± 7.1 bps`). v4 beats v3 but not v2 at 95%. |
| **C4:** calibrator ignored stochastic-rate variance | Hybrid H1-HW formula, MC parity check, separate `TimeDependentHW1F` curve fit | **Fixed for the tested case.** The 4D solvers still use a constant `theta_r`. |
| **C5:** IFRS 17 premium and cohort edges | Premium is `w0 * notional`, edges cover `0.05–0.15`, clipped policies are counted, new-business cohort added | **Fixed.** `0` policies clipped. |
| **C6:** SR 11-7 diagnostics | Worst violation listed per check | **Reporting fixed. The `FAIL` is genuine and remains** in 2D, 4D and 5D. |

Other open points:

- **Single seed:** every v4 result except the ratchet study.
- **Silent fallbacks:** the benchmark runner still drops unknown arguments, and NaN Greeks still become 0 in the hedging backtest.
- **Unverified scope:** no 4D GLWB has been trained or benchmarked.

**Test suite:** `308/308` tests pass on RTX 2080 CUDA in `124.4 s`.

---

## Quickstart & Reproducibility (PowerShell)

```powershell
# 1. Editable install (Python >= 3.11, PyTorch with CUDA recommended)
#    This also installs forward-laplacian-torch, which is imported as fltorch.
pip install -e .

# 2. Run the full 308-test unit suite (~125 s on RTX 2080)
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_*.py" -v

# 3. Reproduce each core --mode standard stage (< 5 min per stage on RTX 2080)
python scripts/run_all_experiments.py --mode standard --stages 1
python scripts/run_all_experiments.py --mode standard --stages 2a
python scripts/run_all_experiments.py --mode standard --stages 2b
python scripts/run_all_experiments.py --mode standard --stages 3 plots

# 4. Reproduce all v2 upgrades (dual bounds, 500M Solvency II, hedging stress lab,
#    Ratchet/GLWB, sensitivities, behavioral lapse, Fig 5-7 & HTML5 dashboard; ~2.5 min total)
python scripts/run_upgrades.py --mode standard --stages dual solvency2
python scripts/run_upgrades.py --mode standard --stages hedging extensions plots dashboard

# 5. Reproduce the v3/v4 fltorch LM benchmarks, Fig 8 & dashboard (~32 min of stage time on RTX 2080)
python scripts/run_fltorch_benchmarks.py --mode standard --stages pinn2d pinn4d pinn5d dual_fl
python scripts/run_fltorch_benchmarks.py --mode standard --stages pino_v3 pino_v4
python scripts/run_fltorch_benchmarks.py --mode standard --stages ratchet4d --ratchet-seeds 2026 2027 2028
python scripts/run_fltorch_benchmarks.py --mode standard --stages plots dashboard

# 6. Run the extended modules (~55 s): calibration, yield curve, SR 11-7, IFRS 17, ablation,
#    hedging bands, gamma hedge, fair fees & free boundary.
#    Needs the fl_pinn_*.pt and pino_4d_v4.pt checkpoints written by step 5.
python scripts/run_v3_modules.py --ablation-mode standard

# 7. Smoke test: pass a separate --out-dir
python scripts/run_fltorch_benchmarks.py --mode quick --out-dir results_smoke
python scripts/run_v3_modules.py --ablation-mode quick --out-dir results_smoke

# 8. Regenerate core CSV tables and Markdown summary from results/metrics.json
python scripts/generate_report.py --metrics results/metrics.json --out-dir results/tables
```

> **Quick runs can overwrite your standard results.** `run_all_experiments.py`, `run_upgrades.py` and `run_v3_modules.py` write to `results/` by default, so always add `--out-dir results_smoke` to a quick run. `run_fltorch_benchmarks.py --mode quick` is protected: it defaults to `results_quick` and refuses `results/` unless you pass `--force-overwrite`.

> **Ratchet seeds are cached.** Seeds already stored in `fltorch_metrics.json` are kept, so use a new `--out-dir` to retrain them from scratch.

> **Installing `fltorch`:** the PyPI distribution is named `forward-laplacian-torch` and the import name is `fltorch`. `pyproject.toml` requires `forward-laplacian-torch>=0.4.1`, so `pip install -e .` installs it. To install it alone, run `pip install "forward-laplacian-torch>=0.4.1"`.

- Pass `--mode quick` with a separate `--out-dir` to `run_all_experiments.py`, `run_upgrades.py` or `run_fltorch_benchmarks.py` for a fast smoke test. `run_v3_modules.py` has no `--mode`; it takes `--ablation-mode quick`.
- Open **[results/dashboard/pinnsurance_dashboard.html](results/dashboard/pinnsurance_dashboard.html)** in any browser for interactive exploration of all results.
- `run_all_experiments.py` also has a heavier `--mode paper` preset. Optional follow-up runs, such as a higher-resolution 4D ratchet and more seeds for the 2D/4D/5D models, are listed in **[RUN_QUEUE.md](RUN_QUEUE.md)** (in Norwegian).

---

## Repository Structure

```text
PinnSurance/
├── README.md                                  # Project overview & verified empirical results
├── RUN_QUEUE.md                               # Completed log & optional follow-up runs (Norwegian)
├── pyproject.toml                             # Package configuration
├── docs/
│   ├── methodology.md                         # Complete mathematical & algorithmic derivation
│   └── v3_audit_report.md                     # Independent v3 audit (state before the v4 fixes)
├── scripts/
│   ├── run_all_experiments.py                 # Core staged CLI runner (quick / standard / paper)
│   ├── run_upgrades.py                        # v2 upgrades CLI (dual, solvency2, hedging, extensions, plots, dashboard)
│   ├── run_fltorch_benchmarks.py              # fltorch LM CLI (PINN, Ito dual, PINO v3/v4, ratchet, Fig 8, dashboard)
│   ├── run_v3_modules.py                      # Extended modules CLI (calibration, SR 11-7, IFRS 17, hedging, fair fee, ...)
│   └── generate_report.py                     # Core CSV + Markdown report generator
├── src/pinnsurance/
│   ├── specs.py                               # Unified contract, market, payoff & domain specs
│   ├── sim/paths.py                           # GPU SDE simulator (2D BS, 4D Heston+HW, 5D CIR)
│   ├── solvers/
│   │   ├── fd_2d.py                           # Exact 2D Rannacher + CN + PCHIP FD solver
│   │   ├── fd_2d_ratchet.py                   # 2D FD solver for High-Water-Mark Ratchet GMWB & Lifetime GLWB
│   │   ├── lsm.py                             # Control-Randomized LSM & OOS policy evaluator
│   │   ├── nested_mc.py                       # Batched CRN Nested MC pricer & bump Greeks
│   │   ├── dual_bounds.py                     # Brown-Smith-Sun (2010) dual bounds: nested MC & Ito penalty
│   │   ├── ratchet_dual.py                    # Ito dual bounds & CV-OOS policy values for the ratchet
│   │   └── pino_certificate.py                # Per-contract primal-dual certificates for PINO
│   ├── models/
│   │   ├── networks.py                        # Single-GEMM residual SiLU & FiLM networks
│   │   ├── pde_ops.py                         # Autograd PDE residuals, Greeks & put baseline
│   │   ├── qvi_pinn.py                        # 2D/4D/5D Backward QVI-PINN + CUDA Graphs
│   │   ├── pino.py                            # 10D FiLM-PINO v2/v3 (Sobol QMC + RAD + EMA, LM polish) & fair-fee solver
│   │   ├── pino_v4.py                         # FLParametricPINO v4 (direct FP64 LM)
│   │   ├── pino_baselines.py                  # Analytical baselines for PINO v4
│   │   ├── pino_policy_polish.py              # On-policy LM polish for PINO v4
│   │   ├── fl_pde_ops.py                      # fltorch forward-mode PDE operators
│   │   ├── fl_qvi_pinn.py                     # FP64 LM QVI-PINN (2D/4D/5D)
│   │   └── fl_ratchet_pinn.py                 # FP64 LM High-Water-Mark Ratchet GMWB (2D/4D)
│   ├── hedging/
│   │   ├── backtest.py                        # Self-financing 2D & 4D DVR backtester with no-trade bands
│   │   ├── second_order_hedge.py              # DVR + gamma hedge with a rolling straddle
│   │   └── stress_lab.py                      # TC frontier, misspecification, 5D/PINO book hedging & Ito attribution
│   ├── benchmarks/
│   │   ├── fltorch_ablation.py                # Architecture & solver ablation
│   │   ├── ifrs17.py                          # IFRS 17 VFA valuation & CSM amortization
│   │   └── solvency2.py                       # 500M streaming SCR, QMC+IS SCR, 1-yr forward BOF, attribution & heatmap
│   ├── calibration/
│   │   ├── market_calibrator.py               # Hybrid H1-HW Heston + Hull-White 1F calibrator
│   │   └── yield_curve_hw.py                  # Brigo-Mercurio TimeDependentHW1F curve fit
│   ├── analysis/
│   │   ├── fair_fee_surface.py                # Newton fair-fee frontier with IFT sensitivities
│   │   ├── free_boundary.py                   # QVI surrender & withdrawal boundaries
│   │   ├── higher_greeks.py                   # SR 11-7 validation & full Hessian Greeks
│   │   └── sensitivity.py                     # rho_vr sweep, age-65 Gompertz-CIR bridge & behavioral lapse spectrum
│   └── viz/
│       ├── plots.py                           # Core 300 DPI publication figures (Fig 1-4)
│       ├── plots_extended.py                  # Extended 300 DPI publication figures (Fig 5-7)
│       ├── plots_fltorch.py                   # fltorch publication figure (Fig 8)
│       └── dashboard.py                       # Self-contained offline HTML5 executive dashboard builder
├── tests/                                     # 308 unit tests covering solvers, models, hedging, S2, extended modules & viz
└── results/
    ├── metrics.json                           # Core machine-readable verified metrics
    ├── upgrades_metrics.json                  # v2 upgrades machine-readable verified metrics
    ├── fltorch_metrics.json                   # v3/v4 fltorch LM machine-readable metrics
    ├── v3_modules_metrics.json                # Extended-module machine-readable metrics
    ├── plot_data.npz                          # Saved core arrays for figure regeneration
    ├── upgrades_plot_data.npz                 # Saved upgrade arrays for figure regeneration
    ├── checkpoints/                           # Trained v1/v2, LM (fl_*) and PINO v2/v3/v4 models (.pt)
    ├── dashboard/
    │   └── pinnsurance_dashboard.html         # Self-contained interactive HTML5 dashboard
    ├── figures/                               # fig1..fig8 publication PNGs (300 DPI)
    └── tables/                                # CSV tables & summary / upgrades / fltorch / v3_modules .md
```

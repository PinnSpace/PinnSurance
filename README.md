# PinnSurance

**Physics-Informed Neural Networks (QVI-PINN) and Parametric Neural Operators (PINO) for High-Dimensional Variable Annuities with Guaranteed Minimum Withdrawal Benefits (GMWB)**

PinnSurance solves the discrete-withdrawal Hamilton–Jacobi–Bellman / Quasi-Variational Inequality (HJB–QVI) for GMWB contracts under **2D Black–Scholes**, **4D Heston + Hull–White** and **5D + CIR stochastic mortality**, and learns a **10D parametric pricing operator** over contract terms. Around the solvers it provides primal–dual brackets, dynamic hedging, ratchet and lifetime (GLWB) products, market calibration, SR 26-2 shape and residual diagnostics, IFRS 17 valuation and Solvency II stress testing. It is a research code base: every known failure is listed below.

| Read more | Content |
|---|---|
| [docs/pinnsurance_report.pdf](docs/pinnsurance_report.pdf) ([docs/pinnsurance_report.tex](docs/pinnsurance_report.tex)) | Technical report |
| [docs/methodology.md](docs/methodology.md) | Numerical methods and full results |
| [docs/theory_derivations.md](docs/theory_derivations.md) | 15 theorems with proofs, including what the dual brackets do *not* prove |
| [docs/v3_audit_report.md](docs/v3_audit_report.md) | Historical v3 audit, unchanged |
| [results/dashboard/pinnsurance_dashboard.html](results/dashboard/pinnsurance_dashboard.html) | Interactive dashboard. Self-contained, works offline |

---

## Key Results (`--mode standard`, NVIDIA RTX 2080)

### Before and After

| Result | Before | Current | Caveat |
|---|---:|---:|---|
| Sampling-only 95% bracket width, 2D / 4D / 5D (bps) | 28.1 / 86.2 / 109.1 (v2) | **17.2 / 17.1 / 20.2** | All 3 primary-seed prices are inside. High budget: 14.93 / 14.21 / 20.02 |
| 2D surface error vs FD, median / max (bps) | 3.29 / 44.08 (Adam v1) | 5.795 / 36.147 | **Median is worse**, max is better. 3-seed median 4.38 ± 1.57 |
| 4D ratchet PINN price − own-policy value (bps) | +84.7 ± 45.2 | **+30.7 ± 11.8** | Inside the bracket on 3/3 seeds, still biased high |
| 4D ratchet own policy − 2D-FD policy (bps) | -29.7 | **+12.7** | Beats the FD policy on 3/3 seeds |
| PINO RMSE on 60 unseen contracts (bps) | 40.9 (v2), 36.3 (v3) | **32.8** | Not significant after correction for multiple comparisons |
| PINO contracts with an aligned dual certificate | 3 (stale) | **60 / 60** | Price inside its interval on only 65% |
| `10M` portfolio valuations (s) | 1.293 (v2) | **0.216** | FP32 inference, max price error `0.0237 bps` vs FP64 |

### What Does Not Work Yet

- **All nine plain LM checkpoints fail the shape gate** of the SR 26-2 style sweep, in 107 to 118 of 118 slices. All nine pass the PDE residual gate.
- **Seed sensitivity is real.** Three of the six non-primary plain prices fall outside the standard bracket. The largest miss is 5D seed `2028`, `13.1 bps` below it.
- **2D PDE residuals got worse than Adam:** mean RMSE `+13.9%`, maximum `+63.9%`.
- **The ratchet surface is still below the plain surface at some states:** 93 / 48 / 127 of 2,196 grid points, by up to `69.6 bps`. That is impossible for the true contract.
- **PINO v4 prices 15 of 60 contracts more than 2 SE below the value of its own policy** (9 after Bonferroni).
- **The gamma leg does not survive trading costs.** With all four legs charged at a 10 bps base rate, it raises hedging RMSE from `104.2` to `142.7 bps` in 4D.
- **The default preset does not reproduce the plain 2D/4D/5D results.** See [the reproduction note](#reproducing-the-plain-2d4d5d-results).

### Results Carried Over from v1/v2

- **Solvency II:** `500,000,000` streaming valuations in `67.96 s` cut the bootstrap SE of the 99.5% VaR SCR by `91.7%`.
- **Hedging (2D FD / 4D):** self-financing 4D delta–vega–rho hedging reduces P&L std by `93.5%` vs the passive fund. This run predates the variance-swap fix described [below](#v1v2-core-empirical-results---mode-standard).
- **Products and behavior (2D FD / 4D LSM):** the annual ratchet adds `+1033.0 bps` to the plain GMWB. The dynamic lapse risk charge is `+78.1 bps`.

### Version Guide

| Version | What it adds | Metrics file |
|---|---|---|
| **v1** | Adam QVI-PINN in 2D / 4D / 5D | [results/metrics.json](results/metrics.json) |
| **v2** | Adam FiLM-PINO, nested-MC dual bounds, stress labs, 2D ratchet/GLWB | [results/metrics.json](results/metrics.json), [results/upgrades_metrics.json](results/upgrades_metrics.json) |
| **v3** | `fltorch` LM training, PINO LM polish, calibration, PDE diagnostics, IFRS 17 | [results/fltorch_metrics.json](results/fltorch_metrics.json) |
| **v4** | Itô dual brackets, direct-LM PINO, second-order hedging, fair-fee frontier | [results/fltorch_metrics.json](results/fltorch_metrics.json) |
| **v4, Phase 3** | 3-seed plain PINNs with a shape penalty, exact depleted-account recursion for the ratchet, 60 PINO certificates, four-leg costs, corrected 1-year forward run, SR 26-2 sweep | [results/fltorch_metrics.json](results/fltorch_metrics.json), [results/v3_modules_metrics.json](results/v3_modules_metrics.json) |
| **Experiments** | Dual-gap study, shape-penalty pilot, ratchet counterfactual | [results_exp_gap/](results_exp_gap/gap_tightening_metrics.json), [results_exp_plain/](results_exp_plain/plain_pilot_comparison.json), [results_exp_ratchet/](results_exp_ratchet/frozen_counterfactual_300k.json) |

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
        FL["fl_qvi_pinn.py & fl_ratchet_pinn.py<br/>fltorch FP64 LM, shape penalty,<br/>2D / 4D / 5D & Ratchet with exact depleted DP"]
        Dual["dual_bounds.py, ratchet_dual.py<br/>& pino_certificate.py<br/>Nested-MC & Ito Dual Brackets<br/>(sampling error only)"]
    end

    subgraph Risk["Risk, Hedging & Actuarial Engines"]
        Hedge["backtest.py, stress_lab.py & second_order_hedge.py<br/>Self-Financing 2D/4D/5D/PINO Hedging,<br/>TC Frontier, No-Trade Bands &<br/>Gamma Leg with Four-Leg Costs"]
        S2["solvency2.py<br/>500M Streaming SCR, 1-Yr Forward BOF,<br/>Factor Attribution, Heatmap & QMC+IS"]
        Sens["sensitivity.py<br/>rho_vr Sweep, Age-65 Longevity Bridge<br/>& Behavioral Lapse Spectrum"]
        V3["Extended Modules<br/>market_calibrator.py, yield_curve_hw.py,<br/>higher_greeks.py (SR 26-2), ifrs17.py, fair_fee_surface.py,<br/>free_boundary.py & fltorch_ablation.py"]
    end

    subgraph Outputs["Reports & Interactive UI"]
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

Numerical methods, covering Period-$M$ put control variates, Brown–Smith–Sun dual penalties, FiLM-PINO v2 training, Article 101 1-year forward BOF accounting, telescoping Itô/Taylor hedging attribution, Ratchet/GLWB rules, and quantal-response behavioral lapse, are documented in [docs/methodology.md](docs/methodology.md), together with the later methods (Itô dual penalty, direct-LM PINO, exact depleted-account recursion, hybrid H1-HW calibration, fair-fee and boundary solvers). Proofs are in [docs/theory_derivations.md](docs/theory_derivations.md).

---

## v1/v2 Core Empirical Results (`--mode standard`)

All core figures below are taken verbatim from [results/metrics.json](results/metrics.json) and [results/tables/summary.md](results/tables/summary.md). They describe the original Adam models and are kept as the baseline.

> **Two later fixes affect the v1/v2 numbers, which have not been re-run.**
> 1. **Variance-swap hedges** (`pinn_dvr`, `pino_dvr`): the swap was centered on the Euler drift instead of the mean $E[Y^+]$ of the truncated variance step. That gave it a small spurious positive drift. All `dvr` results from v1/v2 are affected, and so is the hedging block of the plain `fltorch` runs.
> 2. **1-year forward run:** superseded, see [below](#article-101-1-year-forward-evolved-bof-superseded).

### Stage 1: 2D Black–Scholes Verification Against Fine-Grid FD

| Metric / Model | Value (Norm) | Error vs FD (bps) | OOS Lower Bound ± SE |
|---|---:|---:|---:|
| `FD2DSolver` (161×51×40 reference) | 1.02212 | 0.00 | 1.02378 ± 0.00143 |
| `BackwardQVIPINN-2D` | 1.02115 | 9.70 | 1.02315 ± 0.00146 |
| `ControlRandomizedLSM-2D` (value-iter reg.) | 1.02977 | 76.43 | 1.02157 ± 0.00136 |
| Static Guaranteed | 1.01447 | N/A | 1.01700 ± 0.00123 |

- **2D Surface Error over $(w, a) \in [0, 3] \times [0, 1]$ (`51 × 31` grid):** median **`3.29 bps`**, mean **`4.98 bps`**, max **`44.08 bps`**.
- **Runtime:** FD `0.50 s`, PINN-2D `51.2 s`, LSM-2D `0.84 s` (total stage `61.8 s`).

![Figure 1: 2D Black-Scholes verification against fine-grid FD](results/figures/fig1_2d_verification.png)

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

> These are the original v2 brackets, computed with `method="nested_mc"`. The current [Itô dual brackets](#2-itô-dual-brackets-and-discretization-sensitivity) are much tighter.

Using `dual_bounds.py` (`n_outer = 64`, `n_inner = 64` stratified-antithetic Brownian-bridge inner transitions, `51 × 21` PCHIP state grid, `24` substeps/yr; total elapsed **`20.1 s`**), we pair a dual upper estimate with an independent OOS Monte Carlo lower bound. For the exact pathwise problem the dual value satisfies $\mathbb{E}[U_0] \ge V_0^*$. The numerical version is subject to grid and action-set error. The slightly negative point gap in 2D (`-7.59 bps`) is within `0.5σ` of zero. Every v2 model estimate lies inside its 95% interval (`point_in_interval = True` in all four rows), but these intervals are wide. They are sampling-only numerical primal–dual brackets and do not cover discretization error.

| Model / Dimension | OOS Lower Bound ± SE | Dual Upper Bound ± SE | Point Est. | Point Gap (UB − LB, bps) | 95% Sampling Interval | 95% Width (bps) |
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

![Figure 5: Numerical Primal-Dual Brackets, Actuarial Product Ladder & Behavioral Lapse Spectrum](results/figures/fig5_primal_dual_and_behavior.png)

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

Bond hedges are fair $\mathbb{Q}$-martingales under the realized dynamics (the variance swap had the small drift noted above) while the hedger uses misspecified base-trained PINN Greeks and policy:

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

#### Telescoping Itô/Taylor P&L Decomposition (`800` paths, `24/yr`, `TC = 5 bps`, 4D `pinn_dvr`)

| P&L Component | Mean (bps) | Std (bps) |
|---|---:|---:|
| Discrete Gamma–Theta | +6.60 | 123.04 |
| Vanna / Volga / Higher-Order | -11.31 | 36.88 |
| Anniversary Policy & Valuation Jump | -0.06 | 17.99 |
| Proportional Transaction Costs (`5 bps`) | -35.73 | 14.25 |
| **Total Discounted Hedging P&L** | **-40.51** | **120.84** |

- **Max Pathwise Conservation Error (`|reconstructed − total_pnl|`):** **`5.70e-11 bps`** (floating-point rounding, across all `800` paths).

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

#### Article 101 1-Year Forward-Evolved BOF (Superseded)

> **Superseded.** This v2 run aged each policy twice, which raised the mortality hazard by 8.87%, and it paid first-year death benefits at the end of the year. The corrected run is in [Extended Modules §5](#5-solvency-ii-qmc-importance-sampling-forward-run-and-fp32-parity). It uses a different 1,000-policy book, so the dollar amounts cannot be compared directly.

Original setup: `10,000` policies × `1,000` scenarios, `40M` valuations in `8.01 s`.

It evolved each contract across `[0, 1]` under 4D Heston+HW paths with fee decay $e^{-\alpha}$, 1-year Gompertz survival, the erroneous extra ageing $x_0 \to x_0 + 1$, and Period-2 impulse control (`kinks` mode):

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

## Current `fltorch` Second-Order LM Results (`scripts/run_fltorch_benchmarks.py`)

These solvers train with forward-mode PDE operators from `fltorch 0.4.1` and damped Gauss–Newton / Levenberg–Marquardt (LM) steps in FP64. Numbers come from [results/fltorch_metrics.json](results/fltorch_metrics.json) (summary: [results/tables/fltorch_summary.md](results/tables/fltorch_summary.md)). Headline plain results use seed `2026`, and all three training seeds are listed.

**How to read the brackets.** Every interval `[lb_95, ub_95]` below is a **sampling-only numerical primal–dual bracket**. It covers Monte Carlo error. It does not cover time stepping, state-grid interpolation or the finite set of withdrawals, and those errors have no known sign ([Theorem 4](docs/theory_derivations.md#theorem-4-failure-of-a-numerical-upper-envelope-and-gap-decomposition)). `mean_gap_bps` is the mean UB minus the mean LB. `ci95_gap_bps` is the width of the interval.

### 1. Plain QVI-PINNs in 2D, 4D and 5D (Seeds 2026, 2027, 2028)

All three dimensions use a `48 × 3` `rwf_mlp + silu` network per period, with **5,090 / 5,186 / 5,234** parameters in 2D / 4D / 5D. Each LM step sees **9,728 residual rows**: 3,584 interior, 2,048 anniversary, 4 × 256 boundary and 3 × 1,024 shape rows. There are more rows than parameters, so the step uses a direct Cholesky solve. The shape penalty has `w_no_arb=0.05`, `n_no_arb=1,024` and weights `(1.0, 0.5, 6.0)` for Δ, Γ and $V_a$.

| Dimension | Solver | Inception Price | OOS LB ± SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| 2D BS | Adam QVI-PINN (v1) | 1.02115 | 1.02315 ± 0.00146 | 9.71e-04 | 1.47e-03 | 51.2 |
| 2D BS | `fltorch` FP64 LM (seed 2026) | 1.02207 | 1.02208 ± 0.00026 | 1.11e-03 | 2.42e-03 | 116.3 |
| 4D Heston+HW | Adam QVI-PINN (v1) | 1.02368 | 1.02489 ± 0.00111 | 2.35e-03 | 3.20e-03 | 104.3 |
| 4D Heston+HW | `fltorch` FP64 LM (seed 2026) | 1.02674 | 1.02645 ± 0.00033 | 1.94e-03 | 2.85e-03 | 143.7 |
| 5D Mortality | Adam QVI-PINN (v1) | 1.02367 | 1.02041 ± 0.00114 | 3.27e-03 | 4.65e-03 | 111.2 |
| 5D Mortality | `fltorch` FP64 LM (seed 2026) | 1.02458 | 1.02360 ± 0.00032 | 2.36e-03 | 3.13e-03 | 142.1 |

2D error against the fine-grid FD reference:

| Metric (bps) | Adam (v1) | LM, seed 2026 | LM, seed 2027 | LM, seed 2028 | LM, 3-seed mean ± std |
|---|---:|---:|---:|---:|---:|
| Inception error | 9.70 | 0.498 | 2.468 | 6.383 | 3.12 ± 3.00 |
| Surface median | 3.29 | 5.795 | 4.657 | 2.690 | 4.38 ± 1.57 |
| Surface mean | 4.98 | 7.370 | 6.963 | 3.932 | — |
| Surface max | 44.08 | 36.147 | 37.487 | 25.726 | — |

Every seed, with the position of each price relative to the two seed-2026 brackets of §2:

| Dimension | Seed | PINN Price | OOS LB ± SE | PINN − OOS (bps) | Mean PDE RMSE | CV Factor | Train (s) | vs standard bracket | vs high-budget bracket |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2D BS | 2026 | 1.02207 | 1.02208 ± 0.00026 | -0.1 | 1.11e-03 | 31.70× | 116.3 | inside | inside |
| 2D BS | 2027 | 1.02237 | 1.02215 ± 0.00025 | +2.2 | 7.71e-04 | 30.72× | 117.8 | inside | inside |
| 2D BS | 2028 | 1.02148 | 1.02181 ± 0.00025 | -3.3 | 7.98e-04 | 32.37× | 121.3 | 0.9 bps below | 2.2 bps below |
| **2D BS** | **mean ± std** | **1.02198 ± 0.00045** | **1.02201 ± 0.00018** |  | 8.92e-04 |  |  |  |  |
| 4D Heston+HW | 2026 | 1.02674 | 1.02645 ± 0.00033 | +2.9 | 1.94e-03 | 12.39× | 143.7 | inside | inside |
| 4D Heston+HW | 2027 | 1.02596 | 1.02616 ± 0.00033 | -1.9 | 2.11e-03 | 13.33× | 146.1 | inside | 1.1 bps below |
| 4D Heston+HW | 2028 | 1.02775 | 1.02570 ± 0.00034 | +20.6 | 2.53e-03 | 14.67× | 149.0 | 2.3 bps above | 2.6 bps above |
| **4D Heston+HW** | **mean ± std** | **1.02682 ± 0.00090** | **1.02610 ± 0.00038** |  | 2.19e-03 |  |  |  |  |
| 5D Mortality | 2026 | 1.02458 | 1.02360 ± 0.00032 | +9.8 | 2.36e-03 | 13.59× | 142.1 | inside | inside |
| 5D Mortality | 2027 | 1.02462 | 1.02347 ± 0.00031 | +11.5 | 2.24e-03 | 12.52× | 142.5 | inside | inside |
| 5D Mortality | 2028 | 1.02166 | 1.02321 ± 0.00030 | -15.6 | 2.14e-03 | 12.40× | 150.2 | 13.1 bps below | 12.5 bps below |
| **5D Mortality** | **mean ± std** | **1.02362 ± 0.00170** | **1.02343 ± 0.00020** |  | 2.25e-03 |  |  |  |  |

- **2D accuracy is mixed.** The seed-2026 inception error of `0.498 bps` is a favorable draw: seed 2028 misses by `6.38 bps`. The surface median is worse than Adam's on two of three seeds.
- **2D PDE residuals deteriorated against Adam:** mean RMSE **`+13.9%`** and maximum **`+63.9%`** on seed 2026. In 4D and 5D the mean is `17.3%` and `28.0%` lower.
- **Policies are more stable than prices.** In 5D the price varies by `±17.0 bps` across seeds, while the policy value varies by `±2.0 bps`.
- **The small standard errors come from the control variate.** On `60,000` paths it cuts the variance by `31.70×` / `12.39×` / `13.59×` in 2D / 4D / 5D. The Adam bounds do not use it.
- **This is not a pure optimizer comparison.** Network size, precision and collocation sets differ too, and LM trains for longer.

### 2. Itô Dual Brackets and Discretization Sensitivity

The dual penalty is a discrete Itô integral of the model's Greeks, so no nested simulation is needed. Two additions tighten it: **mixed innovations** for the wealth–variance and wealth–rate cross terms, and an **exact lognormal hedge of the last substep** before maturity.

Standard budget (`dual_fl`, `60,000` LB paths, `256` outer UB paths in 128 antithetic pairs):

| Dimension | OOS LB ± SE | Dual UB ± SE | LM Price | `[lb_95, ub_95]` | `mean_gap_bps` ± SE | `ci95_gap_bps` | v2 Nested-MC Width (bps) | Price Inside |
|---|---:|---:|---:|---|---:|---:|---:|:---:|
| 2D BS | 1.02208 ± 0.00026 | 1.02305 ± 0.00012 | 1.02207 | `[1.02158, 1.02330]` | +9.7 ± 2.9 | **17.2** | 28.1 | Yes |
| 4D Heston+HW | 1.02645 ± 0.00033 | 1.02724 ± 0.00014 | 1.02674 | `[1.02581, 1.02752]` | +7.9 ± 3.6 | **17.1** | 86.2 | Yes |
| 5D Mortality | 1.02360 ± 0.00032 | 1.02465 ± 0.00018 | 1.02458 | `[1.02297, 1.02500]` | +10.5 ± 3.7 | **20.2** | 109.1 | Yes |

High budget ([gap_tightening_metrics.json](results_exp_gap/gap_tightening_metrics.json), `600,000` fresh LB paths, `384` outer UB paths):

| Dimension | OOS LB ± SE | Dual UB ± SE | LM Price | `[lb_95, ub_95]` | `mean_gap_bps` ± SE | `ci95_gap_bps` | Price Inside |
|---|---:|---:|---:|---|---:|---:|:---:|
| 2D BS | 1.021863 ± 0.000081 | 1.023012 ± 0.000095 | 1.02207 | `[1.02170, 1.02320]` | +11.49 ± 1.25 | **14.93** | Yes |
| 4D Heston+HW | 1.026274 ± 0.000103 | 1.027246 ± 0.000127 | 1.02674 | `[1.02607, 1.02749]` | +9.71 ± 1.63 | **14.21** | Yes |
| 5D Mortality | 1.023112 ± 0.000102 | 1.024665 ± 0.000127 | 1.02458 | `[1.02291, 1.02491]` | +15.52 ± 1.63 | **20.02** | Yes |

How much the upper bound moves when one discretization parameter is refined (`64` outer paths, refined minus base):

| Change in dual UB (bps) | `b_grid`: finer state grid | `b_action`: 81 vs 41 actions | `b_substep`: 48 vs 24 substeps/yr | Pilot UB SE: old → new penalty |
|---|---:|---:|---:|---:|
| 2D BS | -3.48 ± 0.62 | +0.77 ± 0.08 | +0.17 ± 3.15 | 2.15 → 2.11 |
| 4D Heston+HW | -2.46 ± 0.43 | +0.58 ± 0.06 | +2.11 ± 4.23 | 4.32 → 3.37 |
| 5D Mortality | -1.72 ± 0.46 | +0.62 ± 0.07 | +0.56 ± 4.37 | 4.65 → 3.62 |
| 4D ratchet, seed 2026 | -8.53 ± 1.79 | +0.05 ± 0.02 | -5.06 ± 14.73 | — |

- **All three seed-2026 prices lie inside both brackets.** As the seed table in §1 shows, three of the six other prices lie outside the standard one.
- **The brackets are not rigorous.** Refining the state grid lowers the upper bound by a statistically clear `1.7` to `8.5 bps`, and adding actions raises it slightly. The substep effect is not resolved by this sample size.
- **What narrowed since v2:** the control variate shrank the lower-bound error and the Itô penalty the upper-bound error. The models differ too.

### 3. Shape-Penalty Pilot: a Pareto Trade-off, Not Promoted

A pilot trained with a stronger shape penalty: 2,048 shape states, weights `(2, 2, 8)` in 2D and `(2, 1.5, 8)` in 4D/5D, and samples down to $\tau = 0.005\Delta t$. Results are kept separately in [results_exp_plain/](results_exp_plain/plain_pilot_comparison.json). Arrows go from the current checkpoint to the pilot.

| Checkpoint | Worst Γ | Reduction | Γ violations (of 51,200) | Slices failing 99% (of 118) | PINN − OOS (bps) | Mean PDE RMSE | `ci95_gap_bps` | Pilot price inside |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2D, seed 2026 | -19.82 → -1.16 | 17× | 4,013 → 2,444 | 108 → 80 | -0.1 → +1.9 | 1.11e-03 → 1.52e-03 | 17.2 → 25.9 | Yes |
| 4D, seed 2026 | -4.01 → -0.36 | 11× | 4,001 → 1,970 | 117 → 85 | +2.9 → +21.4 | 1.94e-03 → 2.70e-03 | 17.1 → 25.8 | **No** |
| 5D, seed 2026 | -8.98 → -0.71 | 13× | 4,276 → 3,635 | 116 → 108 | +9.8 → +36.9 | 2.36e-03 → 2.81e-03 | 20.2 → 27.1 | **No** |
| 5D, seed 2028 | -5.10 → -0.31 | 16× | 4,240 → 2,104 | 117 → 97 | -15.6 → +3.4 | 2.14e-03 → 3.28e-03 | — | — |

- **Shape improved a lot.** The worst Γ violation shrank 11–17×, but every pilot model still fails the gate.
- **Pricing got worse.** The 2D surface median went from `5.79` to `14.28 bps`. The brackets widened from `17.2 / 17.1 / 20.2` to `25.9 / 25.8 / 27.1 bps`, and the 4D and 5D pilot prices fall outside them. The one exception is 5D seed 2028, whose price moved closer to its policy value.
- **Decision: not promoted.** The `results/` checkpoints keep the weaker penalty. The pilot was judged against widths of `17.5 / 21.1 / 22.1 bps`, computed with the older dual penalty. The table uses the refreshed widths, which share the pilot's penalty.
- This comparison uses 512 states per slice. The 4,096-state sweep in [Extended Modules §3](#3-sr-26-2-shape-and-residual-sweep-all-nine-checkpoints-fail-the-shape-gate) searches harder and finds worse extremes for the same current checkpoints.

### 4. 4D High-Water-Mark Ratchet GMWB: Fixed Policy, Smaller Bias (3 Seeds)

The old ratchet networks were wrong at **depleted accounts** ($w = 0$, $a > 0$). There the contract is just a stream of guaranteed withdrawals, with an exact piecewise-linear value ([Theorem 5](docs/theory_derivations.md#theorem-5-exact-depleted-account-recursion-and-slope-merging)). `DepletedGMWBDP` now supplies that value, both in training and at evaluation.

**Step 1: the old networks, unchanged, with only the exact depleted value switched on.** `300,000` paired paths per seed:

| Seed | OOS, network at $w=0$ | OOS, exact depleted value | Paired lift ± SE (bps) | PINN − OOS (bps) |
|---:|---:|---:|---:|---:|
| 2026 | 1.122728 | 1.127264 | **+45.35 ± 0.33** | +128.4 → +83.1 |
| 2027 | 1.123797 | 1.127690 | **+38.93 ± 0.42** | +39.6 → +0.7 |
| 2028 | 1.123934 | 1.128065 | **+41.31 ± 0.59** | +89.9 → +48.6 |

The policy gains about 40 bps without any retraining. That is more than the `29.7 bps` by which it used to trail the 2D FD policy.

**Step 2: retraining with the exact value.** `300,000` OOS paths per seed, `128` outer dual paths:

| Metric (mean ± std over 3 seeds) | Before | After |
|---|---:|---:|
| 2D ratchet error vs 2D FD (bps) | 36.6 ± 20.0 | **10.6 ± 3.8** |
| 4D ratchet PINN price | 1.13208 ± 0.00397 | 1.13071 ± 0.00143 |
| 4D own-policy OOS | 1.12362 ± 0.00055 | 1.12764 ± 0.00025 |
| 4D 2D-FD-policy OOS | 1.12658 ± 0.00010 | 1.12637 ± 0.00031 |
| Own − 2D-FD-policy OOS (bps) | -29.7 | **+12.7** (3/3 seeds) |
| PINN − own OOS (bps) | +84.7 ± 45.2 | **+30.7 ± 11.8** |
| PINN − 2D-FD-policy OOS (bps) | +55.0 ± 39.9 | +43.4 ± 11.4 |
| PINN price inside bracket | 0/1 (seed 2026 only) | **3/3** |
| `ci95_gap_bps` | 123.7 (seed 2026 only) | 64.5 / 52.0 / 60.0 |
| Dominance violations, 61-point slice | 12 / 6 / 7, worst -44.6 bps | 1 / 0 / 4, worst -12.2 bps |
| Dominance violations, 2,196-point grid | not measured | 93 / 48 / 127, worst -33.5 / -38.8 / -69.6 bps |

| Model | Inception Price (mean ± std) | OOS LB ± MC SE | Note |
|---|---:|---:|---|
| 2D BS Plain (FD) | 1.01997 | N/A | Deterministic, Gompertz $x_0=65$ |
| 2D BS Ratchet (FD) | 1.12327 | N/A | Ratchet option `+1033.0 bps` |
| 2D BS Ratchet (`fltorch` LM) | 1.12388 ± 0.00112 | N/A | Mean abs. error vs FD `10.6 bps` |
| 4D Plain (`fltorch` LM) | 1.02458 ± 0.00092 | 1.02401 ± 0.00008 | No step-up |
| 4D Ratchet (`fltorch` LM) | 1.13071 ± 0.00143 | **1.12764 ± 0.00013** | Own policy, best lower bound |
| 4D Ratchet, 2D FD policy | N/A | 1.12637 ± 0.00013 | Ignores $v$ and $r$ |

| Seed | 2D error vs FD (bps) | PINN | Own-policy LB ± SE | 2D-FD-policy LB ± SE | Dual UB ± SE | `[lb_95, ub_95]` | `mean_gap_bps` | `ci95_gap_bps` | Inside | Option value bracket (bps) |
|---:|---:|---:|---:|---:|---:|---|---:|---:|:---:|---:|
| 2026 | 14.3 | 1.13156 | 1.12782 ± 0.00023 | 1.12665 ± 0.00023 | 1.13218 ± 0.00084 | `[1.12737, 1.13382]` | +43.6 | **64.5** | Yes | `[+1020.4, +1099.9]` |
| 2027 | 6.7 | 1.12905 | 1.12735 ± 0.00023 | 1.12603 ± 0.00023 | 1.13092 ± 0.00060 | `[1.12690, 1.13210]` | +35.7 | **52.0** | Yes | `[+1016.5, +1084.4]` |
| 2028 | 10.6 | 1.13150 | 1.12774 ± 0.00023 | 1.12643 ± 0.00023 | 1.13192 ± 0.00070 | `[1.12729, 1.13329]` | +41.8 | **60.0** | Yes | `[+1014.7, +1095.4]` |

- **The learned 4D policy now beats the 2D FD policy on all three seeds.** Before, it lost by `29.7 bps` on average.
- **The PINN price is inside its bracket on 3/3 seeds, but still sits high in it:** `+30.7 ± 11.8 bps` above its own policy value. Quote the bracket, not the point price. Most of the narrowing from `+84.7 bps` comes from a better policy (`+40.2 bps`), and only `13.8 bps` from a lower price.
- **Option value.** Across the three seeds the joint brackets span **`[+1014.7, +1099.9] bps`**, with at least 90% sampling coverage per seed by Bonferroni. The 2D FD value is `+1033.0 bps`. A difference of two lower bounds (`+1036.2 bps`) is an estimate, not a bound.
- **Dominance is still violated.** A ratchet can never be worth less than the plain contract. On the full 2,196-point $(w, a, v, r)$ grid it is, at 93 / 48 / 127 points, with worst values of `-33.5 / -38.8 / -69.6 bps`. The 61-point slice at $a = 1$ looks much better and should not be quoted alone.
- **The 4D plain comparison price** (with mortality) falls outside its own bracket on seed 2028.

![fltorch Second-Order LM Breakthrough](results/figures/fig8_fltorch_breakthrough.png)

*Figure 8: 2D accuracy, PDE residuals, PINO errors and the 4D ratchet. Panel (b) shows the 13.9% higher 2D residual, and panel (d) the three ratchet seeds.*

### 5. Parametric PINO: v2, v3 and v4 on 60 Unseen Contracts

- **v2** is a FiLM network trained with Adam. **v3** adds an LM polish, accepted in `9/10` periods.
- **v4 (`FLParametricPINO`)** is a plain `56 × 3` network per period trained by LM from the start, with 12,800 rows for 7,226 parameters. An on-policy polish was accepted in `10/10` periods.

The main reference is the out-of-sample value of a 4D control-randomized LSM policy (`25k` regression and `40k` OOS paths). It is a lower bound, so a positive error can also mean that LSM is suboptimal.

| Metric (`n = 60`, vs LSM OOS) | FiLM-PINO v2 (Adam) | FiLM-PINO v3 (LM polish) | `FLParametricPINO` v4 |
|---|---:|---:|---:|
| RMSE (bps) | 40.9 | 36.3 | 32.8 |
| Median abs error (bps) | 31.3 | 28.6 | 28.5 |
| Mean abs error (bps) | 34.2 | 29.9 | 28.3 |
| Mean signed error (bps) | +31.2 | +9.9 | +28.1 |
| Std of signed error (bps) | 26.7 | 35.2 | 17.2 |
| Max abs error (bps) | 86.9 | 98.8 | 74.2 |
| Contracts > 2 SE below the LSM lower bound | 5 | 16 | 0 |
| Trainable parameters per period | 286,561 | 286,561 | **7,226** (39.7× fewer) |
| Train time (s) | 229.9 | 328.4 | 260.6 |

| Paired change in absolute error, mean ± SE (wins) | vs LSM OOS | vs `v4_own_OOS` | Reading of the LSM column |
|---|---:|---:|---|
| v4 vs v2 | -5.8 ± 2.5 (39/60) | -7.3 ± 1.8 (42/60) | Nominal `p ≈ 0.023`; fails the 3-way Bonferroni level `0.0167` |
| v4 vs v3 | -1.6 ± 3.1 (30/60) | -14.8 ± 3.4 (44/60) | Not significant |
| v3 vs v2 | -4.3 ± 4.0 (37/60) | +7.5 ± 3.5 (26/60) | Not significant |

- **v4 against v2 is suggestive, not established.** The gain of `5.8 ± 2.5 bps` has a nominal `p ≈ 0.023`. With three pairwise comparisons the Bonferroni level is `0.0167`, so it fails.
- **v4 and v3 are statistically indistinguishable** against LSM: `-1.6 ± 3.1 bps`.
- Contracts share one training seed. Parameter counts are read from the checkpoints and are not in the JSON.

**Against the value of v4's own policy (`v4_own_OOS`).** This separates pricing error from LSM suboptimality. v4's policy beats LSM on 60/60 contracts, by `25.0 bps` on average. The reference is not neutral, because it comes from v4 itself.

| Rank | Model | Mean (bps) | MAE (bps) | RMSE (bps) | > 2 SE below | Bonferroni below | Worst (bps) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | v4 | +3.1 | 11.3 | 13.7 | 15/60 | 9/60 | #56: -31.9 |
| 2 | v2 | +6.1 | 18.6 | 22.1 | 17/60 | 13/60 | #26: -36.9 |
| 3 | v3 | -15.1 | 26.1 | 35.3 | 35/60 | 29/60 | #26: -116.2 |

v4 is close on average (`+3.1 bps`), but **15 of 60 prices are more than 2 SE below what v4's own policy earns, 9 of them after Bonferroni**. Contract #56 is worst at `-31.9 bps`. These are pricing errors, not noise.

#### Aligned Dual Certificates for All 60 Contracts

Each certificate now uses exactly the contract, checkpoint and policy that were evaluated (`64` outer dual paths, `100,000` primal paths, checkpoint SHA-256 stored).

| Contracts certified | Mean UB − LB (bps) | Mean 95% gap (bps) | PINO price inside | Below / above its interval |
|---:|---:|---:|---:|---:|
| **60 / 60** | +19.1 | **30.4** | 39/60 (65%) | 17 / 4 |

"Certificate" is the module's name for a per-contract, sampling-only bracket. The intervals are pointwise and say nothing about other contracts in the parameter box.

#### Throughput and SCR on the 10,000-Policy Book

Same `10,000`-policy × `1,000`-scenario stress as Stage 3. v4 trains in FP64 and prices in FP32.

| Model | Time (s) | Throughput (val/s) | 99.5% VaR SCR ($) | 99.5% ES ($) | Bootstrap SE ($) |
|---|---:|---:|---:|---:|---:|
| FiLM-PINO v2 | 1.293 | 7,733,143 | 244,378 | 312,066 | 34,495 |
| FiLM-PINO v3 | 1.312 | 7,623,647 | 241,658 | 308,836 | 34,247 |
| `FLParametricPINO` v4 | 0.216 | 46,218,752 | 244,102 | 311,916 | 34,656 |

v4 is `6.0×` faster than v2 and gives almost the same SCR. With `1,000` scenarios the sampling error is large. [Extended Modules §5](#5-solvency-ii-qmc-importance-sampling-forward-run-and-fp32-parity) shows how importance sampling reduces it.

---

## Extended Modules (`scripts/run_v3_modules.py`)

Numbers come from [results/v3_modules_metrics.json](results/v3_modules_metrics.json) (full tables: [results/tables/v3_modules_summary.md](results/tables/v3_modules_summary.md)). Total runtime was `478.3 s` on the RTX 2080 with `--sr-points 4096`, seed `2026`.

> **57 non-finite values are stored as `null` in this file** and listed under `json_nonfinite_conversions`. Of these, 22 are the diagnostic `var_995_raw_cdf` in 22 of 32 importance-sampling replicates: the raw, unnormalized weights do not always reach the 99.5% level. The headline VaR does not use that field. The other 35 are surrender-boundary entries at `k = 5`, where no boundary exists.

### 1. Heston + Hull–White Calibration and Five-Regime MC Parity

The calibrator fits 5 × 7 synthetic implied vols with `2 bps` of noise to an RMSE of `1.653 bps` (max `3.629`). That is a round trip, because the same formula generates and fits the quotes. The real test is the comparison with a full Heston + HW1F simulation (`60,000` antithetic paths), now over 5 parameter regimes with 35 quotes each. Both formulas and both simulations use the same zero yield per maturity. Values are in bps of implied vol.

| Regime (35 quotes each) | Hybrid − MC RMSE | Hybrid − MC max | Pure Heston − MC RMSE | Mean MC SE | Uplift RMSE | Uplift outside 2 SE | Simulation-error RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 7.7 | 13.3 | 31.9 | 7.7 | 3.6 | 19/35 | 7.3 |
| high vol-of-vol | 23.2 | 58.3 | 42.4 | 7.4 | 6.1 | 28/35 | 24.1 |
| slow variance reversion | 16.6 | 44.9 | 37.0 | 9.4 | 5.7 | 22/35 | 16.1 |
| high rate volatility | 9.9 | 21.7 | 98.5 | 7.9 | 7.5 | 19/35 | 8.1 |
| negative equity-rate correlation | 6.3 | 15.4 | 31.5 | 7.8 | 3.4 | 25/35 | 6.2 |

- **The hybrid H1-HW formula is far closer than pure Heston in every regime:** RMSE `6.3–23.2` against `31.5–98.5 bps`.
- **It is still an approximation.** The rate-driven vol uplift differs from the simulated one by more than 2 SE on 19 to 28 of 35 quotes. In the high vol-of-vol regime most of the remaining error comes from the simulation's own time step.

### 2. Brigo–Mercurio `TimeDependentHW1F`: a Standalone Curve Demonstrator

The model reproduces 12 synthetic zero rates by construction (max discount-factor error `0.0`, tolerance `1e-13`) and fits 18 caplets with RMSE `0.0694 bps`. **No pricing, hedging or risk result in this repository uses it.** The 4D and 5D solvers keep a constant `theta_r`. Projecting this curve onto one constant matches the 10-year rate but misses other maturities by up to `57.5 bps`.

### 3. SR 26-2 Shape and Residual Sweep: All Nine Checkpoints Fail the Shape Gate

[SR 26-2, *Revised Guidance on Model Risk Management*](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) (April 17, 2026) superseded SR 11-7 (2011). The function names and JSON keys keep `sr11_7` for historical reasons. The thresholds below are choices of this project, not requirements of either letter, and passing them would not be a regulatory validation.

The sweep covers all 9 plain checkpoints and **118 slices** each: 100 time slices (10 periods × 5 times × interior and depleted corner) and 18 one-sided anniversary checks, with **4,096 states per slice**. A Greek below $-10^{-3}$ is a violation, and a slice passes if at most 1% of its states violate.

| Model | Checkpoint | Δ violations (worst) | Γ violations (worst) | $V_a$ violations (worst) | Max PDE RMS | Slices failing 99% | PDE gate | Shape gate |
|---|---|---:|---:|---:|---:|---:|:---:|:---:|
| 2D | `fl_pinn_2d.pt` | 27,294 (-7.24e-02) | 31,749 (-2.41e+01) | 16,310 (-4.82e-02) | 2.48e-03 | 108/118 | Pass | **FAIL** |
| 2D | `fl_pinn_2d_s2027.pt` | 32,582 (-4.80e-02) | 53,170 (-3.66e+00) | 12,480 (-1.13e-02) | 2.10e-03 | 108/118 | Pass | **FAIL** |
| 2D | `fl_pinn_2d_s2028.pt` | 35,831 (-3.47e-02) | 42,685 (-2.05e+00) | 14,140 (-2.87e-02) | 1.51e-03 | 107/118 | Pass | **FAIL** |
| 4D | `fl_pinn_4d.pt` | 21,435 (-8.30e-02) | 32,145 (-6.27e+00) | 9,482 (-5.21e-02) | 2.52e-03 | 115/118 | Pass | **FAIL** |
| 4D | `fl_pinn_4d_s2027.pt` | 21,442 (-1.11e-01) | 35,414 (-7.67e+00) | 10,220 (-2.33e-02) | 3.47e-03 | 118/118 | Pass | **FAIL** |
| 4D | `fl_pinn_4d_s2028.pt` | 24,453 (-7.44e-02) | 31,892 (-6.08e+00) | 9,481 (-8.05e-02) | 3.10e-03 | 113/118 | Pass | **FAIL** |
| 5D | `fl_pinn_5d.pt` | 19,193 (-7.39e-02) | 34,626 (-8.56e+00) | 5,212 (-2.43e-02) | 3.49e-03 | 118/118 | Pass | **FAIL** |
| 5D | `fl_pinn_5d_s2027.pt` | 19,184 (-9.45e-02) | 36,619 (-1.23e+01) | 6,082 (-5.85e-02) | 2.50e-03 | 115/118 | Pass | **FAIL** |
| 5D | `fl_pinn_5d_s2028.pt` | 15,682 (-8.01e-02) | 33,985 (-4.07e+00) | 7,522 (-2.83e-02) | 3.34e-03 | 118/118 | Pass | **FAIL** |

- **PDE gate: 9/9 pass.** The largest slice RMS is `3.49e-03`, against a limit of `5e-03`.
- **Shape gate: 0/9 pass.** Between 107 and 118 of the 118 slices fail. A small PDE residual does not guarantee monotone or convex prices.
- **Do not use the raw second-order Greeks near depleted accounts or just before an anniversary.** That is where the extreme Γ values sit.
- The older single-slice check ($t = 0.5$, 512 points) also fails in all three dimensions. See [docs/methodology.md](docs/methodology.md#162-sr-26-2-validator).

### 4. IFRS 17 with a Non-Financial Risk Adjustment

`1,000` synthetic policies and `500` scenarios, valued with PINO v4 at a 75% confidence level. IFRS 17 paragraphs 37 and B86–B92 define the risk adjustment as compensation for **non-financial** risk, so the headline now uses mortality and lapse shocks. The old market-shock figure is kept as an illustration only.

| Component ($) | In-Force (headline) | New Business, 5% Load (headline) | New Business, No Load | In-Force, Illustrative Proxy | New Business, Illustrative Proxy |
|---|---:|---:|---:|---:|---:|
| RA basis | Mortality + lapse | Mortality + lapse | Mortality + lapse | Market shocks | Market shocks |
| Premium | 104,090.96 | 105,000.00 | 100,000.00 | 104,090.96 | 105,000.00 |
| Best Estimate Liability (BEL) | 100,151.05 | 96,483.81 | 96,483.81 | 100,151.05 | 96,483.81 |
| **Risk Adjustment (RA)** | 90.69 | 110.08 | 110.08 | 3,860.46 | 6,961.09 |
| **CSM** | 3,849.22 | 8,406.11 | 3,406.11 | 401.47 | 1,555.10 |
| Loss component | 0.00 | 0.00 | 0.00 | 322.02 | 0.00 |
| Profitable / onerous groups | 9 / 0 | 6 / 0 | 6 / 0 | 5 / 4 | 6 / 0 |
| Cost-of-capital RA | 84.78 | 104.36 | not stored | 11,779.34 | 18,293.28 |
| `relative_identity_error` | 0e+00 | 0e+00 | not stored | 0e+00 | 0e+00 |

- **New business is profitable even with a `$0` load.** The fee margin of `$3,516.19` exceeds the non-financial RA of `$110.08`, which leaves a CSM of `$3,406.11`. The earlier opposite conclusion came from using market risk as the RA.
- **The CSM is released group by group**, each on its own coverage units. The identity `BEL + RA + CSM − Loss = Premium` holds with relative error `0`, by construction.
- **Limits:** shock sizes are illustrative and not calibrated to experience, expense risk and acquisition costs are missing, and eligibility for the Variable Fee Approach is not assessed.

### 5. Solvency II: QMC Importance Sampling, Forward Run and FP32 Parity

| Measure | Large book, 8 scrambles | Showcase book, 32 scrambles | Equal-budget plain MC, measured | Measured SE Reduction |
|---|---:|---:|---:|---:|
| Policies × scenarios | 10,000 × 8,192 | 1,000 × 32,768 | 1,000 × 32,768 | — |
| 99.5% VaR ± SE ($) | 241,291 ± 1,639 | **24,205 ± 71** | 24,345 ± 365 | **5.2×** |
| 99.5% ES ± SE ($) | 289,066 ± 1,106 | 28,993 ± 88 | 28,874 ± 508 | **5.8×** |
| 95% Student-$t$ interval for VaR ($) | not stored | `[24,056, 24,344]` | `[23,392, 24,879]` | — |
| Effective sample size | 272 (3.3%) | 758 (2.3%) | — | — |

The first column is the earlier 10,000-policy run, the others use the 1,000-policy showcase book (AUM `$104,091`). Dollar amounts are therefore not comparable between columns 1 and 2. The SE reduction is now **measured** against a separate plain-MC run of the same size.

**One-year forward run (corrected).** `1,000` policies × `50,000` scenarios, `200M` valuations in `6.2 s`:

| 99.5% VaR ($) | % of AUM | Bootstrap SE ($) | 99.5% ES ($) | First-year death benefits ($) | Surrender at $t = 1$ |
|---:|---:|---:|---:|---:|---:|
| **26,501** | 25.46% | 355 | 31,435 | 731.3 | 11.53% |

- **What was fixed:** the old code aged policies twice, which raised the hazard by 8.87%. Death benefits are now paid within the year, and the bootstrap resamples antithetic pairs.
- **Scope:** one rider portfolio under pricing dynamics. It is not an undertaking-level Article 101 calculation.
- **FP32 vs FP64:** the largest price error over `1,000 × 1,000` valuations is `0.0237 bps`.

### 6. How Accurate Is the 2D FD Reference?

| Grid $n_w \times n_a \times n_\tau$ | Inception price | Change (bps) | Observed order | Kink offset (cells) | Seconds |
|---|---:|---:|---:|---:|---:|
| 41×14×10 | 1.021757064 | — | — | 0.50 | 0.06 |
| 81×26×20 | 1.021929385 | +1.7232 | — | 0.50 | 0.15 |
| 161×51×40 | 1.022123168 | +1.9378 | -0.17 | 0.00 | 0.50 |
| 321×101×80 | 1.022135986 | +0.1282 | 3.92 | 0.00 | 3.03 |
| 641×201×160 | 1.022139349 | +0.0336 | 1.93 | 0.00 | 53.08 |

- The standard `161×51×40` grid differs by `-0.173 bps` from a second-order Richardson extrapolation. This is a sensitivity, **not a proven error bound**.
- Over the inception surface it differs from the `641×201×160` grid by at most `0.780 bps`.
- **The observed order is erratic** (`3.92`, then `1.93`). The two coarsest grids do not align with the withdrawal kinks at multiples of $G$, so part of their change is a kink-alignment effect rather than truncation error.

### 7. Hedging with a Gamma Leg: the Benefit Reverses Under Costs

Weekly rebalancing on **50,000 common paths**. `pinn_dvr` hedges delta, vega and rho. `pinn_dvr_gamma` adds a rolling at-the-money straddle. Costs are now charged on all four legs: 10 bps on equity, 2 on bonds, 5 on variance swaps and 20 on option premium. A no-trade band of 0.1 applies when costs are on.

| Model | Cost (bps) | Strategy | RMSE (bps) | CVaR 99% (bps) | Equity cost | Bond cost | Var-swap cost | Option cost | Total cost (bps) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4D, mortality off | 0 | `pinn_dvr` | **85.8** | 260.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4D, mortality off | 0 | `pinn_dvr_gamma` | **33.1** | 71.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4D, mortality off | 10 | `pinn_dvr` | **104.2** | 355.7 | 35.1 | 6.1 | 15.1 | 0.0 | 56.3 |
| 4D, mortality off | 10 | `pinn_dvr_gamma` | **142.7** | 361.8 | 36.3 | 6.0 | 12.7 | 77.1 | 132.2 |
| 5D, expected hazard | 0 | `pinn_dvr` | **90.1** | 264.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5D, expected hazard | 0 | `pinn_dvr_gamma` | **38.8** | 81.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5D, expected hazard | 10 | `pinn_dvr` | **104.9** | 365.4 | 35.8 | 5.7 | 15.9 | 0.0 | 57.4 |
| 5D, expected hazard | 10 | `pinn_dvr_gamma` | **141.7** | 377.3 | 37.2 | 5.7 | 13.5 | 78.7 | 135.1 |
| 4D, Gompertz | 0 | `pinn_dvr` | **83.0** | 258.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4D, Gompertz | 0 | `pinn_dvr_gamma` | **31.7** | 67.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4D, Gompertz | 10 | `pinn_dvr` | **97.3** | 342.7 | 34.7 | 5.5 | 9.2 | 0.0 | 49.4 |
| 4D, Gompertz | 10 | `pinn_dvr_gamma` | **132.4** | 342.5 | 35.9 | 5.5 | 6.6 | 74.6 | 122.6 |

- **Without costs the straddle cuts RMSE by 57–62%:** `85.8→33.1`, `90.1→38.8` and `83.0→31.7 bps`.
- **With costs it makes the hedge worse on every model:** `104.2→142.7`, `104.9→141.7` and `97.3→132.4 bps`. Option trading alone costs `75–79 bps`. The earlier positive result charged only the equity leg.
- **The straddle is synthetic**, with no smile or quote risk, and the cost ratios are illustrative.
- **The ledger closes** to between `1.5e-10` and `1.8e-10 bps`.

A Whalley–Wilmott no-trade band on the equity leg does save costs:

| Hedge at 10 bps cost | Band Scale | Mean Cost (bps) | P&L Std (bps) | P&L RMSE (bps) |
|---|---:|---:|---:|---:|
| 2D FD delta, daily, 500 paths | 0.0 | 105.19 | 64.22 | 121.96 |
| 2D FD delta, daily, 500 paths | 0.1 | 52.53 | 53.87 | 75.08 |
| 4D PINN delta–vega–rho, weekly, 400 paths | 0.0 | 125.81 | 100.08 | 150.75 |
| 4D PINN delta–vega–rho, weekly, 400 paths | 0.1 | 111.81 | 100.63 | 141.53 |

### 8. Fair-Fee Frontier, Checked by Monte Carlo

Fair fees $\alpha^*$ solve $V(0; \alpha^*) = 1$ by Newton iteration on PINO v4. `12/12` roots converged (penalty `10%`, $\rho_{Sv} = -0.7$).

| Fair Fee (bp) | $x_0 = 60$ | $x_0 = 65$ | $x_0 = 70$ | $d\alpha^*/dg$ at $x_0 = 65$ | $d\alpha^*/d\kappa$ at $x_0 = 65$ |
|---|---:|---:|---:|---:|---:|
| $g = 6\%$ | 193.72 | 193.81 | 191.66 | 0.0394 | -0.0772 |
| $g = 8\%$ | 202.96 | 202.88 | 200.21 | 0.0537 | -0.0947 |
| $g = 10\%$ | 217.22 | 216.76 | 212.44 | 0.0888 | -0.1579 |
| $g = 12\%$ | 239.21 | 238.57 | 232.84 | 0.1284 | -0.1731 |

Each root was repriced with `50,000` paths under the PINO's own policy. The largest price error is `|ε| = 17.3 bps`, which implies a fee error of at most `|Δα*| = 5.87 bp`. The largest price error and the largest fee error belong to different contracts. Implicit-function sensitivities match re-solved finite differences to a relative `1.0e-4`. The simulated value is a lower bound, so the implied corrections tend to be one-sided.

### 9. 4D Surrender Free Boundary

$w^*$ is the wealth above which surrender beats the best withdrawal, scanned over $w \in [0.05, 4]$ with the current 4D checkpoint at $a = 1$.

| $w^*$ at $k=1$, $a=1$ | $r = 0.01$ | $r = 0.03$ | $r = 0.05$ |
|---|---:|---:|---:|
| $v = 0.02$ | 2.1352 | 2.0725 | 2.0091 |
| $v = 0.04$ | 2.1629 | 2.0992 | 2.0353 |
| $v = 0.08$ | 2.2188 | 2.1528 | 2.0878 |

- **At `k = 1`** a boundary exists at 9/9 points. In the base state ($v = 0.04$, $r = 0.03$) it is $w^* = $ **`2.0992`**. It rises with variance and falls with the short rate.
- **At `k = 5`** no boundary exists, as expected: remaining fees cost `7.2%` of wealth, less than the `10%` penalty.
- No independent 4D reference for the boundary is available.

### 10. `fltorch` 2D Architecture & Solver Ablation (`11/11 ok`)

Errors are against `FD2DSolver` on the final contract period after 25 LM steps, one seed.

| Run | Architecture | Params | ms/step | Final Loss | Median (bps) | Mean (bps) | Max (bps) |
|---|---|---:|---:|---:|---:|---:|---:|
| `rwf_mlp` | `rwf_mlp` | 2,370 | 41.6 | 2.59e-05 | 9.68 | 15.9 | 186.4 |
| `mlp` | `mlp` | 2,273 | 38.2 | 3.34e-05 | 10.55 | 17.2 | 195.6 |
| `lm_exact` | `mlp` | 521 | 25.6 | 7.83e-05 | 21.41 | 33.9 | 284.2 |
| `modified_mlp` | `modified_mlp` | 2,529 | 53.1 | 1.88e-04 | 33.98 | 53.0 | 370.5 |
| `lm_auto` | `modified_mlp` | 2,529 | 53.6 | 1.88e-04 | 33.98 | 53.0 | 370.5 |
| `lm_woodbury` | `modified_mlp` | 2,529 | 53.9 | 1.88e-04 | 33.98 | 53.0 | 370.5 |
| `lm_geodesic` | `modified_mlp` | 2,529 | 92.4 | 2.39e-04 | 40.03 | 62.9 | 424.8 |
| `lm_cg_nystrom` | `modified_mlp` | 2,529 | 180.7 | 4.11e-04 | 45.08 | 80.7 | 548.9 |
| `lm_cg_kfac` | `modified_mlp` | 2,529 | 236.8 | 5.10e-04 | 83.94 | 124.9 | 646.3 |
| `lm_ntk_balance` | `modified_mlp` | 2,529 | 59.1 | 1.53e-03 | 177.09 | 240.1 | 1,106.1 |
| `fourier_mlp` | `fourier_mlp` | 3,201 | 37.9 | 1.13e-05 | 977.82 | 2141.2 | 15,125.7 |

- `rwf_mlp`, the production choice, is best by median, but its lead over `mlp` is under `1 bps`.
- `lm_auto`, `lm_woodbury` and `modified_mlp` are the same computation, so there are nine distinct results. `lm_exact` also uses a smaller network.
- `fourier_mlp` has the lowest training loss and by far the worst error.

---

## Independent Audit Notes

### v1/v2 Audit

Before the v2 results were frozen, an independent quantitative audit identified and resolved five subtle modeling and benchmarking issues:

1. **Net Guarantee Liability SCR ($V - W$):** Solvency II SCR was moved from gross contract value $V$ to insurer net rider liability $V - W$ (segregated fund assets $W$ offset policyholder account value), locking in the economically required loss–equity correlation of `-0.955` (`-0.954` at `50k` scenarios, `-0.958` on 1-year forward BOF).
2. **Boundary Invariants under Mortality:** Enforced the exhausted-contract zero-continuation condition $(w, a) = (0, 0) \implies V = 0$ in both impulse operators and training pools (`w_zero = 20.0`), and replaced the zero-mortality $a = 0$ closed form with exact 1-homogeneity $V - w V_w = 0$ whenever mortality $> 0$.
3. **Degenerate Zero-Wealth Surrender Guard:** Added `w > 1e-6` to surrender eligibility alongside tie-break tolerance `1e-6`, eliminating spurious zero-wealth surrender classification.
4. **Passive Fund Hedging Baseline:** Added `separate_account` ($E_t = W_t$, $\Delta = 1$) alongside cash-only `unhedged` across 2D, 4D, 5D, and FiLM-PINO portfolio backtests so active dynamic hedging gains are benchmarked honestly against holding the underlying fund.
5. **Fair Batched Nested MC & End-to-End Speedup:** Upgraded Nested MC to GPU-batched outer evaluation (`outer_batch_size=100`, `1,000` inner paths) and reported both measured inference-only (`111,271.0×`) and measured end-to-end including training (`622.3×`) speedups alongside explicit `Measured` vs `Extrapolated` disclosure.

### v3 Audit and Later Reviews

A second audit covered the v3 upgrade: see [docs/v3_audit_report.md](docs/v3_audit_report.md). That report is a historical record, so its numbers differ from those above. A later hostile review of v4 (14 major findings) led to the Phase 2 code fixes and the Phase 3 re-runs. Current status:

| Finding | What changed | Status |
|---|---|---|
| **Ratchet price biased high, policy worse than 2D FD** | Exact depleted-account recursion, retrained on 3 seeds | **Policy fixed. Bias reduced** from `+84.7` to `+30.7 bps`, dominance violations remain |
| **5D price outside its bracket** | Shape penalty, protected inception rows, 3 seeds, tighter penalty in the dual | **Fixed for the primary seed.** Seed 2028 still misses |
| **PINO claims based on 20 contracts** | 60 contracts, own-policy decomposition, 60 aligned certificates | **Claims corrected.** v4 vs v2 fails Bonferroni |
| **Forward 1-year run aged policies twice** | Issue age kept fixed, substep death benefits, pair bootstrap | **Fixed** |
| **Variance swap had a spurious drift** | Centered on $E[Y^+]$ of the truncated Euler step | **Fixed.** v1/v2 hedging tables have not been re-run |
| **Gamma hedge charged only equity costs** | Costs on all four legs, 50,000 paths | **Fixed.** The conclusion reversed |
| **IFRS 17 RA used market risk** | Mortality and lapse shocks, release per group | **Fixed**, shock sizes are illustrative |
| **PDE checks covered one time slice** | 118-slice SR 26-2 sweep over all nine checkpoints | **Reporting fixed. All nine fail the shape gate** |

**Test suite:** `398` tests, all passing in the last full CUDA run (`146.7 s`, console result, not stored in JSON).

---

## Quickstart & Reproducibility (PowerShell)

```powershell
# 1. Editable install (Python >= 3.11, PyTorch with CUDA recommended).
#    Installs forward-laplacian-torch>=0.4.1,<0.5, which is imported as fltorch.
pip install -e .

# 2. Run the 398 unit tests (~150 s on RTX 2080)
$env:PYTHONPATH = "src;tests"
python -m unittest discover -s tests -v

# 3. Core v1/v2 stages
python scripts/run_all_experiments.py --mode standard --stages 1 2a 2b 3 plots
# The dual stage passes method="nested_mc" explicitly, so it still reproduces the v2 estimator.
python scripts/run_upgrades.py --mode standard --stages dual solvency2 hedging extensions plots dashboard

# 4. Plain PINNs, 3 seeds. Read the note below first, and never write to results/.
python scripts/run_fltorch_benchmarks.py --mode standard --stages pinn2d pinn4d pinn5d --pinn-seeds 2026 2027 2028 --out-dir results_repro

# 5. Standard dual brackets for the saved checkpoints
python scripts/run_fltorch_benchmarks.py --mode standard --stages dual_fl

# 6. High-budget brackets and discretization sensitivity (~13 min). Writes to results_exp_gap/.
python scripts/run_gap_tightening.py

# 7. Ratchet, 3 seeds (~18 min). Stored seeds are reused, so use a new --out-dir to retrain them.
python scripts/run_fltorch_benchmarks.py --mode standard --stages ratchet4d --ratchet-seeds 2026 2027 2028

# 8. PINO: full training, then the 60-contract evaluation with 60 certificates (~29 min)
python scripts/run_fltorch_benchmarks.py --mode standard --stages pino_v3 pino_v4 --out-dir results_repro_pino
python scripts/run_fltorch_benchmarks.py --mode standard --stages pino_v4 --pino-eval-only --pino-refresh-certs

# 9. Extended modules (~8 min). Needs the fl_*.pt and pino_4d_v4.pt checkpoints.
python scripts/run_v3_modules.py --sr-points 4096

# 10. Figure 8 and dashboard, core tables, and the documentation check
python scripts/run_fltorch_benchmarks.py --stages plots dashboard
python scripts/generate_report.py --metrics results/metrics.json --out-dir results/tables
python scripts/verify_docs_consistency.py
```

Step 8 trains in `results_repro_pino`, which first needs a copy of `results/metrics.json` and `results/checkpoints/`.

**Why `src;tests`?** An installed package can shadow the local `tests` folder, so `python -m unittest tests.test_x` may pick up the wrong module. `unittest discover -s tests` and a `PYTHONPATH` with both folders avoid that.

### Reproducing the Plain 2D/4D/5D Results

**The current `standard` preset is not the one behind the headline plain results.** The preset in `run_fltorch_benchmarks.py` still holds the stronger, unpromoted settings of the shape-penalty pilot. The checkpoints in `results/` were trained with these settings, which are stored per seed under `config`:

| Setting | Headline checkpoints | Current `standard` preset | Command-line override |
|---|---|---|---|
| Shape states `n_no_arb` | 1,024 | 2,048 | `--pinn-n-no-arb 1024` |
| Collocation passes | 2 | 3 | `--pinn-n-rad-passes 2` |
| Inception share, 2D / 4D / 5D | 0.10 | 0.10 / 0.12 / 0.15 | `--pinn-inception-frac 0.10` |
| Shape weights (Δ, Γ, $V_a$) | (1.0, 0.5, 6.0) | (2, 2, 8) in 2D, (2, 1.5, 8) in 4D/5D | None, edit the preset |
| Shape margin | 0 | 1e-4 | None, edit the preset |

- **Step 4 as written reproduces the pilot configuration.** For the headline configuration, edit the last two rows in the preset and add the three flags.
- **Even then the match is not exact.** The shape sampler and the best-iterate restore changed after these checkpoints were trained. The saved checkpoints are the record: their SHA-256 hashes are in `run_manifest`.
- **Do not run step 4 without `--out-dir`.** Stored seeds are reused only if their preset matches, so the run would replace the headline checkpoints.

### Safeguards and Provenance

- **Quick runs cannot overwrite `results/` by accident.** `run_fltorch_benchmarks.py --mode quick` and `run_v3_modules.py --ablation-mode quick` write to `results_quick/` and refuse `results/` unless `--force-overwrite` is given. `run_all_experiments.py` and `run_upgrades.py` have no such guard, so always pass `--out-dir results_smoke` to their quick runs.
- **`run_manifest`** in the metrics files records the command, versions, GPU, git commit and checkpoint hashes. `stage_runs` names the run behind each stage. The stored runs used Python `3.13.5`, PyTorch `2.11.0+cu128`, `fltorch 0.4.1` and a working tree with uncommitted changes (`git_dirty = true`).
- **Unknown options now raise an error** in the benchmark runner instead of being dropped.
- **`verify_docs_consistency.py`** compares the numbers in this README, the methodology and the run queue with the JSON files.
- Open work is listed in **[RUN_QUEUE.md](RUN_QUEUE.md)** (in Norwegian).

---

## Repository Structure

```text
PinnSurance/
├── README.md                                  # Project overview & empirical results
├── RUN_QUEUE.md                               # Completed runs & open work (Norwegian)
├── AUTONOMOUS_LOG.md                          # Timeline of the Phase 0-3 review and re-runs
├── pyproject.toml                             # Package configuration
├── docs/
│   ├── methodology.md                         # Numerical methods & full results
│   ├── theory_derivations.md                  # 15 theorems with proofs
│   ├── pinnsurance_report.tex / .pdf          # Technical report
│   └── v3_audit_report.md                     # Historical v3 audit (unchanged)
├── scripts/
│   ├── run_all_experiments.py                 # Core staged CLI runner (quick / standard / paper)
│   ├── run_upgrades.py                        # v2 upgrades CLI (dual, solvency2, hedging, extensions, plots, dashboard)
│   ├── run_fltorch_benchmarks.py              # fltorch LM CLI (PINN, Ito dual, PINO v3/v4, ratchet, Fig 8, dashboard)
│   ├── run_v3_modules.py                      # Extended modules CLI (calibration, SR 26-2, IFRS 17, hedging, fair fee, ...)
│   ├── run_gap_tightening.py                  # High-budget dual brackets & discretization sensitivity
│   ├── verify_docs_consistency.py             # Checks the docs against the metrics files
│   └── generate_report.py                     # Core CSV + Markdown report generator
├── src/pinnsurance/
│   ├── specs.py                               # Unified contract, market, payoff & domain specs
│   ├── sim/paths.py                           # GPU SDE simulator (2D BS, 4D Heston+HW, 5D CIR)
│   ├── solvers/
│   │   ├── fd_2d.py                           # Fine-grid 2D Rannacher + CN + PCHIP FD solver
│   │   ├── fd_2d_ratchet.py                   # 2D FD solver for High-Water-Mark Ratchet GMWB & Lifetime GLWB
│   │   ├── lsm.py                             # Control-Randomized LSM & OOS policy evaluator
│   │   ├── nested_mc.py                       # Batched CRN Nested MC pricer & bump Greeks
│   │   ├── dual_bounds.py                     # Brown-Smith-Sun (2010) dual estimates: nested MC & Ito penalty
│   │   ├── ratchet_dual.py                    # Ito dual bounds & CV-OOS policy values for the ratchet
│   │   └── pino_certificate.py                # Per-contract primal-dual brackets for PINO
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
│   │   └── fl_ratchet_pinn.py                 # FP64 LM Ratchet GMWB (2D/4D) & exact DepletedGMWBDP
│   ├── hedging/
│   │   ├── backtest.py                        # Self-financing 2D & 4D DVR backtester with no-trade bands
│   │   ├── second_order_hedge.py              # DVR + gamma hedge with a rolling straddle & four-leg costs
│   │   └── stress_lab.py                      # TC frontier, misspecification, 5D/PINO book hedging & Ito attribution
│   ├── benchmarks/
│   │   ├── fltorch_ablation.py                # Architecture & solver ablation
│   │   ├── ifrs17.py                          # IFRS 17 valuation, non-financial RA & per-group CSM release
│   │   └── solvency2.py                       # 500M streaming SCR, QMC+IS SCR, 1-yr forward BOF, attribution & heatmap
│   ├── calibration/
│   │   ├── market_calibrator.py               # Hybrid H1-HW Heston + Hull-White 1F calibrator
│   │   └── yield_curve_hw.py                  # Brigo-Mercurio TimeDependentHW1F curve fit
│   ├── analysis/
│   │   ├── fair_fee_surface.py                # Newton fair-fee frontier with IFT sensitivities
│   │   ├── free_boundary.py                   # QVI surrender & withdrawal boundaries
│   │   ├── higher_greeks.py                   # SR 26-2 / SR 11-7 diagnostics & full Hessian Greeks
│   │   └── sensitivity.py                     # rho_vr sweep, age-65 Gompertz-CIR bridge & behavioral lapse spectrum
│   └── viz/
│       ├── plots.py                           # Core 300 DPI publication figures (Fig 1-4)
│       ├── plots_extended.py                  # Extended 300 DPI publication figures (Fig 5-7)
│       ├── plots_fltorch.py                   # fltorch publication figure (Fig 8)
│       └── dashboard.py                       # Self-contained offline HTML5 executive dashboard builder
├── tests/                                     # 398 unit tests covering solvers, models, hedging, S2, extended modules & viz
├── results_exp_gap/                           # Dual-gap and discretization study
├── results_exp_plain/                         # Shape-penalty pilot (not promoted)
├── results_exp_ratchet/                       # Ratchet counterfactual & pre-fix backup
└── results/
    ├── metrics.json                           # Core machine-readable metrics
    ├── upgrades_metrics.json                  # v2 upgrades machine-readable metrics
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

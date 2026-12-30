# PinnSurance — Mathematical & Algorithmic Methodology

This document describes the mathematical formulation, numerical design and current results of `src/pinnsurance/`. Proofs are in [theory_derivations.md](theory_derivations.md), and a self-contained report is in [docs/pinnsurance_report.pdf](pinnsurance_report.pdf) ([docs/pinnsurance_report.tex](pinnsurance_report.tex)). Numbers come from the metrics files in `results/` and `results_exp_*/`, unless a passage says otherwise.

---

## 1. State Normalization & Unified Specification (`specs.py`)

All solvers (`FD2DSolver`, `FD2DRatchetSolver`, `ControlRandomizedLSM`, `NestedMCPricer`, `BackwardQVIPINN`, `FLBackwardQVIPINN`, `FLRatchetQVIPINN`, `GMWBPINO`, `FLParametricPINO`, `dual_bounds`, and the dynamic hedging engines) import their definitions from `pinnsurance.specs`, so they share one contract, market and payoff specification.

Let $A_0 > 0$ denote the initial premium / guaranteed benefit base (default `a0 = 100.0`). Contract wealth and benefit base are normalized to dimensionless coordinates:

$$w = \frac{W}{A_0} \in [w_{\min}, w_{\max}] = [0, 4.0], \qquad a = \frac{A}{A_0} \in [a_{\min}, a_{\max}] = [0, 1.0].$$

Dollar values are recovered as $V_{\$} = A_0 \, V_{\text{norm}}$, and absolute pricing discrepancies are reported in basis points of initial premium $A_0$:

$$\text{err}_{\text{bps}} = 10^4 \, \big|V_{\text{model}} - V_{\text{ref}}\big|.$$

### Default Parameter Tables

| Dataclass | Parameters & Defaults |
|---|---|
| `GMWBContract` | $A_0 = 100$, $T = 10.0$, $M = 10$ ($\Delta t = T/M = 1.0$), $g = 0.10$ ($G = g\Delta t = 0.10$), $\alpha = 0.015$, $\kappa = 0.10$, $w_0 = 1.0$, $a_0 = 1.0$ |
| `BlackScholesParams` | $r = 0.03$, $\sigma = 0.20$, $\lambda = 0.0$ |
| `HestonHWParams` | $v_0 = 0.04$, $\kappa_v = 2.0$, $\theta_v = 0.04$, $\xi = 0.30$; $r_0 = 0.03$, $\kappa_r = 0.50$, $\theta_r = 0.03$, $\sigma_r = 0.015$; $\rho_{Sv} = -0.70$, $\rho_{Sr} = 0.20$, $\rho_{vr} = 0.0$; `mortality_age_x0 = None` |
| `MortalityParams` | $x_0 = 65.0$, $\mu_0 = 0.008$, $\bar{\mu}_0 = 0.008$, $b = 0.085$, $\kappa_\mu = 0.50$, $\sigma_\mu = 0.02$ |
| `DomainBounds` | $w \in [0, 4.0]$, $a \in [0, 1.0]$, $v \in [0.005, 0.25]$, $r \in [-0.02, 0.12]$, $\mu \in [0.001, 0.06]$ |
| `PINOParamRanges` | $\alpha \in [0.005, 0.030]$, $g \in [0.05, 0.15]$, $\kappa \in [0.05, 0.20]$, $x_0 \in [55, 75]$, $\rho_{Sv} \in [-0.85, -0.30]$ |

Both CIR processes satisfy the Feller condition strictly under default parameters:
- Heston variance: $2 \kappa_v \theta_v = 0.16 > 0.09 = \xi^2$.
- Stochastic mortality: $2 \kappa_\mu \bar{\mu}_0 = 0.008 > 0.0004 = \sigma_\mu^2$.

---

## 2. Discrete-Withdrawal HJB–QVI Formulation

Anniversary dates are $t_k = k \Delta t$ for $k = 1, \dots, M$ ($t_M = T$), partitioning $[0, T]$ into $M$ periods $t \in [t_{k-1}, t_k]$. Within period $k$, we work in local backward time-to-anniversary:

$$\tau = t_k - t \in [0, \Delta t].$$

### Payoff Functions

1. **Net Withdrawal Cashflow (`withdrawal_cashflow`):** For gross withdrawal $\gamma \in [0, a]$,
   $$f(\gamma; G, \kappa) = \gamma - \kappa \max(\gamma - G, 0).$$
2. **Full Surrender Payoff (`surrender_payoff`):** At any intermediate anniversary $t_k < T$,
   $$S_{\text{surr}}(w, a; G, \kappa) = w - \kappa \max\big(w - \min(G, a), 0\big).$$
3. **Terminal Payoff (`terminal_payoff`):** At maturity $t_M = T$ (no surrender penalty on account wealth $w$),
   $$V(T^-, w, a, z) = \max\Big(w,\; a - \kappa \max(a - G, 0)\Big) = w + \max\big(K(a) - w, 0\big), \qquad K(a) := a - \kappa (a - G)^+.$$

### Anniversary Impulse Control Operator $\mathcal{M}$

At each intermediate anniversary $t_k$ ($k = 1, \dots, M-1$), the pre-withdrawal value $V(t_k^-, \cdot)$ is linked to the post-withdrawal continuation value $V(t_k^+, \cdot)$ of period $k+1$ (evaluated at $\tau = \Delta t$) by

$$V(t_k^-, w, a, z) = \mathcal{M} V(t_k^+, \cdot)(w, a, z) = \max\!\left( S_{\text{surr}}(w, a; G, \kappa),\; \sup_{\gamma \in [0, a]} \Big\{ f(\gamma; G, \kappa) + V\big(t_k^+, (w - \gamma)^+, a - \gamma, z\big) \Big\} \right).$$

**Numerical Enforcement & Boundary Guards (`apply_impulse_operator`, `apply_impulse_operator_pino`):**
- **Exact Kink Candidate Grid (`build_candidate_withdrawals`):** For every state $(w, a)$, `n_gamma = 41` candidate withdrawals are built by sorting the exact kink set $\{0, \min(G, a), \min(w^+, a), a\}$ together with $n_\gamma - 4$ uniform interior points across $(0, a)$.
- **Exhausted-Contract Invariant:** Whenever post-withdrawal state satisfies $w^+ \le 10^{-7}$ and $a^+ \le 10^{-7}$, continuation value is explicitly set to $V(t_k^+, 0, 0, z) \equiv 0$, preventing neural approximation noise from leaking into full-exhaustion withdrawals.
- **Non-Degenerate Surrender Guard:** Full surrender is selected iff $S_{\text{surr}}(w, a) > \max_\gamma \{f(\gamma) + V^+\} + \varepsilon_{\text{tie}}$ **and** $w > 10^{-6}$ (with $\varepsilon_{\text{tie}} = 10^{-6}$ in PINN/PINO and $10^{-12}$ in LSM/dual bounds). When surrender is chosen, $\gamma^* = 0$ and the contract terminates.
- **Regime Codes:** `0 = Hold` ($\gamma^* \le 10^{-3}$), `1 = Guaranteed` ($10^{-3} < \gamma^* \le G + 10^{-3}$), `2 = Excess` ($\gamma^* > G + 10^{-3}$), `3 = Surrender`.

---

## 3. Pricing PDEs Across 2D, 4D, and 5D (`pde_ops.py`, `fd_2d.py`, `paths.py`)

Between anniversaries ($t \in (t_{k-1}, t_k)$), the benefit base $a$ is frozen ($\partial_a V$ does not enter the PDE), management fees continuously deduct $-\alpha W_t \, dt$ from the sub-account, and death at hazard $\lambda(t)$ pays out the current fund value $W_t$. Under risk-neutral pricing, the Feynman–Kac PDE in local backward time $\tau = t_k - t$ takes the universal form

$$\frac{\partial V}{\partial \tau} - \mathcal{L} V = 0,$$

with boundary behavior at $w = 0$ (degenerate diffusion, exact zero $w$-derivatives) and $w = w_{\max}$ (linear asymptotic regime $V_{ww} = 0$).

### 3.1 2D Black–Scholes & Fine-Grid Finite-Difference Reference (`FD2DSolver`)

Under risk-neutral dynamics $dW_t = (r - \alpha) W_t \, dt + \sigma W_t \, dW_t^S$:

$$\mathcal{L}_{2\text{D}} V = \tfrac{1}{2} \sigma^2 w^2 V_{ww} + (r - \alpha) w V_w - (r + \lambda(t)) V + \lambda(t) w,$$

where $\lambda(t)$ is either constant (`bs_params.mortality_rate`) or deterministic Gompertz:

$$\lambda(t; x_0) = 0.004 \exp\!\big(0.085 \, (x_0 - 60 + t)\big).$$

**Exact 1D $w = 0$ Benchmark (`exact_w0_value`):** At $w = 0$, wealth remains identically zero and $\partial_\tau V = -(r + \lambda(t)) V$, giving exact cumulative discount-survival factors $D(0, t_k) = \exp\!\big(-\int_0^{t_k} (r + \lambda(s)) \, ds\big)$. Because $f(\gamma)$ is piecewise-linear and concave, maximizing $\sum_{k=1}^M D(0, t_k) f(\gamma_k)$ subject to $\sum_k \gamma_k \le a_0$ solves in closed form as a continuous knapsack over guaranteed buckets of size $G$ (marginal return $D(0, t_k)$) and an unlimited excess bucket (marginal return $(1 - \kappa) \max_k D(0, t_k)$).

**Finite-Difference Discretization (`FD2DSolver`):**
- **Grid:** Smoothly stretched $\sinh$ grid in $w \in [0, 4]$ centered near $[0, 1.5]$ (`n_w = 161` standard / `241` paper) paired with a uniform grid in $a \in [0, 1]$ (`n_a = 51` / `76`).
- **Spatial Operator:** Second-order non-uniform 3-point finite differences in $w$, with local upwinding activated *only* at nodes where a negative off-diagonal would violate the M-matrix property. At $w = 0$, $\mathcal{L}_0 = 0$; at $w = w_{\max}$, $V_{ww} = 0$ and $V_w$ uses backward differences.
- **Time Stepping (Rannacher + Crank–Nicolson):** Each period begins with **4 implicit Euler half-steps** ($h = \Delta\tau / 2$ covering $[0, 2\Delta\tau]$) to damp non-smooth payoff kink oscillations, followed by $n_\tau - 2$ second-order Crank–Nicolson steps solved via banded tridiagonal `scipy.linalg.solve_banded`.
- **Impulse Interpolation:** Shape-preserving 2D Fritsch–Carlson PCHIP cubic Hermite interpolation evaluates $V(t_k^+, (w - \gamma)^+, a - \gamma)$ without Gibbs overshoots across the free boundary.

**How accurate is this reference?** Five nested grids:

| Grid $n_w \times n_a \times n_\tau$ | Inception price | Change (bps) | Observed order | Kink offset (cells) | Seconds |
|---|---:|---:|---:|---:|---:|
| 41×14×10 | 1.021757064 | — | — | 0.50 | 0.06 |
| 81×26×20 | 1.021929385 | +1.7232 | — | 0.50 | 0.15 |
| 161×51×40 | 1.022123168 | +1.9378 | -0.17 | 0.00 | 0.51 |
| 321×101×80 | 1.022135986 | +0.1282 | 3.92 | 0.00 | 3.08 |
| 641×201×160 | 1.022139349 | +0.0336 | 1.93 | 0.00 | 63.90 |

- The standard `161×51×40` grid lies -0.173 bps from a second-order Richardson extrapolation. That is a sensitivity and **not a proven error bound**, because the assumed order is not observed consistently.
- Over the 51 × 31 inception surface it lies at most 0.780 bps from the `641×201×160` grid (median 0.007 bps).
- **Kink alignment.** The observed order moves from 3.92 to 1.93. On the two coarsest grids the multiples of $G$, where the withdrawal rule has kinks, fall half a cell off the $a$-grid. From `161×51×40` they fall on it. Part of the coarse-grid change is this alignment effect, not truncation error.
- In one-parameter refinements around the standard grid, the finest level moves the price by 0.14 bps in $n_w$, 0.03 bps in $n_\tau$ and less than 0.01 bps in $n_a$.

### 3.2 4D Heston + Hull–White

Under risk-neutral SDEs with correlation matrix $\mathbf{R}$ parameterized by $(\rho_{Sv}, \rho_{Sr}, \rho_{vr})$:

$$\begin{aligned}
dW_t &= (r_t - \alpha) W_t \, dt + \sqrt{v_t} W_t \, dZ_t^S, \\
dv_t &= \kappa_v (\theta_v - v_t) \, dt + \xi \sqrt{v_t} \, dZ_t^v, \\
dr_t &= \kappa_r (\theta_r - r_t) \, dt + \sigma_r \, dZ_t^r,
\end{aligned}$$

the 4D generator is:

$$\begin{aligned}
\mathcal{L}_{4\text{D}} V &= \tfrac{1}{2} v w^2 V_{ww} + \tfrac{1}{2} \xi^2 v V_{vv} + \tfrac{1}{2} \sigma_r^2 V_{rr} \\
&\quad + \rho_{Sv} \xi v w V_{wv} + \rho_{Sr} \sigma_r \sqrt{v} w V_{wr} + \rho_{vr} \xi \sigma_r \sqrt{v} V_{vr} \\
&\quad + (r - \alpha) w V_w + \kappa_v (\theta_v - v) V_v + \kappa_r (\theta_r - r) V_r - (r + \lambda(t)) V + \lambda(t) w.
\end{aligned}$$

### 3.3 5D Heston + Hull–White + CIR Stochastic Mortality

Adding an independent stochastic mortality intensity $\mu_t$ with time-varying Gompertz mean-reversion target $\theta_\mu(t) = \bar{\mu}_0 e^{b t}$:

$$d\mu_t = \kappa_\mu \big(\theta_\mu(t) - \mu_t\big) \, dt + \sigma_\mu \sqrt{\mu_t} \, dZ_t^\mu, \qquad Z^\mu \perp (Z^S, Z^v, Z^r),$$

yields the 5D generator (with $\lambda = \mu$ and zero mixed $\mu$ cross-partials by independence):

$$\mathcal{L}_{5\text{D}} V = \mathcal{L}_{4\text{D}}\big|_{\lambda = \mu} V + \tfrac{1}{2} \sigma_\mu^2 \mu V_{\mu\mu} + \kappa_\mu \big(\theta_\mu(t_k - \tau) - \mu\big) V_\mu.$$

**Feynman–Kac Death-Benefit Equivalence (`paths.py`):** In Monte Carlo path simulation, survival-discounted cashflows accumulate the substep death-benefit present value

$$\Delta\mathrm{PV}_{\text{death}, j} = \big(1 - e^{-\lambda_j h}\big) \cdot \tfrac{1}{2}\big(w_j + e^{-r_j h} w_{j+1}\big),$$

which matches the $+\lambda w$ PDE source term and satisfies the exact zero-fee conservation identity $\mathbb{E}[\mathrm{PV}_{\text{death}} + D_k w_{t_k}] = w_{t_{k-1}}$ when $\alpha = 0$.

---

## 4. Asymptotic + Analytical Put Control-Variate Decomposition (`qvi_pinn.py`)

Directly regressing $V$ near the terminal kink $\max(w, K(a))$ fails for standard PINNs because the Black–Scholes Gamma scales as $\Gamma \sim \tau^{-1/2}$ at $w = K(a)$, which is **not square-integrable** in $\tau$ ($L^2$ PDE loss diverges as $\tau \to 0^+$).

### Asymptotic Slopes ($w \gg a$)

When fund wealth dominates the guarantee ($w \gg a$), the policyholder holds to avoid the surrender penalty unless accumulated fee drag exceeds $\kappa$. Without mortality, backward recursion yields the large-wealth slopes (`asymptotic_slopes`):

$$s_M = 1, \qquad s_k = \max\!\big(s_{k+1} e^{-\alpha \Delta t},\; 1 - \kappa\big), \qquad k = M-1, \dots, 1.$$

With mortality these slopes are only an approximation, since death pays out the fund without further fees. [Theorem 9](theory_derivations.md#theorem-9-mortality-consistent-leading-wealth-coefficient) gives the correct coefficient. The networks correct the difference inside the box. Above $w_{\max}$ the 5D `shape_convex` network extends with its own equity factor $E(\tau, z)$; the other networks keep the zero-mortality slope.

### Period-Wise Ansatz

Each period $k \in \{1, \dots, M\}$ uses its own network `PeriodNet` with analytical baseline plus trainable correction:

$$\begin{aligned}
k = M: &\quad V_M(\tau, w, a, z) = \underbrace{s_M e^{-\alpha\tau} w + \mathrm{Put}_{\mathrm{BS}}\big(\tau, w; K(a), r_{\text{eff}}, \alpha, \sigma_{\text{eff}}\big)}_{V_{\text{base}, M}} + \tau \, R_M(\tau, w, a, z), \\
k < M: &\quad V_k(\tau, w, a, z) = \underbrace{s_k e^{-\alpha\tau} w}_{V_{\text{base}, k}} + R_k(\tau, w, a, z),
\end{aligned}$$

where $K(a) = a - \kappa(a - G)^+$, $(r_{\text{eff}}, \sigma_{\text{eff}}) = (r, \sigma)$ in 2D and $(r, \sqrt{\max(v, 10^{-4})})$ in 4D/5D, and `bs_put_baseline` computes the exact Black–Scholes put with continuous dividend/fee yield $\alpha$ in `float64` (with smooth intrinsic limit near $\tau, w, K, \sigma \to 0$).

- **Exact Terminal Condition at Period $M$:** Multiplying $R_M$ by $\tau$ and initializing the output head with `head_gain = 0.0` guarantees $V_M(0, w, a, z) \equiv \max(w, K(a))$ identically and removes the $\tau^{-1/2}$ Gamma singularity analytically. For 2D Black–Scholes with $\lambda = 0$, $V_{\text{base}, M}$ is the *exact* PDE solution ($R_M \equiv 0$), so `BackwardQVIPINN.fit` detects $\max(\text{PDE RMSE}, \text{Term RMSE}) < 10^{-5}$ and skips Period $M$ training in `0` steps.
- **Warm-Starting Backward:** Periods $M$ and $M-1$ initialize fresh weights (since $R_M$ is scaled by $\tau$ while $R_{M-1}$ is not); periods $k = M-2, \dots, 1$ warm-start from period $k+1$.

### Affine Baseline Precomputation

Because the PDE operator $\mathcal{P}[V] = \partial_\tau V - \mathcal{L} V$ is affine in $V$ (the inhomogeneous term is $-\lambda w$), for $V = V_{\text{base}} + R$:

$$\mathcal{P}[V_{\text{base}} + R] = \underbrace{\big(\mathcal{P}[V_{\text{base}}] - \mathcal{P}[0]\big)}_{\text{constant source } q(x)} + \mathcal{P}[R].$$

The source $q(x)$ is computed **once per collocation pool** with `create_graph=False` (and in chunks for PINO). During Adam steps, autograd differentiates *only* the smooth network correction $R$, eliminating all second-order differentiation through `erfc` / $\log$ / $\sqrt{\tau}$ inside the inner training loop.

### Stratified Collocation, $\tau$-Weighting & Boundary Conditions

Each training pool draws stratified PDE and data rows:

- **PDE Strata** (`interior : w0 : wmax = 1 : 0.125 : 0.125`, weights `1.0, 2.0, 1.0`):
  - $\tau \in [0.003 \Delta t, \Delta t]$ with 40% quadratically clustered toward $\tau \to 0$; interior residuals carry weight $\omega(\tau) = \frac{\tau}{\tau + 0.03\Delta t}$ so near-anniversary curvature does not destabilize gradients.
  - $w$ puts 30% around the elbow $w \approx a$ with spread $(0.03 + 0.27 a)$, 35% in the lower 40% of $[w_{\min}, w_{\max}]$, and 35% uniform (with additional strike-$K(a)$ warping in FiLM-PINO v2; see Section 8).
  - $a$ concentrates mass at edges $a = 0$, $a = 1$, and $[0, 2G]$ where the guarantee kink recurs.
  - On `w = w_max`, the penalized quantity is $V_{ww} = 0$ rather than the full PDE.
- **Data Strata** (`terminal : a0 : zero = 1 : 0.125 : 0.125`, weights `w_term=25.0, w_a0=10.0, w_zero=20.0`):
  - `terminal` ($\tau = 0$): matches $V_{\text{target}} - V_{\text{base}}$, where $V_{\text{target}}$ is `terminal_payoff` ($k = M$) or $\mathcal{M} V_{k+1}(\Delta t, \cdot)$ ($k < M$).
  - `zero` ($w = 0, a = 0$): enforces the exact exhausted-contract anchor $R_k(\tau, 0, 0, z) = 0$.
  - `a0` ($a = 0$):
    - When mortality $\lambda = 0$: $V(\tau, w, 0, z) = s_k e^{-\alpha\tau} w$ is exact, so $R_k = 0$.
    - When mortality $> 0$ (5D CIR or Gompertz PINO): death returns $w$ rather than $s_k e^{-\alpha\tau} w$, breaking the zero-mortality formula, **but** the problem with $a = 0$ remains strictly **1-homogeneous in $w$** ($V(\tau, c w, 0, z) = c V(\tau, w, 0, z)$). By Euler's theorem, $V - w V_w = 0$, and since $V_{\text{base}}$ is linear in $w$, the exact boundary penalty is
      $$R_k - w \frac{\partial R_k}{\partial w} = 0.$$
- **Linear Tail Extension ($w > w_{\max}$):** At inference, inputs are clamped to $[w_{\min}, w_{\max}]$ and extended smoothly above $w_{\max}$ by $V(w) = V(w_{\max}) + s_k e^{-\alpha\tau}(w - w_{\max})$, with exact $\Delta = s_k e^{-\alpha\tau}$ and $\Gamma = 0$. The 5D `shape_convex` network instead uses its equity factor $E(\tau, z) \ge B = s_k e^{-\alpha\tau}$ as the slope. Because $V_w \le E$ inside the box, the extended value stays convex across $w_{\max}$, whereas $B$ made the slope drop there. The factor Greeks above $w_{\max}$ include the exact term $(w - w_{\max})\, \partial E/\partial z$.

---

## 5. Fast Residual SiLU Architecture & CUDA Graphs (`networks.py`, `qvi_pinn.py`)

Both unconditioned (`ModifiedMLP`) and parameter-conditioned (`FiLMModifiedMLP`) trunks implement a **single-GEMM pre-activation residual SiLU architecture**:

$$\begin{aligned}
\tilde{x} &= \frac{2x - (x_{\text{high}} + x_{\text{low}})}{x_{\text{high}} - x_{\text{low}}} \in [-1, 1]^d \qquad (\text{differentiable } \texttt{InputScaler}), \\
z_0 &= \mathrm{SiLU}(W_{\text{in}} \tilde{x} + b_{\text{in}}), \\
z_{l+1} &= z_l + \mathrm{SiLU}(W_l z_l + b_l), \qquad l = 0, \dots, L-1, \\
y &= W_{\text{out}} z_L + b_{\text{out}}.
\end{aligned}$$

- **Random-Feature Embedding Initialization:** $W_{\text{in}}$ uses Xavier normal with gain `3.0` and biases $b_{\text{in}, i} \sim \mathcal{U}(-\|W_{\text{in}, i}\|_2, \|W_{\text{in}, i}\|_2)$, spreading SiLU transition hinges across the full input box so the elbow near $w = a$ converges rapidly.
- **Architectural Transparency Note:** `ModifiedMLP` retains its class name for import compatibility; it is **not** the two-encoder gated MLP of Wang, Teng & Perdikaris (2021). Using a single matrix multiply per residual block minimizes GPU kernel-launch count, which is the dominant bottleneck for second-order PINN autograd under Windows WDDM.
- **CUDA Graph Replay:** Learning rates (linear warmup over `steps // 20` followed by cosine decay from `lr` to `min_lr`) and stratified batch indices are pre-tabulated on GPU and indexed by a device-side scalar cursor. Fused capturable Adam (`betas=(0.9, 0.99)`) runs 3 eager warmup steps to initialize moment buffers and is then captured into a `torch.cuda.CUDAGraph`, replaying an entire second-order PINN optimization step in a single host launch.

---

## 6. Control-Randomized LSM, Nested MC & Numerical Primal–Dual Brackets (`lsm.py`, `nested_mc.py`, `dual_bounds.py`)

### 6.1 Control-Randomized LSM (`ControlRandomizedLSM`)

Standard forward-pass Longstaff–Schwartz fails for GMWB contracts because optimal withdrawals endogenously reshape the reachable $(W_t, A_t)$ distribution across anniversaries. Instead, `ControlRandomizedLSM` decouples exploration from control:

1. **Randomized State Sampling:** At each backward period $k = M, \dots, 1$, $(w, a)$ is drawn across core (`50%` on $[0, 2.2] \times [0, 1]$), tail (`25%` on $[0, w_{\max}] \times [0, 1]$), and boundary strata (`10%` at $w=0$, `10%` at $a=0$, `5%` at $a=1$). Exogenous factors $(v, r, \mu)$ mix forward-simulated marginals with broad uniform exploration (`35%` at $t_0$, `20%` later).
2. **Paired Antithetic One-Period Targets:** Each state advances one period via `simulate_one_period(..., double_antithetic=True)` (exact log-Euler for $W$, exact Ornstein–Uhlenbeck for Hull–White $r$, Lord et al. full-truncation Euler for CIR $v$ and $\mu$). One-step targets are averaged across antithetic pairs.
3. **Basis & Ridge Solve:** Continuation values $C_k(w, a, z) = \Phi(w, a, z)^\top \beta_k$ use an explicit conditioned polynomial + kink + smooth-ridge basis:
   - **2D (26 features):** degree $\le 3$ polynomials in $(w, a)$, kinks $(a-w)^+, (w-a)^+, (a-G)^+$, smooth ATM ridges $\sqrt{(a-w)^2 + c}$ ($c \in \{0.04, 0.25\}$), exponential moneyness decays, and wealth knots $(w - c)^+$ ($c \in \{0.5, 1.0, 1.5, 2.0\}$).
   - **4D (+12 = 38 features):** scaled $v, r$ quadratics and interactions with $w, a$, ATM ridge, and ITM kink.
   - **5D (+7 = 45 features):** scaled $\mu$ quadratic and cross-interactions with $w, a, v, r$, and ITM kink.
   Normal equations $(X^\top X + \lambda_{\text{ridge}} I_0) \beta = X^\top y$ are solved in `float64` with unpenalized intercept (`ridge_alpha = 1e-4`), plus linear slope extrapolation above $w_{\text{cap}} = \min(3.5, w_{\max} - 0.25)$.

**Regression Price vs Out-of-Sample Lower Bound:** Backward value-iteration regression prices (`price_at_inception_regression`) exhibit a known **upward Jensen bias** because $\mathbb{E}[\max_\gamma \hat{Q}(\gamma)] \ge \max_\gamma \mathbb{E}[\hat{Q}(\gamma)]$ compounds across $M - 1$ anniversaries (e.g., `+76.43 bps` vs fine-grid FD in Stage 1). Evaluating any fixed policy (`FD`, `PINN`, `LSM`, or `Static`) on fresh independent forward paths (`evaluate_policy_oos`) eliminates this bias and yields an unbiased estimate $L_0$ of that policy's value, with $\mathbb{E}[L_0] \le V_0^*$ for the optimal value $V_0^*$ of the simulated discrete-time model.

### 6.2 GPU-Batched Nested MC (`NestedMCPricer`)

`NestedMCPricer.price_outer_scenarios` tiles `outer_batch_size` (default `100` in Solvency II) outer scenarios against `inner_paths` (`1,000` antithetic paths) using shared Common Random Numbers (CRN) shocks across outer scenarios. `compute_bump_greeks` evaluates CRN central-difference sensitivities ($\Delta w = 0.02$, $\Delta v = 0.005$, $\Delta r = 0.002$) for smooth validation of 4D PINN autodiff Greeks.

### 6.3 Brown–Smith–Sun (2010) Information-Relaxation Dual (`dual_bounds.py`)

`evaluate_policy_oos` estimates a lower bound on the optimal price $V_0^*$, but high-dimensional problems (4D, 5D) have no finite-difference reference. An upper estimate comes from the information-relaxation duality of Brown, Smith & Sun (2010). For the *exact* pathwise problem $\mathbb{E}[U_0] \ge V_0^*$ ([Theorem 3](theory_derivations.md#theorem-3-weak-duality-under-information-relaxation)). The gridded implementation below only approximates that problem and has no general one-sided guarantee (Section 6.5).

Along an outer market trajectory $\omega = (\xi_1, \dots, \xi_M)$ with period-$k$ return factor $R_k(\omega)$, discount-survival factor $D_k(\omega)$, unit death-benefit PV $u_k^{\text{death}}(\omega)$, and exogenous factor state $z_k(\omega)$, let $\widehat{V}(t_k^-, w, a, z)$ be any approximate pre-anniversary value surface (`FD2DSolver`, `BackwardQVIPINN`, or `GMWBPINO`, with exact `terminal_payoff` at $k = M$). This section describes the nested-MC penalty, which was used for the Adam results. `run_upgrades.py` requests it explicitly with `method="nested_mc"`, because the default is now the Itô penalty of Section 6.5. That penalty enters the same dynamic program. Define the one-step **dual martingale penalty** for period $k \in \{1, \dots, M\}$:

$$p_k(w, a; \omega) = \Big[ w\, u_k^{\text{death}}(\omega) + D_k(\omega)\, \widehat{V}\big(t_k^-, w R_k(\omega), a, z_k(\omega)\big) \Big] - \frac{1}{n_{\text{inner}}} \sum_{m=1}^{n_{\text{inner}}} \Big[ w\, u_k^{\text{death},(m)} + D_k^{(m)}\, \widehat{V}\big(t_k^-, w R_k^{(m)}, a, z_k^{(m)}\big) \Big],$$

where $\{(R_k^{(m)}, D_k^{(m)}, u_k^{\text{death},(m)}, z_k^{(m)})\}_{m=1}^{n_{\text{inner}}}$ are $n_{\text{inner}}$ transitions from $z_{k-1}(\omega)$ drawn strictly independently of $\xi_k(\omega)$ using disjoint RNG seeds.

**Zero Conditional Mean for Finite $n_{\text{inner}}$:**
To suppress nested-MC variance on convex GMWB payoffs without introducing bias, `_draw_stratified_bridge_shocks` stratifies the period-sum equity Brownian increment $Z_{\text{tot}} = S^{-1/2} \sum_{s=1}^S z_{s, 0}$ across $n_{\text{inner}}$ equal-probability quantile strata (antithetically paired via $(U_j, 1 - U_j)$ when $n_{\text{inner}}$ is even) and projects substep shocks via the exact Brownian bridge:

$$z_{s, 0} = \eta_s - \frac{1}{S}\sum_{j=1}^S \eta_j + \frac{Z_{\text{tot}}}{\sqrt{S}}, \qquad \eta_s \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$

Because the marginal mixture law over the $n_{\text{inner}}$ inner branches is **identically** $\mathcal{N}(0, I_{S \cdot d})$, we have

$$\mathbb{E}\!\left[p_k(w, a; \omega) \,\middle|\, \mathcal{F}_{k-1}\right] \equiv 0 \qquad \forall\, (w, a), \; \forall\, n_{\text{inner}} \ge 1.$$

**Pathwise Penalized Backward Dynamic Program:**
On each outer trajectory $\omega$, we solve the penalized perfect-information DP backward over a smoothly stretched $\sinh$ wealth grid (`n_w = 51` on $[0, \max(5, w_{\max})]$) and uniform benefit-base grid (`n_a = 21` on $[0, 1]$) in `float64`:
1. Initialize $U_M^-(w, a; \omega) = V(T^-, w, a)$ (exact terminal payoff, eliminating terminal kink interpolation error).
2. For $k = M, \dots, 2$:
   $$U_{k-1}^+(w, a; \omega) = w\, u_k^{\text{death}}(\omega) + D_k(\omega)\, U_k^-\big(w R_k(\omega), a; \omega\big) - p_k(w, a; \omega),$$
   interpolated along $w$ via shape-preserving Fritsch–Carlson PCHIP with exact linear tail slope $s_k$ above $w_{\text{grid,max}}$, then apply the vectorized anniversary impulse operator $U_{k-1}^- = \mathcal{M} U_{k-1}^+$ (`n_gamma = 41` kink-aligned candidates, exhausted-contract zeroing, surrender guard).
3. At $k = 1$, evaluate $p_1(w_0, a_0; \omega)$ directly at the exact inception point $(w_0, a_0)$ to obtain
   $$U_0(\omega) = w_0\, u_1^{\text{death}}(\omega) + D_1(\omega)\, U_1^-\big(w_0 R_1(\omega), a_0; \omega\big) - p_1(w_0, a_0; \omega).$$

By weak duality the exact pathwise supremum satisfies $\mathbb{E}[U_0] \ge V_0^*$, and when $\widehat{V} = V^*$, $p_k$ cancels pathwise randomness identically so $U_0(\omega) \to V_0^*$ with zero variance. Pairing independent OOS lower bound $(L_0, \mathrm{SE}_L)$ and dual upper bound $(U_0, \mathrm{SE}_U)$ yields a sampling-only 95% bracket (`summarize_primal_dual_gap`):

$$\mathrm{CI}_{95} = \big[\, L_0 - 1.96\,\mathrm{SE}_L,\;\; U_0 + 1.96\,\mathrm{SE}_U \,\big], \qquad \text{Point Gap} = 10^4 (U_0 - L_0)\ \text{bps}, \qquad \mathrm{SE}_{\text{gap}} = 10^4 \sqrt{\mathrm{SE}_L^2 + \mathrm{SE}_U^2}.$$

### 6.4 Cross-Fitted Martingale Control Variates (`evaluate_policy_oos`, `evaluate_ratchet_policy_oos_cv`)

With `control_variate=True`, the OOS estimator subtracts zero-mean exposures to the discounted gross index return. For each path,

$$C_q = \sum_{k=1}^{M} \mathbf{1}_{\text{alive}}\, D_{k-1}\, x_{q,k-1} \left(\frac{S_k}{S_{k-1}}\, e^{-\int_{t_{k-1}}^{t_k} r\,du} - 1\right), \qquad x = \big(w,\ (w-a)^+\big)\ \text{after the decision at } t_{k-1}.$$

$D_{k-1}$ is the past discount-survival factor. The ratchet version adds a third exposure, $(w - a_{\text{cap}})^+$. All exposures are known at $t_{k-1}$, and the discounted log-Euler return has conditional mean one, so $\mathbb{E}[C_q] = 0$ exactly for the simulated process.

Antithetic pairs are averaged first and then split into two folds. The regression coefficients for one fold are fitted on the other, $\hat Y_i = Y_i - \hat\beta_{-f(i)}^\top C_i$. The coefficients are thus independent of the paths they are applied to, and the correction adds no bias. The reported standard error is asymptotic, because the folds share estimated coefficients.

| Run, seeds 2026 / 2027 / 2028 | Paths | Raw SE | CV SE | Variance reduction |
|---|---:|---:|---:|---:|
| 2D LM | 60,000 each | 0.00143 / 0.00138 / 0.00143 | 0.00025 / 0.00025 / 0.00025 | **31.93 / 30.45 / 32.47×** |
| 4D LM | 60,000 each | 0.00116 / 0.00115 / 0.00117 | 0.00032 / 0.00032 / 0.00032 | **12.86 / 12.98 / 13.19×** |
| 5D LM | 60,000 each | 0.00108 / 0.00106 / 0.00107 | 0.00030 / 0.00030 / 0.00030 | **12.58 / 12.33 / 12.54×** |
| 4D ratchet, own policy | 300,000 each | 0.00048 / 0.00048 / 0.00049 | 0.00023 / 0.00023 / 0.00023 | 4.33 / 4.37 / 4.48× |
| 4D ratchet, 2D-FD policy | 300,000 each | 0.00048 / 0.00048 / 0.00048 | 0.00023 / 0.00023 / 0.00023 | 4.40 / 4.42 / 4.42× |
| 4D plain with mortality | 300,000 each | 0.00050 / 0.00047 / 0.00048 | 0.00014 / 0.00013 / 0.00013 | 12.82 / 12.48 / 12.86× |

The controls hedge only equity risk. They work best in 2D, where that is the only risk, and least well for the ratchet, whose step-ups make the payoff more nonlinear.

### 6.5 Itô Martingale Dual Estimates (`dual_bounds.py`, `ratchet_dual.py`)

For any model that supplies Greeks, the default penalty is a discrete stochastic integral, `method="ito"` with `n_inner=0`. It needs no nested simulation. With $h$ the substep, left-endpoint Greeks, and $d_{j+1} = d_j e^{-(r_j + \lambda_j) h}$, the base increment is

$$\begin{aligned}
\Delta p_j ={}& d_{j+1} e^{(r_j - \alpha) h}\, w_j \Delta_j\, m_1 + \tfrac12\, d_{j+1} e^{2(r_j - \alpha) h}\, w_j^2\, \Gamma_j\, m_2 + \tfrac12\, d_j \big(1 - e^{-\lambda_j h}\big) e^{-\alpha h} w_j\, m_1 \\
&+ d_{j+1} \Big( V_v\, \xi \sqrt{v_j}\, \Delta Z^v_j + V_r\, \sigma_r\, s_{\text{OU}}\, \Delta Z^r_j + V_\mu\, \sigma_\mu \sqrt{\mu_j}\, \Delta Z^\mu_j \Big),
\end{aligned}$$

$$m_1 = e^{\sqrt{v_j}\, \Delta Z^S_j - \frac12 v_j h} - 1, \qquad m_2 = m_1^2 - \big(e^{v_j h} - 1\big), \qquad s_{\text{OU}} = \sqrt{\frac{1 - e^{-2\kappa_r h}}{2 \kappa_r h}}.$$

Every multiplier has conditional mean zero for **any** step size, and every Greek is known at the left endpoint. The penalty therefore has zero conditional mean for the simulated process, however inaccurate the Greeks are. Bad Greeks only cost variance and slack.

Phase 3 adds two terms to the plain solver, both on by default:

- **Mixed innovations** (`use_mixed_innovations`). For each factor $i$ the wealth–factor cross term $V_{wi}\, w\, e^{(r-\alpha)h}\, s_i\, (m_1 \Delta Z^i_j - \rho_{Si}\sqrt{v_j}\, h)$ is subtracted, with $s_i$ the factor's shock scale. The centering $\mathbb{E}[m_1 \Delta Z^i] = \rho_{Si}\sqrt{v}\,h$ holds for every $h$, not only to leading order ([Theorem 1](theory_derivations.md#theorem-1-centered-fine-step-innovations)). The term has no effect in 2D.
- **Exact terminal hedge** (`use_exact_terminal_hedge`). Over the last substep before maturity the payoff $\max(W_T, K(A))$ depends on one lognormal variable. Its conditional mean is known in closed form, so all Greek terms of that substep are replaced by the realized payoff minus that mean ([Theorem 2](theory_derivations.md#theorem-2-exact-final-substep-lognormal-hedge)).

**Ratchet and GLWB.** `compute_ratchet_dual_upper_bound` uses the base increments without these two terms. It grids only the post-decision continuation, with PCHIP in $w$ and linear interpolation in $a$, and applies the anniversary operator, including the step-up, at each path's realized wealth. There is no step-up at maturity.

**Standard budget** (`dual_fl`, `shape_convex` seed-2026 checkpoints, 60,000 LB paths, 256 outer UB paths in 128 antithetic pairs):

| Dimension | OOS LB ± SE | Dual UB ± SE | LM Price | `[lb_95, ub_95]` | `mean_gap_bps` ± SE | `ci95_gap_bps` | Old `rwf_mlp` Width (bps) | v2 Nested-MC Width (bps) | Price Inside |
|---|---:|---:|---:|---|---:|---:|---:|---:|:---:|
| 2D BS | 1.02242 ± 0.00025 | 1.02269 ± 0.00006 | 1.02220 | `[1.02193, 1.02280]` | +2.7 ± 2.6 | **8.7** | 17.2 | 28.1 | Yes |
| 4D Heston+HW | 1.02670 ± 0.00032 | 1.02710 ± 0.00011 | 1.02640 | `[1.02607, 1.02731]` | +3.9 ± 3.4 | **12.4** | 17.1 | 86.2 | Yes |
| 5D Mortality | 1.02420 ± 0.00030 | 1.02444 ± 0.00015 | 1.02405 | `[1.02360, 1.02472]` | +2.4 ± 3.4 | **11.2** | 20.2 | 109.1 | Yes |

**High budget on the superseded `rwf_mlp` baseline** (`scripts/run_gap_tightening.py`, 600,000 fresh LB paths, 384 outer UB paths, [gap_tightening_metrics.json](../results_exp_gap/gap_tightening_metrics.json)):

| Dimension | OOS LB ± SE | Dual UB ± SE | `rwf_mlp` Price | `[lb_95, ub_95]` | `mean_gap_bps` ± SE | `ci95_gap_bps` | Price Inside |
|---|---:|---:|---:|---|---:|---:|:---:|
| 2D BS | 1.021863 ± 0.000081 | 1.023012 ± 0.000095 | 1.02207 | `[1.02170, 1.02320]` | +11.49 ± 1.25 | **14.93** | Yes |
| 4D Heston+HW | 1.026274 ± 0.000103 | 1.027246 ± 0.000127 | 1.02674 | `[1.02607, 1.02749]` | +9.71 ± 1.63 | **14.21** | Yes |
| 5D Mortality | 1.023112 ± 0.000102 | 1.024665 ± 0.000127 | 1.02458 | `[1.02291, 1.02491]` | +15.52 ± 1.63 | **20.02** | Yes |

All nine `shape_convex` plain prices lie inside their standard brackets (Section 12.6). Refined brackets for the `shape_convex` networks themselves, with a grid study up to 201×101, are in Section 12.8.

**Discretization sensitivity.** Each entry is the change in the dual estimate when one parameter is refined, on 64 outer paths. The grid and action studies reuse the same shocks, so their standard errors are paired over 32 antithetic pairs. The substep study needs new Brownian increments and is unpaired.

| Change in dual UB (bps) | `b_grid`: finer state grid | `b_action`: 81 vs 41 actions | `b_substep`: 48 vs 24 substeps/yr | Pilot UB SE: old → new penalty |
|---|---:|---:|---:|---:|
| 2D BS | -3.48 ± 0.62 | +0.77 ± 0.08 | +0.17 ± 3.15 | 2.15 → 2.11 |
| 4D Heston+HW | -2.46 ± 0.43 | +0.58 ± 0.06 | +2.11 ± 4.23 | 4.32 → 3.37 |
| 5D Mortality | -1.72 ± 0.46 | +0.62 ± 0.07 | +0.56 ± 4.37 | 4.65 → 3.62 |
| 4D ratchet, seed 2026 | -8.53 ± 1.79 | +0.05 ± 0.02 | -5.06 ± 14.73 | — |

- **`b_grid`** compares a 65×31 with the 51×21 grid (65×33 with 51×25 for the ratchet). It is negative and clearly resolved in all four cases, so the base grid overstates the dual value here. That is an observation, not a guarantee: interpolation error has no general sign.
- **`b_action`** is positive: 41 candidate withdrawals understate the pathwise maximum, as they must.
- **`b_substep`** is within sampling noise in all four cases.
- The new penalty cuts the pilot UB standard error from 4.32 to 3.37 bps in 4D and from 4.65 to 3.62 bps in 5D. In 2D only the terminal hedge acts and the gain is small.

**What the interval means.** All intervals here are **sampling-only numerical primal–dual brackets**. [Theorem 4](theory_derivations.md#theorem-4-failure-of-a-numerical-upper-envelope-and-gap-decomposition) splits the observed gap into

$$\widehat U - \widehat L = \text{policy regret} + \text{dual slack} + b_{\text{grid}} + b_{\text{action}} + \text{sampling error},$$

and shows by counterexample that a gridded dual value can fall below the true price. The weak bias of the time discretization is common to both sides and cancels in the gap, so a narrow gap says nothing about it. In the JSON files `mean_gap_bps` is $10^4(\widehat U - \widehat L)$ and `ci95_gap_bps` is the width of `[lb_95, ub_95]`. The older field `gap_bps` equals the latter.

---

## 7. Strictly Self-Financing Dynamic Hedging & Stress Lab (`backtest.py`, `stress_lab.py`)

### 7.1 Proof of Zero Fee Double-Counting

Between anniversaries $t_{k-1} < t < t_k$, let $S_t$ be the **gross** tradeable equity index ($\alpha = 0$) satisfying $dS_t / S_t = r_t \, dt + \sqrt{v_t} \, dZ_t^S$, while policyholder sub-account wealth satisfies $dW_t / W_t = (r_t - \alpha) \, dt + \sqrt{v_t} \, dZ_t^S$. Applying Itô's lemma to $V(t, W_t, A, v_t, r_t)$ and substituting the GMWB PDE ($\partial_t V + \mathcal{L}_{4\text{D}} V = 0$ with $\lambda = 0$):

$$dV_t = \underbrace{\big(\partial_t V + \mathcal{L}_{4\text{D}} V + r_t V_t\big)}_{=\, r_t V_t} \, dt + (W_t V_W)\sqrt{v_t}\, dZ_t^S + V_v \xi \sqrt{v_t}\, dZ_t^v + V_r \sigma_r \, dZ_t^r.$$

The fee drag $-\alpha W_t V_W \, dt$ inside $dW_t$ cancels identically against the $(r_t - \alpha) W_t V_W$ drift term inside $\mathcal{L}_{4\text{D}} V$. Consequently, holding dollar equity exposure $E_t = W_t \Delta_t$ ($\Delta_t = V_W$) in the **gross** index $S_t$ and funding the residual $(\Pi_t - E_t)$ in the money-market account at $r_t$ yields

$$d\Pi_t = (\Pi_t - E_t) r_t \, dt + E_t \frac{dS_t}{S_t} = r_t \Pi_t \, dt + (W_t \Delta_t)\sqrt{v_t}\, dZ_t^S,$$

which matches the drift and equity diffusion of $dV_t$ **without** ever manually crediting $+\alpha W_t \, dt$ to $\Pi_t$.

### 7.2 Discrete Rebalancing & 4D Hedge Instruments (`pinn_dvr`)

Over each substep $[t_j, t_{j+1}]$ of length $h = \Delta t_{\text{sub}}$ ($24$ substeps/yr in `standard`, $52$ in `paper`):

1. **Gross Equity Index $S_t$:** Dollar position $E_j = w_j \Delta_j$, gross return $S_{j+1}/S_j$.
2. **Rolling Hull–White Zero-Coupon Bond (maturity $\tau_b = 5\text{y}$):**
   - Bond duration $B_b = (1 - e^{-\kappa_r \tau_b}) / \kappa_r$; dollar position $Q_j = \rho_j / (-B_b)$ ($\rho_j = \partial V / \partial r$).
   - Exact conditional OU moments $\mu_r = r_j e^{-\kappa_r h} + \theta_r (1 - e^{-\kappa_r h})$ and $\sigma_{r,\text{cond}}^2 = \frac{\sigma_r^2}{2\kappa_r}(1 - e^{-2\kappa_r h})$.
   - Exact $\mathbb{Q}$-martingale gross bond return:
     $$\frac{P_{j+1}}{P_j} = \exp\!\Big(r_j h - B_b (r_{j+1} - \mu_r) - \tfrac{1}{2} B_b^2 \sigma_{r,\text{cond}}^2\Big), \qquad \mathbb{E}^{\mathbb{Q}}\!\left[\frac{P_{j+1}}{P_j} \,\middle|\, \mathcal{F}_j\right] \equiv e^{r_j h}.$$
3. **Zero-Cost Rolling Variance Swap (tenor $\tau_v = 1\text{y}$):**
   - Fair-strike sensitivity $K_v = (1 - e^{-\kappa_v \tau_v}) / (\kappa_v \tau_v)$; notional $N_j = \mathcal{V}_{v,j} / K_v$ ($\mathcal{V}_{v,j} = \partial V / \partial v$).
   - Mark-to-market increment $N_j K_v (v_{j+1} - \mu_v)$ with $\mu_v = \mathbb{E}[v_{j+1} \mid \mathcal{F}_j]$. `paths.py` exposes $v_{j+1} = Y^+$ for a Gaussian Euler draw $Y \sim \mathcal{N}(m, s^2)$ with $m = v_j + \kappa_v(\theta_v - v_j^+)h$ and $s = \xi\sqrt{v_j^+ h}$, so
     $$\mu_v = \mathbb{E}[Y^+] = m\,\Phi(m/s) + s\,\varphi(m/s).$$
   - **Correction.** Earlier versions used $\mu_v = m$. Since $\mathbb{E}[Y^+] \ge m$, that gave the swap a spurious positive drift whenever truncation had non-negligible probability ([Theorem 13](theory_derivations.md#theorem-13-conditional-moments-of-the-exposed-cir-endpoint)). The v1/v2 `dvr` tables and the 4D hedging block in `fltorch_metrics.json` predate the correction. The runs in Sections 7.4 and 7.5 include it.
4. **Self-Financing Update:**
   $$\Pi_{j+1} = (\Pi_j - E_j - Q_j) e^{r_j h} + E_j \frac{S_{j+1}}{S_j} + Q_j \frac{P_{j+1}}{P_j} + N_j K_v (v_{j+1} - \mu_v),$$
   with wealth updated independently as $w_{j+1} = w_j (S_{j+1}/S_j) e^{-\alpha h}$. At each anniversary $t_k$, optimal policyholder cashflows $f(\gamma_k^*)$ (or surrender/terminal payoffs) are deducted directly from $\Pi$.

**Baselines & Funding Convention:**
- All strategies are initialized at model inception value $\Pi_0 = V_0$, isolating pure dynamic replication error while reporting the **day-one shortfall** $V_0 - W_0$ explicitly (with the Adam solvers: `221.2 bps` in 2D, `236.8 bps` in 4D, `236.7 bps` in 5D; with the 4D LM solver: `267.4 bps`).
- **`unhedged`:** $E_j = Q_j = N_j = 0$ (100% money-market cash).
- **`separate_account`:** $E_j = w_j$ ($\Delta \equiv 1$, passive fund replication matching the policyholder's sub-account).
- Terminal discounted P&L is $\mathrm{P\&L} = D(0, \tau_{\text{exit}}) (\Pi_{\tau_{\text{exit}}} - \text{Payoff}_{\tau_{\text{exit}}})$, with $\mathrm{CVaR}_{95}$ reported as positive expected tail loss over the worst 5% P&L outcomes.

### 7.3 Institutional Hedging Stress Lab Extensions (`stress_lab.py`)

1. **Proportional Transaction-Cost Frontier with Drifted Positions (`run_hedging_efficiency_frontier`):**
   At each rebalance date $t_j$, prior equity and bond positions have drifted to $E_{j-1}^{\text{drifted}} = E_{j-1} (S_j / S_{j-1})$ and $Q_{j-1}^{\text{drifted}} = Q_{j-1} (P_j / P_{j-1})$ (initialized at $0$ for $j = 0$), while variance swap notional starts from $N_{j-1}$. Proportional costs with asset-class liquidity multipliers $c_{\text{eq}} = \mathrm{tc}_{\text{bps}} \cdot 10^{-4}$, $c_{\text{bond}} = 0.5\, c_{\text{eq}}$, $c_{\text{vswap}} = 2.0\, c_{\text{eq}}$ are deducted directly from cash *before* interest accrual:
   $$\mathrm{tc}_j = c_{\text{eq}} \big|E_j - E_{j-1}^{\text{drifted}}\big| + c_{\text{bond}} \big|Q_j - Q_{j-1}^{\text{drifted}}\big| + c_{\text{vswap}} \big|N_j - N_{j-1}\big| K_v, \qquad \Pi_j^{\text{after}} = \Pi_j - \mathrm{tc}_j.$$
   For each rebalancing frequency $n_{\text{sub}} \in \{4, 12, 24, 52\}$, simulated 4D paths, optimal actions, and PINN Greeks are evaluated once and replayed identically across all TC tiers (`0, 5, 15 bps`) under exact CRN.

2. **Model-Misspecification Stress Regimes (`run_misspecification_stress`):**
   A single PINN trained under base Heston+HW dynamics (`base_hhw`) hedges realized trajectories drawn from four regimes (`base`, `high_vol_of_vol` with $\xi=0.50, v_0=0.06$, `crash_correlation` with $\rho_{Sv}=-0.88, v_0=0.08, \theta_v=0.06$, and `rate_volatility_shock` with $\sigma_r=0.030, r_0=0.01$). Crucially, market-traded bond returns $P_{j+1}/P_j$ and variance-swap innovations $v_{j+1} - \mu_v$ follow the **realized** regime dynamics, so with the centering of Section 7.2 the traded instruments are $\mathbb{Q}$-martingales under the true market measure. This isolates hedger misspecification in $(\Delta, \mathcal{V}_v, \rho)$, inception valuation, and policy.

3. **5D Cohort-Pooled Stochastic Mortality Hedging (`run_5d_hedging_backtest`):**
   By the law of large numbers across a large homogeneous cohort, idiosyncratic deaths pool into a deterministic conditional survival fraction $\mathrm{surv}_t$ while **systematic stochastic longevity risk** $\mu_t$ persists. Starting from $\mathrm{surv}_0 = 1$:
   $$p_{\text{surv}, j} = \exp(-\mu_j^+ h), \qquad d_{\text{frac}, j} = 1 - p_{\text{surv}, j}, \qquad \mathrm{surv}_{j+1} = \mathrm{surv}_j \, p_{\text{surv}, j}.$$
   All hedge positions scale by $\mathrm{surv}_j$ ($E_j = \mathrm{surv}_j w_j \Delta_j$, $Q_j = \mathrm{surv}_j \rho_j / (-B_b)$, $N_j = \mathrm{surv}_j \mathcal{V}_{v,j} / K_v$), while the dying cohort receives $\mathrm{Death}_j = \mathrm{surv}_j \, d_{\text{frac}, j} \, w_{j+1}$ at substep end (and surviving anniversary cashflows scale by $\mathrm{surv}_{t_k}$). On linear $V = w$ with $\alpha = 0$, this yields the exact pathwise zero-leak identity $\mathrm{surv}_j w_j (S_{j+1}/S_j) - \mathrm{surv}_j (1 - p_{\text{surv}, j}) w_j (S_{j+1}/S_j) = \mathrm{surv}_{j+1} w_{j+1}$. Mortality sensitivity $\partial V / \partial \mu$ is tracked as unhedged longevity exposure (no liquid longevity swap).

4. **FiLM-PINO Multi-Policy Book Hedging (`run_pino_portfolio_hedging`):**
   A heterogeneous book of $N_p = 20$ contracts with individual $(\alpha_p, g_p, \kappa_p, x_{0,p}, w_{0,p}, a_{0,p})$ shares common 4D market paths $(S_t, v_t, r_t)$ with policy-specific deterministic Gompertz cohort survival $\mathrm{surv}_{p, j+1} = \mathrm{surv}_{p, j} \exp(-\lambda(t_j + \tfrac{1}{2}h; x_{0,p}) h)$. At each substep, a single batched `GMWBPINO.eval_value_and_greeks` call evaluates all alive `(policy, path)` pairs and aggregates book-level dollar hedge exposures $(E_{\text{book}}, Q_{\text{book}}, N_{\text{book}})$ weighted by $\mathrm{notional}_p \cdot \mathrm{surv}_{p, j}$. Final book P&L is normalized by total initial premium $\sum_p \mathrm{notional}_p$.

5. **Telescoping Itô/Taylor P&L Attribution (`decompose_hedging_pnl`):**
   Define the discounted replication error $E_t := D_t (\Pi_t - V_t)$ with $E_0 = \Pi_0 - V_0$ (`0` when funded at $V_0$) and $E_{\tau_{\text{exit}}} = \mathrm{P\&L}$. Telescoping $E_t$ across every substep and anniversary yields an **exact pathwise conservation identity** (verified to `5.70e-11 bps` max error):
   - Between $t_j$ and $t_{j+1}$ (with $\Pi_{j+1}^{\text{gross}}$ denoting the zero-TC portfolio increment from $\Pi_j$, and $\Delta \Pi_j^{\text{gross,disc}} = D_{j+1} \Pi_{j+1}^{\text{gross}} - D_j \Pi_j$, $\Delta V_j^{\text{disc}} = D_{j+1} V_{j+1} - D_j V_j$):
     $$\Delta E_j = \underbrace{-D_j \cdot \tfrac{1}{2} w_j^2 \Gamma_j \Big(\big(\tfrac{S_{j+1}}{S_j} - 1\big)^2 - v_j h\Big)}_{\text{Discrete Gamma–Theta}} + \underbrace{\Big((\Delta \Pi_j^{\text{gross,disc}} - \Delta V_j^{\text{disc}}) - \text{Gamma–Theta}_j\Big)}_{\text{Vanna / Volga / Higher-Order Residual}} + \underbrace{(-D_j\, \mathrm{tc}_j)}_{\text{Transaction Cost}}.$$
     Notice that $-D_j \mathrm{tc}_j$ is exact because $\Pi_{j+1} = \Pi_{j+1}^{\text{gross}} - \mathrm{tc}_j e^{r_j h}$ and $D_{j+1} e^{r_j h} = D_j$.
   - Across each intermediate anniversary $t_k < T$ with realized cashflow $C_k$:
     $$\text{Jump}_k = D_k \big(V(t_k^-) - C_k - V(t_k^+)\big) \qquad \big(\text{with } V(t_k^+) \equiv 0 \text{ on full surrender}\big).$$
   - Summing all steps and anniversaries gives $\sum \text{Gamma–Theta} + \sum \text{Vanna/Volga} + \sum \text{Jump} + \sum \text{TC} + (\Pi_0 - V_0) \equiv \mathrm{P\&L}$ identically on every path.

### 7.4 Whalley–Wilmott No-Trade Band (`no_trade_band_equity`, `pinn_dvr_band`)

With proportional costs it is not optimal to rebalance to the exact delta at every step. The equity position is moved only when it leaves a band around the target, and then only to the nearest edge:

$$E_j = \operatorname{clip}\!\Big(E^{\text{drifted}}_{j-1},\; w_j(\Delta_j - H_j),\; w_j(\Delta_j + H_j)\Big), \qquad H_j = \min\!\Big(\tfrac12,\; c_{\text{band}} \big(\mathrm{tc}\, w_j\, e^{-r_j(T - t_j)}\big)^{1/3} |\Gamma_j|^{2/3}\Big).$$

`band_scale` is $c_{\text{band}} = (3 / 2\gamma_{\text{risk}})^{1/3}$ for risk aversion $\gamma_{\text{risk}}$, and $\mathrm{tc}$ is the cost rate. In 4D (`pinn_dvr_band`) only the equity leg is banded. The bond and variance-swap trades are unchanged.

| Hedge at 10 bps cost | Band Scale | Mean Cost (bps) | P&L Std (bps) | P&L RMSE (bps) |
|---|---:|---:|---:|---:|
| 2D FD delta, daily, 500 paths | 0.0 | 105.19 | 64.22 | 121.96 |
| 2D FD delta, daily, 500 paths | 0.1 | 52.53 | 53.87 | 75.08 |
| 4D PINN delta–vega–rho, weekly, 400 paths | 0.0 | 125.81 | 105.56 | 159.44 |
| 4D PINN delta–vega–rho, weekly, 400 paths | 0.1 | 111.91 | 104.05 | 148.95 |

In 2D the band halves the cost and also lowers the P&L volatility. In 4D it cuts the cost by 11% with essentially unchanged volatility. Only one band scale was tested. The cost ratios are those of Section 7.3.

### 7.5 Second-Order `dvr+gamma` Hedge (`second_order_hedge.py`)

`pinn_dvr_gamma` adds a rolling at-the-money straddle with a tenor of 0.25 years to the delta, vega and rho hedge. At each step the option position is $u_j = \operatorname{clip}(\Gamma^V_j / \Gamma^{\text{opt}}_j, -h_{\max}, h_{\max})$ with `h_max = 10`. Delta, vega and rho are then hedged net of the straddle's own Greeks.

- **Option marks.** The straddle is priced with Black–Scholes at the mean Heston variance and marked by a second-order expansion, with each quadratic term centered by its conditional moment. It earns the cash rate on average by construction. Smile, skew-repricing and quote risk are missing, so its benefit is an upper-end estimate.
- **Four-leg costs.** With base rate $\mathrm{tc}$, turnover is charged at $\mathrm{tc}$ on equity, $0.2\,\mathrm{tc}$ on bonds, $0.5\,\mathrm{tc}$ on variance swaps and $2\,\mathrm{tc}$ on option premium. These ratios are illustrative and differ from those of Section 7.3.
- **Ledger.** An independent discounted-gains ledger is compared with the portfolio on every path ([Theorem 14](theory_derivations.md#theorem-14-four-leg-portfolio-conservation-with-a-rolling-straddle)). The largest difference per run is between `1.6e-10` and `2.0e-10 bps`, now also with mortality switched on.

Weekly rebalancing on 50,000 common paths. Rows with cost use `band_scale = 0.1`.

| Model | Cost (bps) | Strategy | RMSE (bps) | CVaR 99% (bps) | Equity cost | Bond cost | Var-swap cost | Option cost | Total cost (bps) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4D, mortality off | 0 | `pinn_dvr` | **83.6** | 275.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4D, mortality off | 0 | `pinn_dvr_gamma` | **26.0** | 76.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4D, mortality off | 10 | `pinn_dvr` | **108.0** | 374.9 | 35.5 | 6.1 | 15.1 | 0.0 | 56.7 |
| 4D, mortality off | 10 | `pinn_dvr_gamma` | **153.7** | 382.4 | 36.8 | 6.0 | 14.0 | 77.5 | 134.4 |
| 5D, expected hazard | 0 | `pinn_dvr` | **80.7** | 260.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5D, expected hazard | 0 | `pinn_dvr_gamma` | **26.6** | 74.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5D, expected hazard | 10 | `pinn_dvr` | **102.0** | 351.9 | 34.2 | 5.3 | 14.3 | 0.0 | 53.8 |
| 5D, expected hazard | 10 | `pinn_dvr_gamma` | **142.9** | 355.4 | 35.5 | 5.3 | 13.4 | 72.9 | 127.1 |
| 4D, Gompertz | 0 | `pinn_dvr` | **83.0** | 258.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4D, Gompertz | 0 | `pinn_dvr_gamma` | **31.7** | 67.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4D, Gompertz | 10 | `pinn_dvr` | **97.3** | 342.7 | 34.7 | 5.5 | 9.2 | 0.0 | 49.4 |
| 4D, Gompertz | 10 | `pinn_dvr_gamma` | **132.4** | 342.5 | 35.9 | 5.5 | 6.6 | 74.6 | 122.6 |

- **Without costs** the straddle cuts RMSE from 83.6 to 26.0, from 80.7 to 26.6 and from 83.0 to 31.7 bps.
- **At 10 bps the ranking reverses in all three models:** 108.0 to 153.7, 102.0 to 142.9 and 97.3 to 132.4 bps. The option leg alone costs 73 to 77 bps. The earlier 400-path result, which favored the straddle, charged only equity turnover.
- **Residual curvature.** In the 4D case without mortality the mean absolute residual gamma falls from 0.52 to 0.00 (compared with 4.15 to 3.61 on the superseded `rwf_mlp` checkpoint, which suffered curvature spikes). Residual volga rises from 0.25 to 0.47, since one option can match only one curvature direction.
- **5D row.** The 5D model is evaluated at its expected hazard, with deaths paid at a Gompertz hazard of equal survival to maturity. Unexpected mortality changes are left out.

---

## 8. Parameter-Conditioned FiLM-PINO v2 (`pino.py`)

This section describes v2, which is still the baseline model. Sections 13.1 and 13.2 cover v3 and v4, and Section 13.5 compares all three.

`GMWBPINO` lifts the 4D Heston + Hull–White + Gompertz PDE to a **10D neural operator** mapping $(\tau, w, a, v, r; \psi) \mapsto V$, where $\psi = (\alpha, g, \kappa, x_0, \rho_{Sv}) \in \mathcal{H} \subset \mathbb{R}^5$:

1. **Branch–Trunk FiLM Modulation (`PeriodPINONet`):**
   - The **branch MLP** ($5 \to 128 \to 128 \to 2 L H$ with SiLU) maps normalized parameters $\tilde{\psi} \in [-1, 1]^5$ to per-layer modulation pairs $\{(\gamma_l, \beta_l)\}_{l=0}^{L-1}$. Its final linear layer is **zero-initialized**, guaranteeing exact identity FiLM modulation at initialization.
   - The **trunk** (`FiLMModifiedMLP`, `hidden_dim=160, num_layers=4` standard; `256, 5` paper) modulates each residual block as
     $$z_{l+1} = z_l + \mathrm{SiLU}\!\big((1 + \gamma_l) \odot (W_l z_l + b_l) + \beta_l\big).$$
2. **Per-Sample Analytical Baseline & PDE Operator:** Asymptotic slope $s_k(\alpha_i, \kappa_i)$, Period-$M$ put strike $K(a_i, g_i, \kappa_i)$, fee $\alpha_i$, leverage $\rho_{Sv, i}$, and Gompertz hazard $\lambda(t_k - \tau_i; x_{0, i})$ are evaluated elementwise across each collocation batch, using chunked affine baseline precomputation and per-sample impulse operator (`apply_impulse_operator_pino`).
3. **FiLM-PINO v2 Training Upgrades (Sobol QMC + 2-Pass RAD + CUDA-Graph EMA):**
   - **Scrambled 10D Sobol QMC with Face & Kink Warps (`_sample_states_and_psi`):** Base draws $u \in [0, 1]^{10}$ come from an advancing-seed `torch.quasirandom.SobolEngine(dimension=10, scramble=True)`. To prevent boundary and free-boundary under-resolution in 10D:
     - **15% parameter-face warp:** pushes one random coordinate of $\tilde{\psi}$ to either an exact hypercube face (`50%`) or the outer `10%` margin (`50%`).
     - **Dual-kink wealth warp:** allocates `20%` of $w$ around $w = a$ (Gaussian spread $0.03 + 0.25 a$), `15%` around the effective guarantee strike $w = K(a) = a - \kappa(a - G)^+$ (spread $0.02 + 0.20 K(a)$), `30%` on the lower `40%` of $[w_{\min}, w_{\max}]$, and `35%` across the full range.
     - **Time & base warps:** `40%` quadratic clustering toward $\tau \to 0$; `10%` exact $a=0$, `10%` exact $a=1$, `15%` in $[0, 2G]$, and `65%` bulk.
   - **2-Pass Residual-Based Adaptive Distribution (RAD) Collocation Refresh (`_pde_rows_rad`, `_data_rows_rad`):**
     For each period $k$, Adam optimization splits cleanly at the midpoint (`steps_p1 = steps // 2`, `steps_p2 = steps - steps_p1`) while preserving a **single continuous cosine LR schedule** and **carrying over Adam first/second moment buffers** into Pass 2. At the midpoint, oversampled Sobol candidate pools (up to `2n` capped at `131,072` for interior PDE; `1.5n` capped at `49,152` for terminal data) are scored with the current network and resampled with RAD density (Wu et al. 2023, default $\beta_{\text{RAD}} = 1.0, c_{\text{RAD}} = 1.0$):
     $$p_i \propto \frac{|e_i|^{\beta_{\text{RAD}}}}{\frac{1}{N_{\text{cand}}}\sum_j |e_j|^{\beta_{\text{RAD}}}} + c_{\text{RAD}},$$
     keeping a `50%` uniform Sobol anchor + `50%` RAD-weighted draw on terminal data rows and fresh boundary strata (`w0`, `wmax`, `a0`, `zero`).
   - **CUDA-Graph-Compatible EMA with Monotonic Held-Out Selection (`_run_adam`, `fit`):**
     During Pass 2 (default `ema_decay = 0.995`), EMA parameter shadows $\bar{\theta}$ update inside the captured `torch.cuda.CUDAGraph` without device-to-host syncs via a pre-tabulated scalar weight tensor $w_{\text{ema}}[t] \in \{1.0, 1 - d_{\text{ema}}\}$ and in-place linear interpolation $\bar{\theta} \leftarrow \mathrm{lerp}(\bar{\theta}, \theta, w_{\text{ema}}[t])$. At period end, both raw weights $\theta$ and EMA weights $\bar{\theta}$ are evaluated on the independent Sobol held-out validation pool (`val_n`), and $\bar{\theta}$ is adopted **if and only if** $\mathcal{L}_{\text{val}}(\bar{\theta}) \le \mathcal{L}_{\text{val}}(\theta)$ and finite—guaranteeing monotonic held-out quality.
4. **Tiled Portfolio Evaluation (`price_portfolio_scenarios`):** Evaluates $N_s \times N_p$ portfolio-scenario grids at $t = 0$ ($\tau = \Delta t$ on Period `period_k`, default `1`) by precomputing per-policy slopes $s_k(\alpha_p, \kappa_p) e^{-\alpha_p \Delta t}$ and FiLM tensors $\{(\gamma_l(\psi_p), \beta_l(\psi_p))\}$ **once** for all $N_p$ policies, then sweeping bounded tiles of size $\le \texttt{batch\_size}$ (`100,000` for prices, `50,000` for prices + 1st/2nd-order autodiff Greeks).
5. **Batched Fair-Fee Bisection (`solve_fair_fee`):** Exploits strict monotonicity of $V(0; \alpha)$ in $\alpha$ to solve $V(0; \alpha^*) = 1.0$ across arbitrary batches of contracts in `25` vectorized bisection steps (`~1e-9` bracket width in $\alpha$). Section 19.1 describes the Newton solver with parameter sensitivities.

---

## 9. Solvency II Net Liability SCR, 500M Streaming & One-Year Forward Run (`solvency2.py`)

### 9.1 Instantaneous Net Guarantee Liability SCR & 500M-Valuation Streaming (`run_solvency2_streaming`)

In a Variable Annuity, the policyholder's sub-account wealth $W$ is held in a segregated unit-linked fund backed 1-for-1 by fund assets. The insurer's balance-sheet Basic Own Funds (BOF) exposure is therefore the **net guarantee (rider) liability**:

$$L_{\text{net}, 0} = \sum_{p=1}^{N_p} A_{0,p} \big(V_{0,p} - w_{0,p}\big), \qquad L_{\text{net}, s} = \sum_{p=1}^{N_p} A_{0,p} \big(V_{s,p} - w_{0,p} S_{\text{mult}, s}\big), \qquad \Delta L_s = L_{\text{net}, s} - L_{\text{net}, 0}.$$

Correlated shocks $(Z_S, Z_v, Z_r)$ are drawn from a **unit-variance multivariate Student-$t$ copula** ($\nu = 10$ degrees of freedom, preserving the exact Heston+HW $3 \times 3$ Cholesky correlation matrix with $\rho_{Sv} = -0.70, \rho_{Sr} = +0.20, \rho_{vr} = 0.0$):
- Equity shock: $S_{\text{mult}} = \mathrm{clip}\big(\exp(-\tfrac{1}{2}\sigma_{\text{eq}}^2 + \sigma_{\text{eq}} Z_S),\, 0.35, 2.20\big)$ with $\sigma_{\text{eq}} = 0.22$.
- Variance shock: $v_s = \mathrm{clip}\big(v_0 \exp(-\tfrac{1}{2}(0.55)^2 + 0.55 Z_v),\, v_{\min}, v_{\max}\big)$.
- Rate shock: $r_s = \mathrm{clip}\big(r_0 + \max(0.015, \sigma_{r,1\text{y}}) Z_r,\, r_{\min}, r_{\max}\big)$.

Solvency II 99.5% VaR SCR is $\mathrm{SCR} = \mathrm{Quantile}_{0.995}(\Delta L)$, Expected Shortfall is $\mathrm{ES}_\alpha = \mathbb{E}[\Delta L \mid \Delta L \ge \mathrm{Quantile}_\alpha(\Delta L)]$, and capital intensity is expressed relative to base fund AUM $W_0 = \sum_p A_{0,p} w_{0,p}$. To scale to `50,000` outer scenarios × `10,000` policies (`500,000,000` valuations) inside `< 1 GB` VRAM and `< 0.5 GB` host RAM, `run_solvency2_streaming` streams scenarios in chunks of `5,000` (sub-reducing in slices of `500`) and evaluates nonparametric bootstrap SE (`n_bootstrap = 500`) along prefix checkpoints $N_s \in \{500, 1000, 2500, 5000, 10000, 25000, 50000\}$.

### 9.2 One-Year Forward-Evolved BOF (`run_solvency2_1yr_forward`)

This run evolves the book over $[0, \Delta t]$ instead of shocking it instantaneously. It uses the horizon and confidence level of Solvency II Article 101, but it is **not** an undertaking-level Article 101 calculation: it uses pricing dynamics, one rider portfolio, and no other risk modules, expenses, taxes, new business or risk margin.

1. Simulate $N_s$ antithetic one-year 4D paths on the substep grid ($h = \Delta t / 24$) with $\alpha = 0$, giving the discounted gross index $M_j = D_j S_j / S_0$ and the state $(S_1/S_0, v_1, r_1, D_1)$.
2. For each policy compute survival $p_j = \exp\!\big(-\int_0^{t_j} \lambda(u; x_0)\,du\big)$ with the midpoint rule of `paths.py`, and substep deaths $q_j$. Deaths are paid along the year with the trapezoid rule of Section 3.3.
3. Evaluate the pre-anniversary value $V^{\text{opt}}_{1} = \mathcal{M} V_{\text{Period 2}}(\Delta t, \cdot)$ at $w_1^- = w_0 (S_1/S_0) e^{-\alpha \Delta t}$ with the policy's **issue** age $x_0$ unchanged.
4. The discounted net liability per scenario is
   $$L_{\text{net},1} = \sum_p A_{0,p}\Big[\text{PV of first-year deaths} + D_1\, p_{\Delta t}\, V^{\text{opt}}_{1} - \text{discounted gross fund backing the policy}\Big],$$
   where the fund units of a policyholder who dies are released at the time of death. A pure fund claim ($V = w$, no fee) has zero net liability on every path.

**Two errors in the earlier version are fixed.**

- **Double ageing.** The network evaluates the hazard at calendar time, $\lambda(t; x_0) \propto e^{0.085(x_0 - 60 + t)}$. Adding one year to $x_0$ counted the first year twice and scaled the hazard by $e^{0.085} - 1 = 8.87\%$.
- **Death timing.** Deaths were settled at the end of the year.

The bootstrap now resamples antithetic pairs instead of single scenarios. Result for the 1,000-policy book with 50,000 scenarios (200 million Period-2 evaluations in 6.3 s): 99.5% VaR of **`$26,501`** (25.46% of AUM), bootstrap SE `$355`, and ES of `$31,435`. The v2 figure of `$274,995` on a 10,000-policy book carries both errors and is superseded.

### 9.3 Risk-Factor Attribution & Cohort Tail Risk Heatmap (`run_solvency2_risk_attribution`)

Using identical outer scenarios $(S_{\text{mult}}, v, r)$ across `10,000` policies:
- **Standalone Market SCRs:** evaluate `equity_only` $(S_{\text{mult}}, v_0, r_0)$, `vol_only` $(1, v, r_0)$, and `rate_only` $(1, v_0, r)$ individually to obtain $\mathrm{SCR}_{\text{eq}}, \mathrm{SCR}_{\text{vol}}, \mathrm{SCR}_{\text{rate}}$.
- **Deterministic Longevity Shock:** shift issue age $x_{0,p} \leftarrow \mathrm{clip}(x_{0,p} + \Delta x_{\text{long}}, x_{\min}, x_{\max})$ with $\Delta x_{\text{long}} = -3.0\text{ yrs}$ at base market $(1, v_0, r_0)$ to measure $\Delta L_{\text{long}} = L_{\text{net}}^{\text{long}} - L_{\text{net}, 0}$.
- **Market Diversification Benefit:**
  $$\mathrm{Div}_{\$} = \big(\mathrm{SCR}_{\text{eq}} + \mathrm{SCR}_{\text{vol}} + \mathrm{SCR}_{\text{rate}}\big) - \mathrm{SCR}_{\text{combined}}, \qquad \mathrm{Div}_{\%} = 100 \cdot \frac{\mathrm{Div}_{\$}}{\mathrm{SCR}_{\text{eq}} + \mathrm{SCR}_{\text{vol}} + \mathrm{SCR}_{\text{rate}}}.$$
- **4×4 Cohort Tail Risk Heatmap:** across the worst `1%` of combined scenarios (`n_tail = ceil(0.01 * N_s)`), compute each policy's mean per-dollar net liability loss $\bar{\ell}_p = \frac{1}{n_{\text{tail}}} \sum_{s \in \mathcal{T}} [(V_{s,p} - S_{\text{mult},s} w_{0,p}) - (V_{0,p} - w_{0,p})]$ and bin onto a $4 \times 4$ grid of issue age $x_0 \in [55, 75]$ (`5`-year bins) vs guaranteed rate $g \in [0.05, 0.15]$ (`2.5%` bins).

### 9.4 PINO v4: `fast_fp32` Throughput and Shifted-Sobol Importance Sampling

**Throughput.** PINO v4 trains in `float64`. With `fast_fp32=True` the portfolio engine evaluates a `float32` copy of the period network. Pricing 10,000 policies × 1,000 scenarios took 0.216 s, or **46.22 million valuations per second**, against 7.62 million for v3 on the same grid. The SCR on this 1,000-scenario set was `$244,102`, with a bootstrap SE of `$34,656`.

**Precision.** `measure_fp32_vs_fp64_parity` prices the same 1,000 × 1,000 grid in both precisions on the GPU. The largest price error is **0.0237 bps** (RMSE 0.0023 bps), and the VaR differs by `2.4e-05%`.

**Importance sampling (`run_solvency2_importance_sampling_scr`).** A 1,000-scenario SCR rests on five tail points. The estimator therefore shifts the Gaussian drivers towards equity losses, $\varepsilon \sim \mathcal{N}(\mu, I_3)$ with $\mu = (-2, 0, 0)$, and draws them with scrambled Sobol points.

*Why the weight is Gaussian although the shocks are Student-t.* The shocks are $X = L\,\varepsilon\,\sqrt{(\nu - 2)/\chi^2_\nu}$ with $\varepsilon$ and $\chi^2_\nu$ independent. The shift changes only the law of $\varepsilon$. In the ratio of joint densities the $\chi^2_\nu$ factor cancels:

$$\omega = \frac{\varphi(\varepsilon)\, f_{\chi^2_\nu}(c)}{\varphi(\varepsilon - \mu)\, f_{\chi^2_\nu}(c)} = \exp\!\big(-\mu^\top \varepsilon + \tfrac12 \|\mu\|^2\big).$$

Hence $\mathbb{E}_\mu[\omega\, h(X)] = \mathbb{E}[h(X)]$ for every integrable $h$, including after the clipping of Section 9.1. Quantiles and expected shortfall are nonlinear in these averages and can still have finite-sample bias ([Theorems 11 and 12](theory_derivations.md#5-randomized-quasi-monte-carlo-and-student-t-importance-sampling)).

| Measure | Large book, 8 scrambles | Showcase book, 32 scrambles | Equal-budget plain MC, measured | Measured SE Reduction |
|---|---:|---:|---:|---:|
| Policies × scenarios | 10,000 × 8,192 | 1,000 × 32,768 | 1,000 × 32,768 | — |
| 99.5% VaR ± SE ($) | 241,291 ± 1,639 | **24,205 ± 71** | 24,345 ± 365 | **5.2×** |
| 99.5% ES ± SE ($) | 289,066 ± 1,106 | 28,993 ± 88 | 28,874 ± 508 | **5.8×** |
| 95% Student-$t$ interval for VaR ($) | not stored | `[24,056, 24,344]` | `[23,392, 24,879]` | — |
| Effective sample size | 272 (3.3%) | 758 (2.3%) | — | — |

- **The first column** is the earlier 10,000-policy run. Its reductions of 5.06× for VaR and 9.04× for ES compared against an *estimated* plain-MC error and rested on 8 scrambles.
- **The other columns** use the 1,000-policy book of Section 17 and 32 scrambles. The plain-MC error is now *measured* on a separate run of the same size. Intervals use Student's $t$ with 31 degrees of freedom and are centered on the replicate mean.
- **A low effective sample size** is expected for tail weights and makes these runs unsuitable for the center of the distribution.
- **`var_995_raw_cdf` is a diagnostic only.** It inverts the raw cumulative weights without normalization. Those weights need not reach 99.5% of probability mass, and in 22 of the 32 replicates they do not, so the entry is stored explicitly as `null`. The headline estimator inverts the tail side and is finite in every replicate. Together with the 35 absent surrender-boundary entries at $k = 5$ (Section 19.2), those are normalized prior to serialization (`json_nonfinite_conversions.count = 0`).

---

## 10. Actuarial Product Extensions, Sensitivity & Behavioral Lapse (`fd_2d_ratchet.py`, `sensitivity.py`)

### 10.1 Annual High-Water-Mark Ratchet GMWB & Pro-Rata Lifetime GLWB (`FD2DRatchetSolver`)

`FD2DRatchetSolver` extends the 2D Rannacher + Crank–Nicolson + PCHIP solver to two major institutional VA product structures (reducing identically to `FD2DSolver` when `enable_ratchet=False, glwb_mode=False`). The 4D Heston + Hull–White counterpart is described in Section 14.

1. **Annual High-Water-Mark Ratchet (`enable_ratchet=True`, default `ratchet_cap = 2.0`):**
   Immediately prior to the anniversary withdrawal/surrender decision at each $t_k < T$, the benefit base steps up to the capped account high-water mark:
   $$a_{\text{eff}} = \min\!\big(\max(a, w),\; a_{\text{cap}}\big),$$
   requiring the benefit-base grid to span $[0, a_{\text{cap}}]$ and enforcing exact diagonal monotonicity along $a = w$.

2. **Guaranteed Lifetime Withdrawal Benefit (`glwb_mode=True`):**
   - Guaranteed annual withdrawal scales proportionally with current benefit base: $G(a) = g \, a \, \Delta t$.
   - **Regime A (Within-Guarantee, $\gamma \in [0, G(a)]$):** Withdrawals do **not** deplete the benefit base ($a^+ = a$, $w^+ = (w - \gamma)^+$) and continue to be paid even if $w = 0$.
   - **Regime B (Pro-Rata Excess Withdrawal, $\gamma \in (G(a), w]$ when $w > G(a)$):** Parameterizing $\gamma = G(a) + \theta (w - G(a))$ for $\theta \in (0, 1]$ yields exact post-withdrawal states
     $$w^+ = (1 - \theta)(w - G(a)), \qquad a^+ = a \cdot \frac{\max(w - \gamma, 0)}{\max(w - G(a), 10^{-12})} = (1 - \theta) a,$$
     with net cashflow $f_{\text{GLWB}}(\gamma) = G(a) + (1 - \kappa)\,\theta(w - G(a))$.
   - **Surrender & Terminal Payoffs:** $S_{\text{surr}}^{\text{GLWB}}(w, a) = w - \kappa \max(w - \min(G(a), w), 0)$ and $V(T^-, w, a) = \max(w, a - \kappa (a - G(a))^+)$.

### 10.2 Variance–Rate Correlation & Age-65 Gompertz–CIR Longevity Bridge (`sensitivity.py`)

1. **`rho_vr` Sensitivity (`run_rho_vr_sensitivity`):** Sweeps $\rho_{vr} \in \{-0.25, 0.0, +0.25\}$ under Common Random Numbers (`ControlRandomizedLSM` + `evaluate_policy_oos`) after verifying strict positive-definiteness ($\lambda_{\min}(\mathbf{R}) > 10^{-12}$) of the $3 \times 3$ correlation matrix $\mathbf{R}$.
2. **Age-65 Gompertz–CIR Calibration Bridge (`run_mortality_longevity_bridge`):** Resolves the parameter discrepancy between deterministic Gompertz (Stage 3) and default CIR mortality (Stage 2b) by matching initial intensity at age $x_0 = 65$:
   $$\mu_0 = \bar{\mu}_0 = \lambda(0; 65) = 0.004\,e^{0.085 \times 5} \approx 0.00611836,$$
   and sweeping $\sigma_\mu \in \{0.0, 0.02, 0.04\}$ (4D deterministic Gompertz at $\sigma_\mu = 0$ vs 5D CIR with Feller check $2\kappa_\mu \bar{\mu}_0 > \sigma_\mu^2$) over shared CRN market Brownian drivers to isolate the pure longevity volatility premium.

### 10.3 Bounded-Rationality Quantal-Response (Logit) Policyholder Model (`run_behavioral_lapse_spectrum`)

To quantify the economic spread between naive actuarial assumptions and worst-case optimal control, four policies are evaluated on identical 4D CRN paths (`n_paths = 30,000`):
1. **`static_guaranteed`:** Always withdraw $\gamma = \min(G, a)$, never surrender.
2. **`naive_lapse`:** Full surrender whenever $w > 1.5 a$ (and $w > 10^{-6}$); otherwise withdraw $\min(G, a)$.
3. **`behavioral_logit` (Quantal Response):** At each anniversary $t_k < T$, form the exact Bellman $Q$-values for all `n_gamma = 41` candidate withdrawals $Q(\gamma_i) = f(\gamma_i) + V(t_k^+, (w - \gamma_i)^+, a - \gamma_i, z)$ plus full surrender $Q_{\text{surr}} = S_{\text{surr}}(w, a)$ (masked to $-\infty$ if $w \le 10^{-6}$). Sample the realized action from the Boltzmann / softmax distribution with rationality temperature $\tau_{\text{logit}} = 0.02$:
   $$\mathbb{P}(a = i \mid s_k) = \frac{\exp\!\big((Q_i - Q_{\max}) / \tau_{\text{logit}}\big)}{\sum_{j=0}^{n_\gamma} \exp\!\big((Q_j - Q_{\max}) / \tau_{\text{logit}}\big)}.$$
   As $\tau_{\text{logit}} \to 0^+$, the policy converges to 100% rational HJB–QVI control; finite $\tau_{\text{logit}} > 0$ captures realistic bounded-rationality dispersion across hold, guaranteed, excess, and surrender regimes.
4. **`optimal_qvi`:** 100% rational `argmax` HJB–QVI policy.

The **Dynamic Lapse Risk Charge** is reported as $10^4 (V_{\text{optimal\_qvi}} - V_{\text{static\_guaranteed}})$ (`+78.1 bps`), alongside the rationality spread vs bounded-rationality logit $10^4 (V_{\text{optimal\_qvi}} - V_{\text{behavioral\_logit}})$ (`+350.4 bps`).

---

## 11. Forward-Laplacian Jet Algebra & PDE Operator Convention (`fl_pde_ops.py`)

Sections 11–19 document the second-order layer built on `fltorch 0.4.1`. All runs used one RTX 2080 (`--mode standard`). The plain solvers and the 4D ratchet were trained with seeds `2026`, `2027` and `2028`. Tables show seed `2026` unless they say otherwise. Section 20 summarizes the reviews.

**Numbers come from the current `results/*.json` files unless they are marked otherwise.** "Audit" marks figures measured once in the [v3 audit](v3_audit_report.md). "Development" marks findings from runs that were not stored.

### 11.1 Operator and Jet Propagation

For a scalar network $f(x)$ with $x = (\tau, w, a[, v, r[, \mu]])$, `fltorch.forward_operator` evaluates

$$L f = \tfrac{1}{2} \operatorname{tr}\!\big(A(x)\, \nabla^2 f\big) + b(x) \cdot \nabla f$$

over the active columns (`dims`): $w$ in 2D, $(w, v, r)$ in 4D and $(w, v, r, \mu)$ in 5D. Neither $\tau$ nor the frozen benefit base $a$ enters $L$. Each layer carries the jet $(z, \nabla z, L z)$ forward, using

$$L(Wz + c) = W\, Lz, \qquad L\,\sigma(z) = \sigma'(z)\, Lz + \tfrac{1}{2} \sigma''(z)\, \nabla z^\top A\, \nabla z, \qquad L(fg) = f\, Lg + g\, Lf + \nabla f^\top A\, \nabla g.$$

One forward pass therefore returns $(R, \nabla R, L R)$ without second-order backpropagation. The gradient includes $\partial_\tau R$, which the PDE residual also needs.

### 11.2 Covariance Convention

The factor $\tfrac{1}{2}$ belongs to `fltorch`, and $A$ is the full instantaneous covariance matrix. A mixed partial appears twice in the trace, so both off-diagonal entries store the full covariance and **no extra factor of 2 is applied**: $\tfrac{1}{2}(A_{wv} + A_{vw}) V_{wv} = \rho_{Sv}\, \xi\, v\, w\, V_{wv}$. In 4D:

$$A = \begin{pmatrix} v w^2 & \rho_{Sv}\,\xi\, v w & \rho_{Sr}\,\sigma_r \sqrt{v}\, w \\ \rho_{Sv}\,\xi\, v w & \xi^2 v & \rho_{vr}\,\xi\,\sigma_r \sqrt{v} \\ \rho_{Sr}\,\sigma_r \sqrt{v}\, w & \rho_{vr}\,\xi\,\sigma_r \sqrt{v} & \sigma_r^2 \end{pmatrix}, \qquad b = \begin{pmatrix} (r - \alpha) w \\ \kappa_v(\theta_v - v) \\ \kappa_r(\theta_r - r) \end{pmatrix}.$$

The 5D operator adds the independent entries $A_{\mu\mu} = \sigma_\mu^2 \mu$ and $b_\mu = \kappa_\mu(\theta_\mu(t_k - \tau) - \mu)$.

### 11.3 Affine Source Splitting

The residual operator is affine because of the death benefit:

$$\mathcal{P}[V] = V_\tau - L V + (r + \lambda) V - \lambda w, \qquad \mathcal{P}[0] = -\lambda w.$$

With $V = V_{\text{base}} + R$, the baseline contribution is precomputed once per collocation pool. Two equivalent conventions are used, and mixing them would drop or double-count the death benefit:

| Residual evaluated on $R$ | Stored source | Used in |
|---|---|---|
| Homogeneous part only: $R_\tau - LR + (r+\lambda)R$ | $\mathcal{P}[V_{\text{base}}]$, including $-\lambda w$ | `fl_qvi_pinn.py`, `fl_ratchet_pinn.py`, `pino_v4.py` |
| Full affine operator $\mathcal{P}[R]$, including $-\lambda w$ | $\mathcal{P}[V_{\text{base}}] - \mathcal{P}[0]$ | `qvi_pinn.py`, `fl_pde_ops.py`, `pino.py` |

For the linear baseline $V_{\text{base}} = s_k e^{-\alpha\tau} w$, the first source reduces to $\lambda (V_{\text{base}} - w)$. The audit found residuals matching second-order autograd to about `1e-15` in the 2D and 4D cases it tested. It checked the 5D operator by reading and through the unit tests only.

---

## 12. Layerwise Levenberg–Marquardt QVI-PINN (`FLBackwardQVIPINN`, `fl_qvi_pinn.py`, `fl_shape_net.py`)

### 12.1 Least-Squares Problem, Step, and `FLShapePeriodNet`

`FLBackwardQVIPINN` keeps the backward period structure of Section 4, and trains each period in `float64` as a nonlinear least-squares problem over scrambled-Sobol pools:

$$\Phi(\theta) = \sum_b \frac{1}{n_b} \sum_{i=1}^{n_b} r_{b,i}(\theta)^2, \qquad \big(J^\top J + \lambda_{\text{LM}} D\big)\, \delta = -J^\top r.$$

The active blocks are the interior PDE, $w=0$ PDE, $V_{ww}=0$ at $w_{\max}$, anniversary target, $a=0$, and $w=a=0$ (shape blocks for $\Delta, \Gamma, V_a$ are disabled because `w_no_arb=0.0`). `fltorch` averages within each block, so a block is weighted by multiplying it by $\sqrt{\text{weight}}$ and **not** by a further $1/\sqrt{n_b}$. A trial step is accepted only if it lowers $\Phi$.

**Shape-preserving architecture (`arch="shape_convex"`).** All three plain solvers now use `FLShapePeriodNet` (`src/pinnsurance/models/fl_shape_net.py`), a positive softmax-weighted portfolio of analytical Black–Scholes puts with learned nondecreasing piecewise-linear strikes $K_i(a)$ and cash leg $C(a)$ (`softplus` slopes on `n_a_gates=10` knots, `n_strikes=8` atoms, network inputs excluding $w$ and $a$). One formula covers all dimensions:

$$V = E\,w + e^{-\rho_c \tau} C(a) + (1 - \epsilon) \sum_i p_i\, P\big(w; K_i(a), \rho_i, \sigma_i\big) + \epsilon\, E\, \frac{a^2}{2(1 + w + a)},$$

where every put has the stock leg $E\,w$ and $\epsilon$ is 64 machine epsilons. In 2D and 4D $E = B = s_k e^{-\alpha\tau}$. In 2D constant parameters propagate the Black–Scholes PDE identically; in 4D/5D each atom carries neural $(\sigma_i(\tau, z), r_{\text{eff},i}(\tau, z))$ and 5D learns a mortality-consistent equity factor $B \le E(\tau, z) \le 1$ (`hidden_dim=32`, `num_layers=2` in 2D/4D; `40`, `2` in 5D; `silu`). Per-period parameter counts (`k < M` / `k = M`) are **98 / 1** in 2D (883 total), **4,979 / 1,976** in 4D (46,787 total), and **6,596 / 2,865** in 5D (62,229 total). The superseded `rwf_mlp` baseline (`48 × 3`, `5,090 / 5,186 / 5,234` params, `9,728` rows, `w_no_arb=0.05`) is archived in `results_exp_shape_v2/old_plain_backup.json`.

**Row budget of the `shape_convex` runs (`w_no_arb=0.0`, `w_term=25.0`, `reachable_fraction=0.15`).**

| Block | 2D / 4D rows | 5D rows |
|---|---:|---:|
| Interior PDE (`n_pde`) | 2,048 | 2,560 |
| Anniversary target (`n_term`) | 2,048 | 2,560 |
| $w = 0$, $w_{\max}$, $a = 0$ and $w = a = 0$ (`n_bc = 256` each) | 1,024 | 1,024 |
| **Total** | **5,120** | **6,144** |

**Linear solver.** `_lm_solver` chooses from the number of residual rows and the number of parameters $p$:

| Condition | Solver | Used by |
|---|---|---|
| `rows * p > 10^8` | Matrix-free conjugate gradients | FiLM-PINO v3, which requests `"cg"` explicitly (Section 13.1) |
| `rows * p <= 10^8` and `rows < p` | Woodbury (`rows × rows` system) | Plain 5D `shape_convex` ($k < M$: 6,144 rows, $p$ = 6,596); small ablation runs (Section 18) |
| `rows * p <= 10^8` and `rows >= p` | Direct Cholesky (`p × p` system) | Plain 2D/4D `shape_convex` (5,120 rows, $p \le 4{,}979$); Ratchet ($k < M$: 8,576 rows, $p \le 5{,}186$); PINO v4 (12,800 rows, $p$ = 7,226) |

### 12.2 Why `scaling="identity"`

All production LM solvers use $D = I$ rather than Marquardt's $D = \operatorname{diag}(J^\top J)$ (running maximum). The output weights start small, and at zero in Period $M$, so most entries of $\operatorname{diag}(J^\top J)$ are tiny. Relative to such a $D$, automatic damping starts near `1e4` and stalls around `1`. This is a development observation recorded in the `fit` docstring, not a logged benchmark. The class default is still `"marquardt"`; the benchmark presets pass `"identity"`. FiLM-PINO v3 used `"marquardt"`.

### 12.3 Shape Penalty (Historical `rwf_mlp` Baseline) and Submodularity Assumption

The promoted `shape_convex` plain models use `w_no_arb=0.0` because $\Delta \in [0, 1]$, $\Gamma \ge 0$, and $V_a \ge 0$ hold by construction. Previously, the superseded `rwf_mlp` models enforced shape softly via squared hinges:

$$r^{q}_i = \sqrt{w_{\text{arb}}\, c_q\, \omega_q(\tau_i)}\; \max(m - q_i, 0), \qquad q \in \{\Delta, \Gamma, V_a\}.$$

| Setting | Superseded `rwf_mlp` | Pilot (Section 12.7) |
|---|---:|---:|
| `w_no_arb` | 0.05 | 0.05 |
| `n_no_arb` | 1,024 | 2,048 |
| Weights $c_\Delta, c_\Gamma, c_{V_a}$ | 1.0, 0.5, 6.0 | 2, 2, 8 (2D) and 2, 1.5, 8 (4D/5D) |
| Margin $m$ | 0 | 1e-4 |
| Smallest sampled $\tau$ | $0.05\,\Delta t$ | $0.005\,\Delta t$ |
| Collocation passes | 2 | 3 |

**Submodularity ($V_{wa} \le 0$) kill-test.** Because `FLShapePeriodNet` composes nondecreasing strikes $K_i(a)$ with puts ($P_{wK} \le 0$), it implies submodularity $V_{wa} \le 0$ (whereas no universal approximation theorem holds for $\Delta \in [0, 1], \Gamma \ge 0, V_a \ge 0$ alone without it). Running `scripts/run_submodularity_kill_test.py` on three refined `FD2DSolver` grids (`results/submodularity_kill_test.json`) finds small positive mixed differences near $a - w \approx G = 0.10$ at $k = 9, \tau \approx 0$ on the two finer grids (and in period 1 on the coarsest grid):

| Grid ($n_w \times n_a \times n_\tau$) | Interior $\tau > 0$ max `rect` (bps) | Interior $\tau > 0$ frac $> 10^{-4}$ | Interior $\tau > 0$ max $V_{wa}$ (ratio vs $\|{\min}\|$) | All incl. $\tau = 0$ max `rect` (bps) | All incl. $\tau = 0$ max $V_{wa}$ |
|---|---:|---:|---:|---:|---:|
| 161×51×40 | 0.1485 | 0.028% | 5.93e-02 (1.19e-03) | 0.1719 | 6.87e-02 |
| 321×101×80 | 0.0714 | 0.015% | 1.03e-01 (1.03e-03) | 0.1061 | 1.73e-01 |
| 641×201×160 | **0.0170** | **0.012%** | 9.97e-02 (4.99e-04) | **0.0541** | 3.50e-01 |

The positive rectangle excess shrinks by 8.7× (interior $\tau > 0$) under 4× grid refinement, and at the worst hotspots on `641×201×160` the promoted 2D `FLShapePeriodNet` errs by `-0.046 bps` (interior $\tau > 0$) and `+0.254 bps` ($\tau = 0$), with `+0.617 bps` at $t = 0$ and `0.654 bps` median (mean `1.031`, max `15.681`) over the `51×31` surface. Two independent controls in `scripts/build_shape_paper_tables.py` (`BaseGridFD` without cubic interpolation in $a$ and the closed-form $k = 9$ Bellman check) both reduce the largest positive rectangle to `< 1e-9 bps` (`< 1e-3 bps` inception shift), attributing these positive cells to Fritsch–Carlson cubic-interpolation overshoot across $a$-kinks rather than a confirmed violation of the contract, while $V_{wa} \le 0$ itself remains unproven.

**Reproducibility.** `FLTORCH_PRESETS["standard"]` in `scripts/run_fltorch_benchmarks.py` now matches all 12 published plain and ratchet seeds with zero configuration differences (verified by `test_standard_presets`). The ratchet and PINO v4 runs keep `w_no_arb=0.0`.

### 12.4 Adaptive Collocation, Held-Out Guard and Golden-Section Refinement

1. **Protected rows.** 10% of the interior and anniversary rows lie in a small box around the inception state and are never replaced.
2. **Pass 1** uses 60% of the step budget on a scrambled-Sobol pool (`reachable_fraction=0.15`). With three passes the split is 50/25/25.
3. **RAD refresh** draws four candidates per interior point and samples with $p_i \propto |e_i| / \overline{|e|} + 1$, where $e_i$ is the $\tau$-weighted residual. Anniversary rows are resampled by their own residual from the old rows plus an equally large fresh set. `opt.resampled()` tells the optimizer that the points have changed.
4. **Guard.** The weights are kept only if they lower the loss on an independent held-out pool, checking every 5 steps and restoring the best iterate with its optimizer state.

**`refine_steps`.** After the `n_gamma = 41` candidate search of Section 2, a golden-section search refines the withdrawal between the two grid neighbours of the winner. The grid winner is replaced only by a strictly better trial, so refinement never lowers the numerical Bellman value. The runs use 6 steps for the plain solvers and PINO v4, and 8 for the ratchet, both in the training targets and in the OOS policy.

### 12.5 Exact Terminal Ansatz

Period $M$ uses the contractual strike $K(a)$ for every put atom, satisfying the terminal payoff identically. In 2D with $\lambda = 0$ the baseline also solves the PDE, so Period $M$ trains for 0 steps. In 4D and 5D, and in 2D with mortality, the terminal condition is still exact while the neural factors $(\sigma_i(\tau, z), r_{\text{eff},i}(\tau, z))$ (and $E(\tau, z)$ in 5D) are fitted.

### 12.6 Results Over Three Training Seeds (`shape_convex` v2)

Primary seed (2026) against Adam and the superseded `rwf_mlp` baseline:

| Dimension | Solver | Inception Price | OOS LB ± SE | Mean PDE RMSE | Max PDE RMSE | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| 2D BS | Adam QVI-PINN (v1) | 1.02115 | 1.02315 ± 0.00146 | 9.71e-04 | 1.47e-03 | 51.2 |
| 2D BS | `rwf_mlp` FP64 LM (superseded, s2026) | 1.02207 | 1.02208 ± 0.00026 | 1.11e-03 | 2.42e-03 | 116.3 |
| 2D BS | `shape_convex` FP64 LM (s2026) | 1.02220 | 1.02242 ± 0.00025 | 1.87e-16 | 1.27e-15 | 58.8 |
| 4D Heston+HW | Adam QVI-PINN (v1) | 1.02368 | 1.02489 ± 0.00111 | 2.35e-03 | 3.20e-03 | 104.3 |
| 4D Heston+HW | `rwf_mlp` FP64 LM (superseded, s2026) | 1.02674 | 1.02645 ± 0.00033 | 1.94e-03 | 2.85e-03 | 143.7 |
| 4D Heston+HW | `shape_convex` FP64 LM (s2026) | 1.02640 | 1.02670 ± 0.00032 | 6.87e-04 | 1.26e-03 | 145.5 |
| 5D Mortality | Adam QVI-PINN (v1) | 1.02367 | 1.02041 ± 0.00114 | 3.27e-03 | 4.65e-03 | 111.2 |
| 5D Mortality | `rwf_mlp` FP64 LM (superseded, s2026) | 1.02458 | 1.02360 ± 0.00032 | 2.36e-03 | 3.13e-03 | 142.1 |
| 5D Mortality | `shape_convex` FP64 LM (s2026) | 1.02405 | 1.02420 ± 0.00030 | 2.03e-03 | 2.73e-03 | 283.1 |

2D error against `FD2DSolver` (161×51×40), in bps:

| Metric (bps) | Adam (v1) | `rwf_mlp` (s2026) | `shape_convex`, s2026 | `shape_convex`, s2027 | `shape_convex`, s2028 | `shape_convex`, 3-seed mean ± std |
|---|---:|---:|---:|---:|---:|---:|
| Inception error | 9.70 | 0.498 | 0.779 | 0.046 | 0.798 | 0.54 ± 0.43 |
| Surface median | 3.29 | 5.795 | 0.681 | 0.560 | 0.874 | 0.70 ± 0.16 |
| Surface mean | 4.98 | 7.370 | 1.056 | 1.675 | 1.297 | — |
| Surface max | 44.08 | 36.147 | 15.683 | 15.470 | 15.831 | — |

All seeds. The last column places each price relative to the seed-2026 standard bracket of Section 6.5 (**9/9 inside**):

| Dimension | Seed | PINN Price | OOS LB ± SE | PINN − OOS (bps) | Mean PDE RMSE | CV Factor | Train (s) | vs standard bracket |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2D BS | 2026 | 1.02220 | 1.02242 ± 0.00025 | -2.2 | 1.87e-16 | 31.93× | 58.8 | inside |
| 2D BS | 2027 | 1.02213 | 1.02229 ± 0.00025 | -1.6 | 1.88e-16 | 30.45× | 52.0 | inside |
| 2D BS | 2028 | 1.02220 | 1.02205 ± 0.00025 | +1.5 | 1.88e-16 | 32.47× | 51.3 | inside |
| **2D BS** | **mean ± std** | **1.02218 ± 0.00004** | **1.02225 ± 0.00019** |  | 1.88e-16 |  |  |  |
| 4D Heston+HW | 2026 | 1.02640 | 1.02670 ± 0.00032 | -3.0 | 6.87e-04 | 12.86× | 145.5 | inside |
| 4D Heston+HW | 2027 | 1.02649 | 1.02664 ± 0.00032 | -1.5 | 7.09e-04 | 12.98× | 145.8 | inside |
| 4D Heston+HW | 2028 | 1.02656 | 1.02678 ± 0.00032 | -2.1 | 6.44e-04 | 13.19× | 145.7 | inside |
| **4D Heston+HW** | **mean ± std** | **1.02649 ± 0.00008** | **1.02671 ± 0.00007** |  | 6.80e-04 |  |  |  |
| 5D Mortality | 2026 | 1.02405 | 1.02420 ± 0.00030 | -1.5 | 2.03e-03 | 12.58× | 283.1 | inside |
| 5D Mortality | 2027 | 1.02426 | 1.02360 ± 0.00030 | +6.6 | 1.55e-03 | 12.33× | 284.7 | inside |
| 5D Mortality | 2028 | 1.02438 | 1.02356 ± 0.00030 | +8.2 | 1.82e-03 | 12.54× | 283.4 | inside |
| **5D Mortality** | **mean ± std** | **1.02423 ± 0.00016** | **1.02379 ± 0.00036** |  | 1.80e-03 |  |  |  |

- **2D accuracy.** The primary inception error is 0.779 bps, and the 3-seed mean is 0.54 ± 0.43 bps. The surface median drops to 0.681 bps (3-seed 0.70 ± 0.16 bps) and the maximum to 15.683 bps (3-seed range 15.470–15.831 bps). The median was 5.795 bps for `rwf_mlp` and 3.29 bps for Adam. The FD reference itself is good to well under 1 bps (Section 3.1).
- **Unified 2D formula.** Retraining with the formula of Section 12.1 took the surface maximum from 27.11 / 38.73 / 15.35 → 15.68 / 15.47 / 15.83 bps over the three seeds, but the inception error from 0.23 ± 0.20 → 0.54 ± 0.43 bps. The 5D tail fix left all stored 5D prices unchanged.
- **Residuals.** Compared with Adam, mean PDE RMSE drops by 100.0% in 2D (`1.87e-16`), 70.7% in 4D (`6.87e-04`) and 38.0% in 5D (`2.03e-03`).
- **Seed spread.** All nine prices lie inside their standard brackets (vs 6/9 for `rwf_mlp`). Policy values vary by only 1.9, 0.7 and 3.6 bps across seeds in 2D, 4D and 5D; price standard deviations are 0.4, 0.8 and 1.6 bps.
- **Standard errors.** LM uses the control variate of Section 6.4 and Adam does not, so the smaller LM standard errors reflect the estimator, not the network.
- **Hedging.** Volatility reduction against the passive fund is 93.6% for the 2D delta hedge and 93.6% for 4D `pinn_dvr`. The 4D figure predates the variance-swap correction of Section 7.2.

### 12.7 Historical Shape-Penalty Pilot (`rwf_mlp`): a Pareto Trade-off

The pilot column of Section 12.3 was trained separately (`results_exp_plain/`) on the superseded `rwf_mlp` architecture to test whether a stronger penalty fixes the shape failures. Both checkpoints were swept with 512 states per slice.

| Checkpoint | Worst Γ | Reduction | Γ violations (of 51,200) | Slices failing 99% (of 118) | PINN − OOS (bps) | Mean PDE RMSE | `ci95_gap_bps` | Pilot price inside |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2D, seed 2026 | -19.82 → -1.16 | 17× | 4,013 → 2,444 | 108 → 80 | -0.1 → +1.9 | 1.11e-03 → 1.52e-03 | 17.2 → 25.9 | Yes |
| 4D, seed 2026 | -4.01 → -0.36 | 11× | 4,001 → 1,970 | 117 → 85 | +2.9 → +21.4 | 1.94e-03 → 2.70e-03 | 17.1 → 25.8 | **No** |
| 5D, seed 2026 | -8.98 → -0.71 | 13× | 4,276 → 3,635 | 116 → 108 | +9.8 → +36.9 | 2.36e-03 → 2.81e-03 | 20.2 → 27.1 | **No** |
| 5D, seed 2028 | -5.10 → -0.31 | 16× | 4,240 → 2,104 | 117 → 97 | -15.6 → +3.4 | 2.14e-03 → 3.28e-03 | — | — |

- **Benefit.** The worst $\Gamma$ violation shrinks 11 to 17 times, and up to 32 of 118 slices are recovered.
- **Cost.** The 2D surface median rises from 5.79 to 14.28 bps, and its maximum from 36.1 to 58.1 bps. The brackets widen by 7 to 9 bps, and the 4D and 5D prices leave them. PDE residuals rise in all four runs.
- **Exception.** 5D seed 2028 moves closer to its policy value, from −15.6 to +3.4 bps.
- **Decision.** Not promoted. The network lacks the capacity to satisfy both objectives, and no pilot passes the gate anyway. A network that is monotone and convex by construction is the natural next step ([RUN_QUEUE.md](../RUN_QUEUE.md)).
- **Widths.** The pilot was judged against widths of `17.5 / 21.1 / 22.1 bps`, computed with the older dual penalty. The table uses the refreshed widths, which share the pilot's penalty.
- **Limits.** The pilot changes several settings and the training code at once, on one or two seeds per dimension. It shows a trade-off, not which setting causes it.

### 12.8 Revision Studies (`results_exp_paper/`)

`scripts/run_paper_revision_experiments.py` answers a five-point review of the methods paper. All runs used one machine (RTX 2080, i7-9700K). Together with the unified formula (Section 12.1) and the 5D tail fix (Section 4), they cover four questions.

**Same-hardware baseline and matched-budget ablation** ([controlled_ablation.json](../results_exp_paper/controlled_ablation.json), seed 2026). `hardware_rwf` repeats the archived penalized `rwf_mlp` configuration:

| Run | Params ($k<M$) | Rows | `w_no_arb` | Price | OOS LB ± SE | PINN − OOS (bps) | Mean PDE RMSE | Slices failing 99% / strict (of 118) | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2D BS, `hardware_rwf` | 5,090 | 9,728 | 0.05 | 1.02261 | 1.02159 ± 0.00024 | +10.2 | 1.32e-03 | 101 / 108 | 109.4 |
| 4D Heston+HW, `hardware_rwf` | 5,186 | 9,728 | 0.05 | 1.02811 | 1.02592 ± 0.00034 | +21.9 | 2.65e-03 | 110 / 118 | 145.9 |
| 5D Mortality, `hardware_rwf` | 5,234 | 9,728 | 0.05 | 1.02469 | 1.02274 ± 0.00033 | +19.6 | 2.58e-03 | 114 / 118 | 149.9 |

The 4D arms share `n_pde = n_term = 2,048`, 70 / 35 steps and `reachable_fraction=0.15`. The penalty adds 3,072 rows. `s` is the number of strikes and `a` the number of knots:

| 4D arm | Params ($k<M$) | Rows | `w_no_arb` | Price | OOS LB ± SE | PINN − OOS (bps) | Mean PDE RMSE | Slices failing 99% / strict (of 118) | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rwf_47x3_nopen` | 4,984 | 5,120 | 0 | 1.02639 | 1.02612 ± 0.00032 | +2.7 | 2.62e-03 | 118 / 118 | 68.9 |
| `rwf_48x3_nopen` | 5,186 | 5,120 | 0 | 1.02757 | 1.02637 ± 0.00032 | +12.0 | 2.26e-03 | 118 / 118 | 73.5 |
| `rwf_48x3_pen005` | 5,186 | 8,192 | 0.05 | 1.02619 | 1.02590 ± 0.00033 | +2.8 | 2.82e-03 | 118 / 118 | 97.1 |
| `shape_s8_a10` | 4,979 | 5,120 | 0 | 1.02640 | 1.02670 ± 0.00032 | -3.0 | 6.87e-04 | 0 / 0 | 144.0 |
| `shape_s4_a10` | 3,263 | 5,120 | 0 | 1.02581 | 1.02661 ± 0.00032 | -8.0 | 1.49e-03 | 0 / 0 | 135.5 |
| `shape_s12_a10` | 6,695 | 5,120 | 0 | 1.02639 | 1.02672 ± 0.00032 | -3.3 | 6.51e-04 | 0 / 0 | 144.9 |
| `shape_s8_a6` | 3,791 | 5,120 | 0 | 1.02640 | 1.02644 ± 0.00032 | -0.4 | 7.27e-04 | 0 / 0 | 135.6 |
| `shape_s8_a14` | 6,167 | 5,120 | 0 | 1.02667 | 1.02664 ± 0.00032 | +0.3 | 6.99e-04 | 0 / 0 | 143.4 |

- **Matched pair.** `rwf_47x3_nopen` and `shape_s8_a10` have 4,984 and 4,979 parameters, 5,120 rows and the Cholesky solver. The shape network has a 3.8× lower residual and a 5.9 bps higher policy value, and it removes all violations. It takes 144.0 s against 68.9 s.
- **Basis.** With four strikes the residual doubles and the price leaves its own screening bracket. The other four arms agree closely.
- **Reruns.** The archived `rwf_mlp` prices are not reproduced exactly by the same configuration and seed (2D: 1.02261 against 1.02207), which fits the large seed spread of that architecture.

**Refined dual brackets** ([shape_dual_refinement.json](../results_exp_paper/shape_dual_refinement.json)). The bound is computed on the `shape_convex` checkpoints, not on `rwf_mlp` as in Section 6.5. The final grid is 101×51 if the change to 161×81 plus 1.96 SE is below 0.5 bps, and 161×81 otherwise. Only 5D passed at 101×51.

| Change in dual UB (bps, paired) | 65×31 − 51×21 | 101×51 − 65×31 | 161×81 − 101×51 | 201×101 − 161×81 | 48 − 24 substeps (unpaired) |
|---|---:|---:|---:|---:|---:|
| 2D BS | -3.59 ± 0.41 | -1.61 ± 0.31 | -0.31 ± 0.15 | -0.01 ± 0.07 | +2.52 ± 1.77 |
| 4D Heston+HW | -2.43 ± 0.43 | -0.91 ± 0.39 | -0.17 ± 0.24 | -0.01 ± 0.09 | +2.76 ± 3.22 |
| 5D Mortality | -1.77 ± 0.34 | -0.47 ± 0.45 | +0.07 ± 0.11 | +0.05 ± 0.07 | +2.66 ± 4.07 |

The final brackets, with the two regimes below added:

| Case | Dual grid | LB / outer UB paths | OOS LB ± SE | Dual UB ± SE | `[lb_95, ub_95]` | `mean_gap_bps` ± SE | `ci95_gap_bps` | Seeds inside |
|---|---:|---:|---:|---:|---|---:|---:|:---:|
| 2D BS | 161×81 | 600,000 / 512 | 1.022150 ± 0.000080 | 1.022223 ± 0.000043 | `[1.02199, 1.02231]` | +0.72 ± 0.90 | **3.12** | 5/5 |
| 4D Heston+HW | 161×81 | 600,000 / 512 | 1.026572 ± 0.000102 | 1.026901 ± 0.000091 | `[1.02637, 1.02708]` | +3.30 ± 1.37 | **7.08** | 4/5 |
| 5D Mortality | 101×51 | 600,000 / 512 | 1.023866 ± 0.000096 | 1.024475 ± 0.000091 | `[1.02368, 1.02465]` | +6.09 ± 1.32 | **9.75** | 5/5 |
| 4D regime A | 101×51 | 60,000 / 256 | 1.066609 ± 0.000410 | 1.067017 ± 0.000140 | `[1.06581, 1.06729]` | +4.08 ± 4.33 | **14.85** | 3/3 |
| 4D regime B | 101×51 | 60,000 / 256 | 1.020153 ± 0.000253 | 1.019988 ± 0.000108 | `[1.01966, 1.02020]` | -1.65 ± 2.75 | **5.43** | 3/3 |

The last grid step changes the bound by 0.01 to 0.05 bps in absolute value, within sampling noise. The substep effect is not resolved. The brackets remain sampling-only, as explained in Section 6.5.

**Five training seeds, 2026–2030** ([robustness_seeds5.json](../results_exp_paper/robustness_seeds5.json)):

| Dimension | Price, mean ± std | OOS LB, mean ± std | Mean PDE RMSE | Shape audit | Inside standard | Inside refined |
|---|---:|---:|---:|:---:|:---:|:---:|
| 2D BS | 1.02217 ± 0.00004 | 1.02215 ± 0.00020 | 1.87e-16 | 5/5 | 5/5 | 5/5 |
| 4D Heston+HW | 1.02645 ± 0.00011 | 1.02668 ± 0.00015 | 7.06e-04 | 5/5 | 5/5 | 4/5 |
| 5D Mortality | 1.02407 ± 0.00025 | 1.02382 ± 0.00026 | 1.89e-03 | 5/5 | 5/5 | 5/5 |

In total 15/15 pass the 118-slice shape audit, 15/15 lie inside the standard brackets and 14/15 inside the refined ones. The exception is 4D seed 2030, 0.9 bps below the refined lower end.

**Two further 4D regimes** ([robustness_regimes4d.json](../results_exp_paper/robustness_regimes4d.json)). Regime A has high volatility and steep skew ($v_0 = \theta_v = 0.0625$, $\xi = 0.32$, $\rho_{Sv} = -0.85$). Regime B has a high fee and penalty with low rates ($\alpha = 3\%$, $\kappa = 20\%$, $r_0 = \theta_r = 1.2\%$, $\sigma_r = 0.9\%$). For three seeds the OOS column is mean ± std over seeds, for one seed it is the value ± SE.

| Regime | Model | Price | OOS LB | Mean PDE RMSE | Slices failing 99% / strict (of 118) | Gain over static policy (bps) |
|---|---|---:|---:|---:|---:|---:|
| A | `shape_convex`, 3 seeds | 1.06668 ± 0.00023 | 1.06674 ± 0.00022 | 9.24e-04 | 0 / 0 | +205.88 (s2026) |
| A | `rwf_mlp` 48×3, seed 2026 | 1.06608 | 1.06546 ± 0.00040 | 2.95e-03 | 112 / 118 | +194.43 |
| B | `shape_convex`, 3 seeds | 1.01999 ± 0.00011 | 1.01999 ± 0.00024 | 8.27e-04 | 0 / 0 | +0.02 (s2026) |
| B | `rwf_mlp` 48×3, seed 2026 | 1.01915 | 1.02013 ± 0.00025 | 2.59e-03 | 114 / 118 | -0.17 |

All three shape prices lie inside the bracket in each regime. In regime B early withdrawal or surrender adds nothing measurable to the static policy, so it tests pricing and shape but not the control.

---

## 13. Parametric Pricing Operators: FiLM-PINO v3 and `FLParametricPINO` v4

### 13.1 FiLM-PINO v3: Krylov-CG Polish of v2 (`pino.py`)

FiLM-PINO v3 runs the complete v2 schedule of Section 8 (Adam, Sobol, RAD, EMA) and then polishes each period with `fltorch` LM on a fresh Sobol pool. Its residual blocks are scaled so that the LM objective equals the Adam loss on that pool.

Each period network has 286,561 trainable parameters, so a dense normal matrix is impractical. Conjugate gradients solve the damped system from products with $J$ and $J^\top$ on 17,920 rows, with 10 steps, `lm_solver="cg"` and `lm_scaling="marquardt"`. The network runs in `float32` and the linear solve in `float64`. The held-out guard accepted 9 of 10 periods.

### 13.2 v4: A Small FP64 Network per Period (`pino_v4.py`)

`FLParametricPINO` replaces Adam and FiLM with direct LM on a small network that takes all ten physical coordinates $(\tau, w, a, v, r, \alpha, g, \kappa, x_0, \rho_{Sv})$ as inputs. Each period has its own `56 × 3` `rwf_mlp` with `silu` in `float64`. The PDE residual comes from one forward-operator pass, as in Section 11.

| Setting (standard preset) | Value |
|---|---|
| Parameters per period, $p$ | 7,226 (v3: 286,561) |
| Rows for $k < M$ | 6,144 interior + 5,120 anniversary + 4 × 384 boundary = 12,800 |
| Ratio `rows / p` | 1.77 |
| Product `rows * p` | 92.5 million, under the direct-solve limit of $10^8$ |
| Steps, fresh / warm-started periods | 65 / 35, over three collocation passes |
| `scaling`, `w_no_arb`, `refine_steps` | `"identity"`, 0.0, 6 |

**Overdetermined against underdetermined.** With `rows > p` the least-squares problem cannot simply be interpolated, and the `p × p` Cholesky factorization is exact and affordable. An earlier `72 × 4` configuration had $p = 16{,}922$ but only 2,816 rows. Woodbury solved it cheaply, but such a network can fit its pool almost exactly without improving between the points. It lost to `56 × 3` in development. That comparison is not stored in the JSON files.

### 13.3 Baseline: `"linear"` Against `"hw_gompertz"` (`pino_baselines.py`)

With `baseline_mode="linear"`, $V_{\text{base},k} = s_k e^{-\alpha\tau} w$ for $k < M$, and Period $M$ adds the Black–Scholes put. The stored source is just $\lambda (V_{\text{base}} - w)$.

`HWGompertzPutBaseline` is a richer control variate for all periods. It prices a put on discounted wealth, struck at the present value of the remaining guaranteed withdrawals:

$$B_k = \tilde w\, \Phi(d_1) + \mathrm{PV}_k\, \Phi(-d_2), \quad \tilde w = s_k e^{-\alpha\tau} w, \quad \mathrm{PV}_k = \sum_{j} c_j\, P_{\text{HW}}\, S_{\text{Gompertz}}, \quad \Sigma^2 = v\,\big(\tau + c_{\text{rem}} (M-k)\Delta t\big),$$

with $d_{1,2} = \ln(\tilde w / \mathrm{PV}_k)/\Sigma \pm \Sigma/2$, $c_{\text{rem}} = 0.35$ and withdrawals smoothed by a softplus with $\beta = 40$.

- **As an approximation of the value it is much better.** On the five-period 2D test in `test_pino_baselines.py`, the RMS distance to the FD solution falls from 0.2023 (linear) to 0.0168, a factor of **12.04**. This is a value error in the Black–Scholes limit, not a PDE residual. The test asserts only a factor of 2.
- **As a baseline for the ten-period 10D fit it lost to `"linear"`.** Its wealth gamma is proportional to $\varphi(d_1)/(\tilde w \Sigma)$, which is sharply peaked at $\tilde w \approx \mathrm{PV}_k$. `baseline_pde_source` applies the full operator, including cross-derivatives, to that peak. The network must then cancel a localized source along a surface that moves with all ten inputs, using a fixed number of rows. The linear source is smooth everywhere.

The second result comes from development runs that are not stored in the JSON files. A logged ablation with a larger row budget is listed in [RUN_QUEUE.md](../RUN_QUEUE.md).

### 13.4 On-Policy Trajectory Polish (`pino_policy_polish.py`)

After the fit, `polish_pino_on_policy_trajectories` simulates 4,096 paths under the current policy, with Latin-hypercube contract parameters. Half of the paths start at the contract's inception state and half at random $(w, a)$. It then repeats the backward LM sweep on mixed pools: 65% of interior and anniversary rows are visited states and 35% are global Sobol points. Anniversary targets are recomputed as Bellman defects against the already polished next period. Acceptance uses independent validation paths.

All **10 of 10** periods were accepted in **80.5 s**. The held-out mixed loss fell by a factor of 1.7 to 4.1 per period. The gain is in the Bellman defect: anniversary RMSE fell in all nine periods that have one, while interior PDE RMSE rose slightly in seven of ten.

### 13.5 Results on 60 Unseen Contracts

All three versions are scored on the same 60 Latin-hypercube contracts against the same LSM references: 25,000 regression paths and 40,000 OOS paths per contract, with the control variate of Section 6.4. An earlier 20-contract version of this comparison was too small and is superseded. The LSM value is a lower bound, so a positive error mixes network error with LSM suboptimality.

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

- **v4 against v2.** The improvement of 5.8 ± 2.5 bps has a nominal two-sided `p ≈ 0.023`. Three pairs of versions are compared, so the Bonferroni level is 0.05/3 ≈ 0.0167. **The difference fails that test** and should be called suggestive.
- **v4 against v3** is −1.6 ± 3.1 bps with 30/60 wins: no evidence of a difference. v3 has a smaller bias but twice the spread, and it prices 16 contracts more than 2 SE below an LSM lower bound.
- **All versions share one training seed,** so the standard errors cover contracts, not retraining.
- **Mean PDE RMSE of 2.49e-03** was measured before the polish. It is not comparable with v2 and v3, which use other pools.

**Decomposition against the policy's own value.** Let `v4_own_OOS` be the OOS value of the policy implied by v4. It beats LSM on 60/60 contracts, by 25.0 bps on average, so most of v4's +28.1 bps bias against LSM is LSM suboptimality. What remains is the inconsistency between v4's price and v4's policy:

| `v4 vs v4_own_OOS` | Value |
|---|---:|
| Mean (bps) | +3.1 |
| Mean absolute error (bps) | 11.3 |
| RMSE (bps) | 13.7 |
| More than 2 SE below | 15 / 60 |
| Below after Bonferroni (\|z\| > 3.34) | 9 / 60 |
| Worst contract | #56, -31.9 bps |

A price below the value of its own policy is a pricing error by definition, because the true price is at least that high.

**Common-reference ranking.** Measured against `v4_own_OOS`, the order is v4, v2, v3:

| Rank | Model | Mean (bps) | MAE (bps) | RMSE (bps) | > 2 SE below | Bonferroni below | Worst (bps) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | v4 | +3.1 | 11.3 | 13.7 | 15/60 | 9/60 | #56: -31.9 |
| 2 | v2 | +6.1 | 18.6 | 22.1 | 17/60 | 13/60 | #26: -36.9 |
| 3 | v3 | -15.1 | 26.1 | 35.3 | 35/60 | 29/60 | #26: -116.2 |

The reference is the tightest lower bound available for all 60 contracts, but it is produced by v4 and therefore favors it.

### 13.6 Aligned v4 Certificates for All 60 Contracts (`pino_certificate.py`)

`FixedParamPINOAdapter` binds one parameter vector to the operator, so that Sections 6.4 and 6.5 apply unchanged. The earlier three certificates belonged to a different evaluation set. Now every certificate uses the same contract, checkpoint and policy as Section 13.5, and stores the checkpoint hash. Each uses 100,000 primal paths and 64 outer dual paths. "Certificate" is the name used in the code; the object is a sampling-only bracket.

| Quantity | Value |
|---|---:|
| Contracts certified | **60 / 60** |
| Mean UB − LB (bps) | +19.1 |
| Mean 95% gap (bps) | **30.4** |
| Widest 95% gap (bps) | 61.2 |
| PINO price inside | 39 / 60 (65%) |
| PINO price below / above | 17 / 4 |

A well-calibrated price would lie inside nearly always. At 65% v4 does not, mostly because it prices too low. At least one contract (#17) has an upper estimate `7.1 bps` *below* its lower estimate, within 1.7 standard errors, which shows how little 64 outer paths resolve for a single contract. The intervals are pointwise and say nothing about the other contracts in the parameter box. All 60 rows are in [results/tables/fltorch_summary.md](../results/tables/fltorch_summary.md).

---

## 14. 4D High-Water-Mark Ratchet GMWB & Pro-Rata GLWB QVI (`FLRatchetQVIPINN`, `fl_ratchet_pinn.py`)

`FLRatchetQVIPINN` solves the products of Section 10.1 in 2D Black–Scholes and 4D Heston + Hull–White, with optional Gompertz mortality. The 4D ratchet GMWB has been trained with three seeds. The 4D GLWB has not been trained (Section 14.5).

### 14.1 Anniversary Operator

At each interior anniversary $t_k < T$ the benefit base steps up **before** the withdrawal decision:

$$a_{\text{eff}} = \min\!\big(\max(a, w),\, a_{\text{cap}}\big), \qquad a_{\text{cap}} = 2.$$

There is no step-up at $T$. The post-withdrawal state is $w^+ = (w - \gamma)^+$, and the benefit base follows the product:

$$a^+ = \begin{cases} (a_{\text{eff}} - \gamma)^+ & \text{GMWB}, \\[4pt] a_{\text{eff}} & \text{GLWB, } \gamma \le G(a_{\text{eff}}), \\[4pt] a_{\text{eff}}\, \dfrac{(w - \gamma)^+}{\max\!\big(w - G(a_{\text{eff}}),\, 10^{-12}\big)} & \text{GLWB, } \gamma > G(a_{\text{eff}}), \end{cases} \qquad G(a) = g\, a\, \Delta t \ \text{(GLWB)}.$$

GLWB withdrawals up to $G(a_{\text{eff}})$ stay payable at $w = 0$. Its surrender value is $w - \kappa \max(w - \min(G(a_{\text{eff}}), w), 0)$. Against `FD2DRatchetSolver`, the audit found median rule differences of at most 0.1 bps in all four product modes. A few isolated differences, up to 24 bps (ratchet) and 71 bps (ratchet GLWB), were not traced.

### 14.2 Depleted Accounts: an Exact Recursion

At $w = 0$ the account stays at zero, pays no death benefit and never raises the ratchet. The contract is then a stream of guaranteed withdrawals, and its value $Z_k(\tau, a, r)$ is piecewise linear and concave in $a$ ([Theorem 5](theory_derivations.md#theorem-5-exact-depleted-account-recursion-and-slope-merging)):

$$Z(a, r) = \sum_{j \ge 0} s_j(r)\, \min\!\big(G, (a - jG)^+\big), \qquad s_0 \ge s_1 \ge \dots$$

- **At an anniversary** the optimal withdrawal is a sup-convolution of two concave functions with kinks on the same lattice. Its slopes are the slopes $(1, 1-\kappa, 1-\kappa, \dots)$ of the cash flow and those of the continuation, merged in descending order.
- **Between anniversaries** discounting is a positive linear operator and preserves the order. In 4D the Gaussian short rate is integrated analytically over each substep.

`DepletedGMWBDP` stores the 20 slopes needed for $a_{\text{cap}} = 2$ and $G = 0.10$. It enters in four places: as the target of the $w = 0$ block, as 512 structural rows on the kinks of the anniversary condition, in the continuation value whenever a withdrawal empties the account, and in the reported price and policy at $w = 0$. It is exact for the simulated discrete-time model up to the interpolation of the rate grid. GLWB is not covered, because there the base does not deplete.

### 14.3 Domain, Boundary Conditions and Training

- **Domain.** With a ratchet the box is $a \in [0, a_{\text{cap}}]$ and $w \in [0, \max(w_{\max}, a_{\text{cap}} + 2)]$. Sampling is denser around $w \approx a$, $w \approx a_{\text{cap}}$, the net guarantee and low wealth.
- **No $a = 0$ condition for $k < M$ under a ratchet.** The condition of Section 4 assumes that $a = 0$ is absorbing. A ratchet lifts $a = 0$ to $\min(w, a_{\text{cap}})$ at the next anniversary, so that condition would be wrong. It is imposed only without a ratchet, or in Period $M$, where no step-up remains.
- **Training.** `48 × 3` `rwf_mlp` with `silu`, `scaling="identity"`, `w_no_arb=0.0`, `refine_steps=8`, `n_pde=3584`, `n_term=4096`, `n_bc=512`, `w_term=10`, `w_w0=1`, a 10% inception share and three collocation passes. Fresh periods get 48 steps and warm-started ones 24.
- **Objective normalization.** Blocks are not divided by $\sqrt{n_b}$, because `fltorch` already averages each block. An early version did both (audit finding C2).

### 14.4 Three-Seed Results

**Frozen counterfactual.** The *old* networks were re-evaluated on 300,000 paired paths per seed with only the exact depleted value switched on or off ([frozen_counterfactual_300k.json](../results_exp_ratchet/frozen_counterfactual_300k.json)):

| Seed | OOS, network at $w=0$ | OOS, exact depleted value | Paired lift ± SE (bps) | PINN − OOS (bps) |
|---:|---:|---:|---:|---:|
| 2026 | 1.122728 | 1.127264 | **+45.35 ± 0.33** | +128.4 → +83.1 |
| 2027 | 1.123797 | 1.127690 | **+38.93 ± 0.42** | +39.6 → +0.7 |
| 2028 | 1.123934 | 1.128065 | **+41.31 ± 0.59** | +89.9 → +48.6 |

Nothing was retrained, so the whole lift comes from better decisions near and at depletion. It exceeds the 29.7 bps by which the old policy trailed the 2D FD policy. The checkpoint paths in that file now hold the retrained networks; the metrics of the old ones are kept in `results_exp_ratchet/old_ratchet4d_backup.json`.

**Before and after retraining** (300,000 OOS paths per seed):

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

**Per seed,** with a dual bracket for every seed (128 outer paths, sampling error only):

| Seed | 2D error vs FD (bps) | PINN | Own-policy LB ± SE | 2D-FD-policy LB ± SE | Dual UB ± SE | `[lb_95, ub_95]` | `mean_gap_bps` | `ci95_gap_bps` | Inside | Option value bracket (bps) |
|---:|---:|---:|---:|---:|---:|---|---:|---:|:---:|---:|
| 2026 | 14.3 | 1.13156 | 1.12782 ± 0.00023 | 1.12665 ± 0.00023 | 1.13218 ± 0.00084 | `[1.12737, 1.13382]` | +43.6 | **64.5** | Yes | `[+1020.4, +1099.9]` |
| 2027 | 6.7 | 1.12905 | 1.12735 ± 0.00023 | 1.12603 ± 0.00023 | 1.13092 ± 0.00060 | `[1.12690, 1.13210]` | +35.7 | **52.0** | Yes | `[+1016.5, +1084.4]` |
| 2028 | 10.6 | 1.13150 | 1.12774 ± 0.00023 | 1.12643 ± 0.00023 | 1.13192 ± 0.00070 | `[1.12729, 1.13329]` | +41.8 | **60.0** | Yes | `[+1014.7, +1095.4]` |

- **Policy.** The learned 4D policy now beats the 2D FD policy on 3/3 seeds, by 12.7 bps on average. The FD policy ignores $v$ and $r$, so an adequate 4D policy should beat it.
- **Price.** All three PINN prices are inside their brackets. They still exceed the own-policy value by 30.7 ± 11.8 bps. The gap shrank by 54.0 bps, of which 40.2 bps is a better policy and 13.8 bps a lower price. Quote the bracket.
- **Option value.** By [Theorem 8](theory_derivations.md#theorem-8-ratchet-dominance-and-option-value-bounds) only $[L_R - U_P,\, U_R - L_P]$ brackets the option value. At the 95% limits the three seeds give [+1020.4, +1099.9], [+1016.5, +1084.4], [+1014.7, +1095.4] bps, so their hull is `[+1014.7, +1099.9] bps`. Bonferroni coverage is at least 90% per seed. The lower-minus-lower difference of `+1036.2 ± 1.7 bps` (std over seeds) is an estimate only. The 2D FD value is `+1033.0 bps`.
- **Dominance violations remain.** The ratchet contract is worth at least as much as the plain one in every state. Over a 61 × 4 × 3 × 3 grid in $(w, a, v, r)$ the networks violate this at **93 / 48 / 127 of 2,196 points**, with worst values of **−33.5 / −38.8 / −69.6 bps**. The 61-point slice at $a = 1$ shows only 1 / 0 / 4 violations and is not representative.
- **The plain comparison model** (4D with mortality) is outside its own bracket on seed 2028, by 2.2 bps.
- **Discretization.** Refining the state grid lowers the ratchet's dual estimate by 8.5 ± 1.8 bps, the largest grid effect of the four models (Section 6.5).

### 14.5 4D Pro-Rata GLWB Status

The GLWB operator, network, trainer, OOS evaluator and dual estimate are implemented and pass smoke tests. **No fully trained 4D GLWB price exists**, and none should be quoted. The 2D FD solver gives a reference of 1.43953 for the 10-year GLWB with $g = 0.10$ and no ratchet.

---

## 15. Heston + Hull–White 1F Market Calibration (`market_calibrator.py`, `yield_curve_hw.py`)

### 15.1 Heston Calls

The characteristic function uses the "little trap" form of Albrecher et al. (2007), which decays with $e^{-dT}$ and avoids branch-cut jumps. With $\beta = \kappa_v - i\rho_{Sv}\xi u$ and $d = \sqrt{\beta^2 + \xi^2(u^2 + iu)}$, $\operatorname{Re} d \ge 0$:

$$\tilde g = \frac{\beta - d}{\beta + d}, \qquad \phi_0(u) = \exp\!\left\{ \frac{\kappa_v\theta_v}{\xi^2}\!\left[(\beta - d)T - 2\ln\frac{1 - \tilde g e^{-dT}}{1 - \tilde g}\right] + \frac{\beta - d}{\xi^2}\, \frac{1 - e^{-dT}}{1 - \tilde g e^{-dT}}\, v_0 \right\}.$$

The code evaluates rationalized versions of these terms to avoid cancellation as $\xi \to 0$. Calls follow the single integral of Lewis (2001), with $k = \ln(S/K) + (y_T - q)T$ and $y_T$ the zero yield to $T$:

$$C = S e^{-qT} - \frac{\sqrt{SK}\, e^{-(y_T + q)T/2}}{\pi} \int_0^\infty \operatorname{Re}\!\left[e^{iuk}\, \phi\big(u - \tfrac{i}{2}\big)\right] \frac{du}{u^2 + \tfrac14}.$$

The calibrator uses 128 Gauss–Legendre nodes mapped by $u = 8(1 + x)/(1 - x)$. For pure Heston this agrees with adaptive quadrature to `1.3e-12` (audit).

### 15.2 Hybrid H1-HW Rate Variance (C4)

The rate variance that the audit found missing is now included. Under the $T$-forward measure it adds a deterministic term to the total log-variance of the stock:

$$D(T) = \underbrace{\sigma_r^2 \int_0^T B(t,T)^2 dt}_{\text{bond volatility}} + \underbrace{2 \rho_{Sr} \sigma_r \int_0^T \mathbb{E}\big[\sqrt{v_t}\big]\, B(t,T)\, dt}_{\text{equity–rate covariance}}, \qquad \phi(u) = \phi_0(u)\, e^{-\frac12 (u^2 + iu) D(T)}.$$

The first integral is in closed form. $\mathbb{E}[\sqrt{v_t}]$ is computed from the exact Laplace transform of the CIR process. Replacing $\sqrt{v_t}$ by its mean is the H1-HW approximation. `hybrid_rate_variance=True` is the default.

**Monte Carlo parity over five regimes.** The formula is compared with a full Heston + HW1F simulation (60,000 antithetic paths, 24 substeps per year) for 5 parameter regimes and 35 quotes each (5 maturities × 7 strikes). Earlier versions compared one regime at one strike. Both formulas and both simulations now use **one zero yield per regime and maturity**, so a difference cannot come from mismatched discounting. The uplift is the implied-vol increase caused by stochastic rates, and its MC value uses a $\sigma_r = 0$ twin on the same random numbers. Values are in bps of implied vol:

| Regime (35 quotes each) | Hybrid − MC RMSE | Hybrid − MC max | Pure Heston − MC RMSE | Mean MC SE | Uplift RMSE | Uplift outside 2 SE | Simulation-error RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 7.7 | 13.3 | 31.9 | 7.7 | 3.6 | 19/35 | 7.3 |
| high vol-of-vol | 23.2 | 58.3 | 42.4 | 7.4 | 6.1 | 28/35 | 24.1 |
| slow variance reversion | 16.6 | 44.9 | 37.0 | 9.4 | 5.7 | 22/35 | 16.1 |
| high rate volatility | 9.9 | 21.7 | 98.5 | 7.9 | 7.5 | 19/35 | 8.1 |
| negative equity-rate correlation | 6.3 | 15.4 | 31.5 | 7.8 | 3.4 | 25/35 | 6.2 |

- **Against pure Heston** the hybrid formula is much closer to the simulation in every regime: RMSE 6.3–23.2 against 31.5–98.5 bps.
- **Against sampling error** it is not perfect. The uplift differs from the simulated uplift by more than 2 SE on 19 to 28 of 35 quotes, with an RMSE of 3.4 to 7.5 bps. This is the error of replacing $\sqrt{v_t}$ by its mean, plus time-stepping error.
- **The last column** compares the $\sigma_r = 0$ twin with the pure Heston formula, which it should reproduce. In the high vol-of-vol and slow-reversion regimes the simulation's own Euler error is as large as the total mismatch, so those rows say little about the formula.

### 15.3 Rates and Two-Stage Fit

The rate model used here is $dr = \kappa_r(\theta_r - r)\,dt + \sigma_r\, dZ^r$ with **constant** $\theta_r$, that is, Vasicek. With $\Delta = T - t$ and $B = (1 - e^{-\kappa_r \Delta})/\kappa_r$:

$$P(t,T) = \exp\!\left\{\Big(\theta_r - \frac{\sigma_r^2}{2\kappa_r^2}\Big)(B - \Delta) - \frac{\sigma_r^2 B^2}{4\kappa_r} - B r_t\right\}.$$

A caplet on $[T_1, T_2]$ with accrual $\delta$ and strike $K_c$ equals $(1 + \delta K_c)$ zero-coupon bond puts struck at $X = 1/(1 + \delta K_c)$:

$$\mathrm{ZBP} = X P(0,T_1) N(\sigma_p - h) - P(0,T_2) N(-h), \quad \sigma_p = \sigma_r \sqrt{\frac{1 - e^{-2\kappa_r T_1}}{2\kappa_r}}\, B(T_1, T_2), \quad h = \frac{1}{\sigma_p}\ln\frac{P(0,T_2)}{P(0,T_1) X} + \frac{\sigma_p}{2}.$$

Stage 1 fits $(\kappa_r, \theta_r, \sigma_r)$, and $r_0$ if it is not fixed, to bond and caplet prices. Stage 2 fits $(v_0, \kappa_v, \theta_v, \xi, \rho_{Sv})$ to implied volatilities, using the Stage 1 yields and $D(T)$. $\rho_{Sr}$ and $\rho_{vr}$ are supplied, not calibrated, and $\rho_{Sv}$ is bounded so that the correlation matrix stays positive definite.

The showcase fits 5 maturities × 7 strikes with 2 bps of Gaussian noise on the implied volatilities, plus 8 noise-free bonds and 5 noise-free caplets, in 2.01 s. The IV RMSE is **1.653 bps** (maximum 3.629 bps). The largest relative parameter error is 0.39%, for $\xi$. The fitted Feller ratio is 1.792 and the smallest correlation eigenvalue is 0.270.

### 15.4 Standalone Curve Demonstrator: Brigo–Mercurio `TimeDependentHW1F`

**Scope.** This class shows an initial-curve fit. No PDE solver, hedge or risk figure in this repository uses it.

`ZeroCurve` interpolates $-\ln P^{\text{mkt}}(0,T)$ with a cubic spline. `TimeDependentHW1F` writes $r_t = x_t + \varphi(t)$, where $x$ is a zero-mean OU process started at 0 and

$$\varphi(t) = f^{\text{mkt}}(0,t) + \tfrac12 \sigma_r^2 B(0,t)^2,$$

so that $P(0,T) = P^{\text{mkt}}(0,T)$ for every $(\kappa_r, \sigma_r)$. With the curve fixed, $\kappa_r$ and $\sigma_r$ are fitted to caplets.

- **Curve.** The maximum discount-factor error on 12 synthetic zero rates is 0.0, within the `1e-13` tolerance. This holds by construction and checks only the implementation.
- **Caplets.** For 18 quotes with 0.1 bps of notional noise, the RMSE is 0.0694 bps against the quotes and 0.0036 bps against the noise-free prices. The fit gives $\kappa_r = 0.11986$ (true 0.12) and $\sigma_r = 0.01100$ (true 0.011).
- **Projection to the 4D solvers.** The PDE and simulation code still needs a constant $\theta_r$. `to_hhw_params` matches the curve at one horizon. At 10 years this gives $\theta_r = 4.1574\%$ with zero error at that horizon, but errors of up to **57.5 bps** in the zero rate at other maturities. At 5 years it gives 5.4959%, so the projection depends strongly on the horizon.

### 15.5 Limitations

- **Every fit is a round trip.** The same formula generates and fits the quotes. The RMSE measures noise and identifiability, not model error. No real market data has been fitted.
- **The 4D and 5D solvers are still Vasicek.** The time-dependent curve is used for rates and for hybrid option pricing (`heston_tdhw_iv_surface`), not in the QVI.
- **The parity check covers five parameter sets, all with $\rho_{vr} = 0$.** H1-HW omits a drift term when $\rho_{vr} \ne 0$.

---

## 16. Polarization Cross-Greeks & SR 26-2 Diagnostics (`higher_greeks.py`)

### 16.1 Hessian Entries by Polarization

Suitable constant matrices make the operator of Section 11 return single Hessian entries:

$$A = 2 e_i e_i^\top \;\Rightarrow\; Lf = \partial_{ii} f, \qquad A = e_i e_j^\top + e_j e_i^\top \;\Rightarrow\; Lf = \partial_{ij} f.$$

The second matrix is indefinite. That is allowed here because $L$ is used only as an algebraic contraction. Each entry costs one forward pass, and the results are derivatives of the *network* without bump error. That does not make them accurate Greeks of the *contract*, as the checks below show. At $w = a = 1$, $t = 0.5$, in normalized units:

| Dimension | `value` | `delta` | `gamma` | `cross_wa` | `vega_v` | `vanna` | `volga` | `rho` | `cross_wr` | `cross_vr` | `mort_sens` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2D BS | 1.0238 | 0.5512 | 0.9820 | -0.9791 | — | — | — | — | — | — | — |
| 4D Heston+HW | 1.0280 | 0.5810 | 0.8899 | -0.8961 | 0.2138 | -0.1509 | -0.2754 | -0.7053 | 0.9814 | 0.2495 | — |
| 5D Mortality | 1.0255 | 0.5943 | 0.8963 | -0.9150 | 0.2185 | -0.1619 | -0.2128 | -0.6502 | 0.8941 | 0.2010 | -0.0886 |

### 16.2 SR 26-2 Validator

**Guidance.** [SR 26-2, *Revised Guidance on Model Risk Management*](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) was issued on April 17, 2026 and superseded SR 11-7 (2011). Function names and JSON keys keep `sr11_7`. Both letters address banking organizations. The gates below are this project's own choices. The sweep is outcomes-analysis evidence, not a regulatory validation.

**Design.** `validate_sr11_7_multi_period` evaluates every contract period at $\tau/\Delta t \in \{0.05, 0.25, 0.5, 0.75, 0.95\}$, once over the trimmed state box and once over the depleted corner $w \in [0.01, 0.3]$, $a \in [0.01, 0.25]$. That gives 100 slices. At the 9 interior anniversaries, where the value has kinks, one-sided secants are checked in both regions, which adds 18. Each slice uses 4,096 scrambled-Sobol states.

- **Shape gate:** at most 1% of the states in *every* slice may have $\Delta$, $\Gamma$ or $V_a$ below $-10^{-3}$.
- **PDE gate:** the RMS residual of every time slice must be at most $5 \times 10^{-3}$.

| Model | Checkpoint | Δ violations (worst) | Γ violations (worst) | $V_a$ violations (worst) | Max PDE RMS | Slices failing 99% | PDE gate | Shape gate |
|---|---|---:|---:|---:|---:|---:|:---:|:---:|
| 2D | `fl_pinn_2d.pt` | 0 (-2.22e-13) | 0 (1.76e-20) | 0 (5.37e-18) | 8.91e-16 | 0/118 | Pass | **PASS** |
| 2D | `fl_pinn_2d_s2027.pt` | 0 (-2.22e-13) | 0 (1.76e-20) | 0 (-0.00e+00) | 8.91e-16 | 0/118 | Pass | **PASS** |
| 2D | `fl_pinn_2d_s2028.pt` | 0 (-2.22e-13) | 0 (1.76e-20) | 0 (5.37e-18) | 8.91e-16 | 0/118 | Pass | **PASS** |
| 4D | `fl_pinn_4d.pt` | 0 (-2.22e-13) | 0 (2.91e-19) | 0 (1.09e-16) | 1.33e-03 | 0/118 | Pass | **PASS** |
| 4D | `fl_pinn_4d_s2027.pt` | 0 (-2.22e-13) | 0 (2.91e-19) | 0 (1.09e-16) | 1.41e-03 | 0/118 | Pass | **PASS** |
| 4D | `fl_pinn_4d_s2028.pt` | 0 (-2.22e-13) | 0 (2.91e-19) | 0 (1.09e-16) | 1.08e-03 | 0/118 | Pass | **PASS** |
| 5D | `fl_pinn_5d.pt` | 0 (-3.33e-13) | 0 (3.00e-19) | 0 (1.12e-16) | 2.99e-03 | 0/118 | Pass | **PASS** |
| 5D | `fl_pinn_5d_s2027.pt` | 0 (-2.22e-13) | 0 (2.99e-19) | 0 (1.12e-16) | 3.34e-03 | 0/118 | Pass | **PASS** |
| 5D | `fl_pinn_5d_s2028.pt` | 0 (-2.22e-13) | 0 (2.99e-19) | 0 (1.12e-16) | 3.77e-03 | 0/118 | Pass | **PASS** |

All nine promoted `shape_convex` checkpoints **pass both the PDE gate** (largest RMS 3.77e-03) **and the shape gate strictly** (0/118 failing slices, 0 violations of Δ, Γ or $V_a$).

- **Historical comparison.** The superseded `rwf_mlp` checkpoints (`results_exp_shape_v2/old_v3_modules_backup.json`) passed the PDE gate (RMS up to 3.49e-03) but failed the shape gate in 107 to 118 of 118 slices, with extreme Γ values down to −24.1 in the depleted corner near anniversaries (and −19.8 at 512 states per slice).
- **They are not an operator bug.** The 2D FD solution passed at the 2D points of the original audit. No equivalent reference exists for 4D or 5D.

**Single-slice check.** The older `validate_model_pde_sr11_7` looks only at 512 points at $t = 0.5$ and requires every point to pass. It now passes strictly in all three dimensions for the seed-2026 `shape_convex` checkpoints:

| Dimension | RMS Residual | Max Abs Residual | Δ violations / minimum | Γ violations / minimum | $V_a$ violations / minimum | Basic bounds |
|---|---:|---:|---:|---:|---:|:---:|
| 2D BS | 1.338e-17 | 4.857e-17 | 0 / 1.15e-14 | 0 / 4.07e-19 | 0 / 1.72e-07 | **PASS** |
| 4D Heston+HW | 4.109e-04 | 1.579e-03 | 0 / 1.98e-14 | 0 / 3.46e-19 | 0 / 1.97e-04 | **PASS** |
| 5D Mortality | 8.962e-04 | 3.847e-03 | 0 / 6.84e-03 | 0 / 3.52e-19 | 0 / 5.08e-05 | **PASS** |

---

## 17. IFRS 17 Measurement & CSM Release (`ifrs17.py`)

### 17.1 Measurement

For policy $i$ with notional $N_i$:

1. **Best estimate liability:** $\mathrm{BEL}_i = N_i V_i$. This is the full contract value, *including* the account value.
2. **Risk adjustment:** a quantile of a scenario distribution $L_s$ of the portfolio liability,
   $$\mathrm{RA}_{\text{VaR}} = \max\!\big(0,\, Q_{0.75}(L - \bar L)\big), \qquad \mathrm{RA}_{\text{CoC}} = c \cdot \max\!\big(0,\, Q_{0.995}(L - \bar L)\big) \sum_{t=0}^{H-1} \frac{\mathrm{CU}_t}{\mathrm{CU}_0}\, \mathrm{DF}_{t+1}, \quad c = 0.06.$$
   The selected RA is allocated to policies by nonnegative tail-contribution weights, so that $\sum_i \mathrm{RA}_i = \mathrm{RA}$.
3. **Grouping:** policies are grouped by `(age_edges × g_edges)`. For each group $j$:
   $$\mathrm{CSM}_j = \max(0, \mathrm{Prem}_j - \mathrm{BEL}_j - \mathrm{RA}_j), \qquad \mathrm{Loss}_j = \max(0, \mathrm{BEL}_j + \mathrm{RA}_j - \mathrm{Prem}_j).$$
   Profitable and onerous groups are never offset.

**What drives the scenarios.** IFRS 17 paragraphs 37 and B86–B92 define the RA as compensation for *non-financial* risk. The headline therefore uses `ra_risk_type="non_financial"`: the market stays at its base state, the Gompertz hazard gets a lognormal multiplier with mean one and volatility 15%, and a lognormal share of the contracts (mean 3%, volatility 50%) surrenders at once. These sizes are illustrative and not calibrated to experience data. `"market_proxy"` uses the market shocks of Section 9.1. It was the headline earlier and is now reported only as an illustration.

The identity $\mathrm{BEL} + \mathrm{RA} + \mathrm{CSM} - \mathrm{Loss} = \mathrm{Premium}$ **holds by construction**, because $\max(0,x) - \max(0,-x) = x$. The reported relative error of 0 checks the bookkeeping only.

### 17.2 CSM Release per Group

Each profitable group $j$ releases its **own** CSM over $H = 10$ years on its own survival-weighted coverage units. Groups are no longer pooled:

$$\mathrm{CU}_{j,t} = \sum_{i \in j} A_{0,i}\, S_i(t), \qquad \mathrm{Release}_{j,t} = \mathrm{CSM}_{j,t}^{\text{pre}} \cdot \frac{\mathrm{CU}_{j,t}}{\sum_{u=t}^{H} \mathrm{CU}_{j,u}}, \qquad \mathrm{CSM}_{j,H}^{\text{closing}} = 0.$$

The portfolio schedule is the sum over groups. The largest relative reconciliation error is 2.6e-16.

### 17.3 Showcase With `pino_4d_v4.pt`

Both books have 1,000 policies, 500 scenarios and `ra_method="var"`. The premium is `w0 * notional` plus any front-end load, and no policy fell outside the cohort edges.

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

- **New business** has $w_0 = a_0 = 1$, fees of 2.5% to 3.0%, $g$ from 5% to 10% and penalties from 10% to 18%. Its fee margin before load and RA is 3,516.19, against a non-financial RA of 110.08. **It is therefore profitable even at a `$0` load,** with a CSM of 3,406.11 and 6/6 profitable groups. The earlier statement that it needed the 5% load rested on the market proxy.
- **In-force CSM release** starts at 401.73 in year 1 and ends at 364.59 in year 10. New business runs from 877.95 to 795.48. Both close at 0.

**Limitations.**

- **The RA is small because the shocks are mild** and only two risks are included. Expense risk is not modelled. The comparison with the market proxy shows how much the choice of basis matters.
- **Eligibility for the Variable Fee Approach is not assessed.** Accretion and release follow the general measurement model, with no interest accretion by default and no subsequent remeasurement.
- **Acquisition costs are missing,** so the new-business CSM is before commission. Both portfolios are synthetic.
- **Model error matters.** PINO v4's mean absolute error against its own policy value is 11.3 bps, or roughly 3% of the in-force CSM if it did not average out.

---

## 18. Architecture & Solver Ablation (`fltorch_ablation.py`)

The ablation fits the final-period 2D PDE directly, without the put baseline, for 25 LM steps from one seed. Errors are measured against `FD2DSolver` at $\tau = \Delta t$.

| Run | Architecture | Solver | Parameters | ms/step | Final loss | Median error (bps) | Max error (bps) |
|---|---|---|---:|---:|---:|---:|---:|
| `rwf_mlp` | RWF MLP | auto | 2,370 | 42.5 | 2.59e-05 | 9.68 | 186.4 |
| `mlp` | MLP | auto | 2,273 | 36.7 | 3.34e-05 | 10.55 | 195.6 |
| `lm_exact` | MLP (smaller) | exact | 521 | 26.6 | 7.83e-05 | 21.41 | 284.2 |
| `modified_mlp` = `lm_auto` = `lm_woodbury` | Modified MLP | auto / Woodbury | 2,529 | 54.9 / 54.1 / 54.4 | 1.88e-04 | 33.98 | 370.5 |
| `lm_geodesic` | Modified MLP | auto + geodesic | 2,529 | 93.8 | 2.39e-04 | 40.03 | 424.8 |
| `lm_cg_nystrom` | Modified MLP | CG + Nyström | 2,529 | 184.6 | 4.11e-04 | 45.08 | 548.9 |
| `lm_cg_kfac` | Modified MLP | CG + K-FAC | 2,529 | 238.1 | 5.10e-04 | 83.94 | 646.3 |
| `lm_ntk_balance` | Modified MLP | auto + NTK | 2,529 | 61.4 | 1.53e-03 | 177.09 | 1,106.1 |
| `fourier_mlp` | Fourier MLP | auto | 3,201 | 37.6 | 1.13e-05 | 977.82 | 15,125.7 |

How far this can be read:

- **One seed, 25 steps, final period only.** Small differences, such as `rwf_mlp` against `mlp`, are not significant evidence.
- **Three rows are one result.** `modified_mlp`, `lm_auto` and `lm_woodbury` have identical losses and errors, because `auto` selects Woodbury here. They are merged above and do not count as independent confirmation.
- **`lm_exact` changes the network as well as the solver** (521 parameters), so it is not a clean solver comparison.
- **`fourier_mlp` overfits.** It has the lowest training loss and by far the worst error, which is why the production solvers select on held-out loss.
- **Production uses `rwf_mlp`,** the architecture that ranked first here. Its lead over `mlp` is under 1 bps in the median, so the choice matters little.
- **CG is slower at this size.** It pays off only for networks such as FiLM-PINO v3, where a dense solve is impractical.

---

## 19. Inverse Pricing & Surrender Free Boundary (`fair_fee_surface.py`, `free_boundary.py`)

### 19.1 Newton–IFT Fair-Fee Frontier

`solve_fair_fee_newton` solves $V(\alpha^*; p) = 1$ with Newton steps that fall back to bisection when they leave the bracket. The implicit function theorem then gives the local sensitivities without another solve:

$$\frac{d\alpha^*}{dp} = -\frac{\partial V / \partial p}{\partial V / \partial \alpha}, \qquad p \in \{g, \kappa, x_0, \rho_{Sv}\}.$$

If the trained fee range does not bracket the target, the closer endpoint is returned as unconverged. Nothing is extrapolated.

With `pino_4d_v4.pt`, $\kappa = 0.10$ and $\rho_{Sv} = -0.7$, **12 of 12** roots converged in at most **5** interior iterations (tolerance `1e-9`).

| Fair Fee (bp) | $x_0 = 60$ | $x_0 = 65$ | $x_0 = 70$ | $d\alpha^*/dg$ at $x_0 = 65$ | $d\alpha^*/d\kappa$ at $x_0 = 65$ |
|---|---:|---:|---:|---:|---:|
| $g = 6\%$ | 193.72 | 193.81 | 191.66 | 0.0394 | -0.0772 |
| $g = 8\%$ | 202.96 | 202.88 | 200.21 | 0.0537 | -0.0947 |
| $g = 10\%$ | 217.22 | 216.76 | 212.44 | 0.0888 | -0.1579 |
| $g = 12\%$ | 239.21 | 238.57 | 232.84 | 0.1284 | -0.1731 |

**Independent check.** Convergence refers to the network's root only. Each root is therefore repriced with 50,000 Monte Carlo paths under the PINO's own policy. With $\varepsilon$ the simulated value minus the network value, [Theorem 15](theory_derivations.md#theorem-15-local-inverse-price-perturbation) says that adding $\varepsilon$ to the fitted price moves the fair fee by $\Delta\alpha^* = -\varepsilon / V_\alpha$ to first order:

| $g$ | $x_0$ | Fee (bp) | MC value ± SE | `eps` (bps) | $\Delta\alpha^*$ ± SE (bp) |
|---:|---:|---:|---:|---:|---:|
| 6% | 60 | 193.72 | 0.99827 ± 0.00032 | -17.3 | -3.84 ± 0.71 |
| 6% | 65 | 193.81 | 0.99868 ± 0.00031 | -13.2 | -2.90 ± 0.69 |
| 6% | 70 | 191.66 | 0.99880 ± 0.00031 | -12.0 | -2.67 ± 0.69 |
| 8% | 60 | 202.96 | 0.99929 ± 0.00030 | -7.1 | -1.96 ± 0.84 |
| 8% | 65 | 202.88 | 0.99910 ± 0.00030 | -9.0 | -2.42 ± 0.81 |
| 8% | 70 | 200.21 | 0.99984 ± 0.00030 | -1.6 | -0.40 ± 0.74 |
| 10% | 60 | 217.22 | 0.99923 ± 0.00029 | -7.7 | -3.07 ± 1.15 |
| 10% | 65 | 216.76 | 0.99932 ± 0.00029 | -6.8 | -2.73 ± 1.14 |
| 10% | 70 | 212.44 | 1.00006 ± 0.00028 | +0.6 | +0.23 ± 1.01 |
| 12% | 60 | 239.21 | 0.99904 ± 0.00028 | -9.6 | -4.78 ± 1.39 |
| 12% | 65 | 238.57 | 0.99884 ± 0.00027 | -11.6 | -5.87 ± 1.39 |
| 12% | 70 | 232.84 | 1.00007 ± 0.00027 | +0.7 | +0.36 ± 1.38 |

- **Largest price error:** $|\varepsilon| = $ **17.3 bps**, at $g = 6\%$, $x_0 = 60$.
- **Largest implied fee error:** $|\Delta\alpha^*| = $ **5.87 bp**, at $g = 12\%$, $x_0 = 65$, where the price is less sensitive to the fee.
- **Direction.** The simulated value is a lower bound, so the corrected fees tend to be too low. Ten of 12 corrections are negative.
- **Sensitivities.** Implicit-function derivatives agree with central differences of re-solved roots to a relative 1.0e-04. This checks the calculus on the fitted surface, not the surface.

### 19.2 Surrender Boundary

`extract_surrender_boundary` scans wealth on $[0.05, 4]$ and bisects to the first point $w^*$ where surrender beats the best withdrawal, with $\gamma$ refined locally. For large wealth, surrender pays only if the remaining fees cost more than the penalty:

$$1 - e^{-\alpha (T - t_k)} > \kappa.$$

| Anniversary | Remaining fee drag | Penalty | Boundary in the 4D QVI-PINN |
|---:|---:|---:|---|
| $k = 1$ | 12.6% | 10% | Found at all 9 $(v, r)$ points |
| $k = 5$ | 7.2% | 10% | None found, as expected |

| $w^*$ at $k=1$, $a=1$ | $r = 0.01$ | $r = 0.03$ | $r = 0.05$ |
|---|---:|---:|---:|
| $v = 0.02$ | 2.1598 | 2.0988 | 2.0425 |
| $v = 0.04$ | 2.1780 | 2.1163 | 2.0535 |
| $v = 0.08$ | 2.2178 | 2.1549 | 2.0918 |

In the base state ($k = 1$, $a = 1$, $v = 0.04$, $r = 0.03$), $w^* = $ **2.1163**. The local slopes are $\partial w^*/\partial v = $ +0.905 and $\partial w^*/\partial r = $ -3.111: higher variance delays surrender and higher rates bring it forward. Over the grid $w^*$ ranges from 2.0425 to 2.2178. The slopes are finite differences on a 3 × 3 grid. At other bases the boundary is 0.8304 at a = 0.25, 1.4108 at a = 0.5, 1.8416 at a = 0.75. These values come from the current seed-2026 checkpoint and moved when it was retrained. No independent 4D reference for the boundary exists.

---

## 20. Review History & Verification Status

**v3 audit.** [docs/v3_audit_report.md](v3_audit_report.md) is a historical record and is not updated. Its six findings:

| Finding | Resolution | What remains |
|---|---|---|
| **C1** 4D ratchet price biased high | Exact depleted-account recursion and retraining on three seeds (Section 14) | Price inside all three brackets, but still +30.7 bps above its own policy. Dominance violations |
| **C2** Ratchet LM objective | Extra $1/\sqrt{n_b}$ removed (Section 14.3) | — |
| **C3** PINO v3 claimed as an improvement | Compared on 60 contracts (Section 13.5) | v3 is indistinguishable from v2. v4 vs v2 fails Bonferroni |
| **C4** Missing stochastic-rate variance | $D(T)$ added and checked in five regimes (Section 15.2) | H1-HW approximation error, constant $\theta_r$ in the PDE solvers, synthetic data only |
| **C5** IFRS 17 premium and cohort edges | Premium `w0 * notional`, covering edges, new-business cohort (Section 17) | Synthetic portfolios, no acquisition costs |
| **C6** Violations hidden by the residual ranking | 118-slice sweep over nine `shape_convex` checkpoints (Section 16.2) | **9/9 PASS** (`0/118` failing slices, `0` violations) |

**Later review (Phase 1 and 2).** A hostile review of v4 raised 14 major findings. The code fixes with a visible effect on results are:

| Fix | Effect |
|---|---|
| Forward 1-year run aged policies twice | Hazard was 8.87% too high (Section 9.2) |
| Variance swap centered on the Euler drift instead of $E[Y^+]$ | Removed a spurious positive drift (Section 7.2) |
| Gamma hedge charged only the equity leg | Ranking reversed at 10 bps (Section 7.5) |
| IFRS 17 RA used market risk, CSM released as one pool | RA fell from 3,860.46 to 90.69 in force (Section 17) |
| Default dual method had changed under `run_upgrades.py` | The script now passes `method="nested_mc"` explicitly, so the v2 table stays reproducible |
| Clamped coordinates kept a nonzero Greek outside the training box | Greeks are zero in clamped coordinates |
| PINO certificates belonged to an older contract set | 60/60 recomputed (Section 13.6) |

**Tests.** The last full CUDA run reported 436 of 436 tests passing in 170.6 s. This is a console result and is not stored in the JSON files. The tests check operators, identities, limits and small fits. They say nothing about the accuracy of the trained checkpoints.

**Documentation.** `python scripts/verify_docs_consistency.py` checks the numbers in this document, the README and the run queue against the metrics files.

---

## 21. Known Modeling Caveats & Remaining Deferred Scope

1. **What the brackets cover.** Monte Carlo sampling error only. Time stepping, state-grid interpolation and the finite action set are not included and have no known sign (Section 6.5).
2. **Seeds.** The plain solvers have five seeds (three in `results/`, two more in `results_exp_paper/`) and the ratchet three. All 15 plain prices lie inside the standard brackets and 14 inside the refined ones (Section 12.8). The ablation arms and PINO v4 have one training seed.
3. **Shape & submodularity.** All nine plain `shape_convex` checkpoints pass the SR 26-2 shape gate strictly (`0/118` failing slices), at the cost of assuming submodularity $V_{wa} \le 0$ and 1D convex underlying wealth (see the kill-test in Section 12.3).
4. **Ratchet.** The price is biased high and the surface violates dominance over the plain contract at up to 127 of 2,196 grid points.
5. **PINO.** 21 of 60 prices lie outside their brackets, and 15 lie more than 2 SE below the value of v4's own policy.
6. **Reproducibility.** `FLTORCH_PRESETS["standard"]` matches all 12 published plain and ratchet seeds with zero configuration differences (`test_standard_presets`).
7. **Results that predate a fix.** The v1/v2 `dvr` hedging tables and the 4D hedging block in `fltorch_metrics.json` were not re-run after the variance-swap correction. The v2 forward BOF is superseded.
8. **Calibration.** No real market data has been fitted. `TimeDependentHW1F` is a standalone demonstrator, and the PDE solvers use a constant $\theta_r$.
9. **Hedging.** The straddle is synthetic and all cost ratios are illustrative.
10. **Product scope.** Still open are full 4D GLWB training, 5D stochastic mortality for the ratchet or GLWB, and a ratchet or GLWB PINO.

Open runs and next steps are listed in [RUN_QUEUE.md](../RUN_QUEUE.md).

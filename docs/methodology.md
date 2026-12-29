# PinnSurance — Mathematical & Algorithmic Methodology

This document gives the complete mathematical formulation and numerical design implemented in `src/pinnsurance/`. Every symbol, sign convention, boundary condition, and hyperparameter matches the codebase verbatim.

---

## 1. State Normalization & Unified Specification (`specs.py`)

All solvers (`FD2DSolver`, `FD2DRatchetSolver`, `ControlRandomizedLSM`, `NestedMCPricer`, `BackwardQVIPINN`, `FLBackwardQVIPINN`, `FLRatchetQVIPINN`, `GMWBPINO`, `FLParametricPINO`, `dual_bounds`, and the dynamic hedging engines) import their definitions from `pinnsurance.specs` to guarantee exact cross-solver consistency.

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

### 3.1 2D Black–Scholes & Exact Finite-Difference Reference (`FD2DSolver`)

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

When fund wealth dominates the guarantee ($w \gg a$), the policyholder holds to avoid the surrender penalty unless accumulated fee drag exceeds $\kappa$. Backward recursion yields the exact large-wealth slopes (`asymptotic_slopes`):

$$s_M = 1, \qquad s_k = \max\!\big(s_{k+1} e^{-\alpha \Delta t},\; 1 - \kappa\big), \qquad k = M-1, \dots, 1.$$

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
- **Linear Tail Extension ($w > w_{\max}$):** At inference, inputs are clamped to $[w_{\min}, w_{\max}]$ and extended smoothly above $w_{\max}$ by $V(w) = V(w_{\max}) + s_k e^{-\alpha\tau}(w - w_{\max})$, with exact $\Delta = s_k e^{-\alpha\tau}$ and $\Gamma = 0$.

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

## 6. Control-Randomized LSM, Nested MC & Certified Primal–Dual Bounds (`lsm.py`, `nested_mc.py`, `dual_bounds.py`)

### 6.1 Control-Randomized LSM (`ControlRandomizedLSM`)

Standard forward-pass Longstaff–Schwartz fails for GMWB contracts because optimal withdrawals endogenously reshape the reachable $(W_t, A_t)$ distribution across anniversaries. Instead, `ControlRandomizedLSM` decouples exploration from control:

1. **Randomized State Sampling:** At each backward period $k = M, \dots, 1$, $(w, a)$ is drawn across core (`50%` on $[0, 2.2] \times [0, 1]$), tail (`25%` on $[0, w_{\max}] \times [0, 1]$), and boundary strata (`10%` at $w=0$, `10%` at $a=0$, `5%` at $a=1$). Exogenous factors $(v, r, \mu)$ mix forward-simulated marginals with broad uniform exploration (`35%` at $t_0$, `20%` later).
2. **Paired Antithetic One-Period Targets:** Each state advances one period via `simulate_one_period(..., double_antithetic=True)` (exact log-Euler for $W$, exact Ornstein–Uhlenbeck for Hull–White $r$, Lord et al. full-truncation Euler for CIR $v$ and $\mu$). One-step targets are averaged across antithetic pairs.
3. **Basis & Ridge Solve:** Continuation values $C_k(w, a, z) = \Phi(w, a, z)^\top \beta_k$ use an explicit conditioned polynomial + kink + smooth-ridge basis:
   - **2D (26 features):** degree $\le 3$ polynomials in $(w, a)$, kinks $(a-w)^+, (w-a)^+, (a-G)^+$, smooth ATM ridges $\sqrt{(a-w)^2 + c}$ ($c \in \{0.04, 0.25\}$), exponential moneyness decays, and wealth knots $(w - c)^+$ ($c \in \{0.5, 1.0, 1.5, 2.0\}$).
   - **4D (+12 = 38 features):** scaled $v, r$ quadratics and interactions with $w, a$, ATM ridge, and ITM kink.
   - **5D (+7 = 45 features):** scaled $\mu$ quadratic and cross-interactions with $w, a, v, r$, and ITM kink.
   Normal equations $(X^\top X + \lambda_{\text{ridge}} I_0) \beta = X^\top y$ are solved in `float64` with unpenalized intercept (`ridge_alpha = 1e-4`), plus linear slope extrapolation above $w_{\text{cap}} = \min(3.5, w_{\max} - 0.25)$.

**Regression Price vs Out-of-Sample Lower Bound:** Backward value-iteration regression prices (`price_at_inception_regression`) exhibit a known **upward Jensen bias** because $\mathbb{E}[\max_\gamma \hat{Q}(\gamma)] \ge \max_\gamma \mathbb{E}[\hat{Q}(\gamma)]$ compounds across $M - 1$ anniversaries (e.g., `+76.43 bps` vs exact FD in Stage 1). Evaluating any fixed policy (`FD`, `PINN`, `LSM`, or `Static`) on fresh independent forward paths (`evaluate_policy_oos`) eliminates this bias and yields a **valid, unbiased Monte Carlo lower bound** $L_0$ with $\mathbb{E}[L_0] \le V_0^*$.

### 6.2 GPU-Batched Nested MC (`NestedMCPricer`)

`NestedMCPricer.price_outer_scenarios` tiles `outer_batch_size` (default `100` in Solvency II) outer scenarios against `inner_paths` (`1,000` antithetic paths) using shared Common Random Numbers (CRN) shocks across outer scenarios. `compute_bump_greeks` evaluates CRN central-difference sensitivities ($\Delta w = 0.02$, $\Delta v = 0.005$, $\Delta r = 0.002$) for smooth validation of 4D PINN autodiff Greeks.

### 6.3 Brown–Smith–Sun (2010) Information-Relaxation Dual Upper Bound (`dual_bounds.py`)

While `evaluate_policy_oos` certifies a statistical lower bound on the true optimal price $V_0^*$, high-dimensional problems (4D, 5D) have no finite-difference oracle. We obtain a **provably valid statistical upper bound** $\mathbb{E}[U_0] \ge V_0^*$ via the information-relaxation duality framework of Brown, Smith & Sun (2010).

Along an outer market trajectory $\omega = (\xi_1, \dots, \xi_M)$ with period-$k$ return factor $R_k(\omega)$, discount-survival factor $D_k(\omega)$, unit death-benefit PV $u_k^{\text{death}}(\omega)$, and exogenous factor state $z_k(\omega)$, let $\widehat{V}(t_k^-, w, a, z)$ be any approximate pre-anniversary value surface (`FD2DSolver`, `BackwardQVIPINN`, or `GMWBPINO`, with exact `terminal_payoff` at $k = M$). This section describes the nested-MC penalty (`method="nested_mc"`), which was used for the Adam results. The v4 runs use the Itô penalty of Section 6.5 in the same dynamic program. Define the one-step **dual martingale penalty** for period $k \in \{1, \dots, M\}$:

$$p_k(w, a; \omega) = \Big[ w\, u_k^{\text{death}}(\omega) + D_k(\omega)\, \widehat{V}\big(t_k^-, w R_k(\omega), a, z_k(\omega)\big) \Big] - \frac{1}{n_{\text{inner}}} \sum_{m=1}^{n_{\text{inner}}} \Big[ w\, u_k^{\text{death},(m)} + D_k^{(m)}\, \widehat{V}\big(t_k^-, w R_k^{(m)}, a, z_k^{(m)}\big) \Big],$$

where $\{(R_k^{(m)}, D_k^{(m)}, u_k^{\text{death},(m)}, z_k^{(m)})\}_{m=1}^{n_{\text{inner}}}$ are $n_{\text{inner}}$ transitions from $z_{k-1}(\omega)$ drawn strictly independently of $\xi_k(\omega)$ using disjoint RNG seeds.

**Exact Zero-Conditional-Mean Property for Finite $n_{\text{inner}}$:**
To suppress nested-MC variance on convex GMWB payoffs without introducing bias, `_draw_stratified_bridge_shocks` stratifies the period-sum equity Brownian increment $Z_{\text{tot}} = S^{-1/2} \sum_{s=1}^S z_{s, 0}$ across $n_{\text{inner}}$ equal-probability quantile strata (antithetically paired via $(U_j, 1 - U_j)$ when $n_{\text{inner}}$ is even) and projects substep shocks via the exact Brownian bridge:

$$z_{s, 0} = \eta_s - \frac{1}{S}\sum_{j=1}^S \eta_j + \frac{Z_{\text{tot}}}{\sqrt{S}}, \qquad \eta_s \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$

Because the marginal mixture law over the $n_{\text{inner}}$ inner branches is **identically** $\mathcal{N}(0, I_{S \cdot d})$, we have

$$\mathbb{E}\!\left[p_k(w, a; \omega) \,\middle|\, \mathcal{F}_{k-1}\right] \equiv 0 \qquad \forall\, (w, a), \; \forall\, n_{\text{inner}} \ge 1.$$

**Pathwise Penalized Backward Dynamic Program:**
On each outer trajectory $\omega$, we solve the penalized perfect-information DP backward over a smoothly stretched $\sinh$ wealth grid (`n_w = 51` on $[0, \max(5, w_{\max})]$) and uniform benefit-base grid (`n_a = 21` on $[0, 1]$) in `float64`:
1. Initialize $U_M^-(w, a; \omega) = V(T^-, w, a)$ (exact terminal payoff, eliminating terminal kink interpolation error).
2. For $k = M, \dots, 2$:
   $$U_{k-1}^+(w, a; \omega) = w\, u_k^{\text{death}}(\omega) + D_k(\omega)\, U_k^-\big(w R_k(\omega), a; \omega\big) - p_k(w, a; \omega),$$
   interpolated along $w$ via shape-preserving Fritsch–Carlson PCHIP with exact linear tail slope $s_k$ above $w_{\text{grid,max}}$, then apply the exact vectorized anniversary impulse operator $U_{k-1}^- = \mathcal{M} U_{k-1}^+$ (`n_gamma = 41` kink-aligned candidates, exhausted-contract zeroing, surrender guard).
3. At $k = 1$, evaluate $p_1(w_0, a_0; \omega)$ directly at the exact inception point $(w_0, a_0)$ to obtain
   $$U_0(\omega) = w_0\, u_1^{\text{death}}(\omega) + D_1(\omega)\, U_1^-\big(w_0 R_1(\omega), a_0; \omega\big) - p_1(w_0, a_0; \omega).$$

By weak duality (Jensen's inequality for exchanging $\mathbb{E}$ and $\sup$ over adapted policies), $\mathbb{E}[U_0] \ge V_0^*$, and when $\widehat{V} = V^*$, $p_k$ cancels pathwise randomness identically so $U_0(\omega) \to V_0^*$ with zero variance. Pairing independent OOS lower bound $(L_0, \mathrm{SE}_L)$ and dual upper bound $(U_0, \mathrm{SE}_U)$ yields a 95% confidence interval for sampling error (`summarize_primal_dual_gap`):

$$\mathrm{CI}_{95} = \big[\, L_0 - 1.96\,\mathrm{SE}_L,\;\; U_0 + 1.96\,\mathrm{SE}_U \,\big], \qquad \text{Point Gap} = 10^4 (U_0 - L_0)\ \text{bps}, \qquad \mathrm{SE}_{\text{gap}} = 10^4 \sqrt{\mathrm{SE}_L^2 + \mathrm{SE}_U^2}.$$

### 6.4 Cross-Fitted Martingale Control Variates (`evaluate_policy_oos`, `evaluate_ratchet_policy_oos_cv`)

With `control_variate=True`, the OOS estimator subtracts zero-mean exposures to the discounted gross index return. For each path,

$$C_q = \sum_{k=1}^{M} \mathbf{1}_{\text{alive}}\, D_{k-1}\, x_{q,k-1} \left(\frac{S_k}{S_{k-1}}\, e^{-\int_{t_{k-1}}^{t_k} r\,du} - 1\right), \qquad x = \big(w,\ (w-a)^+\big)\ \text{after the decision at } t_{k-1}.$$

$D_{k-1}$ is the past discount-survival factor. The ratchet version adds a third exposure, $(w - a_{\text{cap}})^+$. All exposures are known at $t_{k-1}$, and the discounted log-Euler return has conditional mean one, so $\mathbb{E}[C_q] = 0$ exactly for the simulated process.

Antithetic pairs are averaged first and then split into two folds. The regression coefficients for one fold are fitted on the other, $\hat Y_i = Y_i - \hat\beta_{-f(i)}^\top C_i$. The coefficients are thus independent of the paths they are applied to, and the correction adds no bias. The reported standard error is asymptotic, because the folds share estimated coefficients.

| Run | Paths | Raw SE | CV SE | Variance reduction |
|---|---:|---:|---:|---:|
| 2D LM | 60,000 | 0.00141 | 0.00025 | **31.4×** |
| 4D LM | 60,000 | 0.00116 | 0.00032 | **12.8×** |
| 5D LM | 60,000 | 0.00110 | 0.00031 | **12.9×** |
| 4D ratchet, own policy, seeds 2026 / 2027 / 2028 | 300,000 each | 0.00047 / 0.00048 / 0.00048 | 0.00023 / 0.00023 / 0.00023 | 4.34× / 4.49× / 4.36× |
| 4D ratchet, 2D-FD policy, same seeds | 300,000 each | 0.00048 / 0.00048 / 0.00048 | 0.00023 / 0.00023 / 0.00023 | 4.40× / 4.40× / 4.44× |
| 4D plain with mortality, same seeds | 300,000 each | 0.00048 / 0.00049 / 0.00047 | 0.00014 / 0.00014 / 0.00013 | 12.6× / 13.0× / 12.3× |

The controls hedge only equity risk. They work best in 2D, where that is the only risk, and least well for the ratchet, whose step-ups make the payoff more nonlinear.

### 6.5 Itô Martingale Dual Upper Bounds (`dual_bounds.py`, `ratchet_dual.py`)

For any model that supplies Greeks, the default penalty is now a discrete stochastic integral, `method="ito"` with `n_inner=0`. It needs no nested simulation. With $h$ the substep, left-endpoint Greeks, and $d_{j+1} = d_j e^{-(r_j + \lambda_j) h}$, the increment is

$$\begin{aligned}
\Delta p_j ={}& d_{j+1} e^{(r_j - \alpha) h}\, w_j \Delta_j\, m_1 + \tfrac12\, d_{j+1} e^{2(r_j - \alpha) h}\, w_j^2\, \Gamma_j\, m_2 + \tfrac12\, d_j \big(1 - e^{-\lambda_j h}\big) e^{-\alpha h} w_j\, m_1 \\
&+ d_{j+1} \Big( V_v\, \xi \sqrt{v_j}\, \Delta Z^v_j + V_r\, \sigma_r\, s_{\text{OU}}\, \Delta Z^r_j + V_\mu\, \sigma_\mu \sqrt{\mu_j}\, \Delta Z^\mu_j \Big),
\end{aligned}$$

$$m_1 = e^{\sqrt{v_j}\, \Delta Z^S_j - \frac12 v_j h} - 1, \qquad m_2 = m_1^2 - \big(e^{v_j h} - 1\big), \qquad s_{\text{OU}} = \sqrt{\frac{1 - e^{-2\kappa_r h}}{2 \kappa_r h}}.$$

- $m_1$ is the exact log-Euler equity innovation, and $m_2$ is its centred square, a Milstein-type Gamma term. $s_{\text{OU}}$ gives the rate shock its exact Ornstein–Uhlenbeck variance. The third term covers the death benefit.
- Every multiplier has conditional mean zero for **any** step size, and every Greek is known at the left endpoint. The penalty therefore has exactly zero conditional mean for the simulated process, however inaccurate the Greeks are. Bad Greeks only widen the bound.

**Ratchet and GLWB.** `compute_ratchet_dual_upper_bound` uses the same penalty. It grids only the post-decision continuation, with PCHIP in $w$ and linear interpolation in $a$, and applies the anniversary operator, including the step-up, at each path's realized wealth. There is no step-up at maturity.

| | OOS lower bound ± SE | Dual upper bound ± SE | Point gap (bps) | 95% interval width (bps) | Model price | PINN inside |
|---|---:|---:|---:|---:|---:|:---:|
| 2D | 1.02216 ± 0.00025 | 1.02299 ± 0.00009 | 8.3 | **15.1** | 1.02205 | Yes |
| 4D | 1.02642 ± 0.00032 | 1.02750 ± 0.00019 | 10.8 | **20.8** | 1.02577 | **No** |
| 5D | 1.02386 ± 0.00031 | 1.02485 ± 0.00022 | 9.9 | **20.1** | 1.02129 | **No** |
| 4D ratchet, seed 2026 | 1.12306 ± 0.00023 | 1.13302 ± 0.00100 | 99.6 | **123.7** | 1.13557 | **No** |

The plain runs use 256 outer paths and the ratchet 128. The earlier Adam and nested-MC intervals were 28.1, 86.2 and 109.1 bps wide. The improvement comes from the tighter estimators on both sides and is not evidence of a better network.

- **The 4D price** misses the lower end of its interval by only 0.2 bps.
- **The 5D price** lies 19.7 bps below its interval, so it is too low.
- **The ratchet price** lies above its interval (Section 14.3).

Three PINO v4 contracts are certified in Section 13.6.

**What "certified" means here.** The intervals cover Monte Carlo sampling error only. The bounds hold for the time-discretized model, and the pathwise dynamic program still approximates the state and action spaces by grids. Those errors are not one-sided and are not included. A finite set of candidate withdrawals, for example, can lower the computed upper bound.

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
   - Mark-to-market increment $N_j K_v (v_{j+1} - \mu_v)$ where $\mu_v = v_j + \kappa_v (\theta_v - v_j^+) h$ matches the exact discrete conditional mean of the full-truncation Euler step in `paths.py` (ensuring zero spurious drift).
4. **Self-Financing Update:**
   $$\Pi_{j+1} = (\Pi_j - E_j - Q_j) e^{r_j h} + E_j \frac{S_{j+1}}{S_j} + Q_j \frac{P_{j+1}}{P_j} + N_j K_v (v_{j+1} - \mu_v),$$
   with wealth updated independently as $w_{j+1} = w_j (S_{j+1}/S_j) e^{-\alpha h}$. At each anniversary $t_k$, optimal policyholder cashflows $f(\gamma_k^*)$ (or surrender/terminal payoffs) are deducted directly from $\Pi$.

**Baselines & Funding Convention:**
- All strategies are initialized at model inception value $\Pi_0 = V_0$, isolating pure dynamic replication error while reporting the **day-one shortfall** $V_0 - W_0$ explicitly (with the Adam solvers: `221.2 bps` in 2D, `236.8 bps` in 4D, `236.7 bps` in 5D; with the 4D LM solver: `257.7 bps`).
- **`unhedged`:** $E_j = Q_j = N_j = 0$ (100% money-market cash).
- **`separate_account`:** $E_j = w_j$ ($\Delta \equiv 1$, passive fund replication matching the policyholder's sub-account).
- Terminal discounted P&L is $\mathrm{P\&L} = D(0, \tau_{\text{exit}}) (\Pi_{\tau_{\text{exit}}} - \text{Payoff}_{\tau_{\text{exit}}})$, with $\mathrm{CVaR}_{95}$ reported as positive expected tail loss over the worst 5% P&L outcomes.

### 7.3 Institutional Hedging Stress Lab Extensions (`stress_lab.py`)

1. **Proportional Transaction-Cost Frontier with Drifted Positions (`run_hedging_efficiency_frontier`):**
   At each rebalance date $t_j$, prior equity and bond positions have drifted to $E_{j-1}^{\text{drifted}} = E_{j-1} (S_j / S_{j-1})$ and $Q_{j-1}^{\text{drifted}} = Q_{j-1} (P_j / P_{j-1})$ (initialized at $0$ for $j = 0$), while variance swap notional starts from $N_{j-1}$. Proportional costs with asset-class liquidity multipliers $c_{\text{eq}} = \mathrm{tc}_{\text{bps}} \cdot 10^{-4}$, $c_{\text{bond}} = 0.5\, c_{\text{eq}}$, $c_{\text{vswap}} = 2.0\, c_{\text{eq}}$ are deducted directly from cash *before* interest accrual:
   $$\mathrm{tc}_j = c_{\text{eq}} \big|E_j - E_{j-1}^{\text{drifted}}\big| + c_{\text{bond}} \big|Q_j - Q_{j-1}^{\text{drifted}}\big| + c_{\text{vswap}} \big|N_j - N_{j-1}\big| K_v, \qquad \Pi_j^{\text{after}} = \Pi_j - \mathrm{tc}_j.$$
   For each rebalancing frequency $n_{\text{sub}} \in \{4, 12, 24, 52\}$, simulated 4D paths, optimal actions, and PINN Greeks are evaluated once and replayed identically across all TC tiers (`0, 5, 15 bps`) under exact CRN.

2. **Model-Misspecification Stress Regimes (`run_misspecification_stress`):**
   A single PINN trained under base Heston+HW dynamics (`base_hhw`) hedges realized trajectories drawn from four regimes (`base`, `high_vol_of_vol` with $\xi=0.50, v_0=0.06$, `crash_correlation` with $\rho_{Sv}=-0.88, v_0=0.08, \theta_v=0.06$, and `rate_volatility_shock` with $\sigma_r=0.030, r_0=0.01$). Crucially, market-traded bond returns $P_{j+1}/P_j$ and variance-swap innovations $v_{j+1} - \mu_v$ follow the **realized** regime dynamics so traded instruments remain exact $\mathbb{Q}$-martingales under the true market measure, isolating pure hedger model misspecification in $(\Delta, \mathcal{V}_v, \rho)$, inception valuation, and policy.

3. **5D Cohort-Pooled Stochastic Mortality Hedging (`run_5d_hedging_backtest`):**
   By the law of large numbers across a large homogeneous cohort, idiosyncratic deaths pool into a deterministic conditional survival fraction $\mathrm{surv}_t$ while **systematic stochastic longevity risk** $\mu_t$ persists. Starting from $\mathrm{surv}_0 = 1$:
   $$p_{\text{surv}, j} = \exp(-\mu_j^+ h), \qquad d_{\text{frac}, j} = 1 - p_{\text{surv}, j}, \qquad \mathrm{surv}_{j+1} = \mathrm{surv}_j \, p_{\text{surv}, j}.$$
   All hedge positions scale by $\mathrm{surv}_j$ ($E_j = \mathrm{surv}_j w_j \Delta_j$, $Q_j = \mathrm{surv}_j \rho_j / (-B_b)$, $N_j = \mathrm{surv}_j \mathcal{V}_{v,j} / K_v$), while the dying cohort receives $\mathrm{Death}_j = \mathrm{surv}_j \, d_{\text{frac}, j} \, w_{j+1}$ at substep end (and surviving anniversary cashflows scale by $\mathrm{surv}_{t_k}$). On linear $V = w$ with $\alpha = 0$, this yields the exact pathwise zero-leak identity $\mathrm{surv}_j w_j (S_{j+1}/S_j) - \mathrm{surv}_j (1 - p_{\text{surv}, j}) w_j (S_{j+1}/S_j) = \mathrm{surv}_{j+1} w_{j+1}$. Mortality sensitivity $\partial V / \partial \mu$ is tracked as unhedged longevity exposure (no liquid longevity swap).

4. **FiLM-PINO Multi-Policy Book Hedging (`run_pino_portfolio_hedging`):**
   A heterogeneous book of $N_p = 20$ contracts with individual $(\alpha_p, g_p, \kappa_p, x_{0,p}, w_{0,p}, a_{0,p})$ shares common 4D market paths $(S_t, v_t, r_t)$ with policy-specific deterministic Gompertz cohort survival $\mathrm{surv}_{p, j+1} = \mathrm{surv}_{p, j} \exp(-\lambda(t_j + \tfrac{1}{2}h; x_{0,p}) h)$. At each substep, a single batched `GMWBPINO.eval_value_and_greeks` call evaluates all alive `(policy, path)` pairs and aggregates book-level dollar hedge exposures $(E_{\text{book}}, Q_{\text{book}}, N_{\text{book}})$ weighted by $\mathrm{notional}_p \cdot \mathrm{surv}_{p, j}$. Final book P&L is normalized by total initial premium $\sum_p \mathrm{notional}_p$.

5. **Exact Telescoping Itô/Taylor P&L Attribution (`decompose_hedging_pnl`):**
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

| Hedge at 10 bps cost | `band_scale` | Mean cost (bps) | Net P&L std (bps) | Net RMSE (bps) |
|---|---:|---:|---:|---:|
| 2D FD delta, daily, 500 paths | 0.0 | 105.19 | 64.22 | 121.96 |
| 2D FD delta, daily, 500 paths | 0.1 | 52.53 | 53.87 | 75.08 |
| 4D `pinn_dvr`, weekly, 400 paths | 0.0 | 100.29 | 97.59 | 137.60 |
| 4D `pinn_dvr_band`, weekly, 400 paths | 0.1 | 86.39 | 97.91 | 128.99 |

In 2D the band halves the cost and also lowers the P&L volatility. In 4D it cuts the cost by 14% with essentially unchanged volatility. Only one band scale was tested.

### 7.5 Second-Order `dvr+gamma` Hedge (`second_order_hedge.py`)

`pinn_dvr_gamma` adds a rolling at-the-money straddle with a tenor of 0.25 years to the delta, vega and rho hedge. At each step the option position is $u_j = \operatorname{clip}(\Gamma^V_j / \Gamma^{\text{opt}}_j, -h_{\max}, h_{\max})$ with `h_max = 10`. Delta, vega and rho are then hedged net of the straddle's own Greeks. Liability vanna and volga come from the polarization operator of Section 16.

- **Option marks.** The straddle is priced with Black–Scholes at the mean Heston variance and marked by a second-order expansion. Each quadratic term is centred by its exact conditional moment. This is not a full Heston repricing.
- **Ledger.** All positions scale with the Gompertz survival fraction $\mathrm{surv}_j$ when mortality is switched on, and death payments are booked at each substep. A separate discounted-gains ledger is compared with the portfolio on every path. The largest difference is `1.0e-10 bps`. The showcase contract below has no mortality.

| Cost (bps) | Strategy | RMSE (bps) | CVaR 99% (bps) | Mean cost (bps) | Residual $\Gamma$ | Residual vanna | Residual volga |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `pinn_dvr` | 88.82 | 296.96 | 0.00 | 6.192 | 0.176 | 0.163 |
| 0 | `pinn_dvr_gamma` | **28.17** | **76.86** | 0.00 | 5.656 | 0.166 | 0.464 |
| 10 | `pinn_dvr` | 100.12 | 372.76 | 35.20 | 6.192 | 0.176 | 0.163 |
| 10 | `pinn_dvr_gamma` | **58.55** | **162.87** | 36.47 | 5.656 | 0.166 | 0.464 |

Weekly rebalancing on 400 common paths. The rows with cost use `band_scale = 0.1`. Residuals are mean absolute values.

- **Gamma is not eliminated.** The mean residual falls only from 6.19 to 5.66, because the `h_max` cap binds where the liability gamma is extreme.
- **Vanna and volga stay unhedged.** One option can match one curvature direction. Residual volga almost triples, because the straddle brings its own.
- **Costs are understated.** This module charges costs on equity turnover only, not on the option, bond or swap legs. Its costs are therefore not comparable with Section 7.4, and the net benefit after realistic option spreads is unknown.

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

## 9. Solvency II Net Liability SCR, 500M Streaming & Article 101 Forward BOF (`solvency2.py`)

### 9.1 Instantaneous Net Guarantee Liability SCR & 500M-Valuation Streaming (`run_solvency2_streaming`)

In a Variable Annuity, the policyholder's sub-account wealth $W$ is held in a segregated unit-linked fund backed 1-for-1 by fund assets. The insurer's balance-sheet Basic Own Funds (BOF) exposure is therefore the **net guarantee (rider) liability**:

$$L_{\text{net}, 0} = \sum_{p=1}^{N_p} A_{0,p} \big(V_{0,p} - w_{0,p}\big), \qquad L_{\text{net}, s} = \sum_{p=1}^{N_p} A_{0,p} \big(V_{s,p} - w_{0,p} S_{\text{mult}, s}\big), \qquad \Delta L_s = L_{\text{net}, s} - L_{\text{net}, 0}.$$

Correlated shocks $(Z_S, Z_v, Z_r)$ are drawn from a **unit-variance multivariate Student-$t$ copula** ($\nu = 10$ degrees of freedom, preserving the exact Heston+HW $3 \times 3$ Cholesky correlation matrix with $\rho_{Sv} = -0.70, \rho_{Sr} = +0.20, \rho_{vr} = 0.0$):
- Equity shock: $S_{\text{mult}} = \mathrm{clip}\big(\exp(-\tfrac{1}{2}\sigma_{\text{eq}}^2 + \sigma_{\text{eq}} Z_S),\, 0.35, 2.20\big)$ with $\sigma_{\text{eq}} = 0.22$.
- Variance shock: $v_s = \mathrm{clip}\big(v_0 \exp(-\tfrac{1}{2}(0.55)^2 + 0.55 Z_v),\, v_{\min}, v_{\max}\big)$.
- Rate shock: $r_s = \mathrm{clip}\big(r_0 + \max(0.015, \sigma_{r,1\text{y}}) Z_r,\, r_{\min}, r_{\max}\big)$.

Solvency II 99.5% VaR SCR is $\mathrm{SCR} = \mathrm{Quantile}_{0.995}(\Delta L)$, Expected Shortfall is $\mathrm{ES}_\alpha = \mathbb{E}[\Delta L \mid \Delta L \ge \mathrm{Quantile}_\alpha(\Delta L)]$, and capital intensity is expressed relative to base fund AUM $W_0 = \sum_p A_{0,p} w_{0,p}$. To scale to `50,000` outer scenarios × `10,000` policies (`500,000,000` valuations) inside `< 1 GB` VRAM and `< 0.5 GB` host RAM, `run_solvency2_streaming` streams scenarios in chunks of `5,000` (sub-reducing in slices of `500`) and evaluates nonparametric bootstrap SE (`n_bootstrap = 500`) along prefix checkpoints $N_s \in \{500, 1000, 2500, 5000, 10000, 25000, 50000\}$.

### 9.2 Article 101 1-Year Forward-Evolved BOF & Zero-Leak Identity (`run_solvency2_1yr_forward`)

To move beyond instantaneous $t = 0$ shocks and model Solvency II Article 101 directly over $[0, \Delta t]$ ($\Delta t = 1\text{ yr}$):
1. Simulate $N_s$ antithetic 1-year 4D Heston+HW paths (`substeps_per_year = 24`, $\alpha = 0$) from $t = 0$ to $t_1 = \Delta t$ to obtain gross equity return $S_1^{(s)} / S_0$, terminal variance $v_1^{(s)}$, terminal short rate $r_1^{(s)}$, and integrated discount factor $D_1^{(s)} = \exp\!\big(-\int_0^{\Delta t} r_u^{(s)} \, du\big)$.
2. For each policy $p$, compute exact 1-year Gompertz survival probability
   $$p_{\text{surv}, p} = \exp\!\left(-\int_0^{\Delta t} \lambda(u; x_{0,p}) \, du\right) = \exp\!\left(-\frac{\lambda(\Delta t; x_{0,p}) - \lambda(0; x_{0,p})}{0.085}\right),$$
   gross evolved fund $W_{1, s, p}^{\text{gross}} = w_{0,p} (S_1^{(s)} / S_0)$, post-fee policyholder account $w_{1, s, p}^- = W_{1, s, p}^{\text{gross}} e^{-\alpha_p \Delta t}$, and aged parameter vector $\psi_p^{\text{aged}}$ with $x_{0,p} \leftarrow \mathrm{clip}(x_{0,p} + \Delta t, x_{\min}, x_{\max})$.
3. Evaluate the optimal $t_1$ pre-anniversary value $V_{1, s, p}^{\text{opt}} = \mathcal{M} V_{\text{Period 2}}(\Delta t, \cdot)(w_{1, s, p}^-, a_{0,p}, v_1^{(s)}, r_1^{(s)}; \psi_p^{\text{aged}})$ via `apply_impulse_operator_pino` (default `action_mode="kinks"` over the 4 exact kink actions $\{0, \min(G_p, a_{0,p}), \min(w_{1,s,p}^-, a_{0,p}), a_{0,p}\}$).
4. **Zero-Leak 1-Year Discounted Net Liability Identity:**
   $$L_{\text{net}, 1}^{(s)} = D_1^{(s)} \sum_{p=1}^{N_p} A_{0,p} \Big[ p_{\text{surv}, p}\, V_{1, s, p}^{\text{opt}} + (1 - p_{\text{surv}, p})\, w_{1, s, p}^- - W_{1, s, p}^{\text{gross}} \Big], \qquad \Delta L_{1\text{y}}^{(s)} = L_{\text{net}, 1}^{(s)} - L_{\text{net}, 0}.$$
   Notice that the gross fund asset $W_{1,s,p}^{\text{gross}}$ offsets both surviving obligations $p_{\text{surv},p} V_{1,s,p}^{\text{opt}}$ and dying cohort payouts $(1 - p_{\text{surv},p}) w_{1,s,p}^-$, automatically crediting the fee spread $W^{\text{gross}} (1 - e^{-\alpha_p \Delta t})$ to the insurer with zero double-counting and exact zero loss when $V \equiv W$ and $\alpha = 0$.

### 9.3 Risk-Factor Attribution & Cohort Tail Risk Heatmap (`run_solvency2_risk_attribution`)

Using identical outer scenarios $(S_{\text{mult}}, v, r)$ across `10,000` policies:
- **Standalone Market SCRs:** evaluate `equity_only` $(S_{\text{mult}}, v_0, r_0)$, `vol_only` $(1, v, r_0)$, and `rate_only` $(1, v_0, r)$ individually to obtain $\mathrm{SCR}_{\text{eq}}, \mathrm{SCR}_{\text{vol}}, \mathrm{SCR}_{\text{rate}}$.
- **Deterministic Longevity Shock:** shift issue age $x_{0,p} \leftarrow \mathrm{clip}(x_{0,p} + \Delta x_{\text{long}}, x_{\min}, x_{\max})$ with $\Delta x_{\text{long}} = -3.0\text{ yrs}$ at base market $(1, v_0, r_0)$ to measure $\Delta L_{\text{long}} = L_{\text{net}}^{\text{long}} - L_{\text{net}, 0}$.
- **Market Diversification Benefit:**
  $$\mathrm{Div}_{\$} = \big(\mathrm{SCR}_{\text{eq}} + \mathrm{SCR}_{\text{vol}} + \mathrm{SCR}_{\text{rate}}\big) - \mathrm{SCR}_{\text{combined}}, \qquad \mathrm{Div}_{\%} = 100 \cdot \frac{\mathrm{Div}_{\$}}{\mathrm{SCR}_{\text{eq}} + \mathrm{SCR}_{\text{vol}} + \mathrm{SCR}_{\text{rate}}}.$$
- **4×4 Cohort Tail Risk Heatmap:** across the worst `1%` of combined scenarios (`n_tail = ceil(0.01 * N_s)`), compute each policy's mean per-dollar net liability loss $\bar{\ell}_p = \frac{1}{n_{\text{tail}}} \sum_{s \in \mathcal{T}} [(V_{s,p} - S_{\text{mult},s} w_{0,p}) - (V_{0,p} - w_{0,p})]$ and bin onto a $4 \times 4$ grid of issue age $x_0 \in [55, 75]$ (`5`-year bins) vs guaranteed rate $g \in [0.05, 0.15]$ (`2.5%` bins).

### 9.4 PINO v4: `fast_fp32` Throughput and Shifted-Sobol Importance Sampling

**Throughput.** PINO v4 trains in `float64`. With `fast_fp32=True` the portfolio engine evaluates a `float32` copy of the period network. Pricing 10,000 policies × 1,000 scenarios took 0.216 s, or **46.22 million valuations per second**, against 7.62 million for v3 on the same grid. The v4 trunk is smaller and needs no FiLM tensors. The SCR on this 1,000-scenario set was `$244,102`, with a bootstrap SE of `$34,656`.

**Importance sampling (`run_solvency2_importance_sampling_scr`).** A 1,000-scenario SCR rests on five tail points. The estimator therefore shifts the Gaussian drivers towards equity losses, $\varepsilon \sim \mathcal{N}(\mu, I_3)$ with $\mu = (-2, 0, 0)$, and draws them with scrambled Sobol points.

*Why the weight is Gaussian although the shocks are Student-t.* The shocks are $X = L\,\varepsilon\,\sqrt{(\nu - 2)/\chi^2_\nu}$ with $\varepsilon$ and $\chi^2_\nu$ independent. The shift changes only the law of $\varepsilon$. In the ratio of joint densities the $\chi^2_\nu$ factor cancels:

$$\omega = \frac{\varphi(\varepsilon)\, f_{\chi^2_\nu}(c)}{\varphi(\varepsilon - \mu)\, f_{\chi^2_\nu}(c)} = \exp\!\big(-\mu^\top \varepsilon + \tfrac12 \|\mu\|^2\big).$$

Hence $\mathbb{E}_\mu[\omega\, h(X)] = \mathbb{E}[h(X)]$ for every integrable $h$, including after the clipping of Section 9.1. The multivariate $t$ density is never needed. Quantiles and expected shortfall are nonlinear in these averages and can still have finite-sample bias.

| | 10,000 policies, 8,192 scenarios | 1,000 policies, 4,000 scenarios |
|---|---:|---:|
| VaR 99.5% (SCR) ± SE | 241,291 ± 1,639 | 24,013 ± 227 |
| ES 99.5% ± SE | 289,066 ± 1,106 | 28,753 ± 115 |
| `se_reduction_var` | **5.06×** | 4.77× |
| `se_reduction_es` | **9.04×** | 12.40× |
| Effective sample size | 272 (3.3%) | 140 (3.5%) |

The reductions compare the SE across 8 independent scrambles with an estimated SE for plain Monte Carlo at the same budget. With only 8 replicates they are rough. The low effective sample size is expected for tail weights and makes these runs unsuitable for estimates in the centre of the distribution. The SCR agrees with the 50,000-scenario v2 streaming result of `$242,242` ± `$3,278` (Section 9.1), although the two runs use different PINO versions.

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

Sections 11–19 document the second-order layer built on `fltorch 0.4.1`. All runs used one RTX 2080 (`--mode standard`). The base seed is `2026`, and only the 4D ratchet was trained with several seeds. An independent review is recorded in [docs/v3_audit_report.md](v3_audit_report.md), and Section 20 lists how each finding was resolved.

**Numbers come from the current `results/*.json` files unless they are marked otherwise.** "Audit" marks figures measured once in that review. "Development" marks findings from runs that were not stored.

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

## 12. Exact Layerwise Levenberg–Marquardt QVI-PINN (`FLBackwardQVIPINN`, `fl_qvi_pinn.py`)

### 12.1 Least-Squares Problem and Step

`FLBackwardQVIPINN` keeps the backward period structure and ansatz of Section 4, and trains each period in `float64` as a nonlinear least-squares problem over scrambled-Sobol pools:

$$\Phi(\theta) = \sum_b \frac{1}{n_b} \sum_{i=1}^{n_b} r_{b,i}(\theta)^2, \qquad \big(J^\top J + \lambda_{\text{LM}} D\big)\, \delta = -J^\top r.$$

The blocks are the interior PDE, $w=0$ PDE, $V_{ww}=0$ at $w_{\max}$, anniversary target, $a=0$ and $w=a=0$. `fltorch` averages within each block, so a block is weighted by multiplying it by $\sqrt{\text{weight}}$ and **not** by a further $1/\sqrt{n_b}$. A trial step is accepted only if it lowers $\Phi$.

**Architecture.** The v4 runs use `arch="rwf_mlp"` with `silu`: a plain MLP whose weights are factorized as $W = \operatorname{diag}(e^{s})\, V$ with trainable $s$ and $V$ (`fl.RWFLinear`). The networks are `48 × 3` in 2D and `64 × 3` in 4D and 5D. Row $i$ of each block depends only on point $i$, and all trainable parameters sit in linear layers, so `jacobian="layerwise"` assembles the exact Jacobian without one backward pass per residual.

**Linear solver.** `_lm_solver` chooses from the number of residual rows and the number of parameters $p$:

| Condition | Solver | Used by |
|---|---|---|
| `rows * p > 10^8` | Matrix-free conjugate gradients | FiLM-PINO v3, which requests `"cg"` explicitly (Section 13.1) |
| `rows * p <= 10^8` and `rows < p` | Woodbury (`rows × rows` system) | Plain 2D/4D/5D: 4,608 rows against $p$ = 5,090 / 8,962 / 9,026 |
| `rows * p <= 10^8` and `rows >= p` | Direct Cholesky (`p × p` system) | Ratchet for $k < M$: 8,576 rows, $p$ = 5,090 (2D) / 5,186 (4D). PINO v4: 12,800 rows, $p$ = 7,226 |

### 12.2 Why `scaling="identity"`

All v4 LM solvers use $D = I$ rather than Marquardt's $D = \operatorname{diag}(J^\top J)$ (running maximum). The output weights start small, and at zero in Period $M$, so most entries of $\operatorname{diag}(J^\top J)$ are tiny. Relative to such a $D$, automatic damping starts near `1e4` and stalls around `1`. This is a development observation recorded in the `fit` docstring, not a logged benchmark. The class default is still `"marquardt"`; the benchmark presets pass `"identity"`. FiLM-PINO v3 used `"marquardt"`.

### 12.3 Why `w_no_arb=0.0`

An optional block penalizes negative $\Delta$, $\Gamma$ and $V_a$ with one residual per point,

$$r^{\text{arb}}_i = \Big(\sum_{q \in \{\Delta, \Gamma, V_a\}} \operatorname{softplus}_{\beta}(-q_i)^2 + 10^{-24}\Big)^{1/2}, \qquad \beta = 1000.$$

Every v4 production run sets its weight to zero. In development runs the penalty gave worse LM fits. Those runs are not stored in the JSON files, so no size is quoted. The likely mechanism is:

- With $\beta = 1000$ the softplus switches on over a slope range of about $10^{-3}$, and its second derivative reaches $\beta/4 = 250$. Gauss–Newton drops the term $r\,\nabla^2 r$, so its quadratic model is poor exactly where points enter or leave the active set.
- A step computed for one active set then changes that set. The trial is rejected or the damping rises, which also slows the PDE and anniversary blocks.
- The block adds an extra forward operator and up to `n_pde` rows per step.

The cost is that monotonicity and convexity are not enforced. The SR 11-7 checks in Section 16 therefore still fail.

### 12.4 Two-Pass RAD Refresh, Held-Out Guard and Golden-Section Refinement

1. **Pass 1** uses 60% of the step budget on a scrambled-Sobol pool.
2. **RAD refresh** draws four candidates per interior point and samples with $p_i \propto |e_i| / \overline{|e|} + 1$, where $e_i$ is the $\tau$-weighted residual. Anniversary rows are resampled by their own residual from the old rows plus an equally large fresh set. `opt.resampled()` tells the optimizer that the points have changed.
3. **Pass 2** uses the remaining steps.
4. **Guard:** after each pass, the weights are kept only if they lower the loss on an independent held-out pool. A period can therefore never end with a higher held-out loss than it started with. The guard protects against overfitting one pool; it does not certify the price.

**`refine_steps`.** After the `n_gamma = 41` candidate search of Section 2, a golden-section search refines the withdrawal between the two grid neighbours of the winner. The grid winner is replaced only by a strictly better trial, so refinement never lowers the numerical Bellman value. The runs use 6 steps for the plain solvers and PINO v4, and 8 for the ratchet, both in the training targets and in the OOS policy.

### 12.5 Exact Terminal Ansatz

Period $M$ uses $V_M = s_M e^{-\alpha\tau} w + \mathrm{Put}_{\mathrm{BS}} + \tau R_M$, which satisfies the terminal payoff identically. In 2D with $\lambda = 0$ the baseline also solves the PDE, so $R_M \equiv 0$ and Period $M$ trains for 0 steps. In 4D and 5D, and in 2D with mortality, the terminal condition is still exact but the baseline does not solve the PDE, so $R_M$ is trained.

### 12.6 Results

| | 2D Adam | 2D LM | 4D Adam | 4D LM | 5D Adam | 5D LM |
|---|---:|---:|---:|---:|---:|---:|
| Inception price | 1.02115 | 1.02205 | 1.02368 | 1.02577 | 1.02367 | 1.02129 |
| Own-policy OOS | 1.02315 | 1.02216 | 1.02489 | 1.02642 | 1.02041 | 1.02386 |
| OOS standard error | 0.00146 | 0.00025 | 0.00111 | 0.00032 | 0.00114 | 0.00031 |
| Mean PDE RMSE | 9.71e-04 | 7.46e-04 | 2.35e-03 | 2.05e-03 | 3.27e-03 | 2.50e-03 |
| Maximum PDE RMSE | 1.47e-03 | 1.22e-03 | 3.20e-03 | 3.20e-03 | 4.65e-03 | 3.36e-03 |
| Training time (s) | 51.2 | 84.1 | 104.3 | 117.5 | 111.2 | 119.8 |

All figures are from one seed. The LM columns use the control variate of Section 6.4 and the Adam columns do not, so the smaller LM standard errors reflect the estimator, not the network.

- **2D accuracy.** The LM inception price differs from the FD reference (1.02212) by 0.69 bps. The FD reference itself has a grid error of about 1.5 bps (audit), so 0.69 bps is not a measured accuracy. The surface error is the better guide: 2.15 bps median, 2.93 bps mean and 16.9 bps maximum, against 3.29, 4.98 and 44.1 bps for Adam.
- **PDE residuals.** Mean PDE RMSE fell by a factor of 1.3 in 2D, 1.1 in 4D and 1.3 in 5D.
- **5D point estimate.** The 5D inception price is 25.7 bps *below* the value of its own policy (8.4 SE). The policy is good, but the network's price at inception is biased low. Use the OOS value and the interval in Section 6.5, not the 5D point price.
- **4D point estimate.** The 4D price is 6.6 bps below its own policy value (2.0 SE).
- **Hedging.** Volatility reduction against the passive fund is 93.6% for the 2D delta hedge and 93.5% for 4D `pinn_dvr`, unchanged from Adam.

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

### 13.5 Results on 20 Unseen Contracts

All three versions are scored against the same LSM references: 50,000 OOS paths per contract with the control variate of Section 6.4. The older v2 and v3 error figures (medians of 30.6 and 30.0 bps) used noisier references and are superseded for this comparison.

| | v2 (Adam) | v3 (Adam + CG-LM) | v4 (LM + polish) |
|---|---:|---:|---:|
| RMSE (bps) | 42.3 | 38.8 | **28.5** |
| Median absolute error (bps) | 41.9 | 29.4 | **24.7** |
| Mean absolute error (bps) | 35.2 | 34.7 | **25.2** |
| Mean signed error (bps) | +31.9 | +12.1 | +24.1 |
| Standard deviation of signed error (bps) | 28.5 | 37.8 | **15.5** |
| Maximum absolute error (bps) | 67.9 | 75.7 | **46.0** |
| Contracts more than 2 SE below LSM | 3 / 20 | 5 / 20 | **1 / 20** |
| Training time (s) | 229.9 | 328.4 | 260.6 |

| Paired change in absolute error | Mean ± SE (bps) | Wins |
|---|---:|---:|
| v3 against v2 | −0.4 ± 7.1 | 12 / 20 |
| v4 against v3 | **−9.5 ± 3.8** | 14 / 20 |
| v4 against v2 | **−10.0 ± 5.1** | 14 / 20 |

- **v3 is statistically indistinguishable from v2.** Its smaller signed error is a downward shift with a wider spread, and it prices five contracts more than 2 SE below an LSM lower bound.
- **v4 is better than v3 at about 2.5 SE.** Against v2 the improvement is 1.96 SE, which is borderline, and the automatic verdict in `results/tables/fltorch_summary.md` still says "statistically indistinguishable". With 20 contracts and one training seed, the v2 comparison should be described as suggestive.
- **Part of the +24.1 bps is LSM suboptimality.** The v4 policy beats the LSM policy OOS on all 20 contracts, by 20.6 bps on average. The v4 price exceeds its *own* policy value by only 3.5 bps on average, with a mean absolute difference of 9.8 bps.
- **Possible selection effect.** The 20 contracts are fixed by the seed. The stored results do not show whether they were also used to choose the v4 configuration. If they were, the advantage of v4 is somewhat overstated.
- **Mean PDE RMSE of 2.49e-03** was measured before the polish. It is not comparable with v2 and v3, which use other pools.

### 13.6 Pointwise v4 Certificates (`pino_certificate.py`)

`FixedParamPINOAdapter` binds one parameter vector to the operator, so that Sections 6.4 and 6.5 apply unchanged. Three unseen contracts were certified with 30,000 OOS paths and 32 outer dual paths:

| Policy | PINO v4 | Policy OOS ± SE | Dual UB ± SE | 95% width (bps) | PINO inside |
|---:|---:|---:|---:|---:|:---:|
| 0 | 1.00567 | 1.00375 ± 0.00039 | 1.00515 ± 0.00064 | 34.1 | Yes |
| 1 | 1.00950 | 1.01051 ± 0.00041 | 1.01087 ± 0.00036 | 18.7 | **No** |
| 2 | 1.03470 | 1.03355 ± 0.00043 | 1.03642 ± 0.00045 | 45.9 | Yes |

The mean width is 32.9 bps. Policy 1 is priced below its interval. The intervals are pointwise and say nothing about the other contracts in the parameter box.

---

## 14. 4D High-Water-Mark Ratchet GMWB & Pro-Rata GLWB QVI (`FLRatchetQVIPINN`, `fl_ratchet_pinn.py`)

`FLRatchetQVIPINN` solves the products of Section 10.1 in 2D Black–Scholes and 4D Heston + Hull–White, with optional Gompertz mortality. The 4D ratchet GMWB has been trained with three seeds. The 4D GLWB has not been trained (Section 14.4).

### 14.1 Anniversary Operator

At each interior anniversary $t_k < T$ the benefit base steps up **before** the withdrawal decision:

$$a_{\text{eff}} = \min\!\big(\max(a, w),\, a_{\text{cap}}\big), \qquad a_{\text{cap}} = 2.$$

There is no step-up at $T$. The post-withdrawal state is $w^+ = (w - \gamma)^+$, and the benefit base follows the product:

$$a^+ = \begin{cases} (a_{\text{eff}} - \gamma)^+ & \text{GMWB}, \\[4pt] a_{\text{eff}} & \text{GLWB, } \gamma \le G(a_{\text{eff}}), \\[4pt] a_{\text{eff}}\, \dfrac{(w - \gamma)^+}{\max\!\big(w - G(a_{\text{eff}}),\, 10^{-12}\big)} & \text{GLWB, } \gamma > G(a_{\text{eff}}), \end{cases} \qquad G(a) = g\, a\, \Delta t \ \text{(GLWB)}.$$

GLWB withdrawals up to $G(a_{\text{eff}})$ stay payable at $w = 0$. Its surrender value is $w - \kappa \max(w - \min(G(a_{\text{eff}}), w), 0)$. Against `FD2DRatchetSolver`, the audit found median rule differences of at most 0.1 bps in all four product modes. A few isolated differences, up to 24 bps (ratchet) and 71 bps (ratchet GLWB), were not traced.

### 14.2 Domain, Boundary Conditions and Training

- **Domain.** With a ratchet the box is $a \in [0, a_{\text{cap}}]$ and $w \in [0, \max(w_{\max}, a_{\text{cap}} + 2)]$. Sampling is denser around $w \approx a$ and $w \approx a_{\text{cap}}$.
- **No $a = 0$ condition for $k < M$ under a ratchet.** The condition of Section 4 assumes that $a = 0$ is absorbing. A ratchet lifts $a = 0$ to $\min(w, a_{\text{cap}})$ at the next anniversary, so that condition would be wrong. It is imposed only without a ratchet, or in Period $M$, where no step-up remains.
- **Training.** The v4 runs use a `48 × 3` `rwf_mlp` with `silu`, `scaling="identity"`, `w_no_arb=0.0`, `refine_steps=8`, and `n_pde=4096, n_term=4096, n_bc=512`. Fresh periods get 40 steps and warm-started ones 20, split evenly between two passes. The RAD refresh mixes 50% fresh Sobol points with 50% residual-weighted points, and the best held-out state is restored.
- **C2, objective normalization.** Blocks had been divided by $\sqrt{n_b}$ although `fltorch` already averages each block. This over-weighted the boundary blocks by about 24 times relative to the PDE (audit). The blocks are now unscaled, so LM minimizes the same block-mean objective that the held-out metric reports.

### 14.3 Three-Seed Results (C1)

The audited run gave 1.13120, which was 75.5 bps above the value of its own policy (audit). The audit asked for a larger pool, three seeds, at least 300,000 OOS paths and the 2D FD policy as a second lower bound. All four are now in place. The FD policy ignores $v$ and $r$ but is admissible in 4D.

| Quantity ($x_0 = 65$) | Mean ± std over 3 seeds | MC standard error |
|---|---:|---:|
| 2D FD plain / ratchet | 1.01997 / 1.12327 | — |
| 2D LM ratchet | 1.12409 ± 0.00480 | — |
| 4D plain, PINN price | 1.02451 ± 0.00051 | — |
| 4D plain, own-policy OOS | 1.02362 ± 0.00033 | 0.00008 |
| 4D ratchet, PINN price | 1.13208 ± 0.00397 | — |
| 4D ratchet, own-policy OOS | 1.12362 ± 0.00055 | 0.00013 |
| 4D ratchet, 2D-FD-policy OOS | **1.12658 ± 0.00010** | 0.00013 |

| Seed | 2D error vs FD (bps) | 4D ratchet PINN | PINN − own OOS (bps) | PINN − FD-policy OOS (bps) |
|---:|---:|---:|---:|---:|
| 2026 | 14.22 | 1.13557 | +125.1 | +89.2 |
| 2027 | 52.95 | 1.12776 | +35.9 | +11.3 |
| 2028 | 42.57 | 1.13292 | +93.0 | +64.5 |
| Mean ± std | 36.58 ± 20.05 | 1.13208 ± 0.00397 | +84.7 ± 45.2 | +55.0 ± 39.9 |

| 4D ratchet option value | bps (mean ± std) |
|---|---:|
| PINN price difference | +1075.8 ± 41.2 |
| Own-policy OOS difference | +1000.0 ± 8.2 |
| 2D-FD-policy OOS less plain own-policy OOS | **+1029.6 ± 4.0** |
| 2D FD reference | +1033.0 |

**Primal–dual bracket (seed 2026, 128 outer paths).** The own-policy lower bound is 1.12306 ± 0.00023 and the dual upper bound is 1.13302 ± 0.00100, giving the interval [1.12261, 1.13498], which is 123.7 bps wide. The PINN price of 1.13557 is **outside** it: 25.5 bps above the upper-bound mean and 5.9 bps above the upper end of the interval. Using the stronger FD-policy lower bound for the same seed (1.12665), the two bound means are 63.8 bps apart.

**Interpretation.** The remediation of C1 fixed the experiment, not the bias. An earlier single-seed re-run showed a gap of only +6.0 bps. The three-seed run shows that this was not representative: all three PINN prices exceed both policy values. The learned policy is also 29.7 bps worse than the 2D FD policy. **The 4D ratchet PINN price should not be used as a price.** The best current evidence for the option value is the FD-policy estimate of about +1030 bps. The likely source is the moving kink at $w = a$ and the slope change at $w = a_{\text{cap}}$, which a `48 × 3` network smooths over. This has not been tested, and a higher-resolution run is listed in [RUN_QUEUE.md](../RUN_QUEUE.md).

### 14.4 4D Pro-Rata GLWB Status

The GLWB operator, network, trainer, OOS evaluator and dual bound are implemented and pass smoke tests. **No fully trained 4D GLWB price exists**, and none should be quoted. The 2D FD solver gives a reference of 1.43953 for the 10-year GLWB with $g = 0.10$ and no ratchet.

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

**Monte Carlo parity.** The formula was compared with a full Heston + HW1F simulation (60,000 antithetic paths, 24 substeps per year, $K = 1$). The MC uplift uses a $\sigma_r = 0$ twin on the same random numbers.

| $T$ | Hybrid IV (bps) | MC IV ± SE (bps) | Formula uplift (bps) | MC uplift ± SE (bps) |
|---:|---:|---:|---:|---:|
| 1 | 1968.9 | 1978.1 ± 7.6 | 13.1 | 12.6 ± 0.4 |
| 3 | 2007.9 | 2000.0 ± 7.5 | 31.7 | 30.4 ± 1.0 |
| 5 | 2033.3 | 2027.8 ± 7.1 | 42.9 | 42.2 ± 1.2 |

The uplift agrees within 1.3 SE at every maturity. The absolute volatilities agree within 1.3 SE.

### 15.3 Rates and Two-Stage Fit

The rate model used here is $dr = \kappa_r(\theta_r - r)\,dt + \sigma_r\, dZ^r$ with **constant** $\theta_r$, that is, Vasicek. With $\Delta = T - t$ and $B = (1 - e^{-\kappa_r \Delta})/\kappa_r$:

$$P(t,T) = \exp\!\left\{\Big(\theta_r - \frac{\sigma_r^2}{2\kappa_r^2}\Big)(B - \Delta) - \frac{\sigma_r^2 B^2}{4\kappa_r} - B r_t\right\}.$$

A caplet on $[T_1, T_2]$ with accrual $\delta$ and strike $K_c$ equals $(1 + \delta K_c)$ zero-coupon bond puts struck at $X = 1/(1 + \delta K_c)$:

$$\mathrm{ZBP} = X P(0,T_1) N(\sigma_p - h) - P(0,T_2) N(-h), \quad \sigma_p = \sigma_r \sqrt{\frac{1 - e^{-2\kappa_r T_1}}{2\kappa_r}}\, B(T_1, T_2), \quad h = \frac{1}{\sigma_p}\ln\frac{P(0,T_2)}{P(0,T_1) X} + \frac{\sigma_p}{2}.$$

Stage 1 fits $(\kappa_r, \theta_r, \sigma_r)$, and $r_0$ if it is not fixed, to bond and caplet prices. Stage 2 fits $(v_0, \kappa_v, \theta_v, \xi, \rho_{Sv})$ to implied volatilities, using the Stage 1 yields and $D(T)$. $\rho_{Sr}$ and $\rho_{vr}$ are supplied, not calibrated, and $\rho_{Sv}$ is bounded so that the correlation matrix stays positive definite.

The showcase fits 5 maturities × 7 strikes with 2 bps of Gaussian noise on the implied volatilities, plus 8 noise-free bonds and 5 noise-free caplets, in 2.01 s. The IV RMSE is **1.653 bps** (maximum 3.629 bps). The largest relative parameter error is 0.39%, for $\xi$. The fitted Feller ratio is 1.792 and the smallest correlation eigenvalue is 0.270.

### 15.4 Exact Curve Fit: Brigo–Mercurio `TimeDependentHW1F`

`ZeroCurve` interpolates $-\ln P^{\text{mkt}}(0,T)$ with a cubic spline. `TimeDependentHW1F` writes $r_t = x_t + \varphi(t)$, where $x$ is a zero-mean OU process started at 0 and

$$\varphi(t) = f^{\text{mkt}}(0,t) + \tfrac12 \sigma_r^2 B(0,t)^2,$$

so that $P(0,T) = P^{\text{mkt}}(0,T)$ for every $(\kappa_r, \sigma_r)$. With the curve fixed, $\kappa_r$ and $\sigma_r$ are fitted to caplets.

- **Curve.** The maximum discount-factor error on 12 synthetic zero rates is 0.0, within the `1e-13` tolerance. This holds by construction and checks only the implementation.
- **Caplets.** For 18 quotes with 0.1 bps of notional noise, the RMSE is 0.0694 bps against the quotes and 0.0036 bps against the noise-free prices. The fit gives $\kappa_r = 0.11986$ (true 0.12) and $\sigma_r = 0.01100$ (true 0.011).
- **Projection to the 4D solvers.** The PDE and simulation code still needs a constant $\theta_r$. `to_hhw_params` matches the curve at one horizon. At 10 years this gives $\theta_r = 4.1574\%$ with zero error at that horizon, but errors of up to **57.5 bps** in the zero rate at other maturities. At 5 years it gives 5.4959%, so the projection depends strongly on the horizon.

### 15.5 Limitations

- **Every fit is a round trip.** The same formula generates and fits the quotes. The RMSE measures noise and identifiability, not model error. No real market data has been fitted.
- **The 4D and 5D solvers are still Vasicek.** The time-dependent curve is used for rates and for hybrid option pricing (`heston_tdhw_iv_surface`), not in the QVI.
- **The parity check covers one parameter set and one strike.** H1-HW also omits a drift term when $\rho_{vr} \ne 0$.

---

## 16. Polarization Cross-Greeks & SR 11-7 PDE Diagnostics (`higher_greeks.py`)

### 16.1 Hessian Entries by Polarization

Suitable constant matrices make the operator of Section 11 return single Hessian entries:

$$A = 2 e_i e_i^\top \;\Rightarrow\; Lf = \partial_{ii} f, \qquad A = e_i e_j^\top + e_j e_i^\top \;\Rightarrow\; Lf = \partial_{ij} f.$$

The second matrix is indefinite. That is allowed here because $L$ is used only as an algebraic contraction. Each entry costs one forward pass, and the results are exact derivatives of the *network*, with no bump size. They include vanna, volga, rate convexity, $V_{wr}$, $V_{vr}$ and, in 5D, the mortality cross-terms. Exact differentiation does not make them accurate Greeks of the *contract*, as the checks below show.

### 16.2 Validator (C6)

`validate_model_pde_sr11_7` evaluates $V_t + LV - (r + \lambda)V + \lambda w$ on 512 scrambled-Sobol points at $t = 0.5$, with 5% of each range trimmed at both ends. It then checks $V \ge 0$ and requires $\Delta$, $\Gamma$ and $V_a$ to be at least $-10^{-3}$ at **every** point. It is a diagnostic inspired by the SR 11-7 model-risk guidance, not a regulatory validation. Following C6, `worst_no_arb_violations` reports the minimum, location and number of violations for each check. The earlier list was ranked by PDE residual and missed them.

| | 2D | 4D | 5D |
|---|---:|---:|---:|
| RMS PDE residual | 4.336e-04 | 7.754e-04 | 1.265e-03 |
| Maximum absolute residual | 2.212e-03 | 3.812e-03 | 8.861e-03 |
| $\Delta$ violations / minimum | 6 / −0.0016 | 8 / −0.0072 | 0 / +0.0016 |
| $\Gamma$ violations / minimum | 54 / −0.059 | 17 / −0.096 | 17 / −0.094 |
| $V_a$ violations / minimum | 107 / −0.0097 | 73 / −0.0128 | 56 / −0.0069 |
| **Overall** | **FAIL** | **FAIL** | **FAIL** |

**The FAIL is genuine and is kept.** A small PDE residual does not guarantee monotonicity or convexity, and the v4 runs train without a no-arbitrage penalty (Section 12.3).

- **$\Delta$ and $\Gamma$:** the worst violations are at low wealth, with $w$ between 0.23 and 0.40.
- **$V_a$:** the worst points are at small $a$ (0.26 to 0.31) but larger wealth ($w$ from 1.45 to 3.80), where the true sensitivity is close to 0.
- **Cause:** for the earlier checkpoints the 2D FD solution passed at the same 2D points (audit). The constraints are therefore valid, and the violations are local approximation error rather than an operator bug. No equivalent reference exists for 4D or 5D.

Second-order Greeks should not be used unchecked near these regions.

---

## 17. IFRS 17 VFA Measurement & CSM Release (`ifrs17.py`)

### 17.1 Measurement

For policy $i$ with notional $N_i$:

1. **Best estimate liability:** $\mathrm{BEL}_i = N_i V_i$. This is the full contract value, *including* the account value.
2. **Risk adjustment:** computed from the scenario distribution of the portfolio net guarantee liability $L_s = \sum_i N_i (V_{s,i} - w_{0,i} S_{\text{mult},s})$:
   $$\mathrm{RA}_{\text{VaR}} = \max\!\big(0,\, Q_{0.75}(L - \bar L)\big), \qquad \mathrm{RA}_{\text{CoC}} = c \cdot \max\!\big(0,\, Q_{0.995}(L - \bar L)\big) \sum_{t=0}^{H-1} \frac{\mathrm{CU}_t}{\mathrm{CU}_0}\, \mathrm{DF}_{t+1}, \quad c = 0.06.$$
   The selected RA is allocated in proportion to $\max(\bar L_i^{\text{tail}} - \bar L_i, 0)$, so that $\mathrm{RA}_i \ge 0$ and $\sum_i \mathrm{RA}_i = \mathrm{RA}$.
3. **Grouping:** policies are grouped by `(age_edges × g_edges)`. For each group $j$:
   $$\mathrm{CSM}_j = \max(0, \mathrm{Prem}_j - \mathrm{BEL}_j - \mathrm{RA}_j), \qquad \mathrm{Loss}_j = \max(0, \mathrm{BEL}_j + \mathrm{RA}_j - \mathrm{Prem}_j).$$
   Profitable and onerous groups are never offset.

The identity $\mathrm{BEL} + \mathrm{RA} + \mathrm{CSM} - \mathrm{Loss} = \mathrm{Premium}$ **holds by construction**, because $\max(0,x) - \max(0,-x) = x$. The reported zero residual checks the bookkeeping only and is not evidence that BEL, RA or the premium is right.

### 17.2 CSM Release

The CSM of the profitable groups is released over $H = 10$ years by survival-weighted coverage units:

$$\mathrm{CU}_t = \sum_{i \in \text{profitable}} A_{0,i}\, S_i(t), \qquad \mathrm{Release}_t = \mathrm{CSM}_t^{\text{pre}} \cdot \frac{\mathrm{CU}_t}{\sum_{u=t}^{H} \mathrm{CU}_u}, \qquad \mathrm{CSM}_H^{\text{closing}} = 0.$$

### 17.3 Showcase With `pino_4d_v4.pt` (C5)

The premium is now the initial account value `w0 * notional`, plus any front-end load. The default cohort edges are `g_edges=(0.05, 0.08, 0.11, 0.15)`, which cover the whole parameter range, and values outside the edges raise an error unless clipping is requested. No policy was clipped. Both cohorts have 1,000 policies, 500 scenarios and `ra_method="var"`.

| Component | In-force portfolio | New business, 5% load | Same new business, no load |
|---|---:|---:|---:|
| Premium | 104,090.96 | 105,000.00 | 100,000.00 |
| BEL | 100,151.05 | 96,483.81 | 96,483.81 |
| RA (VaR, selected) | 3,860.46 | 6,961.09 | 6,961.09 |
| CSM | 401.47 | 1,555.10 | 0.00 |
| Loss component | 322.02 | 0.00 | 3,444.90 |
| Profitable / onerous groups | 5 / 4 | 6 / 0 | 0 / 6 |

New business has $w_0 = a_0 = 1$, fees of 2.5% to 3.0%, $g$ from 5% to 10% and penalties from 10% to 18%. Its fee margin before load and RA is 3,516.19, about half of the RA. **It is profitable only because of the assumed 5% load.** Without the load every group is onerous.

The in-force CSM release starts at 41.70 in year 1 and ends at 38.26 in year 10. The new-business release runs from 162.30 to 147.30. Both close at 0.

**Limitations.**

- The outcome depends strongly on the RA method. The CoC figures are 11,779.34 (in-force) and 18,293.28 (new business), 2.6 to 3.1 times the VaR figures and larger than the total margin before RA in both cohorts.
- The schedule pools all profitable groups instead of tracking each group separately, uses no interest accretion by default, and has no subsequent remeasurement.
- Acquisition costs are not modelled, so the new-business CSM is before commission. Both portfolios are synthetic.

---

## 18. Architecture & Solver Ablation (`fltorch_ablation.py`)

The ablation fits the final-period 2D PDE directly, without the put baseline, for 25 LM steps from one seed. Errors are measured against `FD2DSolver` at $\tau = \Delta t$.

| Run | Architecture | Solver | Parameters | ms/step | Final loss | Median error (bps) | Max error (bps) |
|---|---|---|---:|---:|---:|---:|---:|
| `rwf_mlp` | RWF MLP | auto | 2,370 | 42.2 | 2.59e-05 | **9.68** | 186.4 |
| `mlp` | MLP | auto | 2,273 | 54.3 | 3.34e-05 | 10.55 | 195.6 |
| `lm_exact` | MLP (smaller) | exact | 521 | 26.3 | 7.83e-05 | 21.41 | 284.2 |
| `modified_mlp` = `lm_auto` = `lm_woodbury` | Modified MLP | auto / Woodbury | 2,529 | 53.8 / 53.9 / 53.9 | 1.88e-04 | 33.98 | 370.5 |
| `lm_geodesic` | Modified MLP | auto + geodesic | 2,529 | 93.1 | 2.39e-04 | 40.03 | 424.8 |
| `lm_cg_nystrom` | Modified MLP | CG + Nyström | 2,529 | 184.3 | 4.11e-04 | 45.08 | 548.9 |
| `lm_cg_kfac` | Modified MLP | CG + K-FAC | 2,529 | 239.8 | 5.10e-04 | 83.94 | 646.3 |
| `lm_ntk_balance` | Modified MLP | auto + NTK | 2,529 | 59.9 | 1.53e-03 | 177.09 | 1,106.1 |
| `fourier_mlp` | Fourier MLP | auto | 3,201 | 37.8 | **1.13e-05** | 977.82 | 15,125.7 |

How far this can be read:

- **One seed, 25 steps, final period only.** Small differences, such as `rwf_mlp` against `mlp`, are not significant evidence.
- **Three rows are one result.** `modified_mlp`, `lm_auto` and `lm_woodbury` have identical losses and errors, because `auto` selects Woodbury here. They are merged above and do not count as independent confirmation.
- **`lm_exact` changes the network as well as the solver** (521 parameters), so it is not a clean solver comparison.
- **`fourier_mlp` overfits.** It has the lowest training loss and by far the worst error, which is why the production solvers select on held-out loss.
- **Production now uses `rwf_mlp`.** The v4 solvers of Sections 12 to 14 adopted the architecture that ranked first here. In the full 2D problem the change was mixed: the superseded single-seed `ModifiedMLP` run had a lower median surface error (1.44 against 2.15 bps) but a higher maximum (24.4 against 16.9 bps).
- **CG is slower at this size.** It pays off only for networks such as FiLM-PINO v3, where a dense solve is impractical.

---

## 19. Inverse Pricing & Surrender Free Boundary (`fair_fee_surface.py`, `free_boundary.py`)

### 19.1 Newton–IFT Fair-Fee Frontier

`solve_fair_fee_newton` solves $V(\alpha^*; p) = 1$ with Newton steps that fall back to bisection when they leave the bracket. The implicit function theorem then gives the local sensitivities without another solve:

$$\frac{d\alpha^*}{dp} = -\frac{\partial V / \partial p}{\partial V / \partial \alpha}, \qquad p \in \{g, \kappa, x_0, \rho_{Sv}\}.$$

If the trained fee range does not bracket the target, the closer endpoint is returned as unconverged. Nothing is extrapolated.

With `pino_4d_v4.pt`, $\kappa = 0.10$ and $\rho_{Sv} = -0.7$, **12 of 12** roots converged in at most **5** interior iterations (tolerance `1e-9`), in 0.78 s in total.

| Fair fee $\alpha^*$ (bps) | $x_0 = 60$ | $x_0 = 65$ | $x_0 = 70$ |
|---|---:|---:|---:|
| $g = 6\%$ | 193.72 | 193.81 | 191.66 |
| $g = 8\%$ | 202.96 | 202.88 | 200.21 |
| $g = 10\%$ | 217.22 | 216.76 | 212.44 |
| $g = 12\%$ | 239.21 | 238.57 | 232.84 |

Convergence refers to the network's root. A price error of 25 bps corresponds to about 5 to 6 bps of fee at $g = 6\%$, where $\partial V/\partial\alpha \approx -4.5$.

### 19.2 Surrender Boundary

`extract_surrender_boundary` scans wealth on $[0.05, 4]$ and bisects to the first point $w^*$ where surrender beats the best withdrawal, with $\gamma$ refined locally. For large wealth, surrender pays only if the remaining fees cost more than the penalty:

$$1 - e^{-\alpha (T - t_k)} > \kappa.$$

| Anniversary | Remaining fee drag | Penalty | Boundary in the 4D QVI-PINN |
|---:|---:|---:|---|
| $k = 1$ | 12.6% | 10% | Found at all 9 $(v, r)$ points |
| $k = 5$ | 7.2% | 10% | None found, as expected |

At $k = 1$, $a = 1$, $v = 0.04$ and $r = 0.03$, $w^* = 2.1347$. The local slopes are $\partial w^*/\partial v = +1.321$ and $\partial w^*/\partial r = -2.944$: higher variance delays surrender and higher rates bring it forward. The slopes are finite differences on a 3 × 3 grid. No independent 4D reference for the boundary exists.

---

## 20. Audit Resolution & Verification Status

The findings below come from [docs/v3_audit_report.md](v3_audit_report.md). All six have been addressed in code and re-run on CUDA. "Addressed" does not mean that every underlying weakness is gone.

| Finding | Resolution | What remains |
|---|---|---|
| **C1** 4D ratchet price biased high | Larger pool, three seeds, 300,000 CV paths, FD-policy lower bound and dual upper bound (Section 14.3) | The PINN price is still biased high and lies above the dual interval |
| **C2** Ratchet LM objective | Extra $1/\sqrt{n_b}$ removed (Section 14.2) | — |
| **C3** PINO v3 claimed as an improvement | Reworded as indistinguishable from v2, and v4 built as a separate model (Section 13.5) | v4 against v2 is borderline at 1.96 SE |
| **C4** Missing stochastic-rate variance | $D(T)$ added and checked against MC, plus an exact-curve HW1F model (Sections 15.2, 15.4) | Constant $\theta_r$ in the PDE solvers, synthetic data only |
| **C5** IFRS 17 premium and cohort edges | `w0 * notional` premium, covering edges, error on out-of-range values, separate new-business cohort (Section 17.3) | Synthetic portfolios, no acquisition costs |
| **C6** Violations hidden by the residual ranking | Worst violation per check is reported (Section 16.2) | 2D, 4D and 5D still **FAIL**, and are reported as such |

**Tests.** The final CUDA run reported `Ran 308 tests in 124.419s — OK`, that is, 308/308. This is a console result and is not stored in the JSON files. The tests check operators, identities, limits and small fits. They do not certify the accuracy of the trained checkpoints.

---

## 21. Known Modeling Caveats & Remaining Deferred Scope

1. **Point prices outside their intervals.** The plain 4D price (by 0.2 bps), the 5D price (by 19.7 bps), the seed-2026 4D ratchet price and PINO v4 Policy 1 all fall outside their 95% primal–dual intervals. For these, quote the interval.
2. **What the intervals cover.** They cover Monte Carlo sampling error only. Time stepping, state-grid interpolation and the finite action set are not included.
3. **Seeds.** Only the ratchet has several training seeds. Its spread of ±39.7 bps in the PINN price is far larger than its Monte Carlo error, so single-seed standard errors elsewhere understate the total uncertainty.
4. **PINO accuracy.** v4 has a median error of 24.7 bps on 20 contracts, relative to an LSM lower bound. The `"hw_gompertz"`, Woodbury and no-arbitrage comparisons are development findings without stored results.
5. **Product scope.** Still open are full 4D GLWB training, 5D stochastic mortality for the ratchet or GLWB, and a ratchet or GLWB PINO.
6. **Calibration.** No real market data has been fitted, and the PDE solvers use a constant $\theta_r$ (Section 15.5).
7. **Greeks.** The LM solvers fail the strict pointwise no-arbitrage checks in small regions (Section 16.2).
8. **Hedging.** The second-order hedge marks its straddle with a quadratic approximation and charges no cost on the option, bond or swap legs (Section 7.5).
9. **1-year forward BOF.** That test uses `1,000` outer scenarios (`40M` Period-2 evaluations in `8.01 s`, bootstrap SE `$22,718`), whereas the instantaneous `50,000`-scenario streaming run achieves `$3,278` (`1.35%` of SCR). Importance sampling has not been applied to the 1-year version.

Optional further runs are listed in [RUN_QUEUE.md](../RUN_QUEUE.md).

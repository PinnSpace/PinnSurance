# Mathematical foundations of PinnSurance

This companion separates the price of a contract under continuous dynamics, the price under the simulator's transition kernel, and the output of a finite numerical search. All three use the same anniversary dates. Source references are relative to `src/pinnsurance/`. Theorems concern real arithmetic and the stated probability laws.

## 1. Discrete-time information relaxation and conditional martingale centering

### Contract and filtration

Write $x^+=\max(x,0)$, $d=T/M$, $t_k=kd$, $\tau=t_k-t$ in period $k$, $G=gd>0$, $\alpha\ge0$ and $0\le\kappa\le1$. Wealth $w$, base $a$ and value are in units of the initial premium $A_0$. For GMWB define

$$
f(x)=x-\kappa(x-G)^+,\qquad
S(w,b)=w-\kappa(w-\min(G,b))^+,\qquad
P(w,a)=\max\{w,f(a)\}.
$$

At $t_k<T$, let $b=a$ for the plain contract and $b=\min\{\max(a,w),C\}$ for the ratchet with $0\le a\le C$. If $U$ denotes post-decision continuation, the pre-decision value is $H(w,b,z)$ with

$$
H(w,b,z)=\max\left\{S(w,b),\
\sup_{0\le\gamma\le b}
\left[f(\gamma)+U((w-\gamma)^+,b-\gamma,z)\right]\right\}.
$$

Surrender terminates the contract. Maturity pays $P$ directly, without a step-up. The pro-rata GLWB has a different feasible set and base update. The GMWB structural proofs below assume fixed $G$ and dollar-for-dollar base reduction.

See `specs.py:37-62`, `specs.py:234-294`, `models/fl_qvi_pinn.py:496-509`, `models/fl_ratchet_pinn.py:515-556`, `solvers/ratchet_dual.py:140-152` and `solvers/ratchet_dual.py:230-260`.

Let $h=d/n$ with $n=\max(1,\operatorname{round}(d\,n_{\rm yr}))$. Fix fitted functions and parameters independently of the valuation sample. Under the pricing law $\mathbb Q$, $\mathcal F_j$ contains these inputs, initial states, draws through the end of fine step $j-1$, and all actions already taken. At an anniversary the next step starts after the decision. An admissible policy uses only available information. For each path the next vector $\Delta B=\sqrt h\,Z$ is independent of $\mathcal F_j$, with $Z$ centered Gaussian and covariance

$$
\Sigma_3=
\begin{pmatrix}
1&\rho_{Sv}&\rho_{Sr}\\
\rho_{Sv}&1&\rho_{vr}\\
\rho_{Sr}&\rho_{vr}&1
\end{pmatrix},
\qquad \Sigma_4=\operatorname{diag}(\Sigma_3,1).
$$

Assume a positive definite Cholesky input and nonnegative diffusion scales and mean reversion speeds. In 2D only the equity driver remains. In 5D the fourth driver is independent. A correlated mortality driver below requires a compatible enlarged correlation matrix. Antithetic paths share opposite shocks. Their joint past may be included, but neither current shock may be revealed early. A fixed seed specifies a realization. The probability statements model fresh streams with the stated law, including any user-supplied shocks.

See `specs.py:68-133`, `sim/paths.py:45-96`, `sim/paths.py:213-239`, `sim/paths.py:434-440`, `sim/paths.py:507-535` and `solvers/dual_bounds.py:942-962`.

### Transition kernel and reward

Use raw coordinates $\tilde v,\tilde\mu$, visible coordinates $v=\tilde v^+$, $\mu=\tilde\mu^+$ and write $E_j$ for conditional expectation given $\mathcal F_j$. Put $\sigma=\sqrt v$ or take the constant Black–Scholes volatility and $v=\sigma^2$. Define

$$
\begin{aligned}
X&=\exp(\sigma\Delta B_S-vh/2), & R_S&=e^{rh}X, &
F&=w e^{(r-\alpha)h}, & w'&=FX,\\
\tilde v'&=\tilde v+\kappa_v(\theta_v-v)h+\xi\sqrt v\,\Delta B_v,\\
\tilde\mu'&=\tilde\mu+\kappa_\mu(\bar\mu_0 e^{b_\mu t}-\mu)h
                 +\sigma_\mu\sqrt\mu\,\Delta B_\mu,\\
r'&=\theta_r+(r-\theta_r)e^{-\kappa_r h}
       +\sigma_r s_{\rm OU}\Delta B_r,\qquad
s_{\rm OU}=\sqrt{\frac{1-e^{-2\kappa_r h}}{2\kappa_r h}} .
\end{aligned}
$$

The gross index multiplies by $R_S$ and the base stays fixed. The small-speed branch $\kappa_r\le10^{-12}$ uses $r'=r+\sigma_r\Delta B_r$. Raw negative CIR states persist within a period. The simulator records positive parts and resets the raw coordinates to those positive parts at the period boundary. Thus the visible state alone need not be Markov on the fine grid. The OU endpoint has the exact marginal Gaussian transition. The joint Euler coupling and the left sum $\sum_j r_jh$ specify the discrete model.

Take $\lambda=\mu$ in 5D. With deterministic mortality use $\lambda=\ell(t+h/2)$, where $\ell(t)=0.004\exp(0.085(x_0-60+t))$. Without a resolved age use the positive part of the constant mortality rate in 2D and zero in 4D. Define $q=e^{-\lambda h}$, $p=1-q$, $D=e^{-rh}q$. Starting with $D_0^{\rm loc}=1$ in each period, update

$$
B_j=\frac p2(w+e^{-rh}w'),\qquad
D_{j+1}^{\rm loc}=D_j^{\rm loc}D,\qquad
B^{\rm period}=\sum_jD_j^{\rm loc}B_j .
$$

Mortality is integrated through survival weights. No death indicator is drawn. For the full state $x$ and update $x'=\Psi_j(x,Z)$ above, the exact one-step Markov operator, discrete generator and discounted reward operator are

$$
K_j u(x)=\int u(\Psi_j(x,z))\,dN_\Sigma(z),\qquad
\mathcal A_{h,j}u=\frac{K_j u-u}{h},\qquad
\mathcal T_j u=E_j B_j+D K_j u .
$$

Here $N_\Sigma$ is the centered normal law of the applicable dimension. The killed generator is $(D K_j-I)/h$ with source $E_j B_j/h$. For time-dependent functions $K_j$ evaluates the next time slice. Anniversary maps act separately. Linearity in starting wealth explains the stored `unit_death_pv` and `w_ratio`.

See `specs.py:218-231`, `sim/paths.py:55-64`, `sim/paths.py:248-295`, `sim/paths.py:301-400`, `sim/paths.py:536-587` and `sim/paths.py:605-704`.

### Theorem 1. Centered fine-step innovations

For finite left states define

$$
m_1=X-1,\qquad m_2=m_1^2-(e^{vh}-1),\qquad
(\eta_v,\eta_r,\eta_\mu)
=(\xi\sqrt v\,\Delta B_v,\ \sigma_r s_{\rm OU}\Delta B_r,\
  \sigma_\mu\sqrt\mu\,\Delta B_\mu).
$$

Each innovation, $B_j-E_jB_j$, and each mixed innovation below has conditional mean zero. With predictable Greek estimates the base part of the period penalty sums the following increments, omitting unavailable terms. Write $D_j^0=D_j^{\rm loc}$ and $D_j^1=D_j^0 D$.

$$
\begin{aligned}
\Delta M_j={}&D_j^1\left(
 \widehat\Delta Fm_1+\tfrac12\widehat\Gamma F^2 m_2+
 \widehat V_v\eta_v+\widehat V_r\eta_r+\widehat V_\mu\eta_\mu\right)
 +D_j^0\,\tfrac p2\,w e^{-\alpha h}m_1 .
\end{aligned}
$$

For any finite sum of terms $A_j U_j$ here and below, require $A_j$ predictable and $\sum_j E[|A_j|E_j|U_j|]<\infty$ including any past discount and exposure. A sufficient condition for square integrability is $\sum_j E[A_j^2 E_j U_j^2]<\infty$. For example $E_j m_1^2=e^{vh}-1$ and $E_jm_2^2=e^{6vh}-4e^{3vh}+6e^{vh}-3-(e^{vh}-1)^2$. Finite one-step moments at fixed state do not establish unconditional moment bounds for a random variance or unbounded Greeks.

**Proof.** The normal moment generating function gives $E_j X^u=\exp((u^2-u)vh/2)$. Substitution at $u=1,2$ gives the two zero means. Expanding the fourth power gives the stated second moment of $m_2$. Each $\eta_i$ is a predictable multiple of a centered normal. The OU variance is $\sigma_r^2\int_0^h e^{-2\kappa_r u}\,du=\sigma_r^2h s_{\rm OU}^2$. The scale itself is deterministic. Substitution in $B_j$ yields

$$
E_jB_j=\tfrac p2w(1+e^{-\alpha h}),\qquad
B_j-E_jB_j=\tfrac p2w e^{-\alpha h}m_1 .
$$

In particular $E_j[B_j+D w']=w$ at $\alpha=0$. Iterated conditioning proves the corresponding hold-only period identity. The predictable multipliers and integrability assumption make the partial sums true martingales.

For the mixed terms, differentiate
$E_j[X e^{u\Delta B_i}]=\exp(u\rho_{Si}\sigma h+u^2h/2)$ at zero. Since $E_j\Delta B_i=0$, the following quantities are centered exactly for the simulated Gaussian coupling.

$$
\begin{aligned}
J_i&=m_1\Delta B_i-\rho_{Si}\sqrt v\,h,\\
J_v^{\rm raw}&=m_1\eta_v-\rho_{Sv}\xi v h,\\
J_r&=m_1\eta_r-\rho_{Sr}\sigma_r s_{\rm OU}\sqrt v\,h,\\
J_\mu^{\rm raw}&=m_1\eta_\mu-\rho_{S\mu}\sigma_\mu\sqrt{v\mu}\,h .
\end{aligned}
$$

Thus a wealth–factor Hessian term using centered raw shocks carries $D_j^1 F\widehat V_{wi}J_i^{\rm factor}$, where $J_i^{\rm factor}$ is the corresponding last-three-row quantity. For the implemented mortality driver $\rho_{S\mu}=0$. For a *continuous* OU stochastic convolution driven by correlated Brownian motions, the covariance with $\Delta B_S$ is instead $\rho_{Sr}\sigma_r\int_0^h e^{-\kappa_r u}\,du$. Gaussian tilting multiplies this covariance by $\sqrt v$ for frozen equity volatility. Substituting that integral for $h s_{\rm OU}$ would miscenter the simulated mixed product. For observed positive parts use Theorem 13. $\square$

The penalty replays the shocks, including those hidden by censored CIR endpoints, and reconstructs wealth from the gross index and elapsed fee. With starting grid coordinate $x$ the left wealth is $w=L_j x$, where $L_j$ is known at step $j$. Hence $w\partial_w V_i=x\partial_x V_i$. The code approximates the right side by `torch.gradient` across the starting grid, adding $\pm1\%$ neighbors for a singleton positive start. Substitution into the mixed coefficient preserves predictability even for an inaccurate derivative. This requires distinct stencil nodes. Nonfinite Greeks are zeroed or raise in strict mode. See `solvers/dual_bounds.py:942-962`, `solvers/dual_bounds.py:983-1025` and `solvers/dual_bounds.py:1046-1139`.

### Theorem 2. Exact final-substep lognormal hedge

On the last fine step let $K=f(a)$, $u=\sqrt{vh}$ and, for $FKu>0$, let

$$
d_1=\frac{\log(F/K)+u^2/2}{u},\qquad d_2=d_1-u,\qquad
A=F\Phi(d_1)+K\Phi(-d_2).
$$

Here $\Phi,\phi$ are the standard normal CDF and density. If $FKu=0$ take $A=\max(F,K)$. Under the integrability condition of Theorem 1 the terminal innovation

$$
\Delta M_{\rm last}=D_j^0\left[B_j-E_jB_j+D\{\max(FX,K)-A\}\right]
$$

is a martingale difference. Subtracting it leaves the exact conditional value of that step.

**Proof.** For $Z_S=\Delta B_S/\sqrt h$, $FX>K$ iff $Z_S>-d_2$ in the nondegenerate case. Completing the square gives $e^{uz-u^2/2}\phi(z)=\phi(z-u)$. Integration above the threshold gives $F\Phi(d_1)$ and the complementary constant payoff contributes $K\Phi(-d_2)$. The degenerate cases follow directly. Hence the residual equals $D_j^0(E_jB_j+DA)$ pathwise. Integrability follows, for example, from $E[D_j^0(E_j B_j+D(F+K))]<\infty$. $\square$

The plain Itô solver enables mixed terms and this replacement by default. The last step retains the death innovation once and skips all Greek terms. See `solvers/dual_bounds.py:965-982`, `solvers/dual_bounds.py:1084-1097`, `solvers/dual_bounds.py:1160-1167` and `solvers/dual_bounds.py:1379-1387`. The shared helper defaults to both flags off. The ratchet call in `solvers/ratchet_dual.py:130-152` pays the realized terminal amount directly. A pro-rata GLWB would require its own strike. The lognormal calculation applies to a single frozen step, with no assumption of lognormality across a stochastic-volatility year.

## 2. Numerical dual limitations and signed errors

### Theorem 3. Weak duality under information relaxation

Let $\Pi$ be the adapted policies and $Y^\pi$ their integrable time-zero discounted payouts under a fixed law. Suppose $E M^\pi=0$ for every $\pi\in\Pi$. The relaxed feasible set $\mathcal P(\omega)$ may use future draws and contains the realized decisions of each adapted policy almost surely. Assume a measurable integrable supremum, or use a measurable essential supremum that dominates every adapted payoff. Then

$$
U_h=E\left[\sup_{\pi\in\mathcal P(\omega)}(Y^\pi-M^\pi)\right]
\ \ge\ V_h^*=\sup_{\pi\in\Pi} E Y^\pi .
$$

**Proof.** For each fixed adapted policy, the random supremum dominates $Y^\pi-M^\pi$. Take expectations, use centering, then take the supremum over adapted policies. No centering is required along the maximizing clairvoyant sequence. In discrete time, multiply each local period penalty by the past discount-survival product and the indicator of an active contract. Both are predictable, so Theorems 1–2 and the tower property apply. In continuous time the same inequality holds with $V^*$ for the continuous law, for example with $M^\pi=\int_0^T H_t^\pi\,dW_t$ against independent Brownian coordinates, predictable $H^\pi$ and $E\int_0^T\|H_t^\pi\|^2dt<\infty$. The Itô isometry and approximation by simple predictable processes give mean zero. A pathwise relaxation of these integrals requires jointly defined versions or the essential-supremum formulation. $\square$

**Nested implementation.** For a post-action state define $Y_k(w,a)=w u_k+D_k\widehat V_k^-(wR_k,a,z_k)$, where $u_k$ is the unit death PV, $R_k$ the fee-adjusted period multiplier and $D_k$ the period discount including survival. The penalty is $Y_k^{\rm out}-m^{-1}\sum_{l=1}^mY_k^{(l)}$. It is centered when the conditional mixture law of the inner transitions equals the outer law. Indeed conditional integration of the sum against that mixture gives $E_{k-1}Y_k^{\rm out}$. Independence among branches is unnecessary. For the ideal bridge, write $e=\mathbf1/\sqrt n$. The equity normal vector is $(I-ee^\top)\eta+eZ_{\rm tot}$ with independent standard normal $\eta$ and a scalar drawn across equal-probability normal strata. Uniform mixing restores a standard normal scalar independent of the orthogonal component. Symmetric pairing preserves the mixture. The implementation clips uniforms at $10^{-12}$ and $1-10^{-12}$, so exact equality of continuous laws describes the ideal transform. Finite inner sampling also leaves noise with a perfect value oracle. See `solvers/dual_bounds.py:400-470` and `solvers/dual_bounds.py:603-723`.

### Theorem 4. Failure of a numerical upper envelope and gap decomposition

Neither shape-preserving cubic interpolation nor finite maximization guarantees that the computed relaxed expectation dominates $V_h^*$. Let $L_h=E Y^{\pi_0}$ for a fixed feasible policy. Define $U_{h,\Gamma}$ by restricting the exact relaxed problem to feasible candidate actions at each state, before any state interpolation. For adaptive refinement one may freeze the feasible candidate rule, including its dependence on the relaxed path. Let $\bar U$ be the expectation of the implemented computation. Define

$$
\begin{aligned}
\mathrm{regret}&=V_h^*-L_h\ge0,&
\mathrm{slack}&=U_h-V_h^*\ge0,\\
b_{\rm action}&=U_{h,\Gamma}-U_h\le0,&
b_{\rm grid}&=\bar U-U_{h,\Gamma},\\
\varepsilon_U&=\widehat U-\bar U,&
\varepsilon_L&=\widehat L-L_h .
\end{aligned}
$$

Then

$$
\boxed{\widehat U-\widehat L
=\mathrm{regret}+\mathrm{slack}+b_{\rm grid}+b_{\rm action}
+\varepsilon_U-\varepsilon_L .}
$$

**Proof.** On the nodes $0,1,2$ let $f_0(x)=x^2$. The secants are $1,3$. The middle PCHIP derivative is their harmonic mean $3/2$ and the right derivative is $(3\cdot3-1)/2=4$. The unit-cell cubic Hermite midpoint is

$$
I_{\rm PCHIP}f_0(1.5)=\frac{1+4}{2}+\frac{3/2-4}{8}
=\frac{35}{16}=2.1875<2.25=f_0(1.5).
$$

The left endpoint derivative is zero, giving $I_{\rm PCHIP}f_0(0.5)=1/2-(3/2)/8=5/16>1/4$. Even exact nodal values permit both signs. For any action criterion $Q$,

$$
\max_{\gamma\in\Gamma_h}Q(\gamma)\le\sup_{\gamma\in[0,b]}Q(\gamma).
$$

For $Q(\gamma)=-(\gamma-c)^2$ and $c\in[0,b]\setminus\Gamma_h$ the loss is $\operatorname{dist}(c,\Gamma_h)^2>0$. In a deterministic single-decision problem the exact relaxation can have zero slack, so this loss alone invalidates an upper bound. Restricting complete feasible sequences gives the sign of $b_{\rm action}$. Adding and subtracting $\bar U,U_{h,\Gamma},U_h,V_h^*,L_h$ proves the identity. $\square$

This ordering assigns interpolation, domain truncation, tail extrapolation, tolerances and any other remaining numerical changes to $b_{\rm grid}$. It gives no sign for the change from refining a grid inside a nonlinear interpolated recursion. The plain solver interpolates pre-decision surfaces and post-action values. The ratchet solver evaluates the decision at realized wealth and interpolates post-action continuation. Both search finite sets. See `specs.py:331-390`, `solvers/dual_bounds.py:726-767`, `solvers/dual_bounds.py:845-939`, `solvers/dual_bounds.py:1401-1440`, `solvers/ratchet_dual.py:38-61` and `models/fl_ratchet_pinn.py:558-592`.

With $\delta_h=V_h^*-V^*$ the endpoint errors are

$$
\widehat L-V^*=\delta_h-\mathrm{regret}+\varepsilon_L,\qquad
\widehat U-V^*=\delta_h+\mathrm{slack}+b_{\rm action}+b_{\rm grid}+\varepsilon_U .
$$

The common weak discretization error cancels in the gap. Its sign and rate require separate analysis of the SDE, survival and cash-flow quadrature under optimization. A bound uniform over a common policy class suffices because $|\sup J_h-\sup J|\le\sup|J_h-J|$. The identity assumes matching kernels, contract terms and mortality conventions. Any systematic bias of the primal estimator must also be separated from $\varepsilon_L$ before interpreting it as sampling error.

The interval $[\widehat L-1.96\,{\rm SE}_L,\widehat U+1.96\,{\rm SE}_U]$ is a **sampling-only numerical primal-dual bracket**. With calibrated marginal normal approximations the two adverse tails total at most approximately $5\%$ by the union bound. This covers sampling uncertainty about the numerical endpoints. To enclose $V^*$ as well, for example, if $|\delta_h|\le d_h$ and $b_{\rm action}+b_{\rm grid}\ge-b_h$, lower the left endpoint by $d_h$ and raise the right by $d_h+b_h$. No such bounds follow from a small observed gap. With common random numbers, gap variance includes $-2\operatorname{Cov}(\widehat U,\widehat L)$. The quadrature sum in the summary assumes zero covariance. In basis points `mean_gap_bps` is $10^4(\widehat U-\widehat L)$, whereas `gap_bps` is the signed width of the sampling interval. See `solvers/dual_bounds.py:1482-1486`, `solvers/dual_bounds.py:1451-1454`, `solvers/dual_bounds.py:1516-1537` and `solvers/ratchet_dual.py:155-163`.

## 3. Depleted accounts, shape restrictions and wealth asymptotics

### Theorem 5. Exact depleted-account recursion and slope merging

Consider the GMWB in 2D or 4D with deterministic hazard, fixed $G$, bounded base $0\le a\le A$ and finite discounted expectations. Set $J=\lceil A/G\rceil$, $l_j(a)=\min\{G,(a-jG)^+\}$ for $0\le j<J$. At zero wealth,

$$
Z_k(\tau,a,r)=V(t_k-\tau,0,a,r)
  =\sum_{j=0}^{J-1}s_{k,j}(\tau,r)\,l_j(a),\qquad
s_{k,0}\ge\cdots\ge s_{k,J-1}\ge0 .
$$

At $\tau=0$ use the pre-decision trace. Suppress $r$ in 2D. The default ratchet cap $A=2$ and $G=0.10$ give **20 slopes**. The default plain domain $A=1$ needs ten. The count measures the base domain in units of $G$, independently of the number of dates.

**Proof.** Zero wealth is absorbing and pays no death benefit. The ratchet leaves the base unchanged, surrender pays zero and maturity gives $f(a)$, whose slope vector is $p=(1,1-\kappa,\ldots,1-\kappa)$. Between dates each coefficient evolves by the same positive linear operator

$$
s_{k,j}(\tau,r)=
E_{t,r}\!\left[e^{-I-\Lambda(t,\tau)}s_{k,j}(0,R)\right],\quad
t=t_k-\tau,\quad
I=\int_t^{t_k}r_u\,du,\quad R=r_{t_k},\quad
\Lambda(t,\tau)=\int_t^{t_k}\lambda(u)\,du .
$$

The operator preserves the ordering and signs. Only the marginal rate process enters because the payoff and the future base decisions at zero wealth require no equity or variance state, and rates evolve autonomously. At an earlier anniversary the continuation slopes are $c_j=s_{k+1,j}(d,r)$. The optimization becomes

$$
\max_{x+y=a,\ x,y\ge0}\left\{\sum_j p_j l_j(x)+\sum_j c_j l_j(y)\right\}.
$$

Relax the prefix constraint within each list and allow independent cells of capacity $G$ and total allocation $a$. Moving any available mass from a lower slope to a higher unfilled slope increases the objective. Filling the combined list in descending order is therefore optimal. Each input list is decreasing in the weak sense. Resolving ties in prefix order makes the relaxed allocation feasible in each original list. Its immediate-list allocation is an optimal withdrawal, including any fractional last cell. Retain the first $J$ merged slopes to form $s_{k,j}(0,r)$. Extending the last cell to width $G$ is harmless since each list receives at most $a\le A$. This proves the recursion and concavity by induction. $\square$

**Exact propagation.** In 2D multiply each slope by $e^{-r\tau-\Lambda(t,\tau)}$, where $\Lambda=\lambda\tau$ for a constant hazard and $\Lambda=(\ell(t+\tau)-\ell(t))/0.085$ for Gompertz. For 4D let $k_r=\kappa_r>0$, $B=(1-e^{-k_r\tau})/k_r$, $B_2=(1-e^{-2k_r\tau})/(2k_r)$. Solving the linear OU equation and integrating it gives the following jointly Gaussian law.

$$
\begin{aligned}
m_R&=\theta_r+(r-\theta_r)e^{-k_r\tau},&
m_I&=\theta_r\tau+(r-\theta_r)B,\\
R-m_R&=\sigma_r\int_0^\tau e^{-k_r(\tau-u)}\,dW_u^r,&
I-m_I&=\sigma_r\int_0^\tau\frac{1-e^{-k_r(\tau-u)}}{k_r}\,dW_u^r,\\
V_R&=\sigma_r^2 B_2,&
V_I&=\frac{\sigma_r^2}{k_r^2}(\tau-2B+B_2),&
K_{IR}&=\frac{\sigma_r^2}{k_r}(B-B_2).
\end{aligned}
$$

Here $V_R,V_I$ denote variances only in this calculation. The last row follows by integrating the squared kernels and their product. At zero speed the means are $r,r\tau$ and the variances and covariance are $\sigma_r^2(\tau,\tau^3/3,\tau^2/2)$ in the same order. Exponential tilting gives, for $Z\sim N(0,1)$,

$$
E[e^{-I-\Lambda}c(R)]
=e^{-\Lambda-m_I+V_I/2}
E\!\left[c(m_R-K_{IR}+\sqrt{V_R}Z)\right].
$$

Indeed the joint Gaussian moment generating function at $(-1,u)$ is $e^{-m_I+V_I/2}\exp(u(m_R-K_{IR})+u^2V_R/2)$. Uniqueness of the tilted law proves the identity for all integrable $c$. Ignoring the covariance generally changes the price.

For the **simulated** kernel replace $I$ by $I_h=h\sum_{i=0}^{n-1}r_i$ and $\Lambda$ by the corresponding midpoint sum over $\tau=nh$. Write $d_r=e^{-k_r h}$, $s=\sigma_r s_{\rm OU}\sqrt h$. Then $m_{I_h}=h\sum_{i=0}^{n-1}[\theta_r+(r-\theta_r)d_r^i]$. Iterating the rate recursion gives innovation coefficients $s d_r^{n-l}$ in $R$ and $hs\sum_{m=0}^{n-l-1}d_r^m$ in $I_h$ for draws $l=1,\ldots,n$, with empty sum zero. Their squared norms and dot product give the discrete variances and covariance for the same tilt. Use $d_r=1$ in the small-speed branch. In particular at one step the simulated integral is known at the left endpoint.

**Table implementation.** `DepletedGMWBDP` uses the left sum for rates and analytical survival $e^{-\Lambda}$ for both dimensions. The latter differs slightly from the simulator's Gompertz midpoint rule. Appending a step sends $(I,R)$ to $(I+hR,\theta_r+d_r(R-\theta_r)+sZ)$ with independent standard normal $Z$. Taking variances and covariance gives precisely

$$
(V_I,V_R,K_{IR})\mapsto
(V_I+2hK_{IR}+h^2V_R,\ d_r^2 V_R+s^2,\ d_r(K_{IR}+hV_R)).
$$

For $\tau=\delta+nh$, $0\le\delta<h$, prepend a step of length $\delta$. If the remaining $n$ steps have mean sensitivities $B_n=h\sum_{i=0}^{n-1}d_r^i$ and $d_r^n$, the first shock adds $s_\delta^2(B_n^2,d_r^{2n},B_n d_r^n)$ to the moment triple, with $s_\delta$ the OU endpoint standard deviation. The mean sensitivities become $\delta+B_n e^{-\kappa_r\delta}$ and $d_r^n e^{-\kappa_r\delta}$, using unit decay at small speed. See `models/fl_ratchet_pinn.py:248-325`.

For rate knots $x_i$, slopes $u_i=(c_{i+1}-c_i)/(x_{i+1}-x_i)$ and a tilted normal $Y\sim N(m,s^2)$, the flat-tailed linear interpolant satisfies

$$
E[\widetilde c(Y)]=c_0+\sum_i u_i\{A(x_i)-A(x_{i+1})\},\qquad
A(x)=(m-x)\Phi((m-x)/s)+s\phi((m-x)/s).
$$

Indeed each cell contributes its slope times the difference of two positive parts. Theorem 13 gives their expectations, with the deterministic limit at $s=0$. Differentiating gives $\partial_m A(x)=\Phi((m-x)/s)$, hence the propagated rate derivative is the discounted mean derivative times $\partial_r m_R$ minus the propagated slope times $\partial_r m_I$. Stable merging carries the selected derivative at a tie. The implementation floors $s$ at $10^{-14}$ and may interpolate derivative tables separately. Exact integration of the interpolant leaves rate-grid and boundary errors, and interpolated derivatives can differ from derivatives of the interpolant. Base interpolation is exact within the slope representation. The code uses $\lceil A/G-10^{-9}\rceil$ with a minimum of one to guard floating-point lattice endpoints. See `models/fl_ratchet_pinn.py:210-241` and `models/fl_ratchet_pinn.py:327-448`.

The ratchet solver substitutes this table near zero wealth and adds the candidates $(b-jG)^+$, which capture the depleted objective's continuation kinks. The plain FL solver uses a boundary PDE residual. Stochastic mortality would require conditioning on its state as well. See `models/fl_ratchet_pinn.py:531-540`, `models/fl_ratchet_pinn.py:1277-1304`, `models/fl_ratchet_pinn.py:1459-1479` and `models/fl_qvi_pinn.py:618-630`.

### Theorem 6. Plain GMWB monotonicity and wealth convexity

Assume finite values, nonnegative cash flows, exogenous factor dynamics, nonnegative wealth multipliers independent of initial wealth and base, and nonnegative discount and survival factors. For the exact plain GMWB, value is nondecreasing in $w$ and $a$ and convex in $w$ at fixed $(a,z)$. Hence $\Delta=V_w\ge0$, $\Gamma=V_{ww}\ge0$ and $V_a\ge0$ wherever the corresponding classical derivatives exist. The second wealth derivative is a nonnegative measure in the distributional sense.

**Proof.** Maturity is the maximum of two affine functions of wealth and is nondecreasing in base. Between decisions, conditional on an exogenous path, pre-decision wealth is $Rw$ with $R\ge0$ and the accumulated death benefit is linear with nonnegative slope. Composition, positive weighting and expectation preserve all three properties. At a decision and fixed $\gamma$, the map $w\mapsto(w-\gamma)^+$ is convex and nondecreasing. Composing it with nondecreasing convex continuation preserves convexity. The supremum $B(w,a)$ over the common action set $[0,a]$ preserves both wealth properties. A larger $a$ keeps every old action feasible and increases its post-action base. Thus $B$ is nondecreasing in $a$.

The surrender payoff alone is concave. Set $m=\min(G,a)$ and $L(w)=(1-\kappa)w+\kappa m$. For $w\le m$, withdrawing $m$ gives at least $m$, while $S(w,a)=w\le L(w)\le m$. For $w\ge m$, $S(w,a)=L(w)$. Consequently $\max(B,S)=\max(B,L)$ everywhere. The affine branch is nondecreasing in wealth and base, completing the induction. The monotone one-sided wealth slopes of a convex function give the asserted distributional sign. $\square$

These conclusions concern the exact Bellman operator. A state-dependent candidate set can defeat the common-action argument. The sampled hinges in `models/fl_qvi_pinn.py:601-616` penalize violations at the selected points.

### Theorem 7. Slope jumps of the capped ratchet

At an interior anniversary let $0<a<C$ and fix $z$. Suppose the optimized function $H$ before substituting the ratchet is continuously differentiable near $(a,a)$ and $(C,C)$. With $[D]_{x}=D(x+)-D(x-)$,

$$
[V_w]_{w=a}=H_b(a,a),\qquad [V_w]_{w=C}=-H_b(C,C).
$$

The base derivative at the cap can be read from the interior. A strictly positive $H_b(C,C)$ rules out global wealth convexity.

**Proof.** The three expressions for pre-decision value are $H(w,a)$, $H(w,w)$ and $H(w,C)$. Their derivatives are $H_w$, $H_w+H_b$ and $H_w$. Taking the traces proves the jumps. Larger bases preserve feasible actions and post-action base order, including at every future step-up, so $H_b\ge0$ by backward induction. A downward jump contradicts monotonicity of convex slopes.

Strict failure occurs even with one remaining period. Take $r=\alpha=\kappa=\lambda=0$ and a nondegenerate lognormal multiplier $X$ of mean one. On $[0,\min(w,b)]$ the criterion $\gamma+E\max((w-\gamma)X,b-\gamma)$ is convex in $\gamma$ and maximized at an endpoint. For $w<b$ the remaining actions yield $b$. At $w=b=C$ holding gives $C E\max(X,1)>C$, strictly dominating the other endpoint and surrender. By continuity it wins nearby, so $H=E\max(wX,b)$ has $H_b(C,C)=\Pr(X<1)>0$ by dominated differentiation. $\square$

At a branch tie use directional derivatives of the active envelope. The jump formulas require the stated regularity. The cap can be inactive or the base worthless, and diffusion may smooth a kink away from the anniversary. The ratchet loss omits the global gamma constraint in `models/fl_ratchet_pinn.py:1517-1527`.

### Theorem 8. Ratchet dominance and option-value bounds

For matched GMWB terms, dates, market paths and initial base $a\le C$, the exact ratchet value $V_R^*$ dominates the plain value $V_P^*$. Given simultaneous valid bounds $L_i\le V_i^*\le U_i$ for the same law,

$$
V_R^*-V_P^*\in [L_R-U_P,\ U_R-L_P]\cap[0,\infty).
$$

**Proof.** Run a shadow plain contract on the same observations. The ratchet can take its actions because a step-up preserves or increases the ordered base and equal withdrawals preserve that order. Wealth paths and death payments agree up to stopping. Withdrawal cash flows agree, while surrender and maturity are nondecreasing in base. The constructed adapted ratchet policy therefore dominates the plain policy pathwise. Take expectations and suprema. Subtraction of the simultaneous inequalities gives the interval. If $e_i=V_i^*-L_i$, then $L_R-L_P=V_R^*-V_P^*+e_P-e_R$, which exceeds the option value whenever $e_P>e_R$. $\square$

Section 2 applies to each estimated endpoint. Joint coverage requires calibration across both contracts. The coupling uses the step-up before decision and the common maturity rule in `solvers/ratchet_dual.py:230-260`.

### Theorem 9. Mortality-consistent leading wealth coefficient

Assume bounded bases and withdrawals, finitely many decisions, integrable discounted payments and a true martingale discounted gross equity index. Use continuous dynamics with $z=(v,r,\mu)$, omitting absent coordinates. Write $b_i$ for the factor drifts of Section 1, $a_i=(\xi\sqrt v,\sigma_r,\sigma_\mu\sqrt\mu)_i$ and $\rho_{ij}$ for driver correlations. Define

$$
\begin{aligned}
\mathcal L_z^{\mathbb Q}u
&=\sum_i b_i u_i+\tfrac12\sum_{i,l}\rho_{il}a_i a_l u_{il},\\
\mathcal L_z^S u
&=\mathcal L_z^{\mathbb Q}u+
 \rho_{Sv}\xi v u_v+\rho_{Sr}\sigma_r\sqrt v\,u_r+
 \rho_{S\mu}\sigma_\mu\sqrt{v\mu}\,u_\mu .
\end{aligned}
$$

The leading coefficient $C_k(\tau,z)=\lim_{w\to\infty}V(t_k-\tau,w,a,z)/w$ is independent of bounded $a$. With classical regularity in the interior it satisfies

$$
\boxed{\partial_\tau C_k=\mathcal L_z^S C_k-(\alpha+\lambda)C_k+\lambda},\qquad
C_M(0,z)=1,\qquad
C_k(0,z)=\max\{C_{k+1}(d,z),1-\kappa\}\quad(k<M).
$$

Here $C_k$ denotes a coefficient, distinct from the cap $C$. In the shorter notation $C_\tau=\mathcal L_z C-(\alpha+\lambda)C+\lambda$, the generator is under the **equity numeraire**. The last drift shift vanishes for the implemented independent mortality driver.

**Proof.** At maturity the remainder above $w$ lies in $[0,A]$. If post-decision value is $c(z)w+O_z(1)$ uniformly over bounded bases and all $w\ge0$, then replacing $w$ by $(w-\gamma)^+$ changes the linear part by at most $|c(z)|A$. Immediate cash and the surrender intercept are bounded by $A$. Taking the maximum preserves a bounded remainder and gives the displayed slope recursion. Between decisions the discounted remainder stays bounded in wealth by the expectation of its bound. For the finite horizon assume these propagated bounds integrable, as holds with bounded bases, nonnegative hazards and fees, and Gaussian OU discounts with finite exponential moments. In fact the slope below stays in $[0,1]$ by induction.

Let $S_t^{\rm eq}$ denote the gross index. Its relative discounted increment $L_u=e^{-\int_t^{t+u}r_sds} S_{t+u}^{\rm eq}/S_t^{\rm eq}$ defines the density of $\mathbb Q^S$ on each future slice. The wealth multiplier is $e^{-\alpha u}S_{t+u}^{\rm eq}/S_t^{\rm eq}$. Dividing the discounted survival and death payments by starting wealth and using the density separately at each payment time gives

$$
C_k(\tau,z)=E^S_{t,z}\left[
 e^{-A_\tau} C_k(0,z_{t_k})
 +\int_0^\tau e^{-A_u}\lambda_{t+u}\,du\right],\qquad
A_u=\int_0^u(\alpha+\lambda_{t+s})\,ds .
$$

Nonnegativity permits the integral exchange. Replacing the terminal coefficient by one and $\lambda$ in the integrand by $\alpha+\lambda$ yields one. The Brownian drift shift is $dB_i=dB_i^S+\rho_{Si}\sqrt v\,dt$ by the density exponential, giving the stated generator. Conditioning over a short initial interval and applying Itô's formula to $e^{-A_u}C_k(\tau-u,z_{t+u})$ cancels the source precisely when the displayed PDE holds. Equivalently the wealth–factor cross terms in the original generator applied to $wC_k$ give $w\sum_i\rho_{Si}\sqrt v\,a_i C_{k,i}$. This proof identifies the leading ratio without differentiating an uncontrolled remainder. For convex plain value the limiting delta equals the ratio limit by the secant bounds. $\square$

For constant $\lambda$ and constant end slope $s$, the result is $s e^{-(\alpha+\lambda)\tau}+\lambda(1-e^{-(\alpha+\lambda)\tau})/(\alpha+\lambda)$ with its continuous zero-rate limit. At zero mortality one recovers $s_M=1$, $s_k=\max(s_{k+1}e^{-\alpha d},1-\kappa)$ and $s_k e^{-\alpha\tau}$. The discrete one-step coefficient instead propagates as $q e^{-\alpha h}E_j[X C_{\rm next}]+p(1+e^{-\alpha h})/2$ by Section 1. Under mortality the zero-hazard slope is generally an approximation. The baseline residual $\lambda(B-w)$ for a linear baseline $B$ makes the discrepancy explicit.

See `specs.py:297-328`, `models/fl_qvi_pinn.py:200-215`, `models/fl_qvi_pinn.py:385-432`, `models/qvi_pinn.py:769-781`, `models/fl_ratchet_pinn.py:1048-1118` and `models/fl_ratchet_pinn.py:1963-1984`.

## 4. Cross-fitted opposite-fold control-variate inference

For a fixed admissible policy denote the discounted payoff by $Y$. At the start of period $k$ let $I_k$ indicate an active contract and $D_{<k}$ be the accumulated past discount including survival. Define the vector

$$
X=\sum_k I_k D_{<k}
\begin{pmatrix}w_k\\(w_k-a_k)^+\\(w_k-C)^+\end{pmatrix}
\left(R_{S,k}e^{-\sum_{j\in k}r_jh}-1\right).
$$

Use post-decision starting states and the gross period index ratio $R_{S,k}$. Omit the last exposure for plain GMWB. The gross discounted ratio is a product of the $X$ multipliers of Section 1. Successive conditioning gives conditional mean one. Thus these integrable controls have mean zero. Weighting by *future* stochastic survival would require a new centering argument.

See `solvers/lsm.py:771-802`, `solvers/lsm.py:923-997`, `solvers/ratchet_dual.py:213-226` and `solvers/ratchet_dual.py:262-286`.

### Theorem 10. Unbiasedness and the exact cost of estimating control coefficients

Condition on independent policy training. Treat each antithetic pair average of $(Y,X)$ as one observation. Suppose the resulting units are independent with common means $(L_h,0)$ and finite second moments. Split by alternating row into folds $A,B$. On the opposite fold fit centered least squares and use the **uncentered** test control,

$$
T_i=Y_i-\widehat\beta_{-f}^{\top}X_i,\qquad i\in f,\qquad
\widehat L=N^{-1}\sum_iT_i.
$$

Assume integrable adjusted payoffs. Each test-fold mean is conditionally unbiased given its training fold, and $E\widehat L=L_h$. For common covariance $\Sigma_X$, $c=\operatorname{Cov}(X,Y)$, $\beta_*=\Sigma_X^\dagger c$, the conditional variance of one test unit given the opposite fold is

$$
\operatorname{Var}(Y)-c^\top\Sigma_X^\dagger c+
(\widehat\beta_{-f}-\beta_*)^\top\Sigma_X(\widehat\beta_{-f}-\beta_*).
$$

**Proof.** Independence leaves $E[X_i\mid -f]=0$ and $E[Y_i\mid -f]=L_h$. Linearity gives the assertions, conditioning on one training fold at a time. For fixed $\beta$ expand $\operatorname{Var}(Y-\beta^\top X)=\operatorname{Var}(Y)-2\beta^\top c+\beta^\top\Sigma_X\beta$. A null direction of $\Sigma_X$ is almost surely zero in centered controls, hence orthogonal to $c$. Thus $\Sigma_X\beta_*=c$ even for collinear exposures. Completing the square proves the formula. Independent units within a test fold divide this conditional variance by the test-fold size for its mean.

For the pooled limit assume i.i.d. units, both fold fractions bounded away from zero and $\|\widehat\beta_{-f}-\beta_*\|_{\Sigma_X}=o_p(1)$ on the covariance range. The difference from the oracle average is
$-\sum_f (n_f/N)(\widehat\beta_{-f}-\beta_*)^\top\bar X_f$.
On the finite-dimensional range each $\bar X_f=O_p(N^{-1/2})$, so the difference is $o_p(N^{-1/2})$. The i.i.d. central limit theorem yields asymptotic variance $\operatorname{Var}(Y)-c^\top\Sigma_X^\dagger c$ at $\sqrt N$ scale. The mean squared difference of adjusted and oracle observations is $o_p(1)$ by coefficient consistency and the law of large numbers for $XX^\top$. Thus the adjusted sample variance consistently estimates the limiting variance. $\square$

The oracle reduces variance strictly when $c\ne0$. Estimated coefficients reduce conditional variance exactly when the last quadratic term is below the oracle saving. Small training folds can increase it. The implementation skips undersized fits and uses an SVD cutoff of $10^{-8}$. A persistently discarded direction changes the limiting projection. Reciprocal fitting can correlate the two adjusted means, so the reported sample SE is asymptotic. The same conditional-mean argument works with independent unpaired units mixed into a final batch, although the common-covariance calculation needs modification.

**In-sample failure.** For two independent $X_i\sim N(0,1)$ and $Y_i=X_i^2$, centered OLS on both observations gives $\widehat\beta=X_1+X_2$ almost surely. Both adjusted observations equal $-X_1X_2$. Their mean has expectation zero instead of one and their sample SE is identically zero despite unit variance of that mean. In general the bias is $-E[(\widehat\beta-\beta_*)^\top\bar X]$. Cross-fitting removes this dependence for each test unit.

## 5. Randomized quasi-Monte Carlo and Student-t importance sampling

### Theorem 11. Latent likelihood ratio and clipping

Fix the portfolio, pricing map and shift $\mu\in\mathbb R^3$ (unrelated to mortality). Under the target draw $\varepsilon\sim N(0,I_3)$ and independently $H\sim\chi^2_\nu$, $\nu>2$. Under the proposal draw $\varepsilon\sim N(\mu,I_3)$ with the same independent $H$. For $LL^\top=\Sigma_3$ set

$$
Z=\sqrt{\frac{\nu-2}{H}}\,L\varepsilon,\qquad
\omega(\varepsilon)=\exp\!\left(-\mu^\top\varepsilon+\tfrac12\|\mu\|^2\right).
$$

For any measurable transformation $T$ and target-integrable $g(T(Z))$,

$$
E_{\rm proposal}[\omega\,g(T(Z))]=E_{\rm target}[g(T(Z))].
$$

**Proof.** Divide the joint densities. The common chi-square density cancels and the normal log ratio is $(\|\varepsilon-\mu\|^2-\|\varepsilon\|^2)/2$. Multiplication and integration prove the identity before any transformation. This includes noninvertible clipping and indicator events at fixed thresholds, even when the image law has atoms. Integrating the chi-square density gives $E[1/H]=\Gamma(\nu/2-1)/(2\Gamma(\nu/2))=1/(\nu-2)$, so target covariance before clipping is $\Sigma_3$. The shared scale creates the multivariate Student-t dependence. For $\nu\le2$ the code instead uses unit scale and Gaussian shocks, with the same normal ratio. $\square$

The scenario map clips $\exp(-\sigma_e^2/2+\sigma_e Z_S)$ to $[0.35,2.20]$, $v_0\exp(-0.55^2/2+0.55 Z_v)$ to the variance domain and $r_0+\max(0.015,\sigma_r s_{\rm OU}(1))Z_r$ to the rate domain. Here $s_{\rm OU}(1)$ uses $h=1$. The loss is the change from base in $\sum_p A_{0,p}(V_p-w_p)$ at the shocked state. See `benchmarks/solvency2.py:181-254` and `benchmarks/solvency2.py:685-723`.

For ideal scrambled Sobol points each row is marginally uniform on the four-dimensional cube. Inverse normal transforms of the first three coordinates plus $\mu$ give the **shifted** $\varepsilon$ in the weight. The fourth coordinate supplies $H$. Linearity of expectation suffices for unbiased linear averages despite within-scramble dependence. The finite Sobol grid and endpoint guard $[2^{-31},1-2^{-31}]$ precede the density transformation. They can perturb the ideal latent law. The clipping argument above concerns transformations *after* drawing from the stated laws. See `benchmarks/solvency2.py:257-296`.

The normal generating function gives $E_g\omega=1$ and $E_g\omega^2=e^{\|\mu\|^2}$ under proposal $g$. Monitor mean weight and

$$
\mathrm{ESS}=\frac{(\sum_i\omega_i)^2}{\sum_i\omega_i^2}\in[1,N].
$$

The lower bound follows by nonnegative cross products and the upper by Cauchy–Schwarz. Under a law of large numbers for both moments the ratio $\mathrm{ESS}/N$ tends to $e^{-\|\mu\|^2}$. ESS measures concentration of weights. It cannot substitute for the number of independent scrambles or quantify tail precision by itself.

### Theorem 12. Tail inversion and replicate inference

For $n$ scenarios in one sample, let $x_{(1)}\ge\cdots\ge x_{(n)}$ be losses with attached weights and $W_j$ their cumulative weight. Set $a_t=0.005$, total $D=n$ for raw upper-tail inversion or $D=W_n$ for Hájek normalization. Assume finite positive weights and $W_n>a_tD$. The implementation computes

$$
j_*=\min\{j:W_j>a_tD\},\qquad
\widehat q=x_{(j_*)},\qquad
\widehat e=\widehat q+
 \frac{\sum_i\omega_i(x_i-\widehat q)^+}{a_tD}.
$$

The expected shortfall formula uses exactly the requested tail mass, including a fractional boundary atom. For independent identically distributed replicate estimates $T_r$ of either statistic with mean $\theta_n$ and finite positive variance, the interval

$$
\bar T\ \pm\ t_{R-1,0.975}\frac{s_T}{\sqrt R},\qquad
\bar T=R^{-1}\sum_{r=1}^R T_r,\qquad
s_T^2=\frac{\sum_r(T_r-\bar T)^2}{R-1}
$$

has exact 95% coverage for $\theta_n$ under normal replicate estimates and asymptotic 95% coverage as $R\to\infty$ for fixed $n$ under the stated moment assumptions.

**Proof.** The weight strictly above $\widehat q$ is at most $a_tD$ and that at or above it exceeds $a_tD$. Filling the missing mass at $\widehat q$ and dividing the resulting weighted sum by $a_tD$ gives $\widehat e$. When $W_n\ne n$, raw upper-tail inversion and inversion of the raw lower CDF can differ because their masses sum to $W_n/n$.

Inversion is nonlinear. For two unit-weight replicates of 100 losses each, all zero in one and all ten in the other, the replicate quantiles average to five. The pooled quantile is ten. Hence $\widehat q_{\rm pooled}\ne R^{-1}\sum_r\widehat q_r$ in general. Neither inversion nor a ratio inherits linear unbiasedness.

For normal replicates an orthogonal change of coordinates with first row $\mathbf1^\top/\sqrt R$ separates the standardized mean from $R-1$ independent standard normal residual coordinates. Their squared sum is $(R-1)s_T^2/\operatorname{Var}(T_1)$, independent of the mean. The resulting pivot is Student $t_{R-1}$. Otherwise the central limit theorem and consistency of $s_T$ give asymptotic normality, and the critical value tends to the normal one. $\square$

The interval describes randomization error for the **replicate mean**. With few nonnormal replicates its coverage is approximate. Finite-replicate-size bias $\theta_n-\theta$ must be negligible at the SE scale or separately bounded for inference about a population quantile or ES. The code rejects insufficient importance mass. Selectively dropping failed runs would change the sampling law. See `benchmarks/solvency2.py:954-998` and `benchmarks/solvency2.py:1065-1103`.

**Plug-in comparison.** For a continuous target loss CDF $F$ with positive continuous density $f_L$ near $q=F^{-1}(1-a_t)$, differentiating $F(q)=1-a_t$ along $F_\delta=(1-\delta)F+\delta\mathbf1_{\{x\le\,\cdot\,\}}$ gives the quantile influence function $(1-a_t-\mathbf1_{\{x\le q\}})/f_L(q)$ for $x\ne q$. For $e=q+E[(X-q)^+]/a_t$, the coefficient of the quantile perturbation is $1-\Pr(X>q)/a_t=0$. The ES influence function is $(x-q)^+/a_t-(e-q)$. Thus the first-order i.i.d. target SEs are

$$
\frac{\sqrt{a_t(1-a_t)/N}}{f_L(q)},\qquad
\sqrt{\frac{\operatorname{Var}((X-q)^+/a_t)}{N}} .
$$

The benchmark substitutes $(\widehat q_{0.996}-\widehat q_{0.994})/0.002$ for inverse density and estimates the excess second moment by importance weighting. These are i.i.d. comparison estimates, sensitive to atoms and density estimation. The optional equal-budget Monte Carlo run measures replicate SEs directly on fresh scenarios. See `benchmarks/solvency2.py:1081-1134`.

## 6. Self-financing multi-leg hedging and censored CIR innovations

### Theorem 13. Conditional moments of the exposed CIR endpoint

Let $Y=m+sZ$, $Z\sim N(0,1)$ conditionally on the full past, and $s>0$. Define $d=m/s$ and $A_s(m)=E_jY^+$. Then

$$
\begin{aligned}
A_s(m)&=m\Phi(d)+s\phi(d),\\
E_j[Y^+-m]&=s\phi(d)-m\Phi(-d)>0,\\
\operatorname{Var}_j(Y^+)&=s^2\Phi(d)+A_s(m)(m-A_s(m)).
\end{aligned}
$$

**Proof.** Integrate $m+sz$ over $z>-d$ against $\phi(z)$. Since $\phi'(z)=-z\phi(z)$ the first truncated standard moment is $\phi(d)$. A second integration by parts gives $\int_{-d}^\infty z^2\phi(z)\,dz=\Phi(d)-d\phi(d)$. Expanding the square yields $E_j[(Y^+)^2]=mA_s(m)+s^2\Phi(d)$. The bias is $E_j[(-Y)^+]$, strictly positive because a nondegenerate Gaussian assigns positive probability to negative values. At $s=0$ use $A_0(m)=m^+$, zero variance and bias $(-m)^+$. $\square$

For $v>0$, $m=v+\kappa_v(\theta_v-v)h$, $s=\xi\sqrt{vh}$ and $v'=Y^+$. The naive legacy swap increment $v'-m$ has the bias above. Its contribution to P&L has the sign of the signed position. The corrected innovation is $u_v=v'-A_s(m)$. When $v=0$ the hidden raw state may be negative, but $v'$ is deterministic given the full past. The code sets $u_v=0$ then. For the mixed product with $X$ from Section 1,

$$
K_{Sv}=E_j[(X-1)u_v]
=A_s(m+\rho_{Sv}\xi vh)-A_s(m).
$$

Indeed multiplying the joint density by $X$ translates the standard variance shock by $\rho_{Sv}\sqrt{vh}$ while leaving its variance unchanged. The identical proof for censored mortality uses $m=\tilde\mu+\kappa_\mu(\theta_\mu(t)-\mu)h$, $s=\sigma_\mu\sqrt{\mu h}$ and shift $\rho_{S\mu}\sigma_\mu\sqrt{v\mu}\,h$. The centered observed product is $m_1 u_\mu$ minus the corresponding difference of $A_s$ values. This distinguishes the observed-factor hedge from the replayed raw shocks of Theorem 1. See `hedging/backtest.py:121-146`, `hedging/second_order_hedge.py:57-70` and `sim/paths.py:653-689`.

### Theorem 14. Four-leg portfolio conservation with a rolling straddle

Use the 4D backtest and work on active steps only. Let $B=e^{rh}$, $R_S$ be the gross stock return, $\mathcal D_0=1$, $\mathcal D_{j+1}=\mathcal D_j/B$ the cash discount, and $l_j$ deterministic survival to the left endpoint. Write

$$
b=\frac{1-e^{-\kappa_r\tau_b}}{\kappa_r},\qquad
k_v=\frac{1-e^{-\kappa_v\tau_v}}{\kappa_v\tau_v},\qquad
R_B=B\exp\{-b(r'-E_jr')-\tfrac12 b^2\operatorname{Var}_j(r')\}
$$

with the zero-speed limits $\tau_b,1$. The bond has conditional gross mean $B$ by the Gaussian generating function. The variance swap starts at zero price and pays $k_v u_v$ per unit. A new synthetic ATM straddle costs $O$ and closes next step at $OB+G_O$. With $x=w(R_S-B)$, $y=(B-R_B)/b$, $V_v^{\rm step}=\operatorname{Var}_j(v')$, the specified excess gain is

$$
\begin{aligned}
G_O={}&O_w x+O_v u_v+O_r y\\
&+\tfrac12 O_{ww}\{x^2-(wB)^2(e^{vh}-1)\}\\
&+O_{wv}(x u_v-wB K_{Sv})+\tfrac12 O_{vv}(u_v^2-V_v^{\rm step}).
\end{aligned}
$$

The mark and its fixed-strike Greeks use a Black–Scholes ATM straddle with variance $\max(10^{-10},k_o v+(1-k_o)\theta_v)$, where $k_o$ is $k_v$ evaluated at option tenor. Since $x=wB m_1$, Theorems 1 and 13 give $E_jG_O=0$ under integrability. This is a centered quadratic gain model. The accounting identity below holds for any realized $G_O$.

Denote equity and bond dollars by $E,Q$, swap notional by $N$ and option units by $H$. The gamma strategy sets $H=l_j\operatorname{clip}(V_{ww}/O_{ww},-h_{\max},h_{\max})$ for $O_{ww}>0$ and zero otherwise. The first-order strategy uses $H=0$. Positions satisfy

$$
E_{\rm target}=w(l_j V_w-HO_w),\qquad
Q=-\frac{l_j V_r-HO_r}{b},\qquad
N=\frac{l_j V_v-HO_v}{k_v}.
$$

The equity band may replace the target by the projection of drifted dollars onto the allowed interval. Write $E^-,Q^-,N^-,P^-$ for prior equity and bond dollars after market movement, prior swap notional and prior signed option closing mark. They start at zero and update to $E R_S,Q R_B,N,H(OB+G_O)$. For half-spreads $c_i$ in decimal units,

$$
T_j=c_S|E-E^-|+c_B|Q-Q^-|+c_V k_v|N-N^-|
           +c_O\big(|P^-|+|HO|\big).
$$

New strike and tenor make closing and opening distinct trades even when the signed premiums coincide. The equity-only default sets $c_B=c_V=c_O=0$. With `multi_leg_tc=True` the respective defaults are $(0.2,0.5,2)c_S$ unless overridden. Input basis points are multiplied by $10^{-4}$. The implementation includes inception and excludes liquidation at termination.

Let $A_{j+1}$ be the anniversary cash flow from Section 1, zero away from anniversaries. Write $q=e^{-\lambda h}$ and $l_{j+1}=l_jq$. Total cash paid at the right endpoint is

$$
P_{j+1}=l_j\frac{1-q}{2}(wB+wR_S e^{-\alpha h})+l_{j+1}A_{j+1}.
$$

For pre-trade portfolio value $\Pi_j$ after prior payouts and last active index $J-1$, pathwise conservation is

$$
\boxed{
\begin{aligned}
\mathcal D_J\Pi_J={}&\Pi_0-\sum_{j<J}\mathcal D_j T_j\\
 &+\sum_{j<J}\mathcal D_{j+1}
 \left[E(R_S-B)+Q(R_B-B)+Nk_vu_v+HG_O-P_{j+1}\right].
\end{aligned}}
$$

**Proof.** The bank position after financing the mid-market holdings is $\Pi_j-T_j-E-Q-HO$. Therefore

$$
\Pi_{j+1}=(\Pi_j-T_j-E-Q-HO)B+ER_S+QR_B+Nk_vu_v+H(OB+G_O)-P_{j+1}.
$$

Cancel the financed option premium, multiply by $\mathcal D_{j+1}$ and telescope. In the independent ledger the same pre-payout excess gain equals

$$
(E+HO_w w)(R_S-B)+l_jV_r y+l_jV_vu_v+
 H(G_O-O_w x-O_r y-O_vu_v)
$$

by substitution of $Q,N$. This proves equality of discounted portfolio and gains ledger less discounted costs. The death payment discounts to $\mathcal D_j l_j B_j$ of Section 1. Fee drag already enters the account multiplier. No separate fee inflow appears in the bank. $\square$

The reported conservation error is $10^4$ times the maximum absolute pathwise ledger discrepancy. It audits financing and payouts. Residual curvature, clipping, transaction costs and the quality of the synthetic option mark still affect replication. See `hedging/backtest.py:54-112`, `hedging/backtest.py:347-372`, `hedging/second_order_hedge.py:36-88`, `hedging/second_order_hedge.py:229-267` and `hedging/second_order_hedge.py:334-432`.

## 7. Inverse pricing, fee sensitivity and model risk

### Theorem 15. Local inverse-price perturbation

Let $\eta=(g,\kappa,x_0,\rho_{Sv})$ and $F(\alpha,\eta)=V(\alpha,\eta)-P_0$ for fixed target $P_0$. Assume $V$ is twice continuously differentiable near an interior root $(\alpha^*,\eta)$ and $V_\alpha\ne0$. Then the locally unique fair fee satisfies

$$
\frac{\partial\alpha^*}{\partial\eta_i}
=-\frac{V_{\eta_i}}{V_\alpha},\qquad
\frac{\partial\alpha^*}{\partial P_0}=\frac1{V_\alpha}.
$$

For additive price error $\epsilon$ in the fitted value, the displacement of the nearby root of $F+\epsilon=0$ is

$$
\boxed{\Delta\alpha^*=-\frac{\epsilon}{V_\alpha}+O(\epsilon^2)} .
$$

All derivatives are at the original root with the state fixed.

**Proof.** Apply the implicit function theorem to $V(\alpha,\eta)-P_0+\epsilon$. Its $\alpha$ derivative is nonzero, so the local solution is $C^2$. Differentiation in each input gives the ratios above and $\partial_\epsilon\alpha^*=-1/V_\alpha$. Taylor expansion in $\epsilon$ with bounded local second derivative gives the remainder. For a state-dependent pricing error $e(\alpha)=\delta b(\alpha)$ with fixed $C^2$ function $b$, the same proof gives $-\delta b(\alpha^*)/V_\alpha+O(\delta^2)$. A pointwise price error alone supplies no bound on an arbitrary error function's slope. If $|V_\alpha|\ge m>0$ throughout a root bracket, the mean value theorem gives $|\widehat\alpha-\alpha^*|\le(\|e\|_\infty+\mathrm{tol})/m$ for an approximate root in that bracket. $\square$

The evaluator uses physical parameters in order $(\alpha,g,\kappa,x_0,\rho_{Sv})$ and combines the network correction Jacobian with the baseline and tail derivatives. The solver uses target one by default, accepts an in-bracket Newton step and otherwise bisects. Without a sign change it returns the closer endpoint, declaring convergence only within residual tolerance. It supplies ratios only for a converged finite nonzero slope. A small slope amplifies error. A policy switch, clipping boundary or endpoint solution can invalidate a two-sided derivative. Surrogate gradients quantify the fitted surface, whose agreement with the true value requires independent checks. See `analysis/fair_fee_surface.py:8-73`, `analysis/fair_fee_surface.py:76-128` and `analysis/fair_fee_surface.py:131-157`.

### Governance and scope

- **Model risk.** The Federal Reserve's [SR 26-2, Revised Guidance on Model Risk Management](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm), issued April 17, 2026, supersedes SR 11-7 and SR 21-8. It addresses banking organizations. As a governance reference here, scale independent validation and monitoring to the use, record the model version and approval scope, and track numerical bias separately from sampling error.
- **Non-financial risk adjustment.** [IFRS 17, paragraph 37 and B86–B92](https://www.ifrs.org/content/dam/ifrs/project/amendments-to-ifrs-17/ifrs-17-incorporating-the-june-2020-amendments.pdf) requires an explicit entity-specific allowance for bearing uncertainty in cash-flow amounts and timing attributable to non-financial risks under the contracts. Document the technique, diversification and avoidance of double counting. Market stress VaR, neural approximation error and simulation SE do not measure that compensation.
- **Capital scope.** [Solvency II Directive, Article 101](https://www.eiopa.europa.eu/rulebook/solvency-ii-single-rulebook/article-2188_en) sets a one-year 99.5% VaR standard for basic own funds on a going-concern basis, encompassing all quantifiable risks, unexpected losses on existing business and expected new business over the next year. The instantaneous rider stress preserves the horizon. The separate forward simulation applies pricing dynamics to a rider portfolio. Neither constructs the undertaking's full own-funds loss distribution. See `benchmarks/solvency2.py:27-29`, `benchmarks/solvency2.py:1244-1249` and `benchmarks/solvency2.py:1293-1312`.

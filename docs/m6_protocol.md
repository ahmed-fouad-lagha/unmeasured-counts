# Milestone M6 Protocol: Privately Adapted Target-Aware Certification (PA-TA)

**Repository**: `private-structural-identification`  
**Date**: August 26, 2026  
**Status**: ACTIVE / FROZEN PROTOCOL

---

## 1. Scientific Objective

Milestone M5.1 proved that target-aware certification using a uniform reference distribution $p_0$ incurs a deterministic **Reference-Certificate Gap ($G_{\rm REF} \triangleq A_{\rm REF} - A_{\rm ID} > 0$)** on partially identified structural targets. Meanwhile, data diagnostics proved that a product reference distribution constructed from 1-way marginals eliminates this gap on real datasets (e.g., Adult-T2 and Bank-T2).

Milestone M6 tests whether an **end-to-end privacy-valid, privately adapted reference** estimated from data can reduce $G_{\rm REF}$ and produce narrower structural certificates than the Box baseline while preserving formal $\varepsilon$-differential privacy and $(1-\alpha)$ structural coverage.

---

## 2. Formal Privacy Protocol & Budget Allocation

### Total Privacy Guarantee
For an overall privacy budget $\varepsilon > 0$, the mechanism operates under pure $\varepsilon$-differential privacy via sequential composition:
$$\varepsilon = \varepsilon_{\rm ref} + \varepsilon_{\rm cert}$$

### Budget Splitting Parameter $\rho$
We predeclare the split ratio $\rho \in [0, 1)$ such that:
$$\varepsilon_{\rm ref} = \rho \varepsilon, \qquad \varepsilon_{\rm cert} = (1 - \rho) \varepsilon$$

Predeclared candidate grid:
$$\rho \in \{0.00, 0.05, 0.10, 0.20, 0.30\}$$
where $\rho = 0.00$ corresponds to the frozen M5 uniform-reference baseline (TA-UNIFORM).

---

## 3. Structural Dispatch Rule (Point-ID Safety)

Point-identified structural functionals ($c \in \operatorname{span}(A_W^\top, \mathbf 1)$) do not depend on the population center and have $G_{\rm REF} \equiv 0$. Spending privacy budget on reference estimation for point-identified targets is strictly wasteful.

### Public Pre-Data Structural Rule
Prior to touching the data, the mechanism evaluates the affine span residual:
$$r_{\rm span}(A_W, c) \triangleq \min_{\lambda, \nu} \| A_W^\top \lambda + \nu \mathbf 1 - c \|_\infty$$

- **If $r_{\rm span} \le 10^{-6}$** (`ALREADY_IDENTIFIED`):
  - Target is mathematically point-identified.
  - **Structural Dispatch**: Allocate $\varepsilon_{\rm ref} = 0, \varepsilon_{\rm cert} = \varepsilon$ ($\rho_{\rm eff} = 0$).
  - Dual multipliers are determined exactly by linear algebra: $A_W^\top \lambda^\star + \nu^\star \mathbf 1 = c$.
- **If $r_{\rm span} > 10^{-6}$** (`PARTIALLY_IDENTIFIED`):
  - Target is partially identified.
  - Allocate $\varepsilon_{\rm ref} = \rho \varepsilon, \varepsilon_{\rm cert} = (1 - \rho) \varepsilon$.

**Privacy Validity**: Because $A_W$ and $c$ are public problem definitions, structural dispatch is completely data-independent and consumes zero privacy budget.

---

## 4. Stage 1: Private Reference Estimation

For partially identified targets ($\rho > 0$):

1. **1-Way Marginal Query**:
   Let the domain $\mathcal D$ have $m$ discrete variables with cardinalities $K_1, \dots, K_m$.
   The linear operator $A_{\rm 1\text{-}way}$ measures the $m$ one-way marginal histograms.
   Under the replacement neighboring relation, one record change alters 1 count in each of the $m$ marginal tables.
   Normalized frequency sensitivity:
   $$\Delta_1(A_{\rm 1\text{-}way}) = \frac{2m}{n}$$

2. **Laplace Noise Addition**:
   For each attribute $j \in \{1, \dots, m\}$ and category $k \in \{1, \dots, K_j\}$:
   $$\tilde q_{j,k} = \hat q_{j,k} + Z_{j,k}, \qquad Z_{j,k} \sim \text{Laplace}\left(0, \frac{2m}{n \varepsilon_{\rm ref}}\right)$$

3. **Simplex Projection**:
   Each noisy marginal $\tilde q_j \in \mathbb{R}^{K_j}$ is projected onto the categorical probability simplex $\Delta(K_j)$:
   $$\bar q_j = \Pi_{\Delta(K_j)}(\tilde q_j) \triangleq \arg\min_{q \in \Delta(K_j)} \|q - \tilde q_j\|_2^2$$
   guaranteeing $\bar q_j \ge 0$ and $\sum_{k=1}^{K_j} \bar q_{j,k} = 1$.

4. **Product Reference Distribution**:
   The private product reference distribution is formed by the Kronecker product:
   $$p_{\rm ref}^{\rm priv} = \bar q_1 \otimes \bar q_2 \otimes \dots \otimes \bar q_m \in \Delta(\mathcal D)$$

5. **Post-Processing for Dual Directions**:
   Solve the non-adaptive dual LP at $p_{\rm ref}^{\rm priv}$:
   $$(\lambda_{\rm priv}, \nu_{\rm priv}) = \arg\min_{\lambda, \nu} \lambda^\top (A_W p_{\rm ref}^{\rm priv}) + \nu \quad \text{s.t.} \quad A_W^\top \lambda + \nu \mathbf 1 \ge c$$
   $$(\mu_{\rm priv}, \eta_{\rm priv}) = \arg\max_{\mu, \eta} \mu^\top (A_W p_{\rm ref}^{\rm priv}) + \eta \quad \text{s.t.} \quad A_W^\top \mu + \eta \mathbf 1 \le c$$

**Privacy Argument**: By the post-processing property of differential privacy, any function of $p_{\rm ref}^{\rm priv}$ satisfies $(\varepsilon_{\rm ref}, 0)$-DP. Dual multipliers $(\lambda_{\rm priv}, \mu_{\rm priv})$ are fixed functions of $p_{\rm ref}^{\rm priv}$ and public $(A_W, c)$.

---

## 5. Stage 2: Certification Release & Directional Concentration

1. **Certification Workload Measurement**:
   Workload operator $A_W \in \mathbb{R}^{k \times d}$ with $M_W$ marginal query scopes.
   Sensitivity: $\Delta_1(A_W) = \frac{2 M_W}{n}$.
   Laplace scale:
   $$s_{\rm cert} = \frac{2 M_W}{n \varepsilon_{\rm cert}} = \frac{2 M_W}{n (1 - \rho_{\rm eff}) \varepsilon}$$
   Noisy release:
   $$\tilde b = A_W \hat P + Z_{\rm cert}, \qquad Z_{\rm cert} \sim \text{Laplace}(0, s_{\rm cert})^k$$

2. **Directional Radii**:
   For $\alpha_{\rm samp} = \alpha_{\rm priv} = \alpha/2 = 0.025$:
   $$R_{\rm samp}(\lambda) = \operatorname{Span}(A_W^\top \lambda) \sqrt{\frac{\ln(4/\alpha)}{2n}}$$
   $$R_{\rm priv}(\lambda) = s_{\rm cert} \gamma \|\lambda\|_\infty + s_{\rm cert} \sqrt{\gamma^2 \|\lambda\|_\infty^2 + 4 \gamma \|\lambda\|_2^2}, \quad \gamma = \ln(4/\alpha)$$
   $$R_{\rm total}(\lambda) = R_{\rm samp}(\lambda) + R_{\rm priv}(\lambda)$$

3. **Certified Bounds**:
   $$U_S^{\rm PA-TA} = \min\left(\max_{x} c_x, \; \lambda_{\rm priv}^\top \tilde b + \nu_{\rm priv} + R_{\rm total}(\lambda_{\rm priv})\right)$$
   $$L_S^{\rm PA-TA} = \max\left(\min_{x} c_x, \; \mu_{\rm priv}^\top \tilde b + \eta_{\rm priv} - R_{\rm total}(\mu_{\rm priv})\right)$$

---

## 6. Predeclared Evaluation & Success Criteria

### Comparison Methods
Across identical paired Monte Carlo trials ($N=500$ replicates per condition):
1. **BOX** (Simultaneous coordinate-wise Laplace Box baseline)
2. **TA-UNIFORM** ($\rho = 0.00$ uniform reference prior from M5)
3. **PA-TA ($\rho = 0.05$)**
4. **PA-TA ($\rho = 0.10$)**
5. **PA-TA ($\rho = 0.20$)**
6. **PA-TA ($\rho = 0.30$)**
7. **ORACLE-TA** (Diagnostic reference benchmark — non-deployable)

### Success Criteria (Frozen)
- **STRONG GO**:
  - Valid coverage ($\ge 95\%$ nominal) across all conditions.
  - On at least 2/3 partially identified targets, at least one global predeclared $\rho$ yields lower average width than both BOX and TA-UNIFORM with paired bootstrap 95% CI supporting the advantage.
  - Structural dispatch completely preserves point-ID performance without wasting $\varepsilon_{\rm ref}$.
- **MIXED**:
  - Private adaptation substantially reduces $G_{\rm REF}$ ($>50\%$ reduction), but the $\varepsilon_{\rm cert}$ privacy split penalty prevents PA-TA from consistently beating BOX across all regimes.
- **NO-GO**:
  - Private adaptation fails to reduce $G_{\rm REF}$ or width inflates beyond TA-UNIFORM.

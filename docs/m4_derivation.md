# Mathematical Derivation: Target-Aware Private Structural Certification

## 1. Linear Programming Duality for Structural Identification

Let $\mathcal D$ be a finite product domain with $d = |\mathcal D|$ states.
Let $P \in \Delta(\mathcal D)$ be the unknown population distribution.
A linear measurement operator $A_W \in \mathbb R^{k \times d}$ defines the true population workload $b = A_W P$.
We seek to bound a scalar structural functional $S(P) = c^\top P$.

The primal population identified set under exact workload $b$ is:
$$\mathcal P_W(b) = \{p \in \mathbb R^d : A_W p = b, \; \mathbf 1^\top p = 1, \; p \ge 0\}$$

The upper identified bound solves:
$$U_S(b) = \max_{p \in \mathbb R^d} c^\top p \quad \text{s.t.} \quad A_W p = b, \quad \mathbf 1^\top p = 1, \quad p \ge 0$$

### Dual Problem Derivation
Assign dual multiplier vector $\lambda \in \mathbb R^k$ to $A_W p = b$, and scalar $\nu \in \mathbb R$ to $\mathbf 1^\top p = 1$.
The Lagrangian is:
$$\mathcal L(p, \lambda, \nu) = c^\top p - \lambda^\top (A_W p - b) - \nu (\mathbf 1^\top p - 1) = \lambda^\top b + \nu + (c - A_W^\top \lambda - \nu \mathbf 1)^\top p$$

Since $p \ge 0$, the dual LP is:
$$U_S(b) = \min_{\lambda \in \mathbb R^k, \; \nu \in \mathbb R} \lambda^\top b + \nu \quad \text{s.t.} \quad A_W^\top \lambda + \nu \mathbf 1 \ge c$$

Similarly, the lower bound $L_S(b) = \min_{p \in \mathcal P_W(b)} c^\top p$ has dual:
$$L_S(b) = \max_{\mu \in \mathbb R^k, \; \eta \in \mathbb R} \mu^\top b + \eta \quad \text{s.t.} \quad A_W^\top \mu + \eta \mathbf 1 \le c$$

### Key Duality Insight
The dual feasible sets:
$$\mathcal D_{\text{upper}} = \{(\lambda, \nu) \in \mathbb R^{k+1} : A_W^\top \lambda + \nu \mathbf 1 \ge c\}$$
$$\mathcal D_{\text{lower}} = \{(\mu, \eta) \in \mathbb R^{k+1} : A_W^\top \mu + \eta \mathbf 1 \le c\}$$
depend **only on the operator $A_W$ and functional $c$**, and are completely independent of the workload vector $b$.

By weak duality, for ANY $(\lambda, \nu) \in \mathcal D_{\text{upper}}$ and ANY $(\mu, \eta) \in \mathcal D_{\text{lower}}$:
$$\mu^\top (A_W P) + \eta \le c^\top P \le \lambda^\top (A_W P) + \nu$$

Therefore, to certify $c^\top P \in [L_S, U_S]$ under noisy empirical observation $\widetilde b = \widehat b + Z$, we do **not** need to simultaneously bound all $k$ coordinates of $|\widetilde b - b|_\infty$. We only need to control the single directional perturbation:
$$\lambda^\top (\widetilde b - b) \quad \text{and} \quad \mu^\top (\widetilde b - b)$$

---

## 2. Directional Finite-Sample Sampling Concentration

Let $X_1, \dots, X_n \overset{\text{iid}}{\sim} P$ with empirical workload $\widehat b = A_W \widehat P_n$.
For any fixed direction $\lambda \in \mathbb R^k$:
$$\lambda^\top (\widehat b - b) = \frac{1}{n} \sum_{i=1}^n \left( g_\lambda(X_i) - \mathbb E[g_\lambda(X_i)] \right)$$
where $g_\lambda(X_i) = (A_W^\top \lambda)_{X_i} \in \mathbb R$.

The exact state-space span of $g_\lambda$ is:
$$\text{Span}(A_W^\top \lambda) = \max_{x \in \mathcal D} (A_W^\top \lambda)_x - \min_{x \in \mathcal D} (A_W^\top \lambda)_x$$

By Hoeffding's inequality for a single scalar sum of bounded random variables:
$$\Pr_{X_{1:n}}\left[ |\lambda^\top (\widehat b - b)| > t \right] \le 2 \exp\left( - \frac{2 n t^2}{\text{Span}(A_W^\top \lambda)^2} \right)$$

For nominal sampling significance $\alpha_{\rm samp} \in (0, 1)$, the directional sampling radius is:
$$R_{\rm samp}(\lambda) = \text{Span}(A_W^\top \lambda) \sqrt{\frac{\ln(2 / \alpha_{\rm samp})}{2n}}$$

**Properties**:
1. No union bound over $k$ (depends on $\ln(2/\alpha_{\rm samp})$ rather than $\ln(2k/\alpha_{\rm samp})$).
2. If irrelevant queries have $\lambda_j = 0$, they contribute $0$ to $A_W^\top \lambda$ and do not expand $\text{Span}(A_W^\top \lambda)$.

---

## 3. Directional Laplace Privacy Concentration

Let $Z_j \overset{\text{iid}}{\sim} \operatorname{Laplace}(0, s)$ with $s = \Delta_1 / \varepsilon$.
For fixed $\lambda \in \mathbb R^k$, the scalar privacy error is:
$$V = \lambda^\top Z = \sum_{j=1}^k \lambda_j Z_j$$

$V$ is a sum of independent zero-mean sub-exponential random variables with parameters:
$$v_*^2 = 2 s^2 \|\lambda\|_2^2, \qquad b_* = s \|\lambda\|_\infty$$

By Bernstein's inequality for sub-exponential distributions:
$$\Pr_Z\left[ |V| > t \right] \le 2 \exp\left( - \frac{t^2}{4 s^2 \|\lambda\|_2^2 + 2 s \|\lambda\|_\infty t} \right)$$

Setting this probability to $\alpha_{\rm priv} \in (0, 1)$, let $\gamma = \ln(2 / \alpha_{\rm priv})$.
Solving the quadratic equation $t^2 - 2 s \|\lambda\|_\infty \gamma t - 4 s^2 \|\lambda\|_2^2 \gamma = 0$ yields:
$$R_{\rm priv}(\lambda) = s \gamma \|\lambda\|_\infty + s \sqrt{\gamma^2 \|\lambda\|_\infty^2 + 4 \gamma \|\lambda\|_2^2}$$

**Properties**:
1. Non-asymptotic, exact finite-sample bound.
2. Irrelevant queries with $\lambda_j = 0$ do not contribute to $\|\lambda\|_2$ or $\|\lambda\|_\infty$.

---

## 4. Combined Directional Bound and Structural Certificate

By the triangle inequality:
$$|\lambda^\top (\widetilde b - b)| \le |\lambda^\top (\widetilde b - \widehat b)| + |\lambda^\top (\widehat b - b)| \le R_{\rm priv}(\lambda) + R_{\rm samp}(\lambda) = R_{\rm total}(\lambda)$$

Setting $\alpha_{\rm samp} + \alpha_{\rm priv} = \alpha$ (e.g. $\alpha / 2$ each):
$$\Pr_{X_{1:n}, Z}\left[ |\lambda^\top (\widetilde b - b)| \le R_{\rm total}(\lambda) \right] \ge 1 - \alpha$$

For feasible dual pairs $(\lambda, \nu) \in \mathcal D_{\text{upper}}$ and $(\mu, \eta) \in \mathcal D_{\text{lower}}$:
$$U_{S}^{\rm TA} = \lambda^\top \widetilde b + \nu + R_{\rm total}(\lambda)$$
$$L_{S}^{\rm TA} = \mu^\top \widetilde b + \eta - R_{\rm total}(\mu)$$

**Theorem**:
If $(\lambda, \nu)$ and $(\mu, \eta)$ are chosen independently of $(X_{1:n}, Z)$, then:
$$\Pr_{X_{1:n}, Z}\left[ S(P) \in [L_S^{\rm TA}, U_S^{\rm TA}] \right] \ge 1 - \alpha$$

---

## 5. The Adaptivity Problem & Non-Adaptive Dual Direction Resolution

### Problem
If $\lambda$ is chosen by solving the dual LP on the noisy release $\widetilde b$, then $\lambda = \lambda(\widetilde b)$ is a data-dependent random variable. Reusing fixed-direction concentration bounds for an adaptive $\lambda(\widetilde b)$ would introduce adaptivity bias.

### Resolution Strategies Implemented
1. **Canonical Structural Dual Directions (`TargetAwareCanonicalCertificate`)**:
   - For point-identified linear functionals ($c$ in the row span of $A_W$):
     There is an exact dual certificate $A_W^\top \lambda^* + \nu^* \mathbf 1 = c$. The minimum-norm solution $\lambda^* = (A_W A_W^\top)^+ A_W c$ is completely independent of the data $\widetilde b$.
   - For under-identified functionals:
     The canonical dual directions $(\lambda_0, \nu_0)$ and $(\mu_0, \eta_0)$ are computed by solving the dual LP on a fixed reference center $p_0 = \mathbf 1 / d$ (the uniform distribution) with Tikhonov regularization $\min \|\lambda\|_2^2$.
   - Because $p_0, A_W, c$ are deterministic constants fixed before sampling or privacy release, $(\lambda_0, \nu_0)$ and $(\mu_0, \eta_0)$ are **100% non-adaptive**, guaranteeing strict finite-sample validity with 0 sample splitting loss.

2. **Sample-Splitting Dual Certificate (`TargetAwareSplitCertificate`)**:
   - Split sample size $n = n_1 + n_2$ and privacy budget $\varepsilon = \varepsilon_1 + \varepsilon_2$.
   - On Fold 1, solve the dual LP to find adaptive dual directions $\lambda^*(\widetilde b^{(1)}), \mu^*(\widetilde b^{(1)})$.
   - On Fold 2, evaluate the directional certificate using $\lambda^*, \mu^*$, which are strictly independent of Fold 2.

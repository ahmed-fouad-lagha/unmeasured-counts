# Theory draft 3: validity for real MST releases and for fission

Status: draft (2026-12-12). Validity claims for MST (C2) and fission (C4).

## 1. Count form (no known $n$)

MST and AIM use add/remove neighbours, so the dataset size $n$ is not public. We therefore work with the **histogram of counts** $x\in\mathbb Z_{\ge0}^d$ and the released marginal counts $b = Ax$.

**Identified interval of a count target.**
$$U(b)=\max\{c^\top x : Ax=b,\ x\ge0\},\qquad L(b) = \min\{\cdots\}.$$
We use the LP relaxation over real $x\ge 0$. This can only widen the interval, so certificates for it remain valid for the integer-constrained interval.

**Dual.** $U(b)\le\lambda^\top b$ for every $\lambda$ with $A^\top\lambda\ge c$, by weak duality: $c^\top x\le\lambda^\top Ax$ for all $x\ge0$. No separate offset $\nu$ is needed. For any released scope $S$, the rows of $A_S$ sum to $\mathbf 1^\top$, so $\nu\mathbf 1 = A^\top(\nu e_S)$ is already in the span. With unknown $n$, the offset carries noise; this is the honest cost of add/remove privacy.

**Coarsened measurements.** MST compresses rare values, so it measures $A_{\text{comp}}x$ for a known 0/1 matrix $A_{\text{comp}}$. These are still linear constraints on the original histogram $x$, so the target may refer to original values.

## 2. Claim C2: validity for MST's private selection

**What MST releases.** MST (Private-PGM `mechanisms/mst.py`) produces:
1. **Log 1:** 1-way counts $y_1 = A_1x + \sigma_1 Z_1$.
2. **Compression and tree selection:** a domain compression and a tree $T$, both functions of $(x, y_1, \xi)$, where $\xi$ is the exponential mechanism's own randomness.
3. **Log 2:** the tree's 2-way counts on the compressed domain, $y_2 = A_{T}x + \sigma_2 Z_2$, where $Z_2\sim N(0,I)$ is **drawn after, and independently of**, $(Z_1,\xi)$.

**Proposition C2.** Let $\lambda$ be any function of $(y_1,\xi,T,\text{compression},R)$ with $A_T^\top\lambda\ge c$, where $R$ is any further randomness independent of $Z_2$. Then
$$\hat u = \lambda^\top y_2 + z_\alpha\,\sigma_2\|\lambda\|_2$$
satisfies $\Pr(U(A_Tx)\le\hat u)\ge1-\alpha$ for every dataset $x$.

Here $R$ can be the fission noise (Section 3) or a public sample; any function of $y_1$ is also allowed.

*Proof.*
- Condition on $\mathcal F = \sigma(Z_1,\xi,R)$. Given $\mathcal F$, the tree $T$, the compression and $\lambda$ are fixed, and $Z_2$ is still $N(0,I)$.
- Weak duality gives $U(A_Tx)\le\lambda^\top A_Tx = \hat u - \sigma_2\lambda^\top Z_2 - z_\alpha\sigma_2\|\lambda\|$.
- So $\Pr(U>\hat u\mid\mathcal F) = \Pr(\lambda^\top Z_2 > z_\alpha\|\lambda\|\mid \mathcal F) = \alpha$.
- Averaging over $\mathcal F$ gives the claim. The lower endpoint is symmetric, and the union bound covers both. $\square$

**Remarks.**
- The certificate uses only the Log 2 rows. Every attribute lies on some tree edge, so the 2-way counts already imply the 1-way counts on the compressed domain.
- The Log 1 rows may *guide* the choice of $\lambda$, but they are not certified on, because the selection depends on their noise.
- The lower-bound yardstick (draft 1) is reported in two versions:
  - using all released rows, which is the full information but is not attainable by any certificate that is valid under the selection;
  - using the Log 2 rows only.
- **AIM:** each round's choice depends on earlier measurements, which are then also used for certification. Proposition C2 does not apply. AIM results are reported as empirical only, unless a sequential argument is found.

## 3. Claim C4: fission

**Proposition C4 (Gaussian fission; Rasines & Young 2022; Leiner et al. 2023).** Let $y\sim N(\mu,\Sigma)$ and draw $W\sim N(0,\Sigma)$ independently. For $\tau>0$ set
$$f = y+\tau W,\qquad g = y - W/\tau .$$
Then $f\sim N(\mu,(1+\tau^2)\Sigma)$ and $g\sim N(\mu,(1+\tau^{-2})\Sigma)$ are **independent**: they are jointly Gaussian with $\operatorname{Cov}(f,g)=\Sigma-\Sigma=0$.

**Consequences.**
- **Privacy is unchanged.** $(f,g)$ is a post-processing of $y$; $W$ uses no data.
- **Validity.** In Proposition C2, take $y=y_2$ and choose $\lambda$ from $f$, for example FACE at a reference fitted to $(y_1, f)$. Certifying on $g$ with $\sigma_g=\sqrt{1+\tau^{-2}}\,\sigma_2$ is valid, since $g$ is independent of $\mathcal F\vee\sigma(f)$.
- **Cost when the face is right.** If $f$ identifies the oracle face, the excess is $z_\alpha\sigma_g\kappa^* = \sqrt{1+\tau^{-2}}$ times the optimum of Theorem 1. For example $\tau=2$ gives $\times1.118$ and $\tau=3$ gives $\times1.054$.
- **Price of a large $\tau$.** The direction-finding copy $f$ is noisier, by a factor $\sqrt{1+\tau^2}$ ($2.24\times$ and $3.16\times$ respectively). By Theorem 2, the face is identified only if the margin exceeds roughly this noise level.

**Choosing $\tau$ (towards C5).** $\tau$ must be fixed before $g$ is used. It can depend on $y_1$, on public data or on nothing; it must not depend on $g$. The expected cost is about
$$\underbrace{(\sqrt{1+\tau^{-2}}-1)\,z_\alpha\kappa^*}_{\text{noisier certification}} \;+\; \underbrace{\Pr(\text{wrong face}\mid \text{noise }\sqrt{1+\tau^2}\sigma_2)\cdot\text{gap}}_{\text{worse directions}} .$$
C5 will turn this into a rule for $\tau$ that uses a margin estimated from $y_1$.

## 4. Checks to run (small, on the laptop under the resource limits)

1. Coverage of Proposition C2 under the *real* MST selection: $R=500$ runs on nltcs and titanic (small, fast), oracle and data-free directions.
2. Fission: independence and coverage with directions chosen from $f$, on the same runs.

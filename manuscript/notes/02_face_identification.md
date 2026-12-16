# Theory draft 2: the cost of not knowing the directions

Status: draft (2026-12-12). It builds on draft 1 (`01_lower_bound.md`). The numerical check was `theory/check_face_identification.py` (tag `pre-icml-refactor`).

> **In plain words.** The best directions depend on the true population only through *which piece* of a piecewise-linear function the true marginals fall in. A reference (pilot or public data) gives exactly the best directions as soon as its marginals fall in the same piece. That happens once the reference is closer to the truth than the piece's *margin*. A small margin means the reference needs more data.

---

## 1. Cells of the value function

Write $\mathcal B = \{Aq : q\in\Delta_d\}$ for the set of possible released marginals. Its affine hull is $b_0 + V$. The upper value function $U$ is concave and piecewise linear on $\mathcal B$, so $\mathcal B$ splits into finitely many **cells**. On each cell $R$, $U(b) = \lambda_R^\top b + \nu_R$ for one dual solution $(\lambda_R,\nu_R)$.

### Lemma 3 (the optimal face is constant inside a cell): proved

Suppose $b$ lies in the interior of a full-dimensional cell $R$, relative to $b_0+V$. Then
$$D^*(b) = \{(\lambda_R + u,\ \nu_R - t) : A^\top u = t\mathbf 1\},$$
which does not depend on $b$ inside $R$.

*Proof.*
1. $U$ is differentiable along $V$ at interior points of a full-dimensional cell, with gradient $\Pi_V\lambda_R$. So every $(\lambda,\nu)\in D^*(b)$ has $\Pi_V\lambda = \Pi_V\lambda_R$, i.e. $\lambda = \lambda_R+u$ with $u\perp V$.
2. A vector $u\perp V$ satisfies $A^\top u = t\mathbf 1$ for some $t$.
3. Then $\lambda^\top b + \nu = \lambda_R^\top b + t + \nu$, because $u^\top b = u^\top Aq = t$ for any $q\in\Delta_d$. Optimality forces $\nu = \nu_R - t$.
4. Feasibility is then $A^\top\lambda_R + \nu_R\mathbf 1\ge c$, which holds. $\square$

So FACE has the following property: with a reference whose marginals $\hat b$ lie in the interior of the same cell as $b_0$, it selects **the same direction as the oracle**. Its objective, the noise radius, is minimized over the same set.

## 2. Margin and the face-identification theorem

**Margin.** $\delta(p_0) = \operatorname{dist}_2\big(b_0,\ \partial R_0\big)$, where $R_0$ is the cell containing $b_0$ and the boundary is taken relative to $b_0+V$. Set $\delta = 0$ if $b_0$ lies on a boundary.

### Theorem 2 (face identification): proved given Lemma 3

If $\|\hat b - b_0\|_2 < \delta(p_0)$, then FACE at reference $\hat b$, with exact solves, returns the oracle direction. The resulting certificate then has the oracle's excess width, computed at the certification sample size and noise level.

If the face is wrong, the certificate is still valid; weak duality holds for every dual-feasible direction. The upper endpoint then carries an extra, non-vanishing term
$$\text{gap} = \lambda_{\hat R}^\top b_0 + \nu_{\hat R} - U(b_0) > 0 .$$

### Corollary 2 (how much reference data is needed): sketch, constants to check

Write $M$ for the number of kept released scopes and $k$ for the number of kept released cells.

- **Public sample of $m$ records**, $\hat b = A\hat p_m$.
  - Changing one record moves $\hat b$ by at most $\sqrt{2M}/m$ in $\ell_2$.
  - Also $E\|\hat b-b_0\|_2\le\sqrt{\operatorname{tr}(A\Sigma A^\top)/m}\le\sqrt{M/m}$.
  - McDiarmid then gives
  $$\Pr(\text{wrong face}) \le \exp\!\Big(-\frac{m\,(\delta-\sqrt{M/m})_+^2}{M}\Big).$$
  - So $m \gtrsim M/\delta^2$ public records suffice.
- **Private pilot of $m$ records**, with the reference being the $\ell_2$ projection of the noisy pilot release onto $\mathcal B$. Private-PGM computes this projection when it solves exactly.
  - Projection onto a convex set containing $b_0$ does not increase the distance to $b_0$.
  - So $\|\hat b - b_0\|\le\|A\hat p_m-b_0\| + s_m\|Z\|$.
  - With $s_m\propto M/(m\varepsilon)$ and $\|Z\|\approx\sqrt{k}$, the pilot needs
  $$m \gtrsim \frac{M}{\delta^2} + \frac{M\sqrt{k}}{\varepsilon\,\delta}.$$
  - The second term is the price of privacy in the pilot. It grows with the number of released cells $k$, which may explain why the pilot fails on Adult (large $k$) and works on nltcs (small $k$).

### Degenerate case

If $b_0$ lies on a cell boundary ($\delta=0$), nearby references select the direction of a neighbouring cell. That direction is still optimal at $b_0$, so the gap is 0, but it may be longer than the shortest one, $\kappa^*$. The loss is then a constant factor, not a gap.

---

## 3. Numerical check


Setup: nltcs, MST workload, pruned. Ten unreleased targets (five 2-way, five 3-way), with 7–17 kept scopes and 20–50 kept cells. Twenty reference draws per size. Pilot: Gaussian, $\varepsilon=1$, Private-PGM reference.

"Right face" means the direction is optimal at the true marginals (gap below $10^{-6}$ at both endpoints).

| reference | m = 100 | 300 | 1,000 | 3,000 | 10,000 |
|---|---|---|---|---|---|
| public sample | 0.70 | 0.97 | 1.00 | 1.00 | 1.00 |
| private pilot ($\varepsilon=1$) | – | 0.885 | 0.99 | 1.00 | – |

What the check shows:
- **There is a sharp transition, as Theorem 2 predicts.** Beyond a few hundred public records, or about 1,000 pilot records, the reference always picks the oracle direction.
- **The private pilot needs about 3× more records than public data.** This is the privacy term of Corollary 2.
- **Wrong-face gaps are small** (0.015–0.06) compared with the identified widths (0.08–0.45).
- **The $\ell_2$ distance condition is sufficient but conservative.** 5–33% of right-face draws lie farther from $b_0$ than the nearest wrong-face draw. Corollary 2's $M/\delta^2$ (about 1,400 records for $M=7$, $\delta\approx0.07$) overstates the need by about 5×. A sharper margin should measure the deviation only along the cell's facet normals.

**Consequence for the benchmark.** On nltcs at $n=10{,}000$, the 1,000-record pilot already finds the oracle face. So the pilot's modest gains there are *not* a direction problem: the oracle itself is only modestly better than the baselines in those conditions. The lower bound (draft 1) is what measures how much room exists. The next step is to report every method's excess width relative to $z_\alpha s\kappa^*$.


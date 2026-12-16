# Theory draft 6: covering the true value instead of the identified interval

Status: draft (2026-12-16). Proposition 6 and Corollary 4 are **proved** below. Theorem 4 is **proved** given the width bound of Lemma 6, and Lemma 6 is **proved** but has a known weakness under degeneracy (§4). Motivation: note 05, "A consequence for our own method".

## 1. Two guarantees

- **Release.** $y = b + \sigma Z$, with $Z\sim N(0,I_k)$ and $b = Ax$ for the true histogram $x\ge0$. Count form, as in drafts 3–4.
- **Identified interval.** $I(b) = [L, U]$, with width $\Delta = U - L$.
- **Set coverage** (drafts 1–4): $\Pr(I(b)\subseteq[\hat l,\hat u])\ge1-\alpha$. We certify each endpoint at $\alpha/2$.
- **Point coverage:** $\Pr(\theta\in[\hat l,\hat u])\ge1-\alpha$ for every histogram $x$ and every target value $\theta = c^\top x$. Since every value in $I(b)$ is the target of some histogram with the same marginals, this is coverage of every $\theta\in I(b)$, uniformly.

Point coverage is what an analyst needs: the true count. It is also the target in the econometrics literature (Imbens & Manski 2004; Stoye 2009) and what NAPSU-MQ's intervals claim.

## 2. Certificates with a common multiplier

**Directions.**
- Fix dual-feasible directions $(\lambda_u,\nu_u)$ for $U$ and $(\lambda_l,\nu_l)$ for $L$.
- They must be fixed before the data, or chosen from the fission half $f$ and applied to $g$ (draft 3). In the second case everything below holds conditionally on $f$, with $\sigma$ replaced by $\sigma_g$.

**Notation.**
- Spreads: $\sigma_u = \sigma\|\lambda_u\|_2$, $\sigma_l = \sigma\|\lambda_l\|_2$, and $\bar\sigma = \max(\sigma_u,\sigma_l)$.
- Certificates with a multiplier $c\ge0$:
$$\hat u = \lambda_u^\top y + \nu_u + c\,\sigma_u,\qquad \hat l = \lambda_l^\top y + \nu_l - c\,\sigma_l .$$
- Weak duality gives $U^+ := \lambda_u^\top b + \nu_u \ge U$ and $L^- := \lambda_l^\top b + \nu_l \le L$.

**Critical value.** For $\delta\ge0$, let $c_\alpha(\delta)$ be the root in $c\ge0$ of
$$\bar\Phi(c) + \bar\Phi(c+\delta) = \alpha .$$
It decreases in $\delta$, from $c_\alpha(0) = z_{\alpha/2}$ (set coverage) to $c_\alpha(\infty) = z_\alpha$.

### Proposition 6 (point coverage when the width is known)
For every $c \ge 0$ and every $\theta\in[L,U]$,
$$\Pr(\theta\notin[\hat l,\hat u]) \;\le\; \bar\Phi(c) + \bar\Phi(c + \Delta/\bar\sigma).$$
Hence $c = c_\alpha(\Delta/\bar\sigma)$ gives point coverage at level $1-\alpha$.

*Proof.*
1. **Split the miss into two tails.** $\Pr(\hat u<\theta) = \bar\Phi\big(c + (U^+-\theta)/\sigma_u\big) \le \bar\Phi\big(c+(U-\theta)/\sigma_u\big)$. Similarly $\Pr(\hat l>\theta)\le\bar\Phi\big(c+(\theta-L)/\sigma_l\big)$.
2. **Convexity.** Each bound is $\bar\Phi$ of an affine function of $\theta$, and that argument is at least $c\ge0$. On $[0,\infty)$, $\bar\Phi$ is convex. So the sum is convex in $\theta$, and its maximum over $[L,U]$ is at an endpoint.
3. **At $\theta = U$** the sum is $\bar\Phi(c) + \bar\Phi(c+\Delta/\sigma_l)\le\bar\Phi(c)+\bar\Phi(c+\Delta/\bar\sigma)$. The case $\theta = L$ is symmetric.
4. A union bound over the two tails finishes the proof. $\square$

The bias of non-optimal directions ($U^+ > U$) only helps coverage. It costs width, as in draft 4.

### Theorem 4 (finite-sample point coverage with the width unknown)
Let $0<\gamma<\alpha$. Let $\Delta_{lo}$ be any statistic, computed from the same release, with $\Pr(\Delta_{lo}\le\Delta)\ge1-\gamma$. Then
$$c = c_{\alpha-\gamma}(\Delta_{lo}/\bar\sigma)$$
gives point coverage at level $1-\alpha$, in finite samples.

*Proof.*
1. On $E = \{\Delta_{lo}\le\Delta\}$, monotonicity gives $c\ge c^\circ := c_{\alpha-\gamma}(\Delta/\bar\sigma)$, which is a constant.
2. The miss event $\{\theta\notin[\hat l,\hat u]\}$ shrinks as $c$ grows. So on $E$, a miss with $c$ implies a miss with $c^\circ$.
3. Therefore $\Pr(\text{miss})\le\Pr(E^c) + \Pr(\text{miss with } c^\circ)\le\gamma + (\alpha-\gamma)$, by Proposition 6.

No independence between $\Delta_{lo}$ and the certificates is needed. $\square$

**Numbers** ($\alpha = 0.05$, $\gamma = 0.005$; computed with scipy):

| $\Delta/\bar\sigma$ | 0 | 0.5 | 1 | 2 | $\ge3$ |
|---|---|---|---|---|---|
| $c_{0.05}/z_{0.05}$ (width known) | 1.192 | 1.076 | 1.022 | 1.001 | 1.000 |
| $c_{0.045}/z_{0.05}$ (Theorem 4) | 1.219 | 1.104 | 1.052 | 1.031 | 1.031 |

**Scale on nltcs.** The identified widths were about 3650 (median), while $\bar\sigma = \sigma\kappa \approx 39\times(1\text{–}1.2)$. So $\Delta/\bar\sigma\approx 80$, and the multiplier drops from $1.96$ to $1.70$: the noise part of each interval shrinks by about 13% (1.70/1.96 = 0.87). The identified part does not change.

### Corollary 4 (the lower bound is attained)
- **Any valid procedure pays $z_\alpha$.** Take any procedure with point coverage $1-\alpha$, uniformly over histograms. At a histogram whose target equals $U$, its upper end must satisfy $\Pr(\hat u\ge U)\ge1-\alpha$. So Theorem 1 of draft 1 applies to $\hat u$, and its median excess is at least $z_\alpha\,\sigma\,\kappa^*$.
- **Theorem 4 nearly attains it.** With oracle directions and $\Delta_{lo}\ge 3\bar\sigma$, Theorem 4's excess is $c\,\sigma\kappa^*$ with $c \le 1.031\,z_\alpha$ (table above). So it is within 3.1% of optimal at $\gamma=0.005$. The set-coverage certificate is within 19.2%.

## 3. A valid lower bound on the width (Lemma 6)

Weak duality bounds $U$ from above and $L$ from below. A lower bound on $\Delta$ needs the opposite direction: primal certificates.

**Construction.**
- Fix two linear maps $G_u, G_l$, chosen before the data or from $f$, with $A G_u b' = b'$ and $AG_lb' = b'$ for all $b'$ in the range of $A$. Example: the basic solution of a basis that is optimal at a reference.
- If $G_ub\ge0$, then $G_ub$ is a feasible histogram, so $U\ge c^\top G_u b$. Likewise, if $G_lb\ge0$, then $L\le c^\top G_lb$.
- Put $h = G_u^\top c - G_l^\top c$ and $R = [G_u; G_l]$, with rows $r_i$. Let $\gamma = \gamma_1+\gamma_2$, and let $m$ be the number of rows of $R$.
- **Feasibility check:** $r_i^\top y \ge z_{\gamma_2/m}\,\sigma\|r_i\|$ for every $i$.
- **Bound:** if the check passes, $\Delta_{lo} = \max\{0,\ h^\top y - z_{\gamma_1}\sigma\|h\|\}$. Otherwise $\Delta_{lo}=0$.

**Lemma 6.** $\Pr(\Delta_{lo} > \Delta) \le \gamma$.

*Proof.* $\Delta_{lo}>\Delta$ needs $\Delta_{lo}>0$. That can happen only if one of two things occurs:
- **The check passes although $Rb\not\ge0$.** Then some row has $r_i^\top(y-b) > z_{\gamma_2/m}\sigma\|r_i\|$. By a union bound over the $m$ rows, this has probability at most $\gamma_2$.
- **$Rb\ge0$, so $\Delta\ge h^\top b$, yet $h^\top y - z_{\gamma_1}\sigma\|h\| > h^\top b$.** This has probability $\gamma_1$. $\square$

## 4. Open points

1. **Degeneracy.**
   - Optimal bases of marginal LPs are usually degenerate: some basic components equal 0 at $b$, so the check fails.
   - Then $\Delta_{lo}=0$, and Theorem 4 falls back to $c_{\alpha-\gamma}(0) = z_{(\alpha-\gamma)/2}$, 2.3% wider than the set certificate.
   - Fixes to study:
     - mix the basic solution with a strictly positive linear solution;
     - test only the rows that are not identically 0 on the face.

   **The empirical pass rate of the check decides whether the point version is useful in practice.** Measure it on nltcs before implementing anything else.
2. **Short intervals.** When $\Delta\lesssim\bar\sigma$, Theorem 4 is close to set coverage anyway (table). Stoye's (2009) refinement could gain a little there, but probably isn't worth the complexity.
3. **Laplace noise.** Proposition 6 needs only symmetric, log-concave tails for the convexity step. This needs checking for the hybrid Laplace radius.
4. **Paper framing.**
   - Present set coverage as the conservative guarantee, and point coverage as the default for analysts.
   - Compare NAPSU-MQ against point coverage, where its claim lives.

## 5. Empirical check on nltcs (2026-12-16)

Script `theory/check_primal_width.py` and its results are kept at tag `pre-icml-refactor` (an exploratory check; not part of the paper's experiments). Setting: 30 MST releases at $\varepsilon=1$, the 10 targets of the coverage study, oracle choices throughout (an upper limit on what a data-driven choice reaches).

**Pass rate of the check in Lemma 6.**

| Primal map | Pass rate | Notes |
|---|---|---|
| one optimal vertex | 0.607 | 2-way targets nearly always pass. 3-way targets often fail: a vertex has a few small entries. |
| average of 5 optimal vertices | 0.633 | Helps some targets and hurts others, because averaging shrinks entries present in only one vertex. |

- **Exactness:** the primal map reproduced $b$ to within $7\times10^{-11}$ in every case.
- **Total width** ($\Delta + 2c\bar\sigma$), point vs set coverage:
  - median −0.3%, best −1.3%;
  - worst +2.3%, on the measured target, where $\Delta = 0$ and $\gamma$ is spent for nothing.
- **Why so small:** the median $\Delta/\bar\sigma$ is about 80, so the noise term is a small part of the interval.
- **Best case with $\Delta$ known**, as a function of $\Delta/\bar\sigma$:

  | $\Delta/\bar\sigma$ | 0.5 | 1 | 2 | 5 | 20 | 80 |
  |---|---|---|---|---|---|---|
  | width saved | 8.6% | 11.3% | 10.6% | 7.1% | 2.6% | 0.8% |

**Decision.**
- Keep Proposition 6, Theorem 4 and Corollary 4 as theory. They close the gap to the lower bound from 19.2% to 3.1%, and they state clearly which coverage notion we certify.
- Do not implement point coverage now.
- Revisit if the timing run finds regimes with $\Delta/\bar\sigma$ around 1–5 (small $n$, low $\varepsilon$). That is where the gain is largest, but also where $\Delta_{lo}$ is hardest to certify.

# Theory draft 4: efficiency of fission-based direction selection (claim C5)

Status: draft (2026-12-12). It builds on drafts 1–3. Notation is count form (draft 3, §1); only the upper endpoint is treated, and the lower one is symmetric.

## Setting

- **Release:** $y = b + \sigma Z$, with $b = Ax$, $x\ge 0$ the histogram, $Z\sim N(0,I_k)$. For MST these are the Log 2 rows.
- **Cone of possible marginals:** $B = \{Ax : x\ge0\}$, a polyhedral cone. Its span $L$ is the range of $A$, and $P_L$ is the orthogonal projection onto $L$.
- **Value function:** $U(b) = \max\{c^\top x: Ax=b, x\ge0\}$ is concave, positively homogeneous and piecewise linear on $B$. So $B$ is the union of finitely many polyhedral cones (**cells**) $R_1,\dots,R_m$, full-dimensional in $L$, with $U(b) = \lambda_i^\top b$ on $R_i$.
- **Cell directions:** for each cell let $\lambda_i$ be the minimum-norm optimal dual on its interior. It is unique by Lemma 3 of draft 2 applied in count form. Its norm is $\kappa_i=\|\lambda_i\|_2$.
- **True cell:** suppose $b$ lies in the interior (relative to $L$) of cell $R$. Its facets are $\{g_j^\top b' = 0\}$, $j=1,\dots,J$, with unit normals $g_j\in L$ pointing inward. The facet distances are $\delta_j = g_j^\top b > 0$.
- **The finite set of possible selections.** For every $b'\in B$, the optimal dual set $D^*(b')$ is a face of the dual polyhedron $P=\{\lambda: A^\top\lambda\ge c\}$. $P$ has finitely many faces, and each face has a unique minimum-norm element. Let $\Lambda$ be the finite set of these elements. It contains every cell direction $\lambda_i$.
- **Costs of a wrong selection:**
  - gap: $G = \max_{\lambda\in\Lambda}(\lambda^\top b - U(b))$;
  - extra length: $K = \max_{\lambda\in\Lambda}\|\lambda\|_2 - \kappa^*$, where $\kappa^* = \kappa_R$.

  Both are finite.

**Selection rule (fission-FACE).**
1. Draw $W\sim N(0,I_k)$ independently of everything, fix $\tau>0$, and set $f = y+\tau\sigma W$, $g = y - \sigma W/\tau$.
2. The reference marginals are $\hat b = \Pi_B(P_L f)$: first the orthogonal projection onto $L$, then the Euclidean projection onto the cone.
3. Return the minimum-norm optimal dual $\hat\lambda$ at $\hat b$; this is FACE with Gaussian radius and no sampling term.
4. Certify $\hat u = \hat\lambda^\top g + z\,\sigma_g\|\hat\lambda\|_2$, with $\sigma_g = \sigma\sqrt{1+\tau^{-2}}$ and $z = z_{\alpha/2}$.

## Lemma 5 (when the reference sees the right cell)

If $P_L f$ lies in the interior of $R$, then $\hat b = P_L f$ and $\hat\lambda = \lambda_R$.

*Proof.* $R\subseteq B$, so the projection onto $B$ fixes $P_Lf$. Inside the interior of $R$, the optimal dual set, and therefore its minimum-norm element, is constant (draft 2, Lemma 3). $\square$

## Theorem 3 (excess of fission-FACE)

With $\sigma_f=\sigma\sqrt{1+\tau^2}$ and $\bar\Phi = 1-\Phi$,
$$\mathbb E[\hat u - U(b)] \;\le\; z\,\sigma_g\,\kappa^* \;+\; p_\tau\,(G + z\,\sigma_g K),
\qquad p_\tau = \sum_{j=1}^J \bar\Phi\!\left(\frac{\delta_j}{\sigma_f}\right),$$
and $\Pr(\hat u < U(b)) \le \alpha/2$ for every $\tau$, whatever the cell structure.

*Proof.*
1. **Validity.** $\hat\lambda$ is a function of $f$, and $f$ is independent of $g\sim N(b,\sigma_g^2 I)$ (draft 3, Proposition C4). Weak duality gives $U(b)\le\hat\lambda^\top b$. So, conditionally on $f$, $\Pr(\hat u<U(b)\mid f)\le\Pr(\hat\lambda^\top(g-b) < -z\sigma_g\|\hat\lambda\|\mid f) = \alpha/2$.
2. **Decomposition.** $\hat u - U(b) = (\hat\lambda^\top b - U(b)) + \hat\lambda^\top(g-b) + z\sigma_g\|\hat\lambda\|$. The middle term has conditional mean zero.
3. **Right cell.** On the event $E=\{P_Lf\in\operatorname{int}R\}$, Lemma 5 gives a zero gap and $\|\hat\lambda\|=\kappa^*$.
4. **Wrong selection.** On $E^c$, the projection $\hat b$ may lie in another cell or on the boundary of $B$. In either case $\hat\lambda$ is the minimum-norm element of the face $D^*(\hat b)$, so $\hat\lambda\in\Lambda$, its gap is at most $G$, and $\|\hat\lambda\|\le\kappa^*+K$.
5. **Probability of a wrong cell.** $P_L f - b = \sigma_f P_L Z'$ with $Z'\sim N(0,I)$. Each $g_j^\top P_L Z' = g_j^\top Z'$ is standard normal, since $g_j\in L$ has unit norm. A union bound over the facets gives $\Pr(E^c)\le p_\tau$. $\square$

**Remarks.**
- **Only facet distances matter, not the dimension $k$.** This improves Corollary 2 of draft 2, whose $\ell_2$-ball condition carried a $\sqrt k$ factor and was about 5× conservative on nltcs.
- **Scale.** $U$ is homogeneous, so $\delta_j = n\,\delta_j^{\text{rel}}$, where $\delta_j^{\text{rel}}$ are the facet distances of the proportion vector. With $\sigma\propto1/\sqrt\rho$, the probability of a wrong cell is governed by $m = n\sqrt\rho\,\min_j\delta^{\text{rel}}_j$: the *margin-to-noise ratio*.

## Corollary 3 (fission is asymptotically efficient)

Let $m=\min_j\delta_j/\sigma$, and keep $J$, $G/\sigma$ and $K$ fixed. For any $c>2$, the choice
$$\tau_m = \frac{m}{\sqrt{2c\log m}}$$
gives, as $m\to\infty$,
$$\frac{\mathbb E[\hat u - U(b)]}{z\,\sigma\,\kappa^*} \;=\; 1 + \frac{c\log m}{m^2}\,\big(1+o(1)\big).$$

Combined with Theorem 1 (draft 1), whose bound uses $z_\alpha$ where we use $z_{\alpha/2}$: the expected excess of fission-FACE approaches the best that any valid procedure can achieve, up to the factor $z_{\alpha/2}/z_\alpha$, which comes only from splitting $\alpha$ between the endpoints.

*Proof.* There are two terms in Theorem 3.
- **Noisier certification:** $\sigma_g/\sigma = \sqrt{1+\tau_m^{-2}} = 1 + \tfrac{1}{2\tau_m^2} + O(\tau_m^{-4}) = 1 + \tfrac{c\log m}{m^2} + O\big(\tfrac{\log^2 m}{m^4}\big)$.
- **Wrong cell:** $\bar\Phi(x)\le e^{-x^2/2}$ gives $p_{\tau_m}\le J\exp\!\big(-\tfrac{m^2}{2(1+\tau_m^2)}\big) = J\,m^{-c}\,(1+o(1))$. Its contribution relative to $z\sigma\kappa^*$ is $O(m^{-c}) = o(\log m/m^2)$, because $c>2$. $\square$

## What this predicts (to test in E4, written before running)

- **P6.** At fixed $\tau$, fission's excess ratio to ORACLE is about $\sqrt{1+\tau^{-2}}$ whenever the cell is identified. This was already observed on nltcs at $\varepsilon=1$: 1.05 vs 1.054 at $\tau=3$, and 1.11 vs 1.118 at $\tau=2$.
- **P7.** The ratio departs from $\sqrt{1+\tau^{-2}}$ only when the margin-to-noise ratio $m/\sqrt{1+\tau^2}$ is below about 2. This happens first for small $n\sqrt\rho$: titanic, and $\varepsilon\le0.3$.
- **P8.** Larger $\tau$ helps on data with large margins and hurts on data with small margins. A fixed $\tau=3$ is a reasonable default; the theorem's $\tau_m$ needs $m$, which can be estimated only from information independent of $g$ (for example the 1-way log or a public sample).

## Implementation consequences

- The theorem's reference is the exact projection $\Pi_B(P_L f)$. The current code uses a Private-PGM fit to $f$ instead, which is approximately a least-squares projection but not exactly. **Action:** implement the exact projection, a QP over clique marginals ($\min\|A_f\mu - f\|^2$ subject to $\mu\ge0$, $M\mu=0$), and use it in the main experiments. Keep PGM as an ablation.
- Validity never depends on the reference (Theorem 3, part 1). Only the width does.

## Open points

1. $p_\tau$ uses a union bound over facets. The facets of a cell are not enumerated in practice; the bound is for interpretation, and E4 tests it empirically.
2. The mean excess uses the minimum-norm optimal dual. In the factored code that is the SOCP solution, up to solver accuracy.
3. Degenerate $b$ (on a cell boundary): Theorem 3 still bounds the excess, but $\kappa^*$ is then the minimum over the adjacent cells, and $G$ and $K$ refer to the cells that are not optimal at $b$.

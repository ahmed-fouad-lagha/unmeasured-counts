# Theory draft 1: problem statement and a local lower bound

Status: draft for checking (2026-12-12). Statements marked **proved** have a
complete proof below. Those marked **sketch** still need a full proof.
The numerical check is in `experiments/lower_bound.py` (count form since the refactor).

---

## 1. Problem

**Data.**
- A finite domain $\mathcal X$ with $|\mathcal X| = d$.
- An unknown population distribution $p \in \Delta_d$ (the simplex).
- A sample of $n$ i.i.d. records, with empirical distribution $\hat p_n$.

**Release.** The marginal operator $A \in \{0,1\}^{k\times d}$ has one row per released cell; each column has exactly $M$ ones, where $M$ is the number of released scopes. The curator releases

$$\tilde b = A\hat p_n + sZ,\qquad Z_j \overset{iid}{\sim} \text{Laplace}(0,1)\ \text{or}\ N(0,1).$$

The scale $s$ is fixed by the mechanism: $s = 2M/(n\varepsilon)$ for Laplace with $\varepsilon$-DP, and the zCDP formula for Gaussian. We take the release as given and do not design the mechanism.

**Target.** The target is $\theta(p) = c^\top p$ for a fixed $c\in\mathbb R^d$. The released marginals $b = Ap$ do not determine it. They only determine the *identified interval*

$$I(b) = [L(b), U(b)],\qquad U(b) = \max\{c^\top q : Aq = b,\ q\in\Delta_d\},$$

and $L(b)$ is the matching minimum.

**Goal.** Find a function $\tilde b \mapsto [\hat l, \hat u]$ with
$$\Pr_p\big(I(Ap) \subseteq [\hat l,\hat u]\big) \ge 1-\alpha \quad \text{for every } p\in\Delta_d,$$
and with the smallest possible *excess width*
$(\hat u - U(Ap)) + (L(Ap) - \hat l)$.

**Dual form.** When the LP is feasible, strong duality gives
$$U(b) = \min_{\lambda,\nu}\{\lambda^\top b + \nu : A^\top\lambda + \nu \mathbf 1 \ge c\}.$$
Write $D^*(b)$ for the set of minimizers $(\lambda,\nu)$. Any feasible $(\lambda,\nu)$ satisfies $U(b)\le \lambda^\top b + \nu$ for *every* $b$ (weak duality). This is why our certificates stay valid with any direction fixed before the data.

**Notation.**
- $V = \{Aw : \mathbf 1^\top w = 0\}$ is the set of directions in which the released marginals can move. $\Pi_V$ is the orthogonal projection onto $V$.
- Components of $\lambda$ orthogonal to $V$ carry no information. If $u\perp V$, then $A^\top u = t\mathbf 1$ for some $t$, so it can be folded into $\nu$. Hence we can take $\lambda\in V$ without loss of generality.

**Key quantity.**
$$\kappa^*(p_0) = \min_{(\lambda,\nu)\in D^*(Ap_0)} \|\Pi_V \lambda\|_2 .$$

> **In plain words.** Among all the "best" directions for the true population, $\kappa^*$ is the length of the shortest one. Noise along a direction is proportional to its length, so a shorter best direction means less noise in the certificate.

---

## 2. Results

### Lemma 1 (local linearity): proved (standard)

Let $p_0$ lie in the relative interior of $\Delta_d$, so every cell is positive, and let $\mathbf 1^\top w = 0$. Then there is $\bar t>0$ such that for $0\le t\le \bar t$,
$$U(A(p_0+tw)) = U(Ap_0) + t\min_{(\lambda,\nu)\in D^*(Ap_0)} \lambda^\top Aw .$$

*Proof.*
- $U$ is the optimal value of an LP as a function of its right-hand side, so it is concave and piecewise linear in $b$. Its superdifferential at $b_0$ is the optimal dual set $D^*(b_0)$ (projected to $\lambda$); see Bertsimas & Tsitsiklis (1997, §5.2) or Rockafellar (1970, Thm 29.1).
- Hence its one-sided directional derivative is $\min_{\lambda\in D^*}\lambda^\top v$.
- Piecewise linearity makes this exact on a small segment.
- The point $p_0+tw$ stays in $\Delta_d$ for $t\le \min_x p_0(x)/\|w\|_\infty$. $\square$

### Lemma 2 (least-favourable direction): proved

$$\sup_{v\in V,\ \|v\|_2\le 1}\ \min_{(\lambda,\nu)\in D^*}\lambda^\top v \;=\; \kappa^*.$$
If $\kappa^*>0$, the supremum is attained at $v^* = \Pi_V\lambda^*/\kappa^*$, where $\lambda^*$ attains $\kappa^*$.

*Proof.*
- The function $(v,\lambda)\mapsto\lambda^\top v$ is bilinear.
- The unit ball of $V$ is compact and convex; the projection of $D^*$ onto $\lambda$ is a closed convex polyhedron.
- Sion's minimax theorem therefore lets us swap sup and min:
  $\min_\lambda \sup_{\|v\|\le1, v\in V}\lambda^\top v = \min_\lambda\|\Pi_V\lambda\|_2 = \kappa^*$.
- At the saddle point, $v^*$ is the normalised projection of the minimizer. $\square$

### Theorem 1 (lower bound, Gaussian noise, privacy term): proved

Setting: the privacy-only model $\tilde b = Ap + sZ$ with $Z\sim N(0,I_k)$. This is the population release, i.e. the sampling term is switched off. Let $p_0$ lie in the relative interior of $\Delta_d$ and let $\alpha\in(0,1/2)$.

Fix $q\in(0,1)$ with $z_\alpha+\Phi^{-1}(q)>0$. There are $\bar s>0$ and $C$, depending on $(A,c,p_0,\alpha,q)$, with the following property. (Corrected 2026-12-17: the neighbourhood $C = (z_\alpha+\Phi^{-1}(q))\|w\|_1$ grows with $q$, so the constants cannot be uniform in $q$; the median case $q=1/2$ is unaffected.) Take any $s\le\bar s$ and any upper bound $\hat u(\tilde b)$, possibly randomized, that is valid at level $\alpha$, i.e. $\Pr_p(\hat u\ge U(Ap))\ge1-\alpha$, at every $p\in\Delta_d$ with $\|p-p_0\|_1\le C s$. Then
$$\Pr_{p_0}\Big(\hat u - U(Ap_0) < s\,\kappa^*(p_0)\,\big(z_\alpha + \Phi^{-1}(q)\big)\Big) \le q .$$
In particular, the **median excess is at least $z_\alpha\, s\,\kappa^*(p_0)$**.

*Proof.*
1. Take $v^*$ from Lemma 2 and $w$ with $Aw=v^*$, $\mathbf 1^\top w=0$.
2. Put $t_1 = s(z_\alpha+\Phi^{-1}(q))$ and $p_1 = p_0 + t_1 w$. For $s\le\bar s$, $p_1\in\Delta_d$, and Lemma 1 gives $U(Ap_1) = U(Ap_0) + t_1\kappa^*$.
3. Consider the test $\phi = \mathbf 1\{\hat u < U(Ap_1)\}$. Validity at $p_1$ gives $E_{p_1}\phi\le\alpha$.
4. So $\phi$ is a level-$\alpha$ test of $H_0: p=p_1$ against $p=p_0$. The two release laws are $N(b_0+t_1v^*, s^2 I)$ and $N(b_0, s^2I)$. By Neyman–Pearson, the most powerful test rejects for small $T = v^{*\top}(\tilde b-b_0)/s$. Its power at $p_0$ is $\Phi(t_1/s - z_\alpha) = q$.
5. Hence $\Pr_{p_0}(\hat u < U(Ap_0)+t_1\kappa^*)\le q$. $\square$

### Corollary 1 (the oracle FACE certificate is exactly optimal): proved

Let $(\lambda^*,\nu^*)\in D^*(Ap_0)$ attain $\kappa^*$, with $\lambda^*\in V$. The certificate
$$\hat u = \lambda^{*\top}\tilde b + \nu^* + z_\alpha s\|\lambda^*\|_2$$
has these properties:
- It is valid at level $\alpha$ for **every** $p$: it is dual feasible, so weak duality applies, and $\lambda^{*\top}Z\sim N(0,\|\lambda^*\|^2)$.
- At $p_0$ its excess is $s\lambda^{*\top}Z + z_\alpha s\kappa^*$. Every quantile of this equals the bound in Theorem 1.

So no valid procedure beats it at $p_0$, at any quantile.

This is exactly what our FACE selection computes when the reference equals $p_0$. FACE minimizes the noise radius over the optimal face, and with Gaussian noise and no sampling term that radius is $z s\|\lambda\|_2$. On the 4-cycle check below, FACE returns a direction of length exactly $\kappa^*$.

> **In plain words.** If we knew which "best directions" belong to the true population, our method could not be improved, not even by a little. The remaining loss comes from three places:
> 1. not knowing those directions (data-free, pilot, or public reference);
> 2. how we handle the sampling term;
> 3. splitting the error budget between the two endpoints.

**Remark (two endpoints).**
- The interval needs both endpoints. Coverage of the interval at $1-\alpha$ implies each endpoint at $1-\alpha$, so Theorem 1 applies to each endpoint with $z_\alpha$.
- We certify each endpoint at $\alpha/2$, which costs at most $z_{\alpha/2}/z_\alpha = 1.19$ at $\alpha=0.05$.
- Joint calibration of the two correlated endpoint statistics, in the style of Imbens & Manski (2004) and Stoye (2009), can close part of this gap.

### Theorem 1′ (Laplace noise): proved, constant not sharp

Same setting with $Z_j$ i.i.d. Laplace$(0,1)$. The median excess is at least $(1-2\alpha)\,s\,\kappa^*(p_0)$.

*Proof.*
- Same construction, with $t_1 = (1-2\alpha)s$.
- Use $\mathrm{KL}(\mathrm{Lap}(0,s)\,\|\,\mathrm{Lap}(\mu,s)) = |\mu|/s+e^{-|\mu|/s}-1\le\mu^2/(2s^2)$, then Pinsker. Together these give $\mathrm{TV}\le t_1/(2s)$.
- So $\Pr_{p_0}(\phi=1)\le\alpha+\mathrm{TV}\le 1/2$. $\square$

The oracle Laplace certificate is within a constant factor of this. Its radius is at most $s(2\gamma\|\lambda\|_\infty + 2\sqrt\gamma\|\lambda\|_2)$, with $\gamma=\log(2/\alpha_p)$. The constant in the proof is loose (it comes from Pinsker); the exact Laplace tail used in practice is much closer.

### Proposition 2 (with sampling): sketch

With sampling, the CLT gives $\tilde b \approx N(Ap,\ \Omega_p)$ with
$$\Omega_p = A\Sigma_pA^\top/n + s^2 I,\qquad \Sigma_p = \operatorname{diag}(p)-pp^\top.$$
The same argument, run in the $\Omega^{-1}$ geometry (local asymptotic normality / Le Cam), gives the asymptotic lower bound
$$\text{median excess} \gtrsim z_\alpha \min_{(\lambda,\nu)\in D^*}\sqrt{\lambda^\top\Omega_{p_0}\lambda}.$$
Our certificate bounds the sampling and privacy parts separately, so its oracle version is within a factor of about $\sqrt2\, z_{\alpha/4}/z_\alpha$ of this.

**Finding.** FACE currently scores the sampling term by the *range* of $g=A^\top\lambda$ (Hoeffding). The bound says the right score is the *variance* $\lambda^\top A\Sigma_{p_0}A^\top\lambda$, which the reference supplies. A variance-aware selection is a concrete improvement suggested by the theory. It could be certified with Bernstein or empirical-Bernstein bounds, or with Clopper–Pearson in the two-valued case.

---

## 3. What this tells us (and what to prove next)

1. **The benchmark for "good" is now precise.** Report each method's excess width divided by $z_\alpha s\kappa^*$, or by the Proposition 2 quantity. A ratio near 1 means near-optimal. This gives the paper an absolute yardstick, not just "better than BOX-CP".

2. **$\kappa^*$ depends on $p_0$ only through which optimal face $D^*(Ap_0)$ is active.**
   - There are finitely many faces. So learning directions amounts to *identifying the face*, which is a classification problem.
   - A pilot or public sample succeeds exactly when it picks the right face. How hard that is depends on the **margin**: how far $p_0$ is from the boundary between faces.
   - Next theorem (Question 2): the probability of the wrong face is at most $\exp(-m\cdot\text{margin}^2/\text{noise}^2)$ for a pilot of $m$ records, and the excess then equals the oracle's.
   - This predicts when the pilot works. Adult has many cells and small margins, which would explain the pilot's failure there.

3. **Question 3 (no pilot, no public data).** Since there are finitely many faces, certifying uniformly over the candidate faces costs only a $\log(\#\text{faces})$ factor. Whether that number is small on real workloads is open; it can be measured.

---

## 4. Numerical check (`experiments/lower_bound.py` (count form since the refactor))

Setup:
- Instance: 4 variables (cards 2,3,2,3), cycle workload, unreleased 3-way cell.
- Six interior populations, Dirichlet(3.0) and Dirichlet(0.7), seeds 1–3.
- Gaussian noise, $s=0.01$, privacy only.

| check | result |
|---|---|
| $(U(b_0+tv^*)-U_0)/t$ for $t\in\{10^{-4},10^{-3},5\cdot10^{-3}\}$ | $=\kappa^* = 0.670820$ (all populations) |
| FACE direction length (oracle reference) | $=\kappa^*$ |
| median excess of oracle certificate $/(z_\alpha s\kappa^*)$ | 0.994–1.004 (50k–200k draws) |
| coverage of the oracle upper bound | 0.948–0.952 (target 0.95) |

**Limitation of this check.** In this small instance all six populations share the same optimal face, so $\kappa^*$ never changes. A stronger check needs instances where the face changes with $p_0$ (real workloads such as nltcs). That is the next step, together with the face-identification theorem.

---

## References

- Bertsimas, D. & Tsitsiklis, J. (1997). *Introduction to Linear Optimization*, §5.2 (sensitivity analysis).
- Rockafellar, R. T. (1970). *Convex Analysis*, Thm 29.1.
- Sion, M. (1958). On general minimax theorems. *Pacific J. Math.* 8(1).
- Imbens, G. & Manski, C. (2004). Confidence intervals for partially identified parameters. *Econometrica* 72(6).
- Stoye, J. (2009). More on confidence intervals for partially identified parameters. *Econometrica* 77(4).
- Cai, T., Wang, Y. & Zhang, L. (2021). The cost of privacy: optimal rates of convergence for parameter estimation with differential privacy. *Ann. Statist.* 49(5). (Minimax over mechanisms; our bound is for a *given* mechanism.)

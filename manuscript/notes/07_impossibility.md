# Note 7: no valid interval is narrower than the identified interval

Status: draft (2026-12-16). Theorem 5 and Corollaries 5–6 are **proved** below. The argument is standard in partial identification (Manski 2003; Imbens & Manski 2004). What is new is its consequence for uncertainty quantification from private synthetic data. §4 states what we can and cannot claim.

## 1. Setting

**Notation.**
- A dataset is a histogram $x \in \mathbb Z_{\ge 0}^{\mathcal X}$. The target is a count $\theta(x) = c^\top x$.
- A mechanism $\mathcal M$ maps $x$ to a random output, for example MST's measurement logs. A synthetic dataset, or any analysis of one, is a further function of that output.
- **Statistic read by the mechanism.** $T(x)$ is a statistic such that the law of $\mathcal M(x)$ depends on $x$ only through $T(x)$:
  $$T(x) = T(x') \;\Rightarrow\; \mathcal M(x) \overset{d}{=} \mathcal M(x').$$
- **Examples of $T$:**
  - *Fixed workload*, as in NAPSU-MQ's own experiments, census noisy tables, or certification given a fixed tree: $T(x) = Ax$, the measured marginals.
  - *MST*: the private tree is selected from noisy one-way counts and from exponential-mechanism scores that read every two-way marginal. So $T(x)$ is the set of all one- and two-way marginals.
  - *AIM*: the workload marginals, plus every marginal it may measure.
- **Identified interval relative to $T$:** $L_T(x) = \min\{\theta(x') : T(x') = T(x)\}$ and $U_T(x) = \max\{\cdot\}$, over histograms $x'$. Its width is $\Delta_T(x) = U_T - L_T$.

**Interval procedure.** Any map, possibly randomized, from the mechanism's output to an interval $[\hat l, \hat u]$. This includes:
- NAPSU-MQ's Rubin's-rules intervals;
- bootstrap intervals computed on synthetic data;
- our certificates.

It is **valid at level $1-\alpha$** if $\Pr_x(\hat l \le \theta(x) \le \hat u) \ge 1-\alpha$ for every dataset $x$.

## 2. Results

### Theorem 5 (the identified interval is unavoidable)
If an interval procedure is valid at level $1-\alpha$, then for every dataset $x$,
$$\Pr_x\big([L_T(x),\,U_T(x)] \subseteq [\hat l, \hat u]\big) \;\ge\; 1-2\alpha .$$
In particular, $\Pr_x(\hat u - \hat l \ge \Delta_T(x)) \ge 1-2\alpha$. For $\alpha<1/4$, the median width is at least $\Delta_T(x)$.

*Proof.*
1. Let $x_-$ and $x_+$ attain $L_T(x)$ and $U_T(x)$. Then $T(x_-) = T(x_+) = T(x)$.
2. So the interval has the same law under $x$, $x_-$ and $x_+$. Call that law $P$.
3. Validity at $x_-$ and at $x_+$ gives $P(\hat l > L_T)\le\alpha$ and $P(\hat u < U_T)\le\alpha$.
4. A union bound gives $P(\hat l \le L_T,\ \hat u \ge U_T)\ge 1-2\alpha$. $\square$

### Corollary 5 (narrow model-based intervals must fail somewhere)
Suppose a procedure returns an interval narrower than $\Delta_T(x)$ with probability more than $2\alpha$ under some $x$. Then some dataset $x'$ with $T(x') = T(x)$ has coverage below $1-\alpha$ — the same release law, so the analyst cannot tell $x'$ from $x$.

- *Reading:* a model fills in what the mechanism did not read. Its interval is valid only for the datasets the model favours, never uniformly.
- *Example:* on nltcs ($\varepsilon = 1$, 100 releases), NAPSU-MQ's median width on unmeasured targets was 302. Every interval was at most 0.25 of its target's identified width given the selected tree (median 3650). Conditionally on the tree, Corollary 5 applies to every target. Unconditionally (MST reads all two-way marginals; §3.1) it applies to the five triple targets.

### Corollary 6 (the error of a synthetic count)
Let $\hat\theta$ be any point estimate computed from the output, such as the target's count in a synthetic dataset. Then
$$\max_{x' :\, T(x') = T(x)} \Pr_{x'}\big(|\hat\theta - \theta(x')| \ge \Delta_T(x)/2\big) \;\ge\; 1/2 .$$

*Proof.*
- With $x_\pm$ as above, $|\hat\theta - L_T| + |\hat\theta - U_T| \ge \Delta_T$.
- So, under the common law $P$, at least one of the two absolute errors is at least $\Delta_T/2$.
- Hence $P(|\hat\theta - L_T|\ge\Delta_T/2) + P(|\hat\theta - U_T|\ge\Delta_T/2) \ge 1$. $\square$

*Reading:* a synthetic dataset can be off by half the identified width on a dataset that the release cannot distinguish from the real one. On nltcs that is about 1800 people for a typical target.

### Combined with Theorem 1
Under Gaussian noise and a fixed workload, the certificate pays the identified width plus the noise term, and both are unavoidable.
- Theorem 5 says the identified width is unavoidable.
- Theorem 1 says each endpoint must also pay $z_\alpha\sigma\kappa^*$ beyond it.

So the certificate's excess over $\Delta$ is optimal up to the $z_{\alpha/2}/z_\alpha$ factor (note 06 removes most of that factor).

## 3. Scope (what the theorem needs)

1. **$T$ is what the mechanism reads, not what it publishes.**
   - For adaptive mechanisms, $T$ includes everything the selection step reads. For MST, that is all two-way marginals.
   - So for MST, Theorem 5 constrains targets that the two-way marginals do not determine: three-way cells, for example. For a pair target, $\Delta_T = 0$ under MST.
   - For fixed workloads, including NAPSU-MQ with fixed queries, $T$ is the measured marginals and the theorem covers every unmeasured target.
   - The nltcs experiment used MST's selection in NAPSU-MQ. Pair targets there are covered by the fixed-tree version only, conditionally on the tree, which is not Theorem 5 as stated. The triples are covered as stated, once $\Delta_T$ is computed relative to all two-way marginals.

   **Done (2026-12-17).** $\Delta_T$ relative to all two-way marginals for the nltcs triples (true data; NAPSU-MQ from `results/napsu_mq/nltcs_eps1.csv`, 100 releases, $\varepsilon = 1$):

   | Target | Truth | $\Delta$, all pairs | $\Delta$, MST tree (median) | NAPSU width (median, max) | NAPSU narrower than all-pairs $\Delta$ | NAPSU coverage |
   |---|---|---|---|---|---|---|
   | (3, 10, 12) | 14857 | 471 | 4648 | 374, 490 | 0.97 | 0.00 |
   | (0, 7, 12) | 8183 | 686 | 11097 | 296, 389 | 1.00 | 0.00 |
   | (0, 1, 12) | 2868 | 1003 | 3268 | 140, 190 | 1.00 | 0.00 |
   | (6, 14, 15) | 3080 | 1273 | 5347 | 134, 209 | 1.00 | 0.00 |
   | (0, 8, 10) | 5971 | 8 | 6997 | 225, 330 | 0.00 | 0.00 |

   **What this means:**
   - Unconditionally, under MST's adaptive selection, Theorem 5 applies to four of the five triples (NAPSU-MQ is narrower than the all-pairs width in 97–100% of releases), but the forced width is modest: 471–1273, not 3000–11000.
   - The large widths are relative to the tree MST *publishes*. The certificate must use those (it sees only the published marginals); the impossibility argument, stated for what the mechanism *reads*, gives the smaller widths.
   - (0, 8, 10) is nearly determined by the two-way marginals, yet NAPSU-MQ never covers it. Its failure there is model error given the measured tree, not an unavoidable width. Theorem 5 explains narrow intervals failing; it does not explain all of NAPSU-MQ's misses.
   - **For the paper:** state Theorem 5 for fixed workloads (census tables, NAPSU-MQ's own setting, analyses given the published tree), and report the all-pairs widths as the honest unconditional version under MST. The same-marginals demonstration (§5) should use a fixed workload.
2. **Integers.** $L_T$ and $U_T$ are over integer histograms.
   - For decomposable releases and full-table cells, the integer bounds equal the LP bounds (Dobra & Fienberg, Theorem 1).
   - Otherwise, the LP width is an upper bound on $\Delta_T$. The theorem should be stated with the integer width, and the gap reported if it is ever material.
3. **No sampling model.** The guarantee is per dataset, which is the target of DP releases.
   - For a population target, $x$ is a sample. The same argument applies with $T$ the population quantity the mechanism's law depends on, and gives the population identified interval.

## 4. What we claim, and what we do not

**We claim:**
- for statistics the mechanism does not read, every valid interval contains the identified interval with probability at least $1-2\alpha$;
- intervals from model-based synthetic data (NAPSU-MQ, and any post-processing) that are narrower must undercover some dataset the release cannot distinguish;
- our certificates attain this width plus an optimal noise term.

**We do not claim:**
- novelty of the argument (cite Manski, and Imbens–Manski);
- that NAPSU-MQ is wrong in its own setting. Its paper measures the marginals its analysis needs, and its authors state that coverage is not guaranteed when the queries "do not contain enough information" (Räisä et al. 2023, pp. 6, 9).

## 5. A demonstration this suggests (proposed, not run)

**Two datasets with the same measured marginals:**
- the real nltcs;
- a dataset $x_+$ whose target count equals $U_T$.

Run NAPSU-MQ (fixed queries) on both:
- by Theorem 5 its intervals have the same law;
- whichever dataset its model does not favour gets no coverage.

**Practical point:** $x_+$ must be an integer histogram with the same measured marginals. For a tree release it can be built from the LP solution at $U$ by the Dobra–Fienberg construction.

**Cost:** NAPSU-MQ at about 3 minutes per release, on one dataset.

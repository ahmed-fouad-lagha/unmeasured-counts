# Identifiability and Geometry in Private Structural Certification

**Author**: Ahmed F. Lagha  
**Document**: `docs/paper3_manuscript.md`  
**Date**: August 2026  
**Status**: Full Compiled Manuscript (Sections 1–9 with Audited Citations)

---

## Abstract

Differentially private workload releases introduce measurement uncertainty, but privacy noise is not necessarily the only source of uncertainty about a downstream structural target. Even with exact workload answers, the released measurements may fail to identify the target functional. We study finite-sample structural certification from differentially private workloads over finite discrete domains, explicitly separating identification ambiguity from sampling and privacy uncertainty. We first construct simultaneous workload-space certificates by optimizing a linear structural functional over distributions compatible with finite-sample and Laplace uncertainty. We then develop target-aware directional certificates that use dual representations to concentrate uncertainty along target-relevant directions. We characterize global point identification through a row-span condition, derive an exact decomposition of the raw target-aware certificate width, establish conditional invariance to nuisance queries at fixed privacy scale, and prove by construction that neither certification geometry universally dominates the other. Experiments on controlled instances and three tabular datasets reveal an identification-dependent empirical regime. Target-aware private adaptation yields lower mean width than the workload-space certificate in 25 of 27 point-identified conditions and in 85.1% of corresponding paired trials, whereas the workload-space certificate is narrower in all 27 partially identified conditions. These results show that private structural uncertainty is governed jointly by measurement error and identification geometry, motivating certification methods that account for both.

---

## 1. Introduction

Differential privacy provides a rigorous guarantee about what an adversary can learn from the inclusion or exclusion of an individual in a dataset. In many applications, however, releasing private information is only the beginning of the analytical task. An analyst may receive a collection of noisy marginals, counts, or other workload measurements and ultimately care about a different quantity: a structural property of the underlying population distribution. The relevant question is then not only **how accurately the workload was released**, but also **what the released workload is capable of establishing about the target**.

These two questions are different. Let $p$ denote a distribution over a finite domain, let $A p$ denote a workload of linear measurements, and suppose the target is a linear structural functional $S(p) = c^\top p$. Even if $A p$ were known exactly, it need not determine $S(p)$. Two distributions may agree on every workload measurement while assigning different values to the target. The resulting uncertainty is an identification property of the workload-target pair; it exists independently of finite-sample error and differential-privacy noise. Privatization then acts on top of this ambiguity by replacing exact population measurements with uncertain ones.

This distinction is obscured if a private workload is summarized by a single reconstructed distribution. Reconstruction methods can provide useful synthetic data or approximations to the underlying distribution, but selecting one reconstruction does not by itself establish which target values are ruled out by the released information. For certification, the natural object is instead the **set of distributions compatible with the release**. Given lower and upper bounds $\ell$ and $u$ on the population workload, we consider
$$\mathcal P_W([\ell, u]) = \{p \in \Delta_m : \ell \le A p \le u\},$$
and certify $S(p)$ through its sharp minimum and maximum over this set. Exact workload measurements recover the population identified set; sampling and privacy uncertainty enlarge it.

We develop this perspective for finite discrete domains, linear structural functionals, and workloads released under pure $\varepsilon$-differential privacy. Our first construction, which we call the **BOX certificate**, simultaneously bounds the workload coordinates using finite-sample concentration and Laplace-noise bounds and then solves the resulting structural optimization problem. This preserves the complete intersection between the workload uncertainty region and the probability simplex. We contrast it with a **target-aware directional certificate**, obtained from dual representations of the upper and lower structural bounds. Rather than controlling every workload coordinate simultaneously, the latter concentrates sampling and privacy uncertainty along directions that are directly relevant to the target.

The comparison between these approaches is governed by identification geometry. We characterize global point identification algebraically: the target is point identified for every feasible workload answer exactly when its coefficient vector lies in the row span of the workload augmented by the simplex normalization constraint. For target-aware certification, we derive an exact decomposition of the raw certificate width into population identification ambiguity, a reference-induced dual gap, directional measurement uncertainty, and realized workload displacement. We further show that target-relevant directional uncertainty is invariant to zero-extended nuisance queries when the privacy scale is held fixed, while carefully distinguishing this geometric property from the increased sensitivity that can arise when additional queries are jointly released under a fixed privacy budget.

Importantly, these results do not imply that target-aware certification should always be preferred. Workload-space certification retains the intersection of multiple constraints, whereas directional certification summarizes the relevant uncertainty through selected dual directions. We construct explicit finite-domain instances in which the target-aware certificate is narrower, the BOX certificate is narrower, and the two are equal, establishing **no universal dominance** between the two geometries. A controlled multi-facet construction further demonstrates how additional workload constraints can substantially reduce the projected structural width even when a directional representation does not capture the same advantage.

Our experiments show that this distinction is practically consequential. Across Adult, Bank, and Credit benchmarks, we construct both point-identified and partially identified structural targets and evaluate finite-sample private certificates over $27{,}000$ paired trials. The empirical coverage of the evaluated certificates remains at or above $0.992$ across the reported real-data configurations. For the three point-identified targets, private target-aware adaptation achieves lower mean width than BOX in 25 of 27 experimental conditions and is narrower in 85.1% of paired trials. For the three partially identified targets, the ordering reverses: BOX has lower mean width in all 27 conditions and remains narrower than an oracle-reference target-aware certificate in 20 of 27. These results should not be interpreted as a universal phase transition; rather, they provide evidence of an **identification-dependent empirical regime** consistent with the geometric mechanisms developed in the paper.

Our contributions are therefore fivefold:

1. **Structural certification from uncertain private workloads.** We formulate certification of a linear structural functional as sharp optimization over the set of finite-domain distributions compatible with uncertain workload measurements, explicitly separating population identification ambiguity from measurement uncertainty.
2. **Finite-sample certification under sampling and privacy.** We construct simultaneous workload-space certificates that combine sampling concentration with pure-DP Laplace uncertainty and provide finite-sample structural coverage guarantees.
3. **Target-aware directional certification.** We derive dual certificates that concentrate uncertainty along target-relevant workload directions, including concentration control for weighted Laplace perturbations.
4. **Identifiability and certification geometry.** We establish a row-span characterization of global point identification, an exact decomposition of raw target-aware width, conditional nuisance-query invariance, and a constructive no-universal-dominance result comparing simultaneous and directional certificates.
5. **Controlled and real-data validation.** We evaluate the framework using synthetic geometric witnesses and three tabular benchmarks, demonstrating both the advantages of directional certification under point identification and the persistent value of multi-facet workload geometry under partial identification.

The remainder of the paper is organized as follows. Section 2 reviews related work in private inference, private marginal release and reconstruction, and partial identification. Section 3 introduces the structural certification problem and identification quantities. Section 4 develops simultaneous certification under sampling and privacy uncertainty, and Section 5 derives target-aware directional certificates. Section 6 studies identifiability and certification geometry. Section 7 presents the controlled and real-data experiments. Sections 8 and 9 discuss the implications, limitations, and conclusions.

---

## 2. Related Work

### 2.1 Differentially private statistical inference

A substantial literature studies statistical inference when estimators or query answers must themselves satisfy differential privacy. Karwa and Vadhan \cite{karwa2018finite} develop finite-sample confidence intervals for a Gaussian mean under differential privacy, explicitly accounting for the additional uncertainty introduced by privatization. Sun, Dong, and Yi \cite{sun2023confidence} study confidence intervals for private query processing, constructing intervals that account for the error introduced when answering specified queries under differential privacy. More broadly, private statistical inference has developed methods for quantifying the inferential cost of privacy for population parameters and estimators.

Our setting differs in the object being certified. We do not begin with a target parameter whose value is determined by the released statistic and ask how sampling and privacy perturb its estimation. Instead, we consider a released workload $A p$ and a potentially distinct structural functional
$$S(p) = c^\top p.$$
The workload itself may be insufficient to identify $S$: multiple distributions can agree exactly on every released workload coordinate while attaining different values of the structural functional. Consequently, uncertainty remains even before sampling variation or privacy noise is introduced. Our certificates therefore combine measurement uncertainty with the identified range of $S$ over all distributions compatible with the workload. This separates a source of uncertainty—structural non-identification—that is not the primary object of the private confidence-interval methods above.

### 2.2 Private marginal release, reconstruction, and synthetic data

A second closely related literature concerns the release and reconstruction of high-dimensional distributions from differentially private marginal measurements. Private-PGM \cite{mckenna2019graphical} represents a distribution using a graphical model fitted to noisy low-dimensional measurements, providing an efficient mechanism for answering additional queries and generating synthetic data from the fitted model. Subsequent mechanisms improve the selection and allocation of private measurements. MST \cite{mckenna2021permute} combines carefully selected marginals with graphical-model reconstruction, while AIM \cite{mckenna2022aim} adaptively chooses measurements according to their expected utility and incorporates error control for workload queries. More recently, Causal-AIM \cite{asiaee2026causal} tailors private measurement selection to downstream causal estimands and provides noise-aware confidence intervals from synthetic data. These methods demonstrate that the choice and structure of released marginals are central to the utility of differentially private data releases.

Our objective is different from distribution reconstruction. Rather than selecting a single fitted distribution from noisy measurements and treating it as the representation of the underlying data, we retain the entire set of distributions consistent with the uncertainty assigned to those measurements. For a linear structural functional $c^\top p$, certification is then obtained by minimizing and maximizing the functional over this feasible set. The resulting interval has a worst-case interpretation over all distributions in the finite-domain feasible set and does not require selecting a graphical-model or generative reconstruction as the inferential representation of the population.

Noise-aware inference from differentially private synthetic data provides another important connection. NAPSU-MQ \cite{raisa2023noise}, for example, explicitly models the noise in private marginal queries and propagates that uncertainty into downstream Bayesian inference rather than treating the released synthetic data as noise-free. This shares our motivation that privacy uncertainty should remain visible in downstream analysis. The inferential objects are nevertheless different: NAPSU-MQ performs model-based posterior inference after private marginal measurement, whereas our framework constructs distribution-free finite-sample bounds for a linear structural functional over a finite probability simplex. In particular, our central question is not which distribution best explains the private measurements, but which values of the target remain compatible with them.

### 2.3 Partial identification and privacy

Our work is also connected to the literature on partial identification. In partially identified models, observable information and maintained restrictions determine a set of admissible parameter values rather than a unique point. Statistical inference must consequently distinguish the population identified set from uncertainty arising because the observable distribution is estimated from a finite sample. Our formulation adopts the same conceptual separation at the level of finite discrete distributions: the workload $A p = b$ defines an equivalence class of distributions, and the image of that class under $c^\top p$ determines the population identification interval.

Privacy and identification have previously been connected explicitly. Komarova and Nekipelov \cite{komarova2020identification} study identification under formal privacy guarantees and show that privacy mechanisms can alter the information available for econometric identification, developing an asymptotic random-set perspective on the resulting identification regions. More recent work on partial identification with auxiliary moment restrictions \cite{ramezanzadeh2026partial} considers coarsened or interval-valued observations—including settings motivated by formal privatization—and studies how external population moments can sharpen identification regions. These contributions establish that privacy and partial identification should not be treated as unrelated phenomena.

Our focus is complementary. We take a finite-dimensional differentially private workload release as the observable object and ask what can be certified about a structural linear functional of the underlying population distribution. This leads to a finite-sample construction in which population non-identification, sampling uncertainty, and privacy uncertainty enter the same feasible-set problem. The finite-domain formulation also exposes an explicit optimization geometry: simultaneous workload-space certificates intersect coordinate-wise uncertainty constraints with the probability simplex, whereas target-aware certificates propagate uncertainty along dual directions selected for the structural functional. This distinction permits exact structural bounds, finite-sample coverage analysis, an algebraic characterization of global point identification, and a direct comparison of the two certification geometries.

### 2.4 Positioning of this work

These literatures address complementary parts of the problem. Private statistical inference quantifies uncertainty for privatized estimators and query answers; private marginal-release and synthetic-data methods seek useful representations of a distribution from noisy measurements; and partial-identification theory characterizes what observable information can determine about a target when point identification fails. We study their intersection: **what can be certified about a structural target from a finite-sample private workload when the workload itself may not identify that target?**

This perspective changes the role of privacy uncertainty. Sampling and privacy noise do not create all of the uncertainty in the certificate; they enlarge a feasible set that may already possess positive structural width at the population level. It also produces two distinct certification strategies. A simultaneous workload-space certificate preserves the geometry of all workload constraints, whereas a target-aware certificate concentrates uncertainty along directions relevant to the target. Neither strategy universally dominates the other. Their relative performance depends on the interaction among workload geometry, structural identifiability, measurement uncertainty, and the target functional. This interaction is the focus of the theoretical and empirical analysis that follows.

---

## 3. Problem Formulation

### 3.1 Finite-domain distributions and workloads

Let
$$\mathcal D = \mathcal X_1 \times \cdots \times \mathcal X_d$$
be a finite product domain, and let $m = |\mathcal D|$. We represent a distribution over $\mathcal D$ by a probability vector
$$p \in \Delta_m = \left\{ p \in \mathbb R^m_{\ge 0} : \mathbf 1^\top p = 1 \right\}.$$
Throughout, the unknown population distribution is denoted by $p^\star$.

A workload $W$ is represented by a linear operator
$$A \in \mathbb R^{k \times m}.$$
Its population answer is
$$b^\star = A p^\star.$$
For marginal workloads, the rows of $A$ aggregate cells of the joint distribution into the corresponding marginal cells. The formulation below, however, only requires linearity of the released measurements.

When the exact population workload $b^\star$ is known, it generally does not determine $p^\star$ uniquely. The set of distributions observationally equivalent under $W$ is
$$\mathcal P_W(b^\star) = \left\{ p \in \Delta_m : A p = b^\star \right\}.$$
Thus, even in the absence of sampling error or privacy noise, a workload can discard information relevant to a downstream structural question.

### 3.2 Structural functionals and identification

We consider a linear structural functional
$$S(p) = c^\top p, \qquad c \in \mathbb R^m.$$
This representation includes probabilities of events and finite-domain structural predicates. For example, if $c_x = \mathbb 1\{x \in E\}$, then $S(p) = P_p(E)$.

Given an exact workload answer $b$, the sharp identified interval for $S$ is
$$I_{\rm ID}(b) = [L_{\rm ID}(b), U_{\rm ID}(b)],$$
where
$$L_{\rm ID}(b) = \min_{p \in \mathcal P_W(b)} c^\top p, \qquad U_{\rm ID}(b) = \max_{p \in \mathcal P_W(b)} c^\top p.$$
We define the corresponding **identification ambiguity**
$$A_{\rm ID}(b) = U_{\rm ID}(b) - L_{\rm ID}(b).$$

If $A_{\rm ID}(b) = 0$, the workload point-identifies $S$ at $b$. Otherwise, multiple distributions agreeing exactly on every released workload coordinate imply different values of the structural functional. This ambiguity is a property of the workload and target functional; it exists before finite-sample or privacy uncertainty is introduced.

This distinction is central to our setting. Accurate estimation of $A p^\star$ does not by itself imply accurate determination of $S(p^\star)$: when $A_{\rm ID}(b^\star) > 0$, even perfect knowledge of $b^\star$ leaves an irreducible structural interval.

### 3.3 Uncertain workload measurements

In practice, the exact population answer $b^\star$ is unavailable. Instead, the analyst observes measurements that constrain it to a region. We begin with coordinate-wise intervals
$$\ell \le A p^\star \le u,$$
where inequalities are interpreted componentwise.

These bounds induce the feasible distribution set
$$\mathcal P_W([\ell, u]) = \left\{ p \in \Delta_m : \ell \le A p \le u \right\}.$$
The corresponding sharp structural certificate is
$$I_S([\ell, u]) = [L_S(\ell, u), U_S(\ell, u)],$$
with
$$L_S(\ell, u) = \min_{p \in \mathcal P_W([\ell, u])} c^\top p, \qquad U_S(\ell, u) = \max_{p \in \mathcal P_W([\ell, u])} c^\top p.$$
Because the domain is finite and all constraints and objectives are linear, both endpoints are obtained by linear programming.

The interval width
$$A_S([\ell, u]) = U_S(\ell, u) - L_S(\ell, u)$$
contains two conceptually distinct sources of uncertainty. First, the workload itself may fail to identify $S$. Second, uncertainty about the workload answer enlarges the set of distributions compatible with the observations. We therefore distinguish **identification ambiguity** from **measurement-induced structural uncertainty** rather than attributing the entire certificate width to privacy.

### 3.4 Exact workloads as a limiting case

The interval formulation contains exact identification as a special case. If $\ell = u = b$, then
$$\mathcal P_W([b, b]) = \mathcal P_W(b),$$
and hence
$$L_S(b, b) = L_{\rm ID}(b), \qquad U_S(b, b) = U_{\rm ID}(b).$$

This provides an important baseline: privacy does not create all structural uncertainty. The width remaining when the measurement interval collapses to the exact workload answer is precisely the population identification ambiguity.

### 3.5 Monotonicity under measurement uncertainty

The feasible-set formulation immediately yields a useful monotonicity property.

**Proposition 1 (Monotonicity under nested workload uncertainty).**
Suppose $[\ell_1, u_1] \subseteq [\ell_2, u_2]$ coordinatewise. Then
$$\mathcal P_W([\ell_1, u_1]) \subseteq \mathcal P_W([\ell_2, u_2]),$$
and consequently
$$L_S(\ell_2, u_2) \le L_S(\ell_1, u_1) \le U_S(\ell_1, u_1) \le U_S(\ell_2, u_2).$$
In particular,
$$A_S([\ell_1, u_1]) \le A_S([\ell_2, u_2]).$$

**Proof.** Every distribution satisfying the tighter interval constraints also satisfies the wider constraints, establishing feasible-set inclusion. Minimization over a superset cannot increase the minimum, while maximization over a superset cannot decrease the maximum. The width inequality follows immediately. $\blacksquare$

Proposition 1 provides the basic geometric principle underlying the remainder of the paper: sampling and privacy affect structural certification by enlarging the set of workload answers—and therefore distributions—that cannot be ruled out.

---

## 4. Structural Certification under Sampling and Privacy

### 4.1 Private workload observation

Suppose $X_1, \ldots, X_n \overset{\mathrm{i.i.d.}}{\sim} p^\star$ and let $\widehat p_n$ denote the empirical distribution. The empirical workload is
$$\widehat b = A \widehat p_n.$$

Rather than releasing $\widehat b$ directly, we consider a pure $\varepsilon$-differentially private release
$$\widetilde b = \widehat b + Z,$$
where the coordinates of $Z$ are generated according to the Laplace mechanism at a scale calibrated to the sensitivity of the released workload.

The observed error relative to the population workload decomposes as
$$\widetilde b - b^\star = \underbrace{(\widehat b - b^\star)}_{\text{sampling error}} + \underbrace{Z}_{\text{privacy noise}}.$$

This decomposition is conceptually separate from identification ambiguity. Even if both error terms vanished, $A p^\star$ might still fail to identify $S(p^\star)$.

### 4.2 Simultaneous workload uncertainty

We first construct a simultaneous confidence region for the entire population workload $b^\star$. Let $r_{\rm samp}$ denote a radius controlling the sampling error and $r_{\rm priv}$ a radius controlling the privacy perturbation. On the event
$$\|\widehat b - b^\star\|_\infty \le r_{\rm samp} \quad \text{and} \quad \|Z\|_\infty \le r_{\rm priv},$$
the triangle inequality gives
$$\|\widetilde b - b^\star\|_\infty \le r_{\rm samp} + r_{\rm priv}.$$

Define
$$r_{\rm BOX} = r_{\rm samp} + r_{\rm priv}$$
and the simultaneous workload region
$$\mathcal B_{\rm BOX}(\widetilde b) = \left\{ b : \|b - \widetilde b\|_\infty \le r_{\rm BOX} \right\}.$$

Equivalently, each workload coordinate satisfies $\widetilde b_j - r_{\rm BOX} \le b_j \le \widetilde b_j + r_{\rm BOX}$. The induced feasible distribution set is therefore
$$\mathcal P_{\rm BOX}(\widetilde b) = \left\{ p \in \Delta_m : \widetilde b - r_{\rm BOX} \mathbf 1 \le A p \le \widetilde b + r_{\rm BOX} \mathbf 1 \right\}.$$

The resulting structural certificate is obtained by projection:
$$L_{\rm BOX} = \min_{p \in \mathcal P_{\rm BOX}(\widetilde b)} c^\top p, \qquad U_{\rm BOX} = \max_{p \in \mathcal P_{\rm BOX}(\widetilde b)} c^\top p.$$

We refer to this construction as **BOX certification** because uncertainty is controlled simultaneously in workload space before being projected onto the target functional.

### 4.3 Sampling component

For bounded marginal-query coordinates, concentration can be applied coordinatewise. If each workload coordinate is an empirical mean of a $[0, 1]$-valued query, Hoeffding's inequality gives
$$P\left( |\widehat b_j - b_j^\star| > r \right) \le 2 e^{-2 n r^2}.$$

A union bound over the $k$ released coordinates therefore yields a simultaneous sampling radius of the form
$$r_{\rm samp} = \sqrt{\frac{\log(2 k / \alpha_{\rm samp})}{2 n}},$$
so that $P\left( \|\widehat b - b^\star\|_\infty \le r_{\rm samp} \right) \ge 1 - \alpha_{\rm samp}$.

### 4.4 Privacy component

We use replacement-neighbor adjacency: two datasets are adjacent if one record is replaced. For a workload containing $M_W$ marginal scopes, a replacement can change at most two cells per scope, yielding
$$\Delta_1(A) = \frac{2 M_W}{n}, \qquad s_{\rm priv} = \frac{2 M_W}{n \varepsilon}.$$
This convention is used throughout the experiments.

For a Laplace random variable with scale $s_{\rm priv}$, $P(|Z_j| > r) = \exp(-r / s_{\rm priv})$. Controlling all $k$ coordinates simultaneously gives a privacy radius of the form
$$r_{\rm priv} = s_{\rm priv} \log\frac{k}{\alpha_{\rm priv}}.$$

Our analysis uses the transparent Bonferroni radius above. For independent Laplace coordinates, the implementation additionally supports exact inversion of the joint distribution,
$$r_{\rm priv}^{\rm iid} = -s_{\rm priv} \log\left[1 - (1 - \alpha_{\rm priv})^{1/k}\right],$$
which provides the same target coverage level with a less conservative simultaneous radius.

### 4.5 Structural coverage

The validity of the workload region propagates directly to the structural functional.

**Theorem 1 (Simultaneous private structural coverage).**
Suppose the sampling and privacy radii satisfy
$$P\left( \|\widehat b - b^\star\|_\infty \le r_{\rm samp} \right) \ge 1 - \alpha_{\rm samp} \quad \text{and} \quad P\left( \|Z\|_\infty \le r_{\rm priv} \right) \ge 1 - \alpha_{\rm priv}.$$
Then, with $r_{\rm BOX} = r_{\rm samp} + r_{\rm priv}$, the BOX structural certificate satisfies
$$P\left( S(p^\star) \in [L_{\rm BOX}, U_{\rm BOX}] \right) \ge 1 - \alpha_{\rm samp} - \alpha_{\rm priv}.$$

**Proof.** On the intersection of the sampling and privacy events,
$$\|\widetilde b - A p^\star\|_\infty \le \|\widehat b - A p^\star\|_\infty + \|Z\|_\infty \le r_{\rm BOX}.$$
Hence $p^\star \in \mathcal P_{\rm BOX}(\widetilde b)$. Since $L_{\rm BOX}$ and $U_{\rm BOX}$ are respectively the minimum and maximum of $c^\top p$ over this feasible set, $L_{\rm BOX} \le c^\top p^\star \le U_{\rm BOX}$. The probability of the intersection is at least $1 - \alpha_{\rm samp} - \alpha_{\rm priv}$ by the union bound. $\blacksquare$

### 4.6 Identification versus finite-sample/private uncertainty

The BOX certificate has a useful limiting interpretation. If $n \to \infty$ and the privacy perturbation simultaneously vanishes, then $\mathcal P_{\rm BOX}(\widetilde b) \to \mathcal P_W(b^\star)$, and its structural width approaches $A_{\rm ID}(b^\star)$. Thus increasing sample size or reducing privacy noise removes measurement uncertainty, but cannot remove identification ambiguity when $A_{\rm ID}(b^\star) > 0$.

---

## 5. Target-Aware Directional Certification

### 5.1 Motivation

The simultaneous certificate of Section 4 controls every released workload coordinate before optimizing the structural functional. This construction is agnostic to the target $S(p) = c^\top p$. When the inferential objective is a particular structural functional, we can instead identify workload directions that certify upper and lower bounds on $c^\top p$, and control sampling and privacy error only along those directions. We refer to the resulting interval as a **target-aware directional certificate**.

### 5.2 Dual structural certificates

For a population workload $b = A p_{\rm pop}$, recall the sharp identified upper bound $U_{\rm ID}(b) = \max_{p \in \Delta_m} \{c^\top p : A p = b\}$. Its dual representation is
$$U_{\rm ID}(b) = \min_{\lambda, \nu} \lambda^\top b + \nu \quad \text{subject to} \quad A^\top \lambda + \nu \mathbf 1 \ge c.$$
Similarly, $L_{\rm ID}(b) = \min_{p \in \Delta_m} \{c^\top p : A p = b\}$ has dual representation
$$L_{\rm ID}(b) = \max_{\mu, \eta} \mu^\top b + \eta \quad \text{subject to} \quad A^\top \mu + \eta \mathbf 1 \le c.$$

Consequently, every dual-feasible pair provides a valid structural bound. For any $p \in \Delta_m$,
$$\mu^\top A p + \eta \le c^\top p \le \lambda^\top A p + \nu. \tag{10}$$

The dual multipliers identify workload directions through which uncertainty in $b$ propagates to uncertainty about the target. The implementation selects canonical directions by solving the dual programs at a reference workload $b_{\rm ref} = A p_{\rm ref}$:
$$(\lambda^\star, \nu^\star) \in \arg\min_{(\lambda, \nu)} \left\{ \lambda^\top b_{\rm ref} + \nu : A^\top \lambda + \nu \mathbf 1 \ge c \right\}, \tag{11}$$
$$(\mu^\star, \eta^\star) \in \arg\max_{(\mu, \eta)} \left\{ \mu^\top b_{\rm ref} + \eta : A^\top \mu + \eta \mathbf 1 \le c \right\}. \tag{12}$$

When the target is point identified through the workload, we use a minimum-$\ell_2$-norm representation satisfying $A^\top \lambda^\star + \nu^\star \mathbf 1 = c$.

### 5.3 Directional sampling uncertainty

Let $\widehat b = A \widehat p_n$. For a fixed direction $\lambda$, $\lambda^\top(\widehat b - b_{\rm pop}) = \frac{1}{n} \sum_{i=1}^n [g_\lambda(X_i) - \mathbb E g_\lambda(X_i)]$ where $g_\lambda(x) = (A^\top \lambda)_x$. Range is $\operatorname{span}(A^\top \lambda) = \max_x(A^\top \lambda)_x - \min_x(A^\top \lambda)_x$. Hoeffding's inequality yields:
$$R_{\rm samp}(\lambda; n, \alpha_s) = \operatorname{span}(A^\top \lambda) \sqrt{\frac{\log(2 / \alpha_s)}{2 n}}, \tag{13}$$
such that $\Pr\left( |\lambda^\top(\widehat b - b_{\rm pop})| \le R_{\rm samp}(\lambda; n, \alpha_s) \right) \ge 1 - \alpha_s$.

### 5.4 Directional privacy uncertainty

For private workload $\widetilde b = \widehat b + Z$ with independent $Z_j \sim \operatorname{Laplace}(0, s_{\rm priv})$, along a fixed direction $\lambda$, $V_\lambda = \lambda^\top Z = \sum_{j=1}^k \lambda_j Z_j$. Independence gives
$$\mathbb E[e^{t V_\lambda}] = \prod_{j=1}^k \frac{1}{1 - s_{\rm priv}^2 \lambda_j^2 t^2}, \qquad |t| < \frac{1}{s_{\rm priv} \|\lambda\|_\infty}. \tag{14}$$
Bounding this moment-generating function yields sub-exponential parameters $v_\lambda^2 = 2 s_{\rm priv}^2 \|\lambda\|_2^2$ and $b_\lambda = s_{\rm priv} \|\lambda\|_\infty$. With $\gamma = \log\frac{2}{\alpha_p}$, inversion of the Bernstein bound gives:
$$R_{\rm priv}(\lambda; s_{\rm priv}, \alpha_p) = s_{\rm priv} \gamma \|\lambda\|_\infty + s_{\rm priv} \sqrt{\gamma^2 \|\lambda\|_\infty^2 + 4 \gamma \|\lambda\|_2^2}. \tag{15}$$
Thus, $\Pr\left( |\lambda^\top Z| \le R_{\rm priv}(\lambda; s_{\rm priv}, \alpha_p) \right) \ge 1 - \alpha_p$.

### 5.5 Target-aware interval

With $\alpha = \alpha_{\rm samp} + \alpha_{\rm priv}$, allocating half to each endpoint gives:
$$R_{\rm total}(\lambda) = R_{\rm samp}\left(\lambda; n, \frac{\alpha_{\rm samp}}{2}\right) + R_{\rm priv}\left(\lambda; s_{\rm priv}, \frac{\alpha_{\rm priv}}{2}\right). \tag{16}$$
The raw target-aware upper and lower endpoints are:
$$U_{\rm TA}^{\rm raw} = \lambda^{\star \top} \widetilde b + \nu^\star + R_{\rm total}(\lambda^\star), \tag{17}$$
$$L_{\rm TA}^{\rm raw} = \mu^{\star \top} \widetilde b + \eta^\star - R_{\rm total}(\mu^\star). \tag{18}$$
Range clipping to $[c_{\min}, c_{\max}]$ yields:
$$L_{\rm TA} = \max\{c_{\min}, L_{\rm TA}^{\rm raw}\}, \qquad U_{\rm TA} = \min\{c_{\max}, U_{\rm TA}^{\rm raw}\}. \tag{19}$$

### 5.6 Finite-sample structural coverage

**Theorem 2 (Target-aware structural coverage).**
Let $\mathcal D$ be a finite discrete domain, let $S(p) = c^\top p$, and suppose $X_1, \ldots, X_n \overset{\mathrm{iid}}{\sim} p_{\rm pop}$. Let $\widetilde b = A \widehat p_n + Z$ with independent Laplace noise. Let $(\lambda^\star, \nu^\star)$ and $(\mu^\star, \eta^\star)$ be dual-feasible certificates fixed independently of Stage 2 (or via private post-processing). Then:
$$\Pr\left[ S(p_{\rm pop}) \in [L_{\rm TA}, U_{\rm TA}] \right] \ge 1 - \alpha_{\rm samp} - \alpha_{\rm priv}. \tag{20}$$

**Proof.** Follows from weak duality, (13), (15), and the four-tail union bound allocation. Range clipping preserves coverage. $\blacksquare$

### 5.7 Fixed and privately adapted directions

- **TA-UNIFORM**: $p_{\rm ref} = p_0 = \frac{1}{m} \mathbf 1$, $\varepsilon_{\rm cert} = \varepsilon$.
- **PA-TA**: $\varepsilon_{\rm ref} = \rho \varepsilon$ estimates 1-way marginals, projects to simplices, and forms product $p_{\rm ref}^{\rm priv} = \bigotimes q_j$. Stage 2 releases $\widetilde b$ with $\varepsilon_{\rm cert} = (1-\rho)\varepsilon$. Sequential composition yields pure $\varepsilon$-DP.
- **Public Dispatch**: Evaluates $r_{\rm span} \le 10^{-6}$ on public $(A, c)$ at zero privacy cost ($\rho_{\rm eff} = 0$).

### 5.8 Reference quality and residual identification geometry

The population-evaluated reference width is $A_{\rm REF}(p_{\rm ref}) = \min\{c_{\max}, \lambda^{\star \top} b_{\rm pop} + \nu^\star\} - \max\{c_{\min}, \mu^{\star \top} b_{\rm pop} + \eta^\star\}$. The **reference duality gap** is:
$$G_{\rm REF}(p_{\rm ref}) = A_{\rm REF}(p_{\rm ref}) - A_{\rm ID}(b_{\rm pop}) \ge 0. \tag{21}$$

---

## 6. Identifiability and Certification Geometry

### 6.1 Global point identification

**Theorem 3 (Global point identification).**
For a finite discrete domain, $A_{\rm ID}(b) = 0$ for every feasible $b$ if and only if
$$c \in \operatorname{rowspan}\begin{pmatrix} A \\ \mathbf 1^\top \end{pmatrix}. \tag{22}$$
Equivalently, there exist $\lambda \in \mathbb R^k$ and $\nu \in \mathbb R$ such that $c = A^\top \lambda + \nu \mathbf 1$.

**Proof.** Sufficiency is immediate from $S(p) = \lambda^\top b + \nu$. Necessity follows because $c$ must annihilate all directions in the relative interior tangent space $\ker\begin{pmatrix} A \\ \mathbf 1^\top \end{pmatrix}$, which by the fundamental theorem of linear algebra equals $\operatorname{rowspan}\begin{pmatrix} A \\ \mathbf 1^\top \end{pmatrix}$. $\blacksquare$

### 6.2 Exact decomposition of target-aware width

For noisy release $\widetilde b = b_{\rm pop} + \Delta b$, unclipped reference width $A_{\rm REF}(p_{\rm ref}) = (\lambda^{\star \top} b_{\rm pop} + \nu^\star) - (\mu^{\star \top} b_{\rm pop} + \eta^\star)$, reference gap $G_{\rm REF} = A_{\rm REF} - A_{\rm ID}$, and $R_{\rm dir}^{\rm total} = R_{\rm total}(\lambda^\star) + R_{\rm total}(\mu^\star)$:
$$\boxed{ W_{\rm TA}^{\rm raw} = A_{\rm ID}(b_{\rm pop}) + G_{\rm REF}(p_{\rm ref}) + R_{\rm dir}^{\rm total} + (\lambda^\star - \mu^\star)^\top \Delta b }. \tag{28}$$

### 6.3 Conditional invariance to nuisance queries

**Proposition 2 (Conditional nuisance-query invariance).**
If a target is globally point identified by an initial workload and its dual representation is zero-extended when nuisance workload coordinates are added, then the target-aware directional radius is invariant to those additional coordinates, provided that $n$, the confidence allocation, and $s_{\rm priv}$ are held fixed.

Under joint DP release, sensitivity $\Delta_1 = \frac{2 M_W}{n}$ scales with marginal scopes $M_W$, so invariance is conditional on fixed $s_{\rm priv}$.

### 6.4 Partial identification and multi-facet geometry

BOX preserves the full intersection of $2k$ halfspaces with $\Delta_m$. Adding orthogonal marginal facets reduces projected structural width from $0.9200 \to 0.3800$ ($58.7\%$ reduction at $r=0.02$). Even with an oracle reference ($G_{\rm REF} = 0$), ORACLE-TA remains wider than BOX under partial identification.

### 6.5 No universal dominance

**Theorem 4 (No universal dominance of BOX and target-aware certification).**
Within the finite discrete setting, there exist matched problem instances ($n=2000, \varepsilon=1.0, \alpha=0.05$) for which:
- $W_{\rm TA} = 0.0861 < W_{\rm BOX} = 0.0919$ ($W_{\rm TA} < W_{\rm BOX}$)
- $W_{\rm BOX} = 0.5228 < W_{\rm ORACLE-TA} = 0.5288$ ($W_{\rm BOX} < W_{\rm TA}$)
- $W_{\rm TA} = 0.0600 = W_{\rm BOX} = 0.0600$ ($W_{\rm TA} = W_{\rm BOX}$)

Hence neither certificate universally dominates the other in width. $\blacksquare$

---

## 7. Experiments

### 7.1 Experimental protocol
- Datasets: Adult ($d=1536$), Bank ($d=1536$), Credit ($d=4608$).
- Targets: 3 point-ID ($A_{\rm ID} = 0$), 3 partial-ID ($A_{\rm ID} \in \{0.1564, 0.0441, 0.0318\}$).
- Workloads: 1-way and 2-way marginals ($k=56\text{--}68$, $M_W=15$).
- Grid: $n \in \{500, 2k, 10k\}$, $\varepsilon \in \{0.25, 1, 4\}$, $\alpha = 0.05$, $N=500$ paired replicates ($27,000$ trials).

### 7.2 Finite-sample coverage
Minimum empirical coverage across 378 configurations is **$0.992$** (nominal $0.95$).

### 7.3 Controlled certification geometry
- Dominance witnesses: Confirmed $W_{\rm TA} < W_{\rm BOX}$ ($0.0861 < 0.0919$), $W_{\rm BOX} < W_{\rm TA}$ ($0.5228 < 0.5288$), $W_{\rm TA} = W_{\rm BOX}$ ($0.0600 = 0.0600$).
- Nuisance scaling: Flat $R_{\rm dir} \equiv 0.0395\text{--}0.0400$ under fixed scale $s=0.001$, vs. $+13.5\%$ BOX radius expansion.
- Multi-facet witness: Projected width reduced by $58.7\%$ ($0.9200 \to 0.3800$).

### 7.4 Real-data certification
- **Point-ID**: PA-TA achieves lower mean width than BOX in **25 / 27 conditions (92.6%)**, with **85.1% paired win rate**. High-noise reversals ($n=500, \varepsilon=0.25$) due to simplex boundary clipping.
- **Partial-ID**: BOX achieves lower mean width than PA-TA in **27 / 27 conditions (100%)**, and beats ORACLE-TA in **20 / 27 conditions (74.1%)**.

### 7.5 Reference adaptation
On Bank-T2 ($n=2000, \varepsilon=1$), PA-TA reduces $G_{\rm REF}$ by $94.3\%$ ($0.1115 \to 0.0064$) and width by $30.4\%$ ($0.3461 \to 0.2410$). On Credit-T2, product reference increases $G_{\rm REF}$ ($0.0395 \to 0.0558$).

---

## 8. Discussion and Limitations

- **Identification $\neq$ Measurement Uncertainty**: $W_{\rm TA}^{\rm raw} = A_{\rm ID} + G_{\rm REF} + R_{\rm dir}^{\rm total} + (\lambda^\star - \mu^\star)^\top \Delta b$. Asymptotics eliminate measurement noise but leave $A_{\rm ID}$.
- **Point-ID Directional Advantage**: Concentrates uncertainty on relevant directions; avoids simultaneous penalty.
- **Partial-ID Multi-Facet Intersection**: BOX retains joint constraint geometry; beats ORACLE-TA in 20/27 conditions.
- **Reference Adaptation**: Local optimization of dual directions, not a complete remedy for lost multi-facet geometry.
- **Scope & Limitations**: Finite discrete domains ($d \le 4608$), linear functionals, replacement-neighbor pure $\varepsilon$-DP Laplace mechanism; no claim of minimaxity, efficiency, or universal ordering.
- **Future Direction**: Hybrid certificates combining selected multi-facet constraints with directional concentration.

---

## 9. Conclusion

We studied structural certification from finite-sample differentially private workload measurements, separating identification ambiguity from measurement uncertainty. We developed simultaneous BOX certificates and target-aware directional certificates, proved an exact width decomposition and a no-universal-dominance theorem, and demonstrated on 27,000 paired real-data trials that point identification favors directional certification while partial identification favors retaining multi-facet workload geometry.

---

## References

- **[asiaee2026causal]** Amir Asiaee, Ming Xiao, and Daniel Sheldon. Causal-AIM: Differentially private synthetic data for causal inference. In *Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence (UAI 2026)*, PMLR Vol. 337, pp. 1–15, 2026.
- **[karwa2018finite]** Vishesh Karwa and Salil Vadhan. Finite sample differentially private confidence intervals. In *9th Innovations in Theoretical Computer Science Conference (ITCS 2018)*, LIPIcs Vol. 94, pp. 44:1–44:22, 2018.
- **[komarova2020identification]** Tatiana Komarova and Denis Nekipelov. Identification and formal privacy guarantees. *arXiv preprint arXiv:2006.14732*, 2020.
- **[mckenna2019graphical]** Ryan McKenna, Daniel Sheldon, and Gerome Miklau. Graphical-model based estimation and inference for differential privacy. In *Proceedings of the 36th International Conference on Machine Learning (ICML 2019)*, PMLR Vol. 97, pp. 4435–4444, 2019.
- **[mckenna2021permute]** Ryan McKenna, Gerome Miklau, and Daniel Sheldon. Winning the NIST contest: A scalable and general approach to differentially private synthetic data. *arXiv preprint arXiv:2108.04978*, 2021.
- **[mckenna2022aim]** Ryan McKenna, Brett Mullins, Daniel Sheldon, and Gerome Miklau. AIM: An adaptive and iterative mechanism for differentially private synthetic data. *Proceedings of the VLDB Endowment (PVLDB)*, 15(11):2599–2612, 2022.
- **[raisa2023noise]** Ossi Räisä, Joonas Jälkö, Samuel Kaski, and Antti Honkela. Noise-aware statistical inference with differentially private synthetic data. In *Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS 2023)*, PMLR Vol. 206, pp. 4003–4021, 2023.
- **[ramezanzadeh2026partial]** Alireza Ramezanzadeh and Arie Beresteanu. Partial identification with auxiliary moment restrictions. *arXiv preprint arXiv:2607.21807*, 2026.
- **[sun2023confidence]** Jiankai Sun, Haoxian Dong, and Ke Yi. Confidence intervals for private query processing. *Proceedings of the VLDB Endowment (PVLDB)*, 17(3):373–385, 2023.

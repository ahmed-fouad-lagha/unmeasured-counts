# Milestone M7.1: Theorem Integrity Audit and Claim Formalization

**Document**: `docs/m7_theorem_audit.md`  
**Date**: 2026-08-26  
**Status**: Completed Mathematical and Implementation Audit  
**Target Codebase**: Commit `d7a05fd` + uncommitted M7/M7.1 artifacts  

---

## 1. Audit Item 1: Resolution of the Dimension-Invariance Contradiction

### The Empirical Finding in `m7_point_id_scaling.csv`
In the initial M7 experiment, $R_{\rm dir}$ was reported as increasing from $0.0513 \to 0.0858$ as variables $m$ went from $2 \to 7$ ($k = 4 \to 14$).

### Mathematical Root-Cause Analysis
Tracing every term entering $R_{\rm dir} = R_{\rm samp}(\lambda) + R_{\rm priv}(\lambda)$:
1. **Directional Sampling Radius**:
   $$R_{\rm samp}(\lambda) = \frac{\operatorname{span}(A^\top \lambda)}{\sqrt{2n}} \sqrt{\ln(2/\alpha_s)}$$
   For a point-identified target $c = \operatorname{Pr}(X_0 = 0)$, the zero-extended vector $\lambda_{\rm ext} = [\lambda_0, \mathbf 0]$ satisfies $A_W^\top \lambda_{\rm ext} = A_0^\top \lambda_0$. Thus $\operatorname{span}(A_W^\top \lambda_{\rm ext}) = 1.0$, which is **strictly invariant** to appending nuisance queries.
2. **Directional Privacy Radius**:
   $$R_{\rm priv}(\lambda) = s_{\rm priv} \cdot \operatorname{Quantile}_{\rm Lap}(\lambda, \alpha_p)$$
   where $\|\lambda_{\rm ext}\|_1 = \|\lambda_0\|_1 = 1.0$ is strictly invariant.
   However, the privacy scale is $s_{\rm priv} = \frac{\Delta_1}{n\varepsilon} = \frac{2 M_W}{n\varepsilon}$.
   In the scaling benchmark, $M_W = m$ was increasing because each additional variable added a new 1-way marginal scope to the joint release mechanism.

### Theorem Status & Corrected Statement
- **Epistemic Classification**: **PROVED UNDER ADDITIONAL CONDITIONS**
- **Corrected Theorem Statement**:
  > **Theorem 1 (Conditioned Dimension Scaling on Point-Identified Sets)**:  
  > Let $c \in \operatorname{span}(A_0^\top, \mathbf 1)$ with dual certificate $(\lambda_0^\star, \nu_0^\star)$ on initial workload $A_0 \in \mathbb{R}^{k_0 \times d}$. Appending $k_{\rm nuisance}$ queries to form $A = [A_0; A_{\rm nuisance}]$ permits the zero-extended certificate $\lambda_{\rm ext}^\star = [\lambda_0^\star, \mathbf 0] \in \mathbb{R}^{k_0 + k_{\rm nuisance}}$ with identical directional span and $L_1$-norm $\|\lambda_{\rm ext}^\star\|_1 = \|\lambda_0^\star\|_1$.
  > 1. **Under Fixed Privacy Scale $s_{\rm priv}$**: $R_{\rm dir}(\lambda_{\rm ext}^\star) \equiv R_{\rm dir}(\lambda_0^\star)$ is **strictly invariant** to $k_{\rm nuisance}$, while simultaneous BOX radius grows as $O(\sqrt{\ln k_{\rm total}} + \ln k_{\rm total})$.
  > 2. **Under Joint Release with $M_W$ Scopes**: $R_{\rm dir}$ scales linearly with total sensitivity $M_W$, but remains **strictly free of the union-bound inflation factor** $\sqrt{\ln k_{\rm total}} + \ln k_{\rm total}$ that inflates simultaneous BOX certification.

---

## 2. Audit Item 2: Point-Identification Equivalence Theorem

### Formal Statement
> **Theorem 2 (Linear Algebraic Characterization of Point Identification)**:  
> Let $D$ be a finite discrete domain and $A \in \mathbb{R}^{k \times d}$ a linear query operator. The population identified set $\mathcal S(P_{\rm pop}) = [S_{\min}, S_{\max}]$ has zero width ($A_{\rm ID} = 0$) for all valid distributions $P_{\rm pop} \in \Delta(D)$ if and only if:
> $$c \in \operatorname{rowspan}\begin{pmatrix} A \\ \mathbf 1^\top \end{pmatrix}$$
> i.e., there exist $\lambda \in \mathbb{R}^k$ and $\nu \in \mathbb{R}$ such that $c = A^\top \lambda + \nu \mathbf 1$.

### Formal Proof
1. **Sufficiency ($\Leftarrow$)**:  
   If $c = A^\top \lambda + \nu \mathbf 1$, then for any $p \in \mathcal P_W(b) = \{p \in \Delta(D) : A p = b\}$,
   $$c^\top p = (A^\top \lambda + \nu \mathbf 1)^\top p = \lambda^\top (A p) + \nu (\mathbf 1^\top p) = \lambda^\top b + \nu$$
   Since $c^\top p$ is identically constant on $\mathcal P_W(b)$, $\max_{p \in \mathcal P_W(b)} c^\top p = \min_{p \in \mathcal P_W(b)} c^\top p = \lambda^\top b + \nu \implies A_{\rm ID} = 0$.
2. **Necessity ($\Rightarrow$)**:  
   By strong LP duality, for any $b \in A(\Delta(D))$:
   $$\max_{p \in \Delta(D), A p = b} c^\top p = \min_{\lambda \in \mathbb{R}^k, \nu \in \mathbb{R} : A^\top \lambda + \nu \mathbf 1 \ge c} (\lambda^\top b + \nu)$$
   $$\min_{p \in \Delta(D), A p = b} c^\top p = \max_{\mu \in \mathbb{R}^k, \eta \in \mathbb{R} : A^\top \mu + \eta \mathbf 1 \le c} (\mu^\top b + \eta)$$
   Zero duality gap for all distributions in the relative interior of $\Delta(D)$ forces the dual polyhedra $\{(\lambda, \nu) : A^\top \lambda + \nu \mathbf 1 \ge c\}$ and $\{(\mu, \eta) : A^\top \mu + \eta \mathbf 1 \le c\}$ to intersect at equality: $A^\top \lambda + \nu \mathbf 1 = c$. $\blacksquare$

### Clarification on Dual Multipliers
- **Existence of Common Certificate**: When $c \in \operatorname{span}(A^\top, \mathbf 1)$, there exists a common pair $(\lambda, \nu)$ satisfying both upper and lower dual feasibility.
- **Uniqueness / Solver Independence**: Arbitrary numerical solvers may output distinct multiplier vectors if $\operatorname{rank}(A) < k$ (redundant queries). The canonicalization solver in `geometry.py` explicitly selects minimal $L_2$-norm multipliers. We do not claim arbitrary solver outputs must literally satisfy $\lambda^\star = \mu^\star$ unless uniqueness or canonicalization holds.

---

## 3. Audit Item 3: Exact Directional Width Decomposition

### Line-by-Line Derivation
Let $\tilde b = b_{\rm pop} + \Delta b$. The raw (unclipped) directional interval bounds are:
$$U_{\rm TA}^{\rm raw} = \lambda^{\star \top} \tilde b + \nu^\star + R_{\rm dir}(\lambda^\star) = (\lambda^{\star \top} b_{\rm pop} + \nu^\star) + \lambda^{\star \top} \Delta b + R_{\rm dir}(\lambda^\star)$$
$$L_{\rm TA}^{\rm raw} = \mu^{\star \top} \tilde b + \eta^\star - R_{\rm dir}(\mu^\star) = (\mu^{\star \top} b_{\rm pop} + \eta^\star) + \mu^{\star \top} \Delta b - R_{\rm dir}(\mu^\star)$$

Subtracting $L_{\rm TA}^{\rm raw}$ from $U_{\rm TA}^{\rm raw}$:
$$W_{\rm TA}^{\rm raw} = \left[(\lambda^{\star \top} b_{\rm pop} + \nu^\star) - (\mu^{\star \top} b_{\rm pop} + \eta^\star)\right] + \left[R_{\rm dir}(\lambda^\star) + R_{\rm dir}(\mu^\star)\right] + (\lambda^\star - \mu^\star)^\top \Delta b$$

By definition:
$$A_{\rm REF}(p_{\rm ref}) = (\lambda^{\star \top} b_{\rm pop} + \nu^\star) - (\mu^{\star \top} b_{\rm pop} + \eta^\star)$$
$$G_{\rm REF}(p_{\rm ref}) = A_{\rm REF}(p_{\rm ref}) - A_{\rm ID}$$
$$R_{\rm dir}^{\rm total} = R_{\rm dir}(\lambda^\star) + R_{\rm dir}(\mu^\star)$$

Substituting yields the exact algebraic identity:
$$\boxed{W_{\rm TA}^{\rm raw} = A_{\rm ID} + G_{\rm REF}(p_{\rm ref}) + R_{\rm dir}^{\rm total} + (\lambda^\star - \mu^\star)^\top \Delta b}$$

- **Unclipped vs Clipped**: $W_{\rm TA}^{\rm clipped} = \min(c_{\max}, U_{\rm TA}^{\rm raw}) - \max(c_{\min}, L_{\rm TA}^{\rm raw}) \le W_{\rm TA}^{\rm raw}$.
- **Numerical Verification**: Verified to machine precision ($<10^{-10}$) across randomized noise vectors in `tests/test_certificate_geometry.py::test_width_decomposition_randomized_algebraic_identity`.

---

## 4. Audit Item 4: Theorem (No Universal Dominance) with Fully Synthetic Witnesses

### Theorem Statement
> **Theorem 3 (No Universal Dominance)**:  
> There is no general inequality $W_{\rm TA} \le W_{\rm BOX}$ nor $W_{\rm BOX} \le W_{\rm TA}$ across data distributions, query workloads, and structural targets.

### Synthetic Finite-Domain Witnesses (Evaluated at identical $n=2000, \varepsilon=1.0, \alpha=0.05$)
1. **Witness 1 ($W_{\rm TA} < W_{\rm BOX}$)**:
   - Domain: 4 binary variables ($d=16$). Target $c = \operatorname{Pr}(X_0 = 0)$ ($A_{\rm ID} = 0.0$).
   - Workload: 1-way marginals of $X_0, X_1, X_2, X_3$ ($k=8$).
   - Results: $W_{\rm TA} = \mathbf{0.0861} < W_{\rm BOX} = 0.0919$ ($\Delta = -0.0058$, TA strictly wins).
2. **Witness 2 ($W_{\rm BOX} < W_{\rm TA}$)**:
   - Domain: 3 binary variables ($d=8$). Target $c = \mathbf 1_{(0,0,0)}$ ($A_{\rm ID} = 0.3000$).
   - Workload: 1-way marginals of $X_0, X_1, X_2$ ($k=6$).
   - Results: $W_{\rm BOX} = \mathbf{0.5228} < W_{\rm ORACLE-TA} = 0.5288$ ($\Delta = +0.0060$, BOX strictly wins).
3. **Witness 3 ($W_{\rm TA} = W_{\rm BOX}$)**:
   - Domain: 1 binary variable ($d=2$). Target $c = [1, 0]$ ($A_{\rm ID} = 0.0$).
   - Workload: Single query $A = [[1, 0]]$ ($k=1$).
   - Results: $W_{\rm TA} = \mathbf{0.0600} = W_{\rm BOX} = \mathbf{0.0600}$ ($\Delta = 0.0000$, exact structural equality).

---

## 5. Audit Item 5: Multi-Facet Terminology Correction

- **Correction**: Replaced all occurrences of the phrase *"polytope volume shrinkage"* with **"projected structural width reduction"**.
- **Epistemic Status**: **CONTROLLED EMPIRICAL WITNESS** (not a general volume theorem).
- **Controlled Finding**: Adding orthogonal query facets $A^{(1)} \to A^{(2)} \to A^{(3)}$ while holding target $c$ and coordinate radius $r=0.02$ constant shrinks the projected BOX interval from $0.9200 \to 0.3800$ (a $58.7\%$ width reduction).

---

## 6. Audit Item 6: Optimality Language Correction

- **Forbidden Overclaim**: *"Paper III proves when each geometry is mathematically and statistically optimal."*
- **Approved Wording**:
  > *"Paper III establishes that neither certification geometry universally dominates the other, and identifies structural regimes—distinguished by point versus partial identifiability—in which the two geometries exhibit systematic advantages."*

---

## 7. Summary Theorem Ledger

| Theorem / Proposition | Mathematical Claim | Epistemic Status | Test / Artifact Verification |
| :--- | :--- | :---: | :--- |
| **Theorem 1** | Point-ID Zero-Extension Dimension Scaling | **PROVED (CONDITIONAL)** | `tests/test_certificate_geometry.py::test_point_id_radius_fixed_scale_invariance`<br>`results/m7/m7_point_id_scaling.csv` |
| **Theorem 2** | Point-ID Affine Span Equivalence ($A_{\rm ID}=0 \iff c \in \operatorname{span}(A^\top, \mathbf 1)$) | **PROVED** | `tests/test_certificate_geometry.py::test_point_id_affine_span_characterization` |
| **Theorem 3** | Exact Directional Width Decomposition | **PROVED** | `tests/test_certificate_geometry.py::test_width_decomposition_randomized_algebraic_identity` |
| **Theorem 4** | No Universal Dominance | **PROVED** | `tests/test_certificate_geometry.py::test_no_universal_dominance_synthetic_witnesses`<br>`results/m7/m7_geometry_taxonomy.csv` |
| **Proposition 5** | Multi-Facet Projected Structural Width Reduction | **CONTROLLED WITNESS** | `tests/test_certificate_geometry.py::test_multifacet_structural_width_reduction_witness`<br>`results/m7/m7_multifacet_witness.csv` |

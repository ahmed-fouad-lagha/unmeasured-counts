# Milestone M5 Real-Data Experimental Protocol

**Milestone**: M5 (Real-Data Validation of Target-Aware Private Structural Certification)  
**Status**: FROZEN BEFORE EXECUTION  
**Repository**: `private-structural-identification`  
**Starting Commit**: `30a7e86c029d1e14d8e2db79cd4304c32a0612cc`

---

## 1. Population Convention: Finite-Population Benchmark

True population distributions are inaccessible for observational datasets. We adopt the **finite-population benchmark convention**:
1. Preprocess each full tabular dataset deterministically into a discrete domain $\mathcal D$.
2. Define the empirical frequency distribution of the complete preprocessed dataset as the ground truth benchmark distribution $P_{\mathrm{pop}} \in \Delta(\mathcal D)$.
3. Compute exact structural values $S(P_{\mathrm{pop}}) = c^\top P_{\mathrm{pop}}$ and exact identified bounds $A_{\mathrm{ID}} = U_S(A_W P_{\mathrm{pop}}) - L_S(A_W P_{\mathrm{pop}})$.
4. In each Monte Carlo replicate, draw $n$ observations IID with replacement from $P_{\mathrm{pop}}$ to obtain empirical sample $\widehat P_n$, compute empirical workload $\widehat b = A_W \widehat P_n$, and add Laplace noise $Z \sim \operatorname{Laplace}(0, s)^k$ to form private release $\widetilde b = \widehat b + Z$.
5. Evaluate coverage as empirical-population benchmark coverage:
   $$\Pr_{X_{1:n} \sim P_{\mathrm{pop}}, Z} \left[ S(P_{\mathrm{pop}}) \in \mathrm{CI}(X_{1:n}, Z) \right] \ge 1 - \alpha$$
*(This certifies coverage of the finite benchmark population $P_{\mathrm{pop}}$, not asymptotic extrapolation to an unobserved external universe).*

---

## 2. Dataset Provenance & Preprocessing

### A. Datasets & Checksums
1. **Adult Income**:
   - Source: UCI Machine Learning Repository / Census Income Dataset
   - File: `data/raw/adult/adult.data`
   - SHA256: `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`
   - Raw records: 32,561 rows, 15 columns
2. **Bank Marketing**:
   - Source: UCI Machine Learning Repository / Portuguese Banking Institution Direct Marketing
   - File: `data/raw/bank_marketing/bank-full.csv`
   - SHA256: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`
   - Raw records: 45,211 rows, 17 columns
3. **Taiwanese Credit Default**:
   - Source: UCI Machine Learning Repository / Default of Credit Card Clients Dataset
   - File: `data/raw/taiwanese_credit/default_of_credit_card_clients.xls`
   - SHA256: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`
   - Raw records: 30,000 rows, 25 columns

### B. Projected Finite Domains
1. **Adult ($|\mathcal D| = 216$)**:
   - `education` (4 levels: `LessThanHS`, `HSgrad`, `SomeCollege`, `BachelorsPlus`)
   - `marital_status` (3 levels: `Married`, `NeverMarried`, `SeparatedDivorced`)
   - `occupation` (3 levels: `WhiteCollar`, `BlueCollar`, `ServiceOther`)
   - `hours_per_week` (3 levels: `PartTime` [<40], `FullTime` [40], `OverTime` [>40])
   - `income` (2 levels: `<=50K`, `>50K`)
   - Total states: $4 \times 3 \times 3 \times 3 \times 2 = 216$.
2. **Bank Marketing ($|\mathcal D| = 108$)**:
   - `education` (3 levels: `primary`, `secondary`, `tertiary`)
   - `marital` (3 levels: `married`, `single`, `divorced`)
   - `contact` (3 levels: `cellular`, `telephone`, `unknown`)
   - `housing` (2 levels: `yes`, `no`)
   - `y` (2 levels: `yes`, `no`)
   - Total states: $3 \times 3 \times 3 \times 2 \times 2 = 108$.
3. **Taiwanese Credit Default ($|\mathcal D| = 162$)**:
   - `PAY_0` (3 levels: `paid_duly` [<=0], `delay_1m` [1], `delay_2m_plus` [>=2])
   - `PAY_2` (3 levels: `paid_duly` [<=0], `delay_1m` [1], `delay_2m_plus` [>=2])
   - `LIMIT_BAL` (3 quantile bins: `low`, `med`, `high`)
   - `EDUCATION` (3 levels: `grad_school` [1], `university` [2], `other` [3+])
   - `default` (2 levels: `default`, `non_default`)
   - Total states: $3 \times 3 \times 3 \times 3 \times 2 = 162$.

---

## 3. Structural Targets (Frozen Before Certification)

Six structurally interpretable linear functionals $S(P) = c^\top P$:

| ID | Dataset | Structural Target Description | Functional Definition |
|---|---|---|---|
| **Adult-T1** | Adult | High-income married rate | $S(P) = P(\text{income} = '>50K' \land \text{marital} = \text{'Married'})$ |
| **Adult-T2** | Adult | High-income white-collar rate | $S(P) = P(\text{income} = '>50K' \land \text{occupation} = \text{'WhiteCollar'})$ |
| **Bank-T1** | Bank | Cellular contact subscription rate | $S(P) = P(y = \text{'yes'} \land \text{contact} = \text{'cellular'})$ |
| **Bank-T2** | Bank | Tertiary education subscription rate | $S(P) = P(y = \text{'yes'} \land \text{education} = \text{'tertiary'})$ |
| **Credit-T1** | Credit | High credit limit default rate | $S(P) = P(\text{default} = 1 \land \text{LIMIT\_BAL} = \text{'high'})$ |
| **Credit-T2** | Credit | Persistent delinquency default rate | $S(P) = P(\text{default} = 1 \land \text{PAY\_0} = \text{'delay\_2m\_plus'})$ |

---

## 4. Workload Operators & Sensitivity Accounting

Workloads consist of $W = W_{\rm core} \cup W_{\rm nuisance}$ evaluated over each 5-variable projection:
- **Core scopes**: All 1-way marginals (5 scopes) + selected primary 2-way marginals.
- **Nuisance scopes**: Additional overlapping 2-way marginals over other feature pairs.
- Total scopes per dataset: 10 scopes (all 5 1-way marginals and 5 selected 2-way marginals).
- Neighboring relation: Replacement adjacency ($\Delta_1 = 2M/n$).
- Laplace noise scale: $s = \Delta_1 / \varepsilon = \frac{2M}{n\varepsilon}$.

---

## 5. Experimental Grid & Method Pairing

- **Nominal Significance**: $\alpha = 0.05$ (95% coverage guarantee).
- **Sample Sizes**: $n \in \{500, 2000, 10000\}$.
- **Privacy Budgets**: $\varepsilon \in \{0.25, 1.0, 4.0\}$.
- **Repetitions**: $N = 500$ independent Monte Carlo draws per configuration.
- **Strict Pairing**: In every replicate, BOX (M3 simultaneous box) and TA (M4 target-aware directional certificate) receive the exact same empirical sample $\widehat P_n$ and private release $\widetilde b = A_W \widehat P_n + Z$.
- **Pre-Replicate Canonical Duals**: Dual vectors $\lambda, \mu$ are solved once on the uniform prior $p_0 = \mathbf 1 / |\mathcal D|$ before observing any sample or release.

---

## 6. Predeclared Success Criteria

- **STRONG GO**:
  1. No logical implication violations.
  2. Empirical coverage consistent with 95% nominal on all targets.
  3. TA mean width $<$ BOX mean width in at least **5 of 6 targets**.
  4. Median relative tightening $\ge 20\%$.
  5. Paired difference $A_{\mathrm{BOX}} - A_{\mathrm{TA}} > 0$ with bootstrap 95% CI strictly positive for majority of configurations.
- **GO**:
  1. No logical implication violations.
  2. Valid coverage.
  3. TA materially tighter in at least **4 of 6 targets**.
- **NO-GO**: Systematic undercoverage, logical failures, or TA failing to tighten BOX across datasets.

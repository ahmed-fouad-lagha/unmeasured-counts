# Simple Inference on Functionals of Set-Identified Parameters Defined by Linear Moments (Cho & Russell)

PDF: arXiv:1810.03180v10; published in *JBES* 2024.

## 1. Claim
Bootstrapping the value functions of **randomly perturbed LPs** gives uniformly valid, grid-free CIs for a linear functional in linear-moment-inequality models. The CI has "coverage probability of 1 over the identified set, but obtains exact coverage on an outer set" (p1).

## 2. Theory
- §2 gives motivating examples (missing data, interval regression, Kasy's counterfactual policies) and a 6-step recipe before any assumptions (p7–12).
- **Thm 3.1** (p17): LP value functions are uniformly Hadamard differentiable under nonempty interior, unique multipliers and unique solutions. Failures are drawn in Fig. 1–2.
- Spingarn–Rockafellar genericity: a random perturbation ξ ~ U[0, ε̄] makes these conditions hold almost surely.
- **Thm 3.2** (p22) is **asymptotic and uniform**. Coverage → 1 for every ψ in Ψ_I, and ≥ 1−α on an outer set Ψ̃_α ⊃ Ψ_I.
- The cost is stated candidly: the method "moves the goalpost" (p4, p23), and there is "zero power for local alternatives drifting to a point in the identified set" (p13).
- Proofs are in App. A. There is no optimality result.

## 3. Experiments
- These are Monte Carlo only: **R = 500, B = 999** (p27), with no real data.
- A stress DGP (Andrews–Han, CQ fails, L ∈ {1,10}) plus the three §2 examples, with n from 250 to 10⁶.
- Baselines: FSST (Fang et al.) and Gafarov (primal/dual).
- **Metric**: worst-case coverage over points of the identified set (p27). Tables also show averaged estimated and perturbed bounds.
- Plots: **coverage vs ε̄** for several n (Fig. 3), and **coverage as a function of ψ** with the identified set marked (Fig. 5–7). There is a runtime table (Table 4).

## 4. How they convince
- Breaking competitors on a hard case: at L=10, Gafarov's 90% CI covers 0.112 (primal) and 0.048 (dual), and ε̄=0 gives 0.408 (p24–25).
- Tuning sensitivity is shown openly. They warn against redrawing ξ: keeping the smallest of 1000 draws "eliminates" the benefit (Fig. 4, p27).
- Runs at n=10⁵–10⁶ show the CI is not overly wide.

## 5. Reviewer weaknesses
- Conservative by design. This is acknowledged, not fixed.
- How to choose ε̄ is "an unresolved question" (p32).
- Results are asymptotic only, with a fixed number of constraints (fn. 3, p6).
- The randomized ξ hurts reproducibility. There is no application.

## 6. Lessons and positioning
**What they cover:** a **point** ψ₀ ∈ Ψ_I (Imbens–Manski target). Validity is **asymptotic, uniform**. The data are an iid sample with **no privacy noise**. The structure (min/max of a linear objective over a polyhedron) is the same as ours.

**How we position:**
- **State the target difference.** We cover the **whole interval** [L, U] with **finite-sample**, non-randomized guarantees, under known **DP noise**. Their CI is not designed to contain [L, U] at 1−α.
- **Their problem is our motivation.** LP value functions are non-differentiable (CQ and uniqueness can fail), which breaks the delta method and the bootstrap. Weak duality **needs no differentiability**: any dual-feasible λ gives a valid bound. We need no constraint qualification, no uniqueness, and no ε̄.
- **Borrow their degenerate stress DGP**, and show that ours keeps coverage there while the parametric bootstrap fails.
- **Adopt the "coverage as a function of ψ" plot** with the set marked. Add "P(whole set contained)" as our primary metric.
- Optionally, include their method or FSST as a non-private (ε=∞) asymptotic baseline for econometrics-minded reviewers.
- Mirror their candour: state our conservativeness (α/K, one-sided tails) in one sentence in the introduction.

# AI Use Log — HydroSense-Kenya
**ICS 2207 Scientific Computing | Capstone Project**

This log documents every instance where an AI tool was used during this project.
Each entry records the exact prompt, a summary of the AI output, whether it was
accepted, what was modified, and how it was independently validated.

---

## Format

| Field | Description |
|-------|-------------|
| **Prompt** | Exact or paraphrased prompt given to the AI |
| **AI Output Summary** | What the AI produced |
| **Accepted?** | Fully / Partly / No |
| **Modifications Made** | What was changed and why |
| **Validation Method** | How correctness was independently verified |

---

## Entry 1 — Generating pytest cases for the bisection method

**Prompt:**
> "Generate pytest test cases for a bisection root-finding function that takes
> f, a, b, tol, max_iter and returns a dict with root, iterations, final_error,
> converged, and history keys."

**AI Output Summary:**
AI proposed three tests: (1) `x²−4=0` with bracket `[0,3]`, (2) a test that
invalid brackets raise `ValueError`, and (3) a convergence check comparing iteration
count to a threshold.

**Accepted?** Partly

**Modifications Made:**
- Tolerance tightened from `1e-3` to `1e-5` for stricter validation
- Added a fourth test using `irrigation_root_function` to verify domain relevance
- Added a test with negative root (`x²−9=0` in `[−5, 0]`) for broader coverage
- Newton-Raphson convergence test was rewritten: original used a narrow bracket
  where bisection converges in 1 step, making the comparison meaningless;
  replaced with `[0.001, 100]` bracket to give a fair comparison

**Validation Method:**
Compared all three methods' roots against the analytical solution `x=2` for `x²−4`.
Verified `abs(f(root)) < 1e-5` for each. Confirmed all methods agree to 6 decimal
places on the irrigation root-finding problem.

---

## Entry 2 — Explaining why central difference is more accurate than forward difference

**Prompt:**
> "Explain why central difference is more accurate than forward or backward
> difference for numerical differentiation."

**AI Output Summary:**
AI provided a Taylor series argument: forward difference has O(h) truncation error
because the leading error term is proportional to `h·f''(x)/2`. Central difference
subtracts `f(x+h)` and `f(x-h)`, causing the first-order error terms to cancel,
leaving O(h²) accuracy.

**Accepted?** Yes

**Modifications Made:**
Edited for brevity and added a concrete numerical experiment in Level 3 notebook:
compared all three methods against `cos(1.0)` (analytical derivative of `sin(x)` at
`x=1`) at `h=1e-4`. Results confirmed the explanation empirically.

**Validation Method:**
Central difference error: `≈ 1e-9`. Forward difference error: `≈ 5e-5`. Ratio
confirmed O(h²) vs O(h) behaviour. Also cross-checked with lecture notes.

---

## Entry 3 — Monte Carlo rainfall scenario generation function

**Prompt:**
> "Write a Python function that generates N Monte Carlo rainfall scenarios by
> adding Gaussian noise to observed daily rainfall, ensuring all values remain
> non-negative and that the function is reproducible with a seed."

**AI Output Summary:**
AI proposed using `np.random.normal` with noise scaled proportionally to the
observed values, and `np.clip(scenarios, 0, None)` to enforce non-negativity.

**Accepted?** Partly

**Modifications Made:**
- Replaced `np.random.normal` + `np.clip` pattern with `np.random.default_rng(seed)`
  for reproducibility (the legacy `np.random.normal` ignores seeds set after import)
- Replaced `np.clip` with `np.maximum(scenarios, 0.0)` — semantically clearer
- Changed noise scale from `noise_pct * observed` to `noise_pct * np.maximum(observed, 1.0)`
  to avoid zero noise on completely dry days, which would make dry days deterministic

**Validation Method:**
Checked output shape is `(n_scenarios, N_days)`. Verified all values `≥ 0` using
`np.all(scenarios >= 0)`. Confirmed that running twice with `seed=42` gives identical
results. Confirmed mean of 1,000 scenarios is within 5% of observed rainfall mean.

---

## Entry 4 — Gaussian elimination with partial pivoting

**Prompt:**
> "Implement Gaussian elimination with partial pivoting in Python to solve Ax=b
> without using numpy.linalg.solve or scipy."

**AI Output Summary:**
AI provided a row-reduction algorithm that selects the row with the largest absolute
value in the pivot column before elimination (partial pivoting), builds an augmented
matrix `[A|b]`, and back-substitutes.

**Accepted?** Partly

**Modifications Made:**
- Added explicit near-zero pivot detection: `if abs(pivot) < 1e-12: raise ValueError`
  with an informative message identifying the column
- Restructured to use `np.hstack([A, b.reshape(-1,1)])` for cleaner augmented matrix
- Added the full Gauss-Jordan elimination (both forward and back elimination in one
  pass) rather than the two-pass forward-then-back approach AI proposed

**Validation Method:**
Tested on 2×2, 3×3, and 4×4 identity matrices. Compared against `np.linalg.solve`
on all cases: `max(|x_ours − x_numpy|) < 1e-10`. Tested singular matrix raises
`ValueError` correctly. Verified 3-zone water allocation: `x.sum() == 1200 L` exactly.

---

## Summary Table

| # | Task | Tool Used | Accepted | Modified | Validated |
|---|------|-----------|----------|----------|-----------|
| 1 | pytest cases for bisection | AI assistant | Partly | Yes — tolerance, added tests | Root comparison, f(root) check |
| 2 | Central difference explanation | AI assistant | Yes | Minor — added experiment | Numerical verification vs cos(1) |
| 3 | Monte Carlo generation | AI assistant | Partly | Yes — rng, maximum, noise floor | Shape, non-negativity, mean proximity |
| 4 | Gaussian elimination | AI assistant | Partly | Yes — pivot check, Gauss-Jordan | vs np.linalg.solve, singular test |

**Principle applied throughout:** No AI output was accepted without independent
inspection, modification where needed, and validation against an authoritative
reference. The understanding demonstrated in this project — including the ability
to explain every algorithm line by line — is the group's own.

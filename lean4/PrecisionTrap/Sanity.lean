/-
Copyright (c) 2026 Igor Svoboda. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Igor Svoboda
-/
module

public import PrecisionTrap.Basic
public import PrecisionTrap.Theorem3_PrecisionDissipation

/-!
# Boundary-Failure Sanity Control (Half-ULP Sharpness)

Proves that violating the sub-half-ULP hypothesis of Theorem 1(a) reverses the
universal error floor and rules out vacuous definitions.
-/

@[expose] public section

open scoped BigOperators
open PrecisionTrap

namespace PrecisionTrap.Sanity

/-- **Sanity Control (Exact `1/2 ULP` Boundary Sharpness):**
Violating the sub-half-ULP condition (`|Delta W| = 3/4 > 1/2 = u/2` with `u = 1`) reverses
the universal lower bound: stochastic rounding (`q = 3/4`) achieves expected squared error
`3/16 < 9/16 = Delta W^2`. This shows `|Delta W| <= u / 2` in Theorem 1(a) is sharp. -/
theorem sanity_thm3_above_half_ulp_beats_delta_sq :
    Theorem3.expectedSqErr (3 / 4 : ℝ) 1 (3 / 4 : ℝ) < (3 / 4 : ℝ) ^ 2 := by
  rw [Theorem3.quantizer_pareto_identity]
  norm_num

end PrecisionTrap.Sanity

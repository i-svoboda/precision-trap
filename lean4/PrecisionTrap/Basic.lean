/-
Copyright (c) 2026 Igor Svoboda. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Igor Svoboda
-/
module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Tactic.FinCases

/-!
# Matrix and ULP Grid Prelude (`PrecisionTrap`)

Shared real-matrix and per-coordinate ULP grid type aliases for the
`PrecisionTrap` formalization. Contains zero theorem or lemma declarations.
-/

@[expose] public section

namespace PrecisionTrap

/-- Real matrix with dimensions `m × n`. -/
abbrev RealMatrix (m n : ℕ) := Matrix (Fin m) (Fin n) ℝ

/-- Per-coordinate floating-point grid spacing `u_{ij} : ℝ` on a `dOut × dIn` matrix. -/
abbrev UlpGrid (dOut dIn : ℕ) := Fin dOut → Fin dIn → ℝ

/-- Finite Euclidean inner product on `Fin n → ℝ`. -/
def vecDot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

end PrecisionTrap

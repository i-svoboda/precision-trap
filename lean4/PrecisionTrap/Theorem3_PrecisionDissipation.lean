/-
Copyright (c) 2026 Igor Svoboda. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Igor Svoboda
-/
module

public import PrecisionTrap.Basic
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Finite-Precision Quantization-Dissipation, Block-Correlated Spectral Floor
& Unfolded Residual-Bank Conservation (Paper Theorem 1(a-c) and Theorem 2)

The filename (`Theorem3_PrecisionDissipation.lean`), its 34 compiled declarations,
and all 18 Table 4 identifiers match Table 4 (p. 21; Appendix A.5) of the
companion preprint verbatim.

Proves:
1. **Theorem 3A (`quantizer_pareto_identity`, `sub_half_ulp_nogo`, `rtn_erasure`,
   `sr_error_identity`):** Exact Pareto identity
   `E[E_{ij}²] = ΔW_{ij}² + q u (u - 2|ΔW|) = ΔW² (1 + α (u/|ΔW| - 2))`,
   universal sub-half-ULP floor `≥ ΔW²` for all coordinate-wise quantizers, RTN erasure,
   and Stochastic Rounding (`Fair Cast`) linear error growth `ΔW² (u/|ΔW| - 1)`.
2. **Theorem 3B (`nullspace_leak_eq_noise_leak`, `sr_expected_nullspace_leak_exact`,
   `sr_nullspace_leak_amplification`):** Full first-principles finite product probability space
   `CoinSpace dOut dIn := (Fin dOut × Fin dIn) → Bool` proving exact unbiasedness, coordinate
   independence (zero cross-terms), exact expected Frobenius squared null-space leakage
   `∑ i j, |ΔW i j| (u i j - |ΔW i j|) ‖(U₀)_{j,:}‖₂²`, and linear amplification
   `≥ (κ - 1) ℓ_min ‖ΔW‖_F²`.
3. **Theorem 3C (`unfolded_bank_exact_conservation`, `unfolded_bank_precision_decoupling`):**
   Exact zero dissipation for unfolded residual banks when `A U₀ = 0`, plus the precision-
   decoupling bound independent of `‖W‖` and `τ_p` under nonzero numerical residual `δ_num`.
4. **Concrete `bf16` Qwen-Scale Non-Vacuity Witness (`theorem3_witness`):**
   `u = 2⁻¹²`, `|ΔW| = 2⁻¹⁶` (`κ = 16`), `U₀ = [1/√2, 1/√2]ᵀ` (`ℓ_min = 1/2`), which shows
   `E[‖ΔW_SR U₀‖_F²] = 7.5 ‖ΔW‖_F²` while unfolded residual bank gives exact `0` leak.
-/

@[expose] public section

namespace PrecisionTrap.Theorem3

open Finset Matrix

/-! ### Part A: Coordinate-Wise Quantizer Pareto Identity & Universal Sub-Half-ULP No-Go -/

/-- Sign function taking values in `{-1, +1}` with `sgn x * x = |x|`. -/
noncomputable def sgn (x : ℝ) : ℝ := if 0 ≤ x then 1 else -1

lemma sgn_mul_self (x : ℝ) : sgn x * sgn x = 1 := by
  unfold sgn
  split_ifs <;> norm_num

lemma sgn_mul_eq_abs (x : ℝ) : sgn x * x = |x| := by
  unfold sgn
  split_ifs with h
  · rw [one_mul, abs_of_nonneg h]
  · push Not at h
    rw [abs_of_neg h]
    ring

/-- Expected squared error of a coordinate-wise Bernoulli quantizer jumping to
`sgn(Δ) * u` with probability `q` and to `0` with probability `1 - q`. -/
noncomputable def expectedSqErr (Δ u q : ℝ) : ℝ :=
  (1 - q) * (0 - Δ) ^ 2 + q * (sgn Δ * u - Δ) ^ 2

/-- **Theorem 3A-i (Exact Coordinate-Wise Quantizer Pareto Identity):**
`E(q) = Δ² + q u (u - 2|Δ|) = Δ² (1 + α (u / |Δ| - 2))` where `α = q u / |Δ|`. -/
theorem quantizer_pareto_identity (Δ u q : ℝ) :
    expectedSqErr Δ u q = Δ ^ 2 + q * u * (u - 2 * |Δ|) := by
  unfold expectedSqErr
  have h1 : (sgn Δ * u - Δ) ^ 2 = (sgn Δ * sgn Δ) * u ^ 2 - 2 * u * (sgn Δ * Δ) + Δ ^ 2 := by
    ring
  rw [h1, sgn_mul_self, sgn_mul_eq_abs]
  ring

theorem quantizer_pareto_retention {Δ u q : ℝ} (hΔ : Δ ≠ 0) :
    let α := q * u / |Δ|
    expectedSqErr Δ u q = Δ ^ 2 * (1 + α * (u / |Δ| - 2)) := by
  intro α
  rw [quantizer_pareto_identity]
  have habs_ne : |Δ| ≠ 0 := abs_ne_zero.mpr hΔ
  have hsq : |Δ| ^ 2 = Δ ^ 2 := sq_abs Δ
  dsimp only [α]
  field_simp [habs_ne]
  rw [hsq]

/-- **Theorem 3A-ii (Universal Sub-Half-ULP No-Go Lower Bound):**
Whenever `2 |Δ| ≤ u` and `u > 0`, every coordinate-wise quantizer (`0 ≤ q`) incurs
expected squared error `≥ Δ²`. -/
theorem sub_half_ulp_nogo {Δ u q : ℝ} (hu : 0 < u) (hq : 0 ≤ q) (hsub : 2 * |Δ| ≤ u) :
    Δ ^ 2 ≤ expectedSqErr Δ u q := by
  rw [quantizer_pareto_identity]
  have hdiff : 0 ≤ u - 2 * |Δ| := by linarith
  have hprod : 0 ≤ q * u * (u - 2 * |Δ|) := mul_nonneg (mul_nonneg hq (le_of_lt hu)) hdiff
  linarith

/-- **Theorem 3A-iii (RTN Sub-Half-ULP Erasure):**
At `q = 0`, mean signal retention is `0` and expected squared error equals `Δ²`. -/
theorem rtn_erasure (Δ u : ℝ) :
    expectedSqErr Δ u 0 = Δ ^ 2 ∧ (0 : ℝ) * u / |Δ| = 0 := by
  rw [quantizer_pareto_identity]
  constructor <;> ring

/-- **Theorem 3A-iv (Unbiased Stochastic Rounding `Fair Cast` Linear Error Blowup):**
At `q = |Δ| / u`, mean signal retention equals `1` and
`E_SR = |Δ| (u - |Δ|) = Δ² (u / |Δ| - 1)`, which strictly exceeds `Δ²` whenever `2 |Δ| < u`. -/
theorem sr_error_identity {Δ u : ℝ} (hΔ : Δ ≠ 0) (hu : 0 < u) :
    let qSR := |Δ| / u
    qSR * u / |Δ| = 1 ∧
      expectedSqErr Δ u qSR = |Δ| * (u - |Δ|) ∧
      expectedSqErr Δ u qSR = Δ ^ 2 * (u / |Δ| - 1) ∧
      (2 * |Δ| < u → Δ ^ 2 < expectedSqErr Δ u qSR) := by
  intro qSR
  have hu_ne : u ≠ 0 := ne_of_gt hu
  have habs_pos : 0 < |Δ| := abs_pos.mpr hΔ
  have habs_ne : |Δ| ≠ 0 := ne_of_gt habs_pos
  have hsq : |Δ| ^ 2 = Δ ^ 2 := sq_abs Δ
  have hret : qSR * u / |Δ| = 1 := by
    dsimp only [qSR]
    field_simp [hu_ne, habs_ne]
  have herr1 : expectedSqErr Δ u qSR = |Δ| * (u - |Δ|) := by
    rw [quantizer_pareto_identity]
    dsimp only [qSR]
    have hqu : |Δ| / u * u = |Δ| := div_mul_cancel₀ _ hu_ne
    rw [hqu]
    nlinarith [hsq]
  have herr2 : expectedSqErr Δ u qSR = Δ ^ 2 * (u / |Δ| - 1) := by
    rw [herr1]
    field_simp [habs_ne]
    nlinarith [hsq]
  refine ⟨hret, herr1, herr2, ?_⟩
  intro hlt
  rw [herr1]
  nlinarith [hsq, habs_pos]

/-! ### Part B: Finite Product Probability Space & Matrix Null-Space SR Amplification -/

/-- Squared Frobenius norm of a real matrix: `‖M‖_F² = ∑ i, ∑ j, (M i j)²`. -/
def frobNormSq {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, (M i j) ^ 2

lemma frobNormSq_nonneg {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) : 0 ≤ frobNormSq M :=
  Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))

/-- Exact sample space of independent per-entry Bernoulli rounding coins. -/
abbrev CoinSpace (dOut dIn : ℕ) := (Fin dOut × Fin dIn) → Bool

/-- Single Bernoulli coordinate weight: `p` on `true`, `1 - p` on `false`. -/
def bernWeight (p : ℝ) (b : Bool) : ℝ := if b then p else 1 - p

lemma sum_bernWeight (p : ℝ) : ∑ b : Bool, bernWeight p b = 1 := by
  simp [bernWeight]

/-- Exact product probability mass over all `dOut × dIn` independent coins. -/
def prodProb {dOut dIn : ℕ} (q : Fin dOut → Fin dIn → ℝ) (ω : CoinSpace dOut dIn) : ℝ :=
  ∏ idx : Fin dOut × Fin dIn, bernWeight (q idx.1 idx.2) (ω idx)

lemma prodProb_nonneg {dOut dIn : ℕ} {q : Fin dOut → Fin dIn → ℝ}
    (hq : ∀ i j, 0 ≤ q i j ∧ q i j ≤ 1) (ω : CoinSpace dOut dIn) :
    0 ≤ prodProb q ω := by
  unfold prodProb
  refine Finset.prod_nonneg (fun idx _ => ?_)
  unfold bernWeight
  split_ifs
  · exact (hq idx.1 idx.2).1
  · linarith [(hq idx.1 idx.2).2]

/-- Total probability mass of the product measure equals `1`. -/
theorem prodProb_sum_eq_one {dOut dIn : ℕ} (q : Fin dOut → Fin dIn → ℝ) :
    ∑ ω : CoinSpace dOut dIn, prodProb q ω = 1 := by
  unfold prodProb
  let F : (Fin dOut × Fin dIn) → Bool → ℝ := fun idx b => bernWeight (q idx.1 idx.2) b
  change ∑ ω : CoinSpace dOut dIn, ∏ idx : Fin dOut × Fin dIn, F idx (ω idx) = 1
  rw [← Fintype.prod_sum F]
  refine Finset.prod_eq_one (fun idx _ => sum_bernWeight (q idx.1 idx.2))

/-- Single-coordinate marginal expectation over the product probability space. -/
theorem expect_single_coord {dOut dIn : ℕ} (q : Fin dOut → Fin dIn → ℝ)
    (a : Fin dOut × Fin dIn) (f : Bool → ℝ) :
    ∑ ω : CoinSpace dOut dIn, prodProb q ω * f (ω a) =
      q a.1 a.2 * f true + (1 - q a.1 a.2) * f false := by
  let F : (Fin dOut × Fin dIn) → Bool → ℝ :=
    fun idx b => bernWeight (q idx.1 idx.2) b * (if idx = a then f b else 1)
  have hprod : ∀ ω : CoinSpace dOut dIn,
      prodProb q ω * f (ω a) = ∏ idx : Fin dOut × Fin dIn, F idx (ω idx) := by
    intro ω
    unfold prodProb
    dsimp only [F]
    rw [Finset.prod_mul_distrib]
    congr 1
    rw [Finset.prod_ite_eq' Finset.univ a (fun idx => f (ω idx))]
    simp
  simp_rw [hprod]
  rw [← Fintype.prod_sum F]
  have hsingle : ∀ idx : Fin dOut × Fin dIn,
      (∑ b : Bool, F idx b) =
        if idx = a then (q a.1 a.2 * f true + (1 - q a.1 a.2) * f false) else 1 := by
    intro idx
    by_cases h : idx = a
    · subst h
      simp [F, bernWeight]
    · simp [F, h, bernWeight]
  simp_rw [hsingle]
  rw [Finset.prod_ite_eq' Finset.univ a]
  simp

/-- Pairwise independence of distinct coordinates over the product probability space. -/
theorem expect_pair_distinct_coords {dOut dIn : ℕ} (q : Fin dOut → Fin dIn → ℝ)
    {a b : Fin dOut × Fin dIn} (hab : a ≠ b) (fa fb : Bool → ℝ) :
    ∑ ω : CoinSpace dOut dIn, prodProb q ω * (fa (ω a) * fb (ω b)) =
      (q a.1 a.2 * fa true + (1 - q a.1 a.2) * fa false) *
      (q b.1 b.2 * fb true + (1 - q b.1 b.2) * fb false) := by
  let F : (Fin dOut × Fin dIn) → Bool → ℝ :=
    fun idx c => bernWeight (q idx.1 idx.2) c *
      (if idx = a then fa c else if idx = b then fb c else 1)
  have hprod : ∀ ω : CoinSpace dOut dIn,
      prodProb q ω * (fa (ω a) * fb (ω b)) = ∏ idx : Fin dOut × Fin dIn, F idx (ω idx) := by
    intro ω
    unfold prodProb
    dsimp only [F]
    rw [Finset.prod_mul_distrib]
    congr 1
    have hsplit :
        ∏ idx : Fin dOut × Fin dIn,
            (if idx = a then fa (ω idx) else if idx = b then fb (ω idx) else 1) =
          fa (ω a) * ∏ idx ∈ Finset.univ.erase a,
            (if idx = a then fa (ω idx) else if idx = b then fb (ω idx) else 1) := by
      rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ a)]
      simp
    rw [hsplit]
    congr 1
    have hb_mem : b ∈ Finset.univ.erase a := Finset.mem_erase.mpr ⟨hab.symm, Finset.mem_univ b⟩
    have hsplit2 :
        ∏ idx ∈ Finset.univ.erase a,
            (if idx = a then fa (ω idx) else if idx = b then fb (ω idx) else 1) =
          fb (ω b) * ∏ idx ∈ (Finset.univ.erase a).erase b,
            (if idx = a then fa (ω idx) else if idx = b then fb (ω idx) else 1) := by
      rw [← Finset.mul_prod_erase (Finset.univ.erase a) _ hb_mem]
      simp [hab.symm]
    rw [hsplit2]
    have hrest :
        ∏ idx ∈ (Finset.univ.erase a).erase b,
            (if idx = a then fa (ω idx) else if idx = b then fb (ω idx) else 1) = 1 := by
      refine Finset.prod_eq_one (fun idx hidx => ?_)
      have hne_b : idx ≠ b := (Finset.mem_erase.mp hidx).1
      have hne_a : idx ≠ a := (Finset.mem_erase.mp (Finset.mem_erase.mp hidx).2).1
      simp [hne_a, hne_b]
    rw [hrest, mul_one]
  simp_rw [hprod]
  rw [← Fintype.prod_sum F]
  have hsingle : ∀ idx : Fin dOut × Fin dIn,
      (∑ c : Bool, F idx c) =
        if idx = a then (q a.1 a.2 * fa true + (1 - q a.1 a.2) * fa false)
        else if idx = b then (q b.1 b.2 * fb true + (1 - q b.1 b.2) * fb false)
        else 1 := by
    intro idx
    by_cases ha : idx = a
    · subst ha; simp [F, bernWeight]
    · by_cases hb : idx = b
      · subst hb; simp [F, ha, bernWeight]
      · simp [F, ha, hb, bernWeight]
  simp_rw [hsingle]
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ a)]
  simp only [ite_true]
  congr 1
  have hb_mem : b ∈ Finset.univ.erase a := Finset.mem_erase.mpr ⟨hab.symm, Finset.mem_univ b⟩
  rw [← Finset.mul_prod_erase (Finset.univ.erase a) _ hb_mem]
  simp only [hab.symm, ite_false, ite_true]
  have hrest :
      ∏ idx ∈ (Finset.univ.erase a).erase b,
          (if idx = a then q a.1 a.2 * fa true + (1 - q a.1 a.2) * fa false
           else if idx = b then q b.1 b.2 * fb true + (1 - q b.1 b.2) * fb false
           else 1) = 1 := by
    refine Finset.prod_eq_one (fun idx hidx => ?_)
    have hne_b : idx ≠ b := (Finset.mem_erase.mp hidx).1
    have hne_a : idx ≠ a := (Finset.mem_erase.mp (Finset.mem_erase.mp hidx).2).1
    simp [hne_a, hne_b]
  rw [hrest, mul_one]

/-- Stochastic Rounding jump probability `q_SR(i, j) = |ΔW i j| / u i j`. -/
noncomputable def srProb {dOut dIn : ℕ} (ΔW : Matrix (Fin dOut) (Fin dIn) ℝ)
    (u : Fin dOut → Fin dIn → ℝ) (i : Fin dOut) (j : Fin dIn) : ℝ :=
  |ΔW i j| / u i j

/-- Coordinate-wise quantization noise realization `E(ω)_{ij} = ΔŴ(ω)_{ij} - ΔW_{ij}`. -/
noncomputable def coordNoise {dOut dIn : ℕ} (ΔW : Matrix (Fin dOut) (Fin dIn) ℝ)
    (u : Fin dOut → Fin dIn → ℝ) (ω : CoinSpace dOut dIn) : Matrix (Fin dOut) (Fin dIn) ℝ :=
  Matrix.of fun i j => (if ω (i, j) then sgn (ΔW i j) * u i j else 0) - ΔW i j

/-- Quantized folded adapter update realization `ΔŴ(ω) = ΔW + E(ω)`. -/
noncomputable def quantizedUpdate {dOut dIn : ℕ} (ΔW : Matrix (Fin dOut) (Fin dIn) ℝ)
    (u : Fin dOut → Fin dIn → ℝ) (ω : CoinSpace dOut dIn) : Matrix (Fin dOut) (Fin dIn) ℝ :=
  ΔW + coordNoise ΔW u ω

lemma sr_single_mean_zero {Δ u : ℝ} (hu : 0 < u) :
    (|Δ| / u) * (sgn Δ * u - Δ) + (1 - |Δ| / u) * (0 - Δ) = 0 := by
  have hu_ne : u ≠ 0 := ne_of_gt hu
  have h1 : |Δ| * sgn Δ = Δ := by
    unfold sgn
    split_ifs with h
    · rw [abs_of_nonneg h, mul_one]
    · push Not at h
      rw [abs_of_neg h]
      ring
  field_simp [hu_ne]
  nlinarith [h1]

lemma sr_single_var_eq {Δ u : ℝ} (hu : 0 < u) :
    (|Δ| / u) * (sgn Δ * u - Δ) ^ 2 + (1 - |Δ| / u) * (0 - Δ) ^ 2 = |Δ| * (u - |Δ|) := by
  have hu_ne : u ≠ 0 := ne_of_gt hu
  have h1 : (sgn Δ * u - Δ) ^ 2 = u ^ 2 - 2 * u * |Δ| + Δ ^ 2 := by
    have ha : (sgn Δ * u - Δ) ^ 2 = (sgn Δ * sgn Δ) * u ^ 2 - 2 * u * (sgn Δ * Δ) + Δ ^ 2 := by
      ring
    rw [ha, sgn_mul_self, sgn_mul_eq_abs]
    ring
  rw [h1]
  have hsq : |Δ| ^ 2 = Δ ^ 2 := sq_abs Δ
  field_simp [hu_ne]
  nlinarith [hsq]

/-- **Theorem 3B-i (Deterministic Protected-Subspace Leakage Identity):**
For any noise realization `E` and `ΔW` with `ΔW * U₀ = 0`, `‖(ΔW + E) U₀‖_F² = ‖E U₀‖_F²`. -/
theorem nullspace_leak_eq_noise_leak {dOut dIn k0 : ℕ}
    (ΔW E : Matrix (Fin dOut) (Fin dIn) ℝ) (U0 : Matrix (Fin dIn) (Fin k0) ℝ)
    (hnull : ΔW * U0 = 0) :
    frobNormSq ((ΔW + E) * U0) = frobNormSq (E * U0) := by
  rw [Matrix.add_mul, hnull, zero_add]

/-- **Theorem 3B-ii (Exact Expected Frobenius Null-Space Leakage Under Independent SR):**
Over the exact finite product probability space `CoinSpace dOut dIn`, independent unbiased
Stochastic Rounding of any null-space adapter (`ΔW * U₀ = 0`, `|ΔW i j| ≤ u i j` so every
Bernoulli probability lies in `[0, 1]`) has exact expected squared Frobenius leakage onto `U₀`:
`E[‖ΔŴ_SR U₀‖_F²] = ∑ i, ∑ j, |ΔW i j| (u i j - |ΔW i j|) * ‖(U₀)_{j,:}‖₂²`. -/
theorem sr_expected_nullspace_leak_exact {dOut dIn k0 : ℕ}
    (ΔW : Matrix (Fin dOut) (Fin dIn) ℝ) (u : Fin dOut → Fin dIn → ℝ)
    (U0 : Matrix (Fin dIn) (Fin k0) ℝ)
    (hu : ∀ i j, 0 < u i j) (hbound : ∀ i j, |ΔW i j| ≤ u i j) (hnull : ΔW * U0 = 0) :
    ∑ ω : CoinSpace dOut dIn,
        prodProb (srProb ΔW u) ω * frobNormSq (quantizedUpdate ΔW u ω * U0) =
      ∑ i : Fin dOut, ∑ j : Fin dIn,
        |ΔW i j| * (u i j - |ΔW i j|) * (∑ k : Fin k0, (U0 j k) ^ 2) := by
  have _hprob : ∀ i j, 0 ≤ srProb ΔW u i j ∧ srProb ΔW u i j ≤ 1 := fun i j =>
    ⟨div_nonneg (abs_nonneg _) (le_of_lt (hu i j)), (div_le_one (hu i j)).mpr (hbound i j)⟩
  have hleak : ∀ ω : CoinSpace dOut dIn,
      frobNormSq (quantizedUpdate ΔW u ω * U0) =
        ∑ i : Fin dOut, ∑ k : Fin k0, ∑ j1 : Fin dIn, ∑ j2 : Fin dIn,
          (coordNoise ΔW u ω i j1 * coordNoise ΔW u ω i j2) * (U0 j1 k * U0 j2 k) := by
    intro ω
    unfold quantizedUpdate
    rw [nullspace_leak_eq_noise_leak ΔW (coordNoise ΔW u ω) U0 hnull]
    unfold frobNormSq
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun k _ => ?_))
    rw [Matrix.mul_apply, sq, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun j1 _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j2 _ => by ring)
  simp_rw [hleak]
  -- Swap expectation inside the finite sums over i, k, j1, j2
  calc
    ∑ ω : CoinSpace dOut dIn,
        prodProb (srProb ΔW u) ω *
          ∑ i : Fin dOut, ∑ k : Fin k0, ∑ j1 : Fin dIn, ∑ j2 : Fin dIn,
            (coordNoise ΔW u ω i j1 * coordNoise ΔW u ω i j2) * (U0 j1 k * U0 j2 k)
        = ∑ i : Fin dOut, ∑ k : Fin k0, ∑ j1 : Fin dIn, ∑ j2 : Fin dIn,
            (∑ ω : CoinSpace dOut dIn,
              prodProb (srProb ΔW u) ω * (coordNoise ΔW u ω i j1 * coordNoise ΔW u ω i j2)) *
            (U0 j1 k * U0 j2 k) := by
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun k _ => ?_)
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j1 _ => ?_)
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j2 _ => ?_)
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl (fun ω _ => by ring)
    _ = ∑ i : Fin dOut, ∑ k : Fin k0, ∑ j1 : Fin dIn,
          (|ΔW i j1| * (u i j1 - |ΔW i j1|)) * (U0 j1 k) ^ 2 := by
          refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun k _ =>
            Finset.sum_congr rfl (fun j1 _ => ?_)))
          rw [Finset.sum_eq_single j1]
          · have hvar :
                ∑ ω : CoinSpace dOut dIn,
                  prodProb (srProb ΔW u) ω * (coordNoise ΔW u ω i j1 * coordNoise ΔW u ω i j1) =
                |ΔW i j1| * (u i j1 - |ΔW i j1|) := by
              let f : Bool → ℝ := fun b =>
                ((if b then sgn (ΔW i j1) * u i j1 else 0) - ΔW i j1) ^ 2
              have heq : ∀ ω : CoinSpace dOut dIn,
                  prodProb (srProb ΔW u) ω * (coordNoise ΔW u ω i j1 * coordNoise ΔW u ω i j1) =
                    prodProb (srProb ΔW u) ω * f (ω (i, j1)) := by
                intro ω; simp [coordNoise, f, sq]
              simp_rw [heq]
              rw [expect_single_coord (srProb ΔW u) (i, j1) f]
              simpa [f, srProb] using sr_single_var_eq (hu i j1)
            rw [hvar, sq]
          · intro j2 _ hj2
            have hne : (i, j1) ≠ (i, j2) := fun h => hj2 (congrArg Prod.snd h).symm
            have hcov :
                ∑ ω : CoinSpace dOut dIn,
                  prodProb (srProb ΔW u) ω * (coordNoise ΔW u ω i j1 * coordNoise ΔW u ω i j2) =
                0 := by
              let fa : Bool → ℝ := fun b =>
                (if b then sgn (ΔW i j1) * u i j1 else 0) - ΔW i j1
              let fb : Bool → ℝ := fun b =>
                (if b then sgn (ΔW i j2) * u i j2 else 0) - ΔW i j2
              have heq : ∀ ω : CoinSpace dOut dIn,
                  prodProb (srProb ΔW u) ω * (coordNoise ΔW u ω i j1 * coordNoise ΔW u ω i j2) =
                    prodProb (srProb ΔW u) ω * (fa (ω (i, j1)) * fb (ω (i, j2))) := by
                intro ω; simp [coordNoise, fa, fb]
              simp_rw [heq]
              rw [expect_pair_distinct_coords (srProb ΔW u) hne fa fb]
              have hm1 : srProb ΔW u i j1 * fa true + (1 - srProb ΔW u i j1) * fa false = 0 := by
                simpa [fa, srProb] using sr_single_mean_zero (hu i j1)
              rw [hm1, zero_mul]
            rw [hcov, zero_mul]
          · intro hmem; exact absurd (Finset.mem_univ j1) hmem
    _ = ∑ i : Fin dOut, ∑ j : Fin dIn,
          |ΔW i j| * (u i j - |ΔW i j|) * (∑ k : Fin k0, (U0 j k) ^ 2) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [Finset.mul_sum]

/-- **Theorem 3B-iii (Linear `Θ(τ_p)` Null-Space Noise Amplification Under Stochastic Rounding):**
Whenever `u i j ≥ κ |ΔW i j|` (`κ ≥ 1`) and `‖(U₀)_{j,:}‖₂² ≥ ℓ_min ≥ 0`,
`E[‖ΔŴ_SR U₀‖_F²] ≥ (κ - 1) ℓ_min ‖ΔW‖_F²`.
For `κ > 2`, Stochastic Rounding strictly amplifies protected-subspace capability dissipation
beyond the unprojected baseline scale `ℓ_min ‖ΔW‖_F²` by factor `(κ - 1) > 1`. -/
theorem sr_nullspace_leak_amplification {dOut dIn k0 : ℕ}
    (ΔW : Matrix (Fin dOut) (Fin dIn) ℝ) (u : Fin dOut → Fin dIn → ℝ)
    (U0 : Matrix (Fin dIn) (Fin k0) ℝ)
    {κ lmin : ℝ} (hκ : 1 ≤ κ) (hlmin : 0 ≤ lmin)
    (hu : ∀ i j, 0 < u i j) (hnull : ΔW * U0 = 0)
    (hratio : ∀ i j, κ * |ΔW i j| ≤ u i j)
    (hrow : ∀ j : Fin dIn, lmin ≤ ∑ k : Fin k0, (U0 j k) ^ 2) :
    (κ - 1) * lmin * frobNormSq ΔW ≤
      ∑ ω : CoinSpace dOut dIn,
        prodProb (srProb ΔW u) ω * frobNormSq (quantizedUpdate ΔW u ω * U0) := by
  have hbound : ∀ i j, |ΔW i j| ≤ u i j := fun i j => by
    have h1 : 1 * |ΔW i j| ≤ κ * |ΔW i j| := mul_le_mul_of_nonneg_right hκ (abs_nonneg _)
    linarith [hratio i j]
  rw [sr_expected_nullspace_leak_exact ΔW u U0 hu hbound hnull]
  unfold frobNormSq
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum (fun i _ => ?_)
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum (fun j _ => ?_)
  have h1 : (κ - 1) * (ΔW i j) ^ 2 ≤ |ΔW i j| * (u i j - |ΔW i j|) := by
    have hsub : (κ - 1) * |ΔW i j| ≤ u i j - |ΔW i j| := by linarith [hratio i j]
    have hmul := mul_le_mul_of_nonneg_left hsub (abs_nonneg (ΔW i j))
    have hsq : |ΔW i j| * |ΔW i j| = (ΔW i j) ^ 2 := by
      rw [← sq, sq_abs]
    nlinarith [hmul, hsq]
  have h1_nn : 0 ≤ (κ - 1) * (ΔW i j) ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
  have hvar_nn : 0 ≤ |ΔW i j| * (u i j - |ΔW i j|) := le_trans h1_nn h1
  have hstep1 :
      (κ - 1) * (ΔW i j) ^ 2 * lmin ≤ |ΔW i j| * (u i j - |ΔW i j|) * lmin :=
    mul_le_mul_of_nonneg_right h1 hlmin
  have hstep2 :
      |ΔW i j| * (u i j - |ΔW i j|) * lmin ≤
        |ΔW i j| * (u i j - |ΔW i j|) * (∑ k : Fin k0, (U0 j k) ^ 2) :=
    mul_le_mul_of_nonneg_left (hrow j) hvar_nn
  linarith

/-! ### Part B-iv: Correlated Rounding Covariance & Irrational-Subspace Lattice Impossibility -/

/-- Row-wise error covariance matrix `Σ_i = E[E_{i,:}ᵀ E_{i,:}]` under an arbitrary finite
joint rounding distribution `(Ω, p)`. -/
def rowErrorCov {Ω : Type} [Fintype Ω] {dOut dIn : ℕ}
    (p : Ω → ℝ) (E : Ω → Matrix (Fin dOut) (Fin dIn) ℝ) (i : Fin dOut) :
    Matrix (Fin dIn) (Fin dIn) ℝ :=
  Matrix.of fun j1 j2 => ∑ ω : Ω, p ω * (E ω i j1 * E ω i j2)

/-- **Theorem 3B-iv (General Correlated Rounding Covariance Identity):**
For any finite (possibly correlated) rounding distribution `(Ω, p)` and any exact null-space
update `ΔW * U₀ = 0`, expected squared Frobenius leakage equals the exact quadratic trace form
`E[‖(ΔW + E) U₀‖_F²] = ∑ i, tr(U₀ᵀ Σ_i U₀)` where `Σ_i = E[E_{i,:}ᵀ E_{i,:}]`.
Independent coordinate-wise rounding is the diagonal-covariance special case. -/
theorem correlated_nullspace_leak_eq_trace {Ω : Type} [Fintype Ω] {dOut dIn k0 : ℕ}
    (p : Ω → ℝ) (ΔW : Matrix (Fin dOut) (Fin dIn) ℝ)
    (E : Ω → Matrix (Fin dOut) (Fin dIn) ℝ) (U0 : Matrix (Fin dIn) (Fin k0) ℝ)
    (hnull : ΔW * U0 = 0) :
    ∑ ω : Ω, p ω * frobNormSq ((ΔW + E ω) * U0) =
      ∑ i : Fin dOut, ∑ k : Fin k0, (U0ᵀ * rowErrorCov p E i * U0) k k := by
  have hterm : ∀ ω : Ω,
      frobNormSq ((ΔW + E ω) * U0) =
        ∑ i : Fin dOut, ∑ k : Fin k0, ∑ j2 : Fin dIn, ∑ j1 : Fin dIn,
          (E ω i j1 * E ω i j2) * (U0 j1 k * U0 j2 k) := by
    intro ω
    rw [nullspace_leak_eq_noise_leak ΔW (E ω) U0 hnull]
    unfold frobNormSq
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun k _ => ?_))
    rw [Matrix.mul_apply, sq, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j2 _ => ?_)
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun j1 _ => by ring)
  simp_rw [hterm]
  calc
    ∑ ω : Ω, p ω *
        ∑ i : Fin dOut, ∑ k : Fin k0, ∑ j2 : Fin dIn, ∑ j1 : Fin dIn,
          (E ω i j1 * E ω i j2) * (U0 j1 k * U0 j2 k)
        = ∑ i : Fin dOut, ∑ k : Fin k0, ∑ j2 : Fin dIn, ∑ j1 : Fin dIn,
            U0 j1 k * (∑ ω : Ω, p ω * (E ω i j1 * E ω i j2)) * U0 j2 k := by
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun k _ => ?_)
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j2 _ => ?_)
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun j1 _ => ?_)
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl (fun ω _ => by ring)
    _ = ∑ i : Fin dOut, ∑ k : Fin k0, (U0ᵀ * rowErrorCov p E i * U0) k k := by
          refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun k _ => ?_))
          simp only [Matrix.mul_apply, Matrix.transpose_apply, rowErrorCov, Matrix.of_apply,
            Finset.sum_mul]

/-- **Theorem 3B-iv (Rational Correlated Counterexample Witness):**
On a rational subspace `U₀ = [1/√2, 1/√2]ᵀ` with `ΔW = [d, -d]` (`0 < d ≤ u`), coupling both
coordinates to a single shared Bernoulli coin `Z ~ Bernoulli(d / u)` achieves both exact
unbiasedness `E[ΔŴ] = ΔW` and exact zero null-space leakage `ΔŴ(Z) U₀ = 0` almost surely.
This shows coordinate independence is load-bearing for rational subspaces. -/
theorem correlated_rounding_rational_zero_leak_witness {d u : ℝ} (hd : 0 < d) (hdu : d ≤ u) :
    let ΔW : Matrix (Fin 1) (Fin 2) ℝ := !![d, -d]
    let U0 : Matrix (Fin 2) (Fin 1) ℝ := Matrix.of fun _ _ => 1 / Real.sqrt 2
    let p : Bool → ℝ := fun z => if z then d / u else 1 - d / u
    let W_hat : Bool → Matrix (Fin 1) (Fin 2) ℝ := fun z => if z then !![u, -u] else 0
    (∀ z : Bool, 0 ≤ p z) ∧
      (∑ z : Bool, p z = 1) ∧
      (∀ i j, ∑ z : Bool, p z * W_hat z i j = ΔW i j) ∧
      (∀ z : Bool, W_hat z * U0 = 0) ∧
      (∑ z : Bool, p z * frobNormSq (W_hat z * U0) = 0) := by
  intro ΔW U0 p W_hat
  have hu_pos : 0 < u := lt_of_lt_of_le hd hdu
  have hu_ne : u ≠ 0 := ne_of_gt hu_pos
  have hp_nn : ∀ z : Bool, 0 ≤ p z := by
    intro z; cases z
    · simp only [p, Bool.false_eq_true, ↓reduceIte]
      linarith [(div_le_one hu_pos).mpr hdu]
    · simp only [p, ↓reduceIte]
      exact div_nonneg (le_of_lt hd) (le_of_lt hu_pos)
  have hp_sum : ∑ z : Bool, p z = 1 := by simp [p]
  have hunb : ∀ i j, ∑ z : Bool, p z * W_hat z i j = ΔW i j := by
    intro i j
    fin_cases i; fin_cases j <;> simp [p, W_hat, ΔW] <;> field_simp [hu_ne]
  have hzero : ∀ z : Bool, W_hat z * U0 = 0 := by
    intro z
    cases z
    · simp [W_hat]
    · ext i k; fin_cases i; fin_cases k
      simp [W_hat, U0, Matrix.mul_apply, Fin.sum_univ_two]
  have hleak : ∑ z : Bool, p z * frobNormSq (W_hat z * U0) = 0 := by
    refine Finset.sum_eq_zero (fun z _ => ?_)
    rw [hzero z]
    simp [frobNormSq]
  exact ⟨hp_nn, hp_sum, hunb, hzero, hleak⟩

/-- **Theorem 3B-v (Generic-Subspace Correlated Lattice Impossibility):**
Suppose a protected vector `v : Fin dIn → ℝ` has `ℚ`-linearly independent grid-weighted entries
`u_j v_j` (generic real-valued activation subspace over any dyadic floating-point lattice).
Then no correlated probability distribution `(Ω, p)` over integer lattice vectors
`q(ω)_j = z(ω)_j · u_j` can simultaneously preserve exact orthogonality (`∑ j, q(ω)_j v_j = 0`
on all positive-probability outcomes) and be unbiased for any non-zero update `Δw ≠ 0`. -/
theorem generic_subspace_correlated_lattice_impossibility {Ω : Type} [Fintype Ω] {dIn : ℕ}
    (u v Δw : Fin dIn → ℝ)
    (hQindep : ∀ z : Fin dIn → ℤ, (∑ j : Fin dIn, (z j : ℝ) * (u j * v j)) = 0 → ∀ j, z j = 0)
    (p : Ω → ℝ) (z : Ω → Fin dIn → ℤ)
    (horth : ∀ ω : Ω, p ω ≠ 0 → ∑ j : Fin dIn, ((z ω j : ℝ) * u j) * v j = 0)
    (hunbiased : ∀ j : Fin dIn, ∑ ω : Ω, p ω * ((z ω j : ℝ) * u j) = Δw j) :
    ∀ j : Fin dIn, Δw j = 0 := by
  intro j
  rw [← hunbiased j]
  refine Finset.sum_eq_zero (fun ω _ => ?_)
  by_cases hp : p ω = 0
  · simp [hp]
  · have hsum : ∑ k : Fin dIn, (z ω k : ℝ) * (u k * v k) = 0 := by
      have h1 := horth ω hp
      simpa [mul_assoc] using h1
    have hz : z ω j = 0 := hQindep (z ω) hsum j
    simp [hz]

/-- Elementary parity-descent lemma: `a² = 2 b²` over `ℕ` implies `a = 0 ∧ b = 0`. -/
lemma nat_sq_eq_two_mul_sq_zero : ∀ a b : ℕ, a ^ 2 = 2 * b ^ 2 → a = 0 ∧ b = 0 := by
  intro a
  induction a using Nat.strong_induction_on with
  | ind a ih =>
    intro b h
    by_cases ha0 : a = 0
    · subst ha0
      have hb0 : b = 0 := by nlinarith
      exact ⟨rfl, hb0⟩
    · have h2a2 : 2 ∣ a ^ 2 := ⟨b ^ 2, h⟩
      have h2a : 2 ∣ a := by
        have hprime : Nat.Prime 2 := Nat.prime_two
        exact hprime.dvd_of_dvd_pow h2a2
      rcases h2a with ⟨k, rfl⟩
      have hb_eq : b ^ 2 = 2 * k ^ 2 := by nlinarith
      have h2b2 : 2 ∣ b ^ 2 := ⟨k ^ 2, hb_eq⟩
      have h2b : 2 ∣ b := Nat.prime_two.dvd_of_dvd_pow h2b2
      rcases h2b with ⟨m, rfl⟩
      have hk_lt : k < 2 * k := by omega
      have hkm : k ^ 2 = 2 * m ^ 2 := by nlinarith
      have ⟨hk0, hm0⟩ := ih k hk_lt m hkm
      omega

/-- Concrete irrational-subspace witness: on a uniform `bf16` dyadic grid `u = (2⁻¹², 2⁻¹²)` and
irrational direction `v = (1, √2)`, no correlated lattice distribution can achieve exact
orthogonality and unbiasedness for any non-zero update `Δw ≠ 0`. -/
theorem irrational_subspace_impossibility_witness {Ω : Type} [Fintype Ω]
    (Δw : Fin 2 → ℝ) (p : Ω → ℝ) (z : Ω → Fin 2 → ℤ)
    (horth : ∀ ω : Ω, p ω ≠ 0 →
      ∑ j : Fin 2, ((z ω j : ℝ) * (2 : ℝ) ^ (-12 : ℤ)) * (![1, Real.sqrt 2] j) = 0)
    (hunbiased : ∀ j : Fin 2, ∑ ω : Ω, p ω * ((z ω j : ℝ) * (2 : ℝ) ^ (-12 : ℤ)) = Δw j) :
    ∀ j : Fin 2, Δw j = 0 := by
  let u : Fin 2 → ℝ := fun _ => (2 : ℝ) ^ (-12 : ℤ)
  let v : Fin 2 → ℝ := ![1, Real.sqrt 2]
  have hu_ne : (2 : ℝ) ^ (-12 : ℤ) ≠ 0 := by positivity
  have hQindep : ∀ w : Fin 2 → ℤ, (∑ j : Fin 2, (w j : ℝ) * (u j * v j)) = 0 → ∀ j, w j = 0 := by
    intro w hw
    have hlin : (w 0 : ℝ) + (w 1 : ℝ) * Real.sqrt 2 = 0 := by
      simp only [Fin.sum_univ_two, u, v, Matrix.cons_val_zero, Matrix.cons_val_one, mul_one] at hw
      have hfac : ((w 0 : ℝ) + (w 1 : ℝ) * Real.sqrt 2) * (2 : ℝ) ^ (-12 : ℤ) = 0 := by
        linarith
      exact (mul_eq_zero.mp hfac).resolve_right hu_ne
    have hsq_real : ((w 0 : ℝ)) ^ 2 = 2 * ((w 1 : ℝ)) ^ 2 := by
      have hsub : (w 0 : ℝ) = -((w 1 : ℝ) * Real.sqrt 2) := by linarith
      rw [hsub]
      have h2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
      nlinarith
    have hsq_int : (w 0) ^ 2 = 2 * (w 1) ^ 2 := by exact_mod_cast hsq_real
    have hsq_nat : (w 0).natAbs ^ 2 = 2 * (w 1).natAbs ^ 2 := by
      have h0 : ((w 0).natAbs : ℤ) ^ 2 = (w 0) ^ 2 := Int.natAbs_sq (w 0)
      have h1 : ((w 1).natAbs : ℤ) ^ 2 = (w 1) ^ 2 := Int.natAbs_sq (w 1)
      have hz : ((w 0).natAbs : ℤ) ^ 2 = 2 * ((w 1).natAbs : ℤ) ^ 2 := by linarith
      exact_mod_cast hz
    have ⟨h0, h1⟩ := nat_sq_eq_two_mul_sq_zero _ _ hsq_nat
    intro j; fin_cases j
    · exact Int.natAbs_eq_zero.mp h0
    · exact Int.natAbs_eq_zero.mp h1
  exact generic_subspace_correlated_lattice_impossibility u v Δw hQindep p z horth hunbiased

/-! ### Part C: Unfolded Residual-Bank Zero-Dissipation & Precision-Decoupling Corollary -/

/-- Squared Euclidean norm on `Fin m → ℝ`. -/
def vecNormSq {m : ℕ} (v : Fin m → ℝ) : ℝ := ∑ i : Fin m, (v i) ^ 2

/-- Euclidean `ℓ₂` norm on `Fin m → ℝ`. -/
noncomputable def vecNorm {m : ℕ} (v : Fin m → ℝ) : ℝ := Real.sqrt (vecNormSq v)

lemma vecNormSq_nonneg {m : ℕ} (v : Fin m → ℝ) : 0 ≤ vecNormSq v :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

lemma vecNorm_nonneg {m : ℕ} (v : Fin m → ℝ) : 0 ≤ vecNorm v :=
  Real.sqrt_nonneg _

lemma vecNorm_smul {m : ℕ} (s : ℝ) (v : Fin m → ℝ) :
    vecNorm (s • v) = |s| * vecNorm v := by
  unfold vecNorm vecNormSq
  have h1 : ∑ i : Fin m, ((s • v) i) ^ 2 = s ^ 2 * ∑ i : Fin m, (v i) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    simp [Pi.smul_apply, smul_eq_mul]
    ring
  rw [h1, Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq_eq_abs]

lemma vecNorm_add_le {m : ℕ} (u v : Fin m → ℝ) :
    vecNorm (u + v) ≤ vecNorm u + vecNorm v := by
  have hcs : (∑ i : Fin m, u i * v i) ≤ vecNorm u * vecNorm v := by
    have hsq := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin m)) u v
    have h1 : (∑ i : Fin m, u i * v i) ^ 2 ≤ (vecNorm u * vecNorm v) ^ 2 := by
      unfold vecNorm
      rw [mul_pow, Real.sq_sqrt (vecNormSq_nonneg u), Real.sq_sqrt (vecNormSq_nonneg v)]
      exact hsq
    have hrhs_nn : 0 ≤ vecNorm u * vecNorm v := mul_nonneg (vecNorm_nonneg u) (vecNorm_nonneg v)
    nlinarith [sq_nonneg (vecNorm u * vecNorm v - ∑ i : Fin m, u i * v i)]
  have hsq_le : vecNormSq (u + v) ≤ (vecNorm u + vecNorm v) ^ 2 := by
    have hexp : vecNormSq (u + v) = vecNormSq u + 2 * (∑ i : Fin m, u i * v i) + vecNormSq v := by
      unfold vecNormSq
      have h1 : ∀ i, ((u + v) i) ^ 2 = (u i) ^ 2 + 2 * (u i * v i) + (v i) ^ 2 := fun i => by
        simp [Pi.add_apply]; ring
      simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hsq_u : (vecNorm u) ^ 2 = vecNormSq u := Real.sq_sqrt (vecNormSq_nonneg u)
    have hsq_v : (vecNorm v) ^ 2 = vecNormSq v := Real.sq_sqrt (vecNormSq_nonneg v)
    nlinarith
  have hrhs_nn : 0 ≤ vecNorm u + vecNorm v := add_nonneg (vecNorm_nonneg u) (vecNorm_nonneg v)
  unfold vecNorm
  exact (Real.sqrt_le_iff).mpr ⟨hrhs_nn, hsq_le⟩

/-- **Theorem 3C-i (Exact Unfolded Residual-Bank Zero-Dissipation Conservation):**
If `fl 0 = 0` and `A * U₀ = 0`, then for every protected input `x = U₀ c`,
`W x + fl(s B (A x)) = W x` identically (zero capability dissipation). -/
theorem unfolded_bank_exact_conservation {dOut dIn r k0 : ℕ}
    (W : Matrix (Fin dOut) (Fin dIn) ℝ)
    (B : Matrix (Fin dOut) (Fin r) ℝ) (A : Matrix (Fin r) (Fin dIn) ℝ)
    (U0 : Matrix (Fin dIn) (Fin k0) ℝ) (s : ℝ)
    (fl : (Fin dOut → ℝ) → (Fin dOut → ℝ)) (hfl0 : fl 0 = 0)
    (hnull : A * U0 = 0) (c : Fin k0 → ℝ) :
    let x := U0.mulVec c
    W.mulVec x + fl (s • B.mulVec (A.mulVec x)) = W.mulVec x := by
  intro x
  have hAx : A.mulVec x = 0 := by
    dsimp only [x]
    rw [Matrix.mulVec_mulVec, hnull, Matrix.zero_mulVec]
  rw [hAx, Matrix.mulVec_zero, smul_zero, hfl0, add_zero]

/-- **Theorem 3C-ii (Precision-Decoupling Corollary Under Nonzero Numerical Residual):**
If `fl` has relative error `≤ (εp / 2) ‖z‖₂`, `‖B v‖₂ ≤ normB ‖v‖₂`, and
`‖(A U₀) c‖₂ ≤ δ_num ‖c‖₂`, then for every `x = U₀ c`:
`‖y_unfolded(x) - W x‖₂ ≤ (1 + εp / 2) |s| normB δ_num ‖c‖₂`,
independent of `W` and `τ_p`. -/
theorem unfolded_bank_precision_decoupling {dOut dIn r k0 : ℕ}
    (W : Matrix (Fin dOut) (Fin dIn) ℝ)
    (B : Matrix (Fin dOut) (Fin r) ℝ) (A : Matrix (Fin r) (Fin dIn) ℝ)
    (U0 : Matrix (Fin dIn) (Fin k0) ℝ) (s : ℝ)
    (fl : (Fin dOut → ℝ) → (Fin dOut → ℝ))
    {εp normB δnum : ℝ} (hε : 0 ≤ εp) (hB_nn : 0 ≤ normB)
    (hfl : ∀ z, vecNorm (fl z - z) ≤ (εp / 2) * vecNorm z)
    (hB : ∀ v, vecNorm (B.mulVec v) ≤ normB * vecNorm v)
    (hres : ∀ c, vecNorm ((A * U0).mulVec c) ≤ δnum * vecNorm c)
    (c : Fin k0 → ℝ) :
    let x := U0.mulVec c
    vecNorm ((W.mulVec x + fl (s • B.mulVec (A.mulVec x))) - W.mulVec x) ≤
      (1 + εp / 2) * |s| * normB * δnum * vecNorm c := by
  intro x
  set z := s • B.mulVec (A.mulVec x)
  have hcancel : (W.mulVec x + fl z) - W.mulVec x = fl z := add_sub_cancel_left _ _
  rw [hcancel]
  have hdecomp : fl z = (fl z - z) + z := (sub_add_cancel (fl z) z).symm
  have htri : vecNorm (fl z) ≤ (1 + εp / 2) * vecNorm z := by
    calc
      vecNorm (fl z) = vecNorm ((fl z - z) + z) := by rw [← hdecomp]
      _ ≤ vecNorm (fl z - z) + vecNorm z := vecNorm_add_le (fl z - z) z
      _ ≤ (εp / 2) * vecNorm z + vecNorm z := by linarith [hfl z]
      _ = (1 + εp / 2) * vecNorm z := by ring
  have hz_bound : vecNorm z ≤ |s| * normB * δnum * vecNorm c := by
    dsimp only [z, x]
    have hAU : A.mulVec (U0.mulVec c) = (A * U0).mulVec c := Matrix.mulVec_mulVec c A U0
    rw [vecNorm_smul, hAU]
    have h1 := hB ((A * U0).mulVec c)
    have h2 := hres c
    have h3 : vecNorm (B.mulVec ((A * U0).mulVec c)) ≤ normB * (δnum * vecNorm c) :=
      le_trans h1 (mul_le_mul_of_nonneg_left h2 hB_nn)
    have h4 : |s| * vecNorm (B.mulVec ((A * U0).mulVec c)) ≤
        |s| * (normB * (δnum * vecNorm c)) :=
      mul_le_mul_of_nonneg_left h3 (abs_nonneg s)
    calc
      |s| * vecNorm (B.mulVec ((A * U0).mulVec c))
          ≤ |s| * (normB * (δnum * vecNorm c)) := h4
      _ = |s| * normB * δnum * vecNorm c := by ring
  have h1ε_nn : 0 ≤ 1 + εp / 2 := by linarith
  have hfinal := le_trans htri (mul_le_mul_of_nonneg_left hz_bound h1ε_nn)
  calc
    vecNorm (fl z) ≤ (1 + εp / 2) * (|s| * normB * δnum * vecNorm c) := hfinal
    _ = (1 + εp / 2) * |s| * normB * δnum * vecNorm c := by ring

/-! ### Non-Vacuity Witness (`bf16` Qwen-Scale Parameters: `u = 2⁻¹²`, `|ΔW| = 2⁻¹⁶`, `κ = 16`) -/

/-- Concrete `bf16` witness: `u = 2⁻¹²`, `|ΔW| = 2⁻¹⁶` (`κ = 16 > 2`),
`U₀ = [1/√2, 1/√2]ᵀ` (`ℓ_min = 1/2`), `A = [1/√2, -1/√2]` (`A U₀ = 0`).
Proves that RTN erases the entire update, SR injects exact `7.5 ‖ΔW‖_F²` onto `U₀`, and the
unfolded bank achieves exact `0` dissipation. -/
theorem theorem3_witness :
    let u0 : ℝ := (2 : ℝ) ^ (-12 : ℤ)
    let δ0 : ℝ := (2 : ℝ) ^ (-16 : ℤ)
    let ΔW : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun _ j => if j = 0 then δ0 else -δ0
    let u : Fin 2 → Fin 2 → ℝ := fun _ _ => u0
    let U0 : Matrix (Fin 2) (Fin 1) ℝ := Matrix.of fun _ _ => 1 / Real.sqrt 2
    let A : Matrix (Fin 1) (Fin 2) ℝ :=
      Matrix.of fun _ j => if j = 0 then 1 / Real.sqrt 2 else -(1 / Real.sqrt 2)
    let B : Matrix (Fin 2) (Fin 1) ℝ := Matrix.of fun _ _ => Real.sqrt 2 * δ0
    0 < frobNormSq ΔW ∧
      ΔW = B * A ∧
      A * U0 = 0 ∧
      ΔW * U0 = 0 ∧
      expectedSqErr δ0 u0 0 = δ0 ^ 2 ∧
      (∑ ω : CoinSpace 2 2,
          prodProb (srProb ΔW u) ω * frobNormSq (quantizedUpdate ΔW u ω * U0)) =
        (15 / 2 : ℝ) * frobNormSq ΔW ∧
      (∀ (W : Matrix (Fin 2) (Fin 2) ℝ) (c : Fin 1 → ℝ),
        W.mulVec (U0.mulVec c) + (B.mulVec (A.mulVec (U0.mulVec c))) =
          W.mulVec (U0.mulVec c)) := by
  intro u0 δ0 ΔW u U0 A B
  have hsq2_pos : (0 : ℝ) < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hsq2_ne : Real.sqrt 2 ≠ 0 := ne_of_gt hsq2_pos
  have hsq2_sq : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hδ_pos : 0 < δ0 := by dsimp only [δ0]; positivity
  have hu_pos : 0 < u0 := by dsimp only [u0]; positivity
  have hu_eq : u0 = 16 * δ0 := by
    dsimp only [u0, δ0]
    norm_num
  have hBA : ΔW = B * A := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [ΔW, B, A, Matrix.mul_apply] <;> field_simp [hsq2_ne]
  have hAU0 : A * U0 = 0 := by
    ext i k
    fin_cases i; fin_cases k
    simp [A, U0, Matrix.mul_apply]
  have hΔU0 : ΔW * U0 = 0 := by
    rw [hBA, Matrix.mul_assoc, hAU0, Matrix.mul_zero]
  have hfrob : frobNormSq ΔW = 4 * δ0 ^ 2 := by
    unfold frobNormSq
    simp [ΔW]
    ring
  have hfrob_pos : 0 < frobNormSq ΔW := by rw [hfrob]; positivity
  have hbound : ∀ i j, |ΔW i j| ≤ u i j := fun i j => by
    fin_cases j <;> simp [ΔW, u, abs_of_pos hδ_pos] <;> linarith
  have hsr :
      (∑ ω : CoinSpace 2 2,
          prodProb (srProb ΔW u) ω * frobNormSq (quantizedUpdate ΔW u ω * U0)) =
        (15 / 2 : ℝ) * frobNormSq ΔW := by
    rw [sr_expected_nullspace_leak_exact ΔW u U0 (fun _ _ => hu_pos) hbound hΔU0, hfrob]
    have hrow : ∀ j : Fin 2, ∑ k : Fin 1, (U0 j k) ^ 2 = (1 / 2 : ℝ) := by
      intro j
      simp [U0, hsq2_sq]
    simp_rw [hrow]
    have habs : ∀ i j : Fin 2, |ΔW i j| = δ0 := by
      intro i j
      fin_cases j <;> simp [ΔW, abs_of_pos hδ_pos]
    simp_rw [habs]
    simp only [u, hu_eq, Fin.sum_univ_two]
    ring
  refine ⟨hfrob_pos, hBA, hAU0, hΔU0, (rtn_erasure δ0 u0).1, hsr, ?_⟩
  intro W c
  have h := unfolded_bank_exact_conservation W B A U0 1 id rfl hAU0 c
  simpa using h

/-! ### Part B-vi: Quantitative Finite-Precision Block-Correlated Lower Bound (Dyadic-Safe) -/

/-- **Theorem 3B-vi (Block-Correlated Finite-Precision Null-Space Lower Bound):**
Let input coordinates be partitioned into `m` independent blocks of size `B` (`Fin m × Fin B`).
Allow **arbitrary joint correlation within each block `b`**, assuming only inter-block
uncorrelatedness (`b1 ≠ b2`) and a per-block spectral floor
`λ_b ‖v‖₂² ≤ ‖vᵀ U_{0,b}‖₂²` (which holds strictly over finite-precision dyadic hardware
matrices `U₀` whenever `rank(U_{0,b}) = B`, i.e., `B ≤ k₀`).
Then expected squared Frobenius null-space leakage is bounded below strictly by the sum of
per-coordinate marginal second moments weighted by `λ_b`, invariant to within-block
correlation. -/
theorem block_correlated_nullspace_leak_lower_bound {Ω : Type} [Fintype Ω] {dOut m B k0 : ℕ}
    (p : Ω → ℝ) (hp : ∀ ω : Ω, 0 ≤ p ω)
    (E : Ω → Fin dOut → (Fin m × Fin B) → ℝ)
    (U0 : (Fin m × Fin B) → Fin k0 → ℝ)
    (lamB : Fin m → ℝ)
    (hinter : ∀ (i : Fin dOut) (b1 b2 : Fin m), b1 ≠ b2 → ∀ (c1 c2 : Fin B),
      ∑ ω : Ω, p ω * (E ω i (b1, c1) * E ω i (b2, c2)) = 0)
    (hspec : ∀ (b : Fin m) (v : Fin B → ℝ),
      lamB b * (∑ c : Fin B, (v c) ^ 2) ≤ ∑ k : Fin k0, (∑ c : Fin B, v c * U0 (b, c) k) ^ 2) :
    ∑ i : Fin dOut, ∑ b : Fin m,
        lamB b * (∑ c : Fin B, ∑ ω : Ω, p ω * (E ω i (b, c)) ^ 2) ≤
      ∑ ω : Ω, p ω *
        (∑ i : Fin dOut, ∑ k : Fin k0,
          (∑ b : Fin m, ∑ c : Fin B, E ω i (b, c) * U0 (b, c) k) ^ 2) := by
  -- Step 1: Expand cross-block squares and eliminate all `b1 ≠ b2` terms via `hinter`
  have hdiag :
      ∑ ω : Ω, p ω *
          (∑ i : Fin dOut, ∑ k : Fin k0,
            (∑ b : Fin m, ∑ c : Fin B, E ω i (b, c) * U0 (b, c) k) ^ 2) =
        ∑ i : Fin dOut, ∑ b : Fin m, ∑ ω : Ω, p ω *
          (∑ k : Fin k0, (∑ c : Fin B, E ω i (b, c) * U0 (b, c) k) ^ 2) := by
    have hexp : ∀ (ω : Ω) (i : Fin dOut) (k : Fin k0),
        (∑ b : Fin m, ∑ c : Fin B, E ω i (b, c) * U0 (b, c) k) ^ 2 =
          ∑ b1 : Fin m, ∑ b2 : Fin m,
            (∑ c1 : Fin B, E ω i (b1, c1) * U0 (b1, c1) k) *
            (∑ c2 : Fin B, E ω i (b2, c2) * U0 (b2, c2) k) := by
      intro ω i k
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun b1 _ => Finset.mul_sum _ _ _)
    simp_rw [hexp]
    calc
      ∑ ω : Ω, p ω *
          ∑ i : Fin dOut, ∑ k : Fin k0, ∑ b1 : Fin m, ∑ b2 : Fin m,
            (∑ c1 : Fin B, E ω i (b1, c1) * U0 (b1, c1) k) *
            (∑ c2 : Fin B, E ω i (b2, c2) * U0 (b2, c2) k)
          = ∑ i : Fin dOut, ∑ k : Fin k0, ∑ b1 : Fin m, ∑ b2 : Fin m,
              ∑ ω : Ω, p ω *
                ((∑ c1 : Fin B, E ω i (b1, c1) * U0 (b1, c1) k) *
                 (∑ c2 : Fin B, E ω i (b2, c2) * U0 (b2, c2) k)) := by
            simp_rw [Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl (fun i _ => ?_)
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl (fun k _ => ?_)
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl (fun b1 _ => ?_)
            rw [Finset.sum_comm]
      _ = ∑ i : Fin dOut, ∑ k : Fin k0, ∑ b1 : Fin m,
            ∑ ω : Ω, p ω * ((∑ c1 : Fin B, E ω i (b1, c1) * U0 (b1, c1) k) ^ 2) := by
            refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun k _ =>
              Finset.sum_congr rfl (fun b1 _ => ?_)))
            rw [Finset.sum_eq_single b1]
            · refine Finset.sum_congr rfl (fun ω _ => by rw [sq])
            · intro b2 _ hb2
              have hzero :
                  ∑ ω : Ω, p ω *
                      ((∑ c1 : Fin B, E ω i (b1, c1) * U0 (b1, c1) k) *
                       (∑ c2 : Fin B, E ω i (b2, c2) * U0 (b2, c2) k)) =
                    ∑ c1 : Fin B, ∑ c2 : Fin B,
                      (∑ ω : Ω, p ω * (E ω i (b1, c1) * E ω i (b2, c2))) *
                      (U0 (b1, c1) k * U0 (b2, c2) k) := by
                have hinner : ∀ ω : Ω,
                    p ω * ((∑ c1 : Fin B, E ω i (b1, c1) * U0 (b1, c1) k) *
                           (∑ c2 : Fin B, E ω i (b2, c2) * U0 (b2, c2) k)) =
                      ∑ c1 : Fin B, ∑ c2 : Fin B,
                        (p ω * (E ω i (b1, c1) * E ω i (b2, c2))) *
                        (U0 (b1, c1) k * U0 (b2, c2) k) := by
                  intro ω
                  rw [Finset.sum_mul, Finset.mul_sum]
                  refine Finset.sum_congr rfl (fun c1 _ => ?_)
                  rw [Finset.mul_sum, Finset.mul_sum]
                  refine Finset.sum_congr rfl (fun c2 _ => by ring)
                simp_rw [hinner]
                rw [Finset.sum_comm]
                refine Finset.sum_congr rfl (fun c1 _ => ?_)
                rw [Finset.sum_comm]
                refine Finset.sum_congr rfl (fun c2 _ => ?_)
                rw [Finset.sum_mul]
              rw [hzero]
              refine Finset.sum_eq_zero (fun c1 _ => Finset.sum_eq_zero (fun c2 _ => ?_))
              rw [hinter i b1 b2 hb2.symm c1 c2, zero_mul]
            · intro hmem; exact absurd (Finset.mem_univ b1) hmem
      _ = ∑ i : Fin dOut, ∑ b : Fin m, ∑ ω : Ω, p ω *
            (∑ k : Fin k0, (∑ c : Fin B, E ω i (b, c) * U0 (b, c) k) ^ 2) := by
            refine Finset.sum_congr rfl (fun i _ => ?_)
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl (fun b _ => ?_)
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl (fun ω _ => by rw [Finset.mul_sum])
  -- Step 2: Apply the pointwise per-block spectral floor `hspec` inside every outcome `ω`
  rw [hdiag]
  refine Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun b _ => ?_))
  have hrewrite :
      lamB b * (∑ c : Fin B, ∑ ω : Ω, p ω * (E ω i (b, c)) ^ 2) =
        ∑ ω : Ω, p ω * (lamB b * (∑ c : Fin B, (E ω i (b, c)) ^ 2)) := by
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun ω _ => ?_)
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun c _ => by ring)
  rw [hrewrite]
  refine Finset.sum_le_sum (fun ω _ => ?_)
  exact mul_le_mul_of_nonneg_left (hspec b (fun c => E ω i (b, c))) (hp ω)

/-- **Corollary 3B-vi-a (Block-Correlated Unbiased SR Lower Bound):**
Whenever every coordinate marginal has unbiased local-cell variance
`E[E_{i,(b,c)}²] = |ΔW_{i,(b,c)}| (u_{i,(b,c)} - |ΔW_{i,(b,c)}|)`, arbitrary within-block
correlation still incurs expected null-space leakage
`≥ ∑ i b, λ_b ∑ c, |ΔW_{i,(b,c)}| (u_{i,(b,c)} - |ΔW_{i,(b,c)}|)`. -/
theorem block_correlated_sr_lower_bound {Ω : Type} [Fintype Ω] {dOut m B k0 : ℕ}
    (p : Ω → ℝ) (hp : ∀ ω : Ω, 0 ≤ p ω)
    (ΔW : Fin dOut → (Fin m × Fin B) → ℝ)
    (u : Fin dOut → (Fin m × Fin B) → ℝ)
    (E : Ω → Fin dOut → (Fin m × Fin B) → ℝ)
    (U0 : (Fin m × Fin B) → Fin k0 → ℝ)
    (lamB : Fin m → ℝ)
    (hinter : ∀ (i : Fin dOut) (b1 b2 : Fin m), b1 ≠ b2 → ∀ (c1 c2 : Fin B),
      ∑ ω : Ω, p ω * (E ω i (b1, c1) * E ω i (b2, c2)) = 0)
    (hspec : ∀ (b : Fin m) (v : Fin B → ℝ),
      lamB b * (∑ c : Fin B, (v c) ^ 2) ≤ ∑ k : Fin k0, (∑ c : Fin B, v c * U0 (b, c) k) ^ 2)
    (hvar : ∀ (i : Fin dOut) (b : Fin m) (c : Fin B),
      ∑ ω : Ω, p ω * (E ω i (b, c)) ^ 2 =
        |ΔW i (b, c)| * (u i (b, c) - |ΔW i (b, c)|)) :
    ∑ i : Fin dOut, ∑ b : Fin m,
        lamB b * (∑ c : Fin B, |ΔW i (b, c)| * (u i (b, c) - |ΔW i (b, c)|)) ≤
      ∑ ω : Ω, p ω *
        (∑ i : Fin dOut, ∑ k : Fin k0,
          (∑ b : Fin m, ∑ c : Fin B, E ω i (b, c) * U0 (b, c) k) ^ 2) := by
  have hbase := block_correlated_nullspace_leak_lower_bound p hp E U0 lamB hinter hspec
  simpa [hvar] using hbase

/-- **Concrete Dyadic Hardware Witness (`B = 2, k₀ = 2`, exact dyadic `U₀ = (1/2) I₂`):**
Proves that unlike irrationality-based theorems, Theorem 3B-vi is strictly non-vacuous on
finite-precision dyadic floating-point subspaces (`U₀` entries in `ℤ[1/2]`): any correlated
unbiased quantizer on a `B = 2` block with `u = 2⁻¹²`, `|ΔW| = 2⁻¹⁶` incurs strictly positive
leakage `≥ (1/4) · 2 · |ΔW|(u - |ΔW|) = (15/2) · 2⁻³² > 0`. -/
theorem block_correlated_dyadic_witness {Ω : Type} [Fintype Ω]
    (p : Ω → ℝ) (hp : ∀ ω : Ω, 0 ≤ p ω)
    (E : Ω → Fin 1 → (Fin 1 × Fin 2) → ℝ)
    (hvar : ∀ (c : Fin 2),
      ∑ ω : Ω, p ω * (E ω 0 (0, c)) ^ 2 =
        ((2 : ℝ) ^ (-16 : ℤ)) * ((2 : ℝ) ^ (-12 : ℤ) - (2 : ℝ) ^ (-16 : ℤ))) :
    let U0 : (Fin 1 × Fin 2) → Fin 2 → ℝ := fun idx k => if idx.2 = k then (1 / 2 : ℝ) else 0
    (0 : ℝ) < (15 / 2 : ℝ) * ((2 : ℝ) ^ (-32 : ℤ)) ∧
      (15 / 2 : ℝ) * ((2 : ℝ) ^ (-32 : ℤ)) ≤
        ∑ ω : Ω, p ω *
          (∑ i : Fin 1, ∑ k : Fin 2,
            (∑ b : Fin 1, ∑ c : Fin 2, E ω i (b, c) * U0 (b, c) k) ^ 2) := by
  intro U0
  have hpos : (0 : ℝ) < (15 / 2 : ℝ) * ((2 : ℝ) ^ (-32 : ℤ)) := by positivity
  refine ⟨hpos, ?_⟩
  let lamB : Fin 1 → ℝ := fun _ => (1 / 4 : ℝ)
  have hinter : ∀ (i : Fin 1) (b1 b2 : Fin 1), b1 ≠ b2 → ∀ (c1 c2 : Fin 2),
      ∑ ω : Ω, p ω * (E ω i (b1, c1) * E ω i (b2, c2)) = 0 := by
    intro i b1 b2 hne
    exact absurd (Subsingleton.elim b1 b2) hne
  have hspec : ∀ (b : Fin 1) (v : Fin 2 → ℝ),
      lamB b * (∑ c : Fin 2, (v c) ^ 2) ≤ ∑ k : Fin 2, (∑ c : Fin 2, v c * U0 (b, c) k) ^ 2 := by
    intro b v
    simp only [lamB, U0, Fin.sum_univ_two]
    norm_num
    nlinarith
  have hlb := block_correlated_nullspace_leak_lower_bound p hp E U0 lamB hinter hspec
  have hlhs :
      ∑ i : Fin 1, ∑ b : Fin 1,
          lamB b * (∑ c : Fin 2, ∑ ω : Ω, p ω * (E ω i (b, c)) ^ 2) =
        (15 / 2 : ℝ) * ((2 : ℝ) ^ (-32 : ℤ)) := by
    simp only [Fin.sum_univ_one, Fin.sum_univ_two, lamB, hvar]
    norm_num
  linarith

/-- **Orthonormal Multi-Block Dyadic Witness (`m = 2, B = 2, k₀ = 2`):**
Upgrades `block_correlated_dyadic_witness` with a column-orthonormal dyadic matrix
`U₀ ∈ {±1/2}^{4×2}` (`U₀ᵀ U₀ = I₂` exactly, Hadamard blocks `[[1/2, 1/2], [1/2, -1/2]]` on both
`b = 0` and `b = 1` so `U_{0,b} U_{0,b}ᵀ = (1/2) I₂` and `λ_b = 1/2 > 0` on both blocks) and
`m = 2` blocks so `hinter` (`b1 ≠ b2`) is non-vacuous. Simultaneously proves:
(1) exact column orthonormality `U₀ᵀ U₀ = I₂`;
(2) exact per-block spectral floor `λ_b = 1/2 > 0` for both blocks `b ∈ {0, 1}`;
(3) constructive non-vacuity via an explicit unbiased, nontrivially within-block-correlated
    (`Cov(E_{b,0}, E_{b,1}) ≠ 0`), inter-block-uncorrelated quantizer on `Bool × Bool` with
    exact null-space update `ΔW U₀ = 0`; and
(4) strict universal lower bound `≥ 30 · 2⁻³² > 0` for every inter-block-uncorrelated quantizer
    with local-cell SR variance (`u = 2⁻¹²`, `|ΔW| = 2⁻¹⁶`). -/
theorem block_correlated_orthonormal_dyadic_witness {Ω : Type} [Fintype Ω]
    (p : Ω → ℝ) (hp : ∀ ω : Ω, 0 ≤ p ω)
    (E : Ω → Fin 1 → (Fin 2 × Fin 2) → ℝ)
    (hinter : ∀ (b1 b2 : Fin 2), b1 ≠ b2 → ∀ (c1 c2 : Fin 2),
      ∑ ω : Ω, p ω * (E ω 0 (b1, c1) * E ω 0 (b2, c2)) = 0)
    (hvar : ∀ (b : Fin 2) (c : Fin 2),
      ∑ ω : Ω, p ω * (E ω 0 (b, c)) ^ 2 =
        ((2 : ℝ) ^ (-16 : ℤ)) * ((2 : ℝ) ^ (-12 : ℤ) - (2 : ℝ) ^ (-16 : ℤ))) :
    let U0 : (Fin 2 × Fin 2) → Fin 2 → ℝ :=
      fun idx k => if idx.2 = 1 ∧ k = 1 then -(1 / 2 : ℝ) else (1 / 2 : ℝ)
    (∀ k1 k2 : Fin 2,
      ∑ b : Fin 2, ∑ c : Fin 2, U0 (b, c) k1 * U0 (b, c) k2 =
        if k1 = k2 then (1 : ℝ) else 0) ∧
    (∀ (b : Fin 2) (v : Fin 2 → ℝ),
      (1 / 2 : ℝ) * (∑ c : Fin 2, (v c) ^ 2) ≤
        ∑ k : Fin 2, (∑ c : Fin 2, v c * U0 (b, c) k) ^ 2) ∧
    (∃ (pw : Bool × Bool → ℝ) (Ew : Bool × Bool → Fin 1 → (Fin 2 × Fin 2) → ℝ)
       (ΔWw : (Fin 2 × Fin 2) → ℝ),
      (∀ ω, 0 ≤ pw ω) ∧
      (∑ ω, pw ω = 1) ∧
      (∀ k, ∑ b : Fin 2, ∑ c : Fin 2, ΔWw (b, c) * U0 (b, c) k = 0) ∧
      (∀ b c, ∑ ω, pw ω * Ew ω 0 (b, c) = 0) ∧
      (∀ b1 b2 : Fin 2, b1 ≠ b2 → ∀ c1 c2 : Fin 2,
        ∑ ω, pw ω * (Ew ω 0 (b1, c1) * Ew ω 0 (b2, c2)) = 0) ∧
      (∀ b c, ∑ ω, pw ω * (Ew ω 0 (b, c)) ^ 2 =
        ((2 : ℝ) ^ (-16 : ℤ)) * ((2 : ℝ) ^ (-12 : ℤ) - (2 : ℝ) ^ (-16 : ℤ))) ∧
      (∀ b : Fin 2, ∑ ω, pw ω * (Ew ω 0 (b, 0) * Ew ω 0 (b, 1)) ≠ 0)) ∧
    (0 : ℝ) < (30 : ℝ) * ((2 : ℝ) ^ (-32 : ℤ)) ∧
    (30 : ℝ) * ((2 : ℝ) ^ (-32 : ℤ)) ≤
      ∑ ω : Ω, p ω *
        (∑ i : Fin 1, ∑ k : Fin 2,
          (∑ b : Fin 2, ∑ c : Fin 2, E ω i (b, c) * U0 (b, c) k) ^ 2) := by
  intro U0
  have hU0_orth : ∀ k1 k2 : Fin 2,
      ∑ b : Fin 2, ∑ c : Fin 2, U0 (b, c) k1 * U0 (b, c) k2 =
        if k1 = k2 then (1 : ℝ) else 0 := by
    intro k1 k2
    fin_cases k1 <;> fin_cases k2 <;> simp [U0, Fin.sum_univ_two]
    norm_num
  have hspec : ∀ (b : Fin 2) (v : Fin 2 → ℝ),
      (1 / 2 : ℝ) * (∑ c : Fin 2, (v c) ^ 2) ≤
        ∑ k : Fin 2, (∑ c : Fin 2, v c * U0 (b, c) k) ^ 2 := by
    intro b v
    have heq :
        ∑ k : Fin 2, (∑ c : Fin 2, v c * U0 (b, c) k) ^ 2 =
          (1 / 2 : ℝ) * (∑ c : Fin 2, (v c) ^ 2) := by
      simp [U0, Fin.sum_univ_two]
      ring
    linarith
  have hnonvac :
      ∃ (pw : Bool × Bool → ℝ) (Ew : Bool × Bool → Fin 1 → (Fin 2 × Fin 2) → ℝ)
        (ΔWw : (Fin 2 × Fin 2) → ℝ),
        (∀ ω, 0 ≤ pw ω) ∧
        (∑ ω, pw ω = 1) ∧
        (∀ k, ∑ b : Fin 2, ∑ c : Fin 2, ΔWw (b, c) * U0 (b, c) k = 0) ∧
        (∀ b c, ∑ ω, pw ω * Ew ω 0 (b, c) = 0) ∧
        (∀ b1 b2 : Fin 2, b1 ≠ b2 → ∀ c1 c2 : Fin 2,
          ∑ ω, pw ω * (Ew ω 0 (b1, c1) * Ew ω 0 (b2, c2)) = 0) ∧
        (∀ b c, ∑ ω, pw ω * (Ew ω 0 (b, c)) ^ 2 =
          ((2 : ℝ) ^ (-16 : ℤ)) * ((2 : ℝ) ^ (-12 : ℤ) - (2 : ℝ) ^ (-16 : ℤ))) ∧
        (∀ b : Fin 2, ∑ ω, pw ω * (Ew ω 0 (b, 0) * Ew ω 0 (b, 1)) ≠ 0) := by
    let δ : ℝ := (2 : ℝ) ^ (-16 : ℤ)
    let u0 : ℝ := (2 : ℝ) ^ (-12 : ℤ)
    let pw : Bool × Bool → ℝ := fun ω =>
      (if ω.1 then (1 / 16 : ℝ) else (15 / 16 : ℝ)) *
      (if ω.2 then (1 / 16 : ℝ) else (15 / 16 : ℝ))
    let ΔWw : (Fin 2 × Fin 2) → ℝ := fun idx => if idx.1 = idx.2 then δ else -δ
    let Ew : Bool × Bool → Fin 1 → (Fin 2 × Fin 2) → ℝ := fun ω _ idx =>
      (if idx.1 = idx.2 then (1 : ℝ) else -1) *
      ((if (if idx.1 = 0 then ω.1 else ω.2) then u0 else 0) - δ)
    refine ⟨pw, Ew, ΔWw, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro ω
      rcases ω with ⟨_ | _, _ | _⟩ <;> norm_num [pw]
    · simp [pw, Fintype.sum_prod_type]
      norm_num
    · intro k
      fin_cases k <;> simp [ΔWw, U0, Fin.sum_univ_two]
    · intro b c
      fin_cases b <;> fin_cases c <;> simp [pw, Ew, δ, u0, Fintype.sum_prod_type] <;> norm_num
    · intro b1 b2 hne c1 c2
      fin_cases b1 <;> fin_cases b2
      · exact absurd rfl hne
      · fin_cases c1 <;> fin_cases c2 <;> simp [pw, Ew, δ, u0, Fintype.sum_prod_type] <;> norm_num
      · fin_cases c1 <;> fin_cases c2 <;> simp [pw, Ew, δ, u0, Fintype.sum_prod_type] <;> norm_num
      · exact absurd rfl hne
    · intro b c
      fin_cases b <;> fin_cases c <;> simp [pw, Ew, δ, u0, Fintype.sum_prod_type] <;> norm_num
    · intro b
      fin_cases b <;> simp [pw, Ew, δ, u0, Fintype.sum_prod_type] <;> norm_num
  have hpos : (0 : ℝ) < (30 : ℝ) * ((2 : ℝ) ^ (-32 : ℤ)) := by positivity
  let lamB : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
  have hinter' : ∀ (i : Fin 1) (b1 b2 : Fin 2), b1 ≠ b2 → ∀ (c1 c2 : Fin 2),
      ∑ ω : Ω, p ω * (E ω i (b1, c1) * E ω i (b2, c2)) = 0 := by
    intro i b1 b2 hne c1 c2
    fin_cases i
    exact hinter b1 b2 hne c1 c2
  have hlb := block_correlated_nullspace_leak_lower_bound p hp E U0 lamB hinter' hspec
  have hlhs :
      ∑ i : Fin 1, ∑ b : Fin 2,
          lamB b * (∑ c : Fin 2, ∑ ω : Ω, p ω * (E ω i (b, c)) ^ 2) =
        (30 : ℝ) * ((2 : ℝ) ^ (-32 : ℤ)) := by
    simp only [Fin.sum_univ_one, Fin.sum_univ_two, lamB, hvar]
    norm_num
  refine ⟨hU0_orth, hspec, hnonvac, hpos, ?_⟩
  linarith

end PrecisionTrap.Theorem3

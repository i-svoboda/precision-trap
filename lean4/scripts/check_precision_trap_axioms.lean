import PrecisionTrap.Theorem3_PrecisionDissipation
import PrecisionTrap.Sanity

-- Theorem 1(a-c) & Theorem 2: Finite-Precision Quantization-Dissipation, Product-Space SR,
-- Dyadic-Safe Block-Correlated Lower Bound & Unfolded Residual Conservation (34 declarations)
#print axioms PrecisionTrap.Theorem3.sgn_mul_self
#print axioms PrecisionTrap.Theorem3.sgn_mul_eq_abs
#print axioms PrecisionTrap.Theorem3.quantizer_pareto_identity
#print axioms PrecisionTrap.Theorem3.quantizer_pareto_retention
#print axioms PrecisionTrap.Theorem3.sub_half_ulp_nogo
#print axioms PrecisionTrap.Theorem3.rtn_erasure
#print axioms PrecisionTrap.Theorem3.sr_error_identity
#print axioms PrecisionTrap.Theorem3.frobNormSq_nonneg
#print axioms PrecisionTrap.Theorem3.sum_bernWeight
#print axioms PrecisionTrap.Theorem3.prodProb_nonneg
#print axioms PrecisionTrap.Theorem3.prodProb_sum_eq_one
#print axioms PrecisionTrap.Theorem3.expect_single_coord
#print axioms PrecisionTrap.Theorem3.expect_pair_distinct_coords
#print axioms PrecisionTrap.Theorem3.sr_single_mean_zero
#print axioms PrecisionTrap.Theorem3.sr_single_var_eq
#print axioms PrecisionTrap.Theorem3.nullspace_leak_eq_noise_leak
#print axioms PrecisionTrap.Theorem3.sr_expected_nullspace_leak_exact
#print axioms PrecisionTrap.Theorem3.sr_nullspace_leak_amplification
#print axioms PrecisionTrap.Theorem3.correlated_nullspace_leak_eq_trace
#print axioms PrecisionTrap.Theorem3.correlated_rounding_rational_zero_leak_witness
#print axioms PrecisionTrap.Theorem3.generic_subspace_correlated_lattice_impossibility
#print axioms PrecisionTrap.Theorem3.nat_sq_eq_two_mul_sq_zero
#print axioms PrecisionTrap.Theorem3.irrational_subspace_impossibility_witness
#print axioms PrecisionTrap.Theorem3.vecNormSq_nonneg
#print axioms PrecisionTrap.Theorem3.vecNorm_nonneg
#print axioms PrecisionTrap.Theorem3.vecNorm_smul
#print axioms PrecisionTrap.Theorem3.vecNorm_add_le
#print axioms PrecisionTrap.Theorem3.unfolded_bank_exact_conservation
#print axioms PrecisionTrap.Theorem3.unfolded_bank_precision_decoupling
#print axioms PrecisionTrap.Theorem3.theorem3_witness
#print axioms PrecisionTrap.Theorem3.block_correlated_nullspace_leak_lower_bound
#print axioms PrecisionTrap.Theorem3.block_correlated_sr_lower_bound
#print axioms PrecisionTrap.Theorem3.block_correlated_dyadic_witness
#print axioms PrecisionTrap.Theorem3.block_correlated_orthonormal_dyadic_witness

-- Boundary-Failure Sanity Control for Theorem 1(a) (1 declaration)
#print axioms PrecisionTrap.Sanity.sanity_thm3_above_half_ulp_beats_delta_sq

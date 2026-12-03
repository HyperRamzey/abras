/-
  Exact-arithmetic energy model of `ScatteringFdn::tick`
  (`crates/abras-core/src/room.rs`, the paraunitary scattering mixer).

  Per line `i` the Rust step writes

      lines[i] = input[i] + Σ_j U[i][j] * y[j],

  where the 8×8 matrix `U` comes from `paraunitary_matrix()` and satisfies
  `Uᵀ U = I`, and `y[i]` is the delay-line output after the per-line gain
  `g_line[i]`, which has modulus at most one for every finite-T60 setting and
  is exactly one for the lossless prototype (`rt60 = ∞`).

  This file proves the exact energy statements behind the FDN's stability
  claim, over `ℝ`:

  * the paraunitary mix preserves the feedback energy exactly;
  * the per-line gain stage cannot increase it;
  * consequently one full feedback step cannot increase it.

  The additive `input` term only injects source energy and is intentionally
  not part of the feedback-energy bound.  The `f64` rounding of the Rust code
  is the subject of the separate arithmetic lane; everything here is exact.
-/

import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.LinearAlgebra.Matrix.Defs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open BigOperators

namespace abras_verified_core_verify

/-- The paraunitary scattering mix preserves the Euclidean energy.  `hU` is the
column form of `Uᵀ U = I` exactly as produced by the Hadamard/Householder
construction in `ScatteringFdn::paraunitary_matrix`. -/
theorem fdn_matvec_energy (U : Matrix (Fin 8) (Fin 8) ℝ) (y : Fin 8 → ℝ)
    (hU : ∀ i j, ∑ k, U k i * U k j = if i = j then 1 else 0) :
    ∑ i, (∑ j, U i j * y j) ^ 2 = ∑ j, (y j) ^ 2 := by
  have hsq : ∀ i : Fin 8,
      (∑ j, U i j * y j) ^ 2
        = ∑ j, ∑ k, (U i j * U i k) * (y j * y k) := by
    intro i
    calc
      (∑ j, U i j * y j) ^ 2
          = (∑ j, U i j * y j) * (∑ k, U i k * y k) := by rw [sq]
      _ = ∑ j, (U i j * y j) * (∑ k, U i k * y k) := by rw [Finset.sum_mul]
      _ = ∑ j, ∑ k, (U i j * y j) * (U i k * y k) := by
            refine Finset.sum_congr rfl ?_
            intro j _
            rw [Finset.mul_sum]
      _ = ∑ j, ∑ k, (U i j * U i k) * (y j * y k) := by
            refine Finset.sum_congr rfl ?_
            intro j _
            refine Finset.sum_congr rfl ?_
            intro k _
            ring
  calc
    ∑ i, (∑ j, U i j * y j) ^ 2
        = ∑ i, ∑ j, ∑ k, (U i j * U i k) * (y j * y k) :=
          Finset.sum_congr rfl fun i _ => hsq i
    _ = ∑ j, ∑ i, ∑ k, (U i j * U i k) * (y j * y k) := Finset.sum_comm
    _ = ∑ j, ∑ k, ∑ i, (U i j * U i k) * (y j * y k) := by
          refine Finset.sum_congr rfl ?_
          intro j _
          exact Finset.sum_comm
    _ = ∑ j, ∑ k, (∑ i, U i j * U i k) * (y j * y k) := by
          refine Finset.sum_congr rfl ?_
          intro j _
          refine Finset.sum_congr rfl ?_
          intro k _
          exact (Finset.sum_mul _ _ _).symm
    _ = ∑ j, (y j) ^ 2 := by
          refine Finset.sum_congr rfl ?_
          intro j _
          calc
            ∑ k, (∑ i, U i j * U i k) * (y j * y k)
                = ∑ k, (if j = k then (1 : ℝ) else 0) * (y j * y k) := by
                    refine Finset.sum_congr rfl ?_
                    intro k _
                    rw [hU j k]
            _ = ∑ k, (if j = k then y j * y k else 0) := by
                    refine Finset.sum_congr rfl ?_
                    intro k _
                    by_cases hjk : j = k <;> simp [hjk]
            _ = y j * y j := by
                    rw [Finset.sum_ite_eq]
                    simp
            _ = (y j) ^ 2 := by ring

/-- A per-line gain of modulus at most one never increases the line energy. -/
theorem fdn_gain_contraction (g y : Fin 8 → ℝ) (hg : ∀ i, |g i| ≤ 1) :
    ∑ i, (g i * y i) ^ 2 ≤ ∑ i, (y i) ^ 2 := by
  refine Finset.sum_le_sum ?_
  intro i _
  rw [sq_le_sq, abs_mul]
  calc
    |g i| * |y i| ≤ 1 * |y i| := mul_le_mul_of_nonneg_right (hg i) (abs_nonneg _)
    _ = |y i| := one_mul _

/-- The lossless-step identity: with unit line gains, one full scattering step
preserves the feedback energy exactly. -/
theorem fdn_lossless_step_sq (U : Matrix (Fin 8) (Fin 8) ℝ) (g y : Fin 8 → ℝ)
    (hU : ∀ i j, ∑ k, U k i * U k j = if i = j then 1 else 0) :
    ∑ i, (∑ j, U i j * (g j * y j)) ^ 2 = ∑ j, (g j * y j) ^ 2 :=
  fdn_matvec_energy U (fun j => g j * y j) hU

/-- One full feedback step (paraunitary mix of the gained line outputs) never
increases the feedback energy. -/
theorem fdn_step_contraction (U : Matrix (Fin 8) (Fin 8) ℝ) (g y : Fin 8 → ℝ)
    (hU : ∀ i j, ∑ k, U k i * U k j = if i = j then 1 else 0)
    (hg : ∀ i, |g i| ≤ 1) :
    ∑ i, (∑ j, U i j * (g j * y j)) ^ 2 ≤ ∑ j, (y j) ^ 2 := by
  rw [fdn_lossless_step_sq U g y hU]
  exact fdn_gain_contraction g y hg

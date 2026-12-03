/-
  AbrasVerifiedCore/Verification/AcaRankOne.lean

  Exact field algebra of the partial-pivoting ACA rank-1 residual update in
  `aca_factor_block` (`crates/abras-core/src/bem.rs`): for a dense block `R`,
  a pivot `(i, j)` with `R i j != 0`, the residual after subtracting the
  rank-1 term is

    `R' i' j' = R i' j' - R i' j * R i j' / R i j`.

  Over `ℚ` the update is exact:

  * `aca_pivot_row_zero`: the pivot row of the residual is exactly zero;
  * `aca_pivot_col_zero`: the pivot column of the residual is exactly zero;
  * `aca_rank_one_exact`: adding the removed rank-1 term back reproduces the
    original entry;
  * `aca_correction_row_entry` / `aca_correction_col_entry` and the matrix
    forms `aca_correction_row_factor` / `aca_correction_col_factor`: the
    correction is the outer product of the pivot column with the normalized
    pivot row (equivalently the normalized pivot column with the pivot row).

  These are the algebraic facts that make the partial-pivot irreproducibility
  argument (a reused pivot row would give a zero pivot) exact rather than
  floating-point approximate.
-/

import Mathlib.Algebra.Field.Rat
import Mathlib.Algebra.GroupWithZero.Basic
import Mathlib.Algebra.GroupWithZero.Units.Basic
import Mathlib.Algebra.Ring.Basic
import Mathlib.Data.Rat.Defs
import Mathlib.LinearAlgebra.Matrix.Defs

namespace abras_verified_core_verify

variable {m n : ℕ}

/-- One partial-pivoting ACA residual update of a dense block entry at
`(i', j')` using pivot `(i, j)`:
`R i' j' - R i' j * R i j' / R i j`. -/
def acaUpdate (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m) (j : Fin n)
    (i' : Fin m) (j' : Fin n) : ℚ :=
  R i' j' - R i' j * R i j' / R i j

/-- The rank-1 correction term removed by the ACA pivot update. -/
def acaCorrection (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m) (j : Fin n) :
    Matrix (Fin m) (Fin n) ℚ :=
  fun i' j' => R i' j * R i j' / R i j

/-- Outer product of a column vector and a row vector. -/
def acaOuter (u : Fin m → ℚ) (v : Fin n → ℚ) : Matrix (Fin m) (Fin n) ℚ :=
  fun i' j' => u i' * v j'

/-- The pivot row of the updated residual is exactly zero. -/
theorem aca_pivot_row_zero (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m) (j : Fin n)
    (h : R i j ≠ 0) : ∀ j', acaUpdate R i j i j' = 0 := by
  intro j'
  unfold acaUpdate
  rw [mul_div_cancel_left₀ (R i j') h, sub_self]

/-- The pivot column of the updated residual is exactly zero. -/
theorem aca_pivot_col_zero (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m) (j : Fin n)
    (h : R i j ≠ 0) : ∀ i', acaUpdate R i j i' j = 0 := by
  intro i'
  unfold acaUpdate
  rw [mul_div_cancel_right₀ (R i' j) h, sub_self]

/-- The rank-1 update is exact: adding the removed correction back recovers
the original entry. -/
theorem aca_rank_one_exact (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m) (j : Fin n) :
    ∀ i' j', R i' j' = acaUpdate R i j i' j' + R i' j * R i j' / R i j := by
  intro i' j'
  unfold acaUpdate
  rw [sub_add_cancel]

/-- Entrywise row factorization of the correction: the pivot column times the
normalized pivot row. -/
theorem aca_correction_row_entry (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m)
    (j : Fin n) (i' : Fin m) (j' : Fin n) :
    acaCorrection R i j i' j' = R i' j * (R i j' / R i j) := by
  unfold acaCorrection
  exact mul_div_assoc _ _ _

/-- Entrywise column factorization of the correction: the normalized pivot
column times the pivot row. -/
theorem aca_correction_col_entry (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m)
    (j : Fin n) (i' : Fin m) (j' : Fin n) :
    acaCorrection R i j i' j' = (R i' j / R i j) * R i j' := by
  unfold acaCorrection
  exact (div_mul_eq_mul_div _ _ _).symm

/-- The correction matrix is the outer product of the pivot column and the
normalized pivot row (row factorization). -/
theorem aca_correction_row_factor (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m)
    (j : Fin n) :
    acaCorrection R i j =
      acaOuter (fun i' => R i' j) (fun j' => R i j' / R i j) := by
  funext i' j'
  unfold acaCorrection acaOuter
  exact mul_div_assoc _ _ _

/-- The correction matrix is the outer product of the normalized pivot column
and the pivot row (column factorization). -/
theorem aca_correction_col_factor (R : Matrix (Fin m) (Fin n) ℚ) (i : Fin m)
    (j : Fin n) :
    acaCorrection R i j =
      acaOuter (fun i' => R i' j / R i j) (fun j' => R i j') := by
  funext i' j'
  unfold acaCorrection acaOuter
  exact (div_mul_eq_mul_div _ _ _).symm

end abras_verified_core_verify

module

public import Mathlib.Data.Real.Basic
public import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.Order.Ring.Abs
public import Mathlib.LinearAlgebra.Matrix.Defs
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

open BigOperators

namespace abras_verified_core_verify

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

theorem fdn_gain_contraction (g y : Fin 8 → ℝ) (hg : ∀ i, |g i| ≤ 1) :
    ∑ i, (g i * y i) ^ 2 ≤ ∑ i, (y i) ^ 2 := by
  refine Finset.sum_le_sum ?_
  intro i _
  rw [sq_le_sq, abs_mul]
  calc
    |g i| * |y i| ≤ 1 * |y i| := mul_le_mul_of_nonneg_right (hg i) (abs_nonneg _)
    _ = |y i| := one_mul _

theorem fdn_lossless_step_sq (U : Matrix (Fin 8) (Fin 8) ℝ) (g y : Fin 8 → ℝ)
    (hU : ∀ i j, ∑ k, U k i * U k j = if i = j then 1 else 0) :
    ∑ i, (∑ j, U i j * (g j * y j)) ^ 2 = ∑ j, (g j * y j) ^ 2 :=
  fdn_matvec_energy U (fun j => g j * y j) hU

theorem fdn_step_contraction (U : Matrix (Fin 8) (Fin 8) ℝ) (g y : Fin 8 → ℝ)
    (hU : ∀ i j, ∑ k, U k i * U k j = if i = j then 1 else 0)
    (hg : ∀ i, |g i| ≤ 1) :
    ∑ i, (∑ j, U i j * (g j * y j)) ^ 2 ≤ ∑ j, (y j) ^ 2 := by
  rw [fdn_lossless_step_sq U g y hU]
  exact fdn_gain_contraction g y hg

theorem hoa_zrot_pair_energy (c s x y : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    (c * x - s * y) ^ 2 + (s * x + c * y) ^ 2 = x ^ 2 + y ^ 2 := by
  nlinarith [h]

theorem hoa_zrot_block_energy (n : Nat) (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1)
    (xs ys : Fin n → ℝ) :
    (∑ i, ((c * xs i - s * ys i) ^ 2 + (s * xs i + c * ys i) ^ 2))
      = ∑ i, ((xs i) ^ 2 + (ys i) ^ 2) := by
  refine Finset.sum_congr rfl ?_
  intro i _
  exact hoa_zrot_pair_energy c s (xs i) (ys i) h

theorem hoa_two_order_energy (n m : Nat) (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1)
    (xs ys : Fin n → ℝ) (xr yr : Fin m → ℝ) :
    (∑ i, ((c * xs i - s * ys i) ^ 2 + (s * xs i + c * ys i) ^ 2)) +
        (∑ i, ((c * xr i - s * yr i) ^ 2 + (s * xr i + c * yr i) ^ 2))
      = (∑ i, ((xs i) ^ 2 + (ys i) ^ 2)) +
        (∑ i, ((xr i) ^ 2 + (yr i) ^ 2)) := by
  rw [hoa_zrot_block_energy n c s h xs ys, hoa_zrot_block_energy m c s h xr yr]

end abras_verified_core_verify

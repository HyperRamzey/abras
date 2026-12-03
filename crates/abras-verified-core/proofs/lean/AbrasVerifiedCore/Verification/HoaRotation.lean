/-
  Exact-arithmetic energy model of the order-block z-rotation in
  `crates/abras-core/src/hoa.rs` (`add_order_block` / `HoARotation::apply`).

  For each spherical-harmonic order `n` the real-SH block is diagonal in the
  `|m|` pairs: the `m = 0` coefficient is untouched, and each pair
  `(cos(mφ), sin(mφ))` is mixed by the 2×2 matrix

      [ c  -s ]
      [ s   c ],   c = cos(mφ), s = sin(mφ).

  Since `c² + s² = 1`, each pair map is orthogonal, so an order block — and
  hence the disjoint union of all order blocks — preserves the coefficient
  energy.  These are the exact real identities; the `f64`/`Complex`
  evaluation of the block in Rust is a separate arithmetic concern.
-/

import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open BigOperators

namespace abras_verified_core_verify

/-- A single `(cos, sin)` harmonic pair is rotated orthogonally: the 2×2 map
`(x, y) ↦ (c x - s y, s x + c y)` preserves `x² + y²` whenever `c² + s² = 1`. -/
theorem hoa_zrot_pair_energy (c s x y : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    (c * x - s * y) ^ 2 + (s * x + c * y) ^ 2 = x ^ 2 + y ^ 2 := by
  nlinarith [h]

/-- Energy preservation summed over one order block: the `Fin n` pairs of a
block, each mixed by the same `c`, `s`, preserve the total energy.  (This is
the `hoa_zrot_pair_energy_finset` statement from the task; the two coincide,
so only this one is kept.) -/
theorem hoa_zrot_block_energy (n : Nat) (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1)
    (xs ys : Fin n → ℝ) :
    (∑ i, ((c * xs i - s * ys i) ^ 2 + (s * xs i + c * ys i) ^ 2))
      = ∑ i, ((xs i) ^ 2 + (ys i) ^ 2) := by
  refine Finset.sum_congr rfl ?_
  intro i _
  exact hoa_zrot_pair_energy c s (xs i) (ys i) h

/-- Two order blocks (modelled as a sum of two `Fin`-indexed sums, i.e. the
disjoint union `Fin n ⊕ Fin m`) that each preserve their own energy preserve
the total.  Typeclass-light: only the automatic `Fintype`/`Finset` instances
of `Fin` are used. -/
theorem hoa_two_order_energy (n m : Nat) (c s : ℝ) (h : c ^ 2 + s ^ 2 = 1)
    (xs ys : Fin n → ℝ) (xr yr : Fin m → ℝ) :
    (∑ i, ((c * xs i - s * ys i) ^ 2 + (s * xs i + c * ys i) ^ 2)) +
        (∑ i, ((c * xr i - s * yr i) ^ 2 + (s * xr i + c * yr i) ^ 2))
      = (∑ i, ((xs i) ^ 2 + (ys i) ^ 2)) +
        (∑ i, ((xr i) ^ 2 + (yr i) ^ 2)) := by
  rw [hoa_zrot_block_energy n c s h xs ys, hoa_zrot_block_energy m c s h xr yr]

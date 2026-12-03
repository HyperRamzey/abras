/-
  AbrasVerifiedCore/Verification/OzakiAccumulate.lean

  Exact-arithmetic content of the INT8 Ozaki-II accumulate bound in
  `crates/abras-core/src/blackwell.rs`:

  * the INT8 alphabet is `[-128, 127]` (`OzakiAlphabet::Int8`), so every
    stored value `v` satisfies `|v| <= 127`;
  * the INT32 accumulator of the INT8 tensor core is exact up to
    `OzakiAlphabet::accumulate_bound() = 2^31 - 1`;
  * `ozaki_build_pool` and `ozaki_schedule_caps` admit a `K`-term inner
    product under the filter `K * radius^2 <= accumulate_bound`.

  The theorems below prove that the pool filter implies the accumulator
  bound for arbitrary radius, and compute the concrete INT8 limit
  `K_max = floor((2^31 - 1) / 127^2) = 133144` together with its tightness.
  All arithmetic is over `ℤ` / `ℕ` with the `ℕ -> ℤ` casts explicit; no
  floating point is involved.
-/

import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Algebra.Ring.Defs
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Int.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace abras_verified_core_verify

/-- Largest admissible INT8 inner dimension at the full alphabet radius,
`floor((2^31 - 1) / 127^2)` (computed exactly). -/
def ozakiInt8Kmax : ℕ := 133144

/-- Every INT8 alphabet value (`[-128, 127]`) has absolute value at most
`127`, so a product of two stored values is bounded by `127 * 127`. -/
theorem ozaki_term_bound (a b : ℤ) (ha : |a| ≤ 127) (hb : |b| ≤ 127) :
    |a * b| ≤ 127 * 127 := by
  rw [abs_mul]
  calc |a| * |b| ≤ 127 * |b| := mul_le_mul_of_nonneg_right ha (abs_nonneg b)
    _ ≤ 127 * 127 := mul_le_mul_of_nonneg_left hb (by norm_num)

/-- `K`-term INT8 accumulate bound. If every `a i` and `b i` is an INT8
alphabet value (`|.| <= 127`) and the pool filter
`K * (127 * 127) <= 2^31 - 1` holds, then the exact integer inner product
fits in the INT32 accumulator of the INT8 tensor core. -/
theorem ozaki_accumulate_bound (K : ℕ) (a b : Fin K → ℤ)
    (ha : ∀ i, |a i| ≤ 127) (hb : ∀ i, |b i| ≤ 127)
    (hK : (K : ℤ) * (127 * 127) ≤ 2 ^ 31 - 1) :
    |∑ i, a i * b i| ≤ 2 ^ 31 - 1 := by
  calc
    |∑ i : Fin K, a i * b i|
        ≤ ∑ i : Fin K, |a i * b i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin K, (127 * 127 : ℤ) := by
        refine Finset.sum_le_sum ?_
        intro i _
        exact ozaki_term_bound (a i) (b i) (ha i) (hb i)
    _ = (K : ℤ) * (127 * 127) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ ≤ 2 ^ 31 - 1 := hK

/-- General radius form of the Ozaki-II accumulate bound: with values bounded
by `r` and `K * r * r <= lam`, every exact `K`-term inner product is at most
`lam`. This is the `K * radius^2 <= accumulate_bound` pool filter of
`ozaki_build_pool` / `ozaki_schedule_caps`. -/
theorem ozaki_accumulate_bound_radius (K r : ℕ) (lam : ℤ) (a b : Fin K → ℤ)
    (ha : ∀ i, |a i| ≤ (r : ℤ)) (hb : ∀ i, |b i| ≤ (r : ℤ))
    (hK : (K : ℤ) * r * r ≤ lam) :
    |∑ i, a i * b i| ≤ lam := by
  have hr : (0 : ℤ) ≤ (r : ℤ) := Int.natCast_nonneg r
  calc
    |∑ i : Fin K, a i * b i|
        ≤ ∑ i : Fin K, |a i * b i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin K, ((r : ℤ) * r) := by
        refine Finset.sum_le_sum ?_
        intro i _
        rw [abs_mul]
        calc |a i| * |b i| ≤ (r : ℤ) * |b i| :=
              mul_le_mul_of_nonneg_right (ha i) (abs_nonneg _)
          _ ≤ (r : ℤ) * r := mul_le_mul_of_nonneg_left (hb i) hr
    _ = (K : ℤ) * ((r : ℤ) * r) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ = (K : ℤ) * r * r := by rw [mul_assoc]
    _ ≤ lam := hK

/-- The computed INT8 `K_max = floor((2^31 - 1) / 127^2) = 133144` satisfies
the pool filter at the full alphabet radius. -/
theorem ozaki_int8_kmax_holds :
    (ozakiInt8Kmax : ℤ) * 127 * 127 ≤ 2 ^ 31 - 1 := by
  norm_num [ozakiInt8Kmax]

/-- `K_max` is tight: `K_max + 1` terms at the full INT8 radius already
exceed the INT32 accumulator bound, so `133144` is exactly the largest
admissible inner dimension. -/
theorem ozaki_int8_kmax_tight :
    ¬ (((ozakiInt8Kmax + 1 : ℕ) : ℤ) * 127 * 127 ≤ 2 ^ 31 - 1) := by
  norm_num [ozakiInt8Kmax]

/-- The `ozaki_build_pool` / `ozaki_schedule_caps` filter specialized to the
INT8 accumulator (`lam = 2^31 - 1`): if `K * r^2 <= 2^31 - 1` and every
value is bounded by `r`, the exact accumulator cannot overflow the INT32
accumulator. -/
theorem ozaki_pool_filter_sound (K r : ℕ) (a b : Fin K → ℤ)
    (ha : ∀ i, |a i| ≤ (r : ℤ)) (hb : ∀ i, |b i| ≤ (r : ℤ))
    (hK : (K : ℤ) * r * r ≤ 2 ^ 31 - 1) :
    |∑ i, a i * b i| ≤ 2 ^ 31 - 1 :=
  ozaki_accumulate_bound_radius K r (2 ^ 31 - 1) a b ha hb hK

end abras_verified_core_verify

/-
  AbrasVerifiedCore/Verification/GoldilocksPrime.lean

  Kernel-checked primality of the Goldilocks modulus
  `P = 2^64 - 2^32 + 1 = 18446744069414584321`, by Proth's criterion.

  ## The certificate

  `P - 1 = 2^32 * (2^32 - 1)` with `2^32 - 1` odd, and `F = 2^32 > sqrt(P)`
  because `F^2 = 2^64 > P`.  Proth's criterion then reduces primality to a
  single congruence: for the witness `a = 7`,

  `7 ^ ((P - 1) / 2) = -1 (mod P)`.

  That single congruence is checked *in the kernel*: `powModFuel` is a
  structurally recursive (fuel-indexed) binary square-and-multiply whose
  reduction the kernel can perform, and `powModFuel_half` is closed by
  `decide` on 64 fuel steps.  No `native_decide`, no `sorry`, no
  `Lean.ofReduceBool`.

  ## The order argument

  For any prime divisor `r` of `P`, in `ZMod r`: `7 ^ ((P-1)/2) = -1 ≠ 1`
  and squaring gives `7 ^ (P-1) = 1`.  Hence `v = 7 ^ (2^32 - 1)` has
  `v ^ (2^32) = 1` but `v ^ (2^31) = 7 ^ ((P-1)/2) = -1 ≠ 1`, so
  `orderOf v = 2^32` (via `Nat.dvd_prime_pow`); Fermat modulo `r` gives
  `orderOf v ∣ r - 1`, so `r ≥ 2^32 + 1`.  If `P` were composite, both `m`
  and `P / m` would have a prime divisor at least `2^32 + 1`, forcing
  `(2^32 + 1)^2 ≤ P`, contradicting `(2^32 + 1)^2 > P`.
-/

import Mathlib.FieldTheory.Finite.Basic
import Mathlib.Data.Nat.Prime.Basic
import Mathlib.Algebra.Divisibility.Basic
import AbrasVerifiedCore.Spec.PowModel

set_option maxHeartbeats 4000000
set_option maxRecDepth 100000

namespace abras_verified_core_verify

open abras_verified_core_verify.goldilocks

/-! ## A kernel-evaluable square-and-multiply -/

/-- Fuel-indexed binary square-and-multiply on `Nat`, structurally recursive on
the fuel so the kernel can evaluate it with `decide` (unlike the well-founded
`goldilocks.modPowGo`, which the kernel cannot unfold). -/
def powModFuel (p : Nat) : Nat → Nat → Nat → Nat → Nat
  | 0, _, _, acc => acc
  | fuel + 1, b, e, acc =>
      powModFuel p fuel (b * b % p) (e / 2)
        (if e % 2 = 1 then acc * b % p else acc)

/-- One fuel step preserves the represented value `acc * b ^ e`. -/
theorem powModFuel_spec (fuel b e acc : Nat) (he : e < 2 ^ fuel) :
    MEq P (powModFuel P fuel b e acc) (acc * b ^ e) := by
  induction fuel generalizing b e acc with
  | zero =>
      have he0 : e = 0 := by omega
      rw [he0]
      simp only [powModFuel, pow_zero, Nat.mul_one]
      exact MEq.refl P acc
  | succ k ih =>
      simp only [powModFuel]
      have he' : e / 2 < 2 ^ k := by
        rw [Nat.div_lt_iff_lt_mul (by decide : 0 < 2)]
        calc e < 2 ^ (k + 1) := he
          _ = 2 ^ k * 2 := by rw [pow_succ]
      have hacc : MEq P (if e % 2 = 1 then acc * b % P else acc)
          (if e % 2 = 1 then acc * b else acc) := by
        by_cases h : e % 2 = 1
        · rw [ite_eq_left h, ite_eq_left h]
          exact MEq.mod P (acc * b)
        · rw [ite_eq_right h, ite_eq_right h]
          exact MEq.refl P acc
      have hbase : MEq P (b * b % P) (b ^ 2) :=
        meq_trans (MEq.mod P (b * b)) (MEq.of_eq (pow_two b).symm)
      exact meq_trans
        (ih (b * b % P) (e / 2) (if e % 2 = 1 then acc * b % P else acc) he')
        (mod_pow_step b e acc _ _ hacc hbase)

/-- The evaluator returns a canonical value whenever the accumulator is canonical. -/
theorem powModFuel_lt (fuel b e acc : Nat) (ha : acc < P) :
    powModFuel P fuel b e acc < P := by
  induction fuel generalizing b e acc with
  | zero => simpa only [powModFuel] using ha
  | succ k ih =>
      simp only [powModFuel]
      refine ih _ _ _ ?_
      by_cases h : e % 2 = 1
      · rw [ite_eq_left h]
        exact Nat.mod_lt _ P_pos
      · rw [ite_eq_right h]
        exact ha

/-! ## The single kernel-evaluated chain -/

/-- `7 ^ ((P-1)/2) % P = P - 1`, checked by 64 fuel steps in the kernel.
This is the entire computational content of the certificate: one
square-and-multiply chain, no per-factor checks. -/
theorem powModFuel_half :
    powModFuel P 64 7 ((P - 1) / 2) 1 = 18446744069414584320 := by decide

/-- The same chain, read in `ZMod P`. -/
theorem zmod_seven_pow_eq {e c : Nat} (he : e < 2 ^ 64)
    (hc : powModFuel P 64 7 e 1 = c) :
    (7 : ZMod P) ^ e = (c : ZMod P) := by
  have hspec := powModFuel_spec 64 7 e 1 he
  have hlt : powModFuel P 64 7 e 1 < P := powModFuel_lt 64 7 e 1 (by decide)
  rw [hc] at hspec hlt
  unfold MEq at hspec
  rw [Nat.one_mul] at hspec
  have hcmod : 7 ^ e % P = c := by
    rw [← hspec, Nat.mod_eq_of_lt hlt]
  calc (7 : ZMod P) ^ e = ((7 ^ e : Nat) : ZMod P) :=
        (Nat.cast_pow (α := ZMod P) 7 e).symm
    _ = ((7 ^ e % P : Nat) : ZMod P) := (ZMod.natCast_mod (7 ^ e) P).symm
    _ = (c : ZMod P) := by rw [hcmod]

/-- The `Nat`-level remainder behind `seven_pow_half`: `7^((P-1)/2) % P = P - 1`. -/
theorem seven_pow_half_mod : 7 ^ ((P - 1) / 2) % P = P - 1 := by
  have hspec := powModFuel_spec 64 7 ((P - 1) / 2) 1 (by decide)
  have hlt : powModFuel P 64 7 ((P - 1) / 2) 1 < P :=
    powModFuel_lt 64 7 ((P - 1) / 2) 1 (by decide)
  rw [powModFuel_half] at hspec hlt
  unfold MEq at hspec
  rw [Nat.one_mul] at hspec
  have hmod : (18446744069414584320 : Nat) % P = 18446744069414584320 :=
    Nat.mod_eq_of_lt hlt
  rw [hmod] at hspec
  have hP1 : (18446744069414584320 : Nat) = P - 1 := by decide
  rw [hP1] at hspec
  exact hspec.symm

/-- `7` is a witness of order `P - 1` halfway: `7^((P-1)/2) = -1` in `ZMod P`. -/
theorem seven_pow_half : (7 : ZMod P) ^ ((P - 1) / 2) = -1 := by
  have h := zmod_seven_pow_eq (e := (P - 1) / 2) (c := 18446744069414584320)
    (by decide) powModFuel_half
  rw [h]
  have hP1 : (18446744069414584320 : Nat) = P - 1 := by decide
  rw [hP1, Nat.cast_sub (by decide : 1 ≤ P), Nat.cast_one, ZMod.natCast_self, zero_sub]

/-- Squaring the half-order congruence gives `7^(P-1) = 1`. -/
theorem seven_pow_card_sub_one : (7 : ZMod P) ^ (P - 1) = 1 := by
  have he : P - 1 = ((P - 1) / 2) * 2 := by decide
  rw [he, pow_mul, seven_pow_half]
  exact neg_one_sq

/-! ## Proth's criterion -/

/-- A prime divisor of a prime is that prime. -/
theorem eq_of_prime_dvd_prime {q p : Nat} (hq : q.Prime) (hp : p.Prime) (h : q ∣ p) :
    q = p := by
  rcases (Nat.dvd_prime hp).1 h with h1 | h1
  · exact absurd h1 hq.ne_one
  · exact h1

/-- Every prime divisor of `P` is at least `2^32 + 1` (Proth order argument). -/
theorem prime_dvd_goldilocks_lower (r : Nat) (hr : r.Prime) (hrdvd : r ∣ P) :
    2 ^ 32 + 1 ≤ r := by
  have hP2 : P % 2 = 1 := by decide
  have hP7 : P % 7 = 6 := by decide
  have hr_ne_two : r ≠ 2 := by
    rintro rfl
    rw [Nat.dvd_iff_mod_eq_zero] at hrdvd
    omega
  have hr_ne_seven : r ≠ 7 := by
    rintro rfl
    rw [Nat.dvd_iff_mod_eq_zero] at hrdvd
    omega
  have h7ne : (7 : ZMod r) ≠ 0 := by
    intro h
    have hdvd7 : r ∣ 7 := (ZMod.natCast_eq_zero_iff 7 r).1 (by simpa using h)
    exact hr_ne_seven (eq_of_prime_dvd_prime hr (by decide) hdvd7)
  haveI : Fact r.Prime := ⟨hr⟩
  -- the half-order congruence, reduced modulo `r`
  have h7r : (7 : ZMod r) ^ ((P - 1) / 2) = -1 := by
    have hk : 7 ^ ((P - 1) / 2) = (P - 1) + P * (7 ^ ((P - 1) / 2) / P) := by
      have h := Nat.mod_add_div (7 ^ ((P - 1) / 2)) P
      rw [seven_pow_half_mod] at h
      exact h.symm
    have hPz : ((P : Nat) : ZMod r) = 0 := (ZMod.natCast_eq_zero_iff P r).2 hrdvd
    calc (7 : ZMod r) ^ ((P - 1) / 2)
        = ((7 ^ ((P - 1) / 2) : Nat) : ZMod r) :=
          (Nat.cast_pow (α := ZMod r) 7 ((P - 1) / 2)).symm
      _ = (((P - 1) + P * (7 ^ ((P - 1) / 2) / P) : Nat) : ZMod r) :=
          congrArg (fun x : Nat => (x : ZMod r)) hk
      _ = -1 := by
          rw [Nat.cast_add, Nat.cast_mul, hPz, zero_mul, add_zero,
            Nat.cast_sub (by decide : 1 ≤ P), Nat.cast_one, hPz, zero_sub]
  -- and its square, reduced modulo `r`
  have h7P : (7 : ZMod r) ^ (P - 1) = 1 := by
    have he : P - 1 = ((P - 1) / 2) * 2 := by decide
    rw [he, pow_mul, h7r]
    exact neg_one_sq
  have hneg_ne : (-1 : ZMod r) ≠ 1 := by
    intro h
    have h2 : (2 : ZMod r) = 0 := by
      have h' := congrArg (fun x : ZMod r => x + 1) h
      rw [neg_add_cancel] at h'
      rw [one_add_one_eq_two] at h'
      exact h'.symm
    have hdvd2 : r ∣ 2 := (ZMod.natCast_eq_zero_iff 2 r).1 (by simpa using h2)
    exact hr_ne_two (eq_of_prime_dvd_prime hr (by decide) hdvd2)
  -- v = 7^(2^32-1) has order exactly 2^32 in ZMod r
  let v : ZMod r := (7 : ZMod r) ^ (2 ^ 32 - 1)
  have hv1 : v ^ (2 ^ 32) = 1 := by
    have he : (2 ^ 32 - 1) * 2 ^ 32 = P - 1 := by decide
    simp only [v]
    rw [← pow_mul, he]
    exact h7P
  have hv2 : v ^ (2 ^ 31) ≠ 1 := by
    intro h
    have he : (2 ^ 32 - 1) * 2 ^ 31 = (P - 1) / 2 := by decide
    simp only [v] at h
    rw [← pow_mul, he, h7r] at h
    exact hneg_ne h
  have hdvd32 : orderOf v ∣ 2 ^ 32 := orderOf_dvd_iff_pow_eq_one.2 hv1
  obtain ⟨k, hk_le, hk⟩ := (Nat.dvd_prime_pow Nat.prime_two).1 hdvd32
  have hk32 : k = 32 := by
    by_contra hne
    have hk31 : k ≤ 31 := by
      have hklt : k < 32 := Nat.lt_of_le_of_ne hk_le hne
      omega
    have hdvd31 : orderOf v ∣ 2 ^ 31 := by
      rw [hk]
      exact ⟨2 ^ (31 - k), by
        rw [← pow_add, show k + (31 - k) = 31 by omega]⟩
    exact hv2 (orderOf_dvd_iff_pow_eq_one.1 hdvd31)
  have hord : orderOf v = 2 ^ 32 := by rw [hk, hk32]
  -- Fermat modulo the prime r: the order divides r - 1
  have hv_ne : v ≠ 0 := by
    simp only [v]
    exact pow_ne_zero _ h7ne
  have hfermat : v ^ (r - 1) = 1 := ZMod.pow_card_sub_one_eq_one hv_ne
  have hdvd_r : 2 ^ 32 ∣ r - 1 := by
    rw [← hord]
    exact orderOf_dvd_iff_pow_eq_one.2 hfermat
  have hpos : 0 < r - 1 := by
    have := hr.two_le
    omega
  have hle : 2 ^ 32 ≤ r - 1 := Nat.le_of_dvd hpos hdvd_r
  omega

/-- The Goldilocks modulus `2^64 - 2^32 + 1` is prime, checked in the kernel by
Proth's criterion with witness `7`. -/
theorem goldilocks_prime : Nat.Prime P := by
  rw [Nat.prime_def_lt]
  refine ⟨by decide, ?_⟩
  intro m hm_lt hm_dvd
  by_contra hm_ne_one
  have hPpos : 0 < P := P_pos
  have hm_ne_zero : m ≠ 0 := by
    rintro rfl
    rcases hm_dvd with ⟨c, hc⟩
    rw [Nat.zero_mul] at hc
    omega
  have hm_gt1 : 1 < m := by
    rcases Nat.eq_zero_or_pos m with h | h
    · exact absurd h hm_ne_zero
    · exact Nat.lt_of_le_of_ne (Nat.succ_le_of_lt h) (Ne.symm hm_ne_one)
  obtain ⟨r, hrprime, hrdvd⟩ := Nat.exists_prime_and_dvd hm_ne_one
  have hr_low : 2 ^ 32 + 1 ≤ r :=
    prime_dvd_goldilocks_lower r hrprime (dvd_trans hrdvd hm_dvd)
  have hm_low : 2 ^ 32 + 1 ≤ m := le_trans hr_low (Nat.le_of_dvd (by omega : 0 < m) hrdvd)
  have hcoef_mul : m * (P / m) = P := Nat.mul_div_cancel' hm_dvd
  have hcoef_ne_one : P / m ≠ 1 := by
    intro h
    rw [h, Nat.mul_one] at hcoef_mul
    omega
  have hcoef_ne_zero : P / m ≠ 0 := by
    intro h
    rw [h, Nat.mul_zero] at hcoef_mul
    omega
  have hcoef_gt1 : 1 < P / m := by
    rcases Nat.eq_zero_or_pos (P / m) with h | h
    · exact absurd h hcoef_ne_zero
    · exact Nat.lt_of_le_of_ne (Nat.succ_le_of_lt h) (Ne.symm hcoef_ne_one)
  obtain ⟨r2, hr2prime, hr2dvd⟩ := Nat.exists_prime_and_dvd hcoef_ne_one
  have hr2_low : 2 ^ 32 + 1 ≤ r2 :=
    prime_dvd_goldilocks_lower r2 hr2prime (by
      rw [← hcoef_mul]
      exact dvd_mul_of_dvd_right hr2dvd m)
  have hcoef_low : 2 ^ 32 + 1 ≤ P / m := le_trans hr2_low (Nat.le_of_dvd (by omega : 0 < P / m) hr2dvd)
  have hbig : (2 ^ 32 + 1) * (2 ^ 32 + 1) ≤ P := by
    calc (2 ^ 32 + 1) * (2 ^ 32 + 1) ≤ m * (P / m) := Nat.mul_le_mul hm_low hcoef_low
      _ = P := hcoef_mul
  have hlt : P < (2 ^ 32 + 1) * (2 ^ 32 + 1) := by decide
  exact (not_lt_of_ge hbig) hlt

end abras_verified_core_verify

/-
  AbrasVerifiedCore/Spec/PowModel.lean

  Exact `Nat` model of binary square-and-multiply modular exponentiation, and
  the congruence arithmetic shared by the `mod_pow` verification.

  `modPow base exp` mirrors the Rust loop in `ntt.rs::mod_pow`: reduce the base
  once, then while `exp > 0` conditionally multiply `acc` by `base`, square the
  base, and halve the exponent; the loop invariant is
  `acc ≡ acc_0 * base_0 ^ exp_0 (mod P)`.  `modPow_spec` states the intended
  result, `modPow base exp = base ^ exp % P`.

  `mod_pow_step` is the pure arithmetic of one loop iteration: if the current
  accumulator represents `acc * base ^ exp`, then after the iteration
  `acc' * base' ^ (exp / 2)` represents the same value, where `acc'` is
  `acc * base` for an odd exponent and `acc` for an even one, and
  `base' = base ^ 2`.  The monadic proof in `Verification/ModPow.lean` applies
  this lemma through `mod_mul_correct`.

  Everything here is pure Lean 4 core: no Mathlib, no axioms beyond
  `propext` and `Quot.sound`.
-/

import AbrasVerifiedCore.Spec.GoldilocksModel

set_option maxRecDepth 10000

namespace abras_verified_core_verify.goldilocks

open abras_verified_core_verify

/-! ## Congruence helpers -/

theorem MEq.refl (n a : Nat) : MEq n a a := rfl

theorem MEq.of_eq {n a b : Nat} (h : a = b) : MEq n a b := by
  unfold MEq
  rw [h]

/-- A remainder is congruent to its input. -/
theorem MEq.mod (n a : Nat) : MEq n (a % n) a := by
  unfold MEq
  rw [Nat.mod_mod]

theorem MEq.mul {n a b c d : Nat} (h1 : MEq n a b) (h2 : MEq n c d) :
    MEq n (a * c) (b * d) := by
  unfold MEq at *
  calc a * c % n = a % n * (c % n) % n := Nat.mul_mod a c n
    _ = b % n * (d % n) % n := by rw [h1, h2]
    _ = b * d % n := (Nat.mul_mod b d n).symm

theorem MEq.pow {n a b : Nat} (h : MEq n a b) (k : Nat) :
    MEq n (a ^ k) (b ^ k) := by
  unfold MEq at *
  calc a ^ k % n = (a % n) ^ k % n := Nat.pow_mod a k n
    _ = (b % n) ^ k % n := by rw [h]
    _ = b ^ k % n := (Nat.pow_mod b k n).symm

/-! ## Regrouping powers across one square-and-multiply step -/

/-- `base ^ (2*k) = (base^2)^k`. -/
theorem pow_two_mul (base k : Nat) : base ^ (2 * k) = (base ^ 2) ^ k :=
  pow_mul base 2 k

/-- `base ^ (2*k + 1) = (base^2)^k * base`. -/
theorem pow_two_mul_succ (base k : Nat) : base ^ (2 * k + 1) = (base ^ 2) ^ k * base := by
  rw [pow_add, pow_two_mul, pow_one]

/-- One square-and-multiply iteration preserves the represented value.

If `acc'` represents `acc * base` (odd exponent) or `acc` (even exponent), and
`base'` represents `base ^ 2`, then `acc' * base' ^ (exp / 2)` represents
`acc * base ^ exp` modulo `P`. -/
theorem mod_pow_step (base exp acc acc' base' : Nat)
    (hacc : MEq P acc' (if exp % 2 = 1 then acc * base else acc))
    (hbase : MEq P base' (base ^ 2)) :
    MEq P (acc' * base' ^ (exp / 2)) (acc * base ^ exp) := by
  have hdiv : 2 * (exp / 2) + exp % 2 = exp := Nat.div_add_mod exp 2
  have hmod2 : exp % 2 = 0 ∨ exp % 2 = 1 := by
    have h := Nat.mod_lt exp (by decide : 0 < 2)
    omega
  rcases hmod2 with h0 | h1
  · rw [ite_eq_right (by omega : ¬ exp % 2 = 1)] at hacc
    have hpow : base ^ exp = (base ^ 2) ^ (exp / 2) := by
      have h : exp = 2 * (exp / 2) := by omega
      calc base ^ exp = base ^ (2 * (exp / 2)) := congrArg (base ^ ·) h
        _ = (base ^ 2) ^ (exp / 2) := pow_two_mul base (exp / 2)
    rw [hpow]
    exact MEq.mul hacc (MEq.pow hbase _)
  · rw [ite_eq_left (by omega : exp % 2 = 1)] at hacc
    have hpow : base ^ exp = (base ^ 2) ^ (exp / 2) * base := by
      have h : exp = 2 * (exp / 2) + 1 := by omega
      calc base ^ exp = base ^ (2 * (exp / 2) + 1) := congrArg (base ^ ·) h
        _ = (base ^ 2) ^ (exp / 2) * base := pow_two_mul_succ base (exp / 2)
    rw [hpow]
    refine meq_trans (MEq.mul hacc (MEq.pow hbase (exp / 2))) ?_
    apply MEq.of_eq
    ring_nat

/-! ## The `Nat` model -/

/-- Binary square-and-multiply loop on `Nat`, mirroring the Rust loop body. -/
def modPowGo (base exp acc : Nat) : Nat :=
  if exp = 0 then acc
  else
    modPowGo (base * base % P) (exp / 2)
      (if exp % 2 = 1 then acc * base % P else acc)
termination_by exp
decreasing_by
  exact Nat.div_lt_self (by omega) (by decide)

/-- `modPow base exp = base ^ exp % P` (see `modPow_spec`). -/
def modPow (base exp : Nat) : Nat := modPowGo (base % P) exp 1

/-- Loop invariant: the accumulator represents `A * B ^ E` modulo `P`. -/
theorem modPowGo_spec (base exp acc B E A : Nat)
    (h : MEq P (acc * base ^ exp) (A * B ^ E)) :
    MEq P (modPowGo base exp acc) (A * B ^ E) := by
  by_cases hexp : exp = 0
  · rw [modPowGo, ite_eq_left hexp]
    rw [hexp, pow_zero, Nat.mul_one] at h
    exact h
  · rw [modPowGo, ite_eq_right hexp]
    apply modPowGo_spec
    have hred : MEq P
        ((if exp % 2 = 1 then acc * base % P else acc) *
          (base * base % P) ^ (exp / 2)) (acc * base ^ exp) := by
      apply mod_pow_step
      · by_cases hb : exp % 2 = 1
        · rw [ite_eq_left hb, ite_eq_left hb]
          exact MEq.mod P (acc * base)
        · rw [ite_eq_right hb, ite_eq_right hb]
          exact MEq.refl P acc
      · exact meq_trans (MEq.mod P (base * base)) (MEq.of_eq (pow_two base).symm)
    exact meq_trans hred h

/-- The model always returns a canonical element. -/
theorem modPowGo_lt (base exp acc : Nat) (ha : acc < P) :
    modPowGo base exp acc < P := by
  by_cases hexp : exp = 0
  · rw [modPowGo, ite_eq_left hexp]
    exact ha
  · rw [modPowGo, ite_eq_right hexp]
    apply modPowGo_lt
    by_cases hb : exp % 2 = 1
    · rw [ite_eq_left hb]
      exact Nat.mod_lt _ P_pos
    · rw [ite_eq_right hb]
      exact ha

/-- The `Nat` model computes `base ^ exp % P`. -/
theorem modPow_spec (base exp : Nat) : modPow base exp = base ^ exp % P := by
  unfold modPow
  have hlt : modPowGo (base % P) exp 1 < P :=
    modPowGo_lt _ _ _ (by decide)
  have hmeq : MEq P (modPowGo (base % P) exp 1) (base ^ exp) := by
    have h := modPowGo_spec (base % P) exp 1 base exp 1 (by
      unfold MEq
      rw [Nat.one_mul, Nat.one_mul]
      exact (Nat.pow_mod base exp P).symm)
    simpa only [Nat.one_mul] using h
  unfold MEq at hmeq
  rw [Nat.mod_eq_of_lt hlt] at hmeq
  exact hmeq

end abras_verified_core_verify.goldilocks

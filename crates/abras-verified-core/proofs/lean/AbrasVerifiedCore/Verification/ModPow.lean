/-
  AbrasVerifiedCore/Verification/ModPow.lean

  Machine-checked correctness of the *extracted Rust implementation* of
  Goldilocks modular exponentiation (`mod_pow` in
  `crates/abras-verified-core/src/lib.rs`, a verbatim copy of
  `crates/abras-core/src/ntt.rs`):

  * for arbitrary `u64` inputs, the extracted function returns the canonical
    residue `base ^ exp % P` with `P = 2^64 - 2^32 + 1`.

  The Rust code is a binary square-and-multiply loop.  The proof follows the
  loop invariant carried by `Spec/PowModel.lean`:

      acc ≡ acc_0 * base_0 ^ exp_0   (mod P)

  where `base_0`, `exp_0`, `acc_0` are the values at loop entry.  Each
  iteration squares the base (`mod_mul base base`), optionally multiplies the
  accumulator (`mod_mul acc base` when the low exponent bit is set), and
  shifts the exponent right; `mod_pow_step` in `Spec/PowModel.lean` is the
  arithmetic identity that makes the invariant hold across the iteration, and
  `mod_mul_correct` supplies the canonical results.  The loop measure is the
  exponent, which strictly decreases (`exp / 2 < exp` for `exp > 0`), so the
  Aeneas loop rule `loop.spec_decr_nat` gives a total-correctness statement.
-/

import AbrasVerifiedCore.Verification.ModMul
import AbrasVerifiedCore.Spec.PowModel

open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM ControlFlow Error
open Std.Do
set_option mvcgen.warning false
set_option maxHeartbeats 2000000
set_option maxRecDepth 10000000

namespace abras_verified_core_verify

open abras_verified_core_verify.bridge
open abras_verified_core_verify.goldilocks

/-- `mod_mul_correct` registered for `step` in this file only. -/
@[local step] theorem mod_mul_correct_step (a b : Std.U64) :
    abras_verified_core.mod_mul a b ⦃ r =>
      r.val = (a.val * b.val) % P ∧ r.val < P ⦄ :=
  mod_mul_correct a b

/-- The loop invariant: `acc ≡ acc_0 * base_0 ^ exp_0 (mod P)`, with canonical
`base` and `acc`. -/
def PowInv (base0 exp0 acc0 : Std.U64) : Std.U64 × Std.U64 × Std.U64 → Prop :=
  fun s =>
    s.1.val < P ∧ s.2.2.val < P ∧
      MEq P (s.2.2.val * s.1.val ^ s.2.1.val) (acc0.val * base0.val ^ exp0.val)

/-- The loop postcondition: the canonical residue of `acc_0 * base_0 ^ exp_0`. -/
def PowPost (base0 exp0 acc0 : Std.U64) : Std.U64 → Prop :=
  fun r => r.val = (acc0.val * base0.val ^ exp0.val) % P ∧ r.val < P

/-- Total correctness of the extracted square-and-multiply loop: from canonical
`base0`/`acc0`, it returns the canonical residue of `acc0 * base0 ^ exp0`. -/
theorem mod_pow_loop_spec (base0 exp0 acc0 : Std.U64)
    (hbase0 : base0.val < P) (hacc0 : acc0.val < P) :
    abras_verified_core.mod_pow_loop base0 exp0 acc0 ⦃ PowPost base0 exp0 acc0 ⦄ := by
  unfold abras_verified_core.mod_pow_loop
  refine Aeneas.Std.loop.spec_decr_nat (fun s => s.2.1.val)
    (PowInv base0 exp0 acc0) (PowPost base0 exp0 acc0) _
    (base0, exp0, acc0) ?_ ⟨hbase0, hacc0, MEq.refl _ _⟩
  rintro ⟨base, exp, acc⟩ hs
  rcases hs with ⟨hbase, hacc, hinv⟩
  dsimp only at hbase hacc hinv
  dsimp only []
  unfold abras_verified_core.mod_pow_loop.body
  by_cases hpos : exp > 0#u64
  · rw [ite_eq_left hpos]
    -- `let i ← lift (exp &&& 1#u64)`
    refine Aeneas.Std.WP.spec_bind (Pₘ := fun i : Std.U64 => i.val = exp.val % 2) ?_ ?_
    · simp only [Aeneas.Std.lift, Aeneas.Std.WP.spec_ok]
      rw [UScalar.val_and]
      have h1 : (1#u64 : Std.U64).val = 1 := by decide
      rw [h1]
      exact Nat.and_two_pow_sub_one_eq_mod exp.val 1
    · intro i hi
      -- `let acc1 ← if i = 1#u64 then mod_mul acc base else ok acc`
      by_cases hbit : i = 1#u64
      · rw [ite_eq_left hbit]
        refine Aeneas.Std.WP.spec_bind (Pₘ := fun acc1 : Std.U64 =>
          MEq P acc1 (acc.val * base.val) ∧ acc1.val < P) ?_ ?_
        · refine Aeneas.Std.WP.spec_mono (mod_mul_correct acc base) ?_
          intro r hr
          exact ⟨by unfold MEq; rw [hr.1, Nat.mod_mod], hr.2⟩
        · intro acc1 hacc1
          rcases hacc1 with ⟨hacc1meq, hacc1lt⟩
          have hival : i.val = 1 := by simpa using congrArg UScalar.val hbit
          have hbitnat : exp.val % 2 = 1 := by rw [← hi]; exact hival
          have hmeq : MEq P acc1
              (if exp.val % 2 = 1 then acc.val * base.val else acc.val) := by
            rw [ite_eq_left hbitnat]
            exact hacc1meq
          -- `base1 ← mod_mul base base`, `exp1 ← exp >>> 1#i32`, `ok (cont ...)`
          step*
          unfold PowInv
          refine ⟨⟨?_, hacc1lt, ?_⟩, ?_⟩
          · assumption
          · -- the invariant is preserved
            rw [exp1_post, Nat.shiftRight_eq_div_pow]
            refine meq_trans (mod_pow_step base.val exp.val acc.val acc1.val base1.val
              hmeq ?_) hinv
            unfold MEq
            rw [base1_post, Nat.mod_mod, pow_two]
          · -- the exponent strictly decreases
            rw [exp1_post, Nat.shiftRight_eq_div_pow]
            exact Nat.div_lt_self (by simpa [UScalar.lt_equiv] using hpos) (by decide)
      · rw [ite_eq_right hbit]
        refine Aeneas.Std.WP.spec_bind (Pₘ := fun acc1 : Std.U64 =>
          acc1 = acc ∧ acc1.val < P) ?_ ?_
        · simp only [Aeneas.Std.WP.spec_ok]
          exact ⟨trivial, hacc⟩
        · intro acc1 hacc1
          rcases hacc1 with ⟨hacc1eq, hacc1lt⟩
          have hival : i.val ≠ 1 := by
            intro h
            exact hbit (by rw [UScalar.eq_equiv]; exact h)
          have hbitnat : ¬ exp.val % 2 = 1 := by rw [← hi]; exact hival
          have hmeq : MEq P acc1
              (if exp.val % 2 = 1 then acc.val * base.val else acc.val) := by
            rw [ite_eq_right hbitnat, hacc1eq]
            exact MEq.refl _ _
          -- `base1 ← mod_mul base base`, `exp1 ← exp >>> 1#i32`, `ok (cont ...)`
          step*
          unfold PowInv
          refine ⟨⟨?_, hacc1lt, ?_⟩, ?_⟩
          · assumption
          · -- the invariant is preserved
            rw [exp1_post, Nat.shiftRight_eq_div_pow]
            refine meq_trans (mod_pow_step base.val exp.val acc.val acc1.val base1.val
              hmeq ?_) hinv
            unfold MEq
            rw [base1_post, Nat.mod_mod, pow_two]
          · -- the exponent strictly decreases
            rw [exp1_post, Nat.shiftRight_eq_div_pow]
            exact Nat.div_lt_self (by simpa [UScalar.lt_equiv] using hpos) (by decide)
  · rw [ite_eq_right hpos]
    simp only [Aeneas.Std.WP.spec_ok]
    have hexp : exp.val = 0 := by
      have h : ¬ exp.val > 0 := by
        intro h
        exact hpos (by simpa [UScalar.lt_equiv] using h)
      omega
    constructor
    · have h := hinv
      rw [hexp, pow_zero, Nat.mul_one] at h
      unfold MEq at h
      rw [Nat.mod_eq_of_lt hacc] at h
      exact h
    · exact hacc

/-- The extracted `mod_pow` returns `base ^ exp % P`, canonical. -/
theorem mod_pow_correct (base exp : Std.U64) :
    abras_verified_core.mod_pow base exp ⦃ r =>
      r.val = base.val ^ exp.val % P ∧ r.val < P ⦄ := by
  unfold abras_verified_core.mod_pow
  have hPne : abras_verified_core.GOLDILOCKS_P.val ≠ 0 := by
    rw [GOLDILOCKS_P_val]
    exact Nat.ne_of_gt P_pos
  refine Aeneas.Std.WP.spec_bind (Pₘ := fun base1 : Std.U64 =>
    base1.val = base.val % P) ?_ ?_
  · simpa [GOLDILOCKS_P_val] using
      (Aeneas.Std.UScalar.rem_spec (ty := UScalarTy.U64) base hPne)
  · intro base1 hb1
    have hb1lt : base1.val < P := by
      rw [hb1]
      exact Nat.mod_lt _ P_pos
    have hacc1lt : (1#u64 : Std.U64).val < P := by decide
    refine Aeneas.Std.WP.spec_mono
      (mod_pow_loop_spec base1 exp 1#u64 hb1lt hacc1lt) ?_
    intro r hr
    refine ⟨?_, hr.2⟩
    have hr1 : r.val = (1 * base1.val ^ exp.val) % P := by
      simpa using hr.1
    rw [hr1, hb1, Nat.one_mul]
    exact (Nat.pow_mod base.val exp.val P).symm

end abras_verified_core_verify

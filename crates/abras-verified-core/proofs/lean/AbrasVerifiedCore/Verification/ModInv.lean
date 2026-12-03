/-
  AbrasVerifiedCore/Verification/ModInv.lean

  Machine-checked correctness of the *extracted Rust implementation* of the
  Goldilocks multiplicative inverse (`mod_inv` in
  `crates/abras-verified-core/src/lib.rs`, a verbatim copy of
  `crates/abras-core/src/ntt.rs` minus its `debug_assert!` guard, which Aeneas
  does not model and which is normalized away by `scripts/lean_gate.sh`):

  * `mod_inv_correct`: the extracted function returns the canonical residue
    `a ^ (P - 2) % P`, with `P = 2^64 - 2^32 + 1`;
  * `mod_inv_zmod`: read in `ZMod P`, the result is `(a : ZMod P) ^ (P - 2)`;
  * `mod_inv_zmod_mul_eq_one`: the result is the multiplicative inverse of
    any nonzero `a`.

  The last theorem is unconditional: `Nat.Prime P` is proved in
  `AbrasVerifiedCore/Verification/GoldilocksPrime.lean` (Proth's criterion with
  witness `7`, one kernel-evaluated square-and-multiply chain).  With that
  instance in hand, Fermat's little theorem
  (`ZMod.pow_card_sub_one_eq_one`) turns `a ^ (P - 2)` into the inverse.
-/

import Mathlib.FieldTheory.Finite.Basic
import AbrasVerifiedCore.Verification.ModPowZMod
import AbrasVerifiedCore.Verification.GoldilocksPrime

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

/-- The extracted `mod_inv` returns `a ^ (P - 2) % P`, canonical. -/
theorem mod_inv_correct (a : Std.U64) :
    abras_verified_core.mod_inv a ⦃ r =>
      r.val = a.val ^ (P - 2) % P ∧ r.val < P ⦄ := by
  unfold abras_verified_core.mod_inv
  -- `let i ← GOLDILOCKS_P - 2#u64`: the checked subtraction cannot underflow.
  have hsub : (abras_verified_core.GOLDILOCKS_P - 2#u64) ⦃ i => i.val = P - 2 ⦄ := by
    refine Aeneas.Std.WP.spec_mono
      (Aeneas.Std.WP.spec_of_partialSpec
        (Aeneas.Std.U64.sub_spec (x := abras_verified_core.GOLDILOCKS_P) (y := 2#u64))
        (by
          intro e he
          cases e <;> simp_all only [GOLDILOCKS_P_val]
          all_goals
            have h2 : (2#u64 : Std.U64).val = 2 := by decide
            rw [h2] at he
            exact absurd he (by decide))
        (by simp)) ?_
    intro i hi
    have h2 : (2#u64 : Std.U64).val = 2 := by decide
    rw [hi.1, GOLDILOCKS_P_val, h2]
  refine Aeneas.Std.WP.spec_bind (Pₘ := fun i : Std.U64 => i.val = P - 2) hsub ?_
  intro i hi
  refine Aeneas.Std.WP.spec_mono (mod_pow_correct a i) ?_
  intro r hr
  refine ⟨?_, hr.2⟩
  rw [hr.1, hi]

/-- The extracted `mod_inv`, viewed in `ZMod P`, is `a ^ (P - 2)`. -/
theorem mod_inv_zmod (a : Std.U64) :
    abras_verified_core.mod_inv a ⦃ r =>
      (r.val : ZMod P) = (a.val : ZMod P) ^ (P - 2) ⦄ := by
  refine Aeneas.Std.WP.spec_mono (mod_inv_correct a) ?_
  intro r hr
  rw [hr.1, ZMod.natCast_mod, Nat.cast_pow]

/-- The extracted `mod_inv` is the multiplicative inverse of every nonzero
field element.  Unconditional: `Fact P.Prime` is discharged by
`goldilocks_prime`. -/
theorem mod_inv_zmod_mul_eq_one (a : Std.U64)
    (ha : (a.val : ZMod P) ≠ 0) :
    abras_verified_core.mod_inv a ⦃ r =>
      (a.val : ZMod P) * (r.val : ZMod P) = 1 ⦄ := by
  haveI : Fact P.Prime := ⟨goldilocks_prime⟩
  refine Aeneas.Std.WP.spec_mono (mod_inv_zmod a) ?_
  intro r hr
  rw [hr]
  have h2 : 2 ≤ P := by decide
  calc (a.val : ZMod P) * (a.val : ZMod P) ^ (P - 2)
      = (a.val : ZMod P) ^ 1 * (a.val : ZMod P) ^ (P - 2) := by rw [pow_one]
    _ = (a.val : ZMod P) ^ (1 + (P - 2)) := by rw [← pow_add]
    _ = (a.val : ZMod P) ^ (P - 1) := by
        rw [show 1 + (P - 2) = P - 1 by omega]
    _ = 1 := ZMod.pow_card_sub_one_eq_one ha

end abras_verified_core_verify

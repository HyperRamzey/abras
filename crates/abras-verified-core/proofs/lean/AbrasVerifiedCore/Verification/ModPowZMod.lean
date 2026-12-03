/-
  AbrasVerifiedCore/Verification/ModPowZMod.lean

  The `ZMod P` reading of the extracted `mod_pow` (Tier B: Mathlib).

  `mod_pow_correct` states the result as a `Nat` remainder, `base ^ exp % P`.
  This module restates the same result in Mathlib's `ZMod P`, which is the
  form needed to connect `mod_pow` to the algebraic inverse: the remaining
  step for `mod_inv` is Fermat's little theorem,
  `ZMod.pow_card_sub_one_eq_one : a ≠ 0 → a ^ (P - 1) = 1`, which needs
  `Fact P.Prime`.  That instance is discharged by `goldilocks_prime` in
  `AbrasVerifiedCore/Verification/GoldilocksPrime.lean` (Proth's criterion for
  `2^64 - 2^32 + 1`, checked in the kernel without `native_decide`).
-/

import Mathlib.Data.ZMod.Basic
import AbrasVerifiedCore.Verification.ModPow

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

/-- The extracted `mod_pow`, viewed in `ZMod P`, is `base ^ exp`. -/
theorem mod_pow_zmod (base exp : Std.U64) :
    abras_verified_core.mod_pow base exp ⦃ r =>
      (r.val : ZMod P) = (base.val : ZMod P) ^ exp.val ⦄ := by
  refine Aeneas.Std.WP.spec_mono (mod_pow_correct base exp) ?_
  intro r hr
  rw [hr.1, ZMod.natCast_mod, Nat.cast_pow]

end abras_verified_core_verify

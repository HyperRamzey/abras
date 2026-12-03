/-
  AbrasVerifiedCore/Verification/ModMul.lean

  Machine-checked correctness of the *extracted Rust implementation* of the
  Goldilocks multiplication (`mod_mul` in `crates/abras-verified-core/src/lib.rs`,
  a verbatim copy of `crates/abras-core/src/ntt.rs`):

  * for arbitrary `u64` inputs, the extracted function returns the canonical
    residue `(a * b) % P` with `P = 2^64 - 2^32 + 1`.

  `mod_mul_zmod` is the algebraic reading of the same result: the extracted
  `mod_mul` is multiplication in Mathlib's `ZMod P`.  It completes the
  extracted-level bridge already provided for `mod_pow` (`ModPowZMod.lean`)
  and `mod_inv` (`ModInv.lean`); `MathlibSpec.lean`'s `modAdd_zmod` is the
  `Nat` model, not the extracted function.

  The Rust code widens both operands to `u128`, multiplies, and calls
  `reduce128`; the product of two `u64`s is always below `2^128`, so the
  widened multiplication cannot wrap, and `Verification/Reduce128.lean`
  supplies the reduction step.
-/

import AbrasVerifiedCore.Verification.Reduce128
import Mathlib.Data.ZMod.Basic

open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM ControlFlow Error
open Std.Do
set_option mvcgen.warning false
set_option maxHeartbeats 2000000
set_option maxRecDepth 1000000

namespace abras_verified_core_verify

/-- The extracted `mod_mul` returns `(a * b) % P`, canonical. -/
theorem mod_mul_correct (a b : Std.U64) :
    abras_verified_core.mod_mul a b ⦃ r =>
      r.val = (a.val * b.val) % P ∧ r.val < P ⦄ := by
  unfold abras_verified_core.mod_mul
  step*
  have hi : i.val = a.val := by rw [i_post, U64.cast_U128_val_eq]
  have hi1 : i1.val = b.val := by rw [i1_post, U64.cast_U128_val_eq]
  have hi2 : i2.val = a.val * b.val := by rw [i2_post, hi, hi1]
  simpa [hi2] using reduce128_correct i2

/-- The extracted `mod_mul`, viewed in `ZMod P`, is the product of the
operands.  This is the algebraic form used by field and NTT reasoning. -/
theorem mod_mul_zmod (a b : Std.U64) :
    abras_verified_core.mod_mul a b ⦃ r =>
      (r.val : ZMod P) = (a.val : ZMod P) * (b.val : ZMod P) ⦄ := by
  refine Aeneas.Std.WP.spec_mono (mod_mul_correct a b) ?_
  intro r hr
  rw [hr.1, ZMod.natCast_mod, Nat.cast_mul]

end abras_verified_core_verify

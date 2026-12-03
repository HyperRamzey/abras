/-
  AbrasVerifiedCore/Verification/MathlibSpec.lean

  Tier B: the same Goldilocks arithmetic stated in Mathlib's `ZMod P`.

  This module exists to pin and exercise Mathlib (v4.35.0, rev 56a0058,
  inherited from the Aeneas Lean backend) and to connect the `Nat`-level
  specification used by `Field.lean` to the algebraic statement that
  `mod_add` is addition in the ring `ZMod P`.

  It is deliberately separate from `Field.lean`: the core proofs there are
  Tier A (only `propext` / `Quot.sound` for the arithmetic lemmas), while
  Mathlib's `ZMod` layer is allowed to use classical instances and is checked
  by the gate under the Tier B allowlist.
-/

import Mathlib.Data.ZMod.Basic
import AbrasVerifiedCore.Verification.Field

namespace abras_verified_core_verify

/-- The `Nat`-level sum used as the `mod_add` spec is `ZMod P` addition. -/
theorem modAdd_zmod (a b : Nat) (ha : a < P) (hb : b < P) :
    (a + b) % P = ((a : ZMod P) + (b : ZMod P)).val := by
  haveI : NeZero P := ⟨Nat.ne_of_gt P_pos⟩
  rw [ZMod.val_add, ZMod.val_cast_of_lt ha, ZMod.val_cast_of_lt hb]

end abras_verified_core_verify

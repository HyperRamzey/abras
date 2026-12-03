/-
  AbrasVerifiedCore/Spec/SeedGridModel.lean

  Model-level (`Nat` / `ℚ`) vocabulary for the wave-13 frozen seed formula
  and the room-decoder synthesis grid.

  * `seedNat` is the `Nat` model of `room.rs` `late_bus_seed`:
    `(0x6736_4D45_0000_0001 + slot * 0x9E37_79B9) mod 2^64`.  The stride is
    odd, hence coprime with `2^64` (`seedStride_coprime`), so multiplication
    by it is invertible and distinct `u64` slots have distinct seeds.

  * `gridFreq` is the synthesis bin `k * fs / n` of an `n`-point real FFT at
    sample rate `fs`.

  The theorems over these models (`late_bus_seed_injective`,
  `grid_strictMono`) are declared in `Verification/SeedGrid.lean`: the gate's
  axiom audit only scans `Verification/**`, so audited theorems must live
  there.  Everything here is stated on plain `Nat` / `ℚ`; no extracted
  definition appears in these statements.
-/

import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Data.Nat.Cast.Order.Ring
import Mathlib.Data.Nat.ModEq

set_option maxRecDepth 10000

namespace abras_verified_core_verify

/-! ## The frozen late-bus seed formula -/

/-- The frozen late-bus seed of `slot`, as a natural number modulo `2^64`
(`room.rs` `late_bus_seed`: `0x6736_4D45_0000_0001 + slot * 0x9E37_79B9`,
wrapping `u64`). -/
def seedNat (slot : Nat) : Nat :=
  (0x6736_4D45_0000_0001 + slot * 0x9E37_79B9) % 2 ^ 64

/-- The frozen stride `0x9E37_79B9` is odd, hence coprime with `2^64`. -/
theorem seedStride_coprime : Nat.gcd (2 ^ 64) 0x9E37_79B9 = 1 := by decide

/-! ## The synthesis grid -/

/-- Bin `k` of the `n`-point real-FFT synthesis grid at sample rate `fs`:
`k * fs / n`. -/
def gridFreq (fs : ℚ) (n k : Nat) : ℚ := k * fs / n

end abras_verified_core_verify

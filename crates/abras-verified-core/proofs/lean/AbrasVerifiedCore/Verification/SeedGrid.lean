/-
  AbrasVerifiedCore/Verification/SeedGrid.lean

  Machine-checked correctness of the wave-13 "frozen formula" extractions.

  * `late_bus_seed` (`crates/abras-core/src/room.rs`): one speaker's late-bus
    render seed, `BASE + slot * STRIDE` with `BASE = 0x6736_4D45_0000_0001`,
    `STRIDE = 0x9E37_79B9`, in wrapping `u64` arithmetic.
    `late_bus_seed_spec` proves the extracted code returns exactly the frozen
    formula for every slot of the late bus (`slot.val <= 17` =
    `ROOM_LATE_BUS_CHANNELS`, the production slot order being `0..=17` with
    the LFE slot removed; the bound also keeps the checked `slot * STRIDE`
    from panicking).  Over the `Nat`
    model `seedNat` (`Spec/SeedGridModel.lean`), `late_bus_seed_injective`
    proves the map is injective on `[0, 2^64)`, so distinct slots never share
    a seed.

  * `synth_len` (`crates/abras-core/src/plus.rs`): the synthesis-grid length of
    a room bank (`max (2 * n_ir) (N_SYNTH * scale)`) or of an anechoic bank
    (`N_SYNTH * scale`).  `synth_len_room` / `synth_len_anechoic` prove the
    extracted code returns exactly that.  The production bounds
    (`n_ir.val <= 2^28`, `scale.val <= 8`) keep both checked multiplications
    inside the `usize` range; `scale <= 8` is `sr_scale`'s ceiling at the
    supported 384 kHz sample-rate limit.

  * `grid_strictMono` (`Spec/SeedGridModel.lean`'s `gridFreq`): the synthesis
    grid `k -> k * fs / n` is strictly increasing up to the Nyquist bin.

  The extracted room branch is an explicit `if doubled >= floor` comparison
  (the pinned `CoreModels` has no `Ord::max`), so the proofs step the two
  checked multiplications and the branch directly, with `scalar_tac` / `omega`
  on the production bounds.

  All six declarations below are public and individually audited: the gate
  scans `Verification/**` for every theorem/lemma and cross-checks it against
  the Tier registry, so no helper declaration lives in this file.  Every proof
  is complete and kernel-checked (axiom audit: propext, Classical.choice,
  Quot.sound).
-/

import AbrasVerifiedCore.Extraction
import AbrasVerifiedCore.Spec.SeedGridModel
import AbrasVerifiedCore.Spec.AeneasBridge
import CoreModels
import Aeneas
import Std.Do

open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM ControlFlow Error
open Std.Do

set_option mvcgen.warning false
set_option maxHeartbeats 2000000
set_option maxRecDepth 1000000

namespace abras_verified_core_verify

/-- `N_SYNTH = 16384`: the synthesis grid is `~341 ms` at every supported
sample rate. -/
theorem N_SYNTH_val : abras_verified_core.N_SYNTH.val = 16384 := by
  simp [abras_verified_core.N_SYNTH]

/-- The extracted `late_bus_seed` returns the frozen seed formula
`(0x6736_4D45_0000_0001 + slot * 0x9E37_79B9) % 2^64` for every slot of the
late bus.  Equivalently, `r.val = seedNat slot.val`
(`Spec/SeedGridModel.lean`). -/
theorem late_bus_seed_spec (slot : Std.U64) (h : slot.val ≤ 17) :
    abras_verified_core.late_bus_seed slot ⦃ r =>
      r.val = (0x6736_4D45_0000_0001 + slot.val * 0x9E37_79B9) % 2 ^ 64 ⦄ := by
  unfold abras_verified_core.late_bus_seed
  simp only [bridge.core_u64_wrapping_add_lift]
  step*
  · have hS : abras_verified_core.late_bus_seed.STRIDE.val = 0x9E37_79B9 := by
      simp [abras_verified_core.late_bus_seed.STRIDE]
    simp only [hS]
    scalar_tac
  · have hB : abras_verified_core.late_bus_seed.BASE.val = 0x6736_4D45_0000_0001 := by
      simp [abras_verified_core.late_bus_seed.BASE]
    have hS : abras_verified_core.late_bus_seed.STRIDE.val = 0x9E37_79B9 := by
      simp [abras_verified_core.late_bus_seed.STRIDE]
    rw [r_post]
    simp only [Aeneas.Std.core.num.U64.wrapping_add_val_eq, hB, hS] at i_post ⊢
    simp only [UScalar.size_UScalarTyU64, bridge.U64_size_eq] at ⊢
    rw [i_post]

/-- Distinct `u64` slots never share a seed: since the stride is odd, the map
`slot -> seedNat slot` is injective on `[0, 2^64)`. -/
theorem late_bus_seed_injective (a b : Nat) (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (h : seedNat a = seedNat b) : a = b := by
  unfold seedNat at h
  have hmod :
      (0x6736_4D45_0000_0001 + a * 0x9E37_79B9) ≡
        (0x6736_4D45_0000_0001 + b * 0x9E37_79B9) [MOD 2 ^ 64] := h
  have hmul : a * 0x9E37_79B9 ≡ b * 0x9E37_79B9 [MOD 2 ^ 64] :=
    Nat.ModEq.add_left_cancel' 0x6736_4D45_0000_0001 hmod
  have hcancel : a ≡ b [MOD 2 ^ 64] :=
    Nat.ModEq.cancel_right_of_coprime seedStride_coprime hmul
  exact Nat.ModEq.eq_of_lt_of_lt hcancel ha hb

/-- The extracted `synth_len` for a room bank: the grid is the larger of the
doubled IR length and the anechoic grid. -/
theorem synth_len_room (n_ir scale : Std.Usize)
    (hn : n_ir.val ≤ 2 ^ 28) (hs : scale.val ≤ 8) :
    abras_verified_core.synth_len n_ir true scale ⦃ r =>
      r.val = max (2 * n_ir.val) (abras_verified_core.N_SYNTH.val * scale.val) ⦄ := by
  unfold abras_verified_core.synth_len
  simp only [abras_verified_core.N_SYNTH]
  step*
  · rename_i _ hge
    have hgeNat : (↑floor : Nat) ≤ ↑doubled := hge
    have hN : ((16384#usize : Std.Usize)).val = 16384 := by simp
    rw [hN]
    rw [max_eq_left (by omega)]
    omega
  · rename_i _ hneg
    have hlt : (↑doubled : Nat) < ↑floor := not_le.mp hneg
    have hN : ((16384#usize : Std.Usize)).val = 16384 := by simp
    rw [hN]
    rw [max_eq_right (by omega)]
    omega

/-- The extracted `synth_len` for an anechoic bank: the grid is the fixed
`N_SYNTH * scale`. -/
theorem synth_len_anechoic (n_ir scale : Std.Usize) (hs : scale.val ≤ 8) :
    abras_verified_core.synth_len n_ir false scale ⦃ r =>
      r.val = abras_verified_core.N_SYNTH.val * scale.val ⦄ := by
  unfold abras_verified_core.synth_len
  simp only [abras_verified_core.N_SYNTH]
  step*

/-- The synthesis grid `k -> k * fs / n` is strictly increasing up to the
Nyquist bin `n / 2`. -/
theorem grid_strictMono (fs : ℚ) (n k k' : Nat) (hfs : 0 < fs) (hn : 0 < n)
    (hk : k < k') (_hk' : k' ≤ n / 2) : gridFreq fs n k < gridFreq fs n k' := by
  unfold gridFreq
  have hkn : (k : ℚ) < (k' : ℚ) := by
    rw [Nat.cast_lt]
    exact hk
  have hnq : (0 : ℚ) < (n : ℚ) := by
    rw [Nat.cast_pos]
    exact hn
  exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_right hkn hfs) hnq

end abras_verified_core_verify

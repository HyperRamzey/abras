/-
  AbrasVerifiedCore/Verification/Pose.lean

  Machine-checked algebra of the tracking v2 `Quat` rotation state
  (`crates/abras-core/src/tracking.rs`), wave 13.

  * `normSq_mul`: the Hamilton product is norm-multiplicative (Euler's
    four-square identity), so unit quaternions are closed under `Quat::mul` —
    the invariant `PoseFilter` relies on when it multiplies rotations.
  * `conj_conj`: `Quat::conj` is an involution.
  * `from_ypr_unit`: `Quat::from_yaw_pitch_roll_deg`'s Z-Y-X product
    `qz(yaw) * qy(pitch) * qx(roll)` (the Rust component formulas at
    `tracking.rs:119`, checked numerically against this product) has unit
    norm, so the `.normalized()` step is the identity on its input.

  The model is `Spec/PoseModel.lean`; the Rust side is pinned by
  `tracking.rs` `quaternion_round_trips_and_wraps_without_a_step` and the
  filter sweep tests.  The proofs are `ring` / `Real.sin_sq_add_cos_sq`;
  no extracted definition appears, so the tier is set by the gate's axiom
  probe (`ring` on `ℝ` may pull the Mathlib order/field API).
-/

import AbrasVerifiedCore.Spec.PoseModel
import Mathlib.Tactic.Ring

namespace abras_verified_core_verify

/-- T5. The squared norm is multiplicative: unit quaternions are closed under
the Hamilton product. -/
theorem normSq_mul (q p : QuatR) : normSq (qmul q p) = normSq q * normSq p := by
  simp only [normSq, qmul]
  ring

/-- T6. Conjugation is an involution. -/
theorem conj_conj (q : QuatR) : qconj (qconj q) = q := by
  cases q
  simp [qconj]

/-- T7. The yaw-pitch-roll construction returns a unit quaternion. -/
theorem from_ypr_unit (y p r : ℝ) :
    normSq (qmul (qmul (qz y) (qy p)) (qx r)) = 1 := by
  rw [normSq_mul, normSq_mul, qz_normSq, qy_normSq, qx_normSq]
  ring

end abras_verified_core_verify

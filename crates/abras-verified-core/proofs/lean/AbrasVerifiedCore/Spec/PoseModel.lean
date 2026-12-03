/-
  AbrasVerifiedCore/Spec/PoseModel.lean

  Exact `ℝ` model of the `Quat` algebra in `crates/abras-core/src/tracking.rs`
  (wave 13).  The Rust type is `f64` with `sqrt`/`sin_cos`/`atan2`, outside the
  Aeneas subset; the model states the algebraic laws the filter relies on:

  * `qmul` is the Hamilton product of `Quat::mul` (`tracking.rs:186`);
  * `qconj` is `Quat::conj` (`tracking.rs:180`);
  * `normSq` is the squared norm behind `Quat::norm` (`tracking.rs:157`);
  * `qz`/`qy`/`qx` are the half-angle axis quaternions whose product is
    `Quat::from_yaw_pitch_roll_deg` (`tracking.rs:119`, Z-Y-X order).

  The formulas were checked numerically against the Rust expression before
  statement (`max |qmul(qz,qy,qx) - rust_formula| = 0` over 20k random
  angles).  The audited statements live in `Verification/Pose.lean`.
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

set_option maxRecDepth 10000

namespace abras_verified_core_verify

/-- Unit quaternion `w + xi + yj + zk`, mirroring `tracking.rs::Quat`. -/
structure QuatR where
  re : ℝ
  imI : ℝ
  imJ : ℝ
  imK : ℝ

/-- Hamilton product, exactly the component formulas of `Quat::mul`
(`tracking.rs:186`): `self * rhs` (apply `rhs`, then `self`). -/
def qmul (q p : QuatR) : QuatR :=
  { re := q.re * p.re - q.imI * p.imI - q.imJ * p.imJ - q.imK * p.imK
    imI := q.re * p.imI + q.imI * p.re + q.imJ * p.imK - q.imK * p.imJ
    imJ := q.re * p.imJ - q.imI * p.imK + q.imJ * p.re + q.imK * p.imI
    imK := q.re * p.imK + q.imI * p.imJ - q.imJ * p.imI + q.imK * p.re }

/-- Quaternion conjugate (`Quat::conj`, `tracking.rs:180`). -/
def qconj (q : QuatR) : QuatR := ⟨q.re, -q.imI, -q.imJ, -q.imK⟩

/-- Squared norm behind `Quat::norm` (`tracking.rs:157`). -/
def normSq (q : QuatR) : ℝ := q.re ^ 2 + q.imI ^ 2 + q.imJ ^ 2 + q.imK ^ 2

/-- Half-angle yaw quaternion `Rz(yaw)`. -/
noncomputable def qz (a : ℝ) : QuatR := ⟨Real.cos (a / 2), 0, 0, Real.sin (a / 2)⟩

/-- Half-angle pitch quaternion `Ry(pitch)`. -/
noncomputable def qy (a : ℝ) : QuatR := ⟨Real.cos (a / 2), 0, Real.sin (a / 2), 0⟩

/-- Half-angle roll quaternion `Rx(roll)`. -/
noncomputable def qx (a : ℝ) : QuatR := ⟨Real.cos (a / 2), Real.sin (a / 2), 0, 0⟩

/-- Each half-angle axis quaternion is a unit quaternion. -/
theorem qz_normSq (a : ℝ) : normSq (qz a) = 1 := by
  have h := Real.sin_sq_add_cos_sq (a / 2)
  simp only [normSq, qz, pow_two] at h ⊢
  linarith

theorem qy_normSq (a : ℝ) : normSq (qy a) = 1 := by
  have h := Real.sin_sq_add_cos_sq (a / 2)
  simp only [normSq, qy, pow_two] at h ⊢
  linarith

theorem qx_normSq (a : ℝ) : normSq (qx a) = 1 := by
  have h := Real.sin_sq_add_cos_sq (a / 2)
  simp only [normSq, qx, pow_two] at h ⊢
  linarith

end abras_verified_core_verify

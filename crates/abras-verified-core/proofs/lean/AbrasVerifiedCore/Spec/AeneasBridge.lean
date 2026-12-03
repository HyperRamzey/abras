/-
  AbrasVerifiedCore/Spec/AeneasBridge.lean

  Bridges between the hax `CoreModels` primitives used by the extracted code
  and Aeneas's `Std` primitives that the `step` tactic knows how to reason
  about, plus the final conditional of `reduce128` factored out of the main
  correctness proof.

  These lemmas are infrastructure, not part of the audited correctness
  registry: they live outside `Verification/` and are consumed by
  `Verification/Reduce128.lean`.  Their axiom footprint still shows up in
  `#print axioms` of the headline theorems.
-/

import AbrasVerifiedCore.Spec.GoldilocksModel

open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM ControlFlow Error
open Std.Do
set_option mvcgen.warning false
set_option maxHeartbeats 2000000
set_option maxRecDepth 1000000

namespace abras_verified_core_verify.bridge

open abras_verified_core_verify

/-! ## Bridging the `CoreModels` primitives to Aeneas's `Std` primitives

`hax` extracts `u64::overflowing_sub` to `CoreModels.core.num.U64.overflowing_sub`,
whose body is `ok (CoreModels.uoverflowing_sub x y)`.  Aeneas's `step` tactic knows
`UScalar.overflowing_sub`, so we rewrite the former to the latter once here. -/

theorem uoverflowing_sub_eq {ty : UScalarTy} (x y : UScalar ty) :
    CoreModels.uoverflowing_sub x y = UScalar.overflowing_sub x y := by
  unfold CoreModels.uoverflowing_sub UScalar.overflowing_sub
  simp only [UScalar.val, BitVec.usubOverflow]

/-- `hax`'s `u64::overflowing_sub` is Aeneas's pure `U64.overflowing_sub` lifted
into `RustM`, for which `step` has a built-in specification. -/
theorem core_u64_overflowing_sub_lift (x y : Std.U64) :
    CoreModels.core.num.U64.overflowing_sub x y
      = lift (Aeneas.Std.core.num.U64.overflowing_sub x y) := by
  unfold CoreModels.core.num.U64.overflowing_sub
    CoreModels.rust_primitives.arithmetic.overflowing_sub_u64
  rw [uoverflowing_sub_eq]
  rfl

theorem core_u64_overflowing_add_lift (x y : Std.U64) :
    CoreModels.core.num.U64.overflowing_add x y
      = lift (Aeneas.Std.core.num.U64.overflowing_add x y) := rfl

theorem core_u64_wrapping_sub_lift (x y : Std.U64) :
    CoreModels.core.num.U64.wrapping_sub x y
      = lift (Aeneas.Std.core.num.U64.wrapping_sub x y) := rfl

theorem core_u64_wrapping_add_lift (x y : Std.U64) :
    CoreModels.core.num.U64.wrapping_add x y
      = lift (Aeneas.Std.core.num.U64.wrapping_add x y) := rfl

/-- Eliminate a pure tuple-destructuring `let`.  Aeneas leaves these in the
program when a Rust `let (a, b) = e;` is stepped monadically; the bound names
shadow any hypotheses of the same name, so we must reduce the `let` itself. -/
theorem let_prod {α β γ : Type} (p : α × β) (f : α → β → γ) :
    (let (a, b) := p; f a b) = f p.1 p.2 := rfl

/-- Two-output specification for `u64::overflowing_add`, with the pair result
decomposed in the binder.

`step`'s auto-generated spec for `overflowing_add` exposes the pair as a single
output; stepping `let (r2, carry2) ← overflowing_add x y` then leaves the pure
destructuring `let (r2, carry2) := (r2, carry2)` in the goal, and the
whole-triple `change` that would remove it makes the kernel loop
(`deep recursion detected`).  Written with `⦃ a b => ... ⦄` instead, `step with
core_u64_overflowing_add_pair as ⟨a, b, h⟩` introduces the two components
directly, so no pair-`let` survives.

The statement also avoids an `if` in the post: the auto-generated spec's ite
post goes through the `prepare_intro_outputs` normalizer and its proof term
alone re-triggers the same kernel loop. -/
theorem core_u64_overflowing_add_pair (x y : Std.U64) :
    lift (Aeneas.Std.core.num.U64.overflowing_add x y) ⦃ a b =>
      (x.val + y.val > UScalar.max UScalarTy.U64 →
        a.val + UScalar.size UScalarTy.U64 = x.val + y.val ∧ b = true) ∧
      (¬ x.val + y.val > UScalar.max UScalarTy.U64 →
        a.val = x.val + y.val ∧ b = false) ⦄ := by
  refine Aeneas.Std.WP.spec_mono
    (Aeneas.Std.core.num.U64.overflowing_add_eq.step_spec x y) ?_
  rintro ⟨a, b⟩ h
  simp only [Aeneas.Std.WP.uncurry'_pair] at h ⊢
  by_cases hc : x.val + y.val > UScalar.max UScalarTy.U64
  · rw [ite_eq_left hc] at h
    exact ⟨fun _ => h, fun h' => absurd hc h'⟩
  · rw [ite_eq_right hc] at h
    exact ⟨fun h' => absurd h' hc, fun _ => h⟩

/-! ## `U64` size and bounds -/

theorem u64_size_eq : UScalar.size UScalarTy.U64 = 2 ^ 64 := by
  rw [UScalar.size_UScalarTyU64]
  simp [U64.size, U64.numBits, UScalarTy.U64_numBits_eq]

theorem U64_size_eq : U64.size = 2 ^ 64 := by
  simp [U64.size, U64.numBits, UScalarTy.U64_numBits_eq]

theorem u64_max_eq : UScalar.max UScalarTy.U64 = 2 ^ 64 - 1 := by
  rw [UScalar.max_UScalarTy_U64_eq]
  simp [U64.max, U64.numBits, UScalarTy.U64_numBits_eq]

theorem u64_bounds (x : Std.U64) : x.val < 2 ^ 64 := by
  simpa [UScalarTy.U64_numBits_eq] using x.hBounds

/-! ## The final conditional of `reduce128`

At the end of `reduce128` the accumulated value `v` is known to equal the
model's `resOf x`.  The extracted code then performs one conditional
subtraction of `P`.  This lemma isolates that step so the six carry/borrow
branches of the main proof can close with the same argument. -/

theorem reduce128_final (x : Nat) (hx : x < 2 ^ 128) (v : Std.U64)
    (hv : v.val = abras_verified_core_verify.goldilocks.resOf x) :
    (if v >= abras_verified_core.GOLDILOCKS_P
     then v - abras_verified_core.GOLDILOCKS_P
     else ok v) ⦃ r =>
      r.val = x % abras_verified_core_verify.P ∧
      r.val < abras_verified_core_verify.P ⦄ := by
  step*
  · -- `v >= P`: the result is `v - P`
    rename_i hge
    have hge' : abras_verified_core_verify.P ≤ v.val := by
      simpa only [ge_iff_le, UScalar.le_equiv,
        abras_verified_core_verify.GOLDILOCKS_P_val] using r_post1
    have hr' : r.val = v.val - abras_verified_core_verify.P := by
      rw [r_post, abras_verified_core_verify.GOLDILOCKS_P_val]
    have hresge : abras_verified_core_verify.goldilocks.resOf x ≥
        abras_verified_core_verify.P := by
      rw [← hv]
      exact hge'
    have hred : abras_verified_core_verify.goldilocks.reduce128 x =
        abras_verified_core_verify.goldilocks.resOf x -
          abras_verified_core_verify.P := by
      unfold abras_verified_core_verify.goldilocks.reduce128
      rw [ite_eq_left hresge]
    constructor
    · rw [hr', hv, ← hred]
      exact abras_verified_core_verify.goldilocks.reduce128_spec x hx
    · have hlt64 : v.val < 2 ^ 64 := by
        rw [hv]
        exact abras_verified_core_verify.goldilocks.resOf_lt x hx
      have h2P : 2 ^ 64 < 2 * abras_verified_core_verify.P := by
        have := abras_verified_core_verify.goldilocks.P_gt_two63
        omega
      omega
  · -- `v < P`: the result is `v`
    rename_i hlt
    have hlt' : v.val < abras_verified_core_verify.P := by
      simp only [ge_iff_le, UScalar.le_equiv,
        abras_verified_core_verify.GOLDILOCKS_P_val] at hlt
      omega
    have hreslt : abras_verified_core_verify.goldilocks.resOf x <
        abras_verified_core_verify.P := by
      rw [← hv]
      exact hlt'
    have hred : abras_verified_core_verify.goldilocks.reduce128 x =
        abras_verified_core_verify.goldilocks.resOf x := by
      unfold abras_verified_core_verify.goldilocks.reduce128
      rw [ite_eq_right (by omega)]
    constructor
    · rw [hv, ← hred]
      exact abras_verified_core_verify.goldilocks.reduce128_spec x hx
    · rw [hv]
      exact hreslt

end abras_verified_core_verify.bridge

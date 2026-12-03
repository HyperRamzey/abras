/-
  AbrasVerifiedCore/Spec/ValidationModel.lean

  Model-level (`List String` / `ℚ`) specifications for the two
  `profile_bundle` v2 refusal rules:

  * `missing` is the set difference `required \ present` computed by
    `missing_custom_keys` (`profile_bundle.rs:1266`): the keys a
    `profile: "custom"` snapshot must state but does not.  The Rust side is
    pinned by `profile_bundle_contract.rs`; this model states exactly the rule
    those tests assert.
  * `radiusOk` is the SOFA head-radius guard `(30.0..=150.0).contains(&mm)`
    (`check_radius_mm`, `profile_bundle.rs:1401`), over `ℚ` so the boundary
    arithmetic is exact (the Rust side is `f64` and test-pinned).

  The statements the gate audits live in `Verification/Validation.lean`.
-/

import Mathlib.Tactic.NormNum

set_option maxRecDepth 10000

namespace abras_verified_core_verify

/-- The required keys absent from the snapshot: `required.iter().filter(|key|
!plus_map.contains_key(key))` (`profile_bundle.rs:1266`), modelled as a list
filter over `String` membership. -/
def missing (req present : List String) : List String :=
  req.filter (fun k => decide (k ∉ present))

/-- Membership in `missing` is exactly "required and absent". -/
theorem mem_missing_iff {req present : List String} {k : String} :
    k ∈ missing req present ↔ k ∈ req ∧ k ∉ present := by
  unfold missing
  rw [List.mem_filter]
  constructor
  · rintro ⟨hmem, hdec⟩
    exact ⟨hmem, of_decide_eq_true hdec⟩
  · rintro ⟨hmem, hnot⟩
    exact ⟨hmem, decide_eq_true hnot⟩

/-- The SOFA head-radius guard: the closed interval `30..=150` millimetres. -/
def radiusOk (r : ℚ) : Prop := (30 : ℚ) ≤ r ∧ r ≤ 150

end abras_verified_core_verify

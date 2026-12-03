/-
  AbrasVerifiedCore/Verification/Validation.lean

  Machine-checked statements of the `profile_bundle` v2 refusal rules
  (wave 13).  The Rust predicates are `serde_json::Value` presence checks and
  `f64` comparisons, outside the Aeneas subset; the model in
  `Spec/ValidationModel.lean` states the rule, and the Rust side is pinned by
  `profile_bundle_contract.rs`
  (`custom_profile_requires_the_full_snapshot_and_names_what_is_missing`,
  `sidecar_itd_radius_outside_30_to_150_is_refused`).

  * `missing_keys_sound`: every key the refusal names is required and absent.
  * `missing_keys_complete`: every required-and-absent key is named — the
    error message lists all of them, not a prefix.
  * `radius_ok_iff` / `radius_boundaries`: the guard is exactly the closed
    interval `30..=150` mm; both boundaries are accepted and 29.9 / 150.1 are
    refused.  The Rust fixtures (`itd_radius_29` / `itd_radius_151`, i.e. 29
    and 151 mm) are refused by the same guard.

  Everything here is pure `List`/`ℚ` reasoning (`simp`, `norm_num`); no
  extracted definition is involved.  The measured tiers are A for the three
  constructive theorems and B for `radius_boundaries` (Mathlib's ℚ `norm_num`
  evaluation pulls `Classical.choice`), matching the gate registry.
-/

import AbrasVerifiedCore.Spec.ValidationModel

namespace abras_verified_core_verify

/-- T1. Every reported missing key is required and absent from the snapshot. -/
theorem missing_keys_sound {req present : List String} {k : String}
    (h : k ∈ missing req present) : k ∈ req ∧ k ∉ present :=
  mem_missing_iff.mp h

/-- T2. Every required-and-absent key is reported: the refusal names exactly
the set difference, so an incomplete custom snapshot cannot slip through. -/
theorem missing_keys_complete {req present : List String} {k : String}
    (hk : k ∈ req) (hp : k ∉ present) : k ∈ missing req present :=
  mem_missing_iff.mpr ⟨hk, hp⟩

/-- T3. The radius guard is exactly the closed interval `30..=150` mm. -/
theorem radius_ok_iff (r : ℚ) : radiusOk r ↔ (30 : ℚ) ≤ r ∧ r ≤ 150 :=
  Iff.rfl

/-- T4. Both boundaries are accepted; 29.9 and 150.1 are refused. -/
theorem radius_boundaries :
    radiusOk 30 ∧ radiusOk 150 ∧ ¬ radiusOk (299 / 10) ∧ ¬ radiusOk (1501 / 10) := by
  norm_num [radiusOk]

end abras_verified_core_verify

/-
  AbrasVerifiedCore/Verification/Butterfly.lean

  Machine-checked correctness of the *extracted Rust implementation* of the
  radix-2 Cooley-Tukey butterfly (`butterfly` in
  `crates/abras-verified-core/src/lib.rs`, a verbatim copy of
  `crates/abras-core/src/ntt.rs`), plus the `Nat`-model algebra of the
  size-2 forward/inverse NTT pipeline.

  * `butterfly_fst_spec`: for canonical `u`, `v`, `w`, the extracted
    function's first output is `(u + v*w) % P`.
  * `butterfly_snd_spec`: its second output is `(u + (P - (v*w) % P)) % P`.
  * `butterfly_inverse_general`: over the model, summing and differencing
    the two outputs and scaling by `2^{-1}` recovers `u` and `v*w`; this is
    the `n^{-1}` step `NttPlan::inverse` performs, and the `w = 1` instance
    is the handwritten `butterfly_inverse_fst` / `butterfly_inverse_snd`.
  * `ntt2_roundtrip`: forward then inverse (butterfly with twiddle `1` plus
    the `n^{-1}` scaling) is the identity on canonical field elements.

  `Spec/ButterflyModel.lean` carries the definitions and the pure `Nat`
  lemmas (`modAdd_spec`, `modSub_spec`, `modMul_spec`, `inv2_mul_two`); this
  file adds the bridge to the extracted kernel.

  The bridge is composed explicitly with `Aeneas.Std.WP.spec_bind` over
  `mod_mul_correct` (`Verification/ModMul.lean`) and `mod_add_correct` /
  `mod_sub_correct` (`Verification/Field.lean`).  A `step` wrapper is not
  usable here: `mod_add_correct` and `mod_sub_correct` carry the
  canonical-input hypotheses, which a closed `[step]` lemma cannot supply;
  the composition below discharges them from `hu` and the `mod_mul`
  postcondition (`ht.2`), exactly the canonicality the Rust transform
  maintains.

  The extracted statements use the `Std.Do` triple style of
  `Verification/Field.lean`, not `.ok`: their statements are about the
  Aeneas/hax-generated definitions, whose generated `OfNat U64` literals
  already carry `Classical.choice` (hence Tier B), while the model
  theorems are constructive `Nat` reasoning (Tier A).
-/

import AbrasVerifiedCore.Extraction
import CoreModels
import Aeneas
import Std.Do
import AbrasVerifiedCore.Verification.Field
import AbrasVerifiedCore.Verification.ModMul
import AbrasVerifiedCore.Spec.ButterflyModel

open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM ControlFlow Error
open Std.Do
set_option mvcgen.warning false
set_option maxHeartbeats 2000000
set_option maxRecDepth 1000000

namespace abras_verified_core_verify

/-- T1. The extracted butterfly's first output is `u + v*w` in the field. -/
theorem butterfly_fst_spec (u v w : Std.U64)
    (hu : u.val < P) (hv : v.val < P) (hw : w.val < P) :
    abras_verified_core.butterfly u v w ⦃ r =>
      r.1.val = (u.val + v.val * w.val) % P ⦄ := by
  unfold abras_verified_core.butterfly
  refine Aeneas.Std.WP.spec_bind
    (Pₘ := fun t : Std.U64 => t.val = (v.val * w.val) % P ∧ t.val < P)
    (mod_mul_correct v w) ?_
  intro t ht
  refine Aeneas.Std.WP.spec_bind
    (Pₘ := fun i : Std.U64 => i.val = (u.val + t.val) % P ∧ i.val < P)
    (mod_add_correct u t hu ht.2) ?_
  intro i hi
  refine Aeneas.Std.WP.spec_bind
    (Pₘ := fun i1 : Std.U64 => i1.val = (u.val + (P - t.val)) % P ∧ i1.val < P)
    (mod_sub_correct u t hu ht.2) ?_
  intro i1 hi1
  simp only [Aeneas.Std.WP.spec_ok]
  have h : (u.val + (v.val * w.val) % P) % P = (u.val + v.val * w.val) % P := by
    rw [Nat.add_mod u.val (v.val * w.val) P, Nat.mod_eq_of_lt hu]
  rw [hi.1, ht.1]
  exact h

/-- T2. The extracted butterfly's second output is `u - v*w` in the field. -/
theorem butterfly_snd_spec (u v w : Std.U64)
    (hu : u.val < P) (hv : v.val < P) (hw : w.val < P) :
    abras_verified_core.butterfly u v w ⦃ r =>
      r.2.val = (u.val + (P - (v.val * w.val) % P)) % P ⦄ := by
  unfold abras_verified_core.butterfly
  refine Aeneas.Std.WP.spec_bind
    (Pₘ := fun t : Std.U64 => t.val = (v.val * w.val) % P ∧ t.val < P)
    (mod_mul_correct v w) ?_
  intro t ht
  refine Aeneas.Std.WP.spec_bind
    (Pₘ := fun i : Std.U64 => i.val = (u.val + t.val) % P ∧ i.val < P)
    (mod_add_correct u t hu ht.2) ?_
  intro i hi
  refine Aeneas.Std.WP.spec_bind
    (Pₘ := fun i1 : Std.U64 => i1.val = (u.val + (P - t.val)) % P ∧ i1.val < P)
    (mod_sub_correct u t hu ht.2) ?_
  intro i1 hi1
  simp only [Aeneas.Std.WP.spec_ok]
  rw [hi1.1, ht.1]

/-- T3. Recombining the butterfly outputs (sum and difference) and scaling
by `2^{-1}` recovers `u` and the twiddled operand `t = v*w`.  Unconditional
in `w` by design: the butterfly folds the twiddle into the second output, so
the recovered second component is `v*w`, not `v`. -/
theorem butterfly_inverse_general (u v w : Nat)
    (hu : u < P) (hv : v < P) (hw : w < P) :
    let t := modMul v w
    let a := modAdd u t
    let b := modSub u t
    modMul (modAdd a b) inv2 = u ∧ modMul (modSub a b) inv2 = t := by
  dsimp only
  have ht : modMul v w < P := modMul_lt hv hw
  exact ⟨butterfly_inverse_fst u (modMul v w) hu ht,
    butterfly_inverse_snd u (modMul v w) hu ht⟩

/-- T4. Forward then inverse (butterfly with twiddle `1` plus the `n^{-1}`
scaling) is the identity on canonical field elements. -/
theorem ntt2_roundtrip (x0 x1 : Nat) (h0 : x0 < P) (h1 : x1 < P) :
    intt2 (ntt2 x0 x1) = (x0, x1) := by
  have hb : ntt2 x0 x1 = (modAdd x0 x1, modSub x0 x1) := by
    unfold ntt2 butterfly
    dsimp only
    rw [modMul_one h1]
  rw [hb]
  unfold intt2
  dsimp only
  exact Prod.ext (butterfly_inverse_fst x0 x1 h0 h1)
    (butterfly_inverse_snd x0 x1 h0 h1)

end abras_verified_core_verify

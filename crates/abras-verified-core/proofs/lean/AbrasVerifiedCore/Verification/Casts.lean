/-
  AbrasVerifiedCore/Verification/Casts.lean

  Machine-checked correctness of the *extracted Rust implementation* of the
  signed/unsigned boundary casts (`i64_to_field` and `field_to_i128` in
  `crates/abras-verified-core/src/lib.rs`, verbatim copies of
  `crates/abras-core/src/ntt.rs`):

  * `i64_to_field_correct`: for every `i64 v`, the extracted function returns
    the canonical Goldilocks residue of `v`, i.e. `r < P` and
    `(r : ZMod P) = (v : ZMod P)`.  No precondition: the Rust code handles
    both signs internally (`v >= 0` reduces directly, `v < 0` negates in
    `i128`, reduces the magnitude and returns `P - mag`).
  * `field_to_i128_correct`: for a *canonical* field element `v < P`, the
    extracted function returns the balanced signed representative:
    `(r : ZMod P) = (v : ZMod P)` and `-(P/2) <= r <= P/2`.

  The hypothesis `v.val < P` in the second theorem is explicit, not a silent
  weakening: `field_to_i128` is total on all `u64`, and the congruence holds
  unconditionally, but the balanced-range conclusion is false for
  non-canonical inputs (e.g. `v = P` maps to `0`, and a `v` near `2^64 - 1`
  maps above `P/2`).  `v < P` is exactly the canonical-element invariant the
  function documents and that `mod_add`/`mod_mul`/`mod_pow` establish.

  Proof notes: `i64_to_field` steps the sign split with the scalar cast
  bounds (`IScalar.cast_inBounds_spec` into `i128`, `IScalar.neg_step` for
  the magnitude, whose only failure case `i128::MIN` is unreachable from an
  `i64`, and `U64.sub_spec` for `P - mag`, whose underflow case is excluded
  by `mag < P`).  `field_to_i128` steps the `P / 2` division with
  `UScalar.div_spec` and the final subtraction with `I128.sub_spec`, whose
  overflow conditions reduce to `i64`-range arithmetic.  The half-integer
  identity `2 * (P / 2) + 1 = P` (P odd) is checked once by `decide`-backed
  `omega` and carries the lower bound in the negative branch.
-/

import AbrasVerifiedCore.Verification.Field
import AbrasVerifiedCore.Verification.ModPowZMod

open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM ControlFlow Error
open Std.Do
set_option mvcgen.warning false
set_option maxHeartbeats 2000000
set_option maxRecDepth 10000000

namespace abras_verified_core_verify

open abras_verified_core_verify.bridge
open abras_verified_core_verify.goldilocks

/-- The extracted `i64_to_field` maps any `i64` to the canonical Goldilocks
residue of its integer value. -/
theorem i64_to_field_correct (v : Std.I64) :
    abras_verified_core.i64_to_field v ⦃ r =>
      r.val < P ∧ (r.val : ZMod P) = (v.val : ZMod P) ⦄ := by
  unfold abras_verified_core.i64_to_field
  by_cases hv : v >= 0#i64
  · rw [ite_eq_left hv]
    have h0 : ((0#i64 : Std.I64).val : Int) = 0 := by decide
    have hvge : 0 ≤ v.val := by
      have h : (0#i64 : Std.I64) ≤ v := hv
      have h' := (IScalar.le_equiv (0#i64) v).1 h
      omega
    have hmax : v.val ≤ ((UScalar.max UScalarTy.U64 : Nat) : Int) := by
      have h := v.hBounds
      scalar_tac
    refine Aeneas.Std.WP.spec_bind (Pₘ := fun i : Std.U64 => (i.val : Int) = v.val) ?_ ?_
    · exact IScalar.hcast_inBounds_spec UScalarTy.U64 v ⟨hvge, hmax⟩
    · intro i hi
      have hPne : abras_verified_core.GOLDILOCKS_P.val ≠ 0 := by
        rw [GOLDILOCKS_P_val]
        exact Nat.ne_of_gt P_pos
      refine Aeneas.Std.WP.spec_mono
        (Aeneas.Std.UScalar.rem_spec (ty := UScalarTy.U64) i
          (y := abras_verified_core.GOLDILOCKS_P) hPne) ?_
      intro r hr
      have hr' : r.val = i.val % P := by
        rw [← GOLDILOCKS_P_val]
        exact hr
      refine ⟨?_, ?_⟩
      · rw [hr']
        exact Nat.mod_lt _ P_pos
      · rw [hr', ZMod.natCast_mod]
        rw [← hi, Int.cast_natCast]
  · rw [ite_eq_right hv]
    have hvlt : v.val < 0 := by
      have h : ¬ (0#i64 : Std.I64) ≤ v := hv
      have h' : ¬ ((0#i64 : Std.I64).val : Int) ≤ v.val := by
        intro hle
        exact h ((IScalar.le_equiv (0#i64) v).2 hle)
      have h0 : ((0#i64 : Std.I64).val : Int) = 0 := by decide
      omega
    have hb128 : IScalar.min IScalarTy.I128 ≤ v.val ∧ v.val ≤ IScalar.max IScalarTy.I128 := by
      have h := v.hBounds
      constructor <;> scalar_tac
    refine Aeneas.Std.WP.spec_bind (Pₘ := fun i : Std.I128 => (i.val : Int) = v.val) ?_ ?_
    · exact IScalar.cast_inBounds_spec IScalarTy.I128 v hb128
    · intro i hi
      refine Aeneas.Std.WP.spec_bind (Pₘ := fun i1 : Std.I128 => (i1.val : Int) = -(i.val)) ?_ ?_
      · refine Aeneas.Std.WP.spec_of_partialSpec (HNeg.hNeg.step i) ?_ (by simp)
        intro e he
        cases e with
        | panic =>
            exfalso
            have hvlow := v.hBounds.1
            rw [IScalarTy.I64_numBits_eq] at hvlow
            rw [hi, IScalar.min_IScalarTy_I128_eq, I128.min_eq] at he
            omega
        | _ => exact he
      · intro i1 hi1
        have hb64 : 0 ≤ i1.val ∧ i1.val ≤ ((UScalar.max UScalarTy.U64 : Nat) : Int) := by
          rw [hi1, hi]
          constructor <;> scalar_tac
        refine Aeneas.Std.WP.spec_bind (Pₘ := fun i2 : Std.U64 => (i2.val : Int) = i1.val) ?_ ?_
        · exact IScalar.hcast_inBounds_spec UScalarTy.U64 i1 hb64
        · intro i2 hi2
          have hPne : abras_verified_core.GOLDILOCKS_P.val ≠ 0 := by
            rw [GOLDILOCKS_P_val]
            exact Nat.ne_of_gt P_pos
          refine Aeneas.Std.WP.spec_bind (Pₘ := fun mag : Std.U64 =>
            mag.val = i2.val % P ∧ mag.val < P) ?_ ?_
          · refine Aeneas.Std.WP.spec_mono
              (Aeneas.Std.UScalar.rem_spec (ty := UScalarTy.U64) i2
                (y := abras_verified_core.GOLDILOCKS_P) hPne) ?_
            intro z hz
            have hz' : z.val = i2.val % P := by
              rw [← GOLDILOCKS_P_val]
              exact hz
            exact ⟨hz', by rw [hz']; exact Nat.mod_lt _ P_pos⟩
          · intro mag hmag
            rcases hmag with ⟨hmag', hmag_lt⟩
            have hi2v : (i2.val : ZMod P) = -(v.val : ZMod P) := by
              rw [← Int.cast_natCast (R := ZMod P) i2.val, hi2, hi1, hi, Int.cast_neg]
            have hmagZ : (mag.val : ZMod P) = -(v.val : ZMod P) := by
              rw [hmag', ZMod.natCast_mod, hi2v]
            by_cases hm : mag = 0#u64
            · rw [ite_eq_left hm]
              simp only [Aeneas.Std.WP.spec_ok]
              have h0u : (0#u64 : Std.U64).val = 0 := by decide
              have hmag0 : mag.val = 0 := by rw [hm]; exact h0u
              have hv0 : (v.val : ZMod P) = 0 := by
                have hz : (mag.val : ZMod P) = 0 := by rw [hmag0]; simp
                rw [hmagZ] at hz
                exact neg_eq_zero.mp hz
              refine ⟨?_, ?_⟩
              · rw [h0u]; exact P_pos
              · rw [h0u, hv0]; simp
            · rw [ite_eq_right hm]
              refine Aeneas.Std.WP.spec_mono
                (Aeneas.Std.WP.spec_of_partialSpec
                  (Aeneas.Std.U64.sub_spec
                    (x := abras_verified_core.GOLDILOCKS_P) (y := mag)) ?_ (by simp)) ?_
              · intro e he
                cases e with
                | panic =>
                    exfalso
                    rw [GOLDILOCKS_P_val] at he
                    have h : (mag.val : Int) < (P : Int) := by exact_mod_cast hmag_lt
                    omega
                | _ => exact he
              · intro r hr
                rcases hr with ⟨hr1, _hr2⟩
                rw [GOLDILOCKS_P_val] at hr1
                have h0u : (0#u64 : Std.U64).val = 0 := by decide
                have hmag0 : mag.val ≠ 0 := by
                  intro h
                  apply hm
                  rw [UScalar.eq_equiv]
                  rw [h]
                  exact h0u.symm
                have hmagpos : 0 < mag.val := Nat.pos_of_ne_zero hmag0
                refine ⟨?_, ?_⟩
                · omega
                · have hPz : (P : ZMod P) = 0 := ZMod.natCast_self P
                  have hr1n : r.val = P - mag.val := by omega
                  rw [hr1n, Nat.cast_sub (le_of_lt hmag_lt), hPz, zero_sub, hmagZ, neg_neg]

/-- The extracted `field_to_i128` maps a canonical field element `v < P` to its
balanced signed representative, congruent to `v` and within `[-(P/2), P/2]`. -/
theorem field_to_i128_correct (v : Std.U64) (hv : v.val < P) :
    abras_verified_core.field_to_i128 v ⦃ r =>
      (r.val : ZMod P) = (v.val : ZMod P) ∧
      -((P / 2 : Nat) : Int) ≤ r.val ∧ r.val ≤ ((P / 2 : Nat) : Int) ⦄ := by
  unfold abras_verified_core.field_to_i128
  have h2v : (2#u64 : Std.U64).val = 2 := by decide
  obtain ⟨half, hhalf, hhalfval⟩ :=
    Aeneas.Std.UScalar.div_spec (ty := UScalarTy.U64)
      abras_verified_core.GOLDILOCKS_P (y := 2#u64) (by rw [h2v]; decide)
  rw [hhalf]
  simp only [bind_ok]
  have hhalf' : half.val = P / 2 := by
    rw [hhalfval, GOLDILOCKS_P_val, h2v]
  have hbnd : ((v.val : Nat) : Int) ≤ IScalar.max IScalarTy.I128 := by
    have h := v.hBounds
    scalar_tac
  by_cases hle : v <= half
  · rw [ite_eq_left hle]
    simp only [Aeneas.Std.WP.spec_ok]
    have hvle : v.val ≤ P / 2 := by
      have h := (UScalar.le_equiv v half).1 hle
      rw [hhalf'] at h
      exact h
    have hval : ((UScalar.hcast IScalarTy.I128 v).val : Int) = (v.val : Int) := by
      have h := UScalar.hcast_inBounds_spec IScalarTy.I128 v hbnd
      simpa only [Aeneas.Std.lift, Aeneas.Std.WP.spec_ok] using h
    refine ⟨?_, ?_, ?_⟩
    · rw [hval, Int.cast_natCast]
    · rw [hval]
      have hv0 : (0 : Int) ≤ (v.val : Int) := by exact_mod_cast Nat.zero_le v.val
      have hp2 : (0 : Int) ≤ ((P / 2 : Nat) : Int) := by exact_mod_cast Nat.zero_le (P / 2)
      omega
    · rw [hval]
      exact_mod_cast hvle
  · rw [ite_eq_right hle]
    have hvgt : P / 2 < v.val := by
      have h : ¬ v.val ≤ half.val := by
        intro h
        exact hle ((UScalar.le_equiv v half).2 h)
      rw [hhalf'] at h
      omega
    refine Aeneas.Std.WP.spec_bind (Pₘ := fun i : Std.I128 => (i.val : Int) = (v.val : Int)) ?_ ?_
    · exact UScalar.hcast_inBounds_spec IScalarTy.I128 v hbnd
    · intro i hi
      have hbndP : ((abras_verified_core.GOLDILOCKS_P.val : Nat) : Int) ≤ IScalar.max IScalarTy.I128 := by
        rw [GOLDILOCKS_P_val]
        have hP : (P : Int) < 2 ^ 64 := by exact_mod_cast P_lt_two64
        have hmax : IScalar.max IScalarTy.I128 = 170141183460469231731687303715884105727 := by
          rw [IScalar.max_IScalarTy_I128_eq, I128.max_eq]
        rw [hmax]; omega
      refine Aeneas.Std.WP.spec_bind (Pₘ := fun i1 : Std.I128 => (i1.val : Int) = (P : Int)) ?_ ?_
      · have h := UScalar.hcast_inBounds_spec IScalarTy.I128 abras_verified_core.GOLDILOCKS_P hbndP
        simpa only [Aeneas.Std.lift, Aeneas.Std.WP.spec_ok, GOLDILOCKS_P_val] using h
      · intro i1 hi1
        refine Aeneas.Std.WP.spec_mono
          (Aeneas.Std.WP.spec_of_partialSpec
            (Aeneas.Std.I128.sub_spec (x := i) (y := i1)) ?_ (by simp)) ?_
        · intro e he
          cases e with
          | panic =>
              exfalso
              have hmin : I128.min = -(2 ^ 127) := by
                rw [I128.min_eq]; norm_num
              have hmax : I128.max = 2 ^ 127 - 1 := by
                rw [I128.max_eq]; norm_num
              simp only [hmin, hmax] at he
              rw [hi, hi1] at he
              have hv64 : (v.val : Int) < 2 ^ 64 := by
                have h := v.hBounds
                rw [UScalarTy.U64_numBits_eq] at h
                exact_mod_cast h
              have hP : (P : Int) < 2 ^ 64 := by exact_mod_cast P_lt_two64
              have hv0 : (0 : Int) ≤ (v.val : Int) := by exact_mod_cast Nat.zero_le v.val
              omega
          | _ => exact he
        · intro r hr
          have hr1 : (r.val : Int) = (i.val : Int) - (i1.val : Int) := hr
          rw [hi, hi1] at hr1
          refine ⟨?_, ?_, ?_⟩
          · rw [hr1, Int.cast_sub, Int.cast_natCast, Int.cast_natCast,
              ZMod.natCast_self, sub_zero]
          · have hodd : 2 * (P / 2) + 1 = P := by
              have h := Nat.div_add_mod P 2
              have hmod : P % 2 = 1 := by decide
              omega
            have hoddI : 2 * ((P / 2 : Nat) : Int) + 1 = (P : Int) := by exact_mod_cast hodd
            have hvgtI : ((P / 2 : Nat) : Int) < (v.val : Int) := by exact_mod_cast hvgt
            omega
          · have hvI : (v.val : Int) < (P : Int) := by exact_mod_cast hv
            have hp2 : (0 : Int) ≤ ((P / 2 : Nat) : Int) := by exact_mod_cast Nat.zero_le (P / 2)
            omega

end abras_verified_core_verify

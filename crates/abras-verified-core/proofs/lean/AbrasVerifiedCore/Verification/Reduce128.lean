/-
  AbrasVerifiedCore/Verification/Reduce128.lean

  Machine-checked correctness of the *extracted Rust implementation* of the
  128-bit Goldilocks reduction (`reduce128` in
  `crates/abras-verified-core/src/lib.rs`, a verbatim copy of
  `crates/abras-core/src/ntt.rs`).

  The theorem is stated about the Aeneas/hax-generated definition
  `abras_verified_core.reduce128`, not about a re-implementation:

  * for every 128-bit input `x`, the extracted function returns a canonical
    residue `x % P` with `P = 2^64 - 2^32 + 1`.

  The proof follows the algorithm's own decomposition:
  `x = lo + mid * 2^64 + hi * 2^96`, the borrow correction `P + lo - hi`,
  the `mid * (2^32 - 1)` term, and the wrapping carries (each wrap adds
  `2^32 - 1`, since `2^64 = P + (2^32 - 1)`).  The arithmetic backbone is
  the ported, sorry-free `Nat` model in `Spec/GoldilocksModel.lean`
  (`reduce128_spec`); `Spec/AeneasBridge.lean` supplies the CoreModels ->
  Std rewrites and the final conditional lemma.
-/

import AbrasVerifiedCore.Spec.AeneasBridge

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

/-- The extracted `reduce128` returns `x % P`, canonical. -/
theorem reduce128_correct (xv : Std.U128) :
    abras_verified_core.reduce128 xv ⦃ r =>
      r.val = xv.val % P ∧ r.val < P ⦄ := by
  unfold abras_verified_core.reduce128
  simp only [core_u64_overflowing_sub_lift, core_u64_overflowing_add_lift,
    core_u64_wrapping_sub_lift, core_u64_wrapping_add_lift]
  step*
  have hmid_lt : mid.val < 2 ^ 32 := by
    rw [mid_post, UScalar.val_and]
    have h : (4294967295#u64 : Std.U64).val = 4294967295 := by decide
    rw [h, show (4294967295 : Nat) = 2 ^ 32 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (by decide)
  have hlo_lt : lo.val < 2 ^ 64 := u64_bounds lo
  have hxlt : xv.val < 2 ^ 128 := by
    simpa [UScalarTy.U128_numBits_eq] using xv.hBounds
  have hlo_val : lo.val = xv.val % 2 ^ 64 := by
    rw [lo_post, UScalar.cast_val_eq, UScalarTy.U64_numBits_eq]
  have hi_val : i.val = xv.val / 2 ^ 64 := by
    rw [i_post, Nat.shiftRight_eq_div_pow]
  have hi_lt : i.val < 2 ^ 64 := by
    rw [hi_val]
    apply Nat.div_lt_of_lt_mul
    calc xv.val < 2 ^ 128 := hxlt
      _ = 2 ^ 64 * 2 ^ 64 := by norm_num
  have hhi_all_val : hi_all.val = xv.val / 2 ^ 64 := by
    rw [hi_all_post, UScalar.cast_val_mod_pow_of_inBounds_eq .U64 i]
    · exact hi_val
    · simpa [UScalarTy.U64_numBits_eq] using hi_lt
  have hhi_all_lt : hi_all.val < 2 ^ 64 := by
    rw [hhi_all_val, ← hi_val]; exact hi_lt
  have hmid_val : mid.val = hi_all.val % 2 ^ 32 := by
    rw [mid_post, UScalar.val_and]
    have h : (4294967295#u64 : Std.U64).val = 4294967295 := by decide
    rw [h, show (4294967295 : Nat) = 2 ^ 32 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod]
  have hhi_val : hi.val = hi_all.val / 2 ^ 32 := by
    rw [hi_post, Nat.shiftRight_eq_div_pow]
  have hhi_lt : hi.val < 2 ^ 32 := by
    rw [hhi_val]
    apply Nat.div_lt_of_lt_mul
    calc hi_all.val < 2 ^ 64 := hhi_all_lt
      _ = 2 ^ 32 * 2 ^ 32 := by norm_num
  have hloOf : loOf xv.val = lo.val := by rw [loOf, hlo_val]
  have hhiAllOf : hiAllOf xv.val = hi_all.val := by rw [hiAllOf, hhi_all_val]
  have hmidOf : midOf xv.val = mid.val := by
    rw [midOf, hhiAllOf]; exact hmid_val.symm
  have hhiOf : hiOf xv.val = hi.val := by
    rw [hiOf, hhiAllOf]; exact hhi_val.symm
  by_cases hb : borrow = true
  · -- ================= borrow = true =================
    have hlt : lo.val < hi.val := by
      by_contra h
      rw [ite_eq_right h] at t_post
      have hbf : borrow = false := t_post.2
      rw [hbf] at hb
      exact Bool.false_ne_true hb
    rw [ite_eq_left hlt] at t_post
    have ht : t.val = lo.val + 2 ^ 64 - hi.val := by
      have h := t_post.1
      simp only [U64_size_eq] at h
      omega
    rw [ite_eq_left hb]
    step*
    have ht1 : t1.val = tOf xv.val := by
      rw [t1_post]
      simp only [Aeneas.Std.core.num.U64.wrapping_sub_val_eq, u64_size_eq]
      have hK : (4294967295#u64 : Std.U64).val = 4294967295 := by decide
      rw [hK, ht]
      have h2 : (lo.val + 2 ^ 64 - hi.val + (2 ^ 64 - 4294967295)) % 2 ^ 64
          = lo.val + 2 ^ 64 - hi.val - 4294967295 := by
        rw [show lo.val + 2 ^ 64 - hi.val + (2 ^ 64 - 4294967295)
              = (lo.val + 2 ^ 64 - hi.val - 4294967295) + 2 ^ 64 by omega]
        rw [Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
      rw [h2]
      unfold tOf
      rw [hhiOf, hloOf]
      rw [ite_eq_right (by omega : ¬ hi.val ≤ lo.val)]
      simp only [P]
      omega
    have hi1 : i1.val = mid.val * 2 ^ 32 := by
      rw [i1_post]
      simp only [U64_size_eq, Nat.shiftLeft_eq]
      rw [Nat.mod_eq_of_lt]
      calc mid.val * 2 ^ 32 < 2 ^ 32 * 2 ^ 32 := by
            exact Nat.mul_lt_mul_of_pos_right hmid_lt (by decide)
        _ = 2 ^ 64 := by norm_num
    have hmid_term : mid_term.val = midOf xv.val * K := by
      rw [mid_term_post, hi1, ← hmidOf]
      unfold K
      have h2 : (2 : Nat) ^ 32 = 4294967296 := by norm_num
      rw [h2]
      omega
    have hsOf : sOf xv.val = t1.val + mid_term.val := by
      rw [sOf, ← ht1, ← hmid_term]
    by_cases hc : carry = true
    · -- first add overflowed
      have hcond : t1.val + mid_term.val > UScalar.max UScalarTy.U64 := by
        by_contra h
        rw [ite_eq_right h] at res_post
        rw [res_post.2] at hc
        exact Bool.false_ne_true hc
      rw [ite_eq_left hcond] at res_post
      have hrm : res.val + 2 ^ 64 = sOf xv.val := by
        have h := res_post.1
        simp only [U64_size_eq, ← hsOf] at h
        exact h
      have hres : res.val = sOf xv.val % 2 ^ 64 := by
        rw [← hrm, Nat.add_mod_right, Nat.mod_eq_of_lt (u64_bounds res)]
      have hsge : sOf xv.val ≥ 2 ^ 64 := by omega
      have hres_lt : res.val < 2 ^ 64 := u64_bounds res
      have hmax : UScalar.max UScalarTy.U64 = 2 ^ 64 - 1 := u64_max_eq
      rw [ite_eq_left hc]
      refine Aeneas.Std.WP.spec_bind (Pₘ := fun res1 => res1.val = resOf xv.val) ?_ ?_
      · refine Aeneas.Std.WP.spec_bind
          (core_u64_overflowing_add_pair res 4294967295#u64) ?_
        rintro ⟨r2, carry2⟩ x_post
        simp only [Aeneas.Std.WP.uncurry'_pair] at x_post
        have hK : (4294967295#u64 : Std.U64).val = 4294967295 := by decide
        simp only [hK] at x_post
        show (if carry2 = true
              then lift (Aeneas.Std.core.num.U64.wrapping_add r2 4294967295#u64)
              else ok r2) ⦃ res1 => res1.val = resOf xv.val ⦄
        by_cases hc2 : carry2 = true
        · -- second add overflowed
          have hcond2 : res.val + 4294967295 > UScalar.max UScalarTy.U64 := by
            by_contra h
            have h2 : carry2 = false := (x_post.2 h).2
            rw [h2] at hc2
            exact Bool.false_ne_true hc2
          have hr2 : r2.val = res.val + 4294967295 - 2 ^ 64 := by
            have h := (x_post.1 hcond2).1
            simp only [u64_size_eq] at h
            omega
          rw [ite_eq_left hc2]
          step as ⟨res1, res1_post⟩
          have hw : res1.val = (r2.val + 4294967295) % 2 ^ 64 := by
            rw [res1_post]
            simp only [Aeneas.Std.core.num.U64.wrapping_add_val_eq, u64_size_eq]
            have hK : (4294967295#u64 : Std.U64).val = 4294967295 := by decide
            rw [hK]
          rw [hw, Nat.mod_eq_of_lt (by omega), hr2, hres]
          unfold resOf K
          rw [ite_eq_right (by omega : ¬ sOf xv.val < 2 ^ 64)]
          rw [ite_eq_right (by omega : ¬ sOf xv.val % 2 ^ 64 + 4294967295 < 2 ^ 64)]
          omega
        · -- second add did not overflow
          have hcond2 : ¬ res.val + 4294967295 > UScalar.max UScalarTy.U64 := by
            by_contra h
            have h2 : carry2 = true := (x_post.1 h).2
            rw [h2] at hc2
            exact hc2 rfl
          have hr2 : r2.val = res.val + 4294967295 := by
            have h := (x_post.2 hcond2).1
            simpa using h
          rw [ite_eq_right hc2]
          simp only [Aeneas.Std.WP.spec_ok]
          rw [hr2, hres]
          unfold resOf K
          rw [ite_eq_right (by omega : ¬ sOf xv.val < 2 ^ 64)]
          rw [ite_eq_left (by omega : sOf xv.val % 2 ^ 64 + 4294967295 < 2 ^ 64)]
      · intro res1 hres1
        exact reduce128_final xv.val hxlt res1 hres1
    · -- first add did not overflow
      have hcond : ¬ t1.val + mid_term.val > UScalar.max UScalarTy.U64 := by
        by_contra h
        rw [ite_eq_left h] at res_post
        rw [res_post.2] at hc
        exact hc rfl
      rw [ite_eq_right hcond] at res_post
      have hres : res.val = sOf xv.val := by
        rw [res_post.1, ← hsOf]
      have hslt : sOf xv.val < 2 ^ 64 := by
        rw [← hres]; exact u64_bounds res
      have hresOf : res.val = resOf xv.val := by
        rw [hres]
        unfold resOf
        rw [ite_eq_left hslt, Nat.mod_eq_of_lt hslt]
      rw [ite_eq_right hc]
      simp only [bind_ok]
      exact reduce128_final xv.val hxlt res hresOf
  · -- ================= borrow = false =================
    have hge : hi.val ≤ lo.val := by
      by_contra h
      have hlt2 : lo.val < hi.val := by omega
      rw [ite_eq_left hlt2] at t_post
      have hbt : borrow = true := t_post.2
      rw [hbt] at hb
      exact hb rfl
    have hnlt : ¬ lo.val < hi.val := by omega
    rw [ite_eq_right hnlt] at t_post
    have ht : t.val = lo.val - hi.val := t_post.1
    rw [ite_eq_right hb]
    step*
    have ht1 : t.val = tOf xv.val := by
      rw [ht]
      unfold tOf
      rw [hhiOf, hloOf]
      rw [ite_eq_left (by omega : hi.val ≤ lo.val)]
    have hi1 : i1.val = mid.val * 2 ^ 32 := by
      rw [i1_post]
      simp only [U64_size_eq, Nat.shiftLeft_eq]
      rw [Nat.mod_eq_of_lt]
      calc mid.val * 2 ^ 32 < 2 ^ 32 * 2 ^ 32 := by
            exact Nat.mul_lt_mul_of_pos_right hmid_lt (by decide)
        _ = 2 ^ 64 := by norm_num
    have hmid_term : mid_term.val = midOf xv.val * K := by
      rw [mid_term_post, hi1, ← hmidOf]
      unfold K
      have h2 : (2 : Nat) ^ 32 = 4294967296 := by norm_num
      rw [h2]
      omega
    have hsOf : sOf xv.val = t.val + mid_term.val := by
      rw [sOf, ← ht1, ← hmid_term]
    by_cases hc : carry = true
    · -- first add overflowed
      have hcond : t.val + mid_term.val > UScalar.max UScalarTy.U64 := by
        by_contra h
        rw [ite_eq_right h] at res_post
        rw [res_post.2] at hc
        exact Bool.false_ne_true hc
      rw [ite_eq_left hcond] at res_post
      have hrm : res.val + 2 ^ 64 = sOf xv.val := by
        have h := res_post.1
        simp only [U64_size_eq, ← hsOf] at h
        exact h
      have hres : res.val = sOf xv.val % 2 ^ 64 := by
        rw [← hrm, Nat.add_mod_right, Nat.mod_eq_of_lt (u64_bounds res)]
      have hsge : sOf xv.val ≥ 2 ^ 64 := by omega
      have hres_lt : res.val < 2 ^ 64 := u64_bounds res
      have hmax : UScalar.max UScalarTy.U64 = 2 ^ 64 - 1 := u64_max_eq
      rw [ite_eq_left hc]
      refine Aeneas.Std.WP.spec_bind (Pₘ := fun res1 => res1.val = resOf xv.val) ?_ ?_
      · refine Aeneas.Std.WP.spec_bind
          (core_u64_overflowing_add_pair res 4294967295#u64) ?_
        rintro ⟨r2, carry2⟩ x_post
        simp only [Aeneas.Std.WP.uncurry'_pair] at x_post
        have hK : (4294967295#u64 : Std.U64).val = 4294967295 := by decide
        simp only [hK] at x_post
        show (if carry2 = true
              then lift (Aeneas.Std.core.num.U64.wrapping_add r2 4294967295#u64)
              else ok r2) ⦃ res1 => res1.val = resOf xv.val ⦄
        by_cases hc2 : carry2 = true
        · -- second add overflowed
          have hcond2 : res.val + 4294967295 > UScalar.max UScalarTy.U64 := by
            by_contra h
            have h2 : carry2 = false := (x_post.2 h).2
            rw [h2] at hc2
            exact Bool.false_ne_true hc2
          have hr2 : r2.val = res.val + 4294967295 - 2 ^ 64 := by
            have h := (x_post.1 hcond2).1
            simp only [u64_size_eq] at h
            omega
          rw [ite_eq_left hc2]
          step as ⟨res1, res1_post⟩
          have hw : res1.val = (r2.val + 4294967295) % 2 ^ 64 := by
            rw [res1_post]
            simp only [Aeneas.Std.core.num.U64.wrapping_add_val_eq, u64_size_eq]
            have hK : (4294967295#u64 : Std.U64).val = 4294967295 := by decide
            rw [hK]
          rw [hw, Nat.mod_eq_of_lt (by omega), hr2, hres]
          unfold resOf K
          rw [ite_eq_right (by omega : ¬ sOf xv.val < 2 ^ 64)]
          rw [ite_eq_right (by omega : ¬ sOf xv.val % 2 ^ 64 + 4294967295 < 2 ^ 64)]
          omega
        · -- second add did not overflow
          have hcond2 : ¬ res.val + 4294967295 > UScalar.max UScalarTy.U64 := by
            by_contra h
            have h2 : carry2 = true := (x_post.1 h).2
            rw [h2] at hc2
            exact hc2 rfl
          have hr2 : r2.val = res.val + 4294967295 := by
            have h := (x_post.2 hcond2).1
            simpa using h
          rw [ite_eq_right hc2]
          simp only [Aeneas.Std.WP.spec_ok]
          rw [hr2, hres]
          unfold resOf K
          rw [ite_eq_right (by omega : ¬ sOf xv.val < 2 ^ 64)]
          rw [ite_eq_left (by omega : sOf xv.val % 2 ^ 64 + 4294967295 < 2 ^ 64)]
      · intro res1 hres1
        exact reduce128_final xv.val hxlt res1 hres1
    · -- first add did not overflow
      have hcond : ¬ t.val + mid_term.val > UScalar.max UScalarTy.U64 := by
        by_contra h
        rw [ite_eq_left h] at res_post
        rw [res_post.2] at hc
        exact hc rfl
      rw [ite_eq_right hcond] at res_post
      have hres : res.val = sOf xv.val := by
        rw [res_post.1, ← hsOf]
      have hslt : sOf xv.val < 2 ^ 64 := by
        rw [← hres]; exact u64_bounds res
      have hresOf : res.val = resOf xv.val := by
        rw [hres]
        unfold resOf
        rw [ite_eq_left hslt, Nat.mod_eq_of_lt hslt]
      rw [ite_eq_right hc]
      simp only [bind_ok]
      exact reduce128_final xv.val hxlt res hresOf

end abras_verified_core_verify

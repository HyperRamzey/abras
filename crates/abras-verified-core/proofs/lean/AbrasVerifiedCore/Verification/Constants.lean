/-
  AbrasVerifiedCore/Verification/Constants.lean

  Value, derivation and algebraic-property specs for the extracted *data
  constants* of the Goldilocks core in `crates/abras-verified-core/src/lib.rs`:

  * `GOLDILOCKS_G_val`: the extracted generator literal is `7`.
  * `GOLDILOCKS_W32_val`: the extracted `2^32`-th-root literal is
    `1753635133440165772`.
  * `NTT_KERNEL_QBITS_val`: the extracted fixed-point fractional-bits
    literal is `28` (Q28).
  * `GOLDILOCKS_W32_formula`: the literal equals the derivation documented
    in the Rust source, `7 ^ ((P - 1) / 2^32) mod P`, re-computed in the
    kernel by the same `powModFuel` evaluator used for the primality
    certificate (no `native_decide`, no `sorry`).
  * `GOLDILOCKS_W32_primitive`: in `ZMod P` the literal has multiplicative
    order exactly `2^32`, i.e. it *is* a primitive `2^32`-th root of unity,
    as the Rust docstring claims.  The proof is the same order argument as
    `prime_dvd_goldilocks_lower`: writing `w` for the literal,
    `w ^ 2^32 = 7 ^ (P - 1) = 1` and `w ^ 2^31 = 7 ^ ((P - 1)/2) = -1 ≠ 1`
    in `ZMod P`, so `orderOf w ∣ 2^32` but `orderOf w ∤ 2^31`, hence
    `orderOf w = 2^32` (divisors of `2^32` are powers of two).
  * `GOLDILOCKS_G_generator`: `orderOf (G.val : ZMod P) = P - 1` — the
    extracted generator literal really does generate the multiplicative
    group `(Z/pZ)^*`, as the Rust docstring claims.  Proved with Mathlib's
    standard criterion `orderOf_eq_of_pow_and_pow_div_prime`:
    `7 ^ (P - 1) = 1` and `7 ^ ((P - 1)/q) ≠ 1` for every prime
    `q ∣ P - 1`.  The prime set is exactly `{2, 3, 5, 17, 257, 65537}`,
    from `P - 1 = 2^32 · (2^32 - 1)` and
    `2^32 - 1 = 3 · 5 · 17 · 257 · 65537` (both `decide`; `65537` is prime
    by `norm_num`'s trial-division certificate).  The `q = 2` witness is
    the Proth certificate `7 ^ ((P - 1)/2) = -1`; the five odd witnesses
    are re-computed in the kernel by `powModFuel` (`by decide`), with
    residues `18446744065119617025`, `1373043270956696022`,
    `16301593560560007290`, `995085315851368103`, `8478886009461009681`,
    all `≠ 1` (translated into `ZMod P` by `seven_pow_div_ne_one`).

  ## Why `NTT_KERNEL_QBITS` carries a value spec only

  It is data, not code: no extracted function in this crate reads it (only
  `GOLDILOCKS_P` is consumed by the verified kernel), and its only consumer
  is the quantized-FIR layer, which is not copied into this crate (see the
  README boundary).  The literal is pinned by `NTT_KERNEL_QBITS_val`, so a
  drift in the Rust source cannot slip through: the gate's byte-identical
  extraction replay would change the literal and the proof would fail.
-/

import AbrasVerifiedCore.Verification.GoldilocksPrime
import Mathlib.Tactic.NormNum.Prime

set_option maxHeartbeats 4000000
set_option maxRecDepth 1000000

namespace abras_verified_core_verify

open abras_verified_core_verify.goldilocks

/-- The extracted `GOLDILOCKS_G` is the literal recorded in the Rust source. -/
theorem GOLDILOCKS_G_val : abras_verified_core.GOLDILOCKS_G.val = 7 := by
  simp [abras_verified_core.GOLDILOCKS_G]

/-- The extracted `GOLDILOCKS_W32` is the literal recorded in the Rust source. -/
theorem GOLDILOCKS_W32_val :
    abras_verified_core.GOLDILOCKS_W32.val = 1753635133440165772 := by
  simp [abras_verified_core.GOLDILOCKS_W32]

/-- The extracted `NTT_KERNEL_QBITS` is the documented Q28 literal. -/
theorem NTT_KERNEL_QBITS_val : abras_verified_core.NTT_KERNEL_QBITS.val = 28 := by
  simp [abras_verified_core.NTT_KERNEL_QBITS]

/-- The `W32` literal equals `7 ^ ((P - 1) / 2^32) mod P`, the derivation
documented in the Rust source, recomputed in the kernel. -/
theorem GOLDILOCKS_W32_formula :
    abras_verified_core.GOLDILOCKS_W32.val = powModFuel P 64 7 ((P - 1) / 2 ^ 32) 1 := by
  rw [GOLDILOCKS_W32_val]
  decide

/-- `-1 ≠ 1` in `ZMod P` (the characteristic is `P > 2`). -/
theorem neg_one_ne_one_zmod : (-1 : ZMod P) ≠ 1 := by
  intro h
  have h2 : (2 : ZMod P) = 0 := by
    have h' := congrArg (fun x : ZMod P => x + 1) h
    rw [neg_add_cancel] at h'
    rw [one_add_one_eq_two] at h'
    exact h'.symm
  have hdvd2 : P ∣ 2 := (ZMod.natCast_eq_zero_iff 2 P).1 (by simpa using h2)
  have hle : P ≤ 2 := Nat.le_of_dvd (by decide : 0 < 2) hdvd2
  have h2lt : 2 < P := by decide
  omega

/-- In `ZMod P`, the extracted `W32` literal has multiplicative order exactly
`2^32`: it is a primitive `2^32`-th root of unity. -/
theorem GOLDILOCKS_W32_primitive :
    orderOf ((abras_verified_core.GOLDILOCKS_W32.val : ZMod P)) = 2 ^ 32 := by
  -- The literal is the documented power of `7` (kernel-checked congruence).
  have hw : ((abras_verified_core.GOLDILOCKS_W32.val : ZMod P))
      = (7 : ZMod P) ^ (2 ^ 32 - 1) := by
    have h := zmod_seven_pow_eq (e := 2 ^ 32 - 1) (c := 1753635133440165772)
      (by decide) (by decide)
    rw [h, ← GOLDILOCKS_W32_val]
  have hP1 : (2 ^ 32 - 1) * 2 ^ 32 = P - 1 := by decide
  have hhalf : (2 ^ 32 - 1) * 2 ^ 31 = (P - 1) / 2 := by decide
  -- `w ^ 2^32 = 7 ^ (P - 1) = 1`.
  have hw1 : ((abras_verified_core.GOLDILOCKS_W32.val : ZMod P)) ^ (2 ^ 32) = 1 := by
    rw [hw, ← pow_mul, hP1]
    exact seven_pow_card_sub_one
  -- `w ^ 2^31 = 7 ^ ((P - 1)/2) = -1 ≠ 1`.
  have hw2 : ((abras_verified_core.GOLDILOCKS_W32.val : ZMod P)) ^ (2 ^ 31) ≠ 1 := by
    intro h
    rw [hw, ← pow_mul, hhalf, seven_pow_half] at h
    exact neg_one_ne_one_zmod h
  -- Order argument: `orderOf w ∣ 2^32` but `orderOf w ∤ 2^31`.
  have hdvd32 : orderOf ((abras_verified_core.GOLDILOCKS_W32.val : ZMod P)) ∣ 2 ^ 32 :=
    orderOf_dvd_iff_pow_eq_one.2 hw1
  obtain ⟨k, hk_le, hk⟩ := (Nat.dvd_prime_pow Nat.prime_two).1 hdvd32
  have hk32 : k = 32 := by
    by_contra hne
    have hk31 : k ≤ 31 := by
      have hklt : k < 32 := Nat.lt_of_le_of_ne hk_le hne
      omega
    have hdvd31 : orderOf ((abras_verified_core.GOLDILOCKS_W32.val : ZMod P)) ∣ 2 ^ 31 := by
      rw [hk]
      exact ⟨2 ^ (31 - k), by
        rw [← pow_add, show k + (31 - k) = 31 by omega]⟩
    exact hw2 (orderOf_dvd_iff_pow_eq_one.1 hdvd31)
  rw [hk, hk32]

/-- Every prime divisor of `P - 1` is one of `2, 3, 5, 17, 257, 65537`.
The factorization `P - 1 = 2^32 · (3 · 5 · 17 · 257 · 65537)` is checked by
`decide`; `65537` is prime by `norm_num`'s trial-division certificate. -/
theorem prime_dvd_goldilocks_sub_one (q : Nat) (hq : q.Prime) (h : q ∣ P - 1) :
    q = 2 ∨ q = 3 ∨ q = 5 ∨ q = 17 ∨ q = 257 ∨ q = 65537 := by
  have hfac : P - 1 = 2 ^ 32 * (2 ^ 32 - 1) := by decide
  rw [hfac] at h
  rcases hq.dvd_mul.1 h with h2 | hodd
  · exact Or.inl (eq_of_prime_dvd_prime hq Nat.prime_two (hq.dvd_of_dvd_pow h2))
  · have hfac2 : 2 ^ 32 - 1 = 3 * 5 * 17 * 257 * 65537 := by decide
    rw [hfac2] at hodd
    rcases hq.dvd_mul.1 hodd with hLeft | h65537
    · rcases hq.dvd_mul.1 hLeft with hLeft | h257
      · rcases hq.dvd_mul.1 hLeft with hLeft | h17
        · rcases hq.dvd_mul.1 hLeft with h3 | h5
          · exact Or.inr (Or.inl (eq_of_prime_dvd_prime hq (by decide) h3))
          · exact Or.inr (Or.inr (Or.inl (eq_of_prime_dvd_prime hq (by decide) h5)))
        · exact Or.inr (Or.inr (Or.inr (Or.inl (eq_of_prime_dvd_prime hq (by decide) h17))))
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (eq_of_prime_dvd_prime hq (by decide) h257)))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
        (eq_of_prime_dvd_prime hq (by norm_num) h65537)))))

/-- If a kernel-evaluated `powModFuel` chain gives a residue other than `1`,
then the corresponding power of `7` is not `1` in `ZMod P`. -/
theorem seven_pow_div_ne_one {q c : Nat} (he : (P - 1) / q < 2 ^ 64)
    (hc : powModFuel P 64 7 ((P - 1) / q) 1 = c) (hcne : c ≠ 1) :
    (7 : ZMod P) ^ ((P - 1) / q) ≠ 1 := by
  intro h
  have hz := zmod_seven_pow_eq he hc
  have h' : (c : ZMod P) = ((1 : Nat) : ZMod P) := by simpa using hz.symm.trans h
  have hmod := (ZMod.natCast_eq_natCast_iff' c 1 P).1 h'
  have hclt : c < P := by
    rw [← hc]
    exact powModFuel_lt 64 7 ((P - 1) / q) 1 (by decide)
  rw [Nat.mod_eq_of_lt hclt, Nat.mod_eq_of_lt (by decide : 1 < P)] at hmod
  exact hcne hmod

/-- The extracted `GOLDILOCKS_G` literal generates `(Z/pZ)^*`: its
multiplicative order in `ZMod P` is `P - 1`. -/
theorem GOLDILOCKS_G_generator :
    orderOf ((abras_verified_core.GOLDILOCKS_G.val : ZMod P)) = P - 1 := by
  rw [GOLDILOCKS_G_val]
  refine orderOf_eq_of_pow_and_pow_div_prime (n := P - 1) (x := (7 : ZMod P))
    (by decide) seven_pow_card_sub_one ?_
  intro q hq hqdvd
  have hcases := prime_dvd_goldilocks_sub_one q hq hqdvd
  rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl
  · rw [seven_pow_half]
    exact neg_one_ne_one_zmod
  · exact seven_pow_div_ne_one (q := 3) (c := 18446744065119617025)
      (by decide) (by decide) (by decide)
  · exact seven_pow_div_ne_one (q := 5) (c := 1373043270956696022)
      (by decide) (by decide) (by decide)
  · exact seven_pow_div_ne_one (q := 17) (c := 16301593560560007290)
      (by decide) (by decide) (by decide)
  · exact seven_pow_div_ne_one (q := 257) (c := 995085315851368103)
      (by decide) (by decide) (by decide)
  · exact seven_pow_div_ne_one (q := 65537) (c := 8478886009461009681)
      (by decide) (by decide) (by decide)

end abras_verified_core_verify

/-
  AbrasVerifiedCore/Spec/ButterflyModel.lean

  Exact `Nat` model of the radix-2 Cooley-Tukey butterfly in
  `NttPlan::transform` (`crates/abras-core/src/ntt.rs`), ported from the prior
  handwritten development `lean/Abras/GoldilocksNtt.lean` (same author) so that
  the algebra can be reused under the v4.35.0 extraction project.

  The model uses the same field arithmetic as `Spec/GoldilocksModel.lean`:

  * `modAdd` / `modSub` are the two branch forms of `ntt.rs::mod_add` and
    `ntt.rs::mod_sub`;
  * `modMul` is `reduce128 (a * b)`, with `reduce128_spec` supplying the
    `x % P` characterisation;
  * `butterfly` folds a twiddle into the second operand and is exactly the
    function extracted from `crates/abras-verified-core/src/lib.rs`;
  * `inv2` is the size-2 `n^{-1}` scale `NttPlan::inverse` applies after the
    butterfly (`2 * inv2 ≡ 1 (mod P)`).

  Everything here is pure Lean 4 core plus the sibling model: no Mathlib, and
  no axioms beyond `propext` and `Quot.sound`.
-/

import AbrasVerifiedCore.Spec.GoldilocksModel

set_option maxRecDepth 10000

namespace abras_verified_core_verify

open abras_verified_core_verify.goldilocks

/-! ## The three field operations -/

/-- `ntt.rs::mod_add`. -/
def modAdd (a b : Nat) : Nat :=
  if a + b ≥ P then a + b - P else a + b

/-- `ntt.rs::mod_sub`. -/
def modSub (a b : Nat) : Nat :=
  if a ≥ b then a - b else P - (b - a)

/-- `ntt.rs::mod_mul`. -/
def modMul (a b : Nat) : Nat := reduce128 (a * b)

theorem modAdd_spec {a b : Nat} (ha : a < P) (hb : b < P) :
    modAdd a b = (a + b) % P := by
  unfold modAdd
  by_cases h : a + b ≥ P
  · rw [if_pos h]
    have hsub : a + b - P < P := by omega
    rw [Nat.mod_eq_sub_mod h, Nat.mod_eq_of_lt hsub]
  · rw [if_neg h]
    exact (Nat.mod_eq_of_lt (by omega)).symm

theorem modAdd_lt {a b : Nat} (ha : a < P) (hb : b < P) : modAdd a b < P := by
  rw [modAdd_spec ha hb]
  exact Nat.mod_lt _ P_pos

theorem modSub_spec {a b : Nat} (ha : a < P) (hb : b < P) :
    modSub a b = (a + (P - b)) % P := by
  unfold modSub
  by_cases h : a ≥ b
  · rw [if_pos h]
    have hb_le : b ≤ a := by omega
    have hsum : a + (P - b) ≥ P := by omega
    rw [Nat.mod_eq_sub_mod hsum]
    have hsub : a + (P - b) - P = a - b := by omega
    rw [hsub, Nat.mod_eq_of_lt (by omega)]
  · rw [if_neg h]
    have hlt : a < b := by omega
    have hsum : a + (P - b) < P := by omega
    rw [Nat.mod_eq_of_lt hsum]
    omega

theorem modSub_lt {a b : Nat} (ha : a < P) (hb : b < P) : modSub a b < P := by
  rw [modSub_spec ha hb]
  exact Nat.mod_lt _ P_pos

theorem mul_lt_two128 {a b : Nat} (ha : a < P) (hb : b < P) : a * b < 2 ^ 128 := by
  have hle : a * b ≤ P * P := Nat.mul_le_mul (Nat.le_of_lt ha) (Nat.le_of_lt hb)
  have hPP : P * P < 2 ^ 128 := by decide
  exact Nat.lt_of_le_of_lt hle hPP

theorem modMul_spec {a b : Nat} (ha : a < P) (hb : b < P) :
    modMul a b = (a * b) % P := by
  unfold modMul
  exact reduce128_spec (a * b) (mul_lt_two128 ha hb)

theorem modMul_lt {a b : Nat} (ha : a < P) (hb : b < P) : modMul a b < P := by
  rw [modMul_spec ha hb]
  exact Nat.mod_lt _ P_pos

theorem modMul_one {a : Nat} (ha : a < P) : modMul a 1 = a := by
  unfold modMul
  rw [Nat.mul_one, reduce128_spec a (Nat.lt_trans ha P_lt_two128),
    Nat.mod_eq_of_lt ha]

/-! ## The inverse scale -/

/-- `2^{-1} mod p`, the size-2 inverse scale `inv_n`. -/
def inv2 : Nat := 9223372034707292161

theorem inv2_lt : inv2 < P := by decide

theorem inv2_mul_two : (2 * inv2) % P = 1 := by decide

/-- Scaling by `inv2` after doubling returns the input. -/
theorem two_mul_inv2_mod (z : Nat) (hz : z < P) : (2 * z * inv2) % P = z := by
  rw [show 2 * z * inv2 = z * (2 * inv2) by ring_nat]
  rw [Nat.mul_mod, inv2_mul_two, Nat.mul_one, Nat.mod_mod, Nat.mod_eq_of_lt hz]

/-! ## The butterfly and the size-2 NTT -/

/-- One `NttPlan::transform` butterfly: `(u + v*w, u - v*w)` in the field. -/
def butterfly (u v w : Nat) : Nat × Nat :=
  let t := modMul v w
  (modAdd u t, modSub u t)

/-- Size-2 forward NTT: a single butterfly with twiddle `w = 1`. -/
def ntt2 (x0 x1 : Nat) : Nat × Nat := butterfly x0 x1 1

/-- Size-2 inverse NTT: the same butterfly (twiddle `1`) followed by the
`n^{-1}` scaling, exactly as `NttPlan::inverse` does for `n = 2`. -/
def intt2 (y : Nat × Nat) : Nat × Nat :=
  let d := modSub y.1 y.2
  (modMul (modAdd y.1 y.2) inv2, modMul d inv2)

/-! ## Inverse-butterfly algebra

The butterfly returns `a = u + t` and `b = u - t` with `t = v*w`; summing and
differencing the outputs gives `2u` and `2t`, so scaling by `2^{-1}` recovers
`u` and `t`.  This is the `Nat` counterpart of `NttPlan::inverse`'s `n^{-1}`
step and of the handwritten `butterfly_inverse_*` results. -/

theorem butterfly_inverse_fst (u t : Nat) (hu : u < P) (ht : t < P) :
    modMul (modAdd (modAdd u t) (modSub u t)) inv2 = u := by
  have hs : modAdd u t < P := modAdd_lt hu ht
  have hd : modSub u t < P := modSub_lt hu ht
  rw [modMul_spec (modAdd_lt hs hd) inv2_lt, modAdd_spec hs hd, modSub_spec hu ht]
  rw [modAdd_spec hu ht]
  have hstep : ((((u + t) % P + (u + (P - t)) % P) % P) * inv2) % P
      = (((u + t) + (u + (P - t))) * inv2) % P := by
    rw [Nat.mul_mod, Nat.mod_mod, ← Nat.add_mod, ← Nat.mul_mod]
  rw [hstep]
  have harith : (u + t) + (u + (P - t)) = 2 * u + P := by omega
  rw [harith]
  have hsplit : (2 * u + P) * inv2 = (2 * u) * inv2 + P * inv2 := by ring_nat
  rw [hsplit, mod_add_mul_right']
  exact two_mul_inv2_mod u hu

theorem butterfly_inverse_snd_aux (u t s d : Nat) (_hu : u < P) (ht : t < P)
    (hslt : s < P) (hd : d < P) (hs : MEq P s (u + t))
    (hdd : MEq P d (u + (P - t))) :
    modMul (modSub s d) inv2 = t := by
  rw [modMul_spec (modSub_lt hslt hd) inv2_lt, modSub_spec hslt hd]
  -- `((s + (P-d)) % P * inv2) % P = t`
  have hmeq : MEq P (s + (P - d)) (2 * t) := by
    apply cancel_add_mod P (s + (P - d)) (2 * t) d P_pos
    -- both sides plus `d` reduce to `s % P`
    have hL : ((s + (P - d)) + d) % P = s % P := by
      have hPd : s + (P - d) + d = s + P := by
        have hd' : P - d + d = P := Nat.sub_add_cancel (Nat.le_of_lt hd)
        omega
      rw [hPd, mod_add_self_right]
    have hR : (2 * t + d) % P = s % P := by
      have h2d : (2 * t + d) % P = (2 * t + (u + (P - t))) % P := by
        rw [Nat.add_mod (2 * t) d P, Nat.add_mod (2 * t) (u + (P - t)) P, hdd]
      rw [h2d]
      have harith : 2 * t + (u + (P - t)) = (u + t) + P := by omega
      rw [harith, Nat.add_comm (u + t) P, mod_add_self_left]
      exact hs.symm
    rw [hL, hR]
  have hmul : ((s + (P - d)) * inv2) % P = t := by
    rw [Nat.mul_mod (s + (P - d)) inv2 P, hmeq, ← Nat.mul_mod (2 * t) inv2 P]
    exact two_mul_inv2_mod t ht
  have hinner : ((s + (P - d)) % P * inv2) % P = ((s + (P - d)) * inv2) % P := by
    rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
  rw [hinner]
  exact hmul

theorem butterfly_inverse_snd (u t : Nat) (hu : u < P) (ht : t < P) :
    modMul (modSub (modAdd u t) (modSub u t)) inv2 = t := by
  have hs : modAdd u t < P := modAdd_lt hu ht
  have hd : modSub u t < P := modSub_lt hu ht
  exact butterfly_inverse_snd_aux u t (modAdd u t) (modSub u t) hu ht hs hd
    (by rw [modAdd_spec hu ht]; unfold MEq; rw [Nat.mod_mod])
    (by rw [modSub_spec hu ht]; unfold MEq; rw [Nat.mod_mod])

end abras_verified_core_verify

/-
  H15 stability — pole modulus and update boundedness for the LR4/Butterworth
  second-order section.

  This module mirrors the coefficient formulas of `Lr4Crossover.lean` and of
  `lr4_pair` in `crates/abras-core/src/plus.rs`:

      d0 = 1 + s k + k^2,   d1 = 2 (k^2 - 1),   d2 = 1 - s k + k^2,

  with `s^2 = 2`.  The two poles of the bilinear Butterworth section are
  `((1 - k^2) ± i s k) / d0`.  Writing `a1 = d1 / d0` and `a2 = d2 / d0`, the
  direct-form biquad update documented in `crates/abras-core/src/peq.rs` is

      y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2].

  This file proves, over `ℝ`, for every `k > 0`, every `s` with `s^2 = 2` and
  `s > 0`:

  * both poles have squared modulus `(1 + k^4) / d0^2 < 1`
    (`lr4Stab_poles_lt_one`), i.e. they lie strictly inside the unit circle;
  * the denominator's roots are exactly those two poles
    (`lr4Stab_pole_sum`, `lr4Stab_pole_prod`), so every pole of the causal
    section is stable;
  * every orbit of the homogeneous update rule above is bounded, with the
    explicit bound `max 1 (2 (‖u0‖² + ‖v0‖²) / ‖z+ - z-‖²)`
    (`lr4Stab_update_bounded`).  This is the state-stability property that
    makes the input-driven update bounded-input bounded-output.

  Why a local pair model: `Mathlib.Data.Complex.Basic` is a five-line shim
  over `Mathlib.Analysis.Complex.Basic`, whose import closure is multi-gigabyte
  and dominates every build in this workspace.  The stability argument needs
  only the ring structure and `normSq`, so it is carried out on an explicit
  `ℝ × ℝ` model and stays inside the same light import closure as the other
  exact-arithmetic lanes.  `Lr4Crossover.lean` keeps the `ℂ`-valued flatness
  theorems; the coefficient formulas here are identical, and the shared names
  are distinct (`lr4StabD0` versus `lr4D0`) only because Lean forbids two
  declarations of the same name in one namespace.
-/

import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace abras_verified_core_verify

/-- A complex number as a pair of reals.  Only the ring operations and the
squared modulus are used, so this local model avoids the analysis import
closure of `ℂ`. -/
structure Cplx where
  re : ℝ
  im : ℝ

namespace Cplx

/-- Addition. -/
def add (z w : Cplx) : Cplx := ⟨z.re + w.re, z.im + w.im⟩

/-- Negation. -/
def neg (z : Cplx) : Cplx := ⟨-z.re, -z.im⟩

/-- Subtraction. -/
def sub (z w : Cplx) : Cplx := add z (neg w)

/-- Multiplication `(a + ib)(c + id) = (ac - bd) + i(ad + bc)`. -/
def mul (z w : Cplx) : Cplx :=
  ⟨z.re * w.re - z.im * w.im, z.re * w.im + z.im * w.re⟩

/-- The real number `x` as `x + 0i`. -/
def ofReal (x : ℝ) : Cplx := ⟨x, 0⟩

/-- Squared modulus `re^2 + im^2`. -/
def normSq (z : Cplx) : ℝ := z.re ^ 2 + z.im ^ 2

/-- Natural powers by repeated multiplication. -/
def pow (z : Cplx) : ℕ → Cplx
  | 0 => ⟨1, 0⟩
  | n + 1 => mul (pow z n) z

theorem normSq_nonneg (z : Cplx) : 0 ≤ normSq z := by
  simp only [normSq]
  positivity

theorem normSq_ofReal (x : ℝ) : normSq (ofReal x) = x ^ 2 := by
  simp [normSq, ofReal]

theorem mul_comm (z w : Cplx) : mul z w = mul w z := by
  cases z with
  | mk zr zi =>
    cases w with
    | mk wr wi =>
      apply (Cplx.mk.injEq _ _ _ _).mpr
      constructor <;> simp [mul] <;> ring

theorem one_mul (z : Cplx) : mul ⟨1, 0⟩ z = z := by
  cases z with
  | mk zr zi =>
    apply (Cplx.mk.injEq _ _ _ _).mpr
    constructor <;> simp [mul]

theorem mul_assoc (x y z : Cplx) : mul (mul x y) z = mul x (mul y z) := by
  cases x with
  | mk xr xi =>
    cases y with
    | mk yr yi =>
      cases z with
      | mk zr zi =>
        apply (Cplx.mk.injEq _ _ _ _).mpr
        constructor <;> simp [mul] <;> ring

theorem normSq_mul (z w : Cplx) : normSq (mul z w) = normSq z * normSq w := by
  simp only [normSq, mul]
  ring

theorem normSq_sub_le (z w : Cplx) :
    normSq (sub z w) ≤ 2 * (normSq z + normSq w) := by
  simp only [normSq, sub, add, neg]
  nlinarith [sq_nonneg (z.re + w.re), sq_nonneg (z.im + w.im)]

theorem pow_succ' (z : Cplx) (n : ℕ) : pow z (n + 1) = mul z (pow z n) := by
  simp only [pow]
  exact mul_comm (pow z n) z

theorem normSq_pow (z : Cplx) (n : ℕ) : normSq (pow z n) = normSq z ^ n := by
  induction n with
  | zero => simp [pow, normSq]
  | succ n ih =>
      rw [pow_succ', normSq_mul, ih, pow_succ]
      ring

end Cplx

/-- `1 + s k + k^2`, the first LR4 denominator coefficient. -/
def lr4StabD0 (k s : ℝ) : ℝ := 1 + s * k + k ^ 2

/-- `2 (k^2 - 1)`, the second LR4 denominator coefficient. -/
def lr4StabD1 (k s : ℝ) : ℝ := 2 * (k ^ 2 - 1)

/-- `1 - s k + k^2`, the third LR4 denominator coefficient. -/
def lr4StabD2 (k s : ℝ) : ℝ := 1 - s * k + k ^ 2

/-- The upper pole `((1 - k^2) + i s k) / d0`. -/
noncomputable def lr4StabPolePlus (k s : ℝ) : Cplx :=
  ⟨(1 - k ^ 2) / lr4StabD0 k s, (s * k) / lr4StabD0 k s⟩

/-- The lower pole `((1 - k^2) - i s k) / d0`. -/
noncomputable def lr4StabPoleMinus (k s : ℝ) : Cplx :=
  ⟨(1 - k ^ 2) / lr4StabD0 k s, -(s * k) / lr4StabD0 k s⟩

theorem lr4StabD0_pos {k s : ℝ} (hs : s ^ 2 = 2) : 0 < lr4StabD0 k s := by
  have h : 0 ≤ (k + s / 2) ^ 2 := sq_nonneg (k + s / 2)
  simp only [lr4StabD0]
  nlinarith [h, hs]

theorem lr4Stab_pole_plus_normSq (k s : ℝ) (hs : s ^ 2 = 2) :
    Cplx.normSq (lr4StabPolePlus k s) = (1 + k ^ 4) / lr4StabD0 k s ^ 2 := by
  have hd0 : lr4StabD0 k s ≠ 0 := (lr4StabD0_pos hs).ne'
  simp only [Cplx.normSq, lr4StabPolePlus]
  field_simp [hd0]
  nlinarith [hs]

theorem lr4Stab_pole_minus_normSq (k s : ℝ) (hs : s ^ 2 = 2) :
    Cplx.normSq (lr4StabPoleMinus k s) = (1 + k ^ 4) / lr4StabD0 k s ^ 2 := by
  have hd0 : lr4StabD0 k s ≠ 0 := (lr4StabD0_pos hs).ne'
  simp only [Cplx.normSq, lr4StabPoleMinus]
  field_simp [hd0]
  nlinarith [hs]

theorem lr4Stab_normSq_ratio_lt_one {k s : ℝ} (hk : 0 < k) (hs : s ^ 2 = 2)
    (hspos : 0 < s) : (1 + k ^ 4) / lr4StabD0 k s ^ 2 < 1 := by
  have hd0 : 0 < lr4StabD0 k s := lr4StabD0_pos hs
  have hfac : lr4StabD0 k s ^ 2 - (1 + k ^ 4)
      = 2 * k * (s + 2 * k + s * k ^ 2) := by
    simp only [lr4StabD0]
    linear_combination (k ^ 2) * hs
  have hpos : 0 < 2 * k * (s + 2 * k + s * k ^ 2) := by
    have hk2 : 0 < k ^ 2 := pow_pos hk 2
    have hsk2 : 0 < s * k ^ 2 := mul_pos hspos hk2
    have hinner : 0 < s + 2 * k + s * k ^ 2 := by linarith
    exact mul_pos (mul_pos (by norm_num) hk) hinner
  rw [div_lt_one (pow_pos hd0 2)]
  linarith [hfac, hpos]

theorem lr4Stab_poles_lt_one {k s : ℝ} (hk : 0 < k) (hs : s ^ 2 = 2)
    (hspos : 0 < s) :
    Cplx.normSq (lr4StabPolePlus k s) < 1 ∧
      Cplx.normSq (lr4StabPoleMinus k s) < 1 := by
  constructor
  · rw [lr4Stab_pole_plus_normSq k s hs]
    exact lr4Stab_normSq_ratio_lt_one hk hs hspos
  · rw [lr4Stab_pole_minus_normSq k s hs]
    exact lr4Stab_normSq_ratio_lt_one hk hs hspos

theorem lr4Stab_pole_sum (k s : ℝ) (hs : s ^ 2 = 2) :
    Cplx.add (lr4StabPolePlus k s) (lr4StabPoleMinus k s)
      = Cplx.ofReal (-(lr4StabD1 k s / lr4StabD0 k s)) := by
  have hd0 : lr4StabD0 k s ≠ 0 := (lr4StabD0_pos hs).ne'
  apply (Cplx.mk.injEq _ _ _ _).mpr
  constructor
  · simp only [Cplx.add, Cplx.ofReal, lr4StabPolePlus, lr4StabPoleMinus, lr4StabD1]
    field_simp [hd0]
    ring
  · simp only [Cplx.add, Cplx.ofReal, lr4StabPolePlus, lr4StabPoleMinus]
    field_simp [hd0]
    ring

theorem lr4Stab_pole_prod (k s : ℝ) (hs : s ^ 2 = 2) :
    Cplx.mul (lr4StabPolePlus k s) (lr4StabPoleMinus k s)
      = Cplx.ofReal (lr4StabD2 k s / lr4StabD0 k s) := by
  have hd0 : lr4StabD0 k s ≠ 0 := (lr4StabD0_pos hs).ne'
  apply (Cplx.mk.injEq _ _ _ _).mpr
  constructor
  · simp only [Cplx.mul, Cplx.ofReal, lr4StabPolePlus, lr4StabPoleMinus, lr4StabD2]
    field_simp [hd0]
    simp only [lr4StabD0]
    nlinarith [hs]
  · simp only [Cplx.mul, Cplx.ofReal, lr4StabPolePlus, lr4StabPoleMinus, lr4StabD0]
    field_simp [hd0]
    ring

theorem lr4Stab_pole_diff_ne_zero {k s : ℝ} (hk : 0 < k) (hs : s ^ 2 = 2)
    (hspos : 0 < s) :
    Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s) ≠ Cplx.ofReal 0 := by
  intro h
  have him : (Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s)).im
      = 2 * (s * k) / lr4StabD0 k s := by
    simp only [Cplx.sub, Cplx.add, Cplx.neg, lr4StabPolePlus, lr4StabPoleMinus]
    ring
  have hzero : (Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s)).im = 0 := by
    rw [h]
    simp [Cplx.ofReal]
  rw [him] at hzero
  have hpos : 0 < 2 * (s * k) / lr4StabD0 k s :=
    div_pos (mul_pos (by norm_num) (mul_pos hspos hk)) (lr4StabD0_pos hs)
  linarith

theorem lr4Stab_pole_diff_normSq (k s : ℝ) (hs : s ^ 2 = 2) :
    Cplx.normSq (Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s))
      = 4 * (s * k) ^ 2 / lr4StabD0 k s ^ 2 := by
  have hd0 : lr4StabD0 k s ≠ 0 := (lr4StabD0_pos hs).ne'
  simp only [Cplx.normSq, Cplx.sub, Cplx.add, Cplx.neg, lr4StabPolePlus,
    lr4StabPoleMinus]
  field_simp [hd0]
  ring

theorem lr4Stab_update_step (k s : ℝ) (hs : s ^ 2 = 2) (y0 y1 : ℝ) :
    Cplx.sub
      (Cplx.ofReal (-(lr4StabD1 k s / lr4StabD0 k s) * y1
        - (lr4StabD2 k s / lr4StabD0 k s) * y0))
      (Cplx.mul (lr4StabPoleMinus k s) (Cplx.ofReal y1))
    = Cplx.mul (lr4StabPolePlus k s)
        (Cplx.sub (Cplx.ofReal y1)
          (Cplx.mul (lr4StabPoleMinus k s) (Cplx.ofReal y0))) := by
  have hd0 : lr4StabD0 k s ≠ 0 := (lr4StabD0_pos hs).ne'
  apply (Cplx.mk.injEq _ _ _ _).mpr
  constructor
  · simp only [Cplx.sub, Cplx.add, Cplx.neg, Cplx.mul, Cplx.ofReal, lr4StabPolePlus,
      lr4StabPoleMinus, lr4StabD1, lr4StabD2]
    field_simp [hd0]
    simp only [lr4StabD0]
    linear_combination (2 * k ^ 2 * y0) * hs
  · simp only [Cplx.sub, Cplx.add, Cplx.neg, Cplx.mul, Cplx.ofReal, lr4StabPolePlus,
      lr4StabPoleMinus]
    ring

theorem lr4Stab_update_step_minus (k s : ℝ) (hs : s ^ 2 = 2) (y0 y1 : ℝ) :
    Cplx.sub
      (Cplx.ofReal (-(lr4StabD1 k s / lr4StabD0 k s) * y1
        - (lr4StabD2 k s / lr4StabD0 k s) * y0))
      (Cplx.mul (lr4StabPolePlus k s) (Cplx.ofReal y1))
    = Cplx.mul (lr4StabPoleMinus k s)
        (Cplx.sub (Cplx.ofReal y1)
          (Cplx.mul (lr4StabPolePlus k s) (Cplx.ofReal y0))) := by
  have hd0 : lr4StabD0 k s ≠ 0 := (lr4StabD0_pos hs).ne'
  apply (Cplx.mk.injEq _ _ _ _).mpr
  constructor
  · simp only [Cplx.sub, Cplx.add, Cplx.neg, Cplx.mul, Cplx.ofReal, lr4StabPolePlus,
      lr4StabPoleMinus, lr4StabD1, lr4StabD2]
    field_simp [hd0]
    simp only [lr4StabD0]
    linear_combination (2 * k ^ 2 * y0) * hs
  · simp only [Cplx.sub, Cplx.add, Cplx.neg, Cplx.mul, Cplx.ofReal, lr4StabPolePlus,
      lr4StabPoleMinus]
    ring

theorem lr4Stab_update_bounded {k s : ℝ} (hk : 0 < k) (hs : s ^ 2 = 2)
    (hspos : 0 < s) (y : ℕ → ℝ)
    (hrec : ∀ n, y (n + 2) = -(lr4StabD1 k s / lr4StabD0 k s) * y (n + 1)
      - (lr4StabD2 k s / lr4StabD0 k s) * y n) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ n, |y n| ≤ C := by
  set u : ℕ → Cplx := fun n =>
    Cplx.sub (Cplx.ofReal (y (n + 1)))
      (Cplx.mul (lr4StabPoleMinus k s) (Cplx.ofReal (y n))) with hu
  set v : ℕ → Cplx := fun n =>
    Cplx.sub (Cplx.ofReal (y (n + 1)))
      (Cplx.mul (lr4StabPolePlus k s) (Cplx.ofReal (y n))) with hv
  have hu_step : ∀ n, u (n + 1) = Cplx.mul (lr4StabPolePlus k s) (u n) := by
    intro n
    have h := lr4Stab_update_step k s hs (y n) (y (n + 1))
    rw [← hrec n] at h
    simpa [hu, Nat.add_assoc] using h
  have hv_step : ∀ n, v (n + 1) = Cplx.mul (lr4StabPoleMinus k s) (v n) := by
    intro n
    have h := lr4Stab_update_step_minus k s hs (y n) (y (n + 1))
    rw [← hrec n] at h
    simpa [hv, Nat.add_assoc] using h
  have hu_pow : ∀ n, u n = Cplx.mul (Cplx.pow (lr4StabPolePlus k s) n) (u 0) := by
    intro n
    induction n with
    | zero => exact (Cplx.one_mul (u 0)).symm
    | succ n ih =>
        rw [hu_step n, ih, Cplx.pow_succ', ← Cplx.mul_assoc]
  have hv_pow : ∀ n, v n = Cplx.mul (Cplx.pow (lr4StabPoleMinus k s) n) (v 0) := by
    intro n
    induction n with
    | zero => exact (Cplx.one_mul (v 0)).symm
    | succ n ih =>
        rw [hv_step n, ih, Cplx.pow_succ', ← Cplx.mul_assoc]
  have hu_bound : ∀ n, Cplx.normSq (u n) ≤ Cplx.normSq (u 0) := by
    intro n
    rw [hu_pow n, Cplx.normSq_mul, Cplx.normSq_pow]
    have hz : Cplx.normSq (lr4StabPolePlus k s) ≤ 1 :=
      le_of_lt (lr4Stab_poles_lt_one hk hs hspos).1
    have hpow : Cplx.normSq (lr4StabPolePlus k s) ^ n ≤ 1 :=
      pow_le_one₀ (Cplx.normSq_nonneg _) hz
    calc Cplx.normSq (lr4StabPolePlus k s) ^ n * Cplx.normSq (u 0)
        ≤ 1 * Cplx.normSq (u 0) :=
          mul_le_mul_of_nonneg_right hpow (Cplx.normSq_nonneg _)
      _ = Cplx.normSq (u 0) := one_mul _
  have hv_bound : ∀ n, Cplx.normSq (v n) ≤ Cplx.normSq (v 0) := by
    intro n
    rw [hv_pow n, Cplx.normSq_mul, Cplx.normSq_pow]
    have hz : Cplx.normSq (lr4StabPoleMinus k s) ≤ 1 :=
      le_of_lt (lr4Stab_poles_lt_one hk hs hspos).2
    have hpow : Cplx.normSq (lr4StabPoleMinus k s) ^ n ≤ 1 :=
      pow_le_one₀ (Cplx.normSq_nonneg _) hz
    calc Cplx.normSq (lr4StabPoleMinus k s) ^ n * Cplx.normSq (v 0)
        ≤ 1 * Cplx.normSq (v 0) :=
          mul_le_mul_of_nonneg_right hpow (Cplx.normSq_nonneg _)
      _ = Cplx.normSq (v 0) := one_mul _
  have hkey : ∀ n, Cplx.mul (Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s))
      (Cplx.ofReal (y n)) = Cplx.sub (u n) (v n) := by
    intro n
    simp only [hu, hv, Cplx.sub, Cplx.add, Cplx.neg, Cplx.mul, Cplx.ofReal]
    apply (Cplx.mk.injEq _ _ _ _).mpr
    constructor <;> ring
  have hns_pos : 0 < Cplx.normSq
      (Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s)) := by
    rw [lr4Stab_pole_diff_normSq k s hs]
    have hsk : 0 < s * k := mul_pos hspos hk
    have hnum : 0 < 4 * (s * k) ^ 2 := by
      have h2 : 0 < (s * k) ^ 2 := pow_pos hsk 2
      nlinarith
    exact div_pos hnum (pow_pos (lr4StabD0_pos hs) 2)
  refine ⟨max 1 (2 * (Cplx.normSq (u 0) + Cplx.normSq (v 0))
      / Cplx.normSq (Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s))),
    le_trans (by norm_num : (0 : ℝ) ≤ 1) (le_max_left _ _), ?_⟩
  intro n
  have hstep : (4 * (s * k) ^ 2 / lr4StabD0 k s ^ 2) * (y n) ^ 2
      ≤ 2 * (Cplx.normSq (u 0) + Cplx.normSq (v 0)) := by
    have hmul := congrArg Cplx.normSq (hkey n)
    rw [Cplx.normSq_mul, Cplx.normSq_ofReal, lr4Stab_pole_diff_normSq k s hs] at hmul
    rw [hmul]
    calc Cplx.normSq (Cplx.sub (u n) (v n))
        ≤ 2 * (Cplx.normSq (u n) + Cplx.normSq (v n)) := Cplx.normSq_sub_le _ _
      _ ≤ 2 * (Cplx.normSq (u 0) + Cplx.normSq (v 0)) := by
          have h1 := hu_bound n
          have h2 := hv_bound n
          nlinarith
  have hy2 : (y n) ^ 2 ≤ 2 * (Cplx.normSq (u 0) + Cplx.normSq (v 0))
      / Cplx.normSq (Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s)) := by
    rw [le_div_iff₀ hns_pos, lr4Stab_pole_diff_normSq k s hs]
    have hs' := hstep
    rw [mul_comm] at hs'
    linarith
  by_cases hsmall : |y n| ≤ 1
  · exact le_trans hsmall (le_max_left _ _)
  · have hgt : 1 < |y n| := lt_of_not_ge hsmall
    calc |y n| ≤ (y n) ^ 2 := by
          nlinarith [hgt, abs_nonneg (y n), sq_abs (y n)]
      _ ≤ max 1 (2 * (Cplx.normSq (u 0) + Cplx.normSq (v 0))
            / Cplx.normSq (Cplx.sub (lr4StabPolePlus k s) (lr4StabPoleMinus k s))) :=
          le_trans hy2 (le_max_right _ _)

end abras_verified_core_verify

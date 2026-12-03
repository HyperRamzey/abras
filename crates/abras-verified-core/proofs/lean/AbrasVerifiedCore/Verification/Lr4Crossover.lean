/-
  H15 — exact magnitude flatness of the causal LR4 crossover.

  Models `lr4_pair` in `crates/abras-core/src/plus.rs`, whose docstring states
  "Strictly causal, `|H_lo + H_hi| == 1.0` everywhere".  With
  `k = tan (pi * fc / fs)` and `s` standing for `sqrt 2`, the Rust code builds
  one bilinear Butterworth section

      D(u)  = (1 + s k + k^2) + 2 (k^2 - 1) u + (1 - s k + k^2) u^2
      L(u)  = k^2 (1 + u)^2 / D(u)
      H(u)  = (1 - u)^2 / D(u)

  evaluates both at `u = z^-1`, and returns `(L^2, H^2)` — the two cascaded
  second-order sections of the 4th-order Linkwitz-Riley split.  This file
  proves, over `C`, for every `k > 0`, every `s` with `s^2 = 2`, and every
  `z` on the unit circle (the DFT evaluation circle, `|z| = 1`):

  * the denominator does not vanish (`lr4_den_ne_zero`), so both bands are
    well defined on the evaluation circle;
  * the summed magnitude is exactly one (`lr4_magnitude_flat`).

  The proof is the exact continuous-time identity
  `LP4 + HP4 = (s^2 - sqrt2 s + 1)/(s^2 + sqrt2 s + 1)` transported through
  the bilinear map: the sum is a second-order allpass, whose magnitude is one
  on the unit circle.  Everything here is exact real/complex algebra; the
  `f64` evaluation in Rust is a separate arithmetic concern.
-/

import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Complex.Norm
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Push
import Mathlib.Tactic.Ring

open scoped ComplexConjugate

namespace abras_verified_core_verify

/-- First denominator coefficient `1 + s k + k^2`. -/
def lr4D0 (k s : ℝ) : ℝ := 1 + s * k + k ^ 2

/-- Second denominator coefficient `2 (k^2 - 1)`. -/
def lr4D1 (k s : ℝ) : ℝ := 2 * (k ^ 2 - 1)

/-- Third denominator coefficient `1 - s k + k^2`. -/
def lr4D2 (k s : ℝ) : ℝ := 1 - s * k + k ^ 2

/-- Denominator of the bilinear Butterworth section at `u`. -/
noncomputable def lr4DenAt (k s : ℝ) (u : ℂ) : ℂ :=
  (lr4D0 k s : ℂ) + (lr4D1 k s : ℂ) * u + (lr4D2 k s : ℂ) * u ^ 2

/-- Reversed-coefficient numerator produced by the sum of the squared bands. -/
noncomputable def lr4NumAt (k s : ℝ) (u : ℂ) : ℂ :=
  (lr4D2 k s : ℂ) + (lr4D1 k s : ℂ) * u + (lr4D0 k s : ℂ) * u ^ 2

/-- Denominator at `u = z^-1`, exactly as evaluated by the Rust code. -/
noncomputable def lr4Den (k s : ℝ) (z : ℂ) : ℂ := lr4DenAt k s z⁻¹

/-- Low band: square of the bilinear Butterworth low-pass section. -/
noncomputable def lr4Lo (k s : ℝ) (z : ℂ) : ℂ :=
  ((k : ℂ) ^ 2 * (1 + z⁻¹) ^ 2 / lr4Den k s z) ^ 2

/-- High band: square of the bilinear Butterworth high-pass section. -/
noncomputable def lr4Hi (k s : ℝ) (z : ℂ) : ℂ :=
  ((1 - z⁻¹) ^ 2 / lr4Den k s z) ^ 2

/-- On the unit circle, `z^-1` is the complex conjugate. -/
theorem lr4_unit_inv_eq_conj {z : ℂ} (hz : ‖z‖ = 1) : z⁻¹ = conj z := by
  rw [Complex.inv_def, Complex.normSq_eq_norm_sq, hz]
  norm_num

/-- The reversed-coefficient numerator has the same modulus as the denominator
on the unit circle: it equals `z^-2` times the real-coefficient polynomial
`d0 + d1 z + d2 z^2`, whose conjugate is the denominator. -/
theorem lr4_num_abs_eq_den (k s : ℝ) {z : ℂ} (hz : ‖z‖ = 1) :
    ‖lr4NumAt k s z⁻¹‖ = ‖lr4Den k s z‖ := by
  have hz0 : z ≠ 0 := by
    intro h
    rw [h, norm_zero] at hz
    exact zero_ne_one hz
  have hz1 : z⁻¹ = conj z := lr4_unit_inv_eq_conj hz
  have hnum : lr4NumAt k s z⁻¹
      = z⁻¹ ^ 2 *
        ((lr4D0 k s : ℂ) + (lr4D1 k s : ℂ) * z + (lr4D2 k s : ℂ) * z ^ 2) := by
    unfold lr4NumAt
    field_simp [hz0]
    ring
  have hD : lr4Den k s z
      = conj
        ((lr4D0 k s : ℂ) + (lr4D1 k s : ℂ) * z + (lr4D2 k s : ℂ) * z ^ 2) := by
    unfold lr4Den lr4DenAt
    rw [hz1]
    simp only [map_add, map_mul, map_pow, Complex.conj_ofReal]
  rw [hnum, hD, norm_mul, norm_pow, Complex.norm_conj]
  have hz1norm : ‖z⁻¹‖ = 1 := by rw [norm_inv, hz, inv_one]
  rw [hz1norm]
  ring

/-- The denominator never vanishes on the unit circle. -/
theorem lr4_den_ne_zero {k s : ℝ} (hk : 0 < k) (hs : s ^ 2 = 2) {z : ℂ}
    (hz : ‖z‖ = 1) : lr4Den k s z ≠ 0 := by
  have hz1 : z⁻¹ = conj z := lr4_unit_inv_eq_conj hz
  have hD : lr4Den k s z
      = conj
        ((lr4D0 k s : ℂ) + (lr4D1 k s : ℂ) * z + (lr4D2 k s : ℂ) * z ^ 2) := by
    unfold lr4Den lr4DenAt
    rw [hz1]
    simp only [map_add, map_mul, map_pow, Complex.conj_ofReal]
  set x : ℝ := z.re
  set y : ℝ := z.im
  have hxy : x ^ 2 + y ^ 2 = 1 := by
    have h := Complex.normSq_eq_norm_sq z
    rw [Complex.normSq_apply, hz] at h
    norm_num at h
    have hx : x = z.re := rfl
    have hy : y = z.im := rfl
    rw [hx, hy]
    nlinarith
  have hy2 : y ^ 2 = 1 - x ^ 2 := by linarith
  have hWre : ((lr4D0 k s : ℂ) + (lr4D1 k s : ℂ) * z + (lr4D2 k s : ℂ) * z ^ 2).re
      = lr4D0 k s + lr4D1 k s * x + lr4D2 k s * (x ^ 2 - y ^ 2) := by
    simp only [Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
      pow_two]
    ring
  have hWim : ((lr4D0 k s : ℂ) + (lr4D1 k s : ℂ) * z + (lr4D2 k s : ℂ) * z ^ 2).im
      = lr4D1 k s * y + lr4D2 k s * (2 * x * y) := by
    simp only [Complex.add_im, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
      pow_two]
    ring
  have hform : Complex.normSq (lr4Den k s z)
      = 4 * ((1 + k ^ 4) * x ^ 2 + 2 * (k ^ 4 - 1) * x + (1 + k ^ 4)) := by
    rw [hD, Complex.normSq_conj, Complex.normSq_apply, hWre, hWim]
    unfold lr4D0 lr4D1 lr4D2
    ring_nf
    have hy4 : y ^ 4 = (1 - x ^ 2) ^ 2 := by
      rw [show y ^ 4 = (y ^ 2) ^ 2 by ring, hy2]
    rw [hy4, hy2]
    ring_nf
    rw [hs]
    ring
  intro hzero
  have hpos : 0 < Complex.normSq (lr4Den k s z) := by
    rw [hform]
    have hk4 : (0 : ℝ) < k ^ 4 := by positivity
    have hkey : (1 + k ^ 4) *
        ((1 + k ^ 4) * x ^ 2 + 2 * (k ^ 4 - 1) * x + (1 + k ^ 4))
        = ((1 + k ^ 4) * x + (k ^ 4 - 1)) ^ 2 + 4 * k ^ 4 := by ring
    nlinarith [sq_nonneg ((1 + k ^ 4) * x + (k ^ 4 - 1))]
  rw [hzero] at hpos
  simp at hpos

/-- Polynomial identity behind the crossover sum: the squared-band numerator
`k^4 (1 + u)^4 + (1 - u)^4` factors as the reversed-coefficient numerator
times the denominator.  The only `sqrt 2` fact used is `s^2 = 2`. -/
theorem lr4_poly_identity (k s : ℝ) (hs : s ^ 2 = 2) (u : ℂ) :
    (k : ℂ) ^ 4 * (1 + u) ^ 4 + (1 - u) ^ 4
      = lr4NumAt k s u * lr4DenAt k s u := by
  have hsC : (s : ℂ) ^ 2 = 2 := by
    rw [← Complex.ofReal_pow, hs]
    norm_num
  unfold lr4NumAt lr4DenAt lr4D0 lr4D1 lr4D2
  push_cast
  linear_combination ((k : ℂ) ^ 2 * (u - 1) ^ 2 * (u + 1) ^ 2) * hsC

/-- H15: the causal LR4 crossover is magnitude-flat.  For every `k > 0`
(every crossover frequency below Nyquist), every `s` with `s^2 = 2`, and
every `z` on the unit circle, the summed magnitude of the two squared bands
is exactly one. -/
theorem lr4_magnitude_flat (k s : ℝ) (hk : 0 < k) (hs : s ^ 2 = 2) {z : ℂ}
    (hz : ‖z‖ = 1) : ‖lr4Lo k s z + lr4Hi k s z‖ = 1 := by
  have hDne : lr4Den k s z ≠ 0 := lr4_den_ne_zero hk hs hz
  have hpoly := lr4_poly_identity k s hs z⁻¹
  have hpoly' : (k : ℂ) ^ 4 * (1 + 1 / z) ^ 4 + (1 - 1 / z) ^ 4
      = lr4NumAt k s (1 / z) * lr4DenAt k s (1 / z) := by
    simpa only [← one_div] using hpoly
  have hsum : lr4Lo k s z + lr4Hi k s z
      = lr4NumAt k s z⁻¹ / lr4Den k s z := by
    have hDne' : lr4DenAt k s z⁻¹ ≠ 0 := hDne
    unfold lr4Lo lr4Hi lr4Den
    field_simp [hDne']
    linear_combination hpoly'
  rw [hsum, div_eq_mul_inv, norm_mul, norm_inv, lr4_num_abs_eq_den k s hz]
  have hnorm : ‖lr4Den k s z‖ ≠ 0 := by
    intro hzero
    have hns : Complex.normSq (lr4Den k s z) = 0 := by
      rw [Complex.normSq_eq_norm_sq, hzero]
      norm_num
    exact hDne (Complex.normSq_eq_zero.mp hns)
  exact mul_inv_cancel₀ hnorm

end abras_verified_core_verify

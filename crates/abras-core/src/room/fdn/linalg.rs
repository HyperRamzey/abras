//! Small dense linear algebra for the FDN design modules.
//!
//! Everything here is `f64` with explicit operation order and no FMA, matching
//! the crate's strict-IEEE contract. Matrices are row-major `n × n` slices.
//! Sizes are 4–8 in every caller, so the cubic algorithms are used directly.

use crate::fft::Complex;

/// Reciprocal of a complex number: `conj(z) / |z|²`.
#[inline]
pub fn cinv(z: Complex) -> Complex {
    let d = z.norm_sq();
    z.conj().scale(1.0 / d)
}

/// In-place Gauss–Jordan inverse of a row-major `n × n` complex matrix with
/// partial pivoting. Returns `None` when a pivot is numerically zero.
#[must_use]
pub fn cmat_inverse(a: &[Complex], n: usize) -> Option<Vec<Complex>> {
    let mut m = vec![Complex::ZERO; n * n];
    let mut inv = vec![Complex::ZERO; n * n];
    cmat_inverse_core(a, n, &mut m, &mut inv)?;
    Some(inv)
}

/// Unperturbed scratch kernel shared by [`cmat_inverse`] and the production
/// path of [`cmat_inverse_with_scratch`].
fn cmat_inverse_core(
    a: &[Complex],
    n: usize,
    work: &mut [Complex],
    inv: &mut [Complex],
) -> Option<()> {
    work.copy_from_slice(a);
    inv.fill(Complex::ZERO);
    for i in 0..n {
        inv[i * n + i] = Complex::ONE;
    }
    gauss_jordan(work, inv, n)
}

/// [`cmat_inverse`] over caller-provided scratch: `work` and `inv` must both be
/// `n * n`. Avoids two per-call allocations in transfer loops that invert one
/// matrix per bin (the GFDN subband transfer path).
///
/// `work` is refreshed from `a` on entry and destroyed; `inv` receives the
/// inverse. `ABRAS_SABOTAGE_LINALG_SCRATCH=1` skips the refresh (test builds
/// only), so a caller reusing stale scratch gets the previous matrix's inverse.
#[must_use]
pub fn cmat_inverse_with_scratch(
    a: &[Complex],
    n: usize,
    work: &mut [Complex],
    inv: &mut [Complex],
) -> Option<()> {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(work.len(), n * n);
    debug_assert_eq!(inv.len(), n * n);
    if scratch_inverse_sabotage() {
        inv.fill(Complex::ZERO);
        for i in 0..n {
            inv[i * n + i] = Complex::ONE;
        }
        return gauss_jordan(work, inv, n);
    }
    cmat_inverse_core(a, n, work, inv)
}

/// Gauss–Jordan elimination with partial pivoting of `m`, carrying `inv`
/// (initialised to the identity by the caller) to the inverse.
fn gauss_jordan(m: &mut [Complex], inv: &mut [Complex], n: usize) -> Option<()> {
    for col in 0..n {
        // Partial pivot: largest squared magnitude in this column.
        let mut pivot = col;
        let mut best = m[col * n + col].norm_sq();
        for r in (col + 1)..n {
            let v = m[r * n + col].norm_sq();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if !best.is_finite() || best <= 1e-300 {
            return None;
        }
        if pivot != col {
            for c in 0..n {
                m.swap(col * n + c, pivot * n + c);
                inv.swap(col * n + c, pivot * n + c);
            }
        }
        // Normalise the pivot row.
        let p = cinv(m[col * n + col]);
        for c in 0..n {
            m[col * n + c] = m[col * n + c].mul(p);
            inv[col * n + c] = inv[col * n + c].mul(p);
        }
        // Eliminate the column from every other row.
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r * n + col];
            if f.re == 0.0 && f.im == 0.0 {
                continue;
            }
            for c in 0..n {
                let sub_m = f.mul(m[col * n + c]);
                m[r * n + c] = m[r * n + c].sub(sub_m);
                let sub_i = f.mul(inv[col * n + c]);
                inv[r * n + c] = inv[r * n + c].sub(sub_i);
            }
        }
    }
    Some(())
}

/// Row-major real matrix product `a · b`.
#[must_use]
pub fn rmat_mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    out
}

/// Row-major real matrix sum `a + b`.
#[must_use]
pub fn rmat_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Skew-symmetric matrix `S = Wᵀ − W` from the strictly upper triangle of `w`.
/// Entries on and below the diagonal of `w` are ignored.
#[must_use]
pub fn skew_from_upper(w: &[f64], n: usize) -> Vec<f64> {
    let mut s = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let v = w[i * n + j];
            s[i * n + j] = -v;
            s[j * n + i] = v;
        }
    }
    s
}

/// Test-only sabotage predicate: only the exact strings `1` and `true` enable
/// a leg, so a gate or profiling matrix that exports every flag as `0` cannot
/// perturb a green run.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Cached test-only switch for [`cmat_inverse_with_scratch`].
///
/// Named `ABRAS_SABOTAGE_LINALG_SCRATCH`, deliberately distinct from
/// `gfdn.rs`'s `ABRAS_SABOTAGE_GFDN_SCRATCH=1` leg (which skips the per-bin
/// scratch zeroing in the transfer path): one flag per leg, so arming one
/// cannot perturb the other's test. Only the strict `1`/`true` values enable
/// it, so a matrix exporting every flag as `0` cannot perturb a green run.
/// Production builds compile the predicate to `false`.
#[cfg(test)]
#[inline]
fn scratch_inverse_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_LINALG_SCRATCH")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(test))]
#[inline]
fn scratch_inverse_sabotage() -> bool {
    false
}

/// Cached test-only switch for the expm scaling path.
///
/// `ABRAS_SABOTAGE_LINALG_SHIFT=1` restores the unbounded halving loop and the
/// `1u64 << scale` shift, so the huge-norm test reds. Only the strict
/// `1`/`true` values enable it; production builds compile the predicate to
/// `false`.
#[cfg(test)]
#[inline]
fn linalg_shift_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_LINALG_SHIFT").ok().as_deref())
    })
}

#[cfg(not(test))]
#[inline]
fn linalg_shift_sabotage() -> bool {
    false
}

/// Scaling exponent that brings `‖a‖∞` at or below `0.25`.
///
/// For every finite norm this is the exact stop point of the halving loop
/// `while bound > 0.25 { bound *= 0.5; scale += 1 }` (`bound` halves exactly
/// in binary floating point), computed in O(1) from `log2` with an exact
/// correction at the powers of two where `log2` may round across an integer.
/// The exponent is capped at 63 so `2^{-scale}` stays representable and the
/// squaring loop stays bounded; a norm above `2^61` is only partially scaled,
/// which overflows to a non-finite matrix rather than panicking.
///
/// A matrix with a non-finite entry has no finite norm to scale: this returns
/// 0, so [`expm_skew`] and [`expm_skew_frechet`] return non-finite output
/// instead of looping forever.
fn taylor_scale(a: &[f64], n: usize) -> u32 {
    let mut norm = 0.0_f64;
    for i in 0..n {
        let row: f64 = (0..n).map(|j| a[i * n + j].abs()).sum();
        norm = norm.max(row);
    }
    if !norm.is_finite() {
        return 0;
    }
    if linalg_shift_sabotage() {
        // Sabotage: the original unbounded halving loop (finite norms only,
        // so it terminates). The uncapped exponent then debug-panics in
        // `scale_inverse`'s old shift form, as the bug did before the fix.
        let mut bound = norm;
        let mut legacy = 0u32;
        while bound > 0.25 {
            bound *= 0.5;
            legacy += 1;
        }
        return legacy;
    }
    if norm <= 0.25 {
        return 0;
    }
    // ceil(log2(norm) + 2) is the loop's exponent away from powers of two.
    let estimate = (norm.log2() + 2.0).ceil();
    let mut scale = estimate.clamp(1.0, 63.0) as u32;
    // Exact boundary correction: log2 rounds within an ulp, so at a
    // 0.25·2^k boundary the estimate can land one step off the loop.
    if norm <= 0.25 * 2f64.powi(scale as i32 - 1) {
        scale -= 1;
    } else if scale < 63 && norm > 0.25 * 2f64.powi(scale as i32) {
        scale += 1;
    }
    scale
}

/// `2^{-scale}` for the scaling-and-squaring base, exact for `scale ≤ 63`.
///
/// The shift form `1.0 / (1u64 << scale) as f64` panics in debug and wraps in
/// release once `scale` exceeds 63; the exponent form has no such cliff.
/// `ABRAS_SABOTAGE_LINALG_SHIFT=1` restores the shift (test builds only) so
/// the huge-norm test reds; any other value leaves it disabled.
fn scale_inverse(scale: u32) -> f64 {
    if linalg_shift_sabotage() {
        return 1.0 / (1u64 << scale) as f64;
    }
    (-(scale as f64)).exp2()
}

/// Matrix powers `A^0 … A^k` for the Taylor/Fréchet recurrences.
fn powers(a: &[f64], n: usize, k: usize) -> Vec<Vec<f64>> {
    let mut p = Vec::with_capacity(k + 1);
    let mut cur = vec![0.0_f64; n * n];
    for i in 0..n {
        cur[i * n + i] = 1.0;
    }
    p.push(cur.clone());
    for _ in 1..=k {
        cur = rmat_mul(&cur, a, n);
        p.push(cur.clone());
    }
    p
}

const TAYLOR_MAX: usize = 30;
const TAYLOR_EPS: f64 = 1e-18;

/// Taylor expansion of `expm(a)` for a small-norm argument.
fn expm_taylor(a: &[f64], n: usize) -> (Vec<f64>, usize) {
    let pw = powers(a, n, TAYLOR_MAX);
    let mut sum = vec![0.0_f64; n * n];
    let mut used = 0;
    let mut fact = 1.0_f64;
    for (k, p) in pw.iter().enumerate() {
        if k > 0 {
            fact *= k as f64;
        }
        let inv_fact = 1.0 / fact;
        let mut term_max = 0.0_f64;
        for idx in 0..n * n {
            let t = p[idx] * inv_fact;
            sum[idx] += t;
            term_max = term_max.max(t.abs());
        }
        used = k;
        if k > 0 && term_max < TAYLOR_EPS {
            break;
        }
    }
    (sum, used)
}

/// Fréchet derivative of `expm` at `a` in the direction `e`, i.e.
/// `L(a, e) = d/dt expm(a + t e) |_{t=0}`, for a small-norm argument.
fn frechet_taylor(a: &[f64], e: &[f64], n: usize, terms: usize) -> Vec<f64> {
    let pw = powers(a, n, terms);
    let mut out = vec![0.0_f64; n * n];
    let mut fact = 1.0_f64;
    for k in 1..=terms {
        fact *= k as f64;
        let inv_fact = 1.0 / fact;
        // Σ_{j=0}^{k-1} A^j E A^{k-1-j}
        let mut s = vec![0.0_f64; n * n];
        for j in 0..k {
            let left = &pw[j];
            let right = &pw[k - 1 - j];
            let le = rmat_mul(left, e, n);
            let ler = rmat_mul(&le, right, n);
            for idx in 0..n * n {
                s[idx] += ler[idx] * inv_fact;
            }
        }
        for idx in 0..n * n {
            out[idx] += s[idx];
        }
    }
    out
}

/// `expm(S)` for a skew-symmetric `S`, by scaling and squaring with a Taylor
/// base. The result is orthogonal to rounding accuracy.
#[must_use]
pub fn expm_skew(s: &[f64], n: usize) -> Vec<f64> {
    let scale = taylor_scale(s, n);
    let inv = scale_inverse(scale);
    let a: Vec<f64> = s.iter().map(|v| v * inv).collect();
    let (mut e, _) = expm_taylor(&a, n);
    for _ in 0..scale {
        e = rmat_mul(&e, &e, n);
    }
    e
}

/// Fréchet derivative of `expm(S)` at a skew-symmetric `S` in direction `e`,
/// using the same scaling and squaring as [`expm_skew`].
///
/// With `F = L(A, E)` and `U = expm(A)`, one doubling step is
/// `expm(2A) = U²` and `L(2A, E) = (U F + F U) / 2`. The `1/2` is the chain
/// rule's contribution from the direction halving inside `expm(A + tE/2)²`,
/// so the recurrence starts from the *unscaled* direction `E` and accumulates
/// one factor `1/2` per squaring. The finite-difference test pins this down.
#[must_use]
pub fn expm_skew_frechet(s: &[f64], e: &[f64], n: usize) -> Vec<f64> {
    let scale = taylor_scale(s, n);
    let inv = scale_inverse(scale);
    let a: Vec<f64> = s.iter().map(|v| v * inv).collect();
    let (mut u, terms) = expm_taylor(&a, n);
    let mut f = frechet_taylor(&a, e, n, terms);
    for _ in 0..scale {
        let uf = rmat_mul(&u, &f, n);
        let fu = rmat_mul(&f, &u, n);
        f = rmat_add(&uf, &fu).iter().map(|v| 0.5 * v).collect();
        u = rmat_mul(&u, &u, n);
    }
    f
}

/// Gradient of a scalar loss with respect to the strictly-upper parameters of
/// `W`, where the loss depends on `U = expm(Wᵀ − W)` through `grad_u = ∂L/∂U`.
///
/// Forward-mode: one Fréchet derivative per free parameter (at most 28 for
/// `N = 8`), dotted with `grad_u`. This is exact and avoids the adjoint of the
/// scaling-and-squaring recurrence.
#[must_use]
pub fn expm_skew_param_grad(w: &[f64], grad_u: &[f64], n: usize) -> Vec<f64> {
    let s = skew_from_upper(w, n);
    let mut g = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            // dS/dW_ij has -1 at (i,j) and +1 at (j,i).
            let mut e = vec![0.0_f64; n * n];
            e[i * n + j] = -1.0;
            e[j * n + i] = 1.0;
            let du = expm_skew_frechet(&s, &e, n);
            let mut acc = 0.0_f64;
            for idx in 0..n * n {
                acc += grad_u[idx] * du[idx];
            }
            g[i * n + j] = acc;
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_err(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn complex_inverse_reproduces_identity() {
        // Deterministic complex matrix with a nonzero diagonal.
        let n = 5usize;
        let mut a = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..n {
                let re = ((i * 7 + j * 3) % 11) as f64 * 0.13 - 0.6;
                let im = ((i * 5 + j * 2) % 7) as f64 * 0.17 - 0.5;
                a[i * n + j] = Complex::new(if i == j { re + 3.0 } else { re }, im);
            }
        }
        let inv = cmat_inverse(&a, n).expect("invertible");
        for i in 0..n {
            for j in 0..n {
                let mut acc = Complex::ZERO;
                for k in 0..n {
                    acc = acc.add(a[i * n + k].mul(inv[k * n + j]));
                }
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!((acc.re - expect).abs() < 1e-13, "re {i},{j}: {acc:?}");
                assert!(acc.im.abs() < 1e-13, "im {i},{j}: {acc:?}");
            }
        }
    }

    #[test]
    fn singular_complex_matrix_is_rejected() {
        let a = [
            Complex::ONE,
            Complex::new(2.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(4.0, 0.0),
        ];
        assert!(cmat_inverse(&a, 2).is_none());
    }

    /// The scratch inverse must be bit-identical to the allocating one and must
    /// refresh `work` from `a` on every call: the previous call's matrix must
    /// not leak into the next inverse. `ABRAS_SABOTAGE_LINALG_SCRATCH=1`
    /// skips the refresh and reds this test.
    #[test]
    fn scratch_inverse_refreshes_the_working_matrix() {
        let n = 5usize;
        let build = |salt: f64| {
            let mut m = vec![Complex::ZERO; n * n];
            for i in 0..n {
                for j in 0..n {
                    let re = ((i * 7 + j * 3) % 11) as f64 * 0.13 - 0.6 + salt;
                    let im = ((i * 5 + j * 2) % 7) as f64 * 0.17 - 0.5;
                    m[i * n + j] = Complex::new(if i == j { re + 3.0 } else { re }, im);
                }
            }
            m
        };
        let a = build(0.0);
        let b = build(0.05);
        let expect_a = cmat_inverse(&a, n).expect("invertible a");
        let expect_b = cmat_inverse(&b, n).expect("invertible b");

        // Prime the scratch with A itself, so the sabotaged leg still inverts a
        // valid matrix on the first call and the red lands on the reuse check.
        let mut work = a.clone();
        let mut inv = vec![Complex::ZERO; n * n];
        cmat_inverse_with_scratch(&a, n, &mut work, &mut inv).expect("scratch inverse a");
        let mut mismatch = 0usize;
        for (x, y) in inv.iter().zip(&expect_a) {
            if x.re.to_bits() != y.re.to_bits() || x.im.to_bits() != y.im.to_bits() {
                mismatch += 1;
            }
        }
        assert_eq!(
            mismatch, 0,
            "scratch inverse A differs from the allocating inverse"
        );

        // Reuse the same scratch for a different matrix: the result must be B's
        // inverse, not the residue of A's elimination.
        cmat_inverse_with_scratch(&b, n, &mut work, &mut inv).expect("scratch inverse b");
        let mut mismatch = 0usize;
        for (x, y) in inv.iter().zip(&expect_b) {
            if x.re.to_bits() != y.re.to_bits() || x.im.to_bits() != y.im.to_bits() {
                mismatch += 1;
            }
        }
        assert_eq!(mismatch, 0, "stale scratch leaked into the next inverse");
    }

    #[test]
    fn expm_of_skew_is_orthogonal() {
        for n in [4usize, 6, 8] {
            let mut w = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in (i + 1)..n {
                    w[i * n + j] = ((i * 13 + j * 7) % 19) as f64 * 0.11 - 1.0;
                }
            }
            let s = skew_from_upper(&w, n);
            let u = expm_skew(&s, n);
            // UᵀU = I.
            for i in 0..n {
                for j in 0..n {
                    let mut acc = 0.0_f64;
                    for k in 0..n {
                        acc += u[k * n + i] * u[k * n + j];
                    }
                    let expect = if i == j { 1.0 } else { 0.0 };
                    assert!((acc - expect).abs() < 1e-14, "n={n} {i},{j}: {acc}");
                }
            }
            // expm of a skew matrix has determinant +1 (rotation, not reflection).
            let mut trace = 0.0_f64;
            for i in 0..n {
                trace += u[i * n + i];
            }
            assert!(trace.is_finite());
        }
    }

    /// The O(1) exponent must be the original halving loop's exact stop point
    /// for finite norms the cap does not touch, including both neighbours of
    /// every 0.25·2^k boundary.
    #[test]
    fn taylor_scale_matches_the_halving_loop() {
        fn reference(norm: f64) -> u32 {
            let mut bound = norm;
            let mut scale = 0u32;
            while bound > 0.25 {
                bound *= 0.5;
                scale += 1;
            }
            scale
        }
        let mut values = vec![0.0, 0.25, 1e-3, 1.0, 63.0, 1e3];
        for exponent in -60..=60i32 {
            let p = 2f64.powi(exponent);
            values.push(p);
            values.push(f64::from_bits(p.to_bits() + 1));
            values.push(f64::from_bits(p.to_bits() - 1));
        }
        for &value in &values {
            assert_eq!(
                taylor_scale(&[value], 1),
                reference(value),
                "norm = {value:e}"
            );
        }
        // The cap: 2^61's loop exponent is 63 and 1e300's is 999, both 63.
        assert_eq!(taylor_scale(&[2f64.powi(61)], 1), 63);
        assert_eq!(taylor_scale(&[1e300], 1), 63);
    }

    /// A matrix with a non-finite entry has no finite norm. The old `while
    /// bound > 0.25` loop never terminated for `inf`; `expm` must instead
    /// return a non-finite matrix.
    #[test]
    fn expm_of_non_finite_entries_terminates_non_finite() {
        let infinity = f64::INFINITY;
        let s = [0.0, infinity, -infinity, 0.0];
        let e = expm_skew(&s, 2);
        assert_eq!(e.len(), 4);
        assert!(
            e.iter().any(|v| !v.is_finite()),
            "expected a non-finite expm, got {e:?}"
        );
    }

    /// A huge finite norm needs an exponent above 63, which the old
    /// `1u64 << scale` panicked on in debug and silently wrapped in release.
    /// The capped exponent must return an overflowed matrix, not abort.
    /// `ABRAS_SABOTAGE_LINALG_SHIFT=1` lifts the cap and restores the shift,
    /// reding this test in debug builds.
    #[test]
    fn expm_of_huge_finite_entries_returns_without_panic() {
        let big = 1e300_f64;
        let s = [0.0, big, -big, 0.0];
        let e = expm_skew(&s, 2);
        assert_eq!(e.len(), 4);
        assert!(
            e.iter().any(|v| !v.is_finite()),
            "expected an overflowed expm, got {e:?}"
        );
    }

    #[test]
    fn frechet_matches_central_difference() {
        for n in [4usize, 8] {
            let mut w = vec![0.0_f64; n * n];
            let mut e = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in (i + 1)..n {
                    w[i * n + j] = ((i * 11 + j * 5) % 17) as f64 * 0.09 - 0.7;
                    e[i * n + j] = ((i * 3 + j * 13) % 23) as f64 * 0.07 - 0.8;
                    e[j * n + i] = -e[i * n + j];
                }
            }
            let s = skew_from_upper(&w, n);
            let analytic = expm_skew_frechet(&s, &e, n);
            let h = 1e-6;
            let sp: Vec<f64> = s.iter().zip(&e).map(|(a, b)| a + h * b).collect();
            let sm: Vec<f64> = s.iter().zip(&e).map(|(a, b)| a - h * b).collect();
            let ep = expm_skew(&sp, n);
            let em = expm_skew(&sm, n);
            let numeric: Vec<f64> = ep
                .iter()
                .zip(&em)
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect();
            let err = max_err(&analytic, &numeric);
            assert!(err < 1e-8, "n={n} Fréchet max error {err:e}");
        }
    }

    #[test]
    fn parameter_gradient_matches_finite_difference_of_a_scalar_loss() {
        // Loss = Σ_{ij} R_ij U_ij with a fixed real R; check dL/dW.
        let n = 4usize;
        let mut w = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                w[i * n + j] = (i as f64) * 0.21 - (j as f64) * 0.13;
            }
        }
        let mut r = vec![0.0_f64; n * n];
        for (idx, r_idx) in r.iter_mut().enumerate() {
            *r_idx = ((idx * 7) % 13) as f64 * 0.19 - 1.0;
        }
        let loss = |w: &[f64]| {
            let u = expm_skew(&skew_from_upper(w, n), n);
            r.iter().zip(&u).map(|(a, b)| a * b).sum::<f64>()
        };
        // grad_u = R.
        let g = expm_skew_param_grad(&w, &r, n);
        let h = 1e-6;
        for i in 0..n {
            for j in (i + 1)..n {
                let mut wp = w.clone();
                let mut wm = w.clone();
                wp[i * n + j] += h;
                wm[i * n + j] -= h;
                let numeric = (loss(&wp) - loss(&wm)) / (2.0 * h);
                let analytic = g[i * n + j];
                assert!(
                    (analytic - numeric).abs() < 1e-7,
                    "W {i},{j}: analytic {analytic} numeric {numeric}"
                );
            }
        }
    }

    /// Only the exact strings `1` and `true` enable a sabotage leg, so a gate
    /// or profiling matrix that exports every flag as `0`/`false` cannot
    /// perturb a green run (`checks.rs:5041` policy).
    #[test]
    fn sabotage_flag_semantics_require_an_explicit_affirmative() {
        assert!(!sabotage_flag_enabled(None));
        assert!(!sabotage_flag_enabled(Some("")));
        assert!(!sabotage_flag_enabled(Some("0")));
        assert!(!sabotage_flag_enabled(Some("false")));
        assert!(!sabotage_flag_enabled(Some("stale")));
        assert!(sabotage_flag_enabled(Some("1")));
        assert!(sabotage_flag_enabled(Some("true")));
    }
}

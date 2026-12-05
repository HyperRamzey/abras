//! Order-7 Higher-Order Ambisonics (64 real SH channels), MagLS binaural decoding,
//! spherical-harmonic tapering, and perceptually informed all-pass decorrelation.
//!
//! 1. **Order-7 Real Spherical Harmonics (`64 = (7+1)²` channels, ACN/N3D)** with
//!    exact `9 × 16 = 144`-point Gauss–Legendre spherical quadrature (`Y^T W Y = I_64`
//!    to `< 1e-14`).
//! 2. **Schörkhuber, Zaunschirm & Höldrich (DAGA 2018)** & **Deppisch, Helmholz &
//!    Ahrens (IEEE/ACM TASLP 2022)** — **MagLS** binaural HOA decoding: uses exact
//!    Least-Squares SH projection below `f_c ≈ 1.5 kHz` (preserving exact ITD/phase)
//!    and phase-unconstrained Magnitude Least-Squares above `f_c` (eliminating
//!    spatial-aliasing HF rolloff).
//! 3. **Hold, Gamper, Pulkki, Raghuvanshi & Tashev (IEEE ICASSP 2019)** —
//!    order-dependent spherical-harmonic domain tapering & diffuse coloration
//!    compensation for smooth off-axis imaging without high-order sidelobes.
//! 4. **Kermit-Canfield & Abel (DAFx 2016)** (extending Kendall JAES 1995) —
//!    frequency-warped perceptually informed all-pass decorrelator (`|H(e^{jω})| == 1`
//!    to machine precision across all frequencies) with Bark-warped group delay
//!    dispersion for rear/surround channels.

use crate::fft::Complex;
use crate::scattering::SnowmanGeom;
#[cfg(test)]
use crate::scattering::snowman_hrtf;
use std::f64::consts::PI;

/// Order-7 Higher-Order Ambisonics (`N = 7`, `(N+1)^2 = 64` spherical harmonics).
pub const HOA_ORDER: usize = 7;
pub const HOA_CH: usize = (HOA_ORDER + 1) * (HOA_ORDER + 1);

/// A single spherical quadrature node `(az_rad, sin_el, weight)` with `sum(weight) == 1.0`.
#[derive(Debug, Clone, Copy)]
pub struct SphereNode {
    pub az_rad: f64,
    pub el_rad: f64,
    pub sin_el: f64,
    pub weight: f64,
}

/// Exact `n`-point Gauss–Legendre quadrature nodes and weights on `[-1, 1]`.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let m = n.div_ceil(2);
    for i in 1..=m {
        let mut z = (PI * (i as f64 - 0.25) / (n as f64 + 0.5)).cos();
        let mut pp = 1.0_f64;
        for _ in 0..32 {
            let mut p1 = 1.0_f64;
            let mut p2 = 0.0_f64;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                let jf = j as f64;
                p1 = ((2.0 * jf - 1.0) * z * p2 - (jf - 1.0) * p3) / jf;
            }
            pp = (n as f64) * (z * p1 - p2) / (z * z - 1.0);
            let dz = p1 / pp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - z * z) * pp * pp);
        nodes.push(-z);
        weights.push(w);
        if i != n + 1 - i {
            nodes.push(z);
            weights.push(w);
        }
    }
    (nodes, weights)
}

/// Exact `9 × 16 = 144`-point Gauss–Legendre × Equiangular spherical quadrature grid.
///
/// Integrates all products `Y_n^m * Y_{n'}^{m'}` of degree `<= 14` (`7 + 7`) to `< 1e-14`.
pub fn sphere_quadrature_order7() -> Vec<SphereNode> {
    let (xs, ws) = gauss_legendre(9);
    let n_az = 16usize;
    let mut out = Vec::with_capacity(xs.len() * n_az);
    for (&x, &wx) in xs.iter().zip(ws.iter()) {
        let el = x.clamp(-1.0, 1.0).asin();
        let w = (0.5 * wx) / (n_az as f64);
        for j in 0..n_az {
            let az = 2.0 * PI * (j as f64) / (n_az as f64);
            out.push(SphereNode {
                az_rad: az,
                el_rad: el,
                sin_el: x,
                weight: w,
            });
        }
    }
    out
}

/// Unnormalized associated Legendre polynomial `P_l^m(x)` (`0 <= m <= l`, no Condon–Shortley sign).
#[inline]
pub fn assoc_legendre(l: usize, m: usize, x: f64) -> f64 {
    let mut pmm = 1.0_f64;
    if m > 0 {
        let somx2 = (1.0 - x * x).max(0.0).sqrt();
        let mut fact = 1.0_f64;
        for _ in 1..=m {
            pmm *= fact * somx2;
            fact += 2.0;
        }
    }
    if l == m {
        return pmm;
    }
    let mut pmmp1 = x * (2 * m + 1) as f64 * pmm;
    if l == m + 1 {
        return pmmp1;
    }
    let mut pll = 0.0_f64;
    for ll in (m + 2)..=l {
        pll = ((2 * ll - 1) as f64 * x * pmmp1 - (ll + m - 1) as f64 * pmm) / ((ll - m) as f64);
        pmm = pmmp1;
        pmmp1 = pll;
    }
    pll
}

/// Precomputed factorials `0!..=14!`.
const FACT: [f64; 15] = [
    1.0,
    1.0,
    2.0,
    6.0,
    24.0,
    120.0,
    720.0,
    5_040.0,
    40_320.0,
    362_880.0,
    3_628_800.0,
    39_916_800.0,
    479_001_600.0,
    6_227_020_800.0,
    87_178_291_200.0,
];

/// Evaluate all 64 Order-7 real spherical harmonics (ACN channel order, N3D normalization)
/// at `(az_rad, el_rad)` where `az_rad` is counter-clockwise from front (`+` left).
pub fn eval_sh_order7(az_rad: f64, el_rad: f64) -> [f64; HOA_CH] {
    let x = el_rad.sin().clamp(-1.0, 1.0);
    let mut out = [0.0_f64; HOA_CH];
    let mut idx = 0usize;
    for n in 0..=HOA_ORDER {
        for m in -(n as isize)..=(n as isize) {
            let am = m.unsigned_abs();
            let mut norm = ((2 * n + 1) as f64 * FACT[n - am] / FACT[n + am]).sqrt();
            if am > 0 {
                norm *= std::f64::consts::SQRT_2;
            }
            let p = assoc_legendre(n, am, x);
            let ang = (am as f64) * az_rad;
            out[idx] = if m > 0 {
                norm * p * ang.cos()
            } else if m < 0 {
                norm * p * ang.sin()
            } else {
                norm * p
            };
            idx += 1;
        }
    }
    out
}

/// Largest per-order block dimension (`2 * HOA_ORDER + 1`).
const MAX_ORDER_DIM: usize = 2 * HOA_ORDER + 1;

/// A block-diagonal order-7 rotation of real-SH coefficients (ACN/N3D).
///
/// Each order block is the Wigner-D matrix
/// `D^j_{m'm}(α,β,γ) = e^{-i m' α} d^j_{m'm}(β) e^{-i m γ}` with the real
/// Wigner d-matrix in Wigner's closed form (z-y-z Euler convention, active
/// interpretation), as given in "Wigner D-matrix", Wikipedia revision
/// 1352500345 (fetched 2026-11-28), which cites Wigner, *Group Theory and its
/// Application to the Quantum Mechanics of Atomic Spectra* (1959), and
/// Biedenharn & Louck, *Angular Momentum in Quantum Physics* (1981). The
/// real-SH rotation matrices are the objects constructed by Ivanic &
/// Ruedenberg, "Rotation Matrices for Real Spherical Harmonics. Direct
/// Determination by Recursion", J. Phys. Chem. 100, 6342 (1996),
/// doi:10.1021/jp953350u (OSTI 249653); here they are obtained as the
/// similarity transform of the Wigner-D matrix through this module's harmonic
/// basis rather than by their recursion.
///
/// [`eval_sh_order7`] uses no Condon–Shortley phase, while Wigner-D is defined
/// in the Condon–Shortley complex basis. With `Z_n^m = N P_n^{|m|}(sin el)
/// e^{im az}` (no CS phase), the bases are related by `Z = sqrt(4π) S Y_CS`,
/// `S = diag(..., (-1)^m for m > 0, ...)`, and the matrix built here is
/// `M(g) = C† S D(g) S C`, where `C` is the real-to-complex coefficient
/// transform (`z_k = (r_k - i r_{-k})/sqrt(2)`, `z_{-k} = (r_k + i
/// r_{-k})/sqrt(2)`, `z_0 = r_0`).
///
/// Semantics: `M(g) · eval_sh_order7(az, el) == eval_sh_order7(az', el')`
/// where the unit direction of `(az', el')` is `g` times that of `(az, el)`
/// (`+x` front, `+y` left, `+z` up). The construction is verified against
/// rotated plane waves and, independently, against exact quadrature
/// projection in the tests below.
#[derive(Clone)]
pub struct HoARotation {
    /// Row-major 64x64 matrix in ACN channel order: `out[i] = sum_j m[i][j] * in[j]`.
    matrix: [[f64; HOA_CH]; HOA_CH],
}

impl HoARotation {
    /// Identity rotation (`g = I`).
    pub fn identity() -> Self {
        let mut matrix = [[0.0_f64; HOA_CH]; HOA_CH];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Self { matrix }
    }

    /// Rotation for intrinsic yaw-pitch-roll angles (radians): roll about `+x`
    /// first, then pitch about the new `+y`, then yaw about the new `+z`, i.e.
    /// `g = Rz(yaw) * Ry(pitch) * Rx(roll)`.
    pub fn from_yaw_pitch_roll(yaw_rad: f64, pitch_rad: f64, roll_rad: f64) -> Self {
        Self::from_rotation_matrix(&yaw_pitch_roll_matrix(yaw_rad, pitch_rad, roll_rad))
    }

    /// Rotation for a proper 3x3 rotation matrix `g` (row-major).
    ///
    /// `g` is decomposed into z-y-z Euler angles and each order block is
    /// assembled from the Wigner-D matrix in the complex basis, then mapped to
    /// the real ACN/N3D basis of [`eval_sh_order7`].
    pub fn from_rotation_matrix(g: &[[f64; 3]; 3]) -> Self {
        let (alpha, beta, gamma) = zyz_euler_angles(g);
        let mut matrix = [[0.0_f64; HOA_CH]; HOA_CH];
        for n in 0..=HOA_ORDER {
            add_order_block(&mut matrix, n, alpha, beta, gamma);
        }
        Self { matrix }
    }

    /// The full row-major 64x64 rotation matrix.
    pub fn matrix(&self) -> &[[f64; HOA_CH]; HOA_CH] {
        &self.matrix
    }

    /// Rotate one 64-channel coefficient vector.
    pub fn apply(&self, coeffs: &[f64; HOA_CH]) -> [f64; HOA_CH] {
        let mut out = [0.0_f64; HOA_CH];
        for n in 0..=HOA_ORDER {
            let base = n * n;
            let dim = 2 * n + 1;
            let src = &coeffs[base..base + dim];
            for (i, out_i) in out[base..base + dim].iter_mut().enumerate() {
                let row = &self.matrix[base + i][base..base + dim];
                *out_i = row.iter().zip(src).map(|(a, b)| a * b).sum();
            }
        }
        out
    }

    /// Rotate one 64-channel coefficient vector in place.
    pub fn apply_in_place(&self, coeffs: &mut [f64; HOA_CH]) {
        let rotated = self.apply(coeffs);
        *coeffs = rotated;
    }

    /// Rotate a hop of frames (e.g. 128 or 256 samples) in place, one
    /// 64-channel coefficient vector per frame. Allocation-free.
    ///
    /// With `--features cuda` and a live device the hop is rotated by the
    /// batched [`abras_cuda::AbrasCudaRuntime::run_hoa_rotate_hop`] kernel,
    /// which is bit-identical to the per-frame [`Self::apply`] loop; otherwise
    /// (or on a device failure, recorded as a CPU fallback under stage
    /// `"hoa-rotate"`) the CPU loop below runs.
    pub fn apply_hop(&self, hop: &mut [[f64; HOA_CH]]) {
        #[cfg(feature = "cuda")]
        if try_run_hoa_rotate_hop_gpu(self, hop) {
            return;
        }
        for frame in hop.iter_mut() {
            let rotated = self.apply(frame);
            *frame = rotated;
        }
    }

    /// Matrix product `self * other` (i.e. apply `other` first).
    pub fn compose(&self, other: &Self) -> Self {
        let mut matrix = [[0.0_f64; HOA_CH]; HOA_CH];
        for n in 0..=HOA_ORDER {
            let base = n * n;
            let dim = 2 * n + 1;
            for i in 0..dim {
                for j in 0..dim {
                    let mut acc = 0.0_f64;
                    for k in 0..dim {
                        acc += self.matrix[base + i][base + k] * other.matrix[base + k][base + j];
                    }
                    matrix[base + i][base + j] = acc;
                }
            }
        }
        Self { matrix }
    }
}

/// `ABRAS_SABOTAGE_HOA_ROT_TERMS=1`: dispatch the hop rotation with the
/// highest-order SH block dropped, so the GPU result differs from the CPU
/// reference and `hoa_rotation_gpu_is_bit_identical_to_the_cpu_reference` goes
/// red. Test-only: the shipped library compiles the literal `false`.
#[cfg(all(test, feature = "cuda"))]
fn hoa_rot_terms_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_ROT_TERMS")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of
/// [`hoa_rot_terms_sabotage`]: always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn hoa_rot_terms_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HOA_BED_TERMS=1`: dispatch the bed decode with the last
/// (highest-order) ACN term dropped, so the GPU result differs from the CPU
/// reference and `hoa_bed_decode_gpu_is_bit_identical_to_the_cpu_reference`
/// goes red. Test-only: the shipped library compiles the literal `false`.
#[cfg(all(test, feature = "cuda"))]
fn hoa_bed_terms_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_BED_TERMS")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of
/// [`hoa_bed_terms_sabotage`]: always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn hoa_bed_terms_sabotage() -> bool {
    false
}

/// Measured output-sample crossover for the GPU bed decode: below
/// `frames * feeds` equal to this many output samples, the weight/input upload,
/// launch and readback dominate the O(`frames * feeds * HOA_CH`) dot products.
///
/// `bench_hoa_bed_decode_cpu_vs_gpu` (release, RTX 5070 / sm_120a,
/// device-synced including H2D/D2H; CPU `decode_interleaved_cpu` loop):
///
/// | layout | feeds | frames | cpu_us | gpu_us | speedup |
/// |---|---|---|---|---|---|
/// | 7.1.4 | 12 | 1 | 2.1 | 18.1 | 0.12x |
/// | 7.1.4 | 12 | 8 | 12.7 | 22.7 | 0.56x |
/// | 7.1.4 | 12 | 32 | 51.3 | 26.2 | 1.96x |
/// | 7.1.4 | 12 | 128 | 204.6 | 31.1 | 6.58x |
/// | 7.1.4 | 12 | 256 | 408.5 | 36.2 | 11.27x |
/// | 7.1.4 | 12 | 480 | 760.1 | 46.2 | 16.45x |
/// | 9.1.6 | 16 | 1 | 2.2 | 18.2 | 0.12x |
/// | 9.1.6 | 16 | 8 | 16.9 | 25.9 | 0.65x |
/// | 9.1.6 | 16 | 32 | 68.7 | 27.2 | 2.53x |
/// | 9.1.6 | 16 | 128 | 277.0 | 31.0 | 8.93x |
/// | 9.1.6 | 16 | 256 | 541.9 | 36.1 | 15.01x |
/// | 9.1.6 | 16 | 480 | 1023.5 | 54.5 | 18.78x |
/// | 9.1.6 | 16 | 4800 | 10524.0 | 310.8 | 33.86x |
///
/// The smallest measured win is 7.1.4 at 32 frames = 384 output samples
/// (1.96x); 8 frames loses for both layouts (0.56x / 0.65x). The gate sits at
/// the smallest measured win, so an unmeasured shape inside the (128, 384)
/// band stays on the CPU instead of risking the slower device default.
/// Production 480-frame blocks (5,760 / 7,680 output samples) stay on the GPU.
/// A 2026-12-05 rerun under `scripts/cuda-parity-lock.sh` reproduced the
/// crossover (0.60x / 0.67x at 8 frames, 1.95x / 2.59x at 32 frames, 33.52x at
/// 4800 frames), so the 384-sample gate still sits at the smallest measured win.
pub const HOA_BED_DECODE_GPU_MIN_OUTPUT_SAMPLES: usize = 384;

/// `ABRAS_SABOTAGE_HOA_BED_DECODE_CPU_ONLY=1`: take the CPU body even at or
/// above the gate, so `hoa_bed_decode_gpu_is_bit_identical_to_the_cpu_reference`
/// (which asserts a `"hoa-bed-decode"` GPU stage) goes red. Test-only: the
/// shipped library compiles the literal `false`.
#[cfg(all(test, feature = "cuda"))]
fn hoa_bed_decode_cpu_only_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_BED_DECODE_CPU_ONLY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of
/// [`hoa_bed_decode_cpu_only_sabotage`]: always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn hoa_bed_decode_cpu_only_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HOA_BED_DECODE_IGNORE_GATE=1`: dispatch below the measured
/// crossover, so `bed_decode_gate_keeps_short_blocks_on_the_cpu` goes red.
/// Test-only: the shipped library compiles the literal `false`.
#[cfg(all(test, feature = "cuda"))]
fn hoa_bed_decode_gate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_BED_DECODE_IGNORE_GATE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of
/// [`hoa_bed_decode_gate_sabotage`]: always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn hoa_bed_decode_gate_sabotage() -> bool {
    false
}

/// Measured frame-count crossover for the GPU hop rotation: below this many
/// frames the 32 KiB matrix upload, launch and readback dominate the 64x64
/// block-diagonal multiply.
///
/// `bench_hoa_rotate_hop_cpu_vs_gpu` (release, RTX 5070 / sm_120a, best of 5
/// end-to-end dispatch pairs, CPU `apply` loop vs the `"hoa-rotate"` device
/// path including matrix H2D and output D2H):
///
/// | frames | cpu_us | gpu_us | speedup |
/// |---|---|---|---|
/// | 1 | 0.33 | 31.27 | 0.011x |
/// | 64 | 15.83 | 40.83 | 0.388x |
/// | 256 | 58.88 | 80.62 | 0.730x |
/// | 384 | 94.44 | 90.95 | 1.038x (crossover noise band) |
/// | 1024 | 264.73 | 224.96 | 1.177x |
/// | 2048 | 481.83 | 408.73 | 1.179x |
///
/// The production hop callers (`HeadTrackedRoomDecoder::decode_zone`'s 1-frame
/// hop and the 128/256-frame time-domain hops) all sit below the crossover, so
/// they stay on the CPU body; the gate never lets the device become the slower
/// default.
pub const HOA_ROTATE_GPU_MIN_FRAMES: usize = 1024;

/// Test-only: ignore the measured frame gate (dispatch below the crossover) so
/// `rotation_gate_keeps_short_hops_on_the_cpu` is shown red. Shipped builds
/// answer a constant, never `getenv`.
#[cfg(all(test, feature = "cuda"))]
fn hoa_rotate_gate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_ROTATE_IGNORE_GATE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn hoa_rotate_gate_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HOA_ROTATE_CPU_ONLY=1`: take the CPU body at every hop
/// length, so the rotation parity tests' `"hoa-rotate"` GPU-stage assertion
/// goes red. Test-only: the shipped library compiles the literal `false`.
#[cfg(all(test, feature = "cuda"))]
fn hoa_rotate_cpu_only_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_ROTATE_CPU_ONLY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// `#[cfg(all(feature = "cuda", not(test)))]` twin of
/// [`hoa_rotate_cpu_only_sabotage`]: always off in the shipped library.
#[cfg(all(feature = "cuda", not(test)))]
#[inline]
fn hoa_rotate_cpu_only_sabotage() -> bool {
    false
}

/// Fail loudly when a device result is shorter (or longer) than the buffer its
/// caller would fill: a `zip`/`chunks_exact` copy silently truncates, leaving
/// trailing frames unrotated or undecoded while the dispatch still reports
/// success. `assert!`, not `debug_assert!`, so release builds fail too.
#[cfg(feature = "cuda")]
fn assert_device_flat_len(stage: &str, got: usize, want: usize) {
    assert_eq!(
        got, want,
        "{stage}: device returned {got} samples, expected {want}"
    );
}

/// GPU copy of [`HoARotation::apply_hop`] (see
/// [`abras_cuda::AbrasCudaRuntime::run_hoa_rotate_hop`]).
///
/// Returns `true` when the device produced the rotation and `hop` was
/// overwritten. A successful dispatch is recorded under stage `"hoa-rotate"`;
/// a hop below [`HOA_ROTATE_GPU_MIN_FRAMES`] (the measured crossover), a
/// missing runtime, or a device failure records the CPU reason and returns
/// `false`, so the caller's per-frame [`HoARotation::apply`] loop runs. The
/// kernel replays the CPU's per-order-block dot product in ascending `j` from
/// `0.0` with explicit non-contracted IEEE operations, so the result is
/// bit-identical.
#[cfg(feature = "cuda")]
fn try_run_hoa_rotate_hop_gpu(rot: &HoARotation, hop: &mut [[f64; HOA_CH]]) -> bool {
    if hop.is_empty() {
        return false;
    }
    if hoa_rotate_cpu_only_sabotage() {
        crate::cuda_report::record_cpu_fallback("hoa-rotate", "sabotage: CPU-only leg");
        return false;
    }
    if hop.len() < HOA_ROTATE_GPU_MIN_FRAMES && !hoa_rotate_gate_sabotage() {
        crate::cuda_report::record_cpu_fallback(
            "hoa-rotate",
            format!(
                "below the measured GPU crossover: frames={} < {HOA_ROTATE_GPU_MIN_FRAMES}",
                hop.len()
            ),
        );
        return false;
    }
    let Some(rt) = crate::blackwell::shared_cuda_runtime() else {
        return false;
    };
    let matrix: Vec<f64> = rot.matrix.iter().flatten().copied().collect();
    let flat: Vec<f64> = hop.iter().flatten().copied().collect();
    let max_order = if hoa_rot_terms_sabotage() {
        HOA_ORDER - 1
    } else {
        HOA_ORDER
    };
    match rt.run_hoa_rotate_hop(&matrix, &flat, hop.len(), max_order) {
        Ok(out) => {
            assert_device_flat_len("hoa-rotate", out.len(), hop.len() * HOA_CH);
            for (frame, chunk) in hop.iter_mut().zip(out.as_chunks::<HOA_CH>().0) {
                frame.copy_from_slice(chunk);
            }
            crate::cuda_report::record_gpu(
                "hoa-rotate",
                format!("kernel=abras_hoa_rotate_hop, frames={}", hop.len()),
            );
            true
        }
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("hoa-rotate", e);
            false
        }
    }
}

/// GPU copy of [`HoaBedDecoder::decode_interleaved`] (see
/// [`abras_cuda::AbrasCudaRuntime::run_hoa_bed_decode`]).
///
/// Returns `true` when the device produced every feed's samples and `out` was
/// overwritten. A successful dispatch is recorded under stage
/// `"hoa-bed-decode"`; a device failure records the CPU fallback reason and
/// returns `false`, so the caller's per-frame CPU loop runs. The kernel replays
/// the CPU's ascending-ACN dot product from `0.0` with the same `w[c] != 0.0`
/// skip and explicit non-contracted IEEE operations, so the result is
/// bit-identical.
#[cfg(feature = "cuda")]
fn try_run_hoa_bed_decode_gpu(
    decoder: &HoaBedDecoder,
    inter: &[f64],
    frames: usize,
    out: &mut [Vec<f64>],
) -> bool {
    let feeds = decoder.weights.len();
    if frames == 0 || feeds == 0 || out.len() != feeds {
        return false;
    }
    if hoa_bed_decode_cpu_only_sabotage() {
        crate::cuda_report::record_cpu_fallback("hoa-bed-decode", "sabotage: CPU-only leg");
        return false;
    }
    let output_samples = frames.saturating_mul(feeds);
    if output_samples < HOA_BED_DECODE_GPU_MIN_OUTPUT_SAMPLES && !hoa_bed_decode_gate_sabotage() {
        crate::cuda_report::record_cpu_fallback(
            "hoa-bed-decode",
            format!(
                "below the measured GPU crossover: frames={frames} x feeds={feeds} = \
                 {output_samples} < {HOA_BED_DECODE_GPU_MIN_OUTPUT_SAMPLES} output samples"
            ),
        );
        return false;
    }
    let Some(rt) = crate::blackwell::shared_cuda_runtime() else {
        return false;
    };
    let flat_w: Vec<f64> = decoder.weights.iter().flatten().copied().collect();
    let terms = if hoa_bed_terms_sabotage() {
        HOA_CH - 1
    } else {
        HOA_CH
    };
    match rt.run_hoa_bed_decode(&flat_w, inter, frames, feeds, terms) {
        Ok(flat) => {
            assert_device_flat_len("hoa-bed-decode", flat.len(), frames * feeds);
            for (buf, chunk) in out.iter_mut().zip(flat.chunks_exact(frames)) {
                buf.clear();
                buf.reserve(frames);
                buf.extend_from_slice(chunk);
            }
            crate::cuda_report::record_gpu(
                "hoa-bed-decode",
                format!("kernel=abras_hoa_bed_decode, feeds={feeds}, frames={frames}"),
            );
            true
        }
        Err(e) => {
            crate::cuda_report::record_cpu_fallback("hoa-bed-decode", e);
            false
        }
    }
}

/// `Rz(yaw) * Ry(pitch) * Rx(roll)` for an intrinsic yaw-pitch-roll pose.
fn yaw_pitch_roll_matrix(yaw: f64, pitch: f64, roll: f64) -> [[f64; 3]; 3] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sr, cr) = roll.sin_cos();
    [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
}

/// Z-Y-Z Euler angles `(α, β, γ)` of a proper rotation `g = Rz(α) Ry(β) Rz(γ)`.
///
/// At `β = 0` and `β = π` the decomposition is not unique; the gauge `γ = 0`
/// is chosen there.
fn zyz_euler_angles(g: &[[f64; 3]; 3]) -> (f64, f64, f64) {
    let cos_beta = g[2][2].clamp(-1.0, 1.0);
    let beta = cos_beta.acos();
    if beta.sin() > 1e-12 {
        (g[1][2].atan2(g[0][2]), beta, g[2][1].atan2(-g[2][0]))
    } else if cos_beta > 0.0 {
        (g[1][0].atan2(g[0][0]), beta, 0.0)
    } else {
        ((-g[0][1]).atan2(-g[0][0]), beta, 0.0)
    }
}

/// Real Wigner d-matrix element in Wigner's closed form (z-y-z convention):
///
/// `d^j_{m'm}(β) = sqrt((j+m')!(j-m')!(j+m)!(j-m)!) Σ_s (-1)^{m'-m+s}
///  cos(β/2)^{2j+m-m'-2s} sin(β/2)^{m'-m+2s} /
///  ((j+m-s)! s! (m'-m+s)! (j-m'-s)!)`,
/// with `s` over all values keeping the factorials non-negative.
fn wigner_d(n: usize, m1: isize, m2: isize, beta: f64) -> f64 {
    let j = n as isize;
    let pref = (FACT[(j + m1) as usize]
        * FACT[(j - m1) as usize]
        * FACT[(j + m2) as usize]
        * FACT[(j - m2) as usize])
        .sqrt();
    let s_min = 0.max(m2 - m1);
    let s_max = (j + m2).min(j - m1);
    let c = (0.5 * beta).cos();
    let s = (0.5 * beta).sin();
    let mut sum = 0.0_f64;
    for k in s_min..=s_max {
        let cos_pow = (2 * j + m2 - m1 - 2 * k) as i32;
        let sin_pow = (m1 - m2 + 2 * k) as i32;
        let den = FACT[(j + m2 - k) as usize]
            * FACT[k as usize]
            * FACT[(m1 - m2 + k) as usize]
            * FACT[(j - m1 - k) as usize];
        let sign = if (m1 - m2 + k) % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign * c.powi(cos_pow) * s.powi(sin_pow) / den;
    }
    pref * sum
}

/// Fill the order-`n` diagonal block of `out` with `C† S D(α,β,γ) S C`.
fn add_order_block(out: &mut [[f64; HOA_CH]; HOA_CH], n: usize, alpha: f64, beta: f64, gamma: f64) {
    let dim = 2 * n + 1;
    let base = n * n;

    let mut d = [[0.0_f64; MAX_ORDER_DIM]; MAX_ORDER_DIM];
    for (i, row) in d.iter_mut().enumerate().take(dim) {
        let m1 = i as isize - n as isize;
        for (j, dij) in row.iter_mut().enumerate().take(dim) {
            let m2 = j as isize - n as isize;
            *dij = wigner_d(n, m1, m2, beta);
        }
    }

    // Wigner-D in the Condon-Shortley basis, with the S parity on both sides.
    let mut w = [[Complex::ZERO; MAX_ORDER_DIM]; MAX_ORDER_DIM];
    for i in 0..dim {
        let m1 = i as isize - n as isize;
        let phase1 = Complex::from_polar(1.0, -(m1 as f64) * alpha);
        let sign1 = if m1 > 0 && m1 % 2 != 0 { -1.0 } else { 1.0 };
        for j in 0..dim {
            let m2 = j as isize - n as isize;
            let phase2 = Complex::from_polar(1.0, -(m2 as f64) * gamma);
            let sign2 = if m2 > 0 && m2 % 2 != 0 { -1.0 } else { 1.0 };
            w[i][j] = phase1.scale(d[i][j]).mul(phase2).scale(sign1 * sign2);
        }
    }

    // Real-to-complex coefficient transform C (see `HoARotation` docs).
    let mut c = [[Complex::ZERO; MAX_ORDER_DIM]; MAX_ORDER_DIM];
    for (i, row) in c.iter_mut().enumerate().take(dim) {
        let m = i as isize - n as isize;
        if m == 0 {
            row[i] = Complex::ONE;
        } else {
            let j = (n as isize - m) as usize;
            let s = std::f64::consts::FRAC_1_SQRT_2;
            if m > 0 {
                row[i] = Complex::new(s, 0.0);
                row[j] = Complex::new(0.0, -s);
            } else {
                row[i] = Complex::new(0.0, s);
                row[j] = Complex::new(s, 0.0);
            }
        }
    }

    for i in 0..dim {
        for j in 0..dim {
            let mut acc = Complex::ZERO;
            for p in 0..dim {
                let cpi = c[p][i].conj();
                for q in 0..dim {
                    acc = acc.add(cpi.mul(w[p][q]).mul(c[q][j]));
                }
            }
            debug_assert!(
                acc.im.abs() < 1e-9,
                "order {n} block ({i},{j}) has imaginary residue {}",
                acc.im
            );
            out[base + i][base + j] = acc.re;
        }
    }
}

/// Zotter & Frank max-r_E order weights for orders `0..=7`, blended by
/// `taper_strength` and renormalised so `sum_n (2n+1) w_n^2 == sum_n (2n+1)`.
///
/// This is the historical weighting of the bit-exact
/// [`crate::magls::MagLsConfig::legacy`] compatibility mode. It is **not** the
/// Hold et al. (ICASSP 2019) taper: that paper's window is a half-sided Hann and
/// names max-r_E only as future comparison work (Sect. 6). Kept so the legacy
/// decoder golden stays bit-exact.
pub fn max_re_taper_weights(taper_strength: f64) -> [f64; HOA_ORDER + 1] {
    let alpha = taper_strength.clamp(0.0, 1.0);
    let mut raw = [1.0_f64; HOA_ORDER + 1];
    // Max-rE Legendre root approximation: P_n(cos(137.9° / (N + 1.51)))
    let theta_re = (137.9_f64 / (HOA_ORDER as f64 + 1.51)).to_radians();
    let cos_re = theta_re.cos();
    let mut e_raw = 0.0_f64;
    let mut e_unit = 0.0_f64;
    for (n, raw_slot) in raw.iter_mut().enumerate() {
        let p_n = assoc_legendre(n, 0, cos_re).max(0.05);
        let w = (1.0 - alpha) + alpha * p_n;
        *raw_slot = w;
        let deg_count = (2 * n + 1) as f64;
        e_raw += deg_count * w * w;
        e_unit += deg_count;
    }
    let comp = (e_unit / e_raw.max(1e-12)).sqrt();
    for w in &mut raw {
        *w *= comp;
    }
    raw
}

/// Sabotage leg: `ABRAS_SABOTAGE_TAPER_MAXRE=1` restores the pre-fix max-r_E
/// weights inside [`hold_sh_taper_weights`], which must turn the Hold-window
/// identity test red.
#[cfg(test)]
fn taper_maxre_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_TAPER_MAXRE").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn taper_maxre_sabotage() -> bool {
    false
}

/// Sabotage leg: `ABRAS_SABOTAGE_HOA_BED_DECODE=1` replaces `pinv(Y)` in
/// [`HoaBedDecoder::mode_matching`] with the normalised transpose, the classic
/// "looks like a decoder" error. The exactness test (and the ambisonic-room
/// e2e) must fail under it; shipped builds compile the check away.
#[cfg(test)]
fn bed_decode_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_HOA_BED_DECODE").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn bed_decode_sabotage() -> bool {
    false
}

/// `half_sided_Hann(N)` from spaudiopy, the reference implementation linked in
/// Hold et al. (ICASSP 2019), footnote 1: a symmetric Hann window of length
/// `2*((N+1)//2)+1` whose last `(N+1)//2` pre-terminal samples weight the top
/// `(N-1)//2` orders. Reproduces the paper's examples exactly:
/// `w3 = [1,1,1,0.5]`, `w4 = [1,1,1,1,0.5]`, `w5 = [1,1,1,1,0.75,0.25]`.
pub fn half_sided_hann_weights(order: usize) -> Vec<f64> {
    assert!(order >= 3, "half-sided Hann taper needs order >= 3");
    let m = 2 * order.div_ceil(2) + 1;
    let tapered = (order - 1) / 2;
    let dst = order + 1 - tapered;
    let src = m - order.div_ceil(2);
    let mut w = vec![1.0_f64; order + 1];
    for k in 0..tapered {
        let idx = (src + k) as f64;
        w[dst + k] = 0.5 * (1.0 - (2.0 * PI * idx / (m - 1) as f64).cos());
    }
    w
}

/// Blend `hann` with unity by `taper_strength` and renormalise to preserve the
/// diffuse-field energy `sum_n (2n+1) w_n^2 == sum_n (2n+1)`.
fn normalized_taper(hann: &[f64], taper_strength: f64) -> [f64; HOA_ORDER + 1] {
    let alpha = taper_strength.clamp(0.0, 1.0);
    let mut raw = [1.0_f64; HOA_ORDER + 1];
    let mut e_raw = 0.0_f64;
    let mut e_unit = 0.0_f64;
    for (n, raw_slot) in raw.iter_mut().enumerate() {
        let w = (1.0 - alpha) + alpha * hann[n];
        *raw_slot = w;
        let deg_count = (2 * n + 1) as f64;
        e_raw += deg_count * w * w;
        e_unit += deg_count;
    }
    let comp = (e_unit / e_raw.max(1e-12)).sqrt();
    for w in &mut raw {
        *w *= comp;
    }
    raw
}

/// Hold, Gamper, Pulkki, Raghuvanshi & Tashev (IEEE ICASSP 2019) half-sided
/// Hann tapering weights `w_n` for orders `0..=7`.
///
/// The paper's Sect. 3.1 defines the taper as a half-sided Hann over the upper
/// orders (`w5 = [1, 1, 1, 1, 0.75, 0.25]`) and treats max-r_E as future work;
/// the general form used here is the paper's reference implementation
/// `spaudiopy.process.half_sided_Hann`. `taper_strength` blends from unity (0)
/// to the full window (1), and the result is renormalised to preserve the
/// diffuse-field energy so sidelobes are suppressed without dulling the
/// diffuse field.
pub fn hold_sh_taper_weights(taper_strength: f64) -> [f64; HOA_ORDER + 1] {
    if taper_maxre_sabotage() {
        return max_re_taper_weights(taper_strength);
    }
    normalized_taper(&half_sided_hann_weights(HOA_ORDER), taper_strength)
}

/// Precomputed Order-7 MagLS binaural HOA decoder (`HOA_CH = 64` SH weights for L and R ears
/// at each frequency bin).
#[derive(Debug, Clone)]
pub struct MagLsDecoder {
    pub freqs: Vec<f64>,
    /// Left-ear SH decoding weights `[bin][acn]`.
    pub dec_l: Vec<[Complex; HOA_CH]>,
    /// Right-ear SH decoding weights `[bin][acn]`.
    pub dec_r: Vec<[Complex; HOA_CH]>,
    /// Bulk delay actually applied to the table on the full synthesis grid, in
    /// samples: the configured [`crate::magls::MagLsConfig::time_shift`] when the
    /// grid `2 * (freqs.len() - 1)` is a power of two (the only grid where the
    /// phase ramp is exact), otherwise zero. The late bus and the room bake
    /// inherit this delay, so it is part of the renderer's algorithmic latency.
    pub time_shift: usize,
}

impl MagLsDecoder {
    /// Bulk delay carried by this decoder table, in samples on the full synthesis
    /// grid. Added to the baked pre-delay by the late-bus engine.
    pub fn latency_samples(&self) -> usize {
        self.time_shift
    }

    /// Build the shipped Order-7 MagLS + Hold-tapered binaural decoder: Hold,
    /// Meyer-Kahlen & Pulkki (DAGA 2023) average phase continuation above the
    /// MagLS cut-on, the least-squares / magnitude-optimised cross-fade, the
    /// Hold et al. (ICASSP 2019) SH taper, and McKenzie et al. (2018)
    /// diffuse-field equalisation.
    ///
    /// Evaluated on the production anchor grid ([`crate::magls::anchor_bins_with_cap`]
    /// with the 600 Hz interaural-delay cap) and smoothly interpolated across all FFT
    /// bins for deterministic synthesis. The pre-2026-11 recursive-MagLS behaviour is
    /// reproducible bit-exactly with [`MagLsDecoder::build_with_config`] and
    /// [`crate::magls::MagLsConfig::legacy`] (uncapped 8 % grid).
    pub fn build(
        freqs: &[f64],
        geom: SnowmanGeom,
        distance_m: f64,
        c_m_s: f64,
        include_torso: bool,
        taper_strength: f64,
    ) -> Self {
        Self::build_with_config(
            freqs,
            geom,
            distance_m,
            c_m_s,
            include_torso,
            crate::magls::MagLsConfig::production(taper_strength),
        )
    }

    /// Build with an explicit [`crate::magls::MagLsConfig`].
    pub fn build_with_config(
        freqs: &[f64],
        geom: SnowmanGeom,
        distance_m: f64,
        c_m_s: f64,
        include_torso: bool,
        cfg: crate::magls::MagLsConfig,
    ) -> Self {
        let time_shift = crate::magls::applied_time_shift(freqs.len(), &cfg);
        let (dec_l, dec_r) =
            crate::magls::snowman_decoder(freqs, geom, distance_m, c_m_s, include_torso, &cfg);
        Self {
            freqs: freqs.to_vec(),
            dec_l,
            dec_r,
            time_shift,
        }
    }

    /// Decode a plane-wave / directional source with Order-7 SH vector `y` to `(H_L, H_R)`
    /// across all frequency bins.
    pub fn decode_sh_spectrum(&self, sh: &[f64; HOA_CH]) -> (Vec<Complex>, Vec<Complex>) {
        let nb = self.freqs.len();
        let mut hl = Vec::with_capacity(nb);
        let mut hr = Vec::with_capacity(nb);
        for k in 0..nb {
            let mut sl = Complex::ZERO;
            let mut sr = Complex::ZERO;
            let dl = &self.dec_l[k];
            let dr = &self.dec_r[k];
            for c in 0..HOA_CH {
                let yc = sh[c];
                if yc != 0.0 {
                    sl = sl.add(dl[c].scale(yc));
                    sr = sr.add(dr[c].scale(yc));
                }
            }
            hl.push(sl);
            hr.push(sr);
        }
        (hl, hr)
    }

    /// Decode a directional source at `(az_deg, el_deg)` through the Order-7 MagLS decoder.
    pub fn decode_direction(&self, az_deg: f64, el_deg: f64) -> (Vec<Complex>, Vec<Complex>) {
        let sh = eval_sh_order7(az_deg.to_radians(), el_deg.to_radians());
        self.decode_sh_spectrum(&sh)
    }
}

/// Time-domain order-7 HOA -> fixed speaker-bed decoder (mode matching + max-rE).
///
/// A plane wave carried as `b_c = Y_c(Ω)` decodes to the speaker feeds that
/// re-encode to the same field in the least-squares sense: `D = pinv(Y)`, with
/// `Y[s][c] = eval_sh_order7(az_s, el_s)`. The max-rE taper
/// ([`max_re_taper_weights`]) is applied per SH order on the input modes — the
/// standard energy-preserving beamforming decoder — so the on-axis gain of a
/// plane wave stays near unity while the high orders that a 12/16-speaker ring
/// cannot resolve are attenuated instead of aliased.
///
/// The matrix is real and sample-aligned: no STFT, no HRTF, no normalization.
/// Its rows feed the same speaker slots the stereo/bed path drives, so all room
/// and head coloring happens exactly once, in the render pass.
#[derive(Debug, Clone)]
pub struct HoaBedDecoder {
    /// Decode weights per feed, `[feed][acn]`.
    weights: Vec<[f64; HOA_CH]>,
}

/// ACN index -> SH order (`index = n² + n + m`, so `n = floor(sqrt(index))`).
#[inline]
fn acn_order(index: usize) -> usize {
    (index as f64).sqrt().floor() as usize
}

/// Invert a symmetric positive-definite matrix by Cholesky (`L Lᵀ`).
fn cholesky_inverse(a: &[Vec<f64>]) -> crate::error::Result<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut acc = a[i][j];
            for k in 0..j {
                acc -= l[i][k] * l[j][k];
            }
            if i == j {
                // NaN fails the ordering comparison; spell that out instead of
                // writing `!(acc > 0.0)`, which clippy flags (and reads worse).
                if acc.is_nan() || acc <= 0.0 {
                    return Err(crate::error::Error::msg(
                        "HOA bed decode: speaker geometry is singular",
                    ));
                }
                l[i][j] = acc.sqrt();
            } else {
                l[i][j] = acc / l[j][j];
            }
        }
    }
    // Solve L Lᵀ X = I, one unit column at a time.
    let mut inv = vec![vec![0.0_f64; n]; n];
    let mut y = vec![0.0_f64; n];
    for col in 0..n {
        for i in 0..n {
            let mut acc = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                acc -= l[i][k] * y[k];
            }
            y[i] = acc / l[i][i];
        }
        for i in (0..n).rev() {
            let mut acc = y[i];
            for k in (i + 1)..n {
                acc -= l[k][i] * inv[k][col];
            }
            inv[i][col] = acc / l[i][i];
        }
    }
    Ok(inv)
}

impl HoaBedDecoder {
    /// Build the mode-matching decoder for `dirs_deg` (azimuth `+` = left,
    /// elevation, degrees). `taper_strength` follows the Hold max-r_E blend
    /// (0 = pure mode matching, 1 = full max-rE).
    pub fn mode_matching(
        dirs_deg: &[(f64, f64)],
        taper_strength: f64,
    ) -> crate::error::Result<Self> {
        let n = dirs_deg.len();
        if n == 0 {
            return Err(crate::error::Error::msg(
                "HOA bed decode: no speaker directions",
            ));
        }
        let mut y = vec![[0.0_f64; HOA_CH]; n];
        for (s, &(az_deg, el_deg)) in dirs_deg.iter().enumerate() {
            y[s] = eval_sh_order7(az_deg.to_radians(), el_deg.to_radians());
        }
        // G = Y Yᵀ (n x n), symmetric and positive definite for distinct
        // directions. A tiny ridge keeps the inverse finite where the order-7
        // rows are nearly dependent over a small ring.
        let mut g = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in i..n {
                let acc: f64 = (0..HOA_CH).map(|c| y[i][c] * y[j][c]).sum();
                g[i][j] = acc;
                g[j][i] = acc;
            }
        }
        let scale = (0..n).map(|i| g[i][i]).fold(0.0_f64, f64::max);
        let ridge = 1e-9 * scale.max(1e-30);
        for (i, row) in g.iter_mut().enumerate() {
            row[i] += ridge;
        }
        let taper = max_re_taper_weights(taper_strength);
        let mut weights = vec![[0.0_f64; HOA_CH]; n];
        if bed_decode_sabotage() {
            // SABOTAGE: the normalised transpose, the classic "looks like a
            // decoder" error. It does not reproduce a plane wave at its own
            // speaker, so the exactness test and the room e2e must both fail.
            for (s, row) in weights.iter_mut().enumerate() {
                for (c, w) in row.iter_mut().enumerate() {
                    *w = taper[acn_order(c)] * y[s][c] / n as f64;
                }
            }
            return Ok(Self { weights });
        }
        let inv = cholesky_inverse(&g)?;
        // D = diag(a_l) pinv(Y), pinv(Y) = Yᵀ G⁻¹.
        for (s, row) in weights.iter_mut().enumerate() {
            for (c, w) in row.iter_mut().enumerate() {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += y[j][c] * inv[j][s];
                }
                *w = taper[acn_order(c)] * acc;
            }
        }
        Ok(Self { weights })
    }

    /// Fold a listener pose into the weights.
    ///
    /// Decoding a rotated field `R c` is `Σ_i w[i] (R c)[i] == Σ_j (Σ_i w[i]
    /// R[i][j]) c[j]`, and `R` is block-diagonal per SH order, so the refold is
    /// one 64×64 product — the same identity [`HoaBinauralRenderer`] uses for
    /// its ear weights. A file render has one fixed pose, so this runs once at
    /// construction and the decode stays a plain matrix multiply.
    pub fn fold_pose(&mut self, rot: &HoARotation) {
        let m = rot.matrix();
        for w in &mut self.weights {
            let base = *w;
            for n in 0..=HOA_ORDER {
                let start = n * n;
                let dim = 2 * n + 1;
                for j in start..start + dim {
                    let mut acc = 0.0_f64;
                    for i in start..start + dim {
                        acc += base[i] * m[i][j];
                    }
                    w[j] = acc;
                }
            }
        }
    }

    /// Number of speaker feeds (one row per direction).
    pub fn feeds(&self) -> usize {
        self.weights.len()
    }

    /// Decode `frames` interleaved ACN/N3D bus frames into one buffer per feed.
    ///
    /// With the `cuda` feature and a live device this dispatches the bit-exact
    /// GPU kernel ([`try_run_hoa_bed_decode_gpu`]); otherwise, or on a device
    /// error, it runs [`Self::decode_interleaved_cpu`], which is also the
    /// bit-for-bit reference the GPU parity test compares against.
    pub fn decode_interleaved(&self, inter: &[f64], frames: usize, out: &mut [Vec<f64>]) {
        assert_eq!(
            inter.len(),
            frames * HOA_CH,
            "the bus block must be frames * {HOA_CH} samples"
        );
        assert_eq!(
            out.len(),
            self.weights.len(),
            "one output buffer per speaker feed"
        );
        #[cfg(feature = "cuda")]
        if try_run_hoa_bed_decode_gpu(self, inter, frames, out) {
            return;
        }
        self.decode_interleaved_cpu(inter, frames, out);
    }

    /// CPU reference for [`Self::decode_interleaved`]: per feed, per frame, the
    /// ascending-ACN 64-term MAC from `0.0`, skipping exact-zero weights so a
    /// zero weight never turns a NaN coefficient into a NaN sample.
    fn decode_interleaved_cpu(&self, inter: &[f64], frames: usize, out: &mut [Vec<f64>]) {
        for (s, buf) in out.iter_mut().enumerate() {
            buf.clear();
            buf.reserve(frames);
            let w = &self.weights[s];
            for t in 0..frames {
                let frame = &inter[t * HOA_CH..(t + 1) * HOA_CH];
                let mut acc = 0.0_f64;
                for c in 0..HOA_CH {
                    if w[c] != 0.0 {
                        acc += w[c] * frame[c];
                    }
                }
                buf.push(acc);
            }
        }
    }

    /// Decode weights `[feed][acn]`, for tests and analysis.
    pub fn weights(&self) -> &[[f64; HOA_CH]] {
        &self.weights
    }
}

/// Kermit-Canfield & Abel (DAFx 2016) frequency-warped perceptually informed all-pass
/// decorrelation spectrum (`|H(e^{jω})| == 1.000000` at every frequency).
///
/// Cascades 4 strictly causal 1st-order all-pass sections tuned along Bark-warped
/// critical bands (`380 Hz`, `910 Hz`, `2150 Hz`, `4800 Hz`, with subtle `seed_sign`
/// polarity dispersion) so rear/surround channels decorrelate cleanly with zero
/// magnitude coloration (`0.000000 dB` ripple everywhere).
pub fn kermit_canfield_warped_allpass(freqs: &[f64], fs: f64, seed_sign: f64) -> Vec<Complex> {
    // Bark-spaced pole frequencies for perceptually uniform group-delay spread (~1.8 ms).
    let base_fc = if seed_sign >= 0.0 {
        [380.0_f64, 910.0, 2_150.0, 4_800.0]
    } else {
        [430.0_f64, 1_060.0, 2_480.0, 5_350.0]
    };
    let coeffs: [f64; 4] = base_fc.map(|fc| {
        let f_clamped = fc.min(0.42 * fs);
        let t = (PI * f_clamped / fs).tan();
        (t - 1.0) / (t + 1.0)
    });

    freqs
        .iter()
        .map(|&f| {
            let z1 = Complex::from_polar(1.0, -2.0 * PI * f / fs);
            let mut acc = Complex::ONE;
            for &a in &coeffs {
                // H(z) = (a + z^-1) / (1 + a * z^-1) -> exact |H(e^{jω})| == 1.0.
                let num = Complex::new(a, 0.0).add(z1);
                let den = Complex::ONE.add(z1.scale(a));
                acc = acc.mul(num.div(den));
            }
            acc
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A short (or over-long) device result must be a hard failure before the
    /// `zip`/`chunks_exact` copy: otherwise a truncated device output would
    /// leave trailing frames unrotated/undecoded and still report success.
    /// Device-free: it pins the guard both dispatch paths call.
    #[test]
    #[cfg(feature = "cuda")]
    fn device_output_length_guard_rejects_short_results() {
        assert!(
            std::panic::catch_unwind(|| super::assert_device_flat_len("test", 6, 6)).is_ok(),
            "an exact-length device result must pass"
        );
        assert!(
            std::panic::catch_unwind(|| super::assert_device_flat_len("test", 5, 6)).is_err(),
            "a short device result must be a hard failure"
        );
        assert!(
            std::panic::catch_unwind(|| super::assert_device_flat_len("test", 7, 6)).is_err(),
            "an over-long device result must be a hard failure"
        );
    }

    #[test]
    fn order7_sh_quadrature_is_orthonormal_to_1e_13() {
        let nodes = sphere_quadrature_order7();
        let ys: Vec<[f64; HOA_CH]> = nodes
            .iter()
            .map(|nd| eval_sh_order7(nd.az_rad, nd.el_rad))
            .collect();
        let mut max_diag = 0.0_f64;
        let mut max_off = 0.0_f64;
        for i in 0..HOA_CH {
            for j in 0..HOA_CH {
                let mut g = 0.0_f64;
                for q in 0..nodes.len() {
                    g += nodes[q].weight * ys[q][i] * ys[q][j];
                }
                if i == j {
                    max_diag = max_diag.max((g - 1.0).abs());
                } else {
                    max_off = max_off.max(g.abs());
                }
            }
        }
        assert!(
            max_diag < 1e-13 && max_off < 1e-13,
            "Order-7 Gram error: diag={max_diag:e}, off={max_off:e}"
        );
    }

    #[test]
    fn hold_taper_is_the_papers_half_sided_hann() {
        // Hold et al. (ICASSP 2019), Sect. 3.1 examples.
        let near = |got: &[f64], want: &[f64]| {
            got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-12)
        };
        assert!(near(&half_sided_hann_weights(3), &[1.0, 1.0, 1.0, 0.5]));
        assert!(near(
            &half_sided_hann_weights(4),
            &[1.0, 1.0, 1.0, 1.0, 0.5]
        ));
        assert!(near(
            &half_sided_hann_weights(5),
            &[1.0, 1.0, 1.0, 1.0, 0.75, 0.25]
        ));
        // spaudiopy.process.half_sided_Hann(7), the paper's reference implementation.
        let want7 = [
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.853_553_390_593,
            0.5,
            0.146_446_609_407,
        ];
        assert!(near(&half_sided_hann_weights(7), &want7));
        // Full-strength taper keeps the relative window and the diffuse energy.
        let w = hold_sh_taper_weights(1.0);
        let comp = 1.322_616_052_865_f64;
        assert!((w[0] - comp).abs() < 1e-9, "w0 = {}", w[0]);
        assert!((w[7] - want7[7] * comp).abs() < 1e-9, "w7 = {}", w[7]);
        let e: f64 = (0..=HOA_ORDER)
            .map(|n| (2 * n + 1) as f64 * w[n] * w[n])
            .sum();
        let e_unit: f64 = (0..=HOA_ORDER).map(|n| (2 * n + 1) as f64).sum();
        assert!(
            (e - e_unit).abs() < 1e-9,
            "diffuse energy {e:.9} != {e_unit:.9}"
        );
        // Zero strength is the identity.
        for w in hold_sh_taper_weights(0.0) {
            assert!((w - 1.0).abs() < 1e-15);
        }
    }

    #[test]
    fn magls_preserves_hf_magnitude_better_than_plain_ls() {
        let geom = SnowmanGeom::default();
        let c = 344.854;
        let dist = 2.0;
        let freqs: Vec<f64> = (0..=128).map(|k| (k as f64) * 16_000.0 / 128.0).collect();
        let dec = MagLsDecoder::build(&freqs, geom, dist, c, false, 0.0);
        // Also compute raw LS at 10 kHz to compare against MagLS.
        let k10 = 80usize; // 10 kHz
        let f10 = freqs[k10];
        let nodes = sphere_quadrature_order7();
        let mut ls_l = [Complex::ZERO; HOA_CH];
        for nd in &nodes {
            let h = snowman_hrtf(
                f10,
                geom,
                nd.az_rad.to_degrees(),
                nd.el_rad.to_degrees(),
                dist,
                1.0,
                c,
                false,
            );
            let y = eval_sh_order7(nd.az_rad, nd.el_rad);
            for ch in 0..HOA_CH {
                ls_l[ch] = ls_l[ch].add(h.scale(nd.weight * y[ch]));
            }
        }

        // Measure average HF magnitude error over 12 horizontal test angles.
        let mut err_magls = 0.0_f64;
        let mut err_ls = 0.0_f64;
        for step in 0..12 {
            let az = -150.0 + (step as f64) * 30.0;
            let exact = snowman_hrtf(f10, geom, az, 0.0, dist, 1.0, c, false).norm();
            let y = eval_sh_order7(az.to_radians(), 0.0);
            let mut m_rec = Complex::ZERO;
            let mut l_rec = Complex::ZERO;
            for ch in 0..HOA_CH {
                m_rec = m_rec.add(dec.dec_l[k10][ch].scale(y[ch]));
                l_rec = l_rec.add(ls_l[ch].scale(y[ch]));
            }
            err_magls += (m_rec.norm() - exact).powi(2);
            err_ls += (l_rec.norm() - exact).powi(2);
        }
        assert!(
            err_magls < err_ls,
            "MagLS HF error ({err_magls:.4e}) should beat plain LS ({err_ls:.4e})"
        );
    }

    #[test]
    fn kermit_canfield_warped_allpass_is_exact_unit_magnitude_and_dispersive() {
        let fs = 48_000.0;
        let freqs: Vec<f64> = (0..=512).map(|k| (k as f64) * fs / 1024.0).collect();
        let hl = kermit_canfield_warped_allpass(&freqs, fs, 1.0);
        let hr = kermit_canfield_warped_allpass(&freqs, fs, -1.0);

        let max_mag_err = hl
            .iter()
            .chain(hr.iter())
            .map(|c| (c.norm() - 1.0).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_mag_err < 1e-13,
            "all-pass magnitude ripple: {max_mag_err:e}"
        );

        // Verify phase difference between L and R decorrelators is non-trivial across mids.
        let mut phase_diff_sum = 0.0_f64;
        for k in 10..200 {
            let diff = hl[k].mul(hr[k].conj()).arg().abs();
            phase_diff_sum += diff;
        }
        assert!(
            phase_diff_sum > 5.0,
            "expected substantial inter-channel phase decorrelation, got {phase_diff_sum:.3}"
        );
    }

    // ---- Real-SH rotation -------------------------------------------------

    fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0_f64; 3]; 3];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, o) in row.iter_mut().enumerate() {
                *o = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        out
    }

    fn mat3_vec(g: &[[f64; 3]; 3], v: &[f64; 3]) -> [f64; 3] {
        [
            g[0][0] * v[0] + g[0][1] * v[1] + g[0][2] * v[2],
            g[1][0] * v[0] + g[1][1] * v[1] + g[1][2] * v[2],
            g[2][0] * v[0] + g[2][1] * v[1] + g[2][2] * v[2],
        ]
    }

    /// Unit direction for `(az, el)`: `+x` front, `+y` left, `+z` up.
    fn dir(az: f64, el: f64) -> [f64; 3] {
        [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    }

    fn az_el(v: &[f64; 3]) -> (f64, f64) {
        (v[1].atan2(v[0]), v[2].clamp(-1.0, 1.0).asin())
    }

    fn order_of_channel(i: usize) -> usize {
        let mut n = 0;
        while (n + 1) * (n + 1) <= i {
            n += 1;
        }
        n
    }

    fn det_dim(a: &mut [[f64; MAX_ORDER_DIM]; MAX_ORDER_DIM], dim: usize) -> f64 {
        let mut det = 1.0_f64;
        for col in 0..dim {
            let mut pivot = col;
            for r in (col + 1)..dim {
                if a[r][col].abs() > a[pivot][col].abs() {
                    pivot = r;
                }
            }
            if a[pivot][col].abs() < 1e-300 {
                return 0.0;
            }
            if pivot != col {
                a.swap(col, pivot);
                det = -det;
            }
            det *= a[col][col];
            let p = a[col][col];
            for r in (col + 1)..dim {
                let f = a[r][col] / p;
                for c in col..dim {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
        det
    }

    #[test]
    fn wigner_d_is_orthogonal_and_additive_in_beta() {
        const J: isize = HOA_ORDER as isize;
        let beta = 0.7_f64;
        let mut max_orth = 0.0_f64;
        for m1 in -J..=J {
            for m2 in -J..=J {
                let mut dot = 0.0_f64;
                for k in -J..=J {
                    dot += wigner_d(HOA_ORDER, k, m1, beta) * wigner_d(HOA_ORDER, k, m2, beta);
                }
                let want = if m1 == m2 { 1.0 } else { 0.0 };
                max_orth = max_orth.max((dot - want).abs());
            }
        }
        assert!(
            max_orth < 1e-12,
            "d-matrix orthogonality error {max_orth:e}"
        );

        let mut max_zero = 0.0_f64;
        for m1 in -J..=J {
            for m2 in -J..=J {
                let want = if m1 == m2 { 1.0 } else { 0.0 };
                max_zero = max_zero.max((wigner_d(HOA_ORDER, m1, m2, 0.0) - want).abs());
            }
        }
        assert!(max_zero < 1e-15, "d(0) is not the identity: {max_zero:e}");

        let (b1, b2) = (0.31_f64, -0.44_f64);
        let mut max_add = 0.0_f64;
        for m1 in -J..=J {
            for m2 in -J..=J {
                let mut acc = 0.0_f64;
                for k in -J..=J {
                    acc += wigner_d(HOA_ORDER, m1, k, b1) * wigner_d(HOA_ORDER, k, m2, b2);
                }
                max_add = max_add.max((acc - wigner_d(HOA_ORDER, m1, m2, b1 + b2)).abs());
            }
        }
        assert!(max_add < 1e-12, "d(b1) d(b2) != d(b1 + b2): {max_add:e}");
    }

    #[test]
    fn rotation_identity_at_zero_angles() {
        let rot = HoARotation::from_yaw_pitch_roll(0.0, 0.0, 0.0);
        let id = HoARotation::identity();
        let mut max = 0.0_f64;
        for (a, b) in rot.matrix().iter().zip(id.matrix().iter()) {
            for (x, y) in a.iter().zip(b.iter()) {
                max = max.max((x - y).abs());
            }
        }
        assert!(max < 1e-14, "identity rotation error {max:e}");

        let x = eval_sh_order7(0.61, 0.37);
        let y = rot.apply(&x);
        let mut max_apply = 0.0_f64;
        for (a, b) in x.iter().zip(y.iter()) {
            max_apply = max_apply.max((a - b).abs());
        }
        assert!(max_apply < 1e-14, "identity apply error {max_apply:e}");
    }

    #[test]
    fn rotation_matches_rotated_plane_wave() {
        let cases = [
            (0.0, 0.0, 0.0),
            (0.3, 0.0, 0.0),
            (0.0, 0.4, 0.0),
            (0.0, 0.0, -0.7),
            (0.4, 0.2, -0.15),
            (-1.2, 0.6, 0.3),
            (2.0, -0.9, 1.1),
            (PI, 0.0, 0.0),
            (0.3, PI, 0.0),
        ];
        let dirs = [
            (0.0, 0.0),
            (PI / 2.0, 0.0),
            (PI, 0.0),
            (-2.2, 0.6),
            (0.7, -1.2),
            (0.0, 1.4),
            (3.0, -0.3),
        ];
        let mut worst = 0.0_f64;
        let mut worst_case = (0usize, 0usize);
        for (ci, &(yaw, pitch, roll)) in cases.iter().enumerate() {
            let g = yaw_pitch_roll_matrix(yaw, pitch, roll);
            let rot = HoARotation::from_yaw_pitch_roll(yaw, pitch, roll);
            for (di, &(az, el)) in dirs.iter().enumerate() {
                let (az2, el2) = az_el(&mat3_vec(&g, &dir(az, el)));
                let got = rot.apply(&eval_sh_order7(az, el));
                let want = eval_sh_order7(az2, el2);
                let err = got
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                if err > worst {
                    worst = err;
                    worst_case = (ci, di);
                }
            }
        }
        assert!(
            worst < 1e-12,
            "plane-wave rotation error {worst:e} at case {worst_case:?}"
        );
    }

    #[test]
    fn yaw_composition_is_additive() {
        let (a, b) = (0.37_f64, -1.05_f64);
        let ra = HoARotation::from_yaw_pitch_roll(a, 0.0, 0.0);
        let rb = HoARotation::from_yaw_pitch_roll(b, 0.0, 0.0);
        let rab = HoARotation::from_yaw_pitch_roll(a + b, 0.0, 0.0);
        let comp = ra.compose(&rb);
        let mut max = 0.0_f64;
        for (x, y) in comp.matrix().iter().zip(rab.matrix().iter()) {
            for (p, q) in x.iter().zip(y.iter()) {
                max = max.max((p - q).abs());
            }
        }
        assert!(max < 1e-12, "yaw composition error {max:e}");

        let x = eval_sh_order7(0.2, 0.1);
        let by_parts = ra.apply(&rb.apply(&x));
        let direct = rab.apply(&x);
        let mut max_apply = 0.0_f64;
        for (p, q) in by_parts.iter().zip(direct.iter()) {
            max_apply = max_apply.max((p - q).abs());
        }
        assert!(
            max_apply < 1e-12,
            "yaw composition apply error {max_apply:e}"
        );
    }

    #[test]
    fn general_composition_matches_matrix_product() {
        let ga = yaw_pitch_roll_matrix(0.3, 0.1, -0.2);
        let gb = yaw_pitch_roll_matrix(-0.5, 0.25, 0.05);
        let a = HoARotation::from_rotation_matrix(&ga);
        let b = HoARotation::from_rotation_matrix(&gb);
        let ab = HoARotation::from_rotation_matrix(&mat3_mul(&ga, &gb));
        let comp = a.compose(&b);
        let mut max = 0.0_f64;
        for (x, y) in comp.matrix().iter().zip(ab.matrix().iter()) {
            for (p, q) in x.iter().zip(y.iter()) {
                max = max.max((p - q).abs());
            }
        }
        assert!(max < 1e-12, "general composition error {max:e}");
    }

    #[test]
    fn rotation_is_block_diagonal_and_orthogonal_per_order() {
        let rot = HoARotation::from_yaw_pitch_roll(0.4, 0.2, -0.15);
        let m = rot.matrix();
        let mut max_off = 0.0_f64;
        for (i, row) in m.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if order_of_channel(i) != order_of_channel(j) {
                    max_off = max_off.max(v.abs());
                }
            }
        }
        assert_eq!(max_off, 0.0, "off-block coupling {max_off:e}");

        let mut max_orth = 0.0_f64;
        for n in 0..=HOA_ORDER {
            let base = n * n;
            let dim = 2 * n + 1;
            for i in 0..dim {
                for j in 0..dim {
                    let mut dot = 0.0_f64;
                    for k in 0..dim {
                        dot += m[base + i][base + k] * m[base + j][base + k];
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    max_orth = max_orth.max((dot - want).abs());
                }
            }
            let mut block = [[0.0_f64; MAX_ORDER_DIM]; MAX_ORDER_DIM];
            for (i, row) in block.iter_mut().enumerate().take(dim) {
                for (j, b) in row.iter_mut().enumerate().take(dim) {
                    *b = m[base + i][base + j];
                }
            }
            let det = det_dim(&mut block, dim);
            assert!((det - 1.0).abs() < 1e-12, "order {n} determinant {det}");
        }
        assert!(
            max_orth < 1e-12,
            "order-block orthogonality error {max_orth:e}"
        );
    }

    #[test]
    fn rotation_matches_quadrature_projection() {
        let nodes = sphere_quadrature_order7();
        let sh_nodes: Vec<[f64; HOA_CH]> = nodes
            .iter()
            .map(|nd| eval_sh_order7(nd.az_rad, nd.el_rad))
            .collect();
        for &(yaw, pitch, roll) in &[(0.4_f64, 0.2, -0.15), (-1.2, 0.6, 0.3)] {
            let g = yaw_pitch_roll_matrix(yaw, pitch, roll);
            let rot = HoARotation::from_yaw_pitch_roll(yaw, pitch, roll);
            let mut quad = [[0.0_f64; HOA_CH]; HOA_CH];
            for (nd, y0) in nodes.iter().zip(&sh_nodes) {
                let (az2, el2) = az_el(&mat3_vec(&g, &dir(nd.az_rad, nd.el_rad)));
                let y1 = eval_sh_order7(az2, el2);
                for (row, &v) in quad.iter_mut().zip(y1.iter()) {
                    let wv = nd.weight * v;
                    for (q, &u) in row.iter_mut().zip(y0.iter()) {
                        *q += wv * u;
                    }
                }
            }
            let mut max = 0.0_f64;
            for (qrow, mrow) in quad.iter().zip(rot.matrix().iter()) {
                for (&q, &v) in qrow.iter().zip(mrow.iter()) {
                    max = max.max((q - v).abs());
                }
            }
            assert!(
                max < 1e-12,
                "quadrature vs Wigner error {max:e} for yaw={yaw} pitch={pitch} roll={roll}"
            );
        }
    }

    #[test]
    fn hop_rotation_matches_per_frame_rotation() {
        let rot = HoARotation::from_yaw_pitch_roll(0.5, -0.3, 0.2);
        for hop_len in [128usize, 256] {
            let mut hop: Vec<[f64; HOA_CH]> = (0..hop_len)
                .map(|k| eval_sh_order7(k as f64 * 0.01, -0.4 + 0.003 * k as f64))
                .collect();
            let original = hop.clone();
            rot.apply_hop(&mut hop);
            let mut max = 0.0_f64;
            for (frame, &src) in hop.iter().zip(original.iter()) {
                let want = rot.apply(&src);
                for (a, b) in frame.iter().zip(want.iter()) {
                    max = max.max((a - b).abs());
                }
            }
            assert!(
                max < 1e-14,
                "hop rotation error {max:e} for {hop_len} frames"
            );
        }
    }

    /// A plane wave encoded as `b = Y(Ω_s)` must decode to that speaker's feed
    /// exactly under pure mode matching (`taper = 0`), and to that same feed as
    /// the energy peak under the shipped max-rE taper. A decoder built from `Y`
    /// instead of `pinv(Y)`, or with the transpose flipped, cannot pass.
    #[test]
    fn hoa_bed_decoder_mode_matches_each_speaker() {
        // The 7.1.4 ring as the Plus renderer places it (nominal width).
        let dirs = [
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (142.5, 0.0),
            (-142.5, 0.0),
            (100.0, 0.0),
            (-100.0, 0.0),
            (45.0, 45.0),
            (-45.0, 45.0),
            (135.0, 45.0),
            (-135.0, 45.0),
            (0.0, 45.0),
        ];
        let exact = HoaBedDecoder::mode_matching(&dirs, 0.0).expect("mode matching");
        let tapered = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE decode");
        assert_eq!(exact.feeds(), dirs.len());
        let mut max_exact = 0.0_f64;
        let mut min_peak = f64::INFINITY;
        for (s, &(az_deg, el_deg)) in dirs.iter().enumerate() {
            let b = eval_sh_order7(az_deg.to_radians(), el_deg.to_radians());
            let mut out = vec![Vec::new(); dirs.len()];
            exact.decode_interleaved(&b, 1, &mut out);
            for (j, buf) in out.iter().enumerate() {
                let want = if j == s { 1.0 } else { 0.0 };
                max_exact = max_exact.max((buf[0] - want).abs());
            }
            let mut t = vec![Vec::new(); dirs.len()];
            tapered.decode_interleaved(&b, 1, &mut t);
            let (peak, gain) =
                t.iter()
                    .enumerate()
                    .fold((0usize, 0.0_f64), |(pi, pg), (j, buf)| {
                        if buf[0].abs() > pg {
                            (j, buf[0].abs())
                        } else {
                            (pi, pg)
                        }
                    });
            assert_eq!(
                peak, s,
                "max-rE decode of a plane wave from feed {s} peaks at feed {peak}"
            );
            min_peak = min_peak.min(gain);
        }
        let max_weight = exact
            .weights()
            .iter()
            .flat_map(|w| w.iter())
            .fold(0.0_f64, |m, w| m.max(w.abs()));
        eprintln!(
            "HOA bed decode: mode-match max err {max_exact:.3e}, max-rE min on-axis gain \
             {min_peak:.3}, max |weight| {max_weight:.3}"
        );
        assert!(
            max_exact < 1e-6,
            "mode matching is not exact: {max_exact:.3e}"
        );
        assert!(
            min_peak > 0.3,
            "max-rE on-axis gain collapsed: {min_peak:.3}"
        );
        assert!(
            max_weight.is_finite() && max_weight < 100.0,
            "decode weights are unstable: {max_weight:.3}"
        );
    }

    /// Folding the pose into the decode weights must equal decoding the rotated
    /// bus with the unrotated decoder — otherwise a `--pose` render would decode
    /// a field it never rotated, or rotate one twice.
    #[test]
    fn hoa_bed_decoder_pose_fold_matches_decoding_the_rotated_field() {
        let dirs = [
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (142.5, 0.0),
            (-142.5, 0.0),
            (100.0, 0.0),
            (-100.0, 0.0),
            (45.0, 45.0),
            (-45.0, 45.0),
            (135.0, 45.0),
            (-135.0, 45.0),
            (0.0, 45.0),
        ];
        let base = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE decode");
        let rot = HoARotation::from_yaw_pitch_roll(0.7, -0.25, 0.15);
        let mut folded = base.clone();
        folded.fold_pose(&rot);

        let bus: Vec<f64> = (0..HOA_CH)
            .map(|c| (0.3 * c as f64).sin() + 0.5 * (0.11 * c as f64).cos())
            .collect();
        let rotated = rot.apply(&{
            let mut frame = [0.0; HOA_CH];
            frame.copy_from_slice(&bus);
            frame
        });
        let mut want = vec![Vec::new(); dirs.len()];
        base.decode_interleaved(&rotated, 1, &mut want);
        let mut got = vec![Vec::new(); dirs.len()];
        folded.decode_interleaved(&bus, 1, &mut got);
        let mut max = 0.0_f64;
        for (a, b) in got.iter().zip(want.iter()) {
            max = max.max((a[0] - b[0]).abs());
        }
        eprintln!("HOA bed pose fold: max |diff| {max:.3e}");
        assert!(max < 1e-12, "pose fold diverged: {max:.3e}");
    }
}

#[cfg(all(test, feature = "cuda"))]
mod rotation_gpu_parity {
    use super::*;
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;

    /// Deterministic xorshift64 stream (no dependency on any engine RNG).
    fn next_bits(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Mantissas with 52 significant bits and exponents spanning `2^-40 .. 2^40`,
    /// so a different accumulation order or a dropped order block changes bits.
    fn next_f64(state: &mut u64) -> f64 {
        let bits = next_bits(state);
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        let exp = ((bits >> 1) % 81) as i32 - 40;
        let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
        sign * mant * 2.0_f64.powi(exp)
    }

    /// The batched CUDA hop rotation must reproduce [`HoARotation::apply`] bit
    /// for bit on every frame and coefficient: same per-order-block terms, same
    /// ascending accumulation, same non-contracted IEEE arithmetic.
    /// `ABRAS_SABOTAGE_HOA_ROT_TERMS=1` drops the order-7 block and turns this
    /// red; `ABRAS_SABOTAGE_HOA_ROTATE_CPU_ONLY=1` closes the device branch and
    /// reds the dispatch assertion.
    #[test]
    fn hoa_rotation_gpu_is_bit_identical_to_the_cpu_reference() {
        let Some(_rt) =
            shared_cuda_runtime_or_skip("hoa_rotation_gpu_is_bit_identical_to_the_cpu_reference")
        else {
            return;
        };
        let _guard = STAGE_COUNT_LOCK.lock().expect("stage-count lock");
        let rot = HoARotation::from_yaw_pitch_roll(0.71, -0.33, 0.19);
        // At or above the measured crossover, so the parity assertion covers
        // the dispatched device path rather than the gated CPU body.
        let frames = HOA_ROTATE_GPU_MIN_FRAMES;
        let mut state = 0x0DDB_1A5E_5BAD_5EEDu64;
        let mut hop: Vec<[f64; HOA_CH]> = (0..frames)
            .map(|_| std::array::from_fn(|_| next_f64(&mut state)))
            .collect();
        let original = hop.clone();
        let before = crate::cuda_report::stage_counts("hoa-rotate");
        rot.apply_hop(&mut hop);
        let after = crate::cuda_report::stage_counts("hoa-rotate");
        assert!(
            after.0 > before.0,
            "apply_hop did not dispatch the GPU at the measured gate ({frames} frames; \
             hoa-rotate GPU calls {} -> {})",
            before.0,
            after.0
        );

        for (f, (frame, &src)) in hop.iter().zip(original.iter()).enumerate() {
            let want = rot.apply(&src);
            for (c, (gpu, cpu)) in frame.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    gpu.to_bits(),
                    cpu.to_bits(),
                    "frame {f} ACN {c}: gpu {gpu:e} != cpu {cpu:e}"
                );
            }
        }
    }

    /// Serializes the tests that assert on the process-global
    /// [`crate::cuda_report`] stage counters (cargo runs them concurrently).
    static STAGE_COUNT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Ordered key for ULP distance: sign-magnitude bits mapped onto a
    /// monotonic integer, so adjacent floats are one apart across zero.
    fn ordered(bits: u64) -> i64 {
        let v = bits as i64;
        if v < 0 { i64::MIN.wrapping_sub(v) } else { v }
    }

    fn ulp_distance(a: f64, b: f64) -> u64 {
        ordered(a.to_bits()).abs_diff(ordered(b.to_bits()))
    }

    /// Device vs CPU rotation of one fixed plane-wave SH vector repeated to the
    /// measured gate: bit-identical, with the measured deviation reported
    /// (0 differing samples, max |Δ| 0, max 0 ULP when clean).
    ///
    /// Red legs: `ABRAS_SABOTAGE_HOA_ROTATE_CPU_ONLY=1` closes the device
    /// branch, so the `"hoa-rotate"` counter does not move and the dispatch
    /// assertion fails; `ABRAS_SABOTAGE_HOA_ROT_TERMS=1` drops the order-7
    /// block on the device and the bit comparison fails with the deviation
    /// printed in the panic message.
    #[test]
    fn hoa_rotation_of_a_fixed_plane_wave_is_bit_identical() {
        let Some(_rt) =
            shared_cuda_runtime_or_skip("hoa_rotation_of_a_fixed_plane_wave_is_bit_identical")
        else {
            return;
        };
        let _guard = STAGE_COUNT_LOCK.lock().expect("stage-count lock");
        let rot = HoARotation::from_yaw_pitch_roll(0.71, -0.33, 0.19);
        // One fixed plane-wave direction as an order-7 SH vector, repeated to
        // the measured gate so the production dispatch takes the device path.
        let dir_sh = eval_sh_order7(0.9, 0.3);
        let frames = HOA_ROTATE_GPU_MIN_FRAMES;
        let mut hop = vec![dir_sh; frames];
        let original = hop.clone();
        let before = crate::cuda_report::stage_counts("hoa-rotate");
        rot.apply_hop(&mut hop);
        let after = crate::cuda_report::stage_counts("hoa-rotate");
        assert!(
            after.0 > before.0,
            "a {frames}-frame fixed-SH hop did not dispatch the GPU (hoa-rotate GPU \
             calls {} -> {})",
            before.0,
            after.0
        );

        let mut differing = 0usize;
        let mut max_abs = 0.0_f64;
        let mut max_ulp = 0u64;
        for (f, (frame, &src)) in hop.iter().zip(original.iter()).enumerate() {
            let want = rot.apply(&src);
            for (c, (gpu, cpu)) in frame.iter().zip(want.iter()).enumerate() {
                if gpu.to_bits() != cpu.to_bits() {
                    differing += 1;
                }
                let abs = (gpu - cpu).abs();
                max_abs = max_abs.max(abs);
                max_ulp = max_ulp.max(ulp_distance(*gpu, *cpu));
                assert_eq!(
                    gpu.to_bits(),
                    cpu.to_bits(),
                    "fixed SH frame {f} ACN {c}: gpu {gpu:e} != cpu {cpu:e} \
                     (|Δ| {abs:e}, {} ULP)",
                    ulp_distance(*gpu, *cpu)
                );
            }
        }
        assert_eq!(differing, 0, "fixed plane-wave rotation is not bit-exact");
        eprintln!(
            "hoa-rotate fixed plane wave: {frames} frames x {HOA_CH} ACN, \
             {differing} bit differences, max |Δ| {max_abs:e}, max {max_ulp} ULP"
        );
    }

    /// The measured frame gate is load-bearing: a hop below
    /// [`HOA_ROTATE_GPU_MIN_FRAMES`] must keep the CPU body (the device path is
    /// 1.4-90x slower there), while a hop at the gate must dispatch.
    ///
    /// Red leg: `ABRAS_SABOTAGE_HOA_ROTATE_IGNORE_GATE=1` bypasses the gate, so
    /// the short hop dispatches and its "no GPU call" assertion fails.
    #[test]
    fn rotation_gate_keeps_short_hops_on_the_cpu() {
        let Some(_rt) = shared_cuda_runtime_or_skip("rotation_gate_keeps_short_hops_on_the_cpu")
        else {
            return;
        };
        let _guard = STAGE_COUNT_LOCK.lock().expect("stage-count lock");
        let rot = HoARotation::from_yaw_pitch_roll(0.35, 0.1, -0.2);
        let mut state = 0x0DDB_1A5E_5BAD_5EEEu64;

        let short = HOA_ROTATE_GPU_MIN_FRAMES - 1;
        let mut hop: Vec<[f64; HOA_CH]> = (0..short)
            .map(|_| std::array::from_fn(|_| next_f64(&mut state)))
            .collect();
        let original = hop.clone();
        let before = crate::cuda_report::stage_counts("hoa-rotate");
        rot.apply_hop(&mut hop);
        let after = crate::cuda_report::stage_counts("hoa-rotate");
        assert_eq!(
            after.0, before.0,
            "a {short}-frame hop dispatched the GPU below the measured crossover \
             ({HOA_ROTATE_GPU_MIN_FRAMES} frames)"
        );
        for (frame, &src) in hop.iter().zip(original.iter()) {
            let want = rot.apply(&src);
            for (c, (got, cpu)) in frame.iter().zip(want.iter()).enumerate() {
                assert_eq!(got.to_bits(), cpu.to_bits(), "short-hop CPU body ACN {c}");
            }
        }

        let at_gate = HOA_ROTATE_GPU_MIN_FRAMES;
        let mut hop: Vec<[f64; HOA_CH]> = (0..at_gate)
            .map(|_| std::array::from_fn(|_| next_f64(&mut state)))
            .collect();
        let before = crate::cuda_report::stage_counts("hoa-rotate");
        rot.apply_hop(&mut hop);
        let after = crate::cuda_report::stage_counts("hoa-rotate");
        assert_eq!(
            after.0,
            before.0 + 1,
            "a {at_gate}-frame hop did not dispatch the GPU at the measured gate"
        );
    }

    /// Best-of-5 end-to-end dispatch pairs for the hop rotation. The CPU side is
    /// the shipped per-frame [`HoARotation::apply`] loop; the GPU side is
    /// [`try_run_hoa_rotate_hop_gpu`], i.e. exactly what `apply_hop` dispatches,
    /// including the matrix H2D, input H2D and output D2H. The table decides the
    /// production frame-count gate (a GPU dispatch must never be a losing
    /// default at the 1-frame `HeadTrackedRoomDecoder::decode_zone` shape).
    #[test]
    #[ignore = "benchmark: run with --ignored --nocapture"]
    fn bench_hoa_rotate_hop_cpu_vs_gpu() {
        let Some(rt) = shared_cuda_runtime_or_skip("bench_hoa_rotate_hop_cpu_vs_gpu") else {
            return;
        };
        fn best_us(samples: usize, mut f: impl FnMut()) -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..samples {
                let start = std::time::Instant::now();
                f();
                best = best.min(start.elapsed().as_secs_f64() * 1e6);
            }
            best
        }

        let rot = HoARotation::from_yaw_pitch_roll(0.71, -0.33, 0.19);
        let mut state = 0x0DDB_1A5E_5BAD_5EEDu64;
        println!(
            "hoa_rotate_hop CPU vs GPU: {} / {} (compiled {}), best of 5 end-to-end",
            rt.info.name,
            rt.info.sm_arch(),
            rt.compiled_arch
        );
        println!("| frames | cpu_us | gpu_us | speedup | h2d+d2h_MiB | bit_exact |");
        for &frames in &[1usize, 8, 16, 64, 128, 256, 1024] {
            let input: Vec<[f64; HOA_CH]> = (0..frames)
                .map(|_| std::array::from_fn(|_| next_f64(&mut state)))
                .collect();

            let cpu_us = best_us(5, || {
                let mut hop = input.clone();
                for frame in hop.iter_mut() {
                    let rotated = rot.apply(frame);
                    *frame = rotated;
                }
                std::hint::black_box(&hop);
            });
            let gpu_us = best_us(5, || {
                let mut hop = input.clone();
                let ok = try_run_hoa_rotate_hop_gpu(&rot, &mut hop);
                assert!(ok, "GPU rotation failed at {frames} frames");
                std::hint::black_box(&hop);
            });

            let mut gpu = input.clone();
            assert!(try_run_hoa_rotate_hop_gpu(&rot, &mut gpu));
            let bit_exact = gpu.iter().zip(input.iter()).all(|(row, src)| {
                let cpu = rot.apply(src);
                row.iter()
                    .zip(cpu.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            });
            assert!(bit_exact, "{frames}-frame rotation is not bit-exact");

            let transfer_mib =
                (HOA_CH * HOA_CH * 8 + frames * HOA_CH * 8 * 2) as f64 / (1024.0 * 1024.0);
            println!(
                "| {frames} | {cpu_us:.2} | {gpu_us:.2} | {:.3}x | {transfer_mib:.3} | yes |",
                cpu_us / gpu_us
            );
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod bed_decode_gpu_parity {
    use super::*;
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;
    use std::time::Instant;

    /// Deterministic xorshift64 stream (same generator as `rotation_gpu_parity`).
    fn next_bits(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Mantissas with 52 significant bits and exponents spanning `2^-40 .. 2^40`,
    /// so a different accumulation order or a dropped term changes bits.
    fn next_f64(state: &mut u64) -> f64 {
        let bits = next_bits(state);
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        let exp = ((bits >> 1) % 81) as i32 - 40;
        let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
        sign * mant * 2.0_f64.powi(exp)
    }

    /// The 7.1.4 ring as the Plus renderer places it, copied from
    /// `hoa_bed_decoder_mode_matches_each_speaker`.
    fn dirs_714() -> Vec<(f64, f64)> {
        vec![
            (30.0, 0.0),
            (-30.0, 0.0),
            (0.0, 0.0),
            (142.5, 0.0),
            (-142.5, 0.0),
            (100.0, 0.0),
            (-100.0, 0.0),
            (45.0, 45.0),
            (-45.0, 45.0),
            (135.0, 45.0),
            (-135.0, 45.0),
            (0.0, 45.0),
        ]
    }

    /// BS.2051 9.1.6 directions, transcribed from `abras_pan::LAYOUT_916`
    /// (`crates/abras-pan/src/lib.rs`, `LAYOUT_916_SPEAKERS`): azimuth/elevation
    /// pairs only, layout order. Slot 3 is the LFE; the layout table gives it
    /// (0, 0), identical to FC. The duplicate row is kept because this is the
    /// layout's direction list verbatim (`mode_matching`'s ridge keeps the
    /// inverse finite and the weights bounded, max |w| ~ 5.2e-2).
    fn dirs_916() -> Vec<(f64, f64)> {
        vec![
            (45.0, 0.0),
            (-45.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (63.434_948_822_922_01, 0.0),
            (-63.434_948_822_922_01, 0.0),
            (90.0, 0.0),
            (-90.0, 0.0),
            (135.0, 0.0),
            (-135.0, 0.0),
            (45.0, 35.264_389_682_754_654),
            (-45.0, 35.264_389_682_754_654),
            (90.0, 45.0),
            (-90.0, 45.0),
            (135.0, 35.264_389_682_754_654),
            (-135.0, 35.264_389_682_754_654),
        ]
    }

    fn assert_bits_equal(what: &str, cpu: &[Vec<f64>], gpu: &[Vec<f64>]) {
        assert_eq!(cpu.len(), gpu.len(), "{what}: feed count");
        for (s, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
            assert_eq!(c.len(), g.len(), "{what}: feed {s} frame count");
            for (t, (cv, gv)) in c.iter().zip(g.iter()).enumerate() {
                assert_eq!(
                    gv.to_bits(),
                    cv.to_bits(),
                    "{what}: feed {s} frame {t}: gpu {gv:e} != cpu {cv:e}"
                );
            }
        }
    }

    /// The batched CUDA bed decode must reproduce
    /// [`HoaBedDecoder::decode_interleaved_cpu`] bit for bit on every feed and
    /// frame, for the 7.1.4 and 9.1.6 direction sets and the 0 / 1 / 257 frame
    /// shapes. `frames = 1` is below the measured dispatch gate and stays on
    /// the CPU; the 257-frame shape and the 64-frame zero-weight fixture are
    /// above it and pin the device path. The zero-weight fixture (all-zero
    /// feed row, ACN 63 zeroed on every feed, NaN in ACN 63) proves the kernel
    /// keeps the CPU's `w[c] != 0.0` skip instead of multiplying `0.0 * NaN`.
    /// `ABRAS_SABOTAGE_HOA_BED_TERMS=1` drops ACN 63 and turns this red;
    /// `ABRAS_SABOTAGE_HOA_BED_DECODE_CPU_ONLY=1` leaves every leg on the CPU
    /// and reds the final GPU-stage assertion.
    #[test]
    fn hoa_bed_decode_gpu_is_bit_identical_to_the_cpu_reference() {
        let Some(_rt) =
            shared_cuda_runtime_or_skip("hoa_bed_decode_gpu_is_bit_identical_to_the_cpu_reference")
        else {
            return;
        };
        let mut state = 0xBED0_DEC0_7E57_0001u64;

        for (name, dirs) in [("7.1.4", dirs_714()), ("9.1.6", dirs_916())] {
            let dec = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE bed decoder");
            let feeds = dec.feeds();

            // frames = 0: no dispatch, both paths leave the buffers empty.
            let mut empty_cpu = vec![Vec::new(); feeds];
            let mut empty_gpu = vec![Vec::new(); feeds];
            dec.decode_interleaved_cpu(&[], 0, &mut empty_cpu);
            dec.decode_interleaved(&[], 0, &mut empty_gpu);
            assert!(
                empty_gpu.iter().all(Vec::is_empty),
                "{name}: frames=0 must stay empty"
            );
            assert_bits_equal(&format!("{name} frames=0"), &empty_cpu, &empty_gpu);

            for frames in [1usize, 257] {
                let inter: Vec<f64> = (0..frames * HOA_CH).map(|_| next_f64(&mut state)).collect();
                let mut cpu = vec![Vec::new(); feeds];
                dec.decode_interleaved_cpu(&inter, frames, &mut cpu);
                let mut gpu = vec![Vec::new(); feeds];
                dec.decode_interleaved(&inter, frames, &mut gpu);
                assert_bits_equal(&format!("{name} frames={frames}"), &cpu, &gpu);
            }

            // Zero-weight skip proof: feed 0's row is all zeros and ACN 63 is
            // zero on every feed, while the input carries NaN in ACN 63.
            let mut skip = dec.clone();
            skip.weights[0] = [0.0; HOA_CH];
            for row in skip.weights.iter_mut() {
                row[HOA_CH - 1] = 0.0;
            }
            let frames = 64usize;
            let mut inter: Vec<f64> = (0..frames * HOA_CH).map(|_| next_f64(&mut state)).collect();
            for t in 0..frames {
                inter[t * HOA_CH + (HOA_CH - 1)] = f64::NAN;
            }
            let mut cpu = vec![Vec::new(); feeds];
            skip.decode_interleaved_cpu(&inter, frames, &mut cpu);
            let mut gpu = vec![Vec::new(); feeds];
            skip.decode_interleaved(&inter, frames, &mut gpu);
            assert_bits_equal(&format!("{name} zero-weight skip"), &cpu, &gpu);
            for (t, v) in gpu[0].iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    0.0f64.to_bits(),
                    "{name} frame {t}: an all-zero weight row must decode to +0.0"
                );
            }
            for (s, buf) in gpu.iter().enumerate().skip(1) {
                assert!(
                    buf.iter().all(|v| v.is_finite()),
                    "{name} feed {s}: a zero weight must skip its NaN coefficient"
                );
            }
        }

        assert!(
            crate::cuda_report::summary()
                .lines
                .iter()
                .any(|line| line.starts_with("stage hoa-bed-decode: GPU")),
            "cuda_report must record the HOA bed decode GPU stage, got {:?}",
            crate::cuda_report::summary().lines
        );
    }

    /// Below the measured crossover the shim must refuse the device: the public
    /// decode then runs the CPU body and stays bit-equal to
    /// [`HoaBedDecoder::decode_interleaved_cpu`]. The shapes sit just under the
    /// 384-output-sample gate for both production feed counts (7.1.4: 31 x 12
    /// = 372; 9.1.6: 23 x 16 = 368).
    ///
    /// Red leg: `ABRAS_SABOTAGE_HOA_BED_DECODE_IGNORE_GATE=1` dispatches below
    /// the crossover and the "refused" assertion fails.
    #[test]
    fn bed_decode_gate_keeps_short_blocks_on_the_cpu() {
        let Some(_rt) =
            shared_cuda_runtime_or_skip("bed_decode_gate_keeps_short_blocks_on_the_cpu")
        else {
            return;
        };
        let mut state = 0xBED0_DEC0_7E57_0003u64;
        for (name, dirs, frames) in [("7.1.4", dirs_714(), 31usize), ("9.1.6", dirs_916(), 23)] {
            let dec = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE bed decoder");
            let feeds = dec.feeds();
            assert!(
                frames * feeds < HOA_BED_DECODE_GPU_MIN_OUTPUT_SAMPLES,
                "{name}: the sub-gate shape {frames} x {feeds} is not below the gate"
            );
            let inter: Vec<f64> = (0..frames * HOA_CH).map(|_| next_f64(&mut state)).collect();
            let mut refused = vec![Vec::new(); feeds];
            assert!(
                !try_run_hoa_bed_decode_gpu(&dec, &inter, frames, &mut refused),
                "{name}: the bed-decode gate let {frames} frames x {feeds} feeds through (gate \
                 {HOA_BED_DECODE_GPU_MIN_OUTPUT_SAMPLES} output samples)"
            );
            assert!(
                refused.iter().all(Vec::is_empty),
                "{name}: a refused dispatch must not write the output buffers"
            );
            let mut cpu = vec![Vec::new(); feeds];
            dec.decode_interleaved_cpu(&inter, frames, &mut cpu);
            let mut got = vec![Vec::new(); feeds];
            dec.decode_interleaved(&inter, frames, &mut got);
            assert_bits_equal(
                &format!("{name} frames={frames} below the gate"),
                &cpu,
                &got,
            );
        }
        let (_, cpu_calls) = crate::cuda_report::stage_counts("hoa-bed-decode");
        assert!(
            cpu_calls > 0,
            "a below-crossover decode must record a CPU fallback for the stage"
        );
    }

    fn time_us(iters: usize, mut f: impl FnMut()) -> f64 {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    }

    /// Measurement row for the ledger (not a gate): CPU reference vs
    /// device-synced GPU call, including the H2D weight/input upload and the
    /// D2H output download that the production dispatch performs. Run with
    /// `--ignored --nocapture`. A ~1x result is an acceptable outcome and is
    /// recorded rather than forced.
    #[test]
    #[ignore = "measurement: CPU vs device wall time; run with --ignored --nocapture"]
    fn bench_hoa_bed_decode_cpu_vs_gpu() {
        let Some(rt) = shared_cuda_runtime_or_skip("bench_hoa_bed_decode_cpu_vs_gpu") else {
            return;
        };
        let mut state = 0xBED0_DEC0_7E57_0002u64;
        // Small frames first: the per-call upload/launch/readback floor is what
        // the eligibility gate must keep on the CPU; 480/4800 are the
        // production block lengths and the long block.
        for (name, dirs, frames) in [
            ("7.1.4", dirs_714(), 1usize),
            ("7.1.4", dirs_714(), 8),
            ("7.1.4", dirs_714(), 32),
            ("7.1.4", dirs_714(), 128),
            ("7.1.4", dirs_714(), 256),
            ("7.1.4", dirs_714(), 480),
            ("9.1.6", dirs_916(), 1),
            ("9.1.6", dirs_916(), 8),
            ("9.1.6", dirs_916(), 32),
            ("9.1.6", dirs_916(), 128),
            ("9.1.6", dirs_916(), 256),
            ("9.1.6", dirs_916(), 480),
            ("9.1.6", dirs_916(), 4800),
        ] {
            let dec = HoaBedDecoder::mode_matching(&dirs, 0.35).expect("max-rE bed decoder");
            let feeds = dec.feeds();
            let inter: Vec<f64> = (0..frames * HOA_CH).map(|_| next_f64(&mut state)).collect();
            let flat_w: Vec<f64> = dec.weights.iter().flatten().copied().collect();

            let mut out = vec![Vec::new(); feeds];
            let iters = (48_000_000usize / (feeds * frames * HOA_CH)).clamp(3, 200);
            let cpu_us = time_us(iters, || {
                dec.decode_interleaved_cpu(&inter, frames, &mut out);
            });
            // Warm the thread's device state so the timed call does not include
            // context/module setup.
            let _ = rt
                .run_hoa_bed_decode(&flat_w, &inter, frames, feeds, HOA_CH)
                .expect("hoa bed decode warm-up");
            let gpu_us = time_us(iters, || {
                let _ = rt
                    .run_hoa_bed_decode(&flat_w, &inter, frames, feeds, HOA_CH)
                    .expect("hoa bed decode device call");
            });
            eprintln!(
                "hoa-bed-decode bench {name} {feeds} feeds x {frames} frames x {iters} iters: \
                 cpu {cpu_us:.1} us/call, gpu {gpu_us:.1} us/call (device-synced, incl. H2D/D2H), \
                 speedup {:.2}x",
                cpu_us / gpu_us
            );
        }
    }
}

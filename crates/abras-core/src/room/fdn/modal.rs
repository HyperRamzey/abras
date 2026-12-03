//! Modal decomposition of a homogeneous FDN and the modal-excitation
//! distribution used as the coloration metric in the colorless-FDN papers.
//!
//! For a feedback matrix `A = U Γ` with `U` unitary and `Γ = diag(γ^{m_j})`,
//! the poles are `λ_i = γ w_i`, where the `w_i` are the `M = Σ m_j` roots of
//!
//! ```text
//! Q(w) = det(I − diag(w^{−m}) U) = 0,      |w_i| = 1,
//! ```
//!
//! (Equivalently `det(diag(w^{m}) − U) = 0`: the two differ by the non-zero
//! factor `∏ w^{−m_j}` on the circle.)
//!
//! and the transfer function has the constant-free partial-fraction form
//!
//! ```text
//! H(z) = Σ_i ρ_i λ_i / (z − λ_i) = Σ_i ρ_i / (1 − λ_i z^{-1}) − Σ_i ρ_i.
//! ```
//!
//! (The papers write `H(z) = d + Σ ρ_i / (1 − λ_i z^{-1})`; the direct gain
//! `d` absorbs the constant `−Σρ_i`. Their measured distribution
//! `20 log10 |ρ_i|` is unaffected by this convention because every pole has
//! the same magnitude `|λ_i| = γ`.)
//!
//! The residue of mode `i` follows from the adjugate form of `H`:
//!
//! ```text
//! ρ_i = [cᵀ adj(I − diag(λ_i^{−m}) U Γ) diag(λ_i^{−m}) b]
//!       / [λ_i · tr(adj(I − diag(w_i^{−m}) U) · diag(m w_i^{−m−1}) U)].
//! ```
//!
//! The two bracketed factors are the numerator and the derivative of the
//! characteristic determinant with respect to `z`; both are evaluated exactly
//! (adjugates by cofactor expansion), so the identity
//! `H(z) = Σ ρ_i / (1 − λ_i z^{-1})` holds to rounding error.
//!
//! # Root finding
//!
//! For unitary `U` the modes are exactly the zeros of the real function
//!
//! ```text
//! g(θ) = Re(e^{−jψ} F(θ)),   F(θ) = e^{jMθ/2} Q(e^{jθ}) = C ∏_i sin((θ − θ_i)/2),
//! ```
//!
//! with `C` a fixed complex constant and `ψ = arg C`. `F` therefore lies on a
//! fixed line through the origin, the line direction is read off the largest
//! sample, and `g` changes sign at every simple mode. The circle is sampled at
//! `samples_per_mode` points per mode; arcs with a sign change bracket one mode,
//! and arcs without one are bisected `max_levels` times to expose clustered
//! modes that an even number of sign changes would otherwise hide. Because `g`
//! has exactly `M` zeros on the circle, a count of `M` sign-change arcs
//! certifies that every arc holds exactly one mode — the same guarantee the
//! papers' Ehrlich–Aberth iteration provides, without its stagnation on tight
//! clusters. Each certified bracket is bisected to machine precision; the
//! residue identity above is the numerical correctness check.
//! [`ModalDecomposition::is_complete`] reports whether the count reached `M`.

use crate::fft::Complex;
use std::f64::consts::PI;

/// Root-finding controls for [`modal_decomposition`].
#[derive(Debug, Clone)]
pub struct ModalOptions {
    /// Base scan points per mode on the full circle.
    pub samples_per_mode: usize,
    /// Bisection levels applied to arcs that show no sign change, to expose
    /// clustered modes.
    pub max_levels: usize,
    /// Subdivision levels applied inside every sign-change bracket, to expose
    /// odd clusters of three or more modes.
    pub bracket_levels: usize,
    /// Bisection iterations used to locate each bracketed mode angle.
    pub bisection_iterations: usize,
}

impl Default for ModalOptions {
    fn default() -> Self {
        Self {
            samples_per_mode: 8,
            max_levels: 14,
            bracket_levels: 8,
            bisection_iterations: 64,
        }
    }
}

/// Errors from invalid modal-analysis input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModalError {
    /// A length, range, or finiteness condition failed.
    InvalidConfig,
    /// The mode count exceeds the scan budget.
    TooManyModes,
    /// `U` is not unitary to rounding, so the modes are not on the unit
    /// circle and the zero-counting argument does not apply.
    NotUnitary,
}

impl std::fmt::Display for ModalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => write!(f, "invalid modal-analysis configuration"),
            Self::TooManyModes => write!(f, "FDN order exceeds the modal scan budget"),
            Self::NotUnitary => write!(f, "feedback matrix is not unitary"),
        }
    }
}

impl std::error::Error for ModalError {}

/// Summary of the modal-excitation distribution `20 log10 |ρ_i|`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModalExcitationStats {
    /// Number of modes with a finite excitation value.
    pub n_modes: usize,
    pub mean_db: f64,
    /// Sample standard deviation (MATLAB `std`, `N − 1` normalization), as in
    /// the papers' Table 3.
    pub std_db: f64,
    pub max_db: f64,
    pub min_db: f64,
}

/// Poles and residues of a homogeneous FDN.
#[derive(Debug, Clone, PartialEq)]
pub struct ModalDecomposition {
    poles: Vec<Complex>,
    residues: Vec<Complex>,
    expected_modes: usize,
}

impl ModalDecomposition {
    /// Poles `λ_i = γ w_i`, sorted by angle.
    #[must_use]
    pub fn poles(&self) -> &[Complex] {
        &self.poles
    }

    /// Residues `ρ_i` of `H(z) = d + Σ ρ_i / (1 − λ_i z^{-1})`.
    #[must_use]
    pub fn residues(&self) -> &[Complex] {
        &self.residues
    }

    /// `M = Σ m_j`, the number of modes of a generic configuration.
    #[must_use]
    pub fn expected_modes(&self) -> usize {
        self.expected_modes
    }

    /// Whether the root scan found every mode.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.poles.len() == self.expected_modes
    }

    /// `20 log10 |ρ_i|` in dB. A residue that is exactly zero yields `-inf`,
    /// matching the papers' `db(abs(residues))`.
    #[must_use]
    pub fn excitation_db(&self) -> Vec<f64> {
        self.residues
            .iter()
            .map(|r| 20.0 * r.norm().log10())
            .collect()
    }

    /// Mean, sample standard deviation, and extrema of `20 log10 |ρ_i|`.
    /// Non-finite values (zero residues) are excluded from the statistics.
    #[must_use]
    pub fn excitation_stats(&self) -> ModalExcitationStats {
        let values: Vec<f64> = self
            .excitation_db()
            .into_iter()
            .filter(|v| v.is_finite())
            .collect();
        if values.is_empty() {
            return ModalExcitationStats {
                n_modes: 0,
                mean_db: f64::NAN,
                std_db: f64::NAN,
                max_db: f64::NAN,
                min_db: f64::NAN,
            };
        }
        let n = values.len();
        let mean = values.iter().sum::<f64>() / n as f64;
        let variance = if n > 1 {
            values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1) as f64
        } else {
            0.0
        };
        ModalExcitationStats {
            n_modes: n,
            mean_db: mean,
            std_db: variance.sqrt(),
            max_db: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            min_db: values.iter().copied().fold(f64::INFINITY, f64::min),
        }
    }

    /// Evaluate `Σ ρ_i λ_i / (z − λ_i)` (direct gain excluded).
    #[must_use]
    pub fn transfer(&self, z: Complex) -> Complex {
        let mut sum = Complex::default();
        for (pole, residue) in self.poles.iter().zip(self.residues.iter()) {
            let denom = z.sub(*pole);
            if denom.norm_sq() > 0.0 {
                sum = sum.add(residue.mul(*pole).div(denom));
            }
        }
        sum
    }
}

/// Decompose a homogeneous FDN into its modes.
///
/// * `delays` — delay-line lengths in samples.
/// * `unitary` — row-major `N × N` unilossless matrix `U`.
/// * `b`, `c` — input and output gain vectors.
/// * `gamma` — gain per sample, `0 < γ ≤ 1`.
///
/// Returns `Err(ModalError::InvalidConfig)` for inconsistent lengths or
/// non-finite input. Incompleteness of the root scan is reported by
/// [`ModalDecomposition::is_complete`], not by an error, so the metric remains
/// available for configurations with unresolved near-degenerate modes.
pub fn modal_decomposition(
    delays: &[usize],
    unitary: &[f64],
    b: &[f64],
    c: &[f64],
    gamma: f64,
    options: &ModalOptions,
) -> Result<ModalDecomposition, ModalError> {
    let n = delays.len();
    if n == 0
        || unitary.len() != n * n
        || b.len() != n
        || c.len() != n
        || !(gamma > 0.0 && gamma <= 1.0)
        || options.samples_per_mode < 2
        || options.max_levels > 64
        || options.bracket_levels > 24
        || options.bisection_iterations < 16
        || delays.contains(&0)
    {
        return Err(ModalError::InvalidConfig);
    }
    if unitary.iter().chain(b).chain(c).any(|v| !v.is_finite()) {
        return Err(ModalError::InvalidConfig);
    }
    // The zero-counting argument requires `U` to be unitary to rounding.
    if !is_unitary(unitary, n) {
        return Err(ModalError::NotUnitary);
    }
    let m: Vec<usize> = delays.to_vec();
    let expected: usize = m.iter().sum();
    if expected > 500_000 {
        return Err(ModalError::TooManyModes);
    }

    let mut ws = Workspace::new(n);
    let mut roots = find_modes(unitary, &m, expected, options, &mut ws);
    roots.sort_by(|a, b| {
        a.arg()
            .partial_cmp(&b.arg())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let residues = residues(unitary, &m, b, c, gamma, &roots, &mut ws);
    let poles: Vec<Complex> = roots.iter().map(|w| w.scale(gamma)).collect();
    Ok(ModalDecomposition {
        poles,
        residues,
        expected_modes: expected,
    })
}

/// Reusable buffers for the `N × N` complex linear algebra.
struct Workspace {
    n: usize,
    a: Vec<Complex>,
    ap: Vec<Complex>,
    lu: Vec<Complex>,
    d: Vec<Complex>,
    dp: Vec<Complex>,
    minor: Vec<Complex>,
    adj: Vec<Complex>,
}

impl Workspace {
    fn new(n: usize) -> Self {
        Self {
            n,
            a: vec![Complex::default(); n * n],
            ap: vec![Complex::default(); n * n],
            lu: vec![Complex::default(); n * n],
            d: vec![Complex::default(); n],
            dp: vec![Complex::default(); n],
            minor: vec![Complex::default(); (n.saturating_sub(1)).pow(2).max(1)],
            adj: vec![Complex::default(); n * n],
        }
    }
}

/// `w^m` for a non-negative integer exponent.
fn cpow(w: Complex, m: usize) -> Complex {
    let mut result = Complex::new(1.0, 0.0);
    let mut base = w;
    let mut e = m;
    while e > 0 {
        if e & 1 == 1 {
            result = result.mul(base);
        }
        base = base.mul(base);
        e >>= 1;
    }
    result
}

/// Determinant by LU with partial pivoting. `a` is destroyed. `n = 0` is 1.
fn lu_det(a: &mut [Complex], n: usize) -> Complex {
    let mut det = Complex::new(1.0, 0.0);
    for k in 0..n {
        let mut pivot_row = k;
        let mut best = a[k * n + k].norm();
        for i in k + 1..n {
            let v = a[i * n + k].norm();
            if v > best {
                best = v;
                pivot_row = i;
            }
        }
        if best == 0.0 {
            return Complex::default();
        }
        if pivot_row != k {
            for j in 0..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
            det = det.scale(-1.0);
        }
        let pivot = a[k * n + k];
        det = det.mul(pivot);
        for i in k + 1..n {
            let f = a[i * n + k].div(pivot);
            a[i * n + k] = Complex::default();
            for j in k + 1..n {
                a[i * n + j] = a[i * n + j].sub(f.mul(a[k * n + j]));
            }
        }
    }
    det
}

/// LU factorization in place; returns `false` if a pivot is exactly zero.
#[cfg(test)]
fn lu_factor(a: &mut [Complex], n: usize, piv: &mut [usize]) -> bool {
    for k in 0..n {
        let mut pivot_row = k;
        let mut best = a[k * n + k].norm();
        for i in k + 1..n {
            let v = a[i * n + k].norm();
            if v > best {
                best = v;
                pivot_row = i;
            }
        }
        if best == 0.0 {
            return false;
        }
        if pivot_row != k {
            for j in 0..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
        }
        piv[k] = pivot_row;
        let pivot = a[k * n + k];
        for i in k + 1..n {
            let f = a[i * n + k].div(pivot);
            a[i * n + k] = f;
            for j in k + 1..n {
                a[i * n + j] = a[i * n + j].sub(f.mul(a[k * n + j]));
            }
        }
    }
    true
}

/// Solve `A x = b` using the factorization from [`lu_factor`].
#[cfg(test)]
fn lu_solve(a: &[Complex], n: usize, piv: &[usize], x: &mut [Complex]) {
    for k in 0..n {
        if piv[k] != k {
            x.swap(k, piv[k]);
        }
        for i in k + 1..n {
            x[i] = x[i].sub(a[i * n + k].mul(x[k]));
        }
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in i + 1..n {
            s = s.sub(a[i * n + j].mul(x[j]));
        }
        x[i] = s.div(a[i * n + i]);
    }
}

/// `Q(w) = det(I − diag(w^{−m}) U)` at `w = e^{jθ}`.
fn q_on_circle(u: &[f64], m: &[usize], theta: f64, ws: &mut Workspace) -> Complex {
    let n = ws.n;
    for i in 0..n {
        let d = Complex::from_polar(1.0, -(m[i] as f64) * theta);
        for j in 0..n {
            let mut a = d.scale(-u[i * n + j]);
            if i == j {
                a = a.add(Complex::new(1.0, 0.0));
            }
            ws.a[i * n + j] = a;
        }
    }
    ws.lu.copy_from_slice(&ws.a);
    lu_det(&mut ws.lu, n)
}

/// `F(θ) = e^{jMθ/2} Q(e^{jθ})`. For unitary `U` this is a fixed complex
/// constant times the real function `∏ sin((θ − θ_i)/2)`, so its values lie on
/// a line through the origin and its zeros are exactly the modes.
fn line_value(u: &[f64], m: &[usize], modes: usize, theta: f64, ws: &mut Workspace) -> Complex {
    let q = q_on_circle(u, m, theta, ws);
    q.mul(Complex::from_polar(1.0, 0.5 * modes as f64 * theta))
}

/// `U` unitary to rounding: `max |(UᵀU − I)_ij| < 1e-8`.
fn is_unitary(u: &[f64], n: usize) -> bool {
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0_f64;
            for k in 0..n {
                acc += u[k * n + i] * u[k * n + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((acc - target).abs());
        }
    }
    worst < 1e-8
}

/// Test-only sabotage predicate: only the exact strings `1` and `true` enable
/// a leg, so a gate or profiling matrix that exports every flag as `0` cannot
/// perturb a green run.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Merge adjacent scan brackets that share an endpoint, but only when the
/// combined arc still shows a sign change.
///
/// Two brackets that meet at a noisy sample each own a sign change; if their
/// combined endpoints have the same sign, the pair holds an even number of
/// roots and merging yields an arc that [`split_bracket`] drops whenever
/// `bracket_levels == 0`, losing both roots. Keeping them separate preserves
/// each bracket's own sign change, so bisection locates each root; a bracket
/// whose "sign change" is only sample rounding has no interior flip and is
/// rejected by [`bisect_angle`], so no duplicate root is produced.
///
/// `ABRAS_SABOTAGE_MODAL_MERGE=1` restores the unconditional merge (test builds
/// only) and reds [`tests::adjacent_sign_changes_survive_with_zero_bracket_levels`];
/// any other value leaves it disabled.
fn merge_adjacent_brackets(brackets: &[(f64, f64, bool, bool)]) -> Vec<(f64, f64, bool, bool)> {
    #[cfg(test)]
    let merge_unconditionally =
        sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_MODAL_MERGE").ok().as_deref());
    #[cfg(not(test))]
    let merge_unconditionally = false;
    let mut merged = Vec::with_capacity(brackets.len());
    let mut i = 0;
    while i < brackets.len() {
        let adjacent = i + 1 < brackets.len() && brackets[i].1 == brackets[i + 1].0;
        let keeps_sign_change = adjacent && brackets[i].2 != brackets[i + 1].3;
        if adjacent && (merge_unconditionally || keeps_sign_change) {
            merged.push((
                brackets[i].0,
                brackets[i + 1].1,
                brackets[i].2,
                brackets[i + 1].3,
            ));
            i += 2;
        } else {
            merged.push(brackets[i]);
            i += 1;
        }
    }
    merged
}

/// Find every mode angle by counting sign changes of `g(θ)`.
///
/// Returns the bracketed modes; completeness is `len == Σ m`. A count equal to
/// the mode total certifies one mode per bracket, because `g` has exactly that
/// many zeros on the circle and every bracket holds an odd number of them.
fn find_modes(
    u: &[f64],
    m: &[usize],
    modes: usize,
    options: &ModalOptions,
    ws: &mut Workspace,
) -> Vec<Complex> {
    const OFFSETS: [f64; 4] = [0.5, 0.25, 0.75, 0.125];
    let points = options
        .samples_per_mode
        .max(2)
        .saturating_mul(modes)
        .max(64);
    let mut best: Vec<Complex> = Vec::new();
    for &offset in &OFFSETS {
        let dtheta = 2.0 * PI / points as f64;
        let mut fvals = Vec::with_capacity(points);
        for k in 0..points {
            let theta = (k as f64 + offset) * dtheta;
            fvals.push(line_value(u, m, modes, theta, ws));
        }
        // The line direction comes from the sample with the largest magnitude.
        let mut imax = 0usize;
        let mut best_mag = -1.0_f64;
        for (k, f) in fvals.iter().enumerate() {
            let mag = f.norm();
            if mag > best_mag {
                best_mag = mag;
                imax = k;
            }
        }
        if best_mag <= 0.0 {
            continue;
        }
        let rot = Complex::from_polar(1.0, -fvals[imax].arg());
        let g: Vec<f64> = fvals.iter().map(|f| f.mul(rot).re).collect();

        let mut brackets: Vec<(f64, f64, bool, bool)> = Vec::new();
        let mut open: Vec<(f64, f64, bool, bool)> = Vec::new();
        for k in 0..points {
            let k2 = (k + 1) % points;
            let a = (k as f64 + offset) * dtheta;
            let b = if k2 == 0 {
                (points as f64 + offset) * dtheta
            } else {
                (k2 as f64 + offset) * dtheta
            };
            let sa = g[k] >= 0.0;
            let sb = g[k2] >= 0.0;
            if sa != sb {
                brackets.push((a, b, sa, sb));
            } else {
                open.push((a, b, sa, sb));
            }
        }
        // Arc sharing a sign can still hide an even number of modes; bisect
        // every such arc until it splits or the level budget runs out.
        for _ in 0..options.max_levels {
            if brackets.len() == modes || open.is_empty() {
                break;
            }
            let mut next = Vec::with_capacity(open.len() * 2);
            for (a, b, sa, sb) in open {
                let mid = 0.5 * (a + b);
                let sm = line_value(u, m, modes, mid, ws).mul(rot).re >= 0.0;
                if sa != sm {
                    brackets.push((a, mid, sa, sm));
                } else {
                    next.push((a, mid, sa, sm));
                }
                if sm != sb {
                    brackets.push((mid, b, sm, sb));
                } else {
                    next.push((mid, b, sm, sb));
                }
            }
            open = next;
        }
        // A root that lands on a sample makes that sample's sign noise, which
        // can split one root into two adjacent brackets around the sample.
        let merged = merge_adjacent_brackets(&brackets);
        // An odd cluster of three or more modes shows as a single sign change.
        // Subdivide every bracket uniformly so the cluster separates.
        let mut leaves: Vec<(f64, f64, bool, bool)> = Vec::new();
        for (a, b, sa, sb) in merged {
            split_bracket(
                u,
                m,
                modes,
                rot,
                a,
                b,
                sa,
                sb,
                options.bracket_levels,
                ws,
                &mut leaves,
            );
        }
        let mut located: Vec<Complex> = Vec::with_capacity(leaves.len());
        for (a, b, _, _) in leaves {
            if let Some(theta) =
                bisect_angle(u, m, modes, rot, a, b, options.bisection_iterations, ws)
            {
                located.push(Complex::from_polar(1.0, theta));
            }
        }
        if located.len() > best.len() {
            best = located.clone();
        }
        if located.len() == modes {
            return located;
        }
    }
    best
}

/// Uniformly subdivide a bracket into `2^depth` arcs, keeping the arcs whose
/// endpoint signs differ. Both halves of every arc are visited so that a pair
/// of modes hidden inside a bracket cannot cancel its sign change.
#[allow(clippy::too_many_arguments)]
fn split_bracket(
    u: &[f64],
    m: &[usize],
    modes: usize,
    rot: Complex,
    a: f64,
    b: f64,
    sa: bool,
    sb: bool,
    depth: usize,
    ws: &mut Workspace,
    out: &mut Vec<(f64, f64, bool, bool)>,
) {
    if depth == 0 {
        if sa != sb {
            out.push((a, b, sa, sb));
        }
        return;
    }
    let mid = 0.5 * (a + b);
    let sm = line_value(u, m, modes, mid, ws).mul(rot).re >= 0.0;
    split_bracket(u, m, modes, rot, a, mid, sa, sm, depth - 1, ws, out);
    split_bracket(u, m, modes, rot, mid, b, sm, sb, depth - 1, ws, out);
}

/// Locate the single sign change of `g` inside `[lo, hi]`. Returns `None` if
/// the bracket's opposing endpoint signs are noise: then no interior sample
/// ever flips, which marks a spurious bracket, not a mode.
#[allow(clippy::too_many_arguments)]
fn bisect_angle(
    u: &[f64],
    m: &[usize],
    modes: usize,
    rot: Complex,
    mut lo: f64,
    mut hi: f64,
    iterations: usize,
    ws: &mut Workspace,
) -> Option<f64> {
    let g = |theta: f64, ws: &mut Workspace| line_value(u, m, modes, theta, ws).mul(rot).re >= 0.0;
    let slo = g(lo, ws);
    let mut moved = false;
    for _ in 0..iterations {
        let mid = 0.5 * (lo + hi);
        if g(mid, ws) == slo {
            lo = mid;
        } else {
            hi = mid;
            moved = true;
        }
    }
    if moved { Some(0.5 * (lo + hi)) } else { None }
}

/// Adjugate of a row-major `n × n` matrix by cofactor expansion.
fn adjugate(a: &[Complex], n: usize, out: &mut [Complex], minor: &mut [Complex]) {
    if n == 1 {
        out[0] = Complex::new(1.0, 0.0);
        return;
    }
    for i in 0..n {
        for j in 0..n {
            let mut k = 0;
            for r in 0..n {
                if r == i {
                    continue;
                }
                for c in 0..n {
                    if c == j {
                        continue;
                    }
                    minor[k] = a[r * n + c];
                    k += 1;
                }
            }
            let det = lu_det(minor, n - 1);
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            out[j * n + i] = det.scale(sign);
        }
    }
}

/// Residues `ρ_i` for the supplied roots.
fn residues(
    u: &[f64],
    m: &[usize],
    b: &[f64],
    c: &[f64],
    gamma: f64,
    roots: &[Complex],
    ws: &mut Workspace,
) -> Vec<Complex> {
    let n = ws.n;
    // U Γ, column j scaled by γ^{m_j}.
    let mut ug = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            ug[i * n + j] = u[i * n + j] * gamma.powi(m[j] as i32);
        }
    }
    let mut out = Vec::with_capacity(roots.len());
    for &w in roots {
        let lambda = w.scale(gamma);
        let x = Complex::new(1.0, 0.0).div(lambda); // 1/λ = x
        // A = I − diag(x^m) U Γ,  d = diag(x^m) b.
        for i in 0..n {
            ws.d[i] = cpow(x, m[i]);
            for j in 0..n {
                let mut a = ws.d[i].scale(-ug[i * n + j]);
                if i == j {
                    a = a.add(Complex::new(1.0, 0.0));
                }
                ws.a[i * n + j] = a;
            }
        }
        adjugate(&ws.a, n, &mut ws.adj, &mut ws.minor);
        // R = cᵀ adj(A) d.
        let mut r = Complex::default();
        for p in 0..n {
            let mut row = Complex::default();
            for q in 0..n {
                row = row.add(ws.adj[p * n + q].mul(ws.d[q].scale(b[q])));
            }
            r = r.add(row.scale(c[p]));
        }
        // A_w = I − diag(w^{−m}) U,  A_w′ = diag(m w^{−m−1}) U.
        for i in 0..n {
            let wm = cpow(w, m[i]);
            ws.d[i] = Complex::new(1.0, 0.0).div(wm);
            ws.dp[i] = ws.d[i].div(w).scale(m[i] as f64);
        }
        for i in 0..n {
            for j in 0..n {
                let mut a = ws.d[i].scale(-u[i * n + j]);
                if i == j {
                    a = a.add(Complex::new(1.0, 0.0));
                }
                ws.a[i * n + j] = a;
                ws.ap[i * n + j] = ws.dp[i].scale(u[i * n + j]);
            }
        }
        adjugate(&ws.a, n, &mut ws.adj, &mut ws.minor);
        // tr(adj(A_w) A_w′) = Σ_p Σ_q adj[p,q] A_w′[q,p].
        let mut fp = Complex::default();
        for p in 0..n {
            for q in 0..n {
                fp = fp.add(ws.adj[p * n + q].mul(ws.ap[q * n + p]));
            }
        }
        let denom = w.mul(fp);
        out.push(r.div(denom));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room::fdn::linalg::{expm_skew, skew_from_upper};

    fn random_unitary(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = crate::room::Pcg64::new(seed, 0);
        let mut w = vec![0.0; n * n];
        for i in 0..n {
            for j in i + 1..n {
                w[i * n + j] = 2.0 * rng.next_f64() - 1.0;
            }
        }
        let skew = skew_from_upper(&w, n);
        expm_skew(&skew, n)
    }

    fn direct_transfer(
        delays: &[usize],
        u: &[f64],
        b: &[f64],
        c: &[f64],
        gamma: f64,
        z: Complex,
    ) -> Complex {
        let n = delays.len();
        let mut a = vec![Complex::default(); n * n];
        for i in 0..n {
            for j in 0..n {
                // diag(z^m) − U Γ, row-major.
                let mut v = Complex::default();
                if i == j {
                    v = cpow(z, delays[i]);
                }
                v = v.sub(Complex::new(
                    u[i * n + j] * gamma.powi(delays[j] as i32),
                    0.0,
                ));
                a[i * n + j] = v;
            }
        }
        let mut rhs: Vec<Complex> = b.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut piv = vec![0usize; n];
        assert!(lu_factor(&mut a, n, &mut piv));
        lu_solve(&a, n, &piv, &mut rhs);
        let mut y = Complex::default();
        for i in 0..n {
            y = y.add(rhs[i].scale(c[i]));
        }
        y
    }

    /// A single delay line has `M` equally excited modes: `|ρ_i| = 1/(M γ^M)`.
    #[test]
    fn single_delay_line_is_flat() {
        let delays = [7usize];
        let u = [1.0];
        let b = [1.0];
        let c = [1.0];
        let gamma = 0.99;
        let dec =
            modal_decomposition(&delays, &u, &b, &c, gamma, &ModalOptions::default()).unwrap();
        assert!(dec.is_complete());
        let stats = dec.excitation_stats();
        assert!(stats.std_db.abs() < 1e-9, "std={}", stats.std_db);
        let expected = 1.0 / (7.0 * gamma.powi(7));
        for r in dec.residues() {
            assert!((r.norm() - expected).abs() < 1e-9 * expected);
        }
    }

    /// Two adjacent sign-change brackets that meet at a sample between two
    /// roots must stay separate. Unconditional merging turns them into one
    /// same-sign arc, and `split_bracket` with `bracket_levels = 0` keeps only
    /// sign-changing arcs, so both roots would be lost.
    /// `ABRAS_SABOTAGE_MODAL_MERGE=1` restores the unconditional merge and
    /// reds this test.
    #[test]
    fn adjacent_sign_changes_survive_with_zero_bracket_levels() {
        // One root per arc; the sample at 1.0 has a sign that differs from
        // both neighbours.
        let brackets = [(0.0, 1.0, true, false), (1.0, 2.0, false, true)];
        let merged = merge_adjacent_brackets(&brackets);
        assert_eq!(
            merged,
            vec![(0.0, 1.0, true, false), (1.0, 2.0, false, true)],
            "an even pair of roots must stay in two sign-changing brackets"
        );
        // At bracket_levels = 0 each separate sign-changing arc survives, so
        // bisection can locate both roots; the merged (0, 2, true, true) arc
        // yields no leaf at all.
        let mut ws = Workspace::new(2);
        let mut leaves = Vec::new();
        for &(a, b, sa, sb) in &merged {
            split_bracket(
                &[0.0; 4],
                &[1, 1],
                2,
                Complex::ONE,
                a,
                b,
                sa,
                sb,
                0,
                &mut ws,
                &mut leaves,
            );
        }
        assert_eq!(leaves.len(), 2, "both roots keep a bracket at depth 0");
    }

    /// The modal sum must reproduce the rational transfer function.
    #[test]
    fn residues_reconstruct_the_transfer_function() {
        let delays = [7usize, 11, 13];
        let u = random_unitary(3, 0x5EED);
        let b = [0.7, -1.3, 0.4];
        let c = [1.1, 0.2, -0.6];
        let gamma = 0.997;
        let dec =
            modal_decomposition(&delays, &u, &b, &c, gamma, &ModalOptions::default()).unwrap();
        assert!(
            dec.is_complete(),
            "{}/{}",
            dec.poles().len(),
            dec.expected_modes()
        );
        for k in 0..8 {
            let theta = 0.37 + 0.7 * k as f64;
            let z = Complex::from_polar(1.0005, theta);
            let direct = direct_transfer(&delays, &u, &b, &c, gamma, z);
            let modal = dec.transfer(z);
            let err = direct.sub(modal).norm();
            assert!(err < 1e-9, "θ={theta} err={err}");
        }
    }

    /// Scaling b and c by a common factor leaves the distribution unchanged.
    #[test]
    fn excitation_distribution_is_scale_invariant() {
        let delays = [13usize, 17, 19, 23];
        let u = random_unitary(4, 11);
        let b = [0.3, 1.2, -0.8, 0.5];
        let c = [-0.4, 0.9, 0.1, 1.3];
        let gamma = 0.995;
        let opts = ModalOptions::default();
        let base = modal_decomposition(&delays, &u, &b, &c, gamma, &opts).unwrap();
        let scaled = modal_decomposition(
            &delays,
            &u,
            &b.iter().map(|v| v * 5.0).collect::<Vec<_>>(),
            &c.iter().map(|v| v * 0.2).collect::<Vec<_>>(),
            gamma,
            &opts,
        )
        .unwrap();
        let a = base.excitation_stats().std_db;
        let d = scaled.excitation_stats().std_db;
        assert!((a - d).abs() < 1e-9, "std {a} vs {d}");
    }

    /// Paper configuration: the mean initialization statistic over several
    /// random draws lies in the published range. Single draws vary widely, so
    /// this checks the mean with a generous band; the exact 100-run
    /// reproduction is `paper_table3_initialization_over_the_authors_sets`.
    #[test]
    fn paper_initialization_statistic_is_in_range() {
        let delays = [1499usize, 1889, 2381, 2999];
        let gamma = 0.9999;
        let opts = ModalOptions::default();
        let mut values = Vec::new();
        for seed in 0..4u64 {
            let u = random_unitary(4, 0xC0FFEE + seed);
            let dec = modal_decomposition(&delays, &u, &[1.0; 4], &[1.0; 4], gamma, &opts).unwrap();
            values.push(dec.excitation_stats().std_db);
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        assert!(
            (4.0..10.5).contains(&mean),
            "mean={mean:.3} values={values:?}"
        );
    }

    /// In-repo copy of the authors' packed initialization sets, documented in
    /// `tests/fixtures/modal_init_n4.md`.
    const MODAL_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/modal_init_n4.bin"
    );
    const MODAL_FIXTURE_SHA256: &str =
        "ac3986642ebc4c577b56c4d452f7647b8d432129456d0bb0aab4a169e9442c50";

    /// The in-repo fixture, or `ABRAS_MODAL_FIXTURE_ROOT/modal_init_n4.bin`
    /// when the variable is set.
    fn modal_fixture_path() -> std::path::PathBuf {
        match std::env::var_os("ABRAS_MODAL_FIXTURE_ROOT") {
            Some(root) => std::path::PathBuf::from(root).join("modal_init_n4.bin"),
            None => std::path::PathBuf::from(MODAL_FIXTURE),
        }
    }

    /// Read and validate the ABMF fixture. A missing or malformed file is a
    /// panic, not a skip: a green run without the artifact would be a false
    /// green.
    fn read_modal_fixture() -> (Vec<u8>, usize, usize, Vec<usize>, f64) {
        let path = modal_fixture_path();
        let bytes = std::fs::read(&path).unwrap_or_else(|e| {
            panic!(
                "modal fixture {} is unreadable ({e}); it ships in the crate \
                 and ABRAS_MODAL_FIXTURE_ROOT overrides it",
                path.display()
            )
        });
        assert!(bytes.len() >= 20, "fixture {} is too short", path.display());
        assert_eq!(&bytes[..4], b"ABMF", "fixture magic");
        let read_u32 = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let read_f64 = |at: usize| f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let version = read_u32(4);
        let count = read_u32(8) as usize;
        let n = read_u32(12) as usize;
        assert_eq!(version, 1, "fixture version");
        let set_bytes = n * n * 8 + n * 8 + n * 8;
        let tail = 16 + count * set_bytes;
        assert!(
            bytes.len() >= tail + n * 4 + 8,
            "fixture {} is {} bytes, header needs {}",
            path.display(),
            bytes.len(),
            tail + n * 4 + 8
        );
        let delays: Vec<usize> = (0..n).map(|k| read_u32(tail + 4 * k) as usize).collect();
        let gamma = read_f64(tail + 4 * n);
        (bytes, count, n, delays, gamma)
    }

    /// The in-repo fixture is the artifact of record: exact size and hash,
    /// and the header the packer guarantees (100 sets, n = 4, the DAFx delay
    /// set, gamma). Runs without `--ignored`; fails rather than skips when the
    /// file is absent, which is what made the old env-only lookup a false
    /// green.
    #[test]
    fn modal_init_fixture_header_matches_the_authors_sets() {
        let (bytes, count, n, delays, gamma) = read_modal_fixture();
        assert_eq!(bytes.len(), 19_240, "fixture size");
        let mut sha = crate::pcm::Sha256::new();
        sha.update(&bytes);
        assert_eq!(sha.finish_hex(), MODAL_FIXTURE_SHA256, "fixture sha256");
        assert_eq!(count, 100, "set count");
        assert_eq!(n, 4, "delay lines");
        assert_eq!(delays, [1499, 1889, 2381, 2999], "delays");
        assert!((gamma - 0.9999).abs() < 1e-12, "gamma {gamma}");
    }

    /// Table 3 of the EURASIP paper over the authors' 100 shipped
    /// initialization sets (`parameters_init.mat`): the mean per-set modal
    /// excitation standard deviation is 7.7 dB before optimization.
    ///
    /// Reads the in-repo `modal_init_n4.bin` (or the
    /// `ABRAS_MODAL_FIXTURE_ROOT` override) and fails if it is absent. Run in
    /// release — one hundred 8768-mode decompositions.
    #[test]
    #[ignore = "100 modal decompositions; run in release"]
    fn paper_table3_initialization_over_the_authors_sets() {
        let (bytes, count, n, delays, gamma) = read_modal_fixture();
        let set_bytes = n * n * 8 + n * 8 + n * 8;
        let read_f64 = |at: usize| f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let opts = ModalOptions::default();
        let mut values = Vec::with_capacity(count);
        for set in 0..count {
            let base = 16 + set * set_bytes;
            let w: Vec<f64> = (0..n * n).map(|k| read_f64(base + 8 * k)).collect();
            let b: Vec<f64> = (0..n).map(|k| read_f64(base + 8 * n * n + 8 * k)).collect();
            let c: Vec<f64> = (0..n)
                .map(|k| read_f64(base + 8 * n * n + 8 * n + 8 * k))
                .collect();
            let u = expm_skew(&skew_from_upper(&w, n), n);
            let dec = modal_decomposition(&delays, &u, &b, &c, gamma, &opts).unwrap();
            assert!(
                dec.is_complete(),
                "set {set}: {}/{}",
                dec.poles().len(),
                dec.expected_modes()
            );
            let std_db = dec.excitation_stats().std_db;
            if std_db.is_finite() {
                values.push(std_db);
            }
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        println!(
            "mean over {} of {count} sets: {mean:.3} dB (published 7.7 dB)",
            values.len()
        );
        assert!((mean - 7.7).abs() < 0.3, "mean {mean:.3} dB vs 7.7 dB");
    }

    /// Table 3 of the EURASIP paper: 20 epochs of DiffFDN-O reduce the modal
    /// excitation standard deviation from 7.7 dB to 4.6 dB for N = 4.
    /// Long: run in release with `--ignored --nocapture`.
    #[test]
    #[ignore = "20-epoch DiffFDN training; run with --release --ignored --nocapture"]
    fn paper_table3_training_reduces_the_modal_excitation_std() {
        use super::super::diff::{DiffFdn, DiffFdnConfig, DiffFdnLoss};
        let cfg = DiffFdnConfig::paper_jasmp(4, DiffFdnLoss::Eurasip2025, 1).unwrap();
        let mut net = DiffFdn::new(cfg.clone()).unwrap();
        let opts = ModalOptions::default();
        let analyze = |net: &DiffFdn| {
            let dec = modal_decomposition(
                &cfg.delays,
                &net.unitary_matrix(),
                &net.params().b,
                &net.params().c,
                cfg.gamma,
                &opts,
            )
            .unwrap();
            assert!(
                dec.is_complete(),
                "{}/{}",
                dec.poles().len(),
                dec.expected_modes()
            );
            dec.excitation_stats().std_db
        };
        let before = analyze(&net);
        for epoch in 0..cfg.max_epochs {
            net.train_epoch(epoch).unwrap();
        }
        let after = analyze(&net);
        println!(
            "modal excitation std: init {before:.3} dB, optimized {after:.3} dB (paper 7.7 -> 4.6 dB)"
        );
        assert!(
            after < before * 0.8,
            "reduction {before:.3} -> {after:.3} dB is below 20%"
        );
        assert!(
            (3.5..6.0).contains(&after),
            "optimized std {after:.3} dB outside the published range"
        );
    }
    #[test]
    #[ignore = "diagnostic: root coverage vs scan density; run with --release --ignored --exact"]
    fn probe_root_coverage_by_density() {
        use super::super::diff::{DiffFdn, DiffFdnConfig, DiffFdnLoss};
        let cfg = DiffFdnConfig::paper_jasmp(4, DiffFdnLoss::Eurasip2025, 1).unwrap();
        let net = DiffFdn::new(cfg.clone()).unwrap();
        let u = net.unitary_matrix();
        for samples_per_mode in [2usize, 4, 8, 16] {
            let opts = ModalOptions {
                samples_per_mode,
                ..ModalOptions::default()
            };
            let t = std::time::Instant::now();
            let dec = modal_decomposition(
                &cfg.delays,
                &u,
                &net.params().b,
                &net.params().c,
                cfg.gamma,
                &opts,
            )
            .unwrap();
            println!(
                "{samples_per_mode} samples/mode: {}/{} roots, {:?}, std {:.3} dB",
                dec.poles().len(),
                dec.expected_modes(),
                t.elapsed(),
                dec.excitation_stats().std_db
            );
        }
    }

    #[test]
    fn invalid_configurations_are_rejected() {
        let opts = ModalOptions::default();
        assert_eq!(
            modal_decomposition(&[], &[], &[], &[], 0.999, &opts),
            Err(ModalError::InvalidConfig)
        );
        assert_eq!(
            modal_decomposition(&[3, 5], &[1.0; 3], &[1.0; 2], &[1.0; 2], 0.999, &opts),
            Err(ModalError::InvalidConfig)
        );
        assert_eq!(
            modal_decomposition(&[3, 5], &[1.0; 4], &[1.0; 2], &[1.0; 2], 1.5, &opts),
            Err(ModalError::InvalidConfig)
        );
        assert_eq!(
            modal_decomposition(&[0, 5], &[1.0; 4], &[1.0; 2], &[1.0; 2], 0.999, &opts),
            Err(ModalError::InvalidConfig)
        );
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

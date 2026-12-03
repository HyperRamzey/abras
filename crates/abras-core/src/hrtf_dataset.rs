//! Measured-HRTF dataset model with a deterministic principal-component basis.
//!
//! ## What this is
//!
//! [`HrtfDataset`] holds measured head-related impulse responses (HRIRs) on a fixed
//! direction grid, one pair of ears per subject, and derives a low-dimensional
//! personalization basis from them. The A/B personalization loop in [`crate::cochlea`]
//! renders its stimuli from this model: a candidate listener is a real subject of the
//! dataset, and the trial audio is that subject's HRIR reconstructed from the retained
//! principal components.
//!
//! Primary sources (the HUTUBS measured subset this module can load is read from
//! `~/.cache/abras-papers/validation/hutubs`; see [`HutubsSubset`]):
//!
//! * Brinkmann, Dinakaran, Pelzer, Grosche, Voss & Weinzierl (2019), *A Cross-validated
//!   database of measured and simulated HRTFs including 3D head meshes and anthropometric
//!   features*, JAES 67(9), plus the HUTUBS documentation (May 2019). HUTUBS has 96
//!   subjects; the measured set has 440 source positions stored as AES69 SOFA files.
//! * Engel, Daugintis, Vicente, Hogg, Pauwels, Tournier & Picinali (2023), *The SONICOM
//!   HRTF Dataset*, JAES 71(5): 120 subjects, 793 directions, HRIRs truncated to 5 ms,
//!   released as SOFA at 44.1, 48 and 96 kHz. The 2025 extended release uses the same
//!   793-position grid.
//! * Armstrong, Thresh, Murphy & Kearney (2018), *A Perceptual Evaluation of Individual
//!   and Non-Individual HRTFs: A Case Study of the SADIE II Database*, Applied Sciences
//!   8(11):2029. SADIE II was measured at 96 kHz and trimmed to 512 samples (256 at
//!   48/44.1 kHz).
//! * SOFA `SimpleFreeFieldHRIR` convention documentation (sofaconventions.org) for the
//!   `Data.Delay` semantics used by [`MeasuredSubject::from_sofa`].
//!
//! None of those layout conventions are hardcoded. The caller supplies the grid, sample
//! rate, per-subject HRIRs and tap count. The datasets disagree on all of them: SONICOM
//! stores integer azimuth 0..355 and elevation -45..90 in `SourcePosition`, SADIE II uses
//! its own latitude-longitude layouts, and HUTUBS ships AES69 files. [`Direction`] is
//! therefore an opaque label in the source dataset's own convention; this module never
//! converts it and never assumes a front axis.
//!
//! ## Ears
//!
//! These databases measure each ear independently, so the default is
//! [`EarSymmetry::Independent`]: one mean and one PCA basis per ear. A source that
//! explicitly defines the right ear as the mirror of the left can request
//! [`EarSymmetry::Mirrored`], which fits a single basis over both ears and shares it.
//!
//! ## Basis construction
//!
//! Each subject is a row of a `N x F` matrix per ear (`F = n_positions * n_taps`,
//! position-major). The basis is the eigen-decomposition of the sample covariance in
//! subject space (`N x N`, not `F x F`), which is what makes 100..300 subjects with
//! tens of thousands of features tractable. Components are returned in descending
//! eigenvalue order with a deterministic sign (the largest-magnitude loading is made
//! positive). Orientation inside a degenerate eigenvalue subspace is arbitrary but
//! reproducible for a fixed input order; tests use distinct eigenvalues.
//!
//! ## Determinism
//!
//! No RNG, clock, thread pool or filesystem is used. Every loop runs in input order and
//! the Jacobi eigensolver uses a fixed sweep order and tolerance, so the same input
//! produces bit-identical output.
//!
//! ## Cost
//!
//! Building the Gram matrix is `O(N^2 F)` and the Jacobi decomposition is `O(N^3)` per
//! sweep. That is fine for the 20..100 subject subsets an interactive personalizer uses;
//! loading all 300 subjects of the extended SONICOM release at the 793-position grid is
//! possible but should be treated as an offline step.

use crate::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};
use std::fmt;
use std::path::{Path, PathBuf};

/// Relative eigenvalue floor below which a component is treated as numerical noise.
const EIGENVALUE_FLOOR_RATIO: f64 = 1e-10;

/// A principal-component basis fitted to one ear's HRIR feature vectors.
///
/// Feature layout is position-major: feature `p * n_taps + t` is tap `t` of position `p`.
#[derive(Debug, Clone, PartialEq)]
pub struct PcaBasis {
    mean: Vec<f64>,
    components: Vec<Vec<f64>>,
    eigenvalues: Vec<f64>,
    total_variance: f64,
    n_samples: usize,
}

impl PcaBasis {
    /// Per-feature mean removed before the decomposition.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Orthonormal principal directions, highest variance first.
    pub fn components(&self) -> &[Vec<f64>] {
        &self.components
    }

    /// Sample variance carried by each retained component.
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    pub fn n_components(&self) -> usize {
        self.components.len()
    }

    pub fn n_features(&self) -> usize {
        self.mean.len()
    }

    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Fraction of total feature variance carried by the retained components.
    pub fn explained_variance_ratio(&self) -> f64 {
        if self.total_variance <= 0.0 {
            return 0.0;
        }
        (self.eigenvalues.iter().sum::<f64>() / self.total_variance).clamp(0.0, 1.0)
    }

    /// Standard deviation of the projection scores of component `j`.
    pub fn component_std(&self, j: usize) -> f64 {
        self.eigenvalues
            .get(j)
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
            .sqrt()
    }

    /// Project a feature vector onto the retained components (mean removed first).
    pub fn project(&self, features: &[f64]) -> Result<Vec<f64>, HrtfError> {
        if features.len() != self.mean.len() {
            return Err(HrtfError::FeatureLength {
                expected: self.mean.len(),
                got: features.len(),
            });
        }
        Ok(self
            .components
            .iter()
            .map(|u| {
                u.iter()
                    .zip(features.iter().zip(self.mean.iter()))
                    .map(|(uj, (x, mu))| uj * (x - mu))
                    .sum()
            })
            .collect())
    }

    /// Reconstruct a full feature vector from coefficients.
    pub fn reconstruct(&self, coefficients: &[f64]) -> Result<Vec<f64>, HrtfError> {
        self.reconstruct_range(coefficients, 0, self.mean.len())
    }

    /// Reconstruct a contiguous feature range, without building the whole vector.
    pub fn reconstruct_range(
        &self,
        coefficients: &[f64],
        start: usize,
        len: usize,
    ) -> Result<Vec<f64>, HrtfError> {
        if coefficients.len() != self.components.len() {
            return Err(HrtfError::CoefficientLength {
                expected: self.components.len(),
                got: coefficients.len(),
            });
        }
        let end = start.checked_add(len).ok_or(HrtfError::RangeOutOfBounds {
            start,
            end: usize::MAX,
            len: self.mean.len(),
        })?;
        if end > self.mean.len() {
            return Err(HrtfError::RangeOutOfBounds {
                start,
                end,
                len: self.mean.len(),
            });
        }
        let mut out = self.mean[start..end].to_vec();
        for (c, u) in coefficients.iter().zip(self.components.iter()) {
            if *c == 0.0 {
                continue;
            }
            for (dst, uj) in out.iter_mut().zip(&u[start..end]) {
                *dst += c * uj;
            }
        }
        Ok(out)
    }

    fn truncate(&mut self, k: usize) {
        self.components.truncate(k);
        self.eigenvalues.truncate(k);
    }
}

/// Which ear a per-ear model or HRIR belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ear {
    Left,
    Right,
}

impl fmt::Display for Ear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ear::Left => f.write_str("left"),
            Ear::Right => f.write_str("right"),
        }
    }
}

/// Whether the two ears are measured independently or defined as a mirror pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarSymmetry {
    /// Separate mean and PCA basis per ear (HUTUBS, SONICOM, SADIE II).
    Independent,
    /// The source defines the right ear as the mirror of the left; one shared basis.
    Mirrored,
}

/// A source direction, in degrees, in the source dataset's own coordinate convention.
///
/// This module treats it as an opaque label. It is carried for display and for callers
/// that choose a trial direction; no geometric transform is applied to it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Direction {
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
}

impl Direction {
    pub const fn new(azimuth_deg: f64, elevation_deg: f64) -> Self {
        Self {
            azimuth_deg,
            elevation_deg,
        }
    }
}

/// One ear's measured or reconstructed HRIR rows: `[position][tap]`.
pub type HrirSet = Vec<Vec<f64>>;

/// Both ears of one subject: `(left, right)`.
pub type DualHrirSet = (HrirSet, HrirSet);

/// Per-subject projection onto a [`HrtfDataset`] basis, one coefficient vector per ear.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectCoefficients {
    pub left: Vec<f64>,
    pub right: Vec<f64>,
}

impl SubjectCoefficients {
    pub fn n_components(&self) -> usize {
        self.left.len()
    }
}

/// Result of nearest-neighbour selection in coefficient space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubjectMatch {
    pub subject: usize,
    pub distance: f64,
}

/// A rendered binaural buffer (`left`/`right` are the same length).
#[derive(Debug, Clone, PartialEq)]
pub struct StereoBuffer {
    pub left: Vec<f64>,
    pub right: Vec<f64>,
}

/// One subject's measured HRIR set, as accepted by [`build_from_measured`].
///
/// `left_hrirs[p][t]` is tap `t` at position `p`; the right vector must have the same
/// shape. This is the adapter seam for SOFA and other containers:
/// [`MeasuredSubject::from_sofa`] converts one AES69 `SimpleFreeFieldHRIR` record.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredSubject {
    pub id: String,
    pub positions: Vec<Direction>,
    pub sample_rate: u32,
    pub left_hrirs: Vec<Vec<f64>>,
    pub right_hrirs: Vec<Vec<f64>>,
}

/// Errors from dataset construction, projection and rendering.
#[derive(Debug, thiserror::Error)]
pub enum HrtfError {
    #[error("an HRTF dataset needs at least two subjects, got {0}")]
    TooFewSubjects(usize),
    #[error("component count must be at least one")]
    ZeroComponents,
    #[error("HRIR feature vectors must not be empty")]
    EmptyFeatures,
    #[error("subject {subject} has no positions")]
    NoPositions { subject: usize },
    #[error("subject {subject} provides {got} {ear} positions, expected {expected}")]
    PositionCount {
        subject: usize,
        ear: Ear,
        expected: usize,
        got: usize,
    },
    #[error("subject {subject} uses sample rate {got} Hz, expected {expected} Hz")]
    SampleRate {
        subject: usize,
        expected: u32,
        got: u32,
    },
    #[error("subject {subject} has {got} taps per position, expected {expected}")]
    TapCount {
        subject: usize,
        expected: usize,
        got: usize,
    },
    #[error("subject {subject} contains a non-finite HRIR sample")]
    NonFinite { subject: usize },
    #[error("subject {subject} uses a different direction grid than earlier subjects")]
    DirectionGridMismatch { subject: usize },
    #[error("subject {subject} has a non-finite direction label")]
    NonFiniteDirection { subject: usize },
    #[error(
        "query {ear} HRIRs have shape {positions} positions x {taps} taps, \
         expected {expected_positions} x {expected_taps}"
    )]
    QueryShape {
        ear: Ear,
        positions: usize,
        taps: usize,
        expected_positions: usize,
        expected_taps: usize,
    },
    #[error("query {ear} HRIRs contain a non-finite sample")]
    NonFiniteQuery { ear: Ear },
    #[error("{ear} coefficients contain a non-finite value")]
    NonFiniteCoefficients { ear: Ear },
    #[error("expected {expected} features, got {got}")]
    FeatureLength { expected: usize, got: usize },
    #[error("expected {expected} coefficients, got {got}")]
    CoefficientLength { expected: usize, got: usize },
    #[error("feature range {start}..{end} is out of bounds for {len} features")]
    RangeOutOfBounds {
        start: usize,
        end: usize,
        len: usize,
    },
    #[error("position index {index} is out of range for {len} positions")]
    PositionOutOfRange { index: usize, len: usize },
    #[error("subject index {index} is out of range for {len} subjects")]
    SubjectOutOfRange { index: usize, len: usize },
    #[error("no principal component carries variance above the numerical floor")]
    Degenerate,
    #[error("SOFA receiver index {index} is out of range for {len} receivers")]
    ReceiverOutOfRange { index: usize, len: usize },
    #[error(
        "SOFA left and right receiver are both row {index}; two different receiver rows \
         are required for a binaural pair"
    )]
    SameReceiver { index: usize },
    #[error("SOFA file needs at least two receivers, got {0}")]
    TooFewReceivers(usize),
    #[error("SOFA sampling rate {0} Hz cannot be represented as a positive integer")]
    UnsupportedSampleRate(f64),
    #[error("SOFA source position {index} is not finite")]
    NonFinitePosition { index: usize },
    #[error(
        "SOFA source position {index} is the origin (zero-length cartesian vector); \
         a direction cannot be derived from it"
    )]
    OriginDirection { index: usize },
    #[error("invalid SOFA record: {0}")]
    Sofa(String),
    #[error("failed to read {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "no *_HRIRs_measured_uncompressed.sofa files under {path}; the HUTUBS subset is \
         missing or the directory is wrong"
    )]
    NoSofaFiles { path: String },
    #[error("subject {subject} has an empty id")]
    EmptySubjectId { subject: usize },
    #[error("subject {subject} repeats the id {id:?}; subject ids must be unique")]
    DuplicateSubjectId { subject: usize, id: String },
}

// ============================================================================
// Fitting
// ============================================================================

/// Fit `n_components` principal components to `samples` (one row per subject) and return
/// the basis together with each sample's projection scores.
fn fit_pca(
    samples: &[&[f64]],
    n_components: usize,
) -> Result<(PcaBasis, Vec<Vec<f64>>), HrtfError> {
    if samples.len() < 2 {
        return Err(HrtfError::TooFewSubjects(samples.len()));
    }
    if n_components == 0 {
        return Err(HrtfError::ZeroComponents);
    }
    let n = samples.len();
    let f = samples[0].len();
    if f == 0 {
        return Err(HrtfError::EmptyFeatures);
    }
    for (i, sample) in samples.iter().enumerate() {
        if sample.len() != f {
            return Err(HrtfError::FeatureLength {
                expected: f,
                got: sample.len(),
            });
        }
        if sample.iter().any(|x| !x.is_finite()) {
            return Err(HrtfError::NonFinite { subject: i });
        }
    }

    let inv_n = 1.0 / n as f64;
    let mut mean = vec![0.0_f64; f];
    for sample in samples {
        for (m, x) in mean.iter_mut().zip(sample.iter()) {
            *m += x;
        }
    }
    for m in &mut mean {
        *m *= inv_n;
    }

    // Sample covariance in subject space: G[i][j] = cov(x_i, x_j). Computing it here,
    // rather than an F x F feature covariance, keeps the decomposition at N x N.
    let inv_nm1 = 1.0 / (n as f64 - 1.0);
    let mut gram = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let mut acc = 0.0_f64;
            for ((&a, &b), &mu) in samples[i].iter().zip(samples[j].iter()).zip(mean.iter()) {
                acc += (a - mu) * (b - mu);
            }
            let g = acc * inv_nm1;
            gram[i][j] = g;
            gram[j][i] = g;
        }
    }
    let total_variance: f64 = (0..n).map(|i| gram[i][i]).sum();
    if !total_variance.is_finite() || total_variance <= 0.0 {
        return Err(HrtfError::Degenerate);
    }

    let (eigenvalues_raw, eigenvectors) = symmetric_eigen_jacobi(gram);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        eigenvalues_raw[j]
            .total_cmp(&eigenvalues_raw[i])
            .then(i.cmp(&j))
    });
    let max_lambda = eigenvalues_raw[order[0]];
    if !max_lambda.is_finite() || max_lambda <= 0.0 {
        return Err(HrtfError::Degenerate);
    }
    let floor = max_lambda * EIGENVALUE_FLOOR_RATIO;
    let want = n_components.min(n - 1).min(f);

    let mut components = Vec::with_capacity(want);
    let mut eigenvalues = Vec::with_capacity(want);
    let mut scores: Vec<Vec<f64>> = vec![Vec::with_capacity(want); n];
    let scale = (n as f64 - 1.0).sqrt();

    for &idx in &order {
        let lambda = eigenvalues_raw[idx];
        if components.len() >= want || !lambda.is_finite() || lambda <= floor {
            break;
        }
        let mut v = eigenvectors[idx].clone();
        let norm = (n as f64 - 1.0) * lambda;
        if !norm.is_finite() || norm <= 0.0 {
            continue;
        }
        let inv_norm = 1.0 / norm.sqrt();
        let mut u = vec![0.0_f64; f];
        for (i, &vi) in v.iter().enumerate() {
            if vi == 0.0 {
                continue;
            }
            for ((acc, &x), &mu) in u.iter_mut().zip(samples[i].iter()).zip(mean.iter()) {
                *acc += (x - mu) * vi;
            }
        }
        for x in &mut u {
            *x *= inv_norm;
        }
        // Deterministic sign: the largest-magnitude loading is positive. Flip the
        // eigenvector with the component so the scores stay consistent with it.
        let (mut pivot, mut pivot_abs) = (0usize, 0.0_f64);
        for (k, &x) in u.iter().enumerate() {
            if x.abs() > pivot_abs {
                pivot = k;
                pivot_abs = x.abs();
            }
        }
        if u[pivot] < 0.0 {
            for x in &mut u {
                *x = -*x;
            }
            for x in &mut v {
                *x = -*x;
            }
        }
        let amplitude = scale * lambda.sqrt();
        for (i, score) in scores.iter_mut().enumerate() {
            score.push(amplitude * v[i]);
        }
        components.push(u);
        eigenvalues.push(lambda);
    }

    if components.is_empty() {
        return Err(HrtfError::Degenerate);
    }
    let basis = PcaBasis {
        mean,
        components,
        eigenvalues,
        total_variance,
        n_samples: n,
    };
    Ok((basis, scores))
}

/// Cyclic Jacobi eigen-decomposition of a real symmetric matrix.
///
/// Returns `(eigenvalues, eigenvectors)` where `eigenvectors[q]` is the eigenvector for
/// `eigenvalues[q]` (the eigenvectors are columns of the accumulated rotation). The
/// sweep order and tolerance are fixed, so the result is deterministic.
#[allow(clippy::needless_range_loop)]
fn symmetric_eigen_jacobi(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v = vec![vec![0.0_f64; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if n > 1 {
        let frobenius = a
            .iter()
            .flat_map(|row| row.iter())
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        let tolerance = 1e-14 * frobenius.max(f64::MIN_POSITIVE);
        for _sweep in 0..64 {
            let mut off_diagonal = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    off_diagonal += a[p][q] * a[p][q];
                }
            }
            if off_diagonal.sqrt() <= tolerance {
                break;
            }
            for p in 0..(n - 1) {
                for q in (p + 1)..n {
                    let apq = a[p][q];
                    if apq == 0.0 || apq.abs() <= 1e-300 {
                        continue;
                    }
                    let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                    let t = if theta == 0.0 {
                        1.0
                    } else {
                        theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                    };
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    a[p][p] -= t * apq;
                    a[q][q] += t * apq;
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;
                    for k in 0..n {
                        if k != p && k != q {
                            let akp = a[k][p];
                            let akq = a[k][q];
                            a[k][p] = c * akp - s * akq;
                            a[p][k] = a[k][p];
                            a[k][q] = s * akp + c * akq;
                            a[q][k] = a[k][q];
                        }
                        let vkp = v[k][p];
                        let vkq = v[k][q];
                        v[k][p] = c * vkp - s * vkq;
                        v[k][q] = s * vkp + c * vkq;
                    }
                }
            }
        }
    }
    let eigenvalues = (0..n).map(|i| a[i][i]).collect();
    let eigenvectors = (0..n)
        .map(|q| v.iter().map(|row| row[q]).collect())
        .collect();
    (eigenvalues, eigenvectors)
}

// ============================================================================
// Dataset construction
// ============================================================================

/// Incremental builder for [`HrtfDataset`]. Subjects are pushed one at a time; the
/// builder validates that every subject shares the same grid, sample rate and tap count.
#[derive(Debug, Clone)]
pub struct HrtfDatasetBuilder {
    symmetry: EarSymmetry,
    positions: Option<Vec<Direction>>,
    sample_rate: Option<u32>,
    n_taps: Option<usize>,
    subject_ids: Vec<String>,
    left: Vec<Vec<f64>>,
    right: Vec<Vec<f64>>,
}

impl HrtfDatasetBuilder {
    pub fn new(symmetry: EarSymmetry) -> Self {
        Self {
            symmetry,
            positions: None,
            sample_rate: None,
            n_taps: None,
            subject_ids: Vec::new(),
            left: Vec::new(),
            right: Vec::new(),
        }
    }

    /// Add one subject. `left[i]` and `right[i]` are the HRIRs at `positions[i]`;
    /// all impulse responses must share one length.
    ///
    /// The id is provenance and must be non-empty and unique across the
    /// builder: a duplicate or blank id is rejected rather than accepted, so a
    /// caller cannot end up with two subjects that the exported
    /// `ListenerShortName` (or `subject_id`) cannot tell apart.
    pub fn push_subject(
        &mut self,
        id: impl Into<String>,
        positions: &[Direction],
        sample_rate: u32,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
    ) -> Result<(), HrtfError> {
        let subject = self.subject_ids.len();
        let id: String = id.into();
        if !sabotage_subject_id_accept() {
            if id.trim().is_empty() {
                return Err(HrtfError::EmptySubjectId { subject });
            }
            if self.subject_ids.iter().any(|existing| existing == &id) {
                return Err(HrtfError::DuplicateSubjectId { subject, id });
            }
        }
        if positions.is_empty() {
            return Err(HrtfError::NoPositions { subject });
        }
        if positions
            .iter()
            .any(|d| !d.azimuth_deg.is_finite() || !d.elevation_deg.is_finite())
        {
            return Err(HrtfError::NonFiniteDirection { subject });
        }
        let taps_left = validate_hrirs(subject, Ear::Left, positions.len(), left)?;
        let taps_right = validate_hrirs(subject, Ear::Right, positions.len(), right)?;
        if taps_left != taps_right {
            return Err(HrtfError::TapCount {
                subject,
                expected: taps_left,
                got: taps_right,
            });
        }
        match &self.positions {
            Some(expected) if expected != positions => {
                return Err(HrtfError::DirectionGridMismatch { subject });
            }
            Some(_) => {}
            None => self.positions = Some(positions.to_vec()),
        }
        match self.sample_rate {
            Some(expected) if expected != sample_rate => {
                return Err(HrtfError::SampleRate {
                    subject,
                    expected,
                    got: sample_rate,
                });
            }
            Some(_) => {}
            None => self.sample_rate = Some(sample_rate),
        }
        match self.n_taps {
            Some(expected) if expected != taps_left => {
                return Err(HrtfError::TapCount {
                    subject,
                    expected,
                    got: taps_left,
                });
            }
            Some(_) => {}
            None => self.n_taps = Some(taps_left),
        }
        self.subject_ids.push(id);
        self.left.push(flatten_hrirs(left));
        self.right.push(flatten_hrirs(right));
        Ok(())
    }

    pub fn n_subjects(&self) -> usize {
        self.subject_ids.len()
    }

    /// Fit the basis and freeze the dataset. `n_components` is capped at
    /// `n_subjects - 1` for independent ears and at `2 * n_subjects - 1` for a
    /// mirrored pair (both ears are rows of the one shared basis); components below
    /// the numerical eigenvalue floor are dropped.
    pub fn finish(self, n_components: usize) -> Result<HrtfDataset, HrtfError> {
        let HrtfDatasetBuilder {
            symmetry,
            positions,
            sample_rate,
            n_taps,
            subject_ids,
            left,
            right,
        } = self;
        let n = subject_ids.len();
        if n < 2 {
            return Err(HrtfError::TooFewSubjects(n));
        }
        let positions = positions.ok_or(HrtfError::TooFewSubjects(n))?;
        let sample_rate = sample_rate.ok_or(HrtfError::TooFewSubjects(n))?;
        let n_taps = n_taps.ok_or(HrtfError::TooFewSubjects(n))?;

        let (left_model, right_model) = match symmetry {
            EarSymmetry::Independent => {
                let left_refs: Vec<&[f64]> = left.iter().map(Vec::as_slice).collect();
                let right_refs: Vec<&[f64]> = right.iter().map(Vec::as_slice).collect();
                let (mut left_basis, mut left_scores) = fit_pca(&left_refs, n_components)?;
                let (mut right_basis, mut right_scores) = fit_pca(&right_refs, n_components)?;
                // Both ears must expose the same coefficient arity so a
                // SubjectCoefficients is a symmetric pair.
                let k = left_basis.n_components().min(right_basis.n_components());
                left_basis.truncate(k);
                right_basis.truncate(k);
                for row in left_scores.iter_mut().chain(right_scores.iter_mut()) {
                    row.truncate(k);
                }
                (
                    EarModel {
                        basis: left_basis,
                        scores: left_scores,
                    },
                    EarModel {
                        basis: right_basis,
                        scores: right_scores,
                    },
                )
            }
            EarSymmetry::Mirrored => {
                let refs: Vec<&[f64]> =
                    left.iter().chain(right.iter()).map(Vec::as_slice).collect();
                let (basis, mut scores) = fit_pca(&refs, n_components)?;
                let k = basis.n_components();
                for row in &mut scores {
                    row.truncate(k);
                }
                let right_scores = scores.split_off(n);
                (
                    EarModel {
                        basis: basis.clone(),
                        scores,
                    },
                    EarModel {
                        basis,
                        scores: right_scores,
                    },
                )
            }
        };

        Ok(HrtfDataset {
            positions,
            sample_rate,
            n_taps,
            symmetry,
            subject_ids,
            left: left_model,
            right: right_model,
        })
    }
}

fn validate_hrirs(
    subject: usize,
    ear: Ear,
    n_positions: usize,
    hrirs: &[Vec<f64>],
) -> Result<usize, HrtfError> {
    if hrirs.len() != n_positions {
        return Err(HrtfError::PositionCount {
            subject,
            ear,
            expected: n_positions,
            got: hrirs.len(),
        });
    }
    let Some(first) = hrirs.first() else {
        return Err(HrtfError::NoPositions { subject });
    };
    let taps = first.len();
    if taps == 0 {
        return Err(HrtfError::EmptyFeatures);
    }
    for row in hrirs {
        if row.len() != taps {
            return Err(HrtfError::TapCount {
                subject,
                expected: taps,
                got: row.len(),
            });
        }
        if row.iter().any(|x| !x.is_finite()) {
            return Err(HrtfError::NonFinite { subject });
        }
    }
    Ok(taps)
}

fn flatten_hrirs(hrirs: &[Vec<f64>]) -> Vec<f64> {
    let mut flat = Vec::with_capacity(hrirs.len() * hrirs.first().map_or(0, Vec::len));
    for row in hrirs {
        flat.extend_from_slice(row);
    }
    flat
}

/// Fit a dataset from an iterator of measured subjects. This is the loader interface a
/// SOFA (or other container) adapter targets; [`MeasuredSubject::from_sofa`] builds one
/// item from an AES69 `SimpleFreeFieldHRIR` record.
pub fn build_from_measured<I>(
    subjects: I,
    n_components: usize,
    symmetry: EarSymmetry,
) -> Result<HrtfDataset, HrtfError>
where
    I: IntoIterator<Item = MeasuredSubject>,
{
    let mut builder = HrtfDatasetBuilder::new(symmetry);
    for subject in subjects {
        builder.push_subject(
            subject.id,
            &subject.positions,
            subject.sample_rate,
            &subject.left_hrirs,
            &subject.right_hrirs,
        )?;
    }
    builder.finish(n_components)
}

// ============================================================================
// Dataset model
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
struct EarModel {
    basis: PcaBasis,
    /// Projection scores, one row per subject, consistent with `basis`.
    scores: Vec<Vec<f64>>,
}

/// A measured HRTF set reduced to a deterministic PCA basis plus per-subject coefficients.
#[derive(Debug, Clone, PartialEq)]
pub struct HrtfDataset {
    positions: Vec<Direction>,
    sample_rate: u32,
    n_taps: usize,
    symmetry: EarSymmetry,
    subject_ids: Vec<String>,
    left: EarModel,
    right: EarModel,
}

impl HrtfDataset {
    pub fn positions(&self) -> &[Direction] {
        &self.positions
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn n_taps(&self) -> usize {
        self.n_taps
    }

    pub fn n_positions(&self) -> usize {
        self.positions.len()
    }

    pub fn symmetry(&self) -> EarSymmetry {
        self.symmetry
    }

    pub fn n_subjects(&self) -> usize {
        self.subject_ids.len()
    }

    pub fn subject_ids(&self) -> &[String] {
        &self.subject_ids
    }

    pub fn subject_id(&self, subject: usize) -> Option<&str> {
        self.subject_ids.get(subject).map(String::as_str)
    }

    pub fn n_components(&self) -> usize {
        self.left.basis.n_components()
    }

    pub fn basis(&self, ear: Ear) -> &PcaBasis {
        self.ear_model(ear).basis_ref()
    }

    fn ear_model(&self, ear: Ear) -> &EarModel {
        match ear {
            Ear::Left => &self.left,
            Ear::Right => &self.right,
        }
    }

    fn check_subject(&self, subject: usize) -> Result<(), HrtfError> {
        if subject >= self.n_subjects() {
            return Err(HrtfError::SubjectOutOfRange {
                index: subject,
                len: self.n_subjects(),
            });
        }
        Ok(())
    }

    fn check_position(&self, position: usize) -> Result<(), HrtfError> {
        if position >= self.n_positions() {
            return Err(HrtfError::PositionOutOfRange {
                index: position,
                len: self.n_positions(),
            });
        }
        Ok(())
    }

    /// Coefficients of a stored subject.
    pub fn coefficients(&self, subject: usize) -> Result<SubjectCoefficients, HrtfError> {
        self.check_subject(subject)?;
        Ok(SubjectCoefficients {
            left: self.left.scores[subject].clone(),
            right: self.right.scores[subject].clone(),
        })
    }

    /// Reconstruct one ear's full feature vector for a stored subject.
    pub fn reconstruct_features(&self, subject: usize, ear: Ear) -> Result<Vec<f64>, HrtfError> {
        self.check_subject(subject)?;
        let model = self.ear_model(ear);
        model.basis.reconstruct(&model.scores[subject])
    }

    /// Reconstruct both ears from arbitrary coefficients.
    pub fn reconstruct_coefficients(
        &self,
        coefficients: &SubjectCoefficients,
    ) -> Result<(Vec<f64>, Vec<f64>), HrtfError> {
        Ok((
            self.left.basis.reconstruct(&coefficients.left)?,
            self.right.basis.reconstruct(&coefficients.right)?,
        ))
    }

    /// Project a measured subject (not necessarily in the dataset) onto the basis.
    pub fn project_hrirs(
        &self,
        left_hrirs: &[Vec<f64>],
        right_hrirs: &[Vec<f64>],
    ) -> Result<SubjectCoefficients, HrtfError> {
        let left = self.project_ear(Ear::Left, left_hrirs)?;
        let right = self.project_ear(Ear::Right, right_hrirs)?;
        Ok(SubjectCoefficients { left, right })
    }

    fn project_ear(&self, ear: Ear, hrirs: &[Vec<f64>]) -> Result<Vec<f64>, HrtfError> {
        // Report the first offending row, not the first row: if only a later row
        // is short, `QueryShape` would otherwise print `taps == expected_taps`
        // while returning an error.
        let taps = hrirs
            .iter()
            .map(Vec::len)
            .find(|&taps| taps != self.n_taps)
            .unwrap_or(self.n_taps);
        if hrirs.len() != self.n_positions() || hrirs.iter().any(|row| row.len() != self.n_taps) {
            return Err(HrtfError::QueryShape {
                ear,
                positions: hrirs.len(),
                taps,
                expected_positions: self.n_positions(),
                expected_taps: self.n_taps,
            });
        }
        if hrirs.iter().flatten().any(|x| !x.is_finite()) {
            return Err(HrtfError::NonFiniteQuery { ear });
        }
        self.ear_model(ear).basis.project(&flatten_hrirs(hrirs))
    }

    /// Reconstructed HRIRs of a stored subject, shaped `[position][tap]` per ear.
    pub fn subject_hrirs(&self, subject: usize) -> Result<DualHrirSet, HrtfError> {
        let left = self.reconstruct_features(subject, Ear::Left)?;
        let right = self.reconstruct_features(subject, Ear::Right)?;
        Ok((reshape(&left, self.n_taps), reshape(&right, self.n_taps)))
    }

    /// Reconstructed HRIR of one ear at one position.
    pub fn subject_hrir_at(
        &self,
        subject: usize,
        ear: Ear,
        position: usize,
    ) -> Result<Vec<f64>, HrtfError> {
        self.check_subject(subject)?;
        self.check_position(position)?;
        let model = self.ear_model(ear);
        model
            .basis
            .reconstruct_range(&model.scores[subject], position * self.n_taps, self.n_taps)
    }

    /// Euclidean distance between two coefficient vectors, both ears concatenated.
    ///
    /// For data that lies in the retained subspace this equals the feature-space L2
    /// distance between the reconstructed HRIRs, because the components are orthonormal.
    pub fn coefficient_distance(
        &self,
        a: &SubjectCoefficients,
        b: &SubjectCoefficients,
    ) -> Result<f64, HrtfError> {
        let k = self.n_components();
        for coeffs in [a, b] {
            if let Some(got) = mismatched_coefficient_length(coeffs, k) {
                return Err(HrtfError::CoefficientLength { expected: k, got });
            }
            // A NaN compares false against every candidate distance, which made
            // `nearest_subject` fall through to subject 0 with an infinite
            // distance. Refuse the query at the distance primitive instead.
            let offending = if sabotage_coefficient_finite_skip() {
                None
            } else {
                non_finite_coefficient_ear(coeffs)
            };
            if let Some(ear) = offending {
                return Err(HrtfError::NonFiniteCoefficients { ear });
            }
        }
        let mut sum = 0.0_f64;
        for (x, y) in a
            .left
            .iter()
            .zip(&b.left)
            .chain(a.right.iter().zip(&b.right))
        {
            let d = x - y;
            sum += d * d;
        }
        Ok(sum.sqrt())
    }

    /// Convert coefficients to per-component standard-deviation units.
    ///
    /// Component `j` is divided by the sample standard deviation of its scores
    /// (`sqrt(eigenvalue)`), with a floor of `1e-6 * max_std` so near-degenerate
    /// components cannot dominate a distance. The basis Gram uses the unbiased
    /// `1/(n-1)` sample covariance, so the divisor is the sample (not population)
    /// standard deviation.
    pub fn z_coordinates(
        &self,
        coefficients: &SubjectCoefficients,
    ) -> Result<SubjectCoefficients, HrtfError> {
        let left = z_score(&self.left.basis, &coefficients.left)?;
        let right = z_score(&self.right.basis, &coefficients.right)?;
        Ok(SubjectCoefficients { left, right })
    }

    /// Nearest stored subject in raw coefficient space (both ears).
    pub fn nearest_subject(
        &self,
        coefficients: &SubjectCoefficients,
    ) -> Result<SubjectMatch, HrtfError> {
        let expected = self.n_components();
        if let Some(got) = mismatched_coefficient_length(coefficients, expected) {
            return Err(HrtfError::CoefficientLength { expected, got });
        }
        let mut best = SubjectMatch {
            subject: 0,
            distance: f64::INFINITY,
        };
        for subject in 0..self.n_subjects() {
            let candidate = SubjectCoefficients {
                left: self.left.scores[subject].clone(),
                right: self.right.scores[subject].clone(),
            };
            let distance = self.coefficient_distance(coefficients, &candidate)?;
            if distance < best.distance {
                best = SubjectMatch { subject, distance };
            }
        }
        Ok(best)
    }

    /// Render a stored subject at one grid position: convolve `stimulus` with the
    /// subject's reconstructed HRIR for each ear.
    pub fn render_position(
        &self,
        subject: usize,
        position: usize,
        stimulus: &[f64],
    ) -> Result<StereoBuffer, HrtfError> {
        let left_hrir = self.subject_hrir_at(subject, Ear::Left, position)?;
        let right_hrir = self.subject_hrir_at(subject, Ear::Right, position)?;
        Ok(StereoBuffer {
            left: convolve(stimulus, &left_hrir),
            right: convolve(stimulus, &right_hrir),
        })
    }

    /// Render an A/B pair from the dataset model (same position, same stimulus).
    pub fn render_pair(
        &self,
        subject_a: usize,
        subject_b: usize,
        position: usize,
        stimulus: &[f64],
    ) -> Result<(StereoBuffer, StereoBuffer), HrtfError> {
        Ok((
            self.render_position(subject_a, position, stimulus)?,
            self.render_position(subject_b, position, stimulus)?,
        ))
    }
}

impl EarModel {
    fn basis_ref(&self) -> &PcaBasis {
        &self.basis
    }
}

/// Length of the first ear whose coefficient count differs from `expected`, or
/// `None` when both match.
///
/// The reported length is the offending one, not `min(left, right)`: with one ear
/// correct and the other too long, the minimum equals `expected`, so
/// [`HrtfError::CoefficientLength`] would print "expected N, got N".
fn mismatched_coefficient_length(
    coefficients: &SubjectCoefficients,
    expected: usize,
) -> Option<usize> {
    if coefficients.left.len() != expected {
        Some(coefficients.left.len())
    } else if coefficients.right.len() != expected {
        Some(coefficients.right.len())
    } else {
        None
    }
}

/// First ear carrying a non-finite coefficient, or `None` when both are finite.
fn non_finite_coefficient_ear(coefficients: &SubjectCoefficients) -> Option<Ear> {
    if coefficients.left.iter().any(|value| !value.is_finite()) {
        Some(Ear::Left)
    } else if coefficients.right.iter().any(|value| !value.is_finite()) {
        Some(Ear::Right)
    } else {
        None
    }
}

fn z_score(basis: &PcaBasis, coefficients: &[f64]) -> Result<Vec<f64>, HrtfError> {
    if coefficients.len() != basis.n_components() {
        return Err(HrtfError::CoefficientLength {
            expected: basis.n_components(),
            got: coefficients.len(),
        });
    }
    let max_std = (0..basis.n_components())
        .map(|j| basis.component_std(j))
        .fold(0.0_f64, f64::max);
    let floor = (max_std * 1e-6).max(1e-12);
    Ok(coefficients
        .iter()
        .enumerate()
        .map(|(j, &c)| c / basis.component_std(j).max(floor))
        .collect())
}

fn reshape(flat: &[f64], taps: usize) -> Vec<Vec<f64>> {
    flat.chunks(taps).map(<[f64]>::to_vec).collect()
}

fn convolve(x: &[f64], h: &[f64]) -> Vec<f64> {
    if x.is_empty() || h.is_empty() {
        return Vec::new();
    }
    let mut y = vec![0.0_f64; x.len() + h.len() - 1];
    for (i, &xi) in x.iter().enumerate() {
        if xi == 0.0 {
            continue;
        }
        for (j, &hj) in h.iter().enumerate() {
            y[i + j] += xi * hj;
        }
    }
    y
}

// ============================================================================
// SOFA adapter
// ============================================================================

impl MeasuredSubject {
    /// Convert one AES69 `SimpleFreeFieldHRIR` record into a dataset subject.
    ///
    /// `left_receiver` and `right_receiver` select the receiver rows: the convention does
    /// not fix ear order, so the caller states it (SOFA files commonly store left first).
    /// They must name two different rows; the same row twice is refused as a mono
    /// measurement, not a binaural pair.
    ///
    /// `Data.Delay` ("additional delay of each IR, in samples") is applied as an integer
    /// shift: the whole set is shifted so the smallest delay sits at sample zero, which
    /// preserves interaural time differences while keeping one common tap count. Fractional
    /// delays are rounded to the nearest sample, halfway cases away from zero (Rust
    /// `f64::round`), all receivers with the same rule so the fractional ITD survives to
    /// within one sample; pre-shift in the SOFA layer if the exact fractional ITD matters.
    ///
    /// `SourcePosition` is copied for spherical input; cartesian input is converted with
    /// `azimuth = atan2(y, x)`, `elevation = asin(z / r)` in degrees, matching the
    /// convention's default listener view `[1 0 0]` and `SourcePosition = [0 0 1]`.
    /// A cartesian row at the origin has no direction and is rejected
    /// ([`HrtfError::OriginDirection`]) instead of becoming a bogus frontal measurement.
    pub fn from_sofa(
        sofa: &crate::sofa::SimpleFreeFieldHrir,
        left_receiver: usize,
        right_receiver: usize,
    ) -> Result<Self, HrtfError> {
        sofa.validate()
            .map_err(|e| HrtfError::Sofa(e.to_string()))?;
        if sofa.r < 2 {
            return Err(HrtfError::TooFewReceivers(sofa.r));
        }
        for index in [left_receiver, right_receiver] {
            if index >= sofa.r {
                return Err(HrtfError::ReceiverOutOfRange { index, len: sofa.r });
            }
        }
        // The same row in both ears is a mono measurement, not a binaural pair:
        // accepting it would train an `Independent` dataset on a duplicated ear.
        if left_receiver == right_receiver && !sabotage_same_receiver_accept() {
            return Err(HrtfError::SameReceiver {
                index: left_receiver,
            });
        }
        let sample_rate = validate_sample_rate(sofa.sampling_rate_hz)?;
        if sofa.delay_samples.len() != sofa.m * sofa.r {
            return Err(HrtfError::Sofa(format!(
                "Data.Delay has {} values, expected M*R = {}",
                sofa.delay_samples.len(),
                sofa.m * sofa.r
            )));
        }

        let mut shifts = Vec::with_capacity(sofa.delay_samples.len());
        for (index, &delay) in sofa.delay_samples.iter().enumerate() {
            if !delay.is_finite() || delay.abs() > 1_000_000.0 {
                return Err(HrtfError::Sofa(format!(
                    "Data.Delay[{index}] = {delay} is not a usable sample delay"
                )));
            }
            shifts.push(delay_shift_samples(delay));
        }
        let min_shift = shifts.iter().copied().min().unwrap_or(0);
        let max_shift = shifts.iter().copied().max().unwrap_or(0);
        let span = usize::try_from(max_shift - min_shift)
            .map_err(|_| HrtfError::Sofa("Data.Delay span does not fit usize".to_string()))?;
        let n_out = sofa
            .n
            .checked_add(span)
            .ok_or_else(|| HrtfError::Sofa("SOFA IR length overflows usize".to_string()))?;

        let mut positions = Vec::with_capacity(sofa.m);
        for (m, &raw) in sofa.source_position.iter().enumerate() {
            if !raw.iter().all(|v| v.is_finite()) {
                return Err(HrtfError::NonFinitePosition { index: m });
            }
            let direction = match sofa.position_metadata.source_type.as_str() {
                "spherical" => {
                    // AES69 `SourcePosition:Units` is one unit per coordinate
                    // ("degree, degree, metre" by default). Honour it instead
                    // of assuming degrees: a radians-declaring file must be
                    // converted, and a non-angular unit is an error.
                    let units = sofa.position_metadata.source_units.as_str();
                    Direction::new(
                        source_angle_deg(raw[0], units, 0, "azimuth")?,
                        source_angle_deg(raw[1], units, 1, "elevation")?,
                    )
                }
                "cartesian" => {
                    let radius_xy = (raw[0] * raw[0] + raw[1] * raw[1]).sqrt();
                    let radius = (radius_xy * radius_xy + raw[2] * raw[2]).sqrt();
                    // The origin is not a direction: `atan2(0, 0)` silently
                    // returned 0 and the row became a bogus frontal
                    // measurement. `ABRAS_SABOTAGE_HRTF_ORIGIN_AS_FRONT=1`
                    // restores that mapping so the rejection test goes red.
                    if radius == 0.0 && !sabotage_origin_direction_front() {
                        return Err(HrtfError::OriginDirection { index: m });
                    }
                    // AES69's frame points x front and y left, so `atan2(y, x)` is
                    // positive toward the left ear. The sabotage leg negates y to
                    // show the azimuth-convention test red.
                    let y = if sabotage_cartesian_azimuth_flip() {
                        -raw[1]
                    } else {
                        raw[1]
                    };
                    let azimuth = y.atan2(raw[0]).to_degrees();
                    let elevation = if radius > 0.0 {
                        (raw[2] / radius).clamp(-1.0, 1.0).asin().to_degrees()
                    } else {
                        0.0
                    };
                    Direction::new(azimuth, elevation)
                }
                other => {
                    return Err(HrtfError::Sofa(format!(
                        "SourcePosition:Type = {other:?}; expected \"spherical\" or \"cartesian\""
                    )));
                }
            };
            positions.push(direction);
        }

        let mut left_hrirs = Vec::with_capacity(sofa.m);
        let mut right_hrirs = Vec::with_capacity(sofa.m);
        let extract = |receiver: usize| -> Vec<Vec<f64>> {
            let mut out = Vec::with_capacity(sofa.m);
            for m in 0..sofa.m {
                let row = &sofa.ir[(m * sofa.r + receiver) * sofa.n..][..sofa.n];
                let offset = usize::try_from(shifts[m * sofa.r + receiver] - min_shift)
                    .expect("shift span validated above");
                let mut shifted = vec![0.0_f64; n_out];
                shifted[offset..offset + sofa.n].copy_from_slice(row);
                out.push(shifted);
            }
            out
        };
        left_hrirs.extend(extract(left_receiver));
        right_hrirs.extend(extract(right_receiver));

        let id = if !sofa.metadata.listener_short_name.is_empty() {
            sofa.metadata.listener_short_name.clone()
        } else if !sofa.metadata.title.is_empty() {
            sofa.metadata.title.clone()
        } else {
            "sofa-subject".to_string()
        };
        Ok(MeasuredSubject {
            id,
            positions,
            sample_rate,
            left_hrirs,
            right_hrirs,
        })
    }
}

impl HrtfDataset {
    /// Build one AES69 `SimpleFreeFieldHRIR` record from arbitrary coefficients.
    ///
    /// This is the export seam for a personalized dataset: pass
    /// [`Self::coefficients`] for a stored subject or the posterior-mean coefficients of
    /// [`HrtfPersonalizationSession`](crate::cochlea::HrtfPersonalizationSession). The
    /// record has `R = 2` receivers ordered left, right and `M` equal to this dataset's
    /// direction count. `Data.Delay` is all zeros because the reconstructed HRIRs
    /// already carry their measured delays ([`MeasuredSubject::from_sofa`] removed only
    /// the additional `Data.Delay` shift).
    ///
    /// `SourcePosition` is the dataset's [`Direction`] grid as spherical triples. The
    /// dataset stores directions, not distances, so the radius is written as the
    /// nominal `1 m`. The dataset also carries no receiver geometry: both
    /// `ReceiverPosition` rows are the origin, and the record's `Comment` says the
    /// HRIRs are PCA reconstructions rather than the raw measured set. The listener
    /// frame is the SOFA default `View = [1 0 0]`, `Up = [0 0 1]` at the origin.
    pub fn sofa_from_coefficients(
        &self,
        listener_id: &str,
        coefficients: &SubjectCoefficients,
    ) -> Result<SimpleFreeFieldHrir, HrtfError> {
        let (left, right) = self.reconstruct_coefficients(coefficients)?;
        self.sofa_from_flat_hrirs(listener_id, &left, &right)
    }

    /// Convert one stored subject's reconstructed HRIRs into a `SimpleFreeFieldHrir`.
    ///
    /// The subject id becomes the record's `ListenerShortName`; the HRIRs are the
    /// dataset's PCA reconstruction of that subject (see [`Self::subject_hrirs`]).
    pub fn to_sofa(&self, subject: usize) -> Result<SimpleFreeFieldHrir, HrtfError> {
        self.check_subject(subject)?;
        let coefficients = self.coefficients(subject)?;
        let listener_id = self.subject_id(subject).unwrap_or("subject");
        self.sofa_from_coefficients(listener_id, &coefficients)
    }

    fn sofa_from_flat_hrirs(
        &self,
        listener_id: &str,
        left: &[f64],
        right: &[f64],
    ) -> Result<SimpleFreeFieldHrir, HrtfError> {
        let expected = self.n_positions() * self.n_taps();
        for (ear, flat) in [(Ear::Left, left), (Ear::Right, right)] {
            if flat.len() != expected {
                return Err(HrtfError::FeatureLength {
                    expected,
                    got: flat.len(),
                });
            }
            if flat.iter().any(|x| !x.is_finite()) {
                return Err(HrtfError::NonFiniteQuery { ear });
            }
        }

        let m = self.n_positions();
        let r = 2usize;
        let n = self.n_taps();
        let mut ir = Vec::with_capacity(m * r * n);
        for position in 0..m {
            let start = position * n;
            ir.extend_from_slice(&left[start..start + n]);
            ir.extend_from_slice(&right[start..start + n]);
        }
        let source_position = self
            .positions()
            .iter()
            .map(|direction| [direction.azimuth_deg, direction.elevation_deg, 1.0])
            .collect();
        let metadata = SofaMetadata {
            title: format!("abras HrtfDataset subject {listener_id}"),
            database_name: "abras HrtfDataset".to_string(),
            listener_short_name: listener_id.to_string(),
            application_name: "abras".to_string(),
            application_version: env!("CARGO_PKG_VERSION").to_string(),
            comment: "HRIRs reconstructed from the dataset principal-component basis; \
                      not the raw measured set. SourcePosition is the dataset direction \
                      grid (radius is nominal, the dataset stores no distance) and \
                      ReceiverPosition is the origin (the dataset stores no receiver \
                      geometry). Data.Delay is zero: the stored HRIRs already include \
                      their measured delays."
                .to_string(),
            ..Default::default()
        };
        let sofa = SimpleFreeFieldHrir {
            metadata,
            m,
            r,
            n,
            sampling_rate_hz: self.sample_rate() as f64,
            ir,
            delay_samples: vec![0.0; m * r],
            source_position,
            receiver_position: vec![[0.0; 3]; r],
            listener_position: vec![[0.0; 3]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        };
        sofa.validate()
            .map_err(|error| HrtfError::Sofa(error.to_string()))?;
        Ok(sofa)
    }
}

// ============================================================================
// HUTUBS subset loader
// ============================================================================

/// Loader for a downloaded HUTUBS measured-HRTF subset.
///
/// A subset is a directory of AES69 files named
/// `ppN_HRIRs_measured_uncompressed.sofa`, one per subject (Brinkmann et al. 2019,
/// CC BY 4.0, not redistributed with this repository). [`Self::load`] enumerates the
/// files in subject-number order, adapts each with [`MeasuredSubject::from_sofa`]
/// (receiver 0 = left, receiver 1 = right) and fits an
/// [`EarSymmetry::Independent`] dataset.
///
/// A missing or wrong directory is an error ([`HrtfError::Io`],
/// [`HrtfError::NoSofaFiles`]) and a subset with fewer than two subjects is
/// [`HrtfError::TooFewSubjects`]; nothing is silently skipped. The GUI resolves the
/// directory from `ABRAS_HUTUBS_SUBSET_DIR`, then
/// `$HOME/.cache/abras-papers/validation/hutubs`.
pub struct HutubsSubset;

impl HutubsSubset {
    /// Enumerate the subset's measured SOFA files in ascending `ppN` order.
    ///
    /// Only `*_HRIRs_measured_uncompressed.sofa` matches; the compressed and
    /// simulated variants are ignored. A file whose name carries no `ppN` prefix sorts
    /// last, after every numbered subject.
    pub fn sofa_paths(dir: &Path) -> Result<Vec<PathBuf>, HrtfError> {
        let entries = std::fs::read_dir(dir).map_err(|source| HrtfError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let mut paths = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|source| HrtfError::Io {
                path: dir.display().to_string(),
                source,
            })?;
            let path = entry.path();
            let matches = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with("_HRIRs_measured_uncompressed.sofa"));
            if matches {
                paths.push(path);
            }
        }
        paths.sort_by(|a, b| {
            hutubs_subject_number(a)
                .cmp(&hutubs_subject_number(b))
                .then_with(|| a.file_name().cmp(&b.file_name()))
        });
        Ok(paths)
    }

    /// Read one subject file and adapt it to [`MeasuredSubject`].
    ///
    /// The HUTUBS measured files store `Data.Delay = 0`, so the adapter copies every
    /// IR sample bit-for-bit. Receiver order in the files is left, right.
    pub fn read_subject(path: &Path) -> Result<MeasuredSubject, HrtfError> {
        let sofa = crate::sofa::read_sofa_file(path)
            .map_err(|error| HrtfError::Sofa(format!("{}: {error}", path.display())))?;
        #[allow(unused_mut)]
        let mut subject = MeasuredSubject::from_sofa(&sofa, 0, 1)?;
        #[cfg(test)]
        if hutubs_sabotage("ABRAS_SABOTAGE_HUTUBS_SWAP_EARS") {
            std::mem::swap(&mut subject.left_hrirs, &mut subject.right_hrirs);
        }
        Ok(subject)
    }

    /// Read every subject of the subset, in [`Self::sofa_paths`] order.
    pub fn subjects(dir: &Path) -> Result<Vec<MeasuredSubject>, HrtfError> {
        let paths = Self::sofa_paths(dir)?;
        let mut subjects = Vec::with_capacity(paths.len());
        for path in &paths {
            subjects.push(Self::read_subject(path)?);
        }
        #[cfg(test)]
        if hutubs_sabotage("ABRAS_SABOTAGE_HUTUBS_REVERSE_SUBJECTS") {
            subjects.reverse();
        }
        Ok(subjects)
    }

    /// Load the subset into a fitted [`HrtfDataset`] with `n_components` components.
    ///
    /// Fails on a missing directory, on a directory with no measured SOFA files, and
    /// (from [`build_from_measured`]) on a subset with fewer than two subjects.
    pub fn load(dir: &Path, n_components: usize) -> Result<HrtfDataset, HrtfError> {
        let subjects = Self::subjects(dir)?;
        if subjects.is_empty() {
            return Err(HrtfError::NoSofaFiles {
                path: dir.display().to_string(),
            });
        }
        build_from_measured(subjects, n_components, EarSymmetry::Independent)
    }
}

/// `ppN` subject number parsed from a HUTUBS file name; `u32::MAX` when absent.
fn hutubs_subject_number(path: &Path) -> u32 {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("pp"))
        .and_then(|rest| rest.split('_').next())
        .and_then(|number| number.parse().ok())
        .unwrap_or(u32::MAX)
}

/// Test-only sabotage predicate; the flags restore a wrong ear/subject order so the
/// loader's assertions can be shown red without editing the production path.
#[cfg(test)]
fn hutubs_sabotage(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

fn validate_sample_rate(rate: f64) -> Result<u32, HrtfError> {
    if !rate.is_finite() || rate <= 0.0 || rate.fract() != 0.0 || rate > u32::MAX as f64 {
        return Err(HrtfError::UnsupportedSampleRate(rate));
    }
    Ok(rate as u32)
}

/// Convert one spherical `SourcePosition` coordinate to degrees from its
/// declared unit.
///
/// AES69 stores `SourcePosition:Units` as one unit per coordinate, comma
/// separated (`"degree, degree, metre"`). Only angular units are meaningful
/// here; anything else (including a missing entry) is rejected rather than
/// silently treated as degrees.
fn source_angle_deg(value: f64, units: &str, axis: usize, label: &str) -> Result<f64, HrtfError> {
    let unit = units.split(',').nth(axis).map(str::trim).unwrap_or("");
    match unit.to_ascii_lowercase().as_str() {
        "degree" | "degrees" => Ok(value),
        "radian" | "radians" => Ok(value.to_degrees()),
        other => Err(HrtfError::Sofa(format!(
            "SourcePosition:Units = {units:?} ({label} unit {other:?}); \
             expected \"degree\" or \"radian\""
        ))),
    }
}

/// Test-only sabotage legs for the AES69 adapter and coefficient checks. Each leg
/// is a real predicate only under `cfg(test)`; a production build gets a constant
/// `false`, so the switch does not exist outside the test binary.
macro_rules! hrtf_sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])*
        #[cfg(test)]
        #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                matches!(std::env::var($env).ok().as_deref(), Some("1") | Some("true"))
            })
        }

        $(#[$doc])*
        #[cfg(not(test))]
        #[inline]
        fn $name() -> bool {
            false
        }
    };
}

hrtf_sabotage_leg!(
    /// `ABRAS_SABOTAGE_HRTF_CARTESIAN_AZIMUTH_FLIP=1`: negate the cartesian y
    /// component before `atan2`, reversing left and right. Reds
    /// `sofa_adapter_maps_cartesian_y_to_the_left_azimuth_convention`.
    sabotage_cartesian_azimuth_flip,
    "ABRAS_SABOTAGE_HRTF_CARTESIAN_AZIMUTH_FLIP"
);

hrtf_sabotage_leg!(
    /// `ABRAS_SABOTAGE_HRTF_SAME_RECEIVER_ACCEPT=1`: skip the distinct-receiver
    /// check. Reds `sofa_adapter_rejects_the_same_receiver_for_both_ears`.
    sabotage_same_receiver_accept,
    "ABRAS_SABOTAGE_HRTF_SAME_RECEIVER_ACCEPT"
);

hrtf_sabotage_leg!(
    /// `ABRAS_SABOTAGE_HRTF_ORIGIN_AS_FRONT=1`: map a cartesian source at the
    /// origin to `Direction::new(0.0, 0.0)` instead of rejecting it. Reds
    /// `sofa_adapter_rejects_a_cartesian_source_at_the_origin`.
    sabotage_origin_direction_front,
    "ABRAS_SABOTAGE_HRTF_ORIGIN_AS_FRONT"
);

hrtf_sabotage_leg!(
    /// `ABRAS_SABOTAGE_HRTF_COEFFICIENT_FINITE_SKIP=1`: skip the non-finite
    /// coefficient check in `coefficient_distance`. Reds
    /// `nearest_subject_refuses_non_finite_coefficients`.
    sabotage_coefficient_finite_skip,
    "ABRAS_SABOTAGE_HRTF_COEFFICIENT_FINITE_SKIP"
);

hrtf_sabotage_leg!(
    /// `ABRAS_SABOTAGE_HRTF_SUBJECT_ID_ACCEPT=1`: accept empty and duplicate
    /// subject ids, restoring the pre-fix silent acceptance. Reds
    /// `subject_ids_must_be_non_empty_and_unique`.
    sabotage_subject_id_accept,
    "ABRAS_SABOTAGE_HRTF_SUBJECT_ID_ACCEPT"
);

/// How fractional `Data.Delay` values are converted to whole-tap shifts in the
/// test binary. Production always uses [`DelayRounding::Nearest`]; the other
/// modes exist only so the pinning test can be shown red under each one.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DelayRounding {
    /// Nearest sample, halfway cases away from zero (`f64::round`).
    Nearest,
    /// Toward negative infinity (`f64::floor`).
    Floor,
    /// Toward positive infinity (`f64::ceil`).
    Ceil,
    /// Toward zero (`f64::trunc`).
    Trunc,
    /// Nearest sample, halfway cases to even (banker's rounding).
    TiesEven,
}

/// `ABRAS_SABOTAGE_HRTF_DELAY_ROUNDING=floor|ceil|trunc|even`: convert
/// fractional `Data.Delay` values with a wrong rounding mode. Reds
/// `sofa_adapter_rounds_fractional_data_delay_to_the_nearest_sample`.
#[cfg(test)]
fn delay_rounding_sabotage() -> DelayRounding {
    match std::env::var("ABRAS_SABOTAGE_HRTF_DELAY_ROUNDING")
        .ok()
        .as_deref()
    {
        Some("floor") => DelayRounding::Floor,
        Some("ceil") => DelayRounding::Ceil,
        Some("trunc") => DelayRounding::Trunc,
        Some("even") => DelayRounding::TiesEven,
        _ => DelayRounding::Nearest,
    }
}

/// Convert one `Data.Delay` value (samples) to a whole-tap shift. Test builds can
/// swap the rounding mode via the sabotage switch above; the mapping is
/// otherwise identical to production.
#[cfg(test)]
fn delay_shift_samples(delay: f64) -> i64 {
    match delay_rounding_sabotage() {
        DelayRounding::Nearest => delay.round() as i64,
        DelayRounding::Floor => delay.floor() as i64,
        DelayRounding::Ceil => delay.ceil() as i64,
        DelayRounding::Trunc => delay.trunc() as i64,
        DelayRounding::TiesEven => delay.round_ties_even() as i64,
    }
}

/// Convert one `Data.Delay` value (samples) to a whole-tap shift: nearest
/// sample, halfway cases away from zero.
#[cfg(not(test))]
#[inline]
fn delay_shift_samples(delay: f64) -> i64 {
    delay.round() as i64
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cochlea::{HrtfPersonalizationSession, PairPolicy};
    use crate::fft::{Complex, FftPlan};
    use crate::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};
    use std::f64::consts::PI;
    use std::path::{Path, PathBuf};

    const N_POS: usize = 3;
    const N_TAPS: usize = 8;
    const N_FEATURES: usize = N_POS * N_TAPS;
    const N_COMP: usize = 4;

    /// Orthonormal DCT-II vectors (frequencies `first+1 .. first+count`), skipping the
    /// DC vector so every generator is zero-mean across the subject set.
    fn dct_basis(n: usize, count: usize, first: usize) -> Vec<Vec<f64>> {
        (0..count)
            .map(|j| {
                let mut v: Vec<f64> = (0..n)
                    .map(|idx| {
                        (PI * ((first + j + 1) as f64) * (idx as f64 + 0.5) / n as f64).cos()
                    })
                    .collect();
                let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                for x in &mut v {
                    *x /= norm;
                }
                v
            })
            .collect()
    }

    fn mean_vector(offset: f64) -> Vec<f64> {
        (0..N_FEATURES)
            .map(|k| 0.4 * (-(k as f64) / 5.0).exp() + offset)
            .collect()
    }

    fn make_features(mean: &[f64], basis: &[Vec<f64>], coefficients: &[f64]) -> Vec<f64> {
        let mut x = mean.to_vec();
        for (c, u) in coefficients.iter().zip(basis.iter()) {
            for (xk, uk) in x.iter_mut().zip(u.iter()) {
                *xk += c * uk;
            }
        }
        x
    }

    fn to_hrirs(flat: &[f64]) -> Vec<Vec<f64>> {
        flat.chunks(N_TAPS).map(<[f64]>::to_vec).collect()
    }

    fn relative_error(actual: &[f64], expected: &[f64], mean: &[f64]) -> f64 {
        let err = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e) * (a - e))
            .sum::<f64>()
            .sqrt();
        let den = expected
            .iter()
            .zip(mean.iter())
            .map(|(e, m)| (e - m) * (e - m))
            .sum::<f64>()
            .sqrt();
        err / den.max(1e-30)
    }

    fn dist_sq(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    struct Generator {
        left_basis: Vec<Vec<f64>>,
        right_basis: Vec<Vec<f64>>,
        left_mean: Vec<f64>,
        right_mean: Vec<f64>,
        coefficients: Vec<Vec<f64>>,
        positions: Vec<Direction>,
    }

    impl Generator {
        fn new(n_subjects: usize) -> Self {
            let scales = [1.0, 0.7, 0.45, 0.25];
            let coefficients = (0..n_subjects)
                .map(|i| {
                    (0..N_COMP)
                        .map(|j| {
                            scales[j]
                                * (PI * ((j + 1) as f64) * (i as f64 + 0.5) / n_subjects as f64)
                                    .cos()
                        })
                        .collect()
                })
                .collect();
            Self {
                left_basis: dct_basis(N_FEATURES, N_COMP, 0),
                right_basis: dct_basis(N_FEATURES, N_COMP, 2),
                left_mean: mean_vector(-0.02),
                right_mean: mean_vector(0.015),
                coefficients,
                positions: (0..N_POS)
                    .map(|p| Direction::new(5.0 * p as f64, 0.0))
                    .collect(),
            }
        }

        fn build(&self, n_components: usize, symmetry: EarSymmetry) -> HrtfDataset {
            let mut builder = HrtfDatasetBuilder::new(symmetry);
            for (i, c) in self.coefficients.iter().enumerate() {
                let left = make_features(&self.left_mean, &self.left_basis, c);
                let right = make_features(&self.right_mean, &self.right_basis, c);
                builder
                    .push_subject(
                        format!("S{i:02}"),
                        &self.positions,
                        48_000,
                        &to_hrirs(&left),
                        &to_hrirs(&right),
                    )
                    .unwrap();
            }
            builder.finish(n_components).unwrap()
        }
    }

    #[test]
    fn jacobi_matches_analytic_eigenpairs() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let (values, vectors) = symmetric_eigen_jacobi(a);
        let mut pairs: Vec<(f64, Vec<f64>)> = values.into_iter().zip(vectors).collect();
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
        assert!((pairs[0].0 - 3.0).abs() < 1e-12, "got {}", pairs[0].0);
        assert!((pairs[1].0 - 1.0).abs() < 1e-12, "got {}", pairs[1].0);
        for (lambda, v) in pairs {
            let av = [2.0 * v[0] + v[1], v[0] + 2.0 * v[1]];
            for k in 0..2 {
                assert!((av[k] - lambda * v[k]).abs() < 1e-12);
            }
            assert!((dot(&v, &v) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn pca_recovers_known_low_rank_generating_coefficients() {
        let generator = Generator::new(20);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        assert_eq!(ds.n_components(), N_COMP);
        assert!(ds.basis(Ear::Left).explained_variance_ratio() > 0.999_999);

        for ear in [Ear::Left, Ear::Right] {
            let generating = match ear {
                Ear::Left => &generator.left_basis,
                Ear::Right => &generator.right_basis,
            };
            let expected_mean = match ear {
                Ear::Left => &generator.left_mean,
                Ear::Right => &generator.right_mean,
            };
            for (x, y) in ds.basis(ear).mean().iter().zip(expected_mean.iter()) {
                assert!((x - y).abs() < 1e-12);
            }
            let mut signs = Vec::new();
            for (j, fitted) in ds.basis(ear).components().iter().enumerate() {
                let (best, best_dot) = generating
                    .iter()
                    .enumerate()
                    .map(|(g, u)| (g, dot(fitted, u)))
                    .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                    .unwrap();
                assert_eq!(best, j, "{ear} component order changed");
                assert!(
                    (best_dot.abs() - 1.0).abs() < 1e-9,
                    "{ear} component {j} recovered with |dot| {}",
                    best_dot.abs()
                );
                signs.push(best_dot.signum());
            }
            for (i, generating) in generator.coefficients.iter().enumerate() {
                let fitted = ds.coefficients(i).unwrap();
                let values = match ear {
                    Ear::Left => &fitted.left,
                    Ear::Right => &fitted.right,
                };
                for j in 0..N_COMP {
                    let expected = signs[j] * generating[j];
                    assert!(
                        (values[j] - expected).abs() < 1e-9,
                        "{ear} subject {i} component {j}: {} vs {expected}",
                        values[j]
                    );
                }
            }
        }

        for (i, coefficients) in generator.coefficients.iter().enumerate() {
            let left = ds.reconstruct_features(i, Ear::Left).unwrap();
            let right = ds.reconstruct_features(i, Ear::Right).unwrap();
            let expected_left =
                make_features(&generator.left_mean, &generator.left_basis, coefficients);
            let expected_right =
                make_features(&generator.right_mean, &generator.right_basis, coefficients);
            assert!(relative_error(&left, &expected_left, &generator.left_mean) < 1e-10);
            assert!(relative_error(&right, &expected_right, &generator.right_mean) < 1e-10);
        }
    }

    #[test]
    fn reconstruction_error_falls_with_component_count() {
        let generator = Generator::new(20);
        let held_out = [0.42, -0.31, 0.27, 0.18];
        let left = make_features(&generator.left_mean, &generator.left_basis, &held_out);
        let right = make_features(&generator.right_mean, &generator.right_basis, &held_out);
        let left_hrirs = to_hrirs(&left);
        let right_hrirs = to_hrirs(&right);

        let mut previous = f64::INFINITY;
        let mut final_error = f64::INFINITY;
        for k in 1..=N_COMP {
            let ds = generator.build(k, EarSymmetry::Independent);
            let coefficients = ds.project_hrirs(&left_hrirs, &right_hrirs).unwrap();
            let (rl, rr) = ds.reconstruct_coefficients(&coefficients).unwrap();
            let error = relative_error(&rl, &left, &generator.left_mean).max(relative_error(
                &rr,
                &right,
                &generator.right_mean,
            ));
            assert!(
                error < previous,
                "k={k}: error {error:.6e} did not fall below {previous:.6e}"
            );
            previous = error;
            final_error = error;
        }
        assert!(
            final_error < 1e-10,
            "four components must span the generator exactly, got {final_error:.3e}"
        );
    }

    #[test]
    fn pca_extracts_eight_components_exactly() {
        const COMPONENTS: usize = 8;
        const SUBJECTS: usize = 16;
        let basis = dct_basis(N_FEATURES, COMPONENTS, 0);
        let mean = mean_vector(0.03);
        let scales = [1.0, 0.85, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2];
        let coefficients: Vec<Vec<f64>> = (0..SUBJECTS)
            .map(|i| {
                (0..COMPONENTS)
                    .map(|j| {
                        scales[j]
                            * (PI * ((j + 1) as f64) * (i as f64 + 0.5) / SUBJECTS as f64).cos()
                    })
                    .collect()
            })
            .collect();
        let positions: Vec<Direction> = (0..N_POS)
            .map(|p| Direction::new(5.0 * p as f64, 0.0))
            .collect();
        let mut builder = HrtfDatasetBuilder::new(EarSymmetry::Independent);
        for (i, c) in coefficients.iter().enumerate() {
            let features = make_features(&mean, &basis, c);
            builder
                .push_subject(
                    format!("E{i:02}"),
                    &positions,
                    48_000,
                    &to_hrirs(&features),
                    &to_hrirs(&features),
                )
                .unwrap();
        }
        let ds = builder.finish(COMPONENTS).unwrap();
        assert_eq!(ds.n_components(), COMPONENTS);
        for (i, c) in coefficients.iter().enumerate() {
            let reconstructed = ds.reconstruct_features(i, Ear::Left).unwrap();
            let expected = make_features(&mean, &basis, c);
            assert!(relative_error(&reconstructed, &expected, &mean) < 1e-10);
        }
    }

    #[test]
    fn sabotage_missing_mean_fails_recovery() {
        let generator = Generator::new(20);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        let expected = make_features(
            &generator.left_mean,
            &generator.left_basis,
            &generator.coefficients[0],
        );
        let reconstructed = ds.reconstruct_features(0, Ear::Left).unwrap();
        let mean = ds.basis(Ear::Left).mean();
        let without_mean: Vec<f64> = reconstructed
            .iter()
            .zip(mean.iter())
            .map(|(r, m)| r - m)
            .collect();
        let error = relative_error(&without_mean, &expected, mean);
        assert!(
            error > 0.1,
            "dropping the mean must break recovery, relative error was {error:.3}"
        );
    }

    #[test]
    fn sabotage_shuffled_coefficients_fail_recovery() {
        let generator = Generator::new(20);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        let expected = make_features(
            &generator.left_mean,
            &generator.left_basis,
            &generator.coefficients[0],
        );
        let mut coefficients = ds.coefficients(0).unwrap();
        coefficients.left.swap(0, 1);
        let reconstructed = ds.basis(Ear::Left).reconstruct(&coefficients.left).unwrap();
        let error = relative_error(&reconstructed, &expected, &generator.left_mean);
        assert!(
            error > 0.05,
            "misaligning coefficients and components must break recovery, got {error:.3}"
        );
    }

    #[test]
    fn sabotage_wrong_ear_pairing_is_detected() {
        let generator = Generator::new(20);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        let first = ds.coefficients(0).unwrap();
        let second = ds.coefficients(1).unwrap();
        let mismatched = SubjectCoefficients {
            left: first.left.clone(),
            right: second.right.clone(),
        };
        let matched = ds.coefficient_distance(&first, &first).unwrap();
        let to_first = ds.coefficient_distance(&mismatched, &first).unwrap();
        let to_second = ds.coefficient_distance(&mismatched, &second).unwrap();
        assert!(matched < 1e-12);
        assert!(
            to_first > 0.1 && to_second > 0.1,
            "a mismatched ear pair must be far from both subjects: {to_first:.3}, {to_second:.3}"
        );
    }

    #[test]
    fn nearest_subject_matches_full_feature_search() {
        let generator = Generator::new(24);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        let held_out = [0.33, -0.21, 0.17, 0.09];
        let left = make_features(&generator.left_mean, &generator.left_basis, &held_out);
        let right = make_features(&generator.right_mean, &generator.right_basis, &held_out);
        let query = ds
            .project_hrirs(&to_hrirs(&left), &to_hrirs(&right))
            .unwrap();
        let found = ds.nearest_subject(&query).unwrap();

        let mut best_subject = 0usize;
        let mut best_distance_sq = f64::INFINITY;
        for subject in 0..ds.n_subjects() {
            let rl = ds.reconstruct_features(subject, Ear::Left).unwrap();
            let rr = ds.reconstruct_features(subject, Ear::Right).unwrap();
            let d = dist_sq(&rl, &left) + dist_sq(&rr, &right);
            if d < best_distance_sq {
                best_distance_sq = d;
                best_subject = subject;
            }
        }
        assert_eq!(found.subject, best_subject);
        assert!(
            (found.distance - best_distance_sq.sqrt()).abs() < 1e-9,
            "coefficient distance {} vs feature distance {}",
            found.distance,
            best_distance_sq.sqrt()
        );
    }

    /// `CoefficientLength` must name the offending ear length. With one ear
    /// correct and the other too long, the old `min(left, right)` reported
    /// `got == expected`, so the message claimed the coefficients had the size the
    /// error was complaining about.
    #[test]
    fn coefficient_length_errors_report_the_offending_ear() {
        let generator = Generator::new(6);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        let expected = ds.n_components();
        let other = ds.coefficients(1).unwrap();

        let mut right_too_long = ds.coefficients(0).unwrap();
        right_too_long.right.push(0.0);
        let mut left_too_long = ds.coefficients(0).unwrap();
        left_too_long.left.push(0.0);

        for coefficients in [right_too_long, left_too_long] {
            for err in [
                ds.coefficient_distance(&coefficients, &other).unwrap_err(),
                ds.nearest_subject(&coefficients).unwrap_err(),
            ] {
                match err {
                    HrtfError::CoefficientLength { expected: e, got } => {
                        assert_eq!(e, expected);
                        assert_eq!(
                            got,
                            expected + 1,
                            "the diagnostic must report the offending ear length"
                        );
                    }
                    other => panic!("expected CoefficientLength, got {other}"),
                }
            }
        }
    }

    /// A non-finite query used to fall through every `<` comparison in
    /// `nearest_subject` and return subject 0 with an infinite distance. The
    /// dataset rejects non-finite HRIR input at the projection boundary, so the
    /// coefficient-space boundary must refuse it too instead of naming a subject.
    #[test]
    fn nearest_subject_refuses_non_finite_coefficients() {
        let generator = Generator::new(8);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);

        let mut nan_left = ds.coefficients(0).unwrap();
        nan_left.left[2] = f64::NAN;
        assert!(
            matches!(
                ds.nearest_subject(&nan_left),
                Err(HrtfError::NonFiniteCoefficients { ear: Ear::Left })
            ),
            "a NaN coefficient must not resolve to a subject, got {:?}",
            ds.nearest_subject(&nan_left)
        );

        let mut inf_right = ds.coefficients(1).unwrap();
        inf_right.right[0] = f64::INFINITY;
        assert!(
            matches!(
                ds.coefficient_distance(&ds.coefficients(0).unwrap(), &inf_right),
                Err(HrtfError::NonFiniteCoefficients { ear: Ear::Right })
            ),
            "an infinite coefficient must not produce a usable distance"
        );
    }

    #[test]
    fn z_coordinates_have_unit_sample_variance() {
        let generator = Generator::new(20);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        let z: Vec<SubjectCoefficients> = (0..ds.n_subjects())
            .map(|i| ds.z_coordinates(&ds.coefficients(i).unwrap()).unwrap())
            .collect();
        for j in 0..N_COMP {
            for ear in [Ear::Left, Ear::Right] {
                let values: Vec<f64> = z
                    .iter()
                    .map(|c| match ear {
                        Ear::Left => c.left[j],
                        Ear::Right => c.right[j],
                    })
                    .collect();
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                // n-1: the basis Gram is the unbiased sample covariance.
                let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>()
                    / (values.len() as f64 - 1.0);
                assert!(
                    (variance.sqrt() - 1.0).abs() < 1e-9,
                    "{ear} component {j} z std was {}",
                    variance.sqrt()
                );
            }
        }
    }

    #[test]
    fn mirrored_symmetry_shares_the_basis_and_independent_does_not() {
        let generator = Generator::new(12);
        let independent = generator.build(N_COMP, EarSymmetry::Independent);
        let cross = dot(
            &independent.basis(Ear::Left).components()[0],
            &independent.basis(Ear::Right).components()[0],
        );
        assert!(
            cross.abs() < 0.9,
            "independent ears must keep separate bases, cross dot {cross}"
        );

        let mirrored = generator.build(N_COMP, EarSymmetry::Mirrored);
        assert_eq!(mirrored.basis(Ear::Left), mirrored.basis(Ear::Right));
        assert_eq!(mirrored.symmetry(), EarSymmetry::Mirrored);
    }

    #[test]
    fn dataset_fit_is_deterministic() {
        let generator = Generator::new(16);
        let first = generator.build(N_COMP, EarSymmetry::Independent);
        let second = generator.build(N_COMP, EarSymmetry::Independent);
        assert_eq!(first, second);
    }

    #[test]
    fn render_uses_the_reconstructed_dataset_hrir() {
        let generator = Generator::new(8);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        let stimulus = [0.5, -0.25, 0.125];
        let subject = 2usize;
        let position = 1usize;
        let rendered = ds.render_position(subject, position, &stimulus).unwrap();
        let left_hrir = ds.subject_hrir_at(subject, Ear::Left, position).unwrap();
        let right_hrir = ds.subject_hrir_at(subject, Ear::Right, position).unwrap();
        let convolve_reference = |x: &[f64], h: &[f64]| {
            let mut y = vec![0.0_f64; x.len() + h.len() - 1];
            for (i, &xi) in x.iter().enumerate() {
                for (j, &hj) in h.iter().enumerate() {
                    y[i + j] += xi * hj;
                }
            }
            y
        };
        assert_eq!(rendered.left, convolve_reference(&stimulus, &left_hrir));
        assert_eq!(rendered.right, convolve_reference(&stimulus, &right_hrir));

        let (a, b) = ds.render_pair(subject, 3, position, &stimulus).unwrap();
        assert_eq!(a, rendered);
        assert_ne!(a, b, "different subjects must render differently");
    }

    #[test]
    fn builder_rejects_mismatched_grids() {
        let positions = vec![Direction::new(0.0, 0.0), Direction::new(90.0, 0.0)];
        let hrirs = vec![vec![0.5, 0.0], vec![0.25, 0.0]];
        let mut builder = HrtfDatasetBuilder::new(EarSymmetry::Independent);
        builder
            .push_subject("a", &positions, 48_000, &hrirs, &hrirs)
            .unwrap();
        let rate = builder
            .push_subject("b", &positions, 44_100, &hrirs, &hrirs)
            .unwrap_err();
        assert!(matches!(rate, HrtfError::SampleRate { .. }));
        let count = builder
            .push_subject("b", &positions[..1], 48_000, &hrirs[..1], &hrirs[..1])
            .unwrap_err();
        assert!(matches!(count, HrtfError::DirectionGridMismatch { .. }));
        let other_grid = vec![Direction::new(0.0, 0.0), Direction::new(91.0, 0.0)];
        let moved = builder
            .push_subject("b", &other_grid, 48_000, &hrirs, &hrirs)
            .unwrap_err();
        assert!(matches!(moved, HrtfError::DirectionGridMismatch { .. }));
        let bad_direction = vec![Direction::new(f64::NAN, 0.0), Direction::new(90.0, 0.0)];
        let direction = builder
            .push_subject("b", &bad_direction, 48_000, &hrirs, &hrirs)
            .unwrap_err();
        assert!(matches!(direction, HrtfError::NonFiniteDirection { .. }));
        let mut non_finite = hrirs.clone();
        non_finite[0][0] = f64::NAN;
        let finite = builder
            .push_subject("b", &positions, 48_000, &non_finite, &hrirs)
            .unwrap_err();
        assert!(matches!(finite, HrtfError::NonFinite { .. }));
    }

    /// Subject ids are provenance: two subjects may not share one, and a blank
    /// id names nothing. Both are rejected before any builder state changes.
    /// `ABRAS_SABOTAGE_HRTF_SUBJECT_ID_ACCEPT=1` restores the pre-fix silent
    /// acceptance and reds this test.
    #[test]
    fn subject_ids_must_be_non_empty_and_unique() {
        let positions = vec![Direction::new(0.0, 0.0)];
        let hrirs = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let mut builder = HrtfDatasetBuilder::new(EarSymmetry::Independent);
        builder
            .push_subject("pp1", &positions, 48_000, &hrirs, &hrirs)
            .unwrap();

        match builder.push_subject("pp1", &positions, 48_000, &hrirs, &hrirs) {
            Err(HrtfError::DuplicateSubjectId { subject, id }) => {
                assert_eq!(subject, 1, "the failing push is the second subject");
                assert_eq!(id, "pp1");
            }
            other => panic!("a duplicate subject id must be refused, got {other:?}"),
        }
        match builder.push_subject("   ", &positions, 48_000, &hrirs, &hrirs) {
            Err(HrtfError::EmptySubjectId { subject }) => assert_eq!(subject, 1),
            other => panic!("a blank subject id must be refused, got {other:?}"),
        }
        assert_eq!(builder.n_subjects(), 1, "rejected pushes must not mutate");
        builder
            .push_subject("pp2", &positions, 48_000, &hrirs, &hrirs)
            .expect("a fresh unique id still appends");
    }

    #[test]
    fn projection_rejects_wrong_shape_and_non_finite_input() {
        let generator = Generator::new(6);
        let ds = generator.build(N_COMP, EarSymmetry::Independent);
        let left = to_hrirs(&make_features(
            &generator.left_mean,
            &generator.left_basis,
            &generator.coefficients[0],
        ));
        let right = to_hrirs(&make_features(
            &generator.right_mean,
            &generator.right_basis,
            &generator.coefficients[0],
        ));

        let short = ds.project_hrirs(&left[..N_POS - 1], &right).unwrap_err();
        assert!(matches!(
            short,
            HrtfError::QueryShape {
                ear: Ear::Left,
                positions: 2,
                taps: N_TAPS,
                expected_positions: N_POS,
                expected_taps: N_TAPS,
            }
        ));

        let mut narrow = left.clone();
        narrow[0].pop();
        let shape = ds.project_hrirs(&narrow, &right).unwrap_err();
        assert!(matches!(
            shape,
            HrtfError::QueryShape {
                ear: Ear::Left,
                taps: 7,
                ..
            }
        ));

        // Only a later row is short: the diagnostic must report that row's tap
        // count, not the first row's (which still matches the dataset, so the old
        // first-row report printed `taps == expected_taps` in an error).
        let mut narrow_later = left.clone();
        narrow_later[2].pop();
        let shape = ds.project_hrirs(&narrow_later, &right).unwrap_err();
        assert!(matches!(
            shape,
            HrtfError::QueryShape {
                ear: Ear::Left,
                taps: 7,
                ..
            }
        ));

        let mut bad = right.clone();
        bad[2][5] = f64::INFINITY;
        let non_finite = ds.project_hrirs(&left, &bad).unwrap_err();
        assert!(matches!(
            non_finite,
            HrtfError::NonFiniteQuery { ear: Ear::Right }
        ));
    }

    fn sofa_fixture(source_type: &str, positions: Vec<[f64; 3]>) -> SimpleFreeFieldHrir {
        let metadata = SofaMetadata {
            listener_short_name: "sofa-S1".to_string(),
            ..Default::default()
        };
        let position_metadata = PositionMetadata {
            source_type: source_type.to_string(),
            ..Default::default()
        };
        SimpleFreeFieldHrir {
            metadata,
            m: 2,
            r: 2,
            n: 3,
            sampling_rate_hz: 48_000.0,
            ir: vec![
                1.0, 2.0, 3.0, // m0 receiver 0
                4.0, 5.0, 6.0, // m0 receiver 1
                7.0, 8.0, 9.0, // m1 receiver 0
                10.0, 11.0, 12.0, // m1 receiver 1
            ],
            delay_samples: vec![1.0, 0.0, 0.0, 1.0],
            source_position: positions,
            receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata,
            normalization: None,
        }
    }

    #[test]
    fn sofa_adapter_applies_delay_and_reads_positions() {
        let sofa = sofa_fixture("spherical", vec![[10.0, 20.0, 1.0], [30.0, -40.0, 1.0]]);
        let subject = MeasuredSubject::from_sofa(&sofa, 0, 1).unwrap();
        assert_eq!(subject.id, "sofa-S1");
        assert_eq!(subject.sample_rate, 48_000);
        assert_eq!(subject.positions[0], Direction::new(10.0, 20.0));
        assert_eq!(subject.positions[1], Direction::new(30.0, -40.0));
        assert_eq!(
            subject.left_hrirs,
            vec![vec![0.0, 1.0, 2.0, 3.0], vec![7.0, 8.0, 9.0, 0.0]]
        );
        assert_eq!(
            subject.right_hrirs,
            vec![vec![4.0, 5.0, 6.0, 0.0], vec![0.0, 10.0, 11.0, 12.0]]
        );

        let mut second = subject.clone();
        second.id = "sofa-S2".to_string();
        for row in second
            .left_hrirs
            .iter_mut()
            .chain(second.right_hrirs.iter_mut())
        {
            for sample in row {
                *sample *= 0.5;
            }
        }
        let ds = build_from_measured([subject, second], 1, EarSymmetry::Independent).unwrap();
        assert_eq!(ds.n_subjects(), 2);
        assert_eq!(ds.n_taps(), 4);
        assert_eq!(ds.n_positions(), 2);
        assert_eq!(ds.sample_rate(), 48_000);
    }

    #[test]
    fn sofa_adapter_rounds_fractional_data_delay_to_the_nearest_sample() {
        // Hand-computed AES69 fractional `Data.Delay`. The adapter must round to
        // the nearest sample, halfway cases away from zero, with the same rule on
        // every receiver. Two cases make each wrong mode visible:
        //
        // Case 1: delays 0.4 / 0.6 -> shifts 0 / 1 (n = 3 taps, span 1, n_out 4).
        //   floor rounds both to 0 and ceil both to 1; either collapses the span
        //   to 0 and shrinks the output to 3 taps (trunc also rounds both to 0).
        // Case 2: delays 0.5 / 0.0 -> shifts 1 / 0 (n = 3 taps, span 1, n_out 4).
        //   ties-to-even rounds 0.5 down to 0, again collapsing the span to 0.
        let mut sofa = sofa_fixture("spherical", vec![[0.0, 0.0, 1.0], [30.0, 0.0, 1.0]]);
        sofa.delay_samples = vec![0.4, 0.6, 0.4, 0.6];
        let subject = MeasuredSubject::from_sofa(&sofa, 0, 1).unwrap();
        assert_eq!(
            subject.left_hrirs,
            vec![vec![1.0, 2.0, 3.0, 0.0], vec![7.0, 8.0, 9.0, 0.0]]
        );
        assert_eq!(
            subject.right_hrirs,
            vec![vec![0.0, 4.0, 5.0, 6.0], vec![0.0, 10.0, 11.0, 12.0]]
        );

        let mut tie = sofa_fixture("spherical", vec![[0.0, 0.0, 1.0], [30.0, 0.0, 1.0]]);
        tie.delay_samples = vec![0.5, 0.0, 0.5, 0.0];
        let subject = MeasuredSubject::from_sofa(&tie, 0, 1).unwrap();
        assert_eq!(
            subject.left_hrirs,
            vec![vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 7.0, 8.0, 9.0]]
        );
        assert_eq!(
            subject.right_hrirs,
            vec![vec![4.0, 5.0, 6.0, 0.0], vec![10.0, 11.0, 12.0, 0.0]]
        );
    }

    #[test]
    fn sofa_adapter_converts_cartesian_source_positions() {
        let sofa = sofa_fixture("cartesian", vec![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let subject = MeasuredSubject::from_sofa(&sofa, 0, 1).unwrap();
        assert!((subject.positions[0].azimuth_deg - 0.0).abs() < 1e-12);
        assert!((subject.positions[0].elevation_deg - 0.0).abs() < 1e-12);
        assert!((subject.positions[1].azimuth_deg - 0.0).abs() < 1e-12);
        assert!((subject.positions[1].elevation_deg - 90.0).abs() < 1e-12);
    }

    #[test]
    fn sofa_adapter_honours_radian_source_units_and_rejects_unknown_units() {
        use std::f64::consts::{FRAC_PI_3, FRAC_PI_4, FRAC_PI_6};
        let mut sofa = sofa_fixture(
            "spherical",
            vec![[FRAC_PI_6, 0.0, 1.0], [-FRAC_PI_3, FRAC_PI_4, 1.0]],
        );
        sofa.position_metadata.source_units = "radian, radian, metre".to_string();
        let subject = MeasuredSubject::from_sofa(&sofa, 0, 1).unwrap();
        assert!((subject.positions[0].azimuth_deg - 30.0).abs() < 1e-12);
        assert!((subject.positions[0].elevation_deg - 0.0).abs() < 1e-12);
        assert!((subject.positions[1].azimuth_deg + 60.0).abs() < 1e-12);
        assert!((subject.positions[1].elevation_deg - 45.0).abs() < 1e-12);

        // The default declaration is degrees and must stay untouched.
        let degrees = sofa_fixture("spherical", vec![[30.0, -45.0, 1.0], [0.0, 90.0, 1.0]]);
        let degree_subject = MeasuredSubject::from_sofa(&degrees, 0, 1).unwrap();
        assert_eq!(degree_subject.positions[0], Direction::new(30.0, -45.0));
        assert_eq!(degree_subject.positions[1], Direction::new(0.0, 90.0));

        // A non-angular unit is rejected, never reinterpreted as degrees.
        let mut invalid = sofa_fixture("spherical", vec![[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]);
        invalid.position_metadata.source_units = "metre, metre, metre".to_string();
        let err = MeasuredSubject::from_sofa(&invalid, 0, 1).unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("SourcePosition:Units") && text.contains("metre"),
            "unexpected error for unsupported source units: {text}"
        );
    }

    /// `left_receiver == right_receiver` is not a binaural pair: the adapter used
    /// to copy one receiver row into both ears and train an `Independent` dataset
    /// on a mono measurement without a word.
    #[test]
    fn sofa_adapter_rejects_the_same_receiver_for_both_ears() {
        let sofa = sofa_fixture("spherical", vec![[10.0, 20.0, 1.0], [30.0, -40.0, 1.0]]);
        assert!(
            matches!(
                MeasuredSubject::from_sofa(&sofa, 1, 1),
                Err(HrtfError::SameReceiver { index: 1 })
            ),
            "both ears selected from receiver row 1 must be refused"
        );
        let valid = MeasuredSubject::from_sofa(&sofa, 0, 1).unwrap();
        assert_ne!(
            valid.left_hrirs, valid.right_hrirs,
            "the valid left/right pair must keep the two receiver rows distinct"
        );
    }

    /// AES69 cartesian frames point `x` front and `y` left, so a source with
    /// `y > 0` is on the left: `azimuth = atan2(y, x)` is +90 at the left ear and
    /// -90 at the right. The older conversion test only used the x-z plane, where
    /// a negated y is invisible.
    #[test]
    fn sofa_adapter_maps_cartesian_y_to_the_left_azimuth_convention() {
        let sofa = sofa_fixture("cartesian", vec![[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]);
        let subject = MeasuredSubject::from_sofa(&sofa, 0, 1).unwrap();
        assert!((subject.positions[0].azimuth_deg - 45.0).abs() < 1e-12);
        assert!((subject.positions[0].elevation_deg - 0.0).abs() < 1e-12);
        assert!((subject.positions[1].azimuth_deg - 135.0).abs() < 1e-12);
        assert!((subject.positions[1].elevation_deg - 0.0).abs() < 1e-12);

        let sofa = sofa_fixture("cartesian", vec![[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]);
        let subject = MeasuredSubject::from_sofa(&sofa, 0, 1).unwrap();
        assert!((subject.positions[0].azimuth_deg - 90.0).abs() < 1e-12);
        assert!((subject.positions[1].azimuth_deg + 90.0).abs() < 1e-12);
    }

    /// The origin is not a direction. `atan2(0, 0)` silently returned 0, so a
    /// cartesian row at [0, 0, 0] became a bogus frontal measurement whose
    /// weight then entered the diffuse-field and PCA grids.
    #[test]
    fn sofa_adapter_rejects_a_cartesian_source_at_the_origin() {
        let sofa = sofa_fixture("cartesian", vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        let err = MeasuredSubject::from_sofa(&sofa, 0, 1).unwrap_err();
        assert!(
            matches!(err, HrtfError::OriginDirection { index: 0 }),
            "expected OriginDirection {{ index: 0 }}, got {err:?}"
        );
        // A source on the pole ([0, 0, z], z != 0) is a valid direction and
        // must keep converting; only the zero-length vector is rejected.
        let pole = sofa_fixture("cartesian", vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]);
        let subject = MeasuredSubject::from_sofa(&pole, 0, 1).unwrap();
        assert!((subject.positions[0].elevation_deg - 90.0).abs() < 1e-12);
        // SABOTAGE: ABRAS_SABOTAGE_HRTF_ORIGIN_AS_FRONT=1 maps the origin to
        // Direction::new(0.0, 0.0), so the read succeeds and unwrap_err panics.
    }

    #[test]
    fn held_out_reconstruction_fails_when_the_component_count_is_sabotaged() {
        // Rank-7 generator with 16 training subjects: seven components recover a
        // held-out subject exactly; the same pipeline truncated to two components
        // cannot. This is the explicit component-count sabotage for the PCA path.
        const RANK: usize = 7;
        const N_TRAIN: usize = 16;
        let basis = dct_basis(N_FEATURES, RANK, 0);
        let scales = [1.0, 0.75, 0.5, 0.35, 0.22, 0.14, 0.08];
        let mean = mean_vector(0.01);
        let positions: Vec<Direction> = (0..N_POS)
            .map(|p| Direction::new(5.0 * p as f64, 0.0))
            .collect();
        let fit = |k: usize| -> HrtfDataset {
            let mut builder = HrtfDatasetBuilder::new(EarSymmetry::Independent);
            for i in 0..N_TRAIN {
                let coefficients: Vec<f64> = (0..RANK)
                    .map(|j| scales[j] * (0.9 * i as f64 * (j + 2) as f64).sin())
                    .collect();
                let flat = make_features(&mean, &basis, &coefficients);
                let hrirs = to_hrirs(&flat);
                builder
                    .push_subject(format!("T{i:02}"), &positions, 48_000, &hrirs, &hrirs)
                    .unwrap();
            }
            builder.finish(k).unwrap()
        };

        let truth_coefficients = [0.45, -0.33, 0.27, -0.19, 0.13, -0.09, 0.05];
        let truth_flat = make_features(&mean, &basis, &truth_coefficients);
        let truth_hrirs = to_hrirs(&truth_flat);
        let error_at = |k: usize| -> f64 {
            let dataset = fit(k);
            let projected = dataset.project_hrirs(&truth_hrirs, &truth_hrirs).unwrap();
            let (left, _) = dataset.reconstruct_coefficients(&projected).unwrap();
            relative_error(&left, &truth_flat, &mean)
        };
        let full_error = error_at(RANK);
        let sabotaged_error = error_at(2);
        eprintln!(
            "held-out PCA reconstruction: {RANK} components relative error {full_error:.3e}, \
             sabotaged to 2 components {sabotaged_error:.3e}"
        );
        assert!(
            full_error < 1e-9,
            "seven components must span the rank-7 generator, got {full_error:.3e}"
        );
        assert!(
            sabotaged_error > 0.05,
            "the two-component sabotage did not break reconstruction: {sabotaged_error:.3e}"
        );
        assert!(
            sabotaged_error > 1_000.0 * full_error,
            "component-count sabotage was not discriminated: {sabotaged_error:.3e} vs {full_error:.3e}"
        );
    }

    // ========================================================================
    // HUTUBS real-ear personalization experiment
    // ========================================================================

    /// Directory holding the downloaded HUTUBS subset
    /// (`ppN_HRIRs_measured_uncompressed.sofa`, CC BY 4.0).
    ///
    /// Resolution order: `ABRAS_HUTUBS_SUBSET_DIR`, then the shared paper
    /// cache `$HOME/.cache/abras-papers/validation/hutubs`. The real-data
    /// tests are fixture-gated: `AGENTS.md` requires a missing fixture to
    /// fail, never to pass without running, so this panics with every path
    /// it tried instead of returning an empty option. An explicit
    /// `ABRAS_HUTUBS_SUBSET_DIR` that is not a directory is an operator
    /// misconfiguration and fails directly (no cache fallback), so a bad
    /// override cannot silently run against a different dataset.
    fn hutubs_subset_dir() -> PathBuf {
        if let Some(value) = std::env::var_os("ABRAS_HUTUBS_SUBSET_DIR") {
            let dir = PathBuf::from(value);
            assert!(
                dir.is_dir(),
                "ABRAS_HUTUBS_SUBSET_DIR={} is not a directory; the HUTUBS \
                 real-data tests are fixture-gated and must fail rather than \
                 pass without running",
                dir.display()
            );
            return dir;
        }
        let home = std::env::var_os("HOME").unwrap_or_else(|| {
            panic!(
                "HUTUBS real-data tests need ABRAS_HUTUBS_SUBSET_DIR or $HOME to \
                 find the paper cache; neither is available"
            )
        });
        let dir = PathBuf::from(home).join(".cache/abras-papers/validation/hutubs");
        assert!(
            dir.is_dir(),
            "HUTUBS real-data tests need the subset directory; tried \
             ABRAS_HUTUBS_SUBSET_DIR (unset) and {} (not a directory). \
             Download the subset or set ABRAS_HUTUBS_SUBSET_DIR; fixture-gated \
             tests must fail rather than pass without running",
            dir.display()
        );
        dir
    }

    #[test]
    fn hutubs_ingestion_matches_the_sofa_reader_field_for_field() {
        let dir = hutubs_subset_dir();
        let paths = HutubsSubset::sofa_paths(&dir)
            .unwrap_or_else(|error| panic!("enumerate {}: {error}", dir.display()));
        assert!(
            !paths.is_empty(),
            "no *_HRIRs_measured_uncompressed.sofa under {}",
            dir.display()
        );
        let sofa = crate::sofa::read_sofa_file(&paths[0])
            .unwrap_or_else(|error| panic!("read {}: {error}", paths[0].display()));
        let subject = HutubsSubset::read_subject(&paths[0])
            .unwrap_or_else(|error| panic!("adapt {}: {error}", paths[0].display()));

        assert_eq!(subject.id, sofa.metadata.listener_short_name);
        assert_eq!(subject.sample_rate as f64, sofa.sampling_rate_hz);
        assert_eq!(subject.positions.len(), sofa.m);
        assert_eq!(subject.left_hrirs.len(), sofa.m);
        assert_eq!(subject.right_hrirs.len(), sofa.m);
        assert!(
            sofa.delay_samples.iter().all(|&delay| delay == 0.0),
            "the HUTUBS measured files store Data.Delay = 0; adapter shift assumption changed"
        );
        for m in 0..sofa.m {
            assert_eq!(
                subject.positions[m].azimuth_deg.to_bits(),
                sofa.source_position[m][0].to_bits(),
                "azimuth mismatch at direction {m}"
            );
            assert_eq!(
                subject.positions[m].elevation_deg.to_bits(),
                sofa.source_position[m][1].to_bits(),
                "elevation mismatch at direction {m}"
            );
            for tap in 0..sofa.n {
                assert_eq!(
                    subject.left_hrirs[m][tap].to_bits(),
                    sofa.ir[(m * sofa.r) * sofa.n + tap].to_bits(),
                    "left sample mismatch at direction {m}, tap {tap}"
                );
                assert_eq!(
                    subject.right_hrirs[m][tap].to_bits(),
                    sofa.ir[(m * sofa.r + 1) * sofa.n + tap].to_bits(),
                    "right sample mismatch at direction {m}, tap {tap}"
                );
            }
        }
        eprintln!(
            "HUTUBS ingestion: {} directions x {} taps x 2 ears, fs {} Hz, id {:?}; \
             adapter output is bit-identical to the SOFA reader on every field",
            sofa.m, sofa.n, sofa.sampling_rate_hz, subject.id
        );
    }

    /// A fresh per-test directory for a synthetic HUTUBS subset.
    fn synthetic_hutubs_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("abras-hutubs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create synthetic HUTUBS directory");
        dir
    }

    /// Four subjects on a shared direction grid, each a distinct gain on one waveform,
    /// so one component per ear spans the set exactly and `to_sofa` is lossless.
    fn four_subject_hutubs_dataset() -> HrtfDataset {
        let positions = vec![
            Direction::new(0.0, 0.0),
            Direction::new(45.0, 10.0),
            Direction::new(90.0, 0.0),
        ];
        let taps = 8;
        let left_wave: Vec<f64> = (0..taps).map(|t| (-(t as f64) * 0.2).exp()).collect();
        let right_wave: Vec<f64> = (0..taps).map(|t| ((t as f64) * 0.3).sin()).collect();
        let mut builder = HrtfDatasetBuilder::new(EarSymmetry::Independent);
        for subject in 0..4 {
            let gain = 0.2 * (subject as f64 + 1.0);
            let left: Vec<Vec<f64>> = (0..positions.len())
                .map(|position| {
                    left_wave
                        .iter()
                        .map(|wave| gain * wave * (1.0 + 0.1 * position as f64))
                        .collect()
                })
                .collect();
            let right: Vec<Vec<f64>> = (0..positions.len())
                .map(|position| {
                    right_wave
                        .iter()
                        .map(|wave| gain * wave * (1.0 + 0.05 * position as f64))
                        .collect()
                })
                .collect();
            builder
                .push_subject(
                    format!("pp{}", subject + 1),
                    &positions,
                    48_000,
                    &left,
                    &right,
                )
                .unwrap();
        }
        builder.finish(3).unwrap()
    }

    #[test]
    fn dataset_sofa_conversion_round_trips_bit_exactly() {
        let dataset = four_subject_hutubs_dataset();
        let dir = synthetic_hutubs_dir("roundtrip");
        let path = dir.join("pp1_HRIRs_measured_uncompressed.sofa");

        let sofa = dataset.to_sofa(0).unwrap();
        assert_eq!(sofa.m, dataset.n_positions());
        assert_eq!(sofa.r, 2);
        assert_eq!(sofa.n, dataset.n_taps());
        assert_eq!(sofa.sampling_rate_hz, dataset.sample_rate() as f64);
        assert!(
            sofa.delay_samples.iter().all(|&delay| delay == 0.0),
            "the converter must write Data.Delay = 0; the HRIRs already carry the delay"
        );
        assert_eq!(sofa.metadata.listener_short_name, "pp1");
        for (position, direction) in dataset.positions().iter().enumerate() {
            assert_eq!(
                sofa.source_position[position][0].to_bits(),
                direction.azimuth_deg.to_bits()
            );
            assert_eq!(
                sofa.source_position[position][1].to_bits(),
                direction.elevation_deg.to_bits()
            );
        }
        crate::sofa::write_sofa_file(&path, &sofa).unwrap();

        let read = crate::sofa::read_sofa_file(&path).unwrap();
        assert_eq!(read.m, sofa.m);
        assert_eq!(read.r, sofa.r);
        assert_eq!(read.n, sofa.n);
        for (written, round_tripped) in sofa.ir.iter().zip(&read.ir) {
            assert_eq!(
                written.to_bits(),
                round_tripped.to_bits(),
                "SOFA IR is not bit-exact"
            );
        }
        for (written, round_tripped) in sofa.delay_samples.iter().zip(&read.delay_samples) {
            assert_eq!(written.to_bits(), round_tripped.to_bits());
        }
        for (written, round_tripped) in sofa.source_position.iter().zip(&read.source_position) {
            for axis in 0..3 {
                assert_eq!(written[axis].to_bits(), round_tripped[axis].to_bits());
            }
        }
        assert_eq!(
            read.metadata.listener_short_name,
            sofa.metadata.listener_short_name
        );
        assert_eq!(read.metadata.title, sofa.metadata.title);
        assert_eq!(read.metadata.database_name, sofa.metadata.database_name);
        assert_eq!(read.position_metadata, sofa.position_metadata);

        let (left, right) = dataset.subject_hrirs(0).unwrap();
        let adapted = MeasuredSubject::from_sofa(&read, 0, 1).unwrap();
        for position in 0..dataset.n_positions() {
            for tap in 0..dataset.n_taps() {
                assert_eq!(
                    adapted.left_hrirs[position][tap].to_bits(),
                    left[position][tap].to_bits(),
                    "left HRIR changed through dataset -> SOFA -> read at {position}/{tap}"
                );
                assert_eq!(
                    adapted.right_hrirs[position][tap].to_bits(),
                    right[position][tap].to_bits(),
                    "right HRIR changed through dataset -> SOFA -> read at {position}/{tap}"
                );
            }
        }
        eprintln!(
            "dataset -> SOFA -> read: {} directions x {} taps, {} IR samples, all bit-identical",
            sofa.m,
            sofa.n,
            sofa.ir.len()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hutubs_subset_loads_a_synthetic_four_subject_subset() {
        let dataset = four_subject_hutubs_dataset();
        let dir = synthetic_hutubs_dir("loader");
        for subject in 0..dataset.n_subjects() {
            let sofa = dataset.to_sofa(subject).unwrap();
            let name = format!(
                "{}_HRIRs_measured_uncompressed.sofa",
                dataset.subject_id(subject).unwrap()
            );
            crate::sofa::write_sofa_file(&dir.join(name), &sofa).unwrap();
        }
        // The compressed variant is not a loader input.
        std::fs::write(dir.join("pp9_HRIRs_measured.sofa"), b"not a SOFA file").unwrap();

        let paths = HutubsSubset::sofa_paths(&dir).unwrap();
        assert_eq!(
            paths.len(),
            4,
            "the loader must ignore non-uncompressed files"
        );
        assert!(
            paths[0]
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("pp1_")
        );

        let loaded = HutubsSubset::load(&dir, 3).unwrap();
        let ids: Vec<&str> = loaded.subject_ids().iter().map(String::as_str).collect();
        assert_eq!(ids, ["pp1", "pp2", "pp3", "pp4"]);
        assert_eq!(loaded.n_positions(), dataset.n_positions());
        assert_eq!(loaded.n_taps(), dataset.n_taps());
        assert_eq!(loaded.sample_rate(), dataset.sample_rate());
        for (loaded_position, source_position) in loaded.positions().iter().zip(dataset.positions())
        {
            assert_eq!(loaded_position, source_position);
        }

        // The public reader is bit-identical to the SOFA reader on the first subject.
        let raw = crate::sofa::read_sofa_file(&paths[0]).unwrap();
        let subject = HutubsSubset::read_subject(&paths[0]).unwrap();
        assert_eq!(subject.id, "pp1");
        assert_eq!(subject.sample_rate as f64, raw.sampling_rate_hz);
        for position in 0..raw.m {
            for tap in 0..raw.n {
                assert_eq!(
                    subject.left_hrirs[position][tap].to_bits(),
                    raw.ir[(position * raw.r) * raw.n + tap].to_bits(),
                    "left ear changed at {position}/{tap}"
                );
                assert_eq!(
                    subject.right_hrirs[position][tap].to_bits(),
                    raw.ir[(position * raw.r + 1) * raw.n + tap].to_bits(),
                    "right ear changed at {position}/{tap}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hutubs_subset_fails_hard_on_a_missing_directory() {
        let missing = Path::new("/nonexistent/abras-hutubs-subset-2026-12-02");
        assert!(!missing.exists());
        match HutubsSubset::load(missing, 4).unwrap_err() {
            HrtfError::Io { path, .. } => {
                assert!(path.contains("abras-hutubs-subset"));
            }
            other => panic!("expected HrtfError::Io for a missing dir, got {other}"),
        }
        match HutubsSubset::sofa_paths(missing).unwrap_err() {
            HrtfError::Io { path, .. } => {
                assert!(path.contains("abras-hutubs-subset"));
            }
            other => panic!("expected HrtfError::Io for a missing dir, got {other}"),
        }
    }

    #[test]
    fn hutubs_subset_loader_reads_the_shared_cache() {
        let dir = hutubs_subset_dir();
        let paths = HutubsSubset::sofa_paths(&dir)
            .unwrap_or_else(|error| panic!("enumerate {}: {error}", dir.display()));
        assert!(
            !paths.is_empty(),
            "no measured SOFA files under {}",
            dir.display()
        );
        let subjects = HutubsSubset::subjects(&dir)
            .unwrap_or_else(|error| panic!("read {}: {error}", dir.display()));
        assert_eq!(subjects.len(), paths.len());

        match HutubsSubset::load(&dir, 8) {
            Ok(dataset) => {
                assert_eq!(dataset.n_subjects(), paths.len());
                assert_eq!(dataset.subject_id(0), Some(subjects[0].id.as_str()));
                assert!(dataset.n_positions() > 0);
                assert!(dataset.n_taps() > 0);
            }
            Err(HrtfError::TooFewSubjects(count)) => {
                // The shared cache holds pp1 only; the loader must refuse a one-subject
                // dataset rather than fabricate one. A forced run with a full subset
                // takes the Ok arm above, so this is never a skip.
                assert_eq!(count, paths.len());
                assert!(
                    count < 2,
                    "loader reported TooFewSubjects for {count} files"
                );
                eprintln!(
                    "HUTUBS cache at {} holds {count} subject(s); HutubsSubset::load \
                     correctly refused with TooFewSubjects",
                    dir.display()
                );
            }
            Err(error) => panic!("load {}: {error}", dir.display()),
        }
    }

    /// dB RMS magnitude error between an estimated and a measured HRIR set.
    ///
    /// `n_fft` is the next power of two at least 512, so the 256-tap HUTUBS IRs are
    /// zero-padded once. The band is the set of one-sided DFT bins inside
    /// `[200, 8000] Hz`; magnitudes are floored 60 dB below the pair peak so a deep
    /// spectral notch in one estimate cannot dominate the RMS.
    struct HrtfBandMetric {
        fs: u32,
        taps: usize,
        n_fft: usize,
        bin_lo: usize,
        bin_hi: usize,
        plan: FftPlan,
        scratch: Vec<Complex>,
        time: Vec<f64>,
        bins: Vec<Complex>,
    }

    impl HrtfBandMetric {
        fn new(fs: u32, taps: usize, band_lo_hz: f64, band_hi_hz: f64) -> Self {
            let n_fft = taps.next_power_of_two().max(512);
            let bin_hz = fs as f64 / n_fft as f64;
            let bin_lo = (band_lo_hz / bin_hz).ceil() as usize;
            let bin_hi = ((band_hi_hz / bin_hz).floor() as usize).min(n_fft / 2);
            assert!(bin_lo < bin_hi, "metric band contains no DFT bins");
            Self {
                fs,
                taps,
                n_fft,
                bin_lo,
                bin_hi,
                plan: FftPlan::new(n_fft),
                scratch: vec![Complex::ZERO; n_fft],
                time: vec![0.0; n_fft],
                bins: vec![Complex::ZERO; n_fft / 2 + 1],
            }
        }

        fn actual_band_hz(&self) -> (f64, f64) {
            let bin_hz = self.fs as f64 / self.n_fft as f64;
            (self.bin_lo as f64 * bin_hz, self.bin_hi as f64 * bin_hz)
        }

        fn magnitudes(&mut self, ir: &[f64]) -> Vec<f64> {
            assert_eq!(ir.len(), self.taps, "metric tap count changed");
            self.time.fill(0.0);
            self.time[..ir.len()].copy_from_slice(ir);
            self.plan
                .rfft(&self.time, &mut self.scratch, &mut self.bins);
            self.bins.iter().map(|bin| bin.norm()).collect()
        }

        fn error_db(&mut self, estimate: &DualHrirSet, truth: &DualHrirSet) -> f64 {
            assert_eq!(estimate.0.len(), truth.0.len());
            let mut sum_sq = 0.0_f64;
            let mut count = 0usize;
            for position in 0..estimate.0.len() {
                for (estimate_ir, truth_ir) in [
                    (&estimate.0[position], &truth.0[position]),
                    (&estimate.1[position], &truth.1[position]),
                ] {
                    let estimate_mag = self.magnitudes(estimate_ir);
                    let truth_mag = self.magnitudes(truth_ir);
                    let peak = estimate_mag
                        .iter()
                        .chain(truth_mag.iter())
                        .copied()
                        .fold(0.0_f64, f64::max);
                    let floor = (peak * 1e-3).max(1e-30);
                    for bin in self.bin_lo..=self.bin_hi {
                        let error = 20.0
                            * (estimate_mag[bin].max(floor) / truth_mag[bin].max(floor)).log10();
                        sum_sq += error * error;
                        count += 1;
                    }
                }
            }
            (sum_sq / count as f64).sqrt()
        }
    }

    fn coefficient_l2(a: &SubjectCoefficients, b: &SubjectCoefficients) -> f64 {
        a.left
            .iter()
            .zip(&b.left)
            .chain(a.right.iter().zip(&b.right))
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    fn dual_from_flat(dataset: &HrtfDataset, flat: &(Vec<f64>, Vec<f64>)) -> DualHrirSet {
        (
            reshape(&flat.0, dataset.n_taps()),
            reshape(&flat.1, dataset.n_taps()),
        )
    }

    fn dual_from_coefficients(
        dataset: &HrtfDataset,
        coefficients: &SubjectCoefficients,
    ) -> DualHrirSet {
        dual_from_flat(
            dataset,
            &dataset.reconstruct_coefficients(coefficients).unwrap(),
        )
    }

    fn mean_value(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    /// Time-domain relative L2 error of an estimate against a held-out subject,
    /// normalized by that subject's variation around the training mean. The rank-K
    /// projection minimizes this quantity over the retained basis, so it is the
    /// correct floor check for "oracle rank" even though the reported dB-magnitude
    /// error is a different objective.
    fn relative_l2(
        estimate: &(Vec<f64>, Vec<f64>),
        truth: &(Vec<f64>, Vec<f64>),
        mean: &(Vec<f64>, Vec<f64>),
    ) -> f64 {
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (estimate, truth, mean) in [
            (&estimate.0, &truth.0, &mean.0),
            (&estimate.1, &truth.1, &mean.1),
        ] {
            numerator += estimate
                .iter()
                .zip(truth)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>();
            denominator += truth
                .iter()
                .zip(mean)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>();
        }
        (numerator / denominator.max(1e-300)).sqrt()
    }

    /// Deterministic SplitMix64 stream for the simulated listener's responses.
    struct TestRng {
        state: u64,
    }

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self {
                state: seed ^ 0xD1B5_4A32_D192_ED03,
            }
        }

        fn next_f64(&mut self) -> f64 {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        }
    }

    #[test]
    #[ignore = "needs a >= 12-subject HUTUBS subset (the shared cache holds pp1 only); \
                libtest reports this as ignored, and --ignored fails loudly without the subset"]
    fn hutubs_real_ear_personalization_experiment() {
        let dir = hutubs_subset_dir();
        let paths = HutubsSubset::sofa_paths(&dir)
            .unwrap_or_else(|error| panic!("enumerate {}: {error}", dir.display()));
        const HELD_OUT: usize = 4;
        // Not a silent skip: the shared paper cache holds pp1 only, so the
        // test is #[ignore]d by default and this assertion makes a forced
        // `--ignored` run without the full subset fail instead of passing
        // green without doing the experiment.
        assert!(
            paths.len() >= HELD_OUT + 8,
            "HUTUBS subset at {} has {} files; the held-out experiment needs at \
             least {} (8 training + {} held out). Download the 12-subject subset \
             and run with --ignored.",
            dir.display(),
            paths.len(),
            HELD_OUT + 8,
            HELD_OUT
        );

        const COMPONENTS: usize = 8;
        const TRIALS: usize = 15;
        const LISTENER_SEEDS: u64 = 4;
        const RANDOM_SEEDS: u64 = 4;
        const BAND_LO_HZ: f64 = 200.0;
        const BAND_HI_HZ: f64 = 8_000.0;

        let subjects = HutubsSubset::subjects(&dir)
            .unwrap_or_else(|error| panic!("read the HUTUBS subset at {}: {error}", dir.display()));
        let split = subjects.len() - HELD_OUT;
        let (train, held_out) = subjects.split_at(split);
        let dataset =
            build_from_measured(train.iter().cloned(), COMPONENTS, EarSymmetry::Independent)
                .unwrap();
        assert_eq!(dataset.sample_rate(), 44_100);
        assert_eq!(dataset.n_positions(), 440);
        assert_eq!(dataset.n_taps(), 256);
        assert!(
            (6..=8).contains(&dataset.n_components()),
            "the experiment specifies 6-8 components, dataset kept {}",
            dataset.n_components()
        );
        assert!(!held_out.is_empty());

        for ear in [Ear::Left, Ear::Right] {
            let basis = dataset.basis(ear);
            let eigenvalues = basis.eigenvalues();
            let spectrum: Vec<String> = eigenvalues
                .iter()
                .map(|value| format!("{value:.4e}"))
                .collect();
            let condition = eigenvalues[0] / eigenvalues[eigenvalues.len() - 1];
            eprintln!(
                "HUTUBS PCA {ear}: {} components over {} subjects, eigenvalues [{}], \
                 lambda_max/lambda_min {condition:.3e}, explained variance {:.6}",
                eigenvalues.len(),
                basis.n_samples(),
                spectrum.join(", "),
                basis.explained_variance_ratio()
            );
        }

        let n = dataset.n_subjects();
        let z_subjects: Vec<SubjectCoefficients> = (0..n)
            .map(|subject| {
                dataset
                    .z_coordinates(&dataset.coefficients(subject).unwrap())
                    .unwrap()
            })
            .collect();
        // The simulated listener follows the session's documented Bradley-Terry
        // model: P(prefer A) = sigmoid(beta * (d(theta, B) - d(theta, A))) on the
        // z-scored coefficient distance, with beta = 2.5. Responses are drawn rather
        // than thresholded, so 15 clicks leave a posterior instead of collapsing
        // onto one subject. Each listener seed drives the same response stream for
        // both policies; the question sequence differs by design.
        const BETA: f64 = 2.5;
        let respond =
            |truth_z: &SubjectCoefficients, a: usize, b: usize, rng: &mut TestRng| -> bool {
                let logit = (BETA
                    * (coefficient_l2(truth_z, &z_subjects[b])
                        - coefficient_l2(truth_z, &z_subjects[a])))
                .clamp(-30.0, 30.0);
                rng.next_f64() < 1.0 / (1.0 + (-logit).exp())
            };
        let run = |policy: PairPolicy,
                   truth_z: &SubjectCoefficients,
                   listener_seed: u64|
         -> HrtfPersonalizationSession {
            let mut session = HrtfPersonalizationSession::from_dataset(dataset.clone(), 0)
                .unwrap()
                .with_pair_policy(policy);
            let mut rng = TestRng::new(listener_seed);
            for _ in 0..TRIALS {
                let (a, b) = session.candidate_pair();
                session.record_choice(respond(truth_z, a, b, &mut rng));
            }
            session
        };

        let mut metric = HrtfBandMetric::new(
            dataset.sample_rate(),
            dataset.n_taps(),
            BAND_LO_HZ,
            BAND_HI_HZ,
        );
        let (band_lo, band_hi) = metric.actual_band_hz();
        let prior_coefficients = SubjectCoefficients {
            left: vec![0.0; dataset.n_components()],
            right: vec![0.0; dataset.n_components()],
        };
        let prior_estimate = dual_from_coefficients(&dataset, &prior_coefficients);
        let mean_flat = (
            dataset.basis(Ear::Left).mean().to_vec(),
            dataset.basis(Ear::Right).mean().to_vec(),
        );
        let flat_of = |coefficients: &SubjectCoefficients| -> (Vec<f64>, Vec<f64>) {
            dataset.reconstruct_coefficients(coefficients).unwrap()
        };

        let mut prior_errors = Vec::new();
        let mut bald_errors = Vec::new();
        let mut bald_map_errors = Vec::new();
        let mut random_errors = Vec::new();
        let mut oracle_errors = Vec::new();
        let mut best_subject_errors = Vec::new();
        let mut prior_l2_errors = Vec::new();
        let mut bald_l2_errors = Vec::new();
        let mut random_l2_errors = Vec::new();
        let mut oracle_l2_errors = Vec::new();
        let mut bald_entropies = Vec::new();
        let mut random_entropies = Vec::new();
        for held in held_out {
            let truth_coefficients = dataset
                .project_hrirs(&held.left_hrirs, &held.right_hrirs)
                .unwrap();
            let truth_z = dataset.z_coordinates(&truth_coefficients).unwrap();
            let truth: DualHrirSet = (held.left_hrirs.clone(), held.right_hrirs.clone());
            let truth_flat = (
                flatten_hrirs(&held.left_hrirs),
                flatten_hrirs(&held.right_hrirs),
            );

            let prior_error = metric.error_db(&prior_estimate, &truth);
            let prior_l2 = relative_l2(&flat_of(&prior_coefficients), &truth_flat, &mean_flat);
            assert!(
                (prior_l2 - 1.0).abs() < 1e-12,
                "{}: prior relative L2 {prior_l2:.6e} is not the unit baseline",
                held.id
            );
            let oracle_flat = flat_of(&truth_coefficients);
            let oracle_error = metric.error_db(&dual_from_flat(&dataset, &oracle_flat), &truth);
            let oracle_l2 = relative_l2(&oracle_flat, &truth_flat, &mean_flat);
            let mut best_subject_error = f64::INFINITY;
            for subject in 0..dataset.n_subjects() {
                let error = metric.error_db(&dataset.subject_hrirs(subject).unwrap(), &truth);
                if error < best_subject_error {
                    best_subject_error = error;
                }
            }

            let mut listener_bald_errors = Vec::with_capacity(LISTENER_SEEDS as usize);
            let mut listener_bald_map_errors = Vec::with_capacity(LISTENER_SEEDS as usize);
            let mut listener_bald_l2 = Vec::with_capacity(LISTENER_SEEDS as usize);
            let mut listener_bald_entropy = Vec::with_capacity(LISTENER_SEEDS as usize);
            for listener_seed in 0..LISTENER_SEEDS {
                let bald = run(PairPolicy::Bald, &truth_z, listener_seed);
                let coefficients = bald.posterior_mean_coefficients();
                let estimate = flat_of(&coefficients);
                listener_bald_errors
                    .push(metric.error_db(&dual_from_flat(&dataset, &estimate), &truth));
                let map_error =
                    metric.error_db(&dataset.subject_hrirs(bald.map_subject()).unwrap(), &truth);
                assert!(
                    best_subject_error <= map_error + 1e-9,
                    "{}: MAP {map_error:.4} dB is below the best-subject oracle \
                     {best_subject_error:.4} dB",
                    held.id
                );
                listener_bald_map_errors.push(map_error);
                let l2 = relative_l2(&estimate, &truth_flat, &mean_flat);
                assert!(
                    oracle_l2 <= l2 + 1e-9,
                    "{}: BALD listener {listener_seed} L2 {l2:.6e} is below the rank-{} \
                     projection optimum {oracle_l2:.6e}",
                    held.id,
                    dataset.n_components()
                );
                listener_bald_l2.push(l2);
                listener_bald_entropy.push(bald.entropy_bits());
            }

            let mut listener_random_errors = Vec::new();
            let mut listener_random_l2 = Vec::new();
            let mut listener_random_entropy = Vec::new();
            for listener_seed in 0..LISTENER_SEEDS {
                for pair_seed in 0..RANDOM_SEEDS {
                    let random = run(
                        PairPolicy::Random { seed: pair_seed },
                        &truth_z,
                        listener_seed,
                    );
                    let coefficients = random.posterior_mean_coefficients();
                    let estimate = flat_of(&coefficients);
                    listener_random_errors
                        .push(metric.error_db(&dual_from_flat(&dataset, &estimate), &truth));
                    let l2 = relative_l2(&estimate, &truth_flat, &mean_flat);
                    assert!(
                        oracle_l2 <= l2 + 1e-9,
                        "{}: random listener {listener_seed}/pair {pair_seed} L2 {l2:.6e} \
                         is below the rank-{} projection optimum {oracle_l2:.6e}",
                        held.id,
                        dataset.n_components()
                    );
                    listener_random_l2.push(l2);
                    listener_random_entropy.push(random.entropy_bits());
                }
            }

            let bald_error = mean_value(&listener_bald_errors);
            let bald_map_error = mean_value(&listener_bald_map_errors);
            let bald_l2 = mean_value(&listener_bald_l2);
            let bald_entropy = mean_value(&listener_bald_entropy);
            let random_mean = mean_value(&listener_random_errors);
            let random_l2 = mean_value(&listener_random_l2);
            let random_entropy = mean_value(&listener_random_entropy);
            let random_min = listener_random_errors
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let random_max = listener_random_errors
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            eprintln!(
                "HUTUBS personalization {}: dB RMS prior {prior_error:.3}, BALD mean \
                 {bald_error:.3} / MAP {bald_map_error:.3} ({LISTENER_SEEDS} listeners), \
                 random {random_mean:.3} [{random_min:.3}, {random_max:.3}] ({} runs), \
                 rank-{} projection {oracle_error:.3}, best train subject {best_subject_error:.3}",
                held.id,
                LISTENER_SEEDS * RANDOM_SEEDS,
                dataset.n_components()
            );
            eprintln!(
                "    relative L2 (dB re held-out variation): prior {:.3}, BALD {:.3}, \
                 random {:.3}, rank-{} projection floor {:.3}; entropy BALD {bald_entropy:.2} \
                 vs random {random_entropy:.2} bits",
                20.0 * prior_l2.log10(),
                20.0 * bald_l2.log10(),
                20.0 * random_l2.log10(),
                dataset.n_components(),
                20.0 * oracle_l2.log10()
            );

            prior_errors.push(prior_error);
            bald_errors.push(bald_error);
            bald_map_errors.push(bald_map_error);
            random_errors.push(random_mean);
            oracle_errors.push(oracle_error);
            best_subject_errors.push(best_subject_error);
            prior_l2_errors.push(prior_l2);
            bald_l2_errors.push(bald_l2);
            random_l2_errors.push(random_l2);
            oracle_l2_errors.push(oracle_l2);
            bald_entropies.extend(listener_bald_entropy);
            random_entropies.extend(listener_random_entropy);
        }

        let (prior_mean, bald_mean, bald_map_mean, random_mean, oracle_mean, best_subject_mean) = (
            mean_value(&prior_errors),
            mean_value(&bald_errors),
            mean_value(&bald_map_errors),
            mean_value(&random_errors),
            mean_value(&oracle_errors),
            mean_value(&best_subject_errors),
        );
        let (prior_l2, bald_l2, random_l2, oracle_l2) = (
            mean_value(&prior_l2_errors),
            mean_value(&bald_l2_errors),
            mean_value(&random_l2_errors),
            mean_value(&oracle_l2_errors),
        );
        let bald_entropy = mean_value(&bald_entropies);
        let random_entropy = mean_value(&random_entropies);
        eprintln!(
            "HUTUBS pooled ({} held out, {} train, {} components, {TRIALS} clicks), \
             dB RMS over {band_lo:.1}-{band_hi:.1} Hz on 440 directions x 2 ears: \
             prior {prior_mean:.3}, BALD mean {bald_mean:.3} / MAP {bald_map_mean:.3}, \
             random {random_mean:.3}, rank-{} projection {oracle_mean:.3}, \
             best train subject {best_subject_mean:.3}",
            held_out.len(),
            split,
            dataset.n_components(),
            dataset.n_components()
        );
        eprintln!(
            "HUTUBS pooled relative L2 (dB re held-out variation): prior {:.3}, BALD {:.3}, \
             random {:.3}, rank-{} projection floor {:.3}; entropy BALD {bald_entropy:.2} \
             vs random {random_entropy:.2} bits",
            20.0 * prior_l2.log10(),
            20.0 * bald_l2.log10(),
            20.0 * random_l2.log10(),
            dataset.n_components(),
            20.0 * oracle_l2.log10()
        );
        assert!(
            bald_entropy < random_entropy,
            "BALD pair selection did not reduce entropy faster than random: \
             {bald_entropy:.3} vs {random_entropy:.3} bits"
        );
    }
}

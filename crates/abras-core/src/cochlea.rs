//! Cochlea, Auditory Nerve Neurogram (NSIM), Bayesian Auditory Externalization, and
//! Bayesian Active Personalization Loop.
//!
//! 1. **Zilany–Bruce–Carney auditory periphery** (Zilany, Bruce & Carney, JASA 2014;
//!    Bruce, Erfani & Zilany, Hearing Research 2018), implemented in [`crate::zbc`]:
//!    - human middle ear (three biquad sections),
//!    - dual-resonance nonlinear basilar membrane (C1/C2 tenth-order chirp filters with
//!      the wideband control path and OHC Boltzmann nonlinearity),
//!    - IHC `NLogarithm` transduction, `3 kHz` seventh-order membrane low-pass and the cat
//!      cochlear delay,
//!    - BEZ 2018 synapse: Eq. 1 IHC→PLA mapping, fractional Gaussian noise, two power-law
//!      adaptation paths, adaptive redocking, four release sites and stochastic spike
//!      generation with absolute plus relative refractoriness,
//!    - three fibers per CF (low/medium/high spontaneous rate from BEZ 2018 Table 1),
//!      24 ERB-spaced CFs from `120 Hz` to `12 kHz`, binned spike-rate neurogram.
//!    - **Neurogram Similarity Index (NSIM)** (Hines & Harte 2012, Eq. 5):
//!      mean luminance × structure similarity, `NSIM in [-1, 1]`, between reference and
//!      processed auditory-nerve neurograms over `3×3` square windows.
//! 2. **Baumgartner & Majdak (2021)** — **Bayesian Auditory Externalization Model**:
//!    seven expectation-error cues (`MSS`, `ISS`, `MSSD`, `ISSD`, `ITIT`, `IC`, `MI`)
//!    mapped through Eq. 10 and combined by the published weighted-sum decision
//!    stage (0.6 `MSS` / 0.4 `ISS`) or the LTA/MTA/WTA selection strategies. The AMT's
//!    `ITSD` is defined by Li et al. (2020) and is not one of the seven cues of the
//!    2021 model. The
//!    listener-specific DTF template is substituted by our own snowman HRTF model at a
//!    fixed `30°` lateral angle and `2 m` distance (see `externalization.rs`).
//! 3. **Bayesian Active Personalization over Three Anatomy Scalars (BALD)**:
//!    10–15 click uncertainty-aware Bayesian active-learning A/B loop over anatomical
//!    parameters `(head_radius_m, torso_height_m, pinna_shelf_db)` choosing each A/B
//!    pair by maximizing expected Shannon entropy reduction (BALD / mutual information).
//!    This is a three-scalar anatomy search, not a Hear-to-Hear HRTF posterior. It is
//!    retained as [`PersonalizationSession`] because `abras-verify` and `abras-gui` still
//!    drive its public API; new code should use the measured-HRTF session below.
//! 4. **Measured-HRTF personalization** ([`HrtfPersonalizationSession`]): the same BALD
//!    expected-information-gain selection and Bradley–Terry likelihood, but the
//!    posterior is over the real subjects of an [`HrtfDataset`](crate::hrtf_dataset)
//!    represented by their 6–8 measured-HRTF principal-component coefficients. Each A/B
//!    trial is rendered by convolving the probe stimulus with the two candidates'
//!    reconstructed HRIRs, so the stimuli come from measured heads, not from the snowman
//!    geometry. [`PairPolicy`] exposes a seeded random-pair baseline for the sabotage
//!    test that proves BALD selection is doing the work.

/// 24 ERB-spaced cochlear characteristic frequencies (Hz) spanning `120 Hz .. 12 kHz`.
pub fn cochlea_cf_hz(n_ch: usize) -> Vec<f64> {
    let f_min = 120.0_f64;
    let f_max = 12_000.0_f64;
    let erb_min = 21.4 * (0.004_37 * f_min + 1.0).log10();
    let erb_max = 21.4 * (0.004_37 * f_max + 1.0).log10();
    (0..n_ch)
        .map(|i| {
            let t = if n_ch > 1 {
                (i as f64) / ((n_ch - 1) as f64)
            } else {
                0.5
            };
            let e = erb_min + t * (erb_max - erb_min);
            (10.0_f64.powf(e / 21.4) - 1.0) / 0.004_37
        })
        .collect()
}

/// Auditory-nerve neurogram matrix `[channel][time_frame]` in instantaneous spike rate (`sp/s`).
#[derive(Debug, Clone)]
pub struct Neurogram {
    pub cfs_hz: Vec<f64>,
    pub frame_ms: f64,
    /// Instantaneous auditory-nerve discharge rates (`sp/s`), shape `[n_ch][n_frames]`.
    pub rates: Vec<Vec<f64>>,
}

/// Compute the auditory-nerve neurogram of a mono signal `x` at `sample_rate`.
///
/// Runs the Zilany–Bruce–Carney periphery (`crate::zbc`) for one low-, one medium- and one
/// high-spontaneous-rate fiber at each of `n_ch` ERB-spaced CFs, then bins the generated
/// spike times into `5 ms` frames (`sp/s`). The model runs at its native `100 kHz` internal
/// rate; `x` is band-limited resampled on entry.
///
/// Consumers are the GUI HUD's fixed probe (`abras-gui/src/hud.rs`), which runs the model
/// on a defined 1 kHz / 65 dB SPL / 100 ms stimulus as a self-test of the periphery — not
/// on programme audio — and the verification harness
/// `abras-verify --audit-cochlea <wav>` (`audit_cochlea`), which runs it on a file's
/// channels. No render path calls it.
pub fn compute_neurogram(x: &[f64], sample_rate: u32, n_ch: usize) -> Neurogram {
    let frame_ms = 5.0_f64;
    let cfs = cochlea_cf_hz(n_ch);
    let rates = crate::zbc::rate_neurogram(x, sample_rate, &cfs, frame_ms);
    Neurogram {
        cfs_hz: cfs,
        frame_ms,
        rates,
    }
}

/// Compute the **Neurogram Similarity Index (NSIM)** in `[-1, 1]` between reference
/// neurogram `a` and test neurogram `b` (Hines & Harte 2012, Eq. 5).
///
/// Evaluates local `(3 × 3)` time-frequency patch luminance `L` and structure `S`
/// (`NSIM = mean(L * S)`) over the square uniform windows of Hines & Harte (2012)
/// §2.2. It is exactly `1.0` for identical neurograms, drops sharply under phase
/// distortion, spectral notches, or intermodulation artifacts, and goes negative for
/// anticorrelated activity.
///
/// **Verification-only.** The consumers are the verification harness
/// `abras-verify --group cochlea` (`checks::cochlea` item 1) and
/// `abras-verify --audit-cochlea <wav>` (`audit_cochlea`). NSIM is a perceptual
/// similarity metric, not a DSP control: no render, room or personalization path reads
/// it.
pub fn nsim(a: &Neurogram, b: &Neurogram) -> f64 {
    let n_ch = a.rates.len().min(b.rates.len());
    if n_ch == 0 {
        return 1.0;
    }
    let n_fr = a.rates[0].len().min(b.rates[0].len());
    if n_fr == 0 {
        return 1.0;
    }

    // Dynamic range L = 280 sp/s -> standard SSIM constants C1 = (0.01*L)^2,
    // C2 = (0.03*L)^2. Eq. 5 keeps C2 in the structure term (not the C3 = C2/2 of
    // the general SSIM form, since the contrast term is dropped for neurograms).
    const L_DYN: f64 = 280.0;
    const C1: f64 = (0.01 * L_DYN) * (0.01 * L_DYN);
    const C2: f64 = (0.03 * L_DYN) * (0.03 * L_DYN);
    // Hines & Harte (2012) §2.2: a 3 x 3 square window, one uniform weight per sample.
    const WINDOW: f64 = 9.0;

    let mut total = 0.0_f64;
    let mut count = 0usize;

    for ch in 0..n_ch {
        for fr in 0..n_fr {
            let mut sum_a = 0.0_f64;
            let mut sum_b = 0.0_f64;
            for dc in -1isize..=1 {
                let c = (ch as isize + dc).clamp(0, n_ch as isize - 1) as usize;
                for dt in -1isize..=1 {
                    let t = (fr as isize + dt).clamp(0, n_fr as isize - 1) as usize;
                    sum_a += a.rates[c][t];
                    sum_b += b.rates[c][t];
                }
            }
            let mu_a = sum_a / WINDOW;
            let mu_b = sum_b / WINDOW;

            let mut var_a = 0.0_f64;
            let mut var_b = 0.0_f64;
            let mut cov = 0.0_f64;
            for dc in -1isize..=1 {
                let c = (ch as isize + dc).clamp(0, n_ch as isize - 1) as usize;
                for dt in -1isize..=1 {
                    let t = (fr as isize + dt).clamp(0, n_fr as isize - 1) as usize;
                    let da = a.rates[c][t] - mu_a;
                    let db = b.rates[c][t] - mu_b;
                    var_a += da * da;
                    var_b += db * db;
                    cov += da * db;
                }
            }
            let sig_a = (var_a / WINDOW).max(0.0).sqrt();
            let sig_b = (var_b / WINDOW).max(0.0).sqrt();
            let cov_ab = cov / WINDOW;

            // Eq. 5: luminance x structure, evaluated per patch and averaged over
            // the map. The result is bounded by +/-1 and is deliberately unclamped.
            let lum = (2.0 * mu_a * mu_b + C1) / (mu_a * mu_a + mu_b * mu_b + C1);
            let struc = (cov_ab + C2) / (sig_a * sig_b + C2);
            total += lum * struc;
            count += 1;
        }
    }
    if count > 0 {
        total / (count as f64)
    } else {
        1.0
    }
}

pub use crate::externalization::{
    CueErrors, DecisionStrategy, ExternalizationReport, baumgartner_majdak_externalization,
    externalization_with_strategy,
};

pub use crate::hrtf_dataset::{
    Direction, Ear, EarSymmetry, HrtfDataset, HrtfDatasetBuilder, HrtfError, MeasuredSubject,
    PcaBasis, StereoBuffer, SubjectCoefficients,
};

// ---------------------------------------------------------------------------
// Sabotage switches (release-review verification only)
// ---------------------------------------------------------------------------

/// `ABRAS_SABOTAGE_*` values are affirmative only: exactly `"1"` or `"true"`.
/// Anything else — unset, empty, `"0"`, `"false"`, `"no"`, whitespace — leaves
/// the invariant on.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Test-only: a shipped build compiles the read out, and the stub ignores the
/// name, so a stray variable cannot perturb the cochlear model.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

#[cfg(not(test))]
#[inline]
fn sabotage_flag(_name: &str) -> bool {
    false
}

/// Skip the posterior normalisation in `record_choice`.
fn sabotage_session_normalise() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SESSION_NORMALISE")
}

// ============================================================================
// 3. Bayesian Active Personalization over Three Anatomy Scalars (BALD)
// ============================================================================

/// Personalized anthropomorphic binaural parameters optimized via A/B active learning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnatomyParams {
    /// Spherical head radius `a` in meters (`0.075 ..= 0.102`).
    pub head_radius_m: f64,
    /// Head-to-torso vertical spacing in meters (`0.22 ..= 0.34`).
    pub torso_height_m: f64,
    /// High-frequency pinna shelf tilt in dB (`-3.0 ..= +3.0`).
    pub pinna_shelf_db: f64,
}

impl Default for AnatomyParams {
    fn default() -> Self {
        Self {
            head_radius_m: 0.0875,
            torso_height_m: 0.26,
            pinna_shelf_db: 0.0,
        }
    }
}

/// Interactive Bayesian Active Personalization session over `(head_radius_m, torso_height_m, pinna_shelf_db)`.
///
/// Maintains a full discrete Bayesian posterior over a `5 × 4 × 5 = 100`-point anatomical
/// hypothesis grid, proposes maximally informative `(A, B)` pairs by maximizing expected
/// posterior Shannon entropy reduction (BALD / mutual information), updates the posterior
/// after each user A/B preference click using a smooth Bradley–Terry / logistic distance
/// likelihood, and converges in `10–15` clicks!
#[derive(Debug, Clone)]
pub struct PersonalizationSession {
    grid: Vec<AnatomyParams>,
    posterior: Vec<f64>,
    pub trial: usize,
    pub candidate_a: usize,
    pub candidate_b: usize,
    pub initial_entropy_bits: f64,
}

impl Default for PersonalizationSession {
    fn default() -> Self {
        Self::new()
    }
}

impl PersonalizationSession {
    pub fn new() -> Self {
        let head_vals = [0.076, 0.082, 0.0875, 0.093, 0.099];
        let torso_vals = [0.22, 0.255, 0.29, 0.33];
        let pinna_vals = [-2.5, -1.25, 0.0, 1.25, 2.5];

        let mut grid = Vec::with_capacity(head_vals.len() * torso_vals.len() * pinna_vals.len());
        let mut prior = Vec::with_capacity(100);
        for &h in &head_vals {
            for &t in &torso_vals {
                for &p in &pinna_vals {
                    grid.push(AnatomyParams {
                        head_radius_m: h,
                        torso_height_m: t,
                        pinna_shelf_db: p,
                    });
                    // Mild Gaussian anthropomorphic prior centered on KEMAR average.
                    let dh = (h - 0.0875) / 0.010;
                    let dt = (t - 0.26) / 0.05;
                    let dp = p / 2.2;
                    prior.push((-0.25 * (dh * dh + dt * dt + dp * dp)).exp());
                }
            }
        }
        let sum: f64 = prior.iter().sum();
        for w in &mut prior {
            *w /= sum;
        }
        let initial_entropy_bits = Self::entropy_bits_of(&prior);

        let mut session = Self {
            grid,
            posterior: prior,
            trial: 0,
            candidate_a: 0,
            candidate_b: 1,
            initial_entropy_bits,
        };
        session.select_next_pair();
        session
    }

    fn entropy_bits_of(probs: &[f64]) -> f64 {
        let mut h = 0.0_f64;
        for &p in probs {
            if p > 1e-18 {
                h -= p * p.log2();
            }
        }
        h
    }

    /// Normalized squared perceptual distance between two anatomical parameter vectors.
    #[inline]
    fn dist_sq(x: AnatomyParams, y: AnatomyParams) -> f64 {
        let dh = (x.head_radius_m - y.head_radius_m) / 0.008;
        let dt = (x.torso_height_m - y.torso_height_m) / 0.040;
        let dp = (x.pinna_shelf_db - y.pinna_shelf_db) / 1.5;
        dh * dh + dt * dt + dp * dp
    }

    /// Probability that a listener whose true anatomy is `theta` prefers candidate `a` over `b`.
    #[inline]
    fn prob_prefer_a(theta: AnatomyParams, a: AnatomyParams, b: AnatomyParams) -> f64 {
        // Closer candidate in normalized anatomical space has higher utility -> sigmoid(beta*(d_b - d_a)).
        let da = Self::dist_sq(theta, a).sqrt();
        let db = Self::dist_sq(theta, b).sqrt();
        let logit = (3.2 * (db - da)).clamp(-20.0, 20.0);
        1.0 / (1.0 + (-logit).exp())
    }

    /// Current Shannon entropy of the posterior (bits). Lower = higher confidence.
    pub fn entropy_bits(&self) -> f64 {
        Self::entropy_bits_of(&self.posterior)
    }

    /// Posterior convergence progress in `[0.0, 1.0]` based on information gain.
    pub fn confidence(&self) -> f64 {
        if self.initial_entropy_bits <= 1e-9 {
            return 1.0;
        }
        (1.0 - self.entropy_bits() / self.initial_entropy_bits).clamp(0.0, 1.0)
    }

    /// Posterior expected value (MMSE estimate) of `(head_radius_m, torso_height_m, pinna_shelf_db)`.
    pub fn posterior_mean(&self) -> AnatomyParams {
        let mut h = 0.0_f64;
        let mut t = 0.0_f64;
        let mut p = 0.0_f64;
        for (g, &w) in self.grid.iter().zip(self.posterior.iter()) {
            h += w * g.head_radius_m;
            t += w * g.torso_height_m;
            p += w * g.pinna_shelf_db;
        }
        AnatomyParams {
            head_radius_m: h,
            torso_height_m: t,
            pinna_shelf_db: p,
        }
    }

    pub fn pair_params(&self) -> (AnatomyParams, AnatomyParams) {
        (self.grid[self.candidate_a], self.grid[self.candidate_b])
    }

    /// Select the next `(A, B)` pair maximizing expected information gain (BALD):
    /// `I(y; theta | A, B) = H(E_theta[p(y|theta)]) - E_theta[H(p(y|theta))]`.
    fn select_next_pair(&mut self) {
        // Restrict the candidate pool to the top 18 posterior-mass points so pair
        // selection is exact (C(18, 2) = 153 pairs over the 100-point grid) and runs in
        // < 0.2 ms per GUI frame.
        let mut ranked: Vec<usize> = (0..self.grid.len()).collect();
        ranked.sort_by(|&i, &j| self.posterior[j].total_cmp(&self.posterior[i]));
        let pool_len = 18.min(ranked.len());
        let pool = &ranked[..pool_len];

        let mut best_ig = -1.0_f64;
        let mut best_a = pool[0];
        let mut best_b = pool[1.min(pool_len - 1)];

        let bin_ent = |p: f64| -> f64 {
            let pc = p.clamp(1e-15, 1.0 - 1e-15);
            -(pc * pc.log2() + (1.0 - pc) * (1.0 - pc).log2())
        };

        for idx_i in 0..pool_len {
            let a_i = pool[idx_i];
            let pa = self.grid[a_i];
            for &b_i in &pool[(idx_i + 1)..pool_len] {
                let pb = self.grid[b_i];
                let mut p_y1 = 0.0_f64;
                let mut exp_cond_h = 0.0_f64;
                for (k, &theta) in self.grid.iter().enumerate() {
                    let w = self.posterior[k];
                    if w < 1e-9 {
                        continue;
                    }
                    let py = Self::prob_prefer_a(theta, pa, pb);
                    p_y1 += w * py;
                    exp_cond_h += w * bin_ent(py);
                }
                let ig = bin_ent(p_y1) - exp_cond_h;
                if ig > best_ig {
                    best_ig = ig;
                    best_a = a_i;
                    best_b = b_i;
                }
            }
        }
        self.candidate_a = best_a;
        self.candidate_b = best_b;
    }

    /// Record a user preference (`prefer_a == true` if user picked A over B), apply
    /// Bayes' rule to update the posterior, and choose the next maximally informative pair.
    pub fn record_choice(&mut self, prefer_a: bool) {
        let pa = self.grid[self.candidate_a];
        let pb = self.grid[self.candidate_b];
        let mut sum = 0.0_f64;
        for (k, &theta) in self.grid.iter().enumerate() {
            let p_a = Self::prob_prefer_a(theta, pa, pb);
            let like = if prefer_a { p_a } else { 1.0 - p_a };
            self.posterior[k] *= like;
            sum += self.posterior[k];
        }
        if !sabotage_session_normalise() {
            if sum.is_finite() && sum > 0.0 {
                for w in &mut self.posterior {
                    *w /= sum;
                }
            } else {
                // The clamped likelihood floor keeps a step's sum above ~2e-9
                // for finite input, so this branch is unreachable in practice;
                // a caller must still never observe an unnormalised posterior.
                let uniform = 1.0 / self.posterior.len() as f64;
                self.posterior.fill(uniform);
            }
        }
        self.trial += 1;
        self.select_next_pair();
    }
}

// ============================================================================
// 4. Bayesian Active Personalization over Measured-HRTF Principal Components
// ============================================================================

/// How the next A/B pair is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairPolicy {
    /// Maximize expected Shannon-entropy reduction (BALD / mutual information),
    /// `I(y; theta | A, B) = H(E_theta[p(y|theta)]) - E_theta[H(p(y|theta))]`.
    Bald,
    /// Uniform random distinct pairs from a fixed seed. This is the sabotage baseline
    /// for the convergence tests, not a recommended production policy.
    Random { seed: u64 },
}

/// Deterministic SplitMix64 stream, used only by [`PairPolicy::Random`].
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() % bound as u64) as usize
    }
}

/// Bayesian active personalization over measured HRTFs.
///
/// The hypothesis space is the finite set of real subjects in an
/// [`HrtfDataset`], each represented by its per-ear principal-component coefficients
/// (typically 6–8 components). The prior is uniform over the supplied subjects, so
/// construction is explicit via [`HrtfPersonalizationSession::from_dataset`]; there is
/// no default population to fall back on.
///
/// A/B pairs are chosen by the same BALD expected-information-gain criterion as the
/// three-scalar loop: maximize `H(E[p(y|theta)]) - E[H(p(y|theta))]` over all pairs of
/// dataset subjects. The likelihood is the smooth Bradley–Terry form
/// `P(prefer A) = sigmoid(beta * (d(theta, B) - d(theta, A)))`, where `d` is the Euclidean
/// distance between standard-deviation-normalized coefficient vectors of both ears.
///
/// Trial audio is generated by [`HrtfPersonalizationSession::trial_stimuli`], which
/// convolves the probe stimulus with each candidate's HRIR reconstructed from the
/// measured-HRTF PCA model at the session's grid position.
#[derive(Debug, Clone)]
pub struct HrtfPersonalizationSession {
    dataset: HrtfDataset,
    coefficients: Vec<SubjectCoefficients>,
    /// `dist[i][j]`, the z-scored coefficient distance between subjects `i` and `j`.
    dist: Vec<Vec<f64>>,
    posterior: Vec<f64>,
    pub trial: usize,
    pub candidate_a: usize,
    pub candidate_b: usize,
    pub initial_entropy_bits: f64,
    /// Grid position index used to render trial stimuli.
    pub position: usize,
    /// Bradley–Terry slope in standard-deviation units. 2.5 is calibrated so a
    /// one-sigma difference is a strong but not deterministic preference.
    pub beta: f64,
    policy: PairPolicy,
    rng: SplitMix64,
}

impl HrtfPersonalizationSession {
    /// Build a session over `dataset`, rendering trials at `position`.
    pub fn from_dataset(dataset: HrtfDataset, position: usize) -> Result<Self, HrtfError> {
        let n = dataset.n_subjects();
        if n < 2 {
            return Err(HrtfError::TooFewSubjects(n));
        }
        if position >= dataset.n_positions() {
            return Err(HrtfError::PositionOutOfRange {
                index: position,
                len: dataset.n_positions(),
            });
        }
        let mut coefficients = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        for subject in 0..n {
            let c = dataset.coefficients(subject)?;
            z.push(dataset.z_coordinates(&c)?);
            coefficients.push(c);
        }
        let mut dist = vec![vec![0.0_f64; n]; n];
        for (i, zi) in z.iter().enumerate() {
            for (j, zj) in z.iter().enumerate() {
                dist[i][j] = z_distance(zi, zj);
            }
        }
        let prior = vec![1.0 / n as f64; n];
        let initial_entropy_bits = posterior_entropy_bits(&prior);
        let mut session = Self {
            dataset,
            coefficients,
            dist,
            posterior: prior,
            trial: 0,
            candidate_a: 0,
            candidate_b: 1,
            initial_entropy_bits,
            position,
            beta: 2.5,
            policy: PairPolicy::Bald,
            rng: SplitMix64::new(0),
        };
        session.select_next_pair();
        Ok(session)
    }

    /// Use a different pair-selection policy and immediately re-select the pair.
    pub fn with_pair_policy(mut self, policy: PairPolicy) -> Self {
        self.set_pair_policy(policy);
        self
    }

    /// Change the pair-selection policy and immediately re-select the pair.
    pub fn set_pair_policy(&mut self, policy: PairPolicy) {
        self.policy = policy;
        if let PairPolicy::Random { seed } = policy {
            self.rng = SplitMix64::new(seed);
        }
        self.select_next_pair();
    }

    pub fn policy(&self) -> PairPolicy {
        self.policy
    }

    pub fn dataset(&self) -> &HrtfDataset {
        &self.dataset
    }

    /// Current Shannon entropy of the posterior (bits). Lower = higher confidence.
    pub fn entropy_bits(&self) -> f64 {
        posterior_entropy_bits(&self.posterior)
    }

    /// Posterior convergence progress in `[0.0, 1.0]` based on information gain.
    pub fn confidence(&self) -> f64 {
        if self.initial_entropy_bits <= 1e-9 {
            return 1.0;
        }
        (1.0 - self.entropy_bits() / self.initial_entropy_bits).clamp(0.0, 1.0)
    }

    pub fn posterior(&self) -> &[f64] {
        &self.posterior
    }

    /// Current `(A, B)` subject indices.
    pub fn candidate_pair(&self) -> (usize, usize) {
        (self.candidate_a, self.candidate_b)
    }

    /// Maximum a-posteriori subject.
    pub fn map_subject(&self) -> usize {
        let mut best = 0usize;
        let mut best_weight = f64::NEG_INFINITY;
        for (i, &weight) in self.posterior.iter().enumerate() {
            if weight > best_weight {
                best_weight = weight;
                best = i;
            }
        }
        best
    }

    /// Posterior-mean coefficient vector (MMSE estimate in raw coefficient units).
    pub fn posterior_mean_coefficients(&self) -> SubjectCoefficients {
        let k = self.dataset.n_components();
        let mut left = vec![0.0_f64; k];
        let mut right = vec![0.0_f64; k];
        for (subject, &weight) in self.posterior.iter().enumerate() {
            let c = &self.coefficients[subject];
            for j in 0..k {
                left[j] += weight * c.left[j];
                right[j] += weight * c.right[j];
            }
        }
        SubjectCoefficients { left, right }
    }

    /// RMS error between the posterior-mean coefficients and a known truth, in
    /// per-component standard-deviation units over both ears.
    ///
    /// This is the tolerance metric used by the convergence test: 1.0 means the estimate
    /// is off by one population standard deviation per coefficient on average.
    pub fn coefficient_error(&self, truth: &SubjectCoefficients) -> Result<f64, HrtfError> {
        let truth_z = self.dataset.z_coordinates(truth)?;
        let mean_z = self
            .dataset
            .z_coordinates(&self.posterior_mean_coefficients())?;
        let dims = (2 * truth_z.n_components()).max(1) as f64;
        Ok(z_distance(&mean_z, &truth_z) / dims.sqrt())
    }

    /// Render the current A/B trial from the dataset model.
    ///
    /// Returns `(A, B)` stereo buffers: each is `stimulus` convolved with that
    /// candidate subject's reconstructed left and right HRIR at [`Self::position`].
    pub fn trial_stimuli(
        &self,
        stimulus: &[f64],
    ) -> Result<(StereoBuffer, StereoBuffer), HrtfError> {
        self.dataset
            .render_pair(self.candidate_a, self.candidate_b, self.position, stimulus)
    }

    fn select_next_pair(&mut self) {
        match self.policy {
            PairPolicy::Bald => self.select_bald_pair(),
            PairPolicy::Random { .. } => self.select_random_pair(),
        }
    }

    fn select_random_pair(&mut self) {
        let n = self.dataset.n_subjects();
        let a = self.rng.below(n);
        let mut b = self.rng.below(n - 1);
        if b >= a {
            b += 1;
        }
        self.candidate_a = a;
        self.candidate_b = b;
    }

    /// BALD selection over every pair of dataset subjects.
    ///
    /// Pairwise subject distances are precomputed at construction, so the inner loop is
    /// a table lookup plus a sigmoid. The cost is `O(N^3)` per selection in the worst
    /// case (uniform posterior); the posterior becomes sparse after the first answers,
    /// and the interactive use case is a subset of tens of subjects.
    fn select_bald_pair(&mut self) {
        let n = self.dataset.n_subjects();
        let bin_ent = |p: f64| -> f64 {
            let pc = p.clamp(1e-15, 1.0 - 1e-15);
            -(pc * pc.log2() + (1.0 - pc) * (1.0 - pc).log2())
        };
        let mut best_ig = f64::NEG_INFINITY;
        let mut best = (0usize, 1usize);
        for a in 0..n {
            for b in (a + 1)..n {
                let mut p_y1 = 0.0_f64;
                let mut cond_h = 0.0_f64;
                for (k, &weight) in self.posterior.iter().enumerate() {
                    if weight < 1e-12 {
                        continue;
                    }
                    let logit =
                        (self.beta * (self.dist[b][k] - self.dist[a][k])).clamp(-30.0, 30.0);
                    let py = 1.0 / (1.0 + (-logit).exp());
                    p_y1 += weight * py;
                    cond_h += weight * bin_ent(py);
                }
                let ig = bin_ent(p_y1) - cond_h;
                if ig > best_ig {
                    best_ig = ig;
                    best = (a, b);
                }
            }
        }
        self.candidate_a = best.0;
        self.candidate_b = best.1;
    }

    /// Record a user preference (`prefer_a == true` if the user picked A over B), apply
    /// Bayes' rule to the subject posterior, and choose the next pair.
    pub fn record_choice(&mut self, prefer_a: bool) {
        let a = self.candidate_a;
        let b = self.candidate_b;
        let beta = self.beta;
        let mut sum = 0.0_f64;
        for (theta, weight) in self.posterior.iter_mut().enumerate() {
            let logit = (beta * (self.dist[b][theta] - self.dist[a][theta])).clamp(-30.0, 30.0);
            let p = 1.0 / (1.0 + (-logit).exp());
            let likelihood = if prefer_a { p } else { 1.0 - p };
            *weight *= likelihood;
            sum += *weight;
        }
        if sum > 1e-300 {
            for weight in &mut self.posterior {
                *weight /= sum;
            }
        } else {
            let uniform = 1.0 / self.posterior.len() as f64;
            self.posterior.fill(uniform);
        }
        self.trial += 1;
        self.select_next_pair();
    }
}

fn z_distance(a: &SubjectCoefficients, b: &SubjectCoefficients) -> f64 {
    a.left
        .iter()
        .zip(&b.left)
        .chain(a.right.iter().zip(&b.right))
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn posterior_entropy_bits(probabilities: &[f64]) -> f64 {
    let mut entropy = 0.0_f64;
    for &p in probabilities {
        if p > 1e-18 {
            entropy -= p * p.log2();
        }
    }
    entropy
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Eq. 5 pin derived independently in Python from Hines & Harte (2012):
    /// square uniform 3x3 windows, C1 = (0.01*280)^2, C2 = (0.03*280)^2,
    /// luminance x structure, unclamped. The old Gaussian / `0.5*C2` / clamped
    /// implementation gives 0.9869481137131491 for the first fixture and 0.0
    /// for the anticorrelated one.
    #[test]
    fn cochlea_nsim_matches_hines_harte_2012_eq5() {
        let ng = |rates: Vec<Vec<f64>>| Neurogram {
            cfs_hz: (0..rates.len()).map(|i| 1_000.0 * (i + 1) as f64).collect(),
            frame_ms: 5.0,
            rates,
        };
        let a = ng(vec![
            vec![10.0, 20.0, 30.0, 20.0, 10.0],
            vec![5.0, 15.0, 25.0, 15.0, 5.0],
            vec![0.0, 10.0, 20.0, 10.0, 0.0],
            vec![8.0, 12.0, 16.0, 12.0, 8.0],
        ]);
        let b = ng(vec![
            vec![12.0, 18.0, 28.0, 22.0, 12.0],
            vec![6.0, 14.0, 22.0, 16.0, 6.0],
            vec![1.0, 9.0, 18.0, 12.0, 1.0],
            vec![7.0, 13.0, 15.0, 13.0, 7.0],
        ]);
        assert_eq!(nsim(&a, &a), 1.0, "identical neurograms must score 1.0");
        let got = nsim(&a, &b);
        assert!(
            (got - 0.992_343_348_120_729_8).abs() <= 1e-12,
            "Eq. 5 NSIM = {got:.15}, expected 0.9923433481207298"
        );

        // Anticorrelated activity: Eq. 5 is unclamped and yields a negative
        // similarity, where the old [0, 1] clamp returned 0.
        let anti_a = ng(vec![vec![0.0, 200.0, 0.0, 200.0, 0.0]; 4]);
        let anti_b = ng(vec![vec![200.0, 0.0, 200.0, 0.0, 200.0]; 4]);
        let got = nsim(&anti_a, &anti_b);
        assert!(
            (got - (-0.787_468_649_071_140_3)).abs() <= 1e-12,
            "anticorrelated Eq. 5 NSIM = {got:.15}, expected -0.7874686490711403"
        );
    }

    #[test]
    fn cochlea_nsim_is_unity_for_identical_and_detects_degradation() {
        let fs = 48_000u32;
        let n = 4800; // 100 ms
        let mut ref_sig = vec![0.0_f64; n];
        let mut dist_sig = vec![0.0_f64; n];
        for i in 0..n {
            let t = (i as f64) / (fs as f64);
            let s = 0.25 * (2.0 * PI * 440.0 * t).sin()
                + 0.18 * (2.0 * PI * 1_650.0 * t).sin()
                + 0.12 * (2.0 * PI * 4_200.0 * t).sin();
            ref_sig[i] = s;
            // Heavy nonlinear clipping + high-frequency loss
            dist_sig[i] = (s * 4.0).tanh() * 0.25 - 0.12 * (2.0 * PI * 4_200.0 * t).sin();
        }
        let ng_ref = compute_neurogram(&ref_sig, fs, 24);
        let ng_same = compute_neurogram(&ref_sig, fs, 24);
        let ng_dist = compute_neurogram(&dist_sig, fs, 24);

        let s_same = nsim(&ng_ref, &ng_same);
        let s_dist = nsim(&ng_ref, &ng_dist);
        eprintln!("ZBC neurogram NSIM: identical={s_same:.12} distorted={s_dist:.12}");
        assert!(
            (s_same - 1.0).abs() < 1e-12,
            "identical neurogram NSIM must be 1.0, got {s_same}"
        );
        // Re-pinned under Hines & Harte (2012) Eq. 5 (square window, C2,
        // unclamped): heavy clipping plus HF loss measures 0.314013857599 here.
        assert!(
            (s_dist - 0.314_013_857_599).abs() < 1e-6,
            "degraded signal NSIM = {s_dist:.12}, expected 0.314013857599"
        );
        assert!(
            s_dist < 0.92,
            "degraded signal should still reduce NSIM below the old 0.92 sanity gate, got {s_dist:.4}"
        );
    }

    #[test]
    fn externalization_ranks_template_above_in_head_delta() {
        let fs = 48_000u32;
        // The model's own externalized template (30-degree source, 2 m): the reference
        // condition that must receive the maximum Eq. 10 rating.
        let (tpl_l, tpl_r) =
            crate::externalization::externalization_template_ir(4096, fs as f64, 30.0);
        let e_tpl = baumgartner_majdak_externalization(&tpl_l, &tpl_r, fs);

        // Dry inside-head diotic impulse: flat spectrum, zero IID, zero reflections.
        let mut dry_l = vec![0.0_f64; 4096];
        let mut dry_r = vec![0.0_f64; 4096];
        dry_l[240] = 1.0;
        dry_r[240] = 1.0;
        let e_dry = baumgartner_majdak_externalization(&dry_l, &dry_r, fs);

        assert!(
            e_tpl.score > 0.90,
            "externalized template must score > 0.90, got {:.3}",
            e_tpl.score
        );
        // Measured dry in-head score with the AMT joint WSM sensitivities
        // (S = [0.20029, 0.51084]) is 0.652: the built-in pinna-free template's MSS error
        // is only ~0.041, so this leg consumes the shared 0.68 TEMPLATE_LIMITED gate
        // (see EXT_TEMPLATE_LIMITED_DRY_GATE's doc) instead of the stale 0.60 literal.
        let dry_gate = crate::externalization::EXT_TEMPLATE_LIMITED_DRY_GATE;
        assert!(
            e_dry.score < dry_gate,
            "dry mono impulse should score below the TEMPLATE_LIMITED gate ({dry_gate:.2}), got {:.3}",
            e_dry.score
        );
        assert!(
            e_tpl.score > e_dry.score + 0.30,
            "template ({:.3}) must beat dry in-head ({:.3})",
            e_tpl.score,
            e_dry.score
        );
    }

    #[test]
    fn bayesian_active_personalization_converges_within_12_clicks() {
        let truth = AnatomyParams {
            head_radius_m: 0.093,
            torso_height_m: 0.29,
            pinna_shelf_db: 1.25,
        };
        let mut sess = PersonalizationSession::new();
        let h0 = sess.entropy_bits();
        for _ in 0..12 {
            let (a, b) = sess.pair_params();
            // Independent L1 oracle: deliberately does not call PersonalizationSession::dist_sq,
            // so the test cannot pass by sharing the model's own likelihood geometry.
            let err = |x: AnatomyParams| -> f64 {
                (x.head_radius_m - truth.head_radius_m).abs() / 0.010
                    + (x.torso_height_m - truth.torso_height_m).abs() / 0.045
                    + 0.5 * (x.pinna_shelf_db - truth.pinna_shelf_db).abs() / 1.8
            };
            sess.record_choice(err(a) < err(b));
        }
        let h12 = sess.entropy_bits();
        let est = sess.posterior_mean();
        assert!(
            h12 < h0 * 0.45,
            "posterior entropy failed to drop substantially: h0={h0:.2}, h12={h12:.2}"
        );
        assert!(
            (est.head_radius_m - truth.head_radius_m).abs() < 0.005,
            "head_radius did not converge: est={:.4}, truth={:.4}",
            est.head_radius_m,
            truth.head_radius_m
        );
        assert!(
            (est.torso_height_m - truth.torso_height_m).abs() < 0.025,
            "torso_height did not converge: est={:.4}, truth={:.4}",
            est.torso_height_m,
            truth.torso_height_m
        );
        assert!(
            (est.pinna_shelf_db - truth.pinna_shelf_db).abs() < 0.8,
            "pinna_shelf did not converge: est={:.2}, truth={:.2}",
            est.pinna_shelf_db,
            truth.pinna_shelf_db
        );
    }

    // ========================================================================
    // Measured-HRTF personalization
    // ========================================================================

    use crate::hrtf_dataset::{Direction, Ear, EarSymmetry, HrtfDatasetBuilder};

    const HRTF_POS: usize = 2;
    const HRTF_TAPS: usize = 8;
    const HRTF_FEATURES: usize = HRTF_POS * HRTF_TAPS;
    const HRTF_COMPONENTS: usize = 4;
    const HRTF_TRIALS: usize = 10;

    fn hrtf_dct_basis(n: usize, count: usize, first: usize) -> Vec<Vec<f64>> {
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

    fn hrtf_features(mean: &[f64], basis: &[Vec<f64>], coefficients: &[f64]) -> Vec<f64> {
        let mut x = mean.to_vec();
        for (c, u) in coefficients.iter().zip(basis.iter()) {
            for (xk, uk) in x.iter_mut().zip(u.iter()) {
                *xk += c * uk;
            }
        }
        x
    }

    fn hrtf_hrirs(flat: &[f64]) -> Vec<Vec<f64>> {
        flat.chunks(HRTF_TAPS).map(<[f64]>::to_vec).collect()
    }

    fn hrtf_dist_sq(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    /// 81 subjects on a 3^4 coefficient grid, plus a truth HRIR inside the same basis.
    /// The truth sits near the +,+ corner so a broad posterior (population mean = 0)
    /// is far from it in coefficient space; otherwise a symmetric grid would make a
    /// completely uninformative posterior look accurate.
    fn hrtf_grid_dataset() -> (HrtfDataset, Vec<f64>, Vec<f64>) {
        let left_basis = hrtf_dct_basis(HRTF_FEATURES, HRTF_COMPONENTS, 0);
        let right_basis = hrtf_dct_basis(HRTF_FEATURES, HRTF_COMPONENTS, 2);
        let left_mean: Vec<f64> = (0..HRTF_FEATURES)
            .map(|k| 0.3 * (-(k as f64) / 5.0).exp() - 0.01)
            .collect();
        let right_mean: Vec<f64> = (0..HRTF_FEATURES)
            .map(|k| 0.3 * (-(k as f64) / 5.0).exp() + 0.01)
            .collect();
        let positions = vec![Direction::new(0.0, 0.0), Direction::new(90.0, 0.0)];
        let mut builder = HrtfDatasetBuilder::new(EarSymmetry::Independent);
        for index in 0..81 {
            let mut digits = index;
            let mut coefficients = vec![0.0_f64; HRTF_COMPONENTS];
            for c in &mut coefficients {
                *c = (digits % 3) as f64 - 1.0;
                digits /= 3;
            }
            let left = hrtf_features(&left_mean, &left_basis, &coefficients);
            let right = hrtf_features(&right_mean, &right_basis, &coefficients);
            builder
                .push_subject(
                    format!("P{index:03}"),
                    &positions,
                    48_000,
                    &hrtf_hrirs(&left),
                    &hrtf_hrirs(&right),
                )
                .unwrap();
        }
        let dataset = builder.finish(HRTF_COMPONENTS).unwrap();
        let truth = [1.18, -0.85, 0.62, 0.91];
        let truth_left = hrtf_features(&left_mean, &left_basis, &truth);
        let truth_right = hrtf_features(&right_mean, &right_basis, &truth);
        (dataset, truth_left, truth_right)
    }

    #[test]
    fn hrtf_bald_personalization_converges_and_beats_random() {
        let (dataset, truth_left, truth_right) = hrtf_grid_dataset();
        let truth_coefficients = dataset
            .project_hrirs(&hrtf_hrirs(&truth_left), &hrtf_hrirs(&truth_right))
            .unwrap();

        // Independent oracle: HRIR-domain MSE, deliberately not the session's
        // z-scored coefficient distance.
        let candidate_features: Vec<(Vec<f64>, Vec<f64>)> = (0..dataset.n_subjects())
            .map(|subject| {
                (
                    dataset.reconstruct_features(subject, Ear::Left).unwrap(),
                    dataset.reconstruct_features(subject, Ear::Right).unwrap(),
                )
            })
            .collect();
        let error_of = |subject: usize| -> f64 {
            let (left, right) = &candidate_features[subject];
            hrtf_dist_sq(left, &truth_left) + hrtf_dist_sq(right, &truth_right)
        };
        let mut expected_nearest = 0usize;
        let mut expected_error = f64::INFINITY;
        for subject in 0..dataset.n_subjects() {
            let error = error_of(subject);
            if error < expected_error {
                expected_error = error;
                expected_nearest = subject;
            }
        }

        let mut bald = HrtfPersonalizationSession::from_dataset(dataset.clone(), 0).unwrap();
        for _ in 0..HRTF_TRIALS {
            let (a, b) = bald.candidate_pair();
            bald.record_choice(error_of(a) < error_of(b));
        }
        let bald_error = bald.coefficient_error(&truth_coefficients).unwrap();
        let bald_entropy = bald.entropy_bits();
        let bald_map = bald.map_subject();

        let mut random_errors = Vec::new();
        let mut random_entropies = Vec::new();
        let mut random_map_hits = 0usize;
        const RANDOM_SEEDS: u64 = 8;
        for seed in 0..RANDOM_SEEDS {
            let mut random = HrtfPersonalizationSession::from_dataset(dataset.clone(), 0)
                .unwrap()
                .with_pair_policy(PairPolicy::Random { seed });
            for _ in 0..HRTF_TRIALS {
                let (a, b) = random.candidate_pair();
                random.record_choice(error_of(a) < error_of(b));
            }
            random_errors.push(random.coefficient_error(&truth_coefficients).unwrap());
            random_entropies.push(random.entropy_bits());
            if random.map_subject() == expected_nearest {
                random_map_hits += 1;
            }
        }
        let random_error = random_errors.iter().sum::<f64>() / random_errors.len() as f64;
        let random_entropy = random_entropies.iter().sum::<f64>() / random_entropies.len() as f64;
        let random_min = random_errors.iter().copied().fold(f64::INFINITY, f64::min);
        let random_max = random_errors
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        eprintln!(
            "HRTF BALD after {HRTF_TRIALS} trials: z-RMS error {bald_error:.4}, \
             entropy {bald_entropy:.2} bits, MAP subject {bald_map} (oracle {expected_nearest}); \
             random ({RANDOM_SEEDS} seeds): mean z-RMS error {random_error:.4} [{random_min:.4}, {random_max:.4}], \
             mean entropy {random_entropy:.2} bits, MAP hits {random_map_hits}/{RANDOM_SEEDS}"
        );

        assert!(
            bald_error < 0.35,
            "BALD did not reach the coefficient tolerance: {bald_error:.4}"
        );
        assert_eq!(
            bald_map, expected_nearest,
            "BALD did not identify the nearest measured subject"
        );
        assert!(
            bald_entropy < 1.5,
            "BALD posterior entropy stayed high: {bald_entropy:.2} bits"
        );
        // Random pairs still update the same posterior, but in the same budget they do
        // not concentrate as far: average posterior entropy stays several bits higher
        // and the average coefficient error misses the stated tolerance. Individual
        // seeds vary (a broad posterior sometimes interpolates close to the truth), so
        // the sabotage claim is on the average plus the entropy gap, not every seed.
        assert!(
            random_entropy > bald_entropy + 1.0,
            "random pair selection reduced entropy as far as BALD: {random_entropy:.2} vs {bald_entropy:.2}"
        );
        assert!(
            random_error > 0.35,
            "random pair selection met the coefficient tolerance on average: {random_error:.4}"
        );
        assert!(
            random_error > bald_error,
            "random pair selection matched BALD's coefficient error: {random_error:.4} vs {bald_error:.4}"
        );
    }

    #[test]
    fn hrtf_trial_stimuli_are_rendered_from_the_dataset_model() {
        let (dataset, _, _) = hrtf_grid_dataset();
        let session = HrtfPersonalizationSession::from_dataset(dataset.clone(), 1).unwrap();
        let stimulus = [0.5, -0.25, 0.125, 0.0];
        let (a, b) = session.trial_stimuli(&stimulus).unwrap();
        let expected_a = dataset
            .render_position(session.candidate_a, 1, &stimulus)
            .unwrap();
        let expected_b = dataset
            .render_position(session.candidate_b, 1, &stimulus)
            .unwrap();
        assert_eq!(a, expected_a);
        assert_eq!(b, expected_b);
        assert_ne!(a, b);

        let hrir = dataset
            .subject_hrir_at(session.candidate_a, Ear::Left, 1)
            .unwrap();
        let mut manual = vec![0.0_f64; stimulus.len() + hrir.len() - 1];
        for (i, &x) in stimulus.iter().enumerate() {
            for (j, &h) in hrir.iter().enumerate() {
                manual[i + j] += x * h;
            }
        }
        assert_eq!(a.left, manual);
        assert_eq!(
            dataset
                .coefficients(session.candidate_a)
                .unwrap()
                .left
                .len(),
            dataset.n_components()
        );
    }

    #[test]
    fn hrtf_personalization_is_deterministic() {
        let (dataset, _, _) = hrtf_grid_dataset();
        let mut first = HrtfPersonalizationSession::from_dataset(dataset.clone(), 0).unwrap();
        let mut second = HrtfPersonalizationSession::from_dataset(dataset, 0).unwrap();
        for trial in 0..6 {
            assert_eq!(first.candidate_pair(), second.candidate_pair());
            assert_eq!(first.posterior(), second.posterior());
            let choice = trial % 2 == 0;
            first.record_choice(choice);
            second.record_choice(choice);
        }
        assert_eq!(
            first.posterior_mean_coefficients(),
            second.posterior_mean_coefficients()
        );

        let (dataset, _, _) = hrtf_grid_dataset();
        let left = HrtfPersonalizationSession::from_dataset(dataset.clone(), 0)
            .unwrap()
            .with_pair_policy(PairPolicy::Random { seed: 7 });
        let right = HrtfPersonalizationSession::from_dataset(dataset, 0)
            .unwrap()
            .with_pair_policy(PairPolicy::Random { seed: 7 });
        assert_eq!(left.candidate_pair(), right.candidate_pair());
    }

    /// Four subjects with distinct coefficient signatures on a shared grid; subject 3
    /// is the truth. One component per DCT frequency keeps the set's rank at three
    /// (four subjects minus the mean).
    fn hrtf_four_subject_dataset() -> (HrtfDataset, usize) {
        let basis = hrtf_dct_basis(HRTF_FEATURES, HRTF_COMPONENTS, 0);
        let mean: Vec<f64> = (0..HRTF_FEATURES)
            .map(|k| 0.2 * (-(k as f64) / 4.0).exp())
            .collect();
        let positions = vec![Direction::new(0.0, 0.0), Direction::new(45.0, 10.0)];
        let coefficients = [
            [-1.5, 0.4, -0.3, 0.2],
            [-0.5, -0.4, 0.3, -0.2],
            [0.5, 0.4, -0.3, 0.2],
            [1.5, -0.4, 0.3, -0.2],
        ];
        let mut builder = HrtfDatasetBuilder::new(EarSymmetry::Independent);
        for (subject, signature) in coefficients.iter().enumerate() {
            let features = hrtf_features(&mean, &basis, signature);
            let hrirs = hrtf_hrirs(&features);
            builder
                .push_subject(
                    format!("four-{subject}"),
                    &positions,
                    48_000,
                    &hrirs,
                    &hrirs,
                )
                .unwrap();
        }
        (builder.finish(HRTF_COMPONENTS - 1).unwrap(), 3)
    }

    #[test]
    fn hrtf_four_subject_session_recovers_the_subject_and_confidence() {
        let (dataset, truth) = hrtf_four_subject_dataset();
        let truth_coefficients = dataset.coefficients(truth).unwrap();
        let truth_z = dataset.z_coordinates(&truth_coefficients).unwrap();
        let error_of = |subject: usize| {
            let z = dataset
                .z_coordinates(&dataset.coefficients(subject).unwrap())
                .unwrap();
            dataset.coefficient_distance(&z, &truth_z).unwrap()
        };

        let mut session = HrtfPersonalizationSession::from_dataset(dataset.clone(), 0).unwrap();
        assert_eq!(
            session.confidence(),
            0.0,
            "a uniform posterior has zero convergence confidence"
        );
        for _ in 0..8 {
            let (a, b) = session.candidate_pair();
            assert_ne!(a, b);
            session.record_choice(error_of(a) < error_of(b));
        }
        let map = session.map_subject();
        let confidence = session.confidence();
        let truth_weight = session.posterior()[truth];
        let error = session.coefficient_error(&truth_coefficients).unwrap();
        eprintln!(
            "4-subject session: MAP {map} (truth {truth}), confidence {confidence:.4}, \
             posterior weight {truth_weight:.4}, z-RMS error {error:.4}"
        );
        assert_eq!(map, truth, "the session did not recover the true subject");
        assert!(
            confidence > 0.8,
            "confidence stayed low after 8 trials: {confidence:.4}"
        );
        assert!(
            truth_weight > 0.9,
            "posterior did not concentrate on the truth: {truth_weight:.4}"
        );
        assert!(error < 0.25, "posterior-mean error stayed high: {error:.4}");
    }

    #[test]
    fn hrtf_trial_stimuli_are_deterministic_across_calls_and_sessions() {
        let (dataset, _) = hrtf_four_subject_dataset();
        let stimulus = [0.5, -0.25, 0.125, 0.0, 0.0625];
        let session = HrtfPersonalizationSession::from_dataset(dataset.clone(), 1).unwrap();
        let first = session.trial_stimuli(&stimulus).unwrap();
        let second = session.trial_stimuli(&stimulus).unwrap();
        assert_eq!(first, second, "trial_stimuli changed between calls");
        let other = HrtfPersonalizationSession::from_dataset(dataset, 1).unwrap();
        assert_eq!(
            first,
            other.trial_stimuli(&stimulus).unwrap(),
            "trial_stimuli changed between identical sessions"
        );
        let expected_len = stimulus.len() + session.dataset().n_taps() - 1;
        assert_eq!(first.0.left.len(), expected_len);
        assert_eq!(first.1.right.len(), expected_len);
        assert_ne!(
            first.0, first.1,
            "the two candidates rendered the same audio"
        );
    }

    /// Every choice leaves the posterior a proper distribution: weights finite,
    /// non-negative and summing to one.
    #[test]
    fn session_posterior_stays_normalised_across_choices() {
        let mut session = PersonalizationSession::new();
        let mut rng = SplitMix64::new(0x5EED);
        for trial in 0..12 {
            session.record_choice(rng.next_u64() & 1 == 0);
            let total: f64 = session.posterior.iter().sum();
            assert!(
                (total - 1.0).abs() < 1e-9,
                "posterior sums to {total} after {} choices",
                trial + 1
            );
            assert!(
                session.posterior.iter().all(|w| w.is_finite() && *w >= 0.0),
                "posterior weights must stay finite and non-negative"
            );
            assert!(
                (0.0..=1.0).contains(&session.confidence()),
                "confidence left [0, 1]"
            );
        }
    }

    /// `ABRAS_SABOTAGE_*` switches are affirmative only.
    #[test]
    fn sabotage_switches_require_an_explicit_affirmative() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
            Some("TRUE"),
        ] {
            assert!(
                !sabotage_flag_enabled(value),
                "{value:?} must not enable a sabotage switch"
            );
        }
        for value in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_enabled(value),
                "{value:?} must enable a sabotage switch"
            );
        }
    }
}

//! SOFA (AES69) file I/O for the `SimpleFreeFieldHRIR` convention.
//!
//! SOFA files are HDF5 containers following the AES69 layout conventions. The
//! workspace has no HDF5 dependency, so this module carries its own reader for
//! the subset of the HDF5 file format that SOFA files use, plus a writer that
//! emits a conservative classic (superblock v0, object header v1) HDF5 file:
//!
//! * superblock versions 0, 1, 2 and 3 (reading), version 0 (writing);
//! * object headers v1 and v2, including continuation blocks;
//! * old-style groups (symbol table + local heap + v1 B-tree) and new-style
//!   groups (compact link messages, or dense links through a fractal heap and a
//!   v2 B-tree);
//! * compact and dense attributes;
//! * dataspace v1/v2, datatypes fixed-point/float/string, and compact,
//!   contiguous and chunked data layouts;
//! * the HDF5 shuffle (filter id 2) and deflate/zlib (filter id 1) chunk
//!   filters, decoded in reverse pipeline order;
//! * fractal heap direct-block roots and depth-zero v2 B-trees (the shape every
//!   ordinary SOFA file uses for its handful of links and attributes).
//!
//! Deliberately rejected with a clear error rather than guessed at: chunk
//! filters other than shuffle and deflate (fletcher32, szip, n-bit,
//! scale-offset), fractal heaps whose root is an indirect block, v2 B-trees
//! deeper than one node, shared object-header messages and global heaps
//! (variable-length data). None of those occur in the SOFA files this project
//! reads or writes.
//!
//! The typed API is [`SimpleFreeFieldHrir`]: `m` measurements × `r` receivers ×
//! `n` samples, stored measurement-major exactly as `Data.IR` is laid out in
//! the file. Reading validates the declared dimensions against the actual
//! arrays (including the netCDF4 dimension-scale datasets `M`, `R` and `N` when
//! present) so a corrupted or mislabeled file fails instead of silently
//! producing a permuted HRIR set.

use crate::atmosphere::AtmosphereCfg;
use crate::bem::FmmBemSolver;
use crate::error::{Error, Result};
use crate::fft::{Complex, FftPlan, minimum_phase_spectrum};
use crate::hptf::fec::FecPrior;
use std::collections::BTreeMap;
use std::path::Path;

pub const SOFA_CONVENTIONS: &str = "SimpleFreeFieldHRIR";
pub const SOFA_CONVENTIONS_VERSION: &str = "1.2";
pub const SOFA_VERSION: &str = "2.1";

/// Global string metadata from the root group of a SOFA file.
///
/// Fields that the convention marks optional are empty when absent. Attributes
/// this crate does not model are preserved in [`Self::extra`] as long as they
/// decode as scalar strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SofaMetadata {
    pub conventions: String,
    pub version: String,
    pub sofa_conventions: String,
    pub sofa_conventions_version: String,
    pub data_type: String,
    pub room_type: String,
    pub title: String,
    pub database_name: String,
    pub listener_short_name: String,
    pub organization: String,
    pub author_contact: String,
    pub license: String,
    pub date_created: String,
    pub date_modified: String,
    pub origin: String,
    pub references: String,
    pub comment: String,
    pub history: String,
    pub application_name: String,
    pub application_version: String,
    pub api_name: String,
    pub api_version: String,
    /// Optional `SourceName` attribute (scalar string).
    pub source_name: Option<String>,
    /// Optional `ReceiverName` attribute (scalar string).
    pub receiver_name: Option<String>,
    /// Additional scalar-string root attributes, keyed by attribute name.
    pub extra: BTreeMap<String, String>,
}

impl Default for SofaMetadata {
    fn default() -> Self {
        Self {
            conventions: "SOFA".to_string(),
            version: SOFA_VERSION.to_string(),
            sofa_conventions: SOFA_CONVENTIONS.to_string(),
            sofa_conventions_version: SOFA_CONVENTIONS_VERSION.to_string(),
            data_type: "FIR".to_string(),
            room_type: "free field".to_string(),
            title: String::new(),
            database_name: String::new(),
            listener_short_name: String::new(),
            organization: String::new(),
            author_contact: String::new(),
            license: "No license provided, ask the author for permission".to_string(),
            date_created: String::new(),
            date_modified: String::new(),
            origin: String::new(),
            references: String::new(),
            comment: String::new(),
            history: String::new(),
            application_name: String::new(),
            application_version: String::new(),
            api_name: String::new(),
            api_version: String::new(),
            source_name: None,
            receiver_name: None,
            extra: BTreeMap::new(),
        }
    }
}

/// `Type` and `Units` attributes attached to the coordinate datasets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PositionMetadata {
    pub listener_type: String,
    pub listener_units: String,
    pub listener_view_type: String,
    pub listener_view_units: String,
    pub source_type: String,
    pub source_units: String,
    pub source_view_type: String,
    pub source_view_units: String,
    pub receiver_type: String,
    pub receiver_units: String,
    pub emitter_type: String,
    pub emitter_units: String,
}

impl Default for PositionMetadata {
    fn default() -> Self {
        Self {
            listener_type: "cartesian".to_string(),
            listener_units: "metre".to_string(),
            listener_view_type: "cartesian".to_string(),
            listener_view_units: "metre".to_string(),
            source_type: "spherical".to_string(),
            source_units: "degree, degree, metre".to_string(),
            source_view_type: "cartesian".to_string(),
            source_view_units: "metre".to_string(),
            receiver_type: "cartesian".to_string(),
            receiver_units: "metre".to_string(),
            emitter_type: "cartesian".to_string(),
            emitter_units: "metre".to_string(),
        }
    }
}

/// Optional `Normalization` dataset and its descriptive attributes.
#[derive(Clone, Debug, PartialEq)]
pub struct Normalization {
    pub method: f64,
    pub description: Option<String>,
    pub references: Option<String>,
    pub uri: Option<String>,
}

/// A `SimpleFreeFieldHRIR` SOFA record.
///
/// `ir` is measurement-major: element `(m, r, n)` lives at
/// `(m * r + r_idx) * n + n_idx`, matching `Data.IR` dimensions `[M, R, N]`.
/// `delay_samples` is `[M, R]` (a file that stores `[1, R]` is broadcast across
/// measurements on read). The listener vectors keep the stored first dimension,
/// which is either `1` or `m` in valid files.
#[derive(Clone, Debug, PartialEq)]
pub struct SimpleFreeFieldHrir {
    pub metadata: SofaMetadata,
    pub m: usize,
    pub r: usize,
    pub n: usize,
    /// Sampling rate in hertz. `Data.SamplingRate` may be stored as a single
    /// value or one value per measurement; all values must agree.
    pub sampling_rate_hz: f64,
    pub ir: Vec<f64>,
    pub delay_samples: Vec<f64>,
    pub source_position: Vec<[f64; 3]>,
    pub receiver_position: Vec<[f64; 3]>,
    pub listener_position: Vec<[f64; 3]>,
    pub listener_view: Vec<[f64; 3]>,
    pub listener_up: Vec<[f64; 3]>,
    pub source_view: Option<Vec<[f64; 3]>>,
    pub source_up: Option<Vec<[f64; 3]>>,
    pub emitter_position: Option<Vec<[f64; 3]>>,
    pub position_metadata: PositionMetadata,
    pub normalization: Option<Normalization>,
}

impl SimpleFreeFieldHrir {
    /// Borrow one measurement's block of `r × n` samples.
    pub fn measurement(&self, m: usize) -> Option<&[f64]> {
        if m >= self.m {
            return None;
        }
        let start = m * self.r * self.n;
        self.ir.get(start..start + self.r * self.n)
    }

    /// Borrow one receiver's `n` samples for one measurement.
    pub fn response(&self, m: usize, r: usize) -> Option<&[f64]> {
        if m >= self.m || r >= self.r {
            return None;
        }
        let start = (m * self.r + r) * self.n;
        self.ir.get(start..start + self.n)
    }

    /// Check the shape invariants the writer relies on.
    pub fn validate(&self) -> Result<()> {
        if self.m == 0 || self.r == 0 || self.n == 0 {
            return Err(sofa_err(format!(
                "dimensions must all be non-zero, got M={} R={} N={}",
                self.m, self.r, self.n
            )));
        }
        let want_ir = self
            .m
            .checked_mul(self.r)
            .and_then(|v| v.checked_mul(self.n))
            .ok_or_else(|| sofa_err("M*R*N overflows usize"))?;
        if self.ir.len() != want_ir {
            return Err(sofa_err(format!(
                "Data.IR has {} samples, expected M*R*N = {}*{}*{} = {}",
                self.ir.len(),
                self.m,
                self.r,
                self.n,
                want_ir
            )));
        }
        if self.delay_samples.len() != self.m * self.r {
            return Err(sofa_err(format!(
                "Data.Delay has {} values, expected M*R = {}",
                self.delay_samples.len(),
                self.m * self.r
            )));
        }
        if self.source_position.len() != self.m {
            return Err(sofa_err(format!(
                "SourcePosition has {} rows, expected M = {}",
                self.source_position.len(),
                self.m
            )));
        }
        if self.receiver_position.len() != self.r {
            return Err(sofa_err(format!(
                "ReceiverPosition has {} rows, expected R = {}",
                self.receiver_position.len(),
                self.r
            )));
        }
        for (name, len) in [
            ("ListenerPosition", self.listener_position.len()),
            ("ListenerView", self.listener_view.len()),
            ("ListenerUp", self.listener_up.len()),
        ] {
            if len != 1 && len != self.m {
                return Err(sofa_err(format!(
                    "{name} has {len} rows; the convention allows 1 or M = {}",
                    self.m
                )));
            }
        }
        for (name, rows) in [
            ("SourceView", self.source_view.as_ref()),
            ("SourceUp", self.source_up.as_ref()),
            ("EmitterPosition", self.emitter_position.as_ref()),
        ] {
            if let Some(rows) = rows
                && rows.len() != 1
                && rows.len() != self.m
            {
                return Err(sofa_err(format!(
                    "{name} has {} rows; the convention allows 1 or M = {}",
                    rows.len(),
                    self.m
                )));
            }
        }
        if !self.sampling_rate_hz.is_finite() || self.sampling_rate_hz <= 0.0 {
            return Err(sofa_err(format!(
                "Data.SamplingRate must be finite and positive, got {}",
                self.sampling_rate_hz
            )));
        }
        // `Normalization.method` is a numeric code; the writer refuses a
        // non-finite one, and a file carrying NaN/Inf is malformed.
        if let Some(normalization) = &self.normalization
            && !normalization.method.is_finite()
            && !sabotage_normalization_nan_accept()
        {
            return Err(sofa_err(format!(
                "Normalization.method must be finite, got {}",
                normalization.method
            )));
        }
        if let Some(bad) = self.ir.iter().position(|v| !v.is_finite()) {
            return Err(sofa_err(format!("Data.IR[{bad}] is not finite")));
        }
        if let Some(bad) = self.delay_samples.iter().position(|v| !v.is_finite()) {
            return Err(sofa_err(format!("Data.Delay[{bad}] is not finite")));
        }
        for (name, rows) in [
            ("SourcePosition", &self.source_position),
            ("ReceiverPosition", &self.receiver_position),
            ("ListenerPosition", &self.listener_position),
            ("ListenerView", &self.listener_view),
            ("ListenerUp", &self.listener_up),
        ] {
            check_positions(name, rows)?;
        }
        for (name, rows) in [
            ("SourceView", self.source_view.as_ref()),
            ("SourceUp", self.source_up.as_ref()),
            ("EmitterPosition", self.emitter_position.as_ref()),
        ] {
            if let Some(rows) = rows {
                check_positions(name, rows)?;
            }
        }
        if self.metadata.conventions != "SOFA" {
            return Err(sofa_err(format!(
                "Conventions must be \"SOFA\", got {:?}",
                self.metadata.conventions
            )));
        }
        if self.metadata.sofa_conventions != SOFA_CONVENTIONS {
            return Err(sofa_err(format!(
                "SOFAConventions must be {SOFA_CONVENTIONS:?}, got {:?}",
                self.metadata.sofa_conventions
            )));
        }
        // The reader refuses a non-"FIR" DataType for SimpleFreeFieldHRIR; the writer
        // must not mint a file its own reader rejects. An empty value stays accepted
        // for byte-faithful roundtrips of the reader's legacy tolerance.
        // Sabotage `ABRAS_SABOTAGE_SOFA_DATATYPE_ACCEPT=1` restores the write/read
        // disagreement.
        if !self.metadata.data_type.is_empty()
            && self.metadata.data_type != "FIR"
            && !sabotage_datatype_accept()
        {
            return Err(sofa_err(format!(
                "DataType is {:?}, but SimpleFreeFieldHRIR requires \"FIR\"",
                self.metadata.data_type
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ITD individualization
// ---------------------------------------------------------------------------

/// Smallest accepted ITD scale ratio `r_eff_target / r_eff_source`.
///
/// A ratio outside [`ITD_SCALE_RATIO_MIN`]`..=`[`ITD_SCALE_RATIO_MAX`] is a
/// units error or a mistyped radius far more often than a real anthropometric
/// difference, so the customization refuses it instead of silently producing
/// an implausible ITD.
pub const ITD_SCALE_RATIO_MIN: f64 = 0.5;

/// Largest accepted ITD scale ratio; see [`ITD_SCALE_RATIO_MIN`].
pub const ITD_SCALE_RATIO_MAX: f64 = 2.0;

/// `ABRAS_SABOTAGE_ITD_ONE_SIDED=1` restores the pre-fix one-sided anchor
/// (leading ear pinned at sample 0, only the lagging ear delayed) so the
/// symmetric-pre-delay contract can be shown red. Form C (policy §1.3): the
/// exercising test lives in the integration contract
/// `tests/itd_customize_contract.rs`, which links this library without
/// `cfg(test)`, so that contract run must pass `--features test-support`.
/// Cached once per process (the variable is set before the test binary
/// starts); only an explicit `1`/`true` enables it; the shipped twin is `false`.
#[cfg(any(test, feature = "test-support"))]
fn itd_one_sided_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_ITD_ONE_SIDED")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped ITD always uses the symmetric pre-delay.
#[cfg(not(any(test, feature = "test-support")))]
fn itd_one_sided_sabotage() -> bool {
    false
}

/// Scale one binaural pair's interaural time difference by `ratio`.
///
/// The pinna spectrum is preserved: each ear is decomposed into its
/// minimum-phase spectrum (magnitude equal bin for bin to the input), the input
/// ITD is measured with [`crate::localization::estimate_itd_seconds`], and the
/// signed ITD is applied as a symmetric causal pre-delay. Both ears carry a
/// common `t0` offset and the scaled ITD is split evenly around it
/// (`delay_left = t0 + ratio*itd/2`, `delay_right = t0 - ratio*itd/2`), so
/// `delay_left - delay_right = ratio*itd` exactly and each ear's arrival time
/// varies smoothly with azimuth instead of pinning the leading ear at sample 0
/// (a V-kink at frontal incidence). The fractional phase-ramp delays keep the
/// pre-ringing in causal headroom: `t0 = max(32, ratio*|itd|/2 + 8)` samples
/// guarantees the leading ear arrives at least 8 samples after the start of the
/// IR. The measurement's common propagation delay is removed by the
/// minimum-phase decomposition, as in any minimum-phase HRTF representation.
///
/// Both ears must have the same non-zero length and finite samples; `ratio`
/// must be finite and inside [`ITD_SCALE_RATIO_MIN`]`..=`[`ITD_SCALE_RATIO_MAX`].
/// The outputs have the same length as the inputs (the minimum-phase tail that
/// falls beyond that window is dropped).
pub fn scale_hrir_itd(
    left: &[f64],
    right: &[f64],
    sample_rate_hz: f64,
    ratio: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if left.len() != right.len() || left.is_empty() {
        return Err(sofa_err(format!(
            "HRIR pair must have equal non-zero lengths, got {} and {}",
            left.len(),
            right.len()
        )));
    }
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(sofa_err(format!(
            "SamplingRate must be finite and positive, got {sample_rate_hz}"
        )));
    }
    if !ratio.is_finite() || !(ITD_SCALE_RATIO_MIN..=ITD_SCALE_RATIO_MAX).contains(&ratio) {
        return Err(sofa_err(format!(
            "ITD scale ratio must be finite and in [{ITD_SCALE_RATIO_MIN}, {ITD_SCALE_RATIO_MAX}], got {ratio}"
        )));
    }
    for (name, ear) in [("left", left), ("right", right)] {
        if let Some(index) = ear.iter().position(|sample| !sample.is_finite()) {
            return Err(sofa_err(format!("{name} HRIR[{index}] is not finite")));
        }
    }

    let n = left.len();
    let itd_seconds = crate::localization::estimate_itd_seconds(left, right, sample_rate_hz)
        .map_err(|err| sofa_err(format!("cannot estimate the input ITD: {err}")))?;
    let itd_samples = itd_seconds * sample_rate_hz;

    // Test hook: the pre-fix one-sided anchor, off unless explicitly enabled;
    // see `itd_one_sided_sabotage`.
    let one_sided = itd_one_sided_sabotage();
    let (delay_left, delay_right) = if one_sided {
        let delay = ratio * itd_samples.abs();
        if itd_samples > 0.0 {
            (delay, 0.0)
        } else if itd_samples < 0.0 {
            (0.0, delay)
        } else {
            (0.0, 0.0)
        }
    } else {
        let (_, delay_left, delay_right) = symmetric_itd_delays(itd_samples, ratio);
        (delay_left, delay_right)
    };

    // One FFT long enough that the fractional-delay phase ramp cannot wrap
    // into the retained window: n samples, the longest delay, one guard sample.
    let max_delay = delay_left.max(delay_right);
    let fft_len = (n + max_delay.ceil() as usize + 1)
        .next_power_of_two()
        .max(2);
    let plan = FftPlan::new(fft_len);

    let mut left_spec = minimum_phase_spectrum(&hrir_magnitude_bins(left, &plan), &plan);
    let mut right_spec = minimum_phase_spectrum(&hrir_magnitude_bins(right, &plan), &plan);
    if delay_left != 0.0 {
        apply_fractional_delay(&mut left_spec, delay_left, fft_len);
    }
    if delay_right != 0.0 {
        apply_fractional_delay(&mut right_spec, delay_right, fft_len);
    }

    Ok((
        real_ir_from_bins(&plan, &left_spec, n),
        real_ir_from_bins(&plan, &right_spec, n),
    ))
}

/// Split a signed scaled ITD into symmetric causal per-ear delays.
///
/// Returns `(t0, delay_left, delay_right)` in samples, with
/// `delay_left - delay_right = ratio * itd_samples` exactly and
/// `t0 = max(32, ratio*|itd_samples|/2 + 8)`, so the leading ear always keeps
/// at least 8 samples of causal headroom for the fractional-delay pre-ringing.
fn symmetric_itd_delays(itd_samples: f64, ratio: f64) -> (f64, f64, f64) {
    let scaled = ratio * itd_samples;
    let half = 0.5 * scaled.abs();
    let t0 = 32.0_f64.max(half + 8.0);
    (t0, t0 + 0.5 * scaled, t0 - 0.5 * scaled)
}

/// Personalize a [`SimpleFreeFieldHrir`] set's ITD to a target effective head
/// radius, keeping every direction's pinna spectrum.
///
/// `ratio = r_eff_target_m / r_eff_source_m` is applied to each direction's
/// measured ITD by [`scale_hrir_itd`]; receiver 0 is the left ear and receiver
/// 1 the right ear (the same order the BEM exporter writes, sofa.rs
/// `sofa_from_bem_hrirs`; [`crate::localization::BinauralHrirSet::from_sofa`]
/// infers the same order from the `+y` receiver geometry). The scaled delays
/// are baked into `Data.IR` and `Data.Delay` stays zero, matching the BEM
/// exporter's convention: AES69 defines `Data.Delay` as a delay *additional*
/// to the stored IR, and downstream readers either round a stored delay to an
/// integer (`MeasuredSubject::from_sofa`) or refuse a nonzero one
/// (`BinauralHrirSet::from_sofa`), so a fractional ITD must live in the IR.
/// `Data.IR` dimensions and the sampling rate are unchanged. A note is
/// appended to `History`.
///
/// Refused: a set that is not exactly two receivers, a nonzero `Data.Delay`
/// (apply it into the IR first), and radii whose ratio falls outside
/// [`ITD_SCALE_RATIO_MIN`]`..=`[`ITD_SCALE_RATIO_MAX`].
pub fn customize_sofa_itd(
    sofa: &mut SimpleFreeFieldHrir,
    r_eff_target_m: f64,
    r_eff_source_m: f64,
) -> Result<()> {
    sofa.validate()?;
    if sofa.r != 2 {
        return Err(sofa_err(format!(
            "ITD customization needs exactly two receivers ordered left, right; got R={}",
            sofa.r
        )));
    }
    for (name, radius) in [("target", r_eff_target_m), ("source", r_eff_source_m)] {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(sofa_err(format!(
                "the {name} effective head radius must be finite and positive, got {radius} m"
            )));
        }
    }
    let ratio = r_eff_target_m / r_eff_source_m;
    if !ratio.is_finite() || !(ITD_SCALE_RATIO_MIN..=ITD_SCALE_RATIO_MAX).contains(&ratio) {
        return Err(sofa_err(format!(
            "effective-radius ratio must be in [{ITD_SCALE_RATIO_MIN}, {ITD_SCALE_RATIO_MAX}], got {ratio} \
             (r_eff_target = {r_eff_target_m} m, r_eff_source = {r_eff_source_m} m)"
        )));
    }
    if let Some(index) = sofa.delay_samples.iter().position(|delay| *delay != 0.0) {
        return Err(sofa_err(format!(
            "Data.Delay[{index}] = {} is nonzero; apply the stored delays into Data.IR before ITD customization",
            sofa.delay_samples[index]
        )));
    }

    let n = sofa.n;
    let sample_rate_hz = sofa.sampling_rate_hz;
    for chunk in sofa.ir.chunks_exact_mut(2 * n) {
        let (left, right) = chunk.split_at_mut(n);
        let (scaled_left, scaled_right) = scale_hrir_itd(left, right, sample_rate_hz, ratio)?;
        left.copy_from_slice(&scaled_left);
        right.copy_from_slice(&scaled_right);
    }

    let note = format!(
        "customize_sofa_itd: ITD x{ratio:.6} (r_eff {r_eff_source_m:.6} m -> {r_eff_target_m:.6} m); \
         minimum-phase pinna + symmetric fractional pre-delay, Data.Delay = 0"
    );
    if sofa.metadata.history.is_empty() {
        sofa.metadata.history = note;
    } else {
        sofa.metadata.history.push_str("; ");
        sofa.metadata.history.push_str(&note);
    }
    Ok(())
}

/// One-sided magnitude spectrum of `ear` zero-padded to the plan length.
fn hrir_magnitude_bins(ear: &[f64], plan: &FftPlan) -> Vec<f64> {
    let n = plan.len();
    let mut padded = vec![0.0_f64; n];
    padded[..ear.len()].copy_from_slice(ear);
    let mut scratch = vec![Complex::ZERO; n];
    let mut bins = vec![Complex::ZERO; n / 2 + 1];
    plan.rfft(&padded, &mut scratch, &mut bins);
    bins.iter().map(|bin| bin.norm()).collect()
}

/// Multiply one-sided bins by the phase ramp of a `delay_samples` pure delay.
fn apply_fractional_delay(bins: &mut [Complex], delay_samples: f64, fft_len: usize) {
    let step = -2.0 * std::f64::consts::PI * delay_samples / fft_len as f64;
    for (k, bin) in bins.iter_mut().enumerate() {
        let phase = step * k as f64;
        *bin = bin.mul(Complex::new(phase.cos(), phase.sin()));
    }
}

/// Real impulse response from one-sided bins, truncated to `out_len`.
fn real_ir_from_bins(plan: &FftPlan, bins: &[Complex], out_len: usize) -> Vec<f64> {
    let n = plan.len();
    let mut scratch = vec![Complex::ZERO; n];
    let mut full = vec![0.0_f64; n];
    plan.irfft(bins, &mut scratch, &mut full);
    full.truncate(out_len);
    full
}

fn check_positions(name: &str, rows: &[[f64; 3]]) -> Result<()> {
    for (i, row) in rows.iter().enumerate() {
        if let Some(bad) = row.iter().position(|v| !v.is_finite()) {
            return Err(sofa_err(format!("{name}[{i}][{bad}] is not finite")));
        }
    }
    Ok(())
}

fn sofa_err(msg: impl Into<String>) -> Error {
    Error::msg(format!("SOFA: {}", msg.into()))
}

// ---------------------------------------------------------------------------
// Small bounds-checked byte reader
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Bin<'a> {
    d: &'a [u8],
}

impl<'a> Bin<'a> {
    fn new(d: &'a [u8]) -> Self {
        Self { d }
    }

    fn slice(&self, off: usize, len: usize) -> Result<&'a [u8]> {
        let end = off
            .checked_add(len)
            .ok_or_else(|| sofa_err(format!("offset {off} + {len} overflows")))?;
        self.d.get(off..end).ok_or_else(|| {
            sofa_err(format!(
                "truncated HDF5 metadata: want {len} byte(s) at offset {off}, file is {} bytes",
                self.d.len()
            ))
        })
    }

    fn u8(&self, off: usize) -> Result<u8> {
        Ok(self.slice(off, 1)?[0])
    }

    fn u16(&self, off: usize) -> Result<u16> {
        let b = self.slice(off, 2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&self, off: usize) -> Result<u32> {
        let b = self.slice(off, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&self, off: usize) -> Result<u64> {
        let b = self.slice(off, 8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Little-endian unsigned integer of 1..=8 bytes.
    fn uint(&self, off: usize, size: usize) -> Result<u64> {
        if size == 0 || size > 8 {
            return Err(sofa_err(format!("invalid integer width {size}")));
        }
        let b = self.slice(off, size)?;
        let mut v = 0u64;
        for (i, byte) in b.iter().enumerate() {
            v |= (*byte as u64) << (8 * i);
        }
        Ok(v)
    }

    fn f32(&self, off: usize, big_endian: bool) -> Result<f32> {
        let b = self.slice(off, 4)?;
        let a = [b[0], b[1], b[2], b[3]];
        Ok(if big_endian {
            f32::from_be_bytes(a)
        } else {
            f32::from_le_bytes(a)
        })
    }

    fn f64_at(&self, off: usize, big_endian: bool) -> Result<f64> {
        let b = self.slice(off, 8)?;
        let a = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        Ok(if big_endian {
            f64::from_be_bytes(a)
        } else {
            f64::from_le_bytes(a)
        })
    }

    fn cstr(&self, off: usize) -> Result<String> {
        let tail = self
            .d
            .get(off..)
            .ok_or_else(|| sofa_err(format!("string offset {off} is past end of file")))?;
        let end = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| sofa_err(format!("unterminated string at offset {off}")))?;
        String::from_utf8(tail[..end].to_vec())
            .map_err(|_| sofa_err(format!("invalid UTF-8 string at offset {off}")))
    }
}

fn bytes_needed(value: u64) -> usize {
    let mut n = 1usize;
    while n < 8 && value >= (1u64 << (8 * n)) {
        n += 1;
    }
    n
}

fn undef_addr(size: usize) -> u64 {
    if size >= 8 {
        u64::MAX
    } else {
        (1u64 << (8 * size)) - 1
    }
}

// ---------------------------------------------------------------------------
// HDF5: superblock and object headers
// ---------------------------------------------------------------------------

const HDF5_SIG: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

const MSG_DATASPACE: u16 = 0x0001;
const MSG_LINK_INFO: u16 = 0x0002;
const MSG_DATATYPE: u16 = 0x0003;
const MSG_LINK: u16 = 0x0006;
const MSG_LAYOUT: u16 = 0x0008;
const MSG_FILTER_PIPELINE: u16 = 0x000B;
const MSG_ATTRIBUTE: u16 = 0x000C;
const MSG_CONTINUATION: u16 = 0x0010;
const MSG_SYMBOL_TABLE: u16 = 0x0011;
const MSG_ATTRIBUTE_INFO: u16 = 0x0015;

struct Superblock {
    off_size: usize,
    len_size: usize,
    root: u64,
}

#[derive(Clone)]
struct Msg {
    typ: u16,
    data: Vec<u8>,
}

struct Hdf5<'a> {
    bin: Bin<'a>,
    sb: Superblock,
}

impl<'a> Hdf5<'a> {
    fn open(d: &'a [u8]) -> Result<Self> {
        let bin = Bin::new(d);
        let sb = parse_superblock(&bin)?;
        Ok(Self { bin, sb })
    }

    fn oaddr(&self, off: usize) -> Result<u64> {
        self.bin.uint(off, self.sb.off_size)
    }

    fn laddr(&self, off: usize) -> Result<u64> {
        self.bin.uint(off, self.sb.len_size)
    }

    fn addrp(&self, addr: u64) -> Result<usize> {
        usize::try_from(addr).map_err(|_| sofa_err(format!("address {addr:#x} does not fit usize")))
    }

    /// Byte offset of the first message of `typ` in a version-1 object header.
    /// Only used by tests that sabotage a generated file in place.
    #[cfg(test)]
    fn message_data_offset(&self, addr: u64, typ: u16) -> Result<usize> {
        let a = self.addrp(addr)?;
        if self.bin.slice(a, 4)? == b"OHDR" {
            return Err(sofa_err("test helper expects a v1 object header"));
        }
        let header_size = self.bin.u32(a + 8)? as usize;
        let end = a + 16 + header_size;
        let mut pos = a + 16;
        while pos + 8 <= end {
            let t = self.bin.u16(pos)?;
            let size = self.bin.u16(pos + 2)? as usize;
            if t == typ {
                return Ok(pos + 8);
            }
            pos += 8 + size;
        }
        Err(sofa_err(format!(
            "object at {a:#x} has no message of type {typ:#06x}"
        )))
    }

    fn messages(&self, addr: u64) -> Result<Vec<Msg>> {
        let mut out = Vec::new();
        let mut budget = 1_000_000usize;
        self.messages_at(addr, &mut out, 0, &mut budget)?;
        Ok(out)
    }

    fn messages_at(
        &self,
        addr: u64,
        out: &mut Vec<Msg>,
        depth: usize,
        budget: &mut usize,
    ) -> Result<()> {
        if depth > 64 {
            return Err(sofa_err("object header continuation nesting exceeds 64"));
        }
        let addr = self.addrp(addr)?;
        let sig = self.bin.slice(addr, 4)?;
        if sig == b"OHDR" {
            self.messages_v2(addr, out, depth, budget)
        } else {
            self.messages_v1(addr, out, depth, budget)
        }
    }

    fn messages_v1(
        &self,
        addr: usize,
        out: &mut Vec<Msg>,
        depth: usize,
        budget: &mut usize,
    ) -> Result<()> {
        if self.bin.u8(addr)? != 1 {
            return Err(sofa_err(format!(
                "unsupported object header version at {addr:#x}"
            )));
        }
        let header_size = self.bin.u32(addr + 8)? as usize;
        let start = addr + 16;
        let end = start
            .checked_add(header_size)
            .ok_or_else(|| sofa_err("object header size overflow"))?;
        self.bin.slice(start, header_size)?;
        self.messages_v1_range(start, end, out, depth, budget)
    }

    fn messages_v1_range(
        &self,
        start: usize,
        end: usize,
        out: &mut Vec<Msg>,
        depth: usize,
        budget: &mut usize,
    ) -> Result<()> {
        if depth > 64 {
            return Err(sofa_err("object header continuation nesting exceeds 64"));
        }
        let mut pos = start;
        while pos + 8 <= end {
            let typ = self.bin.u16(pos)?;
            let size = self.bin.u16(pos + 2)? as usize;
            let dstart = pos + 8;
            let dend = dstart
                .checked_add(size)
                .ok_or_else(|| sofa_err("object header message size overflow"))?;
            if dend > end {
                return Err(sofa_err(format!(
                    "object header message at {pos:#x} runs past its block"
                )));
            }
            *budget = budget
                .checked_sub(1)
                .ok_or_else(|| sofa_err("too many object header messages"))?;
            if typ == MSG_CONTINUATION {
                let coff = self.oaddr(dstart)?;
                let clen = self.laddr(dstart + self.sb.off_size)? as usize;
                let cstart = self.addrp(coff)?;
                self.bin.slice(cstart, clen)?;
                self.messages_v1_range(cstart, cstart + clen, out, depth + 1, budget)?;
            } else {
                out.push(Msg {
                    typ,
                    data: self.bin.slice(dstart, size)?.to_vec(),
                });
            }
            pos = dend;
        }
        Ok(())
    }

    fn messages_v2(
        &self,
        addr: usize,
        out: &mut Vec<Msg>,
        depth: usize,
        budget: &mut usize,
    ) -> Result<()> {
        if self.bin.u8(addr + 4)? != 2 {
            return Err(sofa_err(format!(
                "unsupported object header version at {addr:#x}"
            )));
        }
        let flags = self.bin.u8(addr + 5)?;
        let track_creation = flags & 0x04 != 0;
        let mut pos = addr + 6;
        if flags & 0x20 != 0 {
            pos += 16; // access/modification/change/birth times
        }
        if flags & 0x10 != 0 {
            pos += 4; // max compact / min dense attribute phase-change values
        }
        let width = match flags & 0x03 {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => 8,
        };
        let chunk_size = self.bin.uint(pos, width)? as usize;
        pos += width;
        let end = pos
            .checked_add(chunk_size)
            .ok_or_else(|| sofa_err("object header chunk size overflow"))?;
        self.bin.slice(pos, chunk_size)?;
        self.messages_v2_range(pos, end, track_creation, out, depth, budget)
    }

    fn messages_v2_range(
        &self,
        start: usize,
        end: usize,
        track_creation: bool,
        out: &mut Vec<Msg>,
        depth: usize,
        budget: &mut usize,
    ) -> Result<()> {
        if depth > 64 {
            return Err(sofa_err("object header continuation nesting exceeds 64"));
        }
        let prefix = if track_creation { 6 } else { 4 };
        let mut pos = start;
        while pos + prefix <= end {
            let typ = self.bin.u8(pos)? as u16;
            let size = self.bin.u16(pos + 1)? as usize;
            let dstart = pos + prefix;
            let dend = dstart
                .checked_add(size)
                .ok_or_else(|| sofa_err("object header message size overflow"))?;
            if dend > end {
                return Err(sofa_err(format!(
                    "object header message at {pos:#x} runs past its chunk"
                )));
            }
            *budget = budget
                .checked_sub(1)
                .ok_or_else(|| sofa_err("too many object header messages"))?;
            if typ == MSG_CONTINUATION {
                let coff = self.oaddr(dstart)?;
                let clen = self.laddr(dstart + self.sb.off_size)? as usize;
                let cstart = self.addrp(coff)?;
                let cbytes = self.bin.slice(cstart, clen)?;
                if clen < 8 || &cbytes[..4] != b"OCHK" {
                    return Err(sofa_err(format!(
                        "invalid v2 object header continuation block at {cstart:#x}"
                    )));
                }
                self.messages_v2_range(
                    cstart + 4,
                    cstart + clen - 4,
                    track_creation,
                    out,
                    depth + 1,
                    budget,
                )?;
            } else {
                out.push(Msg {
                    typ,
                    data: self.bin.slice(dstart, size)?.to_vec(),
                });
            }
            pos = dend;
        }
        Ok(())
    }
}

fn parse_superblock(bin: &Bin<'_>) -> Result<Superblock> {
    let sig = bin.slice(0, 8).map_err(|_| {
        sofa_err(
            "not an HDF5 file (shorter than its 8-byte signature); SOFA files are HDF5 containers",
        )
    })?;
    if sig != HDF5_SIG {
        return Err(sofa_err(
            "not an HDF5 file (bad signature); SOFA files are HDF5 containers",
        ));
    }
    let version = bin.u8(8)?;
    match version {
        0 | 1 => {
            let off_size = bin.u8(13)? as usize;
            let len_size = bin.u8(14)? as usize;
            check_widths(off_size, len_size)?;
            let base = if version == 0 { 24 } else { 28 };
            // Base, free-space, EOF, driver-info addresses, then the root
            // group's symbol table entry (name offset, object header address).
            let entry = base + 4 * off_size;
            let root = bin.uint(entry + len_size, off_size)?;
            if root == undef_addr(off_size) {
                return Err(sofa_err("superblock root group address is undefined"));
            }
            Ok(Superblock {
                off_size,
                len_size,
                root,
            })
        }
        2 | 3 => {
            let off_size = bin.u8(9)? as usize;
            let len_size = bin.u8(10)? as usize;
            check_widths(off_size, len_size)?;
            // signature 8, version/off/len/flags 4, base 12, extension 12+O,
            // EOF next, root next.
            let root = bin.uint(12 + 3 * off_size, off_size)?;
            if root == undef_addr(off_size) {
                return Err(sofa_err("superblock root group address is undefined"));
            }
            Ok(Superblock {
                off_size,
                len_size,
                root,
            })
        }
        other => Err(sofa_err(format!(
            "unsupported HDF5 superblock version {other}"
        ))),
    }
}

fn check_widths(off_size: usize, len_size: usize) -> Result<()> {
    if !(1..=8).contains(&off_size) || !(1..=8).contains(&len_size) {
        return Err(sofa_err(format!(
            "unsupported HDF5 offset/length widths {off_size}/{len_size}"
        )));
    }
    Ok(())
}

fn messages_of(msgs: &[Msg], typ: u16) -> impl Iterator<Item = &Msg> {
    msgs.iter().filter(move |m| m.typ == typ)
}

fn one_message(msgs: &[Msg], typ: u16) -> Option<&Msg> {
    msgs.iter().find(|m| m.typ == typ)
}

// ---------------------------------------------------------------------------
// HDF5: dataspace, datatype, layout and attributes
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum Space {
    Scalar,
    Null,
    Simple(Vec<usize>),
}

impl Space {
    /// Number of elements. The extents come straight from the file, so their
    /// product must be checked: an overflowing product is a malformed file,
    /// not a reason to panic in a debug build.
    fn count(&self) -> Result<usize> {
        match self {
            Space::Scalar => Ok(1),
            Space::Null => Ok(0),
            Space::Simple(dims) => {
                if sabotage_space_count_wrap() {
                    return Ok(dims.iter().copied().fold(1usize, usize::wrapping_mul));
                }
                dims.iter()
                    .copied()
                    .try_fold(1usize, |acc, extent| acc.checked_mul(extent))
                    .ok_or_else(|| {
                        sofa_err(format!("dataspace dimensions {dims:?} overflow usize"))
                    })
            }
        }
    }

    fn dims(&self) -> &[usize] {
        match self {
            Space::Scalar | Space::Null => &[],
            Space::Simple(dims) => dims,
        }
    }

    fn describe(&self) -> String {
        match self {
            Space::Scalar => "scalar".to_string(),
            Space::Null => "null".to_string(),
            Space::Simple(dims) => format!(
                "[{}]",
                dims.iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DType {
    Float { size: usize, be: bool },
    Int { size: usize, signed: bool, be: bool },
    Str { size: usize },
    Unsupported { class: u8, size: usize },
}

impl DType {
    fn size(&self) -> usize {
        match self {
            DType::Float { size, .. }
            | DType::Int { size, .. }
            | DType::Str { size }
            | DType::Unsupported { size, .. } => *size,
        }
    }

    fn describe(&self) -> String {
        match self {
            DType::Float { size, be } => format!(
                "{}{}",
                if *be { "big-endian " } else { "" },
                if *size == 8 { "f64" } else { "float" }
            )
            .trim()
            .to_string(),
            DType::Int { size, signed, be } => format!(
                "{}{}int{size}",
                if *be { "big-endian " } else { "" },
                if *signed { "" } else { "u" }
            ),
            DType::Str { size } => format!("string[{size}]"),
            DType::Unsupported { class, size } => {
                format!("unsupported HDF5 datatype class {class} (size {size})")
            }
        }
    }
}

#[derive(Clone, Debug)]
enum Layout {
    Compact(Vec<u8>),
    Contiguous { addr: u64, size: u64 },
    Chunked { addr: u64, dims: Vec<u32> },
}

fn parse_dataspace(data: &[u8], len_size: usize) -> Result<Space> {
    let bin = Bin::new(data);
    let version = bin.u8(0)?;
    match version {
        1 => {
            let rank = bin.u8(1)? as usize;
            let mut pos = 8;
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(bin.uint(pos, len_size)? as usize);
                pos += len_size;
            }
            Ok(if rank == 0 {
                Space::Scalar
            } else {
                Space::Simple(dims)
            })
        }
        2 => {
            let rank = bin.u8(1)? as usize;
            let kind = bin.u8(3)?;
            match kind {
                0 => Ok(Space::Scalar),
                2 => Ok(Space::Null),
                1 => {
                    let mut pos = 4;
                    let mut dims = Vec::with_capacity(rank);
                    for _ in 0..rank {
                        dims.push(bin.uint(pos, len_size)? as usize);
                        pos += len_size;
                    }
                    Ok(Space::Simple(dims))
                }
                other => Err(sofa_err(format!("invalid dataspace type {other}"))),
            }
        }
        other => Err(sofa_err(format!(
            "unsupported dataspace message version {other}"
        ))),
    }
}

fn parse_datatype(data: &[u8]) -> Result<DType> {
    let bin = Bin::new(data);
    let classver = bin.u8(0)?;
    let version = classver >> 4;
    let class = classver & 0x0F;
    if !(1..=3).contains(&version) {
        return Err(sofa_err(format!(
            "unsupported datatype message version {version}"
        )));
    }
    let bits = bin.uint(1, 3)? as u32;
    let size = bin.u32(4)? as usize;
    if size == 0 {
        return Err(sofa_err("datatype has zero element size"));
    }
    match class {
        0 => {
            let be = bits & 1 != 0;
            let signed = bits & 0x08 != 0;
            if !(1..=8).contains(&size) || !size.is_power_of_two() {
                return Ok(DType::Unsupported { class, size });
            }
            let bit_offset = bin.u16(8)?;
            let precision = bin.u16(10)?;
            if bit_offset != 0 || precision as usize != size * 8 {
                return Ok(DType::Unsupported { class, size });
            }
            Ok(DType::Int { size, signed, be })
        }
        1 => {
            let be = bits & 1 != 0;
            if size != 4 && size != 8 {
                return Ok(DType::Unsupported { class, size });
            }
            let bit_offset = bin.u16(8)?;
            let precision = bin.u16(10)?;
            if bit_offset != 0 || precision as usize != size * 8 {
                return Ok(DType::Unsupported { class, size });
            }
            Ok(DType::Float { size, be })
        }
        3 => Ok(DType::Str { size }),
        _ => Ok(DType::Unsupported { class, size }),
    }
}

fn parse_layout(data: &[u8], off_size: usize, len_size: usize) -> Result<Layout> {
    let bin = Bin::new(data);
    let version = bin.u8(0)?;
    let class = bin.u8(1)?;
    match version {
        3 => match class {
            0 => {
                let size = bin.u16(2)? as usize;
                Ok(Layout::Compact(bin.slice(4, size)?.to_vec()))
            }
            1 => Ok(Layout::Contiguous {
                addr: bin.uint(2, off_size)?,
                size: bin.uint(2 + off_size, len_size)?,
            }),
            2 => {
                let ndims = bin.u8(2)? as usize;
                if ndims == 0 {
                    return Err(sofa_err("chunked layout declares zero dimensions"));
                }
                let addr = bin.uint(3, off_size)?;
                let mut dims = Vec::with_capacity(ndims);
                let mut pos = 3 + off_size;
                for _ in 0..ndims {
                    dims.push(bin.u32(pos)?);
                    pos += 4;
                }
                Ok(Layout::Chunked { addr, dims })
            }
            other => Err(sofa_err(format!("invalid data layout class {other}"))),
        },
        4 | 5 => match class {
            0 => {
                let size = bin.u16(2)? as usize;
                Ok(Layout::Compact(bin.slice(4, size)?.to_vec()))
            }
            1 => Ok(Layout::Contiguous {
                addr: bin.uint(2, off_size)?,
                size: bin.uint(2 + off_size, len_size)?,
            }),
            _ => Err(sofa_err(format!(
                "HDF5 data layout message version {version} (chunk indexing) is not supported"
            ))),
        },
        other => Err(sofa_err(format!(
            "unsupported data layout message version {other}"
        ))),
    }
}

/// One entry of an HDF5 filter pipeline message.
#[derive(Clone, Debug)]
struct FilterSpec {
    id: u16,
    client_data: Vec<u32>,
}

/// HDF5's `H5Z_MAX_NFILTERS`: a pipeline can never hold more entries, so a
/// larger declared count is a malformed file (and a filter-mask shift past
/// 31 would panic).
const HDF5_MAX_FILTERS: usize = 32;

/// Decode a filter pipeline message (versions 1 and 2).
///
/// The message lists filters in the order they were applied when a chunk was
/// written, so chunk decoding walks the list in reverse.
fn parse_filter_pipeline(data: &[u8]) -> Result<Vec<FilterSpec>> {
    let bin = Bin::new(data);
    let version = bin.u8(0)?;
    let count = bin.u8(1)? as usize;
    if count > HDF5_MAX_FILTERS && !sabotage_filter_count_uncapped() {
        return Err(sofa_err(format!(
            "chunk filter pipeline declares {count} filters; HDF5 defines at most \
             {HDF5_MAX_FILTERS}"
        )));
    }
    let mut filters = Vec::with_capacity(count);
    match version {
        1 => {
            // Version 1: six reserved bytes, then entries that carry a name.
            let mut pos = 8;
            for _ in 0..count {
                let id = bin.u16(pos)?;
                let name_len = bin.u16(pos + 2)? as usize;
                let n = bin.u16(pos + 6)? as usize;
                // The name precedes the client data and is padded to 8 bytes.
                let cd_pos = pos + 8 + name_len.div_ceil(8) * 8;
                let mut client_data = Vec::with_capacity(n);
                for k in 0..n {
                    client_data.push(bin.u32(cd_pos + 4 * k)?);
                }
                filters.push(FilterSpec { id, client_data });
                pos = cd_pos + 4 * n;
                if n % 2 == 1 {
                    pos += 4; // odd client-data counts are padded to 8 bytes
                }
            }
        }
        2 => {
            // Version 2: no reserved bytes and no padding. Per the HDF5 Format
            // Specification 3.0 IV.A.2.l (H5O__pline_decode), an entry is
            // `id u16`, then `name_length u16` only for user-defined filters
            // (id >= H5Z_FILTER_RESERVED = 256), then `flags u16`,
            // `cd_nelmts u16`, the name bytes (`name_length` of them, if any)
            // and finally the client data. The name sits after the counts, not
            // before them: reading (and skipping) it first shifts the flags,
            // the client-data count and every later entry.
            #[cfg(test)]
            {
                if filter_v2_old_order_sabotage() {
                    return parse_filter_pipeline_v2_old_order(bin, count);
                }
            }
            let mut pos = 2;
            for _ in 0..count {
                let id = bin.u16(pos)?;
                pos += 2;
                let name_len = if id >= 256 {
                    let len = bin.u16(pos)? as usize;
                    pos += 2;
                    len
                } else {
                    0
                };
                let _flags = bin.u16(pos)?;
                let n = bin.u16(pos + 2)? as usize;
                pos += 4 + name_len;
                let mut client_data = Vec::with_capacity(n);
                for k in 0..n {
                    client_data.push(bin.u32(pos + 4 * k)?);
                }
                filters.push(FilterSpec { id, client_data });
                pos += 4 * n;
            }
        }
        other => {
            return Err(sofa_err(format!(
                "unsupported filter pipeline message version {other}"
            )));
        }
    }
    Ok(filters)
}

/// `ABRAS_SABOTAGE_SOFA_FILTER_V2_ORDER=1`: parse version-2 filter entries in
/// the pre-fix (wrong) order, where the name follows `name_length` immediately
/// and `flags`/`cd_nelmts` are read from inside it, so the synthetic
/// named-filter test reds. Test-only (the exercising test is a unit test in
/// this module), cached once per process, and only an explicit `1`/`true`
/// enables it.
#[cfg(test)]
fn filter_v2_old_order_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_SOFA_FILTER_V2_ORDER")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// The pre-fix version-2 walk, kept only as the red leg for
/// [`filter_v2_old_order_sabotage`].
#[cfg(test)]
fn parse_filter_pipeline_v2_old_order(bin: Bin<'_>, count: usize) -> Result<Vec<FilterSpec>> {
    let mut filters = Vec::with_capacity(count);
    let mut pos = 2;
    for _ in 0..count {
        let id = bin.u16(pos)?;
        pos += 2;
        if id >= 256 {
            let name_len = bin.u16(pos)? as usize;
            pos += 2 + name_len;
        }
        let n = bin.u16(pos + 2)? as usize;
        let mut client_data = Vec::with_capacity(n);
        for k in 0..n {
            client_data.push(bin.u32(pos + 4 + 4 * k)?);
        }
        filters.push(FilterSpec { id, client_data });
        pos += 4 + 4 * n;
    }
    Ok(filters)
}

/// Reject any chunk filter this reader cannot invert exactly.
fn validate_chunk_filters(filters: &[FilterSpec], elem: usize) -> Result<()> {
    for f in filters {
        match f.id {
            1 => {
                if f.client_data.len() != 1 || f.client_data[0] > 9 {
                    return Err(sofa_err(format!(
                        "HDF5 deflate filter has invalid client data {:?}",
                        f.client_data
                    )));
                }
            }
            2 => {
                if f.client_data.len() != 1 || f.client_data[0] as usize != elem {
                    return Err(sofa_err(format!(
                        "HDF5 shuffle filter client data {:?} disagrees with datatype size {elem}",
                        f.client_data
                    )));
                }
            }
            other => {
                return Err(sofa_err(format!(
                    "HDF5 chunk filter id {other} is not supported (supported: 1 deflate, 2 shuffle)"
                )));
            }
        }
    }
    Ok(())
}

/// zlib-inflate one HDF5 deflate-filtered chunk.
fn inflate_chunk(data: &[u8], expected: usize) -> Result<Vec<u8>> {
    let out = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(data, expected)
        .map_err(|e| sofa_err(format!("HDF5 deflate chunk failed to inflate: {e}")))?;
    if out.len() != expected {
        return Err(sofa_err(format!(
            "HDF5 deflate chunk inflated to {} byte(s), expected {expected}",
            out.len()
        )));
    }
    Ok(out)
}

/// Invert the HDF5 shuffle filter: element bytes are stored column-major.
fn unshuffle_chunk(data: &[u8], elem: usize) -> Result<Vec<u8>> {
    let len = data.len();
    if elem == 0 || !len.is_multiple_of(elem) {
        return Err(sofa_err(format!(
            "HDF5 shuffle filter cannot invert {len} byte(s) with element size {elem}"
        )));
    }
    let count = len / elem;
    let mut out = vec![0u8; len];
    for byte in 0..elem {
        for element in 0..count {
            out[element * elem + byte] = data[byte * count + element];
        }
    }
    Ok(out)
}

/// Undo a chunk's filter pipeline. `mask` is the chunk key's filter mask; a
/// set bit means that filter was skipped when the chunk was written.
fn unfilter_chunk(
    filters: &[FilterSpec],
    mask: u32,
    stored: &[u8],
    expected: usize,
) -> Result<Vec<u8>> {
    let mut data = stored.to_vec();
    for (index, filter) in filters.iter().enumerate().rev() {
        if mask & (1 << index) != 0 {
            continue;
        }
        data = match filter.id {
            1 => inflate_chunk(&data, expected)?,
            2 => unshuffle_chunk(&data, filter.client_data[0] as usize)?,
            other => {
                return Err(sofa_err(format!(
                    "HDF5 chunk filter id {other} is not supported"
                )));
            }
        };
    }
    // A chunk always decodes to the full chunk shape. A short result means the
    // stored payload (or a filter mask that skips deflate) is truncated; without
    // this check `place_chunk` would index past `data` and panic instead of
    // reporting a malformed file.
    if data.len() != expected && !sabotage_chunk_short_accept() {
        return Err(sofa_err(format!(
            "HDF5 chunk pipeline yields {} byte(s), expected {expected}",
            data.len()
        )));
    }
    Ok(data)
}

#[derive(Clone, Debug)]
struct RawAttr {
    name: String,
    dt: Vec<u8>,
    ds: Vec<u8>,
    data: Vec<u8>,
    shared_dt: bool,
    shared_ds: bool,
}

fn parse_attribute(data: &[u8]) -> Result<RawAttr> {
    let bin = Bin::new(data);
    let version = bin.u8(0)?;
    let (flags, name_size, dt_size, ds_size, mut pos) = match version {
        1 => (
            0u8,
            bin.u16(2)? as usize,
            bin.u16(4)? as usize,
            bin.u16(6)? as usize,
            8usize,
        ),
        2 => (
            bin.u8(1)?,
            bin.u16(2)? as usize,
            bin.u16(4)? as usize,
            bin.u16(6)? as usize,
            8usize,
        ),
        3 => (
            bin.u8(1)?,
            bin.u16(2)? as usize,
            bin.u16(4)? as usize,
            bin.u16(6)? as usize,
            9usize,
        ),
        other => {
            return Err(sofa_err(format!(
                "unsupported attribute message version {other}"
            )));
        }
    };
    if name_size == 0 {
        return Err(sofa_err("attribute message has an empty name"));
    }
    let pad = |n: usize| n.div_ceil(8) * 8;
    let (name_pad, dt_pad, ds_pad) = if version == 1 {
        (pad(name_size), pad(dt_size), pad(ds_size))
    } else {
        (name_size, dt_size, ds_size)
    };
    let name_raw = bin.slice(pos, name_size)?;
    let nul = name_raw
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(name_raw.len());
    let name = String::from_utf8(name_raw[..nul].to_vec())
        .map_err(|_| sofa_err("attribute name is not valid UTF-8"))?;
    pos += name_pad;
    let dt = bin.slice(pos, dt_size)?.to_vec();
    pos += dt_pad;
    let ds = bin.slice(pos, ds_size)?.to_vec();
    pos += ds_pad;
    let rest = bin.slice(pos, data.len().saturating_sub(pos))?.to_vec();
    Ok(RawAttr {
        name,
        dt,
        ds,
        data: rest,
        shared_dt: flags & 1 != 0,
        shared_ds: flags & 2 != 0,
    })
}

impl Hdf5<'_> {
    fn attr_value(&self, attr: &RawAttr) -> Result<(Space, DType, Vec<u8>)> {
        if attr.shared_dt || attr.shared_ds {
            return Err(sofa_err(format!(
                "attribute {:?} uses shared datatype/dataspace encodings, which are not supported",
                attr.name
            )));
        }
        let space = parse_dataspace(&attr.ds, self.sb.len_size)?;
        let dtype = parse_datatype(&attr.dt)?;
        let need = space
            .count()?
            .checked_mul(dtype.size())
            .ok_or_else(|| sofa_err(format!("attribute {:?} size overflows", attr.name)))?;
        if attr.data.len() < need {
            return Err(sofa_err(format!(
                "attribute {:?} declares {} value byte(s) but carries {}",
                attr.name,
                need,
                attr.data.len()
            )));
        }
        Ok((space, dtype, attr.data[..need].to_vec()))
    }

    fn attr_string(&self, attrs: &[RawAttr], name: &str) -> Result<Option<String>> {
        let Some(attr) = attrs.iter().find(|a| a.name == name) else {
            return Ok(None);
        };
        let (space, dtype, raw) = self.attr_value(attr)?;
        if matches!(space, Space::Null) {
            // HDF5 null dataspaces carry no value. The ARI SOFA API writes empty
            // optional strings this way (the public KU100 `HRIR_L2354.sofa` has
            // `References`, `ApplicationName` and `ApplicationVersion` as null),
            // so an attribute with no value is treated as absent. Required
            // convention markers then read as empty and the caller rejects them.
            return Ok(None);
        }
        if space.count()? != 1 {
            return Err(sofa_err(format!(
                "attribute {name:?} must be scalar, got {}",
                space.describe()
            )));
        }
        match dtype {
            DType::Str { size } => {
                let bytes = &raw[..size.min(raw.len())];
                let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                Ok(Some(String::from_utf8(bytes[..end].to_vec()).map_err(
                    |_| sofa_err(format!("attribute {name:?} is not valid UTF-8")),
                )?))
            }
            other => Err(sofa_err(format!(
                "attribute {name:?} must be a string, got {}",
                other.describe()
            ))),
        }
    }
}

fn decode_f64(dtype: &DType, raw: &[u8], count: usize) -> std::result::Result<Vec<f64>, String> {
    let size = dtype.size();
    if raw.len() < count.saturating_mul(size) {
        return Err(format!(
            "need {} bytes for {count} value(s), have {}",
            count.saturating_mul(size),
            raw.len()
        ));
    }
    let bin = Bin::new(raw);
    let mut out = Vec::with_capacity(count);
    match dtype {
        DType::Float { size, be } => {
            for i in 0..count {
                let off = i * size;
                out.push(if *size == 4 {
                    bin.f32(off, *be).map_err(|e| e.to_string())? as f64
                } else {
                    bin.f64_at(off, *be).map_err(|e| e.to_string())?
                });
            }
        }
        DType::Int { size, signed, be } => {
            for i in 0..count {
                let off = i * size;
                let mut v = 0u64;
                let bytes = bin.slice(off, *size).map_err(|e| e.to_string())?;
                for (j, b) in bytes.iter().enumerate() {
                    let shift = if *be { 8 * (*size - 1 - j) } else { 8 * j };
                    v |= (*b as u64) << shift;
                }
                let value = if *signed {
                    sign_extend(v, *size) as f64
                } else {
                    v as f64
                };
                out.push(value);
            }
        }
        other => {
            return Err(format!(
                "expected numeric datatype, got {}",
                other.describe()
            ));
        }
    }
    Ok(out)
}

fn sign_extend(v: u64, size: usize) -> i64 {
    let bits = 8 * size;
    if bits >= 64 {
        v as i64
    } else {
        let shift = 64 - bits;
        ((v << shift) as i64) >> shift
    }
}

// ---------------------------------------------------------------------------
// HDF5: links (old-style symbol tables and new-style link messages)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Link {
    name: String,
    addr: Option<u64>,
}

impl Hdf5<'_> {
    fn links(&self, oh_addr: u64) -> Result<Vec<Link>> {
        let msgs = self.messages(oh_addr)?;
        let mut out = Vec::new();
        if let Some(st) = one_message(&msgs, MSG_SYMBOL_TABLE) {
            self.symbol_table_links(st, &mut out)?;
        }
        if let Some(li) = one_message(&msgs, MSG_LINK_INFO) {
            self.link_info_links(li, &msgs, &mut out)?;
        } else if one_message(&msgs, MSG_SYMBOL_TABLE).is_none() {
            for m in messages_of(&msgs, MSG_LINK) {
                out.push(self.parse_link_message(&m.data)?);
            }
        }
        let mut seen = BTreeMap::new();
        for link in out {
            seen.entry(link.name.clone()).or_insert(link);
        }
        Ok(seen.into_values().collect())
    }

    fn symbol_table_links(&self, msg: &Msg, out: &mut Vec<Link>) -> Result<()> {
        let bin = Bin::new(&msg.data);
        let btree = bin.uint(0, self.sb.off_size)?;
        let heap = bin.uint(self.sb.off_size, self.sb.off_size)?;
        let heap_data = self.local_heap(heap)?;
        let mut visited = 0usize;
        self.walk_group_btree(btree, heap_data, out, 0, &mut visited)
    }

    fn local_heap(&self, addr: u64) -> Result<u64> {
        let a = self.addrp(addr)?;
        let bin = &self.bin;
        if bin.slice(a, 4)? != b"HEAP" {
            return Err(sofa_err(format!("bad local heap signature at {a:#x}")));
        }
        if bin.u8(a + 4)? != 0 {
            return Err(sofa_err(format!(
                "unsupported local heap version at {a:#x}"
            )));
        }
        let data_addr = bin.uint(a + 8 + 2 * self.sb.len_size, self.sb.off_size)?;
        if data_addr == undef_addr(self.sb.off_size) {
            return Err(sofa_err(format!(
                "local heap at {a:#x} has no data segment"
            )));
        }
        Ok(data_addr)
    }

    fn walk_group_btree(
        &self,
        addr: u64,
        heap_data: u64,
        out: &mut Vec<Link>,
        depth: usize,
        visited: &mut usize,
    ) -> Result<()> {
        *visited += 1;
        if depth > 32 || *visited > 100_000 {
            return Err(sofa_err("group B-tree is cyclic or unreasonably large"));
        }
        let a = self.addrp(addr)?;
        if self.bin.slice(a, 4)? != b"TREE" {
            return Err(sofa_err(format!("bad B-tree node signature at {a:#x}")));
        }
        if self.bin.u8(a + 4)? != 0 {
            return Err(sofa_err(format!(
                "expected a group B-tree at {a:#x}, found node type {}",
                self.bin.u8(a + 4)?
            )));
        }
        let level = self.bin.u8(a + 5)?;
        let n = self.bin.u16(a + 6)? as usize;
        let mut pos = a + 8 + 2 * self.sb.off_size;
        for _ in 0..n {
            let child = self.bin.uint(pos + self.sb.len_size, self.sb.off_size)?;
            pos += self.sb.len_size + self.sb.off_size;
            if level == 0 {
                self.read_snod(child, heap_data, out)?;
            } else {
                self.walk_group_btree(child, heap_data, out, depth + 1, visited)?;
            }
        }
        Ok(())
    }

    fn read_snod(&self, addr: u64, heap_data: u64, out: &mut Vec<Link>) -> Result<()> {
        let a = self.addrp(addr)?;
        if self.bin.slice(a, 4)? != b"SNOD" {
            return Err(sofa_err(format!("bad symbol table node at {a:#x}")));
        }
        if self.bin.u8(a + 4)? != 1 {
            return Err(sofa_err(format!(
                "unsupported symbol table node version at {a:#x}"
            )));
        }
        let n = self.bin.u16(a + 6)? as usize;
        let entry_size = self.sb.len_size + self.sb.off_size + 24;
        let mut pos = a + 8;
        for _ in 0..n {
            let name_off = self.bin.uint(pos, self.sb.len_size)?;
            let obj = self.bin.uint(pos + self.sb.len_size, self.sb.off_size)?;
            pos += entry_size;
            if obj == undef_addr(self.sb.off_size) {
                continue;
            }
            let name_addr = self
                .addrp(heap_data)?
                .checked_add(usize::try_from(name_off).map_err(|_| {
                    sofa_err(format!("local heap name offset {name_off} does not fit"))
                })?)
                .ok_or_else(|| sofa_err("local heap name offset overflow"))?;
            let name = self.bin.cstr(name_addr)?;
            out.push(Link {
                name,
                addr: Some(obj),
            });
        }
        Ok(())
    }

    fn link_info_links(&self, msg: &Msg, msgs: &[Msg], out: &mut Vec<Link>) -> Result<()> {
        let bin = Bin::new(&msg.data);
        let version = bin.u8(0)?;
        if version != 0 {
            return Err(sofa_err(format!(
                "unsupported link info message version {version}"
            )));
        }
        let flags = bin.u8(1)?;
        let mut pos = 2usize;
        if flags & 1 != 0 {
            pos += 8; // maximum creation index
        }
        let heap = bin.uint(pos, self.sb.off_size)?;
        pos += self.sb.off_size;
        let name_btree = bin.uint(pos, self.sb.off_size)?;
        if heap == undef_addr(self.sb.off_size) {
            for m in messages_of(msgs, MSG_LINK) {
                out.push(self.parse_link_message(&m.data)?);
            }
            return Ok(());
        }
        let fh = self.parse_fheap(heap)?;
        let bt = self.btree2(name_btree)?;
        if bt.typ != 5 {
            return Err(sofa_err(format!(
                "link name index has v2 B-tree record type {}, expected 5",
                bt.typ
            )));
        }
        for rec in &bt.records {
            if rec.len() < fh.id_len {
                return Err(sofa_err("link B-tree record is shorter than a heap ID"));
            }
            let id = &rec[rec.len() - fh.id_len..];
            let obj = self.fheap_object(heap, id)?;
            out.push(self.parse_link_message(&obj)?);
        }
        Ok(())
    }

    fn parse_link_message(&self, data: &[u8]) -> Result<Link> {
        let bin = Bin::new(data);
        let version = bin.u8(0)?;
        if version != 1 {
            return Err(sofa_err(format!(
                "unsupported link message version {version}"
            )));
        }
        let flags = bin.u8(1)?;
        let mut pos = 2usize;
        let mut link_type = 0u8;
        if flags & 0x08 != 0 {
            link_type = bin.u8(pos)?;
            pos += 1;
        }
        if flags & 0x04 != 0 {
            pos += 8;
        }
        if flags & 0x10 != 0 {
            pos += 1;
        }
        let len_size = 1usize << (flags & 0x03);
        let name_len = bin.uint(pos, len_size)? as usize;
        pos += len_size;
        let name = String::from_utf8(bin.slice(pos, name_len)?.to_vec())
            .map_err(|_| sofa_err("link name is not valid UTF-8"))?;
        pos += name_len;
        match link_type {
            0 => {
                let addr = bin.uint(pos, self.sb.off_size)?;
                Ok(Link {
                    name,
                    addr: Some(addr),
                })
            }
            1 | 64 => Ok(Link { name, addr: None }),
            other => Err(sofa_err(format!(
                "unsupported link type {other} for link {name:?}"
            ))),
        }
    }

    fn attributes(&self, oh_addr: u64) -> Result<Vec<RawAttr>> {
        let msgs = self.messages(oh_addr)?;
        let mut map: BTreeMap<String, RawAttr> = BTreeMap::new();
        for m in messages_of(&msgs, MSG_ATTRIBUTE) {
            let attr = parse_attribute(&m.data)?;
            map.insert(attr.name.clone(), attr);
        }
        if let Some(ai) = one_message(&msgs, MSG_ATTRIBUTE_INFO) {
            let bin = Bin::new(&ai.data);
            let version = bin.u8(0)?;
            if version != 0 {
                return Err(sofa_err(format!(
                    "unsupported attribute info message version {version}"
                )));
            }
            let flags = bin.u8(1)?;
            let mut pos = 2usize;
            if flags & 1 != 0 {
                pos += 2; // maximum creation index is a uint16 in this message
            }
            let heap = bin.uint(pos, self.sb.off_size)?;
            pos += self.sb.off_size;
            let name_btree = bin.uint(pos, self.sb.off_size)?;
            if heap == undef_addr(self.sb.off_size) {
                // No dense attribute storage on this object.
                return Ok(map.into_values().collect());
            }
            let fh = self.parse_fheap(heap)?;
            let bt = self.btree2(name_btree)?;
            if bt.typ != 8 {
                return Err(sofa_err(format!(
                    "attribute name index has v2 B-tree record type {}, expected 8",
                    bt.typ
                )));
            }
            for rec in &bt.records {
                if rec.len() < fh.id_len {
                    return Err(sofa_err(
                        "attribute B-tree record is shorter than a heap ID",
                    ));
                }
                let id = &rec[..fh.id_len];
                let obj = self.fheap_object(heap, id)?;
                let attr = parse_attribute(&obj)?;
                map.insert(attr.name.clone(), attr);
            }
        }
        Ok(map.into_values().collect())
    }
}

// ---------------------------------------------------------------------------
// HDF5: fractal heaps, v2 B-trees and datasets
// ---------------------------------------------------------------------------

struct FHeap {
    id_len: usize,
    start_block: u64,
    max_direct: u64,
    table_width: usize,
    root: u64,
    rows: u16,
    off_bytes: usize,
    len_bytes: usize,
}

/// Doubling-table geometry for one row: (block size, block offset).
///
/// H5HF__dtable_init: row 0 holds `width` blocks of `start_block` bytes at
/// offsets 0..; row r >= 1 holds blocks of `start_block << (r-1)` at offsets
/// `start_block * width << (r-1)`.
fn fheap_row_geometry(fh: &FHeap, row: usize) -> Result<(u64, u64)> {
    if row == 0 {
        return Ok((fh.start_block, 0));
    }
    let shift = row - 1;
    if shift >= 64 {
        return Err(sofa_err(format!(
            "fractal heap doubling table row {row} is out of range"
        )));
    }
    let factor = 1u64 << shift;
    let first_row_bytes = fh
        .start_block
        .checked_mul(fh.table_width as u64)
        .ok_or_else(|| sofa_err("fractal heap doubling table overflows u64"))?;
    let size = fh
        .start_block
        .checked_mul(factor)
        .ok_or_else(|| sofa_err("fractal heap doubling table overflows u64"))?;
    let off = first_row_bytes
        .checked_mul(factor)
        .ok_or_else(|| sofa_err("fractal heap doubling table overflows u64"))?;
    Ok((size, off))
}

/// Map a heap offset to its doubling-table row and column.
fn fheap_row_col(fh: &FHeap, off: u64) -> Result<(usize, usize)> {
    let first_row_bytes = fh.start_block * fh.table_width as u64;
    if off < first_row_bytes {
        return Ok((0, (off / fh.start_block) as usize));
    }
    let high_bit = off.ilog2();
    let first_row_bits = fh.start_block.ilog2() + fh.table_width.ilog2();
    if high_bit < first_row_bits {
        return Err(sofa_err(format!("invalid fractal heap offset {off}")));
    }
    let row = (high_bit - first_row_bits + 1) as usize;
    let (size, _) = fheap_row_geometry(fh, row)?;
    let mask = 1u64 << high_bit;
    Ok((row, ((off - mask) / size) as usize))
}

struct Btree2 {
    typ: u8,
    records: Vec<Vec<u8>>,
}

struct Dataset {
    space: Space,
    dtype: DType,
    layout: Layout,
    filters: Vec<FilterSpec>,
}

impl Hdf5<'_> {
    fn parse_fheap(&self, addr: u64) -> Result<FHeap> {
        let a = self.addrp(addr)?;
        let bin = &self.bin;
        if bin.slice(a, 4)? != b"FRHP" {
            return Err(sofa_err(format!("bad fractal heap signature at {a:#x}")));
        }
        if bin.u8(a + 4)? != 0 {
            return Err(sofa_err(format!(
                "unsupported fractal heap version at {a:#x}"
            )));
        }
        let id_len = bin.u16(a + 5)? as usize;
        let filt_len = bin.u16(a + 7)? as usize;
        let _flags = bin.u8(a + 9)?;
        let max_obj = bin.u32(a + 10)? as u64;
        let o = self.sb.off_size;
        let l = self.sb.len_size;
        let mut p = a + 14;
        p += l; // next huge object ID
        p += o; // huge-object v2 B-tree address
        p += l; // free space in managed blocks
        p += o; // free-space manager address
        for _ in 0..8 {
            p += l; // managed/allocated/iterator/nobjects/huge/tiny statistics
        }
        let table_width = bin.u16(p)? as usize;
        p += 2;
        let start_block = bin.uint(p, l)?;
        p += l;
        let max_direct = bin.uint(p, l)?;
        p += l;
        let max_heap_bits = bin.u16(p)?;
        p += 2;
        p += 2; // starting rows in root indirect block
        let root = bin.uint(p, o)?;
        p += o;
        let rows = bin.u16(p)?;
        let _checksum = bin.u32(p + 2)?;
        if filt_len != 0 {
            return Err(sofa_err("filtered fractal heaps are not supported"));
        }
        if id_len == 0 || id_len > 64 {
            return Err(sofa_err(format!("invalid fractal heap ID length {id_len}")));
        }
        if start_block == 0
            || !start_block.is_power_of_two()
            || max_direct < start_block
            || !max_direct.is_power_of_two()
            || table_width == 0
            || !table_width.is_power_of_two()
            || max_heap_bits == 0
            || max_heap_bits > 64
            || start_block.checked_mul(table_width as u64).is_none()
        {
            return Err(sofa_err(format!(
                "invalid fractal heap doubling table (start {start_block}, max direct \
                 {max_direct}, width {table_width}, heap bits {max_heap_bits})"
            )));
        }
        let off_bytes = (max_heap_bits as usize).div_ceil(8);
        let len_bytes = bytes_needed(max_obj.min(max_direct).max(1));
        if 1 + off_bytes + len_bytes > id_len {
            return Err(sofa_err(format!(
                "fractal heap ID length {id_len} is too small for its address fields"
            )));
        }
        Ok(FHeap {
            id_len,
            start_block,
            max_direct,
            table_width,
            root,
            rows,
            off_bytes,
            len_bytes,
        })
    }

    fn fheap_object(&self, heap_addr: u64, id: &[u8]) -> Result<Vec<u8>> {
        let fh = self.parse_fheap(heap_addr)?;
        if id.len() < fh.id_len {
            return Err(sofa_err(format!(
                "heap ID is {} bytes, heap requires {}",
                id.len(),
                fh.id_len
            )));
        }
        let idb = Bin::new(id);
        let kind = (idb.u8(0)? >> 4) & 0x03;
        if kind != 0 {
            return Err(sofa_err(format!(
                "fractal heap object type {kind} (huge/tiny) is not supported"
            )));
        }
        let need = 1 + fh.off_bytes + fh.len_bytes;
        if id.len() < need {
            return Err(sofa_err("truncated managed-object heap ID"));
        }
        let off = idb.uint(1, fh.off_bytes)?;
        let len = idb.uint(1 + fh.off_bytes, fh.len_bytes)? as usize;
        let (block, block_size, block_off) = self.fheap_direct_block(heap_addr, &fh, off)?;
        let bin = &self.bin;
        if off < block_off {
            return Err(sofa_err(format!(
                "heap object offset {off} precedes its direct block at {block_off}"
            )));
        }
        let rel = usize::try_from(off - block_off)
            .map_err(|_| sofa_err("heap object offset does not fit usize"))?;
        let end = rel
            .checked_add(len)
            .ok_or_else(|| sofa_err("heap object length overflow"))?;
        if end > block_size {
            return Err(sofa_err(format!(
                "heap object at offset {off} (+{len}) runs past its {block_size}-byte block"
            )));
        }
        // Direct-block offsets are measured from the FHDB signature, not from
        // the object-data area that follows the direct-block header.
        Ok(bin.slice(block + rel, len)?.to_vec())
    }

    /// Resolve a managed-object offset to its direct block:
    /// (file offset of the FHDB, direct block size, block offset in the heap).
    fn fheap_direct_block(
        &self,
        heap_addr: u64,
        fh: &FHeap,
        off: u64,
    ) -> Result<(usize, usize, u64)> {
        let (block, block_size, block_off) = if fh.rows == 0 {
            (self.addrp(fh.root)?, fh.start_block, 0)
        } else {
            let max_direct_rows = (fh.max_direct.ilog2() - fh.start_block.ilog2() + 2) as usize;
            if fh.rows as usize > max_direct_rows {
                return Err(sofa_err(
                    "fractal heap indirect blocks with child indirect blocks are not supported",
                ));
            }
            let (row, col) = fheap_row_col(fh, off)?;
            if row >= fh.rows as usize {
                return Err(sofa_err(format!(
                    "fractal heap offset {off} falls outside the {}-row root indirect block",
                    fh.rows
                )));
            }
            let (row_size, row_off) = fheap_row_geometry(fh, row)?;
            let entry = row * fh.table_width + col;
            // FHIB: signature (4), version (1), header address (O), block
            // offset (off_bytes), then one child address per table slot.
            let iblock = self.addrp(fh.root)?;
            let bin = &self.bin;
            if bin.slice(iblock, 4)? != b"FHIB" {
                return Err(sofa_err(format!(
                    "bad fractal heap indirect block at {iblock:#x}"
                )));
            }
            let iblock_header = bin.uint(iblock + 5, self.sb.off_size)?;
            if iblock_header != heap_addr {
                return Err(sofa_err(format!(
                    "fractal heap indirect block at {iblock:#x} points at header \
                     {iblock_header:#x}, expected {heap_addr:#x}"
                )));
            }
            let entry_pos = iblock + 5 + self.sb.off_size + fh.off_bytes + entry * self.sb.off_size;
            let child = bin.uint(entry_pos, self.sb.off_size)?;
            if child == undef_addr(self.sb.off_size) {
                return Err(sofa_err(format!(
                    "fractal heap offset {off} lies in an unallocated direct block"
                )));
            }
            // H5HF__man_remove: the block's heap offset is the row's base
            // offset plus the block's column within that row.
            (
                self.addrp(child)?,
                row_size,
                row_off + col as u64 * row_size,
            )
        };
        let bin = &self.bin;
        if bin.slice(block, 4)? != b"FHDB" {
            return Err(sofa_err(format!(
                "bad fractal heap direct block at {block:#x}"
            )));
        }
        let header_addr = bin.uint(block + 5, self.sb.off_size)?;
        if header_addr != heap_addr {
            return Err(sofa_err(format!(
                "fractal heap direct block at {block:#x} points at header {header_addr:#x}, \
                 expected {heap_addr:#x}"
            )));
        }
        let stored_off = bin.uint(block + 5 + self.sb.off_size, fh.off_bytes)?;
        if stored_off != block_off {
            return Err(sofa_err(format!(
                "fractal heap direct block at {block:#x} has offset {stored_off}, \
                 expected {block_off}"
            )));
        }
        let block_size = usize::try_from(block_size)
            .map_err(|_| sofa_err("fractal heap block size does not fit usize"))?;
        Ok((block, block_size, block_off))
    }

    fn btree2(&self, addr: u64) -> Result<Btree2> {
        let a = self.addrp(addr)?;
        let bin = &self.bin;
        if bin.slice(a, 4)? != b"BTHD" {
            return Err(sofa_err(format!(
                "bad v2 B-tree header signature at {a:#x}"
            )));
        }
        if bin.u8(a + 4)? != 0 {
            return Err(sofa_err(format!("unsupported v2 B-tree version at {a:#x}")));
        }
        let typ = bin.u8(a + 5)?;
        let rec_size = bin.u16(a + 10)? as usize;
        let depth = bin.u16(a + 12)?;
        let root = bin.uint(a + 16, self.sb.off_size)?;
        let nrec = bin.u16(a + 16 + self.sb.off_size)? as usize;
        if rec_size == 0 {
            return Err(sofa_err("v2 B-tree record size is zero"));
        }
        if depth != 0 {
            return Err(sofa_err(format!(
                "v2 B-tree depth {depth} is not supported (only single-leaf indexes)"
            )));
        }
        let r = self.addrp(root)?;
        if bin.slice(r, 4)? != b"BTLF" {
            return Err(sofa_err(format!(
                "v2 B-tree root at {r:#x} is not a leaf node"
            )));
        }
        if bin.u8(r + 4)? != 0 {
            return Err(sofa_err(format!(
                "unsupported v2 B-tree leaf version at {r:#x}"
            )));
        }
        let leaf_typ = bin.u8(r + 5)?;
        if leaf_typ != typ {
            return Err(sofa_err(format!(
                "v2 B-tree header type {typ} disagrees with leaf type {leaf_typ}"
            )));
        }
        let bytes = nrec
            .checked_mul(rec_size)
            .ok_or_else(|| sofa_err("v2 B-tree record bytes overflow"))?;
        let raw = bin.slice(r + 6, bytes)?;
        let records = raw.chunks_exact(rec_size).map(|c| c.to_vec()).collect();
        Ok(Btree2 { typ, records })
    }

    fn dataset_meta(&self, addr: u64) -> Result<Dataset> {
        let msgs = self.messages(addr)?;
        let ds = one_message(&msgs, MSG_DATASPACE)
            .ok_or_else(|| sofa_err(format!("object at {addr:#x} has no dataspace")))?;
        let dt = one_message(&msgs, MSG_DATATYPE)
            .ok_or_else(|| sofa_err(format!("object at {addr:#x} has no datatype")))?;
        let lay = one_message(&msgs, MSG_LAYOUT)
            .ok_or_else(|| sofa_err(format!("object at {addr:#x} has no data layout")))?;
        let space = parse_dataspace(&ds.data, self.sb.len_size)?;
        let dtype = parse_datatype(&dt.data)?;
        let layout = parse_layout(&lay.data, self.sb.off_size, self.sb.len_size)?;
        let filters = match one_message(&msgs, MSG_FILTER_PIPELINE) {
            Some(f) => parse_filter_pipeline(&f.data)?,
            None => Vec::new(),
        };
        Ok(Dataset {
            space,
            dtype,
            layout,
            filters,
        })
    }

    fn dataset_raw(&self, ds: &Dataset) -> Result<Vec<u8>> {
        let count = ds.space.count()?;
        let size = ds.dtype.size();
        let needed = count
            .checked_mul(size)
            .ok_or_else(|| sofa_err("dataset byte size overflows usize"))?;
        match &ds.layout {
            Layout::Compact(raw) => {
                if raw.len() < needed {
                    return Err(sofa_err(format!(
                        "compact dataset holds {} byte(s), needs {needed}",
                        raw.len()
                    )));
                }
                Ok(raw[..needed].to_vec())
            }
            Layout::Contiguous { addr, size: alloc } => {
                if count == 0 || *addr == undef_addr(self.sb.off_size) || *alloc == 0 {
                    return Ok(vec![0; needed]);
                }
                if *alloc < needed as u64 {
                    return Err(sofa_err(format!(
                        "contiguous dataset allocates {alloc} byte(s), needs {needed}"
                    )));
                }
                Ok(self.bin.slice(self.addrp(*addr)?, needed)?.to_vec())
            }
            Layout::Chunked { addr, dims } => self.read_chunked(ds, *addr, dims, needed),
        }
    }

    fn read_chunked(
        &self,
        ds: &Dataset,
        addr: u64,
        dims: &[u32],
        needed: usize,
    ) -> Result<Vec<u8>> {
        let rank = ds.space.dims().len();
        if dims.len() != rank + 1 {
            return Err(sofa_err(format!(
                "chunked layout has {} dimension(s), dataspace rank is {rank}",
                dims.len()
            )));
        }
        let elem = dims[rank] as usize;
        if elem != ds.dtype.size() {
            return Err(sofa_err(format!(
                "chunk element size {elem} disagrees with datatype size {}",
                ds.dtype.size()
            )));
        }
        validate_chunk_filters(&ds.filters, elem)?;
        if ds.space.count()? == 0 || addr == undef_addr(self.sb.off_size) {
            return Ok(vec![0; needed]);
        }
        let chunk_dims: Vec<usize> = dims[..rank].iter().map(|&d| d as usize).collect();
        if chunk_dims.contains(&0) {
            return Err(sofa_err("chunk dimension is zero"));
        }
        // HDF5 requires every chunk dimension to be no larger than its dataspace
        // dimension. Without this bound a malformed layout can claim
        // 2^30 x 2^30 x 2^30: the element product then panics in a debug build
        // and wraps to zero in release, where the walk silently returns an
        // all-zero HRIR instead of rejecting the file. The checked fold is the
        // second line of defence for any shape that still slips through.
        // Sabotage `ABRAS_SABOTAGE_SOFA_CHUNK_SHAPE=1` restores the unchecked
        // pre-fix walk so the malformed-shape test reds.
        let unchecked = sabotage_chunk_shape_unchecked();
        let space_dims = ds.space.dims();
        for k in 0..rank {
            if !unchecked && chunk_dims[k] > space_dims[k] {
                return Err(sofa_err(format!(
                    "chunk dimension {} in axis {k} exceeds the dataspace dimension {}",
                    chunk_dims[k], space_dims[k]
                )));
            }
        }
        let chunk_elems: usize = if unchecked {
            chunk_dims.iter().product()
        } else {
            chunk_dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| sofa_err("chunk element count overflows usize"))?
        };
        let chunk_bytes = chunk_elems
            .checked_mul(elem)
            .ok_or_else(|| sofa_err("chunk byte size overflows"))?;
        let mut out = vec![0u8; needed];
        let mut visited = 0usize;
        self.walk_chunk_btree(
            addr,
            rank,
            chunk_bytes,
            &chunk_dims,
            ds,
            &mut out,
            0,
            &mut visited,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_chunk_btree(
        &self,
        addr: u64,
        rank: usize,
        chunk_bytes: usize,
        chunk_dims: &[usize],
        ds: &Dataset,
        out: &mut [u8],
        depth: usize,
        visited: &mut usize,
    ) -> Result<()> {
        *visited += 1;
        if depth > 32 || *visited > 1_000_000 {
            return Err(sofa_err("chunk B-tree is cyclic or unreasonably large"));
        }
        let a = self.addrp(addr)?;
        if self.bin.slice(a, 4)? != b"TREE" {
            return Err(sofa_err(format!("bad chunk B-tree signature at {a:#x}")));
        }
        let node_type = self.bin.u8(a + 4)?;
        if node_type != 1 {
            return Err(sofa_err(format!(
                "expected a chunk B-tree at {a:#x}, found node type {node_type}"
            )));
        }
        let level = self.bin.u8(a + 5)?;
        let n = self.bin.u16(a + 6)? as usize;
        let key_size = 8 + 8 * (rank + 1);
        let mut pos = a + 8 + 2 * self.sb.off_size;
        for _ in 0..n {
            let key_pos = pos;
            let child = self.bin.uint(pos + key_size, self.sb.off_size)?;
            pos += key_size + self.sb.off_size;
            if level == 0 {
                self.place_chunk(child, key_pos, rank, chunk_bytes, chunk_dims, ds, out)?;
            } else {
                self.walk_chunk_btree(
                    child,
                    rank,
                    chunk_bytes,
                    chunk_dims,
                    ds,
                    out,
                    depth + 1,
                    visited,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn place_chunk(
        &self,
        addr: u64,
        key_pos: usize,
        rank: usize,
        chunk_bytes: usize,
        chunk_dims: &[usize],
        ds: &Dataset,
        out: &mut [u8],
    ) -> Result<()> {
        let bin = &self.bin;
        let chunk_size = bin.u32(key_pos)? as usize;
        let filter_mask = bin.u32(key_pos + 4)?;
        let mut offsets = Vec::with_capacity(rank + 1);
        for k in 0..=rank {
            offsets.push(bin.u64(key_pos + 8 + 8 * k)?);
        }
        if offsets[rank] != 0 {
            return Err(sofa_err("chunk key element-offset placeholder is non-zero"));
        }
        let chunk_addr = self.addrp(addr)?;
        let raw = if ds.filters.is_empty() {
            if filter_mask != 0 {
                return Err(sofa_err(format!(
                    "unfiltered chunk declares filter mask {filter_mask:#x}"
                )));
            }
            if chunk_size < chunk_bytes {
                return Err(sofa_err(format!(
                    "chunk declares {chunk_size} byte(s), expected at least {chunk_bytes}"
                )));
            }
            bin.slice(chunk_addr, chunk_bytes)?.to_vec()
        } else {
            let stored = bin.slice(chunk_addr, chunk_size)?;
            unfilter_chunk(&ds.filters, filter_mask, stored, chunk_bytes)?
        };
        let dims = ds.space.dims();
        let elem = ds.dtype.size();
        let mut strides = vec![elem; rank];
        for k in (0..rank.saturating_sub(1)).rev() {
            strides[k] = strides[k + 1]
                .checked_mul(dims[k + 1])
                .ok_or_else(|| sofa_err("dataset stride overflow"))?;
        }
        let chunk_elems: usize = chunk_dims.iter().product();
        let mut coords = vec![0usize; rank];
        for li in 0..chunk_elems {
            let mut rem = li;
            for k in (0..rank).rev() {
                coords[k] = rem % chunk_dims[k];
                rem /= chunk_dims[k];
            }
            let mut target = 0usize;
            let mut inside = true;
            for k in 0..rank {
                // Chunk keys are file data: a base offset near u64::MAX must
                // become an error, not overflow `usize` and panic in debug.
                let t = if sabotage_chunk_offset_wrap() {
                    (offsets[k] as usize).wrapping_add(coords[k])
                } else {
                    (offsets[k] as usize)
                        .checked_add(coords[k])
                        .ok_or_else(|| {
                            sofa_err(format!(
                                "chunk offset {} + {} in dimension {k} overflows usize",
                                offsets[k], coords[k]
                            ))
                        })?
                };
                if t >= dims[k] {
                    inside = false;
                    break;
                }
                target += t * strides[k];
            }
            if inside {
                let src = li * elem;
                let end = target + elem;
                if end > out.len() {
                    return Err(sofa_err("chunk write runs past the dataset"));
                }
                out[target..end].copy_from_slice(&raw[src..src + elem]);
            }
        }
        Ok(())
    }

    fn dataset_f64(&self, addr: u64) -> Result<(Space, Vec<f64>)> {
        let ds = self.dataset_meta(addr)?;
        let raw = self.dataset_raw(&ds)?;
        let vals = decode_f64(&ds.dtype, &raw, ds.space.count()?)
            .map_err(|e| sofa_err(format!("object at {addr:#x}: {e}")))?;
        Ok((ds.space, vals))
    }
}

// ---------------------------------------------------------------------------
// SOFA reading
// ---------------------------------------------------------------------------

impl Hdf5<'_> {
    fn object(&self, path: &str) -> Result<Option<u64>> {
        let mut addr = self.sb.root;
        for part in path.split('/').filter(|p| !p.is_empty()) {
            let links = self.links(addr)?;
            let Some(link) = links.iter().find(|l| l.name == part) else {
                return Ok(None);
            };
            addr = link.addr.ok_or_else(|| {
                sofa_err(format!("{path:?} resolves through a soft/external link"))
            })?;
        }
        Ok(Some(addr))
    }

    /// Resolve a SOFA dataset name. SOFA/netCDF files name the variable
    /// literally `Data.IR`, while some HDF5 writers nest the dotted name as a
    /// `/Data/IR` group path; accept both.
    fn sofa_dataset(&self, name: &str) -> Result<Option<u64>> {
        if let Some(addr) = self.object(name)? {
            return Ok(Some(addr));
        }
        if name.contains('.') {
            return self.object(&name.replace('.', "/"));
        }
        Ok(None)
    }
}

/// Read a SOFA file from disk.
pub fn read_sofa_file(path: &Path) -> Result<SimpleFreeFieldHrir> {
    let bytes = std::fs::read(path).map_err(|e| Error::InputUnreadable {
        path: path.to_path_buf(),
        msg: e.to_string(),
    })?;
    read_sofa_bytes(&bytes).map_err(|e| sofa_err(format!("{}: {e}", path.display())))
}

/// Parse a SOFA file already in memory.
pub fn read_sofa_bytes(bytes: &[u8]) -> Result<SimpleFreeFieldHrir> {
    let h5 = Hdf5::open(bytes)?;
    let attrs = h5.attributes(h5.sb.root)?;
    let metadata = read_metadata(&h5, &attrs)?;
    if metadata.conventions != "SOFA" {
        return Err(sofa_err(format!(
            "not a SOFA file: Conventions is {:?} (expected \"SOFA\")",
            metadata.conventions
        )));
    }
    if metadata.sofa_conventions != SOFA_CONVENTIONS {
        return Err(sofa_err(format!(
            "unsupported SOFA convention {:?}; this reader handles {SOFA_CONVENTIONS:?}",
            metadata.sofa_conventions
        )));
    }
    if !metadata.data_type.is_empty() && metadata.data_type != "FIR" {
        return Err(sofa_err(format!(
            "DataType is {:?}, but SimpleFreeFieldHRIR requires \"FIR\"",
            metadata.data_type
        )));
    }

    let ir_addr = h5
        .sofa_dataset("Data.IR")?
        .ok_or_else(|| sofa_err("missing required dataset Data.IR"))?;
    let (ir_space, ir) = h5.dataset_f64(ir_addr)?;
    let dims = match &ir_space {
        Space::Simple(d) if d.len() == 3 => d.clone(),
        other => {
            return Err(sofa_err(format!(
                "Data.IR must be a 3-D [M, R, N] dataset, got {}",
                other.describe()
            )));
        }
    };
    let (m, r, n) = (dims[0], dims[1], dims[2]);
    if m == 0 || r == 0 || n == 0 {
        return Err(sofa_err(format!(
            "Data.IR dimensions must be non-zero, got [M, R, N] = {dims:?}"
        )));
    }

    let sampling_rate_hz = read_sampling_rate(&h5, m)?;
    let delay_samples = read_delay(&h5, m, r)?;

    // AES69 gives SourcePosition the dimensions `IC, MC`: a single source
    // row is valid for any M and means every measurement shares that
    // direction. The typed record keeps one row per measurement, so the
    // singleton form is broadcast like a `[1, R]` Data.Delay row.
    let mut source_position = read_positions(&h5, "SourcePosition", &[1, m], true)?
        .ok_or_else(|| sofa_err("missing required dataset SourcePosition"))?;
    if m > 1 && source_position.len() == 1 && !sabotage_source_position_no_broadcast() {
        source_position = vec![source_position[0]; m];
    }
    let receiver_position = read_positions(&h5, "ReceiverPosition", &[r], true)?
        .ok_or_else(|| sofa_err("missing required dataset ReceiverPosition"))?;
    // AES69 lists ListenerPosition, ListenerView and ListenerUp as mandatory for
    // SimpleFreeFieldHRIR; a file without them is not this convention.
    let listener_position = read_positions(&h5, "ListenerPosition", &[1, m], true)?
        .ok_or_else(|| sofa_err("missing required dataset ListenerPosition"))?;
    let listener_view = read_positions(&h5, "ListenerView", &[1, m], true)?
        .ok_or_else(|| sofa_err("missing required dataset ListenerView"))?;
    let listener_up = read_positions(&h5, "ListenerUp", &[1, m], true)?
        .ok_or_else(|| sofa_err("missing required dataset ListenerUp"))?;
    let source_view = read_positions(&h5, "SourceView", &[1, m], false)?;
    let source_up = read_positions(&h5, "SourceUp", &[1, m], false)?;
    let emitter_position = read_positions(&h5, "EmitterPosition", &[1, m], false)?;

    check_dimension_scale(&h5, "M", m)?;
    check_dimension_scale(&h5, "R", r)?;
    check_dimension_scale(&h5, "N", n)?;
    check_dimension_scale(&h5, "C", 3)?;
    // SOFA defines I as the singleton dimension: always 1, never the number of
    // ListenerPosition rows (a valid file may broadcast ListenerPosition over
    // M measurements while the I scale stays 1).
    check_dimension_scale(
        &h5,
        "I",
        if sabotage_i_scale_reader() {
            listener_position.len()
        } else {
            1
        },
    )?;

    let position_metadata = read_position_metadata(&h5)?;
    let normalization = read_normalization(&h5)?;

    let sofa = SimpleFreeFieldHrir {
        metadata,
        m,
        r,
        n,
        sampling_rate_hz,
        ir,
        delay_samples,
        source_position,
        receiver_position,
        listener_position,
        listener_view,
        listener_up,
        source_view,
        source_up,
        emitter_position,
        position_metadata,
        normalization,
    };
    // Catches any internal inconsistency the checks above did not.
    sofa.validate()?;
    Ok(sofa)
}

fn read_metadata(h5: &Hdf5<'_>, attrs: &[RawAttr]) -> Result<SofaMetadata> {
    let mut md = SofaMetadata::default();
    let mut known = [
        "Conventions",
        "Version",
        "SOFAConventions",
        "SOFAConventionsVersion",
        "DataType",
        "RoomType",
        "Title",
        "DatabaseName",
        "ListenerShortName",
        "Organization",
        "AuthorContact",
        "License",
        "DateCreated",
        "DateModified",
        "Origin",
        "References",
        "Comment",
        "History",
        "ApplicationName",
        "ApplicationVersion",
        "APIName",
        "APIVersion",
        "SourceName",
        "ReceiverName",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<std::collections::BTreeSet<String>>();

    let get = |name: &str| -> Result<Option<String>> {
        if let Some(v) = h5.attr_string(attrs, name)? {
            return Ok(Some(v));
        }
        Ok(None)
    };
    // Required convention markers stay empty when absent so the caller rejects
    // the file instead of silently treating it as SimpleFreeFieldHRIR.
    md.conventions = get("Conventions")?.unwrap_or_default();
    md.sofa_conventions = get("SOFAConventions")?.unwrap_or_default();
    md.data_type = get("DataType")?.unwrap_or_default();
    md.version = get("Version")?.unwrap_or_else(|| SOFA_VERSION.to_string());
    md.sofa_conventions_version =
        get("SOFAConventionsVersion")?.unwrap_or_else(|| SOFA_CONVENTIONS_VERSION.to_string());
    md.room_type = get("RoomType")?.unwrap_or_default();
    md.title = get("Title")?.unwrap_or_default();
    md.database_name = get("DatabaseName")?.unwrap_or_default();
    md.listener_short_name = get("ListenerShortName")?.unwrap_or_default();
    md.organization = get("Organization")?.unwrap_or_default();
    md.author_contact = get("AuthorContact")?.unwrap_or_default();
    md.license = get("License")?.unwrap_or_default();
    md.date_created = get("DateCreated")?.unwrap_or_default();
    md.date_modified = get("DateModified")?.unwrap_or_default();
    md.origin = get("Origin")?.unwrap_or_default();
    md.references = get("References")?.unwrap_or_default();
    md.comment = get("Comment")?.unwrap_or_default();
    md.history = get("History")?.unwrap_or_default();
    md.application_name = get("ApplicationName")?.unwrap_or_default();
    md.application_version = get("ApplicationVersion")?.unwrap_or_default();
    md.api_name = get("APIName")?.unwrap_or_default();
    md.api_version = get("APIVersion")?.unwrap_or_default();
    md.source_name = get("SourceName")?;
    md.receiver_name = get("ReceiverName")?;

    for attr in attrs {
        if known.contains(attr.name.as_str()) {
            continue;
        }
        if let Ok(Some(value)) = h5.attr_string(attrs, &attr.name) {
            known.insert(attr.name.clone());
            md.extra.insert(attr.name.clone(), value);
        }
    }
    Ok(md)
}

fn read_sampling_rate(h5: &Hdf5<'_>, m: usize) -> Result<f64> {
    let addr = h5
        .sofa_dataset("Data.SamplingRate")?
        .ok_or_else(|| sofa_err("missing required dataset Data.SamplingRate"))?;
    let (space, values) = h5.dataset_f64(addr)?;
    let dims = space.dims();
    let valid = matches!(space, Space::Scalar)
        || dims.is_empty()
        || dims == [1]
        || dims == [m]
        || dims == [1, m]
        || dims == [m, 1];
    if !valid {
        return Err(sofa_err(format!(
            "Data.SamplingRate has dimensions {}, expected [I, M] with I=1",
            space.describe()
        )));
    }
    let Some(&first) = values.first() else {
        return Err(sofa_err("Data.SamplingRate is empty"));
    };
    if values.iter().any(|v| *v != first) {
        return Err(sofa_err(
            "Data.SamplingRate values are not all equal; per-measurement rates are not supported",
        ));
    }
    if !first.is_finite() || first <= 0.0 {
        return Err(sofa_err(format!(
            "Data.SamplingRate must be finite and positive, got {first}"
        )));
    }
    Ok(first)
}

/// Interpret the stored `Data.Delay` shape.
///
/// AES69 defines `Data.Delay` as `[M, R]`. The reader also accepts the two
/// broadcast forms real writers produce: a `[1, R]` row repeated for every
/// measurement, and, when `R == 1`, a 1-D `[M]` column (the squeezed `[M, 1]`
/// array). A `[M]` column is one delay *per measurement*: treating it as the
/// `[1, R]` row would silently give every measurement the first delay and drop
/// the measured ITD of all the others.
fn delay_from_dims(space: &Space, values: Vec<f64>, m: usize, r: usize) -> Result<Vec<f64>> {
    let dims = space.dims();
    if dims == [m, r] {
        return Ok(values);
    }
    // Squeezed [M, 1] column, M > 1: one delay per measurement.
    if r == 1 && m > 1 && dims == [m] {
        if values.len() != m {
            return Err(sofa_err(format!(
                "Data.Delay has {} values but M = {m}",
                values.len()
            )));
        }
        if sabotage_delay_mono_broadcast() {
            return Ok(vec![values[0]; m]);
        }
        return Ok(values);
    }
    // [1, R] row, or its 1-D squeeze [R] when M == 1, or the singleton [1]
    // when R == 1: one row of per-receiver delays for every measurement.
    if dims == [1, r] || (m == 1 && dims == [r]) || (r == 1 && dims == [1]) {
        let row = &values[..r.min(values.len())];
        if row.len() != r {
            return Err(sofa_err(format!(
                "Data.Delay has {} values but R = {r}",
                values.len()
            )));
        }
        let mut out = Vec::with_capacity(m * r);
        for _ in 0..m {
            out.extend_from_slice(row);
        }
        return Ok(out);
    }
    Err(sofa_err(format!(
        "Data.Delay has dimensions {}, expected [M, R] = [{m}, {r}], [1, R], \
         or a squeezed [M] column when R = 1",
        space.describe()
    )))
}

/// Read the mandatory AES69 `Data.Delay` dataset.
///
/// The convention marks `Data.Delay` mandatory for `SimpleFreeFieldHRIR`: it is
/// the per-measurement delay *additional* to `Data.IR`, and a missing dataset
/// is not the same as an all-zero one. The reader used to substitute zeros
/// silently, which hid a malformed file; that is an explicit error now.
/// `ABRAS_SABOTAGE_SOFA_MISSING_DELAY_DEFAULT=1` restores the silent zero fill
/// so `missing_data_delay_is_rejected_not_defaulted` goes red.
fn read_delay(h5: &Hdf5<'_>, m: usize, r: usize) -> Result<Vec<f64>> {
    let Some(addr) = h5.sofa_dataset("Data.Delay")? else {
        if sabotage_missing_delay_default() {
            return Ok(vec![0.0; m * r]);
        }
        return Err(sofa_err(
            "missing required dataset Data.Delay (AES69 marks it mandatory for \
             SimpleFreeFieldHRIR; write all-zero delays when the stored IRs already \
             carry the propagation delay)",
        ));
    };
    let (space, values) = h5.dataset_f64(addr)?;
    delay_from_dims(&space, values, m, r)
}

fn read_positions(
    h5: &Hdf5<'_>,
    name: &str,
    allowed_rows: &[usize],
    required: bool,
) -> Result<Option<Vec<[f64; 3]>>> {
    let Some(addr) = h5.object(name)? else {
        if required {
            return Err(sofa_err(format!("missing required dataset {name}")));
        }
        return Ok(None);
    };
    let (space, values) = h5.dataset_f64(addr)?;
    let dims = space.dims();
    let rows = match dims {
        [rows, 3] => *rows,
        [rows, 3, 1] => *rows,
        _ => {
            return Err(sofa_err(format!(
                "{name} has dimensions {}, expected [rows, 3]",
                space.describe()
            )));
        }
    };
    if !allowed_rows.contains(&rows) {
        return Err(sofa_err(format!(
            "{name} has {rows} row(s), expected one of {allowed_rows:?}"
        )));
    }
    if values.len() != rows * 3 {
        return Err(sofa_err(format!(
            "{name} has {} values, expected {}",
            values.len(),
            rows * 3
        )));
    }
    let mut out = Vec::with_capacity(rows);
    for row in values.as_chunks::<3>().0 {
        out.push([row[0], row[1], row[2]]);
    }
    Ok(Some(out))
}

fn check_dimension_scale(h5: &Hdf5<'_>, name: &str, expected: usize) -> Result<()> {
    let Some(addr) = h5.object(name)? else {
        return Ok(());
    };
    let ds = h5.dataset_meta(addr)?;
    let dims = ds.space.dims();
    if dims.len() != 1 || dims[0] != expected {
        return Err(sofa_err(format!(
            "dimension dataset {name} declares {}, but the data imply {expected}",
            ds.space.describe()
        )));
    }
    Ok(())
}

fn read_position_metadata(h5: &Hdf5<'_>) -> Result<PositionMetadata> {
    let mut pm = PositionMetadata::default();
    let read = |name: &str, ty: &mut String, units: &mut String| -> Result<()> {
        let Some(addr) = h5.object(name)? else {
            return Ok(());
        };
        let attrs = h5.attributes(addr)?;
        if let Some(v) = h5.attr_string(&attrs, "Type")? {
            *ty = v;
        }
        if let Some(v) = h5.attr_string(&attrs, "Units")? {
            *units = v;
        }
        Ok(())
    };
    read(
        "ListenerPosition",
        &mut pm.listener_type,
        &mut pm.listener_units,
    )?;
    read(
        "ListenerView",
        &mut pm.listener_view_type,
        &mut pm.listener_view_units,
    )?;
    read("SourcePosition", &mut pm.source_type, &mut pm.source_units)?;
    read(
        "SourceView",
        &mut pm.source_view_type,
        &mut pm.source_view_units,
    )?;
    read(
        "ReceiverPosition",
        &mut pm.receiver_type,
        &mut pm.receiver_units,
    )?;
    read(
        "EmitterPosition",
        &mut pm.emitter_type,
        &mut pm.emitter_units,
    )?;
    Ok(pm)
}

fn read_normalization(h5: &Hdf5<'_>) -> Result<Option<Normalization>> {
    let Some(addr) = h5.object("Normalization")? else {
        return Ok(None);
    };
    let (_, values) = h5.dataset_f64(addr)?;
    let method = *values
        .first()
        .ok_or_else(|| sofa_err("Normalization dataset is empty"))?;
    let attrs = h5.attributes(addr)?;
    Ok(Some(Normalization {
        method,
        description: h5.attr_string(&attrs, "Description")?,
        references: h5.attr_string(&attrs, "References")?,
        uri: h5.attr_string(&attrs, "URI")?,
    }))
}

// ---------------------------------------------------------------------------
// SOFA writing (classic HDF5: superblock v0, object headers v1, compact links)
// ---------------------------------------------------------------------------

struct Out {
    buf: Vec<u8>,
}

impl Out {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn len(&self) -> usize {
        self.buf.len()
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    fn zeros(&mut self, n: usize) {
        self.buf.resize(self.buf.len() + n, 0);
    }

    fn align8(&mut self) {
        while !self.buf.len().is_multiple_of(8) {
            self.buf.push(0);
        }
    }

    fn patch_u64(&mut self, at: usize, v: u64) {
        self.buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn data(&mut self, bytes: &[u8]) -> u64 {
        self.align8();
        let addr = self.buf.len() as u64;
        self.bytes(bytes);
        addr
    }

    fn oh(&mut self, messages: &[(u16, Vec<u8>)]) -> Result<u64> {
        let bytes = oh_v1(messages)?;
        self.align8();
        let addr = self.buf.len() as u64;
        self.bytes(&bytes);
        Ok(addr)
    }
}

fn oh_v1(messages: &[(u16, Vec<u8>)]) -> Result<Vec<u8>> {
    if messages.len() > u16::MAX as usize {
        return Err(sofa_err("too many object header messages"));
    }
    let mut payload = Vec::new();
    for (typ, data) in messages {
        let padded = data.len().div_ceil(8) * 8;
        // The size field is 16 bits and stores the *padded* length. Checking
        // the raw length let a 65529..=65535-byte payload pad to 65536 and
        // wrap to 0, truncating the message and misaligning every following
        // header.
        let over = if sabotage_oh_pad_check() {
            data.len() > u16::MAX as usize
        } else {
            padded > u16::MAX as usize
        };
        if over {
            return Err(sofa_err(format!(
                "object header message is too large: {} data byte(s) pad to {padded}",
                data.len()
            )));
        }
        payload.extend_from_slice(&typ.to_le_bytes());
        payload.extend_from_slice(&(padded as u16).to_le_bytes());
        payload.push(0); // flags
        payload.extend_from_slice(&[0, 0, 0]);
        payload.extend_from_slice(data);
        payload.resize(payload.len() + (padded - data.len()), 0);
    }
    if payload.len() > u32::MAX as usize {
        return Err(sofa_err("object header payload is too large"));
    }
    let mut out = Vec::with_capacity(16 + payload.len());
    out.push(1); // version
    out.push(0); // reserved
    out.extend_from_slice(&(messages.len() as u16).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // reference count
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn ds_v1(dims: &[u64]) -> Vec<u8> {
    let mut out = vec![1u8, dims.len() as u8, 0];
    out.extend_from_slice(&[0; 5]);
    for &d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out
}

fn dt_f64() -> Vec<u8> {
    // v1, float, little-endian, implied MSB, sign bit at 63 (bits 8-15).
    let mut out = vec![0x11, 0x20, 0x3F, 0x00];
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // bit offset
    out.extend_from_slice(&64u16.to_le_bytes()); // precision
    out.push(52); // exponent location
    out.push(11); // exponent size
    out.push(0); // mantissa location
    out.push(52); // mantissa size
    out.extend_from_slice(&1023u32.to_le_bytes()); // exponent bias
    out
}

fn dt_i32() -> Vec<u8> {
    let mut out = vec![0x10, 0x08, 0x00, 0x00]; // v1, fixed-point, signed
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out
}

fn dt_str(size: usize) -> Vec<u8> {
    let mut out = vec![0x13, 0x00, 0x00, 0x00]; // v1, string, null-terminated ASCII
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.push(0); // padding: null terminate
    out.push(0); // character set: ASCII
    out
}

fn layout_contiguous(addr: u64, size: u64) -> Vec<u8> {
    let mut out = vec![3u8, 1u8];
    out.extend_from_slice(&addr.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out
}

fn attr_str(name: &str, value: &str) -> Result<Vec<u8>> {
    // The name-size field counts the trailing NUL. A name of `u16::MAX` bytes
    // needs `u16::MAX + 1` field bytes and used to wrap to 0; the writer must
    // refuse it instead of emitting an attribute with an empty name.
    let name_limit = if sabotage_oh_pad_check() {
        u16::MAX as usize
    } else {
        u16::MAX as usize - 1
    };
    if name.is_empty() || name.len() > name_limit {
        return Err(sofa_err(format!("invalid attribute name {name:?}")));
    }
    if name.as_bytes().contains(&0) || value.as_bytes().contains(&0) {
        return Err(sofa_err(format!(
            "attribute {name:?} contains an embedded NUL"
        )));
    }
    let name_bytes = {
        let mut v = name.as_bytes().to_vec();
        v.push(0);
        v
    };
    let value_bytes = {
        let mut v = value.as_bytes().to_vec();
        v.push(0);
        v
    };
    let dt = dt_str(value_bytes.len());
    let ds = ds_v1(&[]);
    let mut out = vec![1u8, 0u8];
    out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(&(dt.len() as u16).to_le_bytes());
    out.extend_from_slice(&(ds.len() as u16).to_le_bytes());
    append_padded(&mut out, &name_bytes);
    append_padded(&mut out, &dt);
    append_padded(&mut out, &ds);
    out.extend_from_slice(&value_bytes);
    Ok(out)
}

fn append_padded(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(bytes);
    while !out.len().is_multiple_of(8) {
        out.push(0);
    }
}

fn dataset_messages(
    dims: &[u64],
    dtype: Vec<u8>,
    layout: Vec<u8>,
    attrs: Vec<Vec<u8>>,
) -> Vec<(u16, Vec<u8>)> {
    let mut msgs = vec![
        (MSG_DATASPACE, ds_v1(dims)),
        (MSG_DATATYPE, dtype),
        (MSG_LAYOUT, layout),
    ];
    for attr in attrs {
        msgs.push((MSG_ATTRIBUTE, attr));
    }
    msgs
}

fn group_messages(children: &[(String, u64)], attrs: Vec<Vec<u8>>) -> Vec<(u16, Vec<u8>)> {
    let mut msgs = Vec::new();
    let mut li = vec![0u8, 0u8];
    li.extend_from_slice(&u64::MAX.to_le_bytes());
    li.extend_from_slice(&u64::MAX.to_le_bytes());
    msgs.push((MSG_LINK_INFO, li));
    for (name, addr) in children {
        let mut lm = vec![1u8, 0u8, name.len() as u8];
        lm.extend_from_slice(name.as_bytes());
        lm.extend_from_slice(&addr.to_le_bytes());
        msgs.push((MSG_LINK, lm));
    }
    for attr in attrs {
        msgs.push((MSG_ATTRIBUTE, attr));
    }
    msgs
}

fn f64_bytes(values: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn position_bytes(rows: &[[f64; 3]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * 3);
    for row in rows {
        out.extend_from_slice(row);
    }
    out
}

fn metadata_attrs(md: &SofaMetadata) -> Result<Vec<Vec<u8>>> {
    let mut pairs: Vec<(&str, &str)> = vec![
        ("Conventions", &md.conventions),
        ("Version", &md.version),
        ("SOFAConventions", &md.sofa_conventions),
        ("SOFAConventionsVersion", &md.sofa_conventions_version),
        ("DataType", &md.data_type),
        ("RoomType", &md.room_type),
        ("Title", &md.title),
        ("DatabaseName", &md.database_name),
        ("ListenerShortName", &md.listener_short_name),
        ("Organization", &md.organization),
        ("AuthorContact", &md.author_contact),
        ("License", &md.license),
        ("DateCreated", &md.date_created),
        ("DateModified", &md.date_modified),
        ("Origin", &md.origin),
        ("References", &md.references),
        ("Comment", &md.comment),
        ("History", &md.history),
        ("ApplicationName", &md.application_name),
        ("ApplicationVersion", &md.application_version),
        ("APIName", &md.api_name),
        ("APIVersion", &md.api_version),
    ];
    if let Some(v) = &md.source_name {
        pairs.push(("SourceName", v));
    }
    if let Some(v) = &md.receiver_name {
        pairs.push(("ReceiverName", v));
    }
    let mut out = Vec::new();
    for (name, value) in pairs {
        out.push(attr_str(name, value)?);
    }
    for (name, value) in &md.extra {
        out.push(attr_str(name, value)?);
    }
    Ok(out)
}

/// Encode a SOFA record as HDF5 bytes.
pub fn write_sofa_bytes(sofa: &SimpleFreeFieldHrir) -> Result<Vec<u8>> {
    sofa.validate()?;
    if sofa.metadata.conventions != "SOFA" {
        return Err(sofa_err("metadata.conventions must be \"SOFA\""));
    }
    let mut out = Out::new();
    write_superblock_placeholder(&mut out);

    // /Data datasets -------------------------------------------------------
    let ir_data = out.data(&f64_bytes(&sofa.ir));
    let ir_oh = out.oh(&dataset_messages(
        &[sofa.m as u64, sofa.r as u64, sofa.n as u64],
        dt_f64(),
        layout_contiguous(ir_data, (sofa.ir.len() * 8) as u64),
        Vec::new(),
    ))?;

    let rate_data = out.data(&f64_bytes(&[sofa.sampling_rate_hz]));
    let rate_oh = out.oh(&dataset_messages(
        &[1],
        dt_f64(),
        layout_contiguous(rate_data, 8),
        vec![attr_str("Units", "hertz")?],
    ))?;

    let delay_data = out.data(&f64_bytes(&sofa.delay_samples));
    let delay_oh = out.oh(&dataset_messages(
        &[sofa.m as u64, sofa.r as u64],
        dt_f64(),
        layout_contiguous(delay_data, (sofa.delay_samples.len() * 8) as u64),
        Vec::new(),
    ))?;

    // Root datasets --------------------------------------------------------
    // SOFA/netCDF4 names these variables literally `Data.IR`, `Data.Delay` and
    // `Data.SamplingRate`, so they are flat root links, not a `/Data` group.
    let mut children: Vec<(String, u64)> = vec![
        ("Data.IR".to_string(), ir_oh),
        ("Data.SamplingRate".to_string(), rate_oh),
        ("Data.Delay".to_string(), delay_oh),
    ];

    let add_positions = |out: &mut Out,
                         children: &mut Vec<(String, u64)>,
                         name: &str,
                         rows: &[[f64; 3]],
                         dims: &[u64],
                         attrs: Vec<Vec<u8>>|
     -> Result<()> {
        let vals = position_bytes(rows);
        let addr = out.data(&f64_bytes(&vals));
        let oh = out.oh(&dataset_messages(
            dims,
            dt_f64(),
            layout_contiguous(addr, (vals.len() * 8) as u64),
            attrs,
        ))?;
        children.push((name.to_string(), oh));
        Ok(())
    };

    add_positions(
        &mut out,
        &mut children,
        "ListenerPosition",
        &sofa.listener_position,
        &[sofa.listener_position.len() as u64, 3],
        vec![
            attr_str("Type", &sofa.position_metadata.listener_type)?,
            attr_str("Units", &sofa.position_metadata.listener_units)?,
        ],
    )?;
    add_positions(
        &mut out,
        &mut children,
        "ListenerView",
        &sofa.listener_view,
        &[sofa.listener_view.len() as u64, 3],
        vec![
            attr_str("Type", &sofa.position_metadata.listener_view_type)?,
            attr_str("Units", &sofa.position_metadata.listener_view_units)?,
        ],
    )?;
    add_positions(
        &mut out,
        &mut children,
        "ListenerUp",
        &sofa.listener_up,
        &[sofa.listener_up.len() as u64, 3],
        Vec::new(),
    )?;
    add_positions(
        &mut out,
        &mut children,
        "SourcePosition",
        &sofa.source_position,
        &[sofa.m as u64, 3],
        vec![
            attr_str("Type", &sofa.position_metadata.source_type)?,
            attr_str("Units", &sofa.position_metadata.source_units)?,
        ],
    )?;
    add_positions(
        &mut out,
        &mut children,
        "ReceiverPosition",
        &sofa.receiver_position,
        &[sofa.r as u64, 3, 1],
        vec![
            attr_str("Type", &sofa.position_metadata.receiver_type)?,
            attr_str("Units", &sofa.position_metadata.receiver_units)?,
        ],
    )?;
    if let Some(rows) = &sofa.source_view {
        add_positions(
            &mut out,
            &mut children,
            "SourceView",
            rows,
            &[rows.len() as u64, 3],
            vec![
                attr_str("Type", &sofa.position_metadata.source_view_type)?,
                attr_str("Units", &sofa.position_metadata.source_view_units)?,
            ],
        )?;
    }
    if let Some(rows) = &sofa.source_up {
        add_positions(
            &mut out,
            &mut children,
            "SourceUp",
            rows,
            &[rows.len() as u64, 3],
            Vec::new(),
        )?;
    }
    if let Some(rows) = &sofa.emitter_position {
        add_positions(
            &mut out,
            &mut children,
            "EmitterPosition",
            rows,
            &[rows.len() as u64, 3],
            vec![
                attr_str("Type", &sofa.position_metadata.emitter_type)?,
                attr_str("Units", &sofa.position_metadata.emitter_units)?,
            ],
        )?;
    }

    if let Some(norm) = &sofa.normalization {
        if !norm.method.is_finite() {
            return Err(sofa_err("Normalization.method is not finite"));
        }
        let addr = out.data(&f64_bytes(&[norm.method]));
        let mut attrs = Vec::new();
        if let Some(v) = &norm.description {
            attrs.push(attr_str("Description", v)?);
        }
        if let Some(v) = &norm.references {
            attrs.push(attr_str("References", v)?);
        }
        if let Some(v) = &norm.uri {
            attrs.push(attr_str("URI", v)?);
        }
        let oh = out.oh(&dataset_messages(
            &[1],
            dt_f64(),
            layout_contiguous(addr, 8),
            attrs,
        ))?;
        children.push(("Normalization".to_string(), oh));
    }

    // netCDF4-style dimension datasets: the dataspace extent carries the value
    // and no storage is allocated. netCDF4 additionally links a scale to its
    // variables through CLASS/NAME, `_Netcdf4Dimid` and a DIMENSION_LIST of
    // object references (variable-length data, which this writer deliberately
    // does not emit), so netCDF4 tools see these as ordinary 1-D variables and
    // infer dimension names from each variable's own shape; the crate's reader
    // checks the extents directly. SOFA defines I as the singleton dimension
    // (always 1) and S as a string length; neither follows the
    // ListenerPosition row count.
    let i_extent = if sabotage_i_scale_writer() {
        sofa.listener_position.len() as u64
    } else {
        1
    };
    let dimensions: [(&str, u64); 7] = [
        ("M", sofa.m as u64),
        ("R", sofa.r as u64),
        ("N", sofa.n as u64),
        ("C", 3),
        ("I", i_extent),
        ("E", 1),
        ("S", 0),
    ];
    for (name, extent) in dimensions {
        let oh = out.oh(&dataset_messages(
            &[extent],
            dt_i32(),
            layout_contiguous(u64::MAX, 0),
            Vec::new(),
        ))?;
        children.push((name.to_string(), oh));
    }

    let root_oh = out.oh(&group_messages(&children, metadata_attrs(&sofa.metadata)?))?;
    let eof = out.len() as u64;
    out.patch_u64(40, eof);
    out.patch_u64(64, root_oh);
    Ok(out.buf)
}

fn write_superblock_placeholder(out: &mut Out) {
    out.bytes(HDF5_SIG);
    out.u8(0); // superblock version
    out.u8(0); // free-space storage version
    out.u8(0); // root group symbol table entry version
    out.u8(0); // reserved
    out.u8(0); // shared header message version
    out.u8(8); // size of offsets
    out.u8(8); // size of lengths
    out.u8(0); // reserved
    out.u16(4); // group leaf node K
    out.u16(16); // group internal node K
    out.u32(0); // file consistency flags
    out.u64(0); // base address
    out.u64(u64::MAX); // free-space info address
    out.u64(0); // end-of-file address (patched)
    out.u64(u64::MAX); // driver information address
    out.u64(0); // root entry: link name offset
    out.u64(0); // root entry: object header address (patched)
    out.u32(0); // root entry: cache type
    out.u32(0); // root entry: reserved
    out.zeros(16); // root entry: scratch-pad
}

/// Write a SOFA record to disk.
pub fn write_sofa_file(path: &Path, sofa: &SimpleFreeFieldHrir) -> Result<()> {
    let bytes = write_sofa_bytes(sofa)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// FMM-BEM result -> SimpleFreeFieldHRIR export
// ---------------------------------------------------------------------------

/// Default number of directions in a BEM -> SOFA export grid.
///
/// AES69 `SimpleFreeFieldHRIR` sets in circulation use 256-1200 directions;
/// 512 sits in that range and is a whole multiple of the solver's own work unit
/// (one reciprocal adjoint solve per ear per anchor frequency serves every
/// direction), so the grid size does not change the solve cost.
pub const BEM_SOFA_DIRECTION_COUNT: usize = 512;
/// Smallest direction count accepted by [`bem_sofa_direction_grid`].
pub const BEM_SOFA_MIN_DIRECTIONS: usize = 256;
/// Largest direction count accepted by [`bem_sofa_direction_grid`].
pub const BEM_SOFA_MAX_DIRECTIONS: usize = 1200;
/// `Data.SamplingRate` used for BEM exports: 48 kHz, the renderer's base rate.
pub const BEM_SOFA_SAMPLE_RATE_HZ: u32 = 48_000;
/// IR length used for BEM exports.
///
/// 4096 samples is 85.33 ms at 48 kHz and a power of two, so the synthesizer's
/// inverse FFT length equals the stored length and the whole transform is kept.
pub const BEM_SOFA_IR_LEN: usize = 4096;

/// A deterministic, stated direction grid for BEM -> SOFA export.
///
/// Directions are a spherical Fibonacci lattice in the solver's frame
/// (`+x` front, `+y` left, `+z` up), all at `distance_m` from the origin:
/// for `i` in `0..count`,
/// `z = 1 - (2i + 1)/count`, `phi = i * pi * (3 - sqrt(5))`,
/// `p = distance_m * (sqrt(1 - z^2) cos(phi), sqrt(1 - z^2) sin(phi), z)`.
/// The lattice is reproducible bit-for-bit for a given `(count, distance_m)`.
pub fn bem_sofa_direction_grid(count: usize, distance_m: f64) -> Result<Vec<[f64; 3]>> {
    if !(BEM_SOFA_MIN_DIRECTIONS..=BEM_SOFA_MAX_DIRECTIONS).contains(&count) {
        return Err(sofa_err(format!(
            "direction count must be in {BEM_SOFA_MIN_DIRECTIONS}..={BEM_SOFA_MAX_DIRECTIONS}, \
             got {count}"
        )));
    }
    if !distance_m.is_finite() || distance_m <= 0.0 {
        return Err(sofa_err(format!(
            "direction distance must be finite and positive, got {distance_m}"
        )));
    }
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let z = 1.0 - (2.0 * i as f64 + 1.0) / count as f64;
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden_angle * i as f64;
        out.push([
            distance_m * r_xy * phi.cos(),
            distance_m * r_xy * phi.sin(),
            distance_m * z,
        ]);
    }
    Ok(out)
}

/// Synthesize bilateral HRIRs for `directions` with the public FMM-BEM solver.
///
/// `ir_len` must be a power of two and at least 256. The solver's synthesizer
/// chooses `ir_len.next_power_of_two().max(256)` as its inverse-FFT length, so
/// any other value would silently truncate the inverse transform; this wrapper
/// rejects it instead. The returned vectors are exactly `ir_len` samples per ear
/// per direction, in `directions` order, and are the values the SOFA conversion
/// stores without shortening them.
pub fn synthesize_bem_hrirs(
    solver: &FmmBemSolver,
    directions: &[[f64; 3]],
    sample_rate_hz: u32,
    ir_len: usize,
    atmosphere: &AtmosphereCfg,
    use_cuda: bool,
) -> Result<Vec<(Vec<f64>, Vec<f64>)>> {
    if directions.is_empty() {
        return Err(sofa_err("BEM HRIR synthesis needs at least one direction"));
    }
    if sample_rate_hz == 0 {
        return Err(sofa_err("sample rate must be non-zero"));
    }
    if ir_len < 256 || !ir_len.is_power_of_two() {
        return Err(sofa_err(format!(
            "ir_len must be a power of two >= 256, got {ir_len}; the BEM synthesizer's \
             inverse FFT would otherwise be truncated"
        )));
    }
    if directions.iter().any(|p| p.iter().any(|v| !v.is_finite())) {
        return Err(sofa_err("direction coordinates must be finite"));
    }
    atmosphere
        .validate()
        .map_err(|e| sofa_err(format!("invalid atmosphere: {e}")))?;

    let hrirs = solver.synthesize_binaural_irs_with_cuda(
        directions,
        sample_rate_hz,
        ir_len,
        atmosphere,
        use_cuda,
    );
    if hrirs.len() != directions.len() {
        return Err(sofa_err(format!(
            "BEM synthesizer returned {} direction(s), expected {}",
            hrirs.len(),
            directions.len()
        )));
    }
    for (i, (left, right)) in hrirs.iter().enumerate() {
        if left.len() != ir_len || right.len() != ir_len {
            return Err(sofa_err(format!(
                "BEM IR {i} has lengths ({}, {}), expected ({ir_len}, {ir_len})",
                left.len(),
                right.len()
            )));
        }
        if left.iter().chain(right).any(|v| !v.is_finite()) {
            return Err(sofa_err(format!("BEM IR {i} contains a non-finite sample")));
        }
    }
    Ok(hrirs)
}

/// Convert a solver-frame Cartesian triple (`+x` front, `+y` left, `+z` up) to
/// the SOFA spherical triple `(azimuth°, elevation°, radius m)` used by
/// `SourcePosition`; the inverse of the conversion in the SOFA adapters.
fn cartesian_to_sofa_spherical(p: [f64; 3]) -> [f64; 3] {
    let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let azimuth = p[1].atan2(p[0]).to_degrees();
    let elevation = if radius > 0.0 {
        (p[2] / radius).clamp(-1.0, 1.0).asin().to_degrees()
    } else {
        0.0
    };
    [azimuth, elevation, radius]
}

/// Assemble a `SimpleFreeFieldHRIR` record from bilateral BEM HRIRs.
///
/// `directions` is the measurement axis in the solver's Cartesian frame
/// (`+x` front, `+y` left, `+z` up), and `hrirs[m]` is `(left, right)` for
/// `directions[m]`. `Data.IR` is layout `[M, R, N]` with `R = 2` and receivers
/// ordered left, right. Every sample is copied unchanged, so `n` is the common
/// solver IR length and no tail is dropped.
///
/// `ReceiverPosition` holds the solver's blocked-ear-canal element centroids,
/// the same points the reciprocal solve uses as virtual microphones.
/// `Data.Delay` is zero: AES69 defines it as the *additional* delay on top of
/// the stored IR, and the synthesized IR already contains the renderer's 1 ms
/// causal pre-delay (48 samples at 48 kHz).
///
/// Provenance attributes name abras and the actual synthesis chain; the exported
/// set is synthetic, not measured. `SourcePosition` is written in the AES69
/// `SimpleFreeFieldHRIR` form: spherical triples (`Type = "spherical"`,
/// `Units = "degree, degree, metre"`), azimuth counter-clockwise from `+x`,
/// elevation above the `x-y` plane and range in metres.
pub fn sofa_from_bem_hrirs(
    solver: &FmmBemSolver,
    directions: &[[f64; 3]],
    hrirs: &[(Vec<f64>, Vec<f64>)],
    sample_rate_hz: f64,
) -> Result<SimpleFreeFieldHrir> {
    if directions.is_empty() {
        return Err(sofa_err("BEM export needs at least one direction"));
    }
    if directions.len() != hrirs.len() {
        return Err(sofa_err(format!(
            "BEM export has {} direction(s) but {} IR pair(s)",
            directions.len(),
            hrirs.len()
        )));
    }
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(sofa_err(format!(
            "sampling rate must be finite and positive, got {sample_rate_hz}"
        )));
    }
    let n = hrirs[0].0.len();
    if n == 0 {
        return Err(sofa_err("BEM IRs are empty"));
    }
    for (m, (left, right)) in hrirs.iter().enumerate() {
        if left.len() != n || right.len() != n {
            return Err(sofa_err(format!(
                "BEM IR {m} has lengths ({}, {}), expected ({n}, {n})",
                left.len(),
                right.len()
            )));
        }
        if left.iter().chain(right).any(|v| !v.is_finite()) {
            return Err(sofa_err(format!("BEM IR {m} contains a non-finite sample")));
        }
    }
    for (m, direction) in directions.iter().enumerate() {
        if direction.iter().any(|v| !v.is_finite()) {
            return Err(sofa_err(format!(
                "direction {m} contains a non-finite coordinate"
            )));
        }
        // The origin is not a direction: `cartesian_to_sofa_spherical` used to
        // export it as azimuth 0 / elevation 0, a silent source at the front.
        if direction[0] == 0.0
            && direction[1] == 0.0
            && direction[2] == 0.0
            && !sabotage_origin_as_front()
        {
            return Err(sofa_err(format!(
                "direction {m} is the origin (zero-length cartesian vector); \
                 a source direction must be non-zero"
            )));
        }
    }
    let left = solver
        .elements
        .get(solver.left_ear_elem)
        .ok_or_else(|| sofa_err("solver left ear element index is out of range"))?;
    let right = solver
        .elements
        .get(solver.right_ear_elem)
        .ok_or_else(|| sofa_err("solver right ear element index is out of range"))?;
    if solver.left_ear_elem == solver.right_ear_elem {
        return Err(sofa_err(
            "solver left and right ear element indices are identical",
        ));
    }

    let m = directions.len();
    let r = 2usize;
    let mut ir = Vec::with_capacity(m * r * n);
    for (left_ir, right_ir) in hrirs {
        ir.extend_from_slice(left_ir);
        ir.extend_from_slice(right_ir);
    }
    let sofa = SimpleFreeFieldHrir {
        metadata: bem_sofa_metadata(directions, n, sample_rate_hz, solver.elements.len()),
        m,
        r,
        n,
        sampling_rate_hz: sample_rate_hz,
        ir,
        delay_samples: vec![0.0; m * r],
        source_position: directions
            .iter()
            .map(|&direction| cartesian_to_sofa_spherical(direction))
            .collect(),
        receiver_position: vec![left.centroid, right.centroid],
        listener_position: vec![[0.0, 0.0, 0.0]],
        listener_view: vec![[1.0, 0.0, 0.0]],
        listener_up: vec![[0.0, 0.0, 1.0]],
        source_view: None,
        source_up: None,
        emitter_position: None,
        position_metadata: PositionMetadata::default(),
        normalization: None,
    };
    sofa.validate()?;
    Ok(sofa)
}

/// Synthesize and convert in one call: BEM solver result -> `SimpleFreeFieldHRIR`.
///
/// See [`synthesize_bem_hrirs`] for the `ir_len` contract and
/// [`sofa_from_bem_hrirs`] for the record layout and provenance.
pub fn sofa_from_bem_solver(
    solver: &FmmBemSolver,
    directions: &[[f64; 3]],
    sample_rate_hz: u32,
    ir_len: usize,
    atmosphere: &AtmosphereCfg,
    use_cuda: bool,
) -> Result<SimpleFreeFieldHrir> {
    let hrirs = synthesize_bem_hrirs(
        solver,
        directions,
        sample_rate_hz,
        ir_len,
        atmosphere,
        use_cuda,
    )?;
    sofa_from_bem_hrirs(solver, directions, &hrirs, sample_rate_hz as f64)
}

fn bem_sofa_metadata(
    directions: &[[f64; 3]],
    n: usize,
    sample_rate_hz: f64,
    elements: usize,
) -> SofaMetadata {
    let m = directions.len();
    let mut radius_min = f64::INFINITY;
    let mut radius_max = 0.0_f64;
    for p in directions {
        let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        radius_min = radius_min.min(radius);
        radius_max = radius_max.max(radius);
    }
    let top_hz = (sample_rate_hz * 0.5).min(16_000.0);
    let ir_ms = n as f64 * 1e3 / sample_rate_hz;
    let now = utc_timestamp();
    let version = env!("CARGO_PKG_VERSION");
    SofaMetadata {
        title: format!("abras FMM-BEM synthetic HRIR ({m} directions)"),
        database_name: "abras-bem".to_string(),
        listener_short_name: "synthetic".to_string(),
        organization: "abras".to_string(),
        author_contact: "https://github.com/HyperRamzey/abras".to_string(),
        license: "AGPL-3.0-only".to_string(),
        date_created: now.clone(),
        date_modified: now,
        origin: "Synthetic free-field-normalised HRIRs computed by abras from a \
                 user-supplied watertight head mesh; no human subject was measured."
            .to_string(),
        references: "Gumerov, O'Donovan, Duraiswami & Zotkin, JASA 2006/2010 (reciprocal \
                     FMM-BEM HRTF); AES69-2022 SOFA."
            .to_string(),
        comment: format!(
            "Spherical Fibonacci direction grid: M={m} directions at radius \
             {radius_min:.4}..{radius_max:.4} m in the solver frame (+x front, +y left, \
             +z up). Data.IR is free-field normalised and includes the synthesizer's \
             1 ms causal pre-delay; Data.Delay is the additional delay defined by AES69 \
             and is therefore zero."
        ),
        history: format!(
            "abras {version}: {elements}-element BEM mesh -> reciprocal adjoint HRTF solves \
             at 27 log-spaced anchors (80 Hz..{top_hz:.0} Hz) per ear -> log-magnitude / \
             unwrapped-phase interpolation -> inverse FFT of {n} samples ({ir_ms:.3} ms) at \
             {sample_rate_hz:.0} Hz. The synthesizer applies a cosine taper over the final \
             15% of each IR; the export keeps every sample of that result."
        ),
        application_name: "abras".to_string(),
        application_version: version.to_string(),
        api_name: "abras-core".to_string(),
        api_version: version.to_string(),
        ..SofaMetadata::default()
    }
}

/// Current UTC time as `YYYY-MM-DD HH:MM:SS` (the SOFA `DateCreated` format).
fn utc_timestamp() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
        rem / 3_600,
        (rem % 3_600) / 60,
        rem % 60
    )
}

/// Proleptic-Gregorian civil date from days since 1970-01-01 (Howard Hinnant's
/// `civil_from_days` algorithm, valid for the whole `i64` range in practice).
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if month <= 2 { year + 1 } else { year }, month, day)
}

// ---------------------------------------------------------------------------
// DTF bridge: arbitrary SOFA -> KB5000-anchored diffuse-field target
// ---------------------------------------------------------------------------

/// Regularization clamp of the KB5000 bridge, in dB: `Reg_{±3.5 dB}`.
pub const KB5000_BRIDGE_CLAMP_DB: f64 = 3.5;

/// Per-bin diffuse-field magnitude of a SOFA set, one curve per receiver.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffuseFieldUmin {
    /// FFT bin frequencies in hertz (`0 ..= sample_rate / 2`).
    pub f_hz: Vec<f64>,
    /// `df_db[receiver][bin]`: `10 log10(Σ cos(el) |H|² / Σ cos(el))`, floored
    /// at [`DF_RELATIVE_POWER_FLOOR`] of the receiver's loudest bin. A receiver
    /// with no energy in any direction is `f64::NEG_INFINITY` in every bin.
    pub df_db: Vec<Vec<f64>>,
}

/// Largest power-of-two FFT length at least as long as the stored HRIR.
fn dtf_fft_len(n: usize) -> usize {
    n.max(2).next_power_of_two()
}

/// Convert one spherical `SourcePosition` coordinate to radians from its
/// declared unit.
///
/// AES69 stores `SourcePosition:Units` as one unit per coordinate, comma
/// separated (`"degree, degree, metre"`). Only angular units are meaningful
/// here; anything else (including a missing entry) is rejected rather than
/// silently treated as degrees. The same rule as the `hrtf_dataset` SOFA
/// adapter, kept local because that helper is private to its module.
pub(crate) fn source_angle_rad(value: f64, units: &str, axis: usize, label: &str) -> Result<f64> {
    let unit = units.split(',').nth(axis).map(str::trim).unwrap_or("");
    match unit.to_ascii_lowercase().as_str() {
        "degree" | "degrees" => Ok(value.to_radians()),
        "radian" | "radians" => Ok(value),
        other => Err(sofa_err(format!(
            "SourcePosition:Units = {units:?} ({label} unit {other:?}); \
             expected \"degree\" or \"radian\""
        ))),
    }
}

/// Relative power floor of the diffuse-field curve, as a fraction of the
/// receiver's loudest bin (`-120 dB`).
///
/// A bin whose weighted mean power is exactly zero — every direction has a
/// spectral null there — used to be reported at `10 log10(f64::MIN_POSITIVE) =
/// -3076.5 dB`. That is not a floor: it made the curve unplottable and turned
/// the bridge's per-bin division into a ~1e154 gain applied to the (zero) bins.
/// Flooring at `-120 dB` of the loudest bin keeps the curve finite and the gain
/// bounded; a genuinely silent receiver is handled separately as
/// `f64::NEG_INFINITY`.
pub const DF_RELATIVE_POWER_FLOOR: f64 = 1.0e-12;

/// Compute the unaveraged diffuse-field magnitude `DF_umin(f)` over all sphere
/// directions in the set, area-weighted by `cos(elevation)`:
///
/// `DF_umin(f) = sqrt( Σ_m cos(el_m) |H_m(f)|² / Σ_m cos(el_m) )`.
///
/// The elevation comes from `SourcePosition[.,1]`, converted from the units
/// declared in `SourcePosition:Units` ("degree, degree, metre" or the radian
/// equivalent); an unknown angular unit is rejected. A cartesian
/// `SourcePosition` at the origin has no direction and is rejected. Directions
/// with `|el| > 90°` (malformed metadata) contribute no weight; a set whose
/// total weight is zero is rejected rather than silently averaged uniformly.
///
/// A direction whose stored response is all zero for a receiver is a missing
/// measurement, not a silent point on the sphere: it contributes no weight to
/// that receiver's average, so padding a grid with zero HRIRs cannot drag the
/// diffuse field down by their solid angle. A receiver with no energy in *any*
/// direction has `f64::NEG_INFINITY` in every bin; the zero-energy bins of a
/// live receiver are floored at [`DF_RELATIVE_POWER_FLOOR`] of its loudest bin.
///
/// The result is a property of the data set alone: no listener, room or target
/// enters here. [`normalize_sofa_to_kb5000_bridge`] uses it to divide the
/// direction-dependent part out of every HRIR.
pub fn diffuse_field_umin_db(sofa: &SimpleFreeFieldHrir) -> Result<DiffuseFieldUmin> {
    sofa.validate()?;
    let n_fft = dtf_fft_len(sofa.n);
    let n_bins = n_fft / 2 + 1;
    let bin_hz = sofa.sampling_rate_hz / n_fft as f64;
    let f_hz: Vec<f64> = (0..n_bins).map(|k| k as f64 * bin_hz).collect();
    let plan = FftPlan::new(n_fft);
    let mut scratch = vec![Complex::ZERO; n_fft];
    let mut bins = vec![Complex::ZERO; n_bins];
    let mut num = vec![vec![0.0_f64; n_bins]; sofa.r];
    let mut den = vec![0.0_f64; sofa.r];
    let mut padded = vec![0.0_f64; n_fft];
    let mut weighted_directions = 0usize;

    for m in 0..sofa.m {
        let source_type = sofa.position_metadata.source_type.to_ascii_lowercase();
        let elevation_rad = if source_type.starts_with("spherical") {
            if sabotage_sofa_elev_degrees() {
                sofa.source_position[m][1].to_radians()
            } else {
                source_angle_rad(
                    sofa.source_position[m][1],
                    &sofa.position_metadata.source_units,
                    1,
                    "elevation",
                )?
            }
        } else if source_type.starts_with("cartesian") {
            let p = sofa.source_position[m];
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            if r > 0.0 {
                (p[2] / r).clamp(-1.0, 1.0).asin()
            } else if sabotage_origin_as_front() {
                0.0
            } else {
                return Err(sofa_err(format!(
                    "measurement {m}: cartesian SourcePosition is the origin (zero-length \
                     vector); its direction and elevation are undefined"
                )));
            }
        } else {
            return Err(sofa_err(format!(
                "SourcePosition:Type = {:?}; expected \"spherical\" or \"cartesian\"",
                sofa.position_metadata.source_type
            )));
        };
        let cos_el = if dtf_no_cos_weight_sabotage() {
            1.0
        } else {
            let c = elevation_rad.cos();
            if c.is_finite() && c > 0.0 { c } else { 0.0 }
        };
        if cos_el <= 0.0 {
            continue;
        }
        weighted_directions += 1;
        for r in 0..sofa.r {
            let hrir = sofa.response(m, r).ok_or_else(|| {
                sofa_err(format!("measurement {m} receiver {r} is out of bounds"))
            })?;
            // A dead (all-zero) measurement carries no diffuse energy, so its
            // solid angle must not enter the denominator: counting it biases
            // the field down by exactly its area fraction.
            // `ABRAS_SABOTAGE_DTF_COUNT_SILENT_DIRECTIONS=1` restores the
            // pre-fix weight counting.
            if !sabotage_dtf_count_silent_directions() && hrir.iter().all(|&v| v == 0.0) {
                continue;
            }
            padded.fill(0.0);
            padded[..hrir.len()].copy_from_slice(hrir);
            plan.rfft(&padded, &mut scratch, &mut bins);
            for k in 0..n_bins {
                let p = bins[k].re * bins[k].re + bins[k].im * bins[k].im;
                num[r][k] += cos_el * p;
            }
            den[r] += cos_el;
        }
    }

    if weighted_directions == 0 {
        return Err(sofa_err(
            "no direction with a positive cos(elevation) weight; cannot compute DF_umin",
        ));
    }

    let mut df_db = vec![vec![0.0_f64; n_bins]; sofa.r];
    for r in 0..sofa.r {
        if den[r] <= 0.0 {
            // Every weighted direction is silent for this receiver: the
            // diffuse field is exactly zero, not the old 1e-308 floor. The
            // bridge treats the `-inf` as "stay silent" instead of dividing
            // by a denormal and amplifying the bins by ~1e154. The sabotage
            // leg restores the finite `f64::MIN_POSITIVE` floor, which made
            // the bridge's guard unreachable.
            let silent_db = if sabotage_dtf_min_positive_floor() {
                10.0 * f64::MIN_POSITIVE.log10()
            } else {
                f64::NEG_INFINITY
            };
            df_db[r].fill(silent_db);
            continue;
        }
        let peak = (0..n_bins)
            .map(|k| num[r][k] / den[r])
            .fold(0.0_f64, f64::max);
        let floor = if peak > 0.0 {
            peak * DF_RELATIVE_POWER_FLOOR
        } else {
            0.0
        };
        for k in 0..n_bins {
            let power = num[r][k] / den[r];
            // `ABRAS_SABOTAGE_DTF_MIN_POSITIVE_FLOOR=1` restores the old
            // `f64::MIN_POSITIVE` clamp (-3076.5 dB) so the relative-floor
            // test goes red.
            let floored = if sabotage_dtf_min_positive_floor() {
                power.max(f64::MIN_POSITIVE)
            } else {
                power.max(floor)
            };
            // 20 log10(sqrt(mean |H|^2)) == 10 log10(mean |H|^2).
            df_db[r][k] = 10.0 * floored.log10();
        }
    }
    Ok(DiffuseFieldUmin { f_hz, df_db })
}

/// Regularized bridge gain in dB: `Reg_{±KB5000_BRIDGE_CLAMP_DB}(ratio_db)`.
///
/// This is the single definition of the bridge's regularity law. The SOFA
/// bridge below and the GUI's target-curve plot both call it, so the plotted
/// correction and the emitted HRTF cannot disagree about where the ±3.5 dB
/// clamp engages; `ABRAS_SABOTAGE_DTF_NO_CLAMP=1` removes the clamp for both.
#[must_use]
pub fn kb5000_bridge_regularized_db(ratio_db: f64) -> f64 {
    if dtf_no_clamp_sabotage() {
        ratio_db
    } else {
        ratio_db.clamp(-KB5000_BRIDGE_CLAMP_DB, KB5000_BRIDGE_CLAMP_DB)
    }
}

/// Re-anchor a measured HRIR set to the KB5000 diffuse-field target.
///
/// The operation is the identity chain
///
/// `H_out(θ,φ,f) = H(θ,φ,f) / DF_umin(f) · Reg_{±3.5 dB}( DF_umin(f) / DF_KB5000min(f) )`
///
/// evaluated per bin, where `H / DF_umin` is the pure direction transfer
/// function `DTF_u(θ,φ,f)` (all direction-averaged magnitude removed) and the
/// regularized ratio lifts the diffuse field onto the target curve without ever
/// moving any band by more than 3.5 dB relative to it. `DF_KB5000min` is
/// caller-supplied (the KB5000 recipe ships a target curve, not a separate
/// diffuse-field minimum-phase curve): `(frequency_hz, level_db)` knots,
/// strictly increasing in frequency and finite. A single knot is a constant.
///
/// Delay data is unchanged: the bridge is zero-phase and cannot move an onset.
pub fn normalize_sofa_to_kb5000_bridge(
    sofa: &SimpleFreeFieldHrir,
    df_kb5000min_db: &[(f64, f64)],
) -> Result<SimpleFreeFieldHrir> {
    normalize_sofa_to_kb5000_bridge_with_report(sofa, df_kb5000min_db).map(|(set, _)| set)
}

/// What [`normalize_sofa_to_kb5000_bridge_with_report`] did to a set.
///
/// The report exists so an offline writer can state, in its sidecar, how far
/// the requested bridge went and where the ±3.5 dB regularizer engaged,
/// instead of only promising that it did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kb5000BridgeReport {
    /// FFT bins per direction (`n_fft / 2 + 1`).
    pub bins: usize,
    /// Receivers in the bridged set.
    pub receivers: usize,
    /// `(receiver, bin)` entries whose requested correction was outside
    /// `±KB5000_BRIDGE_CLAMP_DB` and was therefore clamped. Entries whose
    /// diffuse field is not finite are neither counted nor measured.
    pub clamped_entries: usize,
    /// Largest finite requested `|DF_umin / DF_KB5000min|`, in dB, before the
    /// clamp.
    pub max_abs_requested_db: f64,
    /// Largest finite applied `|correction|`, in dB. By construction this never
    /// exceeds [`KB5000_BRIDGE_CLAMP_DB`].
    pub max_abs_applied_db: f64,
}

/// [`normalize_sofa_to_kb5000_bridge`] with the measurement a sidecar needs.
///
/// The bridge gain depends on the receiver and FFT bin, not on the direction,
/// so it is computed once per receiver instead of once per direction; the
/// per-direction work is one complex scale and one inverse FFT, exactly as
/// before.
pub fn normalize_sofa_to_kb5000_bridge_with_report(
    sofa: &SimpleFreeFieldHrir,
    df_kb5000min_db: &[(f64, f64)],
) -> Result<(SimpleFreeFieldHrir, Kb5000BridgeReport)> {
    if df_kb5000min_db.is_empty() {
        return Err(sofa_err(
            "DF_KB5000min needs at least one (frequency_hz, level_db) knot",
        ));
    }
    for (i, &(f, db)) in df_kb5000min_db.iter().enumerate() {
        if !f.is_finite() || f <= 0.0 || !db.is_finite() {
            return Err(sofa_err(format!(
                "DF_KB5000min knot {i} must be finite with f > 0, got ({f}, {db})"
            )));
        }
        if i > 0 && f <= df_kb5000min_db[i - 1].0 {
            return Err(sofa_err(format!(
                "DF_KB5000min frequencies must be strictly increasing; knot {i} is {f} Hz \
                 after {} Hz",
                df_kb5000min_db[i - 1].0
            )));
        }
    }

    let df = diffuse_field_umin_db(sofa)?;
    let kb_f: Vec<f64> = df_kb5000min_db.iter().map(|&(f, _)| f).collect();
    let kb_db: Vec<f64> = df_kb5000min_db.iter().map(|&(_, db)| db).collect();
    let kb_pchip = (kb_f.len() >= 2).then(|| crate::pchip::Pchip::new(&kb_f, &kb_db));
    let kb_at = |f_hz: f64| match &kb_pchip {
        Some(p) => p.eval(f_hz),
        None => kb_db[0],
    };

    let n_fft = dtf_fft_len(sofa.n);
    let n_bins = n_fft / 2 + 1;
    // The bridge gain depends on the receiver and bin, never on the direction:
    // compute it once per receiver, then apply it to every direction.
    let mut scales: Vec<Vec<f64>> = Vec::with_capacity(sofa.r);
    let mut report = Kb5000BridgeReport {
        bins: n_bins,
        receivers: sofa.r,
        clamped_entries: 0,
        max_abs_requested_db: 0.0,
        max_abs_applied_db: 0.0,
    };
    for r in 0..sofa.r {
        let mut row = Vec::with_capacity(n_bins);
        for k in 0..n_bins {
            let df_db = df.df_db[r][k];
            let ratio_db = df_db - kb_at(df.f_hz[k]);
            let bridge_db = kb5000_bridge_regularized_db(ratio_db);
            if ratio_db.is_finite() {
                if ratio_db.abs() > KB5000_BRIDGE_CLAMP_DB + 1e-12 {
                    report.clamped_entries += 1;
                }
                report.max_abs_requested_db = report.max_abs_requested_db.max(ratio_db.abs());
            }
            if bridge_db.is_finite() {
                report.max_abs_applied_db = report.max_abs_applied_db.max(bridge_db.abs());
            }
            let bridge = 10.0_f64.powf(bridge_db / 20.0);
            let df_lin = 10.0_f64.powf(df_db / 20.0);
            // A silent receiver stays silent instead of dividing by zero: its
            // diffuse field is `NEG_INFINITY` at every bin, so `df_lin` is
            // exactly zero and this branch is live. The old
            // `f64::MIN_POSITIVE` floor made it unreachable and would have
            // turned the division into a ~1e154 gain.
            let scale = if dtf_skip_df_division_sabotage() {
                bridge
            } else if df_lin.is_finite() && df_lin > 0.0 {
                bridge / df_lin
            } else {
                0.0
            };
            row.push(scale);
        }
        scales.push(row);
    }
    let plan = FftPlan::new(n_fft);
    let mut scratch = vec![Complex::ZERO; n_fft];
    let mut bins = vec![Complex::ZERO; n_bins];
    let mut padded = vec![0.0_f64; n_fft];
    let mut out = sofa.clone();
    out.ir = vec![0.0_f64; sofa.m * sofa.r * sofa.n];

    for m in 0..sofa.m {
        for (r, row) in scales.iter().enumerate() {
            let hrir = sofa.response(m, r).ok_or_else(|| {
                sofa_err(format!("measurement {m} receiver {r} is out of bounds"))
            })?;
            padded.fill(0.0);
            padded[..hrir.len()].copy_from_slice(hrir);
            plan.rfft(&padded, &mut scratch, &mut bins);
            for (bin, scale) in bins.iter_mut().zip(row) {
                *bin = bin.scale(*scale);
            }
            let mut full = vec![0.0_f64; n_fft];
            plan.irfft(&bins, &mut scratch, &mut full);
            let start = (m * sofa.r + r) * sofa.n;
            out.ir[start..start + sofa.n].copy_from_slice(&full[..sofa.n]);
        }
    }
    out.validate()?;
    Ok((out, report))
}

/// Test-only sabotage legs. Each leg is a real predicate only under
/// `cfg(test)`; a production build gets a constant `false`, so the switch does
/// not exist outside the test binary.
macro_rules! sofa_sabotage_leg {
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

sofa_sabotage_leg!(
    dtf_no_cos_weight_sabotage,
    "ABRAS_SABOTAGE_DTF_NO_COS_WEIGHT"
);

sofa_sabotage_leg!(
    /// RH-10 units sabotage: read spherical elevation as degrees even when the file
    /// declares radians.
    sabotage_sofa_elev_degrees,
    "ABRAS_SABOTAGE_SOFA_ELEV_DEGREES"
);

sofa_sabotage_leg!(
    /// RH-10 single-knot sabotage: restore the pre-fix fallback that discarded a
    /// one-knot `sigma_r_db` curve and used 0.6 dB instead.
    sabotage_sigma_one_knot,
    "ABRAS_SABOTAGE_SOFA_SIGMA_ONE_KNOT"
);

sofa_sabotage_leg!(
    /// H1 sabotage: ignore `fec_uncertainty` and always include `sigma_fec`, the
    /// pre-gate behavior.
    sabotage_fec_sigma_ungated,
    "ABRAS_SABOTAGE_SOFA_FEC_SIGMA_UNGATED"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_DELAY_MONO_BROADCAST=1`: restore the bug where a 1-D
    /// `[M]` `Data.Delay` with `R = 1` was read as the `[1, R]` row, giving every
    /// measurement the first delay instead of its own.
    sabotage_delay_mono_broadcast,
    "ABRAS_SABOTAGE_SOFA_DELAY_MONO_BROADCAST"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_DATATYPE_ACCEPT=1`: let the writer emit a non-"FIR"
    /// `DataType` that the reader refuses, restoring the write/read disagreement.
    sabotage_datatype_accept,
    "ABRAS_SABOTAGE_SOFA_DATATYPE_ACCEPT"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_CHUNK_SHAPE=1`: skip the chunk-dimension bound and the
    /// checked element product, restoring the pre-fix walk (debug overflow panic,
    /// release wrap to a silently all-zero dataset) on a malformed chunk shape.
    sabotage_chunk_shape_unchecked,
    "ABRAS_SABOTAGE_SOFA_CHUNK_SHAPE"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_CHUNK_SHORT_ACCEPT=1`: accept a filtered chunk whose
    /// pipeline yields fewer bytes than the chunk shape, restoring the indexing
    /// panic in `place_chunk`.
    sabotage_chunk_short_accept,
    "ABRAS_SABOTAGE_SOFA_CHUNK_SHORT_ACCEPT"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_I_SCALE_READER=1`: compare the reader's `I` dimension
    /// scale against the ListenerPosition row count instead of the singleton size 1.
    sabotage_i_scale_reader,
    "ABRAS_SABOTAGE_SOFA_I_SCALE_READER"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_I_SCALE_WRITER=1`: write the `I` dimension scale with
    /// the ListenerPosition row count instead of the singleton size 1.
    sabotage_i_scale_writer,
    "ABRAS_SABOTAGE_SOFA_I_SCALE_WRITER"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_DTF_MIN_POSITIVE_FLOOR=1`: floor the diffuse-field mean
    /// power at `f64::MIN_POSITIVE` (-3076.5 dB) instead of
    /// [`DF_RELATIVE_POWER_FLOOR`]. Reds
    /// `diffuse_field_floors_zero_energy_bins_at_the_relative_floor`.
    sabotage_dtf_min_positive_floor,
    "ABRAS_SABOTAGE_DTF_MIN_POSITIVE_FLOOR"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_DTF_COUNT_SILENT_DIRECTIONS=1`: count an all-zero
    /// direction's solid angle in the diffuse-field denominator. Reds
    /// `diffuse_field_ignores_zero_energy_directions`.
    sabotage_dtf_count_silent_directions,
    "ABRAS_SABOTAGE_DTF_COUNT_SILENT_DIRECTIONS"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_ORIGIN_AS_FRONT=1`: map a cartesian
    /// `SourcePosition` at the origin to elevation 0 (front) instead of
    /// rejecting it. Reds `diffuse_field_rejects_a_cartesian_origin_direction`.
    sabotage_origin_as_front,
    "ABRAS_SABOTAGE_SOFA_ORIGIN_AS_FRONT"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_MISSING_DELAY_DEFAULT=1`: substitute zeros for a
    /// missing `Data.Delay` instead of rejecting the file. Reds
    /// `missing_data_delay_is_rejected_not_defaulted`.
    sabotage_missing_delay_default,
    "ABRAS_SABOTAGE_SOFA_MISSING_DELAY_DEFAULT"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_SPACE_COUNT_WRAP=1`: wrap the dataspace extent
    /// product instead of rejecting an overflow. Reds
    /// `overflowing_dataspace_extents_are_rejected_not_panicked`.
    sabotage_space_count_wrap,
    "ABRAS_SABOTAGE_SOFA_SPACE_COUNT_WRAP"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_CHUNK_OFFSET_WRAP=1`: wrap a chunk key's base
    /// offset instead of rejecting the overflow. Reds
    /// `chunk_offset_addition_overflow_is_rejected_not_panicked`.
    sabotage_chunk_offset_wrap,
    "ABRAS_SABOTAGE_SOFA_CHUNK_OFFSET_WRAP"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_FILTER_COUNT_UNCAPPED=1`: accept a filter pipeline
    /// with more than `H5Z_MAX_NFILTERS` entries. Reds
    /// `filter_pipeline_over_the_hdf5_limit_is_rejected`.
    sabotage_filter_count_uncapped,
    "ABRAS_SABOTAGE_SOFA_FILTER_COUNT_UNCAPPED"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_NORMALIZATION_NAN_ACCEPT=1`: skip the finite check
    /// on `Normalization.method`. Reds
    /// `non_finite_normalization_is_rejected_on_read`.
    sabotage_normalization_nan_accept,
    "ABRAS_SABOTAGE_SOFA_NORMALIZATION_NAN_ACCEPT"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_SOURCE_POSITION_NO_BROADCAST=1`: keep a singleton
    /// `SourcePosition` row at length 1 instead of broadcasting it over M.
    /// Reds `singleton_source_position_is_broadcast_across_measurements`.
    sabotage_source_position_no_broadcast,
    "ABRAS_SABOTAGE_SOFA_SOURCE_POSITION_NO_BROADCAST"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_SOFA_OH_PAD_CHECK=1`: check a message's raw length and
    /// an attribute name's raw length against the 16-bit fields instead of the
    /// padded length and the NUL-terminated length. That restores the silent
    /// wrap to zero, so `oversized_object_header_message_is_rejected_not_truncated`
    /// goes red.
    sabotage_oh_pad_check,
    "ABRAS_SABOTAGE_SOFA_OH_PAD_CHECK"
);

/// `ABRAS_SABOTAGE_DTF_NO_CLAMP=1|true` removes the regularizer's ±3.5 dB
/// clamp for both the report and the written set, so the clamp contracts can
/// be shown red.
///
/// Form C (sabotage policy §1.3): the read and the name exist in unit-test
/// builds and in the non-default `test-support` build that the CLI integration
/// contract links; a default release build compiles the constant-false twin.
#[cfg(any(test, feature = "test-support"))]
fn dtf_no_clamp_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| match std::env::var("ABRAS_SABOTAGE_DTF_NO_CLAMP") {
        Ok(v) => v == "1" || v == "true",
        Err(_) => false,
    })
}

/// See the gated definition; the default release build has no such path.
#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn dtf_no_clamp_sabotage() -> bool {
    false
}

sofa_sabotage_leg!(
    dtf_skip_df_division_sabotage,
    "ABRAS_SABOTAGE_DTF_SKIP_DF_DIVISION"
);

// ---------------------------------------------------------------------------
// Regime 2: startup bake of the headphone/FEC correction into the HRIR set
// ---------------------------------------------------------------------------

/// IR-synthesis settings for the Regime-2 correction filter.
///
/// The defaults match a startup bake: 32k FFT, 8192 taps (170 ms at 48 kHz)
/// and a Kaiser tail on the last 1024 taps. Tests use far smaller values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Regime2IrConfig {
    pub n_fft: usize,
    pub n_taps: usize,
    pub n_tail: usize,
    pub headroom_db: f64,
    pub kaiser_beta: f64,
}

impl Default for Regime2IrConfig {
    fn default() -> Self {
        Self {
            n_fft: 32_768,
            n_taps: 8_192,
            n_tail: 1_024,
            headroom_db: 0.0,
            kaiser_beta: 8.6,
        }
    }
}

/// Inputs to the Regime-2 startup bake.
///
/// `base_target_df_db` is the diffuse-field target before coupling: the
/// KB5000 curve for open/closed-back coupling, or the 711 coupler curve for
/// IEM (both caller-supplied data, exactly like the KB5000 bridge).
#[derive(Clone, Debug, PartialEq)]
pub struct Regime2Config {
    pub base_target_df_db: Vec<(f64, f64)>,
    /// Optional ISO 226:2023 target policy applied to `base_target_df_db`
    /// inside [`bake_regime2_headphone_correction`]. `None` (the default)
    /// takes the exact pre-wiring path; `Some` adds the policy's total gain
    /// through [`crate::equal_loudness::compensated_target_knots`] before the
    /// fit samples the target.
    pub target_policy: Option<crate::equal_loudness::HptfTargetPolicy>,
    /// Coupling prior: added to the target for open/closed back (0 / +1.5 dB
    /// at 7 kHz) and used as the `σ_fec` uncertainty term for all three.
    /// For IEM the 711 target curve already is the corrected target.
    pub fec: FecPrior,
    /// Whether the prior's `σ_fec(f)` enters the fit's noise model. The
    /// coupling prior still shapes the target when this is `false`; only the
    /// uncertainty term is gated. `FecPolicy::Off` maps to `false`.
    pub fec_uncertainty: bool,
    pub fit: crate::hptf::global_fit::GlobalFitConfig,
    /// How the regularized-inversion knee is chosen. `Auto` (default) is the
    /// historical [`Policy::auto`](crate::hptf::global_fit::Policy::auto)
    /// estimate, so the default bake is bit-identical to the pre-H4 path;
    /// `On` fixes the 3.0 dB floor knee; `Off` disables regularization.
    pub regularize: crate::hptf::global_fit::RegularizeMode,
    /// Optional `σ_r(f)` knots (e.g. from `analyze_ensemble`); `None` uses the
    /// 0.6 dB single-measurement allowance.
    pub sigma_r_db: Option<Vec<(f64, f64)>>,
    /// Cross-rig uncertainty term, flat in dB (HyprEQ `RIG_SIGMA_DB`).
    pub sigma_rig_db: f64,
    /// Operator ear-canal preference in dB, applied as a peaking gain over
    /// [`DEFAULT_CANAL_BAND_HZ`](crate::hptf::DEFAULT_CANAL_BAND_HZ) on the
    /// correction grid before FIR synthesis. `0.0` (default) skips the stage
    /// entirely and keeps the bake bit-identical to the pre-H4 path.
    pub canal_gain_db: f64,
    pub q_min_db: f64,
    pub q_max_db: f64,
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub bins_per_octave: usize,
    pub ir: Regime2IrConfig,
    /// Knob-off path: `false` returns a bit-identical clone.
    pub enabled: bool,
}

impl Regime2Config {
    /// Config with the HyprEQ defaults (`--global-fit --regularize auto`:
    /// 3.0 dB knee floor, 20–20 kHz at 48 bins/octave, q in [-24, +12] dB,
    /// σ_rig = 0.5 dB, `σ_fec` included), the caller's diffuse-field target,
    /// and the [`FecPrior::ClosedBack`] prior (the default coupling for
    /// over-ear headphones). IEM callers target the 711 curve and set the
    /// prior with [`Self::with_fec`]. Set [`Self::fec_uncertainty`] to
    /// `false` for `FecPolicy::Off`.
    #[must_use]
    pub fn new(base_target_df_db: Vec<(f64, f64)>) -> Self {
        Self {
            base_target_df_db,
            target_policy: None,
            fec: FecPrior::ClosedBack,
            fec_uncertainty: true,
            fit: crate::hptf::global_fit::GlobalFitConfig::default(),
            regularize: crate::hptf::global_fit::RegularizeMode::Auto,
            sigma_r_db: None,
            sigma_rig_db: 0.5,
            canal_gain_db: 0.0,
            q_min_db: -24.0,
            q_max_db: 12.0,
            f_min_hz: 20.0,
            f_max_hz: 20_000.0,
            bins_per_octave: 48,
            ir: Regime2IrConfig::default(),
            enabled: true,
        }
    }

    /// Select the coupling prior (e.g. [`FecPrior::Iem711`] against DF_711).
    #[must_use]
    pub fn with_fec(mut self, fec: FecPrior) -> Self {
        self.fec = fec;
        self
    }
}

/// What the bake did: the knee the auto policy chose, the fitted correction on
/// the QP grid, and the synthesized correction FIR.
#[derive(Clone, Debug, PartialEq)]
pub struct Regime2Report {
    pub enabled: bool,
    /// Auto knee `λ` in dB (≥ 3.0 when the policy saw a curve).
    pub knee_db: f64,
    pub f_hz: Vec<f64>,
    /// The fitted `H_HP_inv(f)` magnitude on `f_hz`, after the canal-gain
    /// peaking stage (so `canal_gain_db == 0.0` leaves it as the raw fit).
    pub correction_db: Vec<f64>,
    pub fit_iterations: usize,
    /// Preamp (`headroom_db - max_boost_db`): divided out of
    /// [`Self::correction_ir`] and then folded into the returned set exactly
    /// once, so the written SOFA already carries the scalar. Recorded here for
    /// the sidecar; a playback chain must not apply it again.
    pub preamp_db: f64,
    /// The operator canal-gain preference applied to
    /// [`Self::correction_db`] (`0.0` when the stage was skipped).
    pub canal_gain_db: f64,
    /// The synthesized 64-bit minimum-phase correction FIR (unity gain: the
    /// preamp is folded into the written set, not into this FIR).
    pub correction_ir: Vec<f64>,
}

impl Regime2Report {
    fn disabled() -> Self {
        Self {
            enabled: false,
            knee_db: f64::NAN,
            f_hz: Vec::new(),
            correction_db: Vec::new(),
            fit_iterations: 0,
            preamp_db: 0.0,
            canal_gain_db: if sabotage_disabled_canal() { 1.0 } else { 0.0 },
            correction_ir: Vec::new(),
        }
    }
}

/// `σ_r(f)` on the fit grid: PCHIP through two or more knots, a constant for
/// one knot, and the 0.6 dB single-measurement allowance when unset.
fn sigma_r_curve(cfg: &Regime2Config, grid: &[f64]) -> Vec<f64> {
    match &cfg.sigma_r_db {
        Some(knots) if knots.len() >= 2 => crate::pchip::Pchip::new(
            &knots.iter().map(|&(f, _)| f).collect::<Vec<_>>(),
            &knots.iter().map(|&(_, s)| s).collect::<Vec<_>>(),
        )
        .eval_grid(grid),
        Some(knots) if knots.len() == 1 => {
            // One knot is a flat uncertainty curve, not the no-curve fallback.
            // `ABRAS_SABOTAGE_SOFA_SIGMA_ONE_KNOT` restores the pre-fix drop.
            let value = if sabotage_sigma_one_knot() {
                0.6
            } else {
                knots[0].1
            };
            vec![value; grid.len()]
        }
        _ => vec![0.6; grid.len()],
    }
}

fn validate_regime2_curve(name: &str, knots: &[(f64, f64)]) -> Result<()> {
    if knots.is_empty() {
        return Err(sofa_err(format!(
            "{name} needs at least one (frequency_hz, level_db) knot"
        )));
    }
    for (i, &(f, db)) in knots.iter().enumerate() {
        if !f.is_finite() || f <= 0.0 || !db.is_finite() {
            return Err(sofa_err(format!(
                "{name} knot {i} must be finite with f > 0, got ({f}, {db})"
            )));
        }
        if i > 0 && f <= knots[i - 1].0 {
            return Err(sofa_err(format!(
                "{name} frequencies must be strictly increasing; knot {i} is {f} Hz \
                 after {} Hz",
                knots[i - 1].0
            )));
        }
    }
    Ok(())
}

/// The Regime-2 target at one frequency: `DF_KB5000 + FEC`, or the DF_711
/// curve alone for IEM (the 711 target already contains the coupling; the
/// `Iem711` notch parameters then enter only through `σ_fec`).
pub fn regime2_target_db(
    base_df_db: &[(f64, f64)],
    fec: FecPrior,
    sample_rate: f64,
    f_hz: f64,
) -> Result<f64> {
    validate_regime2_curve("Regime-2 base target", base_df_db)?;
    if !f_hz.is_finite() || f_hz <= 0.0 {
        return Err(sofa_err(format!(
            "target frequency must be > 0, got {f_hz}"
        )));
    }
    let base = if base_df_db.len() >= 2 {
        crate::pchip::Pchip::new(
            &base_df_db.iter().map(|&(f, _)| f).collect::<Vec<_>>(),
            &base_df_db.iter().map(|&(_, db)| db).collect::<Vec<_>>(),
        )
        .eval(f_hz)
    } else {
        base_df_db[0].1
    };
    match fec {
        FecPrior::OpenBack | FecPrior::ClosedBack => fec
            .response_db(f_hz, sample_rate)
            .map(|delta| base + delta)
            .map_err(|e| sofa_err(format!("FEC prior response failed: {e:?}"))),
        FecPrior::Iem711(_) => Ok(base),
    }
}

#[cfg(test)]
thread_local! {
    /// Per-thread count of forward transforms the bake ran on HRIR data: one
    /// per (direction, receiver) convolution, with the paired inverse implied.
    /// Thread-local so parallel tests cannot see each other's bakes; test-only.
    static REGIME2_CONVOLUTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn regime2_convolution_count() -> usize {
    REGIME2_CONVOLUTIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
fn regime2_count_convolution() {
    REGIME2_CONVOLUTIONS.with(|count| count.set(count.get() + 1));
}

#[cfg(test)]
fn regime2_reset_convolution_count() {
    REGIME2_CONVOLUTIONS.with(|count| count.set(0));
}

/// `ABRAS_SABOTAGE_REGIME2_REDUNDANT_FFT=1|true`: recompute the correction
/// FIR's spectrum inside the per-HRIR loop instead of hoisting it once. The
/// audio is bit-identical; only the transform count doubles, so
/// `regime2_bake_costs_one_convolution_per_hrir_and_keeps_the_realtime_interface`
/// turns red on the cost contract. Test-only: production compiles the switch
/// out to a constant `false`.
#[cfg(test)]
fn regime2_redundant_fft_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_REGIME2_REDUNDANT_FFT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn regime2_redundant_fft_sabotage() -> bool {
    false
}

/// Bake the Regime-2 headphone/FEC correction into every direction of an
/// ITD-adapted measured HRIR set.
///
/// Pipeline (the HyprEQ `--global-fit --regularize auto` chain, ported):
/// 1. the set's `DF_u(f)`, energy-averaged over receivers
///    ([`diffuse_field_umin_db`]);
/// 2. auto knee `Policy::auto` (half-octave deviation, 3.0 dB floor);
/// 3. deviation-derived load `β(f)`, then the regularized inversion
///    `G = (h·d + β)/(h² + β)` toward the target ([`regime2_target_db`]);
/// 4. the curvature-constrained box QP with
///    `w = 1/(σ_r² + σ_rig² + σ_fec²)` ([`crate::hptf::global_fit::solve_global_qp`]);
/// 5. 64-bit minimum-phase FIR synthesis of `q(f)` and one convolution per
///    direction and receiver.
///
/// The correction is one filter, applied identically to both ears, so the
/// interaural delay of every direction is preserved exactly.
///
/// This runs once, before realtime; the returned set carries the correction,
/// so the render path adds no samples of work. `enabled = false` returns a
/// bit-identical clone of `sofa`.
pub fn bake_regime2_headphone_correction(
    sofa: &SimpleFreeFieldHrir,
    cfg: &Regime2Config,
) -> Result<(SimpleFreeFieldHrir, Regime2Report)> {
    use crate::hptf::global_fit::{
        GlobalFitInput, Policy, beta_at_freqs, reference_db, regularized_gain_db, solve_global_qp,
        uniform_log_grid,
    };

    sofa.validate()?;
    #[cfg(test)]
    regime2_reset_convolution_count();
    if !cfg.enabled || regime2_skip_bake_sabotage() {
        return Ok((sofa.clone(), Regime2Report::disabled()));
    }
    validate_regime2_curve("Regime-2 base target", &cfg.base_target_df_db)?;
    // H13 wiring: an ISO 226 policy is applied to the caller's knots before the
    // fit samples them. `None` (or the unit-test bypass) takes the exact
    // pre-wiring path, keeping every existing bake bit-identical.
    let compensated_target;
    let base_target: &[(f64, f64)] = match cfg.target_policy {
        Some(policy) if !iso226_bypass_sabotage() => {
            compensated_target =
                crate::equal_loudness::compensated_target_knots(&cfg.base_target_df_db, &policy)
                    .map_err(|e| sofa_err(format!("Regime-2 ISO 226 compensation failed: {e}")))?;
            &compensated_target
        }
        _ => &cfg.base_target_df_db,
    };
    if let Some(knots) = &cfg.sigma_r_db {
        validate_regime2_curve("Regime-2 sigma_r", knots)?;
    }
    if !cfg.sigma_rig_db.is_finite() || cfg.sigma_rig_db < 0.0 {
        return Err(sofa_err("Regime-2 sigma_rig must be finite and >= 0"));
    }
    if !(cfg.q_min_db.is_finite() && cfg.q_max_db.is_finite() && cfg.q_min_db < cfg.q_max_db) {
        return Err(sofa_err(
            "Regime-2 q bounds must be finite with q_min < q_max",
        ));
    }
    if !cfg.canal_gain_db.is_finite() {
        return Err(sofa_err("Regime-2 canal gain must be finite"));
    }
    let ir = cfg.ir;
    if ir.n_fft < 4 || !ir.n_fft.is_multiple_of(2) {
        return Err(sofa_err("Regime-2 n_fft must be even and >= 4"));
    }
    if ir.n_taps == 0 || ir.n_taps > ir.n_fft || ir.n_tail > ir.n_taps {
        return Err(sofa_err(
            "Regime-2 IR needs 1 <= n_taps <= n_fft and n_tail <= n_taps",
        ));
    }
    let grid = uniform_log_grid(cfg.f_min_hz, cfg.f_max_hz, cfg.bins_per_octave);
    if grid.len() < 3 {
        return Err(sofa_err("Regime-2 fit grid has fewer than 3 bins"));
    }

    let df = diffuse_field_umin_db(sofa)?;
    // One headphone filter for the set: the receivers' DF energy mean, DC bin
    // dropped (PCHIP needs f > 0). Applying the same filter to both ears is
    // what keeps every direction's ITD exactly where the measurement put it.
    let mut mf = Vec::with_capacity(df.f_hz.len());
    let mut mg = Vec::with_capacity(df.f_hz.len());
    for k in 0..df.f_hz.len() {
        if df.f_hz[k] <= 0.0 {
            continue;
        }
        let power: f64 = df
            .df_db
            .iter()
            .map(|row| 10.0_f64.powf(row[k] / 10.0))
            .sum();
        let mean_db = 10.0 * (power / sofa.r as f64).log10();
        if mean_db.is_finite() {
            mf.push(df.f_hz[k]);
            mg.push(mean_db);
        }
    }
    if mf.len() < 2 {
        return Err(sofa_err("fewer than two usable diffuse-field bins"));
    }
    // H4a: the regularize mode selects the knee policy. `Auto` is exactly the
    // historical `Policy::auto`, so the default bake stays bit-identical;
    // `ABRAS_SABOTAGE_SOFA_REGULARIZE_IGNORED` restores the hardcoded call and
    // makes the On/Off discrimination in the tests go red.
    let policy = if sabotage_regularize_ignored() {
        Policy::auto(&mf, &mg)
    } else {
        cfg.regularize.policy(&mf, &mg)
    };
    let knee_db = policy.lambda_db;
    let measured = crate::pchip::Pchip::new(&mf, &mg).eval_grid(&grid);
    let raw_curve: Vec<(f64, f64)> = mf.iter().copied().zip(mg.iter().copied()).collect();
    let base = reference_db(&raw_curve);
    let loads = beta_at_freqs(&mf, &mg, &grid, &policy);
    let target = grid
        .iter()
        .map(|&f| regime2_target_db(base_target, cfg.fec, sofa.sampling_rate_hz, f))
        .collect::<Result<Vec<f64>>>()?;
    let q_raw: Vec<f64> = (0..grid.len())
        .map(|i| regularized_gain_db(measured[i] - base, target[i] - base, loads[i]))
        .collect();
    if q_raw.iter().any(|q| !q.is_finite()) {
        return Err(sofa_err("regularized correction is not finite"));
    }

    let sigma_r = sigma_r_curve(cfg, &grid);
    let total_sigma: Vec<f64> = (0..grid.len())
        .map(|i| {
            // `FecPolicy::Off` clears `fec_uncertainty`: the coupling prior
            // still shapes the target above, but its uncertainty no longer
            // widens the noise model. `ABRAS_SABOTAGE_SOFA_FEC_SIGMA_UNGATED`
            // restores the pre-gate "always include" behavior.
            let fec = if cfg.fec_uncertainty || sabotage_fec_sigma_ungated() {
                cfg.fec.uncertainty_sigma_db(grid[i])
            } else {
                0.0
            };
            (sigma_r[i] * sigma_r[i] + cfg.sigma_rig_db * cfg.sigma_rig_db + fec * fec).sqrt()
        })
        .collect();
    let input = GlobalFitInput {
        f_hz: grid.clone(),
        raw_error_db: q_raw,
        total_sigma_db: total_sigma,
        anchor_db: vec![0.0; grid.len()],
        q_min_db: vec![cfg.q_min_db; grid.len()],
        q_max_db: vec![cfg.q_max_db; grid.len()],
    };
    let fitted =
        solve_global_qp(&input, &cfg.fit).ok_or_else(|| sofa_err("Regime-2 global fit failed"))?;
    let mut pts: Vec<(f64, f64)> = grid
        .iter()
        .copied()
        .zip(fitted.q_db.iter().copied())
        .collect();
    // H4a canal preference: a peaking gain over the default canal band, added
    // to the fitted correction on the grid before FIR synthesis. The `0.0`
    // path skips the stage entirely (no float op), so the default stays
    // bit-identical; the preference deliberately may exceed `q_max_db`.
    let canal_gain_db = if sabotage_canal_always() {
        cfg.canal_gain_db + 1.0
    } else {
        cfg.canal_gain_db
    };
    if canal_gain_db != 0.0 {
        for (f, q) in &mut pts {
            *q += canal_peak_db(*f, canal_gain_db, sofa.sampling_rate_hz);
        }
        if pts.iter().any(|(_, q)| !q.is_finite()) {
            return Err(sofa_err("Regime-2 canal-boosted correction is not finite"));
        }
    }
    let fir = crate::hptf::global_fit::synthesize_minimum_phase_fir(
        &pts,
        sofa.sampling_rate_hz,
        ir.n_fft,
        ir.n_taps,
        ir.n_tail,
        ir.headroom_db,
        ir.kaiser_beta,
    )
    .map_err(|e| sofa_err(format!("Regime-2 correction synthesis failed: {e:?}")))?;
    // `synthesize_minimum_phase_fir` bakes the preamp into the IR. Divide the
    // scalar back out here so the correction FIR is unity-gain; the preamp is
    // folded into the written set exactly once after the convolution (H4a).
    let mut correction_ir = fir.ir;
    if fir.preamp_db != 0.0 {
        let undo = 10.0_f64.powf(-fir.preamp_db / 20.0);
        for x in &mut correction_ir {
            *x *= undo;
        }
    }

    // Convolve the one correction FIR into every direction and receiver.
    let n_out = sofa.n + ir.n_taps - 1;
    let n_conv = n_out.next_power_of_two();
    let plan = FftPlan::new(n_conv);
    let n_bins = n_conv / 2 + 1;
    let mut corr_padded = vec![0.0_f64; n_conv];
    corr_padded[..correction_ir.len()].copy_from_slice(&correction_ir);
    let mut corr_scratch = vec![Complex::ZERO; n_conv];
    let mut corr_spectrum = vec![Complex::ZERO; n_bins];
    plan.rfft(&corr_padded, &mut corr_scratch, &mut corr_spectrum);

    let one_ear = regime2_one_ear_sabotage();
    let mut out = sofa.clone();
    out.n = n_out;
    out.ir = vec![0.0_f64; sofa.m * sofa.r * n_out];
    for m in 0..sofa.m {
        for r in 0..sofa.r {
            let hrir = sofa.response(m, r).ok_or_else(|| {
                sofa_err(format!("measurement {m} receiver {r} is out of bounds"))
            })?;
            let mut padded = vec![0.0_f64; n_conv];
            padded[..hrir.len()].copy_from_slice(hrir);
            let mut scratch = vec![Complex::ZERO; n_conv];
            let mut bins = vec![Complex::ZERO; n_bins];
            plan.rfft(&padded, &mut scratch, &mut bins);
            #[cfg(test)]
            regime2_count_convolution();
            if regime2_redundant_fft_sabotage() {
                // Cost regression only: recomputing the same spectrum per HRIR
                // leaves the audio bit-identical, which is why the contract
                // asserts the transform count rather than the output.
                plan.rfft(&corr_padded, &mut corr_scratch, &mut corr_spectrum);
                #[cfg(test)]
                regime2_count_convolution();
            }
            if !(one_ear && r == 1) {
                for k in 0..n_bins {
                    bins[k] = bins[k].mul(corr_spectrum[k]);
                }
            }
            let mut full = vec![0.0_f64; n_conv];
            plan.irfft(&bins, &mut scratch, &mut full);
            let start = (m * sofa.r + r) * n_out;
            out.ir[start..start + n_out].copy_from_slice(&full[..n_out]);
        }
    }
    // H4a decision: fold the preamp into the written set exactly once. A
    // scalar commutes with the LTI convolution, so the relative target error
    // is unchanged, and playback must not apply the gain again; the report
    // (and the sidecar built from it) records the value.
    if fir.preamp_db != 0.0 {
        let fold = 10.0_f64.powf(fir.preamp_db / 20.0);
        for x in &mut out.ir {
            *x *= fold;
        }
        if sabotage_preamp_twice() {
            for x in &mut out.ir {
                *x *= fold;
            }
        }
    }
    out.validate()?;
    Ok((
        out,
        Regime2Report {
            enabled: true,
            knee_db,
            f_hz: grid,
            correction_db: pts.iter().map(|&(_, q)| q).collect(),
            fit_iterations: fitted.iterations,
            preamp_db: fir.preamp_db,
            canal_gain_db,
            correction_ir,
        },
    ))
}

sofa_sabotage_leg!(
    regime2_skip_bake_sabotage,
    "ABRAS_SABOTAGE_REGIME2_SKIP_BAKE"
);

sofa_sabotage_leg!(
    /// `ABRAS_SABOTAGE_ISO226_BYPASS=1|true` makes the bake ignore
    /// [`Regime2Config::target_policy`] and fit the raw knots, so
    /// `iso226_policy_path_matches_explicitly_compensated_knots` goes red. The
    /// unit-test switch for the H13 wiring; it never changes a default run.
    iso226_bypass_sabotage,
    "ABRAS_SABOTAGE_ISO226_BYPASS"
);

sofa_sabotage_leg!(
    /// Sabotage: correct only the left ear. The interaural phase/ILD invariance
    /// in the HUTUBS contract must turn red.
    regime2_one_ear_sabotage,
    "ABRAS_SABOTAGE_REGIME2_ONE_EAR"
);

sofa_sabotage_leg!(
    /// H4a: ignore `regularize` and always run the historical `Policy::auto`.
    sabotage_regularize_ignored,
    "ABRAS_SABOTAGE_SOFA_REGULARIZE_IGNORED"
);

sofa_sabotage_leg!(
    /// H4a: apply +1 dB even when `canal_gain_db == 0.0`, defeating the exact skip.
    sabotage_canal_always,
    "ABRAS_SABOTAGE_SOFA_CANAL_ALWAYS"
);

sofa_sabotage_leg!(
    /// H4a: swap the log-Gaussian canal shape for the RBJ digital peaking
    /// response, whose band-edge gains are sample-rate dependent.
    sabotage_canal_q,
    "ABRAS_SABOTAGE_SOFA_CANAL_Q"
);

sofa_sabotage_leg!(
    /// H4a: fold the preamp into the written set twice.
    sabotage_preamp_twice,
    "ABRAS_SABOTAGE_SOFA_PREAMP_TWICE"
);

sofa_sabotage_leg!(
    /// H4a: make the disabled report claim a nonzero canal gain, so the
    /// knob-off test's zero-default assertion goes red.
    sabotage_disabled_canal,
    "ABRAS_SABOTAGE_SOFA_DISABLED_CANAL"
);

/// H4a canal-gain shape: a log-frequency Gaussian over
/// [`crate::hptf::DEFAULT_CANAL_BAND_HZ`], centred on the geometric mean of the
/// band. The band edges are exactly the half-gain points; `0.0` gain is
/// exactly zero. The `ABRAS_SABOTAGE_SOFA_CANAL_Q` leg evaluates the RBJ
/// digital peaking biquad instead, which is why it is not used in production:
/// at 48 kHz its band-edge gains are 1.908 dB / 1.276 dB for a 4 dB peak
/// instead of 2.0 dB, because the bilinear warp moves with the sample rate.
fn canal_peak_db(f_hz: f64, gain_db: f64, sample_rate_hz: f64) -> f64 {
    if gain_db == 0.0 || !f_hz.is_finite() || f_hz <= 0.0 {
        return 0.0;
    }
    let (low, high) = crate::hptf::DEFAULT_CANAL_BAND_HZ;
    if sabotage_canal_q() {
        return rbj_peaking_db(f_hz, sample_rate_hz, gain_db, low, high);
    }
    let center = (low * high).sqrt();
    let octaves = (high / low).log2();
    let u = 2.0 * (f_hz / center).log2() / octaves;
    gain_db * (-std::f64::consts::LN_2 * u * u).exp()
}

/// RBJ peaking biquad magnitude in dB (Q from the band's octave width); used
/// only by the `ABRAS_SABOTAGE_SOFA_CANAL_Q` leg.
fn rbj_peaking_db(f_hz: f64, sample_rate_hz: f64, gain_db: f64, low: f64, high: f64) -> f64 {
    use std::f64::consts::PI;
    let center = (low * high).sqrt();
    let octaves = (high / low).log2();
    let q = 2.0_f64.powf(octaves).sqrt() / (2.0_f64.powf(octaves) - 1.0);
    let a = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * center / sample_rate_hz;
    let alpha = w0.sin() / (2.0 * q);
    let b = [1.0 + alpha * a, -2.0 * w0.cos(), 1.0 - alpha * a];
    let den = [1.0 + alpha / a, -2.0 * w0.cos(), 1.0 - alpha / a];
    let w = 2.0 * PI * f_hz / sample_rate_hz;
    let (sin_w, cos_w) = w.sin_cos();
    let (sin_2w, cos_2w) = (2.0 * w).sin_cos();
    let eval = |c: &[f64; 3]| {
        (
            c[0] + c[1] * cos_w + c[2] * cos_2w,
            -(c[1] * sin_w + c[2] * sin_2w),
        )
    };
    let (br, bi) = eval(&b);
    let (ar, ai) = eval(&den);
    let mag = ((br * br + bi * bi) / (ar * ar + ai * ai)).sqrt();
    20.0 * mag.log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> SimpleFreeFieldHrir {
        let (m, r, n) = (3usize, 2usize, 5usize);
        let ir = (0..m * r * n)
            .map(|i| (i as f64 - 7.0) / 13.0)
            .collect::<Vec<_>>();
        let delay_samples = (0..m * r).map(|i| i as f64 * 0.25).collect::<Vec<_>>();
        let mut metadata = SofaMetadata {
            title: "Unit HRIR".to_string(),
            database_name: "abras-tests".to_string(),
            organization: "ABRAS".to_string(),
            source_name: Some("source-0".to_string()),
            receiver_name: Some("receiver-0".to_string()),
            ..SofaMetadata::default()
        };
        metadata
            .extra
            .insert("CustomNote".to_string(), "kept".to_string());
        SimpleFreeFieldHrir {
            metadata,
            m,
            r,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples,
            source_position: vec![[30.0, 0.0, 1.0], [0.0, 45.0, 1.5], [-60.0, 10.0, 2.0]],
            receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: Some(vec![[1.0, 0.0, 0.0]]),
            source_up: Some(vec![[0.0, 0.0, 1.0]]),
            emitter_position: Some(vec![[0.0, 0.0, 0.0]]),
            position_metadata: PositionMetadata::default(),
            normalization: Some(Normalization {
                method: 1.0,
                description: Some("diffuse-field equalised".to_string()),
                references: Some("Theile 1986".to_string()),
                uri: Some("https://example.invalid/normalization".to_string()),
            }),
        }
    }

    #[test]
    fn roundtrip_is_bit_exact() {
        let sofa = sample();
        let bytes = write_sofa_bytes(&sofa).expect("write");
        let got = read_sofa_bytes(&bytes).expect("read");
        assert_eq!((got.m, got.r, got.n), (sofa.m, sofa.r, sofa.n));
        assert_eq!(
            got.sampling_rate_hz.to_bits(),
            sofa.sampling_rate_hz.to_bits()
        );
        assert_eq!(got.ir.len(), sofa.ir.len());
        for (i, (a, b)) in got.ir.iter().zip(&sofa.ir).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "Data.IR sample {i}");
        }
        for (i, (a, b)) in got
            .delay_samples
            .iter()
            .zip(&sofa.delay_samples)
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "Data.Delay sample {i}");
        }
        assert_eq!(got.metadata, sofa.metadata);
        assert_eq!(got.source_position, sofa.source_position);
        assert_eq!(got.receiver_position, sofa.receiver_position);
        assert_eq!(got.listener_position, sofa.listener_position);
        assert_eq!(got.listener_view, sofa.listener_view);
        assert_eq!(got.listener_up, sofa.listener_up);
        assert_eq!(got.source_view, sofa.source_view);
        assert_eq!(got.source_up, sofa.source_up);
        assert_eq!(got.emitter_position, sofa.emitter_position);
        assert_eq!(got.position_metadata, sofa.position_metadata);
        assert_eq!(got.normalization, sofa.normalization);
    }

    /// The writer must not mint a file its own reader rejects. AES69 fixes
    /// `DataType` to "FIR" for SimpleFreeFieldHRIR; pre-fix `validate` ignored the
    /// field, the writer emitted "TF", and `read_sofa_bytes` refused the result.
    ///
    /// Sabotage `ABRAS_SABOTAGE_SOFA_DATATYPE_ACCEPT=1` restores the unchecked
    /// write and this test fails on `write_sofa_bytes` returning `Ok`.
    #[test]
    fn writer_refuses_a_data_type_its_reader_rejects() {
        let mut sofa = sample();
        sofa.metadata.data_type = "TF".to_string();
        let err = write_sofa_bytes(&sofa)
            .expect_err("a non-FIR DataType must be refused at write time")
            .to_string();
        assert!(err.contains("DataType"), "{err}");

        // "FIR" and the reader's legacy empty value both still roundtrip.
        sofa.metadata.data_type = "FIR".to_string();
        assert!(write_sofa_bytes(&sofa).is_ok());
        let bytes = write_sofa_bytes(&sofa).expect("FIR write");
        assert!(read_sofa_bytes(&bytes).is_ok());
    }

    /// Optional chunks and the per-measurement forms of the listener/source
    /// vectors must survive write -> read -> compare, including an absent
    /// `Normalization`.
    #[test]
    fn roundtrip_preserves_optional_chunks_with_per_measurement_vectors() {
        let mut sofa = sample();
        sofa.source_view = Some(vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
        sofa.source_up = Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        sofa.emitter_position = Some(vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.2, 0.0]]);
        sofa.listener_position = vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.02, 0.0]];
        sofa.listener_view = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
        sofa.listener_up = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
        sofa.normalization = None;
        let bytes = write_sofa_bytes(&sofa).expect("write");
        let got = read_sofa_bytes(&bytes).expect("read");
        assert_eq!(got.source_view, sofa.source_view);
        assert_eq!(got.source_up, sofa.source_up);
        assert_eq!(got.emitter_position, sofa.emitter_position);
        assert_eq!(got.listener_position, sofa.listener_position);
        assert_eq!(got.listener_view, sofa.listener_view);
        assert_eq!(got.listener_up, sofa.listener_up);
        assert_eq!(got.normalization, None);
        assert_eq!(got.position_metadata, sofa.position_metadata);
    }

    /// The object-header message size field is 16 bits and stores the padded
    /// length, so a payload of 65529..=65535 bytes (which pads to 65536)
    /// cannot be encoded. The writer used to check the raw length, cast the
    /// padded value to `u16` and emit size 0, silently truncating the message
    /// and misaligning every following header. The attribute name has the same
    /// off-by-NUL boundary: its size field counts the trailing NUL.
    /// `ABRAS_SABOTAGE_SOFA_OH_PAD_CHECK=1` restores the raw-length checks and
    /// this test goes red.
    #[test]
    fn oversized_object_header_message_is_rejected_not_truncated() {
        // 8 message-header + 8 name + 16 datatype + 8 dataspace + 65490 value
        // bytes = 65530, which pads to 65536.
        let attr = attr_str("History", &"x".repeat(65_489)).expect("attribute under the limit");
        assert_eq!(attr.len(), 65_530);
        assert!(
            oh_v1(&[(MSG_ATTRIBUTE, attr)]).is_err(),
            "a payload that pads to 65536 must not be encoded in a 16-bit size field"
        );

        let long_name = "n".repeat(u16::MAX as usize);
        assert!(
            attr_str(&long_name, "v").is_err(),
            "a name needing 65536 field bytes with its NUL must be refused"
        );
    }

    /// A dataspace whose extents multiply past `usize` is malformed; the
    /// reader must return an error instead of panicking in `Space::count`.
    #[test]
    fn overflowing_dataspace_extents_are_rejected_not_panicked() {
        let stored = 0u64.to_le_bytes();
        let (bytes, _) = synthetic_chunked_file(&[u64::MAX, 2], &[1, 1, 8], &[], &stored);
        let err = try_read_synthetic_f64(&bytes, "D").unwrap_err().to_string();
        assert!(err.contains("dataspace dimensions"), "{err}");
    }

    /// A chunk key with a base offset near `u64::MAX` must be rejected, not
    /// overflow `usize` in `place_chunk`.
    #[test]
    fn chunk_offset_addition_overflow_is_rejected_not_panicked() {
        let stored = [0u8; 16];
        let (mut bytes, _) = synthetic_chunked_file(&[4], &[2, 8], &[], &stored);
        let tree = bytes
            .windows(4)
            .position(|w| w == b"TREE")
            .expect("chunk B-tree");
        // TREE header (8) + sibling addresses (16) + chunk size/filter mask
        // (8); the first key's dimension-0 offset follows.
        let offset = tree + 32;
        bytes[offset..offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        let err = try_read_synthetic_f64(&bytes, "D").unwrap_err().to_string();
        assert!(err.contains("overflows usize"), "{err}");
    }

    /// HDF5 defines at most `H5Z_MAX_NFILTERS` (32) pipeline entries; a larger
    /// declared count must be rejected at parse time, not panic at the
    /// filter-mask shift.
    #[test]
    fn filter_pipeline_over_the_hdf5_limit_is_rejected() {
        let filters: Vec<(u16, Vec<u32>)> = (0..33).map(|_| (1u16, vec![6u32])).collect();
        let stored = [0u8; 16];
        let (bytes, _) = synthetic_chunked_file(&[4], &[2, 8], &filters, &stored);
        let err = try_read_synthetic_f64(&bytes, "D").unwrap_err().to_string();
        assert!(err.contains("at most 32"), "{err}");
    }

    /// A chunk dimension is file data and HDF5 bounds it by the dataspace extent.
    /// Pre-fix the parser accepted any non-zero `u32`: a single oversized axis made
    /// the element product panic in debug, and 2^30 in every axis wrapped the
    /// product to zero in release, silently returning an all-zero HRIR.
    ///
    /// Sabotage `ABRAS_SABOTAGE_SOFA_CHUNK_SHAPE=1` restores the unchecked walk: the
    /// oversized-axis case reports a chunk-size error instead of the dimension bound,
    /// reddening this test before the 2^30 product (a debug-build panic) is reached.
    #[test]
    fn chunk_dimensions_larger_than_the_dataspace_are_rejected() {
        // A chunk exactly as large as its dataspace is legal (the bound is
        // strict `>`), and its payload must land in every element: the values
        // are distinct so a walk that silently writes nothing cannot pass.
        let mut full_chunk = Vec::new();
        for value in [1.0f64, 2.0, 3.0, 4.0] {
            full_chunk.extend_from_slice(&value.to_le_bytes());
        }
        let (bytes, _) = synthetic_chunked_file(&[4], &[4, 8], &[], &full_chunk);
        let (_, values) =
            try_read_synthetic_f64(&bytes, "D").expect("an in-bounds chunk shape must still parse");
        assert_eq!(
            values,
            vec![1.0, 2.0, 3.0, 4.0],
            "the chunk must fill the dataset"
        );

        let stored = [0u8; 8];

        let (bytes, _) = synthetic_chunked_file(&[4], &[1_024, 8], &[], &stored);
        let err = try_read_synthetic_f64(&bytes, "D")
            .expect_err("a chunk wider than its dataspace must be refused")
            .to_string();
        assert!(err.contains("exceeds the dataspace dimension"), "{err}");

        // 2^30 in every axis overflows `usize` when multiplied: the bound check
        // must fire before any product is formed.
        let (bytes, _) =
            synthetic_chunked_file(&[2, 2, 2], &[1 << 30, 1 << 30, 1 << 30, 8], &[], &stored);
        let err = try_read_synthetic_f64(&bytes, "D")
            .expect_err("an overflowing chunk shape must be refused")
            .to_string();
        assert!(err.contains("exceeds the dataspace dimension"), "{err}");
    }

    /// `Normalization.method` is numeric; NaN in the file must be rejected on
    /// read exactly as the writer rejects it.
    #[test]
    fn non_finite_normalization_is_rejected_on_read() {
        let mut bytes = write_sofa_bytes(&sample()).expect("write");
        let h5 = Hdf5::open(&bytes).expect("open");
        let addr = h5
            .object("Normalization")
            .expect("links")
            .expect("Normalization");
        let ds = h5.dataset_meta(addr).expect("dataset metadata");
        let Layout::Contiguous { addr: data, .. } = ds.layout else {
            panic!("the writer stores Normalization contiguously");
        };
        let at = data as usize;
        bytes[at..at + 8].copy_from_slice(&f64::NAN.to_le_bytes());
        let err = read_sofa_bytes(&bytes).unwrap_err().to_string();
        assert!(err.contains("Normalization.method"), "{err}");
    }

    /// AES69 lists SourcePosition dimensions `IC, MC`: a single row broadcast
    /// over M measurements is valid and must be expanded to one row per
    /// measurement in the typed record.
    #[test]
    fn singleton_source_position_is_broadcast_across_measurements() {
        let sofa = sample();
        let mut bytes = write_sofa_bytes(&sofa).expect("write");
        let h5 = Hdf5::open(&bytes).expect("open");
        let addr = h5
            .object("SourcePosition")
            .expect("links")
            .expect("SourcePosition");
        let off = h5
            .message_data_offset(addr, MSG_DATASPACE)
            .expect("SourcePosition dataspace");
        // Version-1 dataspace: version, rank, flags, five reserved bytes,
        // then the first extent. Claim the singleton form [1, 3].
        bytes[off + 8..off + 16].copy_from_slice(&1u64.to_le_bytes());
        let got = read_sofa_bytes(&bytes).expect("read singleton SourcePosition");
        assert_eq!(got.m, 3);
        assert_eq!(got.source_position, vec![[30.0, 0.0, 1.0]; 3]);
    }

    /// SOFA defines `I` as the singleton dimension, always 1; it is not the
    /// number of ListenerPosition rows. A valid record may broadcast
    /// ListenerPosition (and View/Up) over the M measurements while I stays 1,
    /// so the writer must emit 1 and the reader must not compare I with the row
    /// count. `ABRAS_SABOTAGE_SOFA_I_SCALE_WRITER=1` writes the row count
    /// instead (red at the extent assertion); `ABRAS_SABOTAGE_SOFA_I_SCALE_READER=1`
    /// compares I with the row count (red at the round trip).
    #[test]
    fn singleton_i_dimension_stays_one_with_per_measurement_listener_rows() {
        let mut sofa = sample();
        assert_eq!(sofa.m, 3);
        sofa.listener_position = vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.02, 0.0]];
        sofa.listener_view = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
        sofa.listener_up = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
        let bytes = write_sofa_bytes(&sofa).expect("write");
        let h5 = Hdf5::open(&bytes).expect("open written file");
        let i_addr = h5.object("I").expect("links").expect("I dataset");
        let i_dims = h5
            .dataset_meta(i_addr)
            .expect("I metadata")
            .space
            .dims()
            .to_vec();
        assert_eq!(
            i_dims,
            vec![1],
            "I is the singleton dimension (always 1), not the ListenerPosition row count"
        );
        let got = read_sofa_bytes(&bytes).expect("read back");
        assert_eq!(got.listener_position, sofa.listener_position);
        assert_eq!(got.listener_view, sofa.listener_view);
        assert_eq!(got.listener_up, sofa.listener_up);
    }

    #[test]
    fn rejects_non_hdf5_input() {
        let err = read_sofa_bytes(b"not an hdf5 file")
            .unwrap_err()
            .to_string();
        assert!(err.contains("not an HDF5 file"), "{err}");
        let err = read_sofa_bytes(&[]).unwrap_err().to_string();
        assert!(err.contains("not an HDF5 file"), "{err}");
    }

    #[test]
    fn rejects_truncated_files() {
        let bytes = write_sofa_bytes(&sample()).expect("write");
        for cut in [8, 40, 95, bytes.len() - 4] {
            let err = read_sofa_bytes(&bytes[..cut]).unwrap_err().to_string();
            assert!(
                !err.is_empty(),
                "truncation at {cut} produced an empty error"
            );
        }
    }

    #[test]
    fn rejects_sabotaged_dimension_scale() {
        let sofa = sample();
        let mut bytes = write_sofa_bytes(&sofa).expect("write");
        let h5 = Hdf5::open(&bytes).expect("open");
        let m_oh = h5.object("M").expect("links").expect("M");
        let off = h5
            .message_data_offset(m_oh, MSG_DATASPACE)
            .expect("M dataspace");
        // Version-1 dataspace: version, rank, flags, five reserved bytes, then
        // the first extent. Claim one measurement more than Data.IR carries.
        bytes[off + 8..off + 16].copy_from_slice(&(sofa.m as u64 + 1).to_le_bytes());
        let err = read_sofa_bytes(&bytes).unwrap_err().to_string();
        assert!(
            err.contains("dimension dataset M"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn rejects_sabotaged_ir_extent() {
        let sofa = sample();
        let mut bytes = write_sofa_bytes(&sofa).expect("write");
        let h5 = Hdf5::open(&bytes).expect("open");
        let ir_oh = h5.sofa_dataset("Data.IR").expect("links").expect("Data.IR");
        let off = h5
            .message_data_offset(ir_oh, MSG_DATASPACE)
            .expect("Data.IR dataspace");
        // N is the third extent, at version/rank/flags/reserved + 2 extents.
        let n_off = off + 8 + 16;
        bytes[n_off..n_off + 8].copy_from_slice(&(sofa.n as u64 + 1).to_le_bytes());
        let err = read_sofa_bytes(&bytes).unwrap_err().to_string();
        assert!(!err.is_empty());
    }

    #[test]
    fn rejects_wrong_convention() {
        let mut bytes = write_sofa_bytes(&sample()).expect("write");
        let needle = SOFA_CONVENTIONS.as_bytes();
        let pos = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("convention string in output");
        let last = pos + needle.len() - 1;
        bytes[last] = b'X';
        let err = read_sofa_bytes(&bytes).unwrap_err().to_string();
        assert!(err.contains("unsupported SOFA convention"), "{err}");
    }

    #[test]
    fn rejects_missing_required_dataset() {
        let mut bytes = write_sofa_bytes(&sample()).expect("write");
        // The link message for the `Data.IR` dataset: version 1, flags 0,
        // one-byte name length 7, then "Data.IR".
        let needle = [1u8, 0, 7, b'D', b'a', b't', b'a', b'.', b'I', b'R'];
        let pos = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("Data.IR link message");
        bytes[pos + needle.len() - 1] = b'X';
        let err = read_sofa_bytes(&bytes).unwrap_err().to_string();
        assert!(err.contains("missing required dataset Data.IR"), "{err}");
    }

    /// AES69 marks `Data.Delay` mandatory for `SimpleFreeFieldHRIR`. The reader
    /// used to substitute zeros silently; a missing dataset must be an explicit
    /// error, because "absent" is not the same as the all-zero delay an exporter
    /// writes when the IRs already carry the propagation delay.
    #[test]
    fn missing_data_delay_is_rejected_not_defaulted() {
        let mut bytes = write_sofa_bytes(&sample()).expect("write");
        // Link message for `Data.Delay`: version 1, flags 0, name length 10.
        let needle = [
            1u8, 0, 10, b'D', b'a', b't', b'a', b'.', b'D', b'e', b'l', b'a', b'y',
        ];
        let pos = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("Data.Delay link message");
        bytes[pos + needle.len() - 1] = b'X';
        let err = read_sofa_bytes(&bytes).unwrap_err().to_string();
        assert!(
            err.contains("missing required dataset Data.Delay"),
            "unexpected error: {err}"
        );
        // SABOTAGE: ABRAS_SABOTAGE_SOFA_MISSING_DELAY_DEFAULT=1 restores the
        // silent zero fill, so the read succeeds and unwrap_err panics.
    }

    /// AES69 marks ListenerPosition, ListenerView and ListenerUp mandatory for
    /// SimpleFreeFieldHRIR. Renaming each link must be a hard read error, not a
    /// silent fallback to an identity pose.
    #[test]
    fn rejects_missing_mandatory_listener_datasets() {
        for name in ["ListenerPosition", "ListenerView", "ListenerUp"] {
            let mut bytes = write_sofa_bytes(&sample()).expect("write");
            let mut needle = vec![1u8, 0, name.len() as u8];
            needle.extend_from_slice(name.as_bytes());
            let pos = bytes
                .windows(needle.len())
                .position(|w| w == needle)
                .unwrap_or_else(|| panic!("{name} link message"));
            let last = pos + needle.len() - 1;
            bytes[last] = b'X';
            let err = read_sofa_bytes(&bytes).unwrap_err().to_string();
            assert!(
                err.contains(&format!("missing required dataset {name}")),
                "renaming {name}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn missing_optional_attributes_and_datasets_use_defaults() {
        let mut bytes = write_sofa_bytes(&sample()).expect("write");
        // Rename (not delete) the optional root attribute and the optional
        // SourceView dataset link; the reader must fall back to defaults.
        for needle in [b"Title".as_slice(), b"SourceView".as_slice()] {
            let pos = bytes
                .windows(needle.len())
                .position(|w| w == needle)
                .expect("optional name in output");
            bytes[pos] = b'X';
        }
        let got = read_sofa_bytes(&bytes).expect("read without optional fields");
        assert_eq!(got.metadata.title, "");
        assert_eq!(got.source_view, None);
        assert_eq!(got.m, 3);
        assert_eq!(got.ir.len(), 30);
    }

    /// Manual cross-check hooks: set `ABRAS_SOFA_DUMP_PATH` to emit a file for
    /// `h5dump`, and/or `ABRAS_SOFA_TEST_FILE` to read a real SOFA file.
    ///
    /// Declared ignore: with neither variable set this hook would validate
    /// nothing and pass green, which is the false-green failure mode the
    /// fixture policy forbids. A forced `--ignored` run without a path panics
    /// here, naming both variables.
    #[test]
    #[ignore = "manual h5dump / real-file cross-check; set ABRAS_SOFA_DUMP_PATH \
               and/or ABRAS_SOFA_TEST_FILE, then run with --ignored"]
    fn external_validation_hooks() {
        let dump = std::env::var_os("ABRAS_SOFA_DUMP_PATH");
        let check = std::env::var_os("ABRAS_SOFA_TEST_FILE");
        assert!(
            dump.is_some() || check.is_some(),
            "external_validation_hooks validates nothing without ABRAS_SOFA_DUMP_PATH \
             or ABRAS_SOFA_TEST_FILE: set at least one and run with --ignored"
        );
        if let Some(path) = dump {
            let bytes = write_sofa_bytes(&sample()).expect("write");
            std::fs::write(path, bytes).expect("dump");
        }
        if let Some(path) = check {
            let sofa = read_sofa_file(Path::new(&path)).expect("real SOFA file");
            assert_eq!(sofa.metadata.sofa_conventions, SOFA_CONVENTIONS);
            assert!(sofa.m > 0 && sofa.r > 0 && sofa.n > 0);
            assert_eq!(sofa.ir.len(), sofa.m * sofa.r * sofa.n);
            let ir_sum: f64 = sofa.ir.iter().sum();
            let delay_sum: f64 = sofa.delay_samples.iter().sum();
            eprintln!(
                "real SOFA: M={} R={} N={} fs={} Hz title={:?} ir_sum={ir_sum:.17e} \
                 delay_sum={delay_sum:.17e} ir_first={:.17e} ir_last={:.17e}",
                sofa.m,
                sofa.r,
                sofa.n,
                sofa.sampling_rate_hz,
                sofa.metadata.title,
                sofa.ir[0],
                sofa.ir[sofa.ir.len() - 1]
            );
        }
    }

    // ---- FMM-BEM -> SOFA export -------------------------------------------

    fn bem_test_solver() -> FmmBemSolver {
        let mesh = crate::bem::TriangleMesh::sphere(0.0875, 1);
        FmmBemSolver::new(&mesh).expect("build BEM solver")
    }

    fn bem_test_directions() -> Vec<[f64; 3]> {
        vec![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    }

    fn bem_test_hrirs(
        solver: &FmmBemSolver,
        directions: &[[f64; 3]],
        ir_len: usize,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        synthesize_bem_hrirs(
            solver,
            directions,
            48_000,
            ir_len,
            &AtmosphereCfg::default(),
            false,
        )
        .expect("synthesize BEM HRIRs")
    }

    /// Invariants the export promises: the IR grid, the receiver positions and
    /// `Data.Delay` all describe the same set the solver produced.
    fn check_bem_export_alignment(
        sofa: &SimpleFreeFieldHrir,
        solver: &FmmBemSolver,
        directions: &[[f64; 3]],
        ir_len: usize,
    ) -> std::result::Result<(), String> {
        if sofa.m != directions.len() {
            return Err(format!(
                "M = {} but the grid has {} directions",
                sofa.m,
                directions.len()
            ));
        }
        if sofa.r != 2 {
            return Err(format!("R = {}, expected 2", sofa.r));
        }
        if sofa.n != ir_len {
            return Err(format!(
                "N = {}, expected solver IR length {ir_len}",
                sofa.n
            ));
        }
        if sofa.delay_samples.len() != sofa.m * 2 {
            return Err(format!(
                "Data.Delay has {} values, expected M*R = {}",
                sofa.delay_samples.len(),
                sofa.m * 2
            ));
        }
        if sofa.delay_samples.iter().any(|&v| v != 0.0) {
            return Err(
                "Data.Delay must be zero: the stored IR already carries the pre-delay".into(),
            );
        }
        for (m, want) in directions.iter().enumerate() {
            let want = cartesian_to_sofa_spherical(*want);
            match sofa.source_position.get(m) {
                Some(row)
                    if row
                        .iter()
                        .zip(want.iter())
                        .all(|(a, b)| (a - b).abs() <= 1e-12) => {}
                Some(row) => {
                    return Err(format!(
                        "SourcePosition[{m}] = {row:?}, spherical grid = {want:?}"
                    ));
                }
                None => return Err(format!("SourcePosition is missing row {m}")),
            }
            for ri in 0..2 {
                match sofa.response(m, ri) {
                    Some(samples) if samples.len() == ir_len => {}
                    Some(samples) => {
                        return Err(format!(
                            "IR[{m}][{ri}] has {} samples, expected {ir_len}",
                            samples.len()
                        ));
                    }
                    None => return Err(format!("IR[{m}][{ri}] is missing")),
                }
            }
        }
        let (Some(left), Some(right)) = (
            solver.elements.get(solver.left_ear_elem),
            solver.elements.get(solver.right_ear_elem),
        ) else {
            return Err("solver ear element index is out of range".into());
        };
        if sofa.receiver_position != vec![left.centroid, right.centroid] {
            return Err("ReceiverPosition does not match the solver's ear elements".into());
        }
        Ok(())
    }

    #[test]
    fn bem_export_roundtrips_with_full_length_ir() {
        let solver = bem_test_solver();
        let directions = bem_test_directions();
        let ir_len = 256usize;
        let hrirs = bem_test_hrirs(&solver, &directions, ir_len);
        for (m, (left, right)) in hrirs.iter().enumerate() {
            assert_eq!(left.len(), ir_len, "solver left IR {m} length");
            assert_eq!(right.len(), ir_len, "solver right IR {m} length");
        }

        let sofa =
            sofa_from_bem_hrirs(&solver, &directions, &hrirs, 48_000.0).expect("convert BEM HRIRs");
        assert_eq!((sofa.m, sofa.r, sofa.n), (directions.len(), 2, ir_len));
        // Every AES69 mandatory global attribute must be present and populated.
        for (name, value) in [
            ("Conventions", &sofa.metadata.conventions),
            ("Version", &sofa.metadata.version),
            ("SOFAConventions", &sofa.metadata.sofa_conventions),
            (
                "SOFAConventionsVersion",
                &sofa.metadata.sofa_conventions_version,
            ),
            ("DataType", &sofa.metadata.data_type),
            ("RoomType", &sofa.metadata.room_type),
            ("Title", &sofa.metadata.title),
            ("DatabaseName", &sofa.metadata.database_name),
            ("ListenerShortName", &sofa.metadata.listener_short_name),
            ("Organization", &sofa.metadata.organization),
            ("AuthorContact", &sofa.metadata.author_contact),
            ("License", &sofa.metadata.license),
            ("DateCreated", &sofa.metadata.date_created),
            ("DateModified", &sofa.metadata.date_modified),
        ] {
            assert!(
                !value.is_empty(),
                "mandatory SOFA attribute {name} is empty"
            );
        }
        assert_eq!(sofa.metadata.application_name, "abras");
        assert_eq!(sofa.metadata.application_version, env!("CARGO_PKG_VERSION"));
        assert_eq!(sofa.metadata.license, "AGPL-3.0-only");
        assert_eq!(sofa.metadata.sofa_conventions, SOFA_CONVENTIONS);
        // AES69 SimpleFreeFieldHRIR stores SourcePosition as spherical
        // (azimuth degrees, elevation degrees, radius metres).
        assert_eq!(sofa.position_metadata.source_type, "spherical");
        assert_eq!(sofa.position_metadata.source_units, "degree, degree, metre");
        assert_eq!(
            sofa.source_position,
            vec![
                [0.0, 0.0, 1.0],
                [90.0, 0.0, 1.0],
                [180.0, 0.0, 1.0],
                [-90.0, 0.0, 1.0]
            ],
            "axis directions must convert to exact spherical triples"
        );
        check_bem_export_alignment(&sofa, &solver, &directions, ir_len).expect("alignment");

        let bytes = write_sofa_bytes(&sofa).expect("write");
        let got = read_sofa_bytes(&bytes).expect("read");
        assert_eq!((got.m, got.r, got.n), (sofa.m, sofa.r, sofa.n));
        assert_eq!(got.sampling_rate_hz, 48_000.0);
        assert_eq!(got.metadata.application_name, "abras");
        assert_eq!(got.metadata.license, "AGPL-3.0-only");
        assert_eq!(got.metadata.sofa_conventions, SOFA_CONVENTIONS);
        assert_eq!(got.position_metadata.source_type, "spherical");
        assert_eq!(got.position_metadata.source_units, "degree, degree, metre");
        assert_eq!(got.source_position, sofa.source_position);
        assert_eq!(got.receiver_position, sofa.receiver_position);
        assert_eq!(got.delay_samples, vec![0.0; directions.len() * 2]);
        for (m, (left, right)) in hrirs.iter().enumerate() {
            for (ri, want) in [left.as_slice(), right.as_slice()].into_iter().enumerate() {
                let have = got.response(m, ri).expect("response");
                assert_eq!(have.len(), ir_len, "written IR[{m}][{ri}] length");
                for (i, (a, b)) in have.iter().zip(want.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-15,
                        "IR[{m}][{ri}][{i}] written {a} vs solver {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn bem_export_rejects_a_zero_length_direction() {
        let solver = bem_test_solver();
        let mut directions = bem_test_directions();
        let ir_len = 256usize;
        let mut hrirs = bem_test_hrirs(&solver, &directions, ir_len);
        directions.push([0.0, 0.0, 0.0]);
        hrirs.push((vec![0.0; ir_len], vec![0.0; ir_len]));
        let err = sofa_from_bem_hrirs(&solver, &directions, &hrirs, 48_000.0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("origin") && err.contains("non-zero"),
            "a zero-length export direction must be refused, got: {err}"
        );
        // SABOTAGE: ABRAS_SABOTAGE_SOFA_ORIGIN_AS_FRONT=1 restores the silent
        // azimuth-0 / elevation-0 export, so unwrap_err panics.
    }

    #[test]
    fn bem_export_grid_delay_and_ir_length_must_agree() {
        let solver = bem_test_solver();
        let directions = bem_test_directions();
        let ir_len = 256usize;
        let hrirs = bem_test_hrirs(&solver, &directions, ir_len);
        let sofa = sofa_from_bem_hrirs(&solver, &directions, &hrirs, 48_000.0).expect("convert");
        check_bem_export_alignment(&sofa, &solver, &directions, ir_len).expect("baseline");

        let mut broken = sofa.clone();
        broken.source_position[1][2] += 0.05;
        assert!(
            check_bem_export_alignment(&broken, &solver, &directions, ir_len).is_err(),
            "a SourcePosition row that disagrees with the IR grid must be rejected"
        );

        let mut broken = sofa.clone();
        broken.delay_samples[3] = 1.0;
        assert!(
            check_bem_export_alignment(&broken, &solver, &directions, ir_len).is_err(),
            "nonzero Data.Delay must be rejected (the IR already carries the pre-delay)"
        );

        let mut broken = sofa.clone();
        broken.ir.pop();
        assert!(
            broken.validate().is_err(),
            "a truncated Data.IR must fail validate()"
        );
        assert!(
            check_bem_export_alignment(&broken, &solver, &directions, ir_len).is_err(),
            "a truncated Data.IR must be rejected"
        );

        let mut broken = sofa.clone();
        broken.receiver_position.swap(0, 1);
        assert!(
            check_bem_export_alignment(&broken, &solver, &directions, ir_len).is_err(),
            "swapped ears must be rejected"
        );
    }

    #[test]
    fn bem_synthesis_rejects_ir_len_that_would_truncate() {
        let solver = bem_test_solver();
        let directions = bem_test_directions();
        let err = synthesize_bem_hrirs(
            &solver,
            &directions,
            48_000,
            300,
            &AtmosphereCfg::default(),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("power of two"), "{err}");
    }

    #[test]
    fn bem_direction_grid_is_stated_and_reproducible() {
        let a = bem_sofa_direction_grid(512, 2.0).expect("grid");
        let b = bem_sofa_direction_grid(512, 2.0).expect("grid");
        assert_eq!(a, b, "the grid must be reproducible bit-for-bit");
        assert_eq!(a.len(), 512);
        for (i, p) in a.iter().enumerate() {
            let radius = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!(
                (radius - 2.0).abs() <= 1e-12,
                "direction {i} radius {radius}, expected 2 m"
            );
        }
        assert!(bem_sofa_direction_grid(BEM_SOFA_MIN_DIRECTIONS - 1, 1.0).is_err());
        assert!(bem_sofa_direction_grid(BEM_SOFA_MAX_DIRECTIONS + 1, 1.0).is_err());
        assert!(bem_sofa_direction_grid(256, 0.0).is_err());
    }

    /// Manual cross-check hook for the BEM export: set
    /// `ABRAS_BEM_SOFA_DUMP_PATH` to write a real exported file for `h5dump`
    /// and `h5py` to inspect.
    ///
    /// Declared ignore: without an output path this hook validates nothing; a
    /// forced `--ignored` run panics here instead of returning green.
    #[test]
    #[ignore = "manual h5dump cross-check; set ABRAS_BEM_SOFA_DUMP_PATH, then run \
               with --ignored"]
    fn external_validation_hook_bem_export() {
        let path = std::env::var_os("ABRAS_BEM_SOFA_DUMP_PATH").unwrap_or_else(|| {
            panic!(
                "ABRAS_BEM_SOFA_DUMP_PATH is required: this hook exports a BEM SOFA for \
                 h5dump/h5py and validates nothing without an output path; set it and run \
                 with --ignored"
            )
        });
        let solver = bem_test_solver();
        let directions = bem_test_directions();
        let sofa = sofa_from_bem_solver(
            &solver,
            &directions,
            48_000,
            256,
            &AtmosphereCfg::default(),
            false,
        )
        .expect("export");
        write_sofa_file(Path::new(&path), &sofa).expect("write BEM SOFA");
        let bytes = std::fs::metadata(&path).expect("export metadata").len();
        println!(
            "BEM SOFA: M={} R={} N={} fs={} bytes={bytes} path={}",
            sofa.m,
            sofa.r,
            sofa.n,
            sofa.sampling_rate_hz,
            Path::new(&path).display()
        );
    }

    // -----------------------------------------------------------------
    // Compressed (shuffle + deflate) chunk support
    // -----------------------------------------------------------------

    use std::path::{Path, PathBuf};

    /// Root of the local SOFA fixture tree holding the compressed originals
    /// and their repacked `*_uncompressed.sofa` copies, plus the public KU100
    /// set. Returns `None` when `ABRAS_SOFA_FIXTURE_ROOT` is unset or not a
    /// directory; the real-file tests require it and panic with a message
    /// naming the variable, because a missing fixture must fail rather than
    /// turn into a passing test.
    fn sofa_fixture_root() -> Option<PathBuf> {
        let root = std::env::var_os("ABRAS_SOFA_FIXTURE_ROOT").map(PathBuf::from)?;
        root.is_dir().then_some(root)
    }

    /// Return a fixture file under `root`, or `None` when it is absent.
    /// Callers that require the file must unwrap with a message naming the
    /// path; the `Option` form is only for fixture sets that legitimately vary
    /// (a partial tree may skip a pair, but the test then asserts at least one
    /// pair was compared).
    fn fixture_file(root: &Path, relative: &str) -> Option<PathBuf> {
        let path = root.join(relative);
        path.is_file().then_some(path)
    }

    /// Extract a top-level dataset's stored bytes through the private HDF5
    /// reader, before any SOFA-level interpretation.
    fn raw_dataset(path: &Path, name: &str) -> Vec<u8> {
        let bytes = std::fs::read(path).expect("read SOFA file");
        let h5 = Hdf5::open(&bytes).expect("open HDF5");
        let addr = h5
            .object(name)
            .expect("read root links")
            .unwrap_or_else(|| panic!("{}: missing {name}", path.display()));
        let ds = h5.dataset_meta(addr).expect("dataset metadata");
        h5.dataset_raw(&ds).expect("dataset bytes")
    }

    fn assert_bytes_identical(a: &[u8], b: &[u8], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: byte length differs");
        if let Some(at) = a.iter().zip(b).position(|(x, y)| x != y) {
            panic!(
                "{what}: first differing byte at offset {at}: {:#04x} != {:#04x}",
                a[at], b[at]
            );
        }
    }

    fn filter_pipeline_v2(filters: &[(u16, Vec<u32>)]) -> Vec<u8> {
        let mut out = vec![2u8, filters.len() as u8];
        for (id, client_data) in filters {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes()); // flags
            out.extend_from_slice(&(client_data.len() as u16).to_le_bytes());
            for value in client_data {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        out
    }

    /// HDF5 Format Specification 3.0 IV.A.2.l / `H5O__pline_decode`: a v2 entry
    /// is `id u16`; for user-defined filters (id >= 256) `name_length u16`;
    /// then `flags u16`, `cd_nelmts u16`, the name bytes and the client data.
    /// The pre-fix parser skipped the name before reading `flags`/`cd_nelmts`,
    /// so a named entry misaligned and the following filter was never reached:
    /// `ABRAS_SABOTAGE_SOFA_FILTER_V2_ORDER=1` restores that walk, which reds
    /// this test, while the spec order above parses both entries.
    #[test]
    fn filter_pipeline_v2_user_defined_filter_followed_by_a_known_one() {
        let mut bytes = vec![2u8, 2u8];
        // Filter 1: user-defined (id 256), 4-byte name, flags 1, two words.
        bytes.extend_from_slice(&256u16.to_le_bytes());
        bytes.extend_from_slice(&4u16.to_le_bytes()); // name length
        bytes.extend_from_slice(&1u16.to_le_bytes()); // flags
        bytes.extend_from_slice(&2u16.to_le_bytes()); // cd_nelmts
        bytes.extend_from_slice(b"abcd"); // name
        bytes.extend_from_slice(&0x1122_3344u32.to_le_bytes());
        bytes.extend_from_slice(&0x5566_7788u32.to_le_bytes());
        // Filter 2: deflate (id 1), no name, one client word (level 6).
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // flags
        bytes.extend_from_slice(&1u16.to_le_bytes()); // cd_nelmts
        bytes.extend_from_slice(&6u32.to_le_bytes());

        let filters =
            parse_filter_pipeline(&bytes).expect("a version-2 pipeline with a named filter");
        assert_eq!(filters.len(), 2, "both entries must be reached");
        assert_eq!(filters[0].id, 256);
        assert_eq!(filters[0].client_data, vec![0x1122_3344, 0x5566_7788]);
        assert_eq!(filters[1].id, 1, "the entry after the named filter");
        assert_eq!(filters[1].client_data, vec![6]);
    }

    fn layout_chunked(addr: u64, chunk_dims: &[u32]) -> Vec<u8> {
        let mut out = vec![3u8, 2u8, chunk_dims.len() as u8];
        out.extend_from_slice(&addr.to_le_bytes());
        for dim in chunk_dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out
    }

    /// Build a classic HDF5 file holding one root-level chunked dataset `D`.
    /// `stored` is the exact chunk payload (already filtered by the caller),
    /// and `filters` is written as a version-2 filter pipeline message.
    fn synthetic_chunked_file(
        dims: &[u64],
        chunk_dims: &[u32],
        filters: &[(u16, Vec<u32>)],
        stored: &[u8],
    ) -> (Vec<u8>, u64) {
        assert_eq!(chunk_dims.len(), dims.len() + 1);
        let mut out = Out::new();
        write_superblock_placeholder(&mut out);
        let chunk_addr = out.data(stored);

        let key_size = 8 + 8 * (dims.len() + 1);
        let mut node = Vec::new();
        node.extend_from_slice(b"TREE");
        node.push(1); // chunk B-tree
        node.push(0); // leaf
        node.extend_from_slice(&1u16.to_le_bytes()); // one entry
        node.extend_from_slice(&u64::MAX.to_le_bytes()); // left sibling
        node.extend_from_slice(&u64::MAX.to_le_bytes()); // right sibling
        node.extend_from_slice(&(stored.len() as u32).to_le_bytes());
        node.extend_from_slice(&0u32.to_le_bytes()); // filter mask
        for _ in 0..=dims.len() {
            node.extend_from_slice(&0u64.to_le_bytes()); // offsets + element offset
        }
        node.extend_from_slice(&chunk_addr.to_le_bytes());
        node.extend(std::iter::repeat_n(0u8, key_size)); // trailing key
        let btree_addr = out.data(&node);

        let mut messages = dataset_messages(
            dims,
            dt_f64(),
            layout_chunked(btree_addr, chunk_dims),
            Vec::new(),
        );
        if !filters.is_empty() {
            messages.push((MSG_FILTER_PIPELINE, filter_pipeline_v2(filters)));
        }
        let dataset_oh = out.oh(&messages).expect("dataset object header");
        let root_oh = out
            .oh(&group_messages(
                &[("D".to_string(), dataset_oh)],
                Vec::new(),
            ))
            .expect("root object header");
        let eof = out.len() as u64;
        out.patch_u64(40, eof);
        out.patch_u64(64, root_oh);
        (out.buf, chunk_addr)
    }

    fn read_synthetic_f64(bytes: &[u8], name: &str) -> (Space, Vec<f64>) {
        let h5 = Hdf5::open(bytes).expect("open synthetic HDF5");
        let addr = h5
            .object(name)
            .expect("read links")
            .unwrap_or_else(|| panic!("synthetic file has no {name}"));
        h5.dataset_f64(addr).expect("read synthetic dataset")
    }

    /// Fallible twin of [`read_synthetic_f64`] for malformed-file tests.
    fn try_read_synthetic_f64(bytes: &[u8], name: &str) -> Result<(Space, Vec<f64>)> {
        let h5 = Hdf5::open(bytes)?;
        let addr = h5
            .object(name)?
            .ok_or_else(|| sofa_err(format!("synthetic file has no {name}")))?;
        h5.dataset_f64(addr)
    }

    /// Forward HDF5 shuffle, used only to build compressed test fixtures.
    fn shuffle_bytes(data: &[u8], elem: usize) -> Vec<u8> {
        assert!(elem > 0 && data.len().is_multiple_of(elem));
        let count = data.len() / elem;
        let mut out = vec![0u8; data.len()];
        for byte in 0..elem {
            for element in 0..count {
                out[byte * count + element] = data[element * elem + byte];
            }
        }
        out
    }

    /// Real compressed SOFA files must decode bit-for-bit to their repacked
    /// uncompressed references: the DTF NH16 dataset and the HUTUBS database
    /// (CC BY 4.0, DOI 10.14279/depositonce-8487). The compression tested is
    /// the HDF5 shuffle + deflate chain these files carry. The comparison
    /// uses the raw stored bytes of `Data.IR` and `Data.Delay`, then the full
    /// public reader. The tree is required (`ABRAS_SOFA_FIXTURE_ROOT`) and at
    /// least one complete pair must exist: a missing tree or an empty pair set
    /// fails here, never skips.
    #[test]
    fn compressed_chunks_match_uncompressed_references() {
        let root = sofa_fixture_root().unwrap_or_else(|| {
            panic!(
                "ABRAS_SOFA_FIXTURE_ROOT is required by the real-file SOFA tests: set it to a \
                 directory holding localization/dtf_nh16.sofa plus \
                 localization/dtf_nh16_uncompressed.sofa (and the HUTUBS pp1 measured/simulated \
                 SOFA files, each beside an _uncompressed copy); a missing fixture fails, never \
                 skips"
            )
        });
        let pairs = [
            (
                "localization/dtf_nh16.sofa",
                "localization/dtf_nh16_uncompressed.sofa",
            ),
            (
                "validation/hutubs/pp1_HRIRs_measured.sofa",
                "validation/hutubs/pp1_HRIRs_measured_uncompressed.sofa",
            ),
            (
                "validation/hutubs/pp1_HRIRs_simulated.sofa",
                "validation/hutubs/pp1_HRIRs_simulated_uncompressed.sofa",
            ),
        ];
        let mut compared = 0usize;
        for (compressed_rel, plain_rel) in pairs {
            let (Some(compressed), Some(plain)) = (
                fixture_file(&root, compressed_rel),
                fixture_file(&root, plain_rel),
            ) else {
                continue;
            };
            for name in ["Data.IR", "Data.Delay"] {
                let got = raw_dataset(&compressed, name);
                let want = raw_dataset(&plain, name);
                assert_bytes_identical(&got, &want, &format!("{name} in {}", compressed.display()));
                compared += 1;
            }

            let got = read_sofa_file(&compressed).expect("read compressed SOFA");
            let want = read_sofa_file(&plain).expect("read uncompressed SOFA");
            assert_eq!((got.m, got.r, got.n), (want.m, want.r, want.n));
            assert_eq!(
                got.sampling_rate_hz.to_bits(),
                want.sampling_rate_hz.to_bits()
            );
            assert_eq!(got.ir.len(), want.ir.len());
            for (i, (a, b)) in got.ir.iter().zip(&want.ir).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Data.IR[{i}] differs in {}",
                    compressed.display()
                );
            }
            assert_eq!(got.delay_samples.len(), want.delay_samples.len());
            for (i, (a, b)) in got
                .delay_samples
                .iter()
                .zip(&want.delay_samples)
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Data.Delay[{i}] differs in {}",
                    compressed.display()
                );
            }
            eprintln!(
                "{}: Data.IR {} B, Data.Delay {} B, compressed decode is bit-identical to {}",
                compressed.display(),
                raw_dataset(&compressed, "Data.IR").len(),
                raw_dataset(&compressed, "Data.Delay").len(),
                plain.display()
            );
        }
        assert!(
            compared > 0,
            "ABRAS_SOFA_FIXTURE_ROOT={} holds no complete compressed/uncompressed SOFA \
             fixture pair: the real-file compression contract must fail rather than pass \
             without a pair. Expected localization/dtf_nh16.sofa plus \
             localization/dtf_nh16_uncompressed.sofa, or a HUTUBS pp1 measured/simulated \
             SOFA beside its _uncompressed copy.",
            root.display()
        );
    }

    /// Regression for the public KU100 HRIR set (Bernschütz, Zenodo
    /// 10.5281/zenodo.3928297, `HRIR_L2354.sofa`, SHA-256 `eccc57a9…`): the ARI
    /// SOFA API writes empty optional strings (`References`, `ApplicationName`,
    /// `ApplicationVersion`) as HDF5 null dataspaces. The reader must read those
    /// as empty attributes rather than rejecting the file. The dataset is not
    /// vendored; set `ABRAS_SOFA_FIXTURE_ROOT` to a tree containing
    /// `binaural/ku100/HRIR_L2354.sofa`. A missing fixture fails (panic),
    /// never skips.
    #[test]
    fn ku100_null_dataspace_attributes_are_empty() {
        let root = sofa_fixture_root().unwrap_or_else(|| {
            panic!(
                "ABRAS_SOFA_FIXTURE_ROOT is required by the real-file SOFA tests: set it to a \
                 directory holding binaural/ku100/HRIR_L2354.sofa; a missing fixture fails, \
                 never skips"
            )
        });
        let path = fixture_file(&root, "binaural/ku100/HRIR_L2354.sofa").unwrap_or_else(|| {
            panic!(
                "missing binaural/ku100/HRIR_L2354.sofa under ABRAS_SOFA_FIXTURE_ROOT={}: the \
                 KU100 null-dataspace contract fails rather than skips",
                root.display()
            )
        });
        let sofa = read_sofa_file(&path).expect("read KU100 SOFA");
        assert_eq!((sofa.m, sofa.r, sofa.n), (2354, 2, 128));
        assert_eq!(sofa.sampling_rate_hz, 48_000.0);
        assert_eq!(sofa.metadata.references, "");
        assert_eq!(sofa.metadata.application_name, "");
        assert_eq!(sofa.metadata.application_version, "");
        assert_eq!(sofa.metadata.sofa_conventions, SOFA_CONVENTIONS);
        assert_eq!(sofa.source_position[0], [0.0, 90.0, 3.25]);
        // Stored as float32 in the file, so compare at float32 resolution.
        assert_eq!(sofa.receiver_position.len(), 2);
        for (row, sign) in sofa.receiver_position.iter().zip([1.0, -1.0]) {
            assert_eq!(row[0], 0.0);
            assert!((row[1] - sign * 0.0875).abs() < 1e-6, "{row:?}");
            assert_eq!(row[2], 0.0);
        }
        assert_eq!(sofa.delay_samples.len(), 2354 * 2);
        assert!(sofa.delay_samples.iter().all(|&d| d == 0.0));
        assert_eq!(sofa.ir.len(), 2354 * 2 * 128);
        // First stored float32 sample, widened to f64 by the reader.
        assert_eq!(sofa.ir[0], 1.521_723_651_718_683e-4);
        sofa.validate().expect("KU100 file validates");
        eprintln!(
            "KU100: M={} R={} N={} fs={} Hz, null References/Application* read as empty",
            sofa.m, sofa.r, sofa.n, sofa.sampling_rate_hz
        );
    }

    /// A synthetic chunked dataset filtered with shuffle + deflate must decode
    /// to exactly the values of the same dataset stored unfiltered.
    #[test]
    fn synthetic_shuffle_deflate_chunk_roundtrip_is_bit_exact() {
        let values: Vec<f64> = (0..24)
            .map(|i| (i as f64 - 11.5) / 7.0 + (i % 5) as f64 * 0.03125)
            .collect();
        let raw = f64_bytes(&values);
        let dims = [3u64, 2, 4];
        let chunk_dims = [3u32, 2, 4, 8];
        let shuffled = shuffle_bytes(&raw, 8);
        let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&shuffled, 6);

        let (filtered, _) = synthetic_chunked_file(
            &dims,
            &chunk_dims,
            &[(2, vec![8]), (1, vec![6])],
            &compressed,
        );
        let (plain, _) = synthetic_chunked_file(&dims, &chunk_dims, &[], &raw);

        let (space, got) = read_synthetic_f64(&filtered, "D");
        assert_eq!(space.dims(), [3usize, 2, 4].as_slice());
        let (_, control) = read_synthetic_f64(&plain, "D");
        assert_eq!(got.len(), values.len());
        for (i, (a, b)) in got.iter().zip(&control).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "sample {i} differs from control");
        }
        for (i, (a, b)) in got.iter().zip(&values).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "sample {i} differs from input");
        }
    }

    /// A corrupt zlib stream must be rejected with a deflate-specific error,
    /// not silently accepted or decoded to zeros.
    #[test]
    fn corrupt_deflate_chunk_is_rejected_with_a_clear_error() {
        let values: Vec<f64> = (0..24).map(|i| i as f64 * 1.25 + 0.125).collect();
        let raw = f64_bytes(&values);
        let shuffled = shuffle_bytes(&raw, 8);
        let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&shuffled, 6);
        let (mut bytes, chunk_addr) = synthetic_chunked_file(
            &[3, 2, 4],
            &[3, 2, 4, 8],
            &[(2, vec![8]), (1, vec![6])],
            &compressed,
        );
        bytes[chunk_addr as usize] ^= 0xff;
        let h5 = Hdf5::open(&bytes).expect("open corrupted file");
        let addr = h5.object("D").expect("links").expect("D");
        let err = h5
            .dataset_raw(&h5.dataset_meta(addr).expect("metadata"))
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("deflate"), "{msg}");
        assert!(msg.contains("inflate"), "{msg}");
    }

    /// `Data.Delay` is `[M, R]`; a 1-D `[M]` array with `R = 1` is the squeezed
    /// `[M, 1]` column and carries one delay per measurement. Reading it as the
    /// `[1, R]` broadcast row would give every measurement the first delay and
    /// drop its ITD. `ABRAS_SABOTAGE_SOFA_DELAY_MONO_BROADCAST=1` restores that
    /// broadcast, so the per-measurement assertion goes red.
    #[test]
    fn one_dimensional_data_delay_keeps_each_measurements_delay() {
        let column = Space::Simple(vec![3]);
        let got = delay_from_dims(&column, vec![1.5, 2.5, 3.5], 3, 1).expect("column");
        assert_eq!(
            got,
            vec![1.5, 2.5, 3.5],
            "each measurement keeps its own Data.Delay"
        );
        // A singleton [1] with R = 1 is the broadcast row, not a column.
        let singleton = Space::Simple(vec![1]);
        assert_eq!(
            delay_from_dims(&singleton, vec![7.0], 3, 1).expect("broadcast"),
            vec![7.0; 3]
        );
        // [1, R] broadcast and the full [M, R] array are unchanged.
        let row = Space::Simple(vec![1, 2]);
        assert_eq!(
            delay_from_dims(&row, vec![4.0, 5.0], 3, 2).expect("row"),
            vec![4.0, 5.0, 4.0, 5.0, 4.0, 5.0]
        );
        let full = Space::Simple(vec![3, 2]);
        let full_values: Vec<f64> = (0..6).map(|i| i as f64 * 0.25).collect();
        assert_eq!(
            delay_from_dims(&full, full_values.clone(), 3, 2).expect("full"),
            full_values
        );
        // A 1-D [M] with R = 2 has no defined broadcast and is rejected.
        assert!(delay_from_dims(&column, vec![0.0; 3], 3, 2).is_err());
    }

    /// A filtered chunk whose pipeline yields fewer bytes than the chunk shape
    /// is a malformed file: it must be reported, not indexed past the end of
    /// the buffer (which panicked in `place_chunk`). Shuffle preserves length,
    /// so a 16-byte payload for a 192-byte chunk reaches the check.
    /// `ABRAS_SABOTAGE_SOFA_CHUNK_SHORT_ACCEPT=1` skips the check and restores
    /// the panic, so this test goes red.
    #[test]
    fn short_filtered_chunk_is_rejected_not_indexed_past_the_end() {
        let short = vec![0u8; 16];
        let (bytes, _) = synthetic_chunked_file(&[3, 2, 4], &[3, 2, 4, 8], &[(2, vec![8])], &short);
        let h5 = Hdf5::open(&bytes).expect("open synthetic file");
        let addr = h5.object("D").expect("links").expect("D");
        let err = h5
            .dataset_raw(&h5.dataset_meta(addr).expect("metadata"))
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("yields 16 byte(s)"), "{msg}");
        assert!(msg.contains("expected 192"), "{msg}");
    }

    /// An unsupported filter must be rejected with its id in the message before
    /// any chunk is decoded.
    #[test]
    fn unsupported_chunk_filter_id_is_named_in_the_error() {
        let values: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let raw = f64_bytes(&values);
        let (bytes, _) = synthetic_chunked_file(
            &[3, 2, 4],
            &[3, 2, 4, 8],
            &[(2, vec![8]), (3, Vec::new())],
            &raw,
        );
        let h5 = Hdf5::open(&bytes).expect("open synthetic file");
        let addr = h5.object("D").expect("links").expect("D");
        let err = h5
            .dataset_raw(&h5.dataset_meta(addr).expect("metadata"))
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("filter id 3"), "{msg}");
        assert!(msg.contains("not supported"), "{msg}");
    }

    /// Deflate client data must hold exactly one compression level in 0..=9.
    /// Empty, multi-valued, and out-of-range client data must be rejected with
    /// the deflate filter named before any chunk is decoded.
    #[test]
    fn invalid_deflate_client_data_is_rejected_with_the_filter_named() {
        let values: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let raw = f64_bytes(&values);
        let bad_client_data: [Vec<u32>; 3] = [Vec::new(), vec![10], vec![6, 6]];
        for bad in bad_client_data {
            let (bytes, _) = synthetic_chunked_file(
                &[3, 2, 4],
                &[3, 2, 4, 8],
                &[(2, vec![8]), (1, bad.clone())],
                &raw,
            );
            let h5 = Hdf5::open(&bytes).expect("open synthetic file");
            let addr = h5.object("D").expect("links").expect("D");
            let err = h5
                .dataset_raw(&h5.dataset_meta(addr).expect("metadata"))
                .unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("deflate"), "client data {bad:?}: {msg}");
            assert!(
                msg.contains("invalid client data"),
                "client data {bad:?}: {msg}"
            );
        }
    }

    /// Shuffle client data must hold exactly one datum equal to the datatype
    /// element size. An empty or mismatched datum must be rejected with the
    /// shuffle filter named before any chunk is decoded.
    #[test]
    fn shuffle_client_data_mismatch_is_rejected_with_the_filter_named() {
        let values: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let raw = f64_bytes(&values);
        let bad_client_data: [Vec<u32>; 2] = [vec![4], Vec::new()];
        for bad in bad_client_data {
            let (bytes, _) =
                synthetic_chunked_file(&[3, 2, 4], &[3, 2, 4, 8], &[(2, bad.clone())], &raw);
            let h5 = Hdf5::open(&bytes).expect("open synthetic file");
            let addr = h5.object("D").expect("links").expect("D");
            let err = h5
                .dataset_raw(&h5.dataset_meta(addr).expect("metadata"))
                .unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("shuffle"), "client data {bad:?}: {msg}");
            assert!(
                msg.contains("disagrees with datatype size"),
                "client data {bad:?}: {msg}"
            );
        }
    }

    /// The ITD customization splits the scaled ITD symmetrically around a common
    /// causal pre-delay: `delay_left - delay_right = ratio * itd` exactly and the
    /// leading ear keeps at least 8 samples of headroom.
    #[test]
    fn symmetric_itd_delays_split_the_scaled_itd_and_keep_headroom() {
        for itd in [-80.0, -33.0, -0.4, 0.0, 0.4, 33.0, 80.0] {
            for ratio in [ITD_SCALE_RATIO_MIN, 1.2, ITD_SCALE_RATIO_MAX] {
                let (t0, delay_left, delay_right) = symmetric_itd_delays(itd, ratio);
                let scaled = ratio * itd;
                let half = 0.5 * scaled.abs();
                assert!(
                    (delay_left - delay_right - scaled).abs() < 1e-12,
                    "itd {itd} ratio {ratio}: delay difference {} != {scaled}",
                    delay_left - delay_right
                );
                assert!(t0 >= 32.0 - 1e-12, "t0 {t0} below the 32-sample floor");
                assert!(
                    t0 >= half + 8.0 - 1e-12,
                    "itd {itd} ratio {ratio}: t0 {t0} < half+8 = {}",
                    half + 8.0
                );
                assert!(
                    delay_left.min(delay_right) >= 8.0 - 1e-12,
                    "itd {itd} ratio {ratio}: leading-ear delay {} < 8",
                    delay_left.min(delay_right)
                );
            }
        }
    }

    /// `scale_hrir_itd` must pre-delay BOTH ears: the leading ear's burst no
    /// longer starts at sample 0 but inside the window opened by `t0`.
    #[test]
    fn scale_hrir_itd_pre_delays_both_ears() {
        let n = 128usize;
        let burst = |delay: usize| {
            let mut ear = vec![0.0_f64; n];
            for i in 0..48.min(n - delay) {
                let t = i as f64;
                ear[delay + i] = (-0.5 * ((t - 20.0) / 4.0).powi(2)).exp()
                    * (std::f64::consts::TAU * 1_000.0 * t / 48_000.0).sin();
            }
            ear
        };
        let left = burst(33);
        let right = burst(0);
        let ratio = 1.2;
        let (out_left, out_right) = scale_hrir_itd(&left, &right, 48_000.0, ratio).expect("scale");
        let itd = crate::localization::estimate_itd_seconds(&out_left, &out_right, 48_000.0)
            .expect("ITD")
            * 48_000.0;
        assert!(
            (itd - ratio * 33.0).abs() <= 1.0,
            "scaled ITD {itd} samples, expected {}",
            ratio * 33.0
        );

        let peak = |ir: &[f64]| {
            ir.iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(index, value)| (index, value.abs()))
                .expect("non-empty IR")
        };
        let (_, delay_left, delay_right) = symmetric_itd_delays(33.0, ratio);
        let (right_peak, right_peak_abs) = peak(&out_right);
        assert!(
            right_peak as f64 >= delay_right - 1.0 && right_peak as f64 <= delay_right + 48.0,
            "leading-ear peak {right_peak} outside the pre-delay window at {delay_right:.2}"
        );
        assert!(
            out_right[0].abs() < 0.25 * right_peak_abs,
            "leading ear is still pinned to sample 0: {} vs peak {right_peak_abs}",
            out_right[0].abs()
        );
        let (left_peak, _) = peak(&out_left);
        assert!(
            left_peak as f64 >= delay_left - 1.0 && left_peak as f64 <= delay_left + 48.0,
            "lagging-ear peak {left_peak} outside the pre-delay window at {delay_left:.2}"
        );
    }

    // ------------------------------------------------------------------
    // DTF / KB5000 bridge
    // ------------------------------------------------------------------

    /// Impulse-based SOFA set: measurement `m` carries `gains[m]` at sample 0
    /// on every receiver, so every FFT bin has magnitude `gains[m]` exactly and
    /// all diffuse-field arithmetic below is closed-form.
    fn impulse_sofa(
        directions: &[[f64; 3]],
        gains: &[f64],
        receivers: usize,
        n: usize,
    ) -> SimpleFreeFieldHrir {
        let m = directions.len();
        assert_eq!(m, gains.len());
        let mut ir = vec![0.0_f64; m * receivers * n];
        for (mi, &g) in gains.iter().enumerate() {
            for ri in 0..receivers {
                ir[(mi * receivers + ri) * n] = g;
            }
        }
        SimpleFreeFieldHrir {
            metadata: SofaMetadata::default(),
            m,
            r: receivers,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples: vec![0.0; m * receivers],
            source_position: directions.to_vec(),
            receiver_position: vec![[0.0, 0.0, 0.0]; receivers],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        }
    }

    /// Synthetic HRIR set whose diffuse field carries a concha-like bump in the
    /// 3-5 kHz band: a unit impulse at the centre tap plus a Hann-windowed tone
    /// at bin 43 (4031.25 Hz at 48 kHz / 512 taps) in phase with it. The window
    /// is the periodic Hann, so its transform is exactly zero outside bins
    /// 42-44 and the peak is exactly +10 dB; every other bin stays at the 0 dB
    /// impulse baseline, which makes the KB5000 target equal to the set's own
    /// diffuse field a 0 dB request at every evaluated bin.
    fn concha_peak_sofa(directions: &[[f64; 3]], n: usize) -> SimpleFreeFieldHrir {
        let fs = 48_000.0;
        let m = directions.len();
        let mut sofa = impulse_sofa(directions, &vec![1.0; m], 1, n);
        sofa.ir.fill(0.0);
        let d = n / 2;
        let n_fft = dtf_fft_len(n);
        let f0 = 43.0 * fs / n_fft as f64;
        let window: Vec<f64> = (0..n)
            .map(|i| 0.5 * (1.0 + (std::f64::consts::PI * (i as f64 - d as f64) / d as f64).cos()))
            .collect();
        let window_sum: f64 = window.iter().sum();
        // 1 + amp * (window_sum / 2) = 10^(10/20): a +10 dB concha peak on the
        // flat impulse baseline.
        let amp = (10.0_f64.powf(10.0 / 20.0) - 1.0) / (0.5 * window_sum);
        for mi in 0..m {
            let base = mi * n;
            sofa.ir[base + d] = 1.0;
            for (i, w) in window.iter().enumerate() {
                let x = i as f64 - d as f64;
                sofa.ir[base + i] += amp * w * (2.0 * std::f64::consts::PI * f0 * x / fs).cos();
            }
        }
        sofa
    }

    #[test]
    fn diffuse_field_weights_directions_by_cos_elevation() {
        // 1.0 at el = 0 and 5.0 at el = 60: weighted mean square =
        // (1*1 + cos60*25)/(1 + cos60) = 9, so DF = 3 (+9.5424 dB).
        let sofa = impulse_sofa(&[[0.0, 0.0, 1.0], [0.0, 60.0, 1.0]], &[1.0, 5.0], 1, 16);
        let df = diffuse_field_umin_db(&sofa).unwrap();
        let want = 20.0 * 3.0_f64.log10();
        assert_eq!(df.f_hz.len(), 9, "FFT length 16 -> 9 bins");
        assert_eq!(df.df_db.len(), 1);
        for &db in &df.df_db[0] {
            assert!((db - want).abs() < 1e-9, "DF {db} != {want}");
        }
        // Uniform area weights would give sqrt(13) (+11.139 dB): the sabotage
        // `ABRAS_SABOTAGE_DTF_NO_COS_WEIGHT` must turn this assertion red.
        let unweighted = 20.0 * 13.0_f64.sqrt().log10();
        assert!((unweighted - want).abs() > 1.0);
    }

    #[test]
    fn diffuse_field_rejects_a_set_with_no_positive_weight() {
        let sofa = impulse_sofa(&[[0.0, 120.0, 1.0]], &[1.0], 1, 16);
        let err = diffuse_field_umin_db(&sofa).unwrap_err().to_string();
        assert!(err.contains("positive cos"), "{err}");
    }

    #[test]
    fn diffuse_field_ignores_zero_energy_directions() {
        // Two directions at the same elevation; the second is a dead (all-zero)
        // measurement. Counting its solid angle in the denominator would put
        // DF at 10 log10(0.5) = -3.0103 dB; the live direction's field is 0 dB.
        let sofa = impulse_sofa(&[[0.0, 0.0, 1.0], [90.0, 0.0, 1.0]], &[1.0, 0.0], 1, 16);
        let df = diffuse_field_umin_db(&sofa).unwrap();
        for (bin, &db) in df.df_db[0].iter().enumerate() {
            assert!(
                db.abs() < 1e-9,
                "bin {bin}: a zero-energy direction dragged DF to {db} dB"
            );
        }
        // SABOTAGE: ABRAS_SABOTAGE_DTF_COUNT_SILENT_DIRECTIONS=1 counts the dead
        // direction's weight, giving -3.0103 dB and turning this assertion red.
    }

    #[test]
    fn diffuse_field_floors_zero_energy_bins_at_the_relative_floor() {
        // Every direction stores the two-tap IR [1, -1]: the rfft has an exact
        // null at DC (bin 0) and |H| = 2 elsewhere. The old f64::MIN_POSITIVE
        // clamp reported the null at -3076.5 dB; the relative floor reports it
        // 120 dB below the loudest bin (-113.98 dB here).
        let directions = [[0.0, 0.0, 1.0], [90.0, 0.0, 1.0]];
        let m = directions.len();
        let mut sofa = impulse_sofa(&directions, &vec![1.0; m], 1, 2);
        for mi in 0..m {
            sofa.ir[mi * 2] = 1.0;
            sofa.ir[mi * 2 + 1] = -1.0;
        }
        let df = diffuse_field_umin_db(&sofa).unwrap();
        let null_db = df.df_db[0][0];
        let peak_db = df.df_db[0][1];
        assert!(
            (peak_db - 10.0 * 4.0_f64.log10()).abs() < 1e-9,
            "peak {peak_db}"
        );
        let want = peak_db - 120.0;
        assert!(
            (null_db - want).abs() < 1e-9,
            "null bin {null_db} dB, expected the {want} dB relative floor"
        );
        assert!(null_db.is_finite());
        // SABOTAGE: ABRAS_SABOTAGE_DTF_MIN_POSITIVE_FLOOR=1 restores
        // f64::MIN_POSITIVE and the null bin becomes -3076.53 dB.
    }

    #[test]
    fn diffuse_field_rejects_a_cartesian_origin_direction() {
        let mut sofa = impulse_sofa(&[[0.0, 0.0, 0.0]], &[1.0], 1, 16);
        sofa.position_metadata.source_type = "cartesian".to_string();
        let err = diffuse_field_umin_db(&sofa).unwrap_err().to_string();
        assert!(
            err.contains("origin") && err.contains("undefined"),
            "a cartesian origin must be refused, got: {err}"
        );
        // SABOTAGE: ABRAS_SABOTAGE_SOFA_ORIGIN_AS_FRONT=1 maps the origin to
        // elevation 0 and the read above succeeds (unwrap_err panics).
    }

    #[test]
    fn diffuse_field_honours_radian_elevation_units() {
        let degrees = impulse_sofa(&[[0.0, 0.0, 1.0], [0.0, 60.0, 1.0]], &[1.0, 5.0], 1, 16);
        let mut radians = degrees.clone();
        radians.position_metadata.source_units = "degree, radian, metre".to_string();
        radians.source_position[1][1] = 60.0_f64.to_radians();
        let df_deg = diffuse_field_umin_db(&degrees).unwrap();
        let df_rad = diffuse_field_umin_db(&radians).unwrap();
        assert_eq!(df_deg.f_hz, df_rad.f_hz);
        for (a, b) in df_deg.df_db[0].iter().zip(&df_rad.df_db[0]) {
            assert!(
                (a - b).abs() < 1.0e-12,
                "the radian elevation gives {b} dB where the degree equivalent gives {a} dB"
            );
        }
        // The same value read as radians must not be reinterpreted: 60 deg of
        // weighting (cos 60 = 0.5) is not 60 rad (cos 60 rad ~ -0.952).
        let uniform = 20.0 * 13.0_f64.sqrt().log10();
        assert!((df_rad.df_db[0][0] - uniform).abs() > 1.0);
        let mut bad = degrees;
        bad.position_metadata.source_units = "degree, gon, metre".to_string();
        let err = diffuse_field_umin_db(&bad).unwrap_err().to_string();
        assert!(
            err.contains("expected \"degree\" or \"radian\""),
            "unknown angular units must be rejected, got: {err}"
        );
    }

    #[test]
    fn one_knot_sigma_r_curve_is_a_constant() {
        let cfg = Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]);
        let grid = [100.0, 1_000.0, 10_000.0];
        let mut one = cfg.clone();
        one.sigma_r_db = Some(vec![(1_000.0, 2.5)]);
        let curve = sigma_r_curve(&one, &grid);
        assert_eq!(
            curve,
            vec![2.5; grid.len()],
            "one knot is a flat 2.5 dB curve, not the 0.6 dB single-measurement fallback"
        );
        let mut two = cfg.clone();
        two.sigma_r_db = Some(vec![(100.0, 1.0), (10_000.0, 3.0)]);
        let curve = sigma_r_curve(&two, &grid);
        assert!((curve[0] - 1.0).abs() < 1.0e-12);
        assert!((curve[2] - 3.0).abs() < 1.0e-12);
        let unset = sigma_r_curve(&cfg, &grid);
        assert_eq!(unset, vec![0.6; grid.len()]);
    }

    #[test]
    fn kb5000_bridge_clamps_the_ratio_to_three_point_five_db() {
        // DF = 0 dB; a target 10 dB lower requests a +10 dB lift, which the
        // regularizer clamps to +3.5 dB.
        let sofa = impulse_sofa(&[[0.0, 0.0, 1.0]], &[1.0], 1, 16);
        let kb = [(20.0, -10.0), (20_000.0, -10.0)];
        let out = normalize_sofa_to_kb5000_bridge(&sofa, &kb).unwrap();
        let want = 10.0_f64.powf(3.5 / 20.0);
        assert!((out.ir[0] - want).abs() < 1e-9, "{} != {want}", out.ir[0]);
        assert!(out.ir[1..].iter().all(|x| x.abs() < 1e-12));
        // Without the clamp the impulse would be 10^(10/20) = 3.162.
        assert!((out.ir[0] - 10.0_f64.powf(10.0 / 20.0)).abs() > 1.0);
        assert_eq!(out.delay_samples, sofa.delay_samples);
    }

    #[test]
    fn kb5000_bridge_divides_out_the_diffuse_field() {
        // Gain 2 => DF = +6.0206 dB, and H/DF = 1 at every bin. A target
        // 2.5 dB above DF keeps the ratio at -2.5 dB (inside the clamp), so
        // the output impulse is exactly the bridge gain 10^(-2.5/20), with the
        // measured +6 dB removed.
        let gain = 2.0;
        let sofa = impulse_sofa(&[[0.0, 0.0, 1.0]], &[gain], 1, 16);
        let df_db = 20.0 * gain.log10();
        let kb = [(20.0, df_db + 2.5), (20_000.0, df_db + 2.5)];
        let out = normalize_sofa_to_kb5000_bridge(&sofa, &kb).unwrap();
        let bridge = 10.0_f64.powf(-2.5 / 20.0);
        assert!(
            (out.ir[0] - bridge).abs() < 1e-9,
            "{} != {bridge}",
            out.ir[0]
        );
        // Skipping the division (`ABRAS_SABOTAGE_DTF_SKIP_DF_DIVISION`) keeps
        // the +6 dB measurement gain, so the impulse doubles.
        assert!((out.ir[0] - gain * bridge).abs() > 0.3);
    }

    #[test]
    fn kb5000_bridge_is_the_identity_on_the_downstream_chain() {
        // abras emits DTF_u * Reg(DF_u/DF_KB); a downstream EQ multiplies by
        // DF_KB; with the ratio inside the clamp the product is the raw HRIR
        // (the pinna does not double).
        let gain = 2.0;
        let sofa = impulse_sofa(&[[0.0, 0.0, 1.0]], &[gain], 1, 16);
        let df_db = 20.0 * gain.log10();
        let kb_db = df_db + 1.5; // ratio -1.5 dB, inside +/-3.5 dB
        let kb = [(20.0, kb_db), (20_000.0, kb_db)];
        let bridged = normalize_sofa_to_kb5000_bridge(&sofa, &kb).unwrap();
        let downstream = 10.0_f64.powf(kb_db / 20.0);
        assert!((bridged.ir[0] * downstream - gain).abs() < 1e-9);
    }

    /// The H2 audit's finding 3: the bridge must not double the pinna. The
    /// synthetic set's own diffuse field carries the concha peak, so a KB5000
    /// target equal to that field asks the regularizer for 0 dB everywhere; the
    /// bridged set multiplied by DF_KB then reproduces the raw HRIR within
    /// 0.1 dB across 3-5 kHz, while the naive `raw * DF_KB` path applies the
    /// pinna twice and exceeds raw by exactly the modeled diffuse-field gain at
    /// every bin.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_DTF_SKIP_DF_DIVISION=1` restores the doubling
    /// (the bridge keeps the measured DF instead of dividing it out), so the
    /// per-bin cancellation assertion goes red by the concha-peak level.
    #[test]
    fn kb5000_bridge_removes_the_pinna_doubling_band_energy() {
        let directions = [[0.0, 0.0, 1.0], [60.0, 0.0, 1.0], [-60.0, 0.0, 1.0]];
        let n = 512;
        let sofa = concha_peak_sofa(&directions, n);
        let df = diffuse_field_umin_db(&sofa).expect("diffuse field");
        let n_fft = dtf_fft_len(n);
        let band: Vec<usize> = df
            .f_hz
            .iter()
            .enumerate()
            .filter(|(_, f)| (3_000.0..=5_000.0).contains(*f))
            .map(|(k, _)| k)
            .collect();
        assert_eq!(band.len(), 22, "3-5 kHz holds 22 bins at 93.75 Hz spacing");

        let band_peak = band
            .iter()
            .map(|&k| df.df_db[0][k])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (band_peak - 10.0).abs() < 1e-6,
            "the synthetic concha peak is {band_peak} dB, not +10 dB"
        );

        // The target is the set's own diffuse field (the subject's pinna is the
        // KB5000 pinna): knots at every positive DF bin reproduce it exactly.
        let kb: Vec<(f64, f64)> = df
            .f_hz
            .iter()
            .zip(&df.df_db[0])
            .skip(1)
            .map(|(&f, &db)| (f, db))
            .collect();
        let (bridged, report) =
            normalize_sofa_to_kb5000_bridge_with_report(&sofa, &kb).expect("bridge");
        assert_eq!(report.clamped_entries, 0, "a 0 dB request must not clamp");
        assert!(
            report.max_abs_requested_db < 1e-9,
            "the set's own field requests {} dB",
            report.max_abs_requested_db
        );

        let response = |set: &SimpleFreeFieldHrir, m: usize| -> Vec<Complex> {
            let mut padded = vec![0.0_f64; n_fft];
            padded[..set.n].copy_from_slice(set.response(m, 0).expect("response"));
            crate::fft::rfft(&padded)
        };
        let mut worst_cancel = 0.0_f64;
        let mut max_excess = f64::NEG_INFINITY;
        let mut worst_model = 0.0_f64;
        for m in 0..sofa.m {
            let raw = response(&sofa, m);
            let out = response(&bridged, m);
            for &k in &band {
                let pinna = 10.0_f64.powf(df.df_db[0][k] / 20.0);
                let raw_db = 20.0 * raw[k].norm().log10();
                let cancelled_db = 20.0 * out[k].scale(pinna).norm().log10();
                worst_cancel = worst_cancel.max((cancelled_db - raw_db).abs());
                let doubled_db = 20.0 * raw[k].scale(pinna).norm().log10();
                let excess = doubled_db - raw_db;
                worst_model = worst_model.max((excess - df.df_db[0][k]).abs());
                max_excess = max_excess.max(excess);
            }
        }
        assert!(
            worst_cancel < 0.1,
            "bridged x DF_KB drifted {worst_cancel} dB from raw in 3-5 kHz"
        );
        assert!(
            max_excess > 6.0,
            "raw x DF_KB must double the concha peak; max excess {max_excess} dB"
        );
        assert!(
            worst_model < 1e-9,
            "the double-pinna excess must equal the modeled gain; worst {worst_model} dB"
        );
    }

    #[test]
    fn kb5000_bridge_validates_its_target_curve() {
        let sofa = impulse_sofa(&[[0.0, 0.0, 1.0]], &[1.0], 1, 16);
        assert!(normalize_sofa_to_kb5000_bridge(&sofa, &[]).is_err());
        assert!(
            normalize_sofa_to_kb5000_bridge(&sofa, &[(100.0, 0.0), (100.0, 1.0)]).is_err(),
            "repeated frequency"
        );
        assert!(
            normalize_sofa_to_kb5000_bridge(&sofa, &[(100.0, 0.0), (50.0, 1.0)]).is_err(),
            "descending frequency"
        );
        assert!(normalize_sofa_to_kb5000_bridge(&sofa, &[(0.0, 0.0)]).is_err());
        // A single knot is a constant target.
        let out = normalize_sofa_to_kb5000_bridge(&sofa, &[(1000.0, 0.0)]).unwrap();
        assert!((out.ir[0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn kb5000_bridge_report_counts_the_clamped_entries() {
        // DF = 0 dB; a target 10 dB lower asks for a +10 dB bridge, so every
        // finite entry is clamped to +3.5 dB.
        let sofa = impulse_sofa(&[[0.0, 0.0, 1.0]], &[1.0], 1, 16);
        let kb = [(20.0, -10.0), (20_000.0, -10.0)];
        let (out, report) =
            normalize_sofa_to_kb5000_bridge_with_report(&sofa, &kb).expect("bridge");
        assert_eq!(report.bins, 9, "n_fft 16 -> 9 rfft bins");
        assert_eq!(report.receivers, 1);
        assert!(report.clamped_entries > 0, "the +10 dB request must clamp");
        assert!((report.max_abs_requested_db - 10.0).abs() < 1e-9);
        // SABOTAGE: ABRAS_SABOTAGE_DTF_NO_CLAMP=1 removes the regularizer's
        // clamp, so the applied maximum becomes 10 dB and this goes red.
        assert!(
            report.max_abs_applied_db <= KB5000_BRIDGE_CLAMP_DB + 1e-9,
            "applied {} dB exceeds the clamp",
            report.max_abs_applied_db
        );
        assert!((report.max_abs_applied_db - KB5000_BRIDGE_CLAMP_DB).abs() < 1e-9);
        let want = 10.0_f64.powf(KB5000_BRIDGE_CLAMP_DB / 20.0);
        assert!((out.ir[0] - want).abs() < 1e-9);
    }

    /// A receiver with no energy in any direction must stay silent: its diffuse
    /// field is `-inf`, so the bridge's `df_lin > 0` guard fires instead of
    /// dividing by the old `f64::MIN_POSITIVE` floor. That guard was dead code
    /// before the floor fix, and the old path reported a 3076 dB "requested"
    /// correction that the clamp then hid.
    #[test]
    fn kb5000_bridge_keeps_a_silent_receiver_silent() {
        let mut sofa = impulse_sofa(&[[0.0, 0.0, 1.0]], &[1.0], 2, 16);
        let n = sofa.n;
        for sample in &mut sofa.ir[n..2 * n] {
            *sample = 0.0;
        }
        let df = diffuse_field_umin_db(&sofa).unwrap();
        assert!(
            df.df_db[0].iter().all(|db| db.is_finite()),
            "the live receiver must keep a finite diffuse field"
        );
        assert!(
            df.df_db[1]
                .iter()
                .all(|db| db.is_infinite() && db.is_sign_negative()),
            "the silent receiver must have -inf DF, got {:?}",
            df.df_db[1]
        );

        let kb = [(20.0, 0.0), (20_000.0, 0.0)];
        let (out, report) =
            normalize_sofa_to_kb5000_bridge_with_report(&sofa, &kb).expect("bridge");
        assert!(
            out.ir[sofa.n..2 * sofa.n].iter().all(|&v| v == 0.0),
            "the silent receiver must stay exactly silent"
        );
        assert!((out.ir[0] - 1.0).abs() < 1e-9, "live impulse {}", out.ir[0]);
        assert_eq!(
            report.clamped_entries, 0,
            "a silent receiver must not be counted as a clamped correction"
        );
        assert!(
            report.max_abs_requested_db <= KB5000_BRIDGE_CLAMP_DB + 1e-9,
            "silent receiver polluted the report with {} dB",
            report.max_abs_requested_db
        );
        // SABOTAGE: ABRAS_SABOTAGE_DTF_MIN_POSITIVE_FLOOR=1 makes the silent
        // receiver finite at -3076.5 dB, so the -inf assertion, the clamped
        // count and the requested-max assertion all go red.
    }

    #[test]
    fn kb5000_bridge_report_is_quiet_inside_the_clamp() {
        let gain = 2.0;
        let sofa = impulse_sofa(&[[0.0, 0.0, 1.0]], &[gain], 1, 16);
        let df_db = 20.0 * gain.log10();
        let kb = [(20.0, df_db + 1.5), (20_000.0, df_db + 1.5)];
        let (_, report) = normalize_sofa_to_kb5000_bridge_with_report(&sofa, &kb).expect("bridge");
        assert_eq!(report.clamped_entries, 0);
        assert!((report.max_abs_requested_db - 1.5).abs() < 1e-9);
        assert!((report.max_abs_applied_db - 1.5).abs() < 1e-9);
    }

    // ------------------------------------------------------------------
    // Regime 2 bake
    // ------------------------------------------------------------------

    /// A measured HRIR set whose every direction has the same response: a
    /// one-pole low-pass `h[n] = 0.9^n`, a smooth ~25 dB downward tilt from DC
    /// to Nyquist, shifted per direction and receiver by the given non-negative
    /// sample delays. Built without the minimum-phase synthesizer so the
    /// fixture itself is unchanged by `ABRAS_SABOTAGE_MINPHASE_ZERO_PHASE`.
    fn shelf_sofa(directions: &[[f64; 3]], delays: &[[usize; 2]], n: usize) -> SimpleFreeFieldHrir {
        let mut hrir = [0.0_f64; 512];
        let mut p = 1.0_f64;
        for x in &mut hrir {
            *x = p;
            p *= 0.9;
        }
        let m = directions.len();
        let r = 2;
        let mut ir = vec![0.0_f64; m * r * n];
        for (mi, d) in delays.iter().enumerate() {
            for (ri, &delay) in d.iter().enumerate() {
                let start = (mi * r + ri) * n + delay;
                assert!(start + hrir.len() <= (mi * r + ri + 1) * n);
                ir[start..start + hrir.len()].copy_from_slice(&hrir);
            }
        }
        SimpleFreeFieldHrir {
            metadata: SofaMetadata::default(),
            m,
            r,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples: vec![0.0; m * r],
            source_position: directions.to_vec(),
            receiver_position: vec![[0.0, 0.0, 0.0]; r],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        }
    }

    fn regime2_small_ir(n_fft: usize) -> Regime2IrConfig {
        Regime2IrConfig {
            n_fft,
            n_taps: n_fft,
            n_tail: 0,
            headroom_db: 0.0,
            kaiser_beta: 8.6,
        }
    }

    /// RMS diffuse-field deviation from `target` on a 24-bins/octave grid over
    /// 100 Hz .. 10 kHz. The FFT bins are linear in frequency, so an RMS over
    /// them would weight the top octave by ~100:1; audio error is per-octave.
    fn df_rms_db(df: &DiffuseFieldUmin, target: impl Fn(f64) -> f64) -> f64 {
        let mut acc = 0.0;
        let mut count = 0usize;
        for r in 0..df.df_db.len() {
            let curve = crate::pchip::Pchip::new(&df.f_hz[1..], &df.df_db[r][1..]);
            for k in 0.. {
                let f = 100.0 * 2.0_f64.powf(k as f64 / 24.0);
                if f > 10_000.0 {
                    break;
                }
                let e = curve.eval(f) - target(f);
                acc += e * e;
                count += 1;
            }
        }
        assert!(count > 0);
        (acc / count as f64).sqrt()
    }

    fn argmax_abs(ir: &[f64]) -> usize {
        ir.iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(index, _)| index)
            .expect("non-empty IR")
    }

    #[test]
    fn regime2_target_composes_the_fec_prior() {
        use crate::hptf::fec::Iem711Params;
        let base = [(20.0, -2.0), (20_000.0, -2.0)];
        let at = |fec: FecPrior, f: f64| regime2_target_db(&base, fec, 48_000.0, f).unwrap();
        assert!((at(FecPrior::OpenBack, 7_000.0) + 2.0).abs() < 1e-12);
        // Closed-back adds its +1.50 dB coupling peak at 7 kHz to the base.
        assert!((at(FecPrior::ClosedBack, 7_000.0) - (-0.5)).abs() < 1e-9);
        assert!((at(FecPrior::ClosedBack, 1_000.0) + 2.0).abs() < 1e-12);
        // IEM: the 711 curve is the target; the notch only feeds sigma_fec.
        let iem = FecPrior::Iem711(Iem711Params::default());
        assert!((at(iem, 8_200.0) + 2.0).abs() < 1e-12);
        assert!(regime2_target_db(&[], FecPrior::OpenBack, 48_000.0, 100.0).is_err());
        assert!(regime2_target_db(&base, FecPrior::OpenBack, 48_000.0, 0.0).is_err());
    }

    #[test]
    fn regime2_bake_flattens_the_diffuse_field_toward_the_target() {
        let directions: Vec<[f64; 3]> = [-180.0_f64, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0]
            .iter()
            .map(|az| {
                let a = az.to_radians();
                [a.cos(), a.sin(), 0.0]
            })
            .collect();
        let delays = vec![[0usize, 0usize]; directions.len()];
        let set = shelf_sofa(&directions, &delays, 640);
        let before = diffuse_field_umin_db(&set).unwrap();
        let mut cfg =
            Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]).with_fec(FecPrior::OpenBack);
        cfg.f_max_hz = 16_000.0;
        cfg.bins_per_octave = 24;
        cfg.ir = regime2_small_ir(1024);
        let (out, report) = bake_regime2_headphone_correction(&set, &cfg).unwrap();
        assert!(report.enabled, "bake must report itself on");
        assert!(
            report.knee_db >= 3.0 - 1e-12,
            "auto knee {} below the 3 dB floor",
            report.knee_db
        );
        assert!(!report.correction_ir.is_empty());
        let after = diffuse_field_umin_db(&out).unwrap();
        let err_before = df_rms_db(&before, |_| 0.0);
        // The written set carries the preamp scalar (folded in exactly once by
        // the baker), so the flattened curve sits at `report.preamp_db`, not
        // at 0 dB. Comparing against the report value keeps this a shape
        // measurement rather than a level measurement.
        let err_after = df_rms_db(&after, |_| report.preamp_db);
        assert!(
            err_before > 2.0,
            "the synthetic shelf is not 6 dB deep: {err_before} dB"
        );
        assert!(
            err_after < 0.5 * err_before,
            "bake left {err_after} dB of the {err_before} dB shelf"
        );
        eprintln!("regime2 synthetic: DF RMS {err_before:.3} -> {err_after:.3} dB");
        // Skipping the bake (ABRAS_SABOTAGE_REGIME2_SKIP_BAKE) leaves
        // err_after == err_before, so this assertion goes red.
    }

    #[test]
    fn fec_uncertainty_gates_the_sigma_term() {
        let directions: Vec<[f64; 3]> = [-180.0_f64, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0]
            .iter()
            .map(|az| {
                let a = az.to_radians();
                [a.cos(), a.sin(), 0.0]
            })
            .collect();
        let delays = vec![[0usize, 0usize]; directions.len()];
        let set = shelf_sofa(&directions, &delays, 640);
        // A rising target asks for a real correction in the band where
        // sigma_fec is non-zero (2-16 kHz), so the gate has something to act on.
        let mut on =
            Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 6.0)]).with_fec(FecPrior::ClosedBack);
        on.f_max_hz = 16_000.0;
        on.bins_per_octave = 24;
        on.ir = regime2_small_ir(1024);
        let mut off = on.clone();
        off.fec_uncertainty = false;
        // ClosedBack sigma_fec peaks at 1.5 dB at 7 kHz; with the default
        // sigma_r (0.6 dB) and sigma_rig (0.5 dB) the total sigma is 1.691 dB
        // gated on and 0.781 dB gated off, a 0.910 dB difference and a 4.7x
        // data-weight change.
        assert!(on.fec_uncertainty && !off.fec_uncertainty);
        assert!((on.fec.uncertainty_sigma_db(7_000.0) - 1.5).abs() < 1e-12);
        let sig_on = (0.6_f64.powi(2) + 0.5_f64.powi(2) + 1.5_f64.powi(2)).sqrt();
        let sig_off = (0.6_f64.powi(2) + 0.5_f64.powi(2)).sqrt();
        let (_, on_report) = bake_regime2_headphone_correction(&set, &on).unwrap();
        let (_, off_report) = bake_regime2_headphone_correction(&set, &off).unwrap();
        let mut worst = 0.0_f64;
        let mut worst_f = 0.0_f64;
        let mut at_7k = 0.0_f64;
        for (&f, (&a, &b)) in on_report.f_hz.iter().zip(
            on_report
                .correction_db
                .iter()
                .zip(&off_report.correction_db),
        ) {
            let d = (a - b).abs();
            if d > worst {
                worst = d;
                worst_f = f;
            }
            if (f - 7_000.0).abs() <= 0.02 * 7_000.0 {
                at_7k = d;
            }
        }
        println!(
            "fec sigma: on {sig_on:.3} dB, off {sig_off:.3} dB (diff {:.3}); \
             correction differs by {worst:.3} dB at {worst_f:.0} Hz ({at_7k:.3} dB near 7 kHz)",
            sig_on - sig_off
        );
        assert!(
            sig_on - sig_off > 0.5,
            "the two policies must differ in sigma contribution: {sig_on:.3} vs {sig_off:.3} dB"
        );
        assert!(
            worst > 0.1,
            "fec_uncertainty must change the baked correction; largest difference {worst:.4} dB"
        );
        // `ABRAS_SABOTAGE_SOFA_FEC_SIGMA_UNGATED` makes the off config include
        // sigma anyway, so the correction difference collapses to zero and
        // this assertion goes red.
    }

    #[test]
    fn regime2_bake_preserves_itd_and_keeps_the_correction_minimum_phase() {
        let azimuths: [f64; 5] = [-90.0, -45.0, 0.0, 45.0, 90.0];
        let mut directions = Vec::new();
        let mut delays = Vec::new();
        for &az in &azimuths {
            let a = az.to_radians();
            directions.push([a.cos(), a.sin(), 0.0]);
            let d = (24.0 * a.sin()).round() as i64;
            delays.push([(-d).max(0) as usize, d.max(0) as usize]);
        }
        let set = shelf_sofa(&directions, &delays, 640);
        let mut cfg =
            Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]).with_fec(FecPrior::OpenBack);
        cfg.f_max_hz = 16_000.0;
        cfg.bins_per_octave = 12;
        cfg.ir = regime2_small_ir(512);
        let (out, report) = bake_regime2_headphone_correction(&set, &cfg).unwrap();
        assert!(report.enabled);
        for m in 0..directions.len() {
            let before_itd = argmax_abs(set.response(m, 1).unwrap()) as i64
                - argmax_abs(set.response(m, 0).unwrap()) as i64;
            let after_itd = argmax_abs(out.response(m, 1).unwrap()) as i64
                - argmax_abs(out.response(m, 0).unwrap()) as i64;
            assert_eq!(
                after_itd, before_itd,
                "direction {m} ITD moved from {before_itd} to {after_itd} samples"
            );
        }
        // The correction itself is minimum-phase: energy front-loaded, not
        // split symmetrically around n_fft/2. The zero-phase sabotage
        // (ABRAS_SABOTAGE_MINPHASE_ZERO_PHASE) turns this red.
        let corr = &report.correction_ir;
        let total: f64 = corr.iter().map(|x| x * x).sum();
        let late: f64 = corr[corr.len() / 2..].iter().map(|x| x * x).sum();
        assert!(total > 1e-6, "empty correction IR");
        assert!(late < 1e-4 * total, "late energy {late} of {total}");
        assert!(
            argmax_abs(corr) < 32,
            "correction peak at tap {}",
            argmax_abs(corr)
        );
    }

    #[test]
    fn regime2_bake_is_bit_identical_when_disabled() {
        let set = impulse_sofa(&[[0.0, 0.0, 1.0]], &[1.0], 2, 640);
        let mut cfg = Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]);
        cfg.enabled = false;
        let (out, report) = bake_regime2_headphone_correction(&set, &cfg).unwrap();
        assert!(!report.enabled);
        // Every H4a field reports its inert default on the knob-off path.
        assert_eq!(report.canal_gain_db.to_bits(), 0.0_f64.to_bits());
        assert_eq!(report.preamp_db.to_bits(), 0.0_f64.to_bits());
        assert_eq!(out.n, set.n);
        assert_eq!(out.m, set.m);
        assert_eq!(out.r, set.r);
        assert_eq!(out.delay_samples, set.delay_samples);
        assert_eq!(out.ir.len(), set.ir.len());
        for (i, (a, b)) in out.ir.iter().zip(&set.ir).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "sample {i} changed with the knob off"
            );
        }
    }

    /// Spec task 7 cost contract: the correction is baked once into the HRIR
    /// set at startup, so realtime pays zero samples of work, and the bake
    /// itself runs exactly one transform pair per (direction, receiver) with
    /// the correction FIR's spectrum hoisted out of the loop.
    ///
    /// `ABRAS_SABOTAGE_REGIME2_REDUNDANT_FFT=1` recomputes that spectrum per
    /// HRIR (identical audio); the count assertion turns red, proving the test
    /// discriminates on cost rather than on the output. The default
    /// [`Regime2IrConfig`] is used on purpose: the printed numbers are the
    /// real startup bake cost, not a test-sized proxy.
    #[test]
    fn regime2_bake_costs_one_convolution_per_hrir_and_keeps_the_realtime_interface() {
        let directions: Vec<[f64; 3]> = (0..64)
            .map(|i| {
                let az = std::f64::consts::TAU * i as f64 / 64.0;
                [az.cos(), az.sin(), 0.0]
            })
            .collect();
        let delays = vec![[0usize, 0usize]; directions.len()];
        let set = shelf_sofa(&directions, &delays, 640);
        let mut cfg = Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]);
        cfg.ir = Regime2IrConfig::default();

        let started = std::time::Instant::now();
        let (out, report) = bake_regime2_headphone_correction(&set, &cfg).unwrap();
        let bake_ms = started.elapsed().as_secs_f64() * 1e3;

        assert!(report.enabled, "bake must report itself on");
        let transforms = regime2_convolution_count();
        assert_eq!(
            transforms,
            set.m * set.r,
            "bake ran {transforms} forward transforms for {} HRIRs",
            set.m * set.r
        );
        // The bake rewrites the IR data only: the playback interface the
        // realtime renderer reads is unchanged, so no per-sample work is added
        // on the audio path.
        assert_eq!(out.m, set.m);
        assert_eq!(out.r, set.r);
        assert_eq!(
            out.sampling_rate_hz.to_bits(),
            set.sampling_rate_hz.to_bits()
        );
        assert_eq!(out.delay_samples, set.delay_samples);
        assert_eq!(out.n, set.n + cfg.ir.n_taps - 1, "tap growth");
        assert_eq!(out.ir.len(), out.m * out.r * out.n);
        assert_eq!(report.correction_ir.len(), cfg.ir.n_taps);
        println!(
            "regime2 cost: {} HRIRs -> {transforms} forward transforms, IR {} -> {} taps, bake {bake_ms:.1} ms",
            set.m * set.r,
            set.n,
            out.n
        );
    }

    /// H13/N5 wiring: `Regime2Config::target_policy` must apply
    /// [`compensated_target_knots`] to the caller's knots exactly where the
    /// explicit pre-compensation path does, so a policy bake is bit-identical
    /// to a bake whose knots were already compensated by the caller.
    ///
    /// The third bake proves the policy is live: without it the same knots fit
    /// a different correction. `ABRAS_SABOTAGE_ISO226_BYPASS=1` makes the
    /// policy branch fit the raw knots, collapsing it onto the no-policy bake
    /// and turning the equality red.
    #[test]
    fn iso226_policy_path_matches_explicitly_compensated_knots() {
        use crate::equal_loudness::{HptfTargetPolicy, TargetBasis, compensated_target_knots};

        let directions: Vec<[f64; 3]> = [-180.0_f64, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0]
            .iter()
            .map(|az| {
                let a = az.to_radians();
                [a.cos(), a.sin(), 0.0]
            })
            .collect();
        let delays = vec![[0usize, 0usize]; directions.len()];
        let set = shelf_sofa(&directions, &delays, 640);

        let base: Vec<(f64, f64)> = vec![(20.0, 0.0), (20_000.0, 0.0)];
        // 60 phon playback against an 83 phon master: the low-frequency
        // contours differ by several dB (12.1 dB at 20 Hz), well above the
        // fit's 1 dB resolution.
        let policy =
            HptfTargetPolicy::new(TargetBasis::FlatDiffuseField, 60.0, 83.0).expect("valid policy");
        let compensated = compensated_target_knots(&base, &policy).expect("valid knots");
        let low_gain = compensated[0].1 - base[0].1;
        assert!(
            low_gain.abs() > 3.0,
            "the fixture policy must move the 20 Hz target, got {low_gain:+.3} dB"
        );

        let configure =
            |target: Vec<(f64, f64)>, target_policy: Option<HptfTargetPolicy>| -> Regime2Config {
                let mut cfg = Regime2Config::new(target).with_fec(FecPrior::OpenBack);
                cfg.f_max_hz = 16_000.0;
                cfg.bins_per_octave = 24;
                cfg.ir = regime2_small_ir(1024);
                cfg.target_policy = target_policy;
                cfg
            };
        let (explicit_out, explicit_report) =
            bake_regime2_headphone_correction(&set, &configure(compensated, None))
                .expect("explicitly compensated bake");
        let (policy_out, policy_report) =
            bake_regime2_headphone_correction(&set, &configure(base.clone(), Some(policy)))
                .expect("policy bake");
        let (_, plain_report) =
            bake_regime2_headphone_correction(&set, &configure(base, None)).expect("raw bake");

        assert!(policy_report.enabled && explicit_report.enabled);
        // The policy path and the caller-pre-compensated path are the same
        // computation in the core, so they agree to the bit.
        for (i, (a, b)) in policy_report
            .correction_db
            .iter()
            .zip(&explicit_report.correction_db)
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "correction bin {i} ({} Hz) differs: policy {a} vs explicit {b}",
                policy_report.f_hz[i]
            );
        }
        for (i, (a, b)) in policy_report
            .correction_ir
            .iter()
            .zip(&explicit_report.correction_ir)
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "correction IR tap {i} differs: policy {a} vs explicit {b}"
            );
        }
        assert_eq!(
            policy_out
                .ir
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            explicit_out
                .ir
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "the policy bake must write the same SOFA as the explicit bake"
        );

        // The policy is not a no-op: the same knots without it fit a
        // different correction. (This is also what the sabotage switch leaves
        // in place of the compensated target.)
        let mut worst = 0.0_f64;
        let mut worst_f = 0.0_f64;
        for (&f, (&a, &b)) in policy_report.f_hz.iter().zip(
            policy_report
                .correction_db
                .iter()
                .zip(&plain_report.correction_db),
        ) {
            let d = (a - b).abs();
            if d > worst {
                worst = d;
                worst_f = f;
            }
        }
        eprintln!(
            "iso226 policy: 20 Hz target {low_gain:+.3} dB; correction differs by \
             {worst:.3} dB at {worst_f:.0} Hz"
        );
        assert!(
            worst > 0.5,
            "the ISO 226 policy must change the baked correction; largest difference \
             {worst:.6} dB"
        );
    }

    #[test]
    fn regime2_bake_validates_its_config() {
        let set = impulse_sofa(&[[0.0, 0.0, 1.0]], &[1.0], 2, 640);
        let mut ok =
            Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]).with_fec(FecPrior::OpenBack);
        ok.ir = regime2_small_ir(256);
        assert!(bake_regime2_headphone_correction(&set, &ok).is_ok());

        let mut bad = ok.clone();
        bad.base_target_df_db.clear();
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
        let mut bad = ok.clone();
        bad.base_target_df_db = vec![(1000.0, 0.0), (20.0, 0.0)];
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
        let mut bad = ok.clone();
        bad.sigma_r_db = Some(vec![(100.0, 0.5), (100.0, 0.6)]);
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
        let mut bad = ok.clone();
        bad.q_min_db = 3.0;
        bad.q_max_db = 3.0;
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
        let mut bad = ok.clone();
        bad.ir.n_fft = 255;
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
        let mut bad = ok.clone();
        bad.ir.n_taps = 0;
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
        let mut bad = ok.clone();
        bad.ir.n_fft = 256;
        bad.ir.n_taps = 512;
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
        let mut bad = ok.clone();
        bad.canal_gain_db = f64::NAN;
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
        let mut bad = ok.clone();
        bad.canal_gain_db = f64::INFINITY;
        assert!(bake_regime2_headphone_correction(&set, &bad).is_err());
    }

    /// FNV-1a over the little-endian bit patterns, so a single changed ULP in
    /// any sample changes the hash.
    fn fnv1a_f64_bits(values: &[f64]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    /// `shelf_sofa` with a +0.8 echo at tap 8 in every direction and receiver.
    /// The echo gives the diffuse-field response a half-octave ripple, so
    /// `Policy::auto` picks a knee of 6.826445376432601 dB, well above the
    /// 3.0 dB floor, and `Auto` and `On` are distinguishable.
    fn regime2_ripple_sofa() -> SimpleFreeFieldHrir {
        let directions: Vec<[f64; 3]> = [-180.0_f64, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0]
            .iter()
            .map(|az| {
                let a = az.to_radians();
                [a.cos(), a.sin(), 0.0]
            })
            .collect();
        let delays = vec![[0usize, 0usize]; directions.len()];
        let mut set = shelf_sofa(&directions, &delays, 640);
        for m in 0..set.m {
            for r in 0..set.r {
                let index = (m * set.r + r) * set.n + 8;
                set.ir[index] += 0.8;
            }
        }
        set
    }

    /// The H4a fixture: the ripple set on a 24-bins/octave, 20 Hz .. 16 kHz
    /// grid with a 1024-point/1024-tap correction (small and fast).
    fn regime2_h4a_config() -> Regime2Config {
        let mut cfg =
            Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]).with_fec(FecPrior::OpenBack);
        cfg.f_max_hz = 16_000.0;
        cfg.bins_per_octave = 24;
        cfg.ir = regime2_small_ir(1024);
        cfg
    }

    /// An independent replay of the baker's per-direction convolution:
    /// `sofa * correction_ir`, then one scalar multiply by `10^(preamp_db/20)`
    /// (skipped at exactly 0 dB, as in the baker).
    fn regime2_convolve(
        sofa: &SimpleFreeFieldHrir,
        correction_ir: &[f64],
        preamp_db: f64,
    ) -> Vec<f64> {
        let n_out = sofa.n + correction_ir.len() - 1;
        let n_conv = n_out.next_power_of_two();
        let plan = FftPlan::new(n_conv);
        let n_bins = n_conv / 2 + 1;
        let mut corr_padded = vec![0.0_f64; n_conv];
        corr_padded[..correction_ir.len()].copy_from_slice(correction_ir);
        let mut corr_scratch = vec![Complex::ZERO; n_conv];
        let mut corr_spectrum = vec![Complex::ZERO; n_bins];
        plan.rfft(&corr_padded, &mut corr_scratch, &mut corr_spectrum);
        let fold = 10.0_f64.powf(preamp_db / 20.0);
        let mut out = vec![0.0_f64; sofa.m * sofa.r * n_out];
        for m in 0..sofa.m {
            for r in 0..sofa.r {
                let hrir = sofa.response(m, r).unwrap();
                let mut padded = vec![0.0_f64; n_conv];
                padded[..hrir.len()].copy_from_slice(hrir);
                let mut scratch = vec![Complex::ZERO; n_conv];
                let mut bins = vec![Complex::ZERO; n_bins];
                plan.rfft(&padded, &mut scratch, &mut bins);
                for k in 0..n_bins {
                    bins[k] = bins[k].mul(corr_spectrum[k]);
                }
                let mut full = vec![0.0_f64; n_conv];
                plan.irfft(&bins, &mut scratch, &mut full);
                let start = (m * sofa.r + r) * n_out;
                for (i, x) in full[..n_out].iter().enumerate() {
                    out[start + i] = if preamp_db == 0.0 { *x } else { *x * fold };
                }
            }
        }
        out
    }

    /// The same geometry and metadata as `sofa`, with `ir` installed.
    fn regime2_with_ir(sofa: &SimpleFreeFieldHrir, ir: Vec<f64>) -> SimpleFreeFieldHrir {
        let mut out = sofa.clone();
        assert_eq!(ir.len() % (sofa.m * sofa.r), 0);
        out.n = ir.len() / (sofa.m * sofa.r);
        out.ir = ir;
        out
    }

    /// H4a test 1: `regularize: Auto` is bit-identical to the pre-H4
    /// `Policy::auto` path, and `On`/`Off` really change the bake.
    #[test]
    fn regime2_auto_regularize_is_bit_identical() {
        use crate::hptf::global_fit::RegularizeMode;
        let set = regime2_ripple_sofa();
        let cfg = regime2_h4a_config();
        assert_eq!(cfg.regularize, RegularizeMode::Auto, "new() default");
        let (out, report) = bake_regime2_headphone_correction(&set, &cfg).unwrap();
        // Golden values captured from the pre-H4 tree (hardcoded
        // `Policy::auto`): the t8 fixture's knee and the bits it produces.
        assert_eq!(
            report.knee_db.to_bits(),
            6.826_445_376_432_601_f64.to_bits(),
            "auto knee on the ripple fixture"
        );
        assert_eq!(
            fnv1a_f64_bits(&report.correction_db),
            0x02cd_7d28_2b79_a9b5,
            "Auto must reproduce the pre-H4 correction_db bit for bit"
        );
        assert_eq!(
            fnv1a_f64_bits(&report.correction_ir),
            0x6b99_b950_1350_31d9,
            "Auto must reproduce the pre-H4 correction FIR bit for bit"
        );
        // `On` pins the 3.0 dB floor knee; on this ripple fixture that is a
        // different policy and the correction must move.
        let mut on = cfg.clone();
        on.regularize = RegularizeMode::On;
        let (on_out, on_report) = bake_regime2_headphone_correction(&set, &on).unwrap();
        assert_eq!(on_report.knee_db.to_bits(), 3.0_f64.to_bits());
        assert_ne!(
            fnv1a_f64_bits(&on_report.correction_ir),
            fnv1a_f64_bits(&report.correction_ir)
        );
        assert_ne!(fnv1a_f64_bits(&on_out.ir), fnv1a_f64_bits(&out.ir));
        // `Off` is the lambda = +infinity end: beta = 0, exact inversion.
        let mut off = cfg.clone();
        off.regularize = RegularizeMode::Off;
        let (_, off_report) = bake_regime2_headphone_correction(&set, &off).unwrap();
        assert!(off_report.knee_db.is_infinite());
        assert_ne!(
            fnv1a_f64_bits(&off_report.correction_ir),
            fnv1a_f64_bits(&report.correction_ir)
        );
        // ABRAS_SABOTAGE_SOFA_REGULARIZE_IGNORED forces Policy::auto for every
        // mode, so the On knee above returns to 6.826... and this test reds.
    }

    /// H4a test 2: `canal_gain_db = 0.0` takes the exact-skip path and keeps
    /// every bit of the pre-H4 bake; a nonzero preference moves the
    /// correction by exactly the documented shape.
    #[test]
    fn canal_gain_zero_is_bit_identical() {
        let set = regime2_ripple_sofa();
        let cfg = regime2_h4a_config();
        assert_eq!(
            cfg.canal_gain_db.to_bits(),
            0.0_f64.to_bits(),
            "new() default"
        );
        let (out, report) = bake_regime2_headphone_correction(&set, &cfg).unwrap();
        assert_eq!(
            fnv1a_f64_bits(&report.correction_db),
            0x02cd_7d28_2b79_a9b5,
            "the 0 dB canal skip must leave correction_db bit-identical"
        );
        assert_eq!(
            fnv1a_f64_bits(&report.correction_ir),
            0x6b99_b950_1350_31d9,
            "the 0 dB canal skip must leave the correction FIR bit-identical"
        );
        assert_eq!(report.canal_gain_db.to_bits(), 0.0_f64.to_bits());
        // A 3 dB preference: applied after the QP fit, so the fit part is
        // unchanged and the difference is exactly `canal_peak_db` on the grid.
        let mut boosted = cfg.clone();
        boosted.canal_gain_db = 3.0;
        let (boosted_out, boosted_report) =
            bake_regime2_headphone_correction(&set, &boosted).unwrap();
        assert_eq!(boosted_report.canal_gain_db.to_bits(), 3.0_f64.to_bits());
        assert_ne!(
            fnv1a_f64_bits(&boosted_report.correction_db),
            fnv1a_f64_bits(&report.correction_db)
        );
        assert_ne!(fnv1a_f64_bits(&boosted_out.ir), fnv1a_f64_bits(&out.ir));
        let center =
            (crate::hptf::DEFAULT_CANAL_BAND_HZ.0 * crate::hptf::DEFAULT_CANAL_BAND_HZ.1).sqrt();
        let nearest = boosted_report
            .f_hz
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - center).abs().total_cmp(&(b.1 - center).abs()))
            .map(|(i, _)| i)
            .unwrap();
        let delta = boosted_report.correction_db[nearest] - report.correction_db[nearest];
        let expected = canal_peak_db(boosted_report.f_hz[nearest], 3.0, set.sampling_rate_hz);
        assert!(
            (delta - expected).abs() < 1e-12,
            "canal stage must be post-fit and additive: got {delta} dB, \
             expected {expected} dB at {} Hz",
            boosted_report.f_hz[nearest]
        );
        // ABRAS_SABOTAGE_SOFA_CANAL_ALWAYS adds 1 dB even at 0.0, so the
        // pinned hashes above go red.
    }

    /// H4a test 3: the canal preference is the documented log-Gaussian —
    /// full gain at the geometric centre, half at both band edges, a vanishing
    /// low-frequency tail, and exactly zero at 0 dB.
    #[test]
    fn canal_peak_shape_is_the_documented_gaussian() {
        let (low, high) = crate::hptf::DEFAULT_CANAL_BAND_HZ;
        assert_eq!((low, high), (2_000.0, 14_000.0));
        let center = (low * high).sqrt();
        assert_eq!(center, 5_291.502_622_129_181_f64);
        let gain = 4.0_f64;
        assert!((canal_peak_db(center, gain, 48_000.0) - gain).abs() < 1e-12);
        // Band edges are the half-gain points (f64 rounding < 1e-15 dB).
        assert!((canal_peak_db(low, gain, 48_000.0) - gain / 2.0).abs() < 1e-12);
        assert!((canal_peak_db(high, gain, 48_000.0) - gain / 2.0).abs() < 1e-12);
        assert!(canal_peak_db(20.0, gain, 48_000.0) < 1e-6);
        // The upper tail is stated, not hidden.
        assert!((canal_peak_db(20_000.0, gain, 48_000.0) - 1.096_141_173_604_706_2).abs() < 1e-12);
        // Monotone fall-off from the centre on the log axis.
        let up: Vec<f64> = (0..=12)
            .map(|k| canal_peak_db(center * 2.0_f64.powf(k as f64 / 12.0), gain, 48_000.0))
            .collect();
        assert!(up.windows(2).all(|w| w[1] < w[0]));
        // 0 dB is exactly the identity, and the shape is sample-rate free
        // because it is defined on the log-frequency axis.
        for &f in &[20.0, low, center, high, 20_000.0] {
            assert_eq!(canal_peak_db(f, 0.0, 48_000.0).to_bits(), 0.0_f64.to_bits());
        }
        assert_eq!(
            canal_peak_db(center, gain, 44_100.0).to_bits(),
            canal_peak_db(center, gain, 48_000.0).to_bits()
        );
        // ABRAS_SABOTAGE_SOFA_CANAL_Q evaluates the RBJ digital peaking biquad
        // instead: at 48 kHz its band-edge gains are 1.908214 and 1.276115 dB
        // for a 4 dB peak, so the half-gain assertions go red.
    }

    /// H4a test 4: the preamp is folded into the written set exactly once —
    /// replaying the unity convolution from `report.correction_ir` and
    /// multiplying once by `10^(preamp_db/20)` reproduces every written
    /// sample bit for bit, and the diffuse-field error shifts by exactly the
    /// reported preamp.
    #[test]
    fn preamp_is_folded_into_the_written_set_exactly_once() {
        let set = regime2_ripple_sofa();
        let cfg = regime2_h4a_config();
        let (out, report) = bake_regime2_headphone_correction(&set, &cfg).unwrap();
        assert!(
            report.preamp_db < -0.5,
            "fixture must need a real preamp, got {} dB",
            report.preamp_db
        );
        let pre_fold = regime2_convolve(&set, &report.correction_ir, 0.0);
        let folded = regime2_convolve(&set, &report.correction_ir, report.preamp_db);
        for (i, ((written, fold), pre)) in out.ir.iter().zip(&folded).zip(&pre_fold).enumerate() {
            assert_eq!(
                written.to_bits(),
                fold.to_bits(),
                "sample {i} is not the one-fold set"
            );
            assert_ne!(
                written.to_bits(),
                pre.to_bits(),
                "sample {i} was not folded at all"
            );
        }
        // A scalar commutes with the LTI correction: the diffuse-field error
        // keeps its shape and shifts by exactly `preamp_db`.
        let df_pre = diffuse_field_umin_db(&regime2_with_ir(&set, pre_fold)).unwrap();
        let df_post = diffuse_field_umin_db(&regime2_with_ir(&set, folded)).unwrap();
        let err_pre = df_rms_db(&df_pre, |_| 0.0);
        let err_post = df_rms_db(&df_post, |_| report.preamp_db);
        assert!(
            (err_post - err_pre).abs() < 1e-9,
            "folding moved the DF error shape: {err_pre} vs {err_post} dB"
        );
        // ABRAS_SABOTAGE_SOFA_PREAMP_TWICE applies the scalar twice, so the
        // per-sample bit comparison above goes red.
    }

    fn regime2_fixture_path() -> std::path::PathBuf {
        if let Some(path) = std::env::var_os("ABRAS_REGIME2_FIXTURE") {
            return std::path::PathBuf::from(path);
        }
        let root = std::env::var_os("ABRAS_SOFA_FIXTURE_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME is set"))
                    .join(".cache/abras-papers")
            });
        root.join("validation/hutubs/pp1_HRIRs_measured.sofa")
    }

    /// The real measured set: the bake must keep every direction's interaural
    /// delay while applying a finite, causal correction. Requires the HUTUBS
    /// pp1 SOFA (set `ABRAS_REGIME2_FIXTURE`); a missing fixture panics.
    #[test]
    #[ignore = "requires HUTUBS pp1 measured SOFA; run with --ignored"]
    fn regime2_bake_preserves_itd_on_the_hutubs_fixture() {
        let path = regime2_fixture_path();
        assert!(
            path.is_file(),
            "missing HUTUBS pp1 measured SOFA at {}: set ABRAS_REGIME2_FIXTURE to the file \
             or ABRAS_SOFA_FIXTURE_ROOT to the fixture root",
            path.display()
        );
        let set = read_sofa_file(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(set.m, 440, "HUTUBS pp1 measured directions");
        assert_eq!(set.n, 256, "HUTUBS pp1 measured taps");
        let mut cfg = Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]);
        cfg.f_max_hz = 16_000.0;
        cfg.bins_per_octave = 12;
        cfg.ir = Regime2IrConfig {
            n_fft: 2048,
            n_taps: 256,
            n_tail: 32,
            headroom_db: 0.0,
            kaiser_beta: 8.6,
        };
        let (out, report) = bake_regime2_headphone_correction(&set, &cfg).unwrap();
        assert!(report.enabled);
        assert!(report.knee_db >= 3.0 - 1e-12);
        assert_eq!(out.n, set.n + 255, "output = HRIR + correction - 1");
        assert_eq!(out.m, set.m);
        assert_eq!(out.r, set.r);
        assert!(report.correction_db.iter().all(|q| q.is_finite()));
        // Because one filter multiplies both ears, the interaural transfer
        // function is invariant: |K|^2 is real and positive, so the
        // interaural phase and level ratio cannot move. The measured grid is
        // 256 taps and the baked grid is 511 (zero-padded to 512); compare at
        // bins common to both, 2..~1.5 kHz. Bin k of the 256-point FFT is the
        // same frequency as bin 2k of the 512-point FFT.
        let step_hz = set.sampling_rate_hz / 256.0;
        let max_bin = ((1500.0 / step_hz).floor() as usize).min(127);
        let check_bins: Vec<usize> = (2..=max_bin).collect();
        let raws = |ear: &[f64]| -> Vec<Complex> {
            let mut padded = vec![0.0_f64; 256];
            padded[..ear.len()].copy_from_slice(ear);
            let bins = crate::fft::rfft(&padded);
            check_bins.iter().map(|&k| bins[k]).collect()
        };
        let bakeds = |ear: &[f64]| -> Vec<Complex> {
            let mut padded = vec![0.0_f64; 512];
            padded[..ear.len()].copy_from_slice(ear);
            let bins = crate::fft::rfft(&padded);
            check_bins.iter().map(|&k| bins[2 * k]).collect()
        };
        for m in 0..set.m {
            let lb = raws(set.response(m, 0).unwrap());
            let rb = raws(set.response(m, 1).unwrap());
            let la = bakeds(out.response(m, 0).unwrap());
            let ra = bakeds(out.response(m, 1).unwrap());
            for i in 0..check_bins.len() {
                let xb = lb[i].mul(rb[i].conj());
                let xa = la[i].mul(ra[i].conj());
                let dphi = (xa.arg() - xb.arg() + std::f64::consts::PI)
                    .rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                let ild_b = 20.0 * (lb[i].norm() / rb[i].norm()).log10();
                let ild_a = 20.0 * (la[i].norm() / ra[i].norm()).log10();
                assert!(
                    dphi.abs() < 1e-6,
                    "direction {m} at {:?}, bin {}: interaural phase moved {dphi} rad",
                    set.source_position[m],
                    check_bins[i]
                );
                assert!(
                    (ild_a - ild_b).abs() < 1e-6,
                    "direction {m} at {:?}, bin {}: ILD moved {} dB",
                    set.source_position[m],
                    check_bins[i],
                    ild_a - ild_b
                );
            }
        }

        // The envelope-lag estimator is reported, not asserted: its integer
        // peak is envelope-shape sensitive (the common filter reshapes both
        // envelopes), while the phase/ILD invariance above is the exact
        // statement that the interaural delay did not move.
        let mut max_shift_samples = 0.0_f64;
        for m in 0..set.m {
            let before = crate::localization::estimate_itd_seconds(
                set.response(m, 0).unwrap(),
                set.response(m, 1).unwrap(),
                set.sampling_rate_hz,
            )
            .unwrap();
            let after = crate::localization::estimate_itd_seconds(
                out.response(m, 0).unwrap(),
                out.response(m, 1).unwrap(),
                set.sampling_rate_hz,
            )
            .unwrap();
            max_shift_samples =
                max_shift_samples.max((after - before).abs() * set.sampling_rate_hz);
        }
        eprintln!(
            "regime2 pp1: {} directions, interaural phase/ILD invariant, max envelope shift \
             {max_shift_samples:.3} samples, knee {:.3} dB, preamp {:.3} dB",
            set.m, report.knee_db, report.preamp_db
        );
    }
}

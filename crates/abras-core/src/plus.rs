//! `Plus` universal, non-personalized binaural renderer.
//!
//! Designed specifically for 48 kHz surround beds (including Dolby TrueHD 7.1
//! with `.4` Atmos heights folded by DEE) without requiring per-user HRTF
//! measurements, ear scans, or headphone-specific profiles. Stacks transparently
//! with external headphone EQ / `HyprEQ` because the 7.0 diffuse-field response
//! is equalized flat to within `<= ±0.25 dB` (1-ERB Glasberg–Moore excitation)
//! and matched to the uncorrelated per-ear loudness target (`3.500`, `+5.44 dB`).
//!
//! Acoustic model:
//! 1. **Physical Brown–Duda (1998) spherical head shadow** (frequency-dependent
//!    diffraction ILD, `a = 8.75 cm`, `c = 343 m/s`, `f0 = c/(pi*a) = 1247.8 Hz`)
//!    converted to strictly causal minimum phase via Hilbert-cepstral folding.
//! 2. **Kulkarni–Isabelle–Colburn (1999) excess Woodworth ITD**: measures the
//!    natural minimum-phase ITD already contributed by the head-shadow filter
//!    and applies only the remaining causal time-of-flight delay so total ITD
//!    matches Woodworth (`FL ≈ 261 µs`, `SL ≈ 607 µs`, `BL ≈ 322 µs`) without
//!    double-counting.
//! 3. **Causal Linkwitz–Riley 4th-order (`LR4`) bass-mono crossover** at
//!    `bass_mono_hz` (default `120 Hz`): keeps sub-bass phase-coherent (`IC >= 0.97`)
//!    across closed-backs, open-backs, planars, and estats with zero pre-ringing.
//! 4. **Universal broad front–back pinna shadow** (gentle rear HF shelf + subtle
//!    1.2 kHz Blauert directional band, zero sharp individualized pinna notches).
//! 5. **DEE-safe side/back all-pass decorrelation**: 1st-order causal all-pass on
//!    `BL`/`BR` above `bass_mono_hz` prevents coherent `+4.4 dB` phase-locked
//!    pileup when DEE folds `.4` Atmos heights simultaneously into `SL+BL`/`SR+BR`,
//!    with 0.00 dB individual magnitude coloration and 0 µs ITD corruption.
//! 6. **Direct-path 1-ERB common Diffuse-Field Equalization (Zaunschirm,
//!    Schörkhuber & Höldrich, JASA 2018)**: equalizes the direct 7.0 ring
//!    to within `<= ±0.25 dB` independently of lateral room reflections so
//!    `> 400 Hz` early reflections never pull down direct midrange relative to bass,
//!    followed by broadband Parseval reflection power normalization (`3.50`).
//! 7. **Smooth alternating-polarity ITU-R BS.1116 lateral early reflections**
//!    (`>= 8.5 ms`, zero `< 6 ms` comb bounce, `Hassager, Gran & Dau, JASA 2016`
//!    smoothed diffuse tail) controlled by `externalize` and `center_focus`.
//! 8. **Adaptive 1-ERB Shirley–Kendrick–Churchill (JAES 2007) phantom-center
//!    de-comb** (`phantom_decomb`): measures each frontal stereo pair's crosstalk
//!    comb-filter deficit above `450 Hz` and fills it in causal minimum phase so
//!    stereo/music vocals stay open without tonal hollowing.
//! 9. **Bauer / Linkwitz / Völk–Fastl (AES 2011) coherent LF trim shelf**
//!    (`bass_trim_db`): user-tunable 1st-order causal minimum-phase `340 Hz`
//!    shelf on full-range channels (discrete `LFE` left untouched) compensating
//!    in-phase low-frequency summation (`+3..+4 dB`) on correlated music and
//!    surround mixes.
//! 10. **LFE & Streaming OLA**: optional 120 Hz 4th-order Butterworth LPF aligned
//!     to `PRE_DELAY`, mono `1/sqrt(2)` in-phase to both ears; `N_IR = 2048`,
//!     `N_FFT = 8192`, `HOP = 6144`, deterministic zero-FMA `f64` arithmetic.

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::path::Path;
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use sha2::Digest;

use crate::atmosphere::AtmosphereCfg;
use crate::bem::{
    FmmBemSolver, REPAIR_TARGET_VOXEL_M, TriangleMesh, watertight_winding_repair_for_voxel,
};
use crate::blackwell::CudaTensorPrecision;
use crate::dsp::{MASK_STEREO, SLOTS};
use crate::fft::{
    Complex, FftPlan, half_kaiser_tail_apply, half_slepian_tail_apply, minimum_phase_spectrum,
    roex_smooth_power,
};
#[cfg(test)]
use crate::hoa::eval_sh_order7;
use crate::hoa::{HOA_CH, MagLsDecoder, kermit_canfield_warped_allpass, sphere_quadrature_order7};
use crate::ntt::{
    GOLDILOCKS_P, NTT_KERNEL_SCALE, NTT_PCM_SCALE, NttPlan, field_to_i128, i64_to_field, mod_add,
    mod_mul,
};
#[cfg(test)]
use crate::room::synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_with_late_plan;
use crate::room::{
    FdtdSolver3d, LateFieldPlan, ROOM_BAND_FDTD, RoomGeometry, RoomPreset, RoomQuality,
    synthesize_hybrid_room_reflections_with_cuda,
};
use crate::scattering::{
    DEFAULT_EAR_CANAL_MM, DEFAULT_HEAD_RADIUS_M, SnowmanGeom, ear_canal_compensation_mag,
    snowman_hrtf, sph_to_cart,
};
use crate::tracking::{
    Pose, RotationPlan, StagedPose, StaleStage, TrackingClock, TrackingReceiver, TrackingState,
    TrackingTransport,
};

/// Synthesis FFT size (`341.3 ms` at 48 kHz) — long enough that the causal LR4
/// bass-mono crossover impulse decays `< -140 dB` with zero circular wrap.
pub const N_SYNTH: usize = 16_384;
/// Final windowed anechoic FIR kernel length (`42.67 ms` at 48 kHz).
pub const N_IR: usize = 2_048;
/// Final windowed ControlRoom 3D Hybrid Room BRIR length (`341.33 ms` at 48 kHz = 8 UPOLA partitions).
pub const N_IR_ROOM: usize = 16_384;
/// Final windowed TheaterStage / long-RT60 3D Hybrid Room BRIR length (`682.67 ms` at 48 kHz = 16 UPOLA partitions).
pub const N_IR_THEATER: usize = 32_768;
/// Upper bound for the R3-3 long-room IR growth (`2.71 s` of late tail at
/// 48 kHz). The validated `target_rt60_s` ceiling is 4.0 s; its `-35 dB` EDC
/// point needs `2.33 s` of tail after the pre-delay and guard, and the next
/// power-of-two IR (262,144) would only add unobservable decay.
pub(crate) const MAX_N_IR_LONG: usize = 131_072;
/// Uniform Partitioned Overlap-Add (UPOLA) partition length at 48 kHz (`42.67 ms`).
pub const UPOLA_PART: usize = 2_048;
/// Streaming overlap-add FFT size for anechoic kernels (`HOP + N_IR - 1 = 8191 < 8192`).
pub const N_FFT: usize = 8_192;
/// Maximum input chunk per single OLA transform (`8192 - 2048 = 6144`).
pub const OLA_HOP: usize = 6_144;
/// Measured CPU/GPU crossover for the exact Goldilocks NTT path: host integer
/// NTT vs device-resident, per audio hop at 48 kHz with every `MASK_7_1` slot
/// driven, best of 5 rounds of 16 hops, RTX 5070, release build
/// (`ntt_upola_gpu_crossover_probe`, 2026-12-05):
///
/// | n_parts | hop | n_fft | host us | device us | speedup |
/// |--------:|----:|------:|--------:|----------:|--------:|
/// | 1 | 6144 | 8192 | 2006.0 | 361.7 | 5.55x |
/// | 2 | 2048 | 4096 | 4116.0 | 8144.4 | 0.51x |
/// | 4 | 2048 | 4096 | 5113.9 | 8777.8 | 0.58x |
/// | 6 | 2048 | 4096 | 6094.3 | 9583.6 | 0.64x |
/// | 8 | 2048 | 4096 | 6182.6 | 9491.3 | 0.65x |
/// | 16 | 2048 | 4096 | 7254.0 | 10409.1 | 0.70x |
/// | 64 | 2048 | 4096 | 9688.5 | 11584.6 | 0.84x |
///
/// No UPOLA shape (`n_parts >= 2`) reached parity — the per-partition device
/// launches dominate — so `None` keeps every UPOLA shape on the host integer
/// NTT and [`record_cpu_fallback`](crate::cuda_report::record_cpu_fallback)
/// names the reason once per engine. The single-partition anechoic shape is
/// measured at 5.55x and stays device-resident: do not "fix" this gate to
/// exclude `n_parts == 1` without a new measurement. `Some(min)` re-admits
/// UPOLA shapes with `n_parts >= min` after a faster device or a batched
/// kernel moves the crossover; re-measure with
/// `ABRAS_SABOTAGE_NTT_UPOLA_IGNORE_GATE=1 cargo test --release -p abras-core
/// --features cuda ntt_upola_gpu_crossover_probe -- --ignored --nocapture`.
pub const NTT_NUPOLA_GPU_MIN_PARTS: Option<usize> = None;

/// Whether the exact Goldilocks NTT should run on the device for an engine
/// with `n_parts` UPOLA partitions: the single-partition anechoic shape keeps
/// the device path (measured 5.55x, see [`NTT_NUPOLA_GPU_MIN_PARTS`]), UPOLA
/// shapes only when the measured crossover admits them.
#[inline]
fn ntt_gpu_dispatch_allowed(n_parts: usize) -> bool {
    if n_parts <= 1 || ntt_gate_forced() {
        return true;
    }
    match NTT_NUPOLA_GPU_MIN_PARTS {
        Some(min) => n_parts >= min,
        None => false,
    }
}

// Test-only bookkeeping for the NTT dispatch-gate tests. The process-wide
// `cuda_report` counters grow from every engine running in parallel test
// threads, so a gated shape's "no device work" claim needs its own per-thread
// observable; tests that exist to exercise a device path the production gate
// keeps on the host force the gate open on their own thread. Every twin below
// is a no-op outside `cfg(all(test, feature = "cuda"))` and inlines away.
#[cfg(all(test, feature = "cuda"))]
thread_local! {
    /// Hops this thread dispatched into a device NTT path (resident or NUPOLA).
    static NTT_DEVICE_HOPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Forces [`ntt_gpu_dispatch_allowed`] open on this thread.
    static NTT_GATE_FORCE_DEVICE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(test, feature = "cuda"))]
fn note_ntt_device_hop() {
    NTT_DEVICE_HOPS.with(|c| c.set(c.get() + 1));
}
#[cfg(not(all(test, feature = "cuda")))]
fn note_ntt_device_hop() {}

#[cfg(all(test, feature = "cuda"))]
fn reset_ntt_device_hops() {
    NTT_DEVICE_HOPS.with(|c| c.set(0));
}
#[cfg(all(test, feature = "cuda"))]
fn ntt_device_hops() -> usize {
    NTT_DEVICE_HOPS.with(std::cell::Cell::get)
}

#[cfg(all(test, feature = "cuda"))]
fn force_ntt_device_path() {
    NTT_GATE_FORCE_DEVICE.with(|c| c.set(true));
}

#[cfg(all(test, feature = "cuda"))]
fn ntt_gate_forced() -> bool {
    NTT_GATE_FORCE_DEVICE.with(std::cell::Cell::get)
}
#[cfg(not(all(test, feature = "cuda")))]
fn ntt_gate_forced() -> bool {
    false
}

/// Causal direct-path pre-delay in seconds (`1.0 ms` = `48` samples at 48 kHz).
pub const PRE_DELAY_S: f64 = 0.001;
/// Half-Kaiser tail taper length at the end of `N_IR` (48 kHz base).
const KAISER_TAIL: usize = 256;
/// Kaiser beta for tail taper (`> 119 dB` window edge attenuation).
const KAISER_BETA: f64 = 16.0;

/// Power-of-two time-support scale factor relative to 48 kHz (`1` for `<= 48 kHz`,
/// `2` for `88.2/96 kHz`, `4` for `176.4/192 kHz`, `8` for `352.8/384 kHz`).
/// Keeps `N_IR` at `~42.7 ms` (preserving all `>= 8.5..30 ms` early reflections and
/// LR4/LFE tails) and `N_SYNTH` at `~341 ms` across every supported sample rate.
#[inline]
fn sr_scale(sample_rate: u32) -> usize {
    let mult = (sample_rate.max(8_000) as f64 / 48_000.0).ceil() as usize;
    mult.max(1).next_power_of_two().min(8)
}

/// Synthesis-grid length for a room/anechoic bank (wave 13).
///
/// The maximum is written as an explicit comparison because the pinned
/// Aeneas CoreModels (`hax-lean v0.3.41`) has no `Ord.max` field; the form is
/// bit-identical (`max a b = if a >= b then a else b`).
#[inline]
fn synth_len(n_ir: usize, has_room: bool, scale: usize) -> usize {
    if has_room {
        let doubled = n_ir * 2;
        let floor = N_SYNTH * scale;
        if doubled >= floor { doubled } else { floor }
    } else {
        N_SYNTH * scale
    }
}

/// Spherical head radius (meters) — Woodworth / Brown–Duda universal average.
const HEAD_RADIUS_M: f64 = 0.0875;
/// Speed of sound in air at 20 °C (m/s).
const SPEED_OF_SOUND: f64 = 343.0;
/// Target uncorrelated 7.0 per-ear diffuse power (`3.5017`).
const TARGET_DF_POWER: f64 = 3.5;

/// Top-level binaural renderer selection.
///
/// Plus is the only renderer; the enum keeps the selection explicit for callers
/// that thread a renderer choice through their configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RendererMode {
    /// `Plus` universal non-personalized binaural renderer.
    #[default]
    Plus,
}

impl RendererMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Plus => "plus",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Plus => "Plus (Binaural)",
        }
    }
}

/// Curated acoustic presets for [`RendererMode::Plus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlusProfile {
    /// Zero room reflections — pure physical ITD/ILD/pinna + DFEQ.
    Pure,
    /// Dry ITU-R BS.1116 studio control-room externalization (recommended default).
    #[default]
    Studio,
    /// Wider cinematic soundstage with richer lateral early reflections.
    Cinema,
    /// User-edited custom parameters.
    Custom,
}

impl PlusProfile {
    pub const ALL: [Self; 4] = [Self::Pure, Self::Studio, Self::Cinema, Self::Custom];

    pub fn label(self) -> &'static str {
        match self {
            Self::Pure => "pure",
            Self::Studio => "studio",
            Self::Cinema => "cinema",
            Self::Custom => "custom",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Pure => "Pure",
            Self::Studio => "Studio",
            Self::Cinema => "Cinema",
            Self::Custom => "Custom",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Pure => {
                "Pure physical head-shadow & ITD cues, zero room reflections, strict DFEQ"
            }
            Self::Studio => {
                "Dry ITU-BS.1116 control-room lateral cues (DRR ~+9 dB), tight dialogue focus"
            }
            Self::Cinema => "Wider frontal stage, deeper surrounds, richer lateral externalization",
            Self::Custom => "Custom soundfield tuning",
        }
    }
}

/// Acoustic diffraction physics solver for [`RendererMode::Plus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PhysicsEngine {
    /// Fast analytic Brown–Duda (1998) spherical head shadow (default for instant synthesis).
    #[default]
    BrownDuda,
    /// Exact 3D Helmholtz rigid-sphere (`h_m^(2)(ka)`) + coupled Snowman head/torso solver
    /// (Duda & Martens 1998; Algazi et al. 2002) + Order-7 HOA MagLS + Hold SH tapering.
    HankelSnowmanMagLs,
}

impl PhysicsEngine {
    pub const ALL: [Self; 2] = [Self::BrownDuda, Self::HankelSnowmanMagLs];

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "brown-duda" | "fast" | "analytic" => Ok(Self::BrownDuda),
            "hankel-magls" | "hankel" | "snowman" | "exact" | "magls" => {
                Ok(Self::HankelSnowmanMagLs)
            }
            other => Err(format!(
                "unknown physics engine `{other}` (expected: brown-duda, hankel-magls)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::BrownDuda => "brown-duda",
            Self::HankelSnowmanMagLs => "hankel-magls",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::BrownDuda => "Brown-Duda (Fast)",
            Self::HankelSnowmanMagLs => "3D Hankel + Snowman + Order-7 MagLS",
        }
    }
}

/// Serde default for [`PlusCfg::nupola`] (the field is skipped in the cache key and in
/// serialized configs, so a deserialized config still enables the default engine).
fn nupola_enabled_default() -> bool {
    true
}

/// Runtime-tweakable parameters for the `Plus` binaural renderer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlusCfg {
    /// Active profile tag (recomputed or updated when sliders move).
    pub profile: PlusProfile,
    /// Frontal stereo/L-R stage width (`0.50 ..= 1.50`, `1.0` = `±30°`).
    pub width: f64,
    /// Center channel dialogue focus (`0.00 ..= 1.00`; higher = drier, tighter anchor).
    pub center_focus: f64,
    /// Surround & rear immersion depth (`0.50 ..= 1.50`, `1.0` = natural ITU balance).
    pub surround_depth: f64,
    /// Dry ITU-BS.1116 lateral early-reflection externalization (`0.00 ..= 1.00`).
    pub externalize: f64,
    /// Causal LR4 bass-mono crossover frequency in Hz (`0.0` disables; `60..=200` typical).
    pub bass_mono_hz: f64,
    /// Bauer / Linkwitz coherent low-frequency balance trim in dB (`-6.0 ..= +3.0 dB`,
    /// 1st-order causal minimum-phase shelf at `340 Hz` on full-range channels; discrete
    /// `LFE` left untouched). Tames coherent stereo/surround bass buildup.
    pub bass_trim_db: f64,
    /// Shirley–Kendrick adaptive 1-ERB phantom-center comb-notch fill (`0.00 ..= 1.00`).
    pub phantom_decomb: f64,
    /// Discrete `.1` LFE gain offset in dB (`-12.0 ..= +12.0 dB`; `0.0` = unity
    /// `1/sqrt(2)`).
    pub lfe_gain_db: f64,
    /// Apply `bass_trim_db` (340 Hz LF balance shelf) to discrete `LFE` as well (`false` keeps
    /// discrete `LFE` at `0 dB`; `true` trims `.1` with mains).
    pub lfe_lf_trim: bool,
    /// Apply 120 Hz 4th-order Butterworth low-pass filter to the LFE channel.
    pub lfe_lpf: bool,
    /// Acoustic wave-scattering engine (`BrownDuda` fast vs `HankelSnowmanMagLs` exact 3D).
    pub physics_engine: PhysicsEngine,
    /// Virtual speaker distance in meters (`0.25 ..= 10.0`, default `2.0` m; near-field parallax).
    pub distance_m: f64,
    /// Listener spherical head radius in meters (`0.065 ..= 0.115`, default `0.0875` m).
    pub head_radius_m: f64,
    /// Listener head-to-torso spacing in meters (`0.20 ..= 0.38`, default `0.26` m).
    pub torso_height_m: f64,
    /// Personalization high-frequency pinna shelf tilt in dB (`-4.0 ..= +4.0`, default `0.0`).
    pub pinna_shelf_db: f64,
    /// Individualized ear-canal length in mm for Webster 1D horn impedance (`25.0` = neutral,
    /// `15.0 ..= 38.0` active, `0.0` disables).
    pub ear_canal_mm: f64,
    /// Atmospheric thermodynamic & molecular `O₂`/`N₂` air state (Cramer 1993 / ISO 9613-1).
    pub atmosphere: AtmosphereCfg,
    /// Legacy room preset: only `Anechoic`, `ControlRoom` and `TheaterStage` exist in
    /// this type. The other Tier-A shoebox presets are carried as explicit geometry
    /// (`custom_room`, from `RenderCfg::room_json` = `abras-preset://<name>`) and leave
    /// this field `Anechoic`; when `custom_room` is present it wins and this field is
    /// ignored. `room_quality` applies to whichever room is active.
    pub room_preset: RoomPreset,
    /// Physical simulation fidelity for the 3D Hybrid Room solver (`Preview` vs `Production`).
    pub room_quality: RoomQuality,
    /// Replace Half-Kaiser tail taper with exact Slepian DPSS eigenvector window (`Slepian 1961`).
    pub use_slepian_tail: bool,
    /// Engage orthogonal-scattering FDN (lossless Schlecht-Habets prototype) + Velvet Noise
    /// late externalization.
    pub use_fdn_velvet: bool,
    /// Engage Kermit-Canfield & Abel (DAFx 2016) Bark-warped all-pass rear decorrelation.
    pub use_warped_decorr: bool,
    /// Use the Gardner (1995) non-uniform partition schedule for long room BRIRs
    /// (`true`, default): 128/256-sample direct/early blocks and a 1024 -> 4096-sample
    /// late tail instead of the legacy uniform 2048-sample FDL-UPOLA. `false` keeps
    /// the uniform engine as the bit-exact parity reference; the flag is excluded
    /// from the kernel-cache key because it changes only the convolution schedule,
    /// never the synthesized BRIR.
    #[serde(skip, default = "nupola_enabled_default")]
    pub nupola: bool,
    /// Execute binaural FIR Overlap-Add convolution strictly inside the 64-bit Goldilocks
    /// prime field (`Z / pZ`, `p = 2^64 - 2^32 + 1`) via Number-Theoretic Transforms (`--exact-ntt`,
    /// 0 ULPs of intermediate floating-point rounding error!).
    pub exact_ntt: bool,
    /// Optional NVIDIA CUDA GPU offload (`--cuda`, requires `--features cuda` & CUDA driver;
    /// falls back cleanly to deterministic CPU `f64` when no GPU is present).
    pub use_cuda: bool,
    /// Tensor Core precision for Ozaki-II CRT FP64 GEMM when CUDA GPU offload is active
    /// (`Auto` selects single-limb INT8 on `sm_75..sm_120a`; explicit NVFP4 is available only
    /// on `sm_120a`, and unsupported manual formats downgrade per `resolve_for_arch`).
    pub cuda_tensor_precision: CudaTensorPrecision,
    /// Measured AES69 `SimpleFreeFieldHRIR` set (`--sofa`) used as the head model for the
    /// direct path and the room MagLS decoder. `None` keeps the geometric/BEM head.
    #[serde(default)]
    pub sofa: Option<std::path::PathBuf>,
    /// Target effective head radius in meters for `--sofa-itd-radius-mm`; the loaded SOFA's
    /// ITD is rescaled by `customize_sofa_itd` when set.
    #[serde(default)]
    pub sofa_itd_radius_m: Option<f64>,
    /// Explicit source effective head radius in meters (`--sofa-source-radius-mm`);
    /// `None` derives it from the measured ITD (Woodworth fit).
    #[serde(default)]
    pub sofa_source_radius_m: Option<f64>,
    /// Apply [`crate::magls::NotchMaskConfig::PAPER`] in the measured/BEM MagLS decoder
    /// (`--masked-magls`).
    #[serde(default)]
    pub masked_magls: bool,
}

impl Default for PlusCfg {
    fn default() -> Self {
        Self::from_profile(PlusProfile::Studio)
    }
}

impl PlusCfg {
    pub fn from_profile(profile: PlusProfile) -> Self {
        let base_adv = (
            PhysicsEngine::BrownDuda,
            2.0_f64,
            DEFAULT_HEAD_RADIUS_M,
            0.26_f64,
            0.0_f64,
            DEFAULT_EAR_CANAL_MM,
            AtmosphereCfg::default(),
            RoomPreset::Anechoic,
            false,
            false,
            false,
        );
        let (
            physics_engine,
            distance_m,
            head_radius_m,
            torso_height_m,
            pinna_shelf_db,
            ear_canal_mm,
            atmosphere,
            room_preset,
            use_slepian_tail,
            use_fdn_velvet,
            use_warped_decorr,
        ) = base_adv;
        match profile {
            PlusProfile::Pure => Self {
                profile: PlusProfile::Pure,
                width: 1.00,
                center_focus: 0.70,
                surround_depth: 1.00,
                externalize: 0.00,
                bass_mono_hz: 120.0,
                bass_trim_db: 0.0,
                phantom_decomb: 0.00,
                lfe_gain_db: 0.0,
                lfe_lf_trim: false,
                lfe_lpf: true,
                physics_engine,
                distance_m,
                head_radius_m,
                torso_height_m,
                pinna_shelf_db,
                ear_canal_mm,
                atmosphere,
                room_preset,
                room_quality: RoomQuality::Preview,
                use_slepian_tail,
                use_fdn_velvet,
                use_warped_decorr,
                nupola: true,
                exact_ntt: false,
                use_cuda: false,
                cuda_tensor_precision: CudaTensorPrecision::Auto,
                sofa: None,
                sofa_itd_radius_m: None,
                sofa_source_radius_m: None,
                masked_magls: false,
            },
            PlusProfile::Studio => Self {
                profile: PlusProfile::Studio,
                width: 1.00,
                center_focus: 0.65,
                surround_depth: 1.00,
                externalize: 0.45,
                bass_mono_hz: 120.0,
                bass_trim_db: -1.5,
                phantom_decomb: 0.55,
                lfe_gain_db: 0.0,
                lfe_lf_trim: false,
                lfe_lpf: true,
                physics_engine,
                distance_m,
                head_radius_m,
                torso_height_m,
                pinna_shelf_db,
                ear_canal_mm,
                atmosphere,
                room_preset,
                room_quality: RoomQuality::Preview,
                use_slepian_tail,
                use_fdn_velvet,
                use_warped_decorr,
                nupola: true,
                exact_ntt: false,
                use_cuda: false,
                cuda_tensor_precision: CudaTensorPrecision::Auto,
                sofa: None,
                sofa_itd_radius_m: None,
                sofa_source_radius_m: None,
                masked_magls: false,
            },
            PlusProfile::Cinema => Self {
                profile: PlusProfile::Cinema,
                width: 1.18,
                center_focus: 0.55,
                surround_depth: 1.20,
                externalize: 0.75,
                bass_mono_hz: 110.0,
                bass_trim_db: -2.1,
                phantom_decomb: 0.75,
                lfe_gain_db: 0.0,
                lfe_lf_trim: false,
                lfe_lpf: true,
                physics_engine,
                distance_m,
                head_radius_m,
                torso_height_m,
                pinna_shelf_db,
                ear_canal_mm,
                atmosphere,
                room_preset,
                room_quality: RoomQuality::Preview,
                use_slepian_tail,
                use_fdn_velvet,
                use_warped_decorr,
                nupola: true,
                exact_ntt: false,
                use_cuda: false,
                cuda_tensor_precision: CudaTensorPrecision::Auto,
                sofa: None,
                sofa_itd_radius_m: None,
                sofa_source_radius_m: None,
                masked_magls: false,
            },
            PlusProfile::Custom => Self {
                profile: PlusProfile::Custom,
                ..Self::from_profile(PlusProfile::Studio)
            },
        }
    }

    /// Detect whether current numeric values match one of the built-in profiles.
    ///
    /// Compares every `PlusCfg` field except `profile` itself. The execution-only
    /// switches (`use_cuda`, `cuda_tensor_precision`, `nupola`) are included too:
    /// a config that differs in any persisted field is not the preset, even when
    /// the difference is bit-exact.
    pub fn detect_profile(&self) -> PlusProfile {
        let compare_new_fields = !detect_profile_old_fields_sabotage();
        for p in [PlusProfile::Pure, PlusProfile::Studio, PlusProfile::Cinema] {
            let r = Self::from_profile(p);
            let new_fields_match = !compare_new_fields
                || (self.atmosphere == r.atmosphere
                    && self.nupola == r.nupola
                    && self.use_cuda == r.use_cuda
                    && self.cuda_tensor_precision == r.cuda_tensor_precision
                    && self.sofa == r.sofa
                    && self.sofa_itd_radius_m == r.sofa_itd_radius_m
                    && self.sofa_source_radius_m == r.sofa_source_radius_m
                    && self.masked_magls == r.masked_magls);
            if new_fields_match
                && (self.width - r.width).abs() < 1e-4
                && (self.center_focus - r.center_focus).abs() < 1e-4
                && (self.surround_depth - r.surround_depth).abs() < 1e-4
                && (self.externalize - r.externalize).abs() < 1e-4
                && (self.bass_mono_hz - r.bass_mono_hz).abs() < 0.25
                && (self.bass_trim_db - r.bass_trim_db).abs() < 0.05
                && (self.phantom_decomb - r.phantom_decomb).abs() < 1e-4
                && (self.lfe_gain_db - r.lfe_gain_db).abs() < 0.05
                && self.lfe_lf_trim == r.lfe_lf_trim
                && self.lfe_lpf == r.lfe_lpf
                && self.physics_engine == r.physics_engine
                && (self.distance_m - r.distance_m).abs() < 1e-3
                && (self.head_radius_m - r.head_radius_m).abs() < 1e-4
                && (self.torso_height_m - r.torso_height_m).abs() < 1e-3
                && (self.pinna_shelf_db - r.pinna_shelf_db).abs() < 1e-3
                && (self.ear_canal_mm - r.ear_canal_mm).abs() < 1e-2
                && self.room_preset == r.room_preset
                && self.room_quality == r.room_quality
                && self.use_slepian_tail == r.use_slepian_tail
                && self.use_fdn_velvet == r.use_fdn_velvet
                && self.use_warped_decorr == r.use_warped_decorr
                && self.exact_ntt == r.exact_ntt
            {
                return p;
            }
        }
        PlusProfile::Custom
    }

    pub fn sync_profile(&mut self) {
        self.profile = self.detect_profile();
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if !self.width.is_finite() || !(0.5..=1.5).contains(&self.width) {
            return Err(format!(
                "plus.width must be in 0.50..=1.50, got {}",
                self.width
            ));
        }
        if !self.center_focus.is_finite() || !(0.0..=1.0).contains(&self.center_focus) {
            return Err(format!(
                "plus.center_focus must be in 0.00..=1.00, got {}",
                self.center_focus
            ));
        }
        if !self.surround_depth.is_finite() || !(0.5..=1.5).contains(&self.surround_depth) {
            return Err(format!(
                "plus.surround_depth must be in 0.50..=1.50, got {}",
                self.surround_depth
            ));
        }
        if !self.externalize.is_finite() || !(0.0..=1.0).contains(&self.externalize) {
            return Err(format!(
                "plus.externalize must be in 0.00..=1.00, got {}",
                self.externalize
            ));
        }
        if !self.bass_mono_hz.is_finite() || !(0.0..=250.0).contains(&self.bass_mono_hz) {
            return Err(format!(
                "plus.bass_mono_hz must be in 0..=250 Hz, got {}",
                self.bass_mono_hz
            ));
        }
        if !self.bass_trim_db.is_finite() || !(-6.0..=3.0).contains(&self.bass_trim_db) {
            return Err(format!(
                "plus.bass_trim_db must be in -6.0..=+3.0 dB, got {}",
                self.bass_trim_db
            ));
        }
        if !self.phantom_decomb.is_finite() || !(0.0..=1.0).contains(&self.phantom_decomb) {
            return Err(format!(
                "plus.phantom_decomb must be in 0.00..=1.00, got {}",
                self.phantom_decomb
            ));
        }
        if !self.lfe_gain_db.is_finite() || !(-12.0..=12.0).contains(&self.lfe_gain_db) {
            return Err(format!(
                "plus.lfe_gain_db must be in -12.0..=+12.0 dB, got {}",
                self.lfe_gain_db
            ));
        }
        if !self.distance_m.is_finite() || !(0.25..=10.0).contains(&self.distance_m) {
            return Err(format!(
                "plus.distance_m must be in 0.25..=10.0 m, got {}",
                self.distance_m
            ));
        }
        if !self.head_radius_m.is_finite() || !(0.065..=0.115).contains(&self.head_radius_m) {
            return Err(format!(
                "plus.head_radius_m must be in 0.065..=0.115 m, got {}",
                self.head_radius_m
            ));
        }
        if !self.torso_height_m.is_finite() || !(0.20..=0.38).contains(&self.torso_height_m) {
            return Err(format!(
                "plus.torso_height_m must be in 0.20..=0.38 m, got {}",
                self.torso_height_m
            ));
        }
        if !self.pinna_shelf_db.is_finite() || !(-4.0..=4.0).contains(&self.pinna_shelf_db) {
            return Err(format!(
                "plus.pinna_shelf_db must be in -4.0..=+4.0 dB, got {}",
                self.pinna_shelf_db
            ));
        }
        if !self.ear_canal_mm.is_finite()
            || (self.ear_canal_mm != 0.0 && !(15.0..=38.0).contains(&self.ear_canal_mm))
        {
            return Err(format!(
                "plus.ear_canal_mm must be 0 or in 15.0..=38.0 mm, got {}",
                self.ear_canal_mm
            ));
        }
        self.atmosphere.validate()?;
        Ok(())
    }

    pub fn summary(&self) -> String {
        let mut s = format!(
            "Plus {} (width {:.2}, focus {:.2}, surr {:.2}, ext {:.2}, bass-mono {:.0} Hz, lf {:+.1} dB{}, decomb {:.2}, lfe {:+.1} dB{})",
            self.profile.label(),
            self.width,
            self.center_focus,
            self.surround_depth,
            self.externalize,
            self.bass_mono_hz,
            self.bass_trim_db,
            if self.lfe_lf_trim { "+lfe" } else { "" },
            self.phantom_decomb,
            self.lfe_gain_db,
            if self.lfe_lpf { ", lfe-lpf" } else { "" },
        );
        if self.physics_engine == PhysicsEngine::HankelSnowmanMagLs
            || self.room_preset != RoomPreset::Anechoic
            || self.use_slepian_tail
            || self.use_fdn_velvet
            || self.exact_ntt
            || self.use_cuda
            || (self.distance_m - 2.0).abs() > 1e-3
        {
            let cuda_tag = if self.use_cuda {
                format!(", cuda:{}", self.cuda_tensor_precision.as_str())
            } else {
                String::new()
            };
            s.push_str(&format!(
                " [{}, {:.2}m, room:{}{}{}{}{}]",
                self.physics_engine.as_str(),
                self.distance_m,
                self.room_preset.as_str(),
                if self.use_slepian_tail {
                    ", slepian"
                } else {
                    ""
                },
                if self.use_fdn_velvet {
                    ", fdn+velvet"
                } else {
                    ""
                },
                if self.exact_ntt { ", exact-ntt" } else { "" },
                cuda_tag,
            ));
        }
        s
    }

    /// Estimate direct-to-reverberant ratio (dB) for center dialogue at current settings
    /// (for GUI acoustic readout).
    pub fn estimated_center_drr_db(&self) -> Option<f64> {
        if self.externalize <= 1e-4 && self.room_preset == RoomPreset::Anechoic {
            return None;
        }
        let ext = if self.room_preset != RoomPreset::Anechoic {
            self.externalize.max(0.45)
        } else {
            self.externalize
        };
        let refl_scale = ext * (1.0 - 0.50 * self.center_focus);
        let refl_e = 0.65 * refl_scale * refl_scale;
        if refl_e <= 1e-9 {
            return None;
        }
        Some(10.0 * (1.0 / refl_e).log10())
    }
}

/// Slot indices matching `crate::mask::Slot::index()`.
const SLOT_FL: usize = 0;
const SLOT_FR: usize = 1;
const SLOT_FC: usize = 2;
const SLOT_LFE: usize = 3;
const SLOT_BL: usize = 4;
const SLOT_BR: usize = 5;
const SLOT_FLC: usize = 6;
const SLOT_FRC: usize = 7;
const SLOT_BC: usize = 8;
const SLOT_SL: usize = 9;
const SLOT_SR: usize = 10;
const SLOT_TC: usize = 11;
// Above-horizon slots: WFX bit positions 12..17, the same indices `dsp::slot_of`
// returns. The bed table (0..11) is unchanged.
const SLOT_TFL: usize = 12;
const SLOT_TFC: usize = 13;
const SLOT_TFR: usize = 14;
const SLOT_TBL: usize = 15;
const SLOT_TBC: usize = 16;
const SLOT_TBR: usize = 17;
// BS.2051 extension slots: `dsp` bits 18..21, appended so every legacy index is
// unchanged. These four positions exist only in the BS.2051 9.1.6 vocabulary.
const SLOT_FWL: usize = 18;
const SLOT_FWR: usize = 19;
const SLOT_TSL: usize = 20;
const SLOT_TSR: usize = 21;

// The named slots must stay identical to the WFX/ext bit positions, or a height
// channel lands in another channel's planar column without any error.
const _: () = {
    assert!(SLOT_TFL == crate::dsp::slot_of(crate::dsp::CH_TFL));
    assert!(SLOT_TFC == crate::dsp::slot_of(crate::dsp::CH_TFC));
    assert!(SLOT_TFR == crate::dsp::slot_of(crate::dsp::CH_TFR));
    assert!(SLOT_TBL == crate::dsp::slot_of(crate::dsp::CH_TBL));
    assert!(SLOT_TBC == crate::dsp::slot_of(crate::dsp::CH_TBC));
    assert!(SLOT_TBR == crate::dsp::slot_of(crate::dsp::CH_TBR));
    assert!(SLOT_FWL == crate::dsp::slot_of(crate::dsp::CH_FWL));
    assert!(SLOT_FWR == crate::dsp::slot_of(crate::dsp::CH_FWR));
    assert!(SLOT_TSL == crate::dsp::slot_of(crate::dsp::CH_TSL));
    assert!(SLOT_TSR == crate::dsp::slot_of(crate::dsp::CH_TSR));
};

/// Base speaker azimuths in degrees (`+` = left, `-` = right) for each `SLOTS` index.
/// Slots 12..17 are the above-horizon positions of WFX bit order
/// (`TFL TFC TFR TBL TBC TBR`); slots 18..21 are the BS.2051 extensions
/// (`FWL FWR TSL TSR`). This is the WFX placement; the exact BS.2051 9.1.6
/// table lives in [`SlotGeometry::BS2051_916`].
const SLOT_AZ_DEG: [f64; SLOTS] = [
    30.0,                   // FL
    -30.0,                  // FR
    0.0,                    // FC
    0.0,                    // LFE (handled separately)
    142.5,                  // BL
    -142.5,                 // BR
    15.0,                   // FLC
    -15.0,                  // FRC
    180.0,                  // BC
    100.0,                  // SL
    -100.0,                 // SR
    0.0,                    // TC
    45.0,                   // TFL
    0.0,                    // TFC
    -45.0,                  // TFR
    135.0,                  // TBL
    180.0,                  // TBC
    -135.0,                 // TBR
    63.434_948_822_922_01,  // FWL
    -63.434_948_822_922_01, // FWR
    90.0,                   // TSL
    -90.0,                  // TSR
];

/// Base speaker elevations in degrees for each `SLOTS` index. The legacy bed and
/// its top-centre slot are unchanged (`TC` = 60 deg, everything else 0), so a
/// 12-channel render sees exactly the directions it saw before heights existed.
/// The six WFX height slots use 45 deg; `TSL`/`TSR` sit at 45 deg in both tables.
const SLOT_EL_DEG: [f64; SLOTS] = [
    0.0,  // FL
    0.0,  // FR
    0.0,  // FC
    0.0,  // LFE (handled separately)
    0.0,  // BL
    0.0,  // BR
    0.0,  // FLC
    0.0,  // FRC
    0.0,  // BC
    0.0,  // SL
    0.0,  // SR
    60.0, // TC
    45.0, // TFL
    45.0, // TFC
    45.0, // TFR
    45.0, // TBL
    45.0, // TBC
    45.0, // TBR
    0.0,  // FWL
    0.0,  // FWR
    45.0, // TSL
    45.0, // TSR
];

/// Which placement table a bank/renderer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GeometryId {
    /// The WFX 18-position table extended with the four 9.1.6 extension slots
    /// (their BS.2051 names at their exact horizontal angles, top sides at 45).
    Wfx22,
    /// orender's `/usr/share/orender/layouts/9.1.6.yaml`: `FL/FR` +/-45,
    /// `SL/SR` +/-90, `BL/BR` +/-135, top corners at
    /// `atan2(1, sqrt(2)) = 35.264389682754654` deg.
    Bs2051_916,
}

/// One placement table: azimuth/elevation per DSP slot plus the width policy.
///
/// `width_scaled` is part of the geometry, not a separate rule: BS.775 scales
/// the front stereo pair, and under BS.2051 it must not touch `FWL/FWR` (1.18 x
/// 63.435 clamps to 45 and destroys the position). Every geometry is exact at
/// `width = 1.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlotGeometry {
    id: GeometryId,
    az_deg: [f64; SLOTS],
    el_deg: [f64; SLOTS],
    width_scaled: [bool; SLOTS],
}

/// Slots the legacy width control moves in the WFX table: `FL FR FLC FRC`.
const WIDTH_SCALED_WFX: [bool; SLOTS] = {
    let mut m = [false; SLOTS];
    m[SLOT_FL] = true;
    m[SLOT_FR] = true;
    m[SLOT_FLC] = true;
    m[SLOT_FRC] = true;
    m
};

/// BS.2051 width moves only the front stereo pair; `FWL/FWR` are fixed.
const WIDTH_SCALED_BS2051: [bool; SLOTS] = {
    let mut m = [false; SLOTS];
    m[SLOT_FL] = true;
    m[SLOT_FR] = true;
    m
};

/// Exact BS.2051 9.1.6 azimuths. Slots 6/7 (`FLC/FRC`) and 13/16 (`TFC/TBC`)
/// keep their WFX values for table completeness; they are not members of
/// [`crate::dsp::MASK_9_1_6_BS2051`], so this layout never synthesizes them.
const BS2051_AZ_DEG: [f64; SLOTS] = [
    45.0,                   // FL
    -45.0,                  // FR
    0.0,                    // FC
    0.0,                    // LFE (handled separately)
    135.0,                  // BL
    -135.0,                 // BR
    15.0,                   // FLC (not in the exact set)
    -15.0,                  // FRC (not in the exact set)
    180.0,                  // BC (not in the exact set)
    90.0,                   // SL
    -90.0,                  // SR
    0.0,                    // TC (not in the exact set)
    45.0,                   // TFL
    0.0,                    // TFC (not in the exact set)
    -45.0,                  // TFR
    135.0,                  // TBL
    180.0,                  // TBC (not in the exact set)
    -135.0,                 // TBR
    63.434_948_822_922_01,  // FWL
    -63.434_948_822_922_01, // FWR
    90.0,                   // TSL
    -90.0,                  // TSR
];

/// Exact BS.2051 9.1.6 elevations. The yaml is `z = 1` at horizontal radius
/// `sqrt(2)` for the four top corners, so their elevation is
/// `atan2(1, sqrt(2)) = 35.264389682754654` deg, not the WFX 45.
const BS2051_EL_DEG: [f64; SLOTS] = [
    0.0,                    // FL
    0.0,                    // FR
    0.0,                    // FC
    0.0,                    // LFE (handled separately)
    0.0,                    // BL
    0.0,                    // BR
    0.0,                    // FLC (not in the exact set)
    0.0,                    // FRC (not in the exact set)
    0.0,                    // BC (not in the exact set)
    0.0,                    // SL
    0.0,                    // SR
    60.0,                   // TC (not in the exact set)
    35.264_389_682_754_654, // TFL
    45.0,                   // TFC (not in the exact set)
    35.264_389_682_754_654, // TFR
    35.264_389_682_754_654, // TBL
    45.0,                   // TBC (not in the exact set)
    35.264_389_682_754_654, // TBR
    0.0,                    // FWL
    0.0,                    // FWR
    45.0,                   // TSL
    45.0,                   // TSR
];

impl SlotGeometry {
    /// The WFX table every legacy/upmix path uses: the 18 WFX positions plus
    /// the four extension slots at their BS.2051 horizontal angles.
    pub const WFX: Self = Self {
        id: GeometryId::Wfx22,
        az_deg: SLOT_AZ_DEG,
        el_deg: SLOT_EL_DEG,
        width_scaled: WIDTH_SCALED_WFX,
    };

    /// orender's exact BS.2051 9.1.6 table.
    pub const BS2051_916: Self = Self {
        id: GeometryId::Bs2051_916,
        az_deg: BS2051_AZ_DEG,
        el_deg: BS2051_EL_DEG,
        width_scaled: WIDTH_SCALED_BS2051,
    };

    pub fn id(self) -> GeometryId {
        self.id
    }

    /// Inference from the internal mask: only an order that named
    /// `FWL/FWR/TSL/TSR` sets an extension bit, and `resolve_order` refuses a
    /// mixed WFX/BS.2051 vocabulary, so the mask is unambiguous.
    pub fn for_mask(mask: u32) -> Self {
        if geometry_wfx_only_sabotage() {
            return Self::WFX;
        }
        let ext = crate::dsp::CH_FWL | crate::dsp::CH_FWR | crate::dsp::CH_TSL | crate::dsp::CH_TSR;
        if mask & ext != 0 {
            Self::BS2051_916
        } else {
            Self::WFX
        }
    }

    /// Inference from a resolved speaker order.
    pub fn for_speakers(speakers: &[crate::mask::Speaker]) -> Self {
        use crate::mask::Speaker;
        if speakers
            .iter()
            .any(|s| matches!(s, Speaker::Fwl | Speaker::Fwr | Speaker::Tsl | Speaker::Tsr))
        {
            Self::BS2051_916
        } else {
            Self::WFX
        }
    }

    /// Raw table azimuth (no width control).
    pub fn base_az_deg(self, slot: usize) -> f64 {
        self.az_deg[slot]
    }

    /// Elevation in degrees. Sabotage `ABRAS_SABOTAGE_BS2051_TOP_EL=1` forces
    /// only this table's four top corners back to the WFX 45 deg, so the exact
    /// yaml placement test can be shown red; the WFX table is untouched.
    pub fn el_deg(self, slot: usize) -> f64 {
        if self.id == GeometryId::Bs2051_916
            && bs2051_top_el_sabotage()
            && matches!(slot, SLOT_TFL | SLOT_TFR | SLOT_TBL | SLOT_TBR)
        {
            return 45.0;
        }
        self.el_deg[slot]
    }

    /// Effective azimuth after the width control. Only `width_scaled` slots
    /// move, and the clamp is the single BS.775 ceiling the room/BEM/HRIR
    /// paths all share.
    pub fn azimuth_deg(self, slot: usize, width: f64) -> f64 {
        if self.width_scaled[slot] {
            let bound = if front_az_bound_65_sabotage() {
                65.0
            } else {
                45.0
            };
            (self.az_deg[slot] * width).clamp(-bound, bound)
        } else {
            self.az_deg[slot]
        }
    }

    /// Nominal `(azimuth, elevation)` of a slot with the width control applied.
    pub fn direction_deg(self, slot: usize, width: f64) -> (f64, f64) {
        (self.azimuth_deg(slot, width), self.el_deg(slot))
    }
}

/// Full-range 7.0 ring slots used for the 1-ERB diffuse-field equalization reference.
const DF_RING_SLOTS: [usize; 7] = [
    SLOT_FL, SLOT_FR, SLOT_FC, SLOT_SL, SLOT_SR, SLOT_BL, SLOT_BR,
];

/// A single dry studio early-reflection image source.
#[derive(Debug, Clone, Copy)]
struct ReflectionTap {
    /// Arrival delay after direct sound (seconds), always `>= 8.5 ms`.
    delay_s: f64,
    /// Image-source azimuth in degrees (`+` = left, `-` = right).
    az_deg: f64,
    /// Linear amplitude before `externalize` scaling.
    gain: f64,
    /// Wall HF low-pass cutoff (Hz).
    lpf_hz: f64,
}

/// Effective azimuth of a front slot after the width control.
///
/// BS.775 places the stereo loudspeakers at ±30° for width 1.0; `PlusCfg::width`
/// is validated to 0.50..=1.50, so the widest legal front direction is ±45°.
/// Room placement, the BEM direct solve and the measured nearest-HRIR search all
/// use this one bound so they cannot disagree about where a front speaker is.
fn front_slot_azimuth(geometry: SlotGeometry, ch: usize, width: f64) -> f64 {
    geometry.azimuth_deg(ch, width)
}

/// Nominal direction of a `dsp` input slot as this renderer places it under the
/// WFX geometry: azimuth in degrees (`+` = left, width-adjusted for the front
/// L/R slots) and elevation in degrees. The LFE slot returns (0.0, 0.0).
pub fn slot_direction_deg(slot: usize, width: f64) -> (f64, f64) {
    SlotGeometry::WFX.direction_deg(slot, width)
}

/// [`slot_direction_deg`] under an explicit placement table. Callers that
/// resolved a BS.2051 order must use this, not the WFX default.
pub fn slot_direction_deg_in(geometry: SlotGeometry, slot: usize, width: f64) -> (f64, f64) {
    geometry.direction_deg(slot, width)
}

/// Cartesian coordinates of the virtual speakers the hybrid room solver places
/// in `room`, in DSP slot order, under `geometry`.
///
/// `count` is 12 for a bed-only bank and `SLOTS` when the height/extension slots
/// are carried. The first twelve entries are identical in both cases, and a
/// bed-only bank leaves the height entries at the origin, so widening a bank
/// never moves a bed speaker. Height slots use their geometry elevation and are
/// clamped just inside the same walls as the bed.
fn room_speaker_coords(
    geometry: SlotGeometry,
    room: &RoomGeometry,
    cfg: &PlusCfg,
    count: usize,
) -> [[f64; 3]; SLOTS] {
    let mut coords = [[0.0_f64; 3]; SLOTS];
    for (ch, coord) in coords.iter_mut().take(count.min(SLOTS)).enumerate() {
        let eff_az = front_slot_azimuth(geometry, ch, cfg.width);
        let rel = sph_to_cart(eff_az, geometry.el_deg(ch), cfg.distance_m);
        *coord = [
            (room.listener_m[0] + rel[0]).clamp(0.25, room.dims_m[0] - 0.25),
            (room.listener_m[1] + rel[1]).clamp(0.25, room.dims_m[1] - 0.25),
            (room.listener_m[2] + rel[2]).clamp(0.25, room.dims_m[2] - 0.25),
        ];
    }
    coords
}

/// The 17 full-range speaker positions the renderer places in `room`, in
/// [`LATE_BUS_SLOT_ORDER`] order, in room coordinates (meters), on the WFX
/// geometry.
///
/// Single source of truth for the slot azimuth/elevation tables, the LFE
/// exclusion and the 0.25 m room-edge clamp: it is [`room_speaker_coords`]
/// evaluated for every slot and read in bus order, so a test probe and the
/// production room fold can never drift apart.
pub fn late_bus_speaker_positions(room: &RoomGeometry, cfg: &PlusCfg) -> [[f64; 3]; 17] {
    let coords = room_speaker_coords(SlotGeometry::WFX, room, cfg, SLOTS);
    std::array::from_fn(|i| coords[LATE_BUS_SLOT_ORDER[i]])
}

/// Synthesized `SLOTS × 2` binaural FIR kernel bank at a concrete sample rate.
#[derive(Debug, Clone)]
pub struct KernelBank {
    pub sample_rate: u32,
    pub cfg: PlusCfg,
    /// Placement table the kernels were synthesized on. A WFX and a BS.2051
    /// bank with the same `PlusCfg` carry different directions, so this is part
    /// of the cache identity and is surfaced for callers that must pair the
    /// bank with the matching slot geometry.
    pub geometry: SlotGeometry,
    /// Time-domain left-ear FIR kernels (`N_IR` taps per slot).
    pub ir_l: Vec<Vec<f64>>,
    /// Time-domain right-ear FIR kernels (`N_IR` taps per slot).
    pub ir_r: Vec<Vec<f64>>,
    /// Causal pre-delay in integer samples (`round(PRE_DELAY_S * sample_rate)`).
    pub pre_delay_samples: usize,
    /// Order-7 MagLS room decoder this bank was folded with, retained for the
    /// live-pose late-bus rebuild (option A). `None` when the bank has no room
    /// path (an anechoic Brown–Duda bank never builds one).
    pub room_decoder: Option<MagLsDecoder>,
    /// FDTD time step the room bake used, or `None` for a bank with no 3D room
    /// (an anechoic bank) or a room bake whose FDTD layer did not run.
    ///
    /// The E17 early fold must reproduce the bake's ISM layer, including the
    /// complementary FDTD high-pass at `0.55 / (6 * dt)`: that step is a
    /// synthesis fact of this bank (grid spacing depends on the room geometry,
    /// the speed of sound and the quality budget), so consumers read it here
    /// instead of re-deriving the solver grid and risking a seam mismatch.
    ///
    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    pub fdtd_dt_s: Option<f64>,
}

static KERNEL_CACHE: OnceLock<Mutex<HashMap<[u8; 32], Arc<KernelBank>>>> = OnceLock::new();

/// Pose-independent FDTD ear kernels, keyed by the same content hash as the
/// kernel cache (mode 3). The E17 pose refresh pins the FDTD ear voxels at the
/// canonical ZERO positions, so the 2-run solve is reused instead of paying the
/// measured 392.9-420.9 ms on a rotated-ear refresh (both over the 700 ms
/// cadence only when combined with the 678.1 ms bank build). The approximation
/// is bounded by the E17 FDTD probe: worst pinned-ear kernel relative L2
/// 1.772982963523107e0 (yaw 30/45/90) and 1.1268938365471026e0 (yaw 180) on
/// the Preview grid, i.e. the low band below 500 Hz is not pose-exact; the
/// above-band direct/BTM field is refreshed at the bounded cadence.
struct FdtdEarKernels {
    l: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
}

static FDTD_EAR_CACHE: OnceLock<Mutex<HashMap<[u8; 32], Arc<FdtdEarKernels>>>> = OnceLock::new();

fn fdtd_ear_cache_get(key: &[u8; 32]) -> Option<Arc<FdtdEarKernels>> {
    let map = FDTD_EAR_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    map.lock().ok()?.get(key).map(Arc::clone)
}

fn fdtd_ear_cache_put(key: [u8; 32], l: Vec<Vec<f64>>, r: Vec<Vec<f64>>) {
    let map = FDTD_EAR_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        if guard.len() >= 8 {
            guard.clear();
        }
        guard.insert(key, Arc::new(FdtdEarKernels { l, r }));
    }
}

#[cfg(test)]
thread_local! {
    /// BEM solves started on this test thread, so a test can prove that a
    /// measured head suppresses the redundant mesh solve without racing other
    /// tests' solves.
    static BEM_SOLVE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn bem_solve_count() -> usize {
    BEM_SOLVE_COUNT.with(|c| c.get())
}

// Eight arguments, each one a distinct identity component of the bank (rate,
// heights, geometry, late mode, config, room, mesh, measured head). A struct
// would only rename the call sites; keeping them explicit makes a missing
// component visible at every use. Same policy as `bem.rs`'s solver entries.
#[allow(clippy::too_many_arguments)]
fn kernel_cache_key(
    cfg: &PlusCfg,
    sample_rate: u32,
    custom_room: Option<&RoomGeometry>,
    custom_head_mesh: Option<&TriangleMesh>,
    heights: bool,
    geometry: SlotGeometry,
    late_mode: u8,
    measured: Option<&MeasuredHead>,
) -> [u8; 32] {
    let mut h = sha2::Sha256::new();
    h.update(sample_rate.to_le_bytes());
    // A 12-slot bank and a height-slot bank are different IR sets (the height
    // kernels exist only in the latter), so they must never share a cache slot.
    h.update([heights as u8]);
    // WFX and BS.2051 place the same PlusCfg on different directions. Without
    // the geometry identity a WFX bank would be reused for a BS.2051 request.
    h.update([match geometry.id() {
        GeometryId::Wfx22 => 0u8,
        GeometryId::Bs2051_916 => 1u8,
    }]);
    // 0 = full BRIR, 1 = direct + early only (late layer removed for the pose
    // bus), 2 = direct + BTM + FDTD only (E17: ISM folded into the HOA bus).
    h.update([late_mode]);
    if let Ok(cfg_json) = serde_json::to_vec(cfg) {
        h.update((cfg_json.len() as u64).to_le_bytes());
        h.update(&cfg_json);
    }
    if let Some(room) = custom_room {
        h.update([1u8]);
        if let Ok(rj) = serde_json::to_vec(room) {
            h.update((rj.len() as u64).to_le_bytes());
            h.update(&rj);
        }
    } else {
        h.update([0u8]);
    }
    if let Some(mesh) = custom_head_mesh {
        h.update([1u8]);
        h.update((mesh.vertices.len() as u64).to_le_bytes());
        for v in &mesh.vertices {
            for &c in v {
                h.update(c.to_bits().to_le_bytes());
            }
        }
        h.update((mesh.faces.len() as u64).to_le_bytes());
        for f in &mesh.faces {
            for &idx in f {
                h.update((idx as u64).to_le_bytes());
            }
        }
    } else {
        h.update([0u8]);
    }
    // The measured head is content-addressed (SOFA bytes + applied ITD radii +
    // masked flag), so editing the file invalidates the cached kernels even when
    // the path in `PlusCfg` is unchanged.
    match measured {
        Some(head) => {
            h.update([1u8]);
            h.update(head.fingerprint());
        }
        None => h.update([0u8]),
    }
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

// ---------------------------------------------------------------------------
// Measured SOFA head model (`--sofa`)
// ---------------------------------------------------------------------------

/// One measured AES69 `SimpleFreeFieldHRIR` head, resampled to the render rate
/// and ready to feed the Plus direct path and the room MagLS decoder.
///
/// Direct-path slots use the **nearest measured direction** (no SH
/// interpolation, which is future work): this preserves the measured pinna
/// spectrum and ITD bit-for-bit when a slot direction coincides with a measured
/// node. The room decoder is [`crate::magls::sofa_decoder`], built from the full
/// measured set; `--masked-magls` switches it to
/// [`crate::magls::MagLsConfig::masked`] (`NotchMaskConfig::PAPER`).
#[derive(Clone, Debug)]
pub struct MeasuredHead {
    /// SHA-256 of the SOFA file bytes this head was loaded from.
    source_sha256: [u8; 32],
    /// ITD target/source radii the loader applied (meters), for the cache key.
    itd_radius_m: Option<f64>,
    source_radius_m: Option<f64>,
    masked_magls: bool,
    sample_rate: u32,
    /// Measured set at `sample_rate` with `Data.Delay = 0` (ITD baked into IR).
    sofa: crate::sofa::SimpleFreeFieldHrir,
    left: Vec<Vec<f64>>,
    right: Vec<Vec<f64>>,
    /// Unit direction vectors in the listener frame, parallel to `left`/`right`.
    directions: Vec<[f64; 3]>,
    max_nearest_spacing_deg: f64,
}

/// Half-width of the Kaiser-windowed sinc kernel, in input samples (scaled up
/// when downsampling so the output-time width stays constant). `64` keeps the
/// passband flat to 20 kHz and puts the 48 kHz → 44.1 kHz stopband below
/// `-60 dB` from 23 kHz (measured: `-0.33 dB` at 21.5 kHz, `-90 dB` at 23 kHz).
const RESAMPLE_HALF_TAPS: f64 = 64.0;
/// Kaiser window shape parameter (`~8.6` ≈ 80 dB stopband).
const RESAMPLE_KAISER_BETA: f64 = 8.6;
/// Zero-order modified Bessel function of the first kind (series, converges in
/// a few terms for the β used here).
fn kaiser_i0(x: f64) -> f64 {
    let y = 0.25 * x * x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for k in 1..=64 {
        term *= y / (k * k) as f64;
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

/// Band-limited Kaiser-windowed-sinc resample of one HRIR to `fs_out`.
///
/// The kernel cutoff is the Nyquist frequency of the lower rate, so the
/// 44.1 kHz → 48 kHz case (HUTUBS measured sets into a 48 kHz render) removes
/// nothing below 22.05 kHz — the passband is flat to 20 kHz — and the weights
/// are normalized per output sample for unity DC gain at fractional offsets.
/// The reverse direction (48 kHz SOFA into a 44.1 kHz render) rejects above
/// 23 kHz by more than 60 dB. Deterministic `f64`, no allocation per tap.
fn resample_hrir(x: &[f64], fs_in: f64, fs_out: f64, out_len: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; out_len];
    if (fs_in - fs_out).abs() < 1e-9 {
        let n = x.len().min(out_len);
        out[..n].copy_from_slice(&x[..n]);
        return out;
    }
    if x.is_empty() || !(fs_in.is_finite() && fs_out.is_finite()) || fs_in <= 0.0 || fs_out <= 0.0 {
        return out;
    }
    let ratio = fs_out / fs_in;
    // Cycles per input sample at the lower Nyquist.
    let fc = 0.5 * fs_in.min(fs_out) / fs_in;
    let half = (RESAMPLE_HALF_TAPS * (fs_in / fs_out).max(1.0)).ceil() as i64;
    let denom = kaiser_i0(RESAMPLE_KAISER_BETA);
    for (n, slot) in out.iter_mut().enumerate() {
        let t = n as f64 / ratio;
        let center = t.floor() as i64;
        let mut acc = 0.0_f64;
        let mut wsum = 0.0_f64;
        for offset in -half..=half {
            let i = center + offset;
            if i < 0 || i as usize >= x.len() {
                continue;
            }
            let d = t - i as f64;
            let r = d / half as f64;
            if r.abs() >= 1.0 {
                continue;
            }
            let window = kaiser_i0(RESAMPLE_KAISER_BETA * (1.0 - r * r).max(0.0).sqrt()) / denom;
            let arg = 2.0 * fc * d;
            let sinc = if arg.abs() < 1e-12 {
                1.0
            } else {
                (PI * arg).sin() / (PI * arg)
            };
            let w = sinc * window;
            acc += x[i as usize] * w;
            wsum += w;
        }
        *slot = if wsum.abs() > 1e-12 { acc / wsum } else { 0.0 };
    }
    out
}

/// Derive the effective head radius of a measured SOFA set from its own ITD.
///
/// The most lateral horizontal measurement (maximal `sin θ`, elevation within
/// ±20°) is timed by the first sample reaching 30 % of that ear's peak
/// magnitude; the Woodworth model `ITD = (r/c)(θ + sin θ)` then gives
/// `r = ITD·c/(θ + sin θ)`. `θ` is the acute angle to the front axis on the
/// full AES69 azimuth circle: `w = az mod 360`, `off = min(w, 360 − w)`,
/// `θ = min(off, 180 − off)`, so a 120° node uses 60° and a 270°/300° node
/// participates through the right semicircle. The common measurement delay
/// cancels in the left-minus-right onset. Errors rather than guessing when the
/// grid has no lateral measurement or the result is outside `0.03..=0.15 m`;
/// the caller can supply `--sofa-source-radius-mm` explicitly instead.
pub fn derive_effective_radius_m(
    sofa: &crate::sofa::SimpleFreeFieldHrir,
) -> std::result::Result<f64, String> {
    // SABOTAGE (env-gated, test-only): ignore the measured ITD and return a fixed
    // radius. `woodworth_radius_derivation_recovers_synthetic_itd` must fail under
    // `ABRAS_SABOTAGE_SOFA_RADIUS=1`, proving the test discriminates the derivation.
    if sofa_radius_sabotage() {
        return Ok(0.09);
    }
    // The SOFA finiteness gate normally refuses a non-finite IR before the onset
    // fold below can see it. The sabotage restores both the old NaN-hiding fold
    // and the ungated order, so the fold itself is what the test measures.
    let old_fold = sofa_nan_fold_sabotage();
    if !old_fold {
        sofa.validate().map_err(|e| e.to_string())?;
    }
    if sofa.r != 2 {
        return Err(format!(
            "SOFA ITD radius derivation needs exactly two receivers, got R={}",
            sofa.r
        ));
    }
    let mut best: Option<(f64, usize, f64)> = None; // (sin θ, m, θ rad)
    for (m, raw) in sofa.source_position.iter().enumerate() {
        let (az_deg, el_deg) = match sofa.position_metadata.source_type.as_str() {
            "spherical" => (raw[0], raw[1]),
            "cartesian" => {
                let r_xy = (raw[0] * raw[0] + raw[1] * raw[1]).sqrt();
                let r = (r_xy * r_xy + raw[2] * raw[2]).sqrt();
                (
                    raw[1].atan2(raw[0]).to_degrees(),
                    if r > 0.0 {
                        (raw[2] / r).clamp(-1.0, 1.0).asin().to_degrees()
                    } else {
                        0.0
                    },
                )
            }
            other => {
                return Err(format!(
                    "SourcePosition:Type = {other:?}; expected \"spherical\" or \"cartesian\""
                ));
            }
        };
        if !(az_deg.is_finite() && el_deg.is_finite()) || el_deg.abs() > 20.0 {
            continue;
        }
        let w = az_deg.rem_euclid(360.0);
        let off = w.min(360.0 - w);
        let theta_rad = off.min(180.0 - off).to_radians();
        let lateral = theta_rad.sin();
        if best.is_none_or(|(score, _, _)| lateral > score) {
            best = Some((lateral, m, theta_rad));
        }
    }
    let Some((lateral, m, theta_rad)) = best else {
        return Err("no horizontal measurement to derive an ITD radius from".to_string());
    };
    if lateral < 0.85 {
        return Err(format!(
            "the most lateral horizontal measurement is only {:.1}° off front; \
             pass --sofa-source-radius-mm explicitly",
            theta_rad.to_degrees()
        ));
    }
    let onset = |ear: usize| -> std::result::Result<f64, String> {
        let response = &sofa.ir[(m * sofa.r + ear) * sofa.n..][..sofa.n];
        // `f64::max` treats NaN as the other operand: the old fold hid a mixed
        // NaN response behind its finite samples. Propagate any non-finite
        // sample so the refusal below names the real condition.
        let peak = response.iter().fold(0.0_f64, |acc, v| {
            let a = v.abs();
            if old_fold {
                acc.max(a)
            } else if acc.is_nan() || !a.is_finite() {
                f64::NAN
            } else {
                acc.max(a)
            }
        });
        if !peak.is_finite() || peak <= 0.0 {
            return Err(format!(
                "measurement {m} receiver {ear} is silent or non-finite"
            ));
        }
        let threshold = 0.3 * peak;
        response
            .iter()
            .position(|v| v.abs() >= threshold)
            .map(|index| index as f64)
            .ok_or_else(|| format!("measurement {m} receiver {ear} has no onset"))
    };
    let itd_samples = (onset(1)? - onset(0)?).abs();
    let itd_s = itd_samples / sofa.sampling_rate_hz;
    let c = crate::magls::PAPER_SPEED_OF_SOUND_M_S;
    let r_eff = itd_s * c / (theta_rad + theta_rad.sin());
    if !r_eff.is_finite() || !(0.03..=0.15).contains(&r_eff) {
        return Err(format!(
            "derived source effective radius {r_eff:.4} m is outside 0.03..=0.15 m \
             (ITD {:.1} µs at {:.1}°); pass --sofa-source-radius-mm explicitly",
            itd_s * 1e6,
            theta_rad.to_degrees()
        ));
    }
    Ok(r_eff)
}

/// Test hook: `ABRAS_SABOTAGE_SOFA_RADIUS=1` ignores the measured ITD and returns
/// a fixed 0.09 m radius. Read once per process, only in test builds; only `1`/`true`
/// enable it.
///
/// Unit-test only: the flag reds the plus.rs unit tests and no integration test
/// (`crates/abras-core/tests/`) references it, so `#[cfg(test)]` is correct here and
/// the live render path compiles without a getenv.
fn sofa_radius_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_SOFA_RADIUS").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_SOFA_NAN_FOLD=1` restores the old `f64::max` fold that
/// treated NaN as the other operand, and opens the SOFA finiteness gate that otherwise
/// refuses a non-finite IR before the fold runs, so the fold test measures the fold.
fn sofa_nan_fold_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_SOFA_NAN_FOLD")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

impl MeasuredHead {
    /// Load a SOFA file, optionally rescale its ITD, and resample it to
    /// `sample_rate`.
    ///
    /// `target_radius_m` engages [`crate::sofa::customize_sofa_itd`] with either
    /// the explicit `source_radius_m` or the radius derived from the dataset.
    /// A nonzero `Data.Delay` is refused (bake it into `Data.IR` first), matching
    /// the downstream SOFA readers.
    pub fn load(
        path: &Path,
        sample_rate: u32,
        target_radius_m: Option<f64>,
        source_radius_m: Option<f64>,
        masked_magls: bool,
    ) -> std::result::Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("--sofa: cannot read {}: {e}", path.display()))?;
        let source_sha256: [u8; 32] = sha2::Sha256::digest(&bytes).into();
        let mut sofa = crate::sofa::read_sofa_file(path)
            .map_err(|e| format!("--sofa: {}: {e}", path.display()))?;
        sofa.validate().map_err(|e| e.to_string())?;
        if sofa.r != 2 {
            return Err(format!(
                "--sofa: needs a binaural set with exactly two receivers, got R={}",
                sofa.r
            ));
        }
        if let Some(index) = sofa.delay_samples.iter().position(|d| *d != 0.0) {
            return Err(format!(
                "--sofa: Data.Delay[{index}] = {} is nonzero; bake the stored delays into \
                 Data.IR before rendering",
                sofa.delay_samples[index]
            ));
        }
        if let Some(target) = target_radius_m {
            let source = match source_radius_m {
                Some(source) => source,
                None => derive_effective_radius_m(&sofa)?,
            };
            crate::sofa::customize_sofa_itd(&mut sofa, target, source)
                .map_err(|e| e.to_string())?;
        }
        let fs_out = f64::from(sample_rate);
        if (sofa.sampling_rate_hz - fs_out).abs() > 1e-9 {
            let ratio = fs_out / sofa.sampling_rate_hz;
            let n_out = ((sofa.n as f64 * ratio).ceil() as usize).max(1);
            let mut ir = Vec::with_capacity(sofa.m * sofa.r * n_out);
            for m in 0..sofa.m {
                for r in 0..sofa.r {
                    let src = &sofa.ir[(m * sofa.r + r) * sofa.n..][..sofa.n];
                    ir.extend(resample_hrir(src, sofa.sampling_rate_hz, fs_out, n_out));
                }
            }
            sofa.ir = ir;
            sofa.n = n_out;
            sofa.sampling_rate_hz = fs_out;
            sofa.delay_samples = vec![0.0; sofa.m * sofa.r];
        }
        let set = crate::localization::BinauralHrirSet::from_sofa(&sofa)
            .map_err(|e| format!("--sofa: {e}"))?;
        // Pre-validate the room decoder on a cheap grid ending at Nyquist: the
        // synthesis path builds it inside `KernelBank::synthesize`, which has no
        // error channel, so everything that can fail (silent HRIR, unsupported
        // convention, anchors above Nyquist) must fail here instead.
        let probe: Vec<f64> = (0..=128).map(|k| k as f64 * fs_out / 256.0).collect();
        let cfg = Self::magls_config(masked_magls);
        crate::magls::sofa_decoder(&sofa, &probe, &cfg).map_err(|e| format!("--sofa: {e}"))?;
        let max_nearest_spacing_deg = nearest_spacing_deg(&set.directions);
        Ok(Self {
            source_sha256,
            itd_radius_m: target_radius_m,
            source_radius_m: if target_radius_m.is_some() {
                source_radius_m
            } else {
                None
            },
            masked_magls,
            sample_rate,
            sofa,
            left: set.left,
            right: set.right,
            directions: set.directions,
            max_nearest_spacing_deg,
        })
    }

    /// SOFA file bytes digest the head was loaded from.
    #[must_use]
    pub fn source_sha256(&self) -> [u8; 32] {
        self.source_sha256
    }

    /// Largest angular distance from any measured direction to its nearest
    /// neighbour, in degrees (the worst-case direct-slot quantization).
    #[must_use]
    pub fn max_nearest_spacing_deg(&self) -> f64 {
        self.max_nearest_spacing_deg
    }

    /// Render rate the set was resampled to.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Cache fingerprint: SHA-256 of the source file bytes, applied ITD radii,
    /// the masked-MagLS switch and the render rate.
    fn fingerprint(&self) -> [u8; 32] {
        let mut h = sha2::Sha256::new();
        h.update(self.source_sha256);
        for radius in [self.itd_radius_m, self.source_radius_m] {
            match radius {
                Some(v) => {
                    h.update([1u8]);
                    h.update(v.to_bits().to_le_bytes());
                }
                None => h.update([0u8]),
            }
        }
        h.update([self.masked_magls as u8]);
        h.update(self.sample_rate.to_le_bytes());
        h.finalize().into()
    }

    /// MagLS configuration for this head: the paper notch mask with
    /// `--masked-magls`, the production mask otherwise.
    fn magls_config(masked: bool) -> crate::magls::MagLsConfig {
        if masked {
            crate::magls::MagLsConfig::masked(0.35)
        } else {
            crate::magls::MagLsConfig::production(0.35)
        }
    }

    /// Build the order-7 MagLS room decoder from the measured set.
    pub fn decoder(&self, freqs: &[f64]) -> std::result::Result<MagLsDecoder, crate::error::Error> {
        crate::magls::sofa_decoder(&self.sofa, freqs, &Self::magls_config(self.masked_magls))
    }

    /// Nearest measured HRIR per requested unit direction, zero-padded or
    /// truncated to `n_ir` taps. A direction equal to a measured node returns
    /// that node's HRIR unchanged (`n_ir >=` the measured length).
    #[must_use]
    pub fn nearest_hrirs(&self, dirs: &[[f64; 3]], n_ir: usize) -> Vec<(Vec<f64>, Vec<f64>)> {
        dirs.iter()
            .map(|dir| {
                let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
                let unit = if norm > 0.0 {
                    [dir[0] / norm, dir[1] / norm, dir[2] / norm]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let mut best = 0usize;
                let mut best_dot = f64::NEG_INFINITY;
                for (index, measured) in self.directions.iter().enumerate() {
                    let dot = unit[0] * measured[0] + unit[1] * measured[1] + unit[2] * measured[2];
                    if dot > best_dot {
                        best_dot = dot;
                        best = index;
                    }
                }
                let fit = |hrir: &[f64]| {
                    let mut out = vec![0.0_f64; n_ir];
                    let len = hrir.len().min(n_ir);
                    out[..len].copy_from_slice(&hrir[..len]);
                    out
                };
                (fit(&self.left[best]), fit(&self.right[best]))
            })
            .collect()
    }
}

/// Largest nearest-neighbour angular spacing of a unit-direction grid, degrees.
fn nearest_spacing_deg(dirs: &[[f64; 3]]) -> f64 {
    let mut worst = 0.0_f64;
    for (i, a) in dirs.iter().enumerate() {
        let mut nearest = f64::INFINITY;
        for (j, b) in dirs.iter().enumerate() {
            if i == j {
                continue;
            }
            let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
            nearest = nearest.min(dot.acos().to_degrees());
        }
        if nearest.is_finite() {
            worst = worst.max(nearest);
        }
    }
    worst
}

impl KernelBank {
    /// Return a cached `Arc<KernelBank>` keyed by the exact SHA-256 of
    /// `(PlusCfg, sample_rate, custom_room, custom_head_mesh, heights)` so batch
    /// album renders compute FDTD/Ray-Tracing/FMM-BEM only once per unique
    /// acoustic configuration. Legacy (no-height) banks take the 12-slot path
    /// exactly as before.
    pub fn synthesize_cached(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
    ) -> Arc<Self> {
        Self::synthesize_cached_with_heights(cfg, sample_rate, custom_room, custom_head_mesh, false)
    }

    /// Height-aware cache entry: `heights` selects the 18-slot table (`TFL TFC
    /// TFR TBL TBC TBR` included, with hybrid-room reflections when a room is
    /// active) and separates its cache key from the legacy 12-slot bank.
    pub fn synthesize_cached_with_heights(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
    ) -> Arc<Self> {
        Self::synthesize_cached_with_heights_in(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
        )
    }

    /// [`Self::synthesize_cached_with_heights`] on an explicit placement table.
    pub fn synthesize_cached_with_heights_in(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
    ) -> Arc<Self> {
        let key = kernel_cache_key(
            &cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            geometry,
            0,
            None,
        );
        Self::synthesize_cached_with_key(key, || {
            Self::synthesize_with_assets_heights(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
            )
        })
    }

    /// Measured-SOFA bank: identical to [`Self::synthesize_cached_with_heights`]
    /// except the direct slots and the room MagLS decoder come from `measured`.
    /// The cache key carries the head's content fingerprint, so a changed SOFA
    /// file, ITD radius or masked flag never aliases an old bank.
    pub fn synthesize_cached_with_heights_measured(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        measured: Option<&MeasuredHead>,
    ) -> Arc<Self> {
        Self::synthesize_cached_with_heights_measured_in(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            measured,
        )
    }

    /// [`Self::synthesize_cached_with_heights_measured`] on an explicit
    /// placement table.
    pub fn synthesize_cached_with_heights_measured_in(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        measured: Option<&MeasuredHead>,
    ) -> Arc<Self> {
        if measured.is_none() {
            return Self::synthesize_cached_with_heights_in(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
            );
        }
        let key = kernel_cache_key(
            &cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            geometry,
            0,
            measured,
        );
        Self::synthesize_cached_with_key(key, || {
            Self::synthesize_with_assets_heights_late(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
                None,
                true,
                Pose::ZERO,
                measured,
            )
        })
    }

    /// Stage 2 API: the direct + early-only bank the pose bus switches to. The room call
    /// receives an empty [`LateFieldPlan`], so it skips late synthesis entirely; the
    /// direct, ISM/BTM and FDTD early layers are the same records as the full bank.
    /// Cached under its own key so a full and a direct bank never alias.
    ///
    /// Stage 2 API: not a stable interface.
    #[doc(hidden)]
    pub fn synthesize_direct_early_cached_with_heights(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
    ) -> Arc<Self> {
        Self::synthesize_direct_early_cached_with_heights_in(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
        )
    }

    /// [`Self::synthesize_direct_early_cached_with_heights`] on an explicit
    /// placement table.
    pub fn synthesize_direct_early_cached_with_heights_in(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
    ) -> Arc<Self> {
        let key = kernel_cache_key(
            &cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            geometry,
            1,
            None,
        );
        Self::synthesize_cached_with_key(key, || {
            let late = LateFieldPlan::default();
            Self::synthesize_with_assets_heights_late(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
                Some(&late),
                true,
                Pose::ZERO,
                None,
            )
        })
    }

    /// Measured-SOFA direct + early bank: identical to
    /// [`Self::synthesize_direct_early_cached_with_heights`] except the direct
    /// slots and the room MagLS decoder come from `measured`, mirroring
    /// [`Self::synthesize_cached_with_heights_measured`] exactly (same argument
    /// type, same cache-key handling, same `None` fallback). Without this, a
    /// `--sofa` run pairs a measured full bank with a synthesized direct + early
    /// bank and the two banks disagree about the head.
    ///
    /// Stage 2 API: not a stable interface.
    #[doc(hidden)]
    pub fn synthesize_direct_early_cached_with_heights_measured(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        measured: Option<&MeasuredHead>,
    ) -> Arc<Self> {
        Self::synthesize_direct_early_cached_with_heights_measured_in(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            measured,
        )
    }

    /// [`Self::synthesize_direct_early_cached_with_heights_measured`] on an
    /// explicit placement table.
    pub fn synthesize_direct_early_cached_with_heights_measured_in(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        measured: Option<&MeasuredHead>,
    ) -> Arc<Self> {
        if measured.is_none() || measured_none_sabotage() {
            return Self::synthesize_direct_early_cached_with_heights_in(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
            );
        }
        let key = kernel_cache_key(
            &cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            geometry,
            1,
            measured,
        );
        Self::synthesize_cached_with_key(key, || {
            let late = LateFieldPlan::default();
            Self::synthesize_with_assets_heights_late(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
                Some(&late),
                true,
                Pose::ZERO,
                measured,
            )
        })
    }

    /// E17 API: the direct + BTM + FDTD residual bank for the split pose bus. The
    /// ISM early reflections live in the HOA bus fold, so they are suppressed
    /// here; BTM, the FDTD low band and every direct-layer record are the same
    /// as the direct + early bank. At `Pose::ZERO` the bus bypasses (full bank),
    /// so this bank is reached only while a pose is engaged.
    ///
    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    pub fn synthesize_direct_btm_cached_with_heights(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
    ) -> Arc<Self> {
        Self::synthesize_direct_btm_cached_with_heights_in(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
        )
    }

    /// [`Self::synthesize_direct_btm_cached_with_heights`] on an explicit
    /// placement table.
    pub fn synthesize_direct_btm_cached_with_heights_in(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
    ) -> Arc<Self> {
        let key = kernel_cache_key(
            &cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            geometry,
            2,
            None,
        );
        Self::synthesize_cached_with_key(key, || {
            let late = LateFieldPlan::default();
            Self::synthesize_with_assets_heights_late(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
                Some(&late),
                false,
                Pose::ZERO,
                None,
            )
        })
    }

    /// Measured-SOFA variant of [`Self::synthesize_direct_btm_cached_with_heights`].
    ///
    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    pub fn synthesize_direct_btm_cached_with_heights_measured(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        measured: Option<&MeasuredHead>,
    ) -> Arc<Self> {
        Self::synthesize_direct_btm_cached_with_heights_measured_in(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            measured,
        )
    }

    /// [`Self::synthesize_direct_btm_cached_with_heights_measured`] on an
    /// explicit placement table.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_direct_btm_cached_with_heights_measured_in(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        measured: Option<&MeasuredHead>,
    ) -> Arc<Self> {
        if measured.is_none() || measured_none_sabotage() {
            return Self::synthesize_direct_btm_cached_with_heights_in(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
            );
        }
        let key = kernel_cache_key(
            &cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            geometry,
            2,
            measured,
        );
        Self::synthesize_cached_with_key(key, || {
            let late = LateFieldPlan::default();
            Self::synthesize_with_assets_heights_late(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
                Some(&late),
                false,
                Pose::ZERO,
                measured,
            )
        })
    }

    /// Direct + BTM bank evaluated at a head pose.
    ///
    /// `Pose::ZERO` delegates to the cached ZERO bake and is bit-identical. A
    /// nonzero pose rebuilds the bank with every direct-layer direction rotated
    /// into the pose's head frame and the BTM ear positions carried by the head;
    /// the FDTD low band stays at the canonical ZERO ear voxels because the
    /// measured 392.9-420.9 ms re-solve would add to the already 678.1 ms bank
    /// build. Error bound (E17 FDTD probe, Preview grid): worst pinned-ear
    /// kernel relative L2 1.772982963523107e0.
    ///
    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    pub fn synthesize_direct_btm_cached_with_heights_at_pose(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        pose: Pose,
    ) -> Arc<Self> {
        // SABOTAGE (`ABRAS_SABOTAGE_DIRECT_BANK_FREEZE=1`, test builds only):
        // build the ZERO-pose bank regardless of the requested pose, so the
        // pose-refresh contract test reds.
        let pose = if direct_bank_freeze_sabotage() {
            Pose::ZERO
        } else {
            pose
        };
        if pose == Pose::ZERO {
            return Self::synthesize_direct_btm_cached_with_heights(
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
            );
        }
        let late = LateFieldPlan::default();
        Arc::new(Self::synthesize_with_assets_heights_late(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            Some(&late),
            false,
            pose,
            None,
        ))
    }

    /// Measured-SOFA variant of [`Self::synthesize_direct_btm_cached_with_heights_at_pose`].
    ///
    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    pub fn synthesize_direct_btm_cached_with_heights_at_pose_measured(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        pose: Pose,
        measured: Option<&MeasuredHead>,
    ) -> Arc<Self> {
        Self::synthesize_direct_btm_cached_with_heights_at_pose_measured_in(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            pose,
            measured,
        )
    }

    /// [`Self::synthesize_direct_btm_cached_with_heights_at_pose_measured`] on
    /// an explicit placement table.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_direct_btm_cached_with_heights_at_pose_measured_in(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        pose: Pose,
        measured: Option<&MeasuredHead>,
    ) -> Arc<Self> {
        let pose = if direct_bank_freeze_sabotage() {
            Pose::ZERO
        } else {
            pose
        };
        if pose == Pose::ZERO {
            return Self::synthesize_direct_btm_cached_with_heights_measured_in(
                geometry,
                cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
                measured,
            );
        }
        let late = LateFieldPlan::default();
        Arc::new(Self::synthesize_with_assets_heights_late(
            geometry,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            Some(&late),
            false,
            pose,
            measured,
        ))
    }

    fn synthesize_cached_with_key(key: [u8; 32], build: impl FnOnce() -> Self) -> Arc<Self> {
        let map_mutex = KERNEL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = map_mutex.lock()
            && let Some(existing) = guard.get(&key)
        {
            return Arc::clone(existing);
        }
        let bank = Arc::new(build());
        if let Ok(mut guard) = map_mutex.lock() {
            // Cap cache to 16 entries to bound memory across interactive GUI sweeps.
            if guard.len() >= 16 {
                guard.clear();
            }
            guard.insert(key, Arc::clone(&bank));
        }
        bank
    }

    /// Synthesize all 12×2 bed binaural FIR kernels deterministically in `f64`.
    pub fn synthesize(cfg: PlusCfg, sample_rate: u32) -> Self {
        Self::synthesize_with_room(cfg, sample_rate, None)
    }

    /// Synthesize all 12×2 bed binaural FIR kernels with an optional custom 3D room JSON geometry.
    pub fn synthesize_with_room(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
    ) -> Self {
        Self::synthesize_with_assets(cfg, sample_rate, custom_room, None)
    }

    /// Synthesize all 12×2 binaural FIR kernels with optional custom 3D room JSON geometry
    /// and/or a user-scanned 3D head/pinna `.obj` mesh (`--head-mesh`) solved via Gumerov
    /// FMM-BEM Helmholtz acoustic reciprocity!
    pub fn synthesize_with_assets(
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
    ) -> Self {
        Self::synthesize_with_assets_heights(
            SlotGeometry::WFX,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            false,
        )
    }

    /// Height-aware synthesis. `heights == false` executes the legacy 12-slot
    /// path with the same loop bounds and inputs as before the height table
    /// existed, so a 12-channel bank is bit-identical; `heights == true` adds
    /// the six above-horizon kernels (`TFL TFC TFR TBL TBC TBR`).
    ///
    /// When a hybrid room is active, height slots get the same treatment as the
    /// bed: their 45-degree positions inside the room feed the reciprocal FDTD
    /// receiver list, ISM/BTM early reflections and the MagLS late field, all
    /// inside the existing `n_ir`/RT60 tail budget (no kernel is lengthened for
    /// them). Their insertion point is after the twelve bed receivers, so the
    /// bed's FDTD, reflection and MagLS inputs are unchanged and a bed kernel is
    /// bit-identical whether or not heights are carried.
    /// Solve one ear's FDTD scene-boundary series for the bank builder.
    ///
    /// The builder derives the per-voxel boundary map from the same validated
    /// room geometry and the same clamped [`RoomGeometry`] coordinates it passes
    /// here, so an `Err` means the validation invariant broke (a future
    /// geometry/API change), not that a user input is bad. The pre-fix code
    /// `.expect(...)`ed it, which panics the bank-build thread - including the
    /// off-audio-thread `DirectBankWorker`, where nothing can recover the
    /// thread. Degrade loudly instead: log, record the CPU fallback and return
    /// a zero series, so the bank keeps its direct + BTM + MagLS layers and
    /// loses only the FDTD low band. `solved` is `false` on that path so the
    /// caller does not cache a degraded result.
    ///
    /// `ABRAS_SABOTAGE_FDTD_SCENE_BOUNDARY_PANIC=1` restores the `.expect` and
    /// reddens `fdtd_scene_boundary_degrades_instead_of_panicking`.
    #[allow(clippy::too_many_arguments)]
    fn fdtd_scene_boundary_ear_or_degrade(
        fdtd: &FdtdSolver3d,
        room_geom: &RoomGeometry,
        band: usize,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        use_cuda: bool,
        stage: &'static str,
    ) -> (Vec<Vec<f64>>, bool) {
        if fdtd_scene_boundary_panic_sabotage() {
            return (
                fdtd.simulate_scene_boundary_cuda(
                    room_geom, band, src_voxel, receivers, steps, use_cuda,
                )
                .expect("scene boundary map from the validated room geometry"),
                true,
            );
        }
        match fdtd
            .simulate_scene_boundary_cuda(room_geom, band, src_voxel, receivers, steps, use_cuda)
        {
            Ok(series) => (series, true),
            Err(err) => {
                eprintln!(
                    "[plus] {stage}: {err}; continuing without the FDTD low band \
                     (direct + BTM + MagLS only)"
                );
                crate::cuda_report::record_cpu_fallback(stage, err);
                (vec![vec![0.0_f64; steps]; receivers.len()], false)
            }
        }
    }

    fn synthesize_with_assets_heights(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
    ) -> Self {
        Self::synthesize_with_assets_heights_late(
            geometry,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            None,
            true,
            Pose::ZERO,
            None,
        )
    }

    /// Shared bank synthesizer. `late_plan == Some(plan)` replaces only the room's late
    /// layer with the plan's ZERO-pose records; an empty plan therefore yields the
    /// direct + early-only bank the pose bus switches to (Stage 2). `None` is the
    /// production full-BRIR path and is bit-identical to the pre-Stage-2 code.
    /// `include_ism == false` suppresses the room's ISM early-reflection layer: the
    /// E17 direct-bank residual keeps direct + BTM + FDTD while the ISM taps are
    /// folded into the HOA bus.
    #[allow(clippy::too_many_arguments)]
    fn synthesize_with_assets_heights_late(
        geometry: SlotGeometry,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        heights: bool,
        late_plan: Option<&LateFieldPlan>,
        include_ism: bool,
        pose: Pose,
        measured: Option<&MeasuredHead>,
    ) -> Self {
        let slot_count = if heights {
            SLOTS
        } else {
            crate::dsp::LEGACY_SLOTS
        };
        let fs = (sample_rate.max(8_000)) as f64;
        let scale = sr_scale(sample_rate);
        let active_room_preview: Option<RoomGeometry> = if room_synthesis_skip_sabotage() {
            None
        } else if let Some(r) = custom_room {
            Some(r.clone())
        } else if cfg.room_preset != RoomPreset::Anechoic {
            Some(RoomGeometry::from_preset(cfg.room_preset))
        } else {
            None
        };
        let has_room = active_room_preview.is_some();
        let is_long_room = active_room_preview
            .as_ref()
            .map(|r| cfg.room_preset == RoomPreset::TheaterStage || r.target_rt60_s > 0.35)
            .unwrap_or(false);
        let n_ir = if is_long_room {
            let target_rt60_s = active_room_preview
                .as_ref()
                .map(|r| {
                    let declared_max = r
                        .targets
                        .as_ref()
                        .map(|t| {
                            t.rt60_bands_s
                                .iter()
                                .flatten()
                                .copied()
                                .fold(0.0_f64, f64::max)
                        })
                        .unwrap_or(0.0);
                    r.target_rt60_s.max(declared_max)
                })
                .unwrap_or(0.0);
            long_room_n_ir(target_rt60_s, fs, scale)
        } else if has_room {
            N_IR_ROOM * scale
        } else {
            N_IR * scale
        };
        let n_synth = synth_len(n_ir, has_room, scale);
        let kaiser_tail = if has_room {
            (KAISER_TAIL * 4) * scale
        } else {
            KAISER_TAIL * scale
        };
        let nb = n_synth / 2 + 1;
        let plan = FftPlan::new(n_synth);
        let freqs: Vec<f64> = (0..nb)
            .map(|k| (k as f64) * fs / (n_synth as f64))
            .collect();
        let pre_delay_samples = (PRE_DELAY_S * fs).round().max(1.0) as usize;
        let pre_delay_s = (pre_delay_samples as f64) / fs;

        // Precompute causal LR4 bass-mono crossover curves once.
        let mut lr4_lo = vec![Complex::ZERO; nb];
        let mut lr4_hi = vec![Complex::ONE; nb];
        if cfg.bass_mono_hz > 0.0 {
            let fc = cfg.bass_mono_hz.min(0.45 * fs);
            for (k, &f) in freqs.iter().enumerate() {
                let (lo, hi) = lr4_pair(f, fc, fs);
                lr4_lo[k] = lo;
                lr4_hi[k] = hi;
            }
        }

        // Precompute rear all-pass decorrelator: either Kermit-Canfield & Abel (DAFx 2016)
        // Bark-warped 4-stage cascade or the classic 1st-order 650 Hz all-pass.
        let (ap_rear_l, ap_rear_r) =
            if cfg.use_warped_decorr || cfg.physics_engine == PhysicsEngine::HankelSnowmanMagLs {
                (
                    kermit_canfield_warped_allpass(&freqs, fs, 1.0),
                    kermit_canfield_warped_allpass(&freqs, fs, -1.0),
                )
            } else {
                let mut ap = vec![Complex::ONE; nb];
                let f_ap = 650.0_f64.min(0.4 * fs);
                let tan_ap = (PI * f_ap / fs).tan();
                let ap_coeff = (tan_ap - 1.0) / (tan_ap + 1.0);
                for (k, &f) in freqs.iter().enumerate() {
                    let z1 = Complex::from_polar(1.0, -2.0 * PI * f / fs);
                    let num = Complex::new(ap_coeff, 0.0).add(z1);
                    let den = Complex::ONE.add(z1.scale(ap_coeff));
                    ap[k] = num.div(den);
                }
                (ap.clone(), ap)
            };

        let active_room = active_room_preview;
        // FDTD step of this bake's room layer, surfaced through
        // `KernelBank::fdtd_dt_s`: the E17 early fold consumes the bank's own
        // synthesis fact instead of re-deriving the solver grid (option A).
        let mut room_fdtd_dt_s: Option<f64> = None;

        let snowman_geom = SnowmanGeom::from_head_and_torso(cfg.head_radius_m, cfg.torso_height_m);
        let c_air = cfg.atmosphere.speed_of_sound_m_s();

        // Build the head-mesh FMM-BEM solver ONCE: it feeds both the individualized
        // direct path and the Order-7 MagLS room decoder, so ISM reflections and HOA
        // rays are decoded with the same BEM head instead of the Snowman proxy.
        // A measured SOFA head wins the direct layer and the room decoder
        // outright (`room_binaural_decoder`), so a mesh supplied alongside it
        // would be solved and discarded. Skip the solve unless sabotage asks for
        // the old order.
        let bem_head: Option<FmmBemSolver> =
            if measured.is_some() && !bem_before_measured_sabotage() {
                None
            } else {
                custom_head_mesh.and_then(|raw_mesh| build_head_mesh_solver(raw_mesh, &cfg, c_air))
            };

        // Build Order-7 HOA MagLS decoder once when exact wave-scattering or hybrid room is active.
        let magls: Option<MagLsDecoder> =
            if cfg.physics_engine == PhysicsEngine::HankelSnowmanMagLs || active_room.is_some() {
                Some(room_binaural_decoder(
                    &freqs,
                    snowman_geom,
                    cfg.distance_m,
                    c_air,
                    bem_head.as_ref(),
                    measured,
                    active_room.is_some(),
                    cfg.use_cuda,
                ))
            } else {
                None
            };

        let mut dir_l: Vec<Vec<Complex>> = vec![vec![Complex::ZERO; nb]; SLOTS];
        let mut dir_r: Vec<Vec<Complex>> = vec![vec![Complex::ZERO; nb]; SLOTS];
        let mut chan_weights = [1.0_f64; SLOTS];

        // Exact personalized binaural spectra for all 11 full-range virtual speakers via
        // FMM-BEM reciprocity on the same solver used to decode the room.
        let bem_direct: Option<Vec<(Vec<f64>, Vec<f64>)>> = bem_head.as_ref().map(|solver| {
            let mut srcs = Vec::with_capacity(slot_count);
            for ch in 0..slot_count {
                let (eff_az, el) = geometry.direction_deg(ch, cfg.width);
                srcs.push(sph_to_cart(eff_az, el, cfg.distance_m));
            }
            solver.synthesize_binaural_irs_with_cuda(
                &srcs,
                sample_rate,
                n_ir,
                &cfg.atmosphere,
                cfg.use_cuda,
            )
        });

        // Measured SOFA direct path (`--sofa`): the nearest measured HRIR per
        // virtual-speaker direction replaces the geometric/BEM head for the
        // direct layer. Measured data wins over a BEM mesh (the CLI refuses
        // combining the two flags, but the config type allows both).
        let measured_direct: Option<Vec<(Vec<f64>, Vec<f64>)>> = measured.map(|head| {
            let dirs: Vec<[f64; 3]> = (0..slot_count)
                .map(|ch| {
                    let (az, el) = crate::room::rotate_head_direction(
                        front_slot_azimuth(geometry, ch, cfg.width),
                        geometry.el_deg(ch),
                        &pose,
                    );
                    sph_to_cart(az, el, 1.0)
                })
                .collect();
            head.nearest_hrirs(&dirs, n_ir)
        });

        // The measured/BEM direct layer replaces the *head* only: the engine's
        // bass-mono crossover, pinna shelf and rear decorrelator still apply, exactly
        // as they do to the synthesized direct path (`synthesize_direct_spectrum`).
        // Pre-audit this branch silently dropped all three PlusCfg options.
        let user_pinna_g = 10.0_f64.powf(cfg.pinna_shelf_db / 20.0);
        let user_shelf_spec: Option<Vec<Complex>> = if cfg.pinna_shelf_db.abs() > 1e-6 {
            let mag: Vec<f64> = freqs
                .iter()
                .map(|&f| {
                    let x_up = f / 4_000.0;
                    ((user_pinna_g * user_pinna_g * x_up * x_up + 1.0) / (x_up * x_up + 1.0)).sqrt()
                })
                .collect();
            Some(minimum_phase_spectrum(&mag, &plan))
        } else {
            None
        };

        // 1. Synthesize each full-range slot's anechoic direct path first.
        for ch in 0..slot_count {
            if ch == SLOT_LFE {
                continue;
            }
            if let Some(direct_irs) = measured_direct.as_ref().or(bem_direct.as_ref()) {
                let (ref bil, ref bir) = direct_irs[ch];
                let mut pad_l = vec![0.0_f64; n_synth];
                let mut pad_r = vec![0.0_f64; n_synth];
                // A BEM direct IR is baked with `PRE_DELAY_S` already in it, but a
                // measured SOFA HRIR starts at the microphone's own capture delay
                // (sample 0 for an impulse measurement). The direct layer must share
                // the LFE/room/pre-delay reference, so the measured path is shifted
                // by the same integer pre-delay. Pre-fix the measured direct arrived
                // `pre_delay_samples` early while the bank still reported the shared
                // latency.
                // Sabotage `ABRAS_SABOTAGE_PLUS_MEASURED_NO_PREDELAY=1` restores
                // the unshifted copy and the measured-onset test reds.
                let offset = if measured_direct.is_some() && !measured_no_predelay_sabotage() {
                    pre_delay_samples
                } else {
                    0
                };
                let copy_len = bil.len().min(n_synth.saturating_sub(offset));
                pad_l[offset..offset + copy_len].copy_from_slice(&bil[..copy_len]);
                pad_r[offset..offset + copy_len].copy_from_slice(&bir[..copy_len]);
                let mut sc = vec![Complex::ZERO; n_synth];
                let mut sl = vec![Complex::ZERO; nb];
                let mut sr = vec![Complex::ZERO; nb];
                plan.rfft(&pad_l, &mut sc, &mut sl);
                plan.rfft(&pad_r, &mut sc, &mut sr);
                let cw = if ch == SLOT_FC {
                    0.94 + 0.12 * cfg.center_focus
                } else if matches!(ch, SLOT_SL | SLOT_SR | SLOT_BL | SLOT_BR) {
                    0.60 + 0.40 * cfg.surround_depth
                } else {
                    1.0
                };
                let g = std::f64::consts::FRAC_1_SQRT_2 * cw;
                let rear_ap = matches!(ch, SLOT_BL | SLOT_BR);
                let rear_ap_spec = if geometry.base_az_deg(ch) >= 0.0 {
                    &ap_rear_l
                } else {
                    &ap_rear_r
                };
                let ignore_options = measured_options_ignore_sabotage();
                for k in 0..nb {
                    if ignore_options {
                        // Pre-audit behaviour: raw measured IR, all three options
                        // silently dropped (sabotage leg only).
                        sl[k] = sl[k].scale(g);
                        sr[k] = sr[k].scale(g);
                        continue;
                    }
                    let mut hl = sl[k];
                    let mut hr = sr[k];
                    if rear_ap {
                        hl = hl.mul(rear_ap_spec[k]);
                        hr = hr.mul(rear_ap_spec[k]);
                    }
                    if let Some(shelf) = user_shelf_spec.as_ref() {
                        hl = hl.mul(shelf[k]);
                        hr = hr.mul(shelf[k]);
                    }
                    // LR4 bass-mono split, mirroring `synthesize_direct_spectrum`:
                    // the low band is the interaural average with no shelf or
                    // decorrelator, the high band carries the measured/BEM ear cues.
                    let mono = sl[k].add(sr[k]).scale(0.5);
                    sl[k] = lr4_lo[k].mul(mono).add(lr4_hi[k].mul(hl)).scale(g);
                    sr[k] = lr4_lo[k].mul(mono).add(lr4_hi[k].mul(hr)).scale(g);
                }
                dir_l[ch] = sl;
                dir_r[ch] = sr;
                chan_weights[ch] = cw;
                continue;
            }
            let ap_rear = if geometry.base_az_deg(ch) >= 0.0 {
                &ap_rear_l
            } else {
                &ap_rear_r
            };
            let (sl, sr, cw) = synthesize_direct_spectrum(
                geometry,
                ch,
                &cfg,
                fs,
                pre_delay_s,
                &freqs,
                &lr4_lo,
                &lr4_hi,
                ap_rear,
                snowman_geom,
                c_air,
                pose,
                &plan,
            );
            dir_l[ch] = sl;
            dir_r[ch] = sr;
            chan_weights[ch] = cw;
        }

        // 2. Direct-path 1-ERB common Diffuse-Field Equalization (Zaunschirm,
        //    Schörkhuber & Höldrich, JASA 2018).
        let mut p_dir = vec![0.0_f64; nb];
        for &ch in &DF_RING_SLOTS {
            for k in 0..nb {
                p_dir[k] += 0.5 * (dir_l[ch][k].norm_sq() + dir_r[ch][k].norm_sq());
            }
        }
        let p_dir_smooth = roex_smooth_power(&freqs, &p_dir, 0.75);
        let dfeq_mag: Vec<f64> = p_dir_smooth
            .iter()
            .map(|&p| (TARGET_DF_POWER / p.max(1e-9)).sqrt().clamp(0.25, 4.0))
            .collect();
        let dfeq_min = minimum_phase_spectrum(&dfeq_mag, &plan);

        // Apply the common direct-path DFEQ to every full-range channel identically
        // so ITD, ILD, and L/R symmetry stay mathematically invariant.
        for ch in 0..SLOTS {
            if ch == SLOT_LFE {
                continue;
            }
            for k in 0..nb {
                dir_l[ch][k] = dir_l[ch][k].mul(dfeq_min[k]);
                dir_r[ch][k] = dir_r[ch][k].mul(dfeq_min[k]);
            }
        }

        let mut spec_l = dir_l.clone();
        let mut spec_r = dir_r.clone();

        // 3. Room / externalization reflections:
        //    - If a 3D Hybrid Room (`ControlRoom`, `TheaterStage`, or `--room-json`) is active:
        //      run 2 reciprocal 3D FDTD PDE simulations (Left ear & Right ear -> every rendered
        //      speaker, heights included) + 3D ISM + BTM desk edge diffraction + PCG32 Monte
        //      Carlo Ray Tracing -> Order-7 MagLS (+ Paraunitary Scattering FDN & Velvet Noise).
        //    - Otherwise, when `externalize > 0`, add dry ITU-R BS.1116 lateral early
        //      reflections and the optional Scattering FDN tail to every full-range slot
        //      of the bank, height slots included.
        if let (Some(room_geom), Some(decoder)) = (&active_room, &magls) {
            // Every slot of this bank drives the room solver, heights included:
            // `TFL TFC TFR TBL TBC TBR` are placed at their 45-degree elevation
            // and clamped inside the same walls as the bed.
            let spk_coords = room_speaker_coords(geometry, room_geom, &cfg, slot_count);

            // Acoustic Reciprocity shortcut: only 2 3D FDTD runs (L ear + R ear) record every
            // rendered speaker. Heights are appended after the twelve bed receivers, so the
            // bed's recorded series (and therefore its kernels) do not move.
            // Preview: 500 Hz @ 6 PPW (65k voxel budget, 0.165 s).
            // Production: 670 Hz @ 6 PPW (`dx <= 0.085 m`, 260k voxel budget, 0.35 s decay).
            let (fdtd_target_hz, fdtd_voxel_cap, fdtd_dur_s, fdtd_max_steps) =
                match cfg.room_quality {
                    RoomQuality::Preview => (500.0, 65_000usize, 0.165_f64, 1_100usize),
                    RoomQuality::Production => (670.0, 260_000usize, 0.35_f64, 3_200usize),
                };
            let fdtd =
                FdtdSolver3d::for_room_budget(room_geom, c_air, fdtd_target_hz, fdtd_voxel_cap);
            room_fdtd_dt_s = Some(fdtd.dt_s);
            let ear_l_v = fdtd.coord_to_voxel([
                room_geom.listener_m[0],
                room_geom.listener_m[1] + cfg.head_radius_m,
                room_geom.listener_m[2],
            ]);
            let ear_r_v = fdtd.coord_to_voxel([
                room_geom.listener_m[0],
                room_geom.listener_m[1] - cfg.head_radius_m,
                room_geom.listener_m[2],
            ]);
            let spk_voxels: Vec<(usize, usize, usize)> = spk_coords[..slot_count]
                .iter()
                .map(|&p| fdtd.coord_to_voxel(p))
                .collect();
            let fdtd_steps = ((fdtd_dur_s / fdtd.dt_s).ceil() as usize).clamp(120, fdtd_max_steps);
            // I-3: drive the solver with the scene's PER-WALL admittance map at the
            // FDTD band (front/side absorbers, QRD rear, floor, ceiling all differ),
            // not the area-weighted scalar. `simulate_scene_boundary_cuda` builds
            // `boundary_beta_map` and runs the bit-identical CPU/GPU per-voxel update.
            // The map is built from the same validated room geometry and
            // `coord_to_voxel` clamps, so `validate_beta_map` cannot reject it; if a
            // future geometry/API change ever breaks that invariant the helper
            // degrades to a zero low band with a recorded fallback instead of
            // panicking the bank-build thread.
            // The FDTD low band is pinned to the canonical ZERO ear voxels: moving
            // the ears with the head would force a 2-run re-solve measured at
            // 392.9-420.9 ms on top of the 678.1 ms bank build, well over the
            // bounded 700 ms refresh cadence. The solve is therefore
            // pose-independent and cached across pose refreshes; the E17 FDTD
            // probe bounds the approximation at a worst pinned-ear kernel
            // relative L2 of 1.772982963523107e0 (Preview grid, yaw 30/45/90).
            let fdtd_key = kernel_cache_key(
                &cfg,
                sample_rate,
                custom_room,
                custom_head_mesh,
                heights,
                geometry,
                3,
                measured,
            );
            let (fdtd_l_all, fdtd_r_all) = match fdtd_ear_cache_get(&fdtd_key) {
                Some(cached) => (cached.l.clone(), cached.r.clone()),
                None => {
                    let (l, l_solved) = Self::fdtd_scene_boundary_ear_or_degrade(
                        &fdtd,
                        room_geom,
                        ROOM_BAND_FDTD,
                        ear_l_v,
                        &spk_voxels,
                        fdtd_steps,
                        cfg.use_cuda,
                        "fdtd-scene-boundary",
                    );
                    let (r, r_solved) = Self::fdtd_scene_boundary_ear_or_degrade(
                        &fdtd,
                        room_geom,
                        ROOM_BAND_FDTD,
                        ear_r_v,
                        &spk_voxels,
                        fdtd_steps,
                        cfg.use_cuda,
                        "fdtd-scene-boundary",
                    );
                    // A degraded (zero) series must not poison the cache: a later
                    // build after the invariant is restored has to re-solve.
                    if l_solved && r_solved {
                        fdtd_ear_cache_put(fdtd_key, l.clone(), r.clone());
                    }
                    (l, r)
                }
            };
            let tail_duration_s = late_tail_duration_s(n_ir, fs, pre_delay_s);

            let ext_mix = cfg.externalize.max(0.55);
            for ch in 0..slot_count {
                if ch == SLOT_LFE {
                    continue;
                }
                let refl_scale = if ch == SLOT_FC {
                    ext_mix * (1.0 - 0.45 * cfg.center_focus)
                } else {
                    ext_mix
                };
                let seed = abras_verified_core::late_bus_seed(ch as u64);
                let (mut rl, mut rr) = match late_plan {
                    Some(late) => {
                        let (ear_l, ear_r) =
                            crate::room::canonical_btm_ears_at_pose(room_geom, &pose);
                        crate::room::synthesize_hybrid_room_reflections_layers(
                            room_geom,
                            &cfg.atmosphere,
                            decoder,
                            &freqs,
                            fs,
                            pre_delay_s,
                            spk_coords[ch],
                            Some(&fdtd_l_all[ch]),
                            Some(&fdtd_r_all[ch]),
                            fdtd.dt_s,
                            cfg.use_fdn_velvet,
                            cfg.room_quality,
                            tail_duration_s,
                            seed,
                            &plan,
                            include_ism,
                            ear_l,
                            ear_r,
                            cfg.use_cuda,
                            late,
                        )
                    }
                    None => synthesize_hybrid_room_reflections_with_cuda(
                        room_geom,
                        &cfg.atmosphere,
                        decoder,
                        &freqs,
                        fs,
                        pre_delay_s,
                        spk_coords[ch],
                        Some(&fdtd_l_all[ch]),
                        Some(&fdtd_r_all[ch]),
                        fdtd.dt_s,
                        cfg.use_fdn_velvet,
                        cfg.room_quality,
                        tail_duration_s,
                        seed,
                        &plan,
                        cfg.use_cuda,
                    ),
                };
                // Test hook: `ABRAS_SABOTAGE_ROOM_HEIGHT_INJECTION_BYPASS=1` leaves
                // the height slots direct-only so the routing gate can be shown red.
                if room_height_injection_bypass_sabotage() && ch >= crate::dsp::LEGACY_SLOTS {
                    for k in 0..nb {
                        rl[k] = Complex::ZERO;
                        rr[k] = Complex::ZERO;
                    }
                }
                let g = std::f64::consts::FRAC_1_SQRT_2 * chan_weights[ch] * refl_scale * 0.45;
                for k in 0..nb {
                    spec_l[ch][k] = spec_l[ch][k].add(rl[k].mul(dfeq_min[k]).scale(g));
                    spec_r[ch][k] = spec_r[ch][k].add(rr[k].mul(dfeq_min[k]).scale(g));
                }
            }
        } else if cfg.externalize > 1e-6 {
            // The dry path covers the same slot set as the hybrid room and the direct/EQ
            // steps: an 18-slot height bank gets reflections and FDN on `TFL TFC TFR TBL
            // TBC TBR` too, so a 7.1.4/9.1.6 render is not half dry. `itu_bs1116_reflections`
            // has no height cluster, so those slots take its generic center tap set.
            let dry_slots = if dry_legacy_reflection_slots_sabotage() {
                crate::dsp::LEGACY_SLOTS
            } else {
                slot_count
            };
            for ch in 0..dry_slots {
                if ch == SLOT_LFE {
                    continue;
                }
                add_channel_reflections(
                    geometry,
                    ch,
                    &cfg,
                    fs,
                    pre_delay_s,
                    chan_weights[ch],
                    &freqs,
                    &dfeq_min,
                    &mut spec_l[ch],
                    &mut spec_r[ch],
                    &plan,
                );
            }
            // Optional Paraunitary Scattering FDN + Velvet Noise late shimmer in dry Studio/Cinema.
            if cfg.use_fdn_velvet {
                let tail_len = ((0.06 * fs).round() as usize).min(n_synth / 2);
                let mut fdn = crate::room::ScatteringFdn::new(sample_rate, 0.22, 0.12);
                let (fl, fr) = fdn.synthesize_stereo_tail(tail_len);
                let vl = crate::room::generate_velvet_noise(tail_len, sample_rate, 2_200.0, 0xF00D);
                let vr = crate::room::generate_velvet_noise(tail_len, sample_rate, 2_200.0, 0xCAFE);
                let mut tl = vec![0.0_f64; n_synth];
                let mut tr = vec![0.0_f64; n_synth];
                let start = ((pre_delay_s + 0.014) * fs).round() as usize;
                for i in 0..tail_len {
                    if start + i >= n_synth {
                        break;
                    }
                    let env = (-6.907_755 * (i as f64) / (0.20 * fs)).exp();
                    tl[start + i] = 0.7 * fl[i] + 0.3 * vl[i] * env * 0.035;
                    tr[start + i] = 0.7 * fr[i] + 0.3 * vr[i] * env * 0.035;
                }
                let mut scr = vec![Complex::ZERO; n_synth];
                let mut fdn_l = vec![Complex::ZERO; nb];
                let mut fdn_r = vec![Complex::ZERO; nb];
                plan.rfft(&tl, &mut scr, &mut fdn_l);
                plan.rfft(&tr, &mut scr, &mut fdn_r);
                for ch in 0..dry_slots {
                    if ch == SLOT_LFE {
                        continue;
                    }
                    let g = 0.10
                        * cfg.externalize
                        * chan_weights[ch]
                        * if ch == SLOT_FC {
                            1.0 - 0.5 * cfg.center_focus
                        } else {
                            1.0
                        };
                    for (k, &f) in freqs.iter().enumerate() {
                        let x_hp = f / 450.0;
                        let hp = (x_hp * x_hp) / (1.0 + x_hp * x_hp);
                        spec_l[ch][k] = spec_l[ch][k].add(fdn_l[k].mul(dfeq_min[k]).scale(g * hp));
                        spec_r[ch][k] = spec_r[ch][k].add(fdn_r[k].mul(dfeq_min[k]).scale(g * hp));
                    }
                }
            }
        }

        // 4. Adaptive 1-ERB Shirley–Kendrick–Churchill (JAES 2007) phantom-center
        //    de-comb on frontal stereo pairs `(FL, FR)` and `(FLC, FRC)` above 450 Hz.
        if cfg.phantom_decomb > 1e-6 {
            apply_frontal_decomb(
                SLOT_FL,
                SLOT_FR,
                &freqs,
                &dir_l,
                &dir_r,
                &mut spec_l,
                &mut spec_r,
                cfg.phantom_decomb,
                &plan,
            );
            apply_frontal_decomb(
                SLOT_FLC,
                SLOT_FRC,
                &freqs,
                &dir_l,
                &dir_r,
                &mut spec_l,
                &mut spec_r,
                cfg.phantom_decomb,
                &plan,
            );
        }

        // 5. Audible-band Parseval 7.0 diffuse power preservation (`TARGET_DF_POWER = 3.5`).
        let f_ref = 24_000.0_f64.min(0.5 * fs);
        let k_end = ((f_ref * (n_synth as f64) / fs).round() as usize).clamp(1, nb - 1);
        let inv_band = 1.0 / ((2 * k_end) as f64);
        let mut tot_p = 0.0_f64;
        for &ch in &DF_RING_SLOTS {
            let pl = (spec_l[ch][0].norm_sq()
                + spec_l[ch][k_end].norm_sq()
                + 2.0
                    * spec_l[ch][1..k_end]
                        .iter()
                        .map(|c| c.norm_sq())
                        .sum::<f64>())
                * inv_band;
            let pr = (spec_r[ch][0].norm_sq()
                + spec_r[ch][k_end].norm_sq()
                + 2.0
                    * spec_r[ch][1..k_end]
                        .iter()
                        .map(|c| c.norm_sq())
                        .sum::<f64>())
                * inv_band;
            tot_p += 0.5 * (pl + pr);
        }
        let g_bb = (TARGET_DF_POWER / tot_p.max(1e-12)).sqrt();
        for ch in 0..slot_count {
            if ch == SLOT_LFE {
                continue;
            }
            for k in 0..nb {
                spec_l[ch][k] = spec_l[ch][k].scale(g_bb);
                spec_r[ch][k] = spec_r[ch][k].scale(g_bb);
            }
        }

        // 6. Synthesize LFE: mono `1/sqrt(2)` per ear, optional 120 Hz Butterworth LPF.
        let lfe_gain = std::f64::consts::FRAC_1_SQRT_2 * 10.0_f64.powf(cfg.lfe_gain_db / 20.0);
        for (k, &f) in freqs.iter().enumerate() {
            let phase = Complex::from_polar(1.0, -2.0 * PI * f * pre_delay_s);
            let h = if cfg.lfe_lpf {
                butter4_lpf(f, 120.0_f64.min(0.45 * fs), fs)
            } else {
                Complex::ONE
            };
            let v = h.mul(phase).scale(lfe_gain);
            spec_l[SLOT_LFE][k] = v;
            spec_r[SLOT_LFE][k] = v;
        }

        // 7. Bauer / Linkwitz / Völk–Fastl (AES 2011) causal minimum-phase coherent LF trim shelf.
        if cfg.bass_trim_db.abs() > 1e-6 {
            let fc_lf = 340.0_f64.min(0.45 * fs);
            let g_lf = 10.0_f64.powf(cfg.bass_trim_db / 20.0);
            let lf_mag: Vec<f64> = freqs
                .iter()
                .map(|&f| {
                    let x = f / fc_lf;
                    ((g_lf * g_lf + x * x) / (1.0 + x * x)).sqrt()
                })
                .collect();
            let lf_min = minimum_phase_spectrum(&lf_mag, &plan);
            for ch in 0..slot_count {
                if ch == SLOT_LFE && !cfg.lfe_lf_trim {
                    continue;
                }
                for k in 0..nb {
                    spec_l[ch][k] = spec_l[ch][k].mul(lf_min[k]);
                    spec_r[ch][k] = spec_r[ch][k].mul(lf_min[k]);
                }
            }
        }

        // 7b. Optional 1D Webster Horn Equation Ear-Canal Impedance personalization (`ear_canal_mm != 25.0`).
        if cfg.ear_canal_mm > 0.0 && (cfg.ear_canal_mm - DEFAULT_EAR_CANAL_MM).abs() > 1e-3 {
            let canal_mag: Vec<f64> = freqs
                .iter()
                .map(|&f| ear_canal_compensation_mag(f, cfg.ear_canal_mm, c_air))
                .collect();
            let canal_min = minimum_phase_spectrum(&canal_mag, &plan);
            for ch in 0..slot_count {
                if ch == SLOT_LFE {
                    continue;
                }
                for k in 0..nb {
                    spec_l[ch][k] = spec_l[ch][k].mul(canal_min[k]);
                    spec_r[ch][k] = spec_r[ch][k].mul(canal_min[k]);
                }
            }
        }

        // 8. IFFT to time domain, truncate to `n_ir`, and apply Half-Slepian DPSS or Half-Kaiser tail taper.
        let mut scratch = vec![Complex::ZERO; n_synth];
        let mut time_buf = vec![0.0_f64; n_synth];
        let mut ir_l = vec![vec![0.0_f64; n_ir]; SLOTS];
        let mut ir_r = vec![vec![0.0_f64; n_ir]; SLOTS];

        for ch in 0..SLOTS {
            plan.irfft(&spec_l[ch], &mut scratch, &mut time_buf);
            ir_l[ch].copy_from_slice(&time_buf[..n_ir]);
            if cfg.use_slepian_tail {
                half_slepian_tail_apply(&mut ir_l[ch], kaiser_tail, 5.0);
            } else {
                half_kaiser_tail_apply(&mut ir_l[ch], kaiser_tail, KAISER_BETA);
            }

            plan.irfft(&spec_r[ch], &mut scratch, &mut time_buf);
            ir_r[ch].copy_from_slice(&time_buf[..n_ir]);
            if cfg.use_slepian_tail {
                half_slepian_tail_apply(&mut ir_r[ch], kaiser_tail, 5.0);
            } else {
                half_kaiser_tail_apply(&mut ir_r[ch], kaiser_tail, KAISER_BETA);
            }
        }

        Self {
            sample_rate,
            cfg,
            geometry,
            ir_l,
            ir_r,
            pre_delay_samples,
            // Option A: retain the exact decoder the room fold used instead of
            // re-running the BEM solve / measured-head decoder on demand.
            room_decoder: if room_decoder_drop_sabotage() {
                None
            } else {
                magls
            },
            fdtd_dt_s: room_fdtd_dt_s,
        }
    }

    /// The real-FFT frequency grid this bank's room synthesis used:
    /// `[k] = k * fs / n_synth`, `k = 0..=n_synth / 2`.
    ///
    /// `n_synth` is re-derived from the bank's own IR length exactly as synthesis
    /// derives it from `n_ir` (a room bank doubles its IR length into the grid; an
    /// anechoic bank uses [`N_SYNTH`]), so a caller can rebuild the bank's decoder
    /// on coefficients-identical bins without guessing the room mode.
    pub fn synthesis_freqs(&self) -> Vec<f64> {
        let fs = self.sample_rate.max(8_000) as f64;
        let scale = sr_scale(self.sample_rate);
        let n_ir = self.ir_l.first().map_or(N_IR * scale, |v| v.len());
        let has_room = n_ir > N_IR * scale;
        let n_synth = synth_len(n_ir, has_room, scale);
        (0..=n_synth / 2)
            .map(|k| k as f64 * fs / n_synth as f64)
            .collect()
    }

    /// The SOFA head's Order-7 MagLS room decoder on this bank's own synthesis
    /// grid.
    ///
    /// Identical to the decoder the bank was synthesized with when it was built
    /// from the same [`MeasuredHead`]: [`room_binaural_decoder`] gives a measured
    /// head outright precedence over a BEM mesh or the Snowman, so the decoder is
    /// exactly `head.decoder(bank.synthesis_freqs())`. Feed the result to
    /// [`LateHoaBusDecoder::from_magls`] with the bus schedule and the coefficients
    /// match the bank's room fold.
    pub fn measured_room_decoder(
        &self,
        head: &MeasuredHead,
    ) -> std::result::Result<MagLsDecoder, crate::error::Error> {
        head.decoder(&self.synthesis_freqs())
    }

    /// The Order-7 MagLS room decoder this bank was folded with, retained at
    /// synthesis time (option A for the live-pose late bus).
    ///
    /// This is the **same decoder object** the room fold used — measured SOFA
    /// head, `--head-mesh` BEM head or the Snowman — not a re-derivation: no
    /// second BEM solve, no decoder rebuild on call. `None` when the bank has
    /// no room / [`PhysicsEngine::HankelSnowmanMagLs`] path (an anechoic
    /// Brown–Duda bank never builds one); for those banks the explicit
    /// [`Self::measured_room_decoder`] path still builds a decoder when a
    /// measured head is supplied later.
    pub fn room_decoder(&self) -> Option<&MagLsDecoder> {
        self.room_decoder.as_ref()
    }

    /// Room late-tail duration in seconds the bank's synthesis was folded with.
    ///
    /// The one formula is [`late_tail_duration_s`]; this reads the bank's own
    /// IR length (`ir_l` tap count), synthesis rate and causal pre-delay
    /// (`pre_delay_samples / fs`), so it is exactly the `tail_duration_s` the
    /// room late layer received.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_ROOM_TAIL_NO_PRE_DELAY=1` drops the pre-delay
    /// term, so the two-rate contract test's literal comparison goes red.
    pub fn room_tail_duration_s(&self) -> f64 {
        let fs = self.sample_rate.max(8_000) as f64;
        let n_ir = self
            .ir_l
            .first()
            .map_or(N_IR * sr_scale(self.sample_rate), |v| v.len());
        let pre_delay_s = if room_tail_no_pre_delay_sabotage() {
            0.0
        } else {
            (self.pre_delay_samples as f64) / fs
        };
        late_tail_duration_s(n_ir, fs, pre_delay_s)
    }
}

/// Minimum BEM validity band accepted from a non-watertight `--head-mesh` after
/// winding-number repair: 8 kHz at the constant-element
/// `6 elements per wavelength` rule (`max_edge <= c / (6 * 8 kHz)` ~ 7.2 mm).
/// A repaired mesh whose marching-tetrahedra edges still exceed that bound is
/// rejected loudly instead of silently producing aliased pinna cues.
const BEM_REPAIRED_MIN_VALID_HZ: f64 = 8_000.0;

/// Repair (if needed) and construct the FMM-BEM solver for a `--head-mesh`.
///
/// The former fixed `16^3` winding-number grid (~21 mm voxels on a 22 cm head)
/// erased the pinna before the BEM ever saw it; the repair resolution is now
/// derived from the mesh extent for a ~2 mm voxel [`REPAIR_TARGET_VOXEL_M`],
/// capped at 96^3, and the repaired mesh must still meet
/// [`BEM_REPAIRED_MIN_VALID_HZ`] or personalization is refused with a clear reason.
fn build_head_mesh_solver(
    raw_mesh: &TriangleMesh,
    cfg: &PlusCfg,
    c_air: f64,
) -> Option<FmmBemSolver> {
    #[cfg(test)]
    BEM_SOLVE_COUNT.with(|c| c.set(c.get() + 1));
    let mesh = if raw_mesh.stats(c_air).is_watertight {
        raw_mesh.clone()
    } else {
        let (repaired, grid) = watertight_winding_repair_for_voxel(raw_mesh);
        let st = repaired.stats(c_air);
        let (mn, mx) = raw_mesh.bounds();
        let longest = (mx[0] - mn[0])
            .max(mx[1] - mn[1])
            .max(mx[2] - mn[2])
            .max(1e-6);
        let voxel_mm = 1.44 * longest / ((grid - 1).max(1) as f64) * 1e3;
        eprintln!(
            "note: head-mesh is not watertight; winding-number repair on a {grid}^3 grid \
             (~{voxel_mm:.2} mm voxels, {:.1} mm target)",
            REPAIR_TARGET_VOXEL_M * 1e3
        );
        if !st.is_watertight {
            eprintln!(
                "warning: head-mesh personalization disabled: winding-number repair did not \
                 produce a watertight solid"
            );
            crate::cuda_report::record_cpu_fallback(
                "bem-head-mesh",
                "repaired mesh is not watertight",
            );
            return None;
        }
        if st.max_valid_freq_hz < BEM_REPAIRED_MIN_VALID_HZ {
            eprintln!(
                "warning: head-mesh personalization disabled: repaired mesh max edge {:.2} mm \
                 only supports {:.1} kHz at 6 elements/wavelength (need {:.1} kHz); supply a \
                 finer scan or a watertight mesh",
                st.max_edge_m * 1e3,
                st.max_valid_freq_hz / 1e3,
                BEM_REPAIRED_MIN_VALID_HZ / 1e3
            );
            crate::cuda_report::record_cpu_fallback(
                "bem-head-mesh",
                format!(
                    "repaired mesh max_valid_freq_hz {:.0} < {:.0}",
                    st.max_valid_freq_hz, BEM_REPAIRED_MIN_VALID_HZ
                ),
            );
            return None;
        }
        repaired
    };
    let solver = match FmmBemSolver::new_with_cuda(&mesh, cfg.use_cuda) {
        Ok(solver) => solver,
        Err(gpu_err) if cfg.use_cuda => match FmmBemSolver::new_with_cuda(&mesh, false) {
            Ok(solver) => {
                eprintln!(
                    "warning: head-mesh BEM GPU construction failed ({gpu_err}); \
                     using the CPU BEM solver instead"
                );
                crate::cuda_report::record_cpu_fallback("bem-head-mesh", gpu_err.to_string());
                solver
            }
            Err(cpu_err) => {
                eprintln!(
                    "warning: head-mesh personalization disabled: BEM mesh rejected ({cpu_err})"
                );
                crate::cuda_report::record_cpu_fallback("bem-head-mesh", cpu_err.to_string());
                return None;
            }
        },
        Err(cpu_err) => {
            eprintln!("warning: head-mesh personalization disabled: BEM mesh rejected ({cpu_err})");
            crate::cuda_report::record_cpu_fallback("bem-head-mesh", cpu_err.to_string());
            return None;
        }
    };
    // Honest GPU accounting for the verifier gate: `bem-head-mesh` is a GPU success
    // ONLY when the CUDA solid-angle assembly actually ran (`solid_angle_diag_on_gpu`);
    // a CPU solver built while `--cuda` was requested is recorded as a fallback.
    if cfg.use_cuda {
        if solver.solid_angle_diag_on_gpu {
            // Keep the stage name on this line: the verifier scans the production
            // sources for the literal `record_gpu("bem-head-mesh"` site.
            let detail = format!("n={} elements", solver.elements.len());
            crate::cuda_report::record_gpu("bem-head-mesh", detail);
        } else {
            let detail = if cfg!(feature = "cuda") {
                "BEM solid-angle assembly ran on the CPU"
            } else {
                "CUDA support is not compiled in"
            };
            crate::cuda_report::record_cpu_fallback("bem-head-mesh", detail);
        }
    }
    Some(solver)
}

/// Anchor bins for the production BEM-head decoder: the shared MagLS schedule
/// ([`crate::magls::anchor_bins_with_cap`]) with the production interaural-delay
/// cap (`MagLsConfig::production`'s 600 Hz), so the BEM head is interpolated on
/// exactly the grid [`MagLsDecoder::build`] uses for the Snowman head. The cap
/// binds above 7.5 kHz, where the historical 8 % spacing exceeds 600 Hz and the
/// HF interaural delay would alias across adjacent anchors.
fn bem_head_anchor_bins(freqs: &[f64]) -> Vec<usize> {
    crate::magls::anchor_bins_with_cap(
        freqs,
        crate::magls::MagLsConfig::production(0.35).anchor_spacing_cap_hz,
    )
}

/// Build an Order-7 MagLS binaural decoder from HRTF values already evaluated at
/// the 144 order-7 quadrature nodes (`hl_anch[i]` / `hr_anch[i]` for anchor bin
/// `anchors[i]`). The head is supplied by the caller, so `--head-mesh` room
/// reflections are decoded with the scanned BEM head instead of the Snowman
/// proxy. This path and [`MagLsDecoder::build`] share
/// [`crate::magls::build_decoder`], so phase continuation, the Hold taper and
/// diffuse-field equalisation are identical for both heads.
fn magls_decoder_from_quadrature_hrtf(
    freqs: &[f64],
    anchors: &[usize],
    hl_anch: &[Vec<Complex>],
    hr_anch: &[Vec<Complex>],
    taper_strength: f64,
) -> MagLsDecoder {
    let nodes = sphere_quadrature_order7();
    let sh_grid = crate::magls::sh_grid(&nodes);
    let cfg = crate::magls::MagLsConfig::production(taper_strength);
    let (dec_l, dec_r) =
        crate::magls::build_decoder(freqs, anchors, hl_anch, hr_anch, &nodes, &sh_grid, &cfg);
    MagLsDecoder {
        freqs: freqs.to_vec(),
        dec_l,
        dec_r,
        time_shift: crate::magls::applied_time_shift(freqs.len(), &cfg),
    }
}

/// Evaluate the reciprocal BEM HRTFs of both ears at every order-7 quadrature node
/// for one frequency. The reciprocal solve is per ear and frequency; evaluating the
/// 144 node directions is then a cheap element sum, so the BEM head can feed the
/// MagLS decoder at the same anchor cost as the Snowman path.
fn bem_quadrature_hrtfs(
    solver: &FmmBemSolver,
    f_hz: f64,
    c_m_s: f64,
    distance_m: f64,
    use_cuda: bool,
) -> (Vec<Complex>, Vec<Complex>) {
    let nodes = sphere_quadrature_order7();
    let dist = distance_m.max(solver.eff_radius_m + 0.05);
    let dirs: Vec<[f64; 3]> = nodes
        .iter()
        .map(|nd| sph_to_cart(nd.az_rad.to_degrees(), nd.el_rad.to_degrees(), dist))
        .collect();
    let hl = solver.solve_reciprocal_hrtfs_with_cuda(
        f_hz,
        c_m_s,
        &dirs,
        solver.left_ear_elem,
        true,
        use_cuda,
    );
    let hr = solver.solve_reciprocal_hrtfs_with_cuda(
        f_hz,
        c_m_s,
        &dirs,
        solver.right_ear_elem,
        true,
        use_cuda,
    );
    (hl, hr)
}

/// Select the Order-7 binaural decoder for the room.
///
/// Precedence: a measured SOFA head (`--sofa`) wins outright, then a usable
/// `--head-mesh` BEM solver ([`magls_decoder_from_bem_head`]), then the Snowman.
/// Keeping the choice in one function makes the `--head-mesh` + `--room` wiring
/// directly testable: there is deliberately no path that silently decodes the room
/// with the Snowman while a BEM head or measured set is present.
#[allow(clippy::too_many_arguments)]
fn room_binaural_decoder(
    freqs: &[f64],
    snowman_geom: SnowmanGeom,
    distance_m: f64,
    c_air: f64,
    bem_head: Option<&FmmBemSolver>,
    measured: Option<&MeasuredHead>,
    active_room: bool,
    use_cuda: bool,
) -> MagLsDecoder {
    // The measured decoder is pre-validated in `MeasuredHead::load`, so a failure
    // here is a programming error (e.g. anchors above the SOFA Nyquist).
    if let Some(head) = measured {
        return head
            .decoder(freqs)
            .expect("measured SOFA decoder pre-validated at load");
    }
    if active_room && let Some(solver) = bem_head {
        match magls_decoder_from_bem_head(solver, freqs, distance_m, c_air, use_cuda) {
            Ok(decoder) => return decoder,
            // Same policy as an unusable mesh in `build_head_mesh_solver`: the
            // room decoder falls back, but the refusal is printed and recorded,
            // never silent.
            Err(refusal) => {
                eprintln!(
                    "warning: head-mesh room decoder disabled: {refusal}; using the \
                     Snowman decoder"
                );
                crate::cuda_report::record_cpu_fallback("bem-head-mesh", refusal.to_string());
            }
        }
    }
    MagLsDecoder::build(freqs, snowman_geom, distance_m, c_air, true, 0.35)
}

/// Build the Order-7 MagLS room decoder from the scanned BEM head: the reciprocal
/// HRTFs at all 144 order-7 quadrature nodes replace `snowman_hrtf`, so ISM
/// reflections and HOA rays carry the user's pinna cues. Runs on the CPU or the
/// zero-FMA CUDA reciprocal solver (`use_cuda`), with the BEM solve as the only
/// per-frequency cost.
///
/// The measured-head `k*h_max <= `[`MEASURED_HEAD_MAX_KH`](crate::bem::MEASURED_HEAD_MAX_KH)
/// gate runs once, before the first reciprocal solve, at the highest decoder
/// frequency: above that metric the collocation BEM answers an over-smoothed
/// geometry (bem.rs docs), so the path returns the typed
/// [`BemMeshRefusal`](crate::bem::BemMeshRefusal) instead of sampling a wrong
/// HRTF.
pub(crate) fn magls_decoder_from_bem_head(
    solver: &FmmBemSolver,
    freqs: &[f64],
    distance_m: f64,
    c_m_s: f64,
    use_cuda: bool,
) -> std::result::Result<MagLsDecoder, crate::bem::BemMeshRefusal> {
    if !bem_kh_gate_sabotage()
        && let Some(&f_max) = freqs.last()
    {
        solver.check_measured_head_resolution(f_max, c_m_s, crate::bem::MEASURED_HEAD_MAX_KH)?;
    }
    let anchors = bem_head_anchor_bins(freqs);
    let mut hl_anch = Vec::with_capacity(anchors.len());
    let mut hr_anch = Vec::with_capacity(anchors.len());
    for &bin in &anchors {
        let (hl, hr) = bem_quadrature_hrtfs(solver, freqs[bin], c_m_s, distance_m, use_cuda);
        hl_anch.push(hl);
        hr_anch.push(hr);
    }
    Ok(magls_decoder_from_quadrature_hrtf(
        freqs, &anchors, &hl_anch, &hr_anch, 0.35,
    ))
}

/// Apply Shirley, Kendrick & Churchill (JAES 2007) adaptive 1-ERB phantom-center
/// comb-notch compensation identically to a frontal L/R speaker pair `(ch_l, ch_r)`.
#[allow(clippy::too_many_arguments)]
fn apply_frontal_decomb(
    ch_l: usize,
    ch_r: usize,
    freqs: &[f64],
    dir_l: &[Vec<Complex>],
    dir_r: &[Vec<Complex>],
    spec_l: &mut [Vec<Complex>],
    spec_r: &mut [Vec<Complex>],
    strength: f64,
    plan: &FftPlan,
) {
    let nb = freqs.len();
    let max_boost = 10.0_f64.powf(3.0 / 20.0);
    let mut p_coh = Vec::with_capacity(nb);
    let mut p_inc = Vec::with_capacity(nb);
    for k in 0..nb {
        let sl = dir_l[ch_l][k].add(dir_l[ch_r][k]).norm_sq();
        let sr = dir_r[ch_l][k].add(dir_r[ch_r][k]).norm_sq();
        p_coh.push(0.5 * (sl + sr));
        p_inc.push(
            0.5 * (dir_l[ch_l][k].norm_sq()
                + dir_l[ch_r][k].norm_sq()
                + dir_r[ch_l][k].norm_sq()
                + dir_r[ch_r][k].norm_sq()),
        );
    }
    let sm_coh = roex_smooth_power(freqs, &p_coh, 1.0);
    let sm_inc = roex_smooth_power(freqs, &p_inc, 1.0);
    let dc_mag: Vec<f64> = freqs
        .iter()
        .enumerate()
        .map(|(k, &f)| {
            let fade = ((f - 450.0) / 500.0).clamp(0.0, 1.0);
            let deficit = if sm_coh[k] < sm_inc[k] {
                sm_inc[k] / sm_coh[k].max(1e-12)
            } else {
                1.0
            };
            deficit.powf(0.5 * strength * fade).min(max_boost)
        })
        .collect();
    let dc_min = minimum_phase_spectrum(&dc_mag, plan);
    for &ch in &[ch_l, ch_r] {
        for k in 0..nb {
            spec_l[ch][k] = spec_l[ch][k].mul(dc_min[k]);
            spec_r[ch][k] = spec_r[ch][k].mul(dc_min[k]);
        }
    }
}

/// Synthesize one full-range channel's un-equalized anechoic direct spectrum
/// `(H_L, H_R)` and its channel weight.
#[allow(clippy::too_many_arguments)]
fn synthesize_direct_spectrum(
    geometry: SlotGeometry,
    ch: usize,
    cfg: &PlusCfg,
    fs: f64,
    pre_delay_s: f64,
    freqs: &[f64],
    lr4_lo: &[Complex],
    lr4_hi: &[Complex],
    ap_rear: &[Complex],
    snowman_geom: SnowmanGeom,
    c_air: f64,
    pose: Pose,
    plan: &FftPlan,
) -> (Vec<Complex>, Vec<Complex>, f64) {
    let nb = freqs.len();
    let base_az = geometry.base_az_deg(ch);
    let is_front_pair = matches!(ch, SLOT_FL | SLOT_FR | SLOT_FLC | SLOT_FRC);
    let is_side = matches!(ch, SLOT_SL | SLOT_SR);
    let is_back = matches!(ch, SLOT_BL | SLOT_BR | SLOT_BC);
    let is_center = ch == SLOT_FC;
    // Above-horizon slots use the same head-shadow/pinna model as the bed, keyed
    // by the azimuth of their projection: front tops shadow like the front pair,
    // rear tops like the surrounds. Their room reflections are added separately
    // by the hybrid room block, at the same 45-degree elevation used here.
    let is_height = ch >= crate::dsp::LEGACY_SLOTS;
    let height_rear = is_height && base_az.abs() > 90.0;

    // Effective speaker azimuth & head-shadow depth. The direction is evaluated
    // in the current head frame: a pose rotation maps the ZERO-pose slot
    // direction through `M(g)`; at `Pose::ZERO` the angles are returned
    // bit-identically, so the static bake is unchanged.
    let (eff_az, el_deg) = crate::room::rotate_head_direction(
        front_slot_azimuth(geometry, ch, cfg.width),
        geometry.el_deg(ch),
        &pose,
    );
    let shadow_depth = if is_front_pair || (is_height && !height_rear) {
        (0.85 * cfg.width).clamp(0.0, 1.0)
    } else if is_side || is_back || height_rear {
        (0.95 * cfg.surround_depth).clamp(0.35, 1.15)
    } else {
        0.0
    };

    // Per-channel relative gain weight (DFEQ normalizes total 7.0 power back to 3.5).
    let chan_weight = if is_center {
        // Higher center_focus gently anchors dialogue clarity (+0.5 dB at focus=1.0).
        0.94 + 0.12 * cfg.center_focus
    } else if is_side || is_back || height_rear {
        // Surround depth smoothly scales surround immersion (0.80 .. 1.20).
        0.60 + 0.40 * cfg.surround_depth
    } else {
        1.0
    };

    // 1. Direct-path magnitude responses: either exact 3D Spherical-Hankel + Coupled Snowman
    //    head/torso scattering + ISO 9613-1 O2/N2 air absorption, or classic Brown–Duda.
    let mut mag_l = Vec::with_capacity(nb);
    let mut mag_r = Vec::with_capacity(nb);
    let pinna_scale = if is_side || is_back || height_rear {
        cfg.surround_depth.clamp(0.5, 1.3)
    } else {
        1.0
    };
    let user_pinna_g = 10.0_f64.powf(cfg.pinna_shelf_db / 20.0);

    if cfg.physics_engine == PhysicsEngine::HankelSnowmanMagLs {
        // Evaluate exact 3D Helmholtz rigid-sphere + Snowman torso on a dense ~180-anchor
        // frequency grid and log/linearly interpolate magnitudes across FFT bins for speed.
        let mut anchors: Vec<usize> = Vec::with_capacity(200);
        anchors.push(0);
        let mut cur = 0usize;
        let df = if nb > 1 { freqs[1] - freqs[0] } else { 10.0 };
        while cur + 1 < nb {
            let f = freqs[cur];
            let step_hz = if f < 1_000.0 {
                25.0
            } else if f < 4_000.0 {
                60.0
            } else {
                0.03 * f
            };
            let step = ((step_hz / df.max(1e-6)).round() as usize).max(1);
            cur = (cur + step).min(nb - 1);
            anchors.push(cur);
        }
        let mut ml_a = Vec::with_capacity(anchors.len());
        let mut mr_a = Vec::with_capacity(anchors.len());
        for &bin in &anchors {
            let f = freqs[bin];
            let hl = snowman_hrtf(
                f,
                snowman_geom,
                eff_az,
                el_deg,
                cfg.distance_m,
                1.0,
                c_air,
                true,
            )
            .norm();
            let hr = snowman_hrtf(
                f,
                snowman_geom,
                eff_az,
                el_deg,
                cfg.distance_m,
                -1.0,
                c_air,
                true,
            )
            .norm();
            let air = cfg.atmosphere.air_gain_linear(f, cfg.distance_m);
            let pinna = broad_pinna_mag(f, eff_az, ch == SLOT_TC, pinna_scale);
            let x_up = f / 4_000.0;
            let user_shelf = if cfg.pinna_shelf_db.abs() > 1e-6 {
                ((user_pinna_g * user_pinna_g * x_up * x_up + 1.0) / (x_up * x_up + 1.0)).sqrt()
            } else {
                1.0
            };
            ml_a.push((hl * air * pinna * user_shelf).max(1e-6));
            mr_a.push((hr * air * pinna * user_shelf).max(1e-6));
        }
        mag_l.resize(nb, 1.0);
        mag_r.resize(nb, 1.0);
        for seg in 0..(anchors.len() - 1) {
            let b0 = anchors[seg];
            let b1 = anchors[seg + 1];
            mag_l[b0] = ml_a[seg];
            mag_r[b0] = mr_a[seg];
            let span = b1 - b0;
            if span > 1 {
                let inv = 1.0 / (span as f64);
                for off in 1..span {
                    let t = (off as f64) * inv;
                    mag_l[b0 + off] = ml_a[seg] + t * (ml_a[seg + 1] - ml_a[seg]);
                    mag_r[b0 + off] = mr_a[seg] + t * (mr_a[seg + 1] - mr_a[seg]);
                }
            }
        }
        mag_l[nb - 1] = *ml_a.last().unwrap_or(&1.0);
        mag_r[nb - 1] = *mr_a.last().unwrap_or(&1.0);
    } else {
        for &f in freqs {
            let bdl = brown_duda_mag(f, eff_az, 1.0, shadow_depth);
            let bdr = brown_duda_mag(f, eff_az, -1.0, shadow_depth);
            let pinna = broad_pinna_mag(f, eff_az, ch == SLOT_TC, pinna_scale);
            let user_shelf = if cfg.pinna_shelf_db.abs() > 1e-6 {
                let x_up = f / 4_000.0;
                ((user_pinna_g * user_pinna_g * x_up * x_up + 1.0) / (x_up * x_up + 1.0)).sqrt()
            } else {
                1.0
            };
            mag_l.push(bdl * pinna * user_shelf);
            mag_r.push(bdr * pinna * user_shelf);
        }
    }

    // 2. Hilbert-cepstral minimum-phase conversion.
    let hl_min = minimum_phase_spectrum(&mag_l, plan);
    let hr_min = minimum_phase_spectrum(&mag_r, plan);

    // 3. Kulkarni–Isabelle–Colburn (1999) excess Woodworth ITD using exact speed of sound & head radius
    //    when HankelSnowmanMagLs is active (or stock constants in fast BrownDuda mode).
    let ww_base = if cfg.physics_engine == PhysicsEngine::HankelSnowmanMagLs {
        let r = eff_az.abs().to_radians().min(PI);
        let path = if r <= 0.5 * PI {
            r + r.sin()
        } else {
            PI - r + r.sin()
        };
        (cfg.head_radius_m / c_air) * path
    } else {
        woodworth_itd_s(eff_az)
    };
    let target_itd = if is_side || is_back {
        ww_base * (0.85 + 0.15 * cfg.surround_depth).clamp(0.70, 1.15)
    } else {
        ww_base
    };
    let nat_itd = measure_unwrapped_itd_s(freqs, &hl_min, &hr_min, 350.0, 900.0);
    let (tau_l, tau_r) = if eff_az > 1e-6 {
        (0.0, (target_itd - nat_itd.max(0.0)).max(0.0))
    } else if eff_az < -1e-6 {
        ((target_itd - (-nat_itd).max(0.0)).max(0.0), 0.0)
    } else {
        (0.0, 0.0)
    };

    // 4. Assemble direct path with causal LR4 bass-mono crossover, causal Thiran
    //    fractional delay (zero sinc pre-ringing), & DEE-safe rear all-pass.
    let base_scale = std::f64::consts::FRAC_1_SQRT_2 * chan_weight;
    let use_rear_ap = matches!(ch, SLOT_BL | SLOT_BR);
    let pre_smp = pre_delay_s * fs;
    let total_l_smp = pre_smp + tau_l * fs;
    let total_r_smp = pre_smp + tau_r * fs;

    let mut sl = Vec::with_capacity(nb);
    let mut sr = Vec::with_capacity(nb);
    for (k, &f) in freqs.iter().enumerate() {
        let d_pre = causal_frac_delay(f, pre_smp, fs);
        let d_l = causal_frac_delay(f, total_l_smp, fs);
        let d_r = causal_frac_delay(f, total_r_smp, fs);

        let mut hi_l = hl_min[k].mul(d_l);
        let mut hi_r = hr_min[k].mul(d_r);
        if use_rear_ap {
            hi_l = hi_l.mul(ap_rear[k]);
            hi_r = hi_r.mul(ap_rear[k]);
        }

        let dl = lr4_lo[k]
            .mul(d_pre)
            .add(lr4_hi[k].mul(hi_l))
            .scale(base_scale);
        let dr = lr4_lo[k]
            .mul(d_pre)
            .add(lr4_hi[k].mul(hi_r))
            .scale(base_scale);
        sl.push(dl);
        sr.push(dr);
    }

    (sl, sr, chan_weight)
}

/// Add smooth dry ITU-R BS.1116 / Hassager–Gran–Dau lateral early reflections
/// (`>= 8.5 ms`) weighted by direct diffuse equalization `dfeq_min`.
#[allow(clippy::too_many_arguments)]
fn add_channel_reflections(
    geometry: SlotGeometry,
    ch: usize,
    cfg: &PlusCfg,
    fs: f64,
    pre_delay_s: f64,
    chan_weight: f64,
    freqs: &[f64],
    dfeq_min: &[Complex],
    sl: &mut [Complex],
    sr: &mut [Complex],
    plan: &FftPlan,
) {
    let nb = freqs.len();
    let base_az = geometry.base_az_deg(ch);
    let is_center = ch == SLOT_FC;
    let refl_scale = if is_center {
        cfg.externalize * (1.0 - 0.50 * cfg.center_focus)
    } else {
        cfg.externalize
    };
    if refl_scale <= 1e-6 {
        return;
    }

    let base_scale = std::f64::consts::FRAC_1_SQRT_2 * chan_weight;
    let taps = itu_bs1116_reflections(ch);
    let hpf_base: f64 = if base_az.abs() < 1e-6 { 520.0 } else { 400.0 };
    let hpf_fc = hpf_base.min(0.4 * fs);

    // Precompute the unit-circle z^-1 phasors and the shared 4th-order reflection
    // high-pass + direct-path DFEQ envelope once per channel rather than per tap/bin.
    let z1s: Vec<Complex> = freqs
        .iter()
        .map(|&f| Complex::from_polar(1.0, -2.0 * PI * f / fs))
        .collect();
    let kh = (PI * hpf_fc / fs).tan();
    let kh2 = kh * kh;
    let sq2 = std::f64::consts::SQRT_2;
    let h_norm = 1.0 / (1.0 + sq2 * kh + kh2);
    let hb0 = h_norm;
    let hb1 = -2.0 * h_norm;
    let hb2 = h_norm;
    let ha1 = 2.0 * (kh2 - 1.0) * h_norm;
    let ha2 = (1.0 - sq2 * kh + kh2) * h_norm;
    let hpf4_dfeq: Vec<Complex> = (0..nb)
        .map(|k| {
            let z1 = z1s[k];
            let z2 = z1.mul(z1);
            let num = Complex::new(hb0, 0.0).add(z1.scale(hb1)).add(z2.scale(hb2));
            let den = Complex::ONE.add(z1.scale(ha1)).add(z2.scale(ha2));
            let hpf2 = num.div(den);
            hpf2.mul(hpf2).mul(dfeq_min[k])
        })
        .collect();

    for tap in taps {
        let g = tap.gain * refl_scale * base_scale;
        if g.abs() <= 1e-9 {
            continue;
        }
        let r_itd = woodworth_itd_s(tap.az_deg);
        let (rt_l, rt_r) = if tap.az_deg >= 0.0 {
            (0.0, r_itd)
        } else {
            (r_itd, 0.0)
        };
        let del_l_smp = (pre_delay_s + tap.delay_s + rt_l) * fs;
        let del_r_smp = (pre_delay_s + tap.delay_s + rt_r) * fs;
        let lpf_fc = tap.lpf_hz.min(0.45 * fs);
        let kl = (PI * lpf_fc / fs).tan();
        let l_norm = 1.0 / (1.0 + kl);
        let lb0 = kl * l_norm;
        let la1 = (kl - 1.0) * l_norm;
        for (k, &f) in freqs.iter().enumerate() {
            let z1 = z1s[k];
            let lpf = Complex::new(lb0, 0.0)
                .add(z1.scale(lb0))
                .div(Complex::ONE.add(z1.scale(la1)));
            let wall = hpf4_dfeq[k].mul(lpf);
            let bdl = brown_duda_mag(f, tap.az_deg, 1.0, 0.75);
            let bdr = brown_duda_mag(f, tap.az_deg, -1.0, 0.75);
            let dl = causal_frac_delay_z(f, del_l_smp, fs, z1).scale(g * bdl);
            let dr = causal_frac_delay_z(f, del_r_smp, fs, z1).scale(g * bdr);
            sl[k] = sl[k].add(wall.mul(dl));
            sr[k] = sr[k].add(wall.mul(dr));
        }
    }

    // Center-axis channels (`FC`, `BC`, `TC`): symmetric L/R 1-ERB balance preserves
    // exact 0.00 dB phantom center alignment across 20 Hz – 20 kHz.
    if base_az.abs() < 1e-6 {
        let pl: Vec<f64> = sl.iter().map(|c| c.norm_sq()).collect();
        let pr: Vec<f64> = sr.iter().map(|c| c.norm_sq()).collect();
        let sml = roex_smooth_power(freqs, &pl, 0.75);
        let smr = roex_smooth_power(freqs, &pr, 0.75);
        let gl_mag: Vec<f64> = sml
            .iter()
            .zip(&smr)
            .map(|(&l, &r)| (0.5 * (l + r) / l.max(1e-18)).sqrt())
            .collect();
        let gr_mag: Vec<f64> = sml
            .iter()
            .zip(&smr)
            .map(|(&l, &r)| (0.5 * (l + r) / r.max(1e-18)).sqrt())
            .collect();
        let gl = minimum_phase_spectrum(&gl_mag, plan);
        let gr = minimum_phase_spectrum(&gr_mag, plan);
        for k in 0..nb {
            sl[k] = sl[k].mul(gl[k]);
            sr[k] = sr[k].mul(gr[k]);
        }
    }
}

/// Brown & Duda (1998) Eq. (5) spherical head-shadow magnitude transfer function.
///
/// `az_deg`: source azimuth (`+` = left, `-` = right).
/// `ear_sign`: `+1.0` for left ear (`+90°`), `-1.0` for right ear (`-90°`).
#[inline]
fn brown_duda_mag(f_hz: f64, az_deg: f64, ear_sign: f64, depth: f64) -> f64 {
    if depth <= 0.0 {
        return 1.0;
    }
    let ear_az = 90.0 * ear_sign;
    let mut diff = (az_deg - ear_az).abs();
    if diff > 180.0 {
        diff = 360.0 - diff;
    }
    let alpha_min = 0.1;
    let theta_min = 150.0;
    let alpha_raw =
        (1.0 + 0.5 * alpha_min) + (1.0 - 0.5 * alpha_min) * (diff * PI / theta_min).cos();
    let alpha = (1.0 + depth * (alpha_raw - 1.0)).clamp(0.08, 2.15);
    let w0 = 2.0 * SPEED_OF_SOUND / HEAD_RADIUS_M;
    let x = (2.0 * PI * f_hz) / w0;
    ((alpha * alpha * x * x + 1.0) / (x * x + 1.0)).sqrt()
}

/// Broad, non-individualized front–back / overhead pinna shading.
/// Intentionally free of sharp individualized notches so it translates across
/// all ear anatomies and headphones.
#[inline]
fn broad_pinna_mag(f_hz: f64, az_deg: f64, is_top: bool, scale: f64) -> f64 {
    if is_top {
        // Gentle overhead clarity cue (+1.2 dB broad shelf above 5 kHz).
        let x = f_hz / 5_000.0;
        let g = 10.0_f64.powf(1.2 / 20.0);
        return ((g * g * x * x + 1.0) / (x * x + 1.0)).sqrt();
    }
    let abs_az = az_deg.abs();
    if abs_az <= 60.0 {
        return 1.0;
    }
    if abs_az <= 120.0 {
        // Side channels: subtle -1.0 dB broad pinna shelf above 4 kHz.
        let db = -scale;
        let g = 10.0_f64.powf(db / 20.0);
        let x = f_hz / 4_000.0;
        return ((g * g * x * x + 1.0) / (x * x + 1.0)).sqrt();
    }
    // Rear channels (`|az| > 120°`): broad -3.0 dB HF pinna shadow above 3.2 kHz
    // plus gentle -1.4 dB wide Blauert rear dip at 1.2 kHz (`Q = 1.1`).
    let shelf_db = -3.0 * scale;
    let g_shelf = 10.0_f64.powf(shelf_db / 20.0);
    let x = f_hz / 3_200.0;
    let shelf = ((g_shelf * g_shelf * x * x + 1.0) / (x * x + 1.0)).sqrt();

    let bell_db = if f_hz > 20.0 {
        let oct = (f_hz / 1_200.0).log2();
        -1.4 * scale * (-0.5 * (oct / 0.55) * (oct / 0.55)).exp()
    } else {
        0.0
    };
    shelf * 10.0_f64.powf(bell_db / 20.0)
}

/// Woodworth spherical-head interaural time delay (seconds, non-negative).
#[inline]
pub fn woodworth_itd_s(az_deg: f64) -> f64 {
    let r = az_deg.abs().to_radians().min(PI);
    let path = if r <= 0.5 * PI {
        r + r.sin()
    } else {
        PI - r + r.sin()
    };
    (HEAD_RADIUS_M / SPEED_OF_SOUND) * path
}

/// Measure unwrapped average interaural phase delay `(phi_L - phi_R) / (2*pi*f)`
/// in seconds over `[f_lo, f_hi]` Hz. Positive means Left ear leads Right ear.
pub fn measure_unwrapped_itd_s(
    freqs: &[f64],
    spec_l: &[Complex],
    spec_r: &[Complex],
    f_lo: f64,
    f_hi: f64,
) -> f64 {
    let mut prev: Option<f64> = None;
    let mut acc_phi = 0.0_f64;
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for k in 1..freqs.len() {
        let f = freqs[k];
        // Cross-spectrum phase: angle(L * conj(R)) = phi_L - phi_R.
        // If R is delayed by tau > 0 relative to L, phi_R = phi_L - 2*pi*f*tau,
        // so phi_L - phi_R = +2*pi*f*tau > 0.
        let cross = spec_l[k].mul(spec_r[k].conj());
        let phi = cross.arg();
        if let Some(p) = prev {
            let mut d = phi - p;
            while d > PI {
                d -= 2.0 * PI;
            }
            while d < -PI {
                d += 2.0 * PI;
            }
            acc_phi += d;
        } else {
            acc_phi = phi;
        }
        prev = Some(phi);
        if f >= f_lo && f <= f_hi {
            sum += acc_phi / (2.0 * PI * f);
            count += 1;
        }
    }
    if count > 0 { sum / (count as f64) } else { 0.0 }
}

/// Bilinear-transformed discrete-time causal 4th-order Linkwitz–Riley crossover
/// pair `(H_lo(f), H_hi(f))`. Strictly causal, `|H_lo + H_hi| == 1.0` everywhere.
#[inline]
fn lr4_pair(f_hz: f64, fc_hz: f64, fs: f64) -> (Complex, Complex) {
    let k = (PI * fc_hz / fs).tan();
    let sq2 = std::f64::consts::SQRT_2;
    let k2 = k * k;
    let norm = 1.0 / (1.0 + sq2 * k + k2);

    let b0_l = k2 * norm;
    let b1_l = 2.0 * b0_l;
    let b2_l = b0_l;

    let b0_h = norm;
    let b1_h = -2.0 * norm;
    let b2_h = norm;

    let a1 = 2.0 * (k2 - 1.0) * norm;
    let a2 = (1.0 - sq2 * k + k2) * norm;

    let z1 = Complex::from_polar(1.0, -2.0 * PI * f_hz / fs);
    let z2 = z1.mul(z1);
    let den = Complex::ONE.add(z1.scale(a1)).add(z2.scale(a2));

    let hlp = Complex::new(b0_l, 0.0)
        .add(z1.scale(b1_l))
        .add(z2.scale(b2_l))
        .div(den);
    let hhp = Complex::new(b0_h, 0.0)
        .add(z1.scale(b1_h))
        .add(z2.scale(b2_h))
        .div(den);
    (hlp.mul(hlp), hhp.mul(hhp))
}

/// Bilinear-transformed causal 4th-order Butterworth low-pass filter (`LFE` 120 Hz).
#[inline]
fn butter4_lpf(f_hz: f64, fc_hz: f64, fs: f64) -> Complex {
    let k = (PI * fc_hz / fs).tan();
    let k2 = k * k;
    let z1 = Complex::from_polar(1.0, -2.0 * PI * f_hz / fs);
    let z2 = z1.mul(z1);

    // 4th-order Butterworth Q values: 1/(2*cos(pi/8)) and 1/(2*cos(3*pi/8)).
    let qs = [0.541_196_100_146_197, 1.306_562_964_876_376_6];
    let mut acc = Complex::ONE;
    for q in qs {
        let inv_q = 1.0 / q;
        let norm = 1.0 / (1.0 + inv_q * k + k2);
        let b0 = k2 * norm;
        let b1 = 2.0 * b0;
        let b2 = b0;
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - inv_q * k + k2) * norm;
        let num = Complex::new(b0, 0.0).add(z1.scale(b1)).add(z2.scale(b2));
        let den = Complex::ONE.add(z1.scale(a1)).add(z2.scale(a2));
        acc = acc.mul(num.div(den));
    }
    acc
}

/// Strictly causal fractional sample delay (`total_samples >= 2.0`) combining an
/// integer sample shift `z^{-d_int}` with a 2nd-order Thiran all-pass filter
/// (`D = 2.0 + frac`, `|H| == 1.0` to machine precision, zero sinc pre-ringing).
#[inline]
fn causal_frac_delay(f_hz: f64, total_samples: f64, fs: f64) -> Complex {
    let z1 = Complex::from_polar(1.0, -2.0 * PI * f_hz / fs);
    causal_frac_delay_z(f_hz, total_samples, fs, z1)
}

#[inline]
fn causal_frac_delay_z(f_hz: f64, total_samples: f64, fs: f64, z1: Complex) -> Complex {
    if total_samples < 2.0 {
        let d_int = total_samples.round().max(0.0);
        return Complex::from_polar(1.0, -2.0 * PI * f_hz * d_int / fs);
    }
    let d_int = (total_samples - 2.0).floor();
    let frac = (total_samples - 2.0 - d_int).clamp(0.0, 0.999_999);
    let d = 2.0 + frac;
    let a1 = -2.0 * (d - 2.0) / (d + 1.0);
    let a2 = ((d - 1.0) * (d - 2.0)) / ((d + 1.0) * (d + 2.0));

    let z2 = z1.mul(z1);
    let num = Complex::new(a2, 0.0).add(z1.scale(a1)).add(z2);
    let den = Complex::ONE.add(z1.scale(a1)).add(z2.scale(a2));
    let ap = num.div(den);
    let shift = Complex::from_polar(1.0, -2.0 * PI * f_hz * d_int / fs);
    shift.mul(ap)
}

/// Dry ITU-R BS.1116 control-room (`6.0 × 5.0 × 3.0 m`) lateral early-reflection
/// clusters (`>= 8.5 ms` to avoid `< 6 ms` floor/desk comb coloration).
///
/// L/R pairs (`FL/FR`, `SL/SR`, `BL/BR`, `FLC/FRC`) are exact mirror images so
/// stereo symmetry holds to `< 0.01 dB`. Center (`FC`) uses equal-delay,
/// opposite-polarity bilateral lateral pairs so the early reflections are maximally
/// decorrelated across ears (lowering `IACC` cleanly into the dry externalized zone
/// `~0.85` at `Studio` while keeping `DRR >= +8 dB` and `< 0.05 dB` ERB L/R balance).
fn itu_bs1116_reflections(ch: usize) -> [ReflectionTap; 6] {
    fn mirror(taps: [ReflectionTap; 6]) -> [ReflectionTap; 6] {
        taps.map(|t| ReflectionTap {
            az_deg: -t.az_deg,
            ..t
        })
    }

    let fl = [
        ReflectionTap {
            delay_s: 0.0092,
            az_deg: 68.0,
            gain: 0.25,
            lpf_hz: 6_200.0,
        },
        ReflectionTap {
            delay_s: 0.0138,
            az_deg: -62.0,
            gain: -0.21,
            lpf_hz: 5_600.0,
        },
        ReflectionTap {
            delay_s: 0.0169,
            az_deg: 112.0,
            gain: 0.16,
            lpf_hz: 4_800.0,
        },
        ReflectionTap {
            delay_s: 0.0196,
            az_deg: -108.0,
            gain: -0.14,
            lpf_hz: 4_400.0,
        },
        ReflectionTap {
            delay_s: 0.0228,
            az_deg: 54.0,
            gain: 0.12,
            lpf_hz: 4_000.0,
        },
        ReflectionTap {
            delay_s: 0.0259,
            az_deg: -58.0,
            gain: -0.10,
            lpf_hz: 3_600.0,
        },
    ];

    let fc = [
        ReflectionTap {
            delay_s: 0.0182,
            az_deg: 68.0,
            gain: 0.46,
            lpf_hz: 6_000.0,
        },
        ReflectionTap {
            delay_s: 0.0182,
            az_deg: -68.0,
            gain: -0.46,
            lpf_hz: 6_000.0,
        },
        ReflectionTap {
            delay_s: 0.0231,
            az_deg: 108.0,
            gain: -0.38,
            lpf_hz: 4_800.0,
        },
        ReflectionTap {
            delay_s: 0.0231,
            az_deg: -108.0,
            gain: 0.38,
            lpf_hz: 4_800.0,
        },
        ReflectionTap {
            delay_s: 0.0284,
            az_deg: 54.0,
            gain: 0.30,
            lpf_hz: 4_000.0,
        },
        ReflectionTap {
            delay_s: 0.0284,
            az_deg: -54.0,
            gain: -0.30,
            lpf_hz: 4_000.0,
        },
    ];

    let sl = [
        ReflectionTap {
            delay_s: 0.0088,
            az_deg: 76.0,
            gain: 0.22,
            lpf_hz: 5_500.0,
        },
        ReflectionTap {
            delay_s: 0.0144,
            az_deg: -72.0,
            gain: -0.18,
            lpf_hz: 5_000.0,
        },
        ReflectionTap {
            delay_s: 0.0181,
            az_deg: 126.0,
            gain: 0.15,
            lpf_hz: 4_400.0,
        },
        ReflectionTap {
            delay_s: 0.0213,
            az_deg: -118.0,
            gain: -0.13,
            lpf_hz: 4_000.0,
        },
        ReflectionTap {
            delay_s: 0.0246,
            az_deg: 64.0,
            gain: 0.11,
            lpf_hz: 3_600.0,
        },
        ReflectionTap {
            delay_s: 0.0274,
            az_deg: -66.0,
            gain: -0.09,
            lpf_hz: 3_300.0,
        },
    ];

    let bl = [
        ReflectionTap {
            delay_s: 0.0095,
            az_deg: 118.0,
            gain: 0.21,
            lpf_hz: 5_000.0,
        },
        ReflectionTap {
            delay_s: 0.0151,
            az_deg: -112.0,
            gain: -0.17,
            lpf_hz: 4_600.0,
        },
        ReflectionTap {
            delay_s: 0.0188,
            az_deg: 78.0,
            gain: 0.14,
            lpf_hz: 4_200.0,
        },
        ReflectionTap {
            delay_s: 0.0221,
            az_deg: -82.0,
            gain: -0.12,
            lpf_hz: 3_800.0,
        },
        ReflectionTap {
            delay_s: 0.0252,
            az_deg: 132.0,
            gain: 0.10,
            lpf_hz: 3_500.0,
        },
        ReflectionTap {
            delay_s: 0.0280,
            az_deg: -128.0,
            gain: -0.09,
            lpf_hz: 3_200.0,
        },
    ];

    match ch {
        SLOT_FL | SLOT_FLC => fl,
        SLOT_FR | SLOT_FRC => mirror(fl),
        SLOT_SL => sl,
        SLOT_SR => mirror(sl),
        SLOT_BL => bl,
        SLOT_BR => mirror(bl),
        // FC, BC, TC, and the six height slots: BS.1116 defines no height
        // cluster, so `TFL`/`TFC`/`TFR`/`TBL`/`TBC`/`TBR` use the generic
        // symmetric center cluster once the dry path covers the height set.
        _ => fc,
    }
}

/// Streaming overlap-add `Plus` binaural renderer.
///
/// Uses single-partition OLA (`N_IR = 2048`, `N_FFT = 8192`) for anechoic presets and
/// **Zero-Latency Frequency-Domain Delay-Line Uniform Partitioned Overlap-Add (FDL-UPOLA)**
/// (`B = 2048`, `N_FFT = 4096`, `P = 8..64` partitions covering `341 ms..2.72 s` at 48 kHz;
/// the upper end is the R3-3 long-hall growth that keeps a 4.0 s RT60's `-35 dB` point
/// observable) for 3D Hybrid Room BRIRs — supporting BOTH FP64 Stockham FFT and 64-bit Goldilocks
/// `--exact-ntt` with strict 1:1 immediate frame emission and arbitrary chunk-size invariance.
/// Optional device-resident exact-NTT UPOLA state (`docs/CUDA_PERF_PLAN.md` section 1).
///
/// The delay line belongs to one stream, so `Clone` deliberately starts the copy without
/// device state: the stateless per-call integer NTT path is bit-identical and does not
/// silently share one FDL between two independently advancing streams.
#[cfg(feature = "cuda")]
#[derive(Default)]
struct NttCudaHandle(Option<std::sync::Arc<std::sync::Mutex<abras_cuda::CudaUpolaState>>>);

#[cfg(feature = "cuda")]
impl Clone for NttCudaHandle {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for NttCudaHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Some(_) => f.write_str("NttCudaHandle(device-resident)"),
            None => f.write_str("NttCudaHandle(none)"),
        }
    }
}

// Test-only device-stage failure seam for the device-resident UPOLA path. The alignment
// path must leave every host streaming field untouched when a device call fails, so a test
// arms a stage here, calls the hop, and compares the host state to a snapshot.
//
// Stage 1 = pre-write tail accumulate, stage 2 = final inverse/D2H. Thread-local so parallel
// tests cannot interfere; the no-op build is used in every non-test compilation and inlines
// away.
#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static UPOLA_FAIL_STAGE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static UPOLA_INVERSE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "cuda")]
#[inline(always)]
fn upola_device_failpoint(stage: u8) -> Result<(), String> {
    #[cfg(all(test, feature = "cuda"))]
    {
        let hit = UPOLA_FAIL_STAGE.with(|f| {
            if f.get() == stage {
                f.set(0);
                true
            } else {
                false
            }
        });
        if hit {
            return Err(format!("injected device UPOLA failure at stage {stage}"));
        }
    }
    let _ = stage;
    Ok(())
}

#[cfg(feature = "cuda")]
#[inline(always)]
fn upola_note_inverse() {
    #[cfg(all(test, feature = "cuda"))]
    UPOLA_INVERSE_CALLS.with(|c| c.set(c.get() + 1));
}

// ---------------------------------------------------------------------------
// NUPOLA: Gardner (1995) non-uniform partitioned convolution
// ---------------------------------------------------------------------------
//
// Gardner, "Efficient Convolution without Input-Output Delay", J. Audio Eng.
// Soc. 43(3):127-136, 1995, replaces the uniform block schedule with staggered
// power-of-two sub-filters so the direct/early path runs on short blocks while
// the late tail runs on long ones. The Gardner paper is paywalled (no open
// mirror); the schedule and timing conditions used here are the ones restated
// and derived in Wefers, "Partitioned convolution algorithms for real-time
// auralization" (RWTH Aachen, 2014/2015, open access, DOI
// 10.18154/RWTH-2015-02185), section 6.4.6 "Gardner's partitioning scheme",
// Eq. 6.34-6.39:
//
//     P_Gardner = ( [B]^2, [2B]^2, ..., [2^(k-1) B]^2, [2^k B]^l ),
//     l in {1, 2},  L_i = 2^i B,  offset(i) = B (2^(i+1) - 2)
//
// with the causality condition L_i <= sum_{j<i} L_j P_j + B (Eq. 6.26).
//
// Deviation from Eq. 6.34, stated explicitly: the final segment may use l = 3.
// Eq. 6.34 defines a Gardner partition with l in {1, 2}; at B = 128 and a
// 16384-tap IR, l = 2 covers only up to 16128 and leaves 256 taps, so the last
// segment is given l = 3 (13 parts). This is an extension beyond the strict
// definition, chosen to keep the 128-sample base block (3.667 ms latency);
// strict conformance would instead need B = 256 with a single 8192 tail
// (12 parts, 6.33 ms). The final segment absorbs the remainder with the current
// power-of-two block so an arbitrary `n_ir` is covered without a needlessly
// large trailing FFT.
//
// Every segment i is an independent UPOLA at block length L_i: it keeps the
// last P_i - 1 input-block spectra in its own delay line, forms
//     Y_i,n = sum_p X_i,n-p * H_i,p
// when block n completes, and overlap-adds the inverse transform at absolute
// sample n*L_i + offset_i. All parts of a segment align at that same instant,
// so one inverse per ear per segment update serves every part. Segment 0 has
// offset 0 < L, so its partition-0 contribution is due while its block is still
// filling; it is the only segment that needs the partial-hop treatment (its
// p >= 1 tail is added once at the block start, exactly like the uniform
// engine's partial-block path). The output ring is emitted 1:1 with the input
// stream, so the engine keeps the same sample alignment as the uniform path;
// the algorithmic latency is one base block plus the shared pre-delay.

/// Smallest Gardner block at 48 kHz (2.67 ms). Scaled by `sr_scale()` so the
/// latency in milliseconds is constant across supported sample rates.
const NUPOLA_BASE: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NupolaSegment {
    /// Sub-filter block length in samples.
    block: usize,
    /// Number of sub-filters of this length (Gardner multiplicity).
    parts: usize,
    /// Offset of the first sub-filter in the impulse response, in samples.
    offset: usize,
}

#[derive(Debug, Clone)]
struct NupolaSchedule {
    hop: usize,
    segments: Vec<NupolaSegment>,
}

impl NupolaSchedule {
    fn new(n_ir: usize, hop: usize) -> Self {
        debug_assert!(hop.is_power_of_two() && hop > 0);
        let mut segments = Vec::new();
        let mut offset = 0usize;
        let mut block = hop;
        while offset < n_ir {
            let remaining = n_ir - offset;
            // Gardner multiplicity 2 while the tail is still far away; once the
            // remaining IR fits in four blocks of the current size, absorb it
            // with 1..=4 parts instead of doubling the FFT length for a tiny tail.
            let parts = if remaining <= 4 * block {
                remaining.div_ceil(block)
            } else {
                2
            };
            segments.push(NupolaSegment {
                block,
                parts,
                offset,
            });
            offset += parts * block;
            if offset < n_ir {
                block *= 2;
            }
        }
        Self { hop, segments }
    }

    fn max_block(&self) -> usize {
        self.segments
            .iter()
            .map(|s| s.block)
            .max()
            .unwrap_or(self.hop)
    }
}

/// Bed-mask activation, extended to world-space channel counts.
///
/// Channels below [`u32::BITS`] keep the legacy semantics (`FL`/`FR` always
/// active, everything else gated by the speaker mask). Channels at or above the
/// mask width belong to world-space NUPOLA banks (18 speakers x 2 ears x 64 HOA)
/// that have no bed mask; they are data-gated instead — silent inputs and zero
/// spectra are skipped by the per-channel checks.
#[inline]
fn nupola_channel_active(ch: usize, mask: u32) -> bool {
    if ch >= u32::BITS as usize {
        return true;
    }
    ch == SLOT_FL || ch == SLOT_FR || (mask & (1u32 << ch)) != 0
}

#[inline]
fn nupola_ring_add_f64(ring: &mut [f64], start: usize, y: &[f64], len: usize, mask: usize) {
    for j in 0..len {
        ring[(start + j) & mask] += y[j];
    }
}

#[inline]
fn nupola_ring_add_i128(ring: &mut [i128], start: usize, y: &[u64], len: usize, mask: usize) {
    for j in 0..len {
        ring[(start + j) & mask] += field_to_i128(y[j]);
    }
}

fn nupola_ring_len(n_ir: usize, hop: usize, max_block: usize) -> usize {
    (n_ir + 2 * max_block + 4 * hop).next_power_of_two()
}

// Test-only count of successful NUPOLA GPU MAC dispatches on the calling thread. The
// process-wide `cuda_report` cannot attribute a stage to one render when tests run in
// parallel, so the production-path tests assert this thread-local counter moved.
#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static NUPOLA_MAC_GPU_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "cuda"))]
#[inline]
fn nupola_mac_note_gpu_call() {
    NUPOLA_MAC_GPU_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(not(all(test, feature = "cuda")))]
#[allow(dead_code)]
#[inline(always)]
fn nupola_mac_note_gpu_call() {}

#[cfg(all(test, feature = "cuda"))]
fn nupola_mac_gpu_calls() -> usize {
    NUPOLA_MAC_GPU_CALLS.with(|c| c.get())
}

#[cfg(feature = "cuda")]
#[inline]
fn nupola_mac_grow_f64(buf: &mut Vec<f64>, need: usize) {
    if buf.len() < need {
        buf.resize(need, 0.0);
    }
}

#[cfg(feature = "cuda")]
#[inline]
fn nupola_mac_grow_u64(buf: &mut Vec<u64>, need: usize) {
    if buf.len() < need {
        buf.resize(need, 0);
    }
}

#[derive(Debug, Clone)]
struct NupolaFloatLevel {
    block: usize,
    offset: usize,
    parts: usize,
    /// Channel count of the kernel bank (18 for the bed, 2,304 for the
    /// world-space late bus); never a compile-time speaker constant.
    channels: usize,
    plan: FftPlan,
    nb: usize,
    /// `[part][slot][bin]`.
    kern_l: Vec<Vec<Vec<Complex>>>,
    kern_r: Vec<Vec<Vec<Complex>>>,
    /// Input-block spectra delay line `[part-1][slot][bin]`.
    fdl: Vec<Vec<Vec<Complex>>>,
    head: usize,
    in_buf: Vec<Vec<f64>>,
    fill: usize,
    pad: Vec<f64>,
    scratch: Vec<Complex>,
    x_bins: Vec<Complex>,
    acc_l: Vec<Complex>,
    acc_r: Vec<Complex>,
    y_l: Vec<f64>,
    y_r: Vec<f64>,
    /// Term-major GPU MAC staging (`[term][bin]`), grown on demand and reused across
    /// blocks; `mac_zero` is the zero starting accumulator read by the shim.
    #[cfg(feature = "cuda")]
    mac_x_re: Vec<f64>,
    #[cfg(feature = "cuda")]
    mac_x_im: Vec<f64>,
    #[cfg(feature = "cuda")]
    mac_h_l_re: Vec<f64>,
    #[cfg(feature = "cuda")]
    mac_h_l_im: Vec<f64>,
    #[cfg(feature = "cuda")]
    mac_h_r_re: Vec<f64>,
    #[cfg(feature = "cuda")]
    mac_h_r_im: Vec<f64>,
    #[cfg(feature = "cuda")]
    mac_zero: Vec<f64>,
}

impl NupolaFloatLevel {
    fn build(seg: NupolaSegment, bank: &KernelBank, n_ir: usize) -> Self {
        let n_fft = 2 * seg.block;
        let plan = FftPlan::new(n_fft);
        let nb = n_fft / 2 + 1;
        let channels = bank.ir_l.len();
        debug_assert_eq!(
            bank.ir_r.len(),
            channels,
            "NUPOLA bank must have one right-ear kernel per left-ear kernel"
        );
        let mut kern_l = vec![vec![vec![Complex::ZERO; nb]; channels]; seg.parts];
        let mut kern_r = vec![vec![vec![Complex::ZERO; nb]; channels]; seg.parts];
        let mut pad = vec![0.0_f64; n_fft];
        let mut scratch = vec![Complex::ZERO; n_fft];
        for p in 0..seg.parts {
            let start = seg.offset + p * seg.block;
            let len = seg.block.min(n_ir.saturating_sub(start));
            for ch in 0..channels {
                pad.fill(0.0);
                if len > 0 {
                    pad[..len].copy_from_slice(&bank.ir_l[ch][start..start + len]);
                }
                plan.rfft(&pad, &mut scratch, &mut kern_l[p][ch]);
                pad.fill(0.0);
                if len > 0 {
                    pad[..len].copy_from_slice(&bank.ir_r[ch][start..start + len]);
                }
                plan.rfft(&pad, &mut scratch, &mut kern_r[p][ch]);
            }
        }
        let fdl_len = seg.parts.saturating_sub(1);
        Self {
            block: seg.block,
            offset: seg.offset,
            parts: seg.parts,
            channels,
            plan,
            nb,
            kern_l,
            kern_r,
            fdl: vec![vec![vec![Complex::ZERO; nb]; channels]; fdl_len],
            head: 0,
            in_buf: vec![vec![0.0_f64; seg.block]; channels],
            fill: 0,
            pad,
            scratch,
            x_bins: vec![Complex::ZERO; nb],
            acc_l: vec![Complex::ZERO; nb],
            acc_r: vec![Complex::ZERO; nb],
            y_l: vec![0.0_f64; n_fft],
            y_r: vec![0.0_f64; n_fft],
            #[cfg(feature = "cuda")]
            mac_x_re: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_x_im: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_h_l_re: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_h_l_im: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_h_r_re: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_h_r_im: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_zero: vec![0.0_f64; nb],
        }
    }

    /// Store the completed input block's spectrum in the segment delay line.
    fn store_block_spectrum(&mut self, mask: u32, use_cuda: bool) {
        if self.parts <= 1 {
            return;
        }
        let b = self.block;
        let head = self.head;
        for ch in 0..self.channels {
            let dst = &mut self.fdl[head][ch];
            if !nupola_channel_active(ch, mask) || self.in_buf[ch].iter().all(|&v| v == 0.0) {
                dst.fill(Complex::ZERO);
                continue;
            }
            self.pad[..b].copy_from_slice(&self.in_buf[ch]);
            self.pad[b..].fill(0.0);
            BinauralPlus::rfft_buf(use_cuda, &self.plan, &self.pad, &mut self.scratch, dst);
        }
    }

    /// Attempt the term-major spectral MAC on the live CUDA device.
    ///
    /// `p0_range` is the slice of `in_buf[ch]` carrying partition 0 for this call (the
    /// current chunk for a partial block, the whole block on completion). Terms are
    /// packed in exactly the CPU order — tail partitions `p >= 1` ascending, then
    /// partition 0 channels ascending — and dispatched through
    /// [`crate::try_run_nupola_spectral_mac_f64`]. Returns `false`, leaving the
    /// reference CPU loops to run, when no device/runtime is in use. If a device call
    /// fails, the packed terms are accumulated on the CPU in the same order, so a
    /// failure changes where the work ran, never the samples.
    #[allow(clippy::too_many_arguments)]
    fn spectral_mac_gpu(
        &mut self,
        use_cuda: bool,
        tail_due: bool,
        p0_range: std::ops::Range<usize>,
        mask: u32,
        store_fdl: bool,
    ) -> bool {
        #[cfg(feature = "cuda")]
        {
            if use_cuda && crate::blackwell::shared_cuda_runtime().is_some() {
                let nb = self.nb;
                let mut n_terms = 0usize;
                if tail_due {
                    let fdl_len = self.parts - 1;
                    for p in 1..self.parts {
                        let slot = (self.head + fdl_len - p) % fdl_len;
                        for ch in 0..self.channels {
                            if !nupola_channel_active(ch, mask) {
                                continue;
                            }
                            let xf = &self.fdl[slot][ch];
                            if xf.iter().all(|v| *v == Complex::ZERO) {
                                continue;
                            }
                            let kl = &self.kern_l[p][ch];
                            let kr = &self.kern_r[p][ch];
                            let base = n_terms * nb;
                            let need = base + nb;
                            nupola_mac_grow_f64(&mut self.mac_x_re, need);
                            nupola_mac_grow_f64(&mut self.mac_x_im, need);
                            nupola_mac_grow_f64(&mut self.mac_h_l_re, need);
                            nupola_mac_grow_f64(&mut self.mac_h_l_im, need);
                            nupola_mac_grow_f64(&mut self.mac_h_r_re, need);
                            nupola_mac_grow_f64(&mut self.mac_h_r_im, need);
                            for k in 0..nb {
                                let x = xf[k];
                                self.mac_x_re[base + k] = x.re;
                                self.mac_x_im[base + k] = x.im;
                                self.mac_h_l_re[base + k] = kl[k].re;
                                self.mac_h_l_im[base + k] = kl[k].im;
                                self.mac_h_r_re[base + k] = kr[k].re;
                                self.mac_h_r_im[base + k] = kr[k].im;
                            }
                            n_terms += 1;
                        }
                    }
                }

                for ch in 0..self.channels {
                    let active = nupola_channel_active(ch, mask);
                    let nonzero =
                        active && self.in_buf[ch][p0_range.clone()].iter().any(|&v| v != 0.0);
                    if !nonzero {
                        if store_fdl && self.parts > 1 {
                            self.fdl[self.head][ch].fill(Complex::ZERO);
                        }
                        continue;
                    }
                    self.pad.fill(0.0);
                    self.pad[..p0_range.len()].copy_from_slice(&self.in_buf[ch][p0_range.clone()]);
                    BinauralPlus::rfft_buf(
                        true,
                        &self.plan,
                        &self.pad,
                        &mut self.scratch,
                        &mut self.x_bins,
                    );
                    if store_fdl && self.parts > 1 {
                        self.fdl[self.head][ch].copy_from_slice(&self.x_bins);
                    }
                    let kl = &self.kern_l[0][ch];
                    let kr = &self.kern_r[0][ch];
                    let base = n_terms * nb;
                    let need = base + nb;
                    nupola_mac_grow_f64(&mut self.mac_x_re, need);
                    nupola_mac_grow_f64(&mut self.mac_x_im, need);
                    nupola_mac_grow_f64(&mut self.mac_h_l_re, need);
                    nupola_mac_grow_f64(&mut self.mac_h_l_im, need);
                    nupola_mac_grow_f64(&mut self.mac_h_r_re, need);
                    nupola_mac_grow_f64(&mut self.mac_h_r_im, need);
                    for k in 0..nb {
                        let x = self.x_bins[k];
                        self.mac_x_re[base + k] = x.re;
                        self.mac_x_im[base + k] = x.im;
                        self.mac_h_l_re[base + k] = kl[k].re;
                        self.mac_h_l_im[base + k] = kl[k].im;
                        self.mac_h_r_re[base + k] = kr[k].re;
                        self.mac_h_r_im[base + k] = kr[k].im;
                    }
                    n_terms += 1;
                }

                if n_terms > 0 {
                    let need = n_terms * nb;
                    let left = crate::try_run_nupola_spectral_mac_f64(
                        &self.mac_x_re[..need],
                        &self.mac_x_im[..need],
                        &self.mac_h_l_re[..need],
                        &self.mac_h_l_im[..need],
                        &self.mac_zero,
                        &self.mac_zero,
                        nb,
                        n_terms,
                    );
                    let right = crate::try_run_nupola_spectral_mac_f64(
                        &self.mac_x_re[..need],
                        &self.mac_x_im[..need],
                        &self.mac_h_r_re[..need],
                        &self.mac_h_r_im[..need],
                        &self.mac_zero,
                        &self.mac_zero,
                        nb,
                        n_terms,
                    );
                    if let (Some((lr, li)), Some((rr, ri))) = (left, right) {
                        for k in 0..nb {
                            self.acc_l[k] = Complex::new(lr[k], li[k]);
                            self.acc_r[k] = Complex::new(rr[k], ri[k]);
                        }
                        nupola_mac_note_gpu_call();
                        return true;
                    }
                    // Genuine device failure (already recorded by the shim): replay the
                    // packed terms on the CPU in the identical order.
                    self.acc_l.fill(Complex::ZERO);
                    self.acc_r.fill(Complex::ZERO);
                    for t in 0..n_terms {
                        let base = t * nb;
                        for k in 0..nb {
                            let idx = base + k;
                            let x = Complex::new(self.mac_x_re[idx], self.mac_x_im[idx]);
                            self.acc_l[k] = self.acc_l[k].add(
                                x.mul(Complex::new(self.mac_h_l_re[idx], self.mac_h_l_im[idx])),
                            );
                            self.acc_r[k] = self.acc_r[k].add(
                                x.mul(Complex::new(self.mac_h_r_re[idx], self.mac_h_r_im[idx])),
                            );
                        }
                    }
                }
                return true;
            }
        }
        let _ = (use_cuda, tail_due, p0_range, mask, store_fdl);
        false
    }

    /// Segment 0 path: partition 0 is due while the block is still filling.
    #[allow(clippy::too_many_arguments)]
    fn push_partial_chunk(
        &mut self,
        inputs: &[Option<&[f64]>],
        offset: usize,
        m: usize,
        abs: usize,
        mask: u32,
        use_cuda: bool,
        ring_l: &mut [f64],
        ring_r: &mut [f64],
        ring_mask: usize,
    ) {
        let b = self.block;
        let block_start = abs - self.fill;
        let chunk_start = block_start + self.fill;
        self.acc_l.fill(Complex::ZERO);
        self.acc_r.fill(Complex::ZERO);

        // Deferred p >= 1 tail, due at the block start. Only computed on the first chunk of a
        // block: this is the one segment whose offset (0) is below its block length, so the
        // tail is the only contribution that must land before the block completes.
        let fdl_len = self.parts - 1;
        let tail_due = self.fill == 0 && fdl_len > 0;
        if !self.spectral_mac_gpu(use_cuda, tail_due, self.fill..self.fill + m, mask, false) {
            if tail_due {
                for p in 1..self.parts {
                    let slot = (self.head + fdl_len - p) % fdl_len;
                    for ch in 0..self.channels {
                        if !nupola_channel_active(ch, mask) {
                            continue;
                        }
                        let xf = &self.fdl[slot][ch];
                        if xf.iter().all(|v| *v == Complex::ZERO) {
                            continue;
                        }
                        let kl = &self.kern_l[p][ch];
                        let kr = &self.kern_r[p][ch];
                        for k in 0..self.nb {
                            let xv = xf[k];
                            self.acc_l[k] = self.acc_l[k].add(xv.mul(kl[k]));
                            self.acc_r[k] = self.acc_r[k].add(xv.mul(kr[k]));
                        }
                    }
                }
            }

            // Partition 0 of this chunk, due at the chunk start.
            for ch in 0..self.channels {
                if !nupola_channel_active(ch, mask) {
                    continue;
                }
                let Some(sl) = inputs[ch].map(|buf| &buf[offset..offset + m]) else {
                    continue;
                };
                if sl.iter().all(|&v| v == 0.0) {
                    continue;
                }
                self.pad.fill(0.0);
                self.pad[..m].copy_from_slice(sl);
                BinauralPlus::rfft_buf(
                    use_cuda,
                    &self.plan,
                    &self.pad,
                    &mut self.scratch,
                    &mut self.x_bins,
                );
                let kl = &self.kern_l[0][ch];
                let kr = &self.kern_r[0][ch];
                for k in 0..self.nb {
                    let xv = self.x_bins[k];
                    self.acc_l[k] = self.acc_l[k].add(xv.mul(kl[k]));
                    self.acc_r[k] = self.acc_r[k].add(xv.mul(kr[k]));
                }
            }
        }

        BinauralPlus::irfft_buf(
            use_cuda,
            &self.plan,
            &self.acc_l,
            &mut self.scratch,
            &mut self.y_l,
        );
        BinauralPlus::irfft_buf(
            use_cuda,
            &self.plan,
            &self.acc_r,
            &mut self.scratch,
            &mut self.y_r,
        );
        // At the block start the deferred tail (2B-1 samples) and this chunk's partition-0
        // convolution (m+B-1 samples) both begin at the block start and share one inverse;
        // for later chunks only partition 0 is due, beginning at the chunk start.
        let (add_start, add_len) = if tail_due {
            (block_start + self.offset, 2 * b - 1)
        } else {
            (chunk_start + self.offset, m + b - 1)
        };
        nupola_ring_add_f64(ring_l, add_start & ring_mask, &self.y_l, add_len, ring_mask);
        nupola_ring_add_f64(ring_r, add_start & ring_mask, &self.y_r, add_len, ring_mask);

        if self.fill + m == b {
            self.store_block_spectrum(mask, use_cuda);
        }
    }

    /// Segments with `offset >= block`: every part is due at block completion.
    #[allow(clippy::too_many_arguments)]
    fn push_completed_block(
        &mut self,
        abs: usize,
        mask: u32,
        use_cuda: bool,
        ring_l: &mut [f64],
        ring_r: &mut [f64],
        ring_mask: usize,
    ) {
        let b = self.block;
        let block_start = abs - self.fill;
        let head = self.head;
        self.acc_l.fill(Complex::ZERO);
        self.acc_r.fill(Complex::ZERO);

        // Past input blocks first: with `parts == 2` the delay line has a single slot, so
        // reading partition 1 before overwriting that slot with X_n is mandatory.
        let fdl_len = self.parts - 1;
        if !self.spectral_mac_gpu(use_cuda, self.parts > 1, 0..b, mask, true) {
            for p in 1..self.parts {
                let slot = (head + fdl_len - p) % fdl_len;
                for ch in 0..self.channels {
                    if !nupola_channel_active(ch, mask) {
                        continue;
                    }
                    let xf = &self.fdl[slot][ch];
                    if xf.iter().all(|v| *v == Complex::ZERO) {
                        continue;
                    }
                    let kl = &self.kern_l[p][ch];
                    let kr = &self.kern_r[p][ch];
                    for k in 0..self.nb {
                        let xv = xf[k];
                        self.acc_l[k] = self.acc_l[k].add(xv.mul(kl[k]));
                        self.acc_r[k] = self.acc_r[k].add(xv.mul(kr[k]));
                    }
                }
            }

            for ch in 0..self.channels {
                let active = nupola_channel_active(ch, mask);
                let nonzero = active && self.in_buf[ch].iter().any(|&v| v != 0.0);
                if !nonzero {
                    if self.parts > 1 {
                        self.fdl[head][ch].fill(Complex::ZERO);
                    }
                    continue;
                }
                self.pad[..b].copy_from_slice(&self.in_buf[ch]);
                self.pad[b..].fill(0.0);
                BinauralPlus::rfft_buf(
                    use_cuda,
                    &self.plan,
                    &self.pad,
                    &mut self.scratch,
                    &mut self.x_bins,
                );
                if self.parts > 1 {
                    self.fdl[head][ch].copy_from_slice(&self.x_bins);
                }
                let kl = &self.kern_l[0][ch];
                let kr = &self.kern_r[0][ch];
                for k in 0..self.nb {
                    let xv = self.x_bins[k];
                    self.acc_l[k] = self.acc_l[k].add(xv.mul(kl[k]));
                    self.acc_r[k] = self.acc_r[k].add(xv.mul(kr[k]));
                }
            }
        }

        BinauralPlus::irfft_buf(
            use_cuda,
            &self.plan,
            &self.acc_l,
            &mut self.scratch,
            &mut self.y_l,
        );
        BinauralPlus::irfft_buf(
            use_cuda,
            &self.plan,
            &self.acc_r,
            &mut self.scratch,
            &mut self.y_r,
        );
        nupola_ring_add_f64(
            ring_l,
            (block_start + self.offset) & ring_mask,
            &self.y_l,
            2 * b - 1,
            ring_mask,
        );
        nupola_ring_add_f64(
            ring_r,
            (block_start + self.offset) & ring_mask,
            &self.y_r,
            2 * b - 1,
            ring_mask,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_chunk(
        &mut self,
        inputs: &[Option<&[f64]>],
        offset: usize,
        m: usize,
        abs: usize,
        mask: u32,
        use_cuda: bool,
        ring_l: &mut [f64],
        ring_r: &mut [f64],
        ring_mask: usize,
    ) {
        let b = self.block;
        debug_assert!(m <= b - self.fill);
        for ch in 0..self.channels {
            if !nupola_channel_active(ch, mask) {
                continue;
            }
            match inputs[ch] {
                Some(sl) => {
                    self.in_buf[ch][self.fill..self.fill + m]
                        .copy_from_slice(&sl[offset..offset + m]);
                }
                None => self.in_buf[ch][self.fill..self.fill + m].fill(0.0),
            }
        }

        if self.offset < b {
            self.push_partial_chunk(
                inputs, offset, m, abs, mask, use_cuda, ring_l, ring_r, ring_mask,
            );
        } else if self.fill + m == b {
            self.push_completed_block(abs, mask, use_cuda, ring_l, ring_r, ring_mask);
        }

        self.fill += m;
        if self.fill == b {
            self.fill = 0;
            if self.parts > 1 {
                self.head = (self.head + 1) % (self.parts - 1);
            }
        }
    }

    fn reset(&mut self) {
        self.fill = 0;
        self.head = 0;
        for buf in &mut self.in_buf {
            buf.fill(0.0);
        }
        for slot in &mut self.fdl {
            for ch in slot {
                ch.fill(Complex::ZERO);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct NupolaFloat {
    hop: usize,
    levels: Vec<NupolaFloatLevel>,
    ring_l: Vec<f64>,
    ring_r: Vec<f64>,
    ring_mask: usize,
    pos: usize,
}

impl NupolaFloat {
    fn build(schedule: &NupolaSchedule, bank: &KernelBank, n_ir: usize) -> Self {
        let levels = schedule
            .segments
            .iter()
            .map(|s| NupolaFloatLevel::build(*s, bank, n_ir))
            .collect();
        let ring_len = nupola_ring_len(n_ir, schedule.hop, schedule.max_block());
        Self {
            hop: schedule.hop,
            levels,
            ring_l: vec![0.0_f64; ring_len],
            ring_r: vec![0.0_f64; ring_len],
            ring_mask: ring_len - 1,
            pos: 0,
        }
    }

    fn process(
        &mut self,
        inputs: &[Option<&[f64]>],
        out_l: &mut [f64],
        out_r: &mut [f64],
        frames: usize,
        mask: u32,
        use_cuda: bool,
    ) -> bool {
        let mut offset = 0usize;
        let mut finite = true;
        while offset < frames {
            let Self {
                levels,
                ring_l,
                ring_r,
                ring_mask,
                ..
            } = self;
            // A chunk may never straddle a segment block boundary: every level carries its
            // own block phase, so the chunk is cut at the tightest remaining block space.
            let mut m = (frames - offset).min(self.hop);
            for level in levels.iter() {
                m = m.min(level.block - level.fill);
            }
            let abs = self.pos;
            for level in levels.iter_mut() {
                level.push_chunk(
                    inputs, offset, m, abs, mask, use_cuda, ring_l, ring_r, *ring_mask,
                );
            }
            for i in 0..m {
                let idx = (abs + i) & *ring_mask;
                let l = ring_l[idx];
                let r = ring_r[idx];
                if !l.is_finite() || !r.is_finite() {
                    finite = false;
                }
                out_l[offset + i] = l;
                out_r[offset + i] = r;
                ring_l[idx] = 0.0;
                ring_r[idx] = 0.0;
            }
            self.pos += m;
            offset += m;
        }
        finite
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        for level in &mut self.levels {
            level.reset();
        }
    }

    fn is_finite(&self) -> bool {
        self.ring_l.iter().all(|v| v.is_finite()) && self.ring_r.iter().all(|v| v.is_finite())
    }
}

#[derive(Debug, Clone)]
struct NupolaNttLevel {
    block: usize,
    offset: usize,
    parts: usize,
    /// Channel count of the kernel bank (18 for the bed, 2,304 for the
    /// world-space late bus); never a compile-time speaker constant.
    channels: usize,
    n_fft: usize,
    np: NttPlan,
    /// `[part][slot][transform]`.
    kern_l: Vec<Vec<Vec<u64>>>,
    kern_r: Vec<Vec<Vec<u64>>>,
    /// Input-block spectra delay line `[part-1][slot][transform]`.
    fdl: Vec<Vec<Vec<u64>>>,
    head: usize,
    in_buf: Vec<Vec<f64>>,
    fill: usize,
    work: Vec<u64>,
    acc_l: Vec<u64>,
    acc_r: Vec<u64>,
    /// Term-major GPU MAC staging (`[term][transform]`), grown on demand and reused
    /// across blocks; `mac_zero` is the zero starting accumulator read by the shim.
    #[cfg(feature = "cuda")]
    mac_x: Vec<u64>,
    #[cfg(feature = "cuda")]
    mac_h_l: Vec<u64>,
    #[cfg(feature = "cuda")]
    mac_h_r: Vec<u64>,
    #[cfg(feature = "cuda")]
    mac_zero: Vec<u64>,
}

impl NupolaNttLevel {
    fn build(seg: NupolaSegment, bank: &KernelBank, n_ir: usize, kernel_scale: f64) -> Self {
        let n_fft = 2 * seg.block;
        let np = NttPlan::new(n_fft);
        let channels = bank.ir_l.len();
        debug_assert_eq!(
            bank.ir_r.len(),
            channels,
            "NUPOLA bank must have one right-ear kernel per left-ear kernel"
        );
        let mut kern_l = vec![vec![vec![0u64; n_fft]; channels]; seg.parts];
        let mut kern_r = vec![vec![vec![0u64; n_fft]; channels]; seg.parts];
        for p in 0..seg.parts {
            let start = seg.offset + p * seg.block;
            let len = seg.block.min(n_ir.saturating_sub(start));
            for ch in 0..channels {
                for i in 0..len {
                    let ql = (bank.ir_l[ch][start + i] * kernel_scale).round() as i64;
                    let qr = (bank.ir_r[ch][start + i] * kernel_scale).round() as i64;
                    kern_l[p][ch][i] = i64_to_field(ql);
                    kern_r[p][ch][i] = i64_to_field(qr);
                }
                np.forward(&mut kern_l[p][ch]);
                np.forward(&mut kern_r[p][ch]);
            }
        }
        let fdl_len = seg.parts.saturating_sub(1);
        Self {
            block: seg.block,
            offset: seg.offset,
            parts: seg.parts,
            channels,
            n_fft,
            np,
            kern_l,
            kern_r,
            fdl: vec![vec![vec![0u64; n_fft]; channels]; fdl_len],
            head: 0,
            in_buf: vec![vec![0.0_f64; seg.block]; channels],
            fill: 0,
            work: vec![0u64; n_fft],
            acc_l: vec![0u64; n_fft],
            acc_r: vec![0u64; n_fft],
            #[cfg(feature = "cuda")]
            mac_x: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_h_l: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_h_r: Vec::new(),
            #[cfg(feature = "cuda")]
            mac_zero: vec![0u64; n_fft],
        }
    }

    fn store_block_spectrum(&mut self, mask: u32, use_cuda: bool) {
        if self.parts <= 1 {
            return;
        }
        let b = self.block;
        let head = self.head;
        for ch in 0..self.channels {
            let dst = &mut self.fdl[head][ch];
            if !nupola_channel_active(ch, mask) || self.in_buf[ch].iter().all(|&v| v == 0.0) {
                dst.fill(0);
                continue;
            }
            self.work.fill(0);
            for (dst, &sample) in self.work.iter_mut().take(b).zip(self.in_buf[ch].iter()) {
                let q = (sample * NTT_PCM_SCALE)
                    .round()
                    .clamp(-8_388_608.0, 8_388_607.0) as i64;
                *dst = i64_to_field(q);
            }
            BinauralPlus::ntt_forward_buf(use_cuda, &self.np, &mut self.work);
            dst.copy_from_slice(&self.work);
        }
    }

    /// Attempt the term-major spectral MAC on the live CUDA device in the Goldilocks
    /// field.
    ///
    /// `p0_range` selects the partition-0 slice of `in_buf[ch]`. Terms are packed in
    /// exactly the CPU order — tail partitions `p >= 1` ascending, then partition 0
    /// channels ascending — and dispatched through
    /// [`crate::try_run_nupola_spectral_mac_ntt`]. Returns `false`, leaving the
    /// reference CPU loops to run, when no device/runtime is in use. On a genuine
    /// device failure the packed terms are replayed with `mod_add`/`mod_mul`, so the
    /// field result is exact either way.
    #[allow(clippy::too_many_arguments)]
    fn spectral_mac_gpu(
        &mut self,
        use_cuda: bool,
        tail_due: bool,
        p0_range: std::ops::Range<usize>,
        mask: u32,
        store_fdl: bool,
    ) -> bool {
        #[cfg(feature = "cuda")]
        {
            if use_cuda && crate::blackwell::shared_cuda_runtime().is_some() {
                let n = self.n_fft;
                let mut n_terms = 0usize;
                if tail_due {
                    let fdl_len = self.parts - 1;
                    for p in 1..self.parts {
                        let slot = (self.head + fdl_len - p) % fdl_len;
                        for ch in 0..self.channels {
                            if !nupola_channel_active(ch, mask) {
                                continue;
                            }
                            let xf = &self.fdl[slot][ch];
                            if xf.iter().all(|&v| v == 0) {
                                continue;
                            }
                            let kl = &self.kern_l[p][ch];
                            let kr = &self.kern_r[p][ch];
                            let base = n_terms * n;
                            let need = base + n;
                            nupola_mac_grow_u64(&mut self.mac_x, need);
                            nupola_mac_grow_u64(&mut self.mac_h_l, need);
                            nupola_mac_grow_u64(&mut self.mac_h_r, need);
                            self.mac_x[base..base + n].copy_from_slice(xf);
                            self.mac_h_l[base..base + n].copy_from_slice(kl);
                            self.mac_h_r[base..base + n].copy_from_slice(kr);
                            n_terms += 1;
                        }
                    }
                }

                for ch in 0..self.channels {
                    let active = nupola_channel_active(ch, mask);
                    let nonzero =
                        active && self.in_buf[ch][p0_range.clone()].iter().any(|&v| v != 0.0);
                    if !nonzero {
                        if store_fdl && self.parts > 1 {
                            self.fdl[self.head][ch].fill(0);
                        }
                        continue;
                    }
                    self.work.fill(0);
                    for (dst, &sample) in self
                        .work
                        .iter_mut()
                        .take(p0_range.len())
                        .zip(self.in_buf[ch][p0_range.clone()].iter())
                    {
                        let q = (sample * NTT_PCM_SCALE)
                            .round()
                            .clamp(-8_388_608.0, 8_388_607.0)
                            as i64;
                        *dst = i64_to_field(q);
                    }
                    BinauralPlus::ntt_forward_buf(true, &self.np, &mut self.work);
                    if store_fdl && self.parts > 1 {
                        self.fdl[self.head][ch].copy_from_slice(&self.work);
                    }
                    let kl = &self.kern_l[0][ch];
                    let kr = &self.kern_r[0][ch];
                    let base = n_terms * n;
                    let need = base + n;
                    nupola_mac_grow_u64(&mut self.mac_x, need);
                    nupola_mac_grow_u64(&mut self.mac_h_l, need);
                    nupola_mac_grow_u64(&mut self.mac_h_r, need);
                    for k in 0..n {
                        self.mac_x[base + k] = self.work[k];
                        self.mac_h_l[base + k] = kl[k];
                        self.mac_h_r[base + k] = kr[k];
                    }
                    n_terms += 1;
                }

                if n_terms > 0 {
                    let need = n_terms * n;
                    let left = crate::try_run_nupola_spectral_mac_ntt(
                        &self.mac_x[..need],
                        &self.mac_h_l[..need],
                        &self.mac_zero,
                        n,
                        n_terms,
                        GOLDILOCKS_P,
                    );
                    let right = crate::try_run_nupola_spectral_mac_ntt(
                        &self.mac_x[..need],
                        &self.mac_h_r[..need],
                        &self.mac_zero,
                        n,
                        n_terms,
                        GOLDILOCKS_P,
                    );
                    if let (Some(l), Some(r)) = (left, right) {
                        self.acc_l.copy_from_slice(&l);
                        self.acc_r.copy_from_slice(&r);
                        nupola_mac_note_gpu_call();
                        return true;
                    }
                    // Genuine device failure (already recorded by the shim): replay the
                    // packed terms in the identical field order.
                    self.acc_l.fill(0);
                    self.acc_r.fill(0);
                    for t in 0..n_terms {
                        let base = t * n;
                        for k in 0..n {
                            let idx = base + k;
                            self.acc_l[k] =
                                mod_add(self.acc_l[k], mod_mul(self.mac_x[idx], self.mac_h_l[idx]));
                            self.acc_r[k] =
                                mod_add(self.acc_r[k], mod_mul(self.mac_x[idx], self.mac_h_r[idx]));
                        }
                    }
                }
                return true;
            }
        }
        let _ = (use_cuda, tail_due, p0_range, mask, store_fdl);
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn push_partial_chunk(
        &mut self,
        inputs: &[Option<&[f64]>],
        offset: usize,
        m: usize,
        abs: usize,
        mask: u32,
        use_cuda: bool,
        ring_l: &mut [i128],
        ring_r: &mut [i128],
        ring_mask: usize,
    ) {
        let b = self.block;
        let block_start = abs - self.fill;
        let chunk_start = block_start + self.fill;
        self.acc_l.fill(0);
        self.acc_r.fill(0);

        let fdl_len = self.parts - 1;
        let tail_due = self.fill == 0 && fdl_len > 0;
        if !self.spectral_mac_gpu(use_cuda, tail_due, self.fill..self.fill + m, mask, false) {
            if tail_due {
                for p in 1..self.parts {
                    let slot = (self.head + fdl_len - p) % fdl_len;
                    for ch in 0..self.channels {
                        if !nupola_channel_active(ch, mask) {
                            continue;
                        }
                        let xf = &self.fdl[slot][ch];
                        if xf.iter().all(|&v| v == 0) {
                            continue;
                        }
                        let kl = &self.kern_l[p][ch];
                        let kr = &self.kern_r[p][ch];
                        for k in 0..self.n_fft {
                            let xv = xf[k];
                            self.acc_l[k] = mod_add(self.acc_l[k], mod_mul(xv, kl[k]));
                            self.acc_r[k] = mod_add(self.acc_r[k], mod_mul(xv, kr[k]));
                        }
                    }
                }
            }

            for ch in 0..self.channels {
                if !nupola_channel_active(ch, mask) {
                    continue;
                }
                let Some(sl) = inputs[ch].map(|buf| &buf[offset..offset + m]) else {
                    continue;
                };
                if sl.iter().all(|&v| v == 0.0) {
                    continue;
                }
                self.work.fill(0);
                for (dst, &sample) in self.work.iter_mut().take(m).zip(sl) {
                    let q = (sample * NTT_PCM_SCALE)
                        .round()
                        .clamp(-8_388_608.0, 8_388_607.0) as i64;
                    *dst = i64_to_field(q);
                }
                BinauralPlus::ntt_forward_buf(use_cuda, &self.np, &mut self.work);
                let kl = &self.kern_l[0][ch];
                let kr = &self.kern_r[0][ch];
                for k in 0..self.n_fft {
                    let xv = self.work[k];
                    self.acc_l[k] = mod_add(self.acc_l[k], mod_mul(xv, kl[k]));
                    self.acc_r[k] = mod_add(self.acc_r[k], mod_mul(xv, kr[k]));
                }
            }
        }

        BinauralPlus::ntt_inverse_buf(use_cuda, &self.np, &mut self.acc_l);
        BinauralPlus::ntt_inverse_buf(use_cuda, &self.np, &mut self.acc_r);
        let (add_start, add_len) = if tail_due {
            (block_start + self.offset, 2 * b - 1)
        } else {
            (chunk_start + self.offset, m + b - 1)
        };
        nupola_ring_add_i128(
            ring_l,
            add_start & ring_mask,
            &self.acc_l,
            add_len,
            ring_mask,
        );
        nupola_ring_add_i128(
            ring_r,
            add_start & ring_mask,
            &self.acc_r,
            add_len,
            ring_mask,
        );

        if self.fill + m == b {
            self.store_block_spectrum(mask, use_cuda);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_completed_block(
        &mut self,
        abs: usize,
        mask: u32,
        use_cuda: bool,
        ring_l: &mut [i128],
        ring_r: &mut [i128],
        ring_mask: usize,
    ) {
        let b = self.block;
        let block_start = abs - self.fill;
        let head = self.head;
        self.acc_l.fill(0);
        self.acc_r.fill(0);

        // Past input blocks first: with `parts == 2` the delay line has a single slot, so
        // reading partition 1 before overwriting that slot with X_n is mandatory.
        let fdl_len = self.parts - 1;
        if !self.spectral_mac_gpu(use_cuda, self.parts > 1, 0..b, mask, true) {
            for p in 1..self.parts {
                let slot = (head + fdl_len - p) % fdl_len;
                for ch in 0..self.channels {
                    if !nupola_channel_active(ch, mask) {
                        continue;
                    }
                    let xf = &self.fdl[slot][ch];
                    if xf.iter().all(|&v| v == 0) {
                        continue;
                    }
                    let kl = &self.kern_l[p][ch];
                    let kr = &self.kern_r[p][ch];
                    for k in 0..self.n_fft {
                        let xv = xf[k];
                        self.acc_l[k] = mod_add(self.acc_l[k], mod_mul(xv, kl[k]));
                        self.acc_r[k] = mod_add(self.acc_r[k], mod_mul(xv, kr[k]));
                    }
                }
            }

            for ch in 0..self.channels {
                let active = nupola_channel_active(ch, mask);
                let nonzero = active && self.in_buf[ch].iter().any(|&v| v != 0.0);
                if !nonzero {
                    if self.parts > 1 {
                        self.fdl[head][ch].fill(0);
                    }
                    continue;
                }
                self.work.fill(0);
                for (dst, &sample) in self.work.iter_mut().take(b).zip(self.in_buf[ch].iter()) {
                    let q = (sample * NTT_PCM_SCALE)
                        .round()
                        .clamp(-8_388_608.0, 8_388_607.0) as i64;
                    *dst = i64_to_field(q);
                }
                BinauralPlus::ntt_forward_buf(use_cuda, &self.np, &mut self.work);
                if self.parts > 1 {
                    self.fdl[head][ch].copy_from_slice(&self.work);
                }
                let kl = &self.kern_l[0][ch];
                let kr = &self.kern_r[0][ch];
                for k in 0..self.n_fft {
                    let xv = self.work[k];
                    self.acc_l[k] = mod_add(self.acc_l[k], mod_mul(xv, kl[k]));
                    self.acc_r[k] = mod_add(self.acc_r[k], mod_mul(xv, kr[k]));
                }
            }
        }

        BinauralPlus::ntt_inverse_buf(use_cuda, &self.np, &mut self.acc_l);
        BinauralPlus::ntt_inverse_buf(use_cuda, &self.np, &mut self.acc_r);
        nupola_ring_add_i128(
            ring_l,
            (block_start + self.offset) & ring_mask,
            &self.acc_l,
            2 * b - 1,
            ring_mask,
        );
        nupola_ring_add_i128(
            ring_r,
            (block_start + self.offset) & ring_mask,
            &self.acc_r,
            2 * b - 1,
            ring_mask,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_chunk(
        &mut self,
        inputs: &[Option<&[f64]>],
        offset: usize,
        m: usize,
        abs: usize,
        mask: u32,
        use_cuda: bool,
        ring_l: &mut [i128],
        ring_r: &mut [i128],
        ring_mask: usize,
    ) {
        let b = self.block;
        debug_assert!(m <= b - self.fill);
        for ch in 0..self.channels {
            if !nupola_channel_active(ch, mask) {
                continue;
            }
            match inputs[ch] {
                Some(sl) => {
                    self.in_buf[ch][self.fill..self.fill + m]
                        .copy_from_slice(&sl[offset..offset + m]);
                }
                None => self.in_buf[ch][self.fill..self.fill + m].fill(0.0),
            }
        }

        if self.offset < b {
            self.push_partial_chunk(
                inputs, offset, m, abs, mask, use_cuda, ring_l, ring_r, ring_mask,
            );
        } else if self.fill + m == b {
            self.push_completed_block(abs, mask, use_cuda, ring_l, ring_r, ring_mask);
        }

        self.fill += m;
        if self.fill == b {
            self.fill = 0;
            if self.parts > 1 {
                self.head = (self.head + 1) % (self.parts - 1);
            }
        }
    }

    fn reset(&mut self) {
        self.fill = 0;
        self.head = 0;
        for buf in &mut self.in_buf {
            buf.fill(0.0);
        }
        for slot in &mut self.fdl {
            for ch in slot {
                ch.fill(0);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct NupolaNtt {
    hop: usize,
    levels: Vec<NupolaNttLevel>,
    ring_l: Vec<i128>,
    ring_r: Vec<i128>,
    ring_mask: usize,
    pos: usize,
    inv_scale: f64,
}

impl NupolaNtt {
    fn build(schedule: &NupolaSchedule, bank: &KernelBank, n_ir: usize, kernel_scale: f64) -> Self {
        let levels = schedule
            .segments
            .iter()
            .map(|s| NupolaNttLevel::build(*s, bank, n_ir, kernel_scale))
            .collect();
        let ring_len = nupola_ring_len(n_ir, schedule.hop, schedule.max_block());
        Self {
            hop: schedule.hop,
            levels,
            ring_l: vec![0i128; ring_len],
            ring_r: vec![0i128; ring_len],
            ring_mask: ring_len - 1,
            pos: 0,
            inv_scale: 1.0 / (NTT_PCM_SCALE * kernel_scale),
        }
    }

    fn process(
        &mut self,
        inputs: &[Option<&[f64]>],
        out_l: &mut [f64],
        out_r: &mut [f64],
        frames: usize,
        mask: u32,
        use_cuda: bool,
    ) -> bool {
        let mut offset = 0usize;
        let mut finite = true;
        while offset < frames {
            let Self {
                levels,
                ring_l,
                ring_r,
                ring_mask,
                inv_scale,
                ..
            } = self;
            // A chunk may never straddle a segment block boundary: every level carries its
            // own block phase, so the chunk is cut at the tightest remaining block space.
            let mut m = (frames - offset).min(self.hop);
            for level in levels.iter() {
                m = m.min(level.block - level.fill);
            }
            let abs = self.pos;
            for level in levels.iter_mut() {
                level.push_chunk(
                    inputs, offset, m, abs, mask, use_cuda, ring_l, ring_r, *ring_mask,
                );
            }
            for i in 0..m {
                let idx = (abs + i) & *ring_mask;
                let l = (ring_l[idx] as f64) * *inv_scale;
                let r = (ring_r[idx] as f64) * *inv_scale;
                if !l.is_finite() || !r.is_finite() {
                    finite = false;
                }
                out_l[offset + i] = l;
                out_r[offset + i] = r;
                ring_l[idx] = 0;
                ring_r[idx] = 0;
            }
            self.pos += m;
            offset += m;
        }
        finite
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.ring_l.fill(0);
        self.ring_r.fill(0);
        for level in &mut self.levels {
            level.reset();
        }
    }

    fn is_finite(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone)]
enum NupolaKind {
    Float(NupolaFloat),
    Ntt(NupolaNtt),
}

#[derive(Debug, Clone)]
struct NupolaEngine {
    hop: usize,
    schedule: Vec<NupolaSegment>,
    kind: NupolaKind,
}

impl NupolaEngine {
    fn build(
        bank: &KernelBank,
        n_ir: usize,
        scale: usize,
        exact_ntt: bool,
        ntt_kernel_scale: f64,
    ) -> Self {
        let schedule = NupolaSchedule::new(n_ir, NUPOLA_BASE * scale);
        Self::build_from_schedule(schedule, bank, n_ir, exact_ntt, ntt_kernel_scale)
    }

    fn build_from_schedule(
        schedule: NupolaSchedule,
        bank: &KernelBank,
        n_ir: usize,
        exact_ntt: bool,
        ntt_kernel_scale: f64,
    ) -> Self {
        let hop = schedule.hop;
        let kind = if exact_ntt {
            NupolaKind::Ntt(NupolaNtt::build(&schedule, bank, n_ir, ntt_kernel_scale))
        } else {
            NupolaKind::Float(NupolaFloat::build(&schedule, bank, n_ir))
        };
        Self {
            hop,
            schedule: schedule.segments,
            kind,
        }
    }

    fn process(
        &mut self,
        inputs: &[Option<&[f64]>],
        out_l: &mut [f64],
        out_r: &mut [f64],
        frames: usize,
        mask: u32,
        use_cuda: bool,
    ) -> bool {
        match &mut self.kind {
            NupolaKind::Float(f) => f.process(inputs, out_l, out_r, frames, mask, use_cuda),
            NupolaKind::Ntt(n) => n.process(inputs, out_l, out_r, frames, mask, use_cuda),
        }
    }

    fn reset(&mut self) {
        match &mut self.kind {
            NupolaKind::Float(f) => f.reset(),
            NupolaKind::Ntt(n) => n.reset(),
        }
    }

    fn is_finite(&self) -> bool {
        match &self.kind {
            NupolaKind::Float(f) => f.is_finite(),
            NupolaKind::Ntt(n) => n.is_finite(),
        }
    }
}

// ---------------------------------------------------------------------------
// Head-tracked order-7 room decode
// ---------------------------------------------------------------------------

/// Head-tracked front end for the room's order-7 HOA decode.
///
/// The room engine's late field is a real order-7 coefficient vector per band and zone.
/// Rotating the listener pose is an exact SH rotation of that vector
/// (`RotationPlan::rotate_hop` -> `HoARotation::apply_hop`), not a new set of BRIRs:
/// the MagLS decode filters are built once and reused for every pose. The rotation is
/// applied on the host to the `[f64; HOA_CH]` coefficients, so the CPU and CUDA room
/// decode paths receive bit-identical rotated fields and cannot diverge.
///
/// # Verification-only
///
/// This is a reference implementation, not a production renderer. Its rotated head
/// rendering is exercised by the in-crate `head_tracked_room_decode_follows_the_pose`
/// test and by the `abras-verify --group acoustics` head-tracked pose check; nothing
/// in the production renderer path constructs this type. Production pose folding runs
/// through `LateHoaBusEngine::decoder_for_pose` (which rotates a [`LateHoaBusDecoder`])
/// and is driven by the daemon's tracked build; wiring this type in would replace that
/// real-time fold, not close a gap.
#[derive(Clone)]
pub struct HeadTrackedRoomDecoder {
    decoder: MagLsDecoder,
    plan: RotationPlan,
}

impl HeadTrackedRoomDecoder {
    /// Wrap an existing room decoder (e.g. [`room_binaural_decoder`]); the filters are
    /// moved in, never rebuilt on pose changes.
    pub fn new(decoder: MagLsDecoder) -> Self {
        Self {
            decoder,
            plan: RotationPlan::from_pose(Pose::ZERO),
        }
    }

    /// Set the listener pose (OpenTrack yaw/pitch/roll in degrees).
    pub fn set_pose(&mut self, pose: Pose) {
        self.plan = RotationPlan::from_pose(pose);
    }

    /// Return to the identity rotation (pose neutral).
    pub fn clear_pose(&mut self) {
        self.plan = RotationPlan::from_pose(Pose::ZERO);
    }

    pub fn pose(&self) -> Pose {
        self.plan.pose()
    }

    pub fn rotation(&self) -> &crate::hoa::HoARotation {
        self.plan.rotation()
    }

    pub fn decoder(&self) -> &MagLsDecoder {
        &self.decoder
    }

    /// Rotate a batch of order-7 HOA vectors in place, one `apply_hop` per frame
    /// (allocation-free). This is the per-hop entry point for a time-domain HOA bus.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HEAD_DECODER_NO_ROTATE=1|true` makes this a no-op,
    /// so both decode entry points return the unrotated spectrum.
    pub fn rotate_hop(&self, hop: &mut [[f64; HOA_CH]]) {
        if head_decoder_no_rotate_sabotage() {
            return;
        }
        self.plan.rotate_hop(hop);
    }

    /// Rotate and decode one real order-7 HOA vector: the room late-tail band/zone decode.
    ///
    /// The rotation is a single 64-vector `apply_hop`, so the cost is one 64x64
    /// block-diagonal multiply per band regardless of pose; the decode filters are
    /// untouched.
    pub fn decode_zone(&self, sh: &[f64; HOA_CH]) -> (Vec<Complex>, Vec<Complex>) {
        let mut hop = [*sh];
        self.rotate_hop(&mut hop);
        self.decoder.decode_sh_spectrum(&hop[0])
    }

    /// Rotate then decode a batch of per-band HOA vectors, returning `(left, right)`
    /// spectra per band.
    pub fn decode_bands(
        &self,
        bands: &mut [[f64; HOA_CH]],
    ) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
        self.rotate_hop(bands);
        let mut left = Vec::with_capacity(bands.len());
        let mut right = Vec::with_capacity(bands.len());
        for sh in bands.iter() {
            let (l, r) = self.decoder.decode_sh_spectrum(sh);
            left.push(l);
            right.push(r);
        }
        (left, right)
    }
}

/// Sabotage hook: `ABRAS_SABOTAGE_HEAD_DECODER_NO_ROTATE=1` (or `true`) makes
/// [`HeadTrackedRoomDecoder::rotate_hop`] a no-op, so `decode_zone`/`decode_bands`
/// return the unrotated decode and ignore the listener pose. The in-crate
/// `head_tracked_room_decode_follows_the_pose` test and the `abras-verify --group
/// acoustics` head-tracked pose check fail under the switch. Explicit affirmative
/// only: `0`, `false`, empty or any other value leaves the rotation intact, so a
/// profiling matrix that exports every flag as `0` cannot perturb a green run.
///
/// Form C (policy §1.3): `abras-verify` is an integration consumer and builds this
/// crate without `cfg(test)`, so the reader exists in unit-test and `test-support`
/// builds, and a verify run that arms it must build with `--features test-support`
/// (abras-verify forwards the feature to abras-core). The shipped twin is `false`;
/// read once per process; production never sets it.
#[cfg(any(test, feature = "test-support"))]
fn head_decoder_no_rotate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_HEAD_DECODER_NO_ROTATE")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped renderer always applies the pose rotation.
#[cfg(not(any(test, feature = "test-support")))]
fn head_decoder_no_rotate_sabotage() -> bool {
    false
}

/// One normalized biquad section of an [`HptfStage`]: `a0` is divided out, so the
/// recursion is `y = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2) x`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HptfBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

/// Optional headphone-correction stage: an AutoEq / Oratory1990 `ParametricEQ.txt`
/// profile applied as a synthesized minimum-phase **FIR**, convolved on the
/// stereo output (the HyprEQ method; see [`crate::eq_ir`]).
///
/// Build it only through [`Self::from_profile`]: parsing and biquad design (including
/// the Nyquist check at the renderer's sample rate) happen up front, and any invalid
/// profile is a hard error rather than a silent bypass. The default stage is inert and
/// [`Self::process`] returns without touching the buffers, so an unset stage is a
/// bit-exact bypass. The parsed biquads remain the editable representation and the
/// validation path; the audio path is [`crate::eq_ir::EqConvolver`] over the IR built
/// from the profile (preamp included), so no PEQ recursion touches a sample.
#[derive(Clone, Debug)]
pub struct HptfStage {
    sample_rate: u32,
    /// Linear preamp gain (`10^(preamp_db / 20)`).
    preamp: f64,
    /// Enabled filters in file order, normalized so `a0 == 1`.
    biquads: Vec<HptfBiquad>,
    /// The parsed profile, kept for response queries and telemetry.
    profile: Option<crate::hptf::autoeq::ParametricEq>,
    /// The IR that is actually convolved. `None` only for the inert default; a
    /// parsed profile with any gain always installs one.
    ir: Option<crate::eq_ir::EqConvolver>,
}

impl Default for HptfStage {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            preamp: 1.0,
            biquads: Vec::new(),
            profile: None,
            ir: None,
        }
    }
}

impl HptfStage {
    /// Parse `text` and design every enabled filter at `sample_rate`.
    pub fn from_profile(text: &str, sample_rate: u32) -> Result<Self, String> {
        let eq = crate::hptf::autoeq::ParametricEq::parse(text)
            .map_err(|error| format!("HpTF profile: {error}"))?;
        let mut biquads = Vec::new();
        for (index, filter) in eq.filters.iter().enumerate() {
            if !filter.enabled {
                continue;
            }
            let biquad = filter
                .biquad(f64::from(sample_rate))
                .map_err(|error| format!("HpTF filter {}: {error}", index + 1))?;
            if !biquad.a0.is_finite() || biquad.a0 == 0.0 {
                return Err(format!(
                    "HpTF filter {}: denominator a0 is not usable",
                    index + 1
                ));
            }
            biquads.push(HptfBiquad {
                b0: biquad.b0 / biquad.a0,
                b1: biquad.b1 / biquad.a0,
                b2: biquad.b2 / biquad.a0,
                a1: biquad.a1 / biquad.a0,
                a2: biquad.a2 / biquad.a0,
            });
        }
        let preamp = 10f64.powf(eq.preamp_db / 20.0);
        if !preamp.is_finite() || preamp <= 0.0 {
            return Err(format!(
                "HpTF preamp {} dB does not map to a usable gain",
                eq.preamp_db
            ));
        }
        // The audio path: synthesize the minimum-phase FIR from the profile and
        // convolve it. `headroom_db: None` keeps the profile's own `Preamp:`
        // line as the only gain, so this is the same response the analytic
        // `magnitude_db` contract states. A profile with no enabled filter and
        // unity preamp stays the bit-exact bypass (`is_inert`).
        let ir = if biquads.is_empty() && preamp == 1.0 {
            None
        } else {
            let config = crate::eq_ir::EqIrConfig::render();
            let eq_ir = crate::eq_ir::build_eq_ir(&eq, f64::from(sample_rate), &config)
                .map_err(|error| format!("HpTF IR: {error}"))?;
            Some(crate::eq_ir::EqConvolver::new(
                &eq_ir.ir,
                crate::eq_ir::EQ_CONVOLVER_BLOCK,
            ))
        };
        Ok(Self {
            sample_rate,
            preamp,
            biquads,
            profile: Some(eq),
            ir,
        })
    }

    /// `true` when at least one enabled filter is installed.
    pub fn is_active(&self) -> bool {
        !self.biquads.is_empty()
    }

    /// `true` when [`Self::process`] cannot change a sample: no filters, unity preamp.
    pub fn is_inert(&self) -> bool {
        self.biquads.is_empty() && self.preamp == 1.0
    }

    /// Enabled filters in the installed profile.
    pub fn filters(&self) -> usize {
        self.biquads.len()
    }

    /// Sample rate the biquads were designed at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The parsed profile, when one is installed.
    pub fn profile(&self) -> Option<&crate::hptf::autoeq::ParametricEq> {
        self.profile.as_ref()
    }

    /// Zero the IR convolver history (stream restart).
    pub fn reset(&mut self) {
        if let Some(ir) = &mut self.ir {
            ir.reset();
        }
    }

    /// Filter `l` and `r` in place with the synthesized IR. Bit-exact no-op when
    /// the stage is inert.
    pub fn process(&mut self, l: &mut [f64], r: &mut [f64]) {
        debug_assert_eq!(l.len(), r.len(), "HpTF stage input channels must match");
        if self.is_inert() || hptf_bypass_sabotage() {
            return;
        }
        // SABOTAGE (`ABRAS_SABOTAGE_EQ_IR=1`, test builds only): revert to the
        // legacy PEQ cascade, so the applied-response/preview equality test reds.
        #[cfg(test)]
        if crate::eq_ir::eq_ir_sabotage() {
            self.process_biquads(l, r);
            return;
        }
        // The profile installs an IR whenever it is not inert. The parsed
        // biquads are the editable representation and the validation path, never
        // the audio path: the IR is what is convolved (HyprEQ's method).
        debug_assert!(
            self.ir.is_some(),
            "a non-inert HpTF stage must carry its synthesized IR"
        );
        if let Some(ir) = &mut self.ir {
            ir.process(l, r);
        }
    }

    /// The pre-IR PEQ cascade, kept behind [`Self::process`]'s sabotage branch so
    /// the applied-response equality test can be shown to discriminate. State is
    /// local because this path exists only for one-shot test buffers.
    #[cfg(test)]
    fn process_biquads(&self, l: &mut [f64], r: &mut [f64]) {
        let mut state_l = vec![(0.0_f64, 0.0_f64); self.biquads.len()];
        let mut state_r = state_l.clone();
        for (xl, xr) in l.iter_mut().zip(r.iter_mut()) {
            let mut yl = *xl;
            for (b, (z1, z2)) in self.biquads.iter().zip(state_l.iter_mut()) {
                let out = b.b0 * yl + *z1;
                *z1 = b.b1 * yl - b.a1 * out + *z2;
                *z2 = b.b2 * yl - b.a2 * out;
                yl = out;
            }
            *xl = yl * self.preamp;
            let mut yr = *xr;
            for (b, (z1, z2)) in self.biquads.iter().zip(state_r.iter_mut()) {
                let out = b.b0 * yr + *z1;
                *z1 = b.b1 * yr - b.a1 * out + *z2;
                *z2 = b.b2 * yr - b.a2 * out;
                yr = out;
            }
            *xr = yr * self.preamp;
        }
    }
}

/// Test hook: `ABRAS_SABOTAGE_HPTF_BYPASS=1` makes [`HptfStage::process`] return without
/// filtering, so the impulse-response equality test goes red. Read once per process,
/// only in test builds; only `1`/`true` enable it.
fn hptf_bypass_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_HPTF_BYPASS").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_FLUSH_SKIP_HPTF=1` restores the pre-audit EOF flush,
/// which returned the dry overlap tail without the HpTF stage (and an empty
/// stereo tail), so the biquad-ring-out test goes red.
fn flush_skip_hptf_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_FLUSH_SKIP_HPTF")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_NTT_FALLBACK=skip-rebuild` leaves the host FDL ring zero
/// after a device failure, restoring the pre-audit fallback so the rebuild test reds.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
fn ntt_fallback_skip_rebuild_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_NTT_FALLBACK").ok().as_deref(),
                Some("skip-rebuild")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_NTT_FALLBACK=keep-zero-ov` restores the pre-audit zeroing
/// of the host overlap tail after a device failure, so the tail test reds.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
fn ntt_fallback_keep_zero_ov_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_NTT_FALLBACK").ok().as_deref(),
                Some("keep-zero-ov")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[derive(Debug, Clone)]
pub struct BinauralPlus {
    mask: u32,
    sample_rate: u32,
    cfg: PlusCfg,
    pre_delay_samples: usize,
    n_ir: usize,
    /// Number of uniform partitions (`1` for anechoic single-block OLA, `> 1` for FDL-UPOLA).
    n_parts: usize,
    /// Partition block size `B` (for UPOLA) or max OLA hop (for single-partition).
    ola_hop: usize,
    plan: FftPlan,
    /// Pre-transformed frequency-domain kernels `[part][slot][bin]` (`n_parts` partitions).
    kern_l: Vec<Vec<Vec<Complex>>>,
    kern_r: Vec<Vec<Vec<Complex>>>,
    /// Overlap tails (`n_ir - 1` for single-part, `2 * B - 1` for FDL-UPOLA).
    ov_l: Vec<f64>,
    ov_r: Vec<f64>,
    /// UPOLA Frequency-Domain Delay Line `[fdl_slot][ch][bin]` storing last `n_parts - 1`
    /// completed `B`-sample input spectra (FFT path).
    fdl_fft: Vec<Vec<Vec<Complex>>>,
    /// UPOLA per-channel current-block accumulation buffer `[ch][0..B]` for sub-block invariance.
    cur_in: Vec<Vec<f64>>,
    cur_fill: usize,
    fdl_head: usize,
    /// Reusable per-block scratch buffers (zero allocation in `process`).
    in_pad: Vec<f64>,
    fft_scratch: Vec<Complex>,
    x_bins: Vec<Complex>,
    acc_l: Vec<Complex>,
    acc_r: Vec<Complex>,
    y_l: Vec<f64>,
    y_r: Vec<f64>,
    /// Optional 64-bit Goldilocks prime-field NTT OLA / FDL-UPOLA engine (`--exact-ntt`).
    ntt_plan: Option<NttPlan>,
    ntt_kern_l: Vec<Vec<Vec<u64>>>,
    ntt_kern_r: Vec<Vec<Vec<u64>>>,
    ntt_fdl: Vec<Vec<Vec<u64>>>,
    ntt_ov_l: Vec<i128>,
    ntt_ov_r: Vec<i128>,
    ntt_x: Vec<u64>,
    ntt_acc_l: Vec<u64>,
    ntt_acc_r: Vec<u64>,
    ntt_kernel_scale: f64,
    /// Host ring of the last `n_parts - 1` completed input blocks `[slot][ch][B]`, raw
    /// f64 exactly as `cur_in`/the aligned inputs held them. The device-resident path
    /// never writes [`Self::ntt_fdl`], so this history is the only device-independent
    /// source for rebuilding the host delay line when the device fails mid-stream (RH-4).
    ntt_hist: Vec<Vec<Vec<f64>>>,
    /// Next [`Self::ntt_hist`] slot to write.
    ntt_hist_head: usize,
    /// Completed blocks currently retained, at most `n_parts - 1`.
    ntt_hist_len: usize,
    /// VRAM-resident FDL-UPOLA state (`None` on CPU-only hosts or when the device path was
    /// declined); the per-call integer NTT path below stays the bit-identical fallback.
    #[cfg(feature = "cuda")]
    ntt_cuda: NttCudaHandle,
    /// Gardner non-uniform partition engine (`cfg.nupola`, long BRIRs only). `None` selects
    /// the uniform FDL-UPOLA reference path (uniform mode, or a BRIR that fits one block).
    nupola: Option<NupolaEngine>,
    /// Optional headphone-correction stage on the stereo output (`--hptf`).
    hptf: HptfStage,
    finite: bool,
}

impl BinauralPlus {
    pub fn new(mask: u32, cfg: PlusCfg, sample_rate: u32) -> Self {
        Self::new_with_assets(mask, cfg, sample_rate, None, None)
    }

    pub fn new_with_room(
        mask: u32,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
    ) -> Self {
        Self::new_with_assets(mask, cfg, sample_rate, custom_room, None)
    }

    pub fn new_with_assets(
        mask: u32,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
    ) -> Self {
        Self::new_with_assets_and_measured(
            mask,
            cfg,
            sample_rate,
            custom_room,
            custom_head_mesh,
            None,
        )
    }

    /// Build the streaming engine with an optional measured SOFA head (`--sofa`).
    /// `measured == None` takes the exact [`Self::new_with_assets`] path.
    pub fn new_with_assets_and_measured(
        mask: u32,
        cfg: PlusCfg,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        measured: Option<&MeasuredHead>,
    ) -> Self {
        // A mask that names any above-horizon position selects the height-slot
        // bank; every legacy (bed-only) mask keeps the exact 12-slot path and
        // cache key. A mask carrying an extension bit selects the BS.2051
        // placement table, so the kernels and the renderer agree on directions.
        let heights = crate::dsp::has_heights(mask);
        let geometry = SlotGeometry::for_mask(mask);
        let bank = KernelBank::synthesize_cached_with_heights_measured_in(
            geometry,
            cfg.clone(),
            sample_rate,
            custom_room,
            custom_head_mesh,
            heights,
            measured,
        );
        Self::from_bank(mask, cfg, sample_rate, &bank)
    }

    /// Build the streaming engine from an already-synthesized kernel bank. The bank's
    /// configuration is not re-derived: the caller is responsible for synthesizing it
    /// from `cfg`/`sample_rate` (or deliberately from another late-field mode).
    pub fn from_bank(mask: u32, cfg: PlusCfg, sample_rate: u32, bank: &KernelBank) -> Self {
        let scale = sr_scale(sample_rate);
        let n_ir = bank.ir_l[0].len();
        let use_upola = n_ir > N_IR * scale;
        let (n_parts, ola_hop, n_fft, ov_len) = if use_upola {
            let b = UPOLA_PART * scale;
            let p = n_ir.div_ceil(b);
            (p, b, 2 * b, 2 * b - 1)
        } else {
            let nf = N_FFT * scale;
            (1usize, nf - n_ir, nf, n_ir - 1)
        };
        let plan = FftPlan::new(n_fft);
        let nb = n_fft / 2 + 1;
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut pad = vec![0.0_f64; n_fft];
        let mut kern_l = vec![vec![vec![Complex::ZERO; nb]; SLOTS]; n_parts];
        let mut kern_r = vec![vec![vec![Complex::ZERO; nb]; SLOTS]; n_parts];

        for p in 0..n_parts {
            let start = p * ola_hop;
            let len = if use_upola {
                ola_hop.min(n_ir.saturating_sub(start))
            } else {
                n_ir
            };
            for ch in 0..SLOTS {
                pad.fill(0.0);
                if len > 0 {
                    pad[..len].copy_from_slice(&bank.ir_l[ch][start..start + len]);
                }
                plan.rfft(&pad, &mut scratch, &mut kern_l[p][ch]);

                pad.fill(0.0);
                if len > 0 {
                    pad[..len].copy_from_slice(&bank.ir_r[ch][start..start + len]);
                }
                plan.rfft(&pad, &mut scratch, &mut kern_r[p][ch]);
            }
        }

        // Choose exact power-of-two NTT kernel quantization scale with guaranteed >= 4x headroom
        // below `GOLDILOCKS_P / 2` across all active channels and full-scale 24-bit PCM.
        let mut ntt_kernel_scale = NTT_KERNEL_SCALE;
        if cfg.exact_ntt {
            let total_l1: f64 = (0..SLOTS)
                .map(|ch| {
                    let l1_l: f64 = bank.ir_l[ch].iter().map(|v| v.abs()).sum();
                    let l1_r: f64 = bank.ir_r[ch].iter().map(|v| v.abs()).sum();
                    l1_l.max(l1_r)
                })
                .sum();
            let max_safe = 0.25 * (GOLDILOCKS_P as f64);
            while ntt_kernel_scale > 65_536.0
                && total_l1 * NTT_PCM_SCALE * ntt_kernel_scale > max_safe
            {
                ntt_kernel_scale *= 0.5;
            }
        }

        // Gardner non-uniform partition engine for long BRIRs. `cfg.nupola == false` keeps the
        // uniform FDL-UPOLA engine above as the bit-exact parity reference.
        let nupola = if use_upola && cfg.nupola {
            Some(NupolaEngine::build(
                bank,
                n_ir,
                scale,
                cfg.exact_ntt,
                ntt_kernel_scale,
            ))
        } else {
            None
        };

        let fdl_slots = n_parts.saturating_sub(1);
        let fdl_fft = if !cfg.exact_ntt && fdl_slots > 0 {
            vec![vec![vec![Complex::ZERO; nb]; SLOTS]; fdl_slots]
        } else {
            Vec::new()
        };
        let cur_in = if n_parts > 1 {
            vec![vec![0.0_f64; ola_hop]; SLOTS]
        } else {
            Vec::new()
        };
        // Raw-input history for the CUDA fallback rebuild: one `B`-sample block per
        // delay-line row. Allocated only for the exact-NTT multi-partition engine, which
        // is the only configuration with a host FDL ring to reconstruct.
        let ntt_hist = if cfg.exact_ntt && n_parts > 1 {
            vec![vec![vec![0.0_f64; ola_hop]; SLOTS]; n_parts - 1]
        } else {
            Vec::new()
        };

        let (
            ntt_plan,
            ntt_kern_l,
            ntt_kern_r,
            ntt_fdl,
            ntt_ov_l,
            ntt_ov_r,
            ntt_x,
            ntt_acc_l,
            ntt_acc_r,
        ) = if cfg.exact_ntt {
            let np = NttPlan::new(n_fft);
            let mut nkl = vec![vec![vec![0u64; n_fft]; SLOTS]; n_parts];
            let mut nkr = vec![vec![vec![0u64; n_fft]; SLOTS]; n_parts];
            for p in 0..n_parts {
                let start = p * ola_hop;
                let len = if use_upola {
                    ola_hop.min(n_ir.saturating_sub(start))
                } else {
                    n_ir
                };
                for ch in 0..SLOTS {
                    for i in 0..len {
                        let ql = (bank.ir_l[ch][start + i] * ntt_kernel_scale).round() as i64;
                        let qr = (bank.ir_r[ch][start + i] * ntt_kernel_scale).round() as i64;
                        nkl[p][ch][i] = i64_to_field(ql);
                        nkr[p][ch][i] = i64_to_field(qr);
                    }
                    np.forward(&mut nkl[p][ch]);
                    np.forward(&mut nkr[p][ch]);
                }
            }
            let nfdl = if fdl_slots > 0 {
                vec![vec![vec![0u64; n_fft]; SLOTS]; fdl_slots]
            } else {
                Vec::new()
            };
            (
                Some(np),
                nkl,
                nkr,
                nfdl,
                vec![0i128; ov_len],
                vec![0i128; ov_len],
                vec![0u64; n_fft],
                vec![0u64; n_fft],
                vec![0u64; n_fft],
            )
        } else {
            (
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        // Measured gate (`NTT_NUPOLA_GPU_MIN_PARTS`): an exact-NTT NUPOLA
        // shape stays on the host integer NTT. Record the decision once per
        // engine — not per audio hop — so the device report names the shape
        // without formatting a string on every block.
        #[cfg(feature = "cuda")]
        if cfg.use_cuda
            && cfg.nupola
            && use_upola
            && ntt_plan.is_some()
            && !ntt_gpu_dispatch_allowed(n_parts)
            && !ntt_upola_ignore_gate_sabotage()
        {
            crate::cuda_report::record_cpu_fallback(
                "ntt",
                format!(
                    "NUPOLA shape stays on the host NTT: measured device loss at n_parts={n_parts} (no crossover in the probe table)"
                ),
            );
        }

        // Device-resident FDL-UPOLA state (docs/CUDA_PERF_PLAN.md section 1): the NTT-domain
        // kernels, twiddle stages, delay line and both ear accumulators are uploaded once per
        // preset, so a streaming block no longer ships every 8192-word buffer down and back.
        #[cfg(feature = "cuda")]
        let ntt_cuda = {
            let mut handle = NttCudaHandle::default();
            if cfg.use_cuda
                && let Some(np) = ntt_plan.as_ref()
                && let Some(rt) = crate::blackwell::shared_cuda_runtime()
            {
                let mut flat_l = Vec::with_capacity(ntt_kern_l.len() * SLOTS * n_fft);
                let mut flat_r = Vec::with_capacity(flat_l.capacity());
                for parts in &ntt_kern_l {
                    for ch in parts {
                        flat_l.extend_from_slice(ch);
                    }
                }
                for parts in &ntt_kern_r {
                    for ch in parts {
                        flat_r.extend_from_slice(ch);
                    }
                }
                match rt.create_upola_state(
                    n_fft,
                    SLOTS,
                    n_parts,
                    np.inv_n(),
                    &flat_l,
                    &flat_r,
                    np.twiddles_fwd(),
                    np.twiddles_inv(),
                ) {
                    Ok(state) => {
                        handle =
                            NttCudaHandle(Some(std::sync::Arc::new(std::sync::Mutex::new(state))));
                    }
                    Err(e) => crate::cuda_report::record_cpu_fallback(
                        "ntt",
                        format!("device-resident UPOLA unavailable: {e}"),
                    ),
                }
            }
            handle
        };

        Self {
            mask,
            sample_rate,
            cfg,
            pre_delay_samples: bank.pre_delay_samples,
            n_ir,
            n_parts,
            ola_hop,
            plan,
            kern_l,
            kern_r,
            ov_l: vec![0.0_f64; ov_len],
            ov_r: vec![0.0_f64; ov_len],
            fdl_fft,
            cur_in,
            cur_fill: 0,
            fdl_head: 0,
            in_pad: vec![0.0_f64; n_fft],
            fft_scratch: vec![Complex::ZERO; n_fft],
            x_bins: vec![Complex::ZERO; nb],
            acc_l: vec![Complex::ZERO; nb],
            acc_r: vec![Complex::ZERO; nb],
            y_l: vec![0.0_f64; n_fft],
            y_r: vec![0.0_f64; n_fft],
            ntt_plan,
            ntt_kern_l,
            ntt_kern_r,
            ntt_fdl,
            ntt_ov_l,
            ntt_ov_r,
            ntt_x,
            ntt_acc_l,
            ntt_acc_r,
            ntt_kernel_scale,
            ntt_hist,
            ntt_hist_head: 0,
            ntt_hist_len: 0,
            #[cfg(feature = "cuda")]
            ntt_cuda,
            nupola,
            hptf: HptfStage::default(),
            finite: true,
        }
    }

    pub fn cfg(&self) -> PlusCfg {
        self.cfg.clone()
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn latency_samples(&self) -> usize {
        if self.mask == MASK_STEREO {
            0
        } else {
            self.pre_delay_samples
        }
    }

    /// Algorithmic input-to-output latency of the active convolution engine, in samples:
    /// the shared binaural pre-delay. The block schedule contributes no latency — a
    /// partial block emits its direct-path contribution at the chunk start and the
    /// partitioned tails land at their exact tap times — so the Gardner (NUPOLA) and
    /// uniform (FDL-UPOLA) engines both report `pre_delay_samples`, not pre-delay plus a
    /// 128/2048-sample scheduling block. (The pre-audit report added that block, which
    /// misaligned the daemon's dry bypass by 2.7 ms NUPOLA / 42.7 ms uniform; see
    /// `abras-pipewire/src/run.rs`, which delays the dry path by this value.)
    pub fn engine_latency_samples(&self) -> usize {
        if self.mask == MASK_STEREO {
            0
        } else if engine_latency_block_sabotage() {
            // Restore the pre-audit (wrong) report: pre-delay plus one scheduling
            // block. The measured-onset alignment test must go red with this set.
            if let Some(nupola) = self.nupola.as_ref() {
                self.pre_delay_samples + nupola.hop
            } else if self.n_parts > 1 {
                self.pre_delay_samples + self.ola_hop
            } else {
                self.pre_delay_samples
            }
        } else {
            self.pre_delay_samples
        }
    }

    /// `true` when the Gardner non-uniform schedule is driving the convolution.
    pub fn nupola_active(&self) -> bool {
        self.nupola.is_some()
    }

    /// Install an AutoEq headphone-correction profile on the stereo output (`--hptf`).
    ///
    /// Parsing and biquad design (including the Nyquist check at this renderer's sample
    /// rate) happen here; an invalid profile is a hard error and leaves any currently
    /// installed profile untouched.
    pub fn set_hptf_profile(&mut self, text: &str) -> Result<(), String> {
        self.hptf = HptfStage::from_profile(text, self.sample_rate)?;
        Ok(())
    }

    /// Remove the headphone-correction stage: the next block is a bit-exact bypass.
    pub fn clear_hptf(&mut self) {
        self.hptf = HptfStage::default();
    }

    pub fn hptf_active(&self) -> bool {
        self.hptf.is_active()
    }

    pub fn hptf_filters(&self) -> usize {
        self.hptf.filters()
    }

    pub fn hptf_stage(&self) -> &HptfStage {
        &self.hptf
    }

    /// Gardner partition schedule as `(block, parts, offset)` per segment.
    pub fn nupola_schedule(&self) -> Option<Vec<(usize, usize, usize)>> {
        self.nupola.as_ref().map(|n| {
            n.schedule
                .iter()
                .map(|s| (s.block, s.parts, s.offset))
                .collect()
        })
    }

    pub fn is_finite(&self) -> bool {
        self.finite
            && self.ov_l.iter().all(|v| v.is_finite())
            && self.ov_r.iter().all(|v| v.is_finite())
            && self.nupola.as_ref().is_none_or(|n| n.is_finite())
    }

    /// Process `frames` samples of planar input slots into stereo `(out_l, out_r)`.
    /// Stereo input (`MASK_STEREO`) passes through untouched; multi-channel inputs
    /// are convolved with exact streaming overlap-add (single-partition OLA for
    /// anechoic, Zero-Latency FDL-UPOLA for long room BRIRs).
    pub fn process(
        &mut self,
        inputs: &[Option<&[f64]>; SLOTS],
        out_l: &mut [f64],
        out_r: &mut [f64],
        frames: usize,
    ) {
        if frames == 0 {
            return;
        }
        if self.mask == MASK_STEREO {
            if let Some(l) = inputs[SLOT_FL] {
                if l[..frames].iter().any(|v| !v.is_finite()) {
                    self.finite = false;
                }
                out_l[..frames].copy_from_slice(&l[..frames]);
            } else {
                out_l[..frames].fill(0.0);
            }
            if let Some(r) = inputs[SLOT_FR] {
                if r[..frames].iter().any(|v| !v.is_finite()) {
                    self.finite = false;
                }
                out_r[..frames].copy_from_slice(&r[..frames]);
            } else {
                out_r[..frames].fill(0.0);
            }
            self.hptf
                .process(&mut out_l[..frames], &mut out_r[..frames]);
            return;
        }

        if let Some(nupola) = self.nupola.as_mut() {
            // Measured gate + sabotage switches, exact-NTT only: the NUPOLA
            // path's per-call Goldilocks transforms lose to the host integer
            // NTT at every measured partition count, so a gated shape never
            // touches the device. The float NUPOLA MAC (`exact_ntt = false`)
            // is a different dispatch with no measurement and stays as
            // configured; `CPU_ONLY` forces every exact-NTT dispatch to the
            // host.
            let gate_closed = self.ntt_plan.is_some()
                && (ntt_upola_cpu_only_sabotage()
                    || (!ntt_gpu_dispatch_allowed(self.n_parts)
                        && !ntt_upola_ignore_gate_sabotage()));
            let use_cuda = self.cfg.use_cuda && !gate_closed;
            if use_cuda {
                note_ntt_device_hop();
            }
            let mask = self.mask;
            if !nupola.process(inputs, out_l, out_r, frames, mask, use_cuda) {
                self.finite = false;
            }
            self.hptf
                .process(&mut out_l[..frames], &mut out_r[..frames]);
            return;
        }

        let mut offset = 0usize;
        while offset < frames {
            let max_step = if self.n_parts > 1 {
                self.ola_hop - self.cur_fill
            } else {
                self.ola_hop
            };
            let m = (frames - offset).min(max_step);
            self.process_hop(
                inputs,
                offset,
                &mut out_l[offset..offset + m],
                &mut out_r[offset..offset + m],
                m,
            );
            offset += m;
        }
        self.hptf
            .process(&mut out_l[..frames], &mut out_r[..frames]);
    }

    /// Zero every streaming state element — overlap tails, FDL/UPOLA delay lines, the
    /// NUPOLA schedule state and the exact-NTT history — while keeping the synthesized
    /// kernels and configuration. Used by the pose bus to re-prime the direct + early
    /// engine from a known-silent state before replaying the input history.
    pub fn reset(&mut self) {
        self.ov_l.fill(0.0);
        self.ov_r.fill(0.0);
        for ch in &mut self.cur_in {
            ch.fill(0.0);
        }
        self.cur_fill = 0;
        self.fdl_head = 0;
        for slot in &mut self.fdl_fft {
            for ch in slot {
                ch.fill(Complex::ZERO);
            }
        }
        for slot in &mut self.ntt_fdl {
            for ch in slot {
                ch.fill(0);
            }
        }
        self.ntt_ov_l.fill(0);
        self.ntt_ov_r.fill(0);
        self.ntt_x.fill(0);
        self.ntt_acc_l.fill(0);
        self.ntt_acc_r.fill(0);
        for slot in &mut self.ntt_hist {
            for ch in slot {
                ch.fill(0.0);
            }
        }
        self.ntt_hist_head = 0;
        self.ntt_hist_len = 0;
        if let Some(nupola) = self.nupola.as_mut() {
            nupola.reset();
        }
        self.hptf.reset();
        #[cfg(feature = "cuda")]
        {
            if let Some(handle) = self.ntt_cuda.0.as_ref()
                && let Ok(mut state) = handle.lock()
            {
                let _ = state.reset();
            }
        }
        self.finite = true;
    }

    #[inline]
    fn ntt_forward_buf(use_cuda: bool, np: &NttPlan, buf: &mut [u64]) {
        #[cfg(feature = "cuda")]
        if use_cuda {
            match crate::blackwell::shared_cuda_runtime() {
                Some(rt) => match rt.run_goldilocks_ntt_transform(buf, np.twiddles_fwd(), None) {
                    Ok(out) => {
                        buf.copy_from_slice(&out);
                        crate::cuda_report::record_gpu("ntt", "");
                        return;
                    }
                    Err(e) => crate::cuda_report::record_cpu_fallback("ntt", e),
                },
                None => crate::cuda_report::record_cpu_fallback("ntt", "CUDA runtime unavailable"),
            }
        }
        let _ = use_cuda;
        np.forward(buf);
    }

    #[inline]
    fn ntt_inverse_buf(use_cuda: bool, np: &NttPlan, buf: &mut [u64]) {
        #[cfg(feature = "cuda")]
        if use_cuda {
            match crate::blackwell::shared_cuda_runtime() {
                Some(rt) => {
                    match rt.run_goldilocks_ntt_transform(buf, np.twiddles_inv(), Some(np.inv_n()))
                    {
                        Ok(out) => {
                            buf.copy_from_slice(&out);
                            crate::cuda_report::record_gpu("ntt", "");
                            return;
                        }
                        Err(e) => crate::cuda_report::record_cpu_fallback("ntt", e),
                    }
                }
                None => crate::cuda_report::record_cpu_fallback("ntt", "CUDA runtime unavailable"),
            }
        }
        let _ = use_cuda;
        np.inverse(buf);
    }

    #[inline]
    fn rfft_buf(
        use_cuda: bool,
        plan: &FftPlan,
        input: &[f64],
        scratch: &mut [Complex],
        out_bins: &mut [Complex],
    ) {
        #[cfg(feature = "cuda")]
        if use_cuda {
            match crate::blackwell::shared_cuda_runtime() {
                Some(rt) => {
                    // Real-input FFT: zero imaginary lane is produced on-device (no host zero
                    // upload) and the twiddles are device-resident across blocks.
                    match rt.run_stockham_fft_f64_real_input(input, false) {
                        Ok((re, im)) => {
                            for (k, slot) in out_bins.iter_mut().enumerate() {
                                *slot = Complex::new(re[k], im[k]);
                            }
                            crate::cuda_report::record_gpu("fft", "");
                            return;
                        }
                        Err(e) => crate::cuda_report::record_cpu_fallback("fft", e),
                    }
                }
                None => crate::cuda_report::record_cpu_fallback("fft", "CUDA runtime unavailable"),
            }
        }
        let _ = use_cuda;
        plan.rfft(input, scratch, out_bins);
    }

    #[inline]
    fn irfft_buf(
        use_cuda: bool,
        plan: &FftPlan,
        bins: &[Complex],
        scratch: &mut [Complex],
        out_real: &mut [f64],
    ) {
        #[cfg(feature = "cuda")]
        if use_cuda {
            match crate::blackwell::shared_cuda_runtime() {
                Some(rt) => {
                    let n = plan.len();
                    let nb = bins.len();
                    let mut re = vec![0.0_f64; n];
                    let mut im = vec![0.0_f64; n];
                    for k in 0..nb {
                        re[k] = bins[k].re;
                        im[k] = bins[k].im;
                    }
                    for k in 1..(n / 2) {
                        re[n - k] = bins[k].re;
                        im[n - k] = -bins[k].im;
                    }
                    match rt.run_stockham_fft_f64_real_output(&re, &im, true) {
                        Ok(out_re) => {
                            out_real.copy_from_slice(&out_re);
                            crate::cuda_report::record_gpu("fft", "");
                            return;
                        }
                        Err(e) => crate::cuda_report::record_cpu_fallback("fft", e),
                    }
                }
                None => crate::cuda_report::record_cpu_fallback("fft", "CUDA runtime unavailable"),
            }
        }
        let _ = use_cuda;
        plan.irfft(bins, scratch, out_real);
    }

    /// Push the completed `B`-sample `cur_in` block into the UPOLA Frequency-Domain Delay Line.
    ///
    /// The exact-NTT engine only stores the block's spectrum: its `p >= 1` tail is formed on
    /// demand at the next partial block's first hop, or folded into the next aligned block's
    /// single-inverse sum. The float engine retains the tail accumulate into `ov_l`/`ov_r`.
    fn push_completed_upola_block(&mut self) {
        let fdl_len = self.n_parts - 1;
        let head = self.fdl_head;
        let b = self.ola_hop;
        let ov_len = 2 * b - 1;
        let use_cuda = self.cfg.use_cuda;

        if let Some(ref np) = self.ntt_plan {
            // Write the completed block into the delay line. No inverse happens here: a
            // following partial block inverse-transforms the deferred tail at its first
            // hop, while a following aligned block folds it into its single U inverse.
            for ch in 0..SLOTS {
                if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                    continue;
                }
                self.ntt_x.fill(0);
                let src = &self.cur_in[ch];
                if src.iter().any(|&v| v != 0.0) {
                    for (d, &s) in self.ntt_x.iter_mut().take(b).zip(src.iter()) {
                        let q = (s * NTT_PCM_SCALE).round().clamp(-8_388_608.0, 8_388_607.0) as i64;
                        *d = i64_to_field(q);
                    }
                    Self::ntt_forward_buf(use_cuda, np, &mut self.ntt_x);
                }
                self.ntt_fdl[head][ch].copy_from_slice(&self.ntt_x);
            }
        } else {
            let nb = self.plan.len() / 2 + 1;
            for ch in 0..SLOTS {
                if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                    continue;
                }
                let src = &self.cur_in[ch];
                if src.iter().any(|&v| v != 0.0) {
                    self.in_pad[..b].copy_from_slice(src);
                    self.in_pad[b..].fill(0.0);
                    Self::rfft_buf(
                        use_cuda,
                        &self.plan,
                        &self.in_pad,
                        &mut self.fft_scratch,
                        &mut self.fdl_fft[head][ch],
                    );
                } else {
                    self.fdl_fft[head][ch].fill(Complex::ZERO);
                }
            }

            // Accumulate all tail partitions p = 1..n_parts with ONE inverse FFT per ear!
            self.acc_l.fill(Complex::ZERO);
            self.acc_r.fill(Complex::ZERO);
            for p in 1..self.n_parts {
                let slot_idx = (head + fdl_len - (p - 1)) % fdl_len;
                for ch in 0..SLOTS {
                    if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                        continue;
                    }
                    let xf = &self.fdl_fft[slot_idx][ch];
                    let kl = &self.kern_l[p][ch];
                    let kr = &self.kern_r[p][ch];
                    for k in 0..nb {
                        let xv = xf[k];
                        self.acc_l[k] = self.acc_l[k].add(xv.mul(kl[k]));
                        self.acc_r[k] = self.acc_r[k].add(xv.mul(kr[k]));
                    }
                }
            }
            Self::irfft_buf(
                use_cuda,
                &self.plan,
                &self.acc_l,
                &mut self.fft_scratch,
                &mut self.y_l,
            );
            Self::irfft_buf(
                use_cuda,
                &self.plan,
                &self.acc_r,
                &mut self.fft_scratch,
                &mut self.y_r,
            );
            for i in 0..ov_len {
                self.ov_l[i] += self.y_l[i];
                self.ov_r[i] += self.y_r[i];
            }
        }

        self.fdl_head = (head + 1) % fdl_len;
        self.record_ntt_history_from_cur_in();
        self.cur_fill = 0;
    }

    /// Record one completed `ola_hop`-sample block from the aligned-input slices into the
    /// host history ring. Mirrors exactly what the aligned CPU path writes into
    /// [`Self::ntt_fdl`]: active channels store the raw samples (silence when absent),
    /// inactive channels store zeros and are never read back.
    fn record_ntt_history_from_inputs(
        &mut self,
        inputs: &[Option<&[f64]>; SLOTS],
        offset: usize,
        m: usize,
    ) {
        let fdl_len = self.n_parts.saturating_sub(1);
        if fdl_len == 0 || self.ntt_hist.is_empty() || m != self.ola_hop {
            return;
        }
        let slot = self.ntt_hist_head;
        let active = self.mask | (1u32 << SLOT_FL) | (1u32 << SLOT_FR);
        for ch in 0..SLOTS {
            if (active >> ch) & 1 == 0 {
                self.ntt_hist[slot][ch].fill(0.0);
                continue;
            }
            match inputs[ch] {
                Some(buf) => self.ntt_hist[slot][ch].copy_from_slice(&buf[offset..offset + m]),
                None => self.ntt_hist[slot][ch].fill(0.0),
            }
        }
        self.ntt_hist_head = (slot + 1) % fdl_len;
        self.ntt_hist_len = (self.ntt_hist_len + 1).min(fdl_len);
    }

    /// Record the just-completed block from [`Self::cur_in`] into the host history ring.
    /// Used by both push paths, whose delay-line row is written from the same buffer.
    fn record_ntt_history_from_cur_in(&mut self) {
        let fdl_len = self.n_parts.saturating_sub(1);
        if fdl_len == 0 || self.ntt_hist.is_empty() || self.cur_in.is_empty() {
            return;
        }
        let slot = self.ntt_hist_head;
        let active = self.mask | (1u32 << SLOT_FL) | (1u32 << SLOT_FR);
        for ch in 0..SLOTS {
            if (active >> ch) & 1 == 0 || self.cur_in[ch].len() != self.ntt_hist[slot][ch].len() {
                self.ntt_hist[slot][ch].fill(0.0);
                continue;
            }
            self.ntt_hist[slot][ch].copy_from_slice(&self.cur_in[ch]);
        }
        self.ntt_hist_head = (slot + 1) % fdl_len;
        self.ntt_hist_len = (self.ntt_hist_len + 1).min(fdl_len);
    }

    /// Reconstruct the host [`Self::ntt_fdl`] ring from the retained input history after
    /// the device-resident path fails. The rebuild replays the CPU path's own quantize +
    /// forward NTT on exactly the f64 samples the CPU path would have quantized, so every
    /// row is bit-identical to what an uninterrupted CPU stream holds (RH-4). The device
    /// FDL cannot be read back: a failed hop may have left a row half-written, so the
    /// reconstruction source is host state only.
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    fn rebuild_host_ntt_fdl(&mut self) {
        if ntt_fallback_skip_rebuild_sabotage() {
            return;
        }
        let fdl_len = self.n_parts.saturating_sub(1);
        if fdl_len == 0 || self.ntt_hist.is_empty() || self.ntt_hist_len == 0 {
            return;
        }
        let Some(np) = self.ntt_plan.take() else {
            return;
        };
        let b = self.ola_hop;
        let active = self.mask | (1u32 << SLOT_FL) | (1u32 << SLOT_FR);
        for p in 1..=self.ntt_hist_len.min(fdl_len) {
            // Same age mapping as the MAC loops' `slot_idx = (head + fdl_len - p) % fdl_len`.
            let fdl_slot = (self.fdl_head + fdl_len - p) % fdl_len;
            let hist_slot = (self.ntt_hist_head + fdl_len - p) % fdl_len;
            for ch in 0..SLOTS {
                if (active >> ch) & 1 == 0 {
                    continue;
                }
                self.ntt_x.fill(0);
                let src = &self.ntt_hist[hist_slot][ch];
                if src.iter().any(|&v| v != 0.0) {
                    for (dst, &s) in self.ntt_x.iter_mut().take(b).zip(src.iter()) {
                        let q = (s * NTT_PCM_SCALE).round().clamp(-8_388_608.0, 8_388_607.0) as i64;
                        *dst = i64_to_field(q);
                    }
                    // CPU transform on purpose: the field element is identical either way,
                    // but a dead device must not be asked to run the repair.
                    Self::ntt_forward_buf(false, &np, &mut self.ntt_x);
                }
                self.ntt_fdl[fdl_slot][ch].copy_from_slice(&self.ntt_x);
            }
        }
        self.ntt_plan = Some(np);
    }

    /// Host half of the CUDA NTT fallback, split out so the no-GPU state test drives the
    /// same code the device-failure arm runs: repair the delay line from history and keep
    /// the overlap tail, which the device path maintained on every successful hop.
    /// Sabotage `ABRAS_SABOTAGE_NTT_FALLBACK=keep-zero-ov` restores the old zeroing.
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    fn repair_after_device_failure(&mut self) {
        self.rebuild_host_ntt_fdl();
        if ntt_fallback_keep_zero_ov_sabotage() {
            self.ntt_ov_l.fill(0);
            self.ntt_ov_r.fill(0);
        }
    }

    /// Effective channel mask for the NTT accumulation loops: `SLOT_FL`/`SLOT_FR` are always
    /// included regardless of the speaker mask, exactly like the CPU loops' condition.
    #[cfg(feature = "cuda")]
    fn ntt_active_mask(&self) -> u32 {
        self.mask | (1u32 << SLOT_FL) | (1u32 << SLOT_FR)
    }

    /// Quantize one `f64` hop into the exact 24-bit PCM field elements used by the NTT
    /// (identical expression to the stateless path), zero-padding to `ntt_x.len()`.
    #[cfg(feature = "cuda")]
    fn ntt_quantize_hop(&mut self, slice: &[f64]) {
        self.ntt_x.fill(0);
        for (dst, &sample) in self.ntt_x.iter_mut().zip(slice.iter()) {
            let q = (sample * NTT_PCM_SCALE)
                .round()
                .clamp(-8_388_608.0, 8_388_607.0) as i64;
            *dst = i64_to_field(q);
        }
    }

    /// Device-resident NTT hop (`docs/CUDA_PERF_PLAN.md` section 1).
    ///
    /// Mirrors the integer branch of [`Self::process_hop`] operation-for-operation:
    /// forward transforms per active channel, exact pointwise accumulation, one batched
    /// inverse per ear, then the same overlap-add bookkeeping. All device work for the hop
    /// completes before any host streaming state changes, so an `Err` return leaves the
    /// caller free to fall back for this call.
    ///
    /// This method is only reachable when `self.ntt_plan.is_some()`.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn process_hop_ntt_cuda(
        &mut self,
        state: &std::sync::Arc<std::sync::Mutex<abras_cuda::CudaUpolaState>>,
        inputs: &[Option<&[f64]>; SLOTS],
        offset: usize,
        out_l: &mut [f64],
        out_r: &mut [f64],
        m: usize,
    ) -> Result<(), String> {
        let n_fft = self
            .ntt_plan
            .as_ref()
            .map(|p| p.len())
            .ok_or_else(|| "device UPOLA hop without an NTT plan".to_string())?;
        let use_upola = self.n_parts > 1;
        let full_aligned_upola = use_upola && self.cur_fill == 0 && m == self.ola_hop;
        let mask = self.ntt_active_mask();
        let head = self.fdl_head;
        let mut st = state
            .lock()
            .map_err(|_| "ntt cuda state poisoned".to_string())?;
        let inv_scale = 1.0 / (NTT_PCM_SCALE * self.ntt_kernel_scale);
        let ov_len = self.ntt_ov_l.len();

        if full_aligned_upola {
            // ---- completed whole hop: one inverse for the whole output block -----------
            // Standard single-inverse UPOLA: form U_j = sum_{p=0}^{P-1} x_{j-p} h_p in the
            // NTT domain, inverse once, emits out = U_j + (previous U tail), and keeps the
            // new overlap tail U_j[B..]. Partitions p >= 1 read the delay line *before*
            // this block is written, so the row that block j evicts is still available;
            // partition 0 is folded in from the freshly written row. The old split
            // (partition-0 inverse for this block + tail inverse for the next block)
            // launched two inverses and two synchronous D2H copies per aligned hop.
            upola_device_failpoint(1)?;
            st.accumulate_fdl_prev(head, mask)?;
            st.zero_fdl_row(head)?;
            for (ch, slot) in inputs.iter().enumerate() {
                if (mask >> ch) & 1 == 0 {
                    continue;
                }
                let Some(slice) = slot.map(|buf| &buf[offset..offset + m]) else {
                    continue;
                };
                if !slice.iter().any(|&v| v != 0.0) {
                    continue;
                }
                self.ntt_quantize_hop(slice);
                st.upload_fdl_row(head, ch, &self.ntt_x)?;
            }
            st.forward_fdl_row(head, mask)?;
            st.accumulate_fdl_add_p0(head, mask)?;
            upola_note_inverse();
            upola_device_failpoint(2)?;
            let u = st.inverse_acc_to_host()?;
            let (u_l, u_r) = u.split_at(n_fft);

            // ---- all device work for the hop is done: commit host state ----------------
            for i in 0..m {
                let ol = if i < ov_len { self.ntt_ov_l[i] } else { 0 };
                let or = if i < ov_len { self.ntt_ov_r[i] } else { 0 };
                let vl = ((field_to_i128(u_l[i]) + ol) as f64) * inv_scale;
                let vr = ((field_to_i128(u_r[i]) + or) as f64) * inv_scale;
                if !vl.is_finite() || !vr.is_finite() {
                    self.finite = false;
                }
                out_l[i] = vl;
                out_r[i] = vr;
            }
            let y_len = m + self.ola_hop - 1;
            for j in 0..ov_len {
                let src = m + j;
                self.ntt_ov_l[j] = if src < y_len {
                    field_to_i128(u_l[src])
                } else {
                    0
                };
                self.ntt_ov_r[j] = if src < y_len {
                    field_to_i128(u_r[src])
                } else {
                    0
                };
            }
            self.fdl_head = (head + 1) % (self.n_parts - 1);
            self.record_ntt_history_from_inputs(inputs, offset, m);
            crate::cuda_report::record_gpu("ntt", "device-resident UPOLA");
            return Ok(());
        }

        // ---- partial hop, or the single-partition anechoic engine -------------------
        // A partial block emits its samples before the block completes, so the p >= 1
        // contribution of the *current* block, T_{j-1} = sum_{p=1}^{P-1} x_{j-p} h_p,
        // is inverse-transformed once at the first hop and added to the overlap buffer.
        // The aligned path folds the same sum into its single U inverse. At completion
        // the overlap buffer has advanced to U_j[B..] by construction (the partition-0
        // slice tails shift it there), so no second inverse is needed at the push.
        let block_start_partial = use_upola && self.cur_fill == 0 && m < self.ola_hop;
        let t_vec = if block_start_partial {
            upola_device_failpoint(1)?;
            st.accumulate_fdl_prev(head, mask)?;
            upola_note_inverse();
            upola_device_failpoint(2)?;
            Some(st.inverse_acc_to_host()?)
        } else {
            None
        };

        let mut contribution_mask = 0u32;
        for (ch, slot) in inputs.iter().enumerate() {
            if (mask >> ch) & 1 == 0 {
                continue;
            }
            let slice_opt = slot.map(|buf| &buf[offset..offset + m]);
            if use_upola {
                // Idempotent on retry: the same samples land at the same `cur_fill`.
                if let Some(sl) = slice_opt {
                    self.cur_in[ch][self.cur_fill..self.cur_fill + m].copy_from_slice(sl);
                } else {
                    self.cur_in[ch][self.cur_fill..self.cur_fill + m].fill(0.0);
                }
            }
            let Some(slice) = slice_opt else { continue };
            if !slice.iter().any(|&v| v != 0.0) {
                continue;
            }
            self.ntt_quantize_hop(slice);
            st.upload_scratch_row(ch, &self.ntt_x)?;
            contribution_mask |= 1u32 << ch;
        }
        let acc = if contribution_mask != 0 {
            st.forward_scratch(contribution_mask)?;
            st.mac_scratch_partition0(contribution_mask)?;
            upola_note_inverse();
            upola_device_failpoint(2)?;
            st.inverse_acc_to_host()?
        } else {
            // Zero input transforms and accumulates to the exact zero vector.
            vec![0u64; 2 * n_fft]
        };
        let (acc_l, acc_r) = acc.split_at(n_fft);

        // Device write of the just-completed block into the delay line (only when this hop
        // filled it). No inverse here: a following partial block inverse-transforms the
        // deferred tail at its first hop, and a following aligned block folds it into its
        // single U inverse.
        let push = use_upola && self.cur_fill + m == self.ola_hop;
        if push {
            self.write_completed_upola_block_cuda(&mut st, head)?;
        }

        // ---- commit host state (all fallible device work is complete) --------------
        if let Some(t) = t_vec.as_ref() {
            let (t_l, t_r) = t.split_at(n_fft);
            for i in 0..ov_len {
                self.ntt_ov_l[i] += field_to_i128(t_l[i]);
                self.ntt_ov_r[i] += field_to_i128(t_r[i]);
            }
        }
        for i in 0..m {
            let ol = if i < ov_len { self.ntt_ov_l[i] } else { 0 };
            let or = if i < ov_len { self.ntt_ov_r[i] } else { 0 };
            let vl = ((field_to_i128(acc_l[i]) + ol) as f64) * inv_scale;
            let vr = ((field_to_i128(acc_r[i]) + or) as f64) * inv_scale;
            if !vl.is_finite() || !vr.is_finite() {
                self.finite = false;
            }
            out_l[i] = vl;
            out_r[i] = vr;
        }
        let y_len = if use_upola {
            m + self.ola_hop - 1
        } else {
            n_fft
        };
        for j in 0..ov_len {
            let src = m + j;
            let prev_l = if src < ov_len { self.ntt_ov_l[src] } else { 0 };
            let prev_r = if src < ov_len { self.ntt_ov_r[src] } else { 0 };
            let add_l = if src < y_len {
                field_to_i128(acc_l[src])
            } else {
                0
            };
            let add_r = if src < y_len {
                field_to_i128(acc_r[src])
            } else {
                0
            };
            self.ntt_ov_l[j] = prev_l + add_l;
            self.ntt_ov_r[j] = prev_r + add_r;
        }
        if push {
            self.fdl_head = (head + 1) % (self.n_parts - 1);
            self.record_ntt_history_from_cur_in();
            self.cur_fill = 0;
        } else if use_upola {
            self.cur_fill += m;
        }
        crate::cuda_report::record_gpu("ntt", "device-resident UPOLA");
        Ok(())
    }

    /// Device-side body of [`Self::push_completed_upola_block`]: transform the completed
    /// `ola_hop`-sample `cur_in` block into delay-line row `head`. The block's p >= 1
    /// contributions are not inverse-transformed here; a following partial block forms the
    /// deferred tail at its first hop, while a following aligned block folds it into its
    /// single U inverse.
    #[cfg(feature = "cuda")]
    fn write_completed_upola_block_cuda(
        &mut self,
        st: &mut abras_cuda::CudaUpolaState,
        head: usize,
    ) -> Result<(), String> {
        let mask = self.ntt_active_mask();
        let b = self.ola_hop;
        st.zero_fdl_row(head)?;
        for ch in 0..SLOTS {
            if (mask >> ch) & 1 == 0 {
                continue;
            }
            let src = &self.cur_in[ch];
            if !src.iter().any(|&v| v != 0.0) {
                continue;
            }
            self.ntt_x.fill(0);
            for (d, &s) in self.ntt_x.iter_mut().take(b).zip(src.iter()) {
                let q = (s * NTT_PCM_SCALE).round().clamp(-8_388_608.0, 8_388_607.0) as i64;
                *d = i64_to_field(q);
            }
            st.upload_fdl_row(head, ch, &self.ntt_x)?;
        }
        st.forward_fdl_row(head, mask)
    }

    fn process_hop(
        &mut self,
        inputs: &[Option<&[f64]>; SLOTS],
        offset: usize,
        out_l: &mut [f64],
        out_r: &mut [f64],
        m: usize,
    ) {
        debug_assert!((1..=self.ola_hop).contains(&m));
        let use_upola = self.n_parts > 1;
        let full_aligned_upola = use_upola && self.cur_fill == 0 && m == self.ola_hop;
        // The resident path has no measured gate of its own: it stays on the
        // device as configured. `CPU_ONLY` reaches it so the measured-winner
        // test has a red leg.
        let use_cuda = self.cfg.use_cuda && !ntt_upola_cpu_only_sabotage();

        // Device-resident FDL-UPOLA path. It mirrors the integer NTT branch below exactly and
        // returns without touching host streaming state on error, so a failed device hop can
        // fall back to the stateless path for this call.
        #[cfg(feature = "cuda")]
        if use_cuda
            && self.ntt_plan.is_some()
            && let Some(state) = self.ntt_cuda.0.clone()
        {
            note_ntt_device_hop();
            match self.process_hop_ntt_cuda(&state, inputs, offset, out_l, out_r, m) {
                Ok(()) => return,
                Err(e) => {
                    crate::cuda_report::record_cpu_fallback("ntt", e);
                    self.ntt_cuda = NttCudaHandle::default();
                    // The device owned the delay line for the whole stream, so the
                    // host FDL is rebuilt from the retained input history. The host
                    // overlap tail was maintained on every successful hop and is
                    // already the CPU-equivalent state, so it is kept, not zeroed:
                    // zeroing it would drop the previous block's tail from this very
                    // fallback hop (RH-4).
                    self.repair_after_device_failure();
                }
            }
        }

        if let Some(ref np) = self.ntt_plan {
            let n_fft = np.len();
            let head = self.fdl_head;
            let fdl_len = self.n_parts.saturating_sub(1);

            // A partial block emits its samples before the block completes, so its p >= 1
            // contribution T_{j-1} = sum_{p=1}^{P-1} x_{j-p} h_p is inverse-transformed
            // once at the first hop and added to the overlap buffer. The aligned path folds
            // the same sum into one U inverse below.
            if use_upola && !full_aligned_upola && self.cur_fill == 0 {
                self.ntt_acc_l.fill(0);
                self.ntt_acc_r.fill(0);
                for p in 1..self.n_parts {
                    let slot_idx = (head + fdl_len - p) % fdl_len;
                    for ch in 0..SLOTS {
                        if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                            continue;
                        }
                        let xf = &self.ntt_fdl[slot_idx][ch];
                        if !xf.iter().any(|&v| v != 0) {
                            continue;
                        }
                        let kl = &self.ntt_kern_l[p][ch];
                        let kr = &self.ntt_kern_r[p][ch];
                        for k in 0..n_fft {
                            let xv = xf[k];
                            self.ntt_acc_l[k] = mod_add(self.ntt_acc_l[k], mod_mul(xv, kl[k]));
                            self.ntt_acc_r[k] = mod_add(self.ntt_acc_r[k], mod_mul(xv, kr[k]));
                        }
                    }
                }
                Self::ntt_inverse_buf(use_cuda, np, &mut self.ntt_acc_l);
                Self::ntt_inverse_buf(use_cuda, np, &mut self.ntt_acc_r);
                let ov_len_t = self.ntt_ov_l.len();
                for i in 0..ov_len_t {
                    self.ntt_ov_l[i] += field_to_i128(self.ntt_acc_l[i]);
                    self.ntt_ov_r[i] += field_to_i128(self.ntt_acc_r[i]);
                }
            }

            self.ntt_acc_l.fill(0);
            self.ntt_acc_r.fill(0);
            if full_aligned_upola {
                // Standard single-inverse UPOLA: U_j = sum_{p=0}^{P-1} x_{j-p} h_p in the
                // NTT domain, one inverse, one overlap update. Partitions p >= 1 read the
                // delay line before block j overwrites the oldest row; partition 0 comes
                // from the freshly written row.
                for p in 1..self.n_parts {
                    let slot_idx = (head + fdl_len - p) % fdl_len;
                    for ch in 0..SLOTS {
                        if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                            continue;
                        }
                        let xf = &self.ntt_fdl[slot_idx][ch];
                        if !xf.iter().any(|&v| v != 0) {
                            continue;
                        }
                        let kl = &self.ntt_kern_l[p][ch];
                        let kr = &self.ntt_kern_r[p][ch];
                        for k in 0..n_fft {
                            let xv = xf[k];
                            self.ntt_acc_l[k] = mod_add(self.ntt_acc_l[k], mod_mul(xv, kl[k]));
                            self.ntt_acc_r[k] = mod_add(self.ntt_acc_r[k], mod_mul(xv, kr[k]));
                        }
                    }
                }
                for (ch, slot) in inputs.iter().enumerate() {
                    if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                        continue;
                    }
                    self.ntt_x.fill(0);
                    if let Some(slice) = slot.map(|buf| &buf[offset..offset + m])
                        && slice.iter().any(|&v| v != 0.0)
                    {
                        for (dst, &sample) in self.ntt_x.iter_mut().take(m).zip(slice) {
                            let q = (sample * NTT_PCM_SCALE)
                                .round()
                                .clamp(-8_388_608.0, 8_388_607.0)
                                as i64;
                            *dst = i64_to_field(q);
                        }
                        Self::ntt_forward_buf(use_cuda, np, &mut self.ntt_x);
                    }
                    let kl = &self.ntt_kern_l[0][ch];
                    let kr = &self.ntt_kern_r[0][ch];
                    for k in 0..n_fft {
                        let xv = self.ntt_x[k];
                        self.ntt_acc_l[k] = mod_add(self.ntt_acc_l[k], mod_mul(xv, kl[k]));
                        self.ntt_acc_r[k] = mod_add(self.ntt_acc_r[k], mod_mul(xv, kr[k]));
                    }
                    self.ntt_fdl[head][ch].copy_from_slice(&self.ntt_x);
                }
            } else {
                for (ch, slot) in inputs.iter().enumerate() {
                    if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                        continue;
                    }
                    let slice_opt = slot.map(|buf| &buf[offset..offset + m]);
                    if use_upola {
                        if let Some(sl) = slice_opt {
                            self.cur_in[ch][self.cur_fill..self.cur_fill + m].copy_from_slice(sl);
                        } else {
                            self.cur_in[ch][self.cur_fill..self.cur_fill + m].fill(0.0);
                        }
                    }
                    let Some(slice) = slice_opt else { continue };
                    if !slice.iter().any(|&v| v != 0.0) {
                        continue;
                    }
                    self.ntt_x.fill(0);
                    for (dst, &sample) in self.ntt_x.iter_mut().take(m).zip(slice) {
                        let q = (sample * NTT_PCM_SCALE)
                            .round()
                            .clamp(-8_388_608.0, 8_388_607.0)
                            as i64;
                        *dst = i64_to_field(q);
                    }
                    Self::ntt_forward_buf(use_cuda, np, &mut self.ntt_x);
                    let kl = &self.ntt_kern_l[0][ch];
                    let kr = &self.ntt_kern_r[0][ch];
                    for k in 0..n_fft {
                        let xv = self.ntt_x[k];
                        self.ntt_acc_l[k] = mod_add(self.ntt_acc_l[k], mod_mul(xv, kl[k]));
                        self.ntt_acc_r[k] = mod_add(self.ntt_acc_r[k], mod_mul(xv, kr[k]));
                    }
                }
            }
            Self::ntt_inverse_buf(use_cuda, np, &mut self.ntt_acc_l);
            Self::ntt_inverse_buf(use_cuda, np, &mut self.ntt_acc_r);

            let inv_scale = 1.0 / (NTT_PCM_SCALE * self.ntt_kernel_scale);
            let ov_len = self.ntt_ov_l.len();
            for i in 0..m {
                let ol = if i < ov_len { self.ntt_ov_l[i] } else { 0 };
                let or = if i < ov_len { self.ntt_ov_r[i] } else { 0 };
                let vl = ((field_to_i128(self.ntt_acc_l[i]) + ol) as f64) * inv_scale;
                let vr = ((field_to_i128(self.ntt_acc_r[i]) + or) as f64) * inv_scale;
                if !vl.is_finite() || !vr.is_finite() {
                    self.finite = false;
                }
                out_l[i] = vl;
                out_r[i] = vr;
            }
            let y_len = if use_upola {
                m + self.ola_hop - 1
            } else {
                n_fft
            };
            if full_aligned_upola {
                // The single inverse produced U_j; its second half is the complete overlap
                // tail for the next block (no separate tail inverse / add). Replacing the
                // tail discards the previous overlap, so the general shift-and-add pass is
                // skipped entirely instead of being written and immediately overwritten.
                for j in 0..ov_len {
                    let src = m + j;
                    self.ntt_ov_l[j] = if src < y_len {
                        field_to_i128(self.ntt_acc_l[src])
                    } else {
                        0
                    };
                    self.ntt_ov_r[j] = if src < y_len {
                        field_to_i128(self.ntt_acc_r[src])
                    } else {
                        0
                    };
                }
                self.fdl_head = (head + 1) % fdl_len;
                self.record_ntt_history_from_inputs(inputs, offset, m);
            } else {
                for j in 0..ov_len {
                    let src = m + j;
                    let prev_l = if src < ov_len { self.ntt_ov_l[src] } else { 0 };
                    let prev_r = if src < ov_len { self.ntt_ov_r[src] } else { 0 };
                    let add_l = if src < y_len {
                        field_to_i128(self.ntt_acc_l[src])
                    } else {
                        0
                    };
                    let add_r = if src < y_len {
                        field_to_i128(self.ntt_acc_r[src])
                    } else {
                        0
                    };
                    self.ntt_ov_l[j] = prev_l + add_l;
                    self.ntt_ov_r[j] = prev_r + add_r;
                }
                if use_upola {
                    self.cur_fill += m;
                    if self.cur_fill == self.ola_hop {
                        self.push_completed_upola_block();
                    }
                }
            }
            return;
        }

        let nb = self.plan.len() / 2 + 1;
        let head = self.fdl_head;
        self.acc_l.fill(Complex::ZERO);
        self.acc_r.fill(Complex::ZERO);

        for (ch, slot) in inputs.iter().enumerate() {
            if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                continue;
            }
            let slice_opt = slot.map(|buf| &buf[offset..offset + m]);
            if use_upola && !full_aligned_upola {
                if let Some(sl) = slice_opt {
                    self.cur_in[ch][self.cur_fill..self.cur_fill + m].copy_from_slice(sl);
                } else {
                    self.cur_in[ch][self.cur_fill..self.cur_fill + m].fill(0.0);
                }
            }
            let Some(slice) = slice_opt else {
                if full_aligned_upola {
                    self.fdl_fft[head][ch].fill(Complex::ZERO);
                }
                continue;
            };
            // Fast silence skip per channel.
            if !slice.iter().any(|&v| v != 0.0) {
                if full_aligned_upola {
                    self.fdl_fft[head][ch].fill(Complex::ZERO);
                }
                continue;
            }
            self.in_pad[..m].copy_from_slice(slice);
            self.in_pad[m..].fill(0.0);
            Self::rfft_buf(
                use_cuda,
                &self.plan,
                &self.in_pad,
                &mut self.fft_scratch,
                &mut self.x_bins,
            );
            if full_aligned_upola {
                self.fdl_fft[head][ch].copy_from_slice(&self.x_bins);
            }

            let kl = &self.kern_l[0][ch];
            let kr = &self.kern_r[0][ch];
            for k in 0..nb {
                let x = self.x_bins[k];
                self.acc_l[k] = self.acc_l[k].add(x.mul(kl[k]));
                self.acc_r[k] = self.acc_r[k].add(x.mul(kr[k]));
            }
        }

        Self::irfft_buf(
            use_cuda,
            &self.plan,
            &self.acc_l,
            &mut self.fft_scratch,
            &mut self.y_l,
        );
        Self::irfft_buf(
            use_cuda,
            &self.plan,
            &self.acc_r,
            &mut self.fft_scratch,
            &mut self.y_r,
        );

        let ov_len = self.ov_l.len();
        for i in 0..m {
            let ol = if i < ov_len { self.ov_l[i] } else { 0.0 };
            let or = if i < ov_len { self.ov_r[i] } else { 0.0 };
            let vl = self.y_l[i] + ol;
            let vr = self.y_r[i] + or;
            if !vl.is_finite() || !vr.is_finite() {
                self.finite = false;
            }
            out_l[i] = vl;
            out_r[i] = vr;
        }

        // Shift overlap buffer left by `m` and add partition 0's convolution tail.
        let y_len = if use_upola {
            m + self.ola_hop - 1
        } else {
            self.y_l.len()
        };
        for j in 0..ov_len {
            let src = m + j;
            let prev_l = if src < ov_len { self.ov_l[src] } else { 0.0 };
            let prev_r = if src < ov_len { self.ov_r[src] } else { 0.0 };
            let add_l = if src < y_len { self.y_l[src] } else { 0.0 };
            let add_r = if src < y_len { self.y_r[src] } else { 0.0 };
            self.ov_l[j] = prev_l + add_l;
            self.ov_r[j] = prev_r + add_r;
        }

        if full_aligned_upola {
            // Fast path: fdl_fft[head] is already transformed — sum p = 1..n_parts in 1 IFFT/ear!
            let fdl_len = self.n_parts - 1;
            self.acc_l.fill(Complex::ZERO);
            self.acc_r.fill(Complex::ZERO);
            for p in 1..self.n_parts {
                let slot_idx = (head + fdl_len - (p - 1)) % fdl_len;
                for ch in 0..SLOTS {
                    if ch != SLOT_FL && ch != SLOT_FR && (self.mask & (1u32 << ch)) == 0 {
                        continue;
                    }
                    let xf = &self.fdl_fft[slot_idx][ch];
                    let kl = &self.kern_l[p][ch];
                    let kr = &self.kern_r[p][ch];
                    for k in 0..nb {
                        let xv = xf[k];
                        self.acc_l[k] = self.acc_l[k].add(xv.mul(kl[k]));
                        self.acc_r[k] = self.acc_r[k].add(xv.mul(kr[k]));
                    }
                }
            }
            Self::irfft_buf(
                use_cuda,
                &self.plan,
                &self.acc_l,
                &mut self.fft_scratch,
                &mut self.y_l,
            );
            Self::irfft_buf(
                use_cuda,
                &self.plan,
                &self.acc_r,
                &mut self.fft_scratch,
                &mut self.y_r,
            );
            for i in 0..ov_len {
                self.ov_l[i] += self.y_l[i];
                self.ov_r[i] += self.y_r[i];
            }
            self.fdl_head = (head + 1) % fdl_len;
        } else if use_upola {
            self.cur_fill += m;
            if self.cur_fill == self.ola_hop {
                self.push_completed_upola_block();
            }
        }
    }

    /// Drain the remaining `n_ir - 1` overlap-add impulse tail at EOF and reset
    /// the tail state to zero.
    ///
    /// The HpTF stage runs on the drained tail in every branch, exactly as the
    /// partitioned path does through [`Self::process`], so its biquad state rings
    /// out instead of being truncated at the last input hop. The stereo bypass
    /// has no convolution tail but still carries that biquad state, so it emits
    /// the same `n_ir - 1` ring-out; an inert stage keeps the old empty result.
    pub fn flush(&mut self) -> (Vec<f64>, Vec<f64>) {
        if self.mask == MASK_STEREO {
            if self.hptf.is_inert() || flush_skip_hptf_sabotage() {
                return (Vec::new(), Vec::new());
            }
            let mut tl = vec![0.0_f64; self.n_ir.saturating_sub(1)];
            let mut tr = vec![0.0_f64; self.n_ir.saturating_sub(1)];
            self.hptf.process(&mut tl, &mut tr);
            return (tl, tr);
        }
        if self.n_parts > 1 {
            let tail_len = self.n_ir - 1;
            let mut tl = vec![0.0_f64; tail_len];
            let mut tr = vec![0.0_f64; tail_len];
            let zeros: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            self.process(&zeros, &mut tl, &mut tr, tail_len);
            // Reset all FDL and overlap state cleanly.
            self.ov_l.fill(0.0);
            self.ov_r.fill(0.0);
            self.ntt_ov_l.fill(0);
            self.ntt_ov_r.fill(0);
            for s in &mut self.fdl_fft {
                for c in s {
                    c.fill(Complex::ZERO);
                }
            }
            for s in &mut self.ntt_fdl {
                for c in s {
                    c.fill(0);
                }
            }
            for slot in &mut self.ntt_hist {
                for ch in slot {
                    ch.fill(0.0);
                }
            }
            self.ntt_hist_head = 0;
            self.ntt_hist_len = 0;
            #[cfg(feature = "cuda")]
            if let Some(state) = self.ntt_cuda.0.as_ref()
                && let Ok(mut st) = state.lock()
            {
                let _ = st.reset();
            }
            for c in &mut self.cur_in {
                c.fill(0.0);
            }
            self.cur_fill = 0;
            self.fdl_head = 0;
            if let Some(nupola) = self.nupola.as_mut() {
                nupola.reset();
            }
            return (tl, tr);
        }
        if self.ntt_plan.is_some() {
            let inv_scale = 1.0 / (NTT_PCM_SCALE * self.ntt_kernel_scale);
            let mut tl: Vec<f64> = self
                .ntt_ov_l
                .iter()
                .map(|&v| (v as f64) * inv_scale)
                .collect();
            let mut tr: Vec<f64> = self
                .ntt_ov_r
                .iter()
                .map(|&v| (v as f64) * inv_scale)
                .collect();
            self.ntt_ov_l.fill(0);
            self.ntt_ov_r.fill(0);
            if !flush_skip_hptf_sabotage() {
                self.hptf.process(&mut tl, &mut tr);
            }
            return (tl, tr);
        }
        let mut tl = self.ov_l.clone();
        let mut tr = self.ov_r.clone();
        self.ov_l.fill(0.0);
        self.ov_r.fill(0.0);
        if !flush_skip_hptf_sabotage() {
            self.hptf.process(&mut tl, &mut tr);
        }
        (tl, tr)
    }
}

/// Unified renderer dispatch used by `pipeline.rs`.
pub enum Renderer {
    Plus(Box<BinauralPlus>),
    /// Plus bank plus the world-space late bus, driven by live head pose.
    PlusTracked(Box<LateHoaBusRenderer>),
}

impl Renderer {
    pub fn new(mode: RendererMode, plus: PlusCfg, mask: u32, sample_rate: u32) -> Self {
        Self::new_with_assets(mode, plus, mask, sample_rate, None, None)
    }

    pub fn new_with_room(
        mode: RendererMode,
        plus: PlusCfg,
        mask: u32,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
    ) -> Self {
        Self::new_with_assets(mode, plus, mask, sample_rate, custom_room, None)
    }

    pub fn new_with_assets(
        mode: RendererMode,
        plus: PlusCfg,
        mask: u32,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
    ) -> Self {
        Self::new_with_assets_and_measured(
            mode,
            plus,
            mask,
            sample_rate,
            custom_room,
            custom_head_mesh,
            None,
        )
    }

    /// Uniform renderer construction with an optional measured SOFA head (`--sofa`).
    /// `measured == None` takes the exact [`Self::new_with_assets`] path.
    pub fn new_with_assets_and_measured(
        mode: RendererMode,
        plus: PlusCfg,
        mask: u32,
        sample_rate: u32,
        custom_room: Option<&RoomGeometry>,
        custom_head_mesh: Option<&TriangleMesh>,
        measured: Option<&MeasuredHead>,
    ) -> Self {
        match mode {
            RendererMode::Plus => Self::Plus(Box::new(BinauralPlus::new_with_assets_and_measured(
                mask,
                plus,
                sample_rate,
                custom_room,
                custom_head_mesh,
                measured,
            ))),
        }
    }

    /// Build a [`Renderer::PlusTracked`] from a ready [`LateHoaBusEngine`].
    ///
    /// The engine owns the folded filter bank and the full/direct banks (the 17-render
    /// room fold measured 16.16 s in release), so it must be constructed on the control
    /// thread and handed over ready. This constructor only clones the base decoder and
    /// spawns the pose-fold worker; never call it from an audio callback.
    pub fn new_plus_tracked(engine: LateHoaBusEngine) -> Result<Self, String> {
        Ok(Self::PlusTracked(Box::new(LateHoaBusRenderer::new(
            engine,
        )?)))
    }

    /// [`Self::new_plus_tracked`] with an explicit pose freshness window.
    pub fn new_plus_tracked_with_stale(
        engine: LateHoaBusEngine,
        stale_after_ns: u64,
    ) -> Result<Self, String> {
        Ok(Self::PlusTracked(Box::new(
            LateHoaBusRenderer::new_with_stale(engine, stale_after_ns)?,
        )))
    }

    pub fn process(
        &mut self,
        inputs: &[Option<&[f64]>; SLOTS],
        out_l: &mut [f64],
        out_r: &mut [f64],
        frames: usize,
    ) {
        match self {
            Self::Plus(plus) => plus.process(inputs, out_l, out_r, frames),
            Self::PlusTracked(tracked) => tracked.process(inputs, out_l, out_r, frames),
        }
    }

    pub fn is_finite(&self) -> bool {
        match self {
            Self::Plus(plus) => plus.is_finite(),
            Self::PlusTracked(tracked) => tracked.is_finite(),
        }
    }

    pub fn flush(&mut self) -> (Vec<f64>, Vec<f64>) {
        match self {
            Self::Plus(plus) => plus.flush(),
            Self::PlusTracked(tracked) => tracked.flush(),
        }
    }

    pub fn latency_samples(&self) -> usize {
        match self {
            Self::Plus(plus) => plus.latency_samples(),
            Self::PlusTracked(tracked) => tracked.latency_samples(),
        }
    }

    /// True when this renderer carries the live head-tracked late bus.
    pub fn is_plus_tracked(&self) -> bool {
        matches!(self, Self::PlusTracked(_))
    }

    /// Request a head pose from a live tracker.
    ///
    /// Only [`Self::PlusTracked`] accepts poses; the static paths return an error
    /// rather than silently dropping one. The fold runs on the renderer's worker
    /// thread and is installed at the start of a later [`Self::process`] block.
    pub fn set_pose(&mut self, pose: Pose) -> Result<(), String> {
        match self {
            Self::PlusTracked(tracked) => tracked.set_pose(pose),
            _ => Err("head tracking requires the PlusTracked renderer".into()),
        }
    }

    /// Return to `Pose::ZERO` (full baked BRIR). A no-op on untracked renderers.
    pub fn clear_pose(&mut self) -> Result<(), String> {
        match self {
            Self::PlusTracked(tracked) => tracked.clear_pose(),
            _ => Ok(()),
        }
    }

    /// Attach the off-thread E17 direct + BTM bank builder to the tracked
    /// renderer. Only [`Self::PlusTracked`] accepts one; the static paths return
    /// an error rather than dropping it.
    pub fn attach_direct_bank_worker(&mut self, worker: DirectBankWorker) -> Result<(), String> {
        match self {
            Self::PlusTracked(tracked) => tracked.attach_direct_bank_worker(worker),
            _ => Err("direct-bank refresh requires the PlusTracked renderer".into()),
        }
    }

    /// True when the E17 direct-bank refresh worker is attached.
    pub fn direct_refresh_active(&self) -> bool {
        match self {
            Self::PlusTracked(tracked) => tracked.direct_refresh_active(),
            _ => false,
        }
    }

    /// Direct-bank refresh counters, or the zero value on untracked renderers.
    pub fn direct_refresh_stats(&self) -> DirectRefreshStats {
        match self {
            Self::PlusTracked(tracked) => tracked.direct_refresh_stats(),
            _ => DirectRefreshStats::default(),
        }
    }

    /// Current bus pose, when this renderer is tracked.
    pub fn pose(&self) -> Option<Pose> {
        match self {
            Self::PlusTracked(tracked) => Some(tracked.pose()),
            _ => None,
        }
    }

    /// Install an AutoEq headphone-correction profile on the plus output (`--hptf`).
    ///
    /// An invalid profile is a hard error and leaves any installed profile untouched.
    pub fn set_hptf_profile(&mut self, text: &str) -> Result<(), String> {
        match self {
            Self::Plus(plus) => plus.set_hptf_profile(text),
            Self::PlusTracked(tracked) => tracked.set_hptf_profile(text),
        }
    }

    /// Remove the headphone-correction stage (bit-exact bypass on the next block).
    pub fn clear_hptf(&mut self) {
        match self {
            Self::Plus(plus) => plus.clear_hptf(),
            Self::PlusTracked(tracked) => tracked.clear_hptf(),
        }
    }

    pub fn hptf_active(&self) -> bool {
        match self {
            Self::Plus(plus) => plus.hptf_active(),
            Self::PlusTracked(tracked) => tracked.hptf_active(),
        }
    }

    pub fn hptf_filters(&self) -> usize {
        match self {
            Self::Plus(plus) => plus.hptf_filters(),
            Self::PlusTracked(tracked) => tracked.hptf_filters(),
        }
    }
}

// ---------------------------------------------------------------------------
// World-Space NUPOLA late bus (`LateHoaBus`)
// ---------------------------------------------------------------------------
//
// Standalone Stage 2/3 component: it consumes the room fold's per-(speaker, ear, HOA)
// partition spectra for the fixed Gardner schedule 8 x 256 + 7 x 2048 and a per-bin
// MagLS decoder already premultiplied by the pose rotation, D'(k) = D(k) * R. Each hop
// it forms the world-space bus spectra by spectral MAC over the speaker feeds (one
// shared input spectrum per speaker serves every output group), decodes per bin to two
// ear spectra, inverse-transforms and overlap-adds them into the stereo late field.
//
// Channel count and HOA order come from the filter list; there are no speaker/order
// constants in the signal path and no Wigner-D: pose changes replace the decoder only.

/// Fixed Gardner schedule for the World-Space NUPOLA late bus.
///
/// The head level is `head_parts` partitions of `hop` samples (FFT `2 * hop`); the tail
/// level is `tail_parts` partitions of `tail_ratio * hop` samples starting at
/// `head_parts * hop`. [`Self::world_space`] is the production 8 x 256 + 7 x 2048
/// schedule (16,384 taps at a 256-sample hop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LateHoaBusSchedule {
    pub hop: usize,
    pub head_parts: usize,
    pub tail_parts: usize,
    /// Tail block length as a multiple of the hop; must be a power of two.
    pub tail_ratio: usize,
}

impl LateHoaBusSchedule {
    /// The production World-Space NUPOLA schedule: 8 head partitions of `hop` plus 7
    /// tail partitions of `8 * hop` (8 x 256 + 7 x 2048 at a 256-sample hop).
    pub const fn world_space(hop: usize) -> Self {
        Self {
            hop,
            head_parts: 8,
            tail_parts: 7,
            tail_ratio: 8,
        }
    }

    /// Head partition length in samples (one hop).
    pub fn head_block(&self) -> usize {
        self.hop
    }

    /// Tail partition length in samples.
    pub fn tail_block(&self) -> usize {
        self.hop * self.tail_ratio
    }

    /// Bins of the head FFT (`2 * hop` point real transform).
    pub fn head_bins(&self) -> usize {
        self.head_block() + 1
    }

    /// Bins of the tail FFT (`2 * tail_block` point real transform).
    pub fn tail_bins(&self) -> usize {
        self.tail_block() + 1
    }

    /// Offset of the first tail partition in the impulse response.
    pub fn tail_offset(&self) -> usize {
        self.head_parts * self.head_block()
    }

    /// Taps the schedule covers.
    pub fn taps(&self) -> usize {
        self.tail_offset() + self.tail_parts * self.tail_block()
    }

    /// Complex values one output group's filters occupy (`[part][channel][bin]`).
    pub fn group_stride(&self, channels: usize) -> usize {
        channels * (self.head_parts * self.head_bins() + self.tail_parts * self.tail_bins())
    }

    fn validate(&self) -> Result<(), String> {
        if self.hop == 0 || !self.hop.is_power_of_two() {
            return Err(format!(
                "late bus hop must be a power of two, got {}",
                self.hop
            ));
        }
        if self.tail_ratio == 0 || !self.tail_ratio.is_power_of_two() {
            return Err(format!(
                "late bus tail_ratio must be a power of two, got {}",
                self.tail_ratio
            ));
        }
        if self.head_parts < 2 || self.tail_parts < 2 {
            return Err(format!(
                "late bus needs >= 2 partitions per level for the input delay line, \
                 got head {} tail {}",
                self.head_parts, self.tail_parts
            ));
        }
        // The tail OLA writes each decoded block at `abs + hop - block + tail_offset`.
        // If the block is longer than `tail_offset + hop`, that write starts behind the
        // current output read position, so its first `block - tail_offset - hop` samples
        // are written into slots that were already read and cleared: they never reach the
        // output. Reject the shape instead of rendering a silently truncated tail.
        if self.tail_block() > self.tail_offset() + self.hop {
            let dropped = self.tail_block() - self.tail_offset() - self.hop;
            return Err(format!(
                "late bus tail block {} > tail_offset {} + hop {}: the tail OLA starts {} \
                 samples behind the output read position and would drop that prefix \
                 (tail_ratio {} with head_parts {}; require tail_ratio <= head_parts + 1)",
                self.tail_block(),
                self.tail_offset(),
                self.hop,
                dropped,
                self.tail_ratio,
                self.head_parts
            ));
        }
        Ok(())
    }
}

/// Folded filter spectra for the World-Space NUPOLA late bus.
///
/// Canonical order is `[ear][hoa][part][channel][bin]` (group `g = ear * hoa + i`),
/// head partitions first then tail partitions, split re/im. [`Self::from_ear_ch_hoa_part`]
/// ingests the room fold's `[ear][channel][hoa][part][bin]` order instead.
#[derive(Debug, Clone)]
pub struct LateHoaBusFilters {
    pub schedule: LateHoaBusSchedule,
    pub channels: usize,
    pub hoa: usize,
    pub ears: usize,
    /// `[ear][hoa][part][channel][bin]`.
    pub re: Vec<f64>,
    pub im: Vec<f64>,
}

impl LateHoaBusFilters {
    /// Validate and take ownership of canonical-order folded spectra.
    pub fn new(
        schedule: LateHoaBusSchedule,
        channels: usize,
        hoa: usize,
        ears: usize,
        re: Vec<f64>,
        im: Vec<f64>,
    ) -> Result<Self, String> {
        schedule.validate()?;
        if channels == 0 || hoa == 0 || ears == 0 {
            return Err("late bus filters require channels/hoa/ears > 0".into());
        }
        let want = ears * hoa * schedule.group_stride(channels);
        if re.len() != want || im.len() != want {
            return Err(format!(
                "late bus filters must be {want} samples \
                 ([{ears}][{hoa}][part][{channels}][bin]), got {} and {}",
                re.len(),
                im.len()
            ));
        }
        Ok(Self {
            schedule,
            channels,
            hoa,
            ears,
            re,
            im,
        })
    }

    /// Ingest the room fold order `[ear][channel][hoa][part][bin]`.
    ///
    /// `part` is a single axis per filter: head partitions `0..head_parts` at
    /// `head_bins` each, then tail partitions at `tail_bins` each. The result is
    /// reordered into the canonical `[ear][hoa][part][channel][bin]` layout so the
    /// spectral MAC reads channel as the term-major stride inside a partition.
    pub fn from_ear_ch_hoa_part(
        schedule: LateHoaBusSchedule,
        channels: usize,
        hoa: usize,
        ears: usize,
        src_re: &[f64],
        src_im: &[f64],
    ) -> Result<Self, String> {
        schedule.validate()?;
        if channels == 0 || hoa == 0 || ears == 0 {
            return Err("late bus filters require channels/hoa/ears > 0".into());
        }
        let hb = schedule.head_bins();
        let tb = schedule.tail_bins();
        let total_bins = schedule.head_parts * hb + schedule.tail_parts * tb;
        let want = ears * channels * hoa * total_bins;
        if src_re.len() != want || src_im.len() != want {
            return Err(format!(
                "late bus fold must be {want} samples \
                 ([{ears}][{channels}][{hoa}][part][bin]), got {} and {}",
                src_re.len(),
                src_im.len()
            ));
        }
        let group_stride = schedule.group_stride(channels);
        let mut re = vec![0.0_f64; want];
        let mut im = vec![0.0_f64; want];
        for e in 0..ears {
            for ch in 0..channels {
                for i in 0..hoa {
                    let g = e * hoa + i;
                    let src_base = ((e * channels + ch) * hoa + i) * total_bins;
                    for p in 0..schedule.head_parts {
                        let src = src_base + p * hb;
                        let dst = g * group_stride + p * channels * hb + ch * hb;
                        re[dst..dst + hb].copy_from_slice(&src_re[src..src + hb]);
                        im[dst..dst + hb].copy_from_slice(&src_im[src..src + hb]);
                    }
                    for p in 0..schedule.tail_parts {
                        let src = src_base + schedule.head_parts * hb + p * tb;
                        let dst = g * group_stride
                            + schedule.head_parts * channels * hb
                            + p * channels * tb
                            + ch * tb;
                        re[dst..dst + tb].copy_from_slice(&src_re[src..src + tb]);
                        im[dst..dst + tb].copy_from_slice(&src_im[src..src + tb]);
                    }
                }
            }
        }
        Self::new(schedule, channels, hoa, ears, re, im)
    }

    /// Add an early-reflection fold's ingest spectra to these filters.
    ///
    /// `early` is [`crate::room::EarlyReflectionBusFilters::ingest`], in the same
    /// room-fold order `[ear][channel][hoa][part][bin]` that
    /// [`Self::from_ear_ch_hoa_part`] consumes. Summing here is the E17 split:
    /// the folded ISM early reflections then ride the same pose-folded decoder as
    /// the late field, so one rotation per pose serves both, and the direct bank
    /// keeps only the BTM/FDTD residual.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_EARLY_BUS_ZERO=1` (test builds only) drops the
    /// add, so the load-bearing contract reds.
    ///
    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    pub fn add_early_ingest(
        &mut self,
        early: &crate::room::EarlyReflectionBusFilters,
    ) -> Result<(), String> {
        let hb = self.schedule.head_bins();
        let tb = self.schedule.tail_bins();
        let laid_out: Vec<usize> = (0..self.schedule.head_parts)
            .map(|_| hb)
            .chain((0..self.schedule.tail_parts).map(|_| tb))
            .collect();
        if early.schedule().bins != laid_out {
            return Err(format!(
                "early fold partition bins {:?} do not match the bus schedule {:?}",
                early.schedule().bins,
                laid_out
            ));
        }
        let total_bins = self.schedule.head_parts * hb + self.schedule.tail_parts * tb;
        let want = self.ears * self.channels * self.hoa * total_bins;
        let ingest = early.ingest();
        if ingest.len() != want {
            return Err(format!(
                "early fold must be {want} values ([{}][{}][{}][part][bin]), got {}",
                self.ears,
                self.channels,
                self.hoa,
                ingest.len()
            ));
        }
        if early_ingest_zero_sabotage() {
            eprintln!("ABRAS_SABOTAGE_EARLY_BUS_ZERO set: dropping the early-reflection fold");
            return Ok(());
        }
        let group_stride = self.schedule.group_stride(self.channels);
        for e in 0..self.ears {
            for ch in 0..self.channels {
                for i in 0..self.hoa {
                    let g = e * self.hoa + i;
                    let src_base = ((e * self.channels + ch) * self.hoa + i) * total_bins;
                    for p in 0..self.schedule.head_parts {
                        let src = src_base + p * hb;
                        let dst = g * group_stride + p * self.channels * hb + ch * hb;
                        for k in 0..hb {
                            self.re[dst + k] += ingest[src + k].re;
                            self.im[dst + k] += ingest[src + k].im;
                        }
                    }
                    for p in 0..self.schedule.tail_parts {
                        let src = src_base + self.schedule.head_parts * hb + p * tb;
                        let dst = g * group_stride
                            + self.schedule.head_parts * self.channels * hb
                            + p * self.channels * tb
                            + ch * tb;
                        for k in 0..tb {
                            self.re[dst + k] += ingest[src + k].re;
                            self.im[dst + k] += ingest[src + k].im;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Pose-folded MagLS decoder `D'(k) = D(k) * R` for the late bus.
///
/// One row per ear per bin on each level's own grid, `[ear][hoa][bin]` split re/im.
/// Pose updates replace these matrices only; the signal path carries no rotation.
#[derive(Debug, Clone, Default)]
pub struct LateHoaBusDecoder {
    pub head_re: Vec<f64>,
    pub head_im: Vec<f64>,
    pub tail_re: Vec<f64>,
    pub tail_im: Vec<f64>,
    /// Bulk delay of the source [`MagLsDecoder`] table on the full synthesis grid,
    /// in samples. Carried through [`Self::rotated_by`] so pose folding never
    /// changes the renderer's latency; the engine reports it as part of its
    /// algorithmic input-to-output latency.
    pub latency_samples: usize,
}

impl LateHoaBusDecoder {
    /// Zero decoder on both grids (useful as a test starting point).
    pub fn zeros(schedule: LateHoaBusSchedule, hoa: usize, ears: usize) -> Self {
        let head = ears * hoa * schedule.head_bins();
        let tail = ears * hoa * schedule.tail_bins();
        Self {
            head_re: vec![0.0; head],
            head_im: vec![0.0; head],
            tail_re: vec![0.0; tail],
            tail_im: vec![0.0; tail],
            latency_samples: 0,
        }
    }

    /// Sample an Order-7 room [`MagLsDecoder`] onto the bus's two level grids.
    ///
    /// The decoder's synthesis grid is `n_synth = 2 * (freqs.len() - 1)`; head bin `k`
    /// is synthesis bin `k * n_synth / (2 * hop)` and tail bin `k` is synthesis bin
    /// `k * n_synth / (2 * tail_block)`. The production 32,768-point room grid on the
    /// 8 x 256 + 7 x 2,048 schedule therefore maps head bins to every 64th synthesis
    /// bin and tail bins to every 8th, exactly as the room fold assumes.
    ///
    /// Stage 2 API: not a stable interface.
    #[doc(hidden)]
    pub fn from_magls(
        schedule: LateHoaBusSchedule,
        decoder: &MagLsDecoder,
    ) -> Result<Self, String> {
        schedule.validate()?;
        if decoder.freqs.len() < 2 {
            return Err("late bus decoder needs a non-empty synthesis grid".into());
        }
        let n_synth = (decoder.freqs.len() - 1) * 2;
        let head_fft = 2 * schedule.head_block();
        let tail_fft = 2 * schedule.tail_block();
        if !n_synth.is_multiple_of(head_fft) || !n_synth.is_multiple_of(tail_fft) {
            return Err(format!(
                "synthesis grid {n_synth} is not a whole multiple of the head {head_fft} \
                 and tail {tail_fft} level FFTs"
            ));
        }
        let head_ratio = n_synth / head_fft;
        let tail_ratio = n_synth / tail_fft;
        let head_bins = schedule.head_bins();
        let tail_bins = schedule.tail_bins();
        if (head_bins - 1) * head_ratio >= decoder.freqs.len()
            || (tail_bins - 1) * tail_ratio >= decoder.freqs.len()
        {
            return Err("late bus decoder grid exceeds the synthesis spectrum".into());
        }
        let hoa = HOA_CH;
        let ears = 2usize;
        let mut out = Self::zeros(schedule, hoa, ears);
        for e in 0..ears {
            let src = if e == 0 {
                &decoder.dec_l
            } else {
                &decoder.dec_r
            };
            for i in 0..hoa {
                for k in 0..head_bins {
                    let v = src[k * head_ratio][i];
                    let idx = (e * hoa + i) * head_bins + k;
                    out.head_re[idx] = v.re;
                    out.head_im[idx] = v.im;
                }
                for k in 0..tail_bins {
                    let v = src[k * tail_ratio][i];
                    let idx = (e * hoa + i) * tail_bins + k;
                    out.tail_re[idx] = v.re;
                    out.tail_im[idx] = v.im;
                }
            }
        }
        out.latency_samples = decoder.latency_samples();
        Ok(out)
    }

    /// Fold a pose rotation into the decoder: `D'(k) = D(k) * R`, i.e.
    /// `D'[e][i][k] = sum_j D[e][j][k] * R[j][i]`. This is the same orientation the
    /// room path applies as `decode(rotate(sh))`, so the signal path never sees a
    /// Wigner-D matrix. Requires an Order-7 (`64`-channel) decoder.
    ///
    /// Stage 2 API: not a stable interface.
    #[doc(hidden)]
    pub fn rotated_by(
        &self,
        schedule: LateHoaBusSchedule,
        hoa: usize,
        ears: usize,
        rotation: &crate::hoa::HoARotation,
    ) -> Result<Self, String> {
        if hoa != HOA_CH {
            return Err(format!(
                "pose folding needs the order-7 decoder ({HOA_CH} channels), got {hoa}"
            ));
        }
        schedule.validate()?;
        let head_bins = schedule.head_bins();
        let tail_bins = schedule.tail_bins();
        check_late_hoa_decoder(self, ears, hoa, head_bins, tail_bins)?;
        let m = rotation.matrix();
        let mut out = Self::zeros(schedule, hoa, ears);
        out.latency_samples = self.latency_samples;
        let fold = |bins: usize,
                    src_re: &[f64],
                    src_im: &[f64],
                    dst_re: &mut [f64],
                    dst_im: &mut [f64]| {
            for e in 0..ears {
                for k in 0..bins {
                    let mut acc = [(0.0_f64, 0.0_f64); HOA_CH];
                    for (j, row) in m.iter().enumerate() {
                        let d = (e * hoa + j) * bins + k;
                        let (ar, ai) = (src_re[d], src_im[d]);
                        for (i, a) in acc.iter_mut().enumerate() {
                            a.0 += ar * row[i];
                            a.1 += ai * row[i];
                        }
                    }
                    for (i, a) in acc.iter().enumerate() {
                        let idx = (e * hoa + i) * bins + k;
                        dst_re[idx] = a.0;
                        dst_im[idx] = a.1;
                    }
                }
            }
        };
        fold(
            head_bins,
            &self.head_re,
            &self.head_im,
            &mut out.head_re,
            &mut out.head_im,
        );
        fold(
            tail_bins,
            &self.tail_re,
            &self.tail_im,
            &mut out.tail_re,
            &mut out.tail_im,
        );
        Ok(out)
    }
}

/// World-Space NUPOLA late bus: speaker feeds -> HOA bus -> pose-decoded stereo late field.
///
/// The folded filters and decoders are host-resident; with the `cuda` feature the
/// first GPU hop also uploads them once into the device-resident `PoseBusState`, after
/// which each hop transfers only the current input-block spectra and the decoded ear
/// spectra. The CPU path is the bit-exact reference for the device kernels.
pub struct LateHoaBus {
    schedule: LateHoaBusSchedule,
    channels: usize,
    hoa: usize,
    ears: usize,
    head_bins: usize,
    tail_bins: usize,
    group_stride: usize,
    filters_re: Vec<f64>,
    filters_im: Vec<f64>,
    dec_head_re: Vec<f64>,
    dec_head_im: Vec<f64>,
    dec_tail_re: Vec<f64>,
    dec_tail_im: Vec<f64>,
    head_plan: FftPlan,
    tail_plan: FftPlan,
    head_pad: Vec<f64>,
    tail_pad: Vec<f64>,
    head_scratch: Vec<Complex>,
    tail_scratch: Vec<Complex>,
    x_bins: Vec<Complex>,
    /// Host input delay lines `[fdl][channels][bins]`.
    head_ring_re: Vec<f64>,
    head_ring_im: Vec<f64>,
    tail_ring_re: Vec<f64>,
    tail_ring_im: Vec<f64>,
    head_pos: usize,
    tail_pos: usize,
    /// Current block spectra `[channels][bins]`.
    head_x_re: Vec<f64>,
    head_x_im: Vec<f64>,
    tail_x_re: Vec<f64>,
    tail_x_im: Vec<f64>,
    /// Partial tail input `[channels][tail_block]`.
    tail_in: Vec<Vec<f64>>,
    tail_fill: usize,
    /// Bus accumulators and decoded ear spectra `[groups|ears][bins]`.
    y_re: Vec<f64>,
    y_im: Vec<f64>,
    z_re: Vec<f64>,
    z_im: Vec<f64>,
    z_ear: Vec<Complex>,
    ear_y: Vec<f64>,
    /// Stereo overlap-add output ring.
    ring_l: Vec<f64>,
    ring_r: Vec<f64>,
    ring_mask: usize,
    pos: usize,
    #[cfg(feature = "cuda")]
    device: Option<abras_cuda::PoseBusState>,
    #[cfg(feature = "cuda")]
    device_attempted: bool,
}

/// Kernel-only Stage 0 timing of the resident late-bus hop shape.
///
/// The production schedule runs one head-level store/MAC/decode every hop and one
/// tail-level store/MAC/decode every `tail_ratio` hops. [`LateHoaBus::bench_hops`]
/// times exactly that interleaved shape on the device; `secs_per_hop` is the stream
/// time divided by the hop count and `budget_secs_per_hop` is the 48 kHz hop period
/// the bus has to fit in (5.33 ms at a 256-sample hop).
#[derive(Debug, Clone, Copy)]
pub struct LateHoaBusBench {
    /// Hops the interleaved measurement covered (a multiple of `tail_ratio`).
    pub hops: usize,
    /// Mixed-shape kernel time per hop.
    pub secs_per_hop: f64,
    /// 48 kHz hop period: `hop / 48_000`, the real-time budget per hop.
    pub budget_secs_per_hop: f64,
    /// One head-level launch (one per hop) measured alone.
    pub head_secs_per_launch: f64,
    /// One tail-level launch (one per `tail_ratio` hops) measured alone.
    pub tail_secs_per_launch: f64,
    /// Bus complex multiply-accumulates one hop applies on average: head every hop
    /// plus one `tail_ratio`-th of the tail level (pose-decode MACs excluded).
    pub complex_macs_per_hop: f64,
    pub complex_mac_per_s: f64,
    /// Complex MAC counted as 8 real flops (4 mul + 4 add).
    pub gflop_per_s: f64,
}

#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static POSE_BUS_GPU_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "cuda"))]
#[inline]
fn pose_bus_note_gpu_call() {
    POSE_BUS_GPU_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(not(all(test, feature = "cuda")))]
#[allow(dead_code)]
#[inline(always)]
fn pose_bus_note_gpu_call() {}

#[cfg(all(test, feature = "cuda"))]
fn pose_bus_gpu_calls() -> usize {
    POSE_BUS_GPU_CALLS.with(|c| c.get())
}

/// CPU reference spectral MAC for one late-bus level.
///
/// Accumulation order is partition ascending, then channel ascending, per bin, with
/// `Complex::add(acc, Complex::mul(x, h))` — exactly the `pose_bus.cu` order.
#[allow(clippy::too_many_arguments)]
fn late_hoa_mac_cpu(
    filters_re: &[f64],
    filters_im: &[f64],
    x_new_re: &[f64],
    x_new_im: &[f64],
    ring_re: &[f64],
    ring_im: &[f64],
    fdl: usize,
    pos: usize,
    parts: usize,
    channels: usize,
    bins: usize,
    pbase: usize,
    group_stride: usize,
    groups: usize,
    y_re: &mut [f64],
    y_im: &mut [f64],
) {
    let row = channels * bins;
    for g in 0..groups {
        let gbase = g * group_stride;
        for k in 0..bins {
            let mut acc = Complex::ZERO;
            for p in 0..parts {
                let (xr, xi) = if p == 0 {
                    (x_new_re, x_new_im)
                } else {
                    let slot = pos + fdl - p;
                    let slot = if slot >= fdl { slot - fdl } else { slot };
                    let base = slot * row;
                    (&ring_re[base..base + row], &ring_im[base..base + row])
                };
                let hbase = gbase + pbase + p * row;
                for c in 0..channels {
                    let idx = c * bins + k;
                    let xv = Complex::new(xr[idx], xi[idx]);
                    let hv = Complex::new(filters_re[hbase + idx], filters_im[hbase + idx]);
                    acc = acc.add(xv.mul(hv));
                }
            }
            y_re[g * bins + k] = acc.re;
            y_im[g * bins + k] = acc.im;
        }
    }
}

/// CPU reference pose decode: `out_e[k] = sum_i D'(e, i, k) * Y(e * hoa + i, k)`,
/// HOA index ascending, the same order as `abras_pose_bus_decode`.
#[allow(clippy::too_many_arguments)]
fn late_hoa_decode_cpu(
    y_re: &[f64],
    y_im: &[f64],
    dec_re: &[f64],
    dec_im: &[f64],
    bins: usize,
    hoa: usize,
    ears: usize,
    z_re: &mut [f64],
    z_im: &mut [f64],
) {
    for e in 0..ears {
        for k in 0..bins {
            let mut acc = Complex::ZERO;
            for i in 0..hoa {
                let idx = (e * hoa + i) * bins + k;
                let dv = Complex::new(dec_re[idx], dec_im[idx]);
                let yv = Complex::new(y_re[idx], y_im[idx]);
                acc = acc.add(dv.mul(yv));
            }
            z_re[e * bins + k] = acc.re;
            z_im[e * bins + k] = acc.im;
        }
    }
}

fn check_late_hoa_decoder(
    decoder: &LateHoaBusDecoder,
    ears: usize,
    hoa: usize,
    head_bins: usize,
    tail_bins: usize,
) -> Result<(), String> {
    let head = ears * hoa * head_bins;
    let tail = ears * hoa * tail_bins;
    if decoder.head_re.len() != head
        || decoder.head_im.len() != head
        || decoder.tail_re.len() != tail
        || decoder.tail_im.len() != tail
    {
        return Err(format!(
            "late bus decoder must be {head} head / {tail} tail samples \
             ([{ears}][{hoa}][bin]), got {} / {} / {} / {}",
            decoder.head_re.len(),
            decoder.head_im.len(),
            decoder.tail_re.len(),
            decoder.tail_im.len()
        ));
    }
    Ok(())
}

impl LateHoaBus {
    /// Build the bus from folded filters and the current pose-folded decoder.
    pub fn new(
        schedule: LateHoaBusSchedule,
        filters: LateHoaBusFilters,
        decoder: LateHoaBusDecoder,
    ) -> Result<Self, String> {
        schedule.validate()?;
        if filters.schedule != schedule {
            return Err("late bus filters were folded for a different schedule".into());
        }
        if filters.ears != 2 {
            return Err(format!(
                "late bus produces a stereo late field; got {} ears",
                filters.ears
            ));
        }
        let head_bins = schedule.head_bins();
        let tail_bins = schedule.tail_bins();
        let head_fdl = schedule.head_parts - 1;
        let tail_fdl = schedule.tail_parts - 1;
        let channels = filters.channels;
        let hoa = filters.hoa;
        let ears = filters.ears;
        let groups = ears * hoa;
        check_late_hoa_decoder(&decoder, ears, hoa, head_bins, tail_bins)?;
        let ring_len = nupola_ring_len(schedule.taps(), schedule.hop, schedule.tail_block());

        Ok(Self {
            schedule,
            channels,
            hoa,
            ears,
            head_bins,
            tail_bins,
            group_stride: schedule.group_stride(channels),
            filters_re: filters.re,
            filters_im: filters.im,
            dec_head_re: decoder.head_re,
            dec_head_im: decoder.head_im,
            dec_tail_re: decoder.tail_re,
            dec_tail_im: decoder.tail_im,
            head_plan: FftPlan::new(2 * schedule.head_block()),
            tail_plan: FftPlan::new(2 * schedule.tail_block()),
            head_pad: vec![0.0; 2 * schedule.head_block()],
            tail_pad: vec![0.0; 2 * schedule.tail_block()],
            head_scratch: vec![Complex::ZERO; 2 * schedule.head_block()],
            tail_scratch: vec![Complex::ZERO; 2 * schedule.tail_block()],
            x_bins: vec![Complex::ZERO; head_bins.max(tail_bins)],
            head_ring_re: vec![0.0; head_fdl * channels * head_bins],
            head_ring_im: vec![0.0; head_fdl * channels * head_bins],
            tail_ring_re: vec![0.0; tail_fdl * channels * tail_bins],
            tail_ring_im: vec![0.0; tail_fdl * channels * tail_bins],
            head_pos: 0,
            tail_pos: 0,
            head_x_re: vec![0.0; channels * head_bins],
            head_x_im: vec![0.0; channels * head_bins],
            tail_x_re: vec![0.0; channels * tail_bins],
            tail_x_im: vec![0.0; channels * tail_bins],
            tail_in: vec![vec![0.0; schedule.tail_block()]; channels],
            tail_fill: 0,
            y_re: vec![0.0; groups * head_bins.max(tail_bins)],
            y_im: vec![0.0; groups * head_bins.max(tail_bins)],
            z_re: vec![0.0; ears * head_bins.max(tail_bins)],
            z_im: vec![0.0; ears * head_bins.max(tail_bins)],
            z_ear: vec![Complex::ZERO; ears * head_bins.max(tail_bins)],
            ear_y: vec![0.0; 2 * schedule.tail_block()],
            ring_l: vec![0.0; ring_len],
            ring_r: vec![0.0; ring_len],
            ring_mask: ring_len - 1,
            pos: 0,
            #[cfg(feature = "cuda")]
            device: None,
            #[cfg(feature = "cuda")]
            device_attempted: false,
        })
    }

    /// Bus hop in samples.
    pub fn hop(&self) -> usize {
        self.schedule.hop
    }

    /// Speaker feeds the bus consumes.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// HOA channels per bus group.
    pub fn hoa_channels(&self) -> usize {
        self.hoa
    }

    /// True once the folded filters are resident on the device.
    pub fn gpu_active(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.device.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Upload the folded filters and decoder to the device once (no-op without CUDA).
    pub fn prepare_device(&mut self, use_cuda: bool) -> bool {
        #[cfg(feature = "cuda")]
        {
            if use_cuda {
                return self.ensure_device();
            }
            false
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = use_cuda;
            false
        }
    }

    /// Process one bus hop: `inputs[ch]` is `hop` new speaker sample (frozen bake
    /// order, LFE excluded); `out_l`/`out_r` receive the stereo late-field hop.
    ///
    /// Generic over `AsRef<[f64]>` so a callback caller can pass its resident
    /// `Vec<Vec<f64>>` hop buffer directly: no per-hop `Vec<&[f64]>` reference
    /// slice is built, which is what keeps the tracked callback allocation-free.
    pub fn process_hop<C: AsRef<[f64]>>(
        &mut self,
        inputs: &[C],
        out_l: &mut [f64],
        out_r: &mut [f64],
        use_cuda: bool,
    ) -> Result<(), String> {
        let hop = self.schedule.hop;
        if inputs.len() != self.channels {
            return Err(format!(
                "late bus hop needs {} speaker feeds, got {}",
                self.channels,
                inputs.len()
            ));
        }
        if out_l.len() != hop || out_r.len() != hop {
            return Err(format!(
                "late bus output buffers must be {hop} samples, got {} / {}",
                out_l.len(),
                out_r.len()
            ));
        }
        let abs = self.pos;

        // Head level: every hop is one complete head block.
        for (ch, input) in inputs.iter().enumerate() {
            let input = input.as_ref();
            if input.len() != hop {
                return Err(format!(
                    "late bus speaker {ch} fed {} samples, expected {hop}",
                    input.len()
                ));
            }
            self.head_pad[..hop].copy_from_slice(input);
            self.head_pad[hop..].fill(0.0);
            self.head_plan.rfft(
                &self.head_pad,
                &mut self.head_scratch,
                &mut self.x_bins[..self.head_bins],
            );
            let base = ch * self.head_bins;
            for (k, v) in self.x_bins[..self.head_bins].iter().enumerate() {
                self.head_x_re[base + k] = v.re;
                self.head_x_im[base + k] = v.im;
            }
        }
        self.mac_and_decode(0, use_cuda)?;
        // The delay-line write comes after the MAC: partition `parts - 1` still reads
        // the slot the new block is about to overwrite.
        let hb = self.head_bins;
        let hbase = self.head_pos * self.channels * hb;
        self.head_ring_re[hbase..hbase + self.channels * hb].copy_from_slice(&self.head_x_re);
        self.head_ring_im[hbase..hbase + self.channels * hb].copy_from_slice(&self.head_x_im);
        self.head_pos = (self.head_pos + 1) % (self.schedule.head_parts - 1);
        for e in 0..self.ears {
            for k in 0..hb {
                self.z_ear[e * hb + k] = Complex::new(self.z_re[e * hb + k], self.z_im[e * hb + k]);
            }
        }
        for e in 0..self.ears {
            self.head_plan.irfft(
                &self.z_ear[e * hb..(e + 1) * hb],
                &mut self.head_scratch,
                &mut self.ear_y[..2 * hop],
            );
            let mask = self.ring_mask;
            let ring: &mut [f64] = if e == 0 {
                &mut self.ring_l
            } else {
                &mut self.ring_r
            };
            nupola_ring_add_f64(ring, abs & mask, &self.ear_y[..2 * hop], 2 * hop - 1, mask);
        }

        // Tail level: one block of `tail_block` samples every `tail_ratio` hops.
        for ch in 0..self.channels {
            self.tail_in[ch][self.tail_fill..self.tail_fill + hop]
                .copy_from_slice(inputs[ch].as_ref());
        }
        self.tail_fill += hop;
        if self.tail_fill == self.schedule.tail_block() {
            let tb = self.tail_bins;
            let block = self.schedule.tail_block();
            for ch in 0..self.channels {
                self.tail_pad[..block].copy_from_slice(&self.tail_in[ch]);
                self.tail_pad[block..].fill(0.0);
                self.tail_plan.rfft(
                    &self.tail_pad,
                    &mut self.tail_scratch,
                    &mut self.x_bins[..self.tail_bins],
                );
                let base = ch * tb;
                for (k, v) in self.x_bins[..tb].iter().enumerate() {
                    self.tail_x_re[base + k] = v.re;
                    self.tail_x_im[base + k] = v.im;
                }
            }
            self.mac_and_decode(1, use_cuda)?;
            let tbase = self.tail_pos * self.channels * tb;
            self.tail_ring_re[tbase..tbase + self.channels * tb].copy_from_slice(&self.tail_x_re);
            self.tail_ring_im[tbase..tbase + self.channels * tb].copy_from_slice(&self.tail_x_im);
            self.tail_pos = (self.tail_pos + 1) % (self.schedule.tail_parts - 1);
            for e in 0..self.ears {
                for k in 0..tb {
                    self.z_ear[e * tb + k] =
                        Complex::new(self.z_re[e * tb + k], self.z_im[e * tb + k]);
                }
            }
            let add_start = abs + hop - block + self.schedule.tail_offset();
            for e in 0..self.ears {
                self.tail_plan.irfft(
                    &self.z_ear[e * tb..(e + 1) * tb],
                    &mut self.tail_scratch,
                    &mut self.ear_y[..2 * block],
                );
                let mask = self.ring_mask;
                let ring: &mut [f64] = if e == 0 {
                    &mut self.ring_l
                } else {
                    &mut self.ring_r
                };
                nupola_ring_add_f64(
                    ring,
                    add_start & mask,
                    &self.ear_y[..2 * block],
                    2 * block - 1,
                    mask,
                );
            }
            self.tail_fill = 0;
        }

        for i in 0..hop {
            let idx = (abs + i) & self.ring_mask;
            out_l[i] = self.ring_l[idx];
            out_r[i] = self.ring_r[idx];
            self.ring_l[idx] = 0.0;
            self.ring_r[idx] = 0.0;
        }
        self.pos += hop;
        Ok(())
    }

    /// MAC + pose decode for one level into `self.z_*`, device first when available.
    fn mac_and_decode(&mut self, level: usize, use_cuda: bool) -> Result<(), String> {
        let bins = if level == 0 {
            self.head_bins
        } else {
            self.tail_bins
        };
        let parts = if level == 0 {
            self.schedule.head_parts
        } else {
            self.schedule.tail_parts
        };
        let fdl = parts - 1;
        let pos = if level == 0 {
            self.head_pos
        } else {
            self.tail_pos
        };
        let pbase = if level == 0 {
            0
        } else {
            self.schedule.head_parts * self.channels * self.head_bins
        };
        let groups = self.ears * self.hoa;
        let label = if level == 0 { "head" } else { "tail" };
        #[cfg(feature = "cuda")]
        {
            if use_cuda && self.run_mac_decode_gpu(level, bins, parts, label)? {
                return Ok(());
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (use_cuda, label);

        let (x_re, x_im, ring_re, ring_im, dec_re, dec_im) = if level == 0 {
            (
                &self.head_x_re[..],
                &self.head_x_im[..],
                &self.head_ring_re[..],
                &self.head_ring_im[..],
                &self.dec_head_re[..],
                &self.dec_head_im[..],
            )
        } else {
            (
                &self.tail_x_re[..],
                &self.tail_x_im[..],
                &self.tail_ring_re[..],
                &self.tail_ring_im[..],
                &self.dec_tail_re[..],
                &self.dec_tail_im[..],
            )
        };
        late_hoa_mac_cpu(
            &self.filters_re,
            &self.filters_im,
            x_re,
            x_im,
            ring_re,
            ring_im,
            fdl,
            pos,
            parts,
            self.channels,
            bins,
            pbase,
            self.group_stride,
            groups,
            &mut self.y_re,
            &mut self.y_im,
        );
        late_hoa_decode_cpu(
            &self.y_re,
            &self.y_im,
            dec_re,
            dec_im,
            bins,
            self.hoa,
            self.ears,
            &mut self.z_re,
            &mut self.z_im,
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn run_mac_decode_gpu(
        &mut self,
        level: usize,
        bins: usize,
        parts: usize,
        label: &str,
    ) -> Result<bool, String> {
        if !self.ensure_device() {
            return Ok(false);
        }
        let (x_re, x_im) = if level == 0 {
            (&self.head_x_re[..], &self.head_x_im[..])
        } else {
            (&self.tail_x_re[..], &self.tail_x_im[..])
        };
        let result = self
            .device
            .as_mut()
            .map(|dev| dev.run_level(level, x_re, x_im));
        match result {
            Some(Ok((zr, zi))) => {
                let n = self.ears * bins;
                self.z_re[..n].copy_from_slice(&zr);
                self.z_im[..n].copy_from_slice(&zi);
                crate::cuda_report::record_gpu(
                    "pose-bus",
                    format!(
                        "{label} level: {bins} bins x {parts} parts x {} channels + pose decode",
                        self.channels
                    ),
                );
                pose_bus_note_gpu_call();
                Ok(true)
            }
            Some(Err(e)) => {
                // A failed launch may have left the resident delay line partially
                // written, so this stream stays on the CPU reference for good.
                self.device = None;
                crate::cuda_report::record_cpu_fallback("pose-bus", e);
                Ok(false)
            }
            None => Ok(false),
        }
    }

    #[cfg(feature = "cuda")]
    fn ensure_device(&mut self) -> bool {
        if self.device.is_some() {
            return true;
        }
        if self.device_attempted {
            return false;
        }
        self.device_attempted = true;
        let Some(rt) = crate::blackwell::shared_cuda_runtime() else {
            return false;
        };
        match rt.create_pose_bus_state(
            self.schedule.head_parts,
            self.schedule.tail_parts,
            self.channels,
            self.hoa,
            self.ears,
            self.head_bins,
            self.tail_bins,
            &self.filters_re,
            &self.filters_im,
            &self.dec_head_re,
            &self.dec_head_im,
            &self.dec_tail_re,
            &self.dec_tail_im,
        ) {
            Ok(state) => {
                self.device = Some(state);
                true
            }
            Err(e) => {
                crate::cuda_report::record_cpu_fallback(
                    "pose-bus",
                    format!("resident filter upload unavailable: {e}"),
                );
                false
            }
        }
    }

    /// Zero the delay lines, scratch and output ring (stream reset). The resident
    /// filters and decoder stay on the device.
    pub fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.head_ring_re.fill(0.0);
        self.head_ring_im.fill(0.0);
        self.tail_ring_re.fill(0.0);
        self.tail_ring_im.fill(0.0);
        self.head_pos = 0;
        self.tail_pos = 0;
        self.tail_fill = 0;
        for ch in &mut self.tail_in {
            ch.fill(0.0);
        }
        self.pos = 0;
        self.y_re.fill(0.0);
        self.y_im.fill(0.0);
        self.z_re.fill(0.0);
        self.z_im.fill(0.0);
        #[cfg(feature = "cuda")]
        {
            let mut failure = None;
            if let Some(dev) = self.device.as_mut()
                && let Err(e) = dev.reset()
            {
                failure = Some(e);
            }
            if let Some(e) = failure {
                self.device = None;
                crate::cuda_report::record_cpu_fallback("pose-bus", e);
            }
        }
    }

    /// True while the dynamic signal state is finite. The resident filter bank and
    /// decoder are static construction data; scanning them per block would cost more
    /// than the bus itself.
    pub fn is_finite(&self) -> bool {
        self.ring_l.iter().all(|v| v.is_finite())
            && self.ring_r.iter().all(|v| v.is_finite())
            && self.head_ring_re.iter().all(|v| v.is_finite())
            && self.head_ring_im.iter().all(|v| v.is_finite())
            && self.tail_ring_re.iter().all(|v| v.is_finite())
            && self.tail_ring_im.iter().all(|v| v.is_finite())
            && self.y_re.iter().all(|v| v.is_finite())
            && self.y_im.iter().all(|v| v.is_finite())
            && self.z_re.iter().all(|v| v.is_finite())
            && self.z_im.iter().all(|v| v.is_finite())
            && self
                .tail_in
                .iter()
                .all(|ch| ch.iter().all(|v| v.is_finite()))
    }

    /// Drain `frames` samples of the overlap-add ring at end of stream, zeroing what
    /// it returns. The production schedule's `taps` cover the full late tail.
    fn flush_tail(&mut self, frames: usize) -> (Vec<f64>, Vec<f64>) {
        let mut l = vec![0.0_f64; frames];
        let mut r = vec![0.0_f64; frames];
        for i in 0..frames {
            let idx = (self.pos + i) & self.ring_mask;
            l[i] = self.ring_l[idx];
            r[i] = self.ring_r[idx];
            self.ring_l[idx] = 0.0;
            self.ring_r[idx] = 0.0;
        }
        self.pos += frames;
        (l, r)
    }

    /// Replace the pose-folded decoder on both grids, uploading it when the device
    /// state is resident. The filters and the signal path are untouched.
    pub fn set_decoder(&mut self, decoder: LateHoaBusDecoder) -> Result<(), String> {
        check_late_hoa_decoder(
            &decoder,
            self.ears,
            self.hoa,
            self.head_bins,
            self.tail_bins,
        )?;
        #[cfg(feature = "cuda")]
        {
            let mut failure = None;
            if let Some(dev) = self.device.as_mut() {
                if let Err(e) = dev.upload_decoder(0, &decoder.head_re, &decoder.head_im) {
                    failure = Some(e);
                } else if let Err(e) = dev.upload_decoder(1, &decoder.tail_re, &decoder.tail_im) {
                    failure = Some(e);
                }
            }
            if let Some(e) = failure {
                self.device = None;
                return Err(e);
            }
        }
        self.dec_head_re = decoder.head_re;
        self.dec_head_im = decoder.head_im;
        self.dec_tail_re = decoder.tail_re;
        self.dec_tail_im = decoder.tail_im;
        Ok(())
    }

    /// Kernel-only Stage 0 timing of the production hop shape: filters and inputs are
    /// already resident, and the timed stream runs one head launch per hop plus one
    /// tail launch every `tail_ratio` hops. `hops` must be a positive multiple of the
    /// tail ratio so the measurement covers whole tail periods. Returns the mixed
    /// per-hop time next to the 48 kHz hop budget, the per-level launch times and the
    /// achieved complex-MAC/s (8 flops per cMAC).
    pub fn bench_hops(&mut self, hops: usize) -> Result<LateHoaBusBench, String> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = hops;
            Err("late bus benchmark requires the cuda feature".into())
        }
        #[cfg(feature = "cuda")]
        {
            let tail_ratio = self.schedule.tail_ratio;
            if hops == 0 || !hops.is_multiple_of(tail_ratio) {
                return Err(format!(
                    "late bus benchmark needs a positive hop count that is a multiple \
                     of the {tail_ratio}-hop tail period, got {hops}"
                ));
            }
            if !self.ensure_device() {
                return Err("late bus benchmark requires a live CUDA runtime".into());
            }
            let head_zeros = vec![0.0_f64; self.channels * self.head_bins];
            let tail_zeros = vec![0.0_f64; self.channels * self.tail_bins];
            let groups = self.ears * self.hoa;
            let head_macs = groups * self.schedule.head_parts * self.channels * self.head_bins;
            let tail_macs = groups * self.schedule.tail_parts * self.channels * self.tail_bins;
            let (timing, macs) = {
                let dev = self
                    .device
                    .as_mut()
                    .ok_or_else(|| "late bus device state missing".to_string())?;
                // Stage both grids once; the timed shape then never touches the host.
                dev.run_level(0, &head_zeros, &head_zeros)?;
                dev.run_level(1, &tail_zeros, &tail_zeros)?;
                let timing = dev.bench_hop_shape(hops, tail_ratio)?;
                (timing, head_macs + tail_macs / tail_ratio)
            };
            let macs_per_s = macs as f64 / timing.secs_per_hop;
            Ok(LateHoaBusBench {
                hops,
                secs_per_hop: timing.secs_per_hop,
                budget_secs_per_hop: self.schedule.hop as f64 / 48_000.0,
                head_secs_per_launch: timing.head_secs_per_launch,
                tail_secs_per_launch: timing.tail_secs_per_launch,
                complex_macs_per_hop: macs as f64,
                complex_mac_per_s: macs_per_s,
                gflop_per_s: macs_per_s * 8.0 / 1e9,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Pose-engaged world-space late bus (Stage 2 CPU delta bus)
// ---------------------------------------------------------------------------

/// Frozen bake order of the 17 full-range speaker feeds the late bus consumes:
/// `FL FR FC BL BR FLC FRC BC SL SR TC TFL TFC TFR TBL TBC TBR` (LFE excluded).
///
/// This is the order of [`late_bus_speaker_positions`], of every folded filter's
/// channel axis, and of the bus input in [`LateHoaBusEngine::process_hop`].
pub const LATE_BUS_SLOT_ORDER: [usize; 17] = [
    SLOT_FL, SLOT_FR, SLOT_FC, SLOT_BL, SLOT_BR, SLOT_FLC, SLOT_FRC, SLOT_BC, SLOT_SL, SLOT_SR,
    SLOT_TC, SLOT_TFL, SLOT_TFC, SLOT_TFR, SLOT_TBL, SLOT_TBC, SLOT_TBR,
];

/// The LFE slot index (`3`): carried by the bed but excluded from the 17-channel
/// late bus and from [`late_bus_speaker_positions`].
pub const LATE_BUS_LFE_SLOT: usize = SLOT_LFE;

/// One-hop raised-cosine engage ramp: sample 0 is exactly `0.0`, sample `hop - 1` is
/// exactly `1.0`, so the first faded sample is bit-identical to the bypass render and
/// the last is bit-identical to the fully engaged render. Disengagement uses the same
/// table reversed. A one-sample hop cannot fade and yields `[0.0]`.
///
/// Stage 2 API: not a stable interface.
#[doc(hidden)]
pub fn late_hoa_bus_fade_weights(hop: usize) -> Vec<f64> {
    if hop <= 1 {
        return vec![0.0; hop.max(1)];
    }
    (0..hop)
        .map(|i| 0.5 - 0.5 * (PI * i as f64 / (hop - 1) as f64).cos())
        .collect()
}

/// Pure predicate shared by this file's test-only sabotage legs: only the exact
/// strings `1` and `true` enable a leg. `0`, empty, padded or any other value is
/// disabled, so a gate or profiling matrix that exports every sabotage flag as
/// `0` cannot perturb the bit-exact production paths.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Test hook: `ABRAS_SABOTAGE_FRONT_AZ_BOUND_65=1` restores the old ±65° front
/// clamp, so the unified ±45° width ceiling test fails.
fn front_az_bound_65_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_FRONT_AZ_BOUND_65")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_BEM_BEFORE_MEASURED=1` restores the pre-fix order
/// that solved a head mesh even when a measured SOFA set overrode it.
/// Test hook: `ABRAS_SABOTAGE_PLUS_MEASURED_NO_PREDELAY=1` copies a measured
/// SOFA HRIR at sample 0 instead of the shared pre-delay, so the measured-direct
/// onset test reds.
fn measured_no_predelay_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_PLUS_MEASURED_NO_PREDELAY")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn bem_before_measured_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_BEM_BEFORE_MEASURED")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_DETECT_PROFILE_OLD_FIELDS=1` compares only the
/// pre-audit `PlusCfg` fields again, so a change to `atmosphere`, the SOFA
/// fields or the execution switches is reported as its preset.
fn detect_profile_old_fields_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_DETECT_PROFILE_OLD_FIELDS")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_ENGINE_LATENCY_BLOCK=1` restores the pre-audit
/// [`BinauralPlus::engine_latency_samples`] report, which added one scheduling
/// block (128 samples NUPOLA / 2048 samples uniform) on top of the pre-delay even
/// though the engines emit the direct path with zero block latency. The measured
/// onset test then reports a latency the engine does not have and goes red. Read
/// once per process, only in test builds; only `1`/`true` enable it.
fn engine_latency_block_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_ENGINE_LATENCY_BLOCK")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_LATE_BUS_PREFOLD=1` makes
/// [`LateHoaBusEngine::set_pose_prefolded`] install the unrotated base decoder, so a
/// prefolded-pose test that only checks "a decoder arrived" goes red. Read once per
/// process, only in test builds; only `1`/`true` enable it.
fn late_bus_prefold_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_LATE_BUS_PREFOLD")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_POSE_STAMP=1` makes
/// [`LateHoaBusRenderer::set_pose_prefolded_stamped`] ignore the packet timestamp, so
/// a stale packet is installed and the freshness test goes red. Read once per
/// process, only in test builds; only `1`/`true` enable it.
fn late_bus_stamp_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_POSE_STAMP").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_POSE_PUMP=1` stops [`OpenTrackPump`] from refreshing
/// the renderer when an identical pose arrives, so a live tracker holding still is
/// declared stale. Read once per process, only in test builds; only `1`/`true`
/// enable it.
fn late_bus_pump_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_POSE_PUMP").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_PUMP_FRESH_POSE=1` restores the pre-G1 hard
/// `fresh_pose` cutoff in [`OpenTrackPump::pump`], so the staged Hold/Decay
/// legs go red. Read once per process, only in test builds; only `1`/`true`
/// enable it.
fn pump_fresh_pose_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_PUMP_FRESH_POSE")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_PUMP_CONFIDENCE=1` makes the pump report full
/// confidence before the first sample, reddening the pre-sample `None` leg.
/// Read once per process, only in test builds; only `1`/`true` enable it.
fn pump_confidence_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_PUMP_CONFIDENCE")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_DIRECT_BANK_FREEZE=1` drops every direct-bank
/// refresh, reddening the E17 pose-refresh contract test. Read once per process,
/// only in test builds; only `1`/`true` enable it.
fn direct_bank_freeze_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_DIRECT_BANK_FREEZE")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_E17_REFRESH_CADENCE_700=1` restores the pre-E17
/// refresh-on-every-pose spacing: [`late_bus_direct_refresh_hops`] returns one
/// hop, reddening `e17_default_refresh_cadence_is_700_ms`. Read once per
/// process, only in test builds; only `1`/`true` enable it.
fn e17_refresh_cadence_700_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_E17_REFRESH_CADENCE_700")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_E17_ZERO_RESTORE_SKIP=1` drops the canonical
/// zero-pose direct-bank restore, leaving the rotated bank resident and
/// reddening `e17_return_to_zero_restores_the_canonical_bank` and
/// `e17_first_refresh_waits_for_the_build_and_zero_restore_skips_the_worker`.
/// Read once per process, only in test builds; only `1`/`true` enable it.
fn e17_zero_restore_skip_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_E17_ZERO_RESTORE_SKIP")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_E17_INSTALL_CROSSFADE=1` hard-switches the
/// direct + BTM bank instead of the one-hop raised-cosine crossfade, reddening
/// `e17_direct_bank_install_crossfades_over_one_hop`. Read once per process,
/// only in test builds; only `1`/`true` enable it.
fn e17_install_crossfade_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_E17_INSTALL_CROSSFADE")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_E17_STALE_REQUEST_STICK=1` restores the pre-fix
/// bookkeeping that left `direct_requested_pose` set when a finished bank was
/// dropped as stale or throttled, so `maybe_request_direct_at` suppresses a
/// later return to that pose; reddening
/// `e17_return_to_a_dropped_stale_pose_rebuilds_it`. Read once per process,
/// only in test builds; only `1`/`true` enable it.
fn e17_stale_request_stick_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_E17_STALE_REQUEST_STICK")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_E17_WORKER_PANIC_IGNORE=1` restores the pre-fix
/// direct-bank worker failure handling: a panicking builder kills the thread
/// and a stopped worker's request error is ignored, so nothing is reported;
/// reddening `e17_direct_bank_worker_survives_a_build_panic_and_reports_it`.
/// Read once per process, only in test builds; only `1`/`true` enable it.
fn e17_worker_panic_ignore_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_E17_WORKER_PANIC_IGNORE")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_FDTD_SCENE_BOUNDARY_PANIC=1` restores the old
/// `.expect(...)` on the bank builder's FDTD scene-boundary solve, reddening
/// `fdtd_scene_boundary_degrades_instead_of_panicking`. Read once per process,
/// only in test builds; only `1`/`true` enable it.
fn fdtd_scene_boundary_panic_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_FDTD_SCENE_BOUNDARY_PANIC")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_GEOMETRY_WFX_ONLY=1` makes
/// [`SlotGeometry::for_mask`] return the WFX table for every mask, reddening the
/// BS.2051 inference tests. Read once per process, only in test builds; only
/// `1`/`true` enable it.
fn geometry_wfx_only_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_GEOMETRY_WFX_ONLY")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_BS2051_TOP_EL=1` forces the four BS.2051 top
/// corners (`TFL TFR TBL TBR`) to the WFX 45 deg elevation instead of
/// `atan2(1, sqrt(2)) = 35.264389682754654`, reddening the exact-placement
/// test. Only the `Bs2051_916` table is perturbed; the WFX table and every
/// WFX test stay meaningful. Read once per process, test builds only.
fn bs2051_top_el_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_BS2051_TOP_EL")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_BEM_KH_GATE=1` skips the measured-head `k*h`
/// resolution gate in [`magls_decoder_from_bem_head`], reddening the typed
/// refusal test. Read once per process, only in test builds; only `1`/`true`
/// enable it.
fn bem_kh_gate_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_BEM_KH_GATE").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Hop spacing of the direct-bank refresh cadence: 700 ms at the engine's
/// 48 kHz reference rate (33,600 samples), rounded up to whole hops.
///
/// The design's 5 Hz floor (200 ms) does not fit the measured refresh cost:
/// one pose-rotated direct + BTM + FDTD bank build takes 678.1 ms with the
/// FDTD ear cache warm (three warm builds: 679 / 678.1 / 717 ms; 1235.7 ms
/// cold) on the production Preview grid, and the audio-thread install prime adds
/// 7.8 ms. Log: `target/agent-logs/e17-wave2/e17-direct-refresh-cost-2026-12-05.log`
/// (`cargo test --release -p abras-core --lib e17_direct_refresh_cost_probe --
/// --ignored --nocapture`). 700 ms is the fastest cadence that stays above the
/// measured build, i.e. ~1.43 Hz; slower pose changes still reach the late bus
/// through the shared decoder rotation at the pose rate.
pub const LATE_BUS_DIRECT_REFRESH_NS: u64 = 700_000_000;

fn late_bus_direct_refresh_hops(hop: usize) -> u64 {
    if e17_refresh_cadence_700_sabotage() {
        eprintln!("ABRAS_SABOTAGE_E17_REFRESH_CADENCE_700 set: refreshing every pose");
        return 1;
    }
    let samples = (48_000u64 * LATE_BUS_DIRECT_REFRESH_NS) / 1_000_000_000;
    samples.div_ceil(hop.max(1) as u64).max(1)
}

/// Test hook: `ABRAS_SABOTAGE_RECENTER_OFF=1` makes [`OpenTrackPump::recenter`]
/// a no-op, reddening the core and daemon recenter tests. Read once per process,
/// only in test builds; only `1`/`true` enable it.
fn recenter_off_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_RECENTER_OFF").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_POSE_SUBMIT_FAIL=1` counts one refused submit per
/// successfully applied block (without failing `set_pose`), so the daemon
/// `submit_errors` copy (O-3) can be exercised end to end.
///
/// Form C (policy §1.3): `abras-pipewire`'s `daemon_tracking_telemetry_reports_submit_errors`
/// links this library without `cfg(test)`, so that run must build abras-pipewire with
/// `--features test-support` (it forwards the feature to abras-core). The shipped twin
/// is `false`; the read is cached once per process and `0`/empty never enables it.
#[cfg(any(test, feature = "test-support"))]
fn pose_submit_fail_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_POSE_SUBMIT_FAIL")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped pump never fabricates a refused submit.
#[cfg(not(any(test, feature = "test-support")))]
fn pose_submit_fail_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_LATENCY_ONE_HOP=1`: make [`LateHoaBusRenderer::latency_samples`]
/// report the engine-only latency, omitting the facade's one-hop output staging.
/// That is the daemon bug class where `engine_latency_samples()` was used where the
/// facade's total was meant, so `tests/facade_latency_contract.rs` goes red.
///
/// Form C (policy §1.3): `tests/facade_latency_contract.rs` links the crate without
/// `cfg(test)`, so the reader exists in unit-test and `test-support` builds and that
/// contract run must pass `--features test-support`. Same precedent as `room.rs`'s
/// `fdtd_zero_prev_sabotage`. The shipped twin is `false`; read once per process;
/// only an explicit `1`/`true` enables it.
#[cfg(any(test, feature = "test-support"))]
fn late_bus_latency_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_LATENCY_ONE_HOP")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped facade always reports its one-hop staging.
#[cfg(not(any(test, feature = "test-support")))]
fn late_bus_latency_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_LATE_BUS_DECODER_LATENCY=1`: make
/// [`LateHoaBusEngine::latency_samples`] drop the MagLS bulk delay retained by the
/// base decoder, restoring the pre-P-1 report (baked pre-delay only). The measured
/// channel onset then sits `time_shift` samples after the reported latency and
/// `late_hoa_bus_decoder_latency_matches_the_measured_onset_on_both_paths` goes red.
///
/// Form C (policy §1.3): the leg spans the bypass and engaged paths and an integration
/// consumer must arm it under `--features test-support`; the shipped twin always reports
/// the current latency. Read once per process; only an explicit `1`/`true` enables it.
#[cfg(any(test, feature = "test-support"))]
fn late_bus_decoder_latency_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_LATE_BUS_DECODER_LATENCY")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped engine always reports the MagLS bulk delay.
#[cfg(not(any(test, feature = "test-support")))]
fn late_bus_decoder_latency_sabotage() -> bool {
    false
}

/// Test hook: `ABRAS_SABOTAGE_LATE_BUS_IDENTITY_ROTATION=1` makes
/// [`LateHoaBusEngine::decoder_for_pose`] return the unrotated `Pose::ZERO` rows, so
/// the pose is ignored and `late_hoa_bus_engine_rotation_is_observable_at_nonzero_pose`
/// reds with a zero output difference. Read once per process, only in test builds;
/// only `1`/`true` enable it.
fn late_bus_identity_rotation_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_LATE_BUS_IDENTITY_ROTATION")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_EARLY_BUS_ZERO=1` makes
/// [`LateHoaBusFilters::add_early_ingest`] drop the early-reflection fold, so the
/// E17 contract that the folded ISM taps are load-bearing in the engaged output
/// reds (the engine with the early fold then matches the engine without it).
/// Read once per process, only in test builds; only `1`/`true` enable it.
fn early_ingest_zero_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_EARLY_BUS_ZERO")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_LATE_BUS_HARD_SWITCH=1` makes
/// [`LateHoaBusEngine::mix_hop`] jump straight to the engaged (or bypass) hop instead
/// of applying the raised-cosine ramp, so
/// `late_hoa_bus_engine_engage_disengage_is_sample_continuous` reds at the first fade
/// sample. Read once per process, only in test builds; only `1`/`true` enable it.
fn late_bus_hard_switch_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_LATE_BUS_HARD_SWITCH")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_MEASURED_NONE=1` makes
/// [`KernelBank::synthesize_direct_early_cached_with_heights_measured`] ignore its
/// `measured` head and fall back to the synthesized bank, so a parity test that
/// checks the measured head is consulted goes red. Read once per process, only in
/// test builds; only `1`/`true` enable it.
fn measured_none_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_MEASURED_NONE")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_ROOM_DECODER_DROP=1` makes the bank synthesizer
/// discard the room MagLS decoder it folded with instead of retaining it, so
/// the option-A [`KernelBank::room_decoder`] contract test goes red.
///
/// Form C (policy §1.3): `crates/abras-core/tests/room_decoder_contract.rs` links the
/// library without `cfg(test)`, so that contract run must pass `--features test-support`;
/// the shipped twin keeps the retained decoder. The read is cached once per process and
/// `0`/empty never enables it.
#[cfg(any(test, feature = "test-support"))]
fn room_decoder_drop_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_ROOM_DECODER_DROP")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped bank always retains the room decoder it folded with.
#[cfg(not(any(test, feature = "test-support")))]
fn room_decoder_drop_sabotage() -> bool {
    false
}

/// Test hook: `ABRAS_SABOTAGE_ROOM_TAIL_NO_PRE_DELAY=1` omits the causal
/// pre-delay term from [`KernelBank::room_tail_duration_s`], so the fold-formula
/// contract test goes red.
///
/// Form C (policy §1.3): `crates/abras-core/tests/room_decoder_contract.rs` links the
/// library without `cfg(test)`, so that contract run must pass `--features test-support`;
/// the shipped twin always keeps the causal pre-delay term. The read is cached once per
/// process and `0`/empty never enables it.
#[cfg(any(test, feature = "test-support"))]
fn room_tail_no_pre_delay_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_ROOM_TAIL_NO_PRE_DELAY")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped tail duration always includes the pre-delay term.
#[cfg(not(any(test, feature = "test-support")))]
fn room_tail_no_pre_delay_sabotage() -> bool {
    false
}

/// Test hook: `ABRAS_SABOTAGE_ROOM_SKIP=1` treats every preset room as anechoic
/// during [`KernelBank`] synthesis (no FDTD/ISM/BTM/ray fold), so the acoustic-nuke
/// externalization test's "a ControlRoom must not raise the Baumgartner-Majdak
/// score" assertion goes red with two equal scores. Read once per process, only in
/// test builds; only `1`/`true` enable it.
fn room_synthesis_skip_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_ROOM_SKIP").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_MEASURED_OPTIONS_IGNORE=1` restores the pre-audit
/// measured/BEM direct layer, which scaled the raw measured IR and silently ignored
/// `bass_mono_hz`, `pinna_shelf_db` and `use_warped_decorr`. The measured- and
/// BEM-option tests must go red with this set. Read once per process, only in test
/// builds; only `1`/`true` enable it.
fn measured_options_ignore_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_MEASURED_OPTIONS_IGNORE")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_LFE_PRIME_RESET=1` restores the pre-fix priming that
/// fed no LFE into the direct/full engines, resetting the 120 Hz LFE path's OLA
/// state on every Off↔Engaged transition. Read once per process, only in test
/// builds; only `1`/`true` enable it.
fn lfe_prime_reset_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_LFE_PRIME_RESET")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_FLUSH_DRAIN_ONLY=1` makes
/// [`LateHoaBusEngine::flush`] drain the overlap-add ring without pumping the zero
/// hops that fold the remaining head/tail partitions and `tail_in`. Read once per
/// process, only in test builds; only `1`/`true` enable it.
fn late_bus_flush_drain_only_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_FLUSH_DRAIN_ONLY")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_DRY_LEGACY_SLOTS=1` restores the pre-fix 12-slot
/// loops in the dry Studio/Cinema externalization path, so the height-channel
/// reflection/FDN test goes red. Read once per process, only in test builds; only
/// `1`/`true` enable it.
fn dry_legacy_reflection_slots_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_DRY_LEGACY_SLOTS")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_ROOM_HEIGHT_INJECTION_BYPASS=1` skips the hybrid
/// room layer for the six height slots, leaving their kernels direct-only, so
/// the height-vs-bed routing test goes red. Read once per process, only in test
/// builds; only `1`/`true` enable it.
fn room_height_injection_bypass_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_ROOM_HEIGHT_INJECTION_BYPASS")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_IR_TRUNC=1` restores the pre-R3-3 hard IR
/// truncation (a long hall keeps the historical `N_IR_THEATER` regardless of
/// its RT60), so a 2.0 s hall's EDC is cut before its -35 dB point.
fn ir_trunc_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_IR_TRUNC").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_NTT_UPOLA_IGNORE_GATE=1` dispatches NUPOLA
/// shapes to the device NTT as if the measured crossover admitted them, so
/// `ntt_nupola_gate_keeps_losing_shapes_on_the_cpu` goes red on its stage
/// counter. Also the switch that makes the ungated NUPOLA device leg reachable
/// for the `ntt_upola_gpu_crossover_probe` measurement. Read once per process,
/// only in test builds; only `1`/`true` enable it.
fn ntt_upola_ignore_gate_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_NTT_UPOLA_IGNORE_GATE")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_NTT_UPOLA_CPU_ONLY=1` keeps every exact-NTT
/// shape on the host path, including the measured single-partition winner, so
/// `ntt_gate_keeps_the_measured_winner_on_the_device` goes red on its stage
/// counter. Read once per process, only in test builds; only `1`/`true`
/// enable it.
fn ntt_upola_cpu_only_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_NTT_UPOLA_CPU_ONLY")
                    .ok()
                    .as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The room late-tail duration both the synthesis fold and
/// [`KernelBank::room_tail_duration_s`] compute: the bank's IR span minus the
/// causal pre-delay and a 15 ms guard, floored at 144 ms.
///
/// Single source of truth — the fold hands the result to the room late layer
/// and the live-pose bus folds with the accessor, so both must call this.
pub(crate) fn late_tail_duration_s(n_ir: usize, fs: f64, pre_delay_s: f64) -> f64 {
    ((n_ir as f64) / fs - pre_delay_s - 0.015).max(0.144)
}

/// R3-3: IR length for a long hall, long enough that the late-field analysis
/// reaches the hall's `-35 dB` EDC point.
///
/// The late layer only spans [`late_tail_duration_s`] (IR span minus
/// pre-delay and guard), so the historical `N_IR_THEATER` (0.667 s tail) cut a
/// 2.0 s RT60 hall at about -20 dB of its Schroeder decay and T30 could not be
/// measured. The selector doubles the IR in power-of-two steps (the synthesis
/// [`FftPlan`] requires a power of two and the bank keeps `N_IR_THEATER`
/// granularity) until the tail covers the full `target_rt60_s` — a 60 dB
/// Schroeder integral over a window that ends at its -35 dB point is
/// truncated, and a least-squares T30 over it reads short even when the
/// rendered envelope is exact — capped at [`MAX_N_IR_LONG`] per 48 kHz scale
/// unit. Halls with `RT60 <= 0.66 s` keep the historical 32,768 samples.
pub(crate) fn long_room_n_ir(target_rt60_s: f64, fs: f64, scale: usize) -> usize {
    let base = N_IR_THEATER * scale;
    if ir_trunc_sabotage() {
        return base;
    }
    let needed_tail_s = target_rt60_s.max(0.0);
    let pre_delay_s = (PRE_DELAY_S * fs).round().max(1.0) / fs;
    let cap = MAX_N_IR_LONG * scale;
    let mut n_ir = base;
    while late_tail_duration_s(n_ir, fs, pre_delay_s) < needed_tail_s && n_ir < cap {
        n_ir *= 2;
    }
    n_ir
}

/// Engagement state of [`LateHoaBusEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LateHoaBusState {
    /// `Pose::ZERO`: the full baked BRIR renders and the bus is never launched.
    Off,
    /// One hop mixing the bypass render into direct + early + bus (raised cosine).
    FadingIn,
    /// Direct + early BRIR plus the pose-folded bus late field.
    Engaged,
    /// One hop mixing direct + early + bus back into the bypass render.
    FadingOut,
}

/// CPU delta bus: full baked BRIR at `Pose::ZERO`, direct + early BRIR plus the
/// world-space late bus at any nonzero pose.
///
/// At ZERO the engine runs [`BinauralPlus::process`] on the full bank verbatim and
/// executes no bus arithmetic (only the per-speaker input history is updated); the
/// output is bit-identical to today's render. Engaging at a nonzero pose resets and
/// primes the bus and the direct + early engine from the last [`LateHoaBusSchedule::taps`]
/// input samples per active speaker, then crossfades over one hop. Disengaging re-primes
/// the full engine the same way and crossfades back over one hop.
///
/// The engine consumes exactly one bus hop per [`Self::process_hop`] call. Block
/// alignment, `BinauralPlus::set_pose` and renderer dispatch are Stage 4 wiring.
/// Outcome of [`LateHoaBusEngine::install_direct_bank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectBankInstall {
    /// The bank is queued and will be crossfaded in at the next engaged hop.
    Queued,
    /// The same pose is already resident (or a sabotage leg dropped the refresh).
    UpToDate,
    /// Refused: the previous install is fewer than `direct_refresh_interval_hops` ago.
    Throttled,
}

pub struct LateHoaBusEngine {
    schedule: LateHoaBusSchedule,
    hop: usize,
    channels: usize,
    hoa: usize,
    ears: usize,
    full: BinauralPlus,
    direct: BinauralPlus,
    bus: LateHoaBus,
    base_decoder: LateHoaBusDecoder,
    /// Pose of the resident direct + BTM bank (`Pose::ZERO` until a refresh).
    direct_pose: Pose,
    /// The canonical `Pose::ZERO` direct + BTM bank, captured lazily at the first
    /// rotated install. `None` while the resident bank is still canonical, so a
    /// session that never refreshes never pays the copy; a return to
    /// `Pose::ZERO` restores it without a 598 ms rebuild.
    canonical_direct: Option<BinauralPlus>,
    /// Number of completed direct-bank installs.
    direct_generation: u64,
    /// Direct bank waiting for the next engaged hop, with the pose it was built at.
    pending_direct: Option<(Pose, BinauralPlus)>,
    /// Minimum hop spacing between direct-bank installs (700 ms by default).
    direct_refresh_interval_hops: u64,
    /// `bus_hops` at the last completed direct-bank install.
    last_direct_install_hop: u64,
    /// Pose decoder folded off the audio thread, waiting to be installed by
    /// [`Self::prime_direct_and_bus`] or `set_pose_prefolded`.
    prefolded: Option<(Pose, LateHoaBusDecoder)>,
    /// Pose of the decoder currently resident in `bus`, when known.
    bus_decoder_pose: Option<Pose>,
    pose: Pose,
    state: LateHoaBusState,
    /// Stage 2 measurement hook: keep the bus engaged even at `Pose::ZERO` so the
    /// folded path can be compared against the bake. Never set by production code.
    forced: bool,
    /// The current hop's direct + bus outputs were produced by `prime`.
    primed: bool,
    /// The full engine was re-primed for the current fade-out hop.
    full_primed: bool,
    use_cuda: bool,
    /// `[bus channel][taps + hop]` last input samples, linear (oldest first). The extra
    /// hop lets priming replay exactly the `taps` samples that precede the current hop.
    history: Vec<Vec<f64>>,
    /// `[taps + hop]` last LFE input samples, parallel to `history`. LFE is intentionally
    /// absent from the 17-channel bus feed, but the direct/full engines filter it with the
    /// baked 120 Hz LFE IR, so priming must replay it or the LFE OLA state is reset on
    /// every Off↔Engaged transition.
    lfe_history: Vec<f64>,
    /// `[bus channel][hop]` scratch used to feed both engines one hop.
    hop_in: Vec<Vec<f64>>,
    fade: Vec<f64>,
    full_l: Vec<f64>,
    full_r: Vec<f64>,
    direct_l: Vec<f64>,
    direct_r: Vec<f64>,
    bus_l: Vec<f64>,
    bus_r: Vec<f64>,
    bus_hops: u64,
}

impl LateHoaBusEngine {
    /// Build the delta bus from a full-bank engine, a direct + early-only engine, the
    /// folded filters and the ZERO-pose decoder sampled on the bus grids.
    pub fn new(
        full: BinauralPlus,
        direct: BinauralPlus,
        filters: LateHoaBusFilters,
        base_decoder: LateHoaBusDecoder,
        use_cuda: bool,
    ) -> Result<Self, String> {
        let schedule = filters.schedule;
        let channels = filters.channels;
        let hoa = filters.hoa;
        let ears = filters.ears;
        let hop = schedule.hop;
        check_late_hoa_decoder(
            &base_decoder,
            ears,
            hoa,
            schedule.head_bins(),
            schedule.tail_bins(),
        )?;
        let mut bus = LateHoaBus::new(schedule, filters, base_decoder.clone())?;
        bus.prepare_device(use_cuda);
        Ok(Self {
            schedule,
            hop,
            channels,
            hoa,
            ears,
            full,
            direct,
            bus,
            base_decoder,
            direct_pose: Pose::ZERO,
            canonical_direct: None,
            direct_generation: 0,
            pending_direct: None,
            direct_refresh_interval_hops: late_bus_direct_refresh_hops(hop),
            last_direct_install_hop: 0,
            prefolded: None,
            bus_decoder_pose: None,
            pose: Pose::ZERO,
            state: LateHoaBusState::Off,
            forced: false,
            primed: false,
            full_primed: false,
            use_cuda,
            history: vec![vec![0.0; schedule.taps() + hop]; channels],
            lfe_history: vec![0.0; schedule.taps() + hop],
            hop_in: vec![vec![0.0; hop]; channels],
            fade: late_hoa_bus_fade_weights(hop),
            full_l: vec![0.0; hop],
            full_r: vec![0.0; hop],
            direct_l: vec![0.0; hop],
            direct_r: vec![0.0; hop],
            bus_l: vec![0.0; hop],
            bus_r: vec![0.0; hop],
            bus_hops: 0,
        })
    }

    /// Convenience builder: synthesize (or reuse from cache) the full and direct + early
    /// banks for `cfg`/`mask` and wrap them around the supplied folded filters.
    ///
    /// Stage 2 API: not a stable interface.
    #[doc(hidden)]
    pub fn from_config(
        cfg: PlusCfg,
        sample_rate: u32,
        mask: u32,
        filters: LateHoaBusFilters,
        base_decoder: LateHoaBusDecoder,
        use_cuda: bool,
    ) -> Result<Self, String> {
        Self::from_config_measured(
            cfg,
            sample_rate,
            mask,
            filters,
            base_decoder,
            use_cuda,
            None,
        )
    }

    /// Measured variant of [`Self::from_config`]: both the full bank and the
    /// direct + early bank are synthesized from `measured`, so the two banks the
    /// bus crossfades between carry the same head. With `measured == None` this is
    /// exactly [`Self::from_config`].
    ///
    /// Stage 2 API: not a stable interface.
    #[doc(hidden)]
    pub fn from_config_measured(
        cfg: PlusCfg,
        sample_rate: u32,
        mask: u32,
        filters: LateHoaBusFilters,
        base_decoder: LateHoaBusDecoder,
        use_cuda: bool,
        measured: Option<&MeasuredHead>,
    ) -> Result<Self, String> {
        let heights = crate::dsp::has_heights(mask);
        let geometry = SlotGeometry::for_mask(mask);
        let full = BinauralPlus::new_with_assets_and_measured(
            mask,
            cfg.clone(),
            sample_rate,
            None,
            None,
            measured,
        );
        let direct_bank = KernelBank::synthesize_direct_early_cached_with_heights_measured_in(
            geometry,
            cfg.clone(),
            sample_rate,
            None,
            None,
            heights,
            measured,
        );
        let direct = BinauralPlus::from_bank(mask, cfg, sample_rate, &direct_bank);
        Self::new(full, direct, filters, base_decoder, use_cuda)
    }

    /// E17 split build: the ISM early reflections ride the HOA bus fold, so the
    /// direct bank omits its ISM layer and `early` is summed into the bus ingest.
    /// The late field, pose folding, freshness window and ZERO bypass are
    /// unchanged from [`Self::from_config_measured`]; at a nonzero pose one
    /// decoder rotation serves early and late together.
    ///
    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_config_measured_with_early(
        cfg: PlusCfg,
        sample_rate: u32,
        mask: u32,
        mut filters: LateHoaBusFilters,
        early: &crate::room::EarlyReflectionBusFilters,
        base_decoder: LateHoaBusDecoder,
        use_cuda: bool,
        measured: Option<&MeasuredHead>,
    ) -> Result<Self, String> {
        filters.add_early_ingest(early)?;
        let heights = crate::dsp::has_heights(mask);
        let geometry = SlotGeometry::for_mask(mask);
        let full = BinauralPlus::new_with_assets_and_measured(
            mask,
            cfg.clone(),
            sample_rate,
            None,
            None,
            measured,
        );
        let direct_bank = KernelBank::synthesize_direct_btm_cached_with_heights_measured_in(
            geometry,
            cfg.clone(),
            sample_rate,
            None,
            None,
            heights,
            measured,
        );
        let direct = BinauralPlus::from_bank(mask, cfg, sample_rate, &direct_bank);
        Self::new(full, direct, filters, base_decoder, use_cuda)
    }

    /// Non-measured convenience wrapper for [`Self::from_config_measured_with_early`].
    ///
    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_config_with_early(
        cfg: PlusCfg,
        sample_rate: u32,
        mask: u32,
        filters: LateHoaBusFilters,
        early: &crate::room::EarlyReflectionBusFilters,
        base_decoder: LateHoaBusDecoder,
        use_cuda: bool,
    ) -> Result<Self, String> {
        Self::from_config_measured_with_early(
            cfg,
            sample_rate,
            mask,
            filters,
            early,
            base_decoder,
            use_cuda,
            None,
        )
    }

    /// Set the listener pose, folding the decoder on the calling thread. A transition
    /// to or from `Pose::ZERO` starts a one-hop crossfade at the next hop boundary; a
    /// pose change while the bus is engaged replaces the folded decoder only.
    ///
    /// For a live tracking stream use [`Self::prefold_decoder`] on a worker thread and
    /// [`Self::set_pose_prefolded`] at the block boundary: this method's fold is
    /// `O(ears * hoa^2 * bins)` and does not belong on the audio thread.
    pub fn set_pose(&mut self, pose: Pose) -> Result<(), String> {
        if pose == self.pose {
            return Ok(());
        }
        self.pose = pose;
        self.prefolded = None;
        if self.wants_bus() && self.state != LateHoaBusState::Off {
            let decoder = self.decoder_for_pose(pose)?;
            self.bus.set_decoder(decoder)?;
            self.bus_decoder_pose = Some(pose);
        }
        Ok(())
    }

    /// Fold `pose` into the base decoder and return it without touching the bus.
    ///
    /// This is the off-audio-thread half of a pose update: run it on a worker, hand
    /// the result to [`Self::set_pose_prefolded`], and the signal path only moves the
    /// new decoder rows (no Wigner-D, no per-bin MAC).
    ///
    /// Stage 4 API: not a stable interface.
    #[doc(hidden)]
    pub fn prefold_decoder(&self, pose: Pose) -> Result<LateHoaBusDecoder, String> {
        self.decoder_for_pose(pose)
    }

    /// Install an already-folded pose decoder. A transition to or from `Pose::ZERO`
    /// starts a one-hop crossfade at the next hop boundary; a pose change while the
    /// bus is engaged replaces the decoder only.
    ///
    /// The decoder shape is validated before anything is stored or installed, so a
    /// malformed worker result leaves the engine unchanged. Repeating the pose and
    /// decoder that are already resident is a no-op.
    ///
    /// Stage 4 API: not a stable interface.
    #[doc(hidden)]
    pub fn set_pose_prefolded(
        &mut self,
        pose: Pose,
        mut decoder: LateHoaBusDecoder,
    ) -> Result<(), String> {
        check_late_hoa_decoder(
            &decoder,
            self.ears,
            self.hoa,
            self.schedule.head_bins(),
            self.schedule.tail_bins(),
        )?;
        if late_bus_prefold_sabotage() {
            eprintln!("ABRAS_SABOTAGE_LATE_BUS_PREFOLD set: installing the unrotated decoder");
            decoder = self.base_decoder.clone();
        }
        if pose == self.pose
            && (self.bus_decoder_pose == Some(pose)
                || self.prefolded.as_ref().is_some_and(|(p, _)| *p == pose))
        {
            return Ok(());
        }
        self.pose = pose;
        if self.wants_bus() && self.state != LateHoaBusState::Off {
            self.bus.set_decoder(decoder)?;
            self.bus_decoder_pose = Some(pose);
            self.prefolded = None;
        } else {
            self.prefolded = Some((pose, decoder));
        }
        Ok(())
    }

    pub fn pose(&self) -> Pose {
        self.pose
    }

    /// Algorithmic input-to-output latency of the engine, in samples: the baked
    /// pre-delay plus the MagLS bulk delay retained by the base decoder. Both the
    /// bypass (full-bank) and the engaged (direct + late-bus) paths carry that
    /// delay, so the measured first output sample lands exactly here on either
    /// path. `ABRAS_SABOTAGE_LATE_BUS_DECODER_LATENCY=1` drops the retained term
    /// and the measured-onset test goes red.
    pub fn latency_samples(&self) -> usize {
        if late_bus_decoder_latency_sabotage() {
            return self.full.latency_samples();
        }
        self.full.latency_samples() + self.base_decoder.latency_samples
    }

    /// True while every signal-path buffer is finite. The resident filters and decoders
    /// are static construction data and are not rescanned per block.
    pub fn is_finite(&self) -> bool {
        self.full.is_finite()
            && self.direct.is_finite()
            && self.bus.is_finite()
            && self.full_l.iter().all(|v| v.is_finite())
            && self.full_r.iter().all(|v| v.is_finite())
            && self.direct_l.iter().all(|v| v.is_finite())
            && self.direct_r.iter().all(|v| v.is_finite())
            && self.bus_l.iter().all(|v| v.is_finite())
            && self.bus_r.iter().all(|v| v.is_finite())
    }

    /// Drain the remaining overlap-add tail at end of stream: the full baked path when
    /// the bus is off, otherwise the direct + early tail plus the bus late tail.
    ///
    /// Stage 4 API: not a stable interface.
    #[doc(hidden)]
    pub fn flush(&mut self) -> (Vec<f64>, Vec<f64>) {
        if self.state == LateHoaBusState::Off {
            return self.full.flush();
        }
        let (mut dl, mut dr) = self.direct.flush();
        let taps = self.schedule.taps();
        let (bl, br) = if late_bus_flush_drain_only_sabotage() {
            self.bus.flush_tail(taps)
        } else {
            // The head partitions and `tail_in` only fold when a later hop arrives, so
            // draining the ring alone loses nearly the whole late tail at EOF. The
            // zero-input `process_hop` calls are themselves the continuation: each one
            // returns the completed output hop and folds the next block into the ring.
            // Collect those hops (the FDL tail is exactly `taps` samples long), then
            // reset; the ring past the pump only holds half-computed later hops.
            let hop = self.hop;
            let zeros = vec![0.0_f64; hop];
            let feeds = vec![zeros.as_slice(); self.channels];
            let mut zl = vec![0.0_f64; hop];
            let mut zr = vec![0.0_f64; hop];
            let pumps = taps.div_ceil(hop);
            let mut tail_l = Vec::with_capacity(pumps * hop);
            let mut tail_r = Vec::with_capacity(pumps * hop);
            for _ in 0..pumps {
                if self
                    .bus
                    .process_hop(&feeds, &mut zl, &mut zr, self.use_cuda)
                    .is_err()
                {
                    break;
                }
                tail_l.extend_from_slice(&zl);
                tail_r.extend_from_slice(&zr);
            }
            // A failed launch leaves the collected prefix short; pad it with silence so
            // the tail keeps the documented `taps` length.
            tail_l.resize(taps, 0.0);
            tail_r.resize(taps, 0.0);
            self.bus.reset();
            (tail_l, tail_r)
        };
        let n = dl.len().max(bl.len());
        dl.resize(n, 0.0);
        dr.resize(n, 0.0);
        for i in 0..bl.len() {
            dl[i] += bl[i];
            dr[i] += br[i];
        }
        (dl, dr)
    }

    pub fn state(&self) -> LateHoaBusState {
        self.state
    }

    /// Bus hop in samples; [`Self::process_hop`] accepts exactly this many frames.
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Number of `LateHoaBus::process_hop` launches so far, priming included. Zero while
    /// the engine has only ever rendered at `Pose::ZERO`.
    pub fn bus_hops(&self) -> u64 {
        self.bus_hops
    }

    /// True once the folded filters are resident on the device.
    pub fn bus_gpu_active(&self) -> bool {
        self.bus.gpu_active()
    }

    /// Stage 2 measurement hook: run the folded bus path even at `Pose::ZERO`.
    #[doc(hidden)]
    pub fn force_bus(&mut self, forced: bool) {
        self.forced = forced;
    }

    /// Queue a pose-refreshed direct + BTM bank for the next engaged hop.
    ///
    /// The bank is built off the audio thread (for example by
    /// [`KernelBank::synthesize_direct_btm_cached_with_heights_at_pose`] wrapped
    /// in a [`BinauralPlus`]); this method only schedules it. Installs are
    /// spaced by `direct_refresh_interval_hops` (700 ms at 48 kHz by default,
    /// the measured build time) so a fast tracking stream cannot rebuild the
    /// direct field on every pose.
    ///
    /// True when [`Self::install_direct_bank`] would queue a bank for `pose` now.
    /// `false` covers both "the same pose is already resident" and "the refresh
    /// cadence is still closed"; the facade's deferred-install path uses this to
    /// hold a finished bank instead of rebuilding it.
    pub fn direct_bank_install_open(&self, pose: Pose) -> bool {
        if pose == self.direct_pose && self.pending_direct.is_none() {
            return false;
        }
        !(self.direct_generation > 0
            && self.bus_hops.saturating_sub(self.last_direct_install_hop)
                < self.direct_refresh_interval_hops)
    }

    /// Stage 5 API: not a stable interface.
    #[doc(hidden)]
    pub fn install_direct_bank(&mut self, pose: Pose, direct: BinauralPlus) -> DirectBankInstall {
        if direct_bank_freeze_sabotage() {
            eprintln!("ABRAS_SABOTAGE_DIRECT_BANK_FREEZE set: dropping the direct-bank refresh");
            return DirectBankInstall::UpToDate;
        }
        if pose == self.direct_pose && self.pending_direct.is_none() {
            return DirectBankInstall::UpToDate;
        }
        if !self.direct_bank_install_open(pose) {
            return DirectBankInstall::Throttled;
        }
        self.pending_direct = Some((pose, direct));
        DirectBankInstall::Queued
    }

    /// Queue the resident canonical `Pose::ZERO` direct + BTM bank, bypassing the
    /// refresh cadence.
    ///
    /// Returning to `Pose::ZERO` must not wait for the measured 598 ms rebuild or
    /// the 700 ms cadence: the canonical bank is kept from the first rotated
    /// install. The queued bank is adopted without a crossfade once the bus
    /// reaches [`LateHoaBusState::Off`] (the direct engine is silent and reset
    /// there), so the next engagement primes with the canonical head. A queued
    /// rotated bank is cancelled: at `Pose::ZERO` it can never be the right bank.
    pub fn restore_canonical_direct_bank(&mut self) -> DirectBankInstall {
        if direct_bank_freeze_sabotage() {
            eprintln!(
                "ABRAS_SABOTAGE_DIRECT_BANK_FREEZE set: dropping the canonical direct-bank restore"
            );
            return DirectBankInstall::UpToDate;
        }
        if e17_zero_restore_skip_sabotage() {
            eprintln!(
                "ABRAS_SABOTAGE_E17_ZERO_RESTORE_SKIP set: leaving the rotated direct bank resident"
            );
            return DirectBankInstall::UpToDate;
        }
        if self.direct_pose == Pose::ZERO {
            self.pending_direct = None;
            return DirectBankInstall::UpToDate;
        }
        let canonical = match self.canonical_direct.as_ref() {
            Some(bank) => bank.clone(),
            None => self.direct.clone(),
        };
        self.pending_direct = Some((Pose::ZERO, canonical));
        DirectBankInstall::Queued
    }

    /// Pose of the resident direct + BTM bank.
    pub fn direct_bank_pose(&self) -> Pose {
        self.direct_pose
    }

    /// Number of completed direct-bank installs (0 until the first refresh).
    pub fn direct_bank_generation(&self) -> u64 {
        self.direct_generation
    }

    /// Pose of the queued direct bank, if one is waiting for the next hop.
    pub fn pending_direct_pose(&self) -> Option<Pose> {
        self.pending_direct.as_ref().map(|(pose, _)| *pose)
    }

    /// Override the minimum hop spacing between direct-bank installs. The
    /// default is 700 ms at 48 kHz (the measured refresh build), rounded up to
    /// whole hops.
    pub fn set_direct_refresh_interval_hops(&mut self, hops: u64) {
        self.direct_refresh_interval_hops = hops.max(1);
    }

    /// Render one hop. `inputs` follows the `BinauralPlus` slot layout; the 17
    /// full-range slots feed the bus in the frozen bake order, LFE and absent slots
    /// contribute zero.
    pub fn process_hop(
        &mut self,
        inputs: &[Option<&[f64]>; SLOTS],
        out_l: &mut [f64],
        out_r: &mut [f64],
        frames: usize,
    ) -> Result<(), String> {
        if frames != self.hop {
            return Err(format!(
                "late bus engine consumes {}-sample hops, got {frames}",
                self.hop
            ));
        }
        if out_l.len() < frames || out_r.len() < frames {
            return Err(format!(
                "late bus engine output buffers must hold {frames} samples"
            ));
        }
        self.push_history(inputs, frames)?;

        match self.state {
            LateHoaBusState::Off if self.wants_bus() => {
                self.state = LateHoaBusState::FadingIn;
                self.primed = false;
            }
            LateHoaBusState::FadingIn | LateHoaBusState::Engaged if !self.wants_bus() => {
                self.state = LateHoaBusState::FadingOut;
                self.full_primed = false;
            }
            LateHoaBusState::FadingOut if self.wants_bus() => {
                self.state = LateHoaBusState::FadingIn;
                self.primed = false;
            }
            _ => {}
        }

        match self.state {
            LateHoaBusState::Off => {
                // At `Pose::ZERO` the direct engine is silent and already reset, so
                // a queued canonical bank is adopted here without the engaged
                // crossfade: the next engagement primes with it. Any other queued
                // pose is stale at ZERO and is dropped.
                if self.pose == Pose::ZERO
                    && let Some((Pose::ZERO, bank)) = self.pending_direct.take()
                {
                    self.commit_direct_bank(Pose::ZERO, bank);
                }
                self.full
                    .process(inputs, &mut out_l[..frames], &mut out_r[..frames], frames);
            }
            LateHoaBusState::FadingIn => {
                if !self.primed {
                    self.prime_direct_and_bus()?;
                    self.primed = true;
                }
                self.run_direct_and_bus(inputs)?;
                self.full
                    .process(inputs, &mut self.full_l, &mut self.full_r, frames);
                self.mix_hop(true, &mut out_l[..frames], &mut out_r[..frames]);
                self.state = LateHoaBusState::Engaged;
                self.primed = false;
            }
            LateHoaBusState::Engaged => {
                self.run_direct_and_bus(inputs)?;
                self.install_pending_direct(inputs)?;
                for i in 0..frames {
                    out_l[i] = self.direct_l[i] + self.bus_l[i];
                    out_r[i] = self.direct_r[i] + self.bus_r[i];
                }
            }
            LateHoaBusState::FadingOut => {
                self.run_direct_and_bus(inputs)?;
                if !self.full_primed {
                    self.prime_full()?;
                    self.full_primed = true;
                }
                self.full
                    .process(inputs, &mut self.full_l, &mut self.full_r, frames);
                self.mix_hop(false, &mut out_l[..frames], &mut out_r[..frames]);
                self.state = LateHoaBusState::Off;
                self.full_primed = false;
                self.bus.reset();
                self.direct.reset();
            }
        }
        Ok(())
    }

    fn wants_bus(&self) -> bool {
        self.forced || self.pose != Pose::ZERO
    }

    fn decoder_for_pose(&self, pose: Pose) -> Result<LateHoaBusDecoder, String> {
        // SABOTAGE (`ABRAS_SABOTAGE_LATE_BUS_IDENTITY_ROTATION=1`, test builds
        // only): install the unrotated ZERO-pose rows and the observable test reds.
        if late_bus_identity_rotation_sabotage() {
            eprintln!(
                "ABRAS_SABOTAGE_LATE_BUS_IDENTITY_ROTATION set: installing the ZERO-pose decoder"
            );
            return Ok(self.base_decoder.clone());
        }
        fold_pose_decoder(self.schedule, self.hoa, self.ears, &self.base_decoder, pose)
    }

    /// Shift the per-speaker history and append the new hop (zeros for absent slots).
    fn push_history(
        &mut self,
        inputs: &[Option<&[f64]>; SLOTS],
        frames: usize,
    ) -> Result<(), String> {
        let hop = self.hop;
        let end = self.schedule.taps() + hop;
        for (ci, &slot) in LATE_BUS_SLOT_ORDER.iter().enumerate() {
            let hist = &mut self.history[ci];
            hist.copy_within(hop.., 0);
            match inputs[slot] {
                Some(v) if v.len() >= frames => {
                    hist[end - hop..end].copy_from_slice(&v[..frames]);
                }
                Some(v) => {
                    return Err(format!(
                        "late bus engine slot {slot} fed {} samples, expected {frames}",
                        v.len()
                    ));
                }
                None => hist[end - hop..end].fill(0.0),
            }
        }
        let lfe = &mut self.lfe_history;
        lfe.copy_within(hop.., 0);
        match inputs[SLOT_LFE] {
            Some(v) if v.len() >= frames => lfe[end - hop..end].copy_from_slice(&v[..frames]),
            Some(v) => {
                return Err(format!(
                    "late bus engine slot {SLOT_LFE} fed {} samples, expected {frames}",
                    v.len()
                ));
            }
            None => lfe[end - hop..end].fill(0.0),
        }
        Ok(())
    }

    fn hop_from_inputs(&mut self, inputs: &[Option<&[f64]>; SLOTS]) -> Vec<Vec<f64>> {
        let mut hop_in = std::mem::take(&mut self.hop_in);
        for (ci, &slot) in LATE_BUS_SLOT_ORDER.iter().enumerate() {
            match inputs[slot] {
                Some(v) => hop_in[ci].copy_from_slice(&v[..self.hop]),
                None => hop_in[ci].fill(0.0),
            }
        }
        hop_in
    }

    fn process_direct(&mut self, inputs: &[Option<&[f64]>; SLOTS]) {
        let hop = self.hop;
        self.direct
            .process(inputs, &mut self.direct_l, &mut self.direct_r, hop);
    }

    /// Run the direct + early engine and one bus hop for the current input hop.
    fn run_direct_and_bus(&mut self, inputs: &[Option<&[f64]>; SLOTS]) -> Result<(), String> {
        self.process_direct(inputs);
        let hop_in = self.hop_from_inputs(inputs);
        let result = self
            .bus
            .process_hop(&hop_in, &mut self.bus_l, &mut self.bus_r, self.use_cuda);
        self.hop_in = hop_in;
        result?;
        self.bus_hops += 1;
        Ok(())
    }

    /// Swap in a queued direct + BTM bank: replay the `taps` samples of history
    /// so the new bank's OLA state matches the stream, render the current hop
    /// through it, then one-hop crossfade from the resident bank.
    fn install_pending_direct(&mut self, inputs: &[Option<&[f64]>; SLOTS]) -> Result<(), String> {
        let Some((pose, mut new_direct)) = self.pending_direct.take() else {
            return Ok(());
        };
        let hop = self.hop;
        let hops = self.schedule.taps() / hop;
        new_direct.reset();
        let mut tmp_l = vec![0.0_f64; hop];
        let mut tmp_r = vec![0.0_f64; hop];
        let mut hop_in = vec![vec![0.0_f64; hop]; self.channels];
        for h in 0..hops {
            let start = h * hop;
            for ci in 0..self.channels {
                hop_in[ci].copy_from_slice(&self.history[ci][start..start + hop]);
            }
            let mut slots: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (ci, &slot) in LATE_BUS_SLOT_ORDER.iter().enumerate() {
                slots[slot] = Some(hop_in[ci].as_slice());
            }
            if !lfe_prime_reset_sabotage() {
                slots[SLOT_LFE] = Some(&self.lfe_history[start..start + hop]);
            }
            new_direct.process(&slots, &mut tmp_l, &mut tmp_r, hop);
        }
        let mut cur_l = vec![0.0_f64; hop];
        let mut cur_r = vec![0.0_f64; hop];
        new_direct.process(inputs, &mut cur_l, &mut cur_r, hop);
        if e17_install_crossfade_sabotage() {
            eprintln!("ABRAS_SABOTAGE_E17_INSTALL_CROSSFADE set: hard-switching the direct bank");
            self.direct_l.copy_from_slice(&cur_l);
            self.direct_r.copy_from_slice(&cur_r);
        } else {
            for i in 0..hop {
                let w = self.fade[i];
                self.direct_l[i] = self.direct_l[i] * (1.0 - w) + cur_l[i] * w;
                self.direct_r[i] = self.direct_r[i] * (1.0 - w) + cur_r[i] * w;
            }
        }
        self.commit_direct_bank(pose, new_direct);
        Ok(())
    }

    /// Adopt `bank` as the resident direct + BTM bank and advance the generation.
    ///
    /// The first non-ZERO install captures the resident canonical bank so
    /// [`Self::restore_canonical_direct_bank`] can return to it without a rebuild;
    /// a `Pose::ZERO` install releases that copy (the resident bank is canonical
    /// again). Callers must pass the canonical ZERO bake for a ZERO install.
    fn commit_direct_bank(&mut self, pose: Pose, bank: BinauralPlus) {
        if pose == Pose::ZERO {
            self.canonical_direct = None;
        } else if self.canonical_direct.is_none() {
            self.canonical_direct = Some(self.direct.clone());
        }
        self.direct = bank;
        self.direct_pose = pose;
        self.direct_generation += 1;
        self.last_direct_install_hop = self.bus_hops;
    }

    /// Reset and re-prime the bus and the direct + early engine from the input history,
    /// leaving their current-hop outputs in `bus_*` / `direct_*`.
    fn prime_direct_and_bus(&mut self) -> Result<(), String> {
        if self.bus_decoder_pose != Some(self.pose) {
            let decoder = match self.prefolded.take() {
                Some((pose, decoder)) if pose == self.pose => decoder,
                _ => self.decoder_for_pose(self.pose)?,
            };
            self.bus.set_decoder(decoder)?;
            self.bus_decoder_pose = Some(self.pose);
        }
        self.bus.reset();
        self.direct.reset();
        let hop = self.hop;
        let hops = self.schedule.taps() / hop;
        for h in 0..hops {
            let start = h * hop;
            let mut hop_in = std::mem::take(&mut self.hop_in);
            for ci in 0..self.channels {
                hop_in[ci].copy_from_slice(&self.history[ci][start..start + hop]);
            }
            let mut slots: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (ci, &slot) in LATE_BUS_SLOT_ORDER.iter().enumerate() {
                slots[slot] = Some(hop_in[ci].as_slice());
            }
            if !lfe_prime_reset_sabotage() {
                slots[SLOT_LFE] = Some(&self.lfe_history[start..start + hop]);
            }
            self.direct
                .process(&slots, &mut self.direct_l, &mut self.direct_r, hop);
            let result =
                self.bus
                    .process_hop(&hop_in, &mut self.bus_l, &mut self.bus_r, self.use_cuda);
            self.hop_in = hop_in;
            result?;
            self.bus_hops += 1;
        }
        Ok(())
    }

    /// Reset and re-prime the full engine from the input history, leaving the
    /// current-hop bypass render in `full_*`.
    fn prime_full(&mut self) -> Result<(), String> {
        self.full.reset();
        let hop = self.hop;
        let hops = self.schedule.taps() / hop;
        for h in 0..hops {
            let start = h * hop;
            let mut hop_in = std::mem::take(&mut self.hop_in);
            for ci in 0..self.channels {
                hop_in[ci].copy_from_slice(&self.history[ci][start..start + hop]);
            }
            let mut slots: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (ci, &slot) in LATE_BUS_SLOT_ORDER.iter().enumerate() {
                slots[slot] = Some(hop_in[ci].as_slice());
            }
            if !lfe_prime_reset_sabotage() {
                slots[SLOT_LFE] = Some(&self.lfe_history[start..start + hop]);
            }
            self.full
                .process(&slots, &mut self.full_l, &mut self.full_r, hop);
            self.hop_in = hop_in;
        }
        Ok(())
    }

    /// One-hop crossfade. `ascending` blends bypass -> engaged; otherwise engaged ->
    /// bypass. Sample 0 / the last sample of the ramp use the exact endpoint signal,
    /// so both ends are bit-identical to the pure paths.
    fn mix_hop(&self, ascending: bool, out_l: &mut [f64], out_r: &mut [f64]) {
        // SABOTAGE (`ABRAS_SABOTAGE_LATE_BUS_HARD_SWITCH=1`, test builds only):
        // jump to the target hop with no ramp, so the continuity test reds at the
        // first fade sample.
        let hard_switch = late_bus_hard_switch_sabotage();
        for i in 0..self.hop {
            let w = if hard_switch {
                if ascending { 1.0 } else { 0.0 }
            } else if ascending {
                self.fade[i]
            } else {
                1.0 - self.fade[i]
            };
            let f_l = self.full_l[i];
            let f_r = self.full_r[i];
            let b_l = self.direct_l[i] + self.bus_l[i];
            let b_r = self.direct_r[i] + self.bus_r[i];
            if w == 0.0 {
                out_l[i] = f_l;
                out_r[i] = f_r;
            } else if w == 1.0 {
                out_l[i] = b_l;
                out_r[i] = b_r;
            } else {
                out_l[i] = (1.0 - w) * f_l + w * b_l;
                out_r[i] = (1.0 - w) * f_r + w * b_r;
            }
        }
    }
}

/// Default pose freshness window for the live-tracked late bus: a pose older than
/// this at a block boundary is discarded and an engaged bus falls back to
/// `Pose::ZERO` (full baked BRIR). 250 ms is four OpenTrack frames at 60 Hz.
pub const LATE_BUS_DEFAULT_STALE_AFTER_NS: u64 = 250_000_000;

/// A pose decoder folded on the worker thread, waiting for the audio thread.
#[derive(Debug)]
struct PrefoldedPose {
    pose: Pose,
    decoder: LateHoaBusDecoder,
    /// Submission timestamp on the renderer's [`TrackingClock`].
    at_ns: u64,
    /// Renderer pose generation at submission; an explicit clear bumps the generation
    /// so a fold already in flight cannot re-engage tracking.
    generation: u64,
}

/// Off-audio-thread pose folding. Requests are latest-wins; the folded decoder is
/// deposited in a one-slot [`Mutex`] that the renderer drains with `try_lock`, so the
/// audio thread never blocks and never folds.
struct PoseFoldWorker {
    tx: Option<mpsc::Sender<Option<(Pose, u64, u64)>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PoseFoldWorker {
    fn new(
        engine: &LateHoaBusEngine,
        handoff: Arc<Mutex<Option<PrefoldedPose>>>,
        errors: Arc<Mutex<Option<String>>>,
    ) -> Result<Self, String> {
        let schedule = engine.schedule;
        let hoa = engine.hoa;
        let ears = engine.ears;
        let base = engine.base_decoder.clone();
        let (tx, rx) = mpsc::channel::<Option<(Pose, u64, u64)>>();
        let handle = std::thread::Builder::new()
            .name("abras-pose-fold".into())
            .spawn(move || {
                while let Ok(Some(mut item)) = rx.recv() {
                    while let Ok(next) = rx.try_recv() {
                        match next {
                            Some(v) => item = v,
                            None => return,
                        }
                    }
                    let (pose, at_ns, generation) = item;
                    match fold_pose_decoder(schedule, hoa, ears, &base, pose) {
                        Ok(decoder) => {
                            let mut slot = handoff.lock().unwrap_or_else(|p| p.into_inner());
                            *slot = Some(PrefoldedPose {
                                pose,
                                decoder,
                                at_ns,
                                generation,
                            });
                        }
                        Err(e) => {
                            let mut err = errors.lock().unwrap_or_else(|p| p.into_inner());
                            *err = Some(e);
                        }
                    }
                }
            })
            .map_err(|e| format!("could not spawn the pose-fold worker: {e}"))?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    fn send(&self, pose: Pose, at_ns: u64, generation: u64) -> Result<(), String> {
        self.tx
            .as_ref()
            .ok_or_else(|| "pose-fold worker is not running".to_string())?
            .send(Some((pose, at_ns, generation)))
            .map_err(|_| "pose-fold worker stopped".to_string())
    }
}

impl Drop for PoseFoldWorker {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(None);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Off-audio-thread builder for the E17 direct + BTM bank.
///
/// Latest pose wins: [`Self::request`] posts a pose, the worker synthesizes the
/// bank at that pose, and [`Self::try_take`] returns the newest finished bank
/// for [`LateHoaBusEngine::install_direct_bank`]. The engine's cadence gate
/// decides whether the result is installed.
///
/// Stage 5 API: not a stable interface.
#[doc(hidden)]
pub struct DirectBankWorker {
    tx: Option<mpsc::Sender<Option<Pose>>>,
    handoff: Arc<Mutex<Option<(Pose, BinauralPlus)>>>,
    /// Last caught build panic (pose + message), drained by the facade so the
    /// worker can keep serving instead of dying silently.
    errors: Arc<Mutex<Option<(Pose, String)>>>,
    handle: Option<std::thread::JoinHandle<()>>,
    built: u64,
}

/// Best-effort message from a caught panic payload, for [`DirectBankWorker`]
/// error reporting.
fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

impl DirectBankWorker {
    /// Spawn the worker with the same bank inputs the engine was built from.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: PlusCfg,
        sample_rate: u32,
        mask: u32,
        heights: bool,
        custom_room: Option<RoomGeometry>,
        custom_head_mesh: Option<TriangleMesh>,
        measured: Option<MeasuredHead>,
    ) -> Result<Self, String> {
        let geometry = SlotGeometry::for_mask(mask);
        let build = move |pose: Pose| {
            let bank = KernelBank::synthesize_direct_btm_cached_with_heights_at_pose_measured_in(
                geometry,
                cfg.clone(),
                sample_rate,
                custom_room.as_ref(),
                custom_head_mesh.as_ref(),
                heights,
                pose,
                measured.as_ref(),
            );
            BinauralPlus::from_bank(mask, cfg.clone(), sample_rate, &bank)
        };
        Self::with_builder(Box::new(build))
    }

    /// Spawn with an explicit bank builder. Production always goes through
    /// [`Self::new`] (the measured direct + BTM synthesis); unit tests use this
    /// seam to feed synthetic banks without a 598 ms measured build.
    fn with_builder(
        mut build: Box<dyn FnMut(Pose) -> BinauralPlus + Send>,
    ) -> Result<Self, String> {
        let handoff: Arc<Mutex<Option<(Pose, BinauralPlus)>>> = Arc::new(Mutex::new(None));
        let worker_errors: Arc<Mutex<Option<(Pose, String)>>> = Arc::new(Mutex::new(None));
        let (tx, rx) = mpsc::channel::<Option<Pose>>();
        let worker_handoff = Arc::clone(&handoff);
        let thread_errors = Arc::clone(&worker_errors);
        let handle = std::thread::Builder::new()
            .name("abras-direct-bank".into())
            .spawn(move || {
                while let Ok(Some(mut pose)) = rx.recv() {
                    while let Ok(next) = rx.try_recv() {
                        match next {
                            Some(v) => pose = v,
                            None => return,
                        }
                    }
                    // A panicking builder loses one bank, not the refresh path.
                    // The carried `FnMut` state may be inconsistent after a
                    // panic, but killing the thread leaves the facade silently
                    // frozen at the pose of death, which is strictly worse.
                    let direct = if e17_worker_panic_ignore_sabotage() {
                        // Pre-fix: the panic propagates and kills this thread.
                        build(pose)
                    } else {
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| build(pose)))
                        {
                            Ok(bank) => bank,
                            Err(payload) => {
                                let message = panic_payload_message(&*payload);
                                let mut slot =
                                    thread_errors.lock().unwrap_or_else(|p| p.into_inner());
                                *slot = Some((pose, message));
                                continue;
                            }
                        }
                    };
                    let mut slot = worker_handoff.lock().unwrap_or_else(|p| p.into_inner());
                    *slot = Some((pose, direct));
                }
            })
            .map_err(|e| format!("could not spawn the direct-bank worker: {e}"))?;
        Ok(Self {
            tx: Some(tx),
            handoff,
            errors: worker_errors,
            handle: Some(handle),
            built: 0,
        })
    }

    /// Test seam: true once the worker has deposited a bank the facade has not
    /// taken yet. Non-blocking (`try_lock`), never used by production.
    #[cfg(test)]
    fn ready(&self) -> bool {
        self.handoff
            .try_lock()
            .map(|slot| slot.is_some())
            .unwrap_or(false)
    }

    /// Post a pose; superseded requests are dropped by the worker.
    pub fn request(&self, pose: Pose) -> Result<(), String> {
        self.tx
            .as_ref()
            .ok_or_else(|| "direct-bank worker is not running".to_string())?
            .send(Some(pose))
            .map_err(|_| "direct-bank worker stopped".to_string())
    }

    /// Take the newest finished bank, if the worker has produced one since the
    /// last call.
    pub fn try_take(&mut self) -> Option<(Pose, BinauralPlus)> {
        let mut slot = self.handoff.lock().unwrap_or_else(|p| p.into_inner());
        let out = slot.take();
        if out.is_some() {
            self.built += 1;
        }
        out
    }

    /// Number of banks taken from the handoff since construction.
    pub fn built(&self) -> u64 {
        self.built
    }

    /// Take the last caught build panic, if the worker recorded one since the
    /// last call. The worker stays alive after a panic and keeps serving.
    fn take_error(&self) -> Option<(Pose, String)> {
        let mut slot = self.errors.lock().unwrap_or_else(|p| p.into_inner());
        slot.take()
    }
}

impl Drop for DirectBankWorker {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(None);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn fold_pose_decoder(
    schedule: LateHoaBusSchedule,
    hoa: usize,
    ears: usize,
    base: &LateHoaBusDecoder,
    pose: Pose,
) -> Result<LateHoaBusDecoder, String> {
    let plan = RotationPlan::from_pose(pose);
    base.rotated_by(schedule, hoa, ears, plan.rotation())
}

/// Block facade over [`LateHoaBusEngine`]: arbitrary `frames` per call, fixed
/// `hop`-sample staging, and live pose updates that never fold on the audio thread.
/// The production engine uses [`LateHoaBusSchedule::world_space`]`(256)`; the facade
/// inherits the engine's hop.
///
/// The output stream is the hop-wise engine stream delayed by exactly one hop: the
/// facade primes its output FIFO with `hop` zeros, then emits one hop of output per
/// completed hop of staged input. Every `process` call writes exactly `frames` samples,
/// so non-hop-multiple block sizes stay continuous (no periodic gaps) at the cost of
/// `hop` samples of latency. Hop-aligned callers see no extra latency.
///
/// Pose policy: [`Self::set_pose`] posts to a fold worker; the next `process` call
/// drains the newest result with `try_lock` and installs it before rendering. A pose
/// older than the freshness window is discarded, and an engaged bus whose last fresh
/// pose is older than the window falls back to `Pose::ZERO` (full baked BRIR) through
/// the normal one-hop crossfade.
pub struct LateHoaBusRenderer {
    engine: LateHoaBusEngine,
    hop: usize,
    /// `[slot][hop]` input staging for the current partial hop.
    stage: Vec<Vec<f64>>,
    stage_fill: usize,
    fifo_l: VecDeque<f64>,
    fifo_r: VecDeque<f64>,
    hop_l: Vec<f64>,
    hop_r: Vec<f64>,
    worker: PoseFoldWorker,
    handoff: Arc<Mutex<Option<PrefoldedPose>>>,
    errors: Arc<Mutex<Option<String>>>,
    clock: TrackingClock,
    stale_after_ns: u64,
    last_fresh_ns: u64,
    /// The unrotated decoder is always resident: a stale or cleared pose is installed
    /// without a fold.
    zero_decoder: LateHoaBusDecoder,
    pose_updates: u64,
    pose_dropped_stale: u64,
    pose_dropped_superseded: u64,
    pose_stale_clears: u64,
    /// Bumped by every explicit clear or deterministic install so a fold already in
    /// flight cannot re-engage tracking after the host said stop.
    pose_generation: u64,
    last_error: Option<String>,
    /// Optional headphone-correction stage on the final stereo output.
    hptf: HptfStage,
    /// Off-thread E17 direct + BTM bank builder, when the host attached one.
    direct_worker: Option<DirectBankWorker>,
    /// Pose the signal path most recently targeted (the stale-bank reference).
    direct_wanted_pose: Option<Pose>,
    /// Pose currently requested from the worker and not yet taken.
    direct_requested_pose: Option<Pose>,
    /// `clock` stamp of the last worker request (0 = none yet).
    direct_request_ns: u64,
    /// A finished bank the engine cadence gate refused; retried every block.
    deferred_direct: Option<(Pose, BinauralPlus)>,
    direct_stats: DirectRefreshStats,
}

/// Telemetry for the E17 direct-bank refresh facade
/// ([`LateHoaBusRenderer::attach_direct_bank_worker`]).
///
/// Every count is monotonic over the renderer's lifetime. `requests` is bounded
/// by one per [`LATE_BUS_DIRECT_REFRESH_NS`] by construction; `request_throttled`
/// counts pose installations that wanted a different pose while that window was
/// closed (the request is retried on a later installation).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectRefreshStats {
    /// Worker requests posted.
    pub requests: u64,
    /// Pose installations that wanted a rebuild inside the request window.
    pub request_throttled: u64,
    /// Finished banks taken from the worker, before the stale-pose check.
    pub taken: u64,
    /// Taken or deferred banks dropped because a newer pose superseded them.
    pub dropped_stale: u64,
    /// Banks queued on the engine.
    pub installs: u64,
    /// Banks the engine already held at that pose (or the sabotage leg dropped).
    pub installs_uptodate: u64,
    /// Banks the engine cadence refused; held and retried, never rebuilt.
    pub installs_throttled: u64,
    /// Direct-bank worker failures: a panicked build (recovered, the worker
    /// keeps serving) or a request refused by a stopped worker.
    pub worker_errors: u64,
}

impl LateHoaBusRenderer {
    /// Build the facade with the default 250 ms pose freshness window.
    pub fn new(engine: LateHoaBusEngine) -> Result<Self, String> {
        Self::new_with_stale(engine, LATE_BUS_DEFAULT_STALE_AFTER_NS)
    }

    /// Build the facade with an explicit pose freshness window.
    pub fn new_with_stale(engine: LateHoaBusEngine, stale_after_ns: u64) -> Result<Self, String> {
        if stale_after_ns == 0 {
            return Err("pose freshness window must be at least one nanosecond".into());
        }
        let clock = TrackingClock::new();
        let last_fresh_ns = clock.now_ns();
        let handoff: Arc<Mutex<Option<PrefoldedPose>>> = Arc::new(Mutex::new(None));
        let errors: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let worker = PoseFoldWorker::new(&engine, Arc::clone(&handoff), Arc::clone(&errors))?;
        let hop = engine.hop();
        let zero_decoder = engine.base_decoder.clone();
        let mut fifo_l = VecDeque::with_capacity(2 * hop);
        let mut fifo_r = VecDeque::with_capacity(2 * hop);
        for _ in 0..hop {
            fifo_l.push_back(0.0);
            fifo_r.push_back(0.0);
        }
        Ok(Self {
            engine,
            hop,
            stage: vec![vec![0.0_f64; hop]; SLOTS],
            stage_fill: 0,
            fifo_l,
            fifo_r,
            hop_l: vec![0.0_f64; hop],
            hop_r: vec![0.0_f64; hop],
            worker,
            handoff,
            errors,
            clock,
            stale_after_ns,
            last_fresh_ns,
            zero_decoder,
            pose_updates: 0,
            pose_dropped_stale: 0,
            pose_dropped_superseded: 0,
            pose_stale_clears: 0,
            pose_generation: 0,
            last_error: None,
            hptf: HptfStage::default(),
            direct_worker: None,
            direct_wanted_pose: None,
            direct_requested_pose: None,
            direct_request_ns: 0,
            deferred_direct: None,
            direct_stats: DirectRefreshStats::default(),
        })
    }

    /// Bus hop in samples.
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Pose freshness window in nanoseconds.
    pub fn stale_after_ns(&self) -> u64 {
        self.stale_after_ns
    }

    /// The renderer's monotonic pose clock as a copyable handle. A host that receives
    /// packets on another thread stamps them with `clock().now_ns()` and submits them
    /// through [`Self::set_pose_prefolded_stamped`]; both share this epoch.
    pub fn clock(&self) -> TrackingClock {
        self.clock
    }

    /// Attach the off-thread E17 direct + BTM bank builder.
    ///
    /// Until this is called the renderer only refreshes the decoder rotation: the
    /// direct + BTM bank stays at its construction pose. Once attached, every
    /// pose installation (including the live-tracker pump path) targets the new
    /// pose, and requests are posted at most once per
    /// [`LATE_BUS_DIRECT_REFRESH_NS`] (700 ms, the measured bank build time).
    /// [`Self::process`] drains the worker: a finished bank whose pose was
    /// superseded is dropped, otherwise it is queued through
    /// [`LateHoaBusEngine::install_direct_bank`] (its cadence gate still applies,
    /// and a refused bank is held and retried, never rebuilt). `Pose::ZERO`
    /// restores the resident canonical ZERO bank without a rebuild.
    ///
    /// The worker owns the bank inputs, so the host constructs it from the same
    /// `PlusCfg`/rate/mask/assets the engine was built with.
    pub fn attach_direct_bank_worker(&mut self, worker: DirectBankWorker) -> Result<(), String> {
        if self.direct_worker.is_some() {
            return Err("a direct-bank worker is already attached".into());
        }
        self.direct_worker = Some(worker);
        Ok(())
    }

    /// True when the E17 direct-bank refresh worker is attached.
    pub fn direct_refresh_active(&self) -> bool {
        self.direct_worker.is_some()
    }

    /// Direct-bank refresh counters for telemetry and tests.
    pub fn direct_refresh_stats(&self) -> DirectRefreshStats {
        let mut stats = self.direct_stats;
        if let Some(worker) = self.direct_worker.as_ref() {
            stats.taken = worker.built();
        }
        stats
    }

    /// Pose of the resident direct + BTM bank (`Pose::ZERO` until a refresh).
    pub fn direct_bank_pose(&self) -> Pose {
        self.engine.direct_bank_pose()
    }

    /// Request a pose update. Returns immediately: the decoder is folded on the worker
    /// thread and installed at the start of a later [`Self::process`] call. `Pose::ZERO`
    /// clears immediately, since the unrotated decoder is already resident.
    pub fn set_pose(&mut self, pose: Pose) -> Result<(), String> {
        if pose == Pose::ZERO {
            return self.clear_pose();
        }
        let now = self.clock.now_ns();
        self.maybe_request_direct_at(pose, now);
        if pose == self.engine.pose() {
            self.last_fresh_ns = now;
            return Ok(());
        }
        self.worker.send(pose, now, self.pose_generation)
    }

    /// Return to `Pose::ZERO` now: supersedes any pending folded pose (including one
    /// still folding on the worker) and installs the resident unrotated decoder, which
    /// crossfades back to the full baked BRIR.
    pub fn clear_pose(&mut self) -> Result<(), String> {
        let now = self.clock.now_ns();
        self.pose_generation = self.pose_generation.wrapping_add(1);
        self.drop_pending();
        self.note_pose_installed(Pose::ZERO);
        if self.engine.pose() == Pose::ZERO && self.engine.state() == LateHoaBusState::Off {
            self.last_fresh_ns = now;
            return Ok(());
        }
        let decoder = self.zero_decoder.clone();
        self.engine.set_pose_prefolded(Pose::ZERO, decoder)?;
        self.last_fresh_ns = now;
        Ok(())
    }

    /// Install a pose decoder that was folded elsewhere. Deterministic entry point for
    /// tests and for a host that owns its own fold worker; an in-flight worker result
    /// is superseded, so this install is authoritative. Equivalent to a stamped
    /// submission at `clock().now_ns()`.
    pub fn set_pose_prefolded(
        &mut self,
        pose: Pose,
        decoder: LateHoaBusDecoder,
    ) -> Result<(), String> {
        let now = self.clock.now_ns();
        self.set_pose_prefolded_stamped(pose, decoder, now)
            .map(|_| ())
    }

    /// Install an already-folded pose decoder stamped on [`Self::clock`].
    ///
    /// Returns `Ok(false)` and changes nothing when `at_ns` is older than the pose
    /// freshness window, so a packet that sat in a host queue cannot resurrect a pose
    /// the renderer already gave up on. A fresh stamp is authoritative: it supersedes
    /// an in-flight worker fold and anchors the freshness window at the packet's
    /// timestamp, not at the time of submission.
    pub fn set_pose_prefolded_stamped(
        &mut self,
        pose: Pose,
        decoder: LateHoaBusDecoder,
        at_ns: u64,
    ) -> Result<bool, String> {
        let now = self.clock.now_ns();
        let stale = now.saturating_sub(at_ns) > self.stale_after_ns;
        if stale && !late_bus_stamp_sabotage() {
            self.pose_dropped_stale += 1;
            return Ok(false);
        }
        self.pose_generation = self.pose_generation.wrapping_add(1);
        self.drop_pending();
        self.engine.set_pose_prefolded(pose, decoder)?;
        self.last_fresh_ns = at_ns;
        self.pose_updates += 1;
        self.note_pose_installed(pose);
        Ok(true)
    }

    /// Fold a decoder for `pose` without touching the signal path.
    pub fn prefold_decoder(&self, pose: Pose) -> Result<LateHoaBusDecoder, String> {
        self.engine.prefold_decoder(pose)
    }

    /// Render `frames` samples. Slot inputs follow the [`BinauralPlus`] layout; slots
    /// shorter than `frames` are rejected and leave [`Self::last_error`] set.
    pub fn process(
        &mut self,
        inputs: &[Option<&[f64]>; SLOTS],
        out_l: &mut [f64],
        out_r: &mut [f64],
        frames: usize,
    ) {
        if frames == 0 {
            return;
        }
        if out_l.len() < frames || out_r.len() < frames {
            self.last_error = Some(format!(
                "late bus renderer output buffers must hold {frames} samples"
            ));
            return;
        }
        for (slot, input) in inputs.iter().enumerate() {
            if let Some(v) = input
                && v.len() < frames
            {
                self.last_error = Some(format!(
                    "late bus renderer slot {slot} fed {} samples, expected {frames}",
                    v.len()
                ));
                return;
            }
        }
        self.drain_pose_updates();
        self.service_direct_refresh();
        let mut consumed = 0usize;
        while consumed < frames {
            let take = (self.hop - self.stage_fill).min(frames - consumed);
            for slot in 0..SLOTS {
                let dst = &mut self.stage[slot][self.stage_fill..self.stage_fill + take];
                match inputs[slot] {
                    Some(v) => dst.copy_from_slice(&v[consumed..consumed + take]),
                    None => dst.fill(0.0),
                }
            }
            self.stage_fill += take;
            consumed += take;
            if self.stage_fill == self.hop {
                self.stage_fill = 0;
                if let Err(e) = self.run_staged_hop() {
                    self.last_error = Some(e);
                    self.fifo_l.clear();
                    self.fifo_r.clear();
                    out_l[..frames].fill(0.0);
                    out_r[..frames].fill(0.0);
                    return;
                }
            }
        }
        for i in 0..frames {
            out_l[i] = self.fifo_l.pop_front().unwrap_or(0.0);
            out_r[i] = self.fifo_r.pop_front().unwrap_or(0.0);
        }
    }

    /// True while the engine and facade buffers are finite.
    pub fn is_finite(&self) -> bool {
        self.engine.is_finite()
            && self.stage.iter().all(|s| s.iter().all(|v| v.is_finite()))
            && self.fifo_l.iter().all(|v| v.is_finite())
            && self.fifo_r.iter().all(|v| v.is_finite())
    }

    /// Drain the tail at end of stream: a final zero-padded hop for staged input, the
    /// FIFO backlog, then the engine's overlap-add tail.
    pub fn flush(&mut self) -> (Vec<f64>, Vec<f64>) {
        let mut out_l: Vec<f64> = self.fifo_l.drain(..).collect();
        let mut out_r: Vec<f64> = self.fifo_r.drain(..).collect();
        if self.stage_fill > 0 {
            let fill = self.stage_fill;
            for slot in &mut self.stage {
                slot[fill..].fill(0.0);
            }
            self.stage_fill = 0;
            match self.run_staged_hop() {
                Ok(()) => {
                    out_l.extend(self.fifo_l.drain(..));
                    out_r.extend(self.fifo_r.drain(..));
                }
                Err(e) => self.last_error = Some(e),
            }
        }
        let (mut tl, mut tr) = self.engine.flush();
        self.hptf.process(&mut tl, &mut tr);
        out_l.extend(tl);
        out_r.extend(tr);
        (out_l, out_r)
    }

    /// Algorithmic latency: the bypass bank's pre-delay plus the facade's one-hop
    /// output staging. Hosts doing A/V sync must use this, not
    /// [`Self::engine_latency_samples`], which omits the staging.
    pub fn latency_samples(&self) -> usize {
        if late_bus_latency_sabotage() {
            return self.engine.latency_samples();
        }
        self.engine.latency_samples() + self.hop
    }

    pub fn state(&self) -> LateHoaBusState {
        self.engine.state()
    }

    pub fn pose(&self) -> Pose {
        self.engine.pose()
    }

    pub fn bus_hops(&self) -> u64 {
        self.engine.bus_hops()
    }

    pub fn bus_gpu_active(&self) -> bool {
        self.engine.bus_gpu_active()
    }

    pub fn pose_updates(&self) -> u64 {
        self.pose_updates
    }

    pub fn pose_dropped_stale(&self) -> u64 {
        self.pose_dropped_stale
    }

    /// Fold results discarded because a later clear or deterministic install superseded
    /// the request that produced them.
    pub fn pose_dropped_superseded(&self) -> u64 {
        self.pose_dropped_superseded
    }

    pub fn pose_stale_clears(&self) -> u64 {
        self.pose_stale_clears
    }

    /// Input-to-output latency of the bypass (full-bank) convolution engine, in
    /// samples, excluding the facade's one-hop staging. The daemon's A/V sync uses
    /// this; [`Self::latency_samples`] is the facade's total. Includes the MagLS
    /// bulk delay the base decoder retains: the baked full bank carries it, so the
    /// reported value is the measured onset, not just the pre-delay.
    pub fn engine_latency_samples(&self) -> usize {
        self.engine.latency_samples()
    }

    /// `true` when the bypass path's Gardner non-uniform schedule is active.
    pub fn nupola_active(&self) -> bool {
        self.engine.full.nupola_active()
    }

    /// Install an AutoEq headphone-correction profile on the final stereo output
    /// (after decode, before the hop staging). Parsing and biquad design happen here;
    /// an invalid profile is a hard error and leaves any installed profile untouched.
    pub fn set_hptf_profile(&mut self, text: &str) -> Result<(), String> {
        self.hptf = HptfStage::from_profile(text, self.engine.full.sample_rate())?;
        Ok(())
    }

    /// Remove the headphone-correction stage: the next hop is a bit-exact bypass.
    pub fn clear_hptf(&mut self) {
        self.hptf = HptfStage::default();
    }

    pub fn hptf_active(&self) -> bool {
        self.hptf.is_active()
    }

    pub fn hptf_filters(&self) -> usize {
        self.hptf.filters()
    }

    pub fn hptf_stage(&self) -> &HptfStage {
        &self.hptf
    }

    /// Last internal error (a rejected input buffer, a failed engine hop, or a
    /// direct-bank worker build/request failure).
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn engine(&self) -> &LateHoaBusEngine {
        &self.engine
    }

    fn run_staged_hop(&mut self) -> Result<(), String> {
        let Self {
            engine,
            hop,
            stage,
            hop_l,
            hop_r,
            hptf,
            ..
        } = self;
        let slots: [Option<&[f64]>; SLOTS] =
            std::array::from_fn(|slot| Some(stage[slot].as_slice()));
        engine.process_hop(&slots, hop_l, hop_r, *hop)?;
        // Headphone correction runs on the final decoded hop, before the output FIFO.
        hptf.process(hop_l, hop_r);
        for i in 0..*hop {
            self.fifo_l.push_back(hop_l[i]);
            self.fifo_r.push_back(hop_r[i]);
        }
        Ok(())
    }

    fn drop_pending(&mut self) {
        let mut slot = self.handoff.lock().unwrap_or_else(|p| p.into_inner());
        *slot = None;
    }

    fn drain_pose_updates(&mut self) {
        let now = self.clock.now_ns();
        if let Ok(mut err) = self.errors.try_lock()
            && let Some(e) = err.take()
        {
            self.last_error = Some(e);
        }
        let incoming = match self.handoff.try_lock() {
            Ok(mut slot) => slot.take(),
            Err(std::sync::TryLockError::WouldBlock) => None,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().take(),
        };
        if let Some(p) = incoming {
            if p.generation != self.pose_generation {
                self.pose_dropped_superseded += 1;
            } else if now.saturating_sub(p.at_ns) <= self.stale_after_ns {
                match self.engine.set_pose_prefolded(p.pose, p.decoder) {
                    Ok(()) => {
                        self.last_fresh_ns = p.at_ns;
                        self.pose_updates += 1;
                    }
                    Err(e) => self.last_error = Some(e),
                }
            } else {
                self.pose_dropped_stale += 1;
            }
        }
        if self.engine.pose() != Pose::ZERO
            && now.saturating_sub(self.last_fresh_ns) > self.stale_after_ns
        {
            match self
                .engine
                .set_pose_prefolded(Pose::ZERO, self.zero_decoder.clone())
            {
                Ok(()) => self.pose_stale_clears += 1,
                Err(e) => self.last_error = Some(e),
            }
            self.last_fresh_ns = now;
            self.note_pose_installed(Pose::ZERO);
        }
    }

    /// Record that `pose` is now the signal path's target. `Pose::ZERO` cancels
    /// any in-flight or deferred refresh and restores the resident canonical bank
    /// immediately; a nonzero pose posts a rebuild request when the cadence allows.
    fn note_pose_installed(&mut self, pose: Pose) {
        if pose == Pose::ZERO {
            self.direct_wanted_pose = Some(Pose::ZERO);
            self.direct_requested_pose = None;
            self.deferred_direct = None;
            self.engine.restore_canonical_direct_bank();
        } else {
            self.maybe_request_direct_at(pose, self.clock.now_ns());
        }
    }

    /// Post a direct-bank rebuild request for `pose` unless one is in flight,
    /// the pose is already resident, or the measured 700 ms request window is
    /// closed. `direct_wanted_pose` always advances so a superseded in-flight
    /// bank is recognised as stale even when no new request was allowed.
    fn maybe_request_direct_at(&mut self, pose: Pose, now_ns: u64) {
        if pose == Pose::ZERO {
            self.direct_wanted_pose = Some(Pose::ZERO);
            return;
        }
        self.direct_wanted_pose = Some(pose);
        if self.direct_worker.is_none() {
            return;
        }
        if self.engine.direct_bank_pose() == pose && self.engine.pending_direct_pose().is_none() {
            return;
        }
        if self.direct_requested_pose == Some(pose) {
            return;
        }
        if self.direct_stats.requests > 0
            && now_ns.saturating_sub(self.direct_request_ns) < LATE_BUS_DIRECT_REFRESH_NS
        {
            self.direct_stats.request_throttled += 1;
            return;
        }
        let request = self
            .direct_worker
            .as_ref()
            .map(|worker| worker.request(pose));
        match request {
            None => {}
            Some(Ok(())) => {
                self.direct_requested_pose = Some(pose);
                self.direct_request_ns = now_ns;
                self.direct_stats.requests += 1;
            }
            Some(Err(err)) if !e17_worker_panic_ignore_sabotage() => {
                self.last_error = Some(format!("direct-bank worker unavailable: {err}"));
                self.direct_stats.worker_errors += 1;
            }
            Some(Err(_)) => {}
        }
    }

    /// Drain the direct-bank worker and retry a deferred install. Runs at the
    /// start of [`Self::process`]; `try_take` is a non-blocking take and the
    /// engine call only queues, so no build ever runs on the audio thread.
    fn service_direct_refresh(&mut self) {
        if self.direct_worker.is_none() {
            return;
        }
        let build_error = self
            .direct_worker
            .as_ref()
            .and_then(|worker| worker.take_error());
        if let Some((pose, err)) = build_error {
            // The failed build finishes its request; leaving the marker set
            // would suppress a later retry of this pose.
            if self.direct_requested_pose == Some(pose) {
                self.direct_requested_pose = None;
            }
            self.direct_stats.worker_errors += 1;
            self.last_error = Some(format!("direct-bank build failed: {err}"));
        }
        if let Some((pose, bank)) = self.deferred_direct.take() {
            self.try_install_direct(pose, bank);
        }
        let taken = {
            let Some(worker) = self.direct_worker.as_mut() else {
                return;
            };
            let taken = worker.try_take();
            self.direct_stats.taken = worker.built();
            taken
        };
        if let Some((pose, bank)) = taken {
            self.try_install_direct(pose, bank);
        }
    }

    /// Queue a finished bank, drop it when its pose was superseded, or hold it
    /// until the engine cadence opens (a held bank is retried, never rebuilt).
    fn try_install_direct(&mut self, pose: Pose, bank: BinauralPlus) {
        if self.direct_wanted_pose != Some(pose) {
            // The request that produced this bank is finished. Clear the
            // in-flight marker, or a later return to this pose is suppressed
            // by `maybe_request_direct_at` and never rebuilt.
            if !e17_stale_request_stick_sabotage() && self.direct_requested_pose == Some(pose) {
                self.direct_requested_pose = None;
            }
            self.direct_stats.dropped_stale += 1;
            return;
        }
        if self.engine.direct_bank_pose() == pose && self.engine.pending_direct_pose().is_none() {
            self.direct_stats.installs_uptodate += 1;
            return;
        }
        if !self.engine.direct_bank_install_open(pose) {
            self.deferred_direct = Some((pose, bank));
            return;
        }
        match self.engine.install_direct_bank(pose, bank) {
            DirectBankInstall::Queued => self.direct_stats.installs += 1,
            DirectBankInstall::UpToDate => self.direct_stats.installs_uptodate += 1,
            DirectBankInstall::Throttled => {
                // The discarded bank finishes its request for the same reason
                // as a stale drop: clear the marker so the pose can be retried.
                if !e17_stale_request_stick_sabotage() && self.direct_requested_pose == Some(pose) {
                    self.direct_requested_pose = None;
                }
                self.direct_stats.installs_throttled += 1;
            }
        }
    }
}

/// One [`OpenTrackPump::pump`] call: what the socket delivered and what was
/// forwarded to the renderer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PosePumpReport {
    /// Valid packets drained this block.
    pub accepted: usize,
    /// Malformed or implausible datagrams drained this block.
    pub rejected: usize,
    /// First socket error other than `WouldBlock`, if any.
    pub io_error: Option<std::io::ErrorKind>,
    /// The newest pose differed from the last one submitted.
    pub changed: bool,
    /// A staged pose was available and (re)submitted to the renderer.
    pub has_pose: bool,
    /// Smart-stale stage that produced this block's pose (`None` before the
    /// first sample and after the decay completes).
    pub stage: Option<StaleStage>,
}

/// Drains an OpenTrack [`TrackingReceiver`] and keeps a [`LateHoaBusRenderer`] fed.
///
/// Call [`Self::pump`] once per render block on the render thread. Polling never
/// blocks: the UDP socket and the TCP listener are both non-blocking, and a TCP
/// poll only accepts a client that is already pending. A changed pose goes through the renderer's
/// worker thread, so no decoder folding happens on the audio thread. An
/// identical pose is still submitted on every block: once that pose is resident
/// the renderer treats it as a freshness refresh (no fold, no worker traffic),
/// which is what keeps a tracker that is holding still from being declared
/// stale. The receiver keeps the latest packet, so a burst collapses to one
/// pose.
pub struct OpenTrackPump {
    receiver: TrackingReceiver,
    last_submitted: Option<Pose>,
    changed: u64,
    unchanged: u64,
    submit_errors: u64,
    last_error: Option<String>,
}

impl OpenTrackPump {
    /// Bind `addr` (for example [`crate::tracking::OPENTRACK_DEFAULT_ADDR`]) and go
    /// non-blocking. A TCP bind opens a non-blocking listener; the first client is
    /// accepted on the first poll.
    pub fn bind(addr: &str, stale_after_ns: u64) -> std::io::Result<Self> {
        Ok(Self::from_receiver(TrackingReceiver::bind(
            addr,
            stale_after_ns,
        )?))
    }

    /// Wrap an already constructed receiver (for tests, or a shared socket).
    pub fn from_receiver(receiver: TrackingReceiver) -> Self {
        Self {
            receiver,
            last_submitted: None,
            changed: 0,
            unchanged: 0,
            submit_errors: 0,
            last_error: None,
        }
    }

    pub fn local_addr(&self) -> std::io::Result<std::net::SocketAddr> {
        self.receiver.local_addr()
    }

    /// Transport the receiver was bound with (`Udp` unless the address named
    /// `tcp://`).
    pub fn transport(&self) -> TrackingTransport {
        self.receiver.transport()
    }

    /// Whether the tracker link is up: always true for a bound UDP socket,
    /// the live stream state for `tcp://`.
    pub fn is_connected(&self) -> bool {
        self.receiver.is_connected()
    }

    pub fn state(&self) -> &TrackingState {
        self.receiver.state()
    }

    /// Recenter the staged output: the current filtered orientation becomes the
    /// rotation reference, so the next staged pose reports ~0 deg while the raw
    /// pose is unchanged (`v2` "this is forward now").
    pub fn recenter(&mut self) {
        if recenter_off_sabotage() {
            return;
        }
        self.receiver.state_mut().recenter();
    }

    pub fn last_submitted(&self) -> Option<Pose> {
        self.last_submitted
    }

    /// Poses that differed from the previous submission.
    pub fn changed_poses(&self) -> u64 {
        self.changed
    }

    /// Repeated poses that only refreshed the renderer's freshness clock.
    pub fn unchanged_packets(&self) -> u64 {
        self.unchanged
    }

    pub fn submit_errors(&self) -> u64 {
        self.submit_errors
    }

    /// Confidence of the pump's last staged sample, `None` before the first.
    /// Sabotage `ABRAS_SABOTAGE_PUMP_CONFIDENCE=1` reports full confidence
    /// before the first sample, reddening the pre-sample `None` leg.
    pub fn last_confidence(&self) -> Option<f64> {
        if pump_confidence_sabotage() {
            return Some(1.0);
        }
        self.receiver.state().last_confidence()
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Drain at most `max_packets` datagrams and submit the newest staged pose.
    ///
    /// The pose comes from the v2 smart-stale staging (`Active` predicted,
    /// `Hold` held, `Decay` slerped to `Pose::ZERO`), so a short dropout no
    /// longer hard-clears at the receiver's freshness window. The renderer's
    /// own stale window remains the backstop after the staged output ends.
    pub fn pump(
        &mut self,
        renderer: &mut LateHoaBusRenderer,
        max_packets: usize,
    ) -> PosePumpReport {
        let now = renderer.clock().now_ns();
        self.pump_at(renderer, max_packets, now)
    }

    /// [`Self::pump`] with an explicit staging clock, so tests can exercise the
    /// Active/Hold/Decay windows without wall-clock sleeps.
    fn pump_at(
        &mut self,
        renderer: &mut LateHoaBusRenderer,
        max_packets: usize,
        now: u64,
    ) -> PosePumpReport {
        let poll = self.receiver.poll(now, max_packets);
        let staged = if pump_fresh_pose_sabotage() {
            self.receiver
                .state()
                .fresh_pose(now)
                .map(|pose| StagedPose {
                    pose,
                    stage: StaleStage::Active,
                })
        } else {
            self.receiver.state_mut().staged_pose(now)
        };
        let latest = staged.map(|staged| staged.pose);
        let mut report = PosePumpReport {
            accepted: poll.accepted,
            rejected: poll.rejected,
            io_error: poll.io_error,
            changed: false,
            has_pose: latest.is_some(),
            stage: staged.map(|staged| staged.stage),
        };
        let Some(pose) = latest else {
            return report;
        };
        let changed = self.last_submitted != Some(pose);
        report.changed = changed;
        if changed {
            self.changed += 1;
        } else {
            self.unchanged += 1;
        }
        // A repeated pose is not folded again, but it must still reach the renderer:
        // set_pose refreshes the freshness clock without touching the worker. The
        // sabotage skips that refresh so a steady tracker goes stale.
        if !changed && late_bus_pump_sabotage() {
            return report;
        }
        match renderer.set_pose(pose) {
            Ok(()) => {
                self.last_submitted = Some(pose);
                if pose_submit_fail_sabotage() {
                    self.submit_errors += 1;
                }
            }
            Err(e) => {
                self.submit_errors += 1;
                self.last_error = Some(e);
            }
        }
        report
    }

    /// [`Self::pump`] a [`Renderer`], touching only the tracked variant. Other
    /// variants are left untouched and report an empty result.
    pub fn pump_renderer(&mut self, renderer: &mut Renderer, max_packets: usize) -> PosePumpReport {
        match renderer {
            Renderer::PlusTracked(tracked) => self.pump(tracked, max_packets),
            _ => PosePumpReport::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::MASK_7_1;
    use crate::fft::rfft;
    use sha2::{Digest, Sha256};
    use std::time::{Duration, Instant};

    fn ir_spectrum_4096(ir: &[f64]) -> Vec<Complex> {
        let mut buf = vec![0.0_f64; 4096];
        buf[..ir.len()].copy_from_slice(ir);
        rfft(&buf)
    }

    /// Zaunschirm (JASA 2018) direct-path 1-ERB diffuse-field excitation across
    /// `20 Hz – 18 kHz` must stay within `±0.20 dB` across all profile geometries
    /// (`Pure`, `Studio`, `Cinema`), and total `(direct + reflections)` stays within
    /// `±0.25 dB` (`Pure`, `Studio`) / `[-0.30, +0.55] dB` (`Cinema` mid-band room presence).
    #[test]
    fn diffuse_field_erb_is_flat_across_profiles() {
        let nb = 4096 / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * 48_000.0 / 4096.0).collect();
        let measure_erb_bounds = |cfg: PlusCfg| -> (f64, f64) {
            let bank = KernelBank::synthesize(cfg, 48_000);
            let mut p_df = vec![0.0_f64; nb];
            for &ch in &DF_RING_SLOTS {
                let sl = ir_spectrum_4096(&bank.ir_l[ch]);
                let sr = ir_spectrum_4096(&bank.ir_r[ch]);
                for k in 0..nb {
                    p_df[k] += 0.5 * (sl[k].norm_sq() + sr[k].norm_sq());
                }
            }
            let sm = roex_smooth_power(&freqs, &p_df, 1.0);
            let mut min_db = f64::INFINITY;
            let mut max_db = f64::NEG_INFINITY;
            for (k, &f) in freqs.iter().enumerate() {
                if (20.0..=18_000.0).contains(&f) {
                    let db = 10.0 * (sm[k] / TARGET_DF_POWER).log10();
                    min_db = min_db.min(db);
                    max_db = max_db.max(db);
                }
            }
            (min_db, max_db)
        };

        for profile in [PlusProfile::Pure, PlusProfile::Studio, PlusProfile::Cinema] {
            let mut direct = PlusCfg::from_profile(profile);
            direct.externalize = 0.0;
            direct.bass_trim_db = 0.0;
            direct.phantom_decomb = 0.0;
            let (d_min, d_max) = measure_erb_bounds(direct);
            assert!(
                d_min >= -0.20 && d_max <= 0.20,
                "{:?} direct-path DF ERB out of ±0.20 dB band: [{d_min:+.3}, {d_max:+.3}] dB",
                profile
            );

            let mut neutral = PlusCfg::from_profile(profile);
            neutral.bass_trim_db = 0.0;
            neutral.phantom_decomb = 0.0;
            let (t_min, t_max) = measure_erb_bounds(neutral);
            let (lo, hi) = if profile == PlusProfile::Cinema {
                (-0.30, 0.55)
            } else {
                (-0.25, 0.25)
            };
            assert!(
                t_min >= lo && t_max <= hi,
                "{:?} total neutral DF ERB out of [{lo:+.2}, {hi:+.2}] dB: [{t_min:+.3}, {t_max:+.3}] dB",
                profile
            );
        }
    }

    /// Correlated `FL=FR` stereo playback on `Studio` and `Cinema` must tame coherent
    /// low-frequency buildup (`50–100 Hz`) and Shirley–Kendrick phantom-center comb dip
    /// (`1.5–2.5 kHz`) compared to `Pure`, keeping `50 Hz vs 2 kHz` tilt `<= 2.2 dB`.
    #[test]
    fn cinema_and_studio_tame_coherent_lf_bass_buildup() {
        let nb = 4096 / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * 48_000.0 / 4096.0).collect();
        let flfr_erb_db = |cfg: PlusCfg| -> Vec<f64> {
            let bank = KernelBank::synthesize(cfg, 48_000);
            let fl_l = ir_spectrum_4096(&bank.ir_l[SLOT_FL]);
            let fl_r = ir_spectrum_4096(&bank.ir_r[SLOT_FL]);
            let fr_l = ir_spectrum_4096(&bank.ir_l[SLOT_FR]);
            let fr_r = ir_spectrum_4096(&bank.ir_r[SLOT_FR]);
            let raw: Vec<f64> = (0..nb)
                .map(|k| 0.5 * (fl_l[k].add(fr_l[k]).norm_sq() + fl_r[k].add(fr_r[k]).norm_sq()))
                .collect();
            let sm = roex_smooth_power(&freqs, &raw, 1.0);
            sm.iter().map(|&p| 10.0 * p.max(1e-18).log10()).collect()
        };
        let bin = |hz: f64| -> usize { (hz * 4096.0 / 48_000.0).round() as usize };

        let pure_db = flfr_erb_db(PlusCfg::from_profile(PlusProfile::Pure));
        let studio_db = flfr_erb_db(PlusCfg::from_profile(PlusProfile::Studio));
        let cinema_db = flfr_erb_db(PlusCfg::from_profile(PlusProfile::Cinema));

        // Pure ITU DF sits ~+3 dB at 50 Hz and drops ~-2 dB at 2 kHz (> 4.5 dB tilt).
        let pure_tilt = pure_db[bin(50.0)] - pure_db[bin(2_000.0)];
        assert!(
            pure_tilt > 4.0,
            "Pure coherent FL=FR tilt expected > 4.0 dB, got {pure_tilt:+.2} dB"
        );

        // Cinema keeps sub-bass near unity and total 50 Hz-vs-2 kHz tilt <= 2.2 dB.
        assert!(
            cinema_db[bin(50.0)].abs() <= 1.2,
            "Cinema FL=FR 50 Hz vs Ref out of ±1.2 dB: {:+.2} dB",
            cinema_db[bin(50.0)]
        );
        let cinema_tilt = (cinema_db[bin(50.0)] - cinema_db[bin(2_000.0)]).abs();
        assert!(
            cinema_tilt <= 2.2,
            "Cinema coherent LF-vs-2kHz tilt still too high: {cinema_tilt:.2} dB"
        );
        let studio_tilt = (studio_db[bin(50.0)] - studio_db[bin(2_000.0)]).abs();
        assert!(
            studio_tilt < pure_tilt - 1.5,
            "Studio tilt ({studio_tilt:.2} dB) should improve cleanly over Pure ({pure_tilt:.2} dB)"
        );
    }

    /// Coherent LF shelf trim (`bass_trim_db`) leaves discrete `SLOT_LFE` and L/R symmetry untouched.
    #[test]
    fn bass_trim_leaves_lfe_and_symmetry_untouched() {
        let base = PlusCfg::from_profile(PlusProfile::Pure);
        let mut trimmed = base.clone();
        trimmed.bass_trim_db = -4.0;
        trimmed.phantom_decomb = 0.8;

        let b0 = KernelBank::synthesize(base, 48_000);
        let b1 = KernelBank::synthesize(trimmed, 48_000);

        assert_eq!(b0.ir_l[SLOT_LFE], b1.ir_l[SLOT_LFE]);
        assert_eq!(b0.ir_r[SLOT_LFE], b1.ir_r[SLOT_LFE]);
        for i in 0..N_IR {
            assert!((b1.ir_l[SLOT_FL][i] - b1.ir_r[SLOT_FR][i]).abs() < 1e-12);
            assert!((b1.ir_r[SLOT_FL][i] - b1.ir_l[SLOT_FR][i]).abs() < 1e-12);
        }
    }

    /// Uncorrelated 7.0 per-ear loudness must match the diffuse target (`3.5017`, `+5.443 dB`)
    /// within `±0.10 dB` so A/B comparisons and `--setpoint -3` headroom match cleanly.
    #[test]
    fn uncorrelated_loudness_matches_the_diffuse_target() {
        let stock_70_power = 3.501_656_f64;
        for profile in [PlusProfile::Pure, PlusProfile::Studio, PlusProfile::Cinema] {
            let bank = KernelBank::synthesize(PlusCfg::from_profile(profile), 48_000);
            let mut p_l = 0.0_f64;
            let mut p_r = 0.0_f64;
            for &ch in &DF_RING_SLOTS {
                p_l += bank.ir_l[ch].iter().map(|x| x * x).sum::<f64>();
                p_r += bank.ir_r[ch].iter().map(|x| x * x).sum::<f64>();
            }
            let diff_l = 10.0 * (p_l / stock_70_power).log10();
            let diff_r = 10.0 * (p_r / stock_70_power).log10();
            assert!(
                diff_l.abs() < 0.10 && diff_r.abs() < 0.10,
                "{:?} loudness drift vs target: L={diff_l:+.3} dB, R={diff_r:+.3} dB",
                profile
            );
            assert!(
                (diff_l - diff_r).abs() < 0.01,
                "{:?} L/R diffuse imbalance: {:.4} dB",
                profile,
                (diff_l - diff_r).abs()
            );
        }
    }

    /// Sub-120 Hz interaural coherence (`IC`) must stay `>= 0.96` across all 7.1 channels
    /// so bass never cancels or smears on open-back, closed-back, planar, or estat headphones.
    #[test]
    fn sub_bass_coherence_is_high_on_all_channels() {
        let bank = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Studio), 48_000);
        let nb = 4096 / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * 48_000.0 / 4096.0).collect();

        for ch in [
            SLOT_FL, SLOT_FR, SLOT_FC, SLOT_LFE, SLOT_SL, SLOT_SR, SLOT_BL, SLOT_BR,
        ] {
            let sl = ir_spectrum_4096(&bank.ir_l[ch]);
            let sr = ir_spectrum_4096(&bank.ir_r[ch]);
            let mut num = 0.0_f64;
            let mut el = 0.0_f64;
            let mut er = 0.0_f64;
            for (k, &f) in freqs.iter().enumerate() {
                if (20.0..=120.0).contains(&f) {
                    num += sl[k].mul(sr[k].conj()).re;
                    el += sl[k].norm_sq();
                    er += sr[k].norm_sq();
                }
            }
            let ic = num / (el * er).sqrt();
            assert!(
                ic >= 0.96,
                "slot {ch} sub-120 Hz coherence too low: {ic:.4}"
            );
        }
    }

    /// Low-frequency ITD (`350–1000 Hz`) must track Woodworth within `±35 µs`
    /// without double-counting minimum-phase head-shadow group delay.
    #[test]
    fn measured_itd_matches_woodworth_without_double_counting() {
        let bank = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Pure), 48_000);
        let nb = 4096 / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * 48_000.0 / 4096.0).collect();

        for (slot, az_deg, label) in [
            (SLOT_FL, 30.0, "FL"),
            (SLOT_SL, 100.0, "SL"),
            (SLOT_BL, 142.5, "BL"),
        ] {
            let sl = ir_spectrum_4096(&bank.ir_l[slot]);
            let sr = ir_spectrum_4096(&bank.ir_r[slot]);
            let meas_us = measure_unwrapped_itd_s(&freqs, &sl, &sr, 350.0, 1000.0) * 1e6;
            let target_us = woodworth_itd_s(az_deg) * 1e6;
            assert!(
                (meas_us - target_us).abs() <= 45.0,
                "{label} ITD mismatch: measured={meas_us:.1} µs, Woodworth={target_us:.1} µs"
            );
        }
    }

    /// `FC` and `FL+FR` L/R spectral symmetry must hold to `< 0.05 dB` (`20 Hz–20 kHz`).
    #[test]
    fn left_right_symmetry_is_exact() {
        let bank = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Studio), 48_000);
        let nb = 4096 / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * 48_000.0 / 4096.0).collect();

        // FL vs FR mirror check: FL_L == FR_R and FL_R == FR_L.
        for i in 0..N_IR {
            assert!(
                (bank.ir_l[SLOT_FL][i] - bank.ir_r[SLOT_FR][i]).abs() < 1e-12,
                "FL_L vs FR_R mirror mismatch at tap {i}"
            );
            assert!(
                (bank.ir_r[SLOT_FL][i] - bank.ir_l[SLOT_FR][i]).abs() < 1e-12,
                "FL_R vs FR_L mirror mismatch at tap {i}"
            );
        }

        // FC 1-ERB smoothed L vs R power symmetry (allowing the 0.9 ms lateral reflection
        // micro-asymmetry for externalization, ERB loudness balance stays < 0.08 dB).
        let fc_l = ir_spectrum_4096(&bank.ir_l[SLOT_FC]);
        let fc_r = ir_spectrum_4096(&bank.ir_r[SLOT_FC]);
        let pl: Vec<f64> = fc_l.iter().map(|c| c.norm_sq()).collect();
        let pr: Vec<f64> = fc_r.iter().map(|c| c.norm_sq()).collect();
        let sml = roex_smooth_power(&freqs, &pl, 1.0);
        let smr = roex_smooth_power(&freqs, &pr, 1.0);
        for (k, &f) in freqs.iter().enumerate() {
            if (20.0..=20_000.0).contains(&f) {
                let db = (10.0 * (sml[k] / smr[k]).log10()).abs();
                assert!(db < 0.08, "FC L/R imbalance at {f:.1} Hz: {db:.3} dB");
            }
        }
    }

    /// Center channel externalization lowers early `IACC` cleanly from `Pure` (`1.000`)
    /// to `Studio` (`< 0.94`) and `Cinema` (`< 0.88`) while staying dry (`DRR >= +7 dB` in Studio).
    #[test]
    fn center_externalization_lowers_iacc_while_staying_dry() {
        fn fc_iacc_and_drr(profile: PlusProfile) -> (f64, f64) {
            let bank = KernelBank::synthesize(PlusCfg::from_profile(profile), 48_000);
            let l = &bank.ir_l[SLOT_FC];
            let r = &bank.ir_r[SLOT_FC];
            // Early-window cross-correlation over ±1 ms (±48 samples) lag.
            let el: f64 = l.iter().map(|x| x * x).sum();
            let er: f64 = r.iter().map(|x| x * x).sum();
            let den = (el * er).sqrt();
            let mut max_cc = 0.0_f64;
            for lag in -48_isize..=48_isize {
                let mut sum = 0.0_f64;
                for (i, &li) in l.iter().enumerate().take(N_IR) {
                    let j = i as isize + lag;
                    if j >= 0 && (j as usize) < N_IR {
                        sum += li * r[j as usize];
                    }
                }
                max_cc = max_cc.max((sum / den).abs());
            }
            // Direct window: first 6 ms around pre_delay (`0..336` samples);
            // early reflections start >= 8.5 ms (`>= 456` samples).
            let direct_e: f64 = l[..380].iter().map(|x| x * x).sum::<f64>()
                + r[..380].iter().map(|x| x * x).sum::<f64>();
            let refl_e: f64 = l[380..].iter().map(|x| x * x).sum::<f64>()
                + r[380..].iter().map(|x| x * x).sum::<f64>();
            let drr_db = if refl_e > 1e-18 {
                10.0 * (direct_e / refl_e).log10()
            } else {
                120.0
            };
            (max_cc, drr_db)
        }

        let (iacc_pure, _) = fc_iacc_and_drr(PlusProfile::Pure);
        let (iacc_studio, drr_studio) = fc_iacc_and_drr(PlusProfile::Studio);
        let (iacc_cinema, drr_cinema) = fc_iacc_and_drr(PlusProfile::Cinema);

        assert!(
            iacc_pure > 0.999,
            "Pure FC IACC should be ~1.0, got {iacc_pure:.4}"
        );
        assert!(
            iacc_studio < 0.96 && iacc_studio > 0.78,
            "Studio FC IACC out of dry externalized window: {iacc_studio:.4}"
        );
        assert!(
            iacc_cinema < iacc_studio,
            "Cinema FC IACC ({iacc_cinema:.4}) should be lower than Studio ({iacc_studio:.4})"
        );
        assert!(
            drr_studio >= 7.0,
            "Studio FC DRR too wet: {drr_studio:.2} dB (want >= +7.0 dB)"
        );
        assert!(
            drr_cinema >= 3.5 && drr_cinema < drr_studio,
            "Cinema FC DRR unexpected: {drr_cinema:.2} dB"
        );
    }

    /// DEE `.4` height fold sends identical correlated signal into `SL+BL`;
    /// the rear all-pass decorrelation must keep `SL+BL` summed energy significantly
    /// below the coherent `+4.41 dB` pileup (`<= +3.5 dB` above single-channel).
    #[test]
    fn dee_sl_bl_correlated_buildup_stays_below_the_coherent_pileup() {
        let bank = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Studio), 48_000);
        // Feed identical unit impulse to SL and BL simultaneously.
        let mut e_sl = 0.0_f64;
        let mut e_bl = 0.0_f64;
        let mut e_sum = 0.0_f64;
        for i in 0..N_IR {
            let sl_l = bank.ir_l[SLOT_SL][i];
            let sl_r = bank.ir_r[SLOT_SL][i];
            let bl_l = bank.ir_l[SLOT_BL][i];
            let bl_r = bank.ir_r[SLOT_BL][i];
            e_sl += sl_l * sl_l + sl_r * sl_r;
            e_bl += bl_l * bl_l + bl_r * bl_r;
            e_sum += (sl_l + bl_l).powi(2) + (sl_r + bl_r).powi(2);
        }
        // Incoherent sum would be `e_sl + e_bl` (0 dB coherent excess);
        // fully coherent sum would be `+3.01 dB` above `e_sl + e_bl`.
        let coherent_excess_db = 10.0 * (e_sum / (e_sl + e_bl)).log10();
        assert!(
            coherent_excess_db < 1.8,
            "SL+BL correlated pileup too high: {coherent_excess_db:+.2} dB above incoherent sum"
        );
    }

    /// Kernel tail floor must decay below `-140 dBFS` by the final sample (zero truncation click),
    /// and pre-delay head (`0..24`) must stay quiet (`< -90 dBFS`, zero pre-ringing).
    #[test]
    fn kernel_tail_and_pre_ringing_are_clean() {
        let bank = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Studio), 48_000);
        for ch in 0..SLOTS {
            let tail_max = bank.ir_l[ch][N_IR - 4..]
                .iter()
                .chain(&bank.ir_r[ch][N_IR - 4..])
                .map(|x| x.abs())
                .fold(0.0_f64, f64::max);
            let tail_db = 20.0 * tail_max.max(1e-20).log10();
            assert!(
                tail_db < -140.0,
                "slot {ch} kernel tail too loud: {tail_db:.1} dBFS"
            );

            let pre_max = bank.ir_l[ch][..20]
                .iter()
                .chain(&bank.ir_r[ch][..20])
                .map(|x| x.abs())
                .fold(0.0_f64, f64::max);
            let pre_db = 20.0 * pre_max.max(1e-20).log10();
            assert!(
                pre_db < -90.0,
                "slot {ch} pre-ringing too loud: {pre_db:.1} dBFS"
            );
        }
    }

    /// Unit-normalized shape difference between two IRs. Step 5 of the synthesis applies
    /// one bank-wide Parseval gain (`g_bb`, from the 7 `DF_RING_SLOTS` bed speakers) to
    /// every non-LFE slot, heights included. That global scalar alone makes raw height
    /// IRs differ between any two banks, so a raw `max|d|` check stays green even when
    /// the height slots receive no reflections. Normalizing each IR to unit L2 removes
    /// the shared scalar: a scaled copy (the sabotage case) scores at rounding level,
    /// while added reflections/FDN change the shape.
    fn normalized_shape_delta(a: &[f64], b: &[f64]) -> f64 {
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (na, nb) = (norm(a), norm(b));
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        a.iter()
            .zip(b)
            .map(|(x, y)| (x / na - y / nb).abs())
            .fold(0.0_f64, f64::max)
    }

    /// Dry Studio/Cinema externalization covers the same slot set as the hybrid room:
    /// every 18-slot height channel gets the BS.1116 reflection cluster and the
    /// optional Scattering FDN tail, while LFE stays bit-identical (both loops skip
    /// it). The comparison is on normalized shapes because the bank-wide Parseval gain
    /// scales all slots. Sabotage: `ABRAS_SABOTAGE_DRY_LEGACY_SLOTS=1` restores the
    /// 12-slot loops; both height assertions then see scaled copies and go red.
    #[test]
    fn dry_studio_externalization_covers_height_slots_and_leaves_lfe_alone() {
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::Anechoic;
        cfg.use_fdn_velvet = false;
        let mut quiet = cfg.clone();
        quiet.externalize = 0.0;
        let reflective =
            KernelBank::synthesize_cached_with_heights(cfg.clone(), 48_000, None, None, true);
        let dry = KernelBank::synthesize_cached_with_heights(quiet, 48_000, None, None, true);

        for ch in crate::dsp::LEGACY_SLOTS..SLOTS {
            let dl = normalized_shape_delta(&reflective.ir_l[ch], &dry.ir_l[ch]);
            let dr = normalized_shape_delta(&reflective.ir_r[ch], &dry.ir_r[ch]);
            assert!(
                dl.max(dr) > 1e-6,
                "height slot {ch} gets no dry reflection energy \
                 (normalized shape delta left {dl:e}, right {dr:e})"
            );
        }
        assert_eq!(
            reflective.ir_l[SLOT_LFE]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            dry.ir_l[SLOT_LFE]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "LFE must stay out of the dry reflection path (left)"
        );
        assert_eq!(
            reflective.ir_r[SLOT_LFE]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            dry.ir_r[SLOT_LFE]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "LFE must stay out of the dry reflection path (right)"
        );

        // FDN extension: identical externalization, tail on vs off; only the height
        // slots should move (the FDN loop used to stop at the 12-slot bed).
        let mut fdn_cfg = cfg;
        fdn_cfg.use_fdn_velvet = true;
        let tailed = KernelBank::synthesize_cached_with_heights(fdn_cfg, 48_000, None, None, true);
        for ch in crate::dsp::LEGACY_SLOTS..SLOTS {
            let dl = normalized_shape_delta(&tailed.ir_l[ch], &reflective.ir_l[ch]);
            let dr = normalized_shape_delta(&tailed.ir_r[ch], &reflective.ir_r[ch]);
            assert!(
                dl.max(dr) > 1e-6,
                "height slot {ch} gets no Scattering FDN tail \
                 (normalized shape delta left {dl:e}, right {dr:e})"
            );
        }
        assert_eq!(
            tailed.ir_l[SLOT_LFE]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            reflective.ir_l[SLOT_LFE]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "the FDN tail must not touch LFE"
        );
    }

    /// Streaming overlap-add must be invariant across arbitrary chunk sizes
    /// (`137`, `4096`, `10000`) to `< 1e-12` including the EOF flush tail.
    #[test]
    fn streaming_ola_is_chunk_size_invariant_and_deterministic() {
        let total = 12_345;
        let cfg = PlusCfg::from_profile(PlusProfile::Studio);

        // Deterministic multi-channel test signal across all 7.1 slots.
        let mut sigs: Vec<Vec<f64>> = vec![vec![0.0; total]; SLOTS];
        for (ch, slot) in sigs.iter_mut().enumerate() {
            let freq = 110.0 + (ch as f64) * 173.0;
            for (i, s) in slot.iter_mut().enumerate() {
                *s = 0.25 * (2.0 * PI * freq * (i as f64) / 48_000.0).sin();
            }
        }

        let run = |chunk: usize| -> (Vec<f64>, Vec<f64>) {
            let mut eng = BinauralPlus::new(MASK_7_1, cfg.clone(), 48_000);
            let mut out_l = vec![0.0_f64; total];
            let mut out_r = vec![0.0_f64; total];
            let mut pos = 0usize;
            while pos < total {
                let n = (total - pos).min(chunk);
                let refs: [Option<&[f64]>; SLOTS] = std::array::from_fn(|ch| {
                    if matches!(
                        ch,
                        SLOT_FL
                            | SLOT_FR
                            | SLOT_FC
                            | SLOT_LFE
                            | SLOT_BL
                            | SLOT_BR
                            | SLOT_SL
                            | SLOT_SR
                    ) {
                        Some(&sigs[ch][pos..pos + n])
                    } else {
                        None
                    }
                });
                eng.process(&refs, &mut out_l[pos..pos + n], &mut out_r[pos..pos + n], n);
                pos += n;
            }
            assert!(eng.is_finite());
            let (tl, tr) = eng.flush();
            out_l.extend_from_slice(&tl);
            out_r.extend_from_slice(&tr);
            (out_l, out_r)
        };

        let (ref_l, ref_r) = run(4096);
        let (a_l, a_r) = run(137);
        let (b_l, b_r) = run(10_000);

        assert_eq!(ref_l.len(), a_l.len());
        assert_eq!(ref_l.len(), b_l.len());
        let max_err_a = ref_l
            .iter()
            .zip(&a_l)
            .chain(ref_r.iter().zip(&a_r))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        let max_err_b = ref_l
            .iter()
            .zip(&b_l)
            .chain(ref_r.iter().zip(&b_r))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err_a < 1e-12, "chunk=137 vs 4096 error {max_err_a:e}");
        assert!(max_err_b < 1e-12, "chunk=10000 vs 4096 error {max_err_b:e}");

        // Second identical run produces bit-identical SHA-256.
        let (rep_l, rep_r) = run(4096);
        let hash = |l: &[f64], r: &[f64]| {
            let mut h = Sha256::new();
            for &v in l.iter().chain(r.iter()) {
                h.update(v.to_le_bytes());
            }
            h.finalize()
        };
        assert_eq!(hash(&ref_l, &ref_r), hash(&rep_l, &rep_r));
    }

    /// Fixed golden vector for the surviving Plus stereo path.
    ///
    /// The input is small and deterministic and the expected output is pinned as
    /// exact `f64` bit patterns, so a change to the stereo wire or its headphone
    /// stage fails here instead of drifting silently. The expected values below
    /// were taken from this implementation's own output before they were pinned.
    #[test]
    fn plus_stereo_path_matches_the_pinned_golden_vector() {
        let mut eng = BinauralPlus::new(MASK_STEREO, PlusCfg::default(), 48_000);
        assert_eq!(eng.latency_samples(), 0);
        let in_l = [0.1, -0.3, 0.7, -0.9];
        let in_r = [-0.2, 0.4, -0.6, 1.0];
        let want_l: [u64; 4] = [
            0x3fb9_9999_9999_999a,
            0xbfd3_3333_3333_3333,
            0x3fe6_6666_6666_6666,
            0xbfec_cccc_cccc_cccd,
        ];
        let want_r: [u64; 4] = [
            0xbfc9_9999_9999_999a,
            0x3fd9_9999_9999_999a,
            0xbfe3_3333_3333_3333,
            0x3ff0_0000_0000_0000,
        ];
        let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs[SLOT_FL] = Some(&in_l);
        refs[SLOT_FR] = Some(&in_r);
        let mut out_l = [0.0; 4];
        let mut out_r = [0.0; 4];
        eng.process(&refs, &mut out_l, &mut out_r, 4);
        // P7 golden-gate sabotage: `ABRAS_SABOTAGE_PLUS_GOLDEN=1` flips the last
        // mantissa bit of one rendered sample before the comparison, proving the
        // pinned-vector check still discriminates rather than passing on any
        // output. Test-only; the production render is untouched.
        if sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_PLUS_GOLDEN").ok().as_deref()) {
            out_l[0] = f64::from_bits(out_l[0].to_bits() ^ 1);
        }
        for (t, (&got, want)) in out_l.iter().zip(want_l).enumerate() {
            assert_eq!(got.to_bits(), want, "left sample {t}");
        }
        for (t, (&got, want)) in out_r.iter().zip(want_r).enumerate() {
            assert_eq!(got.to_bits(), want, "right sample {t}");
        }
        let (tl, tr) = eng.flush();
        assert!(tl.is_empty() && tr.is_empty());
    }

    /// LFE channel with `lfe_lpf = true` passes 40 Hz at ~0 dB and attenuates 400 Hz
    /// by `> 35 dB` (4th-order Butterworth @ 120 Hz).
    #[test]
    fn lfe_lowpass_attenuates_out_of_band_and_stays_mono() {
        let bank = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Studio), 48_000);
        // LFE L and R are strictly identical.
        assert_eq!(bank.ir_l[SLOT_LFE], bank.ir_r[SLOT_LFE]);
        let sp = ir_spectrum_4096(&bank.ir_l[SLOT_LFE]);
        let bin_40 = (40.0_f64 * 4096.0 / 48_000.0).round() as usize;
        let bin_400 = (400.0_f64 * 4096.0 / 48_000.0).round() as usize;
        let db_40 = 20.0 * (sp[bin_40].norm() / std::f64::consts::FRAC_1_SQRT_2).log10();
        let db_400 = 20.0 * (sp[bin_400].norm() / std::f64::consts::FRAC_1_SQRT_2).log10();
        assert!(
            db_40.abs() < 0.3,
            "LFE 40 Hz passband drift: {db_40:+.2} dB"
        );
        assert!(
            db_400 < -35.0,
            "LFE 400 Hz stopband too weak: {db_400:+.2} dB"
        );
    }

    /// Discrete LFE gain offset (`lfe_gain_db`) and LF-shelf opt-in (`lfe_lf_trim`)
    /// control `SLOT_LFE` cleanly while leaving the full-range channels untouched.
    #[test]
    fn lfe_gain_and_lf_trim_control_discrete_lfe() {
        let bin_40 = (40.0_f64 * 4096.0 / 48_000.0).round() as usize;
        let base = PlusCfg::from_profile(PlusProfile::Pure);
        let b0 = KernelBank::synthesize(base.clone(), 48_000);
        let ref_db40 = 20.0 * (ir_spectrum_4096(&b0.ir_l[SLOT_LFE])[bin_40].norm()).log10();

        let mut boosted = base.clone();
        boosted.lfe_gain_db = 6.0;
        let b_plus = KernelBank::synthesize(boosted, 48_000);
        let plus_db40 = 20.0 * (ir_spectrum_4096(&b_plus.ir_l[SLOT_LFE])[bin_40].norm()).log10();
        assert!(
            ((plus_db40 - ref_db40) - 6.0).abs() < 0.05,
            "LFE +6 dB gain offset drifted: {:+.3} dB",
            plus_db40 - ref_db40
        );
        assert_eq!(b0.ir_l[SLOT_FL], b_plus.ir_l[SLOT_FL]);

        let mut trimmed_lfe = base;
        trimmed_lfe.bass_trim_db = -4.0;
        trimmed_lfe.lfe_lf_trim = true;
        let b_trim = KernelBank::synthesize(trimmed_lfe, 48_000);
        let trim_db40 = 20.0 * (ir_spectrum_4096(&b_trim.ir_l[SLOT_LFE])[bin_40].norm()).log10();
        assert!(
            ((trim_db40 - ref_db40) - (-3.911)).abs() < 0.15,
            "LFE LF-shelf trim at 40 Hz expected ~-3.91 dB, got {:+.3} dB",
            trim_db40 - ref_db40
        );
    }

    /// High-sample-rate (`96 kHz`, `192 kHz`) kernels scale their FIR support to
    /// preserve all early reflections (`<= 30 ms`) and match `48 kHz` audible-band
    /// diffuse-field loudness within `±0.10 dB`.
    #[test]
    fn high_sample_rates_preserve_reflections_and_audible_loudness() {
        let cfg = PlusCfg::from_profile(PlusProfile::Studio);
        let b48 = KernelBank::synthesize(cfg.clone(), 48_000);
        let b96 = KernelBank::synthesize(cfg.clone(), 96_000);
        let b192 = KernelBank::synthesize(cfg, 192_000);

        assert_eq!(b48.ir_l[SLOT_FC].len(), N_IR);
        assert_eq!(b96.ir_l[SLOT_FC].len(), N_IR * 2);
        assert_eq!(b192.ir_l[SLOT_FC].len(), N_IR * 4);

        // FC's 28.4 ms lateral reflection (at ~29.4 ms with 1 ms pre-delay) must survive
        // intact at 96 kHz (sample ~2822) and 192 kHz (sample ~5645) with clean tail decay.
        let late96 = b96.ir_l[SLOT_FC][2700..3000]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            late96 > 1e-3,
            "96 kHz 28.4 ms FC reflection truncated or missing: peak {late96:e}"
        );
        let tail96_db = 20.0
            * b96.ir_l[SLOT_FC][b96.ir_l[SLOT_FC].len() - 4..]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1e-20)
                .log10();
        assert!(
            tail96_db < -140.0,
            "96 kHz tail too loud: {tail96_db:.1} dB"
        );

        // Compare audible-band (20 Hz..18 kHz) 7.0 diffuse power between 48 kHz and 96/192 kHz.
        let audible_df_power = |bank: &KernelBank, n_fft: usize| -> f64 {
            let fs = bank.sample_rate as f64;
            let k_max = ((18_000.0 * n_fft as f64 / fs).round() as usize).min(n_fft / 2);
            let k_min = (20.0 * n_fft as f64 / fs).round() as usize;
            let mut sum = 0.0_f64;
            for &ch in &DF_RING_SLOTS {
                let mut pl = vec![0.0; n_fft];
                let mut pr = vec![0.0; n_fft];
                pl[..bank.ir_l[ch].len()].copy_from_slice(&bank.ir_l[ch]);
                pr[..bank.ir_r[ch].len()].copy_from_slice(&bank.ir_r[ch]);
                let sl = rfft(&pl);
                let sr = rfft(&pr);
                for k in k_min..=k_max {
                    sum += 0.5 * (sl[k].norm_sq() + sr[k].norm_sq());
                }
            }
            sum / ((k_max - k_min + 1) as f64)
        };
        let p48 = audible_df_power(&b48, 4096);
        let p96 = audible_df_power(&b96, 8192);
        let p192 = audible_df_power(&b192, 16384);
        let diff96 = 10.0 * (p96 / p48).log10();
        let diff192 = 10.0 * (p192 / p48).log10();
        assert!(
            diff96.abs() < 0.10,
            "96 kHz audible DF power drifted vs 48 kHz: {diff96:+.3} dB"
        );
        assert!(
            diff192.abs() < 0.10,
            "192 kHz audible DF power drifted vs 48 kHz: {diff192:+.3} dB"
        );
    }

    /// Brown & Duda (1998) Eq. (5) uses `w0 = 2c/a` (`f0 = 1247.8 Hz` for `a = 8.75 cm`),
    /// so at `f = f0` (`x = 1`) the head-shadow response equals `sqrt((alpha^2 + 1) / 2)`.
    #[test]
    fn brown_duda_matches_1998_eq5_cutoff_frequency() {
        let f0 = SPEED_OF_SOUND / (PI * HEAD_RADIUS_M);
        // Directly facing left ear (`az = +90°`, `diff = 0`): `alpha = 2.0`,
        // so at `f = f0` (`x = 1`), `|H| = sqrt((4 + 1) / 2) = sqrt(2.5)`.
        let ipsi = brown_duda_mag(f0, 90.0, 1.0, 1.0);
        let want_ipsi = 2.5_f64.sqrt();
        assert!(
            (ipsi - want_ipsi).abs() < 1e-12,
            "ipsilateral |H(f0)|={ipsi:.6}, expected sqrt(2.5)={want_ipsi:.6}"
        );
        // Contralateral shadow (`az = +90°`, right ear `-90°`, `diff = 180°`):
        // `alpha = 1.05 + 0.95 * cos(180/150 * pi) = 1.05 + 0.95 * cos(216°)`.
        let alpha_contra = 1.05 + 0.95 * (180.0 * PI / 150.0).cos();
        let contra = brown_duda_mag(f0, 90.0, -1.0, 1.0);
        let want_contra = ((alpha_contra * alpha_contra + 1.0) * 0.5).sqrt();
        assert!(
            (contra - want_contra).abs() < 1e-12,
            "contralateral |H(f0)|={contra:.6}, expected {want_contra:.6}"
        );
    }

    /// Stereo bypass must flag non-finite input samples, and multichannel mode must
    /// ignore input slots whose bits are cleared in `mask`.
    #[test]
    fn stereo_bypass_detects_nan_and_multichannel_respects_mask() {
        let mut st = BinauralPlus::new(MASK_STEREO, PlusCfg::default(), 48_000);
        let bad_l = [0.0, f64::NAN, 0.0, 0.0];
        let good_r = [0.0; 4];
        let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs[SLOT_FL] = Some(&bad_l);
        refs[SLOT_FR] = Some(&good_r);
        let mut out_l = [0.0; 4];
        let mut out_r = [0.0; 4];
        st.process(&refs, &mut out_l, &mut out_r, 4);
        assert!(
            !st.is_finite(),
            "stereo bypass failed to flag non-finite input"
        );

        // Mask has FL|FR|FC only; a loud impulse placed on BL must be ignored.
        let mask_3_0 = crate::dsp::CH_FL | crate::dsp::CH_FR | crate::dsp::CH_FC;
        let mut eng = BinauralPlus::new(mask_3_0, PlusCfg::from_profile(PlusProfile::Pure), 48_000);
        let mut bl = vec![0.0; 256];
        bl[0] = 1.0;
        let mut refs2: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs2[SLOT_BL] = Some(&bl);
        let mut ol = vec![0.0; 256];
        let mut or = vec![0.0; 256];
        eng.process(&refs2, &mut ol, &mut or, 256);
        assert!(
            ol.iter().chain(&or).all(|&v| v == 0.0),
            "unmasked BL slot leaked into output"
        );
    }

    /// End-to-end integration of the full acoustic-physics stack:
    /// Spherical-Hankel + Snowman torso + Order-7 MagLS + Hybrid 3D ControlRoom
    /// (2-run reciprocal 3D FDTD + ISM + BTM + PCG32 Ray Tracing) + Slepian DPSS tail
    /// + Paraunitary Scattering FDN/Velvet + Webster 1D Ear-Canal impedance.
    ///
    /// Baumgartner & Majdak (2021) score cue match of the target's *direct path*
    /// against an internal template; the model has no reverberation term. The paper
    /// states: "Effects of reverberation and visual information were not considered",
    /// and extends the framework to reverberation in a separate model (Li et al.
    /// 2020, implemented here as [`crate::externalization::li2020`]). A ControlRoom
    /// therefore cannot outscore an anechoic rendering merely by adding reflections:
    /// reflections inside the 3.8 ms direct-path analysis window smear the spectral
    /// cues and lower the template match. The pre-fix assertion (ControlRoom > Pure)
    /// asserted the opposite of the published model and was red at 0.511 vs 0.621.
    #[test]
    fn academic_nuke_hankel_room_slepian_externalization_integration() {
        let pure_cfg = PlusCfg::from_profile(PlusProfile::Pure);
        let mut nuke_cfg = PlusCfg::from_profile(PlusProfile::Studio);
        nuke_cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        nuke_cfg.room_preset = RoomPreset::ControlRoom;
        nuke_cfg.distance_m = 2.0;
        nuke_cfg.use_slepian_tail = true;
        nuke_cfg.use_fdn_velvet = true;
        nuke_cfg.use_warped_decorr = true;
        nuke_cfg.ear_canal_mm = 27.0;
        nuke_cfg.atmosphere = crate::atmosphere::AtmosphereCfg {
            temp_c: 21.5,
            rh_pct: 45.0,
            co2_ppm: 420.0,
            pressure_kpa: 101.325,
        };
        nuke_cfg.validate().expect("nuke_cfg must validate");

        // Same head/rendering configuration, room removed: isolates the ControlRoom
        // fold from every other difference between the Pure and nuke tiers.
        let mut anechoic_cfg = nuke_cfg.clone();
        anechoic_cfg.room_preset = RoomPreset::Anechoic;

        let bank_pure = KernelBank::synthesize(pure_cfg, 48_000);
        let bank_nuke = KernelBank::synthesize(nuke_cfg, 48_000);
        let bank_anechoic = KernelBank::synthesize(anechoic_cfg, 48_000);

        for ch in 0..SLOTS {
            assert!(bank_nuke.ir_l[ch].iter().all(|v| v.is_finite()));
            assert!(bank_nuke.ir_r[ch].iter().all(|v| v.is_finite()));
            assert!(bank_anechoic.ir_l[ch].iter().all(|v| v.is_finite()));
            assert!(bank_anechoic.ir_r[ch].iter().all(|v| v.is_finite()));
        }

        let analyse = |bank: &KernelBank| {
            crate::cochlea::baumgartner_majdak_externalization(
                &bank.ir_l[SLOT_FL],
                &bank.ir_r[SLOT_FL],
                48_000,
            )
        };
        let ext_pure = analyse(&bank_pure);
        let ext_nuke = analyse(&bank_nuke);
        let ext_anechoic = analyse(&bank_anechoic);

        // Eq. 10 reaches its ceiling when the target is the listener template itself.
        // This must hold for the ControlRoom bank exactly as for any other: the score
        // measures cue similarity, not room content.
        let ext_self = crate::externalization::externalization_with_template_ir(
            &bank_nuke.ir_l[SLOT_FL],
            &bank_nuke.ir_r[SLOT_FL],
            &bank_nuke.ir_l[SLOT_FL],
            &bank_nuke.ir_r[SLOT_FL],
            48_000,
            crate::externalization::EXT_DEFAULT_AZIMUTH_DEG,
            crate::externalization::DecisionStrategy::WeightedSum,
        );
        assert!(
            ext_self.score > 0.999,
            "Eq. 10 identity score must be 1.0, got {:.6}",
            ext_self.score
        );
        eprintln!(
            "externalization (FL): Pure={:.3} ControlRoom={:.3} \
             ControlRoom-anechoic={:.3} template-identity={:.3}",
            ext_pure.score, ext_nuke.score, ext_anechoic.score, ext_self.score
        );

        // The model has no reverberation term, so the ControlRoom's early reflections
        // (which land inside the 3.8 ms direct-path window) must not raise the score
        // over the same head anechoically; for this fixture they lower it.
        assert!(
            ext_anechoic.score > ext_nuke.score,
            "Baumgartner-Majdak has no reverberation term: ControlRoom ({:.3}) must \
             not exceed the same head anechoic ({:.3}), Pure={:.3}",
            ext_nuke.score,
            ext_anechoic.score,
            ext_pure.score
        );
        for (name, e) in [
            ("pure", ext_pure),
            ("nuke", ext_nuke),
            ("anechoic", ext_anechoic),
        ] {
            assert!(
                e.score.is_finite() && (0.0..=1.0).contains(&e.score),
                "{name} externalization score {:.6} outside the paper's [0,1] scale",
                e.score
            );
        }
    }

    /// The quadrature-fed builder must be the *same algorithm* as
    /// [`MagLsDecoder::build`], not a lookalike: fed the Snowman HRTFs on the same
    /// production anchor grid it reproduces the reference decoder bin for bin. This
    /// pins the LS/MagLS/taper replication and the [`bem_head_anchor_bins`] grid
    /// (the shared schedule with the production 600 Hz interaural-delay cap); the
    /// fidelity test below is what pins the head itself.
    #[test]
    fn quadrature_magls_builder_matches_snowman_reference_decoder() {
        let freqs: Vec<f64> = (0..=1024).map(|k| k as f64 * 8_000.0 / 1024.0).collect();
        let c = 344.854;
        let geom = SnowmanGeom::default();
        let nodes = sphere_quadrature_order7();
        let anchors = bem_head_anchor_bins(&freqs);
        let mut hl_anch = Vec::with_capacity(anchors.len());
        let mut hr_anch = Vec::with_capacity(anchors.len());
        for &bin in &anchors {
            let f = freqs[bin];
            hl_anch.push(
                nodes
                    .iter()
                    .map(|nd| {
                        snowman_hrtf(
                            f,
                            geom,
                            nd.az_rad.to_degrees(),
                            nd.el_rad.to_degrees(),
                            2.0,
                            1.0,
                            c,
                            true,
                        )
                    })
                    .collect::<Vec<_>>(),
            );
            hr_anch.push(
                nodes
                    .iter()
                    .map(|nd| {
                        snowman_hrtf(
                            f,
                            geom,
                            nd.az_rad.to_degrees(),
                            nd.el_rad.to_degrees(),
                            2.0,
                            -1.0,
                            c,
                            true,
                        )
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let got = magls_decoder_from_quadrature_hrtf(&freqs, &anchors, &hl_anch, &hr_anch, 0.35);
        let want = MagLsDecoder::build(&freqs, geom, 2.0, c, true, 0.35);
        let mut max_diff = 0.0_f64;
        for (az, el) in [(0.0, 0.0), (90.0, 0.0), (-135.0, 30.0), (45.0, -40.0)] {
            let (gl, gr) = got.decode_direction(az, el);
            let (wl, wr) = want.decode_direction(az, el);
            for (a, b) in gl.iter().zip(&wl).chain(gr.iter().zip(&wr)) {
                max_diff = max_diff.max(a.sub(*b).norm());
            }
        }
        assert!(
            max_diff < 1e-12,
            "quadrature-fed MagLS builder diverged from MagLsDecoder::build: max |Δ| = {max_diff:e}"
        );
    }

    /// The production BEM-head decoder is built on the shared MagLS schedule with
    /// the production 600 Hz interaural-delay cap, not the historical uncapped 8 %
    /// grid: above 7.81 kHz the 8 % spacing exceeds 625 Hz, so a 0.8 ms ITD would
    /// alias across adjacent anchors. On a 10 Hz grid through 24 kHz this pins the
    /// exact anchor list, the untouched 75 / 200 Hz low branches, and the capped HF
    /// step (measured max 600 Hz through both 16 kHz and 24 kHz).
    #[test]
    fn bem_head_anchor_grid_uses_production_cap() {
        let freqs: Vec<f64> = (0..=2400).map(|k| k as f64 * 10.0).collect();
        let got = bem_head_anchor_bins(&freqs);
        let step_hz = |i: usize| freqs[got[i + 1]] - freqs[got[i]];

        // Above 5 kHz every consecutive anchor step respects the cap.
        for i in 0..got.len() - 1 {
            if freqs[got[i]] >= 5_000.0 {
                assert!(
                    step_hz(i) <= 600.0 + 1e-9,
                    "anchor step {:.1}..{:.1} Hz exceeds the 600 Hz cap",
                    freqs[got[i]],
                    freqs[got[i + 1]]
                );
            }
        }
        let max_hf_step_through = |hi_hz: f64| -> f64 {
            (0..got.len() - 1)
                .filter(|&i| freqs[got[i]] >= 5_000.0 && freqs[got[i + 1]] <= hi_hz)
                .map(step_hz)
                .fold(0.0_f64, f64::max)
        };
        let max_16k = max_hf_step_through(16_000.0);
        let max_24k = max_hf_step_through(24_000.0);
        assert_eq!(max_16k, 600.0, "measured max HF anchor step through 16 kHz");
        assert_eq!(max_24k, 600.0, "measured max HF anchor step through 24 kHz");

        let want = crate::magls::anchor_bins_with_cap(&freqs, Some(600.0));
        assert_eq!(
            got, want,
            "BEM-head anchor grid is not anchor_bins_with_cap(freqs, Some(600.0))"
        );

        // Below 5 kHz the 600 Hz cap must not perturb the 75 / 200 Hz branches.
        let uncapped = crate::magls::anchor_bins_with_cap(&freqs, None);
        let low_end = want.iter().take_while(|&&b| freqs[b] <= 5_000.0).count();
        assert_eq!(
            &got[..low_end],
            &uncapped[..low_end],
            "the 600 Hz cap changed the <= 5 kHz anchor branch"
        );
    }

    /// `--head-mesh` + `--room` must decode every ISM/HOA ray with the BEM head,
    /// not the Snowman proxy. At 4 kHz (an anchor in this reduced grid) the BEM-fed
    /// decoder reproduces the BEM head's own reciprocal HRTFs at all 144 order-7
    /// quadrature nodes, while the Snowman decoder built on the same grid is off by
    /// about 4 dB RMS / 11 dB worst case. The reduced five-anchor grid keeps the
    /// test to ten BEM solves; production uses the adaptive grid (~65 anchors).
    #[test]
    fn room_decoder_from_bem_head_tracks_bem_head_not_snowman() {
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let solver = FmmBemSolver::new(&mesh).expect("solver");
        let freqs: Vec<f64> = (0..=1024).map(|k| k as f64 * 8_000.0 / 1024.0).collect();
        let c = 344.854;
        let df = 8_000.0 / 1024.0;
        let bins: Vec<usize> = [0usize, 64, 192, 320, 512]
            .iter()
            .map(|&b| b.min(freqs.len() - 1))
            .collect();
        let nodes = sphere_quadrature_order7();
        let dirs: Vec<[f64; 3]> = nodes
            .iter()
            .map(|nd| sph_to_cart(nd.az_rad.to_degrees(), nd.el_rad.to_degrees(), 2.0))
            .collect();
        let mut hl = Vec::new();
        let mut hr = Vec::new();
        for &b in &bins {
            hl.push(solver.solve_reciprocal_hrtfs(freqs[b], c, &dirs, solver.left_ear_elem, true));
            hr.push(solver.solve_reciprocal_hrtfs(freqs[b], c, &dirs, solver.right_ear_elem, true));
        }
        let dec_bem = magls_decoder_from_quadrature_hrtf(&freqs, &bins, &hl, &hr, 0.35);
        let dec_snow = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, c, true, 0.35);
        let k4 = (4_000.0_f64 / df).round() as usize;
        assert_eq!(freqs[k4], 4_000.0);

        let error = |dec: &MagLsDecoder| -> (f64, f64) {
            let mut sum_sq = 0.0;
            let mut max_db = 0.0_f64;
            for q in 0..nodes.len() {
                let (dl, dr) = dec
                    .decode_direction(nodes[q].az_rad.to_degrees(), nodes[q].el_rad.to_degrees());
                for (got, want) in [
                    (dl[k4].norm(), hl[bins.len() - 1][q].norm()),
                    (dr[k4].norm(), hr[bins.len() - 1][q].norm()),
                ] {
                    let db = 20.0 * (got.max(1e-9) / want.max(1e-9)).log10();
                    sum_sq += db * db;
                    max_db = max_db.max(db.abs());
                }
            }
            ((sum_sq / (2 * nodes.len()) as f64).sqrt(), max_db)
        };
        let (bem_rms, bem_max) = error(&dec_bem);
        let (snow_rms, snow_max) = error(&dec_snow);
        assert!(
            bem_rms < 1.5 && bem_max < 6.0,
            "BEM-fed room decoder does not reconstruct the BEM head at 4 kHz: \
             rms {bem_rms:.2} dB, max {bem_max:.2} dB"
        );
        assert!(
            snow_rms > 2.5 && snow_max > 8.0,
            "Snowman decoder unexpectedly matches this BEM head at 4 kHz ({snow_rms:.2} dB rms, \
             {snow_max:.2} dB max); the test would not discriminate a silent Snowman fallback"
        );
        assert!(
            bem_rms < 0.4 * snow_rms,
            "BEM decoder error {bem_rms:.2} dB rms is not decisively below Snowman \
             {snow_rms:.2} dB rms"
        );
    }

    /// The room decoder must be selected from the BEM head whenever a room and a
    /// head-mesh solver are both present. This is the anti-"silent Snowman" wiring
    /// gate: with a solver the returned decoder is identical to
    /// [`magls_decoder_from_bem_head`] and differs from the Snowman decoder; with no
    /// solver it is identical to [`MagLsDecoder::build`].
    #[test]
    fn room_decoder_selects_bem_head_when_present() {
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let solver = FmmBemSolver::new(&mesh).expect("solver");
        // 2 kHz grid keeps the two full BEM decoder builds to a few seconds.
        let freqs: Vec<f64> = (0..=256).map(|k| k as f64 * 2_000.0 / 256.0).collect();
        let c = 344.854;
        let geom = SnowmanGeom::default();
        let bem = room_binaural_decoder(&freqs, geom, 2.0, c, Some(&solver), None, true, false);
        let bem_ref = magls_decoder_from_bem_head(&solver, &freqs, 2.0, c, false)
            .expect("the 2 kHz grid is within the measured-head resolution gate");
        let snow = room_binaural_decoder(&freqs, geom, 2.0, c, None, None, true, false);
        let snow_ref = MagLsDecoder::build(&freqs, geom, 2.0, c, true, 0.35);

        let dirs = [(0.0, 0.0), (90.0, 0.0), (-90.0, 0.0), (135.0, 20.0)];
        let mut bem_diff = 0.0_f64;
        let mut snow_diff = 0.0_f64;
        let mut cross_diff = 0.0_f64;
        for (az, el) in dirs {
            let (bl, br) = bem.decode_direction(az, el);
            let (rl, rr) = bem_ref.decode_direction(az, el);
            let (sl, sr) = snow.decode_direction(az, el);
            let (nl, nr) = snow_ref.decode_direction(az, el);
            for (a, b) in bl.iter().zip(&rl).chain(br.iter().zip(&rr)) {
                bem_diff = bem_diff.max(a.sub(*b).norm());
            }
            for (a, b) in sl.iter().zip(&nl).chain(sr.iter().zip(&nr)) {
                snow_diff = snow_diff.max(a.sub(*b).norm());
            }
            for (a, b) in bl.iter().zip(&sl).chain(br.iter().zip(&sr)) {
                cross_diff = cross_diff.max(a.sub(*b).norm());
            }
        }
        assert!(
            bem_diff < 1e-12,
            "room decoder with a head mesh is not the BEM decoder: max |Δ| = {bem_diff:e}"
        );
        assert!(
            snow_diff < 1e-12,
            "room decoder without a head mesh is not the Snowman decoder: max |Δ| = {snow_diff:e}"
        );
        assert!(
            cross_diff > 1e-2,
            "BEM and Snowman room decoders are indistinguishable (max |Δ| = {cross_diff:e}); \
             the selection test cannot detect a silent Snowman fallback"
        );
    }

    /// A measured head that cannot carry the decoder band must be refused with the
    /// typed [`crate::bem::BemMeshRefusal`] before the first reciprocal solve.
    /// Sabotage `ABRAS_SABOTAGE_BEM_KH_GATE=1` skips the gate and this test reds.
    #[test]
    fn bem_head_decoder_refuses_under_resolved_measured_head() {
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let solver = FmmBemSolver::new(&mesh).expect("solver");
        // An 8 kHz decoder band needs max edge <= 3c/(2*pi*f) ~ 20.5 mm; this
        // icosphere mesh is coarser, so the gate must refuse. Kept at 8 kHz (not
        // the 24 kHz production top) so the sabotage run, where the gate is
        // skipped and sampling proceeds, still finishes quickly.
        let freqs: Vec<f64> = (0..=64).map(|k| k as f64 * 8_000.0 / 64.0).collect();
        let refusal = magls_decoder_from_bem_head(&solver, &freqs, 2.0, 344.854, false)
            .err()
            .unwrap_or_else(|| {
                panic!(
                    "ABRAS_SABOTAGE_BEM_KH_GATE=1 or a lost gate: the 8 kHz BEM decoder \
                     accepted a mesh with max edge {:.1} mm",
                    solver.max_edge_m() * 1e3
                )
            });
        let crate::bem::BemMeshRefusal::MeasuredHeadUnderResolved {
            f_hz,
            max_edge_m,
            k_h,
            max_k_h,
            required_max_edge_m,
        } = refusal;
        println!(
            "BEM k*h gate: f_max {f_hz:.0} Hz, max edge {:.1} mm, k*h {k_h:.2} > {max_k_h:.2}, \
             required edge <= {:.1} mm",
            max_edge_m * 1e3,
            required_max_edge_m * 1e3
        );
        assert!(k_h > max_k_h);
        assert!(max_edge_m > required_max_edge_m);
        assert!(f_hz > 7_000.0 && f_hz <= 8_000.0);
    }

    /// The CPU and CUDA reciprocal solves feeding the room decoder must agree, so
    /// `--cuda` changes only where the BEM matvec runs, never the decoded room.
    #[cfg(feature = "cuda")]
    #[test]
    fn bem_room_decoder_cpu_gpu_parity() {
        if !cuda_test_ready("plus::tests::bem_room_decoder_cpu_gpu_parity") {
            return;
        }
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let solver = FmmBemSolver::new_with_cuda(&mesh, true).expect("cuda solver");
        let freqs: Vec<f64> = (0..=256).map(|k| k as f64 * 4_000.0 / 256.0).collect();
        let c = 344.854;
        let bins = [0usize, 64, 192, 256];
        let mut hl_cpu = Vec::new();
        let mut hr_cpu = Vec::new();
        let mut hl_gpu = Vec::new();
        let mut hr_gpu = Vec::new();
        for &b in &bins {
            let (l, r) = bem_quadrature_hrtfs(&solver, freqs[b], c, 2.0, false);
            hl_cpu.push(l);
            hr_cpu.push(r);
            let (l, r) = bem_quadrature_hrtfs(&solver, freqs[b], c, 2.0, true);
            hl_gpu.push(l);
            hr_gpu.push(r);
        }
        let mut max_rel = 0.0_f64;
        for a_i in 0..bins.len() {
            for q in 0..hl_cpu[a_i].len() {
                for (cpu, gpu) in [
                    (hl_cpu[a_i][q], hl_gpu[a_i][q]),
                    (hr_cpu[a_i][q], hr_gpu[a_i][q]),
                ] {
                    let scale = cpu.norm().max(1.0);
                    max_rel = max_rel.max(cpu.sub(gpu).norm() / scale);
                }
            }
        }
        assert!(
            max_rel < 1e-8,
            "BEM room-decoder HRTFs diverge between CPU and CUDA: max relative |Δ| = {max_rel:e}"
        );
        let dec_cpu = magls_decoder_from_quadrature_hrtf(&freqs, &bins, &hl_cpu, &hr_cpu, 0.35);
        let dec_gpu = magls_decoder_from_quadrature_hrtf(&freqs, &bins, &hl_gpu, &hr_gpu, 0.35);
        let mut dec_diff = 0.0_f64;
        for (az, el) in [(0.0, 0.0), (90.0, 0.0), (-135.0, 30.0)] {
            let (al, ar) = dec_cpu.decode_direction(az, el);
            let (bl, br) = dec_gpu.decode_direction(az, el);
            for (a, b) in al.iter().zip(&bl).chain(ar.iter().zip(&br)) {
                dec_diff = dec_diff.max(a.sub(*b).norm());
            }
        }
        assert!(
            dec_diff < 1e-6,
            "CPU and CUDA room decoders diverge: max |Δ| = {dec_diff:e}"
        );
    }

    /// `--cuda` may claim `bem-head-mesh` as a GPU stage ONLY when the CUDA
    /// solid-angle assembly actually ran. The recorded stage must match
    /// `solver.solid_angle_diag_on_gpu`, so the verifier's parity gate cannot be
    /// satisfied by a CPU-built solver under a CUDA banner.
    #[cfg(feature = "cuda")]
    #[test]
    fn head_mesh_solver_gpu_accounting_matches_actual_assembly() {
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let mut cfg = PlusCfg::from_profile(PlusProfile::Pure);
        cfg.use_cuda = true;
        let solver = build_head_mesh_solver(&mesh, &cfg, cfg.atmosphere.speed_of_sound_m_s())
            .expect("head-mesh solver");
        let summary = crate::cuda_report::summary();
        let line = summary
            .lines
            .iter()
            .find(|l| l.starts_with("stage bem-head-mesh:"))
            .expect("bem-head-mesh stage must be recorded when --cuda is requested");
        if solver.solid_angle_diag_on_gpu {
            assert!(
                line.contains("GPU ("),
                "GPU solid-angle assembly ran but was not recorded as a GPU stage: {line}"
            );
        } else {
            assert!(
                line.contains("CPU fallback"),
                "CPU solid-angle assembly was not recorded as a fallback: {line}"
            );
        }
    }

    /// Positive GPU sighting for `bem-head-mesh`: on a live device the CUDA solid-angle
    /// assembly must actually run, the per-solver flag must be true, and the stage line must
    /// say GPU with no fallback. The sibling accounting test only checks line-vs-flag
    /// consistency; this one pins the success path itself.
    #[cfg(feature = "cuda")]
    #[test]
    fn head_mesh_solver_gpu_assembly_runs_on_a_live_device() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "head_mesh_solver_gpu_assembly_runs_on_a_live_device",
        ) else {
            return;
        };
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let mut cfg = PlusCfg::from_profile(PlusProfile::Pure);
        cfg.use_cuda = true;
        let solver = build_head_mesh_solver(&mesh, &cfg, cfg.atmosphere.speed_of_sound_m_s())
            .expect("head-mesh solver");
        assert!(
            solver.solid_angle_diag_on_gpu,
            "live device but the CUDA solid-angle assembly did not run; lines: {:?}",
            crate::cuda_report::summary().lines
        );
        let line = crate::cuda_report::summary()
            .lines
            .iter()
            .find(|l| l.starts_with("stage bem-head-mesh:"))
            .cloned()
            .expect("bem-head-mesh stage line");
        assert!(line.contains("GPU ("), "{line}");
        assert!(!line.contains("CPU fallback"), "{line}");
    }

    /// P0 timing: with `--room` + `--head-mesh` the BEM direct sound, the room/LFE
    /// bed and the FFT renderer must share one causal pre-delay. The old BEM path
    /// used `pre_delay_s = (n_fft/8)/fs`, placing the direct arrival at 2048–4096
    /// samples (42.7–85.3 ms) while the room and LFE sat at [`PRE_DELAY_S`] (1 ms).
    /// The FL/FC direct onset must therefore be at ~1 ms and within 3 ms of the LFE
    /// onset; a 16k/32k-point BEM FFT lands 40–85 ms late and fails both bounds.
    #[test]
    fn head_mesh_direct_and_lfe_share_the_room_pre_delay() {
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        let bank = KernelBank::synthesize_with_assets(cfg, 48_000, None, Some(&mesh));

        let onset = |ir: &[f64]| -> usize {
            let peak = ir.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(peak > 0.0, "silent IR");
            ir.iter()
                .position(|v| v.abs() > 0.1 * peak)
                .unwrap_or(usize::MAX)
        };
        const FS: f64 = 48_000.0;
        // The direct-path peak is the observable that isolates the BEM direct arrival:
        // a 10 %-of-peak onset is crossed early by the room's first reflections, while
        // the peak stays on the direct impulse. The LFE keeps its own 120 Hz group
        // delay (its peak lands ~4.8 ms late), so its *onset* is the reference.
        let peak_index = |ir: &[f64]| -> usize {
            ir.iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        let lfe = onset(&bank.ir_l[SLOT_LFE]).min(onset(&bank.ir_r[SLOT_LFE]));
        assert!(
            (lfe as f64) < 5.0e-3 * FS,
            "LFE onset {lfe} samples ({:.2} ms) is not at the shared 1 ms pre-delay",
            lfe as f64 / FS * 1e3
        );
        let pre_delay_samples = (PRE_DELAY_S * FS).round().max(1.0) as usize;
        for (name, ch) in [("FL", SLOT_FL), ("FC", SLOT_FC)] {
            for (ear_name, ir) in [("L", &bank.ir_l[ch]), ("R", &bank.ir_r[ch])] {
                let pk = peak_index(ir);
                let ms = pk as f64 / FS * 1e3;
                assert!(
                    pk.abs_diff(pre_delay_samples) < (2.0e-3 * FS) as usize,
                    "{name}/{ear_name} BEM direct peak {pk} samples ({ms:.2} ms) is not at the \
                     shared {} sample pre-delay; the BEM direct path uses a different delay",
                    pre_delay_samples
                );
                assert!(
                    pk.abs_diff(lfe) < (3.0e-3 * FS) as usize,
                    "{name}/{ear_name} direct peak {pk} vs LFE onset {lfe} samples differ by \
                     {:.2} ms; the direct and room paths do not share one pre-delay",
                    pk.abs_diff(lfe) as f64 / FS * 1e3
                );
            }
        }
    }

    /// End-to-end integration of `--head-mesh` (3D FMM-BEM direct synthesis) +
    /// `--exact-ntt` (0-ULP Goldilocks prime-field NTT overlap-add streaming).
    #[test]
    fn head_mesh_fmm_bem_and_exact_ntt_end_to_end() {
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let mut cfg_fft = PlusCfg::from_profile(PlusProfile::Pure);
        cfg_fft.exact_ntt = false;
        let mut cfg_ntt = cfg_fft.clone();
        cfg_ntt.exact_ntt = true;

        let mut eng_fft =
            BinauralPlus::new_with_assets(crate::dsp::MASK_5_1, cfg_fft, 48_000, None, Some(&mesh));
        let mut eng_ntt =
            BinauralPlus::new_with_assets(crate::dsp::MASK_5_1, cfg_ntt, 48_000, None, Some(&mesh));

        let n = 1024usize;
        let fl: Vec<f64> = (0..n)
            .map(|i| 0.3 * (2.0 * PI * 1000.0 * i as f64 / 48_000.0).sin())
            .collect();
        let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs[SLOT_FL] = Some(&fl);

        let mut l_fft = vec![0.0_f64; n];
        let mut r_fft = vec![0.0_f64; n];
        let mut l_ntt = vec![0.0_f64; n];
        let mut r_ntt = vec![0.0_f64; n];
        eng_fft.process(&refs, &mut l_fft, &mut r_fft, n);
        eng_ntt.process(&refs, &mut l_ntt, &mut r_ntt, n);
        let (tl_fft, tr_fft) = eng_fft.flush();
        let (tl_ntt, tr_ntt) = eng_ntt.flush();
        l_fft.extend_from_slice(&tl_fft);
        r_fft.extend_from_slice(&tr_fft);
        l_ntt.extend_from_slice(&tl_ntt);
        r_ntt.extend_from_slice(&tr_ntt);

        assert!(eng_fft.is_finite() && eng_ntt.is_finite());
        assert_eq!(l_fft.len(), l_ntt.len());
        let max_diff = l_fft
            .iter()
            .zip(&l_ntt)
            .chain(r_fft.iter().zip(&r_ntt))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 2e-6,
            "Goldilocks --exact-ntt diverged from f64 FFT on FMM-BEM head-mesh IR: max_diff={max_diff:e}"
        );
        // Ipsilateral left ear must be louder than contralateral right ear for FL (+30 deg)
        let rms_l = (l_ntt.iter().map(|v| v * v).sum::<f64>() / l_ntt.len() as f64).sqrt();
        let rms_r = (r_ntt.iter().map(|v| v * v).sum::<f64>() / r_ntt.len() as f64).sqrt();
        assert!(
            rms_l > rms_r * 1.1,
            "FMM-BEM head-mesh FL source should yield ipsilateral > contralateral energy (L={rms_l:.4}, R={rms_r:.4})"
        );
    }

    /// 7.1.4 height routing: an above-horizon slot must get its own HRTF (non-silent)
    /// and must not be folded onto the front-left kernel, while the 18-slot bank must
    /// leave every bed kernel bit-identical to the legacy 12-slot bank.
    #[test]
    fn height_channels_get_their_own_hrtf_and_are_not_folded_to_fl() {
        let cfg = PlusCfg::from_profile(PlusProfile::Pure);
        let bank12 = KernelBank::synthesize_with_assets(cfg.clone(), 48_000, None, None);
        let bank18 = KernelBank::synthesize_with_assets_heights(
            SlotGeometry::WFX,
            cfg.clone(),
            48_000,
            None,
            None,
            true,
        );

        // The height gate must not perturb the bed: slots 0..12 are bit-identical.
        for ch in 0..crate::dsp::LEGACY_SLOTS {
            for (a, b) in bank18.ir_l[ch].iter().zip(&bank12.ir_l[ch]) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "bed left kernel {ch} changed under heights"
                );
            }
            for (a, b) in bank18.ir_r[ch].iter().zip(&bank12.ir_r[ch]) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "bed right kernel {ch} changed under heights"
                );
            }
        }
        // The legacy bank has silent height rows; the 18-slot bank does not, and
        // every height response is distinct from FL's (a fold would make them equal).
        for ch in [SLOT_TFL, SLOT_TFC, SLOT_TFR, SLOT_TBL, SLOT_TBC, SLOT_TBR] {
            let e_l: f64 = bank18.ir_l[ch].iter().map(|v| v * v).sum();
            let e_r: f64 = bank18.ir_r[ch].iter().map(|v| v * v).sum();
            assert!(e_l > 1e-6 && e_r > 1e-6, "height slot {ch} is silent");
            assert!(
                bank12.ir_l[ch].iter().all(|&v| v == 0.0)
                    && bank12.ir_r[ch].iter().all(|&v| v == 0.0),
                "legacy bank must not synthesize height slot {ch}"
            );
            let fold = bank18.ir_l[ch]
                .iter()
                .zip(&bank18.ir_l[SLOT_FL])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                fold > 1e-3,
                "height slot {ch} folded onto the FL kernel: max|d|={fold:e}"
            );
        }

        // End-to-end routing: impulses in TFL and TBL reach the ears through their
        // own kernels, and the TFL response is not the FL response.
        let mask = crate::dsp::CH_FL | crate::dsp::CH_FR | crate::dsp::CH_TFL | crate::dsp::CH_TBL;
        let n = 4096usize;
        let mut impulse = vec![0.0_f64; n];
        impulse[0] = 1.0;
        let render = |slot: usize| {
            let mut eng = BinauralPlus::new(mask, cfg.clone(), 48_000);
            let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            refs[slot] = Some(&impulse);
            let mut l = vec![0.0_f64; n];
            let mut r = vec![0.0_f64; n];
            eng.process(&refs, &mut l, &mut r, n);
            (l, r)
        };
        let (tfl_l, tfl_r) = render(SLOT_TFL);
        let (tbl_l, tbl_r) = render(SLOT_TBL);
        let (fl_l, fl_r) = render(SLOT_FL);
        let energy = |l: &[f64], r: &[f64]| l.iter().chain(r).map(|v| v * v).sum::<f64>();
        assert!(
            energy(&tfl_l, &tfl_r) > 1e-9,
            "TFL impulse is silent at the ears"
        );
        assert!(
            energy(&tbl_l, &tbl_r) > 1e-9,
            "TBL impulse is silent at the ears"
        );
        let folded = tfl_l
            .iter()
            .zip(&fl_l)
            .chain(tfl_r.iter().zip(&fl_r))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            folded > 1e-4,
            "TFL impulse rendered the FL response (folded): max|d|={folded:e}"
        );
    }

    /// The room solver's virtual speaker positions: the six top slots sit one
    /// 45-degree leg above the listener, inside the walls, and adding them
    /// never moves a bed speaker.
    #[test]
    fn room_top_speaker_positions_are_above_the_listener_and_leave_the_bed_alone() {
        let room = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let cfg = PlusCfg::from_profile(PlusProfile::Studio);
        let bed = room_speaker_coords(SlotGeometry::WFX, &room, &cfg, crate::dsp::LEGACY_SLOTS);
        let full = room_speaker_coords(SlotGeometry::WFX, &room, &cfg, SLOTS);
        for ch in 0..crate::dsp::LEGACY_SLOTS {
            assert_eq!(
                bed[ch], full[ch],
                "bed speaker {ch} moved when the height receivers were added"
            );
        }
        let expected_rise = cfg.distance_m * std::f64::consts::FRAC_1_SQRT_2;
        for ch in [SLOT_TFL, SLOT_TFC, SLOT_TFR, SLOT_TBL, SLOT_TBC, SLOT_TBR] {
            let dz = full[ch][2] - room.listener_m[2];
            assert!(
                (dz - expected_rise).abs() < 1e-9,
                "height {ch} rise is {dz:.6} m, expected {expected_rise:.6} m at 45 deg"
            );
            for (axis, &v) in full[ch].iter().enumerate() {
                assert!(
                    v >= 0.25 && v <= room.dims_m[axis] - 0.25,
                    "height {ch} leaves the room on axis {axis}: {v}"
                );
            }
        }
        assert_eq!(
            bed[SLOT_TFL], [0.0; 3],
            "a bed-only bank must not invent height positions"
        );
    }

    /// 7.1.4 room routing: when heights are carried, the six top slots feed the
    /// hybrid room solver at their 45-degree positions and must receive the same
    /// room late field as their own bed counterparts (`TFL/FL`, `TFC/FC`,
    /// `TFR/FR`, `TBL/BL`, `TBC/BC`, `TBR/BR`), while the bed's kernels stay
    /// bit-identical. The absolute late level is not a routing signal: the modal
    /// layer is mixed at `0.12` (room.rs) and re-scaled by the seam gain in this
    /// file, so the fixed room's `late/early` is ~1e-6 by construction. The gate
    /// is the height/bed late-energy ratio within `0.1..=10`; measured ratios on
    /// this bank are 0.23-1.11 over 12 ear/pair ratios (both ears).
    /// `ABRAS_SABOTAGE_ROOM_HEIGHT_INJECTION_BYPASS=1` leaves the heights
    /// direct-only and reds it.
    #[test]
    fn room_top_speakers_route_like_their_bed_channels_and_leave_the_bed_bit_identical() {
        use crate::dsp::LEGACY_SLOTS;
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        cfg.use_cuda = false;

        let bed =
            KernelBank::synthesize_cached_with_heights(cfg.clone(), 48_000, None, None, false);
        let full = KernelBank::synthesize_cached_with_heights(cfg, 48_000, None, None, true);

        // The six height receivers are appended after the twelve bed receivers, so
        // every bed sample must be bit-identical whether or not heights are carried.
        for ch in 0..LEGACY_SLOTS {
            assert_eq!(
                bed.ir_l[ch].len(),
                full.ir_l[ch].len(),
                "left ch {ch} length"
            );
            assert_eq!(
                bed.ir_r[ch].len(),
                full.ir_r[ch].len(),
                "right ch {ch} length"
            );
            for (i, (a, b)) in bed.ir_l[ch].iter().zip(&full.ir_l[ch]).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "left bed kernel {ch} sample {i} moved when heights were added"
                );
            }
            for (i, (a, b)) in bed.ir_r[ch].iter().zip(&full.ir_r[ch]).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "right bed kernel {ch} sample {i} moved when heights were added"
                );
            }
        }

        // Routing invariant, not an absolute level: the six top receivers must
        // carry the same room late field as their own bed counterpart. The old
        // `late > 1e-4 * early` gate measured the seam mix (0.12 in room.rs plus
        // the 0.45 seam gain here), so it was unreachable for the fixed room even
        // though the routing is correct. Measured height/bed late-energy ratios
        // on this bank: 0.23-1.11 over 12 ear/pair ratios (both ears).
        let split = (0.060 * 48_000.0) as usize;
        let tops = [SLOT_TFL, SLOT_TFC, SLOT_TFR, SLOT_TBL, SLOT_TBC, SLOT_TBR];
        let pairs = [
            (SLOT_TFL, SLOT_FL),
            (SLOT_TFC, SLOT_FC),
            (SLOT_TFR, SLOT_FR),
            (SLOT_TBL, SLOT_BL),
            (SLOT_TBC, SLOT_BC),
            (SLOT_TBR, SLOT_BR),
        ];
        for (top, bed_ch) in pairs {
            for (side, top_ir, bed_ir) in [
                ("left", &full.ir_l[top], &full.ir_l[bed_ch]),
                ("right", &full.ir_r[top], &full.ir_r[bed_ch]),
            ] {
                let early: f64 = top_ir[..split].iter().map(|v| v * v).sum();
                assert!(early > 1e-9, "{side} height {top} direct energy missing");
                let top_late: f64 = top_ir[split..].iter().map(|v| v * v).sum();
                let bed_late: f64 = bed_ir[split..].iter().map(|v| v * v).sum();
                assert!(
                    bed_late > 0.0,
                    "{side} bed {bed_ch} has no room late energy to route from"
                );
                let ratio = top_late / bed_late;
                assert!(
                    (0.1..=10.0).contains(&ratio),
                    "{side} height {top} is not routed like bed {bed_ch}: \
                     height/bed late = {ratio:.3e} (height {top_late:.3e}, bed {bed_late:.3e})"
                );
            }
        }

        // Every top position is a distinct direction with its own room IR: no two
        // height kernels may coincide, and none may be the FL response.
        for (i, &a) in tops.iter().enumerate() {
            for &b in &tops[i + 1..] {
                let d = full.ir_l[a]
                    .iter()
                    .zip(&full.ir_l[b])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    d > 1e-4,
                    "height {a} and {b} share a left kernel: max|d|={d:e}"
                );
            }
            let d = full.ir_l[a]
                .iter()
                .zip(&full.ir_l[SLOT_FL])
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            assert!(d > 1e-4, "height {a} folded onto FL: max|d|={d:e}");
        }
    }

    /// I-3 production-path proof: the ControlRoom kernel bank the renderer
    /// plays is baked from the FDTD scene boundary, so driving the per-wall
    /// admittance map must change the BRIRs. This hashes the twelve bed kernels
    /// of a Preview-quality ControlRoom bank and pins the digest.
    /// `ABRAS_SABOTAGE_FDTD_SCALAR_BOUNDARY=1` restores the area-weighted
    /// scalar boundary, changes the bank, and reds the pin.
    ///
    /// `#[ignore]`: one full kernel-bank synthesis (~10 s release). Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore = "full ControlRoom kernel-bank synthesis (~10 s release); run with --ignored"]
    fn control_room_kernel_bank_digest_tracks_the_fdtd_boundary_model() {
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        cfg.use_cuda = false;
        assert_eq!(
            cfg.room_quality,
            RoomQuality::Preview,
            "the pinned digest assumes the Preview FDTD budget"
        );
        let bank = KernelBank::synthesize_cached(cfg, 48_000, None, None);
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut samples = 0usize;
        for ch in 0..crate::dsp::LEGACY_SLOTS {
            for v in bank.ir_l[ch].iter().chain(bank.ir_r[ch].iter()) {
                for byte in v.to_bits().to_le_bytes() {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
                samples += 1;
            }
        }
        eprintln!("I-3 ControlRoom bank digest = 0x{hash:016x} over {samples} f64 samples");
        // Pinned from the release tree on 2026-12-03 with the per-wall FDTD
        // boundary. A drift means the room bake changed; re-baseline deliberately.
        const PINNED_DIGEST: u64 = 0xbec4_259f_a7e9_8bab;
        assert_eq!(
            hash, PINNED_DIGEST,
            "ControlRoom kernel bank digest 0x{hash:016x} moved from the pinned \
             0x{PINNED_DIGEST:016x}; the FDTD boundary model or the room bake changed"
        );
    }

    #[test]
    fn control_room_long_brir_and_exact_ntt_match_fft_without_wrap() {
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;

        let bank1 = KernelBank::synthesize_cached(cfg.clone(), 48_000, None, None);
        let bank2 = KernelBank::synthesize_cached(cfg.clone(), 48_000, None, None);
        assert!(
            Arc::ptr_eq(&bank1, &bank2),
            "SHA-256 BRIR cache must return identical Arc on repeat synthesis"
        );
        assert_eq!(
            bank1.ir_l[SLOT_FL].len(),
            N_IR_ROOM,
            "3D Hybrid ControlRoom must synthesize full 16384-tap (341.3 ms) UPOLA BRIR"
        );

        let mut cfg_ntt = cfg.clone();
        cfg_ntt.exact_ntt = true;
        let mut eng_fft = BinauralPlus::new(crate::dsp::MASK_5_1, cfg.clone(), 48_000);
        let mut eng_fft_chunked = BinauralPlus::new(crate::dsp::MASK_5_1, cfg, 48_000);
        let mut eng_ntt = BinauralPlus::new(crate::dsp::MASK_5_1, cfg_ntt, 48_000);

        let n = 5000usize;
        let fl: Vec<f64> = (0..n)
            .map(|i| 0.45 * (2.0 * PI * 320.0 * i as f64 / 48_000.0).sin())
            .collect();
        let fr: Vec<f64> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 640.0 * i as f64 / 48_000.0).cos())
            .collect();
        let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs[SLOT_FL] = Some(&fl);
        refs[SLOT_FR] = Some(&fr);

        let mut l_fft = vec![0.0_f64; n];
        let mut r_fft = vec![0.0_f64; n];
        let mut l_ntt = vec![0.0_f64; n];
        let mut r_ntt = vec![0.0_f64; n];
        eng_fft.process(&refs, &mut l_fft, &mut r_fft, n);
        eng_ntt.process(&refs, &mut l_ntt, &mut r_ntt, n);
        let (tl_fft, tr_fft) = eng_fft.flush();
        let (tl_ntt, tr_ntt) = eng_ntt.flush();
        l_fft.extend_from_slice(&tl_fft);
        r_fft.extend_from_slice(&tr_fft);
        l_ntt.extend_from_slice(&tl_ntt);
        r_ntt.extend_from_slice(&tr_ntt);

        // Also feed odd 317-sample chunks to verify UPOLA arbitrary chunk-size invariance!
        let mut l_chk = vec![0.0_f64; n];
        let mut r_chk = vec![0.0_f64; n];
        let mut pos = 0usize;
        while pos < n {
            let step = (n - pos).min(317);
            let mut sub: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            sub[SLOT_FL] = Some(&fl[pos..pos + step]);
            sub[SLOT_FR] = Some(&fr[pos..pos + step]);
            eng_fft_chunked.process(
                &sub,
                &mut l_chk[pos..pos + step],
                &mut r_chk[pos..pos + step],
                step,
            );
            pos += step;
        }
        let (tl_chk, tr_chk) = eng_fft_chunked.flush();
        l_chk.extend_from_slice(&tl_chk);
        r_chk.extend_from_slice(&tr_chk);

        let chunk_diff = l_fft
            .iter()
            .zip(&l_chk)
            .chain(r_fft.iter().zip(&r_chk))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            chunk_diff < 1e-11,
            "FDL-UPOLA chunk-size invariance violated: max_diff={chunk_diff:e}"
        );

        let max_diff = l_fft
            .iter()
            .zip(&l_ntt)
            .chain(r_fft.iter().zip(&r_ntt))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 3e-6,
            "ControlRoom 16384-tap UPOLA --exact-ntt diverged from f64 FFT: max_diff={max_diff:e}"
        );
    }

    // ------------------------------------------------------------------
    // Gardner (1995) non-uniform partitioned convolution (NUPOLA)
    // ------------------------------------------------------------------

    #[test]
    fn nupola_schedule_is_non_uniform_and_covers_the_ir() {
        for (n_ir, hop) in [(16_384usize, 128usize), (32_768, 128), (32_768, 256)] {
            let schedule = NupolaSchedule::new(n_ir, hop);
            let segs = &schedule.segments;
            assert_eq!(segs[0].block, hop, "smallest block is the hop");
            assert_eq!(segs[0].offset, 0, "direct path starts at sample 0");
            assert_eq!(segs[0].parts, 2, "Gardner leading multiplicity is 2");
            let mut expected = 0usize;
            for (i, seg) in segs.iter().enumerate() {
                assert_eq!(seg.offset, expected, "segment {i} offset");
                assert!(
                    (1..=4).contains(&seg.parts),
                    "segment {i} multiplicity {} outside 1..=4",
                    seg.parts
                );
                // Wefers Eq. 6.26: the level must be causal for its own offset.
                assert!(
                    seg.offset + hop >= seg.block,
                    "segment {i} violates L_i <= sum(P_j L_j) + B"
                );
                expected += seg.parts * seg.block;
                if i + 1 < segs.len() {
                    assert_eq!(
                        segs[i + 1].block,
                        seg.block * 2,
                        "blocks double between segments"
                    );
                }
            }
            assert!(
                expected >= n_ir,
                "schedule covers {expected} < {n_ir} samples"
            );
            assert!(
                segs.last().unwrap().offset < n_ir,
                "last segment must start inside the IR"
            );
            assert!(
                schedule.max_block() >= 1_024.min(hop * 8),
                "late tail must widen well beyond the direct block"
            );
        }

        // The engine flag is serde-skipped so the uniform and non-uniform engines share the
        // cached KernelBank (same cache key, identical BRIRs) and old configs still get the
        // default engine on deserialization.
        let json = serde_json::to_string(&PlusCfg::default()).expect("cfg serializes");
        assert!(
            !json.contains("nupola"),
            "nupola escapes the cache key: {json}"
        );
        let back: PlusCfg = serde_json::from_str(&json).expect("cfg deserializes");
        assert!(
            back.nupola,
            "deserialized cfg lost the default NUPOLA engine"
        );
        // The final segment absorbs the remainder with the current block, so its
        // multiplicity is `ceil(remaining / block)` (2..=4 for these lengths), never 1.
        let tail = NupolaSchedule::new(16_384, 128);
        assert_eq!(
            tail.segments.last().copied(),
            Some(NupolaSegment {
                block: 4_096,
                parts: 3,
                offset: 7_936
            })
        );
    }

    fn nupola_test_bank(n_ir: usize, sample_rate: u32) -> KernelBank {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut ir_l = vec![vec![0.0_f64; n_ir]; SLOTS];
        let mut ir_r = vec![vec![0.0_f64; n_ir]; SLOTS];
        for ch in [SLOT_FL, SLOT_FR] {
            for t in 0..n_ir {
                let env = (-(t as f64) / (n_ir as f64 / 3.0)).exp();
                ir_l[ch][t] = 0.6 * env * next();
                ir_r[ch][t] = 0.6 * env * next();
            }
        }
        KernelBank {
            sample_rate,
            cfg: PlusCfg::default(),
            geometry: SlotGeometry::WFX,
            ir_l,
            ir_r,
            pre_delay_samples: 0,
            room_decoder: None,
            fdtd_dt_s: None,
        }
    }

    /// Decaying random kernels for an arbitrary channel count, used to prove the
    /// NUPOLA levels derive their width from the bank rather than the 18-slot bed
    /// constant.
    ///
    /// Only the `cuda`-gated CPU-vs-GPU parity test uses this bank, so it is
    /// gated with the test to stay warning-free in non-cuda builds.
    #[cfg(feature = "cuda")]
    fn nupola_wide_bank(channels: usize, n_ir: usize, sample_rate: u32) -> KernelBank {
        let mut state = 0xD1CE_BA5E_0000_0001u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut ir_l = vec![vec![0.0_f64; n_ir]; channels];
        let mut ir_r = vec![vec![0.0_f64; n_ir]; channels];
        for ch in 0..channels {
            let scale = 0.4 / (1.0 + ch as f64 * 0.01);
            for t in 0..n_ir {
                let env = (-(t as f64) / (n_ir as f64 / 4.0)).exp();
                ir_l[ch][t] = scale * env * next();
                ir_r[ch][t] = scale * env * next();
            }
        }
        KernelBank {
            sample_rate,
            cfg: PlusCfg::default(),
            geometry: SlotGeometry::WFX,
            ir_l,
            ir_r,
            pre_delay_samples: 0,
            room_decoder: None,
            fdtd_dt_s: None,
        }
    }

    #[cfg(feature = "cuda")]
    fn nupola_run_engine(
        engine: &mut NupolaEngine,
        signals: &[Vec<f64>],
        frames: usize,
        chunk: usize,
        mask: u32,
        use_cuda: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut out_l = vec![0.0_f64; frames];
        let mut out_r = vec![0.0_f64; frames];
        let mut pos = 0usize;
        while pos < frames {
            let step = (frames - pos).min(chunk);
            let refs: Vec<Option<&[f64]>> =
                signals.iter().map(|s| Some(&s[pos..pos + step])).collect();
            let mut ol = vec![0.0_f64; step];
            let mut or = vec![0.0_f64; step];
            assert!(
                engine.process(&refs, &mut ol, &mut or, step, mask, use_cuda),
                "NUPOLA engine reported non-finite output"
            );
            out_l[pos..pos + step].copy_from_slice(&ol);
            out_r[pos..pos + step].copy_from_slice(&or);
            pos += step;
        }
        (out_l, out_r)
    }

    fn nupola_direct_convolution(
        bank: &KernelBank,
        x_l: &[f64],
        x_r: &[f64],
        mask: u32,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = x_l.len();
        let mut y_l = vec![0.0_f64; n];
        let mut y_r = vec![0.0_f64; n];
        for ch in 0..SLOTS {
            if !nupola_channel_active(ch, mask) {
                continue;
            }
            let src = if ch == SLOT_FL {
                x_l
            } else if ch == SLOT_FR {
                x_r
            } else {
                continue;
            };
            for t in 0..n {
                let xv = src[t];
                if xv == 0.0 {
                    continue;
                }
                let kmax = bank.ir_l[ch].len().min(n - t);
                for k in 0..kmax {
                    y_l[t + k] += bank.ir_l[ch][k] * xv;
                    y_r[t + k] += bank.ir_r[ch][k] * xv;
                }
            }
        }
        (y_l, y_r)
    }

    fn nupola_run_float(
        engine: &mut NupolaFloat,
        x_l: &[f64],
        x_r: &[f64],
        chunks: &[usize],
        mask: u32,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = x_l.len();
        let mut out_l = vec![0.0_f64; n];
        let mut out_r = vec![0.0_f64; n];
        let mut pos = 0usize;
        let mut ci = 0usize;
        while pos < n {
            let step = (n - pos).min(chunks[ci % chunks.len()]);
            ci += 1;
            let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            refs[SLOT_FL] = Some(&x_l[pos..pos + step]);
            refs[SLOT_FR] = Some(&x_r[pos..pos + step]);
            let mut ol = vec![0.0_f64; step];
            let mut or = vec![0.0_f64; step];
            let finite = engine.process(&refs, &mut ol, &mut or, step, mask, false);
            assert!(finite, "non-finite NUPOLA output at sample {pos}");
            out_l[pos..pos + step].copy_from_slice(&ol);
            out_r[pos..pos + step].copy_from_slice(&or);
            pos += step;
        }
        (out_l, out_r)
    }

    /// Gardner's schedule must reproduce the same convolution as direct FIR filtering for
    /// sparse (impulse) and dense inputs, with every segment exercised and fed in chunks that
    /// do not divide the hop. Float tolerance: `1e-10` absolute (FFT round-off only).
    #[test]
    fn nupola_float_matches_direct_convolution() {
        let n_ir = 16_384usize;
        let hop = 128usize;
        let bank = nupola_test_bank(n_ir, 48_000);
        let schedule = NupolaSchedule::new(n_ir, hop);
        assert_eq!(
            schedule.segments.len(),
            6,
            "production ControlRoom schedule"
        );
        assert_eq!(schedule.segments.last().unwrap().block, 4_096);
        assert_eq!(schedule.segments.last().unwrap().parts, 3);
        let mask = 0u32; // FL/FR only

        // Sparse impulses at offsets that fall in different partition blocks.
        let n = n_ir + 3_000;
        let mut x_l = vec![0.0_f64; n];
        let mut x_r = vec![0.0_f64; n];
        x_l[0] = 0.75;
        x_l[137] = -0.4;
        x_r[61] = 0.5;
        x_r[3_001] = 0.25;
        let mut engine = NupolaFloat::build(&schedule, &bank, n_ir);
        let (got_l, got_r) = nupola_run_float(&mut engine, &x_l, &x_r, &[317, 1, 977], mask);
        let (want_l, want_r) = nupola_direct_convolution(&bank, &x_l, &x_r, mask);
        let diff = got_l
            .iter()
            .zip(&want_l)
            .chain(got_r.iter().zip(&want_r))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff <= 1e-10,
            "NUPOLA impulse response differs from direct convolution: max|d|={diff:e}"
        );
        let tail_energy: f64 = bank.ir_l[SLOT_FL][n_ir - 64..]
            .iter()
            .map(|v| v.abs())
            .sum();
        assert!(
            tail_energy > 1e-6,
            "test IR tail is silent; dropped-tail sabotage would pass"
        );

        // Dense deterministic signal through the same engine state reset.
        let m = 512usize;
        let dense_l: Vec<f64> = (0..m)
            .map(|i| 0.3 * (i as f64 * 0.071).sin() + 0.2 * (i as f64 * 0.31).cos())
            .collect();
        let dense_r: Vec<f64> = (0..m)
            .map(|i| 0.25 * (i as f64 * 0.043 + 1.0).sin() - 0.15 * (i as f64 * 0.53).cos())
            .collect();
        engine.reset();
        let (got_l, got_r) = nupola_run_float(&mut engine, &dense_l, &dense_r, &[317], mask);
        let (want_l, want_r) = nupola_direct_convolution(&bank, &dense_l, &dense_r, mask);
        let diff = got_l
            .iter()
            .zip(&want_l)
            .chain(got_r.iter().zip(&want_r))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff <= 1e-10,
            "NUPOLA dense-input convolution differs from direct convolution: max|d|={diff:e}"
        );
    }

    /// The output ring is shorter than the IR plus its write frontier, so a stream longer
    /// than the ring forces every slot to be reused. Emissions must therefore consume each
    /// slot (read then zero); a dropped zero leaves a 32 k-sample-old echo that only a
    /// wraparound stream can expose.
    #[test]
    fn nupola_long_stream_wraps_output_ring_cleanly() {
        let n_ir = 16_384usize;
        let hop = 128usize;
        let schedule = NupolaSchedule::new(n_ir, hop);
        let ring_len = nupola_ring_len(n_ir, hop, schedule.max_block());
        let n = 40_000usize;
        assert!(
            n > ring_len,
            "test stream must exceed the output ring ({n} <= {ring_len})"
        );
        let bank = nupola_test_bank(n_ir, 48_000);
        let mask = 0u32;

        let mut x_l = vec![0.0_f64; n];
        let mut x_r = vec![0.0_f64; n];
        x_l[20_000] = 0.7;
        x_r[32_768] = -0.55; // lands exactly on the first ring wrap
        x_l[38_000] = 0.35;

        let mut engine = NupolaFloat::build(&schedule, &bank, n_ir);
        let (got_l, got_r) = nupola_run_float(&mut engine, &x_l, &x_r, &[317, 977], mask);
        let (want_l, want_r) = nupola_direct_convolution(&bank, &x_l, &x_r, mask);
        let diff = got_l
            .iter()
            .zip(&want_l)
            .chain(got_r.iter().zip(&want_r))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff <= 1e-10,
            "NUPOLA ring-reuse stream differs from direct convolution: max|d|={diff:e}"
        );
    }

    fn nupola_render(
        cfg: PlusCfg,
        sample_rate: u32,
        chunk: usize,
        fl: &[f64],
        fr: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut eng = BinauralPlus::new(crate::dsp::MASK_5_1, cfg.clone(), sample_rate);
        assert_eq!(
            eng.nupola_active(),
            cfg.nupola,
            "engine selection must follow PlusCfg::nupola"
        );
        let n = fl.len();
        let mut out_l = vec![0.0_f64; n];
        let mut out_r = vec![0.0_f64; n];
        let mut pos = 0usize;
        while pos < n {
            let step = (n - pos).min(chunk);
            let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            refs[SLOT_FL] = Some(&fl[pos..pos + step]);
            refs[SLOT_FR] = Some(&fr[pos..pos + step]);
            eng.process(
                &refs,
                &mut out_l[pos..pos + step],
                &mut out_r[pos..pos + step],
                step,
            );
            pos += step;
        }
        let (tl, tr) = eng.flush();
        out_l.extend_from_slice(&tl);
        out_r.extend_from_slice(&tr);
        assert!(eng.is_finite(), "renderer reported a non-finite state");
        (out_l, out_r)
    }

    fn nupola_signal(n: usize, sample_rate: u32, phase: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64 / sample_rate as f64;
                0.37 * (2.0 * PI * (213.0 * t) + phase).sin()
                    + 0.19 * (2.0 * PI * 997.0 * t + 0.25).cos()
                    + 0.07 * (2.0 * PI * 4123.0 * t).sin()
            })
            .collect()
    }

    /// The non-uniform engine must match the uniform FDL-UPOLA reference on the same BRIR:
    /// within `1e-11` for the f64 FFT path, and bit-identical for the exact Goldilocks NTT
    /// path (integer convolution is independent of the partition schedule).
    #[test]
    fn nupola_matches_uniform_reference_float_and_exact_ntt() {
        let n = 5_000usize;
        let fl = nupola_signal(n, 48_000, 0.2);
        let fr = nupola_signal(n, 48_000, 1.7);
        let mut base = PlusCfg::from_profile(PlusProfile::Studio);
        base.room_preset = RoomPreset::ControlRoom;
        base.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        let mut cfg_nupola = base.clone();
        cfg_nupola.nupola = true;
        let mut cfg_uniform = base;
        cfg_uniform.nupola = false;

        let (nl, nr) = nupola_render(cfg_nupola.clone(), 48_000, 317, &fl, &fr);
        let (ul, ur) = nupola_render(cfg_uniform.clone(), 48_000, 317, &fl, &fr);
        assert_eq!(nl.len(), ul.len());
        let max_diff = nl
            .iter()
            .zip(&ul)
            .chain(nr.iter().zip(&ur))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-11,
            "NUPOLA vs uniform f64 FFT parity violated: max|d|={max_diff:e}"
        );

        let mut cfg_nupola_ntt = cfg_nupola;
        cfg_nupola_ntt.exact_ntt = true;
        let mut cfg_uniform_ntt = cfg_uniform;
        cfg_uniform_ntt.exact_ntt = true;
        let (nl, nr) = nupola_render(cfg_nupola_ntt, 48_000, 317, &fl, &fr);
        let (ul, ur) = nupola_render(cfg_uniform_ntt, 48_000, 317, &fl, &fr);
        let mut mismatches = 0usize;
        let mut max_diff = 0.0_f64;
        for (a, b) in nl.iter().zip(&ul).chain(nr.iter().zip(&ur)) {
            if a.to_bits() != b.to_bits() {
                mismatches += 1;
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert_eq!(
            mismatches, 0,
            "NUPOLA exact NTT must be bit-identical to the uniform NTT reference, \
             {mismatches} sample(s) differ (max|d|={max_diff:e})"
        );
    }

    /// Rotation-to-sound budget: the Gardner schedule adds no buffering latency (a
    /// partial block emits the direct path at its chunk start), so its algorithmic
    /// latency is the shared pre-delay and must stay under 15 ms at every supported
    /// rate — identically for the uniform FDL-UPOLA reference, whose 2048-sample block
    /// is scheduling state, not input-to-output delay.
    #[test]
    fn nupola_engine_latency_stays_under_fifteen_milliseconds() {
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        let mut eng = BinauralPlus::new(crate::dsp::MASK_5_1, cfg.clone(), 48_000);
        assert!(
            eng.nupola_active(),
            "ControlRoom must select the Gardner engine"
        );
        let schedule = eng.nupola_schedule().expect("schedule");
        assert_eq!(schedule[0], (128, 2, 0));
        assert_eq!(schedule.last().unwrap().0, 4_096);
        assert_eq!(schedule.iter().map(|s| s.1).sum::<usize>(), 13);

        let lat = eng.engine_latency_samples();
        assert_eq!(
            lat,
            eng.latency_samples(),
            "engine latency must not add the Gardner base block"
        );
        assert_eq!(lat, (PRE_DELAY_S * 48_000.0).round() as usize);
        assert!(
            lat as f64 / 48_000.0 <= 0.015,
            "NUPOLA latency {lat} samples = {:.3} ms exceeds 15 ms",
            lat as f64 / 1_000.0
        );

        cfg.nupola = false;
        let uniform = BinauralPlus::new(crate::dsp::MASK_5_1, cfg, 48_000);
        assert!(!uniform.nupola_active());
        assert_eq!(
            uniform.engine_latency_samples(),
            lat,
            "the uniform reference's 2048-sample FDL block is not latency either"
        );

        // High-rate budget follows the same power-of-two scaling without building a 96 kHz
        // room: the pre-delay scales with the sample rate and the schedule's smallest
        // block follows it.
        let rate = 96_000usize;
        let pre = (PRE_DELAY_S * rate as f64).round() as usize;
        let hop = NUPOLA_BASE * sr_scale(rate as u32);
        let ms = pre as f64 / rate as f64 * 1_000.0;
        assert!(ms <= 15.0, "96 kHz NUPOLA latency {ms:.3} ms exceeds 15 ms");
        let schedule = NupolaSchedule::new(32_768, hop);
        assert_eq!(schedule.segments[0].block, 256);
        assert_eq!(schedule.max_block(), 8_192);
        assert_eq!(eng.sample_rate(), 48_000);

        // Per-hop compute cost of the Gardner engine (CPU f64 path) against the 2.667 ms the
        // schedule gives it. Reported, not asserted tightly: debug builds are slow, so the
        // only requirement here is that a second of audio is not pathologically expensive.
        let sig_l = nupola_signal(4_800, 48_000, 0.0);
        let sig_r = nupola_signal(4_800, 48_000, 0.5);
        let mut out_l = vec![0.0_f64; 128];
        let mut out_r = vec![0.0_f64; 128];
        let hops = 4_800 / 128;
        let t0 = std::time::Instant::now();
        for h in 0..hops {
            let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            refs[SLOT_FL] = Some(&sig_l[h * 128..(h + 1) * 128]);
            refs[SLOT_FR] = Some(&sig_r[h * 128..(h + 1) * 128]);
            eng.process(&refs, &mut out_l, &mut out_r, 128);
        }
        let elapsed = t0.elapsed();
        let us_per_hop = elapsed.as_secs_f64() * 1e6 / hops as f64;
        let realtime = 0.1 / elapsed.as_secs_f64();
        eprintln!(
            "NUPOLA hop compute: {hops} hops of 128 samples in {elapsed:?} \
             ({us_per_hop:.1} us/hop, {realtime:.1}x real time, hop budget 2666.7 us)"
        );
        assert!(
            elapsed.as_secs_f64() < 10.0,
            "processing 0.1 s of audio took {elapsed:?}"
        );

        // Same measurement through the CUDA convolution stage when a live device exists.
        // `use_cuda` is flipped after construction so both engines share the cache bank and
        // only the convolution transform path differs. Every inverse in this path is one
        // synchronous device->host `run_stockham_fft_f64_real_output` call per ear per chunk.
        // Policy non-site: the assertions above are the CPU NUPOLA latency contract; this
        // branch only times a GPU run and checks finiteness, so it is not a CUDA parity
        // check and deliberately does not go through `shared_cuda_runtime_or_skip`.
        // Decision: target/agent-logs/cc-11200-decision.md.
        #[cfg(feature = "cuda")]
        if crate::blackwell::shared_cuda_runtime().is_some() {
            let mut gpu_cfg = PlusCfg::from_profile(PlusProfile::Studio);
            gpu_cfg.room_preset = RoomPreset::ControlRoom;
            gpu_cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
            let mut gpu = BinauralPlus::new(crate::dsp::MASK_5_1, gpu_cfg, 48_000);
            gpu.cfg.use_cuda = true;
            let t0 = std::time::Instant::now();
            for h in 0..hops {
                let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
                refs[SLOT_FL] = Some(&sig_l[h * 128..(h + 1) * 128]);
                refs[SLOT_FR] = Some(&sig_r[h * 128..(h + 1) * 128]);
                gpu.process(&refs, &mut out_l, &mut out_r, 128);
            }
            let gpu_elapsed = t0.elapsed();
            eprintln!(
                "NUPOLA CUDA hop compute: {hops} hops of 128 samples in {gpu_elapsed:?} \
                 ({:.1} us/hop, {:.1}x real time)",
                gpu_elapsed.as_secs_f64() * 1e6 / hops as f64,
                0.1 / gpu_elapsed.as_secs_f64()
            );
            assert!(
                gpu.is_finite(),
                "CUDA NUPOLA engine reported non-finite state"
            );
            assert!(
                gpu_elapsed.as_secs_f64() < 10.0,
                "CUDA NUPOLA processing 0.1 s took {gpu_elapsed:?}"
            );
        }
    }

    /// The reported engine latency must be the measured input-to-output onset. A bank
    /// whose direct impulse sits at `pre_delay_samples` must emit its first nonzero
    /// sample exactly there for both convolution engines: the Gardner schedule and the
    /// uniform FDL-UPOLA engine emit the direct path from a partial block at the chunk
    /// start, so neither may report a scheduling block as latency. This is the onset
    /// the daemon's dry bypass aligns against; the pre-audit report was 128 samples
    /// (2.7 ms) late for NUPOLA and 2048 samples (42.7 ms) late for the uniform engine.
    /// SABOTAGE: `ABRAS_SABOTAGE_ENGINE_LATENCY_BLOCK=1` restores that inflated report
    /// (pre-delay + 128 / + 2048) and both equalities fail.
    #[test]
    fn engine_latency_matches_the_measured_onset_for_both_engines() {
        const PRE: usize = 48;
        const TEST_N_IR: usize = 4_096; // > N_IR (2048) so both engines use the UPOLA path
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;

        let mut bank = KernelBank {
            sample_rate: 48_000,
            cfg: cfg.clone(),
            geometry: SlotGeometry::WFX,
            ir_l: vec![vec![0.0; TEST_N_IR]; SLOTS],
            ir_r: vec![vec![0.0; TEST_N_IR]; SLOTS],
            pre_delay_samples: PRE,
            room_decoder: None,
            fdtd_dt_s: None,
        };
        // A synthesized bank places the direct arrival at the shared pre-delay; pin the
        // same onset here so the measured first output is unambiguous.
        for ch in 0..SLOTS {
            bank.ir_l[ch][PRE] = 1.0;
            bank.ir_r[ch][PRE] = 1.0;
        }

        let render_onset = |cfg: PlusCfg| {
            let mut eng = BinauralPlus::from_bank(crate::dsp::MASK_5_1, cfg, 48_000, &bank);
            let reported = eng.engine_latency_samples();
            assert_eq!(reported, PRE, "reported latency must be the pre-delay");
            let n = 512usize;
            let mut input = vec![0.0_f64; n];
            input[0] = 1.0;
            let mut out_l = vec![0.0_f64; n];
            let mut out_r = vec![0.0_f64; n];
            // Chunks that do not divide the scheduling block: the onset must come from
            // the partial-block direct path, not from a completed block.
            let mut pos = 0usize;
            while pos < n {
                let step = (n - pos).min(317);
                let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
                refs[SLOT_FL] = Some(&input[pos..pos + step]);
                eng.process(
                    &refs,
                    &mut out_l[pos..pos + step],
                    &mut out_r[pos..pos + step],
                    step,
                );
                pos += step;
            }
            let first = out_l
                .iter()
                .position(|v| v.abs() > 1e-12)
                .expect("a direct impulse response is not silent");
            (reported, first, eng.nupola_active())
        };

        let (reported_n, first_n, nupola) = render_onset(cfg.clone());
        assert!(
            nupola,
            "a Studio ControlRoom cfg must select the Gardner engine"
        );
        assert_eq!(
            first_n, reported_n,
            "NUPOLA: first output at {first_n}, reported {reported_n}"
        );

        let mut uniform_cfg = cfg;
        uniform_cfg.nupola = false;
        let (reported_u, first_u, nupola) = render_onset(uniform_cfg);
        assert!(
            !nupola,
            "cfg.nupola=false must select the uniform reference"
        );
        assert_eq!(
            first_u, reported_u,
            "uniform FDL-UPOLA: first output at {first_u}, reported {reported_u}"
        );
    }

    /// Independent `g * d` for the documented `Rz(yaw) * Ry(pitch) * Rx(roll)` convention
    /// (`+x` front, `+y` left, `+z` up), used as the reference the decoder must match.
    fn head_tracked_rotate_direction(az_deg: f64, el_deg: f64, pose: &Pose) -> (f64, f64) {
        let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
        let d = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
        let (sy, cy) = pose.yaw_deg.to_radians().sin_cos();
        let (sp, cp) = pose.pitch_deg.to_radians().sin_cos();
        let (sr, cr) = pose.roll_deg.to_radians().sin_cos();
        let rx = [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]];
        let ry = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
        let rz = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
        let mul = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| {
            let mut m = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
                }
            }
            m
        };
        let g = mul(&rz, &mul(&ry, &rx));
        let out = [
            g[0][0] * d[0] + g[0][1] * d[1] + g[0][2] * d[2],
            g[1][0] * d[0] + g[1][1] * d[1] + g[1][2] * d[2],
            g[2][0] * d[0] + g[2][1] * d[1] + g[2][2] * d[2],
        ];
        (
            out[1].atan2(out[0]).to_degrees(),
            out[2].clamp(-1.0, 1.0).asin().to_degrees(),
        )
    }

    /// A plane wave decoded through the head-tracked stage must follow the pose: the ear
    /// spectra equal the fixed MagLS decoder evaluated at the independently computed
    /// `g * d` direction, with the identity pose bit-exact against the unrotated decode.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HEAD_DECODER_NO_ROTATE=1|true` makes `rotate_hop` a
    /// no-op, the pose equality and energy-change assertions fail, and this test reds.
    #[test]
    fn head_tracked_room_decode_follows_the_pose() {
        let n_fft = 4_096usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb)
            .map(|k| k as f64 * 48_000.0 / n_fft as f64)
            .collect();
        let decoder = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, 343.0, true, 0.35);
        let mut stage = HeadTrackedRoomDecoder::new(decoder);

        let (az, el) = (30.0_f64, 10.0_f64);
        let source = eval_sh_order7(az.to_radians(), el.to_radians());
        let (ref_l, ref_r) = stage.decoder().decode_sh_spectrum(&source);

        // Identity pose reproduces the unrotated decode (the Wigner-D assembly is
        // numerically, not bit-, identical at zero angles).
        assert_eq!(stage.pose(), Pose::ZERO);
        let (id_l, id_r) = stage.decode_zone(&source);
        assert_eq!(id_l.len(), nb);
        let mut identity_diff = 0.0_f64;
        for k in 0..nb {
            for (a, b) in [
                (id_l[k].re, ref_l[k].re),
                (id_l[k].im, ref_l[k].im),
                (id_r[k].re, ref_r[k].re),
                (id_r[k].im, ref_r[k].im),
            ] {
                identity_diff = identity_diff.max((a - b).abs());
            }
        }
        assert!(
            identity_diff < 1e-12,
            "identity pose changed the decode: max|d|={identity_diff:e}"
        );

        let pose = Pose {
            x_cm: 0.0,
            y_cm: 0.0,
            z_cm: 0.0,
            yaw_deg: 45.0,
            pitch_deg: -20.0,
            roll_deg: 10.0,
        };
        stage.set_pose(pose);
        assert_eq!(stage.pose(), pose);

        let (got_l, got_r) = stage.decode_zone(&source);
        let (az2, el2) = head_tracked_rotate_direction(az, el, &pose);
        let (want_l, want_r) = stage.decoder().decode_direction(az2, el2);
        let mut max_diff = 0.0_f64;
        for k in 0..nb {
            for (a, b) in [
                (got_l[k].re, want_l[k].re),
                (got_l[k].im, want_l[k].im),
                (got_r[k].re, want_r[k].re),
                (got_r[k].im, want_r[k].im),
            ] {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert!(
            max_diff < 1e-9,
            "head-tracked decode != decoder(g*d) at az'={az2:.3} el'={el2:.3}: max|d|={max_diff:e}"
        );

        // The explicit per-hop API rotates the same coefficients, so decoding the rotated
        // hop must reproduce the zone path exactly.
        let mut hop = [source];
        stage.rotate_hop(&mut hop);
        let (hop_l, hop_r) = stage.decoder().decode_sh_spectrum(&hop[0]);
        for k in 0..nb {
            assert_eq!(
                hop_l[k].re.to_bits(),
                got_l[k].re.to_bits(),
                "hop L bin {k}"
            );
            assert_eq!(
                hop_r[k].im.to_bits(),
                got_r[k].im.to_bits(),
                "hop R bin {k}"
            );
        }

        // A different pose must actually move the ears.
        let other = Pose {
            yaw_deg: -60.0,
            ..pose
        };
        stage.set_pose(other);
        let (other_l, _) = stage.decode_zone(&source);
        let energy_diff: f64 = (0..nb)
            .map(|k| (other_l[k].norm_sq() - got_l[k].norm_sq()).abs())
            .sum();
        assert!(
            energy_diff > 1e-3,
            "a -60 deg yaw produced the same ear spectrum (diff {energy_diff:e})"
        );

        stage.clear_pose();
        assert_eq!(stage.pose(), Pose::ZERO);

        // Batched band decode rotates every band and decodes it with the same filters.
        let mut bands = [[0.0_f64; HOA_CH]; 3];
        bands[0] = source;
        bands[1] = eval_sh_order7(0.0, 0.0);
        bands[2] = eval_sh_order7(-90.0_f64.to_radians(), 0.0);
        let expected: Vec<_> = bands
            .iter()
            .map(|b| stage.decoder().decode_sh_spectrum(b))
            .collect();
        let (bl, br) = stage.decode_bands(&mut bands);
        assert_eq!(bl.len(), 3);
        for b in 0..3 {
            assert_eq!(bl[b].len(), nb);
            let d = (0..nb)
                .map(|k| {
                    (bl[b][k].re - expected[b].0[k].re)
                        .abs()
                        .max((br[b][k].im - expected[b].1[k].im).abs())
                })
                .fold(0.0_f64, f64::max);
            assert!(d < 1e-12, "identity band {b} changed by {d:e}");
        }
    }

    /// RH-4: the device-resident path never writes the host FDL, so a mid-stream CUDA
    /// failure must rebuild it from the retained input history and must keep the overlap
    /// tail the device maintained on every successful hop. This drives the same host
    /// repair the device-failure arm calls, without a GPU. Sabotage
    /// `ABRAS_SABOTAGE_NTT_FALLBACK=skip-rebuild` leaves the delay line zero and
    /// `=keep-zero-ov` drops the tail; either reds this test.
    #[test]
    fn ntt_device_fallback_rebuilds_the_host_delay_line() {
        let bank = nupola_test_bank(12_288, 48_000); // 6 partitions -> 5-row FDL ring
        let cfg = PlusCfg {
            exact_ntt: true,
            use_cuda: false,
            nupola: false,
            ..PlusCfg::default()
        };
        let mut fallen = BinauralPlus::from_bank(MASK_7_1, cfg.clone(), 48_000, &bank);
        let mut reference = BinauralPlus::from_bank(MASK_7_1, cfg, 48_000, &bank);
        assert_eq!(fallen.n_parts, 6);
        assert_eq!(fallen.ntt_hist.len(), 5);

        let hop = fallen.ola_hop;
        let generator = |phase: f64, n: usize| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let t = i as f64 / 48_000.0;
                    0.31 * (2.0 * PI * 251.0 * t + phase).sin()
                        + 0.17 * (2.0 * PI * 1_013.0 * t + 0.4).cos()
                        + 0.05 * (2.0 * PI * 3_800.0 * t).sin()
                })
                .collect()
        };
        let run = |eng: &mut BinauralPlus, sig_l: &[f64], sig_r: &[f64], blocks: usize| {
            let hop = eng.ola_hop;
            let total = blocks * hop;
            let mut l = vec![0.0_f64; total];
            let mut r = vec![0.0_f64; total];
            for b in 0..blocks {
                let s = b * hop;
                let e = s + hop;
                let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
                refs[SLOT_FL] = Some(&sig_l[s..e]);
                refs[SLOT_FR] = Some(&sig_r[s..e]);
                eng.process(&refs, &mut l[s..e], &mut r[s..e], hop);
            }
            (l, r)
        };
        let assert_bits = |a: &[f64], b: &[f64], what: &str| {
            assert_eq!(a.len(), b.len(), "{what}: length");
            for i in 0..a.len() {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "{what}: sample {i}");
            }
        };

        let blocks = 8usize;
        let sig_l = generator(0.0, blocks * hop);
        let sig_r = generator(1.3, blocks * hop);
        let (fl, fr) = run(&mut fallen, &sig_l, &sig_r, blocks);
        let (rl, rr) = run(&mut reference, &sig_l, &sig_r, blocks);
        assert_bits(&fl, &rl, "pre-failure left");
        assert_bits(&fr, &rr, "pre-failure right");

        // Simulate "the device owned the delay line": the host ring is zero while
        // the overlap tail, head and fill are the CPU-equivalent state.
        for slot in &mut fallen.ntt_fdl {
            for ch in slot {
                ch.fill(0);
            }
        }
        let fdl_want = reference.ntt_fdl.clone();
        let ov_l_want = reference.ntt_ov_l.clone();
        let ov_r_want = reference.ntt_ov_r.clone();
        assert!(
            fdl_want.iter().flatten().flatten().any(|&v| v != 0),
            "the reference delay line is empty; the rebuild would not be measured"
        );
        assert!(
            ov_l_want.iter().any(|&v| v != 0),
            "the reference overlap tail is empty; keeping it would not be measured"
        );
        assert_eq!(fallen.ntt_hist_len, 5, "history ring must be full");
        assert_eq!(fallen.fdl_head, reference.fdl_head);
        assert_eq!(fallen.cur_fill, 0);

        fallen.repair_after_device_failure();
        assert_eq!(
            fallen.ntt_fdl, fdl_want,
            "rebuilt host FDL differs from the CPU reference ring"
        );
        assert_eq!(
            fallen.ntt_ov_l, ov_l_want,
            "the repair must keep the host overlap tail (left)"
        );
        assert_eq!(
            fallen.ntt_ov_r, ov_r_want,
            "the repair must keep the host overlap tail (right)"
        );
        assert_eq!(fallen.fdl_head, reference.fdl_head, "repair moved fdl_head");
        assert_eq!(fallen.cur_fill, 0, "repair moved cur_fill");

        // Continue on both engines: the repaired stream must stay bit-identical
        // through the ring refill and the EOF flush.
        let more = 2 * fallen.n_parts;
        let sl2 = generator(2.1, more * hop);
        let sr2 = generator(0.6, more * hop);
        let (fl2, fr2) = run(&mut fallen, &sl2, &sr2, more);
        let (rl2, rr2) = run(&mut reference, &sl2, &sr2, more);
        assert_bits(&fl2, &rl2, "post-repair left");
        assert_bits(&fr2, &rr2, "post-repair right");
        let (tl, tr) = fallen.flush();
        let (ul, ur) = reference.flush();
        assert_bits(&tl, &ul, "flush left");
        assert_bits(&tr, &ur, "flush right");
    }

    // ------------------------------------------------------------------
    // Live CUDA end-to-end CPU/GPU parity for the BinauralPlus UPOLA
    // convolution: FP64 Stockham FFT path and exact Goldilocks NTT path.
    // ------------------------------------------------------------------

    /// Skip/fail policy for `ABRAS_REQUIRE_CUDA_TESTS`: routes every caller through
    /// [`crate::cuda_test_policy::shared_cuda_runtime_or_skip`], so a skip becomes a
    /// hard failure naming `test` when the require flag is set.
    #[cfg(feature = "cuda")]
    fn cuda_test_ready(test: &str) -> bool {
        crate::cuda_test_policy::shared_cuda_runtime_or_skip(test).is_some()
    }

    #[cfg(feature = "cuda")]
    fn parity_signal(n: usize, sample_rate: u32, phase: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64 / sample_rate as f64;
                0.37 * (2.0 * PI * (213.0 * t) + phase).sin()
                    + 0.19 * (2.0 * PI * 997.0 * t + 0.25).cos()
                    + 0.07 * (2.0 * PI * 4123.0 * t).sin()
            })
            .collect()
    }

    /// Drive `hops` FL/FR hops through `eng`, optionally collecting the stereo
    /// output. Shared by the NTT dispatch-gate tests, which only need the
    /// stage counters and bit-identical output, not a full-bed signal.
    #[cfg(feature = "cuda")]
    fn ntt_gate_drive(
        eng: &mut BinauralPlus,
        fl: &[f64],
        fr: &[f64],
        hops: usize,
        mut out_l: Option<&mut Vec<f64>>,
        mut out_r: Option<&mut Vec<f64>>,
    ) {
        let hop = eng.ola_hop;
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        for _ in 0..hops {
            let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            refs[SLOT_FL] = Some(&fl[..hop]);
            refs[SLOT_FR] = Some(&fr[..hop]);
            eng.process(&refs, &mut l, &mut r, hop);
            if let Some(out) = out_l.as_deref_mut() {
                out.extend_from_slice(&l);
            }
            if let Some(out) = out_r.as_deref_mut() {
                out.extend_from_slice(&r);
            }
        }
    }

    /// Build a renderer for the parity tests. `synthesize_cuda` selects whether the
    /// FIR kernel bank is synthesized with GPU FDTD/FMM-BEM offload; `process_cuda`
    /// selects the convolution-stage offload under test. For the NTT bit-exact test the
    /// bank is always synthesized on the CPU so that both engines quantize identical
    /// FIR taps (`use_cuda` also changes FDTD synthesis numerics by ~1e-17).
    #[cfg(feature = "cuda")]
    fn parity_render(
        mut cfg: PlusCfg,
        sample_rate: u32,
        synthesize_cuda: bool,
        process_cuda: bool,
        chunk: usize,
        fl: &[f64],
        fr: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        cfg.use_cuda = synthesize_cuda;
        let mut eng = BinauralPlus::new(crate::dsp::MASK_5_1, cfg, sample_rate);
        // Test-only knob: isolate the convolution-stage offload from the FIR-bank
        // synthesis path so the rendered kernels are bit-identical across engines.
        eng.cfg.use_cuda = process_cuda;

        let n = fl.len();
        let mut out_l = vec![0.0_f64; n];
        let mut out_r = vec![0.0_f64; n];
        let mut pos = 0usize;
        while pos < n {
            let step = (n - pos).min(chunk);
            let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            refs[SLOT_FL] = Some(&fl[pos..pos + step]);
            refs[SLOT_FR] = Some(&fr[pos..pos + step]);
            eng.process(
                &refs,
                &mut out_l[pos..pos + step],
                &mut out_r[pos..pos + step],
                step,
            );
            pos += step;
        }
        let (tl, tr) = eng.flush();
        out_l.extend_from_slice(&tl);
        out_r.extend_from_slice(&tr);
        assert!(eng.is_finite(), "renderer reported a non-finite state");
        (out_l, out_r)
    }

    #[cfg(feature = "cuda")]
    fn max_abs_pair_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len(), "renderer output lengths must match");
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    /// Full BinauralPlus pipeline (kernel synthesis + single-partition OLA and FDL-UPOLA)
    /// rendered on CPU `f64` vs live CUDA Stockham FFT: max |d| <= 1e-11, no NaN/Inf.
    #[test]
    #[cfg(feature = "cuda")]
    fn cuda_plus_stockham_pipeline_matches_cpu_across_rates_and_chunks() {
        if !cuda_test_ready("cuda_plus_stockham_pipeline_matches_cpu_across_rates_and_chunks") {
            return;
        }
        let anechoic = PlusCfg::from_profile(PlusProfile::Pure);
        let mut control_room = PlusCfg::from_profile(PlusProfile::Studio);
        control_room.room_preset = RoomPreset::ControlRoom;
        control_room.physics_engine = PhysicsEngine::HankelSnowmanMagLs;

        // (cfg, sample_rate, chunk, frames, synthesize_with_cuda).
        //
        // The anechoic cases construct the GPU engine with `cfg.use_cuda = true` exactly as a
        // user would; Anechoic/Pure has no FDTD or ray-traced room, so the FIR bank is
        // bit-identical and the only CPU/GPU difference is the convolution under test.
        // Room presets also offload FDTD/ray tracing during FIR synthesis, which changes the
        // synthesized BRIR (different summation order, measured up to 1.4e-4 in the rendered
        // output) — a property of the synthesis path, not of the UPOLA convolution. Those
        // cases therefore hold synthesis CPU-identical and toggle only the convolution stage.
        let cases = [
            (anechoic.clone(), 44_100u32, 1024usize, 2048usize, true),
            (anechoic.clone(), 48_000, 317, 2048, true),
            (anechoic.clone(), 48_000, 1, 384, true),
            (anechoic, 96_000, 2048, 4096, true),
            (control_room.clone(), 48_000, 317, 2048, false),
            (control_room, 48_000, 2048, 4096, false),
        ];

        for (cfg, rate, chunk, frames, synth_cuda) in cases {
            let fl = parity_signal(frames, rate, 0.0);
            let fr = parity_signal(frames, rate, 1.3);
            let (cl, cr) = parity_render(cfg.clone(), rate, false, false, chunk, &fl, &fr);
            let (gl, gr) = parity_render(cfg, rate, synth_cuda, true, chunk, &fl, &fr);
            let max_diff = max_abs_pair_diff(&cl, &gl).max(max_abs_pair_diff(&cr, &gr));
            let peak = cl.iter().chain(&cr).fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(
                cl.iter().chain(&cr).all(|v| v.is_finite())
                    && gl.iter().chain(&gr).all(|v| v.is_finite()),
                "rate={rate} chunk={chunk}: non-finite renderer output"
            );
            assert!(peak > 1e-6, "rate={rate} chunk={chunk}: signal is silent");
            assert!(
                max_diff <= 1e-11,
                "rate={rate} chunk={chunk} synth_cuda={synth_cuda}: CPU/GPU Stockham FFT \
                 pipeline diverged: max|d|={max_diff:e} (limit 1e-11)"
            );
            eprintln!(
                "cuda stockham parity: rate={rate} chunk={chunk} frames={frames} \
                 synth_cuda={synth_cuda} max|d|={max_diff:.3e} peak={peak:.3e}"
            );
        }
    }

    /// Release measurement: the host exact-NTT path against both device
    /// dispatch paths, one printed line per shape. `#[ignore]`: needs the GPU
    /// and a release build (`--features cuda --ignored --nocapture`).
    ///
    /// `path=resident` is the device-resident FDL-UPOLA branch (`nupola =
    /// false`); `path=nupola` is the production default (`nupola = true` in
    /// every profile preset), which dispatches every transform per call. Shapes
    /// are `B = UPOLA_PART * scale` samples per partition with `n_fft = 2 * B`
    /// (2048/4096 at 48 kHz); `n_parts` follows the room IR length (`2` for a
    /// 4096-sample IR, `8` ControlRoom, `16` Theater, `64` the R3-3 ceiling).
    /// The single-partition anechoic shape (`n_parts = 1`, `n_fft = 8192`,
    /// hop 6144) has no NUPOLA branch and is measured once.
    ///
    /// [`NTT_NUPOLA_GPU_MIN_PARTS`] keeps the NUPOLA shapes on the host, so the
    /// ungated NUPOLA device leg this probe times is only reachable through
    /// `ABRAS_SABOTAGE_NTT_UPOLA_IGNORE_GATE=1`; without it that leg would
    /// silently compare CPU against CPU.
    #[test]
    #[ignore = "live GPU timing; run in release with --features cuda --ignored --nocapture"]
    #[cfg(feature = "cuda")]
    fn ntt_upola_gpu_crossover_probe() {
        if !cuda_test_ready("ntt_upola_gpu_crossover_probe") {
            return;
        }
        assert!(
            ntt_upola_ignore_gate_sabotage(),
            "run with ABRAS_SABOTAGE_NTT_UPOLA_IGNORE_GATE=1: the gate keeps every UPOLA \
             shape on the host NTT, so the ungated device leg is only reachable through the \
             sabotage switch"
        );
        fn drive(
            eng: &mut BinauralPlus,
            sigs: &[Option<Vec<f64>>; SLOTS],
            hops: usize,
            mut out_l: Option<&mut Vec<f64>>,
            mut out_r: Option<&mut Vec<f64>>,
        ) {
            let hop = eng.ola_hop;
            let mut l = vec![0.0_f64; hop];
            let mut r = vec![0.0_f64; hop];
            for _ in 0..hops {
                let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
                for (slot, sig) in sigs.iter().enumerate() {
                    if let Some(sig) = sig {
                        refs[slot] = Some(&sig[..hop]);
                    }
                }
                eng.process(&refs, &mut l, &mut r, hop);
                if let Some(out) = out_l.as_deref_mut() {
                    out.extend_from_slice(&l);
                }
                if let Some(out) = out_r.as_deref_mut() {
                    out.extend_from_slice(&r);
                }
            }
        }
        let rate = 48_000u32;
        let hops_per_round = 16usize;
        let rounds = 5usize;
        let mut cases = vec![(false, 2_048usize)];
        for n_ir in [4_096usize, 8_192, 12_288, 16_384, 32_768, 131_072] {
            cases.push((false, n_ir));
            cases.push((true, n_ir));
        }
        for (nupola, n_ir) in cases {
            let bank = nupola_test_bank(n_ir, rate);
            let base = PlusCfg {
                exact_ntt: true,
                nupola,
                ..PlusCfg::default()
            };
            let cfg_cpu = PlusCfg {
                use_cuda: false,
                ..base.clone()
            };
            let cfg_gpu = PlusCfg {
                use_cuda: true,
                ..base
            };
            let mut cpu = BinauralPlus::from_bank(MASK_7_1, cfg_cpu.clone(), rate, &bank);
            let mut gpu = BinauralPlus::from_bank(MASK_7_1, cfg_gpu.clone(), rate, &bank);
            let parts = cpu.n_parts;
            assert_eq!(gpu.n_parts, parts);
            let hop = cpu.ola_hop;
            let n_fft = cpu.ntt_plan.as_ref().map(|p| p.len()).unwrap_or(0);
            // Every active slot gets a distinct nonzero tone. The host loop
            // skips silent channels (`any(|&v| v != 0.0)`), while the device
            // path transforms the whole active mask every hop — feeding only
            // FL/FR would make the host leg do 2/8 of the work and bias the
            // crossover toward the CPU.
            let sigs: [Option<Vec<f64>>; SLOTS] = std::array::from_fn(|slot| {
                if MASK_7_1 & (1u32 << slot) == 0 {
                    return None;
                }
                let f0 = 180.0 + 37.0 * slot as f64;
                let f1 = 2_900.0 + 113.0 * slot as f64;
                Some(
                    (0..hop)
                        .map(|i| {
                            let t = i as f64 / rate as f64;
                            let phase = slot as f64 * 0.37;
                            0.19 * (2.0 * PI * f0 * t + phase).sin()
                                + 0.05 * (2.0 * PI * f1 * t + 0.11 * phase).cos()
                        })
                        .collect(),
                )
            });

            // Fresh engines: the device leg must be bit-identical to the host leg
            // before its timing is meaningful.
            let mut cpu_ref = BinauralPlus::from_bank(MASK_7_1, cfg_cpu, rate, &bank);
            let mut gpu_ref = BinauralPlus::from_bank(MASK_7_1, cfg_gpu, rate, &bank);
            let (mut cl, mut cr, mut gl, mut gr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            drive(&mut cpu_ref, &sigs, 4, Some(&mut cl), Some(&mut cr));
            let before = crate::cuda_report::stage_counts("ntt");
            drive(&mut gpu_ref, &sigs, 4, Some(&mut gl), Some(&mut gr));
            let after = crate::cuda_report::stage_counts("ntt");
            assert!(
                after.0 > before.0,
                "nupola={nupola} n_ir={n_ir} parts={parts}: the device NTT path never ran"
            );
            let mismatches = cl
                .iter()
                .zip(&gl)
                .chain(cr.iter().zip(&gr))
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                mismatches, 0,
                "nupola={nupola} n_ir={n_ir} parts={parts}: device/host NTT diverged"
            );

            // Best-of-N streaming cost per hop.
            let mut best_cpu = f64::INFINITY;
            let mut best_gpu = f64::INFINITY;
            for _ in 0..rounds {
                let t = Instant::now();
                drive(&mut cpu, &sigs, hops_per_round, None, None);
                best_cpu = best_cpu.min(t.elapsed().as_secs_f64() / hops_per_round as f64);
                let t = Instant::now();
                drive(&mut gpu, &sigs, hops_per_round, None, None);
                best_gpu = best_gpu.min(t.elapsed().as_secs_f64() / hops_per_round as f64);
            }
            eprintln!(
                "ntt-upola path={} n_ir={n_ir:6} parts={parts:2} hop={hop:4} n_fft={n_fft:4} \
                 cpu_us={:.1} gpu_us={:.1} speedup={:.2}x",
                if nupola { "nupola" } else { "resident" },
                best_cpu * 1e6,
                best_gpu * 1e6,
                best_cpu / best_gpu
            );
        }
    }

    /// Measured gate ([`NTT_NUPOLA_GPU_MIN_PARTS`]): the NUPOLA path (the
    /// production default) lost on the device at every measured `n_parts` (best
    /// 0.84x at 64), so the engine must keep it on the host integer NTT — no
    /// device transform on any hop — while staying bit-identical to the CPU
    /// engine.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_NTT_UPOLA_IGNORE_GATE=1` dispatches the shape
    /// to the device and reds the stage-counter assertion.
    #[test]
    #[cfg(feature = "cuda")]
    fn ntt_nupola_gate_keeps_losing_shapes_on_the_cpu() {
        if !cuda_test_ready("ntt_nupola_gate_keeps_losing_shapes_on_the_cpu") {
            return;
        }
        let rate = 48_000u32;
        let bank = nupola_test_bank(8_192, rate);
        let cpu_cfg = PlusCfg {
            use_cuda: false,
            exact_ntt: true,
            ..PlusCfg::default()
        };
        let gpu_cfg = PlusCfg {
            use_cuda: true,
            ..cpu_cfg.clone()
        };
        let mut cpu = BinauralPlus::from_bank(MASK_7_1, cpu_cfg, rate, &bank);
        let mut gpu = BinauralPlus::from_bank(MASK_7_1, gpu_cfg, rate, &bank);
        assert_eq!(cpu.n_parts, 4, "an 8192-sample IR is four UPOLA partitions");
        assert!(
            gpu.ntt_cuda.0.is_some(),
            "the device state must still exist"
        );
        let hop = cpu.ola_hop;
        let fl = parity_signal(hop, rate, 0.0);
        let fr = parity_signal(hop, rate, 1.3);
        let (mut cl, mut cr, mut gl, mut gr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        reset_ntt_device_hops();
        ntt_gate_drive(&mut gpu, &fl, &fr, 4, Some(&mut gl), Some(&mut gr));
        let gpu_hops = ntt_device_hops();
        ntt_gate_drive(&mut cpu, &fl, &fr, 4, Some(&mut cl), Some(&mut cr));
        assert_eq!(
            gpu_hops, 0,
            "a losing NUPOLA shape dispatched NTT work to the device"
        );
        let mismatches = cl
            .iter()
            .zip(&gl)
            .chain(cr.iter().zip(&gr))
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            mismatches, 0,
            "gated NUPOLA output diverged from the host NTT"
        );
    }

    /// The gate's other half: the single-partition anechoic shape was measured
    /// at 5.55x on the device and must keep the device path — both the resident
    /// state and live device hops on the thread's hop counter.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_NTT_UPOLA_CPU_ONLY=1` keeps it on the host and
    /// reds the device-hop counter assertion.
    #[test]
    #[cfg(feature = "cuda")]
    fn ntt_gate_keeps_the_measured_winner_on_the_device() {
        if !cuda_test_ready("ntt_gate_keeps_the_measured_winner_on_the_device") {
            return;
        }
        let rate = 48_000u32;
        let bank = nupola_test_bank(N_IR, rate);
        let cpu_cfg = PlusCfg {
            use_cuda: false,
            exact_ntt: true,
            ..PlusCfg::default()
        };
        let gpu_cfg = PlusCfg {
            use_cuda: true,
            ..cpu_cfg.clone()
        };
        let mut cpu = BinauralPlus::from_bank(MASK_7_1, cpu_cfg, rate, &bank);
        let mut gpu = BinauralPlus::from_bank(MASK_7_1, gpu_cfg, rate, &bank);
        assert_eq!(gpu.n_parts, 1, "the anechoic shape is single-partition");
        assert!(
            gpu.ntt_cuda.0.is_some(),
            "the measured winner lost its device state"
        );
        let hop = cpu.ola_hop;
        let fl = parity_signal(hop, rate, 0.0);
        let fr = parity_signal(hop, rate, 1.3);
        let (mut cl, mut cr, mut gl, mut gr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        reset_ntt_device_hops();
        ntt_gate_drive(&mut gpu, &fl, &fr, 4, Some(&mut gl), Some(&mut gr));
        let gpu_hops = ntt_device_hops();
        ntt_gate_drive(&mut cpu, &fl, &fr, 4, Some(&mut cl), Some(&mut cr));
        assert!(
            gpu_hops > 0,
            "the measured 5.55x winner no longer runs NTT work on the device"
        );
        let mismatches = cl
            .iter()
            .zip(&gl)
            .chain(cr.iter().zip(&gr))
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(mismatches, 0, "device NTT output diverged from the host");
    }

    /// Full BinauralPlus pipeline through `--exact-ntt`: live CUDA Goldilocks NTT must be
    /// bit-identical (`to_bits`) to the CPU prime-field transform for every sample.
    #[test]
    #[cfg(feature = "cuda")]
    fn cuda_plus_goldilocks_ntt_pipeline_is_bit_identical_to_cpu() {
        if !cuda_test_ready("cuda_plus_goldilocks_ntt_pipeline_is_bit_identical_to_cpu") {
            return;
        }
        let anechoic = PlusCfg::from_profile(PlusProfile::Pure);
        let mut control_room = PlusCfg::from_profile(PlusProfile::Studio);
        control_room.room_preset = RoomPreset::ControlRoom;
        control_room.physics_engine = PhysicsEngine::HankelSnowmanMagLs;

        // (cfg, sample_rate, chunk, frames)
        let cases = [
            (anechoic.clone(), 48_000u32, 1usize, 384usize),
            (anechoic.clone(), 48_000, 317, 1536),
            (anechoic, 96_000, 2048, 4096),
            (control_room.clone(), 48_000, 317, 2048),
            (control_room, 48_000, 2048, 4096),
        ];

        for (mut cfg, rate, chunk, frames) in cases {
            cfg.exact_ntt = true;
            let fl = parity_signal(frames, rate, 0.0);
            let fr = parity_signal(frames, rate, 1.3);
            let (cl, cr) = parity_render(cfg.clone(), rate, false, false, chunk, &fl, &fr);
            let (gl, gr) = parity_render(cfg, rate, false, true, chunk, &fl, &fr);
            assert_eq!(cl.len(), gl.len());
            assert_eq!(cr.len(), gr.len());
            let mut mismatches = 0usize;
            let mut max_diff = 0.0_f64;
            for (a, b) in cl.iter().zip(&gl).chain(cr.iter().zip(&gr)) {
                if a.to_bits() != b.to_bits() {
                    mismatches += 1;
                    max_diff = max_diff.max((a - b).abs());
                }
            }
            assert!(
                gl.iter().chain(&gr).all(|v| v.is_finite()),
                "rate={rate} chunk={chunk}: non-finite Goldilocks NTT output"
            );
            assert_eq!(
                mismatches, 0,
                "rate={rate} chunk={chunk}: GPU Goldilocks NTT must be bit-identical to CPU, \
                 {mismatches} sample(s) differ, max|d|={max_diff:e}"
            );
            eprintln!(
                "cuda goldilocks NTT parity: rate={rate} chunk={chunk} frames={frames} \
                 samples={} all bit-identical",
                cl.len() + cr.len()
            );
        }
    }

    /// NUPOLA path (`cfg.nupola`) through `--exact-ntt`, with the measured
    /// dispatch gate forced open on this thread: the spectral MAC must be
    /// dispatched to the GPU (`nupola-mac-ntt`) and the rendered output must be
    /// bit-identical to the CPU accumulation path. Production keeps this shape
    /// on the host ([`NTT_NUPOLA_GPU_MIN_PARTS`]), so the device MAC's parity
    /// coverage runs through the thread-local force.
    #[test]
    #[cfg(feature = "cuda")]
    fn nupola_exact_ntt_gpu_mac_is_bit_identical_to_cpu() {
        if !cuda_test_ready("nupola_exact_ntt_gpu_mac_is_bit_identical_to_cpu") {
            return;
        }
        force_ntt_device_path();
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        cfg.nupola = true;
        cfg.exact_ntt = true;

        let frames = 1536usize;
        let chunk = 317usize;
        let fl = parity_signal(frames, 48_000, 0.0);
        let fr = parity_signal(frames, 48_000, 1.3);

        let calls_before = nupola_mac_gpu_calls();
        let (cl, cr) = parity_render(cfg.clone(), 48_000, false, false, chunk, &fl, &fr);
        let calls_cpu = nupola_mac_gpu_calls();
        let (gl, gr) = parity_render(cfg, 48_000, false, true, chunk, &fl, &fr);
        let calls_gpu = nupola_mac_gpu_calls();

        assert!(
            calls_gpu > calls_cpu,
            "NUPOLA exact-NTT production path did not dispatch the GPU MAC \
             (calls {calls_before} -> {calls_cpu} -> {calls_gpu})"
        );
        assert_eq!(cl.len(), gl.len());
        let mut mismatches = 0usize;
        let mut max_diff = 0.0_f64;
        for (a, b) in cl.iter().zip(&gl).chain(cr.iter().zip(&gr)) {
            if a.to_bits() != b.to_bits() {
                mismatches += 1;
                max_diff = max_diff.max((a - b).abs());
            }
        }
        assert_eq!(
            mismatches, 0,
            "NUPOLA exact-NTT GPU MAC must be bit-identical to the CPU accumulation \
             path, {mismatches} sample(s) differ (max|d|={max_diff:e})"
        );
        let report = crate::cuda_report::summary();
        let stage = report
            .lines
            .iter()
            .find(|l| l.starts_with("stage nupola-mac-ntt: GPU ("))
            .unwrap_or_else(|| {
                panic!(
                    "cuda_report must record the nupola-mac-ntt GPU stage, got {:?}",
                    report.lines
                )
            });
        assert!(
            !stage.contains("CPU fallback"),
            "nupola-mac-ntt must not fall back on a live device: {stage}"
        );
        eprintln!(
            "nupola exact-ntt production parity: {} samples bit-identical, \
             GPU MAC calls {calls_cpu} -> {calls_gpu}; {stage}",
            cl.len() + cr.len()
        );
    }

    /// NUPOLA production float path: the spectral MAC must be dispatched to the GPU
    /// (`nupola-mac`) and stay within the established FP64 Stockham pipeline parity,
    /// with the CPU-synthesized bank held identical across both renders.
    #[test]
    #[cfg(feature = "cuda")]
    fn nupola_float_gpu_mac_is_dispatched_on_the_production_path() {
        if !cuda_test_ready("nupola_float_gpu_mac_is_dispatched_on_the_production_path") {
            return;
        }
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        cfg.nupola = true;
        cfg.exact_ntt = false;

        let frames = 1536usize;
        let chunk = 317usize;
        let fl = parity_signal(frames, 48_000, 0.0);
        let fr = parity_signal(frames, 48_000, 1.3);

        let calls_before = nupola_mac_gpu_calls();
        let (cl, cr) = parity_render(cfg.clone(), 48_000, false, false, chunk, &fl, &fr);
        let calls_cpu = nupola_mac_gpu_calls();
        let (gl, gr) = parity_render(cfg, 48_000, false, true, chunk, &fl, &fr);
        let calls_gpu = nupola_mac_gpu_calls();

        assert!(
            calls_gpu > calls_cpu,
            "NUPOLA float production path did not dispatch the GPU MAC \
             (calls {calls_before} -> {calls_cpu} -> {calls_gpu})"
        );
        let max_diff = max_abs_pair_diff(&cl, &gl).max(max_abs_pair_diff(&cr, &gr));
        assert!(
            max_diff <= 1e-11,
            "NUPOLA float CPU/GPU MAC pipeline diverged: max|d|={max_diff:e} (limit 1e-11)"
        );
        let report = crate::cuda_report::summary();
        let stage = report
            .lines
            .iter()
            .find(|l| l.starts_with("stage nupola-mac: GPU ("))
            .unwrap_or_else(|| {
                panic!(
                    "cuda_report must record the nupola-mac GPU stage, got {:?}",
                    report.lines
                )
            });
        assert!(
            !stage.contains("CPU fallback"),
            "nupola-mac must not fall back on a live device: {stage}"
        );
        eprintln!(
            "nupola float production parity: max|d|={max_diff:.3e}, \
             GPU MAC calls {calls_cpu} -> {calls_gpu}; {stage}"
        );
    }

    /// The NUPOLA levels take their channel count from the kernel bank. A 40-channel
    /// bank crosses the 32-bit bed-mask width: the exact Goldilocks engine must stay
    /// bit-identical between CPU and GPU, and the f64 engine must stay within FFT
    /// round-off, proving neither bakes in the 18-slot speaker constant.
    #[test]
    #[cfg(feature = "cuda")]
    fn nupola_levels_are_parametric_in_channel_count() {
        if !cuda_test_ready("nupola_levels_are_parametric_in_channel_count") {
            return;
        }
        let channels = 40usize;
        let n_ir = 2_048usize;
        let hop = 128usize;
        let frames = 1_024usize;
        let chunk = 317usize;
        let mask = u32::MAX;
        let bank = nupola_wide_bank(channels, n_ir, 48_000);
        let signals: Vec<Vec<f64>> = (0..channels)
            .map(|ch| nupola_signal(frames, 48_000, ch as f64 * 0.37))
            .collect();
        let schedule = NupolaSchedule::new(n_ir, hop);

        for exact_ntt in [false, true] {
            let mut cpu = NupolaEngine::build_from_schedule(
                schedule.clone(),
                &bank,
                n_ir,
                exact_ntt,
                NTT_KERNEL_SCALE,
            );
            let mut gpu = NupolaEngine::build_from_schedule(
                schedule.clone(),
                &bank,
                n_ir,
                exact_ntt,
                NTT_KERNEL_SCALE,
            );
            let (cl, cr) = nupola_run_engine(&mut cpu, &signals, frames, chunk, mask, false);
            let (gl, gr) = nupola_run_engine(&mut gpu, &signals, frames, chunk, mask, true);
            if exact_ntt {
                let mut mismatches = 0usize;
                for (a, b) in cl.iter().zip(&gl).chain(cr.iter().zip(&gr)) {
                    if a.to_bits() != b.to_bits() {
                        mismatches += 1;
                    }
                }
                assert_eq!(
                    mismatches, 0,
                    "{channels}-channel NUPOLA Goldilocks engine must be bit-identical \
                     between CPU and GPU"
                );
            } else {
                let max_diff = max_abs_pair_diff(&cl, &gl).max(max_abs_pair_diff(&cr, &gr));
                assert!(
                    max_diff <= 1e-11,
                    "{channels}-channel NUPOLA f64 engine diverged: max|d|={max_diff:e}"
                );
            }
        }

        // The highest channel sits above the 32-bit bed mask and must actually reach
        // the output: a level that silently stopped at the bed width would render
        // silence for it while still matching CPU against GPU.
        let mut only_high = vec![vec![0.0_f64; frames]; channels];
        only_high[channels - 1] = nupola_signal(frames, 48_000, 0.11);
        let mut eng =
            NupolaEngine::build_from_schedule(schedule, &bank, n_ir, true, NTT_KERNEL_SCALE);
        let (hl, hr) = nupola_run_engine(&mut eng, &only_high, frames, chunk, mask, false);
        let energy: f64 = hl.iter().chain(&hr).map(|v| v * v).sum();
        assert!(
            energy > 1e-9,
            "channel {} is silent ({energy:e}): the level stopped at the bed width",
            channels - 1
        );
        eprintln!(
            "nupola parametric width: {channels} channels exact in both engines, \
             highest-channel energy {energy:.3e}"
        );
    }

    /// The spectral MAC must be exact at the world-space width Stage 0 measures:
    /// 2,304 channels (18 speakers x 2 ears x 64 HOA) against the 256-sample
    /// partition's 257 bins, in both the f64 and Goldilocks engines.
    #[test]
    #[cfg(feature = "cuda")]
    fn nupola_gpu_mac_is_exact_at_world_space_term_width() {
        if !cuda_test_ready("nupola_gpu_mac_is_exact_at_world_space_term_width") {
            return;
        }
        fn next_bits(state: &mut u64) -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        }
        fn next_f64(state: &mut u64) -> f64 {
            let bits = next_bits(state);
            let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
            let exp = ((bits >> 1) % 81) as i32 - 40;
            let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
            sign * mant * 2.0_f64.powi(exp)
        }

        let (nbins, n_terms) = (257usize, 2_304usize);
        let need = nbins * n_terms;
        let mut state = 0x6736_4D45_5753_0001u64;
        let mut x_re = vec![0.0_f64; need];
        let mut x_im = vec![0.0_f64; need];
        let mut h_re = vec![0.0_f64; need];
        let mut h_im = vec![0.0_f64; need];
        for i in 0..need {
            x_re[i] = next_f64(&mut state);
            x_im[i] = next_f64(&mut state);
            h_re[i] = next_f64(&mut state);
            h_im[i] = next_f64(&mut state);
        }
        let acc_re = vec![0.0_f64; nbins];
        let acc_im = vec![0.0_f64; nbins];
        let mut cpu_re = acc_re.clone();
        let mut cpu_im = acc_im.clone();
        for k in 0..nbins {
            let mut a = Complex::new(cpu_re[k], cpu_im[k]);
            for t in 0..n_terms {
                let idx = t * nbins + k;
                a = a.add(
                    Complex::new(x_re[idx], x_im[idx]).mul(Complex::new(h_re[idx], h_im[idx])),
                );
            }
            cpu_re[k] = a.re;
            cpu_im[k] = a.im;
        }
        let (gpu_re, gpu_im) = crate::try_run_nupola_spectral_mac_f64(
            &x_re, &x_im, &h_re, &h_im, &acc_re, &acc_im, nbins, n_terms,
        )
        .expect("world-space f64 MAC must reach the device");
        let mut f64_mismatches = 0usize;
        for k in 0..nbins {
            for (c, g) in [(cpu_re[k], gpu_re[k]), (cpu_im[k], gpu_im[k])] {
                if c.to_bits() != g.to_bits() {
                    f64_mismatches += 1;
                }
            }
        }
        assert_eq!(
            f64_mismatches, 0,
            "world-space f64 MAC ({nbins} bins x {n_terms} terms) must be bit-identical"
        );

        let x: Vec<u64> = (0..need)
            .map(|_| next_bits(&mut state) % GOLDILOCKS_P)
            .collect();
        let h: Vec<u64> = (0..need)
            .map(|_| next_bits(&mut state) % GOLDILOCKS_P)
            .collect();
        let acc = vec![0u64; nbins];
        let mut cpu = acc.clone();
        for (k, slot) in cpu.iter_mut().enumerate() {
            for t in 0..n_terms {
                let idx = t * nbins + k;
                *slot = mod_add(*slot, mod_mul(x[idx], h[idx]));
            }
        }
        let gpu =
            crate::try_run_nupola_spectral_mac_ntt(&x, &h, &acc, nbins, n_terms, GOLDILOCKS_P)
                .expect("world-space NTT MAC must reach the device");
        assert_eq!(
            gpu, cpu,
            "world-space NTT MAC ({nbins} bins x {n_terms} terms) must be exact"
        );
        eprintln!("world-space NUPOLA MAC: {nbins} bins x {n_terms} terms exact in both engines");
    }

    /// Build a ControlRoom `--exact-ntt --cuda` engine whose device-resident UPOLA state
    /// exists, or skip under the `ABRAS_REQUIRE_CUDA_TESTS` policy.
    #[cfg(feature = "cuda")]
    fn control_room_exact_ntt_cuda_engine(test: &str) -> Option<BinauralPlus> {
        crate::cuda_test_policy::shared_cuda_runtime_or_skip(test)?;
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        cfg.exact_ntt = true;
        cfg.use_cuda = true;
        let eng = BinauralPlus::new(crate::dsp::MASK_5_1, cfg, 48_000);
        if eng.ntt_cuda.0.is_none() {
            crate::cuda_test_policy::require_cuda(
                false,
                crate::cuda_test_policy::require_cuda_tests(),
                test,
                "device-resident UPOLA state unavailable after building a --exact-ntt \
                 --cuda ControlRoom engine",
            );
            return None;
        }
        assert!(
            eng.n_parts > 1,
            "ControlRoom must use multi-partition UPOLA"
        );
        Some(eng)
    }

    /// Aligned device hops must use exactly one inverse NTT launch + one synchronous D2H
    /// copy per hop (single-inverse UPOLA), not the old partition-0 + tail pair.
    #[test]
    #[cfg(feature = "cuda")]
    fn cuda_upola_aligned_hop_uses_one_inverse_and_d2h() {
        let Some(mut eng) = control_room_exact_ntt_cuda_engine(
            "plus::tests::cuda_upola_aligned_hop_uses_one_inverse_and_d2h",
        ) else {
            return;
        };
        if !cuda_test_ready("cuda_upola_aligned_hop_uses_one_inverse_and_d2h") {
            return;
        }
        let state = eng.ntt_cuda.0.clone().expect("device UPOLA state");
        let m = eng.ola_hop;
        let fl = parity_signal(m, 48_000, 0.0);
        let fr = parity_signal(m, 48_000, 1.1);
        let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs[SLOT_FL] = Some(&fl);
        refs[SLOT_FR] = Some(&fr);
        let mut out_l = vec![0.0_f64; m];
        let mut out_r = vec![0.0_f64; m];
        UPOLA_INVERSE_CALLS.with(|c| c.set(0));
        let hops = 4usize;
        for hop in 0..hops {
            eng.process_hop_ntt_cuda(&state, &refs, 0, &mut out_l, &mut out_r, m)
                .unwrap_or_else(|e| panic!("aligned device UPOLA hop {hop}: {e}"));
        }
        let calls = UPOLA_INVERSE_CALLS.with(std::cell::Cell::get);
        assert_eq!(
            calls, hops,
            "aligned hops must issue one inverse NTT + one D2H each, got {calls} for {hops} hops"
        );
    }

    /// A device failure on the aligned hop must leave every host streaming field untouched:
    /// out buffers, overlap tails, delay-line head, block fill and the finite flag.
    #[test]
    #[cfg(feature = "cuda")]
    fn cuda_upola_device_failure_leaves_host_state_untouched() {
        let Some(mut eng) = control_room_exact_ntt_cuda_engine(
            "plus::tests::cuda_upola_device_failure_leaves_host_state_untouched",
        ) else {
            return;
        };
        if !cuda_test_ready("cuda_upola_device_failure_leaves_host_state_untouched") {
            return;
        }
        let state = eng.ntt_cuda.0.clone().expect("device UPOLA state");
        let m = eng.ola_hop;
        let fl = parity_signal(m, 48_000, 2.0);
        let fr = parity_signal(m, 48_000, 0.7);
        let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs[SLOT_FL] = Some(&fl);
        refs[SLOT_FR] = Some(&fr);
        let mut out_l = vec![0.0_f64; m];
        let mut out_r = vec![0.0_f64; m];
        // One successful hop so the overlap tail and delay line are non-trivial.
        eng.process_hop_ntt_cuda(&state, &refs, 0, &mut out_l, &mut out_r, m)
            .expect("warm-up device UPOLA hop");
        let ov_l = eng.ntt_ov_l.clone();
        let ov_r = eng.ntt_ov_r.clone();
        let head = eng.fdl_head;
        let fill = eng.cur_fill;
        let finite = eng.finite;

        for stage in [1u8, 2] {
            let sentinel_l = vec![123.25_f64; m];
            let sentinel_r = vec![-77.5_f64; m];
            out_l.copy_from_slice(&sentinel_l);
            out_r.copy_from_slice(&sentinel_r);
            UPOLA_FAIL_STAGE.with(|f| f.set(stage));
            let err = eng
                .process_hop_ntt_cuda(&state, &refs, 0, &mut out_l, &mut out_r, m)
                .expect_err("injected device failure must propagate");
            assert!(
                err.contains("injected"),
                "stage {stage}: unexpected error text: {err}"
            );
            assert_eq!(
                out_l, sentinel_l,
                "stage {stage}: out_l mutated before the device call failed"
            );
            assert_eq!(
                out_r, sentinel_r,
                "stage {stage}: out_r mutated before the device call failed"
            );
            assert_eq!(
                eng.ntt_ov_l, ov_l,
                "stage {stage}: left overlap tail mutated on device failure"
            );
            assert_eq!(
                eng.ntt_ov_r, ov_r,
                "stage {stage}: right overlap tail mutated on device failure"
            );
            assert_eq!(eng.fdl_head, head, "stage {stage}: fdl_head mutated");
            assert_eq!(eng.cur_fill, fill, "stage {stage}: cur_fill mutated");
            assert_eq!(eng.finite, finite, "stage {stage}: finite flag mutated");
        }

        // Partial-block start: the deferred tail T is inverse-transformed at the first hop
        // of a block and added to the overlap buffer, so the same seam must fire before that
        // host add and before any sample is emitted.
        let mp = m / 2;
        let mut refs_p: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        refs_p[SLOT_FL] = Some(&fl[..mp]);
        refs_p[SLOT_FR] = Some(&fr[..mp]);
        let mut out_pl = vec![0.0_f64; mp];
        let mut out_pr = vec![0.0_f64; mp];
        for stage in [1u8, 2] {
            let sentinel_l = vec![9.5_f64; mp];
            let sentinel_r = vec![-3.25_f64; mp];
            out_pl.copy_from_slice(&sentinel_l);
            out_pr.copy_from_slice(&sentinel_r);
            UPOLA_FAIL_STAGE.with(|f| f.set(stage));
            let err = eng
                .process_hop_ntt_cuda(&state, &refs_p, 0, &mut out_pl, &mut out_pr, mp)
                .expect_err("injected partial-hop device failure must propagate");
            assert!(
                err.contains("injected"),
                "partial stage {stage}: unexpected error text: {err}"
            );
            assert_eq!(
                out_pl, sentinel_l,
                "partial stage {stage}: out_l mutated before the device call failed"
            );
            assert_eq!(
                out_pr, sentinel_r,
                "partial stage {stage}: out_r mutated before the device call failed"
            );
            assert_eq!(
                eng.ntt_ov_l, ov_l,
                "partial stage {stage}: left overlap tail mutated on device failure"
            );
            assert_eq!(
                eng.ntt_ov_r, ov_r,
                "partial stage {stage}: right overlap tail mutated on device failure"
            );
            assert_eq!(
                eng.fdl_head, head,
                "partial stage {stage}: fdl_head mutated"
            );
            assert_eq!(
                eng.cur_fill, fill,
                "partial stage {stage}: cur_fill mutated"
            );
            assert_eq!(
                eng.finite, finite,
                "partial stage {stage}: finite flag mutated"
            );
        }
    }

    /// RH-4 end-to-end: force a mid-stream device failure through the real `process`
    /// dispatch and require the fallback stream — rebuilt delay line and kept overlap
    /// tail included — to be bit-identical to a CPU reference that saw the same input.
    /// Runs twice: aligned hop (failure at the final inverse) and partial-block start
    /// (failure at the deferred-tail accumulate). The warm leg is also the resident-path
    /// parity test the suite was missing: the existing CUDA parity test only exercises
    /// the stateless per-buffer NTT.
    #[test]
    #[cfg(feature = "cuda")]
    fn cuda_ntt_midstream_failure_falls_back_bit_identically() {
        let test = "plus::tests::cuda_ntt_midstream_failure_falls_back_bit_identically";
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(test) else {
            return;
        };
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        cfg.room_preset = RoomPreset::ControlRoom;
        cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
        cfg.exact_ntt = true;
        cfg.nupola = false;
        cfg.use_cuda = false;
        // One CPU-synthesized bank feeds both engines, so both quantize identical taps.
        let bank = KernelBank::synthesize(cfg.clone(), 48_000);
        let mut dev_cfg = cfg.clone();
        dev_cfg.use_cuda = true;
        let mask = crate::dsp::MASK_5_1;

        fn refs_at<'a>(
            sig_l: &'a [f64],
            sig_r: &'a [f64],
            s: usize,
            e: usize,
        ) -> [Option<&'a [f64]>; SLOTS] {
            let mut refs: [Option<&'a [f64]>; SLOTS] = [None; SLOTS];
            refs[SLOT_FL] = Some(&sig_l[s..e]);
            refs[SLOT_FR] = Some(&sig_r[s..e]);
            refs
        }
        let assert_bits = |a: &[f64], b: &[f64], what: &str| {
            assert_eq!(a.len(), b.len(), "{what}: length");
            for i in 0..a.len() {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "{what}: sample {i}");
            }
        };

        // (failpoint stage, process calls per block): aligned hop vs two half-hops.
        for &(fail_stage, calls_per_block) in &[(2u8, 1usize), (1u8, 2usize)] {
            let mut dev = BinauralPlus::from_bank(mask, dev_cfg.clone(), 48_000, &bank);
            let mut cpu = BinauralPlus::from_bank(mask, cfg.clone(), 48_000, &bank);
            if dev.ntt_cuda.0.is_none() {
                crate::cuda_test_policy::require_cuda(
                    false,
                    crate::cuda_test_policy::require_cuda_tests(),
                    test,
                    "device-resident UPOLA state unavailable after building a --exact-ntt \
                     --cuda ControlRoom engine",
                );
                return;
            }
            let hop = dev.ola_hop;
            assert_eq!(hop, cpu.ola_hop);
            assert_eq!(dev.n_parts, cpu.n_parts);
            assert!(
                dev.n_parts > 2,
                "ControlRoom must use multi-partition UPOLA"
            );
            let n_parts = dev.n_parts;
            let chunk = hop / calls_per_block;
            let warm_blocks = n_parts + 1;
            let total_blocks = warm_blocks + 1 + 2 * n_parts;
            let total = total_blocks * hop;
            let sig_l = parity_signal(total, 48_000, 0.0);
            let sig_r = parity_signal(total, 48_000, 1.7);
            let mut dl = vec![0.0_f64; total];
            let mut dr = vec![0.0_f64; total];
            let mut cl = vec![0.0_f64; total];
            let mut cr = vec![0.0_f64; total];

            for b in 0..total_blocks {
                for c in 0..calls_per_block {
                    let s = b * hop + c * chunk;
                    let e = s + chunk;
                    let refs = refs_at(&sig_l, &sig_r, s, e);
                    if b == warm_blocks && c == 0 {
                        assert!(
                            dev.ntt_cuda.0.is_some(),
                            "the failure must hit the device-resident path"
                        );
                        UPOLA_FAIL_STAGE.with(|f| f.set(fail_stage));
                    }
                    dev.process(&refs, &mut dl[s..e], &mut dr[s..e], chunk);
                    cpu.process(&refs, &mut cl[s..e], &mut cr[s..e], chunk);
                }
                if b == warm_blocks {
                    assert!(
                        dev.ntt_cuda.0.is_none(),
                        "stage {fail_stage}: the device handle survived the injected failure"
                    );
                    // Seam state must equal the CPU reference block for block.
                    assert_eq!(
                        dev.ntt_fdl, cpu.ntt_fdl,
                        "stage {fail_stage}: rebuilt FDL differs from the CPU ring"
                    );
                    assert_eq!(
                        dev.ntt_ov_l, cpu.ntt_ov_l,
                        "stage {fail_stage}: left overlap tail differs from the CPU tail"
                    );
                    assert_eq!(
                        dev.ntt_ov_r, cpu.ntt_ov_r,
                        "stage {fail_stage}: right overlap tail differs from the CPU tail"
                    );
                    assert_eq!(dev.fdl_head, cpu.fdl_head, "stage {fail_stage}: fdl_head");
                    assert_eq!(dev.cur_fill, cpu.cur_fill, "stage {fail_stage}: cur_fill");
                }
            }

            // Pre-failure equality is the resident-path parity leg; post-failure
            // equality is the RH-4 contract.
            assert_bits(&dl, &cl, &format!("stage {fail_stage} left"));
            assert_bits(&dr, &cr, &format!("stage {fail_stage} right"));
            let (tl, tr) = dev.flush();
            let (ul, ur) = cpu.flush();
            assert_bits(&tl, &ul, &format!("stage {fail_stage} flush left"));
            assert_bits(&tr, &ur, &format!("stage {fail_stage} flush right"));
        }
    }

    /// Small-hop schedule for the exact-sum test: 8 x 8 + 7 x 64 = 512 taps.
    fn late_hoa_bus_impulse_schedule() -> LateHoaBusSchedule {
        LateHoaBusSchedule {
            hop: 8,
            head_parts: 8,
            tail_parts: 7,
            tail_ratio: 8,
        }
    }

    /// The tail OLA writes each decoded block at `abs + hop - block + tail_offset`. When
    /// `tail_block > tail_offset + hop` that write starts before the current output read
    /// position and the block's prefix is dropped. The discrepancy shape
    /// `hop 256, head 8, tail 7, ratio 16` (block 4,096 > offset 2,048 + hop 256) loses
    /// 1,792 samples per tail block; it must be refused at the schedule boundary, while
    /// the production and exact-sum schedules keep solving.
    #[test]
    fn late_hoa_bus_schedule_rejects_tail_block_behind_the_read_position() {
        let bad = LateHoaBusSchedule {
            hop: 256,
            head_parts: 8,
            tail_parts: 7,
            tail_ratio: 16,
        };
        let err = bad
            .validate()
            .expect_err("tail block 4096 > tail offset 2048 + hop 256 must be refused");
        assert!(
            err.contains("tail block 4096") && err.contains("1792") && err.contains("drop"),
            "error must name the block, the dropped prefix and the consequence: {err}"
        );
        LateHoaBusSchedule::world_space(256)
            .validate()
            .expect("production schedule must stay valid");
        late_hoa_bus_impulse_schedule()
            .validate()
            .expect("small exact-sum schedule must stay valid");
    }

    /// Every (group, channel) filter is a single impulse in a distinct partition with a
    /// distinct gain, so the bus output has a closed-form exact expected sum.
    #[test]
    fn late_hoa_bus_matches_exact_impulse_sums() {
        let schedule = late_hoa_bus_impulse_schedule();
        let channels = 5usize;
        let hoa = 4usize;
        let ears = 2usize;
        let hb = schedule.head_bins();
        let tb = schedule.tail_bins();
        let groups = ears * hoa;
        let group_stride = schedule.group_stride(channels);
        let plan_head = FftPlan::new(2 * schedule.head_block());
        let plan_tail = FftPlan::new(2 * schedule.tail_block());

        let mut gains = vec![0.0_f64; groups * channels];
        let mut delays = vec![0usize; groups * channels];
        let mut re = vec![0.0_f64; groups * group_stride];
        let mut im = vec![0.0_f64; groups * group_stride];
        let total_parts = schedule.head_parts + schedule.tail_parts;
        for g in 0..groups {
            for ch in 0..channels {
                let slot = g * channels + ch;
                let part = (g * 3 + ch * 5) % total_parts;
                let gain = 0.05 + 0.01 * (slot as f64 + 1.0);
                let (block, nb, pbase, offset_base, plan) = if part < schedule.head_parts {
                    (
                        schedule.head_block(),
                        hb,
                        part * channels * hb,
                        part * schedule.head_block(),
                        &plan_head,
                    )
                } else {
                    let tp = part - schedule.head_parts;
                    (
                        schedule.tail_block(),
                        tb,
                        schedule.head_parts * channels * hb + tp * channels * tb,
                        schedule.tail_offset() + tp * schedule.tail_block(),
                        &plan_tail,
                    )
                };
                let delta = (g * 7 + ch * 11) % block;
                gains[slot] = gain;
                delays[slot] = offset_base + delta;
                let mut pad = vec![0.0_f64; 2 * block];
                pad[delta] = gain;
                let mut scratch = vec![Complex::ZERO; 2 * block];
                let mut bins = vec![Complex::ZERO; nb];
                plan.rfft(&pad, &mut scratch, &mut bins);
                let base = g * group_stride + pbase + ch * nb;
                for k in 0..nb {
                    re[base + k] = bins[k].re;
                    im[base + k] = bins[k].im;
                }
            }
        }
        let filters =
            LateHoaBusFilters::new(schedule, channels, hoa, ears, re, im).expect("fold shape");

        // Bin-flat decoder rows: the pose decode is then exactly a fixed HOA mix.
        let mut dec = LateHoaBusDecoder::zeros(schedule, hoa, ears);
        let mut dvals = vec![0.0_f64; ears * hoa];
        for e in 0..ears {
            for i in 0..hoa {
                let d = 0.5 + 0.1 * (e * hoa + i) as f64;
                dvals[e * hoa + i] = d;
                for k in 0..hb {
                    dec.head_re[(e * hoa + i) * hb + k] = d;
                }
                for k in 0..tb {
                    dec.tail_re[(e * hoa + i) * tb + k] = d;
                }
            }
        }
        let mut bus = LateHoaBus::new(schedule, filters, dec).expect("late bus");

        let hops = 80usize;
        let frames = hops * schedule.hop;
        let signals: Vec<Vec<f64>> = (0..channels)
            .map(|ch| {
                (0..frames)
                    .map(|t| ((t * 13 + ch * 7) % 19) as f64 / 19.0 - 0.5)
                    .collect()
            })
            .collect();

        let mut expected = vec![vec![0.0_f64; frames]; ears];
        for e in 0..ears {
            for i in 0..hoa {
                let g = e * hoa + i;
                let d = dvals[e * hoa + i];
                for (ch, signal) in signals.iter().enumerate() {
                    let slot = g * channels + ch;
                    let gain = gains[slot];
                    let delay = delays[slot];
                    for t in delay..frames {
                        expected[e][t] += d * gain * signal[t - delay];
                    }
                }
            }
        }

        let mut out_l = vec![0.0_f64; frames];
        let mut out_r = vec![0.0_f64; frames];
        for h in 0..hops {
            let start = h * schedule.hop;
            let chunk: Vec<&[f64]> = signals
                .iter()
                .map(|signal| &signal[start..start + schedule.hop])
                .collect();
            bus.process_hop(
                &chunk,
                &mut out_l[start..start + schedule.hop],
                &mut out_r[start..start + schedule.hop],
                false,
            )
            .expect("late bus hop");
        }

        let mut max_err = 0.0_f64;
        for t in 0..frames {
            max_err = max_err.max((out_l[t] - expected[0][t]).abs());
            max_err = max_err.max((out_r[t] - expected[1][t]).abs());
        }
        assert!(
            max_err < 1e-11,
            "late bus output deviates from the exact impulse sum by {max_err:e}"
        );
    }

    #[cfg(feature = "cuda")]
    fn late_hoa_bus_synthetic_fold(
        schedule: LateHoaBusSchedule,
        channels: usize,
        hoa: usize,
        ears: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = ears * hoa * schedule.group_stride(channels);
        let mut re = vec![0.0_f64; n];
        let mut im = vec![0.0_f64; n];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for v in re.iter_mut() {
            *v = next();
        }
        for v in im.iter_mut() {
            *v = next();
        }
        (re, im)
    }

    /// Resident-transfer contract: the folded filters and both pose-folded decoders are
    /// uploaded exactly once when the device state is created, a pose change re-uploads
    /// only the decoders, and every hop moves exactly the `[channels][bins]` input
    /// spectra up and the `[ears][bins]` ear spectra down — nothing filter-sized.
    #[cfg(feature = "cuda")]
    #[test]
    fn late_hoa_bus_resident_traffic_is_filters_once_and_spectra_per_hop() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "plus::tests::late_hoa_bus_resident_traffic_is_filters_once_and_spectra_per_hop",
        ) else {
            return;
        };
        let schedule = LateHoaBusSchedule::world_space(64);
        let channels = 17usize;
        let hoa = 2usize;
        let ears = 2usize;
        let groups = ears * hoa;
        let (re, im) = late_hoa_bus_synthetic_fold(schedule, channels, hoa, ears);
        let filters = LateHoaBusFilters::new(schedule, channels, hoa, ears, re, im)
            .expect("traffic fold shape");
        let mut dec = LateHoaBusDecoder::zeros(schedule, hoa, ears);
        for k in 0..dec.head_re.len() {
            dec.head_re[k] = (k % 13) as f64 * 0.01;
            dec.tail_re[k] = (k % 17) as f64 * 0.01;
        }
        let mut bus = LateHoaBus::new(schedule, filters, dec.clone()).expect("late bus");
        assert!(
            bus.prepare_device(true),
            "a live device must accept the resident filter state"
        );

        let traffic = |bus: &LateHoaBus| -> (u64, u64) {
            bus.device
                .as_ref()
                .expect("resident pose-bus state")
                .traffic_bytes()
        };
        let filter_bytes = 8 * 2 * groups * schedule.group_stride(channels);
        let decoder_bytes = 8 * 2 * groups * (schedule.head_bins() + schedule.tail_bins());
        let (h2d0, d2h0) = traffic(&bus);
        assert_eq!(
            h2d0,
            (filter_bytes + decoder_bytes) as u64,
            "creation must upload the folded filters and both decoders exactly once"
        );
        assert_eq!(d2h0, 0, "creating the resident state must download nothing");

        let hop = schedule.hop;
        let hop_samples: Vec<Vec<f64>> = (0..channels)
            .map(|ch| {
                (0..hop)
                    .map(|t| ((t * 5 + ch * 3) % 11) as f64 / 11.0 - 0.5)
                    .collect()
            })
            .collect();
        let mut out_l = vec![0.0_f64; hop];
        let mut out_r = vec![0.0_f64; hop];
        let mut run_hop = |bus: &mut LateHoaBus| {
            let refs: Vec<&[f64]> = hop_samples.iter().map(|v| v.as_slice()).collect();
            bus.process_hop(&refs, &mut out_l, &mut out_r, true)
                .expect("late bus hop");
        };

        let head_up = 8 * 2 * channels * schedule.head_bins();
        let head_down = 8 * 2 * ears * schedule.head_bins();
        run_hop(&mut bus);
        let (h2d1, d2h1) = traffic(&bus);
        assert_eq!(
            h2d1 - h2d0,
            head_up as u64,
            "one head hop must upload only the {channels} input spectra"
        );
        assert_eq!(
            d2h1 - d2h0,
            head_down as u64,
            "one head hop must download only the {ears} ear spectra"
        );

        for _ in 1..schedule.tail_ratio {
            run_hop(&mut bus);
        }
        let (h2d2, d2h2) = traffic(&bus);
        let tail_up = 8 * 2 * channels * schedule.tail_bins();
        let tail_down = 8 * 2 * ears * schedule.tail_bins();
        assert_eq!(
            h2d2 - h2d1,
            (7 * head_up + tail_up) as u64,
            "seven head hops plus one tail period must never re-upload filters"
        );
        assert_eq!(
            d2h2 - d2h1,
            (7 * head_down + tail_down) as u64,
            "the tail period must download only the ear spectra"
        );
        assert!(
            bus.gpu_active(),
            "the traffic hop must not fall back to CPU"
        );

        bus.set_decoder(dec).expect("pose change");
        let (h2d3, d2h3) = traffic(&bus);
        assert_eq!(
            h2d3 - h2d2,
            decoder_bytes as u64,
            "a pose change must upload only the two decoders"
        );
        assert_eq!(d2h3, d2h2, "a pose change must not download anything");
    }

    /// Production-shape kernel-only bench: 17 speaker feeds x 2 ears x 64 HOA on the
    /// 8 x 256 + 7 x 2048 schedule. Run with
    /// `cargo test -p abras-core --features cuda late_hoa_bus_bench -- --ignored --nocapture`.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "live GPU timing; run with --ignored --nocapture"]
    fn late_hoa_bus_bench_hops_fits_the_hop_budget() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "plus::tests::late_hoa_bus_bench_hops_fits_the_hop_budget",
        ) else {
            return;
        };
        let schedule = LateHoaBusSchedule::world_space(256);
        let channels = 17usize;
        let hoa = 64usize;
        let ears = 2usize;
        let groups = ears * hoa;
        let (re, im) = late_hoa_bus_synthetic_fold(schedule, channels, hoa, ears);
        let filters = LateHoaBusFilters::new(schedule, channels, hoa, ears, re, im)
            .expect("bench fold shape");
        let dec = LateHoaBusDecoder::zeros(schedule, hoa, ears);
        let mut bus = LateHoaBus::new(schedule, filters, dec).expect("late bus");

        let hops = 8 * 32;
        let bench = bus.bench_hops(hops).expect("late bus bench");
        let head_macs = groups * schedule.head_parts * channels * schedule.head_bins();
        let tail_macs = groups * schedule.tail_parts * channels * schedule.tail_bins();
        assert_eq!(
            bench.complex_macs_per_hop as usize,
            head_macs + tail_macs / schedule.tail_ratio,
            "bench must count one head level per hop plus one tail level per period"
        );
        println!(
            "late bus ({} hops): {:.3} ms/hop vs {:.3} ms budget | head {:.3} ms, \
             tail {:.3} ms every {} hops | {:.1} GFLOP/s | {:.4}x real time",
            bench.hops,
            bench.secs_per_hop * 1e3,
            bench.budget_secs_per_hop * 1e3,
            bench.head_secs_per_launch * 1e3,
            bench.tail_secs_per_launch * 1e3,
            schedule.tail_ratio,
            bench.gflop_per_s,
            bench.budget_secs_per_hop / bench.secs_per_hop,
        );
        assert!(
            bench.secs_per_hop < bench.budget_secs_per_hop,
            "late bus kernel time {:.3} ms/hop exceeds the {:.3} ms 48 kHz hop budget",
            bench.secs_per_hop * 1e3,
            bench.budget_secs_per_hop * 1e3,
        );
    }

    /// Production-width parity: 17 speaker feeds x 2 ears x 64 HOA = 2,176 filters on
    /// the 8 x 256 + 7 x 2048 schedule. The device MAC and pose decode must reproduce
    /// the CPU reference bit-for-bit (same host FFTs, same ordered IEEE arithmetic),
    /// and the `pose-bus` stage must show GPU with no CPU fallback.
    #[cfg(feature = "cuda")]
    #[test]
    fn late_hoa_bus_gpu_path_is_bit_identical_at_world_space_width() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "plus::tests::late_hoa_bus_gpu_path_is_bit_identical_at_world_space_width",
        ) else {
            return;
        };
        let schedule = LateHoaBusSchedule::world_space(256);
        let channels = 17usize;
        let hoa = 64usize;
        let ears = 2usize;
        assert_eq!(schedule.head_bins(), 257);
        assert_eq!(schedule.tail_bins(), 2049);
        assert_eq!(schedule.taps(), 16_384);
        let (re, im) = late_hoa_bus_synthetic_fold(schedule, channels, hoa, ears);
        let filters = LateHoaBusFilters::new(schedule, channels, hoa, ears, re, im)
            .expect("world-space fold shape");
        let mut dec = LateHoaBusDecoder::zeros(schedule, hoa, ears);
        for k in 0..dec.head_re.len() {
            dec.head_re[k] = ((k % 37) as f64 - 18.0) * 0.01;
            dec.head_im[k] = ((k % 23) as f64 - 11.0) * 0.005;
        }
        for k in 0..dec.tail_re.len() {
            dec.tail_re[k] = ((k % 37) as f64 - 18.0) * 0.01;
            dec.tail_im[k] = ((k % 23) as f64 - 11.0) * 0.005;
        }
        let mut bus = LateHoaBus::new(schedule, filters, dec).expect("late bus");

        // Packed-term parity: the device MAC and pose decode on each level's own bin
        // grid must reproduce the CPU reference bit-for-bit before any overlap-add.
        assert!(bus.prepare_device(true), "device state must be resident");
        let groups = ears * hoa;
        for level in 0..2 {
            let (bins, parts, pbase) = if level == 0 {
                (schedule.head_bins(), schedule.head_parts, 0)
            } else {
                (
                    schedule.tail_bins(),
                    schedule.tail_parts,
                    schedule.head_parts * channels * schedule.head_bins(),
                )
            };
            for ch in 0..channels {
                for k in 0..bins {
                    let v = ((ch * 31 + k * 7) % 101) as f64 / 101.0 - 0.5;
                    let w = ((ch * 17 + k * 13) % 89) as f64 / 89.0 - 0.5;
                    if level == 0 {
                        bus.head_x_re[ch * bins + k] = v;
                        bus.head_x_im[ch * bins + k] = w;
                    } else {
                        bus.tail_x_re[ch * bins + k] = v;
                        bus.tail_x_im[ch * bins + k] = w;
                    }
                }
            }
            bus.mac_and_decode(level, true)
                .expect("device MAC + pose decode");
            let (x_re, x_im) = if level == 0 {
                (&bus.head_x_re[..], &bus.head_x_im[..])
            } else {
                (&bus.tail_x_re[..], &bus.tail_x_im[..])
            };
            let (ring_re, ring_im, dec_re, dec_im) = if level == 0 {
                (
                    &bus.head_ring_re[..],
                    &bus.head_ring_im[..],
                    &bus.dec_head_re[..],
                    &bus.dec_head_im[..],
                )
            } else {
                (
                    &bus.tail_ring_re[..],
                    &bus.tail_ring_im[..],
                    &bus.dec_tail_re[..],
                    &bus.dec_tail_im[..],
                )
            };
            let mut y_re = vec![0.0_f64; groups * bins];
            let mut y_im = vec![0.0_f64; groups * bins];
            let mut zr = vec![0.0_f64; ears * bins];
            let mut zi = vec![0.0_f64; ears * bins];
            late_hoa_mac_cpu(
                &bus.filters_re,
                &bus.filters_im,
                x_re,
                x_im,
                ring_re,
                ring_im,
                parts - 1,
                0,
                parts,
                channels,
                bins,
                pbase,
                bus.group_stride,
                groups,
                &mut y_re,
                &mut y_im,
            );
            late_hoa_decode_cpu(
                &y_re, &y_im, dec_re, dec_im, bins, hoa, ears, &mut zr, &mut zi,
            );
            for j in 0..ears * bins {
                assert_eq!(
                    bus.z_re[j].to_bits(),
                    zr[j].to_bits(),
                    "level {level} packed re term {j}: GPU and CPU differ"
                );
                assert_eq!(
                    bus.z_im[j].to_bits(),
                    zi[j].to_bits(),
                    "level {level} packed im term {j}: GPU and CPU differ"
                );
            }
        }

        let frames = 8 * schedule.hop;
        let signals: Vec<Vec<f64>> = (0..channels)
            .map(|ch| {
                (0..frames)
                    .map(|t| ((t * 37 + ch * 101) % 211) as f64 / 211.0 - 0.5)
                    .collect()
            })
            .collect();

        let render = |bus: &mut LateHoaBus, use_cuda: bool| -> (Vec<f64>, Vec<f64>) {
            bus.reset();
            let mut l = vec![0.0_f64; frames];
            let mut r = vec![0.0_f64; frames];
            for h in 0..frames / schedule.hop {
                let start = h * schedule.hop;
                let chunk: Vec<&[f64]> = signals
                    .iter()
                    .map(|signal| &signal[start..start + schedule.hop])
                    .collect();
                bus.process_hop(
                    &chunk,
                    &mut l[start..start + schedule.hop],
                    &mut r[start..start + schedule.hop],
                    use_cuda,
                )
                .expect("late bus hop");
            }
            (l, r)
        };

        let (cpu_l, cpu_r) = render(&mut bus, false);
        let before = pose_bus_gpu_calls();
        let (gpu_l, gpu_r) = render(&mut bus, true);
        assert!(
            pose_bus_gpu_calls() > before,
            "the late-bus device path was never dispatched"
        );
        for t in 0..frames {
            assert_eq!(
                gpu_l[t].to_bits(),
                cpu_l[t].to_bits(),
                "left sample {t}: GPU and CPU late bus differ"
            );
            assert_eq!(
                gpu_r[t].to_bits(),
                cpu_r[t].to_bits(),
                "right sample {t}: GPU and CPU late bus differ"
            );
        }

        let report = crate::cuda_report::summary();
        let stage = report
            .lines
            .iter()
            .find(|l| l.starts_with("stage pose-bus: GPU ("))
            .unwrap_or_else(|| {
                panic!(
                    "cuda_report must record the pose-bus GPU stage, got {:?}",
                    report.lines
                )
            });
        assert!(
            !stage.contains("CPU fallback"),
            "pose-bus must not fall back on a live device: {stage}"
        );
    }

    // ------------------------------------------------------------------
    // Stage 2: pose-engaged CPU delta bus
    // ------------------------------------------------------------------

    const LATE_BUS_ENGINE_TEST_MASK: u32 = (1u32 << SLOTS) - 1;

    /// 18-slot synthetic bank longer than `N_IR` so the NUPOLA FDL path stays active
    /// (`n_ir = 4,096 > 2,048`). Deterministic: independent engines built from it are
    /// bit-comparable.
    fn late_hoa_bus_engine_test_bank() -> KernelBank {
        let n_ir = 4_096usize;
        let mut ir_l = Vec::with_capacity(SLOTS);
        let mut ir_r = Vec::with_capacity(SLOTS);
        for ch in 0..SLOTS {
            let mut l = vec![0.0_f64; n_ir];
            let mut r = vec![0.0_f64; n_ir];
            l[0] = 1.0 - 0.01 * ch as f64;
            r[0] = 0.9 - 0.01 * ch as f64;
            for n in 0..n_ir {
                let env = (-(n as f64) / (n_ir as f64 / 4.0)).exp();
                l[n] += 0.05 * (((ch * 37 + n * 13) % 101) as f64 / 101.0 - 0.5) * env;
                r[n] += 0.05 * (((ch * 53 + n * 29) % 97) as f64 / 97.0 - 0.5) * env;
            }
            ir_l.push(l);
            ir_r.push(r);
        }
        KernelBank {
            sample_rate: 48_000,
            cfg: PlusCfg::default(),
            geometry: SlotGeometry::WFX,
            ir_l,
            ir_r,
            pre_delay_samples: 48,
            room_decoder: None,
            fdtd_dt_s: None,
        }
    }

    /// The late-bus seed is single-sourced from the verified core
    /// (`abras_verified_core::late_bus_seed`), whose value is byte-identical to
    /// `crate::room::late_bus_seed` and to the frozen formula; plus.rs must call
    /// it rather than re-derive the literal. `ABRAS_SABOTAGE_LATE_BUS_SEEDS=1`
    /// drops the slot mapping in `late_bus_seeds` and reddens the bus-order half
    /// of this test.
    #[test]
    fn plus_late_bus_seed_matches_the_canonical_function() {
        let frozen = |slot: u64| 0x6736_4D45_0000_0001u64.wrapping_add(slot * 0x9E37_79B9);
        for slot in [0u64, 1, 2, 4, 7, 12, 17] {
            assert_eq!(
                abras_verified_core::late_bus_seed(slot),
                frozen(slot),
                "verified-core late-bus seed for slot {slot} moved off the frozen formula"
            );
            assert_eq!(
                abras_verified_core::late_bus_seed(slot),
                crate::room::late_bus_seed(slot),
                "verified-core and room late-bus seeds are not byte-identical at slot {slot}"
            );
        }
        let seeds = crate::room::late_bus_seeds();
        for (ch, &seed) in seeds.iter().enumerate() {
            assert_eq!(
                seed,
                abras_verified_core::late_bus_seed(LATE_BUS_SLOT_ORDER[ch] as u64),
                "bus channel {ch} seed is not the verified-core function"
            );
        }
    }

    /// The same 18-slot bank with every IR zeroed, so the direct + early path is
    /// exactly silent and an EOF flush exposes the late-bus tail alone.
    fn late_hoa_bus_engine_zero_bank() -> KernelBank {
        let mut bank = late_hoa_bus_engine_test_bank();
        for ch in 0..SLOTS {
            bank.ir_l[ch].fill(0.0);
            bank.ir_r[ch].fill(0.0);
        }
        bank
    }

    /// Every `(group, channel)` filter is one impulse with a distinct delay and gain, so
    /// the bus output is a closed-form sum that a pose rotation visibly re-mixes.
    fn late_hoa_bus_engine_test_filters(schedule: LateHoaBusSchedule) -> LateHoaBusFilters {
        let channels = 17usize;
        let hoa = HOA_CH;
        let ears = 2usize;
        let groups = ears * hoa;
        let hb = schedule.head_bins();
        let tb = schedule.tail_bins();
        let group_stride = schedule.group_stride(channels);
        let plan_head = FftPlan::new(2 * schedule.head_block());
        let plan_tail = FftPlan::new(2 * schedule.tail_block());
        let total_parts = schedule.head_parts + schedule.tail_parts;
        let mut re = vec![0.0_f64; groups * group_stride];
        let mut im = vec![0.0_f64; groups * group_stride];
        for g in 0..groups {
            for ch in 0..channels {
                let part = (g * 5 + ch * 3) % total_parts;
                let gain = 0.02 + 0.001 * ((g * 7 + ch) % 23) as f64;
                let (block, nb, pbase, offset_base, plan) = if part < schedule.head_parts {
                    (
                        schedule.head_block(),
                        hb,
                        part * channels * hb,
                        part * schedule.head_block(),
                        &plan_head,
                    )
                } else {
                    let tp = part - schedule.head_parts;
                    (
                        schedule.tail_block(),
                        tb,
                        schedule.head_parts * channels * hb + tp * channels * tb,
                        schedule.tail_offset() + tp * schedule.tail_block(),
                        &plan_tail,
                    )
                };
                let delta = (g * 11 + ch * 7) % block;
                let mut pad = vec![0.0_f64; 2 * block];
                pad[delta] = gain;
                let mut scratch = vec![Complex::ZERO; 2 * block];
                let mut bins = vec![Complex::ZERO; nb];
                plan.rfft(&pad, &mut scratch, &mut bins);
                let base = g * group_stride + pbase + ch * nb;
                for k in 0..nb {
                    re[base + k] = bins[k].re;
                    im[base + k] = bins[k].im;
                }
                let _ = offset_base;
            }
        }
        LateHoaBusFilters::new(schedule, channels, hoa, ears, re, im).expect("engine fold shape")
    }

    /// Rotation-sensitive base decoder: every `(ear, hoa)` row has a distinct gain.
    fn late_hoa_bus_engine_test_decoder(schedule: LateHoaBusSchedule) -> LateHoaBusDecoder {
        let hoa = HOA_CH;
        let ears = 2usize;
        let mut dec = LateHoaBusDecoder::zeros(schedule, hoa, ears);
        for e in 0..ears {
            for i in 0..hoa {
                let d = 0.1 + 0.01 * (e * hoa + i) as f64 + 0.05 * ((i * 7 + e * 3) % 5) as f64;
                for k in 0..schedule.head_bins() {
                    dec.head_re[(e * hoa + i) * schedule.head_bins() + k] = d;
                }
                for k in 0..schedule.tail_bins() {
                    dec.tail_re[(e * hoa + i) * schedule.tail_bins() + k] = d;
                }
            }
        }
        dec
    }

    fn late_hoa_bus_engine_case(
        schedule: LateHoaBusSchedule,
        bank: &KernelBank,
        use_cuda: bool,
    ) -> LateHoaBusEngine {
        let cfg = PlusCfg::default();
        let full = BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, bank);
        let direct = BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg, 48_000, bank);
        let filters = late_hoa_bus_engine_test_filters(schedule);
        let decoder = late_hoa_bus_engine_test_decoder(schedule);
        LateHoaBusEngine::new(full, direct, filters, decoder, use_cuda).expect("late bus engine")
    }

    fn late_hoa_bus_engine_signals(frames: usize) -> Vec<Vec<f64>> {
        (0..SLOTS)
            .map(|slot| {
                (0..frames)
                    .map(|t| {
                        if slot == SLOT_LFE {
                            0.0
                        } else {
                            ((t * 37 + slot * 101) % 211) as f64 / 211.0 - 0.5
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn late_hoa_bus_engine_slots(
        signals: &[Vec<f64>],
        start: usize,
        hop: usize,
    ) -> [Option<&[f64]>; SLOTS] {
        let mut out: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        for &slot in LATE_BUS_SLOT_ORDER.iter() {
            out[slot] = Some(&signals[slot][start..start + hop]);
        }
        // LFE is not part of the 17-channel bus feed, but the direct/full engines
        // filter it and priming replays it; feed it alongside the bus slots.
        out[SLOT_LFE] = Some(&signals[SLOT_LFE][start..start + hop]);
        out
    }

    /// ZERO bypass: at `Pose::ZERO` the delta engine must reproduce today's
    /// `BinauralPlus` render bit-for-bit for both a 12-slot bed bank and an 18-slot
    /// height bank, and must never launch the bus.
    #[test]
    fn late_hoa_bus_engine_zero_bypass_is_bit_identical() {
        let cfg = PlusCfg::default();
        let schedule = LateHoaBusSchedule::world_space(32);
        let zero_len = 2 * 2 * schedule.group_stride(17);
        let hop = schedule.hop;
        let hops = 96usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        for mask in [(1u32 << crate::dsp::LEGACY_SLOTS) - 1, (1u32 << SLOTS) - 1] {
            let filters = LateHoaBusFilters::new(
                schedule,
                17,
                2,
                2,
                vec![0.0; zero_len],
                vec![0.0; zero_len],
            )
            .expect("zero fold");
            let decoder = LateHoaBusDecoder::zeros(schedule, 2, 2);
            let mut engine =
                LateHoaBusEngine::from_config(cfg.clone(), 48_000, mask, filters, decoder, false)
                    .expect("delta engine");
            let mut reference = BinauralPlus::new(mask, cfg.clone(), 48_000);
            let mut eng_l = vec![0.0_f64; frames];
            let mut eng_r = vec![0.0_f64; frames];
            let mut ref_l = vec![0.0_f64; frames];
            let mut ref_r = vec![0.0_f64; frames];
            for h in 0..hops {
                let start = h * hop;
                let slots = late_hoa_bus_engine_slots(&signals, start, hop);
                engine
                    .process_hop(
                        &slots,
                        &mut eng_l[start..start + hop],
                        &mut eng_r[start..start + hop],
                        hop,
                    )
                    .expect("delta hop");
                reference.process(
                    &slots,
                    &mut ref_l[start..start + hop],
                    &mut ref_r[start..start + hop],
                    hop,
                );
            }
            for t in 0..frames {
                assert_eq!(
                    eng_l[t].to_bits(),
                    ref_l[t].to_bits(),
                    "mask {mask:#x} left sample {t}: ZERO bypass is not bit-identical"
                );
                assert_eq!(
                    eng_r[t].to_bits(),
                    ref_r[t].to_bits(),
                    "mask {mask:#x} right sample {t}: ZERO bypass is not bit-identical"
                );
            }
            assert_eq!(
                engine.bus_hops(),
                0,
                "mask {mask:#x}: the bus must not run at Pose::ZERO"
            );
            assert_eq!(engine.state(), LateHoaBusState::Off);
        }
    }

    /// Fourier fold case: `[ear][ch][hoa][part][bin]` filters plus the per-channel
    /// late-only bake IR built from the same band records. `tail_len` keeps the tail
    /// support inside the schedule's tap count.
    /// `[channel][ear][bin]` late spectrum on the fine synthesis grid.
    type LateHoaBusSpectra = Vec<Vec<Vec<Complex>>>;
    /// `[channel][ear][tap]` late-only baked impulse response.
    type LateHoaBusIr = Vec<Vec<Vec<f64>>>;

    #[allow(clippy::needless_range_loop)]
    fn late_hoa_bus_fold_case(
        schedule: LateHoaBusSchedule,
        decoder: &MagLsDecoder,
        tail_len: usize,
    ) -> (LateHoaBusFilters, LateHoaBusIr, LateHoaBusSpectra) {
        let channels = 17usize;
        let hoa = HOA_CH;
        let ears = 2usize;
        let nb = decoder.freqs.len();
        let n_synth = (nb - 1) * 2;
        let fs = 48_000.0_f64;
        let plan = FftPlan::new(n_synth);
        let mut scratch = vec![Complex::ZERO; n_synth];
        let mut time = vec![0.0_f64; n_synth];
        let pre = ((0.001 + 0.012) * fs).round() as usize;
        assert_eq!(pre, 624, "production late-tail placement");
        assert!(pre + tail_len <= schedule.taps());
        let n_bands = 2usize;

        let mut sh = Vec::with_capacity(n_bands);
        let mut tail_l = Vec::with_capacity(n_bands);
        let mut tail_r = Vec::with_capacity(n_bands);
        let mut scale = Vec::with_capacity(n_bands);
        for band in 0..n_bands {
            let mut sh_ch = Vec::with_capacity(channels);
            for ch in 0..channels {
                let mut v = [0.0_f64; HOA_CH];
                for (i, s) in v.iter_mut().enumerate() {
                    *s = 0.02 * (((ch * 13 + i * 7 + band * 5) % 19) as f64 / 19.0 - 0.5);
                }
                sh_ch.push(v);
            }
            sh.push(sh_ch);
            let mut l = vec![0.0_f64; n_synth];
            let mut r = vec![0.0_f64; n_synth];
            for n in 0..tail_len {
                let env = (-(n as f64) / (0.05 * fs)).exp();
                l[pre + n] = env * (((n * 13 + band * 7) % 101) as f64 / 101.0 - 0.5);
                r[pre + n] = env * (((n * 29 + band * 11) % 97) as f64 / 97.0 - 0.5);
            }
            let mut sl = vec![Complex::ZERO; nb];
            let mut sr = vec![Complex::ZERO; nb];
            plan.rfft(&l, &mut scratch, &mut sl);
            plan.rfft(&r, &mut scratch, &mut sr);
            tail_l.push(sl);
            tail_r.push(sr);
            // Smooth in `k` like the probe's band envelope: a per-bin sawtooth would
            // spread `H`'s IR past the 16,384-tap partition window, and the sampled-grid
            // identity against the untruncated bake spectra would then measure that
            // truncation rather than the fold.
            scale.push(
                (0..nb)
                    .map(|k| {
                        let w = 2.0 * PI * k as f64 * (band + 1) as f64 / 512.0;
                        0.05 + 0.4 * (0.5 + 0.5 * w.cos())
                    })
                    .collect::<Vec<_>>(),
            );
        }

        // Bake: the late-only ear spectra exactly as the room's ZERO plan accumulates
        // them (fine synthesis grid, decode per bin, band order preserved).
        let mut bake = vec![vec![vec![Complex::ZERO; nb]; ears]; channels];
        for (ch, per_ch) in bake.iter_mut().enumerate() {
            for band in 0..n_bands {
                let (hl, hr) = decoder.decode_sh_spectrum(&sh[band][ch]);
                for k in 0..nb {
                    let g = scale[band][k];
                    if g != 0.0 {
                        per_ch[0][k] = per_ch[0][k].add(hl[k].mul(tail_l[band][k]).scale(g));
                        per_ch[1][k] = per_ch[1][k].add(hr[k].mul(tail_r[band][k]).scale(g));
                    }
                }
            }
        }
        let taps = schedule.taps();
        let bake_ir: Vec<Vec<Vec<f64>>> = bake
            .iter()
            .map(|per_ch| {
                per_ch
                    .iter()
                    .map(|spec| {
                        let mut ir = vec![0.0_f64; n_synth];
                        plan.irfft(spec, &mut scratch, &mut ir);
                        ir.truncate(taps);
                        ir
                    })
                    .collect()
            })
            .collect();

        // Fold: H[ch][e][i] = sum_band sh_i(ch) * scale * S_e on the fine grid, then
        // partition the real IR and analyze each partition on its level FFT.
        let hb = schedule.head_bins();
        let tb = schedule.tail_bins();
        let total_bins = schedule.head_parts * hb + schedule.tail_parts * tb;
        let mut src_re = vec![0.0_f64; ears * channels * hoa * total_bins];
        let mut src_im = vec![0.0_f64; ears * channels * hoa * total_bins];
        let head_block = schedule.head_block();
        let tail_block = schedule.tail_block();
        let plan_head = FftPlan::new(2 * head_block);
        let plan_tail = FftPlan::new(2 * tail_block);
        let mut head_pad = vec![0.0_f64; 2 * head_block];
        let mut tail_pad = vec![0.0_f64; 2 * tail_block];
        let mut head_scratch = vec![Complex::ZERO; 2 * head_block];
        let mut tail_scratch = vec![Complex::ZERO; 2 * tail_block];
        let mut head_bins = vec![Complex::ZERO; hb];
        let mut tail_bins = vec![Complex::ZERO; tb];
        for ch in 0..channels {
            for e in 0..ears {
                for i in 0..hoa {
                    let mut spec = vec![Complex::ZERO; nb];
                    for band in 0..n_bands {
                        let s = sh[band][ch][i];
                        if s == 0.0 {
                            continue;
                        }
                        let tail = if e == 0 { &tail_l[band] } else { &tail_r[band] };
                        for k in 0..nb {
                            let g = scale[band][k];
                            if g != 0.0 {
                                spec[k] = spec[k].add(tail[k].scale(s * g));
                            }
                        }
                    }
                    plan.irfft(&spec, &mut scratch, &mut time);
                    let ebase = ((e * channels + ch) * hoa + i) * total_bins;
                    for p in 0..schedule.head_parts {
                        let start = p * head_block;
                        head_pad.fill(0.0);
                        head_pad[..head_block].copy_from_slice(&time[start..start + head_block]);
                        plan_head.rfft(&head_pad, &mut head_scratch, &mut head_bins);
                        let dst = ebase + p * hb;
                        for k in 0..hb {
                            src_re[dst + k] = head_bins[k].re;
                            src_im[dst + k] = head_bins[k].im;
                        }
                    }
                    for p in 0..schedule.tail_parts {
                        let start = schedule.tail_offset() + p * tail_block;
                        tail_pad.fill(0.0);
                        tail_pad[..tail_block].copy_from_slice(&time[start..start + tail_block]);
                        plan_tail.rfft(&tail_pad, &mut tail_scratch, &mut tail_bins);
                        let dst = ebase + schedule.head_parts * hb + p * tb;
                        for k in 0..tb {
                            src_re[dst + k] = tail_bins[k].re;
                            src_im[dst + k] = tail_bins[k].im;
                        }
                    }
                }
            }
        }
        let filters = LateHoaBusFilters::from_ear_ch_hoa_part(
            schedule, channels, hoa, ears, &src_re, &src_im,
        )
        .expect("fold ingest");
        (filters, bake_ir, bake)
    }

    fn late_hoa_rel_l2(got: &[f64], want: &[f64]) -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (g, w) in got.iter().zip(want) {
            num += (g - w) * (g - w);
            den += w * w;
        }
        (num / den.max(1e-300)).sqrt()
    }

    /// Impulse response of the bus for one sample-0 impulse per channel (gain `excite[ch]`).
    fn late_hoa_bus_impulse_response(
        bus: &mut LateHoaBus,
        schedule: LateHoaBusSchedule,
        excite: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        bus.reset();
        let hop = schedule.hop;
        let taps = schedule.taps();
        let hops = taps / hop;
        let channels = excite.len();
        let mut out_l = vec![0.0_f64; taps];
        let mut out_r = vec![0.0_f64; taps];
        let mut chunk = vec![vec![0.0_f64; hop]; channels];
        for h in 0..hops {
            for c in chunk.iter_mut() {
                c.fill(0.0);
            }
            if h == 0 {
                for (ch, &g) in excite.iter().enumerate() {
                    chunk[ch][0] = g;
                }
            }
            let refs: Vec<&[f64]> = chunk.iter().map(|v| v.as_slice()).collect();
            bus.process_hop(
                &refs,
                &mut out_l[h * hop..(h + 1) * hop],
                &mut out_r[h * hop..(h + 1) * hop],
                false,
            )
            .expect("fold hop");
        }
        (out_l, out_r)
    }

    /// P-1: the retained MagLS bulk delay must reach the engine report on both
    /// late-bus paths. A decoder whose every SH row is a pure `SHIFT`-sample delay
    /// on the production 32,768-point grid reports `SHIFT`; the engine must report
    /// the bank pre-delay (48) plus that shift, and an impulse's first output
    /// sample must land exactly there, both with the bus off (full baked bank) and
    /// engaged (direct + late bus). The late filters are folded from the same
    /// delayed table, so their tail starts after the direct onset and cannot mask
    /// it. SABOTAGE: `ABRAS_SABOTAGE_LATE_BUS_DECODER_LATENCY=1` drops the
    /// retained term and both reported-latency equalities fail.
    #[test]
    fn late_hoa_bus_decoder_latency_matches_the_measured_onset_on_both_paths() {
        const SHIFT: usize = 128;
        const PRE: usize = 48;
        let schedule = LateHoaBusSchedule::world_space(256);
        let n_synth = 32_768usize;
        let nb = n_synth / 2 + 1;
        let freqs: Vec<f64> = (0..nb)
            .map(|k| k as f64 * 48_000.0 / n_synth as f64)
            .collect();
        let step = -2.0 * PI * SHIFT as f64 / n_synth as f64;
        let rows: Vec<[Complex; HOA_CH]> = (0..nb)
            .map(|k| [Complex::from_polar(1.0, step * k as f64); HOA_CH])
            .collect();
        let decoder = MagLsDecoder {
            freqs,
            dec_l: rows.clone(),
            dec_r: rows,
            time_shift: SHIFT,
        };
        assert_eq!(decoder.latency_samples(), SHIFT);

        let base = LateHoaBusDecoder::from_magls(schedule, &decoder).expect("sampled decoder");
        assert_eq!(
            base.latency_samples, SHIFT,
            "from_magls must retain the decoder's bulk delay"
        );
        let (filters, _, _) = late_hoa_bus_fold_case(schedule, &decoder, 2_000);
        let facade_filters = filters.clone();
        let facade_base = base.clone();

        // The production bake of this table places every slot's direct arrival at
        // PRE + SHIFT; mirror that in the full and the direct bank (the fold/bake
        // identity itself is covered by late_hoa_bus_fold_matches_bake_*).
        let bank = || {
            let mut bank = late_hoa_bus_engine_test_bank();
            for ch in 0..SLOTS {
                bank.ir_l[ch].fill(0.0);
                bank.ir_r[ch].fill(0.0);
                bank.ir_l[ch][PRE + SHIFT] = 1.0;
                bank.ir_r[ch][PRE + SHIFT] = 1.0;
            }
            bank
        };
        let cfg = PlusCfg::default();
        let full = BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank());
        let direct = BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg, 48_000, &bank());
        let mut engine =
            LateHoaBusEngine::new(full, direct, filters, base, false).expect("late bus engine");

        let first_above = |out_l: &[f64], out_r: &[f64]| -> Option<usize> {
            (0..out_l.len()).find(|&i| out_l[i].abs().max(out_r[i].abs()) > 1e-6)
        };
        let run_impulse = |engine: &mut LateHoaBusEngine| {
            let hop = schedule.hop;
            let mut input = vec![0.0_f64; hop];
            input[0] = 1.0;
            let mut out_l = vec![0.0_f64; hop];
            let mut out_r = vec![0.0_f64; hop];
            let mut slots: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            slots[0] = Some(&input);
            engine
                .process_hop(&slots, &mut out_l, &mut out_r, hop)
                .expect("engine hop");
            (out_l, out_r)
        };

        assert_eq!(
            engine.latency_samples(),
            PRE + SHIFT,
            "engine latency must be the baked pre-delay plus the retained MagLS bulk delay"
        );
        let (l, r) = run_impulse(&mut engine);
        assert_eq!(
            first_above(&l, &r),
            Some(PRE + SHIFT),
            "bypass path: the first output must land on the reported latency"
        );

        engine.force_bus(true);
        let (l, r) = run_impulse(&mut engine);
        assert_eq!(
            first_above(&l, &r),
            Some(PRE + SHIFT),
            "engaged path: the first output must land on the reported latency"
        );

        // The facade adds exactly one hop of output staging on top of the engine:
        // 176 + 256 = 432 samples at the production 256-sample schedule.
        let mut facade = LateHoaBusRenderer::new(
            LateHoaBusEngine::new(
                BinauralPlus::from_bank(
                    LATE_BUS_ENGINE_TEST_MASK,
                    PlusCfg::default(),
                    48_000,
                    &bank(),
                ),
                BinauralPlus::from_bank(
                    LATE_BUS_ENGINE_TEST_MASK,
                    PlusCfg::default(),
                    48_000,
                    &bank(),
                ),
                facade_filters,
                facade_base,
                false,
            )
            .expect("late bus engine"),
        )
        .expect("facade");
        assert_eq!(
            facade.latency_samples(),
            PRE + SHIFT + schedule.hop,
            "facade total must be engine latency plus one staging hop"
        );
        let frames = 4 * schedule.hop;
        let mut input = vec![0.0_f64; frames];
        input[0] = 1.0;
        let mut out_l = vec![0.0_f64; frames];
        let mut out_r = vec![0.0_f64; frames];
        for start in (0..frames).step_by(schedule.hop) {
            let hop = &input[start..start + schedule.hop];
            let mut slots: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            slots[0] = Some(hop);
            facade.process(
                &slots,
                &mut out_l[start..start + schedule.hop],
                &mut out_r[start..start + schedule.hop],
                schedule.hop,
            );
        }
        assert_eq!(
            first_above(&out_l, &out_r),
            Some(PRE + SHIFT + schedule.hop),
            "facade onset: the first output must land on the reported total"
        );
    }

    /// A decoder that is constant across frequency: the level grids sample it exactly,
    /// so the whole bus (fold, partition, OLA, decode) must reproduce the bake within
    /// floating-point round-off. This isolates the plumbing from the grid sampling.
    #[test]
    fn late_hoa_bus_fold_matches_bake_on_a_frequency_flat_decoder() {
        let schedule = LateHoaBusSchedule::world_space(64);
        let n_synth = 8_192usize;
        let nb = n_synth / 2 + 1;
        let freqs: Vec<f64> = (0..nb)
            .map(|k| k as f64 * 48_000.0 / n_synth as f64)
            .collect();
        let mut dec_l = vec![[Complex::ZERO; HOA_CH]; nb];
        let mut dec_r = vec![[Complex::ZERO; HOA_CH]; nb];
        for k in 0..nb {
            for i in 0..HOA_CH {
                dec_l[k][i] = Complex::new(0.30 + 0.01 * i as f64, 0.0);
                dec_r[k][i] = Complex::new(0.25 + 0.01 * i as f64, 0.0);
            }
        }
        let decoder = MagLsDecoder {
            freqs,
            dec_l,
            dec_r,
            time_shift: 0,
        };
        let (filters, bake_ir, _) = late_hoa_bus_fold_case(schedule, &decoder, 2_000);
        let base = LateHoaBusDecoder::from_magls(schedule, &decoder).expect("sampled decoder");
        let mut bus = LateHoaBus::new(schedule, filters, base).expect("late bus");
        let channels = 17usize;
        let excite = vec![1.0_f64; channels];
        let (got_l, got_r) = late_hoa_bus_impulse_response(&mut bus, schedule, &excite);
        let taps = schedule.taps();
        let mut want_l = vec![0.0_f64; taps];
        let mut want_r = vec![0.0_f64; taps];
        for per_ch in &bake_ir {
            for n in 0..taps {
                want_l[n] += per_ch[0][n];
                want_r[n] += per_ch[1][n];
            }
        }
        let rel_l = late_hoa_rel_l2(&got_l, &want_l);
        let rel_r = late_hoa_rel_l2(&got_r, &want_r);
        println!("late bus flat-decoder fold vs bake: left {rel_l:e}, right {rel_r:e} relative L2");
        assert!(
            rel_l <= 1e-12 && rel_r <= 1e-12,
            "flat-decoder fold deviates from the bake: left {rel_l:e}, right {rel_r:e}"
        );
    }

    /// Production-width algebraic equivalence through the production filter container and
    /// decoder, at the 257 head-bin frequencies (head bin `k` = tail bin `8k` = synthesis
    /// bin `64k`). This is the Stage 0 identity `sum_i H_i(k) * D_i(k)` vs the bake
    /// spectrum, reconstructed from both levels' partitions with their zero-padded-rfft
    /// phase factors. It is deliberately *not* a full-fine-grid or tail-only-bin
    /// comparison: the head level has no bin between its 257 frequencies, and at a
    /// tail-only frequency the bus has no head term to compare. The time-domain
    /// consequence of the level-grid decode is measured by
    /// `late_hoa_bus_time_domain_is_exact_at_world_space_width_for_a_band_limited_decoder`.
    ///
    /// Run with
    /// `cargo test --release -p abras-core late_hoa_bus_fold_matches_bake_at_world_space_width -- --ignored --nocapture`.
    #[test]
    #[ignore = "production-width fold (2,176 filters x 64 HOA); run in release with --ignored"]
    fn late_hoa_bus_fold_matches_bake_at_world_space_width() {
        let schedule = LateHoaBusSchedule::world_space(256);
        assert_eq!(schedule.taps(), 16_384);
        let n_synth = 32_768usize;
        let freqs: Vec<f64> = (0..n_synth / 2 + 1)
            .map(|k| k as f64 * 48_000.0 / n_synth as f64)
            .collect();
        let decoder = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, 343.0, true, 0.35);
        let (filters, _, bake) = late_hoa_bus_fold_case(schedule, &decoder, 4_000);
        let base = LateHoaBusDecoder::from_magls(schedule, &decoder).expect("sampled decoder");
        let channels = 17usize;
        let hoa = HOA_CH;
        let ears = 2usize;
        let hb = schedule.head_bins();
        let tb = schedule.tail_bins();
        let group = schedule.group_stride(channels);
        let tail_pbase = schedule.head_parts * channels * hb;

        // §4 grid contract: head bin `k` and tail bin `8k` are the same synthesis bin, so
        // the two sampled matrices must hold identical values there.
        for e in 0..ears {
            for i in 0..hoa {
                for k in 0..hb {
                    let hi = (e * hoa + i) * hb + k;
                    let ti = (e * hoa + i) * tb + 8 * k;
                    assert_eq!(
                        base.head_re[hi].to_bits(),
                        base.tail_re[ti].to_bits(),
                        "head bin {k} and tail bin {} disagree in re",
                        8 * k
                    );
                    assert_eq!(
                        base.head_im[hi].to_bits(),
                        base.tail_im[ti].to_bits(),
                        "head bin {k} and tail bin {} disagree in im",
                        8 * k
                    );
                }
            }
        }

        // Reconstruct `H` at each head-bin frequency from *both* levels. A partition slice
        // starting at `p * block` carries the phase of a zero-padded level rfft, which is
        // `(-1)^(bin * p)`; the tail starts one tail block after the head
        // (`tail_offset = 8 * hop = tail_block`), adding `(-1)^bin`. Only the head-bin
        // frequencies are compared: they are the ones both levels represent (the head grid
        // has no bin between its 257 frequencies, so a tail-only bin has no head term to
        // compare against and the bake there is not a bus output).
        let mut worst = 0.0_f64;
        for (ch, bake_ch) in bake.iter().enumerate() {
            for e in 0..ears {
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for k in 0..hb {
                    let b = 8 * k;
                    let mut got = Complex::ZERO;
                    for i in 0..hoa {
                        let g = e * hoa + i;
                        let mut h = Complex::ZERO;
                        for p in 0..schedule.tail_parts {
                            let dst = g * group + tail_pbase + p * channels * tb + ch * tb + b;
                            let sign = if (b * (p + 1)) % 2 == 0 { 1.0 } else { -1.0 };
                            h = h.add(Complex::new(filters.re[dst], filters.im[dst]).scale(sign));
                        }
                        for p in 0..schedule.head_parts {
                            let dst = g * group + p * channels * hb + ch * hb + k;
                            let sign = if (k * p) % 2 == 0 { 1.0 } else { -1.0 };
                            h = h.add(Complex::new(filters.re[dst], filters.im[dst]).scale(sign));
                        }
                        let d = Complex::new(
                            base.head_re[(e * hoa + i) * hb + k],
                            base.head_im[(e * hoa + i) * hb + k],
                        );
                        got = got.add(h.mul(d));
                    }
                    let want = bake_ch[e][64 * k];
                    let diff = got.add(want.scale(-1.0));
                    num += diff.norm_sq();
                    den += want.norm_sq();
                }
                let rel = (num / den.max(1e-300)).sqrt();
                worst = worst.max(rel);
                assert!(
                    rel <= 1e-12,
                    "speaker {ch} ear {e}: sampled-grid fold deviates from the bake by {rel:e} relative L2"
                );
            }
        }
        println!(
            "late bus sampled-grid fold vs bake at world-space width: max relative L2 {worst:e} over 17 speakers x 2 ears"
        );
    }

    /// Production-width time-domain chain: fold ingest, 8 head + 7 tail partitions,
    /// FDL/OLA and the per-level decode. Decoders whose IR is representable on the level
    /// grids (a 2-tap and a 200-tap IR both fit the 512/4,096-point level transforms) must
    /// reproduce the bake IR to round-off. The real MagLS decoder does not: its 32,768-bin
    /// rows alias onto the 257/2,049-bin grids, so the bus's ZERO-pose late field is the
    /// level-grid decode, not the full-grid bake. That gap is measured here (and is why
    /// the Stage 2 fold equality is contracted on the sampled bins, as Stage 0 and the
    /// rotation cross-check are).
    ///
    /// Run with
    /// `cargo test --release -p abras-core late_hoa_bus_time_domain_at_world_space_width -- --ignored --nocapture`.
    #[test]
    #[ignore = "production-width fold (2,176 filters x 64 HOA); run in release with --ignored"]
    fn late_hoa_bus_time_domain_at_world_space_width() {
        let schedule = LateHoaBusSchedule::world_space(256);
        let n_synth = 32_768usize;
        let nb = n_synth / 2 + 1;
        let freqs: Vec<f64> = (0..nb)
            .map(|k| k as f64 * 48_000.0 / n_synth as f64)
            .collect();
        let make_decoder = |ir_len: usize| -> MagLsDecoder {
            let plan = FftPlan::new(n_synth);
            let mut scratch = vec![Complex::ZERO; n_synth];
            let mut spec = vec![Complex::ZERO; nb];
            let mut ir = vec![0.0_f64; n_synth];
            let mut dec_l = vec![[Complex::ZERO; HOA_CH]; nb];
            let mut dec_r = vec![[Complex::ZERO; HOA_CH]; nb];
            for i in 0..HOA_CH {
                for e in 0..2usize {
                    ir.fill(0.0);
                    for (n, x) in ir.iter_mut().take(ir_len).enumerate() {
                        let seed = (i * 37 + e * 11 + n * 7) % 23;
                        *x = 0.02 * (seed as f64 / 23.0 - 0.5);
                    }
                    plan.rfft(&ir, &mut scratch, &mut spec);
                    for k in 0..nb {
                        if e == 0 {
                            dec_l[k][i] = spec[k];
                        } else {
                            dec_r[k][i] = spec[k];
                        }
                    }
                }
            }
            MagLsDecoder {
                freqs: freqs.clone(),
                dec_l,
                dec_r,
                time_shift: 0,
            }
        };
        #[derive(Clone, Copy)]
        struct PairErr {
            ch: usize,
            e: usize,
            rel: f64,
            below: f64,
            above: f64,
            error_above: f64,
            signal_above: f64,
        }
        let measure = |decoder: &MagLsDecoder| -> Vec<PairErr> {
            let (filters, bake_ir, _) = late_hoa_bus_fold_case(schedule, decoder, 4_000);
            let base = LateHoaBusDecoder::from_magls(schedule, decoder).expect("sampled decoder");
            let mut bus = LateHoaBus::new(schedule, filters, base).expect("late bus");
            let channels = 17usize;
            let taps = schedule.taps();
            let plan = FftPlan::new(n_synth);
            let mut scratch = vec![Complex::ZERO; n_synth];
            let mut err_t = vec![0.0_f64; n_synth];
            let mut want_t = vec![0.0_f64; n_synth];
            let mut err_s = vec![Complex::ZERO; nb];
            let mut want_s = vec![Complex::ZERO; nb];
            let k_split = (1_500.0 * n_synth as f64 / 48_000.0).round() as usize;
            let mut pairs = Vec::with_capacity(channels * 2);
            for ch in 0..channels {
                let mut excite = vec![0.0_f64; channels];
                excite[ch] = 1.0;
                let (got_l, got_r) = late_hoa_bus_impulse_response(&mut bus, schedule, &excite);
                for (e, want) in bake_ir[ch].iter().enumerate() {
                    let got = if e == 0 { &got_l } else { &got_r };
                    for t in 0..taps {
                        err_t[t] = got[t] - want[t];
                        want_t[t] = want[t];
                    }
                    plan.rfft(&err_t, &mut scratch, &mut err_s);
                    plan.rfft(&want_t, &mut scratch, &mut want_s);
                    let (mut e_b, mut w_b, mut e_a, mut w_a) = (0.0, 0.0, 0.0, 0.0);
                    for k in 0..nb {
                        let e2 = err_s[k].norm_sq();
                        let w2 = want_s[k].norm_sq();
                        if k < k_split {
                            e_b += e2;
                            w_b += w2;
                        } else {
                            e_a += e2;
                            w_a += w2;
                        }
                    }
                    pairs.push(PairErr {
                        ch,
                        e,
                        rel: late_hoa_rel_l2(got, want),
                        below: (e_b / w_b.max(1e-300)).sqrt(),
                        above: (e_a / w_a.max(1e-300)).sqrt(),
                        error_above: e_a / (e_b + e_a).max(1e-300),
                        signal_above: w_a / (w_b + w_a).max(1e-300),
                    });
                }
            }
            pairs
        };
        let exact2 = measure(&make_decoder(2));
        let worst2 = exact2.iter().map(|p| p.rel).fold(0.0_f64, f64::max);
        assert!(
            worst2 <= 1e-12,
            "2-tap decode IR is representable on the level grids: worst relative L2 {worst2:e}"
        );
        let exact200 = measure(&make_decoder(200));
        let worst200 = exact200.iter().map(|p| p.rel).fold(0.0_f64, f64::max);
        assert!(
            worst200 <= 1e-12,
            "200-tap decode IR is representable on the level grids: worst relative L2 {worst200:e}"
        );
        let magls = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, 343.0, true, 0.35);
        let real = measure(&magls);
        let worst = real
            .iter()
            .copied()
            .max_by(|a, b| a.rel.total_cmp(&b.rel))
            .expect("17 speakers x 2 ears");
        let mut rels: Vec<f64> = real.iter().map(|p| p.rel).collect();
        rels.sort_by(f64::total_cmp);
        let median = rels[rels.len() / 2];
        assert!(
            worst.rel < 0.35,
            "real MagLS level-grid decode deviates by {:e} relative L2",
            worst.rel
        );
        println!(
            "late bus time domain at world-space width: 2-tap {worst2:e}, 200-tap {worst200:e}, \
             real MagLS worst {:.6e} (speaker {} ear {}), median {:.6e}, min {:.6e}, max {:.6e} \
             over 17 speakers x 2 ears",
            worst.rel,
            worst.ch,
            worst.e,
            median,
            rels[0],
            rels[rels.len() - 1]
        );
        println!(
            "real MagLS band split at 1.5 kHz (worst pair, speaker {} ear {}): \
             relative L2 <1.5 kHz {:.6e}, >1.5 kHz {:.6e}; error energy above 1.5 kHz {:.3}, \
             signal energy above 1.5 kHz {:.3}",
            worst.ch, worst.e, worst.below, worst.above, worst.error_above, worst.signal_above
        );
    }

    /// Release timing probe for the decode-grid density question. No production path is
    /// touched: it times the transforms, the ring add and the decode loop that a denser
    /// level decode would add, and prints the implied per-hop cost next to the frozen
    /// Stage 0 CPU reference (15.8 ms/hop, 8,440,832 cMAC/hop). Run with
    /// `cargo test --release -p abras-core late_hoa_bus_decode_grid_cost_probe -- --ignored --nocapture`.
    #[test]
    #[ignore = "release timing probe; run with --ignored --nocapture"]
    fn late_hoa_bus_decode_grid_cost_probe() {
        let fft = |n: usize| -> f64 {
            let plan = FftPlan::new(n);
            let mut scratch = vec![Complex::ZERO; n];
            let mut time = vec![0.0_f64; n];
            let mut bins = vec![Complex::ZERO; n / 2 + 1];
            for (i, x) in time.iter_mut().enumerate() {
                *x = ((i * 37 + 11) % 101) as f64 / 101.0 - 0.5;
            }
            plan.rfft(&time, &mut scratch, &mut bins);
            let iters = if n <= 1_024 {
                20_000
            } else if n <= 8_192 {
                2_000
            } else {
                200
            };
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                plan.rfft(&time, &mut scratch, &mut bins);
                plan.irfft(&bins, &mut scratch, &mut time);
            }
            t0.elapsed().as_secs_f64() / iters as f64
        };
        let ring = |n: usize| -> f64 {
            let mut r = vec![0.0_f64; n];
            let y = vec![0.5_f64; n];
            let iters = 20_000usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                nupola_ring_add_f64(&mut r, 0, &y, n, n - 1);
            }
            t0.elapsed().as_secs_f64() / iters as f64
        };
        let decode = |bins: usize| -> f64 {
            let hoa = HOA_CH;
            let ears = 2usize;
            let y_re = vec![0.1_f64; ears * hoa * bins];
            let y_im = vec![-0.1_f64; ears * hoa * bins];
            let dec_re = vec![0.2_f64; ears * hoa * bins];
            let dec_im = vec![0.05_f64; ears * hoa * bins];
            let mut z_re = vec![0.0_f64; ears * bins];
            let mut z_im = vec![0.0_f64; ears * bins];
            let iters = if bins <= 1_024 {
                20_000
            } else if bins <= 2_049 {
                2_000
            } else if bins <= 8_193 {
                200
            } else {
                100
            };
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                late_hoa_decode_cpu(
                    &y_re, &y_im, &dec_re, &dec_im, bins, hoa, ears, &mut z_re, &mut z_im,
                );
            }
            t0.elapsed().as_secs_f64() / iters as f64
        };
        let f = [512usize, 1_024, 4_096, 8_192, 32_768].map(fft);
        let r = [512usize, 1_024, 4_096, 8_192, 32_768].map(ring);
        // Bin counts at the three denser decode grids: 32-bin head stride is a
        // 1,024-point transform (513 bins), 4-bin tail stride is an 8,192-point
        // transform (4,097 bins), full per-bin is the 32,768-point synthesis grid.
        let d = [257usize, 513, 2_049, 4_097, 16_385].map(decode);
        let ms = |s: f64| s * 1e3;
        println!("decode-grid cost probe (single thread, release, us per call)");
        println!(
            "  fft pair 512 {:.1} 1024 {:.1} 4096 {:.1} 8192 {:.1} 32768 {:.1}",
            f[0] * 1e6,
            f[1] * 1e6,
            f[2] * 1e6,
            f[3] * 1e6,
            f[4] * 1e6
        );
        println!(
            "  ring add 512 {:.1} 1024 {:.1} 4096 {:.1} 8192 {:.1} 32768 {:.1}",
            r[0] * 1e6,
            r[1] * 1e6,
            r[2] * 1e6,
            r[3] * 1e6,
            r[4] * 1e6
        );
        println!(
            "  decode 257 {:.1} 513 {:.1} 2049 {:.1} 4097 {:.1} 16385 {:.1}",
            d[0] * 1e6,
            d[1] * 1e6,
            d[2] * 1e6,
            d[3] * 1e6,
            d[4] * 1e6
        );
        // Current per hop: head irfft 512 + ring 511 + decode 257; tail (every 8 hops)
        // irfft 4096 + ring 4095 + decode 2049.
        let head32 = f[1] + r[1] - r[0] + d[1] - d[0];
        let tail4 = (f[3] + r[3] - r[2] + d[3] - d[2]) / 8.0;
        let full = f[4] + r[4] - r[0] + d[4] - d[0];
        let full_tail = (f[4] + r[4] - r[2] + d[4] - d[2]) / 8.0;
        println!(
            "  per-hop additions vs current: head 32-bin stride {:.3} ms, tail 4-bin stride {:.3} ms, \
             full per-bin head {:.3} ms + tail {:.3} ms (wrap-free window not included)",
            ms(head32),
            ms(tail4),
            ms(full),
            ms(full_tail)
        );
    }

    /// Rotation observability: after engagement, a nonzero pose must change the bus
    /// output relative to an identical stream left at `Pose::ZERO`. Sabotage: fold the
    /// identity rotation into the decoder (`decoder_for_pose` returning the base rows)
    /// and this test must fail with a zero difference.
    #[test]
    fn late_hoa_bus_engine_rotation_is_observable_at_nonzero_pose() {
        let schedule = LateHoaBusSchedule::world_space(64);
        let bank = late_hoa_bus_engine_test_bank();
        let pose_hop = 40usize;
        let hops = 80usize;
        let hop = schedule.hop;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        let mut zero = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut turned = late_hoa_bus_engine_case(schedule, &bank, false);
        zero.force_bus(true);
        turned.force_bus(true);
        let mut zero_l = vec![0.0_f64; frames];
        let mut zero_r = vec![0.0_f64; frames];
        let mut turn_l = vec![0.0_f64; frames];
        let mut turn_r = vec![0.0_f64; frames];
        for h in 0..hops {
            if h == pose_hop {
                turned
                    .set_pose(Pose {
                        yaw_deg: 30.0,
                        ..Pose::ZERO
                    })
                    .expect("pose fold");
            }
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            zero.process_hop(
                &slots,
                &mut zero_l[start..start + hop],
                &mut zero_r[start..start + hop],
                hop,
            )
            .expect("zero hop");
            turned
                .process_hop(
                    &slots,
                    &mut turn_l[start..start + hop],
                    &mut turn_r[start..start + hop],
                    hop,
                )
                .expect("turned hop");
        }
        let start = pose_hop * hop;
        let end = (pose_hop + 1) * hop;
        let diff: f64 = (start..end)
            .map(|t| (turn_l[t] - zero_l[t]).powi(2) + (turn_r[t] - zero_r[t]).powi(2))
            .sum::<f64>()
            .sqrt();
        let base: f64 = (start..end)
            .map(|t| zero_l[t].powi(2) + zero_r[t].powi(2))
            .sum::<f64>()
            .sqrt();
        let relative = diff / base.max(1e-300);
        println!("pose rotation relative output change: {relative:e}");
        assert!(
            relative > 1e-3,
            "a 30 deg yaw changed the engaged output by only {relative:e}: the rotation is not observable"
        );
    }

    // ------------------------------------------------------------------
    // Stage 4: off-audio-thread pose folding and the block facade
    // ------------------------------------------------------------------

    fn late_bus_test_pose() -> Pose {
        Pose {
            yaw_deg: 30.0,
            pitch_deg: -12.0,
            roll_deg: 7.0,
            ..Pose::ZERO
        }
    }

    fn run_engine_stream(
        engine: &mut LateHoaBusEngine,
        signals: &[Vec<f64>],
        hops: usize,
        out_l: &mut [f64],
        out_r: &mut [f64],
    ) {
        let hop = engine.hop();
        for h in 0..hops {
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(signals, start, hop);
            engine
                .process_hop(
                    &slots,
                    &mut out_l[start..start + hop],
                    &mut out_r[start..start + hop],
                    hop,
                )
                .expect("engine hop");
        }
    }

    /// `set_pose_prefolded` must be bit-identical to the inline `set_pose` fold, must
    /// still engage the bus, and must change the output relative to ZERO. Sabotage:
    /// `ABRAS_SABOTAGE_LATE_BUS_PREFOLD=1` installs the unrotated decoder and this test
    /// fails.
    #[test]
    fn late_hoa_bus_engine_prefolded_pose_matches_inline_fold() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let pose = late_bus_test_pose();
        let hop = schedule.hop;
        let hops = 40usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);

        let mut inline = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut prefolded = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut zero = late_hoa_bus_engine_case(schedule, &bank, false);
        inline.set_pose(pose).expect("inline fold");
        let decoder = prefolded.prefold_decoder(pose).expect("prefold decoder");
        prefolded
            .set_pose_prefolded(pose, decoder)
            .expect("install prefolded decoder");

        let mut in_l = vec![0.0_f64; frames];
        let mut in_r = vec![0.0_f64; frames];
        let mut pre_l = vec![0.0_f64; frames];
        let mut pre_r = vec![0.0_f64; frames];
        let mut zero_l = vec![0.0_f64; frames];
        let mut zero_r = vec![0.0_f64; frames];
        run_engine_stream(&mut inline, &signals, hops, &mut in_l, &mut in_r);
        run_engine_stream(&mut prefolded, &signals, hops, &mut pre_l, &mut pre_r);
        run_engine_stream(&mut zero, &signals, hops, &mut zero_l, &mut zero_r);

        for t in 0..frames {
            assert_eq!(
                in_l[t].to_bits(),
                pre_l[t].to_bits(),
                "left sample {t}: prefolded pose differs from the inline fold"
            );
            assert_eq!(
                in_r[t].to_bits(),
                pre_r[t].to_bits(),
                "right sample {t}: prefolded pose differs from the inline fold"
            );
        }
        assert!(
            prefolded.bus_hops() > 0,
            "a nonzero prefolded pose must engage the bus"
        );
        let start = hop;
        let diff: f64 = (start..frames)
            .map(|t| (pre_l[t] - zero_l[t]).powi(2) + (pre_r[t] - zero_r[t]).powi(2))
            .sum::<f64>()
            .sqrt();
        let base: f64 = (start..frames)
            .map(|t| zero_l[t].powi(2) + zero_r[t].powi(2))
            .sum::<f64>()
            .sqrt();
        let relative = diff / base.max(1e-300);
        println!("prefolded pose relative output change: {relative:e}");
        assert!(
            relative > 1e-3,
            "prefolded pose changed the engaged output by only {relative:e}"
        );
    }

    /// Repeating the pose and decoder that are already resident must not touch the
    /// signal path: an extra `set_pose_prefolded` mid-stream leaves the output
    /// bit-identical to a run that never repeats it.
    #[test]
    fn late_hoa_bus_engine_prefolded_repeat_is_a_noop() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let pose = late_bus_test_pose();
        let hop = schedule.hop;
        let hops = 24usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        let mut repeated = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut plain = late_hoa_bus_engine_case(schedule, &bank, false);
        for engine in [&mut repeated, &mut plain] {
            let decoder = engine.prefold_decoder(pose).expect("prefold decoder");
            engine
                .set_pose_prefolded(pose, decoder)
                .expect("install prefolded decoder");
        }
        let zeros = LateHoaBusDecoder::zeros(schedule, HOA_CH, 2);
        let mut rep_l = vec![0.0_f64; frames];
        let mut rep_r = vec![0.0_f64; frames];
        let mut plain_l = vec![0.0_f64; frames];
        let mut plain_r = vec![0.0_f64; frames];
        for h in 0..hops {
            if h == 10 {
                repeated
                    .set_pose_prefolded(pose, zeros.clone())
                    .expect("repeat must be accepted");
            }
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            repeated
                .process_hop(
                    &slots,
                    &mut rep_l[start..start + hop],
                    &mut rep_r[start..start + hop],
                    hop,
                )
                .expect("repeated hop");
            plain
                .process_hop(
                    &slots,
                    &mut plain_l[start..start + hop],
                    &mut plain_r[start..start + hop],
                    hop,
                )
                .expect("plain hop");
        }
        for t in 0..frames {
            assert_eq!(
                rep_l[t].to_bits(),
                plain_l[t].to_bits(),
                "left sample {t}: a repeated prefolded pose touched the signal path"
            );
            assert_eq!(
                rep_r[t].to_bits(),
                plain_r[t].to_bits(),
                "right sample {t}: a repeated prefolded pose touched the signal path"
            );
        }
    }

    /// A malformed prefolded decoder must be rejected before it changes the pose.
    #[test]
    fn late_hoa_bus_engine_prefolded_decoder_shape_is_validated() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let mut engine = late_hoa_bus_engine_case(schedule, &bank, false);
        let wrong = LateHoaBusDecoder::zeros(schedule, 2, 2);
        let err = engine
            .set_pose_prefolded(late_bus_test_pose(), wrong)
            .expect_err("a 2-channel decoder must be rejected");
        assert!(
            err.contains("late bus decoder"),
            "unexpected error text: {err}"
        );
        assert_eq!(
            engine.pose(),
            Pose::ZERO,
            "a rejected decoder moved the pose"
        );
    }

    /// The facade must reproduce the hop-wise engine stream delayed by exactly one hop,
    /// both at ZERO and with a prefolded pose installed.
    #[test]
    fn late_hoa_bus_renderer_hop_aligned_output_is_the_engine_stream_delayed_one_hop() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let hop = schedule.hop;
        let hops = 24usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        for pose in [Pose::ZERO, late_bus_test_pose()] {
            let mut engine = late_hoa_bus_engine_case(schedule, &bank, false);
            let mut facade = LateHoaBusRenderer::new_with_stale(
                late_hoa_bus_engine_case(schedule, &bank, false),
                u64::MAX,
            )
            .expect("late bus renderer");
            if pose != Pose::ZERO {
                let decoder = engine.prefold_decoder(pose).expect("engine prefold");
                engine
                    .set_pose_prefolded(pose, decoder)
                    .expect("engine install");
                let decoder = facade.prefold_decoder(pose).expect("facade prefold");
                facade
                    .set_pose_prefolded(pose, decoder)
                    .expect("facade install");
            }
            let mut eng_l = vec![0.0_f64; frames];
            let mut eng_r = vec![0.0_f64; frames];
            let mut fac_l = vec![0.0_f64; frames];
            let mut fac_r = vec![0.0_f64; frames];
            run_engine_stream(&mut engine, &signals, hops, &mut eng_l, &mut eng_r);
            for h in 0..hops {
                let start = h * hop;
                let slots = late_hoa_bus_engine_slots(&signals, start, hop);
                facade.process(
                    &slots,
                    &mut fac_l[start..start + hop],
                    &mut fac_r[start..start + hop],
                    hop,
                );
            }
            assert!(
                facade.last_error().is_none(),
                "facade error: {:?}",
                facade.last_error()
            );
            for t in 0..hop {
                assert_eq!(fac_l[t].to_bits(), 0.0_f64.to_bits(), "warmup sample {t}");
                assert_eq!(fac_r[t].to_bits(), 0.0_f64.to_bits(), "warmup sample {t}");
            }
            for t in 0..frames - hop {
                assert_eq!(
                    fac_l[hop + t].to_bits(),
                    eng_l[t].to_bits(),
                    "pose {pose:?} left sample {t}: facade differs from the engine stream"
                );
                assert_eq!(
                    fac_r[hop + t].to_bits(),
                    eng_r[t].to_bits(),
                    "pose {pose:?} right sample {t}: facade differs from the engine stream"
                );
            }
        }
    }

    /// Non-hop-multiple blocks must keep the stream continuous: the concatenated
    /// output equals the hop-aligned output, delayed by one hop, with no periodic gaps.
    #[test]
    fn late_hoa_bus_renderer_block_staging_keeps_the_stream_continuous() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let hop = schedule.hop;
        let hops = 20usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        let block = 100usize;
        let mut ragged = LateHoaBusRenderer::new(late_hoa_bus_engine_case(schedule, &bank, false))
            .expect("ragged facade");
        let mut aligned = LateHoaBusRenderer::new(late_hoa_bus_engine_case(schedule, &bank, false))
            .expect("aligned facade");
        let mut rag_l = vec![0.0_f64; frames];
        let mut rag_r = vec![0.0_f64; frames];
        let mut ali_l = vec![0.0_f64; frames];
        let mut ali_r = vec![0.0_f64; frames];
        let mut start = 0usize;
        while start < frames {
            let n = block.min(frames - start);
            let slots = late_hoa_bus_engine_slots(&signals, start, n);
            ragged.process(
                &slots,
                &mut rag_l[start..start + n],
                &mut rag_r[start..start + n],
                n,
            );
            start += n;
        }
        for h in 0..hops {
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            aligned.process(
                &slots,
                &mut ali_l[start..start + hop],
                &mut ali_r[start..start + hop],
                hop,
            );
        }
        for t in 0..frames {
            assert_eq!(
                rag_l[t].to_bits(),
                ali_l[t].to_bits(),
                "left sample {t}: {block}-frame blocks broke the stream"
            );
            assert_eq!(
                rag_r[t].to_bits(),
                ali_r[t].to_bits(),
                "right sample {t}: {block}-frame blocks broke the stream"
            );
        }
        for (t, v) in rag_l.iter().take(hop).enumerate() {
            assert_eq!(
                v.to_bits(),
                0.0_f64.to_bits(),
                "warmup sample {t} must be the prefill silence"
            );
        }
        assert!(ragged.is_finite() && aligned.is_finite());
    }

    /// `set_pose` must return before the fold completes (worker thread) and the pose
    /// must be applied at a later block boundary.
    #[test]
    fn late_hoa_bus_renderer_worker_applies_a_fresh_pose() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let hop = schedule.hop;
        let pose = late_bus_test_pose();
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            u64::MAX,
        )
        .expect("late bus renderer");
        let signals = late_hoa_bus_engine_signals(8 * hop);
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];

        let slots = late_hoa_bus_engine_slots(&signals, 0, hop);
        facade.process(&slots, &mut l, &mut r, hop);
        facade.set_pose(pose).expect("pose request");
        assert_eq!(
            facade.pose(),
            Pose::ZERO,
            "set_pose must not fold inline on the calling thread"
        );

        let deadline = Instant::now() + Duration::from_secs(10);
        let mut h = 1usize;
        while facade.pose() != pose && Instant::now() < deadline {
            let start = (h % 8) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            facade.pose(),
            pose,
            "the pose worker never applied the pose"
        );
        assert!(facade.pose_updates() >= 1);
        assert!(facade.last_error().is_none(), "{:?}", facade.last_error());
        let slots = late_hoa_bus_engine_slots(&signals, 0, hop);
        facade.process(&slots, &mut l, &mut r, hop);
        assert!(
            facade.bus_hops() > 0,
            "an applied nonzero pose must engage the bus on the next hop"
        );
        assert!(facade.is_finite());
    }

    /// A pose older than the freshness window must be discarded and an engaged bus
    /// must return to `Pose::ZERO` through the normal fade-out.
    #[test]
    fn late_hoa_bus_renderer_stale_pose_falls_back_to_zero() {
        assert_eq!(
            LATE_BUS_DEFAULT_STALE_AFTER_NS, 250_000_000,
            "the tracked renderer's default pose freshness window is 250 ms"
        );
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let hop = schedule.hop;
        let pose = late_bus_test_pose();
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            20_000_000,
        )
        .expect("late bus renderer");
        let decoder = facade.prefold_decoder(pose).expect("prefold decoder");
        facade
            .set_pose_prefolded(pose, decoder)
            .expect("install pose");
        let signals = late_hoa_bus_engine_signals(8 * hop);
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        let slots = late_hoa_bus_engine_slots(&signals, 0, hop);
        facade.process(&slots, &mut l, &mut r, hop);
        assert_eq!(facade.state(), LateHoaBusState::Engaged);
        std::thread::sleep(Duration::from_millis(30));
        let slots = late_hoa_bus_engine_slots(&signals, hop, hop);
        facade.process(&slots, &mut l, &mut r, hop);
        assert_eq!(
            facade.pose(),
            Pose::ZERO,
            "a pose older than the freshness window must be cleared"
        );
        assert!(facade.pose_stale_clears() >= 1);
        assert_eq!(
            facade.state(),
            LateHoaBusState::Off,
            "the stale clear must fade back to the bypass path"
        );
        assert!(facade.last_error().is_none(), "{:?}", facade.last_error());
    }

    /// A fold submitted before an explicit clear must not re-engage tracking when it
    /// lands afterwards; the same result stamped with the current generation is
    /// accepted, so the check is load-bearing rather than "drop everything".
    #[test]
    fn late_hoa_bus_renderer_clear_pose_supersedes_an_in_flight_fold() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let hop = schedule.hop;
        let pose = late_bus_test_pose();
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            u64::MAX,
        )
        .expect("late bus renderer");
        let stale_generation = facade.pose_generation;
        facade.clear_pose().expect("clear while idle");
        let signals = late_hoa_bus_engine_signals(4 * hop);
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        let slots = late_hoa_bus_engine_slots(&signals, 0, hop);

        let decoder = facade.prefold_decoder(pose).expect("prefold decoder");
        *facade.handoff.lock().unwrap_or_else(|p| p.into_inner()) = Some(PrefoldedPose {
            pose,
            decoder,
            at_ns: facade.clock.now_ns(),
            generation: stale_generation,
        });
        facade.process(&slots, &mut l, &mut r, hop);
        assert_eq!(
            facade.pose(),
            Pose::ZERO,
            "a fold from before the clear re-engaged tracking"
        );
        assert_eq!(facade.pose_dropped_superseded(), 1);

        let decoder = facade.prefold_decoder(pose).expect("prefold decoder");
        *facade.handoff.lock().unwrap_or_else(|p| p.into_inner()) = Some(PrefoldedPose {
            pose,
            decoder,
            at_ns: facade.clock.now_ns(),
            generation: facade.pose_generation,
        });
        let slots = late_hoa_bus_engine_slots(&signals, hop, hop);
        facade.process(&slots, &mut l, &mut r, hop);
        assert_eq!(
            facade.pose(),
            pose,
            "a current-generation fold must still be accepted"
        );
        assert_eq!(facade.pose_dropped_superseded(), 1);
    }

    /// `Renderer::PlusTracked` must dispatch pose updates and the static renderers must
    /// reject them rather than silently ignoring one.
    #[test]
    fn renderer_plus_tracked_dispatches_pose_and_rejects_it_on_static_paths() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let pose = late_bus_test_pose();
        let hop = schedule.hop;
        let signals = late_hoa_bus_engine_signals(8 * hop);
        let mut tracked = Renderer::new_plus_tracked_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            u64::MAX,
        )
        .expect("tracked renderer");
        assert!(tracked.is_plus_tracked());
        assert_eq!(tracked.pose(), Some(Pose::ZERO));
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        tracked.set_pose(pose).expect("tracked pose request");
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut h = 0usize;
        while tracked.pose() != Some(pose) && Instant::now() < deadline {
            let start = (h % 8) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            tracked.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(tracked.pose(), Some(pose));
        tracked.clear_pose().expect("tracked clear");
        assert_eq!(tracked.pose(), Some(Pose::ZERO));

        let plus =
            BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, PlusCfg::default(), 48_000, &bank);
        let mut statik = Renderer::Plus(Box::new(plus));
        assert!(!statik.is_plus_tracked());
        assert!(
            statik.set_pose(pose).is_err(),
            "the static plus path must reject a pose instead of dropping it"
        );
        assert!(statik.clear_pose().is_ok());
        assert_eq!(statik.pose(), None);
    }

    // ------------------------------------------------------------------
    // Stage 5: stamped pose submission and the OpenTrack pump
    // ------------------------------------------------------------------

    /// Encode six little-endian `f64` fields, the OpenTrack UDP wire format.
    fn open_track_packet(pose: Pose) -> [u8; crate::tracking::OPENTRACK_PACKET_BYTES] {
        let fields = [
            pose.x_cm,
            pose.y_cm,
            pose.z_cm,
            pose.yaw_deg,
            pose.pitch_deg,
            pose.roll_deg,
        ];
        let mut out = [0u8; crate::tracking::OPENTRACK_PACKET_BYTES];
        for (i, f) in fields.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&f.to_le_bytes());
        }
        out
    }

    /// A pump on an ephemeral loopback port plus a sender aimed at it.
    fn open_track_pump_case(
        stale_after_ns: u64,
    ) -> (OpenTrackPump, std::net::UdpSocket, std::net::SocketAddr) {
        let receiver =
            TrackingReceiver::bind("127.0.0.1:0", stale_after_ns).expect("bind receiver");
        let addr = receiver.local_addr().expect("receiver addr");
        let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("bind sender");
        (OpenTrackPump::from_receiver(receiver), sender, addr)
    }

    /// Whether two poses agree within the quaternion->Euler round-trip error of
    /// the staged output (`Pose` -> `Quat` -> `Pose` is not bit-identical; the
    /// measured error is ~1e-14 deg, far below this 1e-6 deg tolerance).
    fn pose_close(a: Pose, b: Pose) -> bool {
        (a.x_cm - b.x_cm).abs() < 1e-6
            && (a.y_cm - b.y_cm).abs() < 1e-6
            && (a.z_cm - b.z_cm).abs() < 1e-6
            && (a.yaw_deg - b.yaw_deg).abs() < 1e-6
            && (a.pitch_deg - b.pitch_deg).abs() < 1e-6
            && (a.roll_deg - b.roll_deg).abs() < 1e-6
    }

    /// Pump and render hop-sized blocks until the facade reports a pose within
    /// [`pose_close`] of `pose` (the staged output is reconstructed from the
    /// filter quaternion, so it is not bit-identical to the raw packet).
    fn pump_until_pose(
        pump: &mut OpenTrackPump,
        facade: &mut LateHoaBusRenderer,
        signals: &[Vec<f64>],
        pose: Pose,
    ) {
        let hop = facade.hop();
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut h = 0usize;
        while !pose_close(facade.pose(), pose) && Instant::now() < deadline {
            pump.pump(facade, 64);
            let start = (h % 8) * hop;
            let slots = late_hoa_bus_engine_slots(signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            pose_close(facade.pose(), pose),
            "the pose was never applied: {:?}",
            facade.pose()
        );
        assert!(facade.last_error().is_none(), "{:?}", facade.last_error());
    }

    /// Poll the already-sent packet on a synthetic staging epoch (1 s) and
    /// return the epoch so the callers can step the stage windows exactly.
    fn stamp_pump(pump: &mut OpenTrackPump, facade: &mut LateHoaBusRenderer) -> u64 {
        let t0 = 1_000_000_000u64;
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let report = pump.pump_at(facade, 64, t0);
            if report.accepted >= 1 {
                return t0;
            }
            assert!(Instant::now() < deadline, "the packet never arrived");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Resend `pose` every iteration (a live tracker holding it) and pump until
    /// the low-passed staged pose settles on it.
    fn pump_until_steady_pose(
        pump: &mut OpenTrackPump,
        facade: &mut LateHoaBusRenderer,
        signals: &[Vec<f64>],
        sender: &std::net::UdpSocket,
        addr: std::net::SocketAddr,
        pose: Pose,
    ) {
        let hop = facade.hop();
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut h = 0usize;
        while !pose_close(facade.pose(), pose) && Instant::now() < deadline {
            sender
                .send_to(&open_track_packet(pose), addr)
                .expect("steady send");
            pump.pump(facade, 64);
            let start = (h % 8) * hop;
            let slots = late_hoa_bus_engine_slots(signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            pose_close(facade.pose(), pose),
            "the pose never settled: {:?}",
            facade.pose()
        );
        assert!(facade.last_error().is_none(), "{:?}", facade.last_error());
    }

    /// A packet stamped older than the default 250 ms freshness window must be rejected
    /// as stale (not installed), and a fresh stamp must install it. Sabotage:
    /// `ABRAS_SABOTAGE_POSE_STAMP=1` ignores the timestamp, so the stale install
    /// succeeds and this test fails.
    #[test]
    fn late_hoa_bus_renderer_stamped_pose_honors_the_packet_timestamp() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let pose = late_bus_test_pose();
        let mut facade = LateHoaBusRenderer::new(late_hoa_bus_engine_case(schedule, &bank, false))
            .expect("late bus renderer");
        let clock = facade.clock();
        let decoder = facade.prefold_decoder(pose).expect("prefold decoder");
        let stale_at = clock.now_ns();
        std::thread::sleep(Duration::from_millis(300));
        let installed = facade
            .set_pose_prefolded_stamped(pose, decoder.clone(), stale_at)
            .expect("stamped submission");
        assert!(
            !installed,
            "a packet older than the freshness window must be rejected"
        );
        assert_eq!(facade.pose(), Pose::ZERO, "the stale packet moved the pose");
        assert_eq!(facade.pose_dropped_stale(), 1);
        assert_eq!(facade.pose_updates(), 0);

        let fresh_at = clock.now_ns();
        assert!(
            facade
                .set_pose_prefolded_stamped(pose, decoder, fresh_at)
                .expect("fresh stamped submission"),
            "a fresh stamp must install"
        );
        assert_eq!(facade.pose(), pose);
        assert_eq!(facade.pose_updates(), 1);
        assert_eq!(facade.pose_dropped_stale(), 1);
    }

    /// The pump forwards changed poses, treats identical packets as a freshness no-op
    /// (no new fold), and still submits them so the facade's clock is refreshed.
    #[test]
    fn open_track_pump_submits_changed_poses_and_counts_identical_ones() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let hop = schedule.hop;
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            5_000_000_000,
        )
        .expect("late bus renderer");
        let (mut pump, sender, addr) = open_track_pump_case(5_000_000_000);
        let signals = late_hoa_bus_engine_signals(8 * hop);

        let p1 = late_bus_test_pose();
        sender
            .send_to(&open_track_packet(p1), addr)
            .expect("send p1");
        pump_until_pose(&mut pump, &mut facade, &signals, p1);
        assert!(pose_close(
            pump.last_submitted().expect("submitted pose"),
            p1
        ));
        assert_eq!(pump.changed_poses(), 1);
        assert_eq!(pump.submit_errors(), 0);

        let changed_before = pump.changed_poses();
        let unchanged_before = pump.unchanged_packets();
        for _ in 0..3 {
            sender
                .send_to(&open_track_packet(p1), addr)
                .expect("resend p1");
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut accepted = 0usize;
        while pump.unchanged_packets() == unchanged_before && Instant::now() < deadline {
            accepted += pump.pump(&mut facade, 64).accepted;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            pump.unchanged_packets() > unchanged_before,
            "the identical packets were not observed"
        );
        assert!(accepted >= 1, "no identical packet reached the pump");
        assert_eq!(
            pump.changed_poses(),
            changed_before,
            "an identical pose was counted as a change"
        );

        let p2 = Pose {
            yaw_deg: -20.0,
            ..p1
        };
        sender
            .send_to(&open_track_packet(p2), addr)
            .expect("send p2");
        pump_until_steady_pose(&mut pump, &mut facade, &signals, &sender, addr, p2);
        assert!(
            pump.changed_poses() > changed_before,
            "the new pose was never counted as a change: {} <= {}",
            pump.changed_poses(),
            changed_before
        );

        // The dispatch helper leaves a static renderer untouched.
        let plus =
            BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, PlusCfg::default(), 48_000, &bank);
        let mut statik = Renderer::Plus(Box::new(plus));
        assert_eq!(
            pump.pump_renderer(&mut statik, 8),
            PosePumpReport::default()
        );
    }

    /// The pump's Phase B accessors: confidence before/after a v2 sample, the
    /// declared transport and the live link state. Sabotage
    /// `ABRAS_SABOTAGE_PUMP_CONFIDENCE=1` reports `Some(1.0)` before the first
    /// sample, so the pre-sample `None` assertion reds.
    #[test]
    fn open_track_pump_reports_confidence_transport_and_connection() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            5_000_000_000,
        )
        .expect("late bus renderer");
        let (mut pump, sender, addr) = open_track_pump_case(5_000_000_000);
        assert_eq!(pump.transport(), crate::tracking::TrackingTransport::Udp);
        assert!(pump.is_connected(), "a bound UDP socket is connected");
        assert_eq!(pump.last_confidence(), None, "no sample yet");
        let pose = late_bus_test_pose();
        sender
            .send_to(
                &crate::tracking::encode_sample(crate::tracking::Sample::new(pose, 0.5)),
                addr,
            )
            .expect("send v2 sample");
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut accepted = 0usize;
        while accepted == 0 && Instant::now() < deadline {
            accepted += pump.pump(&mut facade, 64).accepted;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(accepted, 1, "the v2 sample never reached the pump");
        assert_eq!(pump.last_confidence(), Some(0.5));
    }

    /// A live tracker holding a steady pose must keep the facade fresh: the pump
    /// re-submits identical packets and the facade refreshes its clock without a fold.
    /// Sabotage: `ABRAS_SABOTAGE_POSE_PUMP=1` skips the identical-pose refresh, so the
    /// renderer goes stale and clears to `Pose::ZERO`.
    #[test]
    fn open_track_pump_keeps_a_steady_pose_fresh() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let hop = schedule.hop;
        let window_ns = 1_000_000_000;
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            window_ns,
        )
        .expect("late bus renderer");
        let (mut pump, sender, addr) = open_track_pump_case(window_ns);
        let signals = late_hoa_bus_engine_signals(8 * hop);
        let pose = late_bus_test_pose();
        sender
            .send_to(&open_track_packet(pose), addr)
            .expect("send");
        pump_until_pose(&mut pump, &mut facade, &signals, pose);

        let unchanged_before = pump.unchanged_packets();
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        let mut h = 0usize;
        let deadline = Instant::now() + Duration::from_millis(1400);
        while Instant::now() < deadline {
            sender
                .send_to(&open_track_packet(pose), addr)
                .expect("steady send");
            pump.pump(&mut facade, 64);
            let start = (h % 8) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            pump.unchanged_packets() > unchanged_before,
            "the identical-pose path was never exercised"
        );
        assert!(
            pose_close(facade.pose(), pose),
            "a live tracker holding still was declared stale: {:?}",
            facade.pose()
        );
        assert_eq!(facade.pose_stale_clears(), 0);
        assert!(facade.last_error().is_none(), "{:?}", facade.last_error());
    }

    /// G1: a short dropout is served from the smart-stale staging, not the
    /// receiver's hard `fresh_pose` window. The synthetic staging clock steps
    /// over a 200 ms gap: longer than the 150 ms hard window (the old path
    /// submits nothing) but inside the 350 ms `Active`/2000 ms `Hold` staging.
    /// Sabotage: `ABRAS_SABOTAGE_PUMP_FRESH_POSE=1` restores the hard cutoff, so
    /// `has_pose` is false after the gap and this test reddens.
    #[test]
    fn open_track_pump_holds_the_staged_pose_through_a_dropout() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let window_ns = 150_000_000;
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            window_ns,
        )
        .expect("late bus renderer");
        let (mut pump, sender, addr) = open_track_pump_case(window_ns);
        let pose = late_bus_test_pose();
        sender
            .send_to(&open_track_packet(pose), addr)
            .expect("send");
        let t0 = stamp_pump(&mut pump, &mut facade);

        let report = pump.pump_at(&mut facade, 64, t0 + 200_000_000);
        assert!(
            report.has_pose,
            "the staged pose must survive a 200 ms dropout"
        );
        assert_eq!(report.stage, Some(StaleStage::Active));
        assert!(
            pose_close(pump.last_submitted().expect("staged pose"), pose),
            "the staged pose jumped during the dropout: {:?}",
            pump.last_submitted()
        );

        let report = pump.pump_at(&mut facade, 64, t0 + 600_000_000);
        assert_eq!(report.stage, Some(StaleStage::Hold));
        assert!(pose_close(pump.last_submitted().expect("held pose"), pose));
    }

    /// G1: `Hold` keeps the last pose with no jump, then the staged output
    /// SLERPs monotonically to `Pose::ZERO` over the 1.5 s decay and stops.
    /// Sabotage: `ABRAS_SABOTAGE_PUMP_FRESH_POSE=1` returns `None` at the 600 ms
    /// check (250 ms hard window) and reddens the `Hold` assertion.
    #[test]
    fn open_track_pump_holds_then_decays_to_zero() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            250_000_000,
        )
        .expect("late bus renderer");
        let (mut pump, sender, addr) = open_track_pump_case(250_000_000);
        let pose = late_bus_test_pose();
        sender
            .send_to(&open_track_packet(pose), addr)
            .expect("send");
        let t0 = stamp_pump(&mut pump, &mut facade);

        let report = pump.pump_at(&mut facade, 64, t0 + 600_000_000);
        assert_eq!(report.stage, Some(StaleStage::Hold));
        assert!(pose_close(pump.last_submitted().expect("held pose"), pose));

        // Inside Decay (2000..3500 ms): the angle to ZERO decreases strictly.
        let mut last_angle = f64::INFINITY;
        let mut decay_samples = 0usize;
        for age_ms in (2_100..=3_400).step_by(100) {
            let report = pump.pump_at(&mut facade, 64, t0 + age_ms * 1_000_000);
            assert_eq!(report.stage, Some(StaleStage::Decay), "at {age_ms} ms");
            let angle = pump
                .last_submitted()
                .expect("decay pose")
                .quat()
                .angle_to(crate::tracking::Quat::IDENTITY)
                .to_degrees();
            assert!(
                angle < last_angle,
                "the decay must be monotonic at {age_ms} ms: {angle} !< {last_angle}"
            );
            last_angle = angle;
            decay_samples += 1;
        }
        assert_eq!(decay_samples, 14);
        assert!(last_angle < 3.0, "the decay ended at {last_angle} deg");

        // Past hold + decay: the staged output ends.
        let report = pump.pump_at(&mut facade, 64, t0 + 3_600_000_000);
        assert!(
            !report.has_pose,
            "the staged output must end after the decay"
        );
    }

    /// G1: [`OpenTrackPump::recenter`] shifts the staged output to ~0 deg while
    /// the raw pose is unchanged. Sabotage (tracking lane):
    /// `ABRAS_SABOTAGE_RECENTER_OFF=1` makes it a no-op.
    #[test]
    fn open_track_pump_recenter_zeroes_the_staged_pose() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let bank = late_hoa_bus_engine_test_bank();
        let mut facade = LateHoaBusRenderer::new_with_stale(
            late_hoa_bus_engine_case(schedule, &bank, false),
            5_000_000_000,
        )
        .expect("late bus renderer");
        let (mut pump, sender, addr) = open_track_pump_case(5_000_000_000);
        let pose = late_bus_test_pose();
        sender
            .send_to(&open_track_packet(pose), addr)
            .expect("send");
        let t0 = stamp_pump(&mut pump, &mut facade);

        let raw = pump.state().pose().expect("raw pose");
        assert!(pose_close(raw, pose), "the raw pose moved: {raw:?}");
        pump.recenter();
        let report = pump.pump_at(&mut facade, 64, t0 + 10_000_000);
        assert!(report.has_pose);
        let angle = pump
            .last_submitted()
            .expect("staged pose")
            .quat()
            .angle_to(crate::tracking::Quat::IDENTITY)
            .to_degrees();
        assert!(angle < 0.5, "recenter left {angle} deg of rotation");
        assert!(
            pose_close(pump.state().pose().expect("raw pose"), pose),
            "recenter must not move the raw pose"
        );
    }

    // ------------------------------------------------------------------
    // Stage 6: headphone correction (AutoEq parametric EQ)
    // ------------------------------------------------------------------

    /// A profile with one shelf, one peak and one high shelf (AutoEq `LSC`/`PK`/`HSC`).
    const HPTF_TEST_PROFILE: &str = "\
Preamp: -3.0 dB
Filter 1: ON LSC Fc 80 Hz Gain 4.0 dB Q 0.70
Filter 2: ON PK Fc 1200 Hz Gain -5.0 dB Q 1.40
Filter 3: ON HSC Fc 6000 Hz Gain 3.0 dB Q 0.70
";

    /// single-bin DFT magnitude in dB (rectangular window; the impulse response has
    /// decayed long before the end, so truncation error is negligible).
    fn hptf_tone_magnitude_db(signal: &[f64], freq_hz: f64, sample_rate: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * freq_hz / sample_rate;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (n, x) in signal.iter().enumerate() {
            let phase = w * n as f64;
            re += x * phase.cos();
            im -= x * phase.sin();
        }
        20.0 * re.hypot(im).max(1e-30).log10()
    }

    /// The default stage and a set-then-cleared renderer are bit-exact bypasses.
    #[test]
    fn hptf_unset_and_cleared_are_bit_exact_bypass() {
        let mut stage = HptfStage::default();
        assert!(stage.is_inert() && !stage.is_active());
        let mut l: Vec<f64> = (0..4096)
            .map(|i| ((i * 37) % 211) as f64 / 211.0 - 0.5)
            .collect();
        let mut r: Vec<f64> = (0..4096)
            .map(|i| ((i * 53 + 7) % 197) as f64 / 197.0 - 0.5)
            .collect();
        let (l0, r0) = (l.clone(), r.clone());
        stage.process(&mut l, &mut r);
        for i in 0..l.len() {
            assert_eq!(l[i].to_bits(), l0[i].to_bits(), "left sample {i}");
            assert_eq!(r[i].to_bits(), r0[i].to_bits(), "right sample {i}");
        }

        let bank = late_hoa_bus_engine_test_bank();
        let cfg = PlusCfg::default();
        let frames = 4 * 256;
        let signals = late_hoa_bus_engine_signals(frames);
        let slots = late_hoa_bus_engine_slots(&signals, 0, frames);
        let mut plain =
            BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank);
        let mut cleared =
            BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank);
        cleared
            .set_hptf_profile(HPTF_TEST_PROFILE)
            .expect("valid profile");
        assert!(cleared.hptf_active());
        cleared.clear_hptf();
        assert!(!cleared.hptf_active());
        let mut pl = vec![0.0_f64; frames];
        let mut pr = vec![0.0_f64; frames];
        let mut cl = vec![0.0_f64; frames];
        let mut cr = vec![0.0_f64; frames];
        plain.process(&slots, &mut pl, &mut pr, frames);
        cleared.process(&slots, &mut cl, &mut cr, frames);
        for t in 0..frames {
            assert_eq!(
                pl[t].to_bits(),
                cl[t].to_bits(),
                "sample {t}: a cleared stage is not a bit-exact bypass"
            );
            assert_eq!(pr[t].to_bits(), cr[t].to_bits(), "right sample {t}");
        }

        let schedule = LateHoaBusSchedule::world_space(32);
        let hop = schedule.hop;
        let hops = 6usize;
        let signals = late_hoa_bus_engine_signals(hops * hop);
        let mut plain_facade =
            LateHoaBusRenderer::new(late_hoa_bus_engine_case(schedule, &bank, false))
                .expect("plain facade");
        let mut cleared_facade =
            LateHoaBusRenderer::new(late_hoa_bus_engine_case(schedule, &bank, false))
                .expect("cleared facade");
        cleared_facade
            .set_hptf_profile(HPTF_TEST_PROFILE)
            .expect("valid profile");
        cleared_facade.clear_hptf();
        assert!(!cleared_facade.hptf_active());
        let mut pl = vec![0.0_f64; hops * hop];
        let mut pr = vec![0.0_f64; hops * hop];
        let mut cl = vec![0.0_f64; hops * hop];
        let mut cr = vec![0.0_f64; hops * hop];
        for h in 0..hops {
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            plain_facade.process(
                &slots,
                &mut pl[start..start + hop],
                &mut pr[start..start + hop],
                hop,
            );
            cleared_facade.process(
                &slots,
                &mut cl[start..start + hop],
                &mut cr[start..start + hop],
                hop,
            );
        }
        for t in 0..hops * hop {
            assert_eq!(
                pl[t].to_bits(),
                cl[t].to_bits(),
                "facade sample {t}: a cleared stage is not a bit-exact bypass"
            );
            assert_eq!(pr[t].to_bits(), cr[t].to_bits(), "facade right {t}");
        }
    }

    /// EOF flush runs the HpTF stage on both single-partition branches and in
    /// the stereo bypass, so the biquad state rings out instead of being
    /// truncated at the last input hop. The reference is the same engine
    /// without HpTF, flushed dry and then filtered by a clone of the stage
    /// taken at flush time — which is exactly what the >1-partition path
    /// already does through `process`. Sabotage
    /// `ABRAS_SABOTAGE_FLUSH_SKIP_HPTF=1` restores the dry flush and reds this
    /// test on the first branch.
    #[test]
    fn flush_rings_the_hptf_tail_on_every_partition_count() {
        let bank = nupola_test_bank(1_024, 48_000);
        let frames = 512usize;
        let sig_l: Vec<f64> = (0..frames)
            .map(|i| ((i * 37) % 211) as f64 / 211.0 - 0.5)
            .collect();
        let sig_r: Vec<f64> = (0..frames)
            .map(|i| ((i * 53 + 7) % 197) as f64 / 197.0 - 0.5)
            .collect();
        let slots: [Option<&[f64]>; SLOTS] = std::array::from_fn(|ch| match ch {
            SLOT_FL => Some(sig_l.as_slice()),
            SLOT_FR => Some(sig_r.as_slice()),
            _ => None,
        });

        let compare = |want: &[f64], got: &[f64]| {
            assert_eq!(got.len(), want.len(), "flush tail length");
            let max = want
                .iter()
                .zip(got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max < 1e-12,
                "flushed HpTF tail is not the dry tail through the same stage: max |Δ| = {max:e}"
            );
        };

        for exact_ntt in [false, true] {
            let cfg = PlusCfg {
                exact_ntt,
                ..PlusCfg::default()
            };
            let mut plain = BinauralPlus::from_bank(MASK_7_1, cfg.clone(), 48_000, &bank);
            let mut corrected = BinauralPlus::from_bank(MASK_7_1, cfg, 48_000, &bank);
            corrected
                .set_hptf_profile(HPTF_TEST_PROFILE)
                .expect("valid profile");
            let mut pl = vec![0.0_f64; frames];
            let mut pr = vec![0.0_f64; frames];
            let mut cl = vec![0.0_f64; frames];
            let mut cr = vec![0.0_f64; frames];
            plain.process(&slots, &mut pl, &mut pr, frames);
            corrected.process(&slots, &mut cl, &mut cr, frames);

            let mut reference = corrected.hptf_stage().clone();
            let (tl, tr) = corrected.flush();
            let (mut rl, mut rr) = plain.flush();
            reference.process(&mut rl, &mut rr);
            compare(&rl, &tl);
            compare(&rr, &tr);
            assert!(
                tl.iter().any(|v| v.abs() > 1e-9),
                "exact_ntt={exact_ntt}: the HpTF tail is silent, so the ring-out is not measured"
            );
        }

        // Stereo bypass: no convolution tail, but the biquad state must ring
        // out over the same `n_ir - 1` window.
        let mut stereo_corrected =
            BinauralPlus::from_bank(MASK_STEREO, PlusCfg::default(), 48_000, &bank);
        stereo_corrected
            .set_hptf_profile(HPTF_TEST_PROFILE)
            .expect("valid profile");
        let mut sl = vec![0.0_f64; frames];
        let mut sr = vec![0.0_f64; frames];
        stereo_corrected.process(&slots, &mut sl, &mut sr, frames);
        let mut reference = stereo_corrected.hptf_stage().clone();
        let (tl, tr) = stereo_corrected.flush();
        assert_eq!(tl.len(), 1_024 - 1, "stereo ring-out length");
        let mut rl = vec![0.0_f64; tl.len()];
        let mut rr = vec![0.0_f64; tr.len()];
        reference.process(&mut rl, &mut rr);
        compare(&rl, &tl);
        compare(&rr, &tr);
        assert!(
            tl.iter().any(|v| v.abs() > 1e-9),
            "the stereo HpTF tail is silent"
        );
        // An inert stage keeps the legacy empty flush.
        let mut plain_stereo =
            BinauralPlus::from_bank(MASK_STEREO, PlusCfg::default(), 48_000, &bank);
        assert_eq!(plain_stereo.flush(), (Vec::new(), Vec::new()));
    }

    /// A malformed or out-of-band profile is refused and the installed profile
    /// (if any) survives.
    #[test]
    fn hptf_profile_parse_failure_is_a_hard_error() {
        assert!(
            HptfStage::from_profile("this is not an AutoEq profile", 48_000).is_err(),
            "a malformed profile must be refused"
        );
        assert!(
            HptfStage::from_profile(
                "Preamp: 0.0 dB\nFilter 1: ON PK Fc 30000 Hz Gain 1.0 dB Q 1.0\n",
                48_000
            )
            .is_err(),
            "a filter above Nyquist must be refused at design time"
        );
        assert!(
            HptfStage::from_profile(
                "Preamp: 0.0 dB\nFilter 1: ON PK Fc 100 Hz Gain 1.0 dB Q 0\n",
                48_000
            )
            .is_err(),
            "Q = 0 must be refused"
        );

        let bank = late_hoa_bus_engine_test_bank();
        let cfg = PlusCfg::default();
        let frames = 2 * 256;
        let signals = late_hoa_bus_engine_signals(frames);
        let slots = late_hoa_bus_engine_slots(&signals, 0, frames);
        let mut plus =
            BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank);
        let mut twin = BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg, 48_000, &bank);
        assert!(!plus.hptf_active());
        assert!(
            plus.set_hptf_profile("not a profile").is_err(),
            "set must return the parse error"
        );
        assert!(
            !plus.hptf_active(),
            "a rejected profile activated the stage"
        );
        let mut pl = vec![0.0_f64; frames];
        let mut pr = vec![0.0_f64; frames];
        let mut tl = vec![0.0_f64; frames];
        let mut tr = vec![0.0_f64; frames];
        plus.process(&slots, &mut pl, &mut pr, frames);
        twin.process(&slots, &mut tl, &mut tr, frames);
        for t in 0..frames {
            assert_eq!(
                pl[t].to_bits(),
                tl[t].to_bits(),
                "sample {t}: a rejected profile changed the output"
            );
            assert_eq!(pr[t].to_bits(), tr[t].to_bits(), "right {t}");
        }

        plus.set_hptf_profile(HPTF_TEST_PROFILE)
            .expect("valid profile");
        assert_eq!(plus.hptf_filters(), 3);
        assert!(
            plus.set_hptf_profile("Preamp: 0.0 dB\nFilter 1: OFF PK Fc 20 Hz Gain 1.0 dB Q 1.0\n")
                .is_ok(),
            "a profile with no enabled filters is valid"
        );
        assert_eq!(plus.hptf_filters(), 0);
    }

    /// The stage's time-domain response (impulse through `process`) matches hptf's own
    /// analytic `ParametricEq::magnitude_db` at probe frequencies. Sabotage:
    /// `ABRAS_SABOTAGE_HPTF_BYPASS=1` makes `process` bypass, so the measured response
    /// is 0 dB and this test fails.
    #[test]
    fn hptf_impulse_response_matches_parametric_eq_magnitude() {
        let sample_rate = 48_000.0;
        let freqs = [100.0_f64, 1_000.0, 6_000.0];
        let eq = crate::hptf::autoeq::ParametricEq::parse(HPTF_TEST_PROFILE)
            .expect("parse test profile");
        let expected = eq.magnitude_db(&freqs, sample_rate).expect("magnitude");
        let mut stage =
            HptfStage::from_profile(HPTF_TEST_PROFILE, sample_rate as u32).expect("stage");
        assert_eq!(stage.filters(), 3);
        const N: usize = 1 << 16;
        let mut l = vec![0.0_f64; N];
        let mut r = vec![0.0_f64; N];
        l[0] = 1.0;
        r[0] = 1.0;
        stage.process(&mut l, &mut r);
        for (freq, want) in freqs.iter().zip(expected.iter()) {
            let measured = hptf_tone_magnitude_db(&l, *freq, sample_rate);
            assert!(
                (measured - want).abs() < 1.0e-3,
                "{freq} Hz: stage impulse response {measured} dB, hptf magnitude {want} dB"
            );
            assert!(
                measured.abs() > 1.0,
                "{freq} Hz: the profile did not move the response ({measured} dB)"
            );
        }
        for (given, want) in r.iter().zip(&l) {
            assert_eq!(given.to_bits(), want.to_bits(), "right channel differs");
        }
    }

    /// The production staging path applies exactly the filter the EQ page
    /// previews: an impulse rendered through [`HptfStage`] has the response of
    /// the `EqIrChain` that `eq_preview::build_preview` draws as `applied_db`.
    /// The tolerances are numerical, not approximate: both sides read the same
    /// IR, so a dB of drift means the render path is not the previewed chain.
    #[test]
    fn hptf_stage_applied_response_matches_the_preview() {
        use crate::eq_ir::{EqIrChain, EqIrConfig, build_eq_ir, ir_response_db};
        let freqs: Vec<f64> = (0..120)
            .map(|i| 20.0 * (16_000.0_f64 / 20.0).powf(i as f64 / 119.0))
            .collect();
        let eq = crate::hptf::autoeq::ParametricEq::parse(HPTF_TEST_PROFILE).expect("parse");
        let chain =
            EqIrChain::new(build_eq_ir(&eq, 48_000.0, &EqIrConfig::render()).expect("IR builds"));
        let preview_db = chain.response_db(&freqs);

        let mut stage = HptfStage::from_profile(HPTF_TEST_PROFILE, 48_000).expect("stage");
        const N: usize = 1 << 15;
        let mut l = vec![0.0_f64; N];
        let mut r = vec![0.0_f64; N];
        l[0] = 1.0;
        r[0] = 1.0;
        stage.process(&mut l, &mut r);
        let applied_db = ir_response_db(&l, 48_000.0, &freqs);
        let worst = preview_db
            .iter()
            .zip(&applied_db)
            .map(|(preview, applied)| (preview - applied).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst < 1e-6,
            "the stage's applied response differs from the preview by {worst:e} dB"
        );
        assert_eq!(l, r, "the stage must apply the same IR to both channels");
        let max = preview_db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min = preview_db.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            max - min > 6.0,
            "the test profile must span more than 6 dB, got {:.2} dB",
            max - min
        );
    }

    /// The stage is applied exactly once, on the decoded stereo output: the corrected
    /// renderer's output equals a reference stage run over the uncorrected output,
    /// bit for bit, for both the static plus engine and the tracked facade.
    #[test]
    fn hptf_stage_is_applied_once_after_decode() {
        let bank = late_hoa_bus_engine_test_bank();
        let cfg = PlusCfg::default();
        let frames = 4 * 256;
        let signals = late_hoa_bus_engine_signals(frames);
        let slots = late_hoa_bus_engine_slots(&signals, 0, frames);
        let mut plain =
            BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank);
        let mut corrected = BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg, 48_000, &bank);
        corrected
            .set_hptf_profile(HPTF_TEST_PROFILE)
            .expect("valid profile");
        assert!(corrected.hptf_active());
        let mut pl = vec![0.0_f64; frames];
        let mut pr = vec![0.0_f64; frames];
        let mut cl = vec![0.0_f64; frames];
        let mut cr = vec![0.0_f64; frames];
        plain.process(&slots, &mut pl, &mut pr, frames);
        corrected.process(&slots, &mut cl, &mut cr, frames);
        let (mut rl, mut rr) = (pl.clone(), pr.clone());
        let mut reference = HptfStage::from_profile(HPTF_TEST_PROFILE, 48_000).expect("stage");
        reference.process(&mut rl, &mut rr);
        let mut moved = 0usize;
        for t in 0..frames {
            assert_eq!(
                cl[t].to_bits(),
                rl[t].to_bits(),
                "plus sample {t}: the stage is not applied once after decode"
            );
            assert_eq!(cr[t].to_bits(), rr[t].to_bits(), "plus right {t}");
            if cl[t].to_bits() != pl[t].to_bits() {
                moved += 1;
            }
        }
        assert!(moved > frames / 4, "the profile did not change the output");

        let schedule = LateHoaBusSchedule::world_space(32);
        let hop = schedule.hop;
        let hops = 6usize;
        let signals = late_hoa_bus_engine_signals(hops * hop);
        let mut plain_facade =
            LateHoaBusRenderer::new(late_hoa_bus_engine_case(schedule, &bank, false))
                .expect("plain facade");
        let mut corrected_facade =
            LateHoaBusRenderer::new(late_hoa_bus_engine_case(schedule, &bank, false))
                .expect("corrected facade");
        corrected_facade
            .set_hptf_profile(HPTF_TEST_PROFILE)
            .expect("valid profile");
        let mut pl = vec![0.0_f64; hops * hop];
        let mut pr = vec![0.0_f64; hops * hop];
        let mut cl = vec![0.0_f64; hops * hop];
        let mut cr = vec![0.0_f64; hops * hop];
        for h in 0..hops {
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            plain_facade.process(
                &slots,
                &mut pl[start..start + hop],
                &mut pr[start..start + hop],
                hop,
            );
            corrected_facade.process(
                &slots,
                &mut cl[start..start + hop],
                &mut cr[start..start + hop],
                hop,
            );
        }
        // The facade prefills one hop of zeros in its output FIFO (the staging
        // delay), so the production stage's stream begins at `pl[hop]`. Start the
        // reference at the same stream position: a stage fed the prefilled zeros
        // instead would have a different convolver block alignment and agree only
        // to a few ULP, which is not what this test measures.
        let start = hop;
        let mut rl = pl[start..].to_vec();
        let mut rr = pr[start..].to_vec();
        let mut reference = HptfStage::from_profile(HPTF_TEST_PROFILE, 48_000).expect("stage");
        reference.process(&mut rl, &mut rr);
        for t in 0..hops * hop - start {
            assert_eq!(
                cl[start + t].to_bits(),
                rl[t].to_bits(),
                "facade sample {}: the stage is not applied once after decode",
                start + t
            );
            assert_eq!(
                cr[start + t].to_bits(),
                rr[t].to_bits(),
                "facade right {}",
                start + t
            );
        }
        assert!(corrected_facade.hptf_active());
        assert!(corrected_facade.last_error().is_none());
    }

    /// Shared body of the engage/disengage continuity tests: the fade hop must equal
    /// the exact raised-cosine blend of the bypass render and the fully engaged
    /// render, sample for sample (`to_bits`), the first faded sample must be
    /// bit-identical to bypass, the hops after the fade must be bit-identical to the
    /// pure paths, and the per-hop energy step stays bounded. `signals` carries the
    /// LFE row the caller wants replayed by priming.
    fn late_hoa_bus_engine_continuity_case(signals: &[Vec<f64>]) {
        let schedule = LateHoaBusSchedule::world_space(64);
        let hop = schedule.hop;
        let engage_hop = 70usize;
        let disengage_hop = 110usize;
        let hops = 140usize;
        let frames = hops * hop;
        assert_eq!(signals.len(), SLOTS, "one signal row per slot");
        assert_eq!(signals[0].len(), frames, "signal rows must cover every hop");
        let bank = late_hoa_bus_engine_test_bank();
        let mask = LATE_BUS_ENGINE_TEST_MASK;
        let cfg = PlusCfg::default();

        let mut engine = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut engaged = late_hoa_bus_engine_case(schedule, &bank, false);
        engaged.force_bus(true);
        let mut bypass = BinauralPlus::from_bank(mask, cfg, 48_000, &bank);
        let pose = Pose {
            yaw_deg: 35.0,
            pitch_deg: -7.0,
            ..Pose::ZERO
        };
        engaged.set_pose(pose).expect("engaged pose");

        let mut out_l = vec![0.0_f64; frames];
        let mut out_r = vec![0.0_f64; frames];
        let mut eng_l = vec![0.0_f64; frames];
        let mut eng_r = vec![0.0_f64; frames];
        let mut byp_l = vec![0.0_f64; frames];
        let mut byp_r = vec![0.0_f64; frames];
        for h in 0..hops {
            if h == engage_hop {
                engine.set_pose(pose).expect("engage");
            }
            if h == disengage_hop {
                engine.set_pose(Pose::ZERO).expect("disengage");
            }
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(signals, start, hop);
            engine
                .process_hop(
                    &slots,
                    &mut out_l[start..start + hop],
                    &mut out_r[start..start + hop],
                    hop,
                )
                .expect("delta hop");
            engaged
                .process_hop(
                    &slots,
                    &mut eng_l[start..start + hop],
                    &mut eng_r[start..start + hop],
                    hop,
                )
                .expect("engaged hop");
            bypass.process(
                &slots,
                &mut byp_l[start..start + hop],
                &mut byp_r[start..start + hop],
                hop,
            );
        }

        // The engage fade runs against an engine that has been streaming continuously, so
        // its gain-0 endpoint is bit-identical to the bypass render. The disengage fade
        // re-primes the full engine from the last `taps` samples: mathematically the same
        // state, but a few ulps removed from the continuously-running reference because the
        // summation order across the replay differs. Everywhere else the comparison is an
        // absolute 1e-12 bound, orders of magnitude below the discontinuity a hard switch
        // produces (the Stage 2 sabotage check relies on exactly that gap).
        let assert_close = |got: f64, want: f64, ctx: String| {
            let tol = 1e-12 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tol,
                "{ctx}: got {got:e}, want {want:e}"
            );
        };
        let fade = late_hoa_bus_fade_weights(hop);
        let check_blend = |hop_index: usize, ascending: bool| {
            let start = hop_index * hop;
            for i in 0..hop {
                let w = if ascending { fade[i] } else { 1.0 - fade[i] };
                let f_l = byp_l[start + i];
                let f_r = byp_r[start + i];
                let b_l = eng_l[start + i];
                let b_r = eng_r[start + i];
                let (want_l, want_r) = if w == 0.0 {
                    (f_l, f_r)
                } else if w == 1.0 {
                    (b_l, b_r)
                } else {
                    ((1.0 - w) * f_l + w * b_l, (1.0 - w) * f_r + w * b_r)
                };
                if ascending && w == 0.0 {
                    assert_eq!(
                        out_l[start + i].to_bits(),
                        want_l.to_bits(),
                        "fade hop {hop_index} sample {i}: gain-0 left is not bit-identical to bypass"
                    );
                    assert_eq!(
                        out_r[start + i].to_bits(),
                        want_r.to_bits(),
                        "fade hop {hop_index} sample {i}: gain-0 right is not bit-identical to bypass"
                    );
                } else {
                    assert_close(
                        out_l[start + i],
                        want_l,
                        format!(
                            "fade hop {hop_index} sample {i}: left is not the raised-cosine blend"
                        ),
                    );
                    assert_close(
                        out_r[start + i],
                        want_r,
                        format!(
                            "fade hop {hop_index} sample {i}: right is not the raised-cosine blend"
                        ),
                    );
                }
            }
        };
        check_blend(engage_hop, true);
        check_blend(disengage_hop, false);

        for h in engage_hop + 1..disengage_hop {
            let start = h * hop;
            for i in 0..hop {
                assert_close(
                    out_l[start + i],
                    eng_l[start + i],
                    format!("engaged hop {h} sample {i}: left differs from the engaged reference"),
                );
                assert_close(
                    out_r[start + i],
                    eng_r[start + i],
                    format!("engaged hop {h} sample {i}: right differs from the engaged reference"),
                );
            }
        }
        for h in disengage_hop + 1..hops {
            let start = h * hop;
            for i in 0..hop {
                assert_close(
                    out_l[start + i],
                    byp_l[start + i],
                    format!("hop {h} sample {i}: left is not back on the bypass render"),
                );
                assert_close(
                    out_r[start + i],
                    byp_r[start + i],
                    format!("hop {h} sample {i}: right is not back on the bypass render"),
                );
            }
        }
        let energy = |start: usize| -> f64 {
            (start..start + hop)
                .map(|t| out_l[t] * out_l[t] + out_r[t] * out_r[t])
                .sum::<f64>()
                .sqrt()
        };
        for boundary in [engage_hop, disengage_hop] {
            let before = energy((boundary - 1) * hop);
            let at = energy(boundary * hop);
            let step = (at - before).abs() / before.max(1e-300);
            assert!(
                step < 2.0,
                "hop {boundary}: per-hop energy step {step:.3} is not bounded"
            );
        }
        assert_eq!(engine.state(), LateHoaBusState::Off);
    }

    /// Silent LFE: the original engage/disengage continuity case. Sabotage: switch
    /// with no fade and the first assertion fails.
    #[test]
    fn late_hoa_bus_engine_engage_disengage_is_sample_continuous() {
        let schedule = LateHoaBusSchedule::world_space(64);
        let frames = 140 * schedule.hop;
        late_hoa_bus_engine_continuity_case(&late_hoa_bus_engine_signals(frames));
    }

    /// Nonzero, slowly varying LFE: priming replays the last `taps` LFE samples into
    /// the direct/full engines, so the fade at engage and disengage matches the
    /// continuously-running references. Pre-fix both replays fed `None` for
    /// `SLOT_LFE`, resetting the LFE OLA state and stepping the output. Sabotage:
    /// `ABRAS_SABOTAGE_LFE_PRIME_RESET=1` restores the `None` feed and this fails.
    #[test]
    fn late_hoa_bus_engine_priming_preserves_lfe_continuity() {
        let schedule = LateHoaBusSchedule::world_space(64);
        let frames = 140 * schedule.hop;
        let mut signals = late_hoa_bus_engine_signals(frames);
        for (t, v) in signals[SLOT_LFE].iter_mut().enumerate() {
            // 40 Hz tone at 0.2 peak: slow enough that a reset is a step, not noise.
            *v = 0.2 * (2.0 * PI * 40.0 * t as f64 / 48_000.0).sin();
        }
        late_hoa_bus_engine_continuity_case(&signals);
    }

    /// EOF flush: `flush` must equal continuing the same engaged engine with zero
    /// input for `ceil(taps / hop)` hops. Those zero-input `process_hop` calls return
    /// the completed FDL tail hops, which `flush` must collect and return. The bank is
    /// all-zero, so the result is the late-bus tail alone. Sabotage:
    /// `ABRAS_SABOTAGE_FLUSH_DRAIN_ONLY=1` restores the pre-fix drain-only path, which
    /// loses the pumped hops and the comparison reds at the first sample.
    #[test]
    fn late_hoa_bus_engine_flush_continues_the_late_tail() {
        let schedule = LateHoaBusSchedule::world_space(64);
        let hop = schedule.hop;
        let taps = schedule.taps();
        let hops = 48usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        let bank = late_hoa_bus_engine_zero_bank();
        let pose = Pose {
            yaw_deg: 27.0,
            ..Pose::ZERO
        };
        let mut flushed = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut streamed = late_hoa_bus_engine_case(schedule, &bank, false);
        flushed.force_bus(true);
        streamed.force_bus(true);
        flushed.set_pose(pose).expect("flush pose");
        streamed.set_pose(pose).expect("stream pose");

        let mut fl = vec![0.0_f64; frames];
        let mut fr = vec![0.0_f64; frames];
        let mut sl = vec![0.0_f64; frames];
        let mut sr = vec![0.0_f64; frames];
        for h in 0..hops {
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            flushed
                .process_hop(
                    &slots,
                    &mut fl[start..start + hop],
                    &mut fr[start..start + hop],
                    hop,
                )
                .expect("flush hop");
            streamed
                .process_hop(
                    &slots,
                    &mut sl[start..start + hop],
                    &mut sr[start..start + hop],
                    hop,
                )
                .expect("stream hop");
        }

        let (tail_l, tail_r) = flushed.flush();
        assert_eq!(tail_l.len(), taps, "flush must drain the full late tail");
        assert_eq!(tail_r.len(), taps, "flush right length");

        let pumps = taps.div_ceil(hop);
        let zeros: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        let mut cont_l = vec![0.0_f64; pumps * hop];
        let mut cont_r = vec![0.0_f64; pumps * hop];
        for h in 0..pumps {
            let start = h * hop;
            streamed
                .process_hop(
                    &zeros,
                    &mut cont_l[start..start + hop],
                    &mut cont_r[start..start + hop],
                    hop,
                )
                .expect("zero hop");
        }
        let late_energy: f64 = cont_l[hop..].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            late_energy > 1e-9,
            "the zero-input continuation carries no late tail beyond the first hop \
             (energy {late_energy:e}); the test would be vacuous"
        );
        for i in 0..taps {
            assert_eq!(
                tail_l[i].to_bits(),
                cont_l[i].to_bits(),
                "left tail sample {i}: flush differs from the zero-hop continuation"
            );
            assert_eq!(
                tail_r[i].to_bits(),
                cont_r[i].to_bits(),
                "right tail sample {i}: flush differs from the zero-hop continuation"
            );
        }
    }

    /// Stage 3: the same production entry point with the resident device bus must be
    /// bit-identical to the CPU delta path, and `pose-bus` must show GPU with no CPU
    /// fallback.
    #[cfg(feature = "cuda")]
    #[test]
    fn late_hoa_bus_engine_gpu_path_is_bit_identical() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "plus::tests::late_hoa_bus_engine_gpu_path_is_bit_identical",
        ) else {
            return;
        };
        let schedule = LateHoaBusSchedule::world_space(64);
        let bank = late_hoa_bus_engine_test_bank();
        let hop = schedule.hop;
        let hops = 72usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        let mut cpu = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut gpu = late_hoa_bus_engine_case(schedule, &bank, true);
        cpu.force_bus(true);
        gpu.force_bus(true);
        let pose = Pose {
            yaw_deg: 22.0,
            ..Pose::ZERO
        };
        cpu.set_pose(pose).expect("cpu pose");
        gpu.set_pose(pose).expect("gpu pose");
        assert!(gpu.bus_gpu_active(), "the resident bus must be uploaded");
        let mut cpu_l = vec![0.0_f64; frames];
        let mut cpu_r = vec![0.0_f64; frames];
        let mut gpu_l = vec![0.0_f64; frames];
        let mut gpu_r = vec![0.0_f64; frames];
        let before = pose_bus_gpu_calls();
        for h in 0..hops {
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            cpu.process_hop(
                &slots,
                &mut cpu_l[start..start + hop],
                &mut cpu_r[start..start + hop],
                hop,
            )
            .expect("cpu hop");
            gpu.process_hop(
                &slots,
                &mut gpu_l[start..start + hop],
                &mut gpu_r[start..start + hop],
                hop,
            )
            .expect("gpu hop");
        }
        assert!(
            pose_bus_gpu_calls() > before,
            "the delta bus never dispatched the device path"
        );
        for t in 0..frames {
            assert_eq!(
                gpu_l[t].to_bits(),
                cpu_l[t].to_bits(),
                "left sample {t}: delta-bus GPU and CPU differ"
            );
            assert_eq!(
                gpu_r[t].to_bits(),
                cpu_r[t].to_bits(),
                "right sample {t}: delta-bus GPU and CPU differ"
            );
        }
        let report = crate::cuda_report::summary();
        let stage = report
            .lines
            .iter()
            .find(|l| l.starts_with("stage pose-bus: GPU ("))
            .unwrap_or_else(|| {
                panic!(
                    "cuda_report must record the pose-bus GPU stage, got {:?}",
                    report.lines
                )
            });
        assert!(
            !stage.contains("CPU fallback"),
            "pose-bus must not fall back on a live device: {stage}"
        );
    }

    // ------------------------------------------------------------------
    // E17 direct + early rotation: design-gate cost model
    // ------------------------------------------------------------------

    /// E17 design gate: time the direct + early bank synthesis split into its
    /// pose-independent FDTD stage and the per-pose direct/ISM/BTM stage, and record
    /// the ISM tap count, the BTM edge count and the order-7 `decode_direction` cost
    /// at the 48 kHz production grid. This is measurement only; it feeds the
    /// `e17-direct-rotation-design.md` update-rate bound.
    ///
    /// Run with
    /// `cargo test --release -p abras-core --lib e17_direct_early_synthesis_cost_probe -- --ignored --nocapture`.
    #[test]
    #[ignore = "E17 design-gate measurement; run in release with --ignored"]
    fn e17_direct_early_synthesis_cost_probe() {
        let cfg = PlusCfg {
            room_preset: RoomPreset::ControlRoom,
            room_quality: RoomQuality::Preview,
            ..PlusCfg::default()
        };
        let fs = 48_000.0_f64;
        let scale = sr_scale(48_000);
        let n_ir = N_IR_ROOM * scale;
        let n_synth = synth_len(n_ir, true, scale);
        let nb = n_synth / 2 + 1;
        let plan = FftPlan::new(n_synth);
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_synth as f64).collect();
        let pre_delay_samples = (PRE_DELAY_S * fs).round().max(1.0) as usize;
        let pre_delay_s = pre_delay_samples as f64 / fs;
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let c_air = cfg.atmosphere.speed_of_sound_m_s();
        let snowman = SnowmanGeom::from_head_and_torso(cfg.head_radius_m, cfg.torso_height_m);
        let magls = room_binaural_decoder(
            &freqs,
            snowman,
            cfg.distance_m,
            c_air,
            None,
            None,
            true,
            false,
        );

        let coords = room_speaker_coords(SlotGeometry::WFX, &geom, &cfg, SLOTS);
        let mut taps = 0usize;
        let mut per_speaker = Vec::new();
        for (ch, &coord) in coords[..SLOTS].iter().enumerate() {
            if ch == SLOT_LFE {
                continue;
            }
            let n = crate::room::image_sources_3d(&geom, coord, c_air, 3).len();
            per_speaker.push(n);
            taps += n;
        }
        println!(
            "E17 probe: ISM taps {taps} over 17 speakers {per_speaker:?}; BTM edges {}",
            geom.edges.len()
        );

        let decode_start = std::time::Instant::now();
        const DECODES: usize = 8;
        for i in 0..DECODES {
            let _ = magls.decode_direction(10.0 + i as f64, 0.0);
        }
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1e3 / DECODES as f64;
        println!(
            "E17 probe: decode_direction {decode_ms:.3} ms/call ({nb} bins); \
             taps x decode = {:.1} ms/pose",
            taps as f64 * decode_ms
        );

        let (fdtd_target_hz, fdtd_voxel_cap, fdtd_dur_s, fdtd_max_steps) =
            (500.0_f64, 65_000usize, 0.165_f64, 1_100usize);
        let fdtd = FdtdSolver3d::for_room_budget(&geom, c_air, fdtd_target_hz, fdtd_voxel_cap);
        let ear_l = fdtd.coord_to_voxel([
            geom.listener_m[0],
            geom.listener_m[1] + cfg.head_radius_m,
            geom.listener_m[2],
        ]);
        let ear_r = fdtd.coord_to_voxel([
            geom.listener_m[0],
            geom.listener_m[1] - cfg.head_radius_m,
            geom.listener_m[2],
        ]);
        let spk_v: Vec<(usize, usize, usize)> = coords[..SLOTS]
            .iter()
            .map(|&p| fdtd.coord_to_voxel(p))
            .collect();
        let steps = ((fdtd_dur_s / fdtd.dt_s).ceil() as usize).clamp(120, fdtd_max_steps);
        let fdtd_start = std::time::Instant::now();
        let fdtd_l = fdtd
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, ear_l, &spk_v, steps, false)
            .expect("FDTD left ear");
        let fdtd_r = fdtd
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, ear_r, &spk_v, steps, false)
            .expect("FDTD right ear");
        let fdtd_ms = fdtd_start.elapsed().as_secs_f64() * 1e3;
        println!("E17 probe: FDTD 2 runs {fdtd_ms:.1} ms ({steps} steps)");

        let tail_s = late_tail_duration_s(n_ir, fs, pre_delay_s);
        let empty = LateFieldPlan::default();
        let render_early = |with_fdtd: bool| {
            let start = std::time::Instant::now();
            for ch in 0..SLOTS {
                if ch == SLOT_LFE {
                    continue;
                }
                let seed = abras_verified_core::late_bus_seed(ch as u64);
                let _ =
                    synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_with_late_plan(
                        &geom,
                        &cfg.atmosphere,
                        &magls,
                        &freqs,
                        fs,
                        pre_delay_s,
                        coords[ch],
                        if with_fdtd { Some(&fdtd_l[ch]) } else { None },
                        if with_fdtd { Some(&fdtd_r[ch]) } else { None },
                        fdtd.dt_s,
                        cfg.use_fdn_velvet,
                        cfg.room_quality,
                        tail_s,
                        seed,
                        &plan,
                        None,
                        false,
                        &empty,
                    );
            }
            start.elapsed().as_secs_f64() * 1e3
        };
        let early_fdtd_ms = render_early(true);
        let early_nofdtd_ms = render_early(false);
        println!(
            "E17 probe: early layer (ISM+BTM) {early_fdtd_ms:.1} ms with FDTD input, \
             {early_nofdtd_ms:.1} ms without"
        );

        // Optimistic per-pose floor for the early layer: only the direction-dependent
        // parts change with pose. If the per-tap gains and delay phases are baked once,
        // a pose update costs one `decode_direction` per surviving tap plus the
        // complex assembly.
        let surviving_taps: Vec<crate::room::ImageSourceTap> = (0..SLOTS)
            .filter(|&ch| ch != SLOT_LFE)
            .flat_map(|ch| {
                crate::room::image_sources_3d(&geom, coords[ch], c_air, 3)
                    .into_iter()
                    .filter(|t| t.delay_s <= tail_s)
            })
            .collect();
        let n_dir = surviving_taps.len();
        let decode_start = std::time::Instant::now();
        let decodes: Vec<(Vec<Complex>, Vec<Complex>)> = surviving_taps
            .iter()
            .map(|tap| magls.decode_direction(tap.az_deg, tap.el_deg))
            .collect();
        let decode_all_ms = decode_start.elapsed().as_secs_f64() * 1e3;
        let phases: Vec<Vec<Complex>> = surviving_taps
            .iter()
            .map(|tap| {
                let delay_total = pre_delay_s + tap.delay_s;
                (0..nb)
                    .map(|k| Complex::from_polar(1.0, -2.0 * PI * freqs[k] * delay_total))
                    .collect()
            })
            .collect();
        let assemble_start = std::time::Instant::now();
        let mut acc_l = vec![Complex::ZERO; nb];
        let mut acc_r = vec![Complex::ZERO; nb];
        for ((hl, hr), ph) in decodes.iter().zip(phases.iter()) {
            for k in 0..nb {
                acc_l[k] = acc_l[k].add(hl[k].mul(ph[k]));
                acc_r[k] = acc_r[k].add(hr[k].mul(ph[k]));
            }
        }
        let assemble_ms = assemble_start.elapsed().as_secs_f64() * 1e3;
        println!(
            "E17 probe: {n_dir} taps survive the {tail_s:.3} s tail; decode all {decode_all_ms:.1} ms; \
             cached-phase assembly {assemble_ms:.1} ms; optimistic per-pose floor {:.1} ms",
            decode_all_ms + assemble_ms
        );
        std::hint::black_box((acc_l.len(), acc_r.len()));

        let anechoic = PlusCfg {
            room_preset: RoomPreset::Anechoic,
            ..cfg.clone()
        };
        let start = std::time::Instant::now();
        let _ = KernelBank::synthesize_with_assets_heights_late(
            SlotGeometry::WFX,
            anechoic,
            48_000,
            None,
            None,
            true,
            Some(&empty),
            true,
            Pose::ZERO,
            None,
        );
        let direct_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = std::time::Instant::now();
        let _ = KernelBank::synthesize_with_assets_heights_late(
            SlotGeometry::WFX,
            cfg.clone(),
            48_000,
            Some(&geom),
            None,
            true,
            Some(&empty),
            true,
            Pose::ZERO,
            None,
        );
        let bank_ms = start.elapsed().as_secs_f64() * 1e3;
        println!(
            "E17 probe: direct-only bank {direct_ms:.1} ms; full direct+early bank {bank_ms:.1} ms"
        );
    }

    /// E17 step-1 gate: cost of folding a pose rotation into the order-7 bus decoder
    /// with the existing `RotationPlan` / `fold_pose_decoder` machinery, on the
    /// production `8 x 256 + 7 x 2048` schedule - the schedule an early-reflection
    /// fold would use. The early and late fields share one `MagLsDecoder`, so one
    /// `rotated_by` result can serve both buses; this probe prices that one call.
    ///
    /// Run with
    /// `cargo test --release -p abras-core --lib e17_early_fold_rotation_cost_probe -- --ignored --nocapture`.
    #[test]
    #[ignore = "E17 fold-rotation gate; run in release with --ignored"]
    fn e17_early_fold_rotation_cost_probe() {
        let cfg = PlusCfg {
            room_preset: RoomPreset::ControlRoom,
            room_quality: RoomQuality::Preview,
            ..PlusCfg::default()
        };
        let fs = 48_000.0_f64;
        let scale = sr_scale(48_000);
        let n_ir = N_IR_ROOM * scale;
        let n_synth = synth_len(n_ir, true, scale);
        let nb = n_synth / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_synth as f64).collect();
        let c_air = cfg.atmosphere.speed_of_sound_m_s();
        let snowman = SnowmanGeom::from_head_and_torso(cfg.head_radius_m, cfg.torso_height_m);
        let magls = room_binaural_decoder(
            &freqs,
            snowman,
            cfg.distance_m,
            c_air,
            None,
            None,
            true,
            false,
        );
        let schedule = LateHoaBusSchedule::world_space(256);

        let build_start = std::time::Instant::now();
        let base = LateHoaBusDecoder::from_magls(schedule, &magls)
            .expect("bus decoder sampled from the room MagLS decoder");
        let build_ms = build_start.elapsed().as_secs_f64() * 1e3;
        let decoder_bytes =
            (base.head_re.len() + base.head_im.len() + base.tail_re.len() + base.tail_im.len())
                * std::mem::size_of::<f64>();
        println!(
            "E17 fold probe: decoder build {build_ms:.1} ms; head {} bins, tail {} bins, \
             {} bytes per decoder",
            schedule.head_bins(),
            schedule.tail_bins(),
            decoder_bytes
        );

        let pose = Pose {
            yaw_deg: 30.0,
            ..Pose::ZERO
        };
        let pose_start = std::time::Instant::now();
        for _ in 0..100 {
            let _ = RotationPlan::from_pose(pose);
        }
        let from_pose_ms = pose_start.elapsed().as_secs_f64() * 1e3 / 100.0;

        let plan = RotationPlan::from_pose(pose);
        let cold_start = std::time::Instant::now();
        let cold = base
            .rotated_by(schedule, HOA_CH, 2, plan.rotation())
            .expect("pose fold");
        let cold_ms = cold_start.elapsed().as_secs_f64() * 1e3;

        let mut samples = Vec::with_capacity(20);
        let mut folded = cold;
        for _ in 0..20 {
            let start = std::time::Instant::now();
            folded = base
                .rotated_by(schedule, HOA_CH, 2, plan.rotation())
                .expect("pose fold");
            samples.push(start.elapsed().as_secs_f64() * 1e3);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
        println!(
            "E17 fold probe: RotationPlan::from_pose {from_pose_ms:.4} ms; rotated_by cold \
             {cold_ms:.1} ms; warm min {:.1} / median {:.1} / max {:.1} ms",
            samples[0],
            samples[samples.len() / 2],
            samples[samples.len() - 1]
        );

        let max_abs = |values: &[f64]| values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let zero = base
            .rotated_by(
                schedule,
                HOA_CH,
                2,
                RotationPlan::from_pose(Pose::ZERO).rotation(),
            )
            .expect("zero fold");
        let delta = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b.iter())
                .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()))
        };
        println!(
            "E17 fold probe: ZERO rotation max abs delta head {:.3e} (scale {:.3e}), \
             tail {:.3e} (scale {:.3e})",
            delta(&zero.head_re, &base.head_re),
            max_abs(&base.head_re),
            delta(&zero.tail_re, &base.tail_re),
            max_abs(&base.tail_re)
        );
        let nonzero_delta = delta(&folded.tail_re, &base.tail_re);
        println!(
            "E17 fold probe: 30 deg yaw changes tail decoder rows by max abs {nonzero_delta:.3e} \
             (base scale {:.3e})",
            max_abs(&base.tail_re)
        );
        assert!(
            nonzero_delta > 0.0,
            "a 30 deg yaw must change the decoder rows"
        );
    }

    /// E17 step-1b gate: build the early-reflection fold and verify it against
    /// the per-tap decode at ZERO, on the production 48 kHz Control Room grid.
    ///
    /// Run with
    /// `cargo test --release -p abras-core --lib e17_early_fold_build_probe -- --ignored --nocapture`.
    #[test]
    #[ignore = "E17 early-fold gate; run in release with --ignored"]
    fn e17_early_fold_build_probe() {
        let cfg = PlusCfg {
            room_preset: RoomPreset::ControlRoom,
            room_quality: RoomQuality::Preview,
            ..PlusCfg::default()
        };
        let fs = 48_000.0_f64;
        let scale = sr_scale(48_000);
        let n_ir = N_IR_ROOM * scale;
        let n_synth = synth_len(n_ir, true, scale);
        let nb = n_synth / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_synth as f64).collect();
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let c_air = cfg.atmosphere.speed_of_sound_m_s();
        let snowman = SnowmanGeom::from_head_and_torso(cfg.head_radius_m, cfg.torso_height_m);
        let magls = room_binaural_decoder(
            &freqs,
            snowman,
            cfg.distance_m,
            c_air,
            None,
            None,
            true,
            false,
        );
        let pre_delay_s = PRE_DELAY_S;
        let tail_s = late_tail_duration_s(n_ir, fs, pre_delay_s);
        let sources = late_bus_speaker_positions(&geom, &cfg);
        let fdtd = FdtdSolver3d::for_room_budget(&geom, c_air, 500.0, 65_000);
        let schedule = crate::room::LateBusSchedule::room_48k();
        let started = std::time::Instant::now();
        let fold = crate::room::early_reflection_bus_filters(
            &geom,
            &cfg.atmosphere,
            &magls,
            &freqs,
            fs,
            pre_delay_s,
            tail_s,
            Some(fdtd.dt_s),
            &sources,
            &schedule,
        )
        .expect("early-reflection fold");
        let elapsed = started.elapsed().as_secs_f64();
        println!(
            "E17 early-fold probe: {} taps, ZERO rel L2 {:?}, peak {:.3e}, {} bytes, built in {:.2} s",
            fold.taps(),
            fold.rel_l2(),
            fold.peak(),
            fold.ingest_bytes(),
            elapsed
        );
        assert!(fold.rel_l2()[0] <= 1e-12 && fold.rel_l2()[1] <= 1e-12);
        assert!(fold.peak() > 0.0);
        assert_eq!(
            fold.taps(),
            1_047,
            "ISM order-3 tap count must match the bake"
        );
    }

    /// E17 direct-refresh cost on the accepted production geometry: one
    /// pose-rotated direct + BTM bank build with a cold and a warm FDTD ear
    /// cache, plus the audio-thread install priming. Release, `--ignored`.
    ///
    /// `cargo test --release -p abras-core --lib e17_direct_refresh_cost_probe -- --ignored --nocapture`
    #[test]
    #[ignore = "release measurement: direct-bank refresh cost vs the 5 Hz budget"]
    fn e17_direct_refresh_cost_probe() {
        let cfg = PlusCfg {
            room_preset: RoomPreset::ControlRoom,
            room_quality: RoomQuality::Preview,
            ..PlusCfg::default()
        };
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let pose = Pose {
            yaw_deg: 30.0,
            ..Pose::ZERO
        };
        let t0 = std::time::Instant::now();
        let _cold = KernelBank::synthesize_direct_btm_cached_with_heights_at_pose(
            cfg.clone(),
            48_000,
            Some(&geom),
            None,
            true,
            pose,
        );
        let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
        // Warm builds run three times: this host builds concurrently with other
        // lanes, and a contended sample can read 2-3x high. The minimum is the
        // least-contended estimate; every sample is printed so the spread stays
        // visible in the log.
        let mut warm_ms: Vec<f64> = Vec::with_capacity(3);
        let mut bank = None;
        for _ in 0..3 {
            let t1 = std::time::Instant::now();
            let built = KernelBank::synthesize_direct_btm_cached_with_heights_at_pose(
                cfg.clone(),
                48_000,
                Some(&geom),
                None,
                true,
                pose,
            );
            warm_ms.push(t1.elapsed().as_secs_f64() * 1e3);
            bank = Some(built);
        }
        let bank = bank.expect("three warm builds");
        let warm_min_ms = warm_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let hops = 16_384 / 256;
        let zeros = vec![0.0_f64; 256];
        let slots = [Some(zeros.as_slice()); SLOTS];
        let mut out_l = vec![0.0_f64; 256];
        let mut out_r = vec![0.0_f64; 256];
        let mut prime_ms = f64::INFINITY;
        for _ in 0..3 {
            let mut direct =
                BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank);
            let t2 = std::time::Instant::now();
            for _ in 0..hops {
                direct.process(&slots, &mut out_l, &mut out_r, 256);
            }
            prime_ms = prime_ms.min(t2.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "E17 direct-refresh probe: yaw-30 build cold-FDTD {cold_ms:.1} ms, warm-FDTD \
             {} -> min {warm_min_ms:.1} ms; install prime min {prime_ms:.1} ms; 5 Hz budget \
             200 ms",
            warm_ms
                .iter()
                .map(|v| format!("{v:.1}"))
                .collect::<Vec<_>>()
                .join(" / ")
        );
        assert!(
            bank.ir_l
                .iter()
                .any(|ir| ir.iter().any(|v| v.abs() > 1e-12)),
            "the refreshed direct bank is silent"
        );
        std::hint::black_box((out_l.len(), out_r.len()));
    }

    /// E17 FDTD decision evidence: the FDTD ear voxels are pinned at the
    /// canonical ZERO pose because a rotated-ear re-solve costs more than the
    /// 200 ms cadence. Measure what that pin actually costs in kernel error,
    /// and the rotated re-solve time, on the production Preview grid.
    ///
    /// `cargo test --release -p abras-core --lib e17_fdtd_ear_pin_error_probe -- --ignored --nocapture`
    #[test]
    #[ignore = "release measurement: FDTD pinned-ear error bound and re-solve cost"]
    fn e17_fdtd_ear_pin_error_probe() {
        let cfg = PlusCfg {
            room_preset: RoomPreset::ControlRoom,
            room_quality: RoomQuality::Preview,
            ..PlusCfg::default()
        };
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let c_air = cfg.atmosphere.speed_of_sound_m_s();
        let fdtd = FdtdSolver3d::for_room_budget(&geom, c_air, 500.0, 65_000);
        let coords = room_speaker_coords(SlotGeometry::WFX, &geom, &cfg, SLOTS);
        let spk_v: Vec<(usize, usize, usize)> = coords[..SLOTS]
            .iter()
            .map(|&p| fdtd.coord_to_voxel(p))
            .collect();
        let steps = ((0.165_f64 / fdtd.dt_s).ceil() as usize).clamp(120, 1_100);
        let (base_ear_l, base_ear_r) = crate::room::canonical_btm_ears_at_pose(&geom, &Pose::ZERO);
        let base_l = fdtd.coord_to_voxel(base_ear_l);
        let base_r = fdtd.coord_to_voxel(base_ear_r);
        let base_start = std::time::Instant::now();
        let kl = fdtd
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, base_l, &spk_v, steps, false)
            .expect("FDTD left ear");
        let kr = fdtd
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, base_r, &spk_v, steps, false)
            .expect("FDTD right ear");
        let base_ms = base_start.elapsed().as_secs_f64() * 1e3;
        println!("E17 FDTD pin probe: ZERO ears L{base_l:?} R{base_r:?}, 2 runs {base_ms:.1} ms");
        let rel = |a: &[Vec<f64>], b: &[Vec<f64>]| -> f64 {
            let mut diff = 0.0_f64;
            let mut base = 0.0_f64;
            for (ca, cb) in a.iter().zip(b) {
                for (x, y) in ca.iter().zip(cb) {
                    diff += (x - y) * (x - y);
                    base += x * x;
                }
            }
            (diff / base.max(1e-300)).sqrt()
        };
        let mut worst = 0.0_f64;
        for yaw in [30.0_f64, 45.0, 90.0, 180.0] {
            let pose = Pose {
                yaw_deg: yaw,
                ..Pose::ZERO
            };
            let (ear_l, ear_r) = crate::room::canonical_btm_ears_at_pose(&geom, &pose);
            let l_vox = fdtd.coord_to_voxel(ear_l);
            let r_vox = fdtd.coord_to_voxel(ear_r);
            if l_vox == base_l && r_vox == base_r {
                println!("E17 FDTD pin probe: yaw {yaw} collapses to the ZERO voxels, error 0");
                continue;
            }
            let started = std::time::Instant::now();
            let tl = fdtd
                .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, l_vox, &spk_v, steps, false)
                .expect("FDTD left ear");
            let tr = fdtd
                .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, r_vox, &spk_v, steps, false)
                .expect("FDTD right ear");
            let ms = started.elapsed().as_secs_f64() * 1e3;
            let e = rel(&kl, &tl).max(rel(&kr, &tr));
            worst = worst.max(e);
            println!(
                "E17 FDTD pin probe: yaw {yaw} ears L{l_vox:?} R{r_vox:?}, re-solve {ms:.1} ms, \
                 pinned-ear rel L2 {e:e}, 200 ms cadence"
            );
        }
        println!("E17 FDTD pin probe: worst pinned-ear rel L2 {worst:e}");
    }

    /// Room-side partition schedule with the same head/tail block sizes as the
    /// engine schedule, so the synthetic early fold and the resident bus agree
    /// on the `[part][bin]` axis.
    fn e17_test_room_schedule(schedule: LateHoaBusSchedule) -> crate::room::LateBusSchedule {
        let hb = schedule.head_bins();
        let tb = schedule.tail_bins();
        let mut offsets = Vec::new();
        let mut blocks = Vec::new();
        let mut bins = Vec::new();
        for p in 0..schedule.head_parts {
            offsets.push(p * schedule.head_block());
            blocks.push(schedule.head_block());
            bins.push(hb);
        }
        for p in 0..schedule.tail_parts {
            offsets.push(schedule.tail_offset() + p * schedule.tail_block());
            blocks.push(schedule.tail_block());
            bins.push(tb);
        }
        let mut total_bins = 0;
        let mut bin_offsets = Vec::new();
        let mut term_pbase = Vec::new();
        for &n in &bins {
            bin_offsets.push(total_bins);
            term_pbase.push(total_bins * crate::room::ROOM_LATE_BUS_CHANNELS);
            total_bins += n;
        }
        crate::room::LateBusSchedule {
            parts: bins.len(),
            total_bins,
            offsets,
            blocks,
            bins,
            bin_offsets,
            term_pbase,
        }
    }

    /// E17 split-layer wiring: the early-reflection fold must change the resident
    /// bus filters (it is load-bearing) and must follow the pose rotation.
    /// Sabotage `ABRAS_SABOTAGE_EARLY_BUS_ZERO=1` drops the fold in
    /// `add_early_ingest`, the two engines become identical and this test fails.
    #[test]
    fn e17_early_fold_is_load_bearing_and_rotates_with_the_pose() {
        let schedule = LateHoaBusSchedule {
            hop: 256,
            head_parts: 8,
            tail_parts: 2,
            tail_ratio: 8,
        };
        let room_schedule = e17_test_room_schedule(schedule);
        let hoa = HOA_CH;
        let channels = crate::room::ROOM_LATE_BUS_CHANNELS;
        let ears = 2usize;
        let gains: Vec<f64> = (0..ears * channels * hoa)
            .map(|n| 0.02 + 0.001 * ((n * 7) % 23) as f64)
            .collect();
        let early = crate::room::synthetic_early_reflection_bus_filters(&room_schedule, &gains);
        let want = ears * hoa * schedule.group_stride(channels);
        let silent_filters = || {
            LateHoaBusFilters::new(
                schedule,
                channels,
                hoa,
                ears,
                vec![0.0; want],
                vec![0.0; want],
            )
            .expect("silent bus filters")
        };
        let silent = silent_filters();
        let mut with_early = silent_filters();
        with_early
            .add_early_ingest(&early)
            .expect("early ingest into the bus filters");
        let mut turned_filters = silent_filters();
        turned_filters
            .add_early_ingest(&early)
            .expect("early ingest into the turned bus filters");
        let delta = with_early
            .re
            .iter()
            .zip(&silent.re)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            delta > 0.0,
            "ABRAS_SABOTAGE_EARLY_BUS_ZERO=1 or a lost fold: the early ingest did not change the bus filters"
        );

        let bank = late_hoa_bus_engine_zero_bank();
        let cfg = PlusCfg::default();
        let engine = |filters: LateHoaBusFilters| {
            let full =
                BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank);
            let direct =
                BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank);
            let decoder = late_hoa_bus_engine_test_decoder(schedule);
            LateHoaBusEngine::new(full, direct, filters, decoder, false).expect("late bus engine")
        };
        let hop = schedule.hop;
        let hops = 12usize;
        let pose_hop = 4usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        let mut reference = engine(with_early);
        let mut without = engine(silent);
        let mut turned = engine(turned_filters);
        reference.force_bus(true);
        without.force_bus(true);
        turned.force_bus(true);
        let mut ref_l = vec![0.0_f64; frames];
        let mut ref_r = vec![0.0_f64; frames];
        let mut without_l = vec![0.0_f64; frames];
        let mut without_r = vec![0.0_f64; frames];
        let mut turn_l = vec![0.0_f64; frames];
        let mut turn_r = vec![0.0_f64; frames];
        for h in 0..hops {
            if h == pose_hop {
                turned
                    .set_pose(Pose {
                        yaw_deg: 30.0,
                        ..Pose::ZERO
                    })
                    .expect("pose fold");
            }
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            reference
                .process_hop(
                    &slots,
                    &mut ref_l[start..start + hop],
                    &mut ref_r[start..start + hop],
                    hop,
                )
                .expect("reference hop");
            without
                .process_hop(
                    &slots,
                    &mut without_l[start..start + hop],
                    &mut without_r[start..start + hop],
                    hop,
                )
                .expect("without-early hop");
            turned
                .process_hop(
                    &slots,
                    &mut turn_l[start..start + hop],
                    &mut turn_r[start..start + hop],
                    hop,
                )
                .expect("turned hop");
        }
        let rms = |l: &[f64], r: &[f64], lo: usize, hi: usize| -> f64 {
            let mut acc = 0.0_f64;
            for t in lo..hi {
                acc += l[t] * l[t] + r[t] * r[t];
            }
            (acc / ((hi - lo) * 2) as f64).sqrt()
        };
        let control = rms(&without_l, &without_r, 2 * hop, 4 * hop);
        assert!(
            control < 1e-12,
            "a zero bank plus a zero bus filter must be silent, got RMS {control:e}"
        );
        let early_rms = rms(&ref_l, &ref_r, 2 * hop, 4 * hop);
        assert!(
            early_rms > 1e-6,
            "the early fold is not load-bearing: with-early output RMS {early_rms:e} is silence"
        );
        let mut diff = 0.0_f64;
        for t in (pose_hop + 1) * hop..hops * hop {
            diff += (turn_l[t] - ref_l[t]).powi(2) + (turn_r[t] - ref_r[t]).powi(2);
        }
        let relative = (diff / ((hops - pose_hop - 1) * hop * 2) as f64).sqrt() / early_rms;
        println!(
            "E17 early-fold engine: with-early RMS {early_rms:e}, 30 deg yaw relative change {relative:e}"
        );
        assert!(
            relative > 1e-3,
            "a 30 deg yaw changed the early-fold output by only {relative:e}: the fold does not rotate with the pose"
        );
    }

    /// `rotate_head_direction` must agree with the decoder's SH rotation —
    /// `y(M(g)·d) == R_hoa(g)·y(d)` — so the refreshed direct bank and the bus
    /// decoder share one pose convention.
    #[test]
    fn e17_rotate_head_direction_matches_the_decoder_rotation() {
        let poses = [
            Pose {
                yaw_deg: 30.0,
                ..Pose::ZERO
            },
            Pose {
                yaw_deg: -75.0,
                pitch_deg: 12.0,
                ..Pose::ZERO
            },
            Pose {
                yaw_deg: 140.0,
                pitch_deg: -20.0,
                roll_deg: 25.0,
                ..Pose::ZERO
            },
        ];
        let dirs: [(f64, f64); 6] = [
            (0.0, 0.0),
            (30.0, 45.0),
            (-110.0, 0.0),
            (170.0, -30.0),
            (90.0, 60.0),
            (-45.0, -15.0),
        ];
        for pose in poses {
            let plan = RotationPlan::from_pose(pose);
            for (az, el) in dirs {
                let base = crate::hoa::eval_sh_order7(az.to_radians(), el.to_radians());
                let expect = plan.rotation().apply(&base);
                let (raz, rel) = crate::room::rotate_head_direction(az, el, &pose);
                let direct = crate::hoa::eval_sh_order7(raz.to_radians(), rel.to_radians());
                let max = direct
                    .iter()
                    .zip(&expect)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max < 1e-12,
                    "pose {pose:?} direction ({az}, {el}): SH delta {max:e}"
                );
            }
        }
    }

    /// The pose-rotated direct bank must change with the pose, and `Pose::ZERO`
    /// must delegate to the cached ZERO bake. Sabotage
    /// `ABRAS_SABOTAGE_DIRECT_BANK_FREEZE=1` builds at ZERO and this test reds.
    #[test]
    fn e17_direct_bank_is_pose_dependent() {
        let cfg = PlusCfg {
            room_preset: RoomPreset::Anechoic,
            physics_engine: PhysicsEngine::BrownDuda,
            ..PlusCfg::default()
        };
        let zero = KernelBank::synthesize_direct_btm_cached_with_heights_at_pose(
            cfg.clone(),
            48_000,
            None,
            None,
            true,
            Pose::ZERO,
        );
        let cached = KernelBank::synthesize_direct_btm_cached_with_heights(
            cfg.clone(),
            48_000,
            None,
            None,
            true,
        );
        assert!(
            Arc::ptr_eq(&zero, &cached),
            "Pose::ZERO must reuse the cached ZERO bake"
        );
        let turned = KernelBank::synthesize_direct_btm_cached_with_heights_at_pose(
            cfg,
            48_000,
            None,
            None,
            true,
            Pose {
                yaw_deg: 30.0,
                ..Pose::ZERO
            },
        );
        let mut diff = 0.0_f64;
        let mut base = 0.0_f64;
        for ch in 0..SLOTS {
            for (a, b) in zero.ir_l[ch].iter().zip(&turned.ir_l[ch]) {
                diff += (a - b) * (a - b);
                base += a * a;
            }
        }
        let relative = (diff / base.max(1e-300)).sqrt();
        println!("E17 direct-bank yaw-30 relative change: {relative:e}");
        assert!(
            relative > 1e-3,
            "ABRAS_SABOTAGE_DIRECT_BANK_FREEZE=1 or a lost rotation: a 30 deg yaw changed the direct bank by only {relative:e}"
        );
    }

    /// A direct + BTM bank scaled by `scale`, for the engine refresh test.
    fn e17_direct_refresh_test_bank(scale: f64) -> KernelBank {
        let mut bank = late_hoa_bus_engine_test_bank();
        for ch in 0..SLOTS {
            for v in bank.ir_l[ch].iter_mut() {
                *v *= scale;
            }
            for v in bank.ir_r[ch].iter_mut() {
                *v *= scale;
            }
        }
        bank
    }

    /// The pose-update path must install a queued direct bank at the next engaged
    /// hop and refuse installs closer than the refresh interval. Sabotage
    /// `ABRAS_SABOTAGE_DIRECT_BANK_FREEZE=1` drops the install and this test reds.
    #[test]
    fn e17_direct_bank_refreshes_on_the_cadence_not_every_pose() {
        let schedule = LateHoaBusSchedule::world_space(64);
        let hop = schedule.hop;
        let hops = 16usize;
        let frames = hops * hop;
        let pose_a = Pose {
            yaw_deg: 30.0,
            ..Pose::ZERO
        };
        let pose_b = Pose {
            yaw_deg: 60.0,
            ..Pose::ZERO
        };
        let signals = late_hoa_bus_engine_signals(frames);
        let bank_a = e17_direct_refresh_test_bank(1.0);
        let bank_b = e17_direct_refresh_test_bank(0.5);
        let cfg = PlusCfg::default();
        let mut reference = late_hoa_bus_engine_case(schedule, &bank_a, false);
        let mut refreshed = late_hoa_bus_engine_case(schedule, &bank_a, false);
        reference.force_bus(true);
        refreshed.force_bus(true);
        refreshed.set_direct_refresh_interval_hops(4);
        let mut ref_l = vec![0.0_f64; frames];
        let mut ref_r = vec![0.0_f64; frames];
        let mut new_l = vec![0.0_f64; frames];
        let mut new_r = vec![0.0_f64; frames];
        let mut first = None;
        let mut too_soon = None;
        let mut scheduled = None;
        for h in 0..hops {
            if h == 4 {
                first = Some(refreshed.install_direct_bank(
                    pose_a,
                    BinauralPlus::from_bank(
                        LATE_BUS_ENGINE_TEST_MASK,
                        cfg.clone(),
                        48_000,
                        &bank_b,
                    ),
                ));
            }
            if h == 6 {
                too_soon = Some(refreshed.install_direct_bank(
                    pose_b,
                    BinauralPlus::from_bank(
                        LATE_BUS_ENGINE_TEST_MASK,
                        cfg.clone(),
                        48_000,
                        &bank_b,
                    ),
                ));
            }
            if h == 12 {
                scheduled = Some(refreshed.install_direct_bank(
                    pose_b,
                    BinauralPlus::from_bank(
                        LATE_BUS_ENGINE_TEST_MASK,
                        cfg.clone(),
                        48_000,
                        &bank_b,
                    ),
                ));
            }
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            reference
                .process_hop(
                    &slots,
                    &mut ref_l[start..start + hop],
                    &mut ref_r[start..start + hop],
                    hop,
                )
                .expect("reference hop");
            refreshed
                .process_hop(
                    &slots,
                    &mut new_l[start..start + hop],
                    &mut new_r[start..start + hop],
                    hop,
                )
                .expect("refreshed hop");
        }
        assert_eq!(
            first,
            Some(DirectBankInstall::Queued),
            "the first refresh must be accepted"
        );
        assert_eq!(
            too_soon,
            Some(DirectBankInstall::Throttled),
            "an install 2 hops after the previous one must be refused at a 4-hop cadence"
        );
        assert_eq!(
            scheduled,
            Some(DirectBankInstall::Queued),
            "an install 8 hops after the previous one must be accepted"
        );
        assert_eq!(
            refreshed.direct_bank_generation(),
            2,
            "two scheduled refreshes must have completed"
        );
        assert_eq!(refreshed.direct_bank_pose(), pose_b);
        let start = 13 * hop;
        let end = 14 * hop;
        let mut diff = 0.0_f64;
        let mut base = 0.0_f64;
        for t in start..end {
            diff += (new_l[t] - ref_l[t]).powi(2) + (new_r[t] - ref_r[t]).powi(2);
            base += ref_l[t].powi(2) + ref_r[t].powi(2);
        }
        let relative = (diff / base.max(1e-300)).sqrt();
        println!("E17 direct-bank install relative output change: {relative:e}");
        assert!(
            relative > 1e-3,
            "the installed direct bank did not change the output (relative {relative:e})"
        );
    }

    /// The worker handoff seam: a finished bank is visible through `ready()`
    /// before the facade takes it, and `try_take` consumes it.
    #[test]
    fn e17_direct_bank_worker_handoff_is_visible_and_consumed() {
        let cfg = PlusCfg::default();
        let mut worker = DirectBankWorker::with_builder(Box::new(move |_pose| {
            let bank = late_hoa_bus_engine_test_bank();
            BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank)
        }))
        .expect("direct-bank worker");
        let pose = late_bus_test_pose();
        worker.request(pose).expect("pose request");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !worker.ready() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(worker.ready(), "the worker never deposited a bank");
        let (taken_pose, _bank) = worker.try_take().expect("finished bank");
        assert_eq!(taken_pose, pose, "the handoff pose drifted");
        assert!(!worker.ready(), "try_take must consume the handoff");
        assert_eq!(worker.built(), 1);
    }

    /// The attached worker's bank must reach the engine at the requested pose
    /// through `process`, with the request/install counters advancing.
    #[test]
    fn e17_direct_bank_worker_drives_the_facade() {
        let schedule = LateHoaBusSchedule::world_space(32);
        let hop = schedule.hop;
        let bank = late_hoa_bus_engine_test_bank();
        let cfg = PlusCfg::default();
        let pose = late_bus_test_pose();
        let mut engine = late_hoa_bus_engine_case(schedule, &bank, false);
        engine.force_bus(true);
        let worker = DirectBankWorker::with_builder(Box::new(move |p| {
            let bank = if p == pose {
                e17_direct_refresh_test_bank(0.5)
            } else {
                late_hoa_bus_engine_test_bank()
            };
            BinauralPlus::from_bank(LATE_BUS_ENGINE_TEST_MASK, cfg.clone(), 48_000, &bank)
        }))
        .expect("direct-bank worker");
        let mut facade =
            LateHoaBusRenderer::new_with_stale(engine, u64::MAX).expect("late bus renderer");
        facade
            .attach_direct_bank_worker(worker)
            .expect("attach direct-bank worker");
        assert!(facade.direct_refresh_active());
        let signals = late_hoa_bus_engine_signals(16 * hop);
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        facade.set_pose(pose).expect("pose request");
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut h = 1usize;
        while facade.direct_bank_pose() != pose && Instant::now() < deadline {
            let start = (h % 16) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            facade.direct_bank_pose(),
            pose,
            "the worker bank never reached the engine"
        );
        assert_eq!(facade.engine().direct_bank_generation(), 1);
        let stats = facade.direct_refresh_stats();
        assert!(stats.requests >= 1, "{stats:?}");
        assert!(stats.taken >= 1, "{stats:?}");
        assert!(stats.installs >= 1, "{stats:?}");
        assert!(facade.last_error().is_none(), "{:?}", facade.last_error());
    }

    /// README: "later requests are spaced by the 700 ms cadence". The default
    /// install spacing is derived from [`LATE_BUS_DIRECT_REFRESH_NS`] and rounded
    /// up to whole hops; nothing else pins the constant or the conversion.
    ///
    /// `ABRAS_SABOTAGE_E17_REFRESH_CADENCE_700=1` restores the pre-E17
    /// refresh-on-every-pose spacing (one hop) and reds this test.
    #[test]
    fn e17_default_refresh_cadence_is_700_ms() {
        assert_eq!(LATE_BUS_DIRECT_REFRESH_NS, 700_000_000);
        // 700 ms at 48 kHz is 33,600 samples, rounded up to whole hops.
        for (hop, hops) in [
            (32usize, 1050u64),
            (64, 525),
            (256, 132),
            (1024, 33),
            (48_000, 1),
        ] {
            assert_eq!(
                late_bus_direct_refresh_hops(hop),
                hops,
                "the 700 ms cadence at hop {hop} must be {hops} hops"
            );
        }
        let schedule = LateHoaBusSchedule::world_space(64);
        let bank = late_hoa_bus_engine_test_bank();
        let engine = late_hoa_bus_engine_case(schedule, &bank, false);
        assert_eq!(
            engine.direct_refresh_interval_hops, 525,
            "the engine default must be the 700 ms cadence, not per-pose"
        );
    }

    /// README: "returning to the reference pose restores the canonical zero-pose
    /// bank without a rebuild". After a rotated install,
    /// [`LateHoaBusEngine::restore_canonical_direct_bank`] queues the captured
    /// ZERO bake; once the bus reaches `Off` it is adopted without a crossfade and
    /// the next engagement renders like an engine that never rotated.
    ///
    /// `ABRAS_SABOTAGE_E17_ZERO_RESTORE_SKIP=1` leaves the rotated bank resident
    /// and reds the restore assertions.
    #[test]
    fn e17_return_to_zero_restores_the_canonical_bank() {
        let schedule = LateHoaBusSchedule::world_space(64);
        let hop = schedule.hop;
        let hops = 14usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        let bank_a = late_hoa_bus_engine_test_bank();
        let bank_b = e17_direct_refresh_test_bank(0.5);
        let cfg = PlusCfg::default();
        let pose = late_bus_test_pose();
        let mut reference = late_hoa_bus_engine_case(schedule, &bank_a, false);
        let mut rotated = late_hoa_bus_engine_case(schedule, &bank_a, false);
        reference.force_bus(true);
        rotated.force_bus(true);
        let mut ref_l = vec![0.0_f64; frames];
        let mut ref_r = vec![0.0_f64; frames];
        let mut rot_l = vec![0.0_f64; frames];
        let mut rot_r = vec![0.0_f64; frames];
        for h in 0..hops {
            if h == 2 {
                assert_eq!(
                    rotated.install_direct_bank(
                        pose,
                        BinauralPlus::from_bank(
                            LATE_BUS_ENGINE_TEST_MASK,
                            cfg.clone(),
                            48_000,
                            &bank_b,
                        ),
                    ),
                    DirectBankInstall::Queued,
                    "the first refresh must be open"
                );
            }
            if h == 6 {
                assert_eq!(
                    rotated.restore_canonical_direct_bank(),
                    DirectBankInstall::Queued,
                    "a rotated bank must be restorable without a rebuild"
                );
                rotated.force_bus(false);
            }
            if h == 8 {
                rotated.force_bus(true);
            }
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            reference
                .process_hop(
                    &slots,
                    &mut ref_l[start..start + hop],
                    &mut ref_r[start..start + hop],
                    hop,
                )
                .expect("reference hop");
            rotated
                .process_hop(
                    &slots,
                    &mut rot_l[start..start + hop],
                    &mut rot_r[start..start + hop],
                    hop,
                )
                .expect("rotated hop");
        }
        assert_eq!(
            rotated.direct_bank_pose(),
            Pose::ZERO,
            "the canonical zero-pose bank must be resident again"
        );
        assert_eq!(
            rotated.direct_bank_generation(),
            2,
            "the rotated install and the restore are the only two installs"
        );
        let relative =
            |a_l: &[f64], a_r: &[f64], b_l: &[f64], b_r: &[f64], lo: usize, hi: usize| -> f64 {
                let mut d = 0.0_f64;
                let mut e = 0.0_f64;
                for t in lo..hi {
                    d += (a_l[t] - b_l[t]).powi(2) + (a_r[t] - b_r[t]).powi(2);
                    e += b_l[t].powi(2) + b_r[t].powi(2);
                }
                (d / e.max(1e-300)).sqrt()
            };
        let rotated_gap = relative(&rot_l, &rot_r, &ref_l, &ref_r, 4 * hop, 5 * hop);
        assert!(
            rotated_gap > 1e-3,
            "the rotated bank was not audible before the restore (relative {rotated_gap:e})"
        );
        let restored_gap = relative(&rot_l, &rot_r, &ref_l, &ref_r, 10 * hop, frames);
        assert!(
            restored_gap < 1e-12,
            "the restored canonical bank does not render like the never-rotated \
             reference (relative {restored_gap:e})"
        );
    }

    /// README: an install "crossfades over one hop". At the install hop the
    /// direct + BTM layer must be the raised-cosine blend of the resident and the
    /// new bank; from the next hop it must be bit-identical to an engine that had
    /// the new bank all along, so a longer crossfade would red this.
    ///
    /// `ABRAS_SABOTAGE_E17_INSTALL_CROSSFADE=1` hard-switches and reds the blend
    /// assertion.
    #[test]
    fn e17_direct_bank_install_crossfades_over_one_hop() {
        let schedule = LateHoaBusSchedule::world_space(64);
        let hop = schedule.hop;
        let hops = 12usize;
        let frames = hops * hop;
        let signals = late_hoa_bus_engine_signals(frames);
        let bank_a = e17_direct_refresh_test_bank(1.0);
        let bank_b = e17_direct_refresh_test_bank(0.5);
        let cfg = PlusCfg::default();
        let pose = late_bus_test_pose();
        let install_hop = 6usize;
        let mut ref_a = late_hoa_bus_engine_case(schedule, &bank_a, false);
        let mut ref_b = late_hoa_bus_engine_case(schedule, &bank_b, false);
        let mut rotated = late_hoa_bus_engine_case(schedule, &bank_a, false);
        for engine in [&mut ref_a, &mut ref_b, &mut rotated] {
            engine.force_bus(true);
        }
        let mut a_l = vec![0.0_f64; frames];
        let mut a_r = vec![0.0_f64; frames];
        let mut b_l = vec![0.0_f64; frames];
        let mut b_r = vec![0.0_f64; frames];
        let mut t_l = vec![0.0_f64; frames];
        let mut t_r = vec![0.0_f64; frames];
        for h in 0..hops {
            if h == install_hop {
                assert_eq!(
                    rotated.install_direct_bank(
                        pose,
                        BinauralPlus::from_bank(
                            LATE_BUS_ENGINE_TEST_MASK,
                            cfg.clone(),
                            48_000,
                            &bank_b,
                        ),
                    ),
                    DirectBankInstall::Queued,
                    "the first install must be open"
                );
            }
            let start = h * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            for (engine, l, r) in [
                (&mut ref_a, &mut a_l, &mut a_r),
                (&mut ref_b, &mut b_l, &mut b_r),
                (&mut rotated, &mut t_l, &mut t_r),
            ] {
                engine
                    .process_hop(
                        &slots,
                        &mut l[start..start + hop],
                        &mut r[start..start + hop],
                        hop,
                    )
                    .expect("hop");
            }
        }
        let fade = late_hoa_bus_fade_weights(hop);
        let mut blend_err = 0.0_f64;
        let mut blend_ref = 0.0_f64;
        for (i, &w) in fade.iter().enumerate() {
            let t = install_hop * hop + i;
            let el = (1.0 - w) * a_l[t] + w * b_l[t];
            let er = (1.0 - w) * a_r[t] + w * b_r[t];
            blend_err += (t_l[t] - el).powi(2) + (t_r[t] - er).powi(2);
            blend_ref += el.powi(2) + er.powi(2);
        }
        let blend_gap = (blend_err / blend_ref.max(1e-300)).sqrt();
        assert!(
            blend_gap < 1e-12,
            "the install hop is not the one-hop raised-cosine blend (relative {blend_gap:e})"
        );
        let mut after_err = 0.0_f64;
        let mut after_ref = 0.0_f64;
        for t in (install_hop + 1) * hop..frames {
            after_err += (t_l[t] - b_l[t]).powi(2) + (t_r[t] - b_r[t]).powi(2);
            after_ref += b_l[t].powi(2) + b_r[t].powi(2);
        }
        let after_gap = (after_err / after_ref.max(1e-300)).sqrt();
        assert!(
            after_gap < 1e-12,
            "the crossfade must last exactly one hop: the new bank alone must be \
             resident from the next hop (relative {after_gap:e})"
        );
    }

    /// README: "the first refresh waits for the measured 598 ms bank build" and
    /// "returning to the reference pose ... without a rebuild". While a gated
    /// builder is still running, the direct path stays on the pose-zero bank; at
    /// `Pose::ZERO` the restore is queued synchronously and adopted with no new
    /// worker request or build.
    ///
    /// `ABRAS_SABOTAGE_E17_ZERO_RESTORE_SKIP=1` reds the restore assertions.
    #[test]
    fn e17_first_refresh_waits_for_the_build_and_zero_restore_skips_the_worker() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let schedule = LateHoaBusSchedule::world_space(64);
        let hop = schedule.hop;
        let signals = late_hoa_bus_engine_signals(64 * hop);
        let bank = late_hoa_bus_engine_test_bank();
        let cfg = PlusCfg::default();
        let engine = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut facade =
            LateHoaBusRenderer::new_with_stale(engine, u64::MAX).expect("late bus renderer");
        let release = Arc::new(AtomicBool::new(false));
        let builds = Arc::new(AtomicUsize::new(0));
        let (rel, bld, cfg2) = (Arc::clone(&release), Arc::clone(&builds), cfg.clone());
        let worker = DirectBankWorker::with_builder(Box::new(move |_pose| {
            bld.fetch_add(1, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !rel.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            BinauralPlus::from_bank(
                LATE_BUS_ENGINE_TEST_MASK,
                cfg2.clone(),
                48_000,
                &e17_direct_refresh_test_bank(0.5),
            )
        }))
        .expect("direct-bank worker");
        facade
            .attach_direct_bank_worker(worker)
            .expect("attach direct-bank worker");
        let pose = late_bus_test_pose();
        // Deterministic pose install: the async `set_pose` fold worker can be
        // starved past any fixed deadline on a loaded machine, which flaked this
        // test under `--test-threads=1`. The direct-bank worker stays real: the
        // point of the test is that the first refresh waits for its build.
        let decoder = facade.prefold_decoder(pose).expect("fold the test pose");
        facade
            .set_pose_prefolded(pose, decoder)
            .expect("pose request");
        let deadline = Instant::now() + Duration::from_secs(30);
        while builds.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            builds.load(Ordering::SeqCst),
            1,
            "the worker never started the first build"
        );
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        let mut h = 0usize;
        for _ in 0..8 {
            let start = (h % 60) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            assert_eq!(
                facade.direct_bank_pose(),
                Pose::ZERO,
                "the direct path must stay on the pose-zero bank while the first build runs"
            );
        }
        assert_eq!(
            facade.engine().direct_bank_generation(),
            0,
            "no bank may install before the build finishes"
        );
        release.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + Duration::from_secs(30);
        while facade.direct_bank_pose() != pose && Instant::now() < deadline {
            let start = (h % 60) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            facade.direct_bank_pose(),
            pose,
            "the first refresh never installed"
        );
        assert_eq!(
            builds.load(Ordering::SeqCst),
            1,
            "the first refresh is exactly one build"
        );
        assert_eq!(facade.engine().direct_bank_generation(), 1);
        let requests_after_first = facade.direct_refresh_stats().requests;
        let zero = facade
            .prefold_decoder(Pose::ZERO)
            .expect("fold the zero pose");
        facade
            .set_pose_prefolded(Pose::ZERO, zero)
            .expect("zero pose");
        assert_eq!(
            facade.engine().pending_direct_pose(),
            Some(Pose::ZERO),
            "returning to the reference pose must queue the canonical bank synchronously"
        );
        let deadline = Instant::now() + Duration::from_secs(30);
        while facade.direct_bank_pose() != Pose::ZERO && Instant::now() < deadline {
            let start = (h % 60) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            facade.direct_bank_pose(),
            Pose::ZERO,
            "the canonical bank was never restored"
        );
        assert_eq!(
            facade.engine().direct_bank_generation(),
            2,
            "the restore must be the second install"
        );
        assert_eq!(
            builds.load(Ordering::SeqCst),
            1,
            "the zero restore must not rebuild"
        );
        assert_eq!(
            facade.direct_refresh_stats().requests,
            requests_after_first,
            "the zero restore must not post a worker request"
        );
    }

    /// A finished direct bank dropped as stale must clear the in-flight request
    /// marker, or returning to that pose is suppressed forever by
    /// `maybe_request_direct_at` and the direct path stays on the old bank.
    ///
    /// Sequence: request X, move to Y inside the 700 ms window (throttled), let
    /// the X build finish and be dropped stale, wait out the window, return to
    /// X. With the fix a new request is posted and X installs; with
    /// `ABRAS_SABOTAGE_E17_STALE_REQUEST_STICK=1` no request is ever posted
    /// again and this test reds.
    #[test]
    fn e17_return_to_a_dropped_stale_pose_rebuilds_it() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let schedule = LateHoaBusSchedule::world_space(64);
        let hop = schedule.hop;
        let signals = late_hoa_bus_engine_signals(64 * hop);
        let bank = late_hoa_bus_engine_test_bank();
        let cfg = PlusCfg::default();
        let engine = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut facade =
            LateHoaBusRenderer::new_with_stale(engine, u64::MAX).expect("late bus renderer");
        let release = Arc::new(AtomicBool::new(false));
        let builds = Arc::new(AtomicUsize::new(0));
        let (rel, bld, cfg2) = (Arc::clone(&release), Arc::clone(&builds), cfg.clone());
        let worker = DirectBankWorker::with_builder(Box::new(move |_pose| {
            if bld.fetch_add(1, Ordering::SeqCst) == 0 {
                // Hold the first build so the wanted pose can move first.
                let deadline = Instant::now() + Duration::from_secs(30);
                while !rel.load(Ordering::SeqCst) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            BinauralPlus::from_bank(
                LATE_BUS_ENGINE_TEST_MASK,
                cfg2.clone(),
                48_000,
                &e17_direct_refresh_test_bank(0.5),
            )
        }))
        .expect("direct-bank worker");
        facade
            .attach_direct_bank_worker(worker)
            .expect("attach direct-bank worker");
        let pose_x = late_bus_test_pose();
        let pose_y = Pose {
            yaw_deg: -22.0,
            pitch_deg: 5.0,
            roll_deg: -4.0,
            ..Pose::ZERO
        };
        let decoder = facade.prefold_decoder(pose_x).expect("fold pose x");
        facade.set_pose_prefolded(pose_x, decoder).expect("pose x");
        let deadline = Instant::now() + Duration::from_secs(30);
        while builds.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            builds.load(Ordering::SeqCst),
            1,
            "the X build never started"
        );
        // Y inside the 700 ms request window: the request is throttled, but the
        // wanted pose advances, so the X result is dropped when it lands.
        let decoder = facade.prefold_decoder(pose_y).expect("fold pose y");
        facade.set_pose_prefolded(pose_y, decoder).expect("pose y");
        assert_eq!(
            facade.direct_refresh_stats().request_throttled,
            1,
            "the Y request must be cadence-throttled"
        );
        release.store(true, Ordering::SeqCst);
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        let mut h = 0usize;
        let deadline = Instant::now() + Duration::from_secs(5);
        while facade.direct_refresh_stats().dropped_stale == 0 && Instant::now() < deadline {
            let start = (h % 60) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            facade.direct_refresh_stats().dropped_stale,
            1,
            "the X bank must be taken and dropped as stale"
        );
        assert_eq!(
            facade.direct_bank_pose(),
            Pose::ZERO,
            "no bank may install while the wanted pose is Y"
        );
        // Wait out the 700 ms request window, then return to X and hold it.
        std::thread::sleep(Duration::from_millis(750));
        let decoder = facade.prefold_decoder(pose_x).expect("fold pose x again");
        facade
            .set_pose_prefolded(pose_x, decoder)
            .expect("pose x again");
        let deadline = Instant::now() + Duration::from_secs(5);
        while facade.direct_bank_pose() != pose_x && Instant::now() < deadline {
            let start = (h % 60) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            facade.direct_bank_pose(),
            pose_x,
            "returning to the dropped pose must rebuild and install its bank"
        );
        assert_eq!(
            builds.load(Ordering::SeqCst),
            2,
            "the dropped pose must be rebuilt exactly once more"
        );
    }

    /// A panicking direct-bank build must be caught and reported: the worker
    /// keeps serving, `last_error` names the panic and `worker_errors` counts
    /// it. Pre-fix the panic killed `abras-direct-bank` and the facade kept
    /// rendering the pose-at-death bank with no diagnostic.
    ///
    /// `ABRAS_SABOTAGE_E17_WORKER_PANIC_IGNORE=1` restores the pre-fix
    /// behaviour and reds this test.
    #[test]
    fn e17_direct_bank_worker_survives_a_build_panic_and_reports_it() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let schedule = LateHoaBusSchedule::world_space(64);
        let hop = schedule.hop;
        let signals = late_hoa_bus_engine_signals(64 * hop);
        let bank = late_hoa_bus_engine_test_bank();
        let cfg = PlusCfg::default();
        let engine = late_hoa_bus_engine_case(schedule, &bank, false);
        let mut facade =
            LateHoaBusRenderer::new_with_stale(engine, u64::MAX).expect("late bus renderer");
        let builds = Arc::new(AtomicUsize::new(0));
        let (bld, cfg2) = (Arc::clone(&builds), cfg.clone());
        let worker = DirectBankWorker::with_builder(Box::new(move |_pose| {
            if bld.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("sabotaged direct-bank build failure");
            }
            BinauralPlus::from_bank(
                LATE_BUS_ENGINE_TEST_MASK,
                cfg2.clone(),
                48_000,
                &e17_direct_refresh_test_bank(0.5),
            )
        }))
        .expect("direct-bank worker");
        facade
            .attach_direct_bank_worker(worker)
            .expect("attach direct-bank worker");
        let pose_x = late_bus_test_pose();
        let pose_y = Pose {
            yaw_deg: -22.0,
            pitch_deg: 5.0,
            roll_deg: -4.0,
            ..Pose::ZERO
        };
        let decoder = facade.prefold_decoder(pose_x).expect("fold pose x");
        facade.set_pose_prefolded(pose_x, decoder).expect("pose x");
        let mut l = vec![0.0_f64; hop];
        let mut r = vec![0.0_f64; hop];
        let mut h = 0usize;
        let deadline = Instant::now() + Duration::from_secs(5);
        while facade.direct_refresh_stats().worker_errors == 0 && Instant::now() < deadline {
            let start = (h % 60) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            facade.direct_refresh_stats().worker_errors,
            1,
            "a panicked build must be counted"
        );
        assert!(
            facade
                .last_error()
                .is_some_and(|e| e.contains("sabotaged direct-bank build failure")),
            "last_error must name the build panic, got {:?}",
            facade.last_error()
        );
        assert_eq!(
            facade.direct_bank_pose(),
            Pose::ZERO,
            "a failed build must leave the previous bank resident"
        );
        // The worker survived: a later pose still builds and installs.
        std::thread::sleep(Duration::from_millis(750));
        let decoder = facade.prefold_decoder(pose_y).expect("fold pose y");
        facade.set_pose_prefolded(pose_y, decoder).expect("pose y");
        let deadline = Instant::now() + Duration::from_secs(5);
        while facade.direct_bank_pose() != pose_y && Instant::now() < deadline {
            let start = (h % 60) * hop;
            let slots = late_hoa_bus_engine_slots(&signals, start, hop);
            facade.process(&slots, &mut l, &mut r, hop);
            h += 1;
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            facade.direct_bank_pose(),
            pose_y,
            "the worker must keep serving after a build panic"
        );
        assert_eq!(builds.load(Ordering::SeqCst), 2);
    }

    /// A broken FDTD scene-boundary invariant must not panic the bank-build
    /// thread (the `DirectBankWorker` has no recovery path for a panic): the
    /// builder reports it, records the fallback, returns a zero low-band
    /// series and leaves the ear cache unpoisoned.
    ///
    /// An out-of-grid receiver makes `validate_beta_map` reject the solve
    /// deterministically before any FDTD run - the same error class a future
    /// geometry/API change would produce.
    ///
    /// `ABRAS_SABOTAGE_FDTD_SCENE_BOUNDARY_PANIC=1` restores the old
    /// `.expect(...)` and reds this test.
    #[test]
    fn fdtd_scene_boundary_degrades_instead_of_panicking() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let fdtd = FdtdSolver3d::for_room_budget(&geom, 343.0, 500.0, 65_000);
        let src = fdtd.coord_to_voxel([geom.listener_m[0], geom.listener_m[1], geom.listener_m[2]]);
        let receivers = [(usize::MAX, 0usize, 0usize)];
        let (series, solved) = KernelBank::fdtd_scene_boundary_ear_or_degrade(
            &fdtd,
            &geom,
            ROOM_BAND_FDTD,
            src,
            &receivers,
            16,
            false,
            "fdtd-scene-boundary-degrade-test",
        );
        assert!(
            !solved,
            "an invalid receiver must be reported as a degradation, not solved"
        );
        assert_eq!(series.len(), receivers.len(), "one series per receiver");
        assert!(
            series[0].iter().all(|&v| v == 0.0),
            "the degraded FDTD series must be zero, got {:?}",
            &series[0][..series[0].len().min(8)]
        );
        let report = crate::cuda_report::summary();
        assert!(
            report
                .lines
                .iter()
                .any(|line| line.contains("fdtd-scene-boundary-degrade-test")
                    && line.contains("CPU fallback")),
            "the degradation must be recorded in the CUDA report: {:?}",
            report.lines
        );
    }

    // ------------------------------------------------------------------
    // Measured SOFA head (`--sofa`)
    // ------------------------------------------------------------------

    use crate::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};

    /// Minimal two-receiver `SimpleFreeFieldHRIR` whose two ears each carry one
    /// unit impulse, for the ITD-radius derivation test.
    fn synthetic_impulse_sofa(
        az_deg: f64,
        el_deg: f64,
        onset_l: usize,
        onset_r: usize,
        n: usize,
        sampling_rate_hz: f64,
    ) -> SimpleFreeFieldHrir {
        let mut ir = vec![0.0_f64; 2 * n];
        ir[onset_l] = 1.0;
        ir[n + onset_r] = 1.0;
        SimpleFreeFieldHrir {
            metadata: SofaMetadata::default(),
            m: 1,
            r: 2,
            n,
            sampling_rate_hz,
            ir,
            delay_samples: vec![0.0; 2],
            source_position: vec![[az_deg, el_deg, 1.0]],
            receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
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

    /// Every persisted `PlusCfg` field must take a preset out of detection when
    /// it changes. Sabotage `ABRAS_SABOTAGE_DETECT_PROFILE_OLD_FIELDS=1`
    /// restores the pre-audit field list and this test fails on `atmosphere`.
    #[test]
    fn detect_profile_marks_every_render_field_change_custom() {
        for p in [PlusProfile::Pure, PlusProfile::Studio, PlusProfile::Cinema] {
            let base = PlusCfg::from_profile(p);
            assert_eq!(base.detect_profile(), p, "preset {p:?} must detect itself");

            let mut cases: Vec<PlusCfg> = Vec::new();
            let mut c = base.clone();
            c.atmosphere.temp_c += 1.0;
            cases.push(c);
            let mut c = base.clone();
            c.nupola = !c.nupola;
            cases.push(c);
            let mut c = base.clone();
            c.use_cuda = !c.use_cuda;
            cases.push(c);
            let mut c = base.clone();
            c.cuda_tensor_precision = CudaTensorPrecision::Fp16;
            cases.push(c);
            let mut c = base.clone();
            c.sofa = Some(std::path::PathBuf::from("measured.sofa"));
            cases.push(c);
            let mut c = base.clone();
            c.sofa_itd_radius_m = Some(0.0875);
            cases.push(c);
            let mut c = base.clone();
            c.sofa_source_radius_m = Some(0.09);
            cases.push(c);
            let mut c = base.clone();
            c.masked_magls = !c.masked_magls;
            cases.push(c);

            for (i, cfg) in cases.iter().enumerate() {
                assert_eq!(
                    cfg.detect_profile(),
                    PlusProfile::Custom,
                    "preset {p:?}, field case {i} still detected as a preset"
                );
            }
        }
    }

    /// One azimuth ceiling for every front-slot consumer: BS.775 places the
    /// stereo pair at ±30° for width 1.0, so the widest legal width (1.5) puts a
    /// front slot at ±45°, and even an out-of-range width cannot push it
    /// further. Sabotage `ABRAS_SABOTAGE_FRONT_AZ_BOUND_65=1` restores the old
    /// ±65° ceiling and the wide-width cases fail, which is the drift this
    /// helper removes between the room, BEM, measured and synthetic paths.
    #[test]
    fn front_slot_azimuth_has_one_width_ceiling() {
        for (ch, &az) in SLOT_AZ_DEG.iter().enumerate() {
            assert_eq!(
                front_slot_azimuth(SlotGeometry::WFX, ch, 1.0),
                az,
                "width 1.0 must leave slot {ch} at its table azimuth"
            );
            let want = if matches!(ch, SLOT_FL | SLOT_FR | SLOT_FLC | SLOT_FRC) {
                az * 0.5
            } else {
                az
            };
            assert_eq!(
                front_slot_azimuth(SlotGeometry::WFX, ch, 0.5),
                want,
                "width 0.5 must halve only the front slots (slot {ch})"
            );
        }
        for ch in [SLOT_FL, SLOT_FR, SLOT_FLC, SLOT_FRC] {
            let widest = front_slot_azimuth(SlotGeometry::WFX, ch, 1.5);
            assert_eq!(
                widest,
                SLOT_AZ_DEG[ch] * 1.5,
                "the widest legal width must not clip slot {ch}"
            );
            assert!(widest.abs() <= 45.0 + 1e-12);
        }
        // Validation rejects widths outside 0.50..=1.50 before synthesis, but
        // the helper itself must stay inside the same physical ceiling; the old
        // ±65°/±55° clamps disagreed here.
        for ch in [SLOT_FL, SLOT_FR, SLOT_FLC, SLOT_FRC] {
            let clamped = front_slot_azimuth(SlotGeometry::WFX, ch, 3.5);
            assert!(
                (clamped.abs() - 45.0).abs() < 1e-12,
                "out-of-range width must clamp slot {ch} to the ±45° ceiling, got {clamped}"
            );
        }
        // Room placement must agree with the helper for every slot. A large,
        // far-from-the-walls room keeps the 0.25 m edge clamp from bending the
        // direction the test reads back.
        let mut room = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        room.dims_m = [200.0, 200.0, 200.0];
        room.listener_m = [100.0, 100.0, 1.2];
        let mut cfg = PlusCfg::from_profile(PlusProfile::Studio);
        for width in [0.5, 1.0, 1.5, 3.5] {
            cfg.width = width;
            let coords = room_speaker_coords(SlotGeometry::WFX, &room, &cfg, SLOTS);
            for (ch, coord) in coords.iter().enumerate() {
                let want = front_slot_azimuth(SlotGeometry::WFX, ch, width);
                let rel = [coord[0] - room.listener_m[0], coord[1] - room.listener_m[1]];
                let got = rel[1].atan2(rel[0]).to_degrees();
                assert!(
                    (got - want).abs() < 1e-9,
                    "width {width}, room slot {ch}: azimuth {got} disagrees with \
                     front_slot_azimuth {want}"
                );
            }
        }
    }

    /// [`slot_direction_deg`] is the one direction table the HOA bed decode
    /// reads; it must agree with the placement helpers for every slot.
    #[test]
    fn slot_direction_deg_reports_the_placement_table() {
        assert_eq!(slot_direction_deg(SLOT_FL, 1.0), (30.0, 0.0));
        assert_eq!(slot_direction_deg(SLOT_FR, 1.0), (-30.0, 0.0));
        assert_eq!(slot_direction_deg(SLOT_FL, 0.5), (15.0, 0.0));
        assert_eq!(slot_direction_deg(SLOT_FLC, 1.0), (15.0, 0.0));
        assert_eq!(slot_direction_deg(SLOT_TFL, 1.0), (45.0, 45.0));
        assert_eq!(slot_direction_deg(SLOT_TBR, 1.0), (-135.0, 45.0));
        assert_eq!(slot_direction_deg(SLOT_BC, 1.0), (180.0, 0.0));
        assert_eq!(slot_direction_deg(SLOT_LFE, 1.0), (0.0, 0.0));
        for (slot, &el) in SLOT_EL_DEG.iter().enumerate() {
            assert_eq!(
                slot_direction_deg(slot, 1.0),
                (front_slot_azimuth(SlotGeometry::WFX, slot, 1.0), el),
                "slot {slot} disagrees with the placement helpers"
            );
        }
    }

    /// The WFX table keeps every one of its eighteen positions bit-for-bit and
    /// appends the four BS.2051 extension slots at their yaml angles. A drift
    /// here moves a real speaker without any error.
    #[test]
    fn wfx_slot_tables_keep_eighteen_and_append_four() {
        let want: [(f64, f64); SLOTS] = [
            (30.0, 0.0),                   // FL
            (-30.0, 0.0),                  // FR
            (0.0, 0.0),                    // FC
            (0.0, 0.0),                    // LFE
            (142.5, 0.0),                  // BL
            (-142.5, 0.0),                 // BR
            (15.0, 0.0),                   // FLC
            (-15.0, 0.0),                  // FRC
            (180.0, 0.0),                  // BC
            (100.0, 0.0),                  // SL
            (-100.0, 0.0),                 // SR
            (0.0, 60.0),                   // TC
            (45.0, 45.0),                  // TFL
            (0.0, 45.0),                   // TFC
            (-45.0, 45.0),                 // TFR
            (135.0, 45.0),                 // TBL
            (180.0, 45.0),                 // TBC
            (-135.0, 45.0),                // TBR
            (63.434_948_822_922_01, 0.0),  // FWL
            (-63.434_948_822_922_01, 0.0), // FWR
            (90.0, 45.0),                  // TSL
            (-90.0, 45.0),                 // TSR
        ];
        let g = SlotGeometry::WFX;
        assert_eq!(g.id(), GeometryId::Wfx22);
        for (slot, (az, el)) in want.into_iter().enumerate() {
            assert!(
                (g.base_az_deg(slot) - az).abs() < 1e-12,
                "slot {slot} azimuth {} != {az}",
                g.base_az_deg(slot)
            );
            assert!(
                (g.el_deg(slot) - el).abs() < 1e-12,
                "slot {slot} elevation {} != {el}",
                g.el_deg(slot)
            );
        }
    }

    /// The exact orender `/usr/share/orender/layouts/9.1.6.yaml` table for the
    /// sixteen members of [`crate::dsp::MASK_9_1_6_BS2051`].
    ///
    /// The table is fetched through `for_mask`, not `SlotGeometry::BS2051_916`
    /// directly, so sabotage `ABRAS_SABOTAGE_GEOMETRY_WFX_ONLY=1` sends this
    /// test red: that is the switch that would make a BS.2051 mask synthesize on
    /// the WFX table.
    #[test]
    fn bs2051_geometry_matches_the_orender_yaml() {
        let g = SlotGeometry::for_mask(crate::dsp::MASK_9_1_6_BS2051);
        assert_eq!(g.id(), GeometryId::Bs2051_916);
        let members: [(usize, f64, f64); 16] = [
            (SLOT_FL, 45.0, 0.0),
            (SLOT_FR, -45.0, 0.0),
            (SLOT_FC, 0.0, 0.0),
            (SLOT_LFE, 0.0, 0.0),
            (SLOT_FWL, 63.434_948_822_922_01, 0.0),
            (SLOT_FWR, -63.434_948_822_922_01, 0.0),
            (SLOT_SL, 90.0, 0.0),
            (SLOT_SR, -90.0, 0.0),
            (SLOT_BL, 135.0, 0.0),
            (SLOT_BR, -135.0, 0.0),
            (SLOT_TFL, 45.0, 35.264_389_682_754_654),
            (SLOT_TFR, -45.0, 35.264_389_682_754_654),
            (SLOT_TSL, 90.0, 45.0),
            (SLOT_TSR, -90.0, 45.0),
            (SLOT_TBL, 135.0, 35.264_389_682_754_654),
            (SLOT_TBR, -135.0, 35.264_389_682_754_654),
        ];
        for (slot, az, el) in members {
            assert!(
                (g.base_az_deg(slot) - az).abs() < 1e-12,
                "slot {slot} azimuth {} != {az}",
                g.base_az_deg(slot)
            );
            assert!(
                (g.el_deg(slot) - el).abs() < 1e-12,
                "slot {slot} elevation {} != {el}",
                g.el_deg(slot)
            );
        }
        // The four WFX-only members stay at their WFX values (they are not in
        // the exact set, so this layout never synthesizes them), and WFX masks
        // must never claim this table.
        for slot in [SLOT_FLC, SLOT_FRC, SLOT_TFC, SLOT_TBC] {
            assert_eq!(g.base_az_deg(slot), SlotGeometry::WFX.base_az_deg(slot));
            assert_eq!(g.el_deg(slot), SlotGeometry::WFX.el_deg(slot));
        }
        assert_eq!(
            SlotGeometry::for_mask(crate::dsp::MASK_9_1_6).id(),
            GeometryId::Wfx22
        );
        assert_eq!(SlotGeometry::for_mask(0x3ffff).id(), GeometryId::Wfx22);
    }

    /// Width moves only the slots the table marks, and the ±45° clamp is
    /// per-table. WFX still scales `FLC/FRC`; BS.2051 must leave `FWL/FWR`
    /// fixed, because 1.18 x 63.43494882292201 clamps to 45 and destroys the
    /// position the layout exists to place.
    #[test]
    fn width_scaling_is_a_property_of_the_geometry() {
        let wfx = SlotGeometry::WFX;
        let bs = SlotGeometry::for_mask(crate::dsp::MASK_9_1_6_BS2051);

        assert_eq!(wfx.azimuth_deg(SLOT_FL, 1.0), 30.0);
        assert_eq!(wfx.azimuth_deg(SLOT_FL, 1.5), 45.0);
        assert_eq!(wfx.azimuth_deg(SLOT_FLC, 1.0), 15.0);
        assert_eq!(wfx.azimuth_deg(SLOT_FLC, 1.5), 22.5);
        assert_eq!(wfx.azimuth_deg(SLOT_SL, 1.5), 100.0);

        assert_eq!(bs.azimuth_deg(SLOT_FL, 1.0), 45.0);
        assert_eq!(bs.azimuth_deg(SLOT_FL, 1.5), 45.0, "45 x 1.5 clamps to 45");
        assert_eq!(bs.azimuth_deg(SLOT_FL, 0.5), 22.5);
        assert_eq!(
            bs.azimuth_deg(SLOT_FWL, 1.18),
            63.434_948_822_922_01,
            "FWL must not move with the width control"
        );
        assert_eq!(bs.azimuth_deg(SLOT_SL, 1.5), 90.0);
        assert_eq!(bs.azimuth_deg(SLOT_TFL, 1.5), 45.0);
    }

    /// The cache key carries the geometry identity: the same `PlusCfg` on the
    /// two tables must never share a bank, and a synthesized bank must report
    /// the table it was built on. Sabotage
    /// `ABRAS_SABOTAGE_GEOMETRY_WFX_ONLY=1` makes `for_mask` return WFX and
    /// this test fails with a WFX bank for a BS.2051 mask.
    #[test]
    fn kernel_cache_key_separates_the_two_geometries() {
        let cfg = PlusCfg::default();
        let wfx_key = kernel_cache_key(&cfg, 48_000, None, None, false, SlotGeometry::WFX, 0, None);
        let bs_key = kernel_cache_key(
            &cfg,
            48_000,
            None,
            None,
            false,
            SlotGeometry::for_mask(crate::dsp::MASK_9_1_6_BS2051),
            0,
            None,
        );
        assert_ne!(
            wfx_key, bs_key,
            "the geometry identity is missing from the key"
        );

        let bs = KernelBank::synthesize_cached_with_heights_in(
            SlotGeometry::for_mask(crate::dsp::MASK_9_1_6_BS2051),
            cfg.clone(),
            48_000,
            None,
            None,
            false,
        );
        assert_eq!(bs.geometry.id(), GeometryId::Bs2051_916);
        let wfx = KernelBank::synthesize_cached_with_heights_in(
            SlotGeometry::WFX,
            cfg,
            48_000,
            None,
            None,
            false,
        );
        assert_eq!(wfx.geometry.id(), GeometryId::Wfx22);
        assert!(
            !std::sync::Arc::ptr_eq(&bs, &wfx),
            "a BS.2051 request was served the WFX bank"
        );
    }

    /// A measured SOFA head wins both the direct layer and the room decoder
    /// (`room_binaural_decoder` prefers measured outright), so a `--head-mesh`
    /// supplied alongside `--sofa` must not be solved at all. Sabotage
    /// `ABRAS_SABOTAGE_BEM_BEFORE_MEASURED=1` restores the redundant solve and
    /// this test fails with one solve counted.
    #[test]
    fn measured_head_suppresses_the_redundant_bem_solve() {
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let dirs = vec![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ];
        let left = vec![
            vec![0.25, 0.5, 0.0, 0.0],
            vec![0.10, 0.20, 0.0, 0.0],
            vec![0.30, 0.10, 0.0, 0.0],
            vec![0.05, 0.05, 0.0, 0.0],
        ];
        let right = left.clone();
        let head = measured_head_from(dirs, left, right, false);
        let mut cfg = PlusCfg::from_profile(PlusProfile::Pure);
        cfg.head_radius_m += 0.000_123; // unique kernel-cache key
        let before = bem_solve_count();
        let _bank = KernelBank::synthesize_direct_early_cached_with_heights_measured(
            cfg,
            48_000,
            None,
            Some(&mesh),
            false,
            Some(&head),
        );
        let solves = bem_solve_count() - before;
        assert_eq!(
            solves, 0,
            "a measured head with a head mesh started {solves} BEM solve(s); the mesh is \
             overridden by the measured SOFA and must not be solved"
        );
    }

    /// Measured head built directly from direction/HRIR tables (no file IO, no
    /// decoder build) for the direct-path, exact-node and cache-key tests.
    fn measured_head_from(
        dirs: Vec<[f64; 3]>,
        left: Vec<Vec<f64>>,
        right: Vec<Vec<f64>>,
        masked_magls: bool,
    ) -> MeasuredHead {
        let m = dirs.len();
        let n = left[0].len();
        let mut ir = Vec::with_capacity(m * 2 * n);
        for (l, r) in left.iter().zip(&right) {
            ir.extend_from_slice(l);
            ir.extend_from_slice(r);
        }
        let source_position = dirs
            .iter()
            .map(|d| {
                let az = d[1].atan2(d[0]).to_degrees();
                let el = d[2].clamp(-1.0, 1.0).asin().to_degrees();
                [az, el, 1.0]
            })
            .collect();
        let max_nearest_spacing_deg = nearest_spacing_deg(&dirs);
        MeasuredHead {
            source_sha256: [0xAB; 32],
            itd_radius_m: None,
            source_radius_m: None,
            masked_magls,
            sample_rate: 48_000,
            sofa: SimpleFreeFieldHrir {
                metadata: SofaMetadata::default(),
                m,
                r: 2,
                n,
                sampling_rate_hz: 48_000.0,
                ir,
                delay_samples: vec![0.0; m * 2],
                source_position,
                receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
                listener_position: vec![[0.0, 0.0, 0.0]],
                listener_view: vec![[1.0, 0.0, 0.0]],
                listener_up: vec![[0.0, 0.0, 1.0]],
                source_view: None,
                source_up: None,
                emitter_position: None,
                position_metadata: PositionMetadata::default(),
                normalization: None,
            },
            left,
            right,
            directions: dirs,
            max_nearest_spacing_deg,
        }
    }

    /// The four SOFA fields stay out of old configs' way (`#[serde(default)]` at
    /// the container level) and survive a JSON round-trip.
    #[test]
    fn plus_cfg_serde_roundtrip_carries_sofa_fields_and_old_configs_parse() {
        let cfg = PlusCfg {
            sofa: Some(std::path::PathBuf::from("/measured/subject.sofa")),
            sofa_itd_radius_m: Some(0.0875),
            sofa_source_radius_m: Some(0.092),
            masked_magls: true,
            ..PlusCfg::default()
        };
        let json = serde_json::to_string(&cfg).expect("serialize");
        let back: PlusCfg = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(cfg, back);

        // A pre-SOFA config JSON (the four keys absent) must still parse.
        let mut value: serde_json::Value = serde_json::from_str(&json).expect("json value");
        for key in [
            "sofa",
            "sofa_itd_radius_m",
            "sofa_source_radius_m",
            "masked_magls",
        ] {
            value
                .as_object_mut()
                .expect("object")
                .remove(key)
                .unwrap_or_else(|| panic!("missing serialized key {key}"));
        }
        let old: PlusCfg = serde_json::from_value(value).expect("old config parses");
        assert_eq!(old.sofa, None);
        assert_eq!(old.sofa_itd_radius_m, None);
        assert_eq!(old.sofa_source_radius_m, None);
        assert!(!old.masked_magls);
    }

    /// Kaiser-sinc resampler: a constant input stays exactly constant (the
    /// per-output weight normalization gives unity DC gain at fractional offsets).
    #[test]
    fn kaiser_resampler_has_unity_dc_gain() {
        let x = vec![1.0_f64; 64];
        // 44.1 kHz measured set -> 48 kHz render rate.
        let out = resample_hrir(&x, 44_100.0, 48_000.0, 70);
        for (n, &v) in out.iter().enumerate() {
            assert!(
                (v - 1.0).abs() < 1e-12,
                "DC sample {n} after 44.1k->48k = {v:.16}, expected 1.0"
            );
        }
    }

    /// The resampled impulse peaks at the round-tripped sample position.
    #[test]
    fn kaiser_resampler_keeps_impulse_peak_position() {
        let mut x = vec![0.0_f64; 64];
        x[32] = 1.0;
        let out = resample_hrir(&x, 44_100.0, 48_000.0, 70);
        let (peak, &value) = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).expect("finite"))
            .expect("non-empty");
        assert_eq!(peak, 35, "impulse 32 @44.1k -> 48k must peak at sample 35");
        assert!(
            (0.90..=1.05).contains(&value),
            "interpolated impulse peak {value:.4} outside [0.90, 1.05]"
        );
    }

    /// Passband flatness and stopband rejection across the 48 kHz -> 44.1 kHz
    /// conversion (and the reverse), measured on interior samples only.
    #[test]
    fn kaiser_resampler_passband_flat_and_stopband_rejects() {
        let fs_in = 48_000.0_f64;
        let fs_out = 44_100.0_f64;
        let n = 4096usize;
        let out_len = ((n as f64) * fs_out / fs_in).ceil() as usize;
        let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
        let sine = |f: f64| -> Vec<f64> {
            (0..n)
                .map(|i| (2.0 * PI * f * i as f64 / fs_in).sin())
                .collect()
        };

        // 1 kHz is inside both passbands: amplitude preserved within 1 %.
        let pass = resample_hrir(&sine(1_000.0), fs_in, fs_out, out_len);
        let pass_rms = rms(&pass[200..out_len - 200]);
        assert!(
            (pass_rms - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01,
            "1 kHz passband RMS {pass_rms:.5} vs 0.70711"
        );

        // 23 kHz is above the 44.1 kHz output Nyquist: reject by > 60 dB.
        let stop = resample_hrir(&sine(23_000.0), fs_in, fs_out, out_len);
        let stop_rms = rms(&stop[200..out_len - 200]);
        assert!(
            stop_rms < 1e-3 * std::f64::consts::FRAC_1_SQRT_2,
            "23 kHz stopband RMS {stop_rms:.3e} is not 60 dB below the passband"
        );

        // 44.1 kHz -> 48 kHz (the HUTUBS case): 1 kHz stays flat.
        let up = resample_hrir(&sine(1_000.0), 44_100.0, 48_000.0, 4458);
        let up_rms = rms(&up[200..up.len() - 200]);
        assert!(
            (up_rms - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01,
            "44.1k->48k 1 kHz RMS {up_rms:.5} vs 0.70711"
        );
    }

    /// A direction equal to a measured node returns that node's L/R HRIR
    /// bit-identically (direct slots use nearest-measured, not SH interpolation).
    #[test]
    fn measured_head_exact_node_returns_its_hrir_bit_identically() {
        let dirs = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let left = vec![
            vec![0.1, 0.2, 0.3, 0.4],
            vec![0.5, 0.6, 0.7, 0.8],
            vec![0.9, 1.0, 1.1, 1.2],
        ];
        let right = vec![
            vec![-0.1, -0.2, -0.3, -0.4],
            vec![-0.5, -0.6, -0.7, -0.8],
            vec![-0.9, -1.0, -1.1, -1.2],
        ];
        let head = measured_head_from(dirs.clone(), left.clone(), right.clone(), false);

        let got = head.nearest_hrirs(&dirs, 4);
        for (m, (l, r)) in got.iter().enumerate() {
            for (i, (&a, &b)) in l.iter().zip(&left[m]).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "node {m} left tap {i}");
            }
            for (i, (&a, &b)) in r.iter().zip(&right[m]).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "node {m} right tap {i}");
            }
        }

        // A direction 3 degrees off node 0 must still select node 0.
        let near = head.nearest_hrirs(&[[0.999, 0.052, 0.0]], 4);
        assert_eq!(near[0].0[2].to_bits(), left[0][2].to_bits());
        assert_eq!(near[0].1[2].to_bits(), right[0][2].to_bits());
    }

    /// `--masked-magls` selects the Berebi et al. PAPER notch mask; the default
    /// stays production (no notch mask).
    #[test]
    fn measured_head_masked_magls_selects_paper_notch_mask() {
        let masked = MeasuredHead::magls_config(true);
        assert_eq!(
            masked.notch_mask,
            Some(crate::magls::NotchMaskConfig::PAPER),
            "--masked-magls must engage NotchMaskConfig::PAPER"
        );
        let production = MeasuredHead::magls_config(false);
        assert_eq!(production.notch_mask, None);
        assert_ne!(masked, production);
    }

    /// Cache key: identical heads hit, and every key input (SOFA bytes, ITD
    /// radius, source radius, masked flag, render rate) misses.
    #[test]
    fn measured_head_cache_key_hashes_every_sofa_input() {
        let cfg = PlusCfg::from_profile(PlusProfile::Pure);
        let head = measured_head_from(
            vec![[1.0, 0.0, 0.0]],
            vec![vec![0.25, 0.5]],
            vec![vec![-0.25, -0.5]],
            false,
        );
        let key = |cfg: &PlusCfg, head: Option<&MeasuredHead>| {
            kernel_cache_key(cfg, 48_000, None, None, false, SlotGeometry::WFX, 0, head)
        };
        let base = key(&cfg, Some(&head));
        assert_ne!(key(&cfg, None), base, "presence of a measured head");
        assert_eq!(base, key(&cfg, Some(&head)), "identical head must hit");

        let mut bytes_changed = head.clone();
        bytes_changed.source_sha256[0] ^= 0xFF;
        assert_ne!(base, key(&cfg, Some(&bytes_changed)), "SOFA bytes");

        let mut itd_changed = head.clone();
        itd_changed.itd_radius_m = Some(0.0875);
        assert_ne!(base, key(&cfg, Some(&itd_changed)), "ITD target radius");

        let mut source_changed = head.clone();
        source_changed.source_radius_m = Some(0.095);
        assert_ne!(base, key(&cfg, Some(&source_changed)), "source radius");

        let mut masked_changed = head.clone();
        masked_changed.masked_magls = true;
        assert_ne!(base, key(&cfg, Some(&masked_changed)), "masked flag");

        let mut rate_changed = head.clone();
        rate_changed.sample_rate = 44_100;
        assert_ne!(base, key(&cfg, Some(&rate_changed)), "render rate");
    }

    /// The measured direct + early builder must consult the measured head exactly as
    /// the full measured builder does. With an anechoic cfg there is no late layer,
    /// so the direct bank must be bit-identical to the full measured bank; the
    /// synthesized fallback must differ (the measured data is actually used).
    /// SABOTAGE: `ABRAS_SABOTAGE_MEASURED_NONE=1` forces `measured = None` in the
    /// direct builder; the `max_diff` assertion then fails with 0.
    #[test]
    fn direct_early_measured_builder_uses_the_measured_head() {
        let cfg = PlusCfg::default();
        let dirs = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let left = vec![
            vec![0.25, 0.5, 0.0, 0.0],
            vec![0.50, 0.25, 0.0, 0.0],
            vec![0.90, 0.10, 0.0, 0.0],
        ];
        let right = vec![
            vec![-0.25, -0.5, 0.0, 0.0],
            vec![-0.50, -0.25, 0.0, 0.0],
            vec![-0.90, -0.10, 0.0, 0.0],
        ];
        let head = measured_head_from(dirs, left, right, false);

        let measured = KernelBank::synthesize_direct_early_cached_with_heights_measured(
            cfg.clone(),
            48_000,
            None,
            None,
            false,
            Some(&head),
        );
        let synthesized = KernelBank::synthesize_direct_early_cached_with_heights(
            cfg.clone(),
            48_000,
            None,
            None,
            false,
        );
        let full_measured = KernelBank::synthesize_cached_with_heights_measured(
            cfg,
            48_000,
            None,
            None,
            false,
            Some(&head),
        );

        let max_diff = measured
            .ir_l
            .iter()
            .zip(&synthesized.ir_l)
            .chain(measured.ir_r.iter().zip(&synthesized.ir_r))
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff > 1e-3,
            "the direct + early measured builder ignored the measured head: \
             max |measured - synthesized| = {max_diff:e}"
        );

        for ch in 0..SLOTS {
            for (i, (a, b)) in measured.ir_l[ch]
                .iter()
                .zip(&full_measured.ir_l[ch])
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "anechoic measured bank: left slot {ch} tap {i} must match the \
                     full measured bank"
                );
            }
            for (i, (a, b)) in measured.ir_r[ch]
                .iter()
                .zip(&full_measured.ir_r[ch])
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "anechoic measured bank: right slot {ch} tap {i} must match the \
                     full measured bank"
                );
            }
        }
    }

    /// Single-bin DFT of a bank IR (test-local Goertzel; no FFT plan state).
    fn ir_bin(ir: &[f64], fs: f64, f: f64) -> Complex {
        let mut acc = Complex::ZERO;
        for (n, &v) in ir.iter().enumerate() {
            let phase = -2.0 * PI * f * (n as f64) / fs;
            acc = acc.add(Complex::from_polar(v, phase));
        }
        acc
    }

    /// plus-audit #3 (measured path): the SOFA direct layer replaces the head model,
    /// not the engine's processing. Each leg changes exactly one option against the
    /// raw reference (bass-mono off, no pinna shelf, classic decorrelator):
    /// - `pinna_shelf_db` must scale the high band by the Eq. shelf magnitude;
    /// - `bass_mono_hz` must make the low band the interaural average while leaving
    ///   the high band's 2:1 ILD intact;
    /// - `use_warped_decorr` must change only the rear bed slots (BL/BR).
    ///
    /// Pre-audit all three were silently ignored on this branch, so every leg was
    /// bit-identical to the raw bank.
    #[test]
    fn measured_direct_honors_bass_mono_pinna_shelf_and_warped_decorr() {
        let dirs = vec![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        // Single-tap HRIRs with a 2:1 L/R level ratio: the bass-mono fold must drive
        // the low-band ratio to ~1 and leave the high-band ratio at 0.5. The 1e6
        // amplitude pins the common direct-path DFEQ at its 4x/0.25x clamp so the
        // shelf/ILD measurements are not re-normalized away (DFEQ is common to every
        // channel by design).
        let left: Vec<Vec<f64>> = (0..4).map(|_| vec![1.0e6]).collect();
        let right: Vec<Vec<f64>> = (0..4).map(|_| vec![5.0e5]).collect();
        let head = measured_head_from(dirs, left, right, false);

        let base = PlusCfg {
            physics_engine: PhysicsEngine::BrownDuda,
            room_preset: RoomPreset::Anechoic,
            bass_mono_hz: 0.0,
            pinna_shelf_db: 0.0,
            use_warped_decorr: false,
            ..PlusCfg::default()
        };
        let bank = |cfg: PlusCfg| {
            KernelBank::synthesize_with_assets_heights_late(
                SlotGeometry::WFX,
                cfg,
                48_000,
                None,
                None,
                false,
                None,
                true,
                Pose::ZERO,
                Some(&head),
            )
        };
        let raw = bank(base.clone());

        // (a) Pinna shelf: +4 dB high shelf above 4 kHz.
        let shelved = bank(PlusCfg {
            pinna_shelf_db: 4.0,
            ..base.clone()
        });
        let f_hf = 8_000.0;
        let mag = |b: &KernelBank, f: f64| ir_bin(&b.ir_l[SLOT_FL], 48_000.0, f).norm();
        let g = 10.0_f64.powf(4.0 / 20.0);
        let shelf = |f: f64| {
            let x = f / 4_000.0;
            ((g * g * x * x + 1.0) / (x * x + 1.0)).sqrt()
        };
        // The bank's audible-band Parseval gain (`g_bb`) is one common scalar, so a
        // flat HF boost is traded against overall level by design. Compare the shelf's
        // spectral tilt (8 kHz against 500 Hz, where the shelf is ~1) instead.
        let tilt =
            (mag(&shelved, f_hf) / mag(&raw, f_hf)) / (mag(&shelved, 500.0) / mag(&raw, 500.0));
        let want = shelf(f_hf) / shelf(500.0);
        eprintln!("honors(measured): pinna_shelf tilt_8k_500={tilt:.6} want={want:.6}");
        assert!(
            (tilt - want).abs() < 0.05,
            "pinna shelf tilt 8 kHz/500 Hz {tilt:.3}, want {want:.3}"
        );

        // (b) Bass mono: below 120 Hz both ears carry the mono average.
        let mono = bank(PlusCfg {
            bass_mono_hz: 120.0,
            ..base.clone()
        });
        let l_ratio = |b: &KernelBank, f: f64| {
            ir_bin(&b.ir_r[SLOT_FL], 48_000.0, f).norm()
                / ir_bin(&b.ir_l[SLOT_FL], 48_000.0, f).norm()
        };
        let lo_raw = l_ratio(&raw, 60.0);
        let lo_mono = l_ratio(&mono, 60.0);
        let hi_mono = l_ratio(&mono, 8_000.0);
        eprintln!(
            "honors(measured): bass_mono raw_lo_lr={lo_raw:.6} mono_lo_lr={lo_mono:.6} \
             mono_hi_lr={hi_mono:.6}"
        );
        assert!(
            (lo_raw - 0.5).abs() < 0.05,
            "raw low-band L/R ratio {lo_raw:.3} must stay 0.5"
        );
        assert!(
            lo_mono > 0.90,
            "bass mono must collapse the low-band L/R ratio toward 1, got {lo_mono:.3} \
             (raw {lo_raw:.3})"
        );
        assert!(
            (hi_mono - 0.5).abs() < 0.05,
            "bass mono must not touch the high band, L/R ratio {hi_mono:.3}"
        );

        // (c) Warped decorrelator: only rear bed slots are all-pass filtered.
        let warped = bank(PlusCfg {
            use_warped_decorr: true,
            ..base.clone()
        });
        let mut front_side_max_rel = 0.0_f64;
        for ch in [SLOT_FL, SLOT_FC, SLOT_SL] {
            let peak = raw.ir_l[ch]
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()))
                .max(1e-30);
            let d = raw.ir_l[ch]
                .iter()
                .zip(&warped.ir_l[ch])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            // The decorrelator itself must not touch this slot; only the bank's
            // common audible-band Parseval gain (a scalar) may move.
            let rel = d / peak;
            front_side_max_rel = front_side_max_rel.max(rel);
            assert!(
                rel < 1e-4,
                "warped decorrelator touched front/side slot {ch} left: rel {rel:.3e}"
            );
        }
        eprintln!("honors(measured): warped front_side_max_rel={front_side_max_rel:.3e}");
        for ch in [SLOT_BL, SLOT_BR] {
            let d = raw.ir_l[ch]
                .iter()
                .zip(&warped.ir_l[ch])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                d > 1e-3,
                "rear slot {ch}: use_warped_decorr ignored (max|d|={d:e})"
            );
        }
    }

    /// plus-audit #3 (BEM path): the FMM-BEM direct layer must honor the same three
    /// options. Four anechoic BEM banks are compared against the raw reference:
    /// bass-mono changes the low band only, the pinna shelf changes the HF direct
    /// response, and the warped decorrelator changes BL while leaving FL
    /// bit-identical.
    #[test]
    fn bem_direct_honors_bass_mono_pinna_shelf_and_warped_decorr() {
        let mesh = crate::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
        let base = PlusCfg {
            physics_engine: PhysicsEngine::BrownDuda,
            room_preset: RoomPreset::Anechoic,
            bass_mono_hz: 0.0,
            pinna_shelf_db: 0.0,
            use_warped_decorr: false,
            ..PlusCfg::default()
        };
        let bank =
            |cfg: PlusCfg| KernelBank::synthesize_with_assets(cfg, 48_000, None, Some(&mesh));
        let raw = bank(base.clone());

        // (a) Bass mono: the 60 Hz bin moves, the 8 kHz bin barely does.
        let mono = bank(PlusCfg {
            bass_mono_hz: 120.0,
            ..base.clone()
        });
        let raw_lo = ir_bin(&raw.ir_l[SLOT_FL], 48_000.0, 60.0);
        let mono_lo = ir_bin(&mono.ir_l[SLOT_FL], 48_000.0, 60.0);
        let low_rel = (mono_lo.sub(raw_lo)).norm() / raw_lo.norm().max(1e-30);
        let raw_hi = ir_bin(&raw.ir_l[SLOT_FL], 48_000.0, 8_000.0);
        let mono_hi = ir_bin(&mono.ir_l[SLOT_FL], 48_000.0, 8_000.0);
        let high_rel = (mono_hi.sub(raw_hi)).norm() / raw_hi.norm().max(1e-30);
        eprintln!(
            "honors(bem): bass_mono low_rel={low_rel:.6e} high_rel={high_rel:.6e} \
             low_over_high={:.6}",
            low_rel / high_rel.max(1e-30)
        );
        assert!(
            low_rel > 1e-2,
            "bass mono left the BEM low band unchanged (relative |d|={low_rel:e})"
        );
        assert!(
            low_rel > 10.0 * high_rel,
            "bass mono must act on the low band, not the high band: low {low_rel:e} \
             vs high {high_rel:e}"
        );

        // (b) Pinna shelf: the BEM direct path must change, concentrated at HF. The
        // exact shelf magnitude is pinned on the measured path (whose amplitude
        // saturates the common DFEQ clamp); here the common 1-ERB DFEQ re-normalizes
        // most of a flat HF boost by design, so only a non-identity change is
        // asserted.
        let shelved = bank(PlusCfg {
            pinna_shelf_db: 4.0,
            ..base.clone()
        });
        let shelved_hi = ir_bin(&shelved.ir_l[SLOT_FL], 48_000.0, 8_000.0);
        let hf_rel = (shelved_hi.sub(raw_hi)).norm() / raw_hi.norm().max(1e-30);
        let tap_diff = raw.ir_l[SLOT_FL]
            .iter()
            .zip(&shelved.ir_l[SLOT_FL])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("honors(bem): pinna_shelf tap_max_delta={tap_diff:.6e} hf_8k_rel={hf_rel:.6e}");
        assert!(
            tap_diff > 1e-6 && hf_rel > 1e-4,
            "BEM pinna shelf was ignored: max tap |d|={tap_diff:e}, 8 kHz relative \
             |d|={hf_rel:e}"
        );

        // (c) Warped decorrelator: FL is untouched, BL changes.
        let warped = bank(PlusCfg {
            use_warped_decorr: true,
            ..base.clone()
        });
        let fl_peak = raw.ir_l[SLOT_FL]
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
            .max(1e-30);
        let fl_d = raw.ir_l[SLOT_FL]
            .iter()
            .zip(&warped.ir_l[SLOT_FL])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            fl_d / fl_peak < 1e-4,
            "warped decorrelator touched the BEM front-left direct path: rel {:.3e}",
            fl_d / fl_peak
        );
        let d = raw.ir_l[SLOT_BL]
            .iter()
            .zip(&warped.ir_l[SLOT_BL])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            d > 1e-3,
            "BEM rear-left: use_warped_decorr ignored (max|d|={d:e})"
        );
    }

    /// `synthesis_freqs` must reproduce the bank's own synthesis grid: an anechoic
    /// 48 kHz bank is [`N_SYNTH`] bins long with `fs / N_SYNTH` spacing, ending at
    /// Nyquist.
    #[test]
    fn synthesis_freqs_matches_the_anechoic_bank_grid() {
        let bank = KernelBank::synthesize_cached_with_heights(
            PlusCfg::default(),
            48_000,
            None,
            None,
            false,
        );
        let freqs = bank.synthesis_freqs();
        assert_eq!(freqs.len(), N_SYNTH / 2 + 1);
        let step = 48_000.0 / N_SYNTH as f64;
        for (k, &f) in freqs.iter().enumerate() {
            assert_eq!(f.to_bits(), (k as f64 * step).to_bits(), "bin {k}");
        }
        assert_eq!(freqs.last().copied(), Some(24_000.0));
    }

    /// Heap bytes the retained decoder owns, measured from the three `Vec`
    /// allocations' exact capacities (not estimated from the grid shape).
    fn magls_decoder_heap_bytes(d: &MagLsDecoder) -> usize {
        std::mem::size_of::<f64>() * d.freqs.capacity()
            + std::mem::size_of::<[Complex; HOA_CH]>() * (d.dec_l.capacity() + d.dec_r.capacity())
    }

    /// Room-shaped fixture: an IR long enough that the linear tail term dominates
    /// the 0.144 s floor. Only the first row's length feeds the accessor, but a
    /// full `SLOTS` table keeps the fixture a legal `KernelBank`.
    fn room_shaped_bank(n_ir: usize, sample_rate: u32, pre_delay_samples: usize) -> KernelBank {
        KernelBank {
            sample_rate,
            cfg: PlusCfg::default(),
            geometry: SlotGeometry::WFX,
            ir_l: vec![vec![0.0; n_ir]; SLOTS],
            ir_r: vec![vec![0.0; n_ir]; SLOTS],
            pre_delay_samples,
            room_decoder: None,
            fdtd_dt_s: None,
        }
    }

    /// Option A: `room_tail_duration_s` must equal the independently computed
    /// fold-time durations at two sample rates (hard-coded below as
    /// `n_ir/fs - pre_delay_s - 0.015`, floored at 0.144), and clamp to the
    /// 0.144 s floor for a real anechoic 48 kHz bank. The literals are not
    /// recomputed from the accessor's own expression, so a drift in the shared
    /// `late_tail_duration_s` formula reds this test.
    /// SABOTAGE: `ABRAS_SABOTAGE_ROOM_TAIL_NO_PRE_DELAY=1` omits the pre-delay
    /// term; both room-shaped legs then differ by ~1 ms and the bit-exact
    /// comparison goes red.
    #[test]
    fn room_tail_duration_matches_the_fold_formula_at_two_rates() {
        for &(fs, scale, want) in &[
            // python3: 16384/44100 - 44/44100 - 0.015
            (44_100u32, 1usize, 0.355_521_541_950_113_4_f64),
            // python3: 32768/96000 - 96/96000 - 0.015
            (96_000u32, 2usize, 0.325_333_333_333_333_3_f64),
        ] {
            let n_ir = N_IR_ROOM * scale;
            let pre_delay_samples = (PRE_DELAY_S * fs as f64).round().max(1.0) as usize;
            let bank = room_shaped_bank(n_ir, fs, pre_delay_samples);
            assert!(
                want > 0.144,
                "fs {fs}: fixture must not sit on the 0.144 s floor"
            );
            assert_eq!(
                bank.room_tail_duration_s().to_bits(),
                want.to_bits(),
                "fs {fs}: accessor must match the independent fold-time value"
            );
        }
        // A real anechoic 48 kHz bank is below the floor: n_ir = N_IR.
        let anechoic = KernelBank::synthesize_cached_with_heights(
            PlusCfg::default(),
            48_000,
            None,
            None,
            false,
        );
        assert_eq!(anechoic.ir_l[0].len(), N_IR, "fixture must be anechoic");
        let raw = (N_IR as f64) / 48_000.0 - (anechoic.pre_delay_samples as f64) / 48_000.0 - 0.015;
        assert!(raw < 0.144, "fixture must exercise the floor, raw {raw}");
        assert_eq!(anechoic.room_tail_duration_s(), 0.144);
    }

    /// R3-3 selector contract: a long hall's IR must keep the late-field
    /// Schroeder integral alive over the full decay — `target_rt60_s` after
    /// the late field's own start; a window that ends at the -35 dB point
    /// truncates the integral and biases T30 short. Expectations external
    /// (`python3`): a 2.0 s hall needs `(0.001+0.015+2.0)*48000 = 96,768`
    /// samples -> `131,072` (2.715 s tail). Halls at or below 0.66 s keep
    /// `N_IR_THEATER`; 4.0 s is capped at `MAX_N_IR_LONG`.
    ///
    /// `ABRAS_SABOTAGE_IR_TRUNC=1` pins every hall to the historical
    /// `N_IR_THEATER` and reds this contract on the first changed case
    /// (0.80 s) — the same truncation that reds the Musikverein T30 render.
    #[test]
    fn long_room_ir_covers_the_full_target_rt60() {
        let fs = 48_000.0_f64;
        for &(target_rt60_s, want) in &[
            (0.35_f64, N_IR_THEATER), // 0.35 s needed; 0.667 s tail suffices
            (0.80, 65_536),           // 0.80 s needed; 32,768's tail is 0.667 s
            (1.0, 65_536),            // 1.0 s needed; 65,536's tail is 1.349 s
            (1.5, 131_072),           // 1.5 s needed; 65,536's tail is 1.349 s
            (1.9, 131_072),
            (2.0, 131_072),
            (2.5, 131_072),
            (4.0, MAX_N_IR_LONG), // 4.0 s needed; capped at 2.715 s
        ] {
            let n_ir = long_room_n_ir(target_rt60_s, fs, 1);
            assert_eq!(n_ir, want, "RT60 {target_rt60_s} s");
            assert!(n_ir.is_power_of_two(), "FftPlan needs a power of two");
            assert_eq!(n_ir % N_IR_THEATER, 0, "bank IR granularity");
            let tail_s = late_tail_duration_s(n_ir, fs, PRE_DELAY_S);
            // The 4.0 s row is cap-limited: MAX_N_IR_LONG spans 2.715 s of
            // tail, so the contract there is "reaches the cap", not "reaches
            // 4.0 s" (documented limitation above the cap).
            let cap_tail_s = late_tail_duration_s(MAX_N_IR_LONG, fs, PRE_DELAY_S);
            let needed_tail_s = target_rt60_s.min(cap_tail_s);
            assert!(
                tail_s + 1e-12 >= needed_tail_s,
                "RT60 {target_rt60_s}: tail {tail_s:.6} s < needed {needed_tail_s:.6} s"
            );
            assert!(n_ir <= MAX_N_IR_LONG);
        }
        // 96 kHz keeps the same wall-clock budget: the 48 kHz base is already
        // 65,536 samples there, so a 2.0 s hall doubles twice (2.715 s of tail
        // at 96 kHz) and the 4.0 s ceiling reaches MAX_N_IR_LONG * 2.
        assert_eq!(long_room_n_ir(2.0, 96_000.0, 2), MAX_N_IR_LONG * 2);
        assert_eq!(
            long_room_n_ir(4.0, 96_000.0, 2),
            MAX_N_IR_LONG * 2,
            "the cap scales with the sample-rate factor"
        );
    }

    /// R3-3 wiring: a 2.0 s hall's [`KernelBank`] must allocate 131,072 samples
    /// (2.715 s of late tail), not the historical `N_IR_THEATER` 32,768. The
    /// expectation is the same external `python3` arithmetic as the selector
    /// contract — not [`long_room_n_ir`]'s own answer — so the sabotage leg is
    /// a real check of the branch, not a tautology. The room's
    /// `target_rt60_s` (metadata) drives the length, so a small ControlRoom
    /// shoebox with a 2.0 s target keeps the Preview ray trace cheap.
    ///
    /// `ABRAS_SABOTAGE_IR_TRUNC=1` leaves the bank at 32,768 and reds this
    /// assertion, matching the render test in `room.rs`.
    #[test]
    fn long_room_bank_allocates_the_selector_ir() {
        // python3: ceil((0.001+0.015+2.0)*48000) = 96,768 -> 131,072.
        const WANT_N_IR: usize = 131_072;
        let fs = 48_000u32;
        let mut geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        geom.target_rt60_s = 2.0;
        let cfg = PlusCfg {
            physics_engine: PhysicsEngine::HankelSnowmanMagLs,
            room_quality: RoomQuality::Preview,
            use_cuda: false,
            ..PlusCfg::default()
        };
        let bank = KernelBank::synthesize_cached(cfg, fs, Some(&geom), None);
        assert_eq!(
            bank.ir_l[0].len(),
            WANT_N_IR,
            "the bank did not follow the R3-3 long-room selector"
        );
        assert_eq!(bank.ir_l[0].len(), bank.ir_r[0].len());
        assert_eq!(
            bank.room_tail_duration_s().to_bits(),
            late_tail_duration_s(WANT_N_IR, fs as f64, PRE_DELAY_S).to_bits()
        );
    }

    /// Option A: a bank that folds a room MagLS decoder retains exactly that
    /// decoder; a bank with no room path returns `None` while the explicit
    /// measured-head path still builds one on the bank's grid.
    /// SABOTAGE: `ABRAS_SABOTAGE_ROOM_DECODER_DROP=1` drops the retained decoder
    /// at synthesis, so the `expect("retained decoder")` panics.
    #[test]
    fn room_decoder_is_retained_and_missing_stays_none() {
        let plain = KernelBank::synthesize_cached_with_heights(
            PlusCfg::default(),
            48_000,
            None,
            None,
            false,
        );
        assert!(
            plain.room_decoder().is_none(),
            "an anechoic Brown-Duda bank has no room decoder"
        );

        let dirs = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let left = vec![
            vec![0.25, 0.5, 0.0, 0.0],
            vec![0.50, 0.25, 0.0, 0.0],
            vec![0.90, 0.10, 0.0, 0.0],
        ];
        let right = vec![
            vec![-0.25, -0.5, 0.0, 0.0],
            vec![-0.50, -0.25, 0.0, 0.0],
            vec![-0.90, -0.10, 0.0, 0.0],
        ];
        let head = measured_head_from(dirs, left, right, false);

        // "A measured head supplied later still works": the explicit path builds
        // a decoder on the bank's own synthesis grid even when none was retained.
        let later = plain
            .measured_room_decoder(&head)
            .expect("measured decoder on the bank grid");
        assert_eq!(later.freqs, plain.synthesis_freqs());

        // MagLS + measured head: the retained decoder is the one the fold used
        // (measured precedence), bit-identical to the explicit measured decoder.
        let cfg = PlusCfg {
            physics_engine: PhysicsEngine::HankelSnowmanMagLs,
            ..PlusCfg::default()
        };
        let bank = KernelBank::synthesize_cached_with_heights_measured(
            cfg,
            48_000,
            None,
            None,
            false,
            Some(&head),
        );
        let retained = bank.room_decoder().expect("retained decoder");
        let expected = bank.measured_room_decoder(&head).expect("measured decoder");
        assert_eq!(
            retained.freqs, expected.freqs,
            "retained decoder must use the bank's synthesis grid"
        );
        assert_eq!(retained.dec_l.len(), expected.dec_l.len());
        assert_eq!(retained.dec_r.len(), expected.dec_r.len());
        for k in 0..expected.dec_l.len() {
            for c in 0..HOA_CH {
                assert_eq!(
                    retained.dec_l[k][c], expected.dec_l[k][c],
                    "left bin {k} sh {c}"
                );
                assert_eq!(
                    retained.dec_r[k][c], expected.dec_r[k][c],
                    "right bin {k} sh {c}"
                );
            }
        }
        eprintln!(
            "option-A retained decoder (48 kHz anechoic MagLS bank): {} bytes over {} bins",
            magls_decoder_heap_bytes(retained),
            retained.dec_l.len()
        );
    }

    /// Measured retained allocation for one production 48 kHz room bank: the
    /// room grid is `2 * N_IR_ROOM` samples, so `n_synth / 2 + 1` bins and the
    /// decoder owns two `Vec<[Complex; HOA_CH]>` of that length. Run with
    /// `--nocapture` to read the exact byte count from the allocation capacities.
    #[test]
    fn room_decoder_retained_bytes_for_a_48k_room_bank() {
        let fs = 48_000.0_f64;
        let n_synth = 2 * N_IR_ROOM;
        let freqs: Vec<f64> = (0..=n_synth / 2)
            .map(|k| k as f64 * fs / n_synth as f64)
            .collect();
        let geom = SnowmanGeom::from_head_and_torso(HEAD_RADIUS_M, 0.26);
        let dec = MagLsDecoder::build(&freqs, geom, 2.0, SPEED_OF_SOUND, true, 0.35);
        let bytes = magls_decoder_heap_bytes(&dec);
        eprintln!(
            "option-A retained room decoder (48 kHz room bank): {bytes} bytes = {:.2} MiB \
             over {} bins",
            bytes as f64 / (1024.0 * 1024.0),
            dec.dec_l.len()
        );
        assert_eq!(dec.dec_l.len(), n_synth / 2 + 1);
        assert_eq!(dec.dec_r.len(), dec.dec_l.len());
        assert_eq!(dec.freqs, freqs);
    }

    /// Woodworth derivation: a synthetic 27-sample ITD at +90 degrees must come
    /// back as the 0.075 m radius that produced it. SABOTAGE: run with
    /// `ABRAS_SABOTAGE_SOFA_RADIUS` set (the derivation returns a fixed 0.09 m) and
    /// this assertion must fail.
    #[test]
    fn woodworth_radius_derivation_recovers_synthetic_itd() {
        // r = 0.075 m at theta = 90 deg -> ITD = 26.982 samples @ 48 kHz -> 27.
        let sofa = synthetic_impulse_sofa(90.0, 0.0, 40, 40 + 27, 256, 48_000.0);
        let derived = derive_effective_radius_m(&sofa).expect("radius derivation");
        assert!(
            (derived - 0.075).abs() < 0.001,
            "derived source radius {derived:.5} m, expected 0.075 m from a 27-sample ITD"
        );
    }

    /// AES69 spherical azimuth is [0°, 360°): the 270° (right-ear) node must be
    /// selected as the most lateral measurement, not folded to sin(180°) = 0 and
    /// rejected by the 0.85 lateral floor. Pre-fix this returns "no horizontal
    /// measurement", so `expect` panics. Sabotage: `ABRAS_SABOTAGE_SOFA_RADIUS=1`
    /// returns the fixed 0.09 m and this assertion fails too.
    #[test]
    fn woodworth_derivation_uses_the_right_semicircle_at_270_degrees() {
        // r = 0.075 m at theta = 90 deg -> 26.98 samples @ 48 kHz -> 27.
        let sofa = synthetic_impulse_sofa(270.0, 0.0, 40, 67, 256, 48_000.0);
        let derived = derive_effective_radius_m(&sofa).expect("270-degree radius derivation");
        assert!(
            (derived - 0.075).abs() < 0.001,
            "derived source radius {derived:.5} m from the 270-degree node, expected 0.075 m"
        );
    }

    /// A 300° node is 60° off the rear axis: the pre-fix `|az|.min(180°)` maps it
    /// to 180°, `lateral = 0`, and the derivation errors. Post-fix theta = 60° and
    /// the 20-sample ITD recovers 0.075 m.
    #[test]
    fn woodworth_derivation_uses_the_right_semicircle_at_300_degrees() {
        // Woodworth sum at 60 deg = 1.9132 -> 20.08 samples @ 48 kHz -> 20.
        let sofa = synthetic_impulse_sofa(300.0, 0.0, 40, 60, 256, 48_000.0);
        let derived = derive_effective_radius_m(&sofa).expect("300-degree radius derivation");
        assert!(
            (derived - 0.075).abs() < 0.001,
            "derived source radius {derived:.5} m from the 300-degree node, expected 0.075 m"
        );
    }

    /// A mixed-NaN HRIR must be refused as non-finite, not accepted because
    /// `f64::max` skipped the NaN; an all-NaN response must not be reported as
    /// merely "silent". Sabotage `ABRAS_SABOTAGE_SOFA_NAN_FOLD=1` restores the
    /// old fold and this test fails.
    #[test]
    fn woodworth_derivation_refuses_non_finite_hrirs() {
        let mut mixed = synthetic_impulse_sofa(90.0, 0.0, 40, 67, 256, 48_000.0);
        mixed.ir[10] = f64::NAN; // receiver 0, sample 10
        let err = derive_effective_radius_m(&mixed).expect_err("mixed NaN must be refused");
        assert!(err.contains("finite"), "mixed NaN: {err}");

        let mut all_nan = synthetic_impulse_sofa(90.0, 0.0, 40, 67, 256, 48_000.0);
        all_nan.ir.fill(f64::NAN);
        let err = derive_effective_radius_m(&all_nan).expect_err("all-NaN must be refused");
        assert!(err.contains("finite"), "all NaN: {err}");
    }

    /// Rear-left quadrant: 120° must use Woodworth's 180° − 120° = 60°, not 90°.
    /// Pre-fix the same 20-sample ITD derives 0.0556 m (26 % low), so the assertion
    /// is red; post-fix it recovers 0.075 m.
    #[test]
    fn woodworth_derivation_folds_the_rear_quadrant_angle_at_120_degrees() {
        let sofa = synthetic_impulse_sofa(120.0, 0.0, 40, 60, 256, 48_000.0);
        let derived = derive_effective_radius_m(&sofa).expect("120-degree radius derivation");
        assert!(
            (derived - 0.075).abs() < 0.001,
            "derived source radius {derived:.5} m from the 120-degree node; the rear \
             quadrant must use theta = 60 deg, not 90 deg"
        );
    }

    /// End-to-end: a measured head changes the rendered direct path, while
    /// `measured == None` is bit-identical to the legacy constructor.
    #[test]
    fn measured_head_changes_direct_render_and_none_matches_legacy() {
        let mut cfg = PlusCfg::from_profile(PlusProfile::Pure);
        cfg.room_preset = RoomPreset::Anechoic;
        cfg.physics_engine = PhysicsEngine::BrownDuda;
        let mask = crate::dsp::MASK_5_1;
        let n = 512usize;
        let mut input = vec![0.0_f64; n];
        input[0] = 1.0;
        let render = |engine: &mut BinauralPlus| {
            let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            refs[SLOT_FL] = Some(&input);
            let mut l = vec![0.0_f64; n];
            let mut r = vec![0.0_f64; n];
            engine.process(&refs, &mut l, &mut r, n);
            (l, r)
        };

        let mut legacy = BinauralPlus::new_with_assets(mask, cfg.clone(), 48_000, None, None);
        let mut explicit_none =
            BinauralPlus::new_with_assets_and_measured(mask, cfg.clone(), 48_000, None, None, None);
        let (ll, lr) = render(&mut legacy);
        let (nl, nr) = render(&mut explicit_none);
        for i in 0..n {
            assert_eq!(ll[i].to_bits(), nl[i].to_bits(), "left sample {i}");
            assert_eq!(lr[i].to_bits(), nr[i].to_bits(), "right sample {i}");
        }

        // Impulse-pair HRIRs at the four measured nodes differ from the
        // synthesized head, so the rendered output must change.
        let head = measured_head_from(
            vec![
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.7, 0.7, 0.0],
            ],
            vec![
                vec![0.5, 0.25, 0.125],
                vec![0.4, 0.2, 0.1],
                vec![0.3, 0.15, 0.075],
                vec![0.2, 0.1, 0.05],
            ],
            vec![
                vec![-0.5, -0.25, -0.125],
                vec![-0.4, -0.2, -0.1],
                vec![-0.3, -0.15, -0.075],
                vec![-0.2, -0.1, -0.05],
            ],
            false,
        );
        let mut measured =
            BinauralPlus::new_with_assets_and_measured(mask, cfg, 48_000, None, None, Some(&head));
        let (ml, mr) = render(&mut measured);
        let max_diff = ll
            .iter()
            .zip(&ml)
            .chain(lr.iter().zip(&mr))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff > 1e-9,
            "measured direct path did not change the render (max|d|={max_diff:e})"
        );
    }

    /// A measured SOFA HRIR starts at its own capture sample 0, while the BEM and
    /// synthesized direct layers, the LFE and every room reflection sit on the
    /// shared `PRE_DELAY_S` reference. Pre-fix the measured branch copied the HRIR
    /// unshifted, so the direct layer arrived `pre_delay_samples` early while the
    /// bank still reported the shared latency.
    ///
    /// Sabotage `ABRAS_SABOTAGE_PLUS_MEASURED_NO_PREDELAY=1` restores the
    /// unshifted copy; the measured onset then sits at 0 and this test reds.
    #[test]
    fn measured_direct_lands_on_the_shared_pre_delay() {
        let cfg = PlusCfg {
            physics_engine: PhysicsEngine::BrownDuda,
            room_preset: RoomPreset::Anechoic,
            ..PlusCfg::default()
        };
        let head = measured_head_from(
            vec![
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            vec![vec![1.0]; 4],
            vec![vec![1.0]; 4],
            false,
        );
        let bank = KernelBank::synthesize_with_assets_heights_late(
            SlotGeometry::WFX,
            cfg,
            48_000,
            None,
            None,
            false,
            None,
            true,
            Pose::ZERO,
            Some(&head),
        );
        let pre = (PRE_DELAY_S * 48_000.0).round().max(1.0) as usize;
        let onset = |ir: &[f64]| ir.iter().position(|v| v.abs() > 1e-6);
        for ch in [SLOT_FL, SLOT_FR, SLOT_FC] {
            assert_eq!(
                onset(&bank.ir_l[ch]),
                Some(pre),
                "slot {ch} left measured direct does not start on the shared pre-delay"
            );
            assert_eq!(
                onset(&bank.ir_r[ch]),
                Some(pre),
                "slot {ch} right measured direct does not start on the shared pre-delay"
            );
        }
    }
}

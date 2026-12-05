//! Hybrid 3D Room Acoustics Engine:
//! - **Layer 1 (> 500 Hz)**: Allen & Berkley (JASA 1979) / Savioja & Svensson (JASA 2015)
//!   3D Image-Source Method (orders 1–3) with octave-band wall absorption & `AtmosphereCfg`
//!   molecular `O₂`/`N₂` air absorption, plus deterministic native Monte Carlo Acoustic
//!   Ray Tracing (orders 4–50, Lambertian / ISO-17497 scattering -> Order-7 HOA -> MagLS).
//! - **Layer 2 (Analytic Edge Diffraction)**: Svensson, Fred & Vanderkooy (JASA 1999)
//!   Biot–Tolstoy–Medwin (BTM) secondary-source edge diffraction.
//! - **Layer 3 (< 500 Hz)**: Hamilton & Bilbao (IEEE/ACM TASLP 2017) 3D Wave-Equation
//!   FDTD PDE solver using **Acoustic Reciprocity** (only 2 runs: L ear & R ear, sampling
//!   all speaker positions simultaneously) with porous bass-trap boundary impedances.
//! - **Late Externalization**: Schlecht & Habets (IEEE/ACM TASLP 2017 & IEEE TSP 2020)
//!   Paraunitary Scattering Feedback Delay Network (exact unit-circle lossless eigenvalue
//!   bounds + `T_60(f)` absorption) + Välimäki, Lehtonen & Takanen (IEEE TASLP 2013)
//!   maximally sparse ternary `{-1, 0, +1}` Velvet Noise late diffusion.

use crate::atmosphere::AtmosphereCfg;
use crate::fft::{Complex, FftPlan};
use crate::hoa::{HOA_CH, MagLsDecoder, eval_sh_order7};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

pub mod datasets;
pub mod decay;
pub mod estimate;
pub mod fdn;

/// Virtual listening room acoustic preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RoomPreset {
    /// Free-field anechoic (no hybrid room reflections; uses direct head/torso diffraction).
    #[default]
    Anechoic,
    /// ITU-R BS.1116 reference mastering control room (`6.0 × 5.0 × 3.0 m`, `RT60 ≈ 0.25 s`,
    /// porous bass traps, rear QRD diffuser, virtual mixing console edge).
    ControlRoom,
    /// Large theatrical reference mixing stage (`12.0 × 9.5 × 5.2 m`, `RT60 ≈ 0.42 s`).
    TheaterStage,
}

impl RoomPreset {
    pub const ALL: [RoomPreset; 3] = [
        RoomPreset::Anechoic,
        RoomPreset::ControlRoom,
        RoomPreset::TheaterStage,
    ];

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "anechoic" | "dry" | "off" | "none" => Ok(Self::Anechoic),
            "control-room" | "control" | "studio" | "bs1116" => Ok(Self::ControlRoom),
            "theater" | "theatre" | "theater-stage" | "cinema" | "stage" => Ok(Self::TheaterStage),
            other => Err(format!(
                "unknown room preset `{other}` (expected: anechoic, control-room, theater)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Anechoic => "anechoic",
            Self::ControlRoom => "control-room",
            Self::TheaterStage => "theater",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Anechoic => "Anechoic",
            Self::ControlRoom => "Control Room (BS.1116)",
            Self::TheaterStage => "Theater Stage",
        }
    }
}

/// Tier-A shoebox preset library (the research notes recorded in the team's
/// working notes, §4).
///
/// The two legacy [`RoomPreset`] rooms are included so one enum addresses the
/// whole library; the nine additional rooms are the measured/shoebox halls and
/// the standard design rooms. Every preset fits the engine's six-plane shoebox
/// geometry and the `1.5..=60 m` dimension validator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShoeboxPreset {
    /// ITU-R BS.1116 mastering control room (legacy [`RoomPreset::ControlRoom`]).
    ControlRoom,
    /// Theatrical reference mixing stage (legacy [`RoomPreset::TheaterStage`]).
    TheaterStage,
    /// Small studio live room, `8.0 × 6.0 × 4.0 m`, design RT `0.45 s`.
    StudioLiveRoom,
    /// Lecture theatre, `15.0 × 10.0 × 6.0 m`, design RT `0.8 s`.
    LectureTheatre,
    /// Cinema dubbing stage, `20.0 × 12.0 × 8.0 m`, design RT `0.5 s`.
    Cinema,
    /// Vienna Musikverein Grosser Saal, shoebox `48.8 × 19.1 × 17.75 m`.
    Musikverein,
    /// Boston Symphony Hall, shoebox `38.1 × 22.9 × 18.6 m`.
    BostonSymphonyHall,
    /// Amsterdam Concertgebouw Grote Zaal, shoebox `44 × 28 × 17 m`.
    Concertgebouw,
    /// London Wigmore Hall. Published plan `22.9 × 12.3 m`; the ceiling is an
    /// elliptic vault `6.7–10.7 m`, so the `10.2 m` shoebox height is the
    /// volume-equivalent flat height `V/(L·W)`. Mid-band target only: the Arup
    /// survey publishes no EDT/G/C80/LF/1−IACC/ITDG.
    WigmoreHall,
    /// New York Carnegie Hall, Isaac Stern Auditorium. Published `V = 24 270 m³`,
    /// `W = 26 m`, `H/W = 0.9`; `H = 23.4 m` and `L = 39.9 m` are derived.
    /// LF/1−IACC/ITDG are not reported by the source.
    CarnegieHall,
    /// Basel Stadtcasino, Musiksaal. Published `V = 10 500 m³`, `W = 21 m`,
    /// `H/W = 0.7`; `H = 14.7 m` and `L = 34.0 m` are derived.
    BaselStadtcasino,
}

impl ShoeboxPreset {
    pub const ALL: [ShoeboxPreset; 11] = [
        Self::ControlRoom,
        Self::TheaterStage,
        Self::StudioLiveRoom,
        Self::LectureTheatre,
        Self::Cinema,
        Self::Musikverein,
        Self::BostonSymphonyHall,
        Self::Concertgebouw,
        Self::WigmoreHall,
        Self::CarnegieHall,
        Self::BaselStadtcasino,
    ];

    pub const HALLS: [ShoeboxPreset; 6] = [
        Self::Musikverein,
        Self::BostonSymphonyHall,
        Self::Concertgebouw,
        Self::WigmoreHall,
        Self::CarnegieHall,
        Self::BaselStadtcasino,
    ];

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "control-room" | "control" | "bs1116" => Ok(Self::ControlRoom),
            "theater" | "theatre" | "theater-stage" | "stage" => Ok(Self::TheaterStage),
            "studio" | "studio-live-room" | "live-room" => Ok(Self::StudioLiveRoom),
            "lecture" | "lecture-theatre" | "lecture-theater" => Ok(Self::LectureTheatre),
            "cinema" | "cinema-dubbing-stage" | "dubbing-stage" => Ok(Self::Cinema),
            "musikverein" | "vienna" | "grosser-saal" => Ok(Self::Musikverein),
            "boston" | "symphony-hall" | "boston-symphony-hall" => Ok(Self::BostonSymphonyHall),
            "concertgebouw" | "amsterdam" | "grote-zaal" => Ok(Self::Concertgebouw),
            "wigmore" | "wigmore-hall" | "london-wigmore" => Ok(Self::WigmoreHall),
            "carnegie" | "carnegie-hall" | "isaac-stern" | "stern-auditorium" => {
                Ok(Self::CarnegieHall)
            }
            "basel" | "stadtcasino" | "basel-stadtcasino" | "musiksaal" => {
                Ok(Self::BaselStadtcasino)
            }
            other => Err(format!(
                "unknown shoebox preset `{other}` (expected: control-room, theater, studio, \
                 lecture, cinema, musikverein, boston, concertgebouw, wigmore, carnegie, basel)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ControlRoom => "control-room",
            Self::TheaterStage => "theater",
            Self::StudioLiveRoom => "studio",
            Self::LectureTheatre => "lecture",
            Self::Cinema => "cinema",
            Self::Musikverein => "musikverein",
            Self::BostonSymphonyHall => "boston",
            Self::Concertgebouw => "concertgebouw",
            Self::WigmoreHall => "wigmore",
            Self::CarnegieHall => "carnegie",
            Self::BaselStadtcasino => "basel",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ControlRoom => "Control Room (BS.1116)",
            Self::TheaterStage => "Theater Stage",
            Self::StudioLiveRoom => "Studio Live Room",
            Self::LectureTheatre => "Lecture Theatre",
            Self::Cinema => "Cinema Dubbing Stage",
            Self::Musikverein => "Vienna Musikverein, Grosser Saal",
            Self::BostonSymphonyHall => "Boston Symphony Hall",
            Self::Concertgebouw => "Amsterdam Concertgebouw, Grote Zaal",
            Self::WigmoreHall => "London Wigmore Hall",
            Self::CarnegieHall => "New York Carnegie Hall, Isaac Stern Auditorium",
            Self::BaselStadtcasino => "Basel Stadtcasino, Musiksaal",
        }
    }

    /// The legacy three-way preset, when one exists.
    pub fn legacy_room_preset(self) -> Option<RoomPreset> {
        match self {
            Self::ControlRoom => Some(RoomPreset::ControlRoom),
            Self::TheaterStage => Some(RoomPreset::TheaterStage),
            _ => None,
        }
    }

    /// Bridge from the legacy UI/CLI enum.
    pub fn from_room_preset(preset: RoomPreset) -> Option<Self> {
        match preset {
            RoomPreset::Anechoic => None,
            RoomPreset::ControlRoom => Some(Self::ControlRoom),
            RoomPreset::TheaterStage => Some(Self::TheaterStage),
        }
    }
}

/// Provenance of a preset's per-band `RT60` target curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Rt60Model {
    /// No per-band curve; only a mid-frequency target (or standard allowance)
    /// is asserted. Used by the legacy control-room and theater-stage presets,
    /// whose bass is owned by the FDTD boundary model.
    #[default]
    MidBandOnly,
    /// Per-band statistical (Eyring) design curve computed from the preset's
    /// material table; the mid-band value is calibrated to the measured or
    /// standard target. Bands below `geometric_bands_from_hz` are `None`
    /// because the FDTD wave solver owns them (research doc §2 method table).
    EyringDesign,
}

/// Documented acoustic targets and preset metadata (research doc §4/§6).
///
/// Values in `rt60_bands_s`, `mid_rt60_s`, `mid_rt60_alt_s`, `mid_edt_s`,
/// `strength_g_db`, `clarity_c80_db`, `bass_lf`, `one_minus_iacc` and
/// `itdg_ms` are transcribed from the research notes recorded in the team's
/// working notes (Beranek 2004 via akuTEK Table 2) where those notes give
/// them; the notes are the source of truth and the preset tests compare
/// against those exact numbers.
///
/// `mid_rt60_s` is the measured occupied value. In akuTEK Table 2 the EDT, G,
/// G125−G and C80 columns are TVr predictors (Barron revised theory), not direct
/// measurements, and `bass_lf` is that table's early lateral energy fraction.
///
/// `rt60_bands_s[i] == None` means the band is not a geometric target: the
/// FDTD wave model owns it below `geometric_bands_from_hz`, and a per-band
/// statistical value would be an unmeasured extrapolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoomAcousticTargets {
    /// Band centres for every per-band array in this struct.
    pub bands_hz: [f64; ROOM_BAND_COUNT],
    /// Per-band geometric RT60 design target (s); `None` below the FDTD handoff.
    pub rt60_bands_s: [Option<f64>; ROOM_BAND_COUNT],
    /// Per-band measured EDT (s), where a source gives it. The research doc
    /// tabulates only the mid-frequency EDT for the three halls.
    pub edt_bands_s: [Option<f64>; ROOM_BAND_COUNT],
    /// Occupied mid-frequency reverberation time `T` (s), the measured target.
    pub mid_rt60_s: f64,
    /// Documented design range `[lo, hi]` (s) when the source gives a range
    /// rather than a measured single value (studio/lecture/cinema).
    pub mid_rt60_range_s: Option<[f64; 2]>,
    /// Alternate documented mid-band RT (e.g. Concertgebouw `2.2 s` occupied
    /// according to the hall, vs Beranek's `2.0 s`).
    pub mid_rt60_alt_s: Option<f64>,
    /// Mid-frequency early decay time `EDT` (s).
    pub mid_edt_s: Option<f64>,
    /// Strength `G` (dB).
    pub strength_g_db: Option<f64>,
    /// Clarity `C80` (dB) at mid frequencies.
    pub clarity_c80_db: Option<f64>,
    /// Beranek early lateral energy fraction `LF` (akuTEK Table 2); despite the
    /// field name this is not a bass ratio.
    pub bass_lf: Option<f64>,
    /// Binaural inter-aural cross-correlation complement `1 - IACC`.
    pub one_minus_iacc: Option<f64>,
    /// Initial time-delay gap (ms).
    pub itdg_ms: Option<f64>,
    /// Acoustic volume (m³) quoted by the source. For the halls this differs
    /// from `L × W × H`; it is metadata, not the geometric volume.
    pub acoustic_volume_m3: Option<f64>,
    /// Lowest octave band whose target is the geometric (ray/ISM) model. The
    /// FDTD wave solver owns the bands below it.
    pub geometric_bands_from_hz: f64,
    /// Explanation of what the per-band curve is (and is not).
    pub model: Rt60Model,
    /// Reference source position `(x, y, z)` for the ISO 3382 geometric checks
    /// (ITDG). Chosen to reproduce the documented ITDG in the shoebox, not a
    /// surveyed stage coordinate.
    pub reference_source_m: Option<[f64; 3]>,
    /// Eyring mid-band fit residual `rt60(1 kHz) - mid_rt60_s` (s), when the
    /// material table was fitted to the mid target (research doc §5 B4).
    pub fit_residual_s: Option<f64>,
    /// Render the published mid-band RT60 declaratively from the design
    /// table's Eyring shape scaled to `mid_rt60_s`. For a preset whose source
    /// publishes only a mid-band value: `rt60_bands_s` stays `None` (no
    /// per-band value is published), while the rendered late field honours the
    /// published mid instead of the ray-traced two-slope decay.
    pub render_mid_declaratively: bool,
    /// Data provenance string.
    pub source: String,
}

impl Default for RoomAcousticTargets {
    fn default() -> Self {
        Self {
            bands_hz: ROOM_BANDS_HZ,
            rt60_bands_s: [None; ROOM_BAND_COUNT],
            edt_bands_s: [None; ROOM_BAND_COUNT],
            mid_rt60_s: 0.25,
            mid_rt60_range_s: None,
            mid_rt60_alt_s: None,
            mid_edt_s: None,
            strength_g_db: None,
            clarity_c80_db: None,
            bass_lf: None,
            one_minus_iacc: None,
            itdg_ms: None,
            acoustic_volume_m3: None,
            geometric_bands_from_hz: 500.0,
            model: Rt60Model::MidBandOnly,
            reference_source_m: None,
            fit_residual_s: None,
            render_mid_declaratively: false,
            source: String::new(),
        }
    }
}

/// Physical simulation fidelity for the 3D Hybrid Room solver (FDTD + Ray Tracing + UPOLA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RoomQuality {
    /// Fast interactive/CI fidelity: 65k-voxel FDTD (500 Hz at 6 PPW in the 6x5x3 m
    /// control room, 275 Hz in the 12x9.5x5.2 m theater) + 2,048 parallel native-tracer rays.
    #[default]
    Preview,
    /// Full mastering production fidelity: 260k-voxel FDTD (670 Hz at 6 PPW in the
    /// control room, 437 Hz in the theater) + 50,000 parallel deterministic native
    /// Monte Carlo rays across all CPU cores. The IR length is set by the room preset's
    /// RT60, not by the quality tier.
    Production,
}

impl RoomQuality {
    pub const ALL: [RoomQuality; 2] = [RoomQuality::Preview, RoomQuality::Production];

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "preview" | "fast" | "draft" => Ok(Self::Preview),
            "production" | "prod" | "full" | "high" | "reference" => Ok(Self::Production),
            other => Err(format!(
                "unknown room quality `{other}` (expected: preview, production)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Preview => "preview",
            Self::Production => "production",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Preview => "Preview (Fast, 2k rays / 65k-voxel FDTD)",
            Self::Production => "Production (50k rays / 260k-voxel FDTD)",
        }
    }
}

/// Deterministic PCG64 (128-bit LCG, XSL-RR 128/64 output) PRNG for bit-exact
/// reproducible Velvet Noise sequences and for the native CPU stochastic ray tracer.
/// (The test-only `RayPcg32` oracle separately mirrors the PCG stream in
/// `raytrace_hoa.cu`; it is not used by the production CPU path.)
#[derive(Debug, Clone, Copy)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    const MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    pub fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: ((stream as u128) << 1) | 1,
        };
        let _ = rng.next_u64();
        rng.state = rng.state.wrapping_add(seed as u128);
        let _ = rng.next_u64();
        rng
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULT).wrapping_add(self.inc);
        let xorshifted = ((old >> 64) ^ old) as u64;
        let rot = (old >> 122) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * INV_2_53
    }
}

/// Finite diffracting wedge / mixing-desk edge for BTM analytic edge diffraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffractionEdge {
    /// Start endpoint `(x, y, z)` in room coordinates (m).
    pub p0: [f64; 3],
    /// End endpoint `(x, y, z)` in room coordinates (m).
    pub p1: [f64; 3],
    /// Exterior wedge angle `theta_w` in radians (e.g. `1.5 * PI` for a 90° desk edge).
    pub wedge_angle_rad: f64,
    /// Optional unit tangent direction lying along wedge face 0 (perpendicular to edge `p1 - p0`).
    /// When omitted, defaults to the horizontal normal perpendicular to the edge (e.g. `+x` tabletop).
    #[serde(default)]
    pub face0_dir: Option<[f64; 3]>,
}

/// Number of octave bands in the ten-band room model (`31.5 Hz` .. `16 kHz`).
pub const ROOM_BAND_COUNT: usize = 10;
/// ISO 266 preferred octave-band centres used by the ten-band room model: the
/// OpenAIR reverberation-time band set (`31.25 Hz` is represented by the ISO
/// octave centre `31.5 Hz`).
pub const ROOM_BANDS_HZ: [f64; ROOM_BAND_COUNT] = [
    31.5, 63.0, 125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 16_000.0,
];
/// Index of the `1 kHz` octave band. The pre-ten-band single-band room paths
/// (`absorption[3]`) evaluate exactly this band.
pub const ROOM_BAND_MID: usize = 5;
/// Octave band whose material absorption sets the frequency-independent FDTD
/// boundary (`125 Hz`, the centre of the modal band the wave solver owns below
/// its ~500 Hz hand-off). The per-band RLC API accepts any band index; this is
/// the default the production constructor uses.
pub const ROOM_BAND_FDTD: usize = 2;

/// Log-frequency (octave) interpolation weight of `band` at `f_hz`.
///
/// This is the piecewise-linear partition basis on the ten-band
/// `log2(f)` grid (the same grid [`band_value_at`] interpolates on): inside the
/// interval between two adjacent band centres, the two bracketing weights sum
/// to exactly `1.0`, and the two edge bands hold full weight outside the covered
/// range. Normalising each interval by its actual width matters because the ISO
/// preferred centres are nominal octaves: `31.5 → 63` is exactly one octave but
/// `63 → 125` is `0.9887` octaves, so unnormalised triangles would sum to
/// `1.007` near 63 Hz and boost that region of the late-tail spectrum.
pub fn octave_band_weight(f_hz: f64, band: usize) -> f64 {
    if band >= ROOM_BAND_COUNT || !f_hz.is_finite() || f_hz <= 0.0 {
        return 0.0;
    }
    if f_hz <= ROOM_BANDS_HZ[0] {
        return if band == 0 { 1.0 } else { 0.0 };
    }
    if f_hz >= ROOM_BANDS_HZ[ROOM_BAND_COUNT - 1] {
        return if band == ROOM_BAND_COUNT - 1 {
            1.0
        } else {
            0.0
        };
    }
    let mut idx = 0usize;
    while idx + 1 < ROOM_BAND_COUNT && f_hz > ROOM_BANDS_HZ[idx + 1] {
        idx += 1;
    }
    let t =
        (f_hz / ROOM_BANDS_HZ[idx]).log2() / (ROOM_BANDS_HZ[idx + 1] / ROOM_BANDS_HZ[idx]).log2();
    if band == idx {
        1.0 - t
    } else if band == idx + 1 {
        t
    } else {
        0.0
    }
}

/// Monotone log-frequency interpolation of a ten-band table.
///
/// Uses Fritsch–Carlson PCHIP in `log10(f)` (see [`crate::pchip`]) rather than
/// piecewise-linear interpolation on the raw `log2(f)` axis. The nominal ISO
/// centres are only *approximately* octave-spaced: `63 → 125 Hz` spans
/// `0.9887` octaves, so an `log2(f)`-un-normalised linear segment approaches
/// `y(63) + 0.9887·(y(125) − y(63))` from the left and restarts at `y(125)` on
/// the right — a step of ~1.1 % of the 63→125 rise at 125 Hz. PCHIP is C¹ and,
/// being shape-preserving, keeps absorption inside `[0.01, 0.99]` and
/// scattering inside `[0, 1]` without overshoot.
#[inline]
fn band_value_at(values: &[f64; ROOM_BAND_COUNT], f_hz: f64) -> f64 {
    if band_value_linear_sabotage() {
        // Pre-PCHIP form: un-normalised log2(f) segment between band centres.
        if !f_hz.is_finite() || f_hz <= 0.0 {
            return values[0];
        }
        if f_hz <= ROOM_BANDS_HZ[0] {
            return values[0];
        }
        if f_hz >= ROOM_BANDS_HZ[ROOM_BAND_COUNT - 1] {
            return values[ROOM_BAND_COUNT - 1];
        }
        let mut idx = 0usize;
        while idx + 1 < ROOM_BAND_COUNT && f_hz > ROOM_BANDS_HZ[idx + 1] {
            idx += 1;
        }
        let t = (f_hz / ROOM_BANDS_HZ[idx]).log2();
        return values[idx] + t * (values[idx + 1] - values[idx]);
    }
    crate::pchip::pchip_eval_fixed(&ROOM_BANDS_HZ, values, f_hz)
}

/// Expand a legacy six-band `[125, 250, 500, 1k, 2k, 4k]` table to ten bands by
/// log-frequency interpolation, holding the 125 Hz value at 31.5/63 Hz and the
/// 4 kHz value at 8/16 kHz. This is the backward-compatibility mapping for
/// `--room-json` files written before the ten-band model.
pub fn bands_six_to_ten(six: &[f64; 6]) -> [f64; ROOM_BAND_COUNT] {
    const SIX_BANDS: [f64; 6] = [125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0];
    std::array::from_fn(|i| {
        let f = ROOM_BANDS_HZ[i];
        if f <= SIX_BANDS[0] {
            six[0]
        } else if f >= SIX_BANDS[5] {
            six[5]
        } else {
            let mut idx = 0usize;
            while idx + 1 < 6 && f > SIX_BANDS[idx + 1] {
                idx += 1;
            }
            let t = (f / SIX_BANDS[idx]).log2();
            six[idx] + t * (six[idx + 1] - six[idx])
        }
    })
}

/// Ten-band octave wall acoustic material (`31.5 Hz` .. `16 kHz`).
///
/// `absorption` is the energy absorption coefficient per octave band and
/// `scattering` the ISO-17497 diffuse-scattering coefficient per band. Both are
/// interpolated in `log2(f)` when a continuously frequency-dependent value is
/// required (image-source taps, per-bin synthesis weights).
///
/// Deserialization accepts the pre-B0 six-band `absorption` array and scalar
/// `scattering` so existing room JSON keeps loading unchanged.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct WallMaterial {
    /// Energy absorption coefficients `alpha in [0.01, 0.99]` at
    /// `[31.5, 63, 125, 250, 500, 1k, 2k, 4k, 8k, 16k] Hz`.
    pub absorption: [f64; ROOM_BAND_COUNT],
    /// ISO-17497 diffuse scattering coefficient `s in [0.0, 1.0]` per band.
    pub scattering: [f64; ROOM_BAND_COUNT],
}

/// Untagged band-table decoder: ten bands (current) or six bands (legacy).
#[derive(Deserialize)]
#[serde(untagged)]
enum BandArrayDe {
    Ten([f64; ROOM_BAND_COUNT]),
    Six([f64; 6]),
}

impl BandArrayDe {
    fn into_ten(self) -> [f64; ROOM_BAND_COUNT] {
        match self {
            Self::Ten(v) => v,
            Self::Six(v) => bands_six_to_ten(&v),
        }
    }
}

/// Untagged scattering decoder: ten bands, six bands, or a legacy scalar.
#[derive(Deserialize)]
#[serde(untagged)]
enum BandSpectrumDe {
    Ten([f64; ROOM_BAND_COUNT]),
    Six([f64; 6]),
    One(f64),
}

impl BandSpectrumDe {
    fn into_ten(self) -> [f64; ROOM_BAND_COUNT] {
        match self {
            Self::Ten(v) => v,
            Self::Six(v) => bands_six_to_ten(&v),
            Self::One(v) => [v; ROOM_BAND_COUNT],
        }
    }
}

fn de_absorption<'de, D>(de: D) -> std::result::Result<[f64; ROOM_BAND_COUNT], D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    Ok(BandArrayDe::deserialize(de)?.into_ten())
}

fn de_scattering<'de, D>(de: D) -> std::result::Result<[f64; ROOM_BAND_COUNT], D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    Ok(BandSpectrumDe::deserialize(de)?.into_ten())
}

#[derive(Deserialize)]
struct WallMaterialDe {
    #[serde(deserialize_with = "de_absorption")]
    absorption: [f64; ROOM_BAND_COUNT],
    #[serde(default, deserialize_with = "de_scattering")]
    scattering: [f64; ROOM_BAND_COUNT],
}

impl<'de> Deserialize<'de> for WallMaterial {
    fn deserialize<D>(de: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = WallMaterialDe::deserialize(de)?;
        Ok(Self {
            absorption: raw.absorption,
            scattering: raw.scattering,
        })
    }
}

impl WallMaterial {
    /// Uniform material across all ten bands (used by the anechoic preset).
    pub const fn uniform(absorption: f64, scattering: f64) -> Self {
        Self {
            absorption: [absorption; ROOM_BAND_COUNT],
            scattering: [scattering; ROOM_BAND_COUNT],
        }
    }

    /// Clamped band absorption `alpha_b in [0.01, 0.99]`.
    #[inline]
    pub fn alpha(&self, band: usize) -> f64 {
        self.absorption[band.min(ROOM_BAND_COUNT - 1)].clamp(0.01, 0.99)
    }

    /// Band energy reflection coefficient `1 - alpha_b`.
    #[inline]
    pub fn refl_energy(&self, band: usize) -> f64 {
        1.0 - self.alpha(band)
    }

    /// Clamped band ISO-17497 scattering coefficient.
    #[inline]
    pub fn scatter(&self, band: usize) -> f64 {
        self.scattering[band.min(ROOM_BAND_COUNT - 1)].clamp(0.0, 1.0)
    }

    /// Amplitude reflection coefficient `sqrt(1 - alpha(f))` log-interpolated
    /// between the ten octave-band absorption values.
    pub fn refl_amp(&self, f_hz: f64) -> f64 {
        (1.0 - band_value_at(&self.absorption, f_hz).clamp(0.01, 0.99)).sqrt()
    }

    /// Diffuse-scattering coefficient interpolated to `f_hz`.
    pub fn scatter_at(&self, f_hz: f64) -> f64 {
        band_value_at(&self.scattering, f_hz).clamp(0.0, 1.0)
    }
}

/// Full 3D room geometry & acoustic material definition (loadable via `--room-json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoomGeometry {
    pub name: String,
    /// Room shoebox dimensions `[Lx, Ly, Lz]` in meters (`x` = front-back, `y` = left-right, `z` = height).
    pub dims_m: [f64; 3],
    /// Listener head center `[x, y, z]` in room coordinates (m).
    pub listener_m: [f64; 3],
    /// Wall materials in order: `[front(+x), back(-x), left(+y), right(-y), floor(-z), ceiling(+z)]`.
    pub walls: [WallMaterial; 6],
    /// Legacy hand-set porous bass-trap normalized boundary admittance
    /// `beta = (1-R)/(1+R)` for `< 500 Hz` FDTD. [`FdtdSolver3d::new`] now
    /// derives the boundary value from the per-surface absorption
    /// ([`Self::effective_bass_admittance`]); this field remains accepted by the
    /// JSON schema and is used by callers that override the solver's
    /// `beta_wall` explicitly.
    pub bass_trap_admittance: f64,
    /// Target reverberation time `RT60` (seconds) at mid frequencies.
    pub target_rt60_s: f64,
    /// Documented per-band / ISO 3382 targets and provenance (research doc §4/§6).
    #[serde(default)]
    pub targets: Option<RoomAcousticTargets>,
    /// Optional finite diffracting edges (mixing console front lip, monitor baffle).
    #[serde(default)]
    pub edges: Vec<DiffractionEdge>,
}

// ---------------------------------------------------------------------------
// Tier-A shoebox material library (design values; research doc §4).
//
// These are *design* octave-band tables, not measured material samples. The
// per-band RT target of every calibrated preset is the Eyring value these
// tables produce, with the mid-band value gated against the measured/standard
// target in the tests. The eight tables cover the surface classes used by the
// Tier-A rooms: plaster, wood panelling, coffered ceiling, occupied seats,
// porous panel, QRD diffuser, wood floor, ceiling cloud, carpet and cinema
// fabric.
// ---------------------------------------------------------------------------

/// Rigid plaster / masonry wall with mild low-frequency panel absorption.
fn mat_plaster() -> WallMaterial {
    WallMaterial {
        absorption: [0.06, 0.06, 0.05, 0.05, 0.05, 0.06, 0.06, 0.05, 0.05, 0.05],
        scattering: [0.05, 0.05, 0.05, 0.05, 0.06, 0.06, 0.07, 0.07, 0.08, 0.08],
    }
}

/// Wood-panelled hall wall.
fn mat_wood_panel() -> WallMaterial {
    WallMaterial {
        absorption: [0.12, 0.11, 0.10, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.14],
        scattering: [0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.24, 0.25, 0.25, 0.24],
    }
}

/// Coffered wood ceiling.
fn mat_coffered_ceiling() -> WallMaterial {
    WallMaterial {
        absorption: [0.15, 0.14, 0.12, 0.10, 0.10, 0.12, 0.14, 0.16, 0.18, 0.18],
        scattering: [0.15, 0.18, 0.22, 0.28, 0.32, 0.35, 0.38, 0.40, 0.40, 0.38],
    }
}

/// Fully occupied upholstered seating (audience), per m² of floor.
fn mat_occupied_seats() -> WallMaterial {
    WallMaterial {
        absorption: [0.65, 0.68, 0.72, 0.80, 0.85, 0.88, 0.90, 0.90, 0.88, 0.84],
        scattering: [0.10, 0.12, 0.15, 0.20, 0.25, 0.28, 0.30, 0.32, 0.32, 0.30],
    }
}

/// Porous broadband studio absorber (front/side walls).
fn mat_acoustic_panel() -> WallMaterial {
    WallMaterial {
        absorption: [0.15, 0.25, 0.40, 0.45, 0.45, 0.45, 0.44, 0.42, 0.38, 0.34],
        scattering: [0.15, 0.20, 0.28, 0.35, 0.40, 0.42, 0.42, 0.40, 0.38, 0.36],
    }
}

/// QRD skyline diffuser (back wall): high ISO-17497 scattering at mid/high bands.
fn mat_qrd_diffuser() -> WallMaterial {
    WallMaterial {
        absorption: [0.05, 0.06, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.14],
        scattering: [0.20, 0.30, 0.55, 0.75, 0.85, 0.88, 0.90, 0.90, 0.88, 0.84],
    }
}

/// Wood floor (empty).
fn mat_wood_floor() -> WallMaterial {
    WallMaterial {
        absorption: [0.03, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.10],
        scattering: [0.05, 0.06, 0.08, 0.12, 0.15, 0.18, 0.20, 0.20, 0.20, 0.18],
    }
}

/// Suspended ceiling cloud.
fn mat_ceiling_cloud() -> WallMaterial {
    WallMaterial {
        absorption: [0.12, 0.22, 0.36, 0.40, 0.42, 0.42, 0.40, 0.38, 0.35, 0.32],
        scattering: [0.10, 0.15, 0.25, 0.32, 0.38, 0.40, 0.40, 0.38, 0.36, 0.34],
    }
}

/// Heavy carpet.
fn mat_carpet() -> WallMaterial {
    WallMaterial {
        absorption: [0.05, 0.08, 0.14, 0.20, 0.26, 0.28, 0.30, 0.30, 0.28, 0.25],
        scattering: [0.05, 0.06, 0.08, 0.12, 0.18, 0.22, 0.25, 0.25, 0.24, 0.22],
    }
}

/// Fabric-covered cinema wall / ceiling treatment. The 1 kHz value is fitted to
/// the Tier-A cinema design target (`0.50 s` in `20 × 12 × 8 m`) together with
/// the carpeted floor; the surrounding bands keep a smooth fabric curve.
fn mat_cinema_fabric() -> WallMaterial {
    WallMaterial {
        absorption: [0.12, 0.18, 0.30, 0.42, 0.48, 0.515, 0.50, 0.46, 0.42, 0.38],
        scattering: [0.10, 0.14, 0.20, 0.28, 0.32, 0.35, 0.35, 0.34, 0.32, 0.30],
    }
}

impl RoomGeometry {
    pub fn from_preset(preset: RoomPreset) -> Self {
        match preset {
            RoomPreset::Anechoic => Self {
                name: "Anechoic Chamber".to_string(),
                dims_m: [6.0, 5.0, 3.0],
                listener_m: [3.0, 2.5, 1.3],
                walls: [WallMaterial::uniform(0.99, 0.0); 6],
                bass_trap_admittance: 0.95,
                target_rt60_s: 0.02,
                targets: None,
                edges: Vec::new(),
            },
            RoomPreset::ControlRoom => {
                // ITU-R BS.1116-3 mastering control room: porous broadband absorbers on front/sides,
                // QRD skyline diffuser on rear wall, damped floor/ceiling, mixing console edge.
                //
                // These absorption tables are the measured-decay calibration of the
                // documented 0.25 s target, not a nominal material catalogue: with
                // them the renderer's late-field Schroeder EDC measures RT60 =
                // 0.2475 s (ISO 3382 −5…−35 dB regression) and the 500 Hz octave
                // envelope T30 measures 0.2490 s. The curve keeps the BS.1116 /
                // EBU Tech 3276 low-frequency allowance: the emitted band T30s
                // rise to 0.399 s at 31.5 Hz and 0.394 s at 63 Hz (the standard
                // permits +0.3 s at 63 Hz over the mid value), then fall through
                // the mid plateau to 0.194 s at 16 kHz where air absorption owns
                // the decay. Scattering is unchanged; it sets the diffusion, not
                // the decay rate.
                let front = WallMaterial {
                    absorption: [
                        0.288, 0.331, 0.377, 0.422, 0.456, 0.437, 0.388, 0.373, 0.432, 0.324,
                    ],
                    scattering: [0.18, 0.20, 0.22, 0.24, 0.25, 0.25, 0.26, 0.28, 0.28, 0.27],
                };
                let back_qrd = WallMaterial {
                    absorption: [
                        0.269, 0.285, 0.314, 0.291, 0.281, 0.266, 0.248, 0.255, 0.298, 0.226,
                    ],
                    scattering: [0.20, 0.30, 0.50, 0.70, 0.78, 0.78, 0.80, 0.82, 0.80, 0.76],
                };
                let side = WallMaterial {
                    absorption: [
                        0.249, 0.294, 0.341, 0.368, 0.389, 0.384, 0.348, 0.341, 0.396, 0.298,
                    ],
                    scattering: [0.22, 0.26, 0.30, 0.33, 0.35, 0.35, 0.36, 0.38, 0.38, 0.37],
                };
                let floor = WallMaterial {
                    absorption: [
                        0.077, 0.092, 0.108, 0.123, 0.161, 0.201, 0.219, 0.237, 0.278, 0.211,
                    ],
                    scattering: [0.08, 0.10, 0.12, 0.14, 0.15, 0.15, 0.16, 0.18, 0.18, 0.17],
                };
                let ceiling = WallMaterial {
                    absorption: [
                        0.269, 0.313, 0.359, 0.422, 0.469, 0.448, 0.398, 0.382, 0.442, 0.332,
                    ],
                    scattering: [0.20, 0.24, 0.27, 0.29, 0.30, 0.30, 0.31, 0.33, 0.33, 0.32],
                };
                Self {
                    name: "ITU-R BS.1116 Control Room".to_string(),
                    dims_m: [6.0, 5.0, 3.0],
                    listener_m: [2.6, 2.5, 1.25],
                    walls: [front, back_qrd, side, side, floor, ceiling],
                    bass_trap_admittance: 0.16,
                    target_rt60_s: 0.25,
                    targets: Some(standard_mid_band_targets(
                        0.25,
                        90.0,
                        Some([0.20, 0.40]),
                        "ITU-R BS.1116-3 / EBU Tech 3276: 0.2–0.4 s, \
                         T = 0.25·(V/100)^(1/3) ≈ 0.241 s averaged 200 Hz–4 kHz, \
                         +0.3 s allowed at 63 Hz",
                    )),
                    edges: vec![DiffractionEdge {
                        // Virtual mixing desk front edge 0.75 m in front of listener, 0.85 m high.
                        p0: [3.35, 1.65, 0.85],
                        p1: [3.35, 3.35, 0.85],
                        wedge_angle_rad: 1.5 * PI,
                        face0_dir: Some([1.0, 0.0, 0.0]),
                    }],
                }
            }
            RoomPreset::TheaterStage => {
                // 1 kHz column (index 5) and mid-band scattering unchanged from the
                // pre-ten-band preset.
                let wall = WallMaterial {
                    absorption: [0.16, 0.20, 0.24, 0.32, 0.40, 0.46, 0.52, 0.60, 0.62, 0.64],
                    scattering: [0.25, 0.32, 0.38, 0.42, 0.45, 0.45, 0.47, 0.50, 0.50, 0.48],
                };
                let back = WallMaterial {
                    absorption: [0.20, 0.25, 0.30, 0.38, 0.46, 0.52, 0.58, 0.65, 0.67, 0.69],
                    scattering: [0.35, 0.45, 0.55, 0.62, 0.65, 0.65, 0.67, 0.70, 0.70, 0.68],
                };
                let floor = WallMaterial {
                    absorption: [0.10, 0.14, 0.18, 0.28, 0.42, 0.55, 0.65, 0.72, 0.74, 0.76],
                    scattering: [0.30, 0.38, 0.44, 0.48, 0.50, 0.50, 0.52, 0.55, 0.55, 0.52],
                };
                Self {
                    name: "Reference Theater Mixing Stage".to_string(),
                    dims_m: [12.0, 9.5, 5.2],
                    listener_m: [5.2, 4.75, 1.45],
                    walls: [wall, back, wall, wall, floor, wall],
                    bass_trap_admittance: 0.12,
                    target_rt60_s: 0.42,
                    targets: Some(standard_mid_band_targets(
                        0.42,
                        592.8,
                        None,
                        "Reference theatrical mixing stage design target (research doc §4); \
                         no public measured IR set, marked design target",
                    )),
                    edges: vec![DiffractionEdge {
                        p0: [6.2, 3.4, 0.90],
                        p1: [6.2, 6.1, 0.90],
                        wedge_angle_rad: 1.5 * PI,
                        face0_dir: Some([1.0, 0.0, 0.0]),
                    }],
                }
            }
        }
    }

    /// Build one of the eleven Tier-A shoebox presets.
    pub fn from_shoebox_preset(preset: ShoeboxPreset) -> Self {
        match preset {
            ShoeboxPreset::ControlRoom => Self::from_preset(RoomPreset::ControlRoom),
            ShoeboxPreset::TheaterStage => Self::from_preset(RoomPreset::TheaterStage),
            ShoeboxPreset::StudioLiveRoom => {
                let geom = Self {
                    name: "Studio Live Room".to_string(),
                    dims_m: [8.0, 6.0, 4.0],
                    listener_m: [5.2, 3.0, 1.7],
                    // Front wall is wood-panelled (less absorbent than the side
                    // panels) so the Eyring 1 kHz fit lands on the 0.45 s design
                    // target instead of 14% below it.
                    walls: [
                        mat_wood_panel(),
                        mat_qrd_diffuser(),
                        mat_acoustic_panel(),
                        mat_acoustic_panel(),
                        mat_wood_floor(),
                        mat_ceiling_cloud(),
                    ],
                    bass_trap_admittance: 0.20,
                    target_rt60_s: 0.45,
                    targets: None,
                    edges: Vec::new(),
                };
                geom.with_design_targets(
                    0.45,
                    [0.35, 0.55],
                    192.0,
                    1_000.0,
                    "Tier-A small studio live room; RT design range 0.35–0.55 s calibrated to \
                     BUT/ACE small rooms (research doc §4); material table is a design fit, not \
                     measured",
                )
            }
            ShoeboxPreset::LectureTheatre => {
                let geom = Self {
                    name: "Lecture Theatre".to_string(),
                    dims_m: [15.0, 10.0, 6.0],
                    listener_m: [10.5, 5.0, 1.2],
                    // Wood-panelled ceiling: with the carpeted floor and side
                    // panels this lands on the 0.8 s speech design target.
                    walls: [
                        mat_plaster(),
                        mat_qrd_diffuser(),
                        mat_acoustic_panel(),
                        mat_acoustic_panel(),
                        mat_carpet(),
                        mat_wood_panel(),
                    ],
                    bass_trap_admittance: 0.12,
                    target_rt60_s: 0.80,
                    targets: None,
                    edges: Vec::new(),
                };
                geom.with_design_targets(
                    0.80,
                    [0.70, 0.90],
                    900.0,
                    500.0,
                    "Tier-A lecture theatre, speech clarity; RT design range 0.70–0.90 s, \
                     ACE/BUT cross-check (research doc §4); material table is a design fit",
                )
            }
            ShoeboxPreset::Cinema => {
                let geom = Self {
                    name: "Cinema Dubbing Stage".to_string(),
                    dims_m: [20.0, 12.0, 8.0],
                    listener_m: [14.0, 6.0, 1.2],
                    walls: [
                        mat_cinema_fabric(),
                        mat_cinema_fabric(),
                        mat_cinema_fabric(),
                        mat_cinema_fabric(),
                        mat_carpet(),
                        mat_cinema_fabric(),
                    ],
                    bass_trap_admittance: 0.18,
                    target_rt60_s: 0.50,
                    targets: None,
                    edges: Vec::new(),
                };
                geom.with_design_targets(
                    0.50,
                    [0.40, 0.60],
                    1_920.0,
                    500.0,
                    "Tier-A cinema dubbing stage; RT design range 0.40–0.60 s (research doc §4); \
                     material table is a design fit, not measured",
                )
            }
            ShoeboxPreset::Musikverein => {
                let geom = Self {
                    name: "Vienna Musikverein, Grosser Saal".to_string(),
                    dims_m: [48.8, 19.1, 17.75],
                    listener_m: [46.5, 9.55, 2.0],
                    walls: [
                        mat_plaster(),
                        mat_plaster(),
                        mat_plaster(),
                        mat_plaster(),
                        mat_occupied_seats(),
                        mat_coffered_ceiling(),
                    ],
                    bass_trap_admittance: 0.05,
                    target_rt60_s: 2.0,
                    targets: None,
                    edges: Vec::new(),
                };
                geom.with_hall_targets(HallTargetInput {
                    mid_rt60_s: 2.0,
                    mid_rt60_alt_s: None,
                    mid_edt_s: 2.0,
                    strength_g_db: 4.0,
                    clarity_c80_db: -1.0,
                    bass_lf: Some(0.17),
                    one_minus_iacc: Some(0.64),
                    itdg_ms: Some(12.0),
                    acoustic_volume_m3: 15_000.0,
                    reference_source_m: [4.0, 9.55, 2.0],
                    source: "Beranek 2004 via akuTEK Table 2: T 2.0 s occupied (measured), \
                                 EDT 2.0, G +4, C80 −1 are TVr predictors (Barron revised \
                                 theory), not direct measurements; LF 0.17 is the early \
                                 lateral energy fraction; 1−IACC 0.64, ITDG 12 ms; geometry \
                                 Wikipedia (Musikverein); 15 000 m³ is the quoted acoustic \
                                 volume, not L·W·H = 16 544 m³",
                })
            }
            ShoeboxPreset::BostonSymphonyHall => {
                let geom = Self {
                    name: "Boston Symphony Hall".to_string(),
                    dims_m: [38.1, 22.9, 18.6],
                    listener_m: [35.5, 11.45, 2.0],
                    walls: [
                        mat_wood_panel(),
                        mat_wood_panel(),
                        mat_wood_panel(),
                        mat_wood_panel(),
                        mat_occupied_seats(),
                        mat_coffered_ceiling(),
                    ],
                    bass_trap_admittance: 0.05,
                    target_rt60_s: 1.9,
                    targets: None,
                    edges: Vec::new(),
                };
                geom.with_hall_targets(HallTargetInput {
                    mid_rt60_s: 1.9,
                    mid_rt60_alt_s: None,
                    mid_edt_s: 1.9,
                    strength_g_db: 2.0,
                    clarity_c80_db: 0.0,
                    bass_lf: Some(0.22),
                    one_minus_iacc: Some(0.65),
                    itdg_ms: Some(15.0),
                    acoustic_volume_m3: 18_750.0,
                    reference_source_m: [5.0, 11.45, 2.0],
                    source: "Beranek 2004 via akuTEK Table 2: T 1.9 s occupied (measured), \
                                 EDT 1.9, G +2, C80 0 are TVr predictors (Barron revised \
                                 theory); LF 0.22 is the early lateral energy fraction; \
                                 1−IACC 0.65, ITDG 15 ms; geometry Wikipedia (Symphony Hall, \
                                 Boston); 18 750 m³ is the quoted acoustic volume, not \
                                 L·W·H = 16 228 m³",
                })
            }
            ShoeboxPreset::Concertgebouw => {
                let geom = Self {
                    name: "Amsterdam Concertgebouw, Grote Zaal".to_string(),
                    dims_m: [44.0, 28.0, 17.0],
                    listener_m: [40.4, 14.0, 2.0],
                    walls: [
                        mat_plaster(),
                        mat_plaster(),
                        mat_plaster(),
                        mat_plaster(),
                        mat_occupied_seats(),
                        mat_coffered_ceiling(),
                    ],
                    bass_trap_admittance: 0.05,
                    target_rt60_s: 2.0,
                    targets: None,
                    edges: Vec::new(),
                };
                geom.with_hall_targets(HallTargetInput {
                    mid_rt60_s: 2.0,
                    mid_rt60_alt_s: Some(2.2),
                    mid_edt_s: 1.9,
                    strength_g_db: 3.0,
                    clarity_c80_db: -1.0,
                    bass_lf: Some(0.18),
                    one_minus_iacc: None,
                    itdg_ms: Some(21.0),
                    acoustic_volume_m3: 18_780.0,
                    reference_source_m: [5.0, 14.0, 2.0],
                    source: "Beranek 2004 via akuTEK Table 2: T 2.0 s occupied (measured), \
                                 EDT 1.9, G +3, C80 −1 are TVr predictors (Barron revised \
                                 theory); LF 0.18 is the early lateral energy fraction; \
                                 ITDG 21 ms; Concertgebouw RT 2.0 s occupied (Beranek) / \
                                 2.2 s occupied, 2.8 s empty (hall), Wikipedia; 18 780 m³ is \
                                 the quoted acoustic volume, not L·W·H = 20 944 m³",
                })
            }
            ShoeboxPreset::WigmoreHall => {
                let mut geom = Self {
                    name: "London Wigmore Hall".to_string(),
                    // Published plan 22.9 × 12.3 m (Wulfrank & Orlowski 2006). The
                    // ceiling is an elliptic vault 6.7–10.7 m high; 10.2 m is the
                    // volume-equivalent flat height V/(L·W), not a survey value.
                    dims_m: [22.9, 12.3, 10.2],
                    listener_m: [20.6, 6.15, 2.0],
                    // Hard plaster side walls with mahogany lower panels and a
                    // plaster vault; the occupied-seat floor is the 542-seat
                    // audience. Material table is a design fit, not a survey.
                    walls: [
                        mat_plaster(),
                        mat_plaster(),
                        mat_plaster(),
                        mat_plaster(),
                        mat_occupied_seats(),
                        mat_plaster(),
                    ],
                    bass_trap_admittance: 0.05,
                    target_rt60_s: 1.5,
                    targets: Some(standard_mid_band_targets(
                        1.5,
                        2_872.6,
                        None,
                        "Wulfrank & Orlowski, Proc. IoA 28(Pt 2) 2006: plan 22.9 × 12.3 m, \
                         542 seats at 5.3 m³/seat gives V 2 872.6 m³, and the measured \
                         occupied mid-frequency T is 1.5 s; 10.2 m is the volume-equivalent \
                         flat height of the 6.7–10.7 m elliptic vault. The paper publishes \
                         no EDT/G/C80/LF/1−IACC/ITDG, so this preset carries a mid-band \
                         target only. Material table is a design fit, not a survey: the \
                         table's Eyring curve alone implies 1.268 s at 1 kHz (16% below \
                         the published mid) and the raw ray decay runs 2.3–2.8x the table, \
                         so the late field renders the design shape anchored to the \
                         published mid instead of the raw ray decay.",
                    )),
                    edges: Vec::new(),
                };
                if let Some(t) = geom.targets.as_mut() {
                    t.render_mid_declaratively = true;
                }
                geom
            }
            ShoeboxPreset::CarnegieHall => {
                let geom = Self {
                    name: "New York Carnegie Hall, Isaac Stern Auditorium".to_string(),
                    // V 24 270 m³, W 26 m and H/W 0.9 are published (Beranek
                    // 2004); H = 23.4 m and L = V/(W·H) = 39.9 m are derived.
                    dims_m: [39.9, 26.0, 23.4],
                    listener_m: [37.6, 13.0, 2.0],
                    // Wood-panel walls with a suspended cloud are a design fit
                    // that lands the Eyring 1 kHz value on the measured 1.8 s;
                    // they are not a material survey of the hall.
                    walls: [
                        mat_wood_panel(),
                        mat_wood_panel(),
                        mat_wood_panel(),
                        mat_wood_panel(),
                        mat_occupied_seats(),
                        mat_ceiling_cloud(),
                    ],
                    bass_trap_admittance: 0.05,
                    target_rt60_s: 1.8,
                    targets: None,
                    edges: Vec::new(),
                };
                geom.with_hall_targets(HallTargetInput {
                    mid_rt60_s: 1.8,
                    mid_rt60_alt_s: None,
                    mid_edt_s: 1.7,
                    strength_g_db: 1.0,
                    clarity_c80_db: 0.0,
                    bass_lf: None,
                    one_minus_iacc: None,
                    itdg_ms: None,
                    acoustic_volume_m3: 24_270.0,
                    reference_source_m: [5.0, 13.0, 2.0],
                    source: "Beranek 2004 via akuTEK Table 2: T 1.8 s occupied (measured), \
                                 EDT 1.7, G +1, C80 0 and G125−G +1 are TVr predictors \
                                 (Barron revised theory), not direct measurements; V, W and \
                                 H/W are published and L/H are derived; LF, 1−IACC and ITDG \
                                 are not reported; material table is a design fit",
                })
            }
            ShoeboxPreset::BaselStadtcasino => {
                let geom = Self {
                    name: "Basel Stadtcasino, Musiksaal".to_string(),
                    // V 10 500 m³, W 21 m and H/W 0.7 are published (Beranek
                    // 2004); H = 14.7 m and L = 34.0 m are derived. The listener
                    // sits 2.76 m from the rear wall so the shoebox first
                    // non-floor reflection reproduces the documented 16 ms ITDG.
                    dims_m: [34.0, 21.0, 14.7],
                    listener_m: [31.24, 10.5, 2.0],
                    // Plaster walls and ceiling with an occupied-seat floor are
                    // a design fit to the measured 1.8 s, not a material survey.
                    walls: [
                        mat_plaster(),
                        mat_plaster(),
                        mat_plaster(),
                        mat_plaster(),
                        mat_occupied_seats(),
                        mat_plaster(),
                    ],
                    bass_trap_admittance: 0.05,
                    target_rt60_s: 1.8,
                    targets: None,
                    edges: Vec::new(),
                };
                geom.with_hall_targets(HallTargetInput {
                    mid_rt60_s: 1.8,
                    mid_rt60_alt_s: None,
                    mid_edt_s: 1.7,
                    strength_g_db: 5.0,
                    clarity_c80_db: 0.0,
                    bass_lf: None,
                    one_minus_iacc: Some(0.64),
                    itdg_ms: Some(16.0),
                    acoustic_volume_m3: 10_500.0,
                    reference_source_m: [4.0, 10.5, 2.0],
                    source: "Beranek 2004 via akuTEK Table 2: T 1.8 s occupied (measured; \
                                 pre-2020-renovation value), EDT 1.7, G +5, C80 0 are TVr \
                                 predictors (Barron revised theory); 1−IACC 0.64 and \
                                 ITDG 16 ms from the same table; V, W and H/W are published \
                                 and L/H are derived; LF not reported; material table is a \
                                 design fit",
                })
            }
        }
    }

    /// Quoted acoustic volume when the preset carries one, else `L·W·H`.
    pub fn acoustic_volume_m3(&self) -> f64 {
        self.targets
            .as_ref()
            .and_then(|t| t.acoustic_volume_m3)
            .unwrap_or(self.dims_m[0] * self.dims_m[1] * self.dims_m[2])
    }

    /// Total interior surface area of the shoebox (m²).
    pub fn surface_area_m2(&self) -> f64 {
        let [l, w, h] = self.dims_m;
        2.0 * (l * w + l * h + w * h)
    }

    /// Per-wall areas in `RoomGeometry` wall order (m²).
    fn wall_areas_m2(&self) -> [f64; 6] {
        let [l, w, h] = self.dims_m;
        [w * h, w * h, l * h, l * h, l * w, l * w]
    }

    /// Eyring (Norris–Eyring) reverberation time of one octave band (s):
    ///
    /// `T = 0.161 V / ( -S ln(1 - alpha_bar) + 4 m V )`
    ///
    /// with `alpha_bar` the six-wall area-weighted absorption at `ROOM_BANDS_HZ[band]`
    /// and `m` the ISO 9613-1 energy attenuation coefficient in `1/m`
    /// (`m = -2 ln(|H_air(1 m)|)` from [`AtmosphereCfg::air_gain_linear`]).
    pub fn eyring_rt60_band(&self, atm: &AtmosphereCfg, band: usize) -> f64 {
        let b = band.min(ROOM_BAND_COUNT - 1);
        let f = ROOM_BANDS_HZ[b];
        let areas = self.wall_areas_m2();
        let s: f64 = areas.iter().sum();
        let absorbed: f64 = areas
            .iter()
            .enumerate()
            .map(|(i, a)| a * self.walls[i].alpha(b))
            .sum();
        let alpha_bar = (absorbed / s).clamp(1e-4, 0.999);
        let v = self.dims_m[0] * self.dims_m[1] * self.dims_m[2];
        let m = -2.0 * atm.air_gain_linear(f, 1.0).ln();
        let denom = -s * (1.0 - alpha_bar).ln() + 4.0 * m * v;
        0.161 * v / denom.max(1e-12)
    }

    /// Eyring reverberation time for all ten octave bands (s).
    pub fn eyring_rt60_bands(&self, atm: &AtmosphereCfg) -> [f64; ROOM_BAND_COUNT] {
        std::array::from_fn(|b| self.eyring_rt60_band(atm, b))
    }

    /// Normalized boundary admittance of one wall at octave `band`, derived from
    /// the material's energy absorption coefficient:
    ///
    /// `R = sqrt(1 - α)`, `β = (1 - R) / (1 + R)`,
    ///
    /// the discrete form of the locally reacting pressure-release boundary
    /// update (Hamilton & Bilbao 2017). `band` is clamped to the ten-band grid.
    pub fn wall_admittance(&self, wall: usize, band: usize) -> f64 {
        let alpha = self.walls[wall.min(self.walls.len() - 1)].alpha(band);
        let r = (1.0 - alpha).sqrt();
        ((1.0 - r) / (1.0 + r)).clamp(0.0, 0.98)
    }

    /// Area-weighted mean of the six wall admittances at `band`. This is the
    /// documented fallback boundary for [`FdtdSolver3d::simulate`] /
    /// [`FdtdSolver3d::simulate_with_cuda`] and the value
    /// [`FdtdSolver3d::new`] stores in `beta_wall`; the production room bake
    /// drives the per-wall [`Self::boundary_beta_map`] through
    /// [`FdtdSolver3d::simulate_scene_boundary_cuda`] instead, so a room with
    /// different wall materials is not collapsed to this one number.
    pub fn effective_bass_admittance(&self, band: usize) -> f64 {
        let areas = self.wall_areas_m2();
        let total: f64 = areas.iter().sum();
        let absorbed: f64 = areas
            .iter()
            .enumerate()
            .map(|(i, &a)| a * self.wall_admittance(i, band))
            .sum();
        (absorbed / total.max(1e-12)).clamp(0.0, 0.98)
    }

    /// Wall index governing each boundary voxel of `solver`'s grid, in
    /// `RoomGeometry` order `[front(+x), back(-x), left(+y), right(-y),
    /// floor(-z), ceiling(+z)]`; `None` for interior voxels.
    ///
    /// The FDTD boundary sweep updates the `x` faces first, then `y`, then `z`,
    /// so a corner voxel ends up with the last-updated face's material; this
    /// map reproduces that order (`z` wins over `y` wins over `x`).
    fn boundary_wall_index(
        &self,
        solver: &FdtdSolver3d,
        i: usize,
        j: usize,
        k: usize,
    ) -> Option<u16> {
        if k + 1 == solver.nz {
            Some(5)
        } else if k == 0 {
            Some(4)
        } else if j + 1 == solver.ny {
            Some(2)
        } else if j == 0 {
            Some(3)
        } else if i + 1 == solver.nx {
            Some(0)
        } else if i == 0 {
            Some(1)
        } else {
            None
        }
    }

    /// Per-voxel admittance map for the frequency-independent boundary update:
    /// each boundary voxel carries the admittance of the wall it lies on, and
    /// interior voxels are `0.0`. Index with `solver.idx(i, j, k)`. This is what
    /// the production room bake drives through
    /// [`FdtdSolver3d::simulate_scene_boundary_cuda`]; the area-weighted scalar
    /// ([`Self::effective_bass_admittance`]) remains only as the documented
    /// fallback of [`FdtdSolver3d::simulate`].
    ///
    /// `ABRAS_SABOTAGE_FDTD_SCALAR_BOUNDARY=1` restores the pre-I-3 behaviour:
    /// every boundary voxel gets the scalar, so a room whose walls differ collapses
    /// to one value and the per-wall decay test goes red.
    pub fn boundary_beta_map(&self, solver: &FdtdSolver3d, band: usize) -> Vec<f64> {
        let mut beta = vec![0.0_f64; solver.nx * solver.ny * solver.nz];
        let scalar = if fdtd_scalar_boundary_sabotage() {
            Some(self.effective_bass_admittance(band))
        } else {
            None
        };
        let wall_beta: [f64; 6] =
            std::array::from_fn(|w| scalar.unwrap_or_else(|| self.wall_admittance(w, band)));
        for i in 0..solver.nx {
            for j in 0..solver.ny {
                for k in 0..solver.nz {
                    if let Some(w) = self.boundary_wall_index(solver, i, j, k) {
                        beta[(i * solver.ny + j) * solver.nz + k] = wall_beta[w as usize];
                    }
                }
            }
        }
        beta
    }

    /// One passive RLC boundary material per wall plus the per-voxel material
    /// index map for `solver`'s grid.
    ///
    /// The scene mapping uses one series branch per wall in the
    /// `M = 1, D = F = 0` special case, `E = 1/β`, which is exactly the
    /// constant-β update with that wall's absorption-derived admittance
    /// (Hamilton thesis 2016, §3.4). A wall with `β < 1e-4` is treated as rigid
    /// (no branches). Frequency-dependent fitting of `D`/`F` from a material's
    /// octave absorption curve is not attempted here; callers that have fitted
    /// branch values can call [`FdtdSolver3d::simulate_with_rlc_boundary`]
    /// directly.
    pub fn rlc_boundary(
        &self,
        solver: &FdtdSolver3d,
        band: usize,
    ) -> (Vec<Vec<FdtdRlcBranch>>, Vec<u16>) {
        let materials: Vec<Vec<FdtdRlcBranch>> = (0..6)
            .map(|w| {
                let beta = self.wall_admittance(w, band);
                if beta < 1e-4 {
                    Vec::new()
                } else {
                    vec![FdtdRlcBranch {
                        d_s: 0.0,
                        e: 1.0 / beta,
                        f_per_s: 0.0,
                    }]
                }
            })
            .collect();
        let mut map = vec![0u16; solver.nx * solver.ny * solver.nz];
        for i in 0..solver.nx {
            for j in 0..solver.ny {
                for k in 0..solver.nz {
                    if let Some(w) = self.boundary_wall_index(solver, i, j, k) {
                        map[(i * solver.ny + j) * solver.nz + k] = w;
                    }
                }
            }
        }
        (materials, map)
    }

    /// Attach a calibrated Eyring per-band design target to a hall preset whose
    /// mid-band T is a measured value from the research doc.
    fn with_hall_targets(mut self, input: HallTargetInput<'_>) -> Self {
        let atm = AtmosphereCfg::default();
        let eyring = self.eyring_rt60_bands(&atm);
        // The FDTD wave solver owns everything below 250 Hz in the hall-scale
        // 260k-voxel grid (achieved 6-PPW cutoff 132–144 Hz): the geometric
        // targets start at the next octave, 250 Hz.
        let geometric_bands_from_hz = 250.0;
        let bands = std::array::from_fn(|i| {
            (ROOM_BANDS_HZ[i] >= geometric_bands_from_hz).then_some(eyring[i])
        });
        let fit_residual_s = bands[ROOM_BAND_MID].map(|t| t - input.mid_rt60_s);
        self.targets = Some(RoomAcousticTargets {
            bands_hz: ROOM_BANDS_HZ,
            rt60_bands_s: bands,
            edt_bands_s: [None; ROOM_BAND_COUNT],
            mid_rt60_s: input.mid_rt60_s,
            mid_rt60_alt_s: input.mid_rt60_alt_s,
            mid_edt_s: Some(input.mid_edt_s),
            strength_g_db: Some(input.strength_g_db),
            clarity_c80_db: Some(input.clarity_c80_db),
            bass_lf: input.bass_lf,
            one_minus_iacc: input.one_minus_iacc,
            itdg_ms: input.itdg_ms,
            mid_rt60_range_s: None,
            acoustic_volume_m3: Some(input.acoustic_volume_m3),
            geometric_bands_from_hz,
            model: Rt60Model::EyringDesign,
            reference_source_m: Some(input.reference_source_m),
            fit_residual_s,
            render_mid_declaratively: false,
            source: input.source.to_string(),
        });
        self
    }

    /// Attach an Eyring per-band design target to a standard/design room that
    /// has no measured per-band source.
    fn with_design_targets(
        mut self,
        mid_rt60_s: f64,
        range: [f64; 2],
        volume_m3: f64,
        geometric_bands_from_hz: f64,
        source: &str,
    ) -> Self {
        let atm = AtmosphereCfg::default();
        let eyring = self.eyring_rt60_bands(&atm);
        let bands = std::array::from_fn(|i| {
            (ROOM_BANDS_HZ[i] >= geometric_bands_from_hz).then_some(eyring[i])
        });
        let fit_residual_s = bands[ROOM_BAND_MID].map(|t| t - mid_rt60_s);
        self.targets = Some(RoomAcousticTargets {
            bands_hz: ROOM_BANDS_HZ,
            rt60_bands_s: bands,
            edt_bands_s: [None; ROOM_BAND_COUNT],
            mid_rt60_s,
            mid_rt60_alt_s: None,
            mid_edt_s: None,
            strength_g_db: None,
            clarity_c80_db: None,
            bass_lf: None,
            one_minus_iacc: None,
            itdg_ms: None,
            mid_rt60_range_s: Some(range),
            acoustic_volume_m3: Some(volume_m3),
            geometric_bands_from_hz,
            model: Rt60Model::EyringDesign,
            reference_source_m: None,
            fit_residual_s,
            render_mid_declaratively: false,
            source: source.to_string(),
        });
        self
    }

    pub fn from_json_file(path: &std::path::Path) -> std::result::Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read room json `{}`: {e}", path.display()))?;
        let geom: Self = serde_json::from_str(&text)
            .map_err(|e| format!("invalid room json `{}`: {e}", path.display()))?;
        geom.validate()?;
        Ok(geom)
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        for (i, &d) in self.dims_m.iter().enumerate() {
            if !d.is_finite() || !(1.5..=60.0).contains(&d) {
                return Err(format!("room.dims_m[{i}] must be in 1.5..=60.0 m, got {d}"));
            }
        }
        for i in 0..3 {
            let p = self.listener_m[i];
            if !p.is_finite() || p <= 0.2 || p >= self.dims_m[i] - 0.2 {
                return Err(format!(
                    "room.listener_m[{i}]={p} must lie strictly inside room dims {:?}",
                    self.dims_m
                ));
            }
        }
        if !self.target_rt60_s.is_finite() || !(0.01..=4.0).contains(&self.target_rt60_s) {
            return Err(format!(
                "room.target_rt60_s must be in 0.01..=4.0 s, got {}",
                self.target_rt60_s
            ));
        }
        for (wi, wall) in self.walls.iter().enumerate() {
            for (bi, &alpha) in wall.absorption.iter().enumerate() {
                if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                    return Err(format!(
                        "room.walls[{wi}].absorption[{bi}]={alpha} must be in 0.0..=1.0"
                    ));
                }
            }
            for (bi, &s) in wall.scattering.iter().enumerate() {
                if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                    return Err(format!(
                        "room.walls[{wi}].scattering[{bi}]={s} must be in 0.0..=1.0"
                    ));
                }
            }
        }
        if !self.bass_trap_admittance.is_finite()
            || !(0.0..=1.0).contains(&self.bass_trap_admittance)
        {
            return Err(format!(
                "room.bass_trap_admittance must be in 0.0..=1.0, got {}",
                self.bass_trap_admittance
            ));
        }
        if let Some(t) = &self.targets {
            if t.bands_hz != ROOM_BANDS_HZ {
                return Err(format!(
                    "room.targets.bands_hz must be the ten ISO octaves {:?}, got {:?}",
                    ROOM_BANDS_HZ, t.bands_hz
                ));
            }
            if !t.mid_rt60_s.is_finite() || !(0.01..=6.0).contains(&t.mid_rt60_s) {
                return Err(format!(
                    "room.targets.mid_rt60_s must be in 0.01..=6.0 s, got {}",
                    t.mid_rt60_s
                ));
            }
            if let Some([lo, hi]) = t.mid_rt60_range_s
                && (!lo.is_finite() || !hi.is_finite() || lo <= 0.0 || hi < lo)
            {
                return Err(format!(
                    "room.targets.mid_rt60_range_s must be [lo > 0, hi >= lo], got {lo}..{hi}"
                ));
            }
            for (bi, value) in t.rt60_bands_s.iter().enumerate() {
                if let Some(v) = value
                    && (!v.is_finite() || !(0.005..=60.0).contains(v))
                {
                    return Err(format!(
                        "room.targets.rt60_bands_s[{bi}]={v} must be in 0.005..=60.0 s"
                    ));
                }
            }
            for (bi, value) in t.edt_bands_s.iter().enumerate() {
                if let Some(v) = value
                    && (!v.is_finite() || !(0.005..=60.0).contains(v))
                {
                    return Err(format!(
                        "room.targets.edt_bands_s[{bi}]={v} must be in 0.005..=60.0 s"
                    ));
                }
            }
            if !t.geometric_bands_from_hz.is_finite()
                || !(20.0..=20_000.0).contains(&t.geometric_bands_from_hz)
            {
                return Err(format!(
                    "room.targets.geometric_bands_from_hz must be in 20..=20 000 Hz, got {}",
                    t.geometric_bands_from_hz
                ));
            }
            if let Some(p) = t.reference_source_m {
                for i in 0..3 {
                    if !p[i].is_finite() || p[i] < 0.0 || p[i] > self.dims_m[i] {
                        return Err(format!(
                            "room.targets.reference_source_m[{i}]={} must be inside dims {:?}",
                            p[i], self.dims_m
                        ));
                    }
                }
            }
            if let Some(v) = t.acoustic_volume_m3
                && (!v.is_finite() || v <= 0.0)
            {
                return Err(format!(
                    "room.targets.acoustic_volume_m3={v} must be finite and positive"
                ));
            }
        }
        Ok(())
    }
}

/// Inputs to [`RoomGeometry::with_hall_targets`] (keeps the preset table readable).
///
/// `mid_rt60_s` is the measured occupied mid-frequency value. `mid_edt_s`,
/// `strength_g_db` and `clarity_c80_db` come from akuTEK Table 2, where they are
/// TVr predictors (Barron revised theory), not direct measurements. `bass_lf`,
/// `one_minus_iacc` and `itdg_ms` are `None` where the source does not report
/// them; a missing LF must not be filled from `G125−G` (a different quantity).
struct HallTargetInput<'a> {
    mid_rt60_s: f64,
    mid_rt60_alt_s: Option<f64>,
    mid_edt_s: f64,
    strength_g_db: f64,
    clarity_c80_db: f64,
    bass_lf: Option<f64>,
    one_minus_iacc: Option<f64>,
    itdg_ms: Option<f64>,
    acoustic_volume_m3: f64,
    reference_source_m: [f64; 3],
    source: &'a str,
}

/// Mid-band-only target used by the legacy control-room and theater presets.
///
/// `range_s` is the acceptance window when a standard specifies one (ITU-R
/// BS.1116 gives 0.2–0.4 s for the control room); design-target presets whose
/// research entry is a single value carry `None`.
fn standard_mid_band_targets(
    mid_rt60_s: f64,
    volume_m3: f64,
    range_s: Option<[f64; 2]>,
    source: &str,
) -> RoomAcousticTargets {
    RoomAcousticTargets {
        bands_hz: ROOM_BANDS_HZ,
        rt60_bands_s: [None; ROOM_BAND_COUNT],
        edt_bands_s: [None; ROOM_BAND_COUNT],
        mid_rt60_s,
        mid_rt60_alt_s: None,
        mid_edt_s: None,
        strength_g_db: None,
        clarity_c80_db: None,
        bass_lf: None,
        one_minus_iacc: None,
        itdg_ms: None,
        mid_rt60_range_s: range_s,
        acoustic_volume_m3: Some(volume_m3),
        geometric_bands_from_hz: 1_000.0,
        model: Rt60Model::MidBandOnly,
        reference_source_m: None,
        fit_residual_s: None,
        render_mid_declaratively: false,
        source: source.to_string(),
    }
}

// ============================================================================
// 1. Paraunitary Scattering FDN (Schlecht & Habets TASLP 2017 / TSP 2020)
//    + Velvet Noise Late Diffusion (Välimäki, Lehtonen & Takanen TASLP 2013)
// ============================================================================

/// 8-channel Paraunitary Scattering Feedback Delay Network (`N = 8`).
///
/// Couples 8 mutually-prime delay lines through an exact orthogonal Hadamard–Householder
/// paraunitary feedback matrix `U` (`U^T U == I` to `< 1e-14`, guaranteeing exact
/// unit-circle lossless eigenvalues when absorption is disabled) plus per-line 1-pole
/// `T_60(f)` absorption filters (`g_dc`, `g_nyq`).
#[derive(Debug, Clone)]
pub struct ScatteringFdn {
    delays: [usize; 8],
    lines: [Vec<f64>; 8],
    pos: [usize; 8],
    /// Per-line broadband decay gain (`1.0` for exact lossless mode).
    g_line: [f64; 8],
    /// Per-line 1-pole HF damping filter coefficient `p in [0, 0.85]`.
    damp_p: [f64; 8],
    damp_z: [f64; 8],
    /// Cascaded 2-stage paraunitary Householder/Hadamard scattering matrix (`8×8`, exact orthogonal).
    pub matrix: [[f64; 8]; 8],
}

impl ScatteringFdn {
    /// Construct an exact orthogonal `8×8` paraunitary feedback matrix by composing
    /// normalized Walsh–Hadamard `H_8 / sqrt(8)` with a Householder reflection `I - 2 v v^T`.
    pub fn paraunitary_matrix() -> [[f64; 8]; 8] {
        // Normalized 8x8 Walsh-Hadamard matrix. `ABRAS_SABOTAGE_FDN_PARAUNITARY`
        // drops the 1/sqrt(8) normalisation (`U^T U = 8 I`), reding the
        // exact-orthogonality/lossless test.
        let s = if fdn_paraunitary_sabotage() {
            1.0
        } else {
            1.0 / (8.0_f64).sqrt()
        };
        let mut h = [[0.0_f64; 8]; 8];
        for (i, row) in h.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let bits = (i & j).count_ones();
                *cell = if bits % 2 == 0 { s } else { -s };
            }
        }
        // Unit Householder reflection vector v (asymmetric to break trivial symmetry).
        let v_raw = [0.42, -0.31, 0.53, 0.19, -0.44, 0.27, -0.35, 0.16];
        let v_norm = v_raw.iter().map(|x| x * x).sum::<f64>().sqrt();
        let v: [f64; 8] = v_raw.map(|x| x / v_norm);
        let mut r = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                let delta = if i == j { 1.0 } else { 0.0 };
                r[i][j] = delta - 2.0 * v[i] * v[j];
            }
        }
        // Product U = R * H (composition of two orthogonal matrices is strictly orthogonal!).
        let mut u = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                let mut acc = 0.0_f64;
                for k in 0..8 {
                    acc += r[i][k] * h[k][j];
                }
                u[i][j] = acc;
            }
        }
        u
    }

    /// Create a Scattering FDN at `sample_rate` with `rt60_dc_s` and `rt60_nyq_s`.
    /// Passing `rt60_dc_s == f64::INFINITY && rt60_nyq_s == f64::INFINITY` creates the
    /// exact **lossless** prototype (`sum(out^2) == sum(in^2)` to `< 1e-13`).
    pub fn new(sample_rate: u32, rt60_dc_s: f64, rt60_nyq_s: f64) -> Self {
        let fs = (sample_rate.max(8_000)) as f64;
        // Mutually coprime delay lengths scaled from 48 kHz (~9 ms .. 29 ms).
        let base_primes: [usize; 8] = [443, 521, 613, 719, 829, 953, 1_091, 1_249];
        let sr_ratio = fs / 48_000.0;
        let mut delays = [0usize; 8];
        for i in 0..8 {
            delays[i] = ((base_primes[i] as f64) * sr_ratio).round().max(16.0) as usize;
        }
        let lines = std::array::from_fn(|i| vec![0.0_f64; delays[i]]);

        let lossless = !rt60_dc_s.is_finite() && !rt60_nyq_s.is_finite();
        let mut g_line = [1.0_f64; 8];
        let mut damp_p = [0.0_f64; 8];
        if !lossless {
            let t_dc = rt60_dc_s.clamp(0.05, 5.0);
            let t_hi = rt60_nyq_s.clamp(0.03, t_dc);
            for i in 0..8 {
                let tau_s = (delays[i] as f64) / fs;
                // -60 dB in T60 -> gain = 10^(-3 * tau / T60)
                let g_dc = 10.0_f64.powf(-3.0 * tau_s / t_dc);
                let g_hi = 10.0_f64.powf(-3.0 * tau_s / t_hi);
                g_line[i] = g_dc;
                // 1-pole filter H(z) = (1-p)/(1 - p z^-1): |H(pi)| = (1-p)/(1+p) = g_hi/g_dc
                let r = (g_hi / g_dc.max(1e-12)).clamp(0.05, 1.0);
                damp_p[i] = ((1.0 - r) / (1.0 + r)).clamp(0.0, 0.85);
            }
        }

        Self {
            delays,
            lines,
            pos: [0; 8],
            g_line,
            damp_p,
            damp_z: [0.0; 8],
            matrix: Self::paraunitary_matrix(),
        }
    }

    /// Process one 8-channel vector step through the FDN, returning the current delay-line outputs.
    pub fn tick(&mut self, input: [f64; 8]) -> [f64; 8] {
        let mut y = [0.0_f64; 8];
        for (i, line) in self.lines.iter().enumerate() {
            let raw = line[self.pos[i]];
            // Frequency-dependent T60 absorption filter.
            let p = self.damp_p[i];
            let filt = if p > 0.0 {
                let out = (1.0 - p) * raw + p * self.damp_z[i];
                self.damp_z[i] = out;
                out
            } else {
                raw
            };
            y[i] = filt * self.g_line[i];
        }

        // Orthogonal paraunitary scattering mix U * y + input.
        for (i, &inp) in input.iter().enumerate() {
            let mut fb = inp;
            for (j, &yj) in y.iter().enumerate() {
                fb += self.matrix[i][j] * yj;
            }
            self.lines[i][self.pos[i]] = fb;
            self.pos[i] += 1;
            if self.pos[i] >= self.delays[i] {
                self.pos[i] = 0;
            }
        }
        y
    }

    /// Synthesize a stereo decorrelated late-tail impulse response `(ir_l, ir_r)` of length `len`.
    pub fn synthesize_stereo_tail(&mut self, len: usize) -> (Vec<f64>, Vec<f64>) {
        let mut ir_l = vec![0.0_f64; len];
        let mut ir_r = vec![0.0_f64; len];
        let inj = [
            0.353_553_39,
            -0.353_553_39,
            0.353_553_39,
            -0.353_553_39,
            0.353_553_39,
            -0.353_553_39,
            0.353_553_39,
            -0.353_553_39,
        ];
        // Orthogonal L/R readout taps for minimal broadband IACC.
        let out_l = [0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5, 0.0];
        let out_r = [0.0, 0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5];
        for n in 0..len {
            let inp = if n == 0 { inj } else { [0.0; 8] };
            let y = self.tick(inp);
            let mut sl = 0.0_f64;
            let mut sr = 0.0_f64;
            for i in 0..8 {
                sl += out_l[i] * y[i];
                sr += out_r[i] * y[i];
            }
            ir_l[n] = sl;
            ir_r[n] = sr;
        }
        (ir_l, ir_r)
    }
}

/// Generate a maximally sparse ternary `{-1, 0, +1}` Velvet Noise sequence
/// (Välimäki, Lehtonen & Takanen, IEEE TASLP 2013) with exact grid spacing `td` samples
/// (`density_hz` impulses per second, typically `2000 Hz`) and deterministic `Pcg64` seed.
pub fn generate_velvet_noise(len: usize, sample_rate: u32, density_hz: f64, seed: u64) -> Vec<f64> {
    let mut out = vec![0.0_f64; len];
    if len == 0 {
        return out;
    }
    let fs = (sample_rate.max(8_000)) as f64;
    let td = (fs / density_hz.clamp(200.0, 8_000.0)).max(2.0);
    // `ABRAS_SABOTAGE_VELVET_SEED` ignores the caller's seed (fixed `0`), so two
    // different seeds emit the same sequence and the seed-sensitivity assertion
    // in `velvet_noise_is_strictly_ternary_sparse_and_deterministic` reds.
    let rng_seed = if velvet_seed_sabotage() { 0 } else { seed };
    let mut rng = Pcg64::new(rng_seed, 0x5645_4C56_4554_4E31);
    let mut m = 0usize;
    loop {
        let base = (m as f64) * td;
        let idx = (base + rng.next_f64() * (td - 1.0)).floor() as usize;
        if idx >= len {
            break;
        }
        let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        out[idx] = sign;
        m += 1;
    }
    out
}

// ============================================================================
// 2. Layer 2: Analytic Biot–Tolstoy–Medwin (BTM) Edge Diffraction
//    (Svensson, Fred & Vanderkooy, JASA 1999)
// ============================================================================

/// Evaluate the Svensson–Fred–Vanderkooy (JASA 1999) BTM secondary-source line-integral
/// impulse response for a finite diffracting wedge `edge` from `src` to `rec`, accumulated
/// into `ir` at `sample_rate` and speed of sound `c_m_s`.
///
/// Integrates the exact BTM directivity factor `beta(theta_s, theta_r, nu)` over `N_SEG`
/// edge segments (`nu = PI / wedge_angle_rad`, with `nu = 2/3` for a 90° mixing desk).
///
/// The apex peak of the integrand is integrated numerically without a denominator
/// floor; `btm_edge_matches_edwedge1st_ir_reference` pins the total edge integral
/// and the first sample against Svensson's `EDwedge1st_ir.m` reference.
#[allow(clippy::too_many_arguments)]
pub fn add_btm_edge_diffraction(
    edge: &DiffractionEdge,
    src: [f64; 3],
    rec: [f64; 3],
    c_m_s: f64,
    sample_rate: u32,
    t_direct_s: f64,
    pre_delay_s: f64,
    ir: &mut [f64],
) {
    let fs = sample_rate as f64;
    let ex = edge.p1[0] - edge.p0[0];
    let ey = edge.p1[1] - edge.p0[1];
    let ez = edge.p1[2] - edge.p0[2];
    let edge_len = (ex * ex + ey * ey + ez * ez).sqrt();
    if edge_len < 1e-6 || ir.is_empty() {
        return;
    }
    let e_hat = [ex / edge_len, ey / edge_len, ez / edge_len];
    let theta_w = edge.wedge_angle_rad.clamp(1.05 * PI, 1.99 * PI);
    let nu = PI / theta_w;

    // Construct an orthonormal cylindrical frame `(u_hat, v_hat, e_hat)` around the wedge edge
    // where `u_hat` points along wedge face 0 (`theta = 0`) and `v_hat = normalize(u_hat x e_hat)`
    // sweeps through the exterior air region `theta in [0, theta_w]`.
    let cross3 = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let norm3 = |a: [f64; 3]| -> [f64; 3] {
        let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-12);
        [a[0] / n, a[1] / n, a[2] / n]
    };
    let u_raw = if let Some(f0) = edge.face0_dir {
        let proj = f0[0] * e_hat[0] + f0[1] * e_hat[1] + f0[2] * e_hat[2];
        [
            f0[0] - proj * e_hat[0],
            f0[1] - proj * e_hat[1],
            f0[2] - proj * e_hat[2],
        ]
    } else if e_hat[2].abs() < 0.9 {
        cross3(e_hat, [0.0, 0.0, 1.0])
    } else {
        cross3(e_hat, [1.0, 0.0, 0.0])
    };
    let u_hat = norm3(u_raw);
    let v_hat = norm3(cross3(u_hat, e_hat));

    const N_SEG: usize = 48;
    let dz = edge_len / (N_SEG as f64);

    // Distance from direct path for relative level normalization.
    let d_dir = ((src[0] - rec[0]).powi(2) + (src[1] - rec[1]).powi(2) + (src[2] - rec[2]).powi(2))
        .sqrt()
        .max(0.05);

    for seg in 0..N_SEG {
        let u = (seg as f64 + 0.5) * dz;
        let ep = [
            edge.p0[0] + e_hat[0] * u,
            edge.p0[1] + e_hat[1] * u,
            edge.p0[2] + e_hat[2] * u,
        ];
        let vs = [src[0] - ep[0], src[1] - ep[1], src[2] - ep[2]];
        let vr = [rec[0] - ep[0], rec[1] - ep[1], rec[2] - ep[2]];
        let m_dist = (vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2])
            .sqrt()
            .max(1e-4);
        let l_dist = (vr[0] * vr[0] + vr[1] * vr[1] + vr[2] * vr[2])
            .sqrt()
            .max(1e-4);

        // Total propagation time relative to direct wave.
        let t_path = (m_dist + l_dist) / c_m_s;
        let t_rel = pre_delay_s + (t_path - t_direct_s);
        if t_rel < 0.0 {
            continue;
        }
        let smp_f = t_rel * fs;
        let i0 = smp_f.floor() as usize;
        if i0 + 1 >= ir.len() {
            continue;
        }
        let frac = smp_f - (i0 as f64);

        // Cylindrical coordinates `(zs, rs, theta_s)` and `(zr, rr, theta_r)` around the wedge edge.
        let zs = vs[0] * e_hat[0] + vs[1] * e_hat[1] + vs[2] * e_hat[2];
        let zr = vr[0] * e_hat[0] + vr[1] * e_hat[1] + vr[2] * e_hat[2];
        let rs_v = [
            vs[0] - zs * e_hat[0],
            vs[1] - zs * e_hat[1],
            vs[2] - zs * e_hat[2],
        ];
        let rr_v = [
            vr[0] - zr * e_hat[0],
            vr[1] - zr * e_hat[1],
            vr[2] - zr * e_hat[2],
        ];
        let rs = (rs_v[0] * rs_v[0] + rs_v[1] * rs_v[1] + rs_v[2] * rs_v[2])
            .sqrt()
            .max(1e-5);
        let rr = (rr_v[0] * rr_v[0] + rr_v[1] * rr_v[1] + rr_v[2] * rr_v[2])
            .sqrt()
            .max(1e-5);

        let su = rs_v[0] * u_hat[0] + rs_v[1] * u_hat[1] + rs_v[2] * u_hat[2];
        let sv = rs_v[0] * v_hat[0] + rs_v[1] * v_hat[1] + rs_v[2] * v_hat[2];
        let ru = rr_v[0] * u_hat[0] + rr_v[1] * u_hat[1] + rr_v[2] * u_hat[2];
        let rv = rr_v[0] * v_hat[0] + rr_v[1] * v_hat[1] + rr_v[2] * v_hat[2];
        let theta_s = sv.atan2(su).rem_euclid(2.0 * PI).clamp(0.0, theta_w);
        let theta_r = rv.atan2(ru).rem_euclid(2.0 * PI).clamp(0.0, theta_w);

        // Svensson, Fred & Vanderkooy (JASA 1999) Eq. (6)-(8):
        // cosh(eta) = (m*l + zs*zr) / (rs*rr), and the 4 symmetric wedge face angles
        // `pi +- theta_s +- theta_r` (preserving exact Helmholtz reciprocity!).
        let cosh_eta = ((m_dist * l_dist + zs * zr) / (rs * rr)).max(1.000_001);
        let eta = cosh_eta.acosh();
        let cosh_nu_eta = (nu * eta).cosh();

        let angles = [
            PI + theta_s + theta_r,
            PI + theta_s - theta_r,
            PI - theta_s + theta_r,
            PI - theta_s - theta_r,
        ];
        let mut beta = 0.0_f64;
        for &phi in &angles {
            // The apex (`eta -> 0`) is a removable near-singularity, not a pole:
            // a receiver near a zone boundary gives one beta term a peak of
            // order `2/(nu*phi)` that is integrable along the edge. Svensson's
            // `EDwedge1st_ir.m` integrates that peak analytically (Eq. 9 of
            // Svensson 2005); a fixed denominator floor instead caps it. The old
            // `0.08` floor removed 62 % of the edge integral on the ControlRoom
            // desk edge (measured first sample -0.0198 against the reference
            // -0.1609, total -0.218 against -0.589). Only a numerical guard is
            // kept for an exactly singular evaluation.
            // `ABRAS_SABOTAGE_BTM_CLAMP` restores the pre-fix `0.08` denominator
            // floor; the physical denominator keeps only a numerical guard.
            let den_floor = if btm_clamp_sabotage() { 0.08 } else { 1e-12 };
            let den = (cosh_nu_eta - (nu * phi).cos()).max(den_floor);
            beta += (nu * phi).sin() / den;
        }

        // BTM secondary-source amplitude normalized to free-field direct pressure (1 / (4*pi*d_dir)).
        // No output clamp: `EDwedge1st_ir.m` has none, and the old +/-0.08
        // clamp clipped the physical apex sample (-0.1609 expected on this edge).
        let amp = (-nu / (4.0 * PI)) * beta * (dz * d_dir / (m_dist * l_dist));
        // `ABRAS_SABOTAGE_BTM_CLAMP` re-applies the pre-fix ±0.08 output clamp.
        let amp = if btm_clamp_sabotage() {
            amp.clamp(-0.08, 0.08)
        } else {
            amp
        };
        ir[i0] += amp * (1.0 - frac);
        ir[i0 + 1] += amp * frac;
    }
}

// ============================================================================
// 3. Layer 3 (< 500 Hz): 3D Wave-Equation FDTD PDE Solver
//    (Hamilton & Bilbao, IEEE/ACM TASLP 2017) with Acoustic Reciprocity
// ============================================================================

/// Configuration & state for the 3D Standard Rectilinear (SRL) Wave-Equation FDTD Solver.
#[derive(Debug, Clone)]
pub struct FdtdSolver3d {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx_m: f64,
    pub dt_s: f64,
    pub lambda: f64,
    /// Scalar boundary admittance used by the fallback [`Self::simulate`] /
    /// [`Self::simulate_with_cuda`] entry points. Production (the plus room bake)
    /// drives the per-wall [`RoomGeometry::boundary_beta_map`] instead, so a room
    /// with different wall materials does not collapse to this value.
    pub beta_wall: f64,
}

/// Release the single-voxel impulse source from rest.
///
/// The leapfrog update is second order in time, so the state at step 0 is the
/// pair `(p_curr, p_prev)`; `p_prev = p_curr` is the zero-initial-velocity
/// companion state. Leaving `p_prev` at zero is a velocity kick whose uniform
/// (`k = 0`) component sits on a Jordan block of the leapfrog companion at the
/// unit root: it grows linearly with the step count and saturates at a constant
/// pressure offset of roughly 20 % of the peak that never decays. That offset
/// is not a room mode; when the room stitch windows the series it becomes a
/// low-frequency burst at the end of every BRIR. Every FDTD entry point must
/// inject through here so the CPU and CUDA peers start from the same state.
fn inject_impulse_from_rest(p_curr: &mut [f64], p_prev: &mut [f64], src_id: usize) {
    p_curr[src_id] += 1.0;
    // `ABRAS_SABOTAGE_FDTD_ZERO_PREV=1` restores the pre-2026-12 zero companion
    // state (the velocity kick), so `tests/room_bass_contract.rs` can be shown
    // red against the defect before its green counts.
    if fdtd_zero_prev_sabotage() {
        return;
    }
    p_prev.copy_from_slice(p_curr);
}

impl FdtdSolver3d {
    /// Construct a Courant-stable (`lambda = c * dt / dx = 0.55 < 1/sqrt(3)`) 3D FDTD grid
    /// covering `geom.dims_m` with spatial step `dx_m` (`0.114 m` resolves up to `504 Hz` at
    /// `6` points-per-wavelength for ITU-R BS.1116 control rooms).
    pub fn new(geom: &RoomGeometry, c_m_s: f64, dx_m: f64) -> Self {
        let dx = dx_m.clamp(0.07, 0.40);
        let nx = ((geom.dims_m[0] / dx).round() as usize).clamp(8, 128);
        let ny = ((geom.dims_m[1] / dx).round() as usize).clamp(8, 128);
        let nz = ((geom.dims_m[2] / dx).round() as usize).clamp(6, 96);
        let lambda = 0.55_f64; // Strictly below 3D SRL stability limit 1/sqrt(3) ≈ 0.57735
        let dt_s = lambda * dx / c_m_s;
        Self {
            nx,
            ny,
            nz,
            dx_m: dx,
            dt_s,
            lambda,
            // Scene-derived boundary admittance from the per-surface octave
            // absorption at the FDTD band, not the legacy hand-set scalar.
            beta_wall: geom.effective_bass_admittance(ROOM_BAND_FDTD),
        }
    }

    /// Construct a 3D FDTD grid targeting `target_hz` at `6` points-per-wavelength while
    /// keeping the total voxel count within `max_voxels` for large theatrical halls.
    ///
    /// - For `ControlRoom` (`6.0 × 5.0 × 3.0 m = 90 m³`, `max_voxels = 65_000`), selects
    ///   `dx = 0.114 m` (`53 × 44 × 26 = 60,632` voxels, `f_6ppw = 504 Hz`!).
    /// - For `ControlRoom` Production (`target_hz = 670 Hz`, `max_voxels = 260_000`), selects
    ///   `dx = 0.085 m` (`71 × 59 × 35 = 146,615` voxels, `f_6ppw = 676 Hz`!).
    /// - For `TheaterStage` (`12.0 × 9.5 × 5.2 m = 593 m³`, Schroeder freq `53 Hz`), selects
    ///   `dx = 0.209 m` (`57 × 45 × 25 = 64,125` voxels, `f_6ppw = 275 Hz`, `> 5×` Schroeder!).
    pub fn for_room_budget(
        geom: &RoomGeometry,
        c_m_s: f64,
        target_hz: f64,
        max_voxels: usize,
    ) -> Self {
        let dx_target = c_m_s / (6.0 * target_hz.clamp(100.0, 720.0));
        let vol = geom.dims_m[0] * geom.dims_m[1] * geom.dims_m[2];
        let dx_budget = (vol / (max_voxels.max(4_096) as f64)).cbrt();
        Self::new(geom, c_m_s, dx_target.max(dx_budget))
    }

    /// Exact 6 points-per-wavelength valid bandwidth of this 3D FDTD grid in Hz.
    #[inline]
    pub fn max_freq_6ppw(&self, c_m_s: f64) -> f64 {
        c_m_s / (6.0 * self.dx_m)
    }

    #[inline]
    pub fn coord_to_voxel(&self, p: [f64; 3]) -> (usize, usize, usize) {
        let ix = ((p[0] / self.dx_m).round() as isize).clamp(1, (self.nx - 2) as isize) as usize;
        let iy = ((p[1] / self.dx_m).round() as isize).clamp(1, (self.ny - 2) as isize) as usize;
        let iz = ((p[2] / self.dx_m).round() as isize).clamp(1, (self.nz - 2) as isize) as usize;
        (ix, iy, iz)
    }

    #[inline]
    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.ny + j) * self.nz + k
    }

    /// Run ONE 3D FDTD wave simulation with an impulse injected at `src_voxel`, recording
    /// the pressure time-series simultaneously at ALL `receivers` voxels!
    ///
    /// By **Acoustic Reciprocity**, placing the source at the Left ear (run 1) and Right ear
    /// (run 2) records the low-frequency modal room response for every rendered virtual
    /// speaker (the twelve bed positions, or eighteen with the six top channels) in just
    /// 2 FDTD runs!
    /// Run the 3D FDTD wave simulation, optionally offloading the zero-FMA 7-point SRL
    /// stencil to a live NVIDIA GPU via `abras-cuda` when `use_cuda` is true and `--features cuda`
    /// is compiled in. Falls back deterministically to the CPU solver when no GPU is
    /// attached.
    ///
    /// Scalar-boundary kernel: every wall uses
    /// [`FdtdSolver3d::beta_wall`]. The plus room bake enters it through
    /// [`Self::simulate_scene_boundary_cuda`] for admittance-uniform scenes
    /// (the production fast path for a custom room whose six walls share one
    /// material) and directly for callers that have no [`RoomGeometry`];
    /// mixed-wall scenes use the per-wall
    /// [`RoomGeometry::boundary_beta_map`] kernel instead. The two kernels are
    /// bit-identical whenever the map is a single admittance, which is what
    /// makes the dispatch output-neutral.
    pub fn simulate_with_cuda(
        &self,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        use_cuda: bool,
    ) -> Vec<Vec<f64>> {
        #[cfg(feature = "cuda")]
        if use_cuda {
            match crate::blackwell::shared_cuda_runtime() {
                Some(rt) => match self.simulate_on_cuda(&rt, src_voxel, receivers, steps) {
                    Ok(out) => {
                        crate::cuda_report::record_gpu(
                            "fdtd",
                            format!("{}x{}x{} voxels, {steps} steps", self.nx, self.ny, self.nz),
                        );
                        return out;
                    }
                    Err(e) => crate::cuda_report::record_cpu_fallback("fdtd", e),
                },
                None => crate::cuda_report::record_cpu_fallback("fdtd", "CUDA runtime unavailable"),
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = use_cuda;
        self.simulate(src_voxel, receivers, steps)
    }

    /// Execute the entire 3D SRL FDTD wave simulation device-resident on a live CUDA runtime.
    #[cfg(feature = "cuda")]
    pub fn simulate_on_cuda(
        &self,
        rt: &abras_cuda::AbrasCudaRuntime,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
    ) -> std::result::Result<Vec<Vec<f64>>, String> {
        let total = self.nx * self.ny * self.nz;
        let mut p_prev = vec![0.0_f64; total];
        let mut p_curr = vec![0.0_f64; total];
        let lam2 = self.lambda * self.lambda;
        let half_lam_beta = 0.5 * self.lambda * self.beta_wall;
        let src_id = self.idx(src_voxel.0, src_voxel.1, src_voxel.2);
        if steps > 0 {
            inject_impulse_from_rest(&mut p_curr, &mut p_prev, src_id);
        }
        let rec_ids: Vec<usize> = receivers
            .iter()
            .map(|&(i, j, k)| self.idx(i, j, k))
            .collect();
        rt.run_fdtd_3d_simulation(
            &p_prev,
            &p_curr,
            self.nx,
            self.ny,
            self.nz,
            lam2,
            half_lam_beta,
            &rec_ids,
            steps,
        )
    }

    /// CPU 3D SRL FDTD run with the scalar [`FdtdSolver3d::beta_wall`] boundary
    /// on every wall. This is the documented fallback for callers that have no
    /// [`RoomGeometry`]; production uses the per-wall map through
    /// [`Self::simulate_scene_boundary_cuda`].
    pub fn simulate(
        &self,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
    ) -> Vec<Vec<f64>> {
        let total = self.nx * self.ny * self.nz;
        let mut p_prev = vec![0.0_f64; total];
        let mut p_curr = vec![0.0_f64; total];
        let mut p_next = vec![0.0_f64; total];
        let lam2 = self.lambda * self.lambda;
        let center_c = 2.0 - 6.0 * lam2;
        let half_lam_beta = 0.5 * self.lambda * self.beta_wall;

        let src_id = self.idx(src_voxel.0, src_voxel.1, src_voxel.2);
        let rec_ids: Vec<usize> = receivers
            .iter()
            .map(|&(i, j, k)| self.idx(i, j, k))
            .collect();
        let mut out: Vec<Vec<f64>> = vec![vec![0.0_f64; steps]; receivers.len()];
        inject_impulse_from_rest(&mut p_curr, &mut p_prev, src_id);

        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let stride_x = ny * nz;

        #[allow(clippy::needless_range_loop)]
        for step in 0..steps {
            for (r, &rid) in rec_ids.iter().enumerate() {
                out[r][step] = p_curr[rid];
            }

            // Fast branchless interior 7-point 3D SRL stencil (`1..nx-1, 1..ny-1, 1..nz-1`).
            for i in 1..(nx - 1) {
                let i_off = i * stride_x;
                for j in 1..(ny - 1) {
                    let ij_off = i_off + j * nz;
                    for k in 1..(nz - 1) {
                        let id = ij_off + k;
                        let sum_nb = p_curr[id - stride_x]
                            + p_curr[id + stride_x]
                            + p_curr[id - nz]
                            + p_curr[id + nz]
                            + p_curr[id - 1]
                            + p_curr[id + 1];
                        p_next[id] = center_c * p_curr[id] - p_prev[id] + lam2 * sum_nb;
                    }
                }
            }

            // Locally-reacting porous bass-trap boundary planes (Hamilton & Bilbao 2017).
            let update_bnd = |i: usize, j: usize, k: usize, p_next: &mut [f64]| {
                let id = (i * ny + j) * nz + k;
                let pc = p_curr[id];
                let mut lap = 0.0_f64;
                let mut k_bnd = 0u32;
                if i > 0 {
                    lap += p_curr[id - stride_x] - pc;
                } else {
                    k_bnd += 1;
                }
                if i + 1 < nx {
                    lap += p_curr[id + stride_x] - pc;
                } else {
                    k_bnd += 1;
                }
                if j > 0 {
                    lap += p_curr[id - nz] - pc;
                } else {
                    k_bnd += 1;
                }
                if j + 1 < ny {
                    lap += p_curr[id + nz] - pc;
                } else {
                    k_bnd += 1;
                }
                if k > 0 {
                    lap += p_curr[id - 1] - pc;
                } else {
                    k_bnd += 1;
                }
                if k + 1 < nz {
                    lap += p_curr[id + 1] - pc;
                } else {
                    k_bnd += 1;
                }
                let g = half_lam_beta * (k_bnd as f64);
                p_next[id] = (2.0 * pc + lam2 * lap - (1.0 - g) * p_prev[id]) / (1.0 + g);
            };

            // x = 0 and x = nx - 1 faces
            for j in 0..ny {
                for k in 0..nz {
                    update_bnd(0, j, k, &mut p_next);
                    update_bnd(nx - 1, j, k, &mut p_next);
                }
            }
            // y = 0 and y = ny - 1 faces (excluding already-updated x faces)
            for i in 1..(nx - 1) {
                for k in 0..nz {
                    update_bnd(i, 0, k, &mut p_next);
                    update_bnd(i, ny - 1, k, &mut p_next);
                }
            }
            // z = 0 and z = nz - 1 faces (excluding already-updated x and y faces)
            for i in 1..(nx - 1) {
                for j in 1..(ny - 1) {
                    update_bnd(i, j, 0, &mut p_next);
                    update_bnd(i, j, nz - 1, &mut p_next);
                }
            }

            std::mem::swap(&mut p_prev, &mut p_curr);
            std::mem::swap(&mut p_curr, &mut p_next);
        }
        out
    }

    /// Run the 3D SRL scheme with a per-voxel boundary admittance map.
    ///
    /// `beta[id]` is the normalized admittance of the wall each boundary voxel
    /// lies on (`id = (i*ny + j)*nz + k`); interior entries are ignored. This is
    /// the frequency-independent update of [`Self::simulate`] with the scalar
    /// `beta_wall` replaced by the scene's per-surface admittance
    /// ([`RoomGeometry::boundary_beta_map`]), so a room whose walls differ in
    /// absorption no longer collapses to one boundary value. The CUDA peer is
    /// [`Self::simulate_with_beta_map_cuda`] (bit-identical to this CPU path).
    pub fn simulate_with_beta_map(
        &self,
        beta: &[f64],
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.validate_beta_map(beta, src_voxel, receivers)?;
        let total = self.nx * self.ny * self.nz;

        let mut p_prev = vec![0.0_f64; total];
        let mut p_curr = vec![0.0_f64; total];
        let mut p_next = vec![0.0_f64; total];
        let lam2 = self.lambda * self.lambda;
        let center_c = 2.0 - 6.0 * lam2;
        let src_id = self.idx(src_voxel.0, src_voxel.1, src_voxel.2);
        let rec_ids: Vec<usize> = receivers
            .iter()
            .map(|&(i, j, k)| self.idx(i, j, k))
            .collect();
        let mut out: Vec<Vec<f64>> = vec![vec![0.0_f64; steps]; receivers.len()];
        inject_impulse_from_rest(&mut p_curr, &mut p_prev, src_id);

        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let stride_x = ny * nz;

        #[allow(clippy::needless_range_loop)]
        for step in 0..steps {
            for (r, &rid) in rec_ids.iter().enumerate() {
                out[r][step] = p_curr[rid];
            }

            for i in 1..(nx - 1) {
                let i_off = i * stride_x;
                for j in 1..(ny - 1) {
                    let ij_off = i_off + j * nz;
                    for k in 1..(nz - 1) {
                        let id = ij_off + k;
                        let sum_nb = p_curr[id - stride_x]
                            + p_curr[id + stride_x]
                            + p_curr[id - nz]
                            + p_curr[id + nz]
                            + p_curr[id - 1]
                            + p_curr[id + 1];
                        p_next[id] = center_c * p_curr[id] - p_prev[id] + lam2 * sum_nb;
                    }
                }
            }

            let update_bnd = |i: usize, j: usize, k: usize, p_next: &mut [f64]| {
                let id = (i * ny + j) * nz + k;
                let pc = p_curr[id];
                let mut lap = 0.0_f64;
                let mut k_bnd = 0u32;
                if i > 0 {
                    lap += p_curr[id - stride_x] - pc;
                } else {
                    k_bnd += 1;
                }
                if i + 1 < nx {
                    lap += p_curr[id + stride_x] - pc;
                } else {
                    k_bnd += 1;
                }
                if j > 0 {
                    lap += p_curr[id - nz] - pc;
                } else {
                    k_bnd += 1;
                }
                if j + 1 < ny {
                    lap += p_curr[id + nz] - pc;
                } else {
                    k_bnd += 1;
                }
                if k > 0 {
                    lap += p_curr[id - 1] - pc;
                } else {
                    k_bnd += 1;
                }
                if k + 1 < nz {
                    lap += p_curr[id + 1] - pc;
                } else {
                    k_bnd += 1;
                }
                let half_lam_beta = 0.5 * self.lambda * beta[id];
                let g = half_lam_beta * (k_bnd as f64);
                p_next[id] = (2.0 * pc + lam2 * lap - (1.0 - g) * p_prev[id]) / (1.0 + g);
            };

            for j in 0..ny {
                for k in 0..nz {
                    update_bnd(0, j, k, &mut p_next);
                    update_bnd(nx - 1, j, k, &mut p_next);
                }
            }
            for i in 1..(nx - 1) {
                for k in 0..nz {
                    update_bnd(i, 0, k, &mut p_next);
                    update_bnd(i, ny - 1, k, &mut p_next);
                }
            }
            for i in 1..(nx - 1) {
                for j in 1..(ny - 1) {
                    update_bnd(i, j, 0, &mut p_next);
                    update_bnd(i, j, nz - 1, &mut p_next);
                }
            }

            std::mem::swap(&mut p_prev, &mut p_curr);
            std::mem::swap(&mut p_curr, &mut p_next);
        }
        Ok(out)
    }

    fn validate_beta_map(
        &self,
        beta: &[f64],
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
    ) -> Result<(), String> {
        let total = self.nx * self.ny * self.nz;
        if beta.len() != total {
            return Err(format!(
                "beta map has {} entries, grid has {total} voxels",
                beta.len()
            ));
        }
        if beta
            .iter()
            .any(|b| !b.is_finite() || !(0.0..=1.0).contains(b))
        {
            return Err("beta map entries must be finite and in 0.0..=1.0".to_string());
        }
        if src_voxel.0 >= self.nx || src_voxel.1 >= self.ny || src_voxel.2 >= self.nz {
            return Err(format!("source voxel {src_voxel:?} is outside the grid"));
        }
        for &rec in receivers {
            if rec.0 >= self.nx || rec.1 >= self.ny || rec.2 >= self.nz {
                return Err(format!("receiver voxel {rec:?} is outside the grid"));
            }
        }
        Ok(())
    }

    /// [`Self::simulate_with_beta_map`] with opt-in CUDA offload.
    ///
    /// With `use_cuda` and a live device the per-voxel admittance map runs in
    /// `abras_fdtd_beta_map_step_f64`, which evaluates the same IEEE operations
    /// in the same order and is bit-identical to the CPU path; otherwise (or
    /// on device failure) the CPU solver runs.
    pub fn simulate_with_beta_map_cuda(
        &self,
        beta: &[f64],
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        use_cuda: bool,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.validate_beta_map(beta, src_voxel, receivers)?;
        #[cfg(feature = "cuda")]
        if use_cuda {
            let total = self.nx * self.ny * self.nz;
            let mut p_curr = vec![0.0_f64; total];
            let mut p_prev = vec![0.0_f64; total];
            inject_impulse_from_rest(
                &mut p_curr,
                &mut p_prev,
                self.idx(src_voxel.0, src_voxel.1, src_voxel.2),
            );
            let rec_ids: Vec<usize> = receivers
                .iter()
                .map(|&(i, j, k)| self.idx(i, j, k))
                .collect();
            if let Some(out) = crate::try_run_fdtd_beta_map_gpu(
                &p_prev,
                &p_curr,
                beta,
                self.nx,
                self.ny,
                self.nz,
                self.lambda * self.lambda,
                self.lambda,
                &rec_ids,
                steps,
            ) {
                return Ok(out);
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = use_cuda;
        self.simulate_with_beta_map(beta, src_voxel, receivers, steps)
    }

    /// Run the high-level scene boundary: per-voxel admittance derived from the
    /// room's per-surface absorption at octave `band`.
    pub fn simulate_scene_boundary(
        &self,
        geom: &RoomGeometry,
        band: usize,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let beta = geom.boundary_beta_map(self, band);
        self.simulate_with_beta_map(&beta, src_voxel, receivers, steps)
    }

    /// [`Self::simulate_scene_boundary`] with opt-in CUDA offload; the map is
    /// built on the host and the per-voxel step runs on the device when
    /// `use_cuda` is set and a runtime exists.
    ///
    /// Admittance-uniform scenes — every wall carries the same
    /// [`RoomGeometry::wall_admittance`] at `band` (an anechoic shell or any
    /// custom room whose six walls share one material) — are dispatched to
    /// [`Self::simulate_with_cuda`] instead. Their map is exactly the scalar
    /// `{0 interior, beta boundary}` field, and the scalar kernel evaluates
    /// the same IEEE operations in the same order, so the `fdtd_3d` device
    /// step and the per-voxel step are bit-identical there
    /// (`room::tests::uniform_wall_room_dispatches_through_the_uniform_kernel_bit_exact`;
    /// GPU peer `room::tests::gpu_fdtd_uniform_matches_cpu_bit_exact`). That
    /// is the production caller of the uniform kernel. Mixed-wall scenes keep
    /// the per-wall [`RoomGeometry::boundary_beta_map`] kernel unchanged.
    pub fn simulate_scene_boundary_cuda(
        &self,
        geom: &RoomGeometry,
        band: usize,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        use_cuda: bool,
    ) -> Result<Vec<Vec<f64>>, String> {
        let beta = geom.boundary_beta_map(self, band);
        let wall_beta: [f64; 6] = std::array::from_fn(|w| geom.wall_admittance(w, band));
        let uniform = !fdtd_scalar_boundary_sabotage()
            && (uniform_boundary_dispatch_sabotage()
                || wall_beta
                    .iter()
                    .all(|b| b.to_bits() == wall_beta[0].to_bits()));
        if uniform {
            self.validate_beta_map(&beta, src_voxel, receivers)?;
            let mut solver = self.clone();
            solver.beta_wall = wall_beta[0];
            return Ok(solver.simulate_with_cuda(src_voxel, receivers, steps, use_cuda));
        }
        self.simulate_with_beta_map_cuda(&beta, src_voxel, receivers, steps, use_cuda)
    }

    /// Run the high-level scene boundary through the passive RLC path: one
    /// material per wall derived from its absorption
    /// ([`RoomGeometry::rlc_boundary`]) and the matching per-voxel map.
    ///
    /// Verification-only: no preset or pipeline option selects the
    /// frequency-dependent RLC boundary. The production bake solves one
    /// octave band with a real per-wall admittance
    /// ([`Self::simulate_scene_boundary_cuda`]), and
    /// [`RoomGeometry::rlc_boundary`] does not fit branch `d`/`f` values from a
    /// material's octave absorption curve, so these runs are the reference
    /// model for the constant-admittance update rather than a shipped scheme.
    pub fn simulate_scene_rlc(
        &self,
        geom: &RoomGeometry,
        band: usize,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let (materials, map) = geom.rlc_boundary(self, band);
        self.simulate_with_rlc_boundary(src_voxel, receivers, steps, &materials, &map)
    }

    /// [`Self::simulate_scene_rlc`] with opt-in CUDA offload; the materials and
    /// per-voxel index map are built on the host and the branch solve runs on
    /// the device when `use_cuda` is set and a runtime exists.
    ///
    /// Verification-only, like [`Self::simulate_scene_rlc`]: the device step
    /// `abras_fdtd_rlc_step_f64` is the bit-exact twin of [`Self::run_rlc`]
    /// (`room::tests::gpu_fdtd_beta_and_rlc_match_cpu_bit_exact`) and has no
    /// production caller, because the bake's FDTD layer is the real-valued
    /// per-wall kernel.
    pub fn simulate_scene_rlc_cuda(
        &self,
        geom: &RoomGeometry,
        band: usize,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        use_cuda: bool,
    ) -> Result<Vec<Vec<f64>>, String> {
        let (materials, map) = geom.rlc_boundary(self, band);
        self.simulate_with_rlc_boundary_cuda(
            src_voxel, receivers, steps, &materials, &map, use_cuda,
        )
    }
}

// ----------------------------------------------------------------------------
// 3b. Passive frequency-dependent locally reacting boundaries (RLC branches)
// ----------------------------------------------------------------------------
//
// The frequency-independent update above is the `M = 1, D = F = 0` special
// case of the general impedance-boundary scheme of
//
//   B. Hamilton, "Finite Volume Modelling of Sound Propagation in Rooms,"
//   Ph.D. thesis, Queen's University Belfast, 2016, §3.4, Eqs. (3.128)–(3.142),
//
// also summarised in B. Hamilton, C. J. Webb, N. Fletcher and S. Bilbao,
// "Finite difference room acoustics simulation with general impedance
// boundaries and viscothermal losses in air," ISMRA 2016, Eqs. (3), (8), (9).
// Each boundary
// material is a set of parallel series-RLC branches,
//
//   p = L_m ∂t v_m + R_m v_m + g_m / C_m,   ∂t g_m = v_m,   v = Σ_m v_m,
//
// discretised with the bilinear (trapezoidal) rule. In the thesis
// normalisation the dimensionless coefficients are
//
//   D = L / (rho c)  [s],   E = R / (rho c)  [-],   F = 1 / (rho c C)  [1/s],
//
// and each branch contributes
//
//   α = (D/k + E/2 + k F/4)^-1,
//   a = (λ/4) K̄ Σ α,
//   Ψ⁺ = [(2 − λ²K_in) Ψ + (a − 1) Ψ⁻ + λ² Q̃
//         − c λ K̄ Σ α (D v̂ − (k F/2) ĝ)] / (1 + a),               (3.139)
//   v̂⁺ = α [(Ψ⁺ − Ψ⁻)/(2 c k) + (D/k − E/2 − k F/4) v̂ − F ĝ],     (3.141)
//   ĝ⁺ = ĝ + (k/2)(v̂⁺ + v̂),                                       (3.142)
//
// with k = Ts, λ = c k / X, K_in the number of in-domain neighbours,
// K̄ = 6 − K_in the number of missing neighbours, and Q̃ the sum of Ψ over the
// in-domain neighbours. The auxiliary states v̂ and ĝ have units
// m/s and m, and start at zero. For D = F = 0 the scheme collapses exactly to
// Eq. (3.101) — the update used by `simulate`, with β = 1/E — and the branch
// equations are not needed.
//
// Passive branches (D, E, F ≥ 0) keep the discrete energy non-increasing:
// the stored boundary energy is (Z0/2) Σ h² Σ q (D v̂² + F ĝ²) and the
// accumulated wall loss is Z0 Σ h² Σ q E (µt v̂)² (thesis Eqs. (3.131)–(3.133)),
// so the CFL condition λ ≤ 1/√3 is the only time-step constraint.
//
// Note: Eq. (9) of the ISMRA summary prints d^(m) = 2D̂ − Ê − 0.5F̂ without
// the denominator that its own (8b) requires; the thesis form above is used
// because it is dimensionally consistent, carries the energy proof, and
// reduces to the existing boundary update.

/// One series RLC branch of a locally reacting boundary, in the thesis
/// normalisation `D = L/(rho c)`, `E = R/(rho c)`, `F = 1/(rho c C)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FdtdRlcBranch {
    /// Specific acoustic mass term `D = L/(rho c)` in seconds.
    pub d_s: f64,
    /// Specific acoustic resistance term `E = R/(rho c)`, dimensionless.
    pub e: f64,
    /// Specific acoustic compliance term `F = 1/(rho c C)` in s⁻¹.
    pub f_per_s: f64,
}

impl FdtdRlcBranch {
    /// Build from specific acoustic mass `l` (kg/m), resistance
    /// `r` (kg/(m² s)) and compliance `c` (m² s²/kg), with `Z0 = rho c`.
    pub fn from_specific_impedance(
        l: f64,
        r: f64,
        c: f64,
        rho: f64,
        c_sound: f64,
    ) -> Result<Self, String> {
        if !(l.is_finite()
            && r.is_finite()
            && c.is_finite()
            && rho.is_finite()
            && c_sound.is_finite())
            || l < 0.0
            || r < 0.0
            || c <= 0.0
            || rho <= 0.0
            || c_sound <= 0.0
        {
            return Err(
                "RLC branch needs finite l,r >= 0, c > 0, rho > 0, c_sound > 0".to_string(),
            );
        }
        let z0 = rho * c_sound;
        Ok(Self {
            d_s: l / z0,
            e: r / z0,
            f_per_s: 1.0 / (z0 * c),
        })
    }

    /// Branch coefficients `(α, D/k − E/2 − k F/4)` for time step `k`.
    #[inline]
    fn coefficients(&self, k: f64) -> Option<(f64, f64)> {
        if !self.d_s.is_finite() || !self.e.is_finite() || !self.f_per_s.is_finite() {
            return None;
        }
        if self.d_s < 0.0 || self.e < 0.0 || self.f_per_s < 0.0 {
            return None;
        }
        let den = self.d_s / k + 0.5 * self.e + 0.25 * k * self.f_per_s;
        if !den.is_finite() || den <= 0.0 {
            return None;
        }
        Some((
            1.0 / den,
            self.d_s / k - 0.5 * self.e - 0.25 * k * self.f_per_s,
        ))
    }
}

impl FdtdSolver3d {
    /// Validate a per-voxel RLC boundary configuration for this grid.
    fn validate_rlc_boundary(
        &self,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        materials: &[Vec<FdtdRlcBranch>],
        material_of_voxel: &[u16],
    ) -> Result<(), String> {
        let total = self.nx * self.ny * self.nz;
        if material_of_voxel.len() != total {
            return Err(format!(
                "material_of_voxel has {} entries, grid has {total} voxels",
                material_of_voxel.len()
            ));
        }
        for (mi, branches) in materials.iter().enumerate() {
            for (bi, br) in branches.iter().enumerate() {
                if br.coefficients(self.dt_s).is_none() {
                    return Err(format!(
                        "material {mi} branch {bi}: coefficients {:?} are not passive",
                        br
                    ));
                }
            }
        }
        let in_grid = |(i, j, k): (usize, usize, usize)| i < self.nx && j < self.ny && k < self.nz;
        if !in_grid(src_voxel) {
            return Err(format!("source voxel {src_voxel:?} is outside the grid"));
        }
        for &rec in receivers {
            if !in_grid(rec) {
                return Err(format!("receiver voxel {rec:?} is outside the grid"));
            }
        }
        // Every boundary node needs a material index; interior entries are ignored.
        for i in 0..self.nx {
            for j in 0..self.ny {
                for k in 0..self.nz {
                    let on_shell = i == 0
                        || i + 1 == self.nx
                        || j == 0
                        || j + 1 == self.ny
                        || k == 0
                        || k + 1 == self.nz;
                    if on_shell {
                        let id = (i * self.ny + j) * self.nz + k;
                        let mi = material_of_voxel[id] as usize;
                        if mi >= materials.len() {
                            return Err(format!(
                                "boundary voxel {i},{j},{k} has material index {} but only {} materials were supplied",
                                material_of_voxel[id],
                                materials.len()
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Run the 3D SRL scheme with passive frequency-dependent boundaries.
    ///
    /// `materials[m]` lists the parallel RLC branches of material `m`.
    /// `material_of_voxel[id]` selects the material for every boundary voxel
    /// (`id = (i*ny + j)*nz + k`); interior entries are ignored. A material
    /// with no branches is a rigid (lossless) wall. This entry point is
    /// CPU-only; [`Self::simulate_with_rlc_boundary_cuda`] adds the opt-in GPU
    /// step (`abras_fdtd_rlc_step_f64`, bit-identical to this solver).
    pub fn simulate_with_rlc_boundary(
        &self,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        materials: &[Vec<FdtdRlcBranch>],
        material_of_voxel: &[u16],
    ) -> Result<Vec<Vec<f64>>, String> {
        self.run_rlc(
            src_voxel,
            receivers,
            steps,
            materials,
            material_of_voxel,
            false,
        )
        .map(|(out, _)| out)
    }

    /// [`Self::simulate_with_rlc_boundary`] with opt-in CUDA offload.
    ///
    /// The host packs the same `FdtdRlcBranch::coefficients(dt)` values and the
    /// same material-major layout that [`Self::run_rlc`] uses, so the device
    /// step `abras_fdtd_rlc_step_f64` is bit-identical to the CPU solver. On
    /// device failure the CPU path runs unchanged.
    pub fn simulate_with_rlc_boundary_cuda(
        &self,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        materials: &[Vec<FdtdRlcBranch>],
        material_of_voxel: &[u16],
        use_cuda: bool,
    ) -> Result<Vec<Vec<f64>>, String> {
        #[cfg(feature = "cuda")]
        if use_cuda {
            self.validate_rlc_boundary(src_voxel, receivers, materials, material_of_voxel)?;
            let total = self.nx * self.ny * self.nz;
            let mb = materials.iter().map(Vec::len).max().unwrap_or(0);
            let mut alpha = vec![0.0_f64; materials.len() * mb];
            let mut dc = vec![0.0_f64; materials.len() * mb];
            let mut d_s = vec![0.0_f64; materials.len() * mb];
            let mut f_per_s = vec![0.0_f64; materials.len() * mb];
            for (m, branches) in materials.iter().enumerate() {
                for (b, br) in branches.iter().enumerate() {
                    let c = m * mb + b;
                    // Validated above, so `coefficients` cannot fail here.
                    let (a_b, d_b) = br.coefficients(self.dt_s).unwrap_or((0.0, 0.0));
                    alpha[c] = a_b;
                    dc[c] = d_b;
                    d_s[c] = br.d_s;
                    f_per_s[c] = br.f_per_s;
                }
            }
            let mat_of_voxel: Vec<i32> = material_of_voxel.iter().map(|&m| i32::from(m)).collect();
            let mat_n_branches: Vec<i32> = materials.iter().map(|m| m.len() as i32).collect();
            let mut p_curr = vec![0.0_f64; total];
            let mut p_prev = vec![0.0_f64; total];
            inject_impulse_from_rest(
                &mut p_curr,
                &mut p_prev,
                self.idx(src_voxel.0, src_voxel.1, src_voxel.2),
            );
            let rec_ids: Vec<usize> = receivers
                .iter()
                .map(|&(i, j, k)| self.idx(i, j, k))
                .collect();
            let c_sound = self.lambda * self.dx_m / self.dt_s;
            if let Some(out) = crate::try_run_fdtd_rlc_gpu(
                &p_prev,
                &p_curr,
                &mat_of_voxel,
                &mat_n_branches,
                &alpha,
                &dc,
                &d_s,
                &f_per_s,
                mb,
                self.nx,
                self.ny,
                self.nz,
                self.lambda * self.lambda,
                self.lambda,
                c_sound,
                self.dt_s,
                &rec_ids,
                steps,
            ) {
                return Ok(out);
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = use_cuda;
        self.simulate_with_rlc_boundary(src_voxel, receivers, steps, materials, material_of_voxel)
    }

    /// As [`Self::simulate_with_rlc_boundary`], but returns the field energy
    ///
    /// `H = Σ (p⁺ − p)² + λ² Σ_edges (p⁺ᵢ − p⁺ⱼ)(pᵢ − pⱼ)`
    ///
    /// after every step. `H` is exactly conserved by the lossless interior
    /// scheme and is used by the stability tests; passive boundaries must not
    /// let it exceed its initial value.
    pub fn rlc_boundary_energy(
        &self,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        materials: &[Vec<FdtdRlcBranch>],
        material_of_voxel: &[u16],
    ) -> Result<Vec<f64>, String> {
        self.run_rlc(
            src_voxel,
            receivers,
            steps,
            materials,
            material_of_voxel,
            true,
        )
        .map(|(_, energy)| energy)
    }

    fn run_rlc(
        &self,
        src_voxel: (usize, usize, usize),
        receivers: &[(usize, usize, usize)],
        steps: usize,
        materials: &[Vec<FdtdRlcBranch>],
        material_of_voxel: &[u16],
        record_energy: bool,
    ) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
        self.validate_rlc_boundary(src_voxel, receivers, materials, material_of_voxel)?;
        let total = self.nx * self.ny * self.nz;
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let stride_x = ny * nz;
        let k = self.dt_s;
        let lambda = self.lambda;
        let lam2 = lambda * lambda;
        let c_sound = lambda * self.dx_m / k;
        // Per material, per branch: α and D/k − E/2 − kF/4.
        let mut alpha: Vec<Vec<f64>> = Vec::with_capacity(materials.len());
        let mut dc: Vec<Vec<f64>> = Vec::with_capacity(materials.len());
        let mut mb = 0usize;
        for branches in materials {
            let mut a_row = Vec::with_capacity(branches.len());
            let mut d_row = Vec::with_capacity(branches.len());
            for br in branches {
                // Validated above, so `coefficients` cannot fail here.
                let (a_b, d_b) = br.coefficients(k).unwrap_or((0.0, 0.0));
                a_row.push(a_b);
                d_row.push(d_b);
            }
            mb = mb.max(branches.len());
            alpha.push(a_row);
            dc.push(d_row);
        }

        let mut p_prev = vec![0.0_f64; total];
        let mut p_curr = vec![0.0_f64; total];
        let mut p_next = vec![0.0_f64; total];
        let mut v = vec![0.0_f64; total * mb];
        let mut g = vec![0.0_f64; total * mb];
        let src_id = self.idx(src_voxel.0, src_voxel.1, src_voxel.2);
        let rec_ids: Vec<usize> = receivers
            .iter()
            .map(|&(i, j, k)| self.idx(i, j, k))
            .collect();
        let mut out: Vec<Vec<f64>> = vec![vec![0.0_f64; steps]; receivers.len()];
        let mut energy = Vec::with_capacity(if record_energy { steps } else { 0 });
        inject_impulse_from_rest(&mut p_curr, &mut p_prev, src_id);

        #[allow(clippy::too_many_arguments)]
        let update_bnd = |i: usize,
                          j: usize,
                          kk: usize,
                          pc_slice: &[f64],
                          pp_slice: &[f64],
                          p_next: &mut [f64],
                          v: &mut [f64],
                          g: &mut [f64]| {
            let id = (i * ny + j) * nz + kk;
            let mat = material_of_voxel[id] as usize;
            let branches = &materials[mat];
            let pc = pc_slice[id];
            // K̄ = number of neighbours outside the domain (thesis Eq. 3.99);
            // Q̃ sums Ψ over the in-domain neighbours only.
            let mut q = 0.0_f64;
            let mut count = 0.0_f64;
            if i > 0 {
                q += pc_slice[id - stride_x];
            } else {
                count += 1.0;
            }
            if i + 1 < nx {
                q += pc_slice[id + stride_x];
            } else {
                count += 1.0;
            }
            if j > 0 {
                q += pc_slice[id - nz];
            } else {
                count += 1.0;
            }
            if j + 1 < ny {
                q += pc_slice[id + nz];
            } else {
                count += 1.0;
            }
            if kk > 0 {
                q += pc_slice[id - 1];
            } else {
                count += 1.0;
            }
            if kk + 1 < nz {
                q += pc_slice[id + 1];
            } else {
                count += 1.0;
            }
            let k_in = 6.0 - count;
            let mut a = 0.0_f64;
            let mut branch_sum = 0.0_f64;
            for (m, br) in branches.iter().enumerate() {
                let am = alpha[mat][m];
                a += am;
                let idx = id * mb + m;
                branch_sum += am * (br.d_s * v[idx] - 0.5 * k * br.f_per_s * g[idx]);
            }
            a *= 0.25 * lambda * count;
            let pn = ((2.0 - lam2 * k_in) * pc + (a - 1.0) * pp_slice[id] + lam2 * q
                - c_sound * lambda * count * branch_sum)
                / (1.0 + a);
            p_next[id] = pn;
            for (m, br) in branches.iter().enumerate() {
                let idx = id * mb + m;
                let v_old = v[idx];
                let g_old = g[idx];
                // `ABRAS_SABOTAGE_RLC_FEEDBACK` drops the centred-difference
                // factor 2, so the branch no longer matches the constant-beta
                // update.
                let drive_den = if rlc_feedback_sabotage() {
                    c_sound * k
                } else {
                    2.0 * c_sound * k
                };
                let v_new = alpha[mat][m]
                    * ((pn - pp_slice[id]) / drive_den + dc[mat][m] * v_old - br.f_per_s * g_old);
                g[idx] = g_old + 0.5 * k * (v_new + v_old);
                v[idx] = v_new;
            }
        };

        for step in 0..steps {
            for (row, &rid) in out.iter_mut().zip(&rec_ids) {
                row[step] = p_curr[rid];
            }

            for i in 1..(nx - 1) {
                let i_off = i * stride_x;
                for j in 1..(ny - 1) {
                    let ij_off = i_off + j * nz;
                    for kk in 1..(nz - 1) {
                        let id = ij_off + kk;
                        let sum_nb = p_curr[id - stride_x]
                            + p_curr[id + stride_x]
                            + p_curr[id - nz]
                            + p_curr[id + nz]
                            + p_curr[id - 1]
                            + p_curr[id + 1];
                        // `ABRAS_SABOTAGE_FDTD_CONSERVATION` drops the
                        // `- p_prev` term, breaking exact discrete-energy
                        // conservation (reds the rigid-boundary energy test).
                        let prev_term = if fdtd_conservation_sabotage() {
                            0.0
                        } else {
                            p_prev[id]
                        };
                        p_next[id] = (2.0 - 6.0 * lam2) * p_curr[id] - prev_term + lam2 * sum_nb;
                    }
                }
            }

            for j in 0..ny {
                for kk in 0..nz {
                    update_bnd(0, j, kk, &p_curr, &p_prev, &mut p_next, &mut v, &mut g);
                    update_bnd(nx - 1, j, kk, &p_curr, &p_prev, &mut p_next, &mut v, &mut g);
                }
            }
            for i in 1..(nx - 1) {
                for kk in 0..nz {
                    update_bnd(i, 0, kk, &p_curr, &p_prev, &mut p_next, &mut v, &mut g);
                    update_bnd(i, ny - 1, kk, &p_curr, &p_prev, &mut p_next, &mut v, &mut g);
                }
            }
            for i in 1..(nx - 1) {
                for j in 1..(ny - 1) {
                    update_bnd(i, j, 0, &p_curr, &p_prev, &mut p_next, &mut v, &mut g);
                    update_bnd(i, j, nz - 1, &p_curr, &p_prev, &mut p_next, &mut v, &mut g);
                }
            }

            std::mem::swap(&mut p_prev, &mut p_curr);
            std::mem::swap(&mut p_curr, &mut p_next);

            if record_energy {
                energy.push(discrete_field_energy(
                    &p_curr, &p_prev, nx, ny, nz, stride_x, lam2,
                ));
            }
        }
        Ok((out, energy))
    }
}

/// Discrete field energy of the 7-point SRL scheme (twice the usual scale):
/// `Σ (p⁺ − p)² + λ² Σ_edges (p⁺ᵢ − p⁺ⱼ)(pᵢ − pⱼ)`. Exactly conserved by the
/// lossless interior update.
fn discrete_field_energy(
    p_curr: &[f64],
    p_prev: &[f64],
    nx: usize,
    ny: usize,
    nz: usize,
    stride_x: usize,
    lam2: f64,
) -> f64 {
    let mut e = 0.0_f64;
    for id in 0..p_curr.len() {
        let d = p_curr[id] - p_prev[id];
        e += d * d;
    }
    let mut pot = 0.0_f64;
    for i in 0..nx {
        let i_off = i * stride_x;
        for j in 0..ny {
            let ij_off = i_off + j * nz;
            for k in 0..nz {
                let id = ij_off + k;
                if i + 1 < nx {
                    pot +=
                        (p_curr[id] - p_curr[id + stride_x]) * (p_prev[id] - p_prev[id + stride_x]);
                }
                if j + 1 < ny {
                    pot += (p_curr[id] - p_curr[id + nz]) * (p_prev[id] - p_prev[id + nz]);
                }
                if k + 1 < nz {
                    pot += (p_curr[id] - p_curr[id + 1]) * (p_prev[id] - p_prev[id + 1]);
                }
            }
        }
    }
    e + lam2 * pot
}

#[cfg(test)]
mod fdtd_rlc_tests {
    use super::*;

    fn solver() -> FdtdSolver3d {
        FdtdSolver3d {
            nx: 12,
            ny: 10,
            nz: 8,
            dx_m: 0.1,
            dt_s: 0.55 * 0.1 / 343.0,
            lambda: 0.55,
            beta_wall: 0.3,
        }
    }

    fn all_voxels(total: usize, material: u16) -> Vec<u16> {
        vec![material; total]
    }

    #[test]
    fn branch_coefficients_follow_the_thesis_equations() {
        let k = 1.6e-4_f64;
        let br = FdtdRlcBranch {
            d_s: 2.0e-4,
            e: 0.5,
            f_per_s: 0.0,
        };
        let (alpha, dc) = br.coefficients(k).expect("passive branch");
        let den = 2.0e-4 / k + 0.5 * 0.5;
        assert!((alpha - 1.0 / den).abs() < 1e-12, "alpha {alpha}");
        assert!((dc - (2.0e-4 / k - 0.25)).abs() < 1e-12, "dc {dc}");
    }

    #[test]
    fn branch_from_specific_impedance_uses_the_characteristic_impedance() {
        let rho = 1.2_f64;
        let c = 343.0_f64;
        let z0 = rho * c;
        let br = FdtdRlcBranch::from_specific_impedance(0.02, 800.0, 1e-6, rho, c)
            .expect("valid material");
        assert!((br.d_s - 0.02 / z0).abs() < 1e-15);
        assert!((br.e - 800.0 / z0).abs() < 1e-12);
        assert!((br.f_per_s - 1.0 / (z0 * 1e-6)).abs() < 1e-6);
        assert!(FdtdRlcBranch::from_specific_impedance(-1.0, 1.0, 1.0, rho, c).is_err());
        assert!(FdtdRlcBranch::from_specific_impedance(0.0, 0.0, 0.0, rho, c).is_err());
    }

    #[test]
    fn rlc_boundary_with_one_resistor_reduces_to_the_constant_beta_update() {
        let s = solver();
        let total = s.nx * s.ny * s.nz;
        let src = (3, 3, 3);
        let recs = [(8, 6, 5), (2, 7, 2), (10, 2, 6)];
        let steps = 600;
        let constant = s.simulate(src, &recs, steps);
        // D = F = 0 gives the frequency-independent update with gamma = 1/E,
        // which is `simulate` with beta_wall = gamma (thesis Eq. (3.101)).
        let materials = vec![vec![FdtdRlcBranch {
            d_s: 0.0,
            e: 1.0 / s.beta_wall,
            f_per_s: 0.0,
        }]];
        let rlc = s
            .simulate_with_rlc_boundary(src, &recs, steps, &materials, &all_voxels(total, 0))
            .expect("valid boundary");
        let peak = constant
            .iter()
            .flatten()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        let max_diff = constant
            .iter()
            .zip(&rlc)
            .flat_map(|(a, b)| a.iter().zip(b))
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(peak > 1e-3, "source did not excite the grid: peak {peak:e}");
        assert!(
            max_diff <= 1e-9 * peak,
            "max diff {max_diff:e} vs peak {peak:e}"
        );
    }

    #[test]
    fn rigid_boundary_conserves_the_discrete_field_energy() {
        let s = solver();
        let total = s.nx * s.ny * s.nz;
        let materials = vec![Vec::new()]; // no branches: rigid wall
        let energy = s
            .rlc_boundary_energy(
                (5, 4, 3),
                &[(7, 5, 4)],
                400,
                &materials,
                &all_voxels(total, 0),
            )
            .expect("valid boundary");
        assert_eq!(energy.len(), 400);
        let e0 = energy[0];
        assert!(e0 > 1e-6 && e0.is_finite(), "initial energy {e0:e}");
        for (n, &e) in energy.iter().enumerate() {
            assert!(e.is_finite(), "step {n}: non-finite energy");
            assert!(
                (e - e0).abs() <= 1e-9 * e0,
                "step {n}: energy {e:e} drifted from {e0:e}"
            );
        }
    }

    #[test]
    fn passive_rlc_boundary_does_not_amplify_the_field_energy() {
        let s = solver();
        let total = s.nx * s.ny * s.nz;
        // A resonant branch (mass, resistance and compliance together): the
        // stored-energy feedback is what the sign and bracket of Eq. (3.141)
        // control, so this case discriminates them.
        let materials = vec![vec![FdtdRlcBranch {
            d_s: 2.0e-4,
            e: 0.5,
            f_per_s: 300.0,
        }]];
        let energy = s
            .rlc_boundary_energy(
                (4, 3, 2),
                &[(8, 6, 5)],
                3000,
                &materials,
                &all_voxels(total, 0),
            )
            .expect("valid boundary");
        let e0 = energy[0];
        assert!(e0 > 0.0 && e0.is_finite(), "initial energy {e0:e}");
        for (n, &e) in energy.iter().enumerate() {
            assert!(e.is_finite(), "step {n}: non-finite energy");
            assert!(
                e <= e0 * (1.0 + 1e-9),
                "step {n}: energy {e:e} exceeded initial {e0:e}"
            );
        }
        let last = *energy.last().expect("non-empty");
        assert!(
            last < 0.5 * e0,
            "boundary did not absorb: {last:e} vs {e0:e}"
        );
    }

    #[test]
    fn material_map_applies_different_branches_per_boundary_voxel() {
        let s = solver();
        let total = s.nx * s.ny * s.nz;
        let src = (5, 4, 3);
        let recs = [(8, 5, 4)];
        let materials = vec![
            Vec::new(), // material 0: rigid
            vec![FdtdRlcBranch {
                d_s: 0.0,
                e: 1.0,
                f_per_s: 0.0,
            }], // material 1: resistive, beta = 1
        ];
        // Only the x = 0 face is rigid; every other boundary voxel is resistive.
        let mut mixed = all_voxels(total, 1);
        for j in 0..s.ny {
            for k in 0..s.nz {
                mixed[j * s.nz + k] = 0;
            }
        }
        let uniform = all_voxels(total, 1);
        let a = s
            .simulate_with_rlc_boundary(src, &recs, 300, &materials, &mixed)
            .expect("mixed map");
        let b = s
            .simulate_with_rlc_boundary(src, &recs, 300, &materials, &uniform)
            .expect("uniform map");
        let peak = b[0].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let diff = a[0]
            .iter()
            .zip(&b[0])
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(peak > 1e-3, "source did not excite the grid: peak {peak:e}");
        assert!(
            diff > 1e-2 * peak,
            "per-voxel material map had no effect: diff {diff:e} peak {peak:e}"
        );
    }

    #[test]
    fn rlc_boundary_changes_the_spectral_tilt_relative_to_constant_beta() {
        let s = solver();
        let total = s.nx * s.ny * s.nz;
        let steps = 4096;
        let src = (3, 3, 3);
        let recs = [(8, 6, 5)];
        let e = 0.3_f64;
        // Constant beta equal to the RLC branch's high-frequency limit 1/E.
        let mut constant_solver = s.clone();
        constant_solver.beta_wall = 1.0 / e;
        let constant = constant_solver.simulate(src, &recs, steps);
        let materials = vec![vec![FdtdRlcBranch {
            d_s: 0.0,
            e,
            f_per_s: 300.0,
        }]];
        let rlc = s
            .simulate_with_rlc_boundary(src, &recs, steps, &materials, &all_voxels(total, 0))
            .expect("valid boundary");
        let ratio = |ir: &[f64]| {
            let spec = crate::fft::rfft(ir);
            let fs = 1.0 / s.dt_s;
            let bin = |f: f64| {
                ((f * ir.len() as f64 / fs).round() as usize).min(spec.len().saturating_sub(1))
            };
            let band = |lo: usize, hi: usize| spec[lo..hi].iter().map(|c| c.norm_sq()).sum::<f64>();
            let lf = band(bin(80.0), bin(400.0));
            let hf = band(bin(800.0), bin(2000.0));
            hf / lf
        };
        let r_const = ratio(&constant[0]);
        let r_rlc = ratio(&rlc[0]);
        assert!(
            r_const.is_finite() && r_rlc.is_finite() && r_const > 0.0,
            "ratios {r_const:e} {r_rlc:e}"
        );
        // The invariant is that the resonant branch is not a no-op. Which way it
        // tilts is not physical: the constant-beta comparison used to look
        // "darker" only because the old zero `p_prev` left a boundary-dependent
        // DC plateau in the 80-400 Hz band, so assert a clear two-sided gap.
        assert!(
            (r_rlc - r_const).abs() > 0.1 * r_const,
            "RLC spectral tilt {r_rlc:e} vs constant-beta {r_const:e}"
        );
    }

    #[test]
    fn invalid_rlc_branches_and_material_maps_are_rejected() {
        let s = solver();
        let total = s.nx * s.ny * s.nz;
        let src = (3, 3, 3);
        let recs = [(5, 5, 5)];
        let run = |materials: &[Vec<FdtdRlcBranch>], map: &[u16]| {
            s.simulate_with_rlc_boundary(src, &recs, 10, materials, map)
        };
        let negative = vec![vec![FdtdRlcBranch {
            d_s: 0.0,
            e: -0.1,
            f_per_s: 0.0,
        }]];
        assert!(run(&negative, &all_voxels(total, 0)).is_err());
        let nan = vec![vec![FdtdRlcBranch {
            d_s: f64::NAN,
            e: 1.0,
            f_per_s: 0.0,
        }]];
        assert!(run(&nan, &all_voxels(total, 0)).is_err());
        let all_zero = vec![vec![FdtdRlcBranch {
            d_s: 0.0,
            e: 0.0,
            f_per_s: 0.0,
        }]];
        assert!(run(&all_zero, &all_voxels(total, 0)).is_err());
        let ok = vec![vec![FdtdRlcBranch {
            d_s: 0.0,
            e: 1.0,
            f_per_s: 0.0,
        }]];
        let mut bad_map = all_voxels(total, 0);
        bad_map[0] = u16::MAX;
        assert!(run(&ok, &bad_map).is_err());
        let short = vec![0u16; total - 1];
        assert!(run(&ok, &short).is_err());
        assert!(run(&ok, &all_voxels(total, 0)).is_ok());
    }
}

// ============================================================================
// 4. Layer 1 (> 500 Hz): 3D Image-Source Method (Orders 1–3) +
//    Deterministic native Monte Carlo Ray Tracing (Orders 4–50 -> Order-7 HOA)
// ============================================================================

/// A single 3D geometric image-source reflection tap.
#[derive(Debug, Clone, Copy)]
pub struct ImageSourceTap {
    pub delay_s: f64,
    pub az_deg: f64,
    pub el_deg: f64,
    pub dist_m: f64,
    /// Bounce count on each of the 6 walls `[+x, -x, +y, -y, -z, +z]`.
    pub wall_hits: [u8; 6],
    /// Per-band energy reflection product `∏_w (1 - alpha_{w,b})^{hits_w}` over
    /// all wall bounces of this tap, using the ten-band material table. This is
    /// the per-band image-source transport weight; the caller adds molecular
    /// air absorption and geometric spreading per frequency.
    pub band_reflection_energy: [f64; ROOM_BAND_COUNT],
}

impl ImageSourceTap {
    /// Per-band amplitude reflection product `sqrt(energy_b)`.
    #[inline]
    pub fn band_reflection_amp(&self, band: usize) -> f64 {
        self.band_reflection_energy[band.min(ROOM_BAND_COUNT - 1)].sqrt()
    }
}

/// Allen & Berkley (JASA 1979) 3D shoebox Image-Source Method up to `max_order` (`<= 3`).
///
/// Computes exact reflection coordinates, arrival delays relative to direct path,
/// incidence angles `(az_deg, el_deg)` in the listener's head frame (`+x` front, `+y` left,
/// `+z` up), propagation distance, and per-wall bounce counts for frequency-dependent
/// material + molecular air attenuation.
pub fn image_sources_3d(
    geom: &RoomGeometry,
    src_m: [f64; 3],
    c_m_s: f64,
    max_order: i32,
) -> Vec<ImageSourceTap> {
    let l = geom.dims_m;
    let rec = geom.listener_m;
    let d_dir =
        ((src_m[0] - rec[0]).powi(2) + (src_m[1] - rec[1]).powi(2) + (src_m[2] - rec[2]).powi(2))
            .sqrt()
            .max(0.05);
    let t_dir = d_dir / c_m_s;

    let mut taps = Vec::new();
    for nx in -max_order..=max_order {
        for ny in -max_order..=max_order {
            for nz in -max_order..=max_order {
                let order = nx.abs() + ny.abs() + nz.abs();
                if order == 0 || order > max_order {
                    continue;
                }
                let mirror_coord = |s: f64, dim: f64, n: i32| -> f64 {
                    if n % 2 == 0 {
                        (n as f64) * dim + s
                    } else {
                        ((n + 1) as f64) * dim - s
                    }
                };
                let ix = mirror_coord(src_m[0], l[0], nx);
                let iy = mirror_coord(src_m[1], l[1], ny);
                let iz = mirror_coord(src_m[2], l[2], nz);

                let dx = ix - rec[0];
                let dy = iy - rec[1];
                let dz = iz - rec[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.05);
                let delay_s = dist / c_m_s - t_dir;
                if delay_s < 0.002 {
                    continue;
                }
                let horiz = (dx * dx + dy * dy).sqrt().max(1e-9);
                let az_deg = dy.atan2(dx).to_degrees();
                let el_deg = dz.atan2(horiz).to_degrees();

                // Wall hit counts on [+x, -x, +y, -y, -z, +z].
                let split_hits = |n: i32| -> (u8, u8) {
                    if n >= 0 {
                        (((n + 1) / 2) as u8, (n / 2) as u8)
                    } else {
                        (((-n) / 2) as u8, ((-n + 1) / 2) as u8)
                    }
                };
                let (hx_pos, hx_neg) = split_hits(nx);
                let (hy_pos, hy_neg) = split_hits(ny);
                let (hz_pos, hz_neg) = split_hits(nz);

                let wall_hits = [hx_pos, hx_neg, hy_pos, hy_neg, hz_neg, hz_pos];
                let band_reflection_energy = std::array::from_fn(|band| {
                    wall_hits
                        .iter()
                        .enumerate()
                        .fold(1.0_f64, |acc, (w, &hits)| {
                            if hits == 0 {
                                acc
                            } else {
                                acc * geom.walls[w].refl_energy(band).powi(hits as i32)
                            }
                        })
                });
                taps.push(ImageSourceTap {
                    delay_s,
                    az_deg,
                    el_deg,
                    dist_m: dist,
                    wall_hits,
                    band_reflection_energy,
                });
            }
        }
    }
    taps
}

/// **Test-only** bit-exact Rust mirror of the PCG stream in
/// `crates/abras-cuda/kernels/raytrace_hoa.cu`.
///
/// The kernel advances a 64-bit LCG state and emits an XSH-RR-permuted 32-bit word,
/// consuming two 64-bit words per `f64` uniform (`hi` supplies 21 bits, `lo` 32). The
/// seeding, draw order and arithmetic below are identical to `pcg32_next` /
/// `pcg32_uniform`; this oracle exists solely to prove that the CUDA kernel still
/// produces the records it is specified to produce. It is **not** on any production
/// path: [`raytrace_hoa_histogram`] uses the independent native CPU tracer below.
#[cfg(all(test, feature = "cuda"))]
#[derive(Debug, Clone, Copy)]
struct RayPcg32 {
    state: u64,
    inc: u64,
}

#[cfg(all(test, feature = "cuda"))]
impl RayPcg32 {
    /// Kernel seeding: `inc = 2*ray_id + 1`, `state = seed ^ ((ray_id + 1) * golden)`,
    /// then one discarded output.
    fn new(seed: u64, ray_id: usize) -> Self {
        let rid = ray_id as u64;
        let mut rng = Self {
            state: seed ^ rid.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            inc: (rid << 1) | 1,
        };
        let _ = rng.next_u64();
        rng
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        u64::from(xorshifted.rotate_right(rot))
    }

    /// Uniform `f64` in `[0.0, 1.0)`, matching `pcg32_uniform` exactly.
    #[inline]
    fn uniform(&mut self) -> f64 {
        let hi = self.next_u64();
        let lo = self.next_u64();
        let bits = ((hi & 0x1F_FFFF) << 32) | lo;
        (bits as f64) * 1.110_223_024_625_156_5e-16 // 2^-53
    }
}

/// One per-bounce trace record produced by the **test-only** kernel mirror oracle,
/// ABI-compatible with the `(ray_delays, ray_energies, ray_dirs)` arrays returned by
/// `AbrasCudaRuntime::run_raytrace_hoa_pass_with_scattering`.
///
/// `delay_s == -1.0` / `energy == 0.0` marks a bounce with no receiver-sphere hit.
#[cfg(all(test, feature = "cuda"))]
#[derive(Debug, Clone, Copy)]
struct RayHitRecord {
    delay_s: f64,
    energy: f64,
    /// Direction from the listener back toward the incoming ray (`-dir`).
    dir: [f64; 3],
}

/// Accumulate one per-bounce **GPU** ray record into the Order-7 HOA histogram.
///
/// This is the GPU host reduction used by [`raytrace_hoa_histogram_on_runtime`] and
/// [`raytrace_hoa_histogram_with_cuda`]: records arrive already in the kernel's
/// `(ray ascending, bounce ascending)` layout and are summed in that order. The
/// production CPU path ([`raytrace_hoa_histogram`]) does **not** call it — it runs the
/// independent native tracer with its own per-chunk reduction. The only CPU caller is
/// the `#[cfg(all(test, feature = "cuda"))]` bit-exact mirror oracle, which validates
/// the kernel itself. Bounces `1..=3` are skipped: orders 1–3 come from the exact
/// image-source method.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn accumulate_hoa_hit(
    hist: &mut [[f64; HOA_CH]],
    bounce: usize,
    delay_s: f64,
    energy: f64,
    inc: [f64; 3],
    atm: &AtmosphereCfg,
    c_m_s: f64,
    n_time_bins: usize,
    bin_dt_s: f64,
) {
    accumulate_hoa_hit_at(
        hist,
        bounce,
        delay_s,
        energy,
        inc,
        atm,
        c_m_s,
        RAY_AIR_REFERENCE_HZ,
        n_time_bins,
        bin_dt_s,
    );
}

/// [`accumulate_hoa_hit`] at an explicit reference frequency. The per-band
/// reduction passes the band centre (`ROOM_BANDS_HZ[band]`), so each band's
/// molecular air absorption is evaluated at its own frequency instead of the
/// legacy broadband 2 kHz reference.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn accumulate_hoa_hit_at(
    hist: &mut [[f64; HOA_CH]],
    bounce: usize,
    delay_s: f64,
    energy: f64,
    inc: [f64; 3],
    atm: &AtmosphereCfg,
    c_m_s: f64,
    f_air_hz: f64,
    n_time_bins: usize,
    bin_dt_s: f64,
) {
    // Orders 4..=max_bounces (0-indexed `bounce >= 3`) only.
    if bounce < 3 || delay_s <= 0.0 || energy <= 0.0 {
        return;
    }
    let bin = (delay_s / bin_dt_s) as usize;
    if bin >= n_time_bins {
        return;
    }
    let az = inc[1].atan2(inc[0]);
    let el = inc[2].clamp(-1.0, 1.0).asin();
    let sh = eval_sh_order7(az, el);
    // `raytrace_hoa.cu` reports arrival time; recover the travelled distance for
    // molecular air absorption exactly as the GPU host reduction does.
    let d_hit = delay_s * c_m_s;
    let air = atm.air_gain_linear(f_air_hz, d_hit);
    let w = energy * air * air;
    for c_idx in 0..HOA_CH {
        hist[bin][c_idx] += w * sh[c_idx];
    }
}

/// **Test-only oracle:** trace one kernel-PCG32 ray (`ray_id`) through the shoebox
/// room, mirroring `raytrace_hoa.cu` line for line.
///
/// Every floating-point operation, PCG draw and branch mirrors the CUDA kernel
/// (Marsaglia unit-sphere launch, same wall order, same receiver-sphere test, same wall
/// absorption, same energy floor, same Lambertian scatter), so the returned records are
/// bit-identical to the GPU's per-bounce arrays. This is used only by the CUDA oracle
/// test that keeps the kernel honest; it is not a CPU production implementation.
#[cfg(all(test, feature = "cuda"))]
fn trace_single_ray(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    ray_id: usize,
    ray_init_energy: f64,
    max_bounces: usize,
    seed: u64,
) -> Vec<RayHitRecord> {
    let c = atm.speed_of_sound_m_s();
    let l = geom.dims_m;
    let [rx, ry, rz] = geom.listener_m;
    let rec_rad = 0.45_f64; // Acoustic receiver sphere radius (m)
    let rec_rad2 = rec_rad * rec_rad;
    let mut rng = RayPcg32::new(seed, ray_id);
    let mut out = Vec::new();

    // Uniform random direction on the unit sphere via Marsaglia (1972) rejection,
    // identical draws to the kernel launch sampler.
    let (mut dx, mut dy, mut dz) = loop {
        let ux = 2.0 * rng.uniform() - 1.0;
        let uy = 2.0 * rng.uniform() - 1.0;
        let s = ux * ux + uy * uy;
        if s >= 1.0 || s == 0.0 {
            continue;
        }
        let f = 2.0 * (1.0 - s).sqrt();
        break (ux * f, uy * f, 1.0 - 2.0 * s);
    };

    let [mut px, mut py, mut pz] = src_m;
    let [lx, ly, lz] = l;
    let mut total_dist = 0.0_f64;
    let mut energy = ray_init_energy;
    let energy_floor = 1e-7 * ray_init_energy;

    for _ in 0..max_bounces {
        let mut hit = RayHitRecord {
            delay_s: -1.0,
            energy: 0.0,
            dir: [0.0; 3],
        };

        // Earliest intersection with the six shoebox planes (kernel branch order).
        let tx = if dx > 1e-12 {
            (lx - px) / dx
        } else if dx < -1e-12 {
            -px / dx
        } else {
            1e30
        };
        let ty = if dy > 1e-12 {
            (ly - py) / dy
        } else if dy < -1e-12 {
            -py / dy
        } else {
            1e30
        };
        let tz = if dz > 1e-12 {
            (lz - pz) / dz
        } else if dz < -1e-12 {
            -pz / dz
        } else {
            1e30
        };

        let mut t_hit = tx;
        let mut wall = if dx > 0.0 { 0usize } else { 1 };
        if ty < t_hit {
            t_hit = ty;
            wall = if dy > 0.0 { 2 } else { 3 };
        }
        if tz < t_hit {
            t_hit = tz;
            wall = if dz > 0.0 { 5 } else { 4 };
        }
        if t_hit <= 1e-9 || t_hit > 1e20 {
            out.push(hit);
            break;
        }

        // Receiver-sphere overlap on the segment `[0, t_hit]` (kernel arithmetic).
        let ocx = rx - px;
        let ocy = ry - py;
        let ocz = rz - pz;
        let proj = ocx * dx + ocy * dy + ocz * dz;
        if proj > 0.0 && proj < t_hit {
            let cx = ocx - proj * dx;
            let cy = ocy - proj * dy;
            let cz = ocz - proj * dz;
            let d2 = cx * cx + cy * cy + cz * cz;
            if d2 <= rec_rad2 {
                hit.delay_s = (total_dist + proj) / c;
                hit.energy = energy;
                hit.dir = [-dx, -dy, -dz];
            }
        }
        out.push(hit);

        // Advance to the wall (same clamp as the kernel) and apply mid-band absorption.
        px = (px + t_hit * dx).clamp(1e-6, lx - 1e-6);
        py = (py + t_hit * dy).clamp(1e-6, ly - 1e-6);
        pz = (pz + t_hit * dz).clamp(1e-6, lz - 1e-6);
        total_dist += t_hit;
        energy *= geom.walls[wall].refl_energy(ROOM_BAND_MID);

        // Specular reflection (sign flip), then the shared energy-floor break.
        if wall < 2 {
            dx = -dx;
        } else if wall < 4 {
            dy = -dy;
        } else {
            dz = -dz;
        }
        if energy < energy_floor {
            break;
        }

        // ISO-17497 Lambertian diffuse scattering blend. Cosine-weighted hemisphere via
        // Marsaglia unit-disk rejection plus the Lambert equal-area lift `z = sqrt(1 - s)`;
        // no libm trig, so this branch is bit-reproducible on both CPU and GPU.
        if rng.uniform() < geom.walls[wall].scatter(ROOM_BAND_MID) {
            let (sx, sy, sz) = loop {
                let ux = 2.0 * rng.uniform() - 1.0;
                let uy = 2.0 * rng.uniform() - 1.0;
                let s = ux * ux + uy * uy;
                if s >= 1.0 || s == 0.0 {
                    continue;
                }
                break (ux, uy, (1.0 - s).sqrt());
            };
            (dx, dy, dz) = match wall {
                0 => (-sz, sx, sy),
                1 => (sz, sx, sy),
                2 => (sx, -sz, sy),
                3 => (sx, sz, sy),
                4 => (sx, sy, sz),
                _ => (sx, sy, -sz),
            };
        }
    }
    out
}

/// Relative energy cutoff for a scattering ray, as a fraction of its launch energy.
const RAY_ENERGY_FLOOR_REL: f64 = 1e-7;
/// Acoustic receiver sphere radius (m). Shared physical specification binding both peers.
const RAY_RECEIVER_RADIUS_M: f64 = 0.45;
/// Reference frequency for molecular air absorption in the ray histogram (Hz).
const RAY_AIR_REFERENCE_HZ: f64 = 2_000.0;
/// Rays per partial-sum chunk in the native CPU reduction. Fixed, so the histogram does
/// not depend on core count or scheduling.
const CPU_REDUCE_CHUNK: usize = 64;

/// One late-arrival record produced by the native CPU tracer.
///
/// Only arrivals at bounce order >= 4 are emitted; orders 1–3 are supplied by the exact
/// image-source method. `dir` points from the listener back toward the incoming ray
/// (`-d`), the directional convention of [`eval_sh_order7`].
struct NativeArrival {
    delay_s: f64,
    energy: f64,
    dir: [f64; 3],
}

/// Trace one ray with the **native CPU** stochastic tracer for one octave band.
///
/// This is an independent CPU algorithm, not a reproduction of the CUDA kernel's
/// instruction stream:
///
/// * RNG: deterministic PCG64 ([`Pcg64`]), streamed by `ray_id`.
/// * Launch: stratified equal-solid-angle sampling — one jittered latitude band per ray
///   (`Δz = 2/n_rays`, so every ray owns an equal-area band) plus a jittered
///   golden-ratio azimuth, instead of per-ray rejection sampling.
/// * Geometry: slab ray/AABB exit test (`1/d` multiply), instead of the kernel's
///   per-plane division branches.
/// * Receiver: analytic ray/sphere quadratic discriminant, instead of the kernel's
///   projection-plus-perpendicular-distance test; both record the closest-approach
///   time as the shared delay specification.
/// * Scatter: Malley's inversion for a cosine-weighted hemisphere (`r = √u₁`,
///   `φ = 2πu₂`), instead of Marsaglia rejection plus the equal-area lift.
///
/// The physical specification is shared with the GPU peer: same shoebox, source,
/// listener, band-specific wall energy reflection `1 − clamp(α_b)`, band-specific
/// ISO-17497 scattering probability, energy floor, receiver radius, and
/// `(delay, energy, direction)` observable. Bands share the same per-ray random
/// stream (common random numbers): where their scattering thresholds agree the
/// paths coincide and only the energy differs, which is the ten-band transport
/// specification. The CPU and GPU Monte Carlo streams differ, so the two
/// implementations agree statistically, not bit-for-bit.
#[allow(clippy::too_many_arguments)]
fn trace_native_ray_band(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    ray_id: usize,
    n_rays: usize,
    max_bounces: usize,
    seed: u64,
    band: usize,
) -> Vec<NativeArrival> {
    let band = band.min(ROOM_BAND_COUNT - 1);
    let c = atm.speed_of_sound_m_s();
    let [lx, ly, lz] = geom.dims_m;
    let [rx, ry, rz] = geom.listener_m;
    let rec_r2 = RAY_RECEIVER_RADIUS_M * RAY_RECEIVER_RADIUS_M;
    let wall_refl: [f64; 6] = std::array::from_fn(|w| geom.walls[w].refl_energy(band));
    let mut rng = Pcg64::new(seed, ray_id as u64);

    // Stratified equal-solid-angle launch: ray `ray_id` owns the latitude band
    // z ∈ [1 - 2(k+1)/n, 1 - 2k/n] and draws a uniform point inside it.
    let z = 1.0 - 2.0 * ((ray_id as f64 + rng.next_f64()) / (n_rays as f64));
    let phi = 2.0 * PI * (ray_id as f64 * 0.618_033_988_749_894_9 + rng.next_f64()).fract();
    let r_xy = (1.0 - z * z).max(0.0).sqrt();
    let mut d = [r_xy * phi.cos(), r_xy * phi.sin(), z];

    let [mut px, mut py, mut pz] = src_m;
    let mut energy = 1.0 / (n_rays as f64);
    let energy_floor = RAY_ENERGY_FLOOR_REL * energy;
    let mut total_dist = 0.0_f64;
    let mut out = Vec::new();

    for bounce in 0..max_bounces {
        // Slab method: on each axis the exit is the larger of the two plane
        // intersections; the smallest such exit is the first wall hit.
        let mut t_hit = f64::INFINITY;
        let mut wall = 0usize;
        if d[0] != 0.0 {
            let inv = 1.0 / d[0];
            t_hit = ((lx - px) * inv).max(-px * inv);
            wall = if d[0] > 0.0 { 0 } else { 1 };
        }
        if d[1] != 0.0 {
            let inv = 1.0 / d[1];
            let far = ((ly - py) * inv).max(-py * inv);
            if far < t_hit {
                t_hit = far;
                wall = if d[1] > 0.0 { 2 } else { 3 };
            }
        }
        if d[2] != 0.0 {
            let inv = 1.0 / d[2];
            let far = ((lz - pz) * inv).max(-pz * inv);
            if far < t_hit {
                t_hit = far;
                wall = if d[2] > 0.0 { 5 } else { 4 };
            }
        }
        if !t_hit.is_finite() || t_hit <= 1e-9 || t_hit > 1e20 {
            break;
        }

        // Analytic receiver-sphere test via the ray/sphere quadratic. The shared
        // physical observable is the time of **closest approach** to the listener
        // center (`b`), recorded when the ray passes within the receiver radius and the
        // closest point lies on the current segment. `disc >= 0` is exactly the
        // within-radius condition; the quadratic is the CPU's own algebraic route to it.
        let ox = rx - px;
        let oy = ry - py;
        let oz = rz - pz;
        let b = ox * d[0] + oy * d[1] + oz * d[2];
        let disc = b * b - (ox * ox + oy * oy + oz * oz - rec_r2);
        if bounce >= 3 && disc >= 0.0 && b > 0.0 && b < t_hit {
            out.push(NativeArrival {
                delay_s: (total_dist + b) / c,
                energy,
                dir: [-d[0], -d[1], -d[2]],
            });
        }

        // Advance onto the wall, keeping the point strictly inside the box.
        px = (px + t_hit * d[0]).clamp(1e-6, lx - 1e-6);
        py = (py + t_hit * d[1]).clamp(1e-6, ly - 1e-6);
        pz = (pz + t_hit * d[2]).clamp(1e-6, lz - 1e-6);
        total_dist += t_hit;
        energy *= wall_refl[wall];

        match wall {
            0 | 1 => d[0] = -d[0],
            2 | 3 => d[1] = -d[1],
            _ => d[2] = -d[2],
        }
        if energy < energy_floor {
            break;
        }

        // ISO-17497 diffuse scattering: cosine-weighted hemisphere by inversion
        // around the wall normal, with this band's scattering probability.
        if rng.next_f64() < geom.walls[wall].scatter(band) {
            let u1 = rng.next_f64();
            let u2 = rng.next_f64();
            let r = u1.max(0.0).sqrt();
            let ang = 2.0 * PI * u2;
            let (sx, sy) = (r * ang.cos(), r * ang.sin());
            let sz = (1.0 - u1).max(0.0).sqrt();
            // Inward wall normal: wall 0 (+x) scatters toward -x, wall 1 (-x) toward
            // +x, wall 2 (+y) toward -y, wall 3 (-y) toward +y, wall 4 (floor) toward
            // +z, wall 5 (ceiling) toward -z.
            d = match wall {
                0 => [-sz, sx, sy],
                1 => [sz, sx, sy],
                2 => [sx, -sz, sy],
                3 => [sx, sz, sy],
                4 => [sx, sy, sz],
                _ => [sx, sy, -sz],
            };
        }
    }
    out
}

/// Reduce per-ray native arrival lists to an Order-7 HOA histogram with the CPU's own
/// association order: each fixed [`CPU_REDUCE_CHUNK`]-ray block is summed into a fresh
/// partial histogram, then partials are folded in ascending chunk order. This differs
/// from the GPU's single ray-major running accumulator and is independent of thread
/// count and scheduling.
fn reduce_native_arrivals(
    per_ray: &[Vec<NativeArrival>],
    atm: &AtmosphereCfg,
    n_time_bins: usize,
    bin_dt_s: f64,
) -> Vec<[f64; HOA_CH]> {
    reduce_native_arrivals_at(per_ray, atm, n_time_bins, bin_dt_s, RAY_AIR_REFERENCE_HZ)
}

/// [`reduce_native_arrivals`] with an explicit molecular-air reference frequency.
fn reduce_native_arrivals_at(
    per_ray: &[Vec<NativeArrival>],
    atm: &AtmosphereCfg,
    n_time_bins: usize,
    bin_dt_s: f64,
    f_air_hz: f64,
) -> Vec<[f64; HOA_CH]> {
    let c = atm.speed_of_sound_m_s();
    let mut hist = vec![[0.0_f64; HOA_CH]; n_time_bins];
    if n_time_bins == 0 {
        return hist;
    }
    for chunk in per_ray.chunks(CPU_REDUCE_CHUNK) {
        let mut partial = vec![[0.0_f64; HOA_CH]; n_time_bins];
        for arrivals in chunk {
            for a in arrivals {
                if a.delay_s <= 0.0 || a.energy <= 0.0 {
                    continue;
                }
                let bin = (a.delay_s / bin_dt_s) as usize;
                if bin >= n_time_bins {
                    continue;
                }
                let az = a.dir[1].atan2(a.dir[0]);
                let el = a.dir[2].clamp(-1.0, 1.0).asin();
                let sh = eval_sh_order7(az, el);
                // `ABRAS_SABOTAGE_RAY_AIR` skips the ISO 9613-1 molecular-air
                // weight (`air = 1`), so the per-band histogram stops
                // attenuating the high bands.
                let air = if ray_air_sabotage() {
                    1.0
                } else {
                    atm.air_gain_linear(f_air_hz, a.delay_s * c)
                };
                let w = a.energy * air * air;
                for (cell, s) in partial[bin].iter_mut().zip(sh.iter()) {
                    *cell += w * *s;
                }
            }
        }
        for (dst, src) in hist.iter_mut().zip(partial.iter()) {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d += *s;
            }
        }
    }
    hist
}

/// Ten-band HOA histogram row: one Order-7 HOA vector per octave band.
pub type RoomBandHistogram = [[f64; HOA_CH]; ROOM_BAND_COUNT];

#[allow(clippy::too_many_arguments)]
fn raytrace_hoa_histogram_band(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
    band: usize,
) -> Vec<[f64; HOA_CH]> {
    if n_rays == 0 || n_time_bins == 0 {
        return vec![[0.0_f64; HOA_CH]; n_time_bins];
    }
    let per_ray = crate::util::par_map_indexed(n_rays, |ray_id| {
        trace_native_ray_band(geom, atm, src_m, ray_id, n_rays, max_bounces, seed, band)
    });
    reduce_native_arrivals_at(
        &per_ray,
        atm,
        n_time_bins,
        bin_dt_s,
        ROOM_BANDS_HZ[band.min(ROOM_BAND_COUNT - 1)],
    )
}

#[allow(clippy::too_many_arguments)]
fn raytrace_hoa_histogram_band_serial(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
    band: usize,
) -> Vec<[f64; HOA_CH]> {
    if n_rays == 0 || n_time_bins == 0 {
        return vec![[0.0_f64; HOA_CH]; n_time_bins];
    }
    let per_ray: Vec<Vec<NativeArrival>> = (0..n_rays)
        .map(|ray_id| {
            trace_native_ray_band(geom, atm, src_m, ray_id, n_rays, max_bounces, seed, band)
        })
        .collect();
    reduce_native_arrivals_at(
        &per_ray,
        atm,
        n_time_bins,
        bin_dt_s,
        ROOM_BANDS_HZ[band.min(ROOM_BAND_COUNT - 1)],
    )
}

/// Native CPU Monte Carlo Acoustic Ray Tracer (orders 4..=max_bounces) with
/// Lambertian / ISO-17497 diffuse wall scattering, binning late directional energy
/// into an Order-7 HOA (`64`-channel) impulse histogram ready for MagLS decoding.
///
/// This legacy single-band entry point evaluates the `1 kHz` octave
/// ([`ROOM_BAND_MID`]) with the pre-ten-band broadband air-absorption reference
/// ([`RAY_AIR_REFERENCE_HZ`]). It is verification-only: its non-test callers are
/// the single-band parity and thread gates in `abras-verify`; everything else is
/// a unit test in this module. Production cannot use it, because the hybrid late
/// tail in
/// `synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_impl`
/// consumes all ten bands: `band_amplitude_envelopes` keeps each band's own
/// decay and absolute level, `octave_band_weight` partitions the tail spectrum,
/// and one `LateFieldBand` record is emitted per (zone, band). A 1 kHz slice
/// cannot stand in for that, because the per-band traces differ by wall
/// absorption, ISO-17497 scattering probability and ISO 9613-1 air gain at each
/// band centre: `per_band_histogram_isolates_band_material_changes_and_is_thread_invariant`
/// shows an 8 kHz wall change moves only the 8 kHz band, and
/// `per_band_histogram_applies_band_centre_air_absorption` measures a
/// 16 kHz/31.5 Hz recorded-energy ratio below 0.75 in a uniform-material room.
/// The production entry point is [`raytrace_hoa_histogram_per_band`] /
/// [`raytrace_hoa_histogram_per_band_with_cuda`].
///
/// The CPU peer is an independent implementation (`trace_native_ray_band`):
/// stratified equal-solid-angle launch, PCG64 streams, slab ray/box intersection,
/// analytic ray/sphere receiver, Malley cosine-weighted scatter, and a chunked
/// partial-sum reduction (`reduce_native_arrivals`). It shares only the physical
/// specification with `raytrace_hoa.cu`, so the two paths agree within a measured
/// Monte Carlo tolerance rather than bit-for-bit.
///
/// Parallelized across logical CPU cores via [`crate::util::par_map_indexed`]; the
/// reduction association is fixed, so the output is bit-identical regardless of CPU
/// core count or scheduling.
#[allow(clippy::too_many_arguments)]
pub fn raytrace_hoa_histogram(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
) -> Vec<[f64; HOA_CH]> {
    if n_rays == 0 || n_time_bins == 0 {
        return vec![[0.0_f64; HOA_CH]; n_time_bins];
    }
    let per_ray = crate::util::par_map_indexed(n_rays, |ray_id| {
        trace_native_ray_band(
            geom,
            atm,
            src_m,
            ray_id,
            n_rays,
            max_bounces,
            seed,
            ROOM_BAND_MID,
        )
    });
    // Legacy broadband air reference (2 kHz), preserving the pre-ten-band gate.
    reduce_native_arrivals(&per_ray, atm, n_time_bins, bin_dt_s)
}

/// Ten-band native CPU Monte Carlo ray tracing (research doc §5 B1).
///
/// Every octave band owns an independent trace with its own wall absorption and
/// ISO-17497 scattering probability. Bands share the per-ray random stream
/// (common random numbers): where their scattering thresholds agree, paths
/// coincide and only the band energy differs. Molecular air absorption is
/// applied at the band centre, not at a single broadband reference. Returns one
/// [`RoomBandHistogram`] per time bin (`hist[bin][band][channel]`).
#[allow(clippy::too_many_arguments)]
pub fn raytrace_hoa_histogram_per_band(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
) -> Vec<RoomBandHistogram> {
    let band_hists: Vec<Vec<[f64; HOA_CH]>> = (0..ROOM_BAND_COUNT)
        .map(|band| {
            raytrace_hoa_histogram_band(
                geom,
                atm,
                src_m,
                n_rays,
                max_bounces,
                n_time_bins,
                bin_dt_s,
                seed,
                band,
            )
        })
        .collect();
    let mut rows = vec![[[0.0_f64; HOA_CH]; ROOM_BAND_COUNT]; n_time_bins];
    for (bin, row) in rows.iter_mut().enumerate() {
        for (dst, hist) in row.iter_mut().zip(&band_hists) {
            *dst = hist[bin];
        }
    }
    rows
}

/// Strictly single-threaded reference evaluation of
/// [`raytrace_hoa_histogram_per_band`], used to verify thread-count invariance.
#[allow(clippy::too_many_arguments)]
pub fn raytrace_hoa_histogram_per_band_serial(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
) -> Vec<RoomBandHistogram> {
    let band_hists: Vec<Vec<[f64; HOA_CH]>> = (0..ROOM_BAND_COUNT)
        .map(|band| {
            raytrace_hoa_histogram_band_serial(
                geom,
                atm,
                src_m,
                n_rays,
                max_bounces,
                n_time_bins,
                bin_dt_s,
                seed,
                band,
            )
        })
        .collect();
    let mut rows = vec![[[0.0_f64; HOA_CH]; ROOM_BAND_COUNT]; n_time_bins];
    for (bin, row) in rows.iter_mut().enumerate() {
        for (dst, hist) in row.iter_mut().zip(&band_hists) {
            *dst = hist[bin];
        }
    }
    rows
}

/// Run the GPU raytrace pass and rebuild the HOA histogram on the host. `Err` means
/// the GPU pass itself failed, which lets a caller that must prove the kernel ran
/// distinguish this from the deterministic CPU result.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn raytrace_hoa_histogram_on_runtime(
    rt: &abras_cuda::AbrasCudaRuntime,
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
) -> std::result::Result<Vec<[f64; HOA_CH]>, String> {
    let c = atm.speed_of_sound_m_s();
    // raytrace_hoa.cu uses the same RoomGeometry wall ordering
    // (+x=0, -x=1, +y=2, -y=3, -z=4, +z=5), so the material tables pass through.
    let wall_refl = std::array::from_fn(|idx| geom.walls[idx].refl_energy(ROOM_BAND_MID));
    let wall_scatter = std::array::from_fn(|idx| geom.walls[idx].scatter(ROOM_BAND_MID));
    let (delays, energies, dirs) = rt.run_raytrace_hoa_pass_with_scattering(
        geom.dims_m,
        src_m,
        geom.listener_m,
        wall_refl,
        wall_scatter,
        n_rays,
        max_bounces,
        c,
        RAY_RECEIVER_RADIUS_M,
        seed,
    )?;
    let mut hist = vec![[0.0_f64; HOA_CH]; n_time_bins];
    // GPU-side reduction: the kernel's ray-major / bounce-ascending record layout is
    // folded with one running accumulator. The CPU peer deliberately uses a different
    // association (chunked partial sums), so parity is bounded by the measured
    // Monte Carlo tolerance rather than by bit identity.
    for ray_id in 0..n_rays {
        let base = ray_id * max_bounces;
        for bounce in 0..max_bounces {
            let idx = base + bounce;
            let inc = [dirs[idx * 3], dirs[idx * 3 + 1], dirs[idx * 3 + 2]];
            accumulate_hoa_hit(
                &mut hist,
                bounce,
                delays[idx],
                energies[idx],
                inc,
                atm,
                c,
                n_time_bins,
                bin_dt_s,
            );
        }
    }
    Ok(hist)
}

/// GPU-only raytrace histogram: fails instead of falling back to the CPU. This is the
/// entry point for parity checks that must prove the device kernel produced the
/// result.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn raytrace_hoa_histogram_on_cuda(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
) -> std::result::Result<Vec<[f64; HOA_CH]>, String> {
    let rt = crate::blackwell::shared_cuda_runtime()
        .ok_or_else(|| "CUDA runtime unavailable".to_string())?;
    raytrace_hoa_histogram_on_runtime(
        &rt,
        geom,
        atm,
        src_m,
        n_rays,
        max_bounces,
        n_time_bins,
        bin_dt_s,
        seed,
    )
}

/// Optional GPU-offloaded deterministic Monte Carlo Acoustic Ray Tracer
/// (`raytrace_hoa.cu`). Uses `abras-cuda` when `use_cuda` is true and a live NVIDIA GPU
/// is detected, otherwise falls back deterministically to the independent native CPU
/// tracer [`raytrace_hoa_histogram`]. Every dispatch is recorded in
/// [`crate::cuda_report`].
///
/// Verification-only: it wraps the legacy single-band `1 kHz` trace, and its only
/// non-test caller is the CUDA CPU/GPU parity check in `abras-verify`. The
/// production hybrid late tail requires ten independent bands and calls
/// [`raytrace_hoa_histogram_per_band_with_cuda`] instead.
#[allow(clippy::too_many_arguments)]
pub fn raytrace_hoa_histogram_with_cuda(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
    use_cuda: bool,
) -> Vec<[f64; HOA_CH]> {
    #[cfg(feature = "cuda")]
    if use_cuda && n_rays > 0 && n_time_bins > 0 && max_bounces > 0 {
        match crate::blackwell::shared_cuda_runtime() {
            Some(rt) => match raytrace_hoa_histogram_on_runtime(
                &rt,
                geom,
                atm,
                src_m,
                n_rays,
                max_bounces,
                n_time_bins,
                bin_dt_s,
                seed,
            ) {
                Ok(hist) => {
                    crate::cuda_report::record_gpu(
                        "raytrace-hoa",
                        format!("{n_rays} rays x {max_bounces} bounces"),
                    );
                    return hist;
                }
                Err(e) => crate::cuda_report::record_cpu_fallback("raytrace-hoa", e),
            },
            None => {
                crate::cuda_report::record_cpu_fallback("raytrace-hoa", "CUDA runtime unavailable")
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = use_cuda;
    raytrace_hoa_histogram(
        geom,
        atm,
        src_m,
        n_rays,
        max_bounces,
        n_time_bins,
        bin_dt_s,
        seed,
    )
}

/// Run the GPU raytrace pass once per octave band and rebuild the ten-band HOA
/// histogram on the host (research doc §5 B1).
///
/// `raytrace_hoa.cu` is the band-native peer: each launch receives that band's
/// six wall reflection coefficients and six ISO-17497 scattering probabilities
/// and applies them at every bounce. Bands share `seed` (common random numbers),
/// so where their scattering thresholds agree the trajectories coincide and
/// only the energy differs. The host reduction evaluates ISO 9613-1 molecular
/// absorption at the band centre. `Err` means at least one GPU launch failed;
/// no band is silently produced on the CPU.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn raytrace_hoa_histogram_per_band_on_runtime(
    rt: &abras_cuda::AbrasCudaRuntime,
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
) -> std::result::Result<Vec<RoomBandHistogram>, String> {
    let c = atm.speed_of_sound_m_s();
    let mut rows = vec![[[0.0_f64; HOA_CH]; ROOM_BAND_COUNT]; n_time_bins];
    for band in 0..ROOM_BAND_COUNT {
        let wall_refl = std::array::from_fn(|w| geom.walls[w].refl_energy(band));
        let wall_scatter = std::array::from_fn(|w| geom.walls[w].scatter(band));
        let (delays, energies, dirs) = rt.run_raytrace_hoa_pass_with_scattering(
            geom.dims_m,
            src_m,
            geom.listener_m,
            wall_refl,
            wall_scatter,
            n_rays,
            max_bounces,
            c,
            RAY_RECEIVER_RADIUS_M,
            seed,
        )?;
        let mut hist = vec![[0.0_f64; HOA_CH]; n_time_bins];
        for ray_id in 0..n_rays {
            let base = ray_id * max_bounces;
            for bounce in 0..max_bounces {
                let idx = base + bounce;
                let inc = [dirs[idx * 3], dirs[idx * 3 + 1], dirs[idx * 3 + 2]];
                accumulate_hoa_hit_at(
                    &mut hist,
                    bounce,
                    delays[idx],
                    energies[idx],
                    inc,
                    atm,
                    c,
                    ROOM_BANDS_HZ[band],
                    n_time_bins,
                    bin_dt_s,
                );
            }
        }
        for (bin, row) in hist.iter().enumerate() {
            rows[bin][band] = *row;
        }
    }
    Ok(rows)
}

/// GPU-only ten-band raytrace histogram: fails instead of falling back to the CPU.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn raytrace_hoa_histogram_per_band_on_cuda(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
) -> std::result::Result<Vec<RoomBandHistogram>, String> {
    let rt = crate::blackwell::shared_cuda_runtime()
        .ok_or_else(|| "CUDA runtime unavailable".to_string())?;
    raytrace_hoa_histogram_per_band_on_runtime(
        &rt,
        geom,
        atm,
        src_m,
        n_rays,
        max_bounces,
        n_time_bins,
        bin_dt_s,
        seed,
    )
}

/// Optional GPU-offloaded ten-band Monte Carlo ray tracing. Uses the per-band
/// `raytrace_hoa.cu` launches when `use_cuda` is true and a live NVIDIA GPU is
/// detected, otherwise falls back deterministically to
/// [`raytrace_hoa_histogram_per_band`]. Every dispatch is recorded in
/// [`crate::cuda_report`].
#[allow(clippy::too_many_arguments)]
pub fn raytrace_hoa_histogram_per_band_with_cuda(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
    use_cuda: bool,
) -> Vec<RoomBandHistogram> {
    #[cfg(feature = "cuda")]
    if use_cuda && n_rays > 0 && n_time_bins > 0 && max_bounces > 0 {
        match crate::blackwell::shared_cuda_runtime() {
            Some(rt) => match raytrace_hoa_histogram_per_band_on_runtime(
                &rt,
                geom,
                atm,
                src_m,
                n_rays,
                max_bounces,
                n_time_bins,
                bin_dt_s,
                seed,
            ) {
                Ok(hist) => {
                    crate::cuda_report::record_gpu(
                        "raytrace-hoa-bands",
                        format!("{ROOM_BAND_COUNT} bands x {n_rays} rays x {max_bounces} bounces"),
                    );
                    return hist;
                }
                Err(e) => crate::cuda_report::record_cpu_fallback("raytrace-hoa-bands", e),
            },
            None => crate::cuda_report::record_cpu_fallback(
                "raytrace-hoa-bands",
                "CUDA runtime unavailable",
            ),
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = use_cuda;
    raytrace_hoa_histogram_per_band(
        geom,
        atm,
        src_m,
        n_rays,
        max_bounces,
        n_time_bins,
        bin_dt_s,
        seed,
    )
}

/// Strictly single-threaded reference evaluation of [`raytrace_hoa_histogram`] (used to
/// verify bit-for-bit thread-count invariance of the native CPU tracer).
#[allow(clippy::too_many_arguments)]
pub fn raytrace_hoa_histogram_serial(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    src_m: [f64; 3],
    n_rays: usize,
    max_bounces: usize,
    n_time_bins: usize,
    bin_dt_s: f64,
    seed: u64,
) -> Vec<[f64; HOA_CH]> {
    if n_rays == 0 || n_time_bins == 0 {
        return vec![[0.0_f64; HOA_CH]; n_time_bins];
    }
    let per_ray: Vec<Vec<NativeArrival>> = (0..n_rays)
        .map(|ray_id| {
            trace_native_ray_band(
                geom,
                atm,
                src_m,
                ray_id,
                n_rays,
                max_bounces,
                seed,
                ROOM_BAND_MID,
            )
        })
        .collect();
    reduce_native_arrivals(&per_ray, atm, n_time_bins, bin_dt_s)
}

/// Per-band HOA-vector energy envelope `sqrt(sum_c h_c^2)` over all 64
/// channels (W included) for every 4 ms histogram bin, plus each band's own
/// maximum.
///
/// The envelope modulates the late tail, so normalising each band by its own
/// maximum preserves that band's decay rate. The pre-fix code divided every band
/// by one global maximum and floored the result at `0.15` (−16.5 dB), at which
/// point a strongly absorbing band stopped decaying and its tail inherited
/// `base_l`/`base_r`'s broadband rate instead of its own RT60.
fn band_energy_envelopes(
    hist_bands: &[RoomBandHistogram],
    n_bins: usize,
) -> (Vec<Vec<f64>>, [f64; ROOM_BAND_COUNT]) {
    let mut band_bin_energies = vec![vec![0.0_f64; n_bins]; ROOM_BAND_COUNT];
    let mut band_max_e = [0.0_f64; ROOM_BAND_COUNT];
    for (t, row) in hist_bands.iter().take(n_bins).enumerate() {
        for band in 0..ROOM_BAND_COUNT {
            let e = row[band].iter().map(|x| x * x).sum::<f64>().sqrt();
            band_bin_energies[band][t] = e;
            band_max_e[band] = band_max_e[band].max(e);
        }
    }
    (band_bin_energies, band_max_e)
}

/// `ABRAS_SABOTAGE_BAND_NORM=1`: restore the pre-R3-2 per-band division by
/// each band's own maximum, so every active band and every room starts at the
/// same unit level and the two-room level/D-R test collapses to ~0 dB (red).
fn band_norm_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_BAND_NORM").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Per-band normalized amplitude shape `sqrt(e / max_band)` — the pre-R3-2
/// envelope, used by the sabotage leg and by scale-invariant in-crate tests.
///
/// `e = ||hist_row[band]||₂` is `band_energy_envelopes`' per-bin value; the
/// divisor is the band's own maximum, so a band whose maximum is in the first
/// bin starts at 1.0.
fn band_relative_amplitudes(
    energies: &[Vec<f64>],
    maxima: &[f64; ROOM_BAND_COUNT],
) -> Vec<Vec<f64>> {
    energies
        .iter()
        .enumerate()
        .map(|(band, energies)| {
            let scale = if maxima[band] > 1e-12 {
                1.0 / maxima[band]
            } else {
                0.0
            };
            // `ABRAS_SABOTAGE_ENVELOPE_CLAMP` restores the pre-fix 0.15
            // (−16.48 dB) amplitude floor, so an absorbing band flat-lines.
            if envelope_clamp_sabotage() {
                energies
                    .iter()
                    .map(|e| (e * scale).sqrt().max(0.15))
                    .collect()
            } else {
                energies.iter().map(|e| (e * scale).sqrt()).collect()
            }
        })
        .collect()
}

/// Per-band absolute amplitude envelopes, alongside each band's maximum for
/// the "any late energy" gate.
///
/// R3-2: the pre-fix envelope was the normalized shape
/// [`band_relative_amplitudes`], so every active band and every room started
/// at the same unit level and differed only in decay slope. Production
/// rescales that shape by the band's own maximum
/// (`sqrt(e / max) * max = sqrt(e * max)`): at the initial bin (`e ≈ max`)
/// the envelope equals the band maximum, restoring the band's absolute
/// initial energy and the room's direct-to-reverberant ratio, while the
/// shape's decay rate is unchanged. One room-independent calibration
/// ([`LATE_FIELD_ABSOLUTE_GAIN`]) is applied later in `scale`, so inter-band
/// and inter-room levels survive.
///
/// A band whose maximum is at or below the numerical floor (`1e-12`) emits
/// all zeros instead of a meaningless ratio.
fn band_amplitude_envelopes(
    hist_bands: &[RoomBandHistogram],
    n_bins: usize,
) -> (Vec<Vec<f64>>, [f64; ROOM_BAND_COUNT]) {
    let (energies, maxima) = band_energy_envelopes(hist_bands, n_bins);
    let relative = band_relative_amplitudes(&energies, &maxima);
    if band_norm_sabotage() {
        return (relative, maxima);
    }
    let amplitude = relative
        .iter()
        .enumerate()
        .map(|(band, relative)| {
            if maxima[band] > 1e-12 {
                relative.iter().map(|&r| r * maxima[band]).collect()
            } else {
                vec![0.0_f64; n_bins]
            }
        })
        .collect();
    (amplitude, maxima)
}

/// One band's declarative amplitude envelope: keep the ray samples up to the
/// band's peak bin (the late-field onset), then decay as
/// `peak * 10^(-3 (t - t_peak) / t60)` — the amplitude form of a 60 dB energy
/// decay in `t60` seconds. `peak` is the ray band maximum, so the level — and
/// with it the direct-to-reverberant ratio — is unchanged.
fn analytic_band_envelope(ray_band: &[f64], peak: f64, t60: f64, bin_dt_s: f64) -> Vec<f64> {
    let peak_bin = ray_band
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let t_peak = peak_bin as f64 * bin_dt_s;
    ray_band
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if i < peak_bin {
                v
            } else {
                let t = i as f64 * bin_dt_s - t_peak;
                peak * 10.0_f64.powf(-3.0 * t / t60)
            }
        })
        .collect()
}

/// Replace the ray-traced decay rate with the preset's documented per-band
/// RT60 wherever one exists ([`RoomAcousticTargets::rt60_bands_s`]), keeping
/// the ray field's onset, level and direction.
///
/// `ray_env[band]` is the absolute amplitude envelope
/// `sqrt(e * max)` over `bin_dt_s` bins from [`band_amplitude_envelopes`].
/// For a band with `rt60_bands_s[band] = Some(t60)` the envelope keeps the ray
/// samples up to the band's peak bin (the late-field onset) and then decays as
/// `peak * 10^(-3 (t - t_peak) / t60)`, the amplitude form of a 60 dB energy
/// decay in `t60` seconds; `peak` is the ray band maximum, so the level — and
/// with it the direct-to-reverberant ratio — is unchanged. Bands without a
/// declared target keep the ray envelope untouched.
///
/// A preset with [`RoomAcousticTargets::render_mid_declaratively`] publishes
/// only a mid-band value, so no per-band curve exists to apply; instead the
/// design material table's Eyring curve ([`RoomGeometry::eyring_rt60_bands`])
/// is scaled so the 1 kHz band lands on the published `mid_rt60_s`, and that
/// shape drives every band. The other `Rt60Model::MidBandOnly` presets
/// (control room, theater) keep their ray envelopes, so their existing
/// calibration is unaffected.
fn declarative_t60_envelopes(
    geom: &RoomGeometry,
    ray_env: &[Vec<f64>],
    band_max_e: &[f64; ROOM_BAND_COUNT],
    bin_dt_s: f64,
) -> Vec<Vec<f64>> {
    let mut env = ray_env.to_vec();
    let Some(targets) = geom.targets.as_ref() else {
        return env;
    };
    let mid_anchored: Option<[f64; ROOM_BAND_COUNT]> = if targets.render_mid_declaratively {
        let eyring = geom.eyring_rt60_bands(&AtmosphereCfg::default());
        let anchor = eyring[ROOM_BAND_MID];
        if anchor.is_finite()
            && anchor > 0.0
            && targets.mid_rt60_s.is_finite()
            && targets.mid_rt60_s > 0.0
        {
            let scale = targets.mid_rt60_s / anchor;
            Some(std::array::from_fn(|b| eyring[b] * scale))
        } else {
            None
        }
    } else {
        None
    };
    for band in 0..ROOM_BAND_COUNT {
        let t60 = match mid_anchored {
            Some(curve) => curve[band],
            None => match targets.rt60_bands_s[band] {
                Some(t60) => t60,
                None => continue,
            },
        };
        if !(t60.is_finite() && t60 > 0.0) || band_max_e[band] <= 1e-12 || bin_dt_s <= 0.0 {
            continue;
        }
        env[band] = analytic_band_envelope(&ray_env[band], band_max_e[band], t60, bin_dt_s);
    }
    env
}

/// Room-independent calibration from ray-histogram energy to late-tail
/// amplitude.
///
/// `band_amplitude_envelopes` keeps the ray model's absolute units. On the
/// BS.1116 control room (the reference geometry) the loudest band maximum
/// measures ~`1.1e-2` there at Preview and ~`1e-2` at Production, so `100`
/// lands its initial envelope near the unit peak the pre-R3-2 per-band
/// normalization produced. It is deliberately one constant for every room: a
/// per-room or per-band normalization would erase exactly the level
/// differences R3-2 restores.
const LATE_FIELD_ABSOLUTE_GAIN: f64 = 100.0;

/// `ABRAS_SABOTAGE_ZONE_FADE=1`: restore the pre-fix late-field stitch — every
/// zone fades to zero inside its own disjoint `[s0, s1)` range — so the 8 ms
/// V-notch at each internal zone boundary returns and the constant-envelope
/// stitch test goes red.
fn zone_fade_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_ZONE_FADE").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Sample range one late-field zone writes into.
///
/// The nominal support is `[s0, s1)`. Every zone except the last also writes
/// the `xfade`-sample crossfade tail into the next zone's start, so adjacent
/// zone windows overlap instead of each fading to zero inside its own disjoint
/// range. Sabotage restores the pre-fix disjoint range.
fn zone_write_range(
    z: usize,
    s0: usize,
    s1: usize,
    xfade: usize,
    n_zones: usize,
) -> (usize, usize) {
    if zone_fade_sabotage() {
        (s0, s1)
    } else if z + 1 < n_zones {
        (s0, s1 + xfade)
    } else {
        (s0, s1)
    }
}

/// Sum-to-one zone crossfade gain at sample `i`.
///
/// Adjacent zones overlap exactly over `xfade` samples: the earlier zone keeps
/// a raised-cosine fade-out `0.5*(1 + cos(pi*t/xfade))` while the later zone
/// fades in with the complementary `0.5*(1 - cos(pi*t/xfade))`, so their sum is
/// one on coherent content. The pre-fix windows fade both edges to zero inside
/// disjoint ranges — an 8 ms V-notch at every boundary.
fn zone_fade_gain(z: usize, i: usize, s0: usize, s1: usize, xfade: usize, n_zones: usize) -> f64 {
    if zone_fade_sabotage() {
        let mut win = 1.0_f64;
        if z > 0 && i >= s0 && i - s0 < xfade {
            win *= 0.5 * (1.0 - (PI * ((i - s0) as f64) / (xfade as f64)).cos());
        }
        if z + 1 < n_zones && i < s1 && s1 - i <= xfade {
            win *= 0.5 * (1.0 - (PI * ((s1 - i) as f64) / (xfade as f64)).cos());
        }
        return win;
    }
    let mut win = 1.0_f64;
    if z > 0 && i >= s0 && i - s0 < xfade {
        win *= 0.5 * (1.0 - (PI * ((i - s0) as f64) / (xfade as f64)).cos());
    }
    if z + 1 < n_zones && i >= s1 && i - s1 < xfade {
        win *= 0.5 * (1.0 + (PI * ((i - s1) as f64) / (xfade as f64)).cos());
    }
    win
}

/// High-pass shading applied to the decoded late-tail spectrum above
/// `f_xover` (below it the FDTD modal layer owns the response).
///
/// Deliberately frequency-only: molecular air absorption is **not** applied
/// here. The ten-band ray reduction already weights every arrival by
/// `air_gain_linear(f_band, path_length)²` (ISO 9613-1 at the band centre), so
/// the extra `air_gain_linear(f, zone_dist_m.min(60))` factor this function
/// replaced attenuated the late tail twice.
#[inline]
fn tail_highpass_shading(f_hz: f64, f_xover: f64) -> f64 {
    let x_hp = f_hz / f_xover.max(200.0);
    let hp = (x_hp * x_hp) / (1.0 + x_hp * x_hp);
    // `ABRAS_SABOTAGE_TAIL_AIR` restores the pre-fix second ISO 9613-1 air
    // gain over the documented 60 m cap; the production form is frequency-only.
    if tail_air_sabotage() {
        return hp * AtmosphereCfg::default().air_gain_linear(f_hz, 60.0);
    }
    hp
}

/// Stereo tail of the 8-line paraunitary scattering FDN: the bit-exact CUDA
/// replay (`room-tail` stage) when `use_cuda` is set and a device is live, else
/// the CPU recursion. The two peers are bit-identical by construction, so the
/// fallback changes only where the work runs.
fn scattering_fdn_tail(
    sample_rate: u32,
    rt60_dc_s: f64,
    rt60_nyq_s: f64,
    len: usize,
    use_cuda: bool,
) -> (Vec<f64>, Vec<f64>) {
    #[cfg(feature = "cuda")]
    if use_cuda
        && let Some(tail) = crate::try_run_fdn_tail_gpu(sample_rate, rt60_dc_s, rt60_nyq_s, len)
    {
        return tail;
    }
    #[cfg(not(feature = "cuda"))]
    let _ = use_cuda;
    let mut fdn = ScatteringFdn::new(sample_rate, rt60_dc_s, rt60_nyq_s);
    fdn.synthesize_stereo_tail(len)
}

/// Ternary velvet-noise diffusion: the bit-exact CUDA PCG64 replay (`velvet`
/// stage) when `use_cuda` is set and a device is live, else
/// [`generate_velvet_noise`].
fn velvet_noise(
    len: usize,
    sample_rate: u32,
    density_hz: f64,
    seed: u64,
    use_cuda: bool,
) -> Vec<f64> {
    #[cfg(feature = "cuda")]
    if use_cuda && let Some(v) = crate::try_run_velvet_noise_gpu(len, sample_rate, density_hz, seed)
    {
        return v;
    }
    #[cfg(not(feature = "cuda"))]
    let _ = use_cuda;
    generate_velvet_noise(len, sample_rate, density_hz, seed)
}

/// Per-line outputs `y_i = [S^{-1} b]_i` of the generic constant-gain FDN model
/// at `bins`, interleaved per bin (`len == bins.len() * delays.len()`).
///
/// This is the same system the CUDA `fdn` bins kernel evaluates
/// (`S_ij = δ_ij z_q^{m_i} diag_scale_i − a_eff[i][j]`). The GPU kernel is used
/// when `use_cuda` is set and a device is live; otherwise the CPU peer
/// [`crate::room::fdn::gfdn::fdn_bin_response_cpu`] computes the same values.
/// Returns `None` on invalid sizes or a singular bin.
fn fdn_bin_response(
    n_ir: usize,
    delays: &[usize],
    diag_scale: &[f64],
    a_eff: &[f64],
    b: &[f64],
    bins: &[usize],
    use_cuda: bool,
) -> Option<Vec<Complex>> {
    let ones = vec![1.0_f64; delays.len()];
    #[cfg(feature = "cuda")]
    if use_cuda
        && let Some(gpu) = crate::try_run_fdn_bin_transfer_gpu(
            n_ir, delays, diag_scale, a_eff, b, &ones, bins, false,
        )
    {
        return Some(
            gpu.into_iter()
                .map(|(re, im)| Complex::new(re, im))
                .collect(),
        );
    }
    #[cfg(not(feature = "cuda"))]
    let _ = use_cuda;
    crate::room::fdn::gfdn::fdn_bin_response_cpu(
        n_ir, delays, diag_scale, a_eff, b, &ones, bins, false,
    )
    .ok()
}

/// Per-octave-band equalisation of the scattering-FDN base tail from the
/// network's analytic constant-gain response at the ten octave band centres.
///
/// The 8-line FDN draw colours the base tail's band energies through its
/// delay/gain geometry, independently of the room materials that set the
/// per-band envelopes. Evaluating the response at one bin per band (CUDA `fdn`
/// bins kernel when available, CPU peer otherwise) gives gains
/// `g_b = geometric_mean(|H|) / |H_b|`, clamped to `[0.5, 2.0]`, that remove
/// that draw tilt while preserving the FDN's 1-pole damping (which the
/// constant-gain model does not contain).
fn fdn_band_equalization(
    fdn: &ScatteringFdn,
    fs: f64,
    n_fft: usize,
    use_cuda: bool,
) -> [f64; ROOM_BAND_COUNT] {
    let delays: Vec<usize> = fdn.delays.to_vec();
    let diag_scale: Vec<f64> = fdn.g_line.iter().map(|&g| 1.0 / g.max(1e-12)).collect();
    let a_eff: Vec<f64> = fdn.matrix.iter().flatten().copied().collect();
    // Exact injection and readout taps of `synthesize_stereo_tail`; `c = 1`
    // makes the shim return y_i and the two readouts are applied here.
    let b = [
        0.353_553_39,
        -0.353_553_39,
        0.353_553_39,
        -0.353_553_39,
        0.353_553_39,
        -0.353_553_39,
        0.353_553_39,
        -0.353_553_39,
    ];
    let out_l = [0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5, 0.0];
    let out_r = [0.0, 0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5];
    let bins: Vec<usize> = ROOM_BANDS_HZ
        .iter()
        .map(|&f| (((f / fs) * n_fft as f64).round() as usize).min(n_fft / 2))
        .collect();
    let Some(resp) = fdn_bin_response(n_fft, &delays, &diag_scale, &a_eff, &b, &bins, use_cuda)
    else {
        return [1.0; ROOM_BAND_COUNT];
    };
    let mut mag = [0.0_f64; ROOM_BAND_COUNT];
    for (band, row) in resp.as_chunks::<8>().0.iter().enumerate() {
        let hl = row
            .iter()
            .zip(out_l)
            .fold(Complex::ZERO, |acc, (&y, g)| acc.add(y.scale(g)));
        let hr = row
            .iter()
            .zip(out_r)
            .fold(Complex::ZERO, |acc, (&y, g)| acc.add(y.scale(g)));
        mag[band] = (hl.norm_sq() + hr.norm_sq()).sqrt().max(1e-12);
    }
    let mean_log = mag.iter().map(|m| m.ln()).sum::<f64>() / ROOM_BAND_COUNT as f64;
    let geomean = mean_log.exp();
    std::array::from_fn(|band| (geomean / mag[band]).clamp(0.5, 2.0))
}

/// Synthesize a complete **Hybrid 3D Room BRIR** (`spec_l_add`, `spec_r_add`) for a virtual
/// speaker at `(az_deg, el_deg, distance_m)` by fusing:
/// 1. 3D ISM early reflections (orders 1–2) with wall absorption + molecular `O₂`/`N₂` air,
/// 2. Analytic BTM edge diffraction around room/desk edges,
/// 3. Reciprocal 3D FDTD modal room response below `500 Hz` (passed in from the 2-run
///    acoustic-reciprocity FDTD cache),
/// 4. Deterministic native Monte Carlo ray-traced Order-7 HOA late reflections decoded via MagLS,
///    optionally enriched with Paraunitary Scattering FDN + Velvet Noise diffusion!
#[allow(clippy::too_many_arguments)]
pub fn synthesize_hybrid_room_reflections(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    magls: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    src_m: [f64; 3],
    fdtd_l_low: Option<&[f64]>,
    fdtd_r_low: Option<&[f64]>,
    fdtd_dt_s: f64,
    use_fdn_velvet: bool,
    quality: RoomQuality,
    tail_duration_s: f64,
    seed: u64,
    plan: &FftPlan,
) -> (Vec<Complex>, Vec<Complex>) {
    synthesize_hybrid_room_reflections_with_cuda(
        geom,
        atm,
        magls,
        freqs,
        fs,
        pre_delay_s,
        src_m,
        fdtd_l_low,
        fdtd_r_low,
        fdtd_dt_s,
        use_fdn_velvet,
        quality,
        tail_duration_s,
        seed,
        plan,
        false,
    )
}

/// Same as [`synthesize_hybrid_room_reflections`] with opt-in zero-FMA CUDA GPU offload for
/// stochastic ray tracing (`raytrace_hoa.cu`; GPU path is the CUDA peer of the native CPU
/// tracer, parity bounded by a measured Monte Carlo tolerance).
#[allow(clippy::too_many_arguments)]
pub fn synthesize_hybrid_room_reflections_with_cuda(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    magls: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    src_m: [f64; 3],
    fdtd_l_low: Option<&[f64]>,
    fdtd_r_low: Option<&[f64]>,
    fdtd_dt_s: f64,
    use_fdn_velvet: bool,
    quality: RoomQuality,
    tail_duration_s: f64,
    seed: u64,
    plan: &FftPlan,
    use_cuda: bool,
) -> (Vec<Complex>, Vec<Complex>) {
    synthesize_hybrid_room_reflections_with_cuda_and_head_tracking(
        geom,
        atm,
        magls,
        freqs,
        fs,
        pre_delay_s,
        src_m,
        fdtd_l_low,
        fdtd_r_low,
        fdtd_dt_s,
        use_fdn_velvet,
        quality,
        tail_duration_s,
        seed,
        plan,
        None,
        use_cuda,
    )
}

/// One contributing `(zone, band)` of a room late-field synthesis, captured by
/// [`synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe`] and used as
/// the record type of [`LateFieldPlan`].
///
/// Stage 1 API: not a stable interface.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct LateFieldBand {
    /// Zone index (`0..4`, 4 ms HOA histogram zones, earliest first).
    pub zone: usize,
    /// Octave band index (`0..`[`ROOM_BAND_COUNT`]).
    pub band: usize,
    /// Normalized order-7 HOA histogram vector summed over the zone's bins.
    pub sh: [f64; HOA_CH],
    /// Zone-windowed, band-enveloped left-ear tail spectrum (`nb` bins).
    pub tail_l: Vec<Complex>,
    /// Zone-windowed, band-enveloped right-ear tail spectrum (`nb` bins).
    pub tail_r: Vec<Complex>,
    /// Per-bin late gain: `0.18 * hp_gain[k] * band_weight[k][band] * fdn_band_gain[band]`.
    pub scale: Vec<f64>,
}

/// Stage 0 name for [`LateFieldBand`], kept for the probe/measurement API.
#[doc(hidden)]
pub type HybridRoomLateBand = LateFieldBand;

/// ZERO-pose late-field plan: the ordered `(zone, band)` records plus the histogram and
/// tail dimensions. `accumulate_zero` is the current production late-field path; a
/// plan can also be injected into
/// [`synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_with_late_plan`] to
/// replace only the late layer (Stage 1 extraction).
///
/// Stage 1 API: not a stable interface.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct LateFieldPlan {
    /// Contributing `(zone, band)` cells in synthesis order.
    pub bands: Vec<LateFieldBand>,
    /// Number of 4 ms histogram bins used.
    pub n_bins: usize,
    /// Tail length in samples (0 when no late energy was synthesized).
    pub tail_len: usize,
}

impl LateFieldPlan {
    /// Build a plan from a probe snapshot. The probe's raw `sh`, tail spectra and scale
    /// are exactly the plan records; decode is deferred to [`Self::accumulate_zero`].
    pub fn from_probe(probe: &HybridRoomLateFieldProbe) -> Self {
        Self {
            bands: probe.bands.clone(),
            n_bins: probe.n_bins,
            tail_len: probe.tail_len,
        }
    }

    /// The current ZERO-pose late-field accumulation, bit-identical to the pre-Stage-1
    /// loop: per band, decode `sh` with the fixed MagLS decoder (or the static
    /// head-tracked decoder), then add `tail * decode * scale` in band order.
    pub fn accumulate_zero(
        &self,
        magls: &MagLsDecoder,
        head_tracking: Option<&crate::plus::HeadTrackedRoomDecoder>,
        out_l: &mut [Complex],
        out_r: &mut [Complex],
    ) {
        for band in &self.bands {
            debug_assert_eq!(band.tail_l.len(), out_l.len());
            debug_assert_eq!(band.tail_r.len(), out_r.len());
            let (hl, hr) = match head_tracking {
                Some(ht) => ht.decode_zone(&band.sh),
                None => magls.decode_sh_spectrum(&band.sh),
            };
            for k in 0..out_l.len() {
                let scale = band.scale[k];
                if scale != 0.0 {
                    out_l[k] = out_l[k].add(band.tail_l[k].mul(hl[k]).scale(scale));
                    out_r[k] = out_r[k].add(band.tail_r[k].mul(hr[k]).scale(scale));
                }
            }
        }
    }

    /// Record the plan's late-only contribution into a probe, preserving the probe's
    /// per-band order and `late_l/late_r` accumulation.
    fn add_to_probe(
        &self,
        magls: &MagLsDecoder,
        head_tracking: Option<&crate::plus::HeadTrackedRoomDecoder>,
        probe: &mut HybridRoomLateFieldProbe,
    ) {
        probe.n_bins = self.n_bins;
        probe.tail_len = self.tail_len;
        for band in &self.bands {
            let (hl, hr) = match head_tracking {
                Some(ht) => ht.decode_zone(&band.sh),
                None => magls.decode_sh_spectrum(&band.sh),
            };
            for k in 0..probe.late_l.len() {
                let scale = band.scale[k];
                if scale != 0.0 {
                    probe.late_l[k] = probe.late_l[k].add(band.tail_l[k].mul(hl[k]).scale(scale));
                    probe.late_r[k] = probe.late_r[k].add(band.tail_r[k].mul(hr[k]).scale(scale));
                }
            }
            probe.bands.push(band.clone());
        }
    }
}

/// Head-grid bin count in [`RoomDecodeGrids`]: 257 bins of a 512-point FFT.
pub const ROOM_HEAD_GRID_BINS: usize = 257;
/// Tail-grid bin count in [`RoomDecodeGrids`]: 2,049 bins of a 4,096-point FFT.
pub const ROOM_TAIL_GRID_BINS: usize = 2_049;

/// Pose-dependent binaural decoder grids for the World-Space NUPOLA bus (design note
/// §4): the host-side rotated MagLS rows `D'_e(k) = D_e(k) * R`, sampled on the two
/// bus grids.
///
/// Layout is `[ear][i][bin]` with split re/im: index
/// `(e * HOA_CH + i) * ROOM_HEAD_GRID_BINS + k` for the head grid and
/// `(e * HOA_CH + i) * ROOM_TAIL_GRID_BINS + b` for the tail grid.
///
/// Verification-only reference: this snapshot is consumed by the room decoder-grid
/// tests only; production pose folding is `LateHoaBusEngine::decoder_for_pose`
/// (plus.rs), which rotates `LateHoaBusDecoder` rows directly.
///
/// Stage 2 API: not a stable interface.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct RoomDecodeGrids {
    /// Head grid: `D'` at synthesis bin `64k` (4,096-grid bin `8k`), 257 bins.
    pub head_re: Vec<f64>,
    /// Head grid imaginary part, same layout as [`Self::head_re`].
    pub head_im: Vec<f64>,
    /// Tail grid: `D'` at synthesis bin `8b` (4,096-FFT grid), 2,049 bins.
    pub tail_re: Vec<f64>,
    /// Tail grid imaginary part, same layout as [`Self::tail_re`].
    pub tail_im: Vec<f64>,
}

/// Fill one `[i][bin]` grid from decoder rows sampled every `bin_stride` synthesis bins.
fn fill_decode_grid(
    dec: &[[Complex; HOA_CH]],
    rmat: Option<&[[f64; HOA_CH]; HOA_CH]>,
    bin_stride: usize,
    bins: usize,
    base: usize,
    re: &mut [f64],
    im: &mut [f64],
) {
    for i in 0..HOA_CH {
        for k in 0..bins {
            let d = &dec[bin_stride * k];
            let v = match rmat {
                None => d[i],
                Some(m) => {
                    let mut acc = Complex::ZERO;
                    for (l, dl) in d.iter().enumerate() {
                        let c = m[l][i];
                        if c != 0.0 {
                            acc = acc.add(dl.scale(c));
                        }
                    }
                    acc
                }
            };
            let idx = base + i * bins + k;
            re[idx] = v.re;
            im[idx] = v.im;
        }
    }
}

/// Build the pose-dependent decoder grids consumed by the World-Space NUPOLA bus.
///
/// `D'_e(k) = D_e(k) * R`, with `R` the real-SH rotation for `pose` (yaw/pitch/roll;
/// translation is ignored, matching the rotation-only gate). The host-side path is the
/// one verified by
/// `rotation_cross_check_decoder_grids_match_star_bake_at_nonzero_pose`.
///
/// `Pose::ZERO` returns the unrotated synthesis rows bit-identically to the fold
/// emitter's samples (`decoder.dec_*[64k][i]` and `decoder.dec_*[8b][i]`). Requires the
/// 48 kHz / 32,768-point synthesis grid (16,385 bins); panics otherwise.
///
/// Stage 2 API: not a stable interface.
#[doc(hidden)]
pub fn room_decode_grids_for_pose(
    decoder: &MagLsDecoder,
    pose: crate::tracking::Pose,
) -> RoomDecodeGrids {
    let nb = decoder.freqs.len();
    assert!(
        nb >= 16_385,
        "room decode grids need the 32,768-point synthesis grid (16,385 bins); \
         decoder has {nb}"
    );
    let mut out = RoomDecodeGrids {
        head_re: vec![0.0_f64; 2 * HOA_CH * ROOM_HEAD_GRID_BINS],
        head_im: vec![0.0_f64; 2 * HOA_CH * ROOM_HEAD_GRID_BINS],
        tail_re: vec![0.0_f64; 2 * HOA_CH * ROOM_TAIL_GRID_BINS],
        tail_im: vec![0.0_f64; 2 * HOA_CH * ROOM_TAIL_GRID_BINS],
    };
    let zero_pose = pose.yaw_deg == 0.0 && pose.pitch_deg == 0.0 && pose.roll_deg == 0.0;
    // Env-gated sabotage scaffolding: force the unrotated grids to prove the rotation
    // assertions discriminate. The unset path is the contract.
    let sabotage = rotation_sabotage();
    if sabotage {
        eprintln!("ABRAS_SABOTAGE_ROTATION set: decode grids built without rotation");
    }
    let rmat = if zero_pose || sabotage {
        None
    } else {
        Some(
            *crate::tracking::RotationPlan::from_pose(pose)
                .rotation()
                .matrix(),
        )
    };
    for e in 0..2 {
        let dec = if e == 0 {
            &decoder.dec_l
        } else {
            &decoder.dec_r
        };
        fill_decode_grid(
            dec,
            rmat.as_ref(),
            64,
            ROOM_HEAD_GRID_BINS,
            e * HOA_CH * ROOM_HEAD_GRID_BINS,
            &mut out.head_re,
            &mut out.head_im,
        );
        fill_decode_grid(
            dec,
            rmat.as_ref(),
            8,
            ROOM_TAIL_GRID_BINS,
            e * HOA_CH * ROOM_TAIL_GRID_BINS,
            &mut out.tail_re,
            &mut out.tail_im,
        );
    }
    out
}

/// Stage 0 snapshot of one source's room late field. See
/// [`synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe`].
///
/// Stage 0 measurement API: not a stable interface.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct HybridRoomLateFieldProbe {
    /// Contributing `(zone, band)` cells in synthesis order.
    pub bands: Vec<HybridRoomLateBand>,
    /// Late-field-only left-ear spectrum, accumulated in the production order.
    pub late_l: Vec<Complex>,
    /// Late-field-only right-ear spectrum, accumulated in the production order.
    pub late_r: Vec<Complex>,
    /// Per-band relative ray-histogram peak (`band_max_e` in synthesis).
    pub band_max_e: [f64; ROOM_BAND_COUNT],
    /// Number of 4 ms histogram bins used.
    pub n_bins: usize,
    /// Tail length in samples (0 when no late energy was synthesized).
    pub tail_len: usize,
}

/// As [`synthesize_hybrid_room_reflections_with_cuda`], with a static head pose
/// applied to the late HOA field before decoding.
///
/// `head_tracking` rotates every per-band/per-zone order-7 coefficient vector
/// through [`crate::plus::HeadTrackedRoomDecoder::decode_zone`] (one
/// `RotationPlan::rotate_hop` on the 64 coefficients), then decodes it with the
/// filters it owns; `None` keeps the unrotated `magls.decode_sh_spectrum` call.
/// The ISM early reflections and BTM diffraction stay on the fixed `magls`
/// decode: the pose rotates the room's HOA late field, not the incoming
/// early-tap directions.
///
/// This is a **static-pose** integration: one pose per render. Per-hop
/// streaming on a time-domain HOA bus is
/// [`crate::plus::HeadTrackedRoomDecoder::rotate_hop`], but this renderer takes
/// no live pose input.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_hybrid_room_reflections_with_cuda_and_head_tracking(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    magls: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    src_m: [f64; 3],
    fdtd_l_low: Option<&[f64]>,
    fdtd_r_low: Option<&[f64]>,
    fdtd_dt_s: f64,
    use_fdn_velvet: bool,
    quality: RoomQuality,
    tail_duration_s: f64,
    seed: u64,
    plan: &FftPlan,
    head_tracking: Option<&crate::plus::HeadTrackedRoomDecoder>,
    use_cuda: bool,
) -> (Vec<Complex>, Vec<Complex>) {
    synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_impl(
        geom,
        atm,
        magls,
        freqs,
        fs,
        pre_delay_s,
        src_m,
        fdtd_l_low,
        fdtd_r_low,
        fdtd_dt_s,
        use_fdn_velvet,
        quality,
        tail_duration_s,
        seed,
        plan,
        head_tracking,
        use_cuda,
        None,
        true,
        canonical_btm_ears(geom).0,
        canonical_btm_ears(geom).1,
        None,
    )
}

/// Canonical ZERO-pose BTM ear positions: `listener ± 0.0875 m` on `+y`.
pub(crate) fn canonical_btm_ears(geom: &RoomGeometry) -> ([f64; 3], [f64; 3]) {
    (
        [
            geom.listener_m[0],
            geom.listener_m[1] + 0.0875,
            geom.listener_m[2],
        ],
        [
            geom.listener_m[0],
            geom.listener_m[1] - 0.0875,
            geom.listener_m[2],
        ],
    )
}

/// World-to-head rotation matrix `M(g)` for a tracking pose, matching
/// `HoARotation::from_yaw_pitch_roll` and [`RotationPlan`] exactly:
/// `M(g) · y(d_world) = y(g · d_world)`.
///
/// [`RotationPlan`]: crate::tracking::RotationPlan
pub(crate) fn pose_world_to_head(pose: &crate::tracking::Pose) -> [[f64; 3]; 3] {
    let (sy, cy) = pose.yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pose.pitch_deg.to_radians().sin_cos();
    let (sr, cr) = pose.roll_deg.to_radians().sin_cos();
    [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
}

/// Rotate a head-frame direction `(az, el)` into the current pose's head frame.
///
/// At `Pose::ZERO` the inputs are returned bit-identically, so the ZERO-pose
/// direct bake is unchanged by the pose-parameterized path.
pub(crate) fn rotate_head_direction(
    az_deg: f64,
    el_deg: f64,
    pose: &crate::tracking::Pose,
) -> (f64, f64) {
    if *pose == crate::tracking::Pose::ZERO {
        return (az_deg, el_deg);
    }
    let m = pose_world_to_head(pose);
    let d = crate::scattering::sph_to_cart(az_deg, el_deg, 1.0);
    let x = m[0][0] * d[0] + m[0][1] * d[1] + m[0][2] * d[2];
    let y = m[1][0] * d[0] + m[1][1] * d[1] + m[1][2] * d[2];
    let z = m[2][0] * d[0] + m[2][1] * d[1] + m[2][2] * d[2];
    (
        y.atan2(x).to_degrees(),
        z.clamp(-1.0, 1.0).asin().to_degrees(),
    )
}

/// BTM ear positions at a head pose: the canonical head-frame offsets
/// `(0, ±0.0875, 0)` mapped into world space by `M(g)ᵀ`.
pub(crate) fn canonical_btm_ears_at_pose(
    geom: &RoomGeometry,
    pose: &crate::tracking::Pose,
) -> ([f64; 3], [f64; 3]) {
    if *pose == crate::tracking::Pose::ZERO {
        return canonical_btm_ears(geom);
    }
    let m = pose_world_to_head(pose);
    // Column `j` of `Mᵀ` is row `j` of `M`; apply to the head-frame offset.
    let off = [0.0, 0.0875, 0.0];
    let world = [
        m[0][0] * off[0] + m[1][0] * off[1] + m[2][0] * off[2],
        m[0][1] * off[0] + m[1][1] * off[1] + m[2][1] * off[2],
        m[0][2] * off[0] + m[1][2] * off[1] + m[2][2] * off[2],
    ];
    (
        [
            geom.listener_m[0] + world[0],
            geom.listener_m[1] + world[1],
            geom.listener_m[2] + world[2],
        ],
        [
            geom.listener_m[0] - world[0],
            geom.listener_m[1] - world[1],
            geom.listener_m[2] - world[2],
        ],
    )
}

/// Stage 0 inspection API: the same synthesis as
/// [`synthesize_hybrid_room_reflections_with_cuda_and_head_tracking`], also returning the
/// per-`(zone, band)` intermediates and the late-field-only ear spectra. The returned ear
/// spectra are bit-identical to the plain call for identical arguments; the probe only
/// records.
///
/// Stage 0 measurement API: not a stable interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    magls: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    src_m: [f64; 3],
    fdtd_l_low: Option<&[f64]>,
    fdtd_r_low: Option<&[f64]>,
    fdtd_dt_s: f64,
    use_fdn_velvet: bool,
    quality: RoomQuality,
    tail_duration_s: f64,
    seed: u64,
    plan: &FftPlan,
    head_tracking: Option<&crate::plus::HeadTrackedRoomDecoder>,
    use_cuda: bool,
) -> ((Vec<Complex>, Vec<Complex>), HybridRoomLateFieldProbe) {
    let mut probe = HybridRoomLateFieldProbe::default();
    let out = synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_impl(
        geom,
        atm,
        magls,
        freqs,
        fs,
        pre_delay_s,
        src_m,
        fdtd_l_low,
        fdtd_r_low,
        fdtd_dt_s,
        use_fdn_velvet,
        quality,
        tail_duration_s,
        seed,
        plan,
        head_tracking,
        use_cuda,
        None,
        true,
        canonical_btm_ears(geom).0,
        canonical_btm_ears(geom).1,
        Some(&mut probe),
    );
    (out, probe)
}

/// Stage 1 plan-injection API: the same synthesis as
/// [`synthesize_hybrid_room_reflections_with_cuda_and_head_tracking`], except the late
/// field is taken from `late_plan` instead of being re-synthesized. The early layers
/// (ISM, BTM diffraction, FDTD low band) are unchanged. At `Pose::ZERO`, a plan built by
/// [`LateFieldPlan::from_probe`] must reproduce the plain call bit-for-bit.
///
/// Stage 1 API: not a stable interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_with_late_plan(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    magls: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    src_m: [f64; 3],
    fdtd_l_low: Option<&[f64]>,
    fdtd_r_low: Option<&[f64]>,
    fdtd_dt_s: f64,
    use_fdn_velvet: bool,
    quality: RoomQuality,
    tail_duration_s: f64,
    seed: u64,
    plan: &FftPlan,
    head_tracking: Option<&crate::plus::HeadTrackedRoomDecoder>,
    use_cuda: bool,
    late_plan: &LateFieldPlan,
) -> (Vec<Complex>, Vec<Complex>) {
    synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_impl(
        geom,
        atm,
        magls,
        freqs,
        fs,
        pre_delay_s,
        src_m,
        fdtd_l_low,
        fdtd_r_low,
        fdtd_dt_s,
        use_fdn_velvet,
        quality,
        tail_duration_s,
        seed,
        plan,
        head_tracking,
        use_cuda,
        Some(late_plan),
        true,
        canonical_btm_ears(geom).0,
        canonical_btm_ears(geom).1,
        None,
    )
}

/// Stage 5 layer-selection API: the shared room render with the ISM early layer
/// optionally suppressed and the BTM ear positions supplied explicitly.
///
/// `include_ism == false` emits only the BTM diffraction layer, the late field
/// selected by `late_plan`, and the FDTD low band. The E17 split uses it to
/// build the direct-bank residual after the ISM early reflections move to the
/// late-bus HOA fold. `ear_l_m`/`ear_r_m` are the absolute ear positions in the
/// room; pass the canonical `listener ± 0.0875 m` positions for the ZERO pose.
///
/// Stage 5 API: not a stable interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn synthesize_hybrid_room_reflections_layers(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    magls: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    src_m: [f64; 3],
    fdtd_l_low: Option<&[f64]>,
    fdtd_r_low: Option<&[f64]>,
    fdtd_dt_s: f64,
    use_fdn_velvet: bool,
    quality: RoomQuality,
    tail_duration_s: f64,
    seed: u64,
    plan: &FftPlan,
    include_ism: bool,
    ear_l_m: [f64; 3],
    ear_r_m: [f64; 3],
    use_cuda: bool,
    late_plan: &LateFieldPlan,
) -> (Vec<Complex>, Vec<Complex>) {
    synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_impl(
        geom,
        atm,
        magls,
        freqs,
        fs,
        pre_delay_s,
        src_m,
        fdtd_l_low,
        fdtd_r_low,
        fdtd_dt_s,
        use_fdn_velvet,
        quality,
        tail_duration_s,
        seed,
        plan,
        None,
        use_cuda,
        Some(late_plan),
        include_ism,
        ear_l_m,
        ear_r_m,
        None,
    )
}

/// Shared implementation of the head-tracked room render. `probe` only records; it never
/// changes the returned spectrum.
#[allow(clippy::too_many_arguments)]
fn synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_impl(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    magls: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    src_m: [f64; 3],
    fdtd_l_low: Option<&[f64]>,
    fdtd_r_low: Option<&[f64]>,
    fdtd_dt_s: f64,
    use_fdn_velvet: bool,
    quality: RoomQuality,
    tail_duration_s: f64,
    seed: u64,
    plan: &FftPlan,
    head_tracking: Option<&crate::plus::HeadTrackedRoomDecoder>,
    use_cuda: bool,
    late_plan: Option<&LateFieldPlan>,
    include_ism: bool,
    ear_l_m: [f64; 3],
    ear_r_m: [f64; 3],
    mut probe: Option<&mut HybridRoomLateFieldProbe>,
) -> (Vec<Complex>, Vec<Complex>) {
    let nb = freqs.len();
    let n_fft = (nb - 1) * 2;
    let c = atm.speed_of_sound_m_s();
    let mut out_l = vec![Complex::ZERO; nb];
    let mut out_r = vec![Complex::ZERO; nb];
    if let Some(p) = probe.as_deref_mut() {
        p.late_l = vec![Complex::ZERO; nb];
        p.late_r = vec![Complex::ZERO; nb];
    }

    let d_dir = ((src_m[0] - geom.listener_m[0]).powi(2)
        + (src_m[1] - geom.listener_m[1]).powi(2)
        + (src_m[2] - geom.listener_m[2]).powi(2))
    .sqrt()
    .max(0.1);
    let t_dir = d_dir / c;

    // Compute physical FDTD 6-PPW crossover frequency directly from `fdtd_dt_s` (`lambda = 0.55`).
    let f_xover = if fdtd_l_low.is_some() && fdtd_dt_s > 1e-6 {
        (0.55 / (6.0 * fdtd_dt_s)).clamp(150.0, 680.0)
    } else {
        500.0
    };
    // `f64::clamp` panics when its bounds cross: the 144 ms floor does not fit
    // a grid with `n_fft/fs - pre_delay_s - 0.02 < 0.144` (`n_fft < 7,920` at
    // 48 kHz), which the public entry below can be called with. Order the
    // bounds instead of asserting them: when the floor fits, keep the old
    // semantics; when it does not, hold the tail to what the grid leaves.
    const MIN_TAIL_DUR_S: f64 = 0.144;
    let grid_tail_s = ((n_fft as f64) / fs - pre_delay_s - 0.02).max(0.0);
    let tail_dur = tail_duration_s.clamp(MIN_TAIL_DUR_S.min(grid_tail_s), grid_tail_s);

    // 1. Layer 1a: 3D Image-Source Method (orders 1–3, closing the 3rd-order gap before ray tracing).
    // `ABRAS_SABOTAGE_FDTD_OLD_STITCH=1` restores the pre-2026-12 seam: the
    // 12 dB/oct ISM high-pass, the modal layer written at `pre_delay` instead of
    // `pre_delay + 8 ms`, the rectangular truncation, and the 24 dB/oct FDTD
    // low-pass with no DC blocker. The regression contract and the braam
    // pre-echo measurement compare against this real old room layer.
    let old_stitch = fdtd_old_stitch_sabotage();
    if include_ism {
        let ism_taps = image_sources_3d(geom, src_m, c, 3);
        for tap in &ism_taps {
            if tap.delay_s > tail_dur {
                continue;
            }
            // Geometric 1/r attenuation relative to direct sound.
            let geom_atten = (d_dir / tap.dist_m.max(0.2)).min(0.85);
            // Decode tap incidence direction through Order-7 MagLS decoder.
            let (hl_dir, hr_dir) = magls.decode_direction(tap.az_deg, tap.el_deg);
            let delay_total = pre_delay_s + tap.delay_s;
            for (k, &f) in freqs.iter().enumerate() {
                // Complementary 4th-order high-pass: below `f_xover` the
                // wave-equation modal layer owns the response. A 12 dB/oct slope
                // left the specular sum within a few dB of the FDTD there, and the
                // two room models cancelled into note-dependent notches.
                let x_hp = f / f_xover;
                let hp = if fdtd_l_low.is_some() {
                    let x2 = x_hp * x_hp;
                    if old_stitch {
                        x2 / (1.0 + x2)
                    } else {
                        let x4 = x2 * x2;
                        x4 / (1.0 + x4)
                    }
                } else {
                    1.0
                };
                let mut wall_g = 1.0_f64;
                for (w_idx, &hits) in tap.wall_hits.iter().enumerate() {
                    if hits > 0 {
                        wall_g *= geom.walls[w_idx].refl_amp(f).powi(hits as i32);
                    }
                }
                let air_g = atm.air_gain_linear(f, tap.dist_m);
                let gain = geom_atten * wall_g * air_g * hp;
                let ph = Complex::from_polar(gain, -2.0 * PI * f * delay_total);
                out_l[k] = out_l[k].add(hl_dir[k].mul(ph));
                out_r[k] = out_r[k].add(hr_dir[k].mul(ph));
            }
        }
    }

    // 2. Layer 2: Analytic BTM Edge Diffraction around desk/baffle edges (time domain -> FFT).
    if !geom.edges.is_empty() {
        let mut btm_l = vec![0.0_f64; n_fft];
        let mut btm_r = vec![0.0_f64; n_fft];
        for edge in &geom.edges {
            add_btm_edge_diffraction(
                edge,
                src_m,
                ear_l_m,
                c,
                fs as u32,
                t_dir,
                pre_delay_s,
                &mut btm_l,
            );
            add_btm_edge_diffraction(
                edge,
                src_m,
                ear_r_m,
                c,
                fs as u32,
                t_dir,
                pre_delay_s,
                &mut btm_r,
            );
        }
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut bl_spec = vec![Complex::ZERO; nb];
        let mut br_spec = vec![Complex::ZERO; nb];
        plan.rfft(&btm_l, &mut scratch, &mut bl_spec);
        plan.rfft(&btm_r, &mut scratch, &mut br_spec);
        for k in 0..nb {
            // Gentle desk-diffraction blend (preserves flat DFEQ while adding real physical edge cue).
            out_l[k] = out_l[k].add(bl_spec[k].scale(0.35));
            out_r[k] = out_r[k].add(br_spec[k].scale(0.35));
        }
    }

    if let Some(late) = late_plan {
        // Stage 1 injection: replace only the late layer. The plan carries the ZERO-pose
        // `(zone, band)` records; early layers above are unchanged.
        late.accumulate_zero(magls, head_tracking, &mut out_l, &mut out_r);
        if let Some(p) = probe.as_deref_mut() {
            late.add_to_probe(magls, head_tracking, p);
        }
    } else {
        // 3. Layer 1b: Parallel deterministic native Monte Carlo Ray Tracing ->
        //    time-varying Order-7 HOA spatial-temporal histogram (`4 ms` bins across `tail_dur`)
        //    decoded through MagLS in 4 directional time zones modulated by the measured ray-traced
        //    energy envelope + Paraunitary Scattering FDN / ternary Velvet Noise diffusion.
        let bin_dt_s = 0.004; // 4 ms HOA energy histogram bins

        // R3-3: the histogram must reach the hall's -35 dB EDC point, not stop at
        // the old 200-bin (0.8 s) ceiling. The validated `target_rt60_s` ceiling
        // of 4.0 s needs a 2.71 s tail (`plus::MAX_N_IR_LONG` at 48 kHz), i.e.
        // 679 bins; 1024 leaves headroom for higher sample rates.
        let n_bins = ((tail_dur / bin_dt_s).round() as usize).clamp(36, 1024);
        let (n_rays, max_bounces) = match quality {
            RoomQuality::Preview => (2_048usize, 48usize),
            RoomQuality::Production => (50_000usize, 72usize),
        };
        let hist_bands = raytrace_hoa_histogram_per_band_with_cuda(
            geom,
            atm,
            src_m,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
            use_cuda,
        );
        // Per-band HOA-vector absolute amplitude envelopes in ray-energy units.
        // One room-independent calibration (`LATE_FIELD_ABSOLUTE_GAIN`, applied
        // in `scale` below) maps them to tail amplitude, so inter-band and
        // inter-room level differences survive instead of being normalised away.
        //
        // Declarative T60: on a preset that documents a per-band RT60 curve
        // (`targets.rt60_bands_s`, its Eyring design fit) that curve owns the
        // late tail's decay rate, while the ray histogram keeps the onset, the
        // level (`band_max_e`) and the per-zone direction. The ray model is a
        // direction/level generator, not a decay estimator for a room whose
        // absorption is concentrated on one surface class (occupied seats vs
        // plaster): there its two-slope decay cannot equal the well-mixed
        // Eyring target the preset documents (measured 1 kHz: 5.9 s against
        // 2.03 s, and doubling every wall's absorption moves it 7%).
        let (ray_amp_env, band_max_e) = band_amplitude_envelopes(&hist_bands, n_bins);
        let band_amp_env = declarative_t60_envelopes(geom, &ray_amp_env, &band_max_e, bin_dt_s);
        let max_bin_e = band_max_e.iter().copied().fold(0.0_f64, f64::max);
        if let Some(p) = probe.as_deref_mut() {
            p.band_max_e = band_max_e;
            p.n_bins = n_bins;
        }

        if max_bin_e > 1e-12 {
            let tail_len = ((tail_dur * fs).round() as usize).min(n_fft.saturating_sub(512));
            if let Some(p) = probe.as_deref_mut() {
                p.tail_len = tail_len;
            }
            // The base is a **flat** diffuse carrier: the per-band ray envelope
            // (`e_rel`, below) owns the late tail's decay rate. The base used to
            // decay at `target_rt60_s` on top of that envelope, so the tail lost
            // 120 dB per target RT60 instead of 60 (audit 1.2; measured on the
            // ControlRoom fixture: 0.0805 s against the envelope's 0.147 s).
            // A flat FDN carrier at `ScatteringFdn`'s T60 clamp ceiling
            // (Schlecht & Habets TASLP 2017; `g_dc = 10^(−3τ/T60)` per delay
            // pass, so 5 s = 12 dB/s): −1.73 dB over the 0.144 s floor,
            // −3.90 dB over the 0.325 s production tail, −7.94 dB at the
            // 0.662 s ceiling of a 32,768-point grid. Slow enough that the
            // ray-band envelope owns the decay rate while the carrier keeps
            // the echo density and band equalisation without a second slope;
            // the velvet layer is flat by construction.
            let mut fdn_band_gain = [1.0_f64; ROOM_BAND_COUNT];
            let (base_l, base_r) = if use_fdn_velvet {
                let flat_rt60_s = 5.0_f64;
                let fdn = ScatteringFdn::new(fs as u32, flat_rt60_s, flat_rt60_s);
                // Analytic band response of the same FDN (`fdn` stage on GPU).
                fdn_band_gain = fdn_band_equalization(&fdn, fs, n_fft, use_cuda);
                let (fl, fr) =
                    scattering_fdn_tail(fs as u32, flat_rt60_s, flat_rt60_s, tail_len, use_cuda);
                let vl = velvet_noise(tail_len, fs as u32, 2_200.0, seed ^ 0xA1, use_cuda);
                let vr = velvet_noise(tail_len, fs as u32, 2_200.0, seed ^ 0xB2, use_cuda);
                let mut bl = vec![0.0_f64; tail_len];
                let mut br = vec![0.0_f64; tail_len];
                for i in 0..tail_len {
                    bl[i] = 0.65 * fl[i] + 0.35 * vl[i] * 0.04;
                    br[i] = 0.65 * fr[i] + 0.35 * vr[i] * 0.04;
                }
                (bl, br)
            } else {
                let vl = velvet_noise(tail_len, fs as u32, 2_200.0, seed ^ 0xC3, use_cuda);
                let vr = velvet_noise(tail_len, fs as u32, 2_200.0, seed ^ 0xD4, use_cuda);
                let mut bl = vec![0.0_f64; tail_len];
                let mut br = vec![0.0_f64; tail_len];
                for i in 0..tail_len {
                    bl[i] = vl[i] * 0.03;
                    br[i] = vr[i] * 0.03;
                }
                (bl, br)
            };

            // Octave-band spectral partition: adjacent triangular weights sum to
            // one at every frequency, so the per-band tails combine into the same
            // overall tail level the single-band renderer used.
            let band_weights: Vec<[f64; ROOM_BAND_COUNT]> = freqs
                .iter()
                .map(|&f| std::array::from_fn(|band| octave_band_weight(f, band)))
                .collect();

            const N_ZONES: usize = 4;
            let bins_per_zone = n_bins / N_ZONES;
            let pre_smp = ((pre_delay_s + 0.012) * fs).round() as usize;
            let mut scratch = vec![Complex::ZERO; n_fft];
            let mut sl_zone = vec![Complex::ZERO; nb];
            let mut sr_zone = vec![Complex::ZERO; nb];
            let mut zone_l = vec![0.0_f64; n_fft];
            let mut zone_r = vec![0.0_f64; n_fft];
            let mut late = LateFieldPlan {
                bands: Vec::new(),
                n_bins,
                tail_len,
            };

            for z in 0..N_ZONES {
                let b0 = z * bins_per_zone;
                let b1 = if z + 1 == N_ZONES {
                    n_bins
                } else {
                    (z + 1) * bins_per_zone
                };
                // High-pass only (FDTD owns the modal band). Molecular air
                // absorption is owned by the ray reduction, which weights every
                // arrival by `air_gain_linear(f_band, path_length)²`; a second
                // zone-mean air gain here attenuated the late tail twice.
                let hp_gain: Vec<f64> = freqs
                    .iter()
                    .map(|&f| tail_highpass_shading(f, f_xover))
                    .collect();

                for band in 0..ROOM_BAND_COUNT {
                    // A band with no recorded late energy contributes nothing; skip
                    // its FFT rather than render a silent zone.
                    if band_max_e[band] <= 1e-12 {
                        continue;
                    }
                    let mut sh_zone = [0.0_f64; HOA_CH];
                    for row in hist_bands.iter().take(b1).skip(b0) {
                        for (acc, &val) in sh_zone.iter_mut().zip(row[band].iter()) {
                            *acc += val;
                        }
                    }
                    let z_norm = sh_zone.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if z_norm <= 1e-12 {
                        continue;
                    }
                    for x in &mut sh_zone {
                        *x /= z_norm;
                    }
                    // The MagLS (or static head-tracked) decode is applied by
                    // `LateFieldPlan::accumulate_zero`, keeping the ZERO-pose plan records
                    // decoder-independent for Stage 2+.

                    zone_l.fill(0.0);
                    zone_r.fill(0.0);
                    let s0 = ((b0 as f64) * bin_dt_s * fs).round() as usize;
                    let s1 = (((b1 as f64) * bin_dt_s * fs).round() as usize).min(tail_len);
                    let xfade = ((0.004 * fs).round() as usize).max(16);
                    // Adjacent zones overlap by `xfade` samples with complementary
                    // raised-cosine edges, so the stitched envelope is continuous.
                    // The pre-fix inside-only fades left an 8 ms V-notch to zero at
                    // every internal boundary.
                    let (write0, write1) = zone_write_range(z, s0, s1, xfade, N_ZONES);
                    for i in write0..write1.min(tail_len) {
                        let dst = pre_smp + i;
                        if dst >= n_fft {
                            break;
                        }
                        let bin_idx = (((i as f64) / fs) / bin_dt_s).floor() as usize;
                        // The band's absolute amplitude: its decay rate (and so
                        // the RT60) AND its initial energy both survive into the
                        // tail; no per-band normalization.
                        let e_abs = band_amp_env[band][bin_idx.min(n_bins - 1)];
                        let win = zone_fade_gain(z, i, s0, s1, xfade, N_ZONES);
                        zone_l[dst] = base_l[i] * e_abs * win;
                        zone_r[dst] = base_r[i] * e_abs * win;
                    }

                    plan.rfft(&zone_l, &mut scratch, &mut sl_zone);
                    plan.rfft(&zone_r, &mut scratch, &mut sr_zone);
                    let mut scale = vec![0.0_f64; nb];
                    for (k, _f) in freqs.iter().enumerate() {
                        let w = band_weights[k][band];
                        if w <= 0.0 {
                            continue;
                        }
                        scale[k] =
                            LATE_FIELD_ABSOLUTE_GAIN * 0.18 * hp_gain[k] * w * fdn_band_gain[band];
                    }
                    late.bands.push(LateFieldBand {
                        zone: z,
                        band,
                        sh: sh_zone,
                        tail_l: sl_zone.clone(),
                        tail_r: sr_zone.clone(),
                        scale,
                    });
                }
            }

            late.accumulate_zero(magls, head_tracking, &mut out_l, &mut out_r);
            if let Some(p) = probe {
                late.add_to_probe(magls, head_tracking, p);
            }
        }
    }

    // 4. Layer 3 (< f_xover): stitch the reciprocal 3D FDTD modal response.
    //
    // Two independent room models are summed here, so the crossover has to keep
    // them apart: a 4th-order (24 dB/oct) low-pass on the modal layer, with the
    // complementary high-pass on the ISM taps above. Below `f_xover` the
    // specular sum is a crude modal model whose phase is unrelated to the
    // wave-equation solution; the old 12 dB/oct high-pass left it within a few
    // dB of the FDTD at 160-250 Hz, and the two cancelled into deep,
    // speaker-dependent notches that move with the note (the reported "bass
    // falls apart and reassembles").
    if let (Some(fl_raw), Some(fr_raw)) = (fdtd_l_low, fdtd_r_low) {
        let mut td_l = vec![0.0_f64; n_fft];
        let mut td_r = vec![0.0_f64; n_fft];
        let fdtd_dur = ((fl_raw.len() as f64) * fdtd_dt_s).min(tail_dur);
        let max_len = (fdtd_dur * fs).round() as usize;
        let pre_smp = (pre_delay_s * fs).round() as usize;
        // The series' time axis starts at the direct arrival. The stitch skips
        // `DIRECT_SKIP_S` past it so the FDTD's own direct impulse does not
        // double the HRIR's direct sound, so what remains must land at the same
        // offset the ISM taps use (`pre_delay + dist/c - t_dir`). Writing it at
        // `pre_smp` instead placed the whole modal layer 8 ms early.
        const DIRECT_SKIP_S: f64 = 0.008;
        let skip_smp = (DIRECT_SKIP_S * fs).round() as usize;
        let start = if old_stitch {
            pre_smp
        } else {
            pre_smp + skip_smp
        };
        // Resample FDTD time series from dt_s to 1/fs via linear interpolation & strip direct arrival.
        let peak_l = fl_raw
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-12);
        let peak_r = fr_raw
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-12);
        let peak = peak_l.max(peak_r);
        let mut last = 0usize;
        for i in 0..max_len.min(n_fft.saturating_sub(start)) {
            let t = t_dir + DIRECT_SKIP_S + (i as f64) / fs;
            let idx_f = t / fdtd_dt_s;
            let i0 = idx_f.floor() as usize;
            if i0 + 1 >= fl_raw.len() || i0 + 1 >= fr_raw.len() {
                break;
            }
            let frac = idx_f - (i0 as f64);
            let vl = fl_raw[i0] * (1.0 - frac) + fl_raw[i0 + 1] * frac;
            let vr = fr_raw[i0] * (1.0 - frac) + fr_raw[i0 + 1] * frac;
            td_l[start + i] = (vl / peak) * 0.12;
            td_r[start + i] = (vr / peak) * 0.12;
            last = i;
        }
        // Smooth release: the simulated series is still ringing when it runs
        // out, and the caller's final tail taper only covers the last ~20 ms of
        // the IR. A 100 ms raised-cosine release removes the rectangular-window
        // step without touching the modal decay before it.
        let fade = if old_stitch {
            0
        } else {
            ((0.100 * fs).round() as usize).min(last + 1)
        };
        if fade > 1 {
            let first = last + 1 - fade;
            for n in 0..fade {
                let w = 0.5 * (1.0 + (PI * (n as f64) / (fade as f64)).cos());
                td_l[start + first + n] *= w;
                td_r[start + first + n] *= w;
            }
        }
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut fl_spec = vec![Complex::ZERO; nb];
        let mut fr_spec = vec![Complex::ZERO; nb];
        plan.rfft(&td_l, &mut scratch, &mut fl_spec);
        plan.rfft(&td_r, &mut scratch, &mut fr_spec);
        for (k, &f) in freqs.iter().enumerate() {
            // 4th-order low-pass below `f_xover` (modal regime) and DC high-pass above 25 Hz.
            let x_lp = f / f_xover;
            let x2 = x_lp * x_lp;
            let x4 = x2 * x2;
            let lp = 1.0 / (1.0 + x4);
            let x_dc = f / 25.0;
            let dc = (x_dc * x_dc) / (1.0 + x_dc * x_dc);
            let w = if old_stitch {
                // Pre-fix weight: squared first-order low-pass over the same
                // DC blocker (`lp * lp * dc` before the 4th-order rewrite).
                let l = 1.0 / (1.0 + x_lp * x_lp);
                l * l * dc
            } else {
                lp * dc
            };
            out_l[k] = out_l[k].add(fl_spec[k].scale(w));
            out_r[k] = out_r[k].add(fr_spec[k].scale(w));
        }
    }

    (out_l, out_r)
}

// ---------------------------------------------------------------------------
// World-Space NUPOLA late-bus filter construction (live-pose design note §4).
//
// The room late field that IR synthesis decodes per `(ch, zone, band)` is
// algebraically a world-space convolution. Folding the SH decode into the filter
// spectra leaves `H[ch][e][i][k]` static, so a live pose update rewrites only the
// 2 x 64 decoder rows per bin; see the research notes recorded in the team's
// working notes.
// ---------------------------------------------------------------------------

/// Active speaker feeds in the World-Space NUPOLA late bus: the 7.1.4 bank minus
/// LFE, in the frozen `plus.rs` slot order. LFE is non-directional and the room
/// solver never renders it.
pub const ROOM_LATE_BUS_CHANNELS: usize = 17;
/// Head partitions: 8 x 256 taps (512-point FFT, 257 bins each).
pub const ROOM_LATE_BUS_HEAD_PARTS: usize = 8;
/// Tail partitions: 7 x 2,048 taps (4,096-point FFT, 2,049 bins each).
pub const ROOM_LATE_BUS_TAIL_PARTS: usize = 7;

/// Deterministic per-speaker render seeds for the [`ROOM_LATE_BUS_CHANNELS`]
/// late-bus feeds, in frozen bus order.
///
/// The room solver numbers speakers by their slot in the `plus.rs` slot order,
/// which includes the non-directional LFE at [`crate::plus::LATE_BUS_LFE_SLOT`].
/// Bus feed `ch` takes its speaker's slot directly from
/// [`crate::plus::LATE_BUS_SLOT_ORDER`], so the seeds stay attached to the
/// speakers if that order is ever changed. With the frozen order — ascending
/// slots with LFE removed — feed `ch` takes slot `ch` before the LFE slot and
/// slot `ch + 1` after it. Frozen formula (option-(i) fold contract,
/// 2026-11-30): `0x6736_4D45_0000_0001 + slot * 0x9E37_79B9` (wrapping u64).
///
/// The first feed's seed is `0x6736_4D45_0000_0001`; feed 3 (the first after
/// the skipped LFE slot) is `0x6736_4D45_0000_0001 + 4 * 0x9E37_79B9`.
///
/// `ABRAS_SABOTAGE_LATE_BUS_SEEDS=1` (env-gated, test-only) drops the slot
/// mapping and numbers the feeds `0..N` so the contract test proves the
/// formula is the frozen one.
pub fn late_bus_seeds() -> [u64; ROOM_LATE_BUS_CHANNELS] {
    let mut seeds = [0_u64; ROOM_LATE_BUS_CHANNELS];
    let sabotage = late_bus_seed_sabotage();
    for (ch, seed) in seeds.iter_mut().enumerate() {
        let slot = if sabotage {
            ch
        } else {
            crate::plus::LATE_BUS_SLOT_ORDER[ch]
        };
        *seed = late_bus_seed(slot as u64);
    }
    seeds
}

/// One speaker's late-bus render seed, in frozen bus order (wave 13).
#[inline]
pub(crate) fn late_bus_seed(slot: u64) -> u64 {
    const BASE: u64 = 0x6736_4D45_0000_0001;
    const STRIDE: u64 = 0x9E37_79B9;
    BASE.wrapping_add(slot * STRIDE)
}

/// `ABRAS_SABOTAGE_LATE_BUS_SEEDS=1`: drop the slot mapping in
/// [`late_bus_seeds`]. Read once per process, and only in test builds — the
/// production path compiles the leg out entirely (same contract as `bem.rs`'s
/// remesh sabotage). Only an explicit `1` or `true` enables it: a gate or
/// profiling matrix that exports every sabotage flag as `0` (or empty) must
/// never move the frozen seeds, because the late-bus filters are bit-exact.
fn late_bus_seed_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_LATE_BUS_SEEDS")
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

/// `ABRAS_SABOTAGE_ROTATION=1`: build the decode grids without the pose
/// rotation. Test-only — the leg is compiled out of production builds — and
/// only an explicit `1`/`true` enables it, so a flag matrix exporting `0`
/// cannot silently un-rotate the production decode path.
fn rotation_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_ROTATION").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Pure predicate shared by this crate's sabotage legs: only the exact strings
/// `1` and `true` enable a leg. `0`, empty, padded or any other value is
/// disabled, so a gate or profiling matrix that exports every sabotage flag as
/// `0` cannot perturb the bit-exact production paths.
pub(crate) fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_FDTD_ZERO_PREV=1`: inject the FDTD impulse with the pre-fix
/// zero companion state (`p_prev = 0`).
///
/// Form C (policy §1.3): `tests/room_bass_contract.rs` links the crate without
/// `cfg(test)`, so the reader exists in unit-test and `test-support` builds and
/// that contract run must pass `--features test-support`. The shipped twin is
/// `false`; read once per process; only an explicit `1`/`true` enables it.
#[cfg(any(test, feature = "test-support"))]
fn fdtd_zero_prev_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_FDTD_ZERO_PREV")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped FDTD always carries its companion state.
#[cfg(not(any(test, feature = "test-support")))]
fn fdtd_zero_prev_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_FDTD_SCALAR_BOUNDARY=1`: collapse
/// [`RoomGeometry::boundary_beta_map`] to the pre-I-3 area-weighted scalar at
/// every boundary voxel, so the per-wall coefficients no longer reach the FDTD
/// update and `per_wall_fdtd_boundary_changes_the_control_room_low_band_decay`
/// goes red. Form C for the same integration-test reason as
/// [`fdtd_zero_prev_sabotage`]; read once per process; only an explicit `1`/`true`
/// enables it.
#[cfg(any(test, feature = "test-support"))]
fn fdtd_scalar_boundary_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_FDTD_SCALAR_BOUNDARY")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped boundary map always uses the per-wall coefficients.
#[cfg(not(any(test, feature = "test-support")))]
fn fdtd_scalar_boundary_sabotage() -> bool {
    false
}

// Unit-test sabotage switches from the a14 acceptance list. Each has the same
// `#[cfg(test)]` body / `#[cfg(not(test))] false` twin as `band_norm_sabotage`:
// the environment is read only in test builds, so a shipped library never
// consults these variables. Only an explicit `1`/`true` enables a leg.

/// `ABRAS_SABOTAGE_PCHIP_LINEAR=1`: restore the pre-PCHIP piecewise-linear
/// interpolation of the ten-band tables (un-normalised `log2(f)` segment);
/// `band_value_interpolation_is_continuous_at_nominal_band_edges` goes red on
/// the 63→125 Hz step.
fn band_value_linear_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_PCHIP_LINEAR").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_FDN_PARAUNITARY=1`: build the FDN feedback matrix from an
/// un-normalised Walsh–Hadamard block (`U^T U = 8 I`), so the matrix is not
/// paraunitary and `paraunitary_fdn_matrix_is_exact_orthogonal_and_lossless_conserves_energy`
/// goes red.
fn fdn_paraunitary_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_FDN_PARAUNITARY")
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

/// `ABRAS_SABOTAGE_VELVET_SEED=1`: seed the velvet-noise PCG64 with `0`
/// instead of the caller's seed, so two different seeds emit the same sequence
/// and `velvet_noise_is_strictly_ternary_sparse_and_deterministic`'s
/// seed-sensitivity assertion goes red.
fn velvet_seed_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_VELVET_SEED").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_BTM_CLAMP=1`: restore the pre-fix BTM edge defects — the
/// `0.08` denominator floor and the `±0.08` output clamp — so
/// `btm_edge_matches_edwedge1st_ir_reference` goes red on both the apex sample
/// and the total edge integral.
fn btm_clamp_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_BTM_CLAMP").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_RLC_FEEDBACK=1`: drive the RLC branch with twice the correct
/// pressure difference (`(pn - pp) / (c k)` instead of the centred
/// `(pn - pp) / (2 c k)`), so a passive branch becomes active and
/// `passive_rlc_boundary_does_not_amplify_the_field_energy` goes red (the
/// spectral-tilt test reds too). The one-resistor equivalence test stays green
/// by construction: with `D = F = 0` its `branch_sum` is identically zero, so
/// the branch state never feeds the pressure update.
fn rlc_feedback_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_RLC_FEEDBACK").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_FDTD_CONSERVATION=1`: drop the `- p_prev` term from the RLC
/// interior stencil, so the discrete field energy is no longer conserved and
/// `rigid_boundary_conserves_the_discrete_field_energy` goes red.
fn fdtd_conservation_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_FDTD_CONSERVATION")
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

/// `ABRAS_SABOTAGE_RAY_AIR=1`: skip the ISO 9613-1 molecular-air weight in the
/// native ray reduction (`air = 1`), so the per-band histogram stops
/// attenuating 16 kHz relative to 31.5 Hz and
/// `per_band_histogram_applies_band_centre_air_absorption` goes red.
fn ray_air_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_RAY_AIR").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_TAIL_AIR=1`: multiply the late-tail high-pass by a second
/// ISO 9613-1 air gain over the documented 60 m cap (the pre-fix
/// double-counting), so `late_tail_shading_has_no_second_air_factor` goes red.
fn tail_air_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_TAIL_AIR").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_ENVELOPE_CLAMP=1`: floor the per-band relative amplitude at
/// the pre-fix `0.15` (−16.48 dB), so an absorbing band flat-lines and
/// `per_band_envelope_keeps_absorbing_band_decay_below_minus_16_5_db` goes red.
fn envelope_clamp_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_ENVELOPE_CLAMP")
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

/// `ABRAS_SABOTAGE_FDTD_UNIFORM_DISPATCH=1`: force every scene through the uniform
/// (scalar-admittance) FDTD kernel of
/// [`FdtdSolver3d::simulate_scene_boundary_cuda`], even when the six walls
/// differ, so `room::tests::mixed_wall_room_keeps_the_per_wall_kernel_bit_exact`
/// goes red on a field difference. Production takes that branch only when all
/// walls share one admittance at the solved band; the switch proves the
/// dispatch guard discriminates.
fn uniform_boundary_dispatch_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_FDTD_UNIFORM_DISPATCH")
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

/// `ABRAS_SABOTAGE_FDTD_OLD_STITCH=1`: restore the pre-fix room seam (12 dB/oct
/// ISM high-pass, modal layer written at `pre_delay`, rectangular truncation,
/// squared first-order FDTD low-pass). Form C for the same integration-test
/// reason as [`fdtd_zero_prev_sabotage`]; read once per process; only an
/// explicit `1`/`true` enables it.
#[cfg(any(test, feature = "test-support"))]
fn fdtd_old_stitch_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_FDTD_OLD_STITCH")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped seam always uses the current stitch.
#[cfg(not(any(test, feature = "test-support")))]
fn fdtd_old_stitch_sabotage() -> bool {
    false
}

/// Partition schedule of the World-Space NUPOLA late bus: 8 x 256 head taps then
/// 7 x 2,048 tail taps = 16,384 taps and 16,399 rfft bins per folded filter
/// (live-pose design note §2).
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LateBusSchedule {
    /// Number of partitions (head first, then tail).
    pub parts: usize,
    /// Total rfft bins over all partitions.
    pub total_bins: usize,
    /// `[p]` first tap of partition `p` in the folded filter.
    pub offsets: Vec<usize>,
    /// `[p]` partition block length in taps.
    pub blocks: Vec<usize>,
    /// `[p]` rfft bin count of partition `p`.
    pub bins: Vec<usize>,
    /// `[p]` first bin inside the ingest-order part axis: `sum_{q<p} bins[q]`.
    pub bin_offsets: Vec<usize>,
    /// `[p]` offset of the channel block inside one `(ear, i)` group:
    /// `sum_{q<p} ROOM_LATE_BUS_CHANNELS * bins[q]`.
    pub term_pbase: Vec<usize>,
}

impl LateBusSchedule {
    /// The 48 kHz Stage 0 schedule: 8 x 256 + 7 x 2,048 taps at the 32,768-point
    /// synthesis grid (live-pose design note §2).
    pub fn room_48k() -> Self {
        let mut offsets = Vec::new();
        let mut blocks = Vec::new();
        let mut bins = Vec::new();
        for p in 0..ROOM_LATE_BUS_HEAD_PARTS {
            offsets.push(p * 256);
            blocks.push(256);
            bins.push(257);
        }
        for p in 0..ROOM_LATE_BUS_TAIL_PARTS {
            offsets.push(2_048 + p * 2_048);
            blocks.push(2_048);
            bins.push(2_049);
        }
        let mut total_bins = 0;
        let mut bin_offsets = Vec::new();
        let mut term_pbase = Vec::new();
        for &n in &bins {
            bin_offsets.push(total_bins);
            term_pbase.push(total_bins * ROOM_LATE_BUS_CHANNELS);
            total_bins += n;
        }
        assert_eq!(total_bins, 16_399, "late-bus partition bin count");
        assert_eq!(
            offsets.last().copied().unwrap_or(0) + blocks.last().copied().unwrap_or(0),
            16_384,
            "late-bus partition tap count"
        );
        Self {
            parts: offsets.len(),
            total_bins,
            offsets,
            blocks,
            bins,
            bin_offsets,
            term_pbase,
        }
    }

    /// Resident filter stride for one `(ear, i)` group:
    /// `ROOM_LATE_BUS_CHANNELS * total_bins`.
    pub fn group_stride(&self) -> usize {
        ROOM_LATE_BUS_CHANNELS * self.total_bins
    }

    /// Total taps covered by the schedule.
    pub fn taps(&self) -> usize {
        self.offsets.last().copied().unwrap_or(0) + self.blocks.last().copied().unwrap_or(0)
    }
}

fn late_bus_sha_hex(bytes: &[u8]) -> String {
    let mut h = crate::pcm::Sha256::new();
    h.update(bytes);
    h.finish_hex()
}

fn late_bus_sha_words(words: impl IntoIterator<Item = u64>) -> String {
    let mut h = crate::pcm::Sha256::new();
    for w in words {
        h.update(&w.to_le_bytes());
    }
    h.finish_hex()
}

/// SHA-256 over the decoder frequency grid and both MagLS row tables, so a
/// decoder change invalidates the cached filter set.
fn late_bus_decoder_sha(decoder: &MagLsDecoder) -> String {
    let mut h = crate::pcm::Sha256::new();
    h.update(&(decoder.freqs.len() as u64).to_le_bytes());
    for &f in &decoder.freqs {
        h.update(&f.to_bits().to_le_bytes());
    }
    for row in decoder.dec_l.iter().chain(decoder.dec_r.iter()) {
        for c in row {
            h.update(&c.re.to_bits().to_le_bytes());
            h.update(&c.im.to_bits().to_le_bytes());
        }
    }
    h.finish_hex()
}

fn late_bus_schedule_sha(schedule: &LateBusSchedule) -> String {
    let mut words = Vec::with_capacity(2 + schedule.parts * 5);
    words.push(schedule.parts as u64);
    words.push(schedule.total_bins as u64);
    for p in 0..schedule.parts {
        words.push(schedule.offsets[p] as u64);
        words.push(schedule.blocks[p] as u64);
        words.push(schedule.bins[p] as u64);
        words.push(schedule.bin_offsets[p] as u64);
        words.push(schedule.term_pbase[p] as u64);
    }
    late_bus_sha_words(words)
}

/// Cache key for a folded late-bus filter set: room JSON, decoder, partition
/// schedule, source layout, render seeds, and the render recipe (atmosphere,
/// sample rate, pre-delay, tail length, quality). Every component is a SHA-256
/// digest and [`Self::fingerprint`] is a deterministic function of them.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoomLateBusCacheKey {
    /// SHA-256 of the serialized [`RoomGeometry`] (the `--room-json` document).
    pub room_json_sha: String,
    /// SHA-256 of the MagLS decoder grid and rows.
    pub decoder_sha: String,
    /// SHA-256 of the partition schedule.
    pub schedule_sha: String,
    /// SHA-256 of the source positions.
    pub sources_sha: String,
    /// SHA-256 of the render seeds.
    pub seeds_sha: String,
    /// SHA-256 of the render recipe.
    pub recipe_sha: String,
}

impl RoomLateBusCacheKey {
    /// Deterministic 64-bit fingerprint over the key components.
    pub fn fingerprint(&self) -> u64 {
        let mut h = crate::pcm::Sha256::new();
        for s in [
            &self.room_json_sha,
            &self.decoder_sha,
            &self.schedule_sha,
            &self.sources_sha,
            &self.seeds_sha,
            &self.recipe_sha,
        ] {
            h.update(s.as_bytes());
        }
        let hex = h.finish_hex();
        u64::from_str_radix(&hex[..16], 16).expect("SHA-256 hex prefix")
    }
}

#[allow(clippy::too_many_arguments)]
fn late_bus_cache_key(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    decoder: &MagLsDecoder,
    fs: f64,
    pre_delay_s: f64,
    quality: RoomQuality,
    tail_duration_s: f64,
    use_fdn_velvet: bool,
    sources_m: &[[f64; 3]],
    seeds: &[u64],
    schedule: &LateBusSchedule,
) -> RoomLateBusCacheKey {
    let room_json_sha = late_bus_sha_hex(
        &serde_json::to_vec(geom).expect("RoomGeometry serializes for the cache key"),
    );
    let decoder_sha = late_bus_decoder_sha(decoder);
    let schedule_sha = late_bus_schedule_sha(schedule);
    let mut src = Vec::with_capacity(1 + 3 * sources_m.len());
    src.push(sources_m.len() as u64);
    for p in sources_m {
        src.push(p[0].to_bits());
        src.push(p[1].to_bits());
        src.push(p[2].to_bits());
    }
    let sources_sha = late_bus_sha_words(src);
    let mut sd = Vec::with_capacity(1 + seeds.len());
    sd.push(seeds.len() as u64);
    sd.extend(seeds.iter().copied());
    let seeds_sha = late_bus_sha_words(sd);
    let mut recipe = crate::pcm::Sha256::new();
    for w in [
        fs.to_bits(),
        pre_delay_s.to_bits(),
        tail_duration_s.to_bits(),
        u64::from(use_fdn_velvet),
        match quality {
            RoomQuality::Preview => 0,
            RoomQuality::Production => 1,
        },
    ] {
        recipe.update(&w.to_le_bytes());
    }
    recipe.update(&serde_json::to_vec(atm).expect("AtmosphereCfg serializes for the cache key"));
    let recipe_sha = recipe.finish_hex();
    RoomLateBusCacheKey {
        room_json_sha,
        decoder_sha,
        schedule_sha,
        sources_sha,
        seeds_sha,
        recipe_sha,
    }
}

/// Folded World-Space NUPOLA late-bus filters for one
/// (room, decoder, schedule) construction. [`Self::ingest`] is the design-note
/// §4 order `[ear][ch][hoa][part][bin]` consumed by phase-b's
/// `LateHoaBusFilters::from_ear_ch_hoa_part`.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct RoomLateBusFilters {
    ingest: Vec<Complex>,
    schedule: LateBusSchedule,
    key: RoomLateBusCacheKey,
    renders: usize,
}

impl RoomLateBusFilters {
    /// Ingest-order spectra `[ear][ch][hoa][part][bin]`:
    /// `2 * HOA_CH * ROOM_LATE_BUS_CHANNELS * schedule.total_bins` complex values.
    pub fn ingest(&self) -> &[Complex] {
        &self.ingest
    }

    /// Partition schedule the filters were built for.
    pub fn schedule(&self) -> &LateBusSchedule {
        &self.schedule
    }

    /// Cache key of the construction.
    pub fn cache_key(&self) -> &RoomLateBusCacheKey {
        &self.key
    }

    /// Deterministic fingerprint of [`Self::cache_key`].
    pub fn fingerprint(&self) -> u64 {
        self.key.fingerprint()
    }

    /// Number of source renders folded into this set.
    pub fn renders(&self) -> usize {
        self.renders
    }

    /// Size of the ingest payload in bytes: the construction cache's budget unit.
    pub fn ingest_bytes(&self) -> usize {
        self.ingest.len() * std::mem::size_of::<Complex>()
    }
}

/// Result of folding one source: ZERO-pose equivalence against the bake plus the
/// emitted filter peak. A degenerate/zeroed set reports `peak_ingest == 0`.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RoomLateBusFoldCheck {
    /// Relative L2 of the folded ZERO output against the bake's late-only
    /// spectrum, per ear. Summation order differs, so this is not expected to be
    /// zero; the Stage 0 gate is `<= 1e-12`.
    pub rel_l2: [f64; 2],
    /// Max |partition-rfft round trip - truncated folded IR| over the first
    /// filter, relative to the folded IR peak.
    pub partition_roundtrip: f64,
    /// Largest |H| at the synthesis grid, for a sanity floor in the relative error.
    pub peak_h: f64,
    /// Largest |ingest| over this feed's emitted blocks (`0` when zeroed).
    pub peak_ingest: f64,
}

/// Fold one source's `(z,b)` records into the ingest order
/// `[ear][ch][hoa][part][bin]` at fixed `ch`, and check the algebraic identity
/// against the bake at ZERO. `dec_l/dec_r` are the unrotated MagLS rows (ZERO
/// pose), so `sum_i H_e,i(k) * D_e,i(k)` is the bus's ZERO output. Phase-b's
/// `LateHoaBusFilters::from_ear_ch_hoa_part` consumes this order and reorders once
/// to the resident `H[gbase + pbase(p) + ch*nbins_p + k]`.
///
/// `ABRAS_SABOTAGE_LATE_BUS_FOLD=1`: zero the emitted blocks for `ch`.
/// Test-only — the leg is compiled out of production builds — and only an
/// explicit `1`/`true` enables it (see [`sabotage_flag_enabled`]).
fn late_bus_fold_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_LATE_BUS_FOLD")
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

/// `ABRAS_SABOTAGE_LATE_BUS_FOLD=1` zeroes the emitted blocks for `ch` so the
/// degenerate-filter checks can be shown to discriminate; the unset path is the
/// contract. Test-only: production builds compile the leg out.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn room_late_bus_fold_source(
    probe: &HybridRoomLateFieldProbe,
    decoder: &MagLsDecoder,
    nb: usize,
    sched: &LateBusSchedule,
    synth_plan: &FftPlan,
    plan512: &FftPlan,
    plan4096: &FftPlan,
    ingest: &mut [Complex],
    ch: usize,
) -> RoomLateBusFoldCheck {
    let n_fft = 2 * (nb - 1);
    let group = sched.group_stride();
    assert_eq!(ingest.len(), 2 * HOA_CH * group);
    assert!(ch < ROOM_LATE_BUS_CHANNELS, "late-bus feed index {ch}");
    let mut rel_l2 = [0.0_f64; 2];
    let mut partition_roundtrip = 0.0_f64;
    let mut peak_h = 0.0_f64;
    let mut h_spec = vec![Complex::ZERO; nb];
    let mut scratch = vec![Complex::ZERO; n_fft];
    let mut time = vec![0.0_f64; n_fft];
    let mut input512 = vec![0.0_f64; 512];
    let mut scratch512 = vec![Complex::ZERO; 512];
    let mut part512 = vec![Complex::ZERO; 257];
    let mut back512 = vec![0.0_f64; 512];
    let mut input4096 = vec![0.0_f64; 4096];
    let mut scratch4096 = vec![Complex::ZERO; 4096];
    let mut part4096 = vec![Complex::ZERO; 2049];
    let mut back4096 = vec![0.0_f64; 4096];
    for (e, rel) in rel_l2.iter_mut().enumerate() {
        let dec = if e == 0 {
            &decoder.dec_l
        } else {
            &decoder.dec_r
        };
        let late = if e == 0 { &probe.late_l } else { &probe.late_r };
        let mut out = vec![Complex::ZERO; nb];
        for i in 0..HOA_CH {
            h_spec.fill(Complex::ZERO);
            for band in &probe.bands {
                let sh = band.sh[i];
                if sh == 0.0 {
                    continue;
                }
                let tail = if e == 0 { &band.tail_l } else { &band.tail_r };
                for k in 0..nb {
                    let scale = band.scale[k];
                    if scale != 0.0 {
                        h_spec[k] = h_spec[k].add(tail[k].scale(sh * scale));
                        peak_h = peak_h.max(h_spec[k].re.abs()).max(h_spec[k].im.abs());
                    }
                }
            }
            for k in 0..nb {
                out[k] = out[k].add(h_spec[k].mul(dec[k][i]));
            }
            synth_plan.irfft(&h_spec, &mut scratch, &mut time);
            let time_peak = time.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
            let ebase = (e * ROOM_LATE_BUS_CHANNELS + ch) * HOA_CH * sched.total_bins
                + i * sched.total_bins;
            for p in 0..sched.parts {
                let block = sched.blocks[p];
                let bins = sched.bins[p];
                let dst = ebase + sched.bin_offsets[p];
                if block == 256 {
                    input512.fill(0.0);
                    input512[..block]
                        .copy_from_slice(&time[sched.offsets[p]..sched.offsets[p] + block]);
                    scratch512.fill(Complex::ZERO);
                    plan512.rfft(&input512, &mut scratch512, &mut part512);
                    ingest[dst..dst + bins].copy_from_slice(&part512);
                    if e == 0 && i == 0 {
                        plan512.irfft(&part512, &mut scratch512, &mut back512);
                        for (t, &x) in back512[..block].iter().enumerate() {
                            let want = time[sched.offsets[p] + t];
                            let rel = (x - want).abs() / time_peak.max(1e-300);
                            partition_roundtrip = partition_roundtrip.max(rel);
                        }
                    }
                } else {
                    input4096.fill(0.0);
                    input4096[..block]
                        .copy_from_slice(&time[sched.offsets[p]..sched.offsets[p] + block]);
                    scratch4096.fill(Complex::ZERO);
                    plan4096.rfft(&input4096, &mut scratch4096, &mut part4096);
                    ingest[dst..dst + bins].copy_from_slice(&part4096);
                    if e == 0 && i == 0 {
                        plan4096.irfft(&part4096, &mut scratch4096, &mut back4096);
                        for (t, &x) in back4096[..block].iter().enumerate() {
                            let want = time[sched.offsets[p] + t];
                            let rel = (x - want).abs() / time_peak.max(1e-300);
                            partition_roundtrip = partition_roundtrip.max(rel);
                        }
                    }
                }
            }
        }
        let (mut num, mut den) = (0.0_f64, 0.0_f64);
        for k in 0..nb {
            let d = out[k].add(late[k].scale(-1.0));
            num += d.norm_sq();
            den += late[k].norm_sq();
        }
        *rel = (num / den.max(1e-300)).sqrt();
    }
    let sabotage = late_bus_fold_sabotage();
    if sabotage {
        eprintln!("ABRAS_SABOTAGE_LATE_BUS_FOLD set: zeroing emitted filters for ch {ch}");
    }
    let mut peak_ingest = 0.0_f64;
    for e in 0..2 {
        for i in 0..HOA_CH {
            let base = (e * ROOM_LATE_BUS_CHANNELS + ch) * HOA_CH * sched.total_bins
                + i * sched.total_bins;
            for p in 0..sched.parts {
                let bins = sched.bins[p];
                let dst = base + sched.bin_offsets[p];
                if sabotage {
                    ingest[dst..dst + bins].fill(Complex::ZERO);
                } else {
                    for c in &ingest[dst..dst + bins] {
                        peak_ingest = peak_ingest.max(c.re.abs()).max(c.im.abs());
                    }
                }
            }
        }
    }
    RoomLateBusFoldCheck {
        rel_l2,
        partition_roundtrip,
        peak_h,
        peak_ingest,
    }
}

/// E17 early-reflection fold: the ISM early layer of every late-bus feed,
/// expressed as world-space order-7 HOA partition spectra in the exact
/// `[ear][ch][hoa][part][bin]` ingest order the late fold uses.
///
/// The bake decodes each ISM tap at its direction
/// (`MagLsDecoder::decode_direction`). This fold sums the taps' SH vectors
/// weighted by their baked gain/phase spectra and leaves the decode to the
/// bus decoder, which is the same linear map reordered:
/// `sum_t D * y(d_t) * g_t = D * sum_t y(d_t) * g_t`. It is therefore exact up
/// to floating-point association, and the builder asserts the ZERO-pose
/// equivalence against the per-tap decode before returning.
///
/// The BTM desk-diffraction layer is not folded: it is an ear-position
/// time-domain render and stays with the direct bank.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct EarlyReflectionBusFilters {
    /// Ingest-order spectra `[ear][ch][hoa][part][bin]`, the same layout as
    /// [`RoomLateBusFilters::ingest`], ready to be summed with the late fold.
    ingest: Vec<Complex>,
    /// Partition schedule the ingest was built on; a consumer must match its
    /// `[part][bin]` axis exactly.
    schedule: LateBusSchedule,
    /// ZERO-pose relative L2 of the folded decode against the per-tap decode.
    rel_l2: [f64; 2],
    /// Largest emitted coefficient magnitude.
    peak: f64,
    /// Number of ISM taps folded across all feeds.
    taps: usize,
}

impl EarlyReflectionBusFilters {
    /// Ingest-order spectra, same layout as [`RoomLateBusFilters::ingest`].
    pub fn ingest(&self) -> &[Complex] {
        &self.ingest
    }

    /// Partition schedule the ingest was built on.
    pub fn schedule(&self) -> &LateBusSchedule {
        &self.schedule
    }

    /// ZERO-pose relative L2 per ear; the gate is `<= 1e-12`.
    pub fn rel_l2(&self) -> [f64; 2] {
        self.rel_l2
    }

    /// Largest emitted coefficient magnitude.
    pub fn peak(&self) -> f64 {
        self.peak
    }

    /// ISM taps folded across all feeds.
    pub fn taps(&self) -> usize {
        self.taps
    }

    /// Size of the ingest payload in bytes.
    pub fn ingest_bytes(&self) -> usize {
        self.ingest.len() * std::mem::size_of::<Complex>()
    }
}

/// `ABRAS_SABOTAGE_EARLY_FOLD=1`: sign-flip folded SH channel 1 at every tap, so
/// the ZERO-pose equivalence against the per-tap decode exceeds `1e-12` and the
/// constructor rejects the fold.
///
/// Test-only — production builds compile the leg out — and only an explicit
/// `1`/`true` enables it (see [`sabotage_flag_enabled`]).
fn early_fold_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_EARLY_FOLD").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Fold the ISM early reflections of every late-bus feed into ingest-order
/// spectra ([`EarlyReflectionBusFilters`]).
///
/// `fdtd_dt_s` is the FDTD step of the bake whose early layer must be matched;
/// `None` means the bake had no FDTD low band and the complementary high-pass
/// is inactive, exactly as in the production synthesis.
///
/// The feed geometry and order are the late bus's: `sources_m` is
/// [`crate::plus::late_bus_speaker_positions`] in `LATE_BUS_SLOT_ORDER`, and
/// `tail_duration_s` is the bank's [`crate::plus::late_tail_duration_s`].
///
/// Stage 2 API: not a stable interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn early_reflection_bus_filters(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    decoder: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    tail_duration_s: f64,
    fdtd_dt_s: Option<f64>,
    sources_m: &[[f64; 3]],
    schedule: &LateBusSchedule,
) -> Result<EarlyReflectionBusFilters, String> {
    if sources_m.len() != ROOM_LATE_BUS_CHANNELS {
        return Err(format!(
            "early fold needs {ROOM_LATE_BUS_CHANNELS} feeds, got {}",
            sources_m.len()
        ));
    }
    let nb = freqs.len();
    let n_fft = 2 * (nb - 1);
    if n_fft < schedule.taps() {
        return Err(format!(
            "early fold needs a synthesis grid >= {} taps, got {n_fft}",
            schedule.taps()
        ));
    }
    // The partition FFTs below are the fixed 512/4,096-point production plans
    // keyed on the production block sizes. A custom schedule with any other
    // block would silently ingest bins at the wrong spacing, so refuse it.
    for (p, &block) in schedule.blocks.iter().enumerate() {
        if block != 256 && block != 2_048 {
            return Err(format!(
                "early fold is built for the production 256/2,048-tap partition blocks, \
                 got {block} at partition {p}"
            ));
        }
    }
    let c = atm.speed_of_sound_m_s();
    let min_tail_dur_s = 0.144_f64;
    let grid_tail_s = ((n_fft as f64) / fs - pre_delay_s - 0.02).max(0.0);
    let tail_dur = tail_duration_s.clamp(min_tail_dur_s.min(grid_tail_s), grid_tail_s);
    let f_xover = match fdtd_dt_s {
        Some(dt) if dt > 1e-6 => (0.55 / (6.0 * dt)).clamp(150.0, 680.0),
        _ => 500.0,
    };
    let old_stitch = fdtd_old_stitch_sabotage();
    let sabotage = early_fold_sabotage();
    let synth_plan = FftPlan::new(n_fft);
    let plan512 = FftPlan::new(512);
    let plan4096 = FftPlan::new(4_096);
    let mut ingest = vec![Complex::ZERO; 2 * HOA_CH * schedule.group_stride()];
    let mut rel_l2 = [0.0_f64; 2];
    let mut peak = 0.0_f64;
    let mut total_taps = 0usize;
    let mut scratch = vec![Complex::ZERO; n_fft];
    let mut time = vec![0.0_f64; n_fft];
    let mut chan = vec![Complex::ZERO; nb];
    let mut input512 = vec![0.0_f64; 512];
    let mut scratch512 = vec![Complex::ZERO; 512];
    let mut part512 = vec![Complex::ZERO; 257];
    let mut input4096 = vec![0.0_f64; 4_096];
    let mut scratch4096 = vec![Complex::ZERO; 4_096];
    let mut part4096 = vec![Complex::ZERO; 2_049];

    for (ch, &src_m) in sources_m.iter().enumerate() {
        let d_dir = ((src_m[0] - geom.listener_m[0]).powi(2)
            + (src_m[1] - geom.listener_m[1]).powi(2)
            + (src_m[2] - geom.listener_m[2]).powi(2))
        .sqrt()
        .max(0.1);
        let taps = image_sources_3d(geom, src_m, c, 3);
        // Bin-major HOA record so the per-bin gain/phase work runs once per tap.
        let mut h_spec = vec![[Complex::ZERO; HOA_CH]; nb];
        let mut ref_l = vec![Complex::ZERO; nb];
        let mut ref_r = vec![Complex::ZERO; nb];
        for tap in &taps {
            if tap.delay_s > tail_dur {
                continue;
            }
            total_taps += 1;
            let geom_atten = (d_dir / tap.dist_m.max(0.2)).min(0.85);
            let (hl_dir, hr_dir) = decoder.decode_direction(tap.az_deg, tap.el_deg);
            #[allow(unused_mut)]
            let mut sh = eval_sh_order7(tap.az_deg.to_radians(), tap.el_deg.to_radians());
            if sabotage {
                // The per-tap reference above stays clean, so the equivalence
                // check at the end of the fold must reject this perturbation.
                sh[1] = -sh[1];
            }
            let delay_total = pre_delay_s + tap.delay_s;
            for (k, &f) in freqs.iter().enumerate() {
                let hp = if fdtd_dt_s.is_some() {
                    let x2 = (f / f_xover) * (f / f_xover);
                    if old_stitch {
                        x2 / (1.0 + x2)
                    } else {
                        let x4 = x2 * x2;
                        x4 / (1.0 + x4)
                    }
                } else {
                    1.0
                };
                let mut wall_g = 1.0_f64;
                for (w_idx, &hits) in tap.wall_hits.iter().enumerate() {
                    if hits > 0 {
                        wall_g *= geom.walls[w_idx].refl_amp(f).powi(hits as i32);
                    }
                }
                let air_g = atm.air_gain_linear(f, tap.dist_m);
                let gain = geom_atten * wall_g * air_g * hp;
                let ph = Complex::from_polar(gain, -2.0 * PI * f * delay_total);
                ref_l[k] = ref_l[k].add(hl_dir[k].mul(ph));
                ref_r[k] = ref_r[k].add(hr_dir[k].mul(ph));
                for (i, &s) in sh.iter().enumerate() {
                    if s != 0.0 {
                        h_spec[k][i] = h_spec[k][i].add(ph.scale(s));
                    }
                }
            }
        }
        for (e, (dec, reference)) in [(&decoder.dec_l, &ref_l), (&decoder.dec_r, &ref_r)]
            .into_iter()
            .enumerate()
        {
            let mut out = vec![Complex::ZERO; nb];
            for k in 0..nb {
                let mut acc = Complex::ZERO;
                for i in 0..HOA_CH {
                    acc = acc.add(h_spec[k][i].mul(dec[k][i]));
                }
                out[k] = acc;
            }
            let (mut num, mut den) = (0.0_f64, 0.0_f64);
            for k in 0..nb {
                let d = out[k].add(reference[k].scale(-1.0));
                num += d.norm_sq();
                den += reference[k].norm_sq();
            }
            rel_l2[e] = (num / den.max(1e-300)).sqrt();
        }
        // Partition one ear-independent HOA IR per coefficient; the same block
        // spectra serve both ears, whose decoders differ.
        let hoa_row = h_spec.first().expect("HOA fold rows");
        for (i, _) in hoa_row.iter().enumerate() {
            for (k, slot) in chan.iter_mut().enumerate() {
                *slot = h_spec[k][i];
            }
            synth_plan.irfft(&chan, &mut scratch, &mut time);
            for e in 0..2 {
                let base = (e * ROOM_LATE_BUS_CHANNELS + ch) * HOA_CH * schedule.total_bins
                    + i * schedule.total_bins;
                for p in 0..schedule.parts {
                    let block = schedule.blocks[p];
                    let bins = schedule.bins[p];
                    let dst = base + schedule.bin_offsets[p];
                    if block == 256 {
                        input512.fill(0.0);
                        input512[..block].copy_from_slice(
                            &time[schedule.offsets[p]..schedule.offsets[p] + block],
                        );
                        scratch512.fill(Complex::ZERO);
                        plan512.rfft(&input512, &mut scratch512, &mut part512);
                        ingest[dst..dst + bins].copy_from_slice(&part512);
                    } else {
                        input4096.fill(0.0);
                        input4096[..block].copy_from_slice(
                            &time[schedule.offsets[p]..schedule.offsets[p] + block],
                        );
                        scratch4096.fill(Complex::ZERO);
                        plan4096.rfft(&input4096, &mut scratch4096, &mut part4096);
                        ingest[dst..dst + bins].copy_from_slice(&part4096);
                    }
                    for c in &ingest[dst..dst + bins] {
                        peak = peak.max(c.re.abs()).max(c.im.abs());
                    }
                }
            }
        }
    }
    if rel_l2[0] > 1e-12 || rel_l2[1] > 1e-12 {
        return Err(format!(
            "early-reflection fold diverged from the per-tap bake: rel L2 {:?}",
            rel_l2
        ));
    }
    if peak <= 0.0 {
        return Err("early-reflection fold emitted a degenerate filter set".into());
    }
    Ok(EarlyReflectionBusFilters {
        ingest,
        schedule: schedule.clone(),
        rel_l2,
        peak,
        taps: total_taps,
    })
}

/// Test fixture: an early-fold ingest with one real impulse per
/// `(ear, channel, hoa)` group and partition, in the exact room-fold order.
///
/// Used by the E17 engine wiring tests (in this crate and in the daemon lane)
/// so the load-bearing/rotation contract can run on a compact grid without the
/// production ISM fold. Not a signal-processing entry point.
#[doc(hidden)]
pub fn synthetic_early_reflection_bus_filters(
    schedule: &LateBusSchedule,
    gains: &[f64],
) -> EarlyReflectionBusFilters {
    let hoa = HOA_CH;
    let channels = ROOM_LATE_BUS_CHANNELS;
    let ears = 2usize;
    assert_eq!(gains.len(), ears * channels * hoa, "one gain per group");
    let mut ingest = vec![Complex::ZERO; ears * channels * hoa * schedule.total_bins];
    // Per-partition FFT at `2 * block`: unlike the production fold (which only
    // accepts the 256/2,048-tap production blocks), the fixture must serve any
    // legal compact schedule the daemon tests build.
    for e in 0..ears {
        for ch in 0..channels {
            for i in 0..hoa {
                let gain = gains[(e * channels + ch) * hoa + i];
                let base = ((e * channels + ch) * hoa + i) * schedule.total_bins;
                for p in 0..schedule.parts {
                    let block = schedule.blocks[p];
                    let bins = schedule.bins[p];
                    let dst = base + schedule.bin_offsets[p];
                    let att = (i * 7 + ch * 3 + e * 11 + p * 5) % block;
                    let plan = FftPlan::new(2 * block);
                    let mut input = vec![0.0_f64; 2 * block];
                    let mut scratch = vec![Complex::ZERO; 2 * block];
                    let mut part = vec![Complex::ZERO; bins];
                    input[att] = gain;
                    plan.rfft(&input, &mut scratch, &mut part);
                    ingest[dst..dst + bins].copy_from_slice(&part);
                }
            }
        }
    }
    let peak = gains.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
    EarlyReflectionBusFilters {
        ingest,
        schedule: schedule.clone(),
        rel_l2: [0.0; 2],
        peak,
        taps: gains.iter().filter(|g| **g != 0.0).count(),
    }
}

/// Whether a [`room_late_bus_filters`] call reused a cached filter set.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomLateBusCacheStatus {
    /// The cache held an entry with the identical key.
    Hit,
    /// The filters were built by this call.
    Miss,
}

/// Strong filter storage the construction cache may retain between calls.
///
/// Zero by design: the fold is a startup construction (17 full room renders,
/// seconds not milliseconds) and the 544.5 MiB ingest must be freed the moment
/// the consumer drops its `Arc`, so the reordered copy in `run.rs` never races
/// a third resident set.
const ROOM_LATE_BUS_CACHE_BUDGET_BYTES: usize = 0;

/// One cached construction: the exact key (six SHA-256 hex components, 384 B)
/// and a weak handle to the folded set. The cache never owns the ingest
/// payload; [`ROOM_LATE_BUS_CACHE_BUDGET_BYTES`] is the strong-byte budget.
struct RoomLateBusCacheEntry {
    key: RoomLateBusCacheKey,
    filters: std::sync::Weak<RoomLateBusFilters>,
    /// `ABRAS_SABOTAGE_LATE_BUS_CACHE_RETAIN=1` only: the wave-12
    /// process-lifetime strong handle, kept so the release test can red.
    retained: Option<std::sync::Arc<RoomLateBusFilters>>,
}

impl RoomLateBusCacheEntry {
    /// Strong filter bytes this entry keeps alive.
    fn retained_bytes(&self) -> usize {
        self.retained.as_ref().map_or(0, |f| f.ingest_bytes())
    }
}

fn room_late_bus_cache() -> &'static std::sync::Mutex<Option<RoomLateBusCacheEntry>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<RoomLateBusCacheEntry>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(None))
}

fn room_late_bus_cache_guard() -> std::sync::MutexGuard<'static, Option<RoomLateBusCacheEntry>> {
    room_late_bus_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
fn room_late_bus_cache_reset() {
    *room_late_bus_cache_guard() = None;
}

#[cfg(test)]
fn room_late_bus_cache_retained_bytes() -> usize {
    room_late_bus_cache_guard()
        .as_ref()
        .map_or(0, RoomLateBusCacheEntry::retained_bytes)
}

/// `ABRAS_SABOTAGE_LATE_BUS_CACHE_RETAIN=1` restores the wave-12 strong handle:
/// the cache keeps the folded set alive for the process lifetime, so
/// `late_bus_cache_releases_filters_once_the_consumer_drops_them` reds.
///
/// Form C (policy §1.3) like the FDTD hooks: the reader exists in unit-test and
/// `test-support` builds, so a contract run that arms it must pass
/// `--features test-support`; the shipped twin is `false`.
/// Read once per process; only an explicit `1`/`true` enables it.
#[cfg(any(test, feature = "test-support"))]
fn late_bus_cache_retain_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_LATE_BUS_CACHE_RETAIN")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped cache never holds the folded set.
#[cfg(not(any(test, feature = "test-support")))]
fn late_bus_cache_retain_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_VELVET_FLAG=1`: hardcode the late-bus carrier to the
/// velvet-only leg inside [`room_late_bus_filters_with_velvet`], restoring the
/// pre-R3-2 wiring where the flag never reached the synthesis call. The
/// true-flag fold identity test then compares a false-rendered filter set
/// against a true-rendered bake and goes red.
fn velvet_flag_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_VELVET_FLAG").ok().as_deref())
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn room_late_bus_cache_lookup(
    key: &RoomLateBusCacheKey,
) -> Option<std::sync::Arc<RoomLateBusFilters>> {
    let guard = room_late_bus_cache_guard();
    let hit = match guard.as_ref() {
        Some(entry) if entry.key == *key => entry.filters.upgrade(),
        _ => None,
    };
    drop(guard);
    hit
}

// The budget is zero today, but the assertion inside is written as `<=` so it
// stays correct if the budget is ever raised; clippy cannot see that intent.
#[allow(clippy::absurd_extreme_comparisons)]
fn room_late_bus_cache_store(
    key: RoomLateBusCacheKey,
    filters: &std::sync::Arc<RoomLateBusFilters>,
) {
    let entry = RoomLateBusCacheEntry {
        key,
        filters: std::sync::Arc::downgrade(filters),
        retained: if late_bus_cache_retain_sabotage() {
            Some(std::sync::Arc::clone(filters))
        } else {
            None
        },
    };
    debug_assert!(
        late_bus_cache_retain_sabotage()
            || entry.retained_bytes() <= ROOM_LATE_BUS_CACHE_BUDGET_BYTES,
        "the cache retained {} B of folded filters (budget {} B)",
        entry.retained_bytes(),
        ROOM_LATE_BUS_CACHE_BUDGET_BYTES
    );
    *room_late_bus_cache_guard() = Some(entry);
}

fn room_late_bus_build_filters(
    key: RoomLateBusCacheKey,
    probes: &[HybridRoomLateFieldProbe],
    decoder: &MagLsDecoder,
    schedule: &LateBusSchedule,
) -> RoomLateBusFilters {
    let nb = decoder.freqs.len();
    assert!(nb >= 2, "late-bus fold needs a synthesis grid");
    let n_fft = 2 * (nb - 1);
    assert!(
        n_fft >= schedule.taps(),
        "late-bus fold needs a synthesis grid >= {} taps, got {n_fft}",
        schedule.taps()
    );
    assert_eq!(probes.len(), ROOM_LATE_BUS_CHANNELS, "late-bus feed count");
    let synth_plan = FftPlan::new(n_fft);
    let plan512 = FftPlan::new(512);
    let plan4096 = FftPlan::new(4_096);
    let mut ingest = vec![Complex::ZERO; 2 * HOA_CH * schedule.group_stride()];
    for (ch, probe) in probes.iter().enumerate() {
        assert_eq!(probe.late_l.len(), nb, "late-bus probe ch {ch} bin count");
        assert_eq!(probe.late_r.len(), nb, "late-bus probe ch {ch} bin count");
        let check = room_late_bus_fold_source(
            probe,
            decoder,
            nb,
            schedule,
            &synth_plan,
            &plan512,
            &plan4096,
            &mut ingest,
            ch,
        );
        assert!(
            check.rel_l2[0] <= 1e-12 && check.rel_l2[1] <= 1e-12,
            "late-bus fold ch {ch} diverged from the bake: {:?}",
            check.rel_l2
        );
        assert!(
            check.partition_roundtrip <= 1e-12,
            "late-bus partition round trip ch {ch}: {:.3e}",
            check.partition_roundtrip
        );
        assert!(
            check.peak_ingest > 0.0,
            "late-bus fold ch {ch} emitted a degenerate filter set"
        );
    }
    RoomLateBusFilters {
        ingest,
        schedule: schedule.clone(),
        key,
        renders: probes.len(),
    }
}

fn room_late_bus_filters_cached(
    key: RoomLateBusCacheKey,
    probes: &[HybridRoomLateFieldProbe],
    decoder: &MagLsDecoder,
    schedule: &LateBusSchedule,
) -> (std::sync::Arc<RoomLateBusFilters>, RoomLateBusCacheStatus) {
    if let Some(hit) = room_late_bus_cache_lookup(&key) {
        return (hit, RoomLateBusCacheStatus::Hit);
    }
    let filters = std::sync::Arc::new(room_late_bus_build_filters(
        key.clone(),
        probes,
        decoder,
        schedule,
    ));
    room_late_bus_cache_store(key, &filters);
    (filters, RoomLateBusCacheStatus::Miss)
}

/// Build the World-Space NUPOLA late-bus filters from already rendered probes.
///
/// Cached by [`RoomLateBusCacheKey`]; a cache hit does not fold anything. Probes
/// are the deterministic product of the key's inputs, so the cache is keyed on
/// the inputs rather than on the probe contents.
///
/// Stage 2 API: not a stable interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn room_late_bus_filters_from_probes(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    decoder: &MagLsDecoder,
    fs: f64,
    pre_delay_s: f64,
    quality: RoomQuality,
    tail_duration_s: f64,
    use_fdn_velvet: bool,
    sources_m: &[[f64; 3]],
    seeds: &[u64],
    probes: &[HybridRoomLateFieldProbe],
    schedule: &LateBusSchedule,
) -> (std::sync::Arc<RoomLateBusFilters>, RoomLateBusCacheStatus) {
    assert_eq!(sources_m.len(), probes.len(), "late-bus sources/probes");
    assert_eq!(seeds.len(), probes.len(), "late-bus seeds/probes");
    let key = late_bus_cache_key(
        geom,
        atm,
        decoder,
        fs,
        pre_delay_s,
        quality,
        tail_duration_s,
        use_fdn_velvet,
        sources_m,
        seeds,
        schedule,
    );
    room_late_bus_filters_cached(key, probes, decoder, schedule)
}

/// Render one room late-field probe per active feed and fold the World-Space
/// NUPOLA late-bus filters (live-pose design note §4).
///
/// Construction performs [`ROOM_LATE_BUS_CHANNELS`] full room renders at the
/// synthesis grid (32,768 points for the 48 kHz Stage 0 contract); the measured
/// cost is seconds, not milliseconds. The cache short-circuits identical
/// (room, decoder, schedule, sources, seeds, recipe) constructions while a
/// consumer still holds the set; it never retains the ingest on its own
/// ([`ROOM_LATE_BUS_CACHE_BUDGET_BYTES`] is zero).
///
/// Stage 2 API: not a stable interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn room_late_bus_filters(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    decoder: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    quality: RoomQuality,
    tail_duration_s: f64,
    sources_m: &[[f64; 3]],
    seeds: &[u64],
    schedule: &LateBusSchedule,
) -> (std::sync::Arc<RoomLateBusFilters>, RoomLateBusCacheStatus) {
    room_late_bus_filters_with_velvet(
        geom,
        atm,
        decoder,
        freqs,
        fs,
        pre_delay_s,
        quality,
        tail_duration_s,
        false,
        sources_m,
        seeds,
        schedule,
    )
}

/// [`room_late_bus_filters`] with the late-field carrier selected explicitly.
///
/// R3-2: `use_fdn_velvet` used to be hardcoded `false` here, so a consumer that
/// rendered the ScatteringFDN + velvet carrier (the synthesis flag exists and
/// changes `base_l`/`base_r`) could never fold matching filters, and the cache
/// key could not tell the two recipes apart. The flag now reaches the probe
/// call and enters [`late_bus_cache_key`], so the two legs are distinct
/// constructions.
///
/// `ABRAS_SABOTAGE_VELVET_FLAG=1` ignores the caller's value and hardcodes
/// `false` (the pre-R3-2 wiring), which reds the true-flag fold identity test.
///
/// Stage 2 API: not a stable interface.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn room_late_bus_filters_with_velvet(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    decoder: &MagLsDecoder,
    freqs: &[f64],
    fs: f64,
    pre_delay_s: f64,
    quality: RoomQuality,
    tail_duration_s: f64,
    use_fdn_velvet: bool,
    sources_m: &[[f64; 3]],
    seeds: &[u64],
    schedule: &LateBusSchedule,
) -> (std::sync::Arc<RoomLateBusFilters>, RoomLateBusCacheStatus) {
    assert_eq!(
        sources_m.len(),
        ROOM_LATE_BUS_CHANNELS,
        "late-bus feed count"
    );
    assert_eq!(seeds.len(), ROOM_LATE_BUS_CHANNELS, "late-bus seed count");
    assert_eq!(
        decoder.freqs.len(),
        freqs.len(),
        "late-bus decoder/synthesis grid"
    );
    let use_fdn_velvet = use_fdn_velvet && !velvet_flag_sabotage();
    let key = late_bus_cache_key(
        geom,
        atm,
        decoder,
        fs,
        pre_delay_s,
        quality,
        tail_duration_s,
        use_fdn_velvet,
        sources_m,
        seeds,
        schedule,
    );
    if let Some(hit) = room_late_bus_cache_lookup(&key) {
        return (hit, RoomLateBusCacheStatus::Hit);
    }
    let n_fft = 2 * (freqs.len() - 1);
    let plan = FftPlan::new(n_fft);
    let mut probes = Vec::with_capacity(sources_m.len());
    for (&src, &seed) in sources_m.iter().zip(seeds) {
        let (_spectra, probe) =
            synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
                geom,
                atm,
                decoder,
                freqs,
                fs,
                pre_delay_s,
                src,
                None,
                None,
                0.0,
                use_fdn_velvet,
                quality,
                tail_duration_s,
                seed,
                &plan,
                None,
                false,
            );
        probes.push(probe);
    }
    room_late_bus_filters_cached(key, &probes, decoder, schedule)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test-only normalized per-band amplitude view `sqrt(e / max_band)`.
    ///
    /// Production keeps absolute units (R3-2), but the decay-slope and CPU/GPU
    /// parity assertions below were measured against the pre-R3-2 normalized
    /// shape and are scale-invariant. This also stays independent of
    /// `ABRAS_SABOTAGE_BAND_NORM`, so those tests keep their original meaning
    /// in a sabotage run.
    fn band_relative_envelopes(
        hist_bands: &[RoomBandHistogram],
        n_bins: usize,
    ) -> (Vec<Vec<f64>>, [f64; ROOM_BAND_COUNT]) {
        let (energies, maxima) = band_energy_envelopes(hist_bands, n_bins);
        (band_relative_amplitudes(&energies, &maxima), maxima)
    }

    #[test]
    fn paraunitary_fdn_matrix_is_exact_orthogonal_and_lossless_conserves_energy() {
        let u = ScatteringFdn::paraunitary_matrix();
        let mut max_err = 0.0_f64;
        for i in 0..8 {
            for j in 0..8 {
                let mut dot = 0.0_f64;
                for row in &u {
                    dot += row[i] * row[j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((dot - expected).abs());
            }
        }
        assert!(
            max_err < 1e-13,
            "FDN scattering matrix U^T U != I: max_err={max_err:e}"
        );

        // Lossless FDN (RT60 = inf) must conserve exact total delay-line energy!
        let mut fdn = ScatteringFdn::new(48_000, f64::INFINITY, f64::INFINITY);
        let inj = [1.0, -0.5, 0.25, 0.75, -0.4, 0.3, -0.8, 0.2];
        let e_in: f64 = inj.iter().map(|x| x * x).sum();
        let _ = fdn.tick(inj);
        for _ in 0..4_000 {
            let _ = fdn.tick([0.0; 8]);
        }
        let e_stored: f64 = fdn
            .lines
            .iter()
            .flat_map(|line| line.iter())
            .map(|x| x * x)
            .sum();
        assert!(
            (e_stored - e_in).abs() < 1e-11,
            "lossless paraunitary FDN energy drifted: in={e_in}, stored={e_stored}"
        );
    }

    /// A constant scalar envelope across the four late-field zones must stay
    /// constant through the stitch. Production multiplies every zone by the
    /// same `base_l[i] * e_rel`, so the zone windows must sum to one; the
    /// pre-fix windows each faded to zero inside their own disjoint range and
    /// left an 8 ms V-notch at every internal boundary (the existing fold
    /// contracts could not see it: their reference bake runs the same stitch).
    /// `ABRAS_SABOTAGE_ZONE_FADE=1` restores those windows and this test goes
    /// red at the first boundary.
    #[test]
    fn constant_envelope_survives_the_zone_stitch() {
        const N_ZONES: usize = 4;
        let fs = 48_000.0_f64;
        let bin_dt_s = 0.004_f64;
        // 64 bins = 256 ms of late tail, four 16-bin zones.
        let n_bins = 64usize;
        let bins_per_zone = n_bins / N_ZONES;
        let tail_len = ((n_bins as f64) * bin_dt_s * fs).round() as usize;
        let xfade = ((0.004 * fs).round() as usize).max(16);
        let mut stitched = vec![0.0_f64; tail_len];
        for z in 0..N_ZONES {
            let b0 = z * bins_per_zone;
            let b1 = if z + 1 == N_ZONES {
                n_bins
            } else {
                (z + 1) * bins_per_zone
            };
            let s0 = ((b0 as f64) * bin_dt_s * fs).round() as usize;
            let s1 = (((b1 as f64) * bin_dt_s * fs).round() as usize).min(tail_len);
            let (w0, w1) = zone_write_range(z, s0, s1, xfade, N_ZONES);
            for (i, slot) in stitched
                .iter_mut()
                .enumerate()
                .take(w1.min(tail_len))
                .skip(w0)
            {
                *slot += zone_fade_gain(z, i, s0, s1, xfade, N_ZONES);
            }
        }
        let worst_db = stitched.iter().fold(0.0_f64, |worst, &v| {
            let db = 20.0 * v.max(1e-12).log10();
            worst.max(db.abs())
        });
        assert!(
            worst_db <= 0.1,
            "zone stitch deviates by {worst_db:.2} dB (max |dB|, tolerance 0.1)"
        );
    }

    /// R3-2 reproduction: the ray model's own band maxima for the BS.1116
    /// control room and its exact 2x geometric scale (same materials, same
    /// source-listener distance). The diffuse-field model predicts the
    /// reverberant level to drop 6.02 dB (R scales with the surface area);
    /// this probe prints what the 2,048-ray Preview histogram actually does,
    /// so the production normalization can be anchored to the model instead
    /// of guessed.
    #[test]
    fn r3_2_ray_band_levels_between_scaled_rooms() {
        let atm = AtmosphereCfg::default();
        let a = RoomGeometry::from_shoebox_preset(ShoeboxPreset::ControlRoom);
        let mut b = a.clone();
        b.dims_m = [a.dims_m[0] * 2.0, a.dims_m[1] * 2.0, a.dims_m[2] * 2.0];
        b.listener_m = [
            a.listener_m[0] * 2.0,
            a.listener_m[1] * 2.0,
            a.listener_m[2] * 2.0,
        ];
        let n_bins = 81usize;
        let measure = |g: &RoomGeometry| {
            let src = [g.listener_m[0] + 2.0, g.listener_m[1], g.listener_m[2]];
            let hist = raytrace_hoa_histogram_per_band_with_cuda(
                g, &atm, src, 2_048, 48, n_bins, 0.004, 7, false,
            );
            band_energy_envelopes(&hist, n_bins).1
        };
        let ma = measure(&a);
        let mb = measure(&b);
        for band in 0..ROOM_BAND_COUNT {
            if ma[band] > 1e-12 && mb[band] > 1e-12 {
                println!(
                    "band {band}: A {:.3e}  B {:.3e}  ratio {:+.2} dB",
                    ma[band],
                    mb[band],
                    20.0 * (mb[band] / ma[band]).log10()
                );
            }
        }
    }

    /// R3-2 acceptance: with absolute per-band envelopes, a 2x geometric scale
    /// (same wall table, so the room constant `R = S*alpha_bar/(1-alpha_bar)`
    /// scales with the surface area by 4) must move the emitted late-field
    /// level by `10*log10(1/4) = -6.02 dB`.
    ///
    /// This seam (`synthesize_hybrid_room_reflections_*`) renders reflections
    /// only: `image_sources_3d` skips the `order == 0` direct path, which the
    /// caller adds separately, so a direct-window D/R measurement here reads
    /// numerical leakage, not direct sound. The test therefore checks the two
    /// things this seam owns:
    /// 1. the emitted per-band tail (each plan record's `tail_l * scale`,
    ///    before the room-specific head decode) follows the probe's own ray
    ///    band maximum across the two rooms (`|difference| <= 1.5 dB`), i.e.
    ///    the per-band division is really gone from the render, not just from
    ///    the helper;
    /// 2. the emitted tail's total 1 kHz band energy agrees with the Sabine
    ///    `R = S*alpha_bar/(1-alpha_bar)` expectation
    ///    (`10*log10(E_B/E_A) = 10*log10(R_A/R_B) = -6.02 dB`, `|difference| <=
    ///    1.5 dB`).
    ///
    /// The maximum is taken over the whole tail (`probe.n_bins` 4 ms bins) of
    /// every zone record: at Preview ray counts the bins are sparse and the
    /// single largest bin's B/A ratio measures arrival-time sparsity (larger
    /// room, later first reflections), not the diffuse level. After the
    /// ControlRoom absorption recalibration the max-bin ratio measures -7.85 dB
    /// (ray envelope) / -7.57 dB (emitted plan) while the total tail energy
    /// measures -5.89 dB, so leg 1 keeps the peak (it binds the emitted plan to
    /// the probe's own maximum) and leg 2 uses the energy, which is the stable
    /// level statistic.
    ///
    /// The max-bin statistic is not a Sabine invariant and does not converge to
    /// one: room-rt60's ray-count sweep measures -9.90 / -11.11 / -12.37 dB at
    /// 2k / 8k / 32k rays (HEAD: -7.47 / -9.66 / -11.04), and a scale-aware
    /// version that doubles the bin/window for the doubled room reads -7.29 dB
    /// at 2048 rays. Leg 2 therefore sums the whole emitted tail energy per
    /// room (all zones, all bins) instead of taking one sparse peak bin; its
    /// predictor is the Sabine late level, not arrival-time sparsity. The head decode is excluded on purpose: `sh_zone` is
    /// L2-normalized per room and zone, so the decoded ear level carries a
    /// direction gain that is separate from the absolute band energy R3-2
    /// restores. `ABRAS_SABOTAGE_BAND_NORM=1` restores the per-band division,
    /// so every band and room starts at unit peak and leg 1 collapses to ~0 dB
    /// (red); the energy leg then reads ~0 dB against -6.02 dB and reds too.
    #[test]
    fn two_room_scale_keeps_the_modeled_late_level() {
        let fs = 48_000.0_f64;
        let n_fft = 32_768usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let plan = FftPlan::new(n_fft);
        let atm = AtmosphereCfg::default();
        let a = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let mut b = a.clone();
        b.dims_m = [a.dims_m[0] * 2.0, a.dims_m[1] * 2.0, a.dims_m[2] * 2.0];
        b.listener_m = [
            a.listener_m[0] * 2.0,
            a.listener_m[1] * 2.0,
            a.listener_m[2] * 2.0,
        ];
        let tail_duration_s = 16_384.0 / fs - 0.001 - 0.015;
        let band = ROOM_BAND_MID;

        // Independent expectation: same materials on every wall, so only the
        // areas change. R = S * alpha_bar / (1 - alpha_bar) with the
        // area-weighted alpha of the six shoebox walls.
        let surface = |g: &RoomGeometry| {
            2.0 * (g.dims_m[0] * g.dims_m[1]
                + g.dims_m[0] * g.dims_m[2]
                + g.dims_m[1] * g.dims_m[2])
        };
        let alpha_bar = |g: &RoomGeometry| {
            let (lx, ly, lz) = (g.dims_m[0], g.dims_m[1], g.dims_m[2]);
            let areas = [ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly];
            let alphas: Vec<f64> = g.walls.iter().map(|w| w.alpha(band)).collect();
            areas
                .iter()
                .zip(&alphas)
                .map(|(area, alpha)| area * alpha)
                .sum::<f64>()
                / areas.iter().sum::<f64>()
        };
        let r_constant = |g: &RoomGeometry| {
            let al = alpha_bar(g);
            surface(g) * al / (1.0 - al)
        };
        // Late amplitude ~ sqrt(4W/(cR)): B - A = 10*log10(R_A/R_B).
        let expected_late_db = 10.0 * (r_constant(&a) / r_constant(&b)).log10();

        let measure = |geom: &RoomGeometry| {
            let src = [
                (geom.listener_m[0] + 2.0).min(geom.dims_m[0] - 0.25),
                geom.listener_m[1],
                geom.listener_m[2],
            ];
            let (_out, probe) =
                synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
                    geom,
                    &atm,
                    &decoder,
                    &freqs,
                    fs,
                    0.001,
                    src,
                    None,
                    None,
                    0.0,
                    false,
                    RoomQuality::Preview,
                    tail_duration_s,
                    0x5EED_0001,
                    &plan,
                    None,
                    false,
                );
            let pre = ((0.001 + 0.012) * fs).round() as usize;
            let four_ms = (0.004 * fs).round() as usize;
            let mut scratch = vec![Complex::ZERO; n_fft];
            let rms = |sig: &[f64], lo: usize, hi: usize| -> f64 {
                let n = (hi - lo) as f64;
                ((lo..hi).map(|i| sig[i] * sig[i]).sum::<f64>() / n).sqrt()
            };
            // Pre-decode, per design Test B: each plan record's time signal is
            // `base_l * e_abs * win`, so its peak carries the band's absolute
            // ray maximum without this room's head-decode direction gain
            // (`sh_zone` differs per room/zone and is not part of R3-2).
            let mut peak = 0.0_f64;
            let mut at = (0usize, 0usize);
            let mut energy = 0.0_f64;
            for rec in probe.bands.iter().filter(|rec| rec.band == band) {
                let spec: Vec<Complex> = rec
                    .tail_l
                    .iter()
                    .zip(&rec.scale)
                    .map(|(&t, &s)| t.scale(s))
                    .collect();
                let mut sig = vec![0.0_f64; n_fft];
                plan.irfft(&spec, &mut scratch, &mut sig);
                for b in 0..probe.n_bins {
                    let v = rms(&sig, pre + b * four_ms, pre + (b + 1) * four_ms);
                    energy += v * v * four_ms as f64;
                    if v > peak {
                        peak = v;
                        at = (rec.zone, b);
                    }
                }
            }
            (peak, probe.band_max_e[band], at, energy)
        };

        let (plan_a, ray_a, at_a, energy_a) = measure(&a);
        let (plan_b, ray_b, at_b, energy_b) = measure(&b);
        let db = |x: f64, y: f64| 20.0 * (y.max(1e-30) / x.max(1e-30)).log10();
        let plan_db = db(plan_a, plan_b);
        let ray_db = db(ray_a, ray_b);
        let energy_db = 10.0 * (energy_b.max(1e-30) / energy_a.max(1e-30)).log10();
        println!(
            "R3-2 two-room: expected late {expected_late_db:+.2} dB; emitted plan peak \
             {plan_db:+.2} dB (zone/bin A {at_a:?}, B {at_b:?}); ray band maxima \
             {ray_db:+.2} dB; absolute plan A {plan_a:.3e} B {plan_b:.3e}; ray A \
             {ray_a:.3e} B {ray_b:.3e}; emitted energy ratio \
             {energy_db:+.2} dB (A {energy_a:.3e} B {energy_b:.3e})"
        );
        assert!(
            (plan_db - ray_db).abs() <= 1.5,
            "emitted plan peak {plan_db:+.2} dB does not follow the ray band maxima \
             {ray_db:+.2} dB: the absolute band level is not reaching the tail"
        );
        assert!(
            (energy_db - expected_late_db).abs() <= 1.5,
            "emitted tail energy moves {energy_db:+.2} dB across the 2x room, not the \
             modeled {expected_late_db:+.2} dB"
        );
    }

    #[test]
    fn velvet_noise_is_strictly_ternary_sparse_and_deterministic() {
        let v1 = generate_velvet_noise(4800, 48_000, 2_000.0, 0x1234_5678);
        let v2 = generate_velvet_noise(4800, 48_000, 2_000.0, 0x1234_5678);
        assert_eq!(v1, v2, "Velvet Noise must be bit-exact deterministic");
        // The seed must actually drive the PCG64 stream; `ABRAS_SABOTAGE_VELVET_SEED`
        // replaces it with a fixed 0 and reds this assertion.
        let other_seed = generate_velvet_noise(4800, 48_000, 2_000.0, 0x8765_4321);
        assert_ne!(
            v1, other_seed,
            "two different seeds produced the same Velvet Noise sequence"
        );
        let mut nz = 0usize;
        for &s in &v1 {
            assert!(
                s == 0.0 || s == 1.0 || s == -1.0,
                "non-ternary sample in Velvet Noise: {s}"
            );
            if s != 0.0 {
                nz += 1;
            }
        }
        // 0.1 s at 2000 Hz density => ~200 non-zero pulses out of 4800 samples (~4.2% sparsity).
        assert!((180..=220).contains(&nz), "unexpected pulse count: {nz}");
    }

    #[test]
    fn fdtd_3d_wave_pde_satisfies_exact_acoustic_reciprocity() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let solver = FdtdSolver3d::new(&geom, 344.854, 0.35);
        let p_ear = solver.coord_to_voxel([2.6, 2.58, 1.25]);
        let p_spk = solver.coord_to_voxel([4.3, 3.5, 1.3]);
        let h_12 = &solver.simulate(p_ear, &[p_spk], 90)[0];
        let h_21 = &solver.simulate(p_spk, &[p_ear], 90)[0];
        let peak = h_12.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        assert!(
            peak > 1e-4,
            "3D FDTD wave did not reach receiver: peak={peak:e}"
        );
        let max_diff = h_12
            .iter()
            .zip(h_21.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-13,
            "3D FDTD acoustic reciprocity violated: max_diff={max_diff:e}"
        );
    }

    #[test]
    fn btm_edge_diffraction_is_causal_and_nonzero_around_mixing_desk() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let src: [f64; 3] = [4.3, 3.5, 1.25];
        let rec: [f64; 3] = [2.6, 2.58, 1.25];
        let d_dir =
            ((src[0] - rec[0]).powi(2) + (src[1] - rec[1]).powi(2) + (src[2] - rec[2]).powi(2))
                .sqrt();
        let t_dir = d_dir / 344.854;
        let pre_s: f64 = 0.005;
        let pre_smp = (pre_s * 48_000.0).round() as usize;
        let mut ir = vec![0.0_f64; 1024];
        add_btm_edge_diffraction(
            &geom.edges[0],
            src,
            rec,
            344.854,
            48_000,
            t_dir,
            pre_s,
            &mut ir,
        );
        // Strictly causal: zero energy before direct arrival pre_smp!
        let pre_e: f64 = ir[..pre_smp].iter().map(|x| x * x).sum();
        let post_e: f64 = ir[pre_smp..].iter().map(|x| x * x).sum();
        assert_eq!(pre_e, 0.0, "BTM edge diffraction had non-causal energy");
        assert!(
            post_e > 1e-8,
            "BTM desk edge produced zero diffraction energy"
        );
    }

    /// The BTM edge IR must match Svensson's `EDwedge1st_ir.m` reference for the
    /// ControlRoom desk edge (audit 1.8c). Reference values, in the renderer's
    /// direct-amplitude-1 convention (`-nu/(4*pi) * d_dir * integral`):
    ///
    /// * total edge integral `-0.58881` — from the fine (2e6-point) numerical
    ///   integral of `sum_i beta_i/(m*l)` over the edge, 5.7418211;
    /// * first sample `-0.16092` — from the MATLAB reference's analytic apex
    ///   approximation (Eq. 9 of Svensson 2005, `zrangespecial = 0.026279 m`).
    ///
    /// The old `.max(0.08)` denominator floor and `+/-0.08` output clamp gave
    /// `-0.0198` for the first sample and `-0.2177` for the total: the apex peak
    /// was cut to 37 % of its integral.
    #[test]
    fn btm_edge_matches_edwedge1st_ir_reference() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let src: [f64; 3] = [4.3, 3.5, 1.25];
        let rec: [f64; 3] = [2.6, 2.58, 1.25];
        let c = 344.854_f64;
        let d_dir =
            ((src[0] - rec[0]).powi(2) + (src[1] - rec[1]).powi(2) + (src[2] - rec[2]).powi(2))
                .sqrt();
        let t_dir = d_dir / c;
        let mut ir = vec![0.0_f64; 1024];
        add_btm_edge_diffraction(&geom.edges[0], src, rec, c, 48_000, t_dir, 0.0, &mut ir);
        let total: f64 = ir.iter().sum();
        assert!(
            (total - (-0.588_81)).abs() / 0.588_81 < 0.005,
            "total edge integral {total:.6} vs EDwedge1st_ir.m reference -0.58881"
        );
        // Apex arrival: (R0 - d_dir)/c = 22 samples; `EDwedge1st_ir.m` puts the
        // analytic first slot at -0.16092.
        let first = ir[22];
        assert!(
            (first - (-0.160_92)).abs() / 0.160_92 < 0.02,
            "first diffraction sample {first:.6} vs EDwedge1st_ir.m reference -0.16092"
        );
        // The floor/clamp sabotage is decisive on both: .max(0.08) gives
        // -0.0198 / -0.2177, and the clamp alone gives -0.1307 / -0.5394.
    }

    #[test]
    fn native_raytracer_is_thread_count_invariant_and_populates_order7_hoa_histogram() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let src = [4.3, 3.5, 1.25];
        let h_par = raytrace_hoa_histogram(&geom, &atm, src, 512, 24, 24, 0.004, 0xCAFE_BABE);
        let h_ser =
            raytrace_hoa_histogram_serial(&geom, &atm, src, 512, 24, 24, 0.004, 0xCAFE_BABE);
        assert_eq!(h_par.len(), h_ser.len());
        for (b, (rp, rs)) in h_par.iter().zip(&h_ser).enumerate() {
            for (c, (&x, &y)) in rp.iter().zip(rs.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "native raytracer parallel vs serial bit mismatch at bin={b} ch={c}"
                );
            }
        }
        let tot_w: f64 = h_par.iter().map(|b| b[0]).sum();
        assert!(
            tot_w > 1e-6,
            "ray tracer recorded zero HOA W-channel energy"
        );
        // The seed must actually drive the PCG64 streams: a seed-plumbing regression
        // would otherwise leave this deterministic tracer silently seed-independent.
        let h_other = raytrace_hoa_histogram(&geom, &atm, src, 512, 24, 24, 0.004, 0xCAFE_BABF);
        assert!(
            h_par.iter().zip(&h_other).any(|(a, b)| a
                .iter()
                .zip(b.iter())
                .any(|(&x, &y)| x.to_bits() != y.to_bits())),
            "native raytracer ignored the seed"
        );
    }

    /// Physical agreement metrics between two HOA histograms. Cell-by-cell L1 is not
    /// usable: the observable has `n_bins × 64` mostly-sparse cells, far more than the
    /// number of late receiver hits, so two independent Monte Carlo streams disagree on
    /// most fine cells even with identical physics. These aggregates are the physical
    /// quantities the two peers must reproduce:
    ///
    /// * `max_abs_cell` — largest absolute per-(bin, channel) difference (reported only).
    /// * `rel_w_total` — relative difference of total omnidirectional W energy
    ///   (`W = channel 0 = 1` for N3D Order-0 SH, so `Σ_t h[t][0]` is captured energy).
    /// * `band_l1` — L1 distance between the normalized W-energy temporal envelopes in
    ///   `n_bands` equal-width time bands (`Σ_b |p_cpu[b] - p_gpu[b]|` with each
    ///   envelope normalized to unit sum).
    /// * `chan_l1` — L1 distance between the normalized directional distributions
    ///   `E_c / E_0` over all 64 HOA channels, with `E_c = Σ_t h[t][c]`. This is
    ///   reported but not gated: the higher-order moments of a diffuse late field are
    ///   zero-mean, so two independent streams differ there by pure √N noise.
    /// * `order_l1` — L1 distance between the normalized per-SH-order powers
    ///   `P_n = Σ_{c∈order n} E_c²`. Aggregating `2n+1` channels per order makes this
    ///   the directional-HOA statistic that carries a reproducible signal.
    /// * `mean_t_diff_s` — absolute difference of the energy-weighted mean arrival time
    ///   `Σ_b t_b W_b / Σ_b W_b` (bin centers). The 8-band envelope is nearly flat across
    ///   the mixing time, so it is insensitive to a global timing offset; this metric
    ///   pins the time axis on which both peers must agree.
    #[cfg(feature = "cuda")]
    #[derive(Debug, Clone, Copy, Default)]
    struct HistAgreement {
        max_abs_cell: f64,
        rel_w_total: f64,
        band_l1: f64,
        chan_l1: f64,
        order_l1: f64,
        mean_t_diff_s: f64,
    }

    #[cfg(feature = "cuda")]
    fn histogram_agreement(
        cpu: &[[f64; HOA_CH]],
        gpu: &[[f64; HOA_CH]],
        n_bands: usize,
        bin_dt_s: f64,
    ) -> HistAgreement {
        let n_bins = cpu.len();
        let mut max_abs_cell = 0.0_f64;
        let mut w_cpu = 0.0_f64;
        let mut w_gpu = 0.0_f64;
        let mut tw_cpu = 0.0_f64;
        let mut tw_gpu = 0.0_f64;
        let mut e_cpu = [0.0_f64; HOA_CH];
        let mut e_gpu = [0.0_f64; HOA_CH];
        for (bin, (a, b)) in cpu.iter().zip(gpu).enumerate() {
            for (c, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                max_abs_cell = max_abs_cell.max((x - y).abs());
                e_cpu[c] += x;
                e_gpu[c] += y;
            }
            let t = (bin as f64 + 0.5) * bin_dt_s;
            w_cpu += a[0];
            w_gpu += b[0];
            tw_cpu += t * a[0];
            tw_gpu += t * b[0];
        }
        let mean_t_diff_s =
            (tw_cpu / w_cpu.max(f64::MIN_POSITIVE) - tw_gpu / w_gpu.max(f64::MIN_POSITIVE)).abs();
        let band_of = |bin: usize| (bin * n_bands / n_bins.max(1)).min(n_bands - 1);
        let mut band_cpu = vec![0.0_f64; n_bands];
        let mut band_gpu = vec![0.0_f64; n_bands];
        for (bin, (a, b)) in cpu.iter().zip(gpu).enumerate() {
            band_cpu[band_of(bin)] += a[0];
            band_gpu[band_of(bin)] += b[0];
        }
        let sum_c: f64 = band_cpu.iter().sum();
        let sum_g: f64 = band_gpu.iter().sum();
        let band_l1 = band_cpu
            .iter()
            .zip(&band_gpu)
            .map(|(a, b)| {
                (a / sum_c.max(f64::MIN_POSITIVE) - b / sum_g.max(f64::MIN_POSITIVE)).abs()
            })
            .sum();
        let chan_l1 = e_cpu
            .iter()
            .zip(&e_gpu)
            .map(|(a, b)| {
                (a / w_cpu.max(f64::MIN_POSITIVE) - b / w_gpu.max(f64::MIN_POSITIVE)).abs()
            })
            .sum();
        let mut order_cpu = [0.0_f64; 8];
        let mut order_gpu = [0.0_f64; 8];
        for n in 0..8usize {
            for c in n * n..(n + 1) * (n + 1) {
                order_cpu[n] += e_cpu[c] * e_cpu[c];
                order_gpu[n] += e_gpu[c] * e_gpu[c];
            }
        }
        let p_cpu: f64 = order_cpu.iter().sum();
        let p_gpu: f64 = order_gpu.iter().sum();
        let order_l1 = order_cpu
            .iter()
            .zip(&order_gpu)
            .map(|(a, b)| {
                (a / p_cpu.max(f64::MIN_POSITIVE) - b / p_gpu.max(f64::MIN_POSITIVE)).abs()
            })
            .sum();
        HistAgreement {
            max_abs_cell,
            rel_w_total: (w_cpu - w_gpu).abs()
                / w_cpu.abs().max(w_gpu.abs()).max(f64::MIN_POSITIVE),
            band_l1,
            chan_l1,
            order_l1,
            mean_t_diff_s,
        }
    }

    /// Bit-exact oracle histogram from the test-only kernel mirror.
    #[cfg(all(test, feature = "cuda"))]
    #[allow(clippy::too_many_arguments)]
    fn oracle_raytrace_hoa_histogram(
        geom: &RoomGeometry,
        atm: &AtmosphereCfg,
        src_m: [f64; 3],
        n_rays: usize,
        max_bounces: usize,
        n_time_bins: usize,
        bin_dt_s: f64,
        seed: u64,
    ) -> Vec<[f64; HOA_CH]> {
        let mut hist = vec![[0.0_f64; HOA_CH]; n_time_bins];
        let c = atm.speed_of_sound_m_s();
        let ray_init_energy = 1.0 / (n_rays as f64);
        for ray_id in 0..n_rays {
            let hits =
                trace_single_ray(geom, atm, src_m, ray_id, ray_init_energy, max_bounces, seed);
            for (bounce, hit) in hits.iter().enumerate() {
                accumulate_hoa_hit(
                    &mut hist,
                    bounce,
                    hit.delay_s,
                    hit.energy,
                    hit.dir,
                    atm,
                    c,
                    n_time_bins,
                    bin_dt_s,
                );
            }
        }
        hist
    }

    /// Live CPU-vs-GPU agreement of the stochastic raytrace -> Order-7 HOA histogram,
    /// with the production Control Room ISO-17497 scattering coefficients (0.15–0.78)
    /// active on every wall.
    ///
    /// The CPU path is the independent native tracer ([`trace_native_ray`]: stratified
    /// equal-solid-angle launch, PCG64, slab intersection, ray/sphere receiver, chunked
    /// reduction); the GPU path is the zero-FMA `raytrace_hoa.cu` kernel. The two Monte
    /// Carlo streams are independent, so bit identity is neither expected nor claimed.
    /// The gate bounds the sampling envelope measured across the seeds below, plus a
    /// stated margin. Skips cleanly when no NVIDIA GPU is present.
    #[cfg(all(test, feature = "cuda"))]
    #[test]
    fn cuda_raytrace_hoa_histogram_agrees_with_native_cpu_within_measured_tolerance() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "cuda_raytrace_hoa_histogram_agrees_with_native_cpu_within_measured_tolerance",
        ) else {
            return;
        };
        const SEEDS: [u64; 8] = [
            0xCAFE_BABE,
            0x5EED_1234,
            0x0D15_EA5E,
            0x6736_4D45_5241_5954,
            0x0123_4567_89AB_CDEF,
            0xA5A5_5A5A_5A5A_A5A5,
            0x0BAD_C0DE_F00D_D00D,
            0x1357_9BDF_2468_ACE0,
        ];
        const N_BANDS: usize = 8;
        // Measured worst over the 8 seeds at this exact configuration (65 536 rays x
        // 24 bounces): rel W total = 0.0526, band L1 = 0.0688, order L1 = 0.0995
        // (RTX 5070, 2026-11-28). Bounds = 1.5 x measured max + 0.02 absolute margin
        // for seed-to-seed Monte Carlo scatter.
        const MAX_REL_W_TOTAL_TOL: f64 = 0.13;
        const MAX_BAND_L1_TOL: f64 = 0.13;
        const MAX_ORDER_L1_TOL: f64 = 0.18;
        // Energy-weighted mean arrival time must agree far more tightly than the
        // envelope: the worst of the 8 seeds is 0.32 ms, so the bound is
        // 1.5 x 0.32 ms + 1.0 ms margin, rounded up to 1.5 ms. This pins the time axis
        // the coarse band envelope leaves loose.
        const MAX_MEAN_T_DIFF_TOL: f64 = 0.0015;
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let src = [4.3, 3.5, 1.25];
        let (n_rays, max_bounces, n_bins, bin_dt_s) = (65_536usize, 24usize, 128usize, 0.002_f64);

        let mut worst = HistAgreement::default();
        for &seed in &SEEDS {
            let h_cpu = raytrace_hoa_histogram(
                &geom,
                &atm,
                src,
                n_rays,
                max_bounces,
                n_bins,
                bin_dt_s,
                seed,
            );
            let h_gpu = raytrace_hoa_histogram_on_cuda(
                &geom,
                &atm,
                src,
                n_rays,
                max_bounces,
                n_bins,
                bin_dt_s,
                seed,
            )
            .unwrap_or_else(|e| panic!("direct GPU kernel path failed for seed {seed:#x}: {e}"));
            let m = histogram_agreement(&h_cpu, &h_gpu, N_BANDS, bin_dt_s);
            eprintln!(
                "ControlRoom seed={seed:#x}: max cell |d| = {:.3e}, rel W total = {:.4}, \
                 band L1 = {:.4}, chan L1 = {:.4}, order L1 = {:.4}, mean t |d| = {:.2} ms \
                 ({n_rays} rays x {max_bounces} bounces x {n_bins} bins)",
                m.max_abs_cell,
                m.rel_w_total,
                m.band_l1,
                m.chan_l1,
                m.order_l1,
                m.mean_t_diff_s * 1e3
            );
            worst.max_abs_cell = worst.max_abs_cell.max(m.max_abs_cell);
            worst.rel_w_total = worst.rel_w_total.max(m.rel_w_total);
            worst.band_l1 = worst.band_l1.max(m.band_l1);
            worst.chan_l1 = worst.chan_l1.max(m.chan_l1);
            worst.order_l1 = worst.order_l1.max(m.order_l1);
            worst.mean_t_diff_s = worst.mean_t_diff_s.max(m.mean_t_diff_s);
        }
        eprintln!(
            "ControlRoom worst over {} seeds: max cell |d| = {:.3e}, rel W total = {:.4} \
             (tol {MAX_REL_W_TOTAL_TOL}), band L1 = {:.4} (tol {MAX_BAND_L1_TOL}), chan L1 = \
             {:.4}, order L1 = {:.4} (tol {MAX_ORDER_L1_TOL}), mean t |d| = {:.2} ms (tol {:.1} \
             ms)",
            SEEDS.len(),
            worst.max_abs_cell,
            worst.rel_w_total,
            worst.band_l1,
            worst.chan_l1,
            worst.order_l1,
            worst.mean_t_diff_s * 1e3,
            MAX_MEAN_T_DIFF_TOL * 1e3
        );
        assert!(
            worst.rel_w_total < MAX_REL_W_TOTAL_TOL,
            "native CPU vs GPU raytrace W-energy rel diff = {:.4} >= {MAX_REL_W_TOTAL_TOL}",
            worst.rel_w_total
        );
        assert!(
            worst.band_l1 < MAX_BAND_L1_TOL,
            "native CPU vs GPU raytrace temporal-envelope L1 = {:.4} >= {MAX_BAND_L1_TOL}",
            worst.band_l1
        );
        assert!(
            worst.order_l1 < MAX_ORDER_L1_TOL,
            "native CPU vs GPU raytrace per-order power L1 = {:.4} >= {MAX_ORDER_L1_TOL}",
            worst.order_l1
        );
        assert!(
            worst.mean_t_diff_s < MAX_MEAN_T_DIFF_TOL,
            "native CPU vs GPU raytrace mean arrival-time diff = {:.3} ms >= {:.1} ms",
            worst.mean_t_diff_s * 1e3,
            MAX_MEAN_T_DIFF_TOL * 1e3
        );
        assert!(
            worst.max_abs_cell.is_finite(),
            "CPU/GPU histogram comparison produced a non-finite cell difference"
        );
    }

    /// Second live agreement scenario: large theater stage (different geometry, wall
    /// reflectances and scattering probabilities).
    #[cfg(all(test, feature = "cuda"))]
    #[test]
    fn cuda_raytrace_hoa_histogram_agrees_with_native_cpu_on_theater_stage() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "cuda_raytrace_hoa_histogram_agrees_with_native_cpu_on_theater_stage",
        ) else {
            return;
        };
        const SEEDS: [u64; 8] = [
            0xCAFE_BABE,
            0x5EED_1234,
            0x0D15_EA5E,
            0x6736_4D45_5241_5954,
            0x0123_4567_89AB_CDEF,
            0xA5A5_5A5A_5A5A_A5A5,
            0x0BAD_C0DE_F00D_D00D,
            0x1357_9BDF_2468_ACE0,
        ];
        const N_BANDS: usize = 8;
        // Measured worst over the 8 seeds at this exact configuration (65 536 rays x
        // 16 bounces): rel W total = 0.0673, band L1 = 0.0631, order L1 = 0.0571
        // (RTX 5070, 2026-11-28). Bounds = 1.5 x measured max + 0.02 absolute margin
        // for seed-to-seed Monte Carlo scatter.
        const MAX_REL_W_TOTAL_TOL: f64 = 0.13;
        const MAX_BAND_L1_TOL: f64 = 0.13;
        const MAX_ORDER_L1_TOL: f64 = 0.18;
        // Energy-weighted mean arrival time: the worst of the 8 seeds is 1.06 ms, so the
        // bound is 1.5 x 1.06 ms + 1.0 ms margin, rounded up to 2.6 ms.
        const MAX_MEAN_T_DIFF_TOL: f64 = 0.0026;
        let geom = RoomGeometry::from_preset(RoomPreset::TheaterStage);
        let atm = AtmosphereCfg::default();
        let src = [6.2, 4.0, 1.35];
        let (n_rays, max_bounces, n_bins, bin_dt_s) = (65_536usize, 16usize, 128usize, 0.002_f64);

        let mut worst = HistAgreement::default();
        for &seed in &SEEDS {
            let h_cpu = raytrace_hoa_histogram(
                &geom,
                &atm,
                src,
                n_rays,
                max_bounces,
                n_bins,
                bin_dt_s,
                seed,
            );
            let h_gpu = raytrace_hoa_histogram_on_cuda(
                &geom,
                &atm,
                src,
                n_rays,
                max_bounces,
                n_bins,
                bin_dt_s,
                seed,
            )
            .unwrap_or_else(|e| panic!("direct GPU kernel path failed for seed {seed:#x}: {e}"));
            let m = histogram_agreement(&h_cpu, &h_gpu, N_BANDS, bin_dt_s);
            eprintln!(
                "TheaterStage seed={seed:#x}: max cell |d| = {:.3e}, rel W total = {:.4}, \
                 band L1 = {:.4}, chan L1 = {:.4}, order L1 = {:.4}, mean t |d| = {:.2} ms \
                 ({n_rays} rays x {max_bounces} bounces x {n_bins} bins)",
                m.max_abs_cell,
                m.rel_w_total,
                m.band_l1,
                m.chan_l1,
                m.order_l1,
                m.mean_t_diff_s * 1e3
            );
            worst.max_abs_cell = worst.max_abs_cell.max(m.max_abs_cell);
            worst.rel_w_total = worst.rel_w_total.max(m.rel_w_total);
            worst.band_l1 = worst.band_l1.max(m.band_l1);
            worst.chan_l1 = worst.chan_l1.max(m.chan_l1);
            worst.order_l1 = worst.order_l1.max(m.order_l1);
            worst.mean_t_diff_s = worst.mean_t_diff_s.max(m.mean_t_diff_s);
        }
        eprintln!(
            "TheaterStage worst over {} seeds: max cell |d| = {:.3e}, rel W total = {:.4} \
             (tol {MAX_REL_W_TOTAL_TOL}), band L1 = {:.4} (tol {MAX_BAND_L1_TOL}), chan L1 = \
             {:.4}, order L1 = {:.4} (tol {MAX_ORDER_L1_TOL}), mean t |d| = {:.2} ms (tol {:.1} \
             ms)",
            SEEDS.len(),
            worst.max_abs_cell,
            worst.rel_w_total,
            worst.band_l1,
            worst.chan_l1,
            worst.order_l1,
            worst.mean_t_diff_s * 1e3,
            MAX_MEAN_T_DIFF_TOL * 1e3
        );
        assert!(
            worst.rel_w_total < MAX_REL_W_TOTAL_TOL,
            "TheaterStage native CPU vs GPU raytrace W-energy rel diff = {:.4} >= \
             {MAX_REL_W_TOTAL_TOL}",
            worst.rel_w_total
        );
        assert!(
            worst.band_l1 < MAX_BAND_L1_TOL,
            "TheaterStage native CPU vs GPU raytrace temporal-envelope L1 = {:.4} >= \
             {MAX_BAND_L1_TOL}",
            worst.band_l1
        );
        assert!(
            worst.order_l1 < MAX_ORDER_L1_TOL,
            "TheaterStage native CPU vs GPU raytrace per-order power L1 = {:.4} >= \
             {MAX_ORDER_L1_TOL}",
            worst.order_l1
        );
        assert!(
            worst.mean_t_diff_s < MAX_MEAN_T_DIFF_TOL,
            "TheaterStage native CPU vs GPU raytrace mean arrival-time diff = {:.3} ms >= \
             {:.1} ms",
            worst.mean_t_diff_s * 1e3,
            MAX_MEAN_T_DIFF_TOL * 1e3
        );
        assert!(
            worst.max_abs_cell.is_finite(),
            "TheaterStage CPU/GPU histogram comparison produced a non-finite cell difference"
        );
    }

    /// The test-only bit-exact mirror (`RayPcg32` + `trace_single_ray` +
    /// [`accumulate_hoa_hit`]) still reproduces the CUDA kernel record for record. This
    /// keeps `raytrace_hoa.cu` itself validated even though the production CPU path is
    /// now an independent native tracer.
    #[cfg(all(test, feature = "cuda"))]
    #[test]
    fn cuda_raytrace_kernel_matches_the_test_only_bit_exact_oracle() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "cuda_raytrace_kernel_matches_the_test_only_bit_exact_oracle",
        ) else {
            return;
        };
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let src = [1.5, 2.0, 1.2];
        let (n_rays, max_bounces, n_bins, bin_dt_s, seed) = (
            512usize,
            12usize,
            128usize,
            0.002_f64,
            0x6736_4D45_5241_5954_u64,
        );
        let oracle = oracle_raytrace_hoa_histogram(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        );
        let gpu = raytrace_hoa_histogram_on_cuda(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        )
        .expect("direct GPU kernel path failed");
        for (bin, (a, b)) in oracle.iter().zip(&gpu).enumerate() {
            for (c, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "kernel vs bit-exact oracle mismatch at bin={bin} ch={c}: \
                     oracle={x:e} gpu={y:e}"
                );
            }
        }
        let energy: f64 = oracle.iter().flat_map(|b| b.iter()).map(|x| x.abs()).sum();
        assert!(
            energy > 1e-6,
            "kernel/oracle parity run recorded no HOA energy (sum |h| = {energy:e})"
        );
    }

    #[test]
    fn btm_svensson_wedge_angles_obey_helmholtz_reciprocity_and_fdtd_resolves_500hz() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let src: [f64; 3] = [4.35, 3.25, 1.30];
        let rec: [f64; 3] = [2.55, 2.15, 1.15];
        let d_dir =
            ((src[0] - rec[0]).powi(2) + (src[1] - rec[1]).powi(2) + (src[2] - rec[2]).powi(2))
                .sqrt();
        let t_dir = d_dir / 344.854;
        let mut ir_sr = vec![0.0_f64; 1024];
        let mut ir_rs = vec![0.0_f64; 1024];
        add_btm_edge_diffraction(
            &geom.edges[0],
            src,
            rec,
            344.854,
            48_000,
            t_dir,
            0.005,
            &mut ir_sr,
        );
        add_btm_edge_diffraction(
            &geom.edges[0],
            rec,
            src,
            344.854,
            48_000,
            t_dir,
            0.005,
            &mut ir_rs,
        );
        let max_diff = ir_sr
            .iter()
            .zip(&ir_rs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-13,
            "Svensson BTM diffraction violated Helmholtz reciprocity: max_diff={max_diff:e}"
        );

        let fdtd = FdtdSolver3d::for_room_budget(&geom, 344.854, 500.0, 65_000);
        assert!(
            fdtd.max_freq_6ppw(344.854) >= 499.0,
            "ControlRoom FDTD 6-PPW bandwidth must reach 500 Hz, got {:.1} Hz (dx={:.3} m)",
            fdtd.max_freq_6ppw(344.854),
            fdtd.dx_m
        );
    }

    // ------------------------------------------------------------------
    // Ten-band room model, Tier-A preset library and per-band transport.
    // ------------------------------------------------------------------

    #[test]
    fn octave_band_weights_partition_unity_and_hold_at_edges() {
        assert_eq!(ROOM_BAND_COUNT, 10);
        assert_eq!(
            ROOM_BANDS_HZ,
            [
                31.5, 63.0, 125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 16_000.0
            ]
        );
        assert_eq!(ROOM_BAND_MID, 5);
        assert_eq!(ROOM_BANDS_HZ[ROOM_BAND_MID], 1_000.0);

        // Partition of unity over a dense log sweep: every frequency is covered
        // by exactly one full weight, split between the two adjacent bands.
        let mut f = 20.0_f64;
        while f <= 20_000.0 {
            let sum: f64 = (0..ROOM_BAND_COUNT).map(|b| octave_band_weight(f, b)).sum();
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "octave weights at {f} Hz sum to {sum}, not 1"
            );
            f *= 1.01;
        }
        // Geometric midpoint between 1 kHz and 2 kHz is an exact 50/50 split.
        let f_mid = (1_000.0_f64 * 2_000.0).sqrt();
        assert!((octave_band_weight(f_mid, 5) - 0.5).abs() < 1e-12);
        assert!((octave_band_weight(f_mid, 6) - 0.5).abs() < 1e-12);
        // Edge bands hold full weight outside the covered range.
        assert_eq!(octave_band_weight(10.0, 0), 1.0);
        assert_eq!(octave_band_weight(30_000.0, 9), 1.0);
        assert_eq!(octave_band_weight(31.5, 0), 1.0);
        assert_eq!(octave_band_weight(16_000.0, 9), 1.0);
        assert_eq!(octave_band_weight(f64::NAN, 3), 0.0);
        assert_eq!(octave_band_weight(1_000.0, ROOM_BAND_COUNT), 0.0);
    }

    /// The material tables interpolated by `band_value_at` used to step at
    /// 125 Hz: the un-normalised `log2(f)` segment from 63 Hz approaches
    /// `y(63) + 0.9887·(y(125) − y(63))`, while the interval above starts at
    /// `y(125)`. With `dy = 0.45` that is a 5.2e-3 step; PCHIP must hold the
    /// left and right limits to `y(125)` within 1e-9.
    #[test]
    fn band_value_interpolation_is_continuous_at_nominal_band_edges() {
        let values = [0.10, 0.15, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60];
        for &edge in &ROOM_BANDS_HZ[1..ROOM_BAND_COUNT - 1] {
            let left = band_value_at(&values, edge * (1.0 - 1e-12));
            let right = band_value_at(&values, edge * (1.0 + 1e-12));
            let at = band_value_at(&values, edge);
            assert!(
                (left - at).abs() < 1e-9,
                "left limit at {edge} Hz is {left}, knot is {at}"
            );
            assert!(
                (right - at).abs() < 1e-9,
                "right limit at {edge} Hz is {right}, knot is {at}"
            );
        }
        // The old piecewise-linear form differed from the knot by 5.19e-3 here.
        let at_125 = band_value_at(&values, 125.0);
        assert!((at_125 - values[2]).abs() < 1e-12);
    }

    /// PCHIP is shape-preserving: a monotone table stays monotone, and a table
    /// inside the physical ranges cannot overshoot them.
    #[test]
    fn band_value_interpolation_is_monotone_without_overshoot() {
        let absorption = [0.05, 0.07, 0.10, 0.13, 0.20, 0.30, 0.42, 0.55, 0.66, 0.75];
        // Non-monotone table with a sharp 125 Hz peak: no ringing past 0.90.
        let scattering = [0.10, 0.20, 0.90, 0.50, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05];
        let mut f = ROOM_BANDS_HZ[0];
        let mut prev = band_value_at(&absorption, f);
        while f <= ROOM_BANDS_HZ[ROOM_BAND_COUNT - 1] {
            let a = band_value_at(&absorption, f);
            assert!(
                a >= prev - 1e-12,
                "absorption interpolation dipped at {f} Hz: {prev} -> {a}"
            );
            assert!(
                (0.01..=0.99).contains(&a),
                "absorption left [0.01, 0.99] at {f} Hz: {a}"
            );
            let s = band_value_at(&scattering, f);
            assert!(
                (0.0..=1.0).contains(&s),
                "scattering left [0, 1] at {f} Hz: {s}"
            );
            prev = a;
            f *= 1.003;
        }
    }

    #[test]
    fn legacy_six_band_room_json_expands_to_ten_bands() {
        // Pre-ten-band `--room-json` schema: six-band absorption and a scalar
        // scattering coefficient. Must keep loading with the documented
        // log-frequency expansion and the 1 kHz column unchanged.
        let wall = r#"{"absorption": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60], "scattering": 0.25}"#;
        let json = format!(
            r#"{{
                "name": "Legacy Six Band Room",
                "dims_m": [6.0, 5.0, 3.0],
                "listener_m": [2.6, 2.5, 1.25],
                "walls": [{wall}, {wall}, {wall}, {wall}, {wall}, {wall}],
                "bass_trap_admittance": 0.16,
                "target_rt60_s": 0.25
            }}"#
        );
        let geom: RoomGeometry = serde_json::from_str(&json).expect("legacy room JSON must load");
        geom.validate().expect("expanded legacy room must validate");
        assert!(geom.targets.is_none());
        let m = &geom.walls[0];
        // 125, 250, 500, 1k, 2k, 4k map onto bands 2..=7 exactly; 31.5/63 hold
        // the 125 Hz value and 8k/16k hold the 4 kHz value.
        assert_eq!(
            m.absorption,
            [0.10, 0.10, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.60, 0.60]
        );
        for (band, &s) in m.scattering.iter().enumerate() {
            assert_eq!(s, 0.25, "legacy scalar scattering lost at band {band}");
        }

        // Current ten-band schema round-trips. serde_json's default (non
        // `float_roundtrip`) float parser is specified within 1 ULP, so the
        // check is 2 ULP absolute; every coefficient must survive.
        let ten = WallMaterial {
            absorption: std::array::from_fn(|b| 0.05 + 0.05 * b as f64),
            scattering: std::array::from_fn(|b| 0.10 + 0.01 * b as f64),
        };
        let text = serde_json::to_string(&ten).expect("serialize ten-band material");
        let back: WallMaterial = serde_json::from_str(&text).expect("reload ten-band material");
        for (band, (&x, &y)) in back
            .absorption
            .iter()
            .zip(ten.absorption.iter())
            .enumerate()
        {
            let tol = 2.0 * f64::EPSILON * y.abs().max(1.0);
            assert!(
                (x - y).abs() <= tol,
                "ten-band absorption band {band} round-trip {x} != {y}"
            );
        }
        for (band, (&x, &y)) in back
            .scattering
            .iter()
            .zip(ten.scattering.iter())
            .enumerate()
        {
            let tol = 2.0 * f64::EPSILON * y.abs().max(1.0);
            assert!(
                (x - y).abs() <= tol,
                "ten-band scattering band {band} round-trip {x} != {y}"
            );
        }
    }

    /// One row of the research doc §4 Tier-A table: preset, dimensions, quoted
    /// acoustic volume, mid T, then EDT/G/C80/LF/1−IACC/ITDG. T is measured;
    /// EDT/G/C80 are the akuTEK Table 2 TVr predictors (Barron revised theory).
    #[allow(clippy::type_complexity)]
    type PresetDocRow = (
        ShoeboxPreset,
        [f64; 3],
        f64,
        f64,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
    );

    #[test]
    fn shoebox_preset_metadata_matches_research_doc_tables() {
        for &preset in &ShoeboxPreset::ALL {
            let geom = RoomGeometry::from_shoebox_preset(preset);
            geom.validate()
                .unwrap_or_else(|e| panic!("{} preset invalid: {e}", preset.label()));
            assert!(
                geom.targets.is_some(),
                "{} preset carries no acoustic targets",
                preset.label()
            );
        }

        // Tier-A table (the research notes recorded in the team's working
        // notes, §4), transcribed exactly.
        let cases: [PresetDocRow; 9] = [
            (
                ShoeboxPreset::Musikverein,
                [48.8, 19.1, 17.75],
                15_000.0,
                2.0,
                Some(2.0),
                Some(4.0),
                Some(-1.0),
                Some(0.17),
                Some(0.64),
                Some(12.0),
            ),
            (
                ShoeboxPreset::BostonSymphonyHall,
                [38.1, 22.9, 18.6],
                18_750.0,
                1.9,
                Some(1.9),
                Some(2.0),
                Some(0.0),
                Some(0.22),
                Some(0.65),
                Some(15.0),
            ),
            (
                ShoeboxPreset::Concertgebouw,
                [44.0, 28.0, 17.0],
                18_780.0,
                2.0,
                Some(1.9),
                Some(3.0),
                Some(-1.0),
                Some(0.18),
                None,
                Some(21.0),
            ),
            (
                ShoeboxPreset::StudioLiveRoom,
                [8.0, 6.0, 4.0],
                192.0,
                0.45,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
            (
                ShoeboxPreset::LectureTheatre,
                [15.0, 10.0, 6.0],
                900.0,
                0.80,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
            (
                ShoeboxPreset::Cinema,
                [20.0, 12.0, 8.0],
                1_920.0,
                0.50,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
            (
                ShoeboxPreset::WigmoreHall,
                [22.9, 12.3, 10.2],
                2_872.6,
                1.5,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
            (
                ShoeboxPreset::CarnegieHall,
                [39.9, 26.0, 23.4],
                24_270.0,
                1.8,
                Some(1.7),
                Some(1.0),
                Some(0.0),
                None,
                None,
                None,
            ),
            (
                ShoeboxPreset::BaselStadtcasino,
                [34.0, 21.0, 14.7],
                10_500.0,
                1.8,
                Some(1.7),
                Some(5.0),
                Some(0.0),
                None,
                Some(0.64),
                Some(16.0),
            ),
        ];
        for &(preset, dims, volume, t_mid, edt, g, c80, lf, iacc, itdg) in &cases {
            let geom = RoomGeometry::from_shoebox_preset(preset);
            let t = geom.targets.as_ref().unwrap();
            assert_eq!(geom.dims_m, dims, "{} dimensions", preset.label());
            assert_eq!(
                geom.acoustic_volume_m3(),
                volume,
                "{} quoted acoustic volume",
                preset.label()
            );
            assert_eq!(t.mid_rt60_s, t_mid, "{} T", preset.label());
            assert_eq!(t.mid_edt_s, edt, "{} EDT", preset.label());
            assert_eq!(t.strength_g_db, g, "{} G", preset.label());
            assert_eq!(t.clarity_c80_db, c80, "{} C80", preset.label());
            assert_eq!(t.bass_lf, lf, "{} LF", preset.label());
            assert_eq!(t.one_minus_iacc, iacc, "{} 1−IACC", preset.label());
            assert_eq!(t.itdg_ms, itdg, "{} ITDG", preset.label());
        }

        // The akuTEK table's EDT/G/C80 columns are TVr predictors, not direct
        // measurements; the new hall presets must say so in their provenance.
        for p in [ShoeboxPreset::CarnegieHall, ShoeboxPreset::BaselStadtcasino] {
            let src = RoomGeometry::from_shoebox_preset(p).targets.unwrap().source;
            assert!(
                src.contains("TVr predictor"),
                "{} source must label EDT/G/C80 as TVr predictors",
                p.label()
            );
        }

        // Curve provenance and FDTD handoff per preset class.
        let model = |p| RoomGeometry::from_shoebox_preset(p).targets.unwrap().model;
        let geo_from = |p| {
            RoomGeometry::from_shoebox_preset(p)
                .targets
                .unwrap()
                .geometric_bands_from_hz
        };
        assert_eq!(model(ShoeboxPreset::ControlRoom), Rt60Model::MidBandOnly);
        assert_eq!(model(ShoeboxPreset::TheaterStage), Rt60Model::MidBandOnly);
        assert_eq!(model(ShoeboxPreset::WigmoreHall), Rt60Model::MidBandOnly);
        for p in [
            ShoeboxPreset::StudioLiveRoom,
            ShoeboxPreset::LectureTheatre,
            ShoeboxPreset::Cinema,
            ShoeboxPreset::Musikverein,
            ShoeboxPreset::BostonSymphonyHall,
            ShoeboxPreset::Concertgebouw,
            ShoeboxPreset::CarnegieHall,
            ShoeboxPreset::BaselStadtcasino,
        ] {
            assert_eq!(model(p), Rt60Model::EyringDesign, "{} model", p.label());
        }
        assert_eq!(geo_from(ShoeboxPreset::ControlRoom), 1_000.0);
        assert_eq!(geo_from(ShoeboxPreset::TheaterStage), 1_000.0);
        assert_eq!(geo_from(ShoeboxPreset::StudioLiveRoom), 1_000.0);
        assert_eq!(geo_from(ShoeboxPreset::LectureTheatre), 500.0);
        assert_eq!(geo_from(ShoeboxPreset::Cinema), 500.0);
        for p in ShoeboxPreset::HALLS {
            // Wigmore publishes only a mid-band T, so it has no geometric
            // handoff; the Eyring halls hand the low band to FDTD at 250 Hz.
            let expected = if p == ShoeboxPreset::WigmoreHall {
                1_000.0
            } else {
                250.0
            };
            assert_eq!(geo_from(p), expected, "{} hall FDTD handoff", p.label());
        }

        // Documented ranges, and no range where the source gives one number.
        let range = |p| {
            RoomGeometry::from_shoebox_preset(p)
                .targets
                .unwrap()
                .mid_rt60_range_s
        };
        assert_eq!(range(ShoeboxPreset::ControlRoom), Some([0.20, 0.40]));
        assert_eq!(range(ShoeboxPreset::TheaterStage), None);
        assert_eq!(range(ShoeboxPreset::StudioLiveRoom), Some([0.35, 0.55]));
        assert_eq!(range(ShoeboxPreset::LectureTheatre), Some([0.70, 0.90]));
        assert_eq!(range(ShoeboxPreset::Cinema), Some([0.40, 0.60]));
        for p in ShoeboxPreset::HALLS {
            assert_eq!(range(p), None, "{}", p.label());
        }
        assert_eq!(
            RoomGeometry::from_shoebox_preset(ShoeboxPreset::Concertgebouw)
                .targets
                .unwrap()
                .mid_rt60_alt_s,
            Some(2.2)
        );
    }

    #[test]
    fn eyring_design_targets_are_reproducible_and_respond_to_material_changes() {
        let atm = AtmosphereCfg::default();
        let mut design_presets = 0usize;
        for &preset in &ShoeboxPreset::ALL {
            let geom = RoomGeometry::from_shoebox_preset(preset);
            let t = geom.targets.as_ref().unwrap();
            let recomputed = geom.eyring_rt60_bands(&atm);
            for (band, stored) in t.rt60_bands_s.iter().enumerate() {
                let expected = (t.model == Rt60Model::EyringDesign
                    && ROOM_BANDS_HZ[band] >= t.geometric_bands_from_hz)
                    .then_some(recomputed[band]);
                match (stored, expected) {
                    (None, None) => {}
                    (&Some(s), Some(e)) => assert!(
                        (s - e).abs() < 1e-12,
                        "{} band {band}: stored target {s} != Eyring material value {e}",
                        preset.label()
                    ),
                    (s, e) => panic!(
                        "{} band {band}: stored target {s:?} but geometric model expects {e:?}",
                        preset.label()
                    ),
                }
            }
            if t.model == Rt60Model::EyringDesign {
                design_presets += 1;
                let mid = t.rt60_bands_s[ROOM_BAND_MID]
                    .expect("Eyring design preset must target the 1 kHz band");
                let residual = mid - t.mid_rt60_s;
                assert!(
                    (residual - t.fit_residual_s.unwrap()).abs() < 1e-12,
                    "{} fit_residual_s does not match T(1 kHz) - T_mid",
                    preset.label()
                );
                assert!(
                    residual.abs() / t.mid_rt60_s <= 0.05,
                    "{} Eyring 1 kHz fit residual {residual:.3} s ({:.2}%) exceeds 5%",
                    preset.label(),
                    100.0 * residual.abs() / t.mid_rt60_s
                );
                let first_geo = t
                    .rt60_bands_s
                    .iter()
                    .flatten()
                    .next()
                    .copied()
                    .expect("Eyring design preset must have a geometric band");
                eprintln!(
                    "{}: T_mid={:.2} s, Eyring T(1k)={:.3} s, residual={:+.2}%, \
                     T(lowest geometric)={:.3}, T(8k)={:.3} s",
                    preset.label(),
                    t.mid_rt60_s,
                    mid,
                    100.0 * residual / t.mid_rt60_s,
                    first_geo,
                    t.rt60_bands_s[8].expect("8 kHz is always a geometric band")
                );
            }

            // Sabotage (research doc §5 B5): a 10% change to one band's floor
            // absorption must move the design target this gate reads, so a
            // hard-coded RT curve cannot pass. The 1 kHz floor is the largest
            // surface, making this the most conservative perturbation.
            if t.model == Rt60Model::EyringDesign {
                let mut sabotaged = geom.clone();
                let alpha = sabotaged.walls[4].absorption[ROOM_BAND_MID];
                sabotaged.walls[4].absorption[ROOM_BAND_MID] = (alpha * 1.10).min(0.99);
                let t_orig = geom.eyring_rt60_band(&atm, ROOM_BAND_MID);
                let t_sab = sabotaged.eyring_rt60_band(&atm, ROOM_BAND_MID);
                let rel = (t_sab - t_orig).abs() / t_orig;
                assert!(
                    rel > 1e-3,
                    "{}: 10% floor-alpha perturbation moved Eyring 1 kHz RT by only {:.4}%",
                    preset.label(),
                    100.0 * rel
                );
            }
        }
        assert_eq!(design_presets, 8, "expected eight EyringDesign presets");
    }

    #[test]
    fn hall_itdg_matches_documented_first_reflection_gap() {
        let atm = AtmosphereCfg::default();
        let c = atm.speed_of_sound_m_s();
        let first_gap_ms = |geom: &RoomGeometry, src: [f64; 3]| -> f64 {
            image_sources_3d(geom, src, c, 1)
                .iter()
                .filter(|tap| tap.wall_hits[4] == 0) // floor excluded from Beranek's ITDG
                .map(|tap| tap.delay_s * 1_000.0)
                .fold(f64::INFINITY, f64::min)
        };
        for (preset, doc_ms) in [
            (ShoeboxPreset::Musikverein, 12.0),
            (ShoeboxPreset::BostonSymphonyHall, 15.0),
            (ShoeboxPreset::Concertgebouw, 21.0),
            (ShoeboxPreset::BaselStadtcasino, 16.0),
        ] {
            let geom = RoomGeometry::from_shoebox_preset(preset);
            let t = geom.targets.as_ref().unwrap();
            assert_eq!(t.itdg_ms, Some(doc_ms), "{} ITDG metadata", preset.label());
            let src = t
                .reference_source_m
                .expect("hall preset must carry a reference source");
            let geometric_ms = first_gap_ms(&geom, src);
            eprintln!(
                "{}: documented ITDG {doc_ms:.1} ms, shoebox first non-floor reflection \
                 {geometric_ms:.3} ms",
                preset.label()
            );
            assert!(
                geometric_ms.is_finite() && (geometric_ms - doc_ms).abs() <= 0.25,
                "{}: shoebox ITDG {geometric_ms:.3} ms deviates from documented {doc_ms} ms \
                 by more than 0.25 ms",
                preset.label()
            );
        }

        // Sabotage: a 1 m source move must move the geometric gap, so this gate
        // is measuring geometry and not echoing a stored constant.
        let geom = RoomGeometry::from_shoebox_preset(ShoeboxPreset::Musikverein);
        let src = geom.targets.as_ref().unwrap().reference_source_m.unwrap();
        let moved = [src[0] + 1.0, src[1], src[2]];
        let delta = (first_gap_ms(&geom, moved) - first_gap_ms(&geom, src)).abs();
        assert!(
            delta > 0.1,
            "moving the reference source by 1 m changed the geometric ITDG by only {delta:.3} ms"
        );
    }

    #[test]
    fn image_source_taps_carry_per_band_energy_and_isolate_material_band_changes() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let src = [4.3, 3.5, 1.3];
        let c = AtmosphereCfg::default().speed_of_sound_m_s();
        let taps = image_sources_3d(&geom, src, c, 2);
        assert!(!taps.is_empty(), "control-room ISM produced no taps");
        for tap in &taps {
            for band in 0..ROOM_BAND_COUNT {
                let expected = tap
                    .wall_hits
                    .iter()
                    .enumerate()
                    .fold(1.0_f64, |acc, (w, &h)| {
                        if h == 0 {
                            acc
                        } else {
                            acc * geom.walls[w].refl_energy(band).powi(h as i32)
                        }
                    });
                assert!(
                    (tap.band_reflection_energy[band] - expected).abs() < 1e-12,
                    "ISM tap band {band} energy {} != wall product {expected}",
                    tap.band_reflection_energy[band]
                );
                assert!((0.0..=1.0).contains(&tap.band_reflection_energy[band]));
            }
        }

        // Band isolation: perturbing the ceiling's 8 kHz alpha (ROOM_BANDS_HZ[8])
        // must change only band 8, and only on taps that actually hit the ceiling.
        let mut sabotaged = geom.clone();
        let alpha = sabotaged.walls[5].absorption[8];
        sabotaged.walls[5].absorption[8] = (alpha * 1.10).min(0.99);
        let sab_taps = image_sources_3d(&sabotaged, src, c, 2);
        assert_eq!(taps.len(), sab_taps.len());
        let mut ceiling_taps = 0usize;
        for (a, b) in taps.iter().zip(&sab_taps) {
            assert_eq!(a.wall_hits, b.wall_hits);
            assert_eq!(a.delay_s.to_bits(), b.delay_s.to_bits());
            if a.wall_hits[5] == 0 {
                for band in 0..ROOM_BAND_COUNT {
                    assert_eq!(
                        a.band_reflection_energy[band].to_bits(),
                        b.band_reflection_energy[band].to_bits(),
                        "non-ceiling tap changed in band {band}"
                    );
                }
            } else {
                ceiling_taps += 1;
                assert!(
                    (a.band_reflection_energy[8] - b.band_reflection_energy[8]).abs() > 1e-6,
                    "ceiling tap's 8 kHz energy did not respond to a ceiling alpha change"
                );
                for band in 0..ROOM_BAND_COUNT {
                    if band != 8 {
                        assert_eq!(
                            a.band_reflection_energy[band].to_bits(),
                            b.band_reflection_energy[band].to_bits(),
                            "ceiling tap leaked an 8 kHz material change into band {band}"
                        );
                    }
                }
            }
        }
        assert!(
            ceiling_taps > 0,
            "control-room ISM produced no ceiling reflection taps"
        );
    }

    #[test]
    fn per_band_histogram_isolates_band_material_changes_and_is_thread_invariant() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let src = [4.3, 3.5, 1.25];
        let (n_rays, max_bounces, n_bins, bin_dt_s, seed) =
            (256usize, 12usize, 16usize, 0.004_f64, 0x05EE_D0B1_u64);

        let base = raytrace_hoa_histogram_per_band(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        );
        let serial = raytrace_hoa_histogram_per_band_serial(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        );
        assert_eq!(base.len(), n_bins);
        for (bin, (a, b)) in base.iter().zip(&serial).enumerate() {
            for band in 0..ROOM_BAND_COUNT {
                for (ch, (&x, &y)) in a[band].iter().zip(b[band].iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "per-band parallel/serial bit mismatch at bin={bin} band={band} ch={ch}"
                    );
                }
            }
        }

        // Band isolation: only band 8 (8 kHz, ROOM_BANDS_HZ[8]) may see the
        // ceiling change.
        let mut sabotaged = geom.clone();
        let alpha = sabotaged.walls[5].absorption[8];
        sabotaged.walls[5].absorption[8] = (alpha * 1.10).min(0.99);
        let pert = raytrace_hoa_histogram_per_band(
            &sabotaged,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        );
        let mut band8_changed = false;
        for (bin, (a, b)) in base.iter().zip(&pert).enumerate() {
            for band in 0..ROOM_BAND_COUNT {
                if band == 8 {
                    if a[band]
                        .iter()
                        .zip(b[band].iter())
                        .any(|(&x, &y)| x.to_bits() != y.to_bits())
                    {
                        band8_changed = true;
                    }
                } else {
                    for (ch, (&x, &y)) in a[band].iter().zip(b[band].iter()).enumerate() {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "ceiling 8 kHz change leaked into bin={bin} band={band} ch={ch}"
                        );
                    }
                }
            }
        }
        assert!(
            band8_changed,
            "ceiling 8 kHz alpha change did not alter the 8 kHz per-band histogram"
        );
    }

    #[test]
    fn per_band_histogram_applies_band_centre_air_absorption() {
        // Uniform material isolates the molecular-air term: the ten bands see
        // identical reflection/scattering tables and identical ray paths, so the
        // only band-to-band difference in the recorded energy is ISO 9613-1 air
        // absorption evaluated at each band centre. A single broadband air
        // reference (the pre-ten-band behaviour) would leave W(16 kHz) ≈ W(32 Hz).
        let geom = RoomGeometry {
            name: "Uniform Air Test Room".to_string(),
            dims_m: [20.0, 15.0, 10.0],
            listener_m: [10.0, 7.5, 2.0],
            walls: [WallMaterial::uniform(0.05, 0.10); 6],
            bass_trap_admittance: 0.05,
            target_rt60_s: 1.0,
            targets: None,
            edges: Vec::new(),
        };
        geom.validate()
            .expect("uniform air-test room must validate");
        let atm = AtmosphereCfg::default();
        let src = [2.0, 7.5, 2.0];
        let rows =
            raytrace_hoa_histogram_per_band(&geom, &atm, src, 1_024, 32, 128, 0.0025, 0xA17_0B1u64);
        let w = |band: usize| rows.iter().map(|row| row[band][0]).sum::<f64>();
        let (w_low, w_high) = (w(0), w(ROOM_BAND_COUNT - 1));
        assert!(
            w_low > 1e-9 && w_high > 1e-9,
            "air-absorption test room recorded no energy: W(32 Hz)={w_low:e}, W(16 kHz)={w_high:e}"
        );
        let ratio = w_high / w_low;
        eprintln!(
            "uniform room W(16 kHz)/W(31.5 Hz) = {ratio:.4} (ISO 9613-1 at the band centres)"
        );
        assert!(
            ratio < 0.75,
            "16 kHz late energy is not attenuated relative to 31.5 Hz (ratio {ratio:.4}); \
             the per-band air reference is not wired"
        );
    }

    /// T30 from a per-band relative amplitude envelope, using the same ISO
    /// 3382 −5 … −35 dB regression as the Lundeby estimator
    /// ([`crate::room::decay::decay_time_between_levels`]), scaled to a 60 dB
    /// decay time. `None` when the envelope does not cover 30 dB (which is
    /// exactly what the old `0.15` floor caused).
    fn t30_from_amplitude_envelope(e_rel: &[f64], bin_dt_s: f64) -> Option<f64> {
        let peak = e_rel.iter().copied().fold(0.0_f64, f64::max);
        if peak <= 0.0 {
            return None;
        }
        let peak_idx = e_rel.iter().position(|&e| e == peak)?;
        let levels: Vec<f64> = e_rel[peak_idx..]
            .iter()
            .map(|&e| {
                if e > 0.0 {
                    20.0 * (e / peak).log10()
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        crate::room::decay::decay_time_between_levels(&levels, bin_dt_s, -5.0, -35.0)
    }

    /// The hybrid late tail must decay **once** (audit 1.2). The late-field-only
    /// EDC of a ControlRoom render (probe `late_l/late_r`, no FDTD layer) is fit
    /// with the ISO 3382 −5 … −35 dB regression.
    ///
    /// Measured on this fixture: before the fix the base carrier decayed at
    /// `target_rt60_s` on top of the per-band ray envelope and the tail lost
    /// 120 dB per target RT60 — **0.0805 s**. After flattening the carrier the
    /// tail decayed at the ray-traced band rate only — **0.1056 s** on the
    /// pre-R3-2 equal-band mix (velvet-only path 0.1014 s). R3-2's absolute
    /// band weights let the loud low-mid bands dominate the sum instead of
    /// every band starting at unit peak: on this fixture, with the calibrated
    /// ControlRoom absorption tables, the summed EDC measures **0.2474 s**
    /// against the 0.25 s target (the pre-calibration tables measured 0.1975 s;
    /// `ABRAS_SABOTAGE_RT60_PRESET=1` in `room_rt60_contract.rs` re-measures
    /// 0.1977 s today), with emitted per-band T30s spanning 0.194 s (16 kHz)
    /// to 0.399 s (31.5 Hz). The assertion therefore
    /// brackets the sum by the emitted band T30s and keeps an absolute window
    /// above the double-decay failure (0.0805 s) and below carrier dominance.
    #[test]
    fn hybrid_late_tail_decays_once_at_the_ray_band_rate() {
        let p = Stage0Probe::new();
        let src = [
            (p.geom.listener_m[0] + 0.6).clamp(0.25, p.geom.dims_m[0] - 0.25),
            (p.geom.listener_m[1] + 0.4).clamp(0.25, p.geom.dims_m[1] - 0.25),
            (p.geom.listener_m[2] + 0.2).clamp(0.25, p.geom.dims_m[2] - 0.25),
        ];
        let (_out, probe) = synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
            &p.geom,
            &p.atm,
            &p.decoder,
            &p.freqs,
            p.fs,
            0.001,
            src,
            None,
            None,
            0.0,
            true,
            RoomQuality::Preview,
            p.tail_duration_s,
            0x6736_4D45_0000_0001u64,
            &p.plan,
            None,
            false,
        );
        let n = 2 * (probe.late_l.len() - 1);
        let mut scratch = vec![Complex::ZERO; n];
        let mut irl = vec![0.0_f64; n];
        let mut irr = vec![0.0_f64; n];
        p.plan.irfft(&probe.late_l, &mut scratch, &mut irl);
        p.plan.irfft(&probe.late_r, &mut scratch, &mut irr);
        let pre = ((0.001 + 0.012) * p.fs).round() as usize;
        let mut e: Vec<f64> = (0..probe.tail_len)
            .map(|i| irl[pre + i] * irl[pre + i] + irr[pre + i] * irr[pre + i])
            .collect();
        let total: f64 = e.iter().sum();
        e.reverse();
        let mut acc = 0.0_f64;
        for v in &mut e {
            acc += *v;
            *v = acc;
        }
        e.reverse();
        let edc_db: Vec<f64> = e
            .iter()
            .map(|&v| 10.0 * (v / total.max(1e-300)).log10())
            .collect();
        let rt60 = crate::room::decay::decay_time_between_levels(&edc_db, 1.0 / p.fs, -5.0, -35.0)
            .expect("late-tail EDC must span 30 dB");
        eprintln!(
            "late-tail EDC RT60 = {rt60:.4} s (target {})",
            p.geom.target_rt60_s
        );
        // The emitted per-band EDC T30 (sum of that band's zone records). The
        // R3-2 absolute weights changed which bands dominate the summed EDC,
        // so the band slopes are the invariant the sum must fall between.
        let mut band_t30s: Vec<f64> = Vec::new();
        for band_idx in 0..ROOM_BAND_COUNT {
            let mut spec = vec![Complex::ZERO; probe.late_l.len()];
            let mut present = false;
            for rec in probe.bands.iter().filter(|r| r.band == band_idx) {
                present = true;
                for (acc, (&t, &sc)) in spec.iter_mut().zip(rec.tail_l.iter().zip(&rec.scale)) {
                    *acc = acc.add(t.scale(sc));
                }
            }
            if !present {
                continue;
            }
            let mut scratch_b = vec![Complex::ZERO; n];
            let mut ir_b = vec![0.0_f64; n];
            p.plan.irfft(&spec, &mut scratch_b, &mut ir_b);
            let mut eb: Vec<f64> = (0..probe.tail_len)
                .map(|i| ir_b[pre + i] * ir_b[pre + i])
                .collect();
            let total_b: f64 = eb.iter().sum();
            if total_b <= 0.0 {
                continue;
            }
            eb.reverse();
            let mut accb = 0.0_f64;
            for v in &mut eb {
                accb += *v;
                *v = accb;
            }
            eb.reverse();
            let edc_b: Vec<f64> = eb.iter().map(|&v| 10.0 * (v / total_b).log10()).collect();
            let t30_b =
                crate::room::decay::decay_time_between_levels(&edc_b, 1.0 / p.fs, -5.0, -35.0);
            if let Some(t) = t30_b {
                band_t30s.push(t);
            }
            eprintln!("band {band_idx}: emitted EDC T30 {t30_b:?} s");
        }
        assert!(
            band_t30s.len() >= 4,
            "too few emitted band T30s to bracket the tail: {band_t30s:?}"
        );
        let band_min = band_t30s.iter().copied().fold(f64::INFINITY, f64::min);
        let band_max = band_t30s.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            rt60 >= band_min - 0.01 && rt60 <= band_max + 0.01,
            "summed EDC T30 {rt60:.4} s is outside the emitted band T30s \
             [{band_min:.4}, {band_max:.4}] s: the tail is not a mix of its bands"
        );
        assert!(
            (0.14..=0.30).contains(&rt60),
            "late-tail RT60 {rt60:.4} s is outside [0.14, 0.30]: below the window the tail is \
             double-decaying (measured 0.0805 s before the audit-1.2 fix), above it the carrier \
             is contributing its own decay; the R3-2 absolute band mix measures 0.2474 s \
             against the 0.25 s target on this fixture with the calibrated tables \
             (0.1975 s before the ControlRoom absorption calibration)"
        );
    }

    /// Temporary calibration probe: render the ControlRoom late field with the
    /// per-band absorption multipliers in `ABRAS_RT60_MULT` (ten comma-separated
    /// values, default all `1.0`), and print the measured per-band emitted EDC
    /// T30s, the per-band ray maxima and the summed late-tail EDC RT60. Used to
    /// map absorption -> measured decay while calibrating the preset; not part of
    /// the gate.
    #[test]
    fn rt60_calibration_probe() {
        let parse = |s: &str| -> Vec<f64> {
            s.split(',')
                .map(|x| {
                    x.trim()
                        .parse::<f64>()
                        .expect("ABRAS_RT60_MULT values must be floats")
                })
                .collect()
        };
        let candidates: Vec<Vec<f64>> = match std::env::var("ABRAS_RT60_SWEEP") {
            Ok(s) => s.split(';').map(parse).collect(),
            Err(_) => vec![match std::env::var("ABRAS_RT60_MULT") {
                Ok(s) => parse(&s),
                Err(_) => vec![1.0; ROOM_BAND_COUNT],
            }],
        };
        for mult in candidates {
            assert_eq!(
                mult.len(),
                ROOM_BAND_COUNT,
                "ABRAS_RT60_MULT needs {ROOM_BAND_COUNT} comma-separated values"
            );
            let mut geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
            for wall in &mut geom.walls {
                for (b, &m) in mult.iter().enumerate() {
                    wall.absorption[b] = (wall.absorption[b] * m).clamp(0.01, 0.99);
                }
            }
            let (rt60, band_t30s, band_max_e) = measure_late_tail_edc(&geom);
            eprintln!("=== mult {mult:?}");
            eprintln!("band maxima {band_max_e:?}");
            for b in 0..ROOM_BAND_COUNT {
                eprintln!(
                    "band {b} ({} Hz): emitted EDC T30 {:?} s, max {:?}",
                    ROOM_BANDS_HZ[b], band_t30s[b], band_max_e[b]
                );
            }
            eprintln!("summed EDC RT60 {rt60:.4} s");
        }
    }

    /// The `hybrid_late_tail_decays_once_at_the_ray_band_rate` measurement as a
    /// reusable helper: the summed late-tail EDC RT60 (ISO 3382 −5…−35 dB
    /// regression scaled to 60 dB), the per-band emitted EDC T30s, and the
    /// per-band ray histogram maxima.
    fn measure_late_tail_edc(
        geom: &RoomGeometry,
    ) -> (f64, [Option<f64>; ROOM_BAND_COUNT], [f64; ROOM_BAND_COUNT]) {
        let p = Stage0Probe::with_geom(geom.clone());
        let src = [
            (p.geom.listener_m[0] + 0.6).clamp(0.25, p.geom.dims_m[0] - 0.25),
            (p.geom.listener_m[1] + 0.4).clamp(0.25, p.geom.dims_m[1] - 0.25),
            (p.geom.listener_m[2] + 0.2).clamp(0.25, p.geom.dims_m[2] - 0.25),
        ];
        let (_out, probe) = synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
            &p.geom,
            &p.atm,
            &p.decoder,
            &p.freqs,
            p.fs,
            0.001,
            src,
            None,
            None,
            0.0,
            true,
            RoomQuality::Preview,
            p.tail_duration_s,
            0x6736_4D45_0000_0001u64,
            &p.plan,
            None,
            false,
        );
        let n = 2 * (probe.late_l.len() - 1);
        let mut scratch = vec![Complex::ZERO; n];
        let mut irl = vec![0.0_f64; n];
        let mut irr = vec![0.0_f64; n];
        p.plan.irfft(&probe.late_l, &mut scratch, &mut irl);
        p.plan.irfft(&probe.late_r, &mut scratch, &mut irr);
        let pre = ((0.001 + 0.012) * p.fs).round() as usize;
        let mut e: Vec<f64> = (0..probe.tail_len)
            .map(|i| irl[pre + i] * irl[pre + i] + irr[pre + i] * irr[pre + i])
            .collect();
        let total: f64 = e.iter().sum();
        e.reverse();
        let mut acc = 0.0_f64;
        for v in &mut e {
            acc += *v;
            *v = acc;
        }
        e.reverse();
        let edc_db: Vec<f64> = e
            .iter()
            .map(|&v| 10.0 * (v / total.max(1e-300)).log10())
            .collect();
        let rt60 = crate::room::decay::decay_time_between_levels(&edc_db, 1.0 / p.fs, -5.0, -35.0)
            .expect("late-tail EDC must span 30 dB");
        let mut band_t30s: [Option<f64>; ROOM_BAND_COUNT] = [None; ROOM_BAND_COUNT];
        for (band_idx, band_t30) in band_t30s.iter_mut().enumerate() {
            let mut spec = vec![Complex::ZERO; probe.late_l.len()];
            let mut present = false;
            for rec in probe.bands.iter().filter(|r| r.band == band_idx) {
                present = true;
                for (acc, (&t, &sc)) in spec.iter_mut().zip(rec.tail_l.iter().zip(&rec.scale)) {
                    *acc = acc.add(t.scale(sc));
                }
            }
            if !present {
                continue;
            }
            let mut scratch_b = vec![Complex::ZERO; n];
            let mut ir_b = vec![0.0_f64; n];
            p.plan.irfft(&spec, &mut scratch_b, &mut ir_b);
            let mut eb: Vec<f64> = (0..probe.tail_len)
                .map(|i| ir_b[pre + i] * ir_b[pre + i])
                .collect();
            let total_b: f64 = eb.iter().sum();
            if total_b <= 0.0 {
                continue;
            }
            eb.reverse();
            let mut accb = 0.0_f64;
            for v in &mut eb {
                accb += *v;
                *v = accb;
            }
            eb.reverse();
            let edc_b: Vec<f64> = eb.iter().map(|&v| 10.0 * (v / total_b).log10()).collect();
            *band_t30 =
                crate::room::decay::decay_time_between_levels(&edc_b, 1.0 / p.fs, -5.0, -35.0);
        }
        (rt60, band_t30s, probe.band_max_e)
    }

    /// R3-3 acceptance: a 2.0 s hall (Vienna Musikverein shoebox) must keep
    /// enough IR that its late-field Schroeder EDC is integrated over the full
    /// decay, and the 1 kHz band's T30 must then measure the preset's own
    /// 2.0 s target.
    ///
    /// The IR length comes from the production selector
    /// [`crate::plus::long_room_n_ir`] and the tail from
    /// [`crate::plus::late_tail_duration_s`], so the test allocates exactly what
    /// [`crate::plus::KernelBank`] builds. The EDC is the mid octave band
    /// (`ROOM_BAND_MID`, 1 kHz) summed over that band's zone records — the same
    /// per-band signal the R3-2 envelope feeds, irfft'd and integrated.
    ///
    /// `ABRAS_SABOTAGE_IR_TRUNC=1` restores the historical `N_IR_THEATER`
    /// (32,768 samples, 0.667 s tail), which cuts a 2.0 s decay at about
    /// -20 dB: the observability gate fails before T30 is even attempted.
    #[test]
    fn musikverein_t30_stays_observable_inside_the_allocated_tail() {
        let fs = 48_000.0_f64;
        let geom = RoomGeometry::from_shoebox_preset(ShoeboxPreset::Musikverein);
        let target_rt60_s = geom.target_rt60_s;
        let n_ir = crate::plus::long_room_n_ir(target_rt60_s, fs, 1);
        let n_fft = 2 * n_ir;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let plan = FftPlan::new(n_fft);
        let tail_duration_s = crate::plus::late_tail_duration_s(n_ir, fs, 0.001);
        let src = geom
            .targets
            .as_ref()
            .and_then(|t| t.reference_source_m)
            .expect("Musikverein preset must carry its reference source");
        let (_out, probe) = synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
            &geom,
            &AtmosphereCfg::default(),
            &decoder,
            &freqs,
            fs,
            0.001,
            src,
            None,
            None,
            0.0,
            false,
            RoomQuality::Production,
            tail_duration_s,
            0x4D55_5349_4B00_0001,
            &plan,
            None,
            false,
        );

        // 1 kHz octave band: sum the band's zone records exactly as the tail does.
        let mut spec = vec![Complex::ZERO; probe.late_l.len()];
        let mut band_records = 0usize;
        for rec in probe.bands.iter().filter(|r| r.band == ROOM_BAND_MID) {
            band_records += 1;
            for (acc, (&t, &sc)) in spec.iter_mut().zip(rec.tail_l.iter().zip(&rec.scale)) {
                *acc = acc.add(t.scale(sc));
            }
        }
        assert!(
            band_records > 0,
            "no {ROOM_BAND_MID} band records in the Musikverein late field"
        );
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut ir = vec![0.0_f64; n_fft];
        plan.irfft(&spec, &mut scratch, &mut ir);

        let pre = ((0.001 + 0.012) * fs).round() as usize;
        let mut e: Vec<f64> = (0..probe.tail_len)
            .map(|i| ir[pre + i] * ir[pre + i])
            .collect();
        let total: f64 = e.iter().sum();
        assert!(total > 0.0, "Musikverein 1 kHz late band is silent");
        e.reverse();
        let mut acc = 0.0_f64;
        for v in &mut e {
            acc += *v;
            *v = acc;
        }
        e.reverse();
        let edc_db: Vec<f64> = e.iter().map(|&v| 10.0 * (v / total).log10()).collect();
        let last_db = *edc_db.last().expect("non-empty EDC");
        let tail_s = probe.tail_len as f64 / fs;
        let span_s = tail_s.min(probe.n_bins as f64 * 0.004);
        let t30 = crate::room::decay::decay_time_between_levels(&edc_db, 1.0 / fs, -5.0, -35.0);
        println!(
            "R3-3 Musikverein: target {target_rt60_s} s; n_ir {n_ir}; n_fft {n_fft}; \
             tail {tail_s:.3} s; analysis span {span_s:.3} s; n_bins {}; \
             {band_records} band records; EDC ends {last_db:.2} dB; T30 {t30:?} s",
            probe.n_bins
        );

        // Observability: a T30 accepted below (<= 2.2 s) needs the Schroeder
        // integral over the full decay, not just to its -35 dB point — an EDC
        // truncated at -35 dB biases the least-squares T30 short. The allocated
        // analysis span must cover 2.2 s. Truncation at the historical
        // `N_IR_THEATER` leaves 0.668 s and reds this gate before T30 is
        // trusted. The EDC's *last* value is not a usable gate: the synthesis
        // fades the final bins to the numeric floor, so it reads about -104 dB
        // even when the decay is truncated.
        let needed_tail_s = 2.2;
        assert!(
            span_s >= needed_tail_s,
            "decay not observable: analysis spans {span_s:.3} s (tail {tail_s:.3} s, \
             {} bins), before the -35 dB point of an accepted T30 <= 2.2 s at \
             {needed_tail_s:.3} s (n_ir {n_ir})",
            probe.n_bins
        );

        let t30 = t30.expect("observable EDC must span 30 dB");
        assert!(
            (1.8..=2.2).contains(&t30),
            "measured T30 {t30:.4} s is outside [1.8, 2.2] s for a {target_rt60_s} s hall"
        );
    }

    /// The envelope of a strongly absorbing band must keep its own decay: the
    /// pre-fix code divided every band by one global maximum and clamped the
    /// relative amplitude at `0.15` (−16.48 dB), at which point that band
    /// flat-lined and inherited `base_l`/`base_r`'s broadband rate.
    #[test]
    fn per_band_envelope_keeps_absorbing_band_decay_below_minus_16_5_db() {
        const BAND: usize = 5; // 1 kHz: wall absorption dominates, air is negligible.
        let mut walls = [WallMaterial::uniform(0.05, 0.50); 6];
        for w in &mut walls {
            w.absorption[BAND] = 0.30;
        }
        let geom = RoomGeometry {
            name: "One Absorbing Band".to_string(),
            dims_m: [6.0, 5.0, 3.0],
            listener_m: [2.6, 2.5, 1.25],
            walls,
            bass_trap_admittance: 0.16,
            target_rt60_s: 0.25,
            targets: None,
            edges: Vec::new(),
        };
        geom.validate()
            .expect("one-absorbing-band room must validate");
        let atm = AtmosphereCfg::default();
        let src = [4.3, 3.5, 1.3];
        let (n_rays, max_bounces, n_bins, bin_dt_s, seed) =
            (8_192usize, 128usize, 200usize, 0.004_f64, 0x0BA5_E5EDu64);
        let hist = raytrace_hoa_histogram_per_band(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        );
        let (envelopes, maxima) = band_relative_envelopes(&hist, n_bins);
        assert!(maxima[BAND] > 0.0, "absorbing band recorded no late energy");
        let e_rel = &envelopes[BAND];
        // Last non-zero sample, so a tail that simply ran out of rays cannot
        // masquerade as a deep decay.
        let min_positive = e_rel
            .iter()
            .copied()
            .filter(|&e| e > 0.0)
            .fold(f64::INFINITY, f64::min);
        let min_db = 20.0 * min_positive.log10();
        assert!(
            min_positive < 0.10,
            "band {BAND} envelope bottomed at {min_positive:.4} ({min_db:.1} dB); \
             the old global clamp pinned it at 0.15 (−16.48 dB)"
        );
        let target = geom.eyring_rt60_band(&atm, BAND);
        let t30 = t30_from_amplitude_envelope(e_rel, bin_dt_s).unwrap_or_else(|| {
            panic!(
                "band {BAND} envelope does not span the −5…−35 dB T30 window \
                 (min {min_positive:.4}); the decay floor is back"
            )
        });
        eprintln!(
            "absorbing band {} Hz: T30 = {t30:.4} s, Eyring target = {target:.4} s, \
             envelope min = {min_positive:.3e} ({min_db:.1} dB)",
            ROOM_BANDS_HZ[BAND]
        );
        assert!(
            (t30 / target - 1.0).abs() < 0.20,
            "absorbing band T30 = {t30:.4} s vs Eyring target {target:.4} s \
             (ratio {:.3})",
            t30 / target
        );
    }

    /// A band with no recorded energy must emit all zeros (0/0 handled by the
    /// `1e-12` numerical floor), and a single non-zero bin must keep its
    /// absolute ray amplitude with no NaN anywhere: the R3-2 envelope
    /// rescales the normalized shape by the band's own maximum, so a lone
    /// `||h||₂ = 5` bin emits exactly `5`, not the pre-fix `1`.
    #[test]
    fn band_amplitude_envelope_keeps_absolute_units_and_handles_empty_bands() {
        let empty = vec![[[0.0_f64; HOA_CH]; ROOM_BAND_COUNT]; 4];
        let (env, maxima) = band_amplitude_envelopes(&empty, 4);
        assert_eq!(maxima, [0.0_f64; ROOM_BAND_COUNT]);
        for band in &env {
            assert!(band.iter().all(|&e| e == 0.0), "empty band is not zero");
        }

        // Two bands with different absolute maxima: the emitted envelopes must
        // keep their 20*log10(5/0.5) = 20 dB ratio, not collapse to equal unit
        // peaks (the pre-R3-2 behavior, and the sabotage leg).
        let mut one = vec![[[0.0_f64; HOA_CH]; ROOM_BAND_COUNT]; 4];
        one[2][3][0] = 5.0;
        one[1][7][0] = 0.5;
        let (env, maxima) = band_amplitude_envelopes(&one, 4);
        assert_eq!(maxima[3], 5.0);
        assert_eq!(maxima[7], 0.5);
        assert_eq!(env[3][2], 5.0, "absolute ray amplitude was normalised away");
        assert_eq!(
            env[7][1], 0.5,
            "inter-band absolute level was normalised away"
        );
        assert_eq!(env[3][0], 0.0);
        for band in &env {
            assert!(band.iter().all(|e| e.is_finite()), "NaN in envelope");
        }
        // The pre-R3-2 normalized view of the same input starts at unit peak
        // for both bands.
        let (rel, _) = band_relative_envelopes(&one, 4);
        assert_eq!(rel[3][2], 1.0);
        assert_eq!(rel[7][1], 1.0);
    }

    /// Per-path air attenuation is owned by the ray reduction: one synthetic
    /// arrival at each of two distances must carry exactly the ISO 9613-1
    /// energy attenuation `10^(−α(f)·d/10)` at the band centre.
    #[test]
    fn ray_reduction_applies_iso9613_air_once_at_two_distances() {
        let atm = AtmosphereCfg::default();
        let c = atm.speed_of_sound_m_s();
        let band = 8; // 8 kHz: air absorption is large enough to measure.
        let f = ROOM_BANDS_HZ[band];
        let alpha = atm.alpha_db_per_m(f);
        let bin_dt_s = 0.01;
        let n_bins = 64usize;
        let mut w = Vec::new();
        for &d in &[5.0_f64, 40.0] {
            let per_ray = vec![vec![NativeArrival {
                delay_s: d / c,
                energy: 1.0,
                dir: [0.0, 0.0, 1.0],
            }]];
            let hist = reduce_native_arrivals_at(&per_ray, &atm, n_bins, bin_dt_s, f);
            let bin = (d / c / bin_dt_s) as usize;
            w.push(hist[bin][0]);
            let sh = eval_sh_order7(0.0, std::f64::consts::FRAC_PI_2);
            let want = sh[0] * 10.0_f64.powf(-alpha * d / 10.0);
            assert!(
                (hist[bin][0] / want - 1.0).abs() < 1e-12,
                "ISO 9613-1 at {d} m, band {band}: W = {:e}, analytic = {want:e} \
                 (α = {alpha:.6e} dB/m)",
                hist[bin][0]
            );
        }
        let want_ratio = 10.0_f64.powf(alpha * 35.0 / 10.0);
        let got_ratio = w[0] / w[1];
        eprintln!(
            "8 kHz ISO 9613-1 α = {alpha:.5e} dB/m: W(5 m)/W(40 m) = {got_ratio:.4} \
             (analytic {want_ratio:.4})"
        );
        assert!((got_ratio / want_ratio - 1.0).abs() < 1e-12);
    }

    /// The late-tail spectral shading must be high-pass only. The old
    /// `hp_air` vector multiplied it by a second ISO 9613-1 air gain over the
    /// zone mean distance (capped at 60 m), so every late arrival was attenuated
    /// twice. At 16 kHz / 60 m that omitted factor is large.
    #[test]
    fn late_tail_shading_has_no_second_air_factor() {
        let atm = AtmosphereCfg::default();
        let f_xover = 500.0;
        for f in [1_000.0_f64, 8_000.0, 16_000.0] {
            let x = f / f_xover;
            let want = x * x / (1.0 + x * x);
            let got = tail_highpass_shading(f, f_xover);
            assert!(
                (got - want).abs() < 1e-15,
                "shading at {f} Hz = {got}, high-pass = {want}"
            );
        }
        let air_60m = atm.air_gain_linear(16_000.0, 60.0);
        eprintln!(
            "16 kHz ISO 9613-1 air gain over 60 m = {air_60m:.4} (double-counted before the fix)"
        );
        assert!(
            air_60m < 0.75,
            "test premise: 16 kHz / 60 m air gain {air_60m:.4} must be a measurable factor"
        );
        let hp = tail_highpass_shading(16_000.0, f_xover);
        assert!(
            (hp - hp * air_60m).abs() > 1e-3,
            "re-adding the zone air factor must be detectable at 16 kHz"
        );
    }

    /// CPU ↔ CUDA ten-band envelope parity. The two Monte Carlo streams differ,
    /// so the envelopes agree statistically; the integer-indexed bin/band
    /// normalisation itself is exact and deterministic for identical input
    /// (checked first). The float tolerance is the smallest bound that covers
    /// the measured difference on this host (0.0287).
    #[cfg(all(test, feature = "cuda"))]
    #[test]
    fn per_band_cuda_envelope_parity_matches_native_at_measured_tolerance() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "per_band_cuda_envelope_parity_matches_native_at_measured_tolerance",
        ) else {
            return;
        };
        // Measured worst over the ten bands on this host: 0.0287 (band 7).
        const MAX_NORMALIZED_ENVELOPE_L1: f64 = 0.05;
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let src = [4.3, 3.5, 1.25];
        let (n_rays, max_bounces, n_bins, bin_dt_s, seed) =
            (16_384usize, 24usize, 128usize, 0.002_f64, 0xE17E_10BEu64);

        let cpu = raytrace_hoa_histogram_per_band(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        );
        let gpu = raytrace_hoa_histogram_per_band_on_cuda(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        )
        .unwrap_or_else(|e| panic!("per-band CUDA raytrace failed: {e}"));

        let (cpu_env, cpu_max) = band_relative_envelopes(&cpu, n_bins);
        let (gpu_env, gpu_max) = band_relative_envelopes(&gpu, n_bins);
        // Deterministic integer-indexed stages: identical input must reproduce
        // the envelopes and maxima bit-for-bit.
        let (again_env, again_max) = band_relative_envelopes(&cpu, n_bins);
        assert_eq!(cpu_max, again_max, "band maxima are not deterministic");
        assert_eq!(cpu_env, again_env, "envelopes are not deterministic");

        let mut worst_l1 = 0.0_f64;
        for band in 0..ROOM_BAND_COUNT {
            assert!(
                cpu_max[band] > 0.0 && gpu_max[band] > 0.0,
                "band {band} ({:.0} Hz) has no late W energy: cpu={:e}, gpu={:e}",
                ROOM_BANDS_HZ[band],
                cpu_max[band],
                gpu_max[band]
            );
            let l1: f64 = cpu_env[band]
                .iter()
                .zip(gpu_env[band].iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum::<f64>()
                / n_bins as f64;
            eprintln!(
                "band {band:2} ({:5.0} Hz): normalized-envelope L1 = {l1:.4}",
                ROOM_BANDS_HZ[band]
            );
            worst_l1 = worst_l1.max(l1);
        }
        eprintln!(
            "worst normalized-envelope L1 = {worst_l1:.4} (tol {MAX_NORMALIZED_ENVELOPE_L1})"
        );
        assert!(
            worst_l1 < MAX_NORMALIZED_ENVELOPE_L1,
            "native CPU vs GPU normalized band-envelope L1 = {worst_l1:.4} >= \
             {MAX_NORMALIZED_ENVELOPE_L1}"
        );
    }

    /// The per-band GPU stage must be genuinely GPU-resident: the
    /// `_with_cuda` wrapper dispatches the GPU-only kernel path, records
    /// `stage raytrace-hoa-bands: GPU` with no `CPU fallback`, and returns
    /// bit-identically what the direct GPU entry point returns. A host fallback
    /// would both record a fallback line and produce a statistically different
    /// native histogram, so neither can pass.
    #[cfg(all(test, feature = "cuda"))]
    #[test]
    fn per_band_gpu_stage_is_gpu_resident_and_records_no_fallback() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "per_band_gpu_stage_is_gpu_resident_and_records_no_fallback",
        ) else {
            return;
        };
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let src = [4.3, 3.5, 1.25];
        let (n_rays, max_bounces, n_bins, bin_dt_s, seed) =
            (4_096usize, 16usize, 32usize, 0.004_f64, 0x6D0B_11E5u64);

        let via_wrapper = raytrace_hoa_histogram_per_band_with_cuda(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
            true,
        );

        let report = crate::cuda_report::summary();
        let line = report
            .lines
            .iter()
            .find(|l| l.contains("stage raytrace-hoa-bands:"))
            .unwrap_or_else(|| {
                panic!(
                    "per-band GPU stage was not recorded at all: {:?}",
                    report.lines
                )
            });
        assert!(
            line.contains(": GPU ("),
            "per-band raytrace did not run on the GPU: {line}"
        );
        assert!(
            !line.contains("CPU fallback"),
            "per-band raytrace fell back to the CPU: {line}"
        );

        let direct = raytrace_hoa_histogram_per_band_on_cuda(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        )
        .unwrap_or_else(|e| panic!("direct per-band CUDA raytrace failed: {e}"));
        assert_eq!(
            via_wrapper, direct,
            "wrapper output is not bit-identical to the GPU-only entry point"
        );
        assert!(
            via_wrapper
                .iter()
                .any(|row| row.iter().any(|band| band.iter().any(|&x| x != 0.0))),
            "GPU per-band trace recorded no energy"
        );
    }

    /// Live GPU peer of the ten-band transport: one kernel launch per octave
    /// band, each with that band's wall tables and the same seed. The gate uses
    /// the same measured Monte Carlo bounds as the single-band CUDA gate.
    #[cfg(all(test, feature = "cuda"))]
    #[test]
    fn per_band_cuda_histogram_agrees_with_native_cpu_within_measured_tolerance() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "per_band_cuda_histogram_agrees_with_native_cpu_within_measured_tolerance",
        ) else {
            return;
        };
        const MAX_REL_W_TOTAL_TOL: f64 = 0.13;
        const MAX_BAND_L1_TOL: f64 = 0.13;
        const MAX_ORDER_L1_TOL: f64 = 0.18;
        const MAX_MEAN_T_DIFF_TOL: f64 = 0.0015;
        const N_BANDS: usize = 8;
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let src = [4.3, 3.5, 1.25];
        let (n_rays, max_bounces, n_bins, bin_dt_s, seed) =
            (65_536usize, 24usize, 128usize, 0.002_f64, 0xCAFE_BABEu64);

        let cpu = raytrace_hoa_histogram_per_band(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        );
        let gpu = raytrace_hoa_histogram_per_band_on_cuda(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        )
        .unwrap_or_else(|e| panic!("per-band CUDA raytrace failed: {e}"));

        let mut worst = HistAgreement::default();
        for band in 0..ROOM_BAND_COUNT {
            let cpu_band: Vec<[f64; HOA_CH]> = cpu.iter().map(|row| row[band]).collect();
            let gpu_band: Vec<[f64; HOA_CH]> = gpu.iter().map(|row| row[band]).collect();
            let w_cpu: f64 = cpu_band.iter().map(|row| row[0]).sum();
            let w_gpu: f64 = gpu_band.iter().map(|row| row[0]).sum();
            assert!(
                w_cpu > 1e-9 && w_gpu > 1e-9,
                "band {band} ({:.0} Hz) has no late W energy: cpu={w_cpu:e}, gpu={w_gpu:e}",
                ROOM_BANDS_HZ[band]
            );
            let m = histogram_agreement(&cpu_band, &gpu_band, N_BANDS, bin_dt_s);
            eprintln!(
                "band {band:2} ({:5.0} Hz): rel W = {:.4}, band L1 = {:.4}, order L1 = {:.4}, \
                 mean t |d| = {:.3} ms",
                ROOM_BANDS_HZ[band],
                m.rel_w_total,
                m.band_l1,
                m.order_l1,
                m.mean_t_diff_s * 1e3
            );
            worst.rel_w_total = worst.rel_w_total.max(m.rel_w_total);
            worst.band_l1 = worst.band_l1.max(m.band_l1);
            worst.order_l1 = worst.order_l1.max(m.order_l1);
            worst.mean_t_diff_s = worst.mean_t_diff_s.max(m.mean_t_diff_s);
            worst.max_abs_cell = worst.max_abs_cell.max(m.max_abs_cell.abs());
        }
        eprintln!(
            "per-band worst over {} bands: rel W = {:.4} (tol {MAX_REL_W_TOTAL_TOL}), band L1 = \
             {:.4} (tol {MAX_BAND_L1_TOL}), order L1 = {:.4} (tol {MAX_ORDER_L1_TOL}), mean t |d| \
             = {:.3} ms (tol {:.1} ms)",
            ROOM_BAND_COUNT,
            worst.rel_w_total,
            worst.band_l1,
            worst.order_l1,
            worst.mean_t_diff_s * 1e3,
            MAX_MEAN_T_DIFF_TOL * 1e3
        );
        assert!(
            worst.rel_w_total < MAX_REL_W_TOTAL_TOL,
            "native CPU vs GPU per-band W-energy rel diff = {:.4} >= {MAX_REL_W_TOTAL_TOL}",
            worst.rel_w_total
        );
        assert!(
            worst.band_l1 < MAX_BAND_L1_TOL,
            "native CPU vs GPU per-band temporal-envelope L1 = {:.4} >= {MAX_BAND_L1_TOL}",
            worst.band_l1
        );
        assert!(
            worst.order_l1 < MAX_ORDER_L1_TOL,
            "native CPU vs GPU per-band per-order power L1 = {:.4} >= {MAX_ORDER_L1_TOL}",
            worst.order_l1
        );
        assert!(
            worst.mean_t_diff_s < MAX_MEAN_T_DIFF_TOL,
            "native CPU vs GPU per-band mean arrival-time diff = {:.3} ms >= {:.1} ms",
            worst.mean_t_diff_s * 1e3,
            MAX_MEAN_T_DIFF_TOL * 1e3
        );
    }

    /// Every GPU band launch must be driven by its own wall tables: a
    /// single-band material change may alter only that band's histogram, and
    /// the other nine launches (same seed, same tables) must stay bit-identical.
    #[cfg(all(test, feature = "cuda"))]
    #[test]
    fn per_band_cuda_perturbation_isolates_the_changed_band() {
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "per_band_cuda_perturbation_isolates_the_changed_band",
        ) else {
            return;
        };
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let src = [4.3, 3.5, 1.25];
        let (n_rays, max_bounces, n_bins, bin_dt_s, seed) =
            (4_096usize, 16usize, 32usize, 0.004_f64, 0xBA9D_5EEDu64);
        let base = raytrace_hoa_histogram_per_band_on_cuda(
            &geom,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        )
        .unwrap_or_else(|e| panic!("base per-band CUDA raytrace failed: {e}"));
        let mut sabotaged = geom.clone();
        let alpha = sabotaged.walls[5].absorption[8];
        sabotaged.walls[5].absorption[8] = (alpha * 1.10).min(0.99);
        let pert = raytrace_hoa_histogram_per_band_on_cuda(
            &sabotaged,
            &atm,
            src,
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            seed,
        )
        .unwrap_or_else(|e| panic!("perturbed per-band CUDA raytrace failed: {e}"));

        let mut band8_changed = false;
        for (bin, (a, b)) in base.iter().zip(&pert).enumerate() {
            for band in 0..ROOM_BAND_COUNT {
                if band == 8 {
                    if a[band]
                        .iter()
                        .zip(b[band].iter())
                        .any(|(&x, &y)| x.to_bits() != y.to_bits())
                    {
                        band8_changed = true;
                    }
                } else {
                    for (ch, (&x, &y)) in a[band].iter().zip(b[band].iter()).enumerate() {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "GPU ceiling 8 kHz change leaked into bin={bin} band={band} ch={ch}"
                        );
                    }
                }
            }
        }
        assert!(
            band8_changed,
            "GPU ceiling 8 kHz alpha change did not alter the 8 kHz per-band histogram"
        );
    }

    // ------------------------------------------------------------------
    // Head-tracked late-field decode, GPU room shims, scene materials.
    // ------------------------------------------------------------------

    struct RoomProbe {
        geom: RoomGeometry,
        atm: AtmosphereCfg,
        decoder: MagLsDecoder,
        freqs: Vec<f64>,
        plan: FftPlan,
        fs: f64,
    }

    impl RoomProbe {
        fn new() -> Self {
            Self::with_n_fft(16_384)
        }

        fn with_n_fft(n_fft: usize) -> Self {
            let fs = 48_000.0_f64;
            let nb = n_fft / 2 + 1;
            let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
            let decoder = MagLsDecoder::build(
                &freqs,
                crate::scattering::SnowmanGeom::default(),
                2.0,
                343.0,
                true,
                0.35,
            );
            Self {
                geom: RoomGeometry::from_preset(RoomPreset::ControlRoom),
                atm: AtmosphereCfg::default(),
                decoder,
                freqs,
                plan: FftPlan::new(n_fft),
                fs,
            }
        }

        fn render(
            &self,
            head: Option<&crate::plus::HeadTrackedRoomDecoder>,
            use_cuda: bool,
            use_fdn_velvet: bool,
        ) -> (Vec<Complex>, Vec<Complex>) {
            synthesize_hybrid_room_reflections_with_cuda_and_head_tracking(
                &self.geom,
                &self.atm,
                &self.decoder,
                &self.freqs,
                self.fs,
                0.001,
                [4.3, 3.5, 1.25],
                None,
                None,
                0.0,
                use_fdn_velvet,
                RoomQuality::Preview,
                0.20,
                0x6736_4D45_0000_0001,
                &self.plan,
                head,
                use_cuda,
            )
        }
    }

    fn max_abs_diff(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs()))
            .fold(0.0_f64, f64::max)
    }

    /// A static identity pose must reproduce the untracked render: the identity
    /// Wigner-D assembly is numerically (not bit-) identical at zero angles.
    #[test]
    fn head_tracked_room_identity_pose_matches_untracked_render() {
        let probe = RoomProbe::new();
        let (base_l, base_r) = probe.render(None, false, true);
        let tracked = crate::plus::HeadTrackedRoomDecoder::new(probe.decoder.clone());
        let (id_l, id_r) = probe.render(Some(&tracked), false, true);
        let dl = max_abs_diff(&base_l, &id_l);
        let dr = max_abs_diff(&base_r, &id_r);
        eprintln!(
            "head-tracked identity pose: max|L-L0|={dl:e}, max|R-R0|={dr:e} over {} bins",
            base_l.len()
        );
        assert_eq!(tracked.pose(), crate::tracking::Pose::ZERO);
        assert!(
            dl < 1e-12 && dr < 1e-12,
            "identity pose changed the render: L={dl:e} R={dr:e}"
        );
    }

    /// A synthesis grid too short for the 144 ms tail floor must validate the
    /// clamp bounds instead of panicking. `n_fft/fs - pre_delay_s - 0.02 <
    /// 0.144` for `n_fft < 7,920` at 48 kHz; 4,096 is a reachable `FftPlan`
    /// size below that line (the unguarded `f64::clamp(0.144, upper)` panics
    /// here), and 8,192 is the smallest in-repo grid, clearing by ~5.7 ms.
    #[test]
    fn short_synthesis_grid_validates_tail_bounds_instead_of_panicking() {
        for n_fft in [4_096usize, 8_192] {
            let probe = RoomProbe::with_n_fft(n_fft);
            let (l, r) = probe.render(None, false, true);
            assert_eq!(l.len(), n_fft / 2 + 1, "{n_fft}-point L spectrum length");
            assert_eq!(r.len(), n_fft / 2 + 1, "{n_fft}-point R spectrum length");
            for (ear, spec) in [("L", &l), ("R", &r)] {
                assert!(
                    spec.iter().all(|c| c.re.is_finite() && c.im.is_finite()),
                    "{n_fft}-point grid produced a non-finite {ear} bin"
                );
            }
        }
    }

    /// A 45-degree yaw must move the ear spectra, and the sign of the pose must
    /// matter: `+45` and `-45` cannot be the same render (a pose-ignoring or
    /// sign-erasing implementation fails this test).
    #[test]
    fn head_tracked_room_yaw_moves_ears_and_negated_pose_is_not_symmetric() {
        let probe = RoomProbe::new();
        let mut tracked = crate::plus::HeadTrackedRoomDecoder::new(probe.decoder.clone());
        let (id_l, id_r) = probe.render(Some(&tracked), false, true);

        tracked.set_pose(crate::tracking::Pose {
            yaw_deg: 45.0,
            ..crate::tracking::Pose::ZERO
        });
        let (yaw_l, yaw_r) = probe.render(Some(&tracked), false, true);
        let dl = max_abs_diff(&id_l, &yaw_l);
        let dr = max_abs_diff(&id_r, &yaw_r);
        assert!(
            dl > 1e-6 && dr > 1e-6,
            "+45 deg yaw did not change the ear spectra: L={dl:e} R={dr:e}"
        );

        tracked.set_pose(crate::tracking::Pose {
            yaw_deg: -45.0,
            ..crate::tracking::Pose::ZERO
        });
        let (neg_l, _) = probe.render(Some(&tracked), false, true);
        let mirror = max_abs_diff(&yaw_l, &neg_l);
        assert!(
            mirror > 1e-6,
            "+45 and -45 deg yaw produced the same left spectrum (diff {mirror:e}); \
             the pose sign is not applied"
        );

        // A rotation must change the *shape* of the ear spectrum, not merely
        // scale it: project the yawed spectrum onto the identity spectrum and
        // require a non-trivial relative residual. (The late field is close to
        // isotropic, so total per-ear energy is nearly rotation-invariant and
        // is deliberately not the discriminator; a pose-ignoring or pure-gain
        // implementation gives ~1e-15 residual.) R3-2's absolute band weights
        // changed the spectrum mix and measured 3.19e-4 (L) / 5.28e-4 (R)
        // here, so the floor is 1e-4: three orders above pure-gain noise and
        // below the measured rotation residual.
        let shape_residual = |base: &[Complex], rotated: &[Complex]| -> f64 {
            let num: f64 = base
                .iter()
                .zip(rotated)
                .map(|(b, r)| b.re * r.re + b.im * r.im)
                .sum();
            let den: f64 = base.iter().map(|c| c.norm_sq()).sum::<f64>().max(1e-300);
            let alpha = num / den;
            let resid: f64 = rotated
                .iter()
                .zip(base)
                .map(|(r, b)| {
                    let dr = r.re - alpha * b.re;
                    let di = r.im - alpha * b.im;
                    dr * dr + di * di
                })
                .sum();
            let tot: f64 = rotated.iter().map(|c| c.norm_sq()).sum::<f64>().max(1e-300);
            (resid / tot).sqrt()
        };
        let shape_l = shape_residual(&id_l, &yaw_l);
        let shape_r = shape_residual(&id_r, &yaw_r);
        eprintln!(
            "head-tracked yaw 45 deg: max|L-L0|={dl:e}, max|R-R0|={dr:e}, \
             max|L(+45)-L(-45)|={mirror:e}, spectral-shape residual L={shape_l:e} R={shape_r:e}"
        );
        assert!(
            shape_l > 1e-4 && shape_r > 1e-4,
            "yaw only rescaled the ear spectra: shape residual L={shape_l:e} R={shape_r:e}"
        );
    }

    // ------------------------------------------------------------------
    // Stage 0: live-pose HOA late-bus measurement (design note §5).
    // ------------------------------------------------------------------

    /// LFE slot index, aliased from the public bus order (`plus.rs`), so the probe
    /// and the renderer cannot disagree about which slot is excluded.
    const STAGE0_LFE: usize = crate::plus::LATE_BUS_LFE_SLOT;

    /// Stage 0 bank-accurate probe: `n_synth = 2 * N_IR_ROOM = 32768` (`plus.rs:957-960`),
    /// 48 kHz, `PlusCfg::default()` preview quality and velvet-only tails, and the bank's
    /// `tail_duration_s = N_IR_ROOM/fs - PRE_DELAY_S - 0.015`.
    struct Stage0Probe {
        geom: RoomGeometry,
        atm: AtmosphereCfg,
        decoder: MagLsDecoder,
        freqs: Vec<f64>,
        plan: FftPlan,
        fs: f64,
        tail_duration_s: f64,
    }

    impl Stage0Probe {
        fn new() -> Self {
            let fs = 48_000.0_f64;
            let n_fft = 32_768usize;
            let nb = n_fft / 2 + 1;
            let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
            let decoder = MagLsDecoder::build(
                &freqs,
                crate::scattering::SnowmanGeom::default(),
                2.0,
                343.0,
                true,
                0.35,
            );
            Self {
                geom: RoomGeometry::from_preset(RoomPreset::ControlRoom),
                atm: AtmosphereCfg::default(),
                decoder,
                freqs,
                plan: FftPlan::new(n_fft),
                fs,
                tail_duration_s: 16_384.0 / fs - 0.001 - 0.015,
            }
        }

        /// Same probe grid/plan as [`Self::new`] but on a caller-supplied room
        /// geometry (calibration sweeps).
        fn with_geom(geom: RoomGeometry) -> Self {
            let mut p = Self::new();
            p.geom = geom;
            p
        }

        /// The 17 speaker positions the bank actually renders, in bus order: the
        /// public [`crate::plus::late_bus_speaker_positions`] recipe, so the probe
        /// and the renderer share one source of truth.
        fn sources(&self) -> Vec<[f64; 3]> {
            crate::plus::late_bus_speaker_positions(&self.geom, &crate::plus::PlusCfg::default())
                .to_vec()
        }

        fn render_probe(
            &self,
            src: [f64; 3],
            head: Option<&crate::plus::HeadTrackedRoomDecoder>,
            seed: u64,
        ) -> ((Vec<Complex>, Vec<Complex>), HybridRoomLateFieldProbe) {
            synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
                &self.geom,
                &self.atm,
                &self.decoder,
                &self.freqs,
                self.fs,
                0.001,
                src,
                None,
                None,
                0.0,
                false,
                RoomQuality::Preview,
                self.tail_duration_s,
                seed,
                &self.plan,
                head,
                false,
            )
        }
    }

    /// Stage 0 schedule constants, now produced by [`LateBusSchedule::room_48k`].
    const STAGE0_HEAD_PARTS: usize = ROOM_LATE_BUS_HEAD_PARTS;
    const STAGE0_TAIL_PARTS: usize = ROOM_LATE_BUS_TAIL_PARTS;

    fn stage0_schedule() -> LateBusSchedule {
        LateBusSchedule::room_48k()
    }

    /// Resident filter stride for one `(ear, i)` group.
    fn stage0_group_stride(sched: &LateBusSchedule) -> usize {
        sched.group_stride()
    }

    /// Compact partition schedule for fast fold/cache tests: `head_parts` x 256
    /// taps then `tail_parts` x 2,048 taps. The production schedule is
    /// [`LateBusSchedule::room_48k`]; this one only exercises the fold algebra.
    fn compact_schedule(head_parts: usize, tail_parts: usize) -> LateBusSchedule {
        let mut offsets = Vec::new();
        let mut blocks = Vec::new();
        let mut bins = Vec::new();
        for p in 0..head_parts {
            offsets.push(p * 256);
            blocks.push(256);
            bins.push(257);
        }
        for p in 0..tail_parts {
            offsets.push(head_parts * 256 + p * 2_048);
            blocks.push(2_048);
            bins.push(2_049);
        }
        let mut total_bins = 0;
        let mut bin_offsets = Vec::new();
        let mut term_pbase = Vec::new();
        for &n in &bins {
            bin_offsets.push(total_bins);
            term_pbase.push(total_bins * ROOM_LATE_BUS_CHANNELS);
            total_bins += n;
        }
        LateBusSchedule {
            parts: offsets.len(),
            total_bins,
            offsets,
            blocks,
            bins,
            bin_offsets,
            term_pbase,
        }
    }

    /// Synthetic late-field probe for fast fold tests: one `(zone, band)` record
    /// whose `late_l/late_r` are the production decode of that record, so the
    /// fold's ZERO equivalence check is a real algebraic check.
    fn synthetic_late_probe(
        decoder: &MagLsDecoder,
        nb: usize,
        phase: f64,
    ) -> HybridRoomLateFieldProbe {
        let mut tail_l = vec![Complex::ZERO; nb];
        let mut tail_r = vec![Complex::ZERO; nb];
        let mut scale = vec![0.0_f64; nb];
        for k in 0..nb {
            let f = k as f64 / nb as f64;
            tail_l[k] = Complex::new(1.0 + f, 0.25 * (phase + f).sin());
            tail_r[k] = Complex::new(0.75 + 0.5 * f, 0.2 * (phase * 1.3 + f).cos());
            // Sparse zeros exercise the `scale == 0` skip in the fold.
            scale[k] = if k % 7 == 3 {
                0.0
            } else {
                0.01 + 0.02 * ((k * 37 % 101) as f64 / 101.0)
            };
        }
        let mut sh = [0.0_f64; HOA_CH];
        for (i, s) in sh.iter_mut().enumerate() {
            *s = ((i * 13 + 3) as f64).sin() * 0.1;
        }
        sh[0] += 0.5;
        let (hl, hr) = decoder.decode_sh_spectrum(&sh);
        let mut late_l = vec![Complex::ZERO; nb];
        let mut late_r = vec![Complex::ZERO; nb];
        for k in 0..nb {
            if scale[k] != 0.0 {
                late_l[k] = tail_l[k].mul(hl[k]).scale(scale[k]);
                late_r[k] = tail_r[k].mul(hr[k]).scale(scale[k]);
            }
        }
        HybridRoomLateFieldProbe {
            bands: vec![LateFieldBand {
                zone: 0,
                band: 0,
                sh,
                tail_l,
                tail_r,
                scale,
            }],
            late_l,
            late_r,
            band_max_e: [0.0; ROOM_BAND_COUNT],
            n_bins: 4,
            tail_len: 0,
        }
    }

    /// Serializes the cache tests; the filter cache is process-global.
    fn late_bus_cache_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Reorder the room.rs ingest table `[ear][ch][hoa][part][bin]` into phase-b's
    /// resident `[ear][hoa][part][ch][bin]` (group stride `17 * total_bins`). This is the
    /// one-off build-time reorder `LateHoaBusFilters` performs.
    fn stage0_reorder_to_resident(ingest: &[Complex], sched: &LateBusSchedule) -> Vec<Complex> {
        let group = stage0_group_stride(sched);
        assert_eq!(ingest.len(), 2 * HOA_CH * group);
        let mut resident = vec![Complex::ZERO; ingest.len()];
        for e in 0..2 {
            for ch in 0..17 {
                for i in 0..HOA_CH {
                    for p in 0..sched.parts {
                        let bins = sched.bins[p];
                        let src =
                            ((e * 17 + ch) * HOA_CH + i) * sched.total_bins + sched.bin_offsets[p];
                        let dst = (e * HOA_CH + i) * group + sched.term_pbase[p] + ch * bins;
                        resident[dst..dst + bins].copy_from_slice(&ingest[src..src + bins]);
                    }
                }
            }
        }
        resident
    }

    /// CPU model of one 8-hop bus block matching `pose_bus.cu`: one head launch per hop
    /// over all 8 head partitions, one tail launch over the 7 tail partitions on the last
    /// hop, and one decode per launch. Y is transient per level. Returns seconds for the
    /// block and complex MACs.
    fn stage0_cpu_block_bench(
        resident: &[Complex],
        decoder: &MagLsDecoder,
        sched: &LateBusSchedule,
    ) -> (f64, u64) {
        const CH: usize = 17;
        let group = stage0_group_stride(sched);
        let head_bins = sched.bins[0];
        let tail_bins = sched.bins[STAGE0_HEAD_PARTS];
        assert_eq!(head_bins, 257);
        assert_eq!(tail_bins, 2049);
        let mut x_head_parts = Vec::with_capacity(STAGE0_HEAD_PARTS);
        for p in 0..STAGE0_HEAD_PARTS {
            let mut x = vec![Complex::ZERO; CH * head_bins];
            for ch in 0..CH {
                for k in 0..head_bins {
                    let t = (p * CH * head_bins + ch * head_bins + k) as f64;
                    x[ch * head_bins + k] = Complex::new((t * 0.618).sin(), (t * 1.414).cos());
                }
            }
            x_head_parts.push(x);
        }
        let mut x_tail_parts = Vec::with_capacity(STAGE0_TAIL_PARTS);
        for p in 0..STAGE0_TAIL_PARTS {
            let mut x = vec![Complex::ZERO; CH * tail_bins];
            for ch in 0..CH {
                for k in 0..tail_bins {
                    let t = (p * CH * tail_bins + ch * tail_bins + k) as f64;
                    x[ch * tail_bins + k] = Complex::new((t * 0.707).sin(), (t * 1.732).cos());
                }
            }
            x_tail_parts.push(x);
        }
        // Decoder rows on each partition FFT grid: head bin k is synthesis bin 64k,
        // tail bin b is synthesis bin 8b (32,768 / 512 and 32,768 / 4,096).
        let mut dec_head = vec![Complex::ZERO; 2 * HOA_CH * head_bins];
        let mut dec_tail = vec![Complex::ZERO; 2 * HOA_CH * tail_bins];
        for e in 0..2 {
            let dec = if e == 0 {
                &decoder.dec_l
            } else {
                &decoder.dec_r
            };
            for i in 0..HOA_CH {
                for k in 0..head_bins {
                    dec_head[(e * HOA_CH + i) * head_bins + k] = dec[64 * k][i];
                }
                for k in 0..tail_bins {
                    dec_tail[(e * HOA_CH + i) * tail_bins + k] = dec[8 * k][i];
                }
            }
        }
        // Kernel contraction order: one thread per (g, k), p outer then ch, then one
        // decode pass per ear over the HOA index ascending (`pose_bus.cu`).
        #[allow(clippy::too_many_arguments)]
        fn run_level(
            resident: &[Complex],
            sched: &LateBusSchedule,
            group: usize,
            parts: &[usize],
            x_parts: &[Vec<Complex>],
            dec: &[Complex],
            bins: usize,
            y: &mut [Complex],
            out: &mut [Complex],
        ) -> u64 {
            debug_assert_eq!(parts.len(), x_parts.len());
            for g in 0..2 * HOA_CH {
                let gbase = g * group;
                for k in 0..bins {
                    let mut acc = Complex::ZERO;
                    for (local, &p) in parts.iter().enumerate() {
                        let x = &x_parts[local];
                        let hbase = gbase + sched.term_pbase[p];
                        for ch in 0..CH {
                            acc = acc.add(x[ch * bins + k].mul(resident[hbase + ch * bins + k]));
                        }
                    }
                    y[g * bins + k] = acc;
                }
            }
            for e in 0..2 {
                out[e * bins..(e + 1) * bins].fill(Complex::ZERO);
            }
            for e in 0..2 {
                for i in 0..HOA_CH {
                    let base = (e * HOA_CH + i) * bins;
                    for k in 0..bins {
                        out[e * bins + k] = out[e * bins + k].add(y[base + k].mul(dec[base + k]));
                    }
                }
            }
            ((parts.len() * CH + 1) * bins * 2 * HOA_CH) as u64
        }
        let head_parts: Vec<usize> = (0..STAGE0_HEAD_PARTS).collect();
        let tail_parts: Vec<usize> = (STAGE0_HEAD_PARTS..sched.parts).collect();
        let mut y = vec![Complex::ZERO; 2 * HOA_CH * tail_bins.max(head_bins)];
        let mut out = vec![Complex::ZERO; 2 * tail_bins];
        let mut macs = 0u64;
        let mut sink = 0.0_f64;
        let t0 = std::time::Instant::now();
        for _hop in 0..8 {
            macs += run_level(
                resident,
                sched,
                group,
                &head_parts,
                &x_head_parts,
                &dec_head,
                head_bins,
                &mut y,
                &mut out,
            );
            sink += out[0].re;
        }
        macs += run_level(
            resident,
            sched,
            group,
            &tail_parts,
            &x_tail_parts,
            &dec_tail,
            tail_bins,
            &mut y,
            &mut out,
        );
        sink += out[0].re;
        let secs = t0.elapsed().as_secs_f64();
        std::hint::black_box(sink);
        (secs, macs)
    }

    #[test]
    fn stage0_bus_layout_matches_phase_b_contract() {
        let sched = stage0_schedule();
        assert_eq!(sched.parts, 15);
        assert_eq!(sched.total_bins, 16_399);
        assert_eq!(sched.offsets[0], 0);
        assert_eq!(sched.offsets[STAGE0_HEAD_PARTS], 2_048);
        assert_eq!(sched.offsets[14], 14_336);
        // 624-sample placement + 15,616-sample tail ends at 16,240, i.e. 1,904 samples
        // into the final 2,048-tap partition (144 trailing zeros).
        assert_eq!(sched.offsets[14] + 1_904, 16_240);
        assert_eq!(sched.bin_offsets[0], 0);
        assert_eq!(sched.bin_offsets[STAGE0_HEAD_PARTS], 8 * 257);
        assert_eq!(sched.bin_offsets[14], 8 * 257 + 6 * 2_049);
        assert_eq!(sched.bin_offsets[14] + 2_049, 16_399);
        assert_eq!(sched.term_pbase[0], 0);
        assert_eq!(sched.term_pbase[STAGE0_HEAD_PARTS], 8 * 257 * 17);
        assert_eq!(sched.term_pbase[14], (8 * 257 + 6 * 2_049) * 17);
        let group = stage0_group_stride(&sched);
        assert_eq!(group, 278_783);
        let resident_bytes = 2 * HOA_CH * group * std::mem::size_of::<Complex>();
        assert_eq!(resident_bytes, 570_947_584, "spectra resident size");
        let time_bytes = 2 * HOA_CH * 17 * 16_384 * std::mem::size_of::<f64>();
        assert_eq!(time_bytes, 285_212_672, "time-domain filter size");
    }

    /// Fast fold check on a compact schedule: the promoted production fold must
    /// reproduce the bake at ZERO and emit an energetic (non-degenerate) filter
    /// set. `ABRAS_SABOTAGE_LATE_BUS_FOLD=1` zeroes the emitted blocks, so the
    /// `peak_ingest` assertion is the sabotage discriminator.
    #[test]
    fn late_bus_fold_reproduces_the_bake_and_emits_energy() {
        let fs = 48_000.0_f64;
        let n_fft = 4_096usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let sched = compact_schedule(2, 1);
        assert_eq!(sched.taps(), 2_560);
        assert!(n_fft >= sched.taps());
        let probe = synthetic_late_probe(&decoder, nb, 0.3);
        let synth_plan = FftPlan::new(n_fft);
        let plan512 = FftPlan::new(512);
        let plan4096 = FftPlan::new(4_096);
        let mut ingest = vec![Complex::ZERO; 2 * HOA_CH * sched.group_stride()];
        let check = room_late_bus_fold_source(
            &probe,
            &decoder,
            nb,
            &sched,
            &synth_plan,
            &plan512,
            &plan4096,
            &mut ingest,
            0,
        );
        assert!(
            check.rel_l2[0] <= 1e-12 && check.rel_l2[1] <= 1e-12,
            "folded ZERO output diverged from the bake: {:?}",
            check.rel_l2
        );
        assert!(
            check.partition_roundtrip <= 1e-12,
            "partition rfft/irfft roundtrip {:.3e}",
            check.partition_roundtrip
        );
        assert!(check.peak_h.is_finite() && check.peak_h > 0.0);
        assert!(
            check.peak_ingest > 0.0,
            "fold emitted a degenerate filter set: peak_ingest {:.3e}",
            check.peak_ingest
        );
    }

    /// R3-2 "Also" item: the late-bus constructor must carry `use_fdn_velvet`
    /// into the probe render and the cache key. For each flag value, render
    /// channel 0 independently with that flag and fold it with
    /// [`room_late_bus_fold_source`] (which compares the fold to the bake at
    /// ZERO); the constructor's channel-0 ingest must equal that independent
    /// fold bit-for-bit. The two constructions must also produce different
    /// fingerprints and different probes, so the flag is not dead code.
    ///
    /// `ABRAS_SABOTAGE_VELVET_FLAG=1` hardcodes `false` in the constructor, so
    /// the `true` leg folds a velvet-only set while its bake renders the
    /// FDN+velvet carrier: the ingest comparison jumps and the test reds.
    #[test]
    fn velvet_flag_reaches_the_late_bus_filters_and_their_cache_key() {
        let _guard = late_bus_cache_test_lock();
        room_late_bus_cache_reset();
        let fs = 48_000.0_f64;
        let n_fft = 8_192usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let sched = compact_schedule(2, 1);
        assert_eq!(sched.taps(), 2_560);
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let sources: Vec<[f64; 3]> = (0..ROOM_LATE_BUS_CHANNELS)
            .map(|ch| {
                [
                    (geom.listener_m[0] + 0.6 + 0.02 * ch as f64)
                        .clamp(0.25, geom.dims_m[0] - 0.25),
                    geom.listener_m[1],
                    geom.listener_m[2],
                ]
            })
            .collect();
        let seeds = late_bus_seeds();
        let tail_duration_s = 0.144_f64;
        let synth_plan = FftPlan::new(n_fft);
        let plan512 = FftPlan::new(512);
        let plan4096 = FftPlan::new(4_096);
        let ch = 0usize;
        let mut legs = Vec::new();
        for flag in [false, true] {
            room_late_bus_cache_reset();
            let (filters, status) = room_late_bus_filters_with_velvet(
                &geom,
                &atm,
                &decoder,
                &freqs,
                fs,
                0.001,
                RoomQuality::Preview,
                tail_duration_s,
                flag,
                &sources,
                &seeds,
                &sched,
            );
            assert_eq!(status, RoomLateBusCacheStatus::Miss);
            let (_out, probe) =
                synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
                    &geom,
                    &atm,
                    &decoder,
                    &freqs,
                    fs,
                    0.001,
                    sources[ch],
                    None,
                    None,
                    0.0,
                    flag,
                    RoomQuality::Preview,
                    tail_duration_s,
                    seeds[ch],
                    &synth_plan,
                    None,
                    false,
                );
            let mut local = vec![Complex::ZERO; 2 * HOA_CH * sched.group_stride()];
            let check = room_late_bus_fold_source(
                &probe,
                &decoder,
                nb,
                &sched,
                &synth_plan,
                &plan512,
                &plan4096,
                &mut local,
                ch,
            );
            assert!(
                check.rel_l2[0] <= 1e-12 && check.rel_l2[1] <= 1e-12,
                "flag {flag}: independent fold diverged from its bake: {:?}",
                check.rel_l2
            );
            // The constructor's channel-0 block must equal this fold; if the
            // constructor rendered with a different carrier, it does not.
            for e in 0..2 {
                let base = (e * ROOM_LATE_BUS_CHANNELS + ch) * HOA_CH * sched.total_bins;
                let (mut num, mut den) = (0.0_f64, 0.0_f64);
                for i in 0..HOA_CH * sched.total_bins {
                    let d = filters.ingest()[base + i].add(local[base + i].scale(-1.0));
                    num += d.norm_sq();
                    den += filters.ingest()[base + i].norm_sq();
                }
                let rel = (num / den.max(1e-300)).sqrt();
                assert!(
                    rel <= 1e-12,
                    "flag {flag} ear {e}: constructor ingest != independent fold \
                     (rel_l2 {rel:.3e}); use_fdn_velvet did not reach the probe render"
                );
            }
            legs.push((flag, filters.fingerprint(), probe));
        }
        assert_ne!(
            legs[0].1, legs[1].1,
            "use_fdn_velvet did not enter the late-bus cache key"
        );
        let (mut num, mut den) = (0.0_f64, 0.0_f64);
        for (x, y) in legs[0].2.late_l.iter().zip(&legs[1].2.late_l) {
            num += x.add(y.scale(-1.0)).norm_sq();
            den += x.norm_sq();
        }
        let rel = (num / den.max(1e-300)).sqrt();
        assert!(
            rel > 0.01,
            "use_fdn_velvet did not change the rendered late field: rel difference {rel:.3e}"
        );
    }

    /// Frozen option-(i) fold contract (2026-11-30): feed `ch` uses speaker
    /// slot `ch` before [`STAGE0_LFE`] and `ch + 1` after it, with seed
    /// `0x6736_4D45_0000_0001 + slot * 0x9E37_79B9`. The expected array was
    /// computed independently with `python3` (wrapping u64 arithmetic) before
    /// this test was written; `ABRAS_SABOTAGE_LATE_BUS_SEEDS=1` reds it.
    #[test]
    fn late_bus_seeds_match_the_frozen_formula() {
        const EXPECTED: [u64; ROOM_LATE_BUS_CHANNELS] = [
            0x6736_4D45_0000_0001,
            0x6736_4D45_9E37_79BA,
            0x6736_4D46_3C6E_F373,
            0x6736_4D47_78DD_E6E5,
            0x6736_4D48_1715_609E,
            0x6736_4D48_B54C_DA57,
            0x6736_4D49_5384_5410,
            0x6736_4D49_F1BB_CDC9,
            0x6736_4D4A_8FF3_4782,
            0x6736_4D4B_2E2A_C13B,
            0x6736_4D4B_CC62_3AF4,
            0x6736_4D4C_6A99_B4AD,
            0x6736_4D4D_08D1_2E66,
            0x6736_4D4D_A708_A81F,
            0x6736_4D4E_4540_21D8,
            0x6736_4D4E_E377_9B91,
            0x6736_4D4F_81AF_154A,
        ];
        assert_eq!(late_bus_seeds(), EXPECTED);
        // The LFE slot is skipped, not renumbered away: the three feeds before
        // the slot and the fourteen after it straddle a hole in the stride.
        assert_eq!(
            late_bus_seeds()[STAGE0_LFE],
            0x6736_4D45_0000_0001_u64 + (STAGE0_LFE as u64 + 1) * 0x9E37_79B9
        );
        assert_ne!(
            late_bus_seeds()[STAGE0_LFE],
            0x6736_4D45_0000_0001_u64 + STAGE0_LFE as u64 * 0x9E37_79B9,
            "the LFE slot must not be numbered"
        );
    }

    /// The frozen seeds assume the `plus.rs` late-bus order is the full speaker
    /// bank in ascending slot order with exactly the LFE slot removed. This test
    /// names `plus.rs` when that assumption drifts: a reorder or renumbering
    /// there changes [`crate::plus::LATE_BUS_SLOT_ORDER`] (and, through the
    /// derivation in [`late_bus_seeds`], the seed of every moved feed), so it
    /// must be resolved by deliberately re-freezing the seed contract — never by
    /// letting the bit-exact late-bus filters move on their own.
    #[test]
    fn late_bus_seed_slots_match_the_frozen_plus_order() {
        let lfe = crate::plus::LATE_BUS_LFE_SLOT;
        let expected: Vec<usize> = (0..=ROOM_LATE_BUS_CHANNELS)
            .filter(|&slot| slot != lfe)
            .collect();
        assert_eq!(
            crate::plus::LATE_BUS_SLOT_ORDER.as_slice(),
            expected.as_slice(),
            "plus.rs LATE_BUS_SLOT_ORDER is no longer the frozen late-bus order \
             (ascending slots with the LFE slot {lfe} removed); room.rs derives every \
             late-bus seed from it"
        );
    }

    /// Every `ABRAS_SABOTAGE_*` leg in this file must accept only an explicit
    /// affirmative. A gate or profiling matrix that exports every sabotage flag
    /// as `0` (or an empty string) must leave the bit-exact production paths
    /// untouched. The predicate is pure so the semantics are testable without
    /// mutating the process environment the concurrent tests share (the real
    /// reads are `OnceLock`s, so one process only ever observes its first
    /// value per flag).
    #[test]
    fn sabotage_flags_require_an_explicit_affirmative() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(
                !sabotage_flag_enabled(value),
                "sabotage flag value {value:?} must not enable the leg"
            );
        }
        for value in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_enabled(value),
                "sabotage flag value {value:?} must enable the leg"
            );
        }
    }

    /// Every child GPU probe must consult the CUDA test policy before it
    /// renders. The failure mode is only observable in a child that cannot get
    /// a CUDA runtime: the render errors (or records CPU stages) before the
    /// policy can name the test and `ABRAS_REQUIRE_CUDA_TESTS`. Producing that
    /// child needs a CUDA-less host, which the test machine is not, so the
    /// invariant is pinned on the probe source order: inside each `PROBE_ENV`
    /// branch the `shared_cuda_runtime_or_skip` call must precede the render
    /// entry point. Moving the policy call below the render turns this red.
    #[test]
    fn child_gpu_probes_consult_the_cuda_policy_before_rendering() {
        let src = include_str!("room.rs");
        for (marker, render) in [
            (
                "const PROBE_ENV: &str = \"ABRAS_ROOM_STAGE_PROBE\";",
                "RoomProbe::new()",
            ),
            (
                "const PROBE_ENV: &str = \"ABRAS_FDTD_GPU_PROBE\";",
                "fdtd_gpu_parity_probe();",
            ),
            (
                "const PROBE_ENV: &str = \"ABRAS_FDTD_UNIFORM_GPU_PROBE\";",
                "fdtd_uniform_gpu_parity_probe();",
            ),
        ] {
            let start = src
                .find(marker)
                .unwrap_or_else(|| panic!("missing probe marker {marker}"));
            let head: String = src[start..].chars().take(2_048).collect();
            let policy = head
                .find("shared_cuda_runtime_or_skip")
                .unwrap_or_else(|| panic!("{marker}: no policy call near the child branch"));
            let call = head
                .find(render)
                .unwrap_or_else(|| panic!("{marker}: no {render} near the child branch"));
            assert!(
                policy < call,
                "{marker}: the CUDA policy must run before {render} in the child probe"
            );
        }
    }

    /// The construction cache is keyed on the room JSON, decoder, schedule,
    /// source layout, seeds and render recipe: identical inputs hit and rebuild
    /// bit-identically; a different room JSON misses and changes the fingerprint.
    #[test]
    fn late_bus_filters_are_deterministic_and_cached_by_room_json() {
        let _guard = late_bus_cache_test_lock();
        room_late_bus_cache_reset();
        let fs = 48_000.0_f64;
        let n_fft = 1_024usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let sched = compact_schedule(4, 0);
        assert_eq!(sched.taps(), n_fft);
        let probe = synthetic_late_probe(&decoder, nb, 0.3);
        let probes = vec![probe; ROOM_LATE_BUS_CHANNELS];
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let sources: Vec<[f64; 3]> = (0..ROOM_LATE_BUS_CHANNELS)
            .map(|ch| [0.5 + 0.1 * ch as f64, 0.7, 0.9])
            .collect();
        let seeds: Vec<u64> = (0..ROOM_LATE_BUS_CHANNELS as u64)
            .map(|ch| 0x6736_4D45_0000_0100u64 + ch)
            .collect();
        let build = || {
            room_late_bus_filters_from_probes(
                &geom,
                &atm,
                &decoder,
                fs,
                0.001,
                RoomQuality::Preview,
                0.144,
                false,
                &sources,
                &seeds,
                &probes,
                &sched,
            )
        };

        let (first, status) = build();
        assert_eq!(status, RoomLateBusCacheStatus::Miss);
        assert_eq!(first.renders(), ROOM_LATE_BUS_CHANNELS);
        let (hit, status) = build();
        assert_eq!(status, RoomLateBusCacheStatus::Hit);
        assert!(std::sync::Arc::ptr_eq(&first, &hit));

        room_late_bus_cache_reset();
        let (rebuilt, status) = build();
        assert_eq!(status, RoomLateBusCacheStatus::Miss);
        assert_eq!(first.fingerprint(), rebuilt.fingerprint());
        assert_eq!(first.ingest().len(), rebuilt.ingest().len());
        for (k, (a, b)) in first.ingest().iter().zip(rebuilt.ingest()).enumerate() {
            assert_eq!(a.re.to_bits(), b.re.to_bits(), "rebuilt real bin {k}");
            assert_eq!(a.im.to_bits(), b.im.to_bits(), "rebuilt imag bin {k}");
        }

        let mut other = geom.clone();
        other.name.push_str(" (variant)");
        let (variant, status) = room_late_bus_filters_from_probes(
            &other,
            &atm,
            &decoder,
            fs,
            0.001,
            RoomQuality::Preview,
            0.144,
            false,
            &sources,
            &seeds,
            &probes,
            &sched,
        );
        assert_eq!(status, RoomLateBusCacheStatus::Miss);
        assert_ne!(
            variant.fingerprint(),
            first.fingerprint(),
            "room JSON change did not change the cache fingerprint"
        );
    }

    /// The construction cache keeps the key, never the ingest: the production
    /// set (544.50 MiB) lives exactly as long as a consumer's `Arc`, so
    /// `run.rs`'s `drop(room_filters)` before the reordered copy is a real
    /// release. On this 1,024-point grid the payload is 34.13 MiB.
    /// `ABRAS_SABOTAGE_LATE_BUS_CACHE_RETAIN=1` restores the old strong handle
    /// and reds this test.
    #[test]
    fn late_bus_cache_releases_filters_once_the_consumer_drops_them() {
        let _guard = late_bus_cache_test_lock();
        room_late_bus_cache_reset();
        let fs = 48_000.0_f64;
        let n_fft = 1_024usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let sched = compact_schedule(4, 0);
        assert_eq!(sched.taps(), n_fft);
        assert_eq!(sched.total_bins, 4 * 257);
        let probes = vec![synthetic_late_probe(&decoder, nb, 0.3); ROOM_LATE_BUS_CHANNELS];
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let sources: Vec<[f64; 3]> = (0..ROOM_LATE_BUS_CHANNELS)
            .map(|ch| [0.5 + 0.1 * ch as f64, 0.7, 0.9])
            .collect();
        let seeds: Vec<u64> = (0..ROOM_LATE_BUS_CHANNELS as u64)
            .map(|ch| 0x6736_4D45_0000_0200u64 + ch)
            .collect();
        let build = || {
            room_late_bus_filters_from_probes(
                &geom,
                &atm,
                &decoder,
                fs,
                0.001,
                RoomQuality::Preview,
                0.144,
                false,
                &sources,
                &seeds,
                &probes,
                &sched,
            )
        };

        let (first, status) = build();
        assert_eq!(status, RoomLateBusCacheStatus::Miss);
        // 2 ears x 64 HOA x 17 feeds x 1,028 bins x 16 B = 35,790,848 B.
        assert_eq!(first.ingest_bytes(), 35_790_848);

        // A live consumer still gets the hit and the same allocation.
        let (same, status) = build();
        assert_eq!(status, RoomLateBusCacheStatus::Hit);
        assert!(std::sync::Arc::ptr_eq(&first, &same));
        drop(same);

        // The cache itself must not be a strong owner of the ingest.
        assert_eq!(
            room_late_bus_cache_retained_bytes(),
            0,
            "the cache retained folded filters (budget {ROOM_LATE_BUS_CACHE_BUDGET_BYTES} B)"
        );
        assert_eq!(
            std::sync::Arc::strong_count(&first),
            1,
            "the cache must not own the ingest; only this test's Arc remains"
        );
        let weak = std::sync::Arc::downgrade(&first);
        drop(first);
        assert!(
            weak.upgrade().is_none(),
            "the filter set outlived every consumer; the cache kept it alive"
        );

        // With no consumer left, an identical construction must rebuild.
        let (rebuilt, status) = build();
        assert_eq!(status, RoomLateBusCacheStatus::Miss);
        assert_eq!(rebuilt.ingest_bytes(), 35_790_848);
    }

    /// Stage 0 construction measurement on the control-room preset: build the
    /// production filter set end to end (17 full room renders + fold) and then
    /// prove the warm cache hit does no work. Run in release with
    /// `cargo test --release -p abras-core --lib late_bus_filters_control_room -- --ignored --nocapture`.
    #[test]
    #[ignore = "Stage 0 construction measurement: 17 renders at 32,768 + 1.4e9-MAC fold; run in release"]
    fn late_bus_filters_control_room_construction_measured() {
        use std::time::Instant;

        let _guard = late_bus_cache_test_lock();
        room_late_bus_cache_reset();
        let probe = Stage0Probe::new();
        let sources = probe.sources();
        assert_eq!(sources.len(), ROOM_LATE_BUS_CHANNELS);
        let seeds = late_bus_seeds();
        let schedule = LateBusSchedule::room_48k();

        let t0 = Instant::now();
        let (filters, status) = room_late_bus_filters(
            &probe.geom,
            &probe.atm,
            &probe.decoder,
            &probe.freqs,
            probe.fs,
            0.001,
            RoomQuality::Preview,
            probe.tail_duration_s,
            &sources,
            &seeds,
            &schedule,
        );
        let build_s = t0.elapsed().as_secs_f64();
        assert_eq!(status, RoomLateBusCacheStatus::Miss);
        assert_eq!(filters.renders(), ROOM_LATE_BUS_CHANNELS);
        let peak = filters
            .ingest()
            .iter()
            .map(|c| c.re.abs().max(c.im.abs()))
            .fold(0.0_f64, f64::max);
        assert!(peak.is_finite() && peak > 0.0);
        eprintln!(
            "late-bus construction (control room): {:.2} s wall, {} room renders, \
             {:.1} MiB ingest, peak {:.3e}, fingerprint {:016x}, room sha {}",
            build_s,
            filters.renders(),
            std::mem::size_of_val(filters.ingest()) as f64 / (1024.0 * 1024.0),
            peak,
            filters.fingerprint(),
            filters.cache_key().room_json_sha
        );

        let t1 = Instant::now();
        let (hit, status) = room_late_bus_filters(
            &probe.geom,
            &probe.atm,
            &probe.decoder,
            &probe.freqs,
            probe.fs,
            0.001,
            RoomQuality::Preview,
            probe.tail_duration_s,
            &sources,
            &seeds,
            &schedule,
        );
        let hit_s = t1.elapsed().as_secs_f64();
        assert_eq!(status, RoomLateBusCacheStatus::Hit);
        assert!(std::sync::Arc::ptr_eq(&filters, &hit));
        eprintln!("late-bus cache hit: {hit_s:.3} s wall (no room renders)");
    }

    /// The probe argument must not perturb the synthesis path: bit-identical output.
    #[test]
    fn late_field_probe_is_bit_identical_to_production_path() {
        let fs = 48_000.0_f64;
        // The synthesis clamp needs `n_fft/fs - pre_delay - 0.02 >= 0.144`.
        let n_fft = 8_192usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let plan = FftPlan::new(n_fft);
        let src = [
            (geom.listener_m[0] + 0.6).clamp(0.25, geom.dims_m[0] - 0.25),
            (geom.listener_m[1] + 0.4).clamp(0.25, geom.dims_m[1] - 0.25),
            (geom.listener_m[2] + 0.2).clamp(0.25, geom.dims_m[2] - 0.25),
        ];
        let seed = 0x6736_4D45_0000_0001u64;
        let tail_duration_s = 0.144;
        let prod = synthesize_hybrid_room_reflections_with_cuda_and_head_tracking(
            &geom,
            &atm,
            &decoder,
            &freqs,
            fs,
            0.001,
            src,
            None,
            None,
            0.0,
            false,
            RoomQuality::Preview,
            tail_duration_s,
            seed,
            &plan,
            None,
            false,
        );
        let (probed, probe) = synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
            &geom,
            &atm,
            &decoder,
            &freqs,
            fs,
            0.001,
            src,
            None,
            None,
            0.0,
            false,
            RoomQuality::Preview,
            tail_duration_s,
            seed,
            &plan,
            None,
            false,
        );
        assert_eq!(probe.n_bins, 36, "4 ms histogram bins over 0.144 s");
        assert_eq!(probe.tail_len, 6_912);
        assert_eq!(prod.0.len(), probed.0.len());
        assert_eq!(prod.1.len(), probed.1.len());
        for k in 0..prod.0.len() {
            assert_eq!(
                prod.0[k].re.to_bits(),
                probed.0[k].re.to_bits(),
                "left bin {k} real"
            );
            assert_eq!(
                prod.0[k].im.to_bits(),
                probed.0[k].im.to_bits(),
                "left bin {k} imag"
            );
            assert_eq!(
                prod.1[k].re.to_bits(),
                probed.1[k].re.to_bits(),
                "right bin {k} real"
            );
            assert_eq!(
                prod.1[k].im.to_bits(),
                probed.1[k].im.to_bits(),
                "right bin {k} imag"
            );
        }
    }

    /// Stage 1: the extracted plan must reproduce the late layer at ZERO. A bed speaker
    /// and a height speaker cover the two bank shapes; perturbing one `sh` component must
    /// change the output, so the plan records are load-bearing rather than a copy of the
    /// result.
    #[test]
    fn late_field_plan_injection_is_bit_identical_at_zero_for_bed_and_height() {
        let fs = 48_000.0_f64;
        let n_fft = 8_192usize;
        let nb = n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * fs / n_fft as f64).collect();
        let decoder = MagLsDecoder::build(
            &freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let atm = AtmosphereCfg::default();
        let fft_plan = FftPlan::new(n_fft);
        let seed = 0x6736_4D45_0000_0002u64;
        let tail_duration_s = 0.144;
        let render_with = |src: [f64; 3], late_plan: &LateFieldPlan| {
            synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_with_late_plan(
                &geom,
                &atm,
                &decoder,
                &freqs,
                fs,
                0.001,
                src,
                None,
                None,
                0.0,
                false,
                RoomQuality::Preview,
                tail_duration_s,
                seed,
                &fft_plan,
                None,
                false,
                late_plan,
            )
        };
        for (name, az_deg, el_deg) in [
            ("bed FL", 30.0_f64, 0.0_f64),
            ("height TFL", 45.0_f64, 45.0_f64),
        ] {
            let rel = crate::scattering::sph_to_cart(az_deg, el_deg, 2.0);
            let src = [
                (geom.listener_m[0] + rel[0]).clamp(0.25, geom.dims_m[0] - 0.25),
                (geom.listener_m[1] + rel[1]).clamp(0.25, geom.dims_m[1] - 0.25),
                (geom.listener_m[2] + rel[2]).clamp(0.25, geom.dims_m[2] - 0.25),
            ];
            let (base, probe) =
                synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
                    &geom,
                    &atm,
                    &decoder,
                    &freqs,
                    fs,
                    0.001,
                    src,
                    None,
                    None,
                    0.0,
                    false,
                    RoomQuality::Preview,
                    tail_duration_s,
                    seed,
                    &fft_plan,
                    None,
                    false,
                );
            assert!(!probe.bands.is_empty(), "{name}: no late bands to plan");
            let late_plan = LateFieldPlan::from_probe(&probe);
            let injected = render_with(src, &late_plan);
            for k in 0..nb {
                assert_eq!(
                    base.0[k].re.to_bits(),
                    injected.0[k].re.to_bits(),
                    "{name}: left real bin {k}"
                );
                assert_eq!(
                    base.0[k].im.to_bits(),
                    injected.0[k].im.to_bits(),
                    "{name}: left imag bin {k}"
                );
                assert_eq!(
                    base.1[k].re.to_bits(),
                    injected.1[k].re.to_bits(),
                    "{name}: right real bin {k}"
                );
                assert_eq!(
                    base.1[k].im.to_bits(),
                    injected.1[k].im.to_bits(),
                    "{name}: right imag bin {k}"
                );
            }
            let mut bad = late_plan.clone();
            bad.bands[0].sh[0] += 1e-3;
            let sabotaged = render_with(src, &bad);
            let mut differs = false;
            for k in 0..nb {
                if base.0[k].re.to_bits() != sabotaged.0[k].re.to_bits()
                    || base.0[k].im.to_bits() != sabotaged.0[k].im.to_bits()
                    || base.1[k].re.to_bits() != sabotaged.1[k].re.to_bits()
                    || base.1[k].im.to_bits() != sabotaged.1[k].im.to_bits()
                {
                    differs = true;
                    break;
                }
            }
            assert!(
                differs,
                "{name}: perturbing sh[0] left the output bit-identical"
            );
        }
    }

    /// Fold the probe late field into `H_e,i` at the sampled synthesis bins, using the
    /// same expression order as `room_late_bus_fold_source` and `LateFieldPlan`.
    fn fold_h_at_bins(
        probe: &HybridRoomLateFieldProbe,
        ear: usize,
        synth_bins: &[usize],
    ) -> Vec<[Complex; HOA_CH]> {
        let mut h = vec![[Complex::ZERO; HOA_CH]; synth_bins.len()];
        for band in &probe.bands {
            let tail = if ear == 0 { &band.tail_l } else { &band.tail_r };
            for (bi, &k) in synth_bins.iter().enumerate() {
                let scale = band.scale[k];
                if scale == 0.0 {
                    continue;
                }
                for (i, out) in h[bi].iter_mut().enumerate() {
                    let sh = band.sh[i];
                    if sh != 0.0 {
                        *out = out.add(tail[k].scale(sh * scale));
                    }
                }
            }
        }
        h
    }

    /// Bit hash of a resident filter bank; pose updates must leave it unchanged.
    fn decode_bank_hash(bank: &[Complex]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for c in bank {
            c.re.to_bits().hash(&mut hasher);
            c.im.to_bits().hash(&mut hasher);
        }
        hasher.finish()
    }

    /// Rotation cross-check for the §4 decoder contract, through the first-class
    /// [`room_decode_grids_for_pose`] API. The API's head grid (257 bins = synthesis bin
    /// `64k`) and tail grid (2,049 bins = synthesis bin `8b`) contracted in `pose_bus.cu`
    /// order (`sum_i H_i * D'_i`, `i` ascending) must match a star-operator bake that
    /// rotates each band's `sh` by the same `R` before decoding. Also checks (a)
    /// `Pose::ZERO` is bit-identical to the unrotated rows and (b) a pose update leaves a
    /// resident filter bank held alongside untouched. This is the algebra Stage 2's
    /// "rotation observable at nonzero pose" consumes; FDL hop mechanics are phase-b's.
    #[test]
    #[ignore = "decoder-contract measurement: 32,768-grid probe + 16,385-bin MagLS build; run in release"]
    fn rotation_cross_check_decoder_grids_match_star_bake_at_nonzero_pose() {
        let probe = Stage0Probe::new();
        assert_eq!(probe.freqs.len(), 16_385);
        let src = probe.sources()[0];
        let (_spec, snapshot) = probe.render_probe(src, None, 0x6736_4D45_0000_0003);
        assert!(!snapshot.bands.is_empty(), "no late bands in the probe");

        let pose = crate::tracking::Pose {
            x_cm: 0.0,
            y_cm: 0.0,
            z_cm: 0.0,
            yaw_deg: 30.0,
            pitch_deg: -12.0,
            roll_deg: 7.0,
        };
        let rotation = crate::tracking::RotationPlan::from_pose(pose);
        let rotated_sh: Vec<[f64; HOA_CH]> = snapshot
            .bands
            .iter()
            .map(|band| rotation.rotation().apply(&band.sh))
            .collect();
        let grids = room_decode_grids_for_pose(&probe.decoder, pose);
        let unrotated = room_decode_grids_for_pose(&probe.decoder, crate::tracking::Pose::ZERO);

        // §4 grids on the 32,768 synthesis grid.
        let head_bins: Vec<usize> = (0..ROOM_HEAD_GRID_BINS).map(|k| 64 * k).collect();
        let tail_bins: Vec<usize> = (0..ROOM_TAIL_GRID_BINS).map(|b| 8 * b).collect();
        assert_eq!(head_bins[256], 16_384, "head grid last synthesis bin");
        assert_eq!(tail_bins[2_048], 16_384, "tail grid last synthesis bin");

        // (a) `Pose::ZERO` is bit-identical to the unrotated synthesis rows the fold
        // emitter samples.
        for ear in 0..2 {
            let dec = if ear == 0 {
                &probe.decoder.dec_l
            } else {
                &probe.decoder.dec_r
            };
            for i in 0..HOA_CH {
                for k in 0..ROOM_HEAD_GRID_BINS {
                    let want = dec[64 * k][i];
                    let idx = (ear * HOA_CH + i) * ROOM_HEAD_GRID_BINS + k;
                    assert_eq!(
                        unrotated.head_re[idx].to_bits(),
                        want.re.to_bits(),
                        "ZERO head grid real mismatch at ear {ear} i {i} bin {k}"
                    );
                    assert_eq!(
                        unrotated.head_im[idx].to_bits(),
                        want.im.to_bits(),
                        "ZERO head grid imag mismatch at ear {ear} i {i} bin {k}"
                    );
                }
                for b in 0..ROOM_TAIL_GRID_BINS {
                    let want = dec[8 * b][i];
                    let idx = (ear * HOA_CH + i) * ROOM_TAIL_GRID_BINS + b;
                    assert_eq!(
                        unrotated.tail_re[idx].to_bits(),
                        want.re.to_bits(),
                        "ZERO tail grid real mismatch at ear {ear} i {i} bin {b}"
                    );
                    assert_eq!(
                        unrotated.tail_im[idx].to_bits(),
                        want.im.to_bits(),
                        "ZERO tail grid imag mismatch at ear {ear} i {i} bin {b}"
                    );
                }
            }
        }

        let mut max_rel = 0.0_f64;
        let mut min_skip_rel = f64::INFINITY;
        type GridDef<'a> = (
            &'a str,
            &'a [usize],
            &'a [f64],
            &'a [f64],
            &'a [f64],
            &'a [f64],
            usize,
        );
        let grid_defs: [GridDef; 2] = [
            (
                "head",
                &head_bins,
                &grids.head_re,
                &grids.head_im,
                &unrotated.head_re,
                &unrotated.head_im,
                ROOM_HEAD_GRID_BINS,
            ),
            (
                "tail",
                &tail_bins,
                &grids.tail_re,
                &grids.tail_im,
                &unrotated.tail_re,
                &unrotated.tail_im,
                ROOM_TAIL_GRID_BINS,
            ),
        ];
        for (grid, bins, rot_re, rot_im, un_re, un_im, bins_n) in grid_defs {
            for ear in 0..2 {
                let dec = if ear == 0 {
                    &probe.decoder.dec_l
                } else {
                    &probe.decoder.dec_r
                };
                let h = fold_h_at_bins(&snapshot, ear, bins);
                let (mut num, mut num_skip, mut den) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (bi, &k) in bins.iter().enumerate() {
                    // Bus contraction: Y_i = H_i, then decode `sum_i Y_i * D'_i`
                    // (`pose_bus.cu` decode order, `i` ascending).
                    let (mut bus, mut bus_skip) = (Complex::ZERO, Complex::ZERO);
                    for (i, hi) in h[bi].iter().enumerate() {
                        let idx = ear * HOA_CH * bins_n + i * bins_n + bi;
                        bus = bus.add(hi.mul(Complex::new(rot_re[idx], rot_im[idx])));
                        bus_skip = bus_skip.add(hi.mul(Complex::new(un_re[idx], un_im[idx])));
                    }
                    // Star-operator bake: rotate `sh` per band, decode unrotated rows.
                    let mut star = Complex::ZERO;
                    for (band_idx, band) in snapshot.bands.iter().enumerate() {
                        let scale = band.scale[k];
                        if scale == 0.0 {
                            continue;
                        }
                        let tail = if ear == 0 { &band.tail_l } else { &band.tail_r };
                        let sh = &rotated_sh[band_idx];
                        let mut hl = Complex::ZERO;
                        for (i, d) in dec[k].iter().enumerate() {
                            let y = sh[i];
                            if y != 0.0 {
                                hl = hl.add(d.scale(y));
                            }
                        }
                        star = star.add(tail[k].mul(hl).scale(scale));
                    }
                    num += bus.add(star.scale(-1.0)).norm_sq();
                    num_skip += bus_skip.add(star.scale(-1.0)).norm_sq();
                    den += star.norm_sq();
                }
                let rel = (num / den.max(1e-300)).sqrt();
                let skip_rel = (num_skip / den.max(1e-300)).sqrt();
                max_rel = max_rel.max(rel);
                min_skip_rel = min_skip_rel.min(skip_rel);
                eprintln!(
                    "rotation cross-check {grid} ear {ear}: rel_l2 {rel:.3e}, \
                     rotation-skipped rel_l2 {skip_rel:.3e}"
                );
            }
        }
        eprintln!(
            "rotation cross-check: max rel_l2 {max_rel:.3e}, min rotation-skipped rel_l2 \
             {min_skip_rel:.3e}"
        );
        assert!(
            max_rel <= 1e-12,
            "rotated decoder bus vs star-operator bake: max rel L2 {max_rel:.3e} > 1e-12"
        );
        assert!(
            min_skip_rel > 1e-3,
            "skipping the rotation still matched the bake ({min_skip_rel:.3e}): check is vacuous"
        );

        // (b) A pose update changes only the decoder grids: a resident filter bank held
        // alongside is byte-identical before and after.
        let sched = stage0_schedule();
        let group = stage0_group_stride(&sched);
        let mut ingest = vec![Complex::ZERO; 2 * HOA_CH * group];
        let synth_plan = FftPlan::new(32_768);
        let plan512 = FftPlan::new(512);
        let plan4096 = FftPlan::new(4_096);
        let folded = room_late_bus_fold_source(
            &snapshot,
            &probe.decoder,
            probe.freqs.len(),
            &sched,
            &synth_plan,
            &plan512,
            &plan4096,
            &mut ingest,
            0,
        );
        assert!(
            folded.rel_l2[0] <= 1e-12 && folded.rel_l2[1] <= 1e-12,
            "fold against the bake diverged while building the resident bank: {:?}",
            folded.rel_l2
        );
        let resident = stage0_reorder_to_resident(&ingest, &sched);
        drop(ingest);
        let bank_hash = decode_bank_hash(&resident);
        let _ = room_decode_grids_for_pose(&probe.decoder, pose);
        let _ = room_decode_grids_for_pose(
            &probe.decoder,
            crate::tracking::Pose {
                yaw_deg: -80.0,
                ..crate::tracking::Pose::ZERO
            },
        );
        assert_eq!(
            decode_bank_hash(&resident),
            bank_hash,
            "pose update touched the resident filter bank"
        );
        eprintln!(
            "rotation cross-check: resident bank untouched (hash {bank_hash:016x}, \
             {} complex values)",
            resident.len()
        );
    }

    /// Stage 0 measurement: fold all 17 bank speakers into the World-Space NUPOLA
    /// resident layout, prove ZERO-pose equivalence against the bake, and record memory
    /// and CPU cost. Run with
    /// `cargo test --release -p abras-core --lib stage0_fold -- --ignored --nocapture`.
    #[test]
    #[ignore = "Stage 0 measurement: 17 full renders + 1.4e9-MAC fold; run in release"]
    fn stage0_fold_equivalence_memory_and_cpu_hop_cost() {
        use std::time::Instant;

        let probe = Stage0Probe::new();
        let nb = probe.freqs.len();
        assert_eq!(nb, 16_385);
        let sched = stage0_schedule();
        let group = stage0_group_stride(&sched);
        let resident_bytes = 2 * HOA_CH * group * std::mem::size_of::<Complex>();
        let mut ingest = vec![Complex::ZERO; 2 * HOA_CH * group];
        let synth_plan = FftPlan::new(32_768);
        let plan512 = FftPlan::new(512);
        let plan4096 = FftPlan::new(4_096);
        let sources = probe.sources();
        assert_eq!(sources.len(), 17);
        let mut render_s = 0.0_f64;
        let mut fold_s = 0.0_f64;
        let mut max_rel_l2 = 0.0_f64;
        let mut max_roundtrip = 0.0_f64;
        let mut min_peak_h = f64::INFINITY;
        let seeds = late_bus_seeds();
        for (ch, &src) in sources.iter().enumerate() {
            let seed = seeds[ch];
            let t0 = Instant::now();
            let (_spectra, room_probe) = probe.render_probe(src, None, seed);
            render_s += t0.elapsed().as_secs_f64();
            assert_eq!(room_probe.late_l.len(), nb);
            assert_eq!(room_probe.late_r.len(), nb);
            assert!((36..=200).contains(&room_probe.n_bins));
            assert_eq!(room_probe.tail_len, 15_616);
            assert!(!room_probe.bands.is_empty(), "speaker {ch}: no late bands");
            let t1 = Instant::now();
            let folded = room_late_bus_fold_source(
                &room_probe,
                &probe.decoder,
                nb,
                &sched,
                &synth_plan,
                &plan512,
                &plan4096,
                &mut ingest,
                ch,
            );
            fold_s += t1.elapsed().as_secs_f64();
            eprintln!(
                "stage0 ch {ch:2} seed {seed:#018x}: rel_l2 {:.3e} / {:.3e}, \
                 partition_rt {:.3e}, peak|H| {:.3e}",
                folded.rel_l2[0], folded.rel_l2[1], folded.partition_roundtrip, folded.peak_h
            );
            max_rel_l2 = max_rel_l2.max(folded.rel_l2[0]).max(folded.rel_l2[1]);
            max_roundtrip = max_roundtrip.max(folded.partition_roundtrip);
            min_peak_h = min_peak_h.min(folded.peak_h);
            assert!(
                folded.rel_l2[0] <= 1e-12 && folded.rel_l2[1] <= 1e-12,
                "speaker {ch}: folded ZERO output diverged from the bake: {:?}",
                folded.rel_l2
            );
            assert!(
                folded.partition_roundtrip <= 1e-12,
                "speaker {ch}: partition rfft/irfft roundtrip {:.3e}",
                folded.partition_roundtrip
            );
            assert!(folded.peak_h.is_finite() && folded.peak_h > 0.0);
            assert!(
                folded.peak_ingest > 0.0,
                "speaker {ch}: fold emitted a degenerate filter set"
            );
        }
        let resident = stage0_reorder_to_resident(&ingest, &sched);
        drop(ingest);

        let mut best_block = f64::INFINITY;
        let mut block_macs = 0u64;
        for _ in 0..3 {
            let (secs, macs) = stage0_cpu_block_bench(&resident, &probe.decoder, &sched);
            best_block = best_block.min(secs);
            block_macs = macs;
        }
        assert_eq!(block_macs, 67_526_656, "8-hop complex MAC count");
        let per_hop = best_block / 8.0;
        let hop_s = 256.0 / 48_000.0;
        let macs_per_hop = block_macs as f64 / 8.0;
        let cmac_per_s = macs_per_hop / per_hop;
        let time_bytes = 2 * HOA_CH * 17 * 16_384 * std::mem::size_of::<f64>();
        eprintln!(
            "stage0 fold: {:.1} s for 17 speakers ({:.1} ms/speaker); {} stored complex values",
            fold_s,
            fold_s * 1000.0 / 17.0,
            resident.len()
        );
        eprintln!(
            "stage0 render: {:.1} s for 17 speakers; max rel_l2 {:.3e}, max partition_rt {:.3e}, \
             min peak|H| {:.3e}",
            render_s, max_rel_l2, max_roundtrip, min_peak_h
        );
        eprintln!(
            "stage0 memory: {:.1} MiB spectra ({} B, {} complex), {:.1} MiB time-domain ({} B)",
            resident_bytes as f64 / (1024.0 * 1024.0),
            resident_bytes,
            resident.len(),
            time_bytes as f64 / (1024.0 * 1024.0),
            time_bytes
        );
        eprintln!(
            "stage0 CPU bus: {:.3} ms/hop ({:.1}x real time at 48 kHz/256), \
             {:.1} McMAC/s, {:.2} GFLOP/s (8 flop/cMAC), {} cMAC/hop",
            per_hop * 1e3,
            per_hop / hop_s,
            cmac_per_s / 1e6,
            cmac_per_s * 8.0 / 1e9,
            macs_per_hop as u64
        );
        eprintln!(
            "stage0 GPU: deferred to phase-b LateHoaBus::bench_hops (resident device filters)"
        );
        assert_eq!(resident_bytes, 570_947_584);
        assert_eq!(time_bytes, 285_212_672);
        assert!(
            per_hop < 1.0,
            "CPU model is implausibly slow: {per_hop:.3} s/hop"
        );
    }

    /// Scene absorption replaces the scalar boundary: the production
    /// `FdtdSolver3d::new` derives its admittance from the wall materials, the
    /// per-voxel map assigns each wall's value, and the RLC scene path reduces
    /// to the same per-voxel-β update.
    #[test]
    fn scene_absorption_maps_to_per_voxel_beta_and_rlc_materials() {
        let rigid = RoomGeometry {
            name: "Rigid Scene Test".to_string(),
            dims_m: [5.0, 4.0, 3.0],
            listener_m: [2.5, 2.0, 1.5],
            walls: [WallMaterial::uniform(0.02, 0.10); 6],
            bass_trap_admittance: 0.95, // deliberately wrong: must not be used
            target_rt60_s: 1.0,
            targets: None,
            edges: Vec::new(),
        };
        let mut absorptive = rigid.clone();
        absorptive.name = "Absorptive Scene Test".to_string();
        absorptive.walls = [WallMaterial::uniform(0.90, 0.10); 6];

        let b_rigid = rigid.wall_admittance(0, ROOM_BAND_FDTD);
        let b_abs = absorptive.wall_admittance(0, ROOM_BAND_FDTD);
        assert!(
            b_abs > 100.0 * b_rigid,
            "absorption -> admittance mapping is not monotone: rigid {b_rigid:e}, \
             absorptive {b_abs:e}"
        );

        let solver = FdtdSolver3d::new(&absorptive, 343.0, 0.30);
        assert!(
            (solver.beta_wall - absorptive.effective_bass_admittance(ROOM_BAND_FDTD)).abs() < 1e-15,
            "solver boundary {} != scene effective admittance {} (legacy scalar 0.95)",
            solver.beta_wall,
            absorptive.effective_bass_admittance(ROOM_BAND_FDTD)
        );

        let map = absorptive.boundary_beta_map(&solver, ROOM_BAND_FDTD);
        assert_eq!(map.len(), solver.nx * solver.ny * solver.nz);
        for i in 0..solver.nx {
            for j in 0..solver.ny {
                for k in 0..solver.nz {
                    let id = (i * solver.ny + j) * solver.nz + k;
                    let on_shell = i == 0
                        || i + 1 == solver.nx
                        || j == 0
                        || j + 1 == solver.ny
                        || k == 0
                        || k + 1 == solver.nz;
                    if on_shell {
                        assert!(
                            (map[id] - b_abs).abs() < 1e-15,
                            "boundary voxel ({i},{j},{k}) beta {} != wall beta {b_abs}",
                            map[id]
                        );
                    } else {
                        assert_eq!(map[id], 0.0, "interior voxel ({i},{j},{k}) has beta");
                    }
                }
            }
        }

        let (materials, matmap) = absorptive.rlc_boundary(&solver, ROOM_BAND_FDTD);
        assert_eq!(materials.len(), 6, "one RLC material per wall");
        for (w, m) in materials.iter().enumerate() {
            assert_eq!(m.len(), 1, "wall {w} scene material must be one branch");
            assert!((m[0].e - 1.0 / b_abs).abs() < 1e-12);
            assert_eq!((m[0].d_s, m[0].f_per_s), (0.0, 0.0));
        }
        // Corner priority follows the FDTD sweep (z over y over x).
        assert_eq!(matmap[0], 4, "floor z=0 must win");
        assert_eq!(matmap[solver.nz - 1], 5, "ceiling z=max must win");

        // The scene RLC path (D=F=0, E=1/beta) must reproduce the per-voxel
        // constant-beta update operation for operation.
        let src = solver.coord_to_voxel([2.5, 2.0, 1.5]);
        let recs = [
            solver.coord_to_voxel([1.5, 1.0, 1.0]),
            solver.coord_to_voxel([3.5, 3.0, 1.0]),
            solver.coord_to_voxel([2.5, 2.0, 2.5]),
        ];
        let beta_out = solver
            .simulate_scene_boundary(&absorptive, ROOM_BAND_FDTD, src, &recs, 200)
            .expect("scene beta run");
        let rlc_out = solver
            .simulate_scene_rlc(&absorptive, ROOM_BAND_FDTD, src, &recs, 200)
            .expect("scene RLC run");
        let max_diff = beta_out
            .iter()
            .zip(&rlc_out)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-12,
            "scene RLC boundary != per-voxel beta update: max|d|={max_diff:e}"
        );
        eprintln!(
            "scene materials: beta rigid={b_rigid:.6}, absorptive={b_abs:.6}; \
             RLC(D=F=0) vs per-voxel beta max|d|={max_diff:e}"
        );
    }

    /// Windowed receiver energy (dB, peak-normalized) and the window duration,
    /// for the RT60 regression. `dt_s` is the FDTD step (`FdtdSolver3d::dt_s`),
    /// not an audio sample period.
    ///
    /// The pressure formulation carries the `k = 0` mode: a spatially uniform
    /// field that is static at the boundary for every admittance and therefore
    /// never decays. It is an artifact of the single-sample impulse source (the
    /// physical field has no uniform pressure component). With the solver
    /// released from rest the excitation is only O(1/N) of the source, but the
    /// projection stays as a guard (the pre-2026-12 zero `p_prev` kick made it
    /// dominate the tail). Referencing every receiver to the receiver-set mean
    /// at each sample cancels that mode exactly, since it is spatially
    /// constant, and leaves the propagating (AC) field.
    fn windowed_energy_levels(recs: &[Vec<f64>], win: usize, dt_s: f64) -> (Vec<f64>, f64) {
        let n = recs.first().map_or(0, Vec::len);
        let n_rec = recs.len().max(1) as f64;
        let mut levels = Vec::with_capacity(n / win.max(1));
        for w in 0..(n / win.max(1)) {
            let mut e = 0.0_f64;
            for t in w * win..(w + 1) * win {
                let mean = recs.iter().map(|r| r[t]).sum::<f64>() / n_rec;
                for r in recs {
                    let d = r[t] - mean;
                    e += d * d;
                }
            }
            levels.push(10.0 * e.max(1e-300).log10());
        }
        let peak = levels.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for v in &mut levels {
            *v -= peak;
        }
        (levels, win as f64 * dt_s)
    }

    /// The production FDTD boundary now comes from the wall materials: an
    /// absorptive-walled shoebox must decay measurably faster than a rigid one
    /// in the same grid, source and step count.
    #[test]
    fn absorptive_scene_walls_have_shorter_fdtd_rt60_than_rigid() {
        let make_room = |alpha: f64, name: &str| RoomGeometry {
            name: name.to_string(),
            dims_m: [5.0, 4.0, 3.0],
            listener_m: [2.5, 2.0, 1.5],
            walls: [WallMaterial::uniform(alpha, 0.10); 6],
            bass_trap_admittance: 0.5,
            target_rt60_s: 1.0,
            targets: None,
            edges: Vec::new(),
        };
        let rigid = make_room(0.02, "Rigid RT60");
        let absorptive = make_room(0.90, "Absorptive RT60");
        let solver = FdtdSolver3d::new(&rigid, 343.0, 0.30);
        let src = solver.coord_to_voxel([2.5, 2.0, 1.5]);
        let recs: Vec<(usize, usize, usize)> = vec![
            solver.coord_to_voxel([1.0, 1.0, 0.8]),
            solver.coord_to_voxel([4.0, 1.0, 0.8]),
            solver.coord_to_voxel([1.0, 3.0, 0.8]),
            solver.coord_to_voxel([4.0, 3.0, 0.8]),
            solver.coord_to_voxel([2.5, 2.0, 2.6]),
            solver.coord_to_voxel([2.5, 1.0, 2.0]),
            solver.coord_to_voxel([2.5, 3.0, 2.0]),
            solver.coord_to_voxel([1.5, 2.0, 1.5]),
            solver.coord_to_voxel([3.5, 2.0, 1.5]),
        ];
        let steps = 1_400usize;
        let rigid_out = solver
            .simulate_scene_boundary(&rigid, ROOM_BAND_FDTD, src, &recs, steps)
            .expect("rigid scene run");
        let abs_out = solver
            .simulate_scene_boundary(&absorptive, ROOM_BAND_FDTD, src, &recs, steps)
            .expect("absorptive scene run");
        // 10 ms of simulated time per analysis window (steps are `dt_s` apart,
        // not 1/48 kHz apart).
        let win = ((0.010_f64 / solver.dt_s).round() as usize).max(4);
        let (rigid_levels, win_s) = windowed_energy_levels(&rigid_out, win, solver.dt_s);
        let (abs_levels, _) = windowed_energy_levels(&abs_out, win, solver.dt_s);
        let t20_rigid =
            crate::room::decay::decay_time_between_levels(&rigid_levels, win_s, -5.0, -25.0);
        let t20_abs =
            crate::room::decay::decay_time_between_levels(&abs_levels, win_s, -5.0, -25.0);
        let total_s = steps as f64 * solver.dt_s;
        let end_drop_db = |levels: &[f64]| -> f64 {
            let n = levels.len();
            let tail = &levels[n - (n / 10).max(1)..];
            -tail.iter().sum::<f64>() / tail.len() as f64
        };
        let rigid_drop = end_drop_db(&rigid_levels);
        let abs_drop = end_drop_db(&abs_levels);
        eprintln!(
            "FDTD scene walls ({}x{}x{} voxels, {steps} steps = {total_s:.3} s, 10 ms windows, \
             beta rigid={:.5} absorptive={:.5}): T20 rigid={:?} s, absorptive={:?} s; \
             peak-to-tail drop over {total_s:.2} s: rigid={rigid_drop:.2} dB, \
             absorptive={abs_drop:.2} dB",
            solver.nx,
            solver.ny,
            solver.nz,
            rigid.effective_bass_admittance(ROOM_BAND_FDTD),
            absorptive.effective_bass_admittance(ROOM_BAND_FDTD),
            t20_rigid,
            t20_abs,
        );
        let t_abs = t20_abs.unwrap_or_else(|| {
            panic!(
                "absorptive room must decay through the -5..-25 dB window \
                 (peak-to-tail drop {abs_drop:.1} dB)"
            )
        });
        // The old `< 1.0` bound was calibrated against the pre-2026-12 zero
        // `p_prev` init: the velocity kick leaked a boundary-dependent plateau
        // into the non-uniform field and shortened the fitted decay (0.773 s
        // under ABRAS_SABOTAGE_FDTD_ZERO_PREV). A solver started from rest
        // decays at the room's 1.0 s design target here (measured 1.006 s), so
        // the sanity bound is 1.5x that target.
        assert!(
            t_abs > 0.0 && t_abs < 1.5,
            "absorptive T20 {t_abs:.4} s is not in the expected range \
             (design target 1.0 s, rest-started solver)"
        );
        assert!(
            abs_drop > 25.0,
            "absorptive room only lost {abs_drop:.1} dB over {total_s:.2} s"
        );
        match t20_rigid {
            Some(t_rigid) => assert!(
                t_abs < 0.7 * t_rigid,
                "absorptive T20 {t_abs:.4} s is not clearly shorter than rigid {t_rigid:.4} s"
            ),
            None => assert!(
                rigid_drop < 10.0,
                "rigid room lost {rigid_drop:.1} dB over {total_s:.2} s and did not outlast \
                 the absorptive room"
            ),
        }
    }

    /// Receiver series with the receiver-set mean removed at every sample
    /// (cancels the static `k = 0` mode exactly; see
    /// [`windowed_energy_levels`]). One inner `Vec` per receiver.
    fn mean_removed_series(recs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = recs.first().map_or(0, Vec::len);
        let n_rec = recs.len().max(1) as f64;
        let mut out: Vec<Vec<f64>> = recs.iter().map(|_| vec![0.0_f64; n]).collect();
        for t in 0..n {
            let mean = recs.iter().map(|r| r[t]).sum::<f64>() / n_rec;
            for (r, row) in out.iter_mut().enumerate() {
                row[t] = recs[r][t] - mean;
            }
        }
        out
    }

    /// Schroeder EDC of one energy series (`x[t]^2`), normalized to the total
    /// remaining energy, fitted over the ISO 3382 −5 … −25 dB window and scaled
    /// to a 60 dB decay time.
    fn edc_t20(energy: &[f64], dt_s: f64) -> Option<f64> {
        let total = energy.iter().sum::<f64>().max(1e-300);
        let mut levels = vec![0.0_f64; energy.len()];
        let mut acc = 0.0_f64;
        for t in (0..energy.len()).rev() {
            acc += energy[t];
            levels[t] = 10.0 * (acc / total).max(1e-300).log10();
        }
        crate::room::decay::decay_time_between_levels(&levels, dt_s, -5.0, -25.0)
    }

    /// Squared-sample energy of one mean-removed series.
    fn series_energy(series: &[f64]) -> Vec<f64> {
        series.iter().map(|&s| s * s).collect()
    }

    /// I-3: the production Control Room bake must drive the per-wall admittance
    /// map ([`RoomGeometry::boundary_beta_map`]), not the area-weighted scalar.
    /// At the FDTD band (125 Hz) the preset walls differ materially: the floor
    /// alone is 30/126 = 47.6 % of the boundary area at the lowest admittance,
    /// so a per-wall boundary cannot produce the same field as one scalar.
    ///
    /// The production budget (Control Room, 670 Hz, 260k voxels: 71x59x35 =
    /// 146,615 voxels, ~2,560 steps, two runs) is too heavy for the default
    /// suite, hence `#[ignore]`. Run in release:
    ///
    /// ```text
    /// cargo test --release -p abras-core --lib -- --ignored --nocapture \
    ///   room::tests::per_wall_fdtd_boundary_changes_the_control_room_low_band_decay
    /// ```
    ///
    /// Measured on this fixture (release, 2026-12-04 freeze-gate rerun): the
    /// per-wall map changes the field by `max|d| = 1.2699e-3` against a peak
    /// receiver amplitude of `1.2903e-2` (9.8 % relative), with the
    /// direct-arrival onset identical at sample 16. The **global** EDC T20
    /// barely moves — per-wall 1.011520 s vs scalar 0.998647 s (+1.29 %) —
    /// because the area-weighted scalar preserves total absorption by
    /// construction; the second-order difference is `alpha(beta)` concavity:
    /// the per-wall area-weighted absorption is 0.290881 vs the scalar's
    /// 0.297494 (−2.22 %), so Sabine predicts a 2.27 % longer decay for the
    /// per-wall boundary. The redistribution is visible at the floor-adjacent
    /// receiver, whose T20 grows from 1.153937 s (scalar) to 1.169865 s
    /// (per-wall, +1.38 %) because the floor admittance drops 3.08x
    /// (0.0880 -> 0.0286). These values are pinned below.
    ///
    /// `ABRAS_SABOTAGE_FDTD_SCALAR_BOUNDARY=1` collapses `boundary_beta_map` to
    /// the scalar, the two runs become bit-identical, and the field-difference
    /// assertion goes red.
    #[test]
    #[ignore = "production-budget FDTD measurement (2 x 146,615-voxel runs); run in release with --ignored"]
    fn per_wall_fdtd_boundary_changes_the_control_room_low_band_decay() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        geom.validate().expect("Control Room preset must validate");
        let solver = FdtdSolver3d::for_room_budget(&geom, 343.0, 670.0, 260_000);
        let steps = ((0.35_f64 / solver.dt_s).ceil() as usize).clamp(120, 3_200);
        let d = geom.dims_m;
        // Reciprocal production geometry: source at the listening position.
        // Six receivers ring the room at 1.2 m, plus a floor-adjacent and a
        // ceiling-adjacent receiver at mid-room where the per-wall model's
        // redistribution (reflective floor, absorptive ceiling) is strongest.
        let src = solver.coord_to_voxel([geom.listener_m[0], geom.listener_m[1], 1.2]);
        let recs: Vec<(usize, usize, usize)> = [
            [0.4, 0.4, 1.2],
            [d[0] - 0.4, 0.4, 1.2],
            [0.4, d[1] - 0.4, 1.2],
            [d[0] - 0.4, d[1] - 0.4, 1.2],
            [d[0] * 0.5, 0.4, 1.2],
            [d[0] * 0.5, d[1] - 0.4, 1.2],
            [d[0] * 0.5, d[1] * 0.5, 0.25],
            [d[0] * 0.5, d[1] * 0.5, 2.75],
        ]
        .iter()
        .map(|p| solver.coord_to_voxel(*p))
        .collect();
        let per_wall = solver
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, src, &recs, steps, false)
            .expect("per-wall scene run");
        // The pre-I-3 scalar boundary, rebuilt here independently of the
        // sabotage flag so it is a fixed reference: every boundary voxel gets
        // the area-weighted scalar.
        let scalar_beta = geom.effective_bass_admittance(ROOM_BAND_FDTD);
        let mut scalar_map = vec![0.0_f64; solver.nx * solver.ny * solver.nz];
        for i in 0..solver.nx {
            for j in 0..solver.ny {
                for k in 0..solver.nz {
                    if geom.boundary_wall_index(&solver, i, j, k).is_some() {
                        scalar_map[solver.idx(i, j, k)] = scalar_beta;
                    }
                }
            }
        }
        let scalar = solver
            .simulate_with_beta_map(&scalar_map, src, &recs, steps)
            .expect("scalar scene run");
        let max_diff = per_wall
            .iter()
            .zip(&scalar)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f64, f64::max);
        let peak = per_wall
            .iter()
            .flat_map(|r| r.iter())
            .fold(0.0_f64, |m, &x| m.max(x.abs()));
        let mr_per_wall = mean_removed_series(&per_wall);
        let mr_scalar = mean_removed_series(&scalar);
        let summed = |mr: &[Vec<f64>]| -> Vec<f64> {
            let n = mr.first().map_or(0, Vec::len);
            let mut e = vec![0.0_f64; n];
            for series in mr {
                for (acc, x) in e.iter_mut().zip(series) {
                    *acc += x * x;
                }
            }
            e
        };
        let energy_per_wall = summed(&mr_per_wall);
        let energy_scalar = summed(&mr_scalar);
        let onset = |e: &[f64]| {
            let p = e.iter().copied().fold(0.0_f64, f64::max);
            e.iter().position(|&x| x > 1e-10 * p).unwrap_or(0)
        };
        let onset_per_wall = onset(&energy_per_wall);
        let onset_scalar = onset(&energy_scalar);
        let t20_per_wall = edc_t20(&energy_per_wall, solver.dt_s);
        let t20_scalar = edc_t20(&energy_scalar, solver.dt_s);
        let per_receiver = |mr: &[Vec<f64>]| -> Vec<Option<f64>> {
            mr.iter()
                .map(|s| edc_t20(&series_energy(s), solver.dt_s))
                .collect()
        };
        let recv_per_wall = per_receiver(&mr_per_wall);
        let recv_scalar = per_receiver(&mr_scalar);
        let beta_walls: [f64; 6] = std::array::from_fn(|w| geom.wall_admittance(w, ROOM_BAND_FDTD));
        eprintln!(
            "I-3 Control Room per-wall FDTD ({}x{}x{} = {} voxels, {steps} steps = {:.3} s, \
             band {ROOM_BAND_FDTD} = {} Hz): beta walls {beta_walls:?}, scalar {scalar_beta:.6}; \
             onset per-wall {onset_per_wall} / scalar {onset_scalar} samples; \
             EDC T20 per-wall {t20_per_wall:?} s / scalar {t20_scalar:?} s; \
             per-receiver T20 (ring x6, floor, ceiling) per-wall {recv_per_wall:?} / \
             scalar {recv_scalar:?}; max|per-wall - scalar| = {max_diff:e} \
             (peak amplitude {peak:e})",
            solver.nx,
            solver.ny,
            solver.nz,
            solver.nx * solver.ny * solver.nz,
            steps as f64 * solver.dt_s,
            crate::room::ROOM_BANDS_HZ[ROOM_BAND_FDTD],
        );
        assert!(
            max_diff > 1e-9,
            "the per-wall map produced the same field as the scalar fallback \
             (max|d|={max_diff:e}); ABRAS_SABOTAGE_FDTD_SCALAR_BOUNDARY is set or \
             boundary_beta_map is not wired"
        );
        assert_eq!(
            onset_per_wall, onset_scalar,
            "the direct-arrival onset moved with the boundary model"
        );
        let t_p = t20_per_wall.unwrap_or_else(|| {
            panic!("per-wall Control Room run did not decay through the -5..-25 dB window")
        });
        let t_s = t20_scalar.unwrap_or_else(|| {
            panic!("scalar Control Room run did not decay through the -5..-25 dB window")
        });
        // Pinned I-3 re-baseline (release, this tree). The FDTD is deterministic
        // IEEE arithmetic, so a drift beyond 1e-6 relative means the boundary
        // model, the grid or the stencil changed and the re-baseline is
        // deliberate, not noise.
        const T20_PER_WALL_PINNED_S: f64 = 1.011_515_325_181_517_7;
        const T20_SCALAR_PINNED_S: f64 = 0.998_646_585_914_954_3;
        const FLOOR_T20_PER_WALL_PINNED_S: f64 = 1.169_864_940_727_093_3;
        const FLOOR_T20_SCALAR_PINNED_S: f64 = 1.153_936_999_415_988_5;
        let close = |measured: f64, pinned: f64| (measured - pinned).abs() <= 1e-6 * pinned.abs();
        assert!(
            close(t_p, T20_PER_WALL_PINNED_S),
            "per-wall global EDC T20 {t_p:.9} s drifted from the pinned {T20_PER_WALL_PINNED_S:.9} s"
        );
        assert!(
            close(t_s, T20_SCALAR_PINNED_S),
            "scalar global EDC T20 {t_s:.9} s drifted from the pinned {T20_SCALAR_PINNED_S:.9} s"
        );
        // Sabine direction: the per-wall area-weighted absorption is 2.55 %
        // lower (alpha(beta) concavity), so the per-wall decay is longer.
        assert!(
            t_p > t_s,
            "per-wall EDC T20 {t_p:.6} s is not longer than the scalar {t_s:.6} s"
        );
        let floor_p =
            recv_per_wall[6].unwrap_or_else(|| panic!("floor receiver did not decay (per-wall)"));
        let floor_s =
            recv_scalar[6].unwrap_or_else(|| panic!("floor receiver did not decay (scalar)"));
        assert!(
            close(floor_p, FLOOR_T20_PER_WALL_PINNED_S)
                && close(floor_s, FLOOR_T20_SCALAR_PINNED_S),
            "floor-receiver T20 drifted: per-wall {floor_p:.9} s (pinned \
             {FLOOR_T20_PER_WALL_PINNED_S:.9}), scalar {floor_s:.9} s (pinned \
             {FLOOR_T20_SCALAR_PINNED_S:.9})"
        );
        // The floor admittance drops 3.08x (0.0880 -> 0.0286), so the
        // floor-adjacent receiver must decay measurably slower per-wall
        // (measured +1.38 %).
        assert!(
            floor_p > 1.01 * floor_s,
            "floor receiver: per-wall T20 {floor_p:.6} s is not clearly longer than the \
             scalar {floor_s:.6} s"
        );
        eprintln!("I-3 global EDC T20: per-wall {t_p:.6} s, scalar {t_s:.6} s");
    }

    /// Temporary LF probe: the production Control Room FDTD bake measured as a
    /// broadband Schroeder EDC T20 (the README's `≈1.0 s` number) and as
    /// octave-band EDCs at 125/250/500 Hz (FFT band-pass of every receiver
    /// series, receiver-set mean removed). Distinguishes a slow *modal* tail
    /// from a slow 125 Hz octave decay.
    #[test]
    fn fdtd_control_room_band_decay_probe() {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let solver = FdtdSolver3d::for_room_budget(&geom, 343.0, 670.0, 260_000);
        let steps = ((0.35_f64 / solver.dt_s).ceil() as usize).clamp(120, 3_200);
        let d = geom.dims_m;
        let src = solver.coord_to_voxel([geom.listener_m[0], geom.listener_m[1], 1.2]);
        let recs: Vec<(usize, usize, usize)> = [
            [0.4, 0.4, 1.2],
            [d[0] - 0.4, 0.4, 1.2],
            [0.4, d[1] - 0.4, 1.2],
            [d[0] - 0.4, d[1] - 0.4, 1.2],
            [d[0] * 0.5, 0.4, 1.2],
            [d[0] * 0.5, d[1] - 0.4, 1.2],
            [d[0] * 0.5, d[1] * 0.5, 0.25],
            [d[0] * 0.5, d[1] * 0.5, 2.75],
        ]
        .iter()
        .map(|p| solver.coord_to_voxel(*p))
        .collect();
        let out = solver
            .simulate_scene_boundary(&geom, ROOM_BAND_FDTD, src, &recs, steps)
            .expect("Control Room scene run");
        let mr = mean_removed_series(&out);
        let mut broadband = vec![0.0_f64; steps];
        for series in &mr {
            for (acc, s) in broadband.iter_mut().zip(series) {
                *acc += s * s;
            }
        }
        let t20_bb = edc_t20(&broadband, solver.dt_s);
        let n_pad = steps.next_power_of_two().max(4_096);
        let plan = FftPlan::new(n_pad);
        let nb = n_pad / 2 + 1;
        let df = 1.0 / (n_pad as f64 * solver.dt_s);
        eprintln!(
            "FDTD ControlRoom: {}x{}x{} = {} voxels, {steps} steps = {:.3} s, dt {:.3e} s; \
             broadband EDC T20 {t20_bb:?} s",
            solver.nx,
            solver.ny,
            solver.nz,
            solver.nx * solver.ny * solver.nz,
            steps as f64 * solver.dt_s,
            solver.dt_s,
        );
        for (name, lo, hi) in [
            ("125 Hz", 88.39, 176.78),
            ("250 Hz", 176.78, 353.55),
            ("500 Hz", 353.55, 707.11),
        ] {
            let mut e = vec![0.0_f64; steps];
            for series in &mr {
                let mut buf = vec![0.0_f64; n_pad];
                buf[..steps].copy_from_slice(series);
                let mut scratch = vec![Complex::ZERO; n_pad];
                let mut spec = vec![Complex::ZERO; nb];
                plan.rfft(&buf, &mut scratch, &mut spec);
                for (k, s) in spec.iter_mut().enumerate() {
                    let f = k as f64 * df;
                    if f < lo || f > hi {
                        *s = Complex::ZERO;
                    }
                }
                let mut filt = vec![0.0_f64; n_pad];
                plan.irfft(&spec, &mut scratch, &mut filt);
                for (acc, s) in e.iter_mut().zip(&filt[..steps]) {
                    *acc += s * s;
                }
            }
            let t20 = edc_t20(&e, solver.dt_s);
            eprintln!("FDTD ControlRoom {name} octave: EDC T20 {t20:?} s");
        }
    }

    /// The three GPU room shims must be reached by a production render on a live
    /// device (`fdn`, `room-tail`, `velvet` recorded as GPU stages), and a
    /// CPU-only render must record none of them.
    ///
    /// Both renders run in child processes. `cuda_report` counters are
    /// process-global, so an in-process render here would race the other GPU
    /// tests that assert their own CPU reference leaves the `fdn` counter
    /// untouched (and the child also starts from a clean report).
    #[cfg(feature = "cuda")]
    #[test]
    fn room_render_records_fdn_room_tail_and_velvet_gpu_stages() {
        const PROBE_ENV: &str = "ABRAS_ROOM_STAGE_PROBE";
        const TEST_NAME: &str =
            "room::tests::room_render_records_fdn_room_tail_and_velvet_gpu_stages";
        if let Ok(mode) = std::env::var(PROBE_ENV) {
            let gpu = mode == "gpu";
            // Policy first in the child too: a child that cannot get the CUDA
            // runtime must say so through the skip/fail policy (naming this test
            // and ABRAS_REQUIRE_CUDA_TESTS), not through a render assertion.
            if gpu
                && crate::cuda_test_policy::shared_cuda_runtime_or_skip(
                    "room_render_records_fdn_room_tail_and_velvet_gpu_stages",
                )
                .is_none()
            {
                eprintln!(
                    "PROBE-RESULT: skipped: CUDA policy refused the child GPU probe \
                     (see warning above)"
                );
                return;
            }
            let probe = RoomProbe::new();
            let _ = probe.render(None, gpu, true);
            let lines = crate::cuda_report::summary().lines;
            for stage in ["fdn", "room-tail", "velvet"] {
                if gpu {
                    let prefix = format!("stage {stage}: GPU");
                    assert!(
                        lines.iter().any(|l| l.starts_with(&prefix)),
                        "GPU room render did not record stage {stage}: {lines:?}"
                    );
                } else {
                    assert!(
                        !lines
                            .iter()
                            .any(|l| l.starts_with(&format!("stage {stage}:"))),
                        "CPU-only render recorded stage {stage}: {lines:?}"
                    );
                }
            }
            if gpu {
                eprintln!("PROBE-RESULT: GPU room render recorded fdn, room-tail and velvet");
            } else {
                eprintln!(
                    "PROBE-RESULT: CPU-only room render recorded none of fdn/room-tail/velvet"
                );
            }
            return;
        }
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "room_render_records_fdn_room_tail_and_velvet_gpu_stages",
        ) else {
            return;
        };
        let exe = std::env::current_exe().expect("current test binary");
        let run_probe = |mode: &str, expected: &str| {
            let out = std::process::Command::new(&exe)
                .args(["--exact", TEST_NAME, "--nocapture"])
                .env(PROBE_ENV, mode)
                .output()
                .expect("spawn room stage probe");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "{mode} stage probe did not run/pass: status {:?}\nstdout:\n{stdout}\n\
                 stderr:\n{stderr}",
                out.status
            );
            assert!(
                stderr.contains(expected),
                "{mode} stage probe did not report its stage check:\n{stderr}"
            );
        };
        run_probe(
            "gpu",
            "PROBE-RESULT: GPU room render recorded fdn, room-tail and velvet",
        );
        run_probe(
            "cpu",
            "PROBE-RESULT: CPU-only room render recorded none of fdn/room-tail/velvet",
        );
    }

    /// The per-voxel beta and RLC GPU paths must be bit-identical to the CPU
    /// solvers on a mixed-wall 5x4x3 scene, record their GPU stages, and
    /// record no CPU fallback. The probe runs in a child process because
    /// `cuda_report` counters are process-global (same isolation as the render
    /// stage test).
    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_fdtd_beta_and_rlc_match_cpu_bit_exact() {
        const PROBE_ENV: &str = "ABRAS_FDTD_GPU_PROBE";
        const TEST_NAME: &str = "room::tests::gpu_fdtd_beta_and_rlc_match_cpu_bit_exact";
        if sabotage_flag_enabled(std::env::var(PROBE_ENV).ok().as_deref()) {
            // Policy first in the child too: a child that cannot get the CUDA
            // runtime must say so through the skip/fail policy (naming this test
            // and ABRAS_REQUIRE_CUDA_TESTS), not through a render error.
            if crate::cuda_test_policy::shared_cuda_runtime_or_skip(
                "gpu_fdtd_beta_and_rlc_match_cpu_bit_exact",
            )
            .is_none()
            {
                eprintln!(
                    "PROBE-RESULT: skipped: CUDA policy refused the child probe \
                     (see warning above)"
                );
                return;
            }
            fdtd_gpu_parity_probe();
            return;
        }
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "gpu_fdtd_beta_and_rlc_match_cpu_bit_exact",
        ) else {
            return;
        };
        let exe = std::env::current_exe().expect("current test binary");
        let out = std::process::Command::new(exe)
            .args(["--exact", TEST_NAME, "--nocapture"])
            .env(PROBE_ENV, "1")
            .output()
            .expect("spawn FDTD GPU parity probe");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "FDTD GPU parity probe did not run/pass: status {:?}\nstdout:\n{stdout}\n\
             stderr:\n{stderr}",
            out.status
        );
        assert!(
            stderr.contains("PROBE-RESULT: fdtd-beta and fdtd-rlc bit-exact"),
            "FDTD GPU parity probe did not report its result:\n{stderr}"
        );
    }

    #[cfg(feature = "cuda")]
    fn fdtd_gpu_parity_probe() {
        // Mixed walls: `simulate_scene_boundary_cuda` dispatches an
        // admittance-uniform scene to the scalar kernel (and records stage
        // `fdtd`), so this probe must stay mixed to exercise the per-voxel
        // `fdtd-beta` kernel and its stage accounting.
        let geom = RoomGeometry {
            name: "FDTD GPU Parity".to_string(),
            dims_m: [5.0, 4.0, 3.0],
            listener_m: [2.5, 2.0, 1.5],
            walls: [
                WallMaterial::uniform(0.05, 0.10),
                WallMaterial::uniform(0.90, 0.20),
                WallMaterial::uniform(0.20, 0.05),
                WallMaterial::uniform(0.60, 0.10),
                WallMaterial::uniform(0.50, 0.15),
                WallMaterial::uniform(0.10, 0.02),
            ],
            bass_trap_admittance: 0.5,
            target_rt60_s: 1.0,
            targets: None,
            edges: Vec::new(),
        };
        let solver = FdtdSolver3d::new(&geom, 343.0, 0.30);
        let src = solver.coord_to_voxel([2.5, 2.0, 1.5]);
        let recs: Vec<(usize, usize, usize)> = vec![
            solver.coord_to_voxel([1.0, 1.0, 0.8]),
            solver.coord_to_voxel([4.0, 1.0, 0.8]),
            solver.coord_to_voxel([1.0, 3.0, 0.8]),
            solver.coord_to_voxel([4.0, 3.0, 0.8]),
            solver.coord_to_voxel([2.5, 2.0, 2.6]),
            solver.coord_to_voxel([2.5, 1.0, 2.0]),
            solver.coord_to_voxel([2.5, 3.0, 2.0]),
            solver.coord_to_voxel([1.5, 2.0, 1.5]),
            solver.coord_to_voxel([3.5, 2.0, 1.5]),
        ];
        let steps = 120usize;

        let compare = |cpu: &[Vec<f64>], gpu: &[Vec<f64>], what: &str| -> f64 {
            assert_eq!(cpu.len(), gpu.len(), "{what}: receiver count");
            let mut max_d = 0.0_f64;
            let mut exact = true;
            for (a, b) in cpu.iter().zip(gpu) {
                assert_eq!(a.len(), b.len(), "{what}: step count");
                for (x, y) in a.iter().zip(b) {
                    if x.to_bits() != y.to_bits() {
                        exact = false;
                    }
                    max_d = max_d.max((x - y).abs());
                }
            }
            assert!(exact, "{what}: GPU != CPU (max|d|={max_d:e})");
            max_d
        };

        let cpu_beta = solver
            .simulate_scene_boundary(&geom, ROOM_BAND_FDTD, src, &recs, steps)
            .expect("CPU beta map run");
        let gpu_beta = solver
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, src, &recs, steps, true)
            .expect("GPU beta map run");
        let max_beta = compare(&cpu_beta, &gpu_beta, "per-voxel beta map");

        let cpu_rlc = solver
            .simulate_scene_rlc(&geom, ROOM_BAND_FDTD, src, &recs, steps)
            .expect("CPU RLC run");
        let gpu_rlc = solver
            .simulate_scene_rlc_cuda(&geom, ROOM_BAND_FDTD, src, &recs, steps, true)
            .expect("GPU RLC run");
        let max_rlc = compare(&cpu_rlc, &gpu_rlc, "RLC boundary");

        // Positive control: flipping one material coefficient must change the
        // GPU field, so the bit-exact comparison is sensitive to coefficients.
        let (mut flipped, map) = geom.rlc_boundary(&solver, ROOM_BAND_FDTD);
        assert!(
            !flipped[0].is_empty(),
            "absorptive wall 0 must have an RLC branch"
        );
        flipped[0][0].e *= 1.1;
        let gpu_flipped = solver
            .simulate_with_rlc_boundary_cuda(src, &recs, steps, &flipped, &map, true)
            .expect("GPU flipped-coefficient run");
        let mut flip_d = 0.0_f64;
        for (a, b) in gpu_rlc.iter().zip(&gpu_flipped) {
            for (x, y) in a.iter().zip(b) {
                flip_d = flip_d.max((x - y).abs());
            }
        }
        assert!(
            flip_d > 0.0,
            "flipping an RLC coefficient did not change the GPU field"
        );

        let lines = crate::cuda_report::summary().lines;
        for stage in ["fdtd-beta", "fdtd-rlc"] {
            assert!(
                lines
                    .iter()
                    .any(|l| l.starts_with(&format!("stage {stage}: GPU"))),
                "GPU FDTD run did not record stage {stage}: {lines:?}"
            );
            assert!(
                !lines
                    .iter()
                    .any(|l| l.starts_with(&format!("stage {stage}: CPU fallback"))),
                "GPU FDTD run fell back to CPU for stage {stage}: {lines:?}"
            );
        }
        eprintln!(
            "PROBE-RESULT: fdtd-beta and fdtd-rlc bit-exact; max|d| beta={max_beta:e}, \
             rlc={max_rlc:e}; flipped-coefficient delta={flip_d:e}; stages: {lines:?}"
        );
    }

    fn dispatch_parity_room(name: &str, walls: [WallMaterial; 6]) -> RoomGeometry {
        RoomGeometry {
            name: name.to_string(),
            dims_m: [5.0, 4.0, 3.0],
            listener_m: [2.5, 2.0, 1.5],
            walls,
            bass_trap_admittance: 0.5,
            target_rt60_s: 1.0,
            targets: None,
            edges: Vec::new(),
        }
    }

    fn dispatch_parity_receivers(solver: &FdtdSolver3d) -> Vec<(usize, usize, usize)> {
        vec![
            solver.coord_to_voxel([1.0, 1.0, 0.8]),
            solver.coord_to_voxel([4.0, 1.0, 0.8]),
            solver.coord_to_voxel([1.0, 3.0, 0.8]),
            solver.coord_to_voxel([2.5, 2.0, 2.6]),
            solver.coord_to_voxel([3.5, 2.0, 1.5]),
        ]
    }

    /// `simulate_scene_boundary_cuda` must route an admittance-uniform scene
    /// through the scalar `simulate`/`fdtd_3d` kernel (the production caller of
    /// the uniform kernel), and that fast path must be bit-identical to the
    /// per-voxel `simulate_with_beta_map` reference on CPU.
    #[test]
    fn uniform_wall_room_dispatches_through_the_uniform_kernel_bit_exact() {
        let geom = dispatch_parity_room(
            "Uniform dispatch parity",
            [WallMaterial::uniform(0.30, 0.10); 6],
        );
        let wall_beta: [f64; 6] = std::array::from_fn(|w| geom.wall_admittance(w, ROOM_BAND_FDTD));
        assert!(
            wall_beta
                .iter()
                .all(|b| b.to_bits() == wall_beta[0].to_bits()),
            "fixture is not admittance-uniform: {wall_beta:?}"
        );
        let solver = FdtdSolver3d::new(&geom, 343.0, 0.30);
        let src = solver.coord_to_voxel([2.5, 2.0, 1.5]);
        let recs = dispatch_parity_receivers(&solver);
        let steps = 180usize;
        let beta = geom.boundary_beta_map(&solver, ROOM_BAND_FDTD);
        let per_wall = solver
            .simulate_with_beta_map(&beta, src, &recs, steps)
            .expect("CPU per-wall reference");
        let scalar = solver.simulate(src, &recs, steps);
        let dispatched = solver
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, src, &recs, steps, false)
            .expect("uniform dispatch run");
        for (reference, run) in [("per-wall", &per_wall), ("scalar", &scalar)] {
            let mut max_d = 0.0_f64;
            let mut exact = true;
            for (a, b) in run.iter().zip(&dispatched) {
                assert_eq!(a.len(), b.len(), "{reference}: step count");
                for (x, y) in a.iter().zip(b) {
                    if x.to_bits() != y.to_bits() {
                        exact = false;
                    }
                    max_d = max_d.max((x - y).abs());
                }
            }
            assert!(
                exact,
                "uniform dispatch != {reference} reference (max|d|={max_d:e})"
            );
        }
    }

    /// Dispatch guard: a mixed-wall scene must keep the per-voxel kernel, so
    /// `simulate_scene_boundary_cuda` equals `simulate_with_beta_map` exactly.
    /// With `ABRAS_SABOTAGE_FDTD_UNIFORM_DISPATCH=1` the entry is forced through the
    /// scalar kernel and this test goes red on a field difference.
    #[test]
    fn mixed_wall_room_keeps_the_per_wall_kernel_bit_exact() {
        let geom = dispatch_parity_room(
            "Mixed dispatch parity",
            [
                WallMaterial::uniform(0.05, 0.10),
                WallMaterial::uniform(0.90, 0.20),
                WallMaterial::uniform(0.20, 0.05),
                WallMaterial::uniform(0.60, 0.10),
                WallMaterial::uniform(0.50, 0.15),
                WallMaterial::uniform(0.10, 0.02),
            ],
        );
        let wall_beta: [f64; 6] = std::array::from_fn(|w| geom.wall_admittance(w, ROOM_BAND_FDTD));
        assert!(
            !wall_beta
                .iter()
                .all(|b| b.to_bits() == wall_beta[0].to_bits()),
            "fixture is admittance-uniform: {wall_beta:?}"
        );
        let solver = FdtdSolver3d::new(&geom, 343.0, 0.30);
        let src = solver.coord_to_voxel([2.5, 2.0, 1.5]);
        let recs = dispatch_parity_receivers(&solver);
        let steps = 180usize;
        let beta = geom.boundary_beta_map(&solver, ROOM_BAND_FDTD);
        let reference = solver
            .simulate_with_beta_map(&beta, src, &recs, steps)
            .expect("CPU per-wall reference");
        let dispatched = solver
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, src, &recs, steps, false)
            .expect("mixed dispatch run");
        let mut max_d = 0.0_f64;
        let mut exact = true;
        for (a, b) in reference.iter().zip(&dispatched) {
            for (x, y) in a.iter().zip(b) {
                if x.to_bits() != y.to_bits() {
                    exact = false;
                }
                max_d = max_d.max((x - y).abs());
            }
        }
        assert!(
            exact,
            "mixed-wall dispatch left the per-wall kernel (max|d|={max_d:e})"
        );
    }

    /// The uniform-medium GPU path must be bit-identical to CPU `simulate`:
    /// same interior stencil operand order and the same per-boundary-voxel
    /// division by `1 + g` (no host reciprocal). Runs in a child process
    /// because `cuda_report` counters are process-global.
    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_fdtd_uniform_matches_cpu_bit_exact() {
        const PROBE_ENV: &str = "ABRAS_FDTD_UNIFORM_GPU_PROBE";
        const TEST_NAME: &str = "room::tests::gpu_fdtd_uniform_matches_cpu_bit_exact";
        if sabotage_flag_enabled(std::env::var(PROBE_ENV).ok().as_deref()) {
            // Policy first in the child too: a child that cannot get the CUDA
            // runtime must say so through the skip/fail policy (naming this test
            // and ABRAS_REQUIRE_CUDA_TESTS), not through a render error.
            if crate::cuda_test_policy::shared_cuda_runtime_or_skip(
                "gpu_fdtd_uniform_matches_cpu_bit_exact",
            )
            .is_none()
            {
                eprintln!(
                    "PROBE-RESULT: skipped: CUDA policy refused the child probe \
                     (see warning above)"
                );
                return;
            }
            fdtd_uniform_gpu_parity_probe();
            return;
        }
        let Some(_rt) = crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "gpu_fdtd_uniform_matches_cpu_bit_exact",
        ) else {
            return;
        };
        let exe = std::env::current_exe().expect("current test binary");
        let out = std::process::Command::new(exe)
            .args(["--exact", TEST_NAME, "--nocapture"])
            .env(PROBE_ENV, "1")
            .output()
            .expect("spawn uniform FDTD GPU parity probe");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "uniform FDTD GPU parity probe did not run/pass: status {:?}\nstdout:\n{stdout}\n\
             stderr:\n{stderr}",
            out.status
        );
        assert!(
            stderr.contains("PROBE-RESULT: uniform FDTD bit-exact"),
            "uniform FDTD GPU parity probe did not report its result:\n{stderr}"
        );
    }

    #[cfg(feature = "cuda")]
    fn fdtd_uniform_gpu_parity_probe() {
        let geom = RoomGeometry {
            name: "FDTD Uniform GPU Parity".to_string(),
            dims_m: [5.0, 4.0, 3.0],
            listener_m: [2.5, 2.0, 1.5],
            walls: [WallMaterial::uniform(0.90, 0.10); 6],
            bass_trap_admittance: 0.5,
            target_rt60_s: 1.0,
            targets: None,
            edges: Vec::new(),
        };
        let solver = FdtdSolver3d::new(&geom, 343.0, 0.30);
        assert!(
            solver.beta_wall > 0.0,
            "absorptive walls must give a nonzero boundary admittance"
        );
        let src = solver.coord_to_voxel([2.5, 2.0, 1.5]);
        let recs: Vec<(usize, usize, usize)> = vec![
            solver.coord_to_voxel([1.0, 1.0, 0.8]),
            solver.coord_to_voxel([4.0, 1.0, 0.8]),
            solver.coord_to_voxel([1.0, 3.0, 0.8]),
            solver.coord_to_voxel([4.0, 3.0, 0.8]),
            solver.coord_to_voxel([2.5, 2.0, 2.6]),
            solver.coord_to_voxel([2.5, 1.0, 2.0]),
            solver.coord_to_voxel([2.5, 3.0, 2.0]),
            solver.coord_to_voxel([1.5, 2.0, 1.5]),
            solver.coord_to_voxel([3.5, 2.0, 1.5]),
        ];
        let steps = 120usize;

        let cpu = solver.simulate(src, &recs, steps);
        let gpu = solver.simulate_with_cuda(src, &recs, steps, true);
        assert_eq!(cpu.len(), gpu.len(), "receiver count");
        let mut max_d = 0.0_f64;
        let mut exact = true;
        for (a, b) in cpu.iter().zip(&gpu) {
            assert_eq!(a.len(), b.len(), "step count");
            for (x, y) in a.iter().zip(b) {
                if x.to_bits() != y.to_bits() {
                    exact = false;
                }
                max_d = max_d.max((x - y).abs());
            }
        }
        assert!(exact, "uniform FDTD GPU != CPU (max|d|={max_d:e})");

        // 18-receiver case (heights appended after the bed): the whole run must
        // stay bit-exact, and appending receivers must not move the first nine
        // recorded series.
        let mut recs18 = recs.clone();
        for p in [
            [0.8, 0.8, 2.2],
            [4.2, 0.8, 2.2],
            [0.8, 3.2, 2.2],
            [4.2, 3.2, 2.2],
            [1.0, 2.0, 0.5],
            [4.0, 2.0, 0.5],
            [2.0, 1.5, 1.2],
            [3.0, 2.5, 1.2],
            [2.5, 2.5, 2.0],
        ] {
            recs18.push(solver.coord_to_voxel(p));
        }
        let cpu18 = solver.simulate(src, &recs18, steps);
        let gpu18 = solver.simulate_with_cuda(src, &recs18, steps, true);
        assert_eq!(gpu18.len(), 18, "18-receiver GPU run");
        let mut max_d18 = 0.0_f64;
        let mut exact18 = true;
        for (a, b) in cpu18.iter().zip(&gpu18) {
            for (x, y) in a.iter().zip(b) {
                if x.to_bits() != y.to_bits() {
                    exact18 = false;
                }
                max_d18 = max_d18.max((x - y).abs());
            }
        }
        assert!(
            exact18,
            "18-receiver uniform FDTD GPU != CPU (max|d|={max_d18:e})"
        );
        for (r, (bed, full)) in gpu.iter().zip(&gpu18).enumerate() {
            for (t, (x, y)) in bed.iter().zip(full).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "receiver {r} step {t}: appending heights moved a bed series"
                );
            }
        }

        // Positive control: perturbing the boundary coefficient must change the
        // GPU field, so the bit-exact comparison is sensitive to `beta_wall`.
        let mut perturbed = solver.clone();
        perturbed.beta_wall += 0.1;
        let gpu_perturbed = perturbed.simulate_with_cuda(src, &recs, steps, true);
        let mut beta_delta = 0.0_f64;
        for (a, b) in gpu.iter().zip(&gpu_perturbed) {
            for (x, y) in a.iter().zip(b) {
                beta_delta = beta_delta.max((x - y).abs());
            }
        }
        assert!(
            beta_delta > 0.0,
            "perturbing beta_wall did not change the GPU field"
        );

        // Production dispatch: the admittance-uniform scene entered through
        // `simulate_scene_boundary_cuda` (the fast path the plus room bake uses
        // for a uniform-material custom room) must be bit-identical to the CPU
        // per-voxel reference, not just the raw kernel above.
        let beta_map = geom.boundary_beta_map(&solver, ROOM_BAND_FDTD);
        let cpu_map = solver
            .simulate_with_beta_map(&beta_map, src, &recs, steps)
            .expect("CPU per-wall reference");
        let gpu_scene = solver
            .simulate_scene_boundary_cuda(&geom, ROOM_BAND_FDTD, src, &recs, steps, true)
            .expect("GPU scene dispatch");
        let mut scene_d = 0.0_f64;
        let mut scene_exact = true;
        for (a, b) in cpu_map.iter().zip(&gpu_scene) {
            for (x, y) in a.iter().zip(b) {
                if x.to_bits() != y.to_bits() {
                    scene_exact = false;
                }
                scene_d = scene_d.max((x - y).abs());
            }
        }
        assert!(
            scene_exact,
            "GPU scene dispatch != CPU per-wall reference (max|d|={scene_d:e})"
        );

        let lines = crate::cuda_report::summary().lines;
        assert!(
            lines.iter().any(|l| l.starts_with("stage fdtd: GPU")),
            "GPU FDTD run did not record stage fdtd: {lines:?}"
        );
        assert!(
            !lines
                .iter()
                .any(|l| l.starts_with("stage fdtd: CPU fallback")),
            "GPU FDTD run fell back to CPU: {lines:?}"
        );
        eprintln!(
            "PROBE-RESULT: uniform FDTD bit-exact; max|d|={max_d:e}; max|d18|={max_d18:e}; \
             beta-perturbation delta={beta_delta:e}; scene-dispatch max|d|={scene_d:e}; \
             stages: {lines:?}"
        );
    }
}

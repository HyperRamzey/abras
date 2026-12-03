//! Stage configuration and the exact ffmpeg command lines each stage emits.
//!
//! Everything here is a pure function of the config, which buys two things:
//! `--dry-run` can print precisely what will run, and the tests can assert the
//! filter strings (a typo in `dither_method` makes ffmpeg fail every render, so
//! it belongs in a test).
//!
//! ## Defaults are loss-neutral on purpose
//!
//! With the stock configuration the pipeline is
//! `decode -> f64 -> downmix -> encode`, with no resampler, no dither and no
//! convolution anywhere: each of those steps is opt-in, one control each. The
//! input side asks ffmpeg for `pcm_f64le`, which is an exact widening of the
//! decoder's `s32` output (all 2^31 integers are representable in f64, and the
//! scale factor is a power of two), so the downmixer sees the source values
//! unchanged.
//!
//! ## Channel identity
//!
//! Every input chain starts with `channelmap=channel_layout=<layout>`, which
//! *relabels* the decoded planes in place instead of letting swresample convert
//! between layouts. `aformat=channel_layouts=` would remix whenever the container's
//! label differs from the order abras resolved (an explicit `--order`, or a layout
//! name read differently), folding a surround channel into the wrong slot. The
//! `<layout>` is the compact WFX mask hex for every mask inside the 32-bit WAV
//! speaker range; the exact BS.2051 9.1.6 bed carries bits 18..21 (`FWL FWR
//! TSL TSR`), which ffmpeg cannot name in a 32-bit mask, so it is declared with
//! ffmpeg's composite name string instead (see [`channel_layout_arg`]).

use crate::enhance::EnhanceCfg;
use crate::error::{Error, Result};
use crate::limiter::{Cfg as LimiterCfg, LimiterStyle};
use crate::mask::format_mask_hex;
use crate::pcm::{BitDepth, Dither, Grid24};
use crate::plus::{PlusCfg, RendererMode};
use crate::probe::{AudioInfo, Caps};
use crate::tp::Ratio;
use crate::transducer::TransducerProfile;
use crate::unmask::UnmaskCfg;
use crate::upmix::UpmixCfg;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Input-side normalization: rate conversion and (optionally) a bit-depth
/// reduction *before* the downmixer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResampleCfg {
    pub enable: bool,
    pub rate: u32,
    /// `None` keeps the source precision. Restricted to what libswresample can
    /// express as a filter format — see [`BitDepth::quantize_note`].
    pub depth: Option<BitDepth>,
    /// soxr precision in bits, 15..=33.
    pub precision: f64,
    /// Dither for the resampler's own quantisation.
    ///
    /// It acts only when an integer `depth` is requested in the same config:
    /// the trailing `aformat` is what pins the resampler's output format, and
    /// therefore the LSB the dither lands on. With no depth the resampler runs
    /// in double and the dither is inert; with a float depth there is no
    /// quantisation to dither (see [`OutCfg::dither`] for the measured
    /// float-output behaviour).
    pub dither: Dither,
    pub cheby: bool,
}

impl Default for ResampleCfg {
    fn default() -> Self {
        Self {
            enable: false,
            rate: 48000,
            depth: None,
            precision: 33.0,
            dither: Dither::None,
            cheby: false,
        }
    }
}

impl ResampleCfg {
    /// Formats a caller may ask for on the input side. 24-bit is deliberately
    /// absent: swresample has no `s24` sample format, so 24-bit only exists at
    /// the encoder.
    pub fn allowed_depths() -> [BitDepth; 4] {
        [BitDepth::S16, BitDepth::S32, BitDepth::F32, BitDepth::F64]
    }

    fn effective_depth(&self) -> Option<BitDepth> {
        self.depth.filter(|d| Self::allowed_depths().contains(d))
    }
}

/// afir's IR auto-gain types, by the exact names ffmpeg parses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Gtype {
    None,
    Peak,
    Dc,
    Gn,
    Ac,
    Rms,
}

impl Gtype {
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            Gtype::None => "none",
            Gtype::Peak => "peak",
            Gtype::Dc => "dc",
            Gtype::Gn => "gn",
            Gtype::Ac => "ac",
            Gtype::Rms => "rms",
        }
    }
}

/// `afir`'s `precision`, fixed to double.
///
/// The convolver and the renderer both run their state and accumulation in f64,
/// and that is an invariant rather than a setting: a 200 ms IR convolved in f32
/// loses the detail a measured headphone correction exists to apply. Bit depth at
/// the *output* is a user choice; arithmetic inside the app is not. There is
/// therefore no `float` option here.
pub const AFIR_PRECISION: &str = "double";

/// Rate the perfect-quality IR chain runs at when nothing else sets the working
/// rate: 48 kHz, the rate the operator's mpv graph resamples to and the rate a
/// measured headphone correction is normally authored at.
pub const IR_CHAIN_RATE: u32 = 48_000;

/// libswresample options for the IR chain's rate conversion, verbatim from the
/// operator's mpv graph: a Kaiser-windowed sinc with 256 taps per phase, a
/// 12-bit phase shift, 0.98 cutoff and beta 16, emitting planar double
/// (`osf=dblp`) so the convolution never sees an integer sample.
pub const IR_RESAMPLE_OPTS: &str =
    "filter_size=256:phase_shift=12:cutoff=0.98:filter_type=kaiser:kaiser_beta=16:osf=dblp";

/// Linear-phase headphone correction, applied per input channel before the
/// downmixer — the same thing `mpv`'s
/// `af=lavfi=[amovie=ir.wav[ir2];[in][ir2]afir=...]` does.
///
/// The IR stage is the operator's perfect-quality chain: the main path is
/// converted to planar f64 and resampled with [`IR_RESAMPLE_OPTS`] to
/// [`IR_CHAIN_RATE`] (or the configured working rate), the IR is read as planar
/// f64 mono, and `afir` runs at [`AFIR_PRECISION`] with `minp=512:maxp=4096`
/// partitions. Knobs left `None` are *omitted* from the filter string so
/// ffmpeg's own defaults apply for them, which is what keeps parity with an mpv
/// config that leaves the same knobs unset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IrCfg {
    pub enable: bool,
    pub file: Option<PathBuf>,
    /// `irnorm`, -1..=2. `-1` = no auto gain (raw IR), which is what a measured
    /// correction filter needs.
    pub irnorm: Option<f64>,
    pub gtype: Option<Gtype>,
    pub wet: Option<f64>,
    pub dry: Option<f64>,
    pub length: Option<f64>,
    pub link: Option<bool>,
    pub minp: u32,
    pub maxp: u32,
}

impl Default for IrCfg {
    fn default() -> Self {
        Self {
            enable: false,
            file: None,
            irnorm: Some(-1.0),
            gtype: None,
            wet: Some(1.0),
            dry: None,
            length: None,
            link: None,
            // The operator's perfect-quality partition pair: 512-sample head
            // partition, 4096-sample tail partitions.
            minp: 512,
            maxp: 4096,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum OutFormat {
    /// FLAC, written by ffmpeg's own encoder.
    ///
    /// Depth is 16 or 24 bit integer. ffmpeg's encoder advertises `s16 s32` as
    /// its input sample formats and derives the stream's bits-per-sample from what
    /// it is fed: fed 24-bit samples it writes a genuine `bps=24` stream, and
    /// decoding that stream returns the input bytes exactly (`flac -t` says ok).
    /// It cannot carry 32-bit PCM — fed true 32-bit it still writes bps=24 and
    /// drops the low byte of every sample — so 32-bit output is WAV only, and
    /// asking for 32-bit FLAC is rejected rather than quietly downgraded.
    ///
    /// `level` is ffmpeg's FLAC compression level, 0..=12 (12 packs smallest);
    /// 13 is refused by the encoder at init, which `abras --caps` demonstrates.
    Flac {
        level: u32,
    },
    Wav,
    /// Write no file at all. This is what live monitoring uses: the same pump,
    /// the same filters and the same downmixer, with the samples handed to a
    /// device instead of an encoder — so what you hear is what a render produces
    /// rather than a second implementation of the chain.
    Null,
}

impl OutFormat {
    pub fn label(&self) -> String {
        match self {
            OutFormat::Flac { level } => format!("FLAC (level {level})"),
            OutFormat::Wav => "WAV".to_string(),
            OutFormat::Null => "no file (monitor only)".to_string(),
        }
    }
    pub fn extension(&self) -> &'static str {
        match self {
            OutFormat::Flac { .. } => "flac",
            OutFormat::Wav => "wav",
            OutFormat::Null => "",
        }
    }

    /// True when nothing is written to disk.
    pub fn is_null(&self) -> bool {
        matches!(self, OutFormat::Null)
    }
}

/// Output-side encoding, including the optional second resample.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutCfg {
    pub format: OutFormat,
    pub depth: BitDepth,
    /// `None` = passthrough: no resampling, output at the working rate.
    pub resample: Option<u32>,
    pub precision: f64,
    /// Dither for the final quantisation.
    ///
    /// It can only ride an integer sample format: ffmpeg's `aresample` applies
    /// `dither_method` while converting to `s16`/`s32`, and a float `depth`
    /// (`f32`/`f64`) leaves it inert. Measured with FFmpeg 9.0.2 on a 0.1 s
    /// stereo `f64le` input: `-af aresample=dither_method=triangular` writing
    /// `pcm_f32le` produced a byte-identical file to the same command without
    /// the filter (same MD5). A float depth plus an ffmpeg dither is therefore
    /// accepted but does nothing (the in-app Wannamaker shaper is refused for
    /// float depths by [`OutCfg::validate`]); dither needs an integer depth.
    pub dither: Dither,
    pub copy_metadata: bool,
    pub overwrite: bool,
    /// `-filter_complex_threads`; 1 keeps a multi-file batch from oversubscribing
    /// the CPU with one slice-threaded ffmpeg per file.
    pub filter_threads: Option<u32>,
}

impl Default for OutCfg {
    fn default() -> Self {
        Self {
            format: OutFormat::Flac { level: 8 },
            depth: BitDepth::S24,
            resample: None,
            precision: 33.0,
            dither: Dither::None,
            copy_metadata: true,
            overwrite: false,
            filter_threads: None,
        }
    }
}

impl OutCfg {
    /// True when abras runs its own in-app [`crate::pcm::PcmQuantizer`] (all non-resampled
    /// 24-bit outputs, plus non-resampled 16-bit outputs using `Dither::Wannamaker`).
    pub fn in_app_quantize(&self, work_rate: u32) -> bool {
        if self.format.is_null() || self.resample.is_some_and(|r| r != work_rate) {
            return false;
        }
        self.depth == BitDepth::S24 || (self.depth == BitDepth::S16 && self.dither.is_in_app_only())
    }

    /// Validate a format/depth pair against what is actually available.
    pub fn validate(&self, caps: &Caps) -> Result<()> {
        if self.format.is_null() {
            return Ok(());
        }
        if self.dither.is_in_app_only() && !matches!(self.depth, BitDepth::S16 | BitDepth::S24) {
            return Err(Error::msg(format!(
                "dither '{}' is an integer psychoacoustic noise shaper for 16-bit or 24-bit \
                 output (not {}).",
                self.dither.ffmpeg_name(),
                self.depth.label()
            )));
        }
        if self.depth == BitDepth::S24 && !Grid24::supports(self.dither) {
            return Err(Error::msg(format!(
                "dither '{}' is not available for 24-bit output: ffmpeg's noise-shaped \
                 dithers go unstable at 24 bits. Use none, rectangular, triangular, \
                 triangular_hp or wannamaker, or 16-bit output for ffmpeg noise shaping.",
                self.dither.ffmpeg_name()
            )));
        }
        if let OutFormat::Flac { level } = &self.format {
            if self.depth.is_float() {
                return Err(Error::msg(
                    "FLAC is integer-only; choose WAV for float output",
                ));
            }
            if !matches!(level, 0..=12) {
                // Measured against ffmpeg n9.0.2: 0..=12 encode, 13 and up fail at
                // encoder init with "invalid compression level". The reference flac
                // CLI's -0..-8 presets are a different scale and no longer in play.
                return Err(Error::msg(
                    "FLAC compression level must be 0..=12 (ffmpeg's FLAC encoder; \
                     12 is the smallest file, 13 is refused)",
                ));
            }
            if self.depth == BitDepth::S24 && !caps.flac24 {
                return Err(Error::msg(
                    "this ffmpeg was not verified able to write a lossless 24-bit FLAC \
                     (run `abras --caps` for the reason). Use '--depth 16', or \
                     '--format wav --depth 24' which never touches the FLAC encoder.",
                ));
            }
            if self.depth == BitDepth::S32 {
                return Err(Error::msg(
                    "32-bit FLAC is not available: ffmpeg's FLAC encoder writes at \
                     most 24-bit and drops the low byte of every 32-bit sample, so \
                     the file would be labelled 24-bit while looking 32-bit. Use \
                     '--format flac --depth 24' for the lossless int file, or \
                     '--format wav --depth 32' / '--depth f32' for the full width \
                     of the DSP output.",
                ));
            }
        }
        if self.resample == Some(0) {
            return Err(Error::msg("output sample rate must be > 0"));
        }
        Ok(())
    }
}

/// Versioned 18-position channel order.
///
/// [`RenderCfg::order`] is the legacy `Vec<Slot>`: twelve bed positions, and the
/// serialized form every existing config file already uses. A layout with
/// above-horizon channels (`7.1.4`'s `TFL TFR TBL TBR`, or any of the other
/// WFX height positions) cannot be expressed in that type, so it is written in
/// this tagged form instead of widening the slot enum under old files. An old
/// config has no `order_v2` and deserializes unchanged; a new one states its
/// version explicitly, and [`RenderCfg::order_v2`] takes precedence when both
/// are present.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrderV2 {
    /// Schema version. Only [`OrderV2::VERSION`] is accepted.
    pub version: u8,
    /// Interleaved channel order, in the exact order the decoder emits.
    pub channels: Vec<crate::mask::Speaker>,
}

impl OrderV2 {
    pub const VERSION: u8 = 2;

    pub fn new(channels: Vec<crate::mask::Speaker>) -> Self {
        Self {
            version: Self::VERSION,
            channels,
        }
    }

    pub fn is_supported(&self) -> bool {
        self.version == Self::VERSION
    }

    /// WFX mask this order names, heights included.
    pub fn mask(&self) -> u32 {
        crate::mask::mask_of_speakers(&self.channels)
    }
}

/// How the pre-HRTF order-7 bus (`--input-ambisonic`) reaches the renderer.
///
/// The bus itself is 64 ACN/N3D channels. There is no speaker bed in the file,
/// so a bed render always begins with the fixed mode-matching + max-rE decode
/// ([`crate::hoa::HoaBedDecoder`]) to the 7.1.4/9.1.6 layout named by
/// [`RenderCfg::upmix`]. This enum decides *whether* that decode and the Plus
/// room renderer run, or whether the bus goes straight to the anechoic MagLS
/// binaural decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AmbisonicRouting {
    /// The CLI's historical behaviour: a room selection (`--room` other than
    /// anechoic, or `--room-json`) selects the bed decode + Plus render; no
    /// room keeps the direct anechoic MagLS decode. The default, so a config
    /// written before the routing flag existed keeps its exact behaviour.
    #[default]
    #[serde(rename = "auto")]
    Auto,
    /// Always the anechoic order-7 MagLS binaural decode. A room selection is
    /// refused rather than silently dropped.
    #[serde(rename = "hoa7")]
    Hoa7Binaural,
    /// Always the bit-exact bed decode into the `--upmix-layout` bed
    /// (7.1.4/9.1.6), followed by the Plus renderer. The room may be anechoic:
    /// the renderer still applies the selected head to the bed.
    #[serde(rename = "bed-auto")]
    BedAuto,
}

impl AmbisonicRouting {
    /// Every routing token, in the order the CLI help lists them.
    pub const ALL: [Self; 3] = [Self::Auto, Self::Hoa7Binaural, Self::BedAuto];

    /// Stable token for config files, profiles and the CLI value parser.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Hoa7Binaural => "hoa7",
            Self::BedAuto => "bed-auto",
        }
    }

    /// Parse [`Self::as_str`]'s token, plus the one obvious alias.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "hoa7" | "hoa7-binaural" | "binaural" => Some(Self::Hoa7Binaural),
            "bed-auto" | "bed_auto" | "bed" => Some(Self::BedAuto),
            _ => None,
        }
    }
}

/// Everything one render needs.
///
/// `Default` is written by hand, not derived: a derived default leaves `block`
/// and `queue_blocks` at zero, and zero is not a working geometry (see
/// [`RenderCfg::default`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderCfg {
    /// Binaural renderer engine (`Plus`).
    #[serde(default)]
    pub renderer: RendererMode,
    /// Acoustic parameters of the Plus renderer.
    #[serde(default)]
    pub plus: PlusCfg,
    /// Optional custom 3D room acoustics JSON file (`--room-json <PATH>`) for the Plus hybrid solver.
    #[serde(default)]
    pub room_json: Option<PathBuf>,
    /// Optional 3D head/pinna Wavefront `.obj` scan (`--head-mesh <FILE.obj>`) for exact FMM-BEM Helmholtz HRTF.
    #[serde(default)]
    pub head_mesh: Option<PathBuf>,
    /// Decode the input as the pre-HRTF order-7 ACN/N3D bus (`--input-ambisonic`).
    ///
    /// The file must be the 64-channel 32-bit-float WAV the `hoa7-bus` bridge mode
    /// writes: order-7, ACN, N3D, unity gain, the stream's own rate, no head applied.
    /// With no room selected the bus is decoded straight to binaural L/R on the
    /// hoa7 MagLS grid with the selected head (measured `--sofa` > BEM `--head-mesh` >
    /// snowman, the same precedence as `--upmix-layout hoa7`). With a room selected
    /// (`--room-json`, or any `--room` preset other than anechoic) the bus is first
    /// decoded to the configured 7.1.4/9.1.6 bed and the Plus renderer applies the
    /// room and the selected head to that bed. The 2.0 upmixer is refused in both
    /// cases, and the normal mastering stages follow. An explicit flag rather than
    /// 64-channel auto-detection: a
    /// 64-channel WAV is otherwise refused as an unknown speaker layout, and one flag
    /// in a batch says what every input is. A 16-channel file is refused as the
    /// 9.1.6 bed, not mistaken for the bus. The routing itself is chosen by
    /// [`RenderCfg::ambisonic_routing`]: `auto` keeps the room rule above,
    /// `hoa7` forces the anechoic binaural decode (a room is refused), and
    /// `bed-auto` builds the bed decode + Plus render even with an anechoic room.
    #[serde(default)]
    pub input_ambisonic: bool,
    /// Routing of the `input_ambisonic` bus: `auto` (room selects the bed,
    /// no room is the anechoic decode), `hoa7` (always anechoic binaural), or
    /// `bed-auto` (always the bit-exact 7.1.4/9.1.6 bed decode + Plus render).
    #[serde(default)]
    pub ambisonic_routing: AmbisonicRouting,
    /// Optional phase-coherent 2.0 -> 7.1 PAE upmixer feeding Plus (off by default).
    #[serde(default)]
    pub upmix: UpmixCfg,
    /// Optional shared-STN virtual bass + micro-detail enhancer (off by default).
    #[serde(default)]
    pub enhance: EnhanceCfg,
    /// Optional Moore-2016 ERB auditory-model perceptual unmasking EQ (off by default).
    #[serde(default)]
    pub unmask: UnmaskCfg,
    /// Optional RBass-class time-domain virtual bass enhancement for the mastering
    /// tail (off by default; zero latency, so it never moves PDC).
    #[serde(default)]
    pub vbe: crate::vbe::VbeCfg,
    /// Optional multi-scale Retinex micro-detail enhancer (off by default; one
    /// sample of latency when engaged, so it is declared as PDC).
    #[serde(default)]
    pub retinex: crate::retinex::RetinexCfg,
    pub resample: ResampleCfg,
    pub ir: IrCfg,
    pub out: OutCfg,
    /// Override the decoder-reported channel order (interleaved order).
    /// Legacy 12-position form; `order_v2` supersedes it when present.
    pub order: Option<Vec<crate::mask::Slot>>,
    /// Versioned 18-position order for layouts with above-horizon channels.
    /// Absent from a serialized config unless an order used it, so old config
    /// files keep their exact shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_v2: Option<OrderV2>,
    /// Frames per processing block.
    pub block: usize,
    /// Blocks allowed to be in flight between the decode, DSP and encode stages.
    ///
    /// This is the whole memory bound of a render: peak is roughly
    /// `queue_blocks * block * channels * 8` bytes per file, so a 3-hour object-audio
    /// concert streams at the same cost as a 3-second clip. Deep enough to absorb
    /// a scheduler hiccup, shallow enough that cancelling does not wait for a
    /// queue to drain.
    pub queue_blocks: usize,
    /// Strip DC before the gain trim and the limiter, with a 5 Hz first-order blocker.
    ///
    /// Off by default, and off is the untouched path. What is worth catching is DC
    /// that came in from the source or from an IR that was not mean-free: the 7.1
    /// matrix sums eight channels into two, and carries an input offset at +5.179 on
    /// the left, where it reads to the limiter as level.
    pub dc_block: bool,
    /// Which audio stream to take, 0-based.
    pub stream: usize,
    /// Over-sampling ratio the true peak is measured at, for every render.
    ///
    /// Measured always rather than behind a flag: it is the one number in a report that
    /// says something about the signal instead of about the pipeline, and the cost is
    /// [`Ratio::mac_per_sample`] multiply-adds per sample per channel — 48 at the
    /// default x4, which is a fraction of what the downmixer already does.
    ///
    /// The reading is of the signal the encoder receives, so it is the same number a
    /// BS.1770 consumer gets from the finished file, not a pre-limiter estimate.
    #[serde(default)]
    pub true_peak: Ratio,
    /// True-peak limiter, applied after the downmixer and before the encoder.
    ///
    /// On by default (at `-1.0 dBTP`, matching [`LimiterCfg::default`]). When enabled it
    /// is the last thing that touches the samples, because a ceiling asserted before the
    /// last gain stage is not a ceiling.
    #[serde(default)]
    pub limiter: LimiterCfg,
    /// Gain staging: one constant multiplier applied to every sample, in dB, before the
    /// limiter and the encoder.
    ///
    /// This is the level half of a setpoint. It is a separate step from the ceiling on
    /// purpose: a constant gain costs nothing and changes no shape, while a ceiling does
    /// both, so the level work belongs here and the limiter keeps only the peaks.
    #[serde(default)]
    pub output_gain_db: f64,
    /// Optional Klippel + King–Agerkvist electro-mechanical-thermal transducer assessment.
    #[serde(default)]
    pub transducer: TransducerProfile,
    /// Operator loudspeaker calibration for the transducer assessment: voice-coil
    /// resistance, sensitivity and reference SPL. Disabled by default, so every built-in
    /// profile keeps its own electrical parameters bit-for-bit; a disabled calibration
    /// is a no-op in [`crate::transducer::TransducerParams::calibrated`].
    #[serde(default)]
    pub transducer_calibration: crate::transducer::TransducerCalibration,
    /// Hash every finished output, twice over: the samples handed to the encoder
    /// (container-independent, so a WAV and a FLAC of one render agree) and the file on
    /// disk (what `sha256sum` prints, so the number is checkable with a tool the user
    /// already has). See [`crate::pipeline::Report::file_sha256`].
    pub sha256: bool,
}

/// `ABRAS_SABOTAGE_RENDER_CFG_ZERO_GEOMETRY=1`: make `RenderCfg::default` return
/// the pre-fix derived default (zero block and queue). Test-only; the shipped
/// build compiles this to `false`.
#[cfg(test)]
fn sabotage_derived_default() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RENDER_CFG_ZERO_GEOMETRY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn sabotage_derived_default() -> bool {
    false
}

/// `ABRAS_SABOTAGE_AFIR_CHAIN=1`: emit the pre-feature afir line — float
/// precision and 4096/4096 partitions — so the perfect-quality chain tests can
/// be shown red. Test-only; the shipped build compiles this to `false`.
#[cfg(test)]
fn afir_chain_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_AFIR_CHAIN").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn afir_chain_sabotage() -> bool {
    false
}

impl Default for RenderCfg {
    /// A configuration that renders, not a blank struct. Every routing, DSP and
    /// mastering field keeps its own default; the two stage-geometry fields do
    /// not, because their type defaults are `0` and `0` is not a schedule. The
    /// pipeline used to clamp a zero block to one frame, which made a one-second
    /// file 44,100 blocks: the per-block pipeline cost was paid once per sample,
    /// and a two-render determinism test ran for minutes instead of seconds.
    fn default() -> Self {
        // SABOTAGE (env-gated, test-only): the pre-fix derived default, which
        // left both stage-geometry fields at zero. Together with the restored
        // clamp (`ABRAS_SABOTAGE_PIPELINE_ZERO_BLOCK=1`) this reproduces the
        // batch hang: one frame per block for a whole file.
        let (block, queue_blocks) = if sabotage_derived_default() {
            (0, 0)
        } else {
            (4096, 16)
        };
        Self {
            renderer: Default::default(),
            plus: Default::default(),
            room_json: None,
            head_mesh: None,
            input_ambisonic: false,
            ambisonic_routing: AmbisonicRouting::Auto,
            upmix: Default::default(),
            enhance: Default::default(),
            unmask: Default::default(),
            vbe: Default::default(),
            retinex: Default::default(),
            resample: Default::default(),
            ir: Default::default(),
            out: Default::default(),
            order: None,
            order_v2: None,
            block,
            queue_blocks,
            dc_block: false,
            stream: 0,
            true_peak: Default::default(),
            limiter: Default::default(),
            output_gain_db: 0.0,
            transducer: Default::default(),
            transducer_calibration: Default::default(),
            sha256: false,
        }
    }
}

impl RenderCfg {
    /// The defaults a bare command line produces — the same values as
    /// [`RenderCfg::default`].
    pub fn with_defaults() -> Self {
        Self::default()
    }

    /// One number, two effects: the file is trimmed by `db` and the true-peak ceiling is
    /// set to `db` dBTP.
    ///
    /// This is what the panel's setpoint means. -4 leaves the file 4 dB quieter and puts
    /// nothing above -4 dBTP, and it is two mechanisms doing it: a constant gain takes the
    /// level off every sample, which costs nothing and bends nothing, and the limiter is
    /// left with only the peaks that survive the trim. Asking a ceiling to do the level
    /// work as well is how a limiter ends up riding gain through 94 % of a file rather than
    /// catching peaks in it.
    pub fn apply_setpoint(&mut self, db: f64) {
        self.output_gain_db = db;
        self.limiter.ceiling_db = db;
        self.limiter.enable = true;
    }
}

/// What the input stage will actually do, after reconciling the config with the
/// source. `Noop` means "enabled, but there is nothing to do", which the report
/// says out loud instead of pretending a resampler ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputStage {
    Passthrough,
    Noop,
    Soxr,
    SoxrAndDepth,
    DepthOnly,
    /// `--input-ambisonic`: the 64-channel order-7 bus is read directly as f32 and
    /// decoded to binaural L/R; there is no ffmpeg input child and no speaker layout.
    Ambisonic,
}

impl InputStage {
    pub fn label(self) -> &'static str {
        match self {
            InputStage::Passthrough => "decode only",
            InputStage::Noop => "enabled, no-op (same rate, no dither)",
            InputStage::Soxr => "soxr resample",
            InputStage::SoxrAndDepth => "soxr resample + depth",
            InputStage::DepthOnly => "depth only",
            InputStage::Ambisonic => "order-7 ACN/N3D bus decode (no input child)",
        }
    }
}

/// The `channel_layout` argument for `channelmap`.
///
/// Bits 18..21 (`FWL FWR TSL TSR`) sit above the 32-bit WAV speaker range and
/// are ABRAS-internal, so ffmpeg's 32-bit vocabulary cannot name them: a
/// compact hex mask containing them decodes as `unknown`. When the mask carries
/// any extension bit, emit ffmpeg's composite name string instead. The exact
/// BS.2051 bed has one canonical stream order (the yaml order) and is emitted
/// in it; any other extension set is emitted in ascending bit order, which is
/// the order `OrderV2` produces for that set. WFX-only masks keep the compact
/// hex, which ffmpeg labels natively.
///
/// `WL`/`WR` are ffmpeg's names for `FWL`/`FWR`; the composite string was
/// verified against `ffmpeg -channel_layout` acceptance.
///
/// Sabotage `ABRAS_SABOTAGE_CHANNELMAP_HEX_EXT=1` restores the compact hex for
/// extension masks, so the composite-layout test goes red.
pub fn channel_layout_arg(mask: u32) -> String {
    let ext = crate::dsp::CH_FWL | crate::dsp::CH_FWR | crate::dsp::CH_TSL | crate::dsp::CH_TSR;
    if mask & ext == 0 || channelmap_hex_ext_sabotage() {
        return format_mask_hex(mask);
    }
    let names: Vec<&str> = if mask == crate::dsp::MASK_9_1_6_BS2051 {
        crate::mask::LAYOUT_9_1_6_BS2051
            .iter()
            .map(|speaker| speaker.external_name())
            .collect()
    } else {
        crate::mask::Speaker::ALL
            .iter()
            .filter(|speaker| mask & speaker.bit() != 0)
            .map(|speaker| speaker.external_name())
            .collect()
    };
    names.join("+")
}

/// Test hook: `ABRAS_SABOTAGE_CHANNELMAP_HEX_EXT=1` emits the compact hex even
/// when the mask carries the BS.2051 extension bits, restoring the pre-fix
/// `unknown` layout label. The composite-layout test must go red.
fn channelmap_hex_ext_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_CHANNELMAP_HEX_EXT")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Decide + build the filter steps for the input chain. Steps are joined with
/// `,` for `-af`, or embedded in a `-filter_complex` when the IR stage is on.
pub fn input_stage(cfg: &RenderCfg, info: &AudioInfo, mask: u32) -> (InputStage, Vec<String>) {
    let want_rate = cfg.resample.enable && cfg.resample.rate != info.sample_rate;
    let want_dither = cfg.resample.enable && cfg.resample.dither != Dither::None;
    let depth = if cfg.resample.enable {
        cfg.resample.effective_depth()
    } else {
        None
    };
    // A depth request is dropped only when it provably cannot change anything. swresample
    // computes in double, so asking for `f64` is not a step at all.
    //
    // Nothing else is dropped. The probe reports a bit *width*, not a sample format, so a
    // file with bits=32 could be `s32` or `flt` or `flt64`, and `--depth s32` on the float
    // one is exactly the conversion the caller named. What the old condition did was drop
    // `s32` for every source that was *not* 32-bit — the one case where the step is
    // guaranteed to do something — so a user asking for 32-bit output of a 24-bit file got
    // the file back unchanged and a chain line that no longer matched the command. A
    // redundant filter argument costs one parse; a requested depth that silently evaporates
    // costs the render.
    let depth = depth.filter(|d| !matches!(d, BitDepth::F64));

    let stage = match (want_rate || want_dither, depth.is_some()) {
        (true, true) => InputStage::SoxrAndDepth,
        (true, false) => InputStage::Soxr,
        (false, true) => InputStage::DepthOnly,
        (false, false) if cfg.resample.enable => InputStage::Noop,
        (false, false) => InputStage::Passthrough,
    };

    // Declared identity of the decoded stream; first so every later filter sees a
    // known layout. A relabel, never a conversion: see the module docs.
    let mut steps = vec![format!(
        "channelmap=channel_layout={}",
        channel_layout_arg(mask)
    )];

    match stage {
        InputStage::Passthrough | InputStage::Noop => {}
        InputStage::Soxr | InputStage::SoxrAndDepth => {
            // Without this, an integer source reaches soxr as float32 and the
            // precision asked for below is not the one delivered.
            steps.push("aformat=sample_fmts=dbl".into());
            let dither_arg = if cfg.resample.dither.is_in_app_only() {
                "triangular"
            } else {
                cfg.resample.dither.ffmpeg_name()
            };
            let mut s = format!(
                "aresample={}:resampler=soxr:precision={}:dither_method={}",
                cfg.resample.rate, cfg.resample.precision, dither_arg
            );
            if cfg.resample.cheby {
                s.push_str(":cheby=true");
            }
            steps.push(s);
        }
        InputStage::DepthOnly => {
            let dither_arg = if cfg.resample.dither.is_in_app_only() {
                "triangular"
            } else {
                cfg.resample.dither.ffmpeg_name()
            };
            steps.push(format!("aresample=dither_method={dither_arg}"));
        }
        // Never produced here: `plan_ambisonic_file` sets it directly and builds no
        // ffmpeg filter steps at all (the bus has no input child).
        InputStage::Ambisonic => {}
    }

    if let Some(d) = depth {
        // Also load-bearing for the dither above: this aformat pins the
        // resampler's output format, and therefore the LSB the dither lands on.
        // Measured on FFmpeg 9.0.2 (0.1 s 997 Hz stereo, 48 kHz -> 44.1 kHz):
        // with this trailing s16 aformat the dithered and undithered chains
        // write different bytes; with a double output they are byte-identical.
        if !input_depth_aformat_sabotage() {
            steps.push(format!("aformat=sample_fmts={}", d.swr_fmt()));
        }
    }

    (stage, steps)
}

/// The IR chain's main-path steps: planar f64 in, Kaiser-windowed rate
/// conversion to `rate`, planar f64 out.
///
/// This is the operator's `aformat=sample_fmts=dblp,aresample=48000:
/// filter_size=256:phase_shift=12:cutoff=0.98:filter_type=kaiser:kaiser_beta=16:
/// osf=dblp` stage. The rate is a parameter rather than the literal 48000 so an
/// explicit `--rate` and a device-clocked monitor stay honest; a file render
/// with IR enabled and no explicit rate uses [`IR_CHAIN_RATE`].
pub fn ir_chain_steps(rate: u32) -> String {
    format!("aformat=sample_fmts=dblp,aresample={rate}:{IR_RESAMPLE_OPTS}")
}

/// afir options, in the order mpv writes them, omitting what the user left alone.
pub fn afir_filter(cfg: &IrCfg) -> String {
    let mut f = String::from("afir=irfmt=mono");
    if let Some(v) = cfg.irnorm {
        f.push_str(&format!(":irnorm={v}"));
    }
    if let Some(g) = cfg.gtype {
        f.push_str(&format!(":gtype={}", g.ffmpeg_name()));
    }
    if let Some(v) = cfg.wet {
        f.push_str(&format!(":wet={v}"));
    }
    if let Some(v) = cfg.dry {
        f.push_str(&format!(":dry={v}"));
    }
    if let Some(v) = cfg.length {
        f.push_str(&format!(":length={v}"));
    }
    if let Some(l) = cfg.link {
        f.push_str(&format!(":irlink={}", if l { "true" } else { "false" }));
    }
    if afir_chain_sabotage() {
        // SABOTAGE (env-gated, test-only): the pre-feature line.
        f.push_str(&format!(
            ":minp={}:maxp={}:precision=float",
            cfg.maxp, cfg.maxp
        ));
    } else {
        f.push_str(&format!(":minp={}:maxp={}", cfg.minp, cfg.maxp));
        f.push_str(&format!(":precision={AFIR_PRECISION}"));
    }
    f
}

/// Command line for the producing (decode) child. Reads PCM to us on stdout as
/// interleaved `f64le`, `mask.count_ones()` channels, source rate (or the
/// resampled rate).
pub fn input_args(
    cfg: &RenderCfg,
    info: &AudioInfo,
    mask: u32,
    src: &Path,
    ir_info: Option<&AudioInfo>,
) -> Result<(Vec<OsString>, u32, usize)> {
    let (_, steps) = input_stage(cfg, info, mask);
    let work_rate = effective_input_rate(cfg, info);
    let channels = mask.count_ones() as usize;

    let mut args: Vec<OsString> = vec!["-v".into(), "error".into(), "-nostdin".into()];
    if let Some(t) = cfg.out.filter_threads {
        args.push("-filter_complex_threads".into());
        args.push(t.to_string().into());
    }
    args.push("-i".into());
    args.push(crate::util::ffmpeg_path_arg(src));

    if cfg.ir.enable {
        if cfg.ir.minp == 0 || cfg.ir.minp > cfg.ir.maxp {
            return Err(Error::msg(format!(
                "IR partition bounds require 0 < minp <= maxp, got minp={} maxp={}",
                cfg.ir.minp, cfg.ir.maxp
            )));
        }
        let ir_path = cfg
            .ir
            .file
            .as_ref()
            .ok_or_else(|| Error::msg("IR calibration is enabled but no IR file is set"))?;
        args.push("-i".into());
        args.push(crate::util::ffmpeg_path_arg(ir_path));

        // afir convolves in the main path's time base; an IR recorded at another
        // rate is brought to it, which is the only case where we resample an IR.
        // Convert to planar double-precision mono first so integer PCM IRs reach volume
        // and soxr in f64 without precision loss, matching AFIR_PRECISION = "double"
        // and the operator chain's `aformat=sample_fmts=dblp`.
        let mut ir_steps = vec!["aformat=sample_fmts=dblp:channel_layouts=mono".to_string()];
        if let Some(i) = ir_info
            && i.sample_rate != work_rate
        {
            // The calibration gain, and the reason it is not optional.
            //
            // A resampler treats an impulse response as the *signal* it is: the
            // 96 kHz boxcar of height h comes out the far side as a 48 kHz boxcar of
            // the same height h and half the taps. Physically that is the same
            // acoustic response, but afir's raw convolution (`irnorm=-1`, which is
            // what a measured correction filter needs, and the default here) sums
            // taps without the sample period, so half the taps means half the gain:
            // an IR authored at 96 kHz comes out 6.02 dB quieter at 48 kHz than the
            // identical IR convolved at its own rate. Nothing about the file changed
            // except the rate it was recorded at, and the level did.
            //
            // Measured on the installed FFmpeg 9.0.2, one boxcar IR of height 0.002
            // over 1000 samples at 96 kHz, 100 Hz probe tone, `irnorm=-1`:
            //   IR resampled to 48 kHz                    -44.095 dB
            //   same IR convolved at native 96 kHz        -38.052 dB   <- reference
            //   resampled + this volume= factor           -38.075 dB   <- matches
            // Multiplying by `f_ir / f_work` (here 2, +6.02 dB) restores the
            // native-rate answer. It goes BEFORE the aresample, because the
            // expression reads the sample rate of the stream at that point in the
            // chain, and after the resampler it would read the target rate and apply
            // a factor of 1 — a no-op that looks like it was applied.
            //
            // Only when the IR is really being moved, and only when nothing else is
            // already fixing the level: with `irnorm` >= 0, or left unset (affirming
            // afir's own default of 1), afir normalizes the IR itself and this factor
            // would be a 6 dB error of its own.
            if cfg.ir.irnorm.is_some_and(|v| v < 0.0) {
                ir_steps.push(format!(
                    "volume=volume='sample_rate/{work_rate}':precision=double:eval=once"
                ));
            }
            ir_steps.push(format!(
                "aresample={}:resampler=soxr:precision=33:dither_method=none",
                work_rate
            ));
        }
        // The IR stage owns the perfect-quality format/rate chain: whatever the input
        // stage produced (source rate, soxr rate, or a dithered integer depth) is
        // brought to planar f64 at the working rate with the operator's Kaiser swr
        // settings before any convolution.
        let mut main = steps.clone();
        main.push(ir_chain_steps(work_rate));
        let graph = format!(
            "[0:a:{}]{}[am];[1:a:0]{}[ir];[am][ir]{}[o]",
            cfg.stream,
            main.join(","),
            ir_steps.join(","),
            afir_filter(&cfg.ir)
        );
        args.push("-filter_complex".into());
        args.push(graph.into());
        args.push("-map".into());
        args.push("[o]".into());
    } else {
        // Always pass -af, even when the only step is the layout declaration:
        // for a container that reports no layout it pins the channel count we
        // expect instead of letting the muxer guess.
        args.push("-af".into());
        args.push(steps.join(",").into());
        // The stream that was probed, not whichever one ffmpeg would pick: the
        // layout above is only true of that one.
        args.push("-map".into());
        args.push(format!("0:a:{}", cfg.stream).into());
    }

    args.push("-f".into());
    args.push("f64le".into());
    args.push("-c:a".into());
    args.push("pcm_f64le".into());
    // The literal stdout marker, deliberately not run through ffmpeg_path_arg: see
    // the guard in that function that keeps `./-` from being built out of it.
    args.push("-".into());
    Ok((args, work_rate, channels))
}

/// What the encoder will be fed: interleaved `f64le`, 2 channels, `work_rate`.
pub fn encoder_pump_args(work_rate: u32) -> Vec<String> {
    vec![
        "-f".into(),
        "f64le".into(),
        "-c:a".into(),
        "pcm_f64le".into(),
        "-ar".into(),
        work_rate.to_string(),
        "-ac".into(),
        "2".into(),
        "-i".into(),
        "pipe:0".into(),
    ]
}

/// The encode-side filter, or `None` when the encoder is fed exactly what the DSP
/// produced and has nothing to convert.
///
/// Lives apart from [`output_args`] because the two reasons it exists — a rate change
/// and a dither — are independent, and the third thing it carries (the depth the dither
/// lands on) belongs to the dither rather than to either.
fn encoder_filter(o: &OutCfg, work_rate: u32) -> Option<String> {
    let need_resample = o.resample.is_some_and(|r| r != work_rate);
    // When abras quantizes and dithers in-app (`OutCfg::in_app_quantize`), ffmpeg must not
    // add a second dither pass.
    let need_dither =
        o.dither != Dither::None && !o.in_app_quantize(work_rate) && !o.dither.is_in_app_only();
    if !(need_resample || need_dither) {
        return None;
    }
    let rate = o.resample.unwrap_or(work_rate);
    // The in-app shaper cannot run once ffmpeg owns the resampler: quantization happens
    // after the rate change, inside libswresample. Forcing `none` there truncated the
    // resampled stream undithered. Map the in-app Wannamaker (a 9-tap F-weighted design)
    // to ffmpeg's `f_weighted` at 16-bit; at 24-bit this project refuses ffmpeg's
    // noise-shaped dithers as unstable (`OutCfg::validate`), so fall back to TPDF, the
    // same substitution the input resampler already makes in `input_stage`.
    let ffmpeg_dither = if o.dither.is_in_app_only() {
        match o.depth {
            BitDepth::S16 => "f_weighted",
            _ => "triangular",
        }
    } else {
        o.dither.ffmpeg_name()
    };
    let mut s = if need_resample {
        format!(
            "aresample={rate}:resampler=soxr:precision={}:dither_method={ffmpeg_dither}",
            o.precision,
        )
    } else {
        format!("aresample=dither_method={ffmpeg_dither}")
    };
    // Dither belongs at the depth the file will actually carry.
    //
    // libswresample has no 24-bit sample format, so a 24-bit request lands on s32
    // (`-sample_fmt` in [`output_args`]) and the encoder derives `bps=24` from it. Left
    // alone, the dither is generated and applied at the s32 least significant bit and the
    // low 8 bits are then dropped on the way into the encoder: a dither 48.13 dB (2^8)
    // below the bit it is supposed to straddle. Measured with the installed FFmpeg 9.0.2,
    // feeding a constant equal to a quarter of the 24-bit LSB through this exact chain:
    //   as it was              dither on -> -inf dB, the same file no dither produces
    //   output_sample_bits=24  peak -138.47 dB, RMS -143.61 dB, i.e. real +-1 LSB noise
    // The option is `output_sample_bits`; `out_sample_bits` does not exist on this filter
    // and fails the graph at init, which is worth writing down because the wrong name is
    // the one that circulates.
    //
    // It moves bytes only when there is a dither to place: with `dither_method=none` a
    // 2-second slice of 810.mka hashes identically with and without it
    // (0fa5a4bc18c68f13...), and identically to the plain auto-convert path. So the
    // undithered pipeline is untouched. This changes what dither does, not what
    // undithered audio is.
    if o.depth == BitDepth::S24 {
        s.push_str(":output_sample_bits=24");
    }
    Some(s)
}

/// Command line for the consuming (encode) child — one ffmpeg process, whatever
/// the format.
pub fn output_args(
    cfg: &RenderCfg,
    work_rate: u32,
    out_path: &Path,
    src: &Path,
    caps: &Caps,
) -> Result<Vec<OsString>> {
    let o = &cfg.out;
    o.validate(caps)?;

    if o.format.is_null() {
        // No encoder child at all; the pump hands samples to the tap.
        return Ok(Vec::new());
    }
    let mut args: Vec<OsString> = vec!["-v".into(), "error".into(), "-nostdin".into()];
    if let Some(t) = o.filter_threads {
        args.push("-filter_complex_threads".into());
        args.push(t.to_string().into());
    }
    args.extend(encoder_pump_args(work_rate).into_iter().map(OsString::from));
    if o.copy_metadata {
        // Second input, read for its header/tags only.
        args.push("-i".into());
        args.push(crate::util::ffmpeg_path_arg(src));
    }

    if let Some(f) = encoder_filter(o, work_rate) {
        args.push("-af".into());
        args.push(f.into());
    }
    if o.copy_metadata {
        args.push("-map".into());
        args.push("0:a".into());
        args.push("-map_metadata".into());
        args.push("1".into());
        args.push("-map_metadata:s:0".into());
        args.push(format!("1:s:a:{}", cfg.stream).into());
    }
    args.push("-y".into());

    match &o.format {
        OutFormat::Flac { level } => {
            args.push("-c:a".into());
            args.push("flac".into());
            args.push("-compression_level".into());
            args.push(level.to_string().into());
            // Ask for the depth explicitly instead of letting the encoder pick: a
            // 24-bit request lands on s32 (libswresample has no s24 format) and the
            // encoder then derives bps=24 from it, which is what makes the stream
            // genuinely 24-bit rather than a widened one.
            args.push("-sample_fmt".into());
            args.push(o.depth.swr_fmt().into());
            args.push(crate::util::ffmpeg_path_arg(out_path));
        }
        OutFormat::Wav => {
            args.push("-c:a".into());
            args.push(o.depth.codec().into());
            // A plain RIFF header tops out at 4 GiB; past that ffmpeg writes a broken
            // one and still exits 0. RF64 is used only when needed.
            args.push("-rf64".into());
            args.push("auto".into());
            args.push(crate::util::ffmpeg_path_arg(out_path));
        }
        OutFormat::Null => unreachable!("handled above"),
    }
    Ok(args)
}

/// Plain-language description of what will happen to the samples, in order. The
/// GUI shows this so the loss chain is never something you have to reconstruct
/// from three dropdowns.
pub fn loss_chain(cfg: &RenderCfg, info: &AudioInfo, mask: u32) -> Vec<String> {
    let mut v = Vec::new();
    let (stage, _) = input_stage(cfg, info, mask);
    let work_rate = effective_input_rate(cfg, info);
    v.push(format!(
        "1. decode {} {} ch {} Hz -> f64 (exact widening)",
        info.codec_name, info.channels, info.sample_rate
    ));
    match stage {
        InputStage::Passthrough => {
            v.push("2. input stage: off (source values reach the DSP unchanged)".into())
        }
        InputStage::Noop => v.push(format!("2. input stage: {}", stage.label())),
        InputStage::DepthOnly => v.push(format!(
            "2. input stage: {} ({} Hz kept, dither {})",
            stage.label(),
            info.sample_rate,
            cfg.resample.dither.label()
        )),
        InputStage::Soxr | InputStage::SoxrAndDepth => v.push(format!(
            "2. input stage: {} -> {} Hz, dither {}, precision {} bits",
            stage.label(),
            cfg.resample.rate,
            cfg.resample.dither.label(),
            cfg.resample.precision
        )),
        InputStage::Ambisonic => v.push(format!(
            "2. input stage: {} (64 ch f32 -> f64 exact widening, {} Hz kept)",
            stage.label(),
            info.sample_rate
        )),
    }
    if cfg.ir.enable {
        v.push(format!(
            "3. IR convolution (afir, mono, {}, Kaiser swr -> {work_rate} Hz): {}",
            AFIR_PRECISION,
            cfg.ir
                .file
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<unset>".into())
        ));
    } else {
        v.push("3. IR convolution: off".into());
    }
    let effective_mask = upmix_effective_mask(cfg, mask);
    let mut extras = Vec::new();
    if cfg.upmix.enable && mask == crate::dsp::MASK_STEREO {
        extras.push(cfg.upmix.summary());
    }
    if cfg.enhance.is_enabled() {
        extras.push(cfg.enhance.summary());
    }
    if cfg.unmask.enable {
        extras.push(cfg.unmask.summary());
    }
    if cfg.retinex.is_active() {
        extras.push(cfg.retinex.summary());
    }
    let extra_note = if extras.is_empty() {
        String::new()
    } else {
        format!(" [{}]", extras.join("; "))
    };
    v.push(format!(
        "4. downmix mask {effective_mask:#06x} in {} -> stereo ({}, {}){extra_note}",
        format_mask_order(effective_mask),
        cfg.plus.summary(),
        f64::PRECISION_NAME
    ));
    // 5. the true-peak stage. Printed whether or not it is limiting, because the meter
    // runs either way and a dry run that hides the one stage that measures the file
    // would leave `--dry-run` unable to explain the number in the report.
    let la = cfg.limiter;
    let trim = if cfg.output_gain_db == 0.0 {
        String::new()
    } else {
        format!("output gain {:+.2} dB, ", cfg.output_gain_db)
    };
    let style_note = match la.style {
        LimiterStyle::Transparent => String::new(),
        LimiterStyle::Punchy => {
            if la.clip_drive_db > 0.0 {
                format!(", style punchy (ADAA2 clip {:.1} dB)", la.clip_drive_db)
            } else {
                ", style punchy".to_string()
            }
        }
    };
    v.push(if !la.enable {
        format!(
            "5. {trim}true-peak: meter at {}x ({}), limiter off",
            cfg.true_peak.n(),
            cfg.true_peak.chain()
        )
    } else {
        format!(
            "5. {trim}true-peak: limit to {:.2} dBTP at {}x ({}), lookahead {:.2} ms -> \
             {:.2} ms effective, +{} samples latency, aims {:.2} dB low ({}x meter){style_note}",
            la.ceiling_db,
            la.ratio.n(),
            la.ratio.chain(),
            la.lookahead_ms,
            la.effective_lookahead_ms(work_rate),
            la.latency_samples(work_rate),
            la.guard_db(),
            cfg.true_peak.n(),
        )
    });
    let o = &cfg.out;
    let rate = match o.resample {
        Some(r) if r != effective_input_rate(cfg, info) => {
            format!("soxr -> {r} Hz, dither {}", o.dither.label())
        }
        _ => "no resample".to_string(),
    };
    let grid = if o.in_app_quantize(work_rate) {
        format!(
            " (quantized in-app by abras to {}, dither {})",
            o.depth.label(),
            o.dither.label()
        )
    } else {
        String::new()
    };
    v.push(format!(
        "6. encode {} {}{grid}{}",
        o.format.label(),
        o.depth.label(),
        if rate == "no resample" {
            String::new()
        } else {
            format!(", {rate}")
        },
    ));
    if cfg.transducer != TransducerProfile::None {
        v.push(format!(
            "7. transducer assessment: {} (Klippel + King-Agerkvist ODE, monitor-only)",
            cfg.transducer.label()
        ));
    }
    v
}

/// Rate the DSP sees, given the config and the source.
///
/// Precedence: an explicit input resample (`--rate`, or the rate a monitor run
/// derives from its device) always wins, because that is a decision about the
/// output clock. With IR calibration enabled and no such resample, a file
/// render runs the perfect-quality IR chain at [`IR_CHAIN_RATE`] and the IR
/// stage's own swr stage does the conversion. A monitor run
/// ([`OutFormat::Null`]) is clocked by the device and keeps the source rate
/// instead, so monitoring a 44.1 kHz file on a 44.1 kHz device is not played
/// back at 48 kHz.
pub fn effective_input_rate(cfg: &RenderCfg, info: &AudioInfo) -> u32 {
    if cfg.resample.enable {
        cfg.resample.rate
    } else if cfg.ir.enable && !cfg.out.format.is_null() {
        IR_CHAIN_RATE
    } else {
        info.sample_rate
    }
}

/// Speaker bed the configured upmixer will actually produce, for the loss-chain
/// line. Mirrors `pipeline::upmix_route`: the legacy engine always emits 7.1;
/// the planar engines emit their configured 7.1.4/9.1.6 bed; `hoa7` is the
/// binaural order-7 path and consumes no speaker bed, so the source mask stays
/// as it was.
fn upmix_effective_mask(cfg: &RenderCfg, mask: u32) -> u32 {
    if !cfg.upmix.enable || mask != crate::dsp::MASK_STEREO {
        return mask;
    }
    if loss_chain_mask_sabotage() {
        return crate::dsp::MASK_7_1;
    }
    match cfg.upmix.mode {
        crate::upmix::UpmixMode::Legacy => crate::dsp::MASK_7_1,
        crate::upmix::UpmixMode::ExactItu | crate::upmix::UpmixMode::Immersive3d => {
            match cfg.upmix.layout {
                crate::upmix::UpmixLayout::Surround714 => crate::dsp::MASK_7_1_4,
                crate::upmix::UpmixLayout::Surround916 => crate::dsp::MASK_9_1_6,
                crate::upmix::UpmixLayout::Hoa7 => crate::dsp::MASK_STEREO,
            }
        }
    }
}

/// Test hook: `ABRAS_SABOTAGE_INPUT_DEPTH_AFORMAT=1` omits the trailing depth
/// `aformat`, restoring the chain that leaves a requested input dither with no
/// integer output format to land on. The combined-arm test must go red.
fn input_depth_aformat_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_INPUT_DEPTH_AFORMAT")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test hook: `ABRAS_SABOTAGE_LOSS_CHAIN_MASK_7_1=1` restores the pre-fix
/// constant 7.1 mask for every enabled upmix.
fn loss_chain_mask_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_LOSS_CHAIN_MASK_7_1")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Best-effort order string for a mask, heights included, for the summary line only.
/// Falls back to the legacy slot table when the mask carries a bit this build does
/// not model.
fn format_mask_order(mask: u32) -> String {
    match crate::mask::speakers_from_mask(mask) {
        Some(sp) => crate::mask::format_layout(&sp),
        None => crate::mask::format_order(&order_for_mask(mask)),
    }
}

/// Best-effort inverse of [`crate::mask::mask_of`], for the summary line only.
fn order_for_mask(mask: u32) -> Vec<crate::mask::Slot> {
    use crate::mask::Slot;
    Slot::ALL
        .into_iter()
        .filter(|s| mask & s.bit() != 0)
        .collect()
}

/// Marker trait-ish helper so `loss_chain` prints the same word the DSP reports.
trait PrecisionName {
    const PRECISION_NAME: &'static str;
}
impl PrecisionName for f64 {
    const PRECISION_NAME: &'static str = "float64";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mask::Slot;
    use crate::probe::Caps;

    fn info() -> AudioInfo {
        AudioInfo {
            stream_index: 0,
            codec_name: "truehd".into(),
            profile: Some("Dolby TrueHD".into()),
            sample_rate: 48000,
            channels: 8,
            layout: Some("7.1".into()),
            bits: Some(24),
            duration: 240.0,
        }
    }

    /// `Default` must be a configuration that renders. The derived version left
    /// `block`/`queue_blocks` at zero and the pipeline clamped the block to one
    /// frame, so a 1 s 44.1 kHz file became 44,100 blocks and paid the per-block
    /// pipeline cost once per sample.
    #[test]
    fn render_cfg_default_is_a_working_geometry() {
        let cfg = RenderCfg::default();
        assert_eq!(cfg, RenderCfg::with_defaults());
        assert_eq!(
            cfg.block, 4096,
            "a zero block becomes one frame per block at the pipeline"
        );
        assert_eq!(cfg.queue_blocks, 16);
    }

    #[test]
    fn defaults_emit_no_resampler_at_all() {
        let cfg = RenderCfg::with_defaults();
        let (stage, steps) = input_stage(&cfg, &info(), crate::dsp::MASK_7_1);
        assert_eq!(stage, InputStage::Passthrough);
        // only the layout declaration, no aresample anywhere
        assert_eq!(steps, vec!["channelmap=channel_layout=0x63f".to_string()]);
        assert!(!steps.join(",").contains("aresample"));
    }

    /// The exact BS.2051 bed cannot be named by a 32-bit WAV mask: bits 18..21
    /// are ABRAS-internal, and ffmpeg's 32-bit vocabulary does not label
    /// `WR`/`TSL`/`TSR` at all. The chain must declare ffmpeg's composite name
    /// string in stream order, or the exact bed decodes as `unknown` and no
    /// downstream tool can identify its channels. WFX masks keep the compact
    /// hex, which ffmpeg labels natively.
    ///
    /// Sabotage `ABRAS_SABOTAGE_CHANNELMAP_HEX_EXT=1` restores the hex for
    /// extension masks and this test goes red.
    #[test]
    fn exact_916_bed_declares_the_composite_channel_layout() {
        let composite = "FL+FR+FC+LFE+WL+WR+SL+SR+BL+BR+TFL+TFR+TSL+TSR+TBL+TBR";
        assert_eq!(channel_layout_arg(crate::dsp::MASK_9_1_6_BS2051), composite);
        let (_, steps) = input_stage(
            &RenderCfg::with_defaults(),
            &info(),
            crate::dsp::MASK_9_1_6_BS2051,
        );
        assert_eq!(steps[0], format!("channelmap=channel_layout={composite}"));
        // WFX masks, including the WFX 9.1.6 set, keep the compact hex.
        assert_eq!(channel_layout_arg(crate::dsp::MASK_9_1_6), "0x3f6ff");
        assert_eq!(channel_layout_arg(crate::dsp::MASK_7_1_4), "0x2d63f");
        // A custom extension set with no canonical stream order is named in
        // ascending bit order, which is the order OrderV2 carries.
        assert_eq!(
            channel_layout_arg(crate::dsp::CH_FWL | crate::dsp::CH_FWR),
            "WL+WR"
        );
        assert_eq!(
            channel_layout_arg(crate::dsp::CH_TSL | crate::dsp::CH_TSR),
            "TSL+TSR"
        );
    }

    /// F1 layout-slot conformance: every token of the exact BS.2051 9.1.6
    /// `channelmap` composite, in stream order, against the ffmpeg/WFX slot
    /// table. ffmpeg's `channelmap=channel_layout=X` relabels the decoded
    /// planes in place, so the composite's token order **is** the stream order
    /// the renderer receives — a token in the wrong position means that
    /// channel's samples feed the wrong speaker.
    ///
    /// Sabotage `ABRAS_SABOTAGE_CHANNELMAP_HEX_EXT=1` restores the compact hex
    /// (`0x3ed63f`), which ffmpeg decodes as `unknown`, so the first
    /// assertion goes red.
    #[test]
    fn exact_916_composite_tokens_follow_the_slot_table() {
        // ffmpeg token, core speaker name, WFX slot — orender yaml stream order.
        const SLOT_TABLE: [(&str, &str, usize); 16] = [
            ("FL", "FL", 0),
            ("FR", "FR", 1),
            ("FC", "FC", 2),
            ("LFE", "LFE", 3),
            ("WL", "FWL", 18),
            ("WR", "FWR", 19),
            ("SL", "SL", 9),
            ("SR", "SR", 10),
            ("BL", "BL", 4),
            ("BR", "BR", 5),
            ("TFL", "TFL", 12),
            ("TFR", "TFR", 14),
            ("TSL", "TSL", 20),
            ("TSR", "TSR", 21),
            ("TBL", "TBL", 15),
            ("TBR", "TBR", 17),
        ];
        let composite = channel_layout_arg(crate::dsp::MASK_9_1_6_BS2051);
        let tokens: Vec<&str> = composite.split('+').collect();
        assert_eq!(
            tokens.len(),
            SLOT_TABLE.len(),
            "the exact bed must declare all 16 channels by name: {composite}"
        );
        for (i, &(token, core_name, slot)) in SLOT_TABLE.iter().enumerate() {
            assert_eq!(
                tokens[i], token,
                "composite token {i} must be {token} (slot {slot}) in yaml stream order"
            );
            let speaker = match crate::mask::Speaker::parse(tokens[i]) {
                Some(speaker) => speaker,
                None => panic!("ffmpeg token {token} must resolve to a core speaker"),
            };
            assert_eq!(speaker.name(), core_name, "token {token} core name");
            assert_eq!(
                speaker.slot().index(),
                slot,
                "token {token} must address WFX slot {slot}"
            );
        }
        // The yaml order is not the mask's ascending-bit order, which is why
        // the bed cannot declare its set as a hex `dwChannelMask`.
        let slots: Vec<usize> = SLOT_TABLE.iter().map(|&(_, _, s)| s).collect();
        let mut ascending = slots.clone();
        ascending.sort_unstable();
        assert_ne!(
            slots, ascending,
            "if the exact order were ascending, a hex mask would be truthful"
        );
        assert_eq!(
            crate::mask::speakers_from_mask(crate::dsp::MASK_9_1_6_BS2051)
                .expect("the exact mask is fully modelled")
                .iter()
                .map(|s| s.slot().index())
                .collect::<Vec<_>>(),
            ascending,
            "a mask names planes in ascending bit order, i.e. not this stream order"
        );
    }

    #[test]
    fn decode_maps_the_probed_stream_and_relabels_instead_of_remixing() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.stream = 2;
        let (args, _, _) = input_args(
            &cfg,
            &info(),
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            None,
        )
        .unwrap();
        let j = crate::util::args_display(&args);
        assert!(j.contains("-map 0:a:2"), "{j}");
        assert!(!j.contains("aformat=channel_layouts"), "{j}");
    }

    #[test]
    fn wav_output_switches_to_rf64_past_4_gib() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Wav;
        let args = output_args(
            &cfg,
            48000,
            Path::new("/tmp/o.wav"),
            Path::new("/tmp/i.mka"),
            &caps_flac24(),
        )
        .unwrap();
        assert!(
            crate::util::args_display(&args).contains("-rf64 auto"),
            "{args:?}"
        );
    }

    #[test]
    fn dither_at_24_bit_is_done_in_app_and_noise_shaping_is_refused() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.dither = Dither::Triangular;
        let args = output_args(
            &cfg,
            48000,
            Path::new("/tmp/o.flac"),
            Path::new("/tmp/i.mka"),
            &caps_flac24(),
        )
        .unwrap();
        assert!(
            !crate::util::args_display(&args).contains("dither"),
            "{args:?}"
        );
        assert!(cfg.out.in_app_quantize(48000));

        cfg.out.depth = BitDepth::S16;
        let args = output_args(
            &cfg,
            48000,
            Path::new("/tmp/o.flac"),
            Path::new("/tmp/i.mka"),
            &caps_flac24(),
        )
        .unwrap();
        assert!(
            crate::util::args_display(&args).contains("dither_method=triangular"),
            "{args:?}"
        );

        cfg.out.depth = BitDepth::S24;
        cfg.out.dither = Dither::Shibata;
        assert!(cfg.out.validate(&caps_flac24()).is_err());
    }

    #[test]
    fn default_output_is_flac24_with_no_dither_and_no_resample() {
        let cfg = RenderCfg::with_defaults();
        let args = output_args(
            &cfg,
            48000,
            Path::new("/tmp/o.flac"),
            Path::new("/tmp/i.mka"),
            &caps_flac24(),
        )
        .unwrap();
        assert_eq!(cfg.out.depth, BitDepth::S24);
        let j = crate::util::args_display(&args);
        assert!(j.contains("-c:a flac"), "{j}");
        assert!(j.contains("-sample_fmt s32"), "{j}");
        assert!(!j.contains("aresample"), "{j}");
        assert!(!j.contains("dither"), "{j}");
    }

    /// The dither has to be generated at the depth the file carries, not at the width
    /// libswresample happens to work in.
    ///
    /// Sabotage check: delete the `output_sample_bits` branch in `encoder_filter` and the
    /// first assertion fails while everything else still passes — which is exactly how it
    /// shipped: a dither 48 dB too quiet to reach the bit being quantised is invisible to
    /// every test that only checks that a dither was *requested*.
    #[test]
    fn a_24_bit_dither_is_generated_at_the_24_bit_lsb() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.dither = Dither::Triangular;
        assert_eq!(cfg.out.depth, BitDepth::S24);
        // Only an output resample leaves the 24-bit dither to ffmpeg; without one it is
        // done in-app (`OutCfg::in_app_quantize`).
        cfg.out.resample = Some(44100);
        assert!(!cfg.out.in_app_quantize(48000));
        let j = crate::util::args_display(
            &output_args(
                &cfg,
                48000,
                Path::new("/tmp/o.flac"),
                Path::new("/tmp/i.mka"),
                &caps_flac24(),
            )
            .unwrap(),
        );
        assert!(j.contains("dither_method="), "{j}");
        assert!(
            j.contains("output_sample_bits=24"),
            "24-bit output quantises through s32, so without this the dither lands on \
             the 32-bit LSB and the encoder throws it away: {j}"
        );

        // 16-bit asks libswresample for s16, a format it has, so the dither is already
        // straddling the right bit. Adding the option there would be noise at best.
        let mut c16 = RenderCfg::with_defaults();
        c16.out.depth = BitDepth::S16;
        c16.out.dither = Dither::Triangular;
        let j16 = crate::util::args_display(
            &output_args(
                &c16,
                48000,
                Path::new("/tmp/o.flac"),
                Path::new("/tmp/i.mka"),
                &caps_flac24(),
            )
            .unwrap(),
        );
        assert!(j16.contains("dither_method="), "{j16}");
        assert!(
            !j16.contains("output_sample_bits"),
            "s16 is a real swr format, the depth option belongs to the s32 detour: {j16}"
        );
    }

    /// F5: the in-app-only Wannamaker shaper cannot run when ffmpeg owns the output
    /// resampler, so the encoder filter must carry a valid ffmpeg fallback. Forcing
    /// `dither_method=none` there truncated the resampled stream undithered.
    #[test]
    fn a_resampled_wannamaker_output_uses_an_ffmpeg_fallback_dither() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.depth = BitDepth::S16;
        cfg.out.dither = Dither::Wannamaker;
        cfg.out.resample = Some(44100);

        let j = crate::util::args_display(
            &output_args(
                &cfg,
                48000,
                Path::new("/tmp/o.flac"),
                Path::new("/tmp/i.mka"),
                &caps_flac24(),
            )
            .unwrap(),
        );
        assert!(
            j.contains("dither_method=f_weighted"),
            "16-bit Wannamaker across an ffmpeg resample must fall back to the same \
             F-weighted shaper ffmpeg implements: {j}"
        );
        assert!(!j.contains("dither_method=none"), "{j}");

        // At 24-bit this project refuses ffmpeg noise shaping (unstable there), so the
        // fallback is TPDF, the same substitution the input resampler makes.
        cfg.out.depth = BitDepth::S24;
        let j24 = crate::util::args_display(
            &output_args(
                &cfg,
                48000,
                Path::new("/tmp/o.flac"),
                Path::new("/tmp/i.mka"),
                &caps_flac24(),
            )
            .unwrap(),
        );
        assert!(j24.contains("dither_method=triangular"), "{j24}");
        assert!(!j24.contains("dither_method=none"), "{j24}");
        assert!(j24.contains("output_sample_bits=24"), "{j24}");

        // Without an output resample the in-app quantizer still owns the dither and the
        // encoder gets no aresample filter at all.
        cfg.out.resample = None;
        cfg.out.depth = BitDepth::S16;
        let j_in_app = crate::util::args_display(
            &output_args(
                &cfg,
                48000,
                Path::new("/tmp/o.flac"),
                Path::new("/tmp/i.mka"),
                &caps_flac24(),
            )
            .unwrap(),
        );
        assert!(!j_in_app.contains("aresample"), "{j_in_app}");
    }

    /// An impulse response carries its own sample rate, and afir's raw convolution sums
    /// taps without the sample period that makes them a response. See the measurement in
    /// `input_args`: a 96 kHz IR convolved at 48 kHz comes out 6.02 dB quiet unless the
    /// ratio of the two rates is put back.
    #[test]
    fn a_resampled_ir_is_recalibrated_to_its_own_rate() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.ir.enable = true;
        cfg.ir.file = Some(PathBuf::from("/x/ir96.wav"));
        let mut ir = info();
        ir.sample_rate = 96_000;
        ir.channels = 1;
        ir.layout = Some("mono".into());
        let (args, rate, _) = input_args(
            &cfg,
            &info(),
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            Some(&ir),
        )
        .unwrap();
        assert_eq!(rate, 48_000, "the graph is built at the working rate");
        let j = crate::util::args_display(&args);
        let fmt = j.find("aformat=sample_fmts=dblp:channel_layouts=mono");
        let vol = j.find("volume=volume='sample_rate/48000':precision=double:eval=once");
        let resample = j.find("aresample=48000:resampler=soxr");
        assert!(
            fmt.is_some() && vol.is_some() && resample.is_some(),
            "a 96 kHz IR at a 48 kHz working rate needs aformat, calibration gain, and resample: {j}"
        );
        assert!(
            fmt.unwrap() < vol.unwrap() && vol.unwrap() < resample.unwrap(),
            "aformat must precede volume and volume must precede aresample: {j}"
        );
    }

    #[test]
    fn an_ir_that_is_already_level_normalised_gets_no_second_gain() {
        // Leaving `irnorm` unset affirms afir's own default of 1, which normalises the IR.
        // Applying the rate ratio on top of that is a 6 dB error, so the calibration is
        // conditional on the raw-IR mode actually being in force.
        let mut cfg = RenderCfg::with_defaults();
        cfg.ir.enable = true;
        cfg.ir.file = Some(PathBuf::from("/x/ir96.wav"));
        cfg.ir.irnorm = None;
        let mut ir = info();
        ir.sample_rate = 96_000;
        ir.channels = 1;
        ir.layout = Some("mono".into());
        let (args, _, _) = input_args(
            &cfg,
            &info(),
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            Some(&ir),
        )
        .unwrap();
        let j = crate::util::args_display(&args);
        assert!(j.contains("aresample=48000:resampler=soxr"), "{j}");
        assert!(!j.contains("volume="), "{j}");
    }

    /// A name ffmpeg reads as `[protocol:]target` never reaches the filesystem, and the
    /// loss is not the same on the two sides: on input the probe fails, on output the
    /// encoder refuses to start. Both measured on FFmpeg 9.0.2.
    #[test]
    fn names_ffmpeg_would_read_as_a_protocol_reach_it_as_a_path() {
        let cfg = RenderCfg::with_defaults();
        let (args, _, _) = input_args(
            &cfg,
            &info(),
            crate::dsp::MASK_7_1,
            Path::new("a:b.mka"),
            None,
        )
        .unwrap();
        let j = crate::util::args_display(&args);
        assert!(j.contains(" -i ./a:b.mka "), "{j}");
        assert!(
            j.ends_with(" -"),
            "the stdout marker must stay a bare dash or the decoded audio becomes a file \
             called '-' and the reader at the other end waits forever: {j}"
        );
        assert!(
            !j.contains("./- "),
            "a prefixed dash is the bug above wearing a plausible path: {j}"
        );

        let out = output_args(
            &cfg,
            48000,
            Path::new("out:v.flac"),
            Path::new("i.mka"),
            &caps_flac24(),
        )
        .unwrap();
        let jo = crate::util::args_display(&out);
        assert!(
            jo.ends_with(" ./out:v.flac"),
            "the output name is positional, so a leading colon reads as a muxer and the \
             encoder never starts: {jo}"
        );
    }

    #[test]
    fn ir_filter_string_pins_the_perfect_quality_chain() {
        let s = afir_filter(&IrCfg::default());
        assert_eq!(
            s,
            "afir=irfmt=mono:irnorm=-1:wet=1:minp=512:maxp=4096:precision=double"
        );
    }

    /// The whole graph, byte for byte, for the operator's setup: a 48 kHz 7.1
    /// source, the default IR config, no explicit resample. This is the chain
    /// `ABRAS_SABOTAGE_AFIR_CHAIN=1` degrades (float precision, 4096/4096), which
    /// is how the test is shown red.
    #[test]
    fn ir_graph_is_the_operator_perfect_quality_chain() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.ir.enable = true;
        cfg.ir.file = Some(PathBuf::from("/x/ir.wav"));
        let (args, rate, ch) = input_args(
            &cfg,
            &info(),
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            None,
        )
        .unwrap();
        assert_eq!((rate, ch), (48_000, 8));
        let j = crate::util::args_display(&args);
        let graph = "[0:a:0]channelmap=channel_layout=0x63f,\
                     aformat=sample_fmts=dblp,\
                     aresample=48000:filter_size=256:phase_shift=12:cutoff=0.98:\
                     filter_type=kaiser:kaiser_beta=16:osf=dblp[am];\
                     [1:a:0]aformat=sample_fmts=dblp:channel_layouts=mono[ir];\
                     [am][ir]afir=irfmt=mono:irnorm=-1:wet=1:minp=512:maxp=4096:\
                     precision=double[o]";
        assert!(j.contains(&format!("-filter_complex {graph}")), "{j}");
        assert!(j.contains("-map [o]"), "{j}");
    }

    #[test]
    fn ir_graph_shape() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.ir.enable = true;
        cfg.ir.file = Some(PathBuf::from("/x/ir.wav"));
        let (args, rate, ch) = input_args(
            &cfg,
            &info(),
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            None,
        )
        .unwrap();
        assert_eq!((rate, ch), (48000, 8));
        let j = crate::util::args_display(&args);
        assert!(j.contains("-filter_complex"), "{j}");
        assert!(j.contains("[0:a:0]"), "{j}");
        assert!(
            j.contains("[1:a:0]aformat=sample_fmts=dblp:channel_layouts=mono[ir]"),
            "{j}"
        );
        assert!(j.contains("[am][ir]afir=irfmt=mono"), "{j}");
        assert!(j.contains("-map [o]"), "{j}");
    }

    /// The IR path is a path, not a protocol: a name like `ir:v.wav` must reach
    /// ffmpeg as `./ir:v.wav`, or the demuxer tries to open protocol `ir`.
    #[test]
    fn the_ir_path_is_quoted_like_a_path() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.ir.enable = true;
        cfg.ir.file = Some(PathBuf::from("ir:v.wav"));
        let (args, _, _) = input_args(
            &cfg,
            &info(),
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            None,
        )
        .unwrap();
        let j = crate::util::args_display(&args);
        assert!(j.contains(" -i ./ir:v.wav "), "{j}");
    }

    /// A file render with IR and no explicit resample runs the perfect-quality
    /// chain at 48 kHz and the IR stage's swr stage does the conversion — not
    /// the input stage, which stays off.
    #[test]
    fn ir_chain_resamples_a_44k_source_to_48k() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.ir.enable = true;
        cfg.ir.file = Some(PathBuf::from("/x/ir.wav"));
        let mut src = info();
        src.sample_rate = 44_100;
        let (args, rate, _) = input_args(
            &cfg,
            &src,
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            None,
        )
        .unwrap();
        assert_eq!(rate, 48_000, "the IR chain sets the DSP rate");
        assert_eq!(effective_input_rate(&cfg, &src), 48_000);
        let j = crate::util::args_display(&args);
        assert!(
            j.contains(
                "aformat=sample_fmts=dblp,\
                 aresample=48000:filter_size=256:phase_shift=12:cutoff=0.98:\
                 filter_type=kaiser:kaiser_beta=16:osf=dblp"
            ),
            "{j}"
        );
        assert!(
            !j.contains("aresample=44100:resampler=soxr"),
            "the input stage stays off; the IR stage owns the conversion: {j}"
        );
    }

    /// An explicit resample rate outranks the 48 kHz IR default; the chain's
    /// Kaiser stage follows the working rate instead of silently overriding it.
    #[test]
    fn an_explicit_resample_rate_outranks_the_ir_chain_rate() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.ir.enable = true;
        cfg.ir.file = Some(PathBuf::from("/x/ir.wav"));
        cfg.resample.enable = true;
        cfg.resample.rate = 96_000;
        let (args, rate, _) = input_args(
            &cfg,
            &info(),
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            None,
        )
        .unwrap();
        assert_eq!(rate, 96_000);
        assert_eq!(effective_input_rate(&cfg, &info()), 96_000);
        let j = crate::util::args_display(&args);
        assert!(
            j.contains("aresample=96000:filter_size=256:phase_shift=12:cutoff=0.98:"),
            "{j}"
        );
    }

    /// A monitor run is clocked by the device: `OutFormat::Null` keeps the
    /// source rate so a 44.1 kHz file is not played back at 48 kHz. The chain
    /// still carries the perfect-quality swr settings, at that rate.
    #[test]
    fn a_monitor_run_keeps_the_device_rate() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.ir.enable = true;
        cfg.ir.file = Some(PathBuf::from("/x/ir.wav"));
        cfg.out.format = OutFormat::Null;
        let mut src = info();
        src.sample_rate = 44_100;
        let (args, rate, _) = input_args(
            &cfg,
            &src,
            crate::dsp::MASK_7_1,
            Path::new("/x/i.mka"),
            None,
        )
        .unwrap();
        assert_eq!(rate, 44_100);
        assert_eq!(effective_input_rate(&cfg, &src), 44_100);
        let j = crate::util::args_display(&args);
        assert!(
            j.contains(
                "aresample=44100:filter_size=256:phase_shift=12:cutoff=0.98:\
                 filter_type=kaiser:kaiser_beta=16:osf=dblp"
            ),
            "{j}"
        );
    }

    #[test]
    fn resample_on_adds_soxr_once_with_dither_spelling() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.resample.enable = true;
        cfg.resample.rate = 44100;
        cfg.resample.dither = Dither::LowShibata;
        let (stage, steps) = input_stage(&cfg, &info(), crate::dsp::MASK_7_1);
        assert_eq!(stage, InputStage::Soxr);
        let joined = steps.join(",");
        assert_eq!(
            joined,
            "channelmap=channel_layout=0x63f,aformat=sample_fmts=dbl,aresample=44100:resampler=soxr:precision=33:dither_method=low_shibata"
        );
        assert_eq!(joined.matches("aresample").count(), 1);
    }

    /// A rate change and a depth reduction in one chain. The trailing `aformat`
    /// has to come after the resampler: it pins the output format, and with it
    /// the LSB the dither lands on (the measurement is in `input_stage`). This
    /// is the only arm that combines the two steps, and it had no exact-string
    /// test. Sabotage `ABRAS_SABOTAGE_INPUT_DEPTH_AFORMAT=1` drops that last
    /// step and this test goes red.
    #[test]
    fn a_dithered_resample_pins_the_depth_after_the_resampler() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.resample.enable = true;
        cfg.resample.rate = 44100;
        cfg.resample.dither = Dither::Triangular;
        cfg.resample.depth = Some(BitDepth::S16);
        let (stage, steps) = input_stage(&cfg, &info(), crate::dsp::MASK_7_1);
        assert_eq!(stage, InputStage::SoxrAndDepth);
        assert_eq!(
            steps,
            vec![
                "channelmap=channel_layout=0x63f",
                "aformat=sample_fmts=dbl",
                "aresample=44100:resampler=soxr:precision=33:dither_method=triangular",
                "aformat=sample_fmts=s16",
            ]
        );
    }

    #[test]
    fn enabling_resample_at_the_source_rate_is_reported_as_a_noop() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.resample.enable = true;
        cfg.resample.rate = 48000;
        let (stage, _) = input_stage(&cfg, &info(), crate::dsp::MASK_7_1);
        assert_eq!(stage, InputStage::Noop);
    }

    /// A depth asked for is a depth delivered, unless it provably does nothing.
    ///
    /// The condition this covers dropped `s32` for every source that was *not* already
    /// 32-bit — the one case where the step is guaranteed to do something — so a 24-bit file
    /// asked for 32-bit came back unchanged. The fixture is exactly that file: the probe
    /// reports 24-bit, and `s32` has to survive into a step. `f64` is the only request that
    /// can be proven a no-op from what the probe reports, because swresample computes in
    /// double; `bits` is a width, not a format, so nothing else may be quietly dropped.
    #[test]
    fn a_requested_depth_survives_unless_it_provably_does_nothing() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.resample.enable = true;
        cfg.resample.rate = 48000; // the source rate: depth is then the only step
        for (d, want) in [
            (BitDepth::S32, InputStage::DepthOnly),
            (BitDepth::S16, InputStage::DepthOnly),
            (BitDepth::F32, InputStage::DepthOnly),
            (BitDepth::F64, InputStage::Noop),
        ] {
            cfg.resample.depth = Some(d);
            let (stage, steps) = input_stage(&cfg, &info(), crate::dsp::MASK_7_1);
            assert_eq!(
                stage, want,
                "{d:?} asked of a 24-bit source produced {stage:?}, steps {steps:?}"
            );
        }
    }

    /// A capability set whose ffmpeg has been measured writing lossless 24-bit
    /// FLAC, i.e. the state a machine with a working ffmpeg reports.
    fn caps_flac24() -> Caps {
        Caps {
            flac24: true,
            ..Caps::default()
        }
    }

    #[test]
    fn flac_rejects_float_and_unverified_24bit() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Flac { level: 8 };
        cfg.out.depth = BitDepth::F64;
        assert!(cfg.out.validate(&caps_flac24()).is_err());
        // The default depth is 24-bit, and it is refused on a build where the
        // probe could not prove 24-bit FLAC is lossless — a file labelled 24-bit
        // that quietly dropped bits is worse than an error.
        cfg.out.depth = BitDepth::S24;
        assert!(cfg.out.validate(&Caps::default()).is_err());
        cfg.out.validate(&caps_flac24()).unwrap();
    }

    #[test]
    fn flac_refuses_32_bit_instead_of_writing_a_24_bit_file() {
        // ffmpeg labels what it writes bps=24 and throws the low byte of every
        // 32-bit sample away, so the combination has to be refused by name.
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Flac { level: 8 };
        cfg.out.depth = BitDepth::S32;
        let e = cfg.out.validate(&caps_flac24()).unwrap_err().to_string();
        assert!(e.contains("32-bit FLAC"), "{e}");
        assert!(e.contains("--depth 24"), "{e}");
    }

    #[test]
    fn wav_allows_all_depths() {
        for d in BitDepth::ALL {
            let mut cfg = RenderCfg::with_defaults();
            cfg.out.format = OutFormat::Wav;
            cfg.out.depth = d;
            cfg.out.validate(&Caps::default()).unwrap();
        }
    }

    /// A float depth accepts ffmpeg's own dither but cannot apply it (see
    /// `OutCfg::dither`): the filter is still emitted, and the in-app shaper is
    /// refused by `validate` rather than silently dropped. This pins the
    /// documented contract so a future validation change cannot start rejecting
    /// saved float profiles.
    #[test]
    fn a_float_depth_accepts_an_ffmpeg_dither_it_cannot_apply() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Wav;
        cfg.out.depth = BitDepth::F32;
        cfg.out.dither = Dither::Triangular;
        cfg.out.validate(&Caps::default()).unwrap();
        let j = crate::util::args_display(
            &output_args(
                &cfg,
                48000,
                Path::new("/tmp/o.wav"),
                Path::new("/tmp/i.mka"),
                &Caps::default(),
            )
            .unwrap(),
        );
        assert!(j.contains("dither_method=triangular"), "{j}");

        cfg.out.dither = Dither::Wannamaker;
        let e = cfg.out.validate(&Caps::default()).unwrap_err().to_string();
        assert!(e.contains("wannamaker"), "{e}");
        assert!(e.contains("16-bit or 24-bit"), "{e}");
    }

    #[test]
    fn output_resample_uses_soxr_with_precision() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.resample = Some(96000);
        let args = output_args(
            &cfg,
            48000,
            Path::new("/tmp/o.flac"),
            Path::new("/tmp/i.mka"),
            &caps_flac24(),
        )
        .unwrap();
        let j = crate::util::args_display(&args);
        assert!(
            j.contains("aresample=96000:resampler=soxr:precision=33:dither_method=none"),
            "{j}"
        );
    }

    #[test]
    fn pump_declares_rate_and_layout_for_raw_stdin() {
        let j = encoder_pump_args(48000).join(" ");
        assert!(j.contains("-ar 48000"), "{j}");
        assert!(j.contains("-ac 2"), "{j}");
        assert!(j.contains("pipe:0"), "{j}");
    }

    #[test]
    fn loss_chain_says_off_when_off() {
        // "Off when off" needs a config with the limiter off, which is no longer what the
        // defaults are. What the defaults say is checked just below, so neither the off
        // text nor the on text can drift unnoticed.
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        let lines = loss_chain(&cfg, &info(), crate::dsp::MASK_7_1);
        assert_eq!(lines.len(), 6);
        assert!(lines[1].contains("off"), "{}", lines[1]);
        assert!(lines[2].contains("off"), "{}", lines[2]);
        assert!(lines[3].contains("-> stereo"), "{}", lines[3]);
        assert!(lines[3].contains("float64"), "{}", lines[3]);
        assert!(
            lines[3].contains("FL FR FC LFE BL BR SL SR"),
            "{}",
            lines[3]
        );
        assert!(lines[4].contains("limiter off"), "{}", lines[4]);
        assert!(lines[4].contains("meter at 4x"), "{}", lines[4]);
        assert!(lines[5].contains("FLAC"), "{}", lines[5]);
    }

    /// The default render limits, and the chain has to say so rather than let a limited
    /// file look like a port. There is no "silent by default" in this table.
    #[test]
    fn loss_chain_names_the_default_limiter() {
        let lines = loss_chain(&RenderCfg::with_defaults(), &info(), crate::dsp::MASK_7_1);
        assert_eq!(lines.len(), 6);
        let tp = &lines[4];
        assert!(tp.contains("limit to -3.00 dBTP"), "{tp}");
        assert!(tp.contains("at 8x"), "{tp}");
        assert!(tp.contains("lookahead 2.00 ms"), "{tp}");
        assert!(tp.contains("(4x meter)"), "{tp}");
        assert!(!tp.contains("limiter off"), "{tp}");
    }

    /// The loss-chain line must name the bed the configured upmixer really
    /// produces, not a fixed 7.1. Sabotage
    /// `ABRAS_SABOTAGE_LOSS_CHAIN_MASK_7_1=1` restores the constant and this
    /// test fails.
    #[test]
    fn loss_chain_reports_the_configured_upmix_layout() {
        let cases = [
            (
                crate::upmix::UpmixMode::Legacy,
                crate::upmix::UpmixLayout::Surround714,
                "0x063f",
            ),
            (
                crate::upmix::UpmixMode::ExactItu,
                crate::upmix::UpmixLayout::Surround714,
                "0x2d63f",
            ),
            (
                crate::upmix::UpmixMode::ExactItu,
                crate::upmix::UpmixLayout::Surround916,
                "0x3f6ff",
            ),
            (
                crate::upmix::UpmixMode::Immersive3d,
                crate::upmix::UpmixLayout::Surround916,
                "0x3f6ff",
            ),
            (
                crate::upmix::UpmixMode::ExactItu,
                crate::upmix::UpmixLayout::Hoa7,
                "0x0003",
            ),
        ];
        for (mode, layout, want) in cases {
            let mut cfg = RenderCfg::with_defaults();
            cfg.upmix.enable = true;
            cfg.upmix.mode = mode;
            cfg.upmix.layout = layout;
            let lines = loss_chain(&cfg, &info(), crate::dsp::MASK_STEREO);
            assert!(
                lines[3].contains(want),
                "{mode:?}/{layout:?}: expected mask {want} in {:?}",
                lines[3]
            );
        }
    }

    #[test]
    fn order_for_mask_roundtrips() {
        use crate::mask::mask_of;
        assert_eq!(
            order_for_mask(mask_of(&[
                Slot::Fl,
                Slot::Fr,
                Slot::Fc,
                Slot::Lfe,
                Slot::Bl,
                Slot::Br,
                Slot::Sl,
                Slot::Sr
            ])),
            vec![
                Slot::Fl,
                Slot::Fr,
                Slot::Fc,
                Slot::Lfe,
                Slot::Bl,
                Slot::Br,
                Slot::Sl,
                Slot::Sr
            ]
        );
    }

    /// Old config files carry a 12-slot `order` and nothing else; serializing
    /// one must not grow a key, and deserializing it must land on the same slots.
    #[test]
    fn legacy_order_keeps_its_serialized_shape_and_slots() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.order = Some(Slot::ALL.to_vec());
        let v = serde_json::to_value(&cfg).unwrap();
        assert!(
            v.get("order_v2").is_none(),
            "an unused order_v2 must not appear in a legacy config"
        );
        assert_eq!(
            v["order"],
            serde_json::json!([
                "Fl", "Fr", "Fc", "Lfe", "Bl", "Br", "Flc", "Frc", "Bc", "Sl", "Sr", "Tc"
            ])
        );
        let back: RenderCfg = serde_json::from_value(v).unwrap();
        assert_eq!(back.order, cfg.order);
        assert!(back.order_v2.is_none());
    }

    /// The versioned form carries every modelled position (the 18 WFX rows
    /// plus the four extension slots), and its version is what an old build
    /// uses to refuse it instead of misreading the list.
    #[test]
    fn order_v2_round_trips_every_position_and_versions_itself() {
        let order = OrderV2::new(crate::mask::Speaker::ALL.to_vec());
        assert_eq!(order.version, OrderV2::VERSION);
        assert_eq!(order.mask(), 0x3fffff);
        let v = serde_json::to_value(&order).unwrap();
        assert_eq!(v["version"], 2);
        assert_eq!(v["channels"].as_array().unwrap().len(), 22);
        assert_eq!(serde_json::from_value::<OrderV2>(v).unwrap(), order);
    }

    #[test]
    fn summary_order_names_heights() {
        assert_eq!(
            format_mask_order(crate::dsp::MASK_7_1),
            "FL FR FC LFE BL BR SL SR"
        );
        let l = crate::mask::layout_7_1_4();
        assert_eq!(
            format_mask_order(crate::mask::mask_of_speakers(&l.channels)),
            "FL FR FC LFE BL BR SL SR TFL TFR TBL TBR"
        );
    }
}

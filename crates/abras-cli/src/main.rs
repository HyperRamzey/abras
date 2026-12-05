//! `abras` — the **ABRAS** command line: batch-render 7.1/5.1 (and
//! object) audio to binaural stereo, or monitor it live on an output device.
//!
//! Everything that touches the samples is opt-in and printed: the default path is
//! `decode → f64 → downmix → encode` with no resampler, no dither, no convolution.
//! `--dry-run` prints the exact ffmpeg command lines and the plain-language loss
//! chain before a single sample moves.

use abras_core::atmosphere::AtmosphereCfg;
use abras_core::batch::{self, Batch, BatchCfg, Item, Phase, Progress};
use abras_core::blackwell::{CudaTensorPrecision, cuda_compiled_in, cuda_hardware_detail};
use abras_core::enhance::{DetailCfg, EnhanceCfg, VirtualBassCfg};
use abras_core::equal_loudness::{HptfTargetPolicy, TargetBasis};
use abras_core::fft::{Complex, FftPlan};
use abras_core::hptf::ensemble::{
    self as hptf_ensemble, EnsembleMode, EnsembleStats, MeasurementEnsemble,
};
use abras_core::hptf::fec::{FecPrior, Iem711Params};
use abras_core::hptf::global_fit::RegularizeMode;
use abras_core::hptf_target::peq::{self as peq_synth, BankParallelIir};
use abras_core::hptf_target::{self, TargetFamily, TargetOverrides, TargetPreset, TargetSpec};
use abras_core::limiter::{
    Cfg as LimiterCfg, DEFAULT_ATTACK_MS, DEFAULT_CEILING_DB, DEFAULT_LINK_RELEASE,
    DEFAULT_LINK_TRANSIENT, DEFAULT_LOOKAHEAD_MS, DEFAULT_RATIO, DEFAULT_RELEASE_MS, LimiterStyle,
    MAX_ATTACK_MS, MAX_CEILING_DB, MAX_CLIP_DRIVE_DB, MAX_LOOKAHEAD_MS, MAX_RELEASE_MS,
    MIN_ATTACK_MS, MIN_CEILING_DB, MIN_LOOKAHEAD_MS, MIN_RELEASE_MS,
};
use abras_core::loudness::LoudnessMeter;
use abras_core::mask::{Slot, Speaker};
#[cfg(feature = "monitor")]
use abras_core::meter::Meters;
use abras_core::pcm::{BitDepth, Dither, PcmQuantizer};
use abras_core::pipeline::RenderOpts;
use abras_core::pipeline::{self, Plan};
use abras_core::plus::{PhysicsEngine, PlusCfg, PlusProfile, RendererMode};
use abras_core::probe::{Caps, Tools, probe_audio, probe_caps};
use abras_core::room::{RoomPreset, RoomQuality, ShoeboxPreset};
use abras_core::sofa::{Regime2Config, Regime2Report, SimpleFreeFieldHrir};
use abras_core::stages::{AmbisonicRouting, Gtype, IrCfg, OutFormat, RenderCfg};
use abras_core::tp::{Ratio, TruePeak};
use abras_core::transducer::TransducerProfile;
use abras_core::unmask::UnmaskCfg;
use abras_core::upmix::{UpmixCfg, UpmixLayout, UpmixMode};
use abras_core::util;
use abras_core::xtc::{SpeakerHrir, XtcConfig, XtcProcessor, XtcReport};
use clap::{CommandFactory, FromArgMatches, Parser};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Pure predicate for this binary's sabotage switches: only the exact strings `1` and
/// `true` enable a leg. `0`, empty, padded or any other value is disabled, so a gate or
/// profiling matrix that exports every sabotage flag as `0` cannot perturb the render paths.
// Read only where a sabotage leg can exist. `debug_assertions` keeps the
// debug-build headphone legs (`headphone_ignore_model_sabotage` and its twin)
// compiling; a release build has no reader at all, so a stale production
// caller fails to compile and no switch literal can reach the shipped binary.
#[cfg(any(test, debug_assertions, feature = "test-support"))]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only predicate.
#[cfg(any(test, debug_assertions, feature = "test-support"))]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

// Form-A gates: the environment read exists only in unit-test builds. The
// `#[cfg(not(test))]` twin is a `false` that never names the variable, so these
// switch strings are absent from a release binary's code.

/// `ABRAS_SABOTAGE_BRIDGE_INPUT_MODE=1` restores the old silent acceptance of
/// `--input-ambisonic` with a bridge verb; `bridge_decode_refuses_the_ambisonic_render_input_mode`
/// goes red under it.
#[cfg(test)]
fn sabotage_bridge_input_mode() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_BRIDGE_INPUT_MODE")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_bridge_input_mode() -> bool {
    false
}

/// `ABRAS_SABOTAGE_AMBISONIC_ROUTING_FLAG=1` accepts `--ambisonic-routing`
/// without the bus; `ambisonic_routing_selects_the_bus_decode_and_requires_the_bus`
/// goes red under it.
#[cfg(test)]
fn sabotage_ambisonic_routing_flag() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_AMBISONIC_ROUTING_FLAG")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_ambisonic_routing_flag() -> bool {
    false
}

/// `ABRAS_SABOTAGE_VBE_ORPHAN_FLAGS=1` accepts `--vbe-*` knobs without `--vbe`;
/// `vbe_flags_round_trip_and_require_the_stage_flag` goes red under it.
#[cfg(test)]
fn sabotage_vbe_orphan_flags() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_VBE_ORPHAN_FLAGS")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_vbe_orphan_flags() -> bool {
    false
}

/// `ABRAS_SABOTAGE_RETINEX_ORPHAN_FLAGS=1` accepts `--retinex-*` knobs without
/// `--retinex`; `retinex_flags_round_trip_and_require_the_stage_flag` goes red.
#[cfg(test)]
fn sabotage_retinex_orphan_flags() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_RETINEX_ORPHAN_FLAGS")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_retinex_orphan_flags() -> bool {
    false
}

/// `ABRAS_SABOTAGE_TWO_HEAD_MODELS=1` lets `--sofa` and `--head-mesh` coexist;
/// `two_head_models_are_refused_naming_both_paths` goes red under it.
#[cfg(test)]
fn sabotage_two_head_models() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_TWO_HEAD_MODELS")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_two_head_models() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SOFA_FLAGS_NOT_REQUIRED=1` accepts the `--sofa-*` radius and
/// `--masked-magls` knobs without `--sofa`; `sofa_render_flags_parse_and_reach_render_cfg`
/// goes red under it.
#[cfg(test)]
fn sabotage_sofa_flags_not_required() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SOFA_FLAGS_NOT_REQUIRED")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_sofa_flags_not_required() -> bool {
    false
}

/// `ABRAS_SABOTAGE_ROOM_QUALITY_GUARD=1` accepts a raised `--room-quality` with
/// no room; `room_quality_without_a_room_is_refused_like_the_daemon` goes red.
#[cfg(test)]
fn sabotage_room_quality_guard() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_ROOM_QUALITY_GUARD")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_room_quality_guard() -> bool {
    false
}

/// `ABRAS_SABOTAGE_NO_LIMIT_DEAD_KNOBS=1` accepts limiter shaping knobs beside
/// `--no-limit`; `no_limit_refuses_limiter_shaping_knobs` goes red under it.
#[cfg(test)]
fn sabotage_no_limit_dead_knobs() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_NO_LIMIT_DEAD_KNOBS")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_no_limit_dead_knobs() -> bool {
    false
}

/// `ABRAS_SABOTAGE_ROOM_HELP_DROP=1` drops the first `--room` preset from the
/// help line; `room_help_lists_every_shoebox_preset` goes red under it.
#[cfg(test)]
fn sabotage_room_help_drop() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_ROOM_HELP_DROP")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_room_help_drop() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PROFILE_SAVE_KEEPS_STAGED_HEAD=1` records the temporary
/// staged mesh instead of the user's file; `profile_save_after_a_ply_head_records_the_users_file`
/// goes red under it.
#[cfg(test)]
fn sabotage_profile_save_keeps_staged_head() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_PROFILE_SAVE_KEEPS_STAGED_HEAD")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_profile_save_keeps_staged_head() -> bool {
    false
}

/// `ABRAS_SABOTAGE_KEEP_HALF_PUBLISH=1` skips the take-back of the first
/// published file when the second rename fails.
#[cfg(test)]
fn keep_half_publish_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_KEEP_HALF_PUBLISH")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn keep_half_publish_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_STAND_TO_EAR_BAKE=1` skips the stand-to-ear conversion in
/// the HpTF bake.
#[cfg(test)]
fn stand_to_ear_bake_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_STAND_TO_EAR_BAKE")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn stand_to_ear_bake_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_XTC_SKIP_ENHANCE=1` drops the enhance leg of the
/// XTC-stereo mastering chain.
#[cfg(test)]
fn xtc_skip_enhance_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_ENHANCE")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn xtc_skip_enhance_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_XTC_SKIP_UNMASK=1` drops the unmask leg of the XTC-stereo
/// mastering chain.
#[cfg(test)]
fn xtc_skip_unmask_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_UNMASK")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn xtc_skip_unmask_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_XTC_SKIP_METER=1` drops the metering leg of the XTC-stereo
/// mastering chain.
#[cfg(test)]
fn xtc_skip_meter_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_METER")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn xtc_skip_meter_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SPATIAL_SIDECAR_INPLACE=1` writes the spatial sidecar in
/// place instead of staging it.
#[cfg(test)]
fn spatial_sidecar_inplace_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SPATIAL_SIDECAR_INPLACE")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn spatial_sidecar_inplace_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PROFILE_RELATIVE_SIDECAR=1` records the raw sidecar
/// directory instead of the absolute one.
#[cfg(test)]
fn profile_relative_sidecar_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_PROFILE_RELATIVE_SIDECAR")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn profile_relative_sidecar_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PROFILE_SKIP_IR_VALIDATION=1` skips the save-time IR bounds
/// check.
#[cfg(test)]
fn profile_skip_ir_validation_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_PROFILE_SKIP_IR_VALIDATION")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn profile_skip_ir_validation_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PROFILE_SKIP_UPMIX_VALIDATION=1` skips the save-time
/// `hoa7` upmix refusals.
#[cfg(test)]
fn profile_skip_upmix_validation_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_PROFILE_SKIP_UPMIX_VALIDATION")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn profile_skip_upmix_validation_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PROFILE_KNOB_DROP=1` drops the machine-knob copy from the
/// saved profile.
#[cfg(test)]
fn profile_knob_drop_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_PROFILE_KNOB_DROP")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn profile_knob_drop_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PROFILE_ENGINE_EXTENSION_DROP=1` omits the expressible
/// `engine.vbe`/`engine.retinex`/`engine.ambisonic_routing` blocks from a fresh
/// save; `profile_save_records_the_engine_extension_blocks` goes red under it.
#[cfg(test)]
fn profile_engine_extension_drop_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_PROFILE_ENGINE_EXTENSION_DROP")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn profile_engine_extension_drop_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_XTC_KNOB_ORPHAN_FLAGS=1` accepts `--xtc-*` knobs without
/// `--xtc`/`--xtc-stereo`; `xtc_knobs_without_the_mode_are_refused` goes red.
#[cfg(test)]
fn sabotage_xtc_knob_orphan_flags() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_KNOB_ORPHAN_FLAGS")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_xtc_knob_orphan_flags() -> bool {
    false
}

// Form C: the reader and its literal exist only in unit-test and `test-support`
// builds. Contracts that spawn this binary must be built with
// `-p abras-cli --features test-support`.
#[cfg(any(test, feature = "test-support"))]
fn xtc_allow_inert_masked_magls_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_ALLOW_INERT_MASKED_MAGLS")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn xtc_allow_inert_masked_magls_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn xtc_skip_validation_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_VALIDATION")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn xtc_skip_validation_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn xtc_skip_rate_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_RATE")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn xtc_skip_rate_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn xtc_skip_ir_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_IR")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn xtc_skip_ir_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn xtc_skip_gain_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_GAIN")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn xtc_skip_gain_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn xtc_skip_final_limiter_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_FINAL_LIMITER")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn xtc_skip_final_limiter_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn xtc_skip_dither_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SKIP_DITHER")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn xtc_skip_dither_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PCM_INTERMEDIATE=1|true` restores the two-stage PCM packer, which runs
/// once per rendered buffer. Read once per process.
#[cfg(any(test, feature = "test-support"))]
fn pcm_intermediate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_PCM_INTERMEDIATE"))
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn pcm_intermediate_sabotage() -> bool {
    false
}

// Test-only counter, per thread so parallel unit tests cannot see each
// other's measurements. The packing measurements the O2/O3 evidence logs
// cite come from it.
#[cfg(test)]
thread_local! {
    // `bed_pcm24` calls on this thread — the intermediate `Vec<i32>` the
    // fused packer removes.
    static PCM_INTERMEDIATE_ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The clap-registered CLI surface, in its own module so the stack-frame
/// expectation below covers clap's derive output and nothing else.
///
/// clap's derive generates `augment_args`/`augment_args_for_update`, whose
/// unoptimized MIR holds one `clap::Arg` (600 B) and `clap::Command` (712 B)
/// temporary per flag. With 200 flags that exceeds clippy's 512,000-byte
/// `stack-size-threshold`. `Cli` itself is 2,096 B and no field is over 24 B,
/// so boxing cannot shrink the generated frame, and splitting the flag surface
/// would change the CLI. Derive output inherits lint levels from the enclosing
/// module, not from the annotated struct, hence the module scope.
#[expect(
    clippy::large_unopt_stack_frames,
    reason = "clap derive emits one Arg/Command temporary per CLI flag; Cli is 2,096 B"
)]
mod cli_def {
    use super::*;

    /// ABRAS — downmix 7.1 / 5.1 (and object) to binaural stereo with the
    /// ABRAS matrix curve, losslessly, or monitor it live.
    #[derive(Parser, Debug, Clone)]
    #[command(
        name = "abras",
        version,
        about,
        long_about = None,
        // One mode per run. These flags each take over `main` at a different point
        // in the dispatch chain, so pairing any two silently skips one of them
        // (measured: caps/list-devices/bridge-probe/decode win over everything
        // below them; monitor wins over dry-run; dry-run wins over profile-save).
        // The group refuses every such pair without enumerating the matrix.
        // `--profile-load` stays outside: it configures the run instead of
        // selecting a mode, so `--profile-load ... --dry-run` stays valid.
        group = clap::ArgGroup::new("mode_verb").multiple(false).args([
            "caps",
            "list_devices",
            "bridge_probe",
            "bridge_decode",
            "bridge_render",
            "sofa_out",
            "hesuvi_out",
            "hptf_bake",
            "hptf_sweep",
            "downstream_eq",
            "headphone",
            "monitor",
            "dry_run",
            "profile_save",
            "xtc",
            "xtc_stereo"
        ]),
        // The acoustic-target and fit flags are inputs to either standalone bake
        // action (`--hptf-bake`, `--headphone`), never to a render. `requires` can
        // name a group, so one declaration covers both actions without repeating
        // the pair on every flag; `multiple(true)` keeps the flags combinable
        // (e.g. `--target-policy iso226 --fec-prior open`).
        group = clap::ArgGroup::new("hptf_target_mode").multiple(true).args([
            "hptf_bake",
            "headphone"
        ])
)]
    pub struct Cli {
        /// Input files and/or folders. Folders are scanned recursively.
        #[arg(
            required_unless_present_any = [
                "caps",
                "list_devices",
                "sofa_out",
                "hesuvi_out",
                "hptf_bake",
                "hptf_sweep",
                "downstream_eq",
                "headphone",
                "bridge_probe",
                "profile_save"
            ]
    )]
        pub input: Vec<PathBuf>,

        /// Write outputs under this directory, mirroring the input tree.
        /// Without it, each output is written next to its input.
        #[arg(short = 'o', long)]
        pub out_dir: Option<PathBuf>,

        /// Output container.
        #[arg(short = 'f', long, default_value = "flac", value_parser = ["flac", "wav"])]
        pub format: String,

        /// FLAC compression level, 0 (fastest) .. 12 (smallest), as ffmpeg's encoder
        /// counts them. Lossless at every level; 13 is refused by the encoder.
        #[arg(long, default_value_t = 8, value_parser = parse_level)]
        pub level: u32,

        /// Output bit depth: `16`/`s16`/`int16`, `24`/`s24`/`int24`, `32`/`s32`/`int32`,
        /// `32f`/`f32`/`float`, `64f`/`f64`/`double`; case-insensitive. FLAC takes 16 or 24
        /// only — ffmpeg's FLAC encoder writes at most 24-bit, so 32-bit and float need
        /// `--format wav`.
        #[arg(long, default_value = "s24", value_parser = parse_depth)]
        pub depth: BitDepth,

        /// Renderer selection: only `plus` is accepted. Kept so existing command
        /// lines still parse; hidden from `--help`.
        #[arg(long, default_value = "plus", hide = true, value_parser = parse_renderer_mode)]
        pub mode: RendererMode,

        /// Acoustic profile for the Plus renderer: `pure`, `studio` (default), or `cinema`.
        #[arg(long, default_value = "studio", value_parser = parse_plus_profile)]
        pub plus_profile: PlusProfile,

        /// Plus frontal stereo stage width (0.50 ..= 1.50; overrides profile default).
        #[arg(long, value_parser = parse_plus_width)]
        pub plus_width: Option<f64>,

        /// Plus center dialogue focus (0.00 ..= 1.00; higher = drier, tighter center).
        #[arg(long, value_parser = parse_plus_unit)]
        pub plus_focus: Option<f64>,

        /// Plus surround & rear immersion depth (0.50 ..= 1.50; overrides profile default).
        #[arg(long, value_parser = parse_plus_surround)]
        pub plus_surround: Option<f64>,

        /// Plus dry ITU-BS.1116 lateral early-reflection externalization (0.00 ..= 1.00).
        #[arg(long, value_parser = parse_plus_unit)]
        pub plus_externalize: Option<f64>,

        /// Plus causal LR4 bass-mono crossover frequency in Hz (0 ..= 250; 0 disables).
        #[arg(long, value_parser = parse_plus_bass_mono)]
        pub plus_bass_mono: Option<f64>,

        /// Plus coherent LF balance shelf trim in dB (-6.0 ..= 3.0; 340 Hz 1st-order causal shelf on full-range channels; discrete LFE untouched).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_plus_bass_trim)]
        pub plus_bass_trim: Option<f64>,

        /// Plus adaptive 1-ERB frontal phantom-center comb-notch fill (0.00 ..= 1.00).
        #[arg(long, value_parser = parse_plus_unit)]
        pub plus_decomb: Option<f64>,

        /// Plus discrete `.1` LFE gain offset in dB (-12.0 ..= 12.0; 0.0 leaves discrete LFE at unity).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_plus_lfe_gain)]
        pub plus_lfe_gain: Option<f64>,

        /// Apply Plus `--plus-bass-trim` LF balance shelf to discrete `LFE` too (default leaves discrete LFE untouched).
        #[arg(long)]
        pub plus_lfe_lf_trim: bool,

        /// Disable the Plus 120 Hz 4th-order Butterworth low-pass filter on the LFE channel.
        #[arg(long)]
        pub no_lfe_lpf: bool,

        /// Plus physical acoustic scattering engine: `brown-duda` (fast default) or `hankel-magls`
        /// (exact 3D Spherical-Hankel + Coupled Snowman Torso + Order-7 HOA MagLS).
        #[arg(long, default_value = "brown-duda", value_parser = parse_physics_engine)]
        pub plus_physics: PhysicsEngine,

        /// Plus virtual speaker distance in meters for near-field parallax & air absorption (0.25 ..= 10.0, default 2.0).
        #[arg(long, default_value_t = 2.0, value_parser = parse_plus_distance)]
        pub plus_distance: f64,

        /// Plus rigid-sphere head radius in meters (0.065 ..= 0.115, default 0.0875).
        #[arg(long, default_value_t = 0.0875, value_parser = parse_head_radius)]
        pub plus_head_radius: f64,

        /// Plus Snowman head-to-torso spacing in meters (0.20 ..= 0.38, default 0.26).
        #[arg(long, default_value_t = 0.26, value_parser = parse_torso_height)]
        pub plus_torso_height: f64,

        /// Plus individualized broad pinna HF shelf in dB (-4.0 ..= +4.0, default 0.0).
        #[arg(long, allow_negative_numbers = true, default_value_t = 0.0, value_parser = parse_pinna_shelf)]
        pub plus_pinna_shelf: f64,

        /// 1D Webster horn equation ear-canal length in mm (0 disables the canal model;
        /// otherwise 15.0 ..= 38.0; 25.0 = reference unity).
        #[arg(long, default_value_t = 25.0, value_parser = parse_ear_canal_mm)]
        pub ear_canal_mm: f64,

        /// Gardner non-uniform partitioned convolution for long BRIRs (default on).
        /// `--plus-nupola false` selects the uniform FDL-UPOLA reference engine.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        pub plus_nupola: bool,

        /// Use exact Slepian DPSS Heisenberg-optimal tail window instead of Half-Kaiser.
        #[arg(long)]
        pub plus_slepian: bool,

        /// Enable orthogonal-scattering FDN (lossless Schlecht-Habets prototype, scalar
        /// per-line absorption) + ternary Velvet Noise late externalization tail.
        #[arg(long)]
        pub plus_fdn: bool,

        /// Enable Kermit-Canfield & Abel Bark-warped all-pass decorrelation (0.000 dB ripple) on surrounds.
        #[arg(long)]
        pub plus_warped_decorr: bool,

        /// Send the final stereo stage through 2x2 transaural crosstalk cancellation
        /// and write that instead. The binaural render is the XTC stage's input; two
        /// desk speakers then reproduce the binaural image.
        #[arg(long)]
        pub xtc: bool,

        /// Plain 2.0 -> 2x2 XTC -> two speakers, with no binaural renderer at all.
        /// The input must be a two-channel file.
        #[arg(long)]
        pub xtc_stereo: bool,

        /// XTC speaker half-span in degrees (default 20; narrower spans keep the
        /// clean-separation band higher). Requires `--xtc` or `--xtc-stereo`.
        #[arg(long, value_parser = parse_xtc_span_deg)]
        pub xtc_span_deg: Option<f64>,

        /// XTC speaker distance from the head centre in metres (default 0.9).
        /// Requires `--xtc` or `--xtc-stereo`.
        #[arg(long, value_parser = parse_xtc_dist_m)]
        pub xtc_dist_m: Option<f64>,

        /// XTC Tikhonov regularization relative to the largest singular value
        /// (default 0.02). Requires `--xtc` or `--xtc-stereo`.
        #[arg(long, value_parser = parse_xtc_reg_beta)]
        pub xtc_reg_beta: Option<f64>,

        /// XTC Linkwitz-Riley 4th-order bass-bypass crossover in Hz (default 120;
        /// 0 runs the XTC filters over the full band). Requires `--xtc` or
        /// `--xtc-stereo`.
        #[arg(long, value_parser = parse_xtc_bass_hz)]
        pub xtc_bass_hz: Option<f64>,

        /// Virtual room temperature in Celsius for Cramer (1993) speed of sound & ISO 9613-1 air absorption (-20 ..= 50, default 21.5).
        #[arg(long, allow_negative_numbers = true, default_value_t = 21.5, value_parser = parse_room_temp_c)]
        pub room_temp_c: f64,

        /// Virtual room relative humidity in percent for O2/N2 vibrational relaxation (0 ..= 100, default 45.0).
        #[arg(long, default_value_t = 45.0, value_parser = parse_room_rh)]
        pub room_rh: f64,

        /// Virtual room atmospheric CO2 concentration in ppm (0 ..= 10000, default 420.0).
        #[arg(long, default_value_t = 420.0, value_parser = parse_co2_ppm)]
        pub co2_ppm: f64,

        /// Virtual room barometric pressure in kPa (50 ..= 120, default 101.325).
        #[arg(long, default_value_t = 101.325, value_parser = parse_room_pressure_kpa)]
        pub room_pressure_kpa: f64,

        /// Hybrid 3D room preset. The value list is generated from
        /// `ShoeboxPreset::ALL` in `cli_command`, so the help always names every preset the
        /// parser accepts; `anechoic`/`none`/`off` disable the room. A 2.0 input needs
        /// `--upmix` for the room to render: Plus passes a stereo input through untouched,
        /// and the plan warns when the upmixer is off.
        #[arg(long, default_value = "anechoic", value_parser = parse_room_preset)]
        pub room: RoomChoice,

        /// 3D Room synthesis quality tier: `preview` (65k-voxel FDTD + 2,048 rays, default)
        /// or `production` (260k-voxel FDTD + 50,000 rays). The FDTD band limit is
        /// room-dependent: 500/670 Hz at 6 PPW in the 6x5x3 m control room, 275/437 Hz in
        /// the 12x9.5x5.2 m theater. IR length follows the room RT60, not the tier.
        #[arg(long, default_value = "preview", value_parser = parse_room_quality)]
        pub room_quality: RoomQuality,

        /// Optional JSON file defining custom 3D room dimensions, wall absorption, listener position, and desk baffle edges.
        #[arg(long)]
        pub room_json: Option<PathBuf>,

        /// Optional 3D head & pinna scan for exact 3D Helmholtz FMM-BEM personalized HRTF
        /// synthesis: Wavefront `.obj` directly, or `.ply` (ASCII / binary little-endian),
        /// which is validated and staged as a temporary OBJ for the render pipeline.
        #[arg(long)]
        pub head_mesh: Option<PathBuf>,

        /// Decode the input as the pre-HRTF order-7 ACN/N3D bus (the
        /// `--bridge-mode hoa7-bus` output): 64-channel 32-bit float WAV at the stream's
        /// own rate, unity, no head. With `--room`/`--room-json` the bus is decoded to the
        /// `--upmix-layout` speaker bed (7.1.4 or 9.1.6) and rendered through the selected
        /// room and head; with no room it is decoded straight to binaural L/R with the
        /// selected head (`--sofa` > `--head-mesh` > snowman). `--upmix-layout hoa7` names
        /// no bed, so a room selection with it is refused rather than silently rendered
        /// anechoic. The normal mastering stages run either way, and a 16-channel file is
        /// refused as the 9.1.6 bed, not mistaken for the bus. `--ambisonic-routing`
        /// selects the decode explicitly: `auto` (default; a room selects the bed, no
        /// room is the anechoic binaural decode), `hoa7` (always the anechoic binaural
        /// decode; a room is refused), or `bed-auto` (always the bit-exact 7.1.4/9.1.6
        /// bed decode through the Plus renderer, even with an anechoic room).
        #[arg(long)]
        pub input_ambisonic: bool,

        /// Routing for the `--input-ambisonic` bus: `auto`, `hoa7` or `bed-auto`.
        ///
        /// `bed-auto` decodes the 64-channel bus with the same fixed mode-matching +
        /// max-rE matrix the bed path uses (`--upmix-layout 7.1.4`/`9.1.6`), then runs
        /// the Plus room renderer; `hoa7` is the anechoic MagLS binaural decode. Only
        /// meaningful with `--input-ambisonic`.
        #[arg(long, value_name = "ROUTE", value_parser = parse_ambisonic_routing)]
        pub ambisonic_routing: Option<AmbisonicRouting>,

        /// Write the bilateral FMM-BEM HRIR set for `--head-mesh` to this AES69
        /// `SimpleFreeFieldHRIR` SOFA file, then exit without rendering. The grid is a
        /// stated spherical Fibonacci lattice of `--sofa-directions` points at
        /// `--plus-distance`; `Data.IR` is 48 kHz and 4096 samples (a power of two, so
        /// the solver's full inverse FFT is stored). Prints direction count, IR length
        /// and file size. The path must end in `.sofa`.
        ///
        /// The export is an action, not render state: combining it with another
        /// action verb (or `--dry-run`, which promises no writes) would return
        /// before the export and silently skip the file it was asked to write, so
        /// those combinations are refused.
        #[arg(long, value_name = "SOFA")]
        pub sofa_out: Option<PathBuf>,

        /// Number of directions in the `--sofa-out` grid (256..=1200).
        #[arg(
            long,
            default_value_t = abras_core::sofa::BEM_SOFA_DIRECTION_COUNT,
            value_parser = parse_sofa_directions,
            requires = "sofa_out"
    )]
        pub sofa_directions: usize,

        /// Export the measured `--sofa` set as a HeSuVi-compatible 14-channel
        /// 32-bit-float WAV plus an Equalizer APO `config.txt` in this directory,
        /// then exit without rendering. The export is 48 kHz, 24,000 samples
        /// (500 ms) per direction, normalized to -2 dBFS; the APO convolver needs
        /// the Windows output device at 48 kHz. PCM16 is not written: kode54's
        /// converter accepts only format tag 3 (32-bit float).
        ///
        /// The export is an action, not render state (like `--sofa-out`), so it
        /// cannot be combined with another action verb.
        #[arg(long, value_name = "DIR")]
        pub hesuvi_out: Option<PathBuf>,

        /// Sample rate the generated Equalizer APO config targets. Must equal the
        /// 48 kHz rate of the exported IR; any other value is refused.
        #[arg(
            long,
            value_name = "HZ",
            default_value_t = 48_000,
            requires = "hesuvi_out"
        )]
        pub hesuvi_rate: u32,

        /// Bake a Regime-2 headphone correction into a measured SOFA set and write
        /// `<stem>.hptf.sofa` plus a `<stem>.hptf.json` sidecar beside it, then exit
        /// without rendering. Needs `--sofa` (or a `--profile-load` bundle that
        /// states one) and a target: either an explicit `--df-target` knot file or
        /// a named `--target-preset` recipe. The written set has the bake's preamp
        /// folded in and recorded in the sidecar. The bake is an action, not render
        /// state (like `--sofa-out`), so it cannot be combined with another action
        /// verb.
        #[arg(long)]
        pub hptf_bake: bool,

        /// Run a recorded exponential-sweep HpTF measurement and write
        /// `<stem>.hptf.sofa` plus a `<stem>.hptf.json` sidecar beside it, then
        /// exit without rendering. The value is the measurement WAV: the sweep as
        /// captured through the headphone/rig, two channels (left ear, right ear)
        /// at one sample rate. The Farina inverse filter comes from
        /// `--hptf-sweep-start-hz`/`--hptf-sweep-end-hz`/`--hptf-sweep-duration-s`,
        /// or from `--hptf-sweep-ref` when the actual played sweep was captured.
        /// The written set is a `SimpleFreeFieldHRIR` record (`M = 1` reference
        /// direction, `R = 2` ears, `N = --hptf-ir-length`), which `--hptf-bake`
        /// and the renderer's `--sofa` path both read.
        #[arg(long, value_name = "WAV")]
        pub hptf_sweep: Option<PathBuf>,

        /// Reference sweep WAV for `--hptf-sweep`: the excitation as actually
        /// played (for example a loopback capture). Channel 0 is used; the file
        /// must share the measurement's sample rate and hold exactly the sample
        /// count the sweep parameters ask for. Without this flag the ideal
        /// exponential sweep is generated from the parameters.
        #[arg(long, value_name = "WAV", requires = "hptf_sweep")]
        pub hptf_sweep_ref: Option<PathBuf>,

        /// Write the measured HpTF SOFA here instead of `<stem>.hptf.sofa` beside
        /// the measurement WAV. The sidecar takes the same path with a `.json`
        /// extension.
        #[arg(long, value_name = "FILE", requires = "hptf_sweep")]
        pub hptf_sweep_out: Option<PathBuf>,

        /// Exponential-sweep start frequency in Hz for `--hptf-sweep` (default 20).
        #[arg(
            long,
            value_name = "HZ",
            default_value_t = 20.0,
            requires = "hptf_sweep"
        )]
        pub hptf_sweep_start_hz: f64,

        /// Exponential-sweep end frequency in Hz for `--hptf-sweep` (default
        /// 20000). Must stay below the recording's Nyquist frequency.
        #[arg(
            long,
            value_name = "HZ",
            default_value_t = 20_000.0,
            requires = "hptf_sweep"
        )]
        pub hptf_sweep_end_hz: f64,

        /// Exponential-sweep duration in seconds for `--hptf-sweep` (default 5).
        /// With `--hptf-sweep-ref` this also fixes the reference length the file
        /// must match.
        #[arg(long, value_name = "S", default_value_t = 5.0, requires = "hptf_sweep")]
        pub hptf_sweep_duration_s: f64,

        /// Frequency the measured HpTF is normalized to 0 dB at, in Hz (default
        /// 1000). The API measures the HpTF *shape*: absolute sensitivity needs a
        /// coupler calibration, so a recording gain is normalized away here.
        #[arg(
            long,
            value_name = "HZ",
            default_value_t = abras_core::hptf::DEFAULT_REFERENCE_FREQ_HZ,
            requires = "hptf_sweep"
    )]
        pub hptf_ref_freq_hz: f64,

        /// Fractional-octave smoothing width for the measured HpTF (default 1/12
        /// octave).
        #[arg(
            long,
            value_name = "OCT",
            default_value_t = abras_core::hptf::DEFAULT_SMOOTHING_OCTAVES,
            requires = "hptf_sweep"
    )]
        pub hptf_smoothing_octaves: f64,

        /// FFT size of the measured HpTF spectrum (power of two, >= 256; default
        /// 65536).
        #[arg(
            long,
            value_name = "N",
            default_value_t = 65_536,
            requires = "hptf_sweep"
        )]
        pub hptf_fft_size: usize,

        /// Impulse-response samples retained after peak alignment (default 16384;
        /// also the `N` dimension of the written SOFA).
        #[arg(
            long,
            value_name = "N",
            default_value_t = 16_384,
            requires = "hptf_sweep"
        )]
        pub hptf_ir_length: usize,

        /// Samples kept before the detected impulse peak (default 64; must be
        /// smaller than `--hptf-ir-length`).
        #[arg(long, value_name = "N", default_value_t = 64, requires = "hptf_sweep")]
        pub hptf_pre_roll: usize,

        /// Diffuse-field target curve for `--hptf-bake`: `frequency_hz,level_db`
        /// knots, one per line. Blank lines and `#` comments are ignored;
        /// frequencies must be finite, positive and strictly increasing.
        #[arg(long, value_name = "FILE", requires = "hptf_target_mode")]
        pub df_target: Option<PathBuf>,

        /// Named target recipe for `--hptf-bake`: `flat`, `harman-2018`,
        /// `beta-2024` or `kb5000-7`. `flat` embeds its unity curve; the other
        /// recipes carry the published constants and need `--target-base` with the
        /// operator's own copy of the published curve (measurement data is not
        /// redistributed). Mutually exclusive with `--df-target`.
        #[arg(
            long,
            value_name = "NAME",
            requires = "hptf_target_mode",
            conflicts_with = "df_target"
        )]
        pub target_preset: Option<String>,

        /// Baseline curve for `--target-preset` (with `--hptf-bake`) or for the
        /// `--downstream-eq` recipe, in the `--df-target` knot format. Required by
        /// every recipe except `flat` (which embeds its own). The action named on
        /// the command line decides which one consumes it; a bare occurrence is
        /// refused.
        #[arg(long, value_name = "FILE")]
        pub target_base: Option<PathBuf>,

        /// Target family for `--hptf-bake`: `harman` (default), `diffuse` or
        /// `spatial`. Takes precedence over a recipe's own family.
        #[arg(
            long,
            value_name = "FAMILY",
            requires = "hptf_target_mode",
            value_parser = parse_target_family
    )]
        pub target_family: Option<TargetFamily>,

        /// Bass-shelf trim (dB) around 105 Hz for the parameterized target. An
        /// explicit value wins over a recipe's, `0.0` included.
        #[arg(
            long,
            value_name = "DB",
            allow_negative_numbers = true,
            value_parser = parse_target_bass,
            requires = "hptf_target_mode"
        )]
        pub target_bass: Option<f64>,

        /// Ear-gain high-shelf trim (dB) around 2.5 kHz. An explicit value wins
        /// over a recipe's, `0.0` included.
        #[arg(
            long,
            value_name = "DB",
            allow_negative_numbers = true,
            value_parser = parse_target_mid,
            requires = "hptf_target_mode"
        )]
        pub target_mid: Option<f64>,

        /// Log-frequency tilt (dB/octave, anchored at 1 kHz). An explicit value
        /// wins over a recipe's, `0.0` included.
        #[arg(
            long,
            value_name = "DB",
            allow_negative_numbers = true,
            value_parser = parse_target_tilt,
            requires = "hptf_target_mode"
        )]
        pub target_tilt: Option<f64>,

        /// Target policy for `--hptf-bake`: `flat` (default) fits the caller's
        /// knots unchanged, keeping the bake bit-identical to the pre-H13 path;
        /// `iso226` adds the ISO 226:2023 level-dependent equal-loudness
        /// compensation between `--iso226-playback-phon` and
        /// `--iso226-reference-phon` to those knots on the flat diffuse-field
        /// basis (the binaural chain already reproduces the loudspeaker's eardrum
        /// signal, so no Missing-6dB shelf is added).
        #[arg(
            long,
            value_name = "POLICY",
            default_value = "flat",
            requires = "hptf_target_mode"
        )]
        pub target_policy: TargetPolicyArg,

        /// Playback loudness level in phon (1 kHz dB SPL) for
        /// `--target-policy iso226`. Ignored under `flat`.
        #[arg(
            long,
            value_name = "PHON",
            default_value_t = 60.0,
            requires = "hptf_target_mode"
        )]
        pub iso226_playback_phon: f64,

        /// Reference (mastering) loudness level in phon (1 kHz dB SPL) for
        /// `--target-policy iso226`. Ignored under `flat`.
        #[arg(
            long,
            value_name = "PHON",
            default_value_t = 83.0,
            requires = "hptf_target_mode"
        )]
        pub iso226_reference_phon: f64,

        /// Export the baked Regime-2 correction as an Equalizer APO preset fitted
        /// with `--peq-bands` Vicanek matched biquads. The block is guarded by the
        /// SOFA set's sample rate, so another device rate is a no-op rather than a
        /// silently different filter.
        #[arg(long, value_name = "FILE", requires = "hptf_bake")]
        pub peq_out: Option<PathBuf>,

        /// Peaking bands for `--peq-out` (1..=32).
        #[arg(
            long,
            value_name = "N",
            default_value_t = 8,
            value_parser = parse_peq_bands
    )]
        pub peq_bands: usize,

        /// Export the same correction as a 32-section Balázs Bank fixed-pole
        /// parallel IIR (the exact parallel structure, for hosts that can load
        /// coefficients rather than a cascaded biquad list).
        #[arg(long, value_name = "FILE", requires = "hptf_bake")]
        pub peq_bank_out: Option<PathBuf>,

        /// Coupling prior for `--hptf-bake`: `open`, `closed` (default) or `iem`
        /// (the 711-coupler notch, `Iem711Params::default()`).
        #[arg(
            long,
            value_name = "PRIOR",
            default_value = "closed",
            value_parser = parse_fec_prior,
            requires = "hptf_target_mode"
    )]
        pub fec_prior: FecPrior,

        /// FEC uncertainty policy for `--hptf-bake`: `auto` (default) keeps the H1
        /// σ-gated noise model; `off` clears `Regime2Config.fec_uncertainty`, so
        /// the coupling prior still shapes the target but no longer widens the
        /// fit's per-bin noise model. Prior class (`--fec-prior`) and uncertainty
        /// policy are separate choices.
        #[arg(
            long,
            value_name = "POLICY",
            default_value = "auto",
            requires = "hptf_target_mode"
        )]
        pub fec_uncertainty: FecUncertaintyArg,

        /// Regularized-inversion knee policy for `--hptf-bake`: `auto` (default)
        /// reads it from the measured curve, `on` fixes the 3.0 dB floor knee,
        /// `off` disables regularization (exact inversion).
        #[arg(
            long,
            value_name = "MODE",
            default_value = "auto",
            requires = "hptf_target_mode"
        )]
        pub regularize: RegularizeArg,

        /// Operator ear-canal preference for `--hptf-bake`: a peaking gain over the
        /// default canal band, in dB, added to the correction before FIR synthesis.
        /// `0.0` (default) skips the stage exactly and keeps the bake bit-identical
        /// to the pre-H4 path.
        #[arg(
            long,
            value_name = "DB",
            default_value_t = 0.0,
            value_parser = parse_canal_gain_db,
            requires = "hptf_target_mode"
    )]
        pub canal_gain_db: f64,

        /// Capture reference of the measured `--sofa` set for `--hptf-bake`: `off`
        /// (default; the set is already at the eardrum reference), `blocked` (probe
        /// at the blocked canal entrance) or `in-ear` (probe inserted
        /// `--stand-to-ear-probe-mm`). The conversion multiplies the set by the
        /// Webster canal transmission and the Møller pressure division at the
        /// capture plane before the Regime-2 fit.
        #[arg(
            long,
            value_name = "MODE",
            default_value = "off",
            value_parser = parse_stand_to_ear_mode,
            requires = "hptf_bake"
    )]
        pub stand_to_ear: abras_core::stand_to_ear::CaptureMode,

        /// Effective ear-canal length for `--stand-to-ear`, in millimetres
        /// (15..=38; the Webster model's documented span).
        #[arg(
            long,
            value_name = "MM",
            default_value_t = 25.0,
            requires = "hptf_bake"
        )]
        pub stand_to_ear_canal_mm: f64,

        /// Probe insertion depth for `--stand-to-ear in-ear`, in millimetres
        /// (0..=15). The remaining canal must stay at least 15 mm long.
        #[arg(long, value_name = "MM", default_value_t = 0.0, requires = "hptf_bake")]
        pub stand_to_ear_probe_mm: f64,

        /// Acoustic source impedance loading the canal at the capture plane:
        /// `free-field` (default; unflanged-pipe radiation), `ideal` (open circuit)
        /// or `measured` (needs `--stand-to-ear-source-file`).
        #[arg(
            long,
            value_name = "MODEL",
            default_value = "free-field",
            value_parser = parse_stand_to_ear_source,
            requires = "hptf_bake"
    )]
        pub stand_to_ear_source: abras_core::stand_to_ear::SourceModel,

        /// Measured source impedance knots for `--stand-to-ear-source measured`:
        /// `frequency_hz,real_rayl,imag_rayl` per line, in rayl, at least two
        /// strictly increasing frequencies. Blank lines and `#` comments are
        /// ignored.
        #[arg(long, value_name = "FILE", requires = "hptf_bake")]
        pub stand_to_ear_source_file: Option<PathBuf>,

        /// Optional `sigma_r(f)` uncertainty knots for `--hptf-bake`, in the same
        /// `frequency_hz,level_db` format as `--df-target`.
        #[arg(long, value_name = "FILE", requires = "hptf_bake")]
        pub sigma_r: Option<PathBuf>,

        /// Write the identity / KB5000-bridge / Regime-2 A/B sets (`identity.sofa`,
        /// `bridge.sofa`, `regime2.sofa`) into this directory. Errors are measured
        /// at unity gain, before the deliverable's preamp scalar is folded in.
        #[arg(long, value_name = "DIR", requires = "hptf_bake")]
        pub hptf_ab_dir: Option<PathBuf>,

        /// Apply a downstream headphone target bridge to the measured `--sofa` set
        /// and write `<stem>.downstream-<target>.sofa` plus a `.json` sidecar beside
        /// it, then exit without rendering. The value names a catalogue recipe
        /// (`kb5000_7`, `flat`, `harman-2018`, `beta-2024`); a recipe whose curve is
        /// not embedded needs `--target-base` with the operator's copy. The bridge
        /// divides out the set's diffuse field and applies the regularized
        /// (±3.5 dB) target ratio, so a downstream EQ chain that multiplies by the
        /// target completes the set to the raw HRIR. This is an action, not render
        /// state (like `--hptf-bake`), so it cannot be combined with another action
        /// verb.
        #[arg(long, value_name = "TARGET")]
        pub downstream_eq: Option<String>,

        /// Bake the HyprEQ headphone correction for `<MODEL>` into every direction
        /// of the measured `--sofa` set and write `<stem>.headphone.sofa` plus a
        /// `<stem>.headphone.json` sidecar beside it, then exit without rendering.
        /// The value is either a path to an AutoEq/Oratory1990 `frequency,raw` CSV
        /// (or a Squiglink TSV export), or a model name resolved under
        /// `$ABRAS_HEADPHONE_MEASUREMENTS` (colon-separated directories),
        /// `$XDG_DATA_HOME/abras/headphones` and
        /// `$XDG_CACHE_HOME/abras/headphones` (with `.csv`, `.tsv` or `.txt`
        /// appended). The whole measurement ensemble is collapsed with
        /// `--headphone-ensemble`, and its `sigma_r(f)` spread is the Regime-2
        /// noise model, so the fit is against the model rather than a single
        /// capture. One common minimum-phase FIR is convolved into every direction
        /// and receiver, preserving each direction's ITD; the written set is
        /// self-contained and needs no downstream `ir.wav`. The target comes from
        /// `--df-target` or `--target-preset` exactly as for `--hptf-bake`. This
        /// is an action, not render state, so it cannot be combined with another
        /// action verb.
        #[arg(long, value_name = "MODEL")]
        pub headphone: Option<String>,

        /// How the `--headphone` measurement ensemble collapses to one design
        /// curve: `median`, `rms` (default; power-domain mean), `upper-variance`
        /// (alpha 1.0) or `average`. The collapsed curve is the measured response
        /// the filter is fitted against; the ensemble spread always supplies
        /// `sigma_r(f)`.
        #[arg(
            long,
            value_name = "MODE",
            default_value = "rms",
            requires = "headphone",
            value_parser = parse_headphone_ensemble
    )]
        pub headphone_ensemble: EnsembleMode,

        /// Measured AES69 `SimpleFreeFieldHRIR` SOFA file (for example a HUTUBS subject):
        /// the room MagLS decoder and the direct virtual-speaker HRIRs come from the
        /// measured set instead of the synthesized head. Mutually exclusive with
        /// `--head-mesh`.
        #[arg(long, value_name = "SOFA")]
        pub sofa: Option<PathBuf>,

        /// Rescale the measured set's ITD to this listener's effective head radius in
        /// millimetres (`sofa::customize_sofa_itd`). The source radius the dataset's ITD
        /// corresponds to is derived from the data by Woodworth's law unless
        /// `--sofa-source-radius-mm` overrides it.
        #[arg(long, value_name = "MM", value_parser = parse_sofa_radius_mm)]
        pub sofa_itd_radius_mm: Option<f64>,

        /// Override the measured set's effective head radius in millimetres (the radius
        /// its ITD corresponds to) when the Woodworth derivation is unreliable.
        #[arg(long, value_name = "MM", value_parser = parse_sofa_radius_mm)]
        pub sofa_source_radius_mm: Option<f64>,

        /// Build the room MagLS decoder with the paper notch mask (`NotchMaskConfig::PAPER`)
        /// instead of the production mask. Requires `--sofa`.
        #[arg(long)]
        pub masked_magls: bool,

        /// Load a `abras-profile/2` bundle: engine mode, head (measured SOFA or BEM
        /// mesh), room selection and the full PlusCfg snapshot. Values the file
        /// states are authoritative: an explicit command-line flag for the same
        /// parameter is an error, not an override. Every asset the load uses is
        /// verified against the file's sha256 first. The standalone `--sofa-out`
        /// export is allowed with a loaded profile (the profile supplies the head);
        /// `--profile-save` stays exclusive with it, because the export returns
        /// before any post-batch save could describe what ran.
        #[arg(
            long,
            value_name = "FILE",
            conflicts_with_all = [
                "caps",
                "list_devices",
                "bridge_probe",
                "bridge_decode",
                "bridge_render",
                "monitor"
            ]
    )]
        pub profile_load: Option<PathBuf>,

        /// Write the effective render configuration as a `abras-profile/2`
        /// sidecar. The sidecar references the SOFA/mesh/room assets in place and
        /// records their sha256; no audio is baked. Without input files it writes
        /// and exits; with input it is written after a successful render and
        /// describes exactly what produced the output. The engine extension
        /// blocks the schema can express (`engine.vbe`, `engine.retinex`,
        /// `engine.ambisonic_routing`) are recorded from the flags. XTC is a
        /// render mode, not an engine block: `--xtc`/`--xtc-stereo` cannot be
        /// combined with a save, and an XTC knob without its mode is refused; a
        /// loaded `engine.xtc` block is preserved on re-save.
        #[arg(long, value_name = "FILE")]
        pub profile_save: Option<PathBuf>,

        /// Execute Plus binaural FIR convolution strictly inside the 64-bit Goldilocks prime field (Z/pZ, p=2^64-2^32+1) via NTT (0 ULP intermediate rounding error).
        #[arg(long)]
        pub exact_ntt: bool,

        /// Opt-in zero-FMA CUDA GPU offload (3D FDTD, ray tracing, BEM matvec, Ozaki-II Tensor Core
        /// GEMM, Stockham FFT, Goldilocks NTT) when built with `--features cuda` and an NVIDIA GPU is
        /// attached (falls back deterministically to CPU otherwise).
        #[arg(long)]
        pub cuda: bool,

        /// Tensor Core precision for Ozaki-II CRT FP64 GEMM when `--cuda` is active:
        /// `auto` (single-limb INT8 on sm_75..sm_120a), `nvfp4` (explicit, sm_120a only),
        /// `fp8`, `int8`, or `fp16`; unsupported formats downgrade per `resolve_for_arch`.
        #[arg(long, default_value = "auto", value_parser = parse_cuda_precision)]
        pub cuda_precision: CudaTensorPrecision,

        /// Non-intrusive Klippel (2006) + King–Agerkvist (JAES 2018) electro-mechanical-thermal
        /// transducer assessment: `none` (default), `headphone-dynamic`, `headphone-planar`, or `studio-monitor`.
        #[arg(long, default_value = "none", value_parser = parse_transducer_profile)]
        pub assess: TransducerProfile,

        /// Over-sampling ratio the true peak is measured at: 2, 4, 8, 16 or 32 ("x4" works
        /// too). Every render reports the result, quoted with this ratio, because a dBTP
        /// without one is not a comparable number.
        #[arg(long = "true-peak", default_value = "4", value_parser = parse_ratio)]
        pub true_peak: Ratio,

        /// Setpoint: one number, two effects. The file is trimmed by this many dB and nothing
        /// in it is left above this many dBTP, so -4 leaves the file 4 dB quieter with a -4
        /// dBTP ceiling. The trim is a constant gain on every sample; the limiter is then left
        /// with only the peaks that survive it, which is the cheap way to hold a ceiling.
        /// Conflicts with --gain and --ceiling, which set the two halves separately.
        #[arg(long, allow_negative_numbers = true, value_parser = parse_ceiling_db)]
        pub setpoint: Option<f64>,

        /// Gain staging alone: a constant gain on every sample, in dB (-24 ..= 0), before the
        /// limiter.
        #[arg(long, allow_negative_numbers = true, default_value_t = 0.0, value_parser = parse_gain_db)]
        pub gain: f64,

        /// Leave the limiter off: a true-peak meter reading and nothing else. The default is
        /// on, so this is the opt-out rather than the opt-in, and it is the only way to get a
        /// render that adds neither latency nor level management to the source.
        #[arg(long)]
        pub no_limit: bool,
        /// Remove DC before the gain trim and the limiter, with a 5 Hz first-order blocker
        /// (exactly zero at DC, exactly unity at Nyquist).
        ///
        /// Off by default: the renderer's own DC contribution is a settled +4e-10 on the left,
        /// so enabling this changes the output samples. Ask for this when the *source* carries
        /// DC, or an impulse response does, since the 7.1 matrix carries an input offset to
        /// +5.18 on the left, where the limiter reads it as level.
        #[arg(long)]
        pub dc_block: bool,

        /// Limit the true peak. On by default now; kept so an existing command line still
        /// means what it says.
        #[arg(long)]
        pub limit: bool,

        /// True-peak ceiling, in dBTP (-24 ..= 0). Defaults to -3.
        // `allow_negative_numbers` because `--ceiling -1` is how it is typed, and without it
        // clap reads the -1 as a flag and refuses the whole command line.
        #[arg(long, allow_negative_numbers = true, value_parser = parse_ceiling_db)]
        pub ceiling: Option<f64>,

        /// Lookahead the transient stage may use, in ms (0.2 ..= 2.0). A deeper filter needs
        /// more; what was actually used is reported, because a deep filter cannot honour a
        /// shallow ask and the report says so instead of showing the number you typed.
        #[arg(long, default_value_t = DEFAULT_LOOKAHEAD_MS, value_parser = parse_lookahead_ms)]
        pub lookahead: f64,

        /// How fast the slow stage's gain reduction arrives, in ms (1 ..= 200).
        #[arg(long, default_value_t = DEFAULT_ATTACK_MS, value_parser = parse_attack_ms)]
        pub attack: f64,

        /// How fast the slow stage lets go, in ms (10 ..= 5000).
        #[arg(long, default_value_t = DEFAULT_RELEASE_MS, value_parser = parse_release_ms)]
        pub release: f64,

        /// Channel linking of the transient stage, percent (0 ..= 100). At 100 a peak in one
        /// channel ducks both; turned down, a short peak is removed only where it is.
        #[arg(long, default_value_t = 100.0, value_parser = parse_link_pct)]
        pub link_transient: f64,

        /// Channel linking of the slow stage, percent (0 ..= 100). Worth turning down before
        /// the transient one: the slow stage moves level over tenths of a second, and a shared
        /// movement of that length is what pulls a stereo image about.
        #[arg(long, default_value_t = 75.0, value_parser = parse_link_pct)]
        pub link_release: f64,

        /// Over-sampling ratio the limiter runs at. Defaults to 8, which is deeper than the
        /// meter's 4 on purpose: the printed ITU bank reads up to 0.6 dB low on a crest
        /// between grid points, and a ceiling cannot be held with a meter that low.
        #[arg(long, value_parser = parse_ratio)]
        pub limit_ratio: Option<Ratio>,

        /// Limiter character style: `transparent` (bit-exact default linear ramp) or
        /// `punchy` (Luff (2022) C^1 2-stage boxcar lookahead + log-domain slow stage + optional ADAA2 soft clipper).
        #[arg(long, default_value = "transparent", value_parser = parse_limiter_style)]
        pub limit_style: LimiterStyle,

        /// Pre-limiter Residual ADAA2 C^2 soft-clipper drive in dB (0.0 ..= 6.0; active in `--limit-style punchy`).
        #[arg(long, default_value_t = 0.0, value_parser = parse_clip_drive_db)]
        pub limit_clip_db: f64,

        /// Enable patent-clean 2.0 → 7.1 Primary-Ambient Extraction (PAE) upmixer (He PCA+ASE + APES + Kraft-Zölzer decorrelators) before the Plus downmix.
        #[arg(long)]
        pub upmix: bool,

        /// Upmixer center dialogue lock strength (0.0 ..= 1.0, default 0.80).
        #[arg(long, default_value_t = 0.80, value_parser = parse_unit_01)]
        pub upmix_center: f64,

        /// Upmixer side-surround (SL/SR) ambient bed weight (0.0 ..= 1.5, default 0.85).
        #[arg(long, default_value_t = 0.85, value_parser = parse_upmix_level)]
        pub upmix_surround: f64,

        /// Upmixer rear-surround (BL/BR) ambient bed weight (0.0 ..= 1.5, default 0.75).
        #[arg(long, default_value_t = 0.75, value_parser = parse_upmix_level)]
        pub upmix_rear: f64,

        /// Disable LR4 LFE sub-bass extraction in the 2.0 → 7.1 upmixer.
        #[arg(long)]
        pub upmix_no_lfe: bool,

        /// Upmixer LR4 LFE crossover cutoff in Hz (60 ..= 160, default 120).
        #[arg(long, default_value_t = 120.0, value_parser = parse_lfe_hz)]
        pub upmix_lfe_hz: f64,

        /// Upmixer Kraft-Zölzer Schroeder all-pass decorrelation blend on surrounds (0.0 ..= 1.0, default 1.0).
        #[arg(long, default_value_t = 1.0, value_parser = parse_unit_01)]
        pub upmix_decorr: f64,

        /// Upmix engine: `legacy` PAE+APES 2.0→7.1, `exact-itu` BS.775-exact 2.0→7.1.4, or `immersive-3d` decorrelated 3D beds.
        #[arg(long, default_value = "legacy", value_parser = parse_upmix_mode)]
        pub upmix_mode: UpmixMode,

        /// Target layout for the non-legacy upmix modes: `7.1.4`/`9.1.6` speaker beds,
        /// or `hoa7` (order-7 HOA decoded straight to binaural L/R; bypasses the
        /// speaker renderer and is anechoic only — a room selection with it is refused,
        /// as is `--input-ambisonic` with a room, which needs a bed).
        #[arg(long, default_value = "7.1.4", value_parser = parse_upmix_layout)]
        pub upmix_layout: UpmixLayout,

        /// Ceiling high-pass cutoff in Hz for the 3D upmix (180 ..= 220, default 200).
        #[arg(long, default_value_t = 200.0, value_parser = parse_top_hpf_hz)]
        pub upmix_top_hpf: f64,

        /// Optional ceiling low-pass cutoff in Hz for the 3D upmix (1000 ..= 20000).
        #[arg(long, value_parser = parse_top_lpf_hz)]
        pub upmix_top_lpf: Option<f64>,

        /// Ceiling spectral tilt in dB/octave relative to 1 kHz (-6.0 ..= +6.0, default 0.0).
        #[arg(long, allow_negative_numbers = true, default_value_t = 0.0, value_parser = parse_upmix_tilt)]
        pub upmix_tilt: f64,

        /// Primary share sent to the side beds on wide-pan content (0.0 ..= 1.0, default 0.0).
        #[arg(long, default_value_t = 0.0, value_parser = parse_unit_01)]
        pub upmix_wide_pan: f64,

        /// Disable STN dialogue/transient assist in the non-legacy upmix modes.
        #[arg(long)]
        pub upmix_no_stn_assist: bool,

        /// Enable zero-IMD STN psychoacoustic Virtual Bass (Moliner-Välimäki / Mu-Gan-Tan / Oo-Gan-Hawksford).
        #[arg(long)]
        pub vbass: bool,

        /// Virtual Bass sub-bass upper fundamental cutoff in Hz (40 ..= 180, default 100).
        #[arg(long, default_value_t = 100.0, value_parser = parse_vbass_cutoff)]
        pub vbass_cutoff: f64,

        /// Virtual Bass wet harmonic synthesis mix (0.0 ..= 1.0, default 0.45).
        #[arg(long, default_value_t = 0.45, value_parser = parse_unit_01)]
        pub vbass_amount: f64,

        /// Virtual Bass harmonic synthesis drive trim in dB (-12.0 ..= +12.0, default 0.0).
        #[arg(long, allow_negative_numbers = true, default_value_t = 0.0, value_parser = parse_vbass_gain)]
        pub vbass_gain: f64,

        /// Virtual Bass timbre-matched harmonic decay exponent (0.2 ..= 1.5, default 0.65).
        #[arg(long, default_value_t = 0.65, value_parser = parse_vbass_decay)]
        pub vbass_decay: f64,

        /// Virtual Bass transient FEXP1 punch weight (0.0 ..= 1.5, default 0.60).
        #[arg(long, default_value_t = 0.60, value_parser = parse_upmix_level)]
        pub vbass_punch: f64,

        /// Enable STN Micro-Detail & Presence Enhancer (Fierro-Välimäki Fuzzy STN upward contrast on Sines+Transients only, Noise untouched).
        #[arg(long)]
        pub detail: bool,

        /// Micro-Detail upward contrast intensity (0.0 ..= 1.0, default 0.35).
        #[arg(long, default_value_t = 0.35, value_parser = parse_unit_01)]
        pub detail_intensity: f64,

        /// Micro-Detail knee bias (0.0 ..= 1.0, default 0.50).
        #[arg(long, default_value_t = 0.50, value_parser = parse_unit_01)]
        pub detail_bias: f64,

        /// Micro-Detail transient crispness relative weight (0.0 ..= 1.5, default 0.85).
        #[arg(long, default_value_t = 0.85, value_parser = parse_upmix_level)]
        pub detail_transients: f64,

        /// Micro-Detail 2.5 kHz presence shelf emphasis in dB (-3.0 ..= +6.0, default 2.0).
        #[arg(long, allow_negative_numbers = true, default_value_t = 2.0, value_parser = parse_detail_tilt)]
        pub detail_tilt: f64,

        /// Enable Moore 2016 / ISO 532-2 Auditory-Model Perceptual Unmasking Dynamic EQ (minimum-phase FIR).
        #[arg(long)]
        pub unmask: bool,

        /// Perceptual Unmasking recovery strength for masked ERB bands (0.0 ..= 1.0, default 0.35).
        #[arg(long, default_value_t = 0.35, value_parser = parse_unit_01)]
        pub unmask_recover: f64,

        /// Perceptual Unmasking taming strength for dominant masking ERB bands (0.0 ..= 1.0, default 0.35).
        #[arg(long, default_value_t = 0.35, value_parser = parse_unit_01)]
        pub unmask_tame: f64,

        /// Perceptual Unmasking maximum per-band cut/boost in dB (0.5 ..= 12.0, default 4.5).
        #[arg(long, default_value_t = 4.5, value_parser = parse_unmask_max_db)]
        pub unmask_max_db: f64,

        /// Perceptual Unmasking balance bias (-1.0 = tame-biased ..= +1.0 = recover-biased, default 0.0).
        #[arg(long, allow_negative_numbers = true, default_value_t = 0.0, value_parser = parse_signed_unit)]
        pub unmask_bias: f64,

        /// Perceptual Unmasking equal-information ERB reference spectral tilt (-1.0 ..= +1.0, ±3 dB, default 0.0).
        #[arg(long, allow_negative_numbers = true, default_value_t = 0.0, value_parser = parse_signed_unit)]
        pub unmask_brighten: f64,

        /// Enable the RBass-class time-domain Virtual Bass Enhancement in the mastering tail (zero latency).
        #[arg(long)]
        pub vbe: bool,

        /// VBE crossover frequency in Hz (20 ..= 300, default 120).
        #[arg(long, value_parser = parse_vbe_freq)]
        pub vbe_freq: Option<f64>,

        /// VBE wet harmonic send (0.0 ..= 1.0, default 0.50).
        #[arg(long, value_parser = parse_unit_01)]
        pub vbe_amount: Option<f64>,

        /// VBE dry low-band level (0.0 = Original Bass Out ..= 1.0 = Original Bass In, default 1.0).
        #[arg(long, value_parser = parse_unit_01)]
        pub vbe_original_bass: Option<f64>,

        /// VBE harmonic-generator drive in dB (-24.0 ..= +24.0, default 0.0).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_vbe_drive)]
        pub vbe_drive_db: Option<f64>,

        /// VBE harmonic spectral decay in dB/octave (3.0 ..= 6.0, default 4.5).
        #[arg(long, value_parser = parse_vbe_decay)]
        pub vbe_decay: Option<f64>,

        /// VBE highest harmonic generated, inclusive (4 ..= 8, default 6, i.e. 2nd..6th).
        #[arg(long, value_parser = parse_vbe_harmonics)]
        pub vbe_harmonics: Option<u8>,

        /// VBE harmonic bandpass lower corner in octaves above the crossover (0.5 ..= 2.0, default 1.0).
        #[arg(long, value_parser = parse_vbe_band_lo)]
        pub vbe_band_lo_oct: Option<f64>,

        /// VBE harmonic bandpass upper corner in octaves above the crossover (1.5 ..= 4.0, default 2.5).
        #[arg(long, value_parser = parse_vbe_band_hi)]
        pub vbe_band_hi_oct: Option<f64>,

        /// VBE envelope-normalisation time constant in ms (5 ..= 500, default 50).
        #[arg(long, value_parser = parse_vbe_env)]
        pub vbe_env_ms: Option<f64>,

        /// VBE compressor threshold in dBFS RMS (-60 ..= +12, default -3).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_vbe_comp_threshold)]
        pub vbe_comp_threshold_db: Option<f64>,

        /// VBE compressor ratio (1 ..= 20, default 3; 1.0 is transparent).
        #[arg(long, value_parser = parse_vbe_comp_ratio)]
        pub vbe_comp_ratio: Option<f64>,

        /// VBE compressor soft-knee width in dB (0 ..= 24, default 6).
        #[arg(long, value_parser = parse_vbe_comp_knee)]
        pub vbe_comp_knee_db: Option<f64>,

        /// VBE compressor attack in ms (0.1 ..= 100, default 5).
        #[arg(long, value_parser = parse_vbe_comp_attack)]
        pub vbe_comp_attack_ms: Option<f64>,

        /// VBE compressor release in ms (1 ..= 1000, default 120).
        #[arg(long, value_parser = parse_vbe_comp_release)]
        pub vbe_comp_release_ms: Option<f64>,

        /// VBE soft-limiter ceiling in dBFS (-12 ..= +6, default 0).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_vbe_limit)]
        pub vbe_limit_db: Option<f64>,

        /// VBE output trim in dB (-24 ..= +24, default 0).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_vbe_output)]
        pub vbe_output_db: Option<f64>,

        /// Enable the multi-scale Retinex micro-detail enhancer in the mastering tail
        /// (one sample of latency when engaged; off by default).
        #[arg(long)]
        pub retinex: bool,

        /// Retinex detail intensity (0.0 ..= 1.0, default 0.35; 0.0 is exact bypass).
        #[arg(long, value_parser = parse_unit_01)]
        pub retinex_intensity: Option<f64>,

        /// Retinex per-band bias (-1.0 = weight the lows ..= +1.0 = weight the 1-6 kHz presence, default 0.0).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_signed_unit)]
        pub retinex_bias: Option<f64>,

        /// Retinex per-band boost cap in dB (0.0 ..= 15.0, default 9.0).
        #[arg(long, value_parser = parse_retinex_max_boost)]
        pub retinex_max_boost_db: Option<f64>,

        /// Retinex detail range in dB (3.0 ..= 24.0, default 9.0).
        #[arg(long, value_parser = parse_retinex_range)]
        pub retinex_detail_range_db: Option<f64>,

        /// Retinex absolute silence gate in dBFS (-100.0 ..= -40.0, default -80.0).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_retinex_gate)]
        pub retinex_silence_gate_db: Option<f64>,

        /// libsoxr precision in bits, 15..=33, used whenever a bit depth is reduced.
        #[arg(long, default_value_t = 33.0, value_parser = parse_precision_bits)]
        pub precision: f64,

        /// Dither applied when the output depth is lower than the working depth.
        /// `none` means truncation-free straight rounding — no noise shaping at all.
        /// Values: none/off, rect/rectangular, tri/triangular, tri_hp/triangular_hp/hp,
        /// wannamaker/psychoacoustic, lipshitz, shibata, low_shibata, high_shibata,
        /// f_weighted, modified_e_weighted, improved_e_weighted; case-insensitive, and
        /// '-' and ' ' read as '_'.
        #[arg(long, default_value = "none", value_parser = parse_dither)]
        pub dither: Dither,

        /// Do not copy source tags into the output.
        #[arg(long)]
        pub no_metadata: bool,

        /// Overwrite existing outputs (still never the input file).
        #[arg(short = 'y', long)]
        pub force: bool,

        /// Resample to this rate *before* the downmix, with libsoxr.
        /// Off unless given: the default path is bit-exact passthrough.
        #[arg(short = 'r', long, value_parser = parse_rate)]
        pub rate: Option<u32>,

        /// Dither used by the resampler itself (its internal depth reduction).
        #[arg(long, default_value = "none", value_parser = parse_dither)]
        pub resample_dither: Dither,

        /// Quantize to this format at the resampler output (input side); same spellings as
        /// --depth, minus 24-bit, which libswresample does not have.
        #[arg(long, value_parser = parse_resample_depth)]
        pub resample_depth: Option<BitDepth>,

        /// Ask soxr for the Chebyshev-windowed filter (sharper, more ripple).
        #[arg(long)]
        pub cheby: bool,

        /// Headphone calibration impulse to convolve into every input channel first,
        /// the way mpv's `afir` does it (mono IR, fp64, applied before the downmix).
        #[arg(long)]
        pub ir: Option<PathBuf>,

        /// IR gain normalisation (afir `irnorm`): -1 = none (mpv's default), 0..=2 = Lp norm (2 = RMS/L2).
        #[arg(long, allow_negative_numbers = true, value_parser = parse_ir_norm)]
        pub ir_norm: Option<f64>,

        /// Wet gain of the convolution (0.0..=10.0, linear; default 1.0).
        #[arg(long, value_parser = parse_ir_mix)]
        pub ir_wet: Option<f64>,
        /// Dry (unprocessed) gain mixed with the convolved signal (0.0..=10.0,
        /// linear; default 0.0, fully wet).
        #[arg(long, value_parser = parse_ir_mix)]
        pub ir_dry: Option<f64>,

        /// Convolution length as a fraction of the IR: 0.5 convolves half of it. 0 or 1
        /// means the whole IR, which is also the default.
        ///
        /// This is `afir`'s own unit, and it is a fraction, not a duration.
        // `allow_negative_numbers` for the same reason `--ceiling` has it: without it clap
        // reads a leading minus as a flag and refuses the command line before the value
        // parser can say what is actually wrong with the number.
        #[arg(long, allow_negative_numbers = true, value_parser = parse_ir_length)]
        pub ir_length: Option<f64>,

        /// IR auto-gain type (legacy `afir` `gtype`: none, peak, dc, gn, ac, rms).
        #[arg(long, value_parser = parse_gtype)]
        pub ir_gtype: Option<Gtype>,

        /// Smallest FFT partition size for the convolver, 256..=65536 samples
        /// (default 512; `afir`'s `minp`).
        #[arg(long, value_parser = parse_part)]
        pub ir_minp: Option<u32>,
        /// Largest FFT partition size for the convolver, 256..=65536 samples
        /// (default 4096; `afir`'s `maxp`).
        #[arg(long, value_parser = parse_part)]
        pub ir_maxp: Option<u32>,

        /// Force the interleaved channel order, e.g. FL,FR,FC,LFE,BL,BR,SL,SR.
        /// Only needed for a container that mislabels its layout.
        #[arg(long, value_parser = parse_order)]
        pub order: Option<Order>,

        /// Which audio stream to take, 0-based.
        #[arg(long, default_value_t = 0)]
        pub stream: usize,

        /// Files to render at once, 1 .. number of logical CPUs.
        /// DSP stays single-threaded per file; the parallelism is between files.
        #[arg(short = 'j', long, value_parser = parse_threads)]
        pub threads: Option<usize>,

        /// Frames per processing block (the downmixer's stride).
        #[arg(long, default_value_t = 4096, value_parser = parse_block)]
        pub block: usize,

        /// Blocks allowed in flight between the decode, DSP and encode stages.
        /// This is the memory bound: queue * block * channels * 8 bytes per file.
        #[arg(long, default_value_t = 16, value_parser = parse_queue)]
        pub queue: usize,

        /// SHA-256 every finished output: the sample stream (container-independent, so two
        /// runs of different formats agree) and the file itself (`sha256sum` reproduces this
        /// one). Both appear in --json as `sha256` and `file_sha256`.
        #[arg(long)]
        pub sha256: bool,

        /// Print the planned chain and the exact ffmpeg command lines, then stop.
        /// The bridge verbs decode with their own front-end and never consult this
        /// flag, so combining them would write output under a no-write request.
        #[arg(long)]
        pub dry_run: bool,

        /// One JSON object per finished file, plus a summary.
        #[arg(long)]
        pub json: bool,

        /// No progress output, just errors and the final line.
        #[arg(short = 'q', long)]
        pub quiet: bool,

        /// Play the result to an output device instead of writing a file.
        #[arg(long)]
        pub monitor: bool,

        /// Device to monitor through: an id, or a case-insensitive substring of its
        /// name. Empty means the default device.
        #[arg(long, default_value = "")]
        pub device: String,

        /// Print what this ffmpeg build can actually do, then exit.
        #[arg(long)]
        pub caps: bool,

        /// List output devices, then exit.
        #[arg(long)]
        pub list_devices: bool,

        /// Directory holding the harletty/Omniphony decoder bridge plugins.
        ///
        /// The plugins are loaded at runtime and never linked; when none is present
        /// the ffmpeg decode path is used unchanged.
        #[arg(long, default_value = abras_bridge::DEFAULT_BRIDGE_DIR)]
        pub bridge_path: PathBuf,

        /// Print the installed decoder bridges and the codecs each declares, then exit.
        #[arg(long)]
        pub bridge_probe: bool,

        /// Decode the input(s) through an installed bridge plugin instead of
        /// rendering: writes `<name>.bridge.wav` (24-bit PCM) plus a
        /// `<name>.bridge.oamd.json` OAMD sidecar per file. Unsupported inputs are
        /// an error; the ordinary render path still goes through ffmpeg.
        #[arg(long)]
        pub bridge_decode: bool,

        /// Render the decoded OAMD objects onto a virtual studio speaker bed
        /// instead of writing the source channels: writes
        /// `<name>.bridge.<layout>.wav` (24-bit interleaved PCM, one channel per
        /// speaker in WFX slot order) plus an OAMD sidecar. A stream with no OAMD
        /// object channels is an error; the ordinary render path still goes
        /// through ffmpeg.
        #[arg(long)]
        pub bridge_render: bool,

        /// Speaker bed for `--bridge-render`: `7.1.4` (12 speakers) or the exact
        /// ITU-R BS.2051 `9.1.6` set (16 speakers; `FWL`/`FWR`/`TSL`/`TSR` sit
        /// on the 22-slot table's extension slots with no angular substitution).
        /// `9.1.6-wfx` selects the WFX set the upmixer produces (`FLC`/`FRC`/
        /// `TFC`/`TBC` in place of those four). Ignored by `--bridge-mode hoa7`,
        /// which has no bed.
        #[arg(
            long,
            default_value = "7.1.4",
            value_parser = parse_bridge_layout,
            requires = "bridge_render"
    )]
        pub bridge_layout: String,

        /// Object render mode for `--bridge-render`: `bed` (default) pans every
        /// OAMD object onto `--bridge-layout` and renders that speaker bed; `hoa7`
        /// SH-encodes each object direction into order-7 HOA and decodes it
        /// binaurally — no speaker bed, no panner, no 12/16-speaker quantization;
        /// `hoa7-bus` stops one step earlier and writes the order-7 bus itself as
        /// a 64-channel 32-bit float WAV, pre-HRTF, for a downstream pipeline to
        /// decode. All three refuse object size/spread rather than silently
        /// ignoring it. `hoa7` and `hoa7-bus` are anechoic, require `-f wav`,
        /// refuse any room and do not use the speaker renderer or `--bridge-layout`;
        /// `hoa7-bus` also refuses a head model (`--sofa`/`--head-mesh`), which it
        /// never applies.
        #[arg(long, value_name = "MODE", requires = "bridge_render")]
        pub bridge_mode: Option<BridgeMode>,

        /// Which arguments the user actually typed. Filled from
        /// `ArgMatches::value_source` in `main`; never set by clap itself.
        #[arg(skip)]
        pub explicit: Explicit,

        /// The document a `--profile-load` consumed, kept so `--profile-save` can
        /// carry provenance fields and machine knobs the CLI does not apply.
        #[arg(skip)]
        pub profile_source: Option<ProfileSource>,

        /// Paths the loaded profile ignored, for the `--json` `profile.ignored`
        /// list (the same pointers the human `note:` line names).
        #[arg(skip)]
        pub profile_ignored: Vec<String>,

        /// `engine.xtc.osd` from a loaded profile: the SVD σ_min floor the panel's
        /// optimal-spectral-division switch selects (`0.03` on, `0.0` off). There
        /// is no CLI flag; `xtc_config` reads it.
        #[arg(skip)]
        pub profile_xtc_osd: Option<bool>,
    }
}

use cli_def::Cli;

/// How `--bridge-render` turns OAMD objects into sound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum BridgeMode {
    /// Pan objects onto the virtual speaker bed (`--bridge-layout`), render it.
    Bed,
    /// SH-encode each object direction into order-7 HOA, decode binaurally.
    Hoa7,
    /// SH-encode each object direction into the order-7 bus and write it as a
    /// 64-channel 32-bit float WAV: no binaural decode, no HRTF, no coloring.
    Hoa7Bus,
}

/// The arguments the user typed, captured from `ArgMatches::value_source`.
///
/// `--mode`, `--room` and `--room-quality` carry clap defaults, so the parsed
/// `Cli` cannot tell "the default because nobody said anything" from "typed
/// deliberately". A loaded profile must refuse to silently override either
/// one, so explicitness travels alongside the values instead.
#[derive(Debug, Clone, Default)]
pub struct Explicit(std::collections::BTreeSet<String>);

impl Explicit {
    /// The ids clap reports as `ValueSource::CommandLine`. Defaulted and
    /// environment-derived values are deliberately excluded: only a typed flag
    /// is an opinion the profile has to argue with.
    fn from_matches(matches: &clap::ArgMatches) -> Self {
        let mut ids = std::collections::BTreeSet::new();
        for id in matches.ids() {
            let id = id.as_str();
            if matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine) {
                ids.insert(id.to_string());
            }
        }
        Self(ids)
    }

    /// The typed clap ids, for the shared loader's `ExplicitSources` map.
    fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    /// Whether the user typed the flag with this clap id.
    fn contains(&self, id: &str) -> bool {
        self.0.contains(id)
    }
}

/// A `abras-profile/2` document the CLI loaded, retained verbatim so a later
/// `--profile-save` can carry `scan`, `room.metadata`, `head.measurements`,
/// unknown keys and the machine knobs the loader deliberately does not apply.
#[derive(Debug, Clone)]
pub struct ProfileSource {
    pub doc: serde_json::Value,
}

fn parse_renderer_mode(s: &str) -> Result<RendererMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "plus" => Ok(RendererMode::Plus),
        other => Err(format!("unknown renderer mode '{other}' (expected: plus)")),
    }
}

fn parse_bridge_layout(s: &str) -> Result<String, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "7.1.4" | "714" => Ok("7.1.4".to_owned()),
        // `9.1.6` is the exact orender/BS.2051 set (FWL/FWR/TSL/TSR on the
        // extension slots). `9.1.6-wfx` is the WFX set the upmixer produces.
        "9.1.6" | "916" => Ok("9.1.6".to_owned()),
        "9.1.6-wfx" | "916-wfx" => Ok("9.1.6-wfx".to_owned()),
        other => Err(format!(
            "unknown bridge layout '{other}' (7.1.4, 9.1.6, 9.1.6-wfx)"
        )),
    }
}

/// The speaker bed a validated `--bridge-layout` value names.
fn bridge_layout(name: &str) -> &'static abras_pan::Layout {
    match name {
        "9.1.6" => &abras_pan::LAYOUT_916,
        "9.1.6-wfx" => &abras_pan::LAYOUT_916_WFX,
        _ => &abras_pan::LAYOUT_714,
    }
}

fn parse_plus_profile(s: &str) -> Result<PlusProfile, String> {
    match s.to_ascii_lowercase().as_str() {
        "pure" => Ok(PlusProfile::Pure),
        "studio" => Ok(PlusProfile::Studio),
        "cinema" => Ok(PlusProfile::Cinema),
        other => Err(format!(
            "unknown plus profile '{other}' (pure, studio, cinema)"
        )),
    }
}

fn parse_plus_width(s: &str) -> Result<f64, String> {
    parse_span(s, "Plus stage width", 0.50, 1.50)
}

/// The `--fec-uncertainty` vocabulary: whether the coupling prior's `σ_fec(f)`
/// enters the Regime-2 noise model. The prior class (`--fec-prior`) and this
/// policy are separate choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum FecUncertaintyArg {
    /// H1 default: `σ_fec(f)` widens the fit's per-bin noise model.
    Auto,
    /// Bake the prior without `σ_fec`: `Regime2Config.fec_uncertainty = false`.
    Off,
}

/// The `--target-policy` vocabulary: whether the bake consumes the caller's
/// target knots unchanged (`flat`, the pre-H13 path) or adds the ISO 226:2023
/// level-dependent equal-loudness compensation to them (`iso226`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum TargetPolicyArg {
    /// Fit the caller's knots exactly: no policy, bit-identical to today.
    Flat,
    /// Add the ISO 226:2023 level-dependent compensation on a flat
    /// diffuse-field basis.
    Iso226,
}

/// The `--regularize` vocabulary: the regularized-inversion knee policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum RegularizeArg {
    /// Adaptive knee read from the measured curve (H4a `RegularizeMode::Auto`).
    Auto,
    /// Fixed 3.0 dB floor knee (`RegularizeMode::On`).
    On,
    /// No regularization, exact inversion (`RegularizeMode::Off`).
    Off,
}

impl RegularizeArg {
    fn mode(self) -> RegularizeMode {
        match self {
            Self::Auto => RegularizeMode::Auto,
            Self::On => RegularizeMode::On,
            Self::Off => RegularizeMode::Off,
        }
    }
}

/// The `--fec-prior` vocabulary: the three transducer-coupling priors.
fn parse_fec_prior(s: &str) -> Result<FecPrior, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "open" => Ok(FecPrior::OpenBack),
        "closed" => Ok(FecPrior::ClosedBack),
        "iem" => Ok(FecPrior::Iem711(Iem711Params::default())),
        other => Err(format!(
            "unknown FEC prior '{other}' (expected: open, closed, iem)"
        )),
    }
}

/// The `--headphone-ensemble` vocabulary, shared with the HyprEQ port.
/// `upper-variance` uses the port's default alpha (1.0).
fn parse_headphone_ensemble(s: &str) -> Result<EnsembleMode, String> {
    EnsembleMode::parse(s, abras_core::hptf::ensemble::UPPER_VARIANCE_DEFAULT_ALPHA).ok_or_else(
        || {
            format!(
                "unknown headphone ensemble mode '{s}' (expected one of: {})",
                EnsembleMode::CHOICES.join(", ")
            )
        },
    )
}

/// A finite `--canal-gain-db` value; the core bake refuses non-finite gains.
fn parse_canal_gain_db(s: &str) -> Result<f64, String> {
    let gain = s
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid canal gain '{s}' (expected dB)"))?;
    if !gain.is_finite() {
        return Err(format!("canal gain must be finite, got '{s}'"));
    }
    Ok(gain)
}

/// The `--stand-to-ear` vocabulary: off, blocked, in-ear.
fn parse_stand_to_ear_mode(s: &str) -> Result<abras_core::stand_to_ear::CaptureMode, String> {
    abras_core::stand_to_ear::CaptureMode::parse(s)
        .ok_or_else(|| format!("unknown stand-to-ear mode '{s}' (expected: off, blocked, in-ear)"))
}

/// The `--stand-to-ear-source` vocabulary: ideal, free-field, measured.
fn parse_stand_to_ear_source(s: &str) -> Result<abras_core::stand_to_ear::SourceModel, String> {
    abras_core::stand_to_ear::SourceModel::parse(s).ok_or_else(|| {
        format!("unknown stand-to-ear source '{s}' (expected: ideal, free-field, measured)")
    })
}

/// The `--target-family` vocabulary: harman, diffuse, spatial.
fn parse_target_family(s: &str) -> Result<TargetFamily, String> {
    TargetFamily::parse(s)
        .ok_or_else(|| format!("unknown target family '{s}' (expected: harman, diffuse, spatial)"))
}

/// `--peq-bands` range: 1..=32, the same ceiling HyprEQ's `--peq-bands` uses.
fn parse_peq_bands(s: &str) -> Result<usize, String> {
    let bands: usize = s
        .trim()
        .parse()
        .map_err(|_| format!("invalid PEQ band count '{s}' (expected 1..=32)"))?;
    if !(1..=32).contains(&bands) {
        return Err(format!("--peq-bands must be in 1..=32, got {bands}"));
    }
    Ok(bands)
}

fn parse_plus_surround(s: &str) -> Result<f64, String> {
    parse_span(s, "Plus surround depth", 0.50, 1.50)
}

fn parse_plus_unit(s: &str) -> Result<f64, String> {
    parse_span(s, "Plus parameter (0.00..=1.00)", 0.0, 1.0)
}

fn parse_plus_bass_mono(s: &str) -> Result<f64, String> {
    parse_span(s, "Plus bass-mono frequency in Hz", 0.0, 250.0)
}

fn parse_plus_bass_trim(s: &str) -> Result<f64, String> {
    parse_span(s, "Plus LF balance trim in dB", -6.0, 3.0)
}

fn parse_plus_lfe_gain(s: &str) -> Result<f64, String> {
    parse_span(s, "Plus discrete LFE level in dB", -12.0, 12.0)
}

fn parse_physics_engine(s: &str) -> Result<PhysicsEngine, String> {
    match s.to_ascii_lowercase().as_str() {
        "brown-duda" | "brownduda" | "classic" => Ok(PhysicsEngine::BrownDuda),
        "hankel-magls" | "hankel" | "snowman" | "magls" => Ok(PhysicsEngine::HankelSnowmanMagLs),
        other => Err(format!(
            "unknown physics engine '{other}' (brown-duda, hankel-magls)"
        )),
    }
}

/// `--room` selection: the anechoic switch or one of the eleven Tier-A shoebox
/// presets. The two legacy presets keep the direct [`RoomPreset`] path (their
/// geometry is bit-identical to `RoomGeometry::from_preset`); the nine rooms
/// with no legacy counterpart ride the room-spec channel
/// ([`pipeline::preset_room_spec`]) and are built by
/// `RoomGeometry::from_shoebox_preset` at the pipeline's geometry construction
/// site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomChoice {
    Anechoic,
    Shoebox(ShoeboxPreset),
}

impl RoomChoice {
    /// The preset the renderer can build directly from [`RoomPreset`].
    fn legacy_preset(self) -> RoomPreset {
        match self {
            Self::Anechoic => RoomPreset::Anechoic,
            Self::Shoebox(preset) => preset.legacy_room_preset().unwrap_or(RoomPreset::Anechoic),
        }
    }

    /// The preset that has no [`RoomPreset`] representation and must therefore
    /// travel through the room-spec channel.
    fn room_spec_preset(self) -> Option<ShoeboxPreset> {
        match self {
            Self::Anechoic => None,
            Self::Shoebox(preset) => preset.legacy_room_preset().is_none().then_some(preset),
        }
    }
}

fn parse_room_preset(s: &str) -> Result<RoomChoice, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "anechoic" | "none" | "off" => Ok(RoomChoice::Anechoic),
        // Pre-shoebox CLI alias; the shoebox parser names this room `theater`.
        "cinema-hall" => Ok(RoomChoice::Shoebox(ShoeboxPreset::TheaterStage)),
        // `studio` now names the Tier-A Studio Live Room; before the preset
        // library shipped it was an undocumented alias for `control-room`.
        other => ShoeboxPreset::parse(other).map(RoomChoice::Shoebox),
    }
}

fn parse_plus_distance(s: &str) -> Result<f64, String> {
    parse_span(s, "virtual speaker distance in meters", 0.25, 10.0)
}

fn parse_head_radius(s: &str) -> Result<f64, String> {
    parse_span(s, "head radius in meters", 0.065, 0.115)
}

fn parse_torso_height(s: &str) -> Result<f64, String> {
    parse_span(s, "head-to-torso spacing in meters", 0.20, 0.38)
}

fn parse_pinna_shelf(s: &str) -> Result<f64, String> {
    parse_span(s, "pinna shelf in dB", -4.0, 4.0)
}

fn parse_ear_canal_mm(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("'{s}' is not an ear-canal length in mm"))?;
    // `0` is the documented disable in `PlusCfg` (the Webster model is skipped);
    // every other value must be inside the model's supported range.
    if !v.is_finite() || (v != 0.0 && !(15.0..=38.0).contains(&v)) {
        return Err(format!(
            "ear-canal length in mm must be 0 (disable) or 15..=38, got {v}"
        ));
    }
    Ok(v)
}

/// `--xtc-span-deg`: finite and inside the canceller's design range. The core
/// re-checks the same bounds; this parser exists so the refusal names the flag
/// before any render work starts.
fn parse_xtc_span_deg(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("--xtc-span-deg must be a number of degrees, got '{s}'"))?;
    if !v.is_finite() || !(1.0..=60.0).contains(&v) {
        return Err(format!("--xtc-span-deg must be in 1..=60 degrees, got {v}"));
    }
    Ok(v)
}

fn parse_xtc_dist_m(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("--xtc-dist-m must be a distance in metres, got '{s}'"))?;
    if !v.is_finite() || !(0.2..=4.0).contains(&v) {
        return Err(format!("--xtc-dist-m must be in 0.2..=4.0 m, got {v}"));
    }
    Ok(v)
}

fn parse_xtc_reg_beta(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("--xtc-reg-beta must be a number, got '{s}'"))?;
    if !v.is_finite() || !(0.0..=10.0).contains(&v) {
        return Err(format!("--xtc-reg-beta must be in 0..=10, got {v}"));
    }
    Ok(v)
}

/// `--xtc-bass-hz`: finite and non-negative. The upper bound depends on the
/// probed sample rate, so that half stays in the XTC config's own validation.
fn parse_xtc_bass_hz(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("--xtc-bass-hz must be a frequency in Hz, got '{s}'"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!(
            "--xtc-bass-hz must be finite and >= 0 (0 disables the crossover), got {v}"
        ));
    }
    Ok(v)
}

/// A finite command-line target trim. There is no documented range for the
/// three trims (the recipes themselves define the curve), but NaN and infinity
/// must be refused here or they reach the bake's knot validation as an
/// unattributed `Regime-2 base target` error.
fn parse_target_trim(s: &str, flag: &str, unit: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("{flag} must be a number in {unit}, got '{s}'"))?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite, got {v}"));
    }
    Ok(v)
}

fn parse_target_bass(s: &str) -> Result<f64, String> {
    parse_target_trim(s, "--target-bass", "dB")
}

fn parse_target_mid(s: &str) -> Result<f64, String> {
    parse_target_trim(s, "--target-mid", "dB")
}

fn parse_target_tilt(s: &str) -> Result<f64, String> {
    parse_target_trim(s, "--target-tilt", "dB/octave")
}

fn parse_room_temp_c(s: &str) -> Result<f64, String> {
    parse_span(s, "room temperature in Celsius", -20.0, 50.0)
}

fn parse_room_rh(s: &str) -> Result<f64, String> {
    parse_span(s, "room relative humidity in percent", 0.0, 100.0)
}

fn parse_co2_ppm(s: &str) -> Result<f64, String> {
    parse_span(s, "CO2 concentration in ppm", 0.0, 10_000.0)
}

fn parse_room_pressure_kpa(s: &str) -> Result<f64, String> {
    parse_span(s, "barometric pressure in kPa", 50.0, 120.0)
}

fn parse_limiter_style(s: &str) -> Result<LimiterStyle, String> {
    match s.to_ascii_lowercase().as_str() {
        "transparent" | "trans" | "classic" => Ok(LimiterStyle::Transparent),
        "punchy" | "punch" | "adaa" => Ok(LimiterStyle::Punchy),
        other => Err(format!(
            "unknown limiter style '{other}' (transparent, punchy)"
        )),
    }
}

fn parse_clip_drive_db(s: &str) -> Result<f64, String> {
    parse_span(s, "ADAA2 clip drive in dB", 0.0, MAX_CLIP_DRIVE_DB)
}

fn parse_unit_01(s: &str) -> Result<f64, String> {
    parse_span(s, "parameter (0.0..=1.0)", 0.0, 1.0)
}

fn parse_signed_unit(s: &str) -> Result<f64, String> {
    parse_span(s, "signed parameter (-1.0..=1.0)", -1.0, 1.0)
}

fn parse_upmix_level(s: &str) -> Result<f64, String> {
    parse_span(s, "level/weight (0.0..=1.5)", 0.0, 1.5)
}

fn parse_lfe_hz(s: &str) -> Result<f64, String> {
    parse_span(s, "LFE crossover in Hz", 60.0, 160.0)
}

fn parse_upmix_mode(s: &str) -> Result<UpmixMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "legacy" => Ok(UpmixMode::Legacy),
        "exact-itu" | "exact_itu" | "exact" => Ok(UpmixMode::ExactItu),
        "immersive-3d" | "immersive_3d" | "immersive3d" => Ok(UpmixMode::Immersive3d),
        other => Err(format!(
            "unknown upmix mode '{other}' (legacy, exact-itu, immersive-3d)"
        )),
    }
}

fn parse_upmix_layout(s: &str) -> Result<UpmixLayout, String> {
    match s {
        "7.1.4" => Ok(UpmixLayout::Surround714),
        "9.1.6" => Ok(UpmixLayout::Surround916),
        "hoa7" => Ok(UpmixLayout::Hoa7),
        other => Err(format!(
            "unknown upmix layout '{other}' (7.1.4, 9.1.6, hoa7)"
        )),
    }
}

fn parse_ambisonic_routing(s: &str) -> Result<AmbisonicRouting, String> {
    AmbisonicRouting::parse(s)
        .ok_or_else(|| format!("unknown ambisonic routing '{s}' (auto, hoa7, bed-auto)"))
}

fn parse_top_hpf_hz(s: &str) -> Result<f64, String> {
    parse_span(s, "ceiling high-pass in Hz", 180.0, 220.0)
}

fn parse_top_lpf_hz(s: &str) -> Result<f64, String> {
    parse_span(s, "ceiling low-pass in Hz", 1_000.0, 20_000.0)
}

fn parse_upmix_tilt(s: &str) -> Result<f64, String> {
    parse_span(s, "ceiling tilt in dB/oct", -6.0, 6.0)
}

fn parse_vbass_cutoff(s: &str) -> Result<f64, String> {
    parse_span(s, "virtual bass cutoff in Hz", 40.0, 180.0)
}

fn parse_vbass_gain(s: &str) -> Result<f64, String> {
    parse_span(s, "virtual bass gain in dB", -12.0, 12.0)
}

fn parse_vbass_decay(s: &str) -> Result<f64, String> {
    parse_span(s, "virtual bass harmonic decay", 0.2, 1.5)
}

fn parse_detail_tilt(s: &str) -> Result<f64, String> {
    parse_span(s, "micro-detail presence tilt in dB", -3.0, 6.0)
}

fn parse_unmask_max_db(s: &str) -> Result<f64, String> {
    parse_span(s, "unmask max gain in dB", 0.5, 12.0)
}

fn parse_depth(s: &str) -> Result<BitDepth, String> {
    match s.to_ascii_lowercase().as_str() {
        "16" | "s16" | "int16" => Ok(BitDepth::S16),
        "24" | "s24" | "int24" => Ok(BitDepth::S24),
        "32" | "s32" | "int32" => Ok(BitDepth::S32),
        "32f" | "f32" | "float" => Ok(BitDepth::F32),
        "64f" | "f64" | "double" => Ok(BitDepth::F64),
        other => Err(format!(
            "unknown bit depth '{other}' (16/s16, 24/s24, 32/s32, 32f/f32/float, 64f/f64)"
        )),
    }
}

/// Input-side depths are narrower: libswresample has no `s24` sample format, so
/// 24-bit only exists at the encoder. Saying so here beats failing inside ffmpeg.
fn parse_resample_depth(s: &str) -> Result<BitDepth, String> {
    let d = parse_depth(s)?;
    if d == BitDepth::S24 {
        return Err(
            "24-bit is not a libswresample format; use --depth 24 for the FLAC output instead"
                .into(),
        );
    }
    Ok(d)
}

fn parse_room_quality(s: &str) -> Result<RoomQuality, String> {
    RoomQuality::parse(s)
}

fn parse_transducer_profile(s: &str) -> Result<TransducerProfile, String> {
    TransducerProfile::parse(s).ok_or_else(|| {
        format!(
            "unknown transducer profile '{s}' (none, headphone-dynamic, headphone-planar, studio-monitor)"
        )
    })
}

fn parse_dither(s: &str) -> Result<Dither, String> {
    let k = s.to_ascii_lowercase().replace(['-', ' '], "_");
    Ok(match k.as_str() {
        "none" | "off" => Dither::None,
        "rect" | "rectangular" => Dither::Rectangular,
        "tri" | "triangular" => Dither::Triangular,
        "tri_hp" | "triangular_hp" | "hp" => Dither::TriangularHp,
        "wannamaker" | "psychoacoustic" => Dither::Wannamaker,
        "lipshitz" => Dither::Lipshitz,
        "shibata" => Dither::Shibata,
        "low_shibata" | "lowshibata" => Dither::LowShibata,
        "high_shibata" | "highshibata" => Dither::HighShibata,
        "f_weighted" | "fweighted" => Dither::FWeighted,
        "modified_e_weighted" => Dither::ModifiedEWeighted,
        "improved_e_weighted" => Dither::ImprovedEWeighted,
        other => {
            return Err(format!(
                "unknown dither '{other}' (none, rectangular, triangular, triangular_hp, \
                 wannamaker, lipshitz, shibata, low_shibata, high_shibata, f_weighted, \
                 modified_e_weighted, improved_e_weighted)"
            ));
        }
    })
}

fn parse_gtype(s: &str) -> Result<Gtype, String> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "none" | "off" => Gtype::None,
        "peak" => Gtype::Peak,
        "dc" => Gtype::Dc,
        "gn" => Gtype::Gn,
        "ac" => Gtype::Ac,
        "rms" => Gtype::Rms,
        other => {
            return Err(format!(
                "unknown IR gtype '{other}' (none, peak, dc, gn, ac, rms)"
            ));
        }
    })
}

/// One `--order` value. A newtype, because clap reads `Option<Vec<T>>` as "repeatable
/// option, one `T` per value" and then panics when the parser hands back a whole `Vec`.
///
/// The channel type is the 22-position speaker set: the eighteen WFX positions
/// (`--order` can name above-horizon channels such as `TFL TFR TBL TBR`) plus
/// the four BS.2051 positions orender's 9.1.6 yaml uses (`FWL FWR TSL TSR`).
/// A bed-only order is written to the legacy `RenderCfg::order` exactly as
/// before; one containing a channel the 12-slot table cannot express uses the
/// versioned `OrderV2` path instead.
///
/// These names are exact channel identities, not substitutions: `FWL`/`FWR`
/// are slots 18/19 and `TSL`/`TSR` are slots 20/21. An order containing any of
/// them is rendered with the exact BS.2051 geometry (`FL/FR` +/-45 deg,
/// `FWL/FWR` +/-63.43494882292201, `SL/SR` +/-90, `BL/BR` +/-135, top corners
/// at 35.264389682754654 deg, `TSL/TSR` +/-90 at 45). `C` is an identity
/// alias for `FC`, and ffmpeg's `WL`/`WR` are `FWL`/`FWR`. Unknown names are
/// still refused.
#[derive(Clone, Debug, PartialEq)]
pub struct Order(pub Vec<Speaker>);

fn parse_order(s: &str) -> Result<Order, String> {
    let mut out = Vec::new();
    for part in s.split([',', ' ', '+']) {
        if part.trim().is_empty() {
            continue;
        }
        out.push(Speaker::parse(part.trim()).ok_or_else(|| {
            format!(
                "unknown channel '{part}' (known: {})",
                Speaker::ALL
                    .iter()
                    .map(|s| s.name())
                    .collect::<Vec<_>>()
                    .join(" ")
            )
        })?);
    }
    if out.is_empty() {
        return Err("--order needs at least one channel".into());
    }
    Ok(Order(out))
}

/// A bounded integer argument with a message that says which bound was missed.
/// (Clap's own ranged parser downcasts by type, and a `u32` field fed an `i64`
/// range panics at parse time rather than complaining.)
macro_rules! int_arg {
    ($name:ident, $ty:ty, $lo:expr, $hi:expr, $what:literal) => {
        fn $name(s: &str) -> Result<$ty, String> {
            let v: i64 = s
                .trim()
                .replace('_', "")
                .parse()
                .map_err(|_| format!("'{s}' is not a number ({})", $what))?;
            if !($lo..=$hi).contains(&v) {
                return Err(format!("{} must be {}..={}, got {v}", $what, $lo, $hi));
            }
            Ok(v as $ty)
        }
    };
}

int_arg!(parse_level, u32, 0, 12, "FLAC compression level");
int_arg!(parse_rate, u32, 8_000, 384_000, "sample rate (--rate)");
int_arg!(parse_part, u32, 256, 65_536, "convolver FFT partition size");
int_arg!(parse_block, usize, 64, 1_048_576, "block size (--block)");
int_arg!(parse_queue, usize, 1, 1_024, "queue depth (--queue)");

/// A dB or millisecond value on a stated range, with the range in the message.
fn parse_span(s: &str, what: &str, lo: f64, hi: f64) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a {what}"))?;
    if !v.is_finite() || !(lo..=hi).contains(&v) {
        return Err(format!("{what} must be {lo}..={hi}, got {v}"));
    }
    Ok(v)
}

fn parse_vbe_freq(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE crossover in Hz", 20.0, 300.0)
}

fn parse_vbe_drive(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE drive in dB", -24.0, 24.0)
}

fn parse_vbe_decay(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE harmonic decay in dB/octave", 3.0, 6.0)
}

fn parse_vbe_harmonics(s: &str) -> Result<u8, String> {
    let v: u8 = s
        .parse()
        .map_err(|_| format!("'{s}' is not a VBE harmonic count"))?;
    if !(4..=8).contains(&v) {
        return Err(format!("VBE harmonic count must be 4..=8, got {v}"));
    }
    Ok(v)
}

fn parse_vbe_band_lo(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE band lower corner in octaves", 0.5, 2.0)
}

fn parse_vbe_band_hi(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE band upper corner in octaves", 1.5, 4.0)
}

fn parse_vbe_env(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE envelope time in ms", 5.0, 500.0)
}

fn parse_vbe_comp_threshold(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE compressor threshold in dBFS", -60.0, 12.0)
}

fn parse_vbe_comp_ratio(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE compressor ratio", 1.0, 20.0)
}

fn parse_vbe_comp_knee(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE compressor knee in dB", 0.0, 24.0)
}

fn parse_vbe_comp_attack(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE compressor attack in ms", 0.1, 100.0)
}

fn parse_vbe_comp_release(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE compressor release in ms", 1.0, 1000.0)
}

fn parse_vbe_limit(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE soft-limiter ceiling in dBFS", -12.0, 6.0)
}

fn parse_vbe_output(s: &str) -> Result<f64, String> {
    parse_span(s, "VBE output trim in dB", -24.0, 24.0)
}

fn parse_retinex_max_boost(s: &str) -> Result<f64, String> {
    parse_span(s, "Retinex per-band boost cap in dB", 0.0, 15.0)
}

fn parse_retinex_range(s: &str) -> Result<f64, String> {
    parse_span(s, "Retinex detail range in dB", 3.0, 24.0)
}

fn parse_retinex_gate(s: &str) -> Result<f64, String> {
    parse_span(s, "Retinex silence gate in dBFS", -100.0, -40.0)
}

fn parse_cuda_precision(s: &str) -> Result<CudaTensorPrecision, String> {
    CudaTensorPrecision::parse(s).ok_or_else(|| {
        format!("unknown --cuda-precision '{s}' (expected: auto, nvfp4, fp8, int8, or fp16)")
    })
}

fn parse_attack_ms(s: &str) -> Result<f64, String> {
    parse_span(s, "attack time in ms", MIN_ATTACK_MS, MAX_ATTACK_MS)
}

fn parse_release_ms(s: &str) -> Result<f64, String> {
    parse_span(s, "release time in ms", MIN_RELEASE_MS, MAX_RELEASE_MS)
}

/// Linking as a percentage, because that is what a limiter panel shows: `0.5` is half a
/// percent, not half.
fn parse_link_pct(s: &str) -> Result<f64, String> {
    parse_span(s, "channel linking in percent (0..=100)", 0.0, 100.0)
}

/// Same range as the ceiling, which it is usually set against, but its own message.
fn parse_gain_db(s: &str) -> Result<f64, String> {
    parse_span(s, "gain in dB", MIN_CEILING_DB, MAX_CEILING_DB)
}

fn parse_precision_bits(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("'{s}' is not a number of bits"))?;
    if !(15.0..=33.0).contains(&v) {
        return Err(format!("soxr precision must be 15..=33 bits, got {v}"));
    }
    Ok(v)
}

fn parse_ir_norm(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if !v.is_finite() || !(-1.0..=2.0).contains(&v) {
        return Err(format!(
            "--ir-norm must be in -1..=2 (-1 = none, 2 = L2/RMS), got {v}"
        ));
    }
    Ok(v)
}

fn parse_ir_mix(s: &str) -> Result<f64, String> {
    parse_span(s, "IR wet/dry gain", 0.0, 10.0)
}

/// `afir`'s `length` is a fraction of the IR, not a number of seconds.
///
/// Measured on FFmpeg 9.0.2, where the option is declared `set IR length (from 0 to 1)
/// (default 1)`: `length=0.5` runs, and `length=1.5` stops the whole filter graph with
/// "Value 1.500000 for parameter 'length' out of range [0 - 1]" and exit 222. Left alone,
/// that failure arrives per file, after the queue has started, phrased as a filter-graph
/// error that does not name the flag that caused it.
fn parse_ir_length(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a number"))?;
    if !(0.0..=1.0).contains(&v) {
        return Err(format!(
            "--ir-length is a fraction of the IR (1 or 0 = the whole IR, 0.5 = half of it), \
             not a duration in seconds; got {v}"
        ));
    }
    Ok(v)
}

fn parse_ratio(s: &str) -> Result<Ratio, String> {
    s.parse()
}

fn parse_ceiling_db(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("'{s}' is not a dBTP ceiling"))?;
    if !v.is_finite() || v < MIN_CEILING_DB || v > MAX_CEILING_DB {
        return Err(format!(
            "ceiling must be between {MIN_CEILING_DB} and {MAX_CEILING_DB} dBTP, got {v}"
        ));
    }
    Ok(v)
}

fn parse_lookahead_ms(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("'{s}' is not a lookahead in ms"))?;
    if !v.is_finite() || v < MIN_LOOKAHEAD_MS || v > MAX_LOOKAHEAD_MS {
        return Err(format!(
            "lookahead must be between {MIN_LOOKAHEAD_MS} and {MAX_LOOKAHEAD_MS} ms, got {v}"
        ));
    }
    Ok(v)
}

/// Threads are capped at the logical CPU count, the same ceiling the GUI slider
/// uses. More workers than cores only adds contention, and each worker already
/// runs three threads plus two ffmpeg children.
fn parse_threads(s: &str) -> Result<usize, String> {
    let n: usize = s
        .parse()
        .map_err(|_| format!("'{s}' is not a number of threads"))?;
    if n == 0 {
        return Err("at least one thread is required".into());
    }
    let max = util::max_threads();
    Ok(if n > max {
        eprintln!("note: --threads {n} exceeds the {max} logical CPUs; using {max}");
        max
    } else {
        n
    })
}

impl Cli {
    /// An input mode and a bridge verb each decide how the samples are decoded;
    /// accepting both would silently drop one of the two requests. `main` calls
    /// this before the bridge dispatch (ahead of staging and plugin probes), and
    /// [`Cli::render_cfg`] repeats it so a directly-built configuration cannot
    /// accept the pair either.
    ///
    /// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_BRIDGE_INPUT_MODE` restores
    /// the old silent acceptance so the refusal test can be shown red.
    fn validate_bridge_input(&self) -> Result<(), String> {
        if self.input_ambisonic
            && (self.bridge_render || self.bridge_decode)
            && !sabotage_bridge_input_mode()
        {
            return Err(
                "--input-ambisonic is a render input mode and cannot be combined with \
                 --bridge-render or --bridge-decode"
                    .into(),
            );
        }
        Ok(())
    }

    /// The XTC knobs are not a mode by themselves: without `--xtc`/`--xtc-stereo`
    /// the canceller never runs, and the standalone verbs (`--profile-save`,
    /// `--hesuvi-out`, `--caps`, …) return before the render path's guard would
    /// see them, so they used to be parsed, validated and silently dropped.
    /// `main` calls this before any dispatch, and [`Cli::render_cfg`] repeats it
    /// so a directly-built configuration (and the profile save path) cannot
    /// accept the pair either.
    ///
    /// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_XTC_KNOB_ORPHAN_FLAGS`
    /// restores the old silent acceptance so the refusal test can be shown red.
    fn validate_xtc_knob_mode(&self) -> Result<(), String> {
        if !self.xtc
            && !self.xtc_stereo
            && (self.xtc_span_deg.is_some()
                || self.xtc_dist_m.is_some()
                || self.xtc_reg_beta.is_some()
                || self.xtc_bass_hz.is_some())
            && !sabotage_xtc_knob_orphan_flags()
        {
            return Err(
                "--xtc-span-deg/--xtc-dist-m/--xtc-reg-beta/--xtc-bass-hz configure the XTC \
                 stage and need --xtc or --xtc-stereo"
                    .into(),
            );
        }
        Ok(())
    }

    /// Translate the command line into the render configuration.
    pub fn render_cfg(&self) -> Result<RenderCfg, String> {
        self.validate_bridge_input()?;
        // The XTC knobs are not a mode: with the canceller off nothing reads
        // them, so a configuration that would accept them is refused here as
        // well as in `main` (the standalone save path calls this directly).
        self.validate_xtc_knob_mode()?;
        // The routing is a property of the bus input, not a global render
        // switch: silently accepting it on a speaker-bed render would claim a
        // decision the pipeline never reads.
        // SABOTAGE (env-gated, test-only): accept the orphan flag so the
        // routing-requires-the-bus test can be shown red.
        if self.ambisonic_routing.is_some()
            && !self.input_ambisonic
            && !sabotage_ambisonic_routing_flag()
        {
            return Err(
                "--ambisonic-routing selects how the pre-HRTF order-7 bus is rendered and \
                 requires --input-ambisonic; drop it or pass --input-ambisonic"
                    .into(),
            );
        }
        // The VBE knobs are not a mode by themselves: without --vbe the mastering
        // tail never builds the stage, so accepting them would claim a decision
        // nothing reads. `--vbe` alone enables it with the documented defaults.
        // SABOTAGE (env-gated, test-only): accept the orphan flags so the refusal
        // test can be shown red.
        let vbe_knobs_given = self.vbe_freq.is_some()
            || self.vbe_amount.is_some()
            || self.vbe_original_bass.is_some()
            || self.vbe_drive_db.is_some()
            || self.vbe_decay.is_some()
            || self.vbe_harmonics.is_some()
            || self.vbe_band_lo_oct.is_some()
            || self.vbe_band_hi_oct.is_some()
            || self.vbe_env_ms.is_some()
            || self.vbe_comp_threshold_db.is_some()
            || self.vbe_comp_ratio.is_some()
            || self.vbe_comp_knee_db.is_some()
            || self.vbe_comp_attack_ms.is_some()
            || self.vbe_comp_release_ms.is_some()
            || self.vbe_limit_db.is_some()
            || self.vbe_output_db.is_some();
        if vbe_knobs_given && !self.vbe && !sabotage_vbe_orphan_flags() {
            return Err(
                "--vbe-* knobs configure the Virtual Bass Enhancement stage and require \
                 --vbe; drop them or pass --vbe"
                    .into(),
            );
        }
        // The Retinex knobs are not a mode by themselves either: without
        // --retinex the mastering tail never builds the stage. SABOTAGE
        // (env-gated, test-only): accept the orphan flags so the refusal test can
        // be shown red.
        let retinex_knobs_given = self.retinex_intensity.is_some()
            || self.retinex_bias.is_some()
            || self.retinex_max_boost_db.is_some()
            || self.retinex_detail_range_db.is_some()
            || self.retinex_silence_gate_db.is_some();
        if retinex_knobs_given && !self.retinex && !sabotage_retinex_orphan_flags() {
            return Err(
                "--retinex-* knobs configure the multi-scale Retinex enhancer and require \
                 --retinex; drop them or pass --retinex"
                    .into(),
            );
        }
        // Two head models are two opinions about the same ears. The help text has
        // always said `--sofa` and `--head-mesh` are mutually exclusive, and the
        // daemon refuses the pair (`TwoHeadModels`), but the CLI enforced neither:
        // the measured set silently won and the mesh was ignored. Refuse, naming
        // both paths, so a command line can never claim two heads.
        if let (Some(sofa), Some(mesh)) = (&self.sofa, &self.head_mesh)
            && !sabotage_two_head_models()
        {
            return Err(format!(
                "--sofa ({}) and --head-mesh ({}) are mutually exclusive head models; \
                 drop one",
                sofa.display(),
                mesh.display()
            ));
        }
        // The profile may supply `--sofa` after clap parsed the command line, so
        // these dependencies are checked here rather than with clap `requires`
        // (which cannot see `--profile-load` values). The daemon states the same
        // rule as `SofaFlagsRequireSofa`. SABOTAGE (env-gated, test-only):
        // `ABRAS_SABOTAGE_SOFA_FLAGS_NOT_REQUIRED` skips the guard so the
        // dependency test can be shown red.
        if self.sofa.is_none()
            && (self.sofa_itd_radius_mm.is_some()
                || self.sofa_source_radius_mm.is_some()
                || self.masked_magls)
            && !sabotage_sofa_flags_not_required()
        {
            return Err(
                "--sofa-itd-radius-mm, --sofa-source-radius-mm and --masked-magls require --sofa"
                    .into(),
            );
        }
        // `--target-base` is an action input: the hptf bake's preset baseline
        // or the downstream bridge's target curve. A render has no consumer
        // for it, and accepting it would claim a target the pipeline never
        // reads.
        if self.target_base.is_some() && !self.hptf_bake {
            return Err(
                "--target-base supplies a target curve to --hptf-bake or --downstream-eq; \
                 a render does not consume it"
                    .into(),
            );
        }
        // Mirror the daemon's `RoomQualityNeedsRoom` refusal. A raised quality
        // tier is a room-synthesis parameter: without a room there is nothing
        // for it to change, and accepting it would let `--room-quality
        // production` look applied while the render stays anechoic. The daemon
        // already refuses this; the CLI must not be the looser of the two.
        if self.room_quality != RoomQuality::Preview
            && self.room == RoomChoice::Anechoic
            && self.room_json.is_none()
            && !sabotage_room_quality_guard()
        {
            return Err(format!(
                "--room-quality {} has no effect without a room; select --room <preset> or \
                 --room-json <file>, or drop --room-quality",
                self.room_quality.as_str()
            ));
        }
        // One number meaning two things cannot also be argued with. `--setpoint -4` says
        // "trim by 4 and cap at 4"; if either half is also spelled out, the command line
        // has two opinions about the same file, so it fails rather than picking one.
        if let Some(sp) = self.setpoint
            && (self.ceiling.is_some() || self.gain != 0.0)
        {
            return Err(format!(
                "--setpoint {sp:+.2} already sets both the gain and the ceiling; \
                 drop it, or drop --gain/--ceiling and set the two halves separately"
            ));
        }
        if self.no_limit && (self.limit || self.setpoint.is_some() || self.ceiling.is_some()) {
            return Err(
                "--no-limit cannot be combined with --limit, --ceiling, or --setpoint, which ask for a limiter".into(),
            );
        }
        // The limiter's shaping knobs all have defaults, so without this check
        // `--no-limit --attack 50` parses, passes validation, and then shapes a
        // limiter that is switched off: accepted but silently ignored, which is
        // exactly what the XTC-knob check in `main` refuses. Compare each knob
        // against its default to tell "typed" from "left alone".
        // SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_NO_LIMIT_DEAD_KNOBS`
        // accepts the pair again so the refusal test can be shown red.
        if self.no_limit && !sabotage_no_limit_dead_knobs() {
            let mut inert: Vec<&str> = Vec::new();
            if self.lookahead != DEFAULT_LOOKAHEAD_MS {
                inert.push("--lookahead");
            }
            if self.attack != DEFAULT_ATTACK_MS {
                inert.push("--attack");
            }
            if self.release != DEFAULT_RELEASE_MS {
                inert.push("--release");
            }
            if self.link_transient != DEFAULT_LINK_TRANSIENT * 100.0 {
                inert.push("--link-transient");
            }
            if self.link_release != DEFAULT_LINK_RELEASE * 100.0 {
                inert.push("--link-release");
            }
            if self.limit_ratio.is_some() {
                inert.push("--limit-ratio");
            }
            if self.limit_style != LimiterStyle::default() {
                inert.push("--limit-style");
            }
            if self.limit_clip_db != 0.0 {
                inert.push("--limit-clip-db");
            }
            if !inert.is_empty() {
                return Err(format!(
                    "--no-limit turns the limiter off, so {} would be ignored; drop {} or \
                     drop --no-limit",
                    inert.join(", "),
                    if inert.len() == 1 { "it" } else { "them" }
                ));
            }
        }
        let format = match self.format.as_str() {
            "wav" => OutFormat::Wav,
            _ => OutFormat::Flac { level: self.level },
        };
        // Start from the mpv-equivalent defaults and overwrite only what was
        // given. `irnorm=-1` in particular must survive: afir's own default is
        // peak normalisation, which would silently change the IR's level and so
        // the whole calibration.
        let ir = IrCfg {
            enable: self.ir.is_some(),
            file: self.ir.clone(),
            irnorm: self.ir_norm.or_else(|| IrCfg::default().irnorm),
            gtype: self.ir_gtype,
            wet: self.ir_wet.or_else(|| IrCfg::default().wet),
            dry: self.ir_dry,
            // 0 is the documented way to ask for the whole IR. afir's default is already
            // the whole IR, so the honest implementation of that promise is to leave the
            // option out: passing length=0 would set the fraction to zero and convolve
            // nothing, which is the opposite of what the flag says.
            length: self.ir_length.filter(|v| *v > 0.0),
            link: None,
            // The partition pair is core's default (512 head / 4096 tail): a
            // literal here could drift from `IrCfg::default()` and silently
            // change the graph the encoder runs.
            minp: self.ir_minp.unwrap_or(IrCfg::default().minp),
            maxp: self.ir_maxp.unwrap_or(IrCfg::default().maxp),
        };
        let mut plus = PlusCfg::from_profile(self.plus_profile);
        if let Some(w) = self.plus_width {
            plus.width = w;
        }
        if let Some(f) = self.plus_focus {
            plus.center_focus = f;
        }
        if let Some(s) = self.plus_surround {
            plus.surround_depth = s;
        }
        if let Some(e) = self.plus_externalize {
            plus.externalize = e;
        }
        if let Some(b) = self.plus_bass_mono {
            plus.bass_mono_hz = b;
        }
        if let Some(t) = self.plus_bass_trim {
            plus.bass_trim_db = t;
        }
        if let Some(d) = self.plus_decomb {
            plus.phantom_decomb = d;
        }
        if let Some(g) = self.plus_lfe_gain {
            plus.lfe_gain_db = g;
        }
        if self.plus_lfe_lf_trim {
            plus.lfe_lf_trim = true;
        }
        if self.no_lfe_lpf {
            plus.lfe_lpf = false;
        }
        plus.physics_engine = self.plus_physics;
        plus.distance_m = self.plus_distance;
        plus.head_radius_m = self.plus_head_radius;
        plus.torso_height_m = self.plus_torso_height;
        plus.pinna_shelf_db = self.plus_pinna_shelf;
        plus.ear_canal_mm = self.ear_canal_mm;
        plus.nupola = self.plus_nupola;
        plus.use_slepian_tail = self.plus_slepian;
        plus.use_fdn_velvet = self.plus_fdn;
        plus.use_warped_decorr = self.plus_warped_decorr;
        plus.exact_ntt = self.exact_ntt;
        plus.room_preset = self.room.legacy_preset();
        plus.room_quality = self.room_quality;
        plus.use_cuda = self.cuda;
        plus.cuda_tensor_precision = self.cuda_precision;
        plus.atmosphere = AtmosphereCfg {
            temp_c: self.room_temp_c,
            rh_pct: self.room_rh,
            co2_ppm: self.co2_ppm,
            pressure_kpa: self.room_pressure_kpa,
        };
        plus.sofa = self.sofa.clone();
        plus.sofa_itd_radius_m = self.sofa_itd_radius_mm.map(|mm| mm / 1000.0);
        plus.sofa_source_radius_m = self.sofa_source_radius_mm.map(|mm| mm / 1000.0);
        plus.masked_magls = self.masked_magls;
        plus.sync_profile();
        let mut cfg = RenderCfg {
            renderer: self.mode,
            plus,
            // `--room-json` keeps precedence: an explicit JSON file wins over
            // the preset. Otherwise a preset with no `RoomPreset` counterpart is
            // carried as a room spec and rebuilt as room geometry by the
            // pipeline.
            room_json: match (&self.room_json, self.room.room_spec_preset()) {
                (Some(path), _) => Some(path.clone()),
                (None, Some(preset)) => Some(pipeline::preset_room_spec(preset)),
                (None, None) => None,
            },
            head_mesh: self.head_mesh.clone(),
            input_ambisonic: self.input_ambisonic,
            // SABOTAGE (env-gated, test-only): drop the parsed routing and fall
            // back to `auto`, so the CLI mapping test reds.
            ambisonic_routing: if sabotage_ambisonic_routing_flag() {
                AmbisonicRouting::Auto
            } else {
                self.ambisonic_routing.unwrap_or_default()
            },
            resample: abras_core::stages::ResampleCfg {
                enable: self.rate.is_some(),
                rate: self.rate.unwrap_or(48000),
                depth: self.resample_depth,
                precision: self.precision,
                dither: self.resample_dither,
                cheby: self.cheby,
            },
            ir,
            out: abras_core::stages::OutCfg {
                format,
                depth: self.depth,
                // Rate changes belong before the downmix: the filter coefficients
                // are a property of the hardware being modelled, so resampling the
                // stereo result afterwards would be a different (wrong) curve.
                resample: None,
                precision: self.precision,
                dither: self.dither,
                copy_metadata: !self.no_metadata,
                overwrite: self.force,
                filter_threads: None,
            },
            upmix: UpmixCfg {
                enable: self.upmix,
                center_extract: self.upmix_center,
                surround_level: self.upmix_surround,
                rear_level: self.upmix_rear,
                lfe_extract: !self.upmix_no_lfe,
                lfe_cutoff_hz: self.upmix_lfe_hz,
                decorrelate: self.upmix_decorr,
                mode: self.upmix_mode,
                layout: self.upmix_layout,
                top_hpf_hz: self.upmix_top_hpf,
                top_lpf_hz: self.upmix_top_lpf,
                tilt_db_per_oct: self.upmix_tilt,
                wide_pan: self.upmix_wide_pan,
                stn_assist: !self.upmix_no_stn_assist,
            },
            enhance: EnhanceCfg {
                vbass: VirtualBassCfg {
                    enable: self.vbass,
                    cutoff_hz: self.vbass_cutoff,
                    gain_db: self.vbass_gain,
                    amount: self.vbass_amount,
                    harmonic_decay: self.vbass_decay,
                    transient_punch: self.vbass_punch,
                },
                detail: DetailCfg {
                    enable: self.detail,
                    intensity: self.detail_intensity,
                    bias: self.detail_bias,
                    transient_weight: self.detail_transients,
                    presence_tilt_db: self.detail_tilt,
                },
            },
            unmask: UnmaskCfg {
                enable: self.unmask,
                recover: self.unmask_recover,
                tame: self.unmask_tame,
                max_gain_db: self.unmask_max_db,
                bias: self.unmask_bias,
                brighten: self.unmask_brighten,
            },
            // The stage defaults live in `VbeCfg::default`; the CLI only
            // overrides what was actually typed, so the two can never drift.
            vbe: {
                let d = abras_core::vbe::VbeCfg::default();
                abras_core::vbe::VbeCfg {
                    enable: self.vbe,
                    cutoff_hz: self.vbe_freq.unwrap_or(d.cutoff_hz),
                    amount: self.vbe_amount.unwrap_or(d.amount),
                    original_bass: self.vbe_original_bass.unwrap_or(d.original_bass),
                    drive_db: self.vbe_drive_db.unwrap_or(d.drive_db),
                    decay_db_oct: self.vbe_decay.unwrap_or(d.decay_db_oct),
                    harmonics: self.vbe_harmonics.unwrap_or(d.harmonics),
                    band_lo_oct: self.vbe_band_lo_oct.unwrap_or(d.band_lo_oct),
                    band_hi_oct: self.vbe_band_hi_oct.unwrap_or(d.band_hi_oct),
                    env_ms: self.vbe_env_ms.unwrap_or(d.env_ms),
                    comp_threshold_db: self.vbe_comp_threshold_db.unwrap_or(d.comp_threshold_db),
                    comp_ratio: self.vbe_comp_ratio.unwrap_or(d.comp_ratio),
                    comp_knee_db: self.vbe_comp_knee_db.unwrap_or(d.comp_knee_db),
                    comp_attack_ms: self.vbe_comp_attack_ms.unwrap_or(d.comp_attack_ms),
                    comp_release_ms: self.vbe_comp_release_ms.unwrap_or(d.comp_release_ms),
                    limit_db: self.vbe_limit_db.unwrap_or(d.limit_db),
                    output_db: self.vbe_output_db.unwrap_or(d.output_db),
                }
            },
            // Same rule as VBE: the stage defaults live in `RetinexCfg::default`;
            // the CLI only overrides what was actually typed.
            retinex: {
                let d = abras_core::retinex::RetinexCfg::default();
                abras_core::retinex::RetinexCfg {
                    enable: self.retinex,
                    intensity: self.retinex_intensity.unwrap_or(d.intensity),
                    bias: self.retinex_bias.unwrap_or(d.bias),
                    max_boost_db: self.retinex_max_boost_db.unwrap_or(d.max_boost_db),
                    detail_range_db: self.retinex_detail_range_db.unwrap_or(d.detail_range_db),
                    silence_gate_db: self.retinex_silence_gate_db.unwrap_or(d.silence_gate_db),
                }
            },
            // Bed-only orders keep the exact legacy field (same slots, same JSON);
            // an above-horizon channel switches to the versioned 18-position path.
            order: self.order.as_ref().and_then(|o| {
                o.0.iter()
                    .map(|s| s.legacy_slot())
                    .collect::<Option<Vec<Slot>>>()
            }),
            order_v2: self.order.as_ref().and_then(|o| {
                if o.0.iter().any(|s| s.legacy_slot().is_none()) {
                    Some(abras_core::stages::OrderV2::new(o.0.clone()))
                } else {
                    None
                }
            }),
            output_gain_db: self.gain,
            dc_block: self.dc_block,
            true_peak: self.true_peak,
            limiter: LimiterCfg {
                enable: !self.no_limit,
                ceiling_db: self.ceiling.unwrap_or(DEFAULT_CEILING_DB),
                // The limiter's own default, not `Ratio::default()`: that one is the
                // meter's x4, and the help text below promises 8.
                ratio: self.limit_ratio.unwrap_or(DEFAULT_RATIO),
                lookahead_ms: self.lookahead,
                attack_ms: self.attack,
                release_ms: self.release,
                link_transient: self.link_transient / 100.0,
                link_release: self.link_release / 100.0,
                style: self.limit_style,
                clip_drive_db: self.limit_clip_db,
            },
            block: self.block,
            queue_blocks: self.queue,
            stream: self.stream,
            sha256: self.sha256,
            transducer: self.assess,
            // The CLI does not expose the operator's driver calibration yet; the
            // default (disabled) keeps every built-in transducer profile bit-exact.
            transducer_calibration: Default::default(),
        };
        // Both halves at once, through the one function that defines what a setpoint is.
        if let Some(sp) = self.setpoint {
            cfg.apply_setpoint(sp);
        }
        Ok(cfg)
    }

    pub fn threads(&self) -> usize {
        util::clamp_threads(self.threads.unwrap_or_else(batch::default_workers))
    }

    fn batch_cfg(&self) -> Result<BatchCfg, String> {
        Ok(BatchCfg {
            inputs: self.input.clone(),
            out_dir: self.out_dir.clone(),
            recursive: true,
            workers: self.threads(),
            render: self.render_cfg()?,
            // The CLI has nothing to draw into, so it renders blind: no taps, and so
            // no meter allocation on the render path either.
            taps: Default::default(),
        })
    }
}

/// Per-file terminal output.
struct Ui {
    quiet: bool,
    json: bool,
    /// A terminal we can redraw a status line in.
    tty: bool,
    started: Instant,
    last_draw: Mutex<Instant>,
}

impl Ui {
    fn new(quiet: bool, json: bool) -> Self {
        Self {
            quiet: quiet || json,
            json,
            tty: std::io::IsTerminal::is_terminal(&std::io::stderr()),
            started: Instant::now(),
            last_draw: Mutex::new(Instant::now() - Duration::from_secs(10)),
        }
    }

    fn line(&self, s: &str) {
        if !self.quiet {
            eprintln!("{s}");
        }
    }

    /// Redraw the batch status at most ~5 times a second.
    fn status(&self, c: abras_core::batch::CountersView, cancelled: bool) {
        // `cancelled` is shown, not just polled: a Ctrl-C that appears to do
        // nothing looks like a hang.
        if self.quiet || !self.tty {
            return;
        }
        {
            let mut last = self.last_draw.lock().unwrap_or_else(|e| e.into_inner());
            if last.elapsed() < Duration::from_millis(200) {
                return;
            }
            *last = Instant::now();
        }
        let per_item = if c.done > 0 {
            c.seconds_done / c.done as f64
        } else {
            0.0
        };
        let eta = c
            .eta(self.started.elapsed(), per_item)
            .map(|d| util::human_time(d.as_secs_f64()))
            .unwrap_or_else(|| "--:--".into());
        let bar = bar(c.fraction(), 24);
        let stopping = if cancelled { "  CANCELLING" } else { "" };
        eprint!(
            "\r{bar} {}/{} done:{} fail:{} skip:{} run:{}  eta {eta}  {}{stopping}     ",
            c.done + c.failed + c.skipped,
            c.total,
            c.done,
            c.failed,
            c.skipped,
            c.running,
            util::human_bytes(c.bytes),
        );
    }

    fn clear_status(&self) {
        if self.tty && !self.quiet {
            eprint!("\r{}\r", " ".repeat(100));
        }
    }

    fn item(&self, item: &Item) {
        if self.json {
            let v = serde_json::json!({
                "src": item.src,
                "dst": item.dst,
                "phase": item.phase.label(),
                "error": item.error,
                "report": item.report,
            });
            println!("{v}");
            return;
        }
        if self.quiet {
            return;
        }
        match item.phase {
            Phase::Done => {
                if let Some(r) = &item.report {
                    eprintln!("{}", r.one_line());
                    for w in &r.warnings {
                        eprintln!("  warning: {w}");
                    }
                }
            }
            Phase::Failed => eprintln!(
                "FAILED {}  {}",
                item.src.display(),
                item.error.clone().unwrap_or_default()
            ),
            Phase::Skipped => eprintln!(
                "skipped {}  (output exists; use --force)",
                item.src.display()
            ),
            _ => {}
        }
    }
}

fn bar(frac: f32, width: usize) -> String {
    let filled = ((frac.clamp(0.0, 1.0)) * width as f32).round() as usize;
    format!("[{}{}]", "#".repeat(filled), "-".repeat(width - filled))
}

/// The command clap sees for `abras`: the derive-built command with `--room`'s
/// help generated from [`ShoeboxPreset::ALL`]. Generating it here, from the same
/// list the parser uses, keeps the help from drifting when presets are added.
fn cli_command() -> clap::Command {
    Cli::command().mut_arg("room", |arg| arg.help(room_preset_help()))
}

/// One line naming every Tier-A room preset, in `ShoeboxPreset::ALL` order,
/// plus the aliases `ShoeboxPreset::parse` accepts beyond the canonical names.
fn room_preset_help() -> String {
    // SABOTAGE (env-gated, test-only): drop the first preset so the help
    // test proves it discriminates a missing entry. One read for the whole list.
    let drop_first = sabotage_room_help_drop();
    let names: Vec<&str> = ShoeboxPreset::ALL
        .iter()
        .enumerate()
        .filter(|(index, _)| !(drop_first && *index == 0))
        .map(|(_, preset)| preset.as_str())
        .collect();
    format!(
        "Hybrid 3D room preset: `anechoic`/`none`/`off` for no room, or one of {} \
         (aliases: control/bs1116, theatre/stage, studio-live-room/live-room, \
         lecture-theatre/lecture-theater, cinema-dubbing-stage/dubbing-stage, \
         vienna/grosser-saal, symphony-hall/boston-symphony-hall, amsterdam/grote-zaal, \
         wigmore-hall/london-wigmore, carnegie-hall/isaac-stern/stern-auditorium, \
         stadtcasino/basel-stadtcasino/musiksaal, and the legacy cinema-hall).",
        names.join(", ")
    )
}

fn main() -> ExitCode {
    let mut cli = match cli_command().try_get_matches() {
        Ok(matches) => {
            let mut cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
            // Explicitness cannot be derived from the typed struct: three of
            // these flags have defaults, so only `ArgMatches::value_source`
            // knows what the user actually wrote.
            cli.explicit = Explicit::from_matches(&matches);
            cli
        }
        Err(e) => e.exit(),
    };
    if cli.profile_load.is_some()
        && let Err(e) = profile::apply(&mut cli)
    {
        return fail(&e);
    }
    // The XTC knobs are not a mode by themselves, and the standalone verbs
    // below return before the render path's guard: refuse them before any
    // dispatch, so `--profile-save --xtc-span-deg …` cannot exit 0 while
    // silently dropping the knob. Runs after `profile::apply` because a loaded
    // `engine.xtc` block supplies the mode the knobs belong to.
    if let Err(e) = cli.validate_xtc_knob_mode() {
        return fail(&e);
    }
    // `--profile-save` with no input writes the effective configuration and
    // exits: no ffmpeg, no render, same shape as `--sofa-out`. With input the
    // sidecar is written after a successful batch instead.
    if cli.input.is_empty()
        && let Some(path) = cli.profile_save.clone()
    {
        return match profile::save(&cli, &path) {
            Ok(()) => {
                if cli.json {
                    println!("{}", serde_json::json!({ "profile_saved": path }));
                } else {
                    println!("wrote {}", path.display());
                }
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e),
        };
    }
    // `--hesuvi-out` is a standalone file export: measured SOFA in, HeSuVi WAV
    // and Equalizer APO config out. No ffmpeg, no render, no CUDA.
    if let Some(dir) = cli.hesuvi_out.clone() {
        return match export_hesuvi(&cli, &dir) {
            Ok(summary) => {
                summary.print(cli.json);
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e),
        };
    }
    // `--downstream-eq` is the Regime-1 file action: a measured SOFA set in,
    // the KB5000-bridged set plus its sidecar out. No ffmpeg, no render, no
    // CUDA.
    if let Some(target) = cli.downstream_eq.clone() {
        return match downstream_eq_action(&cli, &target) {
            Ok(export) => {
                export.print(cli.json);
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e),
        };
    }
    // `--headphone <MODEL>` is the standalone Regime-2 action: a public
    // headphone measurement (AutoEq / Squiglink) and the measured `--sofa` set
    // in, the same set with the model's HyprEQ filter baked into every
    // direction out. No ffmpeg, no render, no CUDA, no downstream `ir.wav`.
    if let Some(model) = cli.headphone.clone() {
        return match headphone_action(&cli, &model) {
            Ok(export) => {
                export.print(cli.json);
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e),
        };
    }
    // `--hptf-bake` is the same kind of standalone file action: measured SOFA
    // in, corrected SOFA + sidecar (+ optional A/B sets) out. No ffmpeg, no
    // render, no CUDA.
    if cli.hptf_bake {
        return match bake_hptf_action(&cli) {
            Ok(export) => {
                export.print(cli.json);
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e),
        };
    }
    // `--hptf-sweep` is the other standalone HpTF file action: a recorded
    // sweep WAV in, the measured per-ear set plus its sidecar out. No ffmpeg,
    // no render, no CUDA.
    if cli.hptf_sweep.is_some() {
        return match hptf_sweep_action(&cli) {
            Ok(export) => {
                export.print(cli.json);
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e),
        };
    }
    if cli.cuda {
        #[cfg(feature = "cuda")]
        match abras_core::blackwell::try_init_cuda_runtime() {
            Ok(rt) => {
                let requested = cli.cuda_precision.to_cuda();
                let active = rt.active_precision(requested);
                // `Auto` resolving to INT8 is the intended outcome, not a downgrade.
                if cli.cuda_precision != abras_core::blackwell::CudaTensorPrecision::Auto
                    && active != requested
                {
                    eprintln!(
                        "warning: --cuda-precision {} is unavailable on {} ({}); using {}",
                        requested.short_tag(),
                        rt.info.name,
                        rt.compiled_arch,
                        active.short_tag()
                    );
                }
            }
            Err(e) => eprintln!(
                "warning: --cuda requested but the CUDA runtime could not start ({e}); \
                 running the CPU pipeline"
            ),
        }
        #[cfg(not(feature = "cuda"))]
        eprintln!(
            "warning: --cuda requested but this binary was built without the `cuda` feature; \
             running the CPU pipeline"
        );
    }
    let tools = Tools::discover();

    if cli.caps {
        return match caps_report(&tools, cli.json) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => fail(&e.to_string()),
        };
    }
    if cli.list_devices {
        return device_list_flag();
    }
    // Both bridge verbs decode the input themselves; `--input-ambisonic`
    // selects the render path's decoder instead. Refuse the pair before any
    // `.ply` staging, plugin probe, or file read, so a contradictory command
    // line fails on its own terms.
    if let Err(e) = cli.validate_bridge_input() {
        return fail(&e);
    }
    // Wave 7 object-audio decode: both modes are standalone and never touch
    // ffmpeg. When no bridge is installed, `--bridge-probe` says so honestly
    // and the ordinary render path below is byte-identical to before.
    if cli.bridge_probe {
        return bridge_probe_report(&cli);
    }
    if cli.bridge_decode {
        return bridge_decode_files(&cli);
    }
    if cli.bridge_render {
        // `bridge_render_files` reads `cfg.head_mesh` into
        // `TriangleMesh::from_obj_file` on both engines (the hoa7 verb directly,
        // the plus bed through `pipeline::render_file`), so a `.ply` scan must
        // be staged before the dispatch — the same staging the ordinary render
        // path below performs. Doing it after this branch made
        // `--head-mesh scan.ply --bridge-render` unparseable.
        let (_head_mesh_guard, code) = bridge_render_with_staged_head(&mut cli);
        return code;
    }
    // Refuse an impossible standalone export before the staging read below
    // parses a `.ply` scan. `export_bem_sofa` repeats the check for its direct
    // callers, but by then the mesh is already staged.
    if let Some(path) = cli.sofa_out.clone()
        && let Err(e) = validate_sofa_out(&cli, &path)
    {
        return fail(&e);
    }

    // Stage a `.ply` head mesh as a temporary `.obj` so the rest of the pipeline
    // keeps its single OBJ ingestion path. The guard deletes the file when main
    // returns, which is after every render/monitor use of the path. Keep the
    // path the user named too: a post-batch `--profile-save` sidecar must record
    // a file that still exists after this process (see
    // `save_profile_after_batch`).
    let profile_head_mesh = cli.head_mesh.clone();
    let _head_mesh_guard = match prepare_head_mesh(&mut cli) {
        Ok(guard) => guard,
        Err(e) => return fail(&e),
    };

    // `--sofa-out` is a standalone BEM export: it needs no input file, no ffmpeg
    // and no render, so it runs before the tools gate. It exports from the
    // staged OBJ, which is why this branch stays after `prepare_head_mesh`.
    if let Some(path) = cli.sofa_out.clone() {
        return match export_bem_sofa(&cli, &path) {
            Ok(summary) => {
                summary.print(cli.json);
                ExitCode::SUCCESS
            }
            Err(e) => fail(&e),
        };
    }

    if !tools.is_usable() {
        return fail(&format!(
            "ffmpeg/ffprobe not found ({} / {}).\n\
             Install ffmpeg with libsoxr, or point ABRAS_FFMPEG / ABRAS_FFPROBE at them.",
            tools.ffmpeg.display(),
            tools.ffprobe.display()
        ));
    }

    let caps = probe_caps(&tools);
    if cli.xtc || cli.xtc_stereo {
        return xtc_render_files(&cli, &tools, &caps);
    }
    // Reject an impossible format or invalid DSP settings before discovering a tree
    // and spawning children. `--monitor` writes no file, so its output format is skipped.
    // The XTC modes run the same function, so a command line refused here is refused
    // there too.
    if let Err(e) = cli
        .render_cfg()
        .and_then(|c| validate_render_cfg(&c, &caps, !cli.monitor))
    {
        return fail(&e);
    }
    if cli.monitor {
        #[cfg(feature = "monitor")]
        return monitor_files(&cli, &tools, &caps);
        #[cfg(not(feature = "monitor"))]
        return fail("this build has no monitoring support (feature `monitor` is off)");
    }
    match cli.batch_cfg() {
        Ok(cfg) => {
            let code = render_batch(&cli, cfg, &tools, &caps);
            // A sidecar written after a failed or dry-run batch would describe
            // audio that does not exist; only a clean render earns one.
            if code == ExitCode::SUCCESS
                && !cli.dry_run
                && let Some(path) = cli.profile_save.clone()
            {
                if let Err(e) = save_profile_after_batch(&cli, &profile_head_mesh, &path) {
                    return fail(&e);
                }
                eprintln!("note: wrote profile {}", path.display());
            }
            code
        }
        Err(e) => fail(&e),
    }
}

/// The pre-flight validation every file render performs before it discovers an
/// input tree or spawns a child: output format/depth/dither, limiter, upmix,
/// enhance, unmask, Plus and IR bounds. `--xtc`/`--xtc-stereo` call this same
/// function instead of carrying a second, weaker copy — a command line a normal
/// render refuses must not slip through a mode that skips the chain.
///
/// `check_out` is false only for `--monitor`, which writes no file.
fn validate_render_cfg(cfg: &RenderCfg, caps: &Caps, check_out: bool) -> Result<(), String> {
    if check_out {
        cfg.out.validate(caps).map_err(|e| e.to_string())?;
    }
    cfg.limiter.validate()?;
    cfg.upmix.validate()?;
    cfg.enhance.validate()?;
    cfg.unmask.validate()?;
    // The band-top check is sample-rate dependent; the pre-flight has not probed
    // the input yet, so it validates the ranges at the nominal rate and the
    // pipeline re-validates at the real working rate before any child exists.
    cfg.vbe.validate(48_000).map_err(|e| e.to_string())?;
    if cfg.renderer == abras_core::plus::RendererMode::Plus {
        cfg.plus.validate()?;
    }
    validate_ir_cfg(&cfg.ir)?;
    Ok(())
}

/// The IR bounds shared by the render pre-flight and `--profile-save`, which
/// also refuses a configuration the renderer would reject.
fn validate_ir_cfg(ir: &IrCfg) -> Result<(), String> {
    if ir.file.is_some() {
        if ir.minp > ir.maxp {
            return Err(format!(
                "--ir-minp ({}) must be <= --ir-maxp ({})",
                ir.minp, ir.maxp
            ));
        }
        if let Some(len) = ir.length
            && (!len.is_finite() || !(0.0..=1.0).contains(&len))
        {
            return Err(format!("--ir-length must be in 0.0..=1.0, got {len}"));
        }
    }
    Ok(())
}

/// Temporary OBJ staged from a PLY head mesh; removed when dropped.
#[derive(Debug)]
struct TempObj(PathBuf);

impl Drop for TempObj {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Write the staged `.obj` so it can never replace a file this process did not
/// just create. The temp path is unique per process and nanosecond, but a
/// shared temp directory still does not license an unconditional overwrite; a
/// pre-existing path is an error, not a silent replacement.
fn write_staged_mesh(staged: &Path, obj: &str) -> std::io::Result<TempObj> {
    write_staged_mesh_with(staged, |file| file.write_all(obj.as_bytes()))
}

/// Shared body of [`write_staged_mesh`]: the closure is where a test injects a
/// failing write instead of filling a filesystem. On a write failure the file
/// this call created is closed and removed before the error propagates: the
/// [`TempObj`] guard does not exist yet at that point, so leaving the partial
/// staged `.obj` behind would outlive the process. The successful file is
/// returned under the guard.
fn write_staged_mesh_with(
    staged: &Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<TempObj> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(staged)?;
    let result = write(&mut file);
    drop(file);
    if let Err(error) = result {
        let _ = std::fs::remove_file(staged);
        return Err(error);
    }
    Ok(TempObj(staged.to_path_buf()))
}

/// Resolve `--head-mesh` by extension.
///
/// `.obj` paths pass through unchanged. `.ply` paths are parsed, converted to a
/// [`abras_core::bem::TriangleMesh`] and written to a unique temporary `.obj`,
/// which `cli.head_mesh` is repointed at; the returned guard owns that file.
fn prepare_head_mesh(cli: &mut Cli) -> Result<Option<TempObj>, String> {
    let Some(path) = cli.head_mesh.clone() else {
        return Ok(None);
    };
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match extension.as_str() {
        "obj" => Ok(None),
        "ply" => {
            let ply = abras_core::mesh_io::read_ply_file(&path)
                .map_err(|e| format!("cannot read head mesh: {e}"))?;
            let mesh = ply
                .to_triangle_mesh()
                .map_err(|e| format!("invalid PLY head mesh `{}`: {e}", path.display()))?;
            let unique = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let staged = std::env::temp_dir().join(format!(
                "abras-head-mesh-{}-{unique}.obj",
                std::process::id()
            ));
            let guard = write_staged_mesh(&staged, &mesh.to_obj_string()).map_err(|e| {
                format!(
                    "cannot stage PLY head mesh `{}` as `{}`: {e}",
                    path.display(),
                    staged.display()
                )
            })?;
            cli.head_mesh = Some(staged);
            Ok(Some(guard))
        }
        other => Err(format!(
            "--head-mesh supports .obj and .ply, not `{}` ({})",
            path.display(),
            if other.is_empty() {
                "no extension"
            } else {
                other
            }
        )),
    }
}

/// Dispatch `--bridge-render` with the head mesh staged exactly like the
/// ordinary render path: both bridge engines hand `cfg.head_mesh` to
/// `TriangleMesh::from_obj_file`, which cannot read a `.ply` scan. The returned
/// guard keeps the staged OBJ alive for the whole dispatch.
fn bridge_render_with_staged_head(cli: &mut Cli) -> (Option<TempObj>, ExitCode) {
    let guard = match prepare_head_mesh(cli) {
        Ok(guard) => guard,
        Err(e) => return (None, fail(&e)),
    };
    (guard, bridge_render_files(cli))
}

/// Write the post-batch `--profile-save` sidecar.
///
/// `prepare_head_mesh` repoints `--head-mesh` at a temporary OBJ staged from a
/// `.ply`, and the `TempObj` guard deletes that file when `main` returns. The
/// sidecar must record the path the user named — its bytes are what a later
/// `--profile-load` hashes — not the transient staging file.
fn save_profile_after_batch(
    cli: &Cli,
    head_mesh_before_staging: &Option<PathBuf>,
    path: &Path,
) -> Result<(), String> {
    let mut saved = cli.clone();
    // SABOTAGE (env-gated, test-only): keep the staged path, so the reload test
    // proves it discriminates the temp file from the user's file.
    if !sabotage_profile_save_keeps_staged_head() {
        saved.head_mesh = head_mesh_before_staging.clone();
    }
    profile::save(&saved, path)
}

/// Refuse a standalone export whose command line cannot produce one: the path
/// must name a `.sofa` file, and `--sofa` plus `--sofa-out` would leave one of
/// the two head models unused. Both checks are command-line-only and read no
/// file, so they run before the `.ply` staging read in `main` and again inside
/// [`export_bem_sofa`]; a refusal therefore costs no PLY parse, no BEM solve,
/// and never leaves a partial output.
fn validate_sofa_out(cli: &Cli, path: &Path) -> Result<(), String> {
    validate_sofa_out_path(path)?;
    // A measured set is already a head model; the export synthesizes one from
    // `--head-mesh`. Accepting both would leave the measured set unused while
    // the export ran from the mesh, so refuse the pair (the GUI export builder
    // refuses it with the same message class).
    if let Some(sofa) = &cli.sofa {
        return Err(format!(
            "--sofa-out exports from --head-mesh; a measured SOFA ({}) is already a measured \
             set (the two head models are mutually exclusive)",
            sofa.display()
        ));
    }
    Ok(())
}

/// `--sofa-out` must name a `.sofa` file: the writer emits AES69 and nothing
/// else, so a misnamed path otherwise produces a file other SOFA tools refuse
/// to open.
fn validate_sofa_out_path(path: &Path) -> Result<(), String> {
    let ok = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|e| e.eq_ignore_ascii_case("sofa"));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "--sofa-out path must end in .sofa: {}",
            path.display()
        ))
    }
}

/// Result of a `--hesuvi-out` export, printed as text or JSON.
struct HeSuViExport {
    wav: PathBuf,
    config: PathBuf,
    samples: usize,
    sample_rate_hz: u32,
    peak_dbfs: f64,
    linear_phase_latency_ms: f64,
}

impl HeSuViExport {
    fn print(&self, json: bool) {
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "hesuvi_wav": self.wav.display().to_string(),
                    "apo_config": self.config.display().to_string(),
                    "channels": abras_core::hesuvi::HESUVI_CHANNELS,
                    "sample_rate_hz": self.sample_rate_hz,
                    "samples_per_channel": self.samples,
                    "peak_dbfs": self.peak_dbfs,
                    "linear_phase_latency_samples":
                        abras_core::hesuvi::HESUVI_LINEAR_PHASE_LATENCY_SAMPLES,
                    "linear_phase_latency_ms": self.linear_phase_latency_ms,
                })
            );
            return;
        }
        println!("HeSuVi export:");
        println!(
            "  WAV:     {} (14 ch, {} Hz, {} samples = {:.0} ms per direction, \
             peak {:.2} dBFS)",
            self.wav.display(),
            self.sample_rate_hz,
            self.samples,
            1000.0 * self.samples as f64 / f64::from(self.sample_rate_hz),
            self.peak_dbfs
        );
        println!(
            "  config:  {} (Convolution: {}, Preamp {} dB, LFE low-pass {} Hz)",
            self.config.display(),
            abras_core::hesuvi::HESUVI_WAV_FILE,
            abras_core::apo::APO_PREAMP_DB,
            abras_core::apo::APO_LFE_LOWPASS_HZ
        );
        println!(
            "  latency: a full-length linear-phase IR would add {} samples = {:.0} ms; \
             measured HRIRs add only their own onset",
            abras_core::hesuvi::HESUVI_LINEAR_PHASE_LATENCY_SAMPLES,
            self.linear_phase_latency_ms
        );
    }
}

/// `--hesuvi-out` reads a measured SOFA set; it neither synthesizes from
/// `--head-mesh` nor accepts a run without a head.
fn validate_hesuvi_out(cli: &Cli) -> Result<(), String> {
    // `ApoConfig::hesuvi` refuses the same mismatch, but its message starts
    // "APO device rate ..." and never names the flag; state it here.
    if cli.hesuvi_rate != abras_core::hesuvi::HESUVI_SAMPLE_RATE_HZ {
        return Err(format!(
            "--hesuvi-rate must be {} Hz to match the exported HeSuVi WAV; got {} Hz",
            abras_core::hesuvi::HESUVI_SAMPLE_RATE_HZ,
            cli.hesuvi_rate
        ));
    }
    if cli.sofa.is_none() {
        return Err(
            "--hesuvi-out needs --sofa: the measured SOFA set is the HRIR source".to_string(),
        );
    }
    if cli.head_mesh.is_some() {
        return Err(
            "--hesuvi-out reads the measured --sofa set; --head-mesh is not used by this \
             export (run --sofa-out to synthesize a measured set from a mesh)"
                .to_string(),
        );
    }
    Ok(())
}

/// One file of a two-file publish: the staged temporary name, the final name,
/// and the noun used in error messages.
struct StagedPublish<'a> {
    what: &'a str,
    staged: &'a Path,
    dest: &'a Path,
}

/// Publish a staged data file and its metadata file as a pair.
///
/// Both callers promise that a failed export cannot leave one half behind. The
/// writes are staged first, but the second rename can still fail (the
/// destination may be a directory, or the directory's permissions may change
/// between the two calls). At that point the first file is already published,
/// so keeping the promise means taking it back: the destination ends up with
/// either the complete pair or neither file, never a data file whose sidecar is
/// missing or describes a file that is not there.
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_KEEP_HALF_PUBLISH` skips
/// the unpublish, restoring the old half-published outcome so the pair-publish
/// test can be shown red.
fn publish_staged_pair(first: StagedPublish<'_>, second: StagedPublish<'_>) -> Result<(), String> {
    if let Err(e) = std::fs::rename(first.staged, first.dest) {
        let _ = std::fs::remove_file(first.staged);
        let _ = std::fs::remove_file(second.staged);
        return Err(format!(
            "cannot move {} into place {}: {e}",
            first.what,
            first.dest.display()
        ));
    }
    if let Err(e) = std::fs::rename(second.staged, second.dest) {
        let _ = std::fs::remove_file(second.staged);
        if !keep_half_publish_sabotage() {
            let _ = std::fs::remove_file(first.dest);
        }
        return Err(format!(
            "cannot move {} into place {}: {e}",
            second.what,
            second.dest.display()
        ));
    }
    Ok(())
}

/// Render the measured SOFA set to the HeSuVi 14-channel WAV and write the
/// Equalizer APO `config.txt` beside it. Pure file I/O after the SOFA load.
fn export_hesuvi(cli: &Cli, dir: &Path) -> Result<HeSuViExport, String> {
    validate_hesuvi_out(cli)?;
    // Validate the APO config before any filesystem work: a refused device
    // rate must not leave a WAV with no config beside it.
    let apo =
        abras_core::apo::ApoConfig::hesuvi(abras_core::hesuvi::HESUVI_WAV_FILE, cli.hesuvi_rate)
            .map_err(|e| e.to_string())?;
    let sofa = cli
        .sofa
        .as_ref()
        .ok_or_else(|| "--hesuvi-out needs --sofa".to_string())?;
    let set = abras_core::hesuvi::HeSuViHrirSet::from_sofa(sofa)
        .map_err(|e| format!("cannot render {}: {e}", sofa.display()))?;
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("--hesuvi-out: cannot create {}: {e}", dir.display()))?;
    let wav = dir.join(abras_core::hesuvi::HESUVI_WAV_FILE);
    let config = dir.join(abras_core::apo::APO_CONFIG_FILE);
    // Stage both files under temporary names beside the targets and rename only
    // after both writes succeed, so a failed export cannot leave a WAV with no
    // config (or a config pointing at a stale WAV).
    let stamp = std::process::id();
    let wav_tmp = dir.join(format!(
        ".{}.{stamp}.tmp",
        abras_core::hesuvi::HESUVI_WAV_FILE
    ));
    let config_tmp = dir.join(format!(".{}.{stamp}.tmp", abras_core::apo::APO_CONFIG_FILE));
    let staged = (|| -> Result<(), String> {
        set.write_wav(&wav_tmp)
            .map_err(|e| format!("cannot write WAV {}: {e}", wav_tmp.display()))?;
        apo.write(&config_tmp)
            .map_err(|e| format!("cannot write APO config {}: {e}", config_tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = staged {
        let _ = std::fs::remove_file(&wav_tmp);
        let _ = std::fs::remove_file(&config_tmp);
        return Err(e);
    }
    publish_staged_pair(
        StagedPublish {
            what: "WAV",
            staged: &wav_tmp,
            dest: &wav,
        },
        StagedPublish {
            what: "APO config",
            staged: &config_tmp,
            dest: &config,
        },
    )?;
    Ok(HeSuViExport {
        wav,
        config,
        samples: set.samples_per_channel(),
        sample_rate_hz: set.sample_rate(),
        peak_dbfs: 20.0 * f64::from(set.peak()).log10(),
        linear_phase_latency_ms: 1000.0
            * abras_core::hesuvi::HESUVI_LINEAR_PHASE_LATENCY_SAMPLES as f64
            / f64::from(abras_core::hesuvi::HESUVI_SAMPLE_RATE_HZ),
    })
}

/// Parse and range-check `--sofa-directions`.
fn parse_sofa_directions(s: &str) -> Result<usize, String> {
    let count: usize = s
        .parse()
        .map_err(|_| format!("`{s}` is not a direction count"))?;
    if !(abras_core::sofa::BEM_SOFA_MIN_DIRECTIONS..=abras_core::sofa::BEM_SOFA_MAX_DIRECTIONS)
        .contains(&count)
    {
        return Err(format!(
            "--sofa-directions must be in {}..={}, got {count}",
            abras_core::sofa::BEM_SOFA_MIN_DIRECTIONS,
            abras_core::sofa::BEM_SOFA_MAX_DIRECTIONS
        ));
    }
    Ok(count)
}

// ---------------------------------------------------------------------------
// `--hptf-bake`: Regime-2 headphone correction into a measured SOFA set
// ---------------------------------------------------------------------------

/// What `--hptf-bake` wrote, printed after the bake.
struct HptfBakeExport {
    sofa: PathBuf,
    sidecar: PathBuf,
    report: Regime2Report,
    ab: Option<Vec<HptfAbArtifact>>,
    peq: Option<HptfPeqArtifact>,
    /// The stand -> ear conversion that ran before the bake, if any.
    stand_to_ear: Option<String>,
}

/// Files written by `--peq-out` / `--peq-bank-out`.
struct HptfPeqArtifact {
    apo: Option<PathBuf>,
    bank: Option<PathBuf>,
    bands: usize,
    preamp_db: f64,
}

/// One A/B artifact written by `--hptf-ab-dir`.
struct HptfAbArtifact {
    name: &'static str,
    path: PathBuf,
    sha256: String,
    df_mean_abs_error_db: f64,
}

impl HptfBakeExport {
    fn print(&self, json: bool) {
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "hptf_sofa": self.sofa.display().to_string(),
                    "hptf_sidecar": self.sidecar.display().to_string(),
                    "enabled": self.report.enabled,
                    "knee_db": self.report.knee_db,
                    "fit_iterations": self.report.fit_iterations,
                    "preamp_db": self.report.preamp_db,
                    "correction_taps": self.report.correction_ir.len(),
                    "ab": self.ab.as_ref().map(|artifacts| artifacts
                        .iter()
                        .map(|a| serde_json::json!({
                            "name": a.name,
                            "path": a.path.display().to_string(),
                            "sha256": a.sha256,
                            "df_mean_abs_error_db": a.df_mean_abs_error_db,
                        }))
                        .collect::<Vec<_>>()),
                    "peq": self.peq.as_ref().map(|p| serde_json::json!({
                        "apo": p.apo.as_ref().map(|path| path.display().to_string()),
                        "bank": p.bank.as_ref().map(|path| path.display().to_string()),
                        "bands": p.bands,
                        "preamp_db": p.preamp_db,
                    })),
                    "stand_to_ear": self.stand_to_ear,
                })
            );
            return;
        }
        println!("HpTF bake: {}", self.sofa.display());
        println!("  sidecar:    {}", self.sidecar.display());
        println!(
            "  correction: {}-tap FIR, knee {:.2} dB, {} QP iterations",
            self.report.correction_ir.len(),
            self.report.knee_db,
            self.report.fit_iterations
        );
        println!(
            "  preamp:     {:+.2} dB (folded into the written set)",
            self.report.preamp_db
        );
        if let Some(ste) = &self.stand_to_ear {
            println!("  stand->ear: {ste}");
        }
        if let Some(peq) = &self.peq {
            if let Some(path) = &peq.apo {
                println!(
                    "  PEQ preset: {} ({} bands, preamp {:+.2} dB)",
                    path.display(),
                    peq.bands,
                    peq.preamp_db
                );
            }
            if let Some(path) = &peq.bank {
                println!(
                    "  PEQ bank:   {} (32 fixed-pole parallel sections)",
                    path.display()
                );
            }
        }
        if let Some(artifacts) = &self.ab {
            println!("  A/B sets (DF mean error vs target, unity gain):");
            for a in artifacts {
                println!(
                    "    {:<8} {:>6.2} dB  {}",
                    a.name,
                    a.df_mean_abs_error_db,
                    a.path.display()
                );
            }
        }
    }
}

/// What `--headphone` wrote, printed after the bake.
struct HeadphoneExport {
    sofa: PathBuf,
    sidecar: PathBuf,
    model: PathBuf,
    curves: usize,
    sigma_knots: usize,
    report: Regime2Report,
}

impl HeadphoneExport {
    fn print(&self, json: bool) {
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "headphone_sofa": self.sofa.display().to_string(),
                    "headphone_sidecar": self.sidecar.display().to_string(),
                    "model": self.model.display().to_string(),
                    "ensemble_curves": self.curves,
                    "sigma_r_knots": self.sigma_knots,
                    "enabled": self.report.enabled,
                    "knee_db": self.report.knee_db,
                    "fit_iterations": self.report.fit_iterations,
                    "preamp_db": self.report.preamp_db,
                    "correction_taps": self.report.correction_ir.len(),
                })
            );
            return;
        }
        println!("Headphone bake: {}", self.sofa.display());
        println!("  sidecar:    {}", self.sidecar.display());
        println!(
            "  model:      {} ({} curves)",
            self.model.display(),
            self.curves
        );
        println!(
            "  sigma_r:    {} knots from the model ensemble",
            self.sigma_knots
        );
        println!(
            "  correction: {}-tap FIR, knee {:.2} dB, {} QP iterations",
            self.report.correction_ir.len(),
            self.report.knee_db,
            self.report.fit_iterations
        );
        println!(
            "  preamp:     {:+.2} dB (folded into the written set)",
            self.report.preamp_db
        );
    }
}

/// Read a `frequency_hz,real_rayl,imag_rayl` source-impedance knot file.
///
/// Parsing only: the core config validator checks the count, finiteness and
/// strict frequency order, so the CLI and the API refuse the same curves.
fn read_source_impedance_file(
    path: &Path,
) -> Result<Vec<abras_core::stand_to_ear::SourceZPoint>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "--stand-to-ear-source-file: cannot read {}: {e}",
            path.display()
        )
    })?;
    let mut knots = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() != 3 {
            return Err(format!(
                "--stand-to-ear-source-file {}: line {} has {} fields, expected \
                 frequency_hz,real_rayl,imag_rayl",
                path.display(),
                idx + 1,
                fields.len()
            ));
        }
        let value = |what: &str, text: &str| -> Result<f64, String> {
            text.parse::<f64>().map_err(|_| {
                format!(
                    "--stand-to-ear-source-file {}: line {}: {what} '{text}' is not a number",
                    path.display(),
                    idx + 1
                )
            })
        };
        knots.push(abras_core::stand_to_ear::SourceZPoint {
            f_hz: value("frequency", fields[0])?,
            re_rayl: value("real impedance", fields[1])?,
            im_rayl: value("imaginary impedance", fields[2])?,
        });
    }
    Ok(knots)
}

/// Resolve the `--stand-to-ear*` flags into a validated core config.
///
/// A measured-source curve is read only when the source model names it, and a
/// file without that model is refused rather than silently ignored.
fn stand_to_ear_config(cli: &Cli) -> Result<abras_core::stand_to_ear::StandToEarCfg, String> {
    use abras_core::stand_to_ear::{SourceModel, StandToEarCfg};
    // The core validates the same range on `StandToEarCfg`, but its error names
    // `stand-to-ear.canal_mm`; check here so the message names the flag the
    // caller typed.
    if !cli.stand_to_ear_canal_mm.is_finite()
        || !(abras_core::stand_to_ear::CANAL_MIN_MM..=abras_core::stand_to_ear::CANAL_MAX_MM)
            .contains(&cli.stand_to_ear_canal_mm)
    {
        return Err(format!(
            "--stand-to-ear-canal-mm must be in {}..={} mm, got {}",
            abras_core::stand_to_ear::CANAL_MIN_MM,
            abras_core::stand_to_ear::CANAL_MAX_MM,
            cli.stand_to_ear_canal_mm
        ));
    }
    let mut cfg = StandToEarCfg {
        mode: cli.stand_to_ear,
        canal_mm: cli.stand_to_ear_canal_mm,
        probe_depth_mm: cli.stand_to_ear_probe_mm,
        source: cli.stand_to_ear_source.clone(),
    };
    match (&cli.stand_to_ear_source, &cli.stand_to_ear_source_file) {
        (SourceModel::Measured(_), Some(path)) => {
            cfg.source = SourceModel::Measured(read_source_impedance_file(path)?);
        }
        (SourceModel::Measured(_), None) => {
            return Err(
                "--stand-to-ear-source measured needs --stand-to-ear-source-file <knots.csv>"
                    .to_string(),
            );
        }
        (_, Some(_)) => {
            return Err(
                "--stand-to-ear-source-file is only read with --stand-to-ear-source measured"
                    .to_string(),
            );
        }
        _ => {}
    }
    cfg.validate()?;
    Ok(cfg)
}

/// `--hptf-bake` reads a measured SOFA set and an operator-supplied curve; it
/// neither synthesizes a head nor accepts a run without one.
fn validate_hptf_bake(cli: &Cli) -> Result<(), String> {
    if cli.sofa.is_none() {
        return Err(
            "--hptf-bake needs --sofa: the measured SOFA set is the bake input".to_string(),
        );
    }
    if cli.head_mesh.is_some() {
        return Err(
            "--hptf-bake reads the measured --sofa set; --head-mesh is not used by this \
             bake (run --sofa-out to synthesize a measured set from a mesh)"
                .to_string(),
        );
    }
    if cli.target_base.is_some() && cli.target_preset.is_none() {
        return Err(
            "--target-base supplies the baseline curve for --target-preset; name the \
             recipe with --target-preset (or use --downstream-eq)"
                .to_string(),
        );
    }
    if cli.df_target.is_none() && cli.target_preset.is_none() {
        return Err(
            "--hptf-bake needs a target curve: pass --df-target <knots.csv> for an \
             explicit curve, or --target-preset <flat|harman-2018|beta-2024|kb5000-7> \
             for a catalogue recipe"
                .to_string(),
        );
    }
    if let Some(name) = cli.target_preset.as_deref()
        && hptf_target::target_preset(name).is_none()
    {
        return Err(format!(
            "unknown target preset '{name}' (expected one of: {})",
            hptf_target::target_preset_keys().join(", ")
        ));
    }
    stand_to_ear_config(cli)?;
    Ok(())
}

/// Read one `frequency_hz,level_db` knot file through the core validator.
fn read_knot_file(path: &Path, flag: &str) -> Result<Vec<(f64, f64)>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{flag}: cannot read {}: {e}", path.display()))?;
    abras_core::hptf_target::parse_target_curve(&text)
        .map_err(|e| format!("{flag} {}: {e}", path.display()))
}

/// Resolve the target curve the bake consumes.
///
/// `--df-target` alone is handed to the bake unchanged (the pre-catalogue
/// path, bit-identical). Naming a family or any trim evaluates the
/// parameterized target on the bake's QP grid. A `--target-preset` resolves its
/// baseline (embedded for `flat`, `--target-base` for the rest) and applies the
/// same overrides; a recipe's own values fill only the fields the command line
/// did not name.
fn resolve_bake_target(cli: &Cli) -> Result<Vec<(f64, f64)>, String> {
    let overrides = TargetOverrides {
        family: cli.target_family,
        bass_db: cli.target_bass,
        mid_db: cli.target_mid,
        tilt_db: cli.target_tilt,
    };
    let probe = Regime2Config::new(Vec::new());
    let grid = hptf_target::log_grid(probe.f_min_hz, probe.f_max_hz, probe.bins_per_octave);
    if let Some(path) = &cli.df_target {
        let baseline = read_knot_file(path, "--df-target")?;
        if overrides.is_noop() {
            return Ok(baseline);
        }
        return Ok(TargetSpec::from_baseline(baseline, overrides).evaluate_knots(&grid));
    }
    let name = cli
        .target_preset
        .as_deref()
        .ok_or_else(|| "--hptf-bake needs --df-target or --target-preset".to_string())?;
    let preset = hptf_target::target_preset(name).ok_or_else(|| {
        format!(
            "unknown target preset '{name}' (expected one of: {})",
            hptf_target::target_preset_keys().join(", ")
        )
    })?;
    let supplied = match &cli.target_base {
        Some(path) => Some(read_knot_file(path, "--target-base")?),
        None => None,
    };
    let spec = TargetSpec::from_preset(preset, supplied.as_deref(), overrides)
        .map_err(|e| e.to_string())?;
    Ok(spec.evaluate_knots(&grid))
}

/// The `Regime2Config` the command line names.
fn hptf_bake_config(cli: &Cli) -> Result<Regime2Config, String> {
    let target = resolve_bake_target(cli)?;
    let mut cfg = Regime2Config::new(target).with_fec(cli.fec_prior);
    cfg.fec_uncertainty = matches!(cli.fec_uncertainty, FecUncertaintyArg::Auto);
    cfg.regularize = cli.regularize.mode();
    cfg.canal_gain_db = cli.canal_gain_db;
    // H13/N5: `flat` is the pre-wiring path (`target_policy: None`, no float
    // op in the bake); `iso226` validates the phon pair here so an
    // out-of-range level is a typed refusal before any file is read.
    cfg.target_policy = match cli.target_policy {
        TargetPolicyArg::Flat => None,
        TargetPolicyArg::Iso226 => Some(
            HptfTargetPolicy::new(
                TargetBasis::FlatDiffuseField,
                cli.iso226_playback_phon,
                cli.iso226_reference_phon,
            )
            .map_err(|e| format!("--target-policy iso226: {e}"))?,
        ),
    };
    if let Some(path) = &cli.sigma_r {
        cfg.sigma_r_db = Some(read_knot_file(path, "--sigma-r")?);
    }
    Ok(cfg)
}

/// Run the bake and return the playback-ready set plus its report.
///
/// Since H4a `bake_regime2_headphone_correction` folds
/// `10^(preamp_db/20)` into the returned set exactly once; the written file is
/// this set unchanged. [`unity_gain_set`] reconstructs the pre-fold bake for
/// the A/B artifacts and the error metrics.
fn bake_hptf_pair(
    set: &SimpleFreeFieldHrir,
    cfg: &Regime2Config,
) -> Result<(SimpleFreeFieldHrir, Regime2Report), String> {
    abras_core::sofa::bake_regime2_headphone_correction(set, cfg)
        .map_err(|e| format!("Regime-2 bake failed: {e}"))
}

/// The unity-gain bake: the input convolved with the report's unity correction
/// FIR, exactly as the core does before its preamp fold (the same FFT length,
/// padding, spectra and per-direction products, so the result is the pre-fold
/// bake bit-for-bit). The caller proves it against the core output:
/// `unity.ir[i] * 10^(preamp_db/20) == core_out.ir[i]` for every sample.
fn unity_gain_set(
    set: &SimpleFreeFieldHrir,
    report: &Regime2Report,
) -> Result<SimpleFreeFieldHrir, String> {
    if !report.enabled || report.correction_ir.is_empty() {
        return Ok(set.clone());
    }
    let taps = &report.correction_ir;
    let n_out = set.n + taps.len() - 1;
    let n_conv = n_out.next_power_of_two();
    let plan = FftPlan::new(n_conv);
    let n_bins = n_conv / 2 + 1;
    let mut corr_padded = vec![0.0_f64; n_conv];
    corr_padded[..taps.len()].copy_from_slice(taps);
    let mut corr_scratch = vec![Complex::ZERO; n_conv];
    let mut corr_spectrum = vec![Complex::ZERO; n_bins];
    plan.rfft(&corr_padded, &mut corr_scratch, &mut corr_spectrum);
    let mut out = set.clone();
    out.n = n_out;
    out.ir = vec![0.0_f64; set.m * set.r * n_out];
    for m in 0..set.m {
        for r in 0..set.r {
            let hrir = set
                .response(m, r)
                .ok_or_else(|| format!("measurement {m} receiver {r} is out of bounds"))?;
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
            let start = (m * set.r + r) * n_out;
            out.ir[start..start + n_out].copy_from_slice(&full[..n_out]);
        }
    }
    out.validate().map_err(|e| e.to_string())?;
    Ok(out)
}

/// Stable sidecar spelling of the coupling prior.
fn fec_prior_label(fec: FecPrior) -> &'static str {
    match fec {
        FecPrior::OpenBack => "open",
        FecPrior::ClosedBack => "closed",
        FecPrior::Iem711(_) => "iem",
    }
}

/// Stable sidecar spelling of the knee policy (the `--regularize` vocabulary).
fn regularize_label(mode: RegularizeMode) -> &'static str {
    match mode {
        RegularizeMode::Auto => "auto",
        RegularizeMode::On => "on",
        RegularizeMode::Off => "off",
    }
}

/// `<stem>.hptf.sofa` / `<stem>.hptf.json` beside the input set.
fn hptf_output_paths(input: &Path) -> (PathBuf, PathBuf) {
    let dir = input.parent().unwrap_or_else(|| Path::new(""));
    let stem = input
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("head");
    (
        dir.join(format!("{stem}.hptf.sofa")),
        dir.join(format!("{stem}.hptf.json")),
    )
}

// ---------------------------------------------------------------------------
// `--headphone`: standalone HyprEQ bake from a public measurement export
// ---------------------------------------------------------------------------

/// Directories searched for a bare `--headphone <MODEL>` name, in order.
///
/// A public headphone measurement is operator data, not a render asset, so it
/// lives in the data/cache tree rather than beside an input file.
/// `ABRAS_HEADPHONE_MEASUREMENTS` is a platform-separated list of directories
/// searched first; the XDG data and cache directories follow.
fn headphone_model_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(list) = std::env::var_os("ABRAS_HEADPHONE_MEASUREMENTS") {
        roots.extend(std::env::split_paths(&list).filter(|path| !path.as_os_str().is_empty()));
    }
    match std::env::var_os("XDG_DATA_HOME") {
        Some(dir) => roots.push(PathBuf::from(dir).join("abras/headphones")),
        None => {
            if let Some(home) = std::env::var_os("HOME") {
                roots.push(PathBuf::from(home).join(".local/share/abras/headphones"));
            }
        }
    }
    match std::env::var_os("XDG_CACHE_HOME") {
        Some(dir) => roots.push(PathBuf::from(dir).join("abras/headphones")),
        None => {
            if let Some(home) = std::env::var_os("HOME") {
                roots.push(PathBuf::from(home).join(".cache/abras/headphones"));
            }
        }
    }
    roots
}

/// Resolve `--headphone <MODEL>`: an existing path is used directly, otherwise
/// the name (with `.csv`, `.tsv` or `.txt` appended) is looked up under
/// `roots` in order. Absence is a refusal that names the model and what was
/// searched, not a silent empty ensemble.
fn resolve_headphone_model(model: &str, roots: &[PathBuf]) -> Result<PathBuf, String> {
    let direct = Path::new(model);
    if direct.is_file() {
        return Ok(direct.to_path_buf());
    }
    let mut searched: Vec<PathBuf> = Vec::new();
    for root in roots {
        for name in [
            model.to_string(),
            format!("{model}.csv"),
            format!("{model}.tsv"),
            format!("{model}.txt"),
        ] {
            let candidate = root.join(name);
            if candidate.is_file() {
                return Ok(candidate);
            }
            searched.push(candidate);
        }
    }
    let where_ = if searched.is_empty() {
        "no search directory is configured (set ABRAS_HEADPHONE_MEASUREMENTS)".to_string()
    } else {
        let shown: Vec<String> = searched
            .iter()
            .take(4)
            .map(|path| path.display().to_string())
            .collect();
        format!(
            "searched {} candidate paths, first: {}; set ABRAS_HEADPHONE_MEASUREMENTS to add a \
             search directory",
            searched.len(),
            shown.join(", ")
        )
    };
    Err(format!(
        "--headphone: no measurement file for model '{model}'; {where_}"
    ))
}

/// Parse a headphone measurement export.
///
/// AutoEq / Oratory1990 CSVs carry a header (`frequency,raw`, quoted variants
/// included); Squiglink's export is headerless. The first non-comment line
/// decides the owner: a non-numeric first cell is a header, so the CSV parser
/// reads it; a numeric first cell is data, so the Squiglink parser reads it
/// (the CSV parser would otherwise consume the first measurement row as a
/// header and silently drop a frequency point).
fn parse_headphone_measurements(text: &str) -> Result<MeasurementEnsemble, String> {
    let first = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with('*'));
    let header_like = first.is_some_and(|line| {
        let cell = line
            .split([',', ';'])
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches('"')
            .trim_matches('\'');
        cell.parse::<f64>().is_err()
    });
    if header_like {
        return match hptf_ensemble::parse_measurement_ensemble_csv(text) {
            Ok(parsed) => Ok(parsed),
            Err(csv_error) => hptf_ensemble::parse_squiglink_tsv(text).map_err(|tsv_error| {
                format!(
                    "--headphone: the model export is neither an AutoEq/Oratory1990 CSV \
                     ({csv_error:?}) nor a Squiglink TSV ({tsv_error:?})"
                )
            }),
        };
    }
    hptf_ensemble::parse_squiglink_tsv(text)
        .map_err(|error| format!("--headphone: the model export is not a Squiglink TSV: {error:?}"))
}

/// Collapse the model's measurement curves onto the bake's own fit grid.
///
/// Every curve is resampled with PCHIP and smoothed with the HyprEQ CLI's
/// 1/6-octave kernel before the collapse; the returned statistics carry both
/// the design curve (`safe_db`) and the cross-placement spread
/// (`sigma_r_db`), which is the bake's `sigma_r(f)` noise model.
fn headphone_ensemble_stats(
    model: &MeasurementEnsemble,
    mode: EnsembleMode,
) -> Result<EnsembleStats, String> {
    let curves: Vec<Vec<(f64, f64)>> = (0..model.count())
        .filter_map(|index| model.curve_points(index))
        .collect();
    if curves.is_empty() {
        return Err("--headphone: the model export holds no measurement curve".to_string());
    }
    let probe = Regime2Config::new(Vec::new());
    let grid = hptf_target::log_grid(probe.f_min_hz, probe.f_max_hz, probe.bins_per_octave);
    hptf_ensemble::analyze_ensemble_with(&curves, &grid, Some(1.0 / 6.0), mode)
        .ok_or_else(|| "--headphone: the model curves share no usable frequency range".to_string())
}

/// A one-direction, two-receiver set whose diffuse field is the collapsed model
/// curve: exactly the measurement the Regime-2 bake fits against. The
/// correction the bake reports is therefore the HyprEQ filter for the model,
/// and the action convolves that one FIR into the listener's HRIR set.
fn headphone_model_set(
    stats: &EnsembleStats,
    sample_rate_hz: f64,
) -> Result<SimpleFreeFieldHrir, String> {
    let knots: Vec<(f64, f64)> = stats
        .f_hz
        .iter()
        .copied()
        .zip(stats.safe_db.iter().copied())
        .collect();
    if knots.len() < 2 {
        return Err("--headphone: the model grid has fewer than two bins".to_string());
    }
    let ir = abras_core::sofa::Regime2IrConfig::default();
    let fir = abras_core::hptf::global_fit::synthesize_minimum_phase_fir(
        &knots,
        sample_rate_hz,
        ir.n_fft,
        ir.n_taps,
        ir.n_tail,
        ir.headroom_db,
        ir.kaiser_beta,
    )
    .map_err(|e| format!("--headphone: cannot synthesize the model response: {e:?}"))?;
    // The same undo the core bake applies: the synthesized FIR carries the
    // preamp scalar, and the fit removes any constant offset through its own
    // reference, so the model set must carry the curve itself.
    let mut hrir = fir.ir;
    if fir.preamp_db != 0.0 {
        let undo = 10.0_f64.powf(-fir.preamp_db / 20.0);
        for x in &mut hrir {
            *x *= undo;
        }
    }
    let n = hrir.len();
    let mut stereo = Vec::with_capacity(2 * n);
    stereo.extend_from_slice(&hrir);
    stereo.extend_from_slice(&hrir);
    Ok(SimpleFreeFieldHrir {
        metadata: abras_core::sofa::SofaMetadata::default(),
        m: 1,
        r: 2,
        n,
        sampling_rate_hz: sample_rate_hz,
        ir: stereo,
        delay_samples: vec![0.0; 2],
        source_position: vec![[0.0, 0.0, 1.0]],
        receiver_position: vec![[-0.09, 0.0, 0.0], [0.09, 0.0, 0.0]],
        listener_position: vec![[0.0, 0.0, 0.0]],
        listener_view: vec![[1.0, 0.0, 0.0]],
        listener_up: vec![[0.0, 0.0, 1.0]],
        source_view: None,
        source_up: None,
        emitter_position: None,
        position_metadata: abras_core::sofa::PositionMetadata::default(),
        normalization: None,
    })
}

/// `ABRAS_SABOTAGE_HEADPHONE_IGNORE_MODEL=1|true`: drop the model ensemble's
/// `sigma_r(f)` from the fit, restoring the 0.6 dB single-measurement default.
/// Debug/test builds only: the release build compiles the false twin, so the
/// name never enters a shipped binary.
#[cfg(any(test, debug_assertions))]
fn headphone_ignore_model_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_HEADPHONE_IGNORE_MODEL")
}

#[cfg(not(any(test, debug_assertions)))]
fn headphone_ignore_model_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HEADPHONE_FLAT_MODEL=1|true`: collapse the model curve to
/// 0 dB before the fit, so the correction follows only the target. Debug/test
/// builds only (same gate as above).
#[cfg(any(test, debug_assertions))]
fn headphone_flat_model_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_HEADPHONE_FLAT_MODEL")
}

#[cfg(not(any(test, debug_assertions)))]
fn headphone_flat_model_sabotage() -> bool {
    false
}

/// `--headphone` reads a measured SOFA set and an operator-supplied target; it
/// neither synthesizes a head nor accepts a run without one.
fn validate_headphone(cli: &Cli) -> Result<(), String> {
    if cli.sofa.is_none() {
        return Err(
            "--headphone needs --sofa: the measured SOFA set the filter is baked into".to_string(),
        );
    }
    if cli.head_mesh.is_some() {
        return Err(
            "--headphone reads the measured --sofa set; --head-mesh is not used by this \
             action (run --sofa-out to synthesize a measured set from a mesh)"
                .to_string(),
        );
    }
    // clap's `requires = "hptf_bake"` cannot refuse these here: `--hptf-bake`
    // conflicts with `--headphone` in the `mode_verb` group, and clap treats a
    // requirement that conflicts with a present argument as satisfied. Refuse
    // them explicitly so a `--hptf-bake` input is never silently ignored.
    if cli.sigma_r.is_some() {
        return Err(
            "--headphone takes sigma_r(f) from the model ensemble; --sigma-r is a \
             --hptf-bake input"
                .to_string(),
        );
    }
    if cli.hptf_ab_dir.is_some() {
        return Err(
            "--headphone writes the baked set only, no A/B artifacts; --hptf-ab-dir is a \
             --hptf-bake input"
                .to_string(),
        );
    }
    if cli.peq_out.is_some() || cli.peq_bank_out.is_some() {
        return Err(
            "--headphone writes the baked SOFA and its sidecar only; --peq-out and \
             --peq-bank-out are --hptf-bake inputs"
                .to_string(),
        );
    }
    if !matches!(cli.stand_to_ear, abras_core::stand_to_ear::CaptureMode::Off) {
        return Err(
            "--headphone bakes into the set at the measured capture reference; \
             --stand-to-ear is a --hptf-bake input"
                .to_string(),
        );
    }
    if cli.target_base.is_some() && cli.target_preset.is_none() {
        return Err(
            "--target-base supplies the baseline curve for --target-preset; name the recipe \
             with --target-preset"
                .to_string(),
        );
    }
    if cli.df_target.is_none() && cli.target_preset.is_none() {
        return Err(
            "--headphone needs a target curve: pass --df-target <knots.csv> for an explicit \
             curve, or --target-preset <flat|harman-2018|beta-2024|kb5000-7> for a catalogue \
             recipe"
                .to_string(),
        );
    }
    if let Some(name) = cli.target_preset.as_deref()
        && hptf_target::target_preset(name).is_none()
    {
        return Err(format!(
            "unknown target preset '{name}' (expected one of: {})",
            hptf_target::target_preset_keys().join(", ")
        ));
    }
    Ok(())
}

/// The `Regime2Config` for a `--headphone` run: the `--hptf-bake` knobs plus
/// the model's own `sigma_r(f)` (unless the ignore-model sabotage removed it).
fn headphone_bake_config(
    cli: &Cli,
    sigma_r_db: Option<Vec<(f64, f64)>>,
) -> Result<Regime2Config, String> {
    let mut cfg = hptf_bake_config(cli)?;
    cfg.sigma_r_db = sigma_r_db;
    Ok(cfg)
}

/// `<stem>.headphone.sofa` / `<stem>.headphone.json` beside the input set.
fn headphone_output_paths(input: &Path) -> (PathBuf, PathBuf) {
    let dir = input.parent().unwrap_or_else(|| Path::new(""));
    let stem = input
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("head");
    (
        dir.join(format!("{stem}.headphone.sofa")),
        dir.join(format!("{stem}.headphone.json")),
    )
}

/// The `.headphone.json` sidecar: the `--hptf-bake` provenance block plus the
/// model identity and the ensemble statistics that supplied the design curve
/// and `sigma_r(f)`.
#[allow(clippy::too_many_arguments)]
fn headphone_sidecar_value(
    cli: &Cli,
    model_name: &str,
    model_path: &Path,
    curves: usize,
    mode: EnsembleMode,
    stats: &EnsembleStats,
    cfg: &Regime2Config,
    input: &Path,
    staged_sofa: &Path,
    final_sofa: &Path,
    report: &Regime2Report,
) -> Result<serde_json::Value, String> {
    let mut sidecar = hptf_sidecar_value(
        cli,
        input,
        staged_sofa,
        final_sofa,
        report,
        &None,
        cfg,
        &abras_core::stand_to_ear::StandToEarCfg::default(),
    )?;
    let sidecar_dir = absolute_dir(
        final_sofa
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    );
    sidecar["schema"] = serde_json::json!("abras-headphone-bake/1");
    sidecar["model"] = serde_json::json!({
        "name": model_name,
        "path": profile::write_path(&sidecar_dir, model_path),
        "sha256": sha256_file(model_path)?,
        "curves": curves,
        "ensemble": {
            "mode": mode.as_str(),
            "smoothing_octaves": 1.0 / 6.0,
            "bins": stats.f_hz.len(),
            "f_min_hz": stats.f_hz.first().copied(),
            "f_max_hz": stats.f_hz.last().copied(),
            "sigma_r_knots": stats.sigma_r_knots(),
        },
    });
    // `--hptf-bake` names an operator `--sigma-r` file; here the noise model is
    // the ensemble spread, or the 0.6 dB default when the ignore-model leg ran.
    sidecar["sigma_r"] = match &cfg.sigma_r_db {
        Some(knots) => serde_json::json!({ "source": "model", "knots": knots }),
        None => serde_json::json!({ "source": "default-0.6-db", "knots": null }),
    };
    Ok(sidecar)
}

/// Run `--headphone <MODEL>`: resolve and parse the public measurement export,
/// fit the HyprEQ correction against it with the existing Regime-2 bake, then
/// convolve that one FIR into every direction of the measured HRIR set.
///
/// Both outputs are written under temporary names and renamed only after both
/// writes succeed, so a failure cannot leave a SOFA with no sidecar (or a
/// sidecar describing a file that was not written).
fn headphone_action(cli: &Cli, model: &str) -> Result<HeadphoneExport, String> {
    validate_headphone(cli)?;
    let model_path = resolve_headphone_model(model, &headphone_model_roots())?;
    let text = std::fs::read_to_string(&model_path)
        .map_err(|e| format!("--headphone: cannot read {}: {e}", model_path.display()))?;
    let parsed = parse_headphone_measurements(&text)?;
    let mut stats = headphone_ensemble_stats(&parsed, cli.headphone_ensemble)?;
    if headphone_flat_model_sabotage() {
        stats.safe_db.fill(0.0);
    }
    let sigma_r_db = if headphone_ignore_model_sabotage() {
        None
    } else {
        let knots = stats.sigma_r_knots();
        if knots.is_empty() {
            return Err(
                "--headphone: the model ensemble has no finite sigma_r(f) spread".to_string(),
            );
        }
        Some(knots)
    };
    let input = cli
        .sofa
        .clone()
        .ok_or_else(|| "--headphone needs --sofa".to_string())?;
    let set = abras_core::sofa::read_sofa_file(&input)
        .map_err(|e| format!("cannot read SOFA {}: {e}", input.display()))?;
    let model_set = headphone_model_set(&stats, set.sampling_rate_hz)?;
    let cfg = headphone_bake_config(cli, sigma_r_db)?;
    let (_model_out, report) = bake_hptf_pair(&model_set, &cfg)?;
    if !report.enabled || report.correction_ir.is_empty() {
        return Err("--headphone: the Regime-2 bake produced no correction".to_string());
    }
    // One filter, every direction and receiver: the same convolution the core
    // bake applies, with its preamp folded in exactly once.
    let mut written = unity_gain_set(&set, &report)?;
    if report.preamp_db != 0.0 {
        let fold = 10.0_f64.powf(report.preamp_db / 20.0);
        for sample in &mut written.ir {
            *sample *= fold;
        }
    }
    written.validate().map_err(|e| e.to_string())?;
    let (sofa_path, sidecar_path) = headphone_output_paths(&input);
    let stamp = std::process::id();
    let tmp_for = |path: &Path| -> PathBuf {
        let name = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("headphone");
        path.with_file_name(format!(".{name}.{stamp}.tmp"))
    };
    let sofa_tmp = tmp_for(&sofa_path);
    let json_tmp = tmp_for(&sidecar_path);
    let staged = (|| -> Result<(), String> {
        abras_core::sofa::write_sofa_file(&sofa_tmp, &written)
            .map_err(|e| format!("cannot write {}: {e}", sofa_tmp.display()))?;
        let sidecar = headphone_sidecar_value(
            cli,
            model,
            &model_path,
            parsed.count(),
            cli.headphone_ensemble,
            &stats,
            &cfg,
            &input,
            &sofa_tmp,
            &sofa_path,
            &report,
        )?;
        let json = serde_json::to_vec_pretty(&sidecar)
            .map_err(|e| format!("cannot encode the headphone sidecar: {e}"))?;
        std::fs::write(&json_tmp, json)
            .map_err(|e| format!("cannot write {}: {e}", json_tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = staged {
        let _ = std::fs::remove_file(&sofa_tmp);
        let _ = std::fs::remove_file(&json_tmp);
        return Err(e);
    }
    publish_staged_pair(
        StagedPublish {
            what: "SOFA",
            staged: &sofa_tmp,
            dest: &sofa_path,
        },
        StagedPublish {
            what: "the sidecar",
            staged: &json_tmp,
            dest: &sidecar_path,
        },
    )?;
    Ok(HeadphoneExport {
        sofa: sofa_path,
        sidecar: sidecar_path,
        model: model_path,
        curves: parsed.count(),
        sigma_knots: stats.sigma_r_knots().len(),
        report,
    })
}

// ---------------------------------------------------------------------------
// `--hptf-sweep`: recorded exponential-sweep HpTF measurement
// ---------------------------------------------------------------------------

/// A decoded WAV: its sample rate and one sample vector per channel.
struct SweepWav {
    rate_hz: u32,
    channels: Vec<Vec<f64>>,
}

/// Decode a WAV into `f64` channel vectors.
///
/// The header parse is the core's [`abras_core::wav::read_info_file`], so the
/// CLI and the WAV writers agree on what a WAV is. Samples are scaled by the
/// full container width; a `WAVE_FORMAT_EXTENSIBLE` valid-bits narrowing is
/// ignored, which scales the recording and the reference by the same constant
/// and therefore cancels in the normalized HpTF.
fn read_sweep_wav(path: &Path, what: &str) -> Result<SweepWav, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("{what}: cannot open {}: {e}", path.display()))?;
    let (info, data_offset) = abras_core::wav::read_info_file(&mut file)
        .map_err(|e| format!("{what}: cannot parse {}: {e}", path.display()))?;
    let width = (info.bits / 8) as usize;
    if width == 0 || info.channels == 0 || info.rate == 0 {
        return Err(format!(
            "{what}: {} declares a zero sample width, channel count or rate",
            path.display()
        ));
    }
    let frame_bytes = width * info.channels as usize;
    let frames = info.data_len as usize / frame_bytes;
    if frames == 0 {
        return Err(format!(
            "{what}: {} holds no complete sample frame",
            path.display()
        ));
    }
    let mut raw = vec![0u8; frames * frame_bytes];
    file.seek(SeekFrom::Start(data_offset))
        .and_then(|_| file.read_exact(&mut raw))
        .map_err(|e| format!("{what}: cannot read {}: {e}", path.display()))?;

    let mut channels = vec![Vec::with_capacity(frames); info.channels as usize];
    for frame in 0..frames {
        for (index, channel) in channels.iter_mut().enumerate() {
            let at = frame * frame_bytes + index * width;
            let sample =
                decode_sweep_sample(&raw[at..at + width], info.bits, info.float).map_err(|e| {
                    format!(
                        "{what}: {} frame {frame} channel {index}: {e}",
                        path.display()
                    )
                })?;
            channel.push(sample);
        }
    }
    Ok(SweepWav {
        rate_hz: info.rate,
        channels,
    })
}

/// Decode one little-endian WAV sample (integer PCM or IEEE float) to `f64`.
fn decode_sweep_sample(bytes: &[u8], bits: u32, float: bool) -> Result<f64, String> {
    let value = if float {
        match bits {
            32 => f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
            64 => f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
            other => return Err(format!("unsupported float sample width {other} bits")),
        }
    } else {
        match bits {
            // 8-bit PCM is unsigned with a 128 offset.
            8 => (f64::from(bytes[0]) - 128.0) / 128.0,
            16 => f64::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32_768.0,
            24 => {
                f64::from(i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8) / 8_388_608.0
            }
            32 => {
                f64::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                    / 2_147_483_648.0
            }
            other => return Err(format!("unsupported integer sample width {other} bits")),
        }
    };
    if !value.is_finite() {
        return Err("sample is not finite".to_string());
    }
    Ok(value)
}

/// `ABRAS_SABOTAGE_HPTF_SWEEP_DECONV=1|true` replaces the Farina inverse
/// filter with the forward sweep, which detunes the deconvolution. The
/// round-trip test asserts the recovered IR peak and magnitude, so it goes red
/// with the switch set and green unset. Test-only: the environment is read
/// only in test builds, so a shipped binary never consults the switch.
fn hptf_sweep_deconv_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_HPTF_SWEEP_DECONV"))
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Build the deconvolution kernel from the selected source.
///
/// `reference` is the captured excitation when `--hptf-sweep-ref` was given.
/// `sabotage` is passed explicitly so the switch can be exercised without
/// mutating the process environment.
fn hptf_sweep_inverse(
    spec: &abras_core::hptf::measurement::SweepSpec,
    reference: Option<&[f64]>,
    sabotage: bool,
) -> Result<Vec<f64>, String> {
    if sabotage {
        // Sabotage: deconvolve with the forward sweep instead of its inverse.
        // `process_measurement` still succeeds, so the round-trip assertions
        // on the recovered IR and magnitude are what turn red.
        return spec
            .exponential_sweep()
            .map_err(|e| format!("--hptf-sweep: cannot generate the forward sweep: {e}"));
    }
    match reference {
        Some(sweep) => spec.inverse_filter_from_sweep(sweep),
        None => spec.inverse_filter(),
    }
    .map_err(|e| format!("--hptf-sweep: cannot build the Farina inverse filter: {e}"))
}

/// One ear's measured summary, printed and recorded in the sidecar.
#[derive(Debug)]
struct HptfSweepEar {
    receiver: &'static str,
    peak_index: usize,
    bulk_delay_samples: usize,
    impulse_peak: f64,
    magnitude_min_db: f64,
    magnitude_max_db: f64,
}

/// What `--hptf-sweep` wrote, printed after the measurement.
#[derive(Debug)]
struct HptfSweepExport {
    sofa: PathBuf,
    sidecar: PathBuf,
    sample_rate_hz: f64,
    sweep_source: &'static str,
    sweep_samples: usize,
    ir_length: usize,
    ears: Vec<HptfSweepEar>,
}

impl HptfSweepExport {
    fn print(&self, json: bool) {
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "hptf_sofa": self.sofa.display().to_string(),
                    "hptf_sidecar": self.sidecar.display().to_string(),
                    "sweep_source": self.sweep_source,
                    "sweep_samples": self.sweep_samples,
                    "sample_rate_hz": self.sample_rate_hz,
                    "ir_length": self.ir_length,
                    "ears": self.ears.iter().map(|ear| serde_json::json!({
                        "receiver": ear.receiver,
                        "peak_index": ear.peak_index,
                        "bulk_delay_samples": ear.bulk_delay_samples,
                        "impulse_peak": ear.impulse_peak,
                        "magnitude_min_db": ear.magnitude_min_db,
                        "magnitude_max_db": ear.magnitude_max_db,
                    })).collect::<Vec<_>>(),
                })
            );
            return;
        }
        println!("HpTF sweep: {}", self.sofa.display());
        println!("  sidecar:    {}", self.sidecar.display());
        println!(
            "  sweep:      {} ({} samples at {:.0} Hz)",
            self.sweep_source, self.sweep_samples, self.sample_rate_hz
        );
        println!("  IR:         {} samples per ear", self.ir_length);
        for ear in &self.ears {
            println!(
                "  {:<5} peak {} (bulk delay {}), magnitude {:+.2}..{:+.2} dB",
                ear.receiver,
                ear.peak_index,
                ear.bulk_delay_samples,
                ear.magnitude_min_db,
                ear.magnitude_max_db
            );
        }
    }
}

/// Run `--hptf-sweep`: decode the recorded sweep, deconvolve each ear, and
/// stage the measured SOFA plus its sidecar. Both files are written under
/// temporary names and renamed only after both writes succeed, so a failure
/// cannot leave a SOFA with no sidecar (or a sidecar for an unwritten file).
/// Name the measurement flag a core `MeasurementConfig` check would otherwise
/// report as an internal field (`fft_size`, `ir_length`, `pre_roll`,
/// `smoothing_octaves`) after the recording WAV has already been read.
fn validate_hptf_measurement_flags(cli: &Cli) -> Result<(), String> {
    if !cli.hptf_smoothing_octaves.is_finite() || cli.hptf_smoothing_octaves <= 0.0 {
        return Err(format!(
            "--hptf-smoothing-octaves must be finite and > 0, got {}",
            cli.hptf_smoothing_octaves
        ));
    }
    if !cli.hptf_fft_size.is_power_of_two() || cli.hptf_fft_size < 256 {
        return Err(format!(
            "--hptf-fft-size must be a power of two >= 256, got {}",
            cli.hptf_fft_size
        ));
    }
    if cli.hptf_ir_length == 0 || cli.hptf_ir_length > cli.hptf_fft_size {
        return Err(format!(
            "--hptf-ir-length must be in 1..={} (the --hptf-fft-size), got {}",
            cli.hptf_fft_size, cli.hptf_ir_length
        ));
    }
    if cli.hptf_pre_roll >= cli.hptf_ir_length {
        return Err(format!(
            "--hptf-pre-roll must be smaller than --hptf-ir-length ({}), got {}",
            cli.hptf_ir_length, cli.hptf_pre_roll
        ));
    }
    Ok(())
}

fn hptf_sweep_action(cli: &Cli) -> Result<HptfSweepExport, String> {
    use abras_core::hptf::measurement::{
        HptfMeasurement, MeasurementConfig, SweepSpec, process_measurement,
    };

    validate_hptf_measurement_flags(cli)?;

    let recording_path = cli
        .hptf_sweep
        .as_deref()
        .ok_or_else(|| "--hptf-sweep needs a measurement WAV".to_string())?;
    let recording = read_sweep_wav(recording_path, "--hptf-sweep")?;
    if recording.channels.len() != 2 {
        return Err(format!(
            "--hptf-sweep: {} has {} channel(s); an HpTF set needs 2 (left and right ear)",
            recording_path.display(),
            recording.channels.len()
        ));
    }
    let sample_rate = f64::from(recording.rate_hz);
    let spec = SweepSpec {
        sample_rate,
        start_hz: cli.hptf_sweep_start_hz,
        end_hz: cli.hptf_sweep_end_hz,
        duration_s: cli.hptf_sweep_duration_s,
    };
    spec.validate()
        .map_err(|e| format!("--hptf-sweep: invalid sweep parameters: {e}"))?;
    let sweep_samples = spec
        .sample_count()
        .map_err(|e| format!("--hptf-sweep: {e}"))?;

    let reference = cli
        .hptf_sweep_ref
        .as_deref()
        .map(|path| -> Result<Vec<f64>, String> {
            let reference = read_sweep_wav(path, "--hptf-sweep-ref")?;
            if reference.rate_hz != recording.rate_hz {
                return Err(format!(
                    "--hptf-sweep-ref: {} is {} Hz but the measurement {} is {} Hz; the \
                     reference sweep and the recording must share a sample rate",
                    path.display(),
                    reference.rate_hz,
                    recording_path.display(),
                    recording.rate_hz
                ));
            }
            let samples = &reference.channels[0];
            if samples.len() != sweep_samples {
                return Err(format!(
                    "--hptf-sweep-ref: {} holds {} samples, but the sweep parameters ask for \
                     {} ({} Hz x {} s); pass the matching sweep or set --hptf-sweep-duration-s",
                    path.display(),
                    samples.len(),
                    sweep_samples,
                    recording.rate_hz,
                    cli.hptf_sweep_duration_s
                ));
            }
            Ok(samples.clone())
        })
        .transpose()?;

    let inverse = hptf_sweep_inverse(&spec, reference.as_deref(), hptf_sweep_deconv_sabotage())?;

    let config = MeasurementConfig {
        sample_rate,
        reference_freq_hz: cli.hptf_ref_freq_hz,
        smoothing_octaves: cli.hptf_smoothing_octaves,
        fft_size: cli.hptf_fft_size,
        ir_length: cli.hptf_ir_length,
        pre_roll: cli.hptf_pre_roll,
    };
    config
        .validate()
        .map_err(|e| format!("--hptf-sweep: invalid measurement configuration: {e}"))?;

    const RECEIVERS: [&str; 2] = ["left", "right"];
    let measured: Vec<HptfMeasurement> = recording
        .channels
        .iter()
        .enumerate()
        .map(|(index, channel)| {
            process_measurement(channel, &inverse, &config)
                .map_err(|e| format!("--hptf-sweep: {} ear: {e}", RECEIVERS[index]))
        })
        .collect::<Result<_, _>>()?;

    let ir_length = config.ir_length;
    let mut ir = Vec::with_capacity(RECEIVERS.len() * ir_length);
    for measurement in &measured {
        ir.extend_from_slice(&measurement.impulse_response);
    }
    let set = SimpleFreeFieldHrir {
        metadata: hptf_sweep_metadata(&spec, &config, reference.is_some()),
        m: 1,
        r: 2,
        n: ir_length,
        sampling_rate_hz: sample_rate,
        ir,
        delay_samples: vec![0.0; 2],
        source_position: vec![[0.0, 0.0, 1.0]],
        receiver_position: vec![[0.0, 0.0, 0.0]; 2],
        listener_position: vec![[0.0, 0.0, 0.0]],
        listener_view: vec![[1.0, 0.0, 0.0]],
        listener_up: vec![[0.0, 0.0, 1.0]],
        source_view: None,
        source_up: None,
        emitter_position: None,
        position_metadata: abras_core::sofa::PositionMetadata::default(),
        normalization: None,
    };
    set.validate()
        .map_err(|e| format!("--hptf-sweep: measured set is invalid: {e}"))?;

    let top_hz = (sample_rate * 0.5).min(20_000.0);
    let ears: Vec<HptfSweepEar> = measured
        .iter()
        .enumerate()
        .map(|(index, measurement)| {
            let in_band = measurement
                .freq_hz
                .iter()
                .zip(measurement.magnitude_db.iter())
                .filter(|(freq, _)| (20.0..=top_hz).contains(*freq))
                .map(|(_, db)| *db);
            let (mut min_db, mut max_db) = (f64::INFINITY, f64::NEG_INFINITY);
            for db in in_band {
                min_db = min_db.min(db);
                max_db = max_db.max(db);
            }
            HptfSweepEar {
                receiver: RECEIVERS[index],
                peak_index: measurement.peak_index,
                bulk_delay_samples: measurement.bulk_delay_samples,
                impulse_peak: measurement.impulse_response[config.pre_roll],
                magnitude_min_db: min_db,
                magnitude_max_db: max_db,
            }
        })
        .collect();

    let (sofa_path, sidecar_path) = match cli.hptf_sweep_out.as_deref() {
        Some(path) => (path.to_path_buf(), path.with_extension("json")),
        None => hptf_output_paths(recording_path),
    };
    let stamp = std::process::id();
    let tmp_for = |path: &Path| -> PathBuf {
        let name = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("hptf");
        path.with_file_name(format!(".{name}.{stamp}.tmp"))
    };
    let sofa_tmp = tmp_for(&sofa_path);
    let json_tmp = tmp_for(&sidecar_path);
    let staged = (|| -> Result<(), String> {
        abras_core::sofa::write_sofa_file(&sofa_tmp, &set)
            .map_err(|e| format!("cannot write {}: {e}", sofa_tmp.display()))?;
        let sidecar = hptf_sweep_sidecar_value(
            recording_path,
            &recording,
            cli.hptf_sweep_ref.as_deref(),
            &spec,
            &config,
            &ears,
            &sofa_path,
            &sofa_tmp,
        )?;
        let json = serde_json::to_vec_pretty(&sidecar)
            .map_err(|e| format!("cannot encode the HpTF sweep sidecar: {e}"))?;
        std::fs::write(&json_tmp, json)
            .map_err(|e| format!("cannot write {}: {e}", json_tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = staged {
        let _ = std::fs::remove_file(&sofa_tmp);
        let _ = std::fs::remove_file(&json_tmp);
        return Err(e);
    }
    publish_staged_pair(
        StagedPublish {
            what: "SOFA",
            staged: &sofa_tmp,
            dest: &sofa_path,
        },
        StagedPublish {
            what: "the sidecar",
            staged: &json_tmp,
            dest: &sidecar_path,
        },
    )?;
    Ok(HptfSweepExport {
        sofa: sofa_path,
        sidecar: sidecar_path,
        sample_rate_hz: sample_rate,
        sweep_source: if reference.is_some() {
            "reference"
        } else {
            "params"
        },
        sweep_samples,
        ir_length,
        ears,
    })
}

/// Provenance attributes for the measured set. The directions are the single
/// reference axis the HpTF was measured on; the data is measured, not
/// synthesized, and the absolute level is not calibrated.
fn hptf_sweep_metadata(
    spec: &abras_core::hptf::measurement::SweepSpec,
    config: &abras_core::hptf::measurement::MeasurementConfig,
    used_reference: bool,
) -> abras_core::sofa::SofaMetadata {
    abras_core::sofa::SofaMetadata {
        title: "abras HpTF sweep measurement (2 ears, 1 reference direction)".to_string(),
        database_name: "abras-hptf-sweep".to_string(),
        listener_short_name: "operator".to_string(),
        organization: "abras".to_string(),
        application_name: "abras".to_string(),
        application_version: env!("CARGO_PKG_VERSION").to_string(),
        comment: format!(
            "Farina exponential sweep {:.1}..{:.1} Hz, {:.3} s at {:.0} Hz; {} inverse filter; \
             magnitude normalized at {:.1} Hz with {:.4} octave smoothing; relative HpTF, no \
             coupler calibration",
            spec.start_hz,
            spec.end_hz,
            spec.duration_s,
            spec.sample_rate,
            if used_reference {
                "captured-reference"
            } else {
                "generated"
            },
            config.reference_freq_hz,
            config.smoothing_octaves
        ),
        history: format!(
            "measured by abras --hptf-sweep: deconvolution, peak alignment ({} pre-roll), \
             Kaiser tail taper, {}-bin FFT",
            config.pre_roll, config.fft_size
        ),
        ..Default::default()
    }
}

/// The `.hptf.json` sidecar: the sweep, the config, both input hashes and the
/// output hash, so a later run can say exactly what produced the SOFA.
#[allow(clippy::too_many_arguments)]
fn hptf_sweep_sidecar_value(
    recording: &Path,
    recording_wav: &SweepWav,
    reference: Option<&Path>,
    spec: &abras_core::hptf::measurement::SweepSpec,
    config: &abras_core::hptf::measurement::MeasurementConfig,
    ears: &[HptfSweepEar],
    final_sofa: &Path,
    staged_sofa: &Path,
) -> Result<serde_json::Value, String> {
    // Record every path the way the profile bundle does: relative to this
    // sidecar's directory when the asset lives underneath it, absolute only
    // when it cannot be reached from there.
    let sidecar_dir = absolute_dir(
        final_sofa
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    );
    let reference_json = match reference {
        Some(path) => serde_json::json!({
            "path": profile::write_path(&sidecar_dir, path),
            "sha256": sha256_file(path)?,
        }),
        None => serde_json::Value::Null,
    };
    Ok(serde_json::json!({
        "schema": "abras-hptf-sweep/1",
        "input": {
            "path": profile::write_path(&sidecar_dir, recording),
            "sha256": sha256_file(recording)?,
            "channels": recording_wav.channels.len(),
            "sample_rate_hz": recording_wav.rate_hz,
            "frames": recording_wav.channels[0].len(),
        },
        "sweep": {
            "source": if reference.is_some() { "reference" } else { "params" },
            "reference": reference_json,
            "start_hz": spec.start_hz,
            "end_hz": spec.end_hz,
            "duration_s": spec.duration_s,
            "samples": spec.sample_count().map_err(|e| e.to_string())?,
        },
        "config": {
            "reference_freq_hz": config.reference_freq_hz,
            "smoothing_octaves": config.smoothing_octaves,
            "fft_size": config.fft_size,
            "ir_length": config.ir_length,
            "pre_roll": config.pre_roll,
        },
        "ears": ears.iter().map(|ear| serde_json::json!({
            "receiver": ear.receiver,
            "peak_index": ear.peak_index,
            "bulk_delay_samples": ear.bulk_delay_samples,
            "impulse_peak": ear.impulse_peak,
            "magnitude_min_db": ear.magnitude_min_db,
            "magnitude_max_db": ear.magnitude_max_db,
        })).collect::<Vec<_>>(),
        "output": {
            "path": profile::write_path(&sidecar_dir, final_sofa),
            "sha256": sha256_file(staged_sofa)?,
        },
    }))
}

// ---------------------------------------------------------------------------
// `--downstream-eq`: the KB5000-bridged DTF for a downstream EQ chain
// ---------------------------------------------------------------------------

/// What `--downstream-eq` wrote, printed after the bridge.
struct DownstreamEqExport {
    sofa: PathBuf,
    sidecar: PathBuf,
    preset: &'static TargetPreset,
    report: abras_core::sofa::Kb5000BridgeReport,
    directions: usize,
}

impl DownstreamEqExport {
    fn print(&self, json: bool) {
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "downstream_sofa": self.sofa.display().to_string(),
                    "downstream_sidecar": self.sidecar.display().to_string(),
                    "target": self.preset.key,
                    "target_name": self.preset.name,
                    "clamp_db": abras_core::sofa::KB5000_BRIDGE_CLAMP_DB,
                    "max_abs_requested_db": self.report.max_abs_requested_db,
                    "max_abs_applied_db": self.report.max_abs_applied_db,
                    "clamped_entries": self.report.clamped_entries,
                    "bins": self.report.bins,
                    "receivers": self.report.receivers,
                    "directions": self.directions,
                })
            );
            return;
        }
        println!("downstream EQ: {}", self.sofa.display());
        println!("  sidecar:  {}", self.sidecar.display());
        println!("  target:   {} [{}]", self.preset.name, self.preset.key);
        println!(
            "  bridge:   applied {:.2} dB max (requested {:.2} dB, {} of {} \
             receiver-bin entries clamped at ±{:.1} dB)",
            self.report.max_abs_applied_db,
            self.report.max_abs_requested_db,
            self.report.clamped_entries,
            self.report.bins * self.report.receivers,
            abras_core::sofa::KB5000_BRIDGE_CLAMP_DB
        );
        println!(
            "  set:      {} directions, {} receivers",
            self.directions, self.report.receivers
        );
    }
}

/// `<stem>.downstream-<target>.sofa` / `<stem>.downstream-<target>.json` beside
/// the input set.
fn downstream_output_paths(input: &Path, key: &str) -> (PathBuf, PathBuf) {
    let dir = input.parent().unwrap_or_else(|| Path::new(""));
    let stem = input
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("head");
    (
        dir.join(format!("{stem}.downstream-{key}.sofa")),
        dir.join(format!("{stem}.downstream-{key}.json")),
    )
}

/// `--downstream-eq` reads a measured SOFA set and a catalogue recipe; it
/// neither synthesizes a head nor accepts a run without one.
fn validate_downstream_eq(cli: &Cli) -> Result<(), String> {
    if cli.sofa.is_none() {
        return Err(
            "--downstream-eq needs --sofa: the measured SOFA set is the bridge input".to_string(),
        );
    }
    if cli.head_mesh.is_some() {
        return Err(
            "--downstream-eq reads the measured --sofa set; --head-mesh is not used by \
             this action (run --sofa-out to synthesize a measured set from a mesh)"
                .to_string(),
        );
    }
    Ok(())
}

/// Resolve the recipe `--downstream-eq` names onto the same interpolation grid
/// the Regime-2 bake uses, so both actions give a recipe the same meaning.
///
/// A recipe whose curve is not embedded needs the operator's `--target-base`;
/// its absence is the catalogue's typed `BaselineRequired`, naming the
/// conventional file.
fn downstream_target_knots(cli: &Cli, name: &str) -> Result<TargetSpec, String> {
    let preset = hptf_target::target_preset(name).ok_or_else(|| {
        format!(
            "unknown target preset '{name}' (expected one of: {})",
            hptf_target::target_preset_keys().join(", ")
        )
    })?;
    let supplied = match &cli.target_base {
        Some(path) => Some(read_knot_file(path, "--target-base")?),
        None => None,
    };
    let spec = TargetSpec::from_preset(preset, supplied.as_deref(), TargetOverrides::default())
        .map_err(|e| format!("--downstream-eq {name}: {e}"))?;
    Ok(spec)
}

/// Evaluate a resolved recipe on the bake's grid and return the knots.
fn downstream_knots(spec: &TargetSpec) -> Vec<(f64, f64)> {
    let probe = Regime2Config::new(Vec::new());
    let grid = hptf_target::log_grid(probe.f_min_hz, probe.f_max_hz, probe.bins_per_octave);
    spec.evaluate_knots(&grid)
}

/// The `.downstream-<target>.json` sidecar: the recipe, the exact knots that
/// reached the bridge, the clamp measurement, and the input/output hashes, so
/// a later run can say exactly what produced the file.
#[allow(clippy::too_many_arguments)]
fn downstream_sidecar_value(
    cli: &Cli,
    input: &Path,
    staged_sofa: &Path,
    final_sofa: &Path,
    preset: &TargetPreset,
    spec: &TargetSpec,
    knots: &[(f64, f64)],
    report: &abras_core::sofa::Kb5000BridgeReport,
) -> Result<serde_json::Value, String> {
    // Record every path the way the profile bundle does: relative to this
    // sidecar's directory when the asset lives underneath it, absolute only
    // when it cannot be reached from there.
    let sidecar_dir = absolute_dir(
        final_sofa
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    );
    let baseline = match (&cli.target_base, &preset.baseline) {
        (Some(path), _) => serde_json::json!({
            "source": "operator",
            "path": profile::write_path(&sidecar_dir, path),
            "sha256": sha256_file(path)?,
        }),
        (None, abras_core::hptf_target::TargetBaseline::Embedded(_)) => serde_json::json!({
            "source": "embedded",
        }),
        (None, abras_core::hptf_target::TargetBaseline::ExternalCsv { file }) => {
            serde_json::json!({
                // Unreachable: `from_preset` refuses a recipe whose curve the
                // operator has not supplied. Recorded so a future refactor cannot
                // silently pass a missing curve off as embedded.
                "source": "missing",
                "expected_file": file,
            })
        }
    };
    Ok(serde_json::json!({
        "schema": "abras-downstream-eq/1",
        "input": {
            "path": profile::write_path(&sidecar_dir, input),
            "sha256": sha256_file(input)?,
        },
        "output": {
            "path": profile::write_path(&sidecar_dir, final_sofa),
            "sha256": sha256_file(staged_sofa)?,
        },
        "target": {
            "preset": preset.key,
            "name": preset.name,
            "family": spec.family.key(),
            "params": {
                "bass_db": spec.params.theta_bass,
                "mid_db": spec.params.theta_mid,
                "tilt_db": spec.params.theta_tilt,
            },
            "source": preset.source,
            "fixture": preset.fixture,
            "baseline": baseline,
            "knots": knots,
        },
        "bridge": {
            "clamp_db": abras_core::sofa::KB5000_BRIDGE_CLAMP_DB,
            "bins": report.bins,
            "receivers": report.receivers,
            "clamped_entries": report.clamped_entries,
            "max_abs_requested_db": report.max_abs_requested_db,
            "max_abs_applied_db": report.max_abs_applied_db,
        },
    }))
}

/// Run `--downstream-eq`: resolve the catalogue recipe, bridge the measured
/// set, and stage the bridged SOFA plus its sidecar. Both files are written
/// under temporary names and renamed only after both writes succeed, so a
/// failure cannot leave a SOFA with no sidecar (or a sidecar describing a file
/// that was not written).
fn downstream_eq_action(cli: &Cli, name: &str) -> Result<DownstreamEqExport, String> {
    validate_downstream_eq(cli)?;
    // Resolve the target before reading the SOFA: an unavailable recipe is the
    // typed refusal, and it must cost no file read.
    let spec = downstream_target_knots(cli, name)?;
    let preset = spec
        .preset
        .ok_or_else(|| format!("--downstream-eq {name}: the resolved target names no recipe"))?;
    let knots = downstream_knots(&spec);
    let input = cli
        .sofa
        .clone()
        .ok_or_else(|| "--downstream-eq needs --sofa".to_string())?;
    let set = abras_core::sofa::read_sofa_file(&input)
        .map_err(|e| format!("cannot read SOFA {}: {e}", input.display()))?;
    let (bridged, report) =
        abras_core::sofa::normalize_sofa_to_kb5000_bridge_with_report(&set, &knots)
            .map_err(|e| format!("--downstream-eq {name}: the bridge refused the set: {e}"))?;
    // The ±3.5 dB clamp is the promise the downstream chain relies on. A
    // regression that let a band through must fail the run, not be recorded in
    // the sidecar as if it were the contract.
    if report.max_abs_applied_db > abras_core::sofa::KB5000_BRIDGE_CLAMP_DB + 1e-9 {
        return Err(format!(
            "--downstream-eq {name}: the bridge applied {:.3} dB, above the ±{:.1} dB clamp",
            report.max_abs_applied_db,
            abras_core::sofa::KB5000_BRIDGE_CLAMP_DB
        ));
    }
    let (sofa_path, sidecar_path) = downstream_output_paths(&input, preset.key);
    let stamp = std::process::id();
    let tmp_for = |path: &Path| -> PathBuf {
        let name = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("downstream");
        path.with_file_name(format!(".{name}.{stamp}.tmp"))
    };
    let sofa_tmp = tmp_for(&sofa_path);
    let json_tmp = tmp_for(&sidecar_path);
    let staged = (|| -> Result<(), String> {
        abras_core::sofa::write_sofa_file(&sofa_tmp, &bridged)
            .map_err(|e| format!("cannot write {}: {e}", sofa_tmp.display()))?;
        let sidecar = downstream_sidecar_value(
            cli, &input, &sofa_tmp, &sofa_path, preset, &spec, &knots, &report,
        )?;
        let json = serde_json::to_vec_pretty(&sidecar)
            .map_err(|e| format!("cannot encode the downstream sidecar: {e}"))?;
        std::fs::write(&json_tmp, json)
            .map_err(|e| format!("cannot write {}: {e}", json_tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = staged {
        let _ = std::fs::remove_file(&sofa_tmp);
        let _ = std::fs::remove_file(&json_tmp);
        return Err(e);
    }
    publish_staged_pair(
        StagedPublish {
            what: "SOFA",
            staged: &sofa_tmp,
            dest: &sofa_path,
        },
        StagedPublish {
            what: "the sidecar",
            staged: &json_tmp,
            dest: &sidecar_path,
        },
    )?;
    Ok(DownstreamEqExport {
        sofa: sofa_path,
        sidecar: sidecar_path,
        preset,
        report,
        directions: bridged.m,
    })
}

/// SHA-256 of a file's bytes, the same hex form the profile bundles use.
fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut hasher = abras_core::pcm::Sha256::new();
    hasher.update(&bytes);
    Ok(hasher.finish_hex())
}

/// Mean absolute diffuse-field deviation from the Regime-2 target, in dB, on a
/// 24-bins/octave grid from 100 Hz to 10 kHz. Per-octave weighting: an RMS over
/// the linear FFT bins would weight the top octave by ~100:1.
fn df_mean_abs_error_db(set: &SimpleFreeFieldHrir, cfg: &Regime2Config) -> Result<f64, String> {
    let df = abras_core::sofa::diffuse_field_umin_db(set).map_err(|e| e.to_string())?;
    if df.f_hz.len() < 2 {
        return Err("diffuse field has fewer than two bins".to_string());
    }
    let step = 2.0_f64.powf(1.0 / 24.0);
    let mut acc = 0.0_f64;
    let mut count = 0usize;
    for row in &df.df_db {
        let curve = abras_core::pchip::Pchip::new(&df.f_hz[1..], &row[1..]);
        let mut f = 100.0_f64;
        while f <= 10_000.0 {
            let target = abras_core::sofa::regime2_target_db(
                &cfg.base_target_df_db,
                cfg.fec,
                set.sampling_rate_hz,
                f,
            )
            .map_err(|e| e.to_string())?;
            acc += (curve.eval(f) - target).abs();
            count += 1;
            f *= step;
        }
    }
    Ok(acc / count as f64)
}

/// Write the identity / bridge / Regime-2 A/B sets and measure each against
/// the same target. The Regime-2 set is the unity-gain bake: the deliverable's
/// preamp scalar is a playback gain and would otherwise show up as a constant
/// error term.
fn write_hptf_ab_dir(
    dir: &Path,
    identity: &SimpleFreeFieldHrir,
    regime2: &SimpleFreeFieldHrir,
    cfg: &Regime2Config,
) -> Result<Vec<HptfAbArtifact>, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("--hptf-ab-dir: cannot create {}: {e}", dir.display()))?;
    let bridge =
        abras_core::sofa::normalize_sofa_to_kb5000_bridge(identity, &cfg.base_target_df_db)
            .map_err(|e| format!("bridge normalization failed: {e}"))?;
    let sets: [(&'static str, &SimpleFreeFieldHrir); 3] = [
        ("identity", identity),
        ("bridge", &bridge),
        ("regime2", regime2),
    ];
    let mut artifacts = Vec::with_capacity(sets.len());
    for (name, set) in sets {
        let path = dir.join(format!("{name}.sofa"));
        abras_core::sofa::write_sofa_file(&path, set)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        let sha256 = sha256_file(&path)?;
        artifacts.push(HptfAbArtifact {
            name,
            path,
            sha256,
            df_mean_abs_error_db: df_mean_abs_error_db(set, cfg)?,
        });
    }
    Ok(artifacts)
}

/// Anchor a directory at the CWD so [`profile::write_path`] compares like bases.
fn absolute_dir(dir: &Path) -> PathBuf {
    if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(dir))
            .unwrap_or_else(|_| dir.to_path_buf())
    }
}

/// The sidecar spelling of the Regime-2 target policy (`--target-policy`).
fn target_policy_json(cfg: &Regime2Config) -> serde_json::Value {
    match &cfg.target_policy {
        None => serde_json::json!({ "kind": "flat" }),
        Some(policy) => serde_json::json!({
            "kind": "iso226",
            "basis": match policy.basis() {
                TargetBasis::FlatDiffuseField => "flat-diffuse-field",
                TargetBasis::MissingSixDb => "missing-six-db",
            },
            "playback_phon": policy.compensation().playback_phon(),
            "reference_phon": policy.compensation().reference_phon(),
        }),
    }
}

/// The `.hptf.json` sidecar: the `Regime2Report`, input/output hashes and the
/// resolved config, so a later run can say exactly what produced the file.
// The sidecar is a flat provenance record; grouping the seven inputs into a
// context struct would only move the same fields behind `.`
#[allow(clippy::too_many_arguments)]
fn hptf_sidecar_value(
    cli: &Cli,
    input: &Path,
    staged_sofa: &Path,
    final_sofa: &Path,
    report: &Regime2Report,
    ab: &Option<Vec<HptfAbArtifact>>,
    cfg: &Regime2Config,
    stand_to_ear: &abras_core::stand_to_ear::StandToEarCfg,
) -> Result<serde_json::Value, String> {
    // Record every path the way the profile bundle does: relative to this
    // sidecar's directory when the asset lives underneath it, absolute only
    // when it cannot be reached from there.
    let sidecar_dir = absolute_dir(
        final_sofa
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    );
    // The target the bake actually fit: the caller's knots plus the ISO 226
    // policy gain when one is active. `flat` clones the knots unchanged.
    let effective_knots: Vec<(f64, f64)> = match &cfg.target_policy {
        Some(policy) => {
            abras_core::equal_loudness::compensated_target_knots(&cfg.base_target_df_db, policy)
                .map_err(|e| format!("Regime-2 ISO 226 compensation failed: {e}"))?
        }
        None => cfg.base_target_df_db.clone(),
    };
    let target_json = if let Some(path) = cli.df_target.as_deref() {
        serde_json::json!({
            "kind": "knots",
            "path": profile::write_path(&sidecar_dir, path),
            "sha256": sha256_file(path)?,
            "knots": &effective_knots,
        })
    } else {
        let name = cli
            .target_preset
            .as_deref()
            .ok_or_else(|| "--hptf-bake needs --df-target or --target-preset".to_string())?;
        let preset: &TargetPreset = hptf_target::target_preset(name)
            .ok_or_else(|| format!("unknown target preset '{name}'"))?;
        let family = cli.target_family.unwrap_or(preset.family);
        let params = preset.params.with_overrides(TargetOverrides {
            family: cli.target_family,
            bass_db: cli.target_bass,
            mid_db: cli.target_mid,
            tilt_db: cli.target_tilt,
        });
        let baseline = match cli.target_base.as_deref() {
            Some(path) => serde_json::json!({
                "path": profile::write_path(&sidecar_dir, path),
                "sha256": sha256_file(path)?,
            }),
            None => serde_json::Value::Null,
        };
        serde_json::json!({
            "kind": "preset",
            "preset": preset.key,
            "name": preset.name,
            "fixture": preset.fixture,
            "family": family.key(),
            "params": {
                "bass_db": params.theta_bass,
                "mid_db": params.theta_mid,
                "tilt_db": params.theta_tilt,
            },
            "baseline": baseline,
            "knots": &effective_knots,
        })
    };
    let sigma_r = match (&cli.sigma_r, &cfg.sigma_r_db) {
        (Some(path), Some(knots)) => serde_json::json!({
            "path": profile::write_path(&sidecar_dir, path),
            "sha256": sha256_file(path)?,
            "knots": knots,
        }),
        _ => serde_json::Value::Null,
    };
    // H12: the capture reference the bake input was converted from. `off`
    // records `null`, so a pre-H12 sidecar and an inactive run agree.
    let stand_to_ear_json = if stand_to_ear.is_active() {
        let source_file = cli
            .stand_to_ear_source_file
            .as_deref()
            .map(|path| -> Result<serde_json::Value, String> {
                Ok(serde_json::json!({
                    "path": profile::write_path(&sidecar_dir, path),
                    "sha256": sha256_file(path)?,
                }))
            })
            .transpose()?;
        serde_json::json!({
            "mode": stand_to_ear.mode.as_str(),
            "canal_mm": stand_to_ear.canal_mm,
            "probe_depth_mm": stand_to_ear.probe_depth_mm,
            "source": stand_to_ear.source.as_str(),
            "source_file": source_file,
            "summary": stand_to_ear.summary(),
        })
    } else {
        serde_json::Value::Null
    };
    Ok(serde_json::json!({
        "schema": "abras-hptf-bake/1",
        "stand_to_ear": stand_to_ear_json,
        "input": {
            "path": profile::write_path(&sidecar_dir, input),
            "sha256": sha256_file(input)?,
        },
        "output": {
            "path": profile::write_path(&sidecar_dir, final_sofa),
            "sha256": sha256_file(staged_sofa)?,
        },
        "target": target_json,
        "sigma_r": sigma_r,
        "config": {
            "fec_prior": fec_prior_label(cfg.fec),
            "fec_uncertainty": cfg.fec_uncertainty,
            "regularize": regularize_label(cfg.regularize),
            "canal_gain_db": cfg.canal_gain_db,
            "target_policy": target_policy_json(cfg),
            "sigma_rig_db": cfg.sigma_rig_db,
            "q_min_db": cfg.q_min_db,
            "q_max_db": cfg.q_max_db,
            "f_min_hz": cfg.f_min_hz,
            "f_max_hz": cfg.f_max_hz,
            "bins_per_octave": cfg.bins_per_octave,
            "ir": {
                "n_fft": cfg.ir.n_fft,
                "n_taps": cfg.ir.n_taps,
                "n_tail": cfg.ir.n_tail,
                "headroom_db": cfg.ir.headroom_db,
                "kaiser_beta": cfg.ir.kaiser_beta,
            },
            "enabled": cfg.enabled,
        },
        "report": {
            "enabled": report.enabled,
            "knee_db": report.knee_db,
            "fit_iterations": report.fit_iterations,
            "preamp_db": report.preamp_db,
            "preamp_folded_in_file": report.enabled,
            "canal_gain_db": report.canal_gain_db,
            "f_hz": &report.f_hz,
            "correction_db": &report.correction_db,
            "correction_ir": &report.correction_ir,
        },
        "ab": match ab {
            Some(artifacts) => serde_json::Value::Array(
                artifacts
                    .iter()
                    .map(|a| serde_json::json!({
                        "name": a.name,
                        "path": profile::write_path(&sidecar_dir, &a.path),
                        "sha256": a.sha256,
                        "df_mean_abs_error_db": a.df_mean_abs_error_db,
                    }))
                    .collect(),
            ),
            None => serde_json::Value::Null,
        },
    }))
}

/// Everything `--peq-out` / `--peq-bank-out` will write, computed before the
/// SOFA pair is staged so a fit failure cannot publish the bake.
struct PeqPlan {
    apo: Option<(PathBuf, String)>,
    bank: Option<(PathBuf, String)>,
    bands: usize,
    preamp_db: f64,
}

impl PeqPlan {
    /// Write the planned files; called only after the SOFA pair is published.
    fn write(self) -> Result<HptfPeqArtifact, String> {
        if let Some((path, text)) = &self.apo {
            std::fs::write(path, text)
                .map_err(|e| format!("cannot write PEQ preset {}: {e}", path.display()))?;
        }
        if let Some((path, text)) = &self.bank {
            std::fs::write(path, text)
                .map_err(|e| format!("cannot write PEQ bank {}: {e}", path.display()))?;
        }
        Ok(HptfPeqArtifact {
            apo: self.apo.map(|(path, _)| path),
            bank: self.bank.map(|(path, _)| path),
            bands: self.bands,
            preamp_db: self.preamp_db,
        })
    }
}

/// Fit the editable PEQ representation of the bake's correction curve.
///
/// The correction is `Regime2Report::correction_db` on its QP grid, so the
/// exported filter is the same curve the FIR path delivers. `--peq-out` uses
/// Vicanek matched biquads (exact `IIR Order 2` coefficients); `--peq-bank-out`
/// uses the 32-section Bank fixed-pole parallel IIR. The preamp is
/// `headroom - max_boost` measured on a dense grid, so it caps the loudest band
/// at the convolver's steady-state headroom — the same staging rule as the FIR.
fn plan_peq_outputs(
    cli: &Cli,
    report: &Regime2Report,
    fs: f64,
    headroom_db: f64,
) -> Result<Option<PeqPlan>, String> {
    if cli.peq_out.is_none() && cli.peq_bank_out.is_none() {
        return Ok(None);
    }
    if !report.enabled || report.f_hz.len() < 2 || report.correction_db.len() < 2 {
        return Err(
            "--peq-out/--peq-bank-out need a bake that produced a correction curve".to_string(),
        );
    }
    let design = peq_synth::design_peq_preset(
        &report.f_hz,
        &report.correction_db,
        cli.peq_bands,
        fs,
        headroom_db,
        1e-4,
    )
    .ok_or_else(|| {
        format!(
            "--peq-out: the {}-band Vicanek fit did not converge on this correction",
            cli.peq_bands
        )
    })?;
    let apo = cli.peq_out.as_ref().map(|path| {
        (
            path.clone(),
            peq_synth::to_equalizer_apo_text(&design.bands, design.preamp_db, fs),
        )
    });
    let bank = match &cli.peq_bank_out {
        Some(path) => {
            let ctrl: Vec<(f64, f64)> = report
                .f_hz
                .iter()
                .copied()
                .zip(report.correction_db.iter().copied())
                .collect();
            let mut bank =
                BankParallelIir::fit_from_ctrl(&ctrl, fs, 32, 1e-8).ok_or_else(|| {
                    "--peq-bank-out: the parallel-IIR fit did not converge".to_string()
                })?;
            let nyq = 0.5 * fs;
            let mut eval = hptf_target::log_grid(20.0, nyq.min(20_000.0), 48);
            eval.push(0.0);
            eval.push(nyq);
            eval.extend(report.f_hz.iter().copied());
            eval.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            eval.dedup();
            let max_boost = bank
                .eval_mag_db(&eval)
                .into_iter()
                .filter(|v| v.is_finite())
                .fold(0.0_f64, f64::max);
            let preamp_db = headroom_db - max_boost;
            bank.scale_gain(10f64.powf(preamp_db / 20.0));
            Some((path.clone(), bank.to_text_with_preamp(preamp_db)))
        }
        None => None,
    };
    Ok(Some(PeqPlan {
        apo,
        bank,
        bands: design.bands.len(),
        preamp_db: design.preamp_db,
    }))
}

/// Run `--hptf-bake`: read the measured set, bake the correction, and stage the
/// corrected SOFA plus its sidecar. Both files are written under temporary
/// names and renamed only after both writes succeed, so a failure cannot leave
/// a SOFA with no sidecar (or a sidecar describing a file that was not written).
fn bake_hptf_action(cli: &Cli) -> Result<HptfBakeExport, String> {
    validate_hptf_bake(cli)?;
    let input = cli
        .sofa
        .clone()
        .ok_or_else(|| "--hptf-bake needs --sofa".to_string())?;
    let cfg = hptf_bake_config(cli)?;
    // H12: a blocked-canal or in-ear capture is converted to the eardrum
    // reference before the Regime-2 fit sees it. `off` skips the stage exactly.
    let stand_to_ear = stand_to_ear_config(cli)?;
    let mut set = abras_core::sofa::read_sofa_file(&input)
        .map_err(|e| format!("cannot read SOFA {}: {e}", input.display()))?;
    // SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_STAND_TO_EAR_BAKE=1`
    // skips the conversion even when a mode is active, so the written bake is
    // the unconverted set and `hptf_bake_applies_the_stand_to_ear_conversion`
    // goes red on its byte-identity assertion.
    if stand_to_ear.is_active() && !stand_to_ear_bake_sabotage() {
        let n_fft = set.n.max(2).next_power_of_two();
        let conversion = abras_core::stand_to_ear::StandToEar::new(
            stand_to_ear.clone(),
            set.sampling_rate_hz,
            n_fft,
        )
        .map_err(|e| format!("--stand-to-ear: {e}"))?;
        conversion
            .convert_set(&mut set)
            .map_err(|e| format!("--stand-to-ear: {e}"))?;
    }
    let (written, report) = bake_hptf_pair(&set, &cfg)?;
    let peq_plan = plan_peq_outputs(cli, &report, set.sampling_rate_hz, cfg.ir.headroom_db)?;
    let ab = match &cli.hptf_ab_dir {
        Some(dir) => {
            // The A/B set must be unity-gain: the core output carries the
            // deliverable's playback preamp, so reconstruct the pre-fold bake
            // from the report's unity correction FIR.
            let unity = unity_gain_set(&set, &report)?;
            Some(write_hptf_ab_dir(dir, &set, &unity, &cfg)?)
        }
        None => None,
    };
    let (sofa_path, sidecar_path) = hptf_output_paths(&input);
    let stamp = std::process::id();
    let tmp_for = |path: &Path| -> PathBuf {
        let name = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("hptf");
        path.with_file_name(format!(".{name}.{stamp}.tmp"))
    };
    let sofa_tmp = tmp_for(&sofa_path);
    let json_tmp = tmp_for(&sidecar_path);
    let staged = (|| -> Result<(), String> {
        abras_core::sofa::write_sofa_file(&sofa_tmp, &written)
            .map_err(|e| format!("cannot write {}: {e}", sofa_tmp.display()))?;
        let sidecar = hptf_sidecar_value(
            cli,
            &input,
            &sofa_tmp,
            &sofa_path,
            &report,
            &ab,
            &cfg,
            &stand_to_ear,
        )?;
        let json = serde_json::to_vec_pretty(&sidecar)
            .map_err(|e| format!("cannot encode the HpTF sidecar: {e}"))?;
        std::fs::write(&json_tmp, json)
            .map_err(|e| format!("cannot write {}: {e}", json_tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = staged {
        let _ = std::fs::remove_file(&sofa_tmp);
        let _ = std::fs::remove_file(&json_tmp);
        return Err(e);
    }
    publish_staged_pair(
        StagedPublish {
            what: "SOFA",
            staged: &sofa_tmp,
            dest: &sofa_path,
        },
        StagedPublish {
            what: "the sidecar",
            staged: &json_tmp,
            dest: &sidecar_path,
        },
    )?;
    let peq = match peq_plan {
        Some(plan) => Some(plan.write()?),
        None => None,
    };
    Ok(HptfBakeExport {
        sofa: sofa_path,
        sidecar: sidecar_path,
        report,
        ab,
        peq,
        stand_to_ear: stand_to_ear.is_active().then(|| stand_to_ear.summary()),
    })
}

/// Parse and range-check a `--sofa-*-radius-mm` value (30..=150 mm). The lower
/// bound rejects a degenerate target ratio; the upper bound is wider than any
/// human head so the dataset-source override stays usable for dummy heads.
fn parse_sofa_radius_mm(s: &str) -> Result<f64, String> {
    let mm: f64 = s
        .parse()
        .map_err(|_| format!("`{s}` is not a radius in millimetres"))?;
    if !(30.0..=150.0).contains(&mm) {
        return Err(format!(
            "SOFA head radius must be in 30..=150 mm, got {mm} mm"
        ));
    }
    Ok(mm)
}

/// What `--sofa-out` wrote, printed after the export.
struct BemSofaExport {
    path: PathBuf,
    directions: usize,
    ir_length: usize,
    sample_rate_hz: f64,
    receivers: usize,
    bytes: u64,
}

impl BemSofaExport {
    fn print(&self, json: bool) {
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "sofa_out": self.path.display().to_string(),
                    "directions": self.directions,
                    "ir_length": self.ir_length,
                    "sample_rate_hz": self.sample_rate_hz,
                    "receivers": self.receivers,
                    "bytes": self.bytes,
                })
            );
            return;
        }
        println!("SOFA export: {}", self.path.display());
        println!("  directions: {}", self.directions);
        println!(
            "  IR length:  {} samples ({:.3} ms at {:.0} Hz)",
            self.ir_length,
            self.ir_length as f64 * 1e3 / self.sample_rate_hz,
            self.sample_rate_hz
        );
        println!("  receivers:  {}", self.receivers);
        println!("  file size:  {} bytes", self.bytes);
    }
}

/// Apply the renderer's head-mesh acceptance policy to an export mesh.
///
/// The export must describe the same solid the renderer would solve: a
/// watertight scan passes through; a scan with holes goes through the public
/// winding-number repair, and a repaired mesh below the 8 kHz validity floor is
/// refused rather than exporting a set the solver cannot support.
fn prepare_bem_mesh(
    raw: abras_core::bem::TriangleMesh,
    c_m_s: f64,
) -> Result<abras_core::bem::TriangleMesh, String> {
    use abras_core::bem::{REPAIR_TARGET_VOXEL_M, watertight_winding_repair_for_voxel};
    if raw.stats(c_m_s).is_watertight {
        return Ok(raw);
    }
    let (mn, mx) = raw.bounds();
    let longest = (mx[0] - mn[0])
        .max(mx[1] - mn[1])
        .max(mx[2] - mn[2])
        .max(1e-6);
    let (repaired, grid) = watertight_winding_repair_for_voxel(&raw);
    let stats = repaired.stats(c_m_s);
    let voxel_mm = 1.44 * longest / ((grid - 1).max(1) as f64) * 1e3;
    eprintln!(
        "note: head-mesh is not watertight; winding-number repair on a {grid}^3 grid \
         (~{voxel_mm:.2} mm voxels, {:.1} mm target)",
        REPAIR_TARGET_VOXEL_M * 1e3
    );
    if !stats.is_watertight {
        return Err("winding-number repair did not produce a watertight solid".to_string());
    }
    // Mirrors `abras_core::plus::BEM_REPAIRED_MIN_VALID_HZ` (private there): a
    // repaired ~2 mm scan only supports ~8 kHz at 6 elements per wavelength.
    const BEM_REPAIRED_MIN_VALID_HZ: f64 = 8_000.0;
    if stats.max_valid_freq_hz < BEM_REPAIRED_MIN_VALID_HZ {
        return Err(format!(
            "repaired mesh max edge {:.2} mm supports only {:.1} kHz at 6 elements per \
             wavelength (need {:.1} kHz); supply a finer scan or a watertight mesh",
            stats.max_edge_m * 1e3,
            stats.max_valid_freq_hz / 1e3,
            BEM_REPAIRED_MIN_VALID_HZ / 1e3
        ));
    }
    Ok(repaired)
}

/// Build the BEM solver for `--head-mesh` and export the bilateral HRIR set.
///
/// Runs its own FMM-BEM solve (the renderer's solver is internal to the Plus
/// pipeline), then writes a `SimpleFreeFieldHRIR` file via the existing writer.
fn export_bem_sofa(cli: &Cli, out: &Path) -> Result<BemSofaExport, String> {
    use abras_core::bem::{FmmBemSolver, TriangleMesh};
    // Command-line-only refusals first: `main` already ran these before staging
    // a `.ply`, and repeating them here keeps the export safe for any caller.
    validate_sofa_out(cli, out)?;
    let mesh_path = cli
        .head_mesh
        .as_ref()
        .ok_or_else(|| "--sofa-out requires --head-mesh".to_string())?;
    let raw = TriangleMesh::from_obj_file(mesh_path)
        .map_err(|e| format!("cannot read head mesh `{}`: {e}", mesh_path.display()))?;
    let atmosphere = AtmosphereCfg {
        temp_c: cli.room_temp_c,
        rh_pct: cli.room_rh,
        co2_ppm: cli.co2_ppm,
        pressure_kpa: cli.room_pressure_kpa,
    };
    atmosphere
        .validate()
        .map_err(|e| format!("invalid atmosphere: {e}"))?;
    let c_air = atmosphere.speed_of_sound_m_s();
    let mesh = prepare_bem_mesh(raw, c_air)?;
    let solver = FmmBemSolver::new_with_cuda(&mesh, cli.cuda)
        .map_err(|e| format!("BEM mesh rejected: {e}"))?;
    eprintln!(
        "note: BEM export mesh: {} elements, left ear element {}, right ear element {}",
        solver.elements.len(),
        solver.left_ear_elem,
        solver.right_ear_elem
    );
    let directions =
        abras_core::sofa::bem_sofa_direction_grid(cli.sofa_directions, cli.plus_distance)
            .map_err(|e| e.to_string())?;
    eprintln!(
        "note: BEM export: {} directions on a spherical Fibonacci grid at {:.2} m; \
         synthesizing 48 kHz IRs ({} samples)",
        directions.len(),
        cli.plus_distance,
        abras_core::sofa::BEM_SOFA_IR_LEN
    );
    let sofa = abras_core::sofa::sofa_from_bem_solver(
        &solver,
        &directions,
        abras_core::sofa::BEM_SOFA_SAMPLE_RATE_HZ,
        abras_core::sofa::BEM_SOFA_IR_LEN,
        &atmosphere,
        cli.cuda,
    )
    .map_err(|e| format!("BEM HRIR synthesis failed: {e}"))?;
    abras_core::sofa::write_sofa_file(out, &sofa)
        .map_err(|e| format!("cannot write SOFA `{}`: {e}", out.display()))?;
    let bytes = std::fs::metadata(out)
        .map_err(|e| format!("cannot stat SOFA `{}`: {e}", out.display()))?
        .len();
    Ok(BemSofaExport {
        path: out.to_path_buf(),
        directions: sofa.m,
        ir_length: sofa.n,
        sample_rate_hz: sofa.sampling_rate_hz,
        receivers: sofa.r,
        bytes,
    })
}

fn fail(msg: &str) -> ExitCode {
    eprintln!("error: {msg}");
    ExitCode::from(2)
}

#[cfg(feature = "monitor")]
fn device_list_flag() -> ExitCode {
    list_devices()
}

#[cfg(not(feature = "monitor"))]
fn device_list_flag() -> ExitCode {
    fail("this build has no monitoring support (feature `monitor` is off)")
}

/// The ordinary path: discover, then render the queue (or describe it).
fn render_batch(cli: &Cli, cfg: BatchCfg, tools: &Tools, caps: &Caps) -> ExitCode {
    let ext = cfg.render.out.format.extension().to_string();
    let items = batch::discover(&cfg.inputs, cfg.out_dir.as_deref(), &ext, cfg.recursive);
    if items.is_empty() {
        return fail(&format!(
            "no audio files found in {}",
            cfg.inputs
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if cli.dry_run {
        return dry_run(cli, &items, &cfg.render, tools, caps);
    }
    warn_moved(&items);

    let ui = Arc::new(Ui::new(cli.quiet, cli.json));

    if !cli.quiet && !cli.json {
        eprintln!(
            "{} file(s), {} worker(s), {}",
            items.len(),
            cfg.workers,
            caps.summary()
        );
    }
    ui.line(&format!("loss chain: {}", cfg.render.loss_summary()));

    let ui2 = ui.clone();
    let progress: Progress = Arc::new(move |_i: usize, item: &Item| ui2.item(item));
    let started = Instant::now();
    let batch = Batch::start(items, &cfg, tools.clone(), caps.clone(), Some(progress));
    // The batch's own flag: the workers and every render poll this one. A separate flag
    // that only the status line read is how Ctrl-C used to print "cancelling" and then
    // render the rest of the queue.
    let cancel = batch.cancel.clone();
    {
        let cancel = cancel.clone();
        let _ = ctrlc::set_handler(move || {
            if !cancel.swap(true, Ordering::SeqCst) {
                eprintln!("\ncancelling — finishing the current block, then cleaning up");
            }
        });
    }
    // Watch the batch's own counters through Arc clones: `finish` consumes the
    // batch, so the watcher must not borrow it. It keeps drawing while a cancel
    // drains, and stops when `finish` has returned.
    let counters = batch.counters.clone();
    let finished = Arc::new(AtomicBool::new(false));
    let finished_watch = finished.clone();
    let ui_watch = ui.clone();
    let watcher = std::thread::spawn(move || {
        loop {
            let c = counters.snapshot();
            if c.remaining() == 0 || finished_watch.load(Ordering::Relaxed) {
                break;
            }
            ui_watch.status(c, cancel.load(Ordering::Relaxed));
            std::thread::sleep(Duration::from_millis(120));
        }
    });
    let outcome = batch.finish();
    finished.store(true, Ordering::Relaxed);
    let _ = watcher.join();
    ui.clear_status();

    print_summary(cli, &cfg, &outcome, started.elapsed());
    // One line per GPU stage, once per run. A CUDA banner is not evidence that any
    // stage ran on the device; this is.
    abras_core::cuda_report::print_summary(cli.cuda);
    ExitCode::from(outcome.exit_code().clamp(0, 255) as u8)
}

fn print_summary(cli: &Cli, cfg: &BatchCfg, outcome: &batch::Outcome, elapsed: Duration) {
    if cli.json {
        // Per-file stage seconds are summed across the files that finished. Each bucket is
        // critical-path wall time on that file's render thread (see
        // [`abras_core::pipeline::StageSeconds`]), so with `-j N` the sums can exceed the
        // batch's own `seconds`; with one worker they cannot, and the buckets never
        // overlap within a file.
        let mut stages = pipeline::StageSeconds::default();
        for report in outcome.items.iter().filter_map(|item| item.report.as_ref()) {
            stages.accumulate(&report.stage_seconds);
        }
        let mut v = serde_json::json!({
            "done": outcome.done,
            "failed": outcome.failed,
            "skipped": outcome.skipped,
            "cancelled": outcome.cancelled,
            "seconds": elapsed.as_secs_f64(),
            "workers": cfg.workers,
            "chain": cfg.render.loss_summary(),
            "decode_seconds": stages.decode,
            "room_seconds": stages.room,
            "bem_seconds": stages.bem,
            "render_seconds": stages.render,
            "master_seconds": stages.master,
            "write_seconds": stages.write,
        });
        if let Some(file) = &cli.profile_load {
            v["profile"] = serde_json::json!({
                "file": file,
                "ignored": cli.profile_ignored,
            });
        }
        println!("{v}");
    } else {
        eprintln!(
            "{} in {}",
            outcome.one_line(),
            util::human_time(elapsed.as_secs_f64())
        );
        if outcome.cancelled {
            eprintln!("cancelled.");
        }
    }
}

/// Print exactly what would happen to each file, including the real command lines.
fn dry_run(cli: &Cli, items: &[Item], cfg: &RenderCfg, tools: &Tools, caps: &Caps) -> ExitCode {
    let mut items = items.to_vec();
    if cfg.out.overwrite {
        batch::refuse_overwriting_inputs(&mut items);
    }
    let mut bad = 0usize;
    for (i, item) in items.iter().enumerate() {
        if !cli.json {
            println!(
                "# {}/{}  {} -> {}",
                i + 1,
                items.len(),
                item.src.display(),
                item.dst.display()
            );
            // Said where the plan is printed, because this is the moment the user is reading
            // the destinations and deciding whether to run it.
            if let Some(why) = &item.note {
                println!("#   {why}");
            }
        }
        if let Some(e) = item.error.as_ref().filter(|_| item.phase == Phase::Failed) {
            bad += 1;
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "src": item.src,
                        "dst": item.dst,
                        "note": item.note,
                        "error": e,
                    })
                );
            } else {
                println!("  would FAIL: {e}");
            }
            continue;
        }
        match pipeline::plan_file(&item.src, &item.dst, cfg, tools, caps) {
            Ok(plan) => {
                println_plan(&plan, cli.json);
            }
            Err(e) => {
                bad += 1;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "src": item.src,
                            "dst": item.dst,
                            "note": item.note,
                            "error": e.to_string(),
                        })
                    );
                } else {
                    println!("  would FAIL: {e}");
                }
            }
        }
    }
    if cli.json {
        return if bad > 0 {
            ExitCode::from(1)
        } else {
            ExitCode::SUCCESS
        };
    }
    println!(
        "# {} file(s), {} worker(s), {}",
        items.len(),
        cli.threads(),
        caps.summary()
    );
    if bad > 0 {
        eprintln!("{bad} of {} file(s) would fail", items.len());
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

/// Say out loud, before any work, when files cannot use the output path their names imply.
///
/// A batch that quietly renames is a batch that loses files: the colliding write gets
/// skipped as already rendered, nothing fails, and the output folder is short by however
/// many collided. Going to stderr keeps `--json` on stdout machine-clean.
fn warn_moved(items: &[Item]) {
    let moved: Vec<&Item> = items.iter().filter(|i| i.note.is_some()).collect();
    if moved.is_empty() {
        return;
    }
    eprintln!(
        "{} file(s) cannot use the output path their name implies:",
        moved.len()
    );
    for it in moved.iter().take(8) {
        eprintln!(
            "  {} -> {}  ({})",
            it.src.display(),
            it.dst.display(),
            it.note.clone().unwrap_or_default()
        );
    }
    if moved.len() > 8 {
        eprintln!("  ... and {} more", moved.len() - 8);
    }
}

fn println_plan(plan: &Plan, json: bool) {
    if json {
        // The object itself is `Plan::json`, so the dry-run shape is pinned by
        // the plan's unit test instead of being assembled at the print site.
        println!("{}", plan.json());
        return;
    }
    println!("  {} -> stereo", plan.info.describe());
    println!(
        "  layout: {} (mask 0x{:04x})",
        abras_core::mask::format_layout(&plan.order_speakers),
        plan.mask
    );
    // The bed the DSP and speaker renderer run on, when the upmixer supplies
    // one; outside that path it is the input order the `layout:` line above
    // already names.
    if plan.dsp_mask != plan.mask {
        println!(
            "  bed:    {} (mask 0x{:04x})",
            abras_core::mask::format_layout(&plan.dsp_order),
            plan.dsp_mask
        );
    }
    println!("  stage:  {}", plan.stage.label());
    // `loss_chain` already numbers its steps (the report and the GUI print the
    // same strings), so numbering here would give "1. 1. decode".
    for step in &plan.chain {
        println!("    {step}");
    }
    println!("  decode: {}", join_cmd(&plan.input_args));
    println!("  encode: {}", join_cmd(&plan.encode_cmd));
    for w in &plan.warnings {
        println!("  warning: {w}");
    }
}

fn join_cmd(args: &[String]) -> String {
    args.iter()
        .map(|a| {
            if a.is_empty() || a.contains([' ', '\t', '"', '\'', '\\']) {
                let escaped = a.replace('\\', "\\\\").replace('"', "\\\"");
                format!("\"{escaped}\"")
            } else {
                a.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn caps_report(tools: &Tools, json: bool) -> std::io::Result<()> {
    let caps = probe_caps(tools);
    if json {
        println!("{}", serde_json::to_string(&caps)?);
    } else {
        println!("ffmpeg      {}", tools.ffmpeg.display());
        println!("ffprobe     {}", tools.ffprobe.display());
        println!("version     {}", caps.ffmpeg_version);
        println!("libsoxr     {}", yes(caps.soxr));
        println!("afir        {}", yes(caps.afir));
        println!("flac enc    {}", yes(caps.flac));
        println!("lavfi       {}", yes(caps.lavfi));
        println!("24-bit FLAC {}", caps.flac_summary());
        if cuda_compiled_in() {
            match cuda_hardware_detail() {
                Some(d) => {
                    println!(
                        "cuda gpu    {} ({}, {}, CC {}.{})",
                        d.name,
                        d.sm_arch,
                        d.capability.arch_name,
                        d.compute_capability.0,
                        d.compute_capability.1
                    );
                    println!(
                        "cuda tensor {} ({})",
                        d.capability.default_precision.short_tag(),
                        d.capability.mma_summary
                    );
                }
                None => println!(
                    "cuda gpu    compiled in (--features cuda), no live NVIDIA GPU detected (CPU fallback)"
                ),
            }
        } else {
            println!("cuda gpu    not compiled in (rebuild with --features cuda)");
        }
        for n in &caps.notes {
            println!("note        {n}");
        }
    }
    Ok(())
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

/// `--bridge-probe`: the measured plugin/codec table, then exit. An absent
/// bridge directory is reported as an honest absence and exits successfully —
/// the probe answers what is installed, not whether a render can run.
fn bridge_probe_report(cli: &Cli) -> ExitCode {
    let host = abras_bridge::BridgeHost::probe(&cli.bridge_path);
    if cli.json {
        let plugins: Vec<serde_json::Value> = host
            .plugins()
            .iter()
            .map(|p| {
                serde_json::json!({
                    "path": p.path().display().to_string(),
                    "api": p.api_version().to_string(),
                    "families": p.families().iter().map(|f| serde_json::json!({
                        "name": f.name,
                        "label": f.label,
                        "default_mode": f.default_mode,
                    })).collect::<Vec<_>>(),
                    "codecs": p.codecs(),
                    "coordinate_format": abras_bridge::coordinate_format_name(p.coordinate_format()),
                })
            })
            .collect();
        let unavailable: Vec<serde_json::Value> = host
            .failures()
            .iter()
            .map(|(path, e)| {
                serde_json::json!({
                    "path": path.display().to_string(),
                    "error": e.to_string(),
                })
            })
            .collect();
        let report = serde_json::json!({
            "dir": host.dir().display().to_string(),
            "usable": !host.is_empty(),
            "plugins": plugins,
            "codecs": host.codecs().iter().map(|r| serde_json::json!({
                "codec": r.codec,
                "plugin": r.plugin.display().to_string(),
                "family": r.family,
                "default_mode": r.default_mode,
            })).collect::<Vec<_>>(),
            "unavailable": unavailable,
        });
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => return fail(&format!("cannot serialise the bridge probe: {e}")),
        }
    } else {
        for line in host.report_lines() {
            println!("{line}");
        }
    }
    ExitCode::SUCCESS
}

// ---------------------------------------------------------------------------
// Container ingest for the bridge path.
//
// The installed plugins parse TrueHD sync words, not Matroska. Handed a raw
// `.mka`/`.mkv`, the Dolby plugin reads the EBML header as a TrueHD frame,
// decodes ~0.755 s, then fails (`restart_sync_word must be 0x31EA…`,
// `quantiser_step_size must not exceed huff_lsbs`) and stops. The seam here
// demuxes the selected object stream with ffmpeg to a private `.thd` and hands
// the plugin an elementary stream, which is exactly what the installed plugin
// was built for. The extracted stream is read in 64 KiB chunks, never whole.
// ---------------------------------------------------------------------------

/// One report's `demux` field: the container seam's provenance, or `null`
/// for a raw elementary stream that never touched ffmpeg.
fn demux_json(demux: Option<&abras_spatial::DemuxInfo>) -> serde_json::Value {
    match demux {
        Some(d) => serde_json::json!({
            "container": d.container,
            "stream": format!("0:a:{}", d.stream),
            "codec": d.codec,
            "elementary_bytes": d.elementary_bytes,
        }),
        None => serde_json::Value::Null,
    }
}

fn bridge_decode_files(cli: &Cli) -> ExitCode {
    let host = abras_bridge::BridgeHost::probe(&cli.bridge_path);
    if host.is_empty() {
        return fail(&host.absence_message());
    }
    let items = batch::discover(&cli.input, cli.out_dir.as_deref(), "wav", true);
    if items.is_empty() {
        return fail(&format!(
            "no audio files found in {}",
            cli.input
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let mut reports = Vec::new();
    for item in &items {
        match bridge_decode_one(&cli.bridge_path, &item.src, &item.dst, cli.stream) {
            Ok(report) => reports.push(report),
            Err(e) => return fail(&format!("{}: {e}", item.src.display())),
        }
    }
    if cli.json {
        for report in &reports {
            match serde_json::to_string(report) {
                Ok(s) => println!("{s}"),
                Err(e) => return fail(&format!("cannot serialise the decode report: {e}")),
            }
        }
    } else if !cli.quiet {
        for report in &reports {
            println!(
                "decoded {} -> {} [{} / {}] {} frame(s), {} sample(s), {} OAMD frame(s)",
                report["source"].as_str().unwrap_or("?"),
                report["wav"].as_str().unwrap_or("?"),
                report["plugin"].as_str().unwrap_or("?"),
                report["codec"].as_str().unwrap_or("?"),
                report["frames"].as_u64().unwrap_or(0),
                report["samples"].as_u64().unwrap_or(0),
                report["oamd_frames"].as_u64().unwrap_or(0),
            );
        }
    }
    ExitCode::SUCCESS
}

/// Writes the plugin's decoded PCM to `<stem>.bridge.wav` and collects the
/// OAMD sidecar records. The record schema comes from the shared seam, so the
/// CLI and the GUI queue write identical sidecars.
struct DecodeWavSink {
    wav_path: PathBuf,
    writer: Option<abras_core::wav::WavWriter>,
    pcm_bytes: Vec<u8>,
    rate: u32,
    channels: u32,
    frames: u64,
    samples: u64,
    oamd_frames: u64,
    metadata: Vec<serde_json::Value>,
}

impl abras_spatial::DecodeSink for DecodeWavSink {
    fn begin(&mut self, info: &abras_spatial::StreamInfo) -> Result<(), abras_spatial::AtmosError> {
        self.rate = info.sample_rate;
        self.channels = info.channels;
        if let Some(parent) = self.wav_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| abras_spatial::AtmosError::Io {
                path: parent.to_path_buf(),
                detail: e.to_string(),
            })?;
        }
        // The bridge names every plane, so the WAV can carry the real mask
        // instead of a guess from the channel count. `None` keeps the
        // documented count default; `Some(0)` is an explicit "unspecified"
        // for a set a WFX mask cannot name (objects, repeats, count mismatch).
        let mask = if decode_wav_mask_sabotage() {
            None
        } else {
            decode_wav_mask(&info.channel_labels, info.channels)
        };
        self.writer = Some(
            abras_core::wav::WavWriter::create(
                &self.wav_path,
                info.sample_rate,
                info.channels as u16,
                24,
                false,
                mask,
            )
            .map_err(|e| abras_spatial::AtmosError::Io {
                path: self.wav_path.clone(),
                detail: e.to_string(),
            })?,
        );
        Ok(())
    }

    fn block(
        &mut self,
        block: &abras_spatial::DecodedBlock<'_>,
    ) -> Result<(), abras_spatial::AtmosError> {
        pcm24_into(&mut self.pcm_bytes, block.pcm);
        self.writer
            .as_mut()
            .expect("begin creates the writer")
            .write(&self.pcm_bytes)
            .map_err(|e| abras_spatial::AtmosError::Io {
                path: self.wav_path.clone(),
                detail: e.to_string(),
            })?;
        self.frames += 1;
        self.samples += block.pcm.len() as u64;
        self.oamd_frames += block.metadata.len() as u64;
        self.metadata.push(block.record().to_json());
        Ok(())
    }

    fn finish(
        &mut self,
        _report: &abras_spatial::DecodeReport,
    ) -> Result<(), abras_spatial::AtmosError> {
        Ok(())
    }
}

/// WFX speaker a decoded channel label names, or `None` when the label has no
/// WFX bit this build models.
///
/// `Ls`/`Rs` are the surround (side) pair, `SL`/`SR`; `Lb`/`Rb` are the back
/// pair, `BL`/`BR`. That is the pairing a 7.1.4 bed uses (`L R C LFE Ls Rs Lb
/// Rb Tfl Tfr Tbl Tbr` -> `0x2d63f`). Objects and labels with no WFX position
/// (LFE2, Tsl/Tsr, Lsc/Rsc, Lsd/Rsd, Lw/Rw, Lh/Rh, Ch, Lhs/Rhs, Unknown)
/// return `None`, which forces the mask to "unspecified" instead of a guess.
fn wfx_speaker_for_label(label: abras_bridge::ChannelLabel) -> Option<Speaker> {
    use abras_bridge::ChannelLabel as L;
    Some(match label {
        L::L => Speaker::Fl,
        L::R => Speaker::Fr,
        L::C => Speaker::Fc,
        L::LFE => Speaker::Lfe,
        L::Ls => Speaker::Sl,
        L::Rs => Speaker::Sr,
        L::Lb => Speaker::Bl,
        L::Rb => Speaker::Br,
        L::Cb => Speaker::Bc,
        L::Tc => Speaker::Tc,
        L::Tfl => Speaker::Tfl,
        L::Tfc => Speaker::Tfc,
        L::Tfr => Speaker::Tfr,
        L::Tbl => Speaker::Tbl,
        L::Tbr => Speaker::Tbr,
        _ => return None,
    })
}

/// The WFX mask implied by a decoded frame's channel labels.
///
/// `None` means the labels are absent: keep the documented count default.
/// `Some(0)` means labels are present but cannot describe this stream: an
/// object label, a repeated position, a count disagreement, or a label order
/// that is not ascending by WFX bit; the file must claim no layout instead of
/// inheriting a count-based guess.
/// `Some(mask)` means every plane mapped to a distinct modelled position, in
/// ascending bit order.
///
/// The order clause is the same rule as [`bed_header_mask`]: a
/// `WAVEFORMATEXTENSIBLE` `dwChannelMask` names a set **and an order** —
/// readers, ffmpeg included, emit the planes in ascending mask-bit order. The
/// samples here arrive in label order, and a decoder labels a 7.1.4 bed
/// `L R C LFE Ls Rs Lb Rb Tfl Tfr Tbl Tbr` (side surrounds before back
/// surrounds, slots 9,10 then 4,5). Writing `0x2d63f` for that stream would
/// tell every reader that plane 4 is `BL` when it holds `SL`, so the truthful
/// answer is "unspecified".
///
/// Sabotage `ABRAS_SABOTAGE_DECODE_MASK_ORDER=1` skips the order guard and
/// returns the raw bit-OR, so the decode-mask table test goes red.
fn decode_wav_mask(labels: &[abras_bridge::ChannelLabel], channels: u32) -> Option<u32> {
    if labels.is_empty() {
        return None;
    }
    if labels.len() != channels as usize {
        return Some(0);
    }
    let mut mask = 0u32;
    let mut previous = 0u32;
    let check_order = !decode_mask_order_sabotage();
    for &label in labels {
        let Some(speaker) = wfx_speaker_for_label(label) else {
            return Some(0);
        };
        let bit = speaker.bit();
        if mask & bit != 0 {
            // A mask carries one bit per channel; a repeated position cannot
            // describe this stream.
            return Some(0);
        }
        if check_order && bit < previous {
            // A descending step means the header would relabel this plane.
            return Some(0);
        }
        previous = bit;
        mask |= bit;
    }
    Some(mask)
}

/// `ABRAS_SABOTAGE_DECODE_MASK_ORDER=1` skips the ascending-order guard in
/// [`decode_wav_mask`], so a non-ascending label order claims the raw bit-OR
/// again and the decode-mask table test goes red.
#[cfg(test)]
fn decode_mask_order_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_DECODE_MASK_ORDER"))
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn decode_mask_order_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_DECODE_WAV_MASK=1|true` reverts the sink to the old
/// count-based guess (`mask = None`), so the label-driven header loses its
/// label-derived mask. Bound by `bridge_wav_mask_follows_the_channel_labels`:
/// with the switch set its ascending 7.1.4 row writes 0 instead of `0x2d63f`
/// and the test exits 101; unset it exits 0.
#[cfg(test)]
fn decode_wav_mask_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_DECODE_WAV_MASK")
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn decode_wav_mask_sabotage() -> bool {
    false
}

#[cfg(test)]
mod easy_cli_args;

#[cfg(test)]
mod decode_wav_mask_tests {
    use super::*;
    use abras_bridge::ChannelLabel as L;

    fn stream(labels: Vec<L>) -> abras_spatial::StreamInfo {
        abras_spatial::StreamInfo {
            sample_rate: 48_000,
            channels: labels.len() as u32,
            channel_labels: labels,
            plugin: PathBuf::from("/nonexistent/bridge.so"),
            codec: "truehd".to_string(),
            coordinate_format: abras_bridge::CoordinateFormat::Cartesian,
            demux: None,
        }
    }

    /// Drive the sink exactly as a decode does, then read both the raw
    /// `dwChannelMask` field (bytes 40..44 of the 68-byte extensible header)
    /// and the parsed view back.
    fn written_mask(tag: &str, labels: Vec<L>) -> (Option<u32>, u32) {
        let path = std::env::temp_dir().join(format!(
            "abras_bridge_mask_{}_{tag}.wav",
            std::process::id()
        ));
        let mut sink = DecodeWavSink {
            wav_path: path.clone(),
            writer: None,
            pcm_bytes: Vec::new(),
            rate: 0,
            channels: 0,
            frames: 0,
            samples: 0,
            oamd_frames: 0,
            metadata: Vec::new(),
        };
        abras_spatial::DecodeSink::begin(&mut sink, &stream(labels))
            .expect("begin writes the header");
        sink.writer
            .take()
            .expect("begin created the writer")
            .finish()
            .expect("finish patches the sizes");
        let bytes = std::fs::read(&path).expect("read the bridge WAV back");
        assert_eq!(
            bytes.len(),
            68,
            "twelve channels use the 68-byte extensible header"
        );
        let raw = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
        let (info, _) = abras_core::wav::read_info(&path).expect("parse the bridge WAV");
        std::fs::remove_file(&path).ok();
        (info.mask, raw)
    }

    /// One row per label order: case, labels, expected [`decode_wav_mask`].
    ///
    /// A `dwChannelMask` implies ascending-bit plane order to every reader, so
    /// a label order that is not ascending must claim no mask (`Some(0)`). The
    /// 7.1/7.1.4 decoder order — `Ls Rs` before `Lb Rb`, slots 9,10 then 4,5 —
    /// is exactly that case: writing `0x2d63f` for it would relabel planes 4/5
    /// as `BL BR` while they carry `SL SR`. Ascending rows declare their set;
    /// labels this build cannot place (the BS.2051 extensions and the object
    /// labels) can never claim a mask.
    ///
    /// Sabotage `ABRAS_SABOTAGE_DECODE_MASK_ORDER=1` skips the order guard, so
    /// every non-ascending row goes red.
    #[test]
    fn decode_wav_mask_table_pins_the_ffmpeg_order() {
        use abras_bridge::ChannelLabel as L;
        // case, labels, expected mask (Some(0) = claim no layout).
        let table: [(&str, &[L], Option<u32>); 11] = [
            ("stereo ascending", &[L::L, L::R], Some(0x3)),
            ("stereo reversed", &[L::R, L::L], Some(0)),
            (
                "5.1 back-pair ascending",
                &[L::L, L::R, L::C, L::LFE, L::Lb, L::Rb],
                Some(0x3f),
            ),
            (
                "5.1 side-pair ascending",
                &[L::L, L::R, L::C, L::LFE, L::Ls, L::Rs],
                Some(0x60f),
            ),
            (
                "5.1 side-pair reversed",
                &[L::L, L::R, L::C, L::LFE, L::Rs, L::Ls],
                Some(0),
            ),
            (
                "7.1 ascending",
                &[L::L, L::R, L::C, L::LFE, L::Lb, L::Rb, L::Ls, L::Rs],
                Some(0x63f),
            ),
            (
                "7.1 decoder order",
                &[L::L, L::R, L::C, L::LFE, L::Ls, L::Rs, L::Lb, L::Rb],
                Some(0),
            ),
            (
                "7.1.4 ascending",
                &[
                    L::L,
                    L::R,
                    L::C,
                    L::LFE,
                    L::Lb,
                    L::Rb,
                    L::Ls,
                    L::Rs,
                    L::Tfl,
                    L::Tfr,
                    L::Tbl,
                    L::Tbr,
                ],
                Some(0x2d63f),
            ),
            (
                "7.1.4 decoder order",
                &[
                    L::L,
                    L::R,
                    L::C,
                    L::LFE,
                    L::Ls,
                    L::Rs,
                    L::Lb,
                    L::Rb,
                    L::Tfl,
                    L::Tfr,
                    L::Tbl,
                    L::Tbr,
                ],
                Some(0),
            ),
            (
                // The largest subset of the WFX 9.1.6 set the label vocabulary
                // can name (this build has no FLC/FRC/TBC labels).
                "9.1.6 wfx nameable subset",
                &[
                    L::L,
                    L::R,
                    L::C,
                    L::LFE,
                    L::Lb,
                    L::Rb,
                    L::Ls,
                    L::Rs,
                    L::Tfl,
                    L::Tfc,
                    L::Tfr,
                    L::Tbl,
                    L::Tbr,
                ],
                Some(0x2f63f),
            ),
            (
                // The exact BS.2051 set needs Lw/Rw/Tsl/Tsr, which this build
                // cannot place, so it can never claim a mask.
                "9.1.6 exact labels",
                &[
                    L::L,
                    L::R,
                    L::C,
                    L::LFE,
                    L::Lw,
                    L::Rw,
                    L::Ls,
                    L::Rs,
                    L::Lb,
                    L::Rb,
                    L::Tfl,
                    L::Tfr,
                    L::Tsl,
                    L::Tsr,
                    L::Tbl,
                    L::Tbr,
                ],
                Some(0),
            ),
        ];
        for (case, labels, expected) in table {
            assert_eq!(
                decode_wav_mask(labels, labels.len() as u32),
                expected,
                "{case}: decode_wav_mask"
            );
            let bits: Option<Vec<u32>> = labels
                .iter()
                .map(|&label| wfx_speaker_for_label(label).map(|speaker| speaker.bit()))
                .collect();
            if let (Some(bits), Some(mask)) = (bits, expected.filter(|mask| *mask != 0)) {
                let mut sorted = bits.clone();
                sorted.sort_unstable();
                assert_eq!(
                    bits, sorted,
                    "{case}: a declared mask implies ascending order"
                );
                let mut distinct = sorted.clone();
                distinct.dedup();
                assert_eq!(
                    distinct.len(),
                    bits.len(),
                    "{case}: a declared mask implies one plane per position"
                );
                let or = bits.iter().fold(0u32, |mask, bit| mask | *bit);
                assert_eq!(mask, or, "{case}: the declared mask is the label set");
            }
        }
    }

    /// The sink's label-driven header under the count-guess sabotage.
    ///
    /// `ABRAS_SABOTAGE_DECODE_WAV_MASK=1` makes the sink pass `mask = None` and
    /// lets `WavWriter` guess from the channel count (12 channels guesses
    /// nothing), so the ascending 7.1.4 row writes 0 instead of `0x2d63f` and
    /// this test exits 101; unset it exits 0. That is the lever's red leg.
    #[test]
    fn bridge_wav_mask_follows_the_channel_labels() {
        // A 7.1.4 stream whose labels are already in ascending WFX order:
        // back surrounds before side surrounds. The header can state the set.
        let (parsed, raw) = written_mask(
            "714_ascending",
            vec![
                L::L,
                L::R,
                L::C,
                L::LFE,
                L::Lb,
                L::Rb,
                L::Ls,
                L::Rs,
                L::Tfl,
                L::Tfr,
                L::Tbl,
                L::Tbr,
            ],
        );
        assert_eq!(
            raw, 0x2d63f,
            "an ascending 7.1.4 labelled bed must write the 7.1.4 mask"
        );
        assert_eq!(parsed, Some(0x2d63f));

        // The same set as a decoder usually labels it: side surrounds first.
        // A mask would relabel planes 4/5, so the file must claim none.
        let (parsed, raw) = written_mask(
            "714_decoder",
            vec![
                L::L,
                L::R,
                L::C,
                L::LFE,
                L::Ls,
                L::Rs,
                L::Lb,
                L::Rb,
                L::Tfl,
                L::Tfr,
                L::Tbl,
                L::Tbr,
            ],
        );
        assert_eq!(
            raw, 0,
            "a side-before-back 7.1.4 order must leave dwChannelMask unspecified"
        );
        assert_eq!(
            parsed,
            Some(0),
            "read_info reports the zero mask as unspecified for an ambiguous count"
        );

        // One object plane makes the set unrepresentable: the file must claim
        // no layout, not a count-based guess.
        let (parsed, raw) = written_mask(
            "object",
            vec![
                L::L,
                L::R,
                L::C,
                L::LFE,
                L::Ls,
                L::Rs,
                L::Lb,
                L::Rb,
                L::Tfl,
                L::Tfr,
                L::Tbl,
                L::Object,
            ],
        );
        assert_eq!(
            raw, 0,
            "an Object plane must leave dwChannelMask unspecified"
        );
        assert_eq!(
            parsed,
            Some(0),
            "read_info reports the zero mask as unspecified"
        );
    }
}

/// Decode one file through the shared spatial seam. A raw elementary stream is
/// decoded in place; a Matroska container is demuxed to a private `.thd`
/// first, so the plugin never sees EBML bytes. The plugin's own `probe` routes
/// the stream; a missing codec is a typed absence error, never a fallback.
fn bridge_decode_one(
    bridge_dir: &Path,
    src: &Path,
    dst: &Path,
    stream: usize,
) -> Result<serde_json::Value, String> {
    let stem = dst
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out".to_owned());
    let wav_path = dst.with_file_name(format!("{stem}.bridge.wav"));
    let oamd_path = dst.with_file_name(format!("{stem}.bridge.oamd.json"));
    let opts = abras_spatial::AtmosOptions {
        bridge_dir: bridge_dir.to_path_buf(),
        work_dir: dst.parent().map(Path::to_path_buf),
        stream,
    };
    let mut sink = DecodeWavSink {
        wav_path: wav_path.clone(),
        writer: None,
        pcm_bytes: Vec::new(),
        rate: 0,
        channels: 0,
        frames: 0,
        samples: 0,
        oamd_frames: 0,
        metadata: Vec::new(),
    };
    let report = match abras_spatial::decode_file(src, &opts, &mut sink) {
        Ok(report) => report,
        Err(e) => {
            let _ = std::fs::remove_file(&wav_path);
            return Err(e.to_string());
        }
    };
    let wav_bytes = match sink.writer.take() {
        Some(w) => w
            .finish()
            .map_err(|e| format!("cannot finish {}: {e}", wav_path.display()))?,
        None => 0,
    };
    let coordinate_format = abras_bridge::coordinate_format_name(report.coordinate_format);
    let sidecar = serde_json::json!({
        "source": src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        "plugin": report.plugin.display().to_string(),
        "codec": report.codec,
        "coordinate_format": coordinate_format,
        "sample_rate": sink.rate,
        "channels": sink.channels,
        "frames": report.frames,
        "samples": report.samples,
        "oamd_frames": report.oamd_frames,
        "frame_metadata": sink.metadata,
    });
    let sidecar_text = serde_json::to_string_pretty(&sidecar).map_err(|e| e.to_string())?;
    // Same temp+rename as every other sidecar: a kill mid-write must leave no
    // truncated JSON beside a complete WAV.
    write_sidecar_atomic(&oamd_path, &sidecar_text)?;
    Ok(serde_json::json!({
        "source": src.display().to_string(),
        "wav": wav_path.display().to_string(),
        "oamd": oamd_path.display().to_string(),
        "plugin": report.plugin.display().to_string(),
        "codec": report.codec,
        "coordinate_format": coordinate_format,
        "demux": demux_json(report.demux.as_ref()),
        "frames": report.frames,
        "samples": report.samples,
        "oamd_frames": report.oamd_frames,
        "wav_bytes": wav_bytes,
    }))
}

/// Full-scale value of the bridge's 24-bit-scale `i32` PCM.
const PCM24_FULL_SCALE: f64 = 8_388_608.0;

/// Quantise an `[-1, 1]` f64 bed to the bridge's 24-bit-scale `i32`, rounding
/// to nearest and clamping so summed objects cannot sign-wrap.
fn bed_pcm24(bed: &[f64]) -> Vec<i32> {
    #[cfg(test)]
    PCM_INTERMEDIATE_ALLOCS.with(|allocs| allocs.set(allocs.get() + 1));
    const MIN: f64 = -8_388_608.0;
    const MAX: f64 = 8_388_607.0;
    bed.iter()
        .map(|&x| (x * PCM24_FULL_SCALE).round().clamp(MIN, MAX) as i32)
        .collect()
}

/// Append `[-1, 1]` f64 samples as 24-bit little-endian PCM, fused straight
/// from the f64 bed: one rounding expression, both clamps, and no intermediate
/// `i32` buffer. `dst` is cleared first so its capacity survives across frames.
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_PCM_INTERMEDIATE=1`
/// restores the pre-fix `bed_pcm24` → `pcm24` two-stage path; the
/// no-intermediate-allocation test must go red under it.
fn pack_pcm24_into(dst: &mut Vec<u8>, pcm: &[f64]) {
    const MIN: f64 = -8_388_608.0;
    const MAX: f64 = 8_388_607.0;
    const MIN_I32: i32 = -(1 << 23);
    const MAX_I32: i32 = (1 << 23) - 1;
    if pcm_intermediate_sabotage() {
        *dst = pcm24(&bed_pcm24(pcm));
        return;
    }
    dst.clear();
    dst.reserve(pcm.len() * 3);
    for &x in pcm {
        let s = (x * PCM24_FULL_SCALE).round().clamp(MIN, MAX) as i32;
        let b = s.clamp(MIN_I32, MAX_I32).to_le_bytes();
        dst.extend_from_slice(&b[..3]);
    }
}

/// File-name tag for a layout (`<name>.bridge.<tag>.wav`). The two 16-channel
/// beds must not share a tag: `916bs2051` is the exact orender set and `916`
/// is the WFX set the upmixer produces.
fn layout_tag(layout: &abras_pan::Layout) -> &'static str {
    match layout.name {
        "9.1.6" => "916bs2051",
        "9.1.6-wfx" => "916",
        _ => "714",
    }
}

/// Channel mask of a layout's slots: the bed's internal identity.
///
/// The bit-OR names the set; it does not name the order. `0x2d63f` happens to
/// probe as `7.1.4`, but the exact BS.2051 mask (`0x3ed63f`) puts `FWL/FWR`
/// and `TSL/TSR` on bits 18..21, which ffmpeg calls `USR18`..`USR21` and
/// `av_channel_layout` orders by ascending bit. This value is therefore
/// reported in the JSON/sidecar (next to `speaker_slots`) and is **not** what
/// [`bed_header_mask`] writes into a WAV header.
fn layout_mask(layout: &abras_pan::Layout) -> u32 {
    layout
        .speakers
        .iter()
        .fold(0u32, |mask, speaker| mask | (1u32 << speaker.slot))
}

/// Channel mask for the bed WAV header: the layout's bit set when its stream
/// order is ascending, otherwise `Some(0)` ("unspecified").
///
/// A `WAVEFORMATEXTENSIBLE` `dwChannelMask` carries the channel set **and the
/// channel order**: readers (ffmpeg included) emit the planes in ascending
/// mask-bit order. The exact BS.2051 9.1.6 bed is written in the orender yaml
/// order — `FL FR FC LFE FWL FWR SL SR BL BR TFL TFR TSL TSR TBL TBR`, slots
/// `0 1 2 3 18 19 9 10 4 5 12 14 20 21 15 17` — which is not ascending, so a
/// header mask of `0x3ed63f` tells every reader that stream channel 4 is
/// `BL`, 6 is `SL`, 8 is `TFL`, …: the header would contradict the samples.
/// A non-ascending bed therefore writes `dwChannelMask = 0` ("unspecified");
/// its order rides on the versioned `OrderV2` entry and the sidecar's
/// `speaker_slots`. The 7.1.4 and WFX 9.1.6 beds are emitted in ascending
/// slot order, so their mask is truthful and stays.
///
/// The non-ascending answer is `Some(0)`, never `None`: [`WavWriter::create`]
/// fills a `None` mask from the channel count, and that guess is *nonzero*
/// for 6 and 8 channels (5.1 `0x3f`, 7.1 `0x63f`), so a future non-ascending
/// 6- or 8-channel bed would inherit exactly the fabricated mask this function
/// exists to refuse. `Some(0)` keeps the extensible header and states no
/// layout.
///
/// Sabotage `ABRAS_SABOTAGE_BED_HEADER_MASK=1` restores the pre-fix
/// unconditional bit-OR, so the conformance test goes red.
///
/// [`WavWriter::create`]: abras_core::wav::WavWriter::create
fn bed_header_mask(layout: &abras_pan::Layout) -> Option<u32> {
    let mask = layout_mask(layout);
    let order_is_ascending = abras_core::mask::speakers_from_mask(mask).is_some_and(|speakers| {
        speakers.len() == layout.speakers.len()
            && speakers
                .iter()
                .zip(layout.speakers)
                .all(|(core, pan)| core.slot().index() == pan.slot)
    });
    if order_is_ascending || sabotage_bed_header_mask() {
        return Some(mask);
    }
    Some(0)
}

/// Test hook: `ABRAS_SABOTAGE_BED_HEADER_MASK=1` always writes the bit-OR
/// mask, restoring the pre-fix header that mislabelled every channel of the
/// exact bed. The conformance test must go red.
#[cfg(test)]
fn sabotage_bed_header_mask() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_BED_HEADER_MASK"))
}

#[cfg(not(test))]
#[inline]
fn sabotage_bed_header_mask() -> bool {
    false
}

/// Render the written bed through the ordinary render entry point. The bed is
/// an ordinary layout-tagged WAV, so every `--mode`, HRTF/plus, limiter and
/// output setting in `cfg` applies unchanged; only the channel order was forced
/// to the bed's own slots by the caller.
fn render_bed(
    bed: &Path,
    dst: &Path,
    cfg: &RenderCfg,
    tools: &Tools,
    caps: &Caps,
    cancel: &Arc<AtomicBool>,
) -> Result<pipeline::Report, String> {
    let mut opts = pipeline::RenderOpts::new(tools, caps);
    // The same cooperative token the batch hands every render: Ctrl-C stops the
    // DSP loop at its next block and the staged output never takes the name.
    opts.cancel = Some(cancel.clone());
    pipeline::render_file(bed, dst, cfg, &opts)
        .map_err(|e| format!("the bed {} could not be rendered: {e}", bed.display()))
}

// ---- transaural crosstalk cancellation (--xtc / --xtc-stereo) ----------------
//
// Both modes are file paths: decode the two channels to f64, run the 2x2 XTC
// processor, then encode through the ordinary output settings. `--xtc` first
// renders the full binaural chain (room, SOFA, limiter) to a float WAV stage
// and feeds that to the canceller; `--xtc-stereo` skips the
// binaural render entirely and processes a plain two-channel input.

fn xtc_render_files(cli: &Cli, tools: &Tools, caps: &Caps) -> ExitCode {
    match xtc_render_impl(cli, tools, caps) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => fail(&e),
    }
}

fn xtc_render_impl(cli: &Cli, tools: &Tools, caps: &Caps) -> Result<(), String> {
    if cli.monitor {
        return Err(
            "--xtc/--xtc-stereo write files; --monitor is the live path and cannot be \
             combined with them"
                .into(),
        );
    }
    if cli.xtc_stereo {
        xtc_stereo_reject_binaural_flags(cli)?;
    }
    // The ordinary render's pre-flight, in every mode: a bad format, limiter,
    // upmix, enhance, unmask, Plus or IR setting must be refused here exactly
    // as it is without XTC, not reach a half-applied chain.
    let cfg = cli.render_cfg()?;
    if !xtc_skip_validation_sabotage() {
        validate_render_cfg(&cfg, caps, true)?;
    }
    let render = &cfg;
    let ext = render.out.format.extension().to_string();
    if ext.is_empty() {
        return Err(
            "--xtc/--xtc-stereo need a file format; use --format flac or --format wav".into(),
        );
    }
    let items = batch::discover(&cli.input, cli.out_dir.as_deref(), &ext, true);
    if items.is_empty() {
        return Err(format!(
            "no audio files found in {}",
            cli.input
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    for item in &items {
        if cli.xtc_stereo {
            xtc_stereo_one(cli, tools, caps, render, item)?;
        } else {
            xtc_binaural_one(cli, tools, caps, render, item)?;
        }
    }
    Ok(())
}

/// `--xtc-stereo` processes a plain two-channel stream. Settings that only the
/// binaural bed render consumes are refused by name instead of being silently
/// dropped the way the old shadow configuration dropped them.
fn xtc_stereo_reject_binaural_flags(cli: &Cli) -> Result<(), String> {
    if cli.upmix {
        return Err(
            "--xtc-stereo processes the two input channels; --upmix builds a 7.1 bed and is \
             available only on the binaural --xtc path"
                .into(),
        );
    }
    if !matches!(cli.room, RoomChoice::Anechoic) || cli.room_json.is_some() {
        return Err(
            "--xtc-stereo processes the input as plain stereo; --room/--room-json select a \
             binaural room render, which only the --xtc path runs"
                .into(),
        );
    }
    if cli.head_mesh.is_some() {
        return Err(
            "--xtc-stereo cancels crosstalk from a measured SOFA set or the sphere model; \
             --head-mesh builds a BEM head and is available only on the binaural --xtc path"
                .into(),
        );
    }
    if cli.input_ambisonic {
        return Err(
            "--xtc-stereo needs a two-channel input; --input-ambisonic decodes an order-7 bus \
             and is available only on the binaural --xtc path"
                .into(),
        );
    }
    // `--masked-magls` picks the paper notch mask for the MagLS room decoder.
    // `--xtc-stereo` never builds that decoder: its canceller runs on the
    // nearest measured HRIRs, where the mask has no effect. Refuse the flag
    // rather than accept a no-op; the binaural `--xtc` path honours it through
    // its room/binaural render.
    // SABOTAGE (env-gated, test-only): accept the inert flag again, restoring
    // the old silent no-op so the refusal test can be shown red.
    if cli.masked_magls && !xtc_allow_inert_masked_magls_sabotage() {
        return Err(
            "--xtc-stereo runs the canceller on the nearest measured HRIRs; --masked-magls \
             selects the MagLS room-decoder mask, which this mode never builds. Drop the flag \
             or use the binaural --xtc path, which honours it"
                .into(),
        );
    }
    Ok(())
}

fn xtc_config(cli: &Cli, rate: u32) -> XtcConfig {
    XtcConfig {
        sample_rate: rate as f64,
        span_deg: cli.xtc_span_deg.unwrap_or(20.0),
        dist_m: cli.xtc_dist_m.unwrap_or(0.9),
        reg_beta: cli.xtc_reg_beta.unwrap_or(0.02),
        bass_hz: cli.xtc_bass_hz.unwrap_or(120.0),
        // `engine.xtc.osd` selects the SVD σ_min floor in the design preview;
        // a profile that states it comes through `profile::apply`. The flags
        // have no counterpart, so an absent statement keeps the 0.03 default.
        sigma_floor: match cli.profile_xtc_osd {
            Some(false) => 0.0,
            _ => 0.03,
        },
        ..XtcConfig::default()
    }
}

fn xtc_processor(cli: &Cli, render: &RenderCfg, rate: u32) -> Result<XtcProcessor, String> {
    let cfg = xtc_config(cli, rate);
    let Some(path) = &cli.sofa else {
        return XtcProcessor::from_sphere(&cfg).map_err(|e| e.to_string());
    };
    // Both modes read the measured set through the same loader, so
    // --sofa-itd-radius-mm, --sofa-source-radius-mm and --masked-magls are
    // applied instead of being silently dropped in the stereo mode, which used
    // to read the SOFA directly and ignore them.
    let head = abras_core::plus::MeasuredHead::load(
        path,
        rate,
        render.plus.sofa_itd_radius_m,
        render.plus.sofa_source_radius_m,
        render.plus.masked_magls,
    )?;
    let span = cfg.span_deg.to_radians();
    let dirs = [
        [span.cos(), span.sin(), 0.0],
        [span.cos(), -span.sin(), 0.0],
    ];
    let pairs = head.nearest_hrirs(&dirs, cfg.taps);
    let speakers = [
        SpeakerHrir {
            left: pairs[0].0.clone(),
            right: pairs[0].1.clone(),
        },
        SpeakerHrir {
            left: pairs[1].0.clone(),
            right: pairs[1].1.clone(),
        },
    ];
    XtcProcessor::from_hrirs(&cfg, &speakers).map_err(|e| e.to_string())
}

fn xtc_stereo_one(
    cli: &Cli,
    tools: &Tools,
    caps: &Caps,
    render: &RenderCfg,
    item: &Item,
) -> Result<(), String> {
    let (mut samples, rate) = xtc_stereo_input(tools, caps, render, item)?;
    let mut processor = xtc_processor(cli, render, rate)?;
    processor
        .process_interleaved(&mut samples)
        .map_err(|e| e.to_string())?;
    // The stereo chain rejoins the normal order after XTC: enhance -> unmask ->
    // mastering (dc/gain/limiter -> meter -> quantize).
    let samples = xtc_stereo_dsp(render, rate, samples)?;
    let master = xtc_write(tools, caps, render, &item.src, &item.dst, rate, &samples)?;
    xtc_line(cli, item, rate, processor.report(), &master);
    Ok(())
}

/// Decode a two-channel input through the ordinary input stage: the same
/// ffmpeg graph a normal render builds. `--rate` (libsoxr before the DSP),
/// `--ir`, `--resample-dither`/`--resample-depth`, `--cheby` and the stream
/// selection therefore apply in the stereo XTC mode exactly as they do without
/// it, instead of being ignored by a bare `-ac 2 -ar <source>` decode.
fn xtc_stereo_input(
    tools: &Tools,
    caps: &Caps,
    render: &RenderCfg,
    item: &Item,
) -> Result<(Vec<f64>, u32), String> {
    let info = probe_audio(tools, &item.src, render.stream).map_err(|e| e.to_string())?;
    if info.channels != 2 {
        return Err(format!(
            "--xtc-stereo needs a two-channel input; {} has {} channels",
            item.src.display(),
            info.channels
        ));
    }
    let mut input_cfg = render.clone();
    // SABOTAGE (env-gated, test-only): restore the old decode that ignored
    // --rate / --ir, so the flag tests can be shown red.
    if xtc_skip_rate_sabotage() {
        input_cfg.resample.enable = false;
    }
    if xtc_skip_ir_sabotage() {
        input_cfg.ir.enable = false;
    }
    let work_rate = abras_core::stages::effective_input_rate(&input_cfg, &info);
    let ir_info = if input_cfg.ir.enable {
        if !caps.afir {
            return Err(
                "this ffmpeg build has no 'afir' filter, so IR calibration is unavailable".into(),
            );
        }
        let path = input_cfg
            .ir
            .file
            .as_ref()
            .ok_or_else(|| "IR calibration is enabled but no IR file is set".to_string())?;
        if !path.is_file() {
            return Err(format!("--ir {} does not exist", path.display()));
        }
        let ir = probe_audio(tools, path, 0).map_err(|e| e.to_string())?;
        if ir.sample_rate != work_rate && !caps.soxr {
            return Err(
                "this ffmpeg build has no libsoxr, so the IR cannot be resampled to the \
                 working rate"
                    .into(),
            );
        }
        Some(ir)
    } else {
        None
    };
    if !caps.soxr && work_rate != info.sample_rate {
        return Err("this ffmpeg build has no libsoxr, so --rate is unavailable".into());
    }
    let (args, work_rate, channels) = abras_core::stages::input_args(
        &input_cfg,
        &info,
        abras_core::dsp::MASK_STEREO,
        &item.src,
        ir_info.as_ref(),
    )
    .map_err(|e| e.to_string())?;
    if channels != 2 {
        return Err(format!(
            "--xtc-stereo decoded {} channels; exactly two are required",
            channels
        ));
    }
    let out = Command::new(&tools.ffmpeg)
        .args(&args)
        .output()
        .map_err(|e| format!("ffmpeg decode {}: {e}", item.src.display()))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg could not decode {}: {}",
            item.src.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    if out.stdout.len() % (8 * channels) != 0 {
        return Err(format!(
            "ffmpeg returned {} bytes of f64le from {}, not a whole number of frames",
            out.stdout.len(),
            item.src.display()
        ));
    }
    let mut samples = Vec::with_capacity(out.stdout.len() / 8);
    for bytes in out.stdout.as_chunks::<8>().0 {
        samples.push(f64::from_le_bytes(*bytes));
    }
    Ok((samples, work_rate))
}

/// The stereo-mode DSP stages a normal render runs between its DSP and the
/// mastering tail: `--enhance` then `--unmask`, tails included. XTC has already
/// run on the plain stereo signal, so this is where the chain rejoins the
/// ordinary order (`XTC -> enhance -> unmask -> limit -> quantize -> meter`).
fn xtc_stereo_dsp(render: &RenderCfg, rate: u32, samples: Vec<f64>) -> Result<Vec<f64>, String> {
    let enhance_on = render.enhance.is_enabled() && !xtc_skip_enhance_sabotage();
    let unmask_on = render.unmask.enable && !xtc_skip_unmask_sabotage();
    if !enhance_on && !unmask_on {
        return Ok(samples);
    }
    let frames = samples.len() / 2;
    let left: Vec<f64> = samples.iter().step_by(2).copied().collect();
    let right: Vec<f64> = samples.iter().skip(1).step_by(2).copied().collect();
    let mut enhancer =
        enhance_on.then(|| abras_core::enhance::EnhanceProcessor::new(rate, render.enhance));
    let mut unmasker =
        unmask_on.then(|| abras_core::unmask::UnmaskEq::new(render.unmask.clone(), rate));
    let block = render.block.clamp(1, 1 << 20);
    let mut out_l = Vec::with_capacity(frames + block);
    let mut out_r = Vec::with_capacity(frames + block);
    let mut stage_l = Vec::new();
    let mut stage_r = Vec::new();
    for start in (0..frames).step_by(block) {
        let end = (start + block).min(frames);
        let (mut block_l, mut block_r) = (left[start..end].to_vec(), right[start..end].to_vec());
        if let Some(e) = enhancer.as_mut() {
            e.process(&mut block_l, &mut block_r);
        }
        if let Some(u) = unmasker.as_mut() {
            stage_l.clear();
            stage_r.clear();
            u.process(&block_l, &block_r, &mut stage_l, &mut stage_r);
            out_l.extend_from_slice(&stage_l);
            out_r.extend_from_slice(&stage_r);
        } else {
            out_l.extend_from_slice(&block_l);
            out_r.extend_from_slice(&block_r);
        }
    }
    if let Some(e) = enhancer.as_mut() {
        let (tail_l, tail_r) = e.flush();
        if !tail_l.is_empty() {
            if let Some(u) = unmasker.as_mut() {
                stage_l.clear();
                stage_r.clear();
                u.process(&tail_l, &tail_r, &mut stage_l, &mut stage_r);
                out_l.extend_from_slice(&stage_l);
                out_r.extend_from_slice(&stage_r);
            } else {
                out_l.extend_from_slice(&tail_l);
                out_r.extend_from_slice(&tail_r);
            }
        }
    }
    if let Some(u) = unmasker.as_mut() {
        stage_l.clear();
        stage_r.clear();
        u.flush(&mut stage_l, &mut stage_r);
        out_l.extend_from_slice(&stage_l);
        out_r.extend_from_slice(&stage_r);
    }
    let n = out_l.len().min(out_r.len());
    let mut interleaved = Vec::with_capacity(n * 2);
    for i in 0..n {
        interleaved.push(out_l[i]);
        interleaved.push(out_r[i]);
    }
    Ok(interleaved)
}

fn xtc_binaural_one(
    cli: &Cli,
    tools: &Tools,
    caps: &Caps,
    render: &RenderCfg,
    item: &Item,
) -> Result<(), String> {
    if item.dst.exists() && !render.out.overwrite {
        return Err(format!(
            "{} exists; pass --force to overwrite it",
            item.dst.display()
        ));
    }
    let stage_path = xtc_stage_path(&item.dst);
    let _guard = TempXtcStage(stage_path.clone());
    let mut stage = render.clone();
    stage.out.format = OutFormat::Wav;
    stage.out.depth = BitDepth::F32;
    stage.out.dither = Dither::None;
    stage.out.copy_metadata = false;
    stage.out.overwrite = true;
    stage.out.resample = None;
    // XTC runs before the mastering tail, so the binaural stage must not
    // limit, trim or block DC: the delivered chain stays
    // limit -> quantize -> meter, and the ceiling is asserted on the signal
    // XTC actually produced. There is deliberately no switch that restores the
    // old stage limiter: an extra pre-limiter leaves the delivered ceiling
    // intact (the final limiter still runs), so no assertion can discriminate
    // it, and a non-discriminating sabotage switch would be a false test.
    stage.limiter.enable = false;
    stage.dc_block = false;
    stage.output_gain_db = 0.0;
    let opts = RenderOpts::new(tools, caps);
    pipeline::render_file(&item.src, &stage_path, &stage, &opts)
        .map_err(|e| format!("{}: the binaural render failed: {e}", item.src.display()))?;
    let info = probe_audio(tools, &stage_path, 0).map_err(|e| e.to_string())?;
    let rate = info.sample_rate;
    let mut processor = xtc_processor(cli, render, rate)?;
    let mut samples = decode_stereo(tools, &stage_path, rate)?;
    processor
        .process_interleaved(&mut samples)
        .map_err(|e| e.to_string())?;
    let master = xtc_write(tools, caps, render, &item.src, &item.dst, rate, &samples)?;
    xtc_line(cli, item, rate, processor.report(), &master);
    Ok(())
}

/// What the mastering tail measured, so the XTC line reports the delivered
/// signal rather than only the canceller's own prediction.
struct XtcMasteringReport {
    true_peak_dbtp: f64,
    integrated_lufs: Option<f64>,
    limiter: Option<abras_core::limiter::Report>,
}

/// The mastering tail a normal render applies after its DSP: DC blocker,
/// output gain, limiter, true-peak/loudness metering, then the in-app
/// quantizer. XTC runs before it, so the delivered chain is exactly
/// `limit -> quantize -> meter`; the limiter comes from
/// [`pipeline::PreviewChain`], the same type the file render and the live
/// preview run, so the ceiling is the same ceiling.
struct XtcMastering {
    chain: pipeline::PreviewChain,
    tp: TruePeak,
    loudness: LoudnessMeter,
    grid: Option<PcmQuantizer>,
    meter: bool,
}

impl XtcMastering {
    fn new(cfg: &RenderCfg, rate: u32) -> Self {
        let mut mastering = cfg.clone();
        // SABOTAGE (env-gated, test-only): drop the gain / limiter / dither /
        // metering legs one at a time, restoring the old chain that dropped
        // them, so each flag test can be shown red.
        if xtc_skip_gain_sabotage() {
            mastering.output_gain_db = 0.0;
        }
        if xtc_skip_final_limiter_sabotage() {
            mastering.limiter.enable = false;
        }
        let grid = if xtc_skip_dither_sabotage() {
            None
        } else if mastering.out.in_app_quantize(rate) {
            PcmQuantizer::new(mastering.out.depth, mastering.out.dither, rate)
        } else {
            None
        };
        let meter = !xtc_skip_meter_sabotage();
        Self {
            chain: pipeline::PreviewChain::new(&mastering, rate, false),
            tp: TruePeak::new(mastering.true_peak, 2),
            loudness: LoudnessMeter::new(rate),
            grid,
            meter,
        }
    }

    /// Block dc, stage the level, limit, measure, then round/dither — the
    /// pipeline's own order. Quantization is after the meter, where a normal
    /// render does it, so the metered stream is the pre-grid stream.
    fn process(&mut self, left: &mut [f64], right: &mut [f64]) {
        self.chain.process(left, right);
        if self.meter {
            self.tp.push_ch(0, left);
            self.tp.push_ch(1, right);
            self.loudness.push(left, right);
        }
        if let Some(grid) = self.grid.as_mut() {
            grid.process(left, right);
        }
    }

    /// Drain the limiter's delay line, meter and quantize it, and append it to
    /// the encoder stream. Every trailing sample is ceiling-protected, exactly
    /// like the normal render's `PeakStage::finish_input`.
    fn finish(&mut self, bytes: &mut Vec<u8>) {
        let mut tail = self
            .chain
            .limiter_mut()
            .map(abras_core::limiter::Limiter::flush)
            .unwrap_or_default();
        if let [tail_l, tail_r, ..] = tail.as_mut_slice()
            && !tail_l.is_empty()
        {
            if self.meter {
                self.tp.push_ch(0, tail_l);
                self.tp.push_ch(1, tail_r);
                self.loudness.push(tail_l, tail_r);
            }
            if let Some(grid) = self.grid.as_mut() {
                grid.process(tail_l, tail_r);
            }
            for (l, r) in tail_l.iter().zip(tail_r.iter()) {
                bytes.extend_from_slice(&l.to_le_bytes());
                bytes.extend_from_slice(&r.to_le_bytes());
            }
        }
        if self.meter {
            self.tp.drain();
        }
    }

    fn report(&self) -> XtcMasteringReport {
        XtcMasteringReport {
            true_peak_dbtp: self.tp.dbtp(),
            integrated_lufs: self.loudness.summarize(self.tp.dbtp()).integrated_lufs,
            limiter: self.chain.limiter().map(|l| l.report()),
        }
    }
}

fn xtc_line(cli: &Cli, item: &Item, rate: u32, report: &XtcReport, master: &XtcMasteringReport) {
    if cli.quiet {
        return;
    }
    let limiter = master.limiter.as_ref();
    if cli.json {
        println!(
            "{}",
            serde_json::json!({
                "src": item.src,
                "dst": item.dst,
                "rate": rate,
                "span_deg": report.span_deg,
                "dist_m": report.dist_m,
                "bass_hz": report.bass_hz,
                "latency_samples": report.modeling_delay_samples,
                "separation_db": report.predicted_separation_db,
                "flatness_db": report.predicted_flatness_db,
                "max_gain_db": report.max_filter_gain_db,
                "true_peak_dbtp": master.true_peak_dbtp,
                "integrated_lufs": master.integrated_lufs,
                "limiter_ceiling_db": limiter.map(|l| l.ceiling_db),
                "limiter_post_dbtp": limiter.map(|l| l.post_dbtp),
                "limiter_max_gain_reduction_db": limiter.map(|l| l.max_gain_reduction_db),
            })
        );
    } else {
        let mut line = format!(
            "XTC {} -> {}: {:.0} deg span at {:.2} m, {} Hz, separation {:.1} dB, \
             flatness {:.2} dB, latency {} samples, true peak {:+.2} dBTP",
            item.src.display(),
            item.dst.display(),
            report.span_deg,
            report.dist_m,
            rate,
            report.predicted_separation_db,
            report.predicted_flatness_db,
            report.modeling_delay_samples,
            master.true_peak_dbtp
        );
        if let Some(l) = limiter {
            if l.within_ceiling() {
                line.push_str(&format!(
                    ", limited to {:+.2} dBTP (peak reduction {:.2} dB)",
                    l.ceiling_db, l.max_gain_reduction_db
                ));
            } else {
                line.push_str(&format!(
                    ", limiter ceiling {:+.2} dBTP NOT held (post {:+.2} dBTP)",
                    l.ceiling_db, l.post_dbtp
                ));
            }
        }
        eprintln!("{line}");
    }
}

fn decode_stereo(tools: &Tools, path: &Path, rate: u32) -> Result<Vec<f64>, String> {
    let out = Command::new(&tools.ffmpeg)
        .args(["-v", "error", "-nostdin"])
        .arg("-i")
        .arg(util::ffmpeg_path_arg(path))
        .args([
            "-map",
            "0:a:0",
            "-f",
            "f64le",
            "-c:a",
            "pcm_f64le",
            "-ac",
            "2",
            "-ar",
        ])
        .arg(rate.to_string())
        .arg("-")
        .output()
        .map_err(|e| format!("ffmpeg decode {}: {e}", path.display()))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg could not decode {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    if out.stdout.len() % 8 != 0 {
        return Err(format!(
            "ffmpeg returned {} bytes of f64le from {}, not a whole number of samples",
            out.stdout.len(),
            path.display()
        ));
    }
    let mut samples = Vec::with_capacity(out.stdout.len() / 8);
    for bytes in out.stdout.as_chunks::<8>().0 {
        samples.push(f64::from_le_bytes(*bytes));
    }
    Ok(samples)
}

/// Mastering and encode for both XTC modes, with XTC already applied. The
/// output goes through the ordinary `output_args` encoder command and a
/// staging sibling, the same way a normal render writes its destination.
fn xtc_write(
    tools: &Tools,
    caps: &Caps,
    render: &RenderCfg,
    src: &Path,
    dst: &Path,
    rate: u32,
    samples: &[f64],
) -> Result<XtcMasteringReport, String> {
    if util::same_file(src, dst) {
        return Err(format!(
            "cannot work with a file and its own output being the same file: {}",
            src.display()
        ));
    }
    if dst.exists() && !render.out.overwrite {
        return Err(format!(
            "{} exists; pass --force to overwrite it",
            dst.display()
        ));
    }
    if let Some(parent) = dst.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "cannot create the output directory {}: {e}",
                parent.display()
            )
        })?;
    }
    if !samples.len().is_multiple_of(2) {
        return Err("the XTC processor returned a non-stereo sample count".into());
    }
    let frames = samples.len() / 2;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for pair in samples.as_chunks::<2>().0 {
        left.push(pair[0]);
        right.push(pair[1]);
    }
    let block = render.block.clamp(1, 1 << 20);
    let mut mastering = XtcMastering::new(render, rate);
    let mut bytes = Vec::with_capacity(samples.len() * 8 + block * 16);
    for start in (0..frames).step_by(block) {
        let end = (start + block).min(frames);
        mastering.process(&mut left[start..end], &mut right[start..end]);
        for i in start..end {
            bytes.extend_from_slice(&left[i].to_le_bytes());
            bytes.extend_from_slice(&right[i].to_le_bytes());
        }
    }
    mastering.finish(&mut bytes);
    let report = mastering.report();
    let staged = xtc_staging_path(dst);
    let args = abras_core::stages::output_args(render, rate, &staged, src, caps)
        .map_err(|e| e.to_string())?;
    if args.is_empty() {
        std::fs::remove_file(&staged).ok();
        return Err("the output format has no encoder".into());
    }
    let mut child = match Command::new(&tools.ffmpeg)
        .args(&args)
        .stdin(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) => {
            let _ = std::fs::remove_file(&staged);
            return Err(format!("ffmpeg encoder {}: {e}", dst.display()));
        }
    };
    {
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.wait();
            let _ = std::fs::remove_file(&staged);
            return Err("ffmpeg encoder has no stdin".into());
        };
        if let Err(e) = stdin.write_all(&bytes) {
            drop(stdin);
            let _ = child.wait();
            let _ = std::fs::remove_file(&staged);
            return Err(format!("writing to the ffmpeg encoder: {e}"));
        }
    }
    let status = match child.wait() {
        Ok(status) => status,
        Err(e) => {
            let _ = std::fs::remove_file(&staged);
            return Err(format!("waiting for the ffmpeg encoder: {e}"));
        }
    };
    if !status.success() {
        let _ = std::fs::remove_file(&staged);
        return Err(format!(
            "the encoder exited with {status} while writing {}",
            dst.display()
        ));
    }
    if let Err(e) = std::fs::rename(&staged, dst) {
        let _ = std::fs::remove_file(&staged);
        return Err(format!(
            "cannot rename {} to {}: {e}",
            staged.display(),
            dst.display()
        ));
    }
    Ok(report)
}

/// Sibling the XTC encoder writes before the destination takes the name. The
/// `.abras-` prefix is the ordinary render's staging prefix, so a batch never
/// mistakes a half-written file for an input.
fn xtc_staging_path(dst: &Path) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = std::ffi::OsString::from(format!(".abras-xtc-{}-{n}-", std::process::id()));
    if let Some(file) = dst.file_name() {
        name.push(file);
    }
    dst.with_file_name(name)
}

fn xtc_stage_path(dst: &Path) -> PathBuf {
    let stem = dst
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "xtc".into());
    dst.with_file_name(format!(".{stem}.xtc-{}.wav", std::process::id()))
}

/// Removes the binaural stage file however the XTC pass ends.
struct TempXtcStage(PathBuf);

impl Drop for TempXtcStage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The bed half of `--bridge-render`: the layout to pan onto and the render
/// configuration the written bed is then rendered with.
struct BedRender<'a> {
    layout: &'static abras_pan::Layout,
    cfg: &'a RenderCfg,
    extension: &'a str,
    tools: &'a Tools,
    caps: &'a Caps,
    cancel: &'a Arc<AtomicBool>,
}

/// `--bridge-render`: decode each input through an installed plugin, pan every
/// OAMD object onto the chosen virtual studio bed, write the bed and its OAMD
/// sidecar, then render that bed through the ordinary render path — the same
/// `render_file` entry point the batch uses, so `--mode`, the HRTF/plus
/// settings, the limiter and the output format all apply unchanged.
///
/// A failure after the bed is written removes the bed and sidecar: a refused
/// render leaves the output directory as it was, with no orphaned
/// intermediate.
fn bridge_render_files(cli: &Cli) -> ExitCode {
    if cli.monitor {
        return fail(
            "--bridge-render writes files through the render path; --monitor is the live \
             path and cannot be combined with it",
        );
    }
    let host = abras_bridge::BridgeHost::probe(&cli.bridge_path);
    if host.is_empty() {
        return fail(&host.absence_message());
    }
    let cfg = match cli.render_cfg() {
        Ok(cfg) => cfg,
        Err(e) => return fail(&e),
    };
    let mode = cli.bridge_mode.unwrap_or(BridgeMode::Bed);
    match mode {
        BridgeMode::Hoa7 => {
            if let Err(e) = check_bridge_hoa7(&cfg) {
                return fail(&e);
            }
        }
        BridgeMode::Hoa7Bus => {
            if let Err(e) = check_bridge_hoa7_bus(&cfg) {
                return fail(&e);
            }
        }
        BridgeMode::Bed => {}
    }
    let tools = Tools::discover();
    // The bed path writes through ffmpeg; hoa7 writes its own 24-bit WAV.
    if mode == BridgeMode::Bed && !cfg.out.format.is_null() && !tools.is_usable() {
        return fail(&format!(
            "ffmpeg/ffprobe not found ({} / {}).\n\
             Install ffmpeg with libsoxr, or point ABRAS_FFMPEG / ABRAS_FFPROBE at them.",
            tools.ffmpeg.display(),
            tools.ffprobe.display()
        ));
    }
    let caps = probe_caps(&tools);
    let items = batch::discover(&cli.input, cli.out_dir.as_deref(), "wav", true);
    if items.is_empty() {
        return fail(&format!(
            "no audio files found in {}",
            cli.input
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let layout = bridge_layout(&cli.bridge_layout);
    // The bed's channel order is the layout's own slots, not whatever the
    // container claims. A 16-channel 9.1.6 bed is the one case ffmpeg cannot
    // name (its own `9.1.6` is the TSL/TSR layout), so this explicit versioned
    // order is what makes that bed renderable at all.
    let mut bed_cfg = cfg.clone();
    bed_cfg.order = None;
    bed_cfg.order_v2 = Some(abras_core::stages::OrderV2::new(
        layout
            .speakers
            .iter()
            .map(|speaker| abras_core::mask::Slot::ALL_22[speaker.slot].speaker())
            .collect(),
    ));
    let extension = cfg.out.format.extension().to_string();
    // Cooperative cancellation, shared with the render path exactly as the
    // batch shares it. Same handler, same first-signal-only message: the flag
    // reaches `pipeline::render_file`, which stops at its next block and never
    // lets the staged output take its name.
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = cancel.clone();
        let _ = ctrlc::set_handler(move || {
            if !cancel.swap(true, Ordering::SeqCst) {
                eprintln!("\ncancelling — finishing the current block, then cleaning up");
            }
        });
    }
    // Everything `print_summary` needs to end a cancelled run the way the batch
    // ends one: the same counters, the same line or JSON object, the same exit
    // code from `batch::Outcome::exit_code`.
    let summary_cfg = batch::BatchCfg {
        inputs: cli.input.clone(),
        out_dir: cli.out_dir.clone(),
        recursive: true,
        workers: cli.threads(),
        render: cfg.clone(),
        taps: Default::default(),
    };
    let bed_render = BedRender {
        layout,
        cfg: &bed_cfg,
        extension: &extension,
        tools: &tools,
        caps: &caps,
        cancel: &cancel,
    };
    let started = Instant::now();
    let mut reports = Vec::new();
    for item in &items {
        // A signal between files stops the queue where the batch stops it: at
        // the boundary, with everything finished so far reported.
        if cancel.load(Ordering::Relaxed) {
            if let Err(e) = print_bridge_reports(cli, &reports) {
                return fail(&e);
            }
            return bridge_cancelled(cli, &summary_cfg, reports.len(), 0, started);
        }
        let result = match mode {
            BridgeMode::Bed => {
                // `render_file` only protects its own input (the bed). The
                // binaural destination is a second path, and it must not be the
                // source file: the object stream is the thing being read, so
                // writing the render over it would destroy it. The normal path
                // refuses the same collision.
                if !extension.is_empty() {
                    let binaural = item.dst.with_extension(&extension);
                    if util::same_file(&item.src, &binaural) {
                        return fail(&format!(
                            "{}: the binaural output would overwrite the input; pass -o/--out-dir",
                            item.src.display()
                        ));
                    }
                }
                bridge_render_one(&cli.bridge_path, &item.src, &item.dst, &bed_render)
            }
            BridgeMode::Hoa7 => {
                bridge_render_one_hoa7(&cli.bridge_path, &item.src, &item.dst, &cfg, &cancel)
            }
            BridgeMode::Hoa7Bus => bridge_render_one_hoa7_bus(
                &cli.bridge_path,
                &item.src,
                &item.dst,
                cli.stream,
                &cancel,
            ),
        };
        match result {
            Ok(report) => reports.push(report),
            // `render_file` answered `cancelled`. The bed and sidecar are
            // already gone (the same cleanup as any refused render); report the
            // run the way the batch reports a cancelled one, not as a failure.
            Err(_) if cancel.load(Ordering::Relaxed) => {
                if let Err(e) = print_bridge_reports(cli, &reports) {
                    return fail(&e);
                }
                return bridge_cancelled(cli, &summary_cfg, reports.len(), 1, started);
            }
            Err(e) => return fail(&format!("{}: {e}", item.src.display())),
        }
    }
    if let Err(e) = print_bridge_reports(cli, &reports) {
        return fail(&e);
    }
    // The batch reports `cancelled` whenever its flag is set at `finish`, even
    // if the last render had already completed. Mirror that: a signal that
    // lands after the final file still ends the run the batch way.
    if cancel.load(Ordering::Relaxed) {
        return bridge_cancelled(cli, &summary_cfg, reports.len(), 0, started);
    }
    ExitCode::SUCCESS
}

/// End a cancelled `--bridge-render` the way the batch ends a cancelled run:
/// the same summary line (or JSON object), the same `cancelled.` note, and the
/// same exit code. A render that was stopped mid-flight counts as a failed
/// item, exactly as `batch::Batch::start` counts an in-flight `Error::Cancelled`.
fn bridge_cancelled(
    cli: &Cli,
    cfg: &batch::BatchCfg,
    done: usize,
    failed: usize,
    started: Instant,
) -> ExitCode {
    let elapsed = started.elapsed();
    let outcome = batch::Outcome {
        done,
        failed,
        skipped: 0,
        cancelled: true,
        elapsed,
        items: Vec::new(),
    };
    print_summary(cli, cfg, &outcome, elapsed);
    ExitCode::from(outcome.exit_code().clamp(0, 255) as u8)
}

/// Print the completed per-file reports: one JSON object per file with
/// `--json`, the one-line human summary otherwise.
fn print_bridge_reports(cli: &Cli, reports: &[serde_json::Value]) -> Result<(), String> {
    if cli.json {
        for report in reports {
            let s = serde_json::to_string(report)
                .map_err(|e| format!("cannot serialise the render report: {e}"))?;
            println!("{s}");
        }
    } else if !cli.quiet {
        for report in reports {
            if report["mode"].as_str() == Some("hoa7-bus") {
                println!(
                    "rendered {} -> {} [{} / {}] {} object(s) -> order-7 HOA bus \
                     ({} channels, f32, pre-HRTF)",
                    report["source"].as_str().unwrap_or("?"),
                    report["wav"].as_str().unwrap_or("?"),
                    report["plugin"].as_str().unwrap_or("?"),
                    report["codec"].as_str().unwrap_or("?"),
                    report["objects"].as_u64().unwrap_or(0),
                    report["hoa_channels"].as_u64().unwrap_or(0),
                );
            } else if report["mode"].as_str() == Some("hoa7") {
                println!(
                    "rendered {} -> {} [{} / {}] {} object(s) -> order-7 HOA binaural \
                     (2 channels, {})",
                    report["source"].as_str().unwrap_or("?"),
                    report["wav"].as_str().unwrap_or("?"),
                    report["plugin"].as_str().unwrap_or("?"),
                    report["codec"].as_str().unwrap_or("?"),
                    report["objects"].as_u64().unwrap_or(0),
                    report["decoder"].as_str().unwrap_or("?"),
                );
            } else {
                println!(
                    "rendered {} -> {} [{} / {}] {} object(s) onto {} ({} channel(s)) -> {}",
                    report["source"].as_str().unwrap_or("?"),
                    report["wav"].as_str().unwrap_or("?"),
                    report["plugin"].as_str().unwrap_or("?"),
                    report["codec"].as_str().unwrap_or("?"),
                    report["objects"].as_u64().unwrap_or(0),
                    report["layout"].as_str().unwrap_or("?"),
                    report["bed_channels"].as_u64().unwrap_or(0),
                    report["binaural"].as_str().unwrap_or("no binaural output"),
                );
            }
        }
    }
    Ok(())
}

/// `--bridge-mode hoa7` guards: anechoic, 24-bit WAV output, one head model.
/// Every refusal names the flag to drop or pass, never a silent fallback.
fn check_bridge_hoa7(cfg: &RenderCfg) -> Result<(), String> {
    if cfg.room_json.is_some() || cfg.plus.room_preset != RoomPreset::Anechoic {
        return Err(
            "--bridge-mode hoa7 is the anechoic object path and does not run a room; drop \
             --room/--room-json (the room path is --bridge-mode bed)"
                .to_string(),
        );
    }
    if !matches!(cfg.out.format, OutFormat::Wav) {
        return Err(format!(
            "--bridge-mode hoa7 writes a 24-bit WAV, not {}; pass -f wav",
            cfg.out.format.label()
        ));
    }
    if let (Some(sofa), Some(mesh)) = (&cfg.plus.sofa, &cfg.head_mesh) {
        return Err(format!(
            "--sofa ({}) and --head-mesh ({}) are mutually exclusive head models; drop one",
            sofa.display(),
            mesh.display()
        ));
    }
    Ok(())
}

/// `--bridge-mode hoa7-bus` guards: the bus is pre-HRTF, so anechoic, 32-bit
/// float WAV only, and every head-model flag is refused by name — accepting
/// one would mean it was silently ignored.
fn check_bridge_hoa7_bus(cfg: &RenderCfg) -> Result<(), String> {
    if cfg.room_json.is_some() || cfg.plus.room_preset != RoomPreset::Anechoic {
        return Err(
            "--bridge-mode hoa7-bus is the pre-HRTF object bus and does not run a room; \
             drop --room/--room-json (the room path is --bridge-mode bed)"
                .to_string(),
        );
    }
    if !matches!(cfg.out.format, OutFormat::Wav) {
        return Err(format!(
            "--bridge-mode hoa7-bus writes a 32-bit float WAV, not {}; pass -f wav",
            cfg.out.format.label()
        ));
    }
    if let Some(sofa) = &cfg.plus.sofa {
        return Err(format!(
            "--sofa ({}) would be ignored: the hoa7-bus is pre-HRTF; drop it and decode the \
             bus with your own head model (the binaural shortcut is --bridge-mode hoa7)",
            sofa.display()
        ));
    }
    if let Some(mesh) = &cfg.head_mesh {
        return Err(format!(
            "--head-mesh ({}) would be ignored: the hoa7-bus is pre-HRTF; drop it and decode \
             the bus with your own head model (the binaural shortcut is --bridge-mode hoa7)",
            mesh.display()
        ));
    }
    if cfg.plus.sofa_itd_radius_m.is_some()
        || cfg.plus.sofa_source_radius_m.is_some()
        || cfg.plus.masked_magls
    {
        return Err(
            "--sofa-itd-radius-mm, --sofa-source-radius-mm and --masked-magls configure a head \
             model the hoa7-bus does not use; drop them"
                .to_string(),
        );
    }
    Ok(())
}

/// Writes each panned bed block to `<stem>.bridge.<tag>.wav`: each object
/// keeps its exact OAMD gain (unity bed gains, no normalization), and the bed
/// is quantised once through the ordinary 24-bit packing path.
struct BedWavSink {
    wav_path: PathBuf,
    layout: &'static abras_pan::Layout,
    writer: Option<abras_core::wav::WavWriter>,
    pcm_bytes: Vec<u8>,
}

impl abras_spatial::BedSink for BedWavSink {
    fn bed(&mut self, sample_rate: u32, bed: &[f64]) -> Result<(), abras_spatial::AtmosError> {
        if self.writer.is_none() {
            if let Some(parent) = self.wav_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| abras_spatial::AtmosError::Io {
                    path: parent.to_path_buf(),
                    detail: e.to_string(),
                })?;
            }
            self.writer = Some(
                abras_core::wav::WavWriter::create(
                    &self.wav_path,
                    sample_rate,
                    self.layout.speakers.len() as u16,
                    24,
                    false,
                    bed_header_mask(self.layout),
                )
                .map_err(|e| abras_spatial::AtmosError::Io {
                    path: self.wav_path.clone(),
                    detail: e.to_string(),
                })?,
            );
        }
        pack_pcm24_into(&mut self.pcm_bytes, bed);
        self.writer
            .as_mut()
            .expect("the first block creates the writer")
            .write(&self.pcm_bytes)
            .map_err(|e| abras_spatial::AtmosError::Io {
                path: self.wav_path.clone(),
                detail: e.to_string(),
            })
    }
}

/// Decode one file and pan its OAMD objects onto `layout` through the shared
/// seam. Writes the layout-tagged bed and the sidecar, then runs the ordinary
/// renderer on the bed (`--mode`, HRTF, limiter apply unchanged).
fn bridge_render_one(
    bridge_dir: &Path,
    src: &Path,
    dst: &Path,
    bed_render: &BedRender<'_>,
) -> Result<serde_json::Value, String> {
    let layout = bed_render.layout;
    let cfg = bed_render.cfg;
    let stem = dst
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out".to_owned());
    let tag = layout_tag(layout);
    let wav_path = dst.with_file_name(format!("{stem}.bridge.{tag}.wav"));
    let oamd_path = dst.with_file_name(format!("{stem}.bridge.{tag}.oamd.json"));
    let opts = abras_spatial::AtmosOptions {
        bridge_dir: bridge_dir.to_path_buf(),
        work_dir: dst.parent().map(Path::to_path_buf),
        stream: 0,
    };
    let mut sink = BedWavSink {
        wav_path: wav_path.clone(),
        layout,
        writer: None,
        pcm_bytes: Vec::new(),
    };
    let report = match abras_spatial::render_bed(src, &opts, layout, &mut sink) {
        Ok(report) => report,
        Err(e) => {
            let _ = std::fs::remove_file(&wav_path);
            return Err(e.to_string());
        }
    };
    let wav_bytes = match sink.writer.take() {
        Some(w) => w
            .finish()
            .map_err(|e| format!("cannot finish {}: {e}", wav_path.display()))?,
        None => 0,
    };
    let abras_spatial::BedReport {
        decode,
        sample_rate,
        source_channels,
        object_events,
        rendered_objects,
        frame_metadata,
    } = report;
    let samples = match source_channels {
        0 => 0,
        channels => decode.samples / u64::from(channels),
    };
    let coordinate_format = abras_bridge::coordinate_format_name(decode.coordinate_format);
    let frame_metadata: Vec<serde_json::Value> =
        frame_metadata.iter().map(|r| r.to_json()).collect();
    let sidecar = serde_json::json!({
        "source": src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        "plugin": decode.plugin.display().to_string(),
        "codec": decode.codec,
        "coordinate_format": coordinate_format,
        "layout": layout.name,
        "mask": format!("0x{:06x}", layout_mask(layout)),
        "speaker_slots": layout.speakers.iter().map(|s| s.slot).collect::<Vec<_>>(),
        "speaker_names": layout.speakers.iter().map(|s| s.name).collect::<Vec<_>>(),
        "sample_rate": sample_rate,
        "source_channels": source_channels,
        "bed_channels": layout.speakers.len(),
        "frames": decode.frames,
        "samples": samples,
        "objects": rendered_objects,
        "object_events": object_events,
        "frame_metadata": frame_metadata,
    });
    let sidecar_text = serde_json::to_string_pretty(&sidecar).map_err(|e| e.to_string())?;
    // Same temp+rename as every other sidecar: a kill mid-write must leave no
    // truncated JSON beside a complete WAV.
    if let Err(e) = write_sidecar_atomic(&oamd_path, &sidecar_text) {
        let _ = std::fs::remove_file(&wav_path);
        return Err(e);
    }

    // The object path ends in the ordinary renderer: the bed is a normal
    // layout-tagged WAV, so `--mode`, the HRTF/plus settings, the limiter and
    // the output format apply unchanged. A refusal here must not leave the bed
    // and sidecar behind as orphans.
    let binaural_path = if bed_render.extension.is_empty() {
        None
    } else {
        Some(dst.with_extension(bed_render.extension))
    };
    let render_report = match &binaural_path {
        Some(path) => match render_bed(
            &wav_path,
            path,
            cfg,
            bed_render.tools,
            bed_render.caps,
            bed_render.cancel,
        ) {
            Ok(report) => Some(report),
            Err(e) => {
                let _ = std::fs::remove_file(&wav_path);
                let _ = std::fs::remove_file(&oamd_path);
                return Err(e);
            }
        },
        None => None,
    };
    Ok(serde_json::json!({
        "source": src.display().to_string(),
        "wav": wav_path.display().to_string(),
        "oamd": oamd_path.display().to_string(),
        "binaural": binaural_path.as_ref().map(|p| p.display().to_string()),
        "plugin": decode.plugin.display().to_string(),
        "codec": decode.codec,
        "coordinate_format": coordinate_format,
        "layout": layout.name,
        "mask": format!("0x{:06x}", layout_mask(layout)),
        "bed_channels": layout.speakers.len(),
        "sample_rate": sample_rate,
        "frames": decode.frames,
        "samples": samples,
        "objects": rendered_objects,
        "object_events": object_events,
        "demux": demux_json(decode.demux.as_ref()),
        "wav_bytes": wav_bytes,
        "render": render_report,
    }))
}

/// Writes the binaural HOA7 output to `<stem>.bridge.hoa7.wav` (24-bit).
struct StereoWavSink<'a> {
    wav_path: PathBuf,
    cancel: &'a AtomicBool,
    writer: Option<abras_core::wav::WavWriter>,
    pcm_bytes: Vec<u8>,
    inter: Vec<f64>,
}

impl abras_spatial::StereoSink for StereoWavSink<'_> {
    fn begin(
        &mut self,
        sample_rate: u32,
        _latency_samples: usize,
    ) -> Result<(), abras_spatial::AtmosError> {
        if let Some(parent) = self.wav_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| abras_spatial::AtmosError::Io {
                path: parent.to_path_buf(),
                detail: e.to_string(),
            })?;
        }
        self.writer = Some(
            abras_core::wav::WavWriter::create(
                &self.wav_path,
                sample_rate,
                2,
                24,
                false,
                Some(0x3),
            )
            .map_err(|e| abras_spatial::AtmosError::Io {
                path: self.wav_path.clone(),
                detail: e.to_string(),
            })?,
        );
        Ok(())
    }

    fn stereo(&mut self, left: &[f64], right: &[f64]) -> Result<(), abras_spatial::AtmosError> {
        self.inter.clear();
        self.inter.reserve(left.len() * 2);
        for (l, r) in left.iter().zip(right) {
            self.inter.push(*l);
            self.inter.push(*r);
        }
        pack_pcm24_into(&mut self.pcm_bytes, &self.inter);
        self.writer
            .as_mut()
            .expect("begin creates the writer")
            .write(&self.pcm_bytes)
            .map_err(|e| abras_spatial::AtmosError::Io {
                path: self.wav_path.clone(),
                detail: e.to_string(),
            })
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

/// `--bridge-mode hoa7`: decode one file and render its OAMD objects straight
/// to binaural stereo through the order-7 HOA path — no speaker bed and no
/// panner. The shared seam owns the decode loop and the STFT drain; this
/// function only writes the WAV and the sidecar. A cancelled run removes the
/// partial WAV.
fn bridge_render_one_hoa7(
    bridge_dir: &Path,
    src: &Path,
    dst: &Path,
    cfg: &RenderCfg,
    cancel: &AtomicBool,
) -> Result<serde_json::Value, String> {
    let stem = dst
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out".to_owned());
    let wav_path = dst.with_file_name(format!("{stem}.bridge.hoa7.wav"));
    let oamd_path = dst.with_file_name(format!("{stem}.bridge.hoa7.oamd.json"));
    if util::same_file(src, &wav_path) {
        return Err("the binaural output would overwrite the input; pass -o/--out-dir".to_string());
    }
    let opts = abras_spatial::AtmosOptions {
        bridge_dir: bridge_dir.to_path_buf(),
        work_dir: dst.parent().map(Path::to_path_buf),
        stream: 0,
    };
    let hoa7 = abras_spatial::Hoa7Config {
        sofa: cfg.plus.sofa.clone(),
        head_mesh: cfg.head_mesh.clone(),
        sofa_itd_radius_m: cfg.plus.sofa_itd_radius_m,
        sofa_source_radius_m: cfg.plus.sofa_source_radius_m,
        masked_magls: cfg.plus.masked_magls,
        use_cuda: cfg.plus.use_cuda,
    };
    let mut sink = StereoWavSink {
        wav_path: wav_path.clone(),
        cancel,
        writer: None,
        pcm_bytes: Vec::new(),
        inter: Vec::new(),
    };
    let report = match abras_spatial::render_hoa7_binaural(src, &opts, &hoa7, &mut sink) {
        Ok(report) => report,
        Err(e) => {
            let _ = std::fs::remove_file(&wav_path);
            return Err(e.to_string());
        }
    };
    let wav_bytes = match sink.writer.take() {
        Some(w) => w
            .finish()
            .map_err(|e| format!("cannot finish {}: {e}", wav_path.display()))?,
        None => 0,
    };
    let source_channels = report.source_channels;
    let samples = match source_channels {
        0 => 0,
        channels => report.decode.samples / u64::from(channels),
    };
    let coordinate_format = abras_bridge::coordinate_format_name(report.decode.coordinate_format);
    let frame_metadata: Vec<serde_json::Value> =
        report.frame_metadata.iter().map(|r| r.to_json()).collect();
    let sidecar = serde_json::json!({
        "source": src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        "plugin": report.decode.plugin.display().to_string(),
        "codec": report.decode.codec,
        "coordinate_format": coordinate_format,
        "mode": "hoa7",
        "hoa_order": 7,
        "hoa_channels": 64,
        "decoder": report.decoder,
        "sample_rate": report.sample_rate,
        "source_channels": source_channels,
        "frames": report.decode.frames,
        "samples": samples,
        "objects": report.rendered_objects,
        "object_events": report.object_events,
        "latency_samples": report.latency_samples,
        "frame_metadata": frame_metadata,
    });
    let sidecar_text = serde_json::to_string_pretty(&sidecar).map_err(|e| e.to_string())?;
    // Same temp+rename as every other sidecar: a kill mid-write must leave no
    // truncated JSON beside a complete WAV.
    if let Err(e) = write_sidecar_atomic(&oamd_path, &sidecar_text) {
        let _ = std::fs::remove_file(&wav_path);
        return Err(e);
    }
    Ok(serde_json::json!({
        "source": src.display().to_string(),
        "wav": wav_path.display().to_string(),
        "oamd": oamd_path.display().to_string(),
        "plugin": report.decode.plugin.display().to_string(),
        "codec": report.decode.codec,
        "coordinate_format": coordinate_format,
        "mode": "hoa7",
        "hoa_order": 7,
        "hoa_channels": 64,
        "decoder": report.decoder,
        "sample_rate": report.sample_rate,
        "frames": report.decode.frames,
        "samples": samples,
        "objects": report.rendered_objects,
        "object_events": report.object_events,
        "latency_samples": report.latency_samples,
        "demux": demux_json(report.decode.demux.as_ref()),
        "wav_bytes": wav_bytes,
    }))
}

/// Write a sidecar through a same-directory temp file and rename, so the final
/// name never holds half a JSON document: a reader (or a kill) sees either the
/// old file or the complete new one.
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_SPATIAL_SIDECAR_INPLACE`
/// writes the destination in place with a pause between the halves; the
/// sidecar-atomicity test must go red under it.
fn write_sidecar_atomic(path: &Path, text: &str) -> Result<(), String> {
    if spatial_sidecar_inplace_sabotage() {
        use std::io::Write as _;
        let mut file = std::fs::File::create(path)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        let (first, second) = text.as_bytes().split_at(text.len() / 2);
        file.write_all(first)
            .and_then(|()| file.flush())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        std::thread::sleep(std::time::Duration::from_millis(250));
        file.write_all(second)
            .and_then(|()| file.flush())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        return Ok(());
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "sidecar".to_string());
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = path.with_file_name(format!(".{name}.tmp-{}-{unique}", std::process::id()));
    std::fs::write(&tmp, text).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot replace {}: {e}", path.display()));
    }
    Ok(())
}

/// Accumulates the canonical order-7 bus for `--bridge-mode hoa7-bus`. Blocks
/// arrive as the exact `f64` encoding; this sink only widens each sample to
/// `f32` (round-to-nearest) and keeps the stream's own rate — no gain,
/// normalization, dither or resampling may touch it here. The bus is streamed
/// to disk block by block, so a multi-minute program never sits in memory.
struct Hoa7BusWavSink<'a> {
    wav_path: PathBuf,
    writer: Option<abras_spatial::HoaBusWavWriter>,
    rate: u32,
    cancel: &'a AtomicBool,
}

impl abras_spatial::HoaBusSink for Hoa7BusWavSink<'_> {
    fn bus(&mut self, sample_rate: u32, hoa: &[f64]) -> Result<(), abras_spatial::AtmosError> {
        if self.rate == 0 {
            self.rate = sample_rate;
        } else if self.rate != sample_rate {
            return Err(abras_spatial::AtmosError::Decode {
                detail: format!(
                    "the bus changed rate mid-stream: {sample_rate} Hz after {} Hz",
                    self.rate
                ),
            });
        }
        if self.writer.is_none() {
            if let Some(parent) = self.wav_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| abras_spatial::AtmosError::Io {
                    path: parent.to_path_buf(),
                    detail: e.to_string(),
                })?;
            }
            self.writer = Some(abras_spatial::HoaBusWavWriter::create(
                &self.wav_path,
                sample_rate,
            )?);
        }
        self.writer
            .as_mut()
            .expect("the writer was just created")
            .write(hoa)
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

/// `--bridge-mode hoa7-bus`: decode one file and write the canonical order-7
/// bus as `<stem>.bridge.hoa7-bus.wav` — 64 interleaved channels of 32-bit
/// float, ACN/N3D, the stream's own rate — plus the OAMD sidecar. This is the
/// pre-HRTF seam: no binaural decode, no room, no limiter/EQ/resampling. A
/// cancelled or failed run leaves no partial WAV.
fn bridge_render_one_hoa7_bus(
    bridge_dir: &Path,
    src: &Path,
    dst: &Path,
    stream: usize,
    cancel: &AtomicBool,
) -> Result<serde_json::Value, String> {
    let stem = dst
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out".to_owned());
    let wav_path = dst.with_file_name(format!("{stem}.bridge.hoa7-bus.wav"));
    let oamd_path = dst.with_file_name(format!("{stem}.bridge.hoa7-bus.oamd.json"));
    if util::same_file(src, &wav_path) {
        return Err("the bus output would overwrite the input; pass -o/--out-dir".to_string());
    }
    let opts = abras_spatial::AtmosOptions {
        bridge_dir: bridge_dir.to_path_buf(),
        work_dir: dst.parent().map(Path::to_path_buf),
        stream,
    };
    let mut sink = Hoa7BusWavSink {
        wav_path: wav_path.clone(),
        writer: None,
        rate: 0,
        cancel,
    };
    let report = match abras_spatial::render_hoa7_bus(src, &opts, &mut sink) {
        Ok(report) => report,
        Err(e) => {
            let _ = std::fs::remove_file(&wav_path);
            return Err(e.to_string());
        }
    };
    let wav_bytes = match sink.writer.take() {
        Some(writer) => match writer.finish() {
            Ok(bytes) => bytes,
            Err(e) => {
                let _ = std::fs::remove_file(&wav_path);
                return Err(e.to_string());
            }
        },
        None => {
            let _ = std::fs::remove_file(&wav_path);
            return Err(format!(
                "{}: the bus run produced no blocks; no WAV was written",
                src.display()
            ));
        }
    };
    let source_channels = report.source_channels;
    let samples = match source_channels {
        0 => 0,
        channels => report.decode.samples / u64::from(channels),
    };
    let coordinate_format = abras_bridge::coordinate_format_name(report.decode.coordinate_format);
    let frame_metadata: Vec<serde_json::Value> =
        report.frame_metadata.iter().map(|r| r.to_json()).collect();
    let sidecar = serde_json::json!({
        "source": src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        "plugin": report.decode.plugin.display().to_string(),
        "codec": report.decode.codec,
        "coordinate_format": coordinate_format,
        "mode": "hoa7-bus",
        "hoa_order": 7,
        "hoa_channels": abras_spatial::HOA_CHANNELS,
        "sample_rate": report.sample_rate,
        "source_channels": source_channels,
        "frames": report.decode.frames,
        "samples": samples,
        "objects": report.rendered_objects,
        "object_events": report.object_events,
        "frame_metadata": frame_metadata,
    });
    let sidecar_text = serde_json::to_string_pretty(&sidecar).map_err(|e| e.to_string())?;
    if let Err(e) = write_sidecar_atomic(&oamd_path, &sidecar_text) {
        let _ = std::fs::remove_file(&wav_path);
        return Err(e);
    }
    Ok(serde_json::json!({
        "source": src.display().to_string(),
        "wav": wav_path.display().to_string(),
        "oamd": oamd_path.display().to_string(),
        "plugin": report.decode.plugin.display().to_string(),
        "codec": report.decode.codec,
        "coordinate_format": coordinate_format,
        "mode": "hoa7-bus",
        "hoa_order": 7,
        "hoa_channels": abras_spatial::HOA_CHANNELS,
        "sample_rate": report.sample_rate,
        "source_channels": source_channels,
        "frames": report.decode.frames,
        "samples": samples,
        "objects": report.rendered_objects,
        "object_events": report.object_events,
        "demux": demux_json(report.decode.demux.as_ref()),
        "wav_bytes": wav_bytes,
    }))
}

/// 24-bit little-endian PCM bytes from the bridge's 24-bit-scale `i32`
/// samples into a caller-owned buffer, clamped to the 24-bit range so an
/// overshoot cannot sign-wrap. `dst` is cleared first; its capacity survives.
fn pcm24_into(dst: &mut Vec<u8>, pcm: &[i32]) {
    const MIN: i32 = -(1 << 23);
    const MAX: i32 = (1 << 23) - 1;
    dst.clear();
    dst.reserve(pcm.len() * 3);
    for &s in pcm {
        let b = s.clamp(MIN, MAX).to_le_bytes();
        dst.extend_from_slice(&b[..3]);
    }
}

/// [`pcm24_into`] into a fresh vector, for the two-stage packing path and
/// tests.
fn pcm24(pcm: &[i32]) -> Vec<u8> {
    let mut out = Vec::new();
    pcm24_into(&mut out, pcm);
    out
}

#[cfg(feature = "monitor")]
fn list_devices() -> ExitCode {
    let devs = match abras_core::monitor::list_devices() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    if devs.is_empty() {
        eprintln!("no output devices found");
        return ExitCode::from(1);
    }
    for (i, d) in devs.iter().enumerate() {
        println!("{i}  {}  id={}", d.label(), d.id);
    }
    ExitCode::SUCCESS
}

/// Play files to a device: same decode/DSP path, no file.
#[cfg(feature = "monitor")]
fn monitor_files(cli: &Cli, tools: &Tools, caps: &Caps) -> ExitCode {
    use abras_core::monitor::Monitor;

    let base_cfg = match cli.render_cfg() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let mut base_cfg = base_cfg;
    base_cfg.out.format = OutFormat::Null;
    let cfg = &base_cfg;
    let ext = "flac".to_string();
    let items = batch::discover(&cli.input, cli.out_dir.as_deref(), &ext, true);
    // No flag for this on the check path; folders are scanned recursively, as documented.
    if items.is_empty() {
        eprintln!("error: no audio files found");
        return ExitCode::from(2);
    }

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = cancel.clone();
        let _ = ctrlc::set_handler(move || {
            cancel.store(true, Ordering::SeqCst);
        });
    }

    let mut failed = 0usize;
    for item in &items {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let meters = Arc::new(Meters::new());
        let mon =
            match Monitor::open(&cli.device, cli.queue * cli.block, meters.clone()).map(Arc::new) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
        // The device sets the clock. If the file's rate differs, resample to the
        // device rate — and say so, because that is a real change to the samples.
        let info = match abras_core::probe::probe_audio(tools, &item.src, cli.stream) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("error: {}: {e}", item.src.display());
                failed += 1;
                continue;
            }
        };
        // One config per file, derived from what the user asked for, never carried over
        // from the file before it.
        let file_cfg = monitor_cfg_for(cfg, info.sample_rate, mon.sample_rate(), cli.rate);
        if file_cfg.resample.enable && !cfg.resample.enable {
            eprintln!(
                "note: {} is {} Hz, device is {} Hz — resampling with soxr to play in tune",
                item.src.file_name().unwrap_or_default().to_string_lossy(),
                info.sample_rate,
                mon.sample_rate()
            );
        }
        eprintln!(
            "playing {} on {}  [{} ch, {} Hz]",
            item.src.file_name().unwrap_or_default().to_string_lossy(),
            mon.device().name,
            info.channels,
            mon.sample_rate()
        );
        let opts = RenderOpts {
            tools,
            caps,
            cancel: Some(cancel.clone()),
            progress: None,
            tap: Some(mon.tap()),
            pose: None,
        };
        match mon.start() {
            Ok(()) => {}
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        }
        let t0 = Instant::now();
        let dst = Path::new("");
        match pipeline::render_file(&item.src, dst, &file_cfg, &opts) {
            Ok(r) => {
                // Let the audio device finish draining queued frames before dropping `mon`.
                while mon.is_running()
                    && mon.stats().queued_frames > 0
                    && !cancel.load(Ordering::Relaxed)
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                let peak: Vec<String> = meters
                    .peaks()
                    .iter()
                    .map(|p| format!("{:>6.1}", abras_core::pcm::dbfs(*p as f64)))
                    .collect();
                if !cli.quiet {
                    eprintln!(
                        "played {} frames in {} ({}x realtime), peak dBFS: {}",
                        r.frames,
                        util::human_time(t0.elapsed().as_secs_f64()),
                        if t0.elapsed().as_secs_f64() > 0.0 {
                            r.seconds / t0.elapsed().as_secs_f64()
                        } else {
                            0.0
                        },
                        peak.join(" ")
                    );
                }
                let stats = mon.stats();
                if stats.underruns > 0 {
                    eprintln!(
                        "warning: {} device underruns ({} silent frames) — raise --queue or lower --threads",
                        stats.underruns, stats.silent_frames
                    );
                }
            }
            Err(e) => {
                eprintln!("FAILED {}: {e}", item.src.display());
                failed += 1;
            }
        }
    }
    if failed > 0 {
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

/// The render config for one file in a monitor run.
///
/// The device sets the clock, so a file recorded at another rate has to be resampled to
/// it, which is a real change to the samples. This is a function of one file's rate
/// rather than a few lines that edit a config in place, because `--monitor` takes
/// folders: a config mutated by the first file would carry its resample into the second,
/// so a file that already matched the device would be resampled anyway — silently, and
/// with the explanatory message attached to whichever file happened to come first.
///
/// A `--rate` the user gave outranks the device: they asked for a rate, and layering a
/// second, guessed decision on top of it is not mine to make.
// Only the monitor path calls this; the tests below run it either way so the rule it
// encodes is checked in every build configuration, not just the one CI happens to build.
#[cfg_attr(not(feature = "monitor"), allow(dead_code))]
#[must_use]
fn monitor_cfg_for(
    base: &RenderCfg,
    file_rate: u32,
    device_rate: u32,
    user_rate: Option<u32>,
) -> RenderCfg {
    let mut cfg = base.clone();
    if user_rate.is_none() && file_rate != device_rate {
        cfg.resample.enable = true;
        cfg.resample.rate = device_rate;
    }
    cfg
}

/// A one-line summary of what happens to the samples, for the startup banner.
trait LossSummary {
    fn loss_summary(&self) -> String;
    fn depth_label(&self) -> String;
}

impl LossSummary for RenderCfg {
    /// `s32` reads as "32-bit int" — clearer in a banner than the enum name.
    fn depth_label(&self) -> String {
        self.out.depth.label().to_string()
    }

    fn loss_summary(&self) -> String {
        // In the order the samples meet them: rate and IR act on the source, before the
        // downmix.
        let mut v = vec!["decode".into(), "float64".into()];
        if self.resample.enable {
            v.push(format!(
                "soxr {} Hz/{}",
                self.resample.rate,
                self.resample.dither.label()
            ));
        }
        if self.ir.enable {
            v.push(format!(
                "IR {:?}",
                self.ir.file.as_deref().unwrap_or(Path::new("?"))
            ));
        }
        v.push(format!("Plus {}", self.plus.profile.label()));
        if self.dc_block {
            v.push("DC block".into());
        }
        if self.output_gain_db != 0.0 {
            v.push(format!("gain {:+.2} dB", self.output_gain_db));
        }
        if self.limiter.enable {
            v.push(format!(
                "limiter {:.2} dBTP @{}",
                self.limiter.ceiling_db,
                self.limiter.ratio.label()
            ));
        }
        let dither = if self.out.dither == Dither::None {
            String::new()
        } else {
            format!(" ({})", self.out.dither.label())
        };
        v.push(match &self.out.format {
            OutFormat::Flac { level } => {
                format!("FLAC {} @ level {level}{dither}", self.depth_label())
            }
            OutFormat::Wav => format!("WAV {}{dither}", self.depth_label()),
            OutFormat::Null => "monitor only".to_string(),
        });
        v.join(" -> ")
    }
}

// ---------------------------------------------------------------------------
// `--profile-load` / `--profile-save`: the abras-profile/2 consumer.
// ---------------------------------------------------------------------------

/// The `--profile-load` / `--profile-save` front end for the frozen
/// `abras-profile/2` sidecar (`target/agent-logs/profile-v2-schema-freeze.md`).
///
/// Validation lives in [`abras_core::profile_bundle`] — the loader the CLI and
/// the daemon share. The GUI has its own reader (`abras-gui/src/settings.rs`,
/// `apply_profile_json`), whose divergence from this loader is the recorded P3
/// item: a change here does not reach the GUI. This module only states which
/// flags the user typed (a value stated by both the profile and a typed flag is
/// a hard error)
/// and applies the validated [`Bundle`] to the `Cli`; nothing is mutated until
/// the whole document has passed (all-or-nothing).
mod profile {
    use super::*;
    use abras_core::profile_bundle::{
        self, Bundle, BundleErrorClass, BundleXtcHrir, BundleXtcMode, ExplicitSources,
    };
    use serde_json::{Map, Value};

    /// The flags the user actually typed, in the shared loader's conflict
    /// vocabulary: clap ids mapped to the exact flag spelling to quote.
    fn explicit_sources(cli: &Cli) -> ExplicitSources {
        let mut sources = ExplicitSources::new();
        for id in cli.explicit.iter() {
            sources.set(id, format!("--{}", id.replace('_', "-")));
        }
        sources
    }

    /// Validate the whole sidecar through the shared loader. Nothing here
    /// mutates the `Cli`, so a refusal leaves the command line exactly as
    /// typed.
    fn load(cli: &Cli, file: &Path) -> Result<Bundle, String> {
        let bundle = profile_bundle::load_with(file, &explicit_sources(cli)).map_err(|e| {
            // The loader's schema refusals already name the file and the JSON
            // pointer; the two I/O refusals keep the CLI's own context.
            match e.class {
                BundleErrorClass::Read | BundleErrorClass::Json => {
                    format!("--profile-load: {}", e.message)
                }
                _ => e.message,
            }
        })?;
        for warning in &bundle.warnings {
            eprintln!("warning: {warning}");
        }
        Ok(bundle)
    }

    /// One `PlusCfg` key onto the CLI field that feeds `render_cfg`. Applying
    /// key-by-key (rather than replacing the `PlusCfg`) keeps the CLI's own
    /// defaults for everything the profile does not state.
    fn apply_plus_key(cli: &mut Cli, cfg: &PlusCfg, key: &str) {
        match key {
            "profile" => cli.plus_profile = cfg.profile,
            "width" => cli.plus_width = Some(cfg.width),
            "center_focus" => cli.plus_focus = Some(cfg.center_focus),
            "surround_depth" => cli.plus_surround = Some(cfg.surround_depth),
            "externalize" => cli.plus_externalize = Some(cfg.externalize),
            "bass_mono_hz" => cli.plus_bass_mono = Some(cfg.bass_mono_hz),
            "bass_trim_db" => cli.plus_bass_trim = Some(cfg.bass_trim_db),
            "phantom_decomb" => cli.plus_decomb = Some(cfg.phantom_decomb),
            "lfe_gain_db" => cli.plus_lfe_gain = Some(cfg.lfe_gain_db),
            "lfe_lf_trim" => cli.plus_lfe_lf_trim = cfg.lfe_lf_trim,
            "lfe_lpf" => cli.no_lfe_lpf = !cfg.lfe_lpf,
            "physics_engine" => cli.plus_physics = cfg.physics_engine,
            "distance_m" => cli.plus_distance = cfg.distance_m,
            "head_radius_m" => cli.plus_head_radius = cfg.head_radius_m,
            "torso_height_m" => cli.plus_torso_height = cfg.torso_height_m,
            "pinna_shelf_db" => cli.plus_pinna_shelf = cfg.pinna_shelf_db,
            "ear_canal_mm" => cli.ear_canal_mm = cfg.ear_canal_mm,
            "use_slepian_tail" => cli.plus_slepian = cfg.use_slepian_tail,
            "use_fdn_velvet" => cli.plus_fdn = cfg.use_fdn_velvet,
            "use_warped_decorr" => cli.plus_warped_decorr = cfg.use_warped_decorr,
            "exact_ntt" => cli.exact_ntt = cfg.exact_ntt,
            "atmosphere" => {
                cli.room_temp_c = cfg.atmosphere.temp_c;
                cli.room_rh = cfg.atmosphere.rh_pct;
                cli.co2_ppm = cfg.atmosphere.co2_ppm;
                cli.room_pressure_kpa = cfg.atmosphere.pressure_kpa;
            }
            _ => {}
        }
    }

    /// Refuse a typed flag that states a different value than the bundle's
    /// `engine.*` block. An identical duplicate is accepted: the GUI's XTC
    /// render job passes `--profile-load` plus the same `--xtc*` knobs, both
    /// derived from one `XtcSettings`.
    fn refuse_if_different<T: PartialEq>(
        cli: &Cli,
        id: &str,
        flag: &str,
        pointer: &str,
        typed: Option<&T>,
        stated: &T,
    ) -> Result<(), String> {
        if cli.explicit.contains(id) && typed != Some(stated) {
            return Err(format!(
                "{flag} and the bundle's `{pointer}` state different values; the bundle is \
                 authoritative for everything it states — drop one, or save a new bundle"
            ));
        }
        Ok(())
    }

    /// Project `engine.xtc`, `engine.vbe`, `engine.retinex` and
    /// `engine.ambisonic_routing` onto the render parameters, exactly as the
    /// equivalent `--xtc*` / `--vbe*` / `--retinex*` / `--ambisonic-routing`
    /// flags would. A concrete routing route also selects the
    /// `--input-ambisonic` bus input it describes. Runs after `head.*` was
    /// applied, so `cli.sofa` already carries the bundle's measured head.
    fn apply_engine_keys(cli: &mut Cli, bundle: &Bundle) -> Result<(), String> {
        if let Some(xtc) = &bundle.xtc {
            refuse_if_different(
                cli,
                "xtc",
                "--xtc",
                "engine.xtc.mode",
                Some(&cli.xtc),
                &(xtc.mode == BundleXtcMode::Binaural),
            )?;
            refuse_if_different(
                cli,
                "xtc_stereo",
                "--xtc-stereo",
                "engine.xtc.mode",
                Some(&cli.xtc_stereo),
                &(xtc.mode == BundleXtcMode::Stereo),
            )?;
            refuse_if_different(
                cli,
                "xtc_span_deg",
                "--xtc-span-deg",
                "engine.xtc.span_deg",
                cli.xtc_span_deg.as_ref(),
                &xtc.span_deg,
            )?;
            refuse_if_different(
                cli,
                "xtc_dist_m",
                "--xtc-dist-m",
                "engine.xtc.dist_m",
                cli.xtc_dist_m.as_ref(),
                &xtc.dist_m,
            )?;
            refuse_if_different(
                cli,
                "xtc_reg_beta",
                "--xtc-reg-beta",
                "engine.xtc.reg_beta",
                cli.xtc_reg_beta.as_ref(),
                &xtc.reg_beta,
            )?;
            let stated_bass = xtc.effective_bass_hz();
            refuse_if_different(
                cli,
                "xtc_bass_hz",
                "--xtc-bass-hz",
                "engine.xtc.bass_hz",
                cli.xtc_bass_hz.as_ref(),
                &stated_bass,
            )?;
            // A measured canceller needs a measured head: the bundle's
            // `head.sofa` (applied above) or a typed `--sofa`. A BEM mesh does
            // not count, exactly like `abras --xtc`.
            if xtc.hrir == BundleXtcHrir::Measured && cli.sofa.is_none() {
                return Err(
                    "`engine.xtc.hrir` is `measured`, but the profile carries no `head.sofa` \
                     and no --sofa was given; the canceller would fall back to the sphere \
                     model — load a SOFA, or save the profile with `hrir: \"sphere\"`"
                        .to_string(),
                );
            }
            match xtc.mode {
                BundleXtcMode::Off => {
                    cli.xtc = false;
                    cli.xtc_stereo = false;
                }
                BundleXtcMode::Binaural => {
                    cli.xtc = true;
                    cli.xtc_stereo = false;
                }
                BundleXtcMode::Stereo => {
                    cli.xtc = false;
                    cli.xtc_stereo = true;
                }
            }
            // An off canceller keeps the knobs unset: the CLI refuses knobs
            // without a mode, and an off block's retained values have no
            // render to configure (they stay in the document for a save).
            if xtc.mode != BundleXtcMode::Off {
                cli.xtc_span_deg = Some(xtc.span_deg);
                cli.xtc_dist_m = Some(xtc.dist_m);
                cli.xtc_reg_beta = Some(xtc.reg_beta);
                cli.xtc_bass_hz = Some(stated_bass);
            }
            cli.profile_xtc_osd = Some(xtc.osd);
        }
        if let Some(vbe) = &bundle.vbe {
            refuse_if_different(
                cli,
                "vbe",
                "--vbe",
                "engine.vbe.enable",
                Some(&cli.vbe),
                &vbe.enable,
            )?;
            if vbe.enable {
                // The VBE knobs are not a mode: with the stage off the CLI
                // refuses them, so only an enabled block states them here.
                for (id, flag, pointer, typed, stated) in [
                    (
                        "vbe_freq",
                        "--vbe-freq",
                        "engine.vbe.cutoff_hz",
                        cli.vbe_freq,
                        vbe.cutoff_hz,
                    ),
                    (
                        "vbe_amount",
                        "--vbe-amount",
                        "engine.vbe.amount",
                        cli.vbe_amount,
                        vbe.amount,
                    ),
                    (
                        "vbe_original_bass",
                        "--vbe-original-bass",
                        "engine.vbe.original_bass",
                        cli.vbe_original_bass,
                        vbe.original_bass,
                    ),
                    (
                        "vbe_drive_db",
                        "--vbe-drive-db",
                        "engine.vbe.drive_db",
                        cli.vbe_drive_db,
                        vbe.drive_db,
                    ),
                    (
                        "vbe_decay",
                        "--vbe-decay",
                        "engine.vbe.decay_db_oct",
                        cli.vbe_decay,
                        vbe.decay_db_oct,
                    ),
                    (
                        "vbe_band_lo_oct",
                        "--vbe-band-lo-oct",
                        "engine.vbe.band_lo_oct",
                        cli.vbe_band_lo_oct,
                        vbe.band_lo_oct,
                    ),
                    (
                        "vbe_band_hi_oct",
                        "--vbe-band-hi-oct",
                        "engine.vbe.band_hi_oct",
                        cli.vbe_band_hi_oct,
                        vbe.band_hi_oct,
                    ),
                    (
                        "vbe_env_ms",
                        "--vbe-env-ms",
                        "engine.vbe.env_ms",
                        cli.vbe_env_ms,
                        vbe.env_ms,
                    ),
                    (
                        "vbe_comp_threshold_db",
                        "--vbe-comp-threshold-db",
                        "engine.vbe.comp_threshold_db",
                        cli.vbe_comp_threshold_db,
                        vbe.comp_threshold_db,
                    ),
                    (
                        "vbe_comp_ratio",
                        "--vbe-comp-ratio",
                        "engine.vbe.comp_ratio",
                        cli.vbe_comp_ratio,
                        vbe.comp_ratio,
                    ),
                    (
                        "vbe_comp_knee_db",
                        "--vbe-comp-knee-db",
                        "engine.vbe.comp_knee_db",
                        cli.vbe_comp_knee_db,
                        vbe.comp_knee_db,
                    ),
                    (
                        "vbe_comp_attack_ms",
                        "--vbe-comp-attack-ms",
                        "engine.vbe.comp_attack_ms",
                        cli.vbe_comp_attack_ms,
                        vbe.comp_attack_ms,
                    ),
                    (
                        "vbe_comp_release_ms",
                        "--vbe-comp-release-ms",
                        "engine.vbe.comp_release_ms",
                        cli.vbe_comp_release_ms,
                        vbe.comp_release_ms,
                    ),
                    (
                        "vbe_limit_db",
                        "--vbe-limit-db",
                        "engine.vbe.limit_db",
                        cli.vbe_limit_db,
                        vbe.limit_db,
                    ),
                    (
                        "vbe_output_db",
                        "--vbe-output-db",
                        "engine.vbe.output_db",
                        cli.vbe_output_db,
                        vbe.output_db,
                    ),
                ] {
                    refuse_if_different(cli, id, flag, pointer, typed.as_ref(), &stated)?;
                }
                // `harmonics` is an integer, not an f64, so it stays out of
                // the f64 table.
                refuse_if_different(
                    cli,
                    "vbe_harmonics",
                    "--vbe-harmonics",
                    "engine.vbe.harmonics",
                    cli.vbe_harmonics.as_ref(),
                    &vbe.harmonics,
                )?;
            }
            cli.vbe = vbe.enable;
            if vbe.enable {
                cli.vbe_freq = Some(vbe.cutoff_hz);
                cli.vbe_amount = Some(vbe.amount);
                cli.vbe_original_bass = Some(vbe.original_bass);
                cli.vbe_drive_db = Some(vbe.drive_db);
                cli.vbe_decay = Some(vbe.decay_db_oct);
                cli.vbe_harmonics = Some(vbe.harmonics);
                cli.vbe_band_lo_oct = Some(vbe.band_lo_oct);
                cli.vbe_band_hi_oct = Some(vbe.band_hi_oct);
                cli.vbe_env_ms = Some(vbe.env_ms);
                cli.vbe_comp_threshold_db = Some(vbe.comp_threshold_db);
                cli.vbe_comp_ratio = Some(vbe.comp_ratio);
                cli.vbe_comp_knee_db = Some(vbe.comp_knee_db);
                cli.vbe_comp_attack_ms = Some(vbe.comp_attack_ms);
                cli.vbe_comp_release_ms = Some(vbe.comp_release_ms);
                cli.vbe_limit_db = Some(vbe.limit_db);
                cli.vbe_output_db = Some(vbe.output_db);
            }
        }
        if let Some(stated) = &bundle.retinex {
            refuse_if_different(
                cli,
                "retinex",
                "--retinex",
                "engine.retinex.enable",
                Some(&cli.retinex),
                &stated.enable,
            )?;
            if stated.enable {
                // The Retinex knobs are not a mode: with the stage off the CLI
                // refuses them, so only an enabled block states them here.
                for (id, flag, pointer, typed, value) in [
                    (
                        "retinex_intensity",
                        "--retinex-intensity",
                        "engine.retinex.intensity",
                        cli.retinex_intensity.as_ref(),
                        stated.intensity,
                    ),
                    (
                        "retinex_bias",
                        "--retinex-bias",
                        "engine.retinex.bias",
                        cli.retinex_bias.as_ref(),
                        stated.bias,
                    ),
                    (
                        "retinex_max_boost_db",
                        "--retinex-max-boost-db",
                        "engine.retinex.max_boost_db",
                        cli.retinex_max_boost_db.as_ref(),
                        stated.max_boost_db,
                    ),
                    (
                        "retinex_detail_range_db",
                        "--retinex-detail-range-db",
                        "engine.retinex.detail_range_db",
                        cli.retinex_detail_range_db.as_ref(),
                        stated.detail_range_db,
                    ),
                    (
                        "retinex_silence_gate_db",
                        "--retinex-silence-gate-db",
                        "engine.retinex.silence_gate_db",
                        cli.retinex_silence_gate_db.as_ref(),
                        stated.silence_gate_db,
                    ),
                ] {
                    refuse_if_different(cli, id, flag, pointer, typed, &value)?;
                }
            }
            // The projection decision lives in the shared loader
            // (`Bundle::retinex_for_file_render`): the stated block with every
            // field the `--retinex*` flags set, or the bit-exact bypass under
            // the projection sabotage leg.
            match bundle.retinex_for_file_render() {
                Some(retinex) => {
                    cli.retinex = retinex.enable;
                    if retinex.enable {
                        cli.retinex_intensity = Some(retinex.intensity);
                        cli.retinex_bias = Some(retinex.bias);
                        cli.retinex_max_boost_db = Some(retinex.max_boost_db);
                        cli.retinex_detail_range_db = Some(retinex.detail_range_db);
                        cli.retinex_silence_gate_db = Some(retinex.silence_gate_db);
                    }
                }
                // Sabotaged projection: a stated block never reaches the
                // stage, exactly like an absent one.
                None => cli.retinex = false,
            }
        }
        if let Some(routing) = &bundle.ambisonic_routing {
            // The loader's `check_engine_extensions_for_file_render` is the
            // vocabulary authority; this parse is the typed projection and its
            // error only covers a caller that skipped that check.
            let parsed = AmbisonicRouting::parse(routing).ok_or_else(|| {
                format!(
                    "unknown `engine.ambisonic_routing` `{routing}`; expected `auto`, \
                     `hoa7` or `bed-auto`"
                )
            })?;
            refuse_if_different(
                cli,
                "ambisonic_routing",
                "--ambisonic-routing",
                "engine.ambisonic_routing",
                cli.ambisonic_routing.as_ref(),
                &parsed,
            )?;
            // The projection decision lives in the shared loader
            // (`Bundle::ambisonic_routing_for_file_render`), so the routing
            // sabotage leg has one home.
            match bundle.ambisonic_routing_for_file_render() {
                // `auto` is the render default: leaving both CLI fields unset
                // keeps the effective config identical to a render that states
                // none, and a profile stating `auto` never selects the bus.
                Some(AmbisonicRouting::Auto) | None => {}
                // A concrete route is projected exactly like the flag, and it
                // also selects the bus input the route describes: the key
                // states where the pre-HRTF order-7 bus is rendered, so a
                // bundle naming `hoa7`/`bed-auto` is runnable without the
                // caller repeating `--input-ambisonic`. The typed flag's own
                // contract is unchanged (a typed `--ambisonic-routing` with no
                // bus input is still refused by `render_cfg`), a typed route
                // that disagrees with the bundle was refused above, and the
                // pipeline's typed combination checks still decide whether the
                // route can run with the rest of the render.
                Some(selected) => {
                    cli.ambisonic_routing = Some(selected);
                    cli.input_ambisonic = true;
                }
            }
        }
        Ok(())
    }

    /// Apply a validated bundle to the `Cli`. Runs after [`load`] succeeded, so
    /// every value here is already validated; the mutation is the last step.
    pub fn apply(cli: &mut Cli) -> Result<(), String> {
        let file = cli
            .profile_load
            .clone()
            .ok_or_else(|| "--profile-load was not given".to_string())?;
        let bundle = load(cli, &file)?;
        // The `engine.*` extensions are applied with full flag parity: the file
        // render has the VBE and Retinex tail stages, and the object-bus routes
        // are exactly what `--ambisonic-routing` selects. This call only
        // refuses an unknown routing token before any field is replaced; the
        // pipeline's typed combination checks still decide whether a route can
        // run with the rest of the render.
        bundle
            .check_engine_extensions_for_file_render()
            .map_err(|error| error.message)?;

        cli.mode = bundle.mode.renderer();
        if let Some(rate) = bundle.sample_rate_hz {
            cli.rate = Some(rate);
        }
        if let Some(head) = &bundle.head {
            if let Some(sofa) = &head.sofa {
                cli.sofa = Some(sofa.asset.path.clone());
                if let Some(mm) = sofa.itd_radius_mm {
                    cli.sofa_itd_radius_mm = Some(mm);
                }
                if let Some(mm) = sofa.source_radius_mm {
                    cli.sofa_source_radius_mm = Some(mm);
                }
                if let Some(masked) = sofa.masked_magls {
                    cli.masked_magls = masked;
                }
            }
            if let Some(mesh) = &head.mesh {
                cli.head_mesh = Some(mesh.path.clone());
            }
        }
        if let Some(room) = &bundle.room {
            if let Some(preset) = room.preset {
                cli.room = RoomChoice::Shoebox(preset);
            }
            if let Some(json) = &room.json {
                cli.room_json = Some(json.path.clone());
            }
            if let Some(quality) = room.quality {
                cli.room_quality = quality;
            }
        }
        apply_engine_keys(cli, &bundle)?;
        for key in &bundle.plus_keys {
            apply_plus_key(cli, &bundle.plus, key);
        }
        if let Some(note) = bundle.ignored_note() {
            eprintln!("note: {note}");
        }
        cli.profile_ignored = bundle.ignored.iter().cloned().collect();
        cli.profile_source = Some(ProfileSource { doc: bundle.doc });
        Ok(())
    }

    /// Write a path the way the bundle will read it back: relative to the
    /// sidecar's own directory when the asset lives underneath it, absolute
    /// otherwise. A relative command-line path is first anchored at the CWD so
    /// the sidecar never re-interprets it against the wrong directory.
    pub(super) fn write_path(dir: &Path, path: &Path) -> String {
        // Anchor both sides. A relative `dir` (`--profile-save out/p.json`)
        // compared against a CWD-anchored asset path never matches, so an asset
        // sitting right beside the sidecar would be recorded as an absolute
        // path. `absolute_dir` is the same anchoring the HpTF sidecar writer
        // applies before calling this function.
        // SABOTAGE (env-gated, test-only): keep the raw directory so the
        // relative-sidecar test can be shown red.
        let dir = if profile_relative_sidecar_sabotage() {
            dir.to_path_buf()
        } else {
            absolute_dir(dir)
        };
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        };
        match absolute.strip_prefix(&dir) {
            Ok(rel) if !rel.as_os_str().is_empty() => rel.to_string_lossy().into_owned(),
            _ => absolute.to_string_lossy().into_owned(),
        }
    }

    /// Lowercase hex, matching the digest spelling the frozen schema records.
    fn hex(digest: &[u8; 32]) -> String {
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn asset_sha(path: &Path) -> Result<String, String> {
        let digest = pipeline::file_sha256(path).map_err(|e| e.to_string())?;
        Ok(hex(&digest))
    }

    /// `engine.mode` for the effective configuration: `3d` when a measured/BEM
    /// head personalizes the Plus render, `plus` otherwise. This is the
    /// product contract, not the `--mode` spelling.
    fn engine_mode(cli: &Cli) -> &'static str {
        if cli.sofa.is_some() || cli.head_mesh.is_some() {
            "3d"
        } else {
            "plus"
        }
    }

    /// The room identity the effective configuration carries: a preset, an
    /// explicit JSON file, or none.
    fn room_identity(cli: &Cli) -> Result<(Option<ShoeboxPreset>, Option<PathBuf>), String> {
        if let Some(path) = &cli.room_json {
            if let Some(name) = path
                .to_str()
                .and_then(|s| s.strip_prefix(pipeline::PRESET_ROOM_SCHEME))
            {
                let preset = ShoeboxPreset::parse(name)
                    .map_err(|e| format!("--profile-save: room spec `{}`: {e}", path.display()))?;
                return Ok((Some(preset), None));
            }
            return Ok((None, Some(path.clone())));
        }
        Ok(match cli.room {
            RoomChoice::Anechoic => (None, None),
            RoomChoice::Shoebox(preset) => (Some(preset), None),
        })
    }

    fn unix_now() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    /// Serialize the effective configuration as a `abras-profile/2` sidecar.
    ///
    /// The document starts from the one a `--profile-load` consumed (so
    /// provenance, `scan`, `room.metadata` and unknown keys survive a
    /// round-trip), then every section the CLI owns is rewritten from the
    /// effective configuration. Personalization values live only in
    /// `head.*`/`room.*`; the `PlusCfg` snapshot is normalized so each value
    /// has exactly one home.
    pub fn save(cli: &Cli, path: &Path) -> Result<(), String> {
        let cfg = cli.render_cfg()?;
        // The sidecar must describe a configuration that could actually run:
        // validate the effective DSP settings here too, because `--profile-save`
        // without input exits before main's normal validation block.
        cfg.limiter
            .validate()
            .map_err(|e| format!("--profile-save: {e}"))?;
        cfg.upmix
            .validate()
            .map_err(|e| format!("--profile-save: {e}"))?;
        // The pipeline's `check_upmix_mode` refuses these pairs for a stereo
        // mask, and the profile this save writes declares `engine.layout =
        // "stereo"`: without the same check the sidecar would describe a graph
        // the renderer rejects for the layout it records.
        // SABOTAGE (env-gated, test-only): skip the check so the save-time
        // refusal test can be shown red.
        if !profile_skip_upmix_validation_sabotage()
            && cfg.upmix.enable
            && cfg.upmix.layout == UpmixLayout::Hoa7
        {
            if cfg.upmix.mode == UpmixMode::Legacy {
                return Err(
                    "--profile-save: --upmix-layout hoa7 is the non-legacy order-7 binaural \
                     path; the legacy engine emits a 7.1 bed and ignores the layout — pass \
                     --upmix-mode exact-itu"
                        .to_string(),
                );
            }
            if cfg.plus.room_preset != RoomPreset::Anechoic || cfg.room_json.is_some() {
                return Err(
                    "--profile-save: upmix layout hoa7 is the anechoic binaural path and does \
                     not run the Plus room renderer (the --room path is the bed upmix + \
                     LateHoaBus); drop --room/--room-json, or choose --upmix-layout 7.1.4/9.1.6 \
                     for a room render"
                        .to_string(),
                );
            }
        }
        cfg.enhance
            .validate()
            .map_err(|e| format!("--profile-save: {e}"))?;
        cfg.unmask
            .validate()
            .map_err(|e| format!("--profile-save: {e}"))?;
        if cfg.renderer == RendererMode::Plus {
            cfg.plus
                .validate()
                .map_err(|e| format!("--profile-save: {e}"))?;
        }
        // The IR bounds are part of the same pre-flight. `main` skips
        // `validate_render_cfg` on the no-input save path, so without this a
        // sidecar could describe an IR graph the renderer refuses.
        // SABOTAGE (env-gated, test-only): skip the check so the save-time
        // refusal test can be shown red.
        if !profile_skip_ir_validation_sabotage() {
            validate_ir_cfg(&cfg.ir).map_err(|e| format!("--profile-save: {e}"))?;
        }
        let sidecar_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut doc = cli
            .profile_source
            .as_ref()
            .and_then(|source| source.doc.as_object().cloned())
            .unwrap_or_default();

        doc.insert(
            "schema".to_string(),
            Value::String(profile_bundle::SCHEMA.to_string()),
        );
        doc.insert("created_unix_s".to_string(), serde_json::json!(unix_now()));

        let mut build = doc
            .get("build")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        build.insert(
            "abras_version".to_string(),
            Value::String(env!("CARGO_PKG_VERSION").to_string()),
        );
        doc.insert("build".to_string(), Value::Object(build));

        let mut engine = doc
            .get("engine")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        engine.insert(
            "mode".to_string(),
            Value::String(engine_mode(cli).to_string()),
        );
        let mut plus_value = serde_json::to_value(&cfg.plus)
            .map_err(|e| format!("cannot serialize PlusCfg: {e}"))?;
        if let Some(obj) = plus_value.as_object_mut() {
            obj.insert("sofa".to_string(), Value::Null);
            obj.insert("sofa_itd_radius_m".to_string(), Value::Null);
            obj.insert("sofa_source_radius_m".to_string(), Value::Null);
            obj.insert("masked_magls".to_string(), Value::Bool(false));
            obj.insert(
                "room_preset".to_string(),
                Value::String("anechoic".to_string()),
            );
            obj.insert(
                "room_quality".to_string(),
                Value::String("preview".to_string()),
            );
            // Machine knobs describe the host, not the bundle: preserve what a
            // loaded document stated instead of overwriting it with this
            // machine's effective values. `ABRAS_SABOTAGE_PROFILE_KNOB_DROP`
            // skips the copy so `profile_save_preserves_the_machine_knobs_...`
            // can be shown red (the copy is otherwise unexercised).
            if !profile_knob_drop_sabotage() {
                for key in ["use_cuda", "cuda_tensor_precision"] {
                    let stated = cli
                        .profile_source
                        .as_ref()
                        .and_then(|source| source.doc.get("engine"))
                        .and_then(|engine| engine.get("plus_cfg"))
                        .and_then(Value::as_object)
                        .and_then(|plus| plus.get(key));
                    if let Some(value) = stated {
                        obj.insert(key.to_string(), value.clone());
                    }
                }
            }
        }
        engine.insert("plus_cfg".to_string(), plus_value);
        match cli.rate {
            Some(rate) => {
                engine.insert("sample_rate_hz".to_string(), serde_json::json!(rate));
            }
            None => {
                engine.remove("sample_rate_hz");
            }
        }
        engine.insert("layout".to_string(), Value::String("stereo".to_string()));
        // The engine extension blocks the bundle can express. A fresh save from
        // flags used to write only mode/plus_cfg/sample_rate_hz/layout, so a
        // profile saved from `--vbe --retinex …` silently lost those stages on
        // the next load. SABOTAGE (env-gated, test-only): the drop switch makes
        // `profile_save_records_the_engine_extension_blocks` go red.
        if !profile_engine_extension_drop_sabotage() {
            if cli.vbe {
                engine.insert(
                    "vbe".to_string(),
                    serde_json::to_value(cfg.vbe)
                        .map_err(|e| format!("cannot serialize VbeCfg: {e}"))?,
                );
            }
            if cli.retinex {
                engine.insert(
                    "retinex".to_string(),
                    serde_json::to_value(cfg.retinex)
                        .map_err(|e| format!("cannot serialize RetinexCfg: {e}"))?,
                );
            }
            // The bus input is stated only through `engine.ambisonic_routing`;
            // `auto` is the render default and projects to no bus selection, so
            // it cannot carry `--input-ambisonic` through a save. Refuse rather
            // than write a sidecar that loses the bus on the next load.
            let expressible_route = match cli.ambisonic_routing {
                Some(AmbisonicRouting::Hoa7Binaural) => Some(AmbisonicRouting::Hoa7Binaural),
                Some(AmbisonicRouting::BedAuto) => Some(AmbisonicRouting::BedAuto),
                _ => None,
            };
            if cli.input_ambisonic && expressible_route.is_none() {
                return Err(
                    "--profile-save cannot record `--input-ambisonic` with the default \
                     (`auto`) routing: the bundle states the bus input through \
                     `engine.ambisonic_routing`, so name `--ambisonic-routing hoa7` or \
                     `--ambisonic-routing bed-auto`"
                        .to_string(),
                );
            }
            if let Some(routing) = expressible_route {
                engine.insert(
                    "ambisonic_routing".to_string(),
                    Value::String(routing.as_str().to_string()),
                );
            }
        }
        doc.insert("engine".to_string(), Value::Object(engine));

        let mut head = doc
            .get("head")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        // Keep the vocabulary the bundle was written with (`measured-sofa`,
        // `scan-bem`) when the head itself did not change; only a fresh save
        // or a head swap falls back to the canonical spelling.
        let prior_source = head
            .get("source")
            .and_then(Value::as_str)
            .map(str::to_string);
        for key in ["source", "sofa", "head_mesh"] {
            head.remove(key);
        }
        if let Some(mesh) = &cli.sofa {
            let source = match prior_source.as_deref() {
                Some("measured-sofa") => "measured-sofa",
                _ => "sofa",
            };
            head.insert("source".to_string(), Value::String(source.to_string()));
            let mut m = Map::new();
            m.insert(
                "path".to_string(),
                Value::String(write_path(sidecar_dir, mesh)),
            );
            m.insert("sha256".to_string(), Value::String(asset_sha(mesh)?));
            if let Some(mm) = cli.sofa_itd_radius_mm {
                m.insert("itd_radius_mm".to_string(), serde_json::json!(mm));
            }
            if let Some(mm) = cli.sofa_source_radius_mm {
                m.insert("source_radius_mm".to_string(), serde_json::json!(mm));
            }
            m.insert("masked_magls".to_string(), Value::Bool(cli.masked_magls));
            head.insert("sofa".to_string(), Value::Object(m));
        } else if let Some(mesh) = &cli.head_mesh {
            let source = match prior_source.as_deref() {
                Some("scan-bem") => "scan-bem",
                _ => "bem-mesh",
            };
            head.insert("source".to_string(), Value::String(source.to_string()));
            let mut m = Map::new();
            m.insert(
                "path".to_string(),
                Value::String(write_path(sidecar_dir, mesh)),
            );
            m.insert("sha256".to_string(), Value::String(asset_sha(mesh)?));
            head.insert("head_mesh".to_string(), Value::Object(m));
        }
        if head.is_empty() {
            doc.remove("head");
        } else {
            doc.insert("head".to_string(), Value::Object(head));
        }

        let mut room = doc
            .get("room")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let had_quality = room.contains_key("quality");
        for key in ["preset", "json", "quality", "source"] {
            room.remove(key);
        }
        let (preset, json_path) = room_identity(cli)?;
        // The reserved `bake.room_spec` must keep agreeing with `room.*`; a
        // room changed since the bundle was written would otherwise leave the
        // saved document self-contradictory.
        let current_spec = match (&preset, &json_path) {
            (Some(preset), _) => Some(format!(
                "{}{}",
                pipeline::PRESET_ROOM_SCHEME,
                preset.as_str()
            )),
            (None, Some(path)) => Some(write_path(sidecar_dir, path)),
            (None, None) => None,
        };
        if let Some(preset) = preset {
            room.insert(
                "preset".to_string(),
                Value::String(preset.as_str().to_string()),
            );
            room.insert("source".to_string(), Value::String("preset".to_string()));
        } else if let Some(path) = json_path {
            room.insert("source".to_string(), Value::String("json".to_string()));
            let mut m = Map::new();
            m.insert(
                "path".to_string(),
                Value::String(write_path(sidecar_dir, &path)),
            );
            m.insert("sha256".to_string(), Value::String(asset_sha(&path)?));
            room.insert("json".to_string(), Value::Object(m));
        } else if !room.is_empty() || cli.room_quality != RoomQuality::Preview || had_quality {
            room.insert("source".to_string(), Value::String("anechoic".to_string()));
        }
        if had_quality || cli.room_quality != RoomQuality::Preview {
            room.insert(
                "quality".to_string(),
                Value::String(cli.room_quality.as_str().to_string()),
            );
        }
        if room.is_empty() {
            doc.remove("room");
        } else {
            doc.insert("room".to_string(), Value::Object(room));
        }
        if let Some(bake) = doc.get_mut("bake").and_then(Value::as_object_mut)
            && bake.contains_key("room_spec")
        {
            match &current_spec {
                Some(spec) => {
                    bake.insert("room_spec".to_string(), Value::String(spec.clone()));
                }
                None => {
                    bake.remove("room_spec");
                }
            }
        }
        if doc
            .get("bake")
            .and_then(Value::as_object)
            .is_some_and(Map::is_empty)
        {
            doc.remove("bake");
        }

        let text = serde_json::to_string_pretty(&Value::Object(doc))
            .map_err(|e| format!("cannot serialize the profile: {e}"))?;
        std::fs::write(path, format!("{text}\n"))
            .map_err(|e| format!("--profile-save: cannot write {}: {e}", path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The affirmative-only predicate: `1`/`true` enable; unset, `0`, empty, `false` and any
    /// other value disable. A gate that exports every `ABRAS_SABOTAGE_*` as `0` must not perturb
    /// the render paths.
    #[test]
    fn sabotage_flags_require_an_explicit_affirmative() {
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("2"),
        ] {
            assert!(!sabotage_flag_enabled(off), "{off:?} must be disabled");
        }
        for on in [Some("1"), Some("true")] {
            assert!(sabotage_flag_enabled(on), "{on:?} must be enabled");
        }
    }

    #[test]
    fn defaults_touch_nothing() {
        let c = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        let cfg = c.render_cfg().unwrap();
        assert!(!cfg.resample.enable, "resampling must be off by default");
        assert!(!cfg.ir.enable, "IR must be off by default");
        assert_eq!(cfg.out.dither, Dither::None, "no dither by default");
        // 24-bit, because that is the deepest FLAC stream ffmpeg's encoder
        // actually writes. The bytes are the same ones the old "32-bit" default
        // produced — only the label was wrong.
        assert_eq!(cfg.out.depth, BitDepth::S24);
        assert!(matches!(cfg.out.format, OutFormat::Flac { level: 8 }));
        assert!(cfg.out.copy_metadata);
        assert!(!cfg.out.overwrite);
    }

    /// `--plus-nupola` selects the Gardner non-uniform engine (default) or the
    /// uniform FDL-UPOLA reference, and `--ear-canal-mm 0` reaches the
    /// documented canal-model disable instead of being refused by the parser.
    #[test]
    fn plus_nupola_and_zero_ear_canal_reach_render_cfg() {
        let default = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        assert!(default.render_cfg().unwrap().plus.nupola);

        let uniform = Cli::try_parse_from(["abras", "--plus-nupola", "false", "x.mka"]).unwrap();
        assert!(!uniform.render_cfg().unwrap().plus.nupola);
        let uniform_eq = Cli::try_parse_from(["abras", "--plus-nupola=false", "x.mka"]).unwrap();
        assert!(!uniform_eq.render_cfg().unwrap().plus.nupola);

        let zero = Cli::try_parse_from(["abras", "--ear-canal-mm", "0", "x.mka"]).unwrap();
        assert_eq!(zero.render_cfg().unwrap().plus.ear_canal_mm, 0.0);
        assert_eq!(parse_ear_canal_mm("0").unwrap(), 0.0);
        assert_eq!(parse_ear_canal_mm("38").unwrap(), 38.0);
        for bad in ["-1", "14.9", "38.1", "NaN", "inf", "twenty"] {
            assert!(parse_ear_canal_mm(bad).is_err(), "{bad:?} must be refused");
        }
    }

    /// H12: the `--stand-to-ear*` flags resolve into a validated core config,
    /// and the refusals name the offending flag or field.
    #[test]
    fn stand_to_ear_flags_resolve_to_a_validated_config() {
        use abras_core::stand_to_ear::{CaptureMode, SourceModel};

        // A render command with no bake flags: the default is off, a no-op.
        let plain = parse_cli(&["in.wav"]);
        let cfg = stand_to_ear_config(&plain).expect("a plain render resolves");
        assert!(!cfg.is_active());

        // A blocked-canal bake with a 27 mm canal.
        let blocked = parse_cli(&[
            "x.mka",
            "--hptf-bake",
            "--stand-to-ear",
            "blocked",
            "--stand-to-ear-canal-mm",
            "27",
        ]);
        let cfg = stand_to_ear_config(&blocked).unwrap();
        assert_eq!(cfg.mode, CaptureMode::BlockedCanal);
        assert!((cfg.canal_mm - 27.0).abs() < 1e-12);
        assert!(matches!(cfg.source, SourceModel::FreeField));
        assert!(cfg.is_active());

        // An in-ear probe that leaves under 15 mm of canal is refused.
        let too_deep = parse_cli(&[
            "x.mka",
            "--hptf-bake",
            "--stand-to-ear",
            "in-ear",
            "--stand-to-ear-canal-mm",
            "20",
            "--stand-to-ear-probe-mm",
            "10",
        ]);
        let err = stand_to_ear_config(&too_deep).unwrap_err();
        assert!(err.contains("at least 15"), "{err}");

        // Measured source without its knot file is refused, and the file is
        // read only for that model.
        let missing = parse_cli(&[
            "x.mka",
            "--hptf-bake",
            "--stand-to-ear",
            "blocked",
            "--stand-to-ear-source",
            "measured",
        ]);
        let err = stand_to_ear_config(&missing).unwrap_err();
        assert!(err.contains("--stand-to-ear-source-file"), "{err}");

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let knots = std::env::temp_dir().join(format!(
            "abras-stand-to-ear-{}-{unique}.csv",
            std::process::id()
        ));
        std::fs::write(
            &knots,
            "# measured source\n20,2000000,-9000000\n1000,4000000,-2000000\n10000,9000000,1000000\n",
        )
        .unwrap();
        let measured = parse_cli(&[
            "x.mka",
            "--hptf-bake",
            "--stand-to-ear",
            "in-ear",
            "--stand-to-ear-probe-mm",
            "4",
            "--stand-to-ear-source",
            "measured",
            "--stand-to-ear-source-file",
            knots.to_str().unwrap(),
        ]);
        let cfg = stand_to_ear_config(&measured).unwrap();
        match &cfg.source {
            SourceModel::Measured(points) => {
                assert_eq!(points.len(), 3);
                assert!((points[1].f_hz - 1_000.0).abs() < 1e-12);
                assert!((points[1].re_rayl - 4.0e6).abs() < 1e-6);
            }
            other => panic!("expected measured source, got {other:?}"),
        }

        // A descending frequency is refused by the core validator.
        std::fs::write(&knots, "1000,4000000,-2000000\n20,2000000,-9000000\n").unwrap();
        let err = stand_to_ear_config(&measured).unwrap_err();
        assert!(err.contains("strictly increasing"), "{err}");
        let _ = std::fs::remove_file(&knots);
    }

    /// H12 end to end: `--stand-to-ear blocked` reaches the written bake. The
    /// same measured set baked `off` and `blocked` must produce different SOFA
    /// bytes, and the sidecar must record the conversion; `off` records null.
    ///
    /// `ABRAS_SABOTAGE_STAND_TO_EAR_BAKE=1` skips the conversion, so the two
    /// bakes are byte-identical and this test goes red.
    #[test]
    fn hptf_bake_applies_the_stand_to_ear_conversion() {
        use abras_core::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("abras-h12-bake-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // The same tiny but valid measured set the GUI bake tests use.
        let (m, r, n) = (2usize, 2usize, 3usize);
        let mut ir = Vec::with_capacity(m * r * n);
        for m_idx in 0..m {
            for r_idx in 0..r {
                for n_idx in 0..n {
                    ir.push((m_idx * 100 + r_idx * 10 + n_idx) as f64);
                }
            }
        }
        let set = SimpleFreeFieldHrir {
            metadata: SofaMetadata::default(),
            m,
            r,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples: vec![1.0; m * r],
            source_position: vec![[10.0, 20.0, 1.0], [30.0, -40.0, 1.0]],
            receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        };
        let head = dir.join("head.sofa");
        abras_core::sofa::write_sofa_file(&head, &set).expect("write the measured set");
        let target = dir.join("target.csv");
        std::fs::write(&target, "20,0.0\n1000,0.0\n20000,0.0\n").unwrap();

        let run = |tag: &str, extra: &[&str]| -> HptfBakeExport {
            let sub = dir.join(tag);
            std::fs::create_dir_all(&sub).unwrap();
            let input = sub.join("head.sofa");
            std::fs::copy(&head, &input).unwrap();
            let mut owned = vec![
                "x.mka".to_string(),
                "--hptf-bake".to_string(),
                "--sofa".to_string(),
                input.to_str().unwrap().to_string(),
                "--df-target".to_string(),
                target.to_str().unwrap().to_string(),
            ];
            owned.extend(extra.iter().map(|s| (*s).to_string()));
            let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
            let cli = parse_cli(&refs);
            bake_hptf_action(&cli).expect("the bake succeeds")
        };

        let off = run("off", &[]);
        let blocked = run("blocked", &["--stand-to-ear", "blocked"]);
        assert!(off.stand_to_ear.is_none(), "off records no conversion");
        assert!(
            blocked
                .stand_to_ear
                .as_deref()
                .is_some_and(|s| s.contains("blocked")),
            "blocked records the conversion: {:?}",
            blocked.stand_to_ear
        );
        assert_ne!(
            std::fs::read(&off.sofa).unwrap(),
            std::fs::read(&blocked.sofa).unwrap(),
            "the stand->ear conversion must reach the written bake"
        );
        let sidecar: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&blocked.sidecar).unwrap()).unwrap();
        assert_eq!(sidecar["stand_to_ear"]["mode"], "blocked");
        assert_eq!(
            sidecar["stand_to_ear"]["canal_mm"].as_f64(),
            Some(25.0),
            "the default canal length is recorded"
        );
        let off_sidecar: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&off.sidecar).unwrap()).unwrap();
        assert!(off_sidecar["stand_to_ear"].is_null());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ply_head_mesh_is_staged_as_obj_and_cleaned_up() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let ply_path = std::env::temp_dir().join(format!(
            "abras-head-mesh-test-{}-{unique}.ply",
            std::process::id()
        ));
        let ply = "ply\n\
format ascii 1.0\n\
element vertex 4\n\
property float x\n\
property float y\n\
property float z\n\
element face 4\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0\n1 0 0\n0 1 0\n0 0 1\n\
3 0 1 2\n3 0 1 3\n3 0 2 3\n3 1 2 3\n";
        std::fs::write(&ply_path, ply).unwrap();

        let mut c =
            Cli::try_parse_from(["abras", "--head-mesh", ply_path.to_str().unwrap(), "x.mka"])
                .unwrap();
        let guard = prepare_head_mesh(&mut c).unwrap().expect("PLY is staged");
        let staged = c.head_mesh.clone().expect("head mesh repointed");
        assert_eq!(staged.extension().and_then(|e| e.to_str()), Some("obj"));
        let obj = std::fs::read_to_string(&staged).unwrap();
        assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), 4);
        assert_eq!(obj.lines().filter(|l| l.starts_with("f ")).count(), 4);

        drop(guard);
        assert!(!staged.exists(), "temporary OBJ must be removed on drop");
        let _ = std::fs::remove_file(&ply_path);
    }

    /// Regression (audit #7): staging a `.ply` used `std::fs::write` and built
    /// `TempObj` only after the write returned, so a write failure propagated
    /// through `?` before the guard existed, leaving the partial file behind.
    /// The injected writer fails after the file is created — exactly that
    /// window; the helper must remove the just-created staged OBJ on the way
    /// out instead of leaking it.
    #[test]
    fn a_failed_staged_mesh_write_leaves_no_partial_file() {
        let dir = profile_tmp_dir("staged-cleanup");
        let staged = dir.join("head.obj");

        // The happy path returns the guard that owns the staged OBJ.
        let guard =
            write_staged_mesh(&staged, "v 0 0 0\n").expect("a fresh staged path is writable");
        assert_eq!(std::fs::read_to_string(&staged).unwrap(), "v 0 0 0\n");
        drop(guard);
        assert!(!staged.exists(), "the guard removes the staged OBJ on drop");

        // A writer that fails after creating the file must not leave it behind.
        let error = write_staged_mesh_with(&staged, |file| {
            file.write_all(b"partial")?;
            Err(std::io::Error::other("injected write failure"))
        })
        .expect_err("the injected failure propagates");
        assert_eq!(error.to_string(), "injected write failure");
        assert!(
            !staged.exists(),
            "a failed write must not leave the partially written staged OBJ behind"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The staged path is process-unique, but the guard must still never
    /// replace a file it did not create: a pre-existing path is an error and
    /// the sentinel is untouched.
    #[test]
    fn a_staged_mesh_write_never_overwrites_an_existing_file() {
        let dir = profile_tmp_dir("staged-exclusive");
        let staged = dir.join("head.obj");
        std::fs::write(&staged, "sentinel\n").unwrap();
        let error = write_staged_mesh(&staged, "v 0 0 0\n")
            .expect_err("an existing path must not be replaced");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists, "{error}");
        assert_eq!(
            std::fs::read_to_string(&staged).unwrap(),
            "sentinel\n",
            "the pre-existing file must be untouched"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// F3: the bridge dispatch used to return before the `.ply` staging, while
    /// both bridge engines hand `cfg.head_mesh` to `TriangleMesh::from_obj_file`
    /// (the hoa7 verb directly, the plus bed through `pipeline::render_file`),
    /// so `--head-mesh scan.ply --bridge-render` always failed to parse. The
    /// dispatch helper must stage first, and the staged OBJ must read as a mesh.
    #[test]
    fn bridge_render_stages_a_ply_head_before_the_dispatch() {
        let dir = profile_tmp_dir("bridge-ply");
        let ply_path = dir.join("head.ply");
        let ply = "ply\n\
format ascii 1.0\n\
element vertex 4\n\
property float x\n\
property float y\n\
property float z\n\
element face 4\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0\n1 0 0\n0 1 0\n0 0 1\n\
3 0 1 2\n3 0 1 3\n3 0 2 3\n3 1 2 3\n";
        std::fs::write(&ply_path, ply).unwrap();

        let mut c = parse_cli(&[
            "x.mka",
            "--bridge-render",
            "--bridge-mode",
            "hoa7",
            "--head-mesh",
            ply_path.to_str().unwrap(),
        ]);
        // The old order handed this raw path to `TriangleMesh::from_obj_file`.
        let raw = c.render_cfg().unwrap().head_mesh.expect("head in cfg");
        assert_eq!(raw.extension().and_then(|e| e.to_str()), Some("ply"));
        assert!(
            abras_core::bem::TriangleMesh::from_obj_file(&raw).is_err(),
            "a raw .ply must not parse as OBJ, or this test cannot discriminate"
        );

        // The dispatch `main` uses stages the scan before any engine reads it.
        let (guard, _code) = bridge_render_with_staged_head(&mut c);
        let guard = guard.expect("PLY must be staged before the bridge dispatch");
        let staged = c
            .render_cfg()
            .unwrap()
            .head_mesh
            .expect("staged head in cfg");
        assert_eq!(staged.extension().and_then(|e| e.to_str()), Some("obj"));
        let mesh = abras_core::bem::TriangleMesh::from_obj_file(&staged)
            .expect("the staged OBJ must be readable by the bridge engines");
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.faces.len(), 4);

        drop(guard);
        assert!(!staged.exists(), "temporary OBJ must be removed on drop");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn head_mesh_rejects_unknown_extensions() {
        let mut c = Cli::try_parse_from(["abras", "--head-mesh", "head.stl", "x.mka"]).unwrap();
        let err = prepare_head_mesh(&mut c).unwrap_err();
        assert!(err.contains(".obj and .ply"), "{err}");
    }

    #[test]
    fn sofa_out_exports_without_input_and_requires_a_head_mesh() {
        let c = Cli::try_parse_from(["abras", "--head-mesh", "head.obj", "--sofa-out", "out.sofa"])
            .unwrap();
        assert_eq!(c.sofa_out.as_deref(), Some(Path::new("out.sofa")));
        assert_eq!(
            c.sofa_directions,
            abras_core::sofa::BEM_SOFA_DIRECTION_COUNT
        );

        // The head dependency is checked by the export itself, not by clap
        // `requires`, so a profile-supplied mesh can satisfy it.
        let c = Cli::try_parse_from(["abras", "--sofa-out", "out.sofa", "x.mka"]).unwrap();
        let Err(err) = export_bem_sofa(&c, Path::new("out.sofa")) else {
            panic!("--sofa-out without a head must be refused");
        };
        assert!(
            err.contains("--head-mesh"),
            "--sofa-out without --head-mesh must be refused: {err}"
        );
    }

    #[test]
    fn hesuvi_out_exports_without_input_and_requires_a_measured_sofa() {
        let c = Cli::try_parse_from(["abras", "--sofa", "head.sofa", "--hesuvi-out", "hesuvi"])
            .unwrap();
        assert_eq!(c.hesuvi_out.as_deref(), Some(Path::new("hesuvi")));
        assert_eq!(c.hesuvi_rate, 48_000);

        // The head dependency is checked after `--profile-load` can supply
        // `--sofa`, not by clap `requires`.
        let c = Cli::try_parse_from(["abras", "--hesuvi-out", "hesuvi"]).unwrap();
        let err = validate_hesuvi_out(&c).unwrap_err();
        assert!(err.contains("--sofa"), "--hesuvi-out without --sofa: {err}");

        let c = Cli::try_parse_from([
            "abras",
            "--sofa",
            "head.sofa",
            "--head-mesh",
            "head.obj",
            "--hesuvi-out",
            "hesuvi",
        ])
        .unwrap();
        let err = validate_hesuvi_out(&c).unwrap_err();
        assert!(err.contains("--head-mesh"), "{err}");
    }

    #[test]
    fn hesuvi_out_is_a_mode_verb() {
        let err = Cli::try_parse_from([
            "abras",
            "--sofa",
            "head.sofa",
            "--hesuvi-out",
            "hesuvi",
            "--sofa-out",
            "out.sofa",
        ])
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--hesuvi-out") && err.contains("--sofa-out"),
            "the two action verbs must conflict: {err}"
        );
    }

    #[test]
    fn sofa_directions_parser_enforces_the_stated_grid_range() {
        assert_eq!(parse_sofa_directions("256").unwrap(), 256);
        assert_eq!(parse_sofa_directions("1200").unwrap(), 1200);
        assert!(parse_sofa_directions("255").is_err());
        assert!(parse_sofa_directions("1201").is_err());
        assert!(parse_sofa_directions("many").is_err());
    }

    #[test]
    fn xtc_knob_parsers_name_the_flag_and_reject_bad_values() {
        for (flag, value) in [
            ("--xtc-span-deg", "NaN"),
            ("--xtc-span-deg", "0"),
            ("--xtc-span-deg", "61"),
            ("--xtc-dist-m", "inf"),
            ("--xtc-dist-m", "0.1"),
            ("--xtc-reg-beta", "-1"),
            ("--xtc-reg-beta", "NaN"),
            ("--xtc-bass-hz", "-1"),
            ("--xtc-bass-hz", "inf"),
        ] {
            let arg = format!("{flag}={value}");
            let err = Cli::try_parse_from(["abras", "--xtc", &arg, "in.wav"])
                .expect_err("a bad XTC knob must be refused by the parser")
                .to_string();
            assert!(
                err.contains(flag),
                "{flag}={value} must name the flag: {err}"
            );
        }
        let cli = Cli::try_parse_from([
            "abras",
            "--xtc",
            "--xtc-span-deg",
            "20",
            "--xtc-dist-m",
            "0.9",
            "--xtc-reg-beta",
            "0.02",
            "--xtc-bass-hz",
            "0",
            "in.wav",
        ])
        .unwrap();
        assert_eq!(cli.xtc_bass_hz, Some(0.0));
    }

    #[test]
    fn target_trim_parsers_name_the_flag_and_reject_non_finite_values() {
        for flag in ["--target-bass", "--target-mid", "--target-tilt"] {
            for value in ["NaN", "inf", "-inf"] {
                let arg = format!("{flag}={value}");
                let err = Cli::try_parse_from(["abras", "--hptf-bake", &arg, "in.wav"])
                    .expect_err("a non-finite target trim must be refused by the parser")
                    .to_string();
                assert!(
                    err.contains(flag),
                    "{flag}={value} must name the flag: {err}"
                );
            }
        }
        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--target-bass",
            "-1.5",
            "--target-tilt",
            "0",
            "in.wav",
        ])
        .unwrap();
        assert_eq!(cli.target_bass, Some(-1.5));
        assert_eq!(cli.target_tilt, Some(0.0));
    }

    #[test]
    fn late_measurement_flag_errors_name_the_typed_flag() {
        for (flag, value) in [
            ("--hptf-fft-size", "300"),
            ("--hptf-ir-length", "0"),
            ("--hptf-ir-length", "70000"),
            ("--hptf-pre-roll", "70000"),
            ("--hptf-smoothing-octaves", "NaN"),
        ] {
            let cli =
                Cli::try_parse_from(["abras", "--hptf-sweep", "in.wav", flag, value]).unwrap();
            let err = validate_hptf_measurement_flags(&cli)
                .expect_err("an invalid measurement flag must be refused");
            assert!(
                err.contains(flag),
                "{flag}={value} must name the flag: {err}"
            );
        }

        let cli =
            Cli::try_parse_from(["abras", "--hptf-bake", "--stand-to-ear-canal-mm", "50"]).unwrap();
        let err = stand_to_ear_config(&cli).expect_err("a 50 mm canal must be refused");
        assert!(err.contains("--stand-to-ear-canal-mm"), "{err}");

        let cli = Cli::try_parse_from([
            "abras",
            "--sofa",
            "head.sofa",
            "--hesuvi-out",
            "hesuvi",
            "--hesuvi-rate",
            "44100",
        ])
        .unwrap();
        let err = validate_hesuvi_out(&cli).expect_err("a non-48 kHz HeSuVi rate must be refused");
        assert!(err.contains("--hesuvi-rate"), "{err}");
    }

    #[test]
    fn sofa_out_path_must_end_in_a_sofa_file() {
        // The writer emits AES69 and nothing else; the GUI export builder
        // refuses the same paths with the same message (strict in both surfaces).
        assert!(validate_sofa_out_path(Path::new("out.sofa")).is_ok());
        assert!(validate_sofa_out_path(Path::new("out.SOFA")).is_ok());
        assert_eq!(
            validate_sofa_out_path(Path::new("out.wav")).unwrap_err(),
            "--sofa-out path must end in .sofa: out.wav"
        );
        assert!(validate_sofa_out_path(Path::new("out")).is_err());
    }

    #[test]
    fn sofa_out_refuses_a_measured_sofa_input() {
        // `--sofa` and `--sofa-out` are two head sources: the export synthesizes
        // from the mesh, so a measured set alongside it would be silently unused.
        let c = Cli::try_parse_from([
            "abras",
            "--head-mesh",
            "head.obj",
            "--sofa",
            "measured.sofa",
            "--sofa-out",
            "out.sofa",
        ])
        .unwrap();
        let Err(err) = export_bem_sofa(&c, Path::new("out.sofa")) else {
            panic!("the export must refuse a measured SOFA input");
        };
        assert!(
            err.contains("mutually exclusive") && err.contains("measured.sofa"),
            "the export must refuse a measured set, naming it: {err}"
        );
    }

    #[test]
    fn sofa_out_refusals_do_not_read_the_mesh() {
        // Both refusals are command-line-only, so they hold for paths that do
        // not exist: main runs them before the `.ply` staging read parses the
        // scan (the export repeats them for its direct callers).
        let c = Cli::try_parse_from([
            "abras",
            "--head-mesh",
            "/nonexistent/scan.ply",
            "--sofa-out",
            "/nonexistent/out.wav",
        ])
        .unwrap();
        let err = validate_sofa_out(&c, Path::new("/nonexistent/out.wav")).unwrap_err();
        assert!(err.contains("must end in .sofa"), "{err}");

        let c = Cli::try_parse_from([
            "abras",
            "--sofa",
            "/nonexistent/measured.sofa",
            "--head-mesh",
            "/nonexistent/scan.ply",
            "--sofa-out",
            "/nonexistent/out.sofa",
        ])
        .unwrap();
        let err = validate_sofa_out(&c, Path::new("/nonexistent/out.sofa")).unwrap_err();
        assert!(err.contains("mutually exclusive"), "{err}");
    }

    #[test]
    fn sofa_directions_requires_the_export_it_feeds() {
        // The flag only sizes the `--sofa-out` grid; without the export it
        // would be parsed and never read.
        assert!(
            Cli::try_parse_from(["abras", "--sofa-directions", "512", "x.mka"]).is_err(),
            "--sofa-directions without --sofa-out must be refused"
        );
        assert!(
            Cli::try_parse_from([
                "abras",
                "--head-mesh",
                "head.obj",
                "--sofa-out",
                "out.sofa",
                "--sofa-directions",
                "512",
            ])
            .is_ok()
        );
    }

    #[test]
    fn sofa_out_refuses_verbs_that_would_drop_it() {
        // `main` dispatches these verbs before the export (or the export
        // before them), so accepting a pair would silently skip the file the
        // user asked to write. `--dry-run` promises no writes, which the
        // export cannot honour. A loaded profile stays allowed: it supplies
        // the head the export needs.
        for extra in [
            vec!["--monitor"],
            vec!["--dry-run"],
            vec!["--bridge-render"],
            vec!["--bridge-decode"],
            vec!["--bridge-probe"],
            vec!["--caps"],
            vec!["--list-devices"],
        ] {
            let mut args = vec!["abras", "--head-mesh", "head.obj", "--sofa-out", "out.sofa"];
            args.extend(extra.iter().copied());
            args.push("x.mka");
            assert!(
                Cli::try_parse_from(&args).is_err(),
                "{extra:?} must not silently drop --sofa-out"
            );
        }
        assert!(
            Cli::try_parse_from([
                "abras",
                "--profile-load",
                "bundle.json",
                "--sofa-out",
                "out.sofa",
            ])
            .is_ok(),
            "a loaded profile may supply the head for the export"
        );
    }

    #[test]
    fn dry_run_refuses_the_bridge_verbs_that_ignore_it() {
        // The bridge verbs decode with their own front-end and never consult
        // `--dry-run`; accepting it would write output under a no-write flag.
        for verb in ["--bridge-decode", "--bridge-render"] {
            assert!(
                Cli::try_parse_from(["abras", "--dry-run", verb, "x.mka"]).is_err(),
                "{verb} would write output under --dry-run"
            );
        }
        // The ordinary batch path keeps the flag.
        assert!(Cli::try_parse_from(["abras", "--dry-run", "x.mka"]).is_ok());
    }

    #[test]
    fn verb_pairs_that_would_silently_drop_one_side_are_refused() {
        // Measured with `target/debug/abras` before the group existed: each of
        // these pairs parsed and exited 0 running only the earlier verb in
        // main's dispatch chain (`--caps`, `--list-devices`, `--bridge-probe`,
        // `--bridge-decode`, `--monitor`), silently dropping the other request.
        // The verbs are one mode, so the pair is refused rather than letting
        // dispatch order decide. `--bridge-render` + `--monitor` is absent: it
        // already had an ordered explicit refusal inside `bridge_render_files`.
        let pairs: &[(&str, &[&str])] = &[
            ("--caps", &["--list-devices"]),
            ("--caps", &["--bridge-probe"]),
            ("--caps", &["--bridge-decode"]),
            ("--caps", &["--bridge-render"]),
            ("--caps", &["--monitor"]),
            ("--caps", &["--dry-run"]),
            ("--list-devices", &["--bridge-probe"]),
            ("--list-devices", &["--bridge-decode"]),
            ("--list-devices", &["--bridge-render"]),
            ("--list-devices", &["--monitor"]),
            ("--list-devices", &["--dry-run"]),
            ("--bridge-probe", &["--bridge-decode"]),
            ("--bridge-probe", &["--bridge-render"]),
            ("--bridge-probe", &["--monitor"]),
            ("--bridge-probe", &["--dry-run"]),
            ("--bridge-decode", &["--bridge-render"]),
            ("--bridge-decode", &["--monitor"]),
            ("--monitor", &["--dry-run"]),
            ("--dry-run", &["--profile-save", "p.json"]),
        ];
        for (first, rest) in pairs {
            let mut args = vec!["abras", *first];
            args.extend(rest.iter().copied());
            args.push("x.mka");
            assert!(
                Cli::try_parse_from(&args).is_err(),
                "{first} {rest:?} must be refused: one side would be silently dropped"
            );
        }

        // One still-allowed combination per verb: the exclusivity must not
        // swallow the ordinary render flags, the bridge path selector, or the
        // profile load/save pair.
        for args in [
            vec!["abras", "--caps", "--json", "x.mka"],
            vec!["abras", "--list-devices", "--json"],
            vec!["abras", "--bridge-probe", "--bridge-path", "/nonexistent"],
            vec![
                "abras",
                "--bridge-decode",
                "--bridge-path",
                "/nonexistent",
                "x.mka",
            ],
            vec![
                "abras",
                "--bridge-render",
                "--bridge-layout",
                "9.1.6",
                "x.mka",
            ],
            vec!["abras", "--head-mesh", "head.obj", "--sofa-out", "out.sofa"],
            vec!["abras", "--monitor", "-r", "44100", "x.mka"],
            vec!["abras", "--dry-run", "x.mka"],
            vec!["abras", "--profile-save", "p.json"],
            vec!["abras", "--profile-load", "p.json", "--dry-run", "x.mka"],
        ] {
            assert!(
                Cli::try_parse_from(&args).is_ok(),
                "{args:?} must stay parseable"
            );
        }
    }

    #[test]
    fn threads_are_capped_at_the_cpu_count() {
        assert_eq!(parse_threads("1").unwrap(), 1);
        let big = util::max_threads() * 8 + 3;
        assert_eq!(
            parse_threads(&big.to_string()).unwrap(),
            util::max_threads(),
            "the ceiling is the machine, not the flag"
        );
        assert!(parse_threads("0").is_err());
        assert!(parse_threads("abc").is_err());
        assert_eq!(parse_threads("999999").unwrap(), util::max_threads());
    }

    #[test]
    fn dither_names_are_forgiving() {
        assert_eq!(parse_dither("low_shibata").unwrap(), Dither::LowShibata);
        assert_eq!(parse_dither("Low-Shibata").unwrap(), Dither::LowShibata);
        assert_eq!(parse_dither("triangular").unwrap(), Dither::Triangular);
        assert_eq!(parse_dither("wannamaker").unwrap(), Dither::Wannamaker);
        assert_eq!(parse_dither("psychoacoustic").unwrap(), Dither::Wannamaker);
        assert_eq!(parse_dither("none").unwrap(), Dither::None);
        assert!(parse_dither("voodoo").is_err());
    }

    #[test]
    fn room_quality_cuda_assess_and_wannamaker_reach_render_cfg() {
        let c = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--room",
            "control-room",
            "--room-quality",
            "production",
            "--cuda",
            "--dither",
            "wannamaker",
            "--assess",
            "studio-monitor",
            "x.mka",
        ])
        .unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(cfg.plus.room_quality, RoomQuality::Production);
        assert!(cfg.plus.use_cuda);
        assert_eq!(cfg.out.dither, Dither::Wannamaker);
        assert_eq!(cfg.transducer, TransducerProfile::StudioMonitor5In);
    }

    #[test]
    fn room_quality_without_a_room_is_refused_like_the_daemon() {
        // The daemon refuses a raised tier with no room (`RoomQualityNeedsRoom`);
        // the CLI mirrors it instead of silently ignoring the tier.
        // SABOTAGE: ABRAS_SABOTAGE_ROOM_QUALITY_GUARD=1 accepts the tier and goes red.
        let bare = Cli::try_parse_from(["abras", "--room-quality", "production", "x.mka"]).unwrap();
        let err = bare.render_cfg().unwrap_err();
        assert!(
            err.contains("--room-quality production"),
            "the refusal must name the flag and value: {err}"
        );
        assert!(err.contains("--room "), "must suggest --room: {err}");
        assert!(
            err.contains("--room-json"),
            "must suggest --room-json: {err}"
        );

        // Any real room selection satisfies it: the legacy presets, the
        // room-spec presets, and an explicit --room-json file.
        for args in [
            vec![
                "abras",
                "--mode",
                "plus",
                "--room",
                "control-room",
                "--room-quality",
                "production",
            ],
            vec![
                "abras",
                "--mode",
                "plus",
                "--room",
                "wigmore",
                "--room-quality",
                "production",
            ],
            vec![
                "abras",
                "--mode",
                "plus",
                "--room-json",
                "room.json",
                "--room-quality",
                "production",
            ],
        ] {
            let mut argv = args.clone();
            argv.push("x.mka");
            let c = Cli::try_parse_from(&argv).unwrap();
            assert_eq!(
                c.render_cfg().unwrap().plus.room_quality,
                RoomQuality::Production,
                "{args:?} must accept a raised tier"
            );
        }

        // The daemon exempts the default tier, which changes nothing; so does
        // the CLI, so `--room-quality preview` without a room stays accepted.
        let preview = Cli::try_parse_from(["abras", "--room-quality", "preview", "x.mka"]).unwrap();
        preview.render_cfg().unwrap();
    }

    #[test]
    fn rooms_are_accepted_by_the_plus_renderer() {
        for args in [
            vec!["abras", "--room", "control-room", "x.mka"],
            vec!["abras", "--room", "wigmore", "x.mka"],
            vec!["abras", "--room-json", "room.json", "x.mka"],
            vec!["abras", "x.mka"],
        ] {
            let c = Cli::try_parse_from(&args).unwrap();
            c.render_cfg().unwrap();
        }
    }

    #[test]
    fn two_head_models_are_refused_naming_both_paths() {
        // The daemon refuses the pair (`TwoHeadModels`) and the `--sofa` help
        // has always said the models are exclusive, but the CLI used to let the
        // measured set silently win and ignore the mesh. Same message class.
        // SABOTAGE: ABRAS_SABOTAGE_TWO_HEAD_MODELS=1 lets the pair through and goes red.
        let both = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--sofa",
            "measured.sofa",
            "--head-mesh",
            "scanned.obj",
            "x.mka",
        ])
        .unwrap();
        let err = both.render_cfg().unwrap_err();
        assert!(
            err.contains("mutually exclusive head models"),
            "the refusal must use the daemon's message class: {err}"
        );
        assert!(err.contains("measured.sofa"), "must name the SOFA: {err}");
        assert!(err.contains("scanned.obj"), "must name the mesh: {err}");

        // Either model alone is the normal path and must keep working.
        Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--sofa",
            "measured.sofa",
            "x.mka",
        ])
        .unwrap()
        .render_cfg()
        .unwrap();
        Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--head-mesh",
            "scanned.obj",
            "x.mka",
        ])
        .unwrap()
        .render_cfg()
        .unwrap();
    }

    #[test]
    fn room_help_lists_every_shoebox_preset() {
        // SABOTAGE: ABRAS_SABOTAGE_ROOM_HELP_DROP=1 drops the first preset and goes red.
        let help = cli_command().render_help().to_string();
        for preset in ShoeboxPreset::ALL {
            assert!(
                help.contains(preset.as_str()),
                "`--room` help omits `{}` ({preset:?}); it must be generated from \
                 ShoeboxPreset::ALL",
                preset.as_str()
            );
        }
        // Aliases are called out in the same line rather than masquerading as
        // separate presets; the legacy cinema-hall alias is named explicitly.
        assert!(help.contains("cinema-hall"), "legacy alias missing: {help}");
        assert!(
            help.contains("Hybrid 3D room preset"),
            "--room help did not render: {help}"
        );
    }

    /// The ambisonic help must describe the path the engine actually runs: the
    /// order-7 bus feeds the selected room and head when a room is chosen, and
    /// only the no-room case is a straight MagLS decode. The old claim that the
    /// room was bypassed predates that path, and the `hoa7` refusal must stay
    /// documented: that layout names no bed for the room to render into.
    #[test]
    fn input_ambisonic_help_describes_the_room_and_head_feed() {
        let help = cli_command().term_width(0).render_help().to_string();
        assert!(
            help.contains("rendered through the selected room and head"),
            "--input-ambisonic help lost the room/head feed: {help}"
        );
        assert!(
            help.contains("decoded straight to binaural L/R"),
            "--input-ambisonic help lost the anechoic decode: {help}"
        );
        assert!(
            !help.contains("room are bypassed"),
            "--input-ambisonic help still claims the room is bypassed: {help}"
        );
        assert!(
            help.contains("a room selection with it is refused"),
            "--upmix-layout hoa7 + room refusal is no longer documented: {help}"
        );
        assert!(
            help.contains("--ambisonic-routing"),
            "--input-ambisonic help omits the routing flag: {help}"
        );
        assert!(
            help.contains("bed-auto"),
            "--input-ambisonic help omits the bit-exact bed routing: {help}"
        );
    }

    /// The routing flag reaches the render config, the absent case keeps the
    /// historical `auto` behavior, and the flag without the bus is refused
    /// rather than accepted as an inert switch.
    ///
    /// `ABRAS_SABOTAGE_AMBISONIC_ROUTING_FLAG=1` accepts the orphan flag and
    /// drops the parsed routing, so both halves of this test go red.
    #[test]
    fn ambisonic_routing_selects_the_bus_decode_and_requires_the_bus() {
        for (token, want) in [
            ("auto", AmbisonicRouting::Auto),
            ("hoa7", AmbisonicRouting::Hoa7Binaural),
            ("bed-auto", AmbisonicRouting::BedAuto),
        ] {
            let cli = parse_cli(&["--input-ambisonic", "--ambisonic-routing", token, "x.wav"]);
            let cfg = cli.render_cfg().expect("the routing is valid on the bus");
            assert_eq!(cfg.ambisonic_routing, want, "`{token}` mapped wrong");
            assert!(cfg.input_ambisonic);
        }

        let absent = parse_cli(&["--input-ambisonic", "x.wav"]);
        assert_eq!(
            absent.render_cfg().unwrap().ambisonic_routing,
            AmbisonicRouting::Auto,
            "an absent flag must keep the historical auto behavior"
        );

        let orphan = parse_cli(&["--ambisonic-routing", "bed-auto", "x.wav"]);
        let err = orphan
            .render_cfg()
            .expect_err("routing without the bus must be refused");
        assert!(err.contains("--input-ambisonic"), "{err}");
    }

    /// The `--vbe*` block round-trips into `RenderCfg.vbe`, an absent block keeps
    /// the documented defaults, `--vbe` alone enables the stage, and knobs
    /// without `--vbe` are refused rather than accepted as inert switches.
    ///
    /// `ABRAS_SABOTAGE_VBE_ORPHAN_FLAGS=1` accepts the orphan knobs, so the
    /// refusal half of this test goes red.
    #[test]
    fn vbe_flags_round_trip_and_require_the_stage_flag() {
        let cli = parse_cli(&[
            "--vbe",
            "--vbe-freq",
            "90",
            "--vbe-amount",
            "0.8",
            "--vbe-original-bass",
            "0.0",
            "--vbe-drive-db",
            "-3",
            "--vbe-decay",
            "4.0",
            "--vbe-harmonics",
            "7",
            "--vbe-band-lo-oct",
            "0.75",
            "--vbe-band-hi-oct",
            "2.0",
            "--vbe-env-ms",
            "30",
            "--vbe-comp-threshold-db",
            "-6",
            "--vbe-comp-ratio",
            "4",
            "--vbe-comp-knee-db",
            "3",
            "--vbe-comp-attack-ms",
            "2",
            "--vbe-comp-release-ms",
            "80",
            "--vbe-limit-db",
            "-1",
            "--vbe-output-db",
            "1.5",
            "x.wav",
        ]);
        let cfg = cli.render_cfg().expect("the VBE flags are valid");
        let v = cfg.vbe;
        assert!(v.enable, "--vbe must enable the stage");
        assert_eq!(v.cutoff_hz, 90.0);
        assert_eq!(v.amount, 0.8);
        assert_eq!(v.original_bass, 0.0);
        assert_eq!(v.drive_db, -3.0);
        assert_eq!(v.decay_db_oct, 4.0);
        assert_eq!(v.harmonics, 7);
        assert_eq!(v.band_lo_oct, 0.75);
        assert_eq!(v.band_hi_oct, 2.0);
        assert_eq!(v.env_ms, 30.0);
        assert_eq!(v.comp_threshold_db, -6.0);
        assert_eq!(v.comp_ratio, 4.0);
        assert_eq!(v.comp_knee_db, 3.0);
        assert_eq!(v.comp_attack_ms, 2.0);
        assert_eq!(v.comp_release_ms, 80.0);
        assert_eq!(v.limit_db, -1.0);
        assert_eq!(v.output_db, 1.5);

        let absent = parse_cli(&["x.wav"]).render_cfg().unwrap();
        assert_eq!(
            absent.vbe,
            abras_core::vbe::VbeCfg::default(),
            "an absent block must keep the documented defaults"
        );
        assert!(!absent.vbe.enable);

        let bare = parse_cli(&["--vbe", "x.wav"]).render_cfg().unwrap();
        assert!(bare.vbe.enable, "--vbe alone must enable the stage");
        assert_eq!(bare.vbe.cutoff_hz, 120.0);
        assert_eq!(bare.vbe.decay_db_oct, 4.5);

        let orphan = parse_cli(&["--vbe-amount", "0.7", "x.wav"]);
        let err = orphan
            .render_cfg()
            .expect_err("VBE knobs without --vbe must be refused");
        assert!(err.contains("--vbe"), "{err}");
    }

    /// The user-facing bypass contract: with `--vbe` absent the projected
    /// config is the documented default and the pipeline builds no stage;
    /// `--vbe --vbe-amount 0 --vbe-original-bass 1` is the module's exact
    /// bypass. Driving the projected config through the real core `Vbe` must
    /// return every sample bit-for-bit, so an operator who enables the stage
    /// with the bypass knobs gets the same file as one who leaves it off.
    ///
    /// The whole-render half of the claim (off vs an explicit
    /// `enable = false` block, byte-identical files) is
    /// `pipeline::tests::vbe_stage_off_is_bit_exact_and_on_changes_the_low_band`.
    #[test]
    fn vbe_off_is_bit_exact_to_no_stage() {
        let off = parse_cli(&["x.wav"]).render_cfg().unwrap().vbe;
        assert_eq!(off, abras_core::vbe::VbeCfg::default());
        assert!(!off.enable, "--vbe must be the only way to build the stage");
        assert!(
            !off.is_active(),
            "the default config cannot change a sample"
        );

        let bypass = parse_cli(&[
            "--vbe",
            "--vbe-amount",
            "0",
            "--vbe-original-bass",
            "1",
            "x.wav",
        ])
        .render_cfg()
        .unwrap()
        .vbe;
        assert!(bypass.enable, "the stage is requested");
        assert!(
            !bypass.is_active(),
            "amount 0 with original bass in is the documented exact bypass"
        );

        let mut vbe = abras_core::vbe::Vbe::new(bypass, 48_000).expect("the bypass cfg is valid");
        let mut state = 0x1234_5678u32;
        for _ in 0..4096 {
            // xorshift32: deterministic full-range samples, no fixture file.
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let x = (state as f64 / u32::MAX as f64) * 2.0 - 1.0;
            assert_eq!(
                vbe.process(x).to_bits(),
                x.to_bits(),
                "the projected bypass must return the sample bit-exactly"
            );
        }
    }

    /// The `--retinex*` block round-trips into `RenderCfg.retinex`, an absent
    /// block keeps the documented defaults, `--retinex` alone enables the stage,
    /// and knobs without `--retinex` are refused rather than accepted as inert
    /// switches.
    ///
    /// `ABRAS_SABOTAGE_RETINEX_ORPHAN_FLAGS=1` accepts the orphan knobs, so the
    /// refusal half of this test goes red.
    #[test]
    fn retinex_flags_round_trip_and_require_the_stage_flag() {
        let cli = parse_cli(&[
            "--retinex",
            "--retinex-intensity",
            "0.8",
            "--retinex-bias",
            "-0.5",
            "--retinex-max-boost-db",
            "6",
            "--retinex-detail-range-db",
            "12",
            "--retinex-silence-gate-db",
            "-90",
            "x.wav",
        ]);
        let cfg = cli.render_cfg().expect("the Retinex flags are valid");
        let r = cfg.retinex;
        assert!(r.enable, "--retinex must enable the stage");
        assert_eq!(r.intensity, 0.8);
        assert_eq!(r.bias, -0.5);
        assert_eq!(r.max_boost_db, 6.0);
        assert_eq!(r.detail_range_db, 12.0);
        assert_eq!(r.silence_gate_db, -90.0);

        let absent = parse_cli(&["x.wav"]).render_cfg().unwrap();
        assert_eq!(
            absent.retinex,
            abras_core::retinex::RetinexCfg::default(),
            "an absent block must keep the documented defaults"
        );
        assert!(!absent.retinex.enable);

        let bare = parse_cli(&["--retinex", "x.wav"]).render_cfg().unwrap();
        assert!(bare.retinex.enable, "--retinex alone must enable the stage");
        assert_eq!(bare.retinex.intensity, 0.35);
        assert_eq!(bare.retinex.max_boost_db, 9.0);

        let orphan = parse_cli(&["--retinex-intensity", "0.7", "x.wav"]);
        let err = orphan
            .render_cfg()
            .expect_err("Retinex knobs without --retinex must be refused");
        assert!(err.contains("--retinex"), "{err}");
    }

    #[test]
    fn room_parser_accepts_every_shoebox_name_and_anechoic_aliases() {
        for preset in ShoeboxPreset::ALL {
            assert_eq!(
                parse_room_preset(preset.as_str()).unwrap(),
                RoomChoice::Shoebox(preset),
                "canonical `--room {}` must select {preset:?}",
                preset.as_str()
            );
        }
        // Every additional alias `ShoeboxPreset::parse` accepts, plus the
        // pre-library CLI alias `cinema-hall`.
        for alias in [
            "control",
            "bs1116",
            "theatre",
            "stage",
            "studio-live-room",
            "live-room",
            "lecture-theatre",
            "lecture-theater",
            "cinema-dubbing-stage",
            "dubbing-stage",
            "vienna",
            "grosser-saal",
            "symphony-hall",
            "boston-symphony-hall",
            "amsterdam",
            "grote-zaal",
            "cinema-hall",
        ] {
            assert!(
                parse_room_preset(alias).is_ok(),
                "`--room {alias}` must parse"
            );
        }
        assert_eq!(
            parse_room_preset("cinema-hall").unwrap(),
            RoomChoice::Shoebox(ShoeboxPreset::TheaterStage)
        );
        for off in ["anechoic", "none", "off", " ANECHOIC "] {
            assert_eq!(parse_room_preset(off).unwrap(), RoomChoice::Anechoic);
        }
        for bad in ["", "garbage", "concert-hall", "musikverein2"] {
            assert!(
                parse_room_preset(bad).is_err(),
                "`--room {bad}` must be rejected"
            );
        }
    }

    #[test]
    fn every_shoebox_preset_reaches_the_rendered_room_geometry() {
        for preset in ShoeboxPreset::ALL {
            let c = Cli::try_parse_from([
                "abras",
                "--mode",
                "plus",
                "--room",
                preset.as_str(),
                "x.mka",
            ])
            .unwrap();
            let cfg = c.render_cfg().unwrap();
            let want = abras_core::room::RoomGeometry::from_shoebox_preset(preset);
            let got = match preset.legacy_room_preset() {
                // The two legacy rooms stay on the direct preset path: the
                // renderer builds the same geometry from `RoomPreset`, with no
                // room spec, exactly as before the library shipped.
                Some(legacy) => {
                    assert_eq!(cfg.plus.room_preset, legacy, "{preset:?}");
                    assert!(cfg.room_json.is_none(), "{preset:?}");
                    abras_core::room::RoomGeometry::from_preset(legacy)
                }
                // The nine preset-library rooms ride the room-spec channel and
                // are rebuilt by the pipeline's geometry construction site.
                None => {
                    assert_eq!(cfg.plus.room_preset, RoomPreset::Anechoic, "{preset:?}");
                    let spec = cfg.room_json.as_ref().expect("preset room spec");
                    pipeline::resolve_room_spec(spec).expect("room spec resolves")
                }
            };
            assert_eq!(got.name, want.name, "{preset:?} name");
            assert_eq!(got.dims_m, want.dims_m, "{preset:?} dimensions");
            assert_eq!(got.listener_m, want.listener_m, "{preset:?} listener");
            assert_eq!(got.target_rt60_s, want.target_rt60_s, "{preset:?} RT60");
            assert_eq!(
                got.bass_trap_admittance, want.bass_trap_admittance,
                "{preset:?} bass-trap admittance"
            );
            for (wall, target) in got.walls.iter().zip(want.walls.iter()) {
                assert_eq!(wall.absorption, target.absorption, "{preset:?} absorption");
                assert_eq!(wall.scattering, target.scattering, "{preset:?} scattering");
            }
        }
    }

    #[test]
    fn room_json_keeps_precedence_over_a_preset_selection() {
        let c = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--room",
            "musikverein",
            "--room-json",
            "custom-room.json",
            "x.mka",
        ])
        .unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(cfg.room_json, Some(PathBuf::from("custom-room.json")));

        // Legacy preset + JSON keeps the old shape too: the preset id still
        // reaches the renderer, the file geometry wins at the construction site.
        let c = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--room",
            "control-room",
            "--room-json",
            "custom-room.json",
            "x.mka",
        ])
        .unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(cfg.plus.room_preset, RoomPreset::ControlRoom);
        assert_eq!(cfg.room_json, Some(PathBuf::from("custom-room.json")));

        // Anechoic stays anechoic with no room spec.
        let c = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(cfg.plus.room_preset, RoomPreset::Anechoic);
        assert!(cfg.room_json.is_none());
    }

    #[test]
    fn twenty_four_bit_input_is_refused_with_a_better_message() {
        assert!(parse_resample_depth("24").is_str_err());
        assert_eq!(parse_resample_depth("32").unwrap(), BitDepth::S32);
        // Output side still allows it.
        assert_eq!(parse_depth("24").unwrap(), BitDepth::S24);
    }

    #[test]
    fn order_parsing_accepts_the_usual_spellings() {
        let o = parse_order("FL,FR,FC,LFE,BL,BR,SL,SR").unwrap().0;
        assert_eq!(o.len(), 8);
        assert_eq!(abras_core::mask::mask_of_speakers(&o), 0x063f);
        assert_eq!(parse_order("fl fr fc lfe bl br sl sr").unwrap().0.len(), 8);
        assert!(parse_order("FL,FR,BOGUS").is_str_err());
        assert!(parse_order("").is_str_err());
    }

    /// The orender 9.1.6 bed names parse onto their own 22-slot positions:
    /// `C` is `FC` (identity), and `FWL`/`FWR`/`TSL`/`TSR` are slots 18-21.
    /// A full bed must land on the exact 16-channel BS.2051 mask, not the WFX
    /// `FLC/FRC/TFC/TBC` set. The exact angles are pinned by
    /// `mask::tests::orender_916_names_are_placed_at_the_yaml_coordinates`.
    #[test]
    fn order_parsing_accepts_the_orender_916_names() {
        let text = "FL,FR,C,LFE,FWL,FWR,SL,SR,BL,BR,TFL,TFR,TSL,TSR,TBL,TBR";
        let o = parse_order(text).unwrap().0;
        assert_eq!(o.len(), 16);
        assert_eq!(
            abras_core::mask::mask_of_speakers(&o),
            abras_core::dsp::MASK_9_1_6_BS2051,
            "a full orender 9.1.6 bed must land on the exact BS.2051 mask"
        );
        let slot = |i: usize| o[i].slot();
        assert_eq!(slot(2), Slot::Fc, "C -> FC");
        assert_eq!(slot(4), Slot::Fwl, "FWL owns slot 18");
        assert_eq!(slot(5), Slot::Fwr, "FWR owns slot 19");
        assert_eq!(slot(12), Slot::Tsl, "TSL owns slot 20");
        assert_eq!(slot(13), Slot::Tsr, "TSR owns slot 21");
        assert_eq!(slot(4).index(), 18);
        assert_eq!(slot(5).index(), 19);
        assert_eq!(slot(12).index(), 20);
        assert_eq!(slot(13).index(), 21);
        // Case-insensitive, and still strict about unknown names.
        assert_eq!(parse_order(&text.to_ascii_lowercase()).unwrap().0.len(), 16);
        assert!(
            parse_order("FL,FR,C,LFE,FWL,FWR,SL,SR,BL,BR,TFL,TFR,TSL,TSR,TBL,BOGUS").is_str_err()
        );
    }

    /// The full orender 9.1.6 order reaches the core as a 16-channel versioned
    /// order, not the 12-slot legacy projection.
    #[test]
    fn orender_916_order_uses_the_versioned_path() {
        let c = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--order",
            "FL,FR,C,LFE,FWL,FWR,SL,SR,BL,BR,TFL,TFR,TSL,TSR,TBL,TBR",
            "x.mka",
        ])
        .unwrap();
        let cfg = c.render_cfg().unwrap();
        assert!(
            cfg.order.is_none(),
            "a 16-position order must not be squeezed into the legacy field"
        );
        let v2 = cfg.order_v2.as_ref().expect("versioned order");
        assert_eq!(v2.channels.len(), 16);
        assert_eq!(v2.mask(), abras_core::dsp::MASK_9_1_6_BS2051);
    }

    /// A 7.1.4 order must reach the core as twelve real channels, not as the
    /// eight-channel bed with the heights folded away.
    #[test]
    fn seven_one_four_order_uses_the_versioned_path_without_folding() {
        let c = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--order",
            "FL,FR,FC,LFE,BL,BR,SL,SR,TFL,TFR,TBL,TBR",
            "x.mka",
        ])
        .unwrap();
        let cfg = c.render_cfg().unwrap();
        assert!(
            cfg.order.is_none(),
            "a height order must not be squeezed into the legacy Vec<Slot>"
        );
        let v2 = cfg.order_v2.as_ref().expect("versioned order");
        assert_eq!(v2.version, 2);
        assert_eq!(v2.channels.len(), 12);
        assert_eq!(v2.mask(), 0x2d63f);
        assert!(v2.channels.contains(&Speaker::Tfl));
        assert!(v2.channels.contains(&Speaker::Tbr));
    }

    /// The parser addresses the full WFX set, not just the 7.1.4 subset.
    #[test]
    fn an_eighteen_position_order_round_trips_through_the_cli() {
        let c = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--order",
            "FL,FR,FC,LFE,BL,BR,FLC,FRC,BC,SL,SR,TC,TFL,TFC,TFR,TBL,TBC,TBR",
            "x.mka",
        ])
        .unwrap();
        let cfg = c.render_cfg().unwrap();
        assert!(cfg.order.is_none());
        let v2 = cfg.order_v2.as_ref().expect("versioned order");
        assert_eq!(v2.channels, Speaker::ALL_18.to_vec());
        assert_eq!(v2.mask(), 0x3ffff);
    }

    /// Through clap, not just the parser: the field type is what used to panic.
    #[test]
    fn order_flag_reaches_the_render_config() {
        let c = Cli::try_parse_from(["abras", "--order", "FL,FR,FC,LFE,SL,SR", "x.mka"]).unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(
            cfg.order,
            Some(vec![
                Slot::Fl,
                Slot::Fr,
                Slot::Fc,
                Slot::Lfe,
                Slot::Sl,
                Slot::Sr
            ])
        );
    }

    #[test]
    fn setpoint_sets_both_the_trim_and_the_ceiling() {
        let c = Cli::try_parse_from(["abras", "--setpoint", "-6", "x.mka"]).unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(cfg.output_gain_db, -6.0);
        assert_eq!(cfg.limiter.ceiling_db, -6.0);
        assert!(cfg.limiter.enable);

        let c = Cli::try_parse_from(["abras", "--gain", "-2", "x.mka"]).unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(
            (cfg.output_gain_db, cfg.limiter.ceiling_db),
            (-2.0, DEFAULT_CEILING_DB)
        );
        let e = Cli::try_parse_from(["abras", "--gain", "3", "x.mka"])
            .unwrap_err()
            .to_string();
        assert!(e.contains("gain in dB"), "{e}");
    }

    #[test]
    fn banner_lists_input_stages_before_the_renderer() {
        let c = Cli::try_parse_from(["abras", "-r", "44100", "x.mka"]).unwrap();
        let s = c.render_cfg().unwrap().loss_summary();
        assert!(
            s.find("soxr").unwrap() < s.find("Plus studio").unwrap(),
            "{s}"
        );
    }

    #[test]
    fn ir_flags_map_to_the_mpv_shape() {
        let c = Cli::try_parse_from(["abras", "--ir", "/tmp/ir.wav", "x.mka"]).unwrap();
        let cfg = c.render_cfg().unwrap();
        assert!(cfg.ir.enable);
        assert_eq!(cfg.ir.file.clone().unwrap(), PathBuf::from("/tmp/ir.wav"));
        // The partition pair comes from core's default, not a CLI literal.
        assert_eq!(cfg.ir.minp, 512);
        assert_eq!(cfg.ir.maxp, 4096);
        // Unset knobs stay unset so the filter string omits them, like mpv's.
        assert_eq!(cfg.ir.irnorm, Some(-1.0));
        assert_eq!(cfg.ir.gtype, None);
        // The full graph, exactly: f64 arithmetic, the 512/4096 partition pair,
        // and no unset knob materialized. An exact pin (not `contains`) makes a
        // CLI/core default divergence fail here instead of surviving as a
        // substring match.
        let f = abras_core::stages::afir_filter(&cfg.ir);
        assert_eq!(
            f,
            "afir=irfmt=mono:irnorm=-1:wet=1:minp=512:maxp=4096:precision=double"
        );
    }

    #[test]
    fn rate_flag_enables_soxr_and_reaches_the_filter() {
        let c = Cli::try_parse_from(["abras", "-r", "44100", "--dither", "low_shibata", "x.mka"])
            .unwrap();
        let cfg = c.render_cfg().unwrap();
        assert!(cfg.resample.enable);
        assert_eq!(cfg.resample.rate, 44100);
        assert_eq!(cfg.out.dither, Dither::LowShibata);
        assert_eq!(
            cfg.out.resample, None,
            "resampling happens before the downmix only"
        );
    }

    /// The help text promises "Defaults to 8". This is the test that makes it true.
    ///
    /// Both frontends used `unwrap_or_default()` for the limiter's ratio, and `Ratio::default`
    /// is the meter's x4, so every shipped render ran the side chain a whole step shallower
    /// than the manual, the code comment and `Cfg::default` each claimed. `guard_db` went
    /// from 0.04 dB to 0.62 dB, which is most of the 0.6 dB a -3 dBTP ceiling undershot by.
    #[test]
    fn the_limiter_ratio_default_is_the_limiters_not_the_meters() {
        assert_eq!(Ratio::default(), Ratio::X4, "the meter's default moved");
        assert_eq!(DEFAULT_RATIO, Ratio::X8);
        let c = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        assert_eq!(
            c.render_cfg().unwrap().limiter.ratio,
            DEFAULT_RATIO,
            "the CLI fell back to the meter's ratio, so its own help text is lying"
        );
        let c = Cli::try_parse_from(["abras", "--limit-ratio", "16", "x.mka"]).unwrap();
        assert_eq!(c.render_cfg().unwrap().limiter.ratio, Ratio::X16);
    }

    #[test]
    fn loss_summary_says_what_runs() {
        let c = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        let s = c.render_cfg().unwrap().loss_summary();
        assert!(s.contains("decode"), "{s}");
        assert!(!s.contains("soxr"), "{s}");
        assert!(s.contains("FLAC"), "{s}");
        let c = Cli::try_parse_from(["abras", "-r", "48000", "-f", "wav", "--depth", "16", "x"])
            .unwrap();
        let s = c.render_cfg().unwrap().loss_summary();
        assert!(s.contains("soxr"), "{s}");
        assert!(s.contains("WAV"), "{s}");
    }

    #[test]
    fn bad_combos_are_rejected_before_any_render() {
        // Float FLAC is not a thing.
        let c = Cli::try_parse_from(["abras", "-f", "flac", "--depth", "f32", "x"]).unwrap();
        let cfg = c.render_cfg().unwrap();
        assert!(cfg.out.validate(&Caps::default()).is_err());
        // 16-bit FLAC is fine.
        let c = Cli::try_parse_from(["abras", "-f", "flac", "--depth", "16", "x"]).unwrap();
        assert!(
            c.render_cfg()
                .unwrap()
                .out
                .validate(&Caps::default())
                .is_ok()
        );
    }

    /// The bound is ffmpeg's FLAC encoder's own: on n9.0.2 levels 0..=12 encode
    /// (12 packs smallest) and 13 fails at encoder init with "invalid compression
    /// level". The reference `flac` CLI's -0..-8 presets are a different scale and
    /// are not what ABRAS drives, so 9 is legal here even though flac reserves it.
    #[test]
    fn level_is_bounded_like_ffmpeg_flac() {
        assert!(Cli::try_parse_from(["abras", "--level", "9", "x"]).is_ok());
        assert!(Cli::try_parse_from(["abras", "--level", "12", "x"]).is_ok());
        assert!(Cli::try_parse_from(["abras", "--level", "13", "x"]).is_err());
        assert!(Cli::try_parse_from(["abras", "--level", "0", "x"]).is_ok());
        assert!(Cli::try_parse_from(["abras", "--level", "-1", "x"]).is_err());
    }

    #[test]
    fn numeric_arguments_reject_nonsense_with_a_readable_message() {
        assert_eq!(parse_level("8").unwrap(), 8);
        assert_eq!(parse_rate("48_000").unwrap(), 48000);
        assert!(parse_rate("4800").is_err(), "below the floor");
        assert!(parse_rate("9999999").is_err(), "above the ceiling");
        assert!(parse_block("63").is_err());
        assert!(parse_queue("0").is_err());
        assert!(parse_part("128").is_err());
        assert!(parse_precision_bits("14").is_err());
        assert_eq!(parse_precision_bits("15").unwrap(), 15.0);
        assert_eq!(parse_ir_norm("-1").unwrap(), -1.0);
        assert_eq!(parse_ir_norm("2").unwrap(), 2.0);
        assert!(parse_ir_norm("3").is_err());
        // The message must name the bound, not just "invalid value".
        let e = parse_rate("4800").unwrap_err();
        assert!(e.contains("8000..=384000"), "{e}");
    }

    /// `afir`'s `length` is a fraction, and a value outside 0..=1 kills the filter graph
    /// per file rather than being clamped.
    #[test]
    fn ir_length_is_a_fraction_and_is_checked_as_one() {
        let c = Cli::try_parse_from(["abras", "a.mka", "--ir-length", "0.25"]).unwrap();
        assert_eq!(c.ir_length, Some(0.25));
        for bad in ["1.5", "2", "200", "-0.1"] {
            let e = Cli::try_parse_from(["abras", "a.mka", "--ir-length", bad]).unwrap_err();
            let msg = e.to_string();
            assert!(
                msg.contains("fraction"),
                "'{bad}' must be refused by name and explained as a fraction: {msg}"
            );
        }
    }

    /// The documented meaning of `--ir-length 0` is the whole IR, and the whole IR is what
    /// `afir` does when the option is absent. Passing `length=0` would instead convolve a
    /// fraction of zero of the response.
    #[test]
    fn a_zero_ir_length_means_the_whole_ir() {
        let c = Cli::try_parse_from(["abras", "a.mka", "--ir-length", "0"]).unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(
            cfg.ir.length, None,
            "0 asks for the whole IR, which is afir's default"
        );
        let half = Cli::try_parse_from(["abras", "a.mka", "--ir-length", "0.5"])
            .unwrap()
            .render_cfg()
            .unwrap();
        assert_eq!(half.ir.length, Some(0.5));
    }

    #[test]
    fn many_inputs_are_accepted() {
        let c = Cli::try_parse_from(["abras", "a.mka", "b.mka", "/music/jazz"]).unwrap();
        assert_eq!(c.input.len(), 3);
    }

    /// A monitor run walks a folder, and the device rate is only known once.
    ///
    /// Sabotage check: replace `base.clone()` with a config shared and mutated across the
    /// loop and the second assertion fails — the 48 kHz file gets resampled by a decision
    /// that belonged to the 44.1 kHz one before it, with no message about it.
    #[test]
    fn a_monitored_file_does_not_inherit_the_previous_files_resample() {
        let base = RenderCfg::with_defaults();
        assert!(!base.resample.enable, "default path does not resample");
        let off_rate = monitor_cfg_for(&base, 44_100, 48_000, None);
        assert!(off_rate.resample.enable, "44.1 kHz on a 48 kHz device");
        assert_eq!(
            off_rate.resample.rate, 48_000,
            "to the device, not anywhere"
        );
        let matched = monitor_cfg_for(&base, 48_000, 48_000, None);
        assert!(
            !matched.resample.enable,
            "a file already at the device rate must not be resampled because some other \
             file needed it"
        );
        assert_eq!(
            base,
            RenderCfg::with_defaults(),
            "the caller's config is untouched"
        );
    }

    #[test]
    fn an_explicit_rate_outranks_the_device_in_a_monitor_run() {
        let base = RenderCfg::with_defaults();
        let cfg = monitor_cfg_for(&base, 44_100, 48_000, Some(96_000));
        assert_eq!(
            cfg, base,
            "--rate was given, so the device rate is not layered on top of it"
        );
    }

    #[test]
    fn renderer_mode_defaults_to_plus_and_parses_overrides() {
        let def = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        let cfg = def.render_cfg().unwrap();
        assert_eq!(cfg.renderer, RendererMode::Plus);

        let plus_studio = Cli::try_parse_from(["abras", "--mode", "plus", "x.mka"]).unwrap();
        let cfg = plus_studio.render_cfg().unwrap();
        assert_eq!(cfg.renderer, RendererMode::Plus);
        assert_eq!(cfg.plus.profile, PlusProfile::Studio);
        assert!(cfg.plus.lfe_lpf);

        let plus_custom = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--plus-profile",
            "cinema",
            "--plus-width",
            "1.30",
            "--plus-externalize",
            "0.25",
            "--plus-bass-trim",
            "-2.5",
            "--plus-decomb",
            "0.85",
            "--plus-lfe-gain",
            "-3.5",
            "--plus-lfe-lf-trim",
            "--no-lfe-lpf",
            "x.mka",
        ])
        .unwrap();
        let cfg = plus_custom.render_cfg().unwrap();
        assert_eq!(cfg.renderer, RendererMode::Plus);
        assert_eq!(cfg.plus.profile, PlusProfile::Custom);
        assert!((cfg.plus.width - 1.30).abs() < 1e-9);
        assert!((cfg.plus.externalize - 0.25).abs() < 1e-9);
        assert!((cfg.plus.bass_trim_db - (-2.5)).abs() < 1e-9);
        assert!((cfg.plus.phantom_decomb - 0.85).abs() < 1e-9);
        assert!((cfg.plus.lfe_gain_db - (-3.5)).abs() < 1e-9);
        assert!(cfg.plus.lfe_lf_trim);
        assert!(!cfg.plus.lfe_lpf);
    }

    #[test]
    fn renderer_mode_refuses_every_other_spelling() {
        // The compatibility flag stays parseable but accepts one value, and the
        // value parser's refusal names it.
        let err = Cli::try_parse_from(["abras", "--mode", "reference", "x.mka"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("reference"), "{err}");
        assert!(err.contains("plus"), "{err}");
        for alias in ["ref", "classic", "g6", "g6+", "g6plus"] {
            assert!(
                Cli::try_parse_from(["abras", "--mode", alias, "x.mka"]).is_err(),
                "`--mode {alias}` must be refused"
            );
        }
        for accepted in ["plus", "PLUS"] {
            let c = Cli::try_parse_from(["abras", "--mode", accepted, "x.mka"]).unwrap();
            assert_eq!(c.mode, RendererMode::Plus, "{accepted}");
        }
        // Kept for script compatibility, but hidden from `--help`.
        let help = cli_command().render_help().to_string();
        assert!(
            !help.contains("--mode"),
            "--mode must stay hidden from help: {help}"
        );
    }

    #[test]
    fn no_limit_rejects_ceiling_and_ir_mix_is_validated() {
        let c = Cli::try_parse_from(["abras", "--no-limit", "--ceiling", "-1", "x.mka"]).unwrap();
        let err = c.render_cfg().unwrap_err();
        assert!(err.contains("--ceiling"), "{err}");

        assert!(Cli::try_parse_from(["abras", "--ir-wet", "-1", "x.mka"]).is_err());
        assert!(Cli::try_parse_from(["abras", "--ir-wet", "NaN", "x.mka"]).is_err());
        assert!(Cli::try_parse_from(["abras", "--ir-dry", "11", "x.mka"]).is_err());
        let ok =
            Cli::try_parse_from(["abras", "--ir-wet", "1.0", "--ir-dry", "0.25", "x.mka"]).unwrap();
        assert_eq!(ok.ir_wet, Some(1.0));
        assert_eq!(ok.ir_dry, Some(0.25));
    }

    /// A limiter-shaping knob under `--no-limit` would be accepted and then
    /// ignored: the limiter is off, so nothing reads the value. Each knob must
    /// be refused by name, while the same knob without `--no-limit` still parses
    /// and lands in the config. `ABRAS_SABOTAGE_NO_LIMIT_DEAD_KNOBS=1` accepts
    /// the pair again, which this test must catch.
    #[test]
    fn no_limit_refuses_limiter_shaping_knobs() {
        let cases: &[(&str, &[&str])] = &[
            ("--lookahead", &["--lookahead", "1.5"]),
            ("--attack", &["--attack", "50"]),
            ("--release", &["--release", "300"]),
            ("--link-transient", &["--link-transient", "40"]),
            ("--link-release", &["--link-release", "40"]),
            ("--limit-ratio", &["--limit-ratio", "16"]),
            ("--limit-style", &["--limit-style", "punchy"]),
            ("--limit-clip-db", &["--limit-clip-db", "3"]),
        ];
        for (flag, args) in cases {
            let mut argv: Vec<&str> = vec!["abras", "--no-limit"];
            argv.extend_from_slice(args);
            argv.push("x.mka");
            let cli = Cli::try_parse_from(argv).unwrap();
            let err = cli
                .render_cfg()
                .expect_err(&format!("--no-limit {flag} must be refused"));
            assert!(err.contains(flag), "{flag} must be named in: {err}");
        }
        // Positive controls: the limiter-shaping flags are honoured without
        // `--no-limit`, and `--no-limit` alone still turns the limiter off.
        let off = Cli::try_parse_from(["abras", "--no-limit", "x.mka"])
            .unwrap()
            .render_cfg()
            .unwrap();
        assert!(!off.limiter.enable);
        let shaped = Cli::try_parse_from(["abras", "--attack", "50", "x.mka"])
            .unwrap()
            .render_cfg()
            .unwrap();
        assert!(shaped.limiter.enable);
        assert_eq!(shaped.limiter.attack_ms, 50.0);
    }

    /// Both two-file exports promise that a refused publish leaves neither half
    /// behind. The second rename is made to fail by pointing it at a directory;
    /// the first file, already renamed into place, must be taken back.
    /// `ABRAS_SABOTAGE_KEEP_HALF_PUBLISH=1` skips the take-back, which this test
    /// must catch.
    #[test]
    fn a_failed_pair_publish_leaves_neither_half() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras_pair_publish_{}_{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let data_tmp = dir.join(".data.tmp");
        let data = dir.join("data.bin");
        let meta_tmp = dir.join(".meta.tmp");
        let meta = dir.join("meta.json");
        std::fs::write(&data_tmp, b"payload").unwrap();
        std::fs::write(&meta_tmp, b"{}").unwrap();
        // A destination that cannot be renamed onto: rename(2) refuses a file
        // over an existing directory with EISDIR.
        std::fs::create_dir(&meta).unwrap();

        let result = publish_staged_pair(
            StagedPublish {
                what: "data",
                staged: &data_tmp,
                dest: &data,
            },
            StagedPublish {
                what: "sidecar",
                staged: &meta_tmp,
                dest: &meta,
            },
        );
        let err = result.expect_err("the refused second rename must be an error");
        assert!(err.contains("sidecar"), "{err}");
        let data_exists = data.exists();
        let meta_tmp_exists = meta_tmp.exists();
        let data_tmp_exists = data_tmp.exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            !data_exists,
            "a failed pair publish left the data half in place"
        );
        assert!(!meta_tmp_exists, "the refused staging file must be removed");
        assert!(!data_tmp_exists, "the first staging file must be gone");
    }

    #[test]
    fn loss_summary_reports_plus_dc_gain_limiter_dither_and_join_cmd_escapes() {
        let c = Cli::try_parse_from([
            "abras",
            "--mode",
            "plus",
            "--dc-block",
            "--setpoint",
            "-2",
            "--dither",
            "triangular",
            "x.mka",
        ])
        .unwrap();
        let s = c.render_cfg().unwrap().loss_summary();
        for want in [
            "Plus studio",
            "DC block",
            "gain -2.00 dB",
            "limiter -2.00 dBTP",
            "triangular",
        ] {
            assert!(s.contains(want), "loss_summary missing '{want}': {s}");
        }

        let cmd = join_cmd(&[
            "ffmpeg".into(),
            "my \"quoted\" \\path.wav".into(),
            "plain.flac".into(),
        ]);
        assert_eq!(cmd, "ffmpeg \"my \\\"quoted\\\" \\\\path.wav\" plain.flac");
    }

    #[test]
    fn mastering_and_spatial_suite_flags_default_off_and_parse_overrides() {
        let def = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        let cfg = def.render_cfg().unwrap();
        assert!(!cfg.upmix.enable);
        assert!(!cfg.enhance.is_enabled());
        assert!(!cfg.unmask.enable);
        assert_eq!(cfg.limiter.style, LimiterStyle::Transparent);
        assert_eq!(cfg.limiter.clip_drive_db, 0.0);

        let full = Cli::try_parse_from([
            "abras",
            "--upmix",
            "--upmix-center",
            "0.9",
            "--upmix-surround",
            "1.1",
            "--upmix-rear",
            "0.8",
            "--upmix-lfe-hz",
            "100",
            "--upmix-decorr",
            "0.85",
            "--vbass",
            "--vbass-cutoff",
            "90",
            "--vbass-amount",
            "0.6",
            "--vbass-gain",
            "3.0",
            "--vbass-decay",
            "0.55",
            "--vbass-punch",
            "0.75",
            "--detail",
            "--detail-intensity",
            "0.5",
            "--detail-bias",
            "0.6",
            "--detail-transients",
            "1.1",
            "--detail-tilt",
            "2.5",
            "--unmask",
            "--unmask-recover",
            "0.45",
            "--unmask-tame",
            "0.40",
            "--unmask-max-db",
            "6.0",
            "--unmask-bias",
            "-0.2",
            "--unmask-brighten",
            "0.3",
            "--limit-style",
            "punchy",
            "--limit-clip-db",
            "2.5",
            "x.mka",
        ])
        .unwrap();
        let c = full.render_cfg().unwrap();
        c.upmix.validate().unwrap();
        c.enhance.validate().unwrap();
        c.unmask.validate().unwrap();
        c.limiter.validate().unwrap();
        assert!(c.upmix.enable);
        assert!((c.upmix.center_extract - 0.9).abs() < 1e-9);
        assert!(c.enhance.vbass.enable && (c.enhance.vbass.gain_db - 3.0).abs() < 1e-9);
        assert!(c.enhance.detail.enable && (c.enhance.detail.intensity - 0.5).abs() < 1e-9);
        assert!(c.unmask.enable && (c.unmask.max_gain_db - 6.0).abs() < 1e-9);
        assert_eq!(c.limiter.style, LimiterStyle::Punchy);
        assert!((c.limiter.clip_drive_db - 2.5).abs() < 1e-9);
    }

    #[test]
    fn upmix_3d_mode_flags_parse_and_validate() {
        let def = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        let c = def.render_cfg().unwrap();
        assert_eq!(c.upmix.mode, UpmixMode::Legacy);
        assert_eq!(c.upmix.layout, UpmixLayout::Surround714);
        assert!((c.upmix.top_hpf_hz - 200.0).abs() < 1e-9);
        assert_eq!(c.upmix.top_lpf_hz, None);
        assert!(c.upmix.tilt_db_per_oct.abs() < 1e-9);
        assert!(c.upmix.wide_pan.abs() < 1e-9);
        assert!(c.upmix.stn_assist);

        let full = Cli::try_parse_from([
            "abras",
            "--upmix",
            "--upmix-mode",
            "exact-itu",
            "--upmix-layout",
            "7.1.4",
            "--upmix-top-hpf",
            "200",
            "--upmix-top-lpf",
            "8000",
            "--upmix-tilt",
            "3",
            "--upmix-wide-pan",
            "0.4",
            "--upmix-no-stn-assist",
            "x.mka",
        ])
        .unwrap();
        let c = full.render_cfg().unwrap();
        c.upmix.validate().unwrap();
        assert_eq!(c.upmix.mode, UpmixMode::ExactItu);
        assert_eq!(c.upmix.layout, UpmixLayout::Surround714);
        assert_eq!(c.upmix.top_lpf_hz, Some(8_000.0));
        assert!((c.upmix.tilt_db_per_oct - 3.0).abs() < 1e-9);
        assert!((c.upmix.wide_pan - 0.4).abs() < 1e-9);
        assert!(!c.upmix.stn_assist);

        // Out-of-range values fail at parse time.
        assert!(Cli::try_parse_from(["abras", "--upmix-top-hpf", "260", "x.mka"]).is_err());
        assert!(Cli::try_parse_from(["abras", "--upmix-tilt", "-9", "x.mka"]).is_err());
        assert!(Cli::try_parse_from(["abras", "--upmix-mode", "apes", "x.mka"]).is_err());
        assert!(Cli::try_parse_from(["abras", "--upmix-layout", "5.1", "x.mka"]).is_err());

        // 9.1.6 parses and validates in the 3D modes now that the 16-bed
        // router is in core (BEDS_916); the layout reaches the pipeline.
        let l916 = Cli::try_parse_from([
            "abras",
            "--upmix",
            "--upmix-mode",
            "exact-itu",
            "--upmix-layout",
            "9.1.6",
            "x.mka",
        ])
        .unwrap();
        let cfg916 = l916.render_cfg().unwrap();
        assert_eq!(cfg916.upmix.layout, UpmixLayout::Surround916);
        cfg916.upmix.validate().unwrap();

        // hoa7 parses and validates; the pipeline refuses it with the legacy
        // engine or with a room, and renders it anechoic otherwise.
        let hoa = Cli::try_parse_from([
            "abras",
            "--upmix",
            "--upmix-mode",
            "exact-itu",
            "--upmix-layout",
            "hoa7",
            "x.mka",
        ])
        .unwrap();
        let hoa_cfg = hoa.render_cfg().unwrap();
        assert_eq!(hoa_cfg.upmix.layout, UpmixLayout::Hoa7);
        hoa_cfg.upmix.validate().unwrap();

        // The layout is irrelevant to the legacy engine and must not gate it.
        let legacy916 =
            Cli::try_parse_from(["abras", "--upmix", "--upmix-layout", "9.1.6", "x.mka"]).unwrap();
        legacy916.render_cfg().unwrap().upmix.validate().unwrap();
    }

    #[test]
    fn bridge_probe_needs_no_input_and_keeps_the_render_config() {
        let probe = Cli::try_parse_from(["abras", "--bridge-probe"]).unwrap();
        assert!(probe.bridge_probe);
        assert!(
            probe.input.is_empty(),
            "--bridge-probe is a report mode; it takes no positional input"
        );
        assert_eq!(
            probe.bridge_path,
            Path::new(abras_bridge::DEFAULT_BRIDGE_DIR)
        );
        assert!(!probe.bridge_decode);

        let absent =
            Cli::try_parse_from(["abras", "--bridge-probe", "--bridge-path", "/nonexistent"])
                .unwrap();
        assert_eq!(absent.bridge_path, Path::new("/nonexistent"));

        // The bridge flags are not render options: the config built beside
        // them is identical to the one built without them, so the ffmpeg path
        // cannot drift when an object-audio bridge happens to be installed.
        let plain = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        let bridged = Cli::try_parse_from([
            "abras",
            "--bridge-path",
            "/nonexistent",
            "--bridge-decode",
            "x.mka",
        ])
        .unwrap();
        assert_eq!(plain.render_cfg().unwrap(), bridged.render_cfg().unwrap());

        // `--bridge-render` is equally outside the render options, and its
        // layout flag is validated rather than passed through.
        let rendered = Cli::try_parse_from([
            "abras",
            "--bridge-render",
            "--bridge-layout",
            "9.1.6",
            "x.mka",
        ])
        .unwrap();
        assert!(rendered.bridge_render);
        assert_eq!(rendered.bridge_layout, "9.1.6");
        assert_eq!(plain.render_cfg().unwrap(), rendered.render_cfg().unwrap());
    }

    #[test]
    fn bridge_layout_flag_names_the_virtual_arrays() {
        let default = Cli::try_parse_from([
            "abras",
            "--bridge-render",
            "--bridge-path",
            "/nonexistent",
            "x.eac3",
        ])
        .unwrap();
        assert_eq!(default.bridge_layout, "7.1.4");
        assert!(!default.bridge_decode);
        assert_eq!(bridge_layout("7.1.4").name, "7.1.4");
        assert_eq!(bridge_layout("7.1.4").speakers.len(), 12);
        assert_eq!(bridge_layout("9.1.6").name, "9.1.6");
        assert_eq!(bridge_layout("9.1.6").speakers.len(), 16);
        assert!(
            Cli::try_parse_from([
                "abras",
                "--bridge-render",
                "--bridge-layout",
                "5.1",
                "x.eac3",
            ])
            .is_err(),
            "an unknown layout must be refused, not silently rendered"
        );
    }

    #[test]
    fn bridge_layout_is_a_bridge_render_flag() {
        // `--bridge-mode` carries `requires = "bridge-render"` because alone it
        // selects nothing; `--bridge-layout` is the same kind of flag, and a
        // default value must not make it silently inert. Passing it without the
        // verb it belongs to has to be refused, naming the verb.
        let err = Cli::try_parse_from(["abras", "--bridge-layout", "9.1.6", "x.mka"]).unwrap_err();
        assert!(
            err.to_string().contains("--bridge-render"),
            "the refusal must name --bridge-render: {err}"
        );
        // With its verb, both values still parse.
        let ok = Cli::try_parse_from([
            "abras",
            "--bridge-render",
            "--bridge-layout",
            "9.1.6",
            "x.mka",
        ])
        .unwrap();
        assert_eq!(ok.bridge_layout, "9.1.6");
    }

    #[test]
    fn bridge_mode_selects_the_object_path_and_needs_bridge_render() {
        let plain = Cli::try_parse_from(["abras", "x.mka"]).unwrap();
        assert_eq!(
            plain.bridge_mode, None,
            "bed mode stays the default: no silent switch to the object path"
        );
        assert_eq!(
            plain.bridge_mode.unwrap_or(BridgeMode::Bed),
            BridgeMode::Bed
        );

        let hoa =
            Cli::try_parse_from(["abras", "--bridge-render", "--bridge-mode", "hoa7", "x.mka"])
                .unwrap();
        assert_eq!(hoa.bridge_mode, Some(BridgeMode::Hoa7));
        assert!(hoa.bridge_render);
        // The mode is an object-path selector, not a render option: the config
        // beside it is identical to a run without any bridge flag.
        assert_eq!(plain.render_cfg().unwrap(), hoa.render_cfg().unwrap());

        let bed =
            Cli::try_parse_from(["abras", "--bridge-render", "--bridge-mode", "bed", "x.mka"])
                .unwrap();
        assert_eq!(bed.bridge_mode, Some(BridgeMode::Bed));

        // The pre-HRTF bus is its own mode: the GUI's child contract.
        let bus = Cli::try_parse_from([
            "abras",
            "--bridge-render",
            "--bridge-mode",
            "hoa7-bus",
            "x.mka",
        ])
        .unwrap();
        assert_eq!(bus.bridge_mode, Some(BridgeMode::Hoa7Bus));
        assert!(bus.bridge_render);

        // Alone the flag would do nothing; clap refuses it.
        let err = Cli::try_parse_from(["abras", "--bridge-mode", "hoa7", "x.mka"]).unwrap_err();
        assert!(
            err.to_string().contains("--bridge-render"),
            "the refusal must name --bridge-render: {err}"
        );
        // An unknown mode is refused, never quietly defaulted to the bed.
        assert!(
            Cli::try_parse_from([
                "abras",
                "--bridge-render",
                "--bridge-mode",
                "binaural",
                "x.mka"
            ])
            .is_err()
        );
    }

    #[test]
    fn bridge_decode_refuses_the_ambisonic_render_input_mode() {
        // `--input-ambisonic` selects the render path's own decoder; the bridge
        // verbs decode the object stream themselves, so the pair would silently
        // drop one request. Both verbs share the refusal, and the decode path
        // checks it before probing for a plugin.
        // SABOTAGE: ABRAS_SABOTAGE_BRIDGE_INPUT_MODE=1 goes red.
        let decode = parse_cli(&["--bridge-decode", "--input-ambisonic", "x.mka"]);
        let err = decode.validate_bridge_input().unwrap_err();
        assert!(err.contains("--input-ambisonic"), "{err}");

        let render = parse_cli(&["--bridge-render", "--input-ambisonic", "x.mka"]);
        let err = render.render_cfg().unwrap_err();
        assert!(err.contains("--input-ambisonic"), "{err}");

        // Without a bridge verb the render input mode stays legal.
        let plain = parse_cli(&["--input-ambisonic", "x.mka"]);
        assert!(plain.validate_bridge_input().is_ok());
        assert!(plain.render_cfg().is_ok());
    }

    #[test]
    fn bridge_hoa7_refuses_rooms_non_wav_and_two_head_models() {
        let cli = Cli::try_parse_from(["abras", "x.wav"]).unwrap();
        let mut cfg = cli.render_cfg().unwrap();
        cfg.out.format = OutFormat::Wav;
        check_bridge_hoa7(&cfg).expect("anechoic WAV with the built-in head is the happy path");

        let mut roomed = cfg.clone();
        roomed.plus.room_preset = RoomPreset::ControlRoom;
        let err = check_bridge_hoa7(&roomed).unwrap_err();
        assert!(
            err.contains("--bridge-mode bed"),
            "a room run must point at the size/room-aware bed path: {err}"
        );

        let mut roomed_json = cfg.clone();
        roomed_json.room_json = Some(PathBuf::from("room.json"));
        assert!(check_bridge_hoa7(&roomed_json).is_err());

        let mut flac = cfg.clone();
        flac.out.format = OutFormat::Flac { level: 8 };
        let err = check_bridge_hoa7(&flac).unwrap_err();
        assert!(
            err.contains("-f wav"),
            "the non-WAV refusal must name the flag to pass: {err}"
        );

        let mut two_heads = cfg.clone();
        two_heads.plus.sofa = Some(PathBuf::from("head.sofa"));
        two_heads.head_mesh = Some(PathBuf::from("head.obj"));
        let err = check_bridge_hoa7(&two_heads).unwrap_err();
        assert!(
            err.contains("--sofa") && err.contains("--head-mesh"),
            "the refusal must name both head models: {err}"
        );

        // Either head model alone is allowed: one measured or one BEM head.
        let mut sofa_only = cfg.clone();
        sofa_only.plus.sofa = Some(PathBuf::from("head.sofa"));
        check_bridge_hoa7(&sofa_only).unwrap();
        let mut mesh_only = cfg.clone();
        mesh_only.head_mesh = Some(PathBuf::from("head.obj"));
        check_bridge_hoa7(&mesh_only).unwrap();
    }

    /// Every head-model flag is refused by name: the bus is pre-HRTF, so
    /// accepting one would mean it was silently ignored. The GUI contract also
    /// requires `-f wav`.
    #[test]
    fn bridge_hoa7_bus_refuses_rooms_non_wav_and_head_models() {
        let cli = Cli::try_parse_from(["abras", "x.wav"]).unwrap();
        let mut cfg = cli.render_cfg().unwrap();
        cfg.out.format = OutFormat::Wav;
        check_bridge_hoa7_bus(&cfg).expect("anechoic WAV with no head model is the happy path");

        let mut roomed = cfg.clone();
        roomed.plus.room_preset = RoomPreset::ControlRoom;
        let err = check_bridge_hoa7_bus(&roomed).unwrap_err();
        assert!(
            err.contains("--bridge-mode bed"),
            "a room run must point at the room-aware bed path: {err}"
        );
        let mut roomed_json = cfg.clone();
        roomed_json.room_json = Some(PathBuf::from("room.json"));
        assert!(check_bridge_hoa7_bus(&roomed_json).is_err());

        let mut flac = cfg.clone();
        flac.out.format = OutFormat::Flac { level: 8 };
        let err = check_bridge_hoa7_bus(&flac).unwrap_err();
        assert!(
            err.contains("-f wav") && err.contains("32-bit float"),
            "the non-WAV refusal must name the flag and the sample format: {err}"
        );

        let mut sofa = cfg.clone();
        sofa.plus.sofa = Some(PathBuf::from("head.sofa"));
        let err = check_bridge_hoa7_bus(&sofa).unwrap_err();
        assert!(
            err.contains("head.sofa") && err.contains("pre-HRTF"),
            "a SOFA head must be refused, not ignored: {err}"
        );

        let mut mesh = cfg.clone();
        mesh.head_mesh = Some(PathBuf::from("head.obj"));
        let err = check_bridge_hoa7_bus(&mesh).unwrap_err();
        assert!(
            err.contains("head.obj") && err.contains("pre-HRTF"),
            "a BEM head must be refused, not ignored: {err}"
        );

        let mut knobs = cfg.clone();
        knobs.plus.masked_magls = true;
        let err = check_bridge_hoa7_bus(&knobs).unwrap_err();
        assert!(
            err.contains("--masked-magls"),
            "head-model knobs must be named: {err}"
        );
    }

    #[test]
    fn bridge_bed_mask_is_the_layout_slot_set() {
        assert_eq!(
            layout_mask(&abras_pan::LAYOUT_714),
            abras_core::dsp::MASK_7_1_4,
            "the bed header mask must be exactly core's 7.1.4 mask"
        );
        assert_eq!(
            layout_mask(&abras_pan::LAYOUT_916),
            abras_core::dsp::MASK_9_1_6_BS2051,
            "the exact bed's internal mask must be the BS.2051 set"
        );
        assert_eq!(
            layout_mask(&abras_pan::LAYOUT_916_WFX),
            abras_core::dsp::MASK_9_1_6,
            "the WFX bed's mask must be core's WFX 9.1.6 set"
        );
        assert_eq!(layout_tag(&abras_pan::LAYOUT_714), "714");
        assert_eq!(layout_tag(&abras_pan::LAYOUT_916), "916bs2051");
        assert_eq!(layout_tag(&abras_pan::LAYOUT_916_WFX), "916");
    }

    /// F1 layout-slot conformance: the exact BS.2051 9.1.6 stream order against
    /// the ffmpeg/WFX slot table, and the bed header-mask decision that order
    /// forces.
    ///
    /// A `WAVEFORMATEXTENSIBLE` `dwChannelMask` names a set **and an order**:
    /// readers, ffmpeg included, emit the planes in ascending mask-bit order.
    /// The exact bed's samples are in the orender yaml order, which is not
    /// ascending, so no truthful `dwChannelMask` exists and the header must
    /// carry 0 (the order rides on `OrderV2` and the sidecar's
    /// `speaker_slots`). Writing `0x3ed63f` instead would tell every reader
    /// that plane 4 is `BL`, plane 6 is `SL`, plane 8 is `TFL`, …
    ///
    /// Sabotage `ABRAS_SABOTAGE_BED_HEADER_MASK=1` restores the pre-fix
    /// unconditional bit-OR, so this test goes red.
    #[test]
    fn bed_header_mask_is_the_ffmpeg_channel_order() {
        // Slot, core speaker name, external ffmpeg name — orender yaml order,
        // i.e. the exact order of `LAYOUT_916` and of the bed PCM samples.
        const YAML_ORDER: [(usize, &str, &str); 16] = [
            (0, "FL", "FL"),
            (1, "FR", "FR"),
            (2, "FC", "FC"),
            (3, "LFE", "LFE"),
            (18, "FWL", "WL"),
            (19, "FWR", "WR"),
            (9, "SL", "SL"),
            (10, "SR", "SR"),
            (4, "BL", "BL"),
            (5, "BR", "BR"),
            (12, "TFL", "TFL"),
            (14, "TFR", "TFR"),
            (20, "TSL", "TSL"),
            (21, "TSR", "TSR"),
            (15, "TBL", "TBL"),
            (17, "TBR", "TBR"),
        ];
        // The order a `dwChannelMask` of the same set implies: ascending bit.
        const MASK_ORDER: [&str; 16] = [
            "FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR", "TBL", "TBR", "FWL",
            "FWR", "TSL", "TSR",
        ];

        let exact = &abras_pan::LAYOUT_916;
        let core = &abras_core::mask::LAYOUT_9_1_6_BS2051;
        assert_eq!(exact.speakers.len(), YAML_ORDER.len());
        assert_eq!(core.len(), YAML_ORDER.len());
        for (i, &(slot, name, external)) in YAML_ORDER.iter().enumerate() {
            let pan = exact.speakers[i];
            assert_eq!(
                (pan.slot, pan.name),
                (slot, name),
                "pan layout row {i} must be slot {slot} ({name}) in yaml stream order"
            );
            assert_eq!(
                core[i].slot().index(),
                slot,
                "core row {i} ({name}) must decode to the same WFX slot"
            );
            assert_eq!(core[i].name(), name, "core row {i} name");
            assert_eq!(
                core[i].external_name(),
                external,
                "core row {i} ffmpeg name (FWL/FWR are WL/WR)"
            );
        }

        // The set is exact and the internal mask identity is unchanged …
        assert_eq!(
            layout_mask(exact),
            abras_core::dsp::MASK_9_1_6_BS2051,
            "the sidecar mask stays the BS.2051 bit set"
        );
        assert_eq!(layout_mask(exact), 0x003e_d63f);
        // … but that mask's implied order is *not* the stream order: the
        // decoder's ascending-bit row list is the ffmpeg misreading.
        let decoded: Vec<&str> = abras_core::mask::speakers_from_mask(layout_mask(exact))
            .expect("the exact mask is fully modelled")
            .iter()
            .map(|s| s.name())
            .collect();
        assert_eq!(
            decoded, MASK_ORDER,
            "a mask orders planes by ascending bit, which relabels the exact bed"
        );

        // So the exact bed writes no header mask, and the ascending-order
        // beds keep their truthful masks.
        assert_eq!(
            bed_header_mask(exact),
            Some(0),
            "the exact BS.2051 bed cannot honestly declare a dwChannelMask, and some(0) is the explicit zero field"
        );
        assert_eq!(
            bed_header_mask(&abras_pan::LAYOUT_714),
            Some(abras_core::dsp::MASK_7_1_4),
            "7.1.4 is emitted in ascending slot order, so its mask is truthful"
        );
        assert_eq!(
            bed_header_mask(&abras_pan::LAYOUT_916_WFX),
            Some(abras_core::dsp::MASK_9_1_6),
            "the WFX bed is emitted in ascending slot order, so its mask is truthful"
        );
        for layout in [&abras_pan::LAYOUT_714, &abras_pan::LAYOUT_916_WFX] {
            let slots: Vec<usize> = layout.speakers.iter().map(|s| s.slot).collect();
            let mut ascending = slots.clone();
            ascending.sort_unstable();
            assert_eq!(slots, ascending, "{} bed slot order", layout.name);
        }
    }

    /// One row per layout the CLI puts on a WAV: name, the mask the header must
    /// declare, and the stream order its samples arrive in.
    ///
    /// A `WAVEFORMATEXTENSIBLE` `dwChannelMask` names a set and, to every
    /// reader, an order (ascending bit). The `--bridge-layout` beds are
    /// `7.1.4`, `9.1.6-wfx` and `9.1.6`; stereo is the binaural sink
    /// (`StereoWavSink`, mask `0x3`, a classic 44-byte header), and the 5.1 row
    /// is a guard for the WFX 5.1 set — `parse_bridge_layout` refuses `"5.1"`
    /// today, so it has no bed path of its own yet. The second 5.1 row is a
    /// guard for the hazard `bed_header_mask` refuses: a six-channel stream in
    /// decoder order (`SL SR` before `BL BR`, here side surrounds reversed),
    /// where a `None` mask would let `WavWriter` write its 5.1 count guess
    /// `0x3f`. Rows whose stream order is ascending declare their mask; every
    /// non-ascending row declares `Some(0)`, an explicit `dwChannelMask = 0`.
    ///
    /// Sabotage `ABRAS_SABOTAGE_BED_HEADER_MASK=1` returns the raw bit-OR for
    /// every row, so the `9.1.6` and `5.1 decoder order` rows go red.
    #[test]
    fn bed_header_mask_table_covers_every_emitted_layout() {
        const fn sp(slot: usize, name: &'static str, pannable: bool) -> abras_pan::Speaker {
            abras_pan::Speaker {
                slot,
                name,
                azimuth_deg: 0.0,
                elevation_deg: 0.0,
                pannable,
            }
        }
        static STEREO_SPEAKERS: [abras_pan::Speaker; 2] = [sp(0, "FL", true), sp(1, "FR", true)];
        static SURROUND_5_1_SPEAKERS: [abras_pan::Speaker; 6] = [
            sp(0, "FL", true),
            sp(1, "FR", true),
            sp(2, "FC", true),
            sp(3, "LFE", false),
            sp(4, "BL", true),
            sp(5, "BR", true),
        ];
        // 5.1 side set in a non-ascending stream order: the last pair is
        // SR (bit 0x400) then SL (bit 0x200).
        static SURROUND_5_1_SIDE_SPEAKERS: [abras_pan::Speaker; 6] = [
            sp(0, "FL", true),
            sp(1, "FR", true),
            sp(2, "FC", true),
            sp(3, "LFE", false),
            sp(10, "SR", true),
            sp(9, "SL", true),
        ];
        static STEREO: abras_pan::Layout = abras_pan::Layout {
            name: "stereo",
            speakers: &STEREO_SPEAKERS,
        };
        static SURROUND_5_1: abras_pan::Layout = abras_pan::Layout {
            name: "5.1",
            speakers: &SURROUND_5_1_SPEAKERS,
        };
        static SURROUND_5_1_SIDE: abras_pan::Layout = abras_pan::Layout {
            name: "5.1 side decoder order",
            speakers: &SURROUND_5_1_SIDE_SPEAKERS,
        };

        // name, layout, declared header mask (Some(0) = field 0), stream order.
        let table: [(&str, &abras_pan::Layout, Option<u32>, &[usize]); 6] = [
            ("stereo", &STEREO, Some(0x3), &[0, 1]),
            ("5.1", &SURROUND_5_1, Some(0x3f), &[0, 1, 2, 3, 4, 5]),
            (
                "5.1 decoder order",
                &SURROUND_5_1_SIDE,
                Some(0),
                &[0, 1, 2, 3, 10, 9],
            ),
            (
                "7.1.4",
                &abras_pan::LAYOUT_714,
                Some(abras_core::dsp::MASK_7_1_4),
                &[0, 1, 2, 3, 4, 5, 9, 10, 12, 14, 15, 17],
            ),
            (
                "9.1.6-wfx",
                &abras_pan::LAYOUT_916_WFX,
                Some(abras_core::dsp::MASK_9_1_6),
                &[0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 16, 17],
            ),
            (
                "9.1.6",
                &abras_pan::LAYOUT_916,
                Some(0),
                &[0, 1, 2, 3, 18, 19, 9, 10, 4, 5, 12, 14, 20, 21, 15, 17],
            ),
        ];
        for &(name, layout, declared, order) in &table {
            let slots: Vec<usize> = layout.speakers.iter().map(|s| s.slot).collect();
            assert_eq!(
                slots.as_slice(),
                order,
                "{name}: stream order must be the table row"
            );
            assert_eq!(
                bed_header_mask(layout),
                declared,
                "{name}: dwChannelMask for this stream order"
            );
            match declared {
                Some(0) => {
                    let mut ascending = slots.clone();
                    ascending.sort_unstable();
                    assert_ne!(
                        slots, ascending,
                        "{name}: a zero mask is truthful only when the stream order is not ascending"
                    );
                    assert_ne!(
                        layout_mask(layout),
                        0,
                        "{name}: a real layout still has a nonzero bit set"
                    );
                }
                Some(mask) => {
                    assert_eq!(
                        mask,
                        layout_mask(layout),
                        "{name}: a declared mask must be the layout's own set"
                    );
                    let implied: Vec<usize> = abras_core::mask::speakers_from_mask(mask)
                        .expect("every declared mask is fully modelled")
                        .iter()
                        .map(|s| s.slot().index())
                        .collect();
                    assert_eq!(
                        implied.as_slice(),
                        order,
                        "{name}: the mask's ascending-bit order must equal the stream order"
                    );
                }
                None => panic!(
                    "{name}: bed_header_mask must return Some(0), never None, or WavWriter guesses from the count"
                ),
            }
        }

        // Header-level proof for the six-channel guard: `Some(0)` writes the
        // zero field, while the old `None` answer would let `WavWriter`
        // substitute `guess_mask(6) = 0x3f` and mislabel SL/SR as BL/BR.
        // The raw `dwChannelMask` bytes (offset 40..44 of the extensible
        // header) are inspected rather than `read_info`, so the proof does not
        // depend on the reader's represented form of a present zero field.
        fn written_header_mask(mask: Option<u32>, tag: &str) -> u32 {
            let path = std::env::temp_dir().join(format!(
                "abras_bed_header_mask_{}_{tag}.wav",
                std::process::id()
            ));
            abras_core::wav::WavWriter::create(&path, 48_000, 6, 32, true, mask)
                .expect("create the six-channel WAV")
                .finish()
                .expect("finish patches the sizes");
            let bytes = std::fs::read(&path).expect("read the six-channel WAV back");
            std::fs::remove_file(&path).ok();
            assert_eq!(
                bytes.len(),
                80,
                "six float channels use the 68-byte extensible header plus a 12-byte fact chunk"
            );
            u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]])
        }
        assert_eq!(
            written_header_mask(bed_header_mask(&SURROUND_5_1_SIDE), "decoder"),
            0,
            "a non-ascending six-channel bed must write dwChannelMask = 0"
        );
        assert_eq!(
            written_header_mask(None, "guess"),
            0x3f,
            "control: None would make WavWriter fabricate the 5.1 mask"
        );

        // The real beds are exactly the `--bridge-layout` vocabulary; the 5.1
        // and stereo rows are guards, not CLI values.
        assert_eq!(
            bridge_layout(&parse_bridge_layout("7.1.4").unwrap()).name,
            "7.1.4"
        );
        assert_eq!(
            bridge_layout(&parse_bridge_layout("916").unwrap()).name,
            "9.1.6"
        );
        assert_eq!(
            bridge_layout(&parse_bridge_layout("916-wfx").unwrap()).name,
            "9.1.6-wfx"
        );
        assert!(
            parse_bridge_layout("5.1").is_err(),
            "5.1 has no bed path today"
        );
        assert!(
            parse_bridge_layout("stereo").is_err(),
            "stereo is the binaural sink's mask, not a bed layout"
        );
    }

    /// `--bridge-layout 9.1.6` means the exact orender set; the WFX set needs
    /// the explicit `-wfx` suffix so the two 16-channel beds cannot be
    /// confused.
    #[test]
    fn bridge_layout_selects_exact_versus_wfx() {
        assert_eq!(parse_bridge_layout("9.1.6").unwrap(), "9.1.6");
        assert_eq!(parse_bridge_layout("916").unwrap(), "9.1.6");
        assert_eq!(parse_bridge_layout("9.1.6-wfx").unwrap(), "9.1.6-wfx");
        assert_eq!(parse_bridge_layout("916-wfx").unwrap(), "9.1.6-wfx");
        assert_eq!(parse_bridge_layout("7.1.4").unwrap(), "7.1.4");
        assert!(parse_bridge_layout("9.1.6-bogus").is_err());
        assert_eq!(bridge_layout("9.1.6").name, "9.1.6");
        assert_eq!(bridge_layout("9.1.6-wfx").name, "9.1.6-wfx");
        assert_eq!(bridge_layout("7.1.4").name, "7.1.4");
    }

    /// O2: the fused f64 → i24 packer must be byte-identical to the pre-fix
    /// `bed_pcm24` → `pcm24` two-stage path for every edge the conversion has
    /// (0, ±full scale, NaN, ±inf, rounding boundaries, a deterministic sweep).
    #[test]
    fn fused_pcm_packing_matches_the_two_stage_path_byte_for_byte() {
        let mut input: Vec<f64> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            8_388_607.5 / PCM24_FULL_SCALE,
            8_388_608.0 / PCM24_FULL_SCALE,
            -8_388_608.0 / PCM24_FULL_SCALE,
            -8_388_608.5 / PCM24_FULL_SCALE,
            1.0 / PCM24_FULL_SCALE,
            -1.0 / PCM24_FULL_SCALE,
            0.999_999_999,
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..4096 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = (state >> 33) as f64 / (1u64 << 31) as f64 - 1.0;
            input.push(unit * 1.2);
        }
        let mut fused = Vec::new();
        pack_pcm24_into(&mut fused, &input);
        let two_stage = pcm24(&bed_pcm24(&input));
        assert_eq!(fused.len(), input.len() * 3);
        assert_eq!(fused, two_stage, "fused packing changed output bytes");
    }

    /// O2: the fused packer performs no intermediate `Vec<i32>` allocation.
    /// `ABRAS_SABOTAGE_PCM_INTERMEDIATE=1` restores the two-stage path, makes
    /// this measurement 1 and the assertion red.
    #[test]
    fn fused_pcm_packing_has_no_intermediate_i32_buffer() {
        let input: Vec<f64> = (0..1024).map(|i| (i as f64 / 1024.0) * 2.0 - 1.0).collect();
        let mut fused = Vec::new();
        PCM_INTERMEDIATE_ALLOCS.with(|allocs| allocs.set(0));
        pack_pcm24_into(&mut fused, &input);
        let fused_allocs = PCM_INTERMEDIATE_ALLOCS.with(|allocs| allocs.get());
        // The measured comparison: the exact two-stage path the fix removed.
        PCM_INTERMEDIATE_ALLOCS.with(|allocs| allocs.set(0));
        let two_stage = pcm24(&bed_pcm24(&input));
        let two_stage_allocs = PCM_INTERMEDIATE_ALLOCS.with(|allocs| allocs.get());
        println!(
            "pcm pack: fused path {fused_allocs} intermediate Vec<i32> alloc(s) for {} samples, \
             two-stage {two_stage_allocs} ({} bytes)",
            input.len(),
            fused.len()
        );
        assert_eq!(fused, two_stage, "the fused packer changed output bytes");
        assert_eq!(
            fused_allocs, 0,
            "the fused path allocated an intermediate Vec<i32> ({fused_allocs})"
        );
    }

    #[test]
    fn sofa_render_flags_parse_and_reach_render_cfg() {
        // A measured head is a normal Plus path.
        let c = Cli::try_parse_from([
            "abras",
            "in.mka",
            "--mode",
            "plus",
            "--sofa",
            "/measured/pp01.sofa",
            "--sofa-itd-radius-mm",
            "87.5",
            "--sofa-source-radius-mm",
            "92",
            "--masked-magls",
        ])
        .unwrap();
        let cfg = c.render_cfg().unwrap();
        assert_eq!(
            cfg.plus.sofa.as_deref(),
            Some(Path::new("/measured/pp01.sofa"))
        );
        assert_eq!(cfg.plus.sofa_itd_radius_m, Some(0.0875));
        assert_eq!(cfg.plus.sofa_source_radius_m, Some(0.092));
        assert!(cfg.plus.masked_magls);

        // Radius overrides and the masked switch require --sofa. The check runs
        // in `render_cfg` — a profile can supply the sofa after clap parsed the
        // command line — and its wording mirrors the daemon's
        // `SofaFlagsRequireSofa`.
        // SABOTAGE: ABRAS_SABOTAGE_SOFA_FLAGS_NOT_REQUIRED=1 accepts the knobs and goes red.
        for args in [
            vec!["abras", "in.mka", "--sofa-itd-radius-mm", "87.5"],
            vec!["abras", "in.mka", "--sofa-source-radius-mm", "92"],
            vec!["abras", "in.mka", "--masked-magls"],
        ] {
            let c = Cli::try_parse_from(&args).unwrap();
            let err = c.render_cfg().unwrap_err();
            assert!(
                err.contains("require --sofa"),
                "error must name --sofa: {err}"
            );
        }

        // 30..=150 mm is accepted; outside it the parser refuses.
        for value in ["30", "150"] {
            assert!(
                Cli::try_parse_from([
                    "abras",
                    "in.mka",
                    "--sofa",
                    "x.sofa",
                    "--sofa-itd-radius-mm",
                    value,
                ])
                .is_ok(),
                "{value} mm must be accepted"
            );
        }
        for value in ["0", "29", "151"] {
            assert!(
                Cli::try_parse_from([
                    "abras",
                    "in.mka",
                    "--sofa",
                    "x.sofa",
                    "--sofa-itd-radius-mm",
                    value,
                ])
                .is_err(),
                "{value} mm must be rejected"
            );
        }

        // Both head models parse at the clap layer — the refusal is ours, so it
        // can name both paths — and then `render_cfg` refuses the pair exactly
        // like the daemon (`TwoHeadModels`). The measured set used to win
        // silently and the mesh was ignored; that was the bug.
        let both = Cli::try_parse_from([
            "abras",
            "in.mka",
            "--sofa",
            "a.sofa",
            "--head-mesh",
            "b.obj",
        ])
        .unwrap();
        let err = both.render_cfg().unwrap_err();
        assert!(
            err.contains("mutually exclusive head models"),
            "the refusal must name the contract: {err}"
        );
        assert!(
            err.contains("a.sofa") && err.contains("b.obj"),
            "the refusal must name both paths: {err}"
        );
    }

    #[test]
    fn profile_supplied_heads_satisfy_the_sofa_flag_dependencies() {
        // clap `requires` runs before `--profile-load` is applied, so these
        // dependencies are validated after the profile lands instead. Both
        // combinations used to be unreachable: typing the head flag conflicts
        // with the bundle, and the dependency refused the flag on its own.
        let dir = profile_tmp_dir("sofa-deps");
        let (sofa_sidecar, _) = profile_with_sofa(&dir, "3d");
        let cli = apply_ok(&[
            "--profile-load",
            sofa_sidecar.to_str().unwrap(),
            "--sofa-itd-radius-mm",
            "87.5",
            "--masked-magls",
            "x.mka",
        ]);
        let cfg = cli.render_cfg().unwrap();
        assert_eq!(cfg.plus.sofa_itd_radius_m, Some(0.0875));
        assert!(cfg.plus.masked_magls);

        // A profile-supplied mesh satisfies `--sofa-out`'s head dependency.
        let (mesh, mesh_sha) = write_asset(&dir, "head.obj", b"# not a mesh\n");
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": { "mode": "3d", "plus_cfg": {} },
            "head": { "head_mesh": { "path": mesh, "sha256": mesh_sha } },
        });
        let mesh_sidecar = write_profile(&dir, "mesh.json", &doc);
        let cli = apply_ok(&[
            "--profile-load",
            mesh_sidecar.to_str().unwrap(),
            "--sofa-out",
            "out.sofa",
        ]);
        assert!(
            cli.head_mesh.is_some(),
            "the profile head must reach the export"
        );
        let Err(err) = export_bem_sofa(&cli, Path::new("out.sofa")) else {
            panic!("the fake mesh must not export");
        };
        assert!(
            !err.contains("requires --head-mesh"),
            "the profile head must satisfy the export dependency: {err}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    // -- abras-profile/2 reader and writer ------------------------------------

    fn profile_tmp_dir(tag: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras-profile-{tag}-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Parse through the same path `main` uses, so `Explicit` sees the typed
    /// flags instead of every field's clap default.
    fn parse_cli(argv: &[&str]) -> Cli {
        let mut args = vec!["abras".to_string()];
        args.extend(argv.iter().map(|s| (*s).to_string()));
        let matches = cli_command().try_get_matches_from(args).unwrap();
        let mut cli = Cli::from_arg_matches(&matches).unwrap();
        cli.explicit = Explicit::from_matches(&matches);
        cli
    }

    fn write_asset(dir: &Path, name: &str, bytes: &[u8]) -> (PathBuf, String) {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let sha: String = pipeline::file_sha256(&path)
            .unwrap()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        (path, sha)
    }

    fn write_profile(dir: &Path, name: &str, doc: &serde_json::Value) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, serde_json::to_string_pretty(doc).unwrap()).unwrap();
        path
    }

    fn apply_ok(argv: &[&str]) -> Cli {
        let mut cli = parse_cli(argv);
        profile::apply(&mut cli).unwrap();
        cli
    }

    fn apply_err(argv: &[&str]) -> String {
        let mut cli = parse_cli(argv);
        profile::apply(&mut cli).unwrap_err()
    }

    fn profile_with_sofa(dir: &Path, mode: &str) -> (PathBuf, serde_json::Value) {
        let (sofa, sha) = write_asset(dir, "head.sofa", b"measured-head-bytes");
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": { "mode": mode, "plus_cfg": {} },
            "head": {
                "source": "sofa",
                "sofa": { "path": sofa, "sha256": sha },
            },
        });
        (write_profile(dir, "p.json", &doc), doc)
    }

    #[test]
    fn profile_save_then_load_reproduces_the_render_cfg() {
        let dir = profile_tmp_dir("roundtrip");
        let (sofa, sofa_sha) = write_asset(&dir, "head.sofa", b"measured-head-bytes");
        let sidecar = dir.join("bundle.json");

        let saved = parse_cli(&[
            "x.mka",
            "--mode",
            "plus",
            "--sofa",
            sofa.to_str().unwrap(),
            "--sofa-itd-radius-mm",
            "90",
            "--room",
            "wigmore",
            "--room-quality",
            "production",
            "--plus-width",
            "1.12",
            "--plus-physics",
            "hankel-magls",
        ]);
        profile::save(&saved, &sidecar).unwrap();

        let text = std::fs::read_to_string(&sidecar).unwrap();
        assert!(text.contains("abras-profile/2"), "{text}");
        assert!(text.contains(&sofa_sha), "the asset hash must be recorded");
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(doc["engine"]["mode"], "3d", "plus + a head is 3d");
        assert!(
            doc["engine"]["plus_cfg"]["sofa"].is_null(),
            "personalization must live only in head.*"
        );

        let mut loaded = parse_cli(&["--profile-load", sidecar.to_str().unwrap(), "x.mka"]);
        profile::apply(&mut loaded).unwrap();
        assert_eq!(
            loaded.render_cfg().unwrap(),
            saved.render_cfg().unwrap(),
            "load(save(cfg)) must reproduce the same RenderCfg"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    /// Parity with the daemon's `engine.xtc` projection tuple: a profile block
    /// and the equivalent typed `--xtc*` flags project the same CLI state, the
    /// same `XtcConfig` (including the OSD `sigma_floor`), and the same
    /// processor latency. `bass_bypass: false` projects `0 Hz`, exactly like
    /// `--xtc-bass-hz 0`.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE=1` makes the
    /// loader drop `engine.xtc`, so the bundle render falls back to the plain
    /// path and this test reds.
    #[test]
    fn a_bundle_engine_xtc_projects_the_same_xtc_config_as_the_flags() {
        let dir = profile_tmp_dir("engine_xtc_parity");
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": {
                "mode": "plus",
                "plus_cfg": {},
                "xtc": {
                    "mode": "binaural",
                    "span_deg": 17.5,
                    "dist_m": 1.25,
                    "reg_beta": 0.035,
                    "bass_bypass": true,
                    "bass_hz": 90.0,
                    "osd": true,
                    "hrir": "sphere",
                },
            },
        });
        let sidecar = write_profile(&dir, "p.json", &doc);
        let from_bundle = apply_ok(&["--profile-load", sidecar.to_str().unwrap(), "x.wav"]);
        let from_flags = parse_cli(&[
            "--xtc",
            "--xtc-span-deg",
            "17.5",
            "--xtc-dist-m",
            "1.25",
            "--xtc-reg-beta",
            "0.035",
            "--xtc-bass-hz",
            "90",
            "x.wav",
        ]);
        assert!(from_bundle.xtc && !from_bundle.xtc_stereo);
        assert_eq!(from_bundle.xtc, from_flags.xtc);
        assert_eq!(from_bundle.xtc_span_deg, from_flags.xtc_span_deg);
        assert_eq!(from_bundle.xtc_dist_m, from_flags.xtc_dist_m);
        assert_eq!(from_bundle.xtc_reg_beta, from_flags.xtc_reg_beta);
        assert_eq!(from_bundle.xtc_bass_hz, from_flags.xtc_bass_hz);
        let bundle_cfg = xtc_config(&from_bundle, 48_000);
        let flag_cfg = xtc_config(&from_flags, 48_000);
        assert_eq!(bundle_cfg, flag_cfg);
        assert_eq!(
            XtcProcessor::from_sphere(&bundle_cfg)
                .unwrap()
                .report()
                .modeling_delay_samples,
            XtcProcessor::from_sphere(&flag_cfg)
                .unwrap()
                .report()
                .modeling_delay_samples,
            "the canceller design latency must match"
        );

        // `bass_bypass: false` maps the stated corner to `--xtc-bass-hz 0`.
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": {
                "mode": "plus",
                "plus_cfg": {},
                "xtc": {"mode": "binaural", "bass_bypass": false, "bass_hz": 90.0},
            },
        });
        let sidecar = write_profile(&dir, "bass_off.json", &doc);
        let from_bundle = apply_ok(&["--profile-load", sidecar.to_str().unwrap(), "x.wav"]);
        assert_eq!(from_bundle.xtc_bass_hz, Some(0.0));
        assert_eq!(xtc_config(&from_bundle, 48_000).bass_hz, 0.0);
        let from_flags = parse_cli(&["--xtc", "--xtc-bass-hz", "0", "x.wav"]);
        assert_eq!(
            xtc_config(&from_bundle, 48_000),
            xtc_config(&from_flags, 48_000),
            "bass_bypass false is the `--xtc-bass-hz 0` projection"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    /// The file render applies an active `engine.vbe` block exactly like
    /// `--vbe*`, while the bit-exact off state is consumed and leaves the
    /// CLI's VBE stage cold.
    #[test]
    fn an_active_engine_vbe_block_is_applied_like_the_flags() {
        let dir = profile_tmp_dir("engine_vbe_active");
        let active = write_profile(
            &dir,
            "active.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "vbe": {"enable": true, "amount": 0.5},
                },
            }),
        );
        let cli = apply_ok(&["--profile-load", active.to_str().unwrap(), "x.wav"]);
        assert!(cli.vbe, "the active block arms the stage");
        assert!(cli.render_cfg().unwrap().vbe.is_active());
        let from_flags = parse_cli(&["--vbe", "--vbe-amount", "0.5", "x.wav"]);
        assert_eq!(
            cli.render_cfg().unwrap(),
            from_flags.render_cfg().unwrap(),
            "engine.vbe must project the same tail as --vbe + knobs"
        );

        let off = write_profile(
            &dir,
            "off.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "vbe": {"enable": false, "cutoff_hz": 90.0},
                },
            }),
        );
        let cli = apply_ok(&["--profile-load", off.to_str().unwrap(), "x.wav"]);
        assert!(!cli.vbe, "the off block must not arm the stage");
        assert!(!cli.render_cfg().unwrap().vbe.is_active());

        let _ = std::fs::remove_dir_all(dir);
    }

    /// ffmpeg is a runtime prerequisite, not a fixture: absence is printed
    /// loudly, and `ABRAS_REQUIRE_FFMPEG_TESTS=1` turns the skip into a failure
    /// (the repo-wide rule in `abras_core::probe`).
    fn ffmpeg_tools_ok() -> Option<(Tools, Caps)> {
        let tools = Tools::discover();
        if !tools.is_usable() {
            let required = matches!(
                std::env::var("ABRAS_REQUIRE_FFMPEG_TESTS").as_deref(),
                Ok("1") | Ok("true")
            );
            if required {
                panic!(
                    "ffmpeg is required but Tools::discover found none ({})",
                    tools.describe()
                );
            }
            eprintln!(
                "skipping: no ffmpeg on PATH ({}); set ABRAS_REQUIRE_FFMPEG_TESTS=1 to make this \
                 a failure",
                tools.describe()
            );
            return None;
        }
        let caps = probe_caps(&tools);
        Some((tools, caps))
    }

    /// A short deterministic stereo WAV (a 20 Hz-modulated 1 kHz tone, the
    /// signal the core Retinex wiring test uses): one channel value written to
    /// both slots, f32 PCM, no fixture binary is added to the tree. 0.6 s
    /// covers ten modulation cycles and a whole-cycle DFT window for the
    /// 980/1000/1020 Hz sideband ratio.
    fn synthetic_tone_wav(path: &Path) {
        const RATE: u32 = 48_000;
        let n = (0.6 * RATE as f64) as usize;
        let mut pcm = Vec::with_capacity(n * 2 * 4);
        for i in 0..n {
            let t = i as f64 / RATE as f64;
            let env = 1.0 - 0.5 * (2.0 * std::f64::consts::PI * 20.0 * t).cos();
            let v = (0.2 * env * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()) as f32;
            pcm.extend_from_slice(&v.to_le_bytes());
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let mut writer = abras_core::wav::WavWriter::create(path, RATE, 2, 32, true, None).unwrap();
        writer.write(&pcm).unwrap();
        writer.finish().unwrap();
    }

    /// A short deterministic 64-channel order-7 ACN/N3D bus: a distinct tone
    /// on every channel plus a rotating impulse that visits every channel,
    /// exactly the bus the core ambisonic-input tests generate.
    fn synthetic_bus_wav(path: &Path) {
        const RATE: u32 = 48_000;
        const HOA_CH: usize = 64;
        let frames = (0.2 * RATE as f64) as usize;
        let mut s = vec![0f32; frames * HOA_CH];
        for i in 0..frames {
            let t = i as f64 / RATE as f64;
            for c in 0..HOA_CH {
                s[i * HOA_CH + c] = ((2.0 * std::f64::consts::PI * (100.0 + 37.0 * c as f64) * t)
                    .sin()
                    * 0.01) as f32;
            }
            s[i * HOA_CH + (i % HOA_CH)] += 0.5;
        }
        abras_core::wav::write_f32_fact(path, RATE, 64, &s).unwrap();
    }

    /// Every f32 sample of a rendered WAV, read straight from the `data`
    /// chunk (the encoder may surround it with LIST/fact chunks).
    fn read_wav_data_f32(path: &Path) -> Vec<f64> {
        let bytes = std::fs::read(path).unwrap();
        assert!(bytes.starts_with(b"RIFF"), "{}", path.display());
        let mut pos = 12usize;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = pos + 8;
            if id == b"data" {
                let end = (body + size).min(bytes.len());
                return bytes[body..end]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word) as f64)
                    .collect();
            }
            pos = body + size + (size & 1);
        }
        panic!("no data chunk in {}", path.display());
    }

    /// The left channel of a rendered stereo WAV.
    fn read_wav_left_f32(path: &Path) -> Vec<f64> {
        read_wav_data_f32(path).into_iter().step_by(2).collect()
    }

    /// Single-bin DFT amplitude (dB) over `span` seconds of `samples`.
    fn tone_level_db(samples: &[f64], rate: u32, hz: f64, start_s: f64, span_s: f64) -> f64 {
        let a = (start_s * f64::from(rate)) as usize;
        let b = ((start_s + span_s) * f64::from(rate)) as usize;
        let mut re = 0.0;
        let mut im = 0.0;
        for (i, v) in samples[a..b].iter().enumerate() {
            let t = i as f64 / f64::from(rate);
            let w = 2.0 * std::f64::consts::PI * hz * t;
            re += v * w.cos();
            im -= v * w.sin();
        }
        let magnitude = (re * re + im * im).sqrt() * 2.0 / (b - a) as f64;
        20.0 * magnitude.max(1e-12).log10()
    }

    /// The 20 Hz modulation sideband-to-carrier ratio: the measured signature
    /// of the Retinex detail enhancer (the core wiring test's metric).
    fn retinex_sideband_ratio(samples: &[f64], rate: u32) -> f64 {
        let carrier = tone_level_db(samples, rate, 1_000.0, 0.1, 0.4);
        let lower = tone_level_db(samples, rate, 980.0, 0.1, 0.4);
        let upper = tone_level_db(samples, rate, 1_020.0, 0.1, 0.4);
        let side = 10.0 * ((10f64.powf(lower / 10.0) + 10f64.powf(upper / 10.0)) / 2.0).log10();
        side - carrier
    }

    /// The maximum absolute sample difference between two rendered WAVs, over
    /// the samples both carry (the engaged Retinex path adds one output-stage
    /// sample).
    fn max_sample_residual(a: &Path, b: &Path) -> f64 {
        let a = read_wav_data_f32(a);
        let b = read_wav_data_f32(b);
        let shared = a.len().min(b.len());
        a[..shared]
            .iter()
            .zip(&b[..shared])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The file render applies an active `engine.retinex` block exactly like
    /// `--retinex*`: every field and the stage enable project onto the same
    /// `RenderCfg::retinex`, and the two renders are byte-identical on a
    /// synthetic stereo input. The closing measurements are recorded: the
    /// bundle-vs-flag sample residual (must be exactly 0.0) and the 20 Hz
    /// modulation sideband/carrier ratio, which must be identical for the two
    /// active renders and higher than the off render's — proof the projected
    /// stage actually ran. The stated bypass (`enable: true, intensity: 0.0`)
    /// renders byte-identical to a render that never states Retinex.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_ENGINE_RETINEX_DROP=1` projects the stated
    /// block as the bypass (the loader returns no effective block), so the
    /// config equality, the residual and the ratio assertion red.
    #[test]
    fn an_active_engine_retinex_block_renders_like_the_flags() {
        let Some((tools, caps)) = ffmpeg_tools_ok() else {
            return;
        };
        let dir = profile_tmp_dir("engine_retinex_render");
        let input = dir.join("in.wav");
        synthetic_tone_wav(&input);

        let active = write_profile(
            &dir,
            "retinex.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "retinex": {
                        "enable": true,
                        "intensity": 0.6,
                        "bias": -0.25,
                        "max_boost_db": 7.0,
                        "detail_range_db": 11.0,
                        "silence_gate_db": -90.0,
                    },
                },
            }),
        );
        let from_bundle = apply_ok(&["--profile-load", active.to_str().unwrap(), "x.wav"]);
        let from_flags = parse_cli(&[
            "--retinex",
            "--retinex-intensity",
            "0.6",
            "--retinex-bias",
            "-0.25",
            "--retinex-max-boost-db",
            "7",
            "--retinex-detail-range-db",
            "11",
            "--retinex-silence-gate-db",
            "-90",
            "x.wav",
        ]);
        let mut bundle_cfg = from_bundle.render_cfg().unwrap();
        let mut flag_cfg = from_flags.render_cfg().unwrap();
        assert_eq!(
            bundle_cfg.retinex, flag_cfg.retinex,
            "engine.retinex must project every --retinex* field and the stage enable"
        );
        assert_eq!(
            bundle_cfg, flag_cfg,
            "engine.retinex must project the same RenderCfg as --retinex + knobs"
        );
        assert!(
            bundle_cfg.retinex.is_active(),
            "the block must arm the stage"
        );

        for cfg in [&mut bundle_cfg, &mut flag_cfg] {
            cfg.out.format = OutFormat::Wav;
            cfg.out.depth = BitDepth::F32;
        }
        let opts = RenderOpts::new(&tools, &caps);
        let rendered_bundle = dir.join("bundle.wav");
        let rendered_flags = dir.join("flags.wav");
        pipeline::render_file(&input, &rendered_bundle, &bundle_cfg, &opts).unwrap();
        pipeline::render_file(&input, &rendered_flags, &flag_cfg, &opts).unwrap();
        assert_eq!(
            std::fs::read(&rendered_bundle).unwrap(),
            std::fs::read(&rendered_flags).unwrap(),
            "a bundle stating active Retinex must render byte-identical to the --retinex* flags"
        );
        let residual = max_sample_residual(&rendered_bundle, &rendered_flags);
        let ratio_bundle = retinex_sideband_ratio(&read_wav_left_f32(&rendered_bundle), 48_000);
        let ratio_flags = retinex_sideband_ratio(&read_wav_left_f32(&rendered_flags), 48_000);
        println!(
            "retinex bundle-vs-flag residual {residual:.1e}; sideband/carrier ratio \
             bundle {ratio_bundle:.2} dB, flags {ratio_flags:.2} dB"
        );
        assert_eq!(
            residual, 0.0,
            "bundle-vs-flag Retinex residual must be exactly 0.0, got {residual:e}"
        );
        assert_eq!(
            ratio_bundle, ratio_flags,
            "the projected stage must be the same signal path"
        );

        // The stated bypass is the exact off render: `enable: true` with
        // `intensity: 0.0` is inactive, and the pipeline builds no stage.
        let bypass = write_profile(
            &dir,
            "bypass.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "retinex": {"enable": true, "intensity": 0.0},
                },
            }),
        );
        let mut bypass_cfg = apply_ok(&["--profile-load", bypass.to_str().unwrap(), "x.wav"])
            .render_cfg()
            .unwrap();
        assert!(
            !bypass_cfg.retinex.is_active(),
            "intensity 0 is the exact bypass"
        );
        let mut plain_cfg = parse_cli(&["x.wav"]).render_cfg().unwrap();
        for cfg in [&mut bypass_cfg, &mut plain_cfg] {
            cfg.out.format = OutFormat::Wav;
            cfg.out.depth = BitDepth::F32;
        }
        let rendered_bypass = dir.join("bypass.wav");
        let rendered_plain = dir.join("plain.wav");
        pipeline::render_file(&input, &rendered_bypass, &bypass_cfg, &opts).unwrap();
        pipeline::render_file(&input, &rendered_plain, &plain_cfg, &opts).unwrap();
        assert_eq!(
            std::fs::read(&rendered_bypass).unwrap(),
            std::fs::read(&rendered_plain).unwrap(),
            "the stated Retinex bypass must be bit-exact against a render that states none"
        );
        let bypass_residual = max_sample_residual(&rendered_bypass, &rendered_plain);
        let ratio_off = retinex_sideband_ratio(&read_wav_left_f32(&rendered_plain), 48_000);
        println!(
            "retinex bypass-vs-plain residual {bypass_residual:.1e}; sideband/carrier off \
             {ratio_off:.2} dB"
        );
        assert_eq!(
            bypass_residual, 0.0,
            "bypass-vs-plain residual must be exactly 0.0, got {bypass_residual:e}"
        );
        assert!(
            ratio_bundle > ratio_off + 1.0,
            "the projected stage must raise the 20 Hz modulation sidebands: active \
             {ratio_bundle:.2} dB, off {ratio_off:.2} dB"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    /// `engine.ambisonic_routing` projects all three `--ambisonic-routing`
    /// tokens onto `RenderCfg::ambisonic_routing`. With the bus input stated,
    /// the bundle and the flags produce the same config. A profile stating
    /// `auto` leaves both CLI fields unset, so it never selects the bus input;
    /// a profile stating a concrete route also selects the bus input the route
    /// describes, so it runs without a typed `--input-ambisonic`. The typed
    /// flag's own contract is unchanged, the pipeline's typed combination
    /// checks stay the authority on whether a route can run with the rest of
    /// the render, and a typed route that disagrees with the bundle is a
    /// conflict. An unknown token is still refused by name.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE=1` drops the key
    /// as unknown, and `ABRAS_SABOTAGE_PROFILE_AMBISONIC_ROUTING=1` projects
    /// every concrete route as `auto`; either reds the config equality and
    /// the mapped-value assertion.
    #[test]
    fn a_bundle_ambisonic_routing_projects_all_three_routes() {
        let dir = profile_tmp_dir("engine_routing");
        for (token, want) in [
            ("auto", AmbisonicRouting::Auto),
            ("hoa7", AmbisonicRouting::Hoa7Binaural),
            ("bed-auto", AmbisonicRouting::BedAuto),
        ] {
            let sidecar = write_profile(
                &dir,
                &format!("{token}.json"),
                &serde_json::json!({
                    "schema": "abras-profile/2",
                    "engine": {
                        "mode": "plus",
                        "plus_cfg": {},
                        "ambisonic_routing": token,
                    },
                }),
            );
            let from_bundle = apply_ok(&[
                "--profile-load",
                sidecar.to_str().unwrap(),
                "--input-ambisonic",
                "x.wav",
            ]);
            let from_flags =
                parse_cli(&["--input-ambisonic", "--ambisonic-routing", token, "x.wav"]);
            assert_eq!(
                from_bundle.render_cfg().unwrap(),
                from_flags.render_cfg().unwrap(),
                "`{token}` must project the same RenderCfg as the typed flag"
            );
            assert_eq!(
                from_bundle.render_cfg().unwrap().ambisonic_routing,
                want,
                "`{token}` mapped wrong"
            );

            // Without a typed bus flag the bundle alone decides: `auto` is the
            // render default and never selects the bus, while a concrete route
            // implies the bus input it describes.
            let mut bare = parse_cli(&["--profile-load", sidecar.to_str().unwrap(), "x.wav"]);
            profile::apply(&mut bare).expect("the routing value is consumable");
            let cfg = bare
                .render_cfg()
                .expect("a bundle-stated route carries its own bus input");
            assert_eq!(cfg.ambisonic_routing, want, "`{token}` mapped wrong");
            match want {
                AmbisonicRouting::Auto => {
                    assert!(
                        !bare.input_ambisonic && !cfg.input_ambisonic,
                        "`auto` must not select the bus input"
                    );
                }
                _ => {
                    assert!(
                        bare.input_ambisonic && cfg.input_ambisonic,
                        "`{token}` must imply --input-ambisonic"
                    );
                }
            }
        }

        // A typed flag that disagrees with the bundle is a conflict naming both.
        let hoa7 = dir.join("hoa7.json");
        let err = apply_err(&[
            "--profile-load",
            hoa7.to_str().unwrap(),
            "--input-ambisonic",
            "--ambisonic-routing",
            "bed-auto",
            "x.wav",
        ]);
        assert!(
            err.contains("--ambisonic-routing") && err.contains("engine.ambisonic_routing"),
            "{err}"
        );

        // An unknown token is still refused with the accepted vocabulary.
        let unknown = write_profile(
            &dir,
            "unknown.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "ambisonic_routing": "quadraphonic",
                },
            }),
        );
        let err = apply_err(&["--profile-load", unknown.to_str().unwrap(), "x.wav"]);
        assert!(
            err.contains("unknown `engine.ambisonic_routing`")
                && err.contains("quadraphonic")
                && err.contains("auto`, `hoa7` or `bed-auto"),
            "{err}"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    /// The closing routing check: a bundle stating a concrete
    /// `engine.ambisonic_routing` renders bit-identically to the same
    /// `--ambisonic-routing` flag on a synthetic 64-channel order-7 bus, for
    /// both concrete routes (`hoa7` binaural decode, `bed-auto` 7.1.4 bed +
    /// Plus renderer). The bundle is loaded with no `--input-ambisonic`: the
    /// stated route implies the bus input. The bundle-vs-flag sample residual
    /// is recorded and must be exactly 0.0.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE=1` drops the key
    /// (the route falls back to `auto` and the bus input is never selected),
    /// and `ABRAS_SABOTAGE_PROFILE_AMBISONIC_ROUTING=1` projects every route
    /// as `auto`; either reds the config equality and the residual.
    #[test]
    fn a_bundle_ambisonic_routing_renders_like_the_flags() {
        let Some((tools, caps)) = ffmpeg_tools_ok() else {
            return;
        };
        let dir = profile_tmp_dir("engine_routing_render");
        let input = dir.join("bus.wav");
        synthetic_bus_wav(&input);
        let opts = RenderOpts::new(&tools, &caps);
        for (token, tag) in [("hoa7", "hoa7"), ("bed-auto", "bed_auto")] {
            let sidecar = write_profile(
                &dir,
                &format!("render-{token}.json"),
                &serde_json::json!({
                    "schema": "abras-profile/2",
                    "engine": {
                        "mode": "plus",
                        "plus_cfg": {},
                        "ambisonic_routing": token,
                    },
                }),
            );
            let from_bundle = apply_ok(&["--profile-load", sidecar.to_str().unwrap(), "x.wav"]);
            let from_flags =
                parse_cli(&["--input-ambisonic", "--ambisonic-routing", token, "x.wav"]);
            let mut bundle_cfg = from_bundle.render_cfg().unwrap();
            let mut flag_cfg = from_flags.render_cfg().unwrap();
            assert!(
                bundle_cfg.input_ambisonic && flag_cfg.input_ambisonic,
                "`{token}`: the bundle route must select the bus input"
            );
            assert_eq!(
                bundle_cfg, flag_cfg,
                "`{token}` must project the same RenderCfg as the typed flag"
            );
            for cfg in [&mut bundle_cfg, &mut flag_cfg] {
                cfg.out.format = OutFormat::Wav;
                cfg.out.depth = BitDepth::F32;
            }
            let rendered_bundle = dir.join(format!("{tag}-bundle.wav"));
            let rendered_flags = dir.join(format!("{tag}-flags.wav"));
            pipeline::render_file(&input, &rendered_bundle, &bundle_cfg, &opts).unwrap();
            pipeline::render_file(&input, &rendered_flags, &flag_cfg, &opts).unwrap();
            assert_eq!(
                std::fs::read(&rendered_bundle).unwrap(),
                std::fs::read(&rendered_flags).unwrap(),
                "`{token}`: a bundle must render byte-identical to the typed flag"
            );
            let residual = max_sample_residual(&rendered_bundle, &rendered_flags);
            println!("routing `{token}` bundle-vs-flag residual {residual:.1e}");
            assert_eq!(
                residual, 0.0,
                "`{token}` bundle-vs-flag residual must be exactly 0.0, got {residual:e}"
            );
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_save_with_a_sidecar_dir_writes_one_canonical_room_path() {
        // R2-12: an asset under the sidecar's directory is written in the
        // sidecar-relative form (`"room.json"`) in *both* `room.json.path` and
        // `bake.room_spec`. The loaders resolve `room.json.path` against that
        // directory, so they must resolve `bake.room_spec` the same way before
        // comparing; the raw-spelling comparison rejected every bundle saved
        // this way when the sidecar directory was not ".".
        let dir = profile_tmp_dir("sidecar_room");
        let (room, sha) = write_asset(&dir, "room.json", b"room-json-bytes");
        // Start from a bundle the old writer produced: both paths absolute, so
        // the loader accepts it, and the save below exercises the rewrite.
        let base = write_profile(
            &dir,
            "base.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "plus", "plus_cfg": {} },
                "room": {
                    "json": { "path": room, "sha256": sha },
                    "source": "json",
                },
                "bake": { "room_spec": room },
            }),
        );
        let mut cli = parse_cli(&["--profile-load", base.to_str().unwrap(), "x.mka"]);
        profile::apply(&mut cli).unwrap();
        let sidecar = dir.join("saved.json");
        profile::save(&cli, &sidecar).unwrap();

        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        assert_eq!(
            doc["room"]["json"]["path"], "room.json",
            "the writer's canonical form is sidecar-relative"
        );
        assert_eq!(
            doc["bake"]["room_spec"], "room.json",
            "bake.room_spec must use the same canonical form as room.json.path"
        );

        // The core loader resolves both sides and accepts the pair.
        let bundle = abras_core::profile_bundle::load(&sidecar)
            .expect("a saved sidecar-relative room bundle must reload");
        let asset = bundle
            .room
            .as_ref()
            .and_then(|r| r.json.as_ref())
            .expect("room.json survives the round-trip");
        assert_eq!(asset.path, room, "both fields resolve to the same asset");

        // The CLI's own load path accepts it too, and applies the same path.
        let mut loaded = parse_cli(&["--profile-load", sidecar.to_str().unwrap(), "x.mka"]);
        profile::apply(&mut loaded).unwrap();
        assert_eq!(loaded.room_json.as_deref(), Some(room.as_path()));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_write_path_keeps_a_relative_sidecar_dir_relative() {
        // `--profile-save out/p.json --sofa out/head.sofa` is the documented
        // canonical form: the asset lives beside the sidecar, so the bundle
        // records "head.sofa". Comparing the CWD-anchored asset path against
        // the raw relative directory instead records the whole CWD, a path
        // that only resolves on the machine that wrote it.
        // SABOTAGE: ABRAS_SABOTAGE_PROFILE_RELATIVE_SIDECAR=1 goes red.
        let got = profile::write_path(Path::new("out"), Path::new("out/head.sofa"));
        assert_eq!(got, "head.sofa");
        // An asset outside the sidecar's directory must stay absolute.
        let outside = profile::write_path(Path::new("out"), Path::new("elsewhere/head.sofa"));
        assert!(
            Path::new(&outside).is_absolute(),
            "an asset outside the sidecar dir must stay absolute, got {outside}"
        );
    }

    #[test]
    fn profile_save_keeps_vocabulary_and_normalizes_the_bake_spec() {
        let dir = profile_tmp_dir("vocab");
        let (sofa, sha) = write_asset(&dir, "head.sofa", b"measured-head-bytes");
        // `bake.assets.brir` is a digest-verified asset reference in schema v2:
        // the shared loader reads `path` + `sha256` and checks the file, so a
        // bare string placeholder is refused before the save ever runs.
        let (brir, brir_sha) = write_asset(&dir, "room.brir", b"pre-baked-room-bytes");
        let sidecar = write_profile(
            &dir,
            "p.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "3d", "plus_cfg": {} },
                "head": {
                    "source": "measured-sofa",
                    "sofa": { "path": sofa, "sha256": sha },
                },
                "room": { "preset": "theater", "source": "preset" },
                "bake": {
                    "assets": { "brir": { "path": brir.clone(), "sha256": brir_sha.clone() } },
                    "room_spec": "theater"
                },
                "scan": { "session": 7 },
            }),
        );
        let mut cli = parse_cli(&["--profile-load", sidecar.to_str().unwrap(), "x.mka"]);
        profile::apply(&mut cli).unwrap();
        let out = dir.join("out.json");
        profile::save(&cli, &out).unwrap();
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(
            doc["head"]["source"], "measured-sofa",
            "the writer's vocabulary must survive a round-trip"
        );
        assert_eq!(
            doc["bake"]["room_spec"], "abras-preset://theater",
            "the reserved room_spec is rewritten in canonical form"
        );
        assert_eq!(
            doc["bake"]["assets"]["brir"]["sha256"], brir_sha,
            "the digest-verified bake asset reference must survive the round-trip"
        );
        assert_eq!(
            doc["bake"]["assets"]["brir"]["path"],
            brir.to_string_lossy().as_ref(),
            "the bake asset path must survive the round-trip"
        );
        assert_eq!(
            doc["scan"]["session"], 7,
            "provenance survives the round-trip"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_conflicts_with_explicit_flags_are_refused() {
        let dir = profile_tmp_dir("conflict");
        let (sidecar, _) = profile_with_sofa(&dir, "3d");
        let (mesh, _) = write_asset(&dir, "head.obj", b"mesh-bytes");

        let err = apply_err(&[
            "--profile-load",
            sidecar.to_str().unwrap(),
            "--mode",
            "plus",
            "x.mka",
        ]);
        assert!(
            err.contains("--mode") && err.contains("engine.mode"),
            "the conflict must name both sources: {err}"
        );

        let err = apply_err(&[
            "--profile-load",
            sidecar.to_str().unwrap(),
            "--head-mesh",
            mesh.to_str().unwrap(),
            "x.mka",
        ]);
        assert!(
            err.contains("--head-mesh") && err.contains("head.sofa"),
            "two head opinions must be refused: {err}"
        );

        let room_doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": { "mode": "plus", "plus_cfg": {} },
            "room": { "preset": "theater" },
        });
        let room_sidecar = write_profile(&dir, "room.json", &room_doc);
        let err = apply_err(&[
            "--profile-load",
            room_sidecar.to_str().unwrap(),
            "--room",
            "control-room",
            "x.mka",
        ]);
        assert!(
            err.contains("--room") && err.contains("room.preset"),
            "the room conflict must name both sources: {err}"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    /// `--profile-load` applies `engine.xtc` and `engine.vbe` exactly as the
    /// equivalent flags do: the canceller design config and the mastering-tail
    /// `RenderCfg` match, and the profile's OSD switch reaches `sigma_floor`.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE=1` (the shared
    /// loader drops both keys as unknown) reds this test.
    #[test]
    fn profile_load_applies_engine_xtc_and_vbe() {
        let dir = profile_tmp_dir("engine_keys");
        let vbe = abras_core::vbe::VbeCfg {
            enable: true,
            cutoff_hz: 90.0,
            amount: 0.8,
            original_bass: 0.6,
            drive_db: 3.0,
            decay_db_oct: 4.0,
            harmonics: 7,
            band_lo_oct: 0.8,
            band_hi_oct: 3.0,
            env_ms: 40.0,
            comp_threshold_db: -6.0,
            comp_ratio: 4.0,
            comp_knee_db: 8.0,
            comp_attack_ms: 3.0,
            comp_release_ms: 80.0,
            limit_db: -1.0,
            output_db: 2.0,
        };
        let sidecar = write_profile(
            &dir,
            "engine.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "xtc": {
                        "mode": "binaural",
                        "span_deg": 17.5,
                        "dist_m": 1.25,
                        "reg_beta": 0.035,
                        "bass_bypass": true,
                        "bass_hz": 90.0,
                        "osd": true,
                        "hrir": "sphere",
                    },
                    "vbe": serde_json::to_value(vbe).unwrap(),
                },
            }),
        );
        let loaded = apply_ok(&["--profile-load", sidecar.to_str().unwrap(), "x.mka"]);
        let flags = parse_cli(&[
            "x.mka",
            "--xtc",
            "--xtc-span-deg",
            "17.5",
            "--xtc-dist-m",
            "1.25",
            "--xtc-reg-beta",
            "0.035",
            "--xtc-bass-hz",
            "90",
            "--vbe",
            "--vbe-freq",
            "90",
            "--vbe-amount",
            "0.8",
            "--vbe-original-bass",
            "0.6",
            "--vbe-drive-db",
            "3",
            "--vbe-decay",
            "4",
            "--vbe-harmonics",
            "7",
            "--vbe-band-lo-oct",
            "0.8",
            "--vbe-band-hi-oct",
            "3",
            "--vbe-env-ms",
            "40",
            "--vbe-comp-threshold-db",
            "-6",
            "--vbe-comp-ratio",
            "4",
            "--vbe-comp-knee-db",
            "8",
            "--vbe-comp-attack-ms",
            "3",
            "--vbe-comp-release-ms",
            "80",
            "--vbe-limit-db",
            "-1",
            "--vbe-output-db",
            "2",
        ]);
        assert!(loaded.xtc && !loaded.xtc_stereo, "binaural mode");
        assert_eq!(
            xtc_config(&loaded, 48_000),
            xtc_config(&flags, 48_000),
            "engine.xtc must project the same canceller design as --xtc + knobs"
        );
        assert_eq!(
            loaded.render_cfg().unwrap(),
            flags.render_cfg().unwrap(),
            "engine.vbe must project the same mastering tail as --vbe* flags"
        );

        // A `--profile-save` issued after the load starts from the loaded
        // document, so both sections survive the round trip verbatim.
        let saved = dir.join("saved.json");
        profile::save(&loaded, &saved).expect("save after load");
        let reloaded = abras_core::profile_bundle::load(&saved).expect("the saved bundle reloads");
        assert_eq!(
            reloaded.vbe,
            Some(vbe),
            "engine.vbe survives --profile-save"
        );
        let rxtc = reloaded.xtc.expect("engine.xtc survives --profile-save");
        assert_eq!(rxtc.span_deg, 17.5);

        // `osd: false` is the GUI preview's sigma_min floor 0.0; no flag states
        // it, so the profile is the only source.
        let osd_off = write_profile(
            &dir,
            "osd-off.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "xtc": {"mode": "binaural", "osd": false},
                },
            }),
        );
        let loaded = apply_ok(&["--profile-load", osd_off.to_str().unwrap(), "x.mka"]);
        assert_eq!(xtc_config(&loaded, 48_000).sigma_floor, 0.0);

        // Plain-stereo mode is the file render's `--xtc-stereo` path.
        let stereo = write_profile(
            &dir,
            "stereo.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "xtc": {"mode": "stereo"},
                },
            }),
        );
        let loaded = apply_ok(&["--profile-load", stereo.to_str().unwrap(), "x.mka"]);
        assert!(loaded.xtc_stereo && !loaded.xtc);

        let _ = std::fs::remove_dir_all(dir);
    }

    /// A typed flag that states a different value than `engine.xtc` /
    /// `engine.vbe` is refused; the identical duplicate the GUI's render job
    /// passes is accepted.
    #[test]
    fn profile_engine_keys_refuse_only_disagreeing_flags() {
        let dir = profile_tmp_dir("engine_conflict");
        let sidecar = write_profile(
            &dir,
            "engine.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "xtc": {"mode": "binaural", "span_deg": 17.5},
                    "vbe": {"enable": true, "amount": 0.8},
                    "retinex": {"enable": true, "intensity": 0.6},
                },
            }),
        );
        // The GUI's render argv: the same settings as a profile and as flags.
        let identical = apply_ok(&[
            "--profile-load",
            sidecar.to_str().unwrap(),
            "--xtc",
            "--xtc-span-deg",
            "17.5",
            "--vbe",
            "--vbe-amount",
            "0.8",
            "--retinex",
            "--retinex-intensity",
            "0.6",
            "x.mka",
        ]);
        assert_eq!(identical.xtc_span_deg, Some(17.5));
        assert_eq!(identical.vbe_amount, Some(0.8));
        assert_eq!(
            identical.render_cfg().unwrap().retinex.intensity,
            0.6,
            "an identical --retinex-intensity is accepted"
        );

        let err = apply_err(&[
            "--profile-load",
            sidecar.to_str().unwrap(),
            "--xtc-span-deg",
            "30",
            "x.mka",
        ]);
        assert!(
            err.contains("--xtc-span-deg") && err.contains("engine.xtc.span_deg"),
            "{err}"
        );
        let err = apply_err(&[
            "--profile-load",
            sidecar.to_str().unwrap(),
            "--vbe-amount",
            "0.2",
            "x.mka",
        ]);
        assert!(
            err.contains("--vbe-amount") && err.contains("engine.vbe.amount"),
            "{err}"
        );
        let err = apply_err(&[
            "--profile-load",
            sidecar.to_str().unwrap(),
            "--retinex-intensity",
            "0.2",
            "x.mka",
        ]);
        assert!(
            err.contains("--retinex-intensity") && err.contains("engine.retinex.intensity"),
            "{err}"
        );

        // `hrir: measured` needs a measured SOFA head the profile does not have.
        let measured = write_profile(
            &dir,
            "measured.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "xtc": {"mode": "binaural", "hrir": "measured"},
                },
            }),
        );
        let err = apply_err(&["--profile-load", measured.to_str().unwrap(), "x.mka"]);
        assert!(
            err.contains("engine.xtc.hrir") && err.contains("SOFA"),
            "{err}"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_v1_is_refused_with_a_migration_hint() {
        let dir = profile_tmp_dir("v1");
        let sidecar = write_profile(
            &dir,
            "v1.json",
            &serde_json::json!({
                "schema": "abras-profile/1",
                "engine": "3d",
                "head": { "source": "sofa", "path": "head.sofa" },
                "room": { "preset": "control-room" },
            }),
        );
        let err = apply_err(&["--profile-load", sidecar.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("abras-profile/1"), "{err}");
        assert!(err.contains("abras-profile/2"), "{err}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_unknown_keys_ignored_and_unknown_values_refused() {
        let dir = profile_tmp_dir("keys");
        let sidecar = write_profile(
            &dir,
            "future.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "future_section": { "anything": 1 },
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {},
                    "future_knob": true,
                },
            }),
        );
        let merged = apply_ok(&["--profile-load", sidecar.to_str().unwrap(), "x.mka"]);
        assert!(
            merged.profile_ignored.iter().any(|p| p == "future_section"),
            "unknown keys must be counted: {:?}",
            merged.profile_ignored
        );
        assert!(
            merged
                .profile_ignored
                .iter()
                .any(|p| p == "engine.future_knob"),
            "unknown nested keys must be counted: {:?}",
            merged.profile_ignored
        );

        let bad_mode = write_profile(
            &dir,
            "bad-mode.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "ambisonic", "plus_cfg": {} },
            }),
        );
        let err = apply_err(&["--profile-load", bad_mode.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("engine.mode"), "{err}");

        let papers = write_profile(
            &dir,
            "papers.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "3d", "plus_cfg": {} },
                "head": { "source": "papers" },
            }),
        );
        let err = apply_err(&["--profile-load", papers.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("--sofa-out"), "{err}");

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_hashes_are_required_and_verified() {
        let dir = profile_tmp_dir("hashes");
        let (sofa, _) = write_asset(&dir, "head.sofa", b"measured-head-bytes");
        let missing = write_profile(
            &dir,
            "no-hash.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "3d", "plus_cfg": {} },
                "head": { "sofa": { "path": sofa } },
            }),
        );
        let err = apply_err(&["--profile-load", missing.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("sha256"), "{err}");

        let flipped = write_profile(
            &dir,
            "flipped.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "3d", "plus_cfg": {} },
                "head": { "sofa": {
                    "path": sofa,
                    "sha256": "0".repeat(64),
                } },
            }),
        );
        let err = apply_err(&["--profile-load", flipped.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("head.sofa"), "{err}");
        assert!(err.contains("expected sha256"), "{err}");
        assert!(err.contains("actual"), "{err}");
        assert!(err.contains("head.sofa"), "the path must be named: {err}");

        // The frozen schema spells the digest in lowercase hex; an uppercase
        // digest is malformed, not "close enough".
        let (_, real_sha) = write_asset(&dir, "head.sofa", b"measured-head-bytes");
        let upper = write_profile(
            &dir,
            "upper.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "3d", "plus_cfg": {} },
                "head": { "sofa": {
                    "path": sofa,
                    "sha256": real_sha.to_uppercase(),
                } },
            }),
        );
        let err = apply_err(&["--profile-load", upper.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("lowercase"), "{err}");

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_mode_matrix_is_enforced() {
        let dir = profile_tmp_dir("matrix");
        let (plus_head, _) = profile_with_sofa(&dir, "plus");
        let err = apply_err(&["--profile-load", plus_head.to_str().unwrap(), "x.mka"]);
        assert!(
            err.contains("plus bundle cannot carry a measured head"),
            "{err}"
        );

        let no_head = write_profile(
            &dir,
            "3d-no-head.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "3d", "plus_cfg": {} },
            }),
        );
        let err = apply_err(&["--profile-load", no_head.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("exactly one loadable head"), "{err}");

        let (_, sofa_sha) = {
            let (p, s) = write_asset(&dir, "both.sofa", b"both-sofa");
            (p, s)
        };
        let (mesh, mesh_sha) = write_asset(&dir, "both.obj", b"both-mesh");
        let both = write_profile(
            &dir,
            "3d-both.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "3d", "plus_cfg": {} },
                "head": {
                    "sofa": { "path": dir.join("both.sofa"), "sha256": sofa_sha },
                    "head_mesh": { "path": mesh, "sha256": mesh_sha },
                },
            }),
        );
        let err = apply_err(&["--profile-load", both.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("exactly one head model"), "{err}");

        // plus + room is legal (rooms are non-personalized papers) and must
        // produce exactly the same configuration as the equivalent flags.
        let plus_room = write_profile(
            &dir,
            "plus-room.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "plus", "plus_cfg": {} },
                "room": { "preset": "theater" },
            }),
        );
        let merged = apply_ok(&["--profile-load", plus_room.to_str().unwrap(), "x.mka"]);
        let flags = parse_cli(&["--mode", "plus", "--room", "theater", "x.mka"]);
        assert_eq!(merged.render_cfg().unwrap(), flags.render_cfg().unwrap());

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_room_preset_and_json_are_exclusive() {
        let dir = profile_tmp_dir("rooms");
        let (room_json, room_sha) = write_asset(&dir, "room.json", b"{}");
        let both = write_profile(
            &dir,
            "both-rooms.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "plus", "plus_cfg": {} },
                "room": {
                    "preset": "theater",
                    "json": { "path": room_json, "sha256": room_sha },
                },
            }),
        );
        let err = apply_err(&["--profile-load", both.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("mutually exclusive"), "{err}");

        let unknown = write_profile(
            &dir,
            "unknown-preset.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "plus", "plus_cfg": {} },
                "room": { "preset": "bogus-hall" },
            }),
        );
        let err = apply_err(&["--profile-load", unknown.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("room.preset"), "{err}");

        let control = write_profile(
            &dir,
            "control.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "plus", "plus_cfg": {} },
                "room": { "preset": "control-room" },
            }),
        );
        let merged = apply_ok(&["--profile-load", control.to_str().unwrap(), "x.mka"]);
        let flags = parse_cli(&["--mode", "plus", "--room", "control-room", "x.mka"]);
        assert_eq!(merged.render_cfg().unwrap(), flags.render_cfg().unwrap());

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_measurements_only_3d_is_refused() {
        let dir = profile_tmp_dir("measurements");
        let sidecar = write_profile(
            &dir,
            "measurements.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "3d", "plus_cfg": {} },
                "head": { "source": "measurements" },
            }),
        );
        let err = apply_err(&["--profile-load", sidecar.to_str().unwrap(), "x.mka"]);
        assert!(err.contains("--sofa-out"), "{err}");
        assert!(err.contains("measurements"), "{err}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_save_without_input_writes_and_exits() {
        let dir = profile_tmp_dir("save-only");
        let sidecar = dir.join("saved.json");
        let cli = parse_cli(&["--profile-save", sidecar.to_str().unwrap()]);
        assert!(cli.input.is_empty(), "--profile-save alone must parse");
        profile::save(&cli, &sidecar).unwrap();

        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        assert_eq!(doc["schema"], "abras-profile/2");
        assert_eq!(doc["engine"]["mode"], "plus");
        assert_eq!(doc["engine"]["layout"], "stereo");
        assert!(doc["engine"]["plus_cfg"]["sofa"].is_null());
        assert!(doc.get("head").is_none());
        assert!(doc.get("room").is_none());

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_save_refuses_ir_bounds_the_renderer_refuses() {
        let dir = profile_tmp_dir("ir-bounds");
        let sidecar = dir.join("saved.json");
        let cli = parse_cli(&[
            "--profile-save",
            sidecar.to_str().unwrap(),
            "--ir",
            "ir.wav",
            "--ir-minp",
            "8192",
            "--ir-maxp",
            "1024",
        ]);
        // The render pre-flight refuses this command line ...
        let cfg = cli.render_cfg().unwrap();
        let render_err = validate_render_cfg(&cfg, &Caps::default(), false).unwrap_err();
        assert!(render_err.contains("--ir-minp"), "{render_err}");
        // ... so the no-input save must refuse it too, instead of writing a
        // sidecar that describes a graph the renderer rejects.
        // SABOTAGE: ABRAS_SABOTAGE_PROFILE_SKIP_IR_VALIDATION=1 goes red.
        let save_err = profile::save(&cli, &sidecar).unwrap_err();
        assert!(save_err.contains("--ir-minp"), "{save_err}");
        assert!(!sidecar.exists(), "a refused save must not leave a sidecar");

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_save_refuses_an_upmix_combination_the_renderer_refuses() {
        let dir = profile_tmp_dir("upmix-hoa7");
        let sidecar = dir.join("saved.json");
        // `check_upmix_mode` refuses hoa7 + legacy for the stereo layout the
        // profile records; the save path must refuse it before writing.
        let cli = parse_cli(&[
            "--profile-save",
            sidecar.to_str().unwrap(),
            "--upmix",
            "--upmix-layout",
            "hoa7",
            "--upmix-mode",
            "legacy",
        ]);
        // SABOTAGE: ABRAS_SABOTAGE_PROFILE_SKIP_UPMIX_VALIDATION=1 goes red.
        let err = profile::save(&cli, &sidecar).unwrap_err();
        assert!(err.contains("--upmix-layout hoa7"), "{err}");
        assert!(!sidecar.exists(), "a refused save must not leave a sidecar");

        // The same anechoic-only path with a room is the second refusal.
        let cli = parse_cli(&[
            "--profile-save",
            sidecar.to_str().unwrap(),
            "--upmix",
            "--upmix-layout",
            "hoa7",
            "--upmix-mode",
            "exact-itu",
            "--room",
            "studio",
        ]);
        let err = profile::save(&cli, &sidecar).unwrap_err();
        assert!(err.contains("hoa7") && err.contains("room"), "{err}");
        assert!(!sidecar.exists(), "a refused save must not leave a sidecar");

        // The accepted anechoic hoa7 pair still writes.
        let cli = parse_cli(&[
            "--profile-save",
            sidecar.to_str().unwrap(),
            "--upmix",
            "--upmix-layout",
            "hoa7",
            "--upmix-mode",
            "exact-itu",
        ]);
        profile::save(&cli, &sidecar).unwrap();
        assert!(sidecar.exists(), "the accepted pair must write the sidecar");

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_save_preserves_the_machine_knobs_without_applying_them() {
        let dir = profile_tmp_dir("machine-knobs");
        let sidecar = write_profile(
            &dir,
            "knobs.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": {
                    "mode": "plus",
                    "plus_cfg": {
                        "use_cuda": true,
                        "cuda_tensor_precision": "fp8-e4m3"
                    }
                },
            }),
        );

        // Load: the knobs describe the machine that wrote the bundle, not this
        // command line, so they are neutralized and counted as ignored.
        let saved = dir.join("saved.json");
        let cli = apply_ok(&[
            "--profile-load",
            sidecar.to_str().unwrap(),
            "--profile-save",
            saved.to_str().unwrap(),
        ]);
        assert!(!cli.cuda, "use_cuda must never be applied from a profile");
        assert_eq!(
            cli.cuda_precision,
            abras_core::blackwell::CudaTensorPrecision::Auto,
            "cuda_tensor_precision must never be applied from a profile"
        );

        // Save: the stated machine knobs survive the rewrite untouched, even
        // though this machine's effective values are `false` / `auto`.
        profile::save(&cli, &saved).unwrap();
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&saved).unwrap()).unwrap();
        assert_eq!(doc["engine"]["plus_cfg"]["use_cuda"], true);
        assert_eq!(
            doc["engine"]["plus_cfg"]["cuda_tensor_precision"],
            "fp8-e4m3"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    /// A fresh `--profile-save` from flags must record every engine extension
    /// block the `abras-profile/2` schema can express. It used to write only
    /// `mode`/`plus_cfg`/`sample_rate_hz`/`layout`, so `--vbe --retinex
    /// --input-ambisonic …` exited 0 and the next load silently dropped them.
    #[test]
    fn profile_save_records_the_engine_extension_blocks() {
        let dir = profile_tmp_dir("engine-extensions");
        let sidecar = dir.join("saved.json");
        let cli = parse_cli(&[
            "--profile-save",
            sidecar.to_str().unwrap(),
            "--vbe",
            "--vbe-freq",
            "90",
            "--vbe-amount",
            "0.25",
            "--retinex",
            "--retinex-intensity",
            "0.5",
            "--input-ambisonic",
            "--ambisonic-routing",
            "bed-auto",
        ]);
        // SABOTAGE: ABRAS_SABOTAGE_PROFILE_ENGINE_EXTENSION_DROP=1 goes red.
        profile::save(&cli, &sidecar).unwrap();
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        let engine = doc["engine"].as_object().expect("engine object");
        assert_eq!(engine["vbe"]["enable"], true, "engine.vbe: {engine:?}");
        assert_eq!(engine["vbe"]["cutoff_hz"], 90.0, "engine.vbe: {engine:?}");
        assert_eq!(engine["vbe"]["amount"], 0.25, "engine.vbe: {engine:?}");
        assert_eq!(
            engine["retinex"]["enable"], true,
            "engine.retinex: {engine:?}"
        );
        assert_eq!(
            engine["retinex"]["intensity"], 0.5,
            "engine.retinex: {engine:?}"
        );
        assert_eq!(
            engine["ambisonic_routing"], "bed-auto",
            "engine.ambisonic_routing: {engine:?}"
        );

        // The sidecar is the configuration: loading it projects exactly the
        // render parameters the flags produced, not a subset.
        let saved_cfg = cli.render_cfg().unwrap();
        let mut loaded = parse_cli(&["--profile-load", sidecar.to_str().unwrap(), "x.wav"]);
        profile::apply(&mut loaded).unwrap();
        assert_eq!(loaded.render_cfg().unwrap(), saved_cfg);

        // `--input-ambisonic` with the default `auto` routing has no engine
        // key: refuse it instead of writing a profile that loses the bus.
        let bare = parse_cli(&[
            "--profile-save",
            sidecar.to_str().unwrap(),
            "--input-ambisonic",
        ]);
        let err = profile::save(&bare, &sidecar).unwrap_err();
        assert!(
            err.contains("--input-ambisonic") && err.contains("--ambisonic-routing"),
            "{err}"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    /// The XTC knobs configure the canceller and are not a mode: without
    /// `--xtc`/`--xtc-stereo` they are refused before any early return, and
    /// the save path cannot record XTC (it is a render mode, not an engine
    /// block).
    #[test]
    fn xtc_knobs_without_the_mode_are_refused() {
        // The render translation is the shared contract every direct caller
        // uses (`--profile-save` included) ...
        // SABOTAGE: ABRAS_SABOTAGE_XTC_KNOB_ORPHAN_FLAGS=1 goes red.
        let cli = parse_cli(&["--xtc-span-deg", "17.5", "x.wav"]);
        let err = cli.render_cfg().unwrap_err();
        assert!(err.contains("--xtc-span-deg"), "{err}");
        assert!(err.contains("--xtc or --xtc-stereo"), "{err}");

        // ... and the standalone save path refuses before writing a sidecar.
        let dir = profile_tmp_dir("xtc-knob-orphan");
        let sidecar = dir.join("saved.json");
        let cli = parse_cli(&[
            "--profile-save",
            sidecar.to_str().unwrap(),
            "--xtc-bass-hz",
            "0",
        ]);
        let err = profile::save(&cli, &sidecar).unwrap_err();
        assert!(err.contains("--xtc-bass-hz"), "{err}");
        assert!(!sidecar.exists(), "a refused save must not leave a sidecar");

        // A knob with its mode is the documented pair.
        parse_cli(&["--xtc", "--xtc-span-deg", "17.5", "x.wav"])
            .render_cfg()
            .unwrap();
        parse_cli(&["--xtc-stereo", "--xtc-bass-hz", "0", "x.wav"])
            .render_cfg()
            .unwrap();

        // The chosen contract: XTC is a render mode, so `--xtc*` stays
        // exclusive with `--profile-save` (documented on the save flag).
        assert!(
            cli_command()
                .try_get_matches_from(["abras", "--xtc", "--profile-save", "x.json"])
                .is_err(),
            "--xtc and --profile-save are two modes"
        );
        assert!(
            cli_command()
                .try_get_matches_from(["abras", "--xtc-stereo", "--profile-save", "x.json"])
                .is_err(),
            "--xtc-stereo and --profile-save are two modes"
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    /// A post-batch `--profile-save` must record the user's `.ply`, not the
    /// temporary OBJ `prepare_head_mesh` stages: the `TempObj` guard deletes the
    /// staging file when `main` returns, so that sidecar could never reload.
    #[test]
    fn profile_save_after_a_ply_head_records_the_users_file() {
        let dir = profile_tmp_dir("ply-save");
        let ply = "ply\n\
                   format ascii 1.0\n\
                   element vertex 4\n\
                   property float x\n\
                   property float y\n\
                   property float z\n\
                   element face 4\n\
                   property list uchar int vertex_indices\n\
                   end_header\n\
                   0 0 0\n1 0 0\n0 1 0\n0 0 1\n\
                   3 0 1 2\n3 0 1 3\n3 0 2 3\n3 1 2 3\n";
        let (mesh, mesh_sha) = write_asset(&dir, "head.ply", ply.as_bytes());
        let sidecar = dir.join("saved.json");
        let mut cli = parse_cli(&[
            "--mode",
            "plus",
            "--head-mesh",
            mesh.to_str().unwrap(),
            "x.mka",
        ]);
        let original = cli.head_mesh.clone();
        let guard = prepare_head_mesh(&mut cli).unwrap().expect("PLY is staged");
        assert_ne!(cli.head_mesh, original, "staging must repoint --head-mesh");

        // Sabotage: `ABRAS_SABOTAGE_PROFILE_SAVE_KEEPS_STAGED_HEAD=1` makes the
        // save keep the staging path, and the assertions below go red.
        save_profile_after_batch(&cli, &original, &sidecar).unwrap();
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        assert_eq!(
            doc["head"]["head_mesh"]["path"], "head.ply",
            "the sidecar must record the user's file, not the staging temp"
        );
        assert_eq!(doc["head"]["head_mesh"]["sha256"], mesh_sha);

        drop(guard);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn profile_sample_rate_is_applied_and_conflicts_with_rate() {
        let dir = profile_tmp_dir("rate");
        let sidecar = write_profile(
            &dir,
            "rate.json",
            &serde_json::json!({
                "schema": "abras-profile/2",
                "engine": { "mode": "plus", "plus_cfg": {}, "sample_rate_hz": 44100 },
            }),
        );
        let merged = apply_ok(&["--profile-load", sidecar.to_str().unwrap(), "x.mka"]);
        let cfg = merged.render_cfg().unwrap();
        assert!(cfg.resample.enable, "a stated rate must enable resampling");
        assert_eq!(cfg.resample.rate, 44100);

        // Any typed rate conflicts, even the same value: the profile states the
        // parameter, so neither source silently wins.
        for typed in ["44100", "48000"] {
            let err = apply_err(&[
                "--profile-load",
                sidecar.to_str().unwrap(),
                "-r",
                typed,
                "x.mka",
            ]);
            assert!(err.contains("--rate"), "{err}");
            assert!(err.contains("engine.sample_rate_hz"), "{err}");
        }

        let _ = std::fs::remove_dir_all(dir);
    }

    // -- abras-profile/2 conformance fixtures ---------------------------------

    /// Every `.json` fixture the conformance suite must account for; the
    /// directory-listing test fails when a fixture has no expected verdict.
    const CONFORMANCE_DOCS: &[&str] = &[
        "gui_default.json",
        "plus_room.json",
        "refuse_hash_mismatch.json",
        "refuse_quality_without_room.json",
        "refuse_schema_v1.json",
        "refuse_unknown_mode.json",
        "three_d_sofa.json",
        "unknown_keys.json",
    ];

    fn conformance_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/profile_conformance")
    }

    fn conformance_apply(name: &str) -> Cli {
        let path = conformance_dir().join(name);
        let mut cli = parse_cli(&["--profile-load", path.to_str().unwrap(), "x.mka"]);
        profile::apply(&mut cli).unwrap_or_else(|e| panic!("{name}: {e}"));
        cli
    }

    fn conformance_err(name: &str) -> String {
        let path = conformance_dir().join(name);
        let mut cli = parse_cli(&["--profile-load", path.to_str().unwrap(), "x.mka"]);
        profile::apply(&mut cli).unwrap_err()
    }

    fn json_at(path: &Path) -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    /// Drop the two fields the freeze says a round-trip may rewrite.
    fn conformance_stable(mut doc: serde_json::Value) -> serde_json::Value {
        if let Some(obj) = doc.as_object_mut() {
            obj.remove("created_unix_s");
            if let Some(build) = obj
                .get_mut("build")
                .and_then(serde_json::Value::as_object_mut)
            {
                build.remove("abras_version");
            }
        }
        doc
    }

    #[test]
    fn profile_conformance_directory_has_exactly_the_expected_documents() {
        let mut found: Vec<String> = std::fs::read_dir(conformance_dir())
            .expect("the conformance fixture directory exists")
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".json"))
            .collect();
        found.sort();
        let mut expected: Vec<String> = CONFORMANCE_DOCS.iter().map(|s| s.to_string()).collect();
        expected.sort();
        assert_eq!(found, expected, "a fixture without an expected verdict");
    }

    #[test]
    fn profile_conformance_loads_keep_their_expected_verdicts() {
        // gui_default: Plus defaults; no stated rate means native.
        let cli = conformance_apply("gui_default.json");
        assert_eq!(cli.mode, RendererMode::Plus);
        assert_eq!(cli.rate, None, "an absent rate must not enable resampling");
        assert_eq!(cli.plus_profile, PlusProfile::Pure);
        assert_eq!(cli.plus_width, Some(1.0));
        assert_eq!(
            cli.profile_ignored,
            vec![
                "build.cuda".to_string(),
                "build.git_commit".to_string(),
                "build.target".to_string(),
                "created_unix_s".to_string(),
                "name".to_string()
            ],
            "provenance is counted, not applied"
        );
        assert!(!cli.render_cfg().unwrap().resample.enable);

        // plus_room: rooms are legal in Plus; room.* is the source of truth.
        let cli = conformance_apply("plus_room.json");
        assert_eq!(cli.mode, RendererMode::Plus);
        assert_eq!(cli.room, RoomChoice::Shoebox(ShoeboxPreset::WigmoreHall));
        assert_eq!(cli.room_quality, RoomQuality::Production);
        assert_eq!(cli.plus_profile, PlusProfile::Studio);
        assert_eq!(cli.plus_width, Some(1.1));
        assert_eq!(cli.plus_externalize, Some(0.5));

        // three_d_sofa: 3d is Plus plus its one measured head; the relative
        // asset path resolves against the sidecar's own directory.
        let cli = conformance_apply("three_d_sofa.json");
        assert_eq!(cli.mode, RendererMode::Plus);
        assert_eq!(
            cli.sofa.as_deref(),
            Some(conformance_dir().join("head.sofa").as_path())
        );
        assert_eq!(cli.sofa_itd_radius_mm, Some(88.0));
        assert!(cli.masked_magls);

        // unknown_keys: counted once, never applied.
        let cli = conformance_apply("unknown_keys.json");
        assert_eq!(
            cli.profile_ignored,
            vec![
                "engine.future_knob".to_string(),
                "future_section".to_string()
            ]
        );
    }

    #[test]
    fn profile_conformance_refusals_name_the_file_and_the_found_value() {
        for (name, fragments) in [
            (
                "refuse_unknown_mode.json",
                vec!["unknown engine mode `atmos`"],
            ),
            (
                "refuse_hash_mismatch.json",
                vec![
                    "head.sofa",
                    "expected sha256 0000000000000000000000000000000000000000000000000000000000000000",
                    "actual 4283ae284dbb847594d36045206d710c61f9560dfe519f042b6af93841fe4394",
                ],
            ),
            (
                "refuse_schema_v1.json",
                vec!["abras-profile/1", "abras-profile/2"],
            ),
            (
                "refuse_quality_without_room.json",
                vec!["quality `production` needs a room", "RoomQualityNeedsRoom"],
            ),
        ] {
            let path = conformance_dir().join(name);
            let file = path.display().to_string();
            let err = conformance_err(name);
            assert!(
                err.contains(file.as_str()),
                "{name}: the refusal must name the file: {err}"
            );
            for fragment in fragments {
                assert!(err.contains(fragment), "{name}: `{fragment}` not in: {err}");
            }
        }
    }

    #[test]
    fn profile_conformance_save_round_trips_are_stable() {
        let dir = profile_tmp_dir("conformance-save");
        for name in ["gui_default.json", "plus_room.json", "three_d_sofa.json"] {
            let cli = conformance_apply(name);
            let first = dir.join(format!("{name}.1.json"));
            profile::save(&cli, &first).unwrap();
            let doc1 = json_at(&first);

            let mut reloaded = parse_cli(&["--profile-load", first.to_str().unwrap(), "x.mka"]);
            profile::apply(&mut reloaded).unwrap();
            let second = dir.join(format!("{name}.2.json"));
            profile::save(&reloaded, &second).unwrap();
            let doc2 = json_at(&second);

            assert_eq!(
                conformance_stable(doc1.clone()),
                conformance_stable(doc2),
                "{name}: load → save → load → save must be stable"
            );

            match name {
                "gui_default.json" => {
                    assert_eq!(doc1["engine"]["mode"], "plus");
                    assert!(
                        doc1["engine"].get("sample_rate_hz").is_none(),
                        "an absent rate must not be written: {}",
                        doc1["engine"]
                    );
                    assert_eq!(doc1["engine"]["plus_cfg"]["profile"], "pure");
                    assert_eq!(doc1["engine"]["plus_cfg"]["width"], 1.0);
                }
                "plus_room.json" => {
                    assert_eq!(doc1["room"]["preset"], "wigmore");
                    assert_eq!(doc1["room"]["quality"], "production");
                    assert_eq!(doc1["room"]["source"], "preset");
                    assert_eq!(doc1["engine"]["plus_cfg"]["width"], 1.1);
                    assert_eq!(doc1["engine"]["plus_cfg"]["externalize"], 0.5);
                    assert_eq!(doc1["engine"]["plus_cfg"]["room_preset"], "anechoic");
                    assert_eq!(doc1["engine"]["plus_cfg"]["room_quality"], "preview");
                }
                "three_d_sofa.json" => {
                    assert_eq!(doc1["engine"]["mode"], "3d");
                    assert_eq!(doc1["head"]["source"], "sofa");
                    assert_eq!(
                        doc1["head"]["sofa"]["sha256"],
                        "4283ae284dbb847594d36045206d710c61f9560dfe519f042b6af93841fe4394"
                    );
                    assert!(doc1["engine"]["plus_cfg"]["sofa"].is_null());
                }
                _ => {}
            }
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The hoa7-bus sidecar is written next to the WAV by temp+rename: a
    /// concurrent reader must only ever see no file or the complete document,
    /// never a half-written one, and no `.tmp-` staging file may remain.
    /// `ABRAS_SABOTAGE_SPATIAL_SIDECAR_INPLACE=1` writes in place with a 250 ms
    /// pause between halves, which this test must catch.
    #[test]
    fn sidecar_writes_are_atomic_under_concurrent_reads() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("abras_cli_sidecar_{}_{unique}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("program.bridge.hoa7-bus.oamd.json");
        let objects: Vec<String> = (0..2000).map(|i| format!("object-{i}")).collect();
        let payload = serde_json::json!({"mode": "hoa7-bus", "objects": objects}).to_string();
        assert!(
            payload.len() > 8192,
            "the payload must be worth half-writing"
        );

        let writer_path = path.clone();
        let writer_text = payload.clone();
        let writer = std::thread::spawn(move || write_sidecar_atomic(&writer_path, &writer_text));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut partial = None;
        while std::time::Instant::now() < deadline {
            if path.exists() {
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                match serde_json::from_str::<serde_json::Value>(&text) {
                    Ok(value) => {
                        if value["objects"].as_array().map(Vec::len) != Some(2000) {
                            partial = Some(format!("complete but wrong: {text}"));
                        }
                    }
                    Err(e) => {
                        partial = Some(format!(
                            "a sidecar must never be readable half-written: {e}: {text:.80}"
                        ));
                        break;
                    }
                }
            }
            if writer.is_finished() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        writer
            .join()
            .expect("the sidecar writer thread panicked")
            .expect("write the sidecar");
        if let Some(detail) = partial {
            let _ = std::fs::remove_dir_all(&dir);
            panic!("{detail}");
        }
        let final_text = std::fs::read_to_string(&path).expect("read the final sidecar");
        assert_eq!(
            final_text, payload,
            "the sidecar must be exactly the payload"
        );
        let leftovers: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name != "program.bridge.hoa7-bus.oamd.json")
            .collect();
        assert!(
            leftovers.is_empty(),
            "temp+rename left staging files behind: {leftovers:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    trait StrErr {
        fn is_str_err(&self) -> bool;
    }
    impl<T, E: std::fmt::Debug> StrErr for Result<T, E> {
        fn is_str_err(&self) -> bool {
            self.is_err()
        }
    }

    // -----------------------------------------------------------------
    // `--hptf-bake`
    // -----------------------------------------------------------------

    /// A synthetic measured set: every direction and receiver carries the same
    /// 512-sample decaying impulse, a ~15 dB diffuse-field tilt against a flat
    /// target. Same fixture shape as the `sofa.rs` Regime-2 bake tests.
    fn hptf_shelf_sofa() -> SimpleFreeFieldHrir {
        use abras_core::sofa::{PositionMetadata, SofaMetadata};
        let azimuths = [-180.0_f64, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0];
        let m = azimuths.len();
        let r = 2;
        // Power of two on purpose: `normalize_sofa_to_kb5000_bridge` filters in
        // the frequency domain and keeps `n` samples, so the zero-phase tail is
        // only fully retained (and the ±3.5 dB clamp exact) when n is the FFT
        // length `dtf_fft_len(n) == n`.
        let n = 1024;
        let mut hrir = [0.0_f64; 512];
        let mut p = 1.0_f64;
        for x in &mut hrir {
            *x = p;
            p *= 0.9;
        }
        let mut ir = vec![0.0_f64; m * r * n];
        for mi in 0..m {
            for ri in 0..r {
                let start = (mi * r + ri) * n;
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
            source_position: azimuths.iter().map(|az| [*az, 0.0, 1.0]).collect(),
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

    #[test]
    fn hptf_bake_writes_the_corrected_set_sidecar_and_ab_artifacts() {
        use abras_core::sofa::{diffuse_field_umin_db, read_sofa_file, write_sofa_file};
        let dir = std::env::temp_dir().join(format!("abras-hptf-bake-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let input = dir.join("head.sofa");
        let set = hptf_shelf_sofa();
        write_sofa_file(&input, &set).expect("write the input SOFA");
        let target = dir.join("df.csv");
        std::fs::write(&target, "# flat diffuse-field target\n20,0\n20000,0\n")
            .expect("write the target curve");
        // Manual end-to-end hook (the `ABRAS_BEM_SOFA_DUMP_PATH` pattern): keep
        // the synthetic pair somewhere the built binary can bake it.
        if let Some(dump) = std::env::var_os("ABRAS_HPTF_BAKE_DUMP_DIR") {
            let dump = PathBuf::from(dump);
            std::fs::create_dir_all(&dump).expect("create the dump directory");
            std::fs::copy(&input, dump.join("head.sofa")).expect("dump the input SOFA");
            std::fs::copy(&target, dump.join("df.csv")).expect("dump the target curve");
        }
        let ab_dir = dir.join("ab");

        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            input.to_str().expect("utf-8 path"),
            "--df-target",
            target.to_str().expect("utf-8 path"),
            "--fec-prior",
            "open",
            "--hptf-ab-dir",
            ab_dir.to_str().expect("utf-8 path"),
        ])
        .expect("--hptf-bake command line must parse");

        let export = bake_hptf_action(&cli).expect("the bake must run");
        let cfg = hptf_bake_config(&cli).expect("config");
        assert!(export.report.enabled, "the bake must report itself on");
        assert!(export.sofa.is_file() && export.sidecar.is_file());

        // The written set is the core bake bit-exactly (H4a: the core owns the
        // preamp fold), and the core bake is the unity convolution times the
        // preamp scalar applied exactly once.
        let written = read_sofa_file(&export.sofa).expect("read the baked SOFA back");
        let (core_out, report) = bake_hptf_pair(&set, &cfg).expect("in-memory bake");
        assert_eq!(written.n, set.n + cfg.ir.n_taps - 1);
        assert_ne!(written.ir, set.ir, "the bake must change the set");
        assert_eq!(
            written.ir, core_out.ir,
            "the written file must be the core bake bit-exactly"
        );
        assert_ne!(report.preamp_db, 0.0, "the fixture must exercise the fold");
        let unity = unity_gain_set(&set, &report).expect("pre-fold reconstruction");
        let gain = 10.0_f64.powf(report.preamp_db / 20.0);
        for (i, (folded, pre)) in core_out.ir.iter().zip(unity.ir.iter()).enumerate() {
            assert_eq!(
                folded,
                &(pre * gain),
                "sample {i}: the core output must carry the preamp exactly once"
            );
        }

        // The sidecar carries the report, the resolved config and the hashes.
        let sidecar_text = std::fs::read_to_string(&export.sidecar).expect("read the sidecar");
        let sidecar: serde_json::Value = serde_json::from_str(&sidecar_text).expect("sidecar JSON");
        assert_eq!(sidecar["schema"], "abras-hptf-bake/1");
        // R2-12 spelling: paths under the sidecar directory are recorded
        // sidecar-relative, never absolute.
        assert_eq!(sidecar["input"]["path"], "head.sofa");
        assert_eq!(sidecar["output"]["path"], "head.hptf.sofa");
        assert_eq!(sidecar["target"]["path"], "df.csv");
        assert_eq!(sidecar["ab"][2]["path"], "ab/regime2.sofa");
        assert_eq!(sidecar["report"]["enabled"], true);
        assert_eq!(
            sidecar["report"]["fit_iterations"].as_u64(),
            Some(report.fit_iterations as u64)
        );
        assert_eq!(
            sidecar["report"]["correction_db"]
                .as_array()
                .expect("correction grid")
                .len(),
            report.correction_db.len()
        );
        assert_eq!(
            sidecar["report"]["preamp_db"].as_f64().expect("preamp"),
            report.preamp_db
        );
        assert_eq!(sidecar["report"]["preamp_folded_in_file"], true);
        assert_eq!(sidecar["config"]["fec_prior"], "open");
        assert_eq!(
            sidecar["config"]["fec_uncertainty"], true,
            "the default --fec-uncertainty auto must keep the H1 gate on"
        );
        assert_eq!(sidecar["config"]["regularize"], "auto");
        assert_eq!(sidecar["config"]["canal_gain_db"], 0.0);
        assert_eq!(
            sidecar["input"]["sha256"],
            sha256_file(&input).expect("hash the input")
        );
        assert_eq!(
            sidecar["output"]["sha256"],
            sha256_file(&export.sofa).expect("hash the output")
        );

        // A/B acceptance: the bridge moves each band by at most the clamp, the
        // Regime-2 bake lands closer to the target than the bridge, and the
        // identity set is measurably off it.
        let ab = export
            .ab
            .as_ref()
            .expect("--hptf-ab-dir asked for A/B sets");
        assert_eq!(ab.len(), 3);
        for name in ["identity", "bridge", "regime2"] {
            assert!(ab_dir.join(format!("{name}.sofa")).is_file(), "{name}.sofa");
        }
        let err = |name: &str| {
            ab.iter()
                .find(|a| a.name == name)
                .expect("artifact")
                .df_mean_abs_error_db
        };
        let (identity_err, bridge_err, regime2_err) =
            (err("identity"), err("bridge"), err("regime2"));
        assert!(
            identity_err > 2.0,
            "the synthetic set is not tilted enough: {identity_err} dB"
        );
        assert!(
            regime2_err < bridge_err,
            "Regime-2 {regime2_err} dB must beat the bridge {bridge_err} dB"
        );
        assert!(
            regime2_err < 0.5 * identity_err,
            "Regime-2 {regime2_err} dB must be well below identity {identity_err} dB"
        );
        let identity = read_sofa_file(&ab_dir.join("identity.sofa")).expect("identity set");
        let bridge = read_sofa_file(&ab_dir.join("bridge.sofa")).expect("bridge set");
        let regime2_art = read_sofa_file(&ab_dir.join("regime2.sofa")).expect("regime2 set");
        assert_eq!(
            regime2_art.ir, unity.ir,
            "the A/B regime2 artifact must be the pre-fold bake bit-exactly"
        );
        let br_df = diffuse_field_umin_db(&bridge).expect("bridge diffuse field");
        let mut max_bridge_dev = 0.0_f64;
        for row in &br_df.df_db {
            for (k, &f) in br_df.f_hz.iter().enumerate() {
                if !(100.0..=10_000.0).contains(&f) {
                    continue;
                }
                let target = abras_core::sofa::regime2_target_db(
                    &cfg.base_target_df_db,
                    cfg.fec,
                    identity.sampling_rate_hz,
                    f,
                )
                .expect("target");
                max_bridge_dev = max_bridge_dev.max((row[k] - target).abs());
            }
        }
        assert!(
            bridge_err <= abras_core::sofa::KB5000_BRIDGE_CLAMP_DB + 1e-6,
            "bridge mean error {bridge_err} dB is above the ±{} dB clamp",
            abras_core::sofa::KB5000_BRIDGE_CLAMP_DB
        );
        assert!(
            max_bridge_dev <= abras_core::sofa::KB5000_BRIDGE_CLAMP_DB + 1e-6,
            "the bridge left a band {max_bridge_dev} dB off target, above the ±{} dB clamp",
            abras_core::sofa::KB5000_BRIDGE_CLAMP_DB
        );
        eprintln!(
            "hptf bake: preamp {:+.2} dB; DF mean error identity {identity_err:.2} / \
             bridge {bridge_err:.2} / regime2 {regime2_err:.2} dB",
            report.preamp_db
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn target_preset_flat_bakes_an_embedded_unity_curve() {
        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--target-preset",
            "flat",
        ])
        .expect("flat preset command line");
        let cfg = hptf_bake_config(&cli).expect("flat config");
        assert!(
            cfg.base_target_df_db.len() >= 400,
            "the parameterized target must be sampled on the dense QP grid, got {} knots",
            cfg.base_target_df_db.len()
        );
        assert_eq!(cfg.base_target_df_db.first().map(|k| k.0), Some(20.0));
        assert_eq!(cfg.base_target_df_db.last().map(|k| k.0), Some(20_000.0));
        assert!(
            cfg.base_target_df_db
                .iter()
                .all(|&(_, db)| db.abs() < 1e-12),
            "the flat recipe must evaluate to 0 dB everywhere"
        );
    }

    #[test]
    fn target_family_spatial_reaches_the_bake_target() {
        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--target-preset",
            "flat",
            "--target-family",
            "spatial",
        ])
        .expect("spatial family command line");
        let cfg = hptf_bake_config(&cli).expect("spatial config");
        let want_20 = -(20.0f64 / 1_000.0).log2();
        assert!(
            (cfg.base_target_df_db[0].1 - want_20).abs() < 1e-9,
            "20 Hz spatial target {} dB, expected {want_20}",
            cfg.base_target_df_db[0].1
        );
    }

    #[test]
    fn external_target_preset_requires_and_uses_the_operators_baseline() {
        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--target-preset",
            "kb5000-7",
        ])
        .expect("kb5000-7 command line");
        let err = hptf_bake_config(&cli).expect_err("the published curve is user data");
        assert!(
            err.contains("kb5000_7.csv"),
            "the error must name the expected baseline file: {err}"
        );

        let dir = std::env::temp_dir().join(format!("abras-target-preset-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = dir.join("kb5000_7.csv");
        std::fs::write(&base, "20,0\n1000,0\n20000,0\n").expect("baseline");
        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--target-preset",
            "KB5000_7",
            "--target-base",
            base.to_str().expect("utf-8 path"),
        ])
        .expect("alias command line");
        let cfg = hptf_bake_config(&cli).expect("kb5000-7 config");
        assert!(
            cfg.base_target_df_db
                .iter()
                .all(|&(_, db)| db.abs() < 1e-12),
            "the KB5000_7 recipe's constants are all zero over a flat baseline"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn beta_2024_preset_applies_its_published_shelves() {
        let dir = std::env::temp_dir().join(format!("abras-beta-2024-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = dir.join("bk5128_df.csv");
        std::fs::write(&base, "20,0\n20000,0\n").expect("baseline");
        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--target-preset",
            "beta-2024",
            "--target-base",
            base.to_str().expect("utf-8 path"),
        ])
        .expect("beta-2024 command line");
        let cfg = hptf_bake_config(&cli).expect("beta-2024 config");
        // The 2.5 kHz ear-gain shelf still contributes -8.96e-5 dB at 20 Hz.
        let m20 = (20.0f64 / 2500.0).powi(2);
        let want_20 = 6.4 / (1.0 + (20.0f64 / 105.0).powi(2)) - 1.4 * (m20 / (1.0 + m20));
        assert!(
            (cfg.base_target_df_db[0].1 - want_20).abs() < 1e-9,
            "20 Hz shelf {} dB, expected {want_20}",
            cfg.base_target_df_db[0].1
        );
        let at_10k = cfg
            .base_target_df_db
            .iter()
            .min_by(|a, b| (a.0 - 10_000.0).abs().total_cmp(&(b.0 - 10_000.0).abs()))
            .expect("a 10 kHz knot");
        let want_10k = 6.4 / (1.0 + (10_000.0f64 / 105.0).powi(2)) - 1.4 * (16.0 / 17.0);
        assert!(
            (at_10k.1 - want_10k).abs() < 0.01,
            "10 kHz trim {} dB, expected about {want_10k}",
            at_10k.1
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_target_trims_override_the_recipe_zero_included() {
        let dir = std::env::temp_dir().join(format!("abras-target-trims-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = dir.join("df.csv");
        std::fs::write(&base, "20,0\n20000,0\n").expect("baseline");
        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--target-preset",
            "beta-2024",
            "--target-base",
            base.to_str().expect("utf-8 path"),
            "--target-bass",
            "0",
            "--target-mid",
            "0",
        ])
        .expect("trim override command line");
        let cfg = hptf_bake_config(&cli).expect("override config");
        assert!(
            cfg.base_target_df_db
                .iter()
                .all(|&(_, db)| db.abs() < 1e-12),
            "explicit 0.0 trims must remove the recipe's published shelves"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn peq_flags_require_a_bake_and_range_check_the_band_count() {
        assert!(
            Cli::try_parse_from(["abras", "--peq-out", "preset.txt"]).is_err(),
            "--peq-out must not be accepted outside --hptf-bake"
        );
        for bands in ["0", "33"] {
            assert!(
                Cli::try_parse_from([
                    "abras",
                    "--hptf-bake",
                    "--sofa",
                    "head.sofa",
                    "--target-preset",
                    "flat",
                    "--peq-bands",
                    bands,
                ])
                .is_err(),
                "--peq-bands {bands} must be refused"
            );
        }
        assert!(
            Cli::try_parse_from([
                "abras",
                "--hptf-bake",
                "--sofa",
                "head.sofa",
                "--target-preset",
                "flat",
                "--peq-bands",
                "8",
            ])
            .is_ok()
        );
    }

    #[test]
    fn peq_export_writes_apo_and_parallel_iir_for_the_baked_correction() {
        use abras_core::sofa::write_sofa_file;
        let dir = std::env::temp_dir().join(format!("abras-peq-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let input = dir.join("head.sofa");
        write_sofa_file(&input, &hptf_shelf_sofa()).expect("write the input SOFA");
        let apo = dir.join("correction.txt");
        let bank = dir.join("correction_bank.txt");
        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            input.to_str().expect("utf-8 path"),
            "--target-preset",
            "flat",
            "--peq-out",
            apo.to_str().expect("utf-8 path"),
            "--peq-bank-out",
            bank.to_str().expect("utf-8 path"),
            "--peq-bands",
            "4",
        ])
        .expect("PEQ export command line");

        let export = bake_hptf_action(&cli).expect("bake with PEQ export");
        let peq = export.peq.expect("PEQ artifact");
        assert_eq!(peq.bands, 4);
        assert_eq!(peq.apo.as_deref(), Some(apo.as_path()));
        assert_eq!(peq.bank.as_deref(), Some(bank.as_path()));

        let text = std::fs::read_to_string(&apo).expect("read the APO preset");
        assert_eq!(
            text.lines().filter(|l| l.starts_with("Filter ")).count(),
            4,
            "one IIR block per requested band"
        );
        assert!(text.contains("If: sampleRate == 48000"));
        assert!(text.contains("EndIf:"));
        assert!(
            !text.contains(" ON PK "),
            "the APO preset must export exact IIR coefficients, not PK parameters"
        );
        assert!(
            text.lines()
                .any(|l| l.starts_with("Preamp: ") && l.ends_with(" dB")),
            "the preset needs its guarded preamp"
        );
        assert!(peq.preamp_db <= 0.0, "preamp {} dB", peq.preamp_db);

        let bank_text = std::fs::read_to_string(&bank).expect("read the parallel IIR");
        assert!(bank_text.contains("d0:"));
        assert!(
            bank_text.contains("Section 32:"),
            "the Bank export must carry all 32 fixed-pole sections"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hptf_bake_disabled_is_a_bit_identical_clone() {
        let set = hptf_shelf_sofa();
        let mut cfg = Regime2Config::new(vec![(20.0, 0.0), (20_000.0, 0.0)]);
        cfg.enabled = false;
        let (out, report) = bake_hptf_pair(&set, &cfg).expect("disabled bake");
        assert!(!report.enabled);
        assert_eq!(out.ir, set.ir, "the knob-off path must be bit-identical");
        assert_eq!(out.n, set.n);
        assert!(report.correction_ir.is_empty());
    }

    #[test]
    fn hptf_bake_requires_a_measured_set_and_a_target() {
        let cli = Cli::try_parse_from(["abras", "--hptf-bake", "--sofa", "head.sofa"])
            .expect("--hptf-bake parses; the target is validated after parse");
        let err =
            validate_hptf_bake(&cli).expect_err("--hptf-bake without a target must not validate");
        assert!(
            err.contains("--df-target") && err.contains("--target-preset"),
            "{err}"
        );

        let err = Cli::try_parse_from(["abras", "--df-target", "df.csv", "x.mka"])
            .expect_err("--df-target without --hptf-bake must not parse");
        assert!(err.to_string().contains("--hptf-bake"), "{err}");

        let cli = Cli::try_parse_from(["abras", "--hptf-bake", "--df-target", "df.csv", "x.mka"])
            .expect("a bake needs no input file");
        let err = validate_hptf_bake(&cli).expect_err("--hptf-bake without --sofa");
        assert!(err.contains("--sofa"), "{err}");

        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--df-target",
            "df.csv",
            "--head-mesh",
            "head.obj",
        ])
        .expect("parse");
        let err = validate_hptf_bake(&cli).expect_err("--hptf-bake with --head-mesh");
        assert!(err.contains("--head-mesh"), "{err}");

        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--df-target",
            "df.csv",
            "--fec-prior",
            "iem",
        ])
        .expect("parse iem prior");
        assert_eq!(
            cli.fec_prior,
            FecPrior::Iem711(Iem711Params::default()),
            "--fec-prior iem must select the 711-coupler prior"
        );
    }

    #[test]
    fn hptf_bake_fec_uncertainty_flag_clears_the_core_gate() {
        use abras_core::sofa::write_sofa_file;
        let dir = std::env::temp_dir().join(format!("abras-hptf-fec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let input = dir.join("head.sofa");
        write_sofa_file(&input, &hptf_shelf_sofa()).expect("write the input SOFA");
        let target = dir.join("df.csv");
        // A rising target asks for a real correction in the band where the
        // closed-back `σ_fec` is non-zero (2-16 kHz), so the gate must act.
        std::fs::write(&target, "20,0\n20000,6\n").expect("write the target curve");
        let parse = |policy: &str| {
            Cli::try_parse_from([
                "abras",
                "--hptf-bake",
                "--sofa",
                input.to_str().expect("utf-8 path"),
                "--df-target",
                target.to_str().expect("utf-8 path"),
                "--fec-prior",
                "closed",
                "--fec-uncertainty",
                policy,
            ])
            .expect("--hptf-bake command line must parse")
        };

        // Prior class and uncertainty policy are separate concepts: the flag
        // maps onto `Regime2Config.fec_uncertainty` only.
        let auto = parse("auto");
        assert_eq!(auto.fec_uncertainty, FecUncertaintyArg::Auto);
        let auto_cfg = hptf_bake_config(&auto).expect("auto config");
        assert!(auto_cfg.fec_uncertainty, "auto must leave the H1 gate on");
        let off = parse("off");
        assert_eq!(off.fec_uncertainty, FecUncertaintyArg::Off);
        let off_cfg = hptf_bake_config(&off).expect("off config");
        assert!(!off_cfg.fec_uncertainty, "off must clear the H1 gate");

        // The difference must reach the bake, not just the field: with the
        // closed-back prior `σ_fec` peaks at 1.5 dB near 7 kHz, so the gated
        // and ungated weighted fits cannot be identical. If the CLI ignored
        // the flag (or the gate ignored the config), the difference is 0 and
        // this assertion goes red.
        let (_, on_report) = bake_hptf_pair(&hptf_shelf_sofa(), &auto_cfg).expect("auto bake");
        let (_, off_report) = bake_hptf_pair(&hptf_shelf_sofa(), &off_cfg).expect("off bake");
        let (mut worst, mut worst_f) = (0.0_f64, 0.0_f64);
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
        }
        eprintln!("fec uncertainty off: correction differs by {worst:.3} dB at {worst_f:.0} Hz");
        assert!(
            worst > 1e-6,
            "fec_uncertainty must change the baked correction; largest difference {worst:.6} dB"
        );

        // End to end: the action bakes with the cleared gate and the sidecar
        // records it, so a later reader cannot mistake off for auto.
        let export = bake_hptf_action(&off).expect("the off bake must run");
        let sidecar: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&export.sidecar).expect("sidecar"))
                .expect("sidecar JSON");
        assert_eq!(sidecar["config"]["fec_uncertainty"], false);
        assert_eq!(sidecar["config"]["fec_prior"], "closed");

        // The flag is bake-only and its vocabulary is closed.
        let err = Cli::try_parse_from(["abras", "--fec-uncertainty", "off", "x.mka"])
            .expect_err("--fec-uncertainty without --hptf-bake must not parse");
        assert!(err.to_string().contains("--hptf-bake"), "{err}");
        let err = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--df-target",
            "df.csv",
            "--fec-uncertainty",
            "sometimes",
        ])
        .expect_err("an unknown uncertainty policy must not parse");
        assert!(err.to_string().contains("possible values"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hptf_bake_regularize_and_canal_flags_reach_the_config_and_bake() {
        use abras_core::sofa::write_sofa_file;
        let dir = std::env::temp_dir().join(format!("abras-hptf-knobs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let input = dir.join("head.sofa");
        write_sofa_file(&input, &hptf_shelf_sofa()).expect("write the input SOFA");
        let target = dir.join("df.csv");
        std::fs::write(&target, "20,0\n20000,6\n").expect("write the target curve");
        let parse = |extra: &[&str]| {
            let mut args = vec![
                "abras",
                "--hptf-bake",
                "--sofa",
                input.to_str().expect("utf-8 path"),
                "--df-target",
                target.to_str().expect("utf-8 path"),
                "--fec-prior",
                "closed",
            ];
            args.extend_from_slice(extra);
            Cli::try_parse_from(args).expect("--hptf-bake command line must parse")
        };

        // Defaults: Auto knee and the exact-skip 0 dB canal gain.
        let base = parse(&[]);
        assert_eq!(base.regularize, RegularizeArg::Auto);
        assert_eq!(base.canal_gain_db.to_bits(), 0.0_f64.to_bits());
        let base_cfg = hptf_bake_config(&base).expect("base config");
        assert_eq!(base_cfg.regularize, RegularizeMode::Auto);
        assert_eq!(base_cfg.canal_gain_db.to_bits(), 0.0_f64.to_bits());
        let (base_out, base_report) =
            bake_hptf_pair(&hptf_shelf_sofa(), &base_cfg).expect("base bake");
        assert_eq!(
            base_report.canal_gain_db.to_bits(),
            0.0_f64.to_bits(),
            "the 0 dB default must take the exact-skip path"
        );

        // An explicit 0 dB is the same exact skip, bit for bit.
        let zero = parse(&["--canal-gain-db", "0"]);
        let zero_cfg = hptf_bake_config(&zero).expect("zero config");
        let (zero_out, zero_report) =
            bake_hptf_pair(&hptf_shelf_sofa(), &zero_cfg).expect("zero-canal bake");
        assert_eq!(zero_out.ir, base_out.ir, "0 dB must be bit-identical");
        assert_eq!(zero_report.correction_db, base_report.correction_db);

        // --regularize off / on must reach the config and the bake.
        let off = parse(&["--regularize", "off"]);
        assert_eq!(off.regularize, RegularizeArg::Off);
        let off_cfg = hptf_bake_config(&off).expect("off config");
        assert_eq!(off_cfg.regularize, RegularizeMode::Off);
        let (off_out, off_report) = bake_hptf_pair(&hptf_shelf_sofa(), &off_cfg).expect("off bake");
        assert!(
            off_report.knee_db.is_infinite(),
            "off is the lambda = infinity end, got {} dB",
            off_report.knee_db
        );
        assert_ne!(
            off_out.ir, base_out.ir,
            "--regularize off must change the bake"
        );
        let on = parse(&["--regularize", "on"]);
        assert_eq!(on.regularize, RegularizeArg::On);
        let on_cfg = hptf_bake_config(&on).expect("on config");
        assert_eq!(on_cfg.regularize, RegularizeMode::On);
        let (on_out, on_report) = bake_hptf_pair(&hptf_shelf_sofa(), &on_cfg).expect("on bake");
        assert_eq!(
            on_report.knee_db.to_bits(),
            3.0_f64.to_bits(),
            "on must pin the fixed 3.0 dB floor knee"
        );
        assert_ne!(on_out.ir, off_out.ir, "on and off must not bake alike");
        eprintln!(
            "regularize knees: auto {:.3} dB, on {:.3} dB, off {:.3} dB",
            base_report.knee_db, on_report.knee_db, off_report.knee_db
        );

        // --canal-gain-db 3 must reach the config, the report and the bake.
        let boosted = parse(&["--canal-gain-db", "3"]);
        assert_eq!(boosted.canal_gain_db, 3.0);
        let boosted_cfg = hptf_bake_config(&boosted).expect("boosted config");
        assert_eq!(boosted_cfg.canal_gain_db, 3.0);
        let (boosted_out, boosted_report) =
            bake_hptf_pair(&hptf_shelf_sofa(), &boosted_cfg).expect("boosted bake");
        assert_eq!(boosted_report.canal_gain_db.to_bits(), 3.0_f64.to_bits());
        assert_ne!(
            boosted_out.ir, base_out.ir,
            "--canal-gain-db 3 must change the bake"
        );
        assert_ne!(boosted_report.correction_db, base_report.correction_db);

        // End to end: both knobs are recorded in the sidecar.
        let cli = parse(&["--regularize", "off", "--canal-gain-db", "3"]);
        let export = bake_hptf_action(&cli).expect("the knob bake must run");
        let sidecar: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&export.sidecar).expect("sidecar"))
                .expect("sidecar JSON");
        assert_eq!(sidecar["config"]["regularize"], "off");
        assert_eq!(sidecar["config"]["canal_gain_db"], 3.0);
        assert_eq!(sidecar["report"]["canal_gain_db"], 3.0);

        // Both flags are bake-only with closed vocabularies and finite gains.
        let err = Cli::try_parse_from(["abras", "--regularize", "off", "x.mka"])
            .expect_err("--regularize without --hptf-bake must not parse");
        assert!(err.to_string().contains("--hptf-bake"), "{err}");
        let err = Cli::try_parse_from(["abras", "--canal-gain-db", "3", "x.mka"])
            .expect_err("--canal-gain-db without --hptf-bake must not parse");
        assert!(err.to_string().contains("--hptf-bake"), "{err}");
        let err = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--df-target",
            "df.csv",
            "--regularize",
            "sideways",
        ])
        .expect_err("an unknown knee policy must not parse");
        assert!(err.to_string().contains("possible values"), "{err}");
        for bad in ["nan", "inf", "-inf", "abc"] {
            // The `=` form delivers a leading `-` to the value parser instead
            // of letting clap read it as a flag.
            let flag = format!("--canal-gain-db={bad}");
            let err = Cli::try_parse_from([
                "abras",
                "--hptf-bake",
                "--sofa",
                "head.sofa",
                "--df-target",
                "df.csv",
                flag.as_str(),
            ])
            .expect_err("a bad canal gain must not parse");
            assert!(err.to_string().contains("canal gain"), "{bad}: {err}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// H13/N5: `--target-policy` reaches `Regime2Config.target_policy` and the
    /// bake. `flat` is the default and must stay on the pre-wiring path
    /// (bit-identical); `iso226` must change the fitted correction and be
    /// recorded in the sidecar with the effective, compensated knots.
    #[test]
    fn hptf_bake_target_policy_flag_reaches_the_config_and_bake() {
        use abras_core::sofa::write_sofa_file;
        let dir = std::env::temp_dir().join(format!("abras-hptf-policy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let input = dir.join("head.sofa");
        write_sofa_file(&input, &hptf_shelf_sofa()).expect("write the input SOFA");
        let target = dir.join("df.csv");
        std::fs::write(&target, "20,0\n20000,0\n").expect("write the target curve");
        let parse = |extra: &[&str]| {
            let mut args = vec![
                "abras",
                "--hptf-bake",
                "--sofa",
                input.to_str().expect("utf-8 path"),
                "--df-target",
                target.to_str().expect("utf-8 path"),
                "--fec-prior",
                "open",
            ];
            args.extend_from_slice(extra);
            Cli::try_parse_from(args).expect("--hptf-bake command line must parse")
        };

        // Default: flat, no policy object, so the bake takes the exact
        // pre-wiring path.
        let default = parse(&[]);
        assert_eq!(default.target_policy, TargetPolicyArg::Flat);
        let default_cfg = hptf_bake_config(&default).expect("default config");
        assert!(
            default_cfg.target_policy.is_none(),
            "flat must leave `target_policy` as None"
        );
        let (default_out, default_report) =
            bake_hptf_pair(&hptf_shelf_sofa(), &default_cfg).expect("default bake");

        // An explicit `--target-policy flat` is the same path, bit for bit.
        let flat = parse(&["--target-policy", "flat"]);
        assert_eq!(flat.target_policy, TargetPolicyArg::Flat);
        let flat_cfg = hptf_bake_config(&flat).expect("flat config");
        assert!(flat_cfg.target_policy.is_none());
        let (flat_out, flat_report) =
            bake_hptf_pair(&hptf_shelf_sofa(), &flat_cfg).expect("flat bake");
        assert_eq!(flat_out.ir, default_out.ir, "flat must be bit-identical");
        assert_eq!(flat_report.correction_db, default_report.correction_db);

        // `iso226` reaches the config: flat diffuse-field basis, the default
        // 60 phon playback against an 83 phon reference.
        let iso = parse(&["--target-policy", "iso226"]);
        assert_eq!(iso.target_policy, TargetPolicyArg::Iso226);
        let iso_cfg = hptf_bake_config(&iso).expect("iso226 config");
        let policy = iso_cfg.target_policy.expect("iso226 must set a policy");
        assert_eq!(policy.basis(), TargetBasis::FlatDiffuseField);
        assert_eq!(policy.compensation().playback_phon(), 60.0);
        assert_eq!(policy.compensation().reference_phon(), 83.0);

        // The phon flags reach the policy pair.
        let custom = parse(&[
            "--target-policy",
            "iso226",
            "--iso226-playback-phon",
            "50",
            "--iso226-reference-phon",
            "80",
        ]);
        let custom_cfg = hptf_bake_config(&custom).expect("custom-phon config");
        let custom_policy = custom_cfg.target_policy.expect("custom policy");
        assert_eq!(custom_policy.compensation().playback_phon(), 50.0);
        assert_eq!(custom_policy.compensation().reference_phon(), 80.0);

        // The policy must reach the bake: 60 vs 83 phon moves the 20 Hz
        // target by about +12 dB, so the correction cannot be identical.
        let (iso_out, iso_report) =
            bake_hptf_pair(&hptf_shelf_sofa(), &iso_cfg).expect("iso226 bake");
        let (mut worst, mut worst_f) = (0.0_f64, 0.0_f64);
        for (&f, (&a, &b)) in iso_report.f_hz.iter().zip(
            iso_report
                .correction_db
                .iter()
                .zip(&default_report.correction_db),
        ) {
            let d = (a - b).abs();
            if d > worst {
                worst = d;
                worst_f = f;
            }
        }
        eprintln!("iso226 target policy: correction differs by {worst:.3} dB at {worst_f:.0} Hz");
        assert!(
            worst > 0.5,
            "iso226 must change the baked correction; largest difference {worst:.6} dB"
        );
        assert_ne!(iso_out.ir, default_out.ir, "iso226 must change the SOFA");

        // End to end: the sidecar records the policy and the effective
        // (compensated) knots, so a reader cannot mistake iso226 for flat.
        let iso_export = bake_hptf_action(&iso).expect("the iso226 bake must run");
        let iso_sidecar: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&iso_export.sidecar).expect("sidecar"))
                .expect("sidecar JSON");
        assert_eq!(iso_sidecar["config"]["target_policy"]["kind"], "iso226");
        assert_eq!(
            iso_sidecar["config"]["target_policy"]["basis"],
            "flat-diffuse-field"
        );
        assert_eq!(
            iso_sidecar["config"]["target_policy"]["playback_phon"].as_f64(),
            Some(60.0)
        );
        assert_eq!(
            iso_sidecar["config"]["target_policy"]["reference_phon"].as_f64(),
            Some(83.0)
        );
        let recorded_low = iso_sidecar["target"]["knots"][0][1]
            .as_f64()
            .expect("the 20 Hz effective target knot");
        assert!(
            recorded_low > 3.0,
            "the sidecar must record the compensated target, got {recorded_low} dB"
        );

        let flat_export = bake_hptf_action(&flat).expect("the flat bake must run");
        let flat_sidecar: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&flat_export.sidecar).expect("sidecar"))
                .expect("sidecar JSON");
        assert_eq!(flat_sidecar["config"]["target_policy"]["kind"], "flat");
        assert_eq!(
            flat_sidecar["target"]["knots"][0][1].as_f64(),
            Some(0.0),
            "flat must record the caller's knots unchanged"
        );

        // The flag is bake-only with a closed vocabulary, and an out-of-span
        // phon level is a typed refusal before any file is read.
        let err = Cli::try_parse_from(["abras", "--target-policy", "iso226", "x.mka"])
            .expect_err("--target-policy without --hptf-bake must not parse");
        assert!(err.to_string().contains("--hptf-bake"), "{err}");
        let err = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--df-target",
            "df.csv",
            "--target-policy",
            "loud",
        ])
        .expect_err("an unknown target policy must not parse");
        assert!(err.to_string().contains("possible values"), "{err}");
        let bad = parse(&["--target-policy", "iso226", "--iso226-playback-phon", "10"]);
        let err = hptf_bake_config(&bad).expect_err("10 phon is outside the ISO 226 span");
        assert!(err.contains("phon"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------
    // `--hptf-sweep`
    // -----------------------------------------------------------------

    /// The sweep used by the sweep-verb tests: short enough to keep the suite
    /// quick, long enough that `ir_length`/`fft_size` have room around it.
    fn hptf_sweep_test_spec() -> abras_core::hptf::measurement::SweepSpec {
        abras_core::hptf::measurement::SweepSpec {
            sample_rate: 48_000.0,
            start_hz: 20.0,
            end_hz: 20_000.0,
            duration_s: 0.25,
        }
    }

    /// Write the measurement fixture: a stereo WAV whose channels are the
    /// generated sweep and half of it, i.e. an ideal loopback through a rig
    /// whose right ear is 6 dB down.
    fn write_hptf_sweep_recording(path: &Path) {
        let spec = hptf_sweep_test_spec();
        let sweep = spec.exponential_sweep().expect("generate the sweep");
        let interleaved: Vec<f32> = sweep
            .iter()
            .flat_map(|&left| [left as f32, (0.5 * left) as f32])
            .collect();
        abras_core::wav::write_f32_fact(path, 48_000, 2, &interleaved).expect("write the WAV");
    }

    fn hptf_sweep_test_cli(recording: &Path, extra: &[&str]) -> Cli {
        let recording = recording.to_str().expect("utf-8 path").to_string();
        let mut argv = vec![
            "--hptf-sweep".to_string(),
            recording,
            "--hptf-sweep-start-hz".to_string(),
            "20".to_string(),
            "--hptf-sweep-end-hz".to_string(),
            "20000".to_string(),
            "--hptf-sweep-duration-s".to_string(),
            "0.25".to_string(),
            "--hptf-fft-size".to_string(),
            "16384".to_string(),
            "--hptf-ir-length".to_string(),
            "4096".to_string(),
            "--hptf-pre-roll".to_string(),
            "32".to_string(),
        ];
        argv.extend(extra.iter().map(|s| (*s).to_string()));
        let args: Vec<&str> = std::iter::once("abras")
            .chain(argv.iter().map(String::as_str))
            .collect();
        parse_cli(&args)
    }

    fn hptf_ear_peak(ir: &[f64]) -> (usize, f64) {
        let mut best = (0usize, 0.0f64);
        for (index, value) in ir.iter().enumerate() {
            if value.abs() > best.1.abs() {
                best = (index, *value);
            }
        }
        best
    }

    /// The whole verb, end to end: a synthetic loopback must round-trip to a
    /// loadable SOFA whose per-ear IR is the unit delta the inverse filter
    /// promises, both with a generated sweep and with a captured reference.
    ///
    /// `ABRAS_SABOTAGE_HPTF_SWEEP_DECONV=1` deconvolves with the forward sweep
    /// instead of its inverse, so the peak amplitude assertions go red; unset,
    /// the test is green.
    #[test]
    fn hptf_sweep_round_trips_a_synthetic_measurement() {
        let dir = std::env::temp_dir().join(format!("abras-hptf-sweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let recording = dir.join("rig.wav");
        write_hptf_sweep_recording(&recording);

        let cli = hptf_sweep_test_cli(&recording, &[]);
        let export = hptf_sweep_action(&cli).expect("the synthetic measurement must round-trip");
        assert_eq!(export.sweep_source, "params");
        assert_eq!(export.sweep_samples, 12_000);
        assert_eq!(export.ir_length, 4096);
        assert!(export.sofa.exists(), "the SOFA must be published");
        assert!(export.sidecar.exists(), "the sidecar must be published");

        let set = abras_core::sofa::read_sofa_file(&export.sofa).expect("read the written SOFA");
        assert_eq!(
            (set.m, set.r, set.n),
            (1, 2, 4096),
            "the measured set is one direction, two ears, ir_length taps"
        );
        assert!((set.sampling_rate_hz - 48_000.0).abs() < 1e-9);
        assert_eq!(set.source_position, vec![[0.0, 0.0, 1.0]]);
        let left = set.response(0, 0).expect("left ear").to_vec();
        let right = set.response(0, 1).expect("right ear").to_vec();
        let (left_peak, left_value) = hptf_ear_peak(&left);
        let (right_peak, right_value) = hptf_ear_peak(&right);
        assert_eq!(left_peak, 32, "the IR peak lands after the pre-roll");
        assert_eq!(right_peak, 32);
        assert!(
            (left_value - 1.0).abs() < 1e-6,
            "ideal loopback must recover unit gain, got {left_value}"
        );
        assert!(
            (right_value - 0.5).abs() < 1e-6,
            "the 6 dB-down ear must recover 0.5, got {right_value}"
        );

        let sidecar: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&export.sidecar).expect("read the sidecar"))
                .expect("the sidecar is JSON");
        assert_eq!(sidecar["schema"], "abras-hptf-sweep/1");
        assert_eq!(sidecar["sweep"]["source"], "params");
        assert_eq!(sidecar["input"]["channels"], 2);
        assert_eq!(sidecar["input"]["frames"], 12_000);
        assert_eq!(sidecar["config"]["pre_roll"], 32);
        assert_eq!(sidecar["ears"][0]["receiver"], "left");
        assert_eq!(sidecar["ears"][1]["receiver"], "right");

        // The captured-reference branch: the same sweep written to a WAV seeds
        // the kernel (f32 rounding changes it, so the tolerance is looser than
        // the exact generated-sweep path).
        let reference = dir.join("sweep.wav");
        let sweep = hptf_sweep_test_spec().exponential_sweep().unwrap();
        let sweep_f32: Vec<f32> = sweep.iter().map(|&v| v as f32).collect();
        abras_core::wav::write_f32_fact(&reference, 48_000, 1, &sweep_f32).expect("write ref WAV");
        let cli = hptf_sweep_test_cli(
            &recording,
            &["--hptf-sweep-ref", reference.to_str().unwrap()],
        );
        let export = hptf_sweep_action(&cli).expect("the reference-sweep branch must round-trip");
        assert_eq!(export.sweep_source, "reference");
        let set = abras_core::sofa::read_sofa_file(&export.sofa).expect("read the reference SOFA");
        let (peak, value) = hptf_ear_peak(set.response(0, 0).expect("left ear"));
        assert_eq!(peak, 32);
        assert!(
            (value - 1.0).abs() < 1e-2,
            "the captured reference must still deconvolve to the delta, got {value}"
        );
        let sidecar: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&export.sidecar).expect("read the sidecar"))
                .expect("the sidecar is JSON");
        assert_eq!(sidecar["sweep"]["source"], "reference");
        assert_eq!(
            sidecar["sweep"]["reference"]["path"],
            reference.file_name().unwrap().to_str().unwrap(),
            "the reference is recorded relative to the sidecar"
        );

        // `--hptf-sweep-out` moves both files.
        let out = dir.join("custom.hptf.sofa");
        let cli = hptf_sweep_test_cli(&recording, &["--hptf-sweep-out", out.to_str().unwrap()]);
        let export = hptf_sweep_action(&cli).expect("the custom output path must round-trip");
        assert_eq!(export.sofa, out);
        assert_eq!(export.sidecar, dir.join("custom.hptf.json"));
        assert!(export.sofa.exists() && export.sidecar.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Missing and mismatched inputs are typed refusals, never panics, and the
    /// message names the flag and the file at fault.
    #[test]
    fn hptf_sweep_refuses_missing_and_mismatched_files() {
        let dir =
            std::env::temp_dir().join(format!("abras-hptf-sweep-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");

        let missing = dir.join("absent.wav");
        let cli = hptf_sweep_test_cli(&missing, &[]);
        let err = hptf_sweep_action(&cli).expect_err("a missing measurement must be refused");
        assert!(
            err.contains("--hptf-sweep") && err.contains("cannot open"),
            "{err}"
        );

        let recording = dir.join("rig.wav");
        write_hptf_sweep_recording(&recording);

        // A missing reference sweep fails before any measurement runs.
        let cli = hptf_sweep_test_cli(
            &recording,
            &[
                "--hptf-sweep-ref",
                dir.join("absent-ref.wav").to_str().unwrap(),
            ],
        );
        let err = hptf_sweep_action(&cli).expect_err("a missing reference must be refused");
        assert!(
            err.contains("--hptf-sweep-ref") && err.contains("cannot open"),
            "{err}"
        );

        // A reference at another rate is a mismatch, not a resample.
        let other_rate = dir.join("ref-44k.wav");
        let sweep = hptf_sweep_test_spec().exponential_sweep().unwrap();
        let sweep_f32: Vec<f32> = sweep.iter().map(|&v| v as f32).collect();
        abras_core::wav::write_f32_fact(&other_rate, 44_100, 1, &sweep_f32).expect("write ref");
        let cli = hptf_sweep_test_cli(
            &recording,
            &["--hptf-sweep-ref", other_rate.to_str().unwrap()],
        );
        let err = hptf_sweep_action(&cli).expect_err("a rate mismatch must be refused");
        assert!(err.contains("44100") && err.contains("48000"), "{err}");

        // A reference of the wrong length is refused before the deconvolution.
        let short = dir.join("ref-short.wav");
        abras_core::wav::write_f32_fact(&short, 48_000, 1, &sweep_f32[..6_000])
            .expect("write short ref");
        let cli = hptf_sweep_test_cli(&recording, &["--hptf-sweep-ref", short.to_str().unwrap()]);
        let err = hptf_sweep_action(&cli).expect_err("a length mismatch must be refused");
        assert!(err.contains("6000") && err.contains("12000"), "{err}");

        // A one-channel measurement is not an HpTF set.
        let mono = dir.join("mono.wav");
        abras_core::wav::write_f32_fact(&mono, 48_000, 1, &sweep_f32).expect("write mono");
        let cli = hptf_sweep_test_cli(&mono, &[]);
        let err = hptf_sweep_action(&cli).expect_err("a mono measurement must be refused");
        assert!(err.contains("2 (left and right ear)"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The sabotage switch itself: the good kernel deconvolves the sweep to a
    /// unit delta, the sabotaged one (the forward sweep) does not. The
    /// round-trip test above is the one that must go red under the env switch.
    #[test]
    fn hptf_sweep_sabotage_detunes_the_inverse() {
        use abras_core::hptf::measurement::{SweepSpec, convolve, peak_index};
        let spec = SweepSpec {
            sample_rate: 48_000.0,
            start_hz: 20.0,
            end_hz: 20_000.0,
            duration_s: 0.25,
        };
        let sweep = spec.exponential_sweep().unwrap();
        let good = hptf_sweep_inverse(&spec, None, false).unwrap();
        let bad = hptf_sweep_inverse(&spec, None, true).unwrap();
        let unit = convolve(&sweep, &good).unwrap();
        let unit_peak = peak_index(&unit).unwrap();
        assert!((unit[unit_peak] - 1.0).abs() < 1e-9);
        let detuned = convolve(&sweep, &bad).unwrap();
        let detuned_peak = peak_index(&detuned).unwrap();
        assert!(
            (detuned[detuned_peak] - 1.0).abs() > 0.5,
            "the sabotaged kernel must not deconvolve to a unit delta"
        );
    }

    // -----------------------------------------------------------------
    // `--downstream-eq`
    // -----------------------------------------------------------------

    #[test]
    fn downstream_eq_bridges_the_shelf_set_and_honors_the_clamp() {
        use abras_core::sofa::{read_sofa_file, write_sofa_file};
        let dir = std::env::temp_dir().join(format!("abras-downstream-eq-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let input = dir.join("head.sofa");
        let set = hptf_shelf_sofa();
        write_sofa_file(&input, &set).expect("write the input SOFA");
        let base = dir.join("kb5000_7.csv");
        // A flat operator baseline against the shelf set's diffuse-field tilt
        // forces the regularizer to clamp.
        std::fs::write(
            &base,
            "# operator KB5000_7 diffuse-field baseline\n20,0\n20000,0\n",
        )
        .expect("write the baseline");

        let cli = Cli::try_parse_from([
            "abras",
            "--downstream-eq",
            "kb5000_7",
            "--sofa",
            input.to_str().expect("utf-8 path"),
            "--target-base",
            base.to_str().expect("utf-8 path"),
        ])
        .expect("--downstream-eq command line must parse");

        let export = downstream_eq_action(&cli, "kb5000_7").expect("the bridge must run");
        assert_eq!(export.preset.key, "kb5000-7");
        assert!(export.sofa.is_file() && export.sidecar.is_file());
        assert!(
            export.report.clamped_entries > 0,
            "the flat baseline must clamp against the shelf set"
        );
        assert!(
            export.report.max_abs_requested_db > abras_core::sofa::KB5000_BRIDGE_CLAMP_DB,
            "the fixture must request more than the clamp"
        );
        // SABOTAGE: ABRAS_SABOTAGE_DTF_NO_CLAMP=1 removes the regularizer's
        // clamp; the action then refuses the run and this expect goes red.
        let applied = export.report.max_abs_applied_db;
        assert!(
            applied <= abras_core::sofa::KB5000_BRIDGE_CLAMP_DB + 1e-9,
            "applied {applied} dB exceeds the clamp"
        );
        assert!(
            (applied - abras_core::sofa::KB5000_BRIDGE_CLAMP_DB).abs() < 1e-6,
            "the fixture must exercise the clamp, applied {applied} dB"
        );

        // The written set is the core bridge of the same input and resolved
        // knots, bit-exactly.
        let written = read_sofa_file(&export.sofa).expect("read the bridged SOFA back");
        let spec = downstream_target_knots(&cli, "kb5000_7").expect("resolved target");
        let knots = downstream_knots(&spec);
        let (core_out, _) =
            abras_core::sofa::normalize_sofa_to_kb5000_bridge_with_report(&set, &knots)
                .expect("core bridge");
        assert_ne!(written.ir, set.ir, "the bridge must change the set");
        assert_eq!(
            written.ir, core_out.ir,
            "the written file must be the core bridge bit-exactly"
        );

        // The sidecar carries the recipe, the clamp measurement and hashes.
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&export.sidecar).expect("sidecar"))
                .expect("sidecar JSON");
        assert_eq!(doc["schema"], "abras-downstream-eq/1");
        assert_eq!(doc["target"]["preset"], "kb5000-7");
        assert_eq!(doc["target"]["baseline"]["source"], "operator");
        assert_eq!(
            doc["bridge"]["clamp_db"],
            abras_core::sofa::KB5000_BRIDGE_CLAMP_DB
        );
        assert_eq!(
            doc["bridge"]["clamped_entries"],
            export.report.clamped_entries
        );
        assert_eq!(doc["output"]["sha256"], sha256_file(&export.sofa).unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn downstream_eq_without_a_baseline_is_a_typed_refusal() {
        let cli = Cli::try_parse_from([
            "abras",
            "--downstream-eq",
            "kb5000_7",
            "--sofa",
            "head.sofa",
        ])
        .expect("the refusal is typed, not a parse error");
        let err = downstream_eq_action(&cli, "kb5000_7")
            .err()
            .expect("a recipe without its baseline must be refused");
        assert!(
            err.contains("needs the operator's baseline curve"),
            "the refusal must name the missing curve: {err}"
        );
        assert!(
            err.contains("kb5000_7.csv"),
            "the refusal must name the expected file: {err}"
        );
        assert!(err.contains("--target-base"), "{err}");
    }

    #[test]
    fn downstream_eq_refuses_an_unknown_target_before_reading_the_set() {
        let cli = Cli::try_parse_from([
            "abras",
            "--downstream-eq",
            "nope",
            "--sofa",
            "/does/not/exist.sofa",
        ])
        .expect("parse");
        let err = downstream_eq_action(&cli, "nope")
            .err()
            .expect("an unknown recipe must be refused");
        assert!(err.contains("unknown target preset 'nope'"), "{err}");
        assert!(err.contains("kb5000-7"), "{err}");
        assert!(
            !err.contains("cannot read SOFA"),
            "the target must be resolved before the set is read: {err}"
        );
    }

    #[test]
    fn downstream_eq_is_one_action_and_target_base_needs_an_action() {
        let err = Cli::try_parse_from([
            "abras",
            "--downstream-eq",
            "kb5000_7",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
        ])
        .expect_err("two action verbs must not parse");
        assert!(err.to_string().contains("cannot be used with"), "{err}");

        let cli = Cli::try_parse_from(["abras", "--target-base", "x.csv", "in.flac"])
            .expect("a bare --target-base parses and is refused by the render");
        let err = cli.render_cfg().unwrap_err();
        assert!(err.contains("--target-base"), "{err}");

        let cli = Cli::try_parse_from([
            "abras",
            "--hptf-bake",
            "--sofa",
            "head.sofa",
            "--target-base",
            "x.csv",
            "in.flac",
        ])
        .expect("parse");
        let err = bake_hptf_action(&cli)
            .err()
            .expect("--target-base without --target-preset must be refused");
        assert!(
            err.contains("supplies the baseline curve for --target-preset"),
            "{err}"
        );
    }

    #[test]
    fn headphone_export_detection_keeps_the_first_measurement_row() {
        let csv = "frequency,raw,smoothed\n20,6.0,5.5\n1000,0.0,0.1\n20000,-2.0,-1.8\n";
        let parsed = parse_headphone_measurements(csv).expect("AutoEq CSV");
        assert_eq!(parsed.count(), 2, "every non-frequency column is a curve");
        assert_eq!(parsed.freq_hz, vec![20.0, 1000.0, 20000.0]);

        // Headerless Squiglink export: a numeric first cell is data, so the
        // CSV parser must not consume the row as a header.
        let tsv = "20\t6.0\n1000\t0.0\n20000\t-2.0\n";
        let parsed = parse_headphone_measurements(tsv).expect("Squiglink TSV");
        assert_eq!(parsed.count(), 1);
        assert_eq!(parsed.freq_hz.len(), 3, "the first row must survive");
        assert_eq!(parsed.curves_db[0][0], 6.0);

        // REW-style tab header: the CSV parser rejects it, the TSV parser
        // skips the header line.
        let rew = "Frequency\tdB\tUnweighted\n20\t6.0\n20000\t-2.0\n";
        let parsed = parse_headphone_measurements(rew).expect("REW text");
        assert_eq!(parsed.freq_hz, vec![20.0, 20000.0]);

        let err = parse_headphone_measurements("frequency,raw\n20\n").unwrap_err();
        assert!(err.contains("neither an AutoEq/Oratory1990 CSV"), "{err}");
    }

    #[test]
    fn headphone_model_names_resolve_in_order_and_name_what_was_searched() {
        let dir =
            std::env::temp_dir().join(format!("abras-headphone-lookup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the lookup root");
        std::fs::write(
            dir.join("Example Model.csv"),
            "frequency,raw\n20,0\n20000,0\n",
        )
        .expect("write the model");
        let roots = vec![dir.clone(), dir.join("missing-root")];
        let found = resolve_headphone_model("Example Model", &roots).expect("resolve");
        assert_eq!(found, dir.join("Example Model.csv"));

        let err = resolve_headphone_model("Absent", &roots).unwrap_err();
        assert!(
            err.contains("no measurement file for model 'Absent'"),
            "{err}"
        );
        assert!(err.contains("ABRAS_HEADPHONE_MEASUREMENTS"), "{err}");
        assert!(err.contains("searched 8 candidate paths"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn headphone_model_set_carries_the_collapsed_ensemble_curve() {
        let csv = "frequency,raw,placement_b,placement_c\n\
                   20,6.0,6.6,5.4\n100,5.0,5.5,4.5\n1000,0.0,0.3,-0.3\n\
                   3000,-4.0,-3.5,-4.5\n10000,-1.0,-0.7,-1.3\n20000,0.0,0.3,-0.3\n";
        let parsed = parse_headphone_measurements(csv).expect("fixture");
        let stats = headphone_ensemble_stats(&parsed, EnsembleMode::Rms).expect("stats");
        assert!(
            stats.sigma_r_knots().iter().any(|&(_, sigma)| sigma > 0.2),
            "the fixture's placement spread must reach sigma_r"
        );
        let set = headphone_model_set(&stats, 48_000.0).expect("model set");
        assert_eq!((set.m, set.r), (1, 2));
        assert_eq!(set.n, abras_core::sofa::Regime2IrConfig::default().n_taps);
        let df = abras_core::sofa::diffuse_field_umin_db(&set).expect("model-set DF");
        let curve = abras_core::pchip::Pchip::new(&stats.f_hz, &stats.safe_db);
        for f_hz in [100.0, 1_000.0, 3_000.0, 10_000.0] {
            let want = curve.eval(f_hz);
            let bin = df
                .f_hz
                .iter()
                .enumerate()
                .min_by(|a, b| (a.1 - f_hz).abs().total_cmp(&(b.1 - f_hz).abs()))
                .map(|(index, _)| index)
                .expect("a non-empty diffuse field");
            assert!(
                (df.df_db[0][bin] - want).abs() < 0.3,
                "model-set DF at {f_hz} Hz is {:.3} dB, want {want:.3} dB",
                df.df_db[0][bin]
            );
        }
    }

    #[test]
    fn headphone_is_one_action_and_shares_the_bake_target_flags() {
        // The bake's target flags are accepted with `--headphone` ...
        let cli = Cli::try_parse_from([
            "abras",
            "--headphone",
            "model.csv",
            "--sofa",
            "head.sofa",
            "--df-target",
            "target.csv",
            "--target-family",
            "diffuse",
        ])
        .expect("the acoustic-target flags must work with --headphone");
        assert_eq!(cli.headphone.as_deref(), Some("model.csv"));
        assert_eq!(cli.target_family, Some(TargetFamily::DiffuseField));

        // ... and still refused on a plain render.
        let err = Cli::try_parse_from(["abras", "--df-target", "t.csv", "in.flac"])
            .expect_err("a target flag without a bake action must not parse");
        assert!(err.to_string().contains("required"), "{err}");

        // Two actions still conflict.
        let err = Cli::try_parse_from([
            "abras",
            "--headphone",
            "m.csv",
            "--hptf-bake",
            "--sofa",
            "h.sofa",
            "--df-target",
            "t.csv",
        ])
        .expect_err("two action verbs must not parse");
        assert!(err.to_string().contains("cannot be used with"), "{err}");

        // `--sigma-r` stays a `--hptf-bake` input: the model supplies it. clap
        // cannot refuse it (`--hptf-bake` conflicts with `--headphone` in the
        // action group, which clap reads as the requirement being satisfied),
        // so the action's own validation must.
        let cli = Cli::try_parse_from([
            "abras",
            "--headphone",
            "m.csv",
            "--sofa",
            "h.sofa",
            "--df-target",
            "t.csv",
            "--sigma-r",
            "s.csv",
        ])
        .expect("clap accepts a requirement that conflicts with the present action");
        let err = validate_headphone(&cli).expect_err("the model supplies sigma_r");
        assert!(
            err.contains("--sigma-r") && err.contains("--hptf-bake"),
            "{err}"
        );
    }
}

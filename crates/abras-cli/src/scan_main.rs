//! `abras-scan` — smartphone capture -> anthropometry -> HUTUBS listener match -> A/B-ready SOFA.
//!
//! The working flow is **photogrammetry -> anthropometry -> top-6 HUTUBS ranking ->
//! ITD-rescaled SOFA -> GUI Live Test A/B**. `abras-scan` offers three modes:
//!
//! - **Head scan**: multi-view DNG 1.7 captures (bypassing IFD0 preview traps, decoding
//!   Uncompressed / Lossless JPEG SOF3 / JPEG-XL 52546 pixel tiles, and evaluating
//!   `OpcodeList2/3` analytically with zero resampled pixels), or a v7.0 zero-copy 50 MP
//!   `RAW10` burst with OIS/IMU metadata, become a watertight, acoustically conditioned
//!   `.obj` head/pinna mesh at `h <= lambda_min / 6` for `abras --mode plus --head-mesh
//!   <FILE.obj>` (or direct in-memory FMM-BEM Helmholtz synthesis).
//! - **Listener match**: `--match-hutubs` ranks the 96-subject HUTUBS anthropometry table
//!   against `--head-circ-cm` / `--head-width-cm` and prints the top `--top-k` listeners
//!   (default 6). `--sofa-out` writes the best match's measured HRIRs as an ITD-rescaled AES69
//!   SOFA; `--sofa-out-dir` writes the ranked set (top `--top-k`) so the GUI Live Test can A/B
//!   them as files.
//! - **Ear graft**: one verified v7.0 RAW10 burst per ear, fused onto the HUTUBS ellipsoid
//!   skull.
//!
//! Supports **square fiducial boards (AprilTag3/ChArUco-style outer quad; the detector fits the
//! four outer edges and, for tag36h11, decodes the tag ID when the payload is readable)** AND
//! **Russian Debit Cards (GOST R ISO/IEC 7810-2006 ID-1 `85.60 × 53.98 mm`, horizontal &
//! vertical)** with `3.18 mm` rounded-corner tangent extrapolation, ISO/IEC 7816-2 contact-chip
//! orientation anchoring, and automatic in-place card-face privacy scrubbing.
//!
//! **Zero synthetic fallback**: `abras-scan` processes ONLY real `--dng`, `--burst`, and
//! `--left-burst`/`--right-burst` inputs. If a live capture fails validation, pixel decode,
//! anchor detection, or multi-view reconstruction, `abras-scan` exits honestly with exit code
//! `2`.

use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use abras_core::anthropometry::{AnthropometryTable, HUTUBS_DUMMY_IDS, MatchProfile, MatchTerm};
use abras_core::atmosphere::AtmosphereCfg;
use abras_core::bem::{
    BemOperatorPolicy, BemPlanRefusal, BemSolveBudget, BemSolvePlan, FmmBemSolver, TriangleMesh,
};
use abras_core::blackwell::CudaTensorPrecision;
use abras_core::burst3d::{
    estimate_gravity_body0, interpolate_ois_at_scanline, preintegrate_imu_manifold_with_gravity,
    separate_specular_and_micro_depth_tiled_with_rot, separate_specular_and_micro_depth_with_rot,
    wronski_oissr_zero_demosaic_fuse,
};
use abras_core::dng::{
    BurstMetaSidecar, CfaPattern, DngMetadata, ExifOrientation, ExifStillIntrinsics,
    decode_dng_file, decode_still_file, demosaic_malvar_he_cutler, is_tiff_container,
    parse_dng_file, still_container, still_exif_from_file, unpack_mipi_raw10_to_f64,
    verify_burst_gates,
};
use abras_core::ear_graft::{EAR_GRAFT_CONCHA_LANDMARK, EarGraft, graft_ears_to_skull};
use abras_core::scan::{
    CardIntrinsics, CardRegion, EAR_LANDMARK_NAMES, EAR_LANDMARK_TRAGUS, EarLandmarkCloud,
    EarLandmarkSearch, MetricAnchorKind, MultiViewScanConfig, PinnaLandmarkDetectorOptions,
    RollingShutterCamera, ScanPipelineOutput, calibrate_card_from_coarse_corners,
    detect_payment_card_in_image_with_warp, detect_pinna_landmarks,
    reconstruct_from_multiview_images_with_anchor, sagittal_head_frame, triangulate_ear_landmarks,
};
use clap::{Parser, ValueEnum};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum AnchorArg {
    /// Russian debit card (GOST R ISO/IEC 7810-2006 ID-1 horizontal 85.60 x 53.98 mm, r=3.18 mm).
    RussianCard,
    /// Russian debit card (GOST R ISO/IEC 7810-2006 ID-1 vertical 53.98 x 85.60 mm, r=3.18 mm).
    RussianCardVertical,
    /// US payment card (CR80, ISO/IEC 7810 ID-1 horizontal 85.60 x 53.98 mm, r=3.18 mm).
    UsCard,
    /// US payment card (CR80, ISO/IEC 7810 ID-1 vertical 53.98 x 85.60 mm, r=3.18 mm).
    UsCardVertical,
    /// EU payment card (ISO/IEC 7810 ID-1 horizontal 85.60 x 53.98 mm, r=3.18 mm).
    EuCard,
    /// EU payment card (ISO/IEC 7810 ID-1 vertical 53.98 x 85.60 mm, r=3.18 mm).
    EuCardVertical,
    /// Square fiducial with an AprilTag3-style tag36h11 border. The detector fits the outer
    /// quad and decodes the tag ID when the payload is readable; `--anchor-mm` supplies the
    /// outer black-border side length.
    Apriltag3,
    /// Square fiducial taken from a ChArUco target. The detector fits one square's outer quad
    /// only — no chessboard layout decode; `--anchor-mm` supplies the square pitch.
    Charuco,
}

impl AnchorArg {
    /// The payment-card region and layout this anchor selects, or `None` for a square
    /// fiducial. All three regions are ISO/IEC 7810 ID-1 bodies with the same ISO/IEC
    /// 7816-2 chip landmark, so only the roster and labeling differ.
    fn card_region(self) -> Option<(CardRegion, bool)> {
        match self {
            Self::RussianCard => Some((CardRegion::Russia, false)),
            Self::RussianCardVertical => Some((CardRegion::Russia, true)),
            Self::UsCard => Some((CardRegion::UnitedStates, false)),
            Self::UsCardVertical => Some((CardRegion::UnitedStates, true)),
            Self::EuCard => Some((CardRegion::EuropeanUnion, false)),
            Self::EuCardVertical => Some((CardRegion::EuropeanUnion, true)),
            Self::Apriltag3 | Self::Charuco => None,
        }
    }

    fn is_payment_card(self) -> bool {
        self.card_region().is_some()
    }

    fn to_kind(self, anchor_mm: f64) -> MetricAnchorKind {
        match self.card_region() {
            Some((region, vertical_layout)) => MetricAnchorKind::PaymentCardId1 {
                region,
                vertical_layout,
            },
            None => MetricAnchorKind::SquareFiducial { side_mm: anchor_mm },
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "abras-scan",
    version,
    about = "4-stage smartphone photogrammetry (DNG 1.7 / v7.0 RAW10+OIS/IMU) -> watertight FMM-BEM head/pinna mesh"
)]
struct Cli {
    /// Inspect or reconstruct from DNG 1.7, JPEG, or PNG capture(s), or a directory of them.
    /// Pixel data is decoded from DNG directly and from JPEG/PNG through ffmpeg; EXIF
    /// intrinsics come from the DNG EXIF SubIFD, a JPEG APP1 `Exif` segment, or a PNG `eXIf`
    /// chunk. Pass multiple `--dng` flags or a directory for multi-view reconstruction with
    /// `--out`. The plain DNG/JPEG/PNG path and `--burst` are alternatives, not stages.
    #[arg(long, conflicts_with = "burst")]
    dng: Vec<PathBuf>,

    /// Factory optical calibration DNG (e.g. reference_lens56_opcodes.dng) supplying OpcodeList3 WarpRectilinear/FixVignetteRadial for v7.0 RAW10 bursts.
    #[arg(long)]
    ref_opcodes: Option<PathBuf>,

    /// Path to a v7.0 zero-copy 50MP RAW10 + OIS/IMU burst directory containing `meta.json` and `frame_0..5.raw10`.
    #[arg(long)]
    burst: Option<PathBuf>,

    /// Left ear's v7.0 RAW10 burst directory for the ear-graft mode. Requires
    /// `--right-burst`, the three `--head-*-mm` HUTUBS dimensions and `--out`, plus either
    /// both manual landmark seed files or `--auto-landmarks` (checked at run time, because
    /// the two seed sources are alternatives); conflicts with `--dng`/`--burst`.
    #[arg(
        long,
        value_name = "DIR",
        requires_all = [
            "right_burst",
            "head_width_mm",
            "head_height_mm",
            "head_depth_mm",
            "out"
        ],
        conflicts_with_all = ["dng", "burst"]
    )]
    left_burst: Option<PathBuf>,

    /// Right ear's v7.0 RAW10 burst directory for the ear-graft mode. Requires
    /// `--left-burst`, the three `--head-*-mm` HUTUBS dimensions and `--out`, plus either
    /// both manual landmark seed files or `--auto-landmarks`; conflicts with
    /// `--dng`/`--burst`.
    #[arg(
        long,
        value_name = "DIR",
        requires_all = [
            "left_burst",
            "head_width_mm",
            "head_height_mm",
            "head_depth_mm",
            "out"
        ],
        conflicts_with_all = ["dng", "burst"]
    )]
    right_burst: Option<PathBuf>,

    /// Left ear's frame-0 landmark seeds for the ear-graft mode: JSON
    /// `{"ear":"left","landmarks_uv":[[u,v] x 11]}` with normalized UVs (0..=1) in
    /// `EAR_LANDMARK_NAMES` order. A missing, incomplete or malformed file is a hard error.
    #[arg(long, value_name = "JSON", requires = "left_burst")]
    left_landmarks: Option<PathBuf>,

    /// Right ear's frame-0 landmark seeds for the ear-graft mode (same schema as
    /// `--left-landmarks`, with `"ear":"right"`).
    #[arg(long, value_name = "JSON", requires = "right_burst")]
    right_landmarks: Option<PathBuf>,

    /// Propose the 11 frame-0 pinna landmark UVs automatically from each ear's burst instead
    /// of reading the manual seed JSON files. The geometric template detector refuses (hard
    /// error naming the missing landmarks) when the frame carries no confident pinna, so a
    /// real capture can still fall back to `--left-landmarks`/`--right-landmarks`.
    #[arg(
        long,
        requires = "left_burst",
        conflicts_with_all = ["left_landmarks", "right_landmarks"]
    )]
    auto_landmarks: bool,

    /// HUTUBS Table 2 `x1` head width in mm (134.6-169.8 mm over the 96-subject fixture);
    /// the skull ellipsoid's lateral semi-axis is `x1/2`.
    #[arg(long, value_name = "MM", requires = "left_burst", value_parser = parse_head_width_mm)]
    head_width_mm: Option<f64>,

    /// HUTUBS Table 2 `x2` head height in mm (182.7-233.6 mm over the 96-subject fixture);
    /// the skull ellipsoid's vertical semi-axis is `x2/2`.
    #[arg(long, value_name = "MM", requires = "left_burst", value_parser = parse_head_height_mm)]
    head_height_mm: Option<f64>,

    /// HUTUBS Table 2 `x3` head depth in mm (179.4-220.8 mm over the 96-subject fixture);
    /// the skull ellipsoid's anterior-posterior semi-axis is `x3/2`.
    #[arg(long, value_name = "MM", requires = "left_burst", value_parser = parse_head_depth_mm)]
    head_depth_mm: Option<f64>,

    /// Metric scale calibration target held next to the ear/head during capture.
    #[arg(long, value_enum, default_value_t = AnchorArg::RussianCard)]
    anchor: AnchorArg,

    /// Outer black-border side length in mm when using `--anchor apriltag3` or
    /// `--anchor charuco` (square-fiducial detectors; this value sets the metric scale).
    #[arg(long, default_value_t = 40.0)]
    anchor_mm: f64,

    /// Optional manual card anchor on frame 0 as 4 coarse clicks in TL,TR,BR,BL order
    /// (`x0,y0,x1,y1,x2,y2,x3,y3`, pixels). The clicks seed the sub-pixel RANSAC edge
    /// snapper instead of running whole-frame card detection; requires a payment-card anchor
    /// (russian-card/us-card/eu-card, horizontal or vertical).
    #[arg(long, value_name = "COORDS", value_parser = parse_card_corners_arg)]
    card_corners: Option<[[f64; 2]; 4]>,

    /// Rank the HUTUBS listener database against your head measurements and print the top
    /// `--top-k` listeners (default 6) as `ppXX distance`. Requires `--hutubs-csv <PATH>` or
    /// the `ABRAS_HUTUBS_CSV` environment variable; there is no built-in default path.
    #[arg(long)]
    match_hutubs: bool,

    /// Path to the HUTUBS `AntrhopometricMeasures.csv`. Used by `--match-hutubs`; falls back
    /// to `$ABRAS_HUTUBS_CSV` when omitted.
    #[arg(long, value_name = "PATH")]
    hutubs_csv: Option<PathBuf>,

    /// Head circumference for the HUTUBS match profile, in centimetres (HUTUBS column `x16`).
    #[arg(long, value_name = "CM")]
    head_circ_cm: Option<f64>,

    /// Head width for the HUTUBS match profile, in centimetres (HUTUBS column `x1`).
    #[arg(long, value_name = "CM")]
    head_width_cm: Option<f64>,

    /// Write the matched HUTUBS subject's measured HRIRs as an ITD-customized
    /// AES69 `SimpleFreeFieldHRIR` SOFA file (head width `x1` sets the target
    /// effective radius), then exit. Requires `--match-hutubs`. The source set is
    /// `ppN_HRIRs_measured_uncompressed.sofa` next to the CSV or under
    /// `$ABRAS_HUTUBS_SOFA_DIR`; a missing set is a hard error.
    #[arg(long, value_name = "SOFA", requires = "match_hutubs")]
    sofa_out: Option<PathBuf>,

    /// Write the top `--top-k` ranked HUTUBS subjects' measured HRIRs into DIR as
    /// ITD-customised AES69 SOFAs for A/B listening in the GUI Live Test. Requires
    /// `--match-hutubs`; each source set resolves like `--sofa-out`, and a missing set for a
    /// ranked subject is a hard error. DIR is created when missing.
    #[arg(long, value_name = "DIR", requires = "match_hutubs")]
    sofa_out_dir: Option<PathBuf>,

    /// Number of ranked HUTUBS listeners to print and export with `--sofa-out-dir`
    /// (1..=96, default 6). `--sofa-out` always writes the top-1 match.
    #[arg(
        long,
        value_name = "K",
        default_value_t = 6,
        value_parser = parse_top_k,
        requires = "match_hutubs"
    )]
    top_k: usize,

    /// Target maximum acoustic BEM triangle edge length in mm (default 25 mm for quick CPU preview; use 2.5 mm <= lambda/6 at 20 kHz for full-band BEM).
    #[arg(long, default_value_t = 25.0)]
    max_edge_mm: f64,

    /// Conforming-subdivision face ceiling for the Stage 4b acoustic remesh. When the
    /// `--max-edge-mm` bound cannot be met within the ceiling, the pipeline returns an explicit
    /// error carrying the achieved face count and the worst edge instead of silently shipping
    /// an under-resolved mesh.
    #[arg(long, default_value_t = abras_core::bem::DEFAULT_MAX_REMESH_FACES)]
    remesh_max_faces: usize,

    /// TSDF and generalized-winding voxel grid resolution per axis (10..=192, default 24;
    /// a request above the `MAX_TSDF_VOXELS` cube budget is lowered and reported).
    #[arg(long, default_value_t = 24)]
    grid_res: usize,

    /// Output path for the conditioned watertight Wavefront `.obj` head/pinna mesh.
    #[arg(short, long)]
    out: Option<PathBuf>,

    /// Opt-in zero-FMA CUDA GPU offload for Ozaki-II Tensor Core Schur Bundle Adjustment and
    /// FMM-BEM verification (requires `--features cuda` + NVIDIA GPU; deterministic CPU fallback).
    #[arg(long)]
    cuda: bool,

    /// Tensor Core precision for Ozaki-II CRT FP64 Schur GEMM when `--cuda` is active:
    /// `auto` (single-limb INT8 on sm_75..sm_120a), `nvfp4` (explicit, sm_120a only),
    /// `fp8`, `int8`, `fp16`; unsupported formats downgrade per `resolve_for_arch`.
    #[arg(long, default_value = "auto", value_parser = parse_cuda_precision)]
    cuda_precision: CudaTensorPrecision,

    /// Virtual room temperature in Celsius for Cramer (1993) speed of sound & ISO 9613-1 air absorption (-20 ..= 50, default 21.5).
    #[arg(long, allow_negative_numbers = true, default_value_t = 21.5, value_parser = parse_room_temp_c)]
    room_temp_c: f64,

    /// Virtual room relative humidity in percent for O2/N2 vibrational relaxation (0 ..= 100, default 45.0).
    #[arg(long, default_value_t = 45.0, value_parser = parse_room_rh)]
    room_rh: f64,

    /// Virtual room atmospheric CO2 concentration in ppm (0 ..= 10000, default 420.0).
    #[arg(long, default_value_t = 420.0, value_parser = parse_co2_ppm)]
    co2_ppm: f64,

    /// Virtual room barometric pressure in kPa (50 ..= 120, default 101.325).
    #[arg(long, default_value_t = 101.325, value_parser = parse_room_pressure_kpa)]
    room_pressure_kpa: f64,
}

/// Parse one HUTUBS head dimension in millimetres, rejecting a value outside the
/// anthropometric range the ellipsoid skull is defined for. The range is a hard bound, not a
/// hint: a 16.2 (cm typed as mm) or 1620 (micrometres typed as mm) value would otherwise build
/// a skull six times too small or too large.
fn parse_head_dimension_mm(
    name: &str,
    s: &str,
    lo: f64,
    hi: f64,
    measured: &str,
) -> Result<f64, String> {
    let value: f64 = s
        .parse()
        .map_err(|_| format!("{name} must be a number in millimetres, got `{s}`"))?;
    if !value.is_finite() || value < lo || value > hi {
        return Err(format!(
            "{name} must be within {lo:.0}..={hi:.0} mm ({measured}), got {value}"
        ));
    }
    Ok(value)
}

fn parse_head_width_mm(s: &str) -> Result<f64, String> {
    parse_head_dimension_mm(
        "--head-width-mm",
        s,
        100.0,
        250.0,
        "HUTUBS x1 width measures 134.6-169.8 mm over the 96-subject fixture",
    )
}

fn parse_head_height_mm(s: &str) -> Result<f64, String> {
    parse_head_dimension_mm(
        "--head-height-mm",
        s,
        150.0,
        280.0,
        "HUTUBS x2 height measures 182.7-233.6 mm over the 96-subject fixture",
    )
}

fn parse_head_depth_mm(s: &str) -> Result<f64, String> {
    parse_head_dimension_mm(
        "--head-depth-mm",
        s,
        150.0,
        280.0,
        "HUTUBS x3 depth measures 179.4-220.8 mm over the 96-subject fixture",
    )
}

/// Upper bound for `--top-k`: the HUTUBS distribution has 96 subjects. The ranker skips the
/// two dummy heads and any listener with no measured term, so fewer than `--top-k` rows may
/// come back; the bound only rejects values that cannot mean a HUTUBS listener count.
const HUTUBS_MAX_TOP_K: usize = 96;

/// Parse `--top-k` as a whole listener count in `1..=96`, rejecting 0 and non-integers
/// instead of silently ranking zero listeners or wrapping a fractional value.
fn parse_top_k(s: &str) -> Result<usize, String> {
    let value: usize = s
        .parse()
        .map_err(|_| format!("--top-k must be a whole number of listeners, got `{s}`"))?;
    if !(1..=HUTUBS_MAX_TOP_K).contains(&value) {
        return Err(format!(
            "--top-k must be within 1..={HUTUBS_MAX_TOP_K} (the HUTUBS table has 96 subjects), \
             got {value}"
        ));
    }
    Ok(value)
}

fn parse_cuda_precision(s: &str) -> Result<CudaTensorPrecision, String> {
    CudaTensorPrecision::parse(s).ok_or_else(|| {
        format!("unknown --cuda-precision '{s}' (expected: auto, nvfp4, fp8, int8, or fp16)")
    })
}

/// Finite numeric value inside `lo..=hi`, shared by the four atmosphere flags. Replicates the
/// render CLI's private parser with the identical wording and bounds.
fn parse_span(s: &str, what: &str, lo: f64, hi: f64) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("'{s}' is not a {what}"))?;
    if !v.is_finite() || !(lo..=hi).contains(&v) {
        return Err(format!("{what} must be {lo}..={hi}, got {v}"));
    }
    Ok(v)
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

/// Pure predicate for this binary's sabotage switches: only the exact strings `1` and
/// `true` enable a leg. `0`, empty, padded or any other value is disabled, so a gate or
/// profiling matrix that exports every sabotage flag as `0` cannot perturb the scan paths.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate. Test-only: a shipped build compiles the read out, and the stub
/// ignores the name, so a stray variable cannot perturb a scan.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

// Form-A gates: the environment read exists only in unit-test builds. Each
// `#[cfg(not(test))]` twin is a `false` that never names the variable, so the
// switch strings are absent from a release binary (policy §1.3 form A, §1.2 S2).

/// `ABRAS_SABOTAGE_SCAN_ATMOSPHERE_DEFAULT=1` ignores the CLI room flags and returns the
/// core default, turning `atmosphere_flags_change_the_speed_of_sound` red.
#[cfg(test)]
fn scan_atmosphere_default_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SCAN_ATMOSPHERE_DEFAULT")
}

#[cfg(not(test))]
#[inline]
fn scan_atmosphere_default_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HUTUBS_DUMMIES=1|true` forces the two dummy heads into the match, turning
/// the CLI wiring test red without disabling the exclusion.
#[cfg(test)]
fn hutubs_dummies_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_HUTUBS_DUMMIES")
}

#[cfg(not(test))]
#[inline]
fn hutubs_dummies_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HUTUBS_ROW_RADIUS=1` restores the old geometric row-x1 target radius,
/// turning the radius contract red.
#[cfg(test)]
fn hutubs_row_radius_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_HUTUBS_ROW_RADIUS")
}

#[cfg(not(test))]
#[inline]
fn hutubs_row_radius_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HUTUBS_SOFA_RADIUS=1` installs the old fixed 0.09 m target radius,
/// turning the radius contract red.
#[cfg(test)]
fn hutubs_sofa_radius_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_HUTUBS_SOFA_RADIUS")
}

#[cfg(not(test))]
#[inline]
fn hutubs_sofa_radius_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SCAN_DROP_DIR_ERRORS=1` skips an unreadable directory entry, turning the
/// directory-error test red.
#[cfg(test)]
fn scan_drop_dir_errors_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SCAN_DROP_DIR_ERRORS")
}

#[cfg(not(test))]
#[inline]
fn scan_drop_dir_errors_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SCAN_SIDECAR_INPLACE=1` writes the sidecar in place with a pause between
/// the halves, turning the sidecar-atomicity test red.
#[cfg(test)]
fn scan_sidecar_inplace_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SCAN_SIDECAR_INPLACE")
}

#[cfg(not(test))]
#[inline]
fn scan_sidecar_inplace_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_HEAD_MM_AS_CM=1` reads a head measurement in millimetres as centimetres,
/// turning the unit-guard test red.
#[cfg(test)]
fn head_mm_as_cm_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_HEAD_MM_AS_CM")
}

#[cfg(not(test))]
#[inline]
fn head_mm_as_cm_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_EAR_LANDMARK_SKIP=1` returns placeholder ear-landmark seeds without
/// reading the file, turning the missing-file test red.
#[cfg(test)]
fn ear_landmark_skip_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_EAR_LANDMARK_SKIP")
}

#[cfg(not(test))]
#[inline]
fn ear_landmark_skip_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SCAN_PROGRESS_SILENT=1|true` suppresses every progress line, turning the
/// stage-line test red. Read once per process: a scan builds one [`StageReporter`] per phase.
/// `#[cfg(test)]`-split so the release binary carries neither the read nor the literal.
#[cfg(test)]
fn progress_silent_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SCAN_PROGRESS_SILENT"))
}

#[cfg(not(test))]
#[inline]
fn progress_silent_sabotage() -> bool {
    false
}

/// Build the [`AtmosphereCfg`] from the four render-parity room flags. The scan pipeline and
/// the BEM solver take `c_air` from this cfg, so the flags change both the speed of sound
/// (`Cramer 1993`) and the air absorption the same cfg defines (`ISO 9613-1`).
///
/// `ABRAS_SABOTAGE_SCAN_ATMOSPHERE_DEFAULT=1` ignores the flags and returns the core default,
/// turning `atmosphere_flags_change_the_speed_of_sound` red.
fn atmosphere_from_cli(cli: &Cli) -> AtmosphereCfg {
    if scan_atmosphere_default_sabotage() {
        return AtmosphereCfg::default();
    }
    AtmosphereCfg {
        temp_c: cli.room_temp_c,
        rh_pct: cli.room_rh,
        co2_ppm: cli.co2_ppm,
        pressure_kpa: cli.room_pressure_kpa,
    }
}

/// Parse `--card-corners x0,y0,x1,y1,x2,y2,x3,y3` (8 comma-separated pixel coordinates in
/// TL,TR,BR,BL order).
fn parse_card_corners_arg(s: &str) -> Result<[[f64; 2]; 4], String> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 8 {
        return Err(format!(
            "--card-corners expects 8 comma-separated values (x0,y0,x1,y1,x2,y2,x3,y3), got {}",
            parts.len()
        ));
    }
    let mut v = [0.0_f64; 8];
    for (i, p) in parts.iter().enumerate() {
        v[i] = p
            .parse::<f64>()
            .map_err(|_| format!("--card-corners value '{}' is not a number", p))?;
        if !v[i].is_finite() {
            return Err(format!("--card-corners value '{}' is not finite", p));
        }
    }
    Ok([[v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]])
}

/// Refine `--card-corners` clicks into the frame-0 metric anchor, or `None` when absent.
#[allow(clippy::too_many_arguments)]
fn card_corners_anchor(
    cli: &Cli,
    luma: &[f64],
    rgb: &[[f64; 3]],
    width: usize,
    height: usize,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    warp: Option<&abras_core::dng::WarpRectilinearOpcode>,
) -> Result<Option<abras_core::scan::DetectedMetricAnchor>, ScanError> {
    let Some(corners) = cli.card_corners else {
        return Ok(None);
    };
    // Startup validation refuses `--card-corners` on a fiducial anchor; keep the
    // refinement a no-op here for callers that reach it without that check.
    let Some((region, vertical)) = cli.anchor.card_region() else {
        return Ok(None);
    };
    calibrate_card_from_coarse_corners(
        luma,
        Some(rgb),
        width,
        height,
        corners,
        vertical,
        region,
        Some(CardIntrinsics { fx, fy, cx, cy }),
        warp,
    )
    .map(Some)
    .map_err(|e| {
        ScanError::RealInputRefused(format!("--card-corners anchor refinement failed: {e}"))
    })
}

/// Convert `--max-edge-mm` to metres with no resolution floor.
///
/// The previous `.max(0.0025)` silently turned every sub-2.5 mm request — the
/// 0.8-1.0 mm pinna range included — into a 2.5 mm request. The CLI value is
/// the caller's explicit target; only the unit conversion happens here.
fn max_edge_m_from_mm(max_edge_mm: f64) -> f64 {
    max_edge_mm * 1e-3
}

/// Acoustic edge bound for each per-ear ear-graft reconstruction, in meters.
///
/// The plain `--burst` preview default of 25 mm would blur the pinna into the skull, so the
/// graft path reconstructs each ear at a fixed 2.5 mm bound. That is below `c_air / (6 *
/// 20 kHz)` = 2.87 mm at 344.8 m/s, the lambda/6 rule at the top of the audio band.
/// `--max-edge-mm` does not apply in the ear-graft mode; a non-default value is reported.
const EAR_GRAFT_BURST_EDGE_M: f64 = 2.5e-3;

/// Minimum TSDF/winding grid for each per-ear graft reconstruction, per axis.
///
/// The plain burst path defaults to `24^3` for a head-scale scene, but an ear macro capture
/// must resolve the concha bowl (~8 mm). `64^3` is ~3 mm per voxel over a 20 cm scene; a
/// larger `--grid-res` is still honoured.
const EAR_GRAFT_MIN_GRID_RES: usize = 64;

/// Margin beyond the furthest triangulated landmark that the pinna patch keeps around the
/// concha, in meters. The landmark points sit on the pinna rim; this covers the rim itself.
const EAR_GRAFT_PATCH_MARGIN_M: f64 = 8.0e-3;

/// Smallest acceptable concha-to-landmark span of a triangulated pinna, in meters.
///
/// A real pinna's landmark outline spans 20-40 mm around the concha; a smaller span means the
/// depth sweep collapsed every landmark onto one point and the patch would be meaningless.
const EAR_GRAFT_MIN_LANDMARK_SPAN_M: f64 = 1.0e-2;

/// Per-axis TSDF resolution honouring the core voxel budget (`MAX_TSDF_VOXELS = n_max^3`).
/// Returns `(resolution, budget_limited)`. The 10-voxel floor is a sanity minimum; only the
/// cube budget may lower a larger request, and the caller prints that case.
fn budgeted_grid_res(requested: usize) -> (usize, bool) {
    let n_max = (abras_core::scan::MAX_TSDF_VOXELS as f64).cbrt().round() as usize;
    (requested.clamp(10, n_max), requested > n_max)
}

/// Depth window for the macro ear capture, centred on the frame-0 card-anchor depth:
/// `z_anchor +/- 0.06 m`, with enough inverse-depth planes that the plane step in `z` stays
/// at or below 0.5 mm across the whole window (worst case at the far edge, `z_hi`).
/// Returns `(z_lo, z_hi, n_planes)`.
fn depth_sweep_window(z_anchor_m: f64) -> (f64, f64, usize) {
    const HALF_WINDOW_M: f64 = 0.06;
    const TARGET_Z_STEP_M: f64 = 0.0005;
    let z_lo = (z_anchor_m - HALF_WINDOW_M).max(0.05);
    let z_hi = z_anchor_m + HALF_WINDOW_M;
    let span_inv = 1.0 / z_lo - 1.0 / z_hi;
    // Inverse-depth planes are uniform: dz at depth z is z^2 * d(1/z). Size the step at the
    // far edge, where the same d(1/z) spans the largest dz.
    let n_planes = (1.0 + z_hi * z_hi * span_inv / TARGET_Z_STEP_M).ceil() as usize;
    (z_lo, z_hi, n_planes.max(8))
}

#[derive(Debug)]
enum ScanError {
    /// Standard I/O or argument failure (exit code 1).
    General(String),
    /// Honest refusal on real input (unsupported pixel codec, single-view `--out`, missing anchor, failed burst gate) -> exit code 2.
    RealInputRefused(String),
    /// The FMM-BEM probe was refused before solving (uncertified operator or an
    /// over-budget estimated solve) -> exit code 3, after the mesh export.
    ProbeRefused(String),
}

impl From<abras_core::Error> for ScanError {
    fn from(e: abras_core::Error) -> Self {
        Self::General(e.to_string())
    }
}

/// Read up to 16 leading bytes of a capture file for magic-byte dispatch.
fn read_prefix(path: &Path) -> Result<([u8; 16], usize), ScanError> {
    use std::io::Read as _;
    let mut prefix = [0u8; 16];
    let mut f = fs::File::open(path)
        .map_err(|e| ScanError::General(format!("cannot open `{}`: {e}", path.display())))?;
    let n = f
        .read(&mut prefix)
        .map_err(|e| ScanError::General(format!("cannot read `{}`: {e}", path.display())))?;
    Ok((prefix, n))
}

/// One decoded capture frame in the linear RGB / luminance form the scan pipeline consumes.
struct DecodedFrame {
    width: usize,
    height: usize,
    rgb: Vec<[f64; 3]>,
    luma: Vec<f64>,
    /// EXIF `Orientation` (tag 274) already applied to the pixels; `None` when the container
    /// carries no (or an undefined) tag.
    orientation: Option<ExifOrientation>,
}

/// Decode one capture frame, dispatching on magic bytes: TIFF/DNG through the DNG decoder,
/// JPEG/PNG through the ffmpeg still decoder.
fn decode_capture_frame(path: &Path) -> Result<DecodedFrame, ScanError> {
    let (prefix, n) = read_prefix(path)?;
    let prefix = &prefix[..n];
    if is_tiff_container(prefix) {
        let dec = decode_dng_file(path).map_err(|e| {
            ScanError::RealInputRefused(format!("cannot decode DNG `{}`: {e}", path.display()))
        })?;
        Ok(DecodedFrame {
            width: dec.width,
            height: dec.height,
            rgb: dec.rgb,
            luma: dec.luma,
            orientation: dec.orientation,
        })
    } else if still_container(prefix).is_some() {
        let dec = decode_still_file(path).map_err(|e| {
            ScanError::RealInputRefused(format!("cannot decode still `{}`: {e}", path.display()))
        })?;
        Ok(DecodedFrame {
            width: dec.width,
            height: dec.height,
            rgb: dec.rgb,
            luma: dec.luma,
            orientation: dec.orientation,
        })
    } else {
        Err(ScanError::RealInputRefused(format!(
            "`{}` is neither a DNG (II*/MM*) nor a JPEG/PNG still image",
            path.display()
        )))
    }
}

/// Camera intrinsics for a multi-view capture `(fx, fy, source)`.
///
/// Priority: the first DNG's EXIF focal metadata in the canonical (orientation-applied)
/// frame — its decoded frame dimensions decide the 35 mm fallback width and tags 5..=8 swap
/// `fx`/`fy` — then the first still's EXIF, then the `0.9*max(w,h)` heuristic. The principal
/// point is assumed to be the image centre on both axes, matching the scan pipeline.
fn resolve_capture_intrinsics(
    first_meta: Option<&DngMetadata>,
    still_exif: Option<&ExifStillIntrinsics>,
    dng_orientation: Option<ExifOrientation>,
    width: usize,
    height: usize,
) -> (f64, f64, &'static str) {
    if let Some((fx, fy, src)) = first_meta
        .and_then(|m| m.exif_intrinsics_px_canonical(dng_orientation, width as u32, height as u32))
    {
        return (fx, fy, src);
    }
    if let Some((fx, fy, src)) =
        still_exif.and_then(|e| e.intrinsics_px_canonical(width as u32, height as u32))
    {
        return (fx, fy, src);
    }
    let f = (width.max(height) as f64) * 0.9;
    (f, f, "0.9*max(w,h) fallback (no EXIF focal metadata)")
}

/// Resolve the HUTUBS CSV path from `--hutubs-csv` or `$ABRAS_HUTUBS_CSV`.
///
/// There is deliberately no built-in default path: the dataset is not shipped with the
/// repository, so a missing configuration fails loudly instead of silently ranking against a
/// path that happens to exist on one machine.
fn resolve_hutubs_csv(flag: Option<&Path>, env_value: Option<&str>) -> Result<PathBuf, String> {
    let candidate = match flag {
        Some(p) => p.to_path_buf(),
        None => {
            let v = env_value
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    "--match-hutubs requires --hutubs-csv <PATH> or the ABRAS_HUTUBS_CSV \
                     environment variable (no default path is built in)"
                        .to_string()
                })?;
            PathBuf::from(v)
        }
    };
    if !candidate.is_file() {
        return Err(format!(
            "HUTUBS CSV `{}` does not exist or is not a file",
            candidate.display()
        ));
    }
    Ok(candidate)
}

/// Build the HUTUBS match profile from CLI head measurements in centimetres.
///
/// The weights mirror `anthropometry::recorded_capture_profile` for the same two columns:
/// head circumference (`x16`, 3.0) and head width (`x1`, 2.5) carry the acoustic importance.
fn hutubs_profile(
    head_circ_cm: Option<f64>,
    head_width_cm: Option<f64>,
) -> Result<MatchProfile, String> {
    fn plausible(name: &str, value: f64, lo: f64, hi: f64) -> Result<f64, String> {
        if !value.is_finite() {
            return Err(format!("{name} must be a finite number, got {value}"));
        }
        if !(lo..=hi).contains(&value) {
            return Err(format!(
                "{name} {value} cm is outside the plausible adult range {lo}-{hi} cm; if the \
                 measurement is in millimetres, divide by 10 ({:.1} cm)",
                value / 10.0
            ));
        }
        Ok(value)
    }
    let mut terms = Vec::new();
    if let Some(v) = head_circ_cm {
        terms.push(MatchTerm {
            column: "x16",
            target: plausible("--head-circ-cm", v, 30.0, 80.0)?,
            weight: 3.0,
        });
    }
    if let Some(v) = head_width_cm {
        terms.push(MatchTerm {
            column: "x1",
            target: plausible("--head-width-cm", v, 8.0, 30.0)?,
            weight: 2.5,
        });
    }
    if terms.is_empty() {
        return Err(
            "--match-hutubs needs at least one of --head-circ-cm / --head-width-cm".to_string(),
        );
    }
    MatchProfile::new(terms).map_err(|e| format!("invalid HUTUBS match profile: {e}"))
}

/// HUTUBS subject IDs excluded from matching (the two dummy heads).
///
/// `ABRAS_SABOTAGE_HUTUBS_DUMMIES=1|true` forces their inclusion so the CLI wiring test can
/// be shown red without disabling the exclusion.
fn hutubs_exclusions() -> &'static [u32] {
    if hutubs_dummies_sabotage() {
        &[]
    } else {
        &HUTUBS_DUMMY_IDS
    }
}

/// Load the HUTUBS table, rank it against the CLI profile, and print the top `--top-k`.
///
/// `--sofa-out` writes the top-1 match and `--sofa-out-dir` the whole ranked set; both use
/// the same ITD rescale against the user's own measurement.
fn run_hutubs_match(cli: &Cli) -> Result<(), ScanError> {
    let export_stages =
        usize::from(cli.sofa_out.is_some()) + usize::from(cli.sofa_out_dir.is_some());
    let mut progress = StageReporter::new(1 + export_stages);
    progress.begin("rank HUTUBS listeners against the head profile");
    let env_value = std::env::var("ABRAS_HUTUBS_CSV").ok();
    let csv = resolve_hutubs_csv(cli.hutubs_csv.as_deref(), env_value.as_deref())
        .map_err(ScanError::General)?;
    let profile =
        hutubs_profile(cli.head_circ_cm, cli.head_width_cm).map_err(ScanError::General)?;
    let table = AnthropometryTable::from_path(&csv).map_err(|e| {
        ScanError::General(format!("cannot parse HUTUBS CSV `{}`: {e}", csv.display()))
    })?;
    println!(
        "HUTUBS table: {} listeners (`{}`)",
        table.len(),
        csv.display()
    );
    for t in profile.terms() {
        println!(
            "  profile: {} = {:.2} cm (weight {:.1})",
            t.column, t.target, t.weight
        );
    }
    let hits = table
        .rank(&profile, hutubs_exclusions(), cli.top_k)
        .map_err(|e| ScanError::General(format!("HUTUBS ranking failed: {e}")))?;
    let matched = hits.first().map(|hit| hit.subject_id);
    for hit in &hits {
        println!("pp{:02} distance={:.4}", hit.subject_id, hit.distance);
    }
    progress.end_stage();
    if let Some(out) = &cli.sofa_out {
        let Some(subject_id) = matched else {
            return Err(ScanError::General(
                "--sofa-out: the HUTUBS ranking returned no subject".to_string(),
            ));
        };
        progress.begin("write ITD-customised measured SOFA");
        export_matched_hutubs_sofa(
            &table,
            subject_id,
            &csv,
            out,
            cli.head_circ_cm,
            cli.head_width_cm,
        )?;
        progress.end_stage();
    }
    if let Some(dir) = &cli.sofa_out_dir {
        if matched.is_none() {
            return Err(ScanError::General(
                "--sofa-out-dir: the HUTUBS ranking returned no subject".to_string(),
            ));
        }
        progress.begin("write the ranked ITD-customised measured SOFA set");
        fs::create_dir_all(dir).map_err(|e| {
            ScanError::General(format!(
                "--sofa-out-dir: cannot create `{}`: {e}",
                dir.display()
            ))
        })?;
        for hit in &hits {
            let out = dir.join(format!("pp{:02}_matched.sofa", hit.subject_id));
            export_matched_hutubs_sofa(
                &table,
                hit.subject_id,
                &csv,
                &out,
                cli.head_circ_cm,
                cli.head_width_cm,
            )?;
        }
        progress.end_stage();
    }
    progress.summary(&format!(
        "{} listeners, {}",
        table.len(),
        match matched {
            Some(id) => format!("matched pp{id:02}"),
            None => "no subject matched".to_string(),
        }
    ));
    Ok(())
}

/// Measured-set file names a HUTUBS subject may ship under, most preferred first. The
/// official HUTUBS distribution uses `ppN_HRIRs_measured.sofa`; this repo's unpacked sets use
/// the deflate-friendly `ppN_HRIRs_measured_uncompressed.sofa`, which wins when both exist.
const HUTUBS_SOFA_SUFFIXES: [&str; 2] =
    ["_HRIRs_measured_uncompressed.sofa", "_HRIRs_measured.sofa"];

/// Find the measured SOFA set for one HUTUBS subject in `$ABRAS_HUTUBS_SOFA_DIR`, or next to
/// the CSV when the variable is unset. Accepts both `ppN_HRIRs_measured.sofa` (official) and
/// `ppN_HRIRs_measured_uncompressed.sofa` (repo), preferring the uncompressed one.
fn resolve_hutubs_sofa(csv: &Path, subject_id: u32) -> Result<PathBuf, String> {
    resolve_hutubs_sofa_in(
        csv,
        subject_id,
        std::env::var_os("ABRAS_HUTUBS_SOFA_DIR").as_deref(),
    )
}

/// Inner resolver taking the raw override value, so the empty-means-unset rule is testable
/// without mutating the process environment. A present-but-empty `ABRAS_HUTUBS_SOFA_DIR`
/// falls back to the CSV's own directory, matching every other empty `ABRAS_*` path override
/// (`abras_core::probe::resolve_override`); only a non-empty value names the search directory.
fn resolve_hutubs_sofa_in(
    csv: &Path,
    subject_id: u32,
    env_dir: Option<&std::ffi::OsStr>,
) -> Result<PathBuf, String> {
    let dir = env_dir
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| csv.parent().unwrap_or_else(|| Path::new(".")).to_path_buf());
    let entries = fs::read_dir(&dir)
        .map_err(|e| format!("cannot read HUTUBS SOFA directory `{}`: {e}", dir.display()))?;
    let mut paths: Vec<(usize, PathBuf)> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter_map(|path| {
            let name = path.file_name()?.to_str()?;
            let id = name
                .strip_prefix("pp")?
                .split('_')
                .next()?
                .parse::<u32>()
                .ok()?;
            if id != subject_id {
                return None;
            }
            let rank = HUTUBS_SOFA_SUFFIXES
                .iter()
                .position(|suffix| name.ends_with(suffix))?;
            Some((rank, path))
        })
        .collect();
    paths.sort();
    paths
        .into_iter()
        .next()
        .map(|(_, path)| path)
        .ok_or_else(|| {
            format!(
                "matched HUTUBS subject pp{subject_id} has no measured SOFA \
             (`pp{subject_id}_HRIRs_measured.sofa` or \
             `pp{subject_id}_HRIRs_measured_uncompressed.sofa`) in `{}`; set \
             ABRAS_HUTUBS_SOFA_DIR to the directory holding the HUTUBS measured sets",
                dir.display()
            )
        })
}

/// Write the matched subject's measured HRIRs as an ITD-customized SOFA file.
///
/// The target is a **dimensionless rescale of the subject's own measured radius**:
/// `target = source_eff * (user dimension / matched row's same dimension)`, preferring the
/// user's `--head-width-cm` against the row's `x1` and falling back to `--head-circ-cm`
/// against `x16`. A self-match is therefore an exact factor-1.0 identity. The previous target
/// (`row x1 / 200`) mixed a geometric half-width with the Woodworth acoustic effective radius
/// derived from the measured ITD, so even a self-match compressed the subject's own ITD by
/// ~13.5 %.
///
/// `ABRAS_SABOTAGE_HUTUBS_ROW_RADIUS=1` restores the old `row x1 / 200` target (red self-match
/// test); `ABRAS_SABOTAGE_HUTUBS_SOFA_RADIUS` forces a fixed 0.09 m target.
fn export_matched_hutubs_sofa(
    table: &AnthropometryTable,
    subject_id: u32,
    csv: &Path,
    out: &Path,
    head_circ_cm: Option<f64>,
    head_width_cm: Option<f64>,
) -> Result<(), ScanError> {
    let row = table.subject(subject_id).ok_or_else(|| {
        ScanError::General(format!(
            "matched HUTUBS subject pp{subject_id} is missing from the table"
        ))
    })?;
    let (user_cm, column, flag, meaning) = if let Some(width) = head_width_cm {
        (width, "x1", "--head-width-cm", "head width x1")
    } else if let Some(circ) = head_circ_cm {
        (circ, "x16", "--head-circ-cm", "head circumference x16")
    } else {
        return Err(ScanError::General(
            "--sofa-out needs --head-width-cm or --head-circ-cm: the matched row's own geometry \
             is not the user's head, so the ITD target cannot be scaled without a measurement"
                .to_string(),
        ));
    };
    let row_cm = row.value(column).map_err(|e| {
        ScanError::General(format!(
            "matched HUTUBS subject pp{subject_id} has no usable {meaning} for the ITD target: {e}"
        ))
    })?;
    if !(row_cm.is_finite() && row_cm > 0.0) {
        return Err(ScanError::General(format!(
            "matched HUTUBS subject pp{subject_id} has an unusable {meaning} {row_cm} for the \
             ITD target"
        )));
    }
    let ratio = user_cm / row_cm;
    let source_path = resolve_hutubs_sofa(csv, subject_id).map_err(ScanError::General)?;
    let mut sofa = abras_core::sofa::read_sofa_file(&source_path).map_err(|e| {
        ScanError::General(format!(
            "cannot read measured SOFA `{}`: {e}",
            source_path.display()
        ))
    })?;
    let source_radius_m = abras_core::plus::derive_effective_radius_m(&sofa).map_err(|e| {
        ScanError::General(format!(
            "`{}`: cannot derive the source head radius: {e}",
            source_path.display()
        ))
    })?;
    let target_radius_m = if hutubs_row_radius_sabotage() {
        // SABOTAGE (env-gated, test-only): the old geometric row-x1 target, which ignores the
        // user's measurement and mixes half-width with the Woodworth acoustic radius.
        let row_x1 = row.value("x1").map_err(|e| {
            ScanError::General(format!(
                "matched HUTUBS subject pp{subject_id} has no usable x1 (head width): {e}"
            ))
        })?;
        row_x1 / 200.0
    } else if hutubs_sofa_radius_sabotage() {
        // SABOTAGE (env-gated, test-only): fixed target instead of the user-scaled one.
        0.09
    } else {
        source_radius_m * ratio
    };
    abras_core::sofa::customize_sofa_itd(&mut sofa, target_radius_m, source_radius_m)
        .map_err(|e| ScanError::General(format!("ITD customization failed: {e}")))?;
    abras_core::sofa::write_sofa_file(out, &sofa)
        .map_err(|e| ScanError::General(format!("cannot write `{}`: {e}", out.display())))?;
    println!(
        "SOFA: {} directions, {} taps/ear, {:.0} Hz",
        sofa.m, sofa.n, sofa.sampling_rate_hz
    );
    println!(
        "  pp{subject_id}: {flag} {user_cm:.2} cm vs matched {column} {row_cm:.2} cm \
         (ratio {ratio:.4}) -> ITD target {target_radius_m:.4} m (source r_eff {source_radius_m:.4} m)"
    );
    println!("  wrote {}", out.display());
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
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
                        "abras-scan warning: --cuda-precision {} is unavailable on {} ({}); \
                         using {}",
                        requested.short_tag(),
                        rt.info.name,
                        rt.compiled_arch,
                        active.short_tag()
                    );
                }
            }
            Err(e) => eprintln!(
                "abras-scan warning: --cuda requested but the CUDA runtime could not start \
                 ({e}); running the CPU pipeline"
            ),
        }
        #[cfg(not(feature = "cuda"))]
        eprintln!(
            "abras-scan warning: --cuda requested but this binary was built without the \
             `cuda` feature; running the CPU pipeline"
        );
    }
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(ScanError::RealInputRefused(msg)) => {
            eprintln!("abras-scan refused real-input export (exit 2): {msg}");
            ExitCode::from(2)
        }
        Err(ScanError::ProbeRefused(msg)) => {
            eprintln!(
                "abras-scan refused FMM-BEM 2 kHz probe (exit 3; the scanned mesh was still \
                 exported): {msg}"
            );
            ExitCode::from(3)
        }
        Err(ScanError::General(msg)) => {
            eprintln!("abras-scan error: {msg}");
            ExitCode::FAILURE
        }
    }
}

/// True for a file name one of the scan front ends accepts as a capture.
fn is_capture_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|ext| {
            ext.eq_ignore_ascii_case("dng")
                || ext.eq_ignore_ascii_case("jpg")
                || ext.eq_ignore_ascii_case("jpeg")
                || ext.eq_ignore_ascii_case("png")
        })
        .unwrap_or(false)
}

/// The capture files in one directory argument, sorted.
///
/// An entry that cannot be read is an error, not a silent omission: a scan that
/// quietly loses a frame reconstructs from a capture set the user never chose,
/// and nothing downstream can tell. The entry iterator is a parameter so the
/// refusal is testable without provoking a real `readdir` failure.
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_SCAN_DROP_DIR_ERRORS` skips
/// the unreadable entry, restoring the old silent omission so the refusal test
/// can be shown red.
fn collect_capture_paths<I>(dir: &Path, entries: I) -> Result<Vec<PathBuf>, ScanError>
where
    I: Iterator<Item = std::io::Result<std::fs::DirEntry>>,
{
    let mut files = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                if scan_drop_dir_errors_sabotage() {
                    continue;
                }
                return Err(ScanError::General(format!(
                    "cannot read an entry of directory `{}`: {error}",
                    dir.display()
                )));
            }
        };
        let path = entry.path();
        if is_capture_extension(&path) {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn collect_dng_paths(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, ScanError> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_dir() {
            let entries = fs::read_dir(p).map_err(|e| {
                ScanError::General(format!("cannot read dir `{}`: {e}", p.display()))
            })?;
            files.extend(collect_capture_paths(p, entries)?);
        } else {
            files.push(p.clone());
        }
    }
    Ok(files)
}

/// Schema tag for the scan handoff sidecar written next to `--out`.
const SCAN_SIDECAR_SCHEMA: &str = "abras.scan.sidecar.v1";

/// Schema tag for the ear-graft sidecar written next to the fused head's `--out`.
const GRAFT_SIDECAR_SCHEMA: &str = "abras.graft.sidecar.v1";

/// Human-readable description embedded in every sidecar, so the artifact documents itself.
const SCAN_SIDECAR_DOC: &str = "object_centroid: subtract it from camera-frame landmark points \
     to reach the saved mesh frame (p_mesh = p_camera - object_centroid); cams[i]: frame id, \
     R and t with X_cam = R * X_world + t, fx/fy/cx/cy intrinsics and rolling-shutter state; \
     inputs: the source captures that supplied the frames. Re-triangulate the 11 ear landmarks \
     from a landmark-seed JSON against these cameras, then apply the centroid shift.";

/// Human-readable description embedded in the ear-graft sidecar, whose per-ear handoffs nest
/// the same scan fields one level down under `ears[i]`.
const GRAFT_SIDECAR_DOC: &str = "skull: the HUTUBS ellipsoid dimensions in cm used for the \
     graft; ears[i]: one handoff per ear with side, frame_count, inputs, object_centroid and \
     cams. p_mesh = p_camera - object_centroid maps a re-triangulated landmark into that ear's \
     mesh frame; cams[j]: frame id, R and t with X_cam = R * X_world + t, fx/fy/cx/cy \
     intrinsics and rolling-shutter state.";

/// Test-only perturbation: `ABRAS_SABOTAGE_SCAN_SIDECAR_DROP=1` skips writing the sidecar, so
/// the file-read tests go red. `#[cfg(test)]`-split so the release binary carries neither the
/// read nor the literal.
#[cfg(test)]
fn scan_sidecar_dropped() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_SCAN_SIDECAR_DROP")
}

#[cfg(not(test))]
#[inline]
fn scan_sidecar_dropped() -> bool {
    false
}

/// Serialize one camera: frame id, pose, intrinsics and rolling-shutter state.
fn camera_json(frame: usize, cam: &RollingShutterCamera) -> serde_json::Value {
    serde_json::json!({
        "frame": frame,
        "rot": cam.rot,
        "trans": cam.trans,
        "omega_rad_s": cam.omega_rad_s,
        "vel_m_s": cam.vel_m_s,
        "fx": cam.fx,
        "fy": cam.fy,
        "cx": cam.cx,
        "cy": cam.cy,
        "width": cam.width,
        "height": cam.height,
        "vcm_focal_scale": cam.vcm_focal_scale,
        "rolling_shutter_skew_s": cam.rolling_shutter_skew_s,
        "ois_shift_px": cam.ois_shift_px,
    })
}

/// Serialize the reconstruction's landmark handoff: the object centroid, the per-camera
/// pose/intrinsics/rolling-shutter state and the source frame ids.
///
/// A later run can reload the same inputs, re-triangulate the 11 ear landmarks from a
/// landmark-seed JSON against these cameras, and shift them into the saved mesh frame with
/// `p_mesh = p_camera - object_centroid`. An empty camera list — the state the core's
/// `ABRAS_SABOTAGE_CLEAR_SCAN_CAMS=1` forces — is refused: a camera-less sidecar cannot be
/// re-triangulated and must not be persisted as if it could.
fn scan_sidecar_json(
    cams: &[RollingShutterCamera],
    object_centroid: [f64; 3],
    frame_width: usize,
    frame_height: usize,
    inputs: &[String],
) -> Result<serde_json::Value, ScanError> {
    if cams.is_empty() {
        return Err(ScanError::General(
            "the reconstruction returned no bundle cameras, so the scan handoff sidecar could \
             not be re-triangulated; refusing to persist a camera-less artifact \
             (ABRAS_SABOTAGE_CLEAR_SCAN_CAMS=1 forces this state in the core)"
                .into(),
        ));
    }
    if !object_centroid.iter().all(|c| c.is_finite()) {
        return Err(ScanError::General(format!(
            "the scan handoff has a non-finite object centroid {object_centroid:?}"
        )));
    }
    let cams_json: Vec<serde_json::Value> = cams
        .iter()
        .enumerate()
        .map(|(frame, cam)| camera_json(frame, cam))
        .collect();
    Ok(serde_json::json!({
        "schema": SCAN_SIDECAR_SCHEMA,
        "model_version": 1,
        "schema_doc": SCAN_SIDECAR_DOC,
        "frame_count": cams.len(),
        "frame_width": frame_width,
        "frame_height": frame_height,
        "object_centroid": object_centroid,
        "cams": cams_json,
        "inputs": inputs,
    }))
}

/// Write `text` to `path` through a same-directory temp file and a rename, so a
/// reader — or a kill — sees either no file (or the old one) or the complete
/// document, never half a sidecar. The handoff files are the only record of the
/// cameras that reconstructed a mesh, so a truncated one cannot be repaired.
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_SCAN_SIDECAR_INPLACE`
/// writes the destination in place with a pause between the halves; the
/// sidecar-atomicity test must go red under it.
fn write_sidecar_text(path: &Path, text: &str) -> std::io::Result<()> {
    if scan_sidecar_inplace_sabotage() {
        use std::io::Write as _;
        let mut file = fs::File::create(path)?;
        let (first, second) = text.as_bytes().split_at(text.len() / 2);
        file.write_all(first)?;
        file.flush()?;
        std::thread::sleep(std::time::Duration::from_millis(250));
        file.write_all(second)?;
        file.flush()?;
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
    fs::write(&tmp, text)?;
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Write the scan handoff sidecar next to the OBJ (`head.obj` -> `head.scan.json`).
fn write_scan_sidecar(
    cams: &[RollingShutterCamera],
    object_centroid: [f64; 3],
    out_path: &Path,
    frame_width: usize,
    frame_height: usize,
    inputs: &[String],
) -> Result<PathBuf, ScanError> {
    let sidecar_path = out_path.with_extension("scan.json");
    if scan_sidecar_dropped() {
        return Ok(sidecar_path);
    }
    let value = scan_sidecar_json(cams, object_centroid, frame_width, frame_height, inputs)?;
    let text = serde_json::to_string_pretty(&value).map_err(|e| {
        ScanError::General(format!(
            "cannot serialize the scan handoff sidecar for `{}`: {e}",
            out_path.display()
        ))
    })?;
    write_sidecar_text(&sidecar_path, &text).map_err(|e| {
        ScanError::General(format!(
            "cannot write the scan handoff sidecar `{}`: {e}",
            sidecar_path.display()
        ))
    })?;
    Ok(sidecar_path)
}

/// One ear's reconstruction handoff, kept for the ear-graft sidecar so a later run can
/// re-triangulate that ear's landmarks from a new seed JSON without re-running the scan.
struct EarScanHandoff {
    side: String,
    object_centroid: [f64; 3],
    frame_width: usize,
    frame_height: usize,
    cams: Vec<RollingShutterCamera>,
    inputs: Vec<String>,
}

impl EarScanHandoff {
    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "side": self.side,
            "frame_count": self.cams.len(),
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "object_centroid": self.object_centroid,
            "cams": self
                .cams
                .iter()
                .enumerate()
                .map(|(frame, cam)| camera_json(frame, cam))
                .collect::<Vec<_>>(),
            "inputs": self.inputs,
        })
    }
}

/// Serialize the ear-graft handoff: the skull dimensions in centimetres and both ears'
/// scan handoffs. Refuses a camera-less ear for the same reason as [`scan_sidecar_json`].
fn graft_sidecar_json(
    ears: &[EarScanHandoff],
    x1_cm: f64,
    x2_cm: f64,
    x3_cm: f64,
) -> Result<serde_json::Value, ScanError> {
    if ears.len() != 2 {
        return Err(ScanError::General(format!(
            "the ear-graft handoff needs exactly two ears, got {}",
            ears.len()
        )));
    }
    for ear in ears {
        if ear.cams.is_empty() {
            return Err(ScanError::General(format!(
                "the {} ear reconstruction returned no bundle cameras, so the graft handoff \
                 could not be re-triangulated; refusing to persist a camera-less artifact \
                 (ABRAS_SABOTAGE_CLEAR_SCAN_CAMS=1 forces this state in the core)",
                ear.side
            )));
        }
        if !ear.object_centroid.iter().all(|c| c.is_finite()) {
            return Err(ScanError::General(format!(
                "the {} ear handoff has a non-finite object centroid {:?}",
                ear.side, ear.object_centroid
            )));
        }
    }
    Ok(serde_json::json!({
        "schema": GRAFT_SIDECAR_SCHEMA,
        "model_version": 1,
        "schema_doc": GRAFT_SIDECAR_DOC,
        "skull": {
            "x1_cm": x1_cm,
            "x2_cm": x2_cm,
            "x3_cm": x3_cm,
        },
        "ears": ears.iter().map(EarScanHandoff::to_json).collect::<Vec<_>>(),
    }))
}

/// Write the ear-graft handoff sidecar next to the fused head OBJ
/// (`head.obj` -> `head.graft.json`; a distinct name from the plain scan's `head.scan.json`,
/// because the two files carry different schemas).
fn write_graft_sidecar(
    ears: &[EarScanHandoff],
    x1_cm: f64,
    x2_cm: f64,
    x3_cm: f64,
    out_path: &Path,
) -> Result<PathBuf, ScanError> {
    let sidecar_path = out_path.with_extension("graft.json");
    if scan_sidecar_dropped() {
        return Ok(sidecar_path);
    }
    let value = graft_sidecar_json(ears, x1_cm, x2_cm, x3_cm)?;
    let text = serde_json::to_string_pretty(&value).map_err(|e| {
        ScanError::General(format!(
            "cannot serialize the ear-graft handoff sidecar for `{}`: {e}",
            out_path.display()
        ))
    })?;
    write_sidecar_text(&sidecar_path, &text).map_err(|e| {
        ScanError::General(format!(
            "cannot write the ear-graft handoff sidecar `{}`: {e}",
            sidecar_path.display()
        ))
    })?;
    Ok(sidecar_path)
}

/// Deserialize one camera from a scan handoff sidecar (the inverse of the writer; test-only,
/// used to prove the artifact is sufficient to re-triangulate).
#[cfg(test)]
fn camera_from_sidecar_json(value: &serde_json::Value) -> Result<RollingShutterCamera, ScanError> {
    let field = |name: &str| -> Result<serde_json::Value, ScanError> {
        value
            .get(name)
            .cloned()
            .ok_or_else(|| ScanError::General(format!("scan sidecar camera is missing `{name}`")))
    };
    let parse3 = |name: &str| -> Result<[f64; 3], ScanError> {
        serde_json::from_value(field(name)?)
            .map_err(|e| ScanError::General(format!("scan sidecar camera `{name}`: {e}")))
    };
    let rot: [[f64; 3]; 3] = serde_json::from_value(field("rot")?)
        .map_err(|e| ScanError::General(format!("scan sidecar camera `rot`: {e}")))?;
    let ois_shift_px: [f64; 2] = serde_json::from_value(field("ois_shift_px")?)
        .map_err(|e| ScanError::General(format!("scan sidecar camera `ois_shift_px`: {e}")))?;
    let scalar = |name: &str| -> Result<f64, ScanError> {
        field(name)?.as_f64().ok_or_else(|| {
            ScanError::General(format!("scan sidecar camera `{name}` must be a number"))
        })
    };
    Ok(RollingShutterCamera {
        rot,
        trans: parse3("trans")?,
        omega_rad_s: parse3("omega_rad_s")?,
        vel_m_s: parse3("vel_m_s")?,
        fx: scalar("fx")?,
        fy: scalar("fy")?,
        cx: scalar("cx")?,
        cy: scalar("cy")?,
        width: scalar("width")?,
        height: scalar("height")?,
        vcm_focal_scale: scalar("vcm_focal_scale")?,
        rolling_shutter_skew_s: scalar("rolling_shutter_skew_s")?,
        ois_shift_px,
    })
}

/// Honest stderr progress for the long scan phases. stdout stays the machine-readable report;
/// stderr carries one `[stage i/N] what` line per phase, per-frame ticks only when stderr is a
/// TTY (a concrete loop is actually running), and a final `[progress]` summary with the
/// wall-clock total and caller-supplied counts. No fake iteration ticks: a monolithic core
/// call gets its start line and its measured wall time, nothing else.
///
/// `ABRAS_SABOTAGE_SCAN_PROGRESS_SILENT=1` suppresses every line, turning the stage-line test
/// red.
struct StageReporter {
    total: usize,
    index: usize,
    tty: bool,
    silent: bool,
    started: Instant,
    stage_started: Instant,
    stages: Vec<(String, Duration)>,
    capture: Option<Vec<u8>>,
}

impl StageReporter {
    fn new(total: usize) -> Self {
        Self::build(total, std::io::stderr().is_terminal(), None)
    }

    #[cfg(test)]
    fn captured(total: usize, tty: bool) -> Self {
        Self::build(total, tty, Some(Vec::new()))
    }

    fn build(total: usize, tty: bool, capture: Option<Vec<u8>>) -> Self {
        let silent = progress_silent_sabotage();
        let now = Instant::now();
        Self {
            total,
            index: 0,
            tty,
            silent,
            started: now,
            stage_started: now,
            stages: Vec::with_capacity(total),
            capture,
        }
    }

    /// Open a phase with its one stage line: `[stage i/N] what`.
    fn begin(&mut self, what: &str) {
        self.index += 1;
        self.stage_started = Instant::now();
        self.stages.push((what.to_string(), Duration::ZERO));
        let (index, total) = (self.index, self.total);
        self.emit(&format!("[stage {index}/{total}] {what}"));
    }

    /// Record the open phase's wall time; no second line (the opening line named it).
    fn end_stage(&mut self) {
        if let Some(last) = self.stages.last_mut() {
            last.1 = self.stage_started.elapsed();
        }
    }

    /// Per-frame progress for a loop this process is actually running; TTY-only, so a piped
    /// stderr stays one line per stage.
    fn tick(&mut self, what: &str, done: usize, total: usize) {
        if !self.tty {
            return;
        }
        self.emit(&format!("  {what}: {done}/{total}"));
    }

    /// Final summary: stages completed, measured wall time, the slowest phase, and the
    /// caller's real counts.
    fn summary(&mut self, detail: &str) {
        let elapsed = self.started.elapsed().as_secs_f64();
        let (index, total) = (self.index, self.total);
        let slowest = self
            .stages
            .iter()
            .max_by(|a, b| a.1.cmp(&b.1))
            .map(|(name, time)| format!("slowest `{name}` {:.1} s; ", time.as_secs_f64()))
            .unwrap_or_default();
        self.emit(&format!(
            "[progress] {index}/{total} stages in {elapsed:.1} s ({slowest}{detail})"
        ));
    }

    #[cfg(test)]
    fn text(&self) -> String {
        String::from_utf8_lossy(self.capture.as_deref().unwrap_or(&[])).into_owned()
    }

    fn emit(&mut self, line: &str) {
        if self.silent {
            return;
        }
        match &mut self.capture {
            Some(buf) => {
                buf.extend_from_slice(line.as_bytes());
                buf.push(b'\n');
            }
            None => eprintln!("{line}"),
        }
    }
}

/// Cap on the estimated complex multiply-adds the 2 kHz reciprocal probe may
/// spend (both ears, up to `BemOperatorPolicy::max_gmres_iters` each).
///
/// Set above every certified small-mesh solve (the 2048-element sphere at
/// 16 kHz plans 4.2e9 MACs for both ears under the sampled-rank projection) and
/// below the capture-scale 2 kHz solve on a 32,768-face head: selection now
/// certifies ACA there at 4.57e11 MACs (454M per matvec), and the p=1 FMM
/// best-effort alternative plans 5.57e10 MACs (503 applications per ear,
/// ~85 min per ear in a debug build). A refused probe leaves the
/// already-exported mesh on disk and exits 3.
const SCAN_PROBE_MAX_TOTAL_MACS: u128 = 10_000_000_000;

/// Guard the FMM-BEM 2 kHz probe before it can spend the lane's wall clock in
/// GMRES: refuse an operator that is not certified against the policy's 1.5 dB
/// HRTF target, or an estimated solve over [`SCAN_PROBE_MAX_TOTAL_MACS`]. The
/// plan allocates no operator; selection factorises a bounded sample of ACA
/// blocks (`AcaSampleParams`) and walks the octree it already builds.
fn plan_scan_probe(solver: &FmmBemSolver, c_air: f64) -> Result<BemSolvePlan, BemPlanRefusal> {
    let policy = BemOperatorPolicy::default();
    let budget = BemSolveBudget {
        max_total_macs: SCAN_PROBE_MAX_TOTAL_MACS,
        require_certified_operator: true,
    };
    solver.plan_reciprocal_hrtfs(2000.0, c_air, 2, &policy, &budget)
}

/// The standard scan path's refusal diagnostic, printed once after the mesh export, and the
/// error `main` maps to exit code 3. Shared so the ear-graft path refuses in the same words.
fn probe_refusal_error(refusal: &BemPlanRefusal) -> ScanError {
    println!("FMM-BEM 2 kHz  : REFUSED before solving - {refusal}");
    ScanError::ProbeRefused(format!("{refusal}"))
}

#[allow(clippy::too_many_arguments)]
fn print_and_export_result(
    out: &ScanPipelineOutput,
    c_air: f64,
    out_path: Option<&Path>,
    label: &str,
    use_cuda: bool,
    frame_width: usize,
    frame_height: usize,
    inputs: &[String],
    progress: &mut StageReporter,
) -> Result<(), ScanError> {
    println!(
        "Stage 1 Anchor  : {} | scale={:.4} mm/px | residual={:.6} mm | privacy_mask={}",
        out.anchor.kind,
        out.anchor.meters_per_pixel * 1e3,
        out.anchor.fit_residual_mm,
        out.anchor.privacy_masked
    );
    if let Some(tag) = out.anchor.tag36h11 {
        println!(
            "Stage 1 Fiducial: tag36h11 id={} (rotation={})",
            tag.id, tag.rotation
        );
    }
    println!(
        "Stage 2 BA      : Schur {} | RMS {:.3} -> {:.4} px | VCM +-{:.2}% f | scale err {:.3} mm | accepted LM steps {}",
        out.ba_report.schur_backend,
        out.ba_report.initial_rms_px,
        out.ba_report.final_rms_px,
        out.ba_report.max_vcm_breathing_pct,
        out.ba_report.metric_scale_error_mm,
        out.ba_report.iterations
    );
    println!(
        "Stage 3-4 Mesh  : {} verts, {} tris, watertight={} (boundary={}, w={:.4}), max_edge={:.2} mm ({label})",
        out.mesh_stats.vertices,
        out.mesh_stats.faces,
        out.mesh_stats.is_watertight,
        out.mesh_stats.boundary_edges,
        out.mesh_stats.center_winding,
        out.mesh_stats.max_edge_m * 1e3
    );
    // The pipeline returns `Ok` only when the acoustic edge bound was met within the face
    // budget (`try_adaptive_acoustic_remesh_with_budget` errors otherwise), so there is no
    // unmet-budget state to warn about here.
    println!(
        "Remesh budget   : requested <= {} tris | achieved {} | edge bound met",
        out.remesh_report.requested_max_faces, out.remesh_report.achieved_faces
    );
    // Export the scanned mesh BEFORE the probe: a refused probe must not cost the
    // caller the reconstruction. A refusal below therefore leaves a valid OBJ and
    // sidecar on disk and exits 3.
    if let Some(p) = out_path {
        progress.begin("export watertight OBJ + scan handoff sidecar");
        fs::write(p, out.mesh.to_obj_string())
            .map_err(|e| ScanError::General(format!("cannot write OBJ `{}`: {e}", p.display())))?;
        let sidecar = write_scan_sidecar(
            &out.cams,
            out.object_centroid,
            p,
            frame_width,
            frame_height,
            inputs,
        )?;
        println!("Wrote scan handoff sidecar to `{}`", sidecar.display());
        println!("Wrote watertight acoustic head mesh to `{}`", p.display());
        progress.end_stage();
    }

    // Guard the probe before it can spend the lane's wall clock in GMRES. At the
    // capture scale (n ~ 35k, 2 kHz, up to 500 iterations per ear) the solve does
    // not fit this run's work budget, and the policy's best-effort fallback is not
    // certified against the 1.5 dB target; refuse with the estimate attached
    // instead of being killed by an external timeout mid-solve.
    let plan = match plan_scan_probe(&out.solver, c_air) {
        Ok(plan) => plan,
        Err(refusal) => return Err(probe_refusal_error(&refusal)),
    };
    println!(
        "FMM-BEM 2 kHz plan: n={} operator={} certified={} matvec_macs={} total_macs={} (budget {})",
        plan.unknowns,
        plan.choice.operator.label(),
        plan.choice.meets_target,
        plan.matvec_macs,
        plan.total_macs,
        SCAN_PROBE_MAX_TOTAL_MACS
    );
    progress.begin("FMM-BEM 2 kHz reciprocal HRTF probe (both ears)");
    let hl = out.solver.solve_reciprocal_hrtfs_with_cuda(
        2000.0,
        c_air,
        &[[0.0, 2.0, 0.0]],
        out.solver.left_ear_elem,
        true,
        use_cuda,
    )[0];
    let hr = out.solver.solve_reciprocal_hrtfs_with_cuda(
        2000.0,
        c_air,
        &[[0.0, 2.0, 0.0]],
        out.solver.right_ear_elem,
        true,
        use_cuda,
    )[0];
    let ild = 20.0 * (hl.norm() / hr.norm().max(1e-12)).log10();
    println!(
        "FMM-BEM 2 kHz   : |H_L|={:.4}, |H_R|={:.4}, ILD={:+.2} dB (in-memory handoff verified)",
        hl.norm(),
        hr.norm(),
        ild
    );
    progress.end_stage();
    Ok(())
}

fn run(cli: &Cli) -> Result<(), ScanError> {
    // HUTUBS matching is independent of capture; with no capture input it is the whole job.
    // An ear-graft capture is still capture: `--match-hutubs --left-burst/--right-burst`
    // ranks first, then falls through to `run_ear_graft` below.
    if cli.match_hutubs {
        run_hutubs_match(cli)?;
        if cli.dng.is_empty()
            && cli.burst.is_none()
            && cli.left_burst.is_none()
            && cli.right_burst.is_none()
        {
            return Ok(());
        }
    } else if cli.hutubs_csv.is_some() || cli.head_circ_cm.is_some() || cli.head_width_cm.is_some()
    {
        eprintln!(
            "abras-scan warning: --hutubs-csv/--head-circ-cm/--head-width-cm have no effect \
             without --match-hutubs"
        );
    }
    if cli.card_corners.is_some() && !cli.anchor.is_payment_card() {
        return Err(ScanError::General(
            "--card-corners only applies to a payment-card anchor: --anchor russian-card, \
             russian-card-vertical, us-card, us-card-vertical, eu-card or eu-card-vertical"
                .into(),
        ));
    }
    let atm = atmosphere_from_cli(cli);
    atm.validate()
        .map_err(|e| ScanError::General(format!("atmosphere: {e}")))?;
    let c_air = atm.speed_of_sound_m_s();
    println!("Atmosphere      : {}", atm.summary());
    // The TSDF fusion budget is a cube (`MAX_TSDF_VOXELS = 192^3`). Honour any request up to
    // that ceiling; only the budget may lower it, and that is printed rather than silent.
    let (grid_res, grid_budget_limited) = budgeted_grid_res(cli.grid_res);
    if grid_budget_limited {
        println!(
            "TSDF grid: requested {0}^3 exceeds the {1}^3 voxel budget ({2} voxels); using {1}^3",
            cli.grid_res,
            (abras_core::scan::MAX_TSDF_VOXELS as f64).cbrt().round() as usize,
            abras_core::scan::MAX_TSDF_VOXELS
        );
    }

    // 1. Optional factory optical calibration profile (`--ref-opcodes`)
    let mut ref_meta: Option<DngMetadata> = None;
    if let Some(ref p) = cli.ref_opcodes {
        let meta = parse_dng_file(p)?;
        println!(
            "Loaded factory OpcodeList3 profile from `{}` (warp={}, vignette={})",
            p.display(),
            meta.warp_rectilinear.is_some(),
            meta.vignette.is_some()
        );
        ref_meta = Some(meta);
    }

    // 2. Real capture inspect / multi-view reconstruction path (DNG, JPEG, or PNG)
    let dng_files = collect_dng_paths(&cli.dng)?;
    if !dng_files.is_empty() {
        let (first_prefix, first_n) = read_prefix(&dng_files[0])?;
        let first_prefix = &first_prefix[..first_n];
        let first_is_tiff = is_tiff_container(first_prefix);
        let first_meta = if first_is_tiff {
            let m = parse_dng_file(&dng_files[0])?;
            print!("{}", m.honesty_report_measured(dng_files.len(), None, None));
            Some(m)
        } else {
            None
        };
        // EXIF intrinsics for a still-image capture come from the JPEG APP1 / PNG eXIf blob.
        // A corrupt blob is reported and falls through to the 0.9*max(w,h) heuristic.
        let still_exif: Option<ExifStillIntrinsics> = if first_is_tiff {
            None
        } else {
            match still_exif_from_file(&dng_files[0]) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!(
                        "abras-scan warning: EXIF parse failed for `{}`: {e}; using the \
                         0.9*max(w,h) fallback",
                        dng_files[0].display()
                    );
                    None
                }
            }
        };
        if !first_is_tiff {
            let kind = match still_container(first_prefix) {
                Some(abras_core::dng::StillContainer::Png) => "PNG",
                _ => "JPEG",
            };
            let orientation = still_exif
                .as_ref()
                .and_then(|e| e.orientation)
                .and_then(abras_core::dng::ExifOrientation::from_tag);
            match abras_core::dng::still_dimensions_from_file(&dng_files[0]) {
                Ok((w, h)) => {
                    // Canonical (post-orientation) dimensions: tags 5..=8 swap the axes.
                    let (display_w, display_h) = match orientation {
                        Some(o) if o.swaps_axes() => (h, w),
                        _ => (w, h),
                    };
                    let orient_txt = match orientation {
                        Some(o) => format!(" | orientation={} ({})", o.tag(), o.name()),
                        None => String::new(),
                    };
                    let src = still_exif
                        .as_ref()
                        .and_then(|e| e.intrinsics_px_canonical(display_w, display_h))
                        .map(|(fx, fy, s)| format!("fx={fx:.2} px fy={fy:.2} px ({s})"))
                        .unwrap_or_else(|| {
                            "no EXIF focal metadata (0.9*max(w,h) fallback)".to_string()
                        });
                    println!(
                        "Still ingest    : {kind} {display_w}x{display_h}{orient_txt} | {src}"
                    );
                }
                Err(e) => {
                    println!("Still ingest    : `{}` ({e})", dng_files[0].display());
                }
            }
        }
        // `first_meta` stays alive for the intrinsics lookup below; `ref_meta` (which may be
        // the unrelated `--ref-opcodes` DNG) gets a clone only when it is still empty.
        if ref_meta.is_none() {
            ref_meta = first_meta.clone();
        }

        if let Some(ref out_path) = cli.out {
            if dng_files.len() < 2 {
                return Err(ScanError::RealInputRefused(format!(
                    "cannot reconstruct a 3D head mesh from a single capture (`{}`). \
                     Provide >= 2 multi-view files (`--dng v1.dng --dng v2.jpg ...` or `--dng <dir>`) \
                     or a v7.0 RAW10 burst (`--burst <dir>`).",
                    dng_files[0].display()
                )));
            }
            let mut progress = StageReporter::new(4);
            progress.begin("decode multi-view capture frames (DNG/JPEG/PNG)");
            let mut frames_rgb = Vec::with_capacity(dng_files.len());
            let mut frames_luma = Vec::with_capacity(dng_files.len());
            let mut width = 0usize;
            let mut height = 0usize;
            let mut first_orientation: Option<ExifOrientation> = None;
            for (fi, fp) in dng_files.iter().enumerate() {
                let frame = decode_capture_frame(fp)?;
                progress.tick("decoded frames", fi + 1, dng_files.len());
                if width == 0 {
                    width = frame.width;
                    height = frame.height;
                    first_orientation = frame.orientation;
                } else if frame.width != width || frame.height != height {
                    return Err(ScanError::RealInputRefused(format!(
                        "capture resolution mismatch in `{}` ({}x{} vs {}x{})",
                        fp.display(),
                        frame.width,
                        frame.height,
                        width,
                        height
                    )));
                }
                frames_rgb.push(frame.rgb);
                frames_luma.push(frame.luma);
            }
            progress.end_stage();
            let (fx_est, fy_est, intrinsics_source) = resolve_capture_intrinsics(
                first_meta.as_ref(),
                still_exif.as_ref(),
                first_orientation,
                width,
                height,
            );
            println!(
                "  Camera intrinsics: fx={fx_est:.2} px, fy={fy_est:.2} px ({intrinsics_source})"
            );
            let cfg = MultiViewScanConfig {
                anchor_kind: cli.anchor.to_kind(cli.anchor_mm),
                fx: fx_est,
                fy: fy_est,
                cx: (width as f64) * 0.5,
                cy: (height as f64) * 0.5,
                tsdf_res: grid_res,
                winding_res: grid_res,
                max_edge_m: max_edge_m_from_mm(cli.max_edge_mm),
                max_remesh_faces: cli.remesh_max_faces,
                speed_of_sound_m_s: c_air,
                use_cuda: cli.cuda,
                cuda_tensor_precision: cli.cuda_precision,
                depth_hint_stride: 0,
            };
            let warp_prior = ref_meta.as_ref().and_then(|m| m.warp_rectilinear.as_ref());
            let anchor_override = card_corners_anchor(
                cli,
                &frames_luma[0],
                &frames_rgb[0],
                width,
                height,
                cfg.fx,
                cfg.fy,
                cfg.cx,
                cfg.cy,
                warp_prior,
            )?;
            progress.begin("reconstruct multi-view: anchor -> SfM/BA -> TSDF -> winding remesh");
            let out = reconstruct_from_multiview_images_with_anchor(
                &frames_rgb,
                &frames_luma,
                width,
                height,
                &cfg,
                warp_prior,
                None,
                anchor_override,
            )
            .map_err(|e| {
                ScanError::RealInputRefused(format!(
                    "real multi-view DNG reconstruction failed: {e}"
                ))
            })?;
            progress.end_stage();
            let inputs: Vec<String> = dng_files
                .iter()
                .map(|path| path.display().to_string())
                .collect();
            print_and_export_result(
                &out,
                c_air,
                Some(out_path),
                "real multi-view DNG",
                cli.cuda,
                width,
                height,
                &inputs,
                &mut progress,
            )?;
            progress.summary(&format!(
                "{} frames, {} verts, {} tris",
                dng_files.len(),
                out.mesh_stats.vertices,
                out.mesh_stats.faces
            ));
            return Ok(());
        }
    }

    // 3. Ear-graft mode: one verified burst per ear, fused onto the anthropometric skull.
    if cli.left_burst.is_some() || cli.right_burst.is_some() {
        return run_ear_graft(cli, c_air, ref_meta.as_ref(), grid_res);
    }

    // 4. Real v7.0 RAW10 + OIS/IMU burst path
    if let Some(ref burst_dir) = cli.burst {
        let mut progress = StageReporter::new(4);
        progress.begin("load verified RAW10 burst (50MP reads + hardware integrity gates)");
        let (sidecar, blobs) = load_verified_burst(burst_dir)?;
        progress.end_stage();
        if cli.out.is_none() {
            progress.summary(&format!(
                "{} frames verified; inspect only (no --out)",
                sidecar.frames.len()
            ));
            return Ok(());
        }
        let recon = reconstruct_verified_burst(
            &sidecar,
            &blobs,
            cli,
            c_air,
            ref_meta.as_ref(),
            grid_res,
            max_edge_m_from_mm(cli.max_edge_mm),
            &mut progress,
        )?;
        // The plain path needs only the pipeline output; drop the per-frame luma planes
        // (50 MP x 6) before the BEM handoff instead of holding them across it.
        let inputs: Vec<String> = sidecar
            .frames
            .iter()
            .map(|frame| frame.file_name.clone())
            .collect();
        let BurstReconstruction {
            out, width, height, ..
        } = recon;
        print_and_export_result(
            &out,
            c_air,
            cli.out.as_deref(),
            "real v7.0 RAW10 burst",
            cli.cuda,
            width,
            height,
            &inputs,
            &mut progress,
        )?;
        progress.summary(&format!(
            "{} frames, {} verts, {} tris",
            sidecar.frames.len(),
            out.mesh_stats.vertices,
            out.mesh_stats.faces
        ));
        return Ok(());
    }

    if cli.out.is_some() {
        return Err(ScanError::RealInputRefused(
            "`--out` requires real multi-view `--dng` captures or a `--burst` directory.".into(),
        ));
    }

    if ref_meta.is_none() {
        println!(
            "Pass `--dng <FILE_OR_DIR>` or `--burst <DIR>` (and `--out <mesh.obj>` for 3D reconstruction). Use `--help` for options."
        );
    }
    Ok(())
}

/// Read one v7.0 RAW10 burst directory, run the hardware integrity gates and return the
/// sidecar plus the raw frame blobs.
fn load_verified_burst(burst_dir: &Path) -> Result<(BurstMetaSidecar, Vec<Vec<u8>>), ScanError> {
    let meta_path = burst_dir.join("meta.json");
    let meta_txt = fs::read_to_string(&meta_path)
        .map_err(|e| ScanError::General(format!("cannot read `{}`: {e}", meta_path.display())))?;
    let sidecar: BurstMetaSidecar = serde_json::from_str(&meta_txt).map_err(|e| {
        ScanError::General(format!(
            "invalid v7.0 meta.json `{}`: {e}",
            meta_path.display()
        ))
    })?;
    let mut blobs = Vec::with_capacity(sidecar.frames.len());
    for fm in &sidecar.frames {
        let fp = burst_dir.join(&fm.file_name);
        let bytes = fs::read(&fp).map_err(|e| {
            ScanError::General(format!("cannot read RAW10 frame `{}`: {e}", fp.display()))
        })?;
        blobs.push(bytes);
    }
    let refs: Vec<&[u8]> = blobs.iter().map(|b| b.as_slice()).collect();
    let rep = verify_burst_gates(&sidecar, &refs)?;
    println!(
        "=== v7.0 50MP RAW10 Burst Verification (`{}`) ===",
        burst_dir.display()
    );
    println!(
        "  Frames          : {} ({}x{}, CFA={})",
        sidecar.frames.len(),
        sidecar.frames[0].width,
        sidecar.frames[0].height,
        sidecar.cfa
    );
    println!(
        "  Distinct-Frame  : {} ({} unique SHA-256 hashes)",
        if rep.distinct_frames_ok {
            "PASS"
        } else {
            "FAIL (aliased RDI buffer!)"
        },
        rep.distinct_frame_hashes.len()
    );
    println!(
        "  Clock-Bracket   : {} (IMU {} samples, OIS var={:.3} px^2)",
        if rep.clock_bracket_ok { "PASS" } else { "FAIL" },
        sidecar.imu_gyro_uncal.len(),
        rep.ois_variance_px2
    );
    if !rep.distinct_frames_ok || !rep.clock_bracket_ok {
        return Err(ScanError::RealInputRefused(
            "v7.0 burst failed hardware integrity gates (Distinct-Frame or Clock-Bracket)".into(),
        ));
    }

    Ok((sidecar, blobs))
}

/// One verified burst reconstructed end to end: the pipeline output plus the frame-0 luma
/// planes and frame size the ear-landmark triangulator needs (it measures ZNCC on the same
/// images the SfM front end consumed). Kept separate so the plain `--burst` path can drop the
/// 50 MP planes as soon as the pipeline output is available.
struct BurstReconstruction {
    out: ScanPipelineOutput,
    /// Luma planes passed to the SfM front end, one per input view (frame 0 is the OISSR
    /// fusion). Indices align with `out.cams`.
    frames_luma: Vec<Vec<f64>>,
    width: usize,
    height: usize,
}

/// Demosaic, OISSR-fuse and reconstruct one verified v7.0 RAW10 burst. Shared by the plain
/// `--burst` path and the per-ear `--left-burst`/`--right-burst` graft path.
#[allow(clippy::too_many_arguments)]
fn reconstruct_verified_burst(
    sidecar: &BurstMetaSidecar,
    blobs: &[Vec<u8>],
    cli: &Cli,
    c_air: f64,
    ref_meta: Option<&DngMetadata>,
    grid_res: usize,
    max_edge_m: f64,
    progress: &mut StageReporter,
) -> Result<BurstReconstruction, ScanError> {
    progress.begin(&format!(
        "reconstruct burst ({} frames, grid {grid_res}^3): demosaic/OISSR -> SfM/BA -> TSDF -> \
         winding remesh",
        sidecar.frames.len()
    ));
    let pat = CfaPattern::parse_str(&sidecar.cfa);
    let width = sidecar.frames[0].width;
    let height = sidecar.frames[0].height;
    // Proportionally scale black_level alongside white_level if sidecar reported 12/14/16-bit
    // sensor levels for a 10-bit MIPI RAW10 bitstream.
    let (black_level, white_level) = if sidecar.white_level > 1023.0 {
        let scale = 1023.0 / sidecar.white_level;
        (sidecar.black_level * scale, 1023.0)
    } else {
        (sidecar.black_level, sidecar.white_level)
    };
    let mut cfa_frames = Vec::with_capacity(sidecar.frames.len());
    let mut frames_rgb = Vec::with_capacity(sidecar.frames.len());
    let mut frames_luma = Vec::with_capacity(sidecar.frames.len());
    let mut ois_shifts = Vec::with_capacity(sidecar.frames.len());
    let mut baselines = Vec::with_capacity(sidecar.frames.len());

    let t_ref = sidecar.frames[0].sensor_timestamp_ns;
    // Reference OIS shift at frame 0's mid-row, interpolated along the rolling-shutter
    // trajectory rather than frozen at the first Hall sample.
    let ois_ref = interpolate_ois_at_scanline(
        &sidecar.frames[0].ois_samples,
        sidecar.frames[0].sensor_timestamp_ns,
        sidecar.frames[0].sensor_rolling_shutter_skew_ns,
        height as f64 * 0.5,
        height as f64,
    );

    for (fi, (fm, blob)) in sidecar.frames.iter().zip(blobs).enumerate() {
        if fm.width != width || fm.height != height {
            return Err(ScanError::RealInputRefused(format!(
                "RAW10 burst frame {fi} dimension mismatch ({}x{} vs {}x{})",
                fm.width, fm.height, width, height
            )));
        }
        let cfa = unpack_mipi_raw10_to_f64(
            blob,
            fm.width,
            fm.height,
            fm.row_stride,
            black_level,
            white_level,
        )?;
        let rgb = demosaic_malvar_he_cutler(&cfa, width, height, pat);
        let luma: Vec<f64> = rgb
            .iter()
            .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
            .collect();

        // Mid-row principal-point shift for whole-frame OISSR fusion, synced to this
        // frame's own start timestamp and rolling-shutter skew.
        let ois_mid = interpolate_ois_at_scanline(
            &fm.ois_samples,
            fm.sensor_timestamp_ns,
            fm.sensor_rolling_shutter_skew_ns,
            height as f64 * 0.5,
            height as f64,
        );
        ois_shifts.push((ois_mid.0 - ois_ref.0, ois_mid.1 - ois_ref.1));

        cfa_frames.push(cfa);
        frames_rgb.push(rgb);
        frames_luma.push(luma);
        progress.tick("demosaicked frames", fi + 1, sidecar.frames.len());
    }

    // One gravity estimate in frame-0 body axes for the whole burst, then
    // gravity-compensated baselines (raw specific-force integration would carry
    // ~0.5*9.81*T^2 of fictitious translation) and per-frame rotations for the
    // rotation-aware plane sweep.
    let t_last = sidecar
        .frames
        .last()
        .map(|f| f.sensor_timestamp_ns)
        .unwrap_or(t_ref)
        .max(t_ref);
    let gravity_body0 = estimate_gravity_body0(
        &sidecar.imu_gyro_uncal,
        &sidecar.imu_accel_uncal,
        t_ref,
        t_last,
    );
    let mut rotations = Vec::with_capacity(sidecar.frames.len());
    for fm in &sidecar.frames {
        if let Some(g) = gravity_body0 {
            let pre = preintegrate_imu_manifold_with_gravity(
                &sidecar.imu_gyro_uncal,
                &sidecar.imu_accel_uncal,
                t_ref,
                fm.sensor_timestamp_ns,
                g,
            );
            baselines.push((pre.delta_p[0], pre.delta_p[1]));
            rotations.push(pre.delta_r);
        } else {
            baselines.push((0.0, 0.0));
            rotations.push(abras_core::burst3d::MAT3_ID);
        }
    }
    if let Some(g) = gravity_body0 {
        println!(
            "  Gravity (body0): [{:.3}, {:.3}, {:.3}] m/s^2 ({:.2} m/s^2 rest reading)",
            g[0],
            g[1],
            g[2],
            (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt()
        );
    }

    let oissr_rgb = {
        let cfa_refs: Vec<&[f64]> = cfa_frames.iter().map(|v| v.as_slice()).collect();
        wronski_oissr_zero_demosaic_fuse(&cfa_refs, &ois_shifts, width, height, pat, 0.65)
    };
    let oissr_luma: Vec<f64> = oissr_rgb
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .collect();
    frames_rgb[0] = oissr_rgb;
    frames_luma[0] = oissr_luma;
    // The RAW10 planes are dead once the OISSR fusion has returned: they are 2.4 GB at
    // 50 MP (6 x 0.4 GB), and holding them through the depth sweep and the SfM/BA/TSDF
    // pipeline would keep that memory resident for the whole reconstruction. Same
    // retention fix as `BurstDepthEstimate::depth_m.take()` + `drop(estimate)` in
    // scan.rs, which drops that estimate's unused 2.4 GB the same way.
    drop(cfa_frames);

    let [fx_raw, fy_raw, cx_raw, cy_raw, _] = sidecar.lens_intrinsic_calibration;
    let fx = if fx_raw > 1.0 {
        fx_raw
    } else {
        (width as f64) * 0.9
    };
    let fy = if fy_raw > 1.0 { fy_raw } else { fx };
    let cx = if cx_raw > 1.0 {
        cx_raw
    } else {
        (width as f64) * 0.5
    };
    let cy = if cy_raw > 1.0 {
        cy_raw
    } else {
        (height as f64) * 0.5
    };
    let intrinsics_source = if fx_raw > 1.0 {
        "burst sidecar lens_intrinsic_calibration"
    } else {
        "0.9*max(w,h) fallback (burst sidecar has no lens calibration)"
    };
    println!("  Camera intrinsics: fx={fx:.2} px, fy={fy:.2} px ({intrinsics_source})");

    let warp_prior = ref_meta.and_then(|m| m.warp_rectilinear.as_ref());
    // Frame-0 card anchor: `--card-corners` clicks when given, else the same
    // auto-detection the reconstruction would run — done here so the depth sweep can
    // be centred on the card's metric depth before reconstruction starts.
    let mut anchor_override = card_corners_anchor(
        cli,
        &frames_luma[0],
        &frames_rgb[0],
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        warp_prior,
    )?;
    if anchor_override.is_none()
        && let Some((region, vertical)) = cli.anchor.card_region()
    {
        match detect_payment_card_in_image_with_warp(
            &frames_luma[0],
            Some(&frames_rgb[0]),
            width,
            height,
            vertical,
            region,
            Some(CardIntrinsics { fx, fy, cx, cy }),
            warp_prior,
        ) {
            Ok(a) => anchor_override = Some(a),
            Err(e) => println!(
                "  Frame-0 card anchor not found ({e}); falling back to the fixed \
                 0.15-0.35 m depth window"
            ),
        }
    }
    let (z_lo, z_hi, n_depth_planes) = match anchor_override.as_ref() {
        Some(a) => {
            // meters_per_pixel is z_center / fx at the anchor plane.
            let z_anchor = a.meters_per_pixel * fx;
            let (lo, hi, n) = depth_sweep_window(z_anchor);
            println!(
                "  Depth window: [{lo:.3}, {hi:.3}] m around the frame-0 card anchor \
                 z={z_anchor:.4} m (+/-0.06 m), {n} inverse-depth planes (<=0.5 mm z step)"
            );
            (lo, hi, n)
        }
        None => {
            if !cli.anchor.is_payment_card() {
                println!(
                    "  Depth window: fixed 0.15-0.35 m (this anchor has no frame-0 \
                     card-depth estimate)"
                );
            }
            (0.15, 0.35, 48)
        }
    };
    let max_base = baselines
        .iter()
        .map(|&(bx, by)| bx.hypot(by))
        .fold(0.0_f64, f64::max);
    let depth_hint = if max_base > 2e-4 {
        let l_refs: Vec<&[f64]> = frames_luma.iter().map(|v| v.as_slice()).collect();
        // Anchor-centred macro ear-capture window: 12 cm wide with enough planes for
        // a <=0.5 mm z step (worst case at the far edge), plus parabolic sub-plane
        // refinement of the cost minimum in `micro_depth_rect`.
        if width * height <= 262_144 {
            println!("  Dense Micro-Depth: {}x{}, single pass", width, height);
            Some(
                separate_specular_and_micro_depth_with_rot(
                    &l_refs,
                    &baselines,
                    &rotations,
                    cx,
                    cy,
                    width,
                    height,
                    fx,
                    z_lo,
                    z_hi,
                    n_depth_planes,
                )
                .depth_m,
            )
        } else {
            let tile_px = 512usize;
            let tiles = width.div_ceil(tile_px) * height.div_ceil(tile_px);
            println!(
                "  Dense Micro-Depth: {}x{}, tiled {} px ({} tiles)",
                width, height, tile_px, tiles
            );
            Some(
                separate_specular_and_micro_depth_tiled_with_rot(
                    &l_refs,
                    &baselines,
                    &rotations,
                    cx,
                    cy,
                    width,
                    height,
                    fx,
                    z_lo,
                    z_hi,
                    n_depth_planes,
                    tile_px,
                )
                .depth_m,
            )
        }
    } else {
        println!(
            "  Dense Micro-Depth: skipped (IMU micro-baseline {:.3} mm <= 0.2 mm; \
             no depth hint supplied to SfM)",
            max_base * 1e3
        );
        None
    };

    let cfg = MultiViewScanConfig {
        anchor_kind: cli.anchor.to_kind(cli.anchor_mm),
        fx,
        fy,
        cx,
        cy,
        tsdf_res: grid_res,
        winding_res: grid_res,
        max_edge_m,
        max_remesh_faces: cli.remesh_max_faces,
        speed_of_sound_m_s: c_air,
        use_cuda: cli.cuda,
        cuda_tensor_precision: cli.cuda_precision,
        depth_hint_stride: 0,
    };
    let out = reconstruct_from_multiview_images_with_anchor(
        &frames_rgb,
        &frames_luma,
        width,
        height,
        &cfg,
        warp_prior,
        depth_hint.as_deref(),
        anchor_override,
    )
    .map_err(|e| {
        ScanError::RealInputRefused(format!("real RAW10 burst reconstruction failed: {e}"))
    })?;
    progress.end_stage();
    Ok(BurstReconstruction {
        out,
        frames_luma,
        width,
        height,
    })
}

// ============================================================================
// Ear-graft mode: one verified burst per ear -> fused FMM-BEM head
// ============================================================================

/// Convert a CLI HUTUBS dimension in millimetres to the centimetres
/// [`graft_ears_to_skull`] takes. The core builds the skull from `x1/2`, `x2/2`, `x3/2`
/// centimetres, so passing the millimetre value straight through would build a 10x skull.
///
/// `ABRAS_SABOTAGE_HEAD_MM_AS_CM=1` skips the division, so the skull-size test goes red.
fn head_dimension_mm_to_cm(mm: f64) -> f64 {
    if head_mm_as_cm_sabotage() {
        return mm;
    }
    mm / 10.0
}

/// `ABRAS_SABOTAGE_EAR_GRAFT_UNGATED=1|true` (test-only): restore the pre-fix ear-graft
/// order — the 2 kHz solve ran with no probe plan and the graft was exported only after it
/// returned — so `ear_graft_exports_before_the_probe` goes red.
#[cfg(test)]
fn ear_graft_ungated_sabotage() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_EAR_GRAFT_UNGATED")
}

#[cfg(not(test))]
#[inline]
fn ear_graft_ungated_sabotage() -> bool {
    false
}

/// Order the ear-graft handoff export before the 2 kHz probe, exactly as
/// [`print_and_export_result`] does for the plain scan path: a probe refusal (exit 3) or an
/// external kill mid-solve must not cost the caller the completed graft. Extracted from
/// `run_ear_graft` so the order is unit-testable without a capture-scale solver.
fn ear_graft_export_then_probe<T>(
    progress: &mut StageReporter,
    export: impl FnOnce() -> Result<(), ScanError>,
    probe: impl FnOnce() -> Result<T, ScanError>,
) -> Result<T, ScanError> {
    if ear_graft_ungated_sabotage() {
        // SABOTAGE (env-gated, test-only): the pre-fix order, kept so the ordering test can
        // be shown red. The caller also skips the probe plan under this flag.
        progress.begin("FMM-BEM solver build + 2 kHz reciprocal HRTF probe (both ears)");
        let out = probe()?;
        progress.end_stage();
        progress.begin("export watertight grafted OBJ + ear-graft handoff sidecar");
        export()?;
        progress.end_stage();
        return Ok(out);
    }
    progress.begin("export watertight grafted OBJ + ear-graft handoff sidecar");
    export()?;
    progress.end_stage();
    progress.begin("FMM-BEM solver build + 2 kHz reciprocal HRTF probe (both ears)");
    let out = probe()?;
    progress.end_stage();
    Ok(out)
}

/// Run the ear-graft mode: reconstruct each ear's burst, triangulate its 11 landmarks from
/// the frame-0 seed UVs, build the [`EarGraft`], and fuse both pinnae onto the anthropometric
/// skull with [`graft_ears_to_skull`].
fn run_ear_graft(
    cli: &Cli,
    c_air: f64,
    ref_meta: Option<&DngMetadata>,
    grid_res: usize,
) -> Result<(), ScanError> {
    let left_dir = required_flag(cli.left_burst.as_deref(), "--left-burst")?;
    let right_dir = required_flag(cli.right_burst.as_deref(), "--right-burst")?;
    // The manual seed files and `--auto-landmarks` are alternatives; clap cannot express
    // "one of these two sources", so the missing-source check is here, where both flags and
    // the burst mode are known.
    let left_seeds = seed_source(
        cli.auto_landmarks,
        cli.left_landmarks.as_deref(),
        "--left-landmarks",
    )?;
    let right_seeds = seed_source(
        cli.auto_landmarks,
        cli.right_landmarks.as_deref(),
        "--right-landmarks",
    )?;
    let out_path = required_flag(cli.out.as_deref(), "--out")?;
    let width_mm = required_flag(cli.head_width_mm, "--head-width-mm")?;
    let height_mm = required_flag(cli.head_height_mm, "--head-height-mm")?;
    let depth_mm = required_flag(cli.head_depth_mm, "--head-depth-mm")?;

    let left_canon = fs::canonicalize(left_dir)
        .map_err(|e| ScanError::General(format!("--left-burst `{}`: {e}", left_dir.display())))?;
    let right_canon = fs::canonicalize(right_dir)
        .map_err(|e| ScanError::General(format!("--right-burst `{}`: {e}", right_dir.display())))?;
    if left_canon == right_canon {
        return Err(ScanError::General(format!(
            "--left-burst and --right-burst both resolve to `{}`; each ear needs its own \
             capture, otherwise one pinna is grafted onto both sides",
            left_canon.display()
        )));
    }

    let ear_grid = grid_res.max(EAR_GRAFT_MIN_GRID_RES);
    let mut progress = StageReporter::new(9);
    println!("=== Ear graft: per-ear v7.0 RAW10 bursts -> fused FMM-BEM head ===");
    println!(
        "  Skull (HUTUBS)  : x1={width_mm:.1} mm (width) x2={height_mm:.1} mm (height) \
         x3={depth_mm:.1} mm (depth)"
    );
    println!(
        "  Burst edge bound: {:.2} mm per ear (lambda/6 at 20 kHz = {:.2} mm at {c_air:.1} m/s)",
        EAR_GRAFT_BURST_EDGE_M * 1e3,
        c_air / (6.0 * 20_000.0) * 1e3
    );
    if (cli.max_edge_mm - 25.0).abs() > 1e-9 {
        eprintln!(
            "abras-scan warning: --max-edge-mm {:.3} does not apply to the ear-graft mode; each \
             ear is reconstructed at the fixed {:.2} mm pinna bound",
            cli.max_edge_mm,
            EAR_GRAFT_BURST_EDGE_M * 1e3
        );
    }
    if ear_grid != grid_res {
        println!(
            "  Per-ear grid    : {grid_res}^3 -> {ear_grid}^3 (pinna macro-capture minimum; \
             --grid-res values above it are honoured)"
        );
    }

    let (left, left_handoff) = ear_graft_from_burst(
        left_dir,
        left_seeds,
        "left",
        cli,
        c_air,
        ref_meta,
        ear_grid,
        &mut progress,
    )?;
    let (right, right_handoff) = ear_graft_from_burst(
        right_dir,
        right_seeds,
        "right",
        cli,
        c_air,
        ref_meta,
        ear_grid,
        &mut progress,
    )?;

    let x1_cm = head_dimension_mm_to_cm(width_mm);
    let x2_cm = head_dimension_mm_to_cm(height_mm);
    let x3_cm = head_dimension_mm_to_cm(depth_mm);
    progress.begin("fuse pinnae onto the HUTUBS ellipsoid skull + acoustic remesh");
    let head = graft_ears_to_skull(&left, &right, x1_cm, x2_cm, x3_cm)
        .map_err(|e| ScanError::General(format!("ear graft failed: {e}")))?;
    let stats = head.stats(c_air);
    progress.end_stage();
    println!(
        "  Fused BEM head  : {} verts, {} tris, watertight={} (boundary={}, w={:.4}), \
         max_edge={:.2} mm (valid to {:.1} kHz)",
        stats.vertices,
        stats.faces,
        stats.is_watertight,
        stats.boundary_edges,
        stats.center_winding,
        stats.max_edge_m * 1e3,
        stats.max_valid_freq_hz * 1e-3
    );

    // Same in-memory FMM-BEM handoff probe as the plain scan path, in the same order: export
    // the completed graft first, then plan the 2 kHz reciprocal probe (a refusal leaves the
    // export on disk and exits 3), then solve both ears.
    let ungated = ear_graft_ungated_sabotage();
    let (hl, hr) = ear_graft_export_then_probe(
        &mut progress,
        || {
            fs::write(out_path, head.to_obj_string()).map_err(|e| {
                ScanError::General(format!("cannot write OBJ `{}`: {e}", out_path.display()))
            })?;
            let sidecar = write_graft_sidecar(
                &[left_handoff, right_handoff],
                x1_cm,
                x2_cm,
                x3_cm,
                out_path,
            )?;
            println!("Wrote ear-graft handoff sidecar to `{}`", sidecar.display());
            println!(
                "Wrote grafted watertight acoustic head mesh to `{}`",
                out_path.display()
            );
            Ok(())
        },
        || {
            let solver = FmmBemSolver::new(&head).map_err(|e| {
                ScanError::General(format!("fused head rejected by the FMM-BEM solver: {e}"))
            })?;
            if !ungated {
                let plan = plan_scan_probe(&solver, c_air)
                    .map_err(|refusal| probe_refusal_error(&refusal))?;
                println!(
                    "FMM-BEM 2 kHz plan: n={} operator={} certified={} matvec_macs={} \
                     total_macs={} (budget {})",
                    plan.unknowns,
                    plan.choice.operator.label(),
                    plan.choice.meets_target,
                    plan.matvec_macs,
                    plan.total_macs,
                    SCAN_PROBE_MAX_TOTAL_MACS
                );
            }
            let hl = solver.solve_reciprocal_hrtfs_with_cuda(
                2000.0,
                c_air,
                &[[0.0, 2.0, 0.0]],
                solver.left_ear_elem,
                true,
                cli.cuda,
            )[0];
            let hr = solver.solve_reciprocal_hrtfs_with_cuda(
                2000.0,
                c_air,
                &[[0.0, 2.0, 0.0]],
                solver.right_ear_elem,
                true,
                cli.cuda,
            )[0];
            Ok((hl, hr))
        },
    )?;
    let ild = 20.0 * (hl.norm() / hr.norm().max(1e-12)).log10();
    println!(
        "  FMM-BEM 2 kHz   : |H_L|={:.4}, |H_R|={:.4}, ILD={:+.2} dB (in-memory handoff \
         verified)",
        hl.norm(),
        hr.norm(),
        ild
    );
    progress.summary(&format!(
        "{} verts, {} tris, max_edge {:.2} mm, ILD {:+.2} dB",
        stats.vertices,
        stats.faces,
        stats.max_edge_m * 1e3,
        ild
    ));
    Ok(())
}

/// Convert a clap-guaranteed flag into a value or a hard error naming the flag.
fn required_flag<T>(value: Option<T>, flag: &str) -> Result<T, ScanError> {
    value.ok_or_else(|| ScanError::General(format!("{flag} is required in the ear-graft mode")))
}

/// Pick one ear's seed source: the manual JSON path or `--auto-landmarks` detection. Clap
/// cannot express "exactly one of these two sources", so the missing-source case is a typed
/// error here, naming the flag that would supply it.
fn seed_source<'a>(
    auto_landmarks: bool,
    value: Option<&'a Path>,
    flag: &str,
) -> Result<Option<&'a Path>, ScanError> {
    match (auto_landmarks, value) {
        (false, None) => Err(ScanError::General(format!(
            "{flag} is required in the ear-graft mode unless --auto-landmarks detects the UVs \
             from the burst"
        ))),
        (_, value) => Ok(value),
    }
}

/// Run the automatic pinna-landmark detector on one ear's frame-0 luma and turn a typed
/// refusal into the CLI's hard error: the message names every landmark the frame did not
/// support and points at the manual seed-file fallback, never a placeholder seed.
fn detect_pinna_seeds(
    luma: &[f64],
    width: usize,
    height: usize,
    side: &str,
) -> Result<[[f64; 2]; 11], ScanError> {
    let detection = detect_pinna_landmarks(
        luma,
        width,
        height,
        PinnaLandmarkDetectorOptions::default(),
    )
    .map_err(|refusal| {
        ScanError::General(format!(
            "{side} ear: automatic pinna-landmark detection refused: {}. Re-capture with the \
             pinna in focus and filling the frame, or pass the manual seed file \
             `--{side}-landmarks <JSON>`; {}",
            refusal.message(),
            landmark_seed_schema(side)
        ))
    })?;
    println!(
        "{side} ear detection: confidence {:.1} (peak ZNCC {:.2}), ear height {:.1} px, \
         rotation {:+.1} deg, {} constellation, min support {:.2}",
        detection.confidence,
        detection.peak_zncc,
        detection.ear_height_px,
        detection.rotation_deg,
        if detection.mirrored {
            "mirrored"
        } else {
            "direct"
        },
        detection
            .support
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    );
    Ok(detection.uv)
}

/// Reconstruct one ear's burst, triangulate its 11 landmarks and assemble its [`EarGraft`].
#[allow(clippy::too_many_arguments)]
fn ear_graft_from_burst(
    burst_dir: &Path,
    seeds_path: Option<&Path>,
    side: &str,
    cli: &Cli,
    c_air: f64,
    ref_meta: Option<&DngMetadata>,
    grid_res: usize,
    progress: &mut StageReporter,
) -> Result<(EarGraft, EarScanHandoff), ScanError> {
    progress.begin(&format!(
        "{side} ear: load verified RAW10 burst + hardware integrity gates"
    ));
    let (sidecar, blobs) = load_verified_burst(burst_dir)?;
    progress.end_stage();
    let recon = reconstruct_verified_burst(
        &sidecar,
        &blobs,
        cli,
        c_air,
        ref_meta,
        grid_res,
        EAR_GRAFT_BURST_EDGE_M,
        progress,
    )?;
    let BurstReconstruction {
        out,
        frames_luma,
        width,
        height,
    } = recon;
    // The graft needs the scene surface and the camera poses; the scene's BEM solver, remesh
    // report and mesh stats are dropped here rather than held across the graft.
    let ScanPipelineOutput {
        anchor,
        mesh,
        object_centroid,
        cams,
        ..
    } = out;
    progress.begin(&format!(
        "{side} ear: 11-landmark epipolar ZNCC triangulation + pinna crop + graft"
    ));
    if cams.len() != frames_luma.len() {
        return Err(ScanError::General(format!(
            "{side} ear: the reconstruction returned {} bundle cameras for {} input frames; \
             landmark triangulation needs one camera per input view",
            cams.len(),
            frames_luma.len()
        )));
    }
    // The landmark depth sweep must follow this capture's own metric anchor: the fixed
    // 0.30-0.60 m search default would miss a close ear macro capture (the CLI's depth window
    // can sit at 0.14-0.26 m). `meters_per_pixel * fx` is the anchor plane's depth, the same
    // derivation the burst front end uses for its dense-depth window.
    let z_anchor = anchor.meters_per_pixel * cams[0].fx;
    if !(z_anchor.is_finite() && z_anchor > 0.05) {
        return Err(ScanError::General(format!(
            "{side} ear: the frame-0 metric anchor gives an unusable depth z={z_anchor:.4} m \
             (meters_per_pixel={:.6e}, fx={:.2} px); re-capture with the anchor card visible",
            anchor.meters_per_pixel, cams[0].fx
        )));
    }
    let (landmark_lo, landmark_hi, _) = depth_sweep_window(z_anchor);
    let search = EarLandmarkSearch {
        depth_range: [landmark_lo, landmark_hi],
        ..EarLandmarkSearch::default()
    };
    println!(
        "{side} ear sweep     : depth {landmark_lo:.3}-{landmark_hi:.3} m around the frame-0 \
         anchor z={z_anchor:.4} m (±0.06 m)"
    );

    let (seeds_uv, seed_label) = match seeds_path {
        Some(path) => (
            load_landmark_seeds(path, side)?,
            format!("`{}`", path.display()),
        ),
        None => (
            detect_pinna_seeds(&frames_luma[0], width, height, side)?,
            "automatic frame-0 detection".to_string(),
        ),
    };
    // The seed source stores normalized UVs; the triangulator's ZNCC patches work in frame-0
    // pixels, so scale by this burst's own frame size.
    let seeds_px: [[f64; 2]; 11] = std::array::from_fn(|i| {
        [
            seeds_uv[i][0] * width as f64,
            seeds_uv[i][1] * height as f64,
        ]
    });
    let neighbours: Vec<(&[f64], &RollingShutterCamera)> = frames_luma[1..]
        .iter()
        .zip(cams[1..].iter())
        .map(|(luma, cam)| (luma.as_slice(), cam))
        .collect();
    let cloud = triangulate_ear_landmarks(
        (&frames_luma[0], &cams[0]),
        &neighbours,
        width,
        height,
        &seeds_px,
        search,
    );
    println!(
        "{side} ear landmarks: {}/11 triangulated from {seed_label} (normalized frame-0 UV \
         seeds, {width}x{height} px)",
        cloud.found()
    );
    // Release the 50 MP luma planes before the graft's fusion and remesh.
    drop(frames_luma);

    let graft = ear_graft_from_cloud(side, mesh, cloud, object_centroid, &cams[0], &seed_label)?;
    progress.end_stage();
    let inputs: Vec<String> = sidecar
        .frames
        .iter()
        .map(|frame| frame.file_name.clone())
        .collect();
    Ok((
        graft,
        EarScanHandoff {
            side: side.to_string(),
            object_centroid,
            frame_width: width,
            frame_height: height,
            cams,
            inputs,
        },
    ))
}

/// Assemble one [`EarGraft`] from a triangulated landmark cloud.
///
/// The landmarks are in the reconstruction's camera/world frame and the scene mesh is in the
/// pipeline's centred **mesh frame**; [`camera_to_mesh_frame`] performs the shift. The lateral
/// hint for [`sagittal_head_frame`] is the direction from the ear's landmark centroid toward
/// camera 0's optical centre, both in the mesh frame — view 0 is the camera that imaged this
/// pinna, so its outward normal points back at that camera.
fn ear_graft_from_cloud(
    side: &str,
    scene_mesh: TriangleMesh,
    cloud: EarLandmarkCloud,
    object_centroid: [f64; 3],
    cam0: &RollingShutterCamera,
    seed_label: &str,
) -> Result<EarGraft, ScanError> {
    let mut points = cloud.points;
    for p in points.iter_mut().flatten() {
        *p = camera_to_mesh_frame(*p, object_centroid);
    }
    let cloud = EarLandmarkCloud {
        points,
        scores: cloud.scores,
    };

    let concha = cloud.points[EAR_GRAFT_CONCHA_LANDMARK].ok_or_else(|| {
        let missing: Vec<&str> = cloud
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_none())
            .map(|(i, _)| EAR_LANDMARK_NAMES[i])
            .collect();
        ScanError::General(format!(
            "{side} ear: the concha_cavum landmark (index {EAR_GRAFT_CONCHA_LANDMARK}) did not \
             triangulate from the frame-0 UV seeds in {seed_label} ({}/11 landmarks found; \
             missing: {}). The graft cannot place the pinna without its anthropometric anchor. {}",
            cloud.found(),
            if missing.is_empty() {
                "none".to_string()
            } else {
                missing.join(", ")
            },
            landmark_seed_schema(side)
        ))
    })?;
    println!(
        "{side} ear landmarks: {}/11 present after the mesh-frame shift (concha anchored)",
        cloud.found()
    );

    let mut ear_centroid = [0.0_f64; 3];
    let mut n = 0usize;
    for p in cloud.points.iter().flatten() {
        for (a, v) in ear_centroid.iter_mut().enumerate() {
            *v += p[a];
        }
        n += 1;
    }
    let n_f = n as f64;
    let ear_centroid = [
        ear_centroid[0] / n_f,
        ear_centroid[1] / n_f,
        ear_centroid[2] / n_f,
    ];
    let cam_centre = camera_centre_mesh_frame(cam0, object_centroid);
    let hint = [
        cam_centre[0] - ear_centroid[0],
        cam_centre[1] - ear_centroid[1],
        cam_centre[2] - ear_centroid[2],
    ];
    let hint_norm = (hint[0] * hint[0] + hint[1] * hint[1] + hint[2] * hint[2]).sqrt();
    if !(hint_norm.is_finite() && hint_norm > 1e-12) {
        return Err(ScanError::General(format!(
            "{side} ear: camera 0's optical centre coincides with the landmark centroid in the \
             mesh frame (hint norm {hint_norm:.3e}); the pinna orientation is undefined"
        )));
    }

    let mesh = crop_patch_around_concha(&scene_mesh, concha, &cloud, side)?;
    let frame = sagittal_head_frame(&cloud, hint).ok_or_else(|| {
        ScanError::General(format!(
            "{side} ear: the sagittal head frame could not be fitted from {}/11 landmarks \
             (lateral hint norm {:.3e}); at least 4 landmarks spread over the pinna plane are \
             required",
            cloud.found(),
            hint_norm
        ))
    })?;
    println!(
        "{side} ear frame    : origin={} | lateral axis [{:.3}, {:.3}, {:.3}]",
        if cloud.points[EAR_LANDMARK_TRAGUS].is_some() {
            "tragus"
        } else {
            "landmark centroid"
        },
        frame.rot[0][0],
        frame.rot[0][1],
        frame.rot[0][2]
    );

    Ok(EarGraft {
        mesh,
        landmarks: cloud,
        frame,
    })
}

/// Crop the reconstructed ear-capture scene down to an open pinna patch around the concha.
///
/// The scan front end reconstructs everything in view (ear, cheek and the metric-anchor
/// card), while [`graft_ears_to_skull`] expects one pinna surface. Faces whose centroid lies
/// within `max(concha -> landmark distance) + EAR_GRAFT_PATCH_MARGIN_M` of the concha are kept,
/// then only the connected component containing the vertex nearest the concha — the card and
/// any other separate object fall outside it. The patch is reported, never silently accepted.
fn crop_patch_around_concha(
    scene_mesh: &TriangleMesh,
    concha: [f64; 3],
    cloud: &EarLandmarkCloud,
    side: &str,
) -> Result<TriangleMesh, ScanError> {
    let mut max_dist = 0.0_f64;
    for p in cloud.points.iter().flatten() {
        max_dist = max_dist.max(dist3(*p, concha));
    }
    if !(max_dist.is_finite() && max_dist >= EAR_GRAFT_MIN_LANDMARK_SPAN_M) {
        return Err(ScanError::General(format!(
            "{side} ear: the triangulated landmarks span only {:.2} mm around the concha; a \
             pinna's landmark outline spans at least {:.0} mm, so the depth sweep collapsed the \
             cloud and the crop would be meaningless",
            max_dist * 1e3,
            EAR_GRAFT_MIN_LANDMARK_SPAN_M * 1e3
        )));
    }
    let radius = max_dist + EAR_GRAFT_PATCH_MARGIN_M;

    // Faces inside the crop sphere, with vertices remapped onto the kept subset.
    let mut remap = vec![usize::MAX; scene_mesh.vertices.len()];
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    for face in &scene_mesh.faces {
        let [a, b, c] = [
            scene_mesh.vertices[face[0]],
            scene_mesh.vertices[face[1]],
            scene_mesh.vertices[face[2]],
        ];
        let centroid = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        if dist3(centroid, concha) > radius {
            continue;
        }
        let mut mapped = [0usize; 3];
        for (k, &vi) in face.iter().enumerate() {
            if remap[vi] == usize::MAX {
                remap[vi] = vertices.len();
                vertices.push(scene_mesh.vertices[vi]);
            }
            mapped[k] = remap[vi];
        }
        faces.push(mapped);
    }
    if faces.len() < 16 {
        return Err(ScanError::General(format!(
            "{side} ear: only {} faces lie within the {:.1} mm pinna crop around the concha; \
             the burst reconstruction did not resolve the pinna (check focus/overlap and the \
             concha seed UV)",
            faces.len(),
            radius * 1e3
        )));
    }

    // Keep only the connected component of the crop that contains the vertex nearest the
    // concha: the calibration card is a separate surface and must not enter the graft.
    let mut parent: Vec<usize> = (0..vertices.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for face in &faces {
        let ra = root(&mut parent, face[0]);
        let rb = root(&mut parent, face[1]);
        let rc = root(&mut parent, face[2]);
        parent[rb] = ra;
        parent[rc] = ra;
    }
    let mut nearest = 0usize;
    let mut nearest_d = f64::INFINITY;
    for (i, v) in vertices.iter().enumerate() {
        let d = dist3(*v, concha);
        if d < nearest_d {
            nearest_d = d;
            nearest = i;
        }
    }
    let keep = root(&mut parent, nearest);
    let mut remap2 = vec![usize::MAX; vertices.len()];
    let mut kept_vertices: Vec<[f64; 3]> = Vec::new();
    let mut kept_faces: Vec<[usize; 3]> = Vec::new();
    let components_before = {
        let mut roots: Vec<usize> = (0..vertices.len()).map(|i| root(&mut parent, i)).collect();
        roots.sort_unstable();
        roots.dedup();
        roots.len()
    };
    for face in &faces {
        if root(&mut parent, face[0]) != keep {
            continue;
        }
        let mut mapped = [0usize; 3];
        for (k, &vi) in face.iter().enumerate() {
            if remap2[vi] == usize::MAX {
                remap2[vi] = kept_vertices.len();
                kept_vertices.push(vertices[vi]);
            }
            mapped[k] = remap2[vi];
        }
        kept_faces.push(mapped);
    }
    let patch = TriangleMesh {
        vertices: kept_vertices,
        faces: kept_faces,
    };
    let patch_stats = patch.stats(1.0);
    if patch_stats.boundary_edges == 0 {
        return Err(ScanError::General(format!(
            "{side} ear: the {:.1} mm pinna crop is a closed surface ({} faces, no boundary); \
             it enclosed a separate object instead of an open pinna. Re-capture with the \
             metric-anchor card held farther from the ear",
            radius * 1e3,
            patch_stats.faces
        )));
    }
    println!(
        "{side} ear patch    : {} verts, {} tris (crop radius {:.1} mm around the concha, \
         kept the concha's component of {}, boundary edges {})",
        patch.vertices.len(),
        patch.faces.len(),
        radius * 1e3,
        components_before,
        patch_stats.boundary_edges
    );
    Ok(patch)
}

/// Euclidean distance between two 3-vectors.
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Map a point from the reconstruction's camera/world frame into the returned mesh frame.
///
/// The multi-view front end computes `object_centroid` as the mean of the SfM cloud and
/// subtracts it from every surfel before Stage 3 (`scan.rs`, "Shift cameras into the centered
/// object frame"): the returned [`ScanPipelineOutput::mesh`] lives in that centred frame while
/// [`ScanPipelineOutput::cams`] stay in the world frame. Hence `p_mesh = p_camera -
/// object_centroid`, and the inverse is `p_camera = p_mesh + object_centroid`. For the v7.0
/// burst front end view 0 is pinned to the world origin (`rot = I`, `trans = 0`), so camera
/// 0's optical centre lands at `-object_centroid` in the mesh frame.
fn camera_to_mesh_frame(p: [f64; 3], object_centroid: [f64; 3]) -> [f64; 3] {
    [
        p[0] - object_centroid[0],
        p[1] - object_centroid[1],
        p[2] - object_centroid[2],
    ]
}

/// Inverse of [`camera_to_mesh_frame`], used by the round-trip tests that pin the mapping.
#[cfg(test)]
fn mesh_to_camera_frame(p: [f64; 3], object_centroid: [f64; 3]) -> [f64; 3] {
    [
        p[0] + object_centroid[0],
        p[1] + object_centroid[1],
        p[2] + object_centroid[2],
    ]
}

/// Camera optical centre in the mesh frame.
///
/// The pipeline projects with `X_cam = R * X_world + t`, so the optical centre is the world
/// point with `X_cam = 0`: `C = -R^T t`. That world point is then shifted into the mesh frame
/// by [`camera_to_mesh_frame`].
fn camera_centre_mesh_frame(cam: &RollingShutterCamera, object_centroid: [f64; 3]) -> [f64; 3] {
    let r = &cam.rot;
    let t = cam.trans;
    let centre_world = [
        -(r[0][0] * t[0] + r[1][0] * t[1] + r[2][0] * t[2]),
        -(r[0][1] * t[0] + r[1][1] * t[1] + r[2][1] * t[2]),
        -(r[0][2] * t[0] + r[1][2] * t[1] + r[2][2] * t[2]),
    ];
    camera_to_mesh_frame(centre_world, object_centroid)
}

/// The documented schema for one ear's landmark seed file, quoted verbatim in every loader
/// error so a malformed file is diagnosable without the source.
fn landmark_seed_schema(side: &str) -> String {
    format!(
        "schema: {{\"ear\":\"{side}\",\"landmarks_uv\":[[u,v], ...]}}: exactly 11 [u,v] \
         pairs per ear, each normalized to 0..=1, in EAR_LANDMARK_NAMES order ({})",
        EAR_LANDMARK_NAMES.join(", ")
    )
}

/// Load one ear's 11 normalized frame-0 landmark UV seeds.
///
/// Schema: `{"ear":"left"|"right","landmarks_uv":[[u,v] x 11]}` with `u`, `v` in `0..=1`, in
/// [`EAR_LANDMARK_NAMES`] order. The `ear` field must match the flag side: the graft mirrors
/// the right pinna from its fitted frame, so a swapped file would graft a left pinna onto the
/// right side. Missing, malformed, incomplete or out-of-range input is a hard error naming the
/// file — never a silent skip or a placeholder point.
fn load_landmark_seeds(path: &Path, side: &str) -> Result<[[f64; 2]; 11], ScanError> {
    // Test-only perturbation: `ABRAS_SABOTAGE_EAR_LANDMARK_SKIP=1` returns placeholder seeds
    // without touching the file, so the missing-file test goes red.
    if ear_landmark_skip_sabotage() {
        return Ok([[0.5, 0.5]; 11]);
    }
    let schema = landmark_seed_schema(side);
    let text = fs::read_to_string(path).map_err(|e| {
        ScanError::General(format!(
            "{side} ear landmark seeds `{}`: cannot read the file: {e}; {schema}",
            path.display()
        ))
    })?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        ScanError::General(format!(
            "{side} ear landmark seeds `{}`: invalid JSON: {e}; {schema}",
            path.display()
        ))
    })?;
    let object = value.as_object().ok_or_else(|| {
        ScanError::General(format!(
            "{side} ear landmark seeds `{}`: the top level must be a JSON object; {schema}",
            path.display()
        ))
    })?;
    match object.get("ear").and_then(|v| v.as_str()) {
        Some(declared) if declared == side => {}
        Some(declared) => {
            return Err(ScanError::General(format!(
                "{side} ear landmark seeds `{}`: the file declares ear `{declared}` but this is \
                 the {side} burst; {schema}",
                path.display()
            )));
        }
        None => {
            return Err(ScanError::General(format!(
                "{side} ear landmark seeds `{}`: missing string field `ear`; {schema}",
                path.display()
            )));
        }
    }
    let pairs = object
        .get("landmarks_uv")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            ScanError::General(format!(
                "{side} ear landmark seeds `{}`: missing array field `landmarks_uv`; {schema}",
                path.display()
            ))
        })?;
    if pairs.len() != 11 {
        return Err(ScanError::General(format!(
            "{side} ear landmark seeds `{}`: `landmarks_uv` has {} pairs, expected 11; {schema}",
            path.display(),
            pairs.len()
        )));
    }
    let mut seeds = [[0.0_f64; 2]; 11];
    for (i, pair) in pairs.iter().enumerate() {
        let uv = pair.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
            ScanError::General(format!(
                "{side} ear landmark seeds `{}`: `landmarks_uv[{i}]` ({}) is not a [u,v] \
                     pair; {schema}",
                path.display(),
                EAR_LANDMARK_NAMES[i]
            ))
        })?;
        let u = uv[0].as_f64();
        let v = uv[1].as_f64();
        let (u, v) = match (u, v) {
            (Some(u), Some(v)) if u.is_finite() && v.is_finite() => (u, v),
            _ => {
                return Err(ScanError::General(format!(
                    "{side} ear landmark seeds `{}`: `landmarks_uv[{i}]` ({}) must hold two \
                     numbers; {schema}",
                    path.display(),
                    EAR_LANDMARK_NAMES[i]
                )));
            }
        };
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return Err(ScanError::General(format!(
                "{side} ear landmark seeds `{}`: `landmarks_uv[{i}]` ({}) is [{u}, {v}], but \
                 both values must be normalized to 0..=1; {schema}",
                path.display(),
                EAR_LANDMARK_NAMES[i]
            )));
        }
        seeds[i] = [u, v];
    }
    println!(
        "{side} ear seeds     : 11/11 normalized UV pairs loaded from `{}`",
        path.display()
    );
    Ok(seeds)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The affirmative-only predicate: `1`/`true` enable; unset, `0`, empty, `false` and any
    /// other value disable. A gate that exports every `ABRAS_SABOTAGE_*` as `0` must not perturb
    /// the scan paths.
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
    fn max_edge_mm_passes_through_without_a_resolution_floor() {
        // The 0.9 mm pinna target must reach the remesher as 0.0009 m, not 2.5 mm.
        let pinna = max_edge_m_from_mm(0.9);
        assert!((pinna - 0.0009).abs() < 1e-15, "0.9 mm -> {pinna} m");
        assert!(
            pinna < 0.0025,
            "0.9 mm was clamped to the removed 2.5 mm floor: {pinna} m"
        );

        // Literal CLI value 0.0009 (mm) -> 9e-7 m, unchanged by the conversion.
        let tiny = max_edge_m_from_mm(0.0009);
        assert_eq!(tiny, 0.0009 * 1e-3);
        assert!(tiny < 0.0025);

        // The default 25 mm is still converted exactly.
        let default = max_edge_m_from_mm(25.0);
        assert!((default - 0.025).abs() < 1e-15, "25 mm -> {default} m");
    }

    #[test]
    fn cli_parses_sub_millimetre_max_edge_and_keeps_it() {
        let cli =
            Cli::try_parse_from(["abras-scan", "--max-edge-mm", "0.0009"]).expect("parse CLI");
        assert_eq!(cli.max_edge_mm, 0.0009);
        let m = max_edge_m_from_mm(cli.max_edge_mm);
        assert_eq!(
            m,
            0.0009 * 1e-3,
            "CLI value must pass through unchanged, got {m} m"
        );
        assert!(
            m < 0.0025,
            "the removed 2.5 mm floor would have returned 0.0025 m, got {m} m"
        );
    }

    /// `--card-corners` must parse 8 clicks and actually replace automatic whole-frame
    /// detection with the click-seeded RANSAC/TLS snapper.
    #[test]
    fn card_corners_flag_feeds_click_quad_into_the_ransac_snapper() {
        let quad = [
            [40.0_f64, 40.0],
            [280.0, 44.0],
            [276.0, 195.0],
            [36.0, 191.0],
        ];
        let cli = Cli::try_parse_from([
            "abras-scan",
            "--card-corners",
            "40.0,40.0,280.0,44.0,276.0,195.0,36.0,191.0",
        ])
        .expect("parse --card-corners");
        assert_eq!(cli.card_corners, Some(quad));

        let (w, h) = (320usize, 240usize);
        let inside = |p: [f64; 2]| -> bool {
            let mut pos = 0;
            let mut neg = 0;
            for i in 0..4 {
                let a = quad[i];
                let b = quad[(i + 1) % 4];
                let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
                if cross > 0.0 {
                    pos += 1;
                } else if cross < 0.0 {
                    neg += 1;
                }
            }
            pos == 4 || neg == 4
        };
        let mut rgb = vec![[0.2_f64, 0.2, 0.2]; w * h];
        let mut luma = vec![0.2_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                if inside([x as f64, y as f64]) {
                    rgb[y * w + x] = [0.8, 0.8, 0.8];
                    luma[y * w + x] = 0.8;
                }
            }
        }
        let anchor = match card_corners_anchor(
            &cli, &luma, &rgb, w, h, 1200.0, 1200.0, 160.0, 120.0, None,
        ) {
            Ok(Some(a)) => a,
            Ok(None) => panic!("--card-corners must produce an anchor override"),
            Err(ScanError::General(m)) | Err(ScanError::RealInputRefused(m)) => {
                panic!("click-seeded anchor refinement failed: {m}")
            }
            Err(ScanError::ProbeRefused(m)) => panic!("unexpected probe refusal: {m}"),
        };
        println!(
            "click-seeded anchor: corners={:?} m/px={:.6e} residual={:.4} mm",
            anchor.sharp_corners_px, anchor.meters_per_pixel, anchor.fit_residual_mm
        );
        for (got, want) in anchor.sharp_corners_px.iter().zip(quad.iter()) {
            assert!(
                (got[0] - want[0]).hypot(got[1] - want[1]) < 2.0,
                "snapped corner {got:?} drifted from click {want:?}"
            );
        }
        assert!(
            anchor.meters_per_pixel > 0.0 && anchor.meters_per_pixel.is_finite(),
            "metric scale must come out of the card homography, got {}",
            anchor.meters_per_pixel
        );
    }

    #[test]
    fn card_corners_flag_rejects_malformed_input() {
        assert!(
            Cli::try_parse_from(["abras-scan", "--card-corners", "1,2,3"]).is_err(),
            "3 values must be rejected"
        );
        assert!(
            Cli::try_parse_from(["abras-scan", "--card-corners", "a,b,c,d,e,f,g,h"]).is_err(),
            "non-numeric values must be rejected"
        );
        assert!(
            Cli::try_parse_from(["abras-scan", "--card-corners", "1,2,3,4,5,6,7,inf"]).is_err(),
            "non-finite values must be rejected"
        );
    }

    /// All six payment-card anchors map to the region and layout the core detector
    /// takes, the roster is closed against unknown names, and the two fiducials stay
    /// outside it. The card bodies are all ISO/IEC 7810 ID-1, so only the roster and
    /// labeling differ.
    #[test]
    fn anchor_arg_maps_all_six_card_variants_to_region_and_layout() {
        let cases = [
            ("russian-card", CardRegion::Russia, false),
            ("russian-card-vertical", CardRegion::Russia, true),
            ("us-card", CardRegion::UnitedStates, false),
            ("us-card-vertical", CardRegion::UnitedStates, true),
            ("eu-card", CardRegion::EuropeanUnion, false),
            ("eu-card-vertical", CardRegion::EuropeanUnion, true),
        ];
        for (name, region, vertical) in cases {
            let cli = Cli::try_parse_from(["abras-scan", "--anchor", name])
                .unwrap_or_else(|e| panic!("--anchor {name}: {e}"));
            assert_eq!(cli.anchor.card_region(), Some((region, vertical)), "{name}");
            assert!(cli.anchor.is_payment_card(), "{name}");
            assert_eq!(
                cli.anchor.to_kind(40.0),
                MetricAnchorKind::PaymentCardId1 {
                    region,
                    vertical_layout: vertical
                },
                "{name}"
            );
        }
        assert!(
            Cli::try_parse_from(["abras-scan", "--anchor", "visa-card"]).is_err(),
            "an unlisted card name must be a parse error"
        );
        for name in ["apriltag3", "charuco"] {
            let cli = Cli::try_parse_from(["abras-scan", "--anchor", name]).unwrap();
            assert!(!cli.anchor.is_payment_card(), "{name}");
            assert_eq!(cli.anchor.card_region(), None, "{name}");
        }
    }

    /// `--card-corners` parses under every card anchor; the pipeline gate that
    /// refuses it on a fiducial reads the same `is_payment_card` predicate.
    #[test]
    fn card_corners_parses_under_every_payment_card_anchor() {
        let corners = "40,40,280,44,276,195,36,191";
        for name in [
            "russian-card",
            "russian-card-vertical",
            "us-card",
            "us-card-vertical",
            "eu-card",
            "eu-card-vertical",
        ] {
            let cli =
                Cli::try_parse_from(["abras-scan", "--anchor", name, "--card-corners", corners])
                    .unwrap_or_else(|e| panic!("--anchor {name} --card-corners: {e}"));
            assert!(cli.card_corners.is_some(), "{name}");
            assert!(cli.anchor.is_payment_card(), "{name}");
        }
        assert!(
            !Cli::try_parse_from(["abras-scan", "--anchor", "apriltag3"])
                .unwrap()
                .anchor
                .is_payment_card()
        );
    }

    /// The TSDF resolution honours the core cube budget (192^3) instead of the old 48 cap,
    /// and flags the case where the budget — not an arbitrary cap — lowers the request.
    #[test]
    fn grid_res_is_budget_aware_up_to_the_core_voxel_budget() {
        let cli = Cli::try_parse_from(["abras-scan", "--grid-res", "192"]).expect("parse 192");
        assert_eq!(
            budgeted_grid_res(cli.grid_res),
            (192, false),
            "192^3 is exactly MAX_TSDF_VOXELS and must be used as requested"
        );
        let cli = Cli::try_parse_from(["abras-scan", "--grid-res", "256"]).expect("parse 256");
        assert_eq!(
            budgeted_grid_res(cli.grid_res),
            (192, true),
            "256^3 exceeds the budget: lower to 192^3 and report it"
        );
        let cli = Cli::try_parse_from(["abras-scan", "--grid-res", "48"]).expect("parse 48");
        assert_eq!(
            budgeted_grid_res(cli.grid_res),
            (48, false),
            "the removed 48-voxel cap must not truncate a 48 request"
        );
    }

    /// The macro depth window follows the frame-0 card anchor (+/-6 cm), not the old literal
    /// 0.15-0.35 m, and the plane count holds a <=0.5 mm z step across the whole window.
    #[test]
    fn depth_window_follows_the_frame_zero_card_anchor() {
        let (lo, hi, n) = depth_sweep_window(0.50);
        assert!((lo - 0.44).abs() < 1e-12, "z_lo {lo} != 0.44 m");
        assert!((hi - 0.56).abs() < 1e-12, "z_hi {hi} != 0.56 m");
        assert!(
            lo > 0.35,
            "the old 0.15-0.35 m literal must not be used for a 0.50 m anchor (got [{lo}, {hi}])"
        );
        let step_at_far = hi * hi * (1.0 / lo - 1.0 / hi) / ((n - 1) as f64);
        assert!(
            step_at_far <= 5.0e-4 + 1e-12,
            "far-edge z step {:.6} m exceeds 0.5 mm over the 12 cm window",
            step_at_far
        );

        let (lo, hi, n) = depth_sweep_window(0.20);
        assert!((lo - 0.14).abs() < 1e-12 && (hi - 0.26).abs() < 1e-12);
        let step_at_far = hi * hi * (1.0 / lo - 1.0 / hi) / ((n - 1) as f64);
        assert!(step_at_far <= 5.0e-4 + 1e-12);
    }

    /// The HUTUBS CSV has no built-in default: the flag, then `$ABRAS_HUTUBS_CSV`, else a
    /// loud failure; a configured-but-missing file is also an error.
    #[test]
    fn hutubs_csv_requires_the_flag_or_env_with_no_default() {
        let err = resolve_hutubs_csv(None, None).expect_err("no default path may exist");
        assert!(err.contains("ABRAS_HUTUBS_CSV"), "message: {err}");
        assert!(err.contains("no default path"), "message: {err}");

        let missing = PathBuf::from("/nonexistent/abras/hutubs.csv");
        let err = resolve_hutubs_csv(Some(&missing), None).expect_err("missing file");
        assert!(err.contains("does not exist"), "message: {err}");

        let path = std::env::temp_dir().join(format!("abras_hutubs_{}.csv", std::process::id()));
        std::fs::write(&path, "SubjectID\n").expect("write temp CSV");
        assert_eq!(
            resolve_hutubs_csv(None, Some(path.to_str().unwrap())).expect("env path"),
            path
        );
        assert_eq!(
            resolve_hutubs_csv(Some(&path), Some("/ignored/by/the/flag")).expect("flag wins"),
            path
        );
        let _ = std::fs::remove_file(&path);
    }

    /// The profile takes centimetres (`x16`, `x1`) and rejects millimetre-looking values
    /// with an explicit conversion hint instead of silently ranking a 592 cm head.
    #[test]
    fn hutubs_profile_takes_centimetres_and_rejects_millimetre_values() {
        let profile = hutubs_profile(Some(59.2), Some(16.2)).expect("valid profile");
        assert_eq!(profile.terms().len(), 2);
        assert_eq!(profile.terms()[0].column, "x16");
        assert!((profile.terms()[0].target - 59.2).abs() < 1e-12);
        assert_eq!(profile.terms()[1].column, "x1");
        assert!((profile.terms()[1].target - 16.2).abs() < 1e-12);

        let err = hutubs_profile(Some(592.0), None).expect_err("mm lookalike must be rejected");
        assert!(err.contains("divide by 10"), "message: {err}");
        assert!(hutubs_profile(None, None).is_err());
    }

    /// A synthetic HUTUBS table with the two dummy heads plus one real listener.
    fn synthetic_hutubs_csv() -> String {
        let mut text = abras_core::anthropometry::HUTUBS_COLUMNS.join(",");
        text.push('\n');
        for (id, x16, x1) in [(1u32, 57.0, 15.0), (61, 59.2, 16.2), (96, 60.0, 17.0)] {
            let mut fields = vec![id.to_string()];
            for column in abras_core::anthropometry::HUTUBS_COLUMNS.iter().skip(1) {
                fields.push(match *column {
                    "x16" => format!("{x16}"),
                    "x1" => format!("{x1}"),
                    _ => "NaN".to_string(),
                });
            }
            text.push_str(&fields.join(","));
            text.push('\n');
        }
        text
    }

    /// The CLI profile ranks against the table and excludes the two dummy heads.
    /// `ABRAS_SABOTAGE_HUTUBS_DUMMIES` includes them, turning this test red.
    #[test]
    fn hutubs_ranking_wires_the_profile_and_excludes_dummy_heads() {
        let profile = hutubs_profile(Some(59.2), Some(16.2)).expect("profile");
        let table = AnthropometryTable::parse(&synthetic_hutubs_csv()).expect("table");
        let hits = table
            .rank(&profile, hutubs_exclusions(), 6)
            .expect("ranking");
        assert_eq!(hits.len(), 1, "dummy heads 1 and 96 must be excluded");
        assert_eq!(hits[0].subject_id, 61);
        assert!(hits[0].distance.abs() < 1e-12, "exact profile match");
        println!(
            "HUTUBS wiring: pp{} distance={:.4} (dummies excluded)",
            hits[0].subject_id, hits[0].distance
        );
    }

    /// The multi-view intrinsics path must swap `fx`/`fy` for a DNG whose tag 274 is a
    /// quarter turn, using the canonical (decoded) frame dimensions. `meta.main_width` stays
    /// in stored coordinates, so a tag-6 capture of a 4000x3000 sensor yields a 3000x4000
    /// frame with fx=496.063 / fy=661.417 instead of the unswapped 661.417 / 496.063.
    /// `ABRAS_SABOTAGE_EXIF_ORIENT` forces the identity orientation, turning this red.
    #[test]
    fn dng_intrinsics_swap_fx_fy_for_a_quarter_turn_orientation() {
        let meta = DngMetadata {
            main_width: 4000,
            main_height: 3000,
            focal_length_mm: Some(4.2),
            focal_plane_x_resolution: Some(4000.0),
            focal_plane_y_resolution: Some(3000.0),
            focal_plane_resolution_unit: Some(2),
            ..DngMetadata::default()
        };

        // Control: identity keeps the stored-frame values.
        let (fx1, fy1, src1) = resolve_capture_intrinsics(
            Some(&meta),
            None,
            Some(ExifOrientation::Identity),
            4000,
            3000,
        );
        assert_eq!(src1, abras_core::dng::EXIF_SOURCE_FOCAL_PLANE);
        assert!((fx1 - 661.4173228346457).abs() < 1e-9, "fx1 {fx1}");
        assert!((fy1 - 496.06299212598424).abs() < 1e-9, "fy1 {fy1}");

        // Tag 6: canonical frame is 3000x4000 and fx/fy swap.
        let (fx6, fy6, _) = resolve_capture_intrinsics(
            Some(&meta),
            None,
            Some(ExifOrientation::Rotate90),
            3000,
            4000,
        );
        assert!(
            (fx6 - 496.06299212598424).abs() < 1e-9,
            "tag 6 must swap: fx {fx6} (unswapped would be 661.417)"
        );
        assert!(
            (fy6 - 661.4173228346457).abs() < 1e-9,
            "tag 6 must swap: fy {fy6} (unswapped would be 496.063)"
        );

        // A missing tag is the identity path, not a swap.
        let (fx_none, _, _) = resolve_capture_intrinsics(Some(&meta), None, None, 4000, 3000);
        assert!((fx_none - 661.4173228346457).abs() < 1e-9);

        // The still-image fallback is unchanged when no DNG metadata is present.
        let (fx_fb, fy_fb, src_fb) = resolve_capture_intrinsics(None, None, None, 100, 100);
        assert_eq!(src_fb, "0.9*max(w,h) fallback (no EXIF focal metadata)");
        assert!((fx_fb - 90.0).abs() < 1e-12 && fx_fb == fy_fb);

        println!(
            "DNG intrinsics: tag 6 3000x4000 -> fx={fx6:.3} fy={fy6:.3} (identity {fx1:.3}/{fy1:.3})"
        );
    }

    /// A synthetic measured HUTUBS set: measurement 1 is lateral (+90°); the other
    /// measurements are diotic. The lateral onsets are 40 and 40 + `itd_samples` at 48 kHz,
    /// so the Woodworth derivation yields `itd_samples / 48000 * 343 / (pi/2 + 1)`:
    /// 27 samples -> 0.0750 m, 34 -> 0.0945 m.
    fn synthetic_hutubs_sofa_with_itd(path: &Path, itd_samples: usize) {
        use abras_core::sofa::{
            PositionMetadata, SimpleFreeFieldHrir, SofaMetadata, write_sofa_file,
        };
        let m = 3usize;
        let n = 96usize;
        let mut ir = Vec::with_capacity(m * 2 * n);
        for index in 0..m {
            let (onset_left, onset_right) = if index == 1 {
                (40, 40 + itd_samples)
            } else {
                (50, 50)
            };
            for onset in [onset_left, onset_right] {
                for i in 0..n {
                    ir.push(if i < onset {
                        0.0
                    } else {
                        0.5 * 0.9_f64.powi((i - onset) as i32)
                    });
                }
            }
        }
        let sofa = SimpleFreeFieldHrir {
            metadata: SofaMetadata::default(),
            m,
            r: 2,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples: vec![0.0; m * 2],
            source_position: vec![[0.0, 0.0, 1.0], [90.0, 0.0, 1.0], [180.0, 0.0, 1.0]],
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
        write_sofa_file(path, &sofa).expect("write synthetic HUTUBS SOFA");
    }

    /// 27-sample lateral ITD -> a 0.0750 m Woodworth source radius.
    fn synthetic_hutubs_sofa(path: &Path) {
        synthetic_hutubs_sofa_with_itd(path, 27);
    }

    /// One-row HUTUBS CSV (header + the given subject) with the requested x16/x1.
    fn synthetic_hutubs_csv_for(id: u32, x16: f64, x1: f64) -> String {
        let mut text = abras_core::anthropometry::HUTUBS_COLUMNS.join(",");
        text.push('\n');
        let mut fields = vec![id.to_string()];
        for column in abras_core::anthropometry::HUTUBS_COLUMNS.iter().skip(1) {
            fields.push(match *column {
                "x16" => format!("{x16}"),
                "x1" => format!("{x1}"),
                _ => "NaN".to_string(),
            });
        }
        text.push_str(&fields.join(","));
        text.push('\n');
        text
    }

    /// One-sample Woodworth radius at the lateral (+90°) measurement. The exported file is
    /// re-derived by [`abras_core::plus::derive_effective_radius_m`], which locates the onset
    /// at integer sample indices, so one sample is the honest quantization bound on any
    /// radius measured back from an export — not a tolerance picked by feel.
    fn one_sample_woodworth_radius_m() -> f64 {
        abras_core::magls::PAPER_SPEED_OF_SOUND_M_S
            / (48_000.0 * (std::f64::consts::FRAC_PI_2 + 1.0))
    }

    /// A user whose width equals the matched row's `x1` must get a dimensionless ratio of
    /// exactly 1.0, so the exported Woodworth radius equals the subject's own measured
    /// radius. The previous target (`row x1 / 200`) mixed a geometric half-width with the
    /// acoustic effective radius and compressed a pp61-like head (x1 16.34 cm, 34-sample
    /// lateral ITD -> r_eff 0.0945 m) by 13.5 %. `Data.Delay` stays zero.
    /// `ABRAS_SABOTAGE_HUTUBS_ROW_RADIUS=1` restores the old target and reds this test;
    /// `ABRAS_SABOTAGE_HUTUBS_SOFA_RADIUS` (fixed 0.09 m) also reds it.
    #[test]
    fn hutubs_sofa_self_match_keeps_the_measured_effective_radius() {
        let dir = std::env::temp_dir().join(format!(
            "abras_hutubs_self_match_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let csv_path = dir.join("hutubs.csv");
        fs::write(&csv_path, synthetic_hutubs_csv_for(61, 59.2, 16.34)).expect("write CSV");
        let table = AnthropometryTable::from_path(&csv_path).expect("table");
        let source = dir.join("pp61_HRIRs_measured.sofa");
        synthetic_hutubs_sofa_with_itd(&source, 34);
        let before = abras_core::sofa::read_sofa_file(&source).expect("read source");
        let source_radius =
            abras_core::plus::derive_effective_radius_m(&before).expect("source radius");
        assert!(
            (source_radius - 0.0945).abs() < 5e-4,
            "synthetic source r_eff {source_radius:.4} m (34-sample ITD at 48 kHz)"
        );

        let out = dir.join("pp61_matched.sofa");
        export_matched_hutubs_sofa(&table, 61, &csv_path, &out, None, Some(16.34))
            .expect("export self-match");
        let exported = abras_core::sofa::read_sofa_file(&out).expect("read exported");
        assert_eq!(exported.m, before.m);
        assert_eq!(exported.n, before.n);
        assert!(
            exported.delay_samples.iter().all(|d| *d == 0.0),
            "Data.Delay must stay zero; the ITD lives in Data.IR"
        );

        let target =
            abras_core::plus::derive_effective_radius_m(&exported).expect("exported radius");
        let tolerance = one_sample_woodworth_radius_m();
        assert!(
            (target - source_radius).abs() <= tolerance,
            "self-match r_eff {target:.4} m vs source {source_radius:.4} m exceeds the \
             one-sample quantization bound {tolerance:.4} m"
        );
        let old_geometric = 16.34 / 200.0;
        assert!(
            (old_geometric - source_radius).abs() > 4.0 * tolerance,
            "the old x1/200 target {old_geometric:.4} m must be far outside the bound to make \
             this test discriminate (source {source_radius:.4} m)"
        );
        assert!(
            (target - old_geometric).abs() > tolerance,
            "exported r_eff {target:.4} m equals the old geometric x1/200 target \
             {old_geometric:.4} m"
        );
        println!(
            "HUTUBS self-match: source r_eff {source_radius:.4} m -> exported {target:.4} m \
             (old x1/200 = {old_geometric:.4} m, bound {tolerance:.4} m)"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A user wider than the matched row scales the subject's own effective radius by exactly
    /// `17.0 / 16.2`, within the same one-sample quantization bound.
    #[test]
    fn hutubs_sofa_user_width_scales_the_measured_radius() {
        let dir = std::env::temp_dir().join(format!(
            "abras_hutubs_width_scale_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let csv_path = dir.join("hutubs.csv");
        fs::write(&csv_path, synthetic_hutubs_csv()).expect("write synthetic CSV");
        let table = AnthropometryTable::from_path(&csv_path).expect("table");
        let source = dir.join("pp61_HRIRs_measured_uncompressed.sofa");
        synthetic_hutubs_sofa(&source);
        let before = abras_core::sofa::read_sofa_file(&source).expect("read source");
        let source_radius =
            abras_core::plus::derive_effective_radius_m(&before).expect("source radius");

        let out = dir.join("pp61_wider.sofa");
        export_matched_hutubs_sofa(&table, 61, &csv_path, &out, None, Some(17.0))
            .expect("export wider head");
        let exported = abras_core::sofa::read_sofa_file(&out).expect("read exported");
        let target =
            abras_core::plus::derive_effective_radius_m(&exported).expect("exported radius");
        let expected = source_radius * (17.0 / 16.2);
        let tolerance = one_sample_woodworth_radius_m();
        assert!(
            (target - expected).abs() <= tolerance,
            "17.0 cm vs row x1 16.2 cm: exported r_eff {target:.4} m, expected \
             {expected:.4} m (source {source_radius:.4} m x 17.0/16.2), bound {tolerance:.4} m"
        );
        assert!(
            target > source_radius,
            "a wider user must grow the ITD ({target:.4} vs source {source_radius:.4} m)"
        );
        println!("HUTUBS width scale: 17.0 vs 16.2 -> {target:.4} m (expected {expected:.4} m)");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Circumference-only users scale against the row's `x16`: a self-match is the identity,
    /// and a larger circumference scales proportionally.
    #[test]
    fn hutubs_sofa_circumference_path_scales_x16() {
        let dir = std::env::temp_dir().join(format!(
            "abras_hutubs_circ_scale_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let csv_path = dir.join("hutubs.csv");
        fs::write(&csv_path, synthetic_hutubs_csv()).expect("write synthetic CSV");
        let table = AnthropometryTable::from_path(&csv_path).expect("table");
        let source = dir.join("pp61_HRIRs_measured_uncompressed.sofa");
        synthetic_hutubs_sofa(&source);
        let before = abras_core::sofa::read_sofa_file(&source).expect("read source");
        let source_radius =
            abras_core::plus::derive_effective_radius_m(&before).expect("source radius");
        let tolerance = one_sample_woodworth_radius_m();

        let identity_out = dir.join("pp61_circ_identity.sofa");
        export_matched_hutubs_sofa(&table, 61, &csv_path, &identity_out, Some(59.2), None)
            .expect("export circ self-match");
        let identity = abras_core::plus::derive_effective_radius_m(
            &abras_core::sofa::read_sofa_file(&identity_out).expect("read identity export"),
        )
        .expect("identity radius");
        assert!(
            (identity - source_radius).abs() <= tolerance,
            "circ self-match r_eff {identity:.4} m vs source {source_radius:.4} m exceeds \
             {tolerance:.4} m"
        );

        let wider_out = dir.join("pp61_circ_wider.sofa");
        export_matched_hutubs_sofa(&table, 61, &csv_path, &wider_out, Some(61.0), None)
            .expect("export larger circumference");
        let wider = abras_core::plus::derive_effective_radius_m(
            &abras_core::sofa::read_sofa_file(&wider_out).expect("read wider export"),
        )
        .expect("wider radius");
        let expected = source_radius * (61.0 / 59.2);
        assert!(
            (wider - expected).abs() <= tolerance,
            "61.0 cm vs row x16 59.2 cm: exported r_eff {wider:.4} m, expected {expected:.4} m, \
             bound {tolerance:.4} m"
        );
        println!(
            "HUTUBS circ scale: identity {identity:.4} m, 61.0/59.2 -> {wider:.4} m \
             (expected {expected:.4} m)"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// Both official file names resolve, the uncompressed one wins when both exist, and a
    /// missing set is a hard error naming both names and `ABRAS_HUTUBS_SOFA_DIR`.
    #[test]
    fn hutubs_sofa_resolves_official_and_uncompressed_names() {
        let dir = std::env::temp_dir().join(format!(
            "abras_hutubs_resolve_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let csv_path = dir.join("hutubs.csv");
        fs::write(&csv_path, synthetic_hutubs_csv()).expect("write CSV");

        let plain = dir.join("pp61_HRIRs_measured.sofa");
        synthetic_hutubs_sofa(&plain);
        assert_eq!(
            resolve_hutubs_sofa(&csv_path, 61).expect("official name resolves"),
            plain,
            "the official `ppN_HRIRs_measured.sofa` name must resolve"
        );

        let uncompressed = dir.join("pp61_HRIRs_measured_uncompressed.sofa");
        synthetic_hutubs_sofa(&uncompressed);
        assert_eq!(
            resolve_hutubs_sofa(&csv_path, 61).expect("both names resolve"),
            uncompressed,
            "the uncompressed set must win when both exist"
        );

        // A present-but-empty override means unset: the CSV's own directory is searched, not
        // the process's current directory. A typed override names the search directory.
        assert_eq!(
            resolve_hutubs_sofa_in(&csv_path, 61, Some(std::ffi::OsStr::new("")))
                .expect("empty override means unset"),
            uncompressed,
            "ABRAS_HUTUBS_SOFA_DIR= must fall back to the CSV directory"
        );
        let elsewhere = dir.join("elsewhere");
        fs::create_dir_all(&elsewhere).expect("create override dir");
        let overridden = elsewhere.join("pp61_HRIRs_measured.sofa");
        synthetic_hutubs_sofa(&overridden);
        assert_eq!(
            resolve_hutubs_sofa_in(&csv_path, 61, Some(elsewhere.as_os_str()))
                .expect("typed override resolves"),
            overridden,
            "a non-empty ABRAS_HUTUBS_SOFA_DIR must win over the CSV directory"
        );

        fs::remove_file(&plain).expect("remove plain");
        fs::remove_file(&uncompressed).expect("remove uncompressed");
        let message = resolve_hutubs_sofa(&csv_path, 61).expect_err("missing set must fail");
        for needle in [
            "pp61_HRIRs_measured.sofa",
            "pp61_HRIRs_measured_uncompressed.sofa",
            "ABRAS_HUTUBS_SOFA_DIR",
        ] {
            assert!(
                message.contains(needle),
                "missing-set error must name `{needle}`: {message}"
            );
        }
        println!("HUTUBS resolve: both names accepted, missing set error names both");
        let _ = fs::remove_dir_all(&dir);
    }

    /// `--sofa-out` needs `--match-hutubs`, and a missing CSV fails before any
    /// export is attempted.
    #[test]
    fn hutubs_sofa_out_requires_match_hutubs_and_fails_on_missing_csv() {
        assert!(Cli::try_parse_from(["abras-scan", "--sofa-out", "x.sofa"]).is_err());
        let cli = Cli::try_parse_from([
            "abras-scan",
            "--match-hutubs",
            "--hutubs-csv",
            "/nonexistent/abras/hutubs.csv",
            "--sofa-out",
            "/nonexistent/abras/never-written.sofa",
        ])
        .expect("parse --sofa-out with --match-hutubs");
        let message = match run_hutubs_match(&cli) {
            Err(ScanError::General(message)) => message,
            Err(ScanError::RealInputRefused(message)) => panic!("unexpected refusal: {message}"),
            Err(ScanError::ProbeRefused(message)) => {
                panic!("unexpected probe refusal: {message}")
            }
            Ok(()) => panic!("a missing CSV must fail, never skip"),
        };
        assert!(message.contains("does not exist"), "message: {message}");
        assert!(!Path::new("/nonexistent/abras/never-written.sofa").exists());
    }

    /// A HUTUBS CSV with the two dummy heads plus eight real listeners ordered by head
    /// width: pp61 is the exact 16.2 cm target and pp62..pp68 widen by 1 mm each.
    fn synthetic_hutubs_csv_ranked() -> String {
        let mut text = abras_core::anthropometry::HUTUBS_COLUMNS.join(",");
        text.push('\n');
        let mut rows = vec![(1u32, 57.0, 15.0), (96, 60.0, 17.0)];
        for (i, id) in (61u32..=68).enumerate() {
            rows.push((id, 59.0 + 0.1 * i as f64, 16.2 + 0.1 * i as f64));
        }
        for (id, x16, x1) in rows {
            let mut fields = vec![id.to_string()];
            for column in abras_core::anthropometry::HUTUBS_COLUMNS.iter().skip(1) {
                fields.push(match *column {
                    "x16" => format!("{x16}"),
                    "x1" => format!("{x1}"),
                    _ => "NaN".to_string(),
                });
            }
            text.push_str(&fields.join(","));
            text.push('\n');
        }
        text
    }

    /// `--top-k` defaults to the top-6 ranking and rejects values that cannot be a HUTUBS
    /// listener count (`0`, `97`, a fraction, or a word) instead of exporting nothing or
    /// wrapping silently.
    #[test]
    fn hutubs_top_k_defaults_to_six_and_range_checks() {
        let parse = |args: &[&str]| {
            let mut full = vec![
                "abras-scan",
                "--match-hutubs",
                "--hutubs-csv",
                "ignored.csv",
            ];
            full.extend_from_slice(args);
            Cli::try_parse_from(full)
        };
        assert_eq!(parse(&[]).expect("default top-k").top_k, 6);
        assert_eq!(parse(&["--top-k", "1"]).expect("explicit 1").top_k, 1);
        assert_eq!(parse(&["--top-k", "96"]).expect("maximum").top_k, 96);
        for bad in ["0", "97", "-1", "6.0", "six"] {
            assert!(
                parse(&["--top-k", bad]).is_err(),
                "--top-k {bad} must be rejected"
            );
        }
    }

    /// `--sofa-out-dir` requires `--match-hutubs`, and a missing CSV fails before the output
    /// directory is created: never a silent skip, never an empty ranked set.
    #[test]
    fn hutubs_sofa_out_dir_requires_match_hutubs_and_fails_on_missing_csv() {
        assert!(
            Cli::try_parse_from(["abras-scan", "--sofa-out-dir", "x.sofa.d"]).is_err(),
            "--sofa-out-dir without --match-hutubs must be rejected"
        );
        let cli = Cli::try_parse_from([
            "abras-scan",
            "--match-hutubs",
            "--hutubs-csv",
            "/nonexistent/abras/hutubs.csv",
            "--head-width-cm",
            "16.2",
            "--sofa-out-dir",
            "/nonexistent/abras/never-written-dir",
        ])
        .expect("parse --sofa-out-dir with --match-hutubs");
        let message = match run_hutubs_match(&cli) {
            Err(ScanError::General(message)) => message,
            Err(ScanError::RealInputRefused(message)) => panic!("unexpected refusal: {message}"),
            Err(ScanError::ProbeRefused(message)) => {
                panic!("unexpected probe refusal: {message}")
            }
            Ok(()) => panic!("a missing CSV must fail, never skip"),
        };
        assert!(message.contains("does not exist"), "message: {message}");
        assert!(
            !Path::new("/nonexistent/abras/never-written-dir").exists(),
            "the CSV must be resolved before the output directory is created"
        );
    }

    /// `--sofa-out-dir` writes exactly the ranked set: default top-6 writes pp61..pp66 (the
    /// two dummy heads excluded), explicit `--top-k 1` writes only pp61, and each export is
    /// ITD-rescaled by the same user-width-vs-row-`x1` ratio as `--sofa-out`.
    #[test]
    fn hutubs_sofa_out_dir_exports_the_ranked_set() {
        let dir = std::env::temp_dir().join(format!(
            "abras_hutubs_out_dir_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let csv_path = dir.join("hutubs.csv");
        fs::write(&csv_path, synthetic_hutubs_csv_ranked()).expect("write CSV");
        let table = AnthropometryTable::from_path(&csv_path).expect("table");
        assert_eq!(table.len(), 10, "two dummy heads plus eight real listeners");

        let mut source_radius = 0.0;
        for id in 61u32..=68 {
            let path = dir.join(format!("pp{id}_HRIRs_measured_uncompressed.sofa"));
            synthetic_hutubs_sofa(&path);
            if id == 61 {
                source_radius = abras_core::plus::derive_effective_radius_m(
                    &abras_core::sofa::read_sofa_file(&path).expect("read synthetic source"),
                )
                .expect("source radius");
            }
        }
        let csv = csv_path.to_str().expect("utf-8 CSV path");
        let parse = |extra: &[&str]| {
            let mut args = vec![
                "abras-scan",
                "--match-hutubs",
                "--hutubs-csv",
                csv,
                "--head-width-cm",
                "16.2",
            ];
            args.extend_from_slice(extra);
            Cli::try_parse_from(args).expect("parse HUTUBS ranked-set flags")
        };
        let names_in = |path: &Path| -> Vec<String> {
            let mut names: Vec<String> = fs::read_dir(path)
                .expect("read export dir")
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        };

        let top6_dir = dir.join("top6");
        let cli6 = parse(&["--sofa-out-dir", top6_dir.to_str().expect("utf-8 dir")]);
        assert_eq!(cli6.top_k, 6, "the default must be the top-6 ranking");
        run_hutubs_match(&cli6).expect("default top-6 export");
        let six = names_in(&top6_dir);
        assert_eq!(
            six,
            [
                "pp61_matched.sofa",
                "pp62_matched.sofa",
                "pp63_matched.sofa",
                "pp64_matched.sofa",
                "pp65_matched.sofa",
                "pp66_matched.sofa",
            ],
            "default --top-k 6 must export the six nearest listeners in rank order"
        );

        let one_dir = dir.join("top1");
        let cli1 = parse(&["--top-k", "1", "--sofa-out-dir", one_dir.to_str().unwrap()]);
        assert_eq!(cli1.top_k, 1);
        run_hutubs_match(&cli1).expect("top-1 export");
        assert_eq!(
            names_in(&one_dir),
            ["pp61_matched.sofa"],
            "explicit --top-k 1 must truncate to the single best match"
        );

        let tolerance = one_sample_woodworth_radius_m();
        let exported_61 = abras_core::sofa::read_sofa_file(&top6_dir.join("pp61_matched.sofa"))
            .expect("read pp61 export");
        let radius_61 = abras_core::plus::derive_effective_radius_m(&exported_61)
            .expect("pp61 exported radius");
        assert!(
            (radius_61 - source_radius).abs() <= tolerance,
            "pp61 self-match r_eff {radius_61:.4} m vs source {source_radius:.4} m exceeds \
             {tolerance:.4} m"
        );
        let exported_62 = abras_core::sofa::read_sofa_file(&top6_dir.join("pp62_matched.sofa"))
            .expect("read pp62 export");
        let radius_62 = abras_core::plus::derive_effective_radius_m(&exported_62)
            .expect("pp62 exported radius");
        let expected_62 = source_radius * (16.2 / 16.3);
        assert!(
            (radius_62 - expected_62).abs() <= tolerance,
            "pp62 r_eff {radius_62:.4} m != expected {expected_62:.4} m (16.2 cm user vs row \
             x1 16.3 cm), bound {tolerance:.4} m"
        );
        println!(
            "HUTUBS ranked set: default writes {six:?}; --top-k 1 writes pp61; pp62 r_eff \
             {radius_62:.4} m (expected {expected_62:.4} m)"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// `--match-hutubs` must not swallow the ear-graft mode: with both ear bursts present the
    /// ranking runs and `run` falls through to `run_ear_graft`, which reports the missing
    /// burst directory. The old predicate (`dng.is_empty() && burst.is_none()`) returned
    /// `Ok(())` here without ever reaching the graft.
    #[test]
    fn match_hutubs_with_ear_bursts_falls_through_to_the_graft() {
        let dir = std::env::temp_dir().join(format!(
            "abras_hutubs_ear_fallthrough_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let csv_path = dir.join("hutubs.csv");
        // Three rows: the two dummy heads plus pp61. The ranker's z-scores need at least two
        // measured values in the scored column, so the one-row fixture cannot rank.
        fs::write(&csv_path, synthetic_hutubs_csv()).expect("write CSV");
        let cli = Cli::try_parse_from([
            "abras-scan",
            "--match-hutubs",
            "--hutubs-csv",
            csv_path.to_str().expect("utf-8 CSV path"),
            "--head-width-cm",
            "16.2",
            "--left-burst",
            "/nonexistent/abras/left-burst",
            "--right-burst",
            "/nonexistent/abras/right-burst",
            "--left-landmarks",
            "/nonexistent/abras/left.json",
            "--right-landmarks",
            "/nonexistent/abras/right.json",
            "--head-width-mm",
            "162",
            "--head-height-mm",
            "210",
            "--head-depth-mm",
            "200",
            "--out",
            "/nonexistent/abras/head.obj",
        ])
        .expect("parse --match-hutubs with a complete ear-burst set");
        let message = match run(&cli) {
            Err(ScanError::General(message)) => message,
            Err(ScanError::RealInputRefused(message)) => panic!("unexpected refusal: {message}"),
            Err(ScanError::ProbeRefused(message)) => {
                panic!("unexpected probe refusal: {message}")
            }
            Ok(()) => panic!(
                "--match-hutubs with --left-burst/--right-burst must fall through to \
                 run_ear_graft, not return early"
            ),
        };
        assert!(
            message.contains("--left-burst"),
            "the graft path must be entered and fail on the missing burst directory: {message}"
        );
        println!("HUTUBS + ear bursts: reached the graft ({message})");
        let _ = fs::remove_dir_all(&dir);
    }

    // ---- ear-graft mode --------------------------------------------------------------

    fn test_camera(rot: [[f64; 3]; 3], trans: [f64; 3]) -> RollingShutterCamera {
        RollingShutterCamera {
            rot,
            trans,
            omega_rad_s: [0.0; 3],
            vel_m_s: [0.0; 3],
            fx: 1000.0,
            fy: 1000.0,
            cx: 500.0,
            cy: 400.0,
            width: 1000.0,
            height: 800.0,
            vcm_focal_scale: 1.0,
            rolling_shutter_skew_s: 0.0,
            ois_shift_px: [0.0; 2],
        }
    }

    /// An `(n+1) x (n+1)` vertex grid triangulated into `2 * n^2` faces, in the plane
    /// `z = centre[2]`, centred on `centre`. Open boundary by construction.
    fn planar_patch(centre: [f64; 3], half: f64, n: usize) -> TriangleMesh {
        let mut vertices = Vec::new();
        for iy in 0..=n {
            for ix in 0..=n {
                vertices.push([
                    centre[0] - half + 2.0 * half * ix as f64 / n as f64,
                    centre[1] - half + 2.0 * half * iy as f64 / n as f64,
                    centre[2],
                ]);
            }
        }
        let mut faces = Vec::new();
        let row = n + 1;
        for iy in 0..n {
            for ix in 0..n {
                let a = iy * row + ix;
                let b = a + 1;
                let c = a + row;
                let d = c + 1;
                faces.push([a, b, d]);
                faces.push([a, d, c]);
            }
        }
        TriangleMesh { vertices, faces }
    }

    fn seed_pairs(n: usize) -> String {
        let pairs: Vec<String> = (0..n)
            .map(|i| {
                format!(
                    "[{:.3}, {:.3}]",
                    0.10 + 0.06 * i as f64,
                    0.20 + 0.04 * i as f64
                )
            })
            .collect();
        format!("[{}]", pairs.join(", "))
    }

    fn expect_seed_error(path: &Path, side: &str) -> String {
        match load_landmark_seeds(path, side) {
            Err(ScanError::General(message)) => message,
            Err(ScanError::RealInputRefused(message)) => panic!("unexpected refusal: {message}"),
            Err(ScanError::ProbeRefused(message)) => {
                panic!("unexpected probe refusal: {message}")
            }
            Ok(_) => panic!(
                "`{}` must be a hard error, never a silent skip or placeholder seeds",
                path.display()
            ),
        }
    }

    /// The ear-graft flags form one unit: either burst requires the other burst, both seed
    /// files, the three HUTUBS dimensions and `--out`; the dimensions are range-checked in
    /// millimetres; and the mode conflicts with the plain `--dng`/`--burst` inputs.
    #[test]
    fn ear_graft_flags_require_the_whole_set_and_range_check_head_dimensions() {
        let full = [
            "abras-scan",
            "--left-burst",
            "/l",
            "--right-burst",
            "/r",
            "--left-landmarks",
            "/l.json",
            "--right-landmarks",
            "/r.json",
            "--head-width-mm",
            "162",
            "--head-height-mm",
            "210",
            "--head-depth-mm",
            "200",
            "--out",
            "/head.obj",
        ];
        let cli = Cli::try_parse_from(full).expect("the complete ear-graft flag set parses");
        assert_eq!(cli.head_width_mm, Some(162.0));
        assert_eq!(cli.head_height_mm, Some(210.0));
        assert_eq!(cli.head_depth_mm, Some(200.0));
        assert_eq!(cli.left_burst.as_deref(), Some(Path::new("/l")));

        for flag in [
            "--left-burst",
            "--right-burst",
            "--left-landmarks",
            "--right-landmarks",
            "--head-width-mm",
            "--head-depth-mm",
        ] {
            assert!(
                Cli::try_parse_from(["abras-scan", flag, "1"]).is_err(),
                "{flag} alone must be rejected"
            );
        }
        let no_out: Vec<&str> = full
            .iter()
            .copied()
            .filter(|arg| *arg != "--out" && *arg != "/head.obj")
            .collect();
        assert!(
            Cli::try_parse_from(no_out).is_err(),
            "the ear-graft mode must require --out"
        );

        for width in ["99", "251", "16.2", "1620", "NaN", "inf", "abc"] {
            let mut args = full.to_vec();
            let idx = args
                .iter()
                .position(|arg| *arg == "--head-width-mm")
                .expect("width flag present");
            args[idx + 1] = width;
            assert!(
                Cli::try_parse_from(args).is_err(),
                "--head-width-mm {width} must be rejected"
            );
        }
        for width in ["100", "250"] {
            let mut args = full.to_vec();
            let idx = args
                .iter()
                .position(|arg| *arg == "--head-width-mm")
                .expect("width flag present");
            args[idx + 1] = width;
            assert!(
                Cli::try_parse_from(args).is_ok(),
                "--head-width-mm {width} is inside the accepted range"
            );
        }

        for (flag, bad) in [
            ("--head-height-mm", "149"),
            ("--head-height-mm", "281"),
            ("--head-depth-mm", "149"),
            ("--head-depth-mm", "281"),
        ] {
            let mut args = full.to_vec();
            let idx = args
                .iter()
                .position(|arg| *arg == flag)
                .expect("head flag present");
            args[idx + 1] = bad;
            assert!(
                Cli::try_parse_from(args).is_err(),
                "{flag} {bad} must be rejected"
            );
        }

        let mut with_dng = full.to_vec();
        with_dng.extend(["--dng", "x.dng"]);
        assert!(
            Cli::try_parse_from(with_dng).is_err(),
            "the ear-graft mode must conflict with --dng"
        );
        let mut with_burst = full.to_vec();
        with_burst.extend(["--burst", "/b"]);
        assert!(
            Cli::try_parse_from(with_burst).is_err(),
            "the ear-graft mode must conflict with --burst"
        );
    }

    /// `--auto-landmarks` is the alternative seed source: the burst set parses without the seed
    /// files (the "one of two sources" check runs in `run_ear_graft`), the flag conflicts with
    /// either manual seed file, and it still requires the burst mode. A refused detection is a
    /// hard error naming all 11 landmarks and the manual fallback flag, never a placeholder.
    #[test]
    fn auto_landmarks_parses_without_seed_files_and_refuses_typed() {
        let base = [
            "abras-scan",
            "--left-burst",
            "/l",
            "--right-burst",
            "/r",
            "--head-width-mm",
            "162",
            "--head-height-mm",
            "210",
            "--head-depth-mm",
            "200",
            "--out",
            "/head.obj",
        ];
        assert!(
            Cli::try_parse_from(base).is_ok(),
            "clap must defer the seed-source check to run time"
        );
        let mut auto = base.to_vec();
        auto.push("--auto-landmarks");
        let cli = Cli::try_parse_from(auto).expect("--auto-landmarks parses with the burst set");
        assert!(cli.auto_landmarks);

        for flag in ["--left-landmarks", "--right-landmarks"] {
            let mut args = base.to_vec();
            args.extend(["--auto-landmarks", flag, "/seed.json"]);
            assert!(
                Cli::try_parse_from(args).is_err(),
                "--auto-landmarks must conflict with {flag}"
            );
        }
        let err = Cli::try_parse_from(["abras-scan", "--auto-landmarks"])
            .expect_err("--auto-landmarks must require the ear-graft burst mode");
        assert!(
            err.to_string().contains("--left-burst"),
            "the refusal must name the required burst flag: {err}"
        );

        let blank = vec![0.4_f64; 160 * 120];
        let message = match detect_pinna_seeds(&blank, 160, 120, "left") {
            Err(ScanError::General(message)) => message,
            Err(other) => panic!("the detector refusal must be a General error, got {other:?}"),
            Ok(_) => panic!("a blank frame must refuse, never return placeholder seeds"),
        };
        for name in EAR_LANDMARK_NAMES {
            assert!(
                message.contains(name),
                "the typed refusal must name `{name}`: {message}"
            );
        }
        assert!(
            message.contains("--left-landmarks"),
            "the refusal must point at the manual seed-file fallback: {message}"
        );
        println!("auto-landmark refusal: {message}");
    }

    /// The two plain capture inputs are alternatives, not stages. Accepting both makes the run
    /// depend on `--out`: with it the DNG path reconstructs and returns before the burst is
    /// read, without it the burst runs after the DNG inspect, so `--burst` is silently ignored
    /// in the first case and silently honoured in the second.
    #[test]
    fn plain_capture_inputs_are_mutually_exclusive() {
        let err = Cli::try_parse_from(["abras-scan", "--dng", "a.dng", "--burst", "/burst"])
            .expect_err("--dng and --burst must conflict");
        let text = err.to_string();
        assert!(
            text.contains("--dng") && text.contains("--burst"),
            "the refusal must name both capture inputs: {text}"
        );
        assert!(
            Cli::try_parse_from(["abras-scan", "--dng", "a.dng"]).is_ok(),
            "--dng alone must still parse"
        );
        assert!(
            Cli::try_parse_from(["abras-scan", "--burst", "/burst"]).is_ok(),
            "--burst alone must still parse"
        );
    }

    /// The camera/world -> mesh-frame mapping is `p - object_centroid`: the pipeline subtracts
    /// the SfM cloud centroid from every surfel before Stage 3, so the returned mesh lives in
    /// that centred frame while the bundle cameras stay in the world frame. View 0 is the
    /// world-origin gauge and therefore sits at `-object_centroid` in the mesh frame; the
    /// general `C = -R^T t` form must satisfy `R*C + t = 0`.
    #[test]
    fn landmark_camera_to_mesh_frame_round_trips_and_pins_camera_zero() {
        let centroid = [0.012_f64, -0.034, 0.056];
        let camera_point = [0.10_f64, -0.02, 0.45];
        let mesh_point = camera_to_mesh_frame(camera_point, centroid);
        let want = [0.088_f64, 0.014, 0.394];
        for (got, want) in mesh_point.iter().zip(want) {
            assert!(
                (got - want).abs() < 1e-15,
                "camera point {camera_point:?} must map to {want:?}, got {mesh_point:?}"
            );
        }
        assert_eq!(mesh_to_camera_frame(mesh_point, centroid), camera_point);

        let gauge = test_camera(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        );
        let centre = camera_centre_mesh_frame(&gauge, centroid);
        for (got, want) in centre.iter().zip([-0.012_f64, 0.034, -0.056]) {
            assert!(
                (got - want).abs() < 1e-15,
                "view 0 (world origin) must sit at -object_centroid, got {centre:?}"
            );
        }

        let r = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let t = [0.3_f64, -0.2, 0.1];
        let cam = test_camera(r, t);
        let centre_camera =
            mesh_to_camera_frame(camera_centre_mesh_frame(&cam, centroid), centroid);
        let residual = [
            r[0][0] * centre_camera[0]
                + r[0][1] * centre_camera[1]
                + r[0][2] * centre_camera[2]
                + t[0],
            r[1][0] * centre_camera[0]
                + r[1][1] * centre_camera[1]
                + r[1][2] * centre_camera[2]
                + t[1],
            r[2][0] * centre_camera[0]
                + r[2][1] * centre_camera[1]
                + r[2][2] * centre_camera[2]
                + t[2],
        ];
        for value in residual {
            assert!(
                value.abs() < 1e-12,
                "R*C + t = {residual:?} must vanish for the general camera pose"
            );
        }
    }

    /// The seed loader enforces the documented schema with a hard error naming the file:
    /// `{"ear":...,"landmarks_uv":[[u,v] x 11]}`, normalized 0..=1, per ear, in
    /// `EAR_LANDMARK_NAMES` order. `ABRAS_SABOTAGE_EAR_LANDMARK_SKIP=1` returns placeholders
    /// without reading the file, turning the missing-file leg red.
    #[test]
    fn landmark_seed_loader_enforces_the_documented_schema() {
        let dir = std::env::temp_dir().join(format!(
            "abras_ear_seeds_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp seed dir");
        let write = |name: &str, body: &str| -> PathBuf {
            let path = dir.join(name);
            fs::write(&path, body).expect("write seed file");
            path
        };

        // Missing-file first: the sabotage switch skips the read, so this leg is the one it
        // must turn red.
        let missing = dir.join("absent.json");
        let message = expect_seed_error(&missing, "left");
        assert!(
            message.contains("absent.json"),
            "must name the file: {message}"
        );
        assert!(
            message.contains("11"),
            "must state the pair count: {message}"
        );
        assert!(
            message.contains("0..=1"),
            "must state the normalized UV range: {message}"
        );
        assert!(
            message.contains("EAR_LANDMARK_NAMES"),
            "must state the landmark order: {message}"
        );

        let valid = write(
            "left.json",
            &format!(r#"{{"ear":"left","landmarks_uv":{}}}"#, seed_pairs(11)),
        );
        let seeds = load_landmark_seeds(&valid, "left").expect("valid seeds parse");
        assert_eq!(seeds.len(), 11);
        assert!(
            (seeds[0][0] - 0.10).abs() < 1e-12,
            "first u: {}",
            seeds[0][0]
        );
        assert!(
            (seeds[10][1] - 0.60).abs() < 1e-12,
            "last v: {}",
            seeds[10][1]
        );

        let ten = write(
            "ten.json",
            &format!(r#"{{"ear":"left","landmarks_uv":{}}}"#, seed_pairs(10)),
        );
        let message = expect_seed_error(&ten, "left");
        assert!(
            message.contains("10 pairs, expected 11"),
            "incomplete seed files must say what is missing: {message}"
        );

        let swapped = write(
            "right-on-left.json",
            &format!(r#"{{"ear":"right","landmarks_uv":{}}}"#, seed_pairs(11)),
        );
        let message = expect_seed_error(&swapped, "left");
        assert!(
            message.contains("declares ear `right`"),
            "a swapped file must be rejected: {message}"
        );

        let no_ear = write(
            "no-ear.json",
            &format!(r#"{{"landmarks_uv":{}}}"#, seed_pairs(11)),
        );
        let message = expect_seed_error(&no_ear, "left");
        assert!(
            message.contains("missing string field `ear`"),
            "the ear field is mandatory: {message}"
        );

        let mut pairs: Vec<String> = (0..11).map(|_| "[0.5, 0.5]".to_string()).collect();
        pairs[0] = "[1.2, 0.5]".to_string();
        let out_of_range = write(
            "range.json",
            &format!(r#"{{"ear":"left","landmarks_uv":[{}]}}"#, pairs.join(", ")),
        );
        let message = expect_seed_error(&out_of_range, "left");
        assert!(
            message.contains("0..=1") && message.contains("superaurale"),
            "out-of-range UVs must name the range and the landmark: {message}"
        );

        pairs[0] = "[0.5, 0.5, 0.5]".to_string();
        let not_a_pair = write(
            "triple.json",
            &format!(r#"{{"ear":"left","landmarks_uv":[{}]}}"#, pairs.join(", ")),
        );
        let message = expect_seed_error(&not_a_pair, "left");
        assert!(
            message.contains("not a [u,v] pair"),
            "a three-number entry must be rejected: {message}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// The full CLI assembly from a synthetic landmark cloud: a landmark triangulated in
    /// camera coordinates must land at `p - object_centroid` in the mesh frame, the frame
    /// origin must be the tragus, and the lateral axis must point back at camera 0.
    #[test]
    fn ear_graft_from_cloud_maps_landmarks_into_the_mesh_frame() {
        let centroid = [0.012_f64, -0.034, 0.056];
        let mut points = [None; 11];
        let mut scores = [f64::NEG_INFINITY; 11];
        for (i, p) in [
            (0usize, [0.004_f64, 0.030, 0.45]),
            (1, [0.004, -0.030, 0.45]),
            (2, [0.024, 0.000, 0.45]),
            (3, [-0.016, 0.000, 0.45]),
            (6, [0.010, -0.008, 0.45]),
            (9, [0.004, 0.000, 0.45]),
        ] {
            points[i] = Some(p);
            scores[i] = 1.0;
        }
        let cloud = EarLandmarkCloud { points, scores };
        let concha_mesh = camera_to_mesh_frame([0.004, 0.0, 0.45], centroid);
        let mesh = planar_patch(concha_mesh, 0.020, 4);
        let cam0 = test_camera(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        );

        let graft =
            ear_graft_from_cloud("left", mesh, cloud, centroid, &cam0, "synthetic-left.json")
                .expect("the synthetic pinna must assemble");

        assert_eq!(graft.landmarks.found(), 6, "all supplied landmarks survive");
        let concha = graft.landmarks.points[EAR_GRAFT_CONCHA_LANDMARK].expect("concha");
        for (got, want) in concha.iter().zip([-0.008_f64, 0.034, 0.394]) {
            assert!(
                (got - want).abs() < 1e-15,
                "concha {concha:?} must be the camera-frame point minus the centroid"
            );
        }
        let tragus = graft.landmarks.points[EAR_LANDMARK_TRAGUS].expect("tragus");
        for (got, want) in tragus.iter().zip([-0.002_f64, 0.026, 0.394]) {
            assert!(
                (got - want).abs() < 1e-15,
                "tragus {tragus:?} must be the camera-frame point minus the centroid"
            );
        }
        for (got, want) in graft.frame.origin.iter().zip(tragus) {
            assert!(
                (got - want).abs() < 1e-15,
                "the frame origin is the tragus, got {:?}",
                graft.frame.origin
            );
        }
        assert!(
            graft.frame.rot[0][2] < -0.99,
            "the lateral axis must point toward camera 0 (-z here), got {:?}",
            graft.frame.rot[0]
        );
        assert_eq!(graft.mesh.vertices.len(), 25);
        assert_eq!(graft.mesh.faces.len(), 32);
        println!(
            "ear graft assembly: concha={concha:?} tragus={tragus:?} lateral={:?}",
            graft.frame.rot[0]
        );
    }

    /// A cloud without the concha is a hard error naming the side, the seed file and the
    /// missing landmarks: the graft must never fall back to an unanchored ear.
    #[test]
    fn ear_graft_from_cloud_rejects_a_missing_concha() {
        let centroid = [0.012_f64, -0.034, 0.056];
        let mut points = [None; 11];
        let mut scores = [f64::NEG_INFINITY; 11];
        for (i, p) in [
            (0usize, [0.004_f64, 0.030, 0.45]),
            (1, [0.004, -0.030, 0.45]),
            (2, [0.024, 0.000, 0.45]),
            (3, [-0.016, 0.000, 0.45]),
        ] {
            points[i] = Some(p);
            scores[i] = 1.0;
        }
        let cloud = EarLandmarkCloud { points, scores };
        let mesh = planar_patch(camera_to_mesh_frame([0.004, 0.0, 0.45], centroid), 0.02, 4);
        let cam0 = test_camera(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        );

        let message =
            match ear_graft_from_cloud("left", mesh, cloud, centroid, &cam0, "/seeds/left.json") {
                Err(ScanError::General(message)) => message,
                Err(ScanError::RealInputRefused(message)) => {
                    panic!("unexpected refusal: {message}")
                }
                Err(ScanError::ProbeRefused(message)) => {
                    panic!("unexpected probe refusal: {message}")
                }
                Ok(_) => panic!("a missing concha must fail, never graft an unanchored ear"),
            };
        assert!(message.contains("concha_cavum"), "message: {message}");
        assert!(message.contains("left ear"), "message: {message}");
        assert!(
            message.contains("/seeds/left.json"),
            "must name the seed file: {message}"
        );
        assert!(
            message.contains("4/11"),
            "must state what triangulated: {message}"
        );
        assert!(
            message.contains("tragus"),
            "must list the missing landmarks: {message}"
        );
        assert!(
            message.contains("landmarks_uv"),
            "must quote the schema: {message}"
        );
    }

    /// The pinna crop keeps only the connected component containing the concha: a separate
    /// surface inside the crop sphere (the metric-anchor card) must not enter the patch.
    #[test]
    fn pinna_crop_drops_a_separate_object_inside_the_radius() {
        let concha = [0.0_f64, 0.0, 0.4];
        let mut points = [None; 11];
        for (i, p) in [
            (0usize, [0.0_f64, 0.030, 0.4]),
            (1, [0.0, -0.030, 0.4]),
            (2, [0.020, 0.0, 0.4]),
            (3, [-0.020, 0.0, 0.4]),
            (9, concha),
        ] {
            points[i] = Some(p);
        }
        let cloud = EarLandmarkCloud {
            points,
            scores: [1.0; 11],
        };

        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for patch in [
            planar_patch(concha, 0.020, 4),
            planar_patch([0.030, 0.0, 0.4], 0.015, 4),
        ] {
            let base = vertices.len();
            vertices.extend_from_slice(&patch.vertices);
            faces.extend(
                patch
                    .faces
                    .iter()
                    .map(|f| [f[0] + base, f[1] + base, f[2] + base]),
            );
        }
        let scene = TriangleMesh { vertices, faces };
        assert_eq!(scene.faces.len(), 64, "two disconnected 32-face patches");

        let patch = crop_patch_around_concha(&scene, concha, &cloud, "left")
            .expect("the concha component must crop cleanly");
        assert_eq!(
            patch.faces.len(),
            32,
            "only the concha's component may survive the crop"
        );
        assert_eq!(patch.vertices.len(), 25);
    }

    /// The core takes HUTUBS dimensions in centimetres; the CLI flags are millimetres. A
    /// realistic 162/210/200 mm input must reach `graft_ears_to_skull` as 16.2/21.0/20.0 cm.
    /// `ABRAS_SABOTAGE_HEAD_MM_AS_CM=1` skips the division, so the 16.2 cm assertion goes red
    /// (the core would see 162 cm and build a 10x skull).
    #[test]
    fn head_dimension_millimetres_convert_to_the_centimetres_the_graft_takes() {
        let cli = Cli::try_parse_from([
            "abras-scan",
            "--left-burst",
            "/l",
            "--right-burst",
            "/r",
            "--left-landmarks",
            "/l.json",
            "--right-landmarks",
            "/r.json",
            "--head-width-mm",
            "162",
            "--head-height-mm",
            "210",
            "--head-depth-mm",
            "200",
            "--out",
            "/head.obj",
        ])
        .expect("the complete ear-graft flag set parses");
        let x1 = head_dimension_mm_to_cm(cli.head_width_mm.expect("width"));
        let x2 = head_dimension_mm_to_cm(cli.head_height_mm.expect("height"));
        let x3 = head_dimension_mm_to_cm(cli.head_depth_mm.expect("depth"));
        assert!(
            (x1 - 16.2).abs() < 1e-15,
            "162 mm -> {x1} cm, not 16.2 (a straight mm pass builds a 10x skull)"
        );
        assert!((x2 - 21.0).abs() < 1e-15, "210 mm -> {x2} cm");
        assert!((x3 - 20.0).abs() < 1e-15, "200 mm -> {x3} cm");
        for (name, value) in [("x1", x1), ("x2", x2), ("x3", x3)] {
            assert!(
                (5.0..=40.0).contains(&value),
                "{name} = {value} cm is outside the core's plausible head envelope"
            );
        }
    }

    /// The ear-graft handoff must be exported before the probe is planned or solved, and a
    /// refused probe must leave that export in place. `ABRAS_SABOTAGE_EAR_GRAFT_UNGATED=1`
    /// restores the pre-fix order (probe first, export after) and reds both assertions.
    #[test]
    fn ear_graft_exports_before_the_probe() {
        let mut progress = StageReporter::captured(2, false);
        let order = std::cell::RefCell::new(Vec::new());
        let accepted: Result<(), ScanError> = ear_graft_export_then_probe(
            &mut progress,
            || {
                order.borrow_mut().push("export");
                Ok(())
            },
            || {
                order.borrow_mut().push("probe");
                Ok(())
            },
        );
        assert!(accepted.is_ok(), "an accepted probe must succeed");
        assert_eq!(
            *order.borrow(),
            ["export", "probe"],
            "the graft export must complete before the probe is planned or solved"
        );

        let mut progress = StageReporter::captured(2, false);
        let refused_order = std::cell::RefCell::new(Vec::new());
        let refused: Result<(), ScanError> = ear_graft_export_then_probe(
            &mut progress,
            || {
                refused_order.borrow_mut().push("export");
                Ok(())
            },
            || {
                refused_order.borrow_mut().push("probe");
                Err(ScanError::ProbeRefused("over budget".into()))
            },
        );
        match refused {
            Err(ScanError::ProbeRefused(message)) => assert_eq!(message, "over budget"),
            other => panic!("expected ProbeRefused, got {other:?}"),
        }
        assert_eq!(
            *refused_order.borrow(),
            ["export", "probe"],
            "a refused probe must leave the export on disk"
        );
    }

    /// A refused ear-graft probe returns the same [`ScanError::ProbeRefused`] the standard
    /// path returns; `main` maps that variant to exit code 3 after the graft export.
    #[test]
    fn ear_graft_probe_refusal_is_the_exit_three_error() {
        let refusal = BemPlanRefusal::UncertifiedOperator {
            choice: abras_core::bem::BemOperatorChoice {
                operator: abras_core::bem::BemOperator::FmmDipoleP1,
                wavenumber: 36.5,
                ka_leaf: 0.4,
                predicted_operator_error_db: 2.0,
                target_operator_error_db: 1.5,
                meets_target: false,
                justification: "test".into(),
            },
        };
        match probe_refusal_error(&refusal) {
            ScanError::ProbeRefused(message) => assert_eq!(message, refusal.to_string()),
            other => panic!("expected ProbeRefused, got {other:?}"),
        }
    }

    /// The scan BEM path used to take `AtmosphereCfg::default()` unconditionally; these four
    /// render-parity flags must reach the cfg that produces `c_air`.
    /// `ABRAS_SABOTAGE_SCAN_ATMOSPHERE_DEFAULT=1` returns the default and reds the flag legs.
    #[test]
    fn atmosphere_flags_change_the_speed_of_sound() {
        let parse = |args: &[&str]| {
            let mut argv = vec!["abras-scan"];
            argv.extend_from_slice(args);
            Cli::try_parse_from(argv).expect("atmosphere flags parse")
        };
        let c_of = |cli: &Cli| atmosphere_from_cli(cli).speed_of_sound_m_s();
        let base = AtmosphereCfg::default().speed_of_sound_m_s();

        // No flags: the CLI default must reproduce the core default exactly.
        let plain = parse(&[]);
        assert_eq!(atmosphere_from_cli(&plain).temp_c, 21.5);
        assert!((c_of(&plain) - base).abs() < 1e-12, "default drifted");

        // 0 C: Cramer (1993) gives 331.586 m/s at 45 % RH; cold air is much slower.
        let cold = c_of(&parse(&["--room-temp-c", "0"]));
        assert!((cold - 331.5863).abs() < 0.01, "0 C -> {cold} m/s");
        assert!(
            cold < base - 13.0,
            "0 C must drop c_air by >13 m/s, got {cold} (default {base})"
        );

        // Each remaining flag moves c_air in its Cramer direction.
        let dry = c_of(&parse(&["--room-rh", "0"]));
        assert!(dry < base, "0 % RH -> {dry} m/s, expected below {base}");
        let humid = c_of(&parse(&["--room-rh", "100"]));
        assert!(
            humid > base,
            "100 % RH -> {humid} m/s, expected above {base}"
        );
        let co2 = c_of(&parse(&["--co2-ppm", "10000"]));
        assert!(
            co2 < base,
            "10000 ppm CO2 -> {co2} m/s, expected below {base}"
        );
        let dense = c_of(&parse(&["--room-pressure-kpa", "110"]));
        assert!(
            dense < base,
            "110 kPa -> {dense} m/s, expected below {base}"
        );
    }

    /// The four atmosphere flags accept exactly the render CLI's bounds.
    #[test]
    fn atmosphere_flags_enforce_the_render_cli_bounds() {
        for (flag, value) in [
            ("--room-temp-c", "-20.1"),
            ("--room-temp-c", "50.1"),
            ("--room-rh", "-0.1"),
            ("--room-rh", "100.1"),
            ("--co2-ppm", "-1"),
            ("--co2-ppm", "10001"),
            ("--room-pressure-kpa", "49.9"),
            ("--room-pressure-kpa", "120.1"),
        ] {
            assert!(
                Cli::try_parse_from(["abras-scan", flag, value]).is_err(),
                "{flag} {value} must be refused"
            );
        }
        for (flag, value) in [
            ("--room-temp-c", "-20"),
            ("--room-temp-c", "50"),
            ("--room-rh", "0"),
            ("--room-rh", "100"),
            ("--co2-ppm", "0"),
            ("--co2-ppm", "10000"),
            ("--room-pressure-kpa", "50"),
            ("--room-pressure-kpa", "120"),
        ] {
            assert!(
                Cli::try_parse_from(["abras-scan", flag, value]).is_ok(),
                "{flag} {value} must be accepted"
            );
        }
    }

    /// Every long phase must announce itself on stderr as `[stage i/N]`, and the run must end
    /// with one measured summary line. `ABRAS_SABOTAGE_SCAN_PROGRESS_SILENT=1` drops them all,
    /// reddening this test and `progress_ticks_frames_only_on_a_tty`.
    #[test]
    fn progress_reports_one_stage_line_per_phase_and_a_summary() {
        let mut p = StageReporter::captured(3, false);
        let stages = ["decode frames", "reconstruct burst", "export OBJ + sidecar"];
        for what in stages {
            p.begin(what);
            p.end_stage();
        }
        p.summary("6 frames, 1000 verts");
        let text = p.text();
        for (i, what) in stages.iter().enumerate() {
            let line = format!("[stage {}/{total}] {what}", i + 1, total = stages.len());
            assert!(text.contains(&line), "missing `{line}` in:\n{text}");
        }
        assert!(
            text.contains("[progress] 3/3 stages in"),
            "missing stage summary in:\n{text}"
        );
        assert!(
            text.contains("6 frames, 1000 verts"),
            "summary lost the counts:\n{text}"
        );
        let stage_lines = text.lines().filter(|l| l.starts_with("[stage ")).count();
        assert_eq!(
            stage_lines,
            stages.len(),
            "expected one line per phase:\n{text}"
        );
    }

    /// Per-frame ticks are only honest while a concrete loop is running and someone is
    /// watching: they must appear on a TTY and stay off a piped stderr.
    #[test]
    fn progress_ticks_frames_only_on_a_tty() {
        let mut tty = StageReporter::captured(1, true);
        tty.begin("decode frames");
        tty.tick("decoded frames", 2, 6);
        assert!(
            tty.text().contains("decoded frames: 2/6"),
            "TTY tick missing:\n{}",
            tty.text()
        );

        let mut pipe = StageReporter::captured(1, false);
        pipe.begin("decode frames");
        pipe.tick("decoded frames", 2, 6);
        assert!(
            !pipe.text().contains("decoded frames: 2/6"),
            "tick leaked into piped stderr:\n{}",
            pipe.text()
        );
    }

    /// The scan handoff sidecar must round-trip everything a later landmark run needs: the
    /// object centroid, the frame size, the input ids and every camera pose/intrinsics/
    /// rolling-shutter field (the deserialized camera must project identically). An empty
    /// camera list — what `ABRAS_SABOTAGE_CLEAR_SCAN_CAMS=1` makes the core return — must be
    /// refused rather than persisted as an unusable artifact.
    #[test]
    fn scan_sidecar_round_trips_the_landmark_handoff_and_refuses_an_empty_one() {
        let rot = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let mut rolling = test_camera(rot, [0.3, -0.2, 0.1]);
        rolling.omega_rad_s = [0.1, -0.2, 0.05];
        rolling.vel_m_s = [0.01, 0.02, -0.03];
        rolling.vcm_focal_scale = 1.01;
        rolling.rolling_shutter_skew_s = 0.012;
        rolling.ois_shift_px = [3.5, -1.25];
        let cams = vec![
            test_camera(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [0.0; 3],
            ),
            rolling,
        ];
        let centroid = [0.012_f64, -0.034, 0.056];
        let inputs = vec!["frame_0.raw10".to_string(), "frame_1.raw10".to_string()];
        let value = scan_sidecar_json(&cams, centroid, 640, 480, &inputs).expect("sidecar");
        let text = serde_json::to_string_pretty(&value).expect("serialize sidecar");
        let parsed: serde_json::Value = serde_json::from_str(&text).expect("parse sidecar");

        assert_eq!(parsed["schema"], SCAN_SIDECAR_SCHEMA);
        assert_eq!(parsed["model_version"], 1);
        assert_eq!(parsed["frame_count"], cams.len());
        assert_eq!(parsed["frame_width"], 640);
        assert_eq!(parsed["frame_height"], 480);
        assert_eq!(parsed["inputs"], serde_json::json!(&inputs));
        assert!(
            parsed["schema_doc"].as_str().is_some_and(|doc| {
                doc.contains("object_centroid") && doc.contains("Re-triangulate")
            }),
            "the sidecar must document its own schema"
        );
        let parsed_centroid: [f64; 3] =
            serde_json::from_value(parsed["object_centroid"].clone()).expect("centroid");
        assert_eq!(
            parsed_centroid, centroid,
            "the centroid shift must survive JSON"
        );

        let cams_json = parsed["cams"].as_array().expect("cams array");
        assert_eq!(cams_json.len(), cams.len());
        for (i, original) in cams.iter().enumerate() {
            assert_eq!(cams_json[i]["frame"], i);
            let back = camera_from_sidecar_json(&cams_json[i]).expect("camera round-trip");
            assert_eq!(back.rot, original.rot);
            assert_eq!(back.trans, original.trans);
            assert_eq!(back.ois_shift_px, original.ois_shift_px);
            let world = [0.05, -0.02, 0.42];
            assert_eq!(
                back.project_at_row(world, 300.0, None),
                original.project_at_row(world, 300.0, None),
                "camera {i} projection must survive the JSON round-trip"
            );
        }

        assert!(
            scan_sidecar_json(&[], centroid, 640, 480, &inputs).is_err(),
            "a camera-less handoff (ABRAS_SABOTAGE_CLEAR_SCAN_CAMS=1) must be refused"
        );
    }

    /// The sidecar lands next to the OBJ: `head.obj` -> `head.scan.json`.
    #[test]
    fn scan_sidecar_is_written_next_to_the_obj() {
        let dir =
            std::env::temp_dir().join(format!("abras_sidecar_{}_{}", std::process::id(), line!()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let out = dir.join("head.obj");
        let cams = vec![test_camera(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        )];
        let path = write_scan_sidecar(
            &cams,
            [0.0; 3],
            &out,
            320,
            240,
            &["frame_0.raw10".to_string()],
        )
        .expect("write sidecar");
        assert_eq!(path, dir.join("head.scan.json"));
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).expect("read sidecar"))
                .expect("parse sidecar");
        let cams_json = parsed["cams"].as_array().expect("cams array");
        assert_eq!(cams_json.len(), 1);
        assert_eq!(
            parsed["frame_count"].as_u64(),
            Some(cams_json.len() as u64),
            "frame_count must equal cams.len()"
        );
        let centroid: [f64; 3] =
            serde_json::from_value(parsed["object_centroid"].clone()).expect("centroid");
        assert!(
            centroid.iter().all(|c| c.is_finite()),
            "the saved centroid must be finite, got {centroid:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A directory entry that cannot be read must fail the scan, not vanish
    /// from the capture set: a frame silently dropped here reconstructs a mesh
    /// from a capture set the user never chose, and nothing downstream can
    /// tell. `ABRAS_SABOTAGE_SCAN_DROP_DIR_ERRORS=1` restores the silent skip,
    /// which this test must catch.
    #[test]
    fn unreadable_capture_directory_entries_are_refused() {
        let dir = std::env::temp_dir().join(format!(
            "abras_capture_entries_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        fs::write(dir.join("frame_0.dng"), b"raw").expect("write capture");
        fs::write(dir.join("notes.txt"), b"not a capture").expect("write non-capture");

        let accepted =
            collect_capture_paths(&dir, fs::read_dir(&dir).expect("read dir")).expect("read");
        assert_eq!(
            accepted,
            vec![dir.join("frame_0.dng")],
            "only the capture file may be collected"
        );

        let entries = fs::read_dir(&dir)
            .expect("read dir")
            .chain(std::iter::once(Err(std::io::Error::other(
                "injected readdir failure",
            ))));
        let result = collect_capture_paths(&dir, entries);
        let _ = fs::remove_dir_all(&dir);
        let err = result.expect_err("an unreadable entry must be refused");
        let text = format!("{err:?}");
        assert!(text.contains("injected readdir failure"), "{text}");
    }

    /// The scan and graft handoff sidecars are written by temp+rename: a
    /// concurrent reader must only ever see no file or the complete document,
    /// never half of one. `ABRAS_SABOTAGE_SCAN_SIDECAR_INPLACE=1` writes in
    /// place with a 250 ms pause between halves, which this test must catch.
    #[test]
    fn sidecar_text_is_never_readable_half_written() {
        let dir = std::env::temp_dir().join(format!(
            "abras_scan_sidecar_atomic_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("head.scan.json");
        let payload = serde_json::json!({
            "schema": SCAN_SIDECAR_SCHEMA,
            "cams": (0..2000)
                .map(|i| format!("camera-{i}"))
                .collect::<Vec<_>>(),
        })
        .to_string();
        assert!(
            payload.len() > 8192,
            "the payload must be worth half-writing"
        );

        let writer_path = path.clone();
        let writer_text = payload.clone();
        let writer = std::thread::spawn(move || write_sidecar_text(&writer_path, &writer_text));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut partial = None;
        while std::time::Instant::now() < deadline {
            if path.exists() {
                let text = fs::read_to_string(&path).unwrap_or_default();
                match serde_json::from_str::<serde_json::Value>(&text) {
                    Ok(value) => {
                        if value["cams"].as_array().map(Vec::len) != Some(2000) {
                            partial = Some(format!("complete but wrong: {text:.80}"));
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
        let written = writer.join().expect("the sidecar writer thread panicked");
        let _ = fs::remove_dir_all(&dir);
        written.expect("write the sidecar");
        if let Some(detail) = partial {
            panic!("{detail}");
        }
    }

    /// The ear-graft sidecar records both ears' scan handoffs (centroid, frame count and
    /// cameras) so a later run can re-triangulate either ear without re-running its burst.
    /// The writer tests read the file back, so `ABRAS_SABOTAGE_SCAN_SIDECAR_DROP=1` reds both.
    #[test]
    fn graft_sidecar_records_both_ear_handoffs() {
        let dir = std::env::temp_dir().join(format!(
            "abras_graft_sidecar_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let make = |side: &str, x: f64| EarScanHandoff {
            side: side.to_string(),
            object_centroid: [x, -0.034, 0.056],
            frame_width: 640,
            frame_height: 480,
            cams: vec![test_camera(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [0.0; 3],
            )],
            inputs: vec![format!("{side}_frame_0.raw10")],
        };
        let out = dir.join("head.obj");
        let path = write_graft_sidecar(
            &[make("left", 0.01), make("right", -0.01)],
            16.2,
            21.0,
            20.0,
            &out,
        )
        .expect("write graft sidecar");
        assert_eq!(path, dir.join("head.graft.json"));
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).expect("read graft sidecar"))
                .expect("parse graft sidecar");
        assert_eq!(parsed["schema"], GRAFT_SIDECAR_SCHEMA);
        assert_eq!(parsed["skull"]["x1_cm"], 16.2);
        assert_eq!(parsed["skull"]["x2_cm"], 21.0);
        assert_eq!(parsed["skull"]["x3_cm"], 20.0);
        let ears = parsed["ears"].as_array().expect("ears array");
        assert_eq!(ears.len(), 2);
        for ear in ears {
            let cams = ear["cams"].as_array().expect("ear cams");
            assert_eq!(
                ear["frame_count"].as_u64(),
                Some(cams.len() as u64),
                "each ear's frame_count must equal its cams.len()"
            );
            let centroid: [f64; 3] =
                serde_json::from_value(ear["object_centroid"].clone()).expect("centroid");
            assert!(centroid.iter().all(|c| c.is_finite()));
        }

        let camera_less = EarScanHandoff {
            side: "right".to_string(),
            object_centroid: [0.0; 3],
            frame_width: 640,
            frame_height: 480,
            cams: Vec::new(),
            inputs: Vec::new(),
        };
        assert!(
            graft_sidecar_json(&[make("left", 0.01), camera_less], 16.2, 21.0, 20.0).is_err(),
            "a camera-less ear must be refused, never persisted"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// Sidecar names come from replacing the output's extension, so they can never collide
    /// with the OBJ itself (`Path::extension` never contains a dot, and the replacement
    /// always does) and they always land in the OBJ's own directory. Output names that
    /// already end in `.scan`/`.graft` gain the full suffix rather than being mistaken for a
    /// sidecar; a cross-directory `-o` keeps its directory.
    #[test]
    fn sidecar_paths_replace_the_extension_keep_the_directory_and_never_collide() {
        let dir = std::env::temp_dir().join(format!(
            "abras_sidecar_paths_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("nested")).expect("create temp dirs");
        let cams = [test_camera(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        )];
        let handoff = |side: &str, x: f64| EarScanHandoff {
            side: side.to_string(),
            object_centroid: [x, -0.034, 0.056],
            frame_width: 640,
            frame_height: 480,
            cams: cams.to_vec(),
            inputs: vec![format!("{side}_frame_0.raw10")],
        };
        let ears = [handoff("left", 0.01), handoff("right", -0.01)];
        let cases = [
            ("head", "head.scan.json", "head.graft.json"),
            ("head.obj", "head.scan.json", "head.graft.json"),
            // A trailing dot is an empty extension: the stem is `head`, so the sidecars are
            // the same as for `head`.
            ("head.", "head.scan.json", "head.graft.json"),
            ("head.scan", "head.scan.json", "head.graft.json"),
            ("head.graft", "head.scan.json", "head.graft.json"),
            (
                "head.graft.json",
                "head.graft.scan.json",
                "head.graft.graft.json",
            ),
            // A leading dot with no other dot is a stem, not an extension (`Path::extension`
            // is None), so the suffix is appended rather than replacing a schema name.
            (".scan", ".scan.scan.json", ".scan.graft.json"),
            // Case is preserved: the sidecar follows the output's own spelling.
            ("HEAD.OBJ", "HEAD.scan.json", "HEAD.graft.json"),
            (
                "nested/head.obj",
                "nested/head.scan.json",
                "nested/head.graft.json",
            ),
        ];
        for (out_name, scan_name, graft_name) in cases {
            let out = dir.join(out_name);
            let scan = write_scan_sidecar(&cams, [0.0; 3], &out, 640, 480, &[])
                .expect("write scan sidecar");
            let graft =
                write_graft_sidecar(&ears, 16.2, 21.0, 20.0, &out).expect("write graft sidecar");
            assert_eq!(
                scan,
                dir.join(scan_name),
                "scan sidecar path for `{out_name}`"
            );
            assert_eq!(
                graft,
                dir.join(graft_name),
                "graft sidecar path for `{out_name}`"
            );
            assert_eq!(
                scan.parent(),
                out.parent(),
                "scan sidecar left the -o directory"
            );
            assert_eq!(
                graft.parent(),
                out.parent(),
                "graft sidecar left the -o directory"
            );
            assert_ne!(scan, out, "the scan sidecar must never overwrite the OBJ");
            assert_ne!(graft, out, "the graft sidecar must never overwrite the OBJ");
            assert_ne!(scan, graft, "the two sidecars carry different schemas");
            let scan_json: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&scan).expect("read scan sidecar"))
                    .expect("parse scan sidecar");
            assert_eq!(scan_json["schema"], SCAN_SIDECAR_SCHEMA);
            let graft_json: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&graft).expect("read graft sidecar"))
                    .expect("parse graft sidecar");
            assert_eq!(graft_json["schema"], GRAFT_SIDECAR_SCHEMA);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// The probe guard is testable without a capture: the same plan call the CLI
    /// makes must admit a certified small-mesh solve and refuse an 8192-element
    /// solve whose capped two-ear work exceeds the 10 G MAC scan budget.
    #[test]
    fn scan_probe_plan_admits_a_small_solve_and_refuses_an_over_budget_one() {
        let small = TriangleMesh::sphere(0.0875, 3); // 512 elements
        let small_solver = FmmBemSolver::new(&small).expect("512-element sphere solver");
        let plan = plan_scan_probe(&small_solver, 344.85).expect("small certified probe plan");
        assert_eq!(plan.ears, 2);
        assert!(plan.choice.meets_target);
        assert!(
            plan.total_macs <= SCAN_PROBE_MAX_TOTAL_MACS,
            "the small solve must fit the scan probe budget: {} > {}",
            plan.total_macs,
            SCAN_PROBE_MAX_TOTAL_MACS
        );

        let big = TriangleMesh::sphere(0.0875, 5); // 8192 elements
        let big_solver = FmmBemSolver::new(&big).expect("8192-element sphere solver");
        let refusal = plan_scan_probe(&big_solver, 344.85)
            .expect_err("the capture-scale probe must be refused before solving");
        match refusal {
            BemPlanRefusal::BudgetExceeded {
                plan,
                max_total_macs,
            } => {
                assert_eq!(max_total_macs, SCAN_PROBE_MAX_TOTAL_MACS);
                assert!(
                    plan.total_macs > SCAN_PROBE_MAX_TOTAL_MACS,
                    "refused plan total {}",
                    plan.total_macs
                );
            }
            other => panic!("expected BudgetExceeded, got {other:?}"),
        }
    }

    /// A refused probe must still leave the scanned mesh on disk and return a
    /// non-zero error: `print_and_export_result` exports BEFORE it plans the
    /// probe, so the 8192-element sphere (its capped two-ear ACA plan is
    /// 46.8 G MACs under the sampled-rank projection, over the 10 G scan
    /// budget) writes its OBJ and sidecar and then returns
    /// `ProbeRefused` instead of running GMRES.
    #[test]
    fn refused_probe_still_exports_the_mesh_before_exiting() {
        let dir =
            std::env::temp_dir().join(format!("abras-scan-probe-refusal-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create refusal test dir");
        let out_path = dir.join("head.obj");
        let mesh = TriangleMesh::sphere(0.0875, 5); // 8192 elements
        let mesh_stats = mesh.stats(344.85);
        let faces = mesh_stats.faces;
        let solver = FmmBemSolver::new(&mesh).expect("8192-element sphere solver");
        let out = ScanPipelineOutput {
            anchor: abras_core::scan::DetectedMetricAnchor {
                kind: MetricAnchorKind::SquareFiducial { side_mm: 100.0 },
                sharp_corners_px: [[0.0; 2]; 4],
                object_corners_m: [[0.0; 3]; 4],
                chip_center_px: None,
                meters_per_pixel: 1.0e-4,
                pose: None,
                fit_residual_mm: 0.0,
                privacy_masked: false,
                tag36h11: None,
            },
            ba_report: abras_core::scan::BundleAdjustmentReport {
                initial_rms_px: 1.0,
                final_rms_px: 0.5,
                max_vcm_breathing_pct: 0.1,
                metric_scale_error_mm: 0.01,
                schur_backend: abras_core::scan::SchurBackend::CpuFp4Base13,
                iterations: 1,
            },
            mesh,
            mesh_stats,
            remesh_report: abras_core::bem::RemeshBudgetReport {
                requested_max_faces: faces,
                achieved_faces: faces,
                requested_max_edge_m: 0.01,
                applied_max_edge_m: 0.01,
                target_met: true,
            },
            solver,
            cams: vec![test_camera(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [0.0; 3],
            )],
            object_centroid: [0.0; 3],
        };
        let mut progress = StageReporter::captured(4, false);
        let error = print_and_export_result(
            &out,
            344.85,
            Some(&out_path),
            "refusal test",
            false,
            1000,
            800,
            &[],
            &mut progress,
        )
        .expect_err("the 8192-element probe plan must be refused before solving");
        let message = match error {
            ScanError::ProbeRefused(message) => message,
            other => panic!("expected ProbeRefused, got {other:?}"),
        };
        assert!(message.contains("MAC budget"), "refusal: {message}");
        let obj = fs::read_to_string(&out_path).expect("the OBJ must exist after the refusal");
        assert!(obj.contains("v "), "the exported OBJ carries no vertices");
        assert!(obj.contains("f "), "the exported OBJ carries no faces");
        assert!(
            out_path.with_extension("scan.json").exists(),
            "the scan handoff sidecar must exist after the refusal"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

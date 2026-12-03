//! The GUI's export surface: HeSuVi WAV, Equalizer APO `config.txt`, BEM SOFA.
//!
//! These three exports were CLI-only. Each section calls the same `abras-core`
//! entry points the CLI uses — nothing here re-implements an exporter:
//!
//! 1. **HeSuVi WAV** — [`abras_core::hesuvi::HeSuViHrirSet::from_sofa`] +
//!    [`abras_core::hesuvi::HeSuViHrirSet::write_wav`]: 14 interleaved 32-bit
//!    float channels at 48 kHz, 24,000 samples per direction, normalised to
//!    -2 dBFS.
//! 2. **Equalizer APO config** — [`abras_core::apo::ApoConfig::hesuvi`] at the
//!    chosen device rate (48 kHz only; APO will not create the convolver for a
//!    mismatched rate), with the rendered text shown before it is written.
//! 3. **BEM SOFA** — [`abras_core::sofa::sofa_from_bem_solver`] (FMM-BEM solve +
//!    spherical-Fibonacci direction grid) written as an AES69
//!    `SimpleFreeFieldHRIR` file. This is the slow one: it runs on a worker
//!    thread, reports its stage, and can be cancelled. Cancellation is checked
//!    at every stage boundary and immediately before the write, so a cancelled
//!    export never leaves a partial SOFA. The core solve itself is one blocking
//!    call and is not interruptible mid-solve; a cancel issued during the solve
//!    takes effect as soon as it returns.
//!
//! # Wiring
//!
//! Wired into `main.rs`: `mod export_ui;`, an `export_ui: export_ui::ExportUi`
//! field on `App`, its `Default` in the constructor, and `self.export_ui.show(ctx)`
//! in `fn windows`. `tests/export_ui.rs` additionally pulls this file in by path
//! (the same harness `tests/playback.rs` uses) so the module and its tests can
//! run without a windowed `main`.
//!
//! # Writes
//!
//! Every artifact is written through [`write_file_atomic`]: a same-directory
//! temporary created with `create_new`, plus `rename`, with the temporary
//! removed on every error path. A failed or cancelled export therefore cannot
//! leave a half-written file at the destination. A destination that resolves to
//! the export's own source (the measured SOFA, the head mesh) is refused before
//! any work starts, so an export can never rename over its input.
//!
//! # Sabotage switches (env-gated, affirmative `1`/`true` only)
//!
//! Read through [`export_sabotage`], `#[cfg(test)]`-gated like
//! [`crate::ipc::gui_sabotage`]: production builds compile the read out and
//! never let an environment variable change behavior.
//!
//! - `ABRAS_SABOTAGE_EXPORT_SKIP_WRITE` — skip every artifact write, so the
//!   "writes a parseable artifact" tests can be shown red.
//! - `ABRAS_SABOTAGE_EXPORT_IGNORE_CANCEL` — ignore the cancellation flag, so
//!   the BEM cancel tests can be shown red.
//! - `ABRAS_SABOTAGE_EXPORT_APO_RATE` — force the APO device rate to 48 kHz, so
//!   the rate-mismatch refusal test can be shown red.
//! - `ABRAS_SABOTAGE_EXPORT_ALLOW_SAME_FILE` — drop the source-equals-destination
//!   guard, so those refusal tests can be shown red.
//! - `ABRAS_SABOTAGE_EXPORT_IGNORE_DISCONNECT` — swallow a dropped BEM worker
//!   channel, so the "worker vanished" test can be shown red.
//! - `ABRAS_SABOTAGE_EXPORT_STAGE_ORDER` — announce the solver before the mesh
//!   load, so the stage-order test can be shown red.
//! - `ABRAS_SABOTAGE_EXPORT_APO_NAME` — drop the APO Convolution-name binding,
//!   so the mismatch test can be shown red.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;

use abras_core::apo::ApoConfig;
use abras_core::atmosphere::AtmosphereCfg;
use abras_core::bem::{FmmBemSolver, TriangleMesh};
use abras_core::hesuvi::{
    HESUVI_CHANNELS, HESUVI_RESPONSE_SAMPLES, HESUVI_SAMPLE_RATE_HZ, HeSuViHrirSet,
};
use abras_core::mesh_io;
use abras_core::sofa::{self, SimpleFreeFieldHrir};

/// APO `config.txt` default file name (the name Equalizer APO reads).
pub const DEFAULT_APO_CONFIG_NAME: &str = "config.txt";
/// Convolution file name embedded in the APO config by default.
pub const DEFAULT_APO_WAV_NAME: &str = "hesuvi.wav";
/// BEM SOFA default output file name.
pub const DEFAULT_BEM_SOFA_NAME: &str = "bem.sofa";
/// Default direction distance for the BEM SOFA grid, in metres.
pub const DEFAULT_BEM_DISTANCE_M: f64 = 1.0;

/// A typed export refusal or failure.
///
/// The variants exist so tests (and the panel) can tell "you have not set the
/// input yet" from "the file is not there" from "the exporter refused the
/// request" without parsing prose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExportError {
    /// A required text/path field is empty.
    MissingInput(&'static str),
    /// The named input path does not exist (or is not a file).
    NotFound { field: &'static str, path: PathBuf },
    /// An exporter or its input validation refused the request.
    Refused { step: &'static str, message: String },
    /// The operator cancelled the job before it finished.
    Cancelled,
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingInput(field) => write!(f, "set the {field}"),
            Self::NotFound { field, path } => {
                write!(f, "{field} `{}` does not exist", path.display())
            }
            Self::Refused { step, message } => write!(f, "{step}: {message}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for ExportError {}

/// `Result` alias for the export surface.
pub type ExportResult<T> = Result<T, ExportError>;

fn require_input(field: &'static str, path: &Path) -> ExportResult<()> {
    if path.as_os_str().is_empty() {
        return Err(ExportError::MissingInput(field));
    }
    Ok(())
}

fn require_file(field: &'static str, path: &Path) -> ExportResult<()> {
    require_input(field, path)?;
    if !path.is_file() {
        return Err(ExportError::NotFound {
            field,
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

/// Test-only perturbation switch, the same policy as `ipc::gui_sabotage`:
/// only an explicit `1` / `true` enables it, and the read is compiled out of
/// production builds. A variable set to `0` (or anything else) never changes
/// behavior.
fn export_sabotage(name: &str) -> bool {
    #[cfg(test)]
    {
        static FLAGS: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<String, bool>>,
        > = std::sync::OnceLock::new();
        let flags = FLAGS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let mut flags = flags.lock().unwrap_or_else(|poison| poison.into_inner());
        *flags.entry(name.to_string()).or_insert_with(|| {
            matches!(
                std::env::var(name).ok().as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        let _ = name;
        false
    }
}

fn skip_write_sabotage() -> bool {
    export_sabotage("ABRAS_SABOTAGE_EXPORT_SKIP_WRITE")
}

fn ignore_cancel_sabotage() -> bool {
    export_sabotage("ABRAS_SABOTAGE_EXPORT_IGNORE_CANCEL")
}

fn apo_rate_sabotage() -> bool {
    export_sabotage("ABRAS_SABOTAGE_EXPORT_APO_RATE")
}

fn allow_same_file_sabotage() -> bool {
    export_sabotage("ABRAS_SABOTAGE_EXPORT_ALLOW_SAME_FILE")
}

fn ignore_disconnect_sabotage() -> bool {
    export_sabotage("ABRAS_SABOTAGE_EXPORT_IGNORE_DISCONNECT")
}

fn stage_order_sabotage() -> bool {
    export_sabotage("ABRAS_SABOTAGE_EXPORT_STAGE_ORDER")
}

fn apo_name_binding_sabotage() -> bool {
    export_sabotage("ABRAS_SABOTAGE_EXPORT_APO_NAME")
}

/// True when `a` and `b` resolve to the same file on disk.
///
/// Canonicalisation catches `..` components and symlinks; on Unix the
/// device+inode pair also catches hard links, which canonicalisation cannot.
fn same_file(a: &Path, b: &Path) -> bool {
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(a), std::fs::canonicalize(b))
        && a == b
    {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            return a.dev() == b.dev() && a.ino() == b.ino();
        }
    }
    false
}

/// True when writing `destination` would replace the existing `source`.
fn destination_is_source(source: &Path, destination: &Path) -> bool {
    !allow_same_file_sabotage() && same_file(source, destination)
}

/// The typed refusal for a destination that resolves to its own source.
fn refuse_same_file(step: &'static str, source: &Path, destination: &Path) -> ExportError {
    ExportError::Refused {
        step,
        message: format!(
            "the destination `{}` is the same file as the source `{}`; refusing to overwrite it",
            destination.display(),
            source.display()
        ),
    }
}

/// The refusal when the APO `Convolution:` name does not name the WAV this
/// session exported.
///
/// The embedded value is an Equalizer APO (Windows) path, so the comparison is
/// on the final component, split on both separators and case-insensitive. A
/// mismatch would make APO convolve a different file than the one just written.
fn apo_wav_mismatch(embedded: &str, exported: &Path) -> Option<String> {
    let embedded = embedded.trim();
    if embedded.is_empty() {
        // The MissingInput refusal owns the empty case.
        return None;
    }
    let exported_name = exported.file_name().and_then(|name| name.to_str())?;
    let embedded_name = embedded
        .rsplit(['/', '\\'])
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or(embedded);
    if embedded_name.eq_ignore_ascii_case(exported_name) {
        return None;
    }
    Some(format!(
        "the Convolution name `{embedded}` does not match the HeSuVi WAV this session exported \
         (`{}`); APO would convolve a different file",
        exported.display()
    ))
}

/// Write `path` through a same-directory temporary plus `rename`.
///
/// The closure writes the temporary; on any error the temporary is removed and
/// the destination is left untouched. Returns the finished file's size.
fn write_file_atomic(
    path: &Path,
    write: impl FnOnce(&Path) -> Result<(), String>,
) -> ExportResult<u64> {
    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::fs::create_dir_all(&parent).map_err(|error| ExportError::Refused {
        step: "write",
        message: format!("cannot create {}: {error}", parent.display()),
    })?;
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "export".to_string());
    let tmp = parent.join(format!(
        ".{name}.tmp-{}-{}",
        std::process::id(),
        NEXT_TMP.fetch_add(1, Ordering::Relaxed)
    ));
    // Claim the temporary with `create_new` before handing its path to the
    // writer: a pre-existing entry (including a symlink planted at the
    // predictable name) is refused instead of being followed or truncated by
    // the writer's own `File::create`.
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|error| ExportError::Refused {
            step: "write",
            message: format!("cannot create the temporary {}: {error}", tmp.display()),
        })?;
    let written = (|| -> ExportResult<()> {
        write(&tmp).map_err(|message| ExportError::Refused {
            step: "write",
            message,
        })?;
        std::fs::rename(&tmp, path).map_err(|error| ExportError::Refused {
            step: "write",
            message: format!(
                "cannot move the finished file to {}: {error}",
                path.display()
            ),
        })
    })();
    if let Err(error) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(error);
    }
    std::fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|error| ExportError::Refused {
            step: "write",
            message: format!("cannot stat {}: {error}", path.display()),
        })
}

// ---------------------------------------------------------------------------
// HeSuVi WAV
// ---------------------------------------------------------------------------

/// What a finished HeSuVi export produced.
#[derive(Clone, Debug, PartialEq)]
pub struct HesuviReport {
    pub wav: PathBuf,
    pub channels: usize,
    pub sample_rate_hz: u32,
    pub samples_per_channel: usize,
    /// Peak across all channels after the -2 dBFS normalisation.
    pub peak_dbfs: f64,
    pub bytes: u64,
}

/// Load a measured SOFA and write the 14-channel HeSuVi WAV.
pub fn export_hesuvi(sofa_path: &Path, wav_path: &Path) -> ExportResult<HesuviReport> {
    require_file("source SOFA", sofa_path)?;
    require_input("HeSuVi WAV output", wav_path)?;
    // The WAV write is a rename; a destination that resolves to the measured
    // SOFA would destroy the export's own input.
    if destination_is_source(sofa_path, wav_path) {
        return Err(refuse_same_file("HeSuVi WAV output", sofa_path, wav_path));
    }
    let set = HeSuViHrirSet::from_sofa(sofa_path).map_err(|error| ExportError::Refused {
        step: "HeSuVi assembly",
        message: error.to_string(),
    })?;
    let bytes = if skip_write_sabotage() {
        0
    } else {
        write_file_atomic(wav_path, |tmp| {
            set.write_wav(tmp).map_err(|error| error.to_string())
        })?
    };
    let peak = f64::from(set.peak());
    Ok(HesuviReport {
        wav: wav_path.to_path_buf(),
        channels: set.channels().len(),
        sample_rate_hz: set.sample_rate(),
        samples_per_channel: set.samples_per_channel(),
        peak_dbfs: 20.0 * peak.log10(),
        bytes,
    })
}

// ---------------------------------------------------------------------------
// Equalizer APO config
// ---------------------------------------------------------------------------

/// What a finished APO export produced.
#[derive(Clone, Debug, PartialEq)]
pub struct ApoReport {
    pub config: PathBuf,
    /// The convolution file name embedded in the `Convolution:` line.
    pub wav_file: String,
    pub device_rate_hz: u32,
    /// The exact text written to `config.txt` (also the preview).
    pub text: String,
    pub bytes: u64,
}

/// Derive the HeSuVi-mode APO config and write it.
///
/// The document is a function of exactly two values: the `Convolution:` file
/// name and the device rate. Neither the WAV it names nor a SOFA is read here;
/// the WAV is produced by [`export_hesuvi`], and that provenance belongs to the
/// caller. (An earlier version took the source SOFA as an argument and never
/// read it, implying a verification that did not happen; the argument is gone.)
/// The GUI binds the name to the WAV it just exported and refuses a mismatch.
///
/// `wav_file` is embedded verbatim in the `Convolution:` line; Equalizer APO
/// runs on Windows, so it is the operator's path, not a Linux path resolved
/// here. The device rate must equal the 48 kHz IR rate — APO refuses to create
/// the convolver otherwise, and [`ApoConfig::hesuvi`] refuses it first.
pub fn export_apo(
    wav_file: &str,
    device_rate_hz: u32,
    config_path: &Path,
) -> ExportResult<ApoReport> {
    let wav_file = wav_file.trim();
    if wav_file.is_empty() {
        return Err(ExportError::MissingInput(
            "HeSuVi WAV file name for the Convolution line",
        ));
    }
    require_input("APO config output", config_path)?;
    // When the Convolution name is also a local file (the GUI exports the WAV
    // on this machine), the config must not be written over it.
    let wav_path = Path::new(wav_file);
    if wav_path.is_file() && destination_is_source(wav_path, config_path) {
        return Err(refuse_same_file("APO config output", wav_path, config_path));
    }
    // SABOTAGE (env-gated, test-only): force the matching rate so the
    // rate-mismatch refusal test can be shown red.
    let rate = if apo_rate_sabotage() {
        HESUVI_SAMPLE_RATE_HZ
    } else {
        device_rate_hz
    };
    let config = ApoConfig::hesuvi(wav_file, rate).map_err(|error| ExportError::Refused {
        step: "APO config",
        message: error.to_string(),
    })?;
    let text = config.render().map_err(|error| ExportError::Refused {
        step: "APO config",
        message: error.to_string(),
    })?;
    let bytes = if skip_write_sabotage() {
        0
    } else {
        write_file_atomic(config_path, |tmp| {
            std::fs::write(tmp, text.as_bytes()).map_err(|error| error.to_string())
        })?
    };
    Ok(ApoReport {
        config: config_path.to_path_buf(),
        wav_file: wav_file.to_string(),
        device_rate_hz: rate,
        text,
        bytes,
    })
}

// ---------------------------------------------------------------------------
// BEM SOFA
// ---------------------------------------------------------------------------

/// One BEM SOFA export request. Fixed conventions (48 kHz, 4096 samples per
/// IR) come from [`abras_core::sofa`]; the direction count and distance are the
/// operator's choice, exactly as on the CLI.
#[derive(Clone, Debug, PartialEq)]
pub struct BemExportRequest {
    /// Watertight head mesh (`.obj` or `.ply`).
    pub mesh: PathBuf,
    /// Destination SOFA file.
    pub out: PathBuf,
    /// Directions on the spherical Fibonacci grid (256..=1200).
    pub directions: usize,
    /// Grid radius in metres.
    pub distance_m: f64,
    pub sample_rate_hz: u32,
    pub ir_len: usize,
    pub atmosphere: AtmosphereCfg,
    pub use_cuda: bool,
}

impl Default for BemExportRequest {
    fn default() -> Self {
        Self {
            mesh: PathBuf::new(),
            out: PathBuf::from(DEFAULT_BEM_SOFA_NAME),
            directions: sofa::BEM_SOFA_DIRECTION_COUNT,
            distance_m: DEFAULT_BEM_DISTANCE_M,
            sample_rate_hz: sofa::BEM_SOFA_SAMPLE_RATE_HZ,
            ir_len: sofa::BEM_SOFA_IR_LEN,
            atmosphere: AtmosphereCfg::default(),
            use_cuda: false,
        }
    }
}

impl BemExportRequest {
    /// Validate everything that can be checked before the solve starts.
    pub fn validate(&self) -> ExportResult<()> {
        require_file("head mesh", &self.mesh)?;
        require_input("BEM SOFA output", &self.out)?;
        // The SOFA write is a rename; a destination that resolves to the mesh
        // would destroy the export's own input.
        if destination_is_source(&self.mesh, &self.out) {
            return Err(refuse_same_file("BEM SOFA output", &self.mesh, &self.out));
        }
        if !(sofa::BEM_SOFA_MIN_DIRECTIONS..=sofa::BEM_SOFA_MAX_DIRECTIONS)
            .contains(&self.directions)
        {
            return Err(ExportError::Refused {
                step: "BEM export",
                message: format!(
                    "direction count must be in {}..={}, got {}",
                    sofa::BEM_SOFA_MIN_DIRECTIONS,
                    sofa::BEM_SOFA_MAX_DIRECTIONS,
                    self.directions
                ),
            });
        }
        if !self.distance_m.is_finite() || self.distance_m <= 0.0 {
            return Err(ExportError::Refused {
                step: "BEM export",
                message: format!(
                    "direction distance must be finite and positive, got {}",
                    self.distance_m
                ),
            });
        }
        if self.ir_len < 256 || !self.ir_len.is_power_of_two() {
            return Err(ExportError::Refused {
                step: "BEM export",
                message: format!(
                    "IR length must be a power of two >= 256, got {}; the synthesizer's \
                     inverse FFT would otherwise be truncated",
                    self.ir_len
                ),
            });
        }
        if self.sample_rate_hz == 0 {
            return Err(ExportError::Refused {
                step: "BEM export",
                message: "sample rate must be non-zero".to_string(),
            });
        }
        self.atmosphere
            .validate()
            .map_err(|message| ExportError::Refused {
                step: "BEM export",
                message: format!("invalid atmosphere: {message}"),
            })?;
        Ok(())
    }
}

/// Stages a BEM export passes through, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BemStage {
    LoadingMesh,
    BuildingSolver,
    Synthesizing,
    Writing,
}

impl BemStage {
    /// Operator-facing stage text.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::LoadingMesh => "loading the head mesh",
            Self::BuildingSolver => "building the FMM-BEM solver",
            Self::Synthesizing => "synthesizing bilateral HRIRs (the slow part)",
            Self::Writing => "writing the SOFA file",
        }
    }

    /// Fraction complete for the progress bar. Deliberately coarse: the solve
    /// is one blocking core call, so there is no honest finer progress.
    #[must_use]
    pub fn progress(self) -> f32 {
        match self {
            Self::LoadingMesh => 0.05,
            Self::BuildingSolver => 0.20,
            Self::Synthesizing => 0.50,
            Self::Writing => 0.95,
        }
    }

    fn rank(self) -> usize {
        match self {
            Self::LoadingMesh => 0,
            Self::BuildingSolver => 1,
            Self::Synthesizing => 2,
            Self::Writing => 3,
        }
    }
}

/// What a finished BEM export produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BemExportReport {
    pub path: PathBuf,
    pub directions: usize,
    pub receivers: usize,
    pub ir_length: usize,
    pub sample_rate_hz: u32,
    pub bytes: u64,
}

/// The expensive half of a BEM export, behind a trait so tests can inject a
/// fake and never run a real solve.
pub trait BemSynthesizer: Send + Sync {
    fn build_sofa(
        &self,
        request: &BemExportRequest,
        cancel: &AtomicBool,
        on_stage: &mut dyn FnMut(BemStage),
    ) -> ExportResult<SimpleFreeFieldHrir>;
}

/// The real synthesizer: mesh -> [`FmmBemSolver`] -> HRIRs -> SOFA record.
#[derive(Clone, Copy, Debug, Default)]
pub struct RealBemSynthesizer;

impl BemSynthesizer for RealBemSynthesizer {
    fn build_sofa(
        &self,
        request: &BemExportRequest,
        cancel: &AtomicBool,
        on_stage: &mut dyn FnMut(BemStage),
    ) -> ExportResult<SimpleFreeFieldHrir> {
        // SABOTAGE (env-gated, test-only): announce the solver before the mesh
        // is loaded, so the stage-order test can be shown red.
        if stage_order_sabotage() {
            on_stage(BemStage::BuildingSolver);
        }
        on_stage(BemStage::LoadingMesh);
        if is_cancelled(cancel) {
            return Err(ExportError::Cancelled);
        }
        let mesh = load_head_mesh(&request.mesh)?;
        on_stage(BemStage::BuildingSolver);
        if is_cancelled(cancel) {
            return Err(ExportError::Cancelled);
        }
        let solver = FmmBemSolver::new_with_cuda(&mesh, request.use_cuda).map_err(|error| {
            ExportError::Refused {
                step: "BEM solver",
                message: error.to_string(),
            }
        })?;
        if is_cancelled(cancel) {
            return Err(ExportError::Cancelled);
        }
        let directions = sofa::bem_sofa_direction_grid(request.directions, request.distance_m)
            .map_err(|error| ExportError::Refused {
                step: "BEM directions",
                message: error.to_string(),
            })?;
        on_stage(BemStage::Synthesizing);
        if is_cancelled(cancel) {
            return Err(ExportError::Cancelled);
        }
        sofa::sofa_from_bem_solver(
            &solver,
            &directions,
            request.sample_rate_hz,
            request.ir_len,
            &request.atmosphere,
            request.use_cuda,
        )
        .map_err(|error| ExportError::Refused {
            step: "BEM HRIR synthesis",
            message: error.to_string(),
        })
    }
}

fn is_cancelled(cancel: &AtomicBool) -> bool {
    !ignore_cancel_sabotage() && cancel.load(Ordering::Relaxed)
}

/// Load an `.obj` or `.ply` head mesh into the solver's triangle mesh.
///
/// `.obj` goes through [`TriangleMesh::from_obj_file`], which detects
/// millimetre-scale input and recentres. The PLY reader preserves stored
/// coordinates verbatim, so this applies the same millimetre detection and
/// recentring by hand; no other transformation is added.
fn load_head_mesh(path: &Path) -> ExportResult<TriangleMesh> {
    let extension = path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "obj" => TriangleMesh::from_obj_file(path).map_err(|error| ExportError::Refused {
            step: "head mesh",
            message: error.to_string(),
        }),
        "ply" => {
            let mut mesh = mesh_io::read_ply_file(path)
                .map_err(|error| ExportError::Refused {
                    step: "head mesh",
                    message: error.to_string(),
                })?
                .to_triangle_mesh()
                .map_err(|error| ExportError::Refused {
                    step: "head mesh",
                    message: error.to_string(),
                })?;
            mesh.auto_scale_meters();
            Ok(mesh)
        }
        other => Err(ExportError::Refused {
            step: "head mesh",
            message: format!(
                "`{}` has extension {other:?}; the head mesh must be .obj or .ply",
                path.display()
            ),
        }),
    }
}

/// Run a BEM export through `synthesizer`, write the SOFA atomically, and
/// report what landed on disk.
///
/// Cancellation is checked before the synthesizer runs, immediately after it
/// returns, and by the synthesizer itself at its stage boundaries. A cancelled
/// run never writes.
pub fn run_bem_export(
    synthesizer: &dyn BemSynthesizer,
    request: &BemExportRequest,
    cancel: &AtomicBool,
    on_stage: &mut dyn FnMut(BemStage),
) -> ExportResult<BemExportReport> {
    request.validate()?;
    if is_cancelled(cancel) {
        return Err(ExportError::Cancelled);
    }
    on_stage(BemStage::LoadingMesh);
    let sofa = synthesizer.build_sofa(request, cancel, on_stage)?;
    if is_cancelled(cancel) {
        return Err(ExportError::Cancelled);
    }
    on_stage(BemStage::Writing);
    let bytes = if skip_write_sabotage() {
        0
    } else {
        write_file_atomic(&request.out, |tmp| {
            sofa::write_sofa_file(tmp, &sofa).map_err(|error| error.to_string())
        })?
    };
    Ok(BemExportReport {
        path: request.out.clone(),
        directions: sofa.m,
        receivers: sofa.r,
        ir_length: sofa.n,
        sample_rate_hz: request.sample_rate_hz,
        bytes,
    })
}

enum BemMessage {
    Stage(BemStage),
    Done(ExportResult<BemExportReport>),
}

/// A BEM export running on a worker thread. Poll it from the UI frame.
pub struct BemJob {
    receiver: mpsc::Receiver<BemMessage>,
    cancel: Arc<AtomicBool>,
    stage: BemStage,
    done: Option<ExportResult<BemExportReport>>,
}

impl BemJob {
    /// Drain every message the worker has sent so far.
    ///
    /// A disconnected channel with no `Done` message means the worker died
    /// without reporting (a panic or an abort). That is surfaced as a typed
    /// refusal rather than swallowed: otherwise the panel would stay on
    /// "running" forever, with Cancel writing to a flag nobody checks.
    pub fn poll(&mut self) {
        loop {
            match self.receiver.try_recv() {
                Ok(BemMessage::Stage(stage)) => {
                    if stage.rank() >= self.stage.rank() {
                        self.stage = stage;
                    }
                }
                Ok(BemMessage::Done(result)) => self.done = Some(result),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    if self.done.is_none() && !ignore_disconnect_sabotage() {
                        self.done = Some(Err(ExportError::Refused {
                            step: "BEM worker",
                            message: "the worker stopped without reporting a result (it \
                                      panicked or was killed); the export did not finish"
                                .to_string(),
                        }));
                    }
                    break;
                }
            }
        }
    }

    /// Current stage (monotonic; late messages cannot move it backwards).
    #[must_use]
    pub fn stage(&self) -> BemStage {
        self.stage
    }

    /// True once the worker's result message has arrived.
    #[must_use]
    pub fn finished(&self) -> bool {
        self.done.is_some()
    }

    /// Take the finished result, if any.
    pub fn take_result(&mut self) -> Option<ExportResult<BemExportReport>> {
        self.done.take()
    }

    /// Ask the worker to stop at its next stage boundary.
    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Start a BEM export on a worker thread with an injected synthesizer.
pub fn start_bem_job_with(
    synthesizer: Arc<dyn BemSynthesizer>,
    request: BemExportRequest,
) -> BemJob {
    let cancel = Arc::new(AtomicBool::new(false));
    let (sender, receiver) = mpsc::channel();
    let thread_cancel = Arc::clone(&cancel);
    std::thread::spawn(move || {
        let mut on_stage = |stage: BemStage| {
            let _ = sender.send(BemMessage::Stage(stage));
        };
        let result = run_bem_export(
            synthesizer.as_ref(),
            &request,
            &thread_cancel,
            &mut on_stage,
        );
        let _ = sender.send(BemMessage::Done(result));
    });
    BemJob {
        receiver,
        cancel,
        stage: BemStage::LoadingMesh,
        done: None,
    }
}

/// Start a BEM export on a worker thread with the real synthesizer.
pub fn start_bem_job(request: BemExportRequest) -> BemJob {
    start_bem_job_with(Arc::new(RealBemSynthesizer), request)
}

// ---------------------------------------------------------------------------
// The panel
// ---------------------------------------------------------------------------

/// Persistent "Export" window state.
pub struct ExportUi {
    /// Window visibility; the panel can be closed and reopened.
    pub open: bool,
    // HeSuVi WAV
    pub sofa_path: String,
    pub wav_out: String,
    pub hesuvi_result: Option<ExportResult<HesuviReport>>,
    // Equalizer APO
    pub device_rate_hz: u32,
    pub apo_wav_name: String,
    pub apo_out: String,
    pub apo_preview: Option<ExportResult<String>>,
    pub apo_result: Option<ExportResult<ApoReport>>,
    // BEM SOFA
    pub mesh_path: String,
    pub bem_out: String,
    pub bem_directions: usize,
    pub bem_distance_m: f64,
    pub temp_c: f64,
    pub rh_pct: f64,
    pub co2_ppm: f64,
    pub pressure_kpa: f64,
    #[cfg(feature = "cuda")]
    pub use_cuda: bool,
    bem_job: Option<BemJob>,
    pub bem_result: Option<ExportResult<BemExportReport>>,
}

impl Default for ExportUi {
    fn default() -> Self {
        // The window is opened from the top bar (or a mode pick that needs it);
        // popping it open at start-up covered the Engine page. SABOTAGE
        // (env-gated, test-only): restore the old start-up-visible default so
        // the "starts closed" regression test goes red.
        let open = export_sabotage("ABRAS_SABOTAGE_GUI_EXPORT_OPEN");
        Self {
            open,
            sofa_path: String::new(),
            wav_out: String::new(),
            hesuvi_result: None,
            device_rate_hz: HESUVI_SAMPLE_RATE_HZ,
            apo_wav_name: DEFAULT_APO_WAV_NAME.to_string(),
            apo_out: DEFAULT_APO_CONFIG_NAME.to_string(),
            apo_preview: None,
            apo_result: None,
            mesh_path: String::new(),
            bem_out: DEFAULT_BEM_SOFA_NAME.to_string(),
            bem_directions: sofa::BEM_SOFA_DIRECTION_COUNT,
            bem_distance_m: DEFAULT_BEM_DISTANCE_M,
            temp_c: AtmosphereCfg::default().temp_c,
            rh_pct: AtmosphereCfg::default().rh_pct,
            co2_ppm: AtmosphereCfg::default().co2_ppm,
            pressure_kpa: AtmosphereCfg::default().pressure_kpa,
            #[cfg(feature = "cuda")]
            use_cuda: false,
            bem_job: None,
            bem_result: None,
        }
    }
}

impl ExportUi {
    /// Build the BEM request from the current fields (unvalidated).
    #[must_use]
    pub fn bem_request(&self) -> BemExportRequest {
        let use_cuda = {
            #[cfg(feature = "cuda")]
            {
                self.use_cuda
            }
            #[cfg(not(feature = "cuda"))]
            {
                false
            }
        };
        BemExportRequest {
            mesh: PathBuf::from(self.mesh_path.trim()),
            out: PathBuf::from(self.bem_out.trim()),
            directions: self.bem_directions,
            distance_m: self.bem_distance_m,
            sample_rate_hz: sofa::BEM_SOFA_SAMPLE_RATE_HZ,
            ir_len: sofa::BEM_SOFA_IR_LEN,
            atmosphere: AtmosphereCfg {
                temp_c: self.temp_c,
                rh_pct: self.rh_pct,
                co2_ppm: self.co2_ppm,
                pressure_kpa: self.pressure_kpa,
            },
            use_cuda,
        }
    }

    fn poll_job(&mut self) {
        let Some(job) = self.bem_job.as_mut() else {
            return;
        };
        job.poll();
        if job.finished()
            && let Some(mut job) = self.bem_job.take()
        {
            self.bem_result = job.take_result();
        }
    }

    fn start_bem(&mut self) {
        let request = self.bem_request();
        match request.validate() {
            Ok(()) => {
                self.bem_result = None;
                self.bem_job = Some(start_bem_job(request));
            }
            Err(error) => self.bem_result = Some(Err(error)),
        }
    }

    /// Write the APO config for the HeSuVi WAV this session exported.
    ///
    /// Refused before writing: a config destination that resolves to the
    /// source SOFA or the exported WAV (the write is a rename and would
    /// destroy it), and a `Convolution:` name that does not name the WAV the
    /// HeSuVi section just produced. With no HeSuVi export in this session the
    /// name is the operator's own (they may configure a WAV exported
    /// elsewhere), so only the destination guard applies.
    fn write_apo(&self) -> ExportResult<ApoReport> {
        let config_out = Path::new(self.apo_out.trim());
        for source in [
            Path::new(self.sofa_path.trim()),
            Path::new(self.wav_out.trim()),
        ] {
            if !source.as_os_str().is_empty() && destination_is_source(source, config_out) {
                return Err(refuse_same_file("APO config output", source, config_out));
            }
        }
        // SABOTAGE (env-gated, test-only): drop the Convolution-name binding, so
        // the mismatch test can be shown red.
        if !apo_name_binding_sabotage()
            && let Some(Ok(report)) = &self.hesuvi_result
            && let Some(message) = apo_wav_mismatch(self.apo_wav_name.trim(), &report.wav)
        {
            return Err(ExportError::Refused {
                step: "APO config",
                message,
            });
        }
        export_apo(self.apo_wav_name.trim(), self.device_rate_hz, config_out)
    }

    /// Draw the window (and, when closed, its reopen button).
    pub fn show(&mut self, ctx: &egui::Context) {
        self.poll_job();
        if !self.open {
            egui::Area::new(egui::Id::new("export-ui-launcher"))
                .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-14.0, -14.0))
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        if ui.button("Export…").clicked() {
                            self.open = true;
                        }
                    });
                });
            return;
        }
        let mut open = self.open;
        egui::Window::new("Export")
            .open(&mut open)
            .default_pos([940.0, 140.0])
            .default_size([600.0, 660.0])
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.sections(ui);
                    });
            });
        self.open = open;
    }

    fn sections(&mut self, ui: &mut egui::Ui) {
        ui.label(
            "The three CLI exporters, driven from the same abras-core entry points. Nothing here \
             changes the render settings.",
        );
        ui.separator();
        self.hesuvi_section(ui);
        ui.separator();
        self.apo_section(ui);
        ui.separator();
        self.bem_section(ui);
    }

    fn hesuvi_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("HeSuVi WAV");
        ui.label(
            "14 interleaved 32-bit-float channels from a measured AES69 SimpleFreeFieldHRIR \
             SOFA: seven directional stereo pairs in the HeSuVi slot order, normalised to \
             -2 dBFS.",
        );
        ui.horizontal(|ui| {
            ui.label("source SOFA");
            ui.add(
                egui::TextEdit::singleline(&mut self.sofa_path)
                    .desired_width(300.0)
                    .hint_text("/path/to/measured.sofa"),
            );
            #[cfg(feature = "native-dialogs")]
            if ui.button("Browse…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("SOFA", &["sofa"])
                    .set_title("Pick the source SOFA")
                    .pick_file()
            {
                self.sofa_path = path.display().to_string();
            }
        });
        ui.horizontal(|ui| {
            ui.label("WAV out");
            ui.add(
                egui::TextEdit::singleline(&mut self.wav_out)
                    .desired_width(300.0)
                    .hint_text("/path/to/hesuvi.wav"),
            );
            #[cfg(feature = "native-dialogs")]
            if ui.button("Save as…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("WAV", &["wav"])
                    .set_file_name("hesuvi.wav")
                    .set_title("Write the HeSuVi WAV")
                    .save_file()
            {
                self.wav_out = path.display().to_string();
            }
        });
        ui.weak(format!(
            "rate {HESUVI_SAMPLE_RATE_HZ} Hz (fixed by the HeSuVi convention) · \
             {HESUVI_RESPONSE_SAMPLES} samples ({:.0} ms) per direction · \
             {HESUVI_CHANNELS} channels",
            1000.0 * HESUVI_RESPONSE_SAMPLES as f64 / f64::from(HESUVI_SAMPLE_RATE_HZ)
        ));
        if ui.button("Export HeSuVi WAV").clicked() {
            self.hesuvi_result = Some(export_hesuvi(
                Path::new(self.sofa_path.trim()),
                Path::new(self.wav_out.trim()),
            ));
        }
        if let Some(result) = &self.hesuvi_result {
            match result {
                Ok(report) => {
                    ui.label(format!(
                        "wrote {} — {} channels × {} samples at {} Hz, peak {:.2} dBFS, \
                         {} bytes",
                        report.wav.display(),
                        report.channels,
                        report.samples_per_channel,
                        report.sample_rate_hz,
                        report.peak_dbfs,
                        report.bytes
                    ));
                }
                Err(error) => {
                    ui.colored_label(ui.visuals().error_fg_color, error.to_string());
                }
            }
        }
    }

    fn apo_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Equalizer APO config.txt");
        ui.label(
            "HeSuVi-mode APO chain for the WAV above. Equalizer APO refuses to create the \
             convolver when the device rate differs from the 48 kHz IR, so a mismatched rate is \
             refused here instead of failing silently on the Windows side.",
        );
        ui.horizontal(|ui| {
            ui.label("device rate");
            egui::ComboBox::from_id_salt("export-apo-rate")
                .selected_text(format!("{} Hz", self.device_rate_hz))
                .show_ui(ui, |ui| {
                    for rate in [44_100_u32, HESUVI_SAMPLE_RATE_HZ, 88_200, 96_000, 192_000] {
                        ui.selectable_value(&mut self.device_rate_hz, rate, format!("{rate} Hz"));
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label("Convolution WAV");
            ui.add(
                egui::TextEdit::singleline(&mut self.apo_wav_name)
                    .desired_width(300.0)
                    .hint_text("hesuvi.wav"),
            )
            .on_hover_text(
                "Written verbatim into the APO `Convolution:` line; APO reads it on Windows.",
            );
        });
        ui.horizontal(|ui| {
            ui.label("config.txt out");
            ui.add(
                egui::TextEdit::singleline(&mut self.apo_out)
                    .desired_width(300.0)
                    .hint_text("config.txt"),
            );
            #[cfg(feature = "native-dialogs")]
            if ui.button("Save as…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Text", &["txt"])
                    .set_file_name(DEFAULT_APO_CONFIG_NAME)
                    .set_title("Write the APO config")
                    .save_file()
            {
                self.apo_out = path.display().to_string();
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Preview").clicked() {
                self.apo_preview = Some(
                    ApoConfig::hesuvi(self.apo_wav_name.trim(), self.device_rate_hz)
                        .and_then(|config| config.render())
                        .map_err(|error| ExportError::Refused {
                            step: "APO config",
                            message: error.to_string(),
                        }),
                );
            }
            if ui.button("Write config.txt").clicked() {
                self.apo_result = Some(self.write_apo());
            }
        });
        match &self.apo_preview {
            Some(Ok(text)) => {
                egui::ScrollArea::vertical()
                    .id_salt("export-apo-preview")
                    .max_height(150.0)
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(
                            egui::RichText::new(text).monospace().size(10.0),
                        ));
                    });
            }
            Some(Err(error)) => {
                ui.colored_label(ui.visuals().error_fg_color, error.to_string());
            }
            None => {}
        }
        if let Some(result) = &self.apo_result {
            match result {
                Ok(report) => {
                    ui.label(format!(
                        "wrote {} — {} bytes, device rate {} Hz, Convolution: {}",
                        report.config.display(),
                        report.bytes,
                        report.device_rate_hz,
                        report.wav_file
                    ));
                }
                Err(error) => {
                    ui.colored_label(ui.visuals().error_fg_color, error.to_string());
                }
            }
        }
    }

    fn bem_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("BEM SOFA");
        ui.label(
            "FMM-BEM solve on a watertight head mesh, written as an AES69 SimpleFreeFieldHRIR \
             set. The solve runs on a worker thread; Cancel takes effect at the next stage \
             boundary and always prevents the write.",
        );
        ui.horizontal(|ui| {
            ui.label("head mesh");
            ui.add(
                egui::TextEdit::singleline(&mut self.mesh_path)
                    .desired_width(300.0)
                    .hint_text("/path/to/head.obj or head.ply"),
            );
            #[cfg(feature = "native-dialogs")]
            if ui.button("Browse…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Head mesh", &["obj", "ply"])
                    .set_title("Pick a watertight head mesh")
                    .pick_file()
            {
                self.mesh_path = path.display().to_string();
            }
        });
        ui.horizontal(|ui| {
            ui.label("SOFA out");
            ui.add(
                egui::TextEdit::singleline(&mut self.bem_out)
                    .desired_width(300.0)
                    .hint_text(DEFAULT_BEM_SOFA_NAME),
            );
        });
        ui.horizontal(|ui| {
            ui.label("directions");
            ui.add(
                egui::DragValue::new(&mut self.bem_directions)
                    .range(sofa::BEM_SOFA_MIN_DIRECTIONS..=sofa::BEM_SOFA_MAX_DIRECTIONS)
                    .speed(8.0),
            )
            .on_hover_text(format!(
                "Spherical Fibonacci grid size ({}..={}); the reciprocal solve cost does not \
                 depend on it.",
                sofa::BEM_SOFA_MIN_DIRECTIONS,
                sofa::BEM_SOFA_MAX_DIRECTIONS
            ));
            ui.label("distance");
            ui.add(
                egui::DragValue::new(&mut self.bem_distance_m)
                    .range(0.1..=10.0)
                    .speed(0.05)
                    .suffix(" m"),
            );
            ui.weak(format!(
                "{} Hz · {} samples/IR (fixed)",
                sofa::BEM_SOFA_SAMPLE_RATE_HZ,
                sofa::BEM_SOFA_IR_LEN
            ));
        });
        ui.collapsing("Atmosphere", |ui| {
            ui.horizontal(|ui| {
                ui.label("temp");
                ui.add(
                    egui::DragValue::new(&mut self.temp_c)
                        .range(-20.0..=50.0)
                        .speed(0.1)
                        .suffix(" °C"),
                );
                ui.label("RH");
                ui.add(
                    egui::DragValue::new(&mut self.rh_pct)
                        .range(0.0..=100.0)
                        .speed(0.5)
                        .suffix(" %"),
                );
            });
            ui.horizontal(|ui| {
                ui.label("CO₂");
                ui.add(
                    egui::DragValue::new(&mut self.co2_ppm)
                        .range(0.0..=10_000.0)
                        .speed(1.0)
                        .suffix(" ppm"),
                );
                ui.label("pressure");
                ui.add(
                    egui::DragValue::new(&mut self.pressure_kpa)
                        .range(50.0..=120.0)
                        .speed(0.01)
                        .suffix(" kPa"),
                );
            });
        });
        #[cfg(feature = "cuda")]
        ui.checkbox(&mut self.use_cuda, "use CUDA for the solver and synthesis");
        if let Some(job) = &self.bem_job {
            ui.add(egui::ProgressBar::new(job.stage().progress()).text(job.stage().label()));
            if ui.button("Cancel").clicked() {
                job.request_cancel();
            }
        } else if ui.button("Start BEM export").clicked() {
            self.start_bem();
        }
        if let Some(result) = &self.bem_result {
            match result {
                Ok(report) => {
                    ui.label(format!(
                        "wrote {} — {} directions × {} receivers × {} samples at {} Hz, \
                         {} bytes",
                        report.path.display(),
                        report.directions,
                        report.receivers,
                        report.ir_length,
                        report.sample_rate_hz,
                        report.bytes
                    ));
                }
                Err(error) => {
                    ui.colored_label(ui.visuals().error_fg_color, error.to_string());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::sofa::{PositionMetadata, SofaMetadata, read_sofa_file};
    use abras_core::wav;
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    /// One scratch directory per test, unique per process and thread, removed on
    /// drop. The exports need real files because they read back what they wrote.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "abras-gui-export-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create the scratch directory");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, bytes).expect("write the scratch file");
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A watertight tetrahedron; the fake synthesizer never reads it, but the
    /// request validator requires a real file.
    const HEAD_OBJ: &[u8] = b"v 0.0 0.0 0.0\nv 0.1 0.0 0.0\nv 0.0 0.1 0.0\nv 0.0 0.0 0.1\n\
f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n";

    /// The same tetrahedron as [`HEAD_OBJ`] in ASCII PLY.
    const HEAD_PLY: &[u8] = b"ply\nformat ascii 1.0\n\
element vertex 4\n\
property float x\nproperty float y\nproperty float z\n\
element face 4\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0\n0.1 0 0\n0 0.1 0\n0 0 0.1\n\
3 0 1 2\n3 0 1 3\n3 0 2 3\n3 1 2 3\n";

    /// A measured-style SOFA: `m` Fibonacci directions on the unit sphere, two
    /// receivers, and a single non-silent impulse per ear per direction. Enough
    /// structure for `MeasuredHead::load`'s validation; no claim of realism.
    fn synthetic_sofa(m: usize, n: usize, sample_rate_hz: f64) -> SimpleFreeFieldHrir {
        let mut ir = vec![0.0_f64; m * 2 * n];
        for direction in 0..m {
            ir[(direction * 2) * n + n / 8] = 1.0;
            ir[(direction * 2 + 1) * n + n / 8] = 0.8;
        }
        let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let mut source_position = Vec::with_capacity(m);
        for direction in 0..m {
            let z = 1.0 - (2.0 * direction as f64 + 1.0) / m as f64;
            let r_xy = (1.0 - z * z).max(0.0).sqrt();
            let phi = golden_angle * direction as f64;
            source_position.push([
                (r_xy * phi.sin()).atan2(r_xy * phi.cos()).to_degrees(),
                z.clamp(-1.0, 1.0).asin().to_degrees(),
                1.0,
            ]);
        }
        SimpleFreeFieldHrir {
            metadata: SofaMetadata {
                title: "abras export-ui synthetic test set".to_string(),
                listener_short_name: "synthetic-test".to_string(),
                ..SofaMetadata::default()
            },
            m,
            r: 2,
            n,
            sampling_rate_hz: sample_rate_hz,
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
        }
    }

    fn write_synthetic_sofa(dir: &TempDir, m: usize, n: usize, name: &str) -> PathBuf {
        let path = dir.path().join(name);
        let record = synthetic_sofa(m, n, f64::from(HESUVI_SAMPLE_RATE_HZ));
        sofa::write_sofa_file(&path, &record).expect("write the synthetic SOFA");
        path
    }

    /// A structurally valid SOFA with a deliberately wrong receiver count; the
    /// HeSuVi path must refuse it (`MeasuredHead::load` requires R = 2).
    fn write_receiver_count_sofa(dir: &TempDir, receivers: usize) -> PathBuf {
        let m = 32;
        let n = 256;
        let mut record = synthetic_sofa(m, n, f64::from(HESUVI_SAMPLE_RATE_HZ));
        record.r = receivers;
        record.ir = vec![0.0; m * receivers * n];
        for direction in 0..m {
            for receiver in 0..receivers {
                record.ir[(direction * receivers + receiver) * n + n / 8] = 1.0;
            }
        }
        record.delay_samples = vec![0.0; m * receivers];
        record.receiver_position = (0..receivers)
            .map(|receiver| [0.0, 0.09 * receiver as f64, 0.0])
            .collect();
        let path = dir.path().join(format!("receivers-{receivers}.sofa"));
        sofa::write_sofa_file(&path, &record).expect("write the receiver-count SOFA");
        path
    }

    fn temporary_files(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir).expect("read the scratch directory") {
            let path = entry.expect("directory entry").path();
            if let Some(name) = path.file_name().and_then(|name| name.to_str())
                && name.starts_with('.')
                && name.contains(".tmp-")
            {
                out.push(path);
            }
        }
        out
    }

    enum FakeBehavior {
        Succeed(SimpleFreeFieldHrir),
        CancelThenSucceed(SimpleFreeFieldHrir),
        Fail(String),
    }

    /// A `BemSynthesizer` that records calls and returns a prepared SOFA.
    struct FakeSynth {
        calls: AtomicUsize,
        behavior: FakeBehavior,
    }

    impl FakeSynth {
        fn new(behavior: FakeBehavior) -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicUsize::new(0),
                behavior,
            })
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::Relaxed)
        }
    }

    impl BemSynthesizer for FakeSynth {
        fn build_sofa(
            &self,
            _request: &BemExportRequest,
            cancel: &AtomicBool,
            _on_stage: &mut dyn FnMut(BemStage),
        ) -> ExportResult<SimpleFreeFieldHrir> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            match &self.behavior {
                FakeBehavior::Succeed(record) => Ok(record.clone()),
                FakeBehavior::CancelThenSucceed(record) => {
                    cancel.store(true, Ordering::Relaxed);
                    Ok(record.clone())
                }
                FakeBehavior::Fail(message) => Err(ExportError::Refused {
                    step: "fake BEM",
                    message: message.clone(),
                }),
            }
        }
    }

    fn bem_request(_dir: &TempDir, mesh: PathBuf, out: PathBuf) -> BemExportRequest {
        BemExportRequest {
            mesh,
            out,
            directions: sofa::BEM_SOFA_MIN_DIRECTIONS,
            distance_m: DEFAULT_BEM_DISTANCE_M,
            sample_rate_hz: sofa::BEM_SOFA_SAMPLE_RATE_HZ,
            ir_len: 256,
            atmosphere: AtmosphereCfg::default(),
            use_cuda: false,
        }
    }

    #[test]
    fn hesuvi_export_writes_a_parseable_14_channel_wav() {
        let dir = TempDir::new("hesuvi");
        let source = write_synthetic_sofa(&dir, 256, 256, "measured.sofa");
        let wav_path = dir.path().join("hesuvi.wav");
        let report = export_hesuvi(&source, &wav_path).expect("HeSuVi export must succeed");
        assert_eq!(report.channels, HESUVI_CHANNELS);
        assert_eq!(report.sample_rate_hz, HESUVI_SAMPLE_RATE_HZ);
        assert_eq!(report.samples_per_channel, HESUVI_RESPONSE_SAMPLES);
        assert!(
            (report.peak_dbfs - abras_core::hesuvi::HESUVI_PEAK_DBFS).abs() < 0.1,
            "peak after normalisation is {} dBFS, expected -2",
            report.peak_dbfs
        );
        assert!(report.bytes > 0, "the report must count written bytes");

        let (info, data_offset) = wav::read_info(&wav_path).expect("the WAV must parse");
        assert_eq!(info.rate, HESUVI_SAMPLE_RATE_HZ);
        assert_eq!(info.channels, HESUVI_CHANNELS as u16);
        assert!(info.float, "HeSuVi needs 32-bit float, not PCM");
        assert_eq!(info.frames(), HESUVI_RESPONSE_SAMPLES as u64);
        assert!(report.bytes > data_offset);
        assert!(temporary_files(dir.path()).is_empty());
    }

    #[test]
    fn apo_export_writes_the_previewed_config() {
        let dir = TempDir::new("apo");
        let config_path = dir.path().join(DEFAULT_APO_CONFIG_NAME);
        let report = export_apo(DEFAULT_APO_WAV_NAME, HESUVI_SAMPLE_RATE_HZ, &config_path)
            .expect("APO export must succeed");
        let written = std::fs::read_to_string(&config_path).expect("read the written config");
        assert_eq!(
            written, report.text,
            "the preview must be exactly what was written"
        );
        assert!(written.contains("Convolution: hesuvi.wav"));
        assert!(written.contains("Preamp: -6 dB"));
        assert_eq!(report.device_rate_hz, HESUVI_SAMPLE_RATE_HZ);
        assert!(report.bytes > 0);
        let expected = ApoConfig::hesuvi(DEFAULT_APO_WAV_NAME, HESUVI_SAMPLE_RATE_HZ)
            .expect("core APO config")
            .render()
            .expect("core render");
        assert_eq!(report.text, expected);
        assert!(temporary_files(dir.path()).is_empty());
    }

    #[test]
    fn wrong_or_missing_inputs_are_refused_with_typed_text() {
        let dir = TempDir::new("refuse");
        let empty = Path::new("");
        let config_path = dir.path().join(DEFAULT_APO_CONFIG_NAME);

        assert_eq!(
            export_hesuvi(empty, &dir.path().join("x.wav")).unwrap_err(),
            ExportError::MissingInput("source SOFA")
        );

        let source = write_synthetic_sofa(&dir, 64, 256, "measured.sofa");
        assert_eq!(
            export_hesuvi(&source, empty).unwrap_err(),
            ExportError::MissingInput("HeSuVi WAV output")
        );
        // The source SOFA is exercised through the HeSuVi export, which is
        // where it is read; `export_apo` takes no SOFA and reads no file.
        assert_eq!(
            export_apo("  ", HESUVI_SAMPLE_RATE_HZ, &config_path).unwrap_err(),
            ExportError::MissingInput("HeSuVi WAV file name for the Convolution line")
        );
        assert_eq!(
            export_apo(DEFAULT_APO_WAV_NAME, HESUVI_SAMPLE_RATE_HZ, empty).unwrap_err(),
            ExportError::MissingInput("APO config output")
        );
        let error = export_apo(DEFAULT_APO_WAV_NAME, 44_100, &config_path).unwrap_err();
        let text = error.to_string();
        assert!(
            text.contains("44100") && text.contains("48000"),
            "the rate refusal must name both rates: {text}"
        );
        assert!(
            !config_path.exists(),
            "a refused export must not leave a config behind"
        );
        assert!(temporary_files(dir.path()).is_empty());
    }

    /// Every export whose write is a rename must refuse a destination that
    /// resolves to its own source, with the source bytes untouched. The
    /// `ABRAS_SABOTAGE_EXPORT_ALLOW_SAME_FILE` switch drops the guard.
    #[test]
    fn exports_refuse_a_destination_that_is_their_own_source() {
        let dir = TempDir::new("same-file");
        let source = write_synthetic_sofa(&dir, 64, 256, "measured.sofa");
        let before = std::fs::read(&source).unwrap();

        match export_hesuvi(&source, &source) {
            Err(ExportError::Refused { step, message }) => {
                assert_eq!(step, "HeSuVi WAV output");
                assert!(message.contains("same file"), "{message}");
            }
            other => panic!("expected a same-file refusal, got {other:?}"),
        }
        assert_eq!(
            std::fs::read(&source).unwrap(),
            before,
            "the source SOFA was modified"
        );

        let mesh = dir.file("head.obj", HEAD_OBJ);
        let mesh_before = std::fs::read(&mesh).unwrap();
        let request = bem_request(&dir, mesh.clone(), mesh.clone());
        match request.validate() {
            Err(ExportError::Refused { step, message }) => {
                assert_eq!(step, "BEM SOFA output");
                assert!(message.contains("same file"), "{message}");
            }
            other => panic!("expected a same-file refusal, got {other:?}"),
        }
        let synth = FakeSynth::new(FakeBehavior::Fail("must not run".to_string()));
        let error = run_bem_export(
            synth.as_ref(),
            &request,
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .unwrap_err();
        assert!(matches!(
            error,
            ExportError::Refused {
                step: "BEM SOFA output",
                ..
            }
        ));
        assert_eq!(
            synth.calls(),
            0,
            "a refused destination must not start the solve"
        );
        assert_eq!(std::fs::read(&mesh).unwrap(), mesh_before);

        // The APO config cannot be written over the WAV its Convolution line
        // names (the name is also a local file in that case).
        let wav = dir.path().join("hesuvi.wav");
        export_hesuvi(&source, &wav).expect("the HeSuVi export");
        let wav_before = std::fs::read(&wav).unwrap();
        let wav_name = wav.display().to_string();
        match export_apo(&wav_name, HESUVI_SAMPLE_RATE_HZ, &wav) {
            Err(ExportError::Refused { step, message }) => {
                assert_eq!(step, "APO config output");
                assert!(message.contains("same file"), "{message}");
            }
            other => panic!("expected a same-file refusal, got {other:?}"),
        }
        assert_eq!(std::fs::read(&wav).unwrap(), wav_before);
    }

    #[test]
    fn hesuvi_refuses_invalid_sofa_inputs_with_typed_text() {
        let dir = TempDir::new("bad-sofa");
        let wav = dir.path().join("out.wav");

        let garbage = dir.file("garbage.sofa", b"this is not a SOFA file at all");
        let error = export_hesuvi(&garbage, &wav).unwrap_err();
        assert!(
            matches!(
                error,
                ExportError::Refused {
                    step: "HeSuVi assembly",
                    ..
                }
            ),
            "{error:?}"
        );
        assert!(!wav.exists(), "a refused export must not write");

        // A binaural set has exactly two receivers.
        let three = write_receiver_count_sofa(&dir, 3);
        let error = export_hesuvi(&three, &wav).unwrap_err();
        assert!(
            error.to_string().contains("two receivers"),
            "the receiver refusal must say why: {error}"
        );

        // A nonzero Data.Delay must be baked into Data.IR first.
        let mut record = synthetic_sofa(64, 256, f64::from(HESUVI_SAMPLE_RATE_HZ));
        record.delay_samples[0] = 1.0;
        let delayed = dir.path().join("delayed.sofa");
        sofa::write_sofa_file(&delayed, &record).expect("write the delayed SOFA");
        let error = export_hesuvi(&delayed, &wav).unwrap_err();
        assert!(
            error.to_string().contains("nonzero"),
            "the delay refusal must say why: {error}"
        );
        assert!(!wav.exists());
        assert!(temporary_files(dir.path()).is_empty());
    }

    #[test]
    fn a_successful_export_replaces_an_existing_artifact_and_a_failed_one_keeps_it() {
        let dir = TempDir::new("overwrite");
        let source = write_synthetic_sofa(&dir, 64, 256, "measured.sofa");
        let wav = dir.file("hesuvi.wav", b"stale artifact");
        let report = export_hesuvi(&source, &wav).expect("export over an existing file");
        assert!(report.bytes > 0);
        let (info, _) = wav::read_info(&wav).expect("the replaced WAV must parse");
        assert_eq!(info.channels, HESUVI_CHANNELS as u16);

        let before = std::fs::read(&wav).unwrap();
        let error = export_hesuvi(&dir.path().join("absent.sofa"), &wav).unwrap_err();
        assert!(matches!(error, ExportError::NotFound { .. }));
        assert_eq!(
            std::fs::read(&wav).unwrap(),
            before,
            "a failed export modified the existing artifact"
        );
        assert!(temporary_files(dir.path()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn an_unwritable_destination_directory_is_refused_typed() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new("unwritable");
        let source = write_synthetic_sofa(&dir, 64, 256, "measured.sofa");
        let out_dir = dir.path().join("locked");
        std::fs::create_dir_all(&out_dir).unwrap();
        let wav = out_dir.join("hesuvi.wav");
        std::fs::set_permissions(&out_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let result = export_hesuvi(&source, &wav);
        // Restore before asserting, so a red run still cleans its scratch dir.
        std::fs::set_permissions(&out_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        match result {
            Err(ExportError::Refused {
                step: "write",
                message,
            }) => assert!(message.contains("temporary"), "{message}"),
            other => panic!("expected a write refusal, got {other:?}"),
        }
        assert!(!wav.exists());
    }

    #[test]
    fn the_head_mesh_loader_accepts_obj_and_ply_and_refuses_other_extensions() {
        let dir = TempDir::new("mesh-load");
        let obj = dir.file("head.obj", HEAD_OBJ);
        let from_obj = load_head_mesh(&obj).expect("the OBJ tetrahedron must load");
        assert_eq!(from_obj.vertices.len(), 4);
        assert_eq!(from_obj.faces.len(), 4);

        let ply = dir.file("head.ply", HEAD_PLY);
        let from_ply = load_head_mesh(&ply).expect("the PLY tetrahedron must load");
        assert_eq!(from_ply.vertices.len(), 4);
        assert_eq!(from_ply.faces.len(), 4);

        let stl = dir.file("head.stl", HEAD_OBJ);
        let error = load_head_mesh(&stl).unwrap_err();
        assert!(
            error.to_string().contains(".obj or .ply"),
            "the extension refusal must name the accepted pair: {error}"
        );
    }

    /// The real synthesizer must announce `LoadingMesh` before it touches the
    /// mesh. A garbage mesh fails in the loader, so this exercises the stage
    /// order without running a solve; with the old order the first (and only)
    /// stage was `BuildingSolver`.
    #[test]
    fn the_real_synthesizer_loads_before_it_builds_the_solver() {
        let dir = TempDir::new("real-synth");
        let mesh = dir.file("garbage.obj", b"not an obj at all");
        let request = bem_request(&dir, mesh, dir.path().join("out.sofa"));
        let mut stages = Vec::new();
        let error = RealBemSynthesizer
            .build_sofa(&request, &AtomicBool::new(false), &mut |stage| {
                stages.push(stage);
            })
            .unwrap_err();
        assert!(
            matches!(
                error,
                ExportError::Refused {
                    step: "head mesh",
                    ..
                }
            ),
            "{error:?}"
        );
        assert_eq!(
            stages,
            vec![BemStage::LoadingMesh],
            "the loader must be announced first and the solver must not be claimed"
        );
    }

    #[test]
    fn a_disconnected_worker_surfaces_as_a_typed_refusal() {
        let (sender, receiver) = mpsc::channel();
        drop(sender);
        let mut job = BemJob {
            receiver,
            cancel: Arc::new(AtomicBool::new(false)),
            stage: BemStage::LoadingMesh,
            done: None,
        };
        job.poll();
        assert!(
            job.finished(),
            "a dead worker must finish the job, not leave the panel running"
        );
        match job.take_result().expect("a dead worker must report") {
            Err(ExportError::Refused { step, message }) => {
                assert_eq!(step, "BEM worker");
                assert!(message.contains("without reporting"), "{message}");
            }
            other => panic!("expected a worker refusal, got {other:?}"),
        }
    }

    #[test]
    fn the_apo_convolution_name_must_match_the_exported_wav() {
        let exported = Path::new("/home/operator/hesuvi.wav");
        assert_eq!(apo_wav_mismatch("hesuvi.wav", exported), None);
        assert_eq!(apo_wav_mismatch("HESUVI.WAV", exported), None);
        assert_eq!(
            apo_wav_mismatch(r"C:\Program Files\EqualizerAPO\hesuvi.wav", exported),
            None
        );
        assert_eq!(apo_wav_mismatch("", exported), None);
        let mismatch = apo_wav_mismatch("other.wav", exported).expect("a mismatch must refuse");
        assert!(
            mismatch.contains("other.wav") && mismatch.contains("hesuvi.wav"),
            "{mismatch}"
        );
    }

    #[test]
    fn the_ui_refuses_to_write_the_apo_config_over_its_inputs() {
        let dir = TempDir::new("apo-ui");
        let source = write_synthetic_sofa(&dir, 64, 256, "measured.sofa");
        let wav = dir.path().join("hesuvi.wav");
        export_hesuvi(&source, &wav).expect("the HeSuVi export");

        let mut ui = ExportUi {
            sofa_path: source.display().to_string(),
            wav_out: wav.display().to_string(),
            hesuvi_result: Some(export_hesuvi(&source, &wav)),
            ..ExportUi::default()
        };
        let before = std::fs::read(&source).unwrap();

        // Config path is the source SOFA.
        ui.apo_out = source.display().to_string();
        ui.apo_wav_name = "hesuvi.wav".to_string();
        match ui.write_apo() {
            Err(ExportError::Refused { step, message }) => {
                assert_eq!(step, "APO config output");
                assert!(message.contains("same file"), "{message}");
            }
            other => panic!("expected a same-file refusal, got {other:?}"),
        }
        assert_eq!(std::fs::read(&source).unwrap(), before);

        // Config path is fine, but the Convolution name is a different file.
        ui.apo_out = dir
            .path()
            .join(DEFAULT_APO_CONFIG_NAME)
            .display()
            .to_string();
        ui.apo_wav_name = "other.wav".to_string();
        match ui.write_apo() {
            Err(ExportError::Refused { step, message }) => {
                assert_eq!(step, "APO config");
                assert!(message.contains("other.wav"), "{message}");
            }
            other => panic!("expected a mismatch refusal, got {other:?}"),
        }
        assert!(!Path::new(&ui.apo_out).exists());

        // With the exported name the config is written.
        ui.apo_wav_name = "hesuvi.wav".to_string();
        let report = ui.write_apo().expect("the matching config must write");
        assert!(report.bytes > 0);
        assert!(Path::new(&ui.apo_out).is_file());
    }

    #[test]
    fn bem_export_writes_a_parseable_sofa() {
        let dir = TempDir::new("bem");
        let mesh = dir.file("head.obj", HEAD_OBJ);
        let out = dir.path().join(DEFAULT_BEM_SOFA_NAME);
        let request = bem_request(&dir, mesh, out.clone());
        let record = synthetic_sofa(
            request.directions,
            request.ir_len,
            f64::from(request.sample_rate_hz),
        );
        let synth = FakeSynth::new(FakeBehavior::Succeed(record));
        let cancel = AtomicBool::new(false);
        let mut stages = Vec::new();
        let report = run_bem_export(synth.as_ref(), &request, &cancel, &mut |stage| {
            stages.push(stage);
        })
        .expect("BEM export must succeed");
        assert_eq!(report.directions, request.directions);
        assert_eq!(report.receivers, 2);
        assert_eq!(report.ir_length, request.ir_len);
        assert_eq!(report.sample_rate_hz, request.sample_rate_hz);
        assert!(report.bytes > 0);
        assert_eq!(stages, vec![BemStage::LoadingMesh, BemStage::Writing]);
        assert_eq!(synth.calls(), 1);

        let written = read_sofa_file(&out).expect("the SOFA must parse");
        assert_eq!(written.m, request.directions);
        assert_eq!(written.r, 2);
        assert_eq!(written.n, request.ir_len);
        assert_eq!(written.sampling_rate_hz, f64::from(request.sample_rate_hz));
        assert!(temporary_files(dir.path()).is_empty());
    }

    #[test]
    fn bem_cancel_before_start_never_calls_the_synthesizer() {
        let dir = TempDir::new("cancel-before");
        let mesh = dir.file("head.obj", HEAD_OBJ);
        let out = dir.path().join(DEFAULT_BEM_SOFA_NAME);
        let request = bem_request(&dir, mesh, out.clone());
        let record = synthetic_sofa(
            request.directions,
            request.ir_len,
            f64::from(request.sample_rate_hz),
        );
        let synth = FakeSynth::new(FakeBehavior::Succeed(record));
        let cancel = AtomicBool::new(true);
        let error = run_bem_export(synth.as_ref(), &request, &cancel, &mut |_| {}).unwrap_err();
        assert_eq!(error, ExportError::Cancelled);
        assert_eq!(
            synth.calls(),
            0,
            "a pre-cancelled job must not start the solve"
        );
        assert!(!out.exists());
        assert!(temporary_files(dir.path()).is_empty());
    }

    #[test]
    fn bem_cancel_after_synthesis_prevents_the_write() {
        let dir = TempDir::new("cancel-after");
        let mesh = dir.file("head.obj", HEAD_OBJ);
        let out = dir.path().join(DEFAULT_BEM_SOFA_NAME);
        let request = bem_request(&dir, mesh, out.clone());
        let record = synthetic_sofa(
            request.directions,
            request.ir_len,
            f64::from(request.sample_rate_hz),
        );
        let synth = FakeSynth::new(FakeBehavior::CancelThenSucceed(record));
        let cancel = AtomicBool::new(false);
        let error = run_bem_export(synth.as_ref(), &request, &cancel, &mut |_| {}).unwrap_err();
        assert_eq!(error, ExportError::Cancelled);
        assert_eq!(synth.calls(), 1);
        assert!(
            !out.exists(),
            "a cancel delivered during synthesis must prevent the write"
        );
        assert!(temporary_files(dir.path()).is_empty());
    }

    #[test]
    fn the_worker_thread_reports_stages_and_completes() {
        let dir = TempDir::new("worker");
        let mesh = dir.file("head.obj", HEAD_OBJ);
        let out = dir.path().join(DEFAULT_BEM_SOFA_NAME);
        let request = bem_request(&dir, mesh, out.clone());
        let record = synthetic_sofa(
            request.directions,
            request.ir_len,
            f64::from(request.sample_rate_hz),
        );
        let synth = FakeSynth::new(FakeBehavior::Succeed(record));
        let mut job = start_bem_job_with(synth, request);
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            job.poll();
            if job.finished() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the BEM worker did not finish within 20 s"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        let report = job
            .take_result()
            .expect("a finished job must carry a result")
            .expect("the fake solve must succeed");
        assert!(out.is_file());
        assert_eq!(report.directions, sofa::BEM_SOFA_MIN_DIRECTIONS);
    }

    #[test]
    fn bem_rejects_bad_requests_before_any_work() {
        let dir = TempDir::new("bad-requests");
        let mesh = dir.file("head.obj", HEAD_OBJ);
        let out = dir.path().join(DEFAULT_BEM_SOFA_NAME);

        let mut request = bem_request(&dir, PathBuf::new(), out.clone());
        assert_eq!(
            request.validate().unwrap_err(),
            ExportError::MissingInput("head mesh")
        );

        request = bem_request(&dir, dir.path().join("absent.obj"), out.clone());
        assert!(matches!(
            request.validate().unwrap_err(),
            ExportError::NotFound {
                field: "head mesh",
                ..
            }
        ));

        request = bem_request(&dir, mesh.clone(), PathBuf::new());
        assert_eq!(
            request.validate().unwrap_err(),
            ExportError::MissingInput("BEM SOFA output")
        );

        request = bem_request(&dir, mesh.clone(), out.clone());
        request.directions = 10;
        let text = request.validate().unwrap_err().to_string();
        assert!(
            text.contains("256") && text.contains("1200"),
            "the direction refusal must state the accepted range: {text}"
        );

        request = bem_request(&dir, mesh.clone(), out.clone());
        request.ir_len = 300;
        assert!(
            request
                .validate()
                .unwrap_err()
                .to_string()
                .contains("power of two")
        );

        request = bem_request(&dir, mesh, out.clone());
        request.atmosphere.temp_c = 100.0;
        assert!(
            request
                .validate()
                .unwrap_err()
                .to_string()
                .contains("atmosphere")
        );

        let failing = FakeSynth::new(FakeBehavior::Fail("solver exploded".to_string()));
        request = bem_request(&dir, dir.file("ok.obj", HEAD_OBJ), out.clone());
        let error = run_bem_export(
            failing.as_ref(),
            &request,
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .unwrap_err();
        assert_eq!(
            error,
            ExportError::Refused {
                step: "fake BEM",
                message: "solver exploded".to_string()
            }
        );
        assert!(!out.exists());
    }

    /// R2-7: the window popped open at start-up, covering the Engine page.
    /// It is opened from the top bar instead.
    #[test]
    fn the_export_window_starts_closed() {
        let ui = ExportUi::default();
        assert!(
            !ui.open,
            "the Export window must not be visible until the operator opens it"
        );
    }

    #[test]
    fn the_window_draws_headlessly_and_empty_inputs_are_refused_typed() {
        let mut ui = ExportUi::default();
        let ctx = egui::Context::default();
        // Closed: `show` must be a no-op.
        let _ = ctx.run(egui::RawInput::default(), |ctx| ui.show(ctx));
        ui.open = true;
        let _ = ctx.run(egui::RawInput::default(), |ctx| ui.show(ctx));
        let error = ui.bem_request().validate().unwrap_err();
        assert_eq!(error, ExportError::MissingInput("head mesh"));
        assert!(error.to_string().contains("head mesh"));
        ui.open = false;
        let _ = ctx.run(egui::RawInput::default(), |ctx| ui.show(ctx));
    }
}

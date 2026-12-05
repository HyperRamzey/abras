//! `abras-pipewire`: a PipeWire virtual sink for the ABRAS binaural renderer.
//!
//! Dry run is the default and never contacts a server. `--connect` is the only
//! way to create nodes.

use abras_core::profile_bundle::{self, ExplicitSources};
use abras_core::room::RoomQuality;
use abras_pipewire::{
    ConnectOptions, SinkConfig,
    config::{RoomSelection, parse_profile, parse_renderer, parse_sofa_radius_mm},
    connect,
};
use clap::{CommandFactory, FromArgMatches, Parser};
use std::process::ExitCode;
use std::time::Duration;

#[derive(Debug, Parser)]
#[command(
    name = "abras-pipewire",
    version,
    about = "ABRAS binaural renderer as a PipeWire Audio/Sink node",
    after_help = "Without --connect this prints the planned configuration and exits; it never \
                  touches the live PipeWire graph."
)]
struct Args {
    /// Attach to the PipeWire server and create the sink/output nodes.
    #[arg(long)]
    connect: bool,

    /// Print the planned configuration and exit (wins over --connect).
    #[arg(long)]
    print_config: bool,

    /// Load a `abras-profile/2` bundle at startup (`--profile` stays the Plus
    /// profile preset). Values the bundle states and you also type as flags
    /// are a hard error naming both. Applied once: a second bundle needs a
    /// daemon restart.
    #[arg(long, value_name = "JSON")]
    bundle: Option<std::path::PathBuf>,

    /// Channel layout of the sink, from `abras_core::mask::named_layouts()`
    /// (stereo, 5.1, 7.1, 7.1.4, …).
    #[arg(long, default_value = "stereo", value_name = "NAME")]
    layout: String,

    /// Sample rate the sink fixes in its format.
    #[arg(long, default_value_t = abras_pipewire::DEFAULT_SAMPLE_RATE)]
    rate: u32,

    /// Graph quantum used for node.latency and the ring capacity.
    #[arg(long, default_value_t = abras_pipewire::DEFAULT_QUANTUM)]
    quantum: u32,

    /// PipeWire node name for the sink (the output stream uses `<name>-out`).
    #[arg(long, default_value = abras_pipewire::DEFAULT_NODE_NAME)]
    node_name: String,

    /// Human-readable node description.
    #[arg(long, default_value = abras_pipewire::DEFAULT_NODE_DESCRIPTION)]
    description: String,

    /// Target sink object for the output stream (default: the session
    /// manager's default sink).
    #[arg(long, value_name = "OBJECT")]
    target: Option<String>,

    /// Hybrid 3D room preset for the plus renderer: anechoic/none/off,
    /// control-room, theater, studio, lecture, cinema, musikverein, boston,
    /// concertgebouw, wigmore, carnegie, basel (and the abras aliases).
    #[arg(long, default_value = "anechoic", value_parser = RoomSelection::parse)]
    room: RoomSelection,

    /// Room synthesis quality tier: `preview` (default) or `production`.
    #[arg(long, default_value = "preview", value_parser = RoomQuality::parse)]
    room_quality: RoomQuality,

    /// Optional JSON room geometry; wins over `--room`, as in `abras`.
    #[arg(long, value_name = "JSON")]
    room_json: Option<std::path::PathBuf>,

    /// Renderer selection: `plus` (the only renderer this release accepts).
    #[arg(long, default_value = "plus")]
    renderer: String,

    /// Plus profile: pure, studio, cinema. `custom` is refused: the daemon has
    /// no custom-profile implementation and would silently render Studio.
    #[arg(long, default_value = "studio")]
    profile: String,

    /// Measured AES69 `SimpleFreeFieldHRIR` SOFA file (for example a HUTUBS
    /// subject); the sink renders through the measured head instead of the
    /// synthesized one.
    #[arg(long, value_name = "SOFA")]
    sofa: Option<std::path::PathBuf>,

    /// Scanned head mesh (for example an abras-scan export): Wavefront OBJ, or
    /// PLY staged as a temporary OBJ through the CLI's conversion path.
    /// Refused alongside --sofa.
    #[arg(long, value_name = "MESH")]
    head_mesh: Option<std::path::PathBuf>,

    /// Rescale the measured set's ITD to this head radius in millimetres
    /// (30..=150); the source radius is derived from the data unless overridden.
    #[arg(long, value_name = "MM", requires = "sofa", value_parser = parse_sofa_radius_mm)]
    sofa_itd_radius_mm: Option<f64>,

    /// Override the measured set's source head radius in millimetres (30..=150).
    #[arg(long, value_name = "MM", requires = "sofa", value_parser = parse_sofa_radius_mm)]
    sofa_source_radius_mm: Option<f64>,

    /// Build the room MagLS decoder with the paper notch mask (requires --sofa).
    #[arg(long, requires = "sofa")]
    masked_magls: bool,

    /// Live OpenTrack head tracking: bind a UDP receiver and drive the tracked
    /// late-bus renderer (plus renderer only).
    #[arg(long)]
    tracking: bool,

    /// UDP endpoint to receive OpenTrack packets on.
    #[arg(
        long,
        default_value = abras_core::tracking::OPENTRACK_DEFAULT_ADDR,
        value_name = "ADDR"
    )]
    tracking_addr: String,

    /// Pose freshness window in milliseconds (10..=5000).
    #[arg(
        long,
        default_value_t = abras_pipewire::config::DEFAULT_TRACKING_STALE_MS,
        value_name = "MS"
    )]
    tracking_stale_ms: u64,

    /// Quit after this many milliseconds (test/probe aid; default: run forever).
    #[arg(long, value_name = "MS")]
    quit_after_ms: Option<u64>,

    /// Exit cleanly after this many seconds with no control, PCM, or relay
    /// client (0 disables; otherwise 10..=86400). The GUI spawn path sets 120.
    #[arg(long, value_name = "SECS", default_value_t = 0, value_parser = parse_idle_exit_secs)]
    idle_exit_secs: u64,

    /// Control socket path for abras-gui (default:
    /// $PIPEWIRE_RUNTIME_DIR/abras-pipewire.sock, then $XDG_RUNTIME_DIR).
    #[arg(long, value_name = "PATH")]
    ipc_socket: Option<std::path::PathBuf>,

    /// Insert the master limiter before the output ring. Off by default: the
    /// sink is a monitoring path, and the relay meter plane reports a non-zero
    /// `gr_db` only when this is on. Its lookahead is added to the latency the
    /// daemon and the relay `pdc_frames` report.
    #[arg(long)]
    limiter: bool,

    /// Arm the transaural crosstalk canceller on the wet binaural path
    /// (loudspeaker listening). Startup-only; refused with --tracking.
    #[arg(long)]
    xtc: bool,

    /// XTC speaker half-span in degrees (1..=60; 20 is a 40-degree stage).
    #[arg(long, default_value_t = 20.0, value_name = "DEG")]
    xtc_span_deg: f64,

    /// XTC listener-to-speaker distance in metres (0.2..=4.0).
    #[arg(long, default_value_t = 0.9, value_name = "M")]
    xtc_dist_m: f64,

    /// XTC Tikhonov regularization (0..=10, relative).
    #[arg(long, default_value_t = 0.02)]
    xtc_reg_beta: f64,

    /// XTC bass-bypass crossover in Hz (0 disables the bypass).
    #[arg(long, default_value_t = 120.0, value_name = "HZ")]
    xtc_bass_hz: f64,

    /// Arm the Moore-2016 perceptual unmasking EQ after the A/B crossfade.
    #[arg(long)]
    unmask: bool,

    /// Unmask masked-band recovery strength (0..=1).
    #[arg(long, default_value_t = 0.35)]
    unmask_recover: f64,

    /// Unmask dominant-band taming strength (0..=1).
    #[arg(long, default_value_t = 0.35)]
    unmask_tame: f64,

    /// Unmask maximum per-band gain magnitude in dB (0.5..=12).
    #[arg(long, default_value_t = 4.5, value_name = "DB")]
    unmask_max_db: f64,

    /// Unmask recovery/taming balance (-1 taming .. +1 recovery).
    #[arg(long, default_value_t = 0.0)]
    unmask_bias: f64,

    /// Unmask ERB-reference spectral tilt (-1..=1, +-3 dB).
    #[arg(long, default_value_t = 0.0)]
    unmask_brighten: f64,

    /// Assess transducer excursion/thermal/Bl stress after the limiter
    /// (telemetry only; it never writes to the audio).
    #[arg(
        long,
        default_value = "none",
        value_name = "PROFILE",
        value_parser = parse_transducer_profile
    )]
    assess: abras_core::transducer::TransducerProfile,
}

fn main() -> ExitCode {
    // Parse through the matches so the bundle loader can tell a typed flag
    // from a clap default: only a typed flag conflicts with a bundle value.
    let matches = Args::command().get_matches();
    let args = match Args::from_arg_matches(&matches) {
        Ok(args) => args,
        Err(error) => error.exit(),
    };
    let explicit = explicit_sources(&matches);
    match run(args, &explicit) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("abras-pipewire: {message}");
            ExitCode::from(2)
        }
    }
}

/// The bundle-conflict vocabulary for the flags this daemon exposes. The ids
/// are the loader's/CLI's ids; the values are the exact spellings a refusal
/// quotes, so the message always names both sources.
const BUNDLE_CONFLICTS: [(&str, &str, &str); 17] = [
    ("renderer", "mode", "--renderer"),
    ("rate", "rate", "--rate"),
    ("layout", "layout", "--layout"),
    ("profile", "plus_profile", "--profile"),
    ("sofa", "sofa", "--sofa"),
    ("head_mesh", "head_mesh", "--head-mesh"),
    (
        "sofa_itd_radius_mm",
        "sofa_itd_radius_mm",
        "--sofa-itd-radius-mm",
    ),
    (
        "sofa_source_radius_mm",
        "sofa_source_radius_mm",
        "--sofa-source-radius-mm",
    ),
    ("masked_magls", "masked_magls", "--masked-magls"),
    ("room", "room", "--room"),
    ("room_quality", "room_quality", "--room-quality"),
    ("room_json", "room_json", "--room-json"),
    // The `engine.xtc` block is the loader's "ignored" key (abras-core has no
    // render contract for it); the daemon applies it and enforces the same
    // flag-vs-bundle conflict rule itself.
    ("xtc", "xtc", "--xtc"),
    ("xtc_span_deg", "xtc_span_deg", "--xtc-span-deg"),
    ("xtc_dist_m", "xtc_dist_m", "--xtc-dist-m"),
    ("xtc_reg_beta", "xtc_reg_beta", "--xtc-reg-beta"),
    ("xtc_bass_hz", "xtc_bass_hz", "--xtc-bass-hz"),
];

/// Record every flag the user typed (clap `CommandLine` source only, so
/// defaults never conflict) under its bundle-conflict id.
///
/// `--layout` is the exception: it is the daemon's output layout, a host knob.
/// The schema's `engine.layout` is "stereo" only and never sets the output
/// layout, so the two never state the same parameter (freeze 2026-11-30).
/// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_LAYOUT=1` restores the old conflict.
fn explicit_sources(matches: &clap::ArgMatches) -> ExplicitSources {
    let mut explicit = ExplicitSources::new();
    for (arg_id, bundle_id, flag) in BUNDLE_CONFLICTS {
        if arg_id == "layout" && !bundle_layout_sabotage() {
            continue;
        }
        if matches.value_source(arg_id) == Some(clap::parser::ValueSource::CommandLine) {
            explicit.set(bundle_id, flag);
        }
    }
    explicit
}

/// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_LAYOUT=1`: restore the pre-freeze layout
/// conflict. Form C (policy §1.3): `tests/cli.rs` spawns this binary without
/// `cfg(test)`, so that test build must pass `--features test-support`
/// (release.sh already does); the shipped twin is `false`. Read once per
/// process; only an explicit `1`/`true` enables it, so a gate exporting every
/// flag as `0` keeps the freeze.
#[cfg(any(test, feature = "test-support"))]
fn bundle_layout_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_LAYOUT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped daemon always enforces the frozen layout.
#[cfg(not(any(test, feature = "test-support")))]
fn bundle_layout_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PIPEWIRE_PLY_REFUSE=1`: skip the `.ply` -> `.obj` staging so
/// the staging test goes red. Form C (policy §1.3): `tests/cli.rs` spawns this
/// binary without `cfg(test)`, so that test build must pass
/// `--features test-support`; the shipped twin is `false`. Read once per
/// process; only an explicit `1`/`true` enables it.
#[cfg(any(test, feature = "test-support"))]
fn ply_stage_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PIPEWIRE_PLY_REFUSE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release twin: the shipped daemon always stages the `.ply` as `.obj`.
#[cfg(not(any(test, feature = "test-support")))]
fn ply_stage_sabotage() -> bool {
    false
}

/// Turn parsed arguments into a [`SinkConfig`] (radii arrive in meters from the
/// clap value parsers).
fn sink_config(args: &Args) -> Result<SinkConfig, String> {
    Ok(SinkConfig {
        layout_name: args.layout.clone(),
        sample_rate: args.rate,
        quantum: args.quantum,
        node_name: args.node_name.clone(),
        node_description: args.description.clone(),
        target: args.target.clone(),
        renderer: parse_renderer(&args.renderer)?,
        profile: parse_profile(&args.profile)?,
        bundle: None,
        sofa: args.sofa.clone(),
        head_mesh: args.head_mesh.clone(),
        head_mesh_staged: None,
        sofa_itd_radius_m: args.sofa_itd_radius_mm,
        sofa_source_radius_m: args.sofa_source_radius_mm,
        masked_magls: args.masked_magls,
        room: args.room,
        room_quality: args.room_quality,
        room_json: args.room_json.clone(),
        tracking: args.tracking,
        tracking_addr: args.tracking_addr.clone(),
        tracking_stale_ms: args.tracking_stale_ms,
        xtc: args.xtc,
        xtc_span_deg: args.xtc_span_deg,
        xtc_dist_m: args.xtc_dist_m,
        xtc_reg_beta: args.xtc_reg_beta,
        xtc_bass_hz: args.xtc_bass_hz,
        unmask: abras_core::unmask::UnmaskCfg {
            enable: args.unmask,
            recover: args.unmask_recover,
            tame: args.unmask_tame,
            max_gain_db: args.unmask_max_db,
            bias: args.unmask_bias,
            brighten: args.unmask_brighten,
        },
        transducer: args.assess,
    })
}

/// `--idle-exit-secs`: `0` disables the reap; any enabled window is at least
/// 10 s so a GUI host-start wait (2 s) cannot race it, and at most one day.
fn parse_idle_exit_secs(value: &str) -> Result<u64, String> {
    let secs: u64 = value
        .parse()
        .map_err(|_| format!("`{value}` is not a whole number of seconds"))?;
    if secs == 0 || (10..=86_400).contains(&secs) {
        Ok(secs)
    } else {
        Err(format!(
            "{secs} s is outside the accepted range: 0 disables the reap, otherwise 10..=86400"
        ))
    }
}

/// `--assess` profile, same vocabulary as `abras` (`none`, `dynamic`,
/// `planar`, `monitor` and their aliases).
fn parse_transducer_profile(
    value: &str,
) -> Result<abras_core::transducer::TransducerProfile, String> {
    abras_core::transducer::TransducerProfile::parse(value).ok_or_else(|| {
        let names = abras_core::transducer::TransducerProfile::ALL
            .iter()
            .map(|profile| profile.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        format!("unknown transducer profile `{value}` (expected: {names})")
    })
}

/// Temporary OBJ staged from a PLY head mesh; removed when dropped.
#[derive(Debug)]
struct TempObj(std::path::PathBuf);

impl Drop for TempObj {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Write the staged `.obj` so that it can never replace a file this process did
/// not just create. The temp path is unique per process and nanosecond, but a
/// shared temp directory still does not license an unconditional overwrite; a
/// pre-existing path is an error, not a silent replacement.
fn write_staged_mesh(staged: &std::path::Path, obj: &str) -> std::io::Result<()> {
    use std::io::Write;
    write_staged_mesh_with(staged, |file| file.write_all(obj.as_bytes()))
}

/// Shared body of [`write_staged_mesh`]. On a write failure the file this call
/// just created is removed before the error propagates: the [`TempObj`] guard
/// does not exist yet at that point, so leaving the partial staged `.obj`
/// behind would outlive the process. The failing leg is unreachable for a
/// normal short write to a fresh file, so the cleanup test injects the error
/// through this closure rather than filling a filesystem.
fn write_staged_mesh_with(
    staged: &std::path::Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(staged)?;
    let result = write(&mut file);
    drop(file);
    if let Err(error) = result {
        // `ABRAS_SABOTAGE_PIPEWIRE_STAGED_CLEANUP=1`: restore the pre-audit leak
        // of the partially written file.
        if !staged_cleanup_sabotage() {
            let _ = std::fs::remove_file(staged);
        }
        return Err(error);
    }
    Ok(())
}

/// `ABRAS_SABOTAGE_PIPEWIRE_STAGED_CLEANUP=1`: skip the cleanup that removes a
/// partially written staged OBJ, so the unit test in this file goes red.
/// Test-only (the test lives in this binary) and only an explicit `1`/`true`
/// enables it, so a gate exporting every flag as `0` keeps the cleanup.
fn staged_cleanup_sabotage() -> bool {
    #[cfg(test)]
    {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PIPEWIRE_STAGED_CLEANUP")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Resolve `head_mesh` by extension, mirroring the `abras` CLI's
/// `prepare_head_mesh`: `.obj` paths pass through unchanged; `.ply` paths are
/// parsed and converted through the same `abras_core::mesh_io` calls to a unique
/// temporary `.obj`, recorded in `config.head_mesh_staged`. `config.head_mesh`
/// keeps the user's path, so the dry run and telemetry name the file that was
/// asked for. The returned guard owns the staged file.
fn prepare_head_mesh(config: &mut SinkConfig) -> Result<Option<TempObj>, String> {
    let Some(path) = config.head_mesh.clone() else {
        return Ok(None);
    };
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if extension == "ply" {
        if ply_stage_sabotage() {
            return Err(format!(
                "--head-mesh `{}`: PLY staging disabled by sabotage",
                path.display()
            ));
        }
        let ply = abras_core::mesh_io::read_ply_file(&path)
            .map_err(|e| format!("cannot read head mesh: {e}"))?;
        let mesh = ply
            .to_triangle_mesh()
            .map_err(|e| format!("invalid PLY head mesh `{}`: {e}", path.display()))?;
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let staged = std::env::temp_dir().join(format!(
            "abras-pipewire-head-mesh-{}-{unique}.obj",
            std::process::id()
        ));
        write_staged_mesh(&staged, &mesh.to_obj_string()).map_err(|e| {
            format!(
                "cannot stage PLY head mesh `{}` as `{}`: {e}",
                path.display(),
                staged.display()
            )
        })?;
        config.head_mesh_staged = Some(staged.clone());
        return Ok(Some(TempObj(staged)));
    }
    if extension == "obj" {
        config.head_mesh_staged = None;
        return Ok(None);
    }
    Err(format!(
        "--head-mesh supports .obj and .ply, not `{}` ({})",
        path.display(),
        if extension.is_empty() {
            "no extension"
        } else {
            extension.as_str()
        }
    ))
}

fn run(args: Args, explicit: &ExplicitSources) -> Result<ExitCode, String> {
    let mut config = sink_config(&args)?;
    // Startup-only: load and apply the bundle before the renderer exists.
    // Refusals here are all-or-nothing; nothing has been built yet.
    if let Some(path) = &args.bundle {
        let bundle =
            profile_bundle::load_with(path, explicit).map_err(|error| error.to_string())?;
        for warning in &bundle.warnings {
            eprintln!("warning: {warning}");
        }
        config
            .apply_bundle_with(bundle, explicit)
            .map_err(|error| error.to_string())?;
        // Print the ignored-key note after applying: the daemon consumes the
        // `engine.*` extensions it can honor (`engine.xtc`, VBE/Retinex off
        // blocks, `ambisonic_routing: auto`), so the note names only what really
        // had no effect on this render.
        if let Some(note) = config
            .bundle
            .as_ref()
            .and_then(|bundle| bundle.ignored_note())
        {
            eprintln!("note: {note}");
        }
    }
    // A `.ply` bundle/flag head is staged before validation, so the dry run,
    // the renderer construction and the error path all see the staged `.obj`.
    // The guard removes the temporary file when this run ends.
    let _staged_head_mesh = prepare_head_mesh(&mut config)?;
    config.validate().map_err(|error| error.to_string())?;
    // Resolve once: the same geometry feeds the dry run, the renderer kernel
    // bank and (Phase 2) the late bus. No room file I/O happens after the
    // streams start.
    let room = config.resolve_room().map_err(|error| error.to_string())?;

    if args.print_config || !args.connect {
        print!(
            "{}",
            config
                .render_config_with_room(room.as_ref())
                .map_err(|error| error.to_string())?
        );
        return Ok(ExitCode::SUCCESS);
    }

    let report = connect(
        &config,
        room.as_ref(),
        &ConnectOptions {
            quit_after: args.quit_after_ms.map(Duration::from_millis),
            idle_exit: (args.idle_exit_secs > 0).then(|| Duration::from_secs(args.idle_exit_secs)),
            xtc_explicit: explicit.clone(),
            ipc_socket: args.ipc_socket,
            limiter: args.limiter,
        },
    )
    .map_err(|error| error.to_string())?;
    print!("{}", report.summary());
    if report.last_error.is_some() {
        Ok(ExitCode::from(2))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §1.3: `--idle-exit-secs` is off by default, accepts 0 or 10..=86400,
    /// and refuses a too-short window that a GUI host-start wait could race.
    #[test]
    fn idle_exit_secs_is_off_by_default_and_bounds_the_window() {
        let args = Args::try_parse_from(["abras-pipewire"]).unwrap();
        assert_eq!(args.idle_exit_secs, 0);
        for secs in ["10", "120", "86400"] {
            let args = Args::try_parse_from(["abras-pipewire", "--idle-exit-secs", secs]).unwrap();
            assert_eq!(args.idle_exit_secs, secs.parse::<u64>().unwrap());
        }
        for secs in ["1", "9", "86401"] {
            assert!(
                Args::try_parse_from(["abras-pipewire", "--idle-exit-secs", secs]).is_err(),
                "`{secs}` must be refused"
            );
        }
        assert!(Args::try_parse_from(["abras-pipewire", "--idle-exit-secs", "soon"]).is_err());
    }

    #[test]
    fn sofa_flags_reach_the_sink_config_and_the_plus_config() {
        let args = Args::try_parse_from([
            "abras-pipewire",
            "--sofa",
            "/measured/pp01.sofa",
            "--sofa-itd-radius-mm",
            "87.5",
            "--sofa-source-radius-mm",
            "92",
            "--masked-magls",
        ])
        .unwrap();
        let cfg = sink_config(&args).unwrap();
        cfg.validate().unwrap();
        assert_eq!(
            cfg.sofa.as_deref(),
            Some(std::path::Path::new("/measured/pp01.sofa"))
        );
        assert_eq!(cfg.sofa_itd_radius_m, Some(0.0875));
        assert_eq!(cfg.sofa_source_radius_m, Some(0.092));
        assert!(cfg.masked_magls);

        // The same four values reach the renderer's PlusCfg.
        let plus = cfg.plus_cfg();
        assert_eq!(plus.sofa, cfg.sofa);
        assert_eq!(plus.sofa_itd_radius_m, Some(0.0875));
        assert_eq!(plus.sofa_source_radius_m, Some(0.092));
        assert!(plus.masked_magls);

        // The dry run names the measured head and the mask.
        let text = cfg.render_config().unwrap();
        assert!(
            text.contains("measured head:  /measured/pp01.sofa"),
            "{text}"
        );
        assert!(text.contains("magls mask:     paper"), "{text}");
    }

    #[test]
    fn only_typed_flags_are_bundle_conflicts() {
        let matches = Args::command()
            .try_get_matches_from(["abras-pipewire", "--rate", "48000", "--room", "musikverein"])
            .unwrap();
        let explicit = explicit_sources(&matches);
        assert_eq!(explicit.flag("rate"), Some("--rate"));
        assert_eq!(explicit.flag("room"), Some("--room"));
        // Clap defaults (`--layout stereo`, `--renderer plus`, `--profile
        // studio`, …) are not user opinions and must not conflict.
        assert_eq!(explicit.flag("layout"), None);
        assert_eq!(explicit.flag("mode"), None);
        assert_eq!(explicit.flag("plus_profile"), None);
        assert_eq!(explicit.flag("room_quality"), None);
    }

    #[test]
    fn sofa_overrides_require_sofa_and_are_range_checked() {
        for args in [
            vec!["abras-pipewire", "--sofa-itd-radius-mm", "87.5"],
            vec!["abras-pipewire", "--sofa-source-radius-mm", "92"],
            vec!["abras-pipewire", "--masked-magls"],
            vec![
                "abras-pipewire",
                "--sofa",
                "x.sofa",
                "--sofa-itd-radius-mm",
                "29",
            ],
            vec![
                "abras-pipewire",
                "--sofa",
                "x.sofa",
                "--sofa-itd-radius-mm",
                "151",
            ],
        ] {
            assert!(Args::try_parse_from(args).is_err());
        }
        let args = Args::try_parse_from([
            "abras-pipewire",
            "--sofa",
            "x.sofa",
            "--sofa-itd-radius-mm",
            "30",
        ])
        .unwrap();
        assert_eq!(sink_config(&args).unwrap().sofa_itd_radius_m, Some(0.030));
    }

    fn package_fixture(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    #[test]
    fn the_output_layout_flag_never_conflicts_with_engine_layout() {
        let matches = Args::command()
            .try_get_matches_from(["abras-pipewire", "--layout", "7.1.4"])
            .unwrap();
        let explicit = explicit_sources(&matches);
        assert_eq!(
            explicit.flag("layout"),
            None,
            "--layout is the daemon output layout, not the schema's engine.layout"
        );
        // A bundle stating `engine.layout: "stereo"` loads beside a typed
        // `--layout 7.1.4`: the freeze says the sidecar never sets the output
        // layout, so there is no parameter to conflict over.
        let bundle =
            profile_bundle::load_with(&package_fixture("bundle_plus_room.json"), &explicit)
                .expect("engine.layout and --layout are different parameters");
        assert_eq!(bundle.layout.as_deref(), Some("stereo"));
    }

    #[test]
    fn a_ply_head_mesh_is_staged_as_obj_and_cleaned_up() {
        let dir = std::env::temp_dir().join(format!("abras-pw-ply-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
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
        std::fs::write(&ply_path, ply).expect("write PLY");

        let mut config = SinkConfig {
            head_mesh: Some(ply_path.clone()),
            ..SinkConfig::default()
        };
        let guard = prepare_head_mesh(&mut config)
            .expect("PLY is staged through the CLI conversion path")
            .expect("the guard owns the temporary OBJ");
        assert_eq!(
            config.head_mesh.as_deref(),
            Some(ply_path.as_path()),
            "the user's PLY stays the display path"
        );
        let staged = config
            .head_mesh_staged
            .clone()
            .expect("head_mesh_staged records the temporary OBJ");
        assert_eq!(staged.extension().and_then(|ext| ext.to_str()), Some("obj"));
        let obj = std::fs::read_to_string(&staged).expect("staged OBJ readable");
        assert!(obj.contains("v "), "converted OBJ has vertices: {obj}");
        assert!(obj.contains("f "), "converted OBJ has faces: {obj}");
        // The staged file is what the renderer construction sees.
        config.validate().expect("the staged OBJ validates");
        // The dry run names the user's file and the staged copy the renderer loads.
        let text = config
            .render_config_with_room(None)
            .expect("a staged head renders a dry run");
        assert!(text.contains(&ply_path.display().to_string()), "{text}");
        assert!(text.contains(&staged.display().to_string()), "{text}");
        drop(guard);
        assert!(!staged.exists(), "the temporary OBJ is removed on drop");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_staged_mesh_write_never_overwrites_an_existing_file() {
        let dir =
            std::env::temp_dir().join(format!("abras-pw-stage-exclusive-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let target = dir.join("staged.obj");
        std::fs::write(&target, "sentinel\n").expect("pre-create the path");
        let error = write_staged_mesh(&target, "v 0 0 0\n")
            .expect_err("an existing path must not be replaced");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists, "{error}");
        assert_eq!(
            std::fs::read_to_string(&target).expect("read back"),
            "sentinel\n",
            "the pre-existing file must be untouched"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_3d_bundle_runs_through_the_daemon_as_plus_with_its_head() {
        let bundle = package_fixture("bundle_3d_sofa.json");
        let matches = Args::command()
            .try_get_matches_from([
                "abras-pipewire",
                "--bundle",
                bundle.to_str().unwrap(),
                "--layout",
                "7.1.4",
                "--print-config",
            ])
            .unwrap();
        let args = Args::from_arg_matches(&matches).unwrap();
        let explicit = explicit_sources(&matches);
        // `run` loads, applies (3d -> plus + measured head), validates and
        // prints the dry run; no server is contacted with --print-config.
        let _ = run(args, &explicit).expect("a 3d bundle is accepted by the daemon");
    }

    #[test]
    fn the_daemon_refuses_a_changed_asset_naming_path_expected_and_actual() {
        let dir = std::env::temp_dir().join(format!("abras-pw-hash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        std::fs::copy(package_fixture("head.sofa"), dir.join("head.sofa"))
            .expect("copy the asset next to the sidecar");
        let good = "ba855ca2b241578c3987fc11bcf4c8c35e604c751c8a115b10dc40a2048e5ce5";
        let bad = "0000000000000000000000000000000000000000000000000000000000000000";
        let mut text =
            std::fs::read_to_string(package_fixture("bundle_3d_sofa.json")).expect("fixture");
        assert!(text.contains(good), "fixture states the good digest");
        text = text.replace(good, bad);
        let sidecar = dir.join("bad.json");
        std::fs::write(&sidecar, text).expect("write sidecar");
        let matches = Args::command()
            .try_get_matches_from([
                "abras-pipewire",
                "--bundle",
                sidecar.to_str().unwrap(),
                "--print-config",
            ])
            .unwrap();
        let args = Args::from_arg_matches(&matches).unwrap();
        let explicit = explicit_sources(&matches);
        let error = run(args, &explicit).expect_err("a changed asset is refused");
        // All-or-nothing, inside the daemon: path, expected and actual.
        assert!(
            error.contains(&dir.join("head.sofa").display().to_string()),
            "{error}"
        );
        assert!(error.contains(bad), "{error}");
        assert!(error.contains(good), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression (audit #7): a failed `write_all` propagated through `?`
    /// before `TempObj` existed, leaving the partially written staged OBJ
    /// behind. The injected writer fails after creating the file, which is
    /// exactly the window the guard does not cover.
    #[test]
    fn a_failed_staged_mesh_write_leaves_no_partial_file() {
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!("abras-pw-staged-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let staged = dir.join("head.obj");

        // The happy path writes and keeps the staged OBJ.
        write_staged_mesh(&staged, "v 0 0 0\n").expect("a fresh staged path is writable");
        assert_eq!(
            std::fs::read_to_string(&staged).unwrap(),
            "v 0 0 0\n",
            "the staged OBJ keeps the converted mesh"
        );
        std::fs::remove_file(&staged).unwrap();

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
}

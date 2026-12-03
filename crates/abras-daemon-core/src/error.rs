//! Backend-agnostic errors: the ones that describe configuration or channel
//! mapping rather than a particular audio server.

use thiserror::Error;

/// A channel layout that cannot be handed to the ABRAS renderer.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum MapError {
    #[error("stream carries no channels")]
    Empty,
    #[error("{got} channels requested; the renderer addresses at most {max}")]
    TooManyChannels { got: usize, max: usize },
    #[error("channel {index} has SPA position {position} ({name}) and no ABRAS slot")]
    UnmappedChannel {
        index: usize,
        position: u32,
        name: String,
    },
    #[error("channel {index} repeats position {name}")]
    DuplicatePosition { index: usize, name: String },
    #[error("layout [{0}] has no front left/right pair; the renderer requires FL and FR")]
    MissingFrontPair(String),
}

/// A sink configuration that cannot be turned into a stream.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("unknown layout `{name}`; known layouts: {known}")]
    UnknownLayout { name: String, known: String },
    #[error("sample rate {0} Hz is outside 8000..=384000")]
    BadRate(u32),
    #[error("quantum {quantum} must be in 1..={rate}")]
    BadQuantum { quantum: u32, rate: u32 },
    #[error("node name must not be empty")]
    BadNodeName,
    #[error("--sofa-itd-radius-mm, --sofa-source-radius-mm and --masked-magls require --sofa")]
    SofaFlagsRequireSofa,
    #[error("SOFA head radius `{value}` mm is outside 30..=150 mm")]
    BadSofaRadius { value: String },
    #[error(
        "--profile custom is not implemented: a custom plus profile would silently render as Studio; use pure, studio, or cinema"
    )]
    CustomProfileNotImplemented,
    #[error(
        "--sofa ({sofa}) and --head-mesh ({mesh}) are mutually exclusive head models; drop one"
    )]
    TwoHeadModels { sofa: String, mesh: String },
    #[error(
        "--head-mesh `{path}` must be a staged .obj: a .ply is converted to a temporary .obj before validation; convert other formats to .obj with abras"
    )]
    HeadMeshFormat { path: String },
    #[error("--head-mesh `{path}`: no such file")]
    HeadMeshMissing { path: String },
    #[error("--room-json `{path}`: {detail}")]
    RoomJson { path: String, detail: String },
    #[error(
        "--room-quality {quality} has no effect without a room; select --room <preset> or --room-json <file>, or drop --room-quality"
    )]
    RoomQualityNeedsRoom { quality: String },
    #[error("--tracking-addr `{value}` is not a socket address: {detail}")]
    TrackingAddr { value: String, detail: String },
    #[error("--tracking-stale-ms {value} is outside 10..=5000 ms")]
    TrackingStaleMs { value: u64 },
    #[error(
        "--tracking needs a room: the tracked renderer drives the room's late bus and an anechoic configuration has none; select --room <preset> or --room-json <file>, or drop --tracking"
    )]
    TrackingNeedsRoom,
    #[error(
        "a bundle is already applied: the renderer is built once at startup, so a second bundle needs a daemon restart"
    )]
    BundleRestart,
    #[error("bundle `engine.xtc`: {detail}")]
    BundleXtc { detail: String },
    #[error(
        "{flag} and the bundle's `engine.xtc` state different values for the canceller; the bundle is authoritative for everything it states — align them, drop one, or save a new bundle"
    )]
    BundleXtcConflict { flag: String },
    #[error("bundle `engine.vbe`: {detail}")]
    BundleVbe { detail: String },
    #[error("bundle `engine.retinex`: {detail}")]
    BundleRetinex { detail: String },
    #[error("bundle `engine.ambisonic_routing` `{value}`: {detail}")]
    BundleAmbisonicRouting { value: String, detail: String },
    #[error(
        "--xtc and --tracking are mutually exclusive: the tracked renderer is the headphone path and the canceller is the loudspeaker path; drop one"
    )]
    XtcWithTracking,
    #[error("--xtc: {detail}")]
    Xtc { detail: String },
    #[error("--unmask: {detail}")]
    Unmask { detail: String },
    #[error(
        "--unmask needs a block quantum that is a multiple of its {hop}-sample hop (got {quantum}); choose --quantum {hop} or a multiple"
    )]
    UnmaskQuantum { quantum: u32, hop: usize },
    #[error(transparent)]
    Map(#[from] MapError),
}

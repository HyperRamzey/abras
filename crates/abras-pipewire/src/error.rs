//! Errors, split by the layer that can act on them.
//!
//! The configuration and channel-mapping errors live in `abras-daemon-core`;
//! the SPA-format and PipeWire-run errors stay with the Linux backend and
//! re-export the core ones, so `abras_pipewire::error::ConfigError` and the
//! crate-root re-exports keep resolving exactly as before.

use thiserror::Error;

pub use abras_daemon_core::error::{ConfigError, MapError};

/// A negotiated SPA format that does not match what the sink can render.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum FormatError {
    #[error("not raw audio (media type {media_type}, subtype {subtype})")]
    NotRawAudio { media_type: String, subtype: String },
    #[error("format pod could not be parsed: {0}")]
    Parse(String),
    #[error("unsupported sample format {0}")]
    UnsupportedSampleFormat(String),
    #[error("negotiated rate {negotiated} Hz does not match the fixed {fixed} Hz sink")]
    RateMismatch { negotiated: u32, fixed: u32 },
    #[error("unpositioned {channels}-channel stream; the configured layout has {configured}")]
    UnpositionedMismatch { channels: usize, configured: usize },
    #[error("format pod could not be built: {0}")]
    PodBuild(String),
    #[error(
        "negotiated layout [{negotiated}] (mask {negotiated_mask:#x}) does not match the sink layout [{configured}] (mask {configured_mask:#x})"
    )]
    LayoutMismatch {
        negotiated: String,
        negotiated_mask: u32,
        configured: String,
        configured_mask: u32,
    },
    #[error(transparent)]
    Map(#[from] MapError),
}

/// Why the PipeWire side could not run.
#[derive(Debug, Error)]
pub enum RunError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Format(#[from] FormatError),
    #[error(
        "no PipeWire server: {detail} (runtime dir `{runtime}`; start a server or set PIPEWIRE_RUNTIME_DIR/XDG_RUNTIME_DIR)"
    )]
    NoServer { runtime: String, detail: String },
    #[error(transparent)]
    Map(#[from] MapError),
    #[error("PipeWire: {0}")]
    Pipewire(String),
    #[error("control socket: {0}")]
    Ipc(String),
    #[error("--sofa: {0}")]
    Sofa(String),
    #[error("--head-mesh `{path}`: {detail}")]
    HeadMesh { path: String, detail: String },
    #[error("bundle room BRIR `{path}`: {detail}")]
    BakedRoomIr { path: String, detail: String },
    #[error(
        "--tracking-addr `{addr}`: {detail} (another process may already own the UDP port; stop it or pick a free address)"
    )]
    TrackingBind { addr: String, detail: String },
    #[error(
        "--tracking: the live late bus cannot be built yet: {detail} (the daemon refuses rather than silently rendering the static plus path)"
    )]
    TrackingUnavailable { detail: String },
    #[error("internal: {0}")]
    Internal(String),
}

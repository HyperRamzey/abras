//! # abras-pipewire
//!
//! A PipeWire virtual sink that runs the existing ABRAS binaural renderer.
//!
//! The node is a capture stream with `media.class = Audio/Sink`: applications
//! play into it, the renderer turns the negotiated layout (stereo, 5.1, 7.1,
//! 7.1.4, …) into stereo, and a second playback stream sends that stereo to the
//! target device. The two streams are connected by a fixed-capacity queue with
//! overrun/underrun counters.
//!
//! ## Boundaries
//!
//! * Rendering uses only public `abras-core` API: [`abras_core::plus::Renderer`]
//!   with [`abras_core::plus::RendererMode`]/[`abras_core::plus::PlusCfg`], and
//!   — when a bundle ships a pre-baked room BRIR — the public
//!   [`abras_core::plus::KernelBank`] / [`abras_core::plus::BinauralPlus::from_bank`]
//!   constructors. Nothing in `plus.rs` or `pipeline.rs` is modified or bypassed.
//! * The renderer is pull-based (`process(&inputs, &mut l, &mut r, frames)`),
//!   so it is driven from the stream callback; any block size the graph hands
//!   us is split only by the renderer's own internal hop logic.
//! * Callbacks run on the main-loop thread, not PipeWire's realtime thread:
//!   see [`run`] for why (`Renderer` has no documented `Send` guarantee).
//! * No server is contacted unless [`run::connect`] is called. The binary
//!   requires `--connect`, and `--print-config` works with no server at all.
//!
//! ## Live chain scope
//!
//! The daemon runs a reduced chain by design, not by omission. Live: the
//! [`abras_core::plus::Renderer`] (`Plus`/`PlusTracked`), optional XTC on the
//! wet A path, the 5 ms A/B crossfade, optional `UnmaskEq`, the limiter,
//! meters, and (with `--assess`) transducer telemetry. Deliberately offline,
//! file-render only: `EnhanceProcessor` (13,310-sample STN latency at 48 kHz —
//! 277 ms), `HoaBinauralRenderer` (`--upmix hoa7`), `abras-spatial` object-audio
//! ingest, and the scan/BEM/room-model synthesis stages that produce the
//! assets the daemon consumes.
//!
//! ## Channel mapping
//!
//! [`mapping::ChannelMap`] is the single translation from SPA positions to the
//! renderer's 18-slot table. The load-bearing case is PipeWire's rear pair
//! (`RL`/`RR`) mapping to the renderer's `BL`/`BR`, not to `SL`/`SR`.

#![forbid(unsafe_code)]

// The backend-agnostic half lives in `abras-daemon-core`; these re-exports
// keep every existing path (`abras_pipewire::ipc::…`, `crate::config::…`)
// resolving exactly as before the split.
pub use abras_daemon_core::{config, ipc, mapping, relay, ring, signal};

pub mod backend;
pub mod error;
pub mod format;
pub mod live_xtc;
pub mod run;

pub use backend::PipeWireBackend;
pub use config::{
    DEFAULT_NODE_DESCRIPTION, DEFAULT_NODE_NAME, DEFAULT_QUANTUM, DEFAULT_SAMPLE_RATE, RoomIrPlan,
    SinkConfig, parse_profile, parse_renderer,
};
pub use error::{ConfigError, FormatError, MapError, RunError};
pub use format::{NegotiatedFormat, SampleFormat};
pub use ipc::{
    AbSide, ControlState, DaemonState, DaemonTracking, IpcServer, PROTOCOL_VERSION, PoseState,
    TrackingSettings,
};
pub use mapping::{ChannelMap, layout_by_name};
pub use relay::{RelayMeters, RelayRing, RelaySession, RelayState, Selector};
pub use ring::StereoRing;
pub use run::{ConnectOptions, RunReport, connect};

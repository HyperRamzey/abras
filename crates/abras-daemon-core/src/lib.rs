//! # abras-daemon-core
//!
//! The backend-agnostic half of the ABRAS audio daemon: everything that runs
//! the same way whether the samples come from a PipeWire graph or a WASAPI
//! endpoint.
//!
//! * [`config`] — the sink configuration and its deterministic dry-run text.
//! * [`ipc`] — the versioned control/PCM protocol state: request parsing,
//!   `DaemonState`, the PCM feed, and the v2 relay handshake. The transport
//!   is a Unix-domain socket on Unix and a named pipe on Windows; both are
//!   behind the same `LocalListener`/`LocalStream` pair, and the Windows pipe
//!   installs an owner-only DACL, refuses remote clients, and takes the
//!   first-instance flag so a second daemon cannot replace the first.
//! * [`relay`] — the relay ring, the meter banks, and the runtime room/head
//!   selector.
//! * [`ring`] — the fixed-capacity stereo queue with underrun/overrun counts.
//! * [`mapping`] — SPA channel positions (as plain ABI `u32` values) to the
//!   renderer's slot table.
//! * [`backend`] — the [`backend::AudioBackend`] contract and its queue-backed
//!   reference implementation.
//! * [`reconnect`] — the §2.7 pass-through/reconnect state machine.
//! * [`signal`] — the process-wide shutdown flag.
//!
//! Nothing here links `libspa`, `pipewire`, or `cpal`; the platform crates
//! (`abras-pipewire`, `abras-wasapi`) own devices and implement [`backend::AudioBackend`].

#![forbid(unsafe_code)]

pub mod backend;
pub mod config;
pub mod error;
pub mod ipc;
pub mod mapping;
pub mod reconnect;
pub mod relay;
pub mod ring;
pub mod signal;

pub use backend::{
    AudioBackend, BackendConfig, BackendError, DeviceInfo, DeviceListener, QueueBackend, QueueStats,
};
pub use config::{
    DEFAULT_NODE_DESCRIPTION, DEFAULT_NODE_NAME, DEFAULT_QUANTUM, DEFAULT_SAMPLE_RATE, RoomIrPlan,
    SinkConfig, parse_profile, parse_renderer,
};
pub use error::{ConfigError, MapError};
pub use ipc::{
    AbSide, ControlState, DaemonState, DaemonTracking, IpcServer, PROTOCOL_VERSION, PoseState,
    TrackingSettings,
};
pub use reconnect::{LinkState, OutputMode, ReconnectMachine};
pub use relay::{RelayMeters, RelayRing, RelaySession, RelayState, Selector};
pub use ring::StereoRing;

//! CLAP shell for the ABRAS relay.
//!
//! This crate is the host-facing half of the relay: it exposes the
//! host-agnostic [`abras_relay_plugin::ShellCore`] as a CLAP plugin with one
//! stereo input and one stereo output, the four relay parameters, the
//! `abras-relay-state/1` state blob, and the daemon's reported PDC through
//! `clap.latency`.
//!
//! # Thread model
//!
//! `ShellCore` owns the live session and the process path; it is built in
//! `activate` (the only blocking call, bounded by `ShellConfig::open_timeout`)
//! and lives in the audio processor. The main thread keeps a second,
//! never-opened [`ShellCore`] as the state parser plus a lock-free parameter
//! bank and the last `list_sources` snapshot, so `clap.params`/`clap.state`
//! work before activation and while the daemon is absent.
//!
//! `process` does not allocate and does not lock: parameter events are
//! normalized with the source counts captured at activation, applied at their
//! sample offsets by splitting the block, and mirrored into the bank with
//! plain atomics.
//!
//! # Panic containment
//!
//! `clack-plugin` wraps every exported vtable entry in `catch_unwind`; this
//! crate additionally wraps its own `process` body, returns
//! [`PluginError`] on a caught panic (which `clack-plugin` turns into
//! `CLAP_PROCESS_ERROR`), and never lets an unwind reach the host.
//!
//! The crate uses `deny` rather than `forbid` for `unsafe_code` because
//! `clack_export_entry!` expands to `#[allow(unsafe_code)]` C entry points and
//! `forbid` cannot be overridden by that macro-generated `allow`.
#![deny(unsafe_code)]

mod params;
mod state;

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(any(test, debug_assertions))]
use std::sync::OnceLock;
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use abras_relay_plugin::{ParamId, ParamKind, PersistedState, ShellConfig, ShellCore};
use abras_relay_protocol::wire::Sources;

use clack_extensions::audio_ports::{
    AudioPortFlags, AudioPortInfo, AudioPortInfoWriter, AudioPortType, PluginAudioPorts,
    PluginAudioPortsImpl,
};
use clack_extensions::latency::{PluginLatency, PluginLatencyImpl};
use clack_extensions::params::{
    HostParams, ParamDisplayWriter, ParamInfo, ParamInfoFlags, ParamInfoWriter, ParamRescanFlags,
    PluginAudioProcessorParams, PluginMainThreadParams, PluginParams,
};
use clack_extensions::state::{PluginState, PluginStateImpl};
use clack_extensions::tail::{PluginTail, PluginTailImpl, TailLength};
use clack_plugin::events::event_types::ParamValueEvent;
use clack_plugin::events::io::{InputEvents, OutputEvents};
use clack_plugin::extensions::PluginExtensions;
use clack_plugin::plugin::features;
use clack_plugin::prelude::*;
use clack_plugin::process::audio::{ChannelPair, SampleType};
use clack_plugin::stream::{InputStream, OutputStream};
use clack_plugin::utils::{ClapId, Cookie};

/// How long `deactivate` waits for the worker to send the frames the host
/// already rendered into the ring. Bounded: CLAP has no result code with
/// which a shell could refuse a deactivation, so a worker that cannot send in
/// this window is closed anyway rather than blocking the host indefinitely.
const DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Poll interval while draining; the relay worker sleeps in 2 ms ticks, so a
/// healthy worker is observed on its first wake.
const DRAIN_POLL: Duration = Duration::from_millis(1);

/// The CLAP plugin type. Instances are created by the exported entry.
pub struct AbrasRelayPlugin;

/// Process-wide, thread-safe relay state: the parameter bank, the latency the
/// audio processor published for this activation, and the configuration the
/// core will be built with. Written by the audio thread and the main thread,
/// never by both at once for the same field.
pub struct ShellShared {
    config: ShellConfig,
    bank: params::ParamBank,
}

impl ShellShared {
    fn new(config: ShellConfig) -> Self {
        Self {
            config,
            bank: params::ParamBank::default(),
        }
    }

    #[must_use]
    pub fn config(&self) -> &ShellConfig {
        &self.config
    }

    #[must_use]
    pub fn bank(&self) -> &params::ParamBank {
        &self.bank
    }
}

impl<'a> PluginShared<'a> for ShellShared {}

/// The main-thread half of the plugin.
///
/// It owns a never-opened [`ShellCore`] used purely as the state parser (so
/// the schema, its fallbacks and its error type stay in one place), the last
/// `list_sources` snapshot, and the selection ids from the last state load.
pub struct ShellMainThread<'a> {
    host: HostMainThreadHandle<'a>,
    shared: &'a ShellShared,
    model: ShellCore,
    sources: Mutex<Sources>,
    fallback: Mutex<FallbackIds>,
    saved: Mutex<Option<SavedState>>,
    published: Mutex<PublishedCounts>,
}

/// A state blob waiting for the next activation, with the bank version it was
/// loaded at. Any later parameter change makes it stale.
struct SavedState {
    json: String,
    version: u32,
}

#[derive(Clone, Debug, Default)]
struct FallbackIds {
    room: Option<String>,
    head: Option<String>,
}

#[derive(Clone, Copy, Debug)]
struct PublishedCounts {
    rooms: u32,
    heads: u32,
}

impl Default for PublishedCounts {
    fn default() -> Self {
        // What `get_info` reports before any daemon contact: one legal step.
        Self { rooms: 1, heads: 1 }
    }
}

impl<'a> ShellMainThread<'a> {
    fn new(host: HostMainThreadHandle<'a>, shared: &'a ShellShared) -> Self {
        warm_sabotage_switches();
        Self {
            host,
            shared,
            model: ShellCore::new(shared.config().clone()),
            sources: Mutex::new(Sources::default()),
            fallback: Mutex::new(FallbackIds::default()),
            saved: Mutex::new(None),
            published: Mutex::new(PublishedCounts::default()),
        }
    }

    /// The state blob loaded since the last activation, if any, and only when
    /// no parameter changed after the load. Taken by the audio processor at
    /// `activate` and replayed into the live core before the session opens.
    fn take_saved_state(&self) -> Option<String> {
        let saved = lock(&self.saved).take()?;
        (self.shared.bank().version() == saved.version).then_some(saved.json)
    }

    /// Publish the live session's source list and re-read the host's
    /// parameters if the step counts changed.
    ///
    /// Called from `activate`, which CLAP guarantees runs on the main thread.
    /// The plugin is still deactivated at this point, so a full rescan
    /// (`ParamRescanFlags::ALL`, including the value range) is legal.
    fn publish_sources(&self, sources: Sources) {
        let rooms = sources.rooms.len().max(1) as u32;
        let heads = sources.heads.len().max(1) as u32;
        let rescan = {
            let mut published = lock(&self.published);
            let changed = published.rooms != rooms || published.heads != heads;
            *published = PublishedCounts { rooms, heads };
            changed
        };
        *lock(&self.sources) = sources;
        // A dev/test build carries the sabotage branch; the release build
        // compiles it out entirely, including the switch name in the message.
        #[cfg(any(test, debug_assertions))]
        if require_host_params_sabotage() {
            // Sabotage: demand the extension even when the host advertises
            // none, so "a host with no extensions still activates" goes red.
            let host_params = self
                .host
                .shared()
                .info()
                .get_extension::<HostParams>()
                .expect("ABRAS_SABOTAGE_CLAP_REQUIRE_HOST_PARAMS: host has no clap.params");
            host_params.rescan(&self.host, ParamRescanFlags::ALL);
            return;
        }
        if rescan && let Some(host_params) = self.host.shared().info().get_extension::<HostParams>()
        {
            host_params.rescan(&self.host, ParamRescanFlags::ALL);
        }
    }

    fn room_id(&self) -> Option<String> {
        let index = self.shared.bank().get(ParamId::Room) as usize;
        let sources = lock(&self.sources);
        if let Some(room) = sources.rooms.get(index) {
            return Some(room.id.clone());
        }
        drop(sources);
        lock(&self.fallback).room.clone()
    }

    fn head_id(&self) -> Option<String> {
        let index = self.shared.bank().get(ParamId::Head) as usize;
        let sources = lock(&self.sources);
        if let Some(head) = sources.heads.get(index) {
            return Some(head.id.clone());
        }
        drop(sources);
        lock(&self.fallback).head.clone()
    }

    fn state_json(&self) -> String {
        state::write_json(&PersistedState {
            room: self.room_id(),
            head: self.head_id(),
            meter: self.shared.bank().get(ParamId::Meter) != 0,
            bypass: self.shared.bank().get(ParamId::Bypass) != 0,
        })
    }

    /// Parse a host state blob with the core's own parser, then publish the
    /// values. The raw blob is kept for the next activation, where the live
    /// core re-applies the selector ids against the daemon's real source list.
    fn load_state(&self, text: &str) -> Result<(), PluginError> {
        let report = match self.model.restore(text) {
            Ok(report) => report,
            // Sabotage: swallow the parser's refusal, so a host blob the core
            // rejects is accepted and the refusal assertions go red.
            Err(_) if state_parse_sabotage() => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        let bank = self.shared.bank();
        bank.set(ParamId::Meter, u32::from(report.meter));
        bank.set(ParamId::Bypass, u32::from(report.bypass));

        {
            let sources = lock(&self.sources);
            if !sources.rooms.is_empty() {
                let index = report
                    .room
                    .as_deref()
                    .and_then(|id| sources.rooms.iter().position(|room| room.id == id))
                    .unwrap_or(0);
                bank.set(ParamId::Room, index as u32);
            }
            if !sources.heads.is_empty() {
                let index = report
                    .head
                    .as_deref()
                    .and_then(|id| sources.heads.iter().position(|head| head.id == id))
                    .unwrap_or(0);
                bank.set(ParamId::Head, index as u32);
            }
        }

        *lock(&self.fallback) = FallbackIds {
            room: report.room,
            head: report.head,
        };
        *lock(&self.saved) = Some(SavedState {
            json: text.to_owned(),
            version: self.shared.bank().version(),
        });
        Ok(())
    }
}

impl<'a> PluginMainThread<'a, ShellShared> for ShellMainThread<'a> {}

// Every sabotage switch name below exists only in a dev/test build. The
// release cdylib carries the stub functions instead, each a constant `false`,
// so no `ABRAS_SABOTAGE_CLAP_*` string is compiled into a distributed plugin.
//
// `ABRAS_SABOTAGE_CLAP_PANIC`: arm a panic inside `process` so the ABI-boundary
// containment is provable. Only an explicit `1` or `true` arms it; `0`, any
// other value, or an unset variable leaves the hook disarmed.
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_PANIC: &str = "ABRAS_SABOTAGE_CLAP_PANIC";

// Refusal-path switches. Each disables exactly one host-input guard, so
// `tests/malformed_contract.rs` can show its assertion red against the same
// bytes that are refused in a green run.
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_BAD_RATE: &str = "ABRAS_SABOTAGE_CLAP_BAD_RATE";
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_UNCLAMPED_FRAMES: &str = "ABRAS_SABOTAGE_CLAP_UNCLAMPED_FRAMES";
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_STATE_LIMITS: &str = "ABRAS_SABOTAGE_CLAP_STATE_LIMITS";
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_STATE_PARSE: &str = "ABRAS_SABOTAGE_CLAP_STATE_PARSE";
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_REQUIRE_HOST_PARAMS: &str = "ABRAS_SABOTAGE_CLAP_REQUIRE_HOST_PARAMS";
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_DESCRIPTOR: &str = "ABRAS_SABOTAGE_CLAP_DESCRIPTOR";

// Teardown switches. Read once per process, before the first activation.
//
// * `ABRAS_SABOTAGE_CLAP_ZERO_TAIL` restores the pre-fix `Finite(0)` tail.
// * `ABRAS_SABOTAGE_CLAP_NO_DRAIN` stops the worker with audio still queued.
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_ZERO_TAIL: &str = "ABRAS_SABOTAGE_CLAP_ZERO_TAIL";
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_NO_DRAIN: &str = "ABRAS_SABOTAGE_CLAP_NO_DRAIN";

/// Reader for the dev/test switches; see the VST 3 shell's `flag`. Compiled
/// only into a dev/test build, together with every switch name it reads.
#[cfg(any(test, debug_assertions))]
fn dev_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

#[cfg(any(test, debug_assertions))]
fn zero_tail_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| dev_flag(SABOTAGE_CLAP_ZERO_TAIL))
}

#[cfg(any(test, debug_assertions))]
fn no_drain_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| dev_flag(SABOTAGE_CLAP_NO_DRAIN))
}

/// `true` only for an explicit affirmative. Pure over the value so the
/// semantics stay testable without mutating the process environment shared by
/// concurrently running tests.
#[cfg(any(test, debug_assertions))]
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// One cached switch per variable. The environment is fixed for the life of the
/// process (each armed leg is its own test binary), so a process-wide cache is
/// exact; [`warm_sabotage_switches`] fills it on the main thread, before any
/// audio callback can reach the `OnceLock`.
#[cfg(any(test, debug_assertions))]
macro_rules! sabotage_switch {
    ($name:ident, $var:expr) => {
        fn $name() -> bool {
            static FLAG: OnceLock<bool> = OnceLock::new();
            *FLAG.get_or_init(|| sabotage_flag_value(std::env::var($var).ok().as_deref()))
        }
    };
}

#[cfg(any(test, debug_assertions))]
sabotage_switch!(bad_rate_sabotage, SABOTAGE_CLAP_BAD_RATE);
#[cfg(any(test, debug_assertions))]
sabotage_switch!(unclamped_frames_sabotage, SABOTAGE_CLAP_UNCLAMPED_FRAMES);
#[cfg(any(test, debug_assertions))]
sabotage_switch!(state_limits_sabotage, SABOTAGE_CLAP_STATE_LIMITS);
#[cfg(any(test, debug_assertions))]
sabotage_switch!(state_parse_sabotage, SABOTAGE_CLAP_STATE_PARSE);
#[cfg(any(test, debug_assertions))]
sabotage_switch!(
    require_host_params_sabotage,
    SABOTAGE_CLAP_REQUIRE_HOST_PARAMS
);
#[cfg(any(test, debug_assertions))]
sabotage_switch!(descriptor_sabotage, SABOTAGE_CLAP_DESCRIPTOR);

/// Read the panic switch once, before the first activation.
#[cfg(any(test, debug_assertions))]
fn clap_panic_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_value(std::env::var(SABOTAGE_CLAP_PANIC).ok().as_deref()))
}

/// Release-build stubs: no environment read, no switch name, and every switch
/// a constant `false`.
#[cfg(not(any(test, debug_assertions)))]
macro_rules! release_switch_stub {
    ($name:ident) => {
        fn $name() -> bool {
            false
        }
    };
}

#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(clap_panic_sabotage);
#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(bad_rate_sabotage);
#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(unclamped_frames_sabotage);
#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(state_limits_sabotage);
#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(state_parse_sabotage);
#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(require_host_params_sabotage);
#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(descriptor_sabotage);
#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(zero_tail_sabotage);
#[cfg(not(any(test, debug_assertions)))]
release_switch_stub!(no_drain_sabotage);

/// Force every switch through its `OnceLock` while the host main thread creates
/// the plugin, so `process` never reads the environment.
fn warm_sabotage_switches() {
    let _ = (
        clap_panic_sabotage(),
        bad_rate_sabotage(),
        unclamped_frames_sabotage(),
        state_limits_sabotage(),
        state_parse_sabotage(),
        require_host_params_sabotage(),
        descriptor_sabotage(),
        zero_tail_sabotage(),
        no_drain_sabotage(),
    );
    params::warm_sabotage_switch();
}

/// The audio-thread half: the live session plus the preallocated scratch the
/// port copy needs (the core takes separate input and output slices, so
/// in-place and mono host layouts are normalized here, never in `process`).
pub struct RelayAudioProcessor<'a> {
    core: ShellCore,
    shared: &'a ShellShared,
    sources: Sources,
    in_l: Vec<f32>,
    in_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    max_frames: usize,
    applied: [u32; 4],
    #[cfg(any(test, debug_assertions))]
    panic_on_process: bool,
    /// Frames the ring accepted since activation. `deactivate` waits for the
    /// daemon to consume this many before the worker is allowed to stop.
    drain_target: u64,
    no_drain: bool,
    zero_tail: bool,
}

impl<'a> RelayAudioProcessor<'a> {
    fn apply_event(&mut self, id: ParamId, value: f64) {
        let value = params::normalize(id, value, &self.sources);
        self.shared.bank().set(id, value);
        self.core.set_param(id, value);
        if let Some(slot) = self.applied.get_mut(param_index(id)) {
            *slot = value;
        }
    }

    fn render(&mut self, start: usize, end: usize) {
        if end <= start {
            return;
        }
        // The core catches its own panics and reports them in the process
        // report after filling this segment with dry input; the host only sees
        // the ABI values, so there is nothing to propagate here.
        let report = self.core.process(
            &self.in_l[start..end],
            &self.in_r[start..end],
            &mut self.out_l[start..end],
            &mut self.out_r[start..end],
        );
        // `pushed` is what the ring accepted (0 while bypassed or
        // disconnected); the daemon must consume that many before the worker
        // may stop.
        self.drain_target += report.pushed as u64;
    }

    /// Stop the relay worker, draining the frames the host already rendered
    /// into the ring first. Idempotent: `close_session` takes the worker, and
    /// the drain target is reset after a pass.
    ///
    /// While bypass is engaged the core discards its queue by design, so the
    /// target can never be reached; the bypass check ends the wait instead of
    /// stalling it to the deadline.
    fn teardown(&mut self) {
        let target = self.drain_target;
        if !self.no_drain {
            let deadline = Instant::now() + DRAIN_TIMEOUT;
            while self.core.sent_frames() < target {
                if self.shared.bank().get(ParamId::Bypass) != 0
                    || !self.core.status().is_live()
                    || Instant::now() >= deadline
                {
                    break;
                }
                thread::sleep(DRAIN_POLL);
            }
        }
        self.core.close_session();
        self.shared.bank().set_latency(0);
        self.drain_target = 0;
    }

    /// Copy the host's input port into the scratch pair. Handles stereo,
    /// mono (dual-mono) and in-place buffers; 64-bit ports are left silent.
    fn pull_input(&mut self, audio: &mut Audio, frames: usize) {
        self.in_l[..frames].fill(0.0);
        self.in_r[..frames].fill(0.0);

        let Some(mut pair) = audio.port_pair(0) else {
            return;
        };
        let Ok(sample_type) = pair.channels() else {
            return;
        };
        let Some(mut channels) = sample_type.into_f32() else {
            return;
        };

        let mono = channels.channel_pair_count() < 2;
        for channel in 0..2 {
            if channel == 1 && mono {
                break;
            }
            let Some(pair_channel) = channels.channel_pair(channel) else {
                continue;
            };
            let source: &[f32] = match pair_channel {
                ChannelPair::InputOutput(input, _) => input,
                ChannelPair::InputOnly(input) => input,
                ChannelPair::InPlace(buffer) => buffer,
                ChannelPair::OutputOnly(_) => continue,
            };
            let count = frames.min(source.len());
            if channel == 0 {
                self.in_l[..count].copy_from_slice(&source[..count]);
            } else {
                self.in_r[..count].copy_from_slice(&source[..count]);
            }
        }

        if mono {
            self.in_r[..frames].copy_from_slice(&self.in_l[..frames]);
        }
    }

    /// Copy the processed scratch pair into the host's output port. Returns
    /// `false` when no 32-bit output channel was written, so the caller can
    /// silence a 64-bit or missing output.
    fn push_output(&mut self, audio: &mut Audio, frames: usize) -> bool {
        let Some(mut pair) = audio.port_pair(0) else {
            return false;
        };
        let Ok(sample_type) = pair.channels() else {
            return false;
        };
        let Some(mut channels) = sample_type.into_f32() else {
            return false;
        };

        let mono = channels.channel_pair_count() < 2;
        let mut wrote = false;
        for channel in 0..2 {
            if channel == 1 && mono {
                break;
            }
            let Some(pair_channel) = channels.channel_pair(channel) else {
                continue;
            };
            let destination: &mut [f32] = match pair_channel {
                ChannelPair::InputOutput(_, output) => output,
                ChannelPair::OutputOnly(output) => output,
                ChannelPair::InPlace(buffer) => buffer,
                ChannelPair::InputOnly(_) => continue,
            };
            let count = frames.min(destination.len());
            let source = if channel == 0 {
                &self.out_l
            } else {
                &self.out_r
            };
            destination[..count].copy_from_slice(&source[..count]);
            wrote = true;
        }
        wrote
    }

    fn process_inner(
        &mut self,
        _process: Process,
        mut audio: Audio,
        events: Events,
    ) -> Result<ProcessStatus, PluginError> {
        // Dev/test only: the release build has neither the field nor the name.
        #[cfg(any(test, debug_assertions))]
        if self.panic_on_process {
            panic!("ABRAS_SABOTAGE_CLAP_PANIC");
        }

        let host_frames = audio.frames_count() as usize;
        if host_frames == 0 {
            // CLAP flush: no state changes without a block.
            return Ok(ProcessStatus::Continue);
        }
        // The scratch is sized for the negotiated maximum only. A host that
        // sends more frames gets the excess ignored; the sabotage arm drops the
        // clamp so the resulting panic proves `process` contains it.
        let frames = if unclamped_frames_sabotage() {
            host_frames
        } else {
            host_frames.min(self.max_frames)
        };

        self.pull_input(&mut audio, frames);

        // Block-start sync: a main-thread state load (or a stale automation
        // point from a previous activation) lands here before any event of
        // this block is applied.
        for (index, id) in ParamId::ALL.iter().enumerate() {
            let value = self.shared.bank().get(*id);
            if self.applied[index] != value {
                self.core.set_param(*id, value);
                self.applied[index] = value;
            }
        }

        // Parameter events are sample-accurate: split the block at each
        // event's offset and render the segment before it. Events are ordered
        // by construction; an out-of-order offset is clamped forward.
        let mut cursor = 0usize;
        let len = events.input.len();
        for index in 0..len {
            let Some(unknown) = events.input.get(index) else {
                continue;
            };
            let Some(event) = unknown.as_event::<ParamValueEvent>() else {
                continue;
            };
            let Some(id) = event.param_id().and_then(params::from_clap_id) else {
                continue;
            };
            let at = (unknown.header().time() as usize).min(frames).max(cursor);
            if at > cursor {
                self.render(cursor, at);
                cursor = at;
            }
            self.apply_event(id, event.value());
        }
        if cursor < frames {
            self.render(cursor, frames);
        }

        if !self.push_output(&mut audio, frames) {
            silence_outputs(&mut audio);
        }

        // No block-end reflection of the core's values: `ShellCore::param_value`
        // clones the selection id strings while an explicit id is pending (a
        // state restore against a daemon that never opened), which would
        // allocate on the realtime thread. The shell's normalized values are
        // what the core was given, and the bank is what the host reads.
        Ok(ProcessStatus::Continue)
    }
}

impl<'a> PluginAudioProcessor<'a, ShellShared, ShellMainThread<'a>> for RelayAudioProcessor<'a> {
    fn activate(
        host: HostAudioProcessorHandle<'a>,
        main_thread: &ShellMainThread<'a>,
        shared: &'a ShellShared,
        audio_config: PluginAudioConfiguration,
    ) -> Result<Self, PluginError> {
        let rate = audio_config.sample_rate.round();
        if !bad_rate_sabotage() && (!rate.is_finite() || rate < 1.0 || rate > f64::from(u32::MAX)) {
            return Err(PluginError::Message("invalid host sample rate"));
        }
        let max_frames = audio_config.max_frames_count.max(1);

        let mut core = ShellCore::new(shared.config().clone());
        match main_thread.take_saved_state() {
            Some(text) => {
                // The selector ids are replayed before the session opens, so
                // the core resolves them against the daemon's list during the
                // handshake (design §3.2 rule 7).
                let _ = core.restore(&text);
            }
            None => {
                for id in ParamId::ALL {
                    core.set_param(id, shared.bank().get(id));
                }
            }
        }

        core.open_session(rate as u32, max_frames);

        let sources = core.sources();
        let applied = ParamId::ALL.map(|id| core.param_value(id));
        for (index, id) in ParamId::ALL.iter().enumerate() {
            shared.bank().set(*id, applied[index]);
        }
        shared.bank().set_latency(core.latency_frames());
        main_thread.publish_sources(sources.clone());

        // The host may ignore the callback request, but the rescan above only
        // depends on `publish_sources` having run while deactivated.
        let _ = host;

        let frames = max_frames as usize;
        Ok(Self {
            core,
            shared,
            sources,
            in_l: vec![0.0; frames],
            in_r: vec![0.0; frames],
            out_l: vec![0.0; frames],
            out_r: vec![0.0; frames],
            max_frames: frames,
            applied,
            #[cfg(any(test, debug_assertions))]
            panic_on_process: clap_panic_sabotage(),
            drain_target: 0,
            no_drain: no_drain_sabotage(),
            zero_tail: zero_tail_sabotage(),
        })
    }

    /// Containment at the shell boundary.
    ///
    /// clack's `PluginWrapper::handle` already runs every exported vtable entry
    /// through its own `catch_unwind` (`handle_panic` in `wrapper.rs`), so this
    /// catch is defense in depth and is *not* independently observable through
    /// the vtable: a panic that bypasses it is still contained by clack and
    /// surfaces as `CLAP_PROCESS_ERROR`.
    fn process(
        &mut self,
        process: Process,
        audio: Audio,
        events: Events,
    ) -> Result<ProcessStatus, PluginError> {
        match catch_unwind(AssertUnwindSafe(|| {
            self.process_inner(process, audio, events)
        })) {
            Ok(result) => result,
            Err(_) => Err(PluginError::Message("abras relay process panicked")),
        }
    }

    fn deactivate(mut self, _main_thread: &ShellMainThread<'a>) {
        self.teardown();
    }
}

impl<'a> Drop for RelayAudioProcessor<'a> {
    /// Backstop for an ABI path that drops the processor without calling
    /// `deactivate` (the CLAP destroy entry point does deactivate first, and
    /// `ShellCore` has its own `Drop`); `close_session` is idempotent, so the
    /// normal deactivate path runs this second pass as a no-op.
    fn drop(&mut self) {
        self.teardown();
    }
}

impl<'a> PluginAudioProcessorParams for RelayAudioProcessor<'a> {
    fn flush(&mut self, input_parameter_changes: &InputEvents, _output: &mut OutputEvents) {
        for event in input_parameter_changes {
            let Some(event) = event.as_event::<ParamValueEvent>() else {
                continue;
            };
            let Some(id) = event.param_id().and_then(params::from_clap_id) else {
                continue;
            };
            self.apply_event(id, event.value());
        }
    }
}

impl<'a> PluginTailImpl for RelayAudioProcessor<'a> {
    fn get(&self) -> TailLength {
        if self.zero_tail {
            return TailLength::Finite(0);
        }
        // After the host stops feeding input, the PDC delay line still holds
        // exactly `latency_frames` samples of the dry mix; a host that honours
        // this tail renders them instead of truncating the end of the take.
        TailLength::Finite(self.core.latency_frames())
    }
}

impl<'a> PluginAudioPortsImpl for ShellMainThread<'a> {
    fn count(&self, _is_input: bool) -> u32 {
        1
    }

    fn get(&self, index: u32, is_input: bool, writer: &mut AudioPortInfoWriter) {
        if index != 0 {
            return;
        }
        writer.set(&AudioPortInfo {
            id: ClapId::new(0),
            name: if is_input { b"Input" } else { b"Output" },
            channel_count: 2,
            flags: AudioPortFlags::IS_MAIN,
            port_type: Some(AudioPortType::STEREO),
            in_place_pair: Some(ClapId::new(0)),
        });
    }
}

impl<'a> PluginMainThreadParams for ShellMainThread<'a> {
    fn count(&self) -> u32 {
        params::PARAM_COUNT
    }

    fn get_info(&self, param_index: u32, info: &mut ParamInfoWriter) {
        let Some(id) = params::from_index(param_index) else {
            return;
        };
        let sources = lock(&self.sources);
        let desc = params::descriptor(id, &sources, self.shared.bank().get(id));
        let (min_value, max_value, default_value) = params::value_range(id, &sources);

        let mut flags = ParamInfoFlags::IS_AUTOMATABLE
            | ParamInfoFlags::REQUIRES_PROCESS
            | ParamInfoFlags::IS_STEPPED;
        if id == ParamId::Bypass {
            flags |= ParamInfoFlags::IS_BYPASS;
        }
        if desc.kind == ParamKind::Stepped {
            flags |= ParamInfoFlags::IS_ENUM;
        }

        info.set(&ParamInfo {
            id: params::clap_id(id),
            flags,
            cookie: Cookie::empty(),
            name: id.name().as_bytes(),
            module: b"",
            min_value,
            max_value,
            default_value,
        });
    }

    fn get_value(&self, param_id: ClapId) -> Option<f64> {
        params::from_clap_id(param_id).map(|id| params::plain_value(self.shared.bank().get(id)))
    }

    fn value_to_text(
        &self,
        param_id: ClapId,
        value: f64,
        writer: &mut ParamDisplayWriter,
    ) -> std::fmt::Result {
        let Some(id) = params::from_clap_id(param_id) else {
            return Err(std::fmt::Error);
        };
        match id {
            ParamId::Room | ParamId::Head => {
                let sources = lock(&self.sources);
                let index = params::normalize(id, value, &sources);
                let label = params::stepped_label(id, &sources, index).unwrap_or("(none)");
                write!(writer, "{label}")
            }
            ParamId::Meter | ParamId::Bypass => {
                let on = params::normalize(id, value, &Sources::default()) != 0;
                write!(writer, "{}", if on { "On" } else { "Off" })
            }
        }
    }

    fn text_to_value(&self, param_id: ClapId, text: &std::ffi::CStr) -> Option<f64> {
        let id = params::from_clap_id(param_id)?;
        let text = text.to_str().ok()?;
        match id {
            ParamId::Meter | ParamId::Bypass => {
                params::parse_bool(text).map(|on| f64::from(u32::from(on)))
            }
            ParamId::Room | ParamId::Head => {
                let sources = lock(&self.sources);
                params::resolve_stepped(id, &sources, text).map(f64::from)
            }
        }
    }

    fn flush(&self, input_parameter_changes: &InputEvents, _output: &mut OutputEvents) {
        let sources = lock(&self.sources);
        for event in input_parameter_changes {
            let Some(event) = event.as_event::<ParamValueEvent>() else {
                continue;
            };
            let Some(id) = event.param_id().and_then(params::from_clap_id) else {
                continue;
            };
            let value = params::normalize(id, event.value(), &sources);
            self.shared.bank().set(id, value);
        }
    }
}

impl<'a> PluginStateImpl for ShellMainThread<'a> {
    fn save(&self, output: &mut OutputStream) -> Result<(), PluginError> {
        let json = self.state_json();
        output.write_all(json.as_bytes())?;
        Ok(())
    }

    fn load(&self, input: &mut InputStream) -> Result<(), PluginError> {
        let mut data = Vec::new();
        let mut limited = input.take((state::MAX_STATE_BYTES + 1) as u64);
        limited.read_to_end(&mut data)?;
        if state_limits_sabotage() {
            // Sabotage: read the blob lossily and skip the size gate, so the
            // malformed-blob refusals in `malformed_contract.rs` go red.
            let text = String::from_utf8_lossy(&data);
            return self.load_state(&text);
        }
        if data.len() > state::MAX_STATE_BYTES {
            return Err(PluginError::Message("relay state exceeds 64 KiB"));
        }
        let text = std::str::from_utf8(&data)
            .map_err(|_| PluginError::Message("relay state is not UTF-8"))?;
        self.load_state(text)
    }
}

impl<'a> PluginLatencyImpl for ShellMainThread<'a> {
    fn get(&self) -> u32 {
        self.shared.bank().latency()
    }
}

impl Plugin for AbrasRelayPlugin {
    type AudioProcessor<'a> = RelayAudioProcessor<'a>;
    type Shared<'a> = ShellShared;
    type MainThread<'a> = ShellMainThread<'a>;

    fn declare_extensions(
        builder: &mut PluginExtensions<Self>,
        _shared: Option<&Self::Shared<'_>>,
    ) {
        builder.register::<PluginAudioPorts>();
        builder.register::<PluginParams>();
        builder.register::<PluginState>();
        builder.register::<PluginLatency>();
        builder.register::<PluginTail>();
    }
}

#[cfg(test)]
mod tests {
    use super::sabotage_flag_value;

    /// The audited defect this replaced: any present value (`=0` included)
    /// armed the panic. Only the two explicit affirmatives may arm it, so a
    /// gate matrix that exports every switch as `0` cannot perturb a green run.
    #[test]
    fn clap_panic_sabotage_requires_an_explicit_affirmative() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("2"),
        ] {
            assert!(
                !sabotage_flag_value(value),
                "{value:?} must leave the panic hook disarmed"
            );
        }
        for value in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_value(value),
                "{value:?} must arm the panic hook"
            );
        }
    }
}

impl DefaultPluginFactory for AbrasRelayPlugin {
    fn get_descriptor() -> PluginDescriptor {
        // Sabotage: advertise a foreign identity so the exported-surface
        // assertions in `malformed_contract.rs` go red.
        let (id, name, version) = if descriptor_sabotage() {
            (
                "com.example.not-abras-relay",
                "Not ABRAS Relay",
                "0.0.0-sabotage",
            )
        } else {
            ("com.abras.relay", "ABRAS Relay", env!("CARGO_PKG_VERSION"))
        };
        PluginDescriptor::new(id, name)
            .with_vendor("ABRAS")
            .with_version(version)
            .with_description("ABRAS binaural renderer relay (stereo insert)")
            .with_features([features::AUDIO_EFFECT, features::STEREO])
    }

    fn new_shared(_host: HostSharedHandle<'_>) -> Result<Self::Shared<'_>, PluginError> {
        Ok(ShellShared::new(ShellConfig::from_env()))
    }

    fn new_main_thread<'a>(
        host: HostMainThreadHandle<'a>,
        shared: &'a Self::Shared<'a>,
    ) -> Result<Self::MainThread<'a>, PluginError> {
        Ok(ShellMainThread::new(host, shared))
    }
}

clack_export_entry!(SinglePluginEntry<AbrasRelayPlugin>);

/// Index of a parameter in [`ParamId::ALL`], used for the processor's applied
/// shadow.
fn param_index(id: ParamId) -> usize {
    ParamId::ALL
        .iter()
        .position(|candidate| *candidate == id)
        .expect("every ParamId is in ParamId::ALL")
}

/// Lock a main-thread mutex, recovering from a poisoned guard: every guarded
/// value here is a plain assignment, so the data is still coherent.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Fill every output channel with silence, for 32-bit and 64-bit ports.
fn silence_outputs(audio: &mut Audio) {
    for mut port in audio.output_ports() {
        let Ok(sample_type) = port.channels() else {
            continue;
        };
        match sample_type {
            SampleType::F32(mut channels) => {
                for channel in channels.iter_mut() {
                    channel.fill(0.0);
                }
            }
            SampleType::F64(mut channels) => {
                for channel in channels.iter_mut() {
                    channel.fill(0.0);
                }
            }
            SampleType::Both(mut channels32, mut channels64) => {
                for channel in channels32.iter_mut() {
                    channel.fill(0.0);
                }
                for channel in channels64.iter_mut() {
                    channel.fill(0.0);
                }
            }
        }
    }
}

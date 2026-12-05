//! The VST 3 audio component: bus layout, activation, the relay session and
//! the realtime `process` callback.
//!
//! # Threading
//!
//! VST 3 calls `process` on the realtime thread only between `setActive(true)`
//! and `setActive(false)`. `setupProcessing` and `setActive` are lifecycle
//! calls the host serialises against processing, and they are the only places
//! on the host thread that borrow `&mut ShellCore`. `setState`/`getState` are
//! legal at any time, including while the processor is active (preset save and
//! load during playback), so they never touch the live core: the component
//! keeps a never-opened `ShellCore` as the state parser, a lock-free
//! [`ParamBank`] for the host-visible values, and the last `list_sources`
//! snapshot — the same split the CLAP shell uses. The audio thread syncs the
//! bank into the live core at the start of every block (and on a bufferless
//! flush), so a preset load during playback lands on the next block, and the
//! selector ids are replayed into a fresh session at `setupProcessing`.
//!
//! The core lives in an `UnsafeCell` because the COM interface hands us
//! `&self` while `ShellCore::process` needs `&mut self`; only the audio thread
//! and the serialised lifecycle calls borrow it, and there is no lock or
//! allocation on the audio path.

use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use abras_relay_plugin::{ParamId, PersistedState, ShellConfig, ShellCore, StateError, Status};
use abras_relay_protocol::wire::Sources;
use vst3::{Class, ComRef, Steinberg::Vst::*, Steinberg::*};

use crate::bank::ParamBank;
use crate::bridge;
use crate::stream;
use crate::{flag, guard};

/// Upper bound on parameter-change points folded into one block. A host that
/// sends more than this in a single block is pathological; the overflow is
/// applied at the start of the block instead of sample-accurately.
const MAX_PARAM_EVENTS: usize = 128;

/// Stack chunk used when an input channel is silent or absent.
const ZERO_BLOCK: usize = 4096;

/// Upper bound on the deactivation drain. The worker sends its ring in 2 ms
/// ticks, so this normally elapses only when the daemon has stalled; the
/// deactivation then reports `kResultFalse` (refuse) instead of the queued
/// audio vanishing silently.
const DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Poll interval used while waiting for `sent_frames` to catch the target.
const DRAIN_POLL: Duration = Duration::from_millis(1);

#[derive(Clone, Copy)]
struct ParamEvent {
    offset: u32,
    param: ParamId,
    value: u32,
}

/// Index of a parameter in [`ParamId::ALL`], the bank's slot order.
fn param_index(id: ParamId) -> usize {
    match id {
        ParamId::Room => 0,
        ParamId::Head => 1,
        ParamId::Meter => 2,
        ParamId::Bypass => 3,
    }
}

/// A state blob waiting for the next activation, with the bank version it was
/// loaded at. Any later parameter change makes it stale.
struct SavedState {
    json: String,
    version: u32,
}

/// Selector ids from the last state load, used by `getState` when the source
/// list is unknown (before the first daemon contact) or an index is out of
/// range.
#[derive(Clone, Debug, Default)]
struct FallbackIds {
    room: Option<String>,
    head: Option<String>,
}

/// Main-thread-only state for `setState`/`getState`. Locked exclusively from
/// the host thread; the audio thread never takes this lock.
struct StateUi {
    /// A never-opened core used purely as the schema parser, so the fallbacks
    /// and the error type stay in one place.
    model: ShellCore,
    /// The last `list_sources` snapshot, published at activation.
    sources: Sources,
    fallback: FallbackIds,
    saved: Option<SavedState>,
}

pub(crate) struct Processor {
    /// The live session. Borrowed `&mut` only by the audio thread and the
    /// serialised lifecycle calls (`setupProcessing`, `setActive`).
    core: UnsafeCell<ShellCore>,
    /// Host-visible values; the audio thread publishes every applied change.
    bank: ParamBank,
    ui: Mutex<StateUi>,
    /// What the live core currently has, per parameter, so the block-start
    /// sync only writes real changes. Written from the audio thread and, while
    /// inactive, from the lifecycle calls.
    applied: [AtomicU32; 4],
    /// Frozen for the activation in `setupProcessing`; VST 3 forbids a latency
    /// change while the processor is active, so `process` never writes it.
    latency: AtomicU32,
    /// Frames accepted into the ring that the daemon still owes delivery for.
    /// Grown by `process` on every accepted chunk, restarted from
    /// `sent_frames` when bypass discards the queue, and reset at activation.
    /// Deactivation waits until `sent_frames` reaches it.
    drain_target: AtomicU64,
    /// True once `process` has run at least once. Only written under the F1
    /// sabotage leg, where it makes the pre-fix dependency observable.
    process_seen: AtomicBool,
    active: AtomicBool,
    /// The last valid `setupProcessing` arguments. Kept so a host may
    /// deactivate and re-activate without repeating the setup call: the SDK
    /// marks setup `[UI-thread & (Initialized | Connected)]` and `setActive`
    /// `[UI-thread & Setup Done]`, so setup is done once per component.
    setup_rate: AtomicU32,
    setup_block: AtomicU32,
    /// True while the live core owns a worker. `setupProcessing` opens the
    /// session and `teardown` closes it; `setActive(1)` reopens it after a
    /// teardown so a reactivated plugin is not a silent dry monitor.
    session_open: AtomicBool,
    /// Test-only `ABRAS_SABOTAGE_VST3_*` legs: [`crate::flag`] is a
    /// constant-false stub in a release build, so every one of these is `false`
    /// in the shipped plugin.
    sabotage_latency: bool,
    sabotage_params: bool,
    sabotage_panic: bool,
    sabotage_no_catch: bool,
    sabotage_dry: bool,
    sabotage_alias: bool,
    sabotage_flush_params: bool,
    sabotage_no_drain: bool,
    sabotage_no_teardown: bool,
    sabotage_zero_tail: bool,
    sabotage_bad_rate: bool,
    sabotage_sample64: bool,
    sabotage_bus_abi: bool,
    sabotage_no_reopen: bool,
    sabotage_setup_active: bool,
}

impl Class for Processor {
    type Interfaces = (IComponent, IAudioProcessor, IProcessContextRequirements);
}

impl Processor {
    pub(crate) fn new() -> Self {
        Self::with_config(ShellConfig::from_env())
    }

    pub(crate) fn with_config(config: ShellConfig) -> Self {
        Self {
            core: UnsafeCell::new(ShellCore::new(config.clone())),
            bank: ParamBank::default(),
            ui: Mutex::new(StateUi {
                model: ShellCore::new(config),
                sources: Sources::default(),
                fallback: FallbackIds::default(),
                saved: None,
            }),
            applied: [
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(1),
                AtomicU32::new(0),
            ],
            latency: AtomicU32::new(0),
            drain_target: AtomicU64::new(0),
            process_seen: AtomicBool::new(false),
            active: AtomicBool::new(false),
            setup_rate: AtomicU32::new(0),
            setup_block: AtomicU32::new(0),
            session_open: AtomicBool::new(false),
            sabotage_latency: flag("ABRAS_SABOTAGE_VST3_LATENCY"),
            sabotage_params: flag("ABRAS_SABOTAGE_VST3_PARAM"),
            sabotage_panic: flag("ABRAS_SABOTAGE_VST3_PANIC"),
            sabotage_no_catch: flag("ABRAS_SABOTAGE_VST3_NO_CATCH"),
            sabotage_dry: flag("ABRAS_SABOTAGE_VST3_DRY"),
            sabotage_alias: flag("ABRAS_SABOTAGE_VST3_ALIAS"),
            sabotage_flush_params: flag("ABRAS_SABOTAGE_VST3_FLUSH_PARAMS"),
            sabotage_no_drain: flag("ABRAS_SABOTAGE_VST3_NO_DRAIN"),
            sabotage_no_teardown: flag("ABRAS_SABOTAGE_VST3_NO_TEARDOWN"),
            sabotage_zero_tail: flag("ABRAS_SABOTAGE_VST3_ZERO_TAIL"),
            sabotage_bad_rate: flag("ABRAS_SABOTAGE_VST3_BAD_RATE"),
            sabotage_sample64: flag("ABRAS_SABOTAGE_VST3_SAMPLE64"),
            sabotage_bus_abi: flag("ABRAS_SABOTAGE_VST3_BUS_ABI"),
            sabotage_no_reopen: flag("ABRAS_SABOTAGE_VST3_NO_REOPEN"),
            sabotage_setup_active: flag("ABRAS_SABOTAGE_VST3_SETUP_ACTIVE"),
        }
    }

    // `UnsafeCell` is the point: the COM ABI hands out `&self` while the core
    // needs `&mut` on the setup/process paths. The VST 3 lifecycle serialises
    // the `&mut` callers (module docs), so no two borrows coexist; the state
    // path never calls this.
    #[allow(clippy::mut_from_ref)]
    fn core_mut(&self) -> &mut ShellCore {
        // Safety: the VST 3 lifecycle serialises the `&mut` callers
        // (`setupProcessing`, `setActive`, `process`); see the module docs.
        // The host-thread state path uses the bank and parser instead.
        unsafe { &mut *self.core.get() }
    }

    fn core_ref(&self) -> &ShellCore {
        // Safety: used only by the F1 sabotage leg, which first checks that
        // `process` has not run; the production state path never gets here.
        unsafe { &*self.core.get() }
    }

    fn lock_ui(&self) -> MutexGuard<'_, StateUi> {
        self.ui
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Take the pending host blob, but only if no parameter changed after it
    /// was loaded. Called before a session opens, where the raw blob is
    /// replayed into the live core and its ids resolve against the daemon's
    /// list during the handshake.
    fn take_saved_state(&self) -> Option<String> {
        let mut ui = self.lock_ui();
        let saved = ui.saved.take()?;
        (self.bank.version() == saved.version).then_some(saved.json)
    }

    /// Replay the host state into the live core. Only called while the
    /// processor is inactive (no `process` can be running).
    fn replay_into(&self, core: &mut ShellCore) {
        match self.take_saved_state() {
            Some(text) => {
                // The selector ids are replayed before the session opens, so
                // the core resolves them against the daemon's list during the
                // handshake.
                let _ = core.restore(&text);
            }
            None => {
                for id in ParamId::ALL {
                    core.set_param(id, self.bank.get(id));
                }
            }
        }
    }

    /// Publish what the live core actually holds and the source list it was
    /// opened against, so `getState` can map selector indices back to ids.
    fn publish_from(&self, core: &ShellCore) {
        let values = ParamId::ALL.map(|id| core.param_value(id));
        for (index, id) in ParamId::ALL.iter().enumerate() {
            self.bank.set(*id, values[index]);
            self.applied[index].store(values[index], Ordering::Release);
        }
        self.lock_ui().sources = core.sources();
    }

    /// The component state blob, built from the host-visible bank and the
    /// published source snapshot. Never reads the live core.
    fn host_state_json(&self) -> String {
        let ui = self.lock_ui();
        let room = ui
            .sources
            .rooms
            .get(self.bank.get(ParamId::Room) as usize)
            .map(|room| room.id.clone())
            .or_else(|| ui.fallback.room.clone());
        let head = ui
            .sources
            .heads
            .get(self.bank.get(ParamId::Head) as usize)
            .map(|head| head.id.clone())
            .or_else(|| ui.fallback.head.clone());
        crate::state::write_json(&PersistedState {
            room,
            head,
            meter: self.bank.get(ParamId::Meter) != 0,
            bypass: self.bank.get(ParamId::Bypass) != 0,
        })
    }

    /// Parse a host state blob with the core's own parser, then publish the
    /// values into the bank. The audio thread applies them at the next block
    /// start; the raw blob is kept for the next activation, where the live
    /// core re-applies the selector ids against the daemon's real list.
    fn load_state(&self, text: &str) -> Result<(), StateError> {
        let mut ui = self.lock_ui();
        let report = ui.model.restore(text)?;
        self.bank.set(ParamId::Meter, u32::from(report.meter));
        self.bank.set(ParamId::Bypass, u32::from(report.bypass));

        if !ui.sources.rooms.is_empty() {
            let index = report
                .room
                .as_deref()
                .and_then(|id| ui.sources.rooms.iter().position(|room| room.id == id))
                .unwrap_or(0);
            self.bank.set(ParamId::Room, index as u32);
        }
        if !ui.sources.heads.is_empty() {
            let index = report
                .head
                .as_deref()
                .and_then(|id| ui.sources.heads.iter().position(|head| head.id == id))
                .unwrap_or(0);
            self.bank.set(ParamId::Head, index as u32);
        }

        ui.fallback = FallbackIds {
            room: report.room,
            head: report.head,
        };
        ui.saved = Some(SavedState {
            json: text.to_owned(),
            version: self.bank.version(),
        });
        Ok(())
    }

    /// Apply one parameter change to the live core, the bank and the sync
    /// baseline. Realtime-safe.
    fn apply_event(&self, core: &mut ShellCore, param: ParamId, value: u32) {
        if param == ParamId::Bypass && value != 0 {
            // Bypass entry discards the queue (worker side), so the drain
            // target restarts from what the daemon has already been sent.
            self.drain_target
                .store(core.sent_frames(), Ordering::Release);
        }
        core.set_param(param, value);
        self.bank.set(param, value);
        self.applied[param_index(param)].store(value, Ordering::Release);
    }

    /// Push the bank into the live core where it diverged; called at every
    /// block start (and before a bufferless flush applies its events).
    fn sync_block_start(&self, core: &mut ShellCore) {
        for (index, id) in ParamId::ALL.iter().enumerate() {
            let value = self.bank.get(*id);
            if self.applied[index].load(Ordering::Acquire) != value {
                if *id == ParamId::Bypass && value != 0 {
                    // Same bypass-entry reset as `apply_event`.
                    self.drain_target
                        .store(core.sent_frames(), Ordering::Release);
                }
                core.set_param(*id, value);
                self.applied[index].store(value, Ordering::Release);
            }
        }
    }

    /// Drain the audio the host already rendered, then stop the worker.
    ///
    /// Idempotent with [`Self::terminate`] and [`Drop`]: every teardown path
    /// calls it, and a second call finds an empty target and a closed session.
    /// Returns `kResultOk` when every accepted frame reached the daemon and
    /// `kResultFalse` when the drain bound elapsed first, so a stalled daemon
    /// is a visible refusal rather than silent audio loss.
    fn teardown(&self) -> tresult {
        self.active.store(false, Ordering::Release);
        if self.sabotage_no_teardown {
            // Pre-fix behaviour: terminate/drop leave the worker and the
            // daemon session running.
            return kResultOk;
        }
        let core = self.core_mut();
        let target = self.drain_target.load(Ordering::Acquire);
        let mut drained = true;
        if !self.sabotage_no_drain {
            // Pre-fix deactivation went straight to `close_session`, which
            // stops the worker with the ring still full.
            let deadline = Instant::now() + DRAIN_TIMEOUT;
            while core.sent_frames() < target {
                if core.status() != Status::Live || Instant::now() >= deadline {
                    drained = false;
                    break;
                }
                thread::sleep(DRAIN_POLL);
            }
        }
        core.close_session();
        self.session_open.store(false, Ordering::Release);
        self.drain_target.store(0, Ordering::Release);
        if drained { kResultOk } else { kResultFalse }
    }
}

impl Drop for Processor {
    fn drop(&mut self) {
        // A host is supposed to deactivate and terminate, but one that just
        // releases the component must not leak the worker thread or the
        // daemon session. Same idempotent teardown, panic-contained.
        let _ = guard(kResultFalse, || self.teardown());
    }
}

impl IPluginBaseTrait for Processor {
    unsafe fn initialize(&self, _context: *mut FUnknown) -> tresult {
        kResultOk
    }

    unsafe fn terminate(&self) -> tresult {
        // The host's teardown call. It must release the worker and the daemon
        // session even when the host never called `setActive(0)`; the teardown
        // drains first and is idempotent with a later `Drop`.
        guard(kResultFalse, || self.teardown())
    }
}

impl IComponentTrait for Processor {
    unsafe fn getControllerClassId(&self, class_id: *mut TUID) -> tresult {
        if class_id.is_null() {
            return kInvalidArgument;
        }
        // SAFETY: `class_id` is non-null and points to a writable TUID.
        unsafe { *class_id = crate::CONTROLLER_CID };
        kResultOk
    }

    unsafe fn setIoMode(&self, _mode: IoMode) -> tresult {
        kResultOk
    }

    unsafe fn getBusCount(&self, media_type: MediaType, dir: BusDirection) -> int32 {
        if self.sabotage_bus_abi {
            // Pre-fix leg: the ABI answered one bus per query, ignoring the
            // media type and direction (a host then listed a phantom bus).
            return 1;
        }
        if media_type as MediaTypes != MediaTypes_::kAudio {
            return 0;
        }
        if dir as BusDirections == BusDirections_::kInput
            || dir as BusDirections == BusDirections_::kOutput
        {
            1
        } else {
            0
        }
    }

    unsafe fn getBusInfo(
        &self,
        media_type: MediaType,
        dir: BusDirection,
        index: int32,
        bus: *mut BusInfo,
    ) -> tresult {
        let direction = dir as BusDirections;
        if bus.is_null()
            || index != 0
            || media_type as MediaTypes != MediaTypes_::kAudio
            || (direction != BusDirections_::kInput && direction != BusDirections_::kOutput)
        {
            // Validate every field before touching the host's struct: an
            // invalid direction must leave `BusInfo` exactly as the host
            // supplied it.
            return kInvalidArgument;
        }
        // SAFETY: `bus` is non-null (checked above) and points to a writable
        // BusInfo owned by the host for this call.
        let bus = unsafe { &mut *bus };
        bus.mediaType = MediaTypes_::kAudio as MediaType;
        bus.direction = direction as BusDirection;
        bus.channelCount = 2;
        bus.busType = BusTypes_::kMain as BusType;
        bus.flags = BusInfo_::BusFlags_::kDefaultActive as uint32;
        let name = if direction == BusDirections_::kInput {
            "Input"
        } else {
            "Output"
        };
        stream::copy_wstring(name, &mut bus.name);
        kResultOk
    }

    unsafe fn getRoutingInfo(
        &self,
        _in_info: *mut RoutingInfo,
        _out_info: *mut RoutingInfo,
    ) -> tresult {
        kNotImplemented
    }

    unsafe fn activateBus(
        &self,
        media_type: MediaType,
        dir: BusDirection,
        index: int32,
        _state: TBool,
    ) -> tresult {
        let direction = dir as BusDirections;
        if media_type as MediaTypes != MediaTypes_::kAudio
            || index != 0
            || (direction != BusDirections_::kInput && direction != BusDirections_::kOutput)
        {
            // Only the bus `getBusCount`/`getBusInfo` enumerate can be
            // activated; anything else is a host error, not a silent success.
            return kInvalidArgument;
        }
        kResultOk
    }

    unsafe fn setActive(&self, state: TBool) -> tresult {
        guard(kResultFalse, || {
            if state != 0 {
                // A state load may have arrived between `setupProcessing` and
                // activation; replay it before the first process call. The
                // guard keeps a redundant `setActive(true)` from borrowing the
                // core while `process` owns it.
                if !self.active.load(Ordering::Acquire) {
                    let core = self.core_mut();
                    self.replay_into(core);
                    // A host may re-activate without repeating `setupProcessing`
                    // (setup is `[Setup Done]` once per component, not once per
                    // activation). Deactivation closed the session, so reopen it
                    // with the last setup; otherwise the plugin would stay a dry
                    // monitor and the daemon would receive nothing.
                    let rate = self.setup_rate.load(Ordering::Acquire);
                    if rate != 0
                        && !self.session_open.load(Ordering::Acquire)
                        && !self.sabotage_no_reopen
                    {
                        let block = self.setup_block.load(Ordering::Acquire);
                        let report = core.open_session(rate, block);
                        self.latency.store(report.latency_frames, Ordering::Release);
                        self.drain_target.store(0, Ordering::Release);
                        self.session_open.store(true, Ordering::Release);
                    }
                    self.publish_from(core);
                    self.active.store(true, Ordering::Release);
                }
            } else {
                // Stop accepting process calls, drain what the host already
                // rendered, then join the worker. `kResultFalse` means the
                // drain bound elapsed and audio was refused.
                return self.teardown();
            }
            kResultOk
        })
    }

    unsafe fn setState(&self, state: *mut IBStream) -> tresult {
        guard(kResultFalse, || {
            if state.is_null() {
                return kInvalidArgument;
            }
            if self.sabotage_alias && self.process_seen.load(Ordering::Acquire) {
                // F1 sabotage leg: report the pre-fix dependency instead of
                // aliasing the live core from the host thread.
                return kResultFalse;
            }
            // SAFETY: `state` is non-null and the host guarantees a live
            // IBStream for the duration of this call.
            let Some(json) = (unsafe { stream::read_stream_string(state) }) else {
                return kResultFalse;
            };
            if json.len() > crate::state::MAX_STATE_BYTES {
                return kResultFalse;
            }
            if self.sabotage_alias {
                // The pre-fix path: the host thread mutates the live core,
                // which is the aliasing the split removes.
                return if self.core_mut().restore(&json).is_ok() {
                    kResultOk
                } else {
                    kResultFalse
                };
            }
            match self.load_state(&json) {
                Ok(()) => kResultOk,
                Err(_) => kResultFalse,
            }
        })
    }

    unsafe fn getState(&self, state: *mut IBStream) -> tresult {
        guard(kResultFalse, || {
            if state.is_null() {
                return kInvalidArgument;
            }
            let json = if self.sabotage_alias {
                if self.process_seen.load(Ordering::Acquire) {
                    // F1 sabotage leg: see `setState`.
                    return kResultFalse;
                }
                // The pre-fix path: a shared borrow of the live core.
                self.core_ref().state_json()
            } else {
                self.host_state_json()
            };
            // SAFETY: `state` is non-null and the host guarantees a live
            // IBStream for the duration of this call.
            if unsafe { stream::write_stream(state, json.as_bytes()) } {
                kResultOk
            } else {
                kResultFalse
            }
        })
    }
}

impl IAudioProcessorTrait for Processor {
    unsafe fn setBusArrangements(
        &self,
        inputs: *mut SpeakerArrangement,
        num_ins: int32,
        outputs: *mut SpeakerArrangement,
        num_outs: int32,
    ) -> tresult {
        if inputs.is_null() || outputs.is_null() || num_ins != 1 || num_outs != 1 {
            return kResultFalse;
        }
        // SAFETY: both pointers were checked non-null above and point to the
        // host's speaker arrangements.
        let (inputs, outputs) = unsafe { (*inputs, *outputs) };
        if inputs != SpeakerArr::kStereo || outputs != SpeakerArr::kStereo {
            return kResultFalse;
        }
        kResultTrue
    }

    unsafe fn getBusArrangement(
        &self,
        dir: BusDirection,
        index: int32,
        arr: *mut SpeakerArrangement,
    ) -> tresult {
        if arr.is_null() || index != 0 {
            return kInvalidArgument;
        }
        if dir as BusDirections == BusDirections_::kInput
            || dir as BusDirections == BusDirections_::kOutput
        {
            // SAFETY: `arr` is non-null (checked above) and writable.
            unsafe { *arr = SpeakerArr::kStereo };
            kResultOk
        } else {
            kInvalidArgument
        }
    }

    unsafe fn canProcessSampleSize(&self, symbolic_sample_size: int32) -> tresult {
        match symbolic_sample_size as SymbolicSampleSizes {
            SymbolicSampleSizes_::kSample32 => kResultOk,
            SymbolicSampleSizes_::kSample64 => {
                if self.sabotage_sample64 {
                    // Pre-fix leg: 64-bit blocks were advertised but the
                    // process path only ever reads f32 pointers.
                    return kResultOk;
                }
                kNotImplemented
            }
            _ => kInvalidArgument,
        }
    }

    unsafe fn getLatencySamples(&self) -> uint32 {
        let base = self.latency.load(Ordering::Acquire);
        if self.sabotage_latency {
            base.saturating_add(1)
        } else {
            base
        }
    }

    unsafe fn setupProcessing(&self, setup: *mut ProcessSetup) -> tresult {
        guard(kResultFalse, || {
            if setup.is_null() {
                return kInvalidArgument;
            }
            // The SDK calls `setupProcessing` in the disabled state
            // (`[UI-thread & (Initialized | Connected)]`). Serving one while
            // active would borrow the core against a running `process`, so the
            // call is refused; the host must deactivate first.
            if self.active.load(Ordering::Acquire) && !self.sabotage_setup_active {
                return kResultFalse;
            }
            // SAFETY: `setup` is non-null (checked above) and the host owns a
            // live ProcessSetup for this call.
            let setup = unsafe { &*setup };
            if setup.symbolicSampleSize as SymbolicSampleSizes != SymbolicSampleSizes_::kSample32 {
                return kNotImplemented;
            }
            let rate = setup.sampleRate.round();
            let rate_ok = rate.is_finite() && rate > 0.0 && rate <= f64::from(u32::MAX);
            if !rate_ok {
                if self.sabotage_bad_rate {
                    // Pre-fix leg: a malformed rate was accepted instead of
                    // failing setup, and the host ran with it.
                    return kResultOk;
                }
                return kInvalidArgument;
            }
            let max_block = setup.maxSamplesPerBlock.max(0) as u32;
            // Remember the setup so a later `setActive(1)` can reopen the
            // session without a repeated `setupProcessing`.
            self.setup_rate.store(rate as u32, Ordering::Release);
            self.setup_block.store(max_block, Ordering::Release);
            let core = self.core_mut();
            // Host state loaded before activation resolves its selector ids
            // against the daemon's list during the handshake (design rule 7).
            self.replay_into(core);
            let report = core.open_session(rate as u32, max_block);
            self.latency.store(report.latency_frames, Ordering::Release);
            self.session_open.store(true, Ordering::Release);
            // A fresh session starts with `sent_frames == 0`; the drain target
            // is per-activation.
            self.drain_target.store(0, Ordering::Release);
            self.publish_from(core);
            // A daemon that is absent or busy is not a setup failure: the
            // component stays a dry, latency-free monitor path.
            kResultOk
        })
    }

    unsafe fn setProcessing(&self, _state: TBool) -> tresult {
        kResultOk
    }

    unsafe fn process(&self, data: *mut ProcessData) -> tresult {
        if !self.active.load(Ordering::Acquire) {
            return kResultOk;
        }
        if self.sabotage_alias {
            self.process_seen.store(true, Ordering::Release);
        }
        if self.sabotage_no_catch {
            // SAFETY: `data` is the host's ProcessData for this call.
            return unsafe { self.process_impl(data) };
        }
        // SAFETY: `data` is the host's ProcessData for this call; the closure
        // runs at most once before `process` returns.
        match catch_unwind(AssertUnwindSafe(|| unsafe { self.process_impl(data) })) {
            Ok(result) => result,
            Err(_) => {
                // Containment: never unwind into the host. The block is
                // silenced rather than left with undefined contents.
                // SAFETY: `data` is the host's ProcessData for this call.
                unsafe { zero_outputs(data) };
                kResultFalse
            }
        }
    }

    unsafe fn getTailSamples(&self) -> uint32 {
        if self.sabotage_zero_tail {
            // Pre-fix answer: `kNoTail`, so a host truncates the PDC delay
            // line by `latency` samples when the input stops.
            return 0;
        }
        // The dry output is the host's input delayed by `pdc_frames`, so the
        // tail is exactly the latency frozen for this activation.
        self.latency.load(Ordering::Acquire)
    }
}

impl IProcessContextRequirementsTrait for Processor {
    unsafe fn getProcessContextRequirements(&self) -> uint32 {
        0
    }
}

impl Processor {
    unsafe fn process_impl(&self, data: *mut ProcessData) -> tresult {
        if self.sabotage_panic {
            panic!("injected panic inside the VST 3 process callback");
        }
        if data.is_null() {
            return kInvalidArgument;
        }
        // SAFETY: `data` is non-null (checked above).
        if self.sabotage_flush_params && unsafe { (*data).numSamples } <= 0 {
            // F2 sabotage leg: the pre-fix early return drops the host's
            // parameter flush.
            return kResultOk;
        }
        // SAFETY: `data` is non-null and the host owns it for this call.
        let data = unsafe { &mut *data };
        let num_samples = data.numSamples.max(0) as usize;
        // SAFETY: `core` is the live session owned by this processor; the
        // VST 3 lifecycle serialises `&mut` callers (module docs).
        let core = unsafe { &mut *self.core.get() };

        // Block-start sync: a host-thread state load (or a previous
        // activation) lands here before any event of this block is applied.
        self.sync_block_start(core);

        // Parameter changes are collected before any audio decision: a
        // bufferless `process` call is a legal parameter flush (F2), and the
        // collected events are also what the sample-accurate split below
        // applies. Parsing does not touch the audio buffers.
        let mut events = [ParamEvent {
            offset: 0,
            param: ParamId::Bypass,
            value: 0,
        }; MAX_PARAM_EVENTS];
        let mut event_count = 0usize;

        if !self.sabotage_params && !data.inputParameterChanges.is_null() {
            // SAFETY: the host guarantees a null or live IParameterChanges.
            if let Some(changes) = unsafe { ComRef::from_raw(data.inputParameterChanges) } {
                // SAFETY: `changes` is live.
                let queues = unsafe { changes.getParameterCount() };
                for queue_index in 0..queues {
                    // SAFETY: `changes` is live and `queue_index` is in range.
                    let queue_ptr = unsafe { changes.getParameterData(queue_index) };
                    if queue_ptr.is_null() {
                        continue;
                    }
                    // SAFETY: `queue_ptr` is null or a live IParamValueQueue.
                    if let Some(queue) = unsafe { ComRef::from_raw(queue_ptr) } {
                        // SAFETY: `queue` is live.
                        let id = unsafe { queue.getParameterId() };
                        // SAFETY: `queue` is live.
                        let points = unsafe { queue.getPointCount() };
                        for point_index in 0..points {
                            let mut offset: int32 = 0;
                            let mut normalized: f64 = 0.0;
                            // SAFETY: `queue` is live, `point_index` is in
                            // range, and both out-pointers are stack locals.
                            if unsafe { queue.getPoint(point_index, &mut offset, &mut normalized) }
                                != kResultTrue
                            {
                                continue;
                            }
                            let Some((param, value)) = bridge::decode(id, normalized) else {
                                continue;
                            };
                            if event_count < events.len() {
                                events[event_count] = ParamEvent {
                                    offset: offset.max(0) as u32,
                                    param,
                                    value,
                                };
                                event_count += 1;
                            } else {
                                // Overflow: apply now rather than dropping the
                                // host's last value.
                                self.apply_event(core, param, value);
                            }
                        }
                    }
                }
            }
        }

        // Sample-accurate order: events from different queues arrive grouped by
        // parameter, not by time.
        for index in 1..event_count {
            let mut slot = index;
            while slot > 0 && events[slot - 1].offset > events[slot].offset {
                events.swap(slot - 1, slot);
                slot -= 1;
            }
        }

        if num_samples == 0 {
            // F2: a bufferless process call processes no audio, but the host
            // may use it to flush parameter changes; apply them all.
            for event in &events[..event_count] {
                self.apply_event(core, event.param, event.value);
            }
            return kResultOk;
        }

        if data.outputs.is_null() || data.numOutputs <= 0 {
            return kResultOk;
        }
        if data.inputs.is_null() || data.numInputs <= 0 {
            // SAFETY: `data` points to the ProcessData owned for this call.
            unsafe { zero_outputs(data as *mut ProcessData) };
            return kResultOk;
        }

        // SAFETY: the host guarantees `numInputs` valid bus descriptors at
        // `inputs` for this call.
        let input_buses = unsafe { slice::from_raw_parts(data.inputs, data.numInputs as usize) };
        // SAFETY: same for the output bus array.
        let output_buses = unsafe { slice::from_raw_parts(data.outputs, data.numOutputs as usize) };
        if input_buses[0].numChannels < 2 || output_buses[0].numChannels < 2 {
            // SAFETY: `data` points to the ProcessData owned for this call.
            unsafe { zero_outputs(data as *mut ProcessData) };
            return kResultOk;
        }

        // SAFETY: the host fills `channelBuffers32` for a 32-bit bus and
        // guarantees `numChannels` pointers.
        let in_channels = unsafe {
            slice::from_raw_parts(
                input_buses[0].__field0.channelBuffers32,
                input_buses[0].numChannels as usize,
            )
        };
        // SAFETY: same for the output bus.
        let out_channels = unsafe {
            slice::from_raw_parts(
                output_buses[0].__field0.channelBuffers32,
                output_buses[0].numChannels as usize,
            )
        };
        if out_channels[0].is_null() || out_channels[1].is_null() {
            return kResultOk;
        }
        let mut in_ptrs = [in_channels[0] as *const f32, in_channels[1] as *const f32];
        if self.sabotage_dry {
            // Sabotage leg: swap the channels before the core sees them, so the
            // ABI test's dry-mix and daemon-payload assertions go red.
            in_ptrs.swap(0, 1);
        }
        let out_ptrs = [out_channels[0], out_channels[1]];
        let silence_flags = input_buses[0].silenceFlags;
        let silent = [silence_flags & 1 != 0, silence_flags & 2 != 0];

        let mut cursor = 0usize;
        for event in &events[..event_count] {
            let offset = (event.offset as usize).min(num_samples);
            if offset > cursor {
                // SAFETY: the pointers are the host's buffers for this block.
                let pushed = unsafe { run_block(core, in_ptrs, out_ptrs, silent, cursor, offset) };
                self.drain_target
                    .fetch_add(pushed as u64, Ordering::Release);
                cursor = offset;
            }
            self.apply_event(core, event.param, event.value);
        }
        if cursor < num_samples {
            // SAFETY: same buffers, tail of the block.
            let pushed = unsafe { run_block(core, in_ptrs, out_ptrs, silent, cursor, num_samples) };
            self.drain_target
                .fetch_add(pushed as u64, Ordering::Release);
        }

        kResultOk
    }
}

/// Process `[start, end)` in allocation-free chunks, substituting the shared
/// zero block for silent or absent input channels. Returns the frames the core
/// accepted into its daemon ring (0 while bypassed or disconnected).
unsafe fn run_block(
    core: &mut ShellCore,
    in_ptrs: [*const f32; 2],
    out_ptrs: [*mut f32; 2],
    silent: [bool; 2],
    start: usize,
    end: usize,
) -> usize {
    static ZEROS: [f32; ZERO_BLOCK] = [0.0; ZERO_BLOCK];
    let mut position = start;
    let mut pushed = 0;
    while position < end {
        let len = (end - position).min(ZEROS.len());
        let zero = &ZEROS[..len];
        let in_l: &[f32] = if silent[0] || in_ptrs[0].is_null() {
            zero
        } else {
            // SAFETY: the caller guarantees `in_ptrs[0]` covers the block.
            unsafe { slice::from_raw_parts(in_ptrs[0].add(position), len) }
        };
        let in_r: &[f32] = if silent[1] || in_ptrs[1].is_null() {
            zero
        } else {
            // SAFETY: the caller guarantees `in_ptrs[1]` covers the block.
            unsafe { slice::from_raw_parts(in_ptrs[1].add(position), len) }
        };
        // SAFETY: the caller guarantees both output pointers cover the block.
        let out_l = unsafe { slice::from_raw_parts_mut(out_ptrs[0].add(position), len) };
        // SAFETY: same for the right channel.
        let out_r = unsafe { slice::from_raw_parts_mut(out_ptrs[1].add(position), len) };
        pushed += core.process(in_l, in_r, out_l, out_r).pushed;
        position += len;
    }
    pushed
}

/// Silence the main output bus after a contained panic.
unsafe fn zero_outputs(data: *mut ProcessData) {
    if data.is_null() {
        return;
    }
    // SAFETY: `data` is non-null (checked above) and the host owns it.
    let data = unsafe { &*data };
    if data.outputs.is_null() || data.numOutputs <= 0 || data.numSamples <= 0 {
        return;
    }
    // SAFETY: the host guarantees `numOutputs` valid bus descriptors.
    let buses = unsafe { slice::from_raw_parts(data.outputs, data.numOutputs as usize) };
    if buses[0].numChannels <= 0 {
        return;
    }
    // SAFETY: the host fills `channelBuffers32` with `numChannels` pointers.
    let channels = unsafe {
        slice::from_raw_parts(
            buses[0].__field0.channelBuffers32,
            buses[0].numChannels as usize,
        )
    };
    let frames = data.numSamples as usize;
    for &channel in channels {
        if !channel.is_null() {
            // SAFETY: each channel pointer covers `frames` writable samples.
            unsafe { slice::from_raw_parts_mut(channel, frames).fill(0.0) };
        }
    }
}

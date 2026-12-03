//! A null host: the smallest driver that speaks the raw CLAP C ABI to the
//! `clap_entry` this crate exports.
//!
//! It is deliberately independent of `clack-host` (the Rust host-side
//! bindings): the point is to prove the exported entry, factory, plugin
//! vtable, extensions and `process` behave for a host that knows nothing but
//! the C structs in `clap-sys`.

#![allow(dead_code)]
#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use abras_relay_clap::clap_entry;

use clap_sys::audio_buffer::clap_audio_buffer;
use clap_sys::events::{
    CLAP_CORE_EVENT_SPACE_ID, CLAP_EVENT_PARAM_VALUE, clap_event_header, clap_event_param_value,
    clap_input_events, clap_output_events,
};
use clap_sys::ext::audio_ports::{clap_audio_port_info, clap_plugin_audio_ports};
use clap_sys::ext::latency::clap_plugin_latency;
use clap_sys::ext::params::{clap_host_params, clap_param_info, clap_plugin_params};
use clap_sys::ext::state::clap_plugin_state;
use clap_sys::ext::tail::clap_plugin_tail;
use clap_sys::factory::plugin_factory::clap_plugin_factory;
use clap_sys::host::clap_host;
use clap_sys::plugin::{clap_plugin, clap_plugin_descriptor};
use clap_sys::process::clap_process;
use clap_sys::stream::{clap_istream, clap_ostream};
use clap_sys::string_sizes::CLAP_NAME_SIZE;
use clap_sys::version::CLAP_VERSION;

pub const PROCESS_ERROR: i32 = 0;
pub const PROCESS_CONTINUE: i32 = 1;

/// The only extension this harness ever provides to the plugin: the host side
/// of `clap.params`, so `publish_sources` can request a rescan. The flags it
/// was called with are recorded in [`RESCAN_FLAGS`].
pub static RESCAN_FLAGS: AtomicU32 = AtomicU32::new(0);

pub fn host_params() -> &'static clap_host_params {
    Box::leak(Box::new(clap_host_params {
        rescan: Some(record_rescan),
        clear: None,
        request_flush: None,
    }))
}

unsafe extern "C" fn record_rescan(_host: *const clap_host, flags: u32) {
    RESCAN_FLAGS.fetch_or(flags, Ordering::SeqCst);
}

unsafe extern "C" fn host_get_extension(
    host: *const clap_host,
    extension_id: *const c_char,
) -> *const c_void {
    // SAFETY: the CLAP host passes a live `clap_host` and a NUL-terminated
    // extension id for the duration of this call.
    unsafe {
        let params = (*host).host_data as *const clap_host_params;
        if params.is_null() {
            return ptr::null();
        }
        let id = CStr::from_ptr(extension_id);
        if id == c"clap.params" {
            params.cast()
        } else {
            ptr::null()
        }
    }
}

unsafe extern "C" fn host_noop(_host: *const clap_host) {}

pub fn entry_init() -> bool {
    unsafe { (clap_entry.init.expect("entry init"))(c"/nonexistent/abras-relay.clap".as_ptr()) }
}

pub fn entry_deinit() {
    unsafe { (clap_entry.deinit.expect("entry deinit"))() }
}

pub fn entry_version() -> (u32, u32, u32) {
    let version = clap_entry.clap_version;
    (version.major, version.minor, version.revision)
}

pub fn entry_factory_id() -> *const c_void {
    unsafe { (clap_entry.get_factory.expect("get_factory"))(c"clap.plugin-factory".as_ptr()) }
}

fn cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Owned view of one parameter descriptor.
#[derive(Clone, Debug)]
pub struct ParamInfo {
    pub id: u32,
    pub flags: u32,
    pub name: String,
    pub min_value: f64,
    pub max_value: f64,
    pub default_value: f64,
}

/// Owned view of one audio port descriptor.
#[derive(Clone, Debug)]
pub struct PortInfo {
    pub id: u32,
    pub name: String,
    pub flags: u32,
    pub channel_count: u32,
    pub port_type: Option<String>,
    pub in_place_pair: u32,
}

/// A created, initialized plugin instance plus the host it was created with.
pub struct Harness {
    host: Box<clap_host>,
    factory: *const clap_plugin_factory,
    plugin: *const clap_plugin,
}

impl Harness {
    /// Call [`entry_init`] first. `host_params` is the only host extension the
    /// plugin is given.
    pub fn new(host_params: Option<&'static clap_host_params>) -> Self {
        let host_data = host_params.map_or(ptr::null_mut(), |params| {
            (params as *const clap_host_params).cast_mut().cast()
        });
        let host = Box::new(clap_host {
            clap_version: CLAP_VERSION,
            host_data,
            name: c"ABRAS null host".as_ptr(),
            vendor: c"ABRAS tests".as_ptr(),
            url: c"https://example.invalid/abras".as_ptr(),
            version: c"0.0.0".as_ptr(),
            get_extension: Some(host_get_extension),
            request_restart: Some(host_noop),
            request_process: Some(host_noop),
            request_callback: Some(host_noop),
        });

        unsafe {
            let factory =
                (clap_entry.get_factory.expect("get_factory"))(c"clap.plugin-factory".as_ptr())
                    .cast::<clap_plugin_factory>();
            assert!(!factory.is_null(), "the entry exposed no plugin factory");

            let descriptor = ((*factory).get_plugin_descriptor.expect("descriptor"))(factory, 0);
            assert!(!descriptor.is_null(), "the factory listed no plugin");
            let plugin = ((*factory).create_plugin.expect("create_plugin"))(
                factory,
                &*host,
                (*descriptor).id,
            );
            assert!(!plugin.is_null(), "create_plugin returned null");
            assert!(
                ((*plugin).init.expect("plugin init"))(plugin),
                "plugin init returned false"
            );

            Self {
                host,
                factory,
                plugin,
            }
        }
    }

    pub fn factory_count(&self) -> u32 {
        unsafe { ((*self.factory).get_plugin_count.expect("count"))(self.factory) }
    }

    pub fn descriptor(&self, index: u32) -> Option<&'static clap_plugin_descriptor> {
        let descriptor = unsafe {
            ((*self.factory).get_plugin_descriptor.expect("descriptor"))(self.factory, index)
        };
        unsafe { descriptor.as_ref() }
    }

    /// Create a plugin with an id the factory does not expose; must be null.
    pub fn create_unknown(&self, id: &CStr) -> bool {
        let plugin = unsafe {
            ((*self.factory).create_plugin.expect("create_plugin"))(
                self.factory,
                &*self.host,
                id.as_ptr(),
            )
        };
        plugin.is_null()
    }

    fn extension<T>(&self, id: &CStr) -> Option<&T> {
        let pointer = unsafe {
            ((*self.plugin).get_extension.expect("get_extension"))(self.plugin, id.as_ptr())
        }
        .cast::<T>();
        unsafe { pointer.as_ref() }
    }

    pub fn params(&self) -> Option<&clap_plugin_params> {
        self.extension(c"clap.params")
    }

    pub fn state(&self) -> Option<&clap_plugin_state> {
        self.extension(c"clap.state")
    }

    pub fn latency(&self) -> Option<&clap_plugin_latency> {
        self.extension(c"clap.latency")
    }

    pub fn tail(&self) -> Option<&clap_plugin_tail> {
        self.extension(c"clap.tail")
    }

    pub fn audio_ports(&self) -> Option<&clap_plugin_audio_ports> {
        self.extension(c"clap.audio-ports")
    }

    pub fn unknown_extension(&self, id: &CStr) -> bool {
        let pointer = unsafe {
            ((*self.plugin).get_extension.expect("get_extension"))(self.plugin, id.as_ptr())
        };
        pointer.is_null()
    }

    pub fn param_count(&self) -> u32 {
        let params = self.params().expect("clap.params is missing");
        unsafe { (params.count.expect("params.count"))(self.plugin) }
    }

    pub fn param_info(&self, index: u32) -> Option<ParamInfo> {
        let params = self.params()?;
        let mut info: clap_param_info = unsafe { std::mem::zeroed() };
        let ok =
            unsafe { (params.get_info.expect("params.get_info"))(self.plugin, index, &mut info) };
        if !ok {
            return None;
        }
        let mut name = [0 as c_char; CLAP_NAME_SIZE];
        name.copy_from_slice(&info.name);
        Some(ParamInfo {
            id: info.id,
            flags: info.flags,
            name: cstr(name.as_ptr()),
            min_value: info.min_value,
            max_value: info.max_value,
            default_value: info.default_value,
        })
    }

    pub fn param_value(&self, id: u32) -> Option<f64> {
        let params = self.params()?;
        let mut value = 0.0f64;
        let ok =
            unsafe { (params.get_value.expect("params.get_value"))(self.plugin, id, &mut value) };
        ok.then_some(value)
    }

    pub fn param_text(&self, id: u32, value: f64) -> Option<String> {
        let params = self.params()?;
        let mut buffer = [0 as c_char; CLAP_NAME_SIZE];
        let ok = unsafe {
            (params.value_to_text.expect("params.value_to_text"))(
                self.plugin,
                id,
                value,
                buffer.as_mut_ptr(),
                buffer.len() as u32,
            )
        };
        ok.then(|| cstr(buffer.as_ptr()))
    }

    pub fn text_value(&self, id: u32, text: &CStr) -> Option<f64> {
        let params = self.params()?;
        let mut value = 0.0f64;
        let ok = unsafe {
            (params.text_to_value.expect("params.text_to_value"))(
                self.plugin,
                id,
                text.as_ptr(),
                &mut value,
            )
        };
        ok.then_some(value)
    }

    /// The main-thread `clap.params.flush`, which a host calls when it delivers
    /// parameter changes outside a process block.
    pub fn flush_params(&self, events: &EventQueue) {
        let params = self.params().expect("clap.params is missing");
        let output = output_events();
        unsafe {
            (params.flush.expect("params.flush"))(self.plugin, &events.list, &output);
        }
    }

    pub fn latency_frames(&self) -> u32 {
        let latency = self.latency().expect("clap.latency is missing");
        unsafe { (latency.get.expect("latency.get"))(self.plugin) }
    }

    pub fn tail_frames(&self) -> u32 {
        let tail = self.tail().expect("clap.tail is missing");
        unsafe { (tail.get.expect("tail.get"))(self.plugin) }
    }

    pub fn audio_port_count(&self, is_input: bool) -> u32 {
        let ports = self.audio_ports().expect("clap.audio-ports is missing");
        unsafe { (ports.count.expect("audio-ports.count"))(self.plugin, is_input) }
    }

    pub fn audio_port(&self, index: u32, is_input: bool) -> Option<PortInfo> {
        let ports = self.audio_ports()?;
        let mut info: clap_audio_port_info = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            (ports.get.expect("audio-ports.get"))(self.plugin, index, is_input, &mut info)
        };
        if !ok {
            return None;
        }
        let mut name = [0 as c_char; CLAP_NAME_SIZE];
        name.copy_from_slice(&info.name);
        Some(PortInfo {
            id: info.id,
            name: cstr(name.as_ptr()),
            flags: info.flags,
            channel_count: info.channel_count,
            port_type: (!info.port_type.is_null()).then(|| cstr(info.port_type)),
            in_place_pair: info.in_place_pair,
        })
    }

    pub fn save_state(&self) -> Vec<u8> {
        let state = self.state().expect("clap.state is missing");
        let mut context = SaveContext { bytes: Vec::new() };
        let stream = clap_ostream {
            ctx: (&mut context as *mut SaveContext).cast(),
            write: Some(ostream_write),
        };
        let ok = unsafe { (state.save.expect("state.save"))(self.plugin, &stream) };
        assert!(ok, "state.save returned false");
        context.bytes
    }

    pub fn load_state(&self, bytes: &[u8]) -> bool {
        let state = self.state().expect("clap.state is missing");
        let mut context = LoadContext {
            data: bytes.to_vec(),
            offset: 0,
        };
        let stream = clap_istream {
            ctx: (&mut context as *mut LoadContext).cast(),
            read: Some(istream_read),
        };
        unsafe { (state.load.expect("state.load"))(self.plugin, &stream) }
    }

    pub fn activate(&self, sample_rate: f64, min_frames: u32, max_frames: u32) -> bool {
        unsafe {
            ((*self.plugin).activate.expect("activate"))(
                self.plugin,
                sample_rate,
                min_frames,
                max_frames,
            )
        }
    }

    pub fn deactivate(&self) {
        unsafe { ((*self.plugin).deactivate.expect("deactivate"))(self.plugin) }
    }

    pub fn start_processing(&self) -> bool {
        unsafe { ((*self.plugin).start_processing.expect("start_processing"))(self.plugin) }
    }

    pub fn stop_processing(&self) {
        unsafe { ((*self.plugin).stop_processing.expect("stop_processing"))(self.plugin) }
    }

    /// One host block. `frames` must not exceed the port buffers or the
    /// `max_frames` given to [`Self::activate`].
    pub fn process(&self, ports: &mut Ports, frames: u32, events: &EventQueue) -> i32 {
        self.process_raw(&ports.input, &mut ports.output, frames, events)
    }

    /// One host block with caller-built raw port descriptors.
    pub fn process_raw(
        &self,
        input: &clap_audio_buffer,
        output: &mut clap_audio_buffer,
        frames: u32,
        events: &EventQueue,
    ) -> i32 {
        let output_events = output_events();
        let process = clap_process {
            steady_time: 0,
            frames_count: frames,
            transport: ptr::null(),
            audio_inputs: input as *const clap_audio_buffer,
            audio_outputs: output as *mut clap_audio_buffer,
            audio_inputs_count: 1,
            audio_outputs_count: 1,
            in_events: &events.list as *const clap_input_events,
            out_events: &output_events as *const clap_output_events,
        };
        unsafe { ((*self.plugin).process.expect("process"))(self.plugin, &process) }
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        unsafe { ((*self.plugin).destroy.expect("destroy"))(self.plugin) };
    }
}

struct SaveContext {
    bytes: Vec<u8>,
}

unsafe extern "C" fn ostream_write(
    stream: *const clap_ostream,
    buffer: *const c_void,
    size: u64,
) -> i64 {
    // SAFETY: the host passes back the `ctx` it was given at save time, plus a
    // readable buffer of `size` bytes.
    unsafe {
        let context = &mut *((*stream).ctx as *mut SaveContext);
        let bytes = std::slice::from_raw_parts(buffer.cast::<u8>(), size as usize);
        context.bytes.extend_from_slice(bytes);
    }
    size as i64
}

struct LoadContext {
    data: Vec<u8>,
    offset: usize,
}

unsafe extern "C" fn istream_read(
    stream: *const clap_istream,
    buffer: *mut c_void,
    size: u64,
) -> i64 {
    // SAFETY: the host passes back the `ctx` it was given at load time, plus a
    // writable buffer of `size` bytes.
    unsafe {
        let context = &mut *((*stream).ctx as *mut LoadContext);
        let remaining = context.data.len() - context.offset;
        let count = remaining.min(size as usize);
        if count > 0 {
            std::slice::from_raw_parts_mut(buffer.cast::<u8>(), count)
                .copy_from_slice(&context.data[context.offset..context.offset + count]);
            context.offset += count;
        }
        count as i64
    }
}

/// A block's parameter events, in host order.
pub struct EventQueue {
    events: Vec<clap_event_param_value>,
    list: clap_input_events,
}

impl EventQueue {
    /// `events` are `(sample offset, parameter id, plain value)`.
    pub fn new(events: &[(u32, u32, f64)]) -> Box<Self> {
        let events: Vec<clap_event_param_value> = events
            .iter()
            .map(|&(time, param_id, value)| clap_event_param_value {
                header: clap_event_header {
                    size: std::mem::size_of::<clap_event_param_value>() as u32,
                    time,
                    space_id: CLAP_CORE_EVENT_SPACE_ID,
                    type_: CLAP_EVENT_PARAM_VALUE,
                    flags: 0,
                },
                param_id,
                cookie: ptr::null_mut(),
                note_id: -1,
                port_index: -1,
                channel: -1,
                key: -1,
                value,
            })
            .collect();
        let mut queue = Box::new(Self {
            events,
            list: clap_input_events {
                ctx: ptr::null_mut(),
                size: Some(events_size),
                get: Some(events_get),
            },
        });
        let context = (&*queue as *const Self as *mut Self).cast();
        queue.list.ctx = context;
        queue
    }
}

unsafe extern "C" fn events_size(list: *const clap_input_events) -> u32 {
    // SAFETY: `list` is the event list whose `ctx` points at the leaked
    // `EventQueue` for the lifetime of the process.
    unsafe {
        let queue = &*((*list).ctx as *const EventQueue);
        queue.events.len() as u32
    }
}

unsafe extern "C" fn events_get(
    list: *const clap_input_events,
    index: u32,
) -> *const clap_event_header {
    // SAFETY: as in `events_size`; `get` bounds-checks the host's index.
    unsafe {
        let queue = &*((*list).ctx as *const EventQueue);
        queue
            .events
            .get(index as usize)
            .map_or(ptr::null(), |event| {
                &event.header as *const clap_event_header
            })
    }
}

pub fn output_events() -> clap_output_events {
    clap_output_events {
        ctx: ptr::null_mut(),
        try_push: Some(output_try_push),
    }
}

unsafe extern "C" fn output_try_push(
    _list: *const clap_output_events,
    _event: *const clap_event_header,
) -> bool {
    true
}

/// Stereo port buffers plus the raw `clap_audio_buffer` descriptors that point
/// into them. Boxed so the pointer arrays never move.
pub struct Ports {
    in_l: Vec<f32>,
    in_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    in_ptrs: [*mut f32; 2],
    out_ptrs: [*mut f32; 2],
    pub input: clap_audio_buffer,
    pub output: clap_audio_buffer,
    frames: usize,
}

impl Ports {
    pub fn new(frames: usize) -> Box<Self> {
        let mut ports = Box::new(Self {
            in_l: vec![0.0; frames],
            in_r: vec![0.0; frames],
            out_l: vec![0.0; frames],
            out_r: vec![0.0; frames],
            in_ptrs: [ptr::null_mut(); 2],
            out_ptrs: [ptr::null_mut(); 2],
            input: clap_audio_buffer {
                data32: ptr::null_mut(),
                data64: ptr::null_mut(),
                channel_count: 2,
                latency: 0,
                constant_mask: 0,
            },
            output: clap_audio_buffer {
                data32: ptr::null_mut(),
                data64: ptr::null_mut(),
                channel_count: 2,
                latency: 0,
                constant_mask: 0,
            },
            frames,
        });
        ports.rewire();
        ports
    }

    fn rewire(&mut self) {
        self.in_ptrs = [self.in_l.as_mut_ptr(), self.in_r.as_mut_ptr()];
        self.out_ptrs = [self.out_l.as_mut_ptr(), self.out_r.as_mut_ptr()];
        self.input.data32 = self.in_ptrs.as_mut_ptr();
        self.input.channel_count = 2;
        self.output.data32 = self.out_ptrs.as_mut_ptr();
        self.output.channel_count = 2;
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn set_input(&mut self, left: &[f32], right: &[f32]) {
        assert!(left.len() <= self.frames && right.len() <= self.frames);
        self.in_l[..left.len()].copy_from_slice(left);
        self.in_r[..right.len()].copy_from_slice(right);
    }

    pub fn fill_output(&mut self, value: f32) {
        self.out_l.fill(value);
        self.out_r.fill(value);
    }

    /// Every output sample the plugin wrote.
    pub fn output_l(&self) -> &[f32] {
        &self.out_l
    }

    pub fn output_r(&self) -> &[f32] {
        &self.out_r
    }

    /// The input buffer, which is also the output buffer after
    /// [`Self::share_buffers`].
    pub fn buffer_l(&self) -> &[f32] {
        &self.in_l
    }

    pub fn buffer_r(&self) -> &[f32] {
        &self.in_r
    }

    /// What a host with an `in_place_pair` does: hand the same buffer for the
    /// input and the output port.
    pub fn share_buffers(&mut self) {
        self.output.data32 = self.in_ptrs.as_mut_ptr();
        self.output.channel_count = self.input.channel_count;
    }

    /// Declare both ports mono; the plugin must dual-mono the input.
    pub fn set_mono(&mut self) {
        self.input.channel_count = 1;
        self.output.channel_count = 1;
    }
}

/// A host that hands the plugin 64-bit buffers. The shell cannot render into
/// them, so the contract is that it silences them rather than leaving host
/// garbage in place.
pub struct F64Ports {
    in_l: Vec<f64>,
    in_r: Vec<f64>,
    out_l: Vec<f64>,
    out_r: Vec<f64>,
    in_ptrs: [*mut f64; 2],
    out_ptrs: [*mut f64; 2],
    pub input: clap_audio_buffer,
    pub output: clap_audio_buffer,
}

impl F64Ports {
    pub fn new(frames: usize, output_fill: f64) -> Box<Self> {
        let mut ports = Box::new(Self {
            in_l: vec![0.0; frames],
            in_r: vec![0.0; frames],
            out_l: vec![output_fill; frames],
            out_r: vec![output_fill; frames],
            in_ptrs: [ptr::null_mut(); 2],
            out_ptrs: [ptr::null_mut(); 2],
            input: clap_audio_buffer {
                data32: ptr::null_mut(),
                data64: ptr::null_mut(),
                channel_count: 2,
                latency: 0,
                constant_mask: 0,
            },
            output: clap_audio_buffer {
                data32: ptr::null_mut(),
                data64: ptr::null_mut(),
                channel_count: 2,
                latency: 0,
                constant_mask: 0,
            },
        });
        ports.in_ptrs = [ports.in_l.as_mut_ptr(), ports.in_r.as_mut_ptr()];
        ports.out_ptrs = [ports.out_l.as_mut_ptr(), ports.out_r.as_mut_ptr()];
        ports.input.data64 = ports.in_ptrs.as_mut_ptr();
        ports.output.data64 = ports.out_ptrs.as_mut_ptr();
        ports
    }

    pub fn output_l(&self) -> &[f64] {
        &self.out_l
    }

    pub fn output_r(&self) -> &[f64] {
        &self.out_r
    }
}

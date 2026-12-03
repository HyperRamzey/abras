//! The OS device layer.
//!
//! On Windows this is the WASAPI COM implementation: an event-driven render
//! client on the default render endpoint, a loopback capture client on that
//! same endpoint, and one `IMMNotificationClient` that flags a default-device
//! change. Each stream runs on its own thread at the device clock; the engine
//! thread exchanges whole device periods with them through bounded
//! interleaved-f32 queues, so a slow render never blocks capture, and a
//! starving capture is visible as a counted underrun instead of a stall.
//!
//! Every unsafe expression in this crate lives in the `windows` module below;
//! the rest of the crate keeps `#![deny(unsafe_code)]`.
//!
//! On non-Windows hosts [`PlatformDevice`] is the named refusal
//! (`UnsupportedPlatform`), so the crate, its protocol tests, and its daemon
//! engine all build and run on Linux.

#![cfg_attr(windows, allow(unsafe_code))]

use crate::backend::WasapiDevice;
use crate::negotiate::{Negotiated, WasapiError, WasapiFormat};

/// Non-Windows placeholder: every open is a named refusal, never a fallback.
#[cfg(not(windows))]
pub struct PlatformDevice {
    mix: WasapiFormat,
}

#[cfg(not(windows))]
impl WasapiDevice for PlatformDevice {
    fn open_default() -> Result<Self, WasapiError> {
        Err(WasapiError::UnsupportedPlatform)
    }

    fn mix_format(&self) -> WasapiFormat {
        self.mix
    }

    fn open_streams(&mut self, _negotiated: &Negotiated) -> Result<(), WasapiError> {
        Err(WasapiError::UnsupportedPlatform)
    }

    fn close(&mut self) {}
}

#[cfg(windows)]
mod windows_impl {
    use super::*;
    use crate::negotiate::EnginePeriod;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{CloseHandle, HANDLE, PROPERTYKEY, WAIT_OBJECT_0};
    use windows::Win32::Media::Audio::{
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
        AUDCLNT_STREAMFLAGS_LOOPBACK, DEVICE_STATE, EDataFlow, ERole, IAudioCaptureClient,
        IAudioClient3, IAudioRenderClient, IMMDevice, IMMDeviceEnumerator, IMMNotificationClient,
        IMMNotificationClient_Impl, MMDeviceEnumerator, WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
        eConsole, eRender,
    };
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        CoUninitialize,
    };
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::{GUID, PCWSTR, implement};

    const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    /// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` (00000003-0000-0010-8000-00aa00389b71).
    const SUBTYPE_IEEE_FLOAT: GUID = GUID::from_u128(0x0000_0003_0000_0010_8000_00aa_0038_9b71);

    /// Shared-mode capture load: how many device periods the queue holds before
    /// the oldest is dropped. Bounded so a stalled engine cannot grow latency.
    const CAPTURE_QUEUE_PERIODS: usize = 8;
    /// Capture poll interval; loopback capture has no reliable event pre-1703.
    const CAPTURE_POLL: Duration = Duration::from_millis(1);
    /// Render event wait; bounds shutdown latency and detects a dead clock.
    const RENDER_WAIT_MS: u32 = 100;

    fn com(context: &str, error: windows::core::Error) -> WasapiError {
        WasapiError::Backend {
            detail: format!("{context}: {error}"),
        }
    }

    fn unavailable(context: &str, error: windows::core::Error) -> WasapiError {
        WasapiError::DeviceUnavailable {
            detail: format!("{context}: {error}"),
        }
    }

    /// One MTA COM initialization per thread; `CoUninitialize` on drop.
    struct ComInit;

    impl ComInit {
        fn new() -> Result<Self, WasapiError> {
            // S_FALSE means this thread was already initialized; both are fine.
            unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }
                .ok()
                .map_err(|error| com("CoInitializeEx(MTA)", error))?;
            Ok(Self)
        }
    }

    impl Drop for ComInit {
        fn drop(&mut self) {
            unsafe { CoUninitialize() };
        }
    }

    /// Moves a COM interface or `HANDLE` into a device thread.
    ///
    /// The render and capture threads are MTA threads (each runs its own
    /// `ComInit`), where WASAPI's client interfaces are free-threaded and the
    /// event handle is a plain kernel object; Rust cannot see that through the
    /// raw-pointer fields, so this wrapper states the COM threading contract
    /// the spawn sites already meet. It is moved into `spawn` and never stored.
    struct MtaSend<T>(T);

    // SAFETY: every wrapped value is an MTA-agile COM interface or an event
    // handle created on the engine thread and handed to an MTA thread.
    unsafe impl<T> Send for MtaSend<T> {}

    impl<T> MtaSend<T> {
        /// Unwrap inside the thread. The call is what makes the closure capture
        /// the (Send) wrapper whole; reading `.0` directly would make Rust 2021
        /// capture the field alone and lose the assertion.
        fn into_inner(self) -> T {
            self.0
        }
    }

    #[implement(IMMNotificationClient)]
    struct DefaultDeviceWatcher {
        changed: Arc<AtomicBool>,
    }

    impl IMMNotificationClient_Impl for DefaultDeviceWatcher_Impl {
        fn OnDeviceStateChanged(
            &self,
            _device: &PCWSTR,
            _state: DEVICE_STATE,
        ) -> windows::core::Result<()> {
            Ok(())
        }

        fn OnDeviceAdded(&self, _device: &PCWSTR) -> windows::core::Result<()> {
            Ok(())
        }

        fn OnDeviceRemoved(&self, _device: &PCWSTR) -> windows::core::Result<()> {
            Ok(())
        }

        fn OnDefaultDeviceChanged(
            &self,
            flow: EDataFlow,
            role: ERole,
            _device: &PCWSTR,
        ) -> windows::core::Result<()> {
            if flow == eRender && role == eConsole {
                self.changed.store(true, Ordering::SeqCst);
            }
            Ok(())
        }

        fn OnPropertyValueChanged(
            &self,
            _device: &PCWSTR,
            _key: &PROPERTYKEY,
        ) -> windows::core::Result<()> {
            Ok(())
        }
    }

    /// A bounded interleaved-f32 ring between one device thread and the engine.
    struct SampleQueue {
        state: Mutex<QueueState>,
        not_empty: Condvar,
        not_full: Condvar,
    }

    struct QueueState {
        buf: Vec<f32>,
        read: usize,
        len: usize,
        stopped: bool,
    }

    impl SampleQueue {
        fn new(capacity_frames: usize) -> Arc<Self> {
            Arc::new(Self {
                state: Mutex::new(QueueState {
                    buf: vec![0.0; capacity_frames * 2],
                    read: 0,
                    len: 0,
                    stopped: false,
                }),
                not_empty: Condvar::new(),
                not_full: Condvar::new(),
            })
        }

        fn lock(&self) -> std::sync::MutexGuard<'_, QueueState> {
            self.state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }

        /// Capture side: enqueue whole frames, dropping the oldest frames when
        /// the queue is full so latency stays bounded. `src == None` is silence.
        fn push_drop_oldest(&self, src: Option<&[f32]>, frames: usize, overruns: &AtomicU64) {
            let mut st = self.lock();
            let cap = st.buf.len();
            let n = (frames * 2).min(cap);
            let needed = (st.len + n).saturating_sub(cap);
            if needed > 0 {
                let drop = (needed + 1) & !1;
                let drop = drop.min(st.len);
                st.read = (st.read + drop) % cap;
                st.len -= drop;
                overruns.fetch_add((drop / 2) as u64, Ordering::Relaxed);
            }
            let write = (st.read + st.len) % cap;
            match src {
                Some(samples) => {
                    for (i, &sample) in samples[..n].iter().enumerate() {
                        st.buf[(write + i) % cap] = sample;
                    }
                }
                None => {
                    for i in 0..n {
                        st.buf[(write + i) % cap] = 0.0;
                    }
                }
            }
            st.len += n;
            drop(st);
            self.not_empty.notify_one();
        }

        /// Render side: enqueue whole frames, applying backpressure until the
        /// device thread consumes a period or `timeout` expires.
        fn push_blocking(&self, src: &[f32], timeout: Duration) -> bool {
            let mut st = self.lock();
            let cap = st.buf.len();
            let n = src.len().min(cap);
            let deadline = Instant::now() + timeout;
            while st.len + n > cap && !st.stopped {
                let now = Instant::now();
                if now >= deadline {
                    return false;
                }
                let (guard, _) = self
                    .not_full
                    .wait_timeout(st, deadline - now)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                st = guard;
            }
            if st.stopped {
                return false;
            }
            let write = (st.read + st.len) % cap;
            for (i, &sample) in src[..n].iter().enumerate() {
                st.buf[(write + i) % cap] = sample;
            }
            st.len += n;
            drop(st);
            self.not_empty.notify_one();
            true
        }

        /// Pop up to `dst.len()` samples (whole frames). Waits for data when
        /// `timeout` is non-zero; returns samples copied.
        fn pop(&self, dst: &mut [f32], timeout: Duration) -> usize {
            let mut st = self.lock();
            if st.len == 0 && !st.stopped && !timeout.is_zero() {
                let (guard, _) = self
                    .not_empty
                    .wait_timeout(st, timeout)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                st = guard;
            }
            let cap = st.buf.len();
            let n = st.len.min(dst.len()) & !1;
            for (i, slot) in dst[..n].iter_mut().enumerate() {
                *slot = st.buf[(st.read + i) % cap];
            }
            st.read = (st.read + n) % cap;
            st.len -= n;
            drop(st);
            self.not_full.notify_one();
            n
        }

        fn stop(&self) {
            let mut st = self.lock();
            st.stopped = true;
            drop(st);
            self.not_empty.notify_all();
            self.not_full.notify_all();
        }

        fn queued_frames(&self) -> usize {
            self.lock().len / 2
        }

        fn capacity_frames(&self) -> usize {
            self.lock().buf.len() / 2
        }
    }

    struct RenderStream {
        client: IAudioClient3,
        queue: Arc<SampleQueue>,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    struct CaptureStream {
        client: IAudioClient3,
        queue: Arc<SampleQueue>,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl RenderStream {
        fn shutdown(&mut self) {
            let _ = unsafe { self.client.Stop() };
            self.stop.store(true, Ordering::SeqCst);
            self.queue.stop();
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    impl CaptureStream {
        fn shutdown(&mut self) {
            let _ = unsafe { self.client.Stop() };
            self.stop.store(true, Ordering::SeqCst);
            self.queue.stop();
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    /// The default render endpoint and its two streams.
    pub struct PlatformDevice {
        enumerator: IMMDeviceEnumerator,
        endpoint: IMMDevice,
        notify: IMMNotificationClient,
        changed: Arc<AtomicBool>,
        mix: WasapiFormat,
        /// `GetSharedModeEnginePeriod` values for `mix`; refreshed with it.
        engine_limits: Option<EnginePeriod>,
        /// The negotiated device period, for the capture-stall wait bound.
        period_ms: u32,
        render: Option<RenderStream>,
        capture: Option<CaptureStream>,
        render_underruns: Arc<AtomicU64>,
        capture_overruns: Arc<AtomicU64>,
        render_queue: Arc<SampleQueue>,
        /// MTA lifetime for the thread that opened the device. Declared last
        /// on purpose: struct fields drop in declaration order, and
        /// `CoUninitialize` must run only after every COM interface above has
        /// been released.
        _com: ComInit,
    }

    impl PlatformDevice {
        fn default_endpoint(enumerator: &IMMDeviceEnumerator) -> Result<IMMDevice, WasapiError> {
            unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eConsole) }
                .map_err(|error| unavailable("GetDefaultAudioEndpoint", error))
        }

        fn activate(endpoint: &IMMDevice, what: &str) -> Result<IAudioClient3, WasapiError> {
            unsafe { endpoint.Activate::<IAudioClient3>(CLSCTX_ALL, None) }
                .map_err(|error| com(what, error))
        }

        fn read_mix(client: &IAudioClient3) -> Result<WasapiFormat, WasapiError> {
            let format =
                unsafe { client.GetMixFormat() }.map_err(|error| com("GetMixFormat", error))?;
            let parsed = unsafe { parse_mix(format) };
            unsafe { CoTaskMemFree(Some(format.cast())) };
            parsed
        }

        /// Query the shared-mode engine period range for the client's format.
        /// The backend uses it to align the negotiated period before
        /// `InitializeSharedAudioStream`, whose `PeriodInFrames` must be an
        /// integral multiple of the fundamental and inside `[min, max]`.
        fn read_engine_period(client: &IAudioClient3) -> Result<EnginePeriod, WasapiError> {
            let format = unsafe { client.GetMixFormat() }
                .map_err(|error| com("GetMixFormat(engine period)", error))?;
            let mut default_frames = 0u32;
            let mut fundamental_frames = 0u32;
            let mut min_frames = 0u32;
            let mut max_frames = 0u32;
            let result = unsafe {
                client.GetSharedModeEnginePeriod(
                    format,
                    &mut default_frames,
                    &mut fundamental_frames,
                    &mut min_frames,
                    &mut max_frames,
                )
            };
            unsafe { CoTaskMemFree(Some(format.cast())) };
            result.map_err(|error| com("GetSharedModeEnginePeriod", error))?;
            Ok(EnginePeriod {
                default_frames,
                fundamental_frames,
                min_frames,
                max_frames,
            })
        }

        /// The last line of defence before `InitializeSharedAudioStream`: the
        /// backend must have aligned the negotiated period to this endpoint's
        /// reported range, so a mismatch is a named refusal rather than the
        /// driver's `AUDCLNT_E_INVALID_DEVICE_PERIOD`.
        fn validate_shared_period(&self, period_frames: u32) -> Result<(), WasapiError> {
            let limits = self.engine_limits.ok_or_else(|| WasapiError::Backend {
                detail: "the endpoint reported no shared-mode engine period".to_string(),
            })?;
            match limits.align(period_frames) {
                Some(aligned) if aligned == period_frames => Ok(()),
                Some(aligned) => Err(WasapiError::Backend {
                    detail: format!(
                        "the negotiated device period {period_frames} frames is not a valid engine period (nearest aligned {aligned}); the backend must align it before opening"
                    ),
                }),
                None => Err(WasapiError::Backend {
                    detail: format!(
                        "the engine period range {}..={} frames (fundamental {}) admits no period",
                        limits.min_frames, limits.max_frames, limits.fundamental_frames
                    ),
                }),
            }
        }
    }

    unsafe fn parse_mix(format: *const WAVEFORMATEX) -> Result<WasapiFormat, WasapiError> {
        if format.is_null() {
            return Err(WasapiError::MixFormatUnsupported {
                detail: "the endpoint returned a null mix format".to_string(),
            });
        }
        let base = *format;
        let float = match base.wFormatTag {
            WAVE_FORMAT_IEEE_FLOAT => true,
            WAVE_FORMAT_EXTENSIBLE => {
                // The 22-byte extension must be present before `SubFormat` is
                // read; a short/lying mix format would otherwise read past the
                // CoTaskMem allocation. Copy the packed field out first: a
                // direct reference to it would be misaligned.
                let cb_size = base.cbSize;
                if cb_size < 22 {
                    return Err(WasapiError::MixFormatUnsupported {
                        detail: format!("WAVE_FORMAT_EXTENSIBLE with cbSize {cb_size} (needs 22)"),
                    });
                }
                let extensible = format.cast::<WAVEFORMATEXTENSIBLE>();
                // WAVEFORMATEXTENSIBLE is `packed(1)`; read the GUID through
                // `addr_of!` so no unaligned reference is formed.
                let subtype = std::ptr::addr_of!((*extensible).SubFormat).read_unaligned();
                subtype == SUBTYPE_IEEE_FLOAT
            }
            _ => false,
        };
        Ok(WasapiFormat {
            rate: base.nSamplesPerSec,
            channels: base.nChannels,
            bits: base.wBitsPerSample,
            float,
        })
    }

    /// Hns (100 ns) units for a millisecond duration.
    fn hns(ms: u32) -> i64 {
        i64::from(ms) * 10_000
    }

    impl WasapiDevice for PlatformDevice {
        fn open_default() -> Result<Self, WasapiError> {
            let com_init = ComInit::new()?;
            let enumerator: IMMDeviceEnumerator = unsafe {
                CoCreateInstance(
                    &MMDeviceEnumerator,
                    None::<&windows::core::IUnknown>,
                    CLSCTX_ALL,
                )
            }
            .map_err(|error| unavailable("CoCreateInstance(MMDeviceEnumerator)", error))?;
            let endpoint = Self::default_endpoint(&enumerator)?;
            let probe = Self::activate(&endpoint, "IAudioClient3 (mix-format probe)")?;
            let mix = Self::read_mix(&probe)?;
            let engine_limits = Self::read_engine_period(&probe)?;
            let changed = Arc::new(AtomicBool::new(false));
            let notify: IMMNotificationClient = DefaultDeviceWatcher {
                changed: changed.clone(),
            }
            .into();
            unsafe { enumerator.RegisterEndpointNotificationCallback(&notify) }
                .map_err(|error| com("RegisterEndpointNotificationCallback", error))?;
            Ok(Self {
                enumerator,
                endpoint,
                notify,
                changed,
                mix,
                engine_limits: Some(engine_limits),
                period_ms: crate::negotiate::DEFAULT_PERIOD_MS,
                render: None,
                capture: None,
                render_underruns: Arc::new(AtomicU64::new(0)),
                capture_overruns: Arc::new(AtomicU64::new(0)),
                render_queue: SampleQueue::new(1),
                _com: com_init,
            })
        }

        fn mix_format(&self) -> WasapiFormat {
            self.mix
        }

        fn engine_period(&self) -> Option<EnginePeriod> {
            self.engine_limits
        }

        fn open_streams(&mut self, negotiated: &Negotiated) -> Result<(), WasapiError> {
            self.close();
            self.period_ms = negotiated.period_ms;
            let render_client = Self::activate(&self.endpoint, "IAudioClient3 (render)")?;
            let capture_client =
                Self::activate(&self.endpoint, "IAudioClient3 (loopback capture)")?;
            let format = unsafe { render_client.GetMixFormat() }
                .map_err(|error| com("GetMixFormat(render)", error))?;
            let fresh = unsafe { parse_mix(format) };
            let result = match fresh {
                Ok(fresh) => {
                    if fresh != self.mix {
                        Err(WasapiError::Backend {
                            detail: format!(
                                "the endpoint mix format changed while opening streams: {} Hz {} ch {} bit float={} (negotiated {} Hz)",
                                fresh.rate,
                                fresh.channels,
                                fresh.bits,
                                fresh.float,
                                negotiated.device_rate
                            ),
                        })
                    } else {
                        self.open_initialized(render_client, capture_client, negotiated, format)
                    }
                }
                Err(error) => Err(error),
            };
            unsafe { CoTaskMemFree(Some(format.cast())) };
            if let Err(error) = result {
                // A partial open (render started, capture refused) must not
                // leave a stream running behind the error.
                self.close();
                return Err(error);
            }
            Ok(())
        }

        fn close(&mut self) {
            if let Some(mut render) = self.render.take() {
                render.shutdown();
            }
            if let Some(mut capture) = self.capture.take() {
                capture.shutdown();
            }
        }

        fn capture_period(&mut self, out: &mut [f32]) -> Result<usize, WasapiError> {
            let capture = self.capture.as_ref().ok_or(WasapiError::Stopped)?;
            // The trait contract: wait up to two negotiated device periods.
            let timeout = Duration::from_millis(u64::from(self.period_ms.saturating_mul(2)));
            let samples = capture.queue.pop(out, timeout);
            Ok(samples / 2)
        }

        fn render_period(&mut self, input: &[f32]) -> Result<(), WasapiError> {
            let render = self.render.as_ref().ok_or(WasapiError::Stopped)?;
            // A bounded wait: a dead render thread must not deadlock the engine.
            let timeout = Duration::from_millis(50);
            if !render.queue.push_blocking(input, timeout) {
                return Err(WasapiError::Backend {
                    detail: "the render queue stayed full for 50 ms".to_string(),
                });
            }
            Ok(())
        }

        fn queued_render_frames(&self) -> usize {
            self.render_queue.queued_frames()
        }

        fn render_capacity_frames(&self) -> usize {
            self.render_queue.capacity_frames()
        }

        fn underrun_frames(&self) -> u64 {
            self.render_underruns.load(Ordering::Relaxed)
        }

        fn overrun_frames(&self) -> u64 {
            self.capture_overruns.load(Ordering::Relaxed)
        }

        fn device_change_pending(&mut self) -> bool {
            self.changed.swap(false, Ordering::SeqCst)
        }

        fn refresh(&mut self) -> Result<WasapiFormat, WasapiError> {
            self.close();
            let endpoint = Self::default_endpoint(&self.enumerator)?;
            let probe = Self::activate(&endpoint, "IAudioClient3 (mix-format probe)")?;
            let mix = Self::read_mix(&probe)?;
            let engine_limits = Self::read_engine_period(&probe)?;
            self.endpoint = endpoint;
            self.mix = mix;
            self.engine_limits = Some(engine_limits);
            Ok(mix)
        }
    }

    impl PlatformDevice {
        fn open_initialized(
            &mut self,
            render_client: IAudioClient3,
            capture_client: IAudioClient3,
            negotiated: &Negotiated,
            format: *const WAVEFORMATEX,
        ) -> Result<(), WasapiError> {
            let period_frames = negotiated.period_frames;
            let render_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
            let init = match negotiated.mode {
                crate::negotiate::WasapiMode::Shared => {
                    self.validate_shared_period(period_frames)?;
                    unsafe {
                        render_client.InitializeSharedAudioStream(
                            render_flags,
                            period_frames,
                            format,
                            None,
                        )
                    }
                }
                crate::negotiate::WasapiMode::Exclusive => unsafe {
                    render_client.Initialize(
                        windows::Win32::Media::Audio::AUDCLNT_SHAREMODE_EXCLUSIVE,
                        render_flags,
                        hns(negotiated.period_ms),
                        hns(negotiated.period_ms),
                        format,
                        None,
                    )
                },
            };
            init.map_err(|error| com("IAudioClient3::Initialize(render)", error))?;

            let buffer_frames = unsafe { render_client.GetBufferSize() }
                .map_err(|error| com("GetBufferSize(render)", error))?;
            let event = unsafe { CreateEventW(None, false, false, PCWSTR::null()) }
                .map_err(|error| com("CreateEventW(render)", error))?;
            unsafe { render_client.SetEventHandle(event) }
                .map_err(|error| com("SetEventHandle(render)", error))?;
            let render: IAudioRenderClient = unsafe { render_client.GetService() }
                .map_err(|error| com("GetService(IAudioRenderClient)", error))?;

            let render_queue = SampleQueue::new(buffer_frames as usize);
            self.render_queue = render_queue.clone();
            let stop = Arc::new(AtomicBool::new(false));
            let underruns = self.render_underruns.clone();
            let thread = {
                let client = MtaSend(render_client.clone());
                let render = MtaSend(render);
                let event = MtaSend(event);
                let queue = render_queue.clone();
                let stop = stop.clone();
                let underruns = underruns.clone();
                thread::Builder::new()
                    .name("abras-wasapi-render".to_string())
                    .spawn(move || {
                        render_thread(
                            client.into_inner(),
                            render.into_inner(),
                            event.into_inner(),
                            buffer_frames,
                            queue,
                            stop,
                            underruns,
                        );
                    })
                    .map_err(|error| WasapiError::Backend {
                        detail: format!("could not spawn the render thread: {error}"),
                    })?
            };
            self.render = Some(RenderStream {
                client: render_client.clone(),
                queue: render_queue,
                stop,
                thread: Some(thread),
            });

            let capture_duration = hns(negotiated.period_ms.saturating_mul(2));
            unsafe {
                capture_client.Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_LOOPBACK,
                    capture_duration,
                    0,
                    format,
                    None,
                )
            }
            .map_err(|error| com("IAudioClient3::Initialize(loopback capture)", error))?;
            let capture_frames = unsafe { capture_client.GetBufferSize() }
                .map_err(|error| com("GetBufferSize(capture)", error))?;
            let capture: IAudioCaptureClient = unsafe { capture_client.GetService() }
                .map_err(|error| com("GetService(IAudioCaptureClient)", error))?;
            let capture_queue = SampleQueue::new(
                (capture_frames as usize).max((period_frames as usize) * CAPTURE_QUEUE_PERIODS),
            );
            let capture_stop = Arc::new(AtomicBool::new(false));
            let overruns = self.capture_overruns.clone();
            let capture_handle = {
                let capture = MtaSend(capture);
                let queue = capture_queue.clone();
                let stop = capture_stop.clone();
                let overruns = overruns.clone();
                thread::Builder::new()
                    .name("abras-wasapi-capture".to_string())
                    .spawn(move || {
                        capture_thread(capture.into_inner(), queue, stop, overruns);
                    })
                    .map_err(|error| WasapiError::Backend {
                        detail: format!("could not spawn the capture thread: {error}"),
                    })?
            };
            self.capture = Some(CaptureStream {
                client: capture_client.clone(),
                queue: capture_queue,
                stop: capture_stop,
                thread: Some(capture_handle),
            });

            // Start after both threads exist so the first event is consumed.
            unsafe { capture_client.Start() }
                .map_err(|error| com("Start(loopback capture)", error))?;
            unsafe { render_client.Start() }.map_err(|error| com("Start(render)", error))?;
            Ok(())
        }
    }

    fn render_thread(
        client: IAudioClient3,
        render: IAudioRenderClient,
        event: HANDLE,
        buffer_frames: u32,
        queue: Arc<SampleQueue>,
        stop: Arc<AtomicBool>,
        underruns: Arc<AtomicU64>,
    ) {
        let _com = match ComInit::new() {
            Ok(com) => com,
            Err(_) => return,
        };
        loop {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            let wait = unsafe { WaitForSingleObject(event, RENDER_WAIT_MS) };
            if wait != WAIT_OBJECT_0 {
                continue;
            }
            loop {
                let Ok(padding) = (unsafe { client.GetCurrentPadding() }) else {
                    break;
                };
                let available = buffer_frames.saturating_sub(padding);
                if available == 0 {
                    break;
                }
                let Ok(raw) = (unsafe { render.GetBuffer(available) }) else {
                    break;
                };
                // SAFETY: GetBuffer returns `available` writable interleaved
                // f32 stereo frames in the endpoint's mix format.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(raw.cast::<f32>(), available as usize * 2)
                };
                let got = queue.pop(dst, Duration::ZERO) / 2;
                if got < available as usize {
                    dst[got * 2..].fill(0.0);
                    underruns.fetch_add((available as usize - got) as u64, Ordering::Relaxed);
                }
                // Zero flags: the buffer was filled (silence where starved).
                let _ = unsafe { render.ReleaseBuffer(available, 0) };
            }
        }
        // The event handle belongs to this thread once the stream is open; the
        // client has been stopped before `stop` is set.
        let _ = unsafe { CloseHandle(event) };
    }

    fn capture_thread(
        capture: IAudioCaptureClient,
        queue: Arc<SampleQueue>,
        stop: Arc<AtomicBool>,
        overruns: Arc<AtomicU64>,
    ) {
        let _com = match ComInit::new() {
            Ok(com) => com,
            Err(_) => return,
        };
        while !stop.load(Ordering::SeqCst) {
            loop {
                let Ok(packet) = (unsafe { capture.GetNextPacketSize() }) else {
                    break;
                };
                if packet == 0 {
                    break;
                }
                let mut data: *mut u8 = ptr::null_mut();
                let mut frames = 0u32;
                let mut flags = 0u32;
                let got =
                    unsafe { capture.GetBuffer(&mut data, &mut frames, &mut flags, None, None) };
                if got.is_err() {
                    break;
                }
                let silent = flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0;
                if frames > 0 {
                    if silent || data.is_null() {
                        queue.push_drop_oldest(None, frames as usize, &overruns);
                    } else {
                        // SAFETY: the capture buffer holds `frames` interleaved
                        // f32 stereo frames in the endpoint's mix format.
                        let samples = unsafe {
                            std::slice::from_raw_parts(data.cast::<f32>(), frames as usize * 2)
                        };
                        queue.push_drop_oldest(Some(samples), frames as usize, &overruns);
                    }
                }
                let _ = unsafe { capture.ReleaseBuffer(frames) };
            }
            thread::sleep(CAPTURE_POLL);
        }
    }

    impl Drop for PlatformDevice {
        fn drop(&mut self) {
            self.close();
            let _ = unsafe {
                self.enumerator
                    .UnregisterEndpointNotificationCallback(&self.notify)
            };
        }
    }
}

#[cfg(windows)]
pub use windows_impl::PlatformDevice;

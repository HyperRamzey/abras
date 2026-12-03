//! Host-side test doubles: an in-memory `IBStream`, a parameter-change list
//! and a stereo bus holder whose channel-pointer array has a stable address.

#![allow(dead_code)]

#[cfg(unix)]
pub mod mock_relay;

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;
use std::slice;

use vst3::{Class, ComPtr, ComWrapper, Steinberg::Vst::*, Steinberg::*};

/// An `IBStream` over a byte vector. Used for `getState`/`setState` and
/// `setComponentState` round-trips.
pub struct MemoryStream {
    data: RefCell<Vec<u8>>,
    position: RefCell<usize>,
}

impl MemoryStream {
    pub fn new() -> Self {
        Self::from_bytes(&[])
    }

    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            data: RefCell::new(bytes.to_vec()),
            position: RefCell::new(0),
        }
    }

    pub fn bytes(&self) -> Vec<u8> {
        self.data.borrow().clone()
    }
}

impl Default for MemoryStream {
    fn default() -> Self {
        Self::new()
    }
}

impl Class for MemoryStream {
    type Interfaces = (IBStream,);
}

impl IBStreamTrait for MemoryStream {
    unsafe fn read(&self, buffer: *mut c_void, num_bytes: int32, num_read: *mut int32) -> tresult {
        if buffer.is_null() || num_read.is_null() || num_bytes < 0 {
            return kInvalidArgument;
        }
        let position = *self.position.borrow();
        let data = self.data.borrow();
        let take = data.len().saturating_sub(position).min(num_bytes as usize);
        if take > 0 {
            // SAFETY: `buffer` was checked non-null and `take` bytes are
            // writable per the IBStream contract.
            unsafe {
                ptr::copy_nonoverlapping(data[position..].as_ptr(), buffer as *mut u8, take);
            }
        }
        self.position.replace(position + take);
        // SAFETY: `num_read` was checked non-null above.
        unsafe { *num_read = take as int32 };
        kResultOk
    }

    unsafe fn write(
        &self,
        buffer: *mut c_void,
        num_bytes: int32,
        num_written: *mut int32,
    ) -> tresult {
        if buffer.is_null() || num_written.is_null() || num_bytes < 0 {
            return kInvalidArgument;
        }
        let position = *self.position.borrow();
        let take = num_bytes as usize;
        let mut data = self.data.borrow_mut();
        if position + take > data.len() {
            data.resize(position + take, 0);
        }
        // SAFETY: `buffer` was checked non-null and `take` bytes are readable.
        let source = unsafe { slice::from_raw_parts(buffer as *const u8, take) };
        data[position..position + take].copy_from_slice(source);
        self.position.replace(position + take);
        // SAFETY: `num_written` was checked non-null above.
        unsafe { *num_written = take as int32 };
        kResultOk
    }

    unsafe fn seek(&self, pos: int64, mode: int32, result: *mut int64) -> tresult {
        let position = *self.position.borrow() as i64;
        let length = self.data.borrow().len() as i64;
        let target = match mode as IBStream_::IStreamSeekMode {
            IBStream_::IStreamSeekMode_::kIBSeekSet => pos,
            IBStream_::IStreamSeekMode_::kIBSeekCur => position + pos,
            IBStream_::IStreamSeekMode_::kIBSeekEnd => length + pos,
            _ => return kInvalidArgument,
        };
        if target < 0 {
            return kInvalidArgument;
        }
        self.position.replace(target as usize);
        if !result.is_null() {
            // SAFETY: `result` is non-null, checked here, and writable.
            unsafe { *result = target };
        }
        kResultOk
    }

    unsafe fn tell(&self, pos: *mut int64) -> tresult {
        if pos.is_null() {
            return kInvalidArgument;
        }
        // SAFETY: `pos` is non-null (checked above) and writable.
        unsafe { *pos = *self.position.borrow() as i64 };
        kResultOk
    }
}

/// An `IBStream` that refuses every operation. Pins the ABI error mapping:
/// a host stream that cannot be read or written is a failure, never a panic.
pub struct RefusingStream;

impl Class for RefusingStream {
    type Interfaces = (IBStream,);
}

impl IBStreamTrait for RefusingStream {
    unsafe fn read(
        &self,
        _buffer: *mut c_void,
        _num_bytes: int32,
        _num_read: *mut int32,
    ) -> tresult {
        kResultFalse
    }

    unsafe fn write(
        &self,
        _buffer: *mut c_void,
        _num_bytes: int32,
        _num_written: *mut int32,
    ) -> tresult {
        kResultFalse
    }

    unsafe fn seek(&self, _pos: int64, _mode: int32, _result: *mut int64) -> tresult {
        kResultFalse
    }

    unsafe fn tell(&self, _pos: *mut int64) -> tresult {
        kResultFalse
    }
}

/// One parameter queue with fixed points; `getPoint` only reads, like a host
/// feeding automation into `process`.
pub struct TestQueue {
    id: ParamID,
    points: RefCell<Vec<(int32, ParamValue)>>,
}

impl Class for TestQueue {
    type Interfaces = (IParamValueQueue,);
}

impl IParamValueQueueTrait for TestQueue {
    unsafe fn getParameterId(&self) -> ParamID {
        self.id
    }

    unsafe fn getPointCount(&self) -> int32 {
        self.points.borrow().len() as int32
    }

    unsafe fn getPoint(
        &self,
        index: int32,
        sample_offset: *mut int32,
        value: *mut ParamValue,
    ) -> tresult {
        if sample_offset.is_null() || value.is_null() || index < 0 {
            return kInvalidArgument;
        }
        let points = self.points.borrow();
        let Some(&(offset, plain)) = points.get(index as usize) else {
            return kInvalidArgument;
        };
        // SAFETY: both out-pointers were checked non-null above.
        unsafe {
            *sample_offset = offset;
            *value = plain;
        }
        kResultTrue
    }

    unsafe fn addPoint(
        &self,
        _sample_offset: int32,
        _value: ParamValue,
        _index: *mut int32,
    ) -> tresult {
        kNotImplemented
    }
}

/// Build a queue owning its points.
pub fn test_queue(id: ParamID, points: &[(int32, ParamValue)]) -> ComPtr<IParamValueQueue> {
    ComWrapper::new(TestQueue {
        id,
        points: RefCell::new(points.to_vec()),
    })
    .to_com_ptr::<IParamValueQueue>()
    .expect("IParamValueQueue")
}

/// A parameter-change list over prebuilt queues.
pub struct TestChanges {
    queues: Vec<ComPtr<IParamValueQueue>>,
}

impl Class for TestChanges {
    type Interfaces = (IParameterChanges,);
}

impl IParameterChangesTrait for TestChanges {
    unsafe fn getParameterCount(&self) -> int32 {
        self.queues.len() as int32
    }

    unsafe fn getParameterData(&self, index: int32) -> *mut IParamValueQueue {
        self.queues
            .get(index as usize)
            .map_or(ptr::null_mut(), ComPtr::as_ptr)
    }

    unsafe fn addParameterData(
        &self,
        _id: *const ParamID,
        _index: *mut int32,
    ) -> *mut IParamValueQueue {
        ptr::null_mut()
    }
}

/// Build a parameter-change list. Keep the wrapper alive for the call.
pub fn test_changes(queues: Vec<ComPtr<IParamValueQueue>>) -> ComWrapper<TestChanges> {
    ComWrapper::new(TestChanges { queues })
}

/// A stereo bus whose channel-pointer array lives in a `Box`, so the address
/// stored in `AudioBusBuffers` stays valid when the holder is moved.
pub struct BusBuffers {
    pub channels: [Vec<f32>; 2],
    pointers: Box<[*mut f32; 2]>,
    pub info: AudioBusBuffers,
}

impl BusBuffers {
    pub fn new(frames: usize) -> Self {
        Self::with_silence(frames, 0)
    }

    pub fn with_silence(frames: usize, silence_flags: u64) -> Self {
        let mut channels = [vec![0.0f32; frames], vec![0.0f32; frames]];
        let mut pointers = Box::new([channels[0].as_mut_ptr(), channels[1].as_mut_ptr()]);
        let info = AudioBusBuffers {
            numChannels: 2,
            silenceFlags: silence_flags,
            __field0: AudioBusBuffers__type0 {
                channelBuffers32: pointers.as_mut_ptr(),
            },
        };
        Self {
            channels,
            pointers,
            info,
        }
    }
}

/// A `ProcessData` for one stereo in / stereo out block.
///
/// # Safety
/// The caller must keep `input`, `output` and the change list alive for the
/// duration of the `process` call and must not move them.
pub unsafe fn process_data(
    frames: usize,
    input: &mut BusBuffers,
    output: &mut BusBuffers,
    changes: *mut IParameterChanges,
) -> ProcessData {
    ProcessData {
        processMode: ProcessModes_::kRealtime as int32,
        symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
        numSamples: frames as int32,
        numInputs: 1,
        numOutputs: 1,
        inputs: &mut input.info,
        outputs: &mut output.info,
        inputParameterChanges: changes,
        outputParameterChanges: ptr::null_mut(),
        inputEvents: ptr::null_mut(),
        outputEvents: ptr::null_mut(),
        processContext: ptr::null_mut(),
    }
}

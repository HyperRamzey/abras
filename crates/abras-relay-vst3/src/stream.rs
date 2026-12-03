//! Small ABI helpers shared by the component and the controller: fixed-size
//! VST 3 strings and whole-blob `IBStream` reads/writes.
//!
//! These run on the host's state/setup threads only, never on the audio
//! thread, so allocating a `Vec` for a state blob is fine here.

use std::ffi::{CString, c_char, c_void};

use vst3::{ComRef, Steinberg::Vst::*, Steinberg::*};

/// Upper bound on a state blob read from the host (4 MiB). The relay state is
/// a few hundred bytes; a larger blob is a host bug, not a preset.
const MAX_STATE_BYTES: usize = 4 << 20;

/// Copy a UTF-8 string into a fixed `char8` field, always NUL-terminating.
pub(crate) fn copy_cstring(src: &str, dst: &mut [c_char]) {
    let c_string = CString::new(src).unwrap_or_else(|_| CString::default());
    let bytes = c_string.as_bytes_with_nul();

    for (byte, slot) in bytes.iter().zip(dst.iter_mut()) {
        *slot = *byte as c_char;
    }

    if bytes.len() > dst.len()
        && let Some(last) = dst.last_mut()
    {
        *last = 0;
    }
}

/// Copy a UTF-8 string into a fixed `char16` field, always NUL-terminating.
pub(crate) fn copy_wstring(src: &str, dst: &mut [TChar]) {
    let mut len = 0;
    for (unit, slot) in src.encode_utf16().zip(dst.iter_mut()) {
        *slot = unit as TChar;
        len += 1;
    }

    if len < dst.len() {
        dst[len] = 0;
    } else if let Some(last) = dst.last_mut() {
        *last = 0;
    }
}

/// Length of a NUL-terminated `char16` string supplied by the host.
///
/// # Safety
/// `string` must point to a valid NUL-terminated UTF-16 buffer.
pub(crate) unsafe fn len_wstring(string: *const TChar) -> usize {
    let mut len = 0;
    // SAFETY: the caller guarantees `string` is a valid NUL-terminated buffer,
    // so every read up to the terminator is in bounds.
    while unsafe { *string.add(len) } != 0 {
        len += 1;
    }
    len
}

/// Read an `IBStream` to its end. `None` means the host stream refused a read
/// or the blob exceeded [`MAX_STATE_BYTES`].
///
/// # Safety
/// `stream` must be null or a valid `IBStream` interface pointer.
pub(crate) unsafe fn read_stream(stream: *mut IBStream) -> Option<Vec<u8>> {
    // SAFETY: the caller guarantees `stream` is null or a live IBStream.
    let stream = unsafe { ComRef::from_raw(stream) }?;
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let mut read: int32 = 0;
        // SAFETY: `stream` is live and `chunk` is a writable buffer of
        // `chunk.len()` bytes.
        let result = unsafe {
            stream.read(
                chunk.as_mut_ptr() as *mut c_void,
                chunk.len() as int32,
                &mut read,
            )
        };
        if result != kResultOk {
            return None;
        }
        if read <= 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..read as usize]);
        if bytes.len() > MAX_STATE_BYTES {
            return None;
        }
    }
    Some(bytes)
}

/// Read an `IBStream` and decode it as UTF-8.
///
/// # Safety
/// `stream` must be null or a valid `IBStream` interface pointer.
pub(crate) unsafe fn read_stream_string(stream: *mut IBStream) -> Option<String> {
    // SAFETY: forwarded from this function's caller.
    let bytes = unsafe { read_stream(stream) }?;
    String::from_utf8(bytes).ok()
}

/// Write a whole byte slice to an `IBStream`, handling short writes.
///
/// # Safety
/// `stream` must be null or a valid `IBStream` interface pointer.
pub(crate) unsafe fn write_stream(stream: *mut IBStream, bytes: &[u8]) -> bool {
    // SAFETY: the caller guarantees `stream` is null or a live IBStream.
    let Some(stream) = (unsafe { ComRef::from_raw(stream) }) else {
        return false;
    };
    let mut written_total = 0usize;
    while written_total < bytes.len() {
        let mut written: int32 = 0;
        // SAFETY: `stream` is live and the tail slice is readable for the
        // advertised length.
        let result = unsafe {
            stream.write(
                bytes[written_total..].as_ptr() as *mut c_void,
                (bytes.len() - written_total) as int32,
                &mut written,
            )
        };
        if result != kResultOk || written <= 0 {
            return false;
        }
        written_total += written as usize;
    }
    true
}

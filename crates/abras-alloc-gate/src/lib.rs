//! Test-only counting global allocator for `abras-pipewire`'s K1/K3 gate.
//!
//! `abras-pipewire` carries `#![forbid(unsafe_code)]`, and implementing
//! [`GlobalAlloc`] is `unsafe`. This dev-dependency exists so that the unsafe
//! implementation lives in its own crate while the library's `#[cfg(test)]`
//! module keeps private access to the internals it measures: that module calls
//! only the safe [`arm`]/[`disarm`] API and (optionally) declares the
//! `#[global_allocator]` static, which is itself safe code.
//!
//! The counter is thread-local and counts only while the measuring thread has
//! armed it, so parallel lib tests and the harness's own threads cannot pollute
//! the count. Both thread-local `Cell`s are `const`-initialized: arming and
//! counting never allocate and have no destructor, so the instrumentation does
//! not perturb the measurement it performs.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// A `System` pass-through that counts allocations on armed threads.
pub struct CountingAllocator;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<u64> = const { Cell::new(0) };
}

impl CountingAllocator {
    fn note() {
        if ARMED.try_with(Cell::get).unwrap_or(false) {
            let _ = COUNT.try_with(|count| count.set(count.get() + 1));
        }
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::note();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::note();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::note();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Zero this thread's counter and start counting its allocations.
pub fn arm() {
    COUNT.with(|count| count.set(0));
    ARMED.with(|armed| armed.set(true));
}

/// Stop counting and return the allocations observed since [`arm`].
pub fn disarm() -> u64 {
    ARMED.with(|armed| armed.set(false));
    COUNT.with(Cell::get)
}

/// The allocator to install with `#[global_allocator]`. A value, not the type,
/// so the declaring crate needs no `unsafe` token either.
pub const GLOBAL: CountingAllocator = CountingAllocator;

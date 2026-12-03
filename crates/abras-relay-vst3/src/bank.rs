//! Lock-free host-visible parameter values for the VST 3 component.
//!
//! VST 3 keeps `getState`/`setState` legal while the processor is active, so
//! the component state path cannot borrow the live [`ShellCore`]: the audio
//! thread owns it for the duration of `process`. The bank is the split the
//! CLAP shell already uses — plain atomics the audio thread publishes every
//! applied change into and the host thread reads for `getState`, with a
//! version counter that tells a pending state blob whether it is still newer
//! than the parameters.
//!
//! The stored values are the core's representation (selector indices, one bit
//! for booleans), not VST 3 normalized values: `bridge::decode`/`encode` are
//! the only place the host scale exists.
//!
//! [`ShellCore`]: abras_relay_plugin::ShellCore

use std::sync::atomic::{AtomicU32, Ordering};

use abras_relay_plugin::ParamId;

/// The four relay parameters, kept as atomics because the audio thread writes
/// them at block boundaries while the host thread reads them for `getState`.
#[derive(Debug)]
pub(crate) struct ParamBank {
    room: AtomicU32,
    head: AtomicU32,
    meter: AtomicU32,
    bypass: AtomicU32,
    /// Bumped by every value change, from either thread. A pending state blob
    /// is only replayed at activation if nothing changed after it was loaded,
    /// so stale host state never overwrites newer parameter values.
    version: AtomicU32,
}

impl Default for ParamBank {
    fn default() -> Self {
        // The core's defaults: room/head step 0, metering on, bypass off.
        Self {
            room: AtomicU32::new(0),
            head: AtomicU32::new(0),
            meter: AtomicU32::new(1),
            bypass: AtomicU32::new(0),
            version: AtomicU32::new(0),
        }
    }
}

impl ParamBank {
    #[must_use]
    pub(crate) fn get(&self, id: ParamId) -> u32 {
        match id {
            ParamId::Room => self.room.load(Ordering::Acquire),
            ParamId::Head => self.head.load(Ordering::Acquire),
            ParamId::Meter => self.meter.load(Ordering::Acquire),
            ParamId::Bypass => self.bypass.load(Ordering::Acquire),
        }
    }

    /// Store a value, clamping a boolean to one bit. Realtime-safe: atomics
    /// only, no allocation and no lock.
    pub(crate) fn set(&self, id: ParamId, value: u32) {
        let value = match id {
            ParamId::Meter | ParamId::Bypass => u32::from(value != 0),
            ParamId::Room | ParamId::Head => value,
        };
        match id {
            ParamId::Room => self.room.store(value, Ordering::Release),
            ParamId::Head => self.head.store(value, Ordering::Release),
            ParamId::Meter => self.meter.store(value, Ordering::Release),
            ParamId::Bypass => self.bypass.store(value, Ordering::Release),
        }
        self.version.fetch_add(1, Ordering::Release);
    }

    /// The current change counter; see [`ParamBank::version`].
    #[must_use]
    pub(crate) fn version(&self) -> u32 {
        self.version.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_core() {
        let bank = ParamBank::default();
        assert_eq!(bank.get(ParamId::Room), 0);
        assert_eq!(bank.get(ParamId::Head), 0);
        assert_eq!(bank.get(ParamId::Meter), 1);
        assert_eq!(bank.get(ParamId::Bypass), 0);
        assert_eq!(bank.version(), 0);
    }

    #[test]
    fn booleans_are_one_bit_and_every_change_bumps_the_version() {
        let bank = ParamBank::default();
        bank.set(ParamId::Bypass, 7);
        assert_eq!(bank.get(ParamId::Bypass), 1);
        assert_eq!(bank.version(), 1);
        bank.set(ParamId::Bypass, 0);
        assert_eq!(bank.get(ParamId::Bypass), 0);
        assert_eq!(bank.version(), 2);
        // Selector steps pass through unclamped; the worker validates them
        // against the live source list.
        bank.set(ParamId::Room, 63);
        assert_eq!(bank.get(ParamId::Room), 63);
    }
}

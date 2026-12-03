//! Host-facing parameter model.
//!
//! The four relay parameters are the room, the head, the meter subscription and
//! bypass. Rooms and heads are *stepped* parameters whose count comes from the
//! daemon's `list_sources`; the shells publish them to their host in whatever
//! way the format requires (CLAP param events, VST3 `IEditController`). The
//! audio thread only ever performs an atomic store here; the worker thread
//! reads the atomics off the realtime path, resolves the index against the
//! latest source list and coalesces the result into one `set_room`/`set_head`
//! command per change.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use abras_relay_protocol::wire::Sources;

/// Default meter subscription rate on the control plane.
pub const METER_HZ: u32 = 30;

/// One parameter the shells expose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamId {
    Room,
    Head,
    Meter,
    Bypass,
}

impl ParamId {
    pub const ALL: [Self; 4] = [Self::Room, Self::Head, Self::Meter, Self::Bypass];

    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Self::Room => "room",
            Self::Head => "head",
            Self::Meter => "meter",
            Self::Bypass => "bypass",
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Room => "Room",
            Self::Head => "Head",
            Self::Meter => "Meter",
            Self::Bypass => "Bypass",
        }
    }

    #[must_use]
    pub fn is_bool(self) -> bool {
        matches!(self, Self::Meter | Self::Bypass)
    }
}

/// How a host should render the parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// An index into `list_sources`.
    Stepped,
    /// Off/on.
    Bool,
}

/// A snapshot of one parameter for the shell's `params` extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamDesc {
    pub id: ParamId,
    pub name: &'static str,
    pub kind: ParamKind,
    /// Current value (index for stepped, 0/1 for bool).
    pub value: u32,
    pub default_value: u32,
    /// Number of steps; `0` for a boolean, which is `0..=1`.
    pub count: u32,
}

/// Index stored when a restore named an id before `list_sources` arrived.
pub(crate) const EXPLICIT_ID: u32 = u32::MAX;

/// The room/head ids last applied (or requested by a restore). Kept behind a
/// mutex because only non-realtime threads touch it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Selection {
    pub room_id: Option<String>,
    pub head_id: Option<String>,
}

/// The four parameter atomics plus the selection/state behind them.
pub(crate) struct ParamState {
    pub room_index: AtomicU32,
    pub head_index: AtomicU32,
    pub meter: AtomicU32,
    pub bypass: AtomicU32,
    pub selection: Mutex<Selection>,
    pub sources: Mutex<Sources>,
}

impl Default for ParamState {
    fn default() -> Self {
        Self {
            room_index: AtomicU32::new(0),
            head_index: AtomicU32::new(0),
            meter: AtomicU32::new(1),
            bypass: AtomicU32::new(0),
            selection: Mutex::new(Selection::default()),
            sources: Mutex::new(Sources::default()),
        }
    }
}

impl ParamState {
    /// Clone the host-visible parameter values, selection and source list.
    /// Used when an activation builds a fresh shared state but the host's
    /// settings must survive it.
    pub(crate) fn copy(&self) -> Self {
        let copy = Self::default();
        copy.room_index
            .store(self.room_index.load(Ordering::Relaxed), Ordering::Relaxed);
        copy.head_index
            .store(self.head_index.load(Ordering::Relaxed), Ordering::Relaxed);
        copy.meter
            .store(self.meter.load(Ordering::Relaxed), Ordering::Relaxed);
        copy.bypass
            .store(self.bypass.load(Ordering::Relaxed), Ordering::Relaxed);
        copy.replace_selection(self.selection_snapshot());
        copy.replace_sources(self.sources_snapshot());
        copy
    }

    /// Realtime-safe: only atomic stores. A boolean is clamped to 0/1; stepped
    /// values are stored as given and validated by the worker against the
    /// source list.
    pub fn set(&self, id: ParamId, value: u32) {
        match id {
            ParamId::Room => self.room_index.store(value, Ordering::Release),
            ParamId::Head => self.head_index.store(value, Ordering::Release),
            ParamId::Meter => self.meter.store(u32::from(value != 0), Ordering::Release),
            ParamId::Bypass => self.bypass.store(u32::from(value != 0), Ordering::Release),
        }
    }

    #[must_use]
    pub fn bypassed(&self) -> bool {
        self.bypass.load(Ordering::Acquire) != 0
    }

    #[must_use]
    pub fn metering(&self) -> bool {
        self.meter.load(Ordering::Acquire) != 0
    }

    #[must_use]
    pub fn room_index(&self) -> u32 {
        self.room_index.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn head_index(&self) -> u32 {
        self.head_index.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn sources_snapshot(&self) -> Sources {
        self.sources
            .lock()
            .map(|sources| sources.clone())
            .unwrap_or_default()
    }

    pub(crate) fn replace_sources(&self, sources: Sources) {
        if let Ok(mut slot) = self.sources.lock() {
            *slot = sources;
        }
    }

    #[must_use]
    pub fn selection_snapshot(&self) -> Selection {
        self.selection
            .lock()
            .map(|selection| selection.clone())
            .unwrap_or_default()
    }

    pub(crate) fn replace_selection(&self, selection: Selection) {
        if let Ok(mut slot) = self.selection.lock() {
            *slot = selection;
        }
    }

    #[must_use]
    pub fn value(&self, id: ParamId) -> u32 {
        match id {
            ParamId::Room => {
                let index = self.room_index();
                if index != EXPLICIT_ID {
                    return index;
                }
                let selection = self.selection_snapshot();
                let sources = self.sources_snapshot();
                selection
                    .room_id
                    .as_deref()
                    .and_then(|id| sources.rooms.iter().position(|room| room.id == id))
                    .map_or(0, |index| index as u32)
            }
            ParamId::Head => {
                let index = self.head_index();
                if index != EXPLICIT_ID {
                    return index;
                }
                let selection = self.selection_snapshot();
                let sources = self.sources_snapshot();
                selection
                    .head_id
                    .as_deref()
                    .and_then(|id| sources.heads.iter().position(|head| head.id == id))
                    .map_or(0, |index| index as u32)
            }
            ParamId::Meter => u32::from(self.metering()),
            ParamId::Bypass => u32::from(self.bypassed()),
        }
    }

    #[must_use]
    pub fn descriptor(&self, id: ParamId, sources: &Sources) -> ParamDesc {
        match id {
            ParamId::Room => ParamDesc {
                id,
                name: id.name(),
                kind: ParamKind::Stepped,
                value: self.value(id),
                default_value: 0,
                count: sources.rooms.len().max(1) as u32,
            },
            ParamId::Head => ParamDesc {
                id,
                name: id.name(),
                kind: ParamKind::Stepped,
                value: self.value(id),
                default_value: 0,
                count: sources.heads.len().max(1) as u32,
            },
            ParamId::Meter => ParamDesc {
                id,
                name: id.name(),
                kind: ParamKind::Bool,
                value: self.value(id),
                default_value: 1,
                count: 0,
            },
            ParamId::Bypass => ParamDesc {
                id,
                name: id.name(),
                kind: ParamKind::Bool,
                value: self.value(id),
                default_value: 0,
                count: 0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_relay_protocol::wire::{HeadEntry, RoomEntry};

    fn sources() -> Sources {
        Sources {
            rooms: vec![
                RoomEntry {
                    id: "anechoic".into(),
                    label: "Anechoic".into(),
                },
                RoomEntry {
                    id: "studio".into(),
                    label: "Studio".into(),
                },
            ],
            heads: vec![HeadEntry {
                id: "synth".into(),
                kind: "synth".into(),
            }],
        }
    }

    #[test]
    fn boolean_parameters_clamp_to_one_bit() {
        let params = ParamState::default();
        params.set(ParamId::Bypass, 99);
        assert_eq!(params.value(ParamId::Bypass), 1);
        params.set(ParamId::Bypass, 0);
        assert_eq!(params.value(ParamId::Bypass), 0);
        params.set(ParamId::Meter, 0);
        assert_eq!(params.value(ParamId::Meter), 0);
    }

    #[test]
    fn a_stepped_value_resolves_against_the_source_list() {
        let params = ParamState::default();
        params.replace_sources(sources());
        params.set(ParamId::Room, 1);
        assert_eq!(params.value(ParamId::Room), 1);
        let desc = params.descriptor(ParamId::Room, &sources());
        assert_eq!(desc.count, 2);
        assert_eq!(desc.kind, ParamKind::Stepped);
    }

    #[test]
    fn an_explicit_id_maps_back_to_its_index() {
        let params = ParamState::default();
        params.replace_sources(sources());
        params.replace_selection(Selection {
            room_id: Some("studio".into()),
            head_id: Some("synth".into()),
        });
        params.set(ParamId::Room, EXPLICIT_ID);
        params.set(ParamId::Head, EXPLICIT_ID);
        assert_eq!(params.value(ParamId::Room), 1);
        assert_eq!(params.value(ParamId::Head), 0);
    }
}

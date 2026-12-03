//! Host-format mapping for the four relay parameters.
//!
//! `abras-relay-plugin` owns the parameter semantics (what a stepped value
//! means, how a boolean clamps, when a change coalesces into one daemon
//! command). This module only translates between that model and CLAP:
//! numeric ids, plain values, flags and display strings.

#[cfg(any(test, debug_assertions))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use abras_relay_plugin::{ParamDesc, ParamId, ParamKind};
use abras_relay_protocol::wire::Sources;
use clack_plugin::utils::ClapId;

/// Number of parameters the shell exposes.
pub const PARAM_COUNT: u32 = 4;

/// The CLAP id for a relay parameter. Stable for the life of the plugin: the
/// order of [`ParamId::ALL`] is the host-visible id space.
#[must_use]
pub fn clap_id(id: ParamId) -> ClapId {
    let index = ParamId::ALL
        .iter()
        .position(|candidate| *candidate == id)
        .expect("every ParamId is in ParamId::ALL") as u32;
    ClapId::new(index)
}

/// `ABRAS_SABOTAGE_CLAP_ALIAS_UNKNOWN_ID`: alias every id outside the four
/// relay parameters to [`ParamId::Bypass`], so the shell's unknown-id
/// filtering can be shown to matter. Dev/test only: the shipped release stub
/// below is a constant `false` and the switch name is not compiled into it.
/// Read once, before the first host call.
#[cfg(any(test, debug_assertions))]
const SABOTAGE_CLAP_ALIAS_UNKNOWN_ID: &str = "ABRAS_SABOTAGE_CLAP_ALIAS_UNKNOWN_ID";

#[cfg(any(test, debug_assertions))]
fn alias_unknown_id_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var(SABOTAGE_CLAP_ALIAS_UNKNOWN_ID)
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Release-build stub: no environment read and no switch can arm.
#[cfg(not(any(test, debug_assertions)))]
fn alias_unknown_id_sabotage() -> bool {
    false
}

/// Force the switch through its `OnceLock` on the host main thread; see
/// `warm_sabotage_switches` in the crate root.
pub fn warm_sabotage_switch() {
    let _ = alias_unknown_id_sabotage();
}

/// Map a host parameter id back to the relay parameter, if it is ours.
#[must_use]
pub fn from_clap_id(id: ClapId) -> Option<ParamId> {
    match from_index(id.get()) {
        Some(id) => Some(id),
        // Sabotage: alias a foreign id instead of refusing it.
        None if alias_unknown_id_sabotage() => Some(ParamId::Bypass),
        None => None,
    }
}

/// Map a parameter index (0..[`PARAM_COUNT`]) to the relay parameter.
#[must_use]
pub fn from_index(index: u32) -> Option<ParamId> {
    ParamId::ALL.get(index as usize).copied()
}

/// The number of selectable steps for a stepped parameter (the room/head
/// source list length, at least one), and `2` for a boolean.
#[must_use]
pub fn step_count(id: ParamId, sources: &Sources) -> u32 {
    match id {
        ParamId::Room => sources.rooms.len().max(1) as u32,
        ParamId::Head => sources.heads.len().max(1) as u32,
        ParamId::Meter | ParamId::Bypass => 2,
    }
}

/// The CLAP plain-value range for a parameter: `(min, max, default)`.
#[must_use]
pub fn value_range(id: ParamId, sources: &Sources) -> (f64, f64, f64) {
    match id {
        ParamId::Room | ParamId::Head => (0.0, f64::from(step_count(id, sources) - 1), 0.0),
        ParamId::Meter => (0.0, 1.0, 1.0),
        ParamId::Bypass => (0.0, 1.0, 0.0),
    }
}

/// Normalize a host plain value to the relay's `u32` representation.
///
/// CLAP stepped parameters truncate the plain value to an integer; booleans
/// treat any non-zero (rounded) value as on. The result is clamped to the
/// legal range so a misbehaving host cannot push an out-of-range index into
/// the daemon selector.
#[must_use]
pub fn normalize(id: ParamId, value: f64, sources: &Sources) -> u32 {
    let max = step_count(id, sources).saturating_sub(1);
    match id {
        ParamId::Meter | ParamId::Bypass => u32::from(value >= 0.5),
        ParamId::Room | ParamId::Head => {
            let raw = if value.is_finite() && value > 0.0 {
                value as u32
            } else {
                0
            };
            raw.min(max)
        }
    }
}

/// The plain value the host reads back for a stored parameter value.
#[must_use]
pub fn plain_value(value: u32) -> f64 {
    f64::from(value)
}

/// The four host-visible parameter values, kept as atomics because the audio
/// thread publishes into them at block boundaries while the main thread reads
/// them for `get_value`/state.
#[derive(Debug)]
pub struct ParamBank {
    room: AtomicU32,
    head: AtomicU32,
    meter: AtomicU32,
    bypass: AtomicU32,
    latency: AtomicU32,
    /// Bumped by every value change, from either thread. A pending state blob
    /// is only replayed at activation if nothing changed after it was loaded,
    /// so stale host state never overwrites newer parameter values.
    version: AtomicU32,
}

impl Default for ParamBank {
    fn default() -> Self {
        Self {
            room: AtomicU32::new(0),
            head: AtomicU32::new(0),
            meter: AtomicU32::new(1),
            bypass: AtomicU32::new(0),
            latency: AtomicU32::new(0),
            version: AtomicU32::new(0),
        }
    }
}

impl ParamBank {
    #[must_use]
    pub fn get(&self, id: ParamId) -> u32 {
        match id {
            ParamId::Room => self.room.load(Ordering::Acquire),
            ParamId::Head => self.head.load(Ordering::Acquire),
            ParamId::Meter => self.meter.load(Ordering::Acquire),
            ParamId::Bypass => self.bypass.load(Ordering::Acquire),
        }
    }

    /// Store a value, clamping a boolean to one bit. Realtime-safe.
    pub fn set(&self, id: ParamId, value: u32) {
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
    pub fn version(&self) -> u32 {
        self.version.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn latency(&self) -> u32 {
        self.latency.load(Ordering::Acquire)
    }

    pub fn set_latency(&self, frames: u32) {
        self.latency.store(frames, Ordering::Release);
    }

    #[must_use]
    pub fn snapshot(&self) -> [u32; 4] {
        ParamId::ALL.map(|id| self.get(id))
    }
}

/// Build the host-facing descriptor for one parameter from a source list.
#[must_use]
pub fn descriptor(id: ParamId, sources: &Sources, value: u32) -> ParamDesc {
    let (_, max, default_value) = value_range(id, sources);
    let kind = match id {
        ParamId::Room | ParamId::Head => ParamKind::Stepped,
        ParamId::Meter | ParamId::Bypass => ParamKind::Bool,
    };
    ParamDesc {
        id,
        name: id.name(),
        kind,
        value,
        default_value: default_value as u32,
        count: if kind == ParamKind::Bool {
            0
        } else {
            max as u32 + 1
        },
    }
}

/// Display string for a stepped value, taken from the live source list.
#[must_use]
pub fn stepped_label(id: ParamId, sources: &Sources, value: u32) -> Option<&str> {
    let index = value as usize;
    match id {
        ParamId::Room => sources.rooms.get(index).map(|room| room.label.as_str()),
        ParamId::Head => sources.heads.get(index).map(|head| head.id.as_str()),
        ParamId::Meter | ParamId::Bypass => None,
    }
}

/// Resolve a displayed selector string back to a stepped index. Accepts the
/// numeric index, the room label, or the room/head id, case-insensitively.
#[must_use]
pub fn resolve_stepped(id: ParamId, sources: &Sources, text: &str) -> Option<u32> {
    let text = text.trim();
    if let Ok(index) = text.parse::<u32>() {
        return (index < step_count(id, sources)).then_some(index);
    }
    let matches = |candidate: &str| candidate.eq_ignore_ascii_case(text);
    match id {
        ParamId::Room => sources
            .rooms
            .iter()
            .position(|room| matches(&room.id) || matches(&room.label))
            .map(|index| index as u32),
        ParamId::Head => sources
            .heads
            .iter()
            .position(|head| matches(&head.id) || matches(&head.kind))
            .map(|index| index as u32),
        ParamId::Meter | ParamId::Bypass => None,
    }
}

/// Parse a boolean display string (`on`/`off`, `true`/`false`, `1`/`0`).
#[must_use]
pub fn parse_bool(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "yes" | "1" => Some(true),
        "off" | "false" | "no" | "0" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_relay_plugin::{ShellConfig, ShellCore};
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
            heads: vec![
                HeadEntry {
                    id: "synth".into(),
                    kind: "synth".into(),
                },
                HeadEntry {
                    id: "hutubs-0001".into(),
                    kind: "measured".into(),
                },
            ],
        }
    }

    #[test]
    fn host_ids_round_trip_and_never_collide() {
        for (index, id) in ParamId::ALL.iter().enumerate() {
            let clap = clap_id(*id);
            assert_eq!(clap.get(), index as u32);
            assert_eq!(from_clap_id(clap), Some(*id));
        }
        assert_eq!(from_index(PARAM_COUNT), None);
        assert_eq!(from_clap_id(ClapId::new(PARAM_COUNT)), None);
    }

    #[test]
    fn stepped_values_clamp_to_the_source_list() {
        let sources = sources();
        assert_eq!(normalize(ParamId::Room, 1.9, &sources), 1);
        assert_eq!(normalize(ParamId::Room, 99.0, &sources), 1);
        assert_eq!(normalize(ParamId::Room, -3.0, &sources), 0);
        assert_eq!(normalize(ParamId::Room, f64::NAN, &sources), 0);
        // A one-entry list still exposes one legal step.
        let empty = Sources::default();
        assert_eq!(normalize(ParamId::Head, 7.0, &empty), 0);
    }

    #[test]
    fn booleans_are_one_bit_at_the_host_boundary() {
        let sources = sources();
        assert_eq!(normalize(ParamId::Bypass, 0.0, &sources), 0);
        assert_eq!(normalize(ParamId::Bypass, 0.49, &sources), 0);
        assert_eq!(normalize(ParamId::Bypass, 0.5, &sources), 1);
        assert_eq!(normalize(ParamId::Meter, 2.0, &sources), 1);
        let bank = ParamBank::default();
        bank.set(ParamId::Bypass, 7);
        assert_eq!(bank.get(ParamId::Bypass), 1);
    }

    #[test]
    fn descriptors_follow_the_discovered_step_counts() {
        let sources = sources();
        let room = descriptor(ParamId::Room, &sources, 1);
        assert_eq!(room.count, 2);
        assert_eq!(room.kind, ParamKind::Stepped);
        let bypass = descriptor(ParamId::Bypass, &sources, 0);
        assert_eq!(bypass.count, 0);
        assert_eq!(bypass.kind, ParamKind::Bool);
        let empty = Sources::default();
        assert_eq!(descriptor(ParamId::Room, &empty, 0).count, 1);
    }

    #[test]
    fn display_text_resolves_by_index_id_or_label() {
        let sources = sources();
        assert_eq!(stepped_label(ParamId::Room, &sources, 1), Some("Studio"));
        assert_eq!(stepped_label(ParamId::Head, &sources, 0), Some("synth"));
        assert_eq!(resolve_stepped(ParamId::Room, &sources, "1"), Some(1));
        assert_eq!(resolve_stepped(ParamId::Room, &sources, "studio"), Some(1));
        assert_eq!(resolve_stepped(ParamId::Room, &sources, "STUDIO"), Some(1));
        assert_eq!(resolve_stepped(ParamId::Room, &sources, "nope"), None);
        assert_eq!(
            resolve_stepped(ParamId::Head, &sources, "measured"),
            Some(1)
        );
        assert_eq!(parse_bool("On"), Some(true));
        assert_eq!(parse_bool("off"), Some(false));
        assert_eq!(parse_bool("maybe"), None);
    }

    #[test]
    fn descriptors_match_the_core_projection() {
        // The shell builds `ParamDesc` from the published source snapshot plus
        // the host-facing bank because the main-thread model core never opens
        // a session, but the projection must still be exactly the core's own.
        let core = ShellCore::new(ShellConfig::default());
        let sources = Sources::default();
        let bank = ParamBank::default();
        let core_params = core.params();
        for (index, id) in ParamId::ALL.iter().enumerate() {
            assert_eq!(
                descriptor(*id, &sources, bank.get(*id)),
                core_params[index],
                "descriptor for {id:?} diverged from ShellCore::params()"
            );
        }
    }
}

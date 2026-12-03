//! `abras-relay-state/1` for the VST 3 component state.
//!
//! `abras-relay-plugin` owns the schema and both sides of the wire format, but
//! its `state` module is private, so the shell carries a writer for the live
//! host state here. Two contract tests keep it honest: the core's parser
//! accepts everything the writer emits, and the writer's JSON is value-equal
//! to `ShellCore::state_json` for the same state, so the schema literal and
//! field names cannot drift apart silently.

use abras_relay_plugin::PersistedState;

/// The schema this shell writes; cross-checked against `ShellCore::state_json`.
pub const SCHEMA: &str = "abras-relay-state/1";

/// Refuse a state blob larger than this. The schema is a handful of short
/// fields; a larger blob is a host error, not a preset.
pub const MAX_STATE_BYTES: usize = 64 * 1024;

/// Serialize the host-visible state.
///
/// `ShellCore::state_json` cannot be used at save time: the main-thread model
/// never opens a session, so its selection would shadow parameter changes made
/// on the audio thread. The host-facing bank plus the published source
/// snapshot is the authoritative view. This writer is the one piece of the
/// schema `abras-relay-plugin` does not export (`state` is a private module);
/// the parity tests below are what keep it byte-for-byte honest.
#[must_use]
pub fn write_json(state: &PersistedState) -> String {
    serde_json::json!({
        "schema": SCHEMA,
        "room": state.room,
        "head": state.head,
        "meter": state.meter,
        "bypass": state.bypass,
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_relay_plugin::{ShellConfig, ShellCore};

    #[test]
    fn the_core_parser_accepts_everything_the_shell_writes() {
        let core = ShellCore::new(ShellConfig::default());
        let state = PersistedState {
            room: Some("studio".into()),
            head: Some("synth".into()),
            meter: false,
            bypass: true,
        };
        let json = write_json(&state);
        let report = core
            .restore(&json)
            .expect("the core must parse the shell's state");
        assert_eq!(report.room.as_deref(), Some("studio"));
        assert_eq!(report.head.as_deref(), Some("synth"));
        assert!(!report.meter);
        assert!(report.bypass);
        assert!(report.notes.is_empty(), "{:?}", report.notes);
    }

    #[test]
    fn the_writer_matches_the_cores_own_state_json() {
        // The schema is the plugin's; the serializer is the shell's. The same
        // state must produce the same JSON document, or the two writers have
        // drifted apart.
        let core = ShellCore::new(ShellConfig::default());
        core.restore(
            r#"{"schema":"abras-relay-state/1","room":"studio","head":"synth","meter":false,"bypass":true}"#,
        )
        .expect("restore");
        let mine: serde_json::Value = serde_json::from_str(&write_json(&PersistedState {
            room: Some("studio".into()),
            head: Some("synth".into()),
            meter: false,
            bypass: true,
        }))
        .expect("the writer emits JSON");
        let theirs: serde_json::Value =
            serde_json::from_str(&core.state_json()).expect("state_json emits JSON");
        assert_eq!(mine, theirs);
        assert_eq!(theirs["schema"], SCHEMA);
    }

    #[test]
    fn an_absent_selection_round_trips_as_null() {
        let core = ShellCore::new(ShellConfig::default());
        let json = write_json(&PersistedState {
            room: None,
            head: None,
            meter: true,
            bypass: false,
        });
        let report = core.restore(&json).expect("null selections are legal");
        assert_eq!(report.room, None);
        assert_eq!(report.head, None);
        assert!(report.meter);
        assert!(!report.bypass);
    }
}

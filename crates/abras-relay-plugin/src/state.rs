//! `abras-relay-state/1` serialization.
//!
//! The shells save this JSON in their host's state blob (`IComponent::getState`
//! for VST3, the `state` extension for CLAP). The schema is additive: unknown
//! fields are ignored, unknown ids fall back to the first available entry and
//! are reported by name, and a missing schema or a foreign one is refused
//! rather than guessed at.

use serde_json::{Value, json};
use thiserror::Error;

/// The only schema this build reads and writes.
pub const SCHEMA: &str = "abras-relay-state/1";

/// The persisted subset of a relay instance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PersistedState {
    pub room: Option<String>,
    pub head: Option<String>,
    pub meter: bool,
    pub bypass: bool,
}

impl PersistedState {
    #[must_use]
    pub fn defaults() -> Self {
        Self {
            room: None,
            head: None,
            meter: true,
            bypass: false,
        }
    }
}

/// Why a state blob was refused.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum StateError {
    #[error("relay state is not valid JSON: {0}")]
    NotJson(String),
    #[error("relay state must be a JSON object")]
    NotAnObject,
    #[error("relay state schema must be `{SCHEMA}`, got {found:?}")]
    WrongSchema { found: Option<String> },
    #[error("relay state field `{field}` must be {expected}")]
    Field {
        field: &'static str,
        expected: &'static str,
    },
}

/// Serialize the state. `drop_room` is the `ABRAS_SABOTAGE_PLUGIN_STATE` leg:
/// it omits the room field so a save/restore round-trip test goes red.
#[must_use]
pub fn to_json(state: &PersistedState, drop_room: bool) -> String {
    let mut value = json!({
        "schema": SCHEMA,
        "room": state.room,
        "head": state.head,
        "meter": state.meter,
        "bypass": state.bypass,
    });
    if drop_room && let Some(object) = value.as_object_mut() {
        object.remove("room");
    }
    value.to_string()
}

/// Parse a state blob. Unknown fields are ignored by construction; absent
/// optional fields take their defaults (`meter: true`, `bypass: false`).
pub fn from_json(text: &str) -> Result<PersistedState, StateError> {
    let value: Value =
        serde_json::from_str(text).map_err(|error| StateError::NotJson(error.to_string()))?;
    let Value::Object(object) = value else {
        return Err(StateError::NotAnObject);
    };
    match object.get("schema").and_then(Value::as_str) {
        Some(SCHEMA) => {}
        other => {
            return Err(StateError::WrongSchema {
                found: other.map(str::to_string),
            });
        }
    }
    let room = optional_string(&object, "room")?;
    let head = optional_string(&object, "head")?;
    let meter = optional_bool(&object, "meter")?.unwrap_or(true);
    let bypass = optional_bool(&object, "bypass")?.unwrap_or(false);
    Ok(PersistedState {
        room,
        head,
        meter,
        bypass,
    })
}

fn optional_string(
    object: &serde_json::Map<String, Value>,
    field: &'static str,
) -> Result<Option<String>, StateError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(StateError::Field {
            field,
            expected: "a string or null",
        }),
    }
}

fn optional_bool(
    object: &serde_json::Map<String, Value>,
    field: &'static str,
) -> Result<Option<bool>, StateError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(StateError::Field {
            field,
            expected: "a boolean",
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_is_exact() {
        let state = PersistedState {
            room: Some("studio".into()),
            head: Some("synth".into()),
            meter: false,
            bypass: true,
        };
        let json = to_json(&state, false);
        assert_eq!(from_json(&json).unwrap(), state);
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let json = r#"{"schema":"abras-relay-state/1","room":"a","future_field":{"x":1}}"#;
        let state = from_json(json).unwrap();
        assert_eq!(state.room.as_deref(), Some("a"));
        assert!(state.meter);
        assert!(!state.bypass);
    }

    #[test]
    fn a_foreign_schema_is_refused_by_name() {
        let error = from_json(r#"{"schema":"abras-relay-state/2"}"#).unwrap_err();
        assert_eq!(
            error,
            StateError::WrongSchema {
                found: Some("abras-relay-state/2".into())
            }
        );
        assert_eq!(
            from_json("{}").unwrap_err(),
            StateError::WrongSchema { found: None }
        );
        assert_eq!(from_json("[]").unwrap_err(), StateError::NotAnObject);
        assert!(matches!(
            from_json("not json").unwrap_err(),
            StateError::NotJson(_)
        ));
    }

    #[test]
    fn typed_fields_are_checked() {
        assert!(matches!(
            from_json(r#"{"schema":"abras-relay-state/1","room":5}"#).unwrap_err(),
            StateError::Field { field: "room", .. }
        ));
        assert!(matches!(
            from_json(r#"{"schema":"abras-relay-state/1","bypass":"yes"}"#).unwrap_err(),
            StateError::Field {
                field: "bypass",
                ..
            }
        ));
    }
}

//! Host-format bridge between VST 3 values and the relay core.
//!
//! VST 3 parameter values are normalized to `0.0..=1.0`; each parameter
//! reports a `stepCount` (0 means continuous). The core's room/head selectors
//! are indices into the daemon's runtime `list_sources` reply, which VST 3
//! cannot express as a dynamic parameter list, so the shell publishes a fixed
//! 64-step range and lets the worker resolve the index against the live list
//! (an out-of-range index falls back to step 0 there — `worker::service_params`).
//! The CLAP shell instead derives its range from the live source list, which
//! CLAP allows because it can rescan parameters; that difference changes only
//! how host automation normalizes a selector. Saved state is portable either
//! way because the core's `PersistedState` stores source ids, not step indices.
//!
//! The meter/status helpers are the editor bridge: the core already publishes
//! wire-unit snapshots atomically, and this module converts them into the
//! decibel values a future editor or host extension displays.

use abras_relay_plugin::{ParamId, Status};
use abras_relay_protocol::wire::MeterPayload;

/// Parameter ids published to the host, in `getParameterInfo` order.
pub const PARAM_ROOM: u32 = 0;
pub const PARAM_HEAD: u32 = 1;
pub const PARAM_METER: u32 = 2;
pub const PARAM_BYPASS: u32 = 3;

/// Number of parameters the controller exposes.
pub const PARAM_COUNT: i32 = 4;

/// `stepCount` reported for the room and head selectors: 64 states, 0..=63.
pub const SELECTOR_STEP_COUNT: u32 = 63;

/// Quantize a normalized selector value to its plain step (0..=63).
#[must_use]
pub fn selector_plain(normalized: f64) -> u32 {
    let clamped = normalized.clamp(0.0, 1.0);
    (clamped * f64::from(SELECTOR_STEP_COUNT)).round() as u32
}

/// The normalized value of a plain selector step (0..=63).
#[must_use]
pub fn selector_normalized(plain: u32) -> f64 {
    f64::from(plain.min(SELECTOR_STEP_COUNT)) / f64::from(SELECTOR_STEP_COUNT)
}

/// Decode a host parameter event into a core parameter write.
///
/// `None` means the id is not one of the four shell parameters and the event
/// must be ignored (future or foreign parameter).
#[must_use]
pub fn decode(id: u32, normalized: f64) -> Option<(ParamId, u32)> {
    let value = normalized.clamp(0.0, 1.0);
    match id {
        PARAM_ROOM => Some((ParamId::Room, selector_plain(value))),
        PARAM_HEAD => Some((ParamId::Head, selector_plain(value))),
        PARAM_METER => Some((ParamId::Meter, u32::from(value >= 0.5))),
        PARAM_BYPASS => Some((ParamId::Bypass, u32::from(value >= 0.5))),
        _ => None,
    }
}

/// Encode a core parameter value as the normalized value the host sees.
#[must_use]
pub fn encode(id: u32, value: u32) -> Option<f64> {
    match id {
        PARAM_ROOM | PARAM_HEAD => Some(selector_normalized(value)),
        PARAM_METER | PARAM_BYPASS => Some(f64::from(value != 0)),
        _ => None,
    }
}

/// The `stepCount` a host should be told for a parameter id.
#[must_use]
pub fn step_count(id: u32) -> i32 {
    match id {
        PARAM_ROOM | PARAM_HEAD => SELECTOR_STEP_COUNT as i32,
        PARAM_METER | PARAM_BYPASS => 1,
        _ => 0,
    }
}

/// The display string for a parameter value, e.g. `"On"` or `"17"`.
#[must_use]
pub fn display(id: u32, normalized: f64) -> Option<String> {
    let value = normalized.clamp(0.0, 1.0);
    match id {
        PARAM_ROOM | PARAM_HEAD => Some(selector_plain(value).to_string()),
        PARAM_METER | PARAM_BYPASS => Some(if value >= 0.5 { "On" } else { "Off" }.to_string()),
        _ => None,
    }
}

/// Convert linear amplitude to dBFS. A non-positive amplitude is `-inf`.
#[must_use]
pub fn linear_to_db(amplitude: f64) -> f64 {
    if amplitude > 0.0 {
        20.0 * amplitude.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// The meter snapshot in the units an editor displays.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeterView {
    /// Held peak / true-peak per channel, linear.
    pub pre_tp_lin: [f64; 2],
    pub post_tp_lin: [f64; 2],
    /// Gain reduction per channel, dB (positive means reduction).
    pub gr_db: [f64; 2],
    pub input_db: [f64; 2],
    pub output_db: [f64; 2],
    pub reduction_db: [f64; 2],
    pub max_gr_db: f64,
    pub blocks: u64,
}

impl MeterView {
    /// Project the core's wire payload onto display units. The PPM banks are
    /// already dB on the wire; the true-peak slots are linear and are converted
    /// here so an editor never has to know which is which.
    #[must_use]
    pub fn from_payload(payload: &MeterPayload) -> Self {
        Self {
            pre_tp_lin: [
                linear_to_db(f64::from(payload.pre_tp_lin[0])),
                linear_to_db(f64::from(payload.pre_tp_lin[1])),
            ],
            post_tp_lin: [
                linear_to_db(f64::from(payload.post_tp_lin[0])),
                linear_to_db(f64::from(payload.post_tp_lin[1])),
            ],
            gr_db: [f64::from(payload.gr_db[0]), f64::from(payload.gr_db[1])],
            input_db: payload.ppm.input_db,
            output_db: payload.ppm.output_db,
            reduction_db: payload.ppm.reduction_db,
            max_gr_db: payload.max_gr_db,
            blocks: payload.blocks,
        }
    }
}

/// The status as a small integer an editor can index.
#[must_use]
pub fn status_index(status: Status) -> u32 {
    status as u8 as u32
}

/// The status as the string the core publishes.
#[must_use]
pub fn status_text(status: Status) -> &'static str {
    status.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectors_round_trip_every_step() {
        for plain in 0..=SELECTOR_STEP_COUNT {
            assert_eq!(selector_plain(selector_normalized(plain)), plain);
        }
    }

    #[test]
    fn selectors_clamp_out_of_range_values() {
        assert_eq!(selector_plain(-1.0), 0);
        assert_eq!(selector_plain(2.0), SELECTOR_STEP_COUNT);
        assert_eq!(selector_normalized(u32::MAX), 1.0);
    }

    #[test]
    fn boolean_parameters_switch_at_half_scale() {
        assert_eq!(decode(PARAM_BYPASS, 0.49), Some((ParamId::Bypass, 0)));
        assert_eq!(decode(PARAM_BYPASS, 0.5), Some((ParamId::Bypass, 1)));
        assert_eq!(decode(PARAM_METER, 0.0), Some((ParamId::Meter, 0)));
        assert_eq!(encode(PARAM_METER, 7), Some(1.0));
        assert_eq!(encode(PARAM_METER, 0), Some(0.0));
    }

    #[test]
    fn unknown_ids_are_ignored() {
        assert_eq!(decode(99, 0.5), None);
        assert_eq!(encode(99, 0), None);
        assert_eq!(display(99, 0.5), None);
    }

    #[test]
    fn display_strings_are_human_readable() {
        assert_eq!(display(PARAM_BYPASS, 1.0).as_deref(), Some("On"));
        assert_eq!(display(PARAM_BYPASS, 0.0).as_deref(), Some("Off"));
        assert_eq!(
            display(PARAM_ROOM, selector_normalized(17)).as_deref(),
            Some("17")
        );
    }

    #[test]
    fn meter_view_converts_linear_true_peak_to_db() {
        let payload = MeterPayload {
            pre_tp_lin: [1.0, 0.5],
            gr_db: [0.0, 3.0],
            post_tp_lin: [0.25, 0.0],
            blocks: 9,
            ppm: abras_relay_protocol::wire::PpmBanks {
                input_db: [-12.0, -13.0],
                reduction_db: [0.0, 2.0],
                output_db: [-6.0, -7.0],
            },
            max_gr_db: 4.5,
        };
        let view = MeterView::from_payload(&payload);
        assert!((view.pre_tp_lin[0] - 0.0).abs() < 1e-12);
        assert!((view.pre_tp_lin[1] + 6.020_599_913_279_624).abs() < 1e-9);
        assert_eq!(view.post_tp_lin[1], f64::NEG_INFINITY);
        assert_eq!(view.input_db, [-12.0, -13.0]);
        assert_eq!(view.max_gr_db, 4.5);
        assert_eq!(view.blocks, 9);
    }

    #[test]
    fn status_maps_to_its_wire_name() {
        assert_eq!(status_index(Status::Live), 2);
        assert_eq!(status_text(Status::Busy), "busy");
    }
}

//! Object-audio panning onto the virtual studio arrays (7.1.4 and 9.1.6).
//!
//! # Conventions (derived from the bridge ABI; do not drift)
//!
//! The harletty/Omniphony bridges declare how `REvent::pos` must
//! be read through `coordinate_format()` (see `bridge_api` and upstream
//! `omniphony-renderer/BRIDGE_API.md`):
//!
//! * `Cartesian` is ADM `[x, y, z]` with **x = right, y = front, z = up**.
//!   Upstream converts it with `azimuth = atan2(x, y)` (`omniphony_geometry`),
//!   so the ADM azimuth is **0° = front, +90° = right, -90° = left** — positive
//!   turns clockwise seen from above.
//! * `Polar` is `[azimuth_deg, elevation_deg, distance]` with the same sign:
//!   0° = front, -90° = left, +90° = right.
//!
//! This crate's internal azimuth follows `abras-core`'s `SLOT_AZ_DEG` table
//! (`+` = left, `-` = right, i.e. counter-clockwise seen from above), so both
//! bridge conventions are **negated on entry**:
//! `internal_azimuth = -bridge_azimuth`. Every placement below is in the
//! internal convention, and the two conversion functions are the only place
//! the bridge sign appears.
//!
//! # Layouts and panning
//!
//! Two 9.1.6 arrays live here because there are two channel sets in the wild:
//!
//! * [`LAYOUT_916_WFX`] is the WFX set of `dsp::MASK_9_1_6` (16 slots:
//!   `FLC/FRC` + `TFC/TBC`), using the azimuths and elevations of
//!   `abras-core`'s `SLOT_AZ_DEG` / `SLOT_EL_DEG`
//!   (`crates/abras-core/src/plus.rs`). This is the upmixer/bridge-wfx route.
//! * [`LAYOUT_916`] reproduces orender's
//!   `/usr/share/orender/layouts/9.1.6.yaml` placement exactly: all 16
//!   speakers at the yaml coordinates (0.0000 deg deviation), with `FL/FR` at
//!   ±45, `FWL/FWR` at ±63.43494882292201, `SL/SR` at ±90, `BL/BR` at ±135,
//!   the top corners at 35.264389682754654 deg elevation and `TSL/TSR` at
//!   ±90 deg/45 deg. This is the exact ingest route. The array is orender's
//!   placement, not an ITU one: BS.2051-3 defines no 9.1.6 system, so the
//!   yaml's "BS.2051" header is not a standard claim.
//!
//! The tables are copied here because the panner must stay usable by the
//! render path later, and core must never link the bridge loader; `abras-pan`
//! is dependency-free.
//!
//! Panning is pairwise (2D) vector-base amplitude panning on each horizontal
//! ring, crossfaded with `cos`/`sin` weights between the two rings that
//! bracket the object elevation. A layout with the usual ear ring and one top
//! ring pans exactly as before; a layout with several top elevations (the
//! 9.1.6 ingest array has corners at 35.264 deg and sides at 45 deg) uses every ring
//! instead of silently dropping the intermediate one. The speaker sets carry
//! no below-horizon positions, so elevation is clamped to the lowest and
//! highest ring. LFE never receives object energy, and neither WFX array
//! contains BC or TC slots (`MASK_9_1_6 & (CH_BC | CH_TC) == 0`), so a
//! back-centre object is panned between BL and BR rather than to a phantom
//! back-centre speaker.
//!
//! Object `size` spreads the gains to the ring neighbours: the panning vector
//! `g` is blended with one ring-diffusion step, `(1 - s)·g + s·D·g` with `D`
//! the doubly stochastic "self plus two ring neighbours" average, then
//! renormalised to unit energy. Size 0 is the plain VBAP solution; size 1
//! spreads fully onto the immediate neighbours while keeping
//! `sum(g²) == 1`.

use std::f64::consts::FRAC_PI_2;

/// The ear-level ring's elevation, in degrees.
pub const EAR_ELEVATION_DEG: f64 = 0.0;

/// One speaker of a virtual array.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speaker {
    /// WFX channel slot (`dsp::slot_of`), 0..17.
    pub slot: usize,
    pub name: &'static str,
    /// Internal azimuth: 0 = front, `+` = left, degrees.
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    /// LFE is part of the array but never a panning target.
    pub pannable: bool,
}

const fn sp(slot: usize, name: &'static str, azimuth_deg: f64, elevation_deg: f64) -> Speaker {
    Speaker {
        slot,
        name,
        azimuth_deg,
        elevation_deg,
        pannable: true,
    }
}

/// A virtual studio array.
///
/// Provenance: the WFX speakers below copy `abras-core/src/plus.rs`'s private
/// `SLOT_AZ_DEG` / `SLOT_EL_DEG` (18 WFX slots, `+` = left) and the slot sets
/// of `dsp::MASK_7_1_4` / `dsp::MASK_9_1_6`
/// (`crates/abras-core/src/dsp.rs`); the exact 9.1.6 array copies the yaml
/// coordinates the design doc records. `abras-verify/tests/pan_layout_drift.rs`
/// compares these tables against core's source, masks and the yaml constants,
/// so a perturbed angle or slot fails the workspace gate instead of silently
/// drifting.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub name: &'static str,
    pub speakers: &'static [Speaker],
}

const LAYOUT_714_SPEAKERS: [Speaker; 12] = [
    sp(0, "FL", 30.0, 0.0),
    sp(1, "FR", -30.0, 0.0),
    sp(2, "FC", 0.0, 0.0),
    Speaker {
        slot: 3,
        name: "LFE",
        azimuth_deg: 0.0,
        elevation_deg: 0.0,
        pannable: false,
    },
    sp(4, "BL", 142.5, 0.0),
    sp(5, "BR", -142.5, 0.0),
    sp(9, "SL", 100.0, 0.0),
    sp(10, "SR", -100.0, 0.0),
    sp(12, "TFL", 45.0, 45.0),
    sp(14, "TFR", -45.0, 45.0),
    sp(15, "TBL", 135.0, 45.0),
    sp(17, "TBR", -135.0, 45.0),
];

/// The 9.1.6 WFX array: `MASK_9_1_6` slots, WFX order, without the BC and TC
/// slots that the mask clears.
const LAYOUT_916_WFX_SPEAKERS: [Speaker; 16] = [
    sp(0, "FL", 30.0, 0.0),
    sp(1, "FR", -30.0, 0.0),
    sp(2, "FC", 0.0, 0.0),
    Speaker {
        slot: 3,
        name: "LFE",
        azimuth_deg: 0.0,
        elevation_deg: 0.0,
        pannable: false,
    },
    sp(4, "BL", 142.5, 0.0),
    sp(5, "BR", -142.5, 0.0),
    sp(6, "FLC", 15.0, 0.0),
    sp(7, "FRC", -15.0, 0.0),
    sp(9, "SL", 100.0, 0.0),
    sp(10, "SR", -100.0, 0.0),
    sp(12, "TFL", 45.0, 45.0),
    sp(13, "TFC", 0.0, 45.0),
    sp(14, "TFR", -45.0, 45.0),
    sp(15, "TBL", 135.0, 45.0),
    sp(16, "TBC", 180.0, 45.0),
    sp(17, "TBR", -135.0, 45.0),
];

/// orender's 9.1.6 array (`/usr/share/orender/layouts/9.1.6.yaml` placement,
/// reproduced exactly), in yaml/stream order. Slots 18-21
/// are the ABRAS extension positions `FWL FWR TSL TSR`.
const LAYOUT_916_SPEAKERS: [Speaker; 16] = [
    sp(0, "FL", 45.0, 0.0),
    sp(1, "FR", -45.0, 0.0),
    sp(2, "FC", 0.0, 0.0),
    Speaker {
        slot: 3,
        name: "LFE",
        azimuth_deg: 0.0,
        elevation_deg: 0.0,
        pannable: false,
    },
    sp(18, "FWL", 63.434_948_822_922_01, 0.0),
    sp(19, "FWR", -63.434_948_822_922_01, 0.0),
    sp(9, "SL", 90.0, 0.0),
    sp(10, "SR", -90.0, 0.0),
    sp(4, "BL", 135.0, 0.0),
    sp(5, "BR", -135.0, 0.0),
    sp(12, "TFL", 45.0, 35.264_389_682_754_654),
    sp(14, "TFR", -45.0, 35.264_389_682_754_654),
    sp(20, "TSL", 90.0, 45.0),
    sp(21, "TSR", -90.0, 45.0),
    sp(15, "TBL", 135.0, 35.264_389_682_754_654),
    sp(17, "TBR", -135.0, 35.264_389_682_754_654),
];

/// The 12-speaker 7.1.4 array: `MASK_7_1_4` slots, WFX order.
pub const LAYOUT_714: Layout = Layout {
    name: "7.1.4",
    speakers: &LAYOUT_714_SPEAKERS,
};

/// The 16-speaker 9.1.6 WFX array: `MASK_9_1_6` slots, WFX order. This is
/// the upmixer/bridge-wfx route, not the exact orender set.
pub const LAYOUT_916_WFX: Layout = Layout {
    name: "9.1.6-wfx",
    speakers: &LAYOUT_916_WFX_SPEAKERS,
};

/// The 16-speaker 9.1.6 ingest array (orender's yaml placement): `FWL/FWR` and
/// `TSL/TSR` on the ABRAS extension slots, with the yaml angles.
pub const LAYOUT_916: Layout = Layout {
    name: "9.1.6",
    speakers: &LAYOUT_916_SPEAKERS,
};

/// Convert an ADM Cartesian OAMD position (`[x right, y front, z up]`) to the
/// panner's internal `(azimuth_deg, elevation_deg)`. A non-finite component
/// yields a non-finite direction; nothing here substitutes a finite one.
pub fn adm_cartesian_to_direction(pos: [f64; 3]) -> (f64, f64) {
    let [x, y, z] = pos;
    let horizontal = x.hypot(y);
    let azimuth_adm = x.atan2(y).to_degrees();
    // `atan2` already yields the poles for a zero horizontal magnitude, so no
    // special case is needed — and the direct form propagates a NaN elevation
    // component instead of laundering `[0, 0, NaN]` into front centre, which
    // would bypass the tracker's non-finite refusal.
    let elevation = if adm_pole_branch_sabotage() && horizontal < 1e-12 {
        if z > 0.0 {
            90.0
        } else if z < 0.0 {
            -90.0
        } else {
            0.0
        }
    } else {
        z.atan2(horizontal).to_degrees()
    };
    (-azimuth_adm, elevation)
}

/// Convert a bridge Polar OAMD position (`[azimuth_deg, elevation_deg,
/// distance]`, 0 = front, -90 = left, +90 = right) to the panner's internal
/// `(azimuth_deg, elevation_deg)`.
pub fn bridge_polar_to_direction(pos: [f64; 3]) -> (f64, f64) {
    (-pos[0], pos[1].clamp(-90.0, 90.0))
}

/// Collapse the OAMD size triple into the scalar spread used by [`pan`]: the
/// largest absolute extent, clamped to `0..=1`.
pub fn oamd_size_scalar(size: [f64; 3]) -> f64 {
    size.iter()
        .fold(0.0_f64, |widest, extent| {
            widest.max(if extent.is_finite() {
                extent.abs()
            } else {
                0.0
            })
        })
        .clamp(0.0, 1.0)
}

/// Linear amplitude for an OAMD `gain_db` value.
pub fn gain_db_to_linear(gain_db: f64) -> f64 {
    10f64.powf(gain_db / 20.0)
}

/// Per-speaker gains for one object, aligned with `layout.speakers`.
///
/// `azimuth_deg` is internal (0 = front, `+` = left); `elevation_deg` is
/// clamped to the layout's lowest..highest pannable ring; `size` is `0..=1`.
/// The result is normalised to `sum(g²) == 1` (before any object gain is
/// applied).
pub fn pan(layout: &Layout, azimuth_deg: f64, elevation_deg: f64, size: f64) -> Vec<f64> {
    let azimuth = if azimuth_deg.is_finite() {
        azimuth_deg
    } else {
        0.0
    };
    let elevation = if elevation_deg.is_finite() {
        elevation_deg
    } else {
        0.0
    };
    let size = if size.is_finite() { size } else { 0.0 };
    let count = layout.speakers.len();
    let elevations = ring_elevations(layout);
    let mut gains = vec![0.0; count];
    if let Some((lo, hi, t)) = bracket_elevation(&elevations, elevation) {
        if lo == hi {
            ring_gains(layout, &ring(layout, elevations[lo]), azimuth, &mut gains);
        } else {
            let mut lo_gains = vec![0.0; count];
            let mut hi_gains = vec![0.0; count];
            ring_gains(
                layout,
                &ring(layout, elevations[lo]),
                azimuth,
                &mut lo_gains,
            );
            ring_gains(
                layout,
                &ring(layout, elevations[hi]),
                azimuth,
                &mut hi_gains,
            );
            let crossfade = t * FRAC_PI_2;
            let (lo_weight, hi_weight) = (crossfade.cos(), crossfade.sin());
            for (index, gain) in gains.iter_mut().enumerate() {
                *gain = lo_weight * lo_gains[index] + hi_weight * hi_gains[index];
            }
        }
    }
    normalize(&mut gains);
    let spread = size.clamp(0.0, 1.0);
    if spread > 0.0 && !spread_sabotage() {
        diffuse(layout, &mut gains, spread);
        normalize(&mut gains);
    }
    gains
}

/// Pan one OAMD object end to end: direction (internal), raw OAMD size triple,
/// and `gain_db`. For a finite `gain_db` the returned gains have
/// `sum(g²) == gain_db_to_linear(gain_db)²`; a non-finite `gain_db` names no
/// finite amplitude and mutes the object (every gain zero).
pub fn pan_object(
    layout: &Layout,
    azimuth_deg: f64,
    elevation_deg: f64,
    size: [f64; 3],
    gain_db: f64,
) -> Vec<f64> {
    let mut gains = pan(layout, azimuth_deg, elevation_deg, oamd_size_scalar(size));
    let gain = gain_db_to_linear(gain_db);
    let gain = if delta_gain_sabotage() && gain.is_finite() {
        f64::from_bits(gain.to_bits().wrapping_add(1))
    } else {
        gain
    };
    if gain.is_finite() {
        for g in &mut gains {
            *g *= gain;
        }
    } else if !nonfinite_gain_sabotage() {
        // A NaN or infinite `gain_db` names no finite amplitude. Returning the
        // unit-energy panning vector would silently promote the object to 0 dB;
        // an OAMD gain the renderer cannot represent is muted instead.
        gains.fill(0.0);
    }
    gains
}

/// `ABRAS_SABOTAGE_PAN_NONFINITE_GAIN=1`: return the unscaled panning vector
/// for a non-finite `gain_db` again, so the mute regression test goes red.
/// Unit-test-only: a production build compiles the twin below, so an
/// environment variable can never re-enable the pre-fix behaviour.
#[cfg(test)]
fn nonfinite_gain_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_NONFINITE_GAIN")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn nonfinite_gain_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_ADM_POLE_BRANCH=1`: restore the old pole branch that
/// forced `±90°/0°` whenever the horizontal magnitude was below `1e-12`,
/// laundering a `[0, 0, NaN]` position into front centre. The non-finite
/// position test goes red under it. Unit-test-only: a production build
/// compiles the twin below, so an environment variable can never re-enable
/// the pre-fix behaviour.
#[cfg(test)]
fn adm_pole_branch_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_ADM_POLE_BRANCH")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn adm_pole_branch_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_SPREAD=1`: ignore the OAMD size (skip the ring
/// diffusion) so the spread tests go red. Unit-test-only: a production build
/// compiles the twin below.
#[cfg(test)]
fn spread_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_SPREAD").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn spread_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_TWO_RINGS=1`: collapse the elevation table to its
/// lowest and highest ring, restoring the old two-ring crossfade. A layout
/// with an intermediate top ring then loses it, so
/// `every_distinct_ring_participates_in_the_elevation_crossfade` goes red;
/// two-ring layouts are unchanged either way. Unit-test-only: a production
/// build compiles the twin below, so an environment variable can never drop a
/// ring in a shipped panner.
#[cfg(test)]
fn two_ring_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_TWO_RINGS")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn two_ring_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_SIN_RULE=1`: replace the sine rule inside a ring cell
/// with a linear crossfade before normalisation, so
/// `vbap_pair_gain_ratio_follows_the_sine_rule` goes red. The linear law keeps
/// unit energy and unity at speaker directions, so it is a precision/geometry
/// bug the broad energy tests cannot see — only the gain-ratio law can. Unit
/// test only: a shipped build compiles the constant twin below.
#[cfg(test)]
fn sine_rule_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_SIN_RULE").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn sine_rule_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_DELTA_GAIN=1`: nudge a finite OAMD gain by one ULP, so
/// `exact_direction_delta_rendering_is_bit_exact` goes red (the delta tap must
/// carry the object gain bit for bit). A one-ULP staging error is invisible to
/// the tolerance-based energy tests by construction. Unit test only.
#[cfg(test)]
fn delta_gain_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_DELTA_GAIN")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn delta_gain_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_DEGENERATE_RING=1`: run a 180-degree two-speaker ring
/// through the sine rule again, the pre-fix behaviour that is discontinuous at
/// the speakers, so `degenerate_layouts_stay_silent_or_defined` goes red.
/// Unit test only.
#[cfg(test)]
fn degenerate_ring_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_DEGENERATE_RING")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn degenerate_ring_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_TWO_RING_SPAN=1`: drop the `span == 180°` gate on the
/// two-speaker great-circle split, so any two-speaker ring is treated as
/// antipodal. `two_speaker_ring_pans_by_the_sine_rule_unless_antipodal` goes
/// red: a 0/90-degree pair returns 0.7071 at its second speaker instead of
/// unity. Unit test only.
#[cfg(test)]
fn two_ring_span_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_TWO_RING_SPAN")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn two_ring_span_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_RING_SNAP=1`: disable the exact-direction snaps — an
/// exact middle-ring elevation crossfades with weight `cos(pi/2)` again, and
/// an antipodal pair's far speaker gets `cos(pi/2)` from its partner — so
/// `exact_direction_delta_rendering_is_bit_exact` goes red at the middle ring
/// and at the 9.1.6 top pair. Unit test only.
#[cfg(test)]
fn ring_snap_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_RING_SNAP")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn ring_snap_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_ELEVATION_DEDUP=1`: deduplicate ring elevations within
/// `1e-9` again while [`ring`] still selects members by exact equality, so a
/// speaker one ULP off its neighbour is dropped from panning.
/// `elevation_rings_use_exact_equality` goes red. Unit test only.
#[cfg(test)]
fn elevation_dedup_tolerance_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_ELEVATION_DEDUP")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn elevation_dedup_tolerance_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_PAN_OVERLAY_APPEND=1`: let [`pan_object_into`] append to the
/// caller's buffer instead of clearing it first (the accumulate-in-place bug),
/// so `pan_object_into_is_history_independent` goes red: a reused buffer would
/// carry the previous object's samples into the next overlay. Unit test only.
#[cfg(test)]
fn overlay_append_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PAN_OVERLAY_APPEND")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn overlay_append_sabotage() -> bool {
    false
}

/// [`pan_object`] writing into a caller-owned buffer, so a cached call site
/// reuses the output allocation (the panning scratch is still allocated per
/// call). The arithmetic and the resulting gain bits are exactly
/// [`pan_object`]'s.
pub fn pan_object_into(
    layout: &Layout,
    azimuth_deg: f64,
    elevation_deg: f64,
    size: [f64; 3],
    gain_db: f64,
    out: &mut Vec<f64>,
) {
    let gains = pan_object(layout, azimuth_deg, elevation_deg, size, gain_db);
    if overlay_append_sabotage() {
        out.extend_from_slice(&gains);
        return;
    }
    out.clear();
    out.extend_from_slice(&gains);
}

/// Distinct pannable elevations in a layout, ascending.
///
/// Exact equality, matching [`ring`]'s membership test: a speaker whose
/// elevation differs from its neighbour's by even one ULP is its own ring
/// instead of being deduplicated away. A layout with an ear ring and one top
/// ring yields two entries, which keeps [`pan`] bit-identical to the old
/// two-ring implementation. The orender 9.1.6 array yields three: `0`, the top
/// corners' `35.264389682754654` and the top sides' `45`.
fn ring_elevations(layout: &Layout) -> Vec<f64> {
    let mut elevations: Vec<f64> = layout
        .speakers
        .iter()
        .filter(|speaker| speaker.pannable)
        .map(|speaker| speaker.elevation_deg)
        .collect();
    elevations.sort_by(|a, b| a.partial_cmp(b).expect("speaker elevations are finite"));
    if elevation_dedup_tolerance_sabotage() {
        elevations.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    } else {
        elevations.dedup();
    }
    if two_ring_sabotage() && elevations.len() > 2 {
        let last = elevations.len() - 1;
        elevations = vec![elevations[0], elevations[last]];
    }
    elevations
}

/// Bracket `elevation_deg` between two entries of `elevations` (sorted,
/// distinct). Returns `(lo, hi, t)` with `t` in `0..=1`; `lo == hi` at or
/// beyond an endpoint. `None` when the layout has no pannable speaker.
fn bracket_elevation(elevations: &[f64], elevation_deg: f64) -> Option<(usize, usize, f64)> {
    let last = elevations.len().checked_sub(1)?;
    if elevation_deg <= elevations[0] {
        return Some((0, 0, 0.0));
    }
    if elevation_deg >= elevations[last] {
        return Some((last, last, 0.0));
    }
    for i in 0..last {
        let lo = elevations[i];
        let hi = elevations[i + 1];
        if elevation_deg <= hi {
            if elevation_deg == hi && !ring_snap_sabotage() {
                // An exact ring elevation is a speaker ring, not a crossfade:
                // `t == 1` would leave `cos(pi/2) = 6.123233995736766e-17` of
                // the lower ring in an exact speaker direction.
                return Some((i + 1, i + 1, 0.0));
            }
            let t = (elevation_deg - lo) / (hi - lo);
            return Some((i, i + 1, t));
        }
    }
    Some((last, last, 0.0))
}

/// Indices of the pannable speakers at `elevation_deg`, sorted by azimuth in
/// `[0, 360)`.
fn ring(layout: &Layout, elevation_deg: f64) -> Vec<usize> {
    let mut members: Vec<usize> = layout
        .speakers
        .iter()
        .enumerate()
        .filter(|(_, s)| s.pannable && s.elevation_deg == elevation_deg)
        .map(|(index, _)| index)
        .collect();
    members.sort_by(|&a, &b| {
        let key = |index: usize| layout.speakers[index].azimuth_deg.rem_euclid(360.0);
        key(a)
            .partial_cmp(&key(b))
            .expect("speaker azimuths are finite")
    });
    members
}

/// Pairwise VBAP on one ring: find the two adjacent speakers bracketing the
/// azimuth, solve `p = g0·v0 + g1·v1` (sin rule), and return the unit-norm
/// pair. At a speaker azimuth the pair collapses to that speaker exactly.
fn ring_gains(layout: &Layout, ring: &[usize], azimuth_deg: f64, out: &mut [f64]) {
    let count = ring.len();
    if count == 0 {
        return;
    }
    if count == 1 {
        out[ring[0]] += 1.0;
        return;
    }
    if count == 2 {
        let first_azimuth = layout.speakers[ring[0]].azimuth_deg.rem_euclid(360.0);
        let second_azimuth = layout.speakers[ring[1]].azimuth_deg.rem_euclid(360.0);
        let pair_span = (second_azimuth - first_azimuth).rem_euclid(360.0);
        let antipodal = (pair_span - 180.0).abs() < 1e-9;
        if (antipodal || two_ring_span_sabotage()) && !degenerate_ring_sabotage() {
            // Two speakers exactly 180 deg apart are degenerate for the sin
            // rule: both bracketing arcs are 180 deg, so `sin(span - offset)`
            // equals `sin(offset)` everywhere and the pair jumps to unity at a
            // speaker. The orender 9.1.6 top ring (TSL/TSR at +/-90 deg, 45 deg
            // elevation) is the only such ring. Split the energy by the
            // great-circle distance to the first speaker instead: `cos`/`sin`
            // of half the angular distance. That is continuous over the whole
            // circle, unity at each speaker, and equal (0.7071) at the two
            // azimuthal midpoints (front and back). A two-speaker ring that is
            // not a half-turn apart is an ordinary VBAP pair: the span gate
            // sends it to the sine rule below.
            let first = ring[0];
            let delta = (azimuth_deg - first_azimuth).rem_euclid(360.0);
            let distance = if delta > 180.0 { 360.0 - delta } else { delta };
            let half = (distance / 2.0).to_radians();
            if distance == 180.0 && !ring_snap_sabotage() {
                // The far endpoint is a speaker direction too: `cos(pi/2)` is
                // 6.123233995736766e-17, not zero. Snap it.
                out[ring[1]] += 1.0;
            } else {
                out[first] += half.cos();
                out[ring[1]] += half.sin();
            }
            return;
        }
    }
    let azimuth = azimuth_deg.rem_euclid(360.0);
    for (position, &first) in ring.iter().enumerate() {
        let second = ring[(position + 1) % count];
        let start = layout.speakers[first].azimuth_deg.rem_euclid(360.0);
        let end = layout.speakers[second].azimuth_deg.rem_euclid(360.0);
        let span = (end - start).rem_euclid(360.0);
        let offset = (azimuth - start).rem_euclid(360.0);
        if offset > span {
            continue;
        }
        let (far, near) = if sine_rule_sabotage() {
            // Linear crossfade: still unit energy after normalisation and
            // still unity at the speakers, so only the gain-ratio law can
            // distinguish it from the sine rule.
            ((span - offset) / span, offset / span)
        } else {
            (
                (span - offset).to_radians().sin(),
                offset.to_radians().sin(),
            )
        };
        let norm = far.hypot(near);
        if norm > 1e-15 {
            out[first] += far / norm;
            out[second] += near / norm;
        } else {
            out[first] += 1.0;
        }
        return;
    }
    // A closed ring always brackets; this is only reachable for a degenerate
    // one-speaker ring. Fall back to the angularly nearest speaker.
    let nearest = ring
        .iter()
        .copied()
        .min_by(|&a, &b| {
            let distance = |index: usize| {
                let delta = (layout.speakers[index].azimuth_deg - azimuth).rem_euclid(360.0);
                delta.min(360.0 - delta)
            };
            distance(a)
                .partial_cmp(&distance(b))
                .expect("speaker azimuths are finite")
        })
        .expect("ring is non-empty");
    out[nearest] += 1.0;
}

/// One ring-diffusion step, blended by `spread`: each speaker becomes
/// `(1 - s)·g + s·(g + g_left + g_right)/3` on its own ring. Rings are
/// disjoint, so the snapshot `old` is valid for all of them at once. A layout
/// with a single ring iterates it twice, but both passes read the same `old`
/// and write the same value, so the result is one step.
fn diffuse(layout: &Layout, gains: &mut [f64], spread: f64) {
    let old = gains.to_vec();
    for elevation in ring_elevations(layout) {
        let ring = ring(layout, elevation);
        let count = ring.len();
        if count < 3 {
            continue;
        }
        for (position, &index) in ring.iter().enumerate() {
            let previous = ring[(position + count - 1) % count];
            let next = ring[(position + 1) % count];
            gains[index] = (1.0 - spread) * old[index]
                + spread * (old[index] + old[previous] + old[next]) / 3.0;
        }
    }
}

fn normalize(gains: &mut [f64]) {
    let energy: f64 = gains.iter().map(|g| g * g).sum();
    if energy > 0.0 {
        let scale = energy.sqrt().recip();
        for g in gains.iter_mut() {
            *g *= scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index_of(layout: &Layout, name: &str) -> usize {
        layout
            .speakers
            .iter()
            .position(|s| s.name == name)
            .unwrap_or_else(|| panic!("{name} is not in {}", layout.name))
    }

    fn gain(layout: &Layout, gains: &[f64], name: &str) -> f64 {
        gains[index_of(layout, name)]
    }

    fn energy(gains: &[f64]) -> f64 {
        gains.iter().map(|g| g * g).sum()
    }

    /// Inverse participation ratio: 1 for one speaker, N for N equal
    /// speakers. Scale-invariant, so it measures spread alone.
    fn participation(gains: &[f64]) -> f64 {
        let squared = energy(gains);
        let quartic: f64 = gains.iter().map(|g| g * g * g * g).sum();
        squared * squared / quartic
    }

    const LAYOUTS: [&Layout; 3] = [&LAYOUT_714, &LAYOUT_916_WFX, &LAYOUT_916];

    /// A miniature of the 9.1.6 ingest shape: an ear ring, an intermediate
    /// ring at 30 deg and a top ring at 60 deg. The old two-ring pan never
    /// selected the 30-deg ring, so every object above the horizon went to
    /// the 60-deg speakers.
    const THREE_RING_SPEAKERS: [Speaker; 12] = [
        sp(0, "E0", 0.0, 0.0),
        sp(1, "E90", 90.0, 0.0),
        sp(2, "E180", 180.0, 0.0),
        sp(3, "E270", -90.0, 0.0),
        sp(4, "M45", 45.0, 30.0),
        sp(5, "M135", 135.0, 30.0),
        sp(6, "M225", -135.0, 30.0),
        sp(7, "M315", -45.0, 30.0),
        sp(8, "T45", 45.0, 60.0),
        sp(9, "T135", 135.0, 60.0),
        sp(10, "T225", -135.0, 60.0),
        sp(11, "T315", -45.0, 60.0),
    ];
    const THREE_RING: Layout = Layout {
        name: "three-ring",
        speakers: &THREE_RING_SPEAKERS,
    };

    /// A layout with an intermediate ring must use it. Each elevation is the
    /// equal-power crossfade of the two rings that bracket it, and an object
    /// exactly on a ring lands on that ring alone.
    #[test]
    fn every_distinct_ring_participates_in_the_elevation_crossfade() {
        for speaker in THREE_RING.speakers {
            if !speaker.pannable {
                continue;
            }
            let gains = pan(&THREE_RING, speaker.azimuth_deg, speaker.elevation_deg, 0.0);
            assert!(
                (gain(&THREE_RING, &gains, speaker.name) - 1.0).abs() < 1e-12,
                "{} should get unity at its own direction",
                speaker.name
            );
        }
        // Halfway between the ear and middle rings: equal-power mix of the
        // ear speaker and the two middle speakers that bracket azimuth 0.
        let halfway = pan(&THREE_RING, 0.0, 15.0, 0.0);
        assert!((gain(&THREE_RING, &halfway, "E0") - 0.5_f64.sqrt()).abs() < 1e-12);
        assert!((gain(&THREE_RING, &halfway, "M45") - 0.5).abs() < 1e-12);
        assert!((gain(&THREE_RING, &halfway, "M315") - 0.5).abs() < 1e-12);
        // Halfway between the middle and top rings.
        let upper = pan(&THREE_RING, 0.0, 45.0, 0.0);
        assert!((gain(&THREE_RING, &upper, "M45") - 0.5).abs() < 1e-12);
        assert!((gain(&THREE_RING, &upper, "M315") - 0.5).abs() < 1e-12);
        assert!((gain(&THREE_RING, &upper, "T45") - 0.5).abs() < 1e-12);
        assert!((gain(&THREE_RING, &upper, "T315") - 0.5).abs() < 1e-12);
        for gains in [&halfway, &upper] {
            assert!((energy(gains) - 1.0).abs() < 1e-12);
        }
        // The spread must not panic or leave the unit-energy sphere with the
        // extra ring present.
        let spread = pan(&THREE_RING, 0.0, 15.0, 1.0);
        assert!((energy(&spread) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn object_at_a_speaker_direction_is_unity_there_and_silent_elsewhere() {
        for layout in LAYOUTS {
            for (target, speaker) in layout.speakers.iter().enumerate() {
                if !speaker.pannable {
                    continue;
                }
                let gains = pan(layout, speaker.azimuth_deg, speaker.elevation_deg, 0.0);
                assert!(
                    (gains[target] - 1.0).abs() < 1e-12,
                    "{} {} should get unity, got {:.17}",
                    layout.name,
                    speaker.name,
                    gains[target]
                );
                for (other, neighbour) in layout.speakers.iter().enumerate() {
                    if other == target {
                        continue;
                    }
                    assert!(
                        gains[other].abs() < 1e-12,
                        "{} {} leaks {:.3e} into {}",
                        layout.name,
                        speaker.name,
                        gains[other],
                        neighbour.name
                    );
                }
                assert!((energy(&gains) - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn lfe_never_receives_object_energy() {
        for layout in LAYOUTS {
            let lfe = index_of(layout, "LFE");
            for azimuth in [0.0, 30.0, 120.0, 180.0, -90.0] {
                for elevation in [0.0, 22.5, 45.0] {
                    for size in [0.0, 0.5, 1.0] {
                        assert_eq!(
                            pan(layout, azimuth, elevation, size)[lfe],
                            0.0,
                            "{} LFE at az {azimuth} el {elevation} size {size}",
                            layout.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn interior_directions_preserve_unit_energy() {
        let directions = [
            (20.0, 0.0),
            (120.0, 0.0),
            (20.0, 22.5),
            (120.0, 30.0),
            (180.0, 0.0),
            (-60.0, 15.0),
        ];
        for layout in LAYOUTS {
            for (azimuth, elevation) in directions {
                for size in [0.0, 0.5, 1.0] {
                    let gains = pan(layout, azimuth, elevation, size);
                    assert!(
                        (energy(&gains) - 1.0).abs() <= 1e-12,
                        "{} az {azimuth} el {elevation} size {size}: energy {:.17}",
                        layout.name,
                        energy(&gains)
                    );
                }
            }
        }
    }

    /// A sample of directions where each size step widens the panning vector.
    /// This is not the universal spread law: between the two rings the
    /// crossfade diffuses two different neighbour sets, and at some
    /// intermediate elevations participation dips by a few hundredths between
    /// adjacent sizes. The contract every direction satisfies is
    /// `size_one_spreads_wider_than_size_zero_everywhere` below.
    /// `ABRAS_SABOTAGE_PAN_SPREAD=1` ignores the size and this test goes red.
    #[test]
    fn sampled_directions_increase_spread_with_size() {
        let directions = [
            (0.0, 0.0),
            (20.0, 0.0),
            (120.0, 0.0),
            (20.0, 22.5),
            // The exact 9.1.6 corner ring (4 speakers at 35.264 deg) spreads;
            // the 2-speaker top ring at 45 deg is already fully covered, so it
            // is not a spread case (see `exact_916_places_objects_on_the_yaml_ring`).
            (135.0, 35.264_389_682_754_654),
        ];
        let sizes = [0.0, 0.25, 0.5, 0.75, 1.0];
        for layout in LAYOUTS {
            for (azimuth, elevation) in directions {
                let mut previous = participation(&pan(layout, azimuth, elevation, sizes[0]));
                for &size in &sizes[1..] {
                    let current = participation(&pan(layout, azimuth, elevation, size));
                    assert!(
                        current > previous,
                        "{} az {azimuth} el {elevation}: spread {current} at size {size} \
                         is not above {previous}",
                        layout.name
                    );
                    previous = current;
                }
            }
        }
    }

    /// Size 1 spreads strictly wider than size 0 at every direction, including
    /// the crossfade elevations where the per-step monotonicity above does not
    /// hold. `ABRAS_SABOTAGE_PAN_SPREAD=1` ignores the size and this test goes
    /// red.
    #[test]
    fn size_one_spreads_wider_than_size_zero_everywhere() {
        for layout in LAYOUTS {
            // A ring with fewer than three speakers is already fully covered
            // by a point pan (`TSL/TSR` at 45 deg in the exact 9.1.6 set), so
            // diffusion has nothing to widen there. The elevations below stay
            // in the lower band for such a layout; the upper-band behaviour is
            // covered by the continuity sweep and the exact-placement test.
            let rings = ring_elevations(layout);
            let top = *rings.last().expect("a pannable ring");
            let elevations: Vec<f64> = if ring(layout, top).len() >= 3 {
                vec![0.0, 11.25, 22.5, 33.75, 45.0]
            } else {
                vec![0.0, 11.25, 22.5, 33.75]
            };
            let mut azimuth = -180.0;
            while azimuth < 180.0 {
                for &elevation in &elevations {
                    let point = participation(&pan(layout, azimuth, elevation, 0.0));
                    let full = participation(&pan(layout, azimuth, elevation, 1.0));
                    assert!(
                        full > point + 0.5,
                        "{} az {azimuth} el {elevation}: size 1 spreads {full}, \
                         only {point} for size 0",
                        layout.name
                    );
                }
                azimuth += 2.5;
            }
        }
    }

    #[test]
    fn layouts_never_route_to_bc_or_tc() {
        // WFX slots 8 (BC) and 11 (TC) are the bits the 7.1.4/9.1.6 masks
        // clear; no virtual array may invent speakers for them either.
        for layout in LAYOUTS {
            for speaker in layout.speakers {
                assert!(
                    speaker.slot != 8 && speaker.slot != 11,
                    "{} has a speaker on the BC/TC slot: {}",
                    layout.name,
                    speaker.name
                );
                assert!(speaker.name != "BC" && speaker.name != "TC");
            }
        }
        let mut exact_slots: Vec<usize> = LAYOUT_916.speakers.iter().map(|s| s.slot).collect();
        exact_slots.sort_unstable();
        assert_eq!(
            exact_slots,
            vec![0, 1, 2, 3, 4, 5, 9, 10, 12, 14, 15, 17, 18, 19, 20, 21],
            "the exact 9.1.6 set is MASK_9_1_6_BS2051"
        );
        let mut wfx_slots: Vec<usize> = LAYOUT_916_WFX.speakers.iter().map(|s| s.slot).collect();
        wfx_slots.sort_unstable();
        assert_eq!(
            wfx_slots,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 16, 17],
            "the WFX 9.1.6 set is MASK_9_1_6"
        );
        // Back-centre goes between BL and BR on both sets, never to a phantom
        // centre.
        for (layout, silent) in [
            (&LAYOUT_916, ["FL", "FR", "FC", "FWL", "FWR"]),
            (&LAYOUT_916_WFX, ["FL", "FR", "FC", "FLC", "FRC"]),
        ] {
            let back = pan(layout, 180.0, 0.0, 0.0);
            assert!((gain(layout, &back, "BL") - 0.5_f64.sqrt()).abs() < 1e-12);
            assert!((gain(layout, &back, "BR") - 0.5_f64.sqrt()).abs() < 1e-12);
            for name in silent {
                assert!(gain(layout, &back, name).abs() < 1e-12, "{name}");
            }
        }
        // WFX top-centre lands on TFC. The exact set has no TFC; an object at
        // the top centre splits between TSL and TSR.
        let wfx_top = pan(&LAYOUT_916_WFX, 0.0, 45.0, 0.0);
        assert!((gain(&LAYOUT_916_WFX, &wfx_top, "TFC") - 1.0).abs() < 1e-12);
        let exact_top = pan(&LAYOUT_916, 0.0, 45.0, 0.0);
        assert!((gain(&LAYOUT_916, &exact_top, "TSL") - 0.5_f64.sqrt()).abs() < 1e-12);
        assert!((gain(&LAYOUT_916, &exact_top, "TSR") - 0.5_f64.sqrt()).abs() < 1e-12);
        for name in ["FL", "FR", "FC", "TFL"] {
            assert!(gain(&LAYOUT_916, &exact_top, name).abs() < 1e-12, "{name}");
        }
    }

    /// The exact 9.1.6 array is the yaml, not a WFX approximation: the four
    /// extension slots carry the wide/side positions, and the top corners sit
    /// at `atan2(1, sqrt(2)) = 35.264389682754654` deg, not 45.
    #[test]
    fn exact_916_places_objects_on_the_yaml_ring() {
        // A top-corner object lands exactly on TFL.
        let corner = pan(&LAYOUT_916, 45.0, 35.264_389_682_754_654, 0.0);
        assert!((gain(&LAYOUT_916, &corner, "TFL") - 1.0).abs() < 1e-12);
        for name in ["TSL", "TFR", "TBL", "TBR", "FL", "FC"] {
            assert!(gain(&LAYOUT_916, &corner, name).abs() < 1e-12, "{name}");
        }
        // The front-wide pair is its own slot at +/-63.43494882292201 deg.
        let wide = pan(&LAYOUT_916, 63.434_948_822_922_01, 0.0, 0.0);
        assert!((gain(&LAYOUT_916, &wide, "FWL") - 1.0).abs() < 1e-12);
        let wide_r = pan(&LAYOUT_916, -63.434_948_822_922_01, 0.0, 0.0);
        assert!((gain(&LAYOUT_916, &wide_r, "FWR") - 1.0).abs() < 1e-12);
        // A top-side object lands exactly on TSL/TSR.
        let side = pan(&LAYOUT_916, 90.0, 45.0, 0.0);
        assert!((gain(&LAYOUT_916, &side, "TSL") - 1.0).abs() < 1e-12);
        assert!(gain(&LAYOUT_916, &side, "TSR").abs() < 1e-12);
        // An object between the two top rings mixes the TFL and TSL rings.
        let mixed = pan(&LAYOUT_916, 45.0, 40.0, 0.0);
        let (tfl, tsl, tsr) = (
            gain(&LAYOUT_916, &mixed, "TFL"),
            gain(&LAYOUT_916, &mixed, "TSL"),
            gain(&LAYOUT_916, &mixed, "TSR"),
        );
        assert!(
            tfl > tsl && tsl > tsr && tsr > 0.0,
            "TFL {tfl} TSL {tsl} TSR {tsr}"
        );
        // The WFX array keeps its own angles: TFL is a 45 deg top corner
        // there, and FLC owns the front-wide role.
        let wfx_corner = pan(&LAYOUT_916_WFX, 45.0, 45.0, 0.0);
        assert!((gain(&LAYOUT_916_WFX, &wfx_corner, "TFL") - 1.0).abs() < 1e-12);
        let wfx_wide = pan(&LAYOUT_916_WFX, 15.0, 0.0, 0.0);
        assert!((gain(&LAYOUT_916_WFX, &wfx_wide, "FLC") - 1.0).abs() < 1e-12);
    }

    /// The multi-ring bracket must be bit-identical to the old two-ring
    /// formula on a two-ring layout: `t = e / top` was already
    /// `(e - 0) / (top - 0)`, and the ring weights are the same `cos`/`sin`.
    #[test]
    fn two_ring_crossfade_is_bit_identical_to_the_legacy_formula() {
        for layout in [&LAYOUT_714, &LAYOUT_916_WFX] {
            let rings = ring_elevations(layout);
            assert_eq!(
                rings.len(),
                2,
                "{} must remain a two-ring layout",
                layout.name
            );
            let top = rings[1];
            let count = layout.speakers.len();
            for elevation in [0.0, 11.25, 22.5, 33.75] {
                for azimuth in [-120.0, -30.0, 0.0, 47.5, 180.0] {
                    let got = pan(layout, azimuth, elevation, 0.0);
                    let crossfade = (elevation / top) * FRAC_PI_2;
                    let (ear_weight, top_weight) = (crossfade.cos(), crossfade.sin());
                    let mut ear = vec![0.0; count];
                    let mut upper = vec![0.0; count];
                    ring_gains(layout, &ring(layout, 0.0), azimuth, &mut ear);
                    ring_gains(layout, &ring(layout, top), azimuth, &mut upper);
                    let mut want: Vec<f64> = ear
                        .iter()
                        .zip(&upper)
                        .map(|(&a, &b)| ear_weight * a + top_weight * b)
                        .collect();
                    normalize(&mut want);
                    for (index, (actual, expected)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            actual.to_bits(),
                            expected.to_bits(),
                            "{} az {azimuth} el {elevation} speaker {index}",
                            layout.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn azimuth_sweep_is_continuous() {
        // 0.5-degree steps: the worst legitimate step measured over both
        // layouts is 0.066 (the narrow 15-degree FC..FLC cell in 9.1.6); a
        // nearest-speaker assigner jumps by sqrt(2) at a cell boundary.
        let step = 0.5;
        let limit = 0.1;
        for layout in LAYOUTS {
            for elevation in [0.0, 22.5, 35.264_389_682_754_654, 40.0, 45.0] {
                let mut previous = pan(layout, 0.0, elevation, 0.0);
                for tick in 1..=720 {
                    let azimuth = tick as f64 * step;
                    let gains = pan(layout, azimuth, elevation, 0.0);
                    let jump: f64 = gains
                        .iter()
                        .zip(&previous)
                        .map(|(now, before)| (now - before) * (now - before))
                        .sum::<f64>()
                        .sqrt();
                    assert!(
                        jump < limit,
                        "{} el {elevation}: {jump} gain jump at az {azimuth}",
                        layout.name
                    );
                    previous = gains;
                }
            }
        }
    }

    #[test]
    fn adm_cartesian_azimuth_is_zero_front_and_positive_right() {
        // Omniphony: ADM x = right, y = front, z = up, azimuth = atan2(x, y).
        let (right, elevation) = adm_cartesian_to_direction([1.0, 0.0, 0.0]);
        assert!(
            (right + 90.0).abs() < 1e-9,
            "ADM +x is hard right, got {right}"
        );
        assert!(elevation.abs() < 1e-12);
        let (left, _) = adm_cartesian_to_direction([-1.0, 0.0, 0.0]);
        assert!((left - 90.0).abs() < 1e-9);
        let (front, _) = adm_cartesian_to_direction([0.0, 1.0, 0.0]);
        assert!(front.abs() < 1e-12);
        let (_, up) = adm_cartesian_to_direction([0.0, 0.0, 1.0]);
        assert!((up - 90.0).abs() < 1e-9);
        let (_, down) = adm_cartesian_to_direction([0.0, 0.0, -1.0]);
        assert!((down + 90.0).abs() < 1e-9);
    }

    /// A NaN component must leave the direction non-finite so the tracker's
    /// non-finite refusal sees it. `[0, 0, NaN]` is the case the old pole
    /// branch silently mapped to front centre.
    /// `ABRAS_SABOTAGE_PAN_ADM_POLE_BRANCH=1` restores that branch and this
    /// test goes red.
    #[test]
    fn non_finite_adm_positions_stay_non_finite() {
        for bad in [
            [0.0, 0.0, f64::NAN],
            [f64::NAN, 0.0, 0.0],
            [0.0, f64::NAN, 0.0],
        ] {
            let (azimuth, elevation) = adm_cartesian_to_direction(bad);
            assert!(
                !azimuth.is_finite() || !elevation.is_finite(),
                "{bad:?} produced the finite direction ({azimuth}, {elevation})"
            );
        }
    }

    #[test]
    fn adm_left_and_right_are_not_mirrored() {
        let layout = &LAYOUT_714;
        // Front-left at 30 degrees: ADM x = -sin 30, y = cos 30.
        let (sin30, cos30) = (30.0_f64.to_radians().sin(), 30.0_f64.to_radians().cos());
        let front_left = [-sin30, cos30, 0.0];
        let (azimuth, elevation) = adm_cartesian_to_direction(front_left);
        let gains = pan(layout, azimuth, elevation, 0.0);
        assert!((gain(layout, &gains, "FL") - 1.0).abs() < 1e-9);
        assert!(gain(layout, &gains, "FR").abs() < 1e-9);
        // Mirrored: ADM +x.
        let front_right = [sin30, cos30, 0.0];
        let (azimuth, elevation) = adm_cartesian_to_direction(front_right);
        let gains = pan(layout, azimuth, elevation, 0.0);
        assert!((gain(layout, &gains, "FR") - 1.0).abs() < 1e-9);
        assert!(gain(layout, &gains, "FL").abs() < 1e-9);
    }

    #[test]
    fn front_and_back_objects_stay_front_and_back() {
        let layout = &LAYOUT_714;
        let (azimuth, elevation) = adm_cartesian_to_direction([0.0, 1.0, 0.0]);
        let front = pan(layout, azimuth, elevation, 0.0);
        assert!((gain(layout, &front, "FC") - 1.0).abs() < 1e-12);
        let (azimuth, elevation) = adm_cartesian_to_direction([0.0, -1.0, 0.0]);
        let back = pan(layout, azimuth, elevation, 0.0);
        assert!((gain(layout, &back, "BL") - 0.5_f64.sqrt()).abs() < 1e-12);
        assert!((gain(layout, &back, "BR") - 0.5_f64.sqrt()).abs() < 1e-12);
        for name in ["FL", "FR", "FC", "TFL", "TFR"] {
            assert!(gain(layout, &back, name).abs() < 1e-12, "{name}");
        }
    }

    #[test]
    fn bridge_polar_uses_the_declared_sign() {
        // BRIDGE_API.md: polar azimuth 0 = front, -90 = left, +90 = right.
        let (azimuth, elevation) = bridge_polar_to_direction([90.0, 0.0, 1.0]);
        assert!((azimuth + 90.0).abs() < 1e-12);
        assert_eq!(elevation, 0.0);
        let layout = &LAYOUT_714;
        let right = pan(layout, azimuth, elevation, 0.0);
        assert!(gain(layout, &right, "SR") + gain(layout, &right, "FR") > 0.99);
        for name in ["FL", "SL", "FC"] {
            assert!(gain(layout, &right, name).abs() < 1e-12, "{name}");
        }
        let (azimuth, _) = bridge_polar_to_direction([-90.0, 0.0, 1.0]);
        let left = pan(layout, azimuth, 0.0, 0.0);
        assert!(gain(layout, &left, "SL") + gain(layout, &left, "FL") > 0.99);
        for name in ["FR", "SR", "FC"] {
            assert!(gain(layout, &left, name).abs() < 1e-12, "{name}");
        }
    }

    #[test]
    fn oamd_size_scalar_is_the_largest_extent_clamped() {
        assert_eq!(oamd_size_scalar([0.0, 0.0, 0.0]), 0.0);
        assert_eq!(oamd_size_scalar([0.5, -0.25, 0.75]), 0.75);
        assert_eq!(oamd_size_scalar([-2.0, 0.0, 0.0]), 1.0);
        assert_eq!(oamd_size_scalar([f64::NAN, 0.2, 0.0]), 0.2);
    }

    #[test]
    fn object_gain_scales_energy() {
        let layout = &LAYOUT_714;
        let gains = pan_object(layout, 30.0, 0.0, [0.0; 3], -6.0);
        let expected = 10f64.powf(-6.0 / 10.0);
        assert!((energy(&gains) - expected).abs() < 1e-12);
        assert!((gain(layout, &gains, "FL") - 10f64.powf(-6.0 / 20.0)).abs() < 1e-12);
    }

    /// A non-finite OAMD gain is not an amplitude. It used to bypass the
    /// scaling branch and return the unit-energy panning vector, which made a
    /// NaN/+inf gain indistinguishable from 0 dB. It must mute the object.
    #[test]
    fn non_finite_object_gain_mutes_instead_of_passing_unity() {
        for layout in LAYOUTS {
            for gain_db in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let gains = pan_object(layout, 30.0, 0.0, [0.0; 3], gain_db);
                assert!(
                    gains.iter().all(|&g| g == 0.0),
                    "{} gain_db {gain_db} produced {:?}",
                    layout.name,
                    gains
                );
                let mut out = Vec::new();
                pan_object_into(layout, 30.0, 0.0, [0.0; 3], gain_db, &mut out);
                assert_eq!(out, gains, "{} gain_db {gain_db}", layout.name);
            }
        }
    }

    #[test]
    fn non_finite_input_falls_back_to_front_centre() {
        let gains = pan(&LAYOUT_714, f64::NAN, f64::NAN, f64::NAN);
        assert!((gain(&LAYOUT_714, &gains, "FC") - 1.0).abs() < 1e-12);
    }

    /// The cache-refill entry point must return exactly `pan_object`'s gain
    /// bits, including for non-finite input and a `-inf` dB (silent) gain.
    #[test]
    fn pan_object_into_matches_pan_object_bit_for_bit() {
        for layout in LAYOUTS {
            for azimuth in [-180.0, -60.0, 0.0, 30.0, 127.5, 359.0] {
                for elevation in [-90.0, 0.0, 22.5, 45.0, 90.0] {
                    for size in [[0.0; 3], [0.4, 0.2, 0.0], [1.0, 1.0, 1.0]] {
                        for gain_db in [-40.0, -6.0, 0.0, 12.0, f64::NEG_INFINITY] {
                            let expected = pan_object(layout, azimuth, elevation, size, gain_db);
                            let mut out = Vec::new();
                            pan_object_into(layout, azimuth, elevation, size, gain_db, &mut out);
                            assert_eq!(out.len(), expected.len());
                            for (index, (actual, expected)) in out.iter().zip(&expected).enumerate()
                            {
                                assert_eq!(
                                    actual.to_bits(),
                                    expected.to_bits(),
                                    "{} az {azimuth} el {elevation} size {size:?} \
                                     gain {gain_db} speaker {index}",
                                    layout.name
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Pulkki 1997's pairwise law: inside one ring cell the two gains are the
    /// sine-rule solution, normalised to unit energy —
    /// `g_first / g_second == sin(span - offset) / sin(offset)` for the
    /// adjacent pair bracketing the azimuth. Every ring with at least three
    /// speakers is swept at quarter, half and three-quarter cell offsets.
    /// `ABRAS_SABOTAGE_PAN_SIN_RULE=1` swaps in a linear crossfade, which keeps
    /// unit energy and unity at the speakers, so only this ratio law can tell
    /// the two apart.
    #[test]
    fn vbap_pair_gain_ratio_follows_the_sine_rule() {
        for layout in LAYOUTS {
            for elevation in ring_elevations(layout) {
                let members = ring(layout, elevation);
                if members.len() < 3 {
                    continue;
                }
                for (position, &first) in members.iter().enumerate() {
                    let second = members[(position + 1) % members.len()];
                    let start = layout.speakers[first].azimuth_deg.rem_euclid(360.0);
                    let end = layout.speakers[second].azimuth_deg.rem_euclid(360.0);
                    let span = (end - start).rem_euclid(360.0);
                    // A zero span is a duplicated azimuth; a half-turn span is
                    // the degenerate pair covered by its own test.
                    if span <= 1e-9 || span >= 179.999 {
                        continue;
                    }
                    for fraction in [0.25, 0.5, 0.75] {
                        let offset = span * fraction;
                        let azimuth = (start + offset).rem_euclid(360.0);
                        let gains = pan(layout, azimuth, elevation, 0.0);
                        let far = (span - offset).to_radians().sin();
                        let near = offset.to_radians().sin();
                        let norm = far.hypot(near);
                        let cell = format!(
                            "{} el {elevation} cell {}..{} az {azimuth}",
                            layout.name, layout.speakers[first].name, layout.speakers[second].name
                        );
                        assert!(
                            (gains[first] - far / norm).abs() < 1e-12,
                            "{cell}: first gain {} != {}",
                            gains[first],
                            far / norm
                        );
                        assert!(
                            (gains[second] - near / norm).abs() < 1e-12,
                            "{cell}: second gain {} != {}",
                            gains[second],
                            near / norm
                        );
                        for (index, &value) in gains.iter().enumerate() {
                            if index != first && index != second {
                                assert!(value.abs() < 1e-12, "{cell}: leaks {value} into {index}");
                            }
                        }
                        assert!((energy(&gains) - 1.0).abs() < 1e-12, "{cell}: energy");
                        // The other half of the law: the pair reconstructs at
                        // least a single speaker's amplitude (equality only at
                        // mid-cell, where both sines are equal).
                        assert!(
                            gains[first] + gains[second] >= 1.0 - 1e-12,
                            "{cell}: amplitude sum {}",
                            gains[first] + gains[second]
                        );
                    }
                }
            }
        }
    }

    /// A two-speaker ring that is not a half-turn apart is an ordinary VBAP
    /// pair, not the antipodal degenerate case: the sine rule applies, so the
    /// speaker directions stay exact deltas and the cell midpoint splits by
    /// the sine law. `ABRAS_SABOTAGE_PAN_TWO_RING_SPAN=1` drops the span gate
    /// and this test goes red (0.7071 at the second speaker instead of unity).
    #[test]
    fn two_speaker_ring_pans_by_the_sine_rule_unless_antipodal() {
        const PAIR: [Speaker; 2] = [sp(0, "A", 0.0, 0.0), sp(1, "B", 90.0, 0.0)];
        const LAYOUT: Layout = Layout {
            name: "pair-90",
            speakers: &PAIR,
        };
        for (azimuth, target) in [(0.0, 0usize), (90.0, 1)] {
            let gains = pan(&LAYOUT, azimuth, 0.0, 0.0);
            assert_eq!(
                gains[target].to_bits(),
                1.0_f64.to_bits(),
                "az {azimuth}: speaker {target} is not unity: {gains:?}"
            );
            assert_eq!(
                gains[1 - target].to_bits(),
                0.0_f64.to_bits(),
                "az {azimuth}: speaker {} is not silent: {gains:?}",
                1 - target
            );
        }
        let midpoint = pan(&LAYOUT, 45.0, 0.0, 0.0);
        let half = 45.0_f64.to_radians().sin();
        assert!(
            (midpoint[0] - half).abs() < 1e-12 && (midpoint[1] - half).abs() < 1e-12,
            "midpoint split is not the sine law: {midpoint:?}"
        );
        assert!(
            (energy(&midpoint) - 1.0).abs() < 1e-12,
            "midpoint energy: {midpoint:?}"
        );
    }

    /// Elevation rings are keyed by exact equality, the same test [`ring`]
    /// uses for membership: a speaker one ULP away from its neighbour must
    /// stay pannable instead of being deduplicated away.
    /// `ABRAS_SABOTAGE_PAN_ELEVATION_DEDUP=1` restores the `1e-9` tolerance
    /// and this test goes red (the upper speaker is dropped).
    #[test]
    fn elevation_rings_use_exact_equality() {
        const NEAR: [Speaker; 2] = [sp(0, "LOW", 0.0, 30.0), sp(1, "HIGH", 0.0, 30.0 + 1e-12)];
        const LAYOUT: Layout = Layout {
            name: "near-rings",
            speakers: &NEAR,
        };
        for (elevation, target) in [(30.0, 0usize), (30.0 + 1e-12, 1)] {
            let gains = pan(&LAYOUT, 0.0, elevation, 0.0);
            assert_eq!(
                gains[target].to_bits(),
                1.0_f64.to_bits(),
                "el {elevation:e}: speaker {target} is not unity: {gains:?}"
            );
            assert_eq!(
                gains[1 - target].to_bits(),
                0.0_f64.to_bits(),
                "el {elevation:e}: speaker {} is not silent: {gains:?}",
                1 - target
            );
        }
    }

    /// At a speaker direction the rendered object must be a delta: that
    /// speaker carries exactly `gain_db_to_linear(gain_db)`, bit for bit, and
    /// every other speaker is exactly `+0.0`. Covers every pannable speaker in
    /// all three layouts, including the 9.1.6 middle ring and the antipodal
    /// top pair. `ABRAS_SABOTAGE_PAN_DELTA_GAIN=1` nudges the finite gain by
    /// one ULP and this test goes red; `ABRAS_SABOTAGE_PAN_RING_SNAP=1`
    /// disables the exact-direction snaps and it goes red at the middle ring
    /// and at the top pair's far speaker.
    #[test]
    fn exact_direction_delta_rendering_is_bit_exact() {
        for layout in LAYOUTS {
            for (target, speaker) in layout.speakers.iter().enumerate() {
                if !speaker.pannable {
                    continue;
                }
                for gain_db in [-40.0, -6.0, 0.0, 12.0] {
                    let gains = pan_object(
                        layout,
                        speaker.azimuth_deg,
                        speaker.elevation_deg,
                        [0.0; 3],
                        gain_db,
                    );
                    let want = gain_db_to_linear(gain_db);
                    assert_eq!(
                        gains[target].to_bits(),
                        want.to_bits(),
                        "{} {} gain {gain_db}: {} != {want}",
                        layout.name,
                        speaker.name,
                        gains[target]
                    );
                    for (index, &value) in gains.iter().enumerate() {
                        if index == target {
                            continue;
                        }
                        assert_eq!(
                            value.to_bits(),
                            0.0_f64.to_bits(),
                            "{} {} gain {gain_db}: leaks {value:e} into {}",
                            layout.name,
                            speaker.name,
                            layout.speakers[index].name
                        );
                    }
                }
            }
        }
    }

    /// Degenerate arrays stay defined instead of panicking or routing energy
    /// nowhere: a layout with no pannable speaker renders silence (there is no
    /// target to reject into), a single-speaker layout is unity there at every
    /// direction and size, and the 180-degree two-speaker ring — the exact
    /// 9.1.6 top ring, TSL/TSR at +/-90 deg — uses the great-circle split, not
    /// the sine rule, which is discontinuous at its speakers.
    /// `ABRAS_SABOTAGE_PAN_DEGENERATE_RING=1` restores the sine rule for that
    /// pair and this test goes red.
    #[test]
    fn degenerate_layouts_stay_silent_or_defined() {
        const NO_SPEAKERS: Layout = Layout {
            name: "empty",
            speakers: &[],
        };
        const ONLY_LFE: [Speaker; 1] = [Speaker {
            slot: 3,
            name: "LFE",
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            pannable: false,
        }];
        const LFE_ONLY: Layout = Layout {
            name: "lfe-only",
            speakers: &ONLY_LFE,
        };
        const ONE_SPEAKER: [Speaker; 1] = [sp(0, "S", 0.0, 0.0)];
        const SINGLE: Layout = Layout {
            name: "single",
            speakers: &ONE_SPEAKER,
        };

        assert!(pan(&NO_SPEAKERS, 30.0, 20.0, 0.0).is_empty());
        assert!(pan_object(&NO_SPEAKERS, 30.0, 20.0, [0.2; 3], -6.0).is_empty());
        for layout in [&NO_SPEAKERS, &LFE_ONLY] {
            let gains = pan(layout, 30.0, 20.0, 0.5);
            assert!(
                gains.iter().all(|&g| g == 0.0),
                "{} routed energy with no pannable target: {gains:?}",
                layout.name
            );
            let object = pan_object(layout, -120.0, 80.0, [0.5; 3], 0.0);
            assert!(
                object.iter().all(|&g| g == 0.0),
                "{}: {object:?}",
                layout.name
            );
        }
        for azimuth in [-180.0, -37.5, 0.0, 90.0, 359.0] {
            for elevation in [-90.0, 0.0, 30.0, 90.0] {
                for size in [0.0, 1.0] {
                    let gains = pan(&SINGLE, azimuth, elevation, size);
                    assert_eq!(
                        gains,
                        [1.0],
                        "single-speaker layout az {azimuth} el {elevation} size {size}"
                    );
                }
            }
        }
        // TSL/TSR at +/-90 deg, 45 deg elevation: cos/sin of half the angular
        // distance to the first speaker (TSL), continuous over the circle.
        for (azimuth, half_deg) in [(45.0, 22.5_f64), (135.0, 22.5), (0.0, 45.0)] {
            let gains = pan(&LAYOUT_916, azimuth, 45.0, 0.0);
            let half = half_deg.to_radians();
            assert!(
                (gain(&LAYOUT_916, &gains, "TSL") - half.cos()).abs() < 1e-12,
                "az {azimuth}: TSL {} != {}",
                gain(&LAYOUT_916, &gains, "TSL"),
                half.cos()
            );
            assert!(
                (gain(&LAYOUT_916, &gains, "TSR") - half.sin()).abs() < 1e-12,
                "az {azimuth}: TSR {} != {}",
                gain(&LAYOUT_916, &gains, "TSR"),
                half.sin()
            );
            assert!((energy(&gains) - 1.0).abs() < 1e-12, "az {azimuth}: energy");
        }
    }

    /// A reused output buffer must not carry history: `pan_object_into` clears
    /// first, so the same call yields the same bits whatever the buffer held
    /// before. That is the deterministic overlay order the renderer relies on
    /// when objects are summed in ascending order into a freshly written
    /// block. `ABRAS_SABOTAGE_PAN_OVERLAY_APPEND=1` appends instead of
    /// clearing and this test goes red.
    #[test]
    fn pan_object_into_is_history_independent() {
        for layout in LAYOUTS {
            let first = pan_object(layout, 30.0, 0.0, [0.0; 3], -6.0);
            let second = pan_object(layout, 120.0, 20.0, [0.2, 0.1, 0.0], 3.0);
            let mut buffer = first;
            for round in 0..2 {
                pan_object_into(layout, 120.0, 20.0, [0.2, 0.1, 0.0], 3.0, &mut buffer);
                assert_eq!(buffer.len(), second.len(), "{} round {round}", layout.name);
                for (index, (got, want)) in buffer.iter().zip(&second).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{} round {round} speaker {index}: a reused buffer changed the overlay",
                        layout.name
                    );
                }
            }
        }
    }
}

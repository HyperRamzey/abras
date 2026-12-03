//! Layout pin for the `bridge_api` 0.6.0 declaration mirror.
//!
//! Ground truth: upstream `omniphony-renderer/bridge_api/abi-baseline.txt` at
//! commit `353e135fa01e181bea36d83099a5951fd5c34180`, SHA-256
//! `c17db6cc9e1164a6eabd6198244977bb84e4e8cd29f90797815d94d5a0523e7d` (717
//! lines), the same provenance recorded in this crate's README. Every
//! `size`/`align` below is quoted from a `type ... size= align=` line in that
//! file; the offsets are the `repr(C)` consequence of the field order it lists,
//! checked with `core::mem::offset_of!` so a field reorder is caught even when
//! the total size is unchanged.
//!
//! `abi_stable` layout-checks the root module prefix (`BridgeLib`: five
//! function pointers) when a plugin loads through `init_root_module`. It does
//! not layout-check the data types behind the vtable (`REvent`,
//! `RDecodedFrame`, ...), so drift there would cross the ABI silently and
//! corrupt decoded audio. This test is that missing check.
//!
//! The root module prefix is layout-checked by `abi_stable` at load; the
//! `FormatBridge` vtable prefix is not queried by the host through its field
//! offsets, so its size is pinned here too (baseline `type VTable [bridge_api
//! repr=C size=96 align=8]`, `prefix, first suffix field 13`).
//!
//! Sabotage: `ABRAS_SABOTAGE_BRIDGE_LAYOUT=1` perturbs the measured `REvent`
//! size, `REvent::gain_db` offset and `FormatBridge` vtable size, so the size
//! and offset tests go red under it. `ABRAS_SABOTAGE_BRIDGE_BASELINE=1`
//! perturbs the vendored baseline's expected line count, and that test goes
//! red.

use std::mem::{align_of, offset_of, size_of};

use abi_stable::std_types::{RBox, ROption, RSlice, RString, RVec};
use bridge_api::{
    BridgeLib, BridgeLibRef, FormatBridgeBox, I32_PCM_FULL_SCALE, RChannelGain, RChannelLabel,
    RChannelPose, RChannelTag, RCoordinateFormat, RDecodedFrame, REvent, RInputTransport,
    RLogLevel, RMetadataFrame, RNameUpdate, RObjectChannel, RProbe, RProbeVerdict, RPushResult,
    RSourceFamily, RVbapCartesianDefaults, RVbapTableMode,
};

fn sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_BRIDGE_LAYOUT")
            .ok()
            .as_deref(),
        Some("1") | Some("true")
    )
}

fn baseline_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_BRIDGE_BASELINE")
            .ok()
            .as_deref(),
        Some("1") | Some("true")
    )
}

/// The vtable prefix instantiation the boxed trait object uses: the self type
/// is erased to `()` and the pointer kind is `RBox<()>` (see
/// `FormatBridgeBox`). `VTable_Prefix` is the prefix half of the generated
/// `VTable` struct — the 96-byte layout the baseline prints as `type VTable`
/// with `prefix, first suffix field 13`; the full struct (120 bytes here)
/// also carries the three defaulted suffix slots and is not what the prefix
/// pointer addresses.
type FormatBridgeVTable = bridge_api::FormatBridge_trait::VTable_Prefix<(), RBox<()>>;

fn check_size(bad: &mut Vec<String>, name: &str, actual: (usize, usize), baseline: (usize, usize)) {
    if actual != baseline {
        bad.push(format!(
            "{name}: measured size {} align {}, baseline size {} align {}",
            actual.0, actual.1, baseline.0, baseline.1
        ));
    }
}

macro_rules! size_of_matches {
    ($bad:expr, $ty:ty, $size:expr, $align:expr) => {
        check_size(
            &mut $bad,
            stringify!($ty),
            (size_of::<$ty>(), align_of::<$ty>()),
            ($size, $align),
        )
    };
}

fn check_offset(bad: &mut Vec<String>, name: &str, actual: usize, baseline: usize) {
    if actual != baseline {
        bad.push(format!(
            "{name}: measured offset {actual}, baseline offset {baseline}"
        ));
    }
}

macro_rules! offset_of_matches {
    ($bad:expr, $ty:ty, $field:ident, $offset:expr) => {
        check_offset(
            &mut $bad,
            concat!(stringify!($ty), ".", stringify!($field)),
            offset_of!($ty, $field),
            $offset,
        )
    };
}

#[test]
fn sizes_and_alignments_match_the_published_baseline() {
    let mut bad = Vec::new();

    // `repr=Int(U8) size=1 align=1` — the ABI's enum and flag types.
    size_of_matches!(bad, RChannelLabel, 1, 1);
    size_of_matches!(bad, RProbeVerdict, 1, 1);
    size_of_matches!(bad, RInputTransport, 1, 1);
    size_of_matches!(bad, RCoordinateFormat, 1, 1);
    size_of_matches!(bad, RVbapTableMode, 1, 1);
    size_of_matches!(bad, RLogLevel, 1, 1);

    // Small `repr=C` value types.
    size_of_matches!(bad, RProbe, 12, 4);
    size_of_matches!(bad, RObjectChannel, 8, 4);
    size_of_matches!(bad, RChannelGain, 8, 4);
    size_of_matches!(bad, RChannelPose, 12, 4);
    size_of_matches!(bad, RVbapCartesianDefaults, 20, 4);

    // Composite metadata/audio types behind the vtable.
    size_of_matches!(bad, RNameUpdate, 40, 8);
    size_of_matches!(bad, RSourceFamily, 96, 8);
    size_of_matches!(bad, RChannelTag, 128, 8);
    size_of_matches!(bad, RMetadataFrame, 144, 8);
    size_of_matches!(bad, RDecodedFrame, 128, 8);
    size_of_matches!(bad, RPushResult, 72, 8);

    // The root module prefix and the erased trait object.
    size_of_matches!(bad, BridgeLib, 40, 8);
    size_of_matches!(bad, BridgeLibRef, 8, 8);
    size_of_matches!(bad, FormatBridgeBox, 24, 8);

    // The `FormatBridge` vtable prefix. The baseline lists it as
    // `type VTable [bridge_api repr=C size=96 align=8]`, `prefix, first suffix
    // field 13`: 8 bytes for `_sabi_vtable` (the `_sabi_tys` phantom is a
    // ZST) plus the 11 required method pointers. The three defaulted methods
    // (`source_family`, `source_label`, `channel_tags`) follow the prefix as
    // suffix fields, so a required method added, removed, or given a default
    // moves this size by one pointer. The field index 13 itself has no Rust
    // query; the size is what pins the prefix length here.
    // Sabotage: simulates one extra vtable slot.
    let vtable_size = size_of::<FormatBridgeVTable>() + if sabotage() { 8 } else { 0 };
    check_size(
        &mut bad,
        "FormatBridge_trait::VTable_Prefix",
        (vtable_size, align_of::<FormatBridgeVTable>()),
        (96, 8),
    );

    // Containers the declarations embed (`abi_stable` types).
    size_of_matches!(bad, RString, 32, 8);
    size_of_matches!(bad, RVec<u8>, 32, 8);
    size_of_matches!(bad, RSlice<'static, u8>, 16, 8);
    size_of_matches!(bad, ROption<i8>, 2, 1);

    // Sabotage hook: simulate an 8-byte declaration drift on REvent.
    let event_size = size_of::<REvent>() + if sabotage() { 8 } else { 0 };
    check_size(
        &mut bad,
        "REvent",
        (event_size, align_of::<REvent>()),
        (88, 8),
    );

    assert!(
        bad.is_empty(),
        "ABI size/align drift against bridge_api 0.6.0 baseline:\n{}",
        bad.join("\n")
    );
}

#[test]
fn field_offsets_match_the_repr_c_baseline_order() {
    let mut bad = Vec::new();

    offset_of_matches!(bad, RProbe, verdict, 0);
    offset_of_matches!(bad, RProbe, offset, 4);
    offset_of_matches!(bad, RProbe, needed, 8);

    offset_of_matches!(bad, RObjectChannel, id, 0);
    offset_of_matches!(bad, RObjectChannel, channel, 4);

    offset_of_matches!(bad, RChannelGain, channel, 0);
    offset_of_matches!(bad, RChannelGain, gain_db, 4);

    offset_of_matches!(bad, RChannelPose, label, 0);
    offset_of_matches!(bad, RChannelPose, azimuth_deg, 4);
    offset_of_matches!(bad, RChannelPose, elevation_deg, 8);

    offset_of_matches!(bad, RVbapCartesianDefaults, x_size, 0);
    offset_of_matches!(bad, RVbapCartesianDefaults, y_size, 4);
    offset_of_matches!(bad, RVbapCartesianDefaults, z_size, 8);
    offset_of_matches!(bad, RVbapCartesianDefaults, z_neg_size, 12);
    offset_of_matches!(bad, RVbapCartesianDefaults, allow_negative_z, 16);

    offset_of_matches!(bad, REvent, id, 0);
    offset_of_matches!(bad, REvent, sample_pos, 8);
    offset_of_matches!(bad, REvent, has_pos, 16);
    offset_of_matches!(bad, REvent, pos, 24);
    offset_of_matches!(bad, REvent, size, 56);
    offset_of_matches!(bad, REvent, ramp_duration, 80);
    // Sabotage hook: simulate the documented order moving `gain_db`.
    let gain_db = offset_of!(REvent, gain_db) + if sabotage() { 8 } else { 0 };
    check_offset(&mut bad, "REvent.gain_db", gain_db, 48);

    offset_of_matches!(bad, RNameUpdate, id, 0);
    offset_of_matches!(bad, RNameUpdate, name, 8);

    offset_of_matches!(bad, RSourceFamily, name, 0);
    offset_of_matches!(bad, RSourceFamily, label, 32);
    offset_of_matches!(bad, RSourceFamily, default_mode, 64);

    offset_of_matches!(bad, RChannelTag, kind, 0);
    offset_of_matches!(bad, RChannelTag, language, 32);
    offset_of_matches!(bad, RChannelTag, label, 64);
    offset_of_matches!(bad, RChannelTag, channels, 96);

    offset_of_matches!(bad, RMetadataFrame, events, 0);
    offset_of_matches!(bad, RMetadataFrame, object_channels, 32);
    offset_of_matches!(bad, RMetadataFrame, channel_gains, 64);
    offset_of_matches!(bad, RMetadataFrame, name_updates, 96);
    offset_of_matches!(bad, RMetadataFrame, sample_pos, 128);
    offset_of_matches!(bad, RMetadataFrame, ramp_duration, 136);

    offset_of_matches!(bad, RDecodedFrame, sampling_frequency, 0);
    offset_of_matches!(bad, RDecodedFrame, sample_count, 4);
    offset_of_matches!(bad, RDecodedFrame, channel_count, 8);
    offset_of_matches!(bad, RDecodedFrame, pcm, 16);
    offset_of_matches!(bad, RDecodedFrame, channel_labels, 48);
    offset_of_matches!(bad, RDecodedFrame, metadata, 80);
    offset_of_matches!(bad, RDecodedFrame, drc_gain, 112);
    offset_of_matches!(bad, RDecodedFrame, drc_ramp_duration, 116);
    offset_of_matches!(bad, RDecodedFrame, dialogue_level, 120);
    offset_of_matches!(bad, RDecodedFrame, is_new_segment, 122);

    offset_of_matches!(bad, RPushResult, frames, 0);
    offset_of_matches!(bad, RPushResult, error_message, 32);
    offset_of_matches!(bad, RPushResult, did_reset, 64);

    offset_of_matches!(bad, BridgeLib, new_bridge, 0);
    offset_of_matches!(bad, BridgeLib, set_host_log_sink, 8);
    offset_of_matches!(bad, BridgeLib, source_families, 16);
    offset_of_matches!(bad, BridgeLib, probe, 24);
    offset_of_matches!(bad, BridgeLib, input_codecs, 32);

    assert!(
        bad.is_empty(),
        "ABI field-offset drift against bridge_api 0.6.0 baseline:\n{}",
        bad.join("\n")
    );
}

#[test]
fn enum_discriminants_match_the_published_baseline() {
    let labels = [
        (RChannelLabel::L, 0u8),
        (RChannelLabel::R, 1),
        (RChannelLabel::C, 2),
        (RChannelLabel::LFE, 3),
        (RChannelLabel::Ls, 4),
        (RChannelLabel::Rs, 5),
        (RChannelLabel::Tfl, 6),
        (RChannelLabel::Tfr, 7),
        (RChannelLabel::Tsl, 8),
        (RChannelLabel::Tsr, 9),
        (RChannelLabel::Tbl, 10),
        (RChannelLabel::Tbr, 11),
        (RChannelLabel::Lsc, 12),
        (RChannelLabel::Rsc, 13),
        (RChannelLabel::Lb, 14),
        (RChannelLabel::Rb, 15),
        (RChannelLabel::Cb, 16),
        (RChannelLabel::Tc, 17),
        (RChannelLabel::Lsd, 18),
        (RChannelLabel::Rsd, 19),
        (RChannelLabel::Lw, 20),
        (RChannelLabel::Rw, 21),
        (RChannelLabel::Tfc, 22),
        (RChannelLabel::LFE2, 23),
        (RChannelLabel::Object, 24),
        (RChannelLabel::Lh, 25),
        (RChannelLabel::Rh, 26),
        (RChannelLabel::Ch, 27),
        (RChannelLabel::Lhs, 28),
        (RChannelLabel::Rhs, 29),
        (RChannelLabel::Unknown, 255),
    ];
    for (label, baseline) in labels {
        assert_eq!(label as u8, baseline, "RChannelLabel::{label:?}");
    }

    assert_eq!(RInputTransport::Raw as u8, 0);
    assert_eq!(RInputTransport::Iec61937 as u8, 1);

    assert_eq!(RProbeVerdict::Claim as u8, 0);
    assert_eq!(RProbeVerdict::Pending as u8, 1);
    assert_eq!(RProbeVerdict::None as u8, 2);

    assert_eq!(RLogLevel::Error as u8, 1);
    assert_eq!(RLogLevel::Warn as u8, 2);
    assert_eq!(RLogLevel::Info as u8, 3);
    assert_eq!(RLogLevel::Debug as u8, 4);
    assert_eq!(RLogLevel::Trace as u8, 5);

    assert_eq!(RCoordinateFormat::Cartesian as u8, 0);
    assert_eq!(RCoordinateFormat::Polar as u8, 1);

    assert_eq!(RVbapTableMode::Polar as u8, 0);
    assert_eq!(RVbapTableMode::Cartesian as u8, 1);

    // i32 PCM is handed over on the 24-bit signed scale.
    assert_eq!(I32_PCM_FULL_SCALE, 1 << 23);
}

/// The vendored upstream baseline is the ground truth every number above is
/// quoted from. It is a generated description, not source: the header line
/// says so, and the README pins it by SHA-256 and line count. Without a hash
/// dependency this test pins what plain text can: presence, byte length, the
/// 717-line count, and the anchor lines for the root prefix, the vtable and
/// the two composite audio types. The SHA-256 was verified against the README
/// pin when the file was restored.
///
/// Sabotage: `ABRAS_SABOTAGE_BRIDGE_BASELINE=1` perturbs the expected line
/// count, so this test goes red.
#[test]
fn vendored_baseline_matches_the_readme_provenance() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("abi-baseline.txt");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("vendored baseline {} unreadable: {e}", path.display()));
    let lines = text.lines().count() + if baseline_sabotage() { 1 } else { 0 };
    assert_eq!(
        lines, 717,
        "vendored baseline line count (README pin: 717 lines, 21_703 bytes, sha256 c17db6cc…)"
    );
    assert_eq!(text.len(), 21_703, "vendored baseline byte length");
    for anchor in [
        "# bridge_api 0.6 — generated by tests/abi_baseline.rs; do not edit.",
        "type BridgeLib [bridge_api repr=C size=40 align=8]",
        "  prefix, first suffix field 5",
        "type VTable [bridge_api repr=C size=96 align=8]",
        "  prefix, first suffix field 13",
        "type REvent [bridge_api repr=C size=88 align=8]",
        "type RDecodedFrame [bridge_api repr=C size=128 align=8]",
        "type RPushResult [bridge_api repr=C size=72 align=8]",
    ] {
        assert!(
            text.contains(anchor),
            "vendored baseline anchor missing: {anchor:?}"
        );
    }
}

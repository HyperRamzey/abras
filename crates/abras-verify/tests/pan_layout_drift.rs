//! Drift guard for the object panner's copied speaker tables.
//!
//! `abras-pan` copies the WFX `SLOT_AZ_DEG` / `SLOT_EL_DEG` tables from
//! `crates/abras-core/src/plus.rs` (they are private there) and derives its WFX
//! slot sets from `dsp::MASK_7_1_4` / `dsp::MASK_9_1_6`. It also carries the
//! exact BS.2051 9.1.6 table, which has no WFX counterpart in core's global
//! arrays (core carries it in `SlotGeometry::BS2051_916`; the panner cannot
//! import it because the crate is dependency-free).
//!
//! This test reads core's source and the public masks and fails on any
//! difference — including a single perturbed angle — so neither copy can drift
//! while core keeps moving. The exact half pins the panner's array to the yaml
//! constants and the BS.2051 mask.

use std::path::PathBuf;

use abras_core::dsp::{MASK_7_1_4, MASK_9_1_6, MASK_9_1_6_BS2051};
use abras_pan::{LAYOUT_714, LAYOUT_916, LAYOUT_916_WFX, Layout};

fn plus_rs() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../abras-core/src/plus.rs")
}

/// Extract one `const NAME: [f64; SLOTS] = [ ... ];` array from core's source.
/// Comments and whitespace are skipped; every remaining token must parse.
fn parse_f64_array(source: &str, name: &str) -> Vec<f64> {
    let declaration = format!("const {name}:");
    let start = source
        .find(&declaration)
        .unwrap_or_else(|| panic!("{name} not found in plus.rs"));
    let rest = &source[start..];
    let equals = rest
        .find("= [")
        .unwrap_or_else(|| panic!("{name} has no array initializer"));
    let body_start = equals + "= [".len();
    let body = &rest[body_start..];
    let end = body
        .find("];")
        .unwrap_or_else(|| panic!("{name} array is not terminated"));
    body[..end]
        .lines()
        .map(|line| line.split("//").next().unwrap_or("").trim())
        .filter(|line| !line.is_empty())
        .flat_map(|line| line.split(','))
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(|token| {
            // Rust float literals may carry `_` digit separators
            // (`63.434_948_822_922_01`); `f64::from_str` does not accept them.
            token
                .replace('_', "")
                .parse::<f64>()
                .unwrap_or_else(|e| panic!("{name}: {token:?} is not a number: {e}"))
        })
        .collect()
}

fn mask_slots(mask: u32) -> Vec<usize> {
    (0..32).filter(|bit| mask & (1 << bit) != 0).collect()
}

fn layout_slots(layout: &Layout) -> Vec<usize> {
    let mut slots: Vec<usize> = layout.speakers.iter().map(|speaker| speaker.slot).collect();
    slots.sort_unstable();
    slots
}

/// orender's `/usr/share/orender/layouts/9.1.6.yaml`, in yaml order: yaml name,
/// internal azimuth (`+` = left), elevation. `atan2(-x, y)` on the yaml's
/// Cartesian coordinates gives the azimuth; `atan2(z, hypot(x, y))` the
/// elevation. The top corners are `z = 1` at horizontal radius `sqrt(2)`, so
/// their elevation is `35.264389682754654`, not 45.
const YAML_916: [(&str, f64, f64); 16] = [
    ("FL", 45.0, 0.0),
    ("FR", -45.0, 0.0),
    ("FC", 0.0, 0.0),
    ("LFE", 0.0, 0.0),
    ("FWL", 63.434_948_822_922_01, 0.0),
    ("FWR", -63.434_948_822_922_01, 0.0),
    ("SL", 90.0, 0.0),
    ("SR", -90.0, 0.0),
    ("BL", 135.0, 0.0),
    ("BR", -135.0, 0.0),
    ("TFL", 45.0, 35.264_389_682_754_654),
    ("TFR", -45.0, 35.264_389_682_754_654),
    ("TSL", 90.0, 45.0),
    ("TSR", -90.0, 45.0),
    ("TBL", 135.0, 35.264_389_682_754_654),
    ("TBR", -135.0, 35.264_389_682_754_654),
];

/// The WFX half: the panner's 7.1.4 and WFX 9.1.6 arrays must be core's WFX
/// placement table, slot for slot and angle for angle.
#[test]
fn wfx_panner_angles_match_core_plus_tables() {
    let source = std::fs::read_to_string(plus_rs()).expect("read core plus.rs");
    let azimuths = parse_f64_array(&source, "SLOT_AZ_DEG");
    let elevations = parse_f64_array(&source, "SLOT_EL_DEG");
    assert!(
        azimuths.len() >= 18,
        "SLOT_AZ_DEG must cover the 18 WFX slots, has {}",
        azimuths.len()
    );
    assert!(
        elevations.len() >= 18,
        "SLOT_EL_DEG must cover the 18 WFX slots, has {}",
        elevations.len()
    );

    for layout in [&LAYOUT_714, &LAYOUT_916_WFX] {
        for speaker in layout.speakers {
            let slot = speaker.slot;
            assert!(
                slot < 18,
                "{} {} has slot {slot}; the WFX half may not use an extension slot",
                layout.name,
                speaker.name
            );
            assert_eq!(
                speaker.azimuth_deg, azimuths[slot],
                "{} {} azimuth drifted from core SLOT_AZ_DEG[{slot}]",
                layout.name, speaker.name
            );
            assert_eq!(
                speaker.elevation_deg, elevations[slot],
                "{} {} elevation drifted from core SLOT_EL_DEG[{slot}]",
                layout.name, speaker.name
            );
        }
    }
}

/// The exact half: the panner's 9.1.6 array must be the yaml constants in yaml
/// order, and its slot set must be `MASK_9_1_6_BS2051`.
#[test]
fn exact_panner_matches_the_yaml_and_the_bs2051_mask() {
    assert_eq!(
        LAYOUT_916.speakers.len(),
        YAML_916.len(),
        "the exact 9.1.6 array changed length"
    );
    for (speaker, (name, azimuth, elevation)) in LAYOUT_916.speakers.iter().zip(YAML_916) {
        assert_eq!(speaker.name, name, "exact 9.1.6 order drifted");
        assert_eq!(
            speaker.azimuth_deg, azimuth,
            "{name} azimuth drifted from yaml"
        );
        assert_eq!(
            speaker.elevation_deg, elevation,
            "{name} elevation drifted from yaml"
        );
    }
    assert_eq!(
        mask_slots(MASK_9_1_6_BS2051),
        layout_slots(&LAYOUT_916),
        "exact 9.1.6 slot set drifted from MASK_9_1_6_BS2051"
    );
    assert_eq!(MASK_9_1_6_BS2051.count_ones(), 16);
}

/// Both halves: the slot sets are exactly the masks, and neither 9.1.6 array
/// re-introduces BC/TC (whose bits the masks clear).
#[test]
fn panner_slot_sets_match_core_masks() {
    assert_eq!(
        mask_slots(MASK_7_1_4),
        layout_slots(&LAYOUT_714),
        "7.1.4 slot set drifted from MASK_7_1_4"
    );
    assert_eq!(
        mask_slots(MASK_9_1_6),
        layout_slots(&LAYOUT_916_WFX),
        "WFX 9.1.6 slot set drifted from MASK_9_1_6"
    );
    assert_eq!(
        mask_slots(MASK_9_1_6_BS2051),
        layout_slots(&LAYOUT_916),
        "exact 9.1.6 slot set drifted from MASK_9_1_6_BS2051"
    );
    assert_eq!(LAYOUT_714.speakers.len(), 12);
    assert_eq!(LAYOUT_916_WFX.speakers.len(), 16);
    assert_eq!(LAYOUT_916.speakers.len(), 16);
    // The masks clear BC and TC; the arrays must not reintroduce them.
    for mask in [MASK_9_1_6, MASK_9_1_6_BS2051] {
        assert_eq!(
            mask & (abras_core::dsp::CH_BC | abras_core::dsp::CH_TC),
            0,
            "{mask:#x} must clear BC and TC"
        );
    }
    for layout in [&LAYOUT_714, &LAYOUT_916_WFX, &LAYOUT_916] {
        assert!(
            !layout_slots(layout)
                .iter()
                .any(|slot| *slot == 8 || *slot == 11)
        );
    }
}

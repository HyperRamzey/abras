//! Contract: the HUTUBS matcher against the recorded 2026-11-29 capture.
//!
//! Fixture: the official `AntrhopometricMeasures.csv` (96 listeners, 22,936
//! bytes, sha256 `2222b357a8739513bad5b12364b971b34de8efc1869fbcb17dcd3e782d977d2e`)
//! from <https://sofacoustics.org/data/database/hutubs/>, vendored at
//! `tests/fixtures/hutubs_antrhopometric_measures.csv` (CC BY 4.0; see the
//! `.md` provenance note next to it). The default path is that vendored file,
//! resolved from `CARGO_MANIFEST_DIR`; `ABRAS_HUTUBS_CSV` overrides it. A
//! missing fixture panics — this contract must fail, never silently skip.
//!
//! Two facts are pinned with numbers:
//!
//! 1. The recorded distances reproduce: pp61 = 0.762244 (recorded 0.762) and
//!    pp67 = 0.806909 (recorded 0.807), using [`recorded_capture_profile`]
//!    with the all-rows sample standard deviation.
//! 2. The recorded *list order* (pp52, pp61, pp36, pp67, pp59, pp8) is a
//!    curated role list from the capture session, not the distance ranking.
//!    The ranking is pp61, pp67, pp66, pp59, pp52, pp36, pp32, pp8; the
//!    roadmap's "pp52 dist 0.76" is pp61's distance rounded (pp52 is 0.920216),
//!    and pp66 (0.888939) ranks third but is not in the curated six.
//!
//! Sabotage: `ABRAS_SABOTAGE_ANTHRO=weights` flattens every weight to 1.0,
//! `=raw` replaces the calibrated targets with the raw tape/3-D readings, and
//! `=columns` swaps the left/right `d1` targets. Each makes the recorded
//! distances below fail. `0`, `false`, and empty mean unset (a gate matrix
//! exporting every sabotage switch as `0` must not perturb the green run).

use std::path::{Path, PathBuf};

use abras_core::anthropometry::{
    AnthropometryTable, HUTUBS_DUMMY_IDS, MatchHit, MatchProfile, MatchTerm,
    recorded_capture_profile,
};

const HUTUBS_CSV: &str = "tests/fixtures/hutubs_antrhopometric_measures.csv";
const RECORDED_PP61: f64 = 0.762;
const RECORDED_PP67: f64 = 0.807;
const TOLERANCE: f64 = 5e-4;

fn fixture_path() -> PathBuf {
    std::env::var_os("ABRAS_HUTUBS_CSV").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join(HUTUBS_CSV),
        PathBuf::from,
    )
}

fn table() -> AnthropometryTable {
    let path = fixture_path();
    AnthropometryTable::from_path(&path).unwrap_or_else(|error| {
        panic!(
            "HUTUBS fixture missing or unreadable at {}: {error}. This contract must fail \
             rather than skip. Restore \
             crates/abras-core/tests/fixtures/hutubs_antrhopometric_measures.csv \
             (sha256 2222b357a8739513bad5b12364b971b34de8efc1869fbcb17dcd3e782d977d2e, \
             from https://sofacoustics.org/data/database/hutubs/ or \
             https://doi.org/10.14279/depositonce-8487) or point ABRAS_HUTUBS_CSV at it.",
            path.display()
        )
    })
}

/// The recorded profile, optionally perturbed by the sabotage switch.
fn profile() -> MatchProfile {
    let mut terms = recorded_capture_profile().terms().to_vec();
    match std::env::var("ABRAS_SABOTAGE_ANTHRO").ok().as_deref() {
        Some("weights") => {
            for term in &mut terms {
                term.weight = 1.0;
            }
        }
        Some("raw") => {
            for term in &mut terms {
                term.target = match term.column {
                    "x16" => 60.0,
                    "x1" => 16.8,
                    "L_d3" => 1.75,
                    "R_d3" => 1.75,
                    _ => term.target,
                };
            }
        }
        Some("columns") => {
            for term in &mut terms {
                term.target = match term.column {
                    "L_d1" => 2.11,
                    "R_d1" => 2.09,
                    _ => term.target,
                };
            }
        }
        // Disabled spellings a gate or profiling matrix uses must be inert, not
        // a panic: only a non-empty, non-falsy value selects a sabotage leg.
        Some("") | Some("0") | Some("false") | None => {}
        Some(other) => panic!("unknown ABRAS_SABOTAGE_ANTHRO={other}"),
    }
    MatchProfile::new(terms).expect("recorded profile terms stay valid")
}

fn ranked(table: &AnthropometryTable) -> Vec<MatchHit> {
    table
        .rank(&profile(), &HUTUBS_DUMMY_IDS, 96)
        .expect("HUTUBS table ranks")
}

fn distance(hits: &[MatchHit], subject_id: u32) -> f64 {
    hits.iter()
        .find(|hit| hit.subject_id == subject_id)
        .unwrap_or_else(|| panic!("pp{subject_id} is not in the ranking"))
        .distance
}

#[test]
fn recorded_distances_reproduce_under_the_recorded_profile() {
    let table = table();
    assert_eq!(table.len(), 96, "HUTUBS has 96 listener rows");
    let hits = ranked(&table);
    let pp61 = distance(&hits, 61);
    let pp67 = distance(&hits, 67);
    assert!(
        (pp61 - RECORDED_PP61).abs() < TOLERANCE,
        "pp61 {pp61:.6} vs recorded {RECORDED_PP61}"
    );
    assert!(
        (pp67 - RECORDED_PP67).abs() < TOLERANCE,
        "pp67 {pp67:.6} vs recorded {RECORDED_PP67}"
    );
    assert_eq!(
        hits[0].subject_id, 61,
        "pp61 is the distance leader, as the capture session recorded \
         ('лидер общего рейтинга (dist = 0.762)')"
    );
}

#[test]
fn recorded_list_order_is_curated_not_the_distance_ranking() {
    let hits = ranked(&table());
    let top: Vec<u32> = hits.iter().take(8).map(|hit| hit.subject_id).collect();
    assert_eq!(
        top,
        vec![61, 67, 66, 59, 52, 36, 32, 8],
        "distance ranking (pp66 third, pp8 eighth)"
    );
    let pp52 = distance(&hits, 52);
    assert!(
        (pp52 - 0.920216).abs() < TOLERANCE,
        "pp52 {pp52:.6}; the roadmap's 'pp52 dist 0.76' is pp61's rounded distance"
    );
    assert!(
        (pp52 - 0.76).abs() > 0.15,
        "pp52 must not be at the recorded 0.76 — that value belongs to pp61"
    );
    // The curated Golden Six are all in the top eight, but pp66 third and
    // pp8 eighth show the order was chosen by acoustic role, not by distance.
    for subject_id in [52, 61, 36, 67, 59, 8] {
        assert!(
            top.contains(&subject_id),
            "curated pp{subject_id} should still appear in the top eight"
        );
    }
    assert!(
        (distance(&hits, 66) - 0.888939).abs() < TOLERANCE,
        "pp66 ranks above pp52 and pp36 but is not in the curated six"
    );
    assert!(
        (distance(&hits, 8) - 1.038780).abs() < TOLERANCE,
        "pp8 is eighth by distance, not sixth"
    );
}

#[test]
fn raw_capture_vector_does_not_reproduce_the_recorded_distances() {
    // The roadmap's raw vector: x16 60.0, x1 16.8, 3-D d3 1.7-1.8. With the
    // same metric set and weights, the calibrated targets are what turn this
    // into the recorded 0.762/0.807; the raw values do not.
    let terms: Vec<MatchTerm> = recorded_capture_profile()
        .terms()
        .iter()
        .map(|term| MatchTerm {
            target: match term.column {
                "x16" => 60.0,
                "x1" => 16.8,
                "L_d3" => 1.75,
                "R_d3" => 1.75,
                _ => term.target,
            },
            ..*term
        })
        .collect();
    let raw = MatchProfile::new(terms).expect("raw profile is valid");
    let hits = table()
        .rank(&raw, &HUTUBS_DUMMY_IDS, 6)
        .expect("raw ranking");
    let pp61 = distance(&hits, 61);
    assert!(
        (pp61 - 0.619426).abs() < TOLERANCE,
        "raw-vector pp61 {pp61:.6}, expected 0.619426"
    );
    assert!(
        (pp61 - RECORDED_PP61).abs() > 0.1,
        "the raw vector cannot reproduce the recorded 0.762"
    );
    assert_eq!(
        hits.iter()
            .take(3)
            .map(|hit| hit.subject_id)
            .collect::<Vec<_>>(),
        vec![61, 36, 67],
        "raw-vector ranking differs from the calibrated one"
    );
}

#[test]
fn csv_rows_match_the_recorded_golden_values() {
    let table = table();
    // (subject, column, value recorded in the roadmap). The roadmap rounds to
    // two decimals, hence the 0.006 window.
    let golden: &[(u32, &str, f64)] = &[
        (52, "x16", 59.1),
        (52, "x1", 15.52),
        (52, "x3", 21.39),
        (52, "L_d1", 2.09),
        (52, "R_d1", 1.99),
        (52, "L_d5", 6.15),
        (52, "R_d5", 5.93),
        (52, "L_d8", 1.02),
        (52, "R_d8", 1.04),
        (61, "x16", 60.0),
        (61, "x1", 16.34),
        (61, "x3", 20.78),
        (61, "L_d1", 2.00),
        (61, "R_d1", 2.00),
        (61, "L_d5", 6.47),
        (61, "R_d5", 6.39),
        (61, "L_d8", 1.05),
        (61, "R_d8", 1.10),
        (36, "x16", 60.9),
        (36, "x1", 16.54),
        (36, "x3", 22.08),
        (36, "L_d1", 2.06),
        (36, "R_d1", 2.12),
        (36, "L_d5", 6.61),
        (36, "R_d5", 6.63),
        (36, "L_d8", 1.09),
        (36, "R_d8", 0.99),
        (67, "x16", 61.4),
        (67, "x1", 15.26),
        (67, "x3", 21.97),
        (67, "L_d1", 2.08),
        (67, "R_d1", 1.97),
        (67, "L_d5", 6.20),
        (67, "R_d5", 6.24),
        (67, "L_d8", 1.13),
        (67, "R_d8", 1.13),
        (59, "x16", 57.5),
        (59, "x1", 15.38),
        (59, "x3", 20.62),
        (59, "L_d1", 1.95),
        (59, "R_d1", 2.02),
        (59, "L_d5", 6.15),
        (59, "R_d5", 5.99),
        (59, "L_d8", 1.13),
        (59, "R_d8", 1.15),
        (8, "x16", 57.9),
        (8, "x1", 15.64),
        (8, "x3", 21.19),
        (8, "L_d1", 1.94),
        (8, "R_d1", 1.87),
        (8, "L_d5", 6.46),
        (8, "R_d5", 6.38),
        (8, "L_d8", 1.27),
        (8, "R_d8", 1.30),
    ];
    for &(subject_id, column, recorded) in golden {
        let row = table
            .subject(subject_id)
            .unwrap_or_else(|| panic!("pp{subject_id} is missing from the CSV"));
        let value = row.value(column).expect("golden column exists");
        assert!(
            (value - recorded).abs() < 0.006,
            "pp{subject_id} {column} is {value}, roadmap records {recorded}"
        );
    }
}

#[test]
fn dummies_and_blank_subjects_never_rank() {
    let table = table();
    // The dummy heads exist in the CSV and are excluded from candidates.
    for dummy in HUTUBS_DUMMY_IDS {
        assert!(table.subject(dummy).is_some(), "pp{dummy} is a CSV row");
    }
    // pp18/pp79/pp92 are all-NaN and have no usable term.
    let hits = ranked(&table);
    for absent in [1, 96, 18, 79, 92] {
        assert!(
            hits.iter().all(|hit| hit.subject_id != absent),
            "pp{absent} must not be ranked"
        );
    }
    assert_eq!(hits.len(), 96 - 2 - 3, "91 rankable listeners");
}

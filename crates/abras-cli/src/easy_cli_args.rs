//! The Easy Mode plan's `EasySettings::cli_args` projection against the real
//! `abras` clap parser.
//!
//! The projection can only claim to "reproduce this profile bundle on the CLI
//! surface" if this binary accepts every flag it emits with the value the plan
//! chose. These tests invoke the parser directly (`Cli::try_parse_from`, the
//! same entry point `main` uses) rather than shelling out, so a renamed flag,
//! a value the validator refuses, or a field the plan never projects is a
//! compile-and-parse failure here instead of a broken command line in a
//! handoff document.
//!
//! Coverage is the render surface the bundle plans: Plus profile, SOFA head,
//! room preset, room-quality tier, the upmix triple, and the transaural
//! canceller. The bake-only flags (`--fec-prior`, `--df-target`,
//! `--target-preset`, `--hptf-bake`/`--headphone`) belong to the plan's
//! HrtfBake step, not to a render, and the CLI itself refuses them outside a
//! bake; one test pins that boundary from both sides. Mastering, the renderer
//! chain, scan capture, live playback and HUTUBS resolution have no `abras`
//! render flag (they are other binaries or plan steps), so they are not
//! projected and are out of scope here.
//!
//! SABOTAGE `ABRAS_SABOTAGE_EASY_CLI_ARGS=1` renames `--room` to an
//! unregistered spelling in the projected argv — a plausible wrong-flag-name
//! defect, the exact class this module exists to catch — so every parser
//! assertion here goes red. `ABRAS_SABOTAGE_EASY_CLI_ARGS_ROOM_UPMIX=1`
//! replays the pre-fix plan state (a planned room with the bed upmix off), so
//! the room, matrix and vocabulary tests go red. The core's own
//! `ABRAS_SABOTAGE_EASY_MODE_ROOM_UPMIX` is `#[cfg(test)]` inside abras-core
//! and therefore inert in this crate's test build; the consumer-side switch
//! exercises the same invariant from the projection end.

use std::path::{Path, PathBuf};

use abras_core::easy_mode::{Content, EasySettings, ListeningSetup, Questionnaire, RoomClass};
use abras_core::room::RoomPreset;
use abras_core::upmix::{UpmixLayout, UpmixMode};
use clap::Parser;

use crate::cli_def::Cli;

/// The baked SOFA an Easy Mode build writes and the bundle installs. Only the
/// path travels through the projection; no test reads the file.
const BAKED_SOFA: &str = "/w/hrtf/baked.sofa";

/// The input positional every render needs. The projection emits flags only;
/// the caller names the source.
const INPUT: &str = "input.wav";

/// A plan for one answered cell. [`Questionnaire`] is `#[non_exhaustive]`, so
/// external crates start from the default and assign the answers they mean.
fn plan_for(content: Content, room: RoomClass, listening: ListeningSetup) -> EasySettings {
    let mut answers = Questionnaire::default();
    answers.content = content;
    answers.room = room;
    answers.listening = listening;
    answers
        .plan()
        .expect("the default questionnaire is a valid plan")
}

/// The affirmative-only predicate the rest of the tree uses.
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// See the module doc: rename `--room`, a flag every planned bundle emits.
fn projection_sabotage() -> bool {
    sabotage_flag_value(
        std::env::var("ABRAS_SABOTAGE_EASY_CLI_ARGS")
            .ok()
            .as_deref(),
    )
}

/// See the module doc: clear the planned upmix choice, the pre-fix bundle in
/// which a room was projected on a 2.0 source with no bed to render it.
fn room_upmix_sabotage() -> bool {
    sabotage_flag_value(
        std::env::var("ABRAS_SABOTAGE_EASY_CLI_ARGS_ROOM_UPMIX")
            .ok()
            .as_deref(),
    )
}

/// The argv the plan projects, with the test-only perturbations applied.
fn emitted(plan: &EasySettings) -> Vec<String> {
    let plan = if room_upmix_sabotage() {
        plan.with_upmix_enable(false, "sabotage: pre-fix room projected without the bed")
    } else {
        plan.clone()
    };
    let mut argv = plan.cli_args(Path::new(BAKED_SOFA));
    if projection_sabotage() {
        for token in &mut argv {
            if token == "--room" {
                *token = "--room-preset".to_string();
            }
        }
    }
    argv
}

/// Parse the projected flags the way `main` does, with the required input
/// positional appended.
fn parse(plan: &EasySettings) -> Cli {
    let mut argv = vec!["abras".to_string()];
    argv.extend(emitted(plan));
    argv.push(INPUT.to_string());
    Cli::try_parse_from(&argv).unwrap_or_else(|err| {
        panic!(
            "the Easy Mode projection is not accepted by the abras parser: {err}\nargv: {argv:?}"
        )
    })
}

/// Every documented answer cell (content x room size x listening setup) must
/// parse, and every render field the plan chooses must survive the round trip
/// with the same value.
#[test]
fn every_planned_cell_round_trips_through_the_abras_parser() {
    for content in [Content::Games, Content::Music, Content::Movies] {
        for room in [RoomClass::Small, RoomClass::Medium, RoomClass::Large] {
            for listening in ListeningSetup::ALL {
                let plan = plan_for(content, room, listening);
                let cli = parse(&plan);
                let cell = format!("{content:?}/{room:?}/{listening:?}");

                assert_eq!(
                    cli.plus_profile, plan.plus_profile.value,
                    "{cell}: --plus-profile"
                );
                assert_eq!(cli.sofa, Some(PathBuf::from(BAKED_SOFA)), "{cell}: --sofa");
                assert_eq!(
                    cli.room.legacy_preset(),
                    plan.room_preset.value,
                    "{cell}: --room"
                );
                assert_eq!(
                    cli.room_quality, plan.room_quality.value,
                    "{cell}: --room-quality"
                );
                assert_eq!(cli.upmix, plan.upmix_enable.value, "{cell}: --upmix");
                assert_eq!(
                    cli.upmix_mode, plan.upmix_mode.value,
                    "{cell}: --upmix-mode"
                );
                assert_eq!(
                    cli.upmix_layout, plan.upmix_layout.value,
                    "{cell}: --upmix-layout"
                );
                assert_eq!(cli.xtc, plan.xtc.value.enabled, "{cell}: --xtc");
                if plan.xtc.value.enabled {
                    assert_eq!(
                        cli.xtc_span_deg,
                        Some(plan.xtc.value.span_deg),
                        "{cell}: --xtc-span-deg"
                    );
                    assert_eq!(
                        cli.xtc_dist_m,
                        Some(plan.xtc.value.dist_m),
                        "{cell}: --xtc-dist-m"
                    );
                    assert_eq!(
                        cli.xtc_reg_beta,
                        Some(plan.xtc.value.reg_beta),
                        "{cell}: --xtc-reg-beta"
                    );
                    assert_eq!(
                        cli.xtc_bass_hz,
                        Some(plan.xtc.value.bass_hz),
                        "{cell}: --xtc-bass-hz"
                    );
                } else {
                    assert_eq!(
                        cli.xtc_span_deg, None,
                        "{cell}: the canceller knobs must not be emitted without --xtc"
                    );
                }
            }
        }
    }
}

/// The exact vocabulary for one planned bundle: the flags and the tokens the
/// parser's validators accept. This pins names, not only parsed values.
#[test]
fn the_projection_speaks_the_cli_vocabulary() {
    let plan = plan_for(Content::Music, RoomClass::Small, ListeningSetup::Headphones);
    let argv = emitted(&plan);
    assert_eq!(argv.first().map(String::as_str), Some("--mode"));
    assert_eq!(argv.get(1).map(String::as_str), Some("plus"));

    let value_of = |flag: &str| {
        argv.iter()
            .position(|token| token == flag)
            .map(|at| argv[at + 1].as_str())
    };
    assert_eq!(value_of("--plus-profile"), Some("studio"));
    assert_eq!(value_of("--sofa"), Some(BAKED_SOFA));
    assert_eq!(value_of("--room"), Some(plan.room_preset.value.as_str()));
    assert_eq!(
        value_of("--room-quality"),
        Some(plan.room_quality.value.as_str())
    );
    assert_eq!(value_of("--upmix-mode"), Some("immersive-3d"));
    assert_eq!(value_of("--upmix-layout"), Some("7.1.4"));
    assert!(
        argv.iter().any(|token| token == "--upmix"),
        "a planned room must project the bed upmix: {argv:?}"
    );
}

/// The CLI refuses `--room-quality` without a room, so the projection omits
/// the tier for an Anechoic override instead of emitting a command line the
/// parser rejects. The non-anechoic plan still carries and round-trips it.
#[test]
fn the_room_quality_tier_is_omitted_for_an_anechoic_plan() {
    let base = plan_for(
        Content::Music,
        RoomClass::Medium,
        ListeningSetup::Headphones,
    );
    assert_ne!(base.room_preset.value, RoomPreset::Anechoic);
    let argv = emitted(&base);
    assert!(
        argv.iter().any(|token| token == "--room-quality"),
        "a planned room carries its tier: {argv:?}"
    );
    assert_eq!(parse(&base).room_quality, base.room_quality.value);

    let anechoic = base.with_room_preset(RoomPreset::Anechoic, "dry override");
    let argv = emitted(&anechoic);
    assert!(
        !argv.iter().any(|token| token == "--room-quality"),
        "an anechoic bundle must not emit a tier the CLI refuses: {argv:?}"
    );
    assert_eq!(
        argv.iter()
            .position(|token| token == "--room")
            .map(|at| argv[at + 1].as_str()),
        Some("anechoic")
    );
    let cli = parse(&anechoic);
    assert_eq!(cli.room.legacy_preset(), RoomPreset::Anechoic);
}

/// The room defect: Plus passes a 2.0 input through untouched, so a projected
/// `--room` is audible only when `--upmix` runs first. Every documented cell
/// plans a room, so every projected argv must parse with the bed on, in the
/// 3D mode on the 7.1.4 bed.
///
/// SABOTAGE `ABRAS_SABOTAGE_EASY_MODE_ROOM_UPMIX=1` (abras-core) restores the
/// pre-fix inert pair; this test goes red. `ABRAS_SABOTAGE_EASY_CLI_ARGS=1`
/// reds it at the parse.
#[test]
fn a_planned_room_projects_the_bed_upmix_the_parser_accepts() {
    for content in [Content::Games, Content::Music, Content::Movies] {
        for room in [RoomClass::Small, RoomClass::Medium, RoomClass::Large] {
            let plan = plan_for(content, room, ListeningSetup::Headphones);
            assert_ne!(
                plan.room_preset.value,
                RoomPreset::Anechoic,
                "{content:?}/{room:?}: the documented matrix plans a room"
            );
            let cli = parse(&plan);
            assert!(
                cli.upmix,
                "{content:?}/{room:?}: a planned room renders nothing on a 2.0 input \
                 without --upmix"
            );
            assert_eq!(
                cli.upmix_mode,
                UpmixMode::Immersive3d,
                "{content:?}/{room:?}"
            );
            assert_eq!(
                cli.upmix_layout,
                UpmixLayout::Surround714,
                "{content:?}/{room:?}"
            );
        }
    }
}

/// The canceller is a mode: `--xtc` plus four knobs when the plan enables it,
/// and none of the five when it does not (the knobs parse, but a bundle that
/// emits them without the mode would be a command line whose canceller never
/// runs).
#[test]
fn the_canceller_is_projected_only_when_the_plan_enables_it() {
    const KNOBS: [&str; 5] = [
        "--xtc",
        "--xtc-span-deg",
        "--xtc-dist-m",
        "--xtc-reg-beta",
        "--xtc-bass-hz",
    ];

    let headphones = plan_for(
        Content::Music,
        RoomClass::Medium,
        ListeningSetup::Headphones,
    );
    assert!(!headphones.xtc.value.enabled);
    let argv = emitted(&headphones);
    for knob in KNOBS {
        assert!(
            !argv.iter().any(|token| token == knob),
            "headphones plan must not emit {knob}: {argv:?}"
        );
    }
    let cli = parse(&headphones);
    assert!(!cli.xtc);
    assert_eq!(cli.xtc_span_deg, None);

    let desk = plan_for(
        Content::Music,
        RoomClass::Medium,
        ListeningSetup::DeskSpeakers,
    );
    assert!(desk.xtc.value.enabled);
    let argv = emitted(&desk);
    for knob in KNOBS {
        assert!(
            argv.iter().any(|token| token == knob),
            "desk-speakers plan must emit {knob}: {argv:?}"
        );
    }
    let cli = parse(&desk);
    assert!(cli.xtc);
    assert_eq!(cli.xtc_span_deg, Some(desk.xtc.value.span_deg));
    assert_eq!(cli.xtc_dist_m, Some(desk.xtc.value.dist_m));
    assert_eq!(cli.xtc_reg_beta, Some(desk.xtc.value.reg_beta));
    assert_eq!(cli.xtc_bass_hz, Some(desk.xtc.value.bass_hz));
}

/// Bake-only flags stay in the plan's HrtfBake step: the CLI itself refuses
/// them outside `--hptf-bake`/`--headphone`, and the render projection never
/// emits them.
#[test]
fn bake_only_flags_are_outside_the_projection_and_the_parser() {
    let bare_bake_flags: [&[&str]; 2] = [&["--fec-prior", "open"], &["--df-target", "target.txt"]];
    for extra in bare_bake_flags {
        let mut argv = vec!["abras"];
        argv.extend(extra.iter().copied());
        argv.push(INPUT);
        assert!(
            Cli::try_parse_from(&argv).is_err(),
            "a bake flag outside a bake must be refused: {argv:?}"
        );
    }

    let plan = plan_for(
        Content::Movies,
        RoomClass::Large,
        ListeningSetup::DeskSpeakers,
    );
    let argv = emitted(&plan);
    for bake_only in [
        "--fec-prior",
        "--fec-uncertainty",
        "--df-target",
        "--target-preset",
        "--hptf-bake",
        "--headphone",
    ] {
        assert!(
            !argv.iter().any(|token| token == bake_only),
            "{bake_only} is a bake input, not render state: {argv:?}"
        );
    }
}

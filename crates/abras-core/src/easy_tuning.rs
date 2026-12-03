//! Easy Mode tuning: the best-sounding Plus profile, room quality tier and
//! upmix choice for each wizard answer, each with one-line provenance.
//!
//! The existing [`crate::easy_mode`] mapper chooses the *architecture*
//! (headphone coupling, renderer chain, room preset, HRTF source). This module
//! fills the three sound-quality choices the architecture leaves open, so an
//! Easy Mode profile is a complete bundle rather than a set of values that
//! silently fall back to `PlusCfg::default()`:
//!
//! | answer | Plus profile | room quality | upmix |
//! |---|---|---|---|
//! | games, any room | `Studio` | `Preview` (GFDN, no wave solve) | on when a room is planned: `Immersive3d` / 7.1.4 |
//! | music, small/medium | `Studio` | `Production` (FDTD) | on when a room is planned: `Immersive3d` / 7.1.4 |
//! | music, large | `Studio` | `Production` (hybrid) | on when a room is planned: `Immersive3d` / 7.1.4 |
//! | movies, any room | `Cinema` | `Production` (hybrid) | on: `Immersive3d` / 7.1.4 |
//!
//! Grounding:
//! - `PlusProfile::Studio` is the ITU-R BS.1116 control-room lateral-cue
//!   reference (DRR ~+9 dB) the `RoomPreset::ControlRoom` preset is built for;
//!   `PlusProfile::Cinema` widens the frontal stage and deepens the surrounds
//!   for film. The profile values are `plus::PlusCfg::from_profile`.
//! - `RoomQuality::Production` is the only tier that raises the 6-PPW FDTD band
//!   (500 -> 670 Hz in the 6x5x3 m control room, 275 -> 437 Hz in the
//!   12x9.5x5.2 m theater) and the ray budget (2,048 -> 50,000); it is chosen
//!   exactly where a wave solver runs. The Easy Mode build is an offline bake,
//!   so the extra cost is paid once, not per playback block. `GFDN` runs no
//!   wave solve, so `Preview` is the truthful tier there.
//! - Film 2.0 stems benefit from the Kraft-Zolzer decorrelated immersive bed.
//!   Music and games keep the mix's own channels by content rule
//!   ([`upmix_enable_for`]), but a **planned non-anechoic room** forces the
//!   bed on ([`room_bed_upgrade_for`]): Plus passes a 2.0 input through
//!   `MASK_STEREO` untouched, so without the upmixer the room convolution
//!   never runs on the most common source and the promised room is inert.
//!   The upmixer activates only on 2.0, so a multi-channel source keeps its
//!   own channels either way.
//!
//! Every function is pure, so every branch is pinned by a unit test.
//! `ABRAS_SABOTAGE_EASY_MODE` (test builds only) flips each pick to a wrong
//! value so those tests can be shown red; the per-rule switches below enable
//! one rule at a time.

use crate::easy_mode::{Content, RendererChain};
use crate::plus::PlusProfile;
use crate::room::{RoomPreset, RoomQuality};
use crate::upmix::{UpmixLayout, UpmixMode};

/// Umbrella sabotage switch for this module: enables every rule below.
pub const SABOTAGE_UMBRELLA: &str = "ABRAS_SABOTAGE_EASY_MODE";

/// Sabotage predicate: only an explicit `1`/`true` enables a leg. `0`,
/// `false`, empty and any other value stay inert, so a gate or profiling
/// matrix that exports every flag as `0` cannot perturb a green run.
#[cfg(test)]
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// One test-only rule switch; the umbrella enables all of them.
fn sabotage(rule: &str) -> bool {
    #[cfg(test)]
    if sabotage_flag_value(std::env::var(SABOTAGE_UMBRELLA).ok().as_deref())
        || sabotage_flag_value(std::env::var(rule).ok().as_deref())
    {
        return true;
    }
    let _ = rule;
    false
}

/// The Plus acoustic profile for the answered content.
///
/// Games and music use the studio reference: tight center focus and dry
/// BS.1116 lateral cues, which is what positional and critical listening both
/// need. Film content uses the wider cinema stage and deeper surrounds.
#[must_use]
pub fn plus_profile_for(content: Content) -> PlusProfile {
    if sabotage("ABRAS_SABOTAGE_EASY_MODE_PROFILE") {
        // Wrong pick: a free-field profile with no externalization for every
        // content, so both the studio and cinema assertions go red.
        return PlusProfile::Pure;
    }
    match content {
        Content::Games | Content::Music => PlusProfile::Studio,
        Content::Movies => PlusProfile::Cinema,
    }
}

/// One-line reason for [`plus_profile_for`].
#[must_use]
pub fn plus_profile_reason(content: Content, profile: PlusProfile) -> String {
    let rationale = match profile {
        PlusProfile::Studio => {
            "dry ITU-R BS.1116 control-room lateral cues (DRR ~+9 dB) and a tight center \
             focus, the reference the Control Room preset is built for"
        }
        PlusProfile::Cinema => {
            "wider frontal stage, deeper surrounds and richer lateral externalization for film"
        }
        PlusProfile::Pure => "free field with no room externalization",
        PlusProfile::Custom => "custom values",
    };
    format!(
        "content={} -> {}: {rationale}",
        content.label(),
        profile.display_name()
    )
}

/// The room-quality tier for the selected renderer chain.
///
/// `Production` runs the 260k-voxel FDTD and 50k deterministic rays; it is
/// selected exactly where the chain executes the wave solver (FDTD early
/// and/or the hybrid bank). `GFDN` has no wave solve, so `Preview` is both the
/// cheaper and the truthful tier.
#[must_use]
pub fn room_quality_for(chain: RendererChain) -> RoomQuality {
    if sabotage("ABRAS_SABOTAGE_EASY_MODE_QUALITY") {
        // Wrong pick: never pay for the production wave band, so the FDTD and
        // hybrid quality assertions go red.
        return RoomQuality::Preview;
    }
    match chain {
        RendererChain::Gfdn => RoomQuality::Preview,
        RendererChain::Fdtd | RendererChain::Hybrid => RoomQuality::Production,
    }
}

/// One-line reason for [`room_quality_for`].
#[must_use]
pub fn room_quality_reason(chain: RendererChain, quality: RoomQuality) -> String {
    let rationale = match quality {
        RoomQuality::Production => {
            "the chain runs the wave solver: Production raises the 6-PPW FDTD band from 500 \
             to 670 Hz in the control room and 275 to 437 Hz in the theater, and 50,000 rays \
             replace 2,048; the Easy Mode build is offline, so this is paid once"
        }
        RoomQuality::Preview => {
            "the GFDN chain runs no wave solve and reads no ray budget, so Preview is the \
             truthful tier; Production would raise an FDTD band this chain never uses"
        }
    };
    format!(
        "chain={} -> {}: {rationale}",
        chain.label(),
        quality.label()
    )
}

/// Whether the 2.0 -> surround upmixer is enabled for the answered content.
///
/// Film 2.0 stems benefit; music and games stay untouched. The upmixer only
/// activates on a 2.0 source, so disabling it is never a channel-layout
/// restriction.
#[must_use]
pub fn upmix_enable_for(content: Content) -> bool {
    if sabotage("ABRAS_SABOTAGE_EASY_MODE_UPMIX") {
        // Wrong pick: leave film stereo un-upmixed, so the film assertion goes
        // red while the music/games off assertions stay correct.
        return false;
    }
    matches!(content, Content::Movies)
}

/// The upmix engine mode. `Legacy` is recorded (and inert) when the upmixer is
/// off, so no field is left to a silent default.
#[must_use]
pub fn upmix_mode_for(content: Content) -> UpmixMode {
    if sabotage("ABRAS_SABOTAGE_EASY_MODE_UPMIX_MODE") {
        return UpmixMode::Legacy;
    }
    match content {
        Content::Movies => UpmixMode::Immersive3d,
        Content::Games | Content::Music => UpmixMode::Legacy,
    }
}

/// The upmix speaker bed. 7.1.4 is the documented default bed (the README's
/// bridge default, 12 speakers with heights). The Plus measured-head decoder
/// renders both it and the 22-position 9.1.6 table, so this is the default
/// choice, not a decoder limit: `--upmix-layout 9.1.6` adds only the
/// front-wide and top-centre extension channels (`FLC/FRC/TFC/TBC`), and no
/// measurement in this tree ranks one bed above the other. Recorded even when
/// the upmixer is off, so the choice is explicit.
#[must_use]
pub fn upmix_layout_for(_content: Content) -> UpmixLayout {
    if sabotage("ABRAS_SABOTAGE_EASY_MODE_UPMIX_LAYOUT") {
        // Wrong pick: the larger bed, so the 7.1.4 layout assertion goes red.
        return UpmixLayout::Surround916;
    }
    UpmixLayout::Surround714
}

/// One-line reason for the upmix triple.
#[must_use]
pub fn upmix_reason(
    content: Content,
    enable: bool,
    mode: UpmixMode,
    layout: UpmixLayout,
) -> String {
    if enable {
        format!(
            "content={} -> upmix on, {} on the {} bed: film 2.0 stems get the Kraft-Zolzer \
             decorrelated immersive bed before the Plus binaural render",
            content.label(),
            upmix_mode_flag(mode),
            upmix_layout_flag(layout)
        )
    } else {
        format!(
            "content={} -> upmix off ({} / {} recorded as inert): music and games must reach \
             the renderer with the mix's own channels and positional cues intact; the upmix \
             suite is opt-in and default off",
            content.label(),
            upmix_mode_flag(mode),
            upmix_layout_flag(layout)
        )
    }
}

/// The bed upmix a planned room requires on a 2.0 source, and with which mode.
///
/// Plus passes a 2.0 input through `MASK_STEREO` untouched (`plus.rs`
/// `Renderer::process`), and the render pipeline builds the bed upmixer only
/// for a stereo mask (`pipeline.rs`: `upmix_enable && mask == MASK_STEREO`).
/// A planned non-anechoic room is therefore inert on a 2.0 source unless the
/// 2.0 -> bed upmixer runs first. Film's content rule already enables it; for
/// games and music the room is the reason. `None` when the content rule
/// already enables the upmixer or the room is anechoic — the upmixer runs
/// only on 2.0, so a multi-channel source keeps its own channels either way.
#[must_use]
pub fn room_bed_upgrade_for(content: Content, room_preset: RoomPreset) -> Option<UpmixMode> {
    if sabotage("ABRAS_SABOTAGE_EASY_MODE_ROOM_UPMIX") {
        // Wrong pick: leave the room inert on 2.0, the pre-fix bundle.
        return None;
    }
    if room_preset == RoomPreset::Anechoic || upmix_enable_for(content) {
        return None;
    }
    Some(UpmixMode::Immersive3d)
}

/// One-line reason for [`room_bed_upgrade_for`].
#[must_use]
pub fn room_bed_upgrade_reason(
    content: Content,
    room_preset: RoomPreset,
    mode: UpmixMode,
    layout: UpmixLayout,
) -> String {
    format!(
        "content={} room={} -> upmix on ({} / {}): Plus passes a 2.0 input through \
         MASK_STEREO untouched, so the planned {} room would render nothing without the \
         bed; the upmixer runs only on 2.0, so a multi-channel source keeps its own channels",
        content.label(),
        room_preset.label(),
        upmix_mode_flag(mode),
        upmix_layout_flag(layout),
        room_preset.label()
    )
}

/// The `--plus-profile` token for a profile, matching the CLI parser's
/// vocabulary (`pure`, `studio`, `cinema`).
#[must_use]
pub fn plus_profile_flag(profile: PlusProfile) -> &'static str {
    profile.label()
}

/// The `--upmix-mode` token, matching the CLI parser's vocabulary.
#[must_use]
pub fn upmix_mode_flag(mode: UpmixMode) -> &'static str {
    match mode {
        UpmixMode::Legacy => "legacy",
        UpmixMode::ExactItu => "exact-itu",
        UpmixMode::Immersive3d => "immersive-3d",
    }
}

/// The `--upmix-layout` token, matching the CLI parser's vocabulary.
#[must_use]
pub fn upmix_layout_flag(layout: UpmixLayout) -> &'static str {
    match layout {
        UpmixLayout::Surround714 => "7.1.4",
        UpmixLayout::Surround916 => "9.1.6",
        UpmixLayout::Hoa7 => "hoa7",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::easy_mode::Content;
    use crate::plus::PlusCfg;

    #[test]
    fn sabotage_requires_an_explicit_affirmative() {
        assert!(!sabotage_flag_value(None));
        assert!(!sabotage_flag_value(Some("0")));
        assert!(!sabotage_flag_value(Some("false")));
        assert!(!sabotage_flag_value(Some("")));
        assert!(sabotage_flag_value(Some("1")));
        assert!(sabotage_flag_value(Some("true")));
    }

    #[test]
    fn plus_profile_matrix_is_the_content_profile() {
        assert_eq!(plus_profile_for(Content::Games), PlusProfile::Studio);
        assert_eq!(plus_profile_for(Content::Music), PlusProfile::Studio);
        assert_eq!(plus_profile_for(Content::Movies), PlusProfile::Cinema);
    }

    /// No dead presets: every profile this mapper names is a real
    /// `PlusCfg::from_profile` preset, not a Custom look-alike.
    #[test]
    fn every_mapped_profile_is_a_live_preset() {
        for content in [Content::Games, Content::Music, Content::Movies] {
            let profile = plus_profile_for(content);
            assert_eq!(
                PlusCfg::from_profile(profile).detect_profile(),
                profile,
                "{content:?} maps to {profile:?}, which is not a live preset"
            );
        }
    }

    #[test]
    fn room_quality_matrix_follows_the_chain() {
        assert_eq!(room_quality_for(RendererChain::Gfdn), RoomQuality::Preview);
        assert_eq!(
            room_quality_for(RendererChain::Fdtd),
            RoomQuality::Production
        );
        assert_eq!(
            room_quality_for(RendererChain::Hybrid),
            RoomQuality::Production
        );
    }

    #[test]
    fn upmix_matrix_enables_only_film_content() {
        assert!(upmix_enable_for(Content::Movies));
        assert!(!upmix_enable_for(Content::Music));
        assert!(!upmix_enable_for(Content::Games));
        assert_eq!(upmix_mode_for(Content::Movies), UpmixMode::Immersive3d);
        assert_eq!(upmix_mode_for(Content::Music), UpmixMode::Legacy);
        assert_eq!(upmix_mode_for(Content::Games), UpmixMode::Legacy);
        for content in [Content::Games, Content::Music, Content::Movies] {
            assert_eq!(upmix_layout_for(content), UpmixLayout::Surround714);
        }
    }

    #[test]
    fn room_bed_upgrade_is_the_planned_room_not_the_content_rule() {
        for content in [Content::Games, Content::Music] {
            for preset in [RoomPreset::ControlRoom, RoomPreset::TheaterStage] {
                assert_eq!(
                    room_bed_upgrade_for(content, preset),
                    Some(UpmixMode::Immersive3d),
                    "{content:?}/{preset:?}: a planned room needs the bed on a 2.0 source"
                );
            }
            assert_eq!(
                room_bed_upgrade_for(content, RoomPreset::Anechoic),
                None,
                "{content:?}: an anechoic room needs no bed"
            );
        }
        for preset in RoomPreset::ALL {
            assert_eq!(
                room_bed_upgrade_for(Content::Movies, preset),
                None,
                "film already enables the upmixer; the upgrade is not a second opinion"
            );
        }

        let why = room_bed_upgrade_reason(
            Content::Music,
            RoomPreset::ControlRoom,
            UpmixMode::Immersive3d,
            UpmixLayout::Surround714,
        );
        assert!(why.contains("content=music"), "{why}");
        assert!(why.contains("Control Room"), "{why}");
        assert!(why.contains("immersive-3d"), "{why}");
        assert!(why.contains("7.1.4"), "{why}");
        assert!(why.contains("MASK_STEREO"), "{why}");
    }

    #[test]
    fn reasons_name_the_answer_and_the_choice() {
        let profile = plus_profile_for(Content::Movies);
        let why = plus_profile_reason(Content::Movies, profile);
        assert!(why.contains("content=movies"), "{why}");
        assert!(why.contains("Cinema"), "{why}");

        let quality = room_quality_for(RendererChain::Hybrid);
        let why = room_quality_reason(RendererChain::Hybrid, quality);
        assert!(why.contains("chain=hybrid"), "{why}");
        assert!(why.contains("Production"), "{why}");

        let why = upmix_reason(
            Content::Movies,
            true,
            UpmixMode::Immersive3d,
            UpmixLayout::Surround714,
        );
        assert!(why.contains("content=movies"), "{why}");
        assert!(why.contains("immersive-3d"), "{why}");
        assert!(why.contains("7.1.4"), "{why}");

        let why = upmix_reason(
            Content::Games,
            false,
            UpmixMode::Legacy,
            UpmixLayout::Surround714,
        );
        assert!(why.contains("upmix off"), "{why}");
    }

    #[test]
    fn cli_flag_vocabulary_matches_the_parsers() {
        assert_eq!(plus_profile_flag(PlusProfile::Studio), "studio");
        assert_eq!(plus_profile_flag(PlusProfile::Cinema), "cinema");
        assert_eq!(plus_profile_flag(PlusProfile::Pure), "pure");
        assert_eq!(upmix_mode_flag(UpmixMode::Legacy), "legacy");
        assert_eq!(upmix_mode_flag(UpmixMode::ExactItu), "exact-itu");
        assert_eq!(upmix_mode_flag(UpmixMode::Immersive3d), "immersive-3d");
        assert_eq!(upmix_layout_flag(UpmixLayout::Surround714), "7.1.4");
        assert_eq!(upmix_layout_flag(UpmixLayout::Surround916), "9.1.6");
        assert_eq!(upmix_layout_flag(UpmixLayout::Hoa7), "hoa7");
        // RoomQuality is the one type with a public core parser; its canonical
        // token is what `--room-quality` accepts.
        for quality in RoomQuality::ALL {
            assert_eq!(RoomQuality::parse(quality.as_str()), Ok(quality));
        }
    }
}

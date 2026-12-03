//! SPA channel positions ↔ the ABRAS renderer's slot table.
//!
//! PipeWire names channels by *position* (`FL`, `RL`, `TFL`, …); the renderer
//! indexes a fixed 22-entry table where slot `i` is bit `1 << i` of the channel
//! mask. The two vocabularies disagree in exactly one place that matters:
//! PipeWire calls the surround pair of 5.1/7.1 `RL`/`RR` (rear), while the
//! renderer's table calls it `BL`/`BR` (back). Mapping `RL` to `SL` or `RR` to
//! `BR` silently sends the rear image to the side or the wrong ear, so the
//! mapping lives here once, with a test per layout.

use crate::error::MapError;
use abras_core::dsp::SLOTS;
use abras_core::mask::{self, Layout, Speaker};

/// The stable SPA audio-channel ABI values (`spa/param/audio/raw.h`).
///
/// These numbers are the interface between a stream's channel positions and
/// the renderer's slot table. They live here as plain `u32` constants so this
/// crate carries no PipeWire dependency; the Linux backend pins them against
/// `pipewire::spa::sys` with a parity test, so a libspa ABI change is caught
/// rather than silently remapping a channel.
pub mod spa {
    pub const SPA_AUDIO_CHANNEL_UNKNOWN: u32 = 0;
    pub const SPA_AUDIO_CHANNEL_NA: u32 = 1;
    pub const SPA_AUDIO_CHANNEL_MONO: u32 = 2;
    pub const SPA_AUDIO_CHANNEL_FL: u32 = 3;
    pub const SPA_AUDIO_CHANNEL_FR: u32 = 4;
    pub const SPA_AUDIO_CHANNEL_FC: u32 = 5;
    pub const SPA_AUDIO_CHANNEL_LFE: u32 = 6;
    pub const SPA_AUDIO_CHANNEL_SL: u32 = 7;
    pub const SPA_AUDIO_CHANNEL_SR: u32 = 8;
    pub const SPA_AUDIO_CHANNEL_FLC: u32 = 9;
    pub const SPA_AUDIO_CHANNEL_FRC: u32 = 10;
    pub const SPA_AUDIO_CHANNEL_RC: u32 = 11;
    pub const SPA_AUDIO_CHANNEL_RL: u32 = 12;
    pub const SPA_AUDIO_CHANNEL_RR: u32 = 13;
    pub const SPA_AUDIO_CHANNEL_TC: u32 = 14;
    pub const SPA_AUDIO_CHANNEL_TFL: u32 = 15;
    pub const SPA_AUDIO_CHANNEL_TFC: u32 = 16;
    pub const SPA_AUDIO_CHANNEL_TFR: u32 = 17;
    pub const SPA_AUDIO_CHANNEL_TRL: u32 = 18;
    pub const SPA_AUDIO_CHANNEL_TRC: u32 = 19;
    pub const SPA_AUDIO_CHANNEL_TRR: u32 = 20;
    // The ABI also numbers RLC/RRC (21/22) and LFE2/FLH/FCH/FRH/TFLC/TFRC
    // (25-30); the renderer models none of them, so they are deliberately not
    // named here. FLW/FRW and TSL/TSR carry the renderer's extension slots
    // 18-21.
    pub const SPA_AUDIO_CHANNEL_FLW: u32 = 23;
    pub const SPA_AUDIO_CHANNEL_FRW: u32 = 24;
    pub const SPA_AUDIO_CHANNEL_TSL: u32 = 31;
    pub const SPA_AUDIO_CHANNEL_TSR: u32 = 32;
}

/// One stream channel: its SPA position and the renderer slot it feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedChannel {
    pub position: u32,
    pub speaker: Speaker,
    pub slot: usize,
}

/// A negotiated (or configured) stream order, projected onto the renderer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelMap {
    pub name: String,
    pub channels: Vec<MappedChannel>,
    pub mask: u32,
}

impl ChannelMap {
    /// Map a named [`Layout`] (from `abras_core::mask::resolve_layout`).
    pub fn from_layout(layout: &Layout) -> Result<Self, MapError> {
        if layout.channels.is_empty() {
            return Err(MapError::Empty);
        }
        let mut channels = Vec::with_capacity(layout.channels.len());
        let mut mask = 0u32;
        for &speaker in &layout.channels {
            let bit = speaker.bit();
            if mask & bit != 0 {
                return Err(MapError::DuplicatePosition {
                    index: channels.len(),
                    name: speaker.name().to_string(),
                });
            }
            mask |= bit;
            channels.push(MappedChannel {
                position: spa_for_speaker(speaker),
                speaker,
                slot: bit.trailing_zeros() as usize,
            });
        }
        let map = Self {
            name: layout.name.clone(),
            channels,
            mask,
        };
        map.check_front_pair()?;
        Ok(map)
    }

    /// Map the positions a PipeWire peer negotiated, in stream order.
    pub fn from_positions(positions: &[u32]) -> Result<Self, MapError> {
        if positions.is_empty() {
            return Err(MapError::Empty);
        }
        if positions.len() > SLOTS {
            return Err(MapError::TooManyChannels {
                got: positions.len(),
                max: SLOTS,
            });
        }
        let mut channels = Vec::with_capacity(positions.len());
        let mut mask = 0u32;
        for (index, &position) in positions.iter().enumerate() {
            let Some(speaker) = speaker_for_spa(position) else {
                return Err(MapError::UnmappedChannel {
                    index,
                    position,
                    name: spa_channel_name(position),
                });
            };
            let bit = speaker.bit();
            if mask & bit != 0 {
                return Err(MapError::DuplicatePosition {
                    index,
                    name: speaker.name().to_string(),
                });
            }
            mask |= bit;
            channels.push(MappedChannel {
                position,
                speaker,
                slot: bit.trailing_zeros() as usize,
            });
        }
        let map = Self {
            name: format_layout_name(&channels),
            channels,
            mask,
        };
        map.check_front_pair()?;
        Ok(map)
    }

    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// DSP slot per stream channel, in stream order.
    pub fn slots(&self) -> Vec<usize> {
        self.channels.iter().map(|c| c.slot).collect()
    }

    /// SPA position per stream channel, in stream order.
    pub fn positions(&self) -> Vec<u32> {
        self.channels.iter().map(|c| c.position).collect()
    }

    /// `FL FR FC …`, renderer names.
    pub fn format(&self) -> String {
        self.channels
            .iter()
            .map(|c| c.speaker.name())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// `FL FR FC …`, SPA names.
    pub fn format_spa(&self) -> String {
        self.channels
            .iter()
            .map(|c| spa_channel_name(c.position))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn check_front_pair(&self) -> Result<(), MapError> {
        const FRONT_PAIR: u32 = 0x3;
        if self.mask & FRONT_PAIR != FRONT_PAIR {
            return Err(MapError::MissingFrontPair(self.format()));
        }
        Ok(())
    }
}

/// The SPA position for a renderer speaker.
pub fn spa_for_speaker(speaker: Speaker) -> u32 {
    match speaker {
        Speaker::Fl => spa::SPA_AUDIO_CHANNEL_FL,
        Speaker::Fr => spa::SPA_AUDIO_CHANNEL_FR,
        Speaker::Fc => spa::SPA_AUDIO_CHANNEL_FC,
        Speaker::Lfe => spa::SPA_AUDIO_CHANNEL_LFE,
        // Renderer BL/BR are PipeWire's rear pair, not its side pair.
        Speaker::Bl => spa::SPA_AUDIO_CHANNEL_RL,
        Speaker::Br => spa::SPA_AUDIO_CHANNEL_RR,
        Speaker::Flc => spa::SPA_AUDIO_CHANNEL_FLC,
        Speaker::Frc => spa::SPA_AUDIO_CHANNEL_FRC,
        Speaker::Bc => spa::SPA_AUDIO_CHANNEL_RC,
        Speaker::Sl => spa::SPA_AUDIO_CHANNEL_SL,
        Speaker::Sr => spa::SPA_AUDIO_CHANNEL_SR,
        Speaker::Tc => spa::SPA_AUDIO_CHANNEL_TC,
        Speaker::Tfl => spa::SPA_AUDIO_CHANNEL_TFL,
        Speaker::Tfc => spa::SPA_AUDIO_CHANNEL_TFC,
        Speaker::Tfr => spa::SPA_AUDIO_CHANNEL_TFR,
        // Renderer TBL/TBC/TBR are PipeWire's top-rear positions.
        Speaker::Tbl => spa::SPA_AUDIO_CHANNEL_TRL,
        Speaker::Tbc => spa::SPA_AUDIO_CHANNEL_TRC,
        Speaker::Tbr => spa::SPA_AUDIO_CHANNEL_TRR,
        // The wide front pair and the top-side pair are the four extension
        // slots; SPA names them FLW/FRW and TSL/TSR.
        Speaker::Fwl => spa::SPA_AUDIO_CHANNEL_FLW,
        Speaker::Fwr => spa::SPA_AUDIO_CHANNEL_FRW,
        Speaker::Tsl => spa::SPA_AUDIO_CHANNEL_TSL,
        Speaker::Tsr => spa::SPA_AUDIO_CHANNEL_TSR,
    }
}

/// The renderer speaker named by a SPA position, or `None` for a position the
/// renderer cannot address (mono, aux, bottom, wide, …).
pub fn speaker_for_spa(position: u32) -> Option<Speaker> {
    Some(match position {
        spa::SPA_AUDIO_CHANNEL_FL => Speaker::Fl,
        spa::SPA_AUDIO_CHANNEL_FR => Speaker::Fr,
        spa::SPA_AUDIO_CHANNEL_FC => Speaker::Fc,
        spa::SPA_AUDIO_CHANNEL_LFE => Speaker::Lfe,
        spa::SPA_AUDIO_CHANNEL_RL => Speaker::Bl,
        spa::SPA_AUDIO_CHANNEL_RR => Speaker::Br,
        spa::SPA_AUDIO_CHANNEL_FLC => Speaker::Flc,
        spa::SPA_AUDIO_CHANNEL_FRC => Speaker::Frc,
        spa::SPA_AUDIO_CHANNEL_RC => Speaker::Bc,
        spa::SPA_AUDIO_CHANNEL_SL => Speaker::Sl,
        spa::SPA_AUDIO_CHANNEL_SR => Speaker::Sr,
        spa::SPA_AUDIO_CHANNEL_TC => Speaker::Tc,
        spa::SPA_AUDIO_CHANNEL_TFL => Speaker::Tfl,
        spa::SPA_AUDIO_CHANNEL_TFC => Speaker::Tfc,
        spa::SPA_AUDIO_CHANNEL_TFR => Speaker::Tfr,
        spa::SPA_AUDIO_CHANNEL_TRL => Speaker::Tbl,
        spa::SPA_AUDIO_CHANNEL_TRC => Speaker::Tbc,
        spa::SPA_AUDIO_CHANNEL_TRR => Speaker::Tbr,
        spa::SPA_AUDIO_CHANNEL_FLW => Speaker::Fwl,
        spa::SPA_AUDIO_CHANNEL_FRW => Speaker::Fwr,
        spa::SPA_AUDIO_CHANNEL_TSL => Speaker::Tsl,
        spa::SPA_AUDIO_CHANNEL_TSR => Speaker::Tsr,
        _ => return None,
    })
}

/// A readable SPA position name for logs and errors.
///
/// These are PipeWire's names, not the renderer's: SPA `RL` is the renderer's
/// `BL`, so printing the renderer name here would relabel a rear channel as a
/// back one in every dry-run line and error message.
pub fn spa_channel_name(position: u32) -> String {
    match position {
        spa::SPA_AUDIO_CHANNEL_UNKNOWN => "UNKNOWN".to_string(),
        spa::SPA_AUDIO_CHANNEL_NA => "NA".to_string(),
        spa::SPA_AUDIO_CHANNEL_MONO => "MONO".to_string(),
        spa::SPA_AUDIO_CHANNEL_FL => "FL".to_string(),
        spa::SPA_AUDIO_CHANNEL_FR => "FR".to_string(),
        spa::SPA_AUDIO_CHANNEL_FC => "FC".to_string(),
        spa::SPA_AUDIO_CHANNEL_LFE => "LFE".to_string(),
        spa::SPA_AUDIO_CHANNEL_SL => "SL".to_string(),
        spa::SPA_AUDIO_CHANNEL_SR => "SR".to_string(),
        spa::SPA_AUDIO_CHANNEL_FLC => "FLC".to_string(),
        spa::SPA_AUDIO_CHANNEL_FRC => "FRC".to_string(),
        spa::SPA_AUDIO_CHANNEL_RC => "RC".to_string(),
        spa::SPA_AUDIO_CHANNEL_RL => "RL".to_string(),
        spa::SPA_AUDIO_CHANNEL_RR => "RR".to_string(),
        spa::SPA_AUDIO_CHANNEL_TC => "TC".to_string(),
        spa::SPA_AUDIO_CHANNEL_TFL => "TFL".to_string(),
        spa::SPA_AUDIO_CHANNEL_TFC => "TFC".to_string(),
        spa::SPA_AUDIO_CHANNEL_TFR => "TFR".to_string(),
        spa::SPA_AUDIO_CHANNEL_TRL => "TRL".to_string(),
        spa::SPA_AUDIO_CHANNEL_TRC => "TRC".to_string(),
        spa::SPA_AUDIO_CHANNEL_TRR => "TRR".to_string(),
        spa::SPA_AUDIO_CHANNEL_FLW => "FLW".to_string(),
        spa::SPA_AUDIO_CHANNEL_FRW => "FRW".to_string(),
        spa::SPA_AUDIO_CHANNEL_TSL => "TSL".to_string(),
        spa::SPA_AUDIO_CHANNEL_TSR => "TSR".to_string(),
        _ => format!("0x{position:x}"),
    }
}

/// Resolve one of `abras_core::mask::named_layouts()` by name, case-insensitively.
pub fn layout_by_name(name: &str) -> Option<Layout> {
    let key = name.trim().to_ascii_lowercase();
    let (_, speakers) = mask::named_layouts()
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(&key))?;
    mask::resolve_layout(Some(&key), speakers.len())
}

/// The names `--layout` accepts, in the table's order.
pub fn layout_names() -> Vec<&'static str> {
    mask::named_layouts().iter().map(|(n, _)| *n).collect()
}

fn format_layout_name(channels: &[MappedChannel]) -> String {
    channels
        .iter()
        .map(|c| c.speaker.name())
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::spa::{
        SPA_AUDIO_CHANNEL_FC, SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FLW, SPA_AUDIO_CHANNEL_FR,
        SPA_AUDIO_CHANNEL_FRW, SPA_AUDIO_CHANNEL_LFE, SPA_AUDIO_CHANNEL_MONO, SPA_AUDIO_CHANNEL_RL,
        SPA_AUDIO_CHANNEL_RR, SPA_AUDIO_CHANNEL_SL, SPA_AUDIO_CHANNEL_SR, SPA_AUDIO_CHANNEL_TFL,
        SPA_AUDIO_CHANNEL_TFR, SPA_AUDIO_CHANNEL_TRL, SPA_AUDIO_CHANNEL_TRR, SPA_AUDIO_CHANNEL_TSL,
        SPA_AUDIO_CHANNEL_TSR,
    };
    use super::*;

    #[test]
    fn stereo_is_slots_zero_and_one() {
        let map =
            ChannelMap::from_positions(&[SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR]).unwrap();
        assert_eq!(map.slots(), vec![0, 1]);
        assert_eq!(map.mask, abras_core::dsp::MASK_STEREO);
        assert_eq!(map.format(), "FL FR");
    }

    #[test]
    fn five_one_maps_rear_pair_to_back_slots() {
        let positions = [
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_FC,
            SPA_AUDIO_CHANNEL_LFE,
            SPA_AUDIO_CHANNEL_RL,
            SPA_AUDIO_CHANNEL_RR,
        ];
        let map = ChannelMap::from_positions(&positions).unwrap();
        assert_eq!(map.slots(), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(map.mask, abras_core::dsp::MASK_5_1);
        assert_eq!(map.format(), "FL FR FC LFE BL BR");
        assert_eq!(map.format_spa(), "FL FR FC LFE RL RR");
        assert_eq!(spa_for_speaker(Speaker::Bl), SPA_AUDIO_CHANNEL_RL);
        assert_eq!(spa_for_speaker(Speaker::Br), SPA_AUDIO_CHANNEL_RR);
    }

    #[test]
    fn seven_one_uses_back_and_side_slots() {
        let positions = [
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_FC,
            SPA_AUDIO_CHANNEL_LFE,
            SPA_AUDIO_CHANNEL_RL,
            SPA_AUDIO_CHANNEL_RR,
            SPA_AUDIO_CHANNEL_SL,
            SPA_AUDIO_CHANNEL_SR,
        ];
        let map = ChannelMap::from_positions(&positions).unwrap();
        assert_eq!(map.slots(), vec![0, 1, 2, 3, 4, 5, 9, 10]);
        assert_eq!(map.mask, abras_core::dsp::MASK_7_1);
    }

    #[test]
    fn seven_one_four_keeps_heights_in_the_upper_slots() {
        let positions = [
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_FC,
            SPA_AUDIO_CHANNEL_LFE,
            SPA_AUDIO_CHANNEL_RL,
            SPA_AUDIO_CHANNEL_RR,
            SPA_AUDIO_CHANNEL_SL,
            SPA_AUDIO_CHANNEL_SR,
            SPA_AUDIO_CHANNEL_TFL,
            SPA_AUDIO_CHANNEL_TFR,
            SPA_AUDIO_CHANNEL_TRL,
            SPA_AUDIO_CHANNEL_TRR,
        ];
        let map = ChannelMap::from_positions(&positions).unwrap();
        assert_eq!(map.slots(), vec![0, 1, 2, 3, 4, 5, 9, 10, 12, 14, 15, 17]);
        assert_eq!(map.mask, 0x2_d63f);
    }

    /// The four extension slots are SPA's wide front pair and top-side pair,
    /// and they land on slots 18-21 without disturbing the WFX rows.
    #[test]
    fn extension_slots_use_the_spa_wide_and_top_side_positions() {
        let positions = [
            SPA_AUDIO_CHANNEL_FL,
            SPA_AUDIO_CHANNEL_FR,
            SPA_AUDIO_CHANNEL_FLW,
            SPA_AUDIO_CHANNEL_FRW,
            SPA_AUDIO_CHANNEL_TSL,
            SPA_AUDIO_CHANNEL_TSR,
        ];
        let map = ChannelMap::from_positions(&positions).unwrap();
        assert_eq!(map.slots(), vec![0, 1, 18, 19, 20, 21]);
        assert_eq!(map.mask, 0x3c0003);
        assert_eq!(map.format(), "FL FR FWL FWR TSL TSR");
        assert_eq!(map.format_spa(), "FL FR FLW FRW TSL TSR");
        for (speaker, position) in [
            (Speaker::Fwl, SPA_AUDIO_CHANNEL_FLW),
            (Speaker::Fwr, SPA_AUDIO_CHANNEL_FRW),
            (Speaker::Tsl, SPA_AUDIO_CHANNEL_TSL),
            (Speaker::Tsr, SPA_AUDIO_CHANNEL_TSR),
        ] {
            assert_eq!(spa_for_speaker(speaker), position);
            assert_eq!(speaker_for_spa(position), Some(speaker));
        }
    }

    #[test]
    fn every_speaker_round_trips_through_its_spa_position() {
        for speaker in Speaker::ALL {
            let position = spa_for_speaker(speaker);
            assert_eq!(speaker_for_spa(position), Some(speaker));
        }
    }

    #[test]
    fn named_layouts_resolve_and_their_masks_agree() {
        let map = ChannelMap::from_layout(&layout_by_name("5.1").unwrap()).unwrap();
        assert_eq!(map.mask, abras_core::dsp::MASK_5_1);
        assert_eq!(map.format_spa(), "FL FR FC LFE RL RR");

        let map = ChannelMap::from_layout(&layout_by_name("7.1").unwrap()).unwrap();
        assert_eq!(map.mask, abras_core::dsp::MASK_7_1);

        let map = ChannelMap::from_layout(&layout_by_name("7.1.4").unwrap()).unwrap();
        assert_eq!(map.channel_count(), 12);
        assert_eq!(map.slots(), vec![0, 1, 2, 3, 4, 5, 9, 10, 12, 14, 15, 17]);

        assert!(layout_by_name("no-such-layout").is_none());
    }

    #[test]
    fn mono_and_duplicates_are_rejected_with_names() {
        let err = ChannelMap::from_positions(&[SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_MONO])
            .unwrap_err();
        assert_eq!(
            err,
            MapError::UnmappedChannel {
                index: 1,
                position: SPA_AUDIO_CHANNEL_MONO,
                name: "MONO".to_string()
            }
        );

        let err =
            ChannelMap::from_positions(&[SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FL]).unwrap_err();
        assert!(matches!(err, MapError::DuplicatePosition { index: 1, .. }));
    }

    #[test]
    fn a_layout_without_a_front_pair_is_rejected() {
        let err =
            ChannelMap::from_positions(&[SPA_AUDIO_CHANNEL_FC, SPA_AUDIO_CHANNEL_LFE]).unwrap_err();
        assert_eq!(err, MapError::MissingFrontPair("FC LFE".to_string()));
    }
}

//! Channel identity: WAVEFORMATEXTENSIBLE slots, masks, and the mapping from
//! what a container/decoder reports to the slot table the DSP expects.
//!
//! Two models live here on purpose:
//!
//! * [`Slot`] is the renderer's channel table. [`Slot::ALL`] is the legacy
//!   twelve-entry bed (`FL FR FC LFE BL BR FLC FRC BC SL SR TC`), bit-compatible
//!   with `dsp`'s first twelve indices; [`Slot::ALL_18`] adds the six
//!   above-horizon WFX positions (`TFL TFC TFR TBL TBC TBR`) at their bit
//!   positions 12..17; [`Slot::ALL_22`] appends the four BS.2051 positions
//!   the WFX set does not name (`FWL FWR TSL TSR`) at bit positions 18..21.
//!   Every `Slot` index is a `dsp` `ch[SLOTS]` position.
//! * [`Speaker`] is the full speaker set, including those six WFX height
//!   positions and the four BS.2051 extensions. [`Layout`] pairs an order with
//!   its mask, and [`resolve_layout`] is the entry point that understands names
//!   such as `7.1.4`; [`order_from_layout`] projects a resolved layout onto the
//!   renderer's 22 slots without dropping a height.

use crate::dsp::*;
use serde::{Deserialize, Serialize};

// Speaker bits above `TOP_CENTER` (`0x800`, `dsp::CH_TC`). These are the
// WAVEFORMATEXTENSIBLE / ksmedia.h values; `dsp` names them too and gives each
// one a slot at its bit position (12..17).
pub const CH_TFL: u32 = 0x0000_1000;
pub const CH_TFC: u32 = 0x0000_2000;
pub const CH_TFR: u32 = 0x0000_4000;
pub const CH_TBL: u32 = 0x0000_8000;
pub const CH_TBC: u32 = 0x0001_0000;
pub const CH_TBR: u32 = 0x0002_0000;

/// A channel of the module's internal table.
///
/// The first twelve variants are the legacy bed table (`Slot::ALL`); the six
/// above-horizon WFX variants follow in bit order (`Slot::ALL_18`); the four
/// BS.2051 extensions (`FWL FWR TSL TSR`) close the table at bits 18..21
/// (`Slot::ALL_22`). Appending them keeps every legacy serde name and index
/// unchanged.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Serialize, Deserialize)]
pub enum Slot {
    Fl,
    Fr,
    Fc,
    Lfe,
    Bl,
    Br,
    Flc,
    Frc,
    Bc,
    Sl,
    Sr,
    Tc,
    Tfl,
    Tfc,
    Tfr,
    Tbl,
    Tbc,
    Tbr,
    Fwl,
    Fwr,
    Tsl,
    Tsr,
}

impl Slot {
    /// The legacy twelve positions, in WFX bit order. This is the serialized
    /// `RenderCfg::order` shape old config files use.
    pub const ALL: [Slot; 12] = [
        Slot::Fl,
        Slot::Fr,
        Slot::Fc,
        Slot::Lfe,
        Slot::Bl,
        Slot::Br,
        Slot::Flc,
        Slot::Frc,
        Slot::Bc,
        Slot::Sl,
        Slot::Sr,
        Slot::Tc,
    ];

    /// The WFX positions the renderer addresses, heights included, in WFX bit
    /// order (which is also `dsp` slot order). `ALL` is exactly the first
    /// twelve entries.
    pub const ALL_18: [Slot; 18] = [
        Slot::Fl,
        Slot::Fr,
        Slot::Fc,
        Slot::Lfe,
        Slot::Bl,
        Slot::Br,
        Slot::Flc,
        Slot::Frc,
        Slot::Bc,
        Slot::Sl,
        Slot::Sr,
        Slot::Tc,
        Slot::Tfl,
        Slot::Tfc,
        Slot::Tfr,
        Slot::Tbl,
        Slot::Tbc,
        Slot::Tbr,
    ];

    /// Every position the renderer addresses, heights and BS.2051 extensions
    /// included, in `dsp` slot order. `ALL_18` is exactly the first eighteen
    /// entries; the four BS.2051 positions are appended at bits 18..21 so no
    /// WFX index moves.
    pub const ALL_22: [Slot; 22] = [
        Slot::Fl,
        Slot::Fr,
        Slot::Fc,
        Slot::Lfe,
        Slot::Bl,
        Slot::Br,
        Slot::Flc,
        Slot::Frc,
        Slot::Bc,
        Slot::Sl,
        Slot::Sr,
        Slot::Tc,
        Slot::Tfl,
        Slot::Tfc,
        Slot::Tfr,
        Slot::Tbl,
        Slot::Tbc,
        Slot::Tbr,
        Slot::Fwl,
        Slot::Fwr,
        Slot::Tsl,
        Slot::Tsr,
    ];

    pub fn bit(self) -> u32 {
        match self {
            Slot::Fl => CH_FL,
            Slot::Fr => CH_FR,
            Slot::Fc => CH_FC,
            Slot::Lfe => CH_LFE,
            Slot::Bl => CH_BL,
            Slot::Br => CH_BR,
            Slot::Flc => CH_FLC,
            Slot::Frc => CH_FRC,
            Slot::Bc => CH_BC,
            Slot::Sl => CH_SL,
            Slot::Sr => CH_SR,
            Slot::Tc => CH_TC,
            Slot::Tfl => CH_TFL,
            Slot::Tfc => CH_TFC,
            Slot::Tfr => CH_TFR,
            Slot::Tbl => CH_TBL,
            Slot::Tbc => CH_TBC,
            Slot::Tbr => CH_TBR,
            Slot::Fwl => CH_FWL,
            Slot::Fwr => CH_FWR,
            Slot::Tsl => CH_TSL,
            Slot::Tsr => CH_TSR,
        }
    }

    /// Index into the DSP's `ch[SLOTS]`.
    pub fn index(self) -> usize {
        slot_of(self.bit())
    }

    pub fn name(self) -> &'static str {
        match self {
            Slot::Fl => "FL",
            Slot::Fr => "FR",
            Slot::Fc => "FC",
            Slot::Lfe => "LFE",
            Slot::Bl => "BL",
            Slot::Br => "BR",
            Slot::Flc => "FLC",
            Slot::Frc => "FRC",
            Slot::Bc => "BC",
            Slot::Sl => "SL",
            Slot::Sr => "SR",
            Slot::Tc => "TC",
            Slot::Tfl => "TFL",
            Slot::Tfc => "TFC",
            Slot::Tfr => "TFR",
            Slot::Tbl => "TBL",
            Slot::Tbc => "TBC",
            Slot::Tbr => "TBR",
            Slot::Fwl => "FWL",
            Slot::Fwr => "FWR",
            Slot::Tsl => "TSL",
            Slot::Tsr => "TSR",
        }
    }

    pub fn parse(s: &str) -> Option<Slot> {
        let up = s.trim().to_ascii_uppercase();
        Slot::ALL_22.into_iter().find(|v| v.name() == up)
    }

    /// The WFX speaker position this renderer slot names.
    pub fn speaker(self) -> Speaker {
        match self {
            Slot::Fl => Speaker::Fl,
            Slot::Fr => Speaker::Fr,
            Slot::Fc => Speaker::Fc,
            Slot::Lfe => Speaker::Lfe,
            Slot::Bl => Speaker::Bl,
            Slot::Br => Speaker::Br,
            Slot::Flc => Speaker::Flc,
            Slot::Frc => Speaker::Frc,
            Slot::Bc => Speaker::Bc,
            Slot::Sl => Speaker::Sl,
            Slot::Sr => Speaker::Sr,
            Slot::Tc => Speaker::Tc,
            Slot::Tfl => Speaker::Tfl,
            Slot::Tfc => Speaker::Tfc,
            Slot::Tfr => Speaker::Tfr,
            Slot::Tbl => Speaker::Tbl,
            Slot::Tbc => Speaker::Tbc,
            Slot::Tbr => Speaker::Tbr,
            Slot::Fwl => Speaker::Fwl,
            Slot::Fwr => Speaker::Fwr,
            Slot::Tsl => Speaker::Tsl,
            Slot::Tsr => Speaker::Tsr,
        }
    }
}

/// A speaker position, in ascending channel-bit order.
///
/// Unlike the legacy [`Slot::ALL`] this includes the height positions and the
/// four BS.2051 extensions. A `Speaker` is a channel identity, not a promise
/// that every layout places it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Speaker {
    Fl,
    Fr,
    Fc,
    Lfe,
    Bl,
    Br,
    Flc,
    Frc,
    Bc,
    Sl,
    Sr,
    Tc,
    Tfl,
    Tfc,
    Tfr,
    Tbl,
    Tbc,
    Tbr,
    Fwl,
    Fwr,
    Tsl,
    Tsr,
}

impl Speaker {
    /// Every speaker this module models, in ascending channel-bit order. The
    /// order is load-bearing: `speakers_from_mask` and every named layout use
    /// it, and it is the order ffmpeg emits a native layout in for the WFX
    /// range. The four BS.2051 extensions follow at bits 18..21.
    pub const ALL: [Speaker; 22] = [
        Speaker::Fl,
        Speaker::Fr,
        Speaker::Fc,
        Speaker::Lfe,
        Speaker::Bl,
        Speaker::Br,
        Speaker::Flc,
        Speaker::Frc,
        Speaker::Bc,
        Speaker::Sl,
        Speaker::Sr,
        Speaker::Tc,
        Speaker::Tfl,
        Speaker::Tfc,
        Speaker::Tfr,
        Speaker::Tbl,
        Speaker::Tbc,
        Speaker::Tbr,
        Speaker::Fwl,
        Speaker::Fwr,
        Speaker::Tsl,
        Speaker::Tsr,
    ];

    /// The eighteen WFX positions, in WFX bit order. This is the projection
    /// used by the WFX layouts and by every consumer that predates the
    /// BS.2051 extension slots; it is exactly the first eighteen entries of
    /// [`Speaker::ALL`].
    pub const ALL_18: [Speaker; 18] = [
        Speaker::Fl,
        Speaker::Fr,
        Speaker::Fc,
        Speaker::Lfe,
        Speaker::Bl,
        Speaker::Br,
        Speaker::Flc,
        Speaker::Frc,
        Speaker::Bc,
        Speaker::Sl,
        Speaker::Sr,
        Speaker::Tc,
        Speaker::Tfl,
        Speaker::Tfc,
        Speaker::Tfr,
        Speaker::Tbl,
        Speaker::Tbc,
        Speaker::Tbr,
    ];

    pub fn bit(self) -> u32 {
        match self {
            Speaker::Fl => CH_FL,
            Speaker::Fr => CH_FR,
            Speaker::Fc => CH_FC,
            Speaker::Lfe => CH_LFE,
            Speaker::Bl => CH_BL,
            Speaker::Br => CH_BR,
            Speaker::Flc => CH_FLC,
            Speaker::Frc => CH_FRC,
            Speaker::Bc => CH_BC,
            Speaker::Sl => CH_SL,
            Speaker::Sr => CH_SR,
            Speaker::Tc => CH_TC,
            Speaker::Tfl => CH_TFL,
            Speaker::Tfc => CH_TFC,
            Speaker::Tfr => CH_TFR,
            Speaker::Tbl => CH_TBL,
            Speaker::Tbc => CH_TBC,
            Speaker::Tbr => CH_TBR,
            Speaker::Fwl => CH_FWL,
            Speaker::Fwr => CH_FWR,
            Speaker::Tsl => CH_TSL,
            Speaker::Tsr => CH_TSR,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Speaker::Fl => "FL",
            Speaker::Fr => "FR",
            Speaker::Fc => "FC",
            Speaker::Lfe => "LFE",
            Speaker::Bl => "BL",
            Speaker::Br => "BR",
            Speaker::Flc => "FLC",
            Speaker::Frc => "FRC",
            Speaker::Bc => "BC",
            Speaker::Sl => "SL",
            Speaker::Sr => "SR",
            Speaker::Tc => "TC",
            Speaker::Tfl => "TFL",
            Speaker::Tfc => "TFC",
            Speaker::Tfr => "TFR",
            Speaker::Tbl => "TBL",
            Speaker::Tbc => "TBC",
            Speaker::Tbr => "TBR",
            Speaker::Fwl => "FWL",
            Speaker::Fwr => "FWR",
            Speaker::Tsl => "TSL",
            Speaker::Tsr => "TSR",
        }
    }

    /// The external (ffmpeg) name of this position. Only the two front-wide
    /// BS.2051 channels differ: ffmpeg calls `FWL`/`FWR` `WL`/`WR`. Every
    /// other name is identical, so a composite channel layout built from
    /// these tokens is exactly the string ffmpeg's parser accepts.
    pub fn external_name(self) -> &'static str {
        match self {
            Speaker::Fwl => "WL",
            Speaker::Fwr => "WR",
            other => other.name(),
        }
    }

    /// Alternate spellings for positions this module already names. Every
    /// entry is an **identity alias**: the same channel identity, not a
    /// substitute that stands in for a position the table lacks.
    ///
    /// * `C` is `FC` (both at 0 deg front).
    /// * ffmpeg calls the BS.2051 front-wide pair `WL`/`WR`; they are the
    ///   channels this module names `FWL`/`FWR`.
    ///
    /// The four orender names `FWL FWR TSL TSR` are real speakers found by
    /// [`Speaker::ALL`] at slots 18..21, not aliases. Before the 22-slot
    /// table they resolved to `FLC`/`FRC`/`TFC`/`TBC`, which placed them
    /// 48.43494882292201 deg and 60 deg away from their yaml coordinates;
    /// `orender_916_names_are_placed_at_the_yaml_coordinates` pins the exact
    /// placement now.
    pub const ALIASES: &[(&str, Speaker)] = &[
        ("C", Speaker::Fc),
        ("WL", Speaker::Fwl),
        ("WR", Speaker::Fwr),
    ];

    pub fn parse(s: &str) -> Option<Speaker> {
        let up = s.trim().to_ascii_uppercase();
        if let Some(v) = Speaker::ALL.into_iter().find(|v| v.name() == up) {
            return Some(v);
        }
        Speaker::ALIASES
            .iter()
            .find(|(name, _)| *name == up)
            .map(|(_, speaker)| *speaker)
    }

    /// A height position: everything above the listener's ear plane, including
    /// `TOP_CENTER` (the one height the legacy 12-slot table happens to carry).
    pub fn is_height(self) -> bool {
        matches!(
            self,
            Speaker::Tc
                | Speaker::Tfl
                | Speaker::Tfc
                | Speaker::Tfr
                | Speaker::Tbl
                | Speaker::Tbc
                | Speaker::Tbr
                | Speaker::Tsl
                | Speaker::Tsr
        )
    }

    /// The renderer slot for this position. Every position this module models
    /// has one; the mapping is `Slot::ALL_22` in ascending bit order.
    pub fn slot(self) -> Slot {
        match self {
            Speaker::Fl => Slot::Fl,
            Speaker::Fr => Slot::Fr,
            Speaker::Fc => Slot::Fc,
            Speaker::Lfe => Slot::Lfe,
            Speaker::Bl => Slot::Bl,
            Speaker::Br => Slot::Br,
            Speaker::Flc => Slot::Flc,
            Speaker::Frc => Slot::Frc,
            Speaker::Bc => Slot::Bc,
            Speaker::Sl => Slot::Sl,
            Speaker::Sr => Slot::Sr,
            Speaker::Tc => Slot::Tc,
            Speaker::Tfl => Slot::Tfl,
            Speaker::Tfc => Slot::Tfc,
            Speaker::Tfr => Slot::Tfr,
            Speaker::Tbl => Slot::Tbl,
            Speaker::Tbc => Slot::Tbc,
            Speaker::Tbr => Slot::Tbr,
            Speaker::Fwl => Slot::Fwl,
            Speaker::Fwr => Slot::Fwr,
            Speaker::Tsl => Slot::Tsl,
            Speaker::Tsr => Slot::Tsr,
        }
    }

    /// The renderer slot for this position when the **legacy** twelve-slot
    /// table names it, which is the test the serialized legacy `order` field
    /// and the 12-slot display projection use. `None` means the position can
    /// only be written through the versioned [`crate::stages::OrderV2`] path.
    /// The renderer itself addresses every position via [`Speaker::slot`].
    pub fn legacy_slot(self) -> Option<Slot> {
        match self {
            Speaker::Fl => Some(Slot::Fl),
            Speaker::Fr => Some(Slot::Fr),
            Speaker::Fc => Some(Slot::Fc),
            Speaker::Lfe => Some(Slot::Lfe),
            Speaker::Bl => Some(Slot::Bl),
            Speaker::Br => Some(Slot::Br),
            Speaker::Flc => Some(Slot::Flc),
            Speaker::Frc => Some(Slot::Frc),
            Speaker::Bc => Some(Slot::Bc),
            Speaker::Sl => Some(Slot::Sl),
            Speaker::Sr => Some(Slot::Sr),
            Speaker::Tc => Some(Slot::Tc),
            Speaker::Tfl
            | Speaker::Tfc
            | Speaker::Tfr
            | Speaker::Tbl
            | Speaker::Tbc
            | Speaker::Tbr
            | Speaker::Fwl
            | Speaker::Fwr
            | Speaker::Tsl
            | Speaker::Tsr => None,
        }
    }
}

/// A channel layout: a name, the order the decoder emits, and (through
/// [`Layout::mask`]) the WFX mask those channels imply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub name: String,
    pub channels: Vec<Speaker>,
}

impl Layout {
    pub fn mask(&self) -> u32 {
        mask_of_speakers(&self.channels)
    }

    pub fn format(&self) -> String {
        format_layout(&self.channels)
    }

    /// The full renderer order, heights included. Every speaker this module
    /// resolves has a slot, so this always succeeds.
    pub fn order(&self) -> Vec<Slot> {
        self.channels.iter().map(|s| s.slot()).collect()
    }

    /// Project onto the **legacy** twelve-slot table, or `None` when the
    /// layout carries an above-horizon channel.
    ///
    /// This is the compatibility projection: the legacy `RenderCfg::order`
    /// field and the 12-slot display path use it. It drops heights by
    /// construction, so it is never the render path — [`Layout::order`] is.
    pub fn legacy_order(&self) -> Option<Vec<Slot>> {
        self.channels.iter().map(|s| s.legacy_slot()).collect()
    }
}

/// The real 7.1.4 layout, in the order ffmpeg reports it:
/// `FL FR FC LFE BL BR SL SR TFL TFR TBL TBR`.
pub const LAYOUT_7_1_4: [Speaker; 12] = [
    Speaker::Fl,
    Speaker::Fr,
    Speaker::Fc,
    Speaker::Lfe,
    Speaker::Bl,
    Speaker::Br,
    Speaker::Sl,
    Speaker::Sr,
    Speaker::Tfl,
    Speaker::Tfr,
    Speaker::Tbl,
    Speaker::Tbr,
];

/// The 7.1.4 layout as a [`Layout`], mask included.
pub fn layout_7_1_4() -> Layout {
    Layout {
        name: "7.1.4".to_string(),
        channels: LAYOUT_7_1_4.to_vec(),
    }
}

/// The exact ITU-R BS.2051 9.1.6 layout orender's
/// `/usr/share/orender/layouts/9.1.6.yaml` declares, in the yaml (and stream)
/// order: `FL FR FC LFE FWL FWR SL SR BL BR TFL TFR TSL TSR TBL TBR`.
///
/// This is **not** the WFX [`MASK_9_1_6`] set: the front-wide pair is
/// `FWL`/`FWR` (slots 18/19, ±63.43494882292201 deg) and the top sides are
/// `TSL`/`TSR` (slots 20/21, ±90 deg at 45 deg elevation), not
/// `FLC`/`FRC`/`TFC`/`TBC`.
pub const LAYOUT_9_1_6_BS2051: [Speaker; 16] = [
    Speaker::Fl,
    Speaker::Fr,
    Speaker::Fc,
    Speaker::Lfe,
    Speaker::Fwl,
    Speaker::Fwr,
    Speaker::Sl,
    Speaker::Sr,
    Speaker::Bl,
    Speaker::Br,
    Speaker::Tfl,
    Speaker::Tfr,
    Speaker::Tsl,
    Speaker::Tsr,
    Speaker::Tbl,
    Speaker::Tbr,
];

/// The exact BS.2051 9.1.6 layout as a [`Layout`], mask included.
pub fn layout_9_1_6_bs2051() -> Layout {
    Layout {
        name: "9.1.6(bs2051)".to_string(),
        channels: LAYOUT_9_1_6_BS2051.to_vec(),
    }
}

/// Channel mask implied by a stream order.
pub fn mask_of(order: &[Slot]) -> u32 {
    order.iter().fold(0u32, |m, s| m | s.bit())
}

/// Channel mask implied by a speaker layout, heights included.
pub fn mask_of_speakers(channels: &[Speaker]) -> u32 {
    channels.iter().fold(0u32, |m, s| m | s.bit())
}

/// The speakers a mask names, in ascending bit order, or `None` when the mask
/// carries a bit this module does not model (or no channels at all). The
/// BS.2051 extension bits (`FWL FWR TSL TSR`) are modelled, so
/// `MASK_9_1_6_BS2051` decodes to its 16 speakers.
///
/// A mask names a set, not an order; the canonical order is ascending bit,
/// which is also the order ffmpeg emits a native layout in.
pub fn speakers_from_mask(mask: u32) -> Option<Vec<Speaker>> {
    if mask == 0 {
        return None;
    }
    let mut out = Vec::new();
    let mut known = 0u32;
    for s in Speaker::ALL {
        if mask & s.bit() != 0 {
            known |= s.bit();
            out.push(s);
        }
    }
    (known == mask).then_some(out)
}

/// A stream can be downmixed only if it carries a front pair; everything else
/// is refused rather than silently folded.
pub fn is_downmixable(order: &[Slot]) -> bool {
    let m = mask_of(order);
    m & CH_FL != 0 && m & CH_FR != 0
}

/// Pretty-print an order, e.g. `FL FR FC LFE BL BR SL SR`.
pub fn format_order(order: &[Slot]) -> String {
    order.iter().map(|s| s.name()).collect::<Vec<_>>().join(" ")
}

/// Pretty-print a speaker layout, e.g. `FL FR FC LFE BL BR SL SR TFL TFR TBL TBR`.
pub fn format_layout(channels: &[Speaker]) -> String {
    channels
        .iter()
        .map(|s| s.name())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Mask as the hex literal ffmpeg's `-channel_layout` accepts, e.g. `0x63f`.
pub fn format_mask_hex(mask: u32) -> String {
    format!("0x{mask:x}")
}

// Exactly ffmpeg's standard layouts (`ffmpeg -layouts`), each in the native
// order the decoder emits its planes: ascending channel id, which is ascending
// speaker bit here. Membership matters as much as order: the decode chain
// relabels the planes with this order, so a name read as the wrong channel set
// routes a speaker to the wrong slot.
//
// `7.1(side)` is not one of ffmpeg's names, but some taggers write it for the
// same layout. Heights appear only where a layout carries them: `7.1.4` is the
// one height layout this build names. Other ffmpeg height layouts (`7.1.2`,
// `5.1.4`, `9.1.4`, ...) are deliberately absent: only the beds this build
// produces are named, and an unlisted name is refused rather than guessed from
// its channel count (`layout_table_agrees_with_ffmpeg` pins that refusal).
static NAMED_LAYOUTS: &[(&str, &[Speaker])] = &[
    ("mono", &[Speaker::Fc]),
    ("stereo", &[Speaker::Fl, Speaker::Fr]),
    ("2.1", &[Speaker::Fl, Speaker::Fr, Speaker::Lfe]),
    ("3.0", &[Speaker::Fl, Speaker::Fr, Speaker::Fc]),
    ("3.0(back)", &[Speaker::Fl, Speaker::Fr, Speaker::Bc]),
    ("4.0", &[Speaker::Fl, Speaker::Fr, Speaker::Fc, Speaker::Bc]),
    (
        "quad",
        &[Speaker::Fl, Speaker::Fr, Speaker::Bl, Speaker::Br],
    ),
    (
        "quad(side)",
        &[Speaker::Fl, Speaker::Fr, Speaker::Sl, Speaker::Sr],
    ),
    (
        "3.1",
        &[Speaker::Fl, Speaker::Fr, Speaker::Fc, Speaker::Lfe],
    ),
    (
        "5.0",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Bl,
            Speaker::Br,
        ],
    ),
    (
        "5.0(side)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "4.1",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bc,
        ],
    ),
    (
        "5.1",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
        ],
    ),
    (
        "5.1(side)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "6.0",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Bc,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "6.0(front)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Flc,
            Speaker::Frc,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "hexagonal",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Bc,
        ],
    ),
    (
        "6.1",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bc,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "6.1(back)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Bc,
        ],
    ),
    (
        "6.1(front)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Lfe,
            Speaker::Flc,
            Speaker::Frc,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "7.0",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "7.0(front)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Flc,
            Speaker::Frc,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "7.1",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "7.1(side)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "7.1(wide)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Flc,
            Speaker::Frc,
        ],
    ),
    (
        "7.1(wide-side)",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Flc,
            Speaker::Frc,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    (
        "octagonal",
        &[
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Bc,
            Speaker::Sl,
            Speaker::Sr,
        ],
    ),
    ("7.1.4", &LAYOUT_7_1_4),
    // The exact orender/BS.2051 set. It is deliberately not named `9.1.6`:
    // ffmpeg's `9.1.6` is `FLC/FRC + TSL/TSR`, a different channel set, and a
    // decoder-reported `9.1.6` must not silently become this one.
    ("9.1.6(bs2051)", &LAYOUT_9_1_6_BS2051),
];

/// The named layouts, for callers that enumerate them (tests, `--help`).
pub fn named_layouts() -> &'static [(&'static str, &'static [Speaker])] {
    NAMED_LAYOUTS
}

/// Sabotage switches accept only an explicit affirmative: exactly `1` or
/// `true` enables a leg. `0`, `false`, empty, or any other value is disabled,
/// so a gate or profiling matrix that exports every flag as `0` cannot perturb
/// a shipped binary.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

/// Test hook: `ABRAS_SABOTAGE_MASK_COMPOSITE_DUPLICATE=1` lets a repeated
/// speaker through a composite layout name, so
/// `composite_layouts_refuse_duplicates_unknown_tokens_and_count_mismatches`
/// reds on its duplicate assertions.
///
/// Same contract as the sabotage predicates in `meter`/`zbc`: the environment
/// reader exists only in `cfg(test)` builds, the shipped library returns
/// `false`, and only an explicit `1`/`true` enables the leg.
#[cfg(test)]
#[inline]
fn composite_duplicate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_MASK_COMPOSITE_DUPLICATE"))
}

#[cfg(not(test))]
#[inline]
fn composite_duplicate_sabotage() -> bool {
    false
}

/// Resolve a decoder-reported layout name (and channel count) to a full
/// [`Layout`], heights included.
///
/// ffmpeg's names are matched case-insensitively. A composite name
/// (`FL+FR+FC+LFE+BL+BR`, which FFmpeg 5.1+ emits for non-standard layouts) is
/// accepted when every token is a known speaker, no speaker repeats, and the
/// count matches. `None` layout with a channel count we can reason about falls
/// back to the convention containers actually use (8ch => 7.1, 6ch => 5.1, 2ch
/// => stereo); anything else is reported as unsupported so the caller can ask
/// for an explicit order instead of guessing and folding a surround channel
/// into the wrong ear.
///
/// This is the entry point that understands `7.1.4` and `9.1.6(bs2051)`.
/// [`Layout::order`] and [`order_from_layout`] project the result onto the
/// renderer's 22-slot table; [`Layout::legacy_order`] is the deliberate
/// twelve-position compatibility projection, not the render path.
pub fn resolve_layout(layout: Option<&str>, channels: usize) -> Option<Layout> {
    if let Some(l) = layout {
        let key = l.trim().to_ascii_lowercase();
        if let Some((name, speakers)) = NAMED_LAYOUTS.iter().find(|(n, _)| *n == key) {
            // The name and the channel count have to agree. Returning the table's two
            // channels for a header that names `stereo` and declares eight channels hands
            // the caller a two-plane order for an eight-plane stream, and the six planes
            // that never made it into the order are simply not in the output.
            // Contradictory metadata gets an error, not a preference.
            return (speakers.len() == channels).then(|| Layout {
                name: (*name).to_string(),
                channels: speakers.to_vec(),
            });
        }
        if key.contains('+') {
            let mut parsed = Vec::new();
            let mut seen_mask = 0u32;
            for tok in key.split('+') {
                let speaker = Speaker::parse(tok)?;
                if (seen_mask & speaker.bit()) != 0 {
                    // SABOTAGE (env-gated, test-only): let a repeated speaker
                    // through so the composite validity test can be shown red.
                    if !composite_duplicate_sabotage() {
                        return None;
                    }
                }
                seen_mask |= speaker.bit();
                parsed.push(speaker);
            }
            return (parsed.len() == channels).then(|| Layout {
                name: l.trim().to_string(),
                channels: parsed,
            });
        }
        // A name that exists but is not in the table is refused rather than guessed
        // from the channel count. "The container says octagon" and "the container says
        // nothing" are different statements, and answering the first one with the 8ch
        // convention is how a rear-centre ends up in a side-surround — the guess would
        // be right for the common cases and wrong in exactly the cases that got us here.
        // Junk names are not statements at all, so they keep falling through.
        if !key.is_empty() && key != "unknown" && key != "undefined" {
            return None;
        }
    }

    let channels = match channels {
        8 => vec![
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Sl,
            Speaker::Sr,
        ],
        6 => vec![
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
        ],
        2 => vec![Speaker::Fl, Speaker::Fr],
        _ => return None,
    };
    Some(Layout {
        name: "convention".to_string(),
        channels,
    })
}

/// Map a decoder-reported layout name (and channel count) to the renderer's
/// full order, heights included.
///
/// This is the projection of [`resolve_layout`] onto [`Slot`]. `7.1.4` resolves
/// to `FL FR FC LFE BL BR SL SR TFL TFR TBL TBR` — twelve real positions, with
/// the four top slots at their WFX bit positions (TFL 12, TFR 14, TBL 15,
/// TBR 17) — never the eight-channel bed with the heights folded away. `None`
/// still means the name/count pair cannot be resolved at all (unknown name,
/// contradictory count, or a speaker this module does not model); it never
/// means "recognised but dropped".
pub fn order_from_layout(layout: Option<&str>, channels: usize) -> Option<Vec<Slot>> {
    resolve_layout(layout, channels).map(|l| l.order())
}

#[cfg(test)]
mod tests {
    use super::*;
    use Slot::*;

    #[test]
    fn masks_match_the_c_reference() {
        assert_eq!(mask_of(&[Fl, Fr, Fc, Lfe, Bl, Br, Sl, Sr]), MASK_7_1);
        assert_eq!(mask_of(&[Fl, Fr, Fc, Lfe, Bl, Br, Flc, Frc]), MASK_8CH);
        assert_eq!(mask_of(&[Fl, Fr, Fc, Lfe, Bl, Br]), MASK_5_1);
        assert_eq!(mask_of(&[Fl, Fr]), MASK_STEREO);
    }

    #[test]
    fn slot_indices_are_channel_bit_positions() {
        assert_eq!(Slot::Fl.index(), 0);
        assert_eq!(Slot::Lfe.index(), 3);
        assert_eq!(Slot::Bc.index(), 8);
        assert_eq!(Slot::Sl.index(), 9);
        assert_eq!(Slot::Sr.index(), 10);
        assert_eq!(Slot::Tc.index(), 11);
        assert_eq!(Slot::Tfl.index(), 12);
        assert_eq!(Slot::Tfc.index(), 13);
        assert_eq!(Slot::Tfr.index(), 14);
        assert_eq!(Slot::Tbl.index(), 15);
        assert_eq!(Slot::Tbc.index(), 16);
        assert_eq!(Slot::Tbr.index(), 17);
        assert_eq!(Slot::Fwl.index(), 18);
        assert_eq!(Slot::Fwr.index(), 19);
        assert_eq!(Slot::Tsl.index(), 20);
        assert_eq!(Slot::Tsr.index(), 21);
        assert_eq!(crate::dsp::SLOTS, 22);
        assert!(
            Slot::ALL_22.iter().all(|s| s.index() < crate::dsp::SLOTS),
            "every slot must fit the DSP's ch[SLOTS]"
        );
    }

    #[test]
    fn layout_mapping() {
        assert_eq!(
            order_from_layout(Some("7.1"), 8).unwrap(),
            vec![Fl, Fr, Fc, Lfe, Bl, Br, Sl, Sr]
        );
        // Object beds often report 7.1; unknown 8ch still resolves.
        assert_eq!(order_from_layout(Some("unknown"), 8).unwrap().len(), 8);
        assert!(order_from_layout(Some("unknown"), 14).is_none());
        assert_eq!(order_from_layout(None, 6).unwrap().len(), 6);
        // A 7.1.4 tag resolves to twelve real channels, heights included.
        assert_eq!(
            order_from_layout(Some("7.1.4"), 12).unwrap(),
            vec![Fl, Fr, Fc, Lfe, Bl, Br, Sl, Sr, Tfl, Tfr, Tbl, Tbr]
        );
    }

    /// Every renderer position round-trips through bit, name, speaker and
    /// index, and the legacy twelve are exactly the first twelve. The WFX 18
    /// keep their indices; the BS.2051 four are appended at 18..21.
    #[test]
    fn all_twentytwo_slots_round_trip_through_bit_name_and_speaker() {
        assert_eq!(Slot::ALL_22.len(), 22);
        assert_eq!(&Slot::ALL_22[..18], &Slot::ALL_18[..]);
        assert_eq!(&Slot::ALL_18[..12], &Slot::ALL[..]);
        assert_eq!(mask_of(&Slot::ALL), 0x0fff);
        assert_eq!(mask_of(&Slot::ALL_18), 0x3ffff);
        assert_eq!(mask_of(&Slot::ALL_22), 0x3fffff);
        for (i, slot) in Slot::ALL_22.into_iter().enumerate() {
            assert_eq!(slot.index(), i, "{} slot index", slot.name());
            assert_eq!(slot.bit(), 1 << i, "{} channel bit", slot.name());
            assert_eq!(
                Slot::parse(slot.name()),
                Some(slot),
                "{} parse",
                slot.name()
            );
            assert_eq!(slot.speaker().slot(), slot, "{} speaker/slot", slot.name());
            assert_eq!(
                slot.speaker().bit(),
                slot.bit(),
                "{} speaker bit",
                slot.name()
            );
            assert_eq!(slot.speaker().name(), slot.name());
        }
        assert_eq!(
            Speaker::ALL.iter().map(|s| s.slot()).collect::<Vec<_>>(),
            Slot::ALL_22.to_vec(),
            "the speaker table and the 22-slot table are the same order"
        );
        assert_eq!(
            &Speaker::ALL[..18],
            &Speaker::ALL_18[..],
            "the WFX 18 are the first eighteen speakers"
        );
        for slot in Slot::ALL {
            assert_eq!(
                slot.speaker().legacy_slot(),
                Some(slot),
                "the legacy twelve must stay in the legacy projection"
            );
        }
        for slot in [Tfl, Tfc, Tfr, Tbl, Tbc, Tbr, Fwl, Fwr, Tsl, Tsr] {
            assert_eq!(
                slot.speaker().legacy_slot(),
                None,
                "{} is only expressible through the versioned order",
                slot.name()
            );
        }
    }

    /// Every named layout must be listed in the order the decoder actually emits it.
    ///
    /// ffmpeg stores a native layout's channels in ascending channel-id order, and the ids
    /// here are the WAVEFORMATEXTENSIBLE bit positions (`Slot::ALL`). A table entry whose
    /// slots are not ascending assigns a sample plane to the wrong speaker: `6.1` written
    /// as `FL FR FC LFE BL BC BR` reads rear-centre out of the rear-right plane and
    /// rear-right out of rear-centre, and nothing downstream can tell, because the matrix
    /// receives a plausibly-shaped order and folds it into the wrong ear.
    ///
    /// Checked through the public entry point rather than against the table, so it still
    /// bites if a name moves to a different lookup on the way there.
    #[test]
    fn named_layouts_are_in_the_order_the_decoder_emits_them() {
        // (ffmpeg's name, channel count)
        let names = [
            ("mono", 1),
            ("stereo", 2),
            ("2.1", 3),
            ("3.0", 3),
            ("3.0(back)", 3),
            ("quad", 4),
            ("4.0", 4),
            ("quad(side)", 4),
            ("3.1", 4),
            ("5.0", 5),
            ("5.0(side)", 5),
            ("4.1", 5),
            ("5.1", 6),
            ("5.1(side)", 6),
            ("6.0", 6),
            ("6.0(front)", 6),
            ("hexagonal", 6),
            ("6.1", 7),
            ("6.1(back)", 7),
            ("6.1(front)", 7),
            ("7.0", 7),
            ("7.0(front)", 7),
            ("7.1", 8),
            ("7.1(wide)", 8),
            ("7.1(wide-side)", 8),
            ("octagonal", 8),
            ("7.1.4", 12),
        ];
        for (name, want) in names {
            let got = order_from_layout(Some(name), want)
                .unwrap_or_else(|| panic!("{name} stopped being supported"));
            assert_eq!(got.len(), want, "{name} lost or gained a channel");
            let bits: Vec<u32> = got.iter().map(|s| s.bit()).collect();
            let mut sorted = bits.clone();
            sorted.sort_unstable();
            assert_eq!(
                bits, sorted,
                "{name} is listed as {bits:?}; the decoder emits {sorted:?}"
            );
            assert_eq!(
                sorted.len(),
                sorted
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len(),
                "{name} lists one slot twice: {bits:?}"
            );
        }

        // A name we recognise as absent is refused, not guessed. Before, any unlisted name
        // fell through to the channel-count convention, so a header claiming `stereo` while
        // declaring eight channels was read as a 7.1 file: the metadata contradicts itself
        // and the guess picks a side. Refused, the caller says "give me an explicit --order",
        // which is the only honest answer to a self-contradictory header.
        assert!(
            order_from_layout(Some("stereo"), 8).is_none(),
            "a layout name we know, disagreeing with the channel count, was guessed anyway"
        );
        assert!(order_from_layout(Some("5.1(side)"), 8).is_none());
        // Junk names carry no information, so those still resolve by count — object beds
        // report 7.1 or nothing at all, and refusing them would refuse real renders.
        assert_eq!(order_from_layout(Some("unknown"), 8).unwrap().len(), 8);
        assert_eq!(order_from_layout(Some(""), 6).unwrap().len(), 6);
        assert_eq!(order_from_layout(None, 8).unwrap().len(), 8);
    }

    #[test]
    fn mono_is_not_downmixable() {
        assert!(!is_downmixable(&[Fc]));
        assert!(is_downmixable(&[Fl, Fr]));
    }

    /// The table must say what ffmpeg says each name means. ffmpeg is a required
    /// fixture: absence fails the test (rule 11: a silent skip is a false green).
    #[test]
    fn layout_table_agrees_with_ffmpeg() {
        let out = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-layouts"])
            .output()
            .expect("layout cross-check requires ffmpeg on PATH (rule 11: fail, do not skip)");
        let text = String::from_utf8_lossy(&out.stdout);
        let named: Vec<&str> = named_layouts().iter().map(|(n, _)| *n).collect();
        let mut checked = 0;
        let mut refused = 0;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(name), Some(decomp), None) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let Some(want) = decomp
                .split('+')
                .map(Slot::parse)
                .collect::<Option<Vec<Slot>>>()
            else {
                continue; // uses speakers outside the module's table (TSL, LFE2, ...)
            };
            if named.contains(&name) {
                let got = order_from_layout(Some(name), want.len());
                assert_eq!(got, Some(want), "ffmpeg's '{name}' is {decomp}");
                checked += 1;
            } else {
                // A height layout whose speakers we model but whose name this
                // build deliberately does not claim (`5.1.4`, `7.1.2`, ...) must
                // be refused, not guessed from its channel count.
                assert_eq!(
                    order_from_layout(Some(name), want.len()),
                    None,
                    "ffmpeg's '{name}' is not a layout this build names; it must be refused"
                );
                refused += 1;
            }
        }
        assert!(
            checked >= 25,
            "only {checked} layouts compared; parsing broke?"
        );
        assert!(
            refused >= 4,
            "only {refused} unnamed height layouts seen; ffmpeg's table changed?"
        );
    }

    #[test]
    fn mask_hex_for_ffmpeg() {
        assert_eq!(format_mask_hex(MASK_7_1), "0x63f");
    }

    #[test]
    fn height_bits_and_names_follow_the_channel_bits() {
        let heights = [
            (Speaker::Tc, "TC", 0x0000_0800),
            (Speaker::Tfl, "TFL", 0x0000_1000),
            (Speaker::Tfc, "TFC", 0x0000_2000),
            (Speaker::Tfr, "TFR", 0x0000_4000),
            (Speaker::Tbl, "TBL", 0x0000_8000),
            (Speaker::Tbc, "TBC", 0x0001_0000),
            (Speaker::Tbr, "TBR", 0x0002_0000),
            // The BS.2051 top sides live on the ABRAS extension bits.
            (Speaker::Tsl, "TSL", 0x0010_0000),
            (Speaker::Tsr, "TSR", 0x0020_0000),
        ];
        for (speaker, name, bit) in heights {
            assert_eq!(speaker.name(), name);
            assert_eq!(speaker.bit(), bit, "{name} must be its channel bit");
            assert_eq!(Speaker::parse(name), Some(speaker));
            assert!(speaker.is_height(), "{name} must count as a height");
        }
        for speaker in [
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Flc,
            Speaker::Frc,
            Speaker::Bc,
            Speaker::Sl,
            Speaker::Sr,
            Speaker::Fwl,
            Speaker::Fwr,
        ] {
            assert!(!speaker.is_height(), "{} is a bed channel", speaker.name());
        }
        assert_eq!(
            Speaker::parse(" tfl "),
            Some(Speaker::Tfl),
            "parse trims and uppercases like Slot::parse"
        );
        assert_eq!(Speaker::parse("XYZ"), None);
    }

    /// `orender`'s 9.1.6 names resolve to their own 22-slot positions: the
    /// front-wide pair is `FWL`/`FWR` (slots 18/19) and the top-side pair is
    /// `TSL`/`TSR` (slots 20/21), not the WFX `FLC/FRC/TFC/TBC` substitutes.
    /// `C`, `WL` and `WR` are identity aliases only.
    #[test]
    fn orender_916_names_resolve_to_their_own_bs2051_slots() {
        let want = [
            ("C", Speaker::Fc),
            ("FWL", Speaker::Fwl),
            ("FWR", Speaker::Fwr),
            ("TSL", Speaker::Tsl),
            ("TSR", Speaker::Tsr),
        ];
        assert_eq!(
            Speaker::ALIASES,
            &[
                ("C", Speaker::Fc),
                ("WL", Speaker::Fwl),
                ("WR", Speaker::Fwr),
            ][..]
        );
        for (name, speaker) in want {
            assert_eq!(Speaker::parse(name), Some(speaker), "{name}");
            assert_eq!(
                Speaker::parse(&name.to_ascii_lowercase()),
                Some(speaker),
                "{name} must parse case-insensitively"
            );
            assert_eq!(
                Speaker::parse(name).unwrap().slot(),
                speaker.slot(),
                "{name} must reach the renderer slot of {}",
                speaker.name()
            );
        }
        // ffmpeg's names for the front-wide pair are the same channel.
        assert_eq!(Speaker::parse("WL"), Some(Speaker::Fwl));
        assert_eq!(Speaker::parse("WR"), Some(Speaker::Fwr));
        assert_eq!(Speaker::parse("WL").unwrap().slot(), Slot::Fwl);
        assert_eq!(Speaker::parse("WR").unwrap().slot(), Slot::Fwr);
        // The four extension names are real speakers, not aliases.
        for name in ["FWL", "FWR", "TSL", "TSR"] {
            assert!(
                Speaker::ALL.iter().any(|s| s.name() == name),
                "{name} must be in Speaker::ALL"
            );
        }
        assert_eq!(Speaker::parse("CENTER"), None);
        assert_eq!(Speaker::parse("FWL2"), None);
    }

    /// The former alias-divergence table, corrected and retired. Before the
    /// 22-slot table every orender name was a substitution: `FWL`/`FWR`
    /// rendered on `FLC`/`FRC` at ±15 deg (48.43494882292201 deg from the
    /// yaml's ±63.43494882292201), `TSL`/`TSR` on `TFC`/`TBC` (60 deg away),
    /// `FL`/`FR` at ±30 deg (15 deg away), `SL`/`SR` at ±100 (10 deg),
    /// `BL`/`BR` at ±142.5 (7.5 deg), and the top corners at 45 deg
    /// elevation, 9.735610317245346 deg away: the yaml is `z = 1` at
    /// horizontal radius `sqrt(2)`, so `atan2(1, sqrt(2)) =
    /// 35.264389682754654` deg.
    ///
    /// Row 14 retires the substitutions. Every name below owns its slot and
    /// the exact yaml coordinates; the renderer geometry half of this test is
    /// `plus`'s BS.2051 table. This is the test that must fail under
    /// `ABRAS_SABOTAGE_BS2051_TOP_EL=1` (top corners forced back to 45).
    #[test]
    fn orender_916_names_are_placed_at_the_yaml_coordinates() {
        // (yaml name, renderer slot, internal azimuth (+ = left), elevation)
        let want: [(&str, Slot, f64, f64); 16] = [
            ("FL", Slot::Fl, 45.0, 0.0),
            ("FR", Slot::Fr, -45.0, 0.0),
            ("C", Slot::Fc, 0.0, 0.0),
            ("LFE", Slot::Lfe, 0.0, 0.0),
            ("FWL", Slot::Fwl, 63.434_948_822_922_01, 0.0),
            ("FWR", Slot::Fwr, -63.434_948_822_922_01, 0.0),
            ("SL", Slot::Sl, 90.0, 0.0),
            ("SR", Slot::Sr, -90.0, 0.0),
            ("BL", Slot::Bl, 135.0, 0.0),
            ("BR", Slot::Br, -135.0, 0.0),
            ("TFL", Slot::Tfl, 45.0, 35.264_389_682_754_654),
            ("TFR", Slot::Tfr, -45.0, 35.264_389_682_754_654),
            ("TSL", Slot::Tsl, 90.0, 45.0),
            ("TSR", Slot::Tsr, -90.0, 45.0),
            ("TBL", Slot::Tbl, 135.0, 35.264_389_682_754_654),
            ("TBR", Slot::Tbr, -135.0, 35.264_389_682_754_654),
        ];
        for (name, slot, azimuth, elevation) in want {
            let speaker = Speaker::parse(name).unwrap_or_else(|| panic!("{name} must parse"));
            assert_eq!(
                speaker.slot(),
                slot,
                "{name} must be placed on {}",
                slot.name()
            );
            assert_eq!(speaker.slot().index(), slot.index(), "{name} slot index");
            let (got_az, got_el) = crate::plus::slot_direction_deg_in(
                crate::plus::SlotGeometry::BS2051_916,
                speaker.slot().index(),
                1.0,
            );
            assert!(
                (got_az - azimuth).abs() < 1e-12,
                "{name}: azimuth {got_az} != yaml {azimuth}"
            );
            assert!(
                (got_el - elevation).abs() < 1e-12,
                "{name}: elevation {got_el} != yaml {elevation}"
            );
        }
        // The exact set is the yaml order, not the WFX order.
        let layout = layout_9_1_6_bs2051();
        assert_eq!(
            layout.channels,
            want.iter()
                .map(|(_, slot, _, _)| slot.speaker())
                .collect::<Vec<_>>()
        );
        assert_eq!(layout.mask(), MASK_9_1_6_BS2051);
        assert_eq!(MASK_9_1_6_BS2051, 4_118_079);
    }

    #[test]
    fn mask_and_speakers_round_trip() {
        let masks = [
            0x3ffff,
            0x3fffff,
            MASK_9_1_6_BS2051,
            0x2d63f,
            MASK_7_1,
            MASK_STEREO,
            0x1000,
            0x20000,
            0x2d63f & !0x8000,
        ];
        for mask in masks {
            let speakers =
                speakers_from_mask(mask).unwrap_or_else(|| panic!("mask {mask:#x} must resolve"));
            assert_eq!(
                mask_of_speakers(&speakers),
                mask,
                "mask {mask:#x} did not round-trip"
            );
            assert!(
                speakers.windows(2).all(|w| w[0].bit() < w[1].bit()),
                "mask {mask:#x} came back out of ascending bit order"
            );
        }
        assert_eq!(
            speakers_from_mask(0x2d63f).unwrap(),
            LAYOUT_7_1_4.to_vec(),
            "the 7.1.4 mask must decode to the 7.1.4 order"
        );
        assert_eq!(
            speakers_from_mask(0x3ffff).unwrap(),
            Speaker::ALL_18.to_vec(),
            "the 18-position mask must decode to the full WFX set"
        );
        assert_eq!(
            speakers_from_mask(0x3fffff).unwrap(),
            Speaker::ALL.to_vec(),
            "the 22-position mask must decode to the full 22-speaker set"
        );
        assert_eq!(
            speakers_from_mask(MASK_9_1_6_BS2051).unwrap(),
            vec![
                Speaker::Fl,
                Speaker::Fr,
                Speaker::Fc,
                Speaker::Lfe,
                Speaker::Bl,
                Speaker::Br,
                Speaker::Sl,
                Speaker::Sr,
                Speaker::Tfl,
                Speaker::Tfr,
                Speaker::Tbl,
                Speaker::Tbr,
                Speaker::Fwl,
                Speaker::Fwr,
                Speaker::Tsl,
                Speaker::Tsr,
            ],
            "the exact 9.1.6 mask must decode to its sixteen speakers"
        );
    }

    #[test]
    fn unknown_mask_bits_are_refused() {
        assert!(
            speakers_from_mask(0).is_none(),
            "an empty mask names no channels"
        );
        assert!(
            speakers_from_mask(1 << 18).is_some(),
            "bit 18 is FWL, a modelled extension speaker"
        );
        assert!(
            speakers_from_mask(1 << 22).is_none(),
            "bit 22 is above the 22-slot table"
        );
        assert!(
            speakers_from_mask(0x8000_0000).is_none(),
            "SPEAKER_RESERVED must be refused"
        );
        assert!(
            speakers_from_mask(0x2d63f | (1 << 22)).is_none(),
            "one unknown bit must poison the whole set"
        );
    }

    #[test]
    fn seven_one_four_coexists_with_the_legacy_table_without_folding() {
        // The shared eight-channel bed is bit-identical in both models.
        let bed = [
            (Speaker::Fl, Slot::Fl),
            (Speaker::Fr, Slot::Fr),
            (Speaker::Fc, Slot::Fc),
            (Speaker::Lfe, Slot::Lfe),
            (Speaker::Bl, Slot::Bl),
            (Speaker::Br, Slot::Br),
            (Speaker::Sl, Slot::Sl),
            (Speaker::Sr, Slot::Sr),
        ];
        for (speaker, slot) in bed {
            assert_eq!(speaker.bit(), slot.bit(), "{} bit", speaker.name());
            assert_eq!(speaker.name(), slot.name());
            assert_eq!(speaker.legacy_slot(), Some(slot));
            assert_eq!(slot.speaker(), speaker);
        }

        // Each table's extra channels stay extra.
        assert_eq!(mask_of_speakers(&LAYOUT_7_1_4) & 0x0fff, MASK_7_1);
        assert_eq!(
            mask_of(&Slot::ALL) & mask_of_speakers(&LAYOUT_7_1_4),
            MASK_7_1
        );
        // The four heights are real renderer slots now (indices 12..17), but
        // they stay outside the legacy twelve, so an old config cannot name
        // them and only the versioned order can.
        let height_slots = [
            (Speaker::Tfl, Slot::Tfl),
            (Speaker::Tfc, Slot::Tfc),
            (Speaker::Tfr, Slot::Tfr),
            (Speaker::Tbl, Slot::Tbl),
            (Speaker::Tbc, Slot::Tbc),
            (Speaker::Tbr, Slot::Tbr),
        ];
        for (speaker, slot) in height_slots {
            assert_eq!(speaker.slot(), slot, "{} renderer slot", speaker.name());
            assert!(speaker.is_height());
            assert_eq!(slot.index(), speaker.bit().trailing_zeros() as usize);
            assert!(
                (crate::dsp::LEGACY_SLOTS..crate::dsp::SLOTS).contains(&slot.index()),
                "{} must sit above the legacy table",
                speaker.name()
            );
            assert_eq!(
                speaker.legacy_slot(),
                None,
                "{} is not expressible in the legacy order",
                speaker.name()
            );
            assert_eq!(
                mask_of(&Slot::ALL) & speaker.bit(),
                0,
                "{} must not alias a legacy slot",
                speaker.name()
            );
            assert_eq!(
                mask_of(&Slot::ALL_18) & speaker.bit(),
                speaker.bit(),
                "{} must be in the 18-slot table",
                speaker.name()
            );
        }
        assert_eq!(
            layout_7_1_4().order(),
            vec![
                Slot::Fl,
                Slot::Fr,
                Slot::Fc,
                Slot::Lfe,
                Slot::Bl,
                Slot::Br,
                Slot::Sl,
                Slot::Sr,
                Slot::Tfl,
                Slot::Tfr,
                Slot::Tbl,
                Slot::Tbr
            ],
            "the layout projects onto the 18-slot table with its heights"
        );
        for speaker in [Speaker::Flc, Speaker::Frc, Speaker::Bc, Speaker::Tc] {
            assert_eq!(
                mask_of_speakers(&LAYOUT_7_1_4) & speaker.bit(),
                0,
                "7.1.4 must not re-use {}",
                speaker.name()
            );
        }
    }

    #[test]
    fn seven_one_four_is_recognised_and_projected_without_folding() {
        let full = resolve_layout(Some("7.1.4"), 12).expect("7.1.4 is a known layout");
        assert_eq!(full.name, "7.1.4");
        assert_eq!(full.channels, LAYOUT_7_1_4.to_vec());
        assert_eq!(full.format(), "FL FR FC LFE BL BR SL SR TFL TFR TBL TBR");
        assert_eq!(full.mask(), 0x2d63f);
        // The legacy projection still refuses to drop the heights...
        assert_eq!(full.legacy_order(), None);
        // ...and the render projection carries them as real slots.
        let want = vec![Fl, Fr, Fc, Lfe, Bl, Br, Sl, Sr, Tfl, Tfr, Tbl, Tbr];
        assert_eq!(full.order(), want);
        assert_eq!(order_from_layout(Some("7.1.4"), 12), Some(want.clone()));

        // The heights are addressable: each slot is inside dsp::SLOTS and at
        // its WFX bit position, not folded onto the bed.
        assert_eq!(
            crate::dsp::slot_of(CH_TFL),
            12,
            "TFL's slot is its WFX bit position"
        );
        assert!(Slot::Tfl.index() < crate::dsp::SLOTS);
        assert_eq!(mask_of(&want), 0x2d63f);
        assert_eq!(mask_of(&want) & 0x0fff, MASK_7_1);
        for (slot, bit) in [
            (Slot::Tfl, CH_TFL),
            (Slot::Tfr, CH_TFR),
            (Slot::Tbl, CH_TBL),
            (Slot::Tbr, CH_TBR),
        ] {
            assert_ne!(
                slot.index(),
                Slot::Fl.index(),
                "{} folded onto FL",
                slot.name()
            );
            assert_eq!(slot.bit(), bit);
        }

        // The name and the channel count still have to agree.
        assert!(resolve_layout(Some("7.1.4"), 8).is_none());
        assert!(order_from_layout(Some("7.1.4"), 8).is_none());

        // The composite spelling ffmpeg emits resolves to the same layout.
        let composite = "FL+FR+FC+LFE+BL+BR+SL+SR+TFL+TFR+TBL+TBR";
        let c = resolve_layout(Some(composite), 12).expect("composite 7.1.4");
        assert_eq!(c.channels, LAYOUT_7_1_4.to_vec());
        assert_eq!(c.mask(), 0x2d63f);
        assert_eq!(order_from_layout(Some(composite), 12), Some(want));
    }

    /// A composite name is the decoder's plane order written out: every token
    /// must be a speaker this build models, none may repeat (a repeat would
    /// collapse two planes onto one slot), and the token count must match the
    /// stream. Order is preserved, because `FL+FR` and `FR+FL` are different
    /// files.
    #[test]
    fn composite_layouts_refuse_duplicates_unknown_tokens_and_count_mismatches() {
        // The accepted shape: tokens kept in the order the decoder emitted them.
        assert_eq!(
            order_from_layout(Some("FR+FL"), 2),
            Some(vec![Fr, Fl]),
            "a composite name is the plane order, not a set"
        );
        // Whitespace and case are irrelevant; the token identity is not.
        assert_eq!(order_from_layout(Some(" fl + FR "), 2), Some(vec![Fl, Fr]));
        // A repeated speaker would put two planes in one slot.
        assert!(
            order_from_layout(Some("FL+FR+FL"), 3).is_none(),
            "a composite that names one speaker twice was accepted"
        );
        assert!(
            order_from_layout(Some(" FL + fr + FL "), 3).is_none(),
            "the duplicate check must be case- and whitespace-blind"
        );
        // A token outside the modelled set is not rewritten or dropped. (`WL`
        // and `WR` used to be unmodelled; they are now ffmpeg's names for
        // FWL/FWR, so the unknown token has to be something that names no slot
        // at all.)
        assert!(
            order_from_layout(Some("FL+FR+XZ"), 3).is_none(),
            "an unmodelled speaker in a composite was accepted"
        );
        // The wide pair's ffmpeg spelling is a real identity now.
        assert_eq!(
            order_from_layout(Some("WL+WR"), 2),
            Some(vec![Fwl, Fwr]),
            "WL/WR must resolve to FWL/FWR"
        );
        assert!(
            order_from_layout(Some("FL++FR"), 2).is_none(),
            "an empty token was accepted"
        );
        // The count still has to agree with the tokens.
        assert!(
            order_from_layout(Some("FL+FR+FC"), 2).is_none(),
            "a composite disagreeing with the channel count was guessed"
        );
        assert!(
            order_from_layout(Some("FL+FR+FC"), 4).is_none(),
            "a composite short of the declared channel count was accepted"
        );
    }

    /// A named layout resolves to its own channel set and back through its
    /// mask. The WFX layouts are listed in ascending bit order (the order the
    /// decoder emits); the exact BS.2051 layout is in yaml/stream order, so
    /// its mask round-trip is compared as a set, not as an order.
    #[test]
    fn every_named_layout_round_trips_through_its_mask() {
        for (name, channels) in named_layouts() {
            assert!(!channels.is_empty(), "{name}");
            let bits: Vec<u32> = channels.iter().map(|s| s.bit()).collect();
            assert_eq!(
                bits.len(),
                bits.iter().collect::<std::collections::HashSet<_>>().len(),
                "{name} lists one speaker twice"
            );
            let has_extension = channels.iter().any(|s| s.bit() > CH_TBR);
            if !has_extension {
                let mut sorted = bits.clone();
                sorted.sort_unstable();
                assert_eq!(
                    bits, sorted,
                    "{name} is listed as {bits:x?}; the decoder emits ascending WFX bits"
                );
            }
            let layout = resolve_layout(Some(name), channels.len())
                .unwrap_or_else(|| panic!("{name} stopped resolving"));
            let back = speakers_from_mask(layout.mask())
                .unwrap_or_else(|| panic!("{name} produced a mask the model cannot read"));
            let mut want = layout.channels.clone();
            want.sort_by_key(|s| s.bit());
            assert_eq!(back, want, "{name} did not round-trip");
        }
    }

    /// ffmpeg's own table is the authority for the name and the order. ffmpeg is a
    /// required fixture: absence fails the test (rule 11: a silent skip is a false green).
    #[test]
    fn ffmpeg_reports_seven_one_four_in_this_order() {
        let out = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-layouts"])
            .output()
            .expect("layout cross-check requires ffmpeg on PATH (rule 11: fail, do not skip)");
        let text = String::from_utf8_lossy(&out.stdout);
        let mut seen = false;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(name), Some(decomp), None) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if name != "7.1.4" {
                continue;
            }
            seen = true;
            let want = decomp
                .split('+')
                .map(Speaker::parse)
                .collect::<Option<Vec<Speaker>>>()
                .expect("every 7.1.4 speaker is in the WFX set");
            assert_eq!(
                want,
                LAYOUT_7_1_4.to_vec(),
                "ffmpeg's 7.1.4 decomposition is not the one this table records"
            );
        }
        assert!(
            seen,
            "ffmpeg on PATH does not list a 7.1.4 layout; the cross-check cannot run (rule 11: fail, do not skip)"
        );
    }
}

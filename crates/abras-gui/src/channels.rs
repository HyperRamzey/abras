//! Channel maps: the renderer's 22 slots, in their three tiers.
//!
//! The GUI has no sample path: it queues files, the render thread writes them,
//! and the only numbers it sees are the render's own reports (see `main.rs`).
//! Nothing here folds, mixes or nulls a channel — it names what `abras-core` can
//! represent, so a layout the core refuses is refused in the window too rather
//! than silently relabelled.
//!
//! Three tables, because the core's slot table has three tiers:
//!
//! * [`rows`] is the legacy 12-slot table
//!   (`FL FR FC LFE BL BR FLC FRC BC SL SR TC`), kept as the first twelve of
//!   the DSP's 22 slots. Its `index` is the `ch[SLOTS]` position.
//! * [`height_rows`] is the six above-horizon WFX slots the core adds
//!   (`TFL TFC TFR TBL TBC TBR`), at slot indices 12..18.
//! * [`extension_rows`] is the four BS.2051 positions appended at 18..22
//!   (`FWL FWR TSL TSR`). They live past the WFX range, so the exact
//!   `9.1.6(bs2051)` bed carries them instead of `FLC/FRC/TFC/TBC`.
//!
//! The Advanced tab chains all three for the renderer's full 22-row map. The
//! real 7.1.4 layout (`FL FR FC LFE BL BR SL SR TFL TFR TBL TBR`, mask
//! `0x2d63f`) is resolved by the core and renders its four heights natively;
//! [`display_slots`] switches a level display to the 18 WFX positions when the
//! resolved order has heights, and to all 22 when it carries a BS.2051
//! extension. A bed render keeps the legacy eight input rows unchanged.

use abras_core::mask::{self, Slot, Speaker};

/// One row of the renderer's input map: slot index, WFX mask bit, and whether
/// the slot is a height channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelRow {
    pub index: usize,
    pub name: &'static str,
    pub mask: u32,
    pub height: bool,
}

/// The legacy 12 slots, in slot-index order (which is WFX bit order).
///
/// Additive [`height_rows`] and [`extension_rows`] extend this to the
/// renderer's full 22.
pub fn rows() -> Vec<ChannelRow> {
    Slot::ALL
        .iter()
        .map(|s| ChannelRow {
            index: s.index(),
            name: s.name(),
            mask: s.bit(),
            height: *s == Slot::Tc,
        })
        .collect()
}

/// The slots a level display shows for a resolved render order.
///
/// A bed-only order keeps today's ten-meter card: the eight
/// [`abras_core::meter::IN_SLOTS`] positions plus the two outputs. An order
/// carrying any WFX above-horizon speaker switches to the full 18-slot table —
/// the legacy twelve plus `TFL TFC TFR TBL TBC TBR`. An order carrying one of
/// the four BS.2051 extensions (`FWL FWR TSL TSR`) switches to all 22 slots:
/// those positions live past the WFX range in a table of their own, so an
/// 18-slot display would drop them rather than show them at the floor.
pub fn display_slots(order: &[Speaker]) -> Vec<Slot> {
    let layout = mask::mask_of_speakers(order);
    // What the WFX eighteen cannot name: the four BS.2051 extension bits.
    // Sabotage (`ABRAS_SABOTAGE_RACK_WFX_ONLY=1`): pretend the table ends at
    // the WFX eighteen, so a BS.2051 order loses its extension rows and
    // `bs2051_orders_display_all_twenty_two_slots` reds. Production reads
    // `false`.
    let beyond_wfx = if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_RACK_WFX_ONLY") {
        0
    } else {
        layout & !mask::mask_of(&Slot::ALL_18)
    };
    if beyond_wfx != 0 {
        Slot::ALL_22.to_vec()
    } else if order.iter().any(|s| s.is_height()) {
        Slot::ALL_18.to_vec()
    } else {
        abras_core::meter::IN_SLOTS
            .iter()
            .map(|&i| Slot::ALL_22[i])
            .collect()
    }
}

/// The six above-horizon WFX slots as map rows. Additive: [`rows`] keeps its
/// legacy twelve, [`extension_rows`] carries the four BS.2051 positions, and
/// the Advanced tab chains all three for the full 22.
pub fn height_rows() -> Vec<ChannelRow> {
    Slot::ALL_18[abras_core::dsp::LEGACY_SLOTS..]
        .iter()
        .map(|s| ChannelRow {
            index: s.index(),
            name: s.name(),
            mask: s.bit(),
            height: true,
        })
        .collect()
}

/// The four BS.2051 extension slots as map rows: `FWL FWR TSL TSR`, appended
/// after the WFX eighteen at slot indices 18..22. Additive like
/// [`height_rows`]; the Advanced tab chains all three tables for the
/// renderer's full 22-slot map.
///
/// `TSL`/`TSR` are heights while `FWL`/`FWR` are wall positions on the ear
/// plane, so the `height` flag comes from the core's own
/// [`Speaker::is_height`] rather than from the tier the slot sits in.
pub fn extension_rows() -> Vec<ChannelRow> {
    Slot::ALL_22[Slot::ALL_18.len()..]
        .iter()
        .map(|s| ChannelRow {
            index: s.index(),
            name: s.name(),
            mask: s.bit(),
            height: s.speaker().is_height(),
        })
        .collect()
}

/// What the renderer addresses now that heights are native.
pub const HEIGHT_NOTE: &str = "The renderer's slot table is 22 positions: the legacy twelve, six \
above-horizon WFX slots (TFL TFC TFR TBL TBC TBR), and the four BS.2051 positions \
(FWL FWR TSL TSR). The real 7.1.4 layout \
(FL FR FC LFE BL BR SL SR TFL TFR TBL TBR, mask 0x2d63f) renders its four top channels \
natively; the exact 9.1.6(bs2051) bed uses FWL/FWR/TSL/TSR as their own channels \
(mask 0x3ed63f), not FLC/FRC/TFC/TBC. A bed-only stream keeps the legacy eight-row level \
display; an order with heights switches the meter card to the 18 WFX positions, and an order \
carrying a BS.2051 position switches it to all 22. This window edits the order override; it \
does not change how the core maps or downmixes channels.";

/// What the current order override means in core terms, or that there is none.
pub fn order_summary(order: Option<&[Slot]>) -> String {
    match order {
        None => "decoder order (no override)".to_string(),
        Some(o) => format!(
            "{} → mask {}",
            mask::format_order(o),
            mask::format_mask_hex(mask::mask_of(o))
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_is_the_twelve_core_slots_in_index_order() {
        let rows = rows();
        assert_eq!(rows.len(), 12);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.index, i, "slot index must be the table position");
            assert_eq!(row.mask, 1 << i, "mask must be the WFX bit for that slot");
        }
        let names: Vec<&str> = rows.iter().map(|r| r.name).collect();
        assert_eq!(
            names,
            [
                "FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "BC", "SL", "SR", "TC"
            ]
        );
        assert_eq!(mask::mask_of(&Slot::ALL), 0x0fff);
    }

    #[test]
    fn only_tc_is_a_height_in_the_renderer_table() {
        let heights: Vec<&str> = rows()
            .into_iter()
            .filter(|r| r.height)
            .map(|r| r.name)
            .collect();
        assert_eq!(heights, ["TC"]);
    }

    #[test]
    fn the_note_states_the_order_the_mask_and_native_heights() {
        for name in ["TFL", "TFR", "TBL", "TBR", "FWL", "FWR", "TSL", "TSR"] {
            assert!(HEIGHT_NOTE.contains(name), "the note must name {name}");
        }
        assert!(
            HEIGHT_NOTE.contains("FL FR FC LFE BL BR SL SR TFL TFR TBL TBR"),
            "the note must show the real order"
        );
        assert!(
            HEIGHT_NOTE.contains("0x2d63f"),
            "the note must show the 7.1.4 mask"
        );
        assert!(
            HEIGHT_NOTE.contains("0x3ed63f"),
            "the note must show the BS.2051 mask"
        );
        assert!(
            HEIGHT_NOTE.contains("natively"),
            "the note must say the heights render natively, not that they are refused"
        );
        assert!(
            !HEIGHT_NOTE.contains("TRL") && !HEIGHT_NOTE.contains("TRR"),
            "TRL/TRR are not WFX speaker names; only TBL/TBR exist"
        );
        // The note's claims are checked against the core's data, not just as
        // literals: the order it prints must be the layout's real order, and the
        // masks it prints must be the layouts' real masks.
        assert_eq!(
            mask::layout_7_1_4().format(),
            "FL FR FC LFE BL BR SL SR TFL TFR TBL TBR"
        );
        assert_eq!(
            mask::mask_of_speakers(&mask::LAYOUT_7_1_4),
            0x2d63f,
            "the note's mask must be the layout's real mask"
        );
        assert_eq!(
            mask::mask_of_speakers(&mask::LAYOUT_9_1_6_BS2051),
            0x3ed63f,
            "the note's BS.2051 mask must be the layout's real mask"
        );
    }

    #[test]
    fn order_summary_reports_the_mask_or_the_absence_of_an_override() {
        assert_eq!(order_summary(None), "decoder order (no override)");
        let order = [
            Slot::Fl,
            Slot::Fr,
            Slot::Fc,
            Slot::Lfe,
            Slot::Bl,
            Slot::Br,
            Slot::Sl,
            Slot::Sr,
        ];
        let text = order_summary(Some(&order));
        assert!(text.contains("FL FR FC LFE BL BR SL SR"), "{text}");
        assert!(text.contains("0x63f"), "{text}");
    }

    /// The level display is the 18-slot table when heights are present, and
    /// today's eight VST inputs when they are not.
    #[test]
    fn height_orders_display_eighteen_slots_and_bed_orders_keep_the_legacy_eight() {
        let full = mask::layout_7_1_4();
        let slots = display_slots(&full.channels);
        assert_eq!(slots, Slot::ALL_18.to_vec());
        for name in ["TFL", "TFC", "TFR", "TBL", "TBC", "TBR"] {
            assert!(slots.iter().any(|s| s.name() == name), "{name} missing");
        }

        let five_one = mask::resolve_layout(Some("5.1"), 6).unwrap();
        let bed = display_slots(&five_one.channels);
        assert_eq!(bed.len(), abras_core::meter::IN_SLOTS.len());
        assert!(!bed.iter().any(|s| s.speaker().is_height()));
        assert_eq!(mask::format_order(&bed), "FL FR FC LFE BL BR SL SR");
        let seven_one = mask::resolve_layout(Some("7.1"), 8).unwrap();
        assert_eq!(
            display_slots(&seven_one.channels),
            bed,
            "a 12-slot bed render keeps today's eight input rows"
        );
    }

    /// The BS.2051 bed names four positions the WFX table cannot express, so
    /// its level display must be the full 22 slots; the WFX 9.1.6 set still
    /// fits the 18-slot table and must not be widened.
    #[test]
    fn bs2051_orders_display_all_twenty_two_slots() {
        let bs = mask::layout_9_1_6_bs2051();
        let slots = display_slots(&bs.channels);
        assert_eq!(slots, Slot::ALL_22.to_vec());
        for name in ["FWL", "FWR", "TSL", "TSR"] {
            assert!(slots.iter().any(|s| s.name() == name), "{name} missing");
        }

        let wfx = mask::speakers_from_mask(abras_core::dsp::MASK_9_1_6)
            .expect("the WFX 9.1.6 set decodes");
        assert_eq!(
            display_slots(&wfx),
            Slot::ALL_18.to_vec(),
            "the WFX 9.1.6 bed has no BS.2051 position and stays on 18 slots"
        );
    }

    #[test]
    fn height_rows_are_the_six_above_horizon_slots() {
        let rows = height_rows();
        assert_eq!(rows.len(), 6);
        let names: Vec<&str> = rows.iter().map(|r| r.name).collect();
        assert_eq!(names, ["TFL", "TFC", "TFR", "TBL", "TBC", "TBR"]);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.index, 12 + i, "{} slot", row.name);
            assert!(row.height, "{} is a height", row.name);
        }

        // `rows()` + `height_rows()` is the renderer's full 18-slot table, in
        // slot-index (WFX bit) order: the map the Advanced tab draws must be
        // exactly `Slot::ALL_18`, not a re-ordered or re-numbered copy of it.
        let all: Vec<ChannelRow> = super::rows().into_iter().chain(rows).collect();
        assert_eq!(all.len(), 18);
        let all_names: Vec<&str> = all.iter().map(|r| r.name).collect();
        let core_names: Vec<&str> = Slot::ALL_18.iter().map(|slot| slot.name()).collect();
        assert_eq!(all_names, core_names);
        for (i, row) in all.iter().enumerate() {
            assert_eq!(row.index, i, "{} slot index", row.name);
            assert_eq!(row.mask, 1 << i, "{} WFX bit", row.name);
            // TC is the legacy table's one height; the six appended ones are all
            // heights.
            assert_eq!(row.height, i == 11 || i >= 12, "{} height flag", row.name);
        }
        assert_eq!(mask::mask_of(&Slot::ALL_18), 0x3ffff);
    }

    /// The four BS.2051 extensions are the last tier of the map: appended at
    /// slots 18..22, only the top sides are heights, and the three tables
    /// chained are exactly the core's full 22-slot table in slot order.
    #[test]
    fn extension_rows_are_the_four_bs2051_positions() {
        let rows = extension_rows();
        assert_eq!(rows.len(), 4);
        let names: Vec<&str> = rows.iter().map(|r| r.name).collect();
        assert_eq!(names, ["FWL", "FWR", "TSL", "TSR"]);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.index, 18 + i, "{} slot", row.name);
            assert_eq!(row.mask, 1 << (18 + i), "{} mask bit", row.name);
        }
        assert_eq!(
            rows.iter().map(|r| r.height).collect::<Vec<_>>(),
            [false, false, true, true],
            "FWL/FWR are wall positions; only TSL/TSR are heights"
        );

        // `rows()` + `height_rows()` + `extension_rows()` is the renderer's
        // full 22-slot table, in slot-index (bit) order: the map the Advanced
        // tab draws must be exactly `Slot::ALL_22`, not a re-ordered copy.
        let all: Vec<ChannelRow> = super::rows()
            .into_iter()
            .chain(super::height_rows())
            .chain(rows)
            .collect();
        assert_eq!(all.len(), abras_core::dsp::SLOTS);
        let all_names: Vec<&str> = all.iter().map(|r| r.name).collect();
        let core_names: Vec<&str> = Slot::ALL_22.iter().map(|slot| slot.name()).collect();
        assert_eq!(all_names, core_names);
        for (i, row) in all.iter().enumerate() {
            assert_eq!(row.index, i, "{} slot index", row.name);
            assert_eq!(row.mask, 1 << i, "{} mask bit", row.name);
        }
        assert_eq!(
            mask::mask_of(&Slot::ALL_22),
            abras_core::dsp::MASK_ALL_SLOTS
        );
    }

    /// A 7.1.4 render lights its TBL level through the display path; a 5.1
    /// render has no height row and no height level to light.
    #[test]
    fn seven_one_four_bank_lights_height_levels_but_five_one_does_not() {
        use abras_core::dsp::{CH_TBL, SLOTS, slot_of};
        use abras_core::meter::{Meters, level_to_param};

        let full = mask::layout_7_1_4();
        let slots = display_slots(&full.channels);
        let tbl_row = slots
            .iter()
            .position(|s| *s == Slot::Tbl)
            .expect("the 7.1.4 display must carry a TBL row");
        let m = Meters::new();
        m.set_format(48_000.0, 4);
        let tbl = [0.5f64, -0.25, 0.0, 0.0];
        let silence = [0.0f64; 4];
        let mut planar: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        planar[slot_of(CH_TBL)] = Some(&tbl);
        m.observe_block(&planar, &silence, &silence, 4);
        assert!(
            m.slot_peak(slots[tbl_row].index()) > 0.4,
            "TBL is silent on the 7.1.4 display"
        );
        assert_eq!(
            m.slot_param(slots[tbl_row].index()),
            level_to_param(0.5),
            "the TBL row must show the height level, not a bed channel's"
        );

        // A 5.1 bank has no height rows and no height plane to meter.
        let five_one = mask::resolve_layout(Some("5.1"), 6).unwrap();
        let bed = display_slots(&five_one.channels);
        assert!(!bed.iter().any(|s| s.speaker().is_height()));
        let m51 = Meters::new();
        m51.set_format(48_000.0, 4);
        let planar51: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        m51.observe_block(&planar51, &silence, &silence, 4);
        assert_eq!(m51.slot_peak(slot_of(CH_TBL)), 0.0);
    }

    /// A BS.2051 render lights its TSL level at slot 20 through the display
    /// path; an 18-slot display would carry no row for it at all.
    #[test]
    fn bs2051_bank_lights_the_extension_slots() {
        use abras_core::dsp::{CH_TSL, SLOTS, slot_of};
        use abras_core::meter::{Meters, level_to_param};

        let bs = mask::layout_9_1_6_bs2051();
        let slots = display_slots(&bs.channels);
        let tsl_row = slots
            .iter()
            .position(|s| *s == Slot::Tsl)
            .expect("the BS.2051 display must carry a TSL row");
        assert_eq!(tsl_row, slot_of(CH_TSL), "the TSL row is slot 20");
        assert_eq!(tsl_row, 20);

        let m = Meters::new();
        m.set_format(48_000.0, 4);
        let tsl = [0.5f64, -0.25, 0.0, 0.0];
        let silence = [0.0f64; 4];
        let mut planar: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        planar[slot_of(CH_TSL)] = Some(&tsl);
        m.observe_block(&planar, &silence, &silence, 4);
        assert!(
            m.slot_peak(slots[tsl_row].index()) > 0.4,
            "TSL is silent on the BS.2051 display"
        );
        assert_eq!(
            m.slot_param(slots[tsl_row].index()),
            level_to_param(0.5),
            "the TSL row must show the extension slot's level"
        );
    }
}

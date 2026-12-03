//! Channel-layout constants and the working sample type.
//!
//! The masks and slot helpers here are the shared vocabulary between the
//! renderers, the upmixer, the mask tables, and the file stages: a channel bit
//! is a WAVEFORMATEXTENSIBLE speaker position, and a slot is the index that bit
//! maps to. The renderers own their own processing; this module only names the
//! layout.
//!
//! [`Real`] names the arithmetic precision a caller works in and widens a
//! sample to `f64`. Widening an `f32` is exact, so the `f32` I/O stages around
//! the renderers (device callbacks, host-style float buffers) can be metered in
//! the `f64` domain without changing a sample.

// ---------------------------------------------------------------------------
// Channel mask bits (WAVEFORMATEXTENSIBLE / KSAUDIO_SPEAKER_*)
// ---------------------------------------------------------------------------

pub const CH_FL: u32 = 0x0001;
pub const CH_FR: u32 = 0x0002;
pub const CH_FC: u32 = 0x0004;
pub const CH_LFE: u32 = 0x0008;
pub const CH_BL: u32 = 0x0010;
pub const CH_BR: u32 = 0x0020;
pub const CH_FLC: u32 = 0x0040;
pub const CH_FRC: u32 = 0x0080;
pub const CH_BC: u32 = 0x0100;
pub const CH_SL: u32 = 0x0200;
pub const CH_SR: u32 = 0x0400;
pub const CH_TC: u32 = 0x0800;
/// Above-horizon positions (`TFL TFC TFR TBL TBC TBR`), ksmedia.h values.
/// The height table starts immediately above `CH_TC`, so the slot index of
/// each height is its WFX bit position, exactly like the bed channels.
pub const CH_TFL: u32 = 0x0000_1000;
pub const CH_TFC: u32 = 0x0000_2000;
pub const CH_TFR: u32 = 0x0000_4000;
pub const CH_TBL: u32 = 0x0000_8000;
pub const CH_TBC: u32 = 0x0001_0000;
pub const CH_TBR: u32 = 0x0002_0000;

/// ABRAS extension bits for the four BS.2051 9.1.6 positions the WFX set does
/// not carry: `FWL`, `FWR`, `TSL`, `TSR`. They sit above the WFX range (bits
/// 18..21) and are internal to ABRAS. ffmpeg names the same channels `WL`
/// (bit 31), `WR` (32), `TSL` (36) and `TSR` (37); a 32-bit WAV
/// `dwChannelMask` cannot carry the last three at all, so these bits never
/// appear in a WAV header. The slot table is widened to `SLOTS = 22`, so each
/// one is addressable as `ch[slot]` at its bit position like every WFX slot.
pub const CH_FWL: u32 = 0x0004_0000;
pub const CH_FWR: u32 = 0x0008_0000;
pub const CH_TSL: u32 = 0x0010_0000;
pub const CH_TSR: u32 = 0x0020_0000;

/// `FL FR FC LFE BL BR SL SR` — the 7.1 bed.
pub const MASK_7_1: u32 = 0x063f;
/// `FL FR FC LFE BL BR SL SR TFL TFR TBL TBR` — the 12-channel 7.1.4 bed the
/// exact-itu upmixer produces.
pub const MASK_7_1_4: u32 = 0x2_d63f;
/// `FL FR FC LFE BL BR FLC FRC SL SR TFL TFR TBL TBR TFC TBC` — the 16-channel
/// 9.1.6 bed (`BC` and `TC` are excluded from the 9.1.6 layout).
pub const MASK_9_1_6: u32 = 0x3_f6ff;
/// `FL FR FC LFE FWL FWR SL SR BL BR TFL TFR TSL TSR TBL TBR` — the 16-channel
/// BS.2051 9.1.6 bed that orender's `/usr/share/orender/layouts/9.1.6.yaml`
/// declares, using the extension slots for `FWL/FWR/TSL/TSR` (bits 18..21).
///
/// This is neither the WFX [`MASK_9_1_6`] set (`FLC/FRC/TFC/TBC`) nor
/// ffmpeg's `9.1.6` (`FLC/FRC` plus `TSL/TSR`). Exact placement of this set
/// needs the per-layout geometry, not a rename: `FL/FR` are ±45 deg (not ±30),
/// `SL/SR` ±90 (not ±100), `BL/BR` ±135 (not ±142.5) and the top corners
/// 35.264389682754654 deg (not 45).
pub const MASK_9_1_6_BS2051: u32 = 0x3e_d63f;
/// Every bit the 22-slot table can name: `(1 << SLOTS) - 1 = 0x003f_ffff`.
pub const MASK_ALL_SLOTS: u32 = (1 << SLOTS) - 1;
/// `FL FR FC LFE BL BR FLC FRC` — the 8-channel bed.
pub const MASK_8CH: u32 = 0x00ff;
/// `FL FR FC LFE BL BR` — DVD-style 5.1.
pub const MASK_5_1: u32 = 0x003f;
/// `FL FR` — the stereo wire mask, carried through untouched by the renderers.
pub const MASK_STEREO: u32 = 0x0003;

/// Width of the module's internal channel table. Slots are indexed by
/// WAVEFORMATEXTENSIBLE channel-bit position. The legacy table is the first
/// twelve slots:
/// `0 FL, 1 FR, 2 FC, 3 LFE, 4 BL, 5 BR, 6 FLC, 7 FRC, 8 BC, 9 SL, 10 SR, 11 TC`.
/// The six above-horizon positions follow at their WFX bit positions:
/// `12 TFL, 13 TFC, 14 TFR, 15 TBL, 16 TBC, 17 TBR`. The four BS.2051
/// positions the WFX set does not name are appended at bits
/// `18 FWL, 19 FWR, 20 TSL, 21 TSR`.
///
/// Widening the table does not move any legacy index, so a 12-channel plan is
/// unchanged; slots 12..21 are simply absent from a legacy mask.
pub const SLOTS: usize = 22;

/// The legacy bed table (`FL FR FC LFE BL BR FLC FRC BC SL SR TC`). Indices
/// `0..LEGACY_SLOTS` are bit-compatible with the pre-height channel model.
pub const LEGACY_SLOTS: usize = 12;

/// Bit mask of every above-horizon position this module names: the six WFX
/// heights plus the two BS.2051 top sides (`TSL/TSR`), which live on the
/// extension slots until the table is widened.
pub const HEIGHT_MASK: u32 = CH_TFL | CH_TFC | CH_TFR | CH_TBL | CH_TBC | CH_TBR | CH_TSL | CH_TSR;

// ---------------------------------------------------------------------------
// Sabotage switch (release-review verification only)
// ---------------------------------------------------------------------------

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// that exports every flag as `0` cannot perturb a shipped binary.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate. Test-only: a shipped build compiles the read out, and the stub
/// ignores the name, so a stray variable cannot perturb the downmix.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

#[cfg(not(test))]
#[inline]
fn sabotage_flag(_name: &str) -> bool {
    false
}

/// True when `mask` names any above-horizon position, i.e. when the renderer
/// must use the 22-slot kernel table.
///
/// Every one of the six bits is load-bearing. The named layouts all carry the four
/// corner heights (`TFL TFR TBL TBR`), so checking only those would pass every
/// fixed-layout test while a custom layout carrying only a centre height (`TFC` or
/// `TBC`) silently fell back to the 12-slot bed kernel and lost that channel.
///
/// Sabotage `ABRAS_SABOTAGE_DSP_HEIGHTS_CORNERS_ONLY=1` applies exactly that
/// corners-only restriction.
pub fn has_heights(mask: u32) -> bool {
    let bits = if sabotage_flag("ABRAS_SABOTAGE_DSP_HEIGHTS_CORNERS_ONLY") {
        CH_TFL | CH_TFR | CH_TBL | CH_TBR
    } else {
        HEIGHT_MASK
    };
    mask & bits != 0
}

/// Slot index for a mask bit (`CH_FL -> 0`, `CH_SL -> 9`, ...).
pub const fn slot_of(bit: u32) -> usize {
    bit.trailing_zeros() as usize
}

/// The working sample type: its precision name and the exact widening the
/// metering helpers read.
pub trait Real: Copy + core::fmt::Debug {
    /// The precision's name, e.g. `"float64"`.
    const PRECISION: &'static str;

    /// Widen a sample to the `f64` domain. Exact for `f32`.
    fn to_f64(self) -> f64;
}

impl Real for f32 {
    const PRECISION: &'static str = "float32";
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Real for f64 {
    const PRECISION: &'static str = "float64";
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave7_layout_masks_have_the_documented_channels() {
        assert_eq!(MASK_7_1_4.count_ones(), 12);
        assert_eq!(MASK_9_1_6.count_ones(), 16);
        // 7.1.4 is the 7.1 bed plus exactly the four corner heights.
        assert_eq!(MASK_7_1_4 & MASK_7_1, MASK_7_1);
        assert_eq!(
            MASK_7_1_4 & (CH_TFL | CH_TFR | CH_TBL | CH_TBR),
            CH_TFL | CH_TFR | CH_TBL | CH_TBR
        );
        assert_eq!(MASK_7_1_4 & (CH_TFC | CH_TBC | CH_FLC | CH_FRC), 0);
        // 9.1.6 = 7.1.4 + FLC/FRC + TFC/TBC, with BC and TC excluded.
        assert_eq!(MASK_9_1_6, MASK_7_1_4 | CH_FLC | CH_FRC | CH_TFC | CH_TBC);
        assert_eq!(MASK_9_1_6 & (CH_BC | CH_TC), 0);
    }

    #[test]
    fn slots_follow_the_waveformatextensible_bit_positions() {
        assert_eq!(slot_of(CH_FL), 0);
        assert_eq!(slot_of(CH_TC), 11);
        assert_eq!(slot_of(CH_TFL), 12);
        assert_eq!(slot_of(CH_TBR), 17);
        assert_eq!(slot_of(CH_FWL), 18);
        assert_eq!(slot_of(CH_FWR), 19);
        assert_eq!(slot_of(CH_TSL), 20);
        assert_eq!(slot_of(CH_TSR), 21);
        assert!(slot_of(CH_TSR) < SLOTS);
        assert_eq!(SLOTS, 22);
        assert_eq!(LEGACY_SLOTS, 12);
        assert!(!has_heights(MASK_7_1));
        assert!(has_heights(MASK_7_1_4));
        assert!(has_heights(MASK_9_1_6));
        assert!(has_heights(MASK_9_1_6_BS2051));
        assert!(!has_heights(MASK_STEREO));
    }

    /// Every height bit must select the height kernel on its own. The named WFX
    /// layouts all carry TFL/TFR/TBL/TBR, so an implementation restricted to the
    /// four corner heights still passes every mask test above; a custom layout
    /// carrying only TFC or only TBC would then be rendered with the 12-slot bed
    /// kernel and lose that channel. The BS.2051 top sides (`TSL/TSR`) are
    /// heights too and own slots 20/21, so the height kernel must address the
    /// full 22-slot table. The negative cases pin that a bed-only mask
    /// (including the 8-channel FLC/FRC layout) never takes the height path.
    ///
    /// Sabotage `ABRAS_SABOTAGE_DSP_HEIGHTS_CORNERS_ONLY=1` applies the corners-only
    /// restriction and this test fails on TFC and TBC.
    #[test]
    fn every_height_bit_selects_the_height_kernel_on_its_own() {
        for bit in [
            CH_TFL, CH_TFC, CH_TFR, CH_TBL, CH_TBC, CH_TBR, CH_TSL, CH_TSR,
        ] {
            assert!(
                has_heights(bit),
                "the bare height bit {bit:#x} must take the height kernel"
            );
            assert!(
                has_heights(MASK_5_1 | bit),
                "a 5.1 bed plus {bit:#x} must take the height kernel"
            );
        }
        assert!(has_heights(HEIGHT_MASK));
        for mask in [MASK_STEREO, MASK_5_1, MASK_7_1, MASK_8CH] {
            assert!(!has_heights(mask), "{mask:#x} names no height");
        }
    }

    /// The numeric values, not only the relations above: a one-bit typo in any
    /// channel constant must fail here. All eighteen WFX values are the
    /// WAVEFORMATEXTENSIBLE / `KSAUDIO_SPEAKER_*` values from ksmedia.h — the
    /// table the renderers, the mask resolver and the file stages address
    /// channels by. The slot column pins the bit position too, so a constant
    /// that moves to another WFX bit cannot pass by keeping its mask
    /// membership. The four BS.2051 extension bits sit at 18..21.
    #[test]
    fn every_channel_bit_matches_its_waveformatextensible_value() {
        let table: [(u32, u32, usize); 18] = [
            (CH_FL, 0x0001, 0),
            (CH_FR, 0x0002, 1),
            (CH_FC, 0x0004, 2),
            (CH_LFE, 0x0008, 3),
            (CH_BL, 0x0010, 4),
            (CH_BR, 0x0020, 5),
            (CH_FLC, 0x0040, 6),
            (CH_FRC, 0x0080, 7),
            (CH_BC, 0x0100, 8),
            (CH_SL, 0x0200, 9),
            (CH_SR, 0x0400, 10),
            (CH_TC, 0x0800, 11),
            (CH_TFL, 0x1000, 12),
            (CH_TFC, 0x2000, 13),
            (CH_TFR, 0x4000, 14),
            (CH_TBL, 0x8000, 15),
            (CH_TBC, 0x1_0000, 16),
            (CH_TBR, 0x2_0000, 17),
        ];
        for (bit, want, slot) in table {
            assert_eq!(bit, want, "channel bit {bit:#x} drifted from {want:#x}");
            assert_eq!(
                slot_of(bit),
                slot,
                "channel bit {bit:#x} is not slot {slot}"
            );
        }
        assert_eq!(SLOTS, 22);
        assert_eq!(LEGACY_SLOTS, 12);
    }

    /// Every mask is pinned twice: to its literal, and to the OR of the
    /// channels its doc comment names. A one-bit drift in a mask or in a
    /// channel constant breaks at least one equality. These are the values the
    /// pipeline hands to ffmpeg (`MASK_7_1`), the upmixer and the renderers, so
    /// a typo here would silently change which channels are processed.
    #[test]
    fn every_mask_matches_its_documented_channels() {
        assert_eq!(MASK_STEREO, 0x0003);
        assert_eq!(MASK_5_1, 0x003f);
        assert_eq!(MASK_7_1, 0x063f);
        assert_eq!(MASK_8CH, 0x00ff);
        assert_eq!(MASK_7_1_4, 0x2_d63f);
        assert_eq!(MASK_9_1_6, 0x3_f6ff);
        assert_eq!(MASK_9_1_6_BS2051, 0x3e_d63f);
        assert_eq!(MASK_ALL_SLOTS, 0x003f_ffff);

        assert_eq!(MASK_STEREO, CH_FL | CH_FR);
        assert_eq!(MASK_5_1, CH_FL | CH_FR | CH_FC | CH_LFE | CH_BL | CH_BR);
        assert_eq!(MASK_7_1, MASK_5_1 | CH_SL | CH_SR);
        assert_eq!(MASK_8CH, MASK_5_1 | CH_FLC | CH_FRC);
        assert_eq!(MASK_7_1_4, MASK_7_1 | CH_TFL | CH_TFR | CH_TBL | CH_TBR);
        assert_eq!(MASK_9_1_6, MASK_7_1_4 | CH_FLC | CH_FRC | CH_TFC | CH_TBC);
        assert_eq!(
            MASK_9_1_6_BS2051,
            MASK_7_1_4 | CH_FWL | CH_FWR | CH_TSL | CH_TSR
        );
        assert_eq!(MASK_9_1_6_BS2051.count_ones(), 16);
        assert_eq!(MASK_ALL_SLOTS.count_ones(), 22);
        assert_eq!(MASK_ALL_SLOTS, (1u32 << SLOTS) - 1);
        assert_eq!(MASK_9_1_6_BS2051 & (CH_FLC | CH_FRC | CH_TFC | CH_TBC), 0);
        assert_eq!(
            HEIGHT_MASK,
            CH_TFL | CH_TFC | CH_TFR | CH_TBL | CH_TBC | CH_TBR | CH_TSL | CH_TSR
        );
    }

    /// The four BS.2051 extension bits are not WFX positions: their slot
    /// indices are 18..21, inside the 22-slot table, and ffmpeg puts the same
    /// channels at 64-bit bits 31/32/36/37.
    #[test]
    fn bs2051_extension_bits_sit_above_the_wfx_range() {
        let table: [(u32, u32, usize); 4] = [
            (CH_FWL, 0x0004_0000, 18),
            (CH_FWR, 0x0008_0000, 19),
            (CH_TSL, 0x0010_0000, 20),
            (CH_TSR, 0x0020_0000, 21),
        ];
        for (bit, want, slot) in table {
            assert_eq!(bit, want, "extension bit {bit:#x} drifted from {want:#x}");
            assert_eq!(
                slot_of(bit),
                slot,
                "extension bit {bit:#x} is not slot {slot}"
            );
        }
        assert_eq!(
            CH_FWL | CH_FWR | CH_TSL | CH_TSR,
            0x003c_0000,
            "the extension range is bits 18..21"
        );
    }
}
